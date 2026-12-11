//! Code generation of reflected WGSL layout constants, `bindings` module, struct mirrors,
//! and `EntryPoint` enums.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    BindingSlot, ReflectedShaderLayout, ShaderStage, reflect_glsl_layout, reflect_msl_layout,
    reflect_wgsl_layout,
    structs::{
        ReflectedStructScope, compute_local_only_structs, render_reflected_struct,
        resolve_struct_rust_names,
    },
};

/// One precompiled point's dialect sources (`Vulkan`, `WebGpu`, optional `Wesl`, optional `Msl`, optional `Glsl`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PrecompiledPointData {
    pub(crate) vulkan_source: String,
    pub(crate) webgpu_source: String,
    pub(crate) wesl_source: Option<String>,
    pub(crate) msl_source: Option<String>,
    pub(crate) glsl_source: Option<String>,
    pub(crate) has_push_constants: bool,
}

/// How [`render_layout_consts`] emits `PRECOMPILED_POINTS` for a kernel module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrecompiledEmission<'a> {
    /// Emit an empty slice (`&[]`) with zero embedded WGSL/MSL/GLSL string literals.
    Empty,
    /// Emit `#[cfg(test)] include!(path)` and `#[cfg(not(test))] &[]`.
    TestOnlyInclude(&'a str),
    /// Emit `const PRECOMPILED_SHARED_*` and full `PRECOMPILED_POINTS` inline.
    Inline,
}

/// Reflected layouts and optional precompiled dialect sources across all `test-matrix` points of a kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KernelPointLayouts {
    /// Reflected layout of the primary (first) matrix point.
    pub(crate) primary: ReflectedShaderLayout,
    /// Unambiguous named `@group(G) @binding(B)` bindings merged across all matrix points.
    pub(crate) primary_named_bindings: Vec<(String, BindingSlot)>,
    /// Per-point reflected layouts in `TEST_MATRIX` order.
    pub(crate) points: Vec<ReflectedShaderLayout>,
    /// Per-point precompiled dialect sources in `TEST_MATRIX` order (empty in `Lazy` mode).
    pub(crate) precompiled_points: Vec<PrecompiledPointData>,
    /// Union of entry point names across all matrix points, in declaration order.
    pub(crate) entry_points: Vec<String>,
    /// Union of `(entry_point_name, stage)` pairs across all matrix points, in declaration order.
    pub(crate) entry_point_stages: Vec<(String, ShaderStage)>,
    /// Union of canonical WESL imported item paths across all matrix points, in declaration order.
    pub(crate) wesl_imports: Vec<String>,
    /// Union of WESL `@if`/`@elif` feature-flag identifiers across all matrix points.
    pub(crate) wesl_features: Vec<String>,
    /// Required [`crate::DeviceFeatures`] per matrix point under the template's default dialect.
    pub(crate) point_required_features: Vec<crate::features::DeviceFeatures>,
    /// Required [`crate::DeviceFeatures`] per matrix point under WebGPU/WESL lowering.
    pub(crate) point_webgpu_features: Vec<crate::features::DeviceFeatures>,
    /// `true` if at least one matrix point runs on [`crate::DeviceFeatures::WEBGPU_BASELINE`].
    pub(crate) has_portable_fallback: bool,
    /// Declared `types:` / value-enum identifiers of this kernel that reflected structs must not shadow.
    pub(crate) declared_type_names: Vec<String>,
}

/// Expands and reflects every `test-matrix` point of `kernel` in a single template pass per point.
///
/// # Errors
///
/// Returns [`crate::Error`] if template expansion, dialect lowering, or `fallback: required`
/// verification fails for any matrix point.
pub(crate) fn reflect_kernel_points(
    kernel: &crate::codegen::Kernel<'_>,
    kernels: &[crate::codegen::Kernel<'_>],
    fragments: &[crate::codegen::Fragment<'_>],
    external_includes: &[(String, String)],
    known_headers: &BTreeMap<String, crate::header::Header>,
    capture_precompiled_sources: bool,
) -> crate::error::Result<KernelPointLayouts> {
    let has_declarations = !kernel.header.types.is_empty() || !kernel.header.params.is_empty();
    if has_declarations && kernel.header.test_matrix.is_empty() {
        return Err(crate::error::Error::new(
            kernel.name,
            kernel.header.end_line,
            crate::error::ErrorKind::MissingTestMatrix {
                stem: kernel.name.to_owned(),
            },
        ));
    }

    let default_point = crate::header::TestPoint::default();
    let matrix: &[crate::header::TestPoint] = if kernel.header.test_matrix.is_empty() {
        core::slice::from_ref(&default_point)
    } else {
        &kernel.header.test_matrix
    };

    let mut includes: BTreeMap<&str, &str> = BTreeMap::new();
    for (ext_name, ext_src) in external_includes {
        includes.insert(crate::header::include_stem(ext_name), ext_src.as_str());
    }
    for frag in fragments {
        includes.insert(frag.name, frag.source);
    }
    for sib in kernels {
        if sib.name != kernel.name {
            includes.insert(sib.name, sib.source);
        }
    }

    let mut points = Vec::with_capacity(matrix.len());
    let mut point_required_features = Vec::with_capacity(matrix.len());
    let mut point_webgpu_features = Vec::with_capacity(matrix.len());
    let mut precompiled_points = if capture_precompiled_sources {
        Vec::with_capacity(matrix.len())
    } else {
        Vec::new()
    };
    let mut entry_points: Vec<String> = Vec::new();
    let mut entry_point_stages: Vec<(String, ShaderStage)> = Vec::new();
    let mut wesl_imports: Vec<String> = Vec::new();
    let mut wesl_imports_set: BTreeSet<String> = BTreeSet::new();
    let mut wesl_features: Vec<String> = Vec::new();
    let mut wesl_features_set: BTreeSet<String> = BTreeSet::new();
    let mut merged_named_bindings: Vec<(String, BindingSlot)> = Vec::new();
    let mut conflicted_binding_consts: BTreeSet<String> = BTreeSet::new();

    let lang =
        crate::header::source_language(kernel.unit).unwrap_or(crate::header::SourceLanguage::Wgsl);
    let slot = kernel
        .header
        .webgpu_push_slot
        .unwrap_or(crate::dialect::PushConstantSlot::DEFAULT_WEBGPU);

    for point in matrix {
        let (reflected, prim_feat, wgpu_feat, pre_data) = reflect_single_kernel_point(
            kernel,
            point,
            lang,
            slot,
            &includes,
            known_headers,
            capture_precompiled_sources,
        )?;
        point_required_features.push(prim_feat);
        point_webgpu_features.push(wgpu_feat);

        for (name, b_slot) in &reflected.named_bindings {
            let const_key = binding_const_ident(name);
            if let Some(pos) = merged_named_bindings
                .iter()
                .position(|(existing_name, _)| binding_const_ident(existing_name) == const_key)
            {
                if merged_named_bindings
                    .get(pos)
                    .is_some_and(|(existing_name, existing_slot)| {
                        existing_name != name || existing_slot != b_slot
                    })
                {
                    merged_named_bindings.remove(pos);
                    conflicted_binding_consts.insert(const_key);
                }
            } else if !conflicted_binding_consts.contains(&const_key) {
                merged_named_bindings.push((name.clone(), *b_slot));
            }
        }
        for ep in &reflected.entry_points {
            if !entry_points.contains(ep) {
                let stage = reflected
                    .entry_point_stages
                    .iter()
                    .find(|(n, _)| n == ep)
                    .map_or(ShaderStage::Compute, |&(_, s)| s);
                entry_points.push(ep.clone());
                entry_point_stages.push((ep.clone(), stage));
            }
        }
        for imp in &reflected.wesl_imports {
            if wesl_imports_set.insert(imp.clone()) {
                wesl_imports.push(imp.clone());
            }
        }
        for feat in &reflected.wesl_features {
            if wesl_features_set.insert(feat.clone()) {
                wesl_features.push(feat.clone());
            }
        }
        points.push(reflected);
        if let Some(pre) = pre_data {
            precompiled_points.push(pre);
        }
    }

    let has_portable_fallback = match lang {
        crate::header::SourceLanguage::Wgsl | crate::header::SourceLanguage::Wesl => {
            point_webgpu_features.iter().any(|f| f.is_empty())
        }
        crate::header::SourceLanguage::Msl | crate::header::SourceLanguage::Glsl => {
            point_required_features.iter().any(|f| {
                f.without(crate::features::ShaderFeature::PushConstants)
                    .is_empty()
            })
        }
    };
    if kernel.header.require_portable_fallback && !has_portable_fallback {
        let is_c_dialect = matches!(
            lang,
            crate::header::SourceLanguage::Msl | crate::header::SourceLanguage::Glsl
        );
        let summary = point_webgpu_features
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let effective = if is_c_dialect {
                    f.without(crate::features::ShaderFeature::PushConstants)
                } else {
                    *f
                };
                format!("#{i} requires [{effective}]")
            })
            .collect::<Vec<_>>()
            .join("; ");
        return Err(crate::error::Error::new(
            kernel.unit,
            kernel.header.end_line,
            crate::error::ErrorKind::MissingPortableFallback {
                shader: kernel.name.to_owned(),
                missing_summary: summary,
            },
        ));
    }

    merged_named_bindings.sort_by_key(|(_, slot)| (slot.group, slot.binding));

    let primary = points
        .first()
        .cloned()
        .unwrap_or_else(|| reflect_wgsl_layout(kernel.source));
    let mut declared_type_names: Vec<String> = kernel.header.types.keys().cloned().collect();
    for sym_name in crate::codegen::header_symbolic_enums(kernel.header).into_keys() {
        if !declared_type_names.contains(&sym_name) {
            declared_type_names.push(sym_name);
        }
    }
    for vp in kernel.header.params.values() {
        if matches!(vp.constraint, crate::param::ValueConstraint::Enum(_)) {
            let enum_name = crate::codegen::screaming_to_pascal(&vp.name);
            if !declared_type_names.contains(&enum_name) {
                declared_type_names.push(enum_name);
            }
        }
    }
    for ov in kernel.header.overrides.values() {
        if matches!(ov.constraint, crate::param::ValueConstraint::Enum(_)) {
            let enum_name = crate::codegen::screaming_to_pascal(&ov.name);
            if !declared_type_names.contains(&enum_name) {
                declared_type_names.push(enum_name);
            }
        }
    }
    Ok(KernelPointLayouts {
        primary,
        primary_named_bindings: merged_named_bindings,
        points,
        precompiled_points,
        entry_points,
        entry_point_stages,
        wesl_imports,
        wesl_features,
        point_required_features,
        point_webgpu_features,
        has_portable_fallback,
        declared_type_names,
    })
}

/// Expands, lowers, and reflects a single `test-matrix:` point for `kernel` according to `lang`.
fn reflect_single_kernel_point(
    kernel: &crate::codegen::Kernel<'_>,
    point: &crate::header::TestPoint,
    lang: crate::header::SourceLanguage,
    slot: crate::dialect::PushConstantSlot,
    includes: &BTreeMap<&str, &str>,
    known_headers: &BTreeMap<String, crate::header::Header>,
    capture_precompiled_sources: bool,
) -> crate::error::Result<(
    ReflectedShaderLayout,
    crate::features::DeviceFeatures,
    crate::features::DeviceFeatures,
    Option<PrecompiledPointData>,
)> {
    match lang {
        crate::header::SourceLanguage::Wgsl => {
            let body = crate::template::expand_point_body_borrowed(
                kernel.unit,
                kernel.source,
                kernel.header,
                point,
                includes,
                known_headers,
                crate::TargetDialect::Vulkan,
            )?;
            let vk = crate::dialect::try_lower_dialect_with_slot(
                kernel.unit,
                body,
                crate::TargetDialect::Vulkan,
                slot,
            )?;
            let vk_feat = crate::features::detect_required_features(
                vk.as_str(),
                crate::TargetDialect::Vulkan,
            );
            let wgpu_feat = vk_feat.without(crate::features::ShaderFeature::PushConstants);
            let reflected = reflect_wgsl_layout(vk.as_str());
            let has_push_constants = vk.has_push_constants;
            let pre = if capture_precompiled_sources {
                let webgpu_source = if has_push_constants {
                    crate::dialect::try_lower_dialect_with_slot(
                        kernel.unit,
                        vk.as_str(),
                        crate::TargetDialect::WebGpu,
                        slot,
                    )?
                    .into_string()
                } else {
                    vk.as_str().to_owned()
                };
                Some(PrecompiledPointData {
                    vulkan_source: vk.into_string(),
                    webgpu_source,
                    wesl_source: None,
                    msl_source: None,
                    glsl_source: None,
                    has_push_constants,
                })
            } else {
                if has_push_constants
                    && let Some(line) =
                        crate::dialect::find_webgpu_push_slot_collision_line(vk.as_str(), slot)
                {
                    return Err(crate::error::Error::new(
                        kernel.unit,
                        line,
                        crate::error::ErrorKind::PushConstantSlotCollision {
                            group: slot.group,
                            binding: slot.binding,
                        },
                    ));
                }
                None
            };
            Ok((reflected, vk_feat, wgpu_feat, pre))
        }
        crate::header::SourceLanguage::Wesl => {
            let body = crate::template::expand_point_body_borrowed(
                kernel.unit,
                kernel.source,
                kernel.header,
                point,
                includes,
                known_headers,
                crate::TargetDialect::Wesl,
            )?;
            let wesl = crate::dialect::try_lower_dialect_with_slot(
                kernel.unit,
                body.clone(),
                crate::TargetDialect::Wesl,
                slot,
            )?;
            let wesl_feat = crate::features::detect_required_features(
                wesl.as_str(),
                crate::TargetDialect::Wesl,
            );
            let reflected = if wesl.has_push_constants {
                let mut pre_push = reflect_wgsl_layout(&body);
                let post = reflect_wgsl_layout(wesl.as_str());
                pre_push.wesl_imports = post.wesl_imports;
                pre_push.wesl_features = post.wesl_features;
                pre_push
            } else {
                reflect_wgsl_layout(wesl.as_str())
            };
            let has_push_constants = wesl.has_push_constants;
            let pre = capture_precompiled_sources.then(|| PrecompiledPointData {
                vulkan_source: String::new(),
                webgpu_source: String::new(),
                wesl_source: Some(wesl.into_string()),
                msl_source: None,
                glsl_source: None,
                has_push_constants,
            });
            Ok((reflected, wesl_feat, wesl_feat, pre))
        }
        crate::header::SourceLanguage::Msl => {
            let body = crate::template::expand_point_body_borrowed(
                kernel.unit,
                kernel.source,
                kernel.header,
                point,
                includes,
                known_headers,
                crate::TargetDialect::Msl,
            )?;
            let msl = crate::dialect::try_lower_dialect_with_slot(
                kernel.unit,
                body,
                crate::TargetDialect::Msl,
                slot,
            )?;
            let msl_feat =
                crate::features::detect_required_features(msl.as_str(), crate::TargetDialect::Msl);
            let reflected = reflect_msl_layout(msl.as_str());
            let has_push_constants = msl.has_push_constants;
            let pre = capture_precompiled_sources.then(|| PrecompiledPointData {
                vulkan_source: String::new(),
                webgpu_source: String::new(),
                wesl_source: None,
                msl_source: Some(msl.into_string()),
                glsl_source: None,
                has_push_constants,
            });
            Ok((reflected, msl_feat, msl_feat, pre))
        }
        crate::header::SourceLanguage::Glsl => {
            let body = crate::template::expand_point_body_borrowed(
                kernel.unit,
                kernel.source,
                kernel.header,
                point,
                includes,
                known_headers,
                crate::TargetDialect::Glsl,
            )?;
            let glsl = crate::dialect::try_lower_dialect_with_slot(
                kernel.unit,
                body,
                crate::TargetDialect::Glsl,
                slot,
            )?;
            let glsl_feat = crate::features::detect_required_features(
                glsl.as_str(),
                crate::TargetDialect::Glsl,
            );
            let reflected = reflect_glsl_layout(glsl.as_str());
            let has_push_constants = glsl.has_push_constants;
            let pre = capture_precompiled_sources.then(|| PrecompiledPointData {
                vulkan_source: String::new(),
                webgpu_source: String::new(),
                wesl_source: None,
                msl_source: None,
                glsl_source: Some(glsl.into_string()),
                has_push_constants,
            });
            Ok((reflected, glsl_feat, glsl_feat, pre))
        }
    }
}

fn format_binding_slot(slot: &BindingSlot) -> String {
    let variant = slot.access.rust_variant();
    format!(
        "::wgsl_tmpl::BindingSlot {{ group: {}, binding: {}, access: ::wgsl_tmpl::BindingAccess::{variant} }}",
        slot.group, slot.binding
    )
}

fn snake_to_pascal_ident(snake: &str) -> String {
    let mut out = super::ident_to_rust_pascal(snake);
    if out.is_empty() || out == "Self" || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        out.insert_str(0, "Ep");
    }
    out
}

pub(super) fn binding_const_ident(name: &str) -> String {
    let snake = super::layout::ident_to_rust_snake(name);
    if snake.is_empty() {
        name.to_ascii_uppercase()
    } else {
        snake.to_ascii_uppercase()
    }
}

fn render_entry_point_items(
    entry_points: &[String],
    entry_point_stages: &[(String, ShaderStage)],
    param_derive_suffix: &str,
) -> String {
    let ep_literals: Vec<String> = entry_points.iter().map(|ep| format!("{ep:?}")).collect();
    let ep_slice = if ep_literals.is_empty() {
        "&[]".to_owned()
    } else {
        format!("&[{}]", ep_literals.join(", "))
    };

    let mut out = format!(
        "/// Entry points (`@compute`, `@vertex`, `@fragment`) declared in this shader.\n\
         pub const ENTRY_POINTS: &[&str] = {ep_slice};\n"
    );

    if entry_points.is_empty() {
        return out;
    }

    let mut used_variants: BTreeSet<String> = BTreeSet::new();
    let mut variants = Vec::with_capacity(entry_points.len());
    let mut all_variants = Vec::with_capacity(entry_points.len());
    let mut arms = Vec::with_capacity(entry_points.len());
    let mut ep_pairs = Vec::with_capacity(entry_points.len());
    let mut stage_groups: BTreeMap<ShaderStage, Vec<String>> = BTreeMap::new();
    let mut sole_variant = None;
    for ep in entry_points {
        let stage = entry_point_stages
            .iter()
            .find(|(n, _)| n == ep)
            .map_or(ShaderStage::Compute, |&(_, s)| s);
        let base = snake_to_pascal_ident(ep);
        let variant = if used_variants.insert(base.clone()) {
            base
        } else {
            let mut suffix = 2_usize;
            loop {
                let candidate = format!("{base}{suffix}");
                if used_variants.insert(candidate.clone()) {
                    break candidate;
                }
                suffix = suffix.saturating_add(1);
            }
        };
        if entry_points.len() == 1 {
            sole_variant = Some(variant.clone());
        }
        variants.push(format!("    /// Entry point `{ep}`.\n    {variant},"));
        all_variants.push(format!("Self::{variant}"));
        arms.push(format!("            Self::{variant} => {ep:?},"));
        ep_pairs.push((variant.clone(), ep.clone()));
        stage_groups
            .entry(stage)
            .or_default()
            .push(format!("Self::{variant}"));
    }
    let stage_arms: Vec<String> = stage_groups
        .into_iter()
        .map(|(stage, pats)| {
            let stage_ident = stage.rust_variant();
            format!(
                "            {} => ::wgsl_tmpl::ShaderStage::{stage_ident},",
                pats.join(" | ")
            )
        })
        .collect();

    out.push_str(
        "\n/// Strongly-typed entry point selector for this shader.\n\
         #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash",
    );
    out.push_str(param_derive_suffix);
    out.push_str(")]\n         pub enum EntryPoint {\n");
    out.push_str(&variants.join("\n"));
    out.push_str("\n}\n\nimpl EntryPoint {\n    /// Every entry point declared in this shader.\n    pub const ALL: &'static [Self] = &[");
    out.push_str(&all_variants.join(", "));
    out.push_str("];\n\n    /// Every entry-point name in declaration order (matching `md-tmpl`).\n    pub const VARIANT_NAMES: &'static [&'static str] = ENTRY_POINTS;\n\n    /// Returns the shader entry-point function identifier.\n    #[must_use]\n    pub const fn as_str(self) -> &'static str {\n        match self {\n");
    out.push_str(&arms.join("\n"));
    out.push_str(concat!(
        "\n        }\n",
        "    }\n\n",
        "    /// Returns the [`::wgsl_tmpl::ShaderStage`] of this entry point.\n",
        "    #[must_use]\n",
        "    pub const fn stage(self) -> ::wgsl_tmpl::ShaderStage {\n",
        "        match self {\n",
    ));
    out.push_str(&stage_arms.join("\n"));
    out.push_str("\n        }\n    }\n}\n\n");
    out.push_str(&crate::codegen::render_enum_display_and_from_str(
        "EntryPoint",
        &ep_pairs,
        false,
    ));
    out.push_str(concat!(
        "\nimpl ::core::convert::AsRef<str> for EntryPoint {\n",
        "    fn as_ref(&self) -> &str {\n",
        "        self.as_str()\n",
        "    }\n",
        "}\n\n",
        "impl ::core::convert::From<EntryPoint> for &'static str {\n",
        "    fn from(ep: EntryPoint) -> Self {\n",
        "        ep.as_str()\n",
        "    }\n",
        "}\n",
    ));

    if let Some(first_variant) = sole_variant {
        out.push_str(
            "\n/// Sole entry point of this shader.\n\
             pub const ENTRY_POINT: EntryPoint = EntryPoint::",
        );
        out.push_str(&first_variant);
        out.push_str(";\n");
    }

    out
}

pub(crate) fn render_named_bindings_mod(named: &[(String, BindingSlot)]) -> String {
    if named.is_empty() {
        return String::new();
    }
    let mut by_ident: BTreeMap<String, Option<(&str, BindingSlot)>> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    for (name, slot) in named {
        let upper = binding_const_ident(name);
        match by_ident.get_mut(&upper) {
            None => {
                order.push(upper.clone());
                by_ident.insert(upper, Some((name.as_str(), *slot)));
            }
            Some(entry) => {
                if let Some((_, prev_slot)) = *entry
                    && prev_slot.binding != slot.binding
                {
                    *entry = None;
                }
            }
        }
    }
    let mut lines = Vec::with_capacity(order.len());
    for upper in order {
        if let Some(Some((name, slot))) = by_ident.get(&upper) {
            let g_lit = crate::names::format_u32_literal(slot.group);
            let b_lit = crate::names::format_u32_literal(slot.binding);
            lines.push(format!(
                "    /// `@group({g_lit}) @binding({b_lit})` (`{name}`).\n    pub const {upper}: u32 = {b_lit};"
            ));
        }
    }
    if lines.is_empty() {
        return String::new();
    }
    format!(
        "/// Named `@binding(B)` index constants for this kernel's configurations.\n\
         pub mod bindings {{\n\
         {}\n\
         }}\n\n",
        lines.join("\n")
    )
}

fn render_point_layout_arrays(
    primary_bindings: &[BindingSlot],
    points: &[ReflectedShaderLayout],
) -> (String, String, String) {
    let mut alt_sets: BTreeMap<&[BindingSlot], String> = BTreeMap::new();
    let mut alt_const_defs: Vec<String> = Vec::new();
    let mut point_bindings_elems = Vec::with_capacity(points.len());
    let mut point_push_elems = Vec::with_capacity(points.len());

    for pt in points {
        if pt.bindings.is_empty() {
            point_bindings_elems.push("&[]".to_owned());
        } else if pt.bindings.as_slice() == primary_bindings {
            point_bindings_elems.push("BINDINGS".to_owned());
        } else if let Some(existing_const) = alt_sets.get(pt.bindings.as_slice()) {
            point_bindings_elems.push(existing_const.clone());
        } else {
            let const_name = format!("POINT_BINDINGS_SET_{}", alt_const_defs.len());
            let slots: Vec<String> = pt.bindings.iter().map(format_binding_slot).collect();
            alt_const_defs.push(format!(
                "const {const_name}: &[::wgsl_tmpl::BindingSlot] = &[\n    {},\n];",
                slots.join(",\n    ")
            ));
            alt_sets.insert(pt.bindings.as_slice(), const_name.clone());
            point_bindings_elems.push(const_name);
        }
        point_push_elems.push(crate::names::format_usize_literal(pt.push_constant_bytes));
    }

    let alt_consts_str = if alt_const_defs.is_empty() {
        String::new()
    } else {
        format!("{}\n\n", alt_const_defs.join("\n"))
    };
    let point_bindings_str = if point_bindings_elems.is_empty() {
        "&[]".to_owned()
    } else {
        format!("&[{}]", point_bindings_elems.join(", "))
    };
    let point_push_str = if point_push_elems.is_empty() {
        "&[]".to_owned()
    } else {
        format!("&[{}]", point_push_elems.join(", "))
    };

    (alt_consts_str, point_bindings_str, point_push_str)
}

/// Renders `(shared_const_lines, precompiled_slice_expr)` for inline or companion emission.
fn render_precompiled_points_parts(
    precompiled_points: &[PrecompiledPointData],
) -> (String, String) {
    let mut shared_const_lines = Vec::new();
    let mut precompiled_elems = Vec::with_capacity(precompiled_points.len());
    for (idx, pre) in precompiled_points.iter().enumerate() {
        let vk_src = pre.vulkan_source.as_str();
        let wgpu_src = pre.webgpu_source.as_str();
        let wesl_expr = match &pre.wesl_source {
            Some(s) => format!("::core::option::Option::Some({s:?})"),
            None => "::core::option::Option::None".to_owned(),
        };
        let msl_expr = match &pre.msl_source {
            Some(s) => format!("::core::option::Option::Some({s:?})"),
            None => "::core::option::Option::None".to_owned(),
        };
        let glsl_expr = match &pre.glsl_source {
            Some(s) => format!("::core::option::Option::Some({s:?})"),
            None => "::core::option::Option::None".to_owned(),
        };
        let has_push = pre.has_push_constants;
        if vk_src == wgpu_src && !vk_src.is_empty() {
            let shared_name = format!("PRECOMPILED_SHARED_{idx}");
            shared_const_lines.push(format!("const {shared_name}: &str = {vk_src:?};"));
            precompiled_elems.push(format!(
                "    ::wgsl_tmpl::PrecompiledPoint {{\n        vulkan_source: {shared_name},\n        webgpu_source: {shared_name},\n        wesl_source: {wesl_expr},\n        msl_source: {msl_expr},\n        glsl_source: {glsl_expr},\n        has_push_constants: {has_push},\n    }}"
            ));
        } else {
            precompiled_elems.push(format!(
                "    ::wgsl_tmpl::PrecompiledPoint {{\n        vulkan_source: {vk_src:?},\n        webgpu_source: {wgpu_src:?},\n        wesl_source: {wesl_expr},\n        msl_source: {msl_expr},\n        glsl_source: {glsl_expr},\n        has_push_constants: {has_push},\n    }}"
            ));
        }
    }
    let shared_consts = if shared_const_lines.is_empty() {
        String::new()
    } else {
        format!("{}\n\n", shared_const_lines.join("\n"))
    };
    let precompiled_str = if precompiled_elems.is_empty() {
        "&[]".to_owned()
    } else {
        format!("&[\n{},\n]", precompiled_elems.join(",\n"))
    };
    (shared_consts, precompiled_str)
}

/// Renders a standalone constant Rust expression for a `TestOnly` companion file loaded via `include!`.
#[must_use]
pub(crate) fn render_precompiled_points_expr(
    precompiled_points: &[PrecompiledPointData],
) -> String {
    if precompiled_points.is_empty() {
        return "// @generated by wgsl-tmpl. Do not edit.\n&[]\n".to_owned();
    }
    let (shared_consts, precompiled_str) = render_precompiled_points_parts(precompiled_points);
    format!(
        "// @generated by wgsl-tmpl. Do not edit.\n\
         {{\n\
         {shared_consts}\
         const POINTS: &[::wgsl_tmpl::PrecompiledPoint] = {precompiled_str};\n\
         POINTS\n\
         }}\n"
    )
}

/// Renders per-kernel reflected struct definitions/re-exports, layout asserts, and optional
/// `pub type PushConstants` alias.
fn render_kernel_struct_items(
    layouts: &KernelPointLayouts,
    shared_struct_names: &BTreeSet<&str>,
    extra_derives: &[String],
    padded_mod: Option<&str>,
) -> (String, String, String) {
    let inner_padded = padded_mod.map(|m| format!("super::{m}"));
    let has_entry_point_enum = !layouts.entry_points.is_empty();
    let struct_renames =
        resolve_struct_rust_names(&layouts.primary.structs, &layouts.declared_type_names);
    let local_only_structs = compute_local_only_structs(
        &layouts.primary.structs,
        &struct_renames,
        Some(shared_struct_names),
    );

    let mut struct_aligns: BTreeMap<&str, usize> = BTreeMap::new();
    for s in &layouts.primary.structs {
        let rust_name = struct_renames
            .get(&s.rust_name)
            .map_or(s.rust_name.as_str(), String::as_str);
        struct_aligns.insert(rust_name, s.align);
    }

    let mut reflected_structs_str = String::new();
    let mut struct_layout_assert_lines: Vec<String> = Vec::new();
    for s in &layouts.primary.structs {
        let rust_name = struct_renames
            .get(&s.rust_name)
            .map_or(s.rust_name.as_str(), String::as_str);
        if !local_only_structs.contains(s.rust_name.as_str()) {
            reflected_structs_str.push_str("/// Reflected WGSL `struct ");
            reflected_structs_str.push_str(&s.wgsl_name);
            reflected_structs_str.push_str("` (shared with [`super::");
            reflected_structs_str.push_str(rust_name);
            reflected_structs_str.push_str("`]).\npub use super::");
            reflected_structs_str.push_str(rust_name);
            reflected_structs_str.push_str(";\n\n");
            continue;
        }
        reflected_structs_str.push_str(&render_reflected_struct(
            s,
            rust_name,
            &struct_renames,
            &struct_aligns,
            ReflectedStructScope::KernelModule {
                has_entry_point_enum,
            },
            extra_derives,
            inner_padded.as_deref(),
        ));
        let size_lit = crate::names::format_usize_literal(s.size);
        let align_lit = crate::names::format_usize_literal(s.align);
        struct_layout_assert_lines.push(format!(
            "const _: () = assert_struct_layout::<{rust_name}>({size_lit}, {align_lit});",
        ));
    }
    let struct_layout_asserts = if struct_layout_assert_lines.is_empty() {
        String::new()
    } else {
        format!("{}\n\n", struct_layout_assert_lines.join("\n"))
    };

    let mut push_constant_alias = String::new();
    if let Some(ref raw_ty) = layouts.primary.push_constant_ty
        && let Some(emitted) = layouts
            .primary
            .structs
            .iter()
            .find(|s| s.wgsl_name == *raw_ty)
    {
        let rust_name = struct_renames
            .get(&emitted.rust_name)
            .map_or(emitted.rust_name.as_str(), String::as_str);
        let push_alias_taken = layouts
            .declared_type_names
            .iter()
            .any(|n| n == "PushConstants")
            || layouts.primary.structs.iter().any(|other| {
                let resolved = struct_renames
                    .get(&other.rust_name)
                    .map_or(other.rust_name.as_str(), String::as_str);
                resolved == "PushConstants" && other.wgsl_name != emitted.wgsl_name
            });
        if rust_name != "PushConstants" && !push_alias_taken {
            push_constant_alias.push_str(
                "/// Type alias for the shader's push-constant block.\npub type PushConstants = ",
            );
            push_constant_alias.push_str(rust_name);
            push_constant_alias.push_str(";\n\n");
            push_constant_alias
                .push_str("const _: () = assert_push_constants::<PushConstants>();\n\n");
        } else {
            push_constant_alias.push_str("const _: () = assert_push_constants::<");
            push_constant_alias.push_str(rust_name);
            push_constant_alias.push_str(">();\n\n");
        }
    }
    (
        reflected_structs_str,
        struct_layout_asserts,
        push_constant_alias,
    )
}

pub(crate) fn render_layout_consts(
    layouts: &KernelPointLayouts,
    precompiled_emission: PrecompiledEmission<'_>,
    shared_struct_names: &BTreeSet<&str>,
    extra_derives: &[String],
    param_derive_suffix: &str,
    padded_mod: Option<&str>,
) -> String {
    let mut bindings_elems = Vec::new();
    for slot in &layouts.primary.bindings {
        bindings_elems.push(format_binding_slot(slot));
    }
    let bindings_str = if bindings_elems.is_empty() {
        "&[]".to_owned()
    } else {
        format!("&[\n    {},\n]", bindings_elems.join(",\n    "))
    };

    let named_bindings_elems: Vec<String> = layouts
        .primary_named_bindings
        .iter()
        .map(|(name, slot)| {
            format!(
                "::wgsl_tmpl::NamedBindingSlot {{ name: {name:?}, slot: {} }}",
                format_binding_slot(slot)
            )
        })
        .collect();
    let named_bindings_str = if named_bindings_elems.is_empty() {
        "&[]".to_owned()
    } else {
        format!("&[\n    {},\n]", named_bindings_elems.join(",\n    "))
    };

    let (point_binding_alt_consts, point_bindings_str, point_push_str) =
        render_point_layout_arrays(&layouts.primary.bindings, &layouts.points);
    let precompiled_section = match precompiled_emission {
        PrecompiledEmission::Empty => String::from(
            "/// Build-time pre-expanded shader sources for each point in [`TEST_MATRIX`].\n\
             ///\n\
             /// Empty under slim lazy codegen; runtime calls expand on demand from [`SOURCE`].\n\
             pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &[];\n",
        ),
        PrecompiledEmission::TestOnlyInclude(path) => format!(
            "/// Build-time pre-expanded shader sources for each point in [`TEST_MATRIX`].\n\
             #[cfg(test)]\n\
             pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = include!({path:?});\n\
             \n\
             /// Build-time pre-expanded shader sources for each point in [`TEST_MATRIX`].\n\
             #[cfg(not(test))]\n\
             pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = &[];\n"
        ),
        PrecompiledEmission::Inline => {
            let (shared_consts, precompiled_str) =
                render_precompiled_points_parts(&layouts.precompiled_points);
            format!(
                "{shared_consts}\
                 /// Build-time pre-expanded shader sources for each point in [`TEST_MATRIX`].\n\
                 pub const PRECOMPILED_POINTS: &[::wgsl_tmpl::PrecompiledPoint] = {precompiled_str};\n"
            )
        }
    };

    let bindings_mod = render_named_bindings_mod(&layouts.primary_named_bindings);
    let binding_slots_mod = crate::codegen::render_binding_slots_mod(
        &layouts.primary_named_bindings,
        binding_const_ident,
    );
    let wesl_features_section =
        crate::codegen::render_wesl_features_section(&layouts.wesl_features, param_derive_suffix);
    let point_features_section = crate::codegen::render_point_feature_consts(
        &layouts.point_required_features,
        &layouts.point_webgpu_features,
        layouts.has_portable_fallback,
    );
    let entry_points_section = render_entry_point_items(
        &layouts.entry_points,
        &layouts.entry_point_stages,
        param_derive_suffix,
    );
    let wesl_import_literals: Vec<String> = layouts
        .wesl_imports
        .iter()
        .map(|imp| format!("{imp:?}"))
        .collect();
    let wesl_imports_str = if wesl_import_literals.is_empty() {
        "&[]".to_owned()
    } else {
        format!("&[{}]", wesl_import_literals.join(", "))
    };

    let (reflected_structs_str, struct_layout_asserts, push_constant_alias) =
        render_kernel_struct_items(layouts, shared_struct_names, extra_derives, padded_mod);

    format!(
        "{bindings_mod}\
{binding_slots_mod}\
{reflected_structs_str}\
/// Declared resource bindings for this kernel's primary configuration.\n\
pub const BINDINGS: &[::wgsl_tmpl::BindingSlot] = {bindings_str};\n\
\n\
/// Named resource bindings (`Name` + `@group/@binding` layout metadata) across configurations.\n\
pub const NAMED_BINDINGS: &[::wgsl_tmpl::NamedBindingSlot] = {named_bindings_str};\n\
\n\
/// Canonical WESL imported item paths (`package::path::item`) across configurations.\n\
pub const WESL_IMPORTS: &[&str] = {wesl_imports_str};\n\
\n\
{wesl_features_section}\
/// Push-constant block byte size for this kernel's primary configuration.\n\
pub const PUSH_CONSTANT_BYTES: usize = {push};\n\
\n\
/// Compile-time assertion that host push-constant struct `T` matches [`PUSH_CONSTANT_BYTES`].\n\
///\n\
/// # Panics\n\
///\n\
/// Panics if `core::mem::size_of::<T>() != PUSH_CONSTANT_BYTES`.\n\
pub const fn assert_push_constants<T>() {{\n\
{indent}assert!(\n\
{indent}{indent}::core::mem::size_of::<T>() == PUSH_CONSTANT_BYTES,\n\
{indent}{indent}\"host push-constant struct size does not match shader PUSH_CONSTANT_BYTES\",\n\
{indent});\n\
}}\n\
\n\
/// Compile-time assertion that a host `#[repr(C)]` struct `T` matches reflected WGSL byte size and alignment.\n\
///\n\
/// # Panics\n\
///\n\
/// Panics if `core::mem::size_of::<T>() != expected_size` or `core::mem::align_of::<T>() != expected_align`.\n\
pub const fn assert_struct_layout<T>(expected_size: usize, expected_align: usize) {{\n\
{indent}assert!(\n\
{indent}{indent}::core::mem::size_of::<T>() == expected_size,\n\
{indent}{indent}\"host struct size does not match reflected WGSL struct size\",\n\
{indent});\n\
{indent}assert!(\n\
{indent}{indent}::core::mem::align_of::<T>() == expected_align,\n\
{indent}{indent}\"host struct alignment does not match reflected WGSL struct alignment\",\n\
{indent});\n\
}}\n\
\n\
/// Compile-time assertion that host binding count matches [`BINDINGS`].\n\
///\n\
/// # Panics\n\
///\n\
/// Panics if `BINDINGS.len() != expected`.\n\
pub const fn assert_binding_count(expected: usize) {{\n\
{indent}assert!(\n\
{indent}{indent}BINDINGS.len() == expected,\n\
{indent}{indent}\"host binding count does not match reflected shader BINDINGS.len()\",\n\
{indent});\n\
}}\n\
\n\
{struct_layout_asserts}\
{push_constant_alias}\
{point_binding_alt_consts}\
/// Resource bindings for each parameter combination in [`TEST_MATRIX`].\n\
pub const POINT_BINDINGS: &[&[::wgsl_tmpl::BindingSlot]] = {point_bindings_str};\n\
\n\
/// Push-constant block byte size for each parameter combination in [`TEST_MATRIX`].\n\
pub const POINT_PUSH_CONSTANT_BYTES: &[usize] = {point_push_str};\n\
\n\
{point_features_section}\
{precompiled_section}\
\n\
{entry_points_section}",
        indent = "    ",
        push = crate::names::format_usize_literal(layouts.primary.push_constant_bytes)
    )
}
