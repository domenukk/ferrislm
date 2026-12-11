//! Lowering of parsed shader headers into a typed Rust module tree.
//!
//! [`crate::validate_source`] checks a template against itself: its declarations, its
//! directives, its body. What it structurally cannot check is the *caller* — whether the
//! code that binds `WORKGROUP_SIZE` spelled it right, gave it a `u32`, and did not forget
//! `Scalar`. That is a property of code the validator never sees.
//!
//! This module closes that gap the way `md-tmpl` does: the build script emits a Rust
//! module per template, holding one generated enum per `types:` entry and a `Params`
//! struct with one field per declaration. Binding a shader then goes through rustc:
//!
//! ```text
//! shader::norm::Params::builder()
//!     .scalar(shader::norm::Scalar::F16) // a type outside the domain is not a variant
//!     .workgroup_size(256) // a value of the wrong type does not coerce
//!     .build() // a required binding left out does not compile
//!     .expand()?
//! ```
//!
//! So all four ways a parameter can be got wrong become compile errors:
//!
//! | Mistake | Caught by |
//! | :------ | :-------- |
//! | a parameter nobody passed | `Params::builder().build()` does not resolve |
//! | a parameter nothing declares | no such field, no such setter |
//! | a parameter of the wrong type | the field's type |
//! | a parameter nothing uses | [`crate::ErrorKind::UnusedParam`], at build time |
//!
//! The generated code is `include!`d into the embedding crate, so it is compiled under
//! that crate's lints. Everything here is therefore written to be clean under
//! `-D warnings` with pedantic and nursery enabled: every item is documented, `Eq` is
//! derived only where it can be, and paths are fully qualified so no `use` is needed.

mod builder;
mod enums;
mod extras;
mod items;
mod lower;

use std::collections::{BTreeMap, BTreeSet};

pub(crate) use enums::{header_symbolic_enums, render_enum_display_and_from_str};
pub(crate) use extras::{
    render_binding_slots_mod, render_point_feature_consts, render_wesl_features_section,
};
use lower::{Field, REASON_NO_METADATA, lower_fields, reserved};
pub(crate) use lower::{
    is_rust_keyword, rust_module_ident, screaming_to_pascal, validate_module_ident,
};

use crate::{
    build_support::PrecompiledPointsMode,
    error::{Error, ErrorKind, Result},
    header::{Header, TMPL_WGSL_EXTENSION, extract_header_type_ref_stems, frontmatter_end_line},
    key::extract_direct_includes_from_body,
    param::TypeParam,
    reflect::{
        KernelPointLayouts, PrecompiledEmission, ReflectedRustStruct, base_rust_field_type,
        compute_local_only_structs, is_primitive_reflected_type, render_shared_reflected_struct,
        resolve_struct_rust_names,
    },
};

/// Name of the generated per-template bindings struct.
pub(super) const PARAMS_TYPE: &str = "Params";

/// Name of the generated per-template typestate builder struct.
pub(super) const PARAMS_BUILDER_TYPE: &str = "ParamsBuilder";

/// Name of the generated outer struct representing one kernel matrix entry.
pub(super) const KERNEL_MATRIX_ENTRY_TYPE: &str = "KernelMatrixEntry";

/// Name of the generated per-template source constant.
pub(super) const SOURCE_CONST: &str = "SOURCE";

/// Name of the generated per-template name constant.
pub(super) const NAME_CONST: &str = "NAME";

/// Name of the generated per-template description constant.
pub(super) const DESCRIPTION_CONST: &str = "DESCRIPTION";

/// Name of the generated constant listing every shared fragment.
pub(super) const FRAGMENTS_CONST: &str = "FRAGMENTS";

/// Name of the generated per-template test matrix constant.
pub(super) const TEST_MATRIX_CONST: &str = "TEST_MATRIX";

/// Name of the generated per-template bindings constant.
pub(super) const BINDINGS_CONST: &str = "BINDINGS";

/// Name of the generated per-template named bindings constant.
pub(super) const NAMED_BINDINGS_CONST: &str = "NAMED_BINDINGS";

/// Name of the generated per-template WESL imports constant.
pub(super) const WESL_IMPORTS_CONST: &str = "WESL_IMPORTS";

/// Name of the generated per-template pipeline overrides metadata constant.
pub(super) const OVERRIDES_CONST: &str = "OVERRIDES";

/// Name of the generated per-template push-constant byte size constant.
pub(super) const PUSH_CONSTANT_BYTES_CONST: &str = "PUSH_CONSTANT_BYTES";

/// Name of the generated per-template per-point bindings constant.
pub(super) const POINT_BINDINGS_CONST: &str = "POINT_BINDINGS";

/// Name of the generated per-template per-point push-constant byte size constant.
pub(super) const POINT_PUSH_CONSTANT_BYTES_CONST: &str = "POINT_PUSH_CONSTANT_BYTES";

/// Name of the generated per-template precompiled points constant.
pub(super) const PRECOMPILED_POINTS_CONST: &str = "PRECOMPILED_POINTS";

/// Name of the generated per-template entry points list constant.
pub(super) const ENTRY_POINTS_CONST: &str = "ENTRY_POINTS";

/// Name of the generated per-template sole entry point constant.
pub(super) const ENTRY_POINT_CONST: &str = "ENTRY_POINT";

/// Name of the generated per-template entry point enum.
pub(super) const ENTRY_POINT_TYPE: &str = "EntryPoint";

/// Name of the generated outer constant listing every kernel's `(NAME, SOURCE)` pair.
pub(super) const ALL_KERNEL_SOURCES_CONST: &str = "ALL_KERNEL_SOURCES";

/// Name of the generated outer constant listing every kernel's test matrix metadata.
pub(super) const ALL_KERNELS_CONST: &str = "ALL_KERNELS";

/// Number of `bool` fields above which `clippy::struct_excessive_bools` fires.
pub(crate) const MAX_STRUCT_BOOLS: usize = 16;

/// One unit of indentation in the generated file.
pub(super) const INDENT: &str = "    ";

/// Internal sentinel prefix tagging `CARGO_MANIFEST_DIR`-relative `/...` shader paths.
pub(crate) const MANIFEST_REL_PATH_PREFIX: &str = "cargo_manifest_rel:";

/// Renders an `include_str!(...)` expression, using a workspace-portable
/// `concat!(env!("CARGO_MANIFEST_DIR"), "/...")` when `path` carries [`MANIFEST_REL_PATH_PREFIX`].
pub(super) fn render_include_str_expr(path: &str) -> String {
    if let Some(rel_slashed) = path.strip_prefix(MANIFEST_REL_PATH_PREFIX) {
        format!("include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), {rel_slashed:?}))")
    } else {
        format!("include_str!({path:?})")
    }
}

/// A template the generator emits a module for.
pub(crate) struct Kernel<'a> {
    /// Logical stem: the module name, and the template's `//!include` key.
    pub name: &'a str,
    /// Relative path with extension (e.g. `"norm.tmpl.wgsl"`), used for error attribution.
    pub unit: &'a str,
    /// Absolute path of the source file, spliced into `include_str!`.
    pub path: &'a str,
    /// Unexpanded WGSL template source.
    pub source: &'a str,
    /// The template's parsed frontmatter.
    pub header: &'a Header,
}

/// A shared `include/` fragment, which gets an entry in `FRAGMENTS` but no module.
pub(crate) struct Fragment<'a> {
    /// The fragment's `//!include` key.
    pub name: &'a str,
    /// Absolute path of the source file, spliced into `include_str!`.
    pub path: &'a str,
    /// Unexpanded WGSL fragment source.
    pub source: &'a str,
    /// Pre-parsed header (resolved against full workspace + library graph).
    pub header: Option<&'a Header>,
}

/// Renders the whole `pub mod <module_name> { .. }` tree for one shader directory,
/// reflecting each kernel's `test-matrix:` points on demand.
///
/// # Errors
///
/// Returns an [`Error`] if `module_name` or a kernel stem cannot name a Rust module, if
/// two declarations of a template lower to the same Rust field, if a declaration lowers
/// to a reserved name, or if matrix reflection fails.
#[cfg(test)]
pub(crate) fn render_module(
    module_name: &str,
    dir_label: &str,
    kernels: &[Kernel<'_>],
    fragments: &[Fragment<'_>],
    known_headers: &BTreeMap<String, Header>,
    mode: PrecompiledPointsMode,
) -> Result<String> {
    let _outer = rust_module_ident(module_name)?;
    let capture_precompiled = mode != PrecompiledPointsMode::Lazy;
    let mut layouts = BTreeMap::new();
    for kernel in kernels {
        let _module = rust_module_ident(kernel.name)?;
        let _fields = lower_fields(kernel)?;
        let reflected = crate::reflect::reflect_kernel_points(
            kernel,
            kernels,
            fragments,
            &[],
            known_headers,
            capture_precompiled,
        )?;
        layouts.insert(kernel.name.to_owned(), reflected);
    }
    let opts = ModuleRenderOpts {
        mode,
        test_only_include_paths: &BTreeMap::new(),
        library_paths: &[],
        struct_derives: &[],
        param_derives: &[],
    };
    render_module_with_layouts(module_name, dir_label, kernels, fragments, &layouts, &opts)
}

/// Optional configuration passed to [`render_module_with_layouts`].
pub(crate) struct ModuleRenderOpts<'a> {
    pub(crate) mode: PrecompiledPointsMode,
    pub(crate) test_only_include_paths: &'a BTreeMap<String, String>,
    pub(crate) library_paths: &'a [String],
    pub(crate) struct_derives: &'a [String],
    pub(crate) param_derives: &'a [String],
}

/// Formats optional extra trait paths, deduplicating and omitting any standard-library derive
/// already present in `already_derived` (preventing E0119 on `PartialOrd`/`Ord`/`Default`/`Eq`).
pub(super) fn format_derive_suffix_filtered(
    derives: &[String],
    already_derived: &[&str],
) -> String {
    tmpl_core::ident::format_filtered_derive_suffix(derives, already_derived)
}

const ENUM_BUILTIN_DERIVES: &[&str] = &[
    "Debug",
    "Clone",
    "Copy",
    "Default",
    "PartialEq",
    "Eq",
    "PartialOrd",
    "Ord",
    "Hash",
];

/// Renders the whole `pub mod <module_name> { .. }` tree using precomputed (or cached)
/// per-kernel [`KernelPointLayouts`].
///
/// # Errors
///
/// Returns an [`Error`] if `module_name` or a kernel stem cannot name a Rust module, if
/// two declarations of a template lower to the same Rust field, if a declaration lowers
/// to a reserved name, or if a kernel lacks a required metadata/test-matrix section.
pub(crate) fn render_module_with_layouts(
    module_name: &str,
    dir_label: &str,
    kernels: &[Kernel<'_>],
    fragments: &[Fragment<'_>],
    layouts_by_kernel: &BTreeMap<String, KernelPointLayouts>,
    opts: &ModuleRenderOpts<'_>,
) -> Result<String> {
    let outer_mod = rust_module_ident(module_name)?;
    let sibling_kernel_deps = compute_sibling_kernel_deps(kernels, fragments)?;
    let shared_types = collect_shared_types(kernels);
    let shared_value_enums = collect_shared_value_enums(kernels, &shared_types);
    let shared_value_enum_names: BTreeSet<&str> =
        shared_value_enums.keys().map(String::as_str).collect();
    let shared_symbolic_enums = enums::collect_shared_symbolic_enums(
        kernels,
        fragments,
        &shared_types,
        &shared_value_enum_names,
    );
    let frag_pairs: Vec<(&str, &str)> = fragments.iter().map(|f| (f.name, f.source)).collect();
    let standalone_frag_structs =
        crate::build_support::reflect_standalone_fragment_structs(&frag_pairs);
    let shared_structs = collect_shared_reflected_structs(
        kernels,
        layouts_by_kernel,
        &standalone_frag_structs,
        &shared_types,
        &shared_value_enums,
        &shared_symbolic_enums,
    );
    let shared_struct_names: BTreeSet<&str> = shared_structs.keys().copied().collect();
    let mut body = String::new();
    if !fragments.is_empty() {
        body.push_str(&items::render_fragments(fragments));
        body.push('\n');
    }
    body.push_str(&items::render_all_kernel_sources(kernels)?);
    body.push('\n');
    body.push_str(&items::render_all_kernels(kernels)?);
    body.push('\n');
    let enum_derive_suffix =
        format_derive_suffix_filtered(opts.param_derives, ENUM_BUILTIN_DERIVES);
    for (unit, type_param) in shared_types.values() {
        body.push_str(&indent(&items::render_type_enum(
            unit,
            type_param,
            &enum_derive_suffix,
        )));
        body.push('\n');
    }
    for (unit, spec_name, decl_kw, line, ty, variants) in shared_value_enums.values() {
        body.push_str(&indent(&items::render_value_enum(
            items::ValueEnumSpec {
                unit,
                name: spec_name,
                decl_kw,
                line: *line,
                ty: *ty,
                variants,
            },
            &enum_derive_suffix,
        )));
        body.push('\n');
    }
    for (enum_name, shared_sym) in &shared_symbolic_enums {
        body.push_str(&indent(&enums::render_symbolic_enum(
            &shared_sym.unit,
            enum_name,
            shared_sym.line,
            &shared_sym.variants,
            &enum_derive_suffix,
        )));
        body.push('\n');
    }
    let padded_mod_name: Option<String> = if opts.struct_derives.is_empty() {
        None
    } else {
        let taken_mods: BTreeSet<String> = kernels
            .iter()
            .filter_map(|k| rust_module_ident(k.name).ok())
            .chain(core::iter::once("fragments".to_owned()))
            .collect();
        let mut candidate = "padded_vec3".to_owned();
        let mut suffix = 2_usize;
        while taken_mods.contains(&candidate) {
            candidate = format!("padded_vec3_{suffix}");
            suffix = suffix.saturating_add(1);
        }
        let all_structs = shared_structs.values().copied().chain(
            layouts_by_kernel
                .values()
                .flat_map(|kl| kl.primary.structs.iter()),
        );
        let rendered_padded = crate::reflect::render_derived_padded_vec3_mod(
            &candidate,
            all_structs,
            opts.struct_derives,
        );
        if rendered_padded.is_empty() {
            None
        } else {
            body.push_str(&indent(&rendered_padded));
            body.push('\n');
            Some(candidate)
        }
    };
    let shared_struct_aligns: BTreeMap<&str, usize> = shared_structs
        .iter()
        .map(|(&name, s)| (name, s.align))
        .collect();
    for shared_struct in shared_structs.values() {
        body.push_str(&indent(&render_shared_reflected_struct(
            shared_struct,
            &shared_struct_aligns,
            opts.struct_derives,
            padded_mod_name.as_deref(),
        )));
        body.push('\n');
    }
    let render_ctx = KernelRenderCtx {
        has_fragments: !fragments.is_empty(),
        shared_types: &shared_types,
        shared_value_enums: &shared_value_enums,
        shared_symbolic_enums: &shared_symbolic_enums,
        shared_struct_names: &shared_struct_names,
        library_paths: opts.library_paths,
        struct_derives: opts.struct_derives,
        param_derives: opts.param_derives,
        enum_derive_suffix: &enum_derive_suffix,
        padded_mod: padded_mod_name.as_deref(),
        mode: opts.mode,
    };
    for kernel in kernels {
        let layouts = layouts_by_kernel.get(kernel.name).ok_or_else(|| {
            Error::new(
                kernel.unit,
                0,
                ErrorKind::Io {
                    message: format!("missing reflected layout for kernel `{}`", kernel.name),
                },
            )
        })?;
        let emission = match opts.mode {
            PrecompiledPointsMode::Lazy => PrecompiledEmission::Empty,
            PrecompiledPointsMode::TestOnly => {
                let path = opts
                    .test_only_include_paths
                    .get(kernel.name)
                    .map_or("", String::as_str);
                PrecompiledEmission::TestOnlyInclude(path)
            }
            PrecompiledPointsMode::Always => PrecompiledEmission::Inline,
        };
        let sibling_mods = sibling_kernel_deps
            .get(kernel.name)
            .map_or(&[][..], Vec::as_slice);
        body.push_str(&render_kernel(
            kernel,
            sibling_mods,
            &render_ctx,
            layouts,
            emission,
        )?);
        body.push('\n');
    }

    Ok(format!(
        "/// Typed handles for every shader under `{dir_label}`.\n\
 ///\n\
 /// Generated by `wgsl-tmpl` from the directory listing: one module per\n\
 /// `{TMPL_WGSL_EXTENSION}` template, holding its source and a `{PARAMS_TYPE}` struct\n\
 /// with one field per declaration. Adding a template, or a declaration to one,\n\
 /// changes this API — which is the point: the compiler then finds every caller\n\
 /// that has to be revisited.\n\
         pub mod {outer_mod} {{\n\
         {body}}}\n"
    ))
}

/// Computes, for every top-level kernel, the sorted Rust module identifiers of every
/// sibling top-level kernel reachable through transitive `//!include` directives or
/// cross-template `<stem>.<Type>` domain references.
fn compute_sibling_kernel_deps<'a>(
    kernels: &[Kernel<'a>],
    fragments: &[Fragment<'a>],
) -> Result<BTreeMap<&'a str, Vec<String>>> {
    let mut kernel_mods: BTreeMap<&'a str, String> = BTreeMap::new();
    for kernel in kernels {
        kernel_mods.insert(kernel.name, rust_module_ident(kernel.name)?);
    }

    let mut direct_deps: BTreeMap<&'a str, Vec<String>> = BTreeMap::new();
    for kernel in kernels {
        let mut deps = extract_direct_includes_from_body(kernel.source, kernel.header.end_line);
        for stem in extract_header_type_ref_stems(kernel.source, kernel.header.end_line) {
            if !deps.contains(&stem) {
                deps.push(stem);
            }
        }
        direct_deps.insert(kernel.name, deps);
    }
    for fragment in fragments {
        let end_line = frontmatter_end_line(fragment.source);
        let mut deps = extract_direct_includes_from_body(fragment.source, end_line);
        for stem in extract_header_type_ref_stems(fragment.source, end_line) {
            if !deps.contains(&stem) {
                deps.push(stem);
            }
        }
        direct_deps.insert(fragment.name, deps);
    }

    let mut result: BTreeMap<&'a str, Vec<String>> = BTreeMap::new();
    for kernel in kernels {
        let mut visited: BTreeSet<&str> = BTreeSet::new();
        let mut stack: Vec<&str> = Vec::new();
        if let Some(initial) = direct_deps.get(kernel.name) {
            for dep in initial {
                if visited.insert(dep.as_str()) {
                    stack.push(dep.as_str());
                }
            }
        }
        while let Some(stem) = stack.pop() {
            if let Some(next_deps) = direct_deps.get(stem) {
                for next in next_deps {
                    if visited.insert(next.as_str()) {
                        stack.push(next.as_str());
                    }
                }
            }
        }
        let sibling_mods: Vec<String> = visited
            .into_iter()
            .filter(|&stem| stem != kernel.name)
            .filter_map(|stem| kernel_mods.get(stem).cloned())
            .collect();
        result.insert(kernel.name, sibling_mods);
    }
    Ok(result)
}

/// Finds every `types:` parameter whose `enum(...)` domain is identical across all
/// kernels in the directory that declare that parameter name.
///
/// Never hoists a name equal to [`KERNEL_MATRIX_ENTRY_TYPE`] so the outer module item
/// cannot be shadowed.
fn collect_shared_types<'a>(
    kernels: &'a [Kernel<'a>],
) -> BTreeMap<&'a str, (&'a str, &'a TypeParam)> {
    let mut candidates: BTreeMap<&'a str, Option<(&'a str, &'a TypeParam)>> = BTreeMap::new();
    for kernel in kernels {
        for (name, param) in &kernel.header.types {
            if name == KERNEL_MATRIX_ENTRY_TYPE {
                continue;
            }
            match candidates.get_mut(name.as_str()) {
                None => {
                    candidates.insert(name.as_str(), Some((kernel.name, param)));
                }
                Some(slot) => {
                    if let Some((_, first)) = slot.as_ref()
                        && !first.same_domain(param)
                    {
                        *slot = None;
                    }
                }
            }
        }
    }
    candidates
        .into_iter()
        .filter_map(|(name, entry)| entry.map(|pair| (name, pair)))
        .collect()
}

type ValueEnumEntry<'a> = (
    &'a str,
    &'a str,
    &'static str,
    usize,
    crate::param::ScalarType,
    &'a [crate::param::ScalarValue],
);
type SharedValueEnumMap<'a> = BTreeMap<String, ValueEnumEntry<'a>>;

/// Finds closed-domain `params:` / `overrides:` integer enums (`u32 enum(...)` / `i32 enum(...)`)
/// shared with identical `(ty, variants)` across two or more kernels so one unified enum lives in
/// the root module.
fn collect_shared_value_enums<'a>(
    kernels: &'a [Kernel<'a>],
    shared_types: &BTreeMap<&str, (&str, &TypeParam)>,
) -> SharedValueEnumMap<'a> {
    let mut candidates: BTreeMap<String, (usize, Option<ValueEnumEntry<'a>>)> = BTreeMap::new();
    let mut record = |entry: ValueEnumEntry<'a>| {
        let (_kname, decl_name, _kw, _line, ty, variants) = entry;
        let enum_name = screaming_to_pascal(decl_name);
        if enum_name == KERNEL_MATRIX_ENTRY_TYPE || shared_types.contains_key(enum_name.as_str()) {
            return;
        }
        match candidates.get_mut(&enum_name) {
            None => {
                candidates.insert(enum_name, (1, Some(entry)));
            }
            Some((count, slot)) => {
                *count = count.saturating_add(1);
                if let Some((_, _, _, _, first_ty, first_vars)) = *slot
                    && (first_ty != ty || first_vars != variants)
                {
                    *slot = None;
                }
            }
        }
    };
    for kernel in kernels {
        for vp in kernel.header.params.values() {
            if let crate::param::ValueConstraint::Enum(ref variants) = vp.constraint {
                record((
                    kernel.name,
                    &vp.name,
                    "const",
                    vp.line,
                    vp.ty,
                    variants.as_slice(),
                ));
            }
        }
        for ov in kernel.header.overrides.values() {
            if let crate::param::ValueConstraint::Enum(ref variants) = ov.constraint {
                record((
                    kernel.name,
                    &ov.name,
                    "override",
                    ov.line,
                    ov.ty,
                    variants.as_slice(),
                ));
            }
        }
    }
    candidates
        .into_iter()
        .filter_map(|(name, (count, entry))| {
            (count >= 2).then_some(entry)?.map(|triple| (name, triple))
        })
        .collect()
}

/// Finds every reflected WGSL `struct` declared in a shared `include/` fragment or shared with
/// identical layout across two or more kernels, emitting it once in the outer module.
fn collect_shared_reflected_structs<'a>(
    kernels: &[Kernel<'_>],
    layouts_by_kernel: &'a BTreeMap<String, KernelPointLayouts>,
    standalone_frag_structs: &'a [ReflectedRustStruct],
    shared_types: &BTreeMap<&str, (&str, &TypeParam)>,
    shared_value_enums: &SharedValueEnumMap<'_>,
    shared_symbolic_enums: &BTreeMap<String, enums::SharedSymbolicEnum>,
) -> BTreeMap<&'a str, &'a ReflectedRustStruct> {
    let mut reserved_outer: BTreeSet<&str> = BTreeSet::new();
    reserved_outer.insert(KERNEL_MATRIX_ENTRY_TYPE);
    reserved_outer.insert(FRAGMENTS_CONST);
    reserved_outer.insert(ALL_KERNEL_SOURCES_CONST);
    reserved_outer.insert(ALL_KERNELS_CONST);
    for &ty_name in shared_types.keys() {
        reserved_outer.insert(ty_name);
    }
    for val_enum in shared_value_enums.keys() {
        reserved_outer.insert(val_enum.as_str());
    }
    for sym_enum in shared_symbolic_enums.keys() {
        reserved_outer.insert(sym_enum.as_str());
    }
    for kernel in kernels {
        reserved_outer.insert(kernel.name);
    }

    let mut candidates: BTreeMap<&'a str, (usize, Option<&'a ReflectedRustStruct>)> =
        BTreeMap::new();
    for fs in standalone_frag_structs {
        if reserved_outer.contains(fs.rust_name.as_str()) {
            continue;
        }
        // Standalone `include/` fragment structs start at count 2 so they hoist immediately even
        // when included by 0 or 1 kernel, while still cancelling if any kernel defines a conflict.
        candidates.insert(fs.rust_name.as_str(), (2, Some(fs)));
    }
    for kernel in kernels {
        let Some(layouts) = layouts_by_kernel.get(kernel.name) else {
            continue;
        };
        let renames =
            resolve_struct_rust_names(&layouts.primary.structs, &layouts.declared_type_names);
        let local_only = compute_local_only_structs(&layouts.primary.structs, &renames, None);
        let later_points = layouts.points.get(1..).unwrap_or(&[]);
        for s in &layouts.primary.structs {
            let varies_across_points = later_points.iter().any(|pt| {
                pt.structs
                    .iter()
                    .find(|other| other.wgsl_name == s.wgsl_name)
                    .is_some_and(|other| other != s)
            });
            if local_only.contains(s.rust_name.as_str())
                || reserved_outer.contains(s.rust_name.as_str())
                || varies_across_points
            {
                continue;
            }
            match candidates.get_mut(s.rust_name.as_str()) {
                None => {
                    candidates.insert(s.rust_name.as_str(), (1, Some(s)));
                }
                Some((count, slot)) => {
                    *count = count.saturating_add(1);
                    if let Some(first) = *slot
                        && first != s
                    {
                        *slot = None;
                    }
                }
            }
        }
    }

    let mut hoisted: BTreeMap<&'a str, &'a ReflectedRustStruct> = candidates
        .into_iter()
        .filter_map(|(name, (count, entry))| (count >= 2).then_some(entry)?.map(|s| (name, s)))
        .collect();

    loop {
        let before = hoisted.len();
        let available: BTreeSet<&str> = hoisted.keys().copied().collect();
        hoisted.retain(|_, s| {
            s.fields.iter().all(|field| {
                let base = base_rust_field_type(&field.ty);
                is_primitive_reflected_type(base) || available.contains(base)
            })
        });
        if hoisted.len() == before {
            break;
        }
    }

    hoisted
}

/// Module-wide codegen state shared across every kernel rendered by [`render_module_with_layouts`].
struct KernelRenderCtx<'a> {
    has_fragments: bool,
    shared_types: &'a BTreeMap<&'a str, (&'a str, &'a TypeParam)>,
    shared_value_enums: &'a SharedValueEnumMap<'a>,
    shared_symbolic_enums: &'a BTreeMap<String, enums::SharedSymbolicEnum>,
    shared_struct_names: &'a BTreeSet<&'a str>,
    library_paths: &'a [String],
    struct_derives: &'a [String],
    param_derives: &'a [String],
    enum_derive_suffix: &'a str,
    padded_mod: Option<&'a str>,
    mode: PrecompiledPointsMode,
}

fn compute_struct_param_derive_suffixes(
    kernel: &Kernel<'_>,
    fields: &[Field],
    param_derives: &[String],
) -> (String, String) {
    const INT_OV: &[&str] = &[
        "Debug",
        "Clone",
        "Copy",
        "Default",
        "PartialEq",
        "Eq",
        "Hash",
    ];
    const FLT_OV: &[&str] = &[
        "Debug",
        "Clone",
        "Copy",
        "Default",
        "PartialEq",
        "Eq",
        "Ord",
        "Hash",
    ];
    let ov_float = kernel.header.overrides.values().any(|o| {
        matches!(
            o.ty,
            crate::param::ScalarType::F32 | crate::param::ScalarType::F16
        )
    });
    let ov = format_derive_suffix_filtered(param_derives, if ov_float { FLT_OV } else { INT_OV });
    let p_float = fields.iter().any(|f| f.blocks_eq);
    let p = format_derive_suffix_filtered(param_derives, if p_float { FLT_OV } else { INT_OV });
    (ov, p)
}

/// Renders one template's module.
fn render_kernel(
    kernel: &Kernel<'_>,
    sibling_kernel_mods: &[String],
    ctx: &KernelRenderCtx<'_>,
    layouts: &KernelPointLayouts,
    precompiled_emission: PrecompiledEmission<'_>,
) -> Result<String> {
    let name = kernel.name;
    let module = rust_module_ident(name)?;
    let description = kernel
        .header
        .metadata
        .as_ref()
        .ok_or_else(|| reserved(name, name, REASON_NO_METADATA))?
        .description
        .clone();

    let has_declarations = !kernel.header.types.is_empty() || !kernel.header.params.is_empty();
    if has_declarations && kernel.header.test_matrix.is_empty() {
        return Err(Error::new(
            name,
            kernel.header.end_line,
            ErrorKind::MissingTestMatrix {
                stem: name.to_owned(),
            },
        ));
    }

    let fields = lower_fields(kernel)?;

    let mut body = format!(
        "/// The template's name, equal to its file stem and its frontmatter `name:`.\n\
         pub const {NAME_CONST}: &str = {name:?};\n\
         \n\
 /// The template's frontmatter `description:`.\n\
         pub const {DESCRIPTION_CONST}: &str = {description:?};\n\
         \n\
 /// The unexpanded template source, embedded at compile time.\n\
 ///\n\
 /// The escape hatch into the untyped [`::wgsl_tmpl::Template`] API; the typed\n\
 /// entry point is [`{PARAMS_TYPE}`].\n\
         pub const {SOURCE_CONST}: &str = {include_expr};\n",
        include_expr = render_include_str_expr(kernel.path),
    );

    for type_param in kernel.header.types.values() {
        body.push('\n');
        if ctx.shared_types.contains_key(type_param.name.as_str()) {
            body.push_str(&items::render_shared_type_reexport(&type_param.name));
        } else {
            body.push_str(&items::render_type_enum(
                name,
                type_param,
                ctx.enum_derive_suffix,
            ));
        }
    }
    for value_param in kernel.header.params.values() {
        if let crate::param::ValueConstraint::Enum(variants) = &value_param.constraint {
            body.push('\n');
            let enum_name = screaming_to_pascal(&value_param.name);
            if ctx.shared_value_enums.contains_key(&enum_name) {
                body.push_str(&items::render_shared_type_reexport(&enum_name));
            } else {
                body.push_str(&items::render_value_enum(
                    items::ValueEnumSpec {
                        unit: name,
                        name: &value_param.name,
                        decl_kw: "const",
                        line: value_param.line,
                        ty: value_param.ty,
                        variants,
                    },
                    ctx.enum_derive_suffix,
                ));
            }
        }
    }
    for ov in kernel.header.overrides.values() {
        if let crate::param::ValueConstraint::Enum(variants) = &ov.constraint {
            body.push('\n');
            let enum_name = screaming_to_pascal(&ov.name);
            if ctx.shared_value_enums.contains_key(&enum_name) {
                body.push_str(&items::render_shared_type_reexport(&enum_name));
            } else {
                body.push_str(&items::render_value_enum(
                    items::ValueEnumSpec {
                        unit: name,
                        name: &ov.name,
                        decl_kw: "override",
                        line: ov.line,
                        ty: ov.ty,
                        variants,
                    },
                    ctx.enum_derive_suffix,
                ));
            }
        }
    }
    for (enum_name, (line, variants)) in header_symbolic_enums(kernel.header) {
        body.push('\n');
        if ctx.shared_symbolic_enums.contains_key(&enum_name) {
            body.push_str(&items::render_shared_type_reexport(&enum_name));
        } else {
            body.push_str(&enums::render_symbolic_enum(
                name,
                &enum_name,
                line,
                &variants,
                ctx.enum_derive_suffix,
            ));
        }
    }
    body.push('\n');
    let const_decls = enums::render_const_decls(kernel);
    if !const_decls.is_empty() {
        body.push_str(&const_decls);
    }
    let bounds_mod = extras::render_param_bounds_mod(kernel);
    if !bounds_mod.is_empty() {
        body.push_str(&bounds_mod);
    }
    let (ov_suffix, params_suffix) =
        compute_struct_param_derive_suffixes(kernel, &fields, ctx.param_derives);
    body.push_str(&items::render_overrides_const(kernel));
    body.push_str(&extras::render_typed_overrides(kernel, &ov_suffix));
    body.push('\n');
    body.push_str(&items::render_params_struct(
        kernel.unit,
        &fields,
        &params_suffix,
    ));
    body.push('\n');
    body.push_str(&builder::render_params_builder(name, &fields));
    body.push('\n');
    body.push_str(&items::render_params_impl(
        kernel,
        &fields,
        ctx.has_fragments,
        sibling_kernel_mods,
        ctx.library_paths,
        ctx.mode,
    ));
    body.push('\n');
    body.push_str(&crate::reflect::render_layout_consts(
        layouts,
        precompiled_emission,
        ctx.shared_struct_names,
        ctx.struct_derives,
        ctx.enum_derive_suffix,
        ctx.padded_mod,
    ));
    body.push('\n');
    body.push_str(&items::render_test_matrix(
        kernel,
        &fields,
        ctx.library_paths,
        ctx.mode,
    ));
    body.push_str(&extras::render_module_fallback_fns(kernel));

    let unit_label = if kernel.unit.contains('.') {
        kernel.unit.to_owned()
    } else {
        format!("{name}{TMPL_WGSL_EXTENSION}")
    };

    // The description is deliberately not spliced into a doc comment. It is the
    // shader author's prose, full of identifiers like `num_kv_heads` and `out_y[k, :]`,
    // and `clippy::doc_markdown` judges it as if it were ours. `rustdoc` renders the
    // value of a `&str` constant, so `DESCRIPTION` shows it without that risk.
    Ok(indent(&format!(
        "/// The `{unit_label}` template. See [`{module}::{DESCRIPTION_CONST}`] for what it does.\n\
         pub mod {module} {{\n\
         {body}}}\n",
        body = indent(&body),
    )))
}

/// Indents every non-empty line of `text` by one level.
pub(super) fn indent(text: &str) -> String {
    let indents = text.lines().count().saturating_mul(INDENT.len());
    let mut out = String::with_capacity(text.len().saturating_add(indents));
    for line in text.lines() {
        if !line.is_empty() {
            out.push_str(INDENT);
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests;
