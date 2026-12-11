//! Static WGSL resource-binding and push-constant layout extraction for build-time codegen.
//!
//! [`reflect_wgsl_layout`] inspects an expanded WGSL module (after stripping `//` line
//! comments and nested `/* ... */` block comments via [`crate::comment::CommentState`])
//! and extracts:
//! 1. Every module-scope `@group(G) @binding(B) var` resource descriptor, ordered
//!    canonically by `(group, binding)`.
//! 2. The byte size of the module's `var<push_constant>` / `var<immediate>` block (or `0`
//!    when the shader declares no push constants), computed with WGSL §14.4.1 type
//!    alignment and size rules.

mod codegen;
mod layout;
mod multi_dialect;
mod structs;

use std::collections::BTreeMap;

#[cfg(test)]
use codegen::render_named_bindings_mod;
pub(crate) use codegen::{
    KernelPointLayouts, PrecompiledEmission, PrecompiledPointData, reflect_kernel_points,
    render_layout_consts, render_precompiled_points_expr,
};
use layout::{
    eval_usize_expr, parse_decimal_u32, reflect_rust_struct, split_top_level, type_size_and_align,
};
pub use multi_dialect::{reflect_glsl_layout, reflect_msl_layout};
pub(crate) use structs::{
    base_rust_field_type, compute_local_only_structs, is_primitive_reflected_type,
    render_derived_padded_vec3_mod, render_shared_reflected_struct, resolve_struct_rust_names,
};

use crate::{
    comment::CommentState,
    dialect::{IMMEDIATE_SPELLING, PUSH_CONSTANT_SPELLING},
    names::{is_identifier, is_identifier_char},
    wesl::{
        find_balanced_paren_end, has_wesl_condcomp_attr, parse_wesl_import_paths,
        split_wesl_module_items, strip_leading_attrs_and_visibility,
    },
};

/// WGSL `compute` stage attribute name.
const STAGE_COMPUTE: &str = "compute";
/// WGSL `vertex` stage attribute name.
const STAGE_VERTEX: &str = "vertex";
/// WGSL `fragment` stage attribute name.
const STAGE_FRAGMENT: &str = "fragment";
/// WGSL `group` attribute name.
const ATTR_NAME_GROUP: &str = "group";
/// WGSL `binding` attribute name.
const ATTR_NAME_BINDING: &str = "binding";
/// WGSL `align` struct member attribute name.
const ATTR_NAME_ALIGN: &str = "align";
/// WGSL `size` struct member attribute name.
const ATTR_NAME_SIZE: &str = "size";
/// WGSL `fn` keyword.
const KW_FN: &str = "fn";
/// WGSL `struct` keyword.
const KW_STRUCT: &str = "struct";
/// WGSL `alias` keyword.
const KW_ALIAS: &str = "alias";
/// WGSL `const` keyword.
const KW_CONST: &str = "const";
/// WGSL `var` keyword.
const KW_VAR: &str = "var";
/// WGSL `uniform` address space token.
const SPACE_UNIFORM: &str = "uniform";
/// WGSL `read_write` access mode token.
const SPACE_READ_WRITE: &str = "read_write";
/// WGSL `handle` address space token.
const SPACE_HANDLE: &str = "handle";
/// Prefix of WGSL storage texture types.
const PREFIX_TEXTURE_STORAGE: &str = "texture_storage_";
/// Prefix of WGSL sampled/multisampled/depth texture types.
const PREFIX_TEXTURE: &str = "texture_";
/// WGSL `sampler` type token.
const TYPE_SAMPLER: &str = "sampler";
/// WGSL `sampler_comparison` type token.
const TYPE_SAMPLER_COMPARISON: &str = "sampler_comparison";
/// Maximum alias chain hops when resolving a type alias.
const MAX_ALIAS_RESOLUTION_DEPTH: usize = 16;

/// Converts a user-defined struct identifier into a lint-clean `UpperCamelCase` Rust enum variant.
#[must_use]
pub(crate) fn sanitized_type_variant_ident(raw: &str) -> String {
    let pascal = ident_to_rust_pascal(raw);
    if pascal.is_empty()
        || pascal == "Self"
        || pascal.chars().next().is_some_and(|c| c.is_ascii_digit())
    {
        format!("Struct{pascal}")
    } else {
        pascal
    }
}

/// Maps a WGSL `struct` name to a lint-clean `UpperCamelCase` Rust struct identifier,
/// avoiding collisions with `Params`, `ParamsBuilder`, and `EntryPoint` while satisfying
/// `non_camel_case_types` and `clippy::upper_case_acronyms` without lint suppressions.
#[must_use]
pub(crate) fn sanitized_struct_rust_name(wgsl_name: &str) -> String {
    match wgsl_name {
        "Params" => return "ShaderParams".to_owned(),
        "ParamsBuilder" => return "ShaderParamsBuilder".to_owned(),
        "EntryPoint" => return "ShaderEntryPoint".to_owned(),
        _ => {}
    }
    if is_clean_rust_pascal_struct_ident(wgsl_name) {
        return wgsl_name.to_owned();
    }
    let normalized = ident_to_rust_pascal(wgsl_name);
    if normalized.is_empty()
        || normalized == "Self"
        || normalized
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_digit())
    {
        format!("Shader{normalized}")
    } else {
        match normalized.as_str() {
            "Params" => "ShaderParams".to_owned(),
            "ParamsBuilder" => "ShaderParamsBuilder".to_owned(),
            "EntryPoint" => "ShaderEntryPoint".to_owned(),
            _ => normalized,
        }
    }
}

/// Returns `true` when `ident` already obeys Rust `UpperCamelCase` and `clippy::upper_case_acronyms`
/// (starts uppercase ASCII, allows `_` only between ASCII digits like `QuantizeQ8_1Params`, and has
/// at most 2 consecutive uppercase letters).
fn is_clean_rust_pascal_struct_ident(ident: &str) -> bool {
    let bytes = ident.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !first.is_ascii_uppercase()
        || !bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
    {
        return false;
    }
    let mut run_upper = 0_usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            let prev_digit = idx > 0 && bytes.get(idx - 1).is_some_and(u8::is_ascii_digit);
            let next_digit = bytes.get(idx + 1).is_some_and(u8::is_ascii_digit);
            if !(prev_digit && next_digit) {
                return false;
            }
            run_upper = 0;
        } else if b.is_ascii_uppercase() {
            run_upper = run_upper.saturating_add(1);
            if run_upper >= 3 {
                return false;
            }
        } else {
            run_upper = 0;
        }
    }
    true
}

/// Converts any shader identifier (`snake_case`, `SCREAMING_SNAKE`, `Foo_Bar`, `FFTPass`, `vsMain`)
/// into a `clippy::upper_case_acronyms`-clean `UpperCamelCase` Rust identifier (`FooBar`, `FftPass`, `VsMain`).
pub(crate) fn ident_to_rust_pascal(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let chars: Vec<char> = raw.chars().collect();
    let mut idx = 0_usize;
    while let Some(&ch) = chars.get(idx) {
        if !ch.is_ascii_alphanumeric() {
            let prev_digit = idx > 0 && chars.get(idx - 1).is_some_and(char::is_ascii_digit);
            let next_digit = chars.get(idx + 1).is_some_and(char::is_ascii_digit);
            if ch == '_' && prev_digit && next_digit {
                out.push('_');
            }
            idx = idx.saturating_add(1);
            continue;
        }
        if ch.is_ascii_uppercase() {
            let start = idx;
            while chars.get(idx).is_some_and(char::is_ascii_uppercase) {
                idx = idx.saturating_add(1);
            }
            let run_len = idx.saturating_sub(start);
            let followed_by_lower = chars.get(idx).is_some_and(char::is_ascii_lowercase);
            if run_len > 1 && followed_by_lower {
                // Acronym followed by capitalized word (`FFTPass` -> `Fft` + `Pass`).
                out.push(ch);
                for &mid in chars.get(start + 1..idx - 1).unwrap_or(&[]) {
                    out.push(mid.to_ascii_lowercase());
                }
                if let Some(&last_up) = chars.get(idx - 1) {
                    out.push(last_up);
                }
            } else {
                out.push(ch);
                for &rest_up in chars.get(start + 1..idx).unwrap_or(&[]) {
                    out.push(rest_up.to_ascii_lowercase());
                }
            }
            while let Some(&low_or_dig) = chars.get(idx)
                && (low_or_dig.is_ascii_lowercase() || low_or_dig.is_ascii_digit())
            {
                out.push(low_or_dig);
                idx = idx.saturating_add(1);
            }
        } else {
            out.push(ch.to_ascii_uppercase());
            idx = idx.saturating_add(1);
            while let Some(&low_or_dig) = chars.get(idx)
                && (low_or_dig.is_ascii_lowercase() || low_or_dig.is_ascii_digit())
            {
                out.push(low_or_dig);
                idx = idx.saturating_add(1);
            }
        }
    }
    out
}

/// Address space and access mode of a declared `@group(G) @binding(B)` resource binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BindingAccess {
    /// `var<storage, read>` (or `var<storage>`).
    StorageRead,
    /// `var<storage, read_write>`.
    StorageReadWrite,
    /// `var<uniform>`.
    Uniform,
    /// Sampled, multisampled, or depth texture in handle address space (`var t: texture_*`).
    Texture,
    /// Storage texture in handle address space (`var t: texture_storage_*`).
    StorageTexture,
    /// Sampler or comparison sampler in handle address space (`var s: sampler*`).
    Sampler,
}

impl BindingAccess {
    /// Variant identifier used when emitting a [`BindingSlot`] literal in generated Rust code.
    #[must_use]
    pub const fn rust_variant(self) -> &'static str {
        match self {
            Self::StorageRead => "StorageRead",
            Self::StorageReadWrite => "StorageReadWrite",
            Self::Uniform => "Uniform",
            Self::Texture => "Texture",
            Self::StorageTexture => "StorageTexture",
            Self::Sampler => "Sampler",
        }
    }
}

/// One `@group(G) @binding(B)` resource binding declared by a shader module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BindingSlot {
    /// Descriptor set / bind group index (`@group(G)`).
    pub group: u32,
    /// Binding number within the group (`@binding(B)`).
    pub binding: u32,
    /// Address space and resource kind (`StorageRead`, `StorageReadWrite`, `Uniform`, `Texture`, `StorageTexture`, or `Sampler`).
    pub access: BindingAccess,
}

/// Named resource binding entry emitted into generated shader modules (`NAMED_BINDINGS`)
/// for compile-time layout parity checks alongside `Params` and `gpu-compute-derive`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NamedBindingSlot {
    /// Shader resource variable identifier (`logits`, `weights`, etc.).
    pub name: &'static str,
    /// Descriptor set, binding index, and access mode.
    pub slot: BindingSlot,
}

/// One field in a generated host-compatible `#[repr(C)]` struct mirror.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReflectedRustField {
    /// Field identifier, e.g. `pub alpha` or `pub pad0`.
    pub ident: String,
    /// Rust type of the field, e.g. `f32`, `[u8; 12]`, or `[f32; 3]`.
    pub ty: String,
    /// Doc comment explaining the field's WGSL provenance and byte offset.
    pub doc: String,
}

/// A reflected host-compatible Rust struct mirror of a WGSL `struct` declaration.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReflectedRustStruct {
    /// Original WGSL struct name.
    pub wgsl_name: String,
    /// Rust struct name (`ShaderParams` when WGSL name is `Params`, otherwise WGSL name).
    pub rust_name: String,
    /// Field declarations including alignment/padding bytes.
    pub fields: Vec<ReflectedRustField>,
    /// Total byte size of the struct according to WGSL layout rules.
    pub size: usize,
    /// Required byte alignment of the struct according to WGSL layout rules.
    pub align: usize,
    /// Whether any field contains a floating-point scalar (`f32`).
    pub has_floats: bool,
}

/// Shader execution stage of a reflected entry point function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderStage {
    /// Compute shader stage (`@compute fn` in WGSL/WESL, `kernel` in MSL, `.comp` in GLSL).
    Compute,
    /// Vertex shader stage (`@vertex fn` in WGSL/WESL).
    Vertex,
    /// Fragment shader stage (`@fragment fn` in WGSL/WESL).
    Fragment,
}

impl ShaderStage {
    /// Variant identifier used when emitting a [`ShaderStage`] literal in generated Rust code.
    #[must_use]
    pub const fn rust_variant(self) -> &'static str {
        match self {
            Self::Compute => "Compute",
            Self::Vertex => "Vertex",
            Self::Fragment => "Fragment",
        }
    }
}

/// Extracted binding table, push-constant size, reflected structs, entry points, and WESL imports.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReflectedShaderLayout {
    /// Canonical `(group, binding)`-sorted resource bindings.
    pub bindings: Vec<BindingSlot>,
    /// Canonical `(group, binding)`-sorted `(variable_name, BindingSlot)` pairs.
    pub named_bindings: Vec<(String, BindingSlot)>,
    /// Size in bytes of the `var<push_constant>` / `var<immediate>` block, or `0` if none.
    pub push_constant_bytes: usize,
    /// WGSL type of the `var<push_constant>` block, if any.
    pub push_constant_ty: Option<String>,
    /// Reflected host-compatible Rust struct representations.
    pub structs: Vec<ReflectedRustStruct>,
    /// Entry point function names (`@compute`, `@vertex`, `@fragment`) in declaration order.
    pub entry_points: Vec<String>,
    /// Entry point function names paired with their [`ShaderStage`], in declaration order.
    pub entry_point_stages: Vec<(String, ShaderStage)>,
    /// Canonical `::`-joined imported item paths declared via WESL `import` statements.
    pub wesl_imports: Vec<String>,
    /// Distinct WESL feature-flag identifiers referenced in `@if(...)` / `@elif(...)` attributes.
    pub wesl_features: Vec<String>,
}

/// One parsed struct member inside a WGSL `struct` definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StructMember {
    /// Member identifier name.
    pub(crate) name: String,
    /// WGSL type annotation.
    pub(crate) ty: String,
    /// Custom `@align(N)` attribute value, if specified.
    pub(crate) custom_align: Option<usize>,
    /// Custom `@size(N)` attribute value, if specified.
    pub(crate) custom_size: Option<usize>,
}

/// Inspects an expanded WGSL or WESL module and extracts its resource layout.
///
/// Extracts `@group/@binding` descriptors, `var<push_constant>` block byte sizes,
/// reflected structs, `@compute`/`@vertex`/`@fragment` entry points, and WESL `import` paths.
#[must_use]
pub fn reflect_wgsl_layout(source: &str) -> ReflectedShaderLayout {
    let clean = strip_all_comments(source);
    let top_items = split_wesl_module_items(&clean);

    // Pass 1: collect unconditional `alias` declarations and resolve `const` declarations via
    // a bounded fixed-point pass so WGSL's order-independent declarations (`const TOTAL = HALF * 2u;`
    // before `const HALF = 8u;`, or `@group(0) @binding(0) var s: MySampler;` before `alias MySampler = sampler;`)
    // resolve deterministically regardless of source order.
    let mut aliases: BTreeMap<String, String> = BTreeMap::new();
    let mut pending_consts: Vec<&str> = Vec::new();
    for &raw_item in &top_items {
        let trimmed = raw_item.trim().trim_end_matches(';').trim();
        if trimmed.is_empty() || has_wesl_condcomp_attr(trimmed) {
            continue;
        }
        if let Some((name, target)) = parse_alias_decl(trimmed) {
            aliases.insert(name, target);
        } else if is_const_item(trimmed) {
            pending_consts.push(trimmed);
        }
    }

    let mut consts: BTreeMap<String, usize> = BTreeMap::new();
    for _ in 0..MAX_ALIAS_RESOLUTION_DEPTH {
        let mut progressed = false;
        let mut still_pending = Vec::new();
        for item in pending_consts {
            if let Some((name, value)) = parse_const_decl(item, &consts) {
                consts.insert(name, value);
                progressed = true;
            } else {
                still_pending.push(item);
            }
        }
        pending_consts = still_pending;
        if !progressed || pending_consts.is_empty() {
            break;
        }
    }

    let mut collector = ReflectCollector::new(&aliases, &consts);
    collector.collect(&top_items, false);

    let mut bindings = collector.bindings;
    let mut named_bindings = collector.named_bindings;
    bindings.sort_by_key(|slot| (slot.group, slot.binding));
    named_bindings.sort_by_key(|(_, slot)| (slot.group, slot.binding));
    let push_constant_ty = collector
        .push_constant_ty
        .map(|raw| resolve_alias_name(&raw, &aliases));
    let push_constant_bytes = push_constant_ty.as_deref().map_or(0, |ty| {
        type_size_and_align(ty, &aliases, &collector.structs, &consts).0
    });

    let struct_rust_names = allocate_module_struct_rust_names(&collector.struct_order);
    let mut reflected_structs = Vec::new();
    for name in &collector.struct_order {
        if let Some(members) = collector.structs.get(name)
            && let Some(rs) = reflect_rust_struct(
                name,
                members,
                &aliases,
                &collector.structs,
                &struct_rust_names,
                &consts,
            )
        {
            reflected_structs.push(rs);
        }
    }

    ReflectedShaderLayout {
        bindings,
        named_bindings,
        push_constant_bytes,
        push_constant_ty,
        structs: reflected_structs,
        entry_points: collector.entry_points,
        entry_point_stages: collector.entry_point_stages,
        wesl_imports: collector.wesl_imports,
        wesl_features: crate::wesl::parse_wesl_feature_flags(source),
    }
}

fn is_const_item(trimmed: &str) -> bool {
    let stripped = strip_leading_attrs_and_visibility(trimmed);
    stripped
        .strip_prefix(KW_CONST)
        .is_some_and(|rest| rest.starts_with(char::is_whitespace))
}

struct ReflectCollector<'a> {
    aliases: &'a BTreeMap<String, String>,
    consts: &'a BTreeMap<String, usize>,
    structs: BTreeMap<String, Vec<StructMember>>,
    struct_order: Vec<String>,
    bindings: Vec<BindingSlot>,
    named_bindings: Vec<(String, BindingSlot)>,
    conflicted_binding_names: std::collections::BTreeSet<String>,
    push_constant_ty: Option<String>,
    entry_points: Vec<String>,
    entry_point_stages: Vec<(String, ShaderStage)>,
    wesl_imports: Vec<String>,
    wesl_imports_set: std::collections::BTreeSet<String>,
}

impl<'a> ReflectCollector<'a> {
    const fn new(
        aliases: &'a BTreeMap<String, String>,
        consts: &'a BTreeMap<String, usize>,
    ) -> Self {
        Self {
            aliases,
            consts,
            structs: BTreeMap::new(),
            struct_order: Vec::new(),
            bindings: Vec::new(),
            named_bindings: Vec::new(),
            conflicted_binding_names: std::collections::BTreeSet::new(),
            push_constant_ty: None,
            entry_points: Vec::new(),
            entry_point_stages: Vec::new(),
            wesl_imports: Vec::new(),
            wesl_imports_set: std::collections::BTreeSet::new(),
        }
    }

    fn collect(&mut self, items: &[&str], inside_compound_block: bool) {
        for &raw_item in items {
            let trimmed = raw_item.trim().trim_end_matches(';').trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(compound_inner) = parse_compound_global_decl(trimmed) {
                let nested = split_wesl_module_items(compound_inner);
                self.collect(&nested, true);
                continue;
            }
            if !inside_compound_block {
                let imported = parse_wesl_import_paths(trimmed);
                if !imported.is_empty() {
                    for path in imported {
                        if self.wesl_imports_set.insert(path.clone()) {
                            self.wesl_imports.push(path);
                        }
                    }
                    continue;
                }
            }
            if let Some((ep, stage)) = parse_wgsl_entry_point(trimmed) {
                if !self.entry_points.contains(&ep) {
                    self.entry_points.push(ep.clone());
                    self.entry_point_stages.push((ep, stage));
                }
                continue;
            }
            if !inside_compound_block
                && let Some((name, members)) = parse_struct_decl(trimmed, self.consts)
            {
                if !self.struct_order.contains(&name) {
                    self.struct_order.push(name.clone());
                }
                self.structs.insert(name, members);
                continue;
            }
            if let Some((name, slot)) =
                parse_named_resource_binding(trimmed, self.aliases, self.consts)
            {
                if !self
                    .bindings
                    .iter()
                    .any(|ex| ex.group == slot.group && ex.binding == slot.binding)
                {
                    self.bindings.push(slot);
                }
                if !name.is_empty() {
                    let key_const = codegen::binding_const_ident(&name);
                    if let Some(pos) = self
                        .named_bindings
                        .iter()
                        .position(|(ex_name, _)| codegen::binding_const_ident(ex_name) == key_const)
                    {
                        if self
                            .named_bindings
                            .get(pos)
                            .is_some_and(|(ex_name, ex_slot)| ex_name != &name || *ex_slot != slot)
                        {
                            self.named_bindings.remove(pos);
                            self.conflicted_binding_names.insert(key_const);
                        }
                    } else if !self.conflicted_binding_names.contains(&key_const) {
                        self.named_bindings.push((name, slot));
                    }
                }
                continue;
            }
            if !inside_compound_block
                && !has_wesl_condcomp_attr(trimmed)
                && let Some(ty) = parse_push_constant_var(trimmed)
            {
                self.push_constant_ty = Some(ty);
            }
        }
    }
}

/// Extracts the inner body of a WESL compound global declaration (`@if(...) { ... }`).
fn parse_compound_global_decl(trimmed: &str) -> Option<&str> {
    let stripped = strip_leading_attrs_and_visibility(trimmed);
    let inner = stripped.strip_prefix('{')?.strip_suffix('}')?;
    Some(inner)
}

/// Assigns collision-free initial `rust_name` identifiers across all `struct` declarations
/// in a module (preventing e.g. `struct Params` + `struct ShaderParams` from sharing `ShaderParams`).
fn allocate_module_struct_rust_names(struct_order: &[String]) -> BTreeMap<String, String> {
    let mut used: std::collections::BTreeSet<String> = std::collections::BTreeSet::from([
        "Params".to_owned(),
        "ParamsBuilder".to_owned(),
        "EntryPoint".to_owned(),
    ]);
    let mut map = BTreeMap::new();
    // Pass 1: let non-reserved WGSL structs claim their exact normalized identifier first so a
    // user-declared `struct ShaderParams` keeps `ShaderParams` even if `struct Params` precedes it.
    for wgsl_name in struct_order {
        let candidate = sanitized_struct_rust_name(wgsl_name);
        if candidate == *wgsl_name && used.insert(candidate.clone()) {
            map.insert(wgsl_name.clone(), candidate);
        }
    }
    // Pass 2: assign prefixed names (`ShaderParams`, `ShaderParams2`, ...) to reserved or colliding names.
    for wgsl_name in struct_order {
        if map.contains_key(wgsl_name) {
            continue;
        }
        let preferred = sanitized_struct_rust_name(wgsl_name);
        if used.insert(preferred.clone()) {
            map.insert(wgsl_name.clone(), preferred);
            continue;
        }
        let base_pascal = ident_to_rust_pascal(wgsl_name);
        let stem = if base_pascal.is_empty() {
            "Struct"
        } else {
            base_pascal.as_str()
        };
        let prefixed = format!("Shader{stem}");
        if used.insert(prefixed.clone()) {
            map.insert(wgsl_name.clone(), prefixed);
            continue;
        }
        let mut suffix = 2_usize;
        loop {
            let candidate = format!("Shader{stem}{suffix}");
            if used.insert(candidate.clone()) {
                map.insert(wgsl_name.clone(), candidate);
                break;
            }
            suffix = suffix.saturating_add(1);
        }
    }
    map
}

/// Parses `@compute | @vertex | @fragment ... fn <name>(...) { ... }` into `Some(("<name>", stage))`.
fn parse_wgsl_entry_point(item: &str) -> Option<(String, ShaderStage)> {
    let open_brace = item.find('{')?;
    let sig = item.get(..open_brace)?.trim();
    let fn_pos = sig
        .match_indices(KW_FN)
        .find(|(idx, _)| {
            let before_ok = *idx == 0
                || sig
                    .as_bytes()
                    .get(idx.wrapping_sub(1))
                    .is_some_and(|b| b.is_ascii_whitespace() || *b == b')');
            let after_ok = sig
                .as_bytes()
                .get(idx.saturating_add(KW_FN.len()))
                .is_some_and(u8::is_ascii_whitespace);
            before_ok && after_ok
        })?
        .0;
    let fn_attrs = sig.get(..fn_pos)?;
    let stage = detect_stage_attribute(fn_attrs)?;
    let after_fn = sig.get(fn_pos.saturating_add(KW_FN.len())..)?.trim_start();
    let open_paren = after_fn.find('(')?;
    let ident = after_fn.get(..open_paren)?.trim();
    if !is_identifier(ident) {
        return None;
    }
    Some((ident.to_owned(), stage))
}

/// Scans `attrs` (before `fn`) for a standalone `@compute`, `@vertex`, or `@fragment` attribute.
fn detect_stage_attribute(attrs: &str) -> Option<ShaderStage> {
    let mut s = attrs;
    while let Some(at_pos) = s.find('@') {
        let after_at = s.get(at_pos.saturating_add(1)..).unwrap_or("").trim_start();
        let ident_len = after_at
            .find(|c: char| !is_identifier_char(c))
            .unwrap_or(after_at.len());
        let name = after_at.get(..ident_len).unwrap_or("");
        match name {
            STAGE_COMPUTE => return Some(ShaderStage::Compute),
            STAGE_VERTEX => return Some(ShaderStage::Vertex),
            STAGE_FRAGMENT => return Some(ShaderStage::Fragment),
            _ => {}
        }
        s = after_at.get(ident_len..).unwrap_or("");
    }
    None
}

/// Strips all `//` line comments and nested `/* ... */` block comments from `source`.
fn strip_all_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut comments = CommentState::new();
    for line in source.lines() {
        comments.for_each_code_segment(line, |seg| {
            out.push_str(seg);
            out.push(' ');
        });
        out.push('\n');
    }
    out
}

/// Parses `[public|private] struct Name { ... }` into `(Name, Vec<StructMember>)`, skipping
/// structs whose header or fields carry WESL `@if`/`@elif`/`@else` conditional attributes or
/// unresolvable `@align`/`@size` expressions (failing closed rather than corrupting layout).
fn parse_struct_decl(
    item: &str,
    consts: &BTreeMap<String, usize>,
) -> Option<(String, Vec<StructMember>)> {
    let open_brace = item.find('{')?;
    let close_brace = item.rfind('}')?;
    let raw_header = item.get(..open_brace)?.trim();
    if has_wesl_condcomp_attr(raw_header) {
        return None;
    }
    let header = strip_leading_attrs_and_visibility(raw_header);
    let after_kw = header.strip_prefix(KW_STRUCT)?;
    if !after_kw.starts_with(char::is_whitespace) {
        return None;
    }
    let after_struct = after_kw.trim();
    if !is_identifier(after_struct) {
        return None;
    }
    let body = item.get(open_brace.saturating_add(1)..close_brace)?;
    let mut members = Vec::new();
    for raw_field in split_top_level(body, ',') {
        let field = raw_field.trim();
        if field.is_empty() {
            continue;
        }
        let (attrs_and_name, ty_part) = field.split_once(':')?;
        if has_wesl_condcomp_attr(attrs_and_name) {
            return None;
        }
        let custom_align = match extract_attr_expr(attrs_and_name, ATTR_NAME_ALIGN) {
            Some(expr) => {
                let val = eval_usize_expr(expr, consts)?;
                if val == 0 || !val.is_power_of_two() {
                    return None;
                }
                Some(val)
            }
            None => None,
        };
        let custom_size = match extract_attr_expr(attrs_and_name, ATTR_NAME_SIZE) {
            Some(expr) => Some(eval_usize_expr(expr, consts)?),
            None => None,
        };
        let member_name = extract_member_name(attrs_and_name)?;
        members.push(StructMember {
            name: member_name.to_owned(),
            ty: ty_part.trim().to_owned(),
            custom_align,
            custom_size,
        });
    }
    Some((after_struct.to_owned(), members))
}

/// Extracts member name by stripping leading `@attribute` and `@attribute(...)` annotations
/// (supporting both parameterless attributes such as `@invariant` and balanced nested parentheses).
fn extract_member_name(attrs_and_name: &str) -> Option<&str> {
    let mut s = attrs_and_name.trim();
    while let Some(after_at) = s.strip_prefix('@') {
        let after_at = after_at.trim_start();
        let ident_len = after_at
            .find(|c: char| !is_identifier_char(c))
            .unwrap_or(after_at.len());
        if ident_len == 0 {
            return None;
        }
        let after_ident = after_at.get(ident_len..)?.trim_start();
        if after_ident.starts_with('(') {
            let close_end = find_balanced_paren_end(after_ident)?;
            s = after_ident.get(close_end..)?.trim();
        } else {
            s = after_ident;
        }
    }
    let name = s.trim();
    is_identifier(name).then_some(name)
}

/// Parses `[public|private] alias Name = Target` into `(Name, Target)`.
fn parse_alias_decl(item: &str) -> Option<(String, String)> {
    let stripped = strip_leading_attrs_and_visibility(item);
    let after_kw = stripped.strip_prefix(KW_ALIAS)?;
    if !after_kw.starts_with(char::is_whitespace) {
        return None;
    }
    let (name, target) = after_kw.trim_start().split_once('=')?;
    let name = name.trim();
    if !is_identifier(name) {
        return None;
    }
    Some((name.to_owned(), target.trim().to_owned()))
}

/// Parses `[public|private] const NAME [: Ty] = Expr` into `(NAME, usize)` when `Expr` evaluates to an integer.
fn parse_const_decl(item: &str, consts: &BTreeMap<String, usize>) -> Option<(String, usize)> {
    let stripped = strip_leading_attrs_and_visibility(item);
    let after_kw = stripped.strip_prefix(KW_CONST)?;
    if !after_kw.starts_with(char::is_whitespace) {
        return None;
    }
    let (lhs, rhs) = after_kw.trim_start().split_once('=')?;
    let name = lhs.split(':').next()?.trim();
    if !is_identifier(name) {
        return None;
    }
    let val = eval_usize_expr(rhs.trim(), consts)?;
    Some((name.to_owned(), val))
}

/// Resolves a WGSL type identifier through at most [`MAX_ALIAS_RESOLUTION_DEPTH`] `alias` hops.
fn resolve_alias_name(raw_ty: &str, aliases: &BTreeMap<String, String>) -> String {
    let mut ty = raw_ty.trim();
    for _ in 0..MAX_ALIAS_RESOLUTION_DEPTH {
        if let Some(target) = aliases.get(ty) {
            ty = target.trim();
        } else {
            break;
        }
    }
    ty.to_owned()
}

/// Classifies a handle-space resource binding (`texture_*`, `texture_storage_*`, `sampler*`)
/// from its WGSL type annotation, resolving type `alias` declarations.
fn classify_handle_binding(raw_ty: &str, aliases: &BTreeMap<String, String>) -> BindingAccess {
    let mut ty = raw_ty.trim().trim_end_matches(';').trim();
    for _ in 0..MAX_ALIAS_RESOLUTION_DEPTH {
        if let Some(target) = aliases.get(ty) {
            ty = target.trim();
        } else {
            break;
        }
    }
    if ty.starts_with(PREFIX_TEXTURE_STORAGE) {
        BindingAccess::StorageTexture
    } else if ty.starts_with(PREFIX_TEXTURE) {
        BindingAccess::Texture
    } else if ty == TYPE_SAMPLER || ty == TYPE_SAMPLER_COMPARISON {
        BindingAccess::Sampler
    } else {
        BindingAccess::StorageRead
    }
}

/// Parses `[public|private] const NAME [: Ty] = Expr` into `(NAME, usize)` for dialect collision checks.
pub(crate) fn parse_const_usize_for_dialect(
    item: &str,
    consts: &BTreeMap<String, usize>,
) -> Option<(String, usize)> {
    parse_const_decl(item, consts)
}

/// Parses `@group(G) @binding(B) ... var[<SPACE>] <name> : <ty>` into `(name, BindingSlot)`.
fn parse_named_resource_binding(
    item: &str,
    aliases: &BTreeMap<String, String>,
    consts: &BTreeMap<String, usize>,
) -> Option<(String, BindingSlot)> {
    let var_pos = find_var_keyword(item)?;
    let prefix = item.get(..var_pos)?;
    let group = extract_attr_u32_with_consts(prefix, ATTR_NAME_GROUP, consts)?;
    let binding = extract_attr_u32_with_consts(prefix, ATTR_NAME_BINDING, consts)?;

    let after_var = item
        .get(var_pos.saturating_add(KW_VAR.len())..)?
        .trim_start();
    let (explicit_access, after_space) = if let Some(rest) = after_var.strip_prefix('<') {
        let (space_inner, tail) = rest.split_once('>')?;
        let acc = if space_inner.split(',').any(|p| p.trim() == SPACE_UNIFORM) {
            Some(BindingAccess::Uniform)
        } else if space_inner.split(',').any(|p| p.trim() == SPACE_READ_WRITE) {
            Some(BindingAccess::StorageReadWrite)
        } else if space_inner.split(',').any(|p| p.trim() == SPACE_HANDLE) {
            None
        } else {
            Some(BindingAccess::StorageRead)
        };
        (acc, tail.trim_start())
    } else {
        (None, after_var)
    };

    let (raw_name, raw_ty) = after_space.split_once(':')?;
    let name = Some(raw_name.trim())
        .filter(|ident| is_identifier(ident))?
        .to_owned();
    let access = explicit_access.unwrap_or_else(|| classify_handle_binding(raw_ty, aliases));

    Some((
        name,
        BindingSlot {
            group,
            binding,
            access,
        },
    ))
}

/// Parses `var<push_constant> name: Type` or `var<immediate> name: Type` and returns `Type`.
fn parse_push_constant_var(item: &str) -> Option<String> {
    let var_pos = find_var_keyword(item)?;
    let after_var = item
        .get(var_pos.saturating_add(KW_VAR.len())..)?
        .trim_start();
    let (space_inner, after_close) = after_var.strip_prefix('<')?.split_once('>')?;
    let space = space_inner.trim();
    if space != PUSH_CONSTANT_SPELLING && space != IMMEDIATE_SPELLING {
        return None;
    }
    let (_name, ty) = after_close.split_once(':')?;
    let clean = ty.trim().trim_end_matches(';').trim();
    if clean.is_empty() {
        return None;
    }
    Some(clean.to_owned())
}

/// Finds the byte index of the standalone `var` keyword inside a module-scope item.
fn find_var_keyword(item: &str) -> Option<usize> {
    let mut cursor = 0_usize;
    while let Some(pos) = item.get(cursor..)?.find(KW_VAR) {
        let abs = cursor.saturating_add(pos);
        let before_ok = item
            .get(..abs)
            .and_then(|head| head.chars().next_back())
            .is_none_or(|c| !is_identifier_char(c));
        let after = item.get(abs.saturating_add(KW_VAR.len())..).unwrap_or("");
        let after_ok = after
            .chars()
            .next()
            .is_some_and(|c| c == '<' || c.is_whitespace());
        if before_ok && after_ok {
            return Some(abs);
        }
        cursor = abs.saturating_add(KW_VAR.len());
    }
    None
}

/// Scans `text` for `@ [whitespace] <attr_name> ( <expr> [,] )` and returns `<expr>` if present.
fn extract_attr_expr<'a>(text: &'a str, attr_name: &str) -> Option<&'a str> {
    let mut s = text;
    while let Some(at_pos) = s.find('@') {
        let after_at = s.get(at_pos.saturating_add(1)..).unwrap_or("").trim_start();
        let ident_len = after_at
            .find(|c: char| !is_identifier_char(c))
            .unwrap_or(after_at.len());
        if ident_len == 0 {
            s = after_at;
            continue;
        }
        let ident = after_at.get(..ident_len).unwrap_or("");
        let after_ident = after_at.get(ident_len..).unwrap_or("").trim_start();
        if ident == attr_name {
            if let Some(close_end) = find_balanced_paren_end(after_ident) {
                let raw_inner = after_ident.get(1..close_end.saturating_sub(1))?.trim();
                let clean_inner = raw_inner.strip_suffix(',').map_or(raw_inner, str::trim);
                return Some(clean_inner);
            }
            return Some("");
        }
        if after_ident.starts_with('(')
            && let Some(close_end) = find_balanced_paren_end(after_ident)
        {
            s = after_ident.get(close_end..).unwrap_or("");
        } else {
            s = after_ident;
        }
    }
    None
}

/// Evaluates `@<attr_name>(<expr>)` (supporting decimal, `0x` hex, `0i`/`0u`, parens, trailing `,`, and `const`s) to `u32`.
pub(crate) fn extract_attr_u32_with_consts(
    text: &str,
    attr_name: &str,
    consts: &BTreeMap<String, usize>,
) -> Option<u32> {
    let expr = extract_attr_expr(text, attr_name)?;
    if let Some(val) = eval_usize_expr(expr, consts) {
        return u32::try_from(val).ok();
    }
    parse_decimal_u32(expr.trim_end_matches(['u', 'i']))
}

#[cfg(test)]
mod tests;
