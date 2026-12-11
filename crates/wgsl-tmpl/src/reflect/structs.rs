//! Reflected `#[repr(C)]` Rust struct naming, transitive local-only analysis, and rendering.

use std::collections::{BTreeMap, BTreeSet};

use super::{ReflectedRustField, ReflectedRustStruct};

/// Module scope where a reflected struct definition is emitted, controlling which sibling
/// items are valid rustdoc intra-doc link targets.
#[derive(Clone, Copy)]
pub(super) enum ReflectedStructScope {
    /// Outer generated module (no sibling `Params`, `ParamsBuilder`, or `EntryPoint`).
    OuterModule,
    /// Per-kernel submodule (always defines `Params` and `ParamsBuilder`, and optionally `EntryPoint`).
    KernelModule { has_entry_point_enum: bool },
}

/// Allocates collision-free Rust names for all reflected structs against the module's
/// reserved items (`Params`, `ParamsBuilder`, `EntryPoint`) and declared `types:` enums.
pub(crate) fn resolve_struct_rust_names(
    structs: &[ReflectedRustStruct],
    declared_type_names: &[String],
) -> BTreeMap<String, String> {
    let mut reserved: BTreeSet<String> = declared_type_names.iter().cloned().collect();
    reserved.insert("Params".to_owned());
    reserved.insert("ParamsBuilder".to_owned());
    reserved.insert("Overrides".to_owned());
    reserved.insert("EntryPoint".to_owned());
    reserved.insert("WeslFeature".to_owned());

    let mut renames = BTreeMap::new();
    let mut used = reserved;
    for s in structs {
        if s.rust_name == s.wgsl_name && used.insert(s.rust_name.clone()) {
            renames.insert(s.rust_name.clone(), s.rust_name.clone());
        }
    }
    for s in structs {
        if renames.contains_key(&s.rust_name) {
            continue;
        }
        let preferred = s.rust_name.clone();
        if used.insert(preferred.clone()) {
            renames.insert(s.rust_name.clone(), preferred);
            continue;
        }
        let pascal = super::ident_to_rust_pascal(&s.wgsl_name);
        let base = if pascal.is_empty() {
            "Struct"
        } else {
            pascal.as_str()
        };
        let prefixed = format!("Shader{base}");
        if used.insert(prefixed.clone()) {
            renames.insert(s.rust_name.clone(), prefixed);
            continue;
        }
        let mut idx = 2_usize;
        loop {
            let candidate = format!("Shader{base}{idx}");
            if used.insert(candidate.clone()) {
                renames.insert(s.rust_name.clone(), candidate);
                break;
            }
            idx = idx.saturating_add(1);
        }
    }
    renames
}

/// Rewrites a generated field type referencing a renamed nested struct (`Foo` or `[Foo; N]`) or,
/// when `padded_prefix` is supplied for custom struct derives, a concrete `Vec3*` wrapper.
fn remap_rust_field_type(
    ty: &str,
    renames: &BTreeMap<String, String>,
    padded_prefix: Option<&str>,
) -> String {
    if let Some(mapped) = renames.get(ty) {
        return mapped.clone();
    }
    if let Some(pfx) = padded_prefix {
        match ty {
            "::wgsl_tmpl::PaddedVec3<f32>" => return format!("{pfx}::Vec3F32"),
            "::wgsl_tmpl::PaddedVec3<u32>" => return format!("{pfx}::Vec3U32"),
            "::wgsl_tmpl::PaddedVec3<i32>" => return format!("{pfx}::Vec3I32"),
            "::wgsl_tmpl::PaddedVec3F16" => return format!("{pfx}::Vec3F16"),
            _ => {}
        }
    }
    if let Some(inner) = ty.strip_prefix('[').and_then(|r| r.strip_suffix(']'))
        && let Some((elem, count)) = inner.rsplit_once(';')
    {
        let remapped_elem = remap_rust_field_type(elem.trim(), renames, padded_prefix);
        return format!("[{remapped_elem}; {}]", count.trim());
    }
    ty.to_owned()
}

/// Emits a self-contained `pub mod {mod_name}` providing concrete stride-padded `Vec3F32`,
/// `Vec3U32`, `Vec3I32`, and `Vec3F16` mirrors carrying `extra_derives` (such as
/// `bytemuck::Pod` + `bytemuck::Zeroable` or `serde::Serialize`) whenever any reflected struct
/// uses `array<vec3<T>, N>` alongside `EmbedConfig::with_struct_derives`.
#[must_use]
pub(crate) fn render_derived_padded_vec3_mod<'a>(
    mod_name: &str,
    all_structs: impl Iterator<Item = &'a ReflectedRustStruct>,
    extra_derives: &[String],
) -> String {
    let needs_external_trait = extra_derives.iter().any(|d| {
        !matches!(
            d.as_str(),
            "Default"
                | "core::default::Default"
                | "::core::default::Default"
                | "std::default::Default"
                | "::std::default::Default"
                | "PartialOrd"
                | "core::cmp::PartialOrd"
                | "::core::cmp::PartialOrd"
                | "Ord"
                | "core::cmp::Ord"
                | "::core::cmp::Ord"
        )
    });
    if !needs_external_trait {
        return String::new();
    }
    let mut has_float32 = false;
    let mut has_unsigned = false;
    let mut has_signed = false;
    let mut has_half = false;
    for s in all_structs {
        for f in &s.fields {
            match base_rust_field_type(&f.ty) {
                "::wgsl_tmpl::PaddedVec3<f32>" => has_float32 = true,
                "::wgsl_tmpl::PaddedVec3<u32>" => has_unsigned = true,
                "::wgsl_tmpl::PaddedVec3<i32>" => has_signed = true,
                "::wgsl_tmpl::PaddedVec3F16" => has_half = true,
                _ => {}
            }
        }
    }
    if !has_float32 && !has_unsigned && !has_signed && !has_half {
        return String::new();
    }
    let extra = extra_derives.join(", ");
    let mut items = Vec::new();
    for (enabled, name, lane, zero, eq_hash) in [
        (has_float32, "Vec3F32", "f32", "0.0", ""),
        (has_unsigned, "Vec3U32", "u32", "0", ", Eq, Hash"),
        (has_signed, "Vec3I32", "i32", "0", ", Eq, Hash"),
    ] {
        if !enabled {
            continue;
        }
        items.push(format!(
            "    /// Stride-padded 16-byte mirror of a WGSL `vec3<{lane}>` array element.\n\
             \x20   #[repr(C, align(16))]\n\
             \x20   #[derive(Debug, Clone, Copy, PartialEq{eq_hash}, {extra})]\n\
             \x20   pub struct {name} {{\n\
             \x20       /// Active `(x, y, z)` lanes at byte offsets `0..12`.\n\
             \x20       pub xyz: [{lane}; 3],\n\
             \x20       /// Explicit 4-byte WGSL stride padding lane at byte offset `12..16`.\n\
             \x20       pub pad: {lane},\n\
             \x20   }}\n\n\
             \x20   impl {name} {{\n\
             \x20       /// Constructs a stride-padded `vec3<{lane}>` with zeroed padding.\n\
             \x20       #[must_use]\n\
             \x20       pub const fn new(x: {lane}, y: {lane}, z: {lane}) -> Self {{\n\
             \x20           Self {{ xyz: [x, y, z], pad: {zero} }}\n\
             \x20       }}\n\n\
             \x20       /// Returns the active `[x, y, z]` components.\n\
             \x20       #[must_use]\n\
             \x20       pub const fn to_array(self) -> [{lane}; 3] {{\n\
             \x20           self.xyz\n\
             \x20       }}\n\
             \x20   }}\n\n\
             \x20   impl ::core::convert::From<[{lane}; 3]> for {name} {{\n\
             \x20       fn from(xyz: [{lane}; 3]) -> Self {{\n\
             \x20           Self {{ xyz, pad: {zero} }}\n\
             \x20       }}\n\
             \x20   }}\n\n\
             \x20   impl ::core::convert::From<::wgsl_tmpl::PaddedVec3<{lane}>> for {name} {{\n\
             \x20       fn from(v: ::wgsl_tmpl::PaddedVec3<{lane}>) -> Self {{\n\
             \x20           Self {{ xyz: v.xyz, pad: v.pad }}\n\
             \x20       }}\n\
             \x20   }}\n\n\
             \x20   impl ::core::convert::From<{name}> for ::wgsl_tmpl::PaddedVec3<{lane}> {{\n\
             \x20       fn from(v: {name}) -> Self {{\n\
             \x20           Self {{ xyz: v.xyz, pad: v.pad }}\n\
             \x20       }}\n\
             \x20   }}"
        ));
    }
    if has_half {
        items.push(format!(
            "    /// Stride-padded 8-byte mirror of a WGSL `vec3<f16>` array element (IEEE-754 `binary16` bits).\n\
             \x20   #[repr(C, align(8))]\n\
             \x20   #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, {extra})]\n\
             \x20   pub struct Vec3F16 {{\n\
             \x20       /// Active `(x, y, z)` IEEE-754 `binary16` bit lanes at byte offsets `0..6`.\n\
             \x20       pub xyz: [u16; 3],\n\
             \x20       /// Explicit 2-byte WGSL stride padding lane at byte offset `6..8`.\n\
             \x20       pub pad: u16,\n\
             \x20   }}\n\n\
             \x20   impl Vec3F16 {{\n\
             \x20       /// Constructs a stride-padded `vec3<f16>` from raw `binary16` lane bits.\n\
             \x20       #[must_use]\n\
             \x20       pub const fn from_bits(x: u16, y: u16, z: u16) -> Self {{\n\
             \x20           Self {{ xyz: [x, y, z], pad: 0 }}\n\
             \x20       }}\n\
             \x20   }}\n\n\
             \x20   impl ::core::convert::From<[u16; 3]> for Vec3F16 {{\n\
             \x20       fn from(xyz: [u16; 3]) -> Self {{\n\
             \x20           Self {{ xyz, pad: 0 }}\n\
             \x20       }}\n\
             \x20   }}\n\n\
             \x20   impl ::core::convert::From<::wgsl_tmpl::PaddedVec3F16> for Vec3F16 {{\n\
             \x20       fn from(v: ::wgsl_tmpl::PaddedVec3F16) -> Self {{\n\
             \x20           Self {{ xyz: v.xyz, pad: v.pad }}\n\
             \x20       }}\n\
             \x20   }}\n\n\
             \x20   impl ::core::convert::From<Vec3F16> for ::wgsl_tmpl::PaddedVec3F16 {{\n\
             \x20       fn from(v: Vec3F16) -> Self {{\n\
             \x20           Self {{ xyz: v.xyz, pad: v.pad }}\n\
             \x20       }}\n\
             \x20   }}"
        ));
    }
    format!(
        "/// Stride-padded `array<vec3<T>, N>` element mirrors carrying the configured custom struct derives.\n\
         pub mod {mod_name} {{\n\
         {}\n\
         }}\n",
        items.join("\n\n")
    )
}

/// Extracts the innermost scalar or struct identifier from a Rust field type such as
/// `[[f32; 4]; 3]` or `[MaterialSlab; 2]`.
#[must_use]
pub(crate) fn base_rust_field_type(mut ty: &str) -> &str {
    loop {
        let trimmed = ty.trim();
        if let Some(inner) = trimmed
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            && let Some((elem, _count)) = inner.rsplit_once(';')
        {
            ty = elem;
        } else {
            return trimmed;
        }
    }
}

/// Returns `true` when `ty` is a primitive Rust scalar or `wgsl_tmpl` stride-padded vector
/// emitted by WGSL struct reflection (requiring no local struct definition).
#[must_use]
pub(crate) fn is_primitive_reflected_type(ty: &str) -> bool {
    matches!(
        ty,
        "u8" | "u16"
            | "u32"
            | "u64"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "f32"
            | "f64"
            | "bool"
            | "::wgsl_tmpl::PaddedVec3<f32>"
            | "::wgsl_tmpl::PaddedVec3<u32>"
            | "::wgsl_tmpl::PaddedVec3<i32>"
            | "::wgsl_tmpl::PaddedVec3F16"
    )
}

/// Computes the transitive fixed-point set of reflected struct `rust_name`s that must stay
/// local to a kernel module rather than being hoisted to or re-exported from `super`.
///
/// A struct is local-only when:
/// - `renames` maps its `rust_name` to a different local identifier (e.g. `Mode -> ShaderMode`),
/// - `shared_struct_names` is `Some(shared)` and `s.rust_name` is absent from `shared`, OR
/// - any field's innermost type (unwrapping arbitrary nested `[T; N]` arrays) is itself
///   local-only (or, when `shared_struct_names` is `Some(shared)`, a non-primitive type
///   absent from `shared`).
#[must_use]
pub(crate) fn compute_local_only_structs<'a>(
    structs: &'a [ReflectedRustStruct],
    renames: &BTreeMap<String, String>,
    shared_struct_names: Option<&BTreeSet<&str>>,
) -> BTreeSet<&'a str> {
    let mut local_only: BTreeSet<&'a str> = BTreeSet::new();
    for s in structs {
        let is_renamed = renames
            .get(&s.rust_name)
            .is_some_and(|resolved| resolved != &s.rust_name);
        let is_non_shared =
            shared_struct_names.is_some_and(|shared| !shared.contains(s.rust_name.as_str()));
        if is_renamed || is_non_shared {
            local_only.insert(s.rust_name.as_str());
        }
    }
    loop {
        let before = local_only.len();
        for s in structs {
            if local_only.contains(s.rust_name.as_str()) {
                continue;
            }
            let references_local = s.fields.iter().any(|field| {
                let base = base_rust_field_type(&field.ty);
                local_only.contains(base)
                    || shared_struct_names.is_some_and(|shared| {
                        !is_primitive_reflected_type(base) && !shared.contains(base)
                    })
            });
            if references_local {
                local_only.insert(s.rust_name.as_str());
            }
        }
        if local_only.len() == before {
            break;
        }
    }
    local_only
}

/// Computes the natural `#[repr(C)]` Rust alignment of a struct's fields (looking up nested
/// reflected struct alignments from `struct_aligns`) so structs whose WGSL alignment exceeds
/// their fields' natural Rust alignment (e.g. `vec2h` `[u16; 2]` or `@align(4)` on an `f16`
/// struct) receive an explicit `align(N)`.
fn natural_rust_fields_align(
    fields: &[ReflectedRustField],
    struct_aligns: &BTreeMap<&str, usize>,
) -> usize {
    let mut max_align = 1_usize;
    for f in fields {
        let base = base_rust_field_type(&f.ty);
        let align = match base {
            "u8" | "i8" | "bool" => 1,
            "u16" | "i16" => 2,
            "u32" | "i32" | "f32" => 4,
            "u64" | "i64" | "f64" | "::wgsl_tmpl::PaddedVec3F16" => 8,
            "::wgsl_tmpl::PaddedVec3<f32>"
            | "::wgsl_tmpl::PaddedVec3<u32>"
            | "::wgsl_tmpl::PaddedVec3<i32>" => 16,
            other => struct_aligns.get(other).copied().unwrap_or(1),
        };
        max_align = max_align.max(align);
    }
    max_align
}

/// Renders a host-compatible `#[repr(C)]` struct definition and its compile-time layout helpers.
pub(super) fn render_reflected_struct(
    s: &ReflectedRustStruct,
    rust_name: &str,
    renames: &BTreeMap<String, String>,
    struct_aligns: &BTreeMap<&str, usize>,
    scope: ReflectedStructScope,
    extra_derives: &[String],
    padded_prefix: Option<&str>,
) -> String {
    let eq_hash = if s.has_floats { "" } else { ", Eq, Hash" };
    let extra = if extra_derives.is_empty() {
        String::new()
    } else {
        format!(", {}", extra_derives.join(", "))
    };
    let bools = s.fields.iter().filter(|f| f.ty == "bool").count();
    let expect_bools = if bools > crate::codegen::MAX_STRUCT_BOOLS {
        let attr_open = concat!("#", "[expect(");
        format!(
            "{attr_open}\n\
             \x20   clippy::struct_excessive_bools,\n\
             \x20   reason = \"WGSL/MSL `struct {}` declares {bools} `bool` fields; host mirror matches layout one for one\"\n\
             )]\n",
            s.wgsl_name
        )
    } else {
        String::new()
    };
    let natural_align = natural_rust_fields_align(&s.fields, struct_aligns);
    let repr = if s.align > 4 || s.align > natural_align {
        format!("#[repr(C, align({}))]", s.align)
    } else {
        "#[repr(C)]".to_owned()
    };
    let mut fields_str = String::new();
    for f in &s.fields {
        let field_ty = remap_rust_field_type(&f.ty, renames, padded_prefix);
        fields_str.push_str("    /// ");
        fields_str.push_str(&f.doc);
        fields_str.push_str("\n    ");
        fields_str.push_str(&f.ident);
        fields_str.push_str(": ");
        fields_str.push_str(&field_ty);
        fields_str.push_str(",\n");
    }
    let collision_note = if rust_name == s.wgsl_name {
        String::new()
    } else {
        match (scope, s.wgsl_name.as_str()) {
            (ReflectedStructScope::KernelModule { .. }, "Params") => {
                format!(" (renamed to `{rust_name}` to avoid collision with [`Params`])")
            }
            (ReflectedStructScope::KernelModule { .. }, "ParamsBuilder") => {
                format!(" (renamed to `{rust_name}` to avoid collision with [`ParamsBuilder`])")
            }
            (
                ReflectedStructScope::KernelModule {
                    has_entry_point_enum: true,
                },
                "EntryPoint",
            ) => format!(" (renamed to `{rust_name}` to avoid collision with [`EntryPoint`])"),
            (_, other) => format!(" (renamed to `{rust_name}` to avoid collision with `{other}`)"),
        }
    };
    let size_lit = crate::names::format_usize_literal(s.size);
    let align_lit = crate::names::format_usize_literal(s.align);
    format!(
        "/// Reflected host-compatible Rust representation of WGSL `struct {name}`{collision_note}.\n\
         {expect_bools}\
         {repr}\n\
         #[derive(Debug, Clone, Copy, PartialEq{eq_hash}{extra})]\n\
         pub struct {rust_name} {{\n\
         {fields_str}\
         }}\n\n\
         impl {rust_name} {{\n\
         \x20   /// Exact W3C WGSL byte size of `struct {name}`.\n\
         \x20   pub const WGSL_SIZE: usize = {size_lit};\n\n\
         \x20   /// Exact W3C WGSL byte alignment of `struct {name}`.\n\
         \x20   pub const WGSL_ALIGN: usize = {align_lit};\n\n\
         \x20   /// Compile-time assertion that host `#[repr(C)]` type `T` matches both\n\
         \x20   /// [`Self::WGSL_SIZE`] and [`Self::WGSL_ALIGN`].\n\
         \x20   ///\n\
         \x20   /// # Panics\n\
         \x20   ///\n\
         \x20   /// Panics if `size_of::<T>() != Self::WGSL_SIZE` or `align_of::<T>() != Self::WGSL_ALIGN`.\n\
         \x20   pub const fn assert_host_layout<T>() {{\n\
         \x20       assert!(\n\
         \x20           ::core::mem::size_of::<T>() == Self::WGSL_SIZE,\n\
         \x20           \"host struct size does not match reflected WGSL_SIZE\",\n\
         \x20       );\n\
         \x20       assert!(\n\
         \x20           ::core::mem::align_of::<T>() == Self::WGSL_ALIGN,\n\
         \x20           \"host struct alignment does not match reflected WGSL_ALIGN\",\n\
         \x20       );\n\
         \x20   }}\n\n\
         \x20   /// Compile-time assertion that host buffer type `T` matches [`Self::WGSL_SIZE`].\n\
         \x20   ///\n\
         \x20   /// # Panics\n\
         \x20   ///\n\
         \x20   /// Panics if `size_of::<T>() != Self::WGSL_SIZE`.\n\
         \x20   pub const fn assert_host_size<T>() {{\n\
         \x20       assert!(\n\
         \x20           ::core::mem::size_of::<T>() == Self::WGSL_SIZE,\n\
         \x20           \"host struct size does not match reflected WGSL_SIZE\",\n\
         \x20       );\n\
         \x20   }}\n\
         }}\n\n",
        name = s.wgsl_name,
    )
}

/// Renders a hoisted outer-module reflected `#[repr(C)]` struct plus its compile-time
/// size and alignment assertion.
#[must_use]
pub(crate) fn render_shared_reflected_struct(
    s: &ReflectedRustStruct,
    struct_aligns: &BTreeMap<&str, usize>,
    extra_derives: &[String],
    padded_mod: Option<&str>,
) -> String {
    let empty_renames = BTreeMap::new();
    let struct_def = render_reflected_struct(
        s,
        &s.rust_name,
        &empty_renames,
        struct_aligns,
        ReflectedStructScope::OuterModule,
        extra_derives,
        padded_mod,
    );
    format!(
        "{struct_def}\
         const _: () = {name}::assert_host_layout::<{name}>();\n",
        name = s.rust_name,
    )
}
