//! Rendering of module-level constants, domain enums, `Params`, and `TEST_MATRIX` hooks.

use super::{
    ALL_KERNEL_SOURCES_CONST, ALL_KERNELS_CONST, BINDINGS_CONST, FRAGMENTS_CONST, Fragment, INDENT,
    KERNEL_MATRIX_ENTRY_TYPE, Kernel, MAX_STRUCT_BOOLS, NAME_CONST, OVERRIDES_CONST, PARAMS_TYPE,
    POINT_BINDINGS_CONST, POINT_PUSH_CONSTANT_BYTES_CONST, PRECOMPILED_POINTS_CONST,
    PUSH_CONSTANT_BYTES_CONST, SOURCE_CONST, TEST_MATRIX_CONST, builder, indent,
    lower::{Field, rust_module_ident, screaming_to_pascal},
};
use crate::{
    build_support::PrecompiledPointsMode,
    error::Result,
    header::{SourceLanguage, TMPL_WGSL_EXTENSION, source_language},
    param::{ScalarType, ScalarValue, TypeParam, WgslType, format_value_domain},
};

/// Depth at which a `Template` setter call sits inside `Params::template_uncached`.
const BINDING_INDENT_LEVELS: usize = 3;

/// Renders the `ALL_KERNEL_SOURCES` constant listing `(NAME, SOURCE)` for every top-level kernel.
pub(super) fn render_all_kernel_sources(kernels: &[Kernel<'_>]) -> Result<String> {
    let mut entries = Vec::with_capacity(kernels.len());
    for kernel in kernels {
        let module = rust_module_ident(kernel.name)?;
        entries.push(format!(
            "{INDENT}({module}::{NAME_CONST}, {module}::{SOURCE_CONST}),"
        ));
    }
    let joined = entries.join("\n");
    Ok(indent(&format!(
        "/// Every top-level kernel's `(NAME, SOURCE)` pair, so cross-kernel `//!include`s\n\
 /// can be resolved automatically during test-matrix validation.\n\
         pub const {ALL_KERNEL_SOURCES_CONST}: &[(&str, &str)] = &[\n\
         {joined}\n\
         ];\n"
    )))
}

/// Renders `KernelMatrixEntry` and `ALL_KERNELS`.
pub(super) fn render_all_kernels(kernels: &[Kernel<'_>]) -> Result<String> {
    let mut entries = Vec::with_capacity(kernels.len());
    for kernel in kernels {
        let module = rust_module_ident(kernel.name)?;
        entries.push(format!(
            "{INDENT}{KERNEL_MATRIX_ENTRY_TYPE} {{\n\
             {INDENT}{INDENT}name: {module}::{NAME_CONST},\n\
             {INDENT}{INDENT}point_count: {module}::{TEST_MATRIX_CONST}.len(),\n\
             {INDENT}{INDENT}render_point: {module}::render_test_point,\n\
             {INDENT}{INDENT}bindings: {module}::{BINDINGS_CONST},\n\
             {INDENT}{INDENT}push_constant_bytes: {module}::{PUSH_CONSTANT_BYTES_CONST},\n\
             {INDENT}{INDENT}point_bindings: {module}::{POINT_BINDINGS_CONST},\n\
             {INDENT}{INDENT}point_push_constant_bytes: {module}::{POINT_PUSH_CONSTANT_BYTES_CONST},\n\
             {INDENT}}},"
        ));
    }
    let joined = entries.join("\n");
    Ok(indent(&format!(
        "/// Metadata and test-matrix expansion hook for one kernel in [`{ALL_KERNELS_CONST}`].\n\
         #[derive(Debug, Clone, Copy)]\n\
         pub struct {KERNEL_MATRIX_ENTRY_TYPE} {{\n\
         {INDENT}/// The kernel's file stem and module name.\n\
         {INDENT}pub name: &'static str,\n\
         {INDENT}/// Number of parameter combinations in the kernel's `{TEST_MATRIX_CONST}`.\n\
         {INDENT}pub point_count: usize,\n\
         {INDENT}/// Expands the `index`-th point in the kernel's `{TEST_MATRIX_CONST}`.\n\
         {INDENT}pub render_point: fn(usize) -> ::wgsl_tmpl::Result<::std::string::String>,\n\
         {INDENT}/// Resource bindings (`@group(G) @binding(B)`) of the kernel's primary configuration (`{BINDINGS_CONST}`).\n\
         {INDENT}pub bindings: &'static [::wgsl_tmpl::BindingSlot],\n\
         {INDENT}/// Push-constant byte size of the kernel's primary configuration (`{PUSH_CONSTANT_BYTES_CONST}`).\n\
         {INDENT}pub push_constant_bytes: usize,\n\
         {INDENT}/// Resource bindings for each `{TEST_MATRIX_CONST}` point (`{POINT_BINDINGS_CONST}[index]`).\n\
         {INDENT}pub point_bindings: &'static [&'static [::wgsl_tmpl::BindingSlot]],\n\
         {INDENT}/// Push-constant byte size for each `{TEST_MATRIX_CONST}` point (`{POINT_PUSH_CONSTANT_BYTES_CONST}[index]`).\n\
         {INDENT}pub point_push_constant_bytes: &'static [usize],\n\
         }}\n\
         \n\
 /// Every top-level kernel in this directory, paired with its `test-matrix:` points.\n\
         pub const {ALL_KERNELS_CONST}: &[{KERNEL_MATRIX_ENTRY_TYPE}] = &[\n\
         {joined}\n\
         ];\n"
    )))
}

/// Renders the `FRAGMENTS` constant every generated `Params::template` splices in.
pub(super) fn render_fragments(fragments: &[Fragment<'_>]) -> String {
    let entries = fragments
        .iter()
        .map(|fragment| {
            let name = fragment.name;
            let include_expr = super::render_include_str_expr(fragment.path);
            format!("{INDENT}({name:?}, {include_expr}),")
        })
        .collect::<Vec<_>>()
        .join("\n");

    indent(&format!(
        "/// Every shared fragment under `include/`, as `&[(name, source)]`.\n\
 ///\n\
 /// Not a hand-written list: it is the directory listing, so a fragment becomes\n\
 /// available to `//!include` the moment the file exists, and every generated\n\
 /// template registers all of them. Forgetting to wire one up is not a failure\n\
 /// mode that exists.\n\
         pub const {FRAGMENTS_CONST}: &[(&str, &str)] = &[\n\
         {entries}\n\
         ];\n"
    ))
}

/// Renders the re-export of a domain enum hoisted to the outer module because every
/// kernel declaring it agrees on its variants.
pub(super) fn render_shared_type_reexport(type_name: &str) -> String {
    format!(
        "/// The declared domain of the `{type_name}` type parameter (shared with [`super::{type_name}`]).\n\
         pub use super::{type_name};\n"
    )
}

/// Renders the enum that is the domain of one `types:` declaration (covering built-in
/// [`WgslType`] variants and optional user-defined `struct <Ident>` variants).
pub(super) fn render_type_enum(unit: &str, param: &TypeParam, extra_derives: &str) -> String {
    let name = &param.name;
    let domain = param.domain();
    let all_bindings = param.all_bindings();

    let variants = all_bindings
        .iter()
        .map(|binding| {
            let ident = binding.rust_variant_ident();
            let wgsl = binding.as_wgsl_str();
            format!("{INDENT}/// Binds `alias {name} = {wgsl};`.\n{INDENT}{ident},")
        })
        .collect::<Vec<_>>()
        .join("\n");

    let all_elems = all_bindings
        .iter()
        .map(|b| format!("Self::{}", b.rust_variant_ident()))
        .collect::<Vec<_>>()
        .join(", ");

    let as_str_arms = all_bindings
        .iter()
        .map(|b| {
            let ident = b.rust_variant_ident();
            let wgsl = b.as_wgsl_str();
            format!("{INDENT}{INDENT}{INDENT}Self::{ident} => {wgsl:?},")
        })
        .collect::<Vec<_>>()
        .join("\n");

    let name_lits = all_bindings
        .iter()
        .map(|b| format!("{:?}", b.as_wgsl_str()))
        .collect::<Vec<_>>()
        .join(", ");

    let enum_pairs: Vec<(String, String)> = all_bindings
        .iter()
        .map(|b| (b.rust_variant_ident(), b.as_wgsl_str().to_owned()))
        .collect();
    let display_and_parse =
        super::enums::render_enum_display_and_from_str(name, &enum_pairs, false);

    if param.has_struct_variants() {
        let to_binding_arms = all_bindings
            .iter()
            .map(|b| {
                let ident = b.rust_variant_ident();
                match b {
                    crate::param::TypeBinding::Builtin(ty) => {
                        let ty_id = ty.rust_variant_ident();
                        format!(
                            "{INDENT}{INDENT}{INDENT}Self::{ident} => ::wgsl_tmpl::TypeBinding::Builtin(::wgsl_tmpl::WgslType::{ty_id}),"
                        )
                    }
                    crate::param::TypeBinding::Struct(st) => format!(
                        "{INDENT}{INDENT}{INDENT}Self::{ident} => ::wgsl_tmpl::TypeBinding::Struct({st:?}.to_owned()),"
                    ),
                }
            })
            .collect::<Vec<_>>()
            .join("\n");

        return format!(
            "/// The declared domain of the `{name}` type parameter: `enum({domain})`.\n\
             ///\n\
             /// Declared at line {line}, spanning built-in and user-defined `struct` types.\n\
             #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash{extra_derives})]\n\
             pub enum {name} {{\n\
             {variants}\n\
             }}\n\n\
             impl {name} {{\n\
             {INDENT}/// Every variant in `{name}`'s declared domain.\n\
             {INDENT}pub const ALL: &'static [Self] = &[{all_elems}];\n\n\
             {INDENT}/// Every variant spelling in declaration order (matching `md-tmpl`).\n\
             {INDENT}pub const VARIANT_NAMES: &'static [&'static str] = &[{name_lits}];\n\n\
             {INDENT}/// Returns the WGSL/WESL spelling of this variant (matching `md-tmpl`).\n\
             {INDENT}#[must_use]\n\
             {INDENT}pub const fn as_str(self) -> &'static str {{\n\
             {INDENT}{INDENT}match self {{\n\
             {as_str_arms}\n\
             {INDENT}{INDENT}}}\n\
             {INDENT}}}\n\n\
             {INDENT}/// Returns the WGSL/WESL type identifier bound by this variant.\n\
             {INDENT}#[must_use]\n\
             {INDENT}pub const fn as_wgsl_str(self) -> &'static str {{\n\
             {INDENT}{INDENT}self.as_str()\n\
             {INDENT}}}\n\n\
             {INDENT}/// Converts this variant into a [`::wgsl_tmpl::TypeBinding`].\n\
             {INDENT}#[must_use]\n\
             {INDENT}pub fn to_type_binding(self) -> ::wgsl_tmpl::TypeBinding {{\n\
             {INDENT}{INDENT}match self {{\n\
             {to_binding_arms}\n\
             {INDENT}{INDENT}}}\n\
             {INDENT}}}\n\
             }}\n\n\
             {display_and_parse}",
            line = param.line,
        );
    }

    let to_wgsl = arms(&param.variants, |variant| {
        let ident = variant.rust_variant_ident();
        format!("Self::{ident} => ::wgsl_tmpl::WgslType::{ident},")
    });
    let from_wgsl = arms(&param.variants, |variant| {
        let ident = variant.rust_variant_ident();
        format!("::wgsl_tmpl::WgslType::{ident} => ::core::result::Result::Ok(Self::{ident}),")
    });
    let line_lit = crate::names::format_usize_literal(param.line);
    let fallback = if param.variants.len() == WgslType::ALL.len() {
        String::new()
    } else {
        format!(
            "\n{INDENT}{INDENT}{INDENT}other => ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
             {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
             {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
             {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::TypeNotInDomain {{\n\
             {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {name:?}.to_owned(),\n\
             {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: other.as_str().to_owned(),\n\
             {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}domain: {domain:?}.to_owned(),\n\
             {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
             {INDENT}{INDENT}{INDENT})),"
        )
    };

    format!(
        "/// The declared domain of the `{name}` type parameter: `enum({domain})`.\n\
 ///\n\
 /// Declared at line {line}. Binding `{name}` to a type outside this set is not\n\
 /// representable, so [`::wgsl_tmpl::ErrorKind::TypeNotInDomain`] can only arise\n\
 /// where a dynamically chosen type enters, through [`TryFrom`].\n\
         #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash{extra_derives})]\n\
         pub enum {name} {{\n\
         {variants}\n\
         }}\n\
         \n\
         impl {name} {{\n\
         {INDENT}/// Every variant in `{name}`'s declared domain.\n\
         {INDENT}pub const ALL: &'static [Self] = &[{all_elems}];\n\
         \n\
         {INDENT}/// Every variant spelling in declaration order (matching `md-tmpl`).\n\
         {INDENT}pub const VARIANT_NAMES: &'static [&'static str] = &[{name_lits}];\n\
         \n\
         {INDENT}/// Returns the WGSL/WESL spelling of this variant (matching `md-tmpl`).\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn as_str(self) -> &'static str {{\n\
         {INDENT}{INDENT}match self {{\n\
         {as_str_arms}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\
         \n\
         {INDENT}/// Returns the WGSL/WESL spelling of this variant.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn as_wgsl_str(self) -> &'static str {{\n\
         {INDENT}{INDENT}self.as_str()\n\
         {INDENT}}}\n\
         \n\
         {INDENT}/// Returns the WGSL type this variant binds.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn to_wgsl_type(self) -> ::wgsl_tmpl::WgslType {{\n\
         {INDENT}{INDENT}match self {{\n\
         {to_wgsl}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\
         }}\n\
         \n\
         {display_and_parse}\n\
         impl ::core::convert::From<{name}> for ::wgsl_tmpl::WgslType {{\n\
         {INDENT}fn from(value: {name}) -> Self {{\n\
         {INDENT}{INDENT}value.to_wgsl_type()\n\
         {INDENT}}}\n\
         }}\n\
         \n\
         impl ::core::convert::TryFrom<::wgsl_tmpl::WgslType> for {name} {{\n\
         {INDENT}type Error = ::wgsl_tmpl::Error;\n\
         \n\
         {INDENT}/// Narrows a dynamically chosen WGSL type to this parameter's domain.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::TypeNotInDomain`] if `value` is not\n\
         {INDENT}/// one of `{domain}`.\n\
         {INDENT}fn try_from(\n\
         {INDENT}{INDENT}value: ::wgsl_tmpl::WgslType,\n\
         {INDENT}) -> ::core::result::Result<Self, Self::Error> {{\n\
         {INDENT}{INDENT}match value {{\n\
         {from_wgsl}{fallback}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\
         }}\n",
        line = param.line,
    )
}

/// Renders the `Params` struct: one field per declaration, in declaration order.
pub(super) fn render_params_struct(unit: &str, fields: &[Field], extra_derives: &str) -> String {
    let bools = fields.iter().filter(|field| field.is_bool).count();
    let expect = if bools > MAX_STRUCT_BOOLS {
        let attr_open = concat!("#", "[expect(");
        format!(
            "{attr_open}\n\
             {INDENT}clippy::struct_excessive_bools,\n\
             {INDENT}reason = \"`{unit}` declares {bools} `bool` parameters; the struct \
             mirrors the template's declarations one for one\"\n\
             )]\n"
        )
    } else {
        String::new()
    };

    let eq = if fields.iter().any(|field| field.blocks_eq) {
        ""
    } else {
        ", Eq, Hash"
    };

    let rendered = fields
        .iter()
        .map(|field| {
            let doc = &field.doc;
            let ident = &field.ident;
            let ty = &field.ty;
            format!("{INDENT}/// {doc}\n{INDENT}pub {ident}: {ty},")
        })
        .collect::<Vec<_>>()
        .join("\n");
    let body = if rendered.is_empty() {
        String::new()
    } else {
        format!("{rendered}\n")
    };

    let unit_label = if unit.contains('.') {
        unit.to_owned()
    } else {
        format!("{unit}{TMPL_WGSL_EXTENSION}")
    };

    format!(
        "/// Every declaration of `{unit_label}`, bound.\n\
 ///\n\
 /// Build one with [`{PARAMS_TYPE}::builder`], which will not compile until every\n\
 /// required declaration is bound, or with a struct literal, which will not\n\
 /// compile unless every field is given. There is deliberately no `Default`: a\n\
 /// required parameter has no sensible stand-in, and `..Default::default` would\n\
 /// be exactly the silent fallback this type exists to rule out.\n\
 ///\n\
 /// Derive a variant from an existing value with `{PARAMS_TYPE} {{ .., ..base }}`\n\
 /// — the base is itself a fully bound value, so nothing can be left out that way\n\
 /// either.\n\
         {expect}\
         #[derive(Debug, Clone, Copy, PartialEq{eq}{extra_derives})]\n\
         pub struct {PARAMS_TYPE} {{\n\
         {body}}}\n"
    )
}

/// Input descriptor for [`render_value_enum`] (shared by `params:` and `overrides:`).
#[derive(Clone, Copy)]
pub(super) struct ValueEnumSpec<'a> {
    pub(super) unit: &'a str,
    pub(super) name: &'a str,
    pub(super) decl_kw: &'a str,
    pub(super) line: usize,
    pub(super) ty: ScalarType,
    pub(super) variants: &'a [ScalarValue],
}

/// Renders a `#[repr(u32)]` / `#[repr(i32)]` closed-domain value enum for a `params:` or
/// `overrides:` declaration annotated `<u32|i32> enum(...)`.
pub(super) fn render_value_enum(spec: ValueEnumSpec<'_>, extra_derives: &str) -> String {
    let unit = spec.unit;
    let raw = spec.name;
    let decl_kw = spec.decl_kw;
    let ty = spec.ty;
    let variants = spec.variants;
    let enum_name = screaming_to_pascal(raw);
    let repr_ty = ty.as_rust_str();
    let domain = format_value_domain(variants);

    let variant_lines = variants
        .iter()
        .filter_map(|&val| {
            let ident = val.rust_value_variant_ident()?;
            let lit = val.to_rust_literal();
            let wgsl = val.to_wgsl_literal();
            Some(format!(
                "{INDENT}/// Binds `{decl_kw} {raw}: {ty} = {wgsl};`.\n{INDENT}{ident} = {lit},",
            ))
        })
        .collect::<Vec<_>>()
        .join("\n");

    let all_elems = variants
        .iter()
        .filter_map(|&val| {
            val.rust_value_variant_ident()
                .map(|id| format!("Self::{id}"))
        })
        .collect::<Vec<_>>()
        .join(", ");

    let try_arms = variants
        .iter()
        .filter_map(|&val| {
            let ident = val.rust_value_variant_ident()?;
            let lit = val.to_rust_literal();
            Some(format!(
                "{INDENT}{INDENT}{INDENT}{lit} => ::core::result::Result::Ok(Self::{ident}),"
            ))
        })
        .collect::<Vec<_>>()
        .join("\n");

    let value_pairs: Vec<(String, String)> = variants
        .iter()
        .filter_map(|&val| {
            let ident = val.rust_value_variant_ident()?;
            Some((ident, crate::param::format_bare_scalar(val)))
        })
        .collect();
    let name_lits = value_pairs
        .iter()
        .map(|(_id, s)| format!("{s:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    let as_str_arms = value_pairs
        .iter()
        .map(|(id, s)| format!("{INDENT}{INDENT}{INDENT}Self::{id} => {s:?},"))
        .collect::<Vec<_>>()
        .join("\n");
    let display_and_parse =
        super::enums::render_enum_display_and_from_str(&enum_name, &value_pairs, false);

    let line_lit = crate::names::format_usize_literal(spec.line);
    format!(
        "/// Closed value domain of `{raw}`: `{ty} enum({domain})`.\n\
         #[repr({repr_ty})]\n\
         #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash{extra_derives})]\n\
         pub enum {enum_name} {{\n\
         {variant_lines}\n\
         }}\n\
         \n\
         impl {enum_name} {{\n\
         {INDENT}/// Every legal value in this closed domain.\n\
         {INDENT}pub const ALL: &'static [Self] = &[{all_elems}];\n\
         \n\
         {INDENT}/// Every variant literal string in declaration order (matching `md-tmpl`).\n\
         {INDENT}pub const VARIANT_NAMES: &'static [&'static str] = &[{name_lits}];\n\
         \n\
         {INDENT}/// Returns the decimal string representation of this variant (matching `md-tmpl`).\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn as_str(self) -> &'static str {{\n\
         {INDENT}{INDENT}match self {{\n\
         {as_str_arms}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\
         \n\
         {INDENT}/// Returns the underlying `{repr_ty}` constant value.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn get(self) -> {repr_ty} {{\n\
         {INDENT}{INDENT}self as {repr_ty}\n\
         {INDENT}}}\n\
         }}\n\
         \n\
         {display_and_parse}\n\
         impl ::core::convert::From<{enum_name}> for {repr_ty} {{\n\
         {INDENT}fn from(value: {enum_name}) -> Self {{\n\
         {INDENT}{INDENT}value.get()\n\
         {INDENT}}}\n\
         }}\n\
         \n\
         impl ::core::convert::TryFrom<{repr_ty}> for {enum_name} {{\n\
         {INDENT}type Error = ::wgsl_tmpl::Error;\n\
         \n\
         {INDENT}/// Narrows a dynamically chosen `{repr_ty}` into this parameter's closed domain.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::ValueNotInDomain`] if `value` is not in `{domain}`.\n\
         {INDENT}fn try_from(value: {repr_ty}) -> ::core::result::Result<Self, Self::Error> {{\n\
         {INDENT}{INDENT}match value {{\n\
         {try_arms}\n\
         {INDENT}{INDENT}{INDENT}other => ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
         {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::ValueNotInDomain {{\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {raw:?}.to_owned(),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: ::std::format!(\"{{other}}\"),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}domain: {domain:?}.to_owned(),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
         {INDENT}{INDENT}{INDENT})),\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\
         }}\n",
    )
}

/// Renders `pub const OVERRIDES: &[::wgsl_tmpl::OverrideSpec]` for a kernel module.
pub(super) fn render_overrides_const(kernel: &Kernel<'_>) -> String {
    if kernel.header.overrides.is_empty() {
        return format!(
            "/// Pipeline-overridable specialization constants declared under `overrides:`.\n\
             pub const {OVERRIDES_CONST}: &[::wgsl_tmpl::OverrideSpec] = &[];\n"
        );
    }
    let entries = kernel
        .header
        .overrides
        .values()
        .map(|ov| {
            let ty_variant = match ov.ty {
                ScalarType::U32 => "U32",
                ScalarType::I32 => "I32",
                ScalarType::F32 => "F32",
                ScalarType::F16 => "F16",
                ScalarType::Bool => "Bool",
            };
            let default_expr = match ov.default {
                Some(val) => {
                    let val_ctor = match val {
                        ScalarValue::U32(_) => "U32",
                        ScalarValue::I32(_) => "I32",
                        ScalarValue::F32(_) => "F32",
                        ScalarValue::F16(_) => "F16",
                        ScalarValue::Bool(_) => "Bool",
                    };
                    format!(
                        "::core::option::Option::Some(::wgsl_tmpl::ScalarValue::{val_ctor}({}))",
                        val.to_rust_literal()
                    )
                }
                None => "::core::option::Option::None".to_owned(),
            };
            let id_lit = crate::names::format_u32_literal(ov.id);
            format!(
                "{INDENT}::wgsl_tmpl::OverrideSpec {{\n\
                 {INDENT}{INDENT}name: {name:?},\n\
                 {INDENT}{INDENT}id: {id_lit}u32,\n\
                 {INDENT}{INDENT}ty: ::wgsl_tmpl::ScalarType::{ty_variant},\n\
                 {INDENT}{INDENT}default: {default_expr},\n\
                 {INDENT}}},",
                name = ov.name,
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "/// Pipeline-overridable specialization constants declared under `overrides:`.\n\
         pub const {OVERRIDES_CONST}: &[::wgsl_tmpl::OverrideSpec] = &[\n\
         {entries}\n\
         ];\n"
    )
}

/// Renders the `impl Params` block: the bindings, and the expansion entry points.
pub(super) fn render_params_impl(
    kernel: &Kernel<'_>,
    fields: &[Field],
    has_fragments: bool,
    sibling_kernel_mods: &[String],
    library_paths: &[String],
    mode: PrecompiledPointsMode,
) -> String {
    let includes_chain = super::enums::render_includes_chain(
        has_fragments,
        sibling_kernel_mods,
        library_paths,
        BINDING_INDENT_LEVELS,
    );
    let mut bindings = String::new();
    for field in fields {
        push_indented_line(&mut bindings, BINDING_INDENT_LEVELS, &field.binding);
    }

    let (uncached_receiver, uncached_call) = if fields.is_empty() {
        ("", "Self::template_uncached()")
    } else {
        ("self", "self.template_uncached()")
    };

    let lang = source_language(kernel.unit).unwrap_or(SourceLanguage::Wgsl);
    let default_dialect_path = match lang {
        SourceLanguage::Wgsl => "::wgsl_tmpl::TargetDialect::Vulkan",
        SourceLanguage::Wesl => "::wgsl_tmpl::TargetDialect::Wesl",
        SourceLanguage::Msl => "::wgsl_tmpl::TargetDialect::Msl",
        SourceLanguage::Glsl => "::wgsl_tmpl::TargetDialect::Glsl",
    };
    let mut dialect_chain = String::new();
    if lang != SourceLanguage::Wgsl {
        push_indented_line(
            &mut dialect_chain,
            BINDING_INDENT_LEVELS,
            &format!(".with_default_dialect({default_dialect_path})"),
        );
    }
    let compiled_method = super::enums::render_compiled_ir_methods(
        kernel.unit,
        default_dialect_path,
        has_fragments,
        sibling_kernel_mods,
        library_paths,
        uncached_receiver,
        &bindings,
    );
    let bind_call = if fields.is_empty() {
        "Self::bind_compiled()?"
    } else {
        "self.bind_compiled()?"
    };
    let uncached_expand = format!("{bind_call}.expand()");

    let mut validity_checks: Vec<String> = Vec::new();
    for f in fields {
        let id = &f.ident;
        if f.is_f16 {
            validity_checks.push(format!(
                "self.{id}.is_finite() && self.{id}.abs() <= ::wgsl_tmpl::param::F16_MAX_FINITE"
            ));
        } else if f.blocks_eq {
            validity_checks.push(format!("self.{id}.is_finite()"));
        }
        if let Some(ref r) = f.range_spec {
            validity_checks.push(r.check_expr.clone());
        }
    }
    let is_valid_body = if validity_checks.is_empty() {
        "let Self { .. } = self;\n        true".to_owned()
    } else {
        validity_checks.join(" && ")
    };
    let has_float_fields = fields.iter().any(|f| f.blocks_eq);
    let point_match_expr: String = if has_float_fields {
        fields
            .iter()
            .map(|f| {
                let id = &f.ident;
                if f.blocks_eq {
                    format!("self.{id}.to_bits() == point.{id}.to_bits()")
                } else {
                    format!("self.{id} == point.{id}")
                }
            })
            .collect::<Vec<_>>()
            .join(" && ")
    } else {
        "*point == self".to_owned()
    };
    let precompiled_lookup_body = if has_float_fields {
        format!(
            "{INDENT}{INDENT}let idx = {TEST_MATRIX_CONST}.iter().position(|point| {point_match_expr})?;\n\
             {INDENT}{INDENT}{PRECOMPILED_POINTS_CONST}.get(idx)?.expanded_for(dialect)"
        )
    } else {
        format!(
            "{INDENT}{INDENT}::wgsl_tmpl::PrecompiledPoint::lookup(\n\
             {INDENT}{INDENT}{INDENT}&self,\n\
             {INDENT}{INDENT}{INDENT}{TEST_MATRIX_CONST},\n\
             {INDENT}{INDENT}{INDENT}{PRECOMPILED_POINTS_CONST},\n\
             {INDENT}{INDENT}{INDENT}dialect,\n\
             {INDENT}{INDENT})"
        )
    };
    let dialect_guard =
        super::extras::render_dialect_guard(kernel.unit, lang, &format!("{INDENT}{INDENT}"));
    let validate_method = super::extras::render_validate_method(kernel.unit, fields);
    let cache_and_feature_methods =
        super::extras::render_params_cache_and_feature_methods(default_dialect_path);
    let reload_methods = super::enums::render_reload_and_into_methods(
        fields,
        has_fragments,
        sibling_kernel_mods,
        library_paths,
        default_dialect_path,
        &dialect_guard,
    );

    let builder_ctor = builder::render_builder_ctor(fields);
    let expansion_methods = match mode {
        PrecompiledPointsMode::Lazy => render_lazy_expansion_methods(
            fields.is_empty(),
            uncached_call,
            bind_call,
            &uncached_expand,
            &dialect_guard,
            None,
        ),
        PrecompiledPointsMode::Always => render_precompiled_expansion_methods(
            default_dialect_path,
            uncached_call,
            bind_call,
            &uncached_expand,
            &point_match_expr,
            &dialect_guard,
            None,
        ),
        PrecompiledPointsMode::TestOnly => format!(
            "{}\n{}",
            render_precompiled_expansion_methods(
                default_dialect_path,
                uncached_call,
                bind_call,
                &uncached_expand,
                &point_match_expr,
                &dialect_guard,
                Some("#[cfg(test)]"),
            ),
            render_lazy_expansion_methods(
                fields.is_empty(),
                uncached_call,
                bind_call,
                &uncached_expand,
                &dialect_guard,
                Some("#[cfg(not(test))]"),
            ),
        ),
    };

    format!(
        "impl {PARAMS_TYPE} {{\n\
         {builder_ctor}\n\
         {INDENT}/// Returns `true` when every float field is finite (within `f16` range when `f16`)\n\
         {INDENT}/// and every range-bounded field satisfies its declared frontmatter bounds.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn is_valid(self) -> bool {{\n\
         {INDENT}{INDENT}{is_valid_body}\n\
         {INDENT}}}\n\
         \n\
         {validate_method}\
         \n\
         {INDENT}/// Builds a runtime [`::wgsl_tmpl::Template`] without scanning [`{TEST_MATRIX_CONST}`].\n\
         {INDENT}fn template_uncached({uncached_receiver}) -> ::wgsl_tmpl::Template {{\n\
         {INDENT}{INDENT}::wgsl_tmpl::Template::new({SOURCE_CONST}){dialect_chain}{includes_chain}{bindings}\n\
         {INDENT}}}\n\
         \n\
         {compiled_method}\
         {INDENT}/// Looks up the build-time precompiled shader for `(self, dialect)` in\n\
         {INDENT}/// [`{TEST_MATRIX_CONST}`] / [`{PRECOMPILED_POINTS_CONST}`] without allocating\n\
         {INDENT}/// or constructing a [`::wgsl_tmpl::Template`].\n\
         {INDENT}///\n\
         {INDENT}/// Returns `None` in `O(1)` when [`{PRECOMPILED_POINTS_CONST}`] is empty;\n\
         {INDENT}/// call [`{PARAMS_TYPE}::expand`] or [`{PARAMS_TYPE}::expand_for`] to expand\n\
         {INDENT}/// from [`{SOURCE_CONST}`] on demand.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub fn precompiled_for(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::core::option::Option<::wgsl_tmpl::ExpandedShader> {{\n\
         {precompiled_lookup_body}\n\
         {INDENT}}}\n\
         \n\
         {expansion_methods}\
         {reload_methods}\
         {cache_and_feature_methods}\
         }}\n"
    )
}

/// Renders slim runtime-expanding `template`, `expand`, and `expand_for` methods.
fn render_lazy_expansion_methods(
    fields_empty: bool,
    uncached_call: &str,
    bind_call: &str,
    uncached_expand: &str,
    dialect_guard: &str,
    cfg_attr: Option<&str>,
) -> String {
    let cfg_line = cfg_attr.map_or_else(String::new, |attr| format!("{INDENT}{attr}\n"));
    let consume_self = if fields_empty {
        format!("{INDENT}{INDENT}let Self {{ .. }} = self;\n")
    } else {
        String::new()
    };

    format!(
        "{INDENT}/// Binds every declaration onto a runtime [`::wgsl_tmpl::Template`].\n\
         {cfg_line}\
         {INDENT}#[must_use]\n\
         {INDENT}pub fn template(self) -> ::wgsl_tmpl::Template {{\n\
         {consume_self}\
         {INDENT}{INDENT}{uncached_call}\n\
         {INDENT}}}\n\
         \n\
         {INDENT}/// Expands the template for its native default dialect.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns a [`::wgsl_tmpl::Error`] for a range/assert/body problem.\n\
         {cfg_line}\
         {INDENT}pub fn expand(self) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
         {consume_self}\
         {INDENT}{INDENT}{uncached_expand}\n\
         {INDENT}}}\n\
         \n\
         {INDENT}/// Expands the template and lowers address-space syntax for `dialect`.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand`], or if `dialect` is incompatible with this shader's source language.\n\
         {cfg_line}\
         {INDENT}pub fn expand_for(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::wgsl_tmpl::ExpandedShader> {{\n\
         {dialect_guard}\
         {consume_self}\
         {INDENT}{INDENT}{bind_call}.expand_for(dialect)\n\
         {INDENT}}}\n"
    )
}

/// Renders `PRECOMPILED_POINTS`-backed `template`, `expand`, and `expand_for` methods.
fn render_precompiled_expansion_methods(
    default_dialect_path: &str,
    uncached_call: &str,
    bind_call: &str,
    uncached_expand: &str,
    point_match_expr: &str,
    dialect_guard: &str,
    cfg_attr: Option<&str>,
) -> String {
    let cfg_line = cfg_attr.map_or_else(String::new, |attr| format!("{INDENT}{attr}\n"));

    format!(
        "{INDENT}/// Binds every declaration onto a runtime [`::wgsl_tmpl::Template`].\n\
         {INDENT}///\n\
         {INDENT}/// When `self` matches a build-time [`{TEST_MATRIX_CONST}`] entry, the returned\n\
         {INDENT}/// template is pre-populated with its [`{PRECOMPILED_POINTS_CONST}`] so\n\
         {INDENT}/// [`::wgsl_tmpl::Template::expand_for`] resolves in O(1) without runtime parsing.\n\
         {cfg_line}\
         {INDENT}#[must_use]\n\
         {INDENT}pub fn template(self) -> ::wgsl_tmpl::Template {{\n\
         {INDENT}{INDENT}let mut tmpl = {uncached_call};\n\
         {INDENT}{INDENT}if let ::core::option::Option::Some(pre) = {TEST_MATRIX_CONST}\n\
         {INDENT}{INDENT}{INDENT}.iter()\n\
         {INDENT}{INDENT}{INDENT}.position(|point| {point_match_expr})\n\
         {INDENT}{INDENT}{INDENT}.and_then(|idx| {PRECOMPILED_POINTS_CONST}.get(idx))\n\
         {INDENT}{INDENT}{{\n\
         {INDENT}{INDENT}{INDENT}tmpl = tmpl.with_precompiled(*pre);\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}{INDENT}tmpl\n\
         {INDENT}}}\n\
         \n\
         {INDENT}/// Expands the template for its native default dialect.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns a [`::wgsl_tmpl::Error`] for a range/assert/body problem.\n\
         {cfg_line}\
         {INDENT}pub fn expand(self) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
         {INDENT}{INDENT}if let ::core::option::Option::Some(expanded) =\n\
         {INDENT}{INDENT}{INDENT}self.precompiled_for({default_dialect_path})\n\
         {INDENT}{INDENT}{{\n\
         {INDENT}{INDENT}{INDENT}return ::core::result::Result::Ok(expanded.into_string());\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}{INDENT}{uncached_expand}\n\
         {INDENT}}}\n\
         \n\
         {INDENT}/// Expands the template and lowers address-space syntax for `dialect`.\n\
         {INDENT}///\n\
         {INDENT}/// When `self` matches a [`{TEST_MATRIX_CONST}`] entry, returns a zero-allocation\n\
         {INDENT}/// borrowed [`::wgsl_tmpl::ExpandedShader`] directly from [`{PRECOMPILED_POINTS_CONST}`].\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand`], or if `dialect` is incompatible with this shader's source language.\n\
         {cfg_line}\
         {INDENT}pub fn expand_for(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::wgsl_tmpl::ExpandedShader> {{\n\
         {dialect_guard}\
         {INDENT}{INDENT}if let ::core::option::Option::Some(expanded) = self.precompiled_for(dialect) {{\n\
         {INDENT}{INDENT}{INDENT}return ::core::result::Result::Ok(expanded);\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}{INDENT}{bind_call}.expand_for(dialect)\n\
         {INDENT}}}\n"
    )
}

/// Renders `TEST_MATRIX` and `render_test_point` for one kernel module.
pub(super) fn render_test_matrix(
    kernel: &Kernel<'_>,
    fields: &[Field],
    library_paths: &[String],
    mode: PrecompiledPointsMode,
) -> String {
    let mut lib_includes = String::new();
    for lib_path in library_paths {
        push_indented_line(
            &mut lib_includes,
            2,
            &format!(".include_all({lib_path}.iter().copied())"),
        );
    }
    let entries = if kernel.header.test_matrix.is_empty() {
        format!("{INDENT}{PARAMS_TYPE} {{}},")
    } else {
        kernel
            .header
            .test_matrix
            .iter()
            .map(|point| {
                let field_inits = fields
                    .iter()
                    .filter_map(|field| {
                        let ident = &field.ident;
                        if field.is_type {
                            let ty = &field.ty;
                            if let Some(variant) = point.types.get(&field.raw_name) {
                                Some(format!("{ident}: {ty}::{}", variant.rust_variant_ident()))
                            } else {
                                point.struct_types.get(&field.raw_name).map(|st| {
                                    let var_id = crate::reflect::sanitized_type_variant_ident(st);
                                    format!("{ident}: {ty}::{var_id}")
                                })
                            }
                        } else if let Some(enum_ty) = &field.value_enum_type {
                            point.params.get(&field.raw_name).and_then(|val| {
                                if let Some(var_name) = kernel
                                    .header
                                    .params
                                    .get(&field.raw_name)
                                    .and_then(|vp| vp.constraint.symbolic_variant(*val))
                                {
                                    let rust_var = crate::reflect::ident_to_rust_pascal(var_name);
                                    Some(format!("{ident}: {enum_ty}::{rust_var}"))
                                } else {
                                    val.rust_value_variant_ident()
                                        .map(|variant| format!("{ident}: {enum_ty}::{variant}"))
                                }
                            })
                        } else {
                            point
                                .params
                                .get(&field.raw_name)
                                .map(|val| format!("{ident}: {}", val.to_rust_literal()))
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                if field_inits.is_empty() {
                    format!("{INDENT}{PARAMS_TYPE} {{}},")
                } else {
                    format!("{INDENT}{PARAMS_TYPE} {{ {field_inits} }},")
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    };

    let default_dialect_path = match source_language(kernel.unit).unwrap_or(SourceLanguage::Wgsl) {
        SourceLanguage::Wgsl => "::wgsl_tmpl::TargetDialect::Vulkan",
        SourceLanguage::Wesl => "::wgsl_tmpl::TargetDialect::Wesl",
        SourceLanguage::Msl => "::wgsl_tmpl::TargetDialect::Msl",
        SourceLanguage::Glsl => "::wgsl_tmpl::TargetDialect::Glsl",
    };
    let precompiled_ret = match source_language(kernel.unit).unwrap_or(SourceLanguage::Wgsl) {
        SourceLanguage::Wgsl => format!(
            "{INDENT}if let ::core::option::Option::Some(src) = {PRECOMPILED_POINTS_CONST}\n\
             {INDENT}{INDENT}.get(index)\n\
             {INDENT}{INDENT}.and_then(|pre| (!pre.vulkan_source.is_empty()).then_some(pre.vulkan_source))\n\
             {INDENT}{{\n\
             {INDENT}{INDENT}return ::core::result::Result::Ok(src.to_owned());\n\
             {INDENT}}}"
        ),
        SourceLanguage::Wesl => format!(
            "{INDENT}if let ::core::option::Option::Some(src) = {PRECOMPILED_POINTS_CONST}.get(index).and_then(|pre| pre.wesl_source) {{\n\
             {INDENT}{INDENT}return ::core::result::Result::Ok(src.to_owned());\n\
             {INDENT}}}"
        ),
        SourceLanguage::Msl => format!(
            "{INDENT}if let ::core::option::Option::Some(src) = {PRECOMPILED_POINTS_CONST}.get(index).and_then(|pre| pre.msl_source) {{\n\
             {INDENT}{INDENT}return ::core::result::Result::Ok(src.to_owned());\n\
             {INDENT}}}"
        ),
        SourceLanguage::Glsl => format!(
            "{INDENT}if let ::core::option::Option::Some(src) = {PRECOMPILED_POINTS_CONST}.get(index).and_then(|pre| pre.glsl_source) {{\n\
             {INDENT}{INDENT}return ::core::result::Result::Ok(src.to_owned());\n\
             {INDENT}}}"
        ),
    };

    let fallback_expand = if fields.is_empty() {
        format!(
            "{INDENT}if index >= {TEST_MATRIX_CONST}.len() {{\n\
             {INDENT}{INDENT}return ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
             {INDENT}{INDENT}{INDENT}{NAME_CONST},\n\
             {INDENT}{INDENT}{INDENT}0usize,\n\
             {INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::InvalidHeaderSyntax {{\n\
             {INDENT}{INDENT}{INDENT}{INDENT}message: ::std::format!(\"test-matrix index {{index}} out of bounds\"),\n\
             {INDENT}{INDENT}{INDENT}}},\n\
             {INDENT}{INDENT}));\n\
             {INDENT}}}\n\
             {INDENT}{PARAMS_TYPE}::template_uncached()\n\
             {INDENT}{INDENT}.include_all(super::{ALL_KERNEL_SOURCES_CONST}.iter().copied()){lib_includes}\n\
             {INDENT}{INDENT}.expand_for({default_dialect_path})\n\
             {INDENT}{INDENT}.map(::wgsl_tmpl::ExpandedShader::into_string)"
        )
    } else {
        format!(
            "{INDENT}let point = {TEST_MATRIX_CONST}.get(index).copied().ok_or_else(|| {{\n\
             {INDENT}{INDENT}::wgsl_tmpl::Error::new(\n\
             {INDENT}{INDENT}{INDENT}{NAME_CONST},\n\
             {INDENT}{INDENT}{INDENT}0usize,\n\
             {INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::InvalidHeaderSyntax {{\n\
             {INDENT}{INDENT}{INDENT}{INDENT}message: ::std::format!(\"test-matrix index {{index}} out of bounds\"),\n\
             {INDENT}{INDENT}{INDENT}}},\n\
             {INDENT}{INDENT})\n\
             {INDENT}}})?;\n\
             {INDENT}point\n\
             {INDENT}{INDENT}.template_uncached()\n\
             {INDENT}{INDENT}.include_all(super::{ALL_KERNEL_SOURCES_CONST}.iter().copied()){lib_includes}\n\
             {INDENT}{INDENT}.expand_for({default_dialect_path})\n\
             {INDENT}{INDENT}.map(::wgsl_tmpl::ExpandedShader::into_string)"
        )
    };

    let render_fn_doc = format!(
        "/// Expands [`{TEST_MATRIX_CONST}`] entry `index` with all sibling kernels and fragments registered.\n\
         ///\n\
         /// # Errors\n\
         ///\n\
         /// Returns a [`::wgsl_tmpl::Error`] if `index` is out of bounds or expansion fails.\n"
    );
    let render_fn = match mode {
        PrecompiledPointsMode::Lazy => format!(
            "{render_fn_doc}\
             pub fn render_test_point(index: usize) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
             {fallback_expand}\n\
             }}\n"
        ),
        PrecompiledPointsMode::Always => format!(
            "{render_fn_doc}\
             pub fn render_test_point(index: usize) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
             {precompiled_ret}\n\
             {fallback_expand}\n\
             }}\n"
        ),
        PrecompiledPointsMode::TestOnly => format!(
            "{render_fn_doc}\
             #[cfg(test)]\n\
             pub fn render_test_point(index: usize) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
             {precompiled_ret}\n\
             {fallback_expand}\n\
             }}\n\
             \n\
             {render_fn_doc}\
             #[cfg(not(test))]\n\
             pub fn render_test_point(index: usize) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
             {fallback_expand}\n\
             }}\n"
        ),
    };

    format!(
        "/// Parameter combinations declared in the template's `test-matrix:` frontmatter.\n\
         pub const {TEST_MATRIX_CONST}: &[{PARAMS_TYPE}] = &[\n\
         {entries}\n\
         ];\n\
         \n\
         {render_fn}"
    )
}

/// Appends `text` to `out` on a fresh line, indented `levels` deep.
pub(super) fn push_indented_line(out: &mut String, levels: usize, text: &str) {
    out.push('\n');
    for _ in 0..levels {
        out.push_str(INDENT);
    }
    out.push_str(text);
}

/// Renders one `match` arm per variant, indented three levels.
fn arms(variants: &[WgslType], render: impl Fn(WgslType) -> String) -> String {
    variants
        .iter()
        .map(|variant| format!("{INDENT}{INDENT}{INDENT}{}", render(*variant)))
        .collect::<Vec<_>>()
        .join("\n")
}
