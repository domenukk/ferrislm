//! `md-tmpl`-compatible enum, `consts:`, and hot-reload code generation helpers.

use std::collections::{BTreeMap, BTreeSet};

use super::{
    FRAGMENTS_CONST, Fragment, INDENT, KERNEL_MATRIX_ENTRY_TYPE, Kernel, NAME_CONST, PARAMS_TYPE,
    SOURCE_CONST,
    lower::{Field, screaming_to_pascal},
};
use crate::{
    header::Header,
    param::{TypeParam, ValueConstraint, format_symbolic_domain},
};

/// Collected `(unit, line, variants)` descriptor for a shared symbolic unit enum hoisted to the
/// root module.
pub(super) struct SharedSymbolicEnum {
    pub(super) unit: String,
    pub(super) line: usize,
    pub(super) variants: Vec<String>,
}

/// Renders `Display` and case-insensitive `FromStr` implementations matching `md-tmpl` unit enums.
///
/// Requires the target enum to implement `pub const VARIANT_NAMES: &'static [&'static str]` and
/// `pub const fn as_str(self) -> &'static str`.
#[must_use]
pub(crate) fn render_enum_display_and_from_str(
    enum_name: &str,
    pairs: &[(String, String)],
    case_insensitive: bool,
) -> String {
    let exact_arms = pairs
        .iter()
        .map(|(variant, text)| {
            format!(
                "{INDENT}{INDENT}{INDENT}{text:?} => ::core::result::Result::Ok(Self::{variant}),"
            )
        })
        .collect::<Vec<_>>()
        .join("\n");

    let fallback_arm = if case_insensitive {
        let mut lower_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (_variant, text) in pairs {
            *lower_counts.entry(text.to_ascii_lowercase()).or_insert(0) += 1;
        }
        let mut lower_arms = Vec::new();
        for (variant, text) in pairs {
            let lower = text.to_ascii_lowercase();
            if lower != *text && lower_counts.get(&lower) == Some(&1) {
                lower_arms.push(format!(
                    "{INDENT}{INDENT}{INDENT}{INDENT}{lower:?} => ::core::result::Result::Ok(Self::{variant}),"
                ));
            }
        }
        if lower_arms.is_empty() {
            format!(
                "{INDENT}{INDENT}{INDENT}unknown => ::core::result::Result::Err(::std::format!(\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}\"unknown {enum_name} variant {{unknown:?}}: expected one of [{{}}]\",\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}Self::VARIANT_NAMES.join(\", \"),\n\
                 {INDENT}{INDENT}{INDENT})),"
            )
        } else {
            format!(
                "{INDENT}{INDENT}{INDENT}unknown => match unknown.to_ascii_lowercase().as_str() {{\n\
                 {arms}\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}_ => ::core::result::Result::Err(::std::format!(\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}\"unknown {enum_name} variant {{unknown:?}}: expected one of [{{}}]\",\n\
                 {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}Self::VARIANT_NAMES.join(\", \"),\n\
                 {INDENT}{INDENT}{INDENT}{INDENT})),\n\
                 {INDENT}{INDENT}{INDENT}}},",
                arms = lower_arms.join("\n"),
            )
        }
    } else {
        format!(
            "{INDENT}{INDENT}{INDENT}unknown => ::core::result::Result::Err(::std::format!(\n\
             {INDENT}{INDENT}{INDENT}{INDENT}\"unknown {enum_name} variant {{unknown:?}}: expected one of [{{}}]\",\n\
             {INDENT}{INDENT}{INDENT}{INDENT}Self::VARIANT_NAMES.join(\", \"),\n\
             {INDENT}{INDENT}{INDENT})),"
        )
    };

    format!(
        "impl ::core::fmt::Display for {enum_name} {{\n\
         {INDENT}fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {{\n\
         {INDENT}{INDENT}f.write_str(self.as_str())\n\
         {INDENT}}}\n\
         }}\n\n\
         impl ::core::str::FromStr for {enum_name} {{\n\
         {INDENT}type Err = ::std::string::String;\n\n\
         {INDENT}fn from_str(s: &str) -> ::core::result::Result<Self, Self::Err> {{\n\
         {INDENT}{INDENT}match s {{\n\
         {exact_arms}\n\
         {fallback_arm}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\
         }}\n"
    )
}

/// Renders a symbolic unit enum (`types: - BlendMode = enum(Normal, Multiply)` or inline
/// `params: - FILTER = enum(Nearest, Linear)`) with full `md-tmpl` parity (`ALL`, `VARIANT_NAMES`,
/// `as_str`, `Display`, `FromStr`) plus zero-cost `#[repr(u32)]` GPU discriminant conversion
/// (`get`, `From<E> for u32`, `TryFrom<u32>`).
#[must_use]
pub(super) fn render_symbolic_enum(
    unit: &str,
    enum_name: &str,
    line: usize,
    variants: &[String],
    extra_derives: &str,
) -> String {
    let domain = format_symbolic_domain(variants);
    let mut variant_defs = Vec::with_capacity(variants.len());
    let mut all_elems = Vec::with_capacity(variants.len());
    let mut name_lits = Vec::with_capacity(variants.len());
    let mut as_str_arms = Vec::with_capacity(variants.len());
    let mut try_arms = Vec::with_capacity(variants.len());
    let mut pairs = Vec::with_capacity(variants.len());

    for (idx, variant) in variants.iter().enumerate() {
        let Some(disc) = crate::param::usize_to_u32_opt(idx) else {
            continue;
        };
        let disc_lit = crate::names::format_u32_literal(disc);
        let rust_var = crate::reflect::ident_to_rust_pascal(variant);
        variant_defs.push(format!(
            "{INDENT}/// Variant `{variant}` (`{disc_lit}u`).\n{INDENT}{rust_var} = {disc_lit},"
        ));
        all_elems.push(format!("Self::{rust_var}"));
        name_lits.push(format!("{variant:?}"));
        as_str_arms.push(format!(
            "{INDENT}{INDENT}{INDENT}Self::{rust_var} => {variant:?},"
        ));
        try_arms.push(format!(
            "{INDENT}{INDENT}{INDENT}{disc_lit} => ::core::result::Result::Ok(Self::{rust_var}),"
        ));
        pairs.push((rust_var, variant.clone()));
    }

    let line_lit = crate::names::format_usize_literal(line);
    let display_and_parse = render_enum_display_and_from_str(enum_name, &pairs, true);

    format!(
        "/// Symbolic enum `{enum_name}` over `enum({domain})`.\n\
         #[repr(u32)]\n\
         #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash{extra_derives})]\n\
         pub enum {enum_name} {{\n\
         {defs}\n\
         }}\n\n\
         impl {enum_name} {{\n\
         {INDENT}/// All variants in declaration order.\n\
         {INDENT}pub const ALL: &'static [Self] = &[{all}];\n\n\
         {INDENT}/// All variant names in declaration order (matching `md-tmpl`).\n\
         {INDENT}pub const VARIANT_NAMES: &'static [&'static str] = &[{names}];\n\n\
         {INDENT}/// Returns the variant name as a static string slice.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn as_str(self) -> &'static str {{\n\
         {INDENT}{INDENT}match self {{\n\
         {str_arms}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\n\
         {INDENT}/// Returns the zero-based `u32` GPU discriminant for this variant.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn get(self) -> u32 {{\n\
         {INDENT}{INDENT}self as u32\n\
         {INDENT}}}\n\
         }}\n\n\
         {display_and_parse}\n\
         impl ::core::convert::AsRef<str> for {enum_name} {{\n\
         {INDENT}fn as_ref(&self) -> &str {{\n\
         {INDENT}{INDENT}self.as_str()\n\
         {INDENT}}}\n\
         }}\n\n\
         impl ::core::convert::From<{enum_name}> for u32 {{\n\
         {INDENT}fn from(value: {enum_name}) -> Self {{\n\
         {INDENT}{INDENT}value.get()\n\
         {INDENT}}}\n\
         }}\n\n\
         impl ::core::convert::TryFrom<u32> for {enum_name} {{\n\
         {INDENT}type Error = ::wgsl_tmpl::Error;\n\n\
         {INDENT}fn try_from(value: u32) -> ::core::result::Result<Self, Self::Error> {{\n\
         {INDENT}{INDENT}match value {{\n\
         {try_arms}\n\
         {INDENT}{INDENT}{INDENT}other => ::core::result::Result::Err(::wgsl_tmpl::Error::new(\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{line_lit}usize,\n\
         {INDENT}{INDENT}{INDENT}{INDENT}::wgsl_tmpl::ErrorKind::ValueNotInDomain {{\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}name: {enum_name:?}.to_owned(),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}actual: ::std::format!(\"{{other}}\"),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{INDENT}domain: {domain:?}.to_owned(),\n\
         {INDENT}{INDENT}{INDENT}{INDENT}}},\n\
         {INDENT}{INDENT}{INDENT})),\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\
         }}\n",
        defs = variant_defs.join("\n"),
        all = all_elems.join(", "),
        names = name_lits.join(", "),
        str_arms = as_str_arms.join("\n"),
        try_arms = try_arms.join("\n"),
    )
}

/// Collects every distinct symbolic enum `(enum_name -> (line, variants))` declared or referenced
/// inside a single `header`.
#[must_use]
pub(crate) fn header_symbolic_enums(header: &Header) -> BTreeMap<String, (usize, Vec<String>)> {
    let mut out: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    for sym in header.enums.values() {
        out.insert(sym.name.clone(), (sym.line, sym.variants.clone()));
    }
    let mut record = |decl_name: &str, line: usize, constraint: &ValueConstraint| {
        if let ValueConstraint::Symbolic {
            type_name,
            variants,
        } = constraint
        {
            let enum_name = type_name
                .clone()
                .unwrap_or_else(|| screaming_to_pascal(decl_name));
            out.entry(enum_name)
                .or_insert_with(|| (line, variants.clone()));
        }
    };
    for c in header.consts.values() {
        record(&c.name, c.line, &c.constraint);
    }
    for p in header.params.values() {
        record(&p.name, p.line, &p.constraint);
    }
    for ov in header.overrides.values() {
        record(&ov.name, ov.line, &ov.constraint);
    }
    out
}

/// Collects symbolic unit enums declared in shared `include/` fragments or shared with identical
/// variant order across two or more kernels, hoisting them once to the root module.
#[must_use]
pub(super) fn collect_shared_symbolic_enums(
    kernels: &[Kernel<'_>],
    fragments: &[Fragment<'_>],
    shared_types: &BTreeMap<&str, (&str, &TypeParam)>,
    shared_value_enum_names: &BTreeSet<&str>,
) -> BTreeMap<String, SharedSymbolicEnum> {
    let mut candidates: BTreeMap<String, (usize, Option<SharedSymbolicEnum>)> = BTreeMap::new();
    let blocked = |name: &str| {
        name == KERNEL_MATRIX_ENTRY_TYPE
            || shared_types.contains_key(name)
            || shared_value_enum_names.contains(name)
    };

    // Named `types:` symbolic enums declared in `include/` fragments hoist immediately (count = 2),
    // using their already-parsed headers (so fragments referencing `FragmentLibrary` or sibling
    // kernels never fail isolated re-parsing), cancelling on any cross-file conflict.
    let mut record_frag_header = |stem: &str, hdr: &Header| {
        for sym in hdr.enums.values() {
            if blocked(&sym.name) {
                continue;
            }
            match candidates.get_mut(&sym.name) {
                None => {
                    candidates.insert(
                        sym.name.clone(),
                        (
                            2,
                            Some(SharedSymbolicEnum {
                                unit: stem.to_owned(),
                                line: sym.line,
                                variants: sym.variants.clone(),
                            }),
                        ),
                    );
                }
                Some((count, slot)) => {
                    *count = count.saturating_add(1);
                    if let Some(first) = slot.as_ref()
                        && first.variants != sym.variants
                    {
                        *slot = None;
                    }
                }
            }
        }
    };
    for frag in fragments {
        if let Some(hdr) = frag.header {
            record_frag_header(frag.name, hdr);
        } else {
            match Header::parse(frag.name, frag.source) {
                Ok(hdr) => record_frag_header(frag.name, &hdr),
                Err(err) => {
                    tracing::debug!("wgsl-tmpl: fragment header parse skipped: {err}");
                }
            }
        }
    }

    for kernel in kernels {
        for (enum_name, (line, variants)) in header_symbolic_enums(kernel.header) {
            if blocked(&enum_name) {
                continue;
            }
            match candidates.get_mut(&enum_name) {
                None => {
                    candidates.insert(
                        enum_name,
                        (
                            1,
                            Some(SharedSymbolicEnum {
                                unit: kernel.name.to_owned(),
                                line,
                                variants,
                            }),
                        ),
                    );
                }
                Some((count, slot)) => {
                    *count = count.saturating_add(1);
                    if let Some(first) = slot.as_ref()
                        && first.variants != variants
                    {
                        *slot = None;
                    }
                }
            }
        }
    }

    candidates
        .into_iter()
        .filter_map(|(name, (count, entry))| (count >= 2).then_some(entry)?.map(|s| (name, s)))
        .collect()
}

/// Renders module-level `pub const NAME: T = VALUE;` declarations for frontmatter `consts:`
/// entries (matching `md-tmpl` 1:1).
#[must_use]
pub(super) fn render_const_decls(kernel: &Kernel<'_>) -> String {
    if kernel.header.consts.is_empty() {
        return String::new();
    }
    let mut lines = Vec::with_capacity(kernel.header.consts.len());
    for c in kernel.header.consts.values() {
        let name = &c.name;
        let ty_desc = c.type_description();
        let (rust_ty, val_expr) = match &c.constraint {
            ValueConstraint::Symbolic { type_name, .. } => {
                let enum_name = type_name
                    .clone()
                    .unwrap_or_else(|| screaming_to_pascal(name));
                let var = c.symbolic_variant().unwrap_or("");
                let rust_var = crate::reflect::ident_to_rust_pascal(var);
                (enum_name.clone(), format!("{enum_name}::{rust_var}"))
            }
            ValueConstraint::Enum(_) => {
                let rust_ty = c.ty.as_rust_str().to_owned();
                (rust_ty, c.value.to_rust_literal())
            }
            ValueConstraint::Unconstrained | ValueConstraint::Range { .. } => {
                (c.ty.as_rust_str().to_owned(), c.value.to_rust_literal())
            }
        };
        lines.push(format!(
            "/// Template constant `{name}` (`{ty_desc}`).\n\
             pub const {name}: {rust_ty} = {val_expr};\n"
        ));
    }
    format!("{}\n", lines.join("\n"))
}

/// Renders the chained `.include_all` / `.include` builder suffix for `Params::template_uncached`.
#[must_use]
pub(super) fn render_includes_chain(
    has_fragments: bool,
    sibling_kernel_mods: &[String],
    library_paths: &[String],
    indent_levels: usize,
) -> String {
    let mut out = String::new();
    for lib_path in library_paths {
        super::items::push_indented_line(
            &mut out,
            indent_levels,
            &format!(".include_all({lib_path}.iter().copied())"),
        );
    }
    if has_fragments {
        super::items::push_indented_line(
            &mut out,
            indent_levels,
            &format!(".include_all(super::{FRAGMENTS_CONST}.iter().copied())"),
        );
    }
    for sib_mod in sibling_kernel_mods {
        super::items::push_indented_line(
            &mut out,
            indent_levels,
            &format!(".include(super::{sib_mod}::{NAME_CONST}, super::{sib_mod}::{SOURCE_CONST})"),
        );
    }
    out
}

/// Renders `Params::compiled()` (`OnceLock`-cached IR) and `Params::bind_compiled()` helpers.
#[must_use]
pub(super) fn render_compiled_ir_methods(
    unit: &str,
    default_dialect_path: &str,
    has_fragments: bool,
    sibling_kernel_mods: &[String],
    library_paths: &[String],
    uncached_receiver: &str,
    bindings: &str,
) -> String {
    let mut group_exprs: Vec<String> = library_paths.to_vec();
    if has_fragments {
        group_exprs.push(format!("super::{FRAGMENTS_CONST}"));
    }
    let groups_slice = format!("&[{}]", group_exprs.join(", "));
    let sib_pairs: Vec<String> = sibling_kernel_mods
        .iter()
        .map(|m| format!("(super::{m}::{NAME_CONST}, super::{m}::{SOURCE_CONST})"))
        .collect();
    let sibs_slice = format!("&[{}]", sib_pairs.join(", "));
    format!(
        "{INDENT}/// Returns the lazily initialized, lock-free pre-compiled template IR for this kernel.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Propagates any template compile error if [`{SOURCE_CONST}`] cannot be compiled.\n\
         {INDENT}pub fn compiled() -> ::wgsl_tmpl::Result<&'static ::wgsl_tmpl::CompiledTemplate> {{\n\
         {INDENT}{INDENT}static COMPILED: ::std::sync::OnceLock<\n\
         {INDENT}{INDENT}{INDENT}::wgsl_tmpl::Result<::wgsl_tmpl::CompiledTemplate>,\n\
         {INDENT}{INDENT}> = ::std::sync::OnceLock::new();\n\
         {INDENT}{INDENT}match COMPILED.get_or_init(|| {{\n\
         {INDENT}{INDENT}{INDENT}::wgsl_tmpl::CompiledTemplate::compile_prevalidated_static(\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{unit:?},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{SOURCE_CONST},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{default_dialect_path},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{groups_slice},\n\
         {INDENT}{INDENT}{INDENT}{INDENT}{sibs_slice},\n\
         {INDENT}{INDENT}{INDENT})\n\
         {INDENT}{INDENT}}}) {{\n\
         {INDENT}{INDENT}{INDENT}::core::result::Result::Ok(c) => ::core::result::Result::Ok(c),\n\
         {INDENT}{INDENT}{INDENT}::core::result::Result::Err(e) => ::core::result::Result::Err(e.clone()),\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n\n\
         {INDENT}/// Binds every declaration onto [`Self::compiled`] with zero template re-parsing.\n\
         {INDENT}fn bind_compiled({uncached_receiver}) -> ::wgsl_tmpl::Result<::wgsl_tmpl::BoundTemplate<'static>> {{\n\
         {INDENT}{INDENT}::core::result::Result::Ok(Self::compiled()?.bind(){bindings})\n\
         {INDENT}}}\n\n"
    )
}

/// Renders `md-tmpl`-style `validate_template`, `expand_reloaded`, `expand_reloaded_for`, and
/// `expand_into` methods inside `impl Params`.
#[must_use]
pub(super) fn render_reload_and_into_methods(
    fields: &[Field],
    has_fragments: bool,
    sibling_kernel_mods: &[String],
    library_paths: &[String],
    default_dialect_path: &str,
    dialect_guard: &str,
) -> String {
    let mut include_parts: Vec<String> = Vec::new();
    for lib_path in library_paths {
        include_parts.push(format!(
            "\n{INDENT}{INDENT}{INDENT}.include_all_if_absent({lib_path}.iter().copied())"
        ));
    }
    if has_fragments {
        include_parts.push(format!(
            "\n{INDENT}{INDENT}{INDENT}.include_all_if_absent(super::{FRAGMENTS_CONST}.iter().copied())"
        ));
    }
    for sib_mod in sibling_kernel_mods {
        include_parts.push(format!(
            "\n{INDENT}{INDENT}{INDENT}.include_if_absent(super::{sib_mod}::{NAME_CONST}, super::{sib_mod}::{SOURCE_CONST})"
        ));
    }
    let fallback_includes = include_parts.concat();

    let mut bindings = String::new();
    for field in fields {
        bindings.push('\n');
        bindings.push_str(INDENT);
        bindings.push_str(INDENT);
        bindings.push_str(INDENT);
        bindings.push_str(&field.binding);
    }
    let (consume_self, bind_call) = if fields.is_empty() {
        (
            format!("{INDENT}{INDENT}let Self {{ .. }} = self;\n"),
            "Self::bind_compiled()?",
        )
    } else {
        (String::new(), "self.bind_compiled()?")
    };

    format!(
        "\n{INDENT}/// Appends the expanded shader for its native default dialect directly into `out`\n\
         {INDENT}/// without intermediate buffer copies (matching `md-tmpl`'s `render_into`).\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand`]. Leaves `out` unchanged on error.\n\
         {INDENT}pub fn expand_into(self, out: &mut ::std::string::String) -> ::wgsl_tmpl::Result<()> {{\n\
         {INDENT}{INDENT}if let ::core::option::Option::Some(pre) = self.precompiled_for({default_dialect_path}) {{\n\
         {INDENT}{INDENT}{INDENT}out.push_str(pre.as_str());\n\
         {INDENT}{INDENT}{INDENT}return ::core::result::Result::Ok(());\n\
         {INDENT}{INDENT}}}\n\
         {consume_self}\
         {INDENT}{INDENT}{bind_call}.expand_into(out)\n\
         {INDENT}}}\n\n\
         {INDENT}/// Appends the expanded shader for `dialect` directly into `out`, reusing `out`'s\n\
         {INDENT}/// capacity and leaving `out` unchanged on error.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::expand_for`].\n\
         {INDENT}pub fn expand_for_into(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}{INDENT}out: &mut ::std::string::String,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<()> {{\n\
         {dialect_guard}\
         {INDENT}{INDENT}if let ::core::option::Option::Some(pre) = self.precompiled_for(dialect) {{\n\
         {INDENT}{INDENT}{INDENT}out.push_str(pre.as_str());\n\
         {INDENT}{INDENT}{INDENT}return ::core::result::Result::Ok(());\n\
         {INDENT}{INDENT}}}\n\
         {consume_self}\
         {INDENT}{INDENT}{bind_call}.expand_for_into(dialect, out)\n\
         {INDENT}}}\n\n\
         {INDENT}/// Verifies that a hot-reloaded [`::wgsl_tmpl::Template`] from disk preserves this\n\
         {INDENT}/// module's compile-time `types:`, `params:`, and `overrides:` declaration contract\n\
         {INDENT}/// and passes full structural validation (matching `md-tmpl`).\n\
         {INDENT}///\n\
         {INDENT}/// Embedded directory and library fragments remain available automatically for any\n\
         {INDENT}/// fragment stem not overridden on `tmpl`.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// Returns [`::wgsl_tmpl::ErrorKind::DeclarationsMutated`] if the frontmatter contract\n\
         {INDENT}/// changed, or a structural validation error if the edited body is malformed.\n\
         {INDENT}pub fn validate_template(tmpl: &::wgsl_tmpl::Template) -> ::wgsl_tmpl::Result<()> {{\n\
         {INDENT}{INDENT}let expected = ::wgsl_tmpl::Template::new({SOURCE_CONST})\n\
         {INDENT}{INDENT}{INDENT}.with_default_dialect({default_dialect_path}){fallback_includes};\n\
         {INDENT}{INDENT}let candidate = tmpl.clone(){fallback_includes};\n\
         {INDENT}{INDENT}candidate.validate_against(&expected)\n\
         {INDENT}}}\n\n\
         {INDENT}/// Validates `tmpl` against this module's compile-time contract and expands it with\n\
         {INDENT}/// `self` for the shader's native default dialect (live shader hot-reload).\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::validate_template`] and [`{PARAMS_TYPE}::expand`].\n\
         {INDENT}pub fn expand_reloaded(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}tmpl: &::wgsl_tmpl::Template,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
         {INDENT}{INDENT}self.expand_reloaded_for(tmpl, {default_dialect_path})\n\
         {INDENT}{INDENT}{INDENT}.map(::wgsl_tmpl::ExpandedShader::into_string)\n\
         {INDENT}}}\n\n\
         {INDENT}/// Validates `tmpl` against this module's compile-time contract and expands it with\n\
         {INDENT}/// `self` for `dialect`.\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`{PARAMS_TYPE}::validate_template`] and [`{PARAMS_TYPE}::expand_for`].\n\
         {INDENT}pub fn expand_reloaded_for(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}tmpl: &::wgsl_tmpl::Template,\n\
         {INDENT}{INDENT}dialect: ::wgsl_tmpl::TargetDialect,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::wgsl_tmpl::ExpandedShader> {{\n\
         {dialect_guard}\
         {INDENT}{INDENT}Self::validate_template(tmpl)?;\n\
         {consume_self}\
         {INDENT}{INDENT}tmpl.clone()\n\
         {INDENT}{INDENT}{INDENT}.reset_bindings(){fallback_includes}{bindings}\n\
         {INDENT}{INDENT}{INDENT}.expand_for(dialect)\n\
         {INDENT}}}\n\n\
         {INDENT}/// Loads, contract-checks, and expands `path` through [`::wgsl_tmpl::global_reload_cache`]\n\
         {INDENT}/// (`mtime` + `source_hash` fast path, matching `md-tmpl::TemplateCache`).\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`::wgsl_tmpl::ReloadCache::load`] and [`{PARAMS_TYPE}::expand_reloaded`].\n\
         {INDENT}#[cfg(not(target_arch = \"wasm32\"))]\n\
         {INDENT}pub fn expand_file(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}path: impl ::core::convert::AsRef<::std::path::Path>,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
         {INDENT}{INDENT}self.expand_file_in(path, ::wgsl_tmpl::global_reload_cache())\n\
         {INDENT}}}\n\n\
         {INDENT}/// Loads, contract-checks, and expands `path` using an explicit [`::wgsl_tmpl::ReloadCache`].\n\
         {INDENT}///\n\
         {INDENT}/// # Errors\n\
         {INDENT}///\n\
         {INDENT}/// As [`::wgsl_tmpl::ReloadCache::load`] and [`{PARAMS_TYPE}::expand_reloaded`].\n\
         {INDENT}#[cfg(not(target_arch = \"wasm32\"))]\n\
         {INDENT}pub fn expand_file_in(\n\
         {INDENT}{INDENT}self,\n\
         {INDENT}{INDENT}path: impl ::core::convert::AsRef<::std::path::Path>,\n\
         {INDENT}{INDENT}cache: &::wgsl_tmpl::ReloadCache,\n\
         {INDENT}) -> ::wgsl_tmpl::Result<::std::string::String> {{\n\
         {INDENT}{INDENT}let expected = ::wgsl_tmpl::Template::new({SOURCE_CONST})\n\
         {INDENT}{INDENT}{INDENT}.with_default_dialect({default_dialect_path}){fallback_includes};\n\
         {INDENT}{INDENT}let compiled = cache.load_for_contract(\n\
         {INDENT}{INDENT}{INDENT}path,\n\
         {INDENT}{INDENT}{INDENT}{SOURCE_CONST},\n\
         {INDENT}{INDENT}{INDENT}&expected,\n\
         {INDENT}{INDENT}{INDENT}expected.static_include_entries(),\n\
         {INDENT}{INDENT})?;\n\
         {consume_self}\
         {INDENT}{INDENT}compiled.bind(){bindings}.expand()\n\
         {INDENT}}}\n"
    )
}
