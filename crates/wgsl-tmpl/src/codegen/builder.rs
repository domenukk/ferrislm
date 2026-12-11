//! Typestate [`ParamsBuilder`] code generation without proc-macro or empty-enum overhead.

use super::{Field, INDENT, MAX_STRUCT_BOOLS, PARAMS_BUILDER_TYPE, PARAMS_TYPE};

/// Renders the `pub const fn builder() -> ParamsBuilder` constructor inside `impl Params`.
pub(super) fn render_builder_ctor(fields: &[Field]) -> String {
    if fields.is_empty() {
        return format!(
            "{INDENT}/// Creates a new typestate builder for [`{PARAMS_TYPE}`].\n\
             {INDENT}#[must_use]\n\
             {INDENT}pub const fn builder() -> {PARAMS_BUILDER_TYPE} {{\n\
             {INDENT}{INDENT}{PARAMS_BUILDER_TYPE}(())\n\
             {INDENT}}}\n"
        );
    }

    let inits = fields
        .iter()
        .map(|field| {
            let ident = &field.ident;
            match &field.default {
                Some(default_expr) => format!("{INDENT}{INDENT}{INDENT}{ident}: {default_expr},"),
                None => format!("{INDENT}{INDENT}{INDENT}{ident}: (),"),
            }
        })
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "{INDENT}/// Creates a new typestate builder for [`{PARAMS_TYPE}`].\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn builder() -> {PARAMS_BUILDER_TYPE} {{\n\
         {INDENT}{INDENT}{PARAMS_BUILDER_TYPE} {{\n\
         {inits}\n\
         {INDENT}{INDENT}}}\n\
         {INDENT}}}\n"
    )
}

/// Renders `pub struct ParamsBuilder` and all typestate setter + `build` `impl` blocks.
pub(super) fn render_params_builder(unit: &str, fields: &[Field]) -> String {
    if fields.is_empty() {
        return format!(
            "/// Typestate builder for [`{PARAMS_TYPE}`].\n\
             #[derive(Debug, Clone, Copy)]\n\
             pub struct {PARAMS_BUILDER_TYPE}(());\n\
             \n\
             impl {PARAMS_BUILDER_TYPE} {{\n\
             {INDENT}/// Finalizes this builder into a [`{PARAMS_TYPE}`].\n\
             {INDENT}#[must_use]\n\
             {INDENT}pub const fn build(self) -> {PARAMS_TYPE} {{\n\
             {INDENT}{INDENT}let Self(()) = self;\n\
             {INDENT}{INDENT}{PARAMS_TYPE} {{}}\n\
             {INDENT}}}\n\
             }}\n"
        );
    }

    let slot_prefix = choose_slot_prefix(fields);
    let bools = fields.iter().filter(|field| field.is_bool).count();
    let expect_bools = if bools > MAX_STRUCT_BOOLS {
        let attr_open = concat!("#", "[expect(");
        format!(
            "{attr_open}\n\
             {INDENT}clippy::struct_excessive_bools,\n\
             {INDENT}reason = \"`{unit}` declares {bools} `bool` parameters; the builder \
             mirrors the template's declarations one for one\"\n\
             )]\n"
        )
    } else {
        String::new()
    };

    let mut struct_generics = Vec::with_capacity(fields.len());
    for (idx, field) in fields.iter().enumerate() {
        if field.default.is_none() {
            struct_generics.push(format!("{slot_prefix}{idx} = ()"));
        }
    }
    for (idx, field) in fields.iter().enumerate() {
        if field.default.is_some() {
            struct_generics.push(format!("const BOUND_{idx}: bool = false"));
        }
    }
    let struct_generics_str = struct_generics.join(", ");

    let struct_fields = fields
        .iter()
        .enumerate()
        .map(|(idx, field)| {
            let ident = &field.ident;
            if field.default.is_some() {
                let ty = &field.ty;
                format!("{INDENT}{ident}: {ty},")
            } else {
                format!("{INDENT}{ident}: {slot_prefix}{idx},")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");

    let mut out = format!(
        "/// Typestate builder for [`{PARAMS_TYPE}`].\n\
         {expect_bools}\
         #[derive(Debug, Clone, Copy)]\n\
         pub struct {PARAMS_BUILDER_TYPE}<{struct_generics_str}> {{\n\
         {struct_fields}\n\
         }}\n"
    );

    for (target_idx, target_field) in fields.iter().enumerate() {
        out.push('\n');
        out.push_str(&render_setter_impl(
            fields,
            target_idx,
            target_field,
            &slot_prefix,
        ));
    }

    out.push('\n');
    out.push_str(&render_build_impl(fields));
    out
}

fn choose_slot_prefix(fields: &[Field]) -> String {
    let mut candidate = String::from("BuilderSlot");
    while fields
        .iter()
        .any(|f| (f.is_type || f.value_enum_type.is_some()) && f.ty.starts_with(&candidate))
    {
        candidate.push_str("Slot");
    }
    candidate
}

fn render_setter_impl(
    fields: &[Field],
    target_idx: usize,
    target_field: &Field,
    slot_prefix: &str,
) -> String {
    let mut impl_generics = Vec::with_capacity(fields.len().saturating_sub(1));
    let mut self_args = Vec::with_capacity(fields.len());
    let mut next_args = Vec::with_capacity(fields.len());

    for (idx, field) in fields.iter().enumerate() {
        if field.default.is_none() {
            if idx == target_idx {
                self_args.push("()".to_owned());
                next_args.push(field.ty.clone());
            } else {
                let param = format!("{slot_prefix}{idx}");
                impl_generics.push(format!("{param}: ::core::marker::Copy"));
                self_args.push(param.clone());
                next_args.push(param);
            }
        }
    }
    for (idx, field) in fields.iter().enumerate() {
        if field.default.is_some() {
            if idx == target_idx {
                self_args.push("false".to_owned());
                next_args.push("true".to_owned());
            } else {
                let param = format!("BOUND_{idx}");
                impl_generics.push(format!("const {param}: bool"));
                self_args.push(param.clone());
                next_args.push(param);
            }
        }
    }

    let impl_hdr = if impl_generics.is_empty() {
        String::from("impl")
    } else {
        format!("impl<{}>", impl_generics.join(", "))
    };
    let self_ty = format!("{PARAMS_BUILDER_TYPE}<{}>", self_args.join(", "));
    let next_ty = format!("{PARAMS_BUILDER_TYPE}<{}>", next_args.join(", "));

    let destructure = fields
        .iter()
        .enumerate()
        .map(|(idx, field)| {
            let ident = &field.ident;
            if idx == target_idx {
                if field.default.is_some() {
                    format!("{ident}: _unset")
                } else {
                    format!("{ident}: ()")
                }
            } else {
                ident.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(", ");

    let construct = fields
        .iter()
        .map(|field| field.ident.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    let ident = &target_field.ident;
    let ty = &target_field.ty;
    let raw_name = &target_field.raw_name;

    format!(
        "{impl_hdr} {self_ty} {{\n\
         {INDENT}/// Binds `{raw_name}`.\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn {ident}(self, {ident}: {ty}) -> {next_ty} {{\n\
         {INDENT}{INDENT}let Self {{ {destructure} }} = self;\n\
         {INDENT}{INDENT}{PARAMS_BUILDER_TYPE} {{ {construct} }}\n\
         {INDENT}}}\n\
         }}\n"
    )
}

fn render_build_impl(fields: &[Field]) -> String {
    let mut impl_generics = Vec::new();
    let mut self_args = Vec::with_capacity(fields.len());

    for field in fields {
        if field.default.is_none() {
            self_args.push(field.ty.clone());
        }
    }
    for (idx, field) in fields.iter().enumerate() {
        if field.default.is_some() {
            let param = format!("BOUND_{idx}");
            impl_generics.push(format!("const {param}: bool"));
            self_args.push(param);
        }
    }

    let impl_hdr = if impl_generics.is_empty() {
        String::from("impl")
    } else {
        format!("impl<{}>", impl_generics.join(", "))
    };
    let self_ty = format!("{PARAMS_BUILDER_TYPE}<{}>", self_args.join(", "));
    let field_names = fields
        .iter()
        .map(|field| field.ident.as_str())
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        "{impl_hdr} {self_ty} {{\n\
         {INDENT}/// Finalizes this builder into a [`{PARAMS_TYPE}`].\n\
         {INDENT}#[must_use]\n\
         {INDENT}pub const fn build(self) -> {PARAMS_TYPE} {{\n\
         {INDENT}{INDENT}let Self {{ {field_names} }} = self;\n\
         {INDENT}{INDENT}{PARAMS_TYPE} {{ {field_names} }}\n\
         {INDENT}}}\n\
         }}\n"
    )
}
