#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

use proc_macro::TokenStream;
use quote::{quote, quote_spanned};
use syn::{Data, DeriveInput, Fields, ext::IdentExt, parse_macro_input, spanned::Spanned};

/// Derives `ShaderType` for a `#[repr(C)]` struct.
///
/// Use `#[shader_type(crate = path::to::gpu_compute)]` to override the emitted trait path
/// when `gpu-compute` is re-exported under a different name.
///
/// # Compile errors
///
/// Expands to a `compile_error!` if the type is not a struct with named fields, if it is
/// generic, if it is not declared `#[repr(C)]`, or if a `#[shader_type(...)]` attribute
/// is malformed. Also emits a compile-time assertion that `size_of::<Self>() > 0`.
#[proc_macro_derive(ShaderType, attributes(shader_type))]
pub fn derive_shader_type(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand(&input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn expand(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let name = &input.ident;

    if !input.generics.params.is_empty() {
        return Err(syn::Error::new(
            input.generics.span(),
            "`ShaderType` cannot be derived for a generic type: its layout would \
             depend on the type parameters, but a shader binding has one fixed layout",
        ));
    }

    require_repr_c(input)?;
    let crate_path = resolve_crate_path(input)?;

    let fields = match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(named) => &named.named,
            Fields::Unnamed(unnamed) => {
                return Err(syn::Error::new(
                    unnamed.span(),
                    "`ShaderType` cannot be derived for a tuple struct: shader struct \
                     members are matched by offset and reported by name, so the fields \
                     must be named",
                ));
            }
            Fields::Unit => {
                return Err(syn::Error::new(
                    input.ident.span(),
                    "`ShaderType` cannot be derived for a unit struct: a shader binding \
                     must occupy at least one byte",
                ));
            }
        },
        Data::Enum(_) | Data::Union(_) => {
            return Err(syn::Error::new(
                input.ident.span(),
                "`ShaderType` can only be derived for structs: WGSL has no equivalent \
                 of an enum or a union",
            ));
        }
    };

    if fields.is_empty() {
        return Err(syn::Error::new(
            input.ident.span(),
            "`ShaderType` cannot be derived for a struct with no fields: a shader \
             binding must occupy at least one byte",
        ));
    }

    let members = fields.iter().map(|field| {
        // Guaranteed present: `Fields::Named` is the only branch that reaches here.
        let Some(ident) = &field.ident else {
            return syn::Error::new(field.span(), "named field must have an identifier")
                .into_compile_error();
        };
        let field_name = ident.unraw().to_string();
        let ty = &field.ty;
        let field_layout =
            quote_spanned! { ty.span()=> &<#ty as #crate_path::layout::ShaderType>::LAYOUT };
        quote! {
            #crate_path::layout::Member {
                name: #field_name,
                // Taken from the compiler rather than computed here, so the layout
                // description cannot disagree with the actual type.
                offset: ::core::mem::offset_of!(#name, #ident),
                ty: #field_layout,
            }
        }
    });

    let type_name = name.unraw().to_string();

    Ok(quote! {
        // Reject zero-sized structs (e.g. structs whose only fields are `[T; 0]`).
        const _: () = ::core::assert!(
            ::core::mem::size_of::<#name>() > 0,
            "`ShaderType` cannot be derived for a zero-sized struct: a shader binding \
             must occupy at least one byte",
        );

        // Every member offset comes from `offset_of!`, and the size and alignment come
        // from `size_of`/`align_of`, so the layout is by construction the one the
        // compiler chose for this `#[repr(C)]` type.
        #[automatically_derived]
        impl #crate_path::layout::ShaderType for #name {
            const LAYOUT: #crate_path::layout::TypeLayout =
                #crate_path::layout::TypeLayout::Struct {
                    name: #type_name,
                    members: &[#(#members),*],
                    size: ::core::mem::size_of::<#name>(),
                    align: ::core::mem::align_of::<#name>(),
                };
        }
    })
}

/// Resolves an optional `#[shader_type(crate = path::to::gpu_compute)]` override.
fn resolve_crate_path(input: &DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let mut custom_path: Option<syn::Path> = None;

    for attr in &input.attrs {
        if !attr.path().is_ident("shader_type") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if !meta.path.is_ident("crate") {
                return Err(meta.error(
                    "unknown `#[shader_type(...)]` argument; expected `crate = path::to::gpu_compute`",
                ));
            }
            if custom_path.is_some() {
                return Err(meta.error("duplicate `crate` argument in `#[shader_type(...)]`"));
            }
            let value = meta.value()?;
            let path: syn::Path = value.parse()?;
            custom_path = Some(path);
            Ok(())
        })?;
    }

    Ok(custom_path.map_or_else(|| quote! { ::gpu_compute }, |path| quote! { #path }))
}

/// Rejects types whose field order and padding the compiler is free to change.
fn require_repr_c(input: &DeriveInput) -> syn::Result<()> {
    let mut repr_c = false;

    for attr in &input.attrs {
        if !attr.path().is_ident("repr") {
            continue;
        }
        let syn::Meta::List(list) = &attr.meta else {
            // A bare `#[repr]` or `#[repr = "x"]` is not valid Rust; rustc reports it
            // far better than this macro could, so it is simply not a `repr(C)`.
            continue;
        };

        // Only the top-level idents matter: `repr(C, align(16))` yields `C` and
        // `align`, with `(16)` arriving as a group that is skipped. Scanning rather
        // than parsing means an argument this macro has never heard of cannot cause a
        // spurious failure -- rustc validates `repr` itself, and everything except `C`
        // is none of our business: those attributes change the layout, and
        // `offset_of!` reports whatever the compiler decided.
        for token in list.tokens.clone() {
            if let proc_macro2::TokenTree::Ident(ident) = token
                && ident == "C"
            {
                repr_c = true;
            }
        }
    }

    if repr_c {
        Ok(())
    } else {
        Err(syn::Error::new(
            input.ident.span(),
            "`ShaderType` requires `#[repr(C)]`: the default Rust representation \
             leaves field order and padding unspecified, so it cannot be matched \
             against a shader struct",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::expand;

    /// Expands `source`, expecting it to be rejected, and returns the message.
    ///
    /// A rejection is only useful if it explains itself, so the tests below assert on
    /// the wording rather than merely that an error occurred.
    fn rejection(source: &str) -> String {
        let input = syn::parse_str(source).expect("the test input must be valid Rust");
        match expand(&input) {
            Ok(_) => panic!("expected `{source}` to be rejected"),
            Err(err) => err.to_string(),
        }
    }

    /// Expands `source`, expecting it to be accepted, and returns the generated code.
    fn acceptance(source: &str) -> String {
        let input = syn::parse_str(source).expect("the test input must be valid Rust");
        match expand(&input) {
            Ok(tokens) => tokens.to_string(),
            Err(err) => panic!("expected `{source}` to be accepted, got: {err}"),
        }
    }

    #[test]
    fn accepts_a_repr_c_struct_with_named_fields() {
        let generated = acceptance("#[repr(C)] struct Params { alpha: f32, beta: [f32; 3] }");

        assert!(
            !generated.contains("unsafe impl"),
            "the impl must be safe: `ShaderType` carries a correctness contract, and \
             byte-casting safety comes from the `Pod` supertrait: {generated}"
        );
        assert!(
            generated.contains("impl :: gpu_compute :: layout :: ShaderType"),
            "the derive must implement `ShaderType`: {generated}"
        );
        // The whole point of the derive: offsets come from the compiler, never from
        // arithmetic performed by the macro.
        assert!(
            generated.contains("offset_of !"),
            "offsets must come from `offset_of!`: {generated}"
        );
        assert_eq!(
            generated.matches("offset_of !").count(),
            2,
            "one `offset_of!` per field: {generated}"
        );
        assert!(
            generated.contains("size_of ::") && generated.contains("align_of ::"),
            "size and alignment must come from the compiler: {generated}"
        );
        // Field names are carried through for diagnostics.
        assert!(generated.contains("\"alpha\"") && generated.contains("\"beta\""));
    }

    #[test]
    fn accepts_additional_repr_arguments() {
        // Regression: `parse_nested_meta` requires its callback to consume each
        // item's argument, so `align(16)` used to leave `(16)` unparsed and the whole
        // derive failed with `expected ','`. That is the opposite of harmless here --
        // `#[repr(C, align(16))]` is the natural way to give a Rust struct the 16-byte
        // alignment WGSL uses for uniform buffers.
        acceptance("#[repr(C, align(16))] struct Aligned { value: f32 }");
        acceptance("#[repr(align(16), C)] struct Reordered { value: f32 }");
        acceptance("#[repr(packed, C)] struct Packed { value: f32 }");
        acceptance("#[repr(C, packed(2))] struct PackedTwo { value: f32 }");
        // Split across two attributes rather than one list.
        acceptance("#[repr(C)] #[repr(align(16))] struct Split { value: f32 }");
    }

    #[test]
    fn rejects_repr_arguments_that_do_not_include_c() {
        // `align` alone still leaves field order unspecified.
        let message = rejection("#[repr(align(16))] struct Aligned { value: f32 }");
        assert!(
            message.contains("requires `#[repr(C)]`"),
            "unexpected message: {message}"
        );

        let message = rejection("#[repr(packed)] struct Packed { value: f32 }");
        assert!(
            message.contains("requires `#[repr(C)]`"),
            "unexpected message: {message}"
        );
    }

    #[test]
    fn ignores_unrelated_attributes() {
        acceptance(
            "#[derive(Clone)] #[repr(C)] #[doc = \"a struct\"] struct Params { value: f32 }",
        );
    }

    #[test]
    fn rejects_a_type_without_repr_c() {
        let message = rejection("struct Params { alpha: f32 }");
        assert!(
            message.contains("requires `#[repr(C)]`"),
            "unexpected message: {message}"
        );
        assert!(
            message.contains("field order and padding unspecified"),
            "the message must say why: {message}"
        );
    }

    #[test]
    fn rejects_a_repr_that_is_not_c() {
        let message = rejection("#[repr(transparent)] struct Wrapper { value: f32 }");
        assert!(
            message.contains("requires `#[repr(C)]`"),
            "unexpected message: {message}"
        );
    }

    #[test]
    fn rejects_a_generic_type() {
        let message = rejection("#[repr(C)] struct Params<T> { value: T }");
        assert!(
            message.contains("cannot be derived for a generic type"),
            "unexpected message: {message}"
        );
        assert!(
            message.contains("one fixed layout"),
            "the message must say why: {message}"
        );
    }

    #[test]
    fn rejects_a_lifetime_parameter() {
        // A lifetime does not change the layout, but a reference is not `Pod` and so
        // could never reach a buffer. Rejecting the whole generics list is simpler to
        // explain than a partial rule.
        let message = rejection("#[repr(C)] struct Params<'a> { value: &'a f32 }");
        assert!(
            message.contains("cannot be derived for a generic type"),
            "unexpected message: {message}"
        );
    }

    #[test]
    fn rejects_a_tuple_struct() {
        let message = rejection("#[repr(C)] struct Params(f32, f32);");
        assert!(
            message.contains("cannot be derived for a tuple struct"),
            "unexpected message: {message}"
        );
        assert!(
            message.contains("fields must be named"),
            "the message must say what to do instead: {message}"
        );
    }

    #[test]
    fn rejects_a_unit_struct() {
        let message = rejection("#[repr(C)] struct Empty;");
        assert!(
            message.contains("cannot be derived for a unit struct"),
            "unexpected message: {message}"
        );
    }

    #[test]
    fn rejects_a_struct_with_no_fields() {
        let message = rejection("#[repr(C)] struct Empty {}");
        assert!(
            message.contains("struct with no fields"),
            "unexpected message: {message}"
        );
        assert!(
            message.contains("at least one byte"),
            "the message must say why: {message}"
        );
    }

    #[test]
    fn rejects_an_enum() {
        let message = rejection("#[repr(C)] enum Mode { A, B }");
        assert!(
            message.contains("can only be derived for structs"),
            "unexpected message: {message}"
        );
        assert!(
            message.contains("WGSL has no equivalent"),
            "the message must say why: {message}"
        );
    }

    #[test]
    fn rejects_a_union() {
        let message = rejection("#[repr(C)] union Overlap { a: f32, b: u32 }");
        assert!(
            message.contains("can only be derived for structs"),
            "unexpected message: {message}"
        );
    }

    #[test]
    fn unraws_raw_struct_and_field_identifiers() {
        let generated = acceptance("#[repr(C)] struct r#struct { r#type: f32, r#loop: u32 }");
        assert!(
            generated.contains("\"struct\""),
            "raw struct identifier must be unrawed: {generated}"
        );
        assert!(
            generated.contains("\"type\"") && generated.contains("\"loop\""),
            "raw field identifiers must be unrawed: {generated}"
        );
        assert!(
            !generated.contains("\"r#"),
            "no raw `r#` prefix may leak into shader layout names: {generated}"
        );
    }

    #[test]
    fn emits_automatically_derived_and_non_zero_size_guard() {
        let generated = acceptance("#[repr(C)] struct Params { alpha: f32 }");
        assert!(
            generated.contains("# [automatically_derived]"),
            "expected #[automatically_derived]: {generated}"
        );
        assert!(
            generated.contains("size_of :: < Params > () > 0"),
            "expected non-zero size compile-time assertion: {generated}"
        );
    }

    #[test]
    fn supports_custom_crate_path_override() {
        let generated = acceptance(
            "#[repr(C)] #[shader_type(crate = my_engine::gpu)] struct Params { alpha: f32 }",
        );
        assert!(
            generated.contains("impl my_engine :: gpu :: layout :: ShaderType for Params"),
            "expected overridden crate path on impl: {generated}"
        );
        assert!(
            generated.contains("my_engine :: gpu :: layout :: Member"),
            "expected overridden crate path on Member: {generated}"
        );
        assert!(
            !generated.contains(":: gpu_compute"),
            "default crate path must not leak when overridden: {generated}"
        );
    }

    #[test]
    fn rejects_invalid_or_duplicate_shader_type_attributes() {
        let unknown = rejection("#[repr(C)] #[shader_type(foo = bar)] struct Params { a: u32 }");
        assert!(
            unknown.contains("unknown `#[shader_type(...)]` argument"),
            "unexpected message: {unknown}"
        );

        let dup = rejection(
            "#[repr(C)] #[shader_type(crate = a)] #[shader_type(crate = b)] struct Params { a: u32 }",
        );
        assert!(
            dup.contains("duplicate `crate` argument"),
            "unexpected message: {dup}"
        );
    }
}
