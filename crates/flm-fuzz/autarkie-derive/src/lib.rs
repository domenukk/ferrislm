#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
//! Compile-time structure-aware fuzzing derive macro `#[derive(Autarkie)]` (`L110.O.2`, `L182.A`).
//!
//! Supports named structs, tuple structs, unit structs, and enums (unit, tuple, and struct
//! variants), emitting compile-time variant metadata (`VARIANT_COUNT`, `VARIANT_NAMES`),
//! canonical decision-tape serialization (`encode_tape`), exhaustive variant seed generation
//! (`exhaustive_variant_seeds`), and depth-bounded recursive generation/mutation so recursive
//! ASTs terminate cleanly.

extern crate proc_macro;

use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LiteDelim {
    Parenthesis,
    Brace,
    Bracket,
    None,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum LiteToken {
    Ident(String),
    Punct(char),
    Group(LiteDelim, Vec<Self>),
    Literal,
}

#[derive(Debug)]
struct NamedField {
    name: String,
    ty_tokens: Vec<String>,
}

#[derive(Debug)]
enum StructShape {
    Unit,
    Tuple(Vec<Vec<String>>),
    Named(Vec<NamedField>),
}

#[derive(Debug)]
enum VariantShape {
    Unit,
    Tuple(Vec<Vec<String>>),
    Struct(Vec<NamedField>),
}

#[derive(Debug)]
struct ParsedVariant {
    name: String,
    shape: VariantShape,
    is_recursive: bool,
}

fn from_proc_macro_stream(stream: TokenStream) -> Vec<LiteToken> {
    let mut out = Vec::new();
    for tt in stream {
        match tt {
            TokenTree::Ident(id) => out.push(LiteToken::Ident(id.to_string())),
            TokenTree::Punct(p) => out.push(LiteToken::Punct(p.as_char())),
            TokenTree::Group(g) => {
                let delim = match g.delimiter() {
                    Delimiter::Parenthesis => LiteDelim::Parenthesis,
                    Delimiter::Brace => LiteDelim::Brace,
                    Delimiter::Bracket => LiteDelim::Bracket,
                    Delimiter::None => LiteDelim::None,
                };
                out.push(LiteToken::Group(delim, from_proc_macro_stream(g.stream())));
            }
            TokenTree::Literal(_) => out.push(LiteToken::Literal),
        }
    }
    out
}

fn compile_error_stream(msg: &str) -> TokenStream {
    let inner: TokenStream = std::iter::once(TokenTree::Literal(Literal::string(msg))).collect();
    [
        TokenTree::Ident(Ident::new("compile_error", Span::call_site())),
        TokenTree::Punct(Punct::new('!', Spacing::Alone)),
        TokenTree::Group(Group::new(Delimiter::Parenthesis, inner)),
        TokenTree::Punct(Punct::new(';', Spacing::Alone)),
    ]
    .into_iter()
    .collect()
}

fn collect_ident_strings(tokens: &[LiteToken], out: &mut Vec<String>) {
    for tt in tokens {
        match tt {
            LiteToken::Ident(id) => out.push(id.clone()),
            LiteToken::Group(_, inner) => collect_ident_strings(inner, out),
            LiteToken::Punct(_) | LiteToken::Literal => {}
        }
    }
}

fn tokens_mention_type(idents: &[String], type_name: &str) -> bool {
    idents.iter().any(|id| id == type_name || id == "Self")
}

fn parse_named_fields(inner: &[LiteToken]) -> Vec<NamedField> {
    let mut fields = Vec::new();
    let mut idx = 0usize;
    while let Some(tt) = inner.get(idx) {
        idx = idx.saturating_add(1);
        match tt {
            LiteToken::Punct('#') => {
                idx = idx.saturating_add(1);
            }
            LiteToken::Ident(s) => {
                if s == "pub" {
                    if let Some(LiteToken::Group(LiteDelim::Parenthesis, _)) = inner.get(idx) {
                        idx = idx.saturating_add(1);
                    }
                    continue;
                }
                if matches!(inner.get(idx), Some(LiteToken::Punct(':'))) {
                    idx = idx.saturating_add(1);
                    let mut ty_idents = Vec::new();
                    let mut angle_depth = 0usize;
                    while let Some(next_tt) = inner.get(idx) {
                        idx = idx.saturating_add(1);
                        match next_tt {
                            LiteToken::Punct('<') => {
                                angle_depth = angle_depth.saturating_add(1);
                            }
                            LiteToken::Punct('>') => {
                                angle_depth = angle_depth.saturating_sub(1);
                            }
                            LiteToken::Punct(',') if angle_depth == 0 => {
                                break;
                            }
                            LiteToken::Ident(ty_id) => ty_idents.push(ty_id.clone()),
                            LiteToken::Group(_, sub_inner) => {
                                collect_ident_strings(sub_inner, &mut ty_idents);
                            }
                            LiteToken::Punct(_) | LiteToken::Literal => {}
                        }
                    }
                    fields.push(NamedField {
                        name: s.clone(),
                        ty_tokens: ty_idents,
                    });
                }
            }
            LiteToken::Group(_, _) | LiteToken::Punct(_) | LiteToken::Literal => {}
        }
    }
    fields
}

fn parse_tuple_fields(inner: &[LiteToken]) -> Vec<Vec<String>> {
    let mut fields = Vec::new();
    let mut current_idents = Vec::new();
    let mut saw_field_token = false;
    let mut angle_depth = 0usize;
    let mut idx = 0usize;

    while let Some(tt) = inner.get(idx) {
        idx = idx.saturating_add(1);
        match tt {
            LiteToken::Punct('#') if angle_depth == 0 && !saw_field_token => {
                idx = idx.saturating_add(1);
            }
            LiteToken::Ident(id) if id == "pub" && angle_depth == 0 && !saw_field_token => {
                if let Some(LiteToken::Group(LiteDelim::Parenthesis, _)) = inner.get(idx) {
                    idx = idx.saturating_add(1);
                }
            }
            LiteToken::Punct('<') => {
                saw_field_token = true;
                angle_depth = angle_depth.saturating_add(1);
            }
            LiteToken::Punct('>') => {
                saw_field_token = true;
                angle_depth = angle_depth.saturating_sub(1);
            }
            LiteToken::Punct(',') if angle_depth == 0 => {
                if saw_field_token {
                    fields.push(std::mem::take(&mut current_idents));
                    saw_field_token = false;
                }
            }
            LiteToken::Ident(id) => {
                saw_field_token = true;
                current_idents.push(id.clone());
            }
            LiteToken::Group(_, sub_inner) => {
                saw_field_token = true;
                collect_ident_strings(sub_inner, &mut current_idents);
            }
            LiteToken::Punct(_) | LiteToken::Literal => {
                saw_field_token = true;
            }
        }
    }
    if saw_field_token {
        fields.push(current_idents);
    }
    fields
}

fn parse_enum_variants(type_name: &str, inner: &[LiteToken]) -> Vec<ParsedVariant> {
    let mut variants = Vec::new();
    let mut idx = 0usize;
    while let Some(tt) = inner.get(idx) {
        idx = idx.saturating_add(1);
        match tt {
            LiteToken::Punct('#') => {
                idx = idx.saturating_add(1);
            }
            LiteToken::Ident(vname) => {
                let (shape, is_recursive) = match inner.get(idx) {
                    Some(LiteToken::Group(LiteDelim::Parenthesis, sub)) => {
                        let tuple_fields = parse_tuple_fields(sub);
                        let rec = tuple_fields
                            .iter()
                            .any(|f| tokens_mention_type(f, type_name));
                        idx = idx.saturating_add(1);
                        (VariantShape::Tuple(tuple_fields), rec)
                    }
                    Some(LiteToken::Group(LiteDelim::Brace, sub)) => {
                        let named_fields = parse_named_fields(sub);
                        let rec = named_fields
                            .iter()
                            .any(|f| tokens_mention_type(&f.ty_tokens, type_name));
                        idx = idx.saturating_add(1);
                        (VariantShape::Struct(named_fields), rec)
                    }
                    _ => (VariantShape::Unit, false),
                };
                while let Some(next_tt) = inner.get(idx) {
                    idx = idx.saturating_add(1);
                    if matches!(next_tt, LiteToken::Punct(',')) {
                        break;
                    }
                }
                variants.push(ParsedVariant {
                    name: vname.clone(),
                    shape,
                    is_recursive,
                });
            }
            LiteToken::Group(_, _) | LiteToken::Punct(_) | LiteToken::Literal => {}
        }
    }
    variants
}

fn generate_unit_struct_impl(type_name: &str) -> String {
    format!(
        "impl ::flm_fuzz::autarkie::Autarkie for {type_name} {{
            const VARIANT_COUNT: usize = 1;
            const VARIANT_NAMES: &'static [&'static str] = &[\"{type_name}\"];
            fn generate(
                _autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                _autarkie_depth_in: usize,
            ) -> Self {{
                Self
            }}
            fn mutate(
                &mut self,
                _autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                _autarkie_depth_in: usize,
            ) {{
            }}
            fn encode_tape(&self, _autarkie_out_in: &mut ::std::vec::Vec<u8>) {{
            }}
            fn exhaustive_variant_seeds() -> ::std::vec::Vec<Self> {{
                ::std::vec![Self]
            }}
        }}"
    )
}

fn generate_tuple_struct_impl(type_name: &str, fields: &[Vec<String>]) -> String {
    let arity = fields.len();
    let mut gen_args = Vec::with_capacity(arity);
    let mut mut_arms = String::new();
    let mut enc_stmts = String::new();
    for idx in 0..arity {
        gen_args.push(
            "::flm_fuzz::autarkie::Autarkie::generate(autarkie_cur_in, autarkie_depth_in.saturating_add(1))"
                .to_owned(),
        );
        let pat = if idx + 1 == arity {
            "_".to_owned()
        } else {
            idx.to_string()
        };
        let idx_str = idx.to_string();
        mut_arms.push_str(&pat);
        mut_arms.push_str(" => ::flm_fuzz::autarkie::Autarkie::mutate(&mut self.");
        mut_arms.push_str(&idx_str);
        mut_arms.push_str(", autarkie_cur_in, autarkie_depth_in.saturating_add(1)),\n");

        enc_stmts.push_str("::flm_fuzz::autarkie::Autarkie::encode_tape(&self.");
        enc_stmts.push_str(&idx_str);
        enc_stmts.push_str(", autarkie_out_in);\n");
    }
    let mutate_body = if arity == 0 {
        "drop(autarkie_cur_in.next_u8());".to_owned()
    } else {
        format!(
            "match autarkie_cur_in.next_index({arity}) {{
                {mut_arms}
            }}"
        )
    };
    let joined_args = gen_args.join(", ");
    format!(
        "impl ::flm_fuzz::autarkie::Autarkie for {type_name} {{
            const VARIANT_COUNT: usize = 1;
            const VARIANT_NAMES: &'static [&'static str] = &[\"{type_name}\"];
            fn generate(
                autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                autarkie_depth_in: usize,
            ) -> Self {{
                Self({joined_args})
            }}
            fn mutate(
                &mut self,
                autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                autarkie_depth_in: usize,
            ) {{
                {mutate_body}
            }}
            fn encode_tape(&self, autarkie_out_in: &mut ::std::vec::Vec<u8>) {{
                {enc_stmts}
            }}
            fn exhaustive_variant_seeds() -> ::std::vec::Vec<Self> {{
                let tape = [0x2A_u8, 0x53, 0x13, 0x99, 0x07, 0xC1, 0x44, 0x8E];
                let mut cur = ::flm_fuzz::autarkie::AutarkieCursor::new(&tape);
                ::std::vec![Self::generate(&mut cur, 0)]
            }}
        }}"
    )
}

fn generate_named_struct_impl(type_name: &str, fields: &[NamedField]) -> String {
    let mut gen_fields = String::new();
    let mut mut_fields = String::new();
    let mut enc_stmts = String::new();
    let field_count = fields.len();
    let mut single_mut_arms = String::new();
    for (idx, f) in fields.iter().enumerate() {
        gen_fields.push_str(&f.name);
        gen_fields.push_str(
            ": ::flm_fuzz::autarkie::Autarkie::generate(autarkie_cur_in, autarkie_depth_in.saturating_add(1)),\n",
        );
        mut_fields.push_str("::flm_fuzz::autarkie::Autarkie::mutate(&mut self.");
        mut_fields.push_str(&f.name);
        mut_fields.push_str(", autarkie_cur_in, autarkie_depth_in.saturating_add(1));\n");

        enc_stmts.push_str("::flm_fuzz::autarkie::Autarkie::encode_tape(&self.");
        enc_stmts.push_str(&f.name);
        enc_stmts.push_str(", autarkie_out_in);\n");

        let pat = if idx + 1 == field_count {
            "_".to_owned()
        } else {
            idx.to_string()
        };
        single_mut_arms.push_str(&pat);
        single_mut_arms.push_str(" => ::flm_fuzz::autarkie::Autarkie::mutate(&mut self.");
        single_mut_arms.push_str(&f.name);
        single_mut_arms.push_str(", autarkie_cur_in, autarkie_depth_in.saturating_add(1)),\n");
    }
    let mutate_body = if field_count == 0 {
        "drop(autarkie_cur_in.next_u8());".to_owned()
    } else {
        format!(
            "if autarkie_cur_in.next_bool() {{
                match autarkie_cur_in.next_index({field_count}) {{
                    {single_mut_arms}
                }}
            }} else {{
                {mut_fields}
            }}"
        )
    };
    format!(
        "impl ::flm_fuzz::autarkie::Autarkie for {type_name} {{
            const VARIANT_COUNT: usize = 1;
            const VARIANT_NAMES: &'static [&'static str] = &[\"{type_name}\"];
            fn generate(
                autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                autarkie_depth_in: usize,
            ) -> Self {{
                Self {{
                    {gen_fields}
                }}
            }}
            fn mutate(
                &mut self,
                autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                autarkie_depth_in: usize,
            ) {{
                {mutate_body}
            }}
            fn encode_tape(&self, autarkie_out_in: &mut ::std::vec::Vec<u8>) {{
                {enc_stmts}
            }}
            fn exhaustive_variant_seeds() -> ::std::vec::Vec<Self> {{
                let tape = [0x5A_u8, 0x37, 0x19, 0xA5, 0x11, 0x7E, 0x2C, 0x63];
                let mut cur = ::flm_fuzz::autarkie::AutarkieCursor::new(&tape);
                ::std::vec![Self::generate(&mut cur, 0)]
            }}
        }}"
    )
}

fn generate_struct_impl(type_name: &str, shape: &StructShape) -> String {
    match shape {
        StructShape::Unit => generate_unit_struct_impl(type_name),
        StructShape::Tuple(fields) => generate_tuple_struct_impl(type_name, fields),
        StructShape::Named(fields) => generate_named_struct_impl(type_name, fields),
    }
}

fn build_variant_constructor_expr(
    v: &ParsedVariant,
    cursor_ident: &str,
    depth_expr: &str,
) -> String {
    match &v.shape {
        VariantShape::Unit => format!("Self::{}", v.name),
        VariantShape::Tuple(fields) => {
            let arity = fields.len();
            let mut gen_args = Vec::with_capacity(arity);
            for _field_idx in 0..arity {
                gen_args.push(format!(
                    "::flm_fuzz::autarkie::Autarkie::generate({cursor_ident}, {depth_expr})"
                ));
            }
            format!("Self::{}({})", v.name, gen_args.join(", "))
        }
        VariantShape::Struct(fields) => {
            let mut body = String::new();
            for f in fields {
                body.push_str(&f.name);
                body.push_str(": ::flm_fuzz::autarkie::Autarkie::generate(");
                body.push_str(cursor_ident);
                body.push_str(", ");
                body.push_str(depth_expr);
                body.push_str("), ");
            }
            format!("Self::{} {{ {body} }}", v.name)
        }
    }
}

fn append_enum_variant_arms(
    idx: usize,
    n: usize,
    v: &ParsedVariant,
    arms_gen: &mut String,
    arms_mut: &mut String,
    arms_enc: &mut String,
    exhaustive_stmts: &mut String,
) {
    let pat = if idx + 1 == n {
        "_".to_owned()
    } else {
        idx.to_string()
    };
    let ctor_gen =
        build_variant_constructor_expr(v, "autarkie_cur_in", "autarkie_depth_in.saturating_add(1)");
    let idx_str = idx.to_string();
    let n_str = n.to_string();
    arms_gen.push_str(&pat);
    arms_gen.push_str(" => ");
    arms_gen.push_str(&ctor_gen);
    arms_gen.push_str(",\n");

    let seed_ctor = build_variant_constructor_expr(v, "&mut seed_cursor", "1");
    exhaustive_stmts.push_str("{\nlet seed_bytes = [");
    exhaustive_stmts.push_str(&idx_str);
    exhaustive_stmts.push_str("_u8, 0_u8, (");
    exhaustive_stmts.push_str(&idx_str);
    exhaustive_stmts
        .push_str("_u8).wrapping_mul(31).wrapping_add(7), 0_u8, 0x42, 0x00, 0x19, 0x00];\n");
    exhaustive_stmts.push_str(
        "let mut seed_cursor = ::flm_fuzz::autarkie::AutarkieCursor::with_max_depth(&seed_bytes, 1);\nseeds.push(",
    );
    exhaustive_stmts.push_str(&seed_ctor);
    exhaustive_stmts.push_str(");\n}\n");

    match &v.shape {
        VariantShape::Unit => {
            arms_mut.push_str("Self::");
            arms_mut.push_str(&v.name);
            arms_mut
                .push_str(" => { *self = Self::generate(autarkie_cur_in, autarkie_depth_in); }\n");

            arms_enc.push_str("Self::");
            arms_enc.push_str(&v.name);
            arms_enc.push_str(" => { ::flm_fuzz::autarkie::encode_index(autarkie_out_in, ");
            arms_enc.push_str(&idx_str);
            arms_enc.push_str(", ");
            arms_enc.push_str(&n_str);
            arms_enc.push_str("); }\n");
        }
        VariantShape::Tuple(fields) => {
            let arity = fields.len();
            let mut binds = Vec::with_capacity(arity);
            let mut muts = String::new();
            let mut encs = String::new();
            for i in 0..arity {
                let b = format!("f_{i}");
                muts.push_str("::flm_fuzz::autarkie::Autarkie::mutate(");
                muts.push_str(&b);
                muts.push_str(", autarkie_cur_in, autarkie_depth_in.saturating_add(1));\n");

                encs.push_str("::flm_fuzz::autarkie::Autarkie::encode_tape(");
                encs.push_str(&b);
                encs.push_str(", autarkie_out_in);\n");
                binds.push(b);
            }
            let joined_binds = binds.join(", ");
            arms_mut.push_str("Self::");
            arms_mut.push_str(&v.name);
            arms_mut.push('(');
            arms_mut.push_str(&joined_binds);
            arms_mut.push_str(") => { if autarkie_cur_in.next_index(4) != 0 { ");
            arms_mut.push_str(&muts);
            arms_mut.push_str(
                " } else { *self = Self::generate(autarkie_cur_in, autarkie_depth_in); } }\n",
            );

            arms_enc.push_str("Self::");
            arms_enc.push_str(&v.name);
            arms_enc.push('(');
            arms_enc.push_str(&joined_binds);
            arms_enc.push_str(") => { ::flm_fuzz::autarkie::encode_index(autarkie_out_in, ");
            arms_enc.push_str(&idx_str);
            arms_enc.push_str(", ");
            arms_enc.push_str(&n_str);
            arms_enc.push_str(");\n");
            arms_enc.push_str(&encs);
            arms_enc.push_str("}\n");
        }
        VariantShape::Struct(fields) => {
            let mut binds = Vec::with_capacity(fields.len());
            let mut muts = String::new();
            let mut encs = String::new();
            for f in fields {
                binds.push(f.name.clone());
                muts.push_str("::flm_fuzz::autarkie::Autarkie::mutate(");
                muts.push_str(&f.name);
                muts.push_str(", autarkie_cur_in, autarkie_depth_in.saturating_add(1));\n");

                encs.push_str("::flm_fuzz::autarkie::Autarkie::encode_tape(");
                encs.push_str(&f.name);
                encs.push_str(", autarkie_out_in);\n");
            }
            let joined_binds = binds.join(", ");
            arms_mut.push_str("Self::");
            arms_mut.push_str(&v.name);
            arms_mut.push_str(" { ");
            arms_mut.push_str(&joined_binds);
            arms_mut.push_str(" } => { if autarkie_cur_in.next_index(4) != 0 { ");
            arms_mut.push_str(&muts);
            arms_mut.push_str(
                " } else { *self = Self::generate(autarkie_cur_in, autarkie_depth_in); } }\n",
            );

            arms_enc.push_str("Self::");
            arms_enc.push_str(&v.name);
            arms_enc.push_str(" { ");
            arms_enc.push_str(&joined_binds);
            arms_enc.push_str(" } => { ::flm_fuzz::autarkie::encode_index(autarkie_out_in, ");
            arms_enc.push_str(&idx_str);
            arms_enc.push_str(", ");
            arms_enc.push_str(&n_str);
            arms_enc.push_str(");\n");
            arms_enc.push_str(&encs);
            arms_enc.push_str("}\n");
        }
    }
}

fn generate_enum_impl(type_name: &str, inner: &[LiteToken]) -> Result<String, String> {
    let variants = parse_enum_variants(type_name, inner);
    if variants.is_empty() {
        return Err(format!(
            "#[derive(Autarkie)] cannot be derived for uninhabited zero-variant enum `{type_name}`"
        ));
    }
    let n = variants.len();
    let variant_names_list: Vec<String> =
        variants.iter().map(|v| format!("\"{}\"", v.name)).collect();
    let non_recursive_indices: Vec<usize> = variants
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_recursive)
        .map(|(i, _)| i)
        .collect();

    let mut arms_gen = String::new();
    let mut arms_mut = String::new();
    let mut arms_enc = String::new();
    let mut exhaustive_stmts = String::new();
    for (idx, v) in variants.iter().enumerate() {
        append_enum_variant_arms(
            idx,
            n,
            v,
            &mut arms_gen,
            &mut arms_mut,
            &mut arms_enc,
            &mut exhaustive_stmts,
        );
    }

    let selector_expr = if non_recursive_indices.is_empty() || non_recursive_indices.len() == n {
        format!("autarkie_cur_in.next_index({n})")
    } else {
        let base_len = non_recursive_indices.len();
        let base_elems: Vec<String> = non_recursive_indices
            .iter()
            .map(ToString::to_string)
            .collect();
        let fallback = match non_recursive_indices.first() {
            Some(&idx) => idx,
            None => 0,
        };
        format!(
            "{{
                let raw_chosen = autarkie_cur_in.next_index({n});
                if autarkie_depth_in >= autarkie_cur_in.max_depth() {{
                    const BASE_VARIANTS: [usize; {base_len}] = [{}];
                    if BASE_VARIANTS.contains(&raw_chosen) {{
                        raw_chosen
                    }} else {{
                        BASE_VARIANTS
                            .get(raw_chosen % {base_len})
                            .copied()
                            .unwrap_or({fallback})
                    }}
                }} else {{
                    raw_chosen
                }}
            }}",
            base_elems.join(", ")
        )
    };

    Ok(format!(
        "impl ::flm_fuzz::autarkie::Autarkie for {type_name} {{
            const VARIANT_COUNT: usize = {n};
            const VARIANT_NAMES: &'static [&'static str] = &[{}];
            fn generate(
                autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                autarkie_depth_in: usize,
            ) -> Self {{
                let chosen = {selector_expr};
                match chosen {{
                    {arms_gen}
                }}
            }}
            fn mutate(
                &mut self,
                autarkie_cur_in: &mut ::flm_fuzz::autarkie::AutarkieCursor<'_>,
                autarkie_depth_in: usize,
            ) {{
                match self {{
                    {arms_mut}
                }}
            }}
            fn encode_tape(&self, autarkie_out_in: &mut ::std::vec::Vec<u8>) {{
                match self {{
                    {arms_enc}
                }}
            }}
            fn exhaustive_variant_seeds() -> ::std::vec::Vec<Self> {{
                let mut seeds = ::std::vec::Vec::with_capacity({n});
                {exhaustive_stmts}
                seeds
            }}
        }}",
        variant_names_list.join(", ")
    ))
}

fn expand_autarkie_tokens(tokens: &[LiteToken]) -> Result<String, String> {
    let mut idx = 0usize;
    let mut kind = String::new();
    let mut type_name = String::new();
    let mut body_group: Option<(LiteDelim, &[LiteToken])> = None;

    while let Some(tt) = tokens.get(idx) {
        idx = idx.saturating_add(1);
        match tt {
            LiteToken::Ident(s) => {
                if s == "union" {
                    return Err(
                        "#[derive(Autarkie)] does not support `union` items; use a `struct` or `enum`"
                            .to_owned(),
                    );
                }
                if s == "struct" || s == "enum" {
                    kind.clone_from(s);
                    if let Some(LiteToken::Ident(name_id)) = tokens.get(idx) {
                        idx = idx.saturating_add(1);
                        type_name.clone_from(name_id);
                    }
                }
            }
            LiteToken::Group(delim, inner)
                if !type_name.is_empty()
                    && (*delim == LiteDelim::Brace
                        || (kind == "struct" && *delim == LiteDelim::Parenthesis)) =>
            {
                body_group = Some((*delim, inner));
                break;
            }
            LiteToken::Punct(';') if !type_name.is_empty() && kind == "struct" => {
                break;
            }
            LiteToken::Group(_, _) | LiteToken::Punct(_) | LiteToken::Literal => {}
        }
    }

    if type_name.is_empty() || (kind != "struct" && kind != "enum") {
        return Err(
            "#[derive(Autarkie)] requires a non-generic named `struct` or `enum` item".to_owned(),
        );
    }

    if kind == "struct" {
        let shape = match body_group {
            None => StructShape::Unit,
            Some((LiteDelim::Parenthesis, inner)) => StructShape::Tuple(parse_tuple_fields(inner)),
            Some((_, inner)) => StructShape::Named(parse_named_fields(inner)),
        };
        Ok(generate_struct_impl(&type_name, &shape))
    } else if let Some((LiteDelim::Brace, inner)) = body_group {
        generate_enum_impl(&type_name, inner)
    } else {
        Err(format!(
            "#[derive(Autarkie)] enum `{type_name}` is missing a brace-delimited variant body"
        ))
    }
}

#[cfg(test)]
fn render_derive_output(tokens: &[LiteToken]) -> String {
    match expand_autarkie_tokens(tokens) {
        Ok(code) => code,
        Err(msg) => format!("compile_error!({msg:?});"),
    }
}

/// Derive macro generating `flm_fuzz::autarkie::Autarkie` compile-time structure-aware
/// generation, mutation, canonical tape encoding, and exhaustive variant seed tables over Rust
/// structs and enums.
#[proc_macro_derive(Autarkie)]
pub fn derive_autarkie(input: TokenStream) -> TokenStream {
    let lite_tokens = from_proc_macro_stream(input);
    let code = match expand_autarkie_tokens(&lite_tokens) {
        Ok(generated) => generated,
        Err(diag) => return compile_error_stream(&diag),
    };

    match code.parse() {
        Ok(stream) => stream,
        Err(lex_err) => compile_error_stream(&format!(
            "#[derive(Autarkie)] internal codegen lex error: {lex_err}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::{LiteDelim, LiteToken, render_derive_output};

    #[test]
    fn test_unsupported_shapes_emit_compile_error_diagnostics() {
        // 1. `union` item -> compile_error!
        let union_tokens = vec![
            LiteToken::Ident("union".to_owned()),
            LiteToken::Ident("RawBits".to_owned()),
            LiteToken::Group(
                LiteDelim::Brace,
                vec![
                    LiteToken::Ident("a".to_owned()),
                    LiteToken::Punct(':'),
                    LiteToken::Ident("u32".to_owned()),
                ],
            ),
        ];
        let out_union = render_derive_output(&union_tokens);
        assert!(
            out_union.starts_with("compile_error!(") && out_union.contains("union"),
            "expected compile_error! for union, got: {out_union}"
        );

        // 2. Empty / unrecognized item -> compile_error!
        let out_empty = render_derive_output(&[]);
        assert!(
            out_empty.starts_with("compile_error!("),
            "expected compile_error! for empty tokens, got: {out_empty}"
        );

        // 3. Enum missing brace body -> compile_error!
        let malformed_enum = vec![
            LiteToken::Ident("enum".to_owned()),
            LiteToken::Ident("MissingBody".to_owned()),
            LiteToken::Punct(';'),
        ];
        let out_malformed = render_derive_output(&malformed_enum);
        assert!(
            out_malformed.starts_with("compile_error!(") && out_malformed.contains("MissingBody"),
            "expected compile_error! for enum missing braces, got: {out_malformed}"
        );

        // 4. Zero-variant uninhabited enum -> compile_error!
        let empty_enum = vec![
            LiteToken::Ident("enum".to_owned()),
            LiteToken::Ident("NeverEnum".to_owned()),
            LiteToken::Group(LiteDelim::Brace, Vec::new()),
        ];
        let out_empty_enum = render_derive_output(&empty_enum);
        assert!(
            out_empty_enum.starts_with("compile_error!(") && out_empty_enum.contains("uninhabited"),
            "expected compile_error! for zero-variant enum, got: {out_empty_enum}"
        );
    }

    #[test]
    fn test_struct_and_enum_codegen_emit_encode_tape_and_generate() {
        let named_struct = vec![
            LiteToken::Ident("struct".to_owned()),
            LiteToken::Ident("DemoPair".to_owned()),
            LiteToken::Group(
                LiteDelim::Brace,
                vec![
                    LiteToken::Ident("head".to_owned()),
                    LiteToken::Punct(':'),
                    LiteToken::Ident("u32".to_owned()),
                    LiteToken::Punct(','),
                    LiteToken::Ident("tail".to_owned()),
                    LiteToken::Punct(':'),
                    LiteToken::Ident("u64".to_owned()),
                ],
            ),
        ];
        let code = render_derive_output(&named_struct);
        assert!(!code.contains("compile_error!"));
        assert!(code.contains("fn encode_tape"));
        assert!(code.contains("&self.head"));
        assert!(code.contains("&self.tail"));
    }
}
