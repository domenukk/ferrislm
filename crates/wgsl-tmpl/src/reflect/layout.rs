//! WGSL §14.4.1 type layout, Rust struct mirror synthesis, and constant expression evaluation.

use std::collections::{BTreeMap, BTreeSet};

use super::{ReflectedRustField, ReflectedRustStruct, StructMember, sanitized_struct_rust_name};

/// Maximum recursion depth when resolving WGSL type aliases, arrays, and nested structs.
const MAX_TYPE_RESOLUTION_DEPTH: usize = 16;

/// Decimal radix for integer literal parsing.
const DECIMAL_RADIX_USIZE: usize = 10;

/// Hexadecimal radix for integer literal parsing (`0x...`).
const HEX_RADIX_USIZE: usize = 16;

/// Keywords that Rust forbids even with raw-identifier escaping (`r#self`, etc.).
const UNRAWABLE_FIELD_KEYWORDS: &[&str] = &["Self", "crate", "self", "super"];

/// Computes `(size, align)` in bytes for a WGSL type according to WGSL §14.4.1, returning
/// `(0, 1)` if any transitive member type is unknown, skipped (e.g. `@if`), or imported.
pub(crate) fn type_size_and_align(
    raw_ty: &str,
    aliases: &BTreeMap<String, String>,
    structs: &BTreeMap<String, Vec<StructMember>>,
    consts: &BTreeMap<String, usize>,
) -> (usize, usize) {
    try_type_size_and_align_bounded(raw_ty, aliases, structs, consts, 0).unwrap_or((0, 1))
}

fn try_type_size_and_align_bounded(
    raw_ty: &str,
    aliases: &BTreeMap<String, String>,
    structs: &BTreeMap<String, Vec<StructMember>>,
    consts: &BTreeMap<String, usize>,
    depth: usize,
) -> Option<(usize, usize)> {
    if depth >= MAX_TYPE_RESOLUTION_DEPTH {
        return None;
    }
    let ty = raw_ty.trim();
    if let Some(target) = aliases.get(ty) {
        return try_type_size_and_align_bounded(target, aliases, structs, consts, depth + 1);
    }
    match ty {
        "f16" => return Some((2, 2)),
        "f32" | "i32" | "u32" | "bool" | "vec2h" => return Some((4, 4)),
        "vec3h" => return Some((6, 8)),
        "vec4h" | "vec2f" | "vec2u" | "vec2i" => return Some((8, 8)),
        "vec3f" | "vec3u" | "vec3i" => return Some((12, 16)),
        "vec4f" | "vec4u" | "vec4i" => return Some((16, 16)),
        _ => {}
    }

    if let Some((cols, rows, elem_size)) = parse_shorthand_matrix(ty) {
        return Some(matrix_size_and_align(cols, rows, elem_size, elem_size));
    }

    if let Some((generic, inner)) = ty
        .split_once('<')
        .and_then(|(g, rest)| rest.strip_suffix('>').map(|i| (g.trim(), i.trim())))
    {
        if generic == "atomic" {
            return Some((4, 4));
        }
        if let Some(dim_str) = generic.strip_prefix("vec")
            && let Some(dim) = parse_decimal_usize(dim_str)
            && (2..=4).contains(&dim)
        {
            let (s, a) =
                try_type_size_and_align_bounded(inner, aliases, structs, consts, depth + 1)?;
            let align_mult: usize = if dim == 2 { 2 } else { 4 };
            return Some((dim.saturating_mul(s), align_mult.saturating_mul(a)));
        }
        if let Some(dims) = generic.strip_prefix("mat")
            && let Some((cols, rows)) = parse_matrix_dims(dims)
        {
            let (s, a) =
                try_type_size_and_align_bounded(inner, aliases, structs, consts, depth + 1)?;
            return Some(matrix_size_and_align(cols, rows, s, a));
        }
        if generic == "array" {
            let parts = split_top_level(inner, ',');
            if let Some(&elem_ty) = parts.first() {
                let (elem_size, elem_align) =
                    try_type_size_and_align_bounded(elem_ty, aliases, structs, consts, depth + 1)?;
                let count = parts
                    .get(1)
                    .and_then(|c| eval_usize_expr(c.trim(), consts))?;
                let stride = round_up(elem_size, elem_align);
                return Some((count.saturating_mul(stride), elem_align));
            }
        }
    }

    if let Some(members) = structs.get(ty) {
        let mut offset = 0_usize;
        let mut struct_align = 1_usize;
        for member in members {
            let (mut field_size, mut field_align) =
                try_type_size_and_align_bounded(&member.ty, aliases, structs, consts, depth + 1)?;
            if let Some(a) = member.custom_align {
                field_align = field_align.max(a);
            }
            if let Some(s) = member.custom_size {
                field_size = field_size.max(s);
            }
            offset = round_up(offset, field_align);
            offset = offset.saturating_add(field_size);
            struct_align = struct_align.max(field_align);
        }
        return Some((round_up(offset, struct_align), struct_align));
    }

    None
}

/// WGSL §14.4.1 matrix size and alignment for `cols` columns of `rows`-element vectors.
const fn matrix_size_and_align(
    cols: usize,
    rows: usize,
    elem_size: usize,
    elem_align: usize,
) -> (usize, usize) {
    let mult: usize = if rows == 2 { 2 } else { 4 };
    let col_align = mult.saturating_mul(elem_align);
    let col_size = rows.saturating_mul(elem_size);
    let col_stride = round_up(col_size, col_align);
    (cols.saturating_mul(col_stride), col_align)
}

/// Parses `CxR` matrix dimension strings where `C` and `R` are in `2..=4`.
fn parse_matrix_dims(dims: &str) -> Option<(usize, usize)> {
    let (c_str, r_str) = dims.split_once('x')?;
    let cols = parse_decimal_usize(c_str)?;
    let rows = parse_decimal_usize(r_str)?;
    ((2..=4).contains(&cols) && (2..=4).contains(&rows)).then_some((cols, rows))
}

/// Parses shorthand matrix aliases (`mat2x2f`..`mat4x4f`, `mat2x2h`..`mat4x4h`) into
/// `(cols, rows, scalar_bytes)`.
fn parse_shorthand_matrix(ty: &str) -> Option<(usize, usize, usize)> {
    let rest = ty.strip_prefix("mat")?;
    let (dims, elem_size) = if let Some(d) = rest.strip_suffix('f') {
        (d, 4_usize)
    } else {
        let d = rest.strip_suffix('h')?;
        (d, 2_usize)
    };
    let (cols, rows) = parse_matrix_dims(dims)?;
    Some((cols, rows, elem_size))
}

/// Resolves a stride-padded element type (such as `vec3<f32>` or `vec3<f16>`, including aliases)
/// into its exact WGSL array-stride wrapper ([`crate::PaddedVec3`] / [`crate::PaddedVec3F16`]).
fn resolve_padded_array_elem_rust_type(
    raw_ty: &str,
    aliases: &BTreeMap<String, String>,
) -> Option<(&'static str, bool)> {
    let mut cur = raw_ty.trim();
    for _ in 0..MAX_TYPE_RESOLUTION_DEPTH {
        if let Some(target) = aliases.get(cur) {
            cur = target.trim();
        } else {
            break;
        }
    }
    match cur {
        "vec3<f32>" | "vec3f" => return Some(("::wgsl_tmpl::PaddedVec3<f32>", true)),
        "vec3<u32>" | "vec3u" => return Some(("::wgsl_tmpl::PaddedVec3<u32>", false)),
        "vec3<i32>" | "vec3i" => return Some(("::wgsl_tmpl::PaddedVec3<i32>", false)),
        "vec3<f16>" | "vec3h" => return Some(("::wgsl_tmpl::PaddedVec3F16", false)),
        _ => {}
    }
    let (generic, mut inner) = cur
        .split_once('<')
        .and_then(|(g, r)| r.strip_suffix('>').map(|i| (g.trim(), i.trim())))?;
    if generic != "vec3" {
        return None;
    }
    for _ in 0..MAX_TYPE_RESOLUTION_DEPTH {
        if let Some(target) = aliases.get(inner) {
            inner = target.trim();
        } else {
            break;
        }
    }
    match inner {
        "f32" => Some(("::wgsl_tmpl::PaddedVec3<f32>", true)),
        "u32" => Some(("::wgsl_tmpl::PaddedVec3<u32>", false)),
        "i32" => Some(("::wgsl_tmpl::PaddedVec3<i32>", false)),
        "f16" => Some(("::wgsl_tmpl::PaddedVec3F16", false)),
        _ => None,
    }
}

/// Parses any WGSL matrix type (`matCxR<f32>`, `matCxR<f16>`, `matCxRf`, `matCxRh`) into
/// `(cols, rows, rust_scalar, has_float)`.
fn parse_matrix_rust_type(
    ty: &str,
    aliases: &BTreeMap<String, String>,
) -> Option<(usize, usize, &'static str, bool)> {
    if let Some((cols, rows, elem_size)) = parse_shorthand_matrix(ty) {
        return if elem_size == 4 {
            Some((cols, rows, "f32", true))
        } else {
            Some((cols, rows, "u16", false))
        };
    }
    let (generic, inner) = ty
        .split_once('<')
        .and_then(|(g, rest)| rest.strip_suffix('>').map(|i| (g.trim(), i.trim())))?;
    let dims = generic.strip_prefix("mat")?;
    let (cols, rows) = parse_matrix_dims(dims)?;
    let mut resolved_inner = inner;
    for _ in 0..MAX_TYPE_RESOLUTION_DEPTH {
        if let Some(target) = aliases.get(resolved_inner) {
            resolved_inner = target.trim();
        } else {
            break;
        }
    }
    match resolved_inner {
        "f32" => Some((cols, rows, "f32", true)),
        "f16" => Some((cols, rows, "u16", false)),
        _ => None,
    }
}

/// Maps a WGSL type to a host-compatible Rust type and records whether it contains `f32`.
pub(crate) fn wgsl_to_rust_type(
    raw_ty: &str,
    aliases: &BTreeMap<String, String>,
    structs: &BTreeMap<String, Vec<StructMember>>,
    struct_rust_names: &BTreeMap<String, String>,
    consts: &BTreeMap<String, usize>,
) -> Option<(String, bool)> {
    wgsl_to_rust_type_bounded(raw_ty, aliases, structs, struct_rust_names, consts, 0)
}

fn wgsl_to_rust_type_bounded(
    raw_ty: &str,
    aliases: &BTreeMap<String, String>,
    structs: &BTreeMap<String, Vec<StructMember>>,
    struct_rust_names: &BTreeMap<String, String>,
    consts: &BTreeMap<String, usize>,
    depth: usize,
) -> Option<(String, bool)> {
    if depth >= MAX_TYPE_RESOLUTION_DEPTH {
        return None;
    }
    let ty = raw_ty.trim();
    if let Some(target) = aliases.get(ty) {
        return wgsl_to_rust_type_bounded(
            target,
            aliases,
            structs,
            struct_rust_names,
            consts,
            depth + 1,
        );
    }
    let (rust_ty, has_float) = match ty {
        "f32" => ("f32".to_owned(), true),
        "f16" => ("u16".to_owned(), false),
        "i32" => ("i32".to_owned(), false),
        "u32" => ("u32".to_owned(), false),
        // WGSL `bool` is not host-shareable (§14.4.1), so omit structs carrying `bool` fields.
        "bool" => return None,
        "vec2<f32>" | "vec2f" => ("[f32; 2]".to_owned(), true),
        "vec3<f32>" | "vec3f" => ("[f32; 3]".to_owned(), true),
        "vec4<f32>" | "vec4f" => ("[f32; 4]".to_owned(), true),
        "vec2<u32>" | "vec2u" => ("[u32; 2]".to_owned(), false),
        "vec3<u32>" | "vec3u" => ("[u32; 3]".to_owned(), false),
        "vec4<u32>" | "vec4u" => ("[u32; 4]".to_owned(), false),
        "vec2<i32>" | "vec2i" => ("[i32; 2]".to_owned(), false),
        "vec3<i32>" | "vec3i" => ("[i32; 3]".to_owned(), false),
        "vec4<i32>" | "vec4i" => ("[i32; 4]".to_owned(), false),
        "vec2<f16>" | "vec2h" => ("[u16; 2]".to_owned(), false),
        "vec3<f16>" | "vec3h" => ("[u16; 3]".to_owned(), false),
        "vec4<f16>" | "vec4h" => ("[u16; 4]".to_owned(), false),
        _ => {
            if let Some((generic, inner)) = ty
                .split_once('<')
                .and_then(|(g, rest)| rest.strip_suffix('>').map(|i| (g.trim(), i.trim())))
                && let Some(dim_str) = generic.strip_prefix("vec")
                && let Some(dim) = parse_decimal_usize(dim_str)
                && (2..=4).contains(&dim)
            {
                let (scalar_rust, has_f32) = wgsl_to_rust_type_bounded(
                    inner,
                    aliases,
                    structs,
                    struct_rust_names,
                    consts,
                    depth + 1,
                )?;
                if matches!(scalar_rust.as_str(), "f32" | "u16" | "i32" | "u32") {
                    return Some((format!("[{scalar_rust}; {dim}]"), has_f32));
                }
            }
            if let Some((cols, rows, scalar_ty, has_f32)) = parse_matrix_rust_type(ty, aliases) {
                // WGSL §14.4.1: 3-row matrices have column stride 4 * sizeof(T).
                let col_elems = if rows == 3 { 4 } else { rows };
                return Some((format!("[[{scalar_ty}; {col_elems}]; {cols}]"), has_f32));
            }
            if let Some((generic, inner)) = ty
                .split_once('<')
                .and_then(|(g, rest)| rest.strip_suffix('>').map(|i| (g.trim(), i.trim())))
                && generic == "array"
            {
                let parts = split_top_level(inner, ',');
                let valid_arity = parts.len() == 2
                    || (parts.len() == 3
                        && parts
                            .get(2)
                            .is_some_and(|trailing| trailing.trim().is_empty()));
                if let (Some(&elem_part), Some(&count_part)) = (parts.first(), parts.get(1))
                    && valid_arity
                {
                    let elem_ty = elem_part.trim();
                    let count_str = count_part.trim();
                    let (elem_size, elem_align) = try_type_size_and_align_bounded(
                        elem_ty,
                        aliases,
                        structs,
                        consts,
                        depth + 1,
                    )?;
                    let (elem_rust, elem_has_float) =
                        if elem_size == round_up(elem_size, elem_align) {
                            wgsl_to_rust_type_bounded(
                                elem_ty,
                                aliases,
                                structs,
                                struct_rust_names,
                                consts,
                                depth + 1,
                            )?
                        } else {
                            let (padded_ty, has_f32) =
                                resolve_padded_array_elem_rust_type(elem_ty, aliases)?;
                            (padded_ty.to_owned(), has_f32)
                        };
                    let count = eval_usize_expr(count_str, consts)?;
                    let count_lit = crate::names::format_usize_literal(count);
                    return Some((format!("[{elem_rust}; {count_lit}]"), elem_has_float));
                }
            }
            if let Some(members) = structs.get(ty) {
                let mut struct_has_float = false;
                for member in members {
                    let (field_rust, field_has_float) = wgsl_to_rust_type_bounded(
                        &member.ty,
                        aliases,
                        structs,
                        struct_rust_names,
                        consts,
                        depth + 1,
                    )?;
                    if field_rust.is_empty() {
                        return None;
                    }
                    if field_has_float {
                        struct_has_float = true;
                    }
                }
                let rust_ident = struct_rust_names
                    .get(ty)
                    .cloned()
                    .unwrap_or_else(|| sanitized_struct_rust_name(ty));
                return Some((rust_ident, struct_has_float));
            }
            return None;
        }
    };
    Some((rust_ty, has_float))
}

/// Normalizes a WGSL member identifier (`camelCase`, `SCREAMING_SNAKE`, or `_`-prefixed) into
/// a candidate un-escaped `snake_case` Rust field name (`non_snake_case`-clean without `#[allow]`).
fn base_field_name(raw_name: &str) -> String {
    let trimmed = if raw_name.starts_with('_') {
        let stripped = raw_name.trim_start_matches('_');
        if stripped.is_empty() { "pad" } else { stripped }
    } else {
        raw_name
    };
    let snake = ident_to_rust_snake(trimmed);
    let base = if snake.is_empty() {
        "pad"
    } else {
        snake.as_str()
    };
    if UNRAWABLE_FIELD_KEYWORDS.contains(&base) {
        format!("{base}_")
    } else {
        base.to_owned()
    }
}

/// Converts a shader identifier (`viewProj`, `MAX_VAL`, `q8_1`, `fftSize`) to idiomatic `snake_case`.
pub(crate) fn ident_to_rust_snake(ident: &str) -> String {
    if !ident.bytes().any(|b| b.is_ascii_uppercase()) {
        return ident.to_owned();
    }
    let chars: Vec<char> = ident.chars().collect();
    let mut out = String::with_capacity(ident.len().saturating_add(4));
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '_' {
            if !out.ends_with('_') && !out.is_empty() {
                out.push('_');
            }
            continue;
        }
        if ch.is_ascii_uppercase() {
            let prev = idx.checked_sub(1).and_then(|p| chars.get(p)).copied();
            let next = chars.get(idx.saturating_add(1)).copied();
            let split_before = prev.is_some_and(|p| {
                p != '_'
                    && (p.is_ascii_lowercase()
                        || p.is_ascii_digit()
                        || (p.is_ascii_uppercase() && next.is_some_and(|n| n.is_ascii_lowercase())))
            });
            if split_before && !out.ends_with('_') {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out.trim_matches('_').to_owned()
}

/// Formats a normalized Rust field name into `pub <ident>`, using `r#` only for rawable keywords.
fn format_pub_field_ident(name: &str) -> String {
    if crate::codegen::is_rust_keyword(name) && !UNRAWABLE_FIELD_KEYWORDS.contains(&name) {
        format!("pub r#{name}")
    } else {
        format!("pub {name}")
    }
}

/// Allocates a unique synthesized padding field identifier (`pad0`, `pad1`, ...) that does not
/// collide with any user-declared field or previously emitted padding field.
fn alloc_pad_ident(pad_idx: &mut usize, used_names: &mut BTreeSet<String>) -> String {
    loop {
        let candidate = format!("pad{}", *pad_idx);
        *pad_idx = pad_idx.saturating_add(1);
        if used_names.insert(candidate.clone()) {
            return format!("pub {candidate}");
        }
    }
}

/// Pre-computes unique normalized Rust field identifiers for every struct member so that
/// generated padding fields (`pad0`, `pad1`, ...) never collide with a subsequent user field,
/// and collisions like `a` vs `_a` are disambiguated cleanly (`a`, `a_1`, ...).
fn assign_member_field_names(members: &[StructMember]) -> (Vec<String>, BTreeSet<String>) {
    let mut assigned = Vec::with_capacity(members.len());
    let mut used = BTreeSet::new();
    for member in members {
        let base = base_field_name(&member.name);
        if used.insert(base.clone()) {
            assigned.push(base);
            continue;
        }
        let mut suffix = 1_usize;
        loop {
            let candidate = format!("{base}_{suffix}");
            if used.insert(candidate.clone()) {
                assigned.push(candidate);
                break;
            }
            suffix = suffix.saturating_add(1);
        }
    }
    (assigned, used)
}

/// Reflected Rust struct representation of a parsed WGSL struct.
pub(crate) fn reflect_rust_struct(
    name: &str,
    members: &[StructMember],
    aliases: &BTreeMap<String, String>,
    structs: &BTreeMap<String, Vec<StructMember>>,
    struct_rust_names: &BTreeMap<String, String>,
    consts: &BTreeMap<String, usize>,
) -> Option<ReflectedRustStruct> {
    let rust_name = struct_rust_names
        .get(name)
        .cloned()
        .unwrap_or_else(|| sanitized_struct_rust_name(name));
    let (member_names, mut used_names) = assign_member_field_names(members);

    let mut fields = Vec::new();
    let mut offset = 0_usize;
    let mut struct_align = 1_usize;
    let mut pad_idx = 0_usize;
    let mut has_floats = false;

    for (member, field_name) in members.iter().zip(member_names.iter()) {
        let (ty_size, ty_align) =
            try_type_size_and_align_bounded(&member.ty, aliases, structs, consts, 0)?;
        let align = member.custom_align.map_or(ty_align, |a| a.max(ty_align));
        let size = member.custom_size.map_or(ty_size, |s| s.max(ty_size));
        struct_align = struct_align.max(align);

        let aligned_offset = round_up(offset, align);
        if aligned_offset > offset {
            let pad_bytes = aligned_offset.saturating_sub(offset);
            let pad_lit = crate::names::format_usize_literal(pad_bytes);
            let pad_ident = alloc_pad_ident(&mut pad_idx, &mut used_names);
            fields.push(ReflectedRustField {
                ident: pad_ident,
                ty: format!("[u8; {pad_lit}]"),
                doc: format!(
                    "Padding to align `{}` to offset {aligned_offset}.",
                    member.name
                ),
            });
        }

        let (rust_ty, member_has_float) =
            wgsl_to_rust_type(&member.ty, aliases, structs, struct_rust_names, consts)?;
        if member_has_float {
            has_floats = true;
        }

        fields.push(ReflectedRustField {
            ident: format_pub_field_ident(field_name),
            ty: rust_ty,
            doc: format!(
                "WGSL member `{}: {}` at offset {aligned_offset}.",
                member.name, member.ty
            ),
        });

        if size > ty_size {
            let tail_pad = size.saturating_sub(ty_size);
            let tail_lit = crate::names::format_usize_literal(tail_pad);
            let pad_ident = alloc_pad_ident(&mut pad_idx, &mut used_names);
            fields.push(ReflectedRustField {
                ident: pad_ident,
                ty: format!("[u8; {tail_lit}]"),
                doc: format!("Trailing padding for `@size({size})` on `{}`.", member.name),
            });
        }

        offset = aligned_offset.saturating_add(size);
    }

    let total_size = round_up(offset, struct_align);
    if total_size > offset {
        let pad_bytes = total_size.saturating_sub(offset);
        let pad_lit = crate::names::format_usize_literal(pad_bytes);
        let pad_ident = alloc_pad_ident(&mut pad_idx, &mut used_names);
        fields.push(ReflectedRustField {
            ident: pad_ident,
            ty: format!("[u8; {pad_lit}]"),
            doc: format!("Trailing padding to align total struct size to {total_size} bytes."),
        });
    }

    Some(ReflectedRustStruct {
        wgsl_name: name.to_owned(),
        rust_name,
        fields,
        size: total_size,
        align: struct_align,
        has_floats,
    })
}

/// Strips outer balanced parentheses `( ... )` only when the opening `(` at index `0`
/// matches the closing `)` at `s.len() - 1`.
fn strip_balanced_outer_parens(mut s: &str) -> &str {
    loop {
        s = s.trim();
        if !s.starts_with('(') || !s.ends_with(')') {
            return s;
        }
        let mut depth = 0_usize;
        let mut wraps_entire_expr = true;
        for (idx, ch) in s.char_indices() {
            match ch {
                '(' => depth = depth.saturating_add(1),
                ')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 && idx.saturating_add(1) < s.len() {
                        wraps_entire_expr = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_entire_expr && depth == 0 {
            if let Some(inner) = s.get(1..s.len().saturating_sub(1)) {
                s = inner;
            } else {
                return s;
            }
        } else {
            return s;
        }
    }
}

/// Finds the last occurrence of any operator in `ops` at parenthesis depth `0`
/// (right-to-left so left-associative chains like `A - B - C` parse as `(A - B) - C`).
fn rfind_top_level_op<'a>(
    expr: &'a str,
    ops: &[&'static str],
) -> Option<(&'a str, &'static str, &'a str)> {
    let bytes = expr.as_bytes();
    let mut depth = 0_usize;
    let mut best: Option<(usize, &'static str)> = None;

    let mut idx = 0_usize;
    while let Some(&b) = bytes.get(idx) {
        match b {
            b'(' => {
                depth = depth.saturating_add(1);
                idx = idx.saturating_add(1);
            }
            b')' => {
                if depth == 0 {
                    return None;
                }
                depth = depth.saturating_sub(1);
                idx = idx.saturating_add(1);
            }
            _ if depth == 0 => {
                let tail = expr.get(idx..)?;
                let mut matched: Option<&'static str> = None;
                for &op in ops {
                    if tail.starts_with(op) {
                        // Avoid matching single `|`/`&` as part of logical `||`/`&&`.
                        if op == "|"
                            && (tail.starts_with("||")
                                || (idx > 0 && bytes.get(idx.wrapping_sub(1)) == Some(&b'|')))
                        {
                            continue;
                        }
                        if op == "&"
                            && (tail.starts_with("&&")
                                || (idx > 0 && bytes.get(idx.wrapping_sub(1)) == Some(&b'&')))
                        {
                            continue;
                        }
                        matched = Some(op);
                        break;
                    }
                }
                if let Some(op) = matched {
                    best = Some((idx, op));
                    idx = idx.saturating_add(op.len());
                } else {
                    idx = idx.saturating_add(1);
                }
            }
            _ => {
                idx = idx.saturating_add(1);
            }
        }
    }
    if depth != 0 {
        return None;
    }
    let (pos, op) = best?;
    let lhs = expr.get(..pos)?.trim();
    let rhs = expr.get(pos.saturating_add(op.len())..)?.trim();
    if lhs.is_empty() || rhs.is_empty() {
        return None;
    }
    Some((lhs, op, rhs))
}

/// Maximum recursion depth when evaluating reflected constant integer expressions.
const MAX_CONST_EXPR_DEPTH: usize = 32;

/// Evaluates a constant integer expression (`64`, `0x40u`, `NAME`, `(A + B) * (C - D)`, `1u << N`).
pub(crate) fn eval_usize_expr(expr: &str, consts: &BTreeMap<String, usize>) -> Option<usize> {
    eval_usize_expr_bounded(expr, consts, 0)
}

fn eval_usize_expr_bounded(
    expr: &str,
    consts: &BTreeMap<String, usize>,
    depth: usize,
) -> Option<usize> {
    if depth >= MAX_CONST_EXPR_DEPTH {
        return None;
    }
    let next_depth = depth.saturating_add(1);
    let trimmed = strip_balanced_outer_parens(expr);
    if trimmed.is_empty() {
        return None;
    }

    // Precedence 1 (lowest): bitwise OR `|`
    if let Some((l, _, r)) = rfind_top_level_op(trimmed, &["|"]) {
        let lv = eval_usize_expr_bounded(l, consts, next_depth)?;
        let rv = eval_usize_expr_bounded(r, consts, next_depth)?;
        return Some(lv | rv);
    }

    // Precedence 2: bitwise XOR `^`
    if let Some((l, _, r)) = rfind_top_level_op(trimmed, &["^"]) {
        let lv = eval_usize_expr_bounded(l, consts, next_depth)?;
        let rv = eval_usize_expr_bounded(r, consts, next_depth)?;
        return Some(lv ^ rv);
    }

    // Precedence 3: bitwise AND `&`
    if let Some((l, _, r)) = rfind_top_level_op(trimmed, &["&"]) {
        let lv = eval_usize_expr_bounded(l, consts, next_depth)?;
        let rv = eval_usize_expr_bounded(r, consts, next_depth)?;
        return Some(lv & rv);
    }

    // Precedence 4: shifts `<<`, `>>`
    if let Some((l, op, r)) = rfind_top_level_op(trimmed, &["<<", ">>"]) {
        let lv = eval_usize_expr_bounded(l, consts, next_depth)?;
        let Ok(rv) = u32::try_from(eval_usize_expr_bounded(r, consts, next_depth)?) else {
            return None;
        };
        return match op {
            "<<" => lv.checked_shl(rv),
            ">>" => lv.checked_shr(rv),
            _ => None,
        };
    }

    // Precedence 5: addition `+` and subtraction `-`
    if let Some((l, op, r)) = rfind_top_level_op(trimmed, &["+", "-"]) {
        let lv = eval_usize_expr_bounded(l, consts, next_depth)?;
        let rv = eval_usize_expr_bounded(r, consts, next_depth)?;
        return match op {
            "+" => lv.checked_add(rv),
            "-" => lv.checked_sub(rv),
            _ => None,
        };
    }

    // Precedence 6: multiplication `*`, division `/`, remainder `%`
    if let Some((l, op, r)) = rfind_top_level_op(trimmed, &["*", "/", "%"]) {
        let lv = eval_usize_expr_bounded(l, consts, next_depth)?;
        let rv = eval_usize_expr_bounded(r, consts, next_depth)?;
        return match op {
            "*" => lv.checked_mul(rv),
            "/" => lv.checked_div(rv),
            "%" => lv.checked_rem(rv),
            _ => None,
        };
    }

    if let Some(&val) = consts.get(trimmed) {
        return Some(val);
    }

    let digits = trimmed.trim_end_matches(['u', 'i']);
    if let Some(hex) = digits
        .strip_prefix("0x")
        .or_else(|| digits.strip_prefix("0X"))
    {
        parse_hex_usize(hex)
    } else {
        parse_decimal_usize(digits)
    }
}

/// Parses an unsigned hexadecimal digit sequence (`[0-9a-fA-F]+`) into `usize`,
/// returning `None` on invalid digits or overflow.
fn parse_hex_usize(digits: &str) -> Option<usize> {
    if digits.is_empty() {
        return None;
    }
    let mut acc = 0_usize;
    for b in digits.bytes() {
        let nibble = match b {
            b'0'..=b'9' => usize::from(b - b'0'),
            b'a'..=b'f' => usize::from(b - b'a').saturating_add(10),
            b'A'..=b'F' => usize::from(b - b'A').saturating_add(10),
            _ => return None,
        };
        acc = acc.checked_mul(HEX_RADIX_USIZE)?.checked_add(nibble)?;
    }
    Some(acc)
}

const DECIMAL_RADIX_U32: u32 = 10;

pub(crate) fn parse_decimal_u32(digits: &str) -> Option<u32> {
    if digits.is_empty() {
        return None;
    }
    let mut acc = 0_u32;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc
            .checked_mul(DECIMAL_RADIX_U32)?
            .checked_add(u32::from(b - b'0'))?;
    }
    Some(acc)
}

pub(crate) fn parse_decimal_usize(digits: &str) -> Option<usize> {
    if digits.is_empty() {
        return None;
    }
    let mut acc = 0_usize;
    for b in digits.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc
            .checked_mul(DECIMAL_RADIX_USIZE)?
            .checked_add(usize::from(b - b'0'))?;
    }
    Some(acc)
}

/// Splits `text` by `sep` only at top-level bracket depth (`<>` and `()` depth == 0), skipping
/// `<<` and `>>` bit-shift operators inside constant expressions (e.g. `@align(1u << 4u)` or
/// `array<f32, 1u << 4u>`).
pub(crate) fn split_top_level(text: &str, sep: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut angle = 0_usize;
    let mut paren = 0_usize;
    let mut start = 0_usize;
    let mut idx = 0_usize;
    while let Some(tail) = text.get(idx..) {
        let Some(ch) = tail.chars().next() else {
            break;
        };
        if tail.starts_with("<<") || (tail.starts_with(">>") && (paren > 0 || angle == 0)) {
            idx = idx.saturating_add(2);
            continue;
        }
        match ch {
            '(' => paren = paren.saturating_add(1),
            ')' => paren = paren.saturating_sub(1),
            '<' if paren == 0 => angle = angle.saturating_add(1),
            '>' if paren == 0 => angle = angle.saturating_sub(1),
            c if c == sep && angle == 0 && paren == 0 => {
                if let Some(part) = text.get(start..idx) {
                    out.push(part);
                }
                start = idx.saturating_add(ch.len_utf8());
            }
            _ => {}
        }
        idx = idx.saturating_add(ch.len_utf8());
    }
    if let Some(tail) = text.get(start..) {
        out.push(tail);
    }
    out
}

/// Rounds `value` up to the next multiple of `align`.
pub(crate) const fn round_up(value: usize, align: usize) -> usize {
    if align <= 1 {
        return value;
    }
    let Some(rem) = value.checked_rem(align) else {
        return value;
    };
    if rem == 0 {
        value
    } else {
        value.saturating_add(align.saturating_sub(rem))
    }
}
