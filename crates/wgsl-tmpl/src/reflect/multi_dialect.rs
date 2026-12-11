//! Static binding, push-constant, and entry-point reflection for MSL (`.tmpl.metal`) and
//! GLSL 460 (`.tmpl.glsl`) compute shaders.

use std::collections::BTreeMap;

use super::{
    BindingAccess, BindingSlot, ReflectedShaderLayout, ShaderStage,
    layout::{parse_decimal_u32, type_size_and_align},
    strip_all_comments,
};
use crate::names::{is_identifier, split_leading_identifier};

/// Inspects an expanded MSL compute shader and extracts its `kernel void <name>` entry points,
/// `[[buffer(N)]]` bindings, and `constant <Struct>& ... [[buffer(N)]]` push-constant size.
#[must_use]
pub fn reflect_msl_layout(source: &str) -> ReflectedShaderLayout {
    let clean = strip_all_comments(source);
    let structs = parse_c_structs(&clean);
    let mut bindings: Vec<BindingSlot> = Vec::new();
    let mut named_bindings: Vec<(String, BindingSlot)> = Vec::new();
    let mut entry_points: Vec<String> = Vec::new();
    let mut push_constant_ty: Option<String> = None;

    let mut cursor = 0_usize;
    while let Some(rel) = clean.get(cursor..).and_then(|t| t.find("kernel")) {
        let pos = cursor.saturating_add(rel);
        let after = pos.saturating_add(6);
        let before_ok = pos == 0
            || clean
                .as_bytes()
                .get(pos.saturating_sub(1))
                .is_some_and(|&b| !crate::names::is_identifier_char(char::from(b)));
        if !before_ok {
            cursor = after;
            continue;
        }
        let Some(tail) = clean.get(after..) else {
            break;
        };
        if !tail.starts_with(char::is_whitespace) {
            cursor = after;
            continue;
        }
        let rest = tail.trim_start();
        let Some(after_void) = rest
            .strip_prefix("void")
            .filter(|r| r.starts_with(char::is_whitespace))
            .map(str::trim_start)
        else {
            cursor = after;
            continue;
        };
        let Some((ep_name, after_ep)) = split_leading_identifier(after_void) else {
            cursor = after;
            continue;
        };
        if !entry_points.iter().any(|e| e == ep_name) {
            entry_points.push(ep_name.to_owned());
        }
        let Some(open_paren) = after_ep.find('(') else {
            cursor = after;
            continue;
        };
        let params_start = open_paren.saturating_add(1);
        if let Some(params_end) = find_matching_paren(after_ep, params_start)
            && let Some(params_str) = after_ep.get(params_start..params_end)
        {
            for param in params_str.split(',') {
                if let Some((name, slot, const_struct)) = parse_msl_buffer_param(param) {
                    if !bindings
                        .iter()
                        .any(|b| b.group == slot.group && b.binding == slot.binding)
                    {
                        bindings.push(slot);
                        named_bindings.push((name, slot));
                    }
                    if push_constant_ty.is_none()
                        && let Some(ty) = const_struct
                    {
                        push_constant_ty = Some(ty);
                    }
                }
            }
        }
        cursor = after;
    }

    bindings.sort_by_key(|b| (b.group, b.binding));
    named_bindings.sort_by_key(|(_, b)| (b.group, b.binding));

    let push_constant_bytes = match push_constant_ty.as_deref() {
        Some(ty) => msl_type_size_or_zero(ty, &structs),
        None => 0,
    };

    let entry_point_stages = entry_points
        .iter()
        .map(|ep| (ep.clone(), ShaderStage::Compute))
        .collect();

    ReflectedShaderLayout {
        bindings,
        named_bindings,
        push_constant_bytes,
        push_constant_ty,
        structs: Vec::new(),
        entry_points,
        entry_point_stages,
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
    }
}

/// Inspects an expanded GLSL 460 compute shader and extracts its `layout(set = G, binding = B)`
/// bindings, `layout(push_constant)` block size, and `main` entry point.
#[must_use]
pub fn reflect_glsl_layout(source: &str) -> ReflectedShaderLayout {
    let clean = strip_all_comments(source);
    let structs = parse_c_structs(&clean);
    let mut bindings: Vec<BindingSlot> = Vec::new();
    let mut named_bindings: Vec<(String, BindingSlot)> = Vec::new();
    let mut push_constant_bytes = 0_usize;
    let mut push_constant_ty: Option<String> = None;
    let mut entry_points: Vec<String> = Vec::new();

    if has_glsl_void_main(&clean) {
        entry_points.push("main".to_owned());
    }

    let mut cursor = 0_usize;
    while let Some(rel) = clean.get(cursor..).and_then(|t| t.find("layout")) {
        let pos = cursor.saturating_add(rel);
        let after_kw = pos.saturating_add(6);
        let Some(tail) = clean.get(after_kw..) else {
            break;
        };
        let trimmed = tail.trim_start();
        let Some(after_open) = trimmed.strip_prefix('(') else {
            cursor = after_kw;
            continue;
        };
        let Some(close_rel) = after_open.find(')') else {
            cursor = after_kw;
            continue;
        };
        let qualifiers = after_open.get(..close_rel).unwrap_or("");
        let after_layout = after_open.get(close_rel.saturating_add(1)..).unwrap_or("");

        if qualifiers.split(',').any(|q| q.trim() == "push_constant") {
            if let Some(open_brace) = after_layout.find('{')
                && let Some(close_brace) = after_layout
                    .get(open_brace.saturating_add(1)..)
                    .and_then(|r| r.find('}'))
            {
                let block_head = after_layout.get(..open_brace).unwrap_or("");
                let block_name = block_head
                    .split_whitespace()
                    .last()
                    .filter(|n| is_identifier(n))
                    .map(str::to_owned);
                let fields_body = after_layout
                    .get(
                        open_brace.saturating_add(1)
                            ..open_brace.saturating_add(1).saturating_add(close_brace),
                    )
                    .unwrap_or("");
                push_constant_bytes = compute_c_fields_size(fields_body, &structs);
                push_constant_ty = block_name;
            }
        } else if let Some(binding) = extract_glsl_qualifier_u32(qualifiers, "binding") {
            let group = extract_glsl_qualifier_u32(qualifiers, "set").unwrap_or(0);
            let head = after_layout.split(['{', ';']).next().unwrap_or("");
            let tokens: Vec<&str> = head.split_whitespace().collect();
            let has_sampler_tok = tokens.iter().any(|t| {
                t.starts_with("sampler") || t.starts_with("usampler") || t.starts_with("isampler")
            });
            let has_tex_or_img_tok = tokens.iter().any(|t| {
                t.starts_with("texture")
                    || t.starts_with("utexture")
                    || t.starts_with("itexture")
                    || t.starts_with("image")
                    || t.starts_with("uimage")
                    || t.starts_with("iimage")
                    || t.starts_with("subpassInput")
            });
            let access = if has_sampler_tok
                && !has_tex_or_img_tok
                && !head.contains("sampler1D")
                && !head.contains("sampler2D")
                && !head.contains("sampler3D")
                && !head.contains("samplerCube")
                && !head.contains("samplerBuffer")
            {
                BindingAccess::Sampler
            } else if has_sampler_tok || has_tex_or_img_tok {
                BindingAccess::Texture
            } else if tokens.contains(&"uniform") {
                BindingAccess::Uniform
            } else if tokens.contains(&"readonly") {
                BindingAccess::StorageRead
            } else {
                BindingAccess::StorageReadWrite
            };
            let var_name = head
                .split_whitespace()
                .last()
                .filter(|n| is_identifier(n))
                .unwrap_or("binding")
                .to_owned();
            let slot = BindingSlot {
                group,
                binding,
                access,
            };
            if !bindings
                .iter()
                .any(|b| b.group == slot.group && b.binding == slot.binding)
            {
                bindings.push(slot);
                named_bindings.push((var_name, slot));
            }
        }

        cursor = after_kw;
    }

    bindings.sort_by_key(|b| (b.group, b.binding));
    named_bindings.sort_by_key(|(_, b)| (b.group, b.binding));

    let entry_point_stages = entry_points
        .iter()
        .map(|ep| (ep.clone(), ShaderStage::Compute))
        .collect();

    ReflectedShaderLayout {
        bindings,
        named_bindings,
        push_constant_bytes,
        push_constant_ty,
        structs: Vec::new(),
        entry_points,
        entry_point_stages,
        wesl_imports: Vec::new(),
        wesl_features: Vec::new(),
    }
}

fn find_matching_paren(text: &str, start: usize) -> Option<usize> {
    let mut depth = 1_usize;
    for (rel, ch) in text.get(start..)?.char_indices() {
        if ch == '(' {
            depth = depth.saturating_add(1);
        } else if ch == ')' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(start.saturating_add(rel));
            }
        }
    }
    None
}

/// Parses one MSL kernel parameter carrying `[[buffer(N)]]`, returning `(name, slot, constant_struct_ty)`.
fn parse_msl_buffer_param(param: &str) -> Option<(String, BindingSlot, Option<String>)> {
    let attr_pos = param.find("[[buffer(")?;
    let after_open = param.get(attr_pos.saturating_add(9)..)?;
    let close = after_open.find(")]]")?;
    let binding = parse_decimal_u32(after_open.get(..close)?.trim())?;
    let decl = param.get(..attr_pos)?.trim();

    let is_constant = decl
        .strip_prefix("constant")
        .is_some_and(|r| r.starts_with(char::is_whitespace));
    let is_device = decl
        .strip_prefix("device")
        .is_some_and(|r| r.starts_with(char::is_whitespace));
    if !is_constant && !is_device {
        return None;
    }

    let access = if is_constant {
        BindingAccess::Uniform
    } else if decl.contains(" const ") || decl.contains("const ") {
        BindingAccess::StorageRead
    } else {
        BindingAccess::StorageReadWrite
    };

    let name = decl
        .split(|c: char| c.is_whitespace() || c == '*' || c == '&')
        .rfind(|tok| !tok.is_empty() && is_identifier(tok))?
        .to_owned();

    let const_struct = if is_constant {
        let rest = decl.strip_prefix("constant")?.trim_start();
        let rest = rest
            .strip_prefix("const")
            .filter(|r| r.starts_with(char::is_whitespace))
            .map_or(rest, str::trim_start);
        split_leading_identifier(rest).map(|(ty, _)| ty.to_owned())
    } else {
        None
    };

    Some((
        name,
        BindingSlot {
            group: 0,
            binding,
            access,
        },
        const_struct,
    ))
}

fn extract_glsl_qualifier_u32(qualifiers: &str, key: &str) -> Option<u32> {
    for q in qualifiers.split(',') {
        let trimmed = q.trim();
        if let Some((lhs, rhs)) = trimmed.split_once('=')
            && lhs.trim() == key
        {
            return parse_decimal_u32(rhs.trim());
        }
    }
    None
}

fn has_glsl_void_main(clean: &str) -> bool {
    let bytes = clean.as_bytes();
    let mut cursor = 0_usize;
    while let Some(rel) = clean.get(cursor..).and_then(|t| t.find("void")) {
        let start = cursor.saturating_add(rel);
        let end = start.saturating_add(4);
        let before_ok = start == 0
            || bytes
                .get(start.saturating_sub(1))
                .is_some_and(|&b| !crate::names::is_identifier_char(char::from(b)));
        let after_ok = bytes
            .get(end)
            .is_some_and(|&b| char::from(b).is_whitespace());
        if before_ok
            && after_ok
            && let Some((name, after_name)) = clean
                .get(end..)
                .and_then(|t| split_leading_identifier(t.trim_start()))
            && name == "main"
            && after_name.trim_start().starts_with('(')
        {
            return true;
        }
        cursor = end;
    }
    false
}

/// Parses C/MSL/GLSL `struct Name { Type field; ... };` declarations into `(name -> (size, align))`.
fn parse_c_structs(clean: &str) -> BTreeMap<String, (usize, usize)> {
    let mut sizes: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut cursor = 0_usize;
    while let Some(rel) = clean.get(cursor..).and_then(|t| t.find("struct")) {
        let pos = cursor.saturating_add(rel);
        let after = pos.saturating_add(6);
        let before_ok = pos == 0
            || clean
                .as_bytes()
                .get(pos.saturating_sub(1))
                .is_none_or(|&b| !crate::names::is_identifier_char(char::from(b)));
        let Some(tail) = clean.get(after..) else {
            break;
        };
        if !before_ok || !tail.starts_with(char::is_whitespace) {
            cursor = after;
            continue;
        }
        let rest = tail.trim_start();
        let Some((name, after_name)) = split_leading_identifier(rest) else {
            cursor = after;
            continue;
        };
        if let Some(open) = after_name.find('{')
            && let Some(close) = after_name
                .get(open.saturating_add(1)..)
                .and_then(|r| r.find('}'))
        {
            let body = after_name
                .get(open.saturating_add(1)..open.saturating_add(1).saturating_add(close))
                .unwrap_or("");
            let (size, align) = compute_c_fields_layout(body, &sizes);
            if size > 0 {
                sizes.insert(name.to_owned(), (size, align));
            }
        }
        cursor = after;
    }
    sizes
}

fn compute_c_fields_size(body: &str, structs: &BTreeMap<String, (usize, usize)>) -> usize {
    compute_c_fields_layout(body, structs).0
}

fn compute_c_fields_layout(
    body: &str,
    structs: &BTreeMap<String, (usize, usize)>,
) -> (usize, usize) {
    let mut offset = 0_usize;
    let mut max_align = 1_usize;
    for stmt in body.split(';') {
        let trimmed = stmt.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((ty_tok, rest)) = split_leading_identifier(trimmed) else {
            continue;
        };
        let (elem_size, elem_align) = c_scalar_or_vec_layout(ty_tok, structs);
        if elem_size == 0 {
            continue;
        }
        let count = parse_c_array_len(rest).unwrap_or(1);
        let elem_stride = if count > 1 {
            align_up(elem_size, elem_align)
        } else {
            elem_size
        };
        offset = align_up(offset, elem_align);
        offset = offset.saturating_add(elem_stride.saturating_mul(count));
        max_align = max_align.max(elem_align);
    }
    (align_up(offset, max_align), max_align)
}

fn parse_c_array_len(rest: &str) -> Option<usize> {
    let open = rest.find('[')?;
    let close = rest.get(open.saturating_add(1)..)?.find(']')?;
    let digits = rest
        .get(open.saturating_add(1)..open.saturating_add(1).saturating_add(close))?
        .trim();
    match digits.parse::<usize>() {
        Ok(n) => Some(n),
        Err(err) => {
            tracing::trace!("wgsl-tmpl: non-literal C array bound {digits:?}: {err}");
            None
        }
    }
}

fn msl_type_size_or_zero(ty: &str, structs: &BTreeMap<String, (usize, usize)>) -> usize {
    if let Some(&(sz, _)) = structs.get(ty) {
        return sz;
    }
    let (sz, _) = c_scalar_or_vec_layout(ty, structs);
    sz
}

fn c_scalar_or_vec_layout(ty: &str, structs: &BTreeMap<String, (usize, usize)>) -> (usize, usize) {
    if let Some(&layout) = structs.get(ty) {
        return layout;
    }
    let wgsl_equiv = match ty {
        "uint" | "uint32_t" => "u32",
        "int" | "int32_t" => "i32",
        "float" => "f32",
        "half" | "float16_t" | "bfloat" | "bfloat16_t" => "f16",
        "half2" | "f16vec2" | "bfloat2" | "bf16vec2" => "vec2<f16>",
        "half3" | "f16vec3" | "bfloat3" | "bf16vec3" => "vec3<f16>",
        "half4" | "f16vec4" | "bfloat4" | "bf16vec4" => "vec4<f16>",
        "packed_half2" | "packed_bfloat2" => return (4, 2),
        "packed_half3" | "packed_bfloat3" => return (6, 2),
        "packed_half4" | "packed_bfloat4" => return (8, 2),
        "packed_float2" => return (8, 4),
        "packed_float3" => return (12, 4),
        "packed_float4" => return (16, 4),
        "float2" | "vec2" => "vec2<f32>",
        "float3" | "vec3" => "vec3<f32>",
        "float4" | "vec4" => "vec4<f32>",
        "uint2" | "uvec2" => "vec2<u32>",
        "uint3" | "uvec3" => "vec3<u32>",
        "uint4" | "uvec4" => "vec4<u32>",
        "int2" | "ivec2" => "vec2<i32>",
        "int3" | "ivec3" => "vec3<i32>",
        "int4" | "ivec4" => "vec4<i32>",
        "float2x2" | "mat2" | "mat2x2" => "mat2x2<f32>",
        "float3x3" | "mat3" | "mat3x3" => "mat3x3<f32>",
        "float4x4" | "mat4" | "mat4x4" => "mat4x4<f32>",
        "half2x2" | "f16mat2" | "f16mat2x2" => "mat2x2<f16>",
        "half3x3" | "f16mat3" | "f16mat3x3" => "mat3x3<f16>",
        "half4x4" | "f16mat4" | "f16mat4x4" => "mat4x4<f16>",
        other => other,
    };
    type_size_and_align(
        wgsl_equiv,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
}

const fn align_up(offset: usize, align: usize) -> usize {
    if align <= 1 {
        return offset;
    }
    let rem = offset % align;
    if rem == 0 {
        offset
    } else {
        offset.saturating_add(align.saturating_sub(rem))
    }
}
