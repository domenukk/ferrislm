// verification-level: V0
//! Automated documentation and specification verifier (`md-tmpl` `tests/doc_examples.rs` parity).
//!
//! 1. Extracts every fenced block from `SPEC.md` and `README.md`:
//!    - Full `/*! --- ... --- */` shader templates (including raw `r#"/*! --- ... "#` and
//!      `concat!("/*! ---\n", ...)` literals in `README.md` Rust examples) are parsed, checked with
//!      `validate_source`, expanded through both `CompiledTemplate` and the reference walker for
//!      exact byte parity, and validated with `naga` when targeting plain WGSL.
//!    - Standalone frontmatter section snippets (`types:`, `consts:`, `params:`, `overrides:`) in
//!      `SPEC.md` are wrapped in a minimal frontmatter frame and checked with `Header::parse`.
//! 2. Verifies bidirectional exact set equality between every `ErrorKind` variant in
//!    `src/error/mod.rs` and the `SPEC.md` §8 Error Catalogue table so spec and implementation
//!    can never drift.

use std::collections::BTreeSet;

use wgsl_tmpl::{
    CompiledTemplate, Header, KnownFragments, SourceLanguage, TargetDialect, Template,
    validate_source,
};

struct FencedBlock {
    doc_name: &'static str,
    start_line: usize,
    lang: String,
    code: String,
}

fn extract_fenced_blocks(doc_name: &'static str, markdown: &str) -> Vec<FencedBlock> {
    let mut out = Vec::new();
    let mut in_fence = false;
    let mut lang = String::new();
    let mut start_line = 0_usize;
    let mut buf = String::new();
    for (idx, line) in markdown.lines().enumerate() {
        let trimmed = line.trim_start();
        if let Some(after) = trimmed.strip_prefix("```") {
            if in_fence {
                in_fence = false;
                out.push(FencedBlock {
                    doc_name,
                    start_line,
                    lang: lang.clone(),
                    code: buf.clone(),
                });
            } else {
                in_fence = true;
                after.trim().clone_into(&mut lang);
                start_line = idx + 1;
                buf.clear();
            }
        } else if in_fence {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    out
}

/// Extracts a shader template embedded inside a Rust `r#"/*! --- ... "#` or `concat!("/*! ---\n", ...)` block.
fn extract_rust_embedded_templates(code: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut rest = code;
    while let Some(pos) = rest.find("r#\"/*! ---") {
        let Some(after) = rest.get(pos + 3..) else {
            break;
        };
        if let Some(end) = after.find("\"#")
            && let Some(body) = after.get(..end)
            && let Some(tail) = after.get(end + 2..)
        {
            found.push(body.to_owned());
            rest = tail;
        } else {
            break;
        }
    }
    let mut concat_rest = code;
    while let Some(pos) = concat_rest.find("\"/*! ---\\n\"") {
        let Some(slice) = concat_rest.get(pos..) else {
            break;
        };
        let end = slice.find(");").unwrap_or(slice.len());
        let region = slice.get(..end).unwrap_or(slice);
        let mut assembled = String::new();
        for line in region.lines() {
            let t = line.trim().trim_end_matches(',');
            if let Some(inner) = t.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                assembled.push_str(&inner.replace("\\n", "\n").replace("\\\"", "\""));
            }
        }
        if assembled.contains("--- */") {
            found.push(assembled);
        }
        concat_rest = slice.get(end..).unwrap_or("");
    }
    found
}

fn has_cross_file_ref(code: &str) -> bool {
    if code.contains("...")
        || code.contains("//!include ")
        || code.contains("\nrequires:\n")
        || code.contains("struct Tile")
        || code.contains("struct Block")
    {
        return true;
    }
    let front = code.split("--- */").next().unwrap_or(code);
    for line in front.lines() {
        let clean = line.split('#').next().unwrap_or(line);
        if let Some((_lhs, rhs)) = clean.split_once('=') {
            for tok in rhs.split(|c: char| c.is_whitespace() || matches!(c, ':' | ',' | '(' | ')'))
            {
                if let Some((a, b)) = tok.split_once('.')
                    && !a.is_empty()
                    && !b.is_empty()
                    && a.chars().any(|c| c.is_ascii_alphabetic())
                    && b.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                {
                    return true;
                }
            }
        }
    }
    false
}

fn infer_language(fence_lang: &str, code: &str) -> SourceLanguage {
    let fl = fence_lang.to_ascii_lowercase();
    if fl.contains("metal") || fl.contains("msl") || code.contains("[[kernel]]") {
        SourceLanguage::Msl
    } else if fl.contains("glsl") || code.contains("#version ") {
        SourceLanguage::Glsl
    } else if fl.contains("wesl")
        || code.lines().any(|l| {
            let t = l.trim_start();
            t.starts_with("import ") || t.starts_with("@if(") || t.starts_with("public ")
        })
    {
        SourceLanguage::Wesl
    } else {
        SourceLanguage::Wgsl
    }
}

fn verify_full_template(
    doc_name: &str,
    start_line: usize,
    fence_lang: &str,
    code: &str,
) -> Result<usize, String> {
    let known = KnownFragments::new();
    let header = Header::parse(doc_name, code)
        .map_err(|e| format!("{doc_name}:{start_line} Header::parse failed: {e}\n{code}"))?;
    let stem = header
        .name()
        .ok_or_else(|| format!("{doc_name}:{start_line} missing `name:`"))?;
    let lang = infer_language(fence_lang, code);
    let unit = format!("{stem}{}", lang.template_extension());
    validate_source(&unit, code, &known).map_err(|e| {
        format!("{doc_name}:{start_line} (`{unit}`) validate_source failed: {e}\n{code}")
    })?;

    let dialect = lang.default_dialect();
    let base = Template::new(code.to_owned()).with_default_dialect(dialect);
    let compiled = CompiledTemplate::compile(&base)
        .map_err(|e| format!("{doc_name}:{start_line} compile failed: {e}"))?;

    let points: Vec<wgsl_tmpl::header::TestPoint> = if !header.test_matrix.is_empty() {
        header.test_matrix.clone()
    } else if header.types.values().all(|t| t.default_binding().is_some())
        && header.params.values().all(|p| p.default.is_some())
    {
        vec![wgsl_tmpl::header::TestPoint::default()]
    } else {
        return Ok(0);
    };

    let mut naga_ok = 0_usize;
    for (idx, pt) in points.iter().enumerate() {
        let ir = compiled
            .bind()
            .bind_test_point(pt)
            .expand_for(dialect)
            .map_err(|e| format!("{doc_name}:{start_line} pt #{idx} compiled failed: {e}"))?;
        let reference = base
            .clone()
            .bind_test_point(pt)
            .expand_uncompiled_for(dialect)
            .map_err(|e| format!("{doc_name}:{start_line} pt #{idx} ref failed: {e}"))?;
        assert_eq!(
            ir, reference,
            "{doc_name}:{start_line} pt #{idx} parity mismatch"
        );

        if dialect == TargetDialect::Vulkan && !ir.contains("subgroup_matrix") {
            let wgpu = compiled
                .bind()
                .bind_test_point(pt)
                .expand_for(TargetDialect::WebGpu)
                .map_err(|e| format!("{doc_name}:{start_line} WebGpu failed: {e}"))?;
            let module = naga::front::wgsl::parse_str(wgpu.as_str()).map_err(|e| {
                format!(
                    "{doc_name}:{start_line} (`{unit}`) naga parse failed: {e}\n{}",
                    wgpu.as_str()
                )
            })?;
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            );
            let _info = validator.validate(&module).map_err(|e| {
                format!(
                    "{doc_name}:{start_line} (`{unit}`) naga validation failed: {e}\n{}",
                    wgpu.as_str()
                )
            })?;
            naga_ok += 1;
        }
    }
    Ok(naga_ok)
}

#[test]
fn spec_and_readme_examples_validate_expand_and_pass_naga() -> Result<(), String> {
    let spec = include_str!("../SPEC.md");
    let readme = include_str!("../README.md");
    let mut blocks = extract_fenced_blocks("SPEC.md", spec);
    blocks.extend(extract_fenced_blocks("README.md", readme));

    let mut full_templates = 0_usize;
    let mut section_snippets = 0_usize;
    let mut naga_points = 0_usize;

    for b in &blocks {
        let trimmed = b.code.trim_start();
        if trimmed.starts_with("/*! ---") {
            if !has_cross_file_ref(&b.code) {
                naga_points += verify_full_template(b.doc_name, b.start_line, &b.lang, &b.code)?;
                full_templates += 1;
            }
            continue;
        }
        if b.lang.starts_with("rust") {
            for embedded in extract_rust_embedded_templates(&b.code) {
                if !has_cross_file_ref(&embedded) {
                    naga_points +=
                        verify_full_template(b.doc_name, b.start_line, "wgsl", &embedded)?;
                    full_templates += 1;
                }
            }
            continue;
        }
        // Validate standalone directive snippets (`//!if`, `//!match`, `//!assert`) in `SPEC.md`.
        if trimmed.starts_with("//!if ")
            || trimmed.starts_with("//!match ")
            || trimmed.starts_with("//!assert ")
        {
            if !b.code.contains("...") && !b.code.contains("//!include ") {
                // Verify every `//!` line parses as a valid directive (no syntax drift in SPEC.md!).
                let wrapped = format!(
                    "/*! ---\n\
                     name: d_{line}\n\
                     description: d\n\
                     types:\n\
                       - Scalar = enum(f32, f16, u32, i32) := f32\n\
                       - Acc = enum(f32, f16) := f32\n\
                       - Mode = enum(Normal, Multiply, Screen, Fast, Exact) := Normal\n\
                     params:\n\
                       - WORKGROUP_SIZE = u32 enum(64, 128, 256) := 64\n\
                       - SUBGROUP = bool := false\n\
                       - WITH_MASK = bool := false\n\
                       - FAST = bool := false\n\
                       - BLEND = Mode := Normal\n\
                       - ROWS = u32 := 16\n\
                       - COLS = u32 := 16\n\
                     --- */\n\
                     {body}",
                    line = b.start_line,
                    body = b.code,
                );
                // If all identifiers happen to belong to our probe prelude, assert no UnknownDirective
                // or ConditionSyntax is ever produced!
                if let Err(err) = Template::new(wrapped).expand() {
                    assert!(
                        !matches!(
                            err.kind(),
                            wgsl_tmpl::ErrorKind::UnknownDirective { .. }
                                | wgsl_tmpl::ErrorKind::ConditionSyntax { .. }
                        ),
                        "{}:{} directive snippet has invalid directive syntax: {err}\n{}",
                        b.doc_name,
                        b.start_line,
                        b.code
                    );
                }
                section_snippets += 1;
            }
            continue;
        }
        // Validate standalone YAML frontmatter snippets (`types:`, `consts:`, `params:`, `overrides:`).
        let first_line = trimmed.lines().next().unwrap_or("").trim();
        let is_section_snippet = matches!(
            first_line,
            "types:" | "consts:" | "params:" | "overrides:" | "test-defaults:"
        ) && !has_cross_file_ref(&b.code);
        if is_section_snippet {
            let wrapped = format!(
                "/*! ---\nname: spec_snippet_{line}\ndescription: spec check\n{body}--- */\n",
                line = b.start_line,
                body = b.code,
            );
            let _hdr = Header::parse(b.doc_name, &wrapped).map_err(|e| {
                format!(
                    "{}:{} frontmatter snippet failed Header::parse: {e}\n{wrapped}",
                    b.doc_name, b.start_line
                )
            })?;
            section_snippets += 1;
        }
    }

    assert!(
        full_templates >= 2,
        "expected >= 2 full standalone templates in SPEC.md + README.md, got {full_templates}"
    );
    assert!(
        section_snippets >= 3,
        "expected >= 3 validated frontmatter section snippets in SPEC.md, got {section_snippets}"
    );
    assert!(
        naga_points >= 1,
        "expected >= 1 WGSL doc example point validated by naga, got {naga_points}"
    );
    Ok(())
}

#[test]
fn spec_error_catalogue_matches_error_kind_enum_exhaustively() {
    let error_rs = include_str!("../src/error/mod.rs");
    let spec_md = include_str!("../SPEC.md");

    // Extract every variant declared inside `pub enum ErrorKind { ... }`.
    let after_enum = error_rs.split("pub enum ErrorKind {").nth(1).unwrap_or("");
    let mut depth = 1_i32;
    let mut in_attr = false;
    let mut enum_variants = BTreeSet::new();
    for line in after_enum.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let code = line;
        if trimmed.starts_with("#[") {
            in_attr = true;
        }
        if !in_attr
            && depth == 1
            && !trimmed.is_empty()
            && !trimmed.starts_with('}')
            && let Some(ident) = trimmed
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .next()
            && ident.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        {
            enum_variants.insert(ident.to_owned());
        }
        if !in_attr {
            let mut in_str = false;
            let mut escape = false;
            for ch in code.chars() {
                if escape {
                    escape = false;
                    continue;
                }
                if ch == '\\' && in_str {
                    escape = true;
                    continue;
                }
                if ch == '"' {
                    in_str = !in_str;
                    continue;
                }
                if !in_str {
                    match ch {
                        '{' => depth += 1,
                        '}' => depth -= 1,
                        _ => {}
                    }
                }
            }
        }
        if in_attr && trimmed.ends_with(']') {
            in_attr = false;
        }
        if depth <= 0 {
            break;
        }
    }

    // Extract every `| \`VariantName\` |` row inside `SPEC.md` §8 Error catalogue.
    let sec8 = spec_md.split("## 8. Error catalogue").nth(1).unwrap_or("");
    let sec8_body = sec8.split("\n## 9.").next().unwrap_or(sec8);
    let mut spec_variants = BTreeSet::new();
    for line in sec8_body.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix('|') {
            let first_col = rest.split('|').next().unwrap_or("").trim();
            if let Some(name) = first_col
                .strip_prefix('`')
                .and_then(|s| s.strip_suffix('`'))
                && name != "ErrorKind"
                && name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                && name.chars().all(|c| c.is_ascii_alphanumeric())
            {
                spec_variants.insert(name.to_owned());
            }
        }
    }

    let missing_in_spec: Vec<_> = enum_variants.difference(&spec_variants).collect();
    let stale_in_spec: Vec<_> = spec_variants.difference(&enum_variants).collect();
    assert!(
        missing_in_spec.is_empty() && stale_in_spec.is_empty(),
        "ErrorKind <-> SPEC.md §8 drift! Missing in SPEC.md: {missing_in_spec:?}; stale in SPEC.md: {stale_in_spec:?}"
    );
    assert!(
        enum_variants.len() >= 81,
        "got {} ErrorKind variants",
        enum_variants.len()
    );
}
