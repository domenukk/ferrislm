//! Candidate token, diagnostic, URL, symbol, resource, and workspace path recognizers.

use super::{
    ARTIFACT_SCHEME, HASH_ARTIFACT_PREFIX, HASH_BLOCK_LONG_PREFIX, HASH_BLOCK_PREFIX,
    HASH_CALL_PREFIX, HASH_EXEC_PREFIX, HASH_PYTHON_PREFIX, HTTP_SCHEME, HTTPS_SCHEME,
    KNOWN_ROOT_PREFIXES, LOCALHOST_HOSTS, LinkifierConfig, PYTHON_FILE_PREFIX, PYTHON_LINE_MIDFIX,
    PYTHON_SCHEME, RECOGNIZED_EXTENSIONS, RUSTC_ARROW_PREFIX, SYMBOL_SCHEME, TERMINAL_SCHEME,
    TOOL_SCHEME, find_token_end, trim_candidate_punctuation,
};
use crate::ast::{ResourceLinkKind, SourceRange};

const BLOCK_ID_PREFIX: &str = "b_";
const DEFAULT_CALL_TOOL_NAME: &str = "call";
const CALL_ID_PREFIX: &str = "call_";
const TERMINAL_LINES_QUERY: &str = "?lines=";
const TERMINAL_BLOCK_SEGMENT: &str = "/block/";
const TOOL_CALL_ID_QUERY_PREFIX: &str = "call_id=";
const SCHEME_MIDFIX: &str = "://";
const RUST_PATH_SEP: &str = "::";
const HASH_LINE_ANCHOR: &str = "#L";
const DOUBLE_SLASH: &str = "//";
const STD_RUST_ROOT_SEGMENTS: &[&str] = &["crate", "super", "self", "std", "core", "alloc"];

pub(super) fn classify_code_span(
    code: &str,
    cfg: &LinkifierConfig,
) -> Option<(ResourceLinkKind, String)> {
    let trimmed = code.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return None;
    }
    if cfg.entities.symbols
        && let Some(sym) = parse_symbol_candidate(trimmed, cfg)
    {
        return Some((sym, trimmed.to_owned()));
    }
    if cfg.linkify_files
        && let Some(file) = parse_file_candidate(trimmed, cfg)
    {
        return Some((file, trimmed.to_owned()));
    }
    if cfg.entities.resources
        && let Some(res) = parse_resource_candidate(trimmed)
    {
        return Some((res, trimmed.to_owned()));
    }
    None
}

pub(super) fn classify_token(
    candidate: &str,
    cfg: &LinkifierConfig,
) -> Option<(ResourceLinkKind, String)> {
    if cfg.linkify_urls
        && (candidate.starts_with(HTTPS_SCHEME) || candidate.starts_with(HTTP_SCHEME))
    {
        return parse_web_url(candidate).map(|kind| (kind, candidate.to_owned()));
    }
    if cfg.entities.resources
        && let Some(kind) = parse_resource_candidate(candidate)
    {
        return Some((kind, candidate.to_owned()));
    }
    if cfg.entities.symbols
        && candidate.contains(RUST_PATH_SEP)
        && let Some(kind) = parse_symbol_candidate(candidate, cfg)
    {
        return Some((kind, candidate.to_owned()));
    }
    if cfg.linkify_files
        && let Some(kind) = parse_file_candidate(candidate, cfg)
    {
        return Some((kind, candidate.to_owned()));
    }
    None
}

pub(super) fn try_match_python_traceback(
    rest: &str,
    cfg: &LinkifierConfig,
) -> Option<(usize, ResourceLinkKind, String)> {
    let after_prefix = rest.strip_prefix(PYTHON_FILE_PREFIX)?;
    let line_end = after_prefix
        .find(['\n', '\r'])
        .unwrap_or(after_prefix.len());
    let same_line = after_prefix.get(..line_end)?;
    let quote_pos = same_line.find('"')?;
    let raw_path = same_line.get(..quote_pos)?;
    if raw_path.is_empty() || !is_valid_path_chars(raw_path) {
        return None;
    }
    if !is_workspace_verified_or_allowed(raw_path, cfg, true) {
        return None;
    }
    let after_path = same_line.get(quote_pos..)?;
    let after_midfix = after_path.strip_prefix(PYTHON_LINE_MIDFIX)?;
    let digit_len = after_midfix.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 {
        return None;
    }
    let line_num = parse_u32(after_midfix.get(..digit_len)?)?;
    let total_len = PYTHON_FILE_PREFIX.len() + quote_pos + PYTHON_LINE_MIDFIX.len() + digit_len;
    let resolved_path = cfg.resolve_path(raw_path);
    let label = format!("{raw_path}:{line_num}");
    Some((
        total_len,
        ResourceLinkKind::File {
            raw_path: raw_path.to_owned(),
            resolved_path,
            line: Some(line_num),
            column: None,
            end_line: None,
        },
        label,
    ))
}

pub(super) fn try_match_rustc_span(
    rest: &str,
    cfg: &LinkifierConfig,
) -> Option<(usize, ResourceLinkKind, String)> {
    let after_arrow = rest.strip_prefix(RUSTC_ARROW_PREFIX)?;
    let leading_spaces = after_arrow.bytes().take_while(|&b| b == b' ').count();
    let target_rest = after_arrow.get(leading_spaces..)?;
    let token_len = find_token_end(target_rest, false);
    if token_len == 0 {
        return None;
    }
    let trimmed = trim_candidate_punctuation(target_rest.get(..token_len)?);
    let ParsedPathAnchor {
        base_path,
        line,
        column,
        end_line,
    } = split_path_anchor(trimmed)?;
    let line_num = line?;
    if base_path.is_empty()
        || !base_path.chars().any(|c| c.is_ascii_alphabetic())
        || !is_valid_path_chars(base_path)
    {
        return None;
    }
    let total_len = RUSTC_ARROW_PREFIX.len() + leading_spaces + trimmed.len();
    let resolved_path = cfg.resolve_path(base_path);
    let label = match column {
        Some(col) => format!("{base_path}:{line_num}:{col}"),
        None => format!("{base_path}:{line_num}"),
    };
    Some((
        total_len,
        ResourceLinkKind::File {
            raw_path: base_path.to_owned(),
            resolved_path,
            line: Some(line_num),
            column,
            end_line,
        },
        label,
    ))
}

fn parse_web_url(candidate: &str) -> Option<ResourceLinkKind> {
    let without_scheme = candidate
        .strip_prefix(HTTPS_SCHEME)
        .or_else(|| candidate.strip_prefix(HTTP_SCHEME))?;
    if without_scheme.is_empty() {
        return None;
    }
    let split_idx = without_scheme
        .find(['/', '?', '#'])
        .unwrap_or(without_scheme.len());
    let authority = without_scheme.get(..split_idx)?;
    let path_and_query = without_scheme.get(split_idx..)?;
    if authority.is_empty() {
        return None;
    }
    let domain = extract_host_from_authority(authority)?;
    let domain_lower = domain.to_ascii_lowercase();
    let is_localhost = LOCALHOST_HOSTS.iter().any(|&h| h == domain_lower);
    if is_localhost {
        let non_empty_path = !path_and_query.is_empty() && path_and_query != "/";
        if !non_empty_path {
            return None;
        }
    } else if !domain.contains('.') || !domain.chars().any(|c| c.is_ascii_alphanumeric()) {
        return None;
    }
    Some(ResourceLinkKind::Web {
        url: candidate.to_owned(),
        domain: domain.to_owned(),
    })
}

fn extract_host_from_authority(authority: &str) -> Option<&str> {
    let host_port = authority.rsplit_once('@').map_or(authority, |(_user, h)| h);
    if host_port.starts_with('[') {
        let close = host_port.find(']')?;
        return host_port.get(..=close);
    }
    let host = host_port.split(':').next()?;
    if host.is_empty() {
        return None;
    }
    Some(host)
}

fn parse_resource_candidate(candidate: &str) -> Option<ResourceLinkKind> {
    if let Some(rest) = candidate.strip_prefix(HASH_BLOCK_PREFIX) {
        if is_valid_short_id(rest) && rest.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
            return Some(ResourceLinkKind::TerminalBlock {
                session_id: None,
                block_id: format!("{BLOCK_ID_PREFIX}{rest}"),
                line_range: None,
            });
        }
        return None;
    }
    if let Some(rest) = candidate.strip_prefix(HASH_BLOCK_LONG_PREFIX) {
        if is_valid_short_id(rest) {
            return Some(ResourceLinkKind::TerminalBlock {
                session_id: None,
                block_id: format!("{BLOCK_ID_PREFIX}{rest}"),
                line_range: None,
            });
        }
        return None;
    }
    if let Some(rest) = candidate.strip_prefix(HASH_CALL_PREFIX) {
        if is_valid_short_id(rest) {
            return Some(ResourceLinkKind::ToolCall {
                tool_name: DEFAULT_CALL_TOOL_NAME.to_owned(),
                call_id: Some(format!("{CALL_ID_PREFIX}{rest}")),
            });
        }
        return None;
    }
    if let Some(rest) = candidate
        .strip_prefix(HASH_PYTHON_PREFIX)
        .or_else(|| candidate.strip_prefix(HASH_EXEC_PREFIX))
    {
        if is_valid_short_id(rest) {
            return Some(ResourceLinkKind::PythonExecution {
                exec_id: rest.to_owned(),
            });
        }
        return None;
    }
    if let Some(rest) = candidate.strip_prefix(HASH_ARTIFACT_PREFIX) {
        if is_valid_short_id(rest) {
            return Some(ResourceLinkKind::Artifact {
                artifact_id: rest.to_owned(),
                title: None,
            });
        }
        return None;
    }
    parse_scheme_resource_candidate(candidate)
}

fn parse_scheme_resource_candidate(candidate: &str) -> Option<ResourceLinkKind> {
    if let Some(rest) = candidate.strip_prefix(TERMINAL_SCHEME) {
        return parse_terminal_scheme(rest);
    }
    if let Some(rest) = candidate.strip_prefix(TOOL_SCHEME) {
        return parse_tool_scheme(rest);
    }
    if let Some(rest) = candidate.strip_prefix(PYTHON_SCHEME) {
        return (!rest.is_empty()).then(|| ResourceLinkKind::PythonExecution {
            exec_id: rest.to_owned(),
        });
    }
    if let Some(rest) = candidate.strip_prefix(ARTIFACT_SCHEME) {
        return (!rest.is_empty()).then(|| ResourceLinkKind::Artifact {
            artifact_id: rest.to_owned(),
            title: None,
        });
    }
    if let Some(rest) = candidate.strip_prefix(SYMBOL_SCHEME) {
        return (!rest.is_empty()).then(|| ResourceLinkKind::Symbol {
            symbol: rest.to_owned(),
            resolved_path: None,
            line: None,
        });
    }
    None
}

fn parse_terminal_scheme(rest: &str) -> Option<ResourceLinkKind> {
    let (path_part, range) = if let Some((before, after)) = rest.split_once(TERMINAL_LINES_QUERY) {
        (before, parse_line_range_token(after))
    } else if let Some((before, after)) = rest.split_once('#') {
        (before, parse_line_range_token(after))
    } else {
        (rest, None)
    };
    if let Some((session, block_part)) = path_part.split_once(TERMINAL_BLOCK_SEGMENT) {
        if !block_part.is_empty() {
            return Some(ResourceLinkKind::TerminalBlock {
                session_id: (!session.is_empty()).then(|| session.to_owned()),
                block_id: block_part.to_owned(),
                line_range: range,
            });
        }
    } else if !path_part.is_empty() {
        return Some(ResourceLinkKind::TerminalBlock {
            session_id: None,
            block_id: path_part.to_owned(),
            line_range: range,
        });
    }
    None
}

fn parse_tool_scheme(rest: &str) -> Option<ResourceLinkKind> {
    if rest.is_empty() {
        return None;
    }
    if let Some((tool_name, query)) = rest.split_once('?') {
        let call_id = query
            .strip_prefix(TOOL_CALL_ID_QUERY_PREFIX)
            .filter(|id| !id.is_empty())
            .map(str::to_owned);
        return Some(ResourceLinkKind::ToolCall {
            tool_name: tool_name.to_owned(),
            call_id,
        });
    }
    Some(ResourceLinkKind::ToolCall {
        tool_name: rest.to_owned(),
        call_id: None,
    })
}

#[inline]
fn parse_u32(s: &str) -> Option<u32> {
    match s.parse::<u32>() {
        Ok(v) if v >= 1 => Some(v),
        _ => None,
    }
}

fn parse_line_range_token(token: &str) -> Option<SourceRange> {
    let stripped = token.strip_prefix('L').unwrap_or(token);
    if let Some((start_s, end_s)) = stripped.split_once('-') {
        let end_clean = end_s.strip_prefix('L').unwrap_or(end_s);
        let start = parse_u32(start_s)?;
        let end = parse_u32(end_clean)?;
        if start >= 1 && end >= start {
            return Some(SourceRange::new(start, end));
        }
    } else if let Some(single) = parse_u32(stripped)
        && single >= 1
    {
        return Some(SourceRange::single_line(single));
    }
    None
}

fn parse_symbol_candidate(candidate: &str, cfg: &LinkifierConfig) -> Option<ResourceLinkKind> {
    if candidate.contains(SCHEME_MIDFIX) || candidate.contains('/') || candidate.starts_with(':') {
        return None;
    }
    let mut seg_count = 0usize;
    let mut has_upper_type = false;
    let mut first_seg: Option<&str> = None;
    for segment in candidate.split(RUST_PATH_SEP) {
        if !is_valid_rust_identifier(segment) {
            return None;
        }
        if first_seg.is_none() {
            first_seg = Some(segment);
        }
        if segment
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_uppercase())
        {
            has_upper_type = true;
        }
        seg_count += 1;
    }
    if seg_count < 2 {
        return None;
    }
    let has_module_prefix = first_seg.is_some_and(|first| {
        STD_RUST_ROOT_SEGMENTS.contains(&first)
            || cfg
                .module_prefixes
                .iter()
                .any(|prefix| first.starts_with(prefix.as_str()))
    });
    if !has_upper_type && !has_module_prefix {
        return None;
    }
    Some(ResourceLinkKind::Symbol {
        symbol: candidate.to_owned(),
        resolved_path: None,
        line: None,
    })
}

fn is_valid_rust_identifier(seg: &str) -> bool {
    let mut chars = seg.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn parse_file_candidate(candidate: &str, cfg: &LinkifierConfig) -> Option<ResourceLinkKind> {
    if candidate.contains(SCHEME_MIDFIX) || candidate.contains(RUST_PATH_SEP) {
        return None;
    }
    if is_version_or_numeric_token(candidate) {
        return None;
    }
    let ParsedPathAnchor {
        base_path,
        line,
        column,
        end_line,
    } = split_path_anchor(candidate)?;
    if base_path.is_empty() || is_version_or_numeric_token(base_path) {
        return None;
    }
    if !is_valid_path_chars(base_path) || !has_recognized_extension(base_path) {
        return None;
    }
    let has_slash = base_path.contains('/');
    let has_anchor = line.is_some();

    if let Some(ws) = &cfg.workspace_files {
        if let Some(resolved) = ws.resolve(base_path) {
            return Some(ResourceLinkKind::File {
                raw_path: base_path.to_owned(),
                resolved_path: Some(resolved),
                line,
                column,
                end_line,
            });
        }
        if !has_slash || ws.strict_paths {
            return None;
        }
        if !KNOWN_ROOT_PREFIXES
            .iter()
            .any(|&prefix| base_path.starts_with(prefix))
        {
            return None;
        }
    } else if !has_slash && !has_anchor {
        return None;
    }

    let resolved_path = cfg.resolve_path(base_path);
    Some(ResourceLinkKind::File {
        raw_path: base_path.to_owned(),
        resolved_path,
        line,
        column,
        end_line,
    })
}

fn is_workspace_verified_or_allowed(
    raw_path: &str,
    cfg: &LinkifierConfig,
    allow_without_ws: bool,
) -> bool {
    if let Some(ws) = &cfg.workspace_files {
        if ws.resolve(raw_path).is_some() {
            return true;
        }
        if !raw_path.contains('/') || ws.strict_paths {
            return false;
        }
        return KNOWN_ROOT_PREFIXES
            .iter()
            .any(|&prefix| raw_path.starts_with(prefix));
    }
    allow_without_ws
}

/// Rejects version numbers (`v1.2.3`, `1.2.3-beta.1`) and numeric ratios (`16:9`).
fn is_version_or_numeric_token(token: &str) -> bool {
    let stripped = token
        .strip_prefix('v')
        .or_else(|| token.strip_prefix('V'))
        .unwrap_or(token);
    stripped.bytes().next().is_some_and(|b| b.is_ascii_digit()) && !stripped.contains('/')
}

struct ParsedPathAnchor<'a> {
    base_path: &'a str,
    line: Option<u32>,
    column: Option<u32>,
    end_line: Option<u32>,
}

fn split_path_anchor(candidate: &str) -> Option<ParsedPathAnchor<'_>> {
    if let Some((base, hash)) = candidate.split_once(HASH_LINE_ANCHOR) {
        if let Some((start_s, end_s)) = hash.split_once('-') {
            let end_clean = end_s.strip_prefix('L').unwrap_or(end_s);
            let start = parse_u32(start_s)?;
            let end = parse_u32(end_clean)?;
            if start >= 1 && end >= start {
                return Some(ParsedPathAnchor {
                    base_path: base,
                    line: Some(start),
                    column: None,
                    end_line: Some(end),
                });
            }
            return None;
        }
        let start = parse_u32(hash)?;
        if start >= 1 {
            return Some(ParsedPathAnchor {
                base_path: base,
                line: Some(start),
                column: None,
                end_line: None,
            });
        }
        return None;
    }

    if let Some((before_last, last)) = candidate.rsplit_once(':') {
        if let Some(last_num) = parse_u32(last) {
            if let Some((base, mid)) = before_last.rsplit_once(':')
                && let Some(line_num) = parse_u32(mid)
            {
                return Some(ParsedPathAnchor {
                    base_path: base,
                    line: Some(line_num),
                    column: Some(last_num),
                    end_line: None,
                });
            }
            return Some(ParsedPathAnchor {
                base_path: before_last,
                line: Some(last_num),
                column: None,
                end_line: None,
            });
        }
        return None;
    }

    Some(ParsedPathAnchor {
        base_path: candidate,
        line: None,
        column: None,
        end_line: None,
    })
}

fn is_valid_path_chars(path: &str) -> bool {
    if path.is_empty() || path.ends_with('/') || path.ends_with('.') || path.contains(DOUBLE_SLASH)
    {
        return false;
    }
    path.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '/'))
}

fn has_recognized_extension(path: &str) -> bool {
    let filename = path.rsplit('/').next().unwrap_or(path);
    let Some((_, ext)) = filename.rsplit_once('.') else {
        return false;
    };
    let ext_lower = ext.to_ascii_lowercase();
    RECOGNIZED_EXTENSIONS.iter().any(|&e| e == ext_lower)
}

fn is_valid_short_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}
