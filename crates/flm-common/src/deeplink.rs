#![forbid(unsafe_code)]
//! Strongly-typed `flm://` custom URL scheme & deep-link parser (`L84.I.3`).
//!
//! Supports `flm://chat?prompt=...`, `flm://open?file=/abs/path&line=42`, and `flm://preset?id=...`
//! while strictly rejecting path traversal (`..`), null bytes (`\0` / `%00`), relative file paths,
//! and shell injection payloads.

use std::{fmt, path::PathBuf, str::FromStr};

/// Canonical URI scheme for ferrisLM deep links.
pub const FLM_DEEPLINK_SCHEME: &str = "flm";

/// Canonical URI scheme prefix (`"flm://"`).
pub const FLM_DEEPLINK_PREFIX: &str = "flm://";

/// Deep-link host for opening or populating a chat session (`flm://chat?prompt=...`).
pub const DEEPLINK_HOST_CHAT: &str = "chat";

/// Deep-link host for opening a source file at an optional line (`flm://open?file=/abs/path&line=42`).
pub const DEEPLINK_HOST_OPEN: &str = "open";

/// Deep-link host for activating a model or assistant preset (`flm://preset?id=...`).
pub const DEEPLINK_HOST_PRESET: &str = "preset";

/// Query key for the prompt in `flm://chat`.
pub const QUERY_KEY_PROMPT: &str = "prompt";

/// Query key for the file path in `flm://open`.
pub const QUERY_KEY_FILE: &str = "file";

/// Query key for the 1-based line number in `flm://open`.
pub const QUERY_KEY_LINE: &str = "line";

/// Query key for the preset identifier in `flm://preset`.
pub const QUERY_KEY_ID: &str = "id";

/// Maximum allowed byte length of a raw `flm://` URI.
pub const MAX_DEEPLINK_URI_BYTES: usize = 4096;

/// Maximum allowed character length of a decoded chat prompt.
pub const MAX_DEEPLINK_PROMPT_CHARS: usize = 2048;

/// Maximum allowed character length of a preset identifier.
pub const MAX_DEEPLINK_PRESET_ID_CHARS: usize = 128;

/// Maximum allowed byte length of a single path component in `flm://open`.
pub const MAX_PATH_COMPONENT_BYTES: usize = 255;

const WINDOWS_DRIVE_ROOT_PREFIX_LEN: usize = 3;
const PATH_SEPARATOR_STR: &str = "/";

/// Strongly-typed representation of a validated `flm://` deep link (`L84.I.3`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FlmDeepLink {
    /// Navigate to the chat surface with the given initial prompt (`flm://chat?prompt=...`).
    Chat {
        /// Validated, percent-decoded prompt string.
        prompt: String,
    },
    /// Navigate to `StudioTab.source` focused on `file` and optional 1-based `line` (`flm://open?file=/abs/path&line=42`).
    Open {
        /// Validated canonical absolute path without traversal components.
        file: PathBuf,
        /// Optional 1-based line number (`>= 1`).
        line: Option<u32>,
    },
    /// Activate the requested model or assistant preset (`flm://preset?id=...`).
    Preset {
        /// Validated preset identifier (`[a-zA-Z0-9._-]+`).
        id: String,
    },
}

/// Errors produced when parsing or validating an `flm://` deep link (`L84.I.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeepLinkError {
    /// The input URI string was empty or whitespace-only.
    EmptyUri,
    /// The input URI exceeded [`MAX_DEEPLINK_URI_BYTES`].
    UriTooLong {
        /// Actual byte length.
        actual: usize,
        /// Maximum permitted byte length.
        max: usize,
    },
    /// Raw `\0` or percent-encoded `%00` null byte was encountered.
    NullByte,
    /// The URI did not start with `flm://`.
    InvalidScheme {
        /// Observed scheme prefix.
        scheme: String,
    },
    /// The URI host was not `chat`, `open`, or `preset`.
    UnknownHost {
        /// Observed host segment.
        host: String,
    },
    /// A required query parameter (`prompt`, `file`, or `id`) was missing or empty.
    MissingQueryParam {
        /// Host route (`chat`, `open`, or `preset`).
        host: &'static str,
        /// Required parameter name.
        param: &'static str,
    },
    /// Malformed `%XX` escape sequence or non-UTF-8 percent-encoded bytes.
    InvalidPercentEncoding {
        /// Parameter or component containing invalid encoding.
        param: String,
    },
    /// Path traversal (`..`, `\`, or `~`) was detected.
    PathTraversal {
        /// Rejected path string.
        path: String,
    },
    /// File path in `flm://open` was relative instead of starting with `/`.
    RelativeFilePath {
        /// Rejected relative path.
        path: String,
    },
    /// Shell metacharacters or command-injection tokens were detected.
    ShellInjectionDetected {
        /// Specific pattern or reason for rejection.
        reason: String,
    },
    /// `line` parameter in `flm://open` was not a positive integer `>= 1`.
    InvalidLineNumber {
        /// Raw `line` query parameter value.
        raw: String,
    },
    /// `id` parameter in `flm://preset` contained invalid characters.
    InvalidPresetId {
        /// Rejected preset identifier.
        id: String,
    },
}

impl fmt::Display for DeepLinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyUri => f.write_str("deep-link URI cannot be empty"),
            Self::UriTooLong { actual, max } => {
                f.write_str("deep-link URI exceeds maximum byte length (")?;
                fmt::Display::fmt(actual, f)?;
                f.write_str(" > ")?;
                fmt::Display::fmt(max, f)?;
                f.write_str(")")
            }
            Self::NullByte => f.write_str("deep-link contains forbidden null byte"),
            Self::InvalidScheme { scheme } => {
                f.write_str("unsupported deep-link scheme `")?;
                f.write_str(scheme)?;
                f.write_str("`; expected `flm://`")
            }
            Self::UnknownHost { host } => {
                f.write_str("unknown deep-link route `")?;
                f.write_str(host)?;
                f.write_str("`; expected `chat`, `open`, or `preset`")
            }
            Self::MissingQueryParam { host, param } => {
                f.write_str("missing required query parameter `")?;
                f.write_str(param)?;
                f.write_str("` for `flm://")?;
                f.write_str(host)?;
                f.write_str("`")
            }
            Self::InvalidPercentEncoding { param } => {
                f.write_str("invalid percent-encoding in deep-link parameter `")?;
                f.write_str(param)?;
                f.write_str("`")
            }
            Self::PathTraversal { path } => {
                f.write_str("deep-link path traversal rejected in `")?;
                f.write_str(path)?;
                f.write_str("`")
            }
            Self::RelativeFilePath { path } => {
                f.write_str("deep-link file path `")?;
                f.write_str(path)?;
                f.write_str("` must be an absolute path starting with `/`")
            }
            Self::ShellInjectionDetected { reason } => {
                f.write_str("deep-link payload rejected due to shell injection pattern: ")?;
                f.write_str(reason)
            }
            Self::InvalidLineNumber { raw } => {
                f.write_str("invalid line number `")?;
                f.write_str(raw)?;
                f.write_str("` in `flm://open`: must be a positive integer >= 1")
            }
            Self::InvalidPresetId { id } => {
                f.write_str("invalid preset identifier `")?;
                f.write_str(id)?;
                f.write_str("`: must match `[a-zA-Z0-9._-]+`")
            }
        }
    }
}

impl std::error::Error for DeepLinkError {}

impl FlmDeepLink {
    /// Parses and validates a raw `flm://` URI string (`L84.I.3`).
    ///
    /// # Errors
    /// Returns [`DeepLinkError`] if the URI is malformed, uses an unsupported scheme/host,
    /// or contains null bytes, path traversal (`..`), relative file paths, or shell injection payloads.
    pub fn parse(raw_uri: &str) -> Result<Self, DeepLinkError> {
        if raw_uri.as_bytes().contains(&0) || contains_ascii_case_insensitive(raw_uri, "%00") {
            return Err(DeepLinkError::NullByte);
        }
        let trimmed = raw_uri.trim();
        if trimmed.is_empty() {
            return Err(DeepLinkError::EmptyUri);
        }
        if trimmed.len() > MAX_DEEPLINK_URI_BYTES {
            return Err(DeepLinkError::UriTooLong {
                actual: trimmed.len(),
                max: MAX_DEEPLINK_URI_BYTES,
            });
        }

        let Some((scheme_raw, after_scheme)) = trimmed.split_once("://") else {
            let scheme = trimmed
                .split_once(':')
                .map_or_else(|| trimmed.to_owned(), |(s, _)| s.to_owned());
            return Err(DeepLinkError::InvalidScheme { scheme });
        };
        if !scheme_raw.eq_ignore_ascii_case(FLM_DEEPLINK_SCHEME) {
            return Err(DeepLinkError::InvalidScheme {
                scheme: scheme_raw.to_owned(),
            });
        }

        let (after_scheme, _fragment) = after_scheme.split_once('#').unwrap_or((after_scheme, ""));
        let (host_and_path, query_raw) = after_scheme
            .split_once('?')
            .map_or((after_scheme, ""), |(h, q)| (h, q));
        let host = host_and_path.trim_end_matches('/').to_ascii_lowercase();

        match host.as_str() {
            DEEPLINK_HOST_CHAT => Self::parse_chat_query(query_raw),
            DEEPLINK_HOST_OPEN => Self::parse_open_query(query_raw),
            DEEPLINK_HOST_PRESET => Self::parse_preset_query(query_raw),
            _ => Err(DeepLinkError::UnknownHost { host }),
        }
    }

    fn parse_chat_query(query_raw: &str) -> Result<Self, DeepLinkError> {
        let mut prompt_val: Option<String> = None;
        for (k, v) in parse_query_pairs(query_raw)? {
            if k == QUERY_KEY_PROMPT {
                prompt_val = Some(v);
            }
        }
        let prompt = prompt_val
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
            .ok_or(DeepLinkError::MissingQueryParam {
                host: DEEPLINK_HOST_CHAT,
                param: QUERY_KEY_PROMPT,
            })?;
        if prompt.chars().count() > MAX_DEEPLINK_PROMPT_CHARS {
            return Err(DeepLinkError::UriTooLong {
                actual: prompt.chars().count(),
                max: MAX_DEEPLINK_PROMPT_CHARS,
            });
        }
        validate_chat_prompt(&prompt)?;
        if contains_traversal_segment(&prompt) {
            return Err(DeepLinkError::PathTraversal { path: prompt });
        }
        Ok(Self::Chat { prompt })
    }

    fn parse_open_query(query_raw: &str) -> Result<Self, DeepLinkError> {
        let mut file_val: Option<String> = None;
        let mut line_val: Option<u32> = None;
        for (k, v) in parse_query_pairs(query_raw)? {
            if k == QUERY_KEY_FILE {
                file_val = Some(v);
            } else if k == QUERY_KEY_LINE {
                if v.is_empty() {
                    return Err(DeepLinkError::InvalidLineNumber { raw: String::new() });
                }
                let parsed = v
                    .parse::<u32>()
                    .map_err(|_err| DeepLinkError::InvalidLineNumber { raw: v.clone() })?;
                if parsed == 0 {
                    return Err(DeepLinkError::InvalidLineNumber { raw: v });
                }
                line_val = Some(parsed);
            }
        }
        let file_str = file_val
            .map(|f| f.trim().to_owned())
            .filter(|f| !f.is_empty())
            .ok_or(DeepLinkError::MissingQueryParam {
                host: DEEPLINK_HOST_OPEN,
                param: QUERY_KEY_FILE,
            })?;
        let canonical_file = validate_open_file_path(&file_str)?;
        Ok(Self::Open {
            file: canonical_file,
            line: line_val,
        })
    }

    fn parse_preset_query(query_raw: &str) -> Result<Self, DeepLinkError> {
        let mut id_val: Option<String> = None;
        for (k, v) in parse_query_pairs(query_raw)? {
            if k == QUERY_KEY_ID {
                id_val = Some(v);
            }
        }
        let id = id_val
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .ok_or(DeepLinkError::MissingQueryParam {
                host: DEEPLINK_HOST_PRESET,
                param: QUERY_KEY_ID,
            })?;
        validate_preset_id(&id)?;
        Ok(Self::Preset { id })
    }

    /// Formats this [`FlmDeepLink`] as a canonical `flm://` URI string.
    #[must_use]
    pub fn to_uri_string(&self) -> String {
        match self {
            Self::Chat { prompt } => {
                format!(
                    "{FLM_DEEPLINK_PREFIX}{DEEPLINK_HOST_CHAT}?{QUERY_KEY_PROMPT}={}",
                    percent_encode_component(prompt)
                )
            }
            Self::Open { file, line } => {
                let encoded_file = percent_encode_path(&file.to_string_lossy());
                if let Some(l) = line {
                    format!(
                        "{FLM_DEEPLINK_PREFIX}{DEEPLINK_HOST_OPEN}?{QUERY_KEY_FILE}={encoded_file}&{QUERY_KEY_LINE}={l}"
                    )
                } else {
                    format!(
                        "{FLM_DEEPLINK_PREFIX}{DEEPLINK_HOST_OPEN}?{QUERY_KEY_FILE}={encoded_file}"
                    )
                }
            }
            Self::Preset { id } => {
                format!(
                    "{FLM_DEEPLINK_PREFIX}{DEEPLINK_HOST_PRESET}?{QUERY_KEY_ID}={}",
                    percent_encode_component(id)
                )
            }
        }
    }
}

impl FromStr for FlmDeepLink {
    type Err = DeepLinkError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for FlmDeepLink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_uri_string())
    }
}

/// Convenience function parsing an `flm://` deep-link URI string (`L84.I.3`).
///
/// # Errors
/// Propagates [`DeepLinkError`] from [`FlmDeepLink::parse`].
pub fn parse_flm_deeplink(uri: &str) -> Result<FlmDeepLink, DeepLinkError> {
    FlmDeepLink::parse(uri)
}

const fn is_allowed_preset_id_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
}

const fn is_allowed_path_segment_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+' | '@' | ' ')
}

const fn extract_windows_forward_drive_root(path: &str) -> Option<(&str, &str)> {
    let bytes = path.as_bytes();
    if matches!(bytes, [drive, b':', b'/', ..] if drive.is_ascii_alphabetic()) {
        return Some(path.split_at(WINDOWS_DRIVE_ROOT_PREFIX_LEN));
    }
    None
}

fn validate_open_file_path(path: &str) -> Result<PathBuf, DeepLinkError> {
    if path.as_bytes().contains(&0) {
        return Err(DeepLinkError::NullByte);
    }
    if path.contains('\\') || path.contains('~') || contains_traversal_segment(path) {
        return Err(DeepLinkError::PathTraversal {
            path: path.to_owned(),
        });
    }
    let (root_prefix, relative_tail) =
        if let Some((drive_root, tail)) = extract_windows_forward_drive_root(path) {
            (drive_root, tail)
        } else if let Some(tail) = path.strip_prefix(PATH_SEPARATOR_STR) {
            (PATH_SEPARATOR_STR, tail)
        } else {
            return Err(DeepLinkError::RelativeFilePath {
                path: path.to_owned(),
            });
        };

    let mut validated_segments: Vec<&str> = Vec::new();
    for seg in relative_tail.split('/') {
        if seg.is_empty() {
            continue;
        }
        if seg == "." || seg == ".." || seg.len() > MAX_PATH_COMPONENT_BYTES {
            return Err(DeepLinkError::PathTraversal {
                path: path.to_owned(),
            });
        }
        if let Some(bad_char) = seg.chars().find(|&c| !is_allowed_path_segment_char(c)) {
            return Err(DeepLinkError::ShellInjectionDetected {
                reason: format!("disallowed path component character `{bad_char}`"),
            });
        }
        validated_segments.push(seg);
    }
    if validated_segments.is_empty() {
        return Err(DeepLinkError::PathTraversal {
            path: path.to_owned(),
        });
    }
    let mut canonical = String::with_capacity(path.len());
    canonical.push_str(root_prefix);
    canonical.push_str(&validated_segments.join(PATH_SEPARATOR_STR));
    Ok(PathBuf::from(canonical))
}

fn validate_preset_id(id: &str) -> Result<(), DeepLinkError> {
    if id.as_bytes().contains(&0) {
        return Err(DeepLinkError::NullByte);
    }
    if contains_traversal_segment(id) {
        return Err(DeepLinkError::PathTraversal {
            path: id.to_owned(),
        });
    }
    for ch in id.chars() {
        if ch.is_control() || matches!(ch, ';' | '|' | '&' | '$' | '`' | '(' | ')' | '<' | '>') {
            return Err(DeepLinkError::ShellInjectionDetected {
                reason: format!("disallowed preset character `{ch}`"),
            });
        }
    }
    if id.contains('/') || id.contains('\\') {
        return Err(DeepLinkError::PathTraversal {
            path: id.to_owned(),
        });
    }
    if id.is_empty()
        || id.len() > MAX_DEEPLINK_PRESET_ID_CHARS
        || !id.chars().all(is_allowed_preset_id_char)
    {
        return Err(DeepLinkError::InvalidPresetId { id: id.to_owned() });
    }
    Ok(())
}

fn contains_traversal_segment(input: &str) -> bool {
    if input == ".."
        || input == "."
        || input.starts_with("../")
        || input.starts_with("./")
        || input.ends_with("/..")
        || input.ends_with("/.")
        || input.contains("/../")
        || input.contains("/./")
        || input.contains("..\\")
        || input.contains(".\\")
        || input.contains("\\..")
        || input.contains("\\.")
    {
        return true;
    }
    input
        .split(['/', '\\'])
        .any(|seg| seg == ".." || seg == ".")
}

fn validate_chat_prompt(input: &str) -> Result<(), DeepLinkError> {
    if input.as_bytes().contains(&0) {
        return Err(DeepLinkError::NullByte);
    }
    if input
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\t' | '\n' | '\r'))
    {
        return Err(DeepLinkError::ShellInjectionDetected {
            reason: "ASCII control character".to_owned(),
        });
    }
    if input.contains("$(") || input.contains("${") {
        return Err(DeepLinkError::ShellInjectionDetected {
            reason: "command substitution syntax in deep-link prompt".to_owned(),
        });
    }
    Ok(())
}

fn parse_query_pairs(query: &str) -> Result<Vec<(String, String)>, DeepLinkError> {
    let mut out = Vec::new();
    if query.is_empty() {
        return Ok(out);
    }
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_k, raw_v) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode(raw_k, raw_k, false)?;
        let decode_plus_as_space = key == QUERY_KEY_PROMPT;
        let val = percent_decode(raw_v, &key, decode_plus_as_space)?;
        out.push((key, val));
    }
    Ok(out)
}

fn percent_decode(
    input: &str,
    param_name: &str,
    decode_plus_as_space: bool,
) -> Result<String, DeepLinkError> {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut idx = 0;
    while let Some(&b) = bytes.get(idx) {
        match b {
            0 => return Err(DeepLinkError::NullByte),
            b'+' if decode_plus_as_space => {
                decoded.push(b' ');
                idx += 1;
            }
            b'%' => {
                let hi_raw =
                    *bytes
                        .get(idx + 1)
                        .ok_or_else(|| DeepLinkError::InvalidPercentEncoding {
                            param: param_name.to_owned(),
                        })?;
                let lo_raw =
                    *bytes
                        .get(idx + 2)
                        .ok_or_else(|| DeepLinkError::InvalidPercentEncoding {
                            param: param_name.to_owned(),
                        })?;
                let hi =
                    hex_nibble(hi_raw).ok_or_else(|| DeepLinkError::InvalidPercentEncoding {
                        param: param_name.to_owned(),
                    })?;
                let lo =
                    hex_nibble(lo_raw).ok_or_else(|| DeepLinkError::InvalidPercentEncoding {
                        param: param_name.to_owned(),
                    })?;
                let byte = (hi << 4) | lo;
                if byte == 0 {
                    return Err(DeepLinkError::NullByte);
                }
                decoded.push(byte);
                idx += 3;
            }
            other => {
                decoded.push(other);
                idx += 1;
            }
        }
    }
    String::from_utf8(decoded).map_err(|_err| DeepLinkError::InvalidPercentEncoding {
        param: param_name.to_owned(),
    })
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn contains_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle_lower.as_bytes();
    if n.is_empty() || h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

const HEX_UPPER_DIGITS: &[u8; 16] = b"0123456789ABCDEF";

fn push_percent_hex(out: &mut String, byte: u8) {
    out.push('%');
    out.push(char::from(
        HEX_UPPER_DIGITS
            .get(usize::from(byte >> 4))
            .copied()
            .unwrap_or(b'0'),
    ));
    out.push(char::from(
        HEX_UPPER_DIGITS
            .get(usize::from(byte & 0x0F))
            .copied()
            .unwrap_or(b'0'),
    ));
}

fn percent_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            push_percent_hex(&mut out, byte);
        }
    }
    out
}

fn percent_encode_path(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'-' | b'_' | b'.') {
            out.push(char::from(byte));
        } else {
            push_percent_hex(&mut out, byte);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_strips_fragment_preserves_cpp_path_and_allows_backtick_multiline_prompts() {
        let with_frag =
            FlmDeepLink::parse("flm://open?file=/workspace/c++/main.cpp&line=17#section-2")
                .expect("open URI with c++ path and #fragment must parse");
        assert_eq!(
            with_frag,
            FlmDeepLink::Open {
                file: PathBuf::from("/workspace/c++/main.cpp"),
                line: Some(17),
            }
        );

        let empty_line_err = FlmDeepLink::parse("flm://open?file=/workspace/c++/main.cpp&line=")
            .expect_err("empty line= parameter must fail");
        assert_eq!(
            empty_line_err,
            DeepLinkError::InvalidLineNumber { raw: String::new() }
        );

        let chat_link = FlmDeepLink::Chat {
            prompt: "Explain `std::move` in C++:\n```cpp\nint x = 1;\n```".to_owned(),
        };
        let encoded = chat_link.to_uri_string();
        let reparsed =
            FlmDeepLink::parse(&format!("{encoded}#chat-composer")).expect("round-trip chat URI");
        assert_eq!(reparsed, chat_link);
    }

    #[test]
    fn test_parse_windows_forward_drive_path_and_rejects_unsafe_variants() {
        let win_open = FlmDeepLink::parse("flm://open?file=C%3A/workspace/src/lib.rs&line=9")
            .expect("forward-slash Windows drive path must parse");
        assert_eq!(
            win_open,
            FlmDeepLink::Open {
                file: PathBuf::from("C:/workspace/src/lib.rs"),
                line: Some(9),
            }
        );
        let round_trip =
            FlmDeepLink::parse(&win_open.to_uri_string()).expect("Windows URI must round-trip");
        assert_eq!(round_trip, win_open);

        assert!(matches!(
            FlmDeepLink::parse("flm://open?file=C:\\Windows\\System32\\cmd.exe"),
            Err(DeepLinkError::PathTraversal { .. })
        ));
        assert!(matches!(
            FlmDeepLink::parse("flm://open?file=C:/"),
            Err(DeepLinkError::PathTraversal { .. })
        ));
        assert!(matches!(
            FlmDeepLink::parse("flm://open?file=C:relative/lib.rs"),
            Err(DeepLinkError::RelativeFilePath { .. })
        ));
        assert!(matches!(
            FlmDeepLink::parse("flm://open?file=C:/workspace/src/../secret.txt"),
            Err(DeepLinkError::PathTraversal { .. })
        ));
        assert!(matches!(
            FlmDeepLink::parse("flm://open?file=C:/workspace/src/lib.rs:ads"),
            Err(DeepLinkError::ShellInjectionDetected { .. })
        ));
    }
}
