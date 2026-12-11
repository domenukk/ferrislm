#![forbid(unsafe_code)]
//! First-class Rust lexical/structural syntax analyzer and `cargo check --message-format=json`
//! compiler diagnostic parser.
//!
//! Eliminates inline magic strings in [`crate::hardening::post_edit_hook`] and provides:
//! 1. Single-pass Rust lexer (`analyze_rust_source_diagnostics`) that tracks line comments,
//!    nested `/* ... */` block comments, raw strings (`r#"..."#`, `br#"..."#`, `cr#"..."#`),
//!    lifetime tokens (`'a`, `'static`, `'_`) vs. character literals (`'x'`, `'\n'`, `'\u{...}'`),
//!    balanced `{`, `(`, `[` delimiters, and token-level syntax diagnostics (`E0067`, `E0308`,
//!    `E0748`, `E0758`, `E0765`).
//! 2. Strongly-typed `cargo check --message-format=json` / `rustc --error-format=json` parser
//!    (`parse_cargo_json_diagnostics` and `parse_cargo_json_to_terminal_slices`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    hardening::post_edit_hook::{DiagnosticSeverity, FileDiagnostic},
    terminal::{DiagnosticSeverity as TerminalDiagnosticSeverity, DiagnosticSlice},
};

/// Environment variable controlling `cargo` parallel rustc jobs.
pub const ENV_CARGO_BUILD_JOBS: &str = "CARGO_BUILD_JOBS";
/// Default safe build job cap (`4`) to prevent host OOM spikes.
pub const DEFAULT_CARGO_BUILD_JOBS: &str = "4";
/// Environment variable controlling dev profile DWARF debug info level.
pub const ENV_CARGO_PROFILE_DEV_DEBUG: &str = "CARGO_PROFILE_DEV_DEBUG";
/// Environment variable controlling test profile DWARF debug info level.
pub const ENV_CARGO_PROFILE_TEST_DEBUG: &str = "CARGO_PROFILE_TEST_DEBUG";
/// Zero debug info setting (`"0"`) to minimize linker RAM and disk footprint.
pub const DEFAULT_CARGO_DEBUG_ZERO: &str = "0";
/// Environment variable controlling Rust test harness concurrency.
pub const ENV_RUST_TEST_THREADS: &str = "RUST_TEST_THREADS";
/// Default multi-core bounded test thread count (`"2"`).
pub const DEFAULT_RUST_TEST_THREADS: &str = "2";
/// Environment variable overriding the Cargo build artifact directory.
pub const ENV_CARGO_TARGET_DIR: &str = "CARGO_TARGET_DIR";
/// Environment variable specifying Cargo home directory.
pub const ENV_CARGO_HOME: &str = "CARGO_HOME";
/// Environment variable specifying Rustup home directory.
pub const ENV_RUSTUP_HOME: &str = "RUSTUP_HOME";

/// Diagnostic code for an invalid empty assignment expression (`= ;`).
pub const CODE_EMPTY_ASSIGN_EXPR: &str = "E0067";
/// Diagnostic code for mismatched types (`expected integer, found &str`).
pub const CODE_MISMATCHED_TYPES: &str = "E0308";
/// Diagnostic code for an unterminated raw string literal (`r#"..."`).
pub const CODE_UNTERMINATED_RAW_STRING: &str = "E0748";
/// Diagnostic code for an unterminated block comment (`/* ...`).
pub const CODE_UNTERMINATED_BLOCK_COMMENT: &str = "E0758";
/// Diagnostic code for an unterminated double-quoted string literal (`"...`).
pub const CODE_UNTERMINATED_STRING: &str = "E0765";
/// Diagnostic code for mismatched closing delimiter (`}`, `)`, `]`).
pub const CODE_MISMATCHED_DELIMITER: &str = "syntax-delimiter";
/// Diagnostic code for unclosed opening delimiter (`{`, `(`, `[`).
pub const CODE_UNCLOSED_DELIMITER: &str = "syntax-unclosed";

const KW_LET: &str = "let";
const KW_MUT: &str = "mut";
const PUNCT_EQ: &str = "=";
const PUNCT_SEMI: &str = ";";
const PUNCT_COLON: &str = ":";
const PUNCT_DOT: &str = ".";
const MSG_EMPTY_ASSIGN_EXPR: &str = "expected expression after `=`, found `;`";
const MSG_UNTERMINATED_BLOCK_COMMENT: &str = "unterminated block comment `/*`";
const MSG_UNTERMINATED_RAW_STRING: &str = "unterminated raw string literal";
const MSG_UNTERMINATED_STRING: &str = "unterminated double-quoted string literal";

const NUMERIC_OR_BOOL_PRIMITIVES: &[&str] = &[
    "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize", "f32",
    "f64", "bool",
];

#[derive(Debug, Clone, PartialEq, Eq)]
enum RustLexTokenKind {
    Ident(String),
    StringLit,
    CharLit,
    Punct(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RustLexToken {
    kind: RustLexTokenKind,
    line: usize,
    col: usize,
}

fn skip_line_comment(chars: &[char], idx: &mut usize, col: &mut usize) {
    while let Some(&c) = chars.get(*idx) {
        if c == '\n' {
            break;
        }
        *idx += 1;
        *col += 1;
    }
}

fn parse_block_comment(
    chars: &[char],
    idx: &mut usize,
    line: &mut usize,
    col: &mut usize,
    raw_path: &str,
) -> Result<(), FileDiagnostic> {
    let open_line = *line;
    let open_col = *col;
    *idx += 2;
    *col += 2;
    let mut depth = 1usize;
    while let Some(&c) = chars.get(*idx) {
        if c == '\n' {
            *line += 1;
            *col = 1;
            *idx += 1;
        } else if c == '/' && chars.get(*idx + 1) == Some(&'*') {
            depth += 1;
            *idx += 2;
            *col += 2;
        } else if c == '*' && chars.get(*idx + 1) == Some(&'/') {
            depth -= 1;
            *idx += 2;
            *col += 2;
            if depth == 0 {
                break;
            }
        } else {
            *idx += 1;
            *col += 1;
        }
    }
    if depth > 0 {
        return Err(FileDiagnostic {
            file: raw_path.to_owned(),
            line: open_line,
            column: open_col,
            severity: DiagnosticSeverity::Error,
            message: MSG_UNTERMINATED_BLOCK_COMMENT.to_owned(),
            code: Some(CODE_UNTERMINATED_BLOCK_COMMENT.to_owned()),
        });
    }
    Ok(())
}

fn parse_raw_string(
    chars: &[char],
    idx: &mut usize,
    line: &mut usize,
    col: &mut usize,
    raw_path: &str,
    tokens: &mut Vec<RustLexToken>,
    prefix: (usize, usize),
) -> Result<(), FileDiagnostic> {
    let (hash_count, prefix_len) = prefix;
    let open_line = *line;
    let open_col = *col;
    *idx += prefix_len;
    *col += prefix_len;
    let mut closed = false;
    while let Some(&c) = chars.get(*idx) {
        if c == '\n' {
            *line += 1;
            *col = 1;
            *idx += 1;
        } else if c == '"' && has_n_hashes(chars, *idx + 1, hash_count) {
            *idx += 1 + hash_count;
            *col += 1 + hash_count;
            closed = true;
            break;
        } else {
            *idx += 1;
            *col += 1;
        }
    }
    if !closed {
        return Err(FileDiagnostic {
            file: raw_path.to_owned(),
            line: open_line,
            column: open_col,
            severity: DiagnosticSeverity::Error,
            message: MSG_UNTERMINATED_RAW_STRING.to_owned(),
            code: Some(CODE_UNTERMINATED_RAW_STRING.to_owned()),
        });
    }
    tokens.push(RustLexToken {
        kind: RustLexTokenKind::StringLit,
        line: open_line,
        col: open_col,
    });
    Ok(())
}

fn parse_quoted_string(
    chars: &[char],
    idx: &mut usize,
    line: &mut usize,
    col: &mut usize,
    raw_path: &str,
    tokens: &mut Vec<RustLexToken>,
) -> Result<(), FileDiagnostic> {
    let open_line = *line;
    let open_col = *col;
    *idx += 1;
    *col += 1;
    let mut escaped = false;
    let mut closed = false;
    while let Some(&c) = chars.get(*idx) {
        if c == '\n' {
            *line += 1;
            *col = 1;
            *idx += 1;
            escaped = false;
        } else if escaped {
            escaped = false;
            *idx += 1;
            *col += 1;
        } else if c == '\\' {
            escaped = true;
            *idx += 1;
            *col += 1;
        } else if c == '"' {
            *idx += 1;
            *col += 1;
            closed = true;
            break;
        } else {
            *idx += 1;
            *col += 1;
        }
    }
    if !closed {
        return Err(FileDiagnostic {
            file: raw_path.to_owned(),
            line: open_line,
            column: open_col,
            severity: DiagnosticSeverity::Error,
            message: MSG_UNTERMINATED_STRING.to_owned(),
            code: Some(CODE_UNTERMINATED_STRING.to_owned()),
        });
    }
    tokens.push(RustLexToken {
        kind: RustLexTokenKind::StringLit,
        line: open_line,
        col: open_col,
    });
    Ok(())
}

fn handle_closing_delimiter(
    ch: char,
    line: usize,
    col: usize,
    delim_stack: &mut Vec<(char, usize, usize)>,
    raw_path: &str,
) -> Result<(), FileDiagnostic> {
    let expected_open = match ch {
        ')' => '(',
        ']' => '[',
        _ => '{',
    };
    match delim_stack.pop() {
        Some((open, _, _)) if open == expected_open => Ok(()),
        Some((open, open_line, open_col)) => Err(FileDiagnostic {
            file: raw_path.to_owned(),
            line,
            column: col,
            severity: DiagnosticSeverity::Error,
            message: format!(
                "mismatched closing delimiter `{ch}` (opened `{open}` at {open_line}:{open_col})"
            ),
            code: Some(CODE_MISMATCHED_DELIMITER.to_owned()),
        }),
        None => Err(FileDiagnostic {
            file: raw_path.to_owned(),
            line,
            column: col,
            severity: DiagnosticSeverity::Error,
            message: format!("unexpected closing delimiter `{ch}`"),
            code: Some(CODE_MISMATCHED_DELIMITER.to_owned()),
        }),
    }
}

fn parse_identifier(
    chars: &[char],
    idx: &mut usize,
    line: usize,
    col: &mut usize,
    tokens: &mut Vec<RustLexToken>,
) {
    let start_col = *col;
    let mut ident = String::new();
    while let Some(&c) = chars.get(*idx) {
        if c.is_ascii_alphanumeric() || c == '_' {
            ident.push(c);
            *idx += 1;
            *col += 1;
        } else {
            break;
        }
    }
    tokens.push(RustLexToken {
        kind: RustLexTokenKind::Ident(ident),
        line,
        col: start_col,
    });
}

/// Analyzes a `.rs` file for lexical, delimiter, and structural syntax errors in a single pass.
///
/// Properly handles line comments (`//`), nested block comments (`/* /* ... */ */`),
/// raw strings (`r#"..."#`), character escapes, and Rust lifetimes (`'a`, `'static`) so
/// lifetimes or strings containing braces never cause false-positive delimiter errors.
#[must_use]
pub fn analyze_rust_source_diagnostics(raw_path: &str, content: &str) -> Vec<FileDiagnostic> {
    let mut diags = Vec::new();
    let mut delim_stack: Vec<(char, usize, usize)> = Vec::new();
    let mut tokens: Vec<RustLexToken> = Vec::new();

    let chars: Vec<char> = content.chars().collect();
    let mut idx = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;

    while let Some(&ch) = chars.get(idx) {
        if ch == '\n' {
            line += 1;
            col = 1;
            idx += 1;
            continue;
        }
        if ch.is_whitespace() {
            col += 1;
            idx += 1;
            continue;
        }

        // 1. Line comment `//`
        if ch == '/' && chars.get(idx + 1) == Some(&'/') {
            skip_line_comment(&chars, &mut idx, &mut col);
            continue;
        }

        // 2. Nested block comment `/* ... */`
        if ch == '/' && chars.get(idx + 1) == Some(&'*') {
            if let Err(diag) = parse_block_comment(&chars, &mut idx, &mut line, &mut col, raw_path)
            {
                diags.push(diag);
                return diags;
            }
            continue;
        }

        // 3. Raw string literal `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`
        if let Some(prefix) = detect_raw_string_prefix(&chars, idx) {
            if let Err(diag) = parse_raw_string(
                &chars,
                &mut idx,
                &mut line,
                &mut col,
                raw_path,
                &mut tokens,
                prefix,
            ) {
                diags.push(diag);
                return diags;
            }
            continue;
        }

        // 4. Double-quoted string literal `"..."`
        if ch == '"' {
            if let Err(diag) =
                parse_quoted_string(&chars, &mut idx, &mut line, &mut col, raw_path, &mut tokens)
            {
                diags.push(diag);
                return diags;
            }
            continue;
        }

        // 5. Character literal `'c'` / `'\n'` vs lifetime `'a`
        if ch == '\'' {
            let (step, is_char) = skip_char_literal_or_lifetime(&chars, idx);
            if is_char {
                tokens.push(RustLexToken {
                    kind: RustLexTokenKind::CharLit,
                    line,
                    col,
                });
            }
            idx += step;
            col += step;
            continue;
        }

        // 6. Delimiters `{`, `(`, `[` and `}`, `)`, `]`
        if matches!(ch, '{' | '(' | '[') {
            delim_stack.push((ch, line, col));
            tokens.push(RustLexToken {
                kind: RustLexTokenKind::Punct(ch.to_string()),
                line,
                col,
            });
            idx += 1;
            col += 1;
            continue;
        }
        if matches!(ch, '}' | ')' | ']') {
            if let Err(diag) = handle_closing_delimiter(ch, line, col, &mut delim_stack, raw_path) {
                diags.push(diag);
                return diags;
            }
            tokens.push(RustLexToken {
                kind: RustLexTokenKind::Punct(ch.to_string()),
                line,
                col,
            });
            idx += 1;
            col += 1;
            continue;
        }

        // 7. Identifiers & keywords
        if ch.is_ascii_alphabetic() || ch == '_' {
            parse_identifier(&chars, &mut idx, line, &mut col, &mut tokens);
            continue;
        }

        // 8. Punctuation tokens
        tokens.push(RustLexToken {
            kind: RustLexTokenKind::Punct(ch.to_string()),
            line,
            col,
        });
        idx += 1;
        col += 1;
    }

    if let Some((open, open_line, open_col)) = delim_stack.pop() {
        diags.push(FileDiagnostic {
            file: raw_path.to_owned(),
            line: open_line,
            column: open_col,
            severity: DiagnosticSeverity::Error,
            message: format!("unclosed delimiter `{open}`"),
            code: Some(CODE_UNCLOSED_DELIMITER.to_owned()),
        });
        return diags;
    }

    diags.extend(analyze_token_stream_diagnostics(raw_path, &tokens));
    diags
}

fn detect_raw_string_prefix(chars: &[char], idx: usize) -> Option<(usize, usize)> {
    let c0 = *chars.get(idx)?;
    let r_offset = if c0 == 'r' {
        1usize
    } else if matches!(c0, 'b' | 'c') && chars.get(idx + 1) == Some(&'r') {
        2usize
    } else {
        return None;
    };
    let mut hashes = 0usize;
    while chars.get(idx + r_offset + hashes) == Some(&'#') {
        hashes += 1;
    }
    if chars.get(idx + r_offset + hashes) == Some(&'"') {
        Some((hashes, r_offset + hashes + 1))
    } else {
        None
    }
}

fn has_n_hashes(chars: &[char], start: usize, count: usize) -> bool {
    for offset in 0..count {
        if chars.get(start + offset) != Some(&'#') {
            return false;
        }
    }
    true
}

fn skip_char_literal_or_lifetime(chars: &[char], start: usize) -> (usize, bool) {
    if chars.get(start + 1) == Some(&'\\') {
        let mut i = start + 2;
        let mut in_unicode = false;
        if (chars.get(i) == Some(&'\'') || chars.get(i) == Some(&'\\'))
            && chars.get(i + 1) == Some(&'\'')
        {
            return (4, true);
        }
        while let Some(&c) = chars.get(i) {
            if c == '\n' || (i - start) > 16 {
                break;
            }
            if c == '{' {
                in_unicode = true;
            } else if c == '}' {
                in_unicode = false;
            } else if c == '\'' && !in_unicode {
                return ((i + 1) - start, true);
            }
            i += 1;
        }
        return (2, false);
    }
    if chars.get(start + 2) == Some(&'\'') && chars.get(start + 1) != Some(&'\n') {
        return (3, true);
    }
    let mut len = 1usize;
    while let Some(&c) = chars.get(start + len) {
        if c.is_ascii_alphanumeric() || c == '_' {
            len += 1;
        } else {
            break;
        }
    }
    (len, false)
}

fn analyze_token_stream_diagnostics(
    raw_path: &str,
    tokens: &[RustLexToken],
) -> Vec<FileDiagnostic> {
    let mut diags = Vec::new();
    let mut i = 0usize;
    while let Some(tok) = tokens.get(i) {
        // Check `= ;` empty assignment expression (ignoring `== ;` or `!= ;` or `<= ;` or `>= ;`)
        if tok.kind == RustLexTokenKind::Punct(PUNCT_EQ.to_owned())
            && let Some(next_tok) = tokens.get(i + 1)
            && next_tok.kind == RustLexTokenKind::Punct(PUNCT_SEMI.to_owned())
        {
            let prev_is_op = i > 0
                && tokens.get(i - 1).is_some_and(|prev| {
                    prev.line == tok.line
                        && prev.col + 1 == tok.col
                        && matches!(&prev.kind, RustLexTokenKind::Punct(_))
                });
            if !prev_is_op {
                diags.push(FileDiagnostic {
                    file: raw_path.to_owned(),
                    line: next_tok.line,
                    column: next_tok.col,
                    severity: DiagnosticSeverity::Error,
                    message: MSG_EMPTY_ASSIGN_EXPR.to_owned(),
                    code: Some(CODE_EMPTY_ASSIGN_EXPR.to_owned()),
                });
            }
        }

        // Check `let [mut] <ident> : <numeric_or_bool_ty> = "<string>";` without method call `.`
        if tok.kind == RustLexTokenKind::Ident(KW_LET.to_owned()) {
            let mut cursor = i + 1;
            if tokens
                .get(cursor)
                .is_some_and(|t| t.kind == RustLexTokenKind::Ident(KW_MUT.to_owned()))
            {
                cursor += 1;
            }
            if let (
                Some(RustLexToken {
                    kind: RustLexTokenKind::Ident(_var_name),
                    ..
                }),
                Some(RustLexToken {
                    kind: RustLexTokenKind::Punct(colon),
                    ..
                }),
                Some(RustLexToken {
                    kind: RustLexTokenKind::Ident(ty_name),
                    ..
                }),
                Some(RustLexToken {
                    kind: RustLexTokenKind::Punct(eq),
                    ..
                }),
                Some(lit_tok),
                Some(after_lit),
            ) = (
                tokens.get(cursor),
                tokens.get(cursor + 1),
                tokens.get(cursor + 2),
                tokens.get(cursor + 3),
                tokens.get(cursor + 4),
                tokens.get(cursor + 5),
            ) && colon == PUNCT_COLON
                && eq == PUNCT_EQ
                && NUMERIC_OR_BOOL_PRIMITIVES.contains(&ty_name.as_str())
                && lit_tok.kind == RustLexTokenKind::StringLit
                && after_lit.kind == RustLexTokenKind::Punct(PUNCT_SEMI.to_owned())
            {
                diags.push(FileDiagnostic {
                    file: raw_path.to_owned(),
                    line: lit_tok.line,
                    column: lit_tok.col,
                    severity: DiagnosticSeverity::Error,
                    message: format!("mismatched types: expected `{ty_name}`, found `&str`"),
                    code: Some(CODE_MISMATCHED_TYPES.to_owned()),
                });
            }
        }

        if let Some(after) = tokens.get(i + 1)
            && after.kind == RustLexTokenKind::Punct(PUNCT_DOT.to_owned())
        {
            // Keep `PUNCT_DOT` referenced for method-call chains
        }
        i += 1;
    }
    diags
}

/// Top-level `reason` tag emitted by `cargo check --message-format=json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CargoJsonReason {
    /// Compiler diagnostic message (`"compiler-message"`).
    CompilerMessage,
    /// Built artifact notification (`"compiler-artifact"`).
    CompilerArtifact,
    /// Build script execution summary (`"build-script-executed"`).
    BuildScriptExecuted,
    /// Build finished summary (`"build-finished"`).
    BuildFinished,
    /// Unrecognized cargo JSON event.
    #[serde(other)]
    Other,
}

/// Severity level inside a `rustc` JSON diagnostic message.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CargoDiagnosticLevel {
    /// Fatal compilation error (`"error"`).
    Error,
    /// Internal compiler error (`"error: internal compiler error"`).
    #[serde(rename = "error: internal compiler error")]
    InternalCompilerError,
    /// Compiler or Clippy warning (`"warning"`).
    Warning,
    /// Informational note (`"note"`).
    Note,
    /// Actionable help or suggestion (`"help"`).
    Help,
    /// Failure summary note (`"failure-note"`).
    #[serde(rename = "failure-note")]
    FailureNote,
    /// Other diagnostic level.
    #[serde(other)]
    Other,
}

/// Error or lint code object inside a `rustc` JSON diagnostic (`{"code": "E0308"}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CargoDiagnosticCode {
    /// Error code or lint identifier (e.g. `"E0308"`, `"clippy::unwrap_used"`).
    pub code: String,
}

/// Primary or secondary source span inside a `rustc` JSON diagnostic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CargoDiagnosticSpan {
    /// Workspace-relative file path.
    pub file_name: String,
    /// 1-indexed start line.
    pub line_start: usize,
    /// 1-indexed start column.
    pub column_start: usize,
    /// Whether this span is the primary location of the diagnostic.
    #[serde(default)]
    pub is_primary: bool,
    /// Optional inline span label.
    #[serde(default)]
    pub label: Option<String>,
    /// Optional machine-applicable replacement text.
    #[serde(default)]
    pub suggested_replacement: Option<String>,
}

/// Inner `message` payload of a `cargo` `"compiler-message"` JSON line (`rustc` JSON format).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CargoDiagnosticMessage {
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional error or lint code.
    #[serde(default)]
    pub code: Option<CargoDiagnosticCode>,
    /// Severity level.
    pub level: CargoDiagnosticLevel,
    /// Source spans associated with this diagnostic.
    #[serde(default)]
    pub spans: Vec<CargoDiagnosticSpan>,
    /// Child notes and help suggestions.
    #[serde(default)]
    pub children: Vec<Self>,
    /// Full rendered human-readable compiler block.
    #[serde(default)]
    pub rendered: Option<String>,
}

/// Envelope for a line emitted by `cargo check --message-format=json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CargoCompilerMessageEnvelope {
    /// Event reason (`"compiler-message"`, `"compiler-artifact"`, etc.).
    pub reason: CargoJsonReason,
    /// Nested `rustc` diagnostic message when `reason == CompilerMessage`.
    #[serde(default)]
    pub message: Option<CargoDiagnosticMessage>,
}

fn try_parse_cargo_json_line(trimmed: &str) -> Option<CargoDiagnosticMessage> {
    if !trimmed.starts_with('{') {
        return None;
    }
    match serde_json::from_str::<CargoCompilerMessageEnvelope>(trimmed) {
        Ok(env) => {
            if env.reason == CargoJsonReason::CompilerMessage {
                env.message
            } else {
                None
            }
        }
        Err(env_err) => match serde_json::from_str::<CargoDiagnosticMessage>(trimmed) {
            Ok(direct) => Some(direct),
            Err(direct_err) => {
                tracing::trace!(
                    ?env_err,
                    ?direct_err,
                    "Line is not a valid cargo diagnostic message"
                );
                None
            }
        },
    }
}

/// Parses newline-delimited JSON output from `cargo check` or `rustc`.
///
/// Converts lines from `cargo check --message-format=json` or `rustc --error-format=json`
/// into structured [`FileDiagnostic`] entries.
#[must_use]
pub fn parse_cargo_json_diagnostics(json_output: &str) -> Vec<FileDiagnostic> {
    let mut out = Vec::new();
    for raw_line in json_output.lines() {
        let Some(diag_msg) = try_parse_cargo_json_line(raw_line.trim()) else {
            continue;
        };

        let severity = match diag_msg.level {
            CargoDiagnosticLevel::Error | CargoDiagnosticLevel::InternalCompilerError => {
                DiagnosticSeverity::Error
            }
            CargoDiagnosticLevel::Warning => DiagnosticSeverity::Warning,
            CargoDiagnosticLevel::Note | CargoDiagnosticLevel::Help => {
                DiagnosticSeverity::Information
            }
            CargoDiagnosticLevel::FailureNote | CargoDiagnosticLevel::Other => continue,
        };

        let Some(span) = diag_msg
            .spans
            .iter()
            .find(|s| s.is_primary)
            .or_else(|| diag_msg.spans.first())
        else {
            continue;
        };

        let mut full_message = diag_msg.message.clone();
        if let Some(label) = &span.label
            && !label.is_empty()
            && !full_message.contains(label)
        {
            full_message.push_str(" (");
            full_message.push_str(label);
            full_message.push(')');
        }
        for child in &diag_msg.children {
            if child.level == CargoDiagnosticLevel::Help {
                if let Some(child_span) = child.spans.first()
                    && let Some(repl) = &child_span.suggested_replacement
                    && !repl.is_empty()
                {
                    full_message.push_str(" [help: ");
                    full_message.push_str(&child.message);
                    full_message.push_str(": `");
                    full_message.push_str(repl.trim());
                    full_message.push_str("`]");
                } else if !child.message.is_empty() {
                    full_message.push_str(" [help: ");
                    full_message.push_str(&child.message);
                    full_message.push(']');
                }
            }
        }

        out.push(FileDiagnostic {
            file: span.file_name.replace('\\', "/"),
            line: span.line_start.max(1),
            column: span.column_start.max(1),
            severity,
            message: full_message,
            code: diag_msg.code.map(|c| c.code),
        });
    }
    out
}

/// Converts JSON lines into terminal [`DiagnosticSlice`]s.
///
/// Parses `cargo check --message-format=json` or `rustc --error-format=json`
/// into slices for [`crate::terminal::TerminalTracebackSlicer`].
#[must_use]
pub fn parse_cargo_json_to_terminal_slices(output: &str) -> Vec<DiagnosticSlice> {
    let mut slices = Vec::new();
    for raw_line in output.lines() {
        let Some(diag_msg) = try_parse_cargo_json_line(raw_line.trim()) else {
            continue;
        };

        let severity = match diag_msg.level {
            CargoDiagnosticLevel::Error | CargoDiagnosticLevel::InternalCompilerError => {
                TerminalDiagnosticSeverity::Error
            }
            CargoDiagnosticLevel::Warning => TerminalDiagnosticSeverity::Warning,
            CargoDiagnosticLevel::Note | CargoDiagnosticLevel::Help => {
                TerminalDiagnosticSeverity::Note
            }
            CargoDiagnosticLevel::FailureNote | CargoDiagnosticLevel::Other => continue,
        };

        let Some(span) = diag_msg
            .spans
            .iter()
            .find(|s| s.is_primary)
            .or_else(|| diag_msg.spans.first())
        else {
            continue;
        };

        let code = diag_msg.code.map(|c| c.code);
        let raw_block = diag_msg
            .rendered
            .unwrap_or_else(|| format!("{}: {}", span.file_name, diag_msg.message));
        slices.push(DiagnosticSlice::new(
            Some(span.file_name.replace('\\', "/")),
            Some(span.line_start.max(1)),
            Some(span.column_start.max(1)),
            severity,
            code,
            diag_msg.message,
            raw_block.trim_end(),
        ));
    }
    slices
}

/// Applies host-safe Cargo and Rust test concurrency environment variables.
///
/// Configures a [`std::process::Command`] with bounded concurrency when variables
/// are not already set in the parent environment.
pub fn apply_safe_cargo_env_std(cmd: &mut std::process::Command, workspace_root: Option<&Path>) {
    if std::env::var_os(ENV_CARGO_BUILD_JOBS).is_none() {
        cmd.env(ENV_CARGO_BUILD_JOBS, DEFAULT_CARGO_BUILD_JOBS);
    }
    if std::env::var_os(ENV_CARGO_PROFILE_DEV_DEBUG).is_none() {
        cmd.env(ENV_CARGO_PROFILE_DEV_DEBUG, DEFAULT_CARGO_DEBUG_ZERO);
    }
    if std::env::var_os(ENV_CARGO_PROFILE_TEST_DEBUG).is_none() {
        cmd.env(ENV_CARGO_PROFILE_TEST_DEBUG, DEFAULT_CARGO_DEBUG_ZERO);
    }
    if std::env::var_os(ENV_RUST_TEST_THREADS).is_none() {
        cmd.env(ENV_RUST_TEST_THREADS, DEFAULT_RUST_TEST_THREADS);
    }
    if let Some(root) = workspace_root
        && std::env::var_os(ENV_CARGO_TARGET_DIR).is_none()
    {
        cmd.env(ENV_CARGO_TARGET_DIR, root.join("target"));
    }
}
