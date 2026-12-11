//! Compiler diagnostic and Python traceback slicer (`L92.A.2`).

use std::fmt;

use serde::{Deserialize, Serialize};

/// Severity level of an extracted diagnostic slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    /// Fatal error or compile break.
    Error,
    /// Non-fatal diagnostic warning.
    Warning,
    /// Informational note or hint.
    Note,
}

const STR_ERROR: &str = "error";
const STR_WARNING: &str = "warning";
const STR_NOTE: &str = "note";

impl DiagnosticSeverity {
    /// Returns canonical string representation.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Error => STR_ERROR,
            Self::Warning => STR_WARNING,
            Self::Note => STR_NOTE,
        }
    }
}

impl fmt::Display for DiagnosticSeverity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured diagnostic slice extracted from compiler or runtime output (`L92.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticSlice {
    /// Workspace-relative or host file path where the error occurred.
    pub file_path: Option<String>,
    /// 1-indexed line number in source file.
    pub line: Option<usize>,
    /// Optional 1-indexed column number.
    pub column: Option<usize>,
    /// Severity classification.
    pub severity: DiagnosticSeverity,
    /// Error code or exception identifier (e.g. `"E0432"`, `"ValueError"`).
    pub error_code: Option<String>,
    /// Concise error message or exception reason.
    pub message: String,
    /// Full multiline source snippet and context for this diagnostic.
    pub raw_block: String,
}

impl DiagnosticSlice {
    /// Creates a new [`DiagnosticSlice`].
    #[must_use]
    pub fn new(
        file_path: Option<String>,
        line: Option<usize>,
        column: Option<usize>,
        severity: DiagnosticSeverity,
        error_code: Option<String>,
        message: impl Into<String>,
        raw_block: impl Into<String>,
    ) -> Self {
        Self {
            file_path,
            line,
            column,
            severity,
            error_code,
            message: message.into(),
            raw_block: raw_block.into(),
        }
    }
}

/// Slices raw terminal streams into structured diagnostic records (`L92.A.2`).
#[derive(Debug, Default)]
pub struct TerminalTracebackSlicer;

impl TerminalTracebackSlicer {
    /// Slices all supported compiler errors and runtime tracebacks from text.
    #[must_use]
    pub fn slice(output: &str) -> Vec<DiagnosticSlice> {
        let mut results = Vec::new();
        results.extend(crate::rust_diagnostics::parse_cargo_json_to_terminal_slices(output));
        results.extend(Self::extract_rust(output));
        results.extend(Self::extract_python(output));
        results.extend(Self::extract_gcc_clang(output));
        results
    }

    /// Extracts Rust `error[E...]` and `warning:` diagnostic spans.
    #[must_use]
    pub fn extract_rust(output: &str) -> Vec<DiagnosticSlice> {
        let lines: Vec<&str> = output.lines().collect();
        let mut slices = Vec::new();
        let mut idx = 0;

        while let Some(&line) = lines.get(idx) {
            let trimmed = line.trim();

            let is_error = trimmed.starts_with("error[") || trimmed.starts_with("error:");
            let is_warning = trimmed.starts_with("warning:");

            if is_error || is_warning {
                let severity = if is_error {
                    DiagnosticSeverity::Error
                } else {
                    DiagnosticSeverity::Warning
                };

                let error_code = if let Some(bracket_start) = trimmed.find('[')
                    && let Some(bracket_end) = trimmed.find(']')
                    && let Some(code_str) = trimmed.get(bracket_start + 1..bracket_end)
                {
                    Some(code_str.to_owned())
                } else {
                    None
                };

                let message = trimmed
                    .find(':')
                    .and_then(|colon_pos| trimmed.get(colon_pos + 1..))
                    .map_or_else(|| trimmed.to_owned(), |s| s.trim().to_owned());

                let mut file_path = None;
                let mut line_num = None;
                let mut col_num = None;
                let mut block_lines = vec![line];

                let mut sub_idx = idx + 1;
                while let Some(&sub_line) = lines.get(sub_idx) {
                    let sub_trimmed = sub_line.trim();

                    if sub_trimmed.starts_with("error[")
                        || sub_trimmed.starts_with("error:")
                        || sub_trimmed.starts_with("warning:")
                    {
                        break;
                    }

                    if let Some(path_spec) = sub_trimmed.strip_prefix("--> ") {
                        let parts: Vec<&str> = path_spec.trim().split(':').collect();
                        if let [p0, p1, p2, ..] = parts.as_slice() {
                            file_path = Some((*p0).to_owned());
                            line_num = match p1.parse::<usize>() {
                                Ok(n) => Some(n),
                                Err(err) => {
                                    tracing::debug!(error = %err, p1, "Failed to parse diagnostic line number");
                                    None
                                }
                            };
                            col_num = match p2.parse::<usize>() {
                                Ok(n) => Some(n),
                                Err(err) => {
                                    tracing::debug!(error = %err, p2, "Failed to parse diagnostic column number");
                                    None
                                }
                            };
                        } else if let [p0, p1] = parts.as_slice() {
                            file_path = Some((*p0).to_owned());
                            line_num = match p1.parse::<usize>() {
                                Ok(n) => Some(n),
                                Err(err) => {
                                    tracing::debug!(error = %err, p1, "Failed to parse diagnostic line number");
                                    None
                                }
                            };
                        }
                    }

                    block_lines.push(sub_line);
                    if sub_trimmed.is_empty() && sub_idx > idx + 2 {
                        sub_idx += 1;
                        break;
                    }
                    sub_idx += 1;
                }

                slices.push(DiagnosticSlice::new(
                    file_path,
                    line_num,
                    col_num,
                    severity,
                    error_code,
                    message,
                    block_lines.join("\n"),
                ));
                idx = sub_idx;
            } else {
                idx += 1;
            }
        }
        slices
    }

    /// Extracts Python traceback blocks (`Traceback (most recent call last)`).
    #[must_use]
    pub fn extract_python(output: &str) -> Vec<DiagnosticSlice> {
        let lines: Vec<&str> = output.lines().collect();
        let mut slices = Vec::new();
        let mut idx = 0;

        while let Some(&line) = lines.get(idx) {
            if line
                .trim()
                .starts_with("Traceback (most recent call last):")
            {
                let mut block_lines = vec![line];
                let mut last_file = None;
                let mut last_line = None;
                let mut exc_code = None;
                let mut exc_message = String::new();

                let mut sub_idx = idx + 1;
                while let Some(&sub_line) = lines.get(sub_idx) {
                    let trimmed = sub_line.trim();
                    block_lines.push(sub_line);

                    if let Some(after_file) = trimmed.strip_prefix("File \"") {
                        if let Some(quote_end) = after_file.find('"')
                            && let Some(file_str) = after_file.get(..quote_end)
                        {
                            last_file = Some(file_str.to_owned());
                        }
                        if let Some(line_pos) = trimmed.find(", line ")
                            && let Some(after_line) = trimmed.get(line_pos + 7..)
                        {
                            let num_str: String = after_line
                                .chars()
                                .take_while(char::is_ascii_digit)
                                .collect();
                            last_line = match num_str.parse::<usize>() {
                                Ok(line) => Some(line),
                                Err(parse_err) => {
                                    tracing::trace!(error = %parse_err, "Failed to parse Python traceback line number");
                                    None
                                }
                            };
                        }
                    } else if !trimmed.is_empty()
                        && !sub_line.starts_with(' ')
                        && !sub_line.starts_with('\t')
                        && !trimmed.starts_with("Traceback (")
                    {
                        // Exception line (e.g. ValueError: invalid literal...)
                        if let Some(colon_pos) = trimmed.find(':') {
                            exc_code = trimmed.get(..colon_pos).map(|s| s.trim().to_owned());
                            if let Some(msg_part) = trimmed.get(colon_pos + 1..) {
                                msg_part.trim().clone_into(&mut exc_message);
                            }
                        } else {
                            exc_code = Some(trimmed.to_owned());
                        }
                        sub_idx += 1;
                        break;
                    }
                    sub_idx += 1;
                }

                let message = if exc_message.is_empty() {
                    exc_code
                        .clone()
                        .unwrap_or_else(|| "Python Exception".to_owned())
                } else {
                    exc_message
                };

                slices.push(DiagnosticSlice::new(
                    last_file,
                    last_line,
                    None,
                    DiagnosticSeverity::Error,
                    exc_code,
                    message,
                    block_lines.join("\n"),
                ));
                idx = sub_idx;
            } else {
                idx += 1;
            }
        }
        slices
    }

    /// Extracts GCC / Clang / Dart style errors (`file:line:col: error: ...`).
    #[must_use]
    pub fn extract_gcc_clang(output: &str) -> Vec<DiagnosticSlice> {
        let lines: Vec<&str> = output.lines().collect();
        let mut slices = Vec::new();
        let mut idx = 0;

        while let Some(&line) = lines.get(idx) {
            let trimmed = line.trim();

            if let Some((path, line_num, col_num, sev, msg)) = parse_compiler_colon_line(trimmed) {
                let mut block_lines = vec![line];
                let mut sub_idx = idx + 1;

                while let Some(&next_line) = lines.get(sub_idx) {
                    let next_trimmed = next_line.trim();

                    if parse_compiler_colon_line(next_trimmed).is_some()
                        || next_trimmed.starts_with("error[")
                        || next_trimmed.starts_with("Traceback (")
                    {
                        break;
                    }

                    if next_trimmed.is_empty() {
                        sub_idx += 1;
                        break;
                    }

                    block_lines.push(next_line);
                    sub_idx += 1;
                }

                slices.push(DiagnosticSlice::new(
                    Some(path),
                    Some(line_num),
                    col_num,
                    sev,
                    None,
                    msg,
                    block_lines.join("\n"),
                ));
                idx = sub_idx;
            } else {
                idx += 1;
            }
        }
        slices
    }
}

fn parse_compiler_colon_line(
    line: &str,
) -> Option<(String, usize, Option<usize>, DiagnosticSeverity, String)> {
    let parts: Vec<&str> = line.splitn(5, ':').collect();
    let [p0, p1, p2, _p3, ..] = parts.as_slice() else {
        return None;
    };

    let file_path = p0.trim();
    if file_path.is_empty() || file_path.contains(' ') {
        return None;
    }

    let Ok(line_num) = p1.trim().parse::<usize>() else {
        return None;
    };

    let (col_num, tag_idx) = match p2.trim().parse::<usize>() {
        Ok(col) => (Some(col), 3),
        Err(parse_err) => {
            tracing::trace!(error = %parse_err, "Part 2 is not column number");
            (None, 2)
        }
    };

    let tag = parts.get(tag_idx)?.trim();
    let severity = if tag.eq_ignore_ascii_case("error")
        || tag.eq_ignore_ascii_case("fatal error")
        || tag.eq_ignore_ascii_case("Error")
    {
        DiagnosticSeverity::Error
    } else if tag.eq_ignore_ascii_case("warning") || tag.eq_ignore_ascii_case("Warning") {
        DiagnosticSeverity::Warning
    } else if tag.eq_ignore_ascii_case("note") || tag.eq_ignore_ascii_case("Note") {
        DiagnosticSeverity::Note
    } else {
        return None;
    };

    let msg = parts
        .get(tag_idx + 1..)
        .map_or_else(String::new, |s| s.join(":").trim().to_owned());

    Some((file_path.to_owned(), line_num, col_num, severity, msg))
}
