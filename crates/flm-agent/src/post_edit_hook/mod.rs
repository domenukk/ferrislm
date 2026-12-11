//! Closed-loop post-edit auto-formatter and LSP diagnostics pipeline (`L130.A.1`).
//!
//! Runs after every mutating file tool (`edit_file`, `file_write` / `write_file`,
//! `apply_patch`, and `multiedit`):
//! 1. Invokes the language formatter configured for the modified file extension
//!    (`rustfmt`, `dart format`, `prettier`, `ruff format`, `gofmt`, `clang-format`,
//!    or an in-process fallback/custom formatter).
//! 2. Re-hashes the on-disk file and updates [`crate::tools::fs::FileAccessLedger`]
//!    so subsequent edits with `expected_sha256` or stale-read checks never fail due
//!    to formatter whitespace normalization.
//! 3. Queries [`LspDiagnosticsTool`] (up to [`MAX_DIAGNOSTIC_PROJECT_FILES`] files)
//!    and appends `<diagnostics file="...">ERROR [line:col] ...</diagnostics>` to
//!    the returned tool output when syntax or type errors exist.

mod delimiter_scanner;
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
    process::Command,
    sync::{Arc, RwLock},
};

use delimiter_scanner::check_balanced_delimiters;
#[cfg(feature = "tool-webview")]
use delimiter_scanner::extract_line_col_from_ts_error;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    permission::Permission,
    tool::{Tool, ToolError, ToolSpec},
    tools::fs::{FileWriteKind, FsSandbox, compute_sha256_hex, read_file_mode},
    types::ToolName,
};

/// Maximum number of affected project files included in a single post-edit `<diagnostics>` block (`L130.A.1`).
pub const MAX_DIAGNOSTIC_PROJECT_FILES: usize = 5;

/// Wire name for the built-in LSP and syntax diagnostics tool (`L130.A.1`).
pub const TOOL_NAME_LSP_DIAGNOSTICS: &str = "lsp_diagnostics";

const EXT_RS: &str = "rs";
const EXT_DART: &str = "dart";
const EXT_JS: &str = "js";
const EXT_JSX: &str = "jsx";
const EXT_MJS: &str = "mjs";
const EXT_CJS: &str = "cjs";
const EXT_TS: &str = "ts";
const EXT_TSX: &str = "tsx";
const EXT_MTS: &str = "mts";
const EXT_CTS: &str = "cts";
const EXT_JSON: &str = "json";
const EXT_CSS: &str = "css";
const EXT_HTML: &str = "html";
const EXT_YAML: &str = "yaml";
const EXT_YML: &str = "yml";
const EXT_PY: &str = "py";
const EXT_PYI: &str = "pyi";
const EXT_GO: &str = "go";
const EXT_C: &str = "c";
const EXT_CC: &str = "cc";
const EXT_CPP: &str = "cpp";
const EXT_CXX: &str = "cxx";
const EXT_H: &str = "h";
const EXT_HPP: &str = "hpp";

const BIN_RUSTFMT: &str = "rustfmt";
const FLAG_RUST_EDITION: &str = "--edition";
const RUST_EDITION_2024: &str = "2024";
const BIN_DART: &str = "dart";
const DISPLAY_DART_FORMAT: &str = "dart format";
const SUBCMD_FORMAT: &str = "format";
const BIN_PRETTIER: &str = "prettier";
const FLAG_PRETTIER_WRITE: &str = "--write";
const BIN_RUFF: &str = "ruff";
const DISPLAY_RUFF_FORMAT: &str = "ruff format";
const BIN_GOFMT: &str = "gofmt";
const FLAG_GOFMT_WRITE: &str = "-w";
const BIN_CLANG_FORMAT: &str = "clang-format";
const FLAG_CLANG_FORMAT_INPLACE: &str = "-i";
const FORMATTER_NAME_CUSTOM: &str = "custom";

const SEV_STR_ERROR: &str = "ERROR";
const SEV_STR_WARN: &str = "WARN";
const SEV_STR_INFO: &str = "INFO";
const SEV_STR_HINT: &str = "HINT";

const TAG_DIAGNOSTICS_OPEN_PREFIX: &str = "<diagnostics file=\"";
const TAG_DIAGNOSTICS_OPEN_SUFFIX: &str = "\">\n";
const TAG_DIAGNOSTICS_CLOSE: &str = "</diagnostics>";
const TAG_DIAGNOSTICS_SEARCH_PREFIX: &str = "<diagnostics ";

const CODE_JSON_SYNTAX: &str = "json-syntax";
const CODE_SYNTAX_DELIMITER: &str = "syntax-delimiter";
const CODE_SYNTAX_UNCLOSED: &str = "syntax-unclosed";

const KEY_SHA256: &str = "sha256";
const KEY_LEDGER_SEQ: &str = "ledger_seq";
const KEY_BYTES_WRITTEN: &str = "bytes_written";
const KEY_FORMATTER_RAN: &str = "formatter_ran";
const KEY_FORMATTED: &str = "formatted";
const KEY_FORMATTER: &str = "formatter";
const KEY_DIAGNOSTICS: &str = "diagnostics";
const KEY_DIAGNOSTICS_XML: &str = "diagnostics_xml";
const KEY_UNIFIED_DIFF: &str = "unified_diff";
const INDENT_FOUR_SPACES: &str = "    ";
const DIFF_PLUS_HEADER: &str = "+++";
const DIFF_MINUS_HEADER: &str = "---";

/// Supported language formatters invoked automatically by [`PostEditPipeline`] (`L130.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageFormatterKind {
    /// Rust source formatter (`rustfmt --edition 2024 <path>`).
    Rustfmt,
    /// Dart source formatter (`dart format <path>`).
    DartFormat,
    /// Prettier formatter (`prettier --write <path>`).
    Prettier,
    /// Ruff Python formatter (`ruff format <path>`).
    RuffFormat,
    /// Go source formatter (`gofmt -w <path>`).
    Gofmt,
    /// C/C++ source formatter (`clang-format -i <path>`).
    ClangFormat,
    /// Custom command formatter.
    Custom {
        /// Executable name or path.
        program: String,
        /// Arguments passed before the target file path.
        args: Vec<String>,
    },
}

impl LanguageFormatterKind {
    /// Detects the canonical [`LanguageFormatterKind`] from a file extension.
    #[must_use]
    pub fn for_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            EXT_RS => Some(Self::Rustfmt),
            EXT_DART => Some(Self::DartFormat),
            EXT_JS | EXT_JSX | EXT_MJS | EXT_CJS | EXT_TS | EXT_TSX | EXT_MTS | EXT_CTS
            | EXT_JSON | EXT_CSS | EXT_HTML | EXT_YAML | EXT_YML => Some(Self::Prettier),
            EXT_PY | EXT_PYI => Some(Self::RuffFormat),
            EXT_GO => Some(Self::Gofmt),
            EXT_C | EXT_CC | EXT_CPP | EXT_CXX | EXT_H | EXT_HPP => Some(Self::ClangFormat),
            _ => None,
        }
    }

    /// Human-readable name of the formatter.
    #[must_use]
    pub const fn display_name(&self) -> &str {
        match self {
            Self::Rustfmt => BIN_RUSTFMT,
            Self::DartFormat => DISPLAY_DART_FORMAT,
            Self::Prettier => BIN_PRETTIER,
            Self::RuffFormat => DISPLAY_RUFF_FORMAT,
            Self::Gofmt => BIN_GOFMT,
            Self::ClangFormat => BIN_CLANG_FORMAT,
            Self::Custom { program, .. } => program.as_str(),
        }
    }

    /// Returns `(program, args)` to execute for `file_path`.
    #[must_use]
    pub fn command_and_args(&self, file_path: &Path) -> (String, Vec<String>) {
        let file_str = file_path.to_string_lossy().into_owned();
        match self {
            Self::Rustfmt => (
                BIN_RUSTFMT.to_owned(),
                vec![
                    FLAG_RUST_EDITION.to_owned(),
                    RUST_EDITION_2024.to_owned(),
                    file_str,
                ],
            ),
            Self::DartFormat => (
                BIN_DART.to_owned(),
                vec![SUBCMD_FORMAT.to_owned(), file_str],
            ),
            Self::Prettier => (
                BIN_PRETTIER.to_owned(),
                vec![FLAG_PRETTIER_WRITE.to_owned(), file_str],
            ),
            Self::RuffFormat => (
                BIN_RUFF.to_owned(),
                vec![SUBCMD_FORMAT.to_owned(), file_str],
            ),
            Self::Gofmt => (
                BIN_GOFMT.to_owned(),
                vec![FLAG_GOFMT_WRITE.to_owned(), file_str],
            ),
            Self::ClangFormat => (
                BIN_CLANG_FORMAT.to_owned(),
                vec![FLAG_CLANG_FORMAT_INPLACE.to_owned(), file_str],
            ),
            Self::Custom { program, args } => {
                let mut full_args = args.clone();
                full_args.push(file_str);
                (program.clone(), full_args)
            }
        }
    }
}

/// Severity level of an LSP or compiler diagnostic (`L130.A.1`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "UPPERCASE")]
pub enum DiagnosticSeverity {
    /// Compilation or syntax error (`ERROR`).
    Error,
    /// Compiler or linter warning (`WARN`).
    Warning,
    /// Informational diagnostic (`INFO`).
    Information,
    /// Style or refactoring hint (`HINT`).
    Hint,
}

impl DiagnosticSeverity {
    /// Returns the canonical uppercase label rendered in `<diagnostics>` blocks.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => SEV_STR_ERROR,
            Self::Warning => SEV_STR_WARN,
            Self::Information => SEV_STR_INFO,
            Self::Hint => SEV_STR_HINT,
        }
    }
}

impl std::fmt::Display for DiagnosticSeverity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Single structured diagnostic entry associated with a file and 1-based `[line:col]` position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct FileDiagnostic {
    /// Relative workspace path of the file containing the diagnostic.
    pub file: String,
    /// 1-based line number.
    pub line: usize,
    /// 1-based column number.
    pub column: usize,
    /// Diagnostic severity (`ERROR`, `WARN`, `INFO`, `HINT`).
    pub severity: DiagnosticSeverity,
    /// Human-readable diagnostic message.
    pub message: String,
    /// Optional compiler/LSP diagnostic code (e.g. `"E0308"`, `"syntax"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl FileDiagnostic {
    /// Renders a single diagnostic line in canonical format `ERROR [line:col] message`.
    #[must_use]
    pub fn format_line(&self) -> String {
        let line = self.line.max(1);
        let col = self.column.max(1);
        match &self.code {
            Some(code) if !code.is_empty() => {
                format!("{} [{line}:{col}] ({code}) {}", self.severity, self.message)
            }
            _ => format!("{} [{line}:{col}] {}", self.severity, self.message),
        }
    }
}

/// Renders a slice of [`FileDiagnostic`]s into `<diagnostics file="...">...</diagnostics>` blocks,
/// capped at [`MAX_DIAGNOSTIC_PROJECT_FILES`] distinct files (`L130.A.1`).
#[must_use]
pub fn render_diagnostics_xml(diagnostics: &[FileDiagnostic]) -> Option<String> {
    if diagnostics.is_empty() {
        return None;
    }
    let mut grouped: BTreeMap<&str, Vec<&FileDiagnostic>> = BTreeMap::new();
    for diag in diagnostics {
        grouped.entry(diag.file.as_str()).or_default().push(diag);
    }

    let mut out = String::new();
    for (idx, (file, items)) in grouped.into_iter().enumerate() {
        if idx >= MAX_DIAGNOSTIC_PROJECT_FILES {
            break;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(TAG_DIAGNOSTICS_OPEN_PREFIX);
        out.push_str(file);
        out.push_str(TAG_DIAGNOSTICS_OPEN_SUFFIX);
        for item in items {
            out.push_str(&item.format_line());
            out.push('\n');
        }
        out.push_str(TAG_DIAGNOSTICS_CLOSE);
    }
    Some(out)
}

/// Summary of the post-edit auto-formatter step (`L130.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostEditFormatOutcome {
    /// Whether a formatter was invoked for the file extension.
    pub formatter_ran: bool,
    /// Name of the formatter executed, if any.
    pub formatter_name: Option<String>,
    /// Whether formatting changed the on-disk byte contents of the file.
    pub content_modified_by_formatter: bool,
    /// Final on-disk SHA-256 hex digest recorded in [`crate::tools::fs::FileAccessLedger`].
    pub updated_sha256: String,
    /// Latest sequence number in [`crate::tools::fs::FileAccessLedger`].
    pub updated_ledger_seq: u64,
    /// Byte length of the file after formatting.
    pub bytes_after_format: usize,
}

/// Complete result returned by [`PostEditPipeline::execute_post_edit`] (`L130.A.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostEditOutcome {
    /// Relative workspace path of the edited file.
    pub path: String,
    /// Auto-formatter execution and ledger SHA-256 synchronization outcome.
    pub format: PostEditFormatOutcome,
    /// Collected compiler/syntax/LSP diagnostics (empty when clean).
    pub diagnostics: Vec<FileDiagnostic>,
    /// Rendered `<diagnostics file="...">...</diagnostics>` block when `diagnostics` is non-empty.
    pub diagnostics_xml: Option<String>,
}

/// Arguments for [`LspDiagnosticsTool`] (`lsp_diagnostics`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct LspDiagnosticsArgs {
    /// Optional workspace-relative file path to inspect; if omitted, checks recently modified workspace files.
    #[serde(default)]
    pub path: Option<String>,
    /// Optional maximum number of project files to include (defaults to [`MAX_DIAGNOSTIC_PROJECT_FILES`]).
    #[serde(default)]
    pub max_files: Option<usize>,
}

/// Built-in LSP and structural syntax diagnostics tool (`lsp_diagnostics`, `L130.A.1`).
#[derive(Clone)]
pub struct LspDiagnosticsTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
    injected_diagnostics: Arc<RwLock<HashMap<String, Vec<FileDiagnostic>>>>,
}

impl std::fmt::Debug for LspDiagnosticsTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LspDiagnosticsTool")
            .field("name", &self.spec.name)
            .finish_non_exhaustive()
    }
}

impl LspDiagnosticsTool {
    /// Creates a new [`LspDiagnosticsTool`] bound to `sandbox`.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_lsp_diagnostics_description(),
        )
        .with_idempotent(true);
        Self {
            spec,
            sandbox,
            injected_diagnostics: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Injects or overrides LSP diagnostics for `raw_path` (used by IDE/LSP bridges and integration tests).
    pub fn set_file_diagnostics(
        &self,
        raw_path: impl Into<String>,
        diagnostics: Vec<FileDiagnostic>,
    ) {
        let mut guard = self
            .injected_diagnostics
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(raw_path.into(), diagnostics);
    }

    /// Clears all injected diagnostics.
    pub fn clear_injected_diagnostics(&self) {
        let mut guard = self
            .injected_diagnostics
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }

    /// Parses and ingests `cargo check --message-format=json` or `rustc --error-format=json`
    /// compiler diagnostics into this tool's workspace diagnostic map, returning the number of
    /// diagnostics ingested.
    pub fn ingest_cargo_json_diagnostics(&self, json_output: &str) -> usize {
        let parsed = crate::rust_diagnostics::parse_cargo_json_diagnostics(json_output);
        let count = parsed.len();
        if count == 0 {
            return 0;
        }
        let mut guard = self
            .injected_diagnostics
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for diag in parsed {
            guard.entry(diag.file.clone()).or_default().push(diag);
        }
        count
    }

    /// Collects diagnostics for `raw_path` (`resolved_path`) plus up to [`MAX_DIAGNOSTIC_PROJECT_FILES`]
    /// workspace files that have pending diagnostics.
    #[must_use]
    pub fn collect_diagnostics(&self, raw_path: &str, resolved_path: &Path) -> Vec<FileDiagnostic> {
        let mut results = Vec::new();
        let mut seen_files = Vec::new();

        {
            let guard = self
                .injected_diagnostics
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(injected) = guard.get(raw_path) {
                results.extend(injected.iter().cloned());
                seen_files.push(raw_path.to_owned());
            }
            for (file, diags) in guard.iter() {
                if seen_files.len() >= MAX_DIAGNOSTIC_PROJECT_FILES {
                    break;
                }
                if file != raw_path && !diags.is_empty() {
                    seen_files.push(file.clone());
                    results.extend(diags.iter().cloned());
                }
            }
        }

        let syntax_diags = analyze_file_syntax_diagnostics(raw_path, resolved_path);
        for diag in syntax_diags {
            if !results.iter().any(|existing| {
                existing.file == diag.file
                    && existing.line == diag.line
                    && existing.message == diag.message
            }) {
                results.push(diag);
            }
        }

        results
    }
}

crate::impl_stateful_llm_tool!(
    LspDiagnosticsTool,
    LspDiagnosticsArgs,
    TOOL_NAME_LSP_DIAGNOSTICS,
    "Tool description rendered via md-tmpl.",
    crate::prompts::render_tool_lsp_diagnostics_description
);

impl Tool for LspDiagnosticsTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let parsed =
            LspDiagnosticsArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("invalid lsp_diagnostics arguments: {err}"),
            })?;
        let mut diagnostics = Vec::new();
        if let Some(raw_path) = parsed.path.as_deref() {
            let resolved = self.sandbox.resolve_read_path(self.name(), raw_path)?;
            diagnostics.extend(self.collect_diagnostics(raw_path, &resolved));
        } else {
            let guard = self
                .injected_diagnostics
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for (idx, diags) in guard.values().enumerate() {
                if idx >= parsed.max_files.unwrap_or(MAX_DIAGNOSTIC_PROJECT_FILES) {
                    break;
                }
                diagnostics.extend(diags.iter().cloned());
            }
        }
        let count = diagnostics.len();
        let xml = render_diagnostics_xml(&diagnostics);
        serde_json::to_value(FileDiagnosticsToolOutput {
            diagnostics,
            diagnostics_xml: xml,
            count,
        })
        .map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing FileDiagnosticsToolOutput: {err}"),
        })
    }
}

/// Strongly-typed output returned by the file diagnostics tool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FileDiagnosticsToolOutput {
    /// Collected syntax/type diagnostics.
    pub diagnostics: Vec<FileDiagnostic>,
    /// XML-formatted diagnostics block.
    pub diagnostics_xml: Option<String>,
    /// Total diagnostic count.
    pub count: usize,
}

/// Structural and compiler-backed syntax/type diagnostic analyzer for edited files.
#[must_use]
pub fn analyze_file_syntax_diagnostics(
    raw_path: &str,
    resolved_path: &Path,
) -> Vec<FileDiagnostic> {
    let content = match fs::read_to_string(resolved_path) {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(error = %err, path = %resolved_path.display(), "Skipping syntax diagnostics for unreadable file");
            return Vec::new();
        }
    };
    let ext = resolved_path
        .extension()
        .and_then(|e| e.to_str())
        .map_or_else(String::new, str::to_ascii_lowercase);

    let mut diags = Vec::new();
    if ext == EXT_JSON {
        if let Err(err) = serde_json::from_str::<serde_json::Value>(&content) {
            diags.push(FileDiagnostic {
                file: raw_path.to_owned(),
                line: err.line().max(1),
                column: err.column().max(1),
                severity: DiagnosticSeverity::Error,
                message: format!("invalid JSON syntax: {err}"),
                code: Some(CODE_JSON_SYNTAX.to_owned()),
            });
        }
        return diags;
    }

    if ext == EXT_RS {
        return crate::rust_diagnostics::analyze_rust_source_diagnostics(raw_path, &content);
    }

    #[cfg(feature = "tool-webview")]
    if matches!(
        ext.as_str(),
        EXT_TS | EXT_TSX | EXT_MTS | EXT_CTS | EXT_JS | EXT_JSX | EXT_MJS | EXT_CJS
    ) {
        if let Err(err_msg) =
            crate::tools::webview_server::transpile_typescript_source(&content, Path::new(raw_path))
        {
            let (line, column) = extract_line_col_from_ts_error(&content, &err_msg);
            diags.push(FileDiagnostic {
                file: raw_path.to_owned(),
                line,
                column,
                severity: DiagnosticSeverity::Error,
                message: err_msg,
                code: Some(CODE_SYNTAX_DELIMITER.to_owned()),
            });
        }
        return diags;
    }

    if matches!(
        ext.as_str(),
        EXT_DART
            | EXT_GO
            | EXT_C
            | EXT_CC
            | EXT_CPP
            | EXT_CXX
            | EXT_H
            | EXT_HPP
            | EXT_TS
            | EXT_TSX
            | EXT_MTS
            | EXT_CTS
            | EXT_JS
            | EXT_JSX
            | EXT_MJS
            | EXT_CJS
    ) {
        diags.extend(check_balanced_delimiters(raw_path, &content, ext.as_str()));
    }

    diags
}

/// Custom formatter callback signature for deterministic testing or in-process formatting.
pub type CustomFormatterFn = Arc<dyn Fn(&Path, &str) -> Option<String> + Send + Sync>;

/// Closed-loop post-edit auto-formatter and LSP diagnostics pipeline (`L130.A.1`).
#[derive(Clone)]
pub struct PostEditPipeline {
    sandbox: FsSandbox,
    lsp_tool: Arc<LspDiagnosticsTool>,
    auto_format_enabled: bool,
    custom_formatter: Option<CustomFormatterFn>,
}

impl std::fmt::Debug for PostEditPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PostEditPipeline")
            .field("auto_format_enabled", &self.auto_format_enabled)
            .finish_non_exhaustive()
    }
}

impl PostEditPipeline {
    /// Creates a new [`PostEditPipeline`] bound to `sandbox` with a fresh [`LspDiagnosticsTool`].
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let lsp_tool = Arc::new(LspDiagnosticsTool::new(sandbox.clone()));
        Self {
            sandbox,
            lsp_tool,
            auto_format_enabled: true,
            custom_formatter: None,
        }
    }

    /// Attaches a shared [`LspDiagnosticsTool`] to this pipeline.
    #[must_use]
    pub fn with_lsp_tool(mut self, lsp_tool: Arc<LspDiagnosticsTool>) -> Self {
        self.lsp_tool = lsp_tool;
        self
    }

    /// Returns a reference to the attached [`LspDiagnosticsTool`].
    #[must_use]
    pub const fn lsp_tool(&self) -> &Arc<LspDiagnosticsTool> {
        &self.lsp_tool
    }

    /// Returns a clone of the underlying [`FsSandbox`].
    #[must_use]
    pub fn sandbox_clone(&self) -> FsSandbox {
        self.sandbox.clone()
    }

    /// Enables or disables automatic language formatting.
    #[must_use]
    pub const fn with_auto_format(mut self, enabled: bool) -> Self {
        self.auto_format_enabled = enabled;
        self
    }

    /// Attaches a custom in-process formatter function (`(path, content) -> Option<formatted_content>`).
    #[must_use]
    pub fn with_custom_formatter(mut self, formatter: CustomFormatterFn) -> Self {
        self.custom_formatter = Some(formatter);
        self
    }

    /// Runs the closed-loop post-edit pipeline on `resolved_path`.
    ///
    /// Pipeline steps:
    /// 1. Runs the language formatter (or custom/built-in formatter).
    /// 2. Updates [`crate::tools::fs::FileAccessLedger`] with the post-format SHA-256.
    /// 3. Queries [`LspDiagnosticsTool`] and renders `<diagnostics file="...">...</diagnostics>`.
    ///
    /// # Errors
    /// Returns [`ToolError`] if reading or updating the edited file on disk fails.
    pub fn execute_post_edit(
        &self,
        raw_path: &str,
        resolved_path: &Path,
        tool_name: &str,
    ) -> Result<PostEditOutcome, ToolError> {
        let pre_format_bytes =
            fs::read(resolved_path).map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(tool_name),
                message: format!("post-edit pipeline failed reading '{raw_path}': {err}"),
            })?;

        let mut formatter_ran = false;
        let mut formatter_name: Option<String> = None;

        if self.auto_format_enabled {
            if let Some(custom) = &self.custom_formatter {
                match std::str::from_utf8(&pre_format_bytes) {
                    Ok(text) => {
                        if let Some(formatted) = custom(resolved_path, text) {
                            formatter_ran = true;
                            formatter_name = Some(FORMATTER_NAME_CUSTOM.to_owned());
                            if formatted.as_bytes() != pre_format_bytes.as_slice()
                                && let Err(err) = fs::write(resolved_path, formatted.as_bytes())
                            {
                                tracing::warn!(error = %err, path = %raw_path, "Failed writing custom-formatted file");
                            }
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, path = %raw_path, "Skipping custom formatter for non-UTF-8 file");
                    }
                }
            } else if let Some(kind) = LanguageFormatterKind::for_path(resolved_path) {
                formatter_name = Some(kind.display_name().to_owned());
                formatter_ran = run_language_formatter(&kind, resolved_path);
            }
        }

        let post_format_bytes =
            fs::read(resolved_path).map_err(|err| ToolError::ExecutionFailed {
                name: ToolName::new(tool_name),
                message: format!("post-edit pipeline failed re-reading '{raw_path}': {err}"),
            })?;

        let content_modified_by_formatter = post_format_bytes != pre_format_bytes;
        let updated_sha256 = compute_sha256_hex(&post_format_bytes);

        let updated_ledger_seq = if content_modified_by_formatter {
            let mode = read_file_mode(resolved_path);
            let actor = self.sandbox.effective_actor(tool_name);
            let pre_str = std::str::from_utf8(&pre_format_bytes).unwrap_or("");
            let post_str = std::str::from_utf8(&post_format_bytes).unwrap_or("");
            let diff = flm_config::compute_unified_diff(raw_path, pre_str, post_str);
            let added = diff
                .lines()
                .filter(|l| l.starts_with('+') && !l.starts_with(DIFF_PLUS_HEADER))
                .count();
            let removed = diff
                .lines()
                .filter(|l| l.starts_with('-') && !l.starts_with(DIFF_MINUS_HEADER))
                .count();
            let active_cwd = self.sandbox.workspace_context().cwd_relative();
            let ledger_path = if active_cwd.as_str().is_empty() || active_cwd.as_str() == "." {
                raw_path.to_owned()
            } else {
                resolved_path.strip_prefix(self.sandbox.root()).map_or_else(
                    |_err| raw_path.to_owned(),
                    |rel| rel.to_string_lossy().replace('\\', "/"),
                )
            };
            let event = self.sandbox.ledger().record_write(
                &ledger_path,
                FileWriteKind::Edit,
                (Some(&pre_format_bytes), &post_format_bytes),
                (added, removed),
                mode,
                actor,
            );
            event.seq
        } else {
            0
        };

        let diagnostics = self.lsp_tool.collect_diagnostics(raw_path, resolved_path);
        let diagnostics_xml = render_diagnostics_xml(&diagnostics);

        Ok(PostEditOutcome {
            path: raw_path.to_owned(),
            format: PostEditFormatOutcome {
                formatter_ran,
                formatter_name,
                content_modified_by_formatter,
                updated_sha256,
                updated_ledger_seq,
                bytes_after_format: post_format_bytes.len(),
            },
            diagnostics,
            diagnostics_xml,
        })
    }

    /// Augments a serialized tool JSON output with [`PostEditOutcome`] fields.
    ///
    /// Appends `sha256`, `ledger_seq`, `bytes_written`, `formatted`, `diagnostics`,
    /// `diagnostics_xml`, and `<diagnostics file="...">` to diff/output.
    #[must_use]
    pub fn augment_tool_output(
        &self,
        mut output: serde_json::Value,
        outcome: &PostEditOutcome,
    ) -> serde_json::Value {
        if let Some(obj) = output.as_object_mut() {
            obj.insert(
                KEY_SHA256.to_owned(),
                serde_json::Value::String(outcome.format.updated_sha256.clone()),
            );
            if outcome.format.updated_ledger_seq > 0 {
                obj.insert(
                    KEY_LEDGER_SEQ.to_owned(),
                    serde_json::Value::from(outcome.format.updated_ledger_seq),
                );
            }
            obj.insert(
                KEY_BYTES_WRITTEN.to_owned(),
                serde_json::Value::from(outcome.format.bytes_after_format),
            );
            obj.insert(
                KEY_FORMATTER_RAN.to_owned(),
                serde_json::Value::Bool(outcome.format.formatter_ran),
            );
            obj.insert(
                KEY_FORMATTED.to_owned(),
                serde_json::Value::Bool(outcome.format.content_modified_by_formatter),
            );
            if let Some(name) = &outcome.format.formatter_name {
                obj.insert(
                    KEY_FORMATTER.to_owned(),
                    serde_json::Value::String(name.clone()),
                );
            }
            if let Some(xml) = &outcome.diagnostics_xml {
                let diag_val = match serde_json::to_value(&outcome.diagnostics) {
                    Ok(v) => v,
                    Err(err) => {
                        tracing::warn!(error = %err, "Failed serializing post-edit diagnostics");
                        serde_json::Value::Null
                    }
                };
                obj.insert(KEY_DIAGNOSTICS.to_owned(), diag_val);
                obj.insert(
                    KEY_DIAGNOSTICS_XML.to_owned(),
                    serde_json::Value::String(xml.clone()),
                );
                let existing_diff = obj
                    .get(KEY_UNIFIED_DIFF)
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                if !existing_diff.contains(TAG_DIAGNOSTICS_SEARCH_PREFIX) {
                    let combined = if existing_diff.is_empty() {
                        xml.clone()
                    } else {
                        format!("{existing_diff}\n{xml}")
                    };
                    obj.insert(
                        KEY_UNIFIED_DIFF.to_owned(),
                        serde_json::Value::String(combined),
                    );
                }
            }
        }
        output
    }
}

fn run_language_formatter(kind: &LanguageFormatterKind, file_path: &Path) -> bool {
    let trusted = file_path.parent().is_some_and(|dir| {
        flm_config::WorkspaceTrustStore::load_default().is_workdir_and_root_trusted(dir)
    });
    if !trusted {
        match kind {
            LanguageFormatterKind::Custom { program, .. } => {
                tracing::warn!(
                    program = %program,
                    path = %file_path.display(),
                    "Refusing custom post-edit formatter in untrusted workspace"
                );
                return false;
            }
            LanguageFormatterKind::Rustfmt => {
                return fallback_rust_format_file(file_path);
            }
            LanguageFormatterKind::DartFormat => {
                tracing::debug!(
                    path = %file_path.display(),
                    "Skipping external dart format in untrusted workspace"
                );
                return false;
            }
            LanguageFormatterKind::Prettier
            | LanguageFormatterKind::RuffFormat
            | LanguageFormatterKind::ClangFormat
            | LanguageFormatterKind::Gofmt => {}
        }
    }
    let (program, mut args) = kind.command_and_args(file_path);
    if !trusted {
        match kind {
            LanguageFormatterKind::Prettier => {
                args.insert(0, "--no-config".to_owned());
            }
            LanguageFormatterKind::RuffFormat => {
                args.insert(1, "--no-config".to_owned());
            }
            LanguageFormatterKind::ClangFormat => {
                args.insert(0, "--style=LLVM".to_owned());
            }
            LanguageFormatterKind::Gofmt
            | LanguageFormatterKind::Rustfmt
            | LanguageFormatterKind::DartFormat
            | LanguageFormatterKind::Custom { .. } => {}
        }
    }
    match Command::new(&program).args(&args).output() {
        Ok(out) if out.status.success() => true,
        Ok(out) => {
            tracing::debug!(
                program = %program,
                status = ?out.status.code(),
                "External language formatter exited non-zero; keeping unformatted file for diagnostics"
            );
            false
        }
        Err(err) => {
            tracing::debug!(program = %program, error = %err, "Formatter binary not found; trying built-in fallback");
            if *kind == LanguageFormatterKind::Rustfmt {
                return fallback_rust_format_file(file_path);
            }
            false
        }
    }
}

/// Formats Rust source code in-process using deterministic 4-space brace/paren/bracket indentation
/// when `rustfmt` is not installed on the host.
#[must_use]
pub(crate) fn fallback_rust_format(raw: &str) -> String {
    let mut formatted = String::with_capacity(raw.len() + 32);
    let mut indent = 0usize;
    for line in raw.lines() {
        let trimmed = line.trim();
        let leading_close =
            trimmed.starts_with('}') || trimmed.starts_with(')') || trimmed.starts_with(']');
        if leading_close {
            indent = indent.saturating_sub(1);
        }
        if !trimmed.is_empty() {
            for _ in 0..indent {
                formatted.push_str(INDENT_FOUR_SPACES);
            }
            formatted.push_str(trimmed);
        }
        formatted.push('\n');
        if (trimmed.ends_with('{') || trimmed.ends_with('(') || trimmed.ends_with('['))
            && !trimmed.starts_with("//")
        {
            indent += 1;
        }
    }
    formatted
}

fn fallback_rust_format_file(file_path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(file_path) else {
        return false;
    };
    let formatted = fallback_rust_format(&raw);
    if formatted != raw {
        match fs::write(file_path, formatted.as_bytes()) {
            Ok(()) => return true,
            Err(err) => {
                tracing::debug!(error = %err, path = %file_path.display(), "Failed writing fallback-formatted Rust file");
            }
        }
    }
    false
}
