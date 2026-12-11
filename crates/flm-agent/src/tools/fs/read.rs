//! Sandboxed file reading tool with optional 1-indexed line-range slicing and line numbering (`L91.A.2`).

#![forbid(unsafe_code)]

use std::{fs, io::Read as _, path::Path};

use serde::{Deserialize, Serialize};

use super::{FsSandbox, VirtualConfigKind, parse_virtual_config_path};
use crate::{
    permission::Permission,
    tool::{TOOL_RESULT_MAX_BYTES, Tool, ToolError, ToolSpec},
    tools::visualization::{FileViewPayload, ToolVisualizationPayload},
    types::ToolName,
};

/// Hard ceiling (`16 MiB`) on regular file bytes loaded into memory by `file_read` and
/// `file_write` pre-write checks to prevent unbounded memory growth on huge workspace files.
pub const MAX_READABLE_FILE_BYTES: u64 = 16 * 1024 * 1024;

pub(super) fn read_file_bytes_bounded(
    resolved_path: &Path,
    tool_name: &ToolName,
    permission: Permission,
    raw_path: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, ToolError> {
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }

    let file = options.open(resolved_path).map_err(|err| {
        #[cfg(unix)]
        if err.raw_os_error() == Some(libc::ELOOP) {
            return ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission,
                reason: format!("TOCTOU symlink escape detected on '{raw_path}'"),
            };
        }
        if err.kind() == std::io::ErrorKind::PermissionDenied {
            return ToolError::PermissionDenied {
                name: tool_name.clone(),
                permission,
                reason: format!("read denied for '{raw_path}': {err}"),
            };
        }
        ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("read failed for '{raw_path}': {err}"),
        }
    })?;

    let meta = file.metadata().map_err(|err| ToolError::ExecutionFailed {
        name: tool_name.clone(),
        message: format!("failed to inspect opened file metadata '{raw_path}': {err}"),
    })?;
    if meta.len() > max_bytes {
        return Err(ToolError::TooLarge {
            name: tool_name.clone(),
            detail: format!(
                "file '{raw_path}' ({} bytes) exceeds maximum readable size of {max_bytes} bytes",
                meta.len()
            ),
        });
    }

    let initial_cap = match usize::try_from(meta.len().min(max_bytes)) {
        Ok(cap) => cap,
        Err(err) => {
            tracing::trace!(error = %err, "clamping bounded file read initial capacity");
            0
        }
    };
    let mut bytes = Vec::with_capacity(initial_cap);
    let mut limited = file.take(max_bytes.saturating_add(1));
    limited
        .read_to_end(&mut bytes)
        .map_err(|err| ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("read failed for '{raw_path}': {err}"),
        })?;

    let exceeded_cap = match u64::try_from(bytes.len()) {
        Ok(len_u64) => len_u64 > max_bytes,
        Err(err) => {
            tracing::warn!(error = %err, "file byte count exceeded u64::MAX");
            true
        }
    };
    if exceeded_cap {
        return Err(ToolError::TooLarge {
            name: tool_name.clone(),
            detail: format!(
                "file '{raw_path}' exceeded maximum readable size of {max_bytes} bytes while reading"
            ),
        });
    }
    Ok(bytes)
}

fn floor_char_boundary(text: &str, max_bytes: usize) -> usize {
    let mut end = max_bytes.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    end
}

/// Strongly typed arguments for the file read tool (`L91.A.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FileReadArgs {
    /// Relative or sandbox-prefixed path of the file to read.
    #[serde(alias = "file", alias = "filename", alias = "filepath")]
    pub path: String,
    /// Maximum number of bytes to read.
    #[serde(default)]
    pub max_bytes: Option<usize>,
    /// Optional 1-indexed inclusive start line for line-range slicing (`L91.A.2`).
    #[serde(default)]
    pub start_line: Option<usize>,
    /// Optional 1-indexed inclusive end line for line-range slicing (`L91.A.2`).
    #[serde(default)]
    pub end_line: Option<usize>,
    /// Optional flag to prefix lines with 1-indexed line numbers (`14: let x = 42;`, `L91.A.2`).
    #[serde(default)]
    pub numbered: Option<bool>,
}

/// Strongly typed result for the file read tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileReadResult<'a> {
    /// Requested file path.
    pub path: &'a str,
    /// Content string.
    pub content: String,
    /// Number of bytes read.
    pub bytes_read: usize,
    /// Total file bytes.
    pub total_bytes: usize,
    /// Whether content was truncated.
    pub truncated: bool,
    /// Lowercase hex SHA-256 digest of the file on disk.
    #[serde(default)]
    pub sha256: String,
    /// Monotonic sequence number in the workspace [`super::FileAccessLedger`].
    #[serde(default)]
    pub ledger_seq: u64,
    /// Compact attribution badge for the agent or script that performed this read.
    #[serde(default)]
    pub actor_badge: String,
    /// Rich interactive tool visualization payload (`CodeFilePreviewCard`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visualization: Option<ToolVisualizationPayload>,
}

/// Sandboxed tool for reading file contents within the sandbox root.
#[derive(Debug, Clone)]
pub struct FileReadTool {
    spec: ToolSpec,
    sandbox: FsSandbox,
}

impl FileReadTool {
    /// Creates a new `FileReadTool` with the given sandbox.
    #[must_use]
    pub fn new(sandbox: FsSandbox) -> Self {
        let spec =
            ToolSpec::for_rust_tool::<Self>(crate::prompts::render_tool_file_read_description());
        Self { spec, sandbox }
    }

    /// Creates a new `FileReadTool` with the given sandbox under the alias `"fs_read"` (`L73.A.1`).
    #[must_use]
    pub fn new_fs_read(sandbox: FsSandbox) -> Self {
        let mut tool = Self::new(sandbox);
        tool.spec = tool
            .spec
            .with_name(ToolName::new(crate::names::TOOL_NAME_FS_READ));
        tool
    }

    /// Creates a new `FileReadTool` with the given sandbox under the alias `"read_file"`.
    #[must_use]
    pub fn new_read_file(sandbox: FsSandbox) -> Self {
        let mut tool = Self::new(sandbox);
        tool.spec = tool
            .spec
            .with_name(ToolName::new(crate::names::TOOL_NAME_READ_FILE));
        tool.spec.description = crate::prompts::render_tool_read_file_description();
        tool
    }

    /// Returns a reference to the [`FsSandbox`] associated with this tool.
    #[must_use]
    pub const fn sandbox(&self) -> &FsSandbox {
        &self.sandbox
    }

    fn read_sandboxed_file(
        &self,
        resolved_path: &Path,
        raw_path: &str,
    ) -> Result<Vec<u8>, ToolError> {
        match fs::symlink_metadata(resolved_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(ToolError::PermissionDenied {
                        name: self.name().clone(),
                        permission: Permission::ReadLocal,
                        reason: format!(
                            "TOCTOU escape detected: target '{raw_path}' became a symlink"
                        ),
                    });
                }
                if !meta.file_type().is_file() {
                    return Err(ToolError::ExecutionFailed {
                        name: self.name().clone(),
                        message: format!("path '{raw_path}' is not a regular file"),
                    });
                }
                if meta.len() > MAX_READABLE_FILE_BYTES {
                    return Err(ToolError::TooLarge {
                        name: self.name().clone(),
                        detail: format!(
                            "file '{raw_path}' ({} bytes) exceeds maximum readable size of {MAX_READABLE_FILE_BYTES} bytes",
                            meta.len()
                        ),
                    });
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let active_cwd = self.sandbox.workspace_context().cwd_relative();
                let detail = if active_cwd.as_str().is_empty() || active_cwd.as_str() == "." {
                    format!("file '{raw_path}' does not exist")
                } else {
                    let rel_display = resolved_path.strip_prefix(self.sandbox.root()).map_or_else(
                        |_err| resolved_path.display().to_string(),
                        |p| p.to_string_lossy().replace('\\', "/"),
                    );
                    format!(
                        "file '{raw_path}' does not exist (resolved to '{rel_display}' from active cwd '{}')",
                        active_cwd.as_str()
                    )
                };
                return Err(ToolError::NotFound {
                    name: self.name().clone(),
                    detail,
                });
            }
            Err(e) => {
                return Err(ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed to inspect target path metadata '{raw_path}': {e}"),
                });
            }
        }

        let bytes = read_file_bytes_bounded(
            resolved_path,
            self.name(),
            Permission::ReadLocal,
            raw_path,
            MAX_READABLE_FILE_BYTES,
        )?;

        if bytes.contains(&0) {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "file '{raw_path}' contains binary data (NUL bytes) and cannot be read as text"
                ),
            });
        }
        if std::str::from_utf8(&bytes).is_err() {
            return Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!(
                    "file '{raw_path}' contains non-UTF-8 data and cannot be read as text"
                ),
            });
        }

        match flm_config::security::canonicalize_clean(resolved_path) {
            Ok(canon)
                if canon.starts_with(self.sandbox.root())
                    || self.sandbox.is_outside_path_approved(&canon)
                    || self.sandbox.is_outside_path_approved(resolved_path) =>
            {
                Ok(bytes)
            }
            Ok(_canon) => Err(ToolError::PermissionDenied {
                name: self.name().clone(),
                permission: Permission::ReadLocal,
                reason: format!(
                    "TOCTOU escape detected: read file '{raw_path}' resolved outside sandbox root"
                ),
            }),
            Err(err) => Err(ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed to verify read file '{raw_path}': {err}"),
            }),
        }
    }
}

fn slice_and_number_content(
    raw_bytes: &[u8],
    max_bytes: usize,
    start_line: Option<usize>,
    end_line: Option<usize>,
    numbered: Option<bool>,
) -> (String, usize, bool) {
    let has_line_bounds = start_line.is_some() || end_line.is_some();
    let use_numbering = numbered.unwrap_or(has_line_bounds);
    let full_text = String::from_utf8_lossy(raw_bytes);

    if !has_line_bounds && !use_numbering {
        if full_text.len() > max_bytes {
            let cut = floor_char_boundary(&full_text, max_bytes);
            let slice = full_text.get(..cut).unwrap_or("");
            return (slice.to_owned(), slice.len(), true);
        }
        let len = full_text.len();
        return (full_text.into_owned(), len, false);
    }

    let lines: Vec<&str> = full_text.lines().collect();
    let total_lines = lines.len();

    let sliced_text = if total_lines == 0 || end_line == Some(0) {
        String::new()
    } else {
        let start_1 = start_line.unwrap_or(1).max(1);
        let end_1 = end_line.unwrap_or(total_lines).min(total_lines);
        if start_1 > total_lines || start_1 > end_1 {
            String::new()
        } else {
            let mut formatted = Vec::with_capacity(end_1.saturating_sub(start_1).saturating_add(1));
            for (offset, &line_str) in lines
                .get(start_1.saturating_sub(1)..end_1)
                .unwrap_or(&[])
                .iter()
                .enumerate()
            {
                let line_num = start_1.saturating_add(offset);
                if use_numbering {
                    formatted.push(format!("{line_num}: {line_str}"));
                } else {
                    formatted.push(line_str.to_owned());
                }
            }
            formatted.join("\n")
        }
    };

    if sliced_text.len() > max_bytes {
        let cut = floor_char_boundary(&sliced_text, max_bytes);
        let slice = sliced_text.get(..cut).unwrap_or("");
        (slice.to_owned(), slice.len(), true)
    } else {
        let len = sliced_text.len();
        (sliced_text, len, false)
    }
}

crate::impl_rust_tool_for!(
    FileReadTool,
    FileReadArgs,
    crate::names::TOOL_NAME_FILE_READ,
    "Read file contents within the sandbox root.",
    crate::prompts::render_tool_file_read_description
);

/// Default maximum UTF-8 byte budget for `FileReadResult.content` (`20 KiB`) so the serialized
/// `FileReadResult` JSON (including `FileViewPayload` preview and JSON escaping) never exceeds
/// [`TOOL_RESULT_MAX_BYTES`] (`32 KiB`).
const DEFAULT_FILE_READ_CONTENT_MAX_BYTES: usize = 20_480;

impl Tool for FileReadTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::ReadLocal
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn replayed_provenance(
        &self,
        result: &serde_json::Value,
    ) -> Option<crate::provenance::Provenance> {
        let raw_path = result.get("path").and_then(serde_json::Value::as_str)?;
        let rel_candidate = match Path::new(raw_path).strip_prefix(self.sandbox.root()) {
            Ok(rel) => rel.to_str(),
            Err(_prefix_err) => None,
        };
        let tainted = self.sandbox.ledger().is_path_network_tainted(raw_path)
            || rel_candidate.is_some_and(|rel| self.sandbox.ledger().is_path_network_tainted(rel));
        if tainted {
            Some(crate::provenance::Provenance::Network {
                url: format!("workspace://tainted_file/{raw_path}"),
            })
        } else {
            None
        }
    }

    fn execute_sync(&self, args: &serde_json::Value) -> Result<serde_json::Value, ToolError> {
        self.spec.validate_args(args)?;

        let parsed_args =
            FileReadArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                name: self.name().clone(),
                reason: format!("missing required 'path' argument: {err}"),
            })?;

        let raw_path = &parsed_args.path;
        let max_bytes = parsed_args
            .max_bytes
            .map_or(DEFAULT_FILE_READ_CONTENT_MAX_BYTES, |m| {
                m.min(DEFAULT_FILE_READ_CONTENT_MAX_BYTES)
                    .min(TOOL_RESULT_MAX_BYTES)
            });

        if let Some(kind) = parse_virtual_config_path(raw_path)
            && let Some(engine) = self.sandbox.hot_reload_engine()
        {
            if !engine.is_agent_edit_enabled() {
                return Err(ToolError::PermissionDenied {
                    name: self.name().clone(),
                    permission: Permission::ReadLocal,
                    reason: format!(
                        "access to virtual config '{raw_path}' is disabled ([tools].allow_agent_config_edit = false)"
                    ),
                });
            }
            let full_text = match kind {
                VirtualConfigKind::AgentToml => engine.active_toml(),
                VirtualConfigKind::McpJson => engine.active_mcp_json(),
            };
            let bytes = full_text.as_bytes();
            let total_bytes = bytes.len();
            let (content_text, bytes_read, truncated) = slice_and_number_content(
                bytes,
                max_bytes,
                parsed_args.start_line,
                parsed_args.end_line,
                parsed_args.numbered,
            );
            let actor = self.sandbox.effective_actor(self.name().as_str());
            let total_lines = String::from_utf8_lossy(bytes).lines().count();
            let start_line = parsed_args.start_line.unwrap_or(1);
            let end_line = parsed_args.end_line.unwrap_or(total_lines);
            let event = self.sandbox.ledger().record_read(
                raw_path,
                bytes,
                start_line,
                end_line,
                total_lines,
                actor,
            );
            let visualization = Some(ToolVisualizationPayload::FileView(
                FileViewPayload::from_content(raw_path, content_text.clone(), truncated)
                    .with_provenance(&event),
            ));
            let res = FileReadResult {
                path: raw_path,
                content: content_text,
                bytes_read,
                total_bytes,
                truncated,
                sha256: event.sha256().to_owned(),
                ledger_seq: event.seq,
                actor_badge: event.actor.display_badge(),
                visualization,
            };
            return serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing virtual config read result: {err}"),
            });
        }

        let resolved_path = self.sandbox.resolve_read_path(self.name(), raw_path)?;
        let bytes = self.read_sandboxed_file(&resolved_path, raw_path)?;
        let active_cwd = self.sandbox.workspace_context().cwd_relative();
        let ledger_path = if active_cwd.as_str().is_empty() || active_cwd.as_str() == "." {
            raw_path.clone()
        } else {
            resolved_path.strip_prefix(self.sandbox.root()).map_or_else(
                |_err| raw_path.clone(),
                |rel| rel.to_string_lossy().replace('\\', "/"),
            )
        };

        let total_bytes = bytes.len();
        let (content_text, bytes_read, truncated) = slice_and_number_content(
            &bytes,
            max_bytes,
            parsed_args.start_line,
            parsed_args.end_line,
            parsed_args.numbered,
        );
        let actor = self.sandbox.effective_actor(self.name().as_str());
        let total_lines = String::from_utf8_lossy(&bytes).lines().count();
        let start_line = parsed_args.start_line.unwrap_or(1);
        let end_line = parsed_args.end_line.unwrap_or(total_lines);
        let event = self.sandbox.ledger().record_read(
            &ledger_path,
            &bytes,
            start_line,
            end_line,
            total_lines,
            actor,
        );
        let visualization = Some(ToolVisualizationPayload::FileView(
            FileViewPayload::from_content(&ledger_path, content_text.clone(), truncated)
                .with_provenance(&event),
        ));

        let res = FileReadResult {
            path: &ledger_path,
            content: content_text,
            bytes_read,
            total_bytes,
            truncated,
            sha256: event.sha256().to_owned(),
            ledger_seq: event.seq,
            actor_badge: event.actor.display_badge(),
            visualization,
        };
        serde_json::to_value(res).map_err(|err| ToolError::ExecutionFailed {
            name: self.name().clone(),
            message: format!("failed serializing file read result: {err}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_file_read_rejects_oversized_file_and_preserves_utf8_char_boundary()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let huge_path = dir.path().join("huge.txt");
        let huge_file = fs::File::create(&huge_path)?;
        huge_file.set_len(MAX_READABLE_FILE_BYTES + 1)?;

        let utf8_path = dir.path().join("utf8.txt");
        let sample = "héllo🦀world\nsecond€line\n";
        fs::write(&utf8_path, sample)?;

        let sandbox = FsSandbox::new(dir.path())?;
        let tool = FileReadTool::new(sandbox);

        let err = tool
            .execute_sync(&serde_json::json!({ "path": "huge.txt" }))
            .expect_err("files over MAX_READABLE_FILE_BYTES must fail with TooLarge");
        assert!(
            matches!(err, ToolError::TooLarge { .. }),
            "expected ToolError::TooLarge, got {err:?}"
        );

        let bounded_err = read_file_bytes_bounded(
            &utf8_path,
            tool.name(),
            Permission::ReadLocal,
            "utf8.txt",
            4,
        )
        .expect_err("bounded helper must reject files exceeding max_bytes");
        assert!(matches!(bounded_err, ToolError::TooLarge { .. }));

        // Cut right inside the 4-byte crab emoji (`h`=1, `é`=2, `l`=1, `l`=1, `o`=1 -> byte 6..10 is `🦀`).
        for cut in [2_usize, 7, 8, 9] {
            let val = tool.execute_sync(&serde_json::json!({
                "path": "utf8.txt",
                "max_bytes": cut,
            }))?;
            let content = val["content"].as_str().expect("content string");
            let bytes_read = val["bytes_read"].as_u64().expect("bytes_read u64");
            let truncated = val["truncated"].as_bool().expect("truncated bool");
            assert!(truncated);
            assert!(
                !content.contains(char::REPLACEMENT_CHARACTER),
                "max_bytes={cut} must not split UTF-8 codepoint into U+FFFD: {content:?}"
            );
            assert_eq!(bytes_read, u64::try_from(content.len())?);
            assert!(content.len() <= cut);
        }

        // Also verify numbered line-slice mode preserves UTF-8 boundaries.
        let numbered_val = tool.execute_sync(&serde_json::json!({
            "path": "utf8.txt",
            "start_line": 1,
            "end_line": 2,
            "numbered": true,
            "max_bytes": 11,
        }))?;
        let numbered_content = numbered_val["content"].as_str().expect("numbered content");
        assert!(numbered_val["truncated"].as_bool().expect("truncated"));
        assert!(!numbered_content.contains(char::REPLACEMENT_CHARACTER));
        assert!(numbered_content.len() <= 11);
        Ok(())
    }
}
