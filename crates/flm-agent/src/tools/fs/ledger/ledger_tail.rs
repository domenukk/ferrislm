//! Submodule `ledger_tail` extracted from `ledger.rs` (`L113.B`).

pub(super) use super::*;

impl FileAccessLedger {
    /// Creates a new empty [`FileAccessLedger`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_seq: AtomicU64::new(1),
            events: Mutex::new(Vec::new()),
            branch_digests: Mutex::new(BTreeMap::new()),
            partition_by_branch: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// Enables or disables `(Option<BranchId>, PathBuf)` branch partitioning (`L112.B.2`).
    pub fn set_branch_partitioning(&self, enabled: bool) {
        self.partition_by_branch.store(enabled, Ordering::Relaxed);
    }

    /// Records the latest SHA-256 digest for `(branch_id, raw_path)` (`L112.B.2`).
    pub fn record_access(&self, branch_id: Option<&str>, raw_path: &str, sha256: &str) {
        let norm_path = std::path::PathBuf::from(normalize_display_path(raw_path));
        let key_branch = if self.partition_by_branch.load(Ordering::Relaxed) {
            branch_id.map(str::to_owned)
        } else {
            None
        };
        let mut guard = match self.branch_digests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let _prev = guard.insert((key_branch, norm_path), sha256.to_owned());
    }

    /// Look up the authoritative SHA-256 digest for `(branch_id, raw_path)`, falling back to `(None, raw_path)` (`$C_0$`).
    #[must_use]
    pub fn recorded_sha256(&self, branch_id: Option<&str>, raw_path: &str) -> Option<String> {
        let norm_path = std::path::PathBuf::from(normalize_display_path(raw_path));
        let guard = match self.branch_digests.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let key_branch = if self.partition_by_branch.load(Ordering::Relaxed) {
            branch_id.map(str::to_owned)
        } else {
            None
        };
        guard
            .get(&(key_branch.clone(), norm_path.clone()))
            .or_else(|| {
                if key_branch.is_some() {
                    guard.get(&(None, norm_path))
                } else {
                    None
                }
            })
            .cloned()
    }

    /// Clears all recorded events in the ledger and resets sequence numbering.
    pub fn clear(&self) {
        match self.events.lock() {
            Ok(mut guard) => guard.clear(),
            Err(mut poisoned) => poisoned.get_mut().clear(),
        }
        match self.branch_digests.lock() {
            Ok(mut guard) => guard.clear(),
            Err(mut poisoned) => poisoned.get_mut().clear(),
        }
        self.next_seq.store(1, Ordering::Relaxed);
    }

    /// Returns the total number of recorded events in this ledger.
    #[must_use]
    pub fn len(&self) -> usize {
        match self.events.lock() {
            Ok(guard) => guard.len(),
            Err(poisoned) => poisoned.get_ref().len(),
        }
    }

    /// Returns `true` if no events have been recorded in this ledger.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Creates a shared [`Arc<FileAccessLedger>`].
    #[must_use]
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Records a file read and returns the resulting [`FileAccessEvent`].
    pub fn record_read(
        &self,
        raw_path: &str,
        content: &[u8],
        start_line: usize,
        end_line: usize,
        total_lines: usize,
        actor: FileAccessActor,
    ) -> FileAccessEvent {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let sha256 = compute_sha256_hex(content);
        self.record_access(actor.branch_id.as_deref(), raw_path, &sha256);
        let event = FileAccessEvent {
            seq,
            timestamp_ms: current_unix_ms(),
            path: normalize_display_path(raw_path),
            operation: FileLedgerOperation::Read {
                start_line,
                end_line,
                total_lines,
                bytes_read: content.len(),
                sha256,
            },
            actor,
        };
        match self.events.lock() {
            Ok(mut guard) => guard.push(event.clone()),
            Err(poisoned) => poisoned.into_inner().push(event.clone()),
        }
        event
    }

    /// Records a file write/mutation and returns the resulting [`FileAccessEvent`].
    pub fn record_write(
        &self,
        raw_path: &str,
        kind: FileWriteKind,
        snapshots: (Option<&[u8]>, &[u8]),
        diff_stats: (usize, usize),
        mode: Option<u32>,
        actor: FileAccessActor,
    ) -> FileAccessEvent {
        let (before_bytes, after_bytes) = snapshots;
        let (lines_added, lines_removed) = diff_stats;
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let before_sha256 = before_bytes.map(compute_sha256_hex);
        let after_sha256 = compute_sha256_hex(after_bytes);
        if let Some(ref b_sha) = before_sha256 {
            let norm_buf = std::path::PathBuf::from(normalize_display_path(raw_path));
            let mut guard = match self.branch_digests.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            let _seeded = guard
                .entry((None, norm_buf))
                .or_insert_with(|| b_sha.clone());
        }
        self.record_access(actor.branch_id.as_deref(), raw_path, &after_sha256);
        let event = FileAccessEvent {
            seq,
            timestamp_ms: current_unix_ms(),
            path: normalize_display_path(raw_path),
            operation: FileLedgerOperation::Write {
                kind,
                before_sha256,
                after_sha256,
                bytes_written: after_bytes.len(),
                lines_added,
                lines_removed,
                mode,
            },
            actor,
        };
        match self.events.lock() {
            Ok(mut guard) => guard.push(event.clone()),
            Err(poisoned) => poisoned.into_inner().push(event.clone()),
        }
        event
    }

    /// Validates `expected_sha256` (full or prefix >= 8 chars) against `current_bytes` (`L98.B.1`).
    ///
    /// # Errors
    /// Returns [`ToolError::ExecutionFailed`] on a precondition conflict.
    pub fn verify_expected_sha256(
        &self,
        tool_name: &ToolName,
        raw_path: &str,
        current_bytes: Option<&[u8]>,
        expected_sha256: Option<&str>,
    ) -> Result<Option<String>, ToolError> {
        let scoped_branch = current_scoped_file_actor().and_then(|a| a.branch_id);
        self.verify_expected_sha256_for_branch(
            scoped_branch.as_deref(),
            tool_name,
            raw_path,
            current_bytes,
            expected_sha256,
        )
    }

    /// Validates `expected_sha256` partitioned by `(Option<BranchId>, PathBuf)` (`L112.B.2`).
    ///
    /// # Errors
    /// Returns [`ToolError::ExecutionFailed`] on a `Sha256Mismatch` precondition conflict.
    pub fn verify_expected_sha256_for_branch(
        &self,
        branch_id: Option<&str>,
        tool_name: &ToolName,
        raw_path: &str,
        current_bytes: Option<&[u8]>,
        expected_sha256: Option<&str>,
    ) -> Result<Option<String>, ToolError> {
        let disk_sha = current_bytes.map(compute_sha256_hex);
        let recorded = self.recorded_sha256(branch_id, raw_path);
        let actual_sha = recorded.or_else(|| disk_sha.clone());
        let Some(expected_raw) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(disk_sha);
        };
        let expected_lower = expected_raw.to_ascii_lowercase();
        let norm_path = normalize_display_path(raw_path);

        let Some(ref actual) = actual_sha else {
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!(
                    "Sha256Mismatch: write precondition conflict on '{norm_path}': expected_sha256 '{expected_lower}' \
                     but the file does not exist on disk; no changes were written"
                ),
            });
        };

        let matches_ledger = actual == &expected_lower
            || (expected_lower.len() >= SHORT_SHA256_HEX_LEN
                && actual.starts_with(&expected_lower));
        let matches_disk = disk_sha.as_ref().is_none_or(|d| {
            d == &expected_lower
                || (expected_lower.len() >= SHORT_SHA256_HEX_LEN && d.starts_with(&expected_lower))
        });

        if !matches_ledger || !matches_disk {
            let last_writer_note = self.last_write_for_path(&norm_path).map_or_else(
                || "modified outside this ledger".to_owned(),
                |ev| {
                    format!(
                        "last modified at ledger #{} by {}",
                        ev.seq,
                        ev.actor.display_badge()
                    )
                },
            );
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!(
                    "Sha256Mismatch: write precondition conflict on '{norm_path}': expected_sha256 '{expected_lower}' \
                     does not match current on-disk sha256 '{}' ({last_writer_note}); \
                     re-read the file before writing",
                    short_sha256(actual)
                ),
            });
        }
        Ok(disk_sha)
    }

    /// Returns all recorded events in chronological order.
    #[must_use]
    pub fn entries(&self) -> Vec<FileAccessEvent> {
        match self.events.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Returns all recorded events for `raw_path`.
    #[must_use]
    pub fn entries_for_path(&self, raw_path: &str) -> Vec<FileAccessEvent> {
        let norm = normalize_display_path(raw_path);
        self.entries()
            .into_iter()
            .filter(|e| e.path == norm)
            .collect()
    }

    /// Returns the most recent write event for `raw_path`, if any.
    #[must_use]
    pub fn last_write_for_path(&self, raw_path: &str) -> Option<FileAccessEvent> {
        let norm = normalize_display_path(raw_path);
        self.entries()
            .into_iter()
            .rev()
            .find(|e| e.path == norm && e.is_write())
    }

    /// Returns the most recent write event for `raw_path` visible to `branch_id`.
    ///
    /// When branch partitioning is enabled and `branch_id` is `Some(_)`, prefers the latest write
    /// emitted on that branch and falls back to the base branch (`None` / `$C_0$`) if the branch
    /// has no write of its own (matching [`Self::recorded_sha256`]).
    #[must_use]
    pub fn last_write_for_branch(
        &self,
        branch_id: Option<&str>,
        raw_path: &str,
    ) -> Option<FileAccessEvent> {
        let norm = normalize_display_path(raw_path);
        let events = self.entries();
        if !self.partition_by_branch.load(Ordering::Relaxed) {
            return events
                .into_iter()
                .rev()
                .find(|e| e.path == norm && e.is_write());
        }
        if let Some(target_branch) = branch_id
            && let Some(branch_ev) = events.iter().rev().find(|e| {
                e.path == norm
                    && e.is_write()
                    && e.actor.branch_id.as_deref() == Some(target_branch)
            })
        {
            return Some(branch_ev.clone());
        }
        events
            .into_iter()
            .rev()
            .find(|e| e.path == norm && e.is_write() && e.actor.branch_id.is_none())
    }

    /// Returns `true` if `raw_path` carries unreplaced network-tainted content (or an ancestor
    /// directory written by `vcs_clone` was performed by a network-tainted actor) (`L85.B.2`).
    ///
    /// Incremental mutations (`Append`, `Edit`, `Patch`, `PythonReplaceFileContent`) preserve any
    /// prior taint on the file until a full replacement (`Create`, `Overwrite`, `PythonOpenWrite`)
    /// or `Delete` by an untainted actor supersedes it.
    #[must_use]
    pub fn is_path_network_tainted(&self, raw_path: &str) -> bool {
        let norm = normalize_display_path(raw_path);
        let events = self.entries();
        for ev in events.iter().rev() {
            if ev.path != norm {
                continue;
            }
            let FileLedgerOperation::Write { kind, .. } = &ev.operation else {
                continue;
            };
            if ev.actor.is_network_tainted() {
                return true;
            }
            if matches!(
                kind,
                FileWriteKind::Create
                    | FileWriteKind::Overwrite
                    | FileWriteKind::PythonOpenWrite
                    | FileWriteKind::Delete
            ) {
                return false;
            }
        }
        events.into_iter().rev().any(|e| {
            e.is_write()
                && e.actor.is_network_tainted()
                && !e.path.is_empty()
                && norm
                    .strip_prefix(e.path.as_str())
                    .is_some_and(|rest| rest.starts_with('/'))
        })
    }

    /// Returns true if `agent_id` has previously read `raw_path` in this ledger.
    #[must_use]
    pub fn has_agent_read(&self, agent_id: &str, raw_path: &str) -> bool {
        let norm = normalize_display_path(raw_path);
        self.entries().iter().any(|e| {
            e.path == norm
                && e.actor.agent_id == agent_id
                && matches!(e.operation, FileLedgerOperation::Read { .. })
        })
    }

    /// Returns true if `raw_path` has been read at least once in this ledger session (`L98.B.1`).
    #[must_use]
    pub fn has_path_been_read(&self, raw_path: &str) -> bool {
        let norm = normalize_display_path(raw_path);
        self.entries()
            .iter()
            .any(|e| e.path == norm && matches!(e.operation, FileLedgerOperation::Read { .. }))
    }

    /// Returns `true` if `raw_path` was previously read in this ledger session **or** its latest
    /// branch-visible, untainted, content-authoring write still matches the current on-disk bytes
    /// and recorded branch digest.
    ///
    /// Rejects network-tainted paths/writes (preventing blind taint laundering), `Delete`/`Move`
    /// events (which never reveal prior content), cross-branch writes, and external modifications.
    #[must_use]
    pub fn has_path_been_read_or_unmodified_write(
        &self,
        branch_id: Option<&str>,
        raw_path: &str,
        current_bytes: Option<&[u8]>,
    ) -> bool {
        if self.has_path_been_read(raw_path) {
            return true;
        }
        if self.is_path_network_tainted(raw_path) {
            return false;
        }
        let Some(bytes) = current_bytes else {
            return false;
        };
        let Some(last_write) = self.last_write_for_branch(branch_id, raw_path) else {
            return false;
        };
        if last_write.actor.is_network_tainted() {
            return false;
        }
        let FileLedgerOperation::Write {
            kind, after_sha256, ..
        } = &last_write.operation
        else {
            return false;
        };
        let is_content_authored = matches!(
            kind,
            FileWriteKind::Create
                | FileWriteKind::Overwrite
                | FileWriteKind::Append
                | FileWriteKind::Edit
                | FileWriteKind::Patch
                | FileWriteKind::PythonOpenWrite
                | FileWriteKind::PythonReplaceFileContent
        );
        if !is_content_authored || after_sha256.is_empty() {
            return false;
        }
        let disk_sha = compute_sha256_hex(bytes);
        if disk_sha != *after_sha256 {
            return false;
        }
        self.recorded_sha256(branch_id, raw_path).as_deref() == Some(disk_sha.as_str())
    }

    /// Builds a structured [`FileLedgerSummary`] rolling up every read and write.
    #[must_use]
    pub fn summary(&self) -> FileLedgerSummary {
        let events = self.entries();
        let mut total_reads = 0_usize;
        let mut total_writes = 0_usize;
        let mut by_path: BTreeMap<String, FileProvenanceRollup> = BTreeMap::new();

        for ev in &events {
            let entry = by_path
                .entry(ev.path.clone())
                .or_insert_with(|| FileProvenanceRollup {
                    path: ev.path.clone(),
                    latest_sha256: ev.sha256().to_owned(),
                    read_count: 0,
                    write_count: 0,
                    last_reader_badge: None,
                    last_writer_badge: None,
                    last_seq: ev.seq,
                });
            ev.sha256().clone_into(&mut entry.latest_sha256);
            entry.last_seq = ev.seq;
            match &ev.operation {
                FileLedgerOperation::Read { .. } => {
                    total_reads += 1;
                    entry.read_count += 1;
                    entry.last_reader_badge = Some(ev.actor.display_badge());
                }
                FileLedgerOperation::Write { .. } => {
                    total_writes += 1;
                    entry.write_count += 1;
                    entry.last_writer_badge = Some(ev.actor.display_badge());
                }
            }
        }

        FileLedgerSummary {
            total_reads,
            total_writes,
            files: by_path.into_values().collect(),
            events,
        }
    }

    /// Formats a clean Markdown provenance report for `/files` and `/ledger` in CLI and App.
    #[must_use]
    pub fn format_markdown_report(&self) -> String {
        use std::fmt::Write as _;
        let summary = self.summary();
        if summary.events.is_empty() {
            return "No workspace file reads or writes recorded in this session yet.".to_owned();
        }
        let mut out = format!(
            "### Workspace File Provenance Ledger ({} read(s), {} write(s) across {} file(s))\n\n\
             | # | Op | Path | Details | SHA-256 | Actor / Script Provenance |\n\
             |---:|:---|:-----|:--------|:--------|:--------------------------|\n",
            summary.total_reads,
            summary.total_writes,
            summary.files.len()
        );
        for ev in &summary.events {
            let (op_badge, details) = match &ev.operation {
                FileLedgerOperation::Read {
                    start_line,
                    end_line,
                    bytes_read,
                    ..
                } => ("READ", format!("L{start_line}–{end_line} ({bytes_read} B)")),
                FileLedgerOperation::Write {
                    kind,
                    lines_added,
                    lines_removed,
                    bytes_written,
                    ..
                } => (
                    kind.label(),
                    format!("+{lines_added}/-{lines_removed} ({bytes_written} B)"),
                ),
            };
            let _fmt_res = writeln!(
                out,
                "| `{}` | **{}** | `{}` | {} | `{}` | {} |",
                ev.seq,
                op_badge,
                ev.path,
                details,
                ev.short_sha256(),
                ev.actor.display_badge()
            );
        }
        out
    }

    /// Formats an ANSI-colored terminal provenance summary for CLI display.
    #[must_use]
    pub fn format_cli_report(&self) -> String {
        use std::fmt::Write as _;
        let summary = self.summary();
        if summary.events.is_empty() {
            return "\x1b[90m[File Ledger] No workspace reads or writes recorded.\x1b[0m"
                .to_owned();
        }
        let mut out = format!(
            "\x1b[1;36m━━━ Workspace File Access & Provenance Ledger ({} reads, {} writes, {} files) ━━━\x1b[0m\n",
            summary.total_reads,
            summary.total_writes,
            summary.files.len()
        );
        for ev in &summary.events {
            let (color, op_str, detail) = match &ev.operation {
                FileLedgerOperation::Read {
                    start_line,
                    end_line,
                    bytes_read,
                    ..
                } => (
                    "\x1b[34m",
                    "READ  ",
                    format!("L{start_line}–{end_line} ({bytes_read} B)"),
                ),
                FileLedgerOperation::Write {
                    kind,
                    lines_added,
                    lines_removed,
                    bytes_written,
                    ..
                } => (
                    "\x1b[32m",
                    kind.label(),
                    format!("+{lines_added}/-{lines_removed} ({bytes_written} B)"),
                ),
            };
            let _fmt_res = writeln!(
                out,
                "  \x1b[90m#{:<3}\x1b[0m {color}{:<6}\x1b[0m \x1b[1m{:<28}\x1b[0m {:<22} \x1b[90m[{}]\x1b[0m  {}",
                ev.seq,
                op_str,
                ev.path,
                detail,
                ev.short_sha256(),
                ev.actor.display_badge()
            );
        }
        out
    }
}

/// Computes the lowercase hex SHA-256 of `bytes`.
#[must_use]
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Returns the leading [`SHORT_SHA256_HEX_LEN`] characters of `sha256_hex`.
#[must_use]
pub fn short_sha256(sha256_hex: &str) -> &str {
    sha256_hex.get(..SHORT_SHA256_HEX_LEN).unwrap_or(sha256_hex)
}

pub(super) fn normalize_display_path(raw_path: &str) -> String {
    const VIRTUAL_WORKSPACE_SLASH_PREFIX: &str = "/workspace/";
    const VIRTUAL_APP_SLASH_PREFIX: &str = "/app/";
    let raw_trimmed = raw_path.trim();
    let virtual_stripped = raw_trimmed
        .strip_prefix(VIRTUAL_WORKSPACE_SLASH_PREFIX)
        .or_else(|| raw_trimmed.strip_prefix(VIRTUAL_APP_SLASH_PREFIX))
        .unwrap_or(raw_trimmed);
    let trimmed = virtual_stripped
        .trim_start_matches("./")
        .trim_start_matches('/');
    if trimmed.is_empty() {
        raw_path.to_owned()
    } else {
        trimmed.to_owned()
    }
}

pub(super) fn current_unix_ms() -> u64 {
    flm_common::Clock::now_epoch_ms()
}

/// Reads the Unix mode bits (`0o7777`) of `path` if it exists on a Unix host.
#[must_use]
pub fn read_file_mode(path: &std::path::Path) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        match std::fs::metadata(path) {
            Ok(m) => Some(m.permissions().mode() & 0o7777),
            Err(err) => {
                tracing::trace!(error = %err, path = %path.display(), "Failed reading file metadata in read_file_mode");
                None
            }
        }
    }
    #[cfg(not(unix))]
    {
        if path.as_os_str().is_empty() {
            return None;
        }
        None
    }
}

/// Performs an atomic write to `resolved_path` via a sibling temporary file (`L98.B.2`).
///
/// Preserves existing permissions (`0755`, `0600`, etc.), syncs data to disk, atomically renames
/// into place, and fsyncs the parent directory.
///
/// # Errors
/// Returns [`ToolError`] if symlink checks, writing, syncing, or renaming fails.
pub fn perform_atomic_write_bytes(
    tool_name: &ToolName,
    resolved_path: &std::path::Path,
    bytes: &[u8],
    raw_path: &str,
) -> Result<Option<u32>, ToolError> {
    use std::io::Write as _;

    let original_permissions = match std::fs::symlink_metadata(resolved_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(ToolError::PermissionDenied {
                    name: tool_name.clone(),
                    permission: crate::permission::Permission::WriteLocal,
                    reason: format!(
                        "cannot write to symlink '{raw_path}': symlinks are forbidden in sandbox"
                    ),
                });
            }
            Some(meta.permissions())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("failed to inspect target path metadata '{raw_path}': {e}"),
            });
        }
    };

    let parent = resolved_path
        .parent()
        .ok_or_else(|| ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("cannot determine parent directory for '{raw_path}'"),
        })?;
    if !parent.exists() {
        std::fs::create_dir_all(parent).map_err(|err| ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("failed to create parent directories for '{raw_path}': {err}"),
        })?;
    }

    let file_name = resolved_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("target");
    let pid = std::process::id();
    let nanos = current_unix_ms();
    let temp_name = format!(".flm_atomic_{file_name}_{pid}_{nanos}.tmp");
    let temp_path = parent.join(temp_name);

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW);
    }

    {
        let mut file = options
            .open(&temp_path)
            .map_err(|err| ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("failed to create temporary file for '{raw_path}': {err}"),
            })?;

        if let Err(err) = file.write_all(bytes) {
            if let Err(rm_err) = std::fs::remove_file(&temp_path) {
                tracing::debug!(
                    path = %temp_path.display(),
                    error = %rm_err,
                    "failed to remove temporary atomic write file after write error"
                );
            }
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("failed writing to temporary file for '{raw_path}': {err}"),
            });
        }

        if let Some(perms) = original_permissions
            && let Err(err) = std::fs::set_permissions(&temp_path, perms)
        {
            if let Err(rm_err) = std::fs::remove_file(&temp_path) {
                tracing::debug!(
                    path = %temp_path.display(),
                    error = %rm_err,
                    "failed to remove temporary atomic write file after permissions error"
                );
            }
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("failed to preserve file permissions for '{raw_path}': {err}"),
            });
        }

        if let Err(err) = file.sync_data() {
            if let Err(rm_err) = std::fs::remove_file(&temp_path) {
                tracing::debug!(
                    path = %temp_path.display(),
                    error = %rm_err,
                    "failed to remove temporary atomic write file after sync error"
                );
            }
            return Err(ToolError::ExecutionFailed {
                name: tool_name.clone(),
                message: format!("failed syncing temporary file for '{raw_path}': {err}"),
            });
        }
    }

    if let Err(err) = std::fs::rename(&temp_path, resolved_path) {
        if let Err(rm_err) = std::fs::remove_file(&temp_path) {
            tracing::debug!(
                path = %temp_path.display(),
                error = %rm_err,
                "failed to remove temporary atomic write file after rename error"
            );
        }
        return Err(ToolError::ExecutionFailed {
            name: tool_name.clone(),
            message: format!("atomic rename failed for '{raw_path}': {err}"),
        });
    }

    #[cfg(unix)]
    {
        match std::fs::File::open(parent) {
            Ok(dir) => {
                if let Err(err) = dir.sync_all() {
                    tracing::warn!(
                        parent = %parent.display(),
                        error = %err,
                        "failed to fsync parent directory after atomic rename"
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    parent = %parent.display(),
                    error = %err,
                    "failed to open parent directory for fsync after atomic rename"
                );
            }
        }
    }

    Ok(read_file_mode(resolved_path))
}

#[cfg(test)]
mod write_session_tracking_tests {
    use super::*;

    #[test]
    fn unmodified_prior_write_satisfies_guard_while_external_edit_and_delete_do_not() {
        let ledger = FileAccessLedger::new();
        let actor = FileAccessActor::main_agent("file_write");
        let v1 = b"<html>v1</html>";
        let v2_external = b"<html>tampered</html>";

        assert!(
            !ledger.has_path_been_read_or_unmodified_write(None, "index.html", Some(v1)),
            "untouched pre-existing file must still require file_read"
        );

        let ev = ledger.record_write(
            "index.html",
            FileWriteKind::Create,
            (None, v1),
            (1, 0),
            None,
            actor.clone(),
        );
        assert_eq!(ev.seq, 1);
        assert!(
            !ledger.has_path_been_read("index.html"),
            "has_path_been_read remains strictly read-only"
        );
        assert!(
            ledger.has_path_been_read_or_unmodified_write(None, "index.html", Some(v1)),
            "unmodified file created in the same session should not require redundant file_read"
        );
        assert!(
            !ledger.has_path_been_read_or_unmodified_write(None, "index.html", Some(v2_external)),
            "externally modified file must fail guard and require re-read"
        );

        let del = ledger.record_write(
            "index.html",
            FileWriteKind::Delete,
            (Some(v1), b""),
            (0, 1),
            None,
            actor.clone(),
        );
        assert_eq!(del.seq, 2);
        assert!(
            !ledger.has_path_been_read_or_unmodified_write(None, "index.html", Some(b"")),
            "deleted-then-recreated file must not bypass read-before-write"
        );

        let moved = ledger.record_write(
            "moved.html",
            FileWriteKind::Move {
                from_path: "unread.html".to_owned(),
            },
            (None, v1),
            (0, 0),
            None,
            actor.clone(),
        );
        assert_eq!(moved.seq, 3);
        assert!(
            !ledger.has_path_been_read_or_unmodified_write(None, "moved.html", Some(v1)),
            "moved unread file must still require file_read before overwrite"
        );

        let read = ledger.record_read("other.css", v1, 1, 1, 1, actor);
        assert_eq!(read.seq, 4);
        assert!(ledger.has_path_been_read_or_unmodified_write(
            None,
            "other.css",
            Some(v2_external)
        ));
    }

    #[test]
    fn network_tainted_write_is_rejected_and_append_preserves_file_taint() {
        let ledger = FileAccessLedger::new();
        let tainted_actor = FileAccessActor::main_agent("web_fetch");
        let clean_actor = FileAccessActor::main_agent("file_write");
        let payload = b"untrusted-remote-body";
        let appended = b"untrusted-remote-body\n";

        let w1 = ledger.record_write(
            "evil.txt",
            FileWriteKind::Create,
            (None, payload),
            (1, 0),
            None,
            tainted_actor,
        );
        assert_eq!(w1.seq, 1);
        assert!(ledger.is_path_network_tainted("evil.txt"));
        assert!(
            !ledger.has_path_been_read_or_unmodified_write(None, "evil.txt", Some(payload)),
            "network-tainted write must never satisfy unmodified write guard"
        );

        // Even if an untainted incremental Append occurs, original tainted bytes remain in the file.
        let w2 = ledger.record_write(
            "evil.txt",
            FileWriteKind::Append,
            (Some(payload), appended),
            (1, 0),
            None,
            clean_actor.clone(),
        );
        assert_eq!(w2.seq, 2);
        assert!(
            ledger.is_path_network_tainted("evil.txt"),
            "untainted Append must not launder prior network taint"
        );
        assert!(!ledger.has_path_been_read_or_unmodified_write(None, "evil.txt", Some(appended)));

        // Full untainted Overwrite supersedes tainted content.
        let clean_body = b"fresh-local-content";
        let w3 = ledger.record_write(
            "evil.txt",
            FileWriteKind::Overwrite,
            (Some(appended), clean_body),
            (1, 2),
            None,
            clean_actor,
        );
        assert_eq!(w3.seq, 3);
        assert!(!ledger.is_path_network_tainted("evil.txt"));
        assert!(ledger.has_path_been_read_or_unmodified_write(None, "evil.txt", Some(clean_body)));

        // Ancestor taint from vcs_clone must also survive an untainted incremental Append on a child file.
        let clone_actor = FileAccessActor::main_agent("vcs_clone");
        let w4 = ledger.record_write(
            "repo",
            FileWriteKind::Create,
            (None, b""),
            (0, 0),
            None,
            clone_actor,
        );
        assert_eq!(w4.seq, 4);
        assert!(ledger.is_path_network_tainted("repo/README.md"));
        let clean_child_actor = FileAccessActor::main_agent("file_write");
        let w5 = ledger.record_write(
            "repo/README.md",
            FileWriteKind::Append,
            (Some(payload), appended),
            (1, 0),
            None,
            clean_child_actor.clone(),
        );
        assert_eq!(w5.seq, 5);
        assert!(
            ledger.is_path_network_tainted("repo/README.md"),
            "untainted Append must not launder vcs_clone ancestor taint"
        );
        let w6 = ledger.record_write(
            "repo/README.md",
            FileWriteKind::Overwrite,
            (Some(appended), clean_body),
            (1, 2),
            None,
            clean_child_actor,
        );
        assert_eq!(w6.seq, 6);
        assert!(!ledger.is_path_network_tainted("repo/README.md"));
    }

    #[test]
    fn branch_partitioned_writes_do_not_bypass_or_block_other_branches() {
        let ledger = FileAccessLedger::new();
        let mut actor_a = FileAccessActor::main_agent("file_write");
        actor_a.branch_id = Some("a".to_owned());
        let mut actor_b = FileAccessActor::main_agent("file_write");
        actor_b.branch_id = Some("b".to_owned());
        let bytes_a = b"branch-a-content";
        let bytes_b = b"branch-b-content";

        let wa = ledger.record_write(
            "foo.txt",
            FileWriteKind::Create,
            (None, bytes_a),
            (1, 0),
            None,
            actor_a,
        );
        assert_eq!(wa.seq, 1);
        assert!(ledger.has_path_been_read_or_unmodified_write(Some("a"), "foo.txt", Some(bytes_a)));
        assert!(
            !ledger.has_path_been_read_or_unmodified_write(None, "foo.txt", Some(bytes_a)),
            "branch-a write must not authorize base branch"
        );
        assert!(
            !ledger.has_path_been_read_or_unmodified_write(Some("b"), "foo.txt", Some(bytes_a)),
            "branch-a write must not authorize sibling branch-b"
        );

        let wb = ledger.record_write(
            "foo.txt",
            FileWriteKind::Create,
            (None, bytes_b),
            (1, 0),
            None,
            actor_b,
        );
        assert_eq!(wb.seq, 2);
        assert!(
            ledger.has_path_been_read_or_unmodified_write(Some("a"), "foo.txt", Some(bytes_a)),
            "sibling branch-b write must not falsely reject branch-a updating its own file"
        );
        assert!(ledger.has_path_been_read_or_unmodified_write(Some("b"), "foo.txt", Some(bytes_b)));
    }
}
