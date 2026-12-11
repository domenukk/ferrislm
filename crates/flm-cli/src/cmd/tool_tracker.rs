//! Interactive tool tracking, noise presentation modes, and run artifacts inspection.

use std::fmt::Write as _;

const JSON_KEY_TARGET_FILE: &str = "TargetFile";
const JSON_KEY_ABSOLUTE_PATH: &str = "AbsolutePath";
const JSON_KEY_NOTEBOOK_PATH: &str = "NotebookPath";
const JSON_KEY_SEARCH_PATH: &str = "SearchPath";
const JSON_KEY_SEARCH_DIRECTORY: &str = "SearchDirectory";
const JSON_KEY_DIRECTORY_PATH: &str = "DirectoryPath";
const JSON_KEY_COMMAND_LINE: &str = "CommandLine";

const TOOL_RUN_COMMAND: &str = "run_command";
const TOOL_EXECUTE_BLENDER: &str = "execute_blender_code";
const TOOL_WRITE_TO_FILE: &str = "write_to_file";
const TOOL_REPLACE_FILE_CONTENT: &str = "replace_file_content";
const TOOL_MULTI_REPLACE_FILE_CONTENT: &str = "multi_replace_file_content";
const TOOL_NOTEBOOK_EDIT: &str = "notebook_edit";
const TOOL_VIEW_FILE: &str = "view_file";
const TOOL_GREP_SEARCH: &str = "grep_search";
const TOOL_FIND_BY_NAME: &str = "find_by_name";
const TOOL_LIST_DIR: &str = "list_dir";
const TOOL_READ_URL_CONTENT: &str = "read_url_content";
const TOOL_READ_RESOURCE: &str = "read_resource";

const TARGET_ALL: &str = "all";
const MAX_PREVIEW_SUMMARY_ITEMS: usize = 5;
const ANSI_DIM: &str = "\x1b[90m";
const ANSI_RESET: &str = "\x1b[0m";

fn extract_target_path(args_json: &str) -> Option<String> {
    let v = match serde_json::from_str::<serde_json::Value>(args_json) {
        Ok(v) => v,
        Err(err) => {
            tracing::trace!(error = %err, "tool args is not a JSON object for target path extraction");
            return None;
        }
    };
    for key in [
        JSON_KEY_TARGET_FILE,
        JSON_KEY_ABSOLUTE_PATH,
        JSON_KEY_NOTEBOOK_PATH,
        JSON_KEY_SEARCH_PATH,
        JSON_KEY_SEARCH_DIRECTORY,
        JSON_KEY_DIRECTORY_PATH,
    ] {
        if let Some(s) = v.get(key).and_then(serde_json::Value::as_str) {
            return Some(s.to_owned());
        }
    }
    None
}

fn extract_command_line(args_json: &str) -> Option<String> {
    match serde_json::from_str::<serde_json::Value>(args_json) {
        Ok(v) => v
            .get(JSON_KEY_COMMAND_LINE)
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        Err(err) => {
            tracing::trace!(error = %err, "tool args is not a JSON object for command line extraction");
            None
        }
    }
}

fn push_fmt(dst: &mut String, args: std::fmt::Arguments<'_>) {
    if let Err(err) = dst.write_fmt(args) {
        tracing::debug!(error = %err, "failed formatting tool tracker string");
    }
}

fn truncate_cmd(text: &str) -> String {
    let compact: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.chars().count() <= 120 {
        compact
    } else {
        let head: String = compact.chars().take(120).collect();
        format!("{head}…")
    }
}

/// Interactive tool noise presentation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolNoiseMode {
    /// Hide repetitive ongoing tool call lines; update single-line status and print Run Artifacts summary at completion.
    #[default]
    Compact,
    /// Print every tool call line and full result preview as it occurs.
    Verbose,
}

/// Execution outcome of a tool script/command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutedScriptRecord {
    /// Command line executed.
    pub command: String,
    /// Duration of the execution.
    pub duration: std::time::Duration,
    /// Whether execution succeeded.
    pub ok: bool,
}

/// Category of an executed tool step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStepCategory {
    /// Script / shell command execution (`run_command`, `execute_blender_code`).
    Script,
    /// File exploration or inspection (`view_file`, `grep_search`, `find_by_name`, `list_dir`, `read_resource`, `read_url_content`).
    ExploreFile,
    /// File edit or modification (`write_to_file`, `replace_file_content`, `multi_replace_file_content`, `notebook_edit`).
    EditFile,
    /// Other agent/environment tool.
    Other,
}

/// Detailed record of a single tool execution step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolStepRecord {
    /// Tool call ID.
    pub id: flm_agent::ToolCallId,
    /// Tool name.
    pub name: flm_chat::ToolName,
    /// Category of the tool step.
    pub category: ToolStepCategory,
    /// Full arguments payload.
    pub args: String,
    /// Result preview or output.
    pub result: String,
    /// Whether the call completed successfully.
    pub ok: bool,
    /// Execution duration.
    pub duration: std::time::Duration,
    /// Whether the step preview is folded in terminal output.
    pub is_folded: bool,
}

/// Tracks agent activity (explored files, edited files, executed scripts) across turns.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TurnToolTracker {
    /// Explored or inspected file/directory paths.
    pub explored_files: Vec<String>,
    /// Edited or written file paths.
    pub edited_files: Vec<String>,
    /// Executed commands and scripts.
    pub executed_scripts: Vec<ExecutedScriptRecord>,
    /// Detailed history of each step.
    pub steps: Vec<ToolStepRecord>,
    /// Active noise mode.
    pub noise_mode: ToolNoiseMode,
}

impl TurnToolTracker {
    /// Constructs a clean tool activity tracker in compact noise mode.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            explored_files: Vec::new(),
            edited_files: Vec::new(),
            executed_scripts: Vec::new(),
            steps: Vec::new(),
            noise_mode: ToolNoiseMode::Compact,
        }
    }

    /// Categorizes a tool name into script, file edit, file explore, or other.
    #[must_use]
    pub fn categorize_tool(name: &str) -> ToolStepCategory {
        if name == TOOL_RUN_COMMAND || name == TOOL_EXECUTE_BLENDER {
            ToolStepCategory::Script
        } else if name == TOOL_WRITE_TO_FILE
            || name == TOOL_REPLACE_FILE_CONTENT
            || name == TOOL_MULTI_REPLACE_FILE_CONTENT
            || name == TOOL_NOTEBOOK_EDIT
        {
            ToolStepCategory::EditFile
        } else if name == TOOL_VIEW_FILE
            || name == TOOL_GREP_SEARCH
            || name == TOOL_FIND_BY_NAME
            || name == TOOL_LIST_DIR
            || name == TOOL_READ_URL_CONTENT
            || name == TOOL_READ_RESOURCE
        {
            ToolStepCategory::ExploreFile
        } else {
            ToolStepCategory::Other
        }
    }

    /// Records the initiation of a tool call.
    pub fn record_tool_call(
        &mut self,
        id: flm_agent::ToolCallId,
        name: flm_chat::ToolName,
        args: String,
    ) {
        let category = Self::categorize_tool(name.as_str());
        let step = ToolStepRecord {
            id,
            name,
            category,
            args,
            result: String::new(),
            ok: true,
            duration: std::time::Duration::ZERO,
            is_folded: true,
        };
        self.steps.push(step);
    }

    /// Records the result and completion duration of a tool call.
    pub fn record_tool_result(
        &mut self,
        id: &flm_agent::ToolCallId,
        ok: bool,
        result: String,
        duration: std::time::Duration,
    ) {
        if let Some(step) = self.steps.iter_mut().rev().find(|s| &s.id == id) {
            step.ok = ok;
            step.result = result;
            step.duration = duration;

            match step.category {
                ToolStepCategory::Script => {
                    let cmd = extract_command_line(&step.args).unwrap_or_else(|| step.args.clone());
                    self.executed_scripts.push(ExecutedScriptRecord {
                        command: cmd,
                        duration,
                        ok,
                    });
                }
                ToolStepCategory::EditFile => {
                    if let Some(path) = extract_target_path(&step.args)
                        && !self.edited_files.contains(&path)
                    {
                        self.edited_files.push(path);
                    }
                }
                ToolStepCategory::ExploreFile => {
                    if let Some(path) = extract_target_path(&step.args)
                        && !self.explored_files.contains(&path)
                    {
                        self.explored_files.push(path);
                    }
                }
                ToolStepCategory::Other => {}
            }
        }
    }

    /// Merges another tracker's records into this tracker.
    pub fn merge(&mut self, other: Self) {
        for file in other.explored_files {
            if !self.explored_files.contains(&file) {
                self.explored_files.push(file);
            }
        }
        for file in other.edited_files {
            if !self.edited_files.contains(&file) {
                self.edited_files.push(file);
            }
        }
        self.executed_scripts.extend(other.executed_scripts);
        self.steps.extend(other.steps);
        self.noise_mode = other.noise_mode;
    }

    /// Formats a single-line rolling status preview for ongoing execution.
    #[must_use]
    pub fn format_status_line(&self, active_tool: Option<&str>) -> String {
        let explored_cnt = self.explored_files.len();
        let edited_cnt = self.edited_files.len();
        let scripts_cnt = self.executed_scripts.len();

        let mut status = format!(
            "⠋ Explored {explored_cnt} files · Edited {edited_cnt} files · Ran {scripts_cnt} scripts"
        );
        if let Some(tool) = active_tool {
            push_fmt(
                &mut status,
                format_args!(" {ANSI_DIM}(running: {tool}){ANSI_RESET}"),
            );
        }
        status
    }

    /// Formats the clean Run Artifacts summary box.
    #[must_use]
    pub fn format_run_artifacts_summary(&self) -> String {
        let mut out = String::new();
        out.push_str("\n\x1b[1;34m┌─ Run Artifacts ──────────────────────────────────────────────────────────\x1b[0m\n");
        if !self.explored_files.is_empty() {
            push_fmt(
                &mut out,
                format_args!(
                    "\x1b[1m│ Explored files ({}):\x1b[0m\n",
                    self.explored_files.len()
                ),
            );
            for f in self.explored_files.iter().take(MAX_PREVIEW_SUMMARY_ITEMS) {
                push_fmt(&mut out, format_args!("│   \x1b[36m•\x1b[0m {f}\n"));
            }
            if self.explored_files.len() > MAX_PREVIEW_SUMMARY_ITEMS {
                push_fmt(
                    &mut out,
                    format_args!(
                        "│   \x1b[90m... and {} more (inspect with /files)\x1b[0m\n",
                        self.explored_files.len() - MAX_PREVIEW_SUMMARY_ITEMS
                    ),
                );
            }
        }
        if !self.executed_scripts.is_empty() {
            push_fmt(
                &mut out,
                format_args!(
                    "\x1b[1m│ Executed scripts ({}):\x1b[0m\n",
                    self.executed_scripts.len()
                ),
            );
            for s in self.executed_scripts.iter().take(MAX_PREVIEW_SUMMARY_ITEMS) {
                let status_badge = if s.ok {
                    "\x1b[32mok\x1b[0m"
                } else {
                    "\x1b[31mfailed\x1b[0m"
                };
                let dur_secs = s.duration.as_secs_f32();
                push_fmt(
                    &mut out,
                    format_args!(
                        "│   \x1b[36m•\x1b[0m {} \x1b[90m[{status_badge}, {dur_secs:.1}s]\x1b[0m\n",
                        truncate_cmd(&s.command)
                    ),
                );
            }
            if self.executed_scripts.len() > MAX_PREVIEW_SUMMARY_ITEMS {
                push_fmt(
                    &mut out,
                    format_args!(
                        "│   \x1b[90m... and {} more (inspect with /scripts)\x1b[0m\n",
                        self.executed_scripts.len() - MAX_PREVIEW_SUMMARY_ITEMS
                    ),
                );
            }
        }
        if !self.edited_files.is_empty() {
            push_fmt(
                &mut out,
                format_args!(
                    "\x1b[1m│ Edited files ({}):\x1b[0m\n",
                    self.edited_files.len()
                ),
            );
            for f in self.edited_files.iter().take(MAX_PREVIEW_SUMMARY_ITEMS) {
                push_fmt(&mut out, format_args!("│   \x1b[32m•\x1b[0m {f}\n"));
            }
            if self.edited_files.len() > MAX_PREVIEW_SUMMARY_ITEMS {
                push_fmt(
                    &mut out,
                    format_args!(
                        "│   \x1b[90m... and {} more (inspect with /files)\x1b[0m\n",
                        self.edited_files.len() - MAX_PREVIEW_SUMMARY_ITEMS
                    ),
                );
            }
        }
        out.push_str(
            "│ \x1b[90mCommands: /scripts, /files, /noise, /artifacts, /unfold <id|all>\x1b[0m\n",
        );
        out.push_str("\x1b[1;34m└──────────────────────────────────────────────────────────────────────────\x1b[0m\n");
        out
    }

    /// Formats a complete table of executed scripts.
    #[must_use]
    pub fn format_scripts_table(&self) -> String {
        if self.executed_scripts.is_empty() {
            return "No executed scripts recorded in this session.".to_owned();
        }
        let mut out = format!(
            "\n\x1b[1mExecuted Scripts ({} total):\x1b[0m\n",
            self.executed_scripts.len()
        );
        for (i, s) in self.executed_scripts.iter().enumerate() {
            let status = if s.ok {
                "\x1b[32m[ok]\x1b[0m"
            } else {
                "\x1b[31m[failed]\x1b[0m"
            };
            let dur = s.duration.as_secs_f32();
            push_fmt(
                &mut out,
                format_args!("  {:>2}. {} {:>6.2}s  {}\n", i + 1, status, dur, s.command),
            );
        }
        out
    }

    /// Formats a complete list of explored and edited files.
    #[must_use]
    pub fn format_files_list(&self) -> String {
        let mut out = String::new();
        push_fmt(
            &mut out,
            format_args!(
                "\n\x1b[1mExplored Files ({} total):\x1b[0m\n",
                self.explored_files.len()
            ),
        );
        if self.explored_files.is_empty() {
            out.push_str("  (none)\n");
        } else {
            for f in &self.explored_files {
                push_fmt(&mut out, format_args!("  • {f}\n"));
            }
        }

        push_fmt(
            &mut out,
            format_args!(
                "\n\x1b[1mEdited Files ({} total):\x1b[0m\n",
                self.edited_files.len()
            ),
        );
        if self.edited_files.is_empty() {
            out.push_str("  (none)\n");
        } else {
            for f in &self.edited_files {
                push_fmt(&mut out, format_args!("  • {f}\n"));
            }
        }
        out
    }

    /// Folds completed tool steps.
    pub fn fold_step(&mut self, target: &str) -> String {
        if self.steps.is_empty() {
            return "No tool steps recorded in this session.".to_owned();
        }
        let mut count = 0usize;
        for s in &mut self.steps {
            if target == TARGET_ALL || s.id.as_str() == target {
                s.is_folded = true;
                count = count.saturating_add(1);
            }
        }
        format!("Folded {count} tool step(s).")
    }

    /// Unfolds a tool step to inspect full args and results, marking matched steps as unfolded (`is_folded = false`).
    pub fn unfold_step(&mut self, target: &str) -> String {
        if self.steps.is_empty() {
            return "No tool steps recorded in this session.".to_owned();
        }
        let mut out = String::new();
        for s in &mut self.steps {
            if target == TARGET_ALL || s.id.as_str() == target {
                s.is_folded = false;
                push_fmt(
                    &mut out,
                    format_args!(
                        "\n\x1b[1m[Step {}] {}\x1b[0m (ok={}, {:.2}s):\nArgs: {}\nResult: {}\n",
                        s.id.as_str(),
                        s.name.as_str(),
                        s.ok,
                        s.duration.as_secs_f32(),
                        s.args,
                        s.result
                    ),
                );
            }
        }
        if out.is_empty() {
            format!("No step found matching target '{target}'. Use /unfold all to view all steps.")
        } else {
            out
        }
    }
}

static SESSION_TRACKER: std::sync::RwLock<Option<TurnToolTracker>> = std::sync::RwLock::new(None);

/// Updates the session-wide tool tracker with completed turn activity.
pub fn update_session_tracker(tracker: TurnToolTracker) {
    match SESSION_TRACKER.write() {
        Ok(mut lock) => {
            if let Some(existing) = lock.as_mut() {
                existing.merge(tracker);
            } else {
                *lock = Some(tracker);
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in update_session_tracker");
        }
    }
}

/// Folds tool step(s) in place on the session-wide tool tracker without duplicating existing steps.
#[must_use]
pub fn fold_session_step(target: &str) -> Option<String> {
    match SESSION_TRACKER.write() {
        Ok(mut lock) => lock.as_mut().map(|tracker| tracker.fold_step(target)),
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in fold_session_step");
            None
        }
    }
}

/// Unfolds tool step(s) in place on the session-wide tool tracker without duplicating existing steps.
#[must_use]
pub fn unfold_session_step(target: &str) -> Option<String> {
    match SESSION_TRACKER.write() {
        Ok(mut lock) => lock.as_mut().map(|tracker| tracker.unfold_step(target)),
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in unfold_session_step");
            None
        }
    }
}

/// Replaces or clears the session-wide tool tracker (used by deterministic unit tests).
pub fn set_session_tracker(tracker: Option<TurnToolTracker>) {
    match SESSION_TRACKER.write() {
        Ok(mut lock) => *lock = tracker,
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in set_session_tracker");
        }
    }
}

/// Retrieves a clone of the current session tool tracker.
#[must_use]
pub fn get_session_tracker() -> Option<TurnToolTracker> {
    match SESSION_TRACKER.read() {
        Ok(guard) => guard.clone(),
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in get_session_tracker");
            None
        }
    }
}

/// Returns the current session-wide tool noise mode.
#[must_use]
pub fn get_session_noise() -> ToolNoiseMode {
    match SESSION_TRACKER.read() {
        Ok(guard) => guard
            .as_ref()
            .map_or(ToolNoiseMode::Compact, |t| t.noise_mode),
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in get_session_noise");
            ToolNoiseMode::Compact
        }
    }
}

/// Alias for [`get_session_noise`].
#[must_use]
pub fn session_noise() -> ToolNoiseMode {
    get_session_noise()
}

/// Sets the session-wide tool noise mode (`Compact` or `Verbose`).
pub fn set_session_noise(mode: ToolNoiseMode) {
    match SESSION_TRACKER.write() {
        Ok(mut lock) => {
            let tracker = lock.get_or_insert_with(TurnToolTracker::new);
            tracker.noise_mode = mode;
        }
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in set_session_noise");
        }
    }
}

/// Toggles the session-wide tool noise mode between Compact and Verbose.
pub fn toggle_session_noise() -> ToolNoiseMode {
    match SESSION_TRACKER.write() {
        Ok(mut lock) => {
            let tracker = lock.get_or_insert_with(TurnToolTracker::new);
            tracker.noise_mode = match tracker.noise_mode {
                ToolNoiseMode::Compact => ToolNoiseMode::Verbose,
                ToolNoiseMode::Verbose => ToolNoiseMode::Compact,
            };
            tracker.noise_mode
        }
        Err(err) => {
            tracing::warn!(error = %err, "SESSION_TRACKER lock poisoned in toggle_session_noise");
            ToolNoiseMode::Compact
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fold_and_unfold_session_step_do_not_duplicate_steps() {
        let mut tracker = TurnToolTracker::new();
        let id = flm_agent::ToolCallId::new("step_1");
        tracker.record_tool_call(
            id.clone(),
            flm_chat::ToolName::new("run_command"),
            r#"{"CommandLine":"echo ok"}"#.to_owned(),
        );
        tracker.record_tool_result(
            &id,
            true,
            "ok".to_owned(),
            std::time::Duration::from_millis(10),
        );
        set_session_tracker(Some(tracker));

        let unfolded_out = unfold_session_step("step_1").expect("tracker present");
        assert!(unfolded_out.contains("echo ok"));
        let snap_after_unfold = get_session_tracker().expect("tracker present");
        assert_eq!(snap_after_unfold.steps.len(), 1);
        assert!(!snap_after_unfold.steps[0].is_folded);

        let folded_out = fold_session_step("step_1").expect("tracker present");
        assert_eq!(folded_out, "Folded 1 tool step(s).");
        let snap_after_fold = get_session_tracker().expect("tracker present");
        assert_eq!(
            snap_after_fold.steps.len(),
            1,
            "folding must mutate SESSION_TRACKER in place without duplicating steps"
        );
        assert!(snap_after_fold.steps[0].is_folded);
    }

    #[test]
    fn test_models_disk_usage_formatting_and_status_seven_tier_parity() {
        assert_eq!(
            crate::cmd::models_cmd::format_local_model_disk_usage(512 * 1024, 0),
            "512 KB"
        );
        assert_eq!(
            crate::cmd::models_cmd::format_local_model_disk_usage(128, 0),
            "1 KB"
        );
        assert_eq!(
            crate::cmd::models_cmd::format_local_model_disk_usage(4 * 1024 * 1024, 4),
            "4 MB"
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg_path = tmp.path().join("agent.toml");
        std::fs::write(&cfg_path, "").expect("write empty agent.toml");
        let status =
            crate::cmd::status_cmd::probe_models_status(&tmp.path().join("models"), &cfg_path);
        let slots: Vec<&str> = status.tiers.iter().map(|t| t.slot.as_str()).collect();
        assert_eq!(
            slots,
            vec![
                "tiny",
                "small",
                "medium",
                "large",
                "xlarge",
                "small_cloud",
                "large_cloud"
            ]
        );
        for cloud_slot in ["small_cloud", "large_cloud"] {
            let tier = status
                .tiers
                .iter()
                .find(|t| t.slot == cloud_slot)
                .expect("cloud slot present");
            assert!(tier.model_id.is_none());
            assert_eq!(
                tier.source, "unassigned",
                "unassigned cloud slot `{}` must report source `unassigned`",
                tier.slot
            );
        }

        std::fs::write(
            &cfg_path,
            "[model_tiers.active]\ntiny = \"os/apple-foundation-models\"\nsmall = \"qwen3.5-4b\"\nsmall_cloud = \"google/gemini-2.5-flash\"\n",
        )
        .expect("write agent.toml");
        let assigned_status =
            crate::cmd::status_cmd::probe_models_status(&tmp.path().join("models"), &cfg_path);
        let tiny = assigned_status
            .tiers
            .iter()
            .find(|t| t.slot == "tiny")
            .expect("tiny slot");
        assert_eq!(tiny.source, "os");
        let small = assigned_status
            .tiers
            .iter()
            .find(|t| t.slot == "small")
            .expect("small slot");
        assert_eq!(small.source, "local");
        let small_cloud = assigned_status
            .tiers
            .iter()
            .find(|t| t.slot == "small_cloud")
            .expect("small_cloud slot");
        assert_eq!(small_cloud.source, "remote");
        let large_cloud = assigned_status
            .tiers
            .iter()
            .find(|t| t.slot == "large_cloud")
            .expect("large_cloud slot");
        assert_eq!(large_cloud.source, "unassigned");
    }

    #[test]
    fn test_cluster_dispatch_skips_value_taking_global_flags() {
        let not_hijacked = crate::cmd::cluster::try_dispatch_cluster_or_pair_cli([
            "flm",
            "--worktree",
            "cluster",
            "status",
        ])
        .expect("worktree flag with value `cluster` must not hijack `flm status`");
        assert!(not_hijacked.is_none());

        let handled = crate::cmd::cluster::try_dispatch_cluster_or_pair_cli([
            "flm",
            "--backend",
            "cpu",
            "--quiet",
            "cluster",
            "status",
        ])
        .expect("`flm --backend cpu cluster status` must dispatch cleanly");
        assert_eq!(handled, Some(()));
    }

    #[tokio::test]
    async fn test_tui_slash_routing_models_word_boundary_and_non_shadowing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = flm_chat::ChatConfig::new(tmp.path());
        let app = flm_chat::ChatApp::open(
            cfg,
            std::sync::Arc::new(flm_chat::HeadlessNoopBackend::new()),
        )
        .await
        .expect("open ChatApp");
        let conv_id = app
            .create(flm_chat::PresetId::assistant())
            .await
            .expect("create conv");
        let ws = flm_agent::SharedWorkspaceContext::new(
            flm_agent::WorkspaceContext::new(tmp.path()).expect("ws ctx"),
        );

        let models_switch = crate::cmd::tui_dashboard::dispatch_chat_app_slash_command(
            &app,
            &conv_id,
            "/MODELS auto",
            &ws,
        )
        .await
        .expect("dispatch /MODELS")
        .expect("handled /MODELS");
        assert!(
            models_switch.contains("Switched active model to `auto`"),
            "unexpected /MODELS output: {models_switch}"
        );

        let tools = app.tools();
        let exec_ctx = tools.execution_context();
        let export_delegated = crate::cmd::tui_dashboard::dispatch_repl_parity_slash_command(
            "/export markdown",
            app.store_dir(),
            exec_ctx,
            &ws,
        )
        .await
        .expect("/export markdown check");
        assert!(export_delegated.is_none());

        let perms_profile_delegated =
            crate::cmd::tui_dashboard::dispatch_repl_parity_slash_command(
                "/permissions readonly",
                app.store_dir(),
                exec_ctx,
                &ws,
            )
            .await
            .expect("/permissions readonly check");
        assert!(perms_profile_delegated.is_none());

        let schedule_human_delegated =
            crate::cmd::tui_dashboard::dispatch_repl_parity_slash_command(
                "/schedule 5m check health",
                app.store_dir(),
                exec_ctx,
                &ws,
            )
            .await
            .expect("/schedule 5m check");
        assert!(schedule_human_delegated.is_none());
    }
}
