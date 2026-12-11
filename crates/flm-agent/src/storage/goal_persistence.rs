#![forbid(unsafe_code)]
//! Durable `/goal` progress persistence and judge verdict history (`L72.E.4`).
//!
//! Persists goal identifier, natural-language statement, judge verdict history
//! ([`GoalJudgeVerdict`]), and iteration count across process restarts in a
//! [`DurableGoalLedger`], automatically projecting active and completed goals into
//! [`crate::activity_snapshot::AgentActivitySnapshot::goals`].

use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};

use crate::activity_snapshot::GoalSummary;

/// Single iteration verdict recorded by the `/goal` judge (`prompts/hooks/goal_judge.tmpl.md`, `L72.E.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalJudgeVerdict {
    /// 1-based iteration index evaluated by the judge.
    pub iteration: u32,
    /// Structured status string (`"Met"`, `"NotYetMet"`, `"Impossible"`).
    pub status: String,
    /// Whether this iteration satisfied the goal criteria.
    pub met: bool,
    /// Judge rationale or remaining checklist feedback.
    pub reason: String,
    /// Timestamp when the verdict was recorded in Unix milliseconds.
    pub evaluated_at_ms: u64,
}

/// Durable record of a `/goal` autonomous loop stored in [`DurableGoalLedger`] (`L72.E.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersistedGoalRecord {
    /// Unique goal identifier (`goal_<hex>`).
    pub goal_id: String,
    /// Owning agent run identifier.
    pub run_id: String,
    /// Natural-language goal statement.
    pub statement: String,
    /// Completed judge iterations so far.
    pub iteration_count: u32,
    /// Maximum allowed iterations before budget exhaustion.
    pub max_iterations: u32,
    /// Lifecycle status (`"active"`, `"satisfied"`, `"exhausted"`, `"impossible"`).
    pub status: String,
    /// Ordered history of all judge verdicts recorded for this goal.
    pub verdicts: Vec<GoalJudgeVerdict>,
    /// Last modification timestamp in Unix milliseconds.
    pub updated_at_ms: u64,
}

impl PersistedGoalRecord {
    /// Converts this durable goal record into an [`crate::activity_snapshot::GoalSummary`]
    /// suitable for publishing in [`crate::activity_snapshot::AgentActivitySnapshot`] (`L72.E.4`).
    #[must_use]
    pub fn to_summary(&self) -> GoalSummary {
        let latest_verdict = self
            .verdicts
            .last()
            .map(|v| format!("[iter {} {}] {}", v.iteration, v.status, v.reason));
        GoalSummary {
            goal_id: self.goal_id.clone(),
            statement: self.statement.clone(),
            iteration_count: self.iteration_count,
            max_iterations: self.max_iterations,
            status: self.status.clone(),
            latest_verdict,
            verdict_history: self.verdicts.clone(),
        }
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct LedgerDiskFormat {
    goals: BTreeMap<String, PersistedGoalRecord>,
}

/// Crash-safe persistent ledger storing `/goal` progress and judge verdicts (`L72.E.4`).
#[derive(Debug, Clone, Default)]
pub struct DurableGoalLedger {
    path: Option<PathBuf>,
    inner: Arc<Mutex<LedgerDiskFormat>>,
}

impl DurableGoalLedger {
    /// Creates an in-memory [`DurableGoalLedger`] (useful for unit tests without a filesystem path).
    #[must_use]
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// Opens or initializes a file-backed [`DurableGoalLedger`] at `path`, loading any existing
    /// persisted goals and their verdict histories (`L72.E.4`).
    ///
    /// # Errors
    /// Returns an [`io::Error`] if reading or parsing an existing ledger file fails.
    pub fn open(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let disk = if path.exists() {
            let raw = fs::read_to_string(&path)?;
            if raw.trim().is_empty() {
                LedgerDiskFormat::default()
            } else {
                serde_json::from_str::<LedgerDiskFormat>(&raw)
                    .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?
            }
        } else {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            LedgerDiskFormat::default()
        };

        Ok(Self {
            path: Some(path),
            inner: Arc::new(Mutex::new(disk)),
        })
    }

    /// Returns the backing file path, if any.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Registers a new `/goal` or overwrites an existing one and flushes to disk (`L72.E.4`).
    ///
    /// # Errors
    /// Returns an [`io::Error`] if the atomic disk flush fails.
    pub fn register_goal(
        &self,
        goal_id: impl Into<String>,
        run_id: impl Into<String>,
        statement: impl Into<String>,
        max_iterations: u32,
        now_ms: u64,
    ) -> io::Result<PersistedGoalRecord> {
        let goal_id = goal_id.into();
        let record = PersistedGoalRecord {
            goal_id: goal_id.clone(),
            run_id: run_id.into(),
            statement: statement.into(),
            iteration_count: 0,
            max_iterations,
            status: "active".to_owned(),
            verdicts: Vec::new(),
            updated_at_ms: now_ms,
        };
        let snapshot = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.goals.insert(goal_id, record.clone());
            guard.clone()
        };
        self.flush_locked(&snapshot)?;
        Ok(record)
    }

    /// Appends a judge verdict for `goal_id`, increments `iteration_count`, updates the lifecycle
    /// `status` (`"satisfied"` if `met`, `"exhausted"` if `iteration_count >= max_iterations`),
    /// and atomically persists the ledger to disk (`L72.E.4`).
    ///
    /// # Errors
    /// Returns an [`io::Error`] if `goal_id` does not exist or if the atomic disk flush fails.
    pub fn record_verdict(
        &self,
        goal_id: &str,
        status: impl Into<String>,
        met: bool,
        reason: impl Into<String>,
        now_ms: u64,
    ) -> io::Result<PersistedGoalRecord> {
        let (updated, snapshot) = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let record = guard.goals.get_mut(goal_id).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("goal '{goal_id}' not found in DurableGoalLedger"),
                )
            })?;
            record.iteration_count = record.iteration_count.saturating_add(1);
            let status_str = status.into();
            let verdict = GoalJudgeVerdict {
                iteration: record.iteration_count,
                status: status_str.clone(),
                met,
                reason: reason.into(),
                evaluated_at_ms: now_ms,
            };
            record.verdicts.push(verdict);
            if met {
                "satisfied".clone_into(&mut record.status);
            } else if status_str.eq_ignore_ascii_case("impossible") {
                "impossible".clone_into(&mut record.status);
            } else if record.iteration_count >= record.max_iterations {
                "exhausted".clone_into(&mut record.status);
            } else {
                "active".clone_into(&mut record.status);
            }
            record.updated_at_ms = now_ms;
            let updated = record.clone();
            (updated, guard.clone())
        };
        self.flush_locked(&snapshot)?;
        Ok(updated)
    }

    /// Retrieves a persisted goal record by `goal_id`.
    #[must_use]
    pub fn get_goal(&self, goal_id: &str) -> Option<PersistedGoalRecord> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.goals.get(goal_id).cloned()
    }

    /// Lists all persisted goals in deterministic key order.
    #[must_use]
    pub fn list_goals(&self) -> Vec<PersistedGoalRecord> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.goals.values().cloned().collect()
    }

    /// Lists [`GoalSummary`] projections for all persisted goals.
    #[must_use]
    pub fn list_summaries(&self) -> Vec<GoalSummary> {
        self.list_goals()
            .iter()
            .map(PersistedGoalRecord::to_summary)
            .collect()
    }

    /// Renders the `/goal` judge evaluation prompt (`prompts/hooks/goal_judge.tmpl.md`) for `goal_id` (`L72.E.4`, `L75.K.2`).
    #[must_use]
    pub fn build_judge_prompt(&self, goal_id: &str, transcript: &str) -> Option<String> {
        let record = self.get_goal(goal_id)?;
        Some(crate::tool_prompts::render_goal_judge_prompt(
            &record.statement,
            transcript,
        ))
    }

    /// Expands a canonical slash command (`/goal`, `/plan`, `/changelog`, `/compact`, `/review`)
    /// using the compiled `md-tmpl` command/task templates (`L75.K.2`).
    #[must_use]
    pub fn expand_slash_command(command: &str, argument: &str) -> Option<String> {
        match command.trim() {
            "/goal" | "goal" => Some(crate::tool_prompts::render_command_goal_prompt(argument)),
            "/plan" | "plan" => Some(crate::tool_prompts::render_command_plan_prompt(argument)),
            "/changelog" | "changelog" => Some(
                crate::tool_prompts::render_command_changelog_prompt(argument),
            ),
            "/compact" | "compact" => {
                let max_tokens = argument.trim().parse::<usize>().unwrap_or_else(|err| {
                    tracing::debug!(error = %err, arg = argument, "failed to parse /compact max_tokens; defaulting to 512");
                    512
                });
                Some(crate::tool_prompts::render_command_compact_prompt(
                    max_tokens,
                ))
            }
            "/review" | "review" => Some(crate::tool_prompts::render_review_feedback_prompt(
                argument,
                crate::tool_prompts::ReviewVerdict::CommentOnly,
            )),
            _ => None,
        }
    }

    /// Renders a conversation history summarization prompt (`prompts/tasks/summarise.tmpl.md`) (`L75.K.2`).
    #[must_use]
    pub fn build_compaction_summary_prompt(turns: &[(&str, &str)]) -> String {
        let items: Vec<crate::prompts::summarise_task::ParamsTurnsItem> = turns
            .iter()
            .map(|(role, content)| {
                crate::prompts::summarise_task::ParamsTurnsItem::builder()
                    .role(*role)
                    .content(*content)
                    .build()
            })
            .collect();
        crate::prompts::render_summarise_prompt(&items)
    }

    fn flush_locked(&self, disk: &LedgerDiskFormat) -> io::Result<()> {
        let Some(ref path) = self.path else {
            return Ok(());
        };
        let serialized = serde_json::to_vec_pretty(disk)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
        flm_config::atomic_write_file(path, &serialized)
            .map_err(|err| io::Error::other(err.to_string()))
    }
}
