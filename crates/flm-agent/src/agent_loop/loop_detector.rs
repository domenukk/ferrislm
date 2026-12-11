#![forbid(unsafe_code)]
//! Loop and cycle repetition detection for agent turns.
//!
//! Signatures hash the tool name, the canonicalised arguments, and the current
//! [`WorkspaceEpoch`]: re-running an identical call after a successful mutating tool (an edit, a
//! write, a shell command) is progress, not a loop. The first repetition inside one epoch yields a
//! [`LoopVerdict::Nudge`] so the model gets a corrective observation; only a repetition after the
//! nudge budget is spent aborts the turn (`L164.B.2`).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::agent_loop::budgets::FinishReason;

/// Maximum number of times an identical tool call signature may be invoked across a turn.
pub const MAX_IDENTICAL_TOOL_CALLS: usize = 3;

/// Repetitions answered with a corrective nudge before [`LoopDetector::check`] aborts the turn.
pub const MAX_LOOP_NUDGES: usize = 1;

/// Recursively sorts JSON object keys lexicographically and canonicalizes values via [`llm_tool::canonical_json`].
#[must_use]
pub fn canonical_json(value: &serde_json::Value) -> serde_json::Value {
    llm_tool::canonical_json(value)
}

/// Produces a deterministic SHA-256 hash of a tool name and its canonicalized JSON arguments.
#[must_use]
pub fn compute_tool_call_hash(tool_name: &str, args: &serde_json::Value) -> [u8; 32] {
    compute_tool_call_hash_in_epoch(tool_name, args, WorkspaceEpoch::INITIAL)
}

/// Produces a deterministic SHA-256 hash of a tool name, its canonicalized JSON arguments, and the
/// workspace mutation `epoch` in which it was issued.
#[must_use]
pub fn compute_tool_call_hash_in_epoch(
    tool_name: &str,
    args: &serde_json::Value,
    epoch: WorkspaceEpoch,
) -> [u8; 32] {
    let canonical = canonical_json(args);
    let mut hasher = Sha256::new();
    hasher.update(tool_name.as_bytes());
    hasher.update(b":");
    hasher.update(canonical.to_string().as_bytes());
    hasher.update(b":");
    hasher.update(epoch.0.to_le_bytes());
    hasher.finalize().into()
}

/// Signature representing a hashed tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ToolCallSignature(pub [u8; 32]);

/// Monotonic counter of successful workspace-mutating tool executions within a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct WorkspaceEpoch(u64);

impl WorkspaceEpoch {
    /// Epoch before any mutating tool ran.
    pub const INITIAL: Self = Self(0);

    /// Returns the raw epoch counter.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Outcome of [`LoopDetector::check`] for one proposed tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoopVerdict {
    /// Not a repetition; the call was recorded and may execute.
    Fresh,
    /// A repetition inside the current epoch; do not execute, return a corrective observation.
    Nudge {
        /// Diagnostic description of the detected repetition.
        details: String,
    },
    /// A repetition after the nudge budget was spent; terminate the turn.
    Abort(FinishReason),
}

/// Maximum consecutive/same-epoch top-of-file reads of the exact same path before nudging.
pub const MAX_SAME_FILE_READS_PER_EPOCH: usize = 2;

const READ_FILE_TOOL_NAMES: &[&str] = &["read_file", "file_read"];
const PATH_ARG_KEY: &str = "path";
const START_LINE_ARG_KEY: &str = "start_line";

/// Signature for a top-of-file read (`read_file` / `file_read`) ignoring jittered optional args
/// such as `max_bytes`, `end_line`, or `numbered` within a single [`WorkspaceEpoch`].
#[derive(Debug, Clone, PartialEq, Eq)]
struct FileReadTarget {
    path: String,
    epoch: WorkspaceEpoch,
}

fn extract_top_of_file_read_target(
    tool_name: &str,
    args: &serde_json::Value,
    epoch: WorkspaceEpoch,
) -> Option<FileReadTarget> {
    if !READ_FILE_TOOL_NAMES.contains(&tool_name) {
        return None;
    }
    let obj = args.as_object()?;
    let path = obj.get(PATH_ARG_KEY).and_then(serde_json::Value::as_str)?;
    if path.is_empty() {
        return None;
    }
    let start_line = obj.get(START_LINE_ARG_KEY).and_then(|v| {
        if let Some(n) = v.as_u64() {
            return Some(n);
        }
        let raw = v.as_str()?.trim();
        match raw.parse::<u64>() {
            Ok(n) => Some(n),
            Err(err) => {
                tracing::debug!(error = %err, raw, "Ignoring non-numeric start_line in loop detector");
                None
            }
        }
    });
    if start_line.is_some_and(|line| line > 1) {
        return None;
    }
    Some(FileReadTarget {
        path: path.to_owned(),
        epoch,
    })
}

/// Cycle and repetition detector for preventing agent execution loops.
#[derive(Debug, Clone)]
pub struct LoopDetector {
    history: Vec<ToolCallSignature>,
    file_reads: Vec<FileReadTarget>,
    epoch: WorkspaceEpoch,
    nudges_remaining: usize,
}

impl Default for LoopDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopDetector {
    /// Creates a new empty loop detector.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            history: Vec::new(),
            file_reads: Vec::new(),
            epoch: WorkspaceEpoch::INITIAL,
            nudges_remaining: MAX_LOOP_NUDGES,
        }
    }

    /// Clears the history, the epoch, and restores the nudge budget.
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Returns the number of recorded tool invocations.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.history.len()
    }

    /// Returns `true` if no tool calls have been recorded.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// Returns the current workspace mutation epoch.
    #[must_use]
    pub const fn epoch(&self) -> WorkspaceEpoch {
        self.epoch
    }

    /// Records that a workspace-mutating tool succeeded; later identical calls hash differently.
    pub const fn note_workspace_mutation(&mut self) {
        self.epoch = self.epoch.next();
    }

    /// Nudge-first loop check used by [`super::AgentLoop`]: records fresh calls, answers the first
    /// [`MAX_LOOP_NUDGES`] repetitions with [`LoopVerdict::Nudge`], then aborts.
    pub fn check(&mut self, tool_name: &str, args: &serde_json::Value) -> LoopVerdict {
        let sig = self.signature(tool_name, args);
        let read_target = extract_top_of_file_read_target(tool_name, args, self.epoch);
        let repeated_read_detail = read_target.as_ref().and_then(|target| {
            let count = self.file_reads.iter().filter(|prev| *prev == target).count();
            (count >= MAX_SAME_FILE_READS_PER_EPOCH).then(|| {
                format!(
                    "repeated '{tool_name}' on unchanged file '{}' ({} times without editing); proceed to the next step",
                    target.path,
                    count + 1
                )
            })
        });
        match self
            .detect_repetition(sig, tool_name)
            .or(repeated_read_detail)
        {
            None => {
                self.history.push(sig);
                if let Some(target) = read_target {
                    self.file_reads.push(target);
                }
                LoopVerdict::Fresh
            }
            Some(details) if self.nudges_remaining > 0 => {
                self.nudges_remaining = self.nudges_remaining.saturating_sub(1);
                LoopVerdict::Nudge { details }
            }
            Some(details) => LoopVerdict::Abort(FinishReason::LoopDetected { details }),
        }
    }

    /// Strict loop check: any repetition is an immediate error, no nudge is granted.
    ///
    /// # Errors
    ///
    /// Returns [`FinishReason::LoopDetected`] if a consecutive duplicate, 2-cycle,
    /// 3-cycle, or frequency threshold is violated.
    pub fn check_and_record(
        &mut self,
        tool_name: &str,
        args: &serde_json::Value,
    ) -> Result<(), FinishReason> {
        let sig = self.signature(tool_name, args);
        if let Some(details) = self.detect_repetition(sig, tool_name) {
            return Err(FinishReason::LoopDetected { details });
        }
        self.history.push(sig);
        Ok(())
    }

    fn signature(&self, tool_name: &str, args: &serde_json::Value) -> ToolCallSignature {
        ToolCallSignature(compute_tool_call_hash_in_epoch(tool_name, args, self.epoch))
    }

    fn detect_repetition(&self, sig: ToolCallSignature, tool_name: &str) -> Option<String> {
        let n = self.history.len();
        let back = |offset: usize| self.history.get(n.saturating_sub(offset));

        // 1. Consecutive duplicate (k = 1).
        if self.history.last() == Some(&sig) {
            return Some(format!(
                "consecutive duplicate tool call detected for '{tool_name}'"
            ));
        }

        // 2. 2-cycle ([A, B, A] + B).
        if n >= 3 && back(3) == back(1) && back(2) == Some(&sig) {
            return Some(format!(
                "repeating 2-step cycle detected ending with tool '{tool_name}'"
            ));
        }

        // 3. 3-cycle ([A, B, C, A, B] + C).
        if n >= 5 && back(5) == back(2) && back(4) == back(1) && back(3) == Some(&sig) {
            return Some(format!(
                "repeating 3-step cycle detected ending with tool '{tool_name}'"
            ));
        }

        // 4. Maximum identical occurrences across the turn.
        let occurrences = self.history.iter().filter(|&&h| h == sig).count();
        (occurrences >= MAX_IDENTICAL_TOOL_CALLS).then(|| {
            format!(
                "maximum identical invocations limit ({MAX_IDENTICAL_TOOL_CALLS}) exceeded for tool '{tool_name}'"
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Serialize)]
    struct TestReadArgs<'a> {
        path: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        start_line: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        end_line: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_bytes: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        numbered: Option<bool>,
    }

    fn read_args(
        path: &str,
        start_line: Option<u64>,
        end_line: Option<u64>,
        max_bytes: Option<u64>,
        numbered: Option<bool>,
    ) -> serde_json::Value {
        serde_json::to_value(TestReadArgs {
            path,
            start_line,
            end_line,
            max_bytes,
            numbered,
        })
        .expect("serialize TestReadArgs")
    }

    #[test]
    fn repeated_top_of_file_reads_with_jittered_args_trigger_nudge_then_abort_until_mutation() {
        let mut detector = LoopDetector::new();
        assert_eq!(
            detector.check("read_file", &read_args("calc.py", None, None, None, None)),
            LoopVerdict::Fresh
        );
        assert_eq!(
            detector.check(
                "read_file",
                &read_args("calc.py", Some(1), Some(10), Some(10), None)
            ),
            LoopVerdict::Fresh
        );
        // 3rd top-of-file read on unchanged file with different optional args -> Nudge!
        assert!(matches!(
            detector.check(
                "read_file",
                &read_args("calc.py", Some(1), Some(5), Some(5), None)
            ),
            LoopVerdict::Nudge { .. }
        ));
        // 4th top-of-file read after nudge budget spent -> Abort!
        assert!(matches!(
            detector.check(
                "read_file",
                &read_args("calc.py", None, None, None, Some(false))
            ),
            LoopVerdict::Abort(FinishReason::LoopDetected { .. })
        ));
        // Pagination further down the same file (start_line > 1) is NOT flagged as a top-of-file loop.
        let mut paging = LoopDetector::new();
        for start in [1_u64, 51, 101, 151] {
            assert_eq!(
                paging.check(
                    "read_file",
                    &read_args("large.rs", Some(start), None, None, None)
                ),
                LoopVerdict::Fresh
            );
        }
        // After a workspace mutation, re-reading the same file starts fresh.
        detector.note_workspace_mutation();
        assert_eq!(
            detector.check("read_file", &read_args("calc.py", None, None, None, None)),
            LoopVerdict::Fresh
        );
    }
}
