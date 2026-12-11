#![forbid(unsafe_code)]
//! Golden transcript execution harness and deterministic line-by-line verifier.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{
    agent_loop::{AgentLoop, AgentLoopEvent, AgentOutcome, FinishReason},
    backend::InferenceBackend,
    message::Message,
    task::{TaskError, TaskRecord, TaskStore},
};

/// Strongly typed DTO for normalized transcript agent loop events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum NormalizedEventDto<'a> {
    /// Step and phase transition.
    PhaseTransition {
        /// Loop step counter.
        step: usize,
        /// Execution phase.
        phase: String,
    },
    /// Incremental content token chunk.
    TokenChunk {
        /// Text segment.
        text: &'a str,
    },
    /// Incremental reasoning thought token chunk.
    ReasoningChunk {
        /// Reasoning text segment.
        text: &'a str,
    },
    /// Agent yielding execution.
    Yielded,
    /// Tool invocation started.
    ToolExecutionStarted {
        /// Name of the invoked tool.
        name: &'a str,
    },
    /// Tool invocation completed.
    ToolExecutionCompleted {
        /// Name of the completed tool.
        name: &'a str,
        /// Whether tool execution produced an error.
        is_error: bool,
        /// Provenance rating string.
        provenance: String,
    },
    /// Context window compaction started event.
    ContextCompactionStarted {
        /// Token count prior to compaction.
        before_tokens: u32,
        /// Available context token budget.
        available_tokens: u32,
        /// Number of older turns scheduled for summarization/eviction.
        candidate_turns: u32,
        /// Maximum output token budget allocated exclusively for the LLM prose summary.
        summary_token_budget: u32,
    },
    /// Context window compaction event.
    ContextCompacted {
        /// Token count prior to compaction.
        before_tokens: u32,
        /// Token count after compaction.
        after_tokens: u32,
        /// Number of turns evicted.
        evicted_turns: u32,
        /// Number of individual messages removed.
        removed_messages: u32,
        /// Whether a summary message was inserted.
        summary_generated: bool,
    },
}

/// Strongly typed DTO for final transcript finish outcome event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinishedEventDto {
    /// Event name tag, always "finished".
    pub event: &'static str,
    /// Reason string representation.
    pub reason: String,
    /// Total steps executed.
    pub steps: usize,
    /// Total tool calls executed.
    pub tool_calls: usize,
}

/// Serializes an [`AgentLoopEvent`] into a normalized, deterministic JSON representation.
#[must_use]
pub fn normalize_event_to_json(event: &AgentLoopEvent) -> serde_json::Value {
    let dto = match event {
        AgentLoopEvent::PhaseTransition { step, phase } => NormalizedEventDto::PhaseTransition {
            step: *step,
            phase: format!("{phase:?}"),
        },
        AgentLoopEvent::TokenChunk(chunk) => NormalizedEventDto::TokenChunk { text: chunk },
        AgentLoopEvent::ReasoningChunk(chunk) => NormalizedEventDto::ReasoningChunk { text: chunk },
        AgentLoopEvent::Yielded(_) => NormalizedEventDto::Yielded,
        AgentLoopEvent::ToolExecutionStarted { name, .. } => {
            NormalizedEventDto::ToolExecutionStarted {
                name: name.as_str(),
            }
        }
        AgentLoopEvent::ToolExecutionCompleted {
            name,
            is_error,
            provenance,
            ..
        } => NormalizedEventDto::ToolExecutionCompleted {
            name: name.as_str(),
            is_error: *is_error,
            provenance: provenance.to_string(),
        },
        AgentLoopEvent::ContextCompactionStarted {
            before_tokens,
            available_tokens,
            candidate_turns,
            summary_token_budget,
        } => NormalizedEventDto::ContextCompactionStarted {
            before_tokens: *before_tokens,
            available_tokens: *available_tokens,
            candidate_turns: *candidate_turns,
            summary_token_budget: *summary_token_budget,
        },
        AgentLoopEvent::ContextCompacted(c) => NormalizedEventDto::ContextCompacted {
            before_tokens: c.before_tokens,
            after_tokens: c.after_tokens,
            evicted_turns: c.evicted_turns,
            removed_messages: c.removed_messages,
            summary_generated: c.summary_generated,
        },
    };
    serde_json::to_value(&dto).unwrap_or_else(|err| {
        tracing::error!("Failed to serialize NormalizedEventDto: {err}");
        serde_json::Value::Object(serde_json::Map::new())
    })
}

/// Serializes outcome to final finish event.
#[must_use]
pub fn normalize_outcome_to_json(outcome: &AgentOutcome) -> serde_json::Value {
    let reason_str = match &outcome.finish_reason {
        FinishReason::Stop => "Stop".to_owned(),
        FinishReason::Length => "Length".to_owned(),
        FinishReason::ToolCalls => "ToolCalls".to_owned(),
        FinishReason::ContentFilter => "ContentFilter".to_owned(),
        FinishReason::LoopDetected { details } => format!("LoopDetected({details})"),
        FinishReason::Timeout => "Timeout".to_owned(),
        FinishReason::BudgetExceeded(kind) => format!("BudgetExceeded({kind})"),
        FinishReason::Cancelled => "Cancelled".to_owned(),
        FinishReason::MalformedToolCalls { attempts } => {
            format!("MalformedToolCalls({attempts})")
        }
        FinishReason::Error(err) => format!("Error({err})"),
    };

    let dto = FinishedEventDto {
        event: "finished",
        reason: reason_str,
        steps: outcome.stats.steps,
        tool_calls: outcome.stats.tool_calls,
    };
    serde_json::to_value(&dto).unwrap_or_else(|err| {
        tracing::error!("Failed to serialize FinishedEventDto: {err}");
        serde_json::Value::Object(serde_json::Map::new())
    })
}

/// Harness for executing deterministic agent runs and comparing against golden transcripts.
#[derive(Debug, Default, Clone)]
pub struct TranscriptHarness;

impl TranscriptHarness {
    /// Creates a new `TranscriptHarness`.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes an agent loop run collecting all events in serialized JSONL format.
    pub async fn run_transcript(
        &self,
        agent_loop: &AgentLoop,
        backend: &dyn InferenceBackend,
        messages: Vec<Message>,
    ) -> (AgentOutcome, Vec<String>) {
        let mut lines = Vec::new();
        let outcome = agent_loop
            .run_with_events(backend, messages, |event| {
                let json_val = normalize_event_to_json(&event);
                match serde_json::to_string(&json_val) {
                    Ok(line) => lines.push(line),
                    Err(err) => {
                        tracing::error!(
                            "failed serializing normalized transcript event to JSON: {err}"
                        );
                    }
                }
            })
            .await;

        let outcome_val = normalize_outcome_to_json(&outcome);
        match serde_json::to_string(&outcome_val) {
            Ok(line) => lines.push(line),
            Err(err) => {
                tracing::error!("failed serializing normalized outcome event to JSON: {err}");
            }
        }

        (outcome, lines)
    }

    /// Executes a durable agent loop run collecting all events in serialized JSONL format.
    ///
    /// # Errors
    ///
    /// Returns [`TaskError`] if checkpoint synchronization fails.
    pub async fn run_transcript_durable<S: TaskStore>(
        &self,
        agent_loop: &AgentLoop,
        backend: &dyn InferenceBackend,
        task: &mut TaskRecord,
        store: &S,
    ) -> Result<(AgentOutcome, Vec<String>), TaskError> {
        let mut lines = Vec::new();
        let outcome = agent_loop
            .run_durable(backend, task, store, |event| {
                let json_val = normalize_event_to_json(&event);
                match serde_json::to_string(&json_val) {
                    Ok(line) => lines.push(line),
                    Err(err) => {
                        tracing::error!(
                            "failed serializing normalized transcript event to JSON: {err}"
                        );
                    }
                }
            })
            .await?;

        let outcome_val = normalize_outcome_to_json(&outcome);
        match serde_json::to_string(&outcome_val) {
            Ok(line) => lines.push(line),
            Err(err) => {
                tracing::error!("failed serializing normalized outcome event to JSON: {err}");
            }
        }

        Ok((outcome, lines))
    }

    /// Asserts that actual generated JSONL lines match expected golden lines exactly.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error message if line count or line contents differ.
    pub fn verify_lines(actual_lines: &[String], expected_jsonl: &str) -> Result<(), String> {
        let expected_lines: Vec<&str> = expected_jsonl
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();

        if actual_lines.len() != expected_lines.len() {
            return Err(format!(
                "transcript line count mismatch: expected {} lines, got {} lines.\nActual:\n{}",
                expected_lines.len(),
                actual_lines.len(),
                actual_lines.join("\n")
            ));
        }

        for (idx, (actual, expected)) in actual_lines.iter().zip(expected_lines.iter()).enumerate()
        {
            let actual_val: serde_json::Value = serde_json::from_str(actual)
                .map_err(|e| format!("line {idx}: failed parsing actual JSON '{actual}': {e}"))?;
            let expected_val: serde_json::Value = serde_json::from_str(expected).map_err(|e| {
                format!("line {idx}: failed parsing expected JSON '{expected}': {e}")
            })?;

            if actual_val != expected_val {
                return Err(format!(
                    "transcript mismatch at line {idx}:\nExpected: {expected}\nActual:   {actual}"
                ));
            }
        }

        Ok(())
    }

    /// Verifies actual lines against a golden file on disk.
    ///
    /// # Errors
    ///
    /// Returns an error if reading the file fails or if the transcript diff is non-empty.
    pub fn verify_file(actual_lines: &[String], path: &Path) -> Result<(), String> {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading golden file at '{}': {e}", path.display()))?;
        Self::verify_lines(actual_lines, &content)
    }
}
