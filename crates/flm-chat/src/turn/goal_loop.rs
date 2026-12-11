#![forbid(unsafe_code)]
//! Session-scoped stop-hook `/goal` autonomous evaluation loop (`L78.D.1`, `agent_command_capabilities.md` §5.1).
//!
//! Driven by `prompts/hooks/goal_judge.tmpl.md` via [`flm_agent::tool_prompts::render_goal_judge_prompt`].

use serde::{Deserialize, Serialize};

use crate::error::ChatError;

/// Maximum character length permitted for a `/goal` condition statement (`L78.D.1`).
pub const MAX_GOAL_CONDITION_CHARS: usize = 4000;

/// Default maximum autonomous goal evaluation turns before auto-pausing (`L78.D.1`).
pub const DEFAULT_MAX_GOAL_EVALUATION_TURNS: u32 = 25;

/// Maximum consecutive zero-tool turns permitted during an active `/goal` loop before auto-pausing (`L78.D.1`).
pub const MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS: u8 = 3;

/// Leading CLI flag on `/goal set` setting a cumulative token spend budget.
pub const GOAL_FLAG_MAX_TOKENS: &str = "--max-tokens";

/// Leading CLI flag on `/goal set` setting a wall-clock timeout in minutes.
pub const GOAL_FLAG_TIMEOUT_MINS: &str = "--timeout-mins";

const MILLIS_PER_MINUTE: u64 = 60_000;

/// Subcommands supported by `/goal [set|edit|pause|resume|view|clear]` (`L78.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalCommand {
    /// Set a new goal condition and start active evaluation.
    Set {
        /// Goal condition statement (`<= MAX_GOAL_CONDITION_CHARS`).
        condition: String,
        /// Optional cumulative token spend ceiling (`--max-tokens <u64>`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_tokens: Option<u64>,
        /// Optional wall-clock timeout budget in minutes (`--timeout-mins <u64>`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout_mins: Option<u64>,
    },
    /// Edit the condition of an existing goal without resetting turn/token telemetry.
    Edit {
        /// Updated goal condition statement (`<= MAX_GOAL_CONDITION_CHARS`).
        condition: String,
    },
    /// Pause autonomous goal evaluation.
    Pause,
    /// Resume a paused or deferred goal.
    Resume,
    /// View current goal condition, status, turn count, token spend, and last verdict.
    View,
    /// Clear the active goal from session state.
    Clear,
}

/// Verdict status emitted by the `goal_judge` stop-hook evaluator (`L78.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalVerdictStatus {
    /// Objective is completely satisfied; return control to the user.
    Met,
    /// Objective is not yet satisfied; dispatch continuation turn with `<goal_feedback>`.
    NotYetMet,
    /// Objective is impossible given environment/constraints; halt and return control to the user.
    Impossible,
}

/// Structured evaluation result produced from `prompts/hooks/goal_judge.tmpl.md` (`L78.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalJudgeVerdict {
    /// Classifier verdict (`Met` | `NotYetMet` | `Impossible`).
    pub status: GoalVerdictStatus,
    /// Actionable guidance or halt reason extracted from the classifier response.
    #[serde(alias = "reason")]
    pub guidance_reason: String,
}

/// Lifecycle state of an [`ActiveGoalState`] (`L78.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalStatus {
    /// Actively evaluating at the end of each turn.
    Active,
    /// Turn reached `TurnComplete`, but `TaskOwnershipTree` / `AsyncToolRuntime` has active background tasks.
    DeferredAwaitingTasks,
    /// Paused by user `Stop`, rate-limit/auth error, or `MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS`.
    Paused {
        /// Explanation of why the goal was paused.
        reason: String,
    },
    /// Goal satisfied (`GoalVerdictStatus::Met`).
    Completed,
    /// Goal halted due to `GoalVerdictStatus::Impossible`.
    Halted {
        /// Reason the goal was deemed impossible.
        reason: String,
    },
}

/// Session-scoped `/goal` state persisted in `SessionState` (`L78.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveGoalState {
    /// Human objective statement (`<= MAX_GOAL_CONDITION_CHARS`).
    pub condition: String,
    /// Current lifecycle status.
    pub status: GoalStatus,
    /// Number of turns evaluated against `condition`.
    pub turns_evaluated: u32,
    /// Maximum turns allowed before auto-pausing.
    pub max_goal_turns: u32,
    /// Number of consecutive turns that executed zero tool calls.
    pub consecutive_no_tool_turns: u8,
    /// Cumulative tokens spent while this goal was active.
    pub token_spend: u64,
    /// Optional cumulative token spend cap (`--max-tokens <u64>`) before auto-pausing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Optional wall-clock timeout budget in minutes (`--timeout-mins <u64>`) before auto-pausing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_mins: Option<u64>,
    /// UTC epoch milliseconds when the active timeout window started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at_ms: Option<u64>,
    /// Most recent classifier verdict.
    pub last_verdict: Option<GoalJudgeVerdict>,
}

impl ActiveGoalState {
    /// Creates a new [`ActiveGoalState`] after validating `condition.chars.count <= MAX_GOAL_CONDITION_CHARS`.
    ///
    /// # Errors
    /// Returns [`ChatError::InvalidArgument`] if `condition` is empty or exceeds [`MAX_GOAL_CONDITION_CHARS`].
    pub fn new(condition: impl Into<String>) -> Result<Self, ChatError> {
        let condition = condition.into();
        let trimmed = condition.trim();
        if trimmed.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "goal condition cannot be empty".to_owned(),
            });
        }
        let char_count = trimmed.chars().count();
        if char_count > MAX_GOAL_CONDITION_CHARS {
            return Err(ChatError::InvalidArgument {
                reason: format!(
                    "goal condition length ({char_count} chars) exceeds MAX_GOAL_CONDITION_CHARS ({MAX_GOAL_CONDITION_CHARS})"
                ),
            });
        }
        Ok(Self {
            condition: trimmed.to_owned(),
            status: GoalStatus::Active,
            turns_evaluated: 0,
            max_goal_turns: DEFAULT_MAX_GOAL_EVALUATION_TURNS,
            consecutive_no_tool_turns: 0,
            token_spend: 0,
            max_tokens: None,
            timeout_mins: None,
            started_at_ms: None,
            last_verdict: None,
        })
    }

    /// Attaches optional token and wall-clock timeout budgets to this goal state.
    #[must_use]
    pub fn with_budgets(mut self, max_tokens: Option<u64>, timeout_mins: Option<u64>) -> Self {
        self.max_tokens = max_tokens;
        self.timeout_mins = timeout_mins;
        self.started_at_ms = timeout_mins
            .is_some()
            .then(crate::overview::current_timestamp_millis);
        self
    }

    /// Returns a human-readable pause reason if either the token or timeout budget is exhausted.
    #[must_use]
    pub fn budget_exhausted_reason(&self, now_ms: u64) -> Option<String> {
        if let Some(limit) = self.max_tokens
            && self.token_spend >= limit
        {
            return Some(format!(
                "reached max_tokens budget ({}/{limit})",
                self.token_spend
            ));
        }
        if let (Some(limit_mins), Some(started_ms)) = (self.timeout_mins, self.started_at_ms)
            && now_ms.saturating_sub(started_ms) >= limit_mins.saturating_mul(MILLIS_PER_MINUTE)
        {
            return Some(format!("reached timeout_mins budget ({limit_mins}m)"));
        }
        None
    }
}

/// Action taken by the turn-end stop-hook evaluator (`L78.D.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalTurnEndAction {
    /// Evaluation deferred until running background shells/subagents in `TaskOwnershipTree` complete.
    DeferredAwaitingTasks,
    /// Automatically dispatch a continuation turn with `<goal_feedback>{{guidance_reason}}</goal_feedback>`.
    ContinueNextTurn {
        /// Prompt string containing `<goal_feedback>{{guidance_reason}}</goal_feedback>`.
        feedback_prompt: String,
        /// Underlying classifier verdict.
        verdict: GoalJudgeVerdict,
    },
    /// Goal met (`ChatEvent::GoalCompleted`).
    Completed {
        /// Total turns evaluated.
        turns_evaluated: u32,
        /// Total tokens spent.
        token_spend: u64,
    },
    /// Goal halted (`ChatEvent::GoalHalted`).
    Halted {
        /// Reason the goal is impossible.
        reason: String,
    },
    /// Goal auto-paused (`Stop`, rate-limit, max turns, or `MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS`).
    Paused {
        /// Pause reason.
        reason: String,
    },
}

fn parse_positive_u64_flag(flag: &str, raw_value: &str) -> Result<u64, ChatError> {
    let parsed = raw_value
        .parse::<u64>()
        .map_err(|err| ChatError::InvalidArgument {
            reason: format!("invalid value `{raw_value}` for `{flag}`: {err}"),
        })?;
    if parsed == 0 {
        return Err(ChatError::InvalidArgument {
            reason: format!("`{flag}` must be greater than 0"),
        });
    }
    Ok(parsed)
}

fn consume_leading_goal_budget_flag<'a>(
    input: &'a str,
    flag: &str,
) -> Result<Option<(u64, &'a str)>, ChatError> {
    let Some(after_flag) = input.strip_prefix(flag) else {
        return Ok(None);
    };
    if after_flag.is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: format!("`{flag}` requires a positive integer value"),
        });
    }
    if let Some(after_eq) = after_flag.strip_prefix('=') {
        let split_idx = after_eq.find(char::is_whitespace).unwrap_or(after_eq.len());
        let val_str = &after_eq[..split_idx];
        if val_str.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: format!("`{flag}` requires a positive integer value"),
            });
        }
        let parsed = parse_positive_u64_flag(flag, val_str)?;
        return Ok(Some((parsed, after_eq[split_idx..].trim_start())));
    }
    if after_flag.starts_with(char::is_whitespace) {
        let after_ws = after_flag.trim_start();
        let split_idx = after_ws.find(char::is_whitespace).unwrap_or(after_ws.len());
        let val_str = &after_ws[..split_idx];
        if val_str.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: format!("`{flag}` requires a positive integer value"),
            });
        }
        let parsed = parse_positive_u64_flag(flag, val_str)?;
        return Ok(Some((parsed, after_ws[split_idx..].trim_start())));
    }
    Ok(None)
}

fn parse_goal_set_payload(raw_payload: &str) -> Result<GoalCommand, ChatError> {
    let mut rest = raw_payload.trim();
    let mut max_tokens: Option<u64> = None;
    let mut timeout_mins: Option<u64> = None;
    loop {
        if let Some((tokens, next)) = consume_leading_goal_budget_flag(rest, GOAL_FLAG_MAX_TOKENS)?
        {
            max_tokens = Some(tokens);
            rest = next;
            continue;
        }
        if let Some((mins, next)) = consume_leading_goal_budget_flag(rest, GOAL_FLAG_TIMEOUT_MINS)?
        {
            timeout_mins = Some(mins);
            rest = next;
            continue;
        }
        break;
    }
    let condition = rest.trim();
    if condition.is_empty() {
        return Err(ChatError::InvalidArgument {
            reason: "`/goal set` requires a non-empty goal condition".to_owned(),
        });
    }
    Ok(GoalCommand::Set {
        condition: condition.to_owned(),
        max_tokens,
        timeout_mins,
    })
}

/// Parses `/goal` CLI arguments into a structured [`GoalCommand`] (`L78.D.1`).
///
/// Supports optional leading budget flags `--max-tokens <u64>` and `--timeout-mins <u64>` on
/// `/goal set [--max-tokens N] [--timeout-mins M] <condition>`.
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if arguments are malformed.
pub fn parse_goal_command(raw_args: &str) -> Result<GoalCommand, ChatError> {
    let raw_trimmed = raw_args.trim();
    let trimmed = if raw_trimmed.eq_ignore_ascii_case("/goal") {
        ""
    } else if let Some(after_slash) = raw_trimmed.strip_prefix("/goal ") {
        after_slash.trim()
    } else {
        raw_trimmed
    };
    if trimmed.is_empty() || trimmed == "view" || trimmed == "status" {
        return Ok(GoalCommand::View);
    }
    if trimmed == "pause" {
        return Ok(GoalCommand::Pause);
    }
    if trimmed == "resume" {
        return Ok(GoalCommand::Resume);
    }
    if trimmed == "clear" || trimmed == "off" {
        return Ok(GoalCommand::Clear);
    }
    if trimmed == "set" || trimmed == "edit" {
        return Err(ChatError::InvalidArgument {
            reason: format!("`/goal {trimmed}` requires a non-empty goal condition"),
        });
    }
    if let Some(rest) = trimmed.strip_prefix("set ") {
        return parse_goal_set_payload(rest);
    }
    if let Some(rest) = trimmed.strip_prefix("edit ") {
        let condition = rest.trim();
        if condition.is_empty() {
            return Err(ChatError::InvalidArgument {
                reason: "`/goal edit` requires a non-empty goal condition".to_owned(),
            });
        }
        return Ok(GoalCommand::Edit {
            condition: condition.to_owned(),
        });
    }
    parse_goal_set_payload(trimmed)
}

/// Applies a [`GoalCommand`] to the session's `ActiveGoalState` (`L78.D.1`).
///
/// # Errors
/// Returns [`ChatError::InvalidArgument`] if validation fails or no goal exists to edit/resume.
pub fn apply_goal_command(
    state: &mut Option<ActiveGoalState>,
    cmd: GoalCommand,
) -> Result<String, ChatError> {
    match cmd {
        GoalCommand::Set {
            condition,
            max_tokens,
            timeout_mins,
        } => {
            let new_state = ActiveGoalState::new(condition)?.with_budgets(max_tokens, timeout_mins);
            let msg = format!("Goal set (active): {}", new_state.condition);
            *state = Some(new_state);
            Ok(msg)
        }
        GoalCommand::Edit { condition } => {
            let validated = ActiveGoalState::new(condition)?;
            let existing = state.as_mut().ok_or_else(|| ChatError::InvalidArgument {
                reason: "no active goal to edit; use `/goal set` first".to_owned(),
            })?;
            existing.condition = validated.condition;
            Ok(format!("Goal updated: {}", existing.condition))
        }
        GoalCommand::Pause => {
            let existing = state.as_mut().ok_or_else(|| ChatError::InvalidArgument {
                reason: "no active goal to pause".to_owned(),
            })?;
            existing.status = GoalStatus::Paused {
                reason: "paused by user".to_owned(),
            };
            Ok("Goal paused.".to_owned())
        }
        GoalCommand::Resume => {
            let existing = state.as_mut().ok_or_else(|| ChatError::InvalidArgument {
                reason: "no goal to resume".to_owned(),
            })?;
            let now_ms = crate::overview::current_timestamp_millis();
            existing.status = GoalStatus::Active;
            existing.consecutive_no_tool_turns = 0;
            if existing.turns_evaluated >= existing.max_goal_turns {
                existing.turns_evaluated = 0;
            }
            if existing
                .max_tokens
                .is_some_and(|limit| existing.token_spend >= limit)
            {
                existing.token_spend = 0;
            }
            if let Some(limit_mins) = existing.timeout_mins {
                let expired = existing.started_at_ms.is_none_or(|started| {
                    now_ms.saturating_sub(started) >= limit_mins.saturating_mul(MILLIS_PER_MINUTE)
                });
                if expired {
                    existing.started_at_ms = Some(now_ms);
                }
            }
            Ok(format!("Goal resumed: {}", existing.condition))
        }
        GoalCommand::View => match state {
            Some(g) => {
                let token_line = match g.max_tokens {
                    Some(limit) => format!("Token spend: {}/{limit}", g.token_spend),
                    None => format!("Token spend: {}", g.token_spend),
                };
                let timeout_line = match g.timeout_mins {
                    Some(limit_mins) => format!("\nTimeout budget: {limit_mins}m"),
                    None => String::new(),
                };
                Ok(format!(
                    "Goal: {}\nStatus: {:?}\nTurns evaluated: {}/{}\n{token_line}{timeout_line}\nLast verdict: {:?}",
                    g.condition, g.status, g.turns_evaluated, g.max_goal_turns, g.last_verdict
                ))
            }
            None => Ok("No active goal configured.".to_owned()),
        },
        GoalCommand::Clear => {
            *state = None;
            Ok("Goal cleared.".to_owned())
        }
    }
}

/// Renders the `prompts/hooks/goal_judge.tmpl.md` prompt for `state` and `transcript_digest` (`L78.D.1`).
#[must_use]
pub fn build_goal_judge_prompt(state: &ActiveGoalState, transcript_digest: &str) -> String {
    flm_agent::tool_prompts::render_goal_judge_prompt(&state.condition, transcript_digest)
}

/// Parses a JSON verdict string returned by the goal judge model into [`GoalJudgeVerdict`] (`L78.D.1`).
///
/// # Errors
/// Returns [`ChatError::Serialization`] if the JSON cannot be parsed.
pub fn parse_goal_judge_verdict(raw_json: &str) -> Result<GoalJudgeVerdict, ChatError> {
    let trimmed = raw_json
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    serde_json::from_str::<GoalJudgeVerdict>(trimmed).map_err(|err| ChatError::Serialization {
        details: format!("failed parsing GoalJudgeVerdict JSON '{trimmed}': {err}"),
    })
}

/// Evaluates the session's [`ActiveGoalState`] at `TurnComplete` (`L78.D.1`).
///
/// Enforces:
/// 1. Immediate pause on user `Stop`, auth error, or rate-limit (`interrupt_or_error_reason`).
/// 2. Deferral (`GoalStatus::DeferredAwaitingTasks`) whenever `active_background_tasks > 0`.
/// 3. Auto-pause when `consecutive_no_tool_turns >= MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS`.
/// 4. Prompt evaluation via `prompts/hooks/goal_judge.tmpl.md` and continuation with `<goal_feedback>`.
///
/// # Errors
/// Returns [`ChatError`] if `judge_fn` fails.
pub fn evaluate_goal_at_turn_end<F>(
    state: &mut ActiveGoalState,
    transcript_digest: &str,
    active_background_tasks: usize,
    turn_executed_tools: bool,
    turn_tokens_spent: u64,
    interrupt_or_error_reason: Option<&str>,
    mut judge_fn: F,
) -> Result<GoalTurnEndAction, ChatError>
where
    F: FnMut(&str) -> Result<GoalJudgeVerdict, ChatError>,
{
    state.token_spend = state.token_spend.saturating_add(turn_tokens_spent);

    // 1. User Stop or rate-limit/auth error pauses immediately without losing the goal definition.
    if let Some(reason) = interrupt_or_error_reason {
        let reason_str = reason.to_owned();
        state.status = GoalStatus::Paused {
            reason: reason_str.clone(),
        };
        return Ok(GoalTurnEndAction::Paused { reason: reason_str });
    }

    // 1b. Enforce optional `--max-tokens` and `--timeout-mins` budgets before calling the judge.
    if let Some(reason) = state.budget_exhausted_reason(crate::overview::current_timestamp_millis())
    {
        state.status = GoalStatus::Paused {
            reason: reason.clone(),
        };
        return Ok(GoalTurnEndAction::Paused { reason });
    }

    // 2. Defer evaluation if TaskOwnershipTree / AsyncToolRuntime has running background tasks.
    if active_background_tasks > 0 {
        state.status = GoalStatus::DeferredAwaitingTasks;
        return Ok(GoalTurnEndAction::DeferredAwaitingTasks);
    }

    // Resume from DeferredAwaitingTasks once background tasks settle.
    if state.status == GoalStatus::DeferredAwaitingTasks {
        state.status = GoalStatus::Active;
    }

    // 3. Track consecutive zero-tool turns.
    if turn_executed_tools {
        state.consecutive_no_tool_turns = 0;
    } else {
        state.consecutive_no_tool_turns = state.consecutive_no_tool_turns.saturating_add(1);
        if state.consecutive_no_tool_turns >= MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS {
            let reason = format!(
                "auto-paused after {} consecutive turns with no tool calls",
                state.consecutive_no_tool_turns
            );
            state.status = GoalStatus::Paused {
                reason: reason.clone(),
            };
            return Ok(GoalTurnEndAction::Paused { reason });
        }
    }

    // 4. Evaluate prompts/hooks/goal_judge.tmpl.md
    let prompt = build_goal_judge_prompt(state, transcript_digest);
    let verdict = judge_fn(&prompt)?;
    state.turns_evaluated = state.turns_evaluated.saturating_add(1);
    state.last_verdict = Some(verdict.clone());

    match verdict.status {
        GoalVerdictStatus::Met => {
            state.status = GoalStatus::Completed;
            Ok(GoalTurnEndAction::Completed {
                turns_evaluated: state.turns_evaluated,
                token_spend: state.token_spend,
            })
        }
        GoalVerdictStatus::Impossible => {
            state.status = GoalStatus::Halted {
                reason: verdict.guidance_reason.clone(),
            };
            Ok(GoalTurnEndAction::Halted {
                reason: verdict.guidance_reason,
            })
        }
        GoalVerdictStatus::NotYetMet => {
            if state.turns_evaluated >= state.max_goal_turns {
                let reason = format!("reached max_goal_turns ({})", state.max_goal_turns);
                state.status = GoalStatus::Paused {
                    reason: reason.clone(),
                };
                return Ok(GoalTurnEndAction::Paused { reason });
            }
            state.status = GoalStatus::Active;
            let safe_guidance =
                flm_agent::prompts::sanitize_prompt_interpolation(verdict.guidance_reason.trim());
            let feedback_prompt = format!("<goal_feedback>{safe_guidance}</goal_feedback>");
            Ok(GoalTurnEndAction::ContinueNextTurn {
                feedback_prompt,
                verdict,
            })
        }
    }
}

/// Structured reason for pausing an active `/goal` loop (`L78.D.1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalPauseReason {
    /// User explicitly stopped the turn or paused the goal.
    StoppedByUser,
    /// Backend authentication, rate-limit, or stream generation error during judge evaluation.
    AuthOrRateLimitError(String),
}

impl GoalPauseReason {
    /// Human-readable reason string stored in [`GoalStatus::Paused`].
    #[must_use]
    pub const fn as_str(&self) -> &str {
        match self {
            Self::StoppedByUser => "stopped by user",
            Self::AuthOrRateLimitError(msg) => msg.as_str(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum GoalJudgeCallOutcome {
    Verdict(GoalJudgeVerdict),
    Pause(GoalPauseReason),
    ParseError(ChatError),
}

/// Checks all messages in the latest turn (walking back from `cursor` to the most recent
/// `Role::User` message) for any tool call (`ContentPart::ToolCall`) or tool result (`Role::Tool`).
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
fn turn_executed_any_tools(tree: &crate::tree::ConversationTree) -> bool {
    let mut curr = tree.cursor.as_ref();
    let mut visited = 0usize;
    while let Some(node_id) = curr {
        if visited >= tree.nodes.len() {
            break;
        }
        visited = visited.saturating_add(1);
        let Some(node) = tree.nodes.get(node_id) else {
            break;
        };
        if node.message.role == flm_agent::Role::User {
            break;
        }
        if node.message.role == flm_agent::Role::Tool
            || node.message.content.iter().any(|p| {
                matches!(
                    p,
                    flm_agent::ContentPart::ToolCall { .. }
                        | flm_agent::ContentPart::ToolResult { .. }
                )
            })
        {
            return true;
        }
        curr = node.parent.as_ref();
    }
    false
}

#[cfg(not(target_arch = "wasm32"))]
async fn request_llm_goal_verdict(
    app: &crate::app::ChatAppInner,
    conv_id: &crate::types::ConversationId,
    tree: &crate::tree::ConversationTree,
    goal_condition: &str,
    latest_text: &str,
) -> GoalJudgeCallOutcome {
    let resolved_session =
        crate::turn_prompt::derive_turn_session(app, &tree.preset, tree, None).await;
    let prompt = flm_agent::prompts::render_goal_judge_prompt(goal_condition, latest_text);
    let req = flm_agent::GenerateRequest {
        messages: vec![flm_agent::Message::user(prompt)],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        max_tokens: Some(flm_agent::TokenCount::new(256)),
        session_id: Some(flm_agent::types::SessionId::new(format!(
            "{conv_id}_goal_judge"
        ))),
        priority: flm_agent::config::RunPriority::Interactive,
        mode: flm_agent::config::SessionExecutionMode::Standard,
        enable_thinking: Some(false),
        reasoning_budget: None,
        partial_token_ids: None,
        seed: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    };
    match resolved_session.turn_backend.generate(req).await {
        Ok(mut handle) => {
            let mut judge_output = String::new();
            while let Some(ev) = handle.next_event().await {
                match ev {
                    flm_agent::TokenEvent::Content(delta) => judge_output.push_str(&delta),
                    flm_agent::TokenEvent::Error(err) => {
                        tracing::warn!(error = %err, "goal judge stream emitted error; pausing goal");
                        return GoalJudgeCallOutcome::Pause(GoalPauseReason::AuthOrRateLimitError(
                            format!("goal judge stream error: {err}"),
                        ));
                    }
                    _ => {}
                }
            }
            match parse_goal_judge_verdict(&judge_output) {
                Ok(parsed) => GoalJudgeCallOutcome::Verdict(parsed),
                Err(err) => {
                    tracing::warn!(error = %err, "goal judge output was not valid verdict json");
                    GoalJudgeCallOutcome::ParseError(err)
                }
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "goal judge backend generation failed; pausing goal");
            GoalJudgeCallOutcome::Pause(GoalPauseReason::AuthOrRateLimitError(format!(
                "goal judge backend error: {err}"
            )))
        }
    }
}

/// Evaluates any active session goal stored in `RuntimePersistenceState` at the end of a turn (`L78.D.1`, `L83.D.2`).
#[cfg(not(target_arch = "wasm32"))]
pub async fn evaluate_session_goal_for_app_turn(
    app: &crate::app::ChatAppInner,
    conv_id: &crate::types::ConversationId,
    tree: &crate::tree::ConversationTree,
    was_cancelled: bool,
    turn_tokens_spent: u64,
) -> Option<GoalTurnEndAction> {
    let executed_tools = turn_executed_any_tools(tree);
    let (goal_condition, should_call_llm_judge) = {
        let Ok(goals) = app.runtime_persistence.active_goals.read() else {
            return None;
        };
        let goal_state = goals.get(conv_id)?;
        if !matches!(
            goal_state.status,
            GoalStatus::Active | GoalStatus::DeferredAwaitingTasks
        ) {
            return None;
        }
        let next_no_tool = if executed_tools {
            0
        } else {
            goal_state.consecutive_no_tool_turns.saturating_add(1)
        };
        let active_bg = app.execution_context.runtime.active_log_ring_count();
        let projected_spend = goal_state.token_spend.saturating_add(turn_tokens_spent);
        let token_budget_hit = goal_state
            .max_tokens
            .is_some_and(|limit| projected_spend >= limit);
        let now_ms = crate::overview::current_timestamp_millis();
        let timeout_budget_hit = matches!((goal_state.timeout_mins, goal_state.started_at_ms), (Some(limit_mins), Some(started_ms)) if now_ms.saturating_sub(started_ms) >= limit_mins.saturating_mul(MILLIS_PER_MINUTE));
        let needs_judge = !was_cancelled
            && !token_budget_hit
            && !timeout_budget_hit
            && active_bg == 0
            && next_no_tool < MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS;
        (goal_state.condition.clone(), needs_judge)
    };

    let latest_text = tree
        .cursor
        .as_ref()
        .and_then(|cid| tree.nodes.get(cid))
        .map_or_else(String::new, crate::tree::MessageNode::content_text);

    let judge_outcome = if should_call_llm_judge {
        Some(request_llm_goal_verdict(app, conv_id, tree, &goal_condition, &latest_text).await)
    } else {
        None
    };

    let mut pause_reason = was_cancelled.then_some(GoalPauseReason::StoppedByUser);
    let mut llm_verdict: Result<GoalJudgeVerdict, ChatError> = Err(ChatError::Internal {
        details: "goal judge was not evaluated for this turn".to_owned(),
    });
    match judge_outcome {
        Some(GoalJudgeCallOutcome::Verdict(verdict)) => llm_verdict = Ok(verdict),
        Some(GoalJudgeCallOutcome::Pause(reason)) if pause_reason.is_none() => {
            pause_reason = Some(reason);
        }
        Some(GoalJudgeCallOutcome::ParseError(err)) => llm_verdict = Err(err),
        Some(GoalJudgeCallOutcome::Pause(_)) | None => {}
    }

    let Ok(mut goals) = app.runtime_persistence.active_goals.write() else {
        return None;
    };
    let goal_state = goals.get_mut(conv_id)?;
    if !matches!(
        goal_state.status,
        GoalStatus::Active | GoalStatus::DeferredAwaitingTasks
    ) {
        return None;
    }
    let active_bg = app.execution_context.runtime.active_log_ring_count();
    match evaluate_goal_at_turn_end(
        goal_state,
        &latest_text,
        active_bg,
        executed_tools,
        turn_tokens_spent,
        pause_reason.as_ref().map(GoalPauseReason::as_str),
        |_prompt| llm_verdict.clone(),
    ) {
        Ok(action) => Some(action),
        Err(err) => {
            tracing::warn!(error = %err, "evaluate_goal_at_turn_end failed without fabricating verdict");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        tree::ConversationTree,
        types::{ConversationId, PresetId},
    };

    #[test]
    fn parse_goal_command_handles_all_subcommands_and_rejects_empty_set_or_edit() {
        assert_eq!(parse_goal_command(""), Ok(GoalCommand::View));
        assert_eq!(parse_goal_command("view"), Ok(GoalCommand::View));
        assert_eq!(parse_goal_command("status"), Ok(GoalCommand::View));
        assert_eq!(parse_goal_command("pause"), Ok(GoalCommand::Pause));
        assert_eq!(parse_goal_command("resume"), Ok(GoalCommand::Resume));
        assert_eq!(parse_goal_command("clear"), Ok(GoalCommand::Clear));
        assert_eq!(parse_goal_command("off"), Ok(GoalCommand::Clear));
        assert_eq!(
            parse_goal_command("set pass all tests"),
            Ok(GoalCommand::Set {
                condition: "pass all tests".to_owned(),
                max_tokens: None,
                timeout_mins: None,
            })
        );
        assert_eq!(
            parse_goal_command("edit zero clippy warnings"),
            Ok(GoalCommand::Edit {
                condition: "zero clippy warnings".to_owned(),
            })
        );
        assert_eq!(
            parse_goal_command("all benchmarks green"),
            Ok(GoalCommand::Set {
                condition: "all benchmarks green".to_owned(),
                max_tokens: None,
                timeout_mins: None,
            })
        );

        for invalid in [
            "set",
            "set   ",
            "/goal set",
            "edit",
            "edit   ",
            "/goal edit",
        ] {
            let err = parse_goal_command(invalid).expect_err(invalid);
            assert!(
                matches!(err, ChatError::InvalidArgument { .. }),
                "expected InvalidArgument for '{invalid}', got: {err:?}"
            );
        }
    }

    #[test]
    fn apply_goal_command_resets_turns_evaluated_on_resume_at_limit() -> Result<(), ChatError> {
        let mut state: Option<ActiveGoalState> = None;
        let _msg = apply_goal_command(
            &mut state,
            GoalCommand::Set {
                condition: "run full test suite".to_owned(),
                max_tokens: None,
                timeout_mins: None,
            },
        )?;
        let active = state.as_mut().expect("goal set");
        active.turns_evaluated = active.max_goal_turns;
        active.consecutive_no_tool_turns = MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS;
        active.status = GoalStatus::Paused {
            reason: "reached max_goal_turns".to_owned(),
        };

        let _resumed = apply_goal_command(&mut state, GoalCommand::Resume)?;
        let resumed_state = state.as_ref().expect("goal still present");
        assert_eq!(resumed_state.status, GoalStatus::Active);
        assert_eq!(resumed_state.turns_evaluated, 0);
        assert_eq!(resumed_state.consecutive_no_tool_turns, 0);

        let _cleared = apply_goal_command(&mut state, GoalCommand::Clear)?;
        assert!(state.is_none());
        Ok(())
    }

    #[test]
    fn evaluate_goal_at_turn_end_transitions_and_turn_tool_detection() -> Result<(), ChatError> {
        let mut goal = ActiveGoalState::new("all unit tests pass")?;
        goal.max_goal_turns = 2;

        // 1. Defer when background tasks are active.
        let deferred = evaluate_goal_at_turn_end(&mut goal, "running", 1, true, 50, None, |_| {
            Ok(GoalJudgeVerdict {
                status: GoalVerdictStatus::Met,
                guidance_reason: "done".to_owned(),
            })
        })?;
        assert_eq!(deferred, GoalTurnEndAction::DeferredAwaitingTasks);
        assert_eq!(goal.status, GoalStatus::DeferredAwaitingTasks);

        // 2. ContinueNextTurn when NotYetMet and under max_goal_turns.
        let cont =
            evaluate_goal_at_turn_end(&mut goal, "1 test failing", 0, true, 100, None, |_| {
                Ok(GoalJudgeVerdict {
                    status: GoalVerdictStatus::NotYetMet,
                    guidance_reason: "Fix test_foo".to_owned(),
                })
            })?;
        assert_eq!(
            cont,
            GoalTurnEndAction::ContinueNextTurn {
                feedback_prompt: "<goal_feedback>Fix test_foo</goal_feedback>".to_owned(),
                verdict: GoalJudgeVerdict {
                    status: GoalVerdictStatus::NotYetMet,
                    guidance_reason: "Fix test_foo".to_owned(),
                },
            }
        );

        // 3. Reaching max_goal_turns auto-pauses.
        let paused =
            evaluate_goal_at_turn_end(&mut goal, "still failing", 0, true, 100, None, |_| {
                Ok(GoalJudgeVerdict {
                    status: GoalVerdictStatus::NotYetMet,
                    guidance_reason: "Fix test_foo".to_owned(),
                })
            })?;
        assert!(matches!(paused, GoalTurnEndAction::Paused { .. }));
        assert!(matches!(goal.status, GoalStatus::Paused { .. }));

        // 4. Multi-message turn tool detection walks back to the last Role::User message.
        let mut tree = ConversationTree::new(ConversationId::new("c1"), PresetId::assistant());
        let _u1 = tree.append_user_message("run tool".to_owned(), Vec::new())?;
        let _t1 = tree.append_tool_result_message("ok".to_owned())?;
        let _a1 = tree.append_assistant_placeholder(None)?;
        assert!(turn_executed_any_tools(&tree));
        Ok(())
    }

    #[test]
    fn goal_set_budget_flags_parse_apply_and_enforce() -> Result<(), ChatError> {
        let parsed_both =
            parse_goal_command("/goal set --max-tokens 50000 --timeout-mins 30 pass every test")?;
        assert_eq!(
            parsed_both,
            GoalCommand::Set {
                condition: "pass every test".to_owned(),
                max_tokens: Some(50_000),
                timeout_mins: Some(30),
            }
        );

        let parsed_eq_reversed = parse_goal_command(
            "set --timeout-mins=15 --max-tokens=1200 fix flaky --max-tokens ok",
        )?;
        assert_eq!(
            parsed_eq_reversed,
            GoalCommand::Set {
                condition: "fix flaky --max-tokens ok".to_owned(),
                max_tokens: Some(1_200),
                timeout_mins: Some(15),
            }
        );

        for invalid in [
            "/goal set --max-tokens",
            "/goal set --max-tokens 0 do work",
            "/goal set --max-tokens abc do work",
            "/goal set --timeout-mins 0 do work",
            "/goal set --timeout-mins= do work",
            "/goal set --max-tokens 500 --timeout-mins 10",
        ] {
            let err = parse_goal_command(invalid).expect_err(invalid);
            assert!(
                matches!(err, ChatError::InvalidArgument { .. }),
                "expected InvalidArgument for '{invalid}', got: {err:?}"
            );
        }

        // Apply to ActiveGoalState and verify condition omits flags while budgets enforce pause.
        let mut state: Option<ActiveGoalState> = None;
        let cmd = parse_goal_command("/goal set --max-tokens 500 --timeout-mins 10 ship cleanly")?;
        let _msg = apply_goal_command(&mut state, cmd)?;
        let active = state.as_mut().expect("active goal present");
        assert_eq!(active.condition, "ship cleanly");
        assert_eq!(active.max_tokens, Some(500));
        assert_eq!(active.timeout_mins, Some(10));
        assert!(active.started_at_ms.is_some());

        let token_paused = evaluate_goal_at_turn_end(active, "turn", 0, true, 500, None, |_p| {
            panic!("judge must not run once max_tokens budget is reached")
        })?;
        assert!(
            matches!(token_paused, GoalTurnEndAction::Paused { ref reason } if reason.contains("max_tokens")),
            "unexpected action: {token_paused:?}"
        );

        // Resume resets spent tokens after hitting max_tokens cap.
        let _resumed = apply_goal_command(&mut state, GoalCommand::Resume)?;
        let resumed_goal = state.as_mut().expect("goal still present");
        assert_eq!(resumed_goal.status, GoalStatus::Active);
        assert_eq!(resumed_goal.token_spend, 0);

        // Simulate elapsed timeout window and confirm auto-pause + resume reset.
        let now_ms = crate::overview::current_timestamp_millis();
        resumed_goal.started_at_ms = Some(now_ms.saturating_sub(11 * MILLIS_PER_MINUTE));
        let timeout_paused =
            evaluate_goal_at_turn_end(resumed_goal, "turn", 0, true, 10, None, |_p| {
                panic!("judge must not run once timeout_mins budget has elapsed")
            })?;
        assert!(
            matches!(timeout_paused, GoalTurnEndAction::Paused { ref reason } if reason.contains("timeout_mins")),
            "unexpected action: {timeout_paused:?}"
        );
        let _resumed_after_timeout = apply_goal_command(&mut state, GoalCommand::Resume)?;
        let refreshed = state.as_ref().expect("goal still present");
        assert!(refreshed.started_at_ms.is_some_and(|ts| ts >= now_ms));
        let view = apply_goal_command(&mut state, GoalCommand::View)?;
        assert!(view.contains("Token spend: 10/500"));
        assert!(view.contains("Timeout budget: 10m"));
        Ok(())
    }
}
