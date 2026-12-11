#![forbid(unsafe_code)]
//! Interactive `ask_question` tool (`QuestionSpec` multi-question stepper) and bidirectional [`UserQuestionBroker`] (`L46.3`, `L107.B.1`).
//!
//! Suspends the active agent turn on a `tokio::sync::oneshot::Receiver`, emits a structured
//! [`UserQuestionRequested`] event for UI (`ComposerActionDeck`) or CLI interactive selection,
//! and resumes the turn upon answer submission with full [`UserQuestionAnswer`] fidelity.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Deserializer, Serialize};
use tokio::sync::{Notify, oneshot};

use crate::{
    permission::Permission,
    prompts::render_tool_ask_question_description,
    tool::{Tool, ToolError, ToolFuture, ToolSpec},
};

/// Canonical tool name for interactive user clarification questions.
pub const TOOL_NAME_ASK_QUESTION: &str = "ask_question";

/// Canonical timeout for interactive user question responses (24 hours) (`L80.B.3`).
pub const DEFAULT_QUESTION_TIMEOUT: std::time::Duration = std::time::Duration::from_hours(24);

/// Prefix indicating an option is recommended when passed as a plain string (`"(Recommended) "`).
pub const RECOMMENDED_OPTION_PREFIX: &str = "(Recommended)";

const fn default_allow_write_in() -> bool {
    true
}

/// Selectable option specification with optional description and `(Recommended)` badge (`L107.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct QuestionOptionSpec {
    /// Display label of the selectable option.
    pub label: String,
    /// Optional clarifying description or trade-off note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Whether this option is recommended (rendered first with a `(Recommended)` badge).
    #[serde(default)]
    pub is_recommended: bool,
}

impl QuestionOptionSpec {
    /// Creates a [`QuestionOptionSpec`] from a plain label string, detecting a leading `"(Recommended)"` prefix.
    #[must_use]
    pub fn from_label_str(raw: &str) -> Self {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix(RECOMMENDED_OPTION_PREFIX) {
            Self {
                label: rest.trim().to_owned(),
                description: None,
                is_recommended: true,
            }
        } else {
            Self {
                label: trimmed.to_owned(),
                description: None,
                is_recommended: false,
            }
        }
    }
}

#[derive(Deserialize, schemars::JsonSchema)]
#[serde(untagged)]
enum RawQuestionOption {
    Structured(QuestionOptionSpec),
    Label(String),
}

fn deserialize_question_options<'de, D>(
    deserializer: D,
) -> Result<Vec<QuestionOptionSpec>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw_items = Vec::<RawQuestionOption>::deserialize(deserializer)?;
    Ok(raw_items
        .into_iter()
        .map(|item| match item {
            RawQuestionOption::Structured(spec) => spec,
            RawQuestionOption::Label(label) => QuestionOptionSpec::from_label_str(&label),
        })
        .collect())
}

/// Specification for a single question step inside a multi-question `ask_question` batch (`L107.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct QuestionSpec {
    /// Step/question identifier (e.g. `"q1"`, `"storage_backend"`).
    #[serde(default)]
    pub id: String,
    /// Optional short tab/step header label (e.g. `"1. Storage Engine"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header: Option<String>,
    /// Clarifying question prompt text.
    pub question: String,
    /// Selectable options (`QuestionOptionSpec` with `label`, `description`, `is_recommended`).
    #[serde(default, deserialize_with = "deserialize_question_options")]
    #[schemars(with = "Vec<RawQuestionOption>")]
    pub options: Vec<QuestionOptionSpec>,
    /// Whether multiple options may be selected (`true` = checkboxes, `false` = radio buttons).
    #[serde(default)]
    pub allow_multiple: bool,
    /// Whether an inline free-text write-in input is enabled (defaults to `true`).
    #[serde(default = "default_allow_write_in")]
    pub allow_write_in: bool,
    /// Optional context explaining why this question is being asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_why: Option<String>,
}

impl QuestionSpec {
    /// Returns the ordered option specs with `is_recommended: true` items placed first.
    #[must_use]
    pub fn normalized_with_id(&self, default_index: usize) -> Self {
        let mut sorted_options = self.options.clone();
        sorted_options.sort_by_key(|opt| !opt.is_recommended);
        let id = if self.id.trim().is_empty() {
            format!("q{}", default_index.saturating_add(1))
        } else {
            self.id.trim().to_owned()
        };
        Self {
            id,
            header: self.header.clone(),
            question: self.question.trim().to_owned(),
            options: sorted_options,
            allow_multiple: self.allow_multiple,
            allow_write_in: self.allow_write_in,
            context_why: self.context_why.clone(),
        }
    }
}

/// Arguments accepted by the `ask_question` tool (`L46.3`, `L107.B.1`).
///
/// Supports both single-question (`question` + `options`) and multi-question stepper (`questions: Vec<QuestionSpec>`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AskQuestionArgs {
    /// Single clarifying question to present to the user (backwards-compatible with single-question calls).
    #[serde(default)]
    pub question: String,
    /// Selectable multiple-choice option labels for single-question calls.
    #[serde(default)]
    pub options: Vec<String>,
    /// Whether the user may select multiple options (`true` = checkboxes, `false` = radio buttons).
    #[serde(default)]
    pub allow_multiple: bool,
    /// Optional context explaining why this clarification is needed before proceeding.
    #[serde(default)]
    pub context_why: Option<String>,
    /// Ordered multi-question batch specifications (`L107.B.1`).
    #[serde(default)]
    pub questions: Vec<QuestionSpec>,
}

impl AskQuestionArgs {
    /// Normalizes the arguments into a non-empty list of [`QuestionSpec`] items (`L107.B.1`).
    #[must_use]
    pub fn normalized_questions(&self) -> Vec<QuestionSpec> {
        if !self.questions.is_empty() {
            return self
                .questions
                .iter()
                .enumerate()
                .map(|(idx, q)| q.normalized_with_id(idx))
                .collect();
        }
        if self.question.trim().is_empty() {
            return Vec::new();
        }
        let options = self
            .options
            .iter()
            .map(|s| QuestionOptionSpec::from_label_str(s))
            .collect();
        vec![
            QuestionSpec {
                id: "q1".to_owned(),
                header: None,
                question: self.question.trim().to_owned(),
                options,
                allow_multiple: self.allow_multiple,
                allow_write_in: true,
                context_why: self.context_why.clone(),
            }
            .normalized_with_id(0),
        ]
    }
}

/// Structured answer for an individual [`QuestionSpec`] inside a multi-question stepper (`L107.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PerQuestionAnswer {
    /// Identifier of the question step (`QuestionSpec::id`).
    pub id: String,
    /// Options selected for this step.
    #[serde(default)]
    pub selected_options: Vec<String>,
    /// Optional open write-in text provided for this step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_in_text: Option<String>,
    /// True if this step was skipped.
    #[serde(default)]
    pub skipped: bool,
}

/// Event emitted when an agent invokes `ask_question` and suspends its turn (`ChatEvent::UserQuestionRequested`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UserQuestionRequested {
    /// Unique identifier for this question request (`qst_0001`).
    pub question_id: String,
    /// Primary question text (first question in `questions` for backwards compatibility).
    pub question: String,
    /// Selectable option labels for the primary question.
    pub options: Vec<String>,
    /// True if multiple options can be selected simultaneously.
    pub allow_multiple: bool,
    /// Optional explanation of why the question is being asked.
    pub context_why: Option<String>,
    /// Full ordered list of [`QuestionSpec`] steps in this request (`L107.B.1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub questions: Vec<QuestionSpec>,
}

/// Answer payload returned by the UI (`ComposerActionDeck`) or CLI selector to resume the suspended turn (`L107.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct UserQuestionAnswer {
    /// Question identifier being answered (`qst_0001`).
    pub question_id: String,
    /// Options selected by the user across the question(s).
    #[serde(default)]
    pub selected_options: Vec<String>,
    /// Optional open write-in text provided by the user.
    #[serde(default)]
    pub write_in_text: Option<String>,
    /// True if the user clicked `Skip` without selecting an option.
    #[serde(default)]
    pub skipped: bool,
    /// Per-question answers when `ask_question` presented a multi-question batch (`L107.B.1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_question_answers: Vec<PerQuestionAnswer>,
}

impl UserQuestionAnswer {
    /// Formats a compact human-readable summary chip (`✓ Answered: <summary>`) for `MessageListView` and `flm-cli` (`L107.B.1`).
    #[must_use]
    pub fn format_summary_chip(&self) -> String {
        if self.skipped {
            return "✓ Answered: Skipped".to_owned();
        }
        let mut parts: Vec<String> = Vec::new();
        if !self.selected_options.is_empty() {
            parts.push(self.selected_options.join(", "));
        }
        if let Some(ref text) = self.write_in_text
            && !text.trim().is_empty()
        {
            parts.push(text.trim().to_owned());
        }
        if parts.is_empty() && !self.per_question_answers.is_empty() {
            for pqa in &self.per_question_answers {
                if !pqa.selected_options.is_empty() {
                    parts.push(format!("{}: {}", pqa.id, pqa.selected_options.join(", ")));
                } else if let Some(ref w) = pqa.write_in_text
                    && !w.trim().is_empty()
                {
                    parts.push(format!("{}: {}", pqa.id, w.trim()));
                }
            }
        }
        if parts.is_empty() {
            "✓ Answered".to_owned()
        } else {
            format!("✓ Answered: {}", parts.join(" — "))
        }
    }
}

/// Capacity of the `UserQuestionRequested` broadcast channel (`L95.B.1`).
const QUESTION_BROADCAST_CAPACITY: usize = 64;

/// Synchronous auto-responder callback for programmatic or test question resolution.
pub type QuestionAutoResponder =
    Arc<dyn Fn(&UserQuestionRequested) -> UserQuestionAnswer + Send + Sync>;

#[derive(Default)]
struct QuestionBrokerInner {
    pending_senders: BTreeMap<String, oneshot::Sender<UserQuestionAnswer>>,
    pending_requests: BTreeMap<String, UserQuestionRequested>,
    history: Vec<UserQuestionRequested>,
    auto_responder: Option<QuestionAutoResponder>,
}

/// Bidirectional broker coordinating agent turn suspension on `ask_question` and UI/CLI answer resumption (`L46.3`).
#[derive(Clone)]
pub struct UserQuestionBroker {
    inner: Arc<Mutex<QuestionBrokerInner>>,
    notify: Arc<Notify>,
    request_tx: tokio::sync::broadcast::Sender<UserQuestionRequested>,
    seq: Arc<AtomicU64>,
    inbox_binding: Option<(crate::inbox::AgentInbox, String)>,
}

impl Default for UserQuestionBroker {
    fn default() -> Self {
        let (request_tx, _rx) = tokio::sync::broadcast::channel(QUESTION_BROADCAST_CAPACITY);
        Self {
            inner: Arc::new(Mutex::new(QuestionBrokerInner::default())),
            notify: Arc::new(Notify::new()),
            request_tx,
            seq: Arc::new(AtomicU64::new(0)),
            inbox_binding: None,
        }
    }
}

impl std::fmt::Debug for UserQuestionBroker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let pending_count = self.pending_questions().len();
        f.debug_struct("UserQuestionBroker")
            .field("pending_count", &pending_count)
            .finish_non_exhaustive()
    }
}

impl UserQuestionBroker {
    /// Creates a new [`UserQuestionBroker`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Subscribes to newly registered [`UserQuestionRequested`] events without any race window
    /// when subscribed before `AskQuestionTool::execute` is polled (`L95.B.1`).
    #[must_use]
    pub fn subscribe_questions(&self) -> tokio::sync::broadcast::Receiver<UserQuestionRequested> {
        self.request_tx.subscribe()
    }

    /// Returns the number of active broadcast subscribers on this broker.
    #[must_use]
    pub fn subscriber_count(&self) -> usize {
        self.request_tx.receiver_count()
    }

    /// Configures an optional synchronous [`QuestionAutoResponder`] for this broker.
    pub fn set_auto_responder(&self, responder: Option<QuestionAutoResponder>) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.auto_responder = responder;
    }

    /// Clears any configured [`QuestionAutoResponder`].
    pub fn clear_auto_responder(&self) {
        self.set_auto_responder(None);
    }

    /// Returns `true` if a synchronous [`QuestionAutoResponder`] is configured.
    #[must_use]
    pub fn has_auto_responder(&self) -> bool {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.auto_responder.is_some()
    }

    /// Returns a snapshot of all [`UserQuestionRequested`] events emitted through this broker.
    #[must_use]
    pub fn history(&self) -> Vec<UserQuestionRequested> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.history.clone()
    }

    /// Connects this [`UserQuestionBroker`] to [`crate::inbox::AgentInbox`] for `owner_run_id` so
    /// `AskQuestionTool` parks via `StepControl::Park` (`qst_*`) and `submit_answer` delivers
    /// [`crate::inbox::AgentInboxMessage::UserQuestionResolved`] (`L72.B.7`).
    #[must_use]
    pub fn with_inbox(
        mut self,
        inbox: crate::inbox::AgentInbox,
        owner_run_id: impl Into<String>,
    ) -> Self {
        self.inbox_binding = Some((inbox, owner_run_id.into()));
        self
    }

    /// Returns `true` if this broker is bound to an [`crate::inbox::AgentInbox`] for non-blocking `StepControl::Park`.
    #[must_use]
    pub const fn has_inbox_binding(&self) -> bool {
        self.inbox_binding.is_some()
    }

    /// Registers a new user question (`qst_0001`) and returns the [`UserQuestionRequested`] event along with
    /// the [`oneshot::Receiver`].
    #[must_use]
    pub fn request_question(
        &self,
        args: AskQuestionArgs,
    ) -> (UserQuestionRequested, oneshot::Receiver<UserQuestionAnswer>) {
        let id_num = self.seq.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let typed_qid = crate::durable::QuestionId::from_seq(id_num);
        let question_id = typed_qid.to_string();
        let questions = args.normalized_questions();
        let (primary_question, primary_options, primary_multiple, primary_context) =
            if let Some(first) = questions.first() {
                (
                    first.question.clone(),
                    first.options.iter().map(|o| o.label.clone()).collect(),
                    first.allow_multiple,
                    first.context_why.clone().or(args.context_why),
                )
            } else {
                (
                    args.question,
                    args.options,
                    args.allow_multiple,
                    args.context_why,
                )
            };
        let req = UserQuestionRequested {
            question_id: question_id.clone(),
            question: primary_question,
            options: primary_options,
            allow_multiple: primary_multiple,
            context_why: primary_context,
            questions,
        };

        let (tx, rx) = oneshot::channel();
        let auto_responder = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let responder = guard.auto_responder.clone();
            guard.pending_senders.insert(question_id.clone(), tx);
            guard.pending_requests.insert(question_id, req.clone());
            guard.history.push(req.clone());
            responder
        };
        if let Some((ref inbox, ref owner_run_id)) = self.inbox_binding {
            let now_ms = crate::tools::schedule::UnixTimestampMs::now().as_u64();
            inbox.set_idle_awaiting(crate::inbox::IdleAwaitingInbox {
                run_id: owner_run_id.clone(),
                pending_task_ids: Vec::new(),
                armed_timer_ids: Vec::new(),
                pending_handles: crate::tools::schedule::NonEmptyVec::singleton(
                    crate::durable::AsyncHandle::Question(typed_qid),
                ),
                wake_policy: crate::tools::schedule::WakePolicy::Any,
                next_check_in_at_ms: now_ms
                    .saturating_add(crate::tools::schedule::manage::MAX_UNSUPERVISED_PARK_MS),
                radix_kv_snapshot_id: None,
                entered_idle_at_ms: now_ms,
            });
        }
        if let Err(err) = self.request_tx.send(req.clone()) {
            tracing::debug!(error = %err, "No active subscribers on ask_question request broadcast channel");
        }
        if let Some(responder) = auto_responder {
            let answer = responder(&req);
            let _submitted = self.submit_answer(answer);
        }
        self.notify.notify_waiters();
        (req, rx)
    }

    /// Submits an answer for a pending `question_id`, delivering [`crate::inbox::AgentInboxMessage::UserQuestionResolved`]
    /// to [`crate::inbox::AgentInbox`] (if bound) and waking the suspended or parked agent turn (`L72.B.7`).
    ///
    /// # Errors
    /// Returns an error if `question_id` is not currently pending.
    pub fn submit_answer(&self, answer: UserQuestionAnswer) -> Result<(), String> {
        let sender = {
            let mut guard = match self.inner.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.pending_requests.remove(&answer.question_id);
            guard.pending_senders.remove(&answer.question_id)
        };

        let Some(tx) = sender else {
            return Err(format!(
                "no pending question found for question_id '{}'",
                answer.question_id
            ));
        };

        if let Some((ref inbox, ref owner_run_id)) = self.inbox_binding
            && let Ok(qid) = crate::durable::QuestionId::parse(&answer.question_id)
        {
            let now_ms = crate::tools::schedule::UnixTimestampMs::now().as_u64();
            let _msg_id = inbox.deliver_question_resolved(
                owner_run_id,
                qid,
                answer.selected_options.clone(),
                answer.write_in_text.clone(),
                answer.skipped,
                now_ms,
            );
            if let Err(dropped) = tx.send(answer) {
                tracing::debug!(
                    question_id = %dropped.question_id,
                    "suspended agent receiver dropped before answer delivery (persisted to inbox)"
                );
            }
            return Ok(());
        }

        tx.send(answer).map_err(|dropped| {
            format!(
                "suspended agent receiver was dropped before answer delivery for '{}'",
                dropped.question_id
            )
        })
    }

    /// Returns all currently pending [`UserQuestionRequested`] items awaiting user input.
    #[must_use]
    pub fn pending_questions(&self) -> Vec<UserQuestionRequested> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.pending_requests.values().cloned().collect()
    }

    /// Waits asynchronously until at least one pending question is registered and returns the most recent one.
    pub async fn wait_for_next_question(&self) -> UserQuestionRequested {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(latest) = self.pending_questions().into_iter().next_back() {
                return latest;
            }
            notified.await;
        }
    }
}

/// Interactive `ask_question` tool (`#[llm_tool] ask_question`).
#[derive(Debug, Clone)]
pub struct AskQuestionTool {
    spec: ToolSpec,
    broker: UserQuestionBroker,
}

impl AskQuestionTool {
    /// Creates a new [`AskQuestionTool`] connected to `broker`.
    #[must_use]
    pub fn new(broker: UserQuestionBroker) -> Self {
        let spec = ToolSpec::for_rust_tool::<Self>(render_tool_ask_question_description());
        Self { spec, broker }
    }

    /// Returns a reference to the underlying [`UserQuestionBroker`].
    #[must_use]
    pub const fn broker(&self) -> &UserQuestionBroker {
        &self.broker
    }
}

crate::impl_rust_tool_for!(
    AskQuestionTool,
    AskQuestionArgs,
    TOOL_NAME_ASK_QUESTION,
    "Ask the user one or more interactive multiple-choice clarifying questions.",
    render_tool_ask_question_description
);

/// Strongly-typed response returned when [`AskQuestionTool`] parks the turn awaiting user input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AskQuestionParkedResponse {
    /// Lifecycle status (`"parked"`).
    pub status: String,
    /// Step control directive (`"park"`).
    pub step_control: String,
    /// Allocated question handle identifier.
    pub question_id: String,
    /// Primary question prompt text.
    pub question: String,
    /// Primary question option labels.
    pub options: Vec<String>,
    /// Full normalized list of questions in the batch.
    pub questions: Vec<QuestionSpec>,
}

impl Tool for AskQuestionTool {
    fn spec(&self) -> &ToolSpec {
        &self.spec
    }

    fn permission(&self) -> Permission {
        Permission::Pure
    }

    fn timeout(&self) -> std::time::Duration {
        DEFAULT_QUESTION_TIMEOUT
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed_args =
                AskQuestionArgs::deserialize(args).map_err(|err| ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: format!("invalid ask_question arguments: {err}"),
                })?;

            let normalized = parsed_args.normalized_questions();
            if normalized.is_empty() || normalized.iter().any(|q| q.question.trim().is_empty()) {
                return Err(ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "question or questions list cannot be empty".to_owned(),
                });
            }

            let (req, rx) = self.broker.request_question(parsed_args);
            if self.broker.has_inbox_binding() && crate::tool_outcome::current_tool_ctx().is_none()
            {
                return serde_json::to_value(AskQuestionParkedResponse {
                    status: "parked".to_owned(),
                    step_control: "park".to_owned(),
                    question_id: req.question_id,
                    question: req.question,
                    options: req.options,
                    questions: req.questions,
                })
                .map_err(|err| ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: format!("failed serializing AskQuestionParkedResponse: {err}"),
                });
            }

            let answer = if let Some(tool_ctx) = crate::tool_outcome::current_tool_ctx() {
                tokio::select! {
                    () = tool_ctx.token.cancelled() => {
                        return Err(ToolError::ExecutionFailed {
                            name: self.name().clone(),
                            message: "tool execution was cancelled by user".to_owned(),
                        });
                    }
                    res = rx => res,
                }
            } else {
                rx.await
            };
            let answer = answer.map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("question channel closed before user answered: {err}"),
            })?;

            serde_json::to_value(answer).map_err(|err| ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing UserQuestionAnswer: {err}"),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_ask_question_suspends_and_resumes_on_user_answer() {
        let broker = UserQuestionBroker::new();
        let tool = AskQuestionTool::new(broker.clone());

        let broker_for_ui = broker.clone();
        let (done_tx, done_rx) = oneshot::channel();
        crate::ownership::spawn_background_owned(
            None,
            crate::ownership::AsyncTaskKind::ToolCall,
            async move {
                let requested = broker_for_ui.wait_for_next_question().await;
                assert_eq!(requested.question, "Which GPU backend should we target?");
                assert_eq!(requested.options, vec!["Vulkan", "WebGPU", "Both"]);
                assert!(!requested.allow_multiple);
                assert_eq!(requested.questions.len(), 1);

                broker_for_ui
                    .submit_answer(UserQuestionAnswer {
                        question_id: requested.question_id,
                        selected_options: vec!["Both".to_owned()],
                        write_in_text: Some(
                            "Prioritize WebGPU subgroup reductions first.".to_owned(),
                        ),
                        skipped: false,
                        per_question_answers: Vec::new(),
                    })
                    .expect("submit_answer should succeed");
                done_tx.send(()).expect("done_tx send should succeed");
            },
        );

        let args = serde_json::json!({
            "question": "Which GPU backend should we target?",
            "options": ["Vulkan", "WebGPU", "Both"],
            "allow_multiple": false,
            "context_why": "Determining shader specialization flags."
        });

        let output = tool
            .execute(&args)
            .await
            .expect("ask_question should resume with answer");
        done_rx.await.expect("UI responder task should finish");

        let parsed: UserQuestionAnswer =
            serde_json::from_value(output).expect("valid UserQuestionAnswer");
        assert_eq!(parsed.selected_options, vec!["Both"]);
        assert_eq!(
            parsed.write_in_text.as_deref(),
            Some("Prioritize WebGPU subgroup reductions first.")
        );
        assert!(!parsed.skipped);
    }
}
