#![forbid(unsafe_code)]
//! Wait-Free `ArcSwap<AgentActivitySnapshot>`: Strongly-Typed, $O(1)$ Introspection API for
//! Tasks, Subagents, Timers, Goals & Parked Turns (`L72.E.1`).
//!
//! Readers (`manage_tasks(list)`, `ChatApp::activity_snapshot`, CLI, and 60 Hz Flutter UI)
//! call [`ArcSwap::load_full`](crate::subagents::activity_snapshot::ArcSwap::load_full) in $O(1)$ with **0 locks on the active slot and 0 heap allocations**
//! (`Arc::clone` only increments the atomic strong count).

use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use serde::{Deserialize, Serialize};

use crate::tools::schedule::{
    AsyncHandle, AsyncTaskId, SubagentRunId, TaskSummary, TimerId, WakePolicy,
};

const RCU_SLOT_COUNT: usize = 8;
const RCU_SLOT_MASK: usize = RCU_SLOT_COUNT - 1;

/// Wait-free multi-slot Read-Copy-Update (`RCU`) container publishing immutable `Arc<T>` snapshots (`L72.E.1`).
///
/// Writers stage new `Arc<T>` instances into the next inactive slot `(write_seq + 1) & 7` before
/// atomically advancing `active_slot` with `Ordering::Release`. Readers load `active_slot` with
/// `Ordering::Acquire` and clone the `Arc<T>` with **0 heap allocations** and zero writer contention.
#[derive(Debug)]
pub struct ArcSwap<T> {
    slots: [RwLock<Arc<T>>; RCU_SLOT_COUNT],
    active_slot: AtomicUsize,
    write_seq: AtomicUsize,
    version: AtomicU64,
}

impl<T: Default> Default for ArcSwap<T> {
    fn default() -> Self {
        Self::new(Arc::new(T::default()))
    }
}

impl<T> ArcSwap<T> {
    /// Creates a new [`ArcSwap`] initialized with `initial`.
    #[must_use]
    pub fn new(initial: Arc<T>) -> Self {
        let slots = [
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(initial),
        ];
        Self {
            slots,
            active_slot: AtomicUsize::new(0),
            write_seq: AtomicUsize::new(0),
            version: AtomicU64::new(1),
        }
    }

    const fn slot(&self, idx: usize) -> &RwLock<Arc<T>> {
        let [s0, s1, s2, s3, s4, s5, s6, s7] = &self.slots;
        match idx & RCU_SLOT_MASK {
            0 => s0,
            1 => s1,
            2 => s2,
            3 => s3,
            4 => s4,
            5 => s5,
            6 => s6,
            _ => s7,
        }
    }

    /// Returns a cloned `Arc<T>` of the currently published snapshot in $O(1)$ with **0 heap allocations**.
    #[must_use]
    pub fn load_full(&self) -> Arc<T> {
        let idx = self.active_slot.load(Ordering::Acquire) & RCU_SLOT_MASK;
        match self.slot(idx).read() {
            Ok(guard) => Arc::clone(&guard),
            Err(poisoned) => Arc::clone(&poisoned.into_inner()),
        }
    }

    /// Publishes `new_val` into the next RCU slot and atomically advances `active_slot`.
    pub fn store(&self, new_val: Arc<T>) {
        let next_idx = (self
            .write_seq
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1))
            & RCU_SLOT_MASK;
        match self.slot(next_idx).write() {
            Ok(mut guard) => *guard = new_val,
            Err(poisoned) => *poisoned.into_inner() = new_val,
        }
        self.active_slot.store(next_idx, Ordering::Release);
        self.version.fetch_add(1, Ordering::Release);
    }

    /// Atomically publishes `new_val` and returns the previously active `Arc<T>`.
    #[must_use]
    pub fn swap(&self, new_val: Arc<T>) -> Arc<T> {
        let prev = self.load_full();
        self.store(new_val);
        prev
    }

    /// Returns the monotonically increasing publication version counter.
    #[must_use]
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }
}

/// Summary of an active or recently completed subagent run (`L72.E.1`, `L72.E.5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentRunSummary {
    /// Compact handle (`sub_<16-hex>`).
    pub run_id: SubagentRunId,
    /// Owning parent run identifier.
    pub parent_run_id: String,
    /// Optional parent task handle (`task_0001`) when spawned as a child of a background task (`L73.D.1`, `L73.D.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<AsyncTaskId>,
    /// Assigned subagent role or task description.
    pub role: String,
    /// Model identifier or tier tag (`L73.D.2`).
    #[serde(default)]
    pub model_id: String,
    /// Model tier (`"fast"`, `"reasoning"`, `"flm-subagent"`).
    #[serde(default)]
    pub model_tier: String,
    /// Lifecycle state tag (`"running"`, `"completed"`, `"failed"`, `"cancelled"`) (`L73.D.2`).
    #[serde(default)]
    pub state: String,
    /// Lifecycle status (`"running"`, `"completed"`, `"failed"`, `"cancelled"`).
    pub status: String,
    /// Step index completed by this subagent (`L73.D.2`).
    #[serde(default)]
    pub step_index: u32,
    /// Total tokens generated by this subagent (`L73.D.2`).
    #[serde(default)]
    pub tokens_generated: u64,
    /// Start timestamp in Unix milliseconds.
    pub started_at_ms: u64,
    /// Elapsed runtime in milliseconds.
    pub elapsed_ms: u64,
    /// Total UTF-8 bytes streamed into the subagent's 64 KiB `LogRingBuffer`.
    pub total_log_bytes: u64,
    /// Bounded UTF-8 preview of the subagent's latest output tail.
    pub latest_tail: String,
    /// Last tool invoked by this subagent (`L73.D.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_tool_call: Option<String>,
    /// Live delta preview of output text (`L73.D.2`).
    #[serde(default)]
    pub live_delta_preview: String,
}

/// Summary of a scheduled one-shot or recurring cron timer (`L72.E.1`, `L73.D.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimerSummary {
    /// Compact timer identifier (`tmr_<hex>`).
    pub timer_id: TimerId,
    /// Owning agent run identifier.
    pub owner_run_id: String,
    /// Prompt injected when the timer fires.
    pub prompt: String,
    /// Current state (`"armed"`, `"fired"`, `"disarmed"`).
    pub state: String,
    /// Next scheduled wall-clock fire timestamp in Unix milliseconds.
    pub fire_at_unix_ms: u64,
    /// Optional repeating interval in milliseconds.
    pub repeat_interval_ms: Option<u64>,
    /// Optional 5-field cron expression.
    pub cron_expr: Option<String>,
    /// Schedule specification string (`L73.D.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule_spec: Option<String>,
    /// Payload kind tag: "Prompt" or `PythonScript` (`L73.D.2`).
    #[serde(default)]
    pub payload_kind: String,
    /// Human-readable timer description (`L73.D.2`).
    #[serde(default)]
    pub description: String,
    /// Next scheduled wall-clock fire timestamp in Unix milliseconds (`L73.D.2`).
    #[serde(default)]
    pub next_fire_at_unix_ms: u64,
    /// Timestamp of most recent firing in Unix milliseconds (`L73.D.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_fired_at_unix_ms: Option<u64>,
    /// Iterations remaining for repeating schedules (`L73.D.2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations_remaining: Option<u32>,
    /// Whether this timer is currently enabled/armed (`L73.D.2`).
    #[serde(default)]
    pub enabled: bool,
    /// Whether native OS alarm is registered (`L73.D.2`).
    #[serde(default)]
    pub os_alarm_registered: bool,
}

/// Summary of an active `/goal` autonomous loop (`L72.E.1`, `L72.E.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalSummary {
    /// Unique goal identifier (`goal_<hex>`).
    pub goal_id: String,
    /// Natural-language goal statement.
    pub statement: String,
    /// Completed judge iterations so far.
    pub iteration_count: u32,
    /// Maximum allowed iterations before termination.
    pub max_iterations: u32,
    /// Lifecycle status (`"active"`, `"satisfied"`, `"exhausted"`).
    pub status: String,
    /// Most recent judge verdict summary, if any.
    pub latest_verdict: Option<String>,
    /// Ordered history of judge verdicts recorded across iterations (`L72.E.4`).
    #[serde(default)]
    pub verdict_history: Vec<crate::goal_persistence::GoalJudgeVerdict>,
}

/// Summary of an open interactive user question (`qst_<hex>`) awaiting user answer (`L72.E.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenQuestionSummary {
    /// Strongly-typed question identifier (`qst_<hex>`).
    pub question_id: crate::durable::QuestionId,
    /// Clarifying question text displayed to the user.
    pub question: String,
    /// Selectable multiple-choice option labels.
    pub options: Vec<String>,
    /// Whether multiple options can be selected simultaneously.
    pub allow_multiple: bool,
    /// Optional explanation of why the question is being asked.
    pub context_why: Option<String>,
    /// Timestamp when the question was asked in Unix milliseconds.
    pub asked_at_ms: u64,
}

/// Summary of a pending host OS / desktop / mobile intent (`int_<hex>`) (`L72.E.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingIntentSummary {
    /// Strongly-typed intent identifier (`int_<hex>`).
    pub intent_id: crate::durable::IntentId,
    /// Kind of intent (`"open_url"`, `"share_sheet"`, `"oauth_callback"`, `"file_picker"`).
    pub intent_kind: String,
    /// Target URI or action descriptor.
    pub target_uri_or_action: String,
    /// Timestamp when the intent was launched in Unix milliseconds.
    pub requested_at_ms: u64,
}

/// Summary of a parked agent turn awaiting a wake-condition set (`L72.E.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParkedTurnSummary {
    /// Parked conversation/run identifier.
    pub run_id: String,
    /// Timestamp when the turn entered `IdleAwaitingInbox` / `StepControl::Park`.
    pub parked_since_ms: u64,
    /// Wake policy (`Any`, `All`, or `AnyOrTimeoutMs`).
    pub wake_policy: WakePolicy,
    /// Handles awaited by the parked turn (`task_*`, `sub_*`, `tmr_*`, `qst_*`, `int_*`, `evt_*`).
    pub awaited_handles: Arc<[AsyncHandle]>,
}

/// Immutable, strongly-typed activity snapshot published via [`ArcSwap`] (`L72.E.1`, `L72.E.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentActivitySnapshot {
    /// Monotonically increasing snapshot publication sequence number.
    pub sequence: u64,
    /// Timestamp when this snapshot was materialized in Unix milliseconds.
    pub captured_at_ms: u64,
    /// Active and recently settled background tasks (`task_*`, `sub_*`, `tmr_*`).
    pub tasks: Arc<[TaskSummary]>,
    /// Active and recently settled child subagent runs (`sub_<16-hex>`).
    pub subagents: Arc<[SubagentRunSummary]>,
    /// Armed and recently fired/disarmed timers (`tmr_*`).
    pub timers: Arc<[TimerSummary]>,
    /// Active `/goal` autonomous loops.
    pub goals: Arc<[GoalSummary]>,
    /// Currently open interactive user questions (`qst_<hex>`, `L72.E.6`).
    #[serde(default)]
    pub open_questions: Arc<[OpenQuestionSummary]>,
    /// Currently pending host OS / UI intents (`int_<hex>`, `L72.E.6`).
    #[serde(default)]
    pub pending_intents: Arc<[PendingIntentSummary]>,
    /// Currently parked turn wake-set descriptor, if a turn is parked.
    pub parked: Option<ParkedTurnSummary>,
}

impl Default for AgentActivitySnapshot {
    fn default() -> Self {
        Self {
            sequence: 0,
            captured_at_ms: 0,
            tasks: Arc::from([]),
            subagents: Arc::from([]),
            timers: Arc::from([]),
            goals: Arc::from([]),
            open_questions: Arc::from([]),
            pending_intents: Arc::from([]),
            parked: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INITIAL_SEQ: u64 = 10;
    const STORE_COUNT: u64 = 12;
    const SWAP_SEQ: u64 = 99;
    const INITIAL_VERSION: u64 = 1;

    #[test]
    fn arc_swap_store_and_swap_cycle_all_rcu_slots_without_cloning_on_store() {
        let initial = Arc::new(AgentActivitySnapshot {
            sequence: INITIAL_SEQ,
            ..AgentActivitySnapshot::default()
        });
        let swap_cell = ArcSwap::new(Arc::clone(&initial));
        assert_eq!(swap_cell.version(), INITIAL_VERSION);
        assert_eq!(swap_cell.load_full().sequence, INITIAL_SEQ);

        for step in 1..=STORE_COUNT {
            let next_seq = INITIAL_SEQ + step;
            let candidate = Arc::new(AgentActivitySnapshot {
                sequence: next_seq,
                ..AgentActivitySnapshot::default()
            });
            swap_cell.store(Arc::clone(&candidate));
            assert_eq!(
                Arc::strong_count(&candidate),
                2,
                "store must place Arc directly into active RCU slot without extra clones"
            );
            assert_eq!(swap_cell.load_full().sequence, next_seq);
            assert_eq!(swap_cell.version(), INITIAL_VERSION + step);
        }

        let prev = swap_cell.swap(Arc::new(AgentActivitySnapshot {
            sequence: SWAP_SEQ,
            ..AgentActivitySnapshot::default()
        }));
        assert_eq!(prev.sequence, INITIAL_SEQ + STORE_COUNT);
        assert_eq!(swap_cell.load_full().sequence, SWAP_SEQ);
        assert_eq!(swap_cell.version(), INITIAL_VERSION + STORE_COUNT + 1);
    }
}
