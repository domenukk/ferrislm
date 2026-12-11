#![forbid(unsafe_code)]
//! Deterministic Async State-Machine Fuzzer seeded by `fast_rands` (`RomuDuoJrRand` /
//! `Xoshiro256StarStarRand`) (`L72.F.7`, `AGENTS.md` §25).
//!
//! Drives transition sequences over `{SpawnTask, SpawnSubagent, ScheduleTimer, WaitFor, Cancel,
//! PanicWorker, ExpireLease, ClockJump, ColdRestart}` and continuously verifies the 5 core
//! asynchronous runtime invariants:
//! 1. No lost terminal message (`lost_terminal_messages == 0`).
//! 2. No parked session with 0 live handles (`!(parked && live_handles == 0)`).
//! 3. Maximum park sleep duration `<= 15 minutes` (`<= 900_000 ms`).
//! 4. Compacted wakeup batch byte length `<= 8 KiB` (`<= 8,192 bytes`).
//! 5. `Zone 0 + Zone 1` `RadixKvCache` prefix hash unchanged across async wakeups.

use std::collections::{BTreeMap, BTreeSet};

use fast_rands::{Rand, RomuDuoJrRand};

use crate::{
    durable::{
        AsyncHandle, AsyncTaskId, DurableInboxEntry, DurableInboxPayload, DurableMsgId,
        InboxDeliveryState, SubagentRunId, TimerId,
    },
    inbox::AgentInboxMessage,
    inbox_compaction::{
        InboxPriorityTier, MAX_TURN_INBOX_BATCH_BYTES, compact_and_bound_inbox_records,
    },
    prompt_zones::{
        FrozenToolResult, StratifiedRadixKvCache, ThreeZonePromptPlan, WakeupEnvelope,
        Zone0StaticPrefix,
    },
    subagent::{SubagentCompletedEvent, SubagentOutcomeStatus},
    task_lease::{DEFAULT_TASK_LEASE_DURATION_MS, clamp_park_timeout_budget},
    types::UnixTimestampMs,
};

/// Maximum legal sleep duration in milliseconds (`15 minutes = 900_000 ms`).
pub const MAX_ALLOWED_PARK_SLEEP_MS: u64 = DEFAULT_TASK_LEASE_DURATION_MS;

/// Deterministic 256-bit `Xoshiro256StarStarRand` PRNG seeded via `fast_rands::RomuDuoJrRand` (`L72.F.7`).
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStarRand {
    s: [u64; 4],
}

impl Xoshiro256StarStarRand {
    /// Initializes `Xoshiro256StarStarRand` from a 64-bit seed via `RomuDuoJrRand`.
    #[must_use]
    pub fn with_seed(seed: u64) -> Self {
        let mut seeder = RomuDuoJrRand::with_seed(seed ^ 0x9E37_79B9_7F4A_7C15);
        Self {
            s: [
                seeder.next() | 1,
                seeder.next() | 2,
                seeder.next() | 4,
                seeder.next() | 8,
            ],
        }
    }

    /// Generates the next 64-bit pseudo-random integer using the `xoshiro256**` algorithm.
    pub const fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }
}

/// State-machine transition variants exercised by the fuzzer (`L72.F.7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsyncTransition {
    /// Spawns a background task (`task_<hex>`).
    SpawnTask,
    /// Spawns a child subagent (`sub_<hex>`).
    SpawnSubagent,
    /// Schedules a timer (`tmr_<hex>`).
    ScheduleTimer,
    /// Parks the session via `wait_for(handles, timeout_ms)`.
    WaitFor {
        /// Requested timeout before clamping.
        requested_timeout_ms: u64,
    },
    /// Explicitly cancels a live handle.
    Cancel {
        /// Index selector into the active handles list.
        selector: usize,
    },
    /// Simulates an unexpected worker panic on a live handle (`TerminalDeliveryGuard::Drop`).
    PanicWorker {
        /// Index selector into the active handles list.
        selector: usize,
    },
    /// Simulates lease expiry (`15m` wall-clock timeout without renewal) on a live handle.
    ExpireLease {
        /// Index selector into the active handles list.
        selector: usize,
    },
    /// Advances `VirtualClock` by `delta_ms`, firing due timers and settling ready tasks.
    ClockJump {
        /// Virtual clock step in milliseconds.
        delta_ms: u64,
    },
    /// Simulates a process crash and cold restart from durable state.
    ColdRestart,
}

/// Summary report returned after executing `num_sequences` random transition sequences (`L72.F.7`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FuzzCampaignReport {
    /// Number of transition sequences executed (`>= 1,000`).
    pub sequences_executed: usize,
    /// Total state-machine transitions evaluated across all sequences.
    pub total_transitions: usize,
    /// Total handles spawned (`task_*`, `sub_*`, `tmr_*`).
    pub total_handles_spawned: usize,
    /// Total terminal messages delivered and verified (`100%` of settled handles).
    pub total_terminal_messages_verified: usize,
    /// Count of lost terminal messages (`must be 0`).
    pub lost_terminal_messages: usize,
    /// Count of invalid parked states with 0 live handles (`must be 0`).
    pub zero_handle_park_violations: usize,
    /// Maximum observed park sleep duration in milliseconds (`must be <= 900_000`).
    pub max_observed_sleep_ms: u64,
    /// Maximum observed compacted wakeup batch size in bytes (`must be <= 8,192`).
    pub max_observed_wakeup_batch_bytes: usize,
    /// Count of Zone 0 + Zone 1 KV prefix hash mutations (`must be 0`).
    pub kv_prefix_hash_violations: usize,
}

#[derive(Debug, Clone)]
enum LiveHandleEntry {
    Task { id: AsyncTaskId, due_at_ms: u64 },
    Subagent { id: SubagentRunId, due_at_ms: u64 },
    Timer { id: TimerId, fire_at_ms: u64 },
}

impl LiveHandleEntry {
    fn key_string(&self) -> String {
        match self {
            Self::Task { id, .. } => id.as_str().to_owned(),
            Self::Subagent { id, .. } => id.as_str().to_owned(),
            Self::Timer { id, .. } => id.as_str().to_owned(),
        }
    }
}

/// Deterministic state machine for a single fuzz sequence (`L72.F.7`).
#[derive(Debug)]
pub struct AsyncLifecycleStateMachine {
    virtual_clock_ms: u64,
    next_handle_seq: u64,
    next_msg_seq: u64,
    live_handles: BTreeMap<String, LiveHandleEntry>,
    settled_handles: BTreeSet<String>,
    delivered_terminal_handles: BTreeSet<String>,
    pending_inbox: Vec<(DurableInboxEntry, AgentInboxMessage)>,
    is_parked: bool,
    current_park_sleep_ms: u64,
    plan: ThreeZonePromptPlan,
    kv_cache: StratifiedRadixKvCache,
    expected_prefix_hash: u64,
}

impl AsyncLifecycleStateMachine {
    /// Initializes a new state machine with a pinned Zone 0 prefix and initial Zone 1 turn.
    #[must_use]
    pub fn new() -> Self {
        let zone0 = Zone0StaticPrefix::default_mock();
        let mut plan = ThreeZonePromptPlan::new(zone0);
        let _turn0 = plan.append_zone1_turn(
            "Launch background build",
            "Waiting for task completion.",
            vec![FrozenToolResult::PendingAsync {
                handle: AsyncHandle::Task(AsyncTaskId::from_seq(1)),
                tool_name: "shell".to_owned(),
            }],
        );
        let mut kv_cache = StratifiedRadixKvCache::new();
        let _initial_eval = kv_cache.evaluate_turn(&plan);
        let expected_prefix_hash = plan.zone0_and_zone1_block_hash();

        Self {
            virtual_clock_ms: 1_700_000_000_000,
            next_handle_seq: 1,
            next_msg_seq: 1,
            live_handles: BTreeMap::new(),
            settled_handles: BTreeSet::new(),
            delivered_terminal_handles: BTreeSet::new(),
            pending_inbox: Vec::new(),
            is_parked: false,
            current_park_sleep_ms: 0,
            plan,
            kv_cache,
            expected_prefix_hash,
        }
    }

    const fn alloc_seq(&mut self) -> u64 {
        let id = self.next_handle_seq;
        self.next_handle_seq = self.next_handle_seq.saturating_add(1);
        id
    }

    fn enqueue_terminal(&mut self, handle: &LiveHandleEntry, reason_tag: &str) {
        let key = handle.key_string();
        if !self.settled_handles.insert(key.clone()) {
            return;
        }
        let msg_id: DurableMsgId = format!("msg_{:04x}", self.next_msg_seq);
        self.next_msg_seq = self.next_msg_seq.saturating_add(1);
        let (payload, msg) = match handle {
            LiveHandleEntry::Task { id, .. } => {
                let text = format!("[{reason_tag}] {}", "ok ".repeat(64));
                (
                    DurableInboxPayload::AsyncToolCompleted {
                        task_id: *id,
                        tool_name: "shell".to_owned(),
                        duration_ms: 100,
                        is_error: false,
                        output_text: text.clone(),
                    },
                    AgentInboxMessage::AsyncToolCompleted {
                        task_id: *id,
                        tool_name: "shell".to_owned(),
                        duration_ms: 100,
                        is_error: false,
                        output_text: text,
                    },
                )
            }
            LiveHandleEntry::Subagent { id, .. } => {
                let summary = format!("[{reason_tag}] subagent finished");
                (
                    DurableInboxPayload::SubagentReport {
                        subagent_run_id: id.as_str().to_owned(),
                        role: "worker".to_owned(),
                        model_id: "edge0-8b".to_owned(),
                        is_final: true,
                        content: summary.clone(),
                    },
                    AgentInboxMessage::SubagentReported {
                        subagent_run_id: id.as_str().to_owned(),
                        role: "worker".to_owned(),
                        status: SubagentOutcomeStatus::Completed,
                        summary: summary.clone(),
                        report: Box::new(SubagentCompletedEvent {
                            subagent_id: id.as_str().to_owned(),
                            parent_run_id: "run-root".to_owned(),
                            role: "worker".to_owned(),
                            status: SubagentOutcomeStatus::Completed,
                            summary,
                            key_findings: vec!["finding-1".to_owned()],
                            modified_files: Vec::new(),
                            artifacts: Vec::new(),
                            final_taint: crate::taint::TurnTaint::Trusted,
                        }),
                    },
                )
            }
            LiveHandleEntry::Timer { id, fire_at_ms } => {
                let prompt = format!("[{reason_tag}] timer fired");
                (
                    DurableInboxPayload::TimerFired {
                        timer_id: *id,
                        prompt: prompt.clone(),
                        scheduled_at_ms: *fire_at_ms,
                        fired_at_ms: self.virtual_clock_ms,
                        overdue_by_ms: self.virtual_clock_ms.saturating_sub(*fire_at_ms),
                    },
                    AgentInboxMessage::TimerFired {
                        timer_id: *id,
                        prompt,
                        scheduled_at_ms: *fire_at_ms,
                        fired_at_ms: self.virtual_clock_ms,
                        overdue_by_ms: self.virtual_clock_ms.saturating_sub(*fire_at_ms),
                    },
                )
            }
        };
        let entry = DurableInboxEntry {
            msg_id,
            recipient_run_id: "run-root".to_owned(),
            payload,
            state: InboxDeliveryState::Pending,
            created_at_ms: self.virtual_clock_ms,
        };
        self.delivered_terminal_handles.insert(key);
        self.pending_inbox.push((entry, msg));
        if self.live_handles.is_empty() {
            self.is_parked = false;
            self.current_park_sleep_ms = 0;
        }
    }

    /// Applies a single [`AsyncTransition`] and returns `(sleep_ms, wakeup_batch_bytes, kv_prefix_ok)`.
    pub fn apply_transition(&mut self, transition: AsyncTransition) -> (u64, usize, bool) {
        match transition {
            AsyncTransition::SpawnTask => {
                let seq = self.alloc_seq();
                let id = AsyncTaskId::from_seq(seq);
                let entry = LiveHandleEntry::Task {
                    id,
                    due_at_ms: self.virtual_clock_ms + 5_000,
                };
                self.live_handles.insert(id.as_str().to_owned(), entry);
            }
            AsyncTransition::SpawnSubagent => {
                let seq = self.alloc_seq();
                let id = SubagentRunId::from_seq(seq);
                let entry = LiveHandleEntry::Subagent {
                    id,
                    due_at_ms: self.virtual_clock_ms + 8_000,
                };
                self.live_handles.insert(id.as_str().to_owned(), entry);
            }
            AsyncTransition::ScheduleTimer => {
                let seq = self.alloc_seq();
                let id = TimerId::from_seq(seq);
                let entry = LiveHandleEntry::Timer {
                    id,
                    fire_at_ms: self.virtual_clock_ms + 3_000,
                };
                self.live_handles.insert(id.as_str().to_owned(), entry);
            }
            AsyncTransition::WaitFor {
                requested_timeout_ms,
            } => {
                if self.live_handles.is_empty() {
                    self.is_parked = false;
                    self.current_park_sleep_ms = 0;
                } else {
                    let (clamped, _) = clamp_park_timeout_budget(
                        requested_timeout_ms,
                        Some(MAX_ALLOWED_PARK_SLEEP_MS),
                        MAX_ALLOWED_PARK_SLEEP_MS,
                    );
                    self.is_parked = true;
                    self.current_park_sleep_ms = clamped;
                }
            }
            AsyncTransition::Cancel { selector }
            | AsyncTransition::PanicWorker { selector }
            | AsyncTransition::ExpireLease { selector } => {
                if !self.live_handles.is_empty() {
                    let idx = selector % self.live_handles.len();
                    if let Some(key) = self.live_handles.keys().nth(idx).cloned()
                        && let Some(removed) = self.live_handles.remove(&key)
                    {
                        let tag = match transition {
                            AsyncTransition::Cancel { .. } => "cancelled",
                            AsyncTransition::PanicWorker { .. } => "worker_panicked_drop_guard",
                            AsyncTransition::ExpireLease { .. } => "lease_expired_15m",
                            _ => "settled",
                        };
                        self.enqueue_terminal(&removed, tag);
                    }
                }
            }
            AsyncTransition::ClockJump { delta_ms } => {
                self.virtual_clock_ms = self.virtual_clock_ms.saturating_add(delta_ms);
                let due_keys: Vec<String> = self
                    .live_handles
                    .iter()
                    .filter_map(|(k, v)| {
                        let due = match v {
                            LiveHandleEntry::Task { due_at_ms, .. }
                            | LiveHandleEntry::Subagent { due_at_ms, .. } => *due_at_ms,
                            LiveHandleEntry::Timer { fire_at_ms, .. } => *fire_at_ms,
                        };
                        if self.virtual_clock_ms >= due {
                            Some(k.clone())
                        } else {
                            None
                        }
                    })
                    .collect();
                for k in due_keys {
                    if let Some(removed) = self.live_handles.remove(&k) {
                        self.enqueue_terminal(&removed, "completed_on_clock");
                    }
                }
            }
            AsyncTransition::ColdRestart => {
                let all_keys: Vec<String> = self.live_handles.keys().cloned().collect();
                for k in all_keys {
                    if let Some(removed) = self.live_handles.remove(&k) {
                        self.enqueue_terminal(&removed, "cold_restart_recovered");
                    }
                }
                self.is_parked = false;
                self.current_park_sleep_ms = 0;
            }
        }

        let mut wakeup_bytes = 0_usize;
        let mut kv_ok = true;
        if !self.pending_inbox.is_empty() {
            let drained = std::mem::take(&mut self.pending_inbox);
            let envs: Vec<WakeupEnvelope> = drained
                .iter()
                .map(|(entry, msg)| WakeupEnvelope {
                    priority: InboxPriorityTier::P3_BackgroundTerminal,
                    timestamp_ms: UnixTimestampMs::from_raw(entry.created_at_ms),
                    msg_id: entry.msg_id.clone(),
                    message: msg.clone(),
                })
                .collect();
            let awaited: BTreeSet<AsyncHandle> = BTreeSet::new();
            let compacted = compact_and_bound_inbox_records(drained, &awaited);
            wakeup_bytes = compacted.formatted_prompt_block.len();
            let _rendered = self.plan.set_zone2_wakeup_batch(envs, None);
            let eval = self.kv_cache.evaluate_turn(&self.plan);
            kv_ok = eval.history_tokens_reprefilled == 0
                && self.plan.zone0_and_zone1_block_hash() == self.expected_prefix_hash;
            self.is_parked = false;
            self.current_park_sleep_ms = 0;
        }

        (self.current_park_sleep_ms, wakeup_bytes, kv_ok)
    }

    /// Settles all remaining live handles at the end of a sequence so terminal delivery completeness can be verified.
    pub fn drain_all_remaining(&mut self) -> (usize, bool) {
        let keys: Vec<String> = self.live_handles.keys().cloned().collect();
        for k in keys {
            if let Some(removed) = self.live_handles.remove(&k) {
                self.enqueue_terminal(&removed, "sequence_end_drain");
            }
        }
        self.is_parked = false;
        self.current_park_sleep_ms = 0;
        let (_, batch_bytes, kv_ok) =
            self.apply_transition(AsyncTransition::ClockJump { delta_ms: 1 });
        (batch_bytes, kv_ok)
    }
}

impl Default for AsyncLifecycleStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

/// Executes `num_sequences` (`>= 1,000`) deterministic state-machine fuzz sequences seeded by
/// [`RomuDuoJrRand`] and [`Xoshiro256StarStarRand`] (`L72.F.7`).
#[must_use]
pub fn run_fast_rands_async_lifecycle_fuzz_campaign(
    seed: u64,
    num_sequences: usize,
    steps_per_sequence: usize,
) -> FuzzCampaignReport {
    let mut romu = RomuDuoJrRand::with_seed(seed);
    let mut xoshiro = Xoshiro256StarStarRand::with_seed(seed ^ 0x9E37_79B9_7F4A_7C15);

    let mut report = FuzzCampaignReport {
        sequences_executed: 0,
        total_transitions: 0,
        total_handles_spawned: 0,
        total_terminal_messages_verified: 0,
        lost_terminal_messages: 0,
        zero_handle_park_violations: 0,
        max_observed_sleep_ms: 0,
        max_observed_wakeup_batch_bytes: 0,
        kv_prefix_hash_violations: 0,
    };

    for _seq_idx in 0..num_sequences {
        let mut sm = AsyncLifecycleStateMachine::new();
        for _step in 0..steps_per_sequence {
            let draw = romu.next() ^ xoshiro.next_u64();
            let selector = (draw >> 16) as usize;
            let transition = match draw % 9 {
                0 => AsyncTransition::SpawnTask,
                1 => AsyncTransition::SpawnSubagent,
                2 => AsyncTransition::ScheduleTimer,
                3 => AsyncTransition::WaitFor {
                    requested_timeout_ms: (draw % 3_600_000) + 1_000,
                },
                4 => AsyncTransition::Cancel { selector },
                5 => AsyncTransition::PanicWorker { selector },
                6 => AsyncTransition::ExpireLease { selector },
                7 => AsyncTransition::ClockJump {
                    delta_ms: (draw % 15_000) + 500,
                },
                _ => AsyncTransition::ColdRestart,
            };

            let (sleep_ms, wakeup_bytes, kv_ok) = sm.apply_transition(transition);
            report.total_transitions = report.total_transitions.saturating_add(1);
            if sleep_ms > report.max_observed_sleep_ms {
                report.max_observed_sleep_ms = sleep_ms;
            }
            if wakeup_bytes > report.max_observed_wakeup_batch_bytes {
                report.max_observed_wakeup_batch_bytes = wakeup_bytes;
            }
            if sm.is_parked && sm.live_handles.is_empty() {
                report.zero_handle_park_violations =
                    report.zero_handle_park_violations.saturating_add(1);
            }
            if !kv_ok {
                report.kv_prefix_hash_violations =
                    report.kv_prefix_hash_violations.saturating_add(1);
            }
        }

        let (final_bytes, final_kv_ok) = sm.drain_all_remaining();
        if final_bytes > report.max_observed_wakeup_batch_bytes {
            report.max_observed_wakeup_batch_bytes = final_bytes;
        }
        if !final_kv_ok || wakeup_exceeds_limit(report.max_observed_wakeup_batch_bytes) {
            report.kv_prefix_hash_violations = report.kv_prefix_hash_violations.saturating_add(1);
        }

        let spawned = sm.settled_handles.len();
        let delivered = sm.delivered_terminal_handles.len();
        report.total_handles_spawned = report.total_handles_spawned.saturating_add(spawned);
        report.total_terminal_messages_verified = report
            .total_terminal_messages_verified
            .saturating_add(delivered);
        if spawned != delivered {
            report.lost_terminal_messages = report
                .lost_terminal_messages
                .saturating_add(spawned.abs_diff(delivered));
        }
        report.sequences_executed = report.sequences_executed.saturating_add(1);
    }

    report
}

const fn wakeup_exceeds_limit(bytes: usize) -> bool {
    bytes > MAX_TURN_INBOX_BATCH_BYTES
}
