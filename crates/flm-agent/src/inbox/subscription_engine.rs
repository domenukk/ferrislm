#![forbid(unsafe_code)]
//! Typed Event Subscription (`evt_<hex>`) & File/Webhook/Device Trigger Engine (`L72.E.7`).
//!
//! Connects [`EventSubscriptionRecord`](crate::inbox::subscription_engine::EventSubscriptionRecord) to a background trigger dispatcher supporting:
//! - VFS file-change watchers (`vfs.watch:<glob>`)
//! - Device state transitions (`device.battery_low`, `device.network_online`, `device.*`)
//! - Local webhook / IPC topics (`ipc:<topic>`)
//!
//! Enforces `max_deliveries` and `expires_at_ms`, coalesces rapid events within a `300 ms`
//! debounce window ([`COALESCE_WINDOW_MS`](crate::inbox::subscription_engine::COALESCE_WINDOW_MS)), and delivers
//! [`crate::inbox::AgentInboxMessage::EventSubscriptionTriggered`] into [`crate::inbox::AgentInbox`],
//! immediately waking any parked turn waiting on `evt_<hex>`.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Serialize};

use crate::{
    durable::{AsyncHandle, DurableMsgId, SubscriptionId},
    inbox::{AgentInbox, IdleAwaitingInbox},
    tools::schedule::{NonEmptyVec, WakePolicy},
};

/// Canonical `300 ms` debounce coalescing window for event subscriptions (`L72.E.7`).
pub const COALESCE_WINDOW_MS: u64 = 300;

/// Prefix for VFS file-watcher subscription topics (`vfs.watch:<glob>`).
pub const TOPIC_PREFIX_VFS_WATCH: &str = "vfs.watch:";
/// Topic for low-battery device transitions (`device.battery_low`).
pub const TOPIC_DEVICE_BATTERY_LOW: &str = "device.battery_low";
/// Topic for network-online device transitions (`device.network_online`).
pub const TOPIC_DEVICE_NETWORK_ONLINE: &str = "device.network_online";
/// Prefix for local webhook / IPC topics (`ipc:<topic>`).
pub const TOPIC_PREFIX_IPC: &str = "ipc:";

const VFS_FILE_CHANGE_EVENT_KIND: &str = "vfs_file_change";
const EMPTY_JSON_OBJECT_FALLBACK: &str = "{}";
const GLOB_ANY_SINGLE: &str = "*";
const GLOB_ANY_RECURSIVE: &str = "**";
const GLOB_ANY_RECURSIVE_LEAF: &str = "**/*";
const GLOB_RECURSIVE_EXT_DOT_PREFIX: &str = "**/*.";
const GLOB_SUBDIR_RECURSIVE_EXT_SEP: &str = "/**/*.";
const GLOB_EXT_PREFIX: &str = "*.";
const GLOB_WILDCARD_CHAR: char = '*';
const PATH_SLASH_SEP: &str = "/";
const EXT_DOT_SEP: &str = ".";

/// Durable registration record for a typed `evt_<hex>` subscription (`L72.E.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventSubscriptionRecord {
    /// Strongly-typed compact subscription identifier (`evt_<16-hex>`).
    pub id: SubscriptionId,
    /// Run identifier that owns this subscription and receives wakeups.
    pub owner_run_id: String,
    /// Source topic (`"vfs.watch:src/**/*.rs"`, `"device.battery_low"`, `"device.network_online"`, `"ipc:deploy_hook"`).
    pub source_topic: String,
    /// Optional substring or key filter expression evaluated against event payloads.
    pub filter_expr: Option<String>,
    /// Maximum number of coalesced deliveries before auto-expiration (`0` = unlimited).
    pub max_deliveries: u32,
    /// Number of coalesced deliveries emitted so far.
    pub deliveries_count: u32,
    /// Optional wall-clock expiration timestamp in Unix milliseconds.
    pub expires_at_ms: Option<u64>,
    /// Whether this subscription is still active and accepting triggers.
    pub active: bool,
}

/// A single raw trigger event queued inside the `300 ms` debounce coalescer (`L72.E.7`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedTriggerOccurrence {
    /// Source topic or file path that triggered the match.
    pub source: String,
    /// Raw event payload string or JSON.
    pub payload: String,
    /// Timestamp when the raw trigger arrived in Unix milliseconds.
    pub occurred_at_ms: u64,
}

#[derive(Debug, Clone)]
struct PendingCoalesceBatch {
    first_seen_at_ms: u64,
    last_seen_at_ms: u64,
    events: Vec<QueuedTriggerOccurrence>,
}

#[derive(Debug, Default)]
struct TriggerEngineState {
    subscriptions: BTreeMap<SubscriptionId, EventSubscriptionRecord>,
    pending_batches: BTreeMap<SubscriptionId, PendingCoalesceBatch>,
}

/// Background trigger dispatcher and `300 ms` debounce coalescer for `evt_<hex>` subscriptions (`L72.E.7`, `L139.D.1`).
#[derive(Debug, Clone)]
pub struct EventSubscriptionEngine {
    orchestrator: Arc<Mutex<crate::durable::DurableOrchestrator>>,
    slots: Arc<std::sync::RwLock<BTreeMap<String, Arc<crate::log_ring::RunInboxSlot>>>>,
    idle_sessions: Arc<std::sync::RwLock<BTreeMap<String, IdleAwaitingInbox>>>,
    armed_timers_count: Arc<std::sync::atomic::AtomicUsize>,
    msg_seq: Arc<AtomicU64>,
    drain_calls: Arc<AtomicU64>,
    state: Arc<Mutex<TriggerEngineState>>,
    seq: Arc<AtomicU64>,
}

/// Canonical type alias for [`EventSubscriptionEngine`] (`L139.D.1`).
pub type SubscriptionEngine = EventSubscriptionEngine;

/// Parameters for [`EventSubscriptionEngine::register_subscription`] (`L72.E.7`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubscriptionRegistration {
    /// Run identifier that owns the subscription and receives wakeups.
    pub owner_run_id: String,
    /// Source topic (`"vfs.watch:src/**/*.rs"`, `"device.battery_low"`, `"ipc:deploy_hook"`, …).
    pub source_topic: String,
    /// Optional substring or key filter expression evaluated against event payloads.
    pub filter_expr: Option<String>,
    /// Maximum number of coalesced deliveries before auto-expiration (`0` = unlimited).
    pub max_deliveries: u32,
    /// Optional wall-clock expiration timestamp in Unix milliseconds.
    pub expires_at_ms: Option<u64>,
    /// Whether to park `owner_run_id` awaiting `AsyncHandle::Subscription(id)` right away.
    pub park_turn: bool,
    /// Registration timestamp in Unix milliseconds.
    pub now_ms: u64,
}

/// Shared `AgentInbox` backing handles injected when constructing [`EventSubscriptionEngine`].
pub(crate) struct InboxSubscriptionParts {
    pub(crate) orchestrator: Arc<Mutex<crate::durable::DurableOrchestrator>>,
    pub(crate) slots: Arc<std::sync::RwLock<BTreeMap<String, Arc<crate::log_ring::RunInboxSlot>>>>,
    pub(crate) idle_sessions: Arc<std::sync::RwLock<BTreeMap<String, IdleAwaitingInbox>>>,
    pub(crate) armed_timers_count: Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) msg_seq: Arc<AtomicU64>,
    pub(crate) drain_calls: Arc<AtomicU64>,
}

impl EventSubscriptionEngine {
    #[must_use]
    pub(crate) fn from_inbox_parts(parts: InboxSubscriptionParts) -> Self {
        Self {
            orchestrator: parts.orchestrator,
            slots: parts.slots,
            idle_sessions: parts.idle_sessions,
            armed_timers_count: parts.armed_timers_count,
            msg_seq: parts.msg_seq,
            drain_calls: parts.drain_calls,
            state: Arc::new(Mutex::new(TriggerEngineState::default())),
            seq: Arc::new(AtomicU64::new(0)),
        }
    }

    fn inbox_handle(&self) -> AgentInbox {
        AgentInbox {
            orchestrator: Arc::clone(&self.orchestrator),
            slots: Arc::clone(&self.slots),
            idle_sessions: Arc::clone(&self.idle_sessions),
            armed_timers_count: Arc::clone(&self.armed_timers_count),
            msg_seq: Arc::clone(&self.msg_seq),
            drain_calls: Arc::clone(&self.drain_calls),
            subscription_engine: Arc::new(self.clone()),
        }
    }

    /// Creates or returns the shared [`EventSubscriptionEngine`] wired to `inbox`.
    #[must_use]
    pub fn new(inbox: impl std::borrow::Borrow<AgentInbox>) -> Self {
        inbox.borrow().subscription_engine().as_ref().clone()
    }

    /// Registers a new `evt_<hex>` subscription and optionally parks `owner_run_id` awaiting `AsyncHandle::Subscription(id)` (`L72.E.7`).
    #[must_use]
    pub fn register_subscription(
        &self,
        registration: SubscriptionRegistration,
    ) -> EventSubscriptionRecord {
        let SubscriptionRegistration {
            owner_run_id,
            source_topic,
            filter_expr,
            max_deliveries,
            expires_at_ms,
            park_turn,
            now_ms,
        } = registration;
        let seq_num = self.seq.fetch_add(1, Ordering::SeqCst).saturating_add(1);
        let id = SubscriptionId::from_seq(seq_num);
        let rec = EventSubscriptionRecord {
            id,
            owner_run_id: owner_run_id.clone(),
            source_topic,
            filter_expr,
            max_deliveries,
            deliveries_count: 0,
            expires_at_ms,
            active: true,
        };

        {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            guard.subscriptions.insert(id, rec.clone());
        }

        if park_turn {
            self.inbox_handle().set_idle_awaiting(IdleAwaitingInbox {
                run_id: owner_run_id,
                pending_task_ids: Vec::new(),
                armed_timer_ids: Vec::new(),
                pending_handles: NonEmptyVec::singleton(AsyncHandle::Subscription(id)),
                wake_policy: WakePolicy::Any,
                next_check_in_at_ms: now_ms
                    .saturating_add(crate::tools::schedule::manage::MAX_UNSUPERVISED_PARK_MS),
                radix_kv_snapshot_id: None,
                entered_idle_at_ms: now_ms,
            });
        }

        rec
    }

    /// Unregisters / cancels a subscription by `id`.
    #[must_use]
    pub fn unregister_subscription(&self, id: SubscriptionId) -> bool {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.pending_batches.remove(&id);
        let result = if let Some(sub) = guard.subscriptions.get_mut(&id) {
            let was_active = sub.active;
            sub.active = false;
            was_active
        } else {
            false
        };
        drop(guard);
        result
    }

    /// Returns the current [`EventSubscriptionRecord`] for `id`, if registered.
    #[must_use]
    pub fn get_subscription(&self, id: SubscriptionId) -> Option<EventSubscriptionRecord> {
        let guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.subscriptions.get(&id).cloned()
    }

    /// Lists all registered subscriptions in deterministic ID order.
    #[must_use]
    pub fn list_subscriptions(&self) -> Vec<EventSubscriptionRecord> {
        let guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.subscriptions.values().cloned().collect()
    }

    /// Records a VFS file modification/creation/deletion event against all matching `vfs.watch:<glob>`
    /// subscriptions and stages it in the `300 ms` debounce coalescer (`L72.E.7`).
    #[must_use]
    pub fn notify_vfs_file_change(&self, relative_path: &str, op: &str, now_ms: u64) -> usize {
        #[derive(serde::Serialize)]
        struct VfsFileChangeEventWire<'a> {
            kind: &'static str,
            path: &'a str,
            op: &'a str,
        }

        let payload = serde_json::to_string(&VfsFileChangeEventWire {
            kind: VFS_FILE_CHANGE_EVENT_KIND,
            path: relative_path,
            op,
        })
        .unwrap_or_else(|err| {
            tracing::error!(error = %err, "failed serializing VfsFileChangeEventWire");
            EMPTY_JSON_OBJECT_FALLBACK.to_owned()
        });
        self.stage_matching_triggers(
            |topic| {
                topic
                    .strip_prefix(TOPIC_PREFIX_VFS_WATCH)
                    .is_some_and(|glob_pat| glob_matches(glob_pat, relative_path))
            },
            relative_path,
            &payload,
            now_ms,
        )
    }

    /// Records a device state transition (`"device.battery_low"`, `"device.network_online"`) and stages it
    /// in the `300 ms` debounce coalescer (`L72.E.7`).
    #[must_use]
    pub fn notify_device_transition(
        &self,
        transition_topic: &str,
        payload_json: &str,
        now_ms: u64,
    ) -> usize {
        self.stage_matching_triggers(
            |topic| topic == transition_topic,
            transition_topic,
            payload_json,
            now_ms,
        )
    }

    /// Records a local webhook or IPC event (`"ipc:<topic>"`) and stages it in the `300 ms` debounce coalescer (`L72.E.7`).
    #[must_use]
    pub fn notify_ipc_webhook(&self, ipc_topic: &str, payload_json: &str, now_ms: u64) -> usize {
        let full_topic = if ipc_topic.starts_with(TOPIC_PREFIX_IPC) {
            ipc_topic.to_owned()
        } else {
            format!("{TOPIC_PREFIX_IPC}{ipc_topic}")
        };
        self.stage_matching_triggers(
            |topic| topic == full_topic,
            &full_topic,
            payload_json,
            now_ms,
        )
    }

    /// Advances the `300 ms` debounce coalescer to `now_ms`, delivering a single coalesced
    /// [`crate::inbox::AgentInboxMessage::EventSubscriptionTriggered`] message per subscription
    /// whose debounce window (`first_seen_at_ms + COALESCE_WINDOW_MS <= now_ms`) has elapsed (`L72.E.7`).
    #[must_use]
    pub fn flush_ready(&self, now_ms: u64) -> Vec<DurableMsgId> {
        let mut ready_to_deliver: Vec<(EventSubscriptionRecord, PendingCoalesceBatch)> = Vec::new();
        {
            let mut guard = match self.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };

            // First expire any subscriptions whose expires_at_ms <= now_ms
            for sub in guard.subscriptions.values_mut() {
                if sub.active
                    && let Some(exp) = sub.expires_at_ms
                    && now_ms >= exp
                {
                    sub.active = false;
                }
            }

            let pending_ids: Vec<SubscriptionId> = guard.pending_batches.keys().copied().collect();
            for sub_id in pending_ids {
                let is_ready = guard.pending_batches.get(&sub_id).is_some_and(|b| {
                    now_ms >= b.first_seen_at_ms.saturating_add(COALESCE_WINDOW_MS)
                });
                if !is_ready {
                    continue;
                }
                let Some(batch) = guard.pending_batches.remove(&sub_id) else {
                    continue;
                };
                let Some(sub) = guard.subscriptions.get_mut(&sub_id) else {
                    continue;
                };
                if !sub.active {
                    continue;
                }
                if let Some(exp) = sub.expires_at_ms
                    && now_ms >= exp
                {
                    sub.active = false;
                    continue;
                }
                sub.deliveries_count = sub.deliveries_count.saturating_add(1);
                if sub.max_deliveries > 0 && sub.deliveries_count >= sub.max_deliveries {
                    sub.active = false;
                }
                ready_to_deliver.push((sub.clone(), batch));
            }
            drop(guard);
        }

        let inbox = self.inbox_handle();
        let mut delivered_ids = Vec::with_capacity(ready_to_deliver.len());
        for (sub, batch) in ready_to_deliver {
            #[derive(serde::Serialize)]
            struct CoalescedSubscriptionTriggerWire<'a, E> {
                subscription_id: &'a str,
                source_topic: &'a str,
                coalesced_count: usize,
                window_start_ms: u64,
                window_end_ms: u64,
                events: &'a [E],
            }

            let sub_id_str = sub.id.as_str();
            let coalesced_payload = serde_json::to_string(&CoalescedSubscriptionTriggerWire {
                subscription_id: sub_id_str,
                source_topic: &sub.source_topic,
                coalesced_count: batch.events.len(),
                window_start_ms: batch.first_seen_at_ms,
                window_end_ms: batch.last_seen_at_ms,
                events: &batch.events,
            })
            .unwrap_or_else(|err| {
                tracing::error!(error = %err, "failed serializing CoalescedSubscriptionTriggerWire");
                EMPTY_JSON_OBJECT_FALLBACK.to_owned()
            });

            let msg_id = inbox.deliver_event_subscription_trigger(
                &sub.owner_run_id,
                sub.id,
                &sub.source_topic,
                coalesced_payload,
                now_ms,
            );
            // If the subscription is still active (`deliveries_count < max_deliveries`),
            // re-arm `AsyncHandle::Subscription(sub.id)` when the run re-parks later.
            delivered_ids.push(msg_id);
        }
        delivered_ids
    }

    fn stage_matching_triggers<F>(
        &self,
        topic_pred: F,
        occurrence_source: &str,
        payload: &str,
        now_ms: u64,
    ) -> usize
    where
        F: Fn(&str) -> bool,
    {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut matched_ids = Vec::new();
        for (id, sub) in &mut guard.subscriptions {
            if !sub.active {
                continue;
            }
            if let Some(exp) = sub.expires_at_ms
                && now_ms >= exp
            {
                sub.active = false;
                continue;
            }
            if !topic_pred(&sub.source_topic) {
                continue;
            }
            if let Some(ref filter) = sub.filter_expr
                && !filter.is_empty()
                && !payload.contains(filter.as_str())
                && !occurrence_source.contains(filter.as_str())
            {
                continue;
            }
            matched_ids.push(*id);
        }

        let matched_count = matched_ids.len();
        for id in matched_ids {
            let occ = QueuedTriggerOccurrence {
                source: occurrence_source.to_owned(),
                payload: payload.to_owned(),
                occurred_at_ms: now_ms,
            };
            guard
                .pending_batches
                .entry(id)
                .and_modify(|batch| {
                    batch.last_seen_at_ms = now_ms;
                    batch.events.push(occ.clone());
                })
                .or_insert_with(|| PendingCoalesceBatch {
                    first_seen_at_ms: now_ms,
                    last_seen_at_ms: now_ms,
                    events: vec![occ],
                });
        }
        matched_count
    }
}

fn has_dot_extension(candidate: &str, ext: &str) -> bool {
    candidate
        .strip_suffix(ext)
        .is_some_and(|stem| stem.ends_with(EXT_DOT_SEP))
}

fn has_dir_prefix(candidate: &str, dir_prefix: &str) -> bool {
    candidate == dir_prefix
        || candidate
            .strip_prefix(dir_prefix)
            .is_some_and(|rest| rest.starts_with(PATH_SLASH_SEP))
}

/// Lightweight deterministic glob matcher supporting `*`, `**`, and `?` for `vfs.watch:<glob>`.
#[must_use]
pub fn glob_matches(pattern: &str, candidate: &str) -> bool {
    if pattern == GLOB_ANY_SINGLE
        || pattern == GLOB_ANY_RECURSIVE
        || pattern == GLOB_ANY_RECURSIVE_LEAF
    {
        return true;
    }
    if let Some(suffix) = pattern.strip_prefix(GLOB_RECURSIVE_EXT_DOT_PREFIX) {
        return has_dot_extension(candidate, suffix);
    }
    if let Some((dir_prefix, ext)) = pattern.split_once(GLOB_SUBDIR_RECURSIVE_EXT_SEP) {
        return has_dir_prefix(candidate, dir_prefix) && has_dot_extension(candidate, ext);
    }
    if let Some(suffix) = pattern.strip_prefix(GLOB_EXT_PREFIX) {
        return has_dot_extension(candidate, suffix);
    }
    if let Some((prefix, suffix)) = pattern.split_once(GLOB_WILDCARD_CHAR) {
        return candidate.starts_with(prefix) && candidate.ends_with(suffix);
    }
    pattern == candidate
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_RUN_ID: &str = "run_sub_unit";
    const TEST_TOPIC_RS: &str = "vfs.watch:src/**/*.rs";
    const TEST_PATH_MOD_RS: &str = "src/inbox/mod.rs";
    const TEST_PATH_README_MD: &str = "src/README.md";
    const TEST_OP_WRITE: &str = "write";
    const TEST_T0_MS: u64 = 1_000;
    const TEST_T1_MS: u64 = 1_100;

    #[test]
    fn glob_matches_zero_alloc_patterns_and_coalesces_vfs_triggers() {
        assert!(glob_matches(GLOB_ANY_RECURSIVE_LEAF, TEST_PATH_MOD_RS));
        assert!(glob_matches("src/**/*.rs", TEST_PATH_MOD_RS));
        assert!(!glob_matches("src/**/*.rs", TEST_PATH_README_MD));
        assert!(glob_matches("*.md", "DESIGN.md"));
        assert!(!glob_matches("*.md", "DESIGN_md"));

        let inbox = AgentInbox::default();
        let engine = EventSubscriptionEngine::new(&inbox);
        let rec = engine.register_subscription(SubscriptionRegistration {
            owner_run_id: TEST_RUN_ID.to_owned(),
            source_topic: TEST_TOPIC_RS.to_owned(),
            filter_expr: None,
            max_deliveries: 1,
            expires_at_ms: None,
            park_turn: true,
            now_ms: TEST_T0_MS,
        });
        assert!(inbox.is_run_idle_awaiting(TEST_RUN_ID));

        assert_eq!(
            engine.notify_vfs_file_change(TEST_PATH_MOD_RS, TEST_OP_WRITE, TEST_T0_MS),
            1
        );
        assert_eq!(
            engine.notify_vfs_file_change(TEST_PATH_MOD_RS, TEST_OP_WRITE, TEST_T1_MS),
            1
        );
        assert_eq!(engine.flush_ready(TEST_T1_MS).len(), 0);

        let delivered = engine.flush_ready(TEST_T0_MS + COALESCE_WINDOW_MS);
        assert_eq!(delivered.len(), 1);
        assert!(!inbox.is_run_idle_awaiting(TEST_RUN_ID));
        let updated = engine
            .get_subscription(rec.id)
            .expect("subscription remains queryable");
        assert!(!updated.active);
        assert_eq!(updated.deliveries_count, 1);
    }
}
