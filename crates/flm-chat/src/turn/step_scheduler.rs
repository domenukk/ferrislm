#![forbid(unsafe_code)]
//! Step-boundary Deficit Round-Robin (`DRR`) scheduler for local inference turns (`L178.C.2`).

use std::{
    cmp::Ordering,
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
};

use flm_agent::{CancellationToken, ExecutionPath};
use flm_config::{RunPriority, SchedulingConfig};
use tokio::sync::{Notify, mpsc, oneshot};

use crate::{
    app::ChatAppInner,
    turn_control::TurnControl,
    turn_exec::{
        TurnContext, TurnRuntimeState, emit_queue_position_status,
        handle_in_flight_control_message, poll_turn_control_rx,
    },
    types::TurnId,
};

/// Fixed-point virtual-work quantum added per scheduled step (`VIRTUAL_WORK_SCALE / weight`).
pub const VIRTUAL_WORK_SCALE: u64 = 1_000_000;
const MIN_PRIORITY_WEIGHT: u32 = 1;

/// Live [`SchedulingConfig`] from [`crate::app::ChatAppInner::config_service`] with `app.config` fallback.
#[must_use]
pub fn resolve_live_scheduling_config(app: &ChatAppInner) -> SchedulingConfig {
    let def = SchedulingConfig::default();
    let caller = &app.config.agent_config.scheduling;
    match app.config_service.snapshot() {
        Ok(snap) if snap.config.scheduling == def && *caller != def => caller.clone(),
        Ok(snap) => snap.config.scheduling,
        Err(err) => {
            tracing::debug!(error = %err, "config_service.snapshot failed for SchedulingConfig");
            caller.clone()
        }
    }
}

/// Maximum concurrently executing generation steps for `path`.
#[must_use]
pub fn resolve_step_concurrency_limit(path: ExecutionPath, max_runs: Option<usize>) -> usize {
    match path {
        ExecutionPath::GpuVulkan | ExecutionPath::WebGpu | ExecutionPath::CpuReference => {
            max_runs.map_or(1, |n| n.max(1))
        }
        ExecutionPath::Remote | ExecutionPath::Mock => max_runs.map_or(usize::MAX, |n| n.max(1)),
    }
}

/// Maps `priority` to its non-zero DRR weight in `scheduling`.
#[must_use]
pub const fn priority_weight_for(priority: RunPriority, scheduling: &SchedulingConfig) -> u32 {
    let raw = match priority {
        RunPriority::Interactive => scheduling.interactive_weight,
        RunPriority::Background => scheduling.background_weight,
        RunPriority::Bulk => scheduling.bulk_weight,
    };
    if raw == 0 { MIN_PRIORITY_WEIGHT } else { raw }
}

/// Effective step priority from `(step_index, base, has_tools)`.
#[must_use]
pub const fn effective_step_priority(
    step_index: usize,
    base: RunPriority,
    has_tools: bool,
    other_interactive: bool,
) -> RunPriority {
    if step_index == 0 && !has_tools {
        RunPriority::Interactive
    } else if step_index >= 1 && matches!(base, RunPriority::Interactive) && other_interactive {
        RunPriority::Background
    } else {
        base
    }
}

/// Step attributes evaluated by [`LocalStepScheduler`] when acquiring a step execution permit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepScheduleRequest {
    /// Zero-based generation step index within the turn.
    pub step_index: usize,
    /// Base priority assigned to the turn's run.
    pub base_priority: RunPriority,
    /// Whether the step request exposes callable tools (`!req.tools.is_empty()`).
    pub has_callable_tools: bool,
    /// Backend execution path serving this step.
    pub execution_path: ExecutionPath,
}

impl StepScheduleRequest {
    const fn is_interactive_candidate(self) -> bool {
        matches!(self.base_priority, RunPriority::Interactive)
            || (self.step_index == 0 && !self.has_callable_tools)
    }

    /// A direct, tool-free reply (a quick question routed straight to the mounted model) may use
    /// the single fast-lane slot next to a running step, so the local runtime can interleave it
    /// into the running generation instead of serving it after the whole step.
    const fn is_fast_lane_candidate(self) -> bool {
        self.step_index == 0 && !self.has_callable_tools
    }
}

/// Whether a regular local slot is occupied by a tool-bearing agent step or a direct reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegularSlotKind {
    ToolStep,
    DirectReply,
}

impl RegularSlotKind {
    const fn from_has_tools(has_callable_tools: bool) -> Self {
        if has_callable_tools {
            Self::ToolStep
        } else {
            Self::DirectReply
        }
    }
}

/// Grant delivered to a queued step: its effective priority and which slot it occupies.
#[derive(Debug, Clone, Copy)]
struct StepGrant {
    priority: RunPriority,
    slot: PermitSlot,
}

/// Cancellation and control handles polled while waiting in [`LocalStepScheduler`].
pub(crate) struct StepCancelHandles<'a> {
    pub(crate) cancel_token: &'a CancellationToken,
    pub(crate) control_rx: Option<&'a mut mpsc::Receiver<TurnControl>>,
}

#[derive(Debug)]
struct WaiterEntry {
    seq: u64,
    turn_id: TurnId,
    req: StepScheduleRequest,
    eff_prio: RunPriority,
    weight: u32,
    work: u64,
    tx: oneshot::Sender<StepGrant>,
}

fn compare_waiters(a: &WaiterEntry, b: &WaiterEntry) -> Ordering {
    a.work
        .cmp(&b.work)
        .then_with(|| b.weight.cmp(&a.weight))
        .then_with(|| (!b.req.has_callable_tools).cmp(&(!a.req.has_callable_tools)))
        .then_with(|| a.seq.cmp(&b.seq))
}

fn lookup_turn_work(turn_work: &HashMap<TurnId, u64>, id: &TurnId) -> u64 {
    turn_work.get(id).copied().into_iter().fold(0, u64::max)
}

#[derive(Debug, Default)]
struct SchedulerInner {
    active_count: usize,
    active_tool_steps: usize,
    last_limit: usize,
    last_scheduling: SchedulingConfig,
    next_seq: u64,
    turn_work: HashMap<TurnId, u64>,
    waiters: Vec<WaiterEntry>,
    /// Whether the one fast-lane slot (tool-free reply next to a running step) is occupied.
    fast_lane_busy: bool,
    /// Sequence number of the waiter granted the fast lane, until it claims or aborts the grant.
    fast_lane_waiter_seq: Option<u64>,
}

impl SchedulerInner {
    fn refresh_waiters(&mut self) {
        let interactive_ids: Vec<TurnId> = self
            .waiters
            .iter()
            .filter(|w| w.req.is_interactive_candidate())
            .map(|w| w.turn_id.clone())
            .collect();
        for w in &mut self.waiters {
            let other = interactive_ids.iter().any(|tid| *tid != w.turn_id);
            let r = w.req;
            w.eff_prio =
                effective_step_priority(r.step_index, r.base_priority, r.has_callable_tools, other);
            w.weight = priority_weight_for(w.eff_prio, &self.last_scheduling);
            w.work = lookup_turn_work(&self.turn_work, &w.turn_id);
        }
        self.waiters.sort_by(compare_waiters);
    }

    fn grant_next_waiters(&mut self) {
        let limit = self.last_limit.max(1);
        while self.active_count < limit && !self.waiters.is_empty() {
            self.refresh_waiters();
            let w = self.waiters.remove(0);
            let delta = VIRTUAL_WORK_SCALE.div_euclid(u64::from(w.weight.max(1)));
            let prev = lookup_turn_work(&self.turn_work, &w.turn_id);
            let kind = RegularSlotKind::from_has_tools(w.req.has_callable_tools);
            self.turn_work
                .insert(w.turn_id.clone(), prev.saturating_add(delta));
            self.active_count = self.active_count.saturating_add(1);
            if kind == RegularSlotKind::ToolStep {
                self.active_tool_steps = self.active_tool_steps.saturating_add(1);
            }
            let grant = StepGrant {
                priority: w.eff_prio,
                slot: PermitSlot::Local(kind),
            };
            if let Err(dropped) = w.tx.send(grant) {
                tracing::trace!(?dropped, "waiter dropped before step grant");
                self.active_count = self.active_count.saturating_sub(1);
                if kind == RegularSlotKind::ToolStep {
                    self.active_tool_steps = self.active_tool_steps.saturating_sub(1);
                }
                self.turn_work.insert(w.turn_id, prev);
            }
        }
        self.grant_fast_lane_waiter();
    }

    /// Whether a step for `req` may take the fast lane right now: a tool-bearing agent step is
    /// occupying a regular slot and the fast lane is free.
    const fn fast_lane_open(&self, req: StepScheduleRequest, limit: usize) -> bool {
        req.is_fast_lane_candidate()
            && !self.fast_lane_busy
            && self.active_count >= limit
            && self.active_tool_steps > 0
    }

    fn grant_fast_lane_waiter(&mut self) {
        let limit = self.last_limit.max(1);
        if self.fast_lane_busy || self.active_count < limit || self.active_tool_steps == 0 {
            return;
        }
        self.refresh_waiters();
        let Some(idx) = self
            .waiters
            .iter()
            .position(|w| w.req.is_fast_lane_candidate())
        else {
            return;
        };
        let w = self.waiters.remove(idx);
        let delta = VIRTUAL_WORK_SCALE.div_euclid(u64::from(w.weight.max(1)));
        let prev = lookup_turn_work(&self.turn_work, &w.turn_id);
        self.turn_work
            .insert(w.turn_id.clone(), prev.saturating_add(delta));
        self.fast_lane_busy = true;
        self.fast_lane_waiter_seq = Some(w.seq);
        let grant = StepGrant {
            priority: w.eff_prio,
            slot: PermitSlot::FastLane,
        };
        if let Err(dropped) = w.tx.send(grant) {
            tracing::trace!(?dropped, "waiter dropped before fast-lane grant");
            self.fast_lane_busy = false;
            self.fast_lane_waiter_seq = None;
            self.turn_work.insert(w.turn_id, prev);
        }
    }
}

/// Which scheduler slot a [`StepExecutionPermit`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermitSlot {
    /// Unlimited (remote) path: nothing to release.
    Unmetered,
    /// One of the `limit` regular local slots.
    Local(RegularSlotKind),
    /// The single fast-lane slot next to a running step.
    FastLane,
}

/// Step-boundary Deficit Round-Robin (`DRR`) scheduler shared across all turns of a `ChatApp`.
#[derive(Debug, Default)]
pub struct LocalStepScheduler {
    inner: Mutex<SchedulerInner>,
    waiter_registered: Notify,
}

impl LocalStepScheduler {
    /// Creates an idle [`LocalStepScheduler`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `turn_id` with initial `virtual_work` anchored to the active scheduler floor,
    /// removing it on guard drop.
    #[must_use]
    pub fn begin_turn(self: &Arc<Self>, turn_id: TurnId) -> TurnScheduleScope {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let floor = match g
            .waiters
            .iter()
            .map(|w| w.work)
            .chain(g.turn_work.values().copied())
            .min()
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        g.turn_work.entry(turn_id.clone()).or_insert(floor);
        drop(g);
        TurnScheduleScope {
            scheduler: Arc::clone(self),
            turn_id,
        }
    }

    /// Snapshot of a turn's accumulated virtual work (`None` if the turn is not active).
    #[must_use]
    pub fn virtual_work_for_turn(&self, turn_id: &TurnId) -> Option<u64> {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .turn_work
            .get(turn_id)
            .copied()
    }

    /// Number of generation steps currently queued waiting for an execution permit.
    #[must_use]
    pub fn waiting_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .waiters
            .len()
    }

    /// Updates `base_priority` for any queued waiter matching `turn_ids` and re-sorts the queue.
    pub fn reprioritize_turns(&self, turn_ids: &[TurnId], priority: RunPriority) {
        if turn_ids.is_empty() {
            return;
        }
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let mut changed = false;
        for w in &mut g.waiters {
            if turn_ids.contains(&w.turn_id) && w.req.base_priority != priority {
                w.req.base_priority = priority;
                changed = true;
            }
        }
        if changed {
            g.refresh_waiters();
        }
    }

    /// Suspends until [`Self::waiting_count`] reaches at least `min_waiters`.
    pub async fn wait_for_waiting_count(&self, min_waiters: usize) {
        loop {
            let notified = self.waiter_registered.notified();
            if self.waiting_count() >= min_waiters {
                return;
            }
            notified.await;
        }
    }

    /// Acquires an immediate local step execution permit when concurrency capacity allows,
    /// advancing `turn_id`'s accumulated virtual work by `VIRTUAL_WORK_SCALE / weight`.
    #[must_use]
    pub fn try_acquire_local_step(
        self: &Arc<Self>,
        turn_id: &TurnId,
        req: StepScheduleRequest,
        scheduling: SchedulingConfig,
        concurrency_limit: usize,
    ) -> Option<StepExecutionPermit> {
        match self.try_grant_or_enqueue(turn_id, req, scheduling, concurrency_limit.max(1)) {
            Ok(permit) => Some(permit),
            Err((seq, _pos, _rx, delta)) => {
                self.abort_waiting_step(
                    turn_id,
                    seq,
                    RegularSlotKind::from_has_tools(req.has_callable_tools),
                    delta,
                );
                None
            }
        }
    }

    fn try_grant_or_enqueue(
        self: &Arc<Self>,
        id: &TurnId,
        req: StepScheduleRequest,
        cfg: SchedulingConfig,
        limit: usize,
    ) -> Result<StepExecutionPermit, (u64, u32, oneshot::Receiver<StepGrant>, u64)> {
        if matches!(req.execution_path, ExecutionPath::Remote) && limit == usize::MAX {
            let eff_prio = effective_step_priority(
                req.step_index,
                req.base_priority,
                req.has_callable_tools,
                false,
            );
            return Ok(StepExecutionPermit {
                scheduler: Arc::clone(self),
                effective_priority: eff_prio,
                slot: PermitSlot::Unmetered,
            });
        }
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if limit < usize::MAX {
            g.last_limit = limit;
        } else if g.last_limit == 0 {
            g.last_limit = 1;
        }
        let effective_limit = if limit == usize::MAX {
            usize::MAX
        } else {
            limit.max(1)
        };
        let other = g
            .waiters
            .iter()
            .any(|w| w.turn_id != *id && w.req.is_interactive_candidate());
        let eff_prio = effective_step_priority(
            req.step_index,
            req.base_priority,
            req.has_callable_tools,
            other,
        );
        let weight = priority_weight_for(eff_prio, &cfg);
        g.last_scheduling = cfg;
        let delta = VIRTUAL_WORK_SCALE.div_euclid(u64::from(weight.max(1)));
        let work = lookup_turn_work(&g.turn_work, id);
        if limit == usize::MAX {
            return Ok(StepExecutionPermit {
                scheduler: Arc::clone(self),
                effective_priority: eff_prio,
                slot: PermitSlot::Unmetered,
            });
        }
        if g.active_count < effective_limit && g.waiters.is_empty() {
            let kind = RegularSlotKind::from_has_tools(req.has_callable_tools);
            g.active_count = g.active_count.saturating_add(1);
            if kind == RegularSlotKind::ToolStep {
                g.active_tool_steps = g.active_tool_steps.saturating_add(1);
            }
            g.turn_work.insert(id.clone(), work.saturating_add(delta));
            return Ok(StepExecutionPermit {
                scheduler: Arc::clone(self),
                effective_priority: eff_prio,
                slot: PermitSlot::Local(kind),
            });
        }
        if g.fast_lane_open(req, effective_limit) {
            g.fast_lane_busy = true;
            g.turn_work.insert(id.clone(), work.saturating_add(delta));
            return Ok(StepExecutionPermit {
                scheduler: Arc::clone(self),
                effective_priority: eff_prio,
                slot: PermitSlot::FastLane,
            });
        }
        let seq = g.next_seq;
        g.next_seq = g.next_seq.saturating_add(1);
        let (tx, rx) = oneshot::channel();
        g.waiters.push(WaiterEntry {
            seq,
            turn_id: id.clone(),
            req,
            eff_prio,
            weight,
            work,
            tx,
        });
        g.refresh_waiters();
        let rank = g
            .waiters
            .iter()
            .position(|w| w.seq == seq)
            .map_or(1, |i| i.saturating_add(1));
        drop(g);
        self.waiter_registered.notify_waiters();
        let pos = match u32::try_from(rank) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, rank, "clamping step queue position to u32::MAX");
                u32::MAX
            }
        };
        Err((seq, pos, rx, delta))
    }

    /// Acquires a step execution permit, queueing fairly at step boundaries when busy.
    pub(crate) async fn acquire_step(
        self: &Arc<Self>,
        ctx: &TurnContext<'_>,
        state: &mut TurnRuntimeState,
        req: StepScheduleRequest,
        mut cancel: StepCancelHandles<'_>,
    ) -> Option<StepExecutionPermit> {
        if cancel.cancel_token.is_cancelled() {
            return None;
        }
        let cfg = resolve_live_scheduling_config(ctx.app);
        let limit = resolve_step_concurrency_limit(req.execution_path, cfg.max_concurrent_runs);
        let (seq, pos, mut rx, delta) =
            match self.try_grant_or_enqueue(ctx.turn_id, req, cfg, limit) {
                Ok(permit) => return Some(permit),
                Err(queued) => queued,
            };
        emit_queue_position_status(ctx, state, pos).await;
        let regular_kind = RegularSlotKind::from_has_tools(req.has_callable_tools);
        loop {
            tokio::select! {
                biased;
                () = cancel.cancel_token.cancelled() => {
                    self.abort_waiting_step(ctx.turn_id, seq, regular_kind, delta);
                    return None;
                }
                ctrl = poll_turn_control_rx(&mut cancel.control_rx) => {
                    if !handle_in_flight_control_message(ctx, cancel.cancel_token, ctrl).await {
                        self.abort_waiting_step(ctx.turn_id, seq, regular_kind, delta);
                        return None;
                    }
                }
                res = &mut rx => {
                    let Ok(grant) = res else { return None };
                    if grant.slot == PermitSlot::FastLane {
                        self.claim_fast_lane_grant(seq);
                    }
                    emit_queue_position_status(ctx, state, 0).await;
                    return Some(StepExecutionPermit {
                        scheduler: Arc::clone(self),
                        effective_priority: grant.priority,
                        slot: grant.slot,
                    });
                }
            }
        }
    }

    fn claim_fast_lane_grant(&self, seq: u64) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if g.fast_lane_waiter_seq == Some(seq) {
            g.fast_lane_waiter_seq = None;
        }
    }

    fn abort_waiting_step(
        &self,
        turn_id: &TurnId,
        seq: u64,
        regular_kind: RegularSlotKind,
        granted_delta: u64,
    ) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(idx) = g.waiters.iter().position(|w| w.seq == seq) {
            drop(g.waiters.remove(idx));
            return;
        }
        if g.fast_lane_waiter_seq == Some(seq) {
            g.fast_lane_waiter_seq = None;
            g.fast_lane_busy = false;
        } else {
            g.active_count = g.active_count.saturating_sub(1);
            if regular_kind == RegularSlotKind::ToolStep {
                g.active_tool_steps = g.active_tool_steps.saturating_sub(1);
            }
        }
        if let Some(vw) = g.turn_work.get_mut(turn_id) {
            *vw = vw.saturating_sub(granted_delta);
        }
        g.grant_next_waiters();
    }

    fn release_step_slot(&self, slot: PermitSlot) {
        let mut g = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        match slot {
            PermitSlot::Unmetered => return,
            PermitSlot::Local(kind) => {
                g.active_count = g.active_count.saturating_sub(1);
                if kind == RegularSlotKind::ToolStep {
                    g.active_tool_steps = g.active_tool_steps.saturating_sub(1);
                }
            }
            PermitSlot::FastLane => g.fast_lane_busy = false,
        }
        g.grant_next_waiters();
    }
}

/// RAII scope removing a turn's virtual-work entry from [`LocalStepScheduler`] on completion.
#[derive(Debug)]
pub struct TurnScheduleScope {
    scheduler: Arc<LocalStepScheduler>,
    turn_id: TurnId,
}

impl Drop for TurnScheduleScope {
    fn drop(&mut self) {
        let mut g = self
            .scheduler
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.turn_work.remove(&self.turn_id);
    }
}

/// RAII permit held only while a single generation step is actively executing on the backend.
#[derive(Debug)]
pub struct StepExecutionPermit {
    scheduler: Arc<LocalStepScheduler>,
    effective_priority: RunPriority,
    slot: PermitSlot,
}

impl StepExecutionPermit {
    /// Effective [`RunPriority`] assigned to this generation step.
    #[must_use]
    pub const fn effective_priority(&self) -> RunPriority {
        self.effective_priority
    }
}

impl Drop for StepExecutionPermit {
    fn drop(&mut self) {
        self.scheduler.release_step_slot(self.slot);
    }
}

#[cfg(test)]
mod fast_lane_tests {
    use super::*;

    fn step(step_index: usize, has_callable_tools: bool) -> StepScheduleRequest {
        StepScheduleRequest {
            step_index,
            base_priority: RunPriority::Background,
            has_callable_tools,
            execution_path: ExecutionPath::GpuVulkan,
        }
    }

    fn turn(name: &str) -> TurnId {
        TurnId(name.to_owned())
    }

    #[test]
    fn tool_free_reply_takes_fast_lane_next_to_running_step_and_others_wait() {
        let scheduler = Arc::new(LocalStepScheduler::new());
        let cfg = SchedulingConfig::default();
        let agent = scheduler
            .try_acquire_local_step(&turn("agent"), step(1, true), cfg.clone(), 1)
            .expect("idle scheduler grants the agent step");
        assert_eq!(agent.slot, PermitSlot::Local(RegularSlotKind::ToolStep));

        let other_agent =
            scheduler.try_acquire_local_step(&turn("agent-2"), step(1, true), cfg.clone(), 1);
        assert!(
            other_agent.is_none(),
            "tool steps wait for the regular slot"
        );

        let question = scheduler
            .try_acquire_local_step(&turn("question"), step(0, false), cfg.clone(), 1)
            .expect("tool-free reply joins the running step on the fast lane");
        assert_eq!(question.slot, PermitSlot::FastLane);
        assert_eq!(question.effective_priority(), RunPriority::Interactive);

        let second_question =
            scheduler.try_acquire_local_step(&turn("question-2"), step(0, false), cfg.clone(), 1);
        assert!(
            second_question.is_none(),
            "only one fast-lane step at a time"
        );

        drop(question);
        let reopened = scheduler
            .try_acquire_local_step(&turn("question-3"), step(0, false), cfg.clone(), 1)
            .expect("fast lane reopens once the reply finishes");
        assert_eq!(reopened.slot, PermitSlot::FastLane);

        drop(reopened);
        drop(agent);
        let next = scheduler
            .try_acquire_local_step(&turn("agent-3"), step(1, true), cfg, 1)
            .expect("regular slot frees when the agent step ends");
        assert_eq!(next.slot, PermitSlot::Local(RegularSlotKind::ToolStep));
    }

    #[test]
    fn idle_scheduler_serves_tool_free_reply_on_a_regular_slot() {
        let scheduler = Arc::new(LocalStepScheduler::new());
        let permit = scheduler
            .try_acquire_local_step(&turn("q"), step(0, false), SchedulingConfig::default(), 1)
            .expect("idle grant");
        assert_eq!(permit.slot, PermitSlot::Local(RegularSlotKind::DirectReply));
    }
}
