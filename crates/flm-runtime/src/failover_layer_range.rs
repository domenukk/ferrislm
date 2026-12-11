//! Hot-standby replica failover wrapper for remote layer-range pipeline shards.
//!
//! [`FailoverLayerRangeDevice`] owns a primary [`RemoteLayerRangeDevice`] and one or more
//! hot-standby replicas serving the exact same contiguous [`LayerRange`]. When the active phone
//! drops off Wi-Fi or crashes mid-generation:
//!
//! 1. If `req.seq_pos == 0`, the request executes directly on the newly promoted standby with
//!    zero interruption.
//! 2. If `req.seq_pos > 0` and the newly promoted standby's session KV/recurrent state is still
//!    cold (`0 < req.seq_pos`), [`FailoverLayerRangeDevice`] atomically promotes that standby and
//!    returns [`standby_replay_required_error`], prompting [`flm_engine::device::LayerRangePipeline`]
//!    to replay its recorded prefix from `seq_pos = 0` and resume generation without dropping a
//!    single token.

use std::{
    sync::{
        Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_engine::device::{
    LayerRange, LayerRangeExecutor, RemoteLayerRangeRequest, RemoteLayerRangeResponse, RingHopSpec,
    layer_range::LayerRangeAuxiliaryState, standby_replay_required_error,
};

use crate::remote_layer_range::{RemoteLayerRangeDevice, RemoteLayerRangeError};

/// Default cooldown window applied to a failed replica before re-probing it as a fallback.
pub const DEFAULT_REPLICA_COOLDOWN: Duration = Duration::from_secs(15);

/// Diagnostic substring returned by [`flm_engine::device::LocalLayerRangeExecutor`] when a cold
/// standby shard receives a mid-sequence `seq_pos` ahead of its cached length.
const COLD_STANDBY_SEQ_POS_DIAGNOSTIC: &str = "exceeds the worker sequence position";

/// [`LayerRangeExecutor`] with automatic hot-standby failover across replicated worker phones.
#[derive(Debug)]
pub struct FailoverLayerRangeDevice {
    range: LayerRange,
    replicas: Vec<RemoteLayerRangeDevice>,
    active_index: AtomicUsize,
    failover_events: AtomicU64,
    cooldown: Duration,
    cooldown_since: Mutex<Vec<Option<Instant>>>,
}

impl FailoverLayerRangeDevice {
    /// Creates a failover executor over `replicas` (`replicas[0]` = primary, `replicas[1..]` =
    /// ordered hot-standby phones serving the identical [`LayerRange`]).
    ///
    /// # Errors
    /// Returns [`RemoteLayerRangeError::Engine`] if `replicas` is empty or any replica serves a
    /// different layer range than `replicas[0]`.
    pub fn new(replicas: Vec<RemoteLayerRangeDevice>) -> Result<Self, RemoteLayerRangeError> {
        let Some(first) = replicas.first() else {
            return Err(RemoteLayerRangeError::Engine(flm_common::Error::Config(
                "FailoverLayerRangeDevice requires at least one replica".to_owned(),
            )));
        };
        let range = first.served_range();
        for replica in replicas.iter().skip(1) {
            let other = replica.served_range();
            if other.start != range.start || other.end != range.end {
                return Err(RemoteLayerRangeError::Engine(flm_common::Error::Config(
                    format!(
                        "standby replica {} serves [{}, {}) which mismatches primary [{}, {})",
                        replica.endpoint(),
                        other.start,
                        other.end,
                        range.start,
                        range.end
                    ),
                )));
            }
        }
        let count = replicas.len();
        Ok(Self {
            range,
            replicas,
            active_index: AtomicUsize::new(0),
            failover_events: AtomicU64::new(0),
            cooldown: DEFAULT_REPLICA_COOLDOWN,
            cooldown_since: Mutex::new(vec![None; count]),
        })
    }

    /// Overrides the cooldown window applied to failed replicas before re-probing.
    #[must_use]
    pub const fn with_cooldown(mut self, cooldown: Duration) -> Self {
        self.cooldown = cooldown;
        self
    }

    /// Returns the index (`0..replica_count()`) of the currently promoted active replica.
    #[must_use]
    pub fn active_index(&self) -> usize {
        self.active_index.load(Ordering::Acquire)
    }

    /// Returns the endpoint URL of the currently active replica.
    #[must_use]
    pub fn active_endpoint(&self) -> &str {
        let idx = self.active_index();
        self.replicas
            .get(idx)
            .map_or("", RemoteLayerRangeDevice::endpoint)
    }

    /// Returns the total number of configured replicas (primary + standbys).
    #[must_use]
    pub const fn replica_count(&self) -> usize {
        self.replicas.len()
    }

    /// Returns the cumulative number of standby promotions performed by this executor.
    #[must_use]
    pub fn failover_count(&self) -> u64 {
        self.failover_events.load(Ordering::Relaxed)
    }

    fn candidate_order(&self, start_idx: usize) -> Vec<usize> {
        let n = self.replicas.len();
        let mut ready = Vec::with_capacity(n);
        let mut cooling = Vec::new();
        ready.push(start_idx);
        let now = Instant::now();
        match self.cooldown_since.lock() {
            Ok(guard) => {
                for offset in 1..n {
                    let idx = start_idx.saturating_add(offset).rem_euclid(n);
                    let in_cooldown = guard.get(idx).copied().flatten().is_some_and(|failed_at| {
                        now.saturating_duration_since(failed_at) < self.cooldown
                    });
                    if in_cooldown {
                        cooling.push(idx);
                    } else {
                        ready.push(idx);
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failover cooldown table lock poisoned; probing all replicas");
                for offset in 1..n {
                    ready.push(start_idx.saturating_add(offset).rem_euclid(n));
                }
            }
        }
        ready.extend(cooling);
        ready
    }

    fn record_failure_cooldown(&self, idx: usize) {
        match self.cooldown_since.lock() {
            Ok(mut guard) => {
                if let Some(slot) = guard.get_mut(idx) {
                    *slot = Some(Instant::now());
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failover cooldown table lock poisoned on failure update");
            }
        }
    }

    fn clear_failure_cooldown(&self, idx: usize) {
        match self.cooldown_since.lock() {
            Ok(mut guard) => {
                if let Some(slot) = guard.get_mut(idx) {
                    *slot = None;
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Failover cooldown table lock poisoned on recovery");
            }
        }
    }

    fn promote_replica(&self, previous_idx: usize, new_idx: usize, seq_pos: usize, cold: bool) {
        self.clear_failure_cooldown(new_idx);
        self.active_index.store(new_idx, Ordering::Release);
        self.failover_events.fetch_add(1, Ordering::Relaxed);
        let prev_url = self
            .replicas
            .get(previous_idx)
            .map_or("unknown", RemoteLayerRangeDevice::endpoint);
        let next_url = self
            .replicas
            .get(new_idx)
            .map_or("unknown", RemoteLayerRangeDevice::endpoint);
        tracing::warn!(
            start_layer = self.range.start,
            end_layer = self.range.end,
            from_replica = previous_idx,
            from_endpoint = %prev_url,
            to_replica = new_idx,
            to_endpoint = %next_url,
            seq_pos,
            requires_prefix_replay = cold,
            "Promoted hot-standby worker replica for layer-range shard"
        );
    }
}

const fn is_failover_eligible_error(err: &RemoteLayerRangeError) -> bool {
    match err {
        RemoteLayerRangeError::Transport { .. }
        | RemoteLayerRangeError::MissingHeader { .. }
        | RemoteLayerRangeError::InvalidHeader { .. } => true,
        RemoteLayerRangeError::PeerStatus { status, .. } => {
            *status >= 500 || *status == 408 || *status == 429
        }
        RemoteLayerRangeError::InvalidUrl { .. }
        | RemoteLayerRangeError::InvalidBearerToken { .. }
        | RemoteLayerRangeError::ClientBuild { .. }
        | RemoteLayerRangeError::ShapeMismatch { .. }
        | RemoteLayerRangeError::RangeMismatch { .. }
        | RemoteLayerRangeError::Engine(_) => false,
    }
}

fn is_cold_standby_rejection(err: &RemoteLayerRangeError, req_seq_pos: usize) -> bool {
    req_seq_pos > 0
        && matches!(
            err,
            RemoteLayerRangeError::PeerStatus { status: 400, body, .. }
                if body.contains(COLD_STANDBY_SEQ_POS_DIAGNOSTIC)
        )
}

impl LayerRangeExecutor for FailoverLayerRangeDevice {
    fn served_range(&self) -> LayerRange {
        self.range
    }

    fn has_standby_replicas(&self) -> bool {
        self.replicas.len() > 1
    }

    fn ring_hop_spec(&self, start_layer: usize, end_layer: usize) -> Option<RingHopSpec> {
        let idx = self.active_index();
        self.replicas
            .get(idx)
            .and_then(|replica| replica.ring_hop_spec(start_layer, end_layer))
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        self.forward_layer_range_with_aux(req, &LayerRangeAuxiliaryState::default())
            .map(|(resp, _)| resp)
    }

    fn forward_layer_range_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
    ) -> flm_common::Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        let initial_idx = self.active_index();
        let order = self.candidate_order(initial_idx);
        let mut last_error: Option<RemoteLayerRangeError> = None;

        for (attempt_pos, replica_idx) in order.into_iter().enumerate() {
            let Some(replica) = self.replicas.get(replica_idx) else {
                continue;
            };
            match replica.post_chain_with_aux(req, aux, &[]) {
                Ok(resp) => {
                    if attempt_pos > 0 && replica_idx != initial_idx {
                        self.promote_replica(initial_idx, replica_idx, req.seq_pos, false);
                    } else {
                        self.clear_failure_cooldown(replica_idx);
                    }
                    return Ok(resp);
                }
                Err(err) => {
                    if attempt_pos > 0 && is_cold_standby_rejection(&err, req.seq_pos) {
                        self.promote_replica(initial_idx, replica_idx, req.seq_pos, true);
                        return Err(standby_replay_required_error(format!(
                            "standby replica '{}' activated for layers [{}..{}) at seq_pos={}",
                            replica.endpoint(),
                            self.range.start,
                            self.range.end,
                            req.seq_pos
                        )));
                    }
                    if !is_failover_eligible_error(&err) || self.replicas.len() <= 1 {
                        return Err(flm_common::Error::from(err));
                    }
                    self.record_failure_cooldown(replica_idx);
                    tracing::warn!(
                        start_layer = self.range.start,
                        end_layer = self.range.end,
                        replica_idx,
                        endpoint = %replica.endpoint(),
                        seq_pos = req.seq_pos,
                        error = %err,
                        "Layer-range worker replica failed; advancing to hot-standby candidate"
                    );
                    last_error = Some(err);
                }
            }
        }

        Err(match last_error {
            Some(err) => flm_common::Error::from(err),
            None => flm_common::Error::Compute(format!(
                "all {} replicas unavailable for layer range [{}..{})",
                self.replicas.len(),
                self.range.start,
                self.range.end
            )),
        })
    }

    fn forward_layer_range_chain(
        &self,
        req: &RemoteLayerRangeRequest,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        self.forward_layer_range_chain_with_aux(
            req,
            &LayerRangeAuxiliaryState::default(),
            downstream_hops,
        )
        .map(|(resp, _)| resp)
    }

    fn forward_layer_range_chain_with_aux(
        &self,
        req: &RemoteLayerRangeRequest,
        aux: &LayerRangeAuxiliaryState,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)> {
        if downstream_hops.is_empty() {
            return self.forward_layer_range_with_aux(req, aux);
        }
        let idx = self.active_index();
        let replica = self.replicas.get(idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "active replica index {idx} out of bounds for {} replicas",
                self.replicas.len()
            ))
        })?;
        replica.forward_layer_range_chain_with_aux(req, aux, downstream_hops)
    }

    fn forward_layer_range_chain_wavefront(
        &self,
        requests: &[RemoteLayerRangeRequest],
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<RemoteLayerRangeResponse>> {
        if downstream_hops.is_empty() {
            let mut out = Vec::with_capacity(requests.len());
            for req in requests {
                out.push(self.forward_layer_range(req)?);
            }
            return Ok(out);
        }
        let idx = self.active_index();
        let replica = self.replicas.get(idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "active replica index {idx} out of bounds for {} replicas",
                self.replicas.len()
            ))
        })?;
        replica.forward_layer_range_chain_wavefront(requests, downstream_hops)
    }

    fn forward_layer_range_chain_wavefront_with_aux(
        &self,
        requests: &[(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)],
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>> {
        if downstream_hops.is_empty() {
            let mut out = Vec::with_capacity(requests.len());
            for (req, aux) in requests {
                out.push(self.forward_layer_range_with_aux(req, aux)?);
            }
            return Ok(out);
        }
        let idx = self.active_index();
        let replica = self.replicas.get(idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "active replica index {idx} out of bounds for {} replicas",
                self.replicas.len()
            ))
        })?;
        replica.forward_layer_range_chain_wavefront_with_aux(requests, downstream_hops)
    }

    fn forward_layer_range_chain_wavefront_stream(
        &self,
        rx: std::sync::mpsc::Receiver<RemoteLayerRangeRequest>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<RemoteLayerRangeResponse>> {
        if downstream_hops.is_empty() {
            let mut out = Vec::with_capacity(expected_count);
            for req in rx {
                out.push(self.forward_layer_range(&req)?);
            }
            return Ok(out);
        }
        let idx = self.active_index();
        let replica = self.replicas.get(idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "active replica index {idx} out of bounds for {} replicas",
                self.replicas.len()
            ))
        })?;
        replica.forward_layer_range_chain_wavefront_stream(rx, expected_count, downstream_hops)
    }

    fn forward_layer_range_chain_wavefront_stream_with_aux(
        &self,
        rx: std::sync::mpsc::Receiver<(RemoteLayerRangeRequest, LayerRangeAuxiliaryState)>,
        expected_count: usize,
        downstream_hops: &[RingHopSpec],
    ) -> flm_common::Result<Vec<(RemoteLayerRangeResponse, LayerRangeAuxiliaryState)>> {
        if downstream_hops.is_empty() {
            let mut out = Vec::with_capacity(expected_count);
            for (req, aux) in rx {
                out.push(self.forward_layer_range_with_aux(&req, &aux)?);
            }
            return Ok(out);
        }
        let idx = self.active_index();
        let replica = self.replicas.get(idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "active replica index {idx} out of bounds for {} replicas",
                self.replicas.len()
            ))
        })?;
        replica.forward_layer_range_chain_wavefront_stream_with_aux(
            rx,
            expected_count,
            downstream_hops,
        )
    }

    fn save_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> flm_common::Result<()> {
        let idx = self.active_index();
        match self.replicas.get(idx) {
            Some(replica) => replica.save_checkpoint_slot(session_id, slot),
            None => Ok(()),
        }
    }

    fn load_checkpoint_slot(
        &self,
        session_id: Option<&str>,
        slot: u16,
    ) -> flm_common::Result<bool> {
        let idx = self.active_index();
        match self.replicas.get(idx) {
            Some(replica) => replica.load_checkpoint_slot(session_id, slot),
            None => Ok(false),
        }
    }

    fn drop_checkpoint_slot(&self, session_id: Option<&str>, slot: u16) -> flm_common::Result<()> {
        let idx = self.active_index();
        match self.replicas.get(idx) {
            Some(replica) => replica.drop_checkpoint_slot(session_id, slot),
            None => Ok(()),
        }
    }

    fn rollback_session(&self, session_id: Option<&str>, seq_pos: usize) -> flm_common::Result<()> {
        let idx = self.active_index();
        match self.replicas.get(idx) {
            Some(replica) => replica.rollback_session(session_id, seq_pos),
            None => Ok(()),
        }
    }

    fn reset_session(&self, session_id: Option<&str>) -> flm_common::Result<()> {
        let idx = self.active_index();
        match self.replicas.get(idx) {
            Some(replica) => replica.reset_session(session_id),
            None => Ok(()),
        }
    }

    fn clear_pending_control(&self, session_id: Option<&str>) {
        for replica in &self.replicas {
            replica.clear_pending_control(session_id);
        }
    }

    fn queue_spec_verify(&self, session_id: Option<&str>) {
        let idx = self.active_index();
        if let Some(replica) = self.replicas.get(idx) {
            replica.queue_spec_verify(session_id);
        }
    }

    fn prewake_gpu(&self, budget_ms: u16) -> bool {
        let idx = self.active_index();
        self.replicas
            .get(idx)
            .is_some_and(|replica| replica.prewake_gpu(budget_ms))
    }

    fn latest_network_share(&self) -> Option<(f32, f32)> {
        let idx = self.active_index();
        self.replicas
            .get(idx)
            .and_then(LayerRangeExecutor::latest_network_share)
    }
}
