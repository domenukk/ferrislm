//! Hot-standby remote replica group tracking, cooldown ordering, and direct-hop failover for
//! [`super::StrataPipelineBackend`].

#![forbid(unsafe_code)]

use std::{
    ops::Range,
    sync::{
        Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_common::{Error, Result};
use flm_engine::device::{ActivationDType, standby_replay_required_error};
use flm_model::strata::forward::StrataShardBatchPacket;
use flm_runtime::failover_layer_range::DEFAULT_REPLICA_COOLDOWN;

use super::{
    stream_client::StrataRingClientState,
    transport::{StrataRemotePeer, StrataRemoteShardError, probe_strata_peer_health_blocking},
};

#[derive(Debug)]
pub(super) struct StrataRemoteReplicaGroup {
    range: Range<usize>,
    replicas: Vec<StrataRemotePeer>,
    active_index: AtomicUsize,
    failover_events: AtomicU64,
    cooldown: Duration,
    cooldown_since: Mutex<Vec<Option<Instant>>>,
}

impl StrataRemoteReplicaGroup {
    pub(super) fn new(replicas: Vec<StrataRemotePeer>) -> Result<Self> {
        let Some(first) = replicas.first() else {
            return Err(Error::Config(
                "StrataRemoteReplicaGroup requires at least one replica".to_owned(),
            ));
        };
        let range = first.range.clone();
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

    pub(super) const fn has_standbys(&self) -> bool {
        self.replicas.len() > 1
    }

    pub(super) fn failover_events(&self) -> u64 {
        self.failover_events.load(Ordering::Relaxed)
    }

    fn active_index(&self) -> usize {
        self.active_index.load(Ordering::Acquire)
    }

    pub(super) fn active_peer(&self) -> Result<&StrataRemotePeer> {
        let idx = self.active_index();
        self.replicas.get(idx).ok_or_else(|| {
            Error::Config(format!(
                "active Strata replica index {idx} out of bounds for {} replicas",
                self.replicas.len()
            ))
        })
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
                    let is_cooling = guard
                        .get(idx)
                        .copied()
                        .flatten()
                        .is_some_and(|ts| now.saturating_duration_since(ts) < self.cooldown);
                    if is_cooling {
                        cooling.push(idx);
                    } else {
                        ready.push(idx);
                    }
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "Strata failover cooldown mutex poisoned; probing all");
                for offset in 1..n {
                    ready.push(start_idx.saturating_add(offset).rem_euclid(n));
                }
            }
        }
        ready.extend(cooling);
        ready
    }

    fn mark_failed(&self, idx: usize) {
        match self.cooldown_since.lock() {
            Ok(mut guard) => {
                if let Some(slot) = guard.get_mut(idx) {
                    *slot = Some(Instant::now());
                }
            }
            Err(err) => tracing::warn!(error = %err, "Strata cooldown mutex poisoned on failure"),
        }
    }

    fn clear_failed(&self, idx: usize) {
        match self.cooldown_since.lock() {
            Ok(mut guard) => {
                if let Some(slot) = guard.get_mut(idx) {
                    *slot = None;
                }
            }
            Err(err) => tracing::warn!(error = %err, "Strata cooldown mutex poisoned on clear"),
        }
    }

    fn promote(&self, from_idx: usize, to_idx: usize, start_pos: usize, cold_replay: bool) {
        self.clear_failed(to_idx);
        self.active_index.store(to_idx, Ordering::Release);
        self.failover_events.fetch_add(1, Ordering::Relaxed);
        let from_url = self
            .replicas
            .get(from_idx)
            .map_or("unknown", |p| p.base_url.as_str());
        let to_url = self
            .replicas
            .get(to_idx)
            .map_or("unknown", |p| p.base_url.as_str());
        tracing::warn!(
            start_layer = self.range.start,
            end_layer = self.range.end,
            from_endpoint = %from_url,
            to_endpoint = %to_url,
            start_pos,
            cold_replay,
            "Promoted hot-standby Strata phone replica"
        );
    }

    pub(super) fn try_promote_unhealthy_active(&self, start_pos: usize) -> bool {
        if !self.has_standbys() {
            return false;
        }
        let cur = self.active_index();
        let Some(cur_peer) = self.replicas.get(cur) else {
            return false;
        };
        if probe_strata_peer_health_blocking(cur_peer) {
            return false;
        }
        self.mark_failed(cur);
        for cand_idx in self.candidate_order(cur).into_iter().skip(1) {
            if let Some(cand) = self.replicas.get(cand_idx)
                && probe_strata_peer_health_blocking(cand)
            {
                self.promote(cur, cand_idx, start_pos, start_pos > 0);
                return true;
            }
        }
        false
    }

    pub(super) fn forward_direct(
        &self,
        ring_client: &StrataRingClientState,
        packet: &StrataShardBatchPacket,
        session_id: Option<&str>,
        frame_dtype: ActivationDType,
    ) -> Result<StrataShardBatchPacket> {
        let initial = self.active_index();
        let mut last_err: Option<StrataRemoteShardError> = None;
        for (attempt_pos, idx) in self.candidate_order(initial).into_iter().enumerate() {
            let Some(peer) = self.replicas.get(idx) else {
                continue;
            };
            let peer_for_frame = peer.with_dtype(frame_dtype);
            match ring_client.forward_shard(&peer_for_frame, packet, session_id, &[]) {
                Ok(out) => {
                    if attempt_pos > 0 && idx != initial {
                        self.promote(initial, idx, packet.start_pos, false);
                    } else {
                        self.clear_failed(idx);
                    }
                    return Ok(out);
                }
                Err(err) => {
                    if attempt_pos > 0 && err.is_cold_standby_rejection(packet.start_pos) {
                        self.promote(initial, idx, packet.start_pos, true);
                        return Err(standby_replay_required_error(format!(
                            "Strata standby '{}' promoted for layers [{}..{}) at start_pos={}",
                            peer.base_url, self.range.start, self.range.end, packet.start_pos
                        )));
                    }
                    if !err.is_failover_eligible() || !self.has_standbys() {
                        return Err(err.into_core_error());
                    }
                    self.mark_failed(idx);
                    last_err = Some(err);
                }
            }
        }
        Err(match last_err {
            Some(err) => err.into_core_error(),
            None => Error::Compute(format!(
                "all Strata replicas unavailable for layers [{}..{})",
                self.range.start, self.range.end
            )),
        })
    }
}
