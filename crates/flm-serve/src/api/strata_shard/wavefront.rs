//! Hybrid-head (`Local(0..a) + Remote(a..N)`) and pure-remote pipelined wavefront prefill
//! with automatic multi-wave microbatch sizing and exact `MTP` verification state commits.

#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{Error, Result};
use flm_model::strata::forward::StrataShardBatchPacket;

use super::{
    StrataLayerRangeWorker, StrataPipelineBackend,
    pipeline::StrataPipelineStage,
    replica::StrataRemoteReplicaGroup,
    speculative::{StrataCommitArgs, StrataSequenceRunner, commit_strata_mtp_verified_slice},
};

/// Minimum remote phone hops required before auto-splitting mid-length prompts into wavefronts.
const AUTO_WAVEFRONT_MIN_REMOTE_HOPS: usize = 4;
/// Minimum prompt length (tokens) for automatic wavefront splitting across multi-hop rings.
const AUTO_WAVEFRONT_MIN_PROMPT_TOKENS: usize = 16;
/// Target number of overlapped pipeline waves for prompts in `[16..=256]` tokens.
const AUTO_WAVEFRONT_TARGET_WAVES: usize = 4;
/// Lower bound for automatic wavefront microbatch tokens.
const AUTO_WAVEFRONT_MIN_CHUNK_TOKENS: usize = 8;
/// Upper bound for automatic wavefront microbatch tokens.
const AUTO_WAVEFRONT_MAX_CHUNK_TOKENS: usize = 64;
/// Default upper-ceiling prefill microbatch (`256`) emitted by `flm cluster plan`; values at or
/// above this ceiling allow automatic multi-wave splitting across multi-hop phone rings.
const PLANNER_DEFAULT_PREFILL_CEILING_TOKENS: usize = 256;

struct StrataWavefrontLayout<'a> {
    head_local: Option<&'a Arc<StrataLayerRangeWorker>>,
    first_remote: &'a StrataRemoteReplicaGroup,
    downstream_remotes: &'a [StrataPipelineStage],
    tail_local: Option<&'a Arc<StrataLayerRangeWorker>>,
}

impl StrataPipelineBackend {
    /// Computes the wavefront prefill microbatch size: when no narrower explicit chunk (`< 256`)
    /// is set on rings with `>= 4` remote hops and prompts `>= 16` tokens, splits into overlapped
    /// waves (`clamp(ceil(len / 4), 8, 64)`).
    #[must_use]
    pub(super) fn effective_wavefront_chunk(
        &self,
        prompt_len: usize,
        base_chunk_cap: usize,
    ) -> usize {
        let allows_auto_split = self
            .explicit_chunk_tokens
            .is_none_or(|c| c >= PLANNER_DEFAULT_PREFILL_CEILING_TOKENS);
        if allows_auto_split
            && self.remote_hops >= AUTO_WAVEFRONT_MIN_REMOTE_HOPS
            && prompt_len >= AUTO_WAVEFRONT_MIN_PROMPT_TOKENS
        {
            let auto_chunk = prompt_len.div_ceil(AUTO_WAVEFRONT_TARGET_WAVES).clamp(
                AUTO_WAVEFRONT_MIN_CHUNK_TOKENS,
                AUTO_WAVEFRONT_MAX_CHUNK_TOKENS,
            );
            return base_chunk_cap.min(auto_chunk).max(1);
        }
        base_chunk_cap
    }

    fn classify_wavefront_layout(&self) -> Option<StrataWavefrontLayout<'_>> {
        let mut slice = self.stages.as_slice();
        let head_local = match slice.first() {
            Some(StrataPipelineStage::Local(local)) => {
                slice = slice.get(1..)?;
                Some(local)
            }
            _ => None,
        };
        let tail_local = match slice.last() {
            Some(StrataPipelineStage::Local(local)) => {
                slice = slice.get(..slice.len().saturating_sub(1))?;
                Some(local)
            }
            _ => None,
        };
        let (first_stage, downstream_remotes) = slice.split_first()?;
        let StrataPipelineStage::Remote(first_remote) = first_stage else {
            return None;
        };
        if first_remote.has_standbys() {
            return None;
        }
        if downstream_remotes
            .iter()
            .any(|s| !matches!(s, StrataPipelineStage::Remote(grp) if !grp.has_standbys()))
        {
            return None;
        }
        Some(StrataWavefrontLayout {
            head_local,
            first_remote,
            downstream_remotes,
            tail_local,
        })
    }

    pub(super) fn try_wavefront_prefill_remote_ring(
        &self,
        runner: &mut StrataSequenceRunner,
        prompt_tokens: &[u32],
        chunk_cap: usize,
        session_id: Option<&str>,
    ) -> Result<Option<StrataShardBatchPacket>> {
        if prompt_tokens.len() <= chunk_cap
            || !self.topology.uses_ring_chaining()
            || runner.force_star_after_failover
        {
            return Ok(None);
        }
        let Some(layout) = self.classify_wavefront_layout() else {
            return Ok(None);
        };
        if !self
            .ring_client
            .can_pipeline_direct(!layout.downstream_remotes.is_empty())
        {
            return Ok(None);
        }
        let model = self.model.as_model();
        let ctx_len = model.fit_plan().context_len;
        if prompt_tokens.len() > ctx_len {
            return Err(Error::InvalidShape(format!(
                "Strata pipeline prefill [0..{}) exceeds context_len {ctx_len}",
                prompt_tokens.len()
            )));
        }

        let mut chunks: Vec<(usize, &[u32])> =
            Vec::with_capacity(prompt_tokens.len().div_ceil(chunk_cap));
        let mut cursor = 0usize;
        for slice in prompt_tokens.chunks(chunk_cap) {
            chunks.push((cursor, slice));
            cursor = cursor.saturating_add(slice.len());
        }
        let total_chunks = chunks.len();
        let (first_pos, first_slice) = *chunks.first().ok_or_else(|| {
            Error::InvalidShape("wavefront prefill received zero chunks".to_owned())
        })?;
        let first_pkt = prepare_wavefront_chunk(
            model,
            &mut runner.head_state,
            layout.head_local,
            session_id,
            first_pos,
            first_slice,
        )?;
        let frame_dtype = self.wire_dtype_for_payload(
            first_pkt
                .residual_hc
                .len()
                .saturating_add(first_pkt.ple_emb.len()),
        );
        let mut downstream_hops = Vec::with_capacity(layout.downstream_remotes.len());
        for stage in layout.downstream_remotes {
            if let StrataPipelineStage::Remote(grp) = stage {
                downstream_hops.push(grp.active_peer()?.as_ring_hop_with_dtype(frame_dtype));
            }
        }
        let entry_peer = layout.first_remote.active_peer()?.with_dtype(frame_dtype);

        let streamed = self.ring_client.try_pipeline_direct_stream(
            &entry_peer,
            first_pkt,
            total_chunks,
            session_id,
            &downstream_hops,
            |chunk_idx| {
                let &(chunk_pos, chunk_slice) = chunks.get(chunk_idx).ok_or_else(|| {
                    Error::InvalidShape(format!("wavefront chunk index {chunk_idx} out of bounds"))
                })?;
                prepare_wavefront_chunk(
                    model,
                    &mut runner.head_state,
                    layout.head_local,
                    session_id,
                    chunk_pos,
                    chunk_slice,
                )
            },
        )?;
        let Some(mut outputs) = streamed else {
            runner.reset();
            return Ok(None);
        };

        if let Some(tail_worker) = layout.tail_local {
            let tail_range = tail_worker.served_range();
            for pkt in &mut outputs {
                tail_worker.forward_batch(session_id, tail_range.clone(), pkt)?;
            }
        }
        for (&(chunk_pos, chunk_slice), out_pkt) in chunks.iter().zip(outputs.iter()) {
            commit_strata_mtp_verified_slice(StrataCommitArgs {
                model,
                staging: &mut runner.head_state.staging,
                mtp_state: runner.mtp_state.as_mut(),
                last_residual_hc: &mut runner.last_residual_hc,
                start_pos: chunk_pos,
                tokens: chunk_slice,
                residual_hc: &out_pkt.residual_hc,
            })?;
        }
        runner.seq_pos = prompt_tokens.len();
        runner.prefill_tokens.extend_from_slice(prompt_tokens);
        Ok(outputs.pop())
    }
}

fn prepare_wavefront_chunk(
    model: &flm_model::strata::StrataModel,
    head_state: &mut flm_model::strata::StrataSessionState,
    head_local: Option<&Arc<StrataLayerRangeWorker>>,
    session_id: Option<&str>,
    start_pos: usize,
    tokens: &[u32],
) -> Result<StrataShardBatchPacket> {
    let mut pkt = model.begin_shard_batch(head_state, tokens, None)?;
    pkt.start_pos = start_pos;
    if let Some(local) = head_local {
        local.forward_batch(session_id, local.served_range(), &mut pkt)?;
    }
    Ok(pkt)
}
