//! Head-side [`StrataPipelineBackend`] driving 1..=64-phone distributed `qwen4exp` / `Strata`
//! generation over local shard ranges and remote `POST /v1/flm/strata-shard/forward` workers.

#![forbid(unsafe_code)]

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::{Error, GenerationConfig, Result, sampling::SamplingOptions};
use flm_config::placement::{
    DEFAULT_MAX_WORKER_SESSIONS, DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS, PipelineTopology,
    PlacementConfig, RingTransportMode, WireActivationDType,
};
use flm_engine::{
    device::{
        ActivationDType, MAX_STANDBY_REPLAY_ATTEMPTS, is_standby_replay_required,
        standby_replay_required_error,
    },
    sampling::SamplingWorkspace,
};
use flm_model::strata::{
    StrataGpuAccel, StrataModel, THINK_OPEN_TAG, forward::StrataShardBatchPacket,
    session::StrataEngine,
};
use flm_runtime::ring_stream::{BinaryRingTelemetrySnapshot, DirectReturnEndpoint};
use flm_tokenizer::Utf8StreamDecoder;

use super::{
    StrataLayerRangeWorker, StrataModelHandle,
    replica::StrataRemoteReplicaGroup,
    resolve_strata_wire_dtype, resolve_strata_wire_dtype_for_payload,
    speculative::{
        AtomicStrataSpeculativeStats, DEFAULT_STRATA_SPECULATIVE_DRAFT_TOKENS, StrataCommitArgs,
        StrataDecodeLoopState, StrataEmitCtx, StrataSequenceRunner, StrataSpeculativeStats,
        commit_strata_mtp_verified_slice, find_peer_tls_fp,
    },
    stream_client::StrataRingClientState,
    transport::StrataRemotePeer,
    validate_strata_activation_dtype,
};
use crate::{
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
        StreamGenerationOptions,
    },
    names,
    strata_backend::{build_strata_descriptor, strata_quant_label},
};

/// Adapter identifier reported by [`StrataPipelineBackend::adapter_name`].
pub const STRATA_PIPELINE_ADAPTER_NAME: &str = "strata-layer-range-pipeline";

const STSB_WIRE_OVERHEAD_BYTES: usize = 64;
const EXACT_SINGLE_TOKEN_REPLAY_CAP: usize = 32;
const DEFAULT_STRATA_MODEL_LABEL: &str = "strata-pipeline";
const THINK_OPEN_NL: &str = "<think>\n";
const MSG_EMPTY_PROMPT: &str = "prompt tokenised to zero tokens";
const MSG_PIPELINE_LOCK_POISONED: &str = "strata pipeline state lock is poisoned";
const MSG_SAMPLER_LOCK_POISONED: &str = "strata sampling workspace lock is poisoned";

/// Options controlling head-side [`StrataPipelineBackend`] construction.
#[derive(Debug, Clone, Default)]
pub struct StrataPipelineOptions {
    /// Optional explicit wire dtype override (`None` resolves `[placement].activation_dtype` by hop count).
    pub dtype_override: Option<ActivationDType>,
    /// Optional explicit model name shown on `OpenAI` and Flm endpoints.
    pub model_name: Option<String>,
    /// Optional HTTP `max_body_bytes` cap used to bound micro-batch prefill wire frames.
    pub max_body_bytes: Option<usize>,
    /// Optional explicit prefill chunk token count (`[placement].prefill_microbatch_tokens` when `None`).
    pub prefill_chunk_tokens: Option<usize>,
    /// Optional explicit ring transport override (`[placement].ring_transport` when `None`).
    pub ring_transport: Option<RingTransportMode>,
    /// Optional explicit `Phone 0` direct-return endpoint for 1-hop tail delivery.
    pub direct_return: Option<DirectReturnEndpoint>,
}

#[derive(Debug)]
pub(super) enum StrataPipelineStage {
    Local(Arc<StrataLayerRangeWorker>),
    Remote(StrataRemoteReplicaGroup),
}

/// Head-side [`InferenceBackend`] orchestrating distributed `qwen4exp` / `Strata` inference across
/// local layer slices and remote `POST /v1/flm/strata-shard/forward` phone rings.
#[derive(Debug)]
pub struct StrataPipelineBackend {
    pub(super) model: StrataModelHandle,
    pub(super) stages: Vec<StrataPipelineStage>,
    pub(super) topology: PipelineTopology,
    pub(super) ring_client: StrataRingClientState,
    resolved_dtype: ActivationDType,
    auto_payload_dtype: bool,
    pub(super) remote_hops: usize,
    max_body_bytes: Option<usize>,
    pub(super) explicit_chunk_tokens: Option<usize>,
    model_name: String,
    descriptor: ModelDescriptor,
    quant_label: &'static str,
    spec_draft_tokens: AtomicUsize,
    pub(super) lookup_config: flm_engine::speculative::PromptLookupConfig,
    pub(super) spec_stats: AtomicStrataSpeculativeStats,
    runner: Mutex<StrataSequenceRunner>,
    sampler: Mutex<SamplingWorkspace>,
}

/// Builds a validated [`StrataPipelineBackend`] over `placement` from an [`Arc<StrataModel>`].
///
/// # Errors
/// Returns [`Error::Config`] on empty peers, overlapping/out-of-bounds layer ranges, unresolved
/// peer credentials, or invalid session state allocation.
pub fn build_strata_pipeline_backend(
    model: Arc<StrataModel>,
    placement: &PlacementConfig,
    options: StrataPipelineOptions,
) -> Result<StrataPipelineBackend> {
    build_from_handle(StrataModelHandle::Model(model), placement, options)
}

fn build_from_handle(
    model: StrataModelHandle,
    placement: &PlacementConfig,
    options: StrataPipelineOptions,
) -> Result<StrataPipelineBackend> {
    let groups = placement.effective_layer_range_replica_groups();
    if groups.is_empty() {
        return Err(Error::Config(
            "[placement] declares no remote layer-range peers for Strata pipeline".to_owned(),
        ));
    }
    let n_layers = model.as_model().geometry().n_layers;
    let resolved_dtype = match options.dtype_override {
        Some(explicit) => validate_strata_activation_dtype(explicit)?,
        None => resolve_strata_wire_dtype(placement.activation_dtype, groups.len()),
    };
    let max_local_sessions = placement
        .max_worker_sessions
        .unwrap_or(DEFAULT_MAX_WORKER_SESSIONS)
        .max(1);

    let mut stages = Vec::new();
    let mut cursor = 0usize;
    for group in &groups {
        if group.layers.start < cursor || group.layers.end > n_layers {
            return Err(Error::Config(format!(
                "Strata peer '{}' layer range [{}..{}) invalid for cursor={cursor}, n_layers={n_layers}",
                group.primary.url, group.layers.start, group.layers.end
            )));
        }
        if group.layers.start > cursor {
            let local =
                StrataLayerRangeWorker::from_handle(model.clone(), cursor..group.layers.start)?
                    .with_max_sessions(max_local_sessions);
            stages.push(StrataPipelineStage::Local(Arc::new(local)));
        }
        let primary_fp = find_peer_tls_fp(placement, &group.primary.url);
        let mut replicas = Vec::with_capacity(group.standbys.len().saturating_add(1));
        replicas.push(StrataRemotePeer::from_peer_config(
            &group.primary,
            primary_fp,
            resolved_dtype,
        )?);
        for standby in &group.standbys {
            if standby.layers.end > n_layers {
                return Err(Error::Config(format!(
                    "Strata standby '{}' claims layers [{}..{}) exceeding {n_layers}",
                    standby.url, standby.layers.start, standby.layers.end
                )));
            }
            let fp = find_peer_tls_fp(placement, &standby.url);
            replicas.push(StrataRemotePeer::from_peer_config(
                standby,
                fp,
                resolved_dtype,
            )?);
        }
        stages.push(StrataPipelineStage::Remote(StrataRemoteReplicaGroup::new(
            replicas,
        )?));
        cursor = group.layers.end;
    }
    if cursor < n_layers {
        let local = StrataLayerRangeWorker::from_handle(model.clone(), cursor..n_layers)?
            .with_max_sessions(max_local_sessions);
        stages.push(StrataPipelineStage::Local(Arc::new(local)));
    }

    let head_state = model.as_model().new_session_state()?;
    let mtp_state = model.as_model().new_mtp_state();
    let vocab = model.as_model().geometry().n_vocab;
    let pack_dir = model.as_model().pack_dir().to_path_buf();
    let quant_label = strata_quant_label(model.as_model().expert_format());
    let descriptor = build_strata_descriptor(&pack_dir, quant_label);
    let model_name = options.model_name.unwrap_or_else(|| {
        let declared = model.as_model().model_json().model_name.trim();
        if declared.is_empty() {
            pack_dir
                .file_name()
                .and_then(|n| n.to_str())
                .map_or_else(|| DEFAULT_STRATA_MODEL_LABEL.to_owned(), str::to_owned)
        } else {
            declared.to_owned()
        }
    });

    let auto_payload_dtype =
        options.dtype_override.is_none() && placement.activation_dtype == WireActivationDType::Auto;
    let remote_hops = groups.len();
    let ring_mode = options.ring_transport.unwrap_or(placement.ring_transport);
    Ok(StrataPipelineBackend {
        model,
        stages,
        topology: placement.topology,
        ring_client: StrataRingClientState::new(ring_mode, options.direct_return),
        resolved_dtype,
        auto_payload_dtype,
        remote_hops,
        max_body_bytes: options.max_body_bytes,
        explicit_chunk_tokens: options
            .prefill_chunk_tokens
            .or(placement.prefill_microbatch_tokens),
        model_name,
        descriptor,
        quant_label,
        spec_draft_tokens: AtomicUsize::new(DEFAULT_STRATA_SPECULATIVE_DRAFT_TOKENS),
        lookup_config: flm_engine::speculative::PromptLookupConfig::default(),
        spec_stats: AtomicStrataSpeculativeStats::default(),
        runner: Mutex::new(StrataSequenceRunner {
            head_state,
            mtp_state,
            last_residual_hc: Vec::new(),
            seq_pos: 0,
            prefill_tokens: Vec::new(),
            decode_tokens: Vec::new(),
            force_star_after_failover: false,
        }),
        sampler: Mutex::new(SamplingWorkspace::new(vocab)),
    })
}

impl StrataPipelineBackend {
    /// Builds a [`StrataPipelineBackend`] from a loaded [`StrataEngine`] (local pack or HTTP `Range`).
    ///
    /// # Errors
    /// Propagates any placement validation, auth resolution, or workspace allocation failure.
    pub fn from_engine(
        engine: StrataEngine,
        placement: &PlacementConfig,
        options: StrataPipelineOptions,
    ) -> Result<Self> {
        build_from_handle(StrataModelHandle::Engine(engine), placement, options)
    }

    /// Concrete activation dtype used on remote Strata wire hops (`f32`, `bf16`, or `q8_0`).
    #[must_use]
    pub const fn resolved_activation_dtype(&self) -> ActivationDType {
        self.resolved_dtype
    }

    /// Byte-aware wire activation dtype selected for a frame holding `activation_elems` scalars.
    #[must_use]
    pub const fn wire_dtype_for_payload(&self, activation_elems: usize) -> ActivationDType {
        if self.auto_payload_dtype {
            resolve_strata_wire_dtype_for_payload(
                WireActivationDType::Auto,
                self.remote_hops,
                activation_elems,
            )
        } else {
            self.resolved_dtype
        }
    }

    pub(super) fn model_ref(&self) -> &StrataModel {
        self.model.as_model()
    }

    /// Configured multi-hop transport topology (`Auto`, `Ring`, or `Star`).
    #[must_use]
    pub const fn topology(&self) -> PipelineTopology {
        self.topology
    }

    /// Overrides the ring wire transport mode (`Auto`, `BinaryDirect`, `BinaryChain`, `Http`).
    #[must_use]
    pub fn with_ring_transport(mut self, mode: RingTransportMode) -> Self {
        self.ring_client.set_mode(mode);
        self
    }

    /// Attaches an explicit `Phone 0` [`DirectReturnEndpoint`] for 1-hop tail delivery.
    #[must_use]
    pub fn with_direct_return(mut self, endpoint: DirectReturnEndpoint) -> Self {
        self.ring_client.set_direct_return(endpoint);
        self
    }

    /// Configured [`RingTransportMode`].
    #[must_use]
    pub const fn ring_transport(&self) -> RingTransportMode {
        self.ring_client.mode()
    }

    /// Live snapshot of binary WS forward, 1-hop direct-return, chained, and HTTP counters.
    #[must_use]
    pub fn ring_telemetry(&self) -> BinaryRingTelemetrySnapshot {
        self.ring_client.snapshot()
    }

    /// Returns `true` when a `qwen4exp` `StrataMtpHead` (sidecar `mtp-*.gguf` or trunk) is loaded.
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.model.as_model().has_mtp()
    }

    /// Configures max speculative draft tokens (`MTP` + prompt-lookup) per ring verify pass (`0` disables).
    #[must_use]
    pub fn with_speculative_draft_tokens(self, max_k: usize) -> Self {
        self.spec_draft_tokens.store(max_k, Ordering::Relaxed);
        self
    }

    /// Configured max speculative draft tokens (`K`) per ring verify pass.
    #[must_use]
    pub fn speculative_draft_tokens(&self) -> usize {
        self.spec_draft_tokens.load(Ordering::Relaxed)
    }

    /// Returns cumulative sidecar `MTP` and prompt-lookup speculative telemetry.
    #[must_use]
    pub fn speculative_stats(&self) -> StrataSpeculativeStats {
        self.spec_stats.snapshot()
    }

    /// Resets cumulative speculative decoding counters to zero.
    pub fn reset_speculative_stats(&self) {
        self.spec_stats.reset();
    }

    /// Cumulative hot-standby phone promotions performed across all remote stages.
    #[must_use]
    pub fn failover_count(&self) -> u64 {
        self.stages.iter().fold(0_u64, |acc, stage| match stage {
            StrataPipelineStage::Local(_) => acc,
            StrataPipelineStage::Remote(group) => acc.saturating_add(group.failover_events()),
        })
    }

    /// Base URLs of all currently active remote shard workers in ascending layer order.
    #[must_use]
    pub fn active_remote_endpoints(&self) -> Vec<String> {
        let mut out = Vec::new();
        for stage in &self.stages {
            if let StrataPipelineStage::Remote(group) = stage
                && let Ok(peer) = group.active_peer()
            {
                out.push(peer.base_url.clone());
            }
        }
        out
    }

    fn effective_prefill_chunk(&self) -> usize {
        let geom = self.model.as_model().geometry();
        let fit_chunk = self.model.as_model().fit_plan().prefill_chunk.max(1);
        let ple_w = if geom.ple.layers.is_empty() {
            0
        } else {
            geom.n_embd
        };
        let bytes_per_tok = self
            .resolved_dtype
            .wire_byte_len(geom.hc_dim().saturating_add(ple_w))
            .max(1);
        let max_body = self
            .max_body_bytes
            .unwrap_or(crate::config::DEFAULT_MAX_BODY_BYTES)
            .saturating_sub(STSB_WIRE_OVERHEAD_BYTES);
        let body_cap = max_body.div_euclid(bytes_per_tok).max(1);
        let target = self
            .explicit_chunk_tokens
            .unwrap_or(DEFAULT_PIPELINE_PREFILL_MICROBATCH_TOKENS)
            .max(1);
        target.min(fit_chunk).min(body_cap).max(1)
    }

    pub(super) fn dispatch_stages_once(
        &self,
        mut packet: StrataShardBatchPacket,
        session_id: Option<&str>,
        force_star: bool,
    ) -> Result<StrataShardBatchPacket> {
        let use_ring = self.topology.uses_ring_chaining() && !force_star;
        let frame_dtype = self.wire_dtype_for_payload(
            packet
                .residual_hc
                .len()
                .saturating_add(packet.ple_emb.len()),
        );
        let mut idx = 0usize;
        while let Some(stage) = self.stages.get(idx) {
            match stage {
                StrataPipelineStage::Local(local) => {
                    local.forward_batch(session_id, local.served_range(), &mut packet)?;
                    idx += 1;
                }
                StrataPipelineStage::Remote(first_group) => {
                    if !use_ring {
                        packet = first_group.forward_direct(
                            &self.ring_client,
                            &packet,
                            session_id,
                            frame_dtype,
                        )?;
                        idx += 1;
                        continue;
                    }
                    let mut downstream_hops = Vec::new();
                    let mut group_has_standby = first_group.has_standbys();
                    let mut end_idx = idx + 1;
                    while let Some(StrataPipelineStage::Remote(next_group)) =
                        self.stages.get(end_idx)
                    {
                        group_has_standby = group_has_standby || next_group.has_standbys();
                        downstream_hops.push(
                            next_group
                                .active_peer()?
                                .as_ring_hop_with_dtype(frame_dtype),
                        );
                        end_idx += 1;
                    }
                    if downstream_hops.is_empty() {
                        packet = first_group.forward_direct(
                            &self.ring_client,
                            &packet,
                            session_id,
                            frame_dtype,
                        )?;
                        idx = end_idx;
                        continue;
                    }
                    let entry_peer = first_group.active_peer()?.with_dtype(frame_dtype);
                    match self.ring_client.forward_shard(
                        &entry_peer,
                        &packet,
                        session_id,
                        &downstream_hops,
                    ) {
                        Ok(out) => {
                            packet = out;
                            idx = end_idx;
                        }
                        Err(err) => {
                            if err.is_unconfigured_ring_neighbor() {
                                return Err(standby_replay_required_error(
                                    "ring neighbor lacks standby allowlist; switching to star failover",
                                ));
                            }
                            if group_has_standby && err.is_failover_eligible() {
                                let mut promoted = false;
                                for s_idx in idx..end_idx {
                                    if let Some(StrataPipelineStage::Remote(grp)) =
                                        self.stages.get(s_idx)
                                    {
                                        promoted = grp
                                            .try_promote_unhealthy_active(packet.start_pos)
                                            || promoted;
                                    }
                                }
                                return Err(standby_replay_required_error(format!(
                                    "Strata ring chain failed (promoted={promoted}): {err}"
                                )));
                            }
                            return Err(err.into_core_error());
                        }
                    }
                }
            }
        }
        Ok(packet)
    }

    fn run_raw_chunk(
        &self,
        runner: &mut StrataSequenceRunner,
        tokens: &[u32],
        session_id: Option<&str>,
        force_star: bool,
    ) -> Result<StrataShardBatchPacket> {
        let ctx_len = self.model.as_model().fit_plan().context_len;
        let end_pos = runner.seq_pos.saturating_add(tokens.len());
        if end_pos > ctx_len {
            return Err(Error::InvalidShape(format!(
                "Strata pipeline step [{}..{end_pos}) exceeds context_len {ctx_len}",
                runner.seq_pos
            )));
        }
        let mut packet =
            self.model
                .as_model()
                .begin_shard_batch(&mut runner.head_state, tokens, None)?;
        packet.start_pos = runner.seq_pos;
        let out = self.dispatch_stages_once(packet, session_id, force_star)?;
        runner.seq_pos = end_pos;
        Ok(out)
    }

    pub(super) fn replay_full_sequence_and_step(
        &self,
        runner: &mut StrataSequenceRunner,
        new_tokens: &[u32],
        session_id: Option<&str>,
        force_star: bool,
    ) -> Result<StrataShardBatchPacket> {
        let saved_prefill = runner.prefill_tokens.clone();
        let saved_decode = runner.decode_tokens.clone();
        let chunk_cap = self.effective_prefill_chunk();
        runner.head_state.reset();
        runner.seq_pos = 0;

        let mut last_packet: Option<StrataShardBatchPacket> = None;
        for chunk in saved_prefill.chunks(chunk_cap) {
            last_packet = Some(self.run_raw_chunk(runner, chunk, session_id, force_star)?);
        }
        if saved_decode.len() <= EXACT_SINGLE_TOKEN_REPLAY_CAP {
            for &tok in &saved_decode {
                last_packet = Some(self.run_raw_chunk(runner, &[tok], session_id, force_star)?);
            }
        } else {
            for chunk in saved_decode.chunks(chunk_cap) {
                last_packet = Some(self.run_raw_chunk(runner, chunk, session_id, force_star)?);
            }
        }
        if !new_tokens.is_empty() {
            last_packet = Some(self.run_raw_chunk(runner, new_tokens, session_id, force_star)?);
        }
        last_packet.ok_or_else(|| Error::InvalidShape(MSG_EMPTY_PROMPT.to_owned()))
    }

    pub(super) fn step_with_failover(
        &self,
        runner: &mut StrataSequenceRunner,
        new_tokens: &[u32],
        session_id: Option<&str>,
    ) -> Result<StrataShardBatchPacket> {
        let initial_star = runner.force_star_after_failover;
        match self.run_raw_chunk(runner, new_tokens, session_id, initial_star) {
            Ok(pkt) => return Ok(pkt),
            Err(err) if is_standby_replay_required(&err) => {
                tracing::warn!(error = %err, "Replaying Strata prefix from start_pos=0");
            }
            Err(err) => return Err(err),
        }
        let mut last_err: Option<Error> = None;
        for attempt in 0..MAX_STANDBY_REPLAY_ATTEMPTS {
            let try_star = runner.force_star_after_failover || attempt > 0;
            match self.replay_full_sequence_and_step(runner, new_tokens, session_id, try_star) {
                Ok(pkt) => {
                    if try_star {
                        runner.force_star_after_failover = true;
                    }
                    return Ok(pkt);
                }
                Err(err) if is_standby_replay_required(&err) => last_err = Some(err),
                Err(err) => return Err(err),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            Error::Compute("exhausted Strata hot-standby replay attempts".to_owned())
        }))
    }

    fn execute_prefill_inner(
        &self,
        runner: &mut StrataSequenceRunner,
        prompt_tokens: &[u32],
        session_id: Option<&str>,
        logits_out: &mut [f32],
    ) -> Result<()> {
        if prompt_tokens.is_empty() {
            return Err(Error::InvalidShape(MSG_EMPTY_PROMPT.to_owned()));
        }
        let saved_star = runner.force_star_after_failover;
        runner.reset();
        runner.force_star_after_failover = saved_star;

        let chunk_cap = self.effective_prefill_chunk();
        #[cfg(all(feature = "client", not(target_arch = "wasm32")))]
        {
            let wavefront_chunk = self.effective_wavefront_chunk(prompt_tokens.len(), chunk_cap);
            if let Some(final_pkt) = self.try_wavefront_prefill_remote_ring(
                runner,
                prompt_tokens,
                wavefront_chunk,
                session_id,
            )? {
                return self.model.as_model().finish_shard_batch_lm_head(
                    &mut runner.head_state,
                    &final_pkt,
                    logits_out,
                    None,
                );
            }
        }
        let model = self.model.as_model();
        let mut last_packet: Option<StrataShardBatchPacket> = None;
        for chunk in prompt_tokens.chunks(chunk_cap) {
            let chunk_start = runner.seq_pos;
            let pkt = self.step_with_failover(runner, chunk, session_id)?;
            commit_strata_mtp_verified_slice(StrataCommitArgs {
                model,
                staging: &mut runner.head_state.staging,
                mtp_state: runner.mtp_state.as_mut(),
                last_residual_hc: &mut runner.last_residual_hc,
                start_pos: chunk_start,
                tokens: chunk,
                residual_hc: &pkt.residual_hc,
            })?;
            runner.prefill_tokens.extend_from_slice(chunk);
            last_packet = Some(pkt);
        }
        let final_pkt =
            last_packet.ok_or_else(|| Error::InvalidShape(MSG_EMPTY_PROMPT.to_owned()))?;
        self.model.as_model().finish_shard_batch_lm_head(
            &mut runner.head_state,
            &final_pkt,
            logits_out,
            None,
        )
    }

    /// Resets sequence state, executes chunked multi-token prefill, and returns final token logits.
    ///
    /// # Errors
    /// Propagates shape, context-limit, or unrecovered transport errors.
    pub fn forward_prefill_tokens(
        &self,
        prompt_tokens: &[u32],
        session_id: Option<&str>,
    ) -> Result<Vec<f32>> {
        let mut logits = vec![0.0_f32; self.model.as_model().geometry().n_vocab];
        let mut runner = self
            .runner
            .lock()
            .map_err(|err| Error::Compute(format!("{MSG_PIPELINE_LOCK_POISONED}: {err}")))?;
        self.execute_prefill_inner(&mut runner, prompt_tokens, session_id, &mut logits)?;
        drop(runner);
        Ok(logits)
    }

    /// Runs one autoregressive decode step (with automatic hot-standby failover + replay).
    ///
    /// # Errors
    /// Propagates context-limit or unrecovered transport errors.
    pub fn forward_decode_token(&self, token: u32, session_id: Option<&str>) -> Result<Vec<f32>> {
        let mut logits = vec![0.0_f32; self.model.as_model().geometry().n_vocab];
        let mut runner = self
            .runner
            .lock()
            .map_err(|err| Error::Compute(format!("{MSG_PIPELINE_LOCK_POISONED}: {err}")))?;
        let pkt = self.step_with_failover(&mut runner, &[token], session_id)?;
        runner.decode_tokens.push(token);
        self.model.as_model().finish_shard_batch_lm_head(
            &mut runner.head_state,
            &pkt,
            &mut logits,
            None,
        )?;
        drop(runner);
        Ok(logits)
    }

    /// Runs a batched multi-token step (`M = tokens.len()`) returning `[M, n_vocab]` logits.
    ///
    /// # Errors
    /// Propagates shape, context-limit, or unrecovered transport errors.
    pub fn forward_batch_tokens(
        &self,
        tokens: &[u32],
        session_id: Option<&str>,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::InvalidShape(
                "forward_batch_tokens requires at least one token".to_owned(),
            ));
        }
        let vocab = self.model.as_model().geometry().n_vocab;
        let mut logits = vec![0.0_f32; tokens.len().saturating_mul(vocab)];
        let mut runner = self
            .runner
            .lock()
            .map_err(|err| Error::Compute(format!("{MSG_PIPELINE_LOCK_POISONED}: {err}")))?;
        let pkt = self.step_with_failover(&mut runner, tokens, session_id)?;
        runner.decode_tokens.extend_from_slice(tokens);
        self.model.as_model().finish_shard_batch_lm_head(
            &mut runner.head_state,
            &pkt,
            &mut logits,
            None,
        )?;
        drop(runner);
        Ok(logits)
    }

    fn run_stream_generation(
        &self,
        prompt: &str,
        gen_req: (&GenerationConfig, Option<usize>, Option<u64>, bool),
        session_id: Option<&str>,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<String, String> {
        let (gen_config, max_tokens, seed, greedy) = gen_req;
        let budget = max_tokens
            .or(gen_config.max_new_tokens)
            .unwrap_or(crate::config::DEFAULT_MAX_TOKENS);
        let prompt_tokens = self.encode(prompt, true)?;
        if prompt_tokens.is_empty() {
            return Err(MSG_EMPTY_PROMPT.to_owned());
        }
        let base_options =
            SamplingOptions::from_generation_config(gen_config, seed, greedy).with_resolved_seed();

        let model = self.model.as_model();
        let ctx_len = model.fit_plan().context_len;
        let mut logits = vec![0.0_f32; model.geometry().n_vocab];
        let mut runner = self
            .runner
            .lock()
            .map_err(|err| format!("{MSG_PIPELINE_LOCK_POISONED}: {err}"))?;
        let mut sampler = self
            .sampler
            .lock()
            .map_err(|err| format!("{MSG_SAMPLER_LOCK_POISONED}: {err}"))?;

        self.execute_prefill_inner(&mut runner, &prompt_tokens, session_id, &mut logits)
            .map_err(|err| err.to_string())?;
        if budget == 0 {
            return Ok(String::new());
        }

        let tokenizer = model.tokenizer();
        let mut history = Vec::with_capacity(prompt_tokens.len().saturating_add(budget));
        history.extend_from_slice(&prompt_tokens);
        let mut emit_ctx = StrataEmitCtx {
            tokenizer,
            think_ids: tokenizer.think_token_ids(),
            in_thinking: prompt.ends_with(THINK_OPEN_NL) || prompt.ends_with(THINK_OPEN_TAG),
            utf8_dec: Utf8StreamDecoder::new(),
            piece_buf: String::new(),
            raw_output: String::new(),
            history,
            emitted: 0,
            budget,
        };

        let first_opts = base_options.for_step(true, false);
        let first_tok = sampler
            .sample_token_step(&mut logits, &emit_ctx.history, &first_opts, None, None)
            .map_err(|err| err.to_string())?;
        if let Some(ref mut mtp) = runner.mtp_state {
            mtp.observe_pending_verified_token(first_tok);
        }
        if !emit_ctx.emit(first_tok, &self.spec_stats, callback)? {
            drop(sampler);
            drop(runner);
            return emit_ctx.finish(callback);
        }

        let spec_before = self.spec_stats.snapshot();
        let step0_before = runner
            .mtp_state
            .as_ref()
            .map_or(0, flm_model::strata::StrataMtpState::step0_cache_hits);
        let step_opts = base_options.for_step(false, false);
        let mut state = StrataDecodeLoopState {
            last_tok: first_tok,
            last_lookup_full: false,
            ple_prev_steps: Vec::new(),
            batch_logits: Vec::new(),
            draft_us: 0,
            ring_us: 0,
            lm_head_us: 0,
            commit_us: 0,
            conf_early_stops: 0,
        };
        while emit_ctx.emitted < budget && runner.total_history_len().saturating_add(1) < ctx_len {
            let keep_going = self.run_one_decode_iteration(
                (model, &step_opts, session_id),
                &mut runner,
                &mut sampler,
                &mut emit_ctx,
                (&mut state, &mut logits),
                callback,
            )?;
            if !keep_going {
                break;
            }
        }
        let spec_after = self.spec_stats.snapshot();
        let step0_after = runner
            .mtp_state
            .as_ref()
            .map_or(0, flm_model::strata::StrataMtpState::step0_cache_hits);
        let verify_steps = spec_after
            .verify_steps
            .saturating_sub(spec_before.verify_steps);
        if verify_steps > 0 {
            tracing::info!(
                mtp_k = self.speculative_draft_tokens(),
                emitted = emit_ctx.emitted,
                verify_steps,
                mtp_proposed = spec_after
                    .mtp_drafts_proposed
                    .saturating_sub(spec_before.mtp_drafts_proposed),
                mtp_accepted = spec_after
                    .mtp_drafts_accepted
                    .saturating_sub(spec_before.mtp_drafts_accepted),
                lookup_proposed = spec_after
                    .lookup_drafts_proposed
                    .saturating_sub(spec_before.lookup_drafts_proposed),
                lookup_accepted = spec_after
                    .lookup_drafts_accepted
                    .saturating_sub(spec_before.lookup_drafts_accepted),
                step0_cache_hits = step0_after.saturating_sub(step0_before),
                draft_ms = state.draft_us.div_euclid(1_000),
                ring_ms = state.ring_us.div_euclid(1_000),
                lm_head_ms = state.lm_head_us.div_euclid(1_000),
                commit_ms = state.commit_us.div_euclid(1_000),
                conf_early_stops = state.conf_early_stops,
                "Strata pipeline decode speculative breakdown"
            );
        }
        drop(sampler);
        drop(runner);
        emit_ctx.finish(callback)
    }

    pub(super) fn speculative_max_k(&self, rem: usize, next_pos: usize, ctx_len: usize) -> usize {
        self.spec_draft_tokens
            .load(Ordering::Relaxed)
            .min(super::MAX_STRATA_SPECULATIVE_BATCH.saturating_sub(1))
            .min(rem.saturating_sub(1))
            .min(ctx_len.saturating_sub(next_pos))
    }
}

impl InferenceBackend for StrataPipelineBackend {
    fn model_name(&self) -> &str {
        &self.model_name
    }
    fn chat_template_style(
        &self,
    ) -> std::result::Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }
    fn model_descriptor(&self) -> ModelDescriptor {
        self.descriptor.clone()
    }
    fn encode(&self, prompt: &str, _add_special: bool) -> std::result::Result<Vec<u32>, String> {
        self.model
            .as_model()
            .tokenizer()
            .encode(prompt)
            .map_err(|err| err.to_string())
    }
    fn decode(&self, tokens: &[u32]) -> std::result::Result<String, String> {
        self.model
            .as_model()
            .tokenizer()
            .decode(tokens, false)
            .map_err(|err| err.to_string())
    }
    fn default_gen_config(&self) -> GenerationConfig {
        let geom = self.model.as_model().geometry();
        GenerationConfig {
            temperature: f64::from(geom.default_temp),
            top_p: f64::from(geom.default_top_p),
            top_k: geom.default_top_k,
            ..GenerationConfig::default()
        }
    }
    fn generate_stream(
        &self,
        prompt: &str,
        config: Option<&GenerationConfig>,
        max_tokens: Option<usize>,
        seed: Option<u64>,
        greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<String, String> {
        let default_cfg = self.default_gen_config();
        let active_cfg = config.unwrap_or(&default_cfg);
        self.run_stream_generation(
            prompt,
            (active_cfg, max_tokens, seed, greedy),
            None,
            callback,
        )
    }
    fn generate_stream_with_plan(
        &self,
        prompt: &str,
        opts: &StreamGenerationOptions<'_>,
        callback: &mut dyn FnMut(&str, u32) -> std::result::Result<bool, String>,
    ) -> std::result::Result<String, String> {
        let default_cfg = self.default_gen_config();
        let active_cfg = opts.config.unwrap_or(&default_cfg);
        self.run_stream_generation(
            prompt,
            (active_cfg, opts.max_tokens, opts.seed, opts.greedy),
            opts.session_id,
            callback,
        )
    }
    fn supports_reasoning(&self) -> bool {
        true
    }
    fn supports_tools(&self) -> bool {
        true
    }
    fn max_context_length(&self) -> Option<usize> {
        Some(self.model.as_model().fit_plan().context_len)
    }
    fn quantization_method(&self) -> &str {
        self.quant_label
    }
    fn adapter_name(&self) -> String {
        STRATA_PIPELINE_ADAPTER_NAME.to_owned()
    }
    fn platform(&self) -> crate::api::tool_dto::Platform {
        if self
            .model
            .as_model()
            .gpu()
            .is_some_and(StrataGpuAccel::has_any_gpu_weights)
        {
            crate::api::tool_dto::Platform::Vulkan
        } else {
            crate::api::tool_dto::Platform::Cpu
        }
    }
    fn execution_path(&self) -> &'static str {
        if self
            .model
            .as_model()
            .gpu()
            .is_some_and(StrataGpuAccel::has_any_gpu_weights)
        {
            names::EXECUTION_PATH_VULKAN
        } else {
            names::EXECUTION_PATH_CPU_REF
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    fn attach_direct_return_endpoint(&self, endpoint: DirectReturnEndpoint) {
        self.ring_client.attach_direct_return(endpoint);
    }
}
