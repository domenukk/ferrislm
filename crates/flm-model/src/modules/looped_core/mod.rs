//! Pure-Rust Looped Zero-`RoPE` Transformer Core (`Track L198.B`).
//!
//! Executes `prelude (0..core_start)` → `for pass in 0..num_passes { inter_pass_gate -> core_layers }`
//! → `coda (core_end..num_physical_layers)` with distinct per-pass KV caches (`F32` or `WHT-KV4`
//! `FLMIKV1`-compatible), causal depthwise short convolutions (`sconv`), shift-invariant dynamic
//! relative position bias (`d_rel`), uncapped `log(pos)` temperature scaling, `AttnRes` depth-wise
//! inter-block residual attention, and softcapped `SwiGLU` `MoE` (`SiTU` softcaps).

pub mod attn_rel;
pub mod attn_res;
pub mod cartridge_bridge;
pub mod gate_recurrence;
pub mod generic_loop;
pub mod gguf_loader;
pub mod gguf_runner;
pub mod gpu_runner;
mod kv_f32;
pub mod moe;
pub mod safetensors_loader;

pub use attn_rel::{
    CausalShortConv1d, DynamicRelPosBias, ShortConvRingState, apply_l2_clip_inplace,
    log_pos_temperature_scale, rms_norm_no_gamma_inplace,
};
pub use attn_res::{AttnResDepthHistory, AttnResWeights};
pub use cartridge_bridge::{
    CartridgeExportMetadata, LoopedAttentionQuery, LoopedCartridgeMountReceipt, LoopedF32KvBank,
    LoopedF32KvLayer, LoopedKvBank, LoopedWhtKvBank, SwaWhtKv4Ring, export_looped_kv_to_cartridge,
    mount_cartridge_into_looped_kv,
};
use flm_common::{Error, ModelSpec, Result, policy::SparseKvPolicy};
pub use gate_recurrence::{InterPassGate, InterPassGateBank, stable_sigmoid};
pub use generic_loop::{
    DEFAULT_VARLOOP_HALT_EPSILON, DEFAULT_VARLOOP_RMS_EPS, GenericLogicalStep,
    GenericLoopExecutionReport, GenericLoopRuntimeGates, GenericLoopState,
    GenericLoopStateSnapshot, GenericLoopedSchedule, LogicalLayerSlot, LogicalLayerSlotSnapshot,
    LoopGateKind, LoopSegment, MAX_LOOP_NESTING_DEPTH, MAX_SEGMENT_PASSES, SenseNovaMhcMixer,
    VarloopExitConfig, VarloopExitGateWeights, VarloopHaltTracker, VarloopSegmentTrace,
    VarloopStepDecision,
};
pub use gguf_loader::{
    InklingGgufHeader, InklingGgufReader, TensorStats, compute_tensor_stats,
    is_supported_inkling_gguf_dtype,
};
pub use gguf_runner::{
    InklingConvSlotSnapshot, InklingConvSnapshot, InklingGgufRunner, InklingGgufState,
};
pub use gpu_runner::{
    DEFAULT_STREAMED_EXPERT_SLOTS, ENV_INKLING_GPU_EXPERT_SLOTS, InklingGpuMemoryStats,
    InklingGpuOptions, InklingGpuResidencyMode, InklingGpuRunner, InklingGpuState,
    InklingStageProfile, InklingStreamedCacheStats,
};
use kv_f32::{ONE_USIZE, ZERO_F32, ZERO_USIZE, arg_err, checked_mul, shape_err};
pub use moe::{
    LoopedModelWeights, PhysicalLayerWeights, RouterKind, SoftcappedSwigluMoeWeights,
    situ_activation, softcap, softcapped_swiglu,
};
use moe::{matvec, rms_norm_weighted};
pub use safetensors_loader::{
    InklingSafetensorsHeader, InklingSafetensorsReader, InklingTensorMeta, InklingWeightReader,
    is_inkling_safetensors_checkpoint,
};

use crate::{
    arch::inkling::InklingLoopConfig,
    modules::sparse_kv::{FINGERPRINT_BYTES, FlmKvCartridge},
};

/// Snapshot of rolling `sconv` key/value states across all logical layers.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopedSconvSnapshot {
    /// Chronological key `sconv` history per logical layer.
    pub k_histories: Vec<Vec<f32>>,
    /// Chronological value `sconv` history per logical layer.
    pub v_histories: Vec<Vec<f32>>,
}

/// Mutable per-sequence execution state for [`LoopedCoreRunner`].
#[derive(Debug)]
pub struct LoopedCoreState {
    /// Per-logical-layer KV bank (`F32` or `WHT-KV4`).
    pub kv_bank: LoopedKvBank,
    /// Per-logical-layer rolling key `sconv` ring buffers.
    pub k_sconv_states: Vec<ShortConvRingState>,
    /// Per-logical-layer rolling value `sconv` ring buffers.
    pub v_sconv_states: Vec<ShortConvRingState>,
    /// Total causal tokens processed (`next token position`).
    pub position: usize,
}

impl LoopedCoreState {
    /// Captures chronological rolling `sconv` history across all logical layers.
    ///
    /// # Errors
    /// Returns [`Error`] on internal ring bounds mismatch.
    pub fn snapshot_sconv(&self) -> Result<LoopedSconvSnapshot> {
        let mut k_histories = Vec::with_capacity(self.k_sconv_states.len());
        let mut v_histories = Vec::with_capacity(self.v_sconv_states.len());
        for (ks, vs) in self.k_sconv_states.iter().zip(self.v_sconv_states.iter()) {
            k_histories.push(ks.chronological_snapshot()?);
            v_histories.push(vs.chronological_snapshot()?);
        }
        Ok(LoopedSconvSnapshot {
            k_histories,
            v_histories,
        })
    }

    /// Restores chronological rolling `sconv` history across all logical layers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if layer counts or frame lengths mismatch.
    pub fn restore_sconv(&mut self, snapshot: &LoopedSconvSnapshot) -> Result<()> {
        if snapshot.k_histories.len() != self.k_sconv_states.len()
            || snapshot.v_histories.len() != self.v_sconv_states.len()
        {
            return Err(shape_err(
                "LoopedSconvSnapshot layer count mismatch".to_owned(),
            ));
        }
        for (dst, src) in self
            .k_sconv_states
            .iter_mut()
            .zip(snapshot.k_histories.iter())
        {
            dst.restore_chronological(src)?;
        }
        for (dst, src) in self
            .v_sconv_states
            .iter_mut()
            .zip(snapshot.v_histories.iter())
        {
            dst.restore_chronological(src)?;
        }
        Ok(())
    }

    /// Resets KV caches, rolling `sconv` buffers, and sequence position to zero.
    ///
    /// # Errors
    /// Returns [`Error`] if resetting the underlying KV bank fails.
    pub fn reset(&mut self) -> Result<()> {
        self.kv_bank.reset()?;
        for ks in &mut self.k_sconv_states {
            ks.reset();
        }
        for vs in &mut self.v_sconv_states {
            vs.reset();
        }
        self.position = ZERO_USIZE;
        Ok(())
    }
}

/// Pure-Rust multi-pass looped zero-`RoPE` transformer runtime (`Inkling-2-Mini`).
#[derive(Debug, Clone)]
pub struct LoopedCoreRunner {
    weights: LoopedModelWeights,
}

impl LoopedCoreRunner {
    /// Creates a validated [`LoopedCoreRunner`].
    ///
    /// # Errors
    /// Returns [`Error`] if any weight shape or config invariant is invalid.
    pub fn new(weights: LoopedModelWeights) -> Result<Self> {
        weights.validate()?;
        Ok(Self { weights })
    }

    /// Borrows the validated [`InklingLoopConfig`].
    #[must_use]
    pub const fn config(&self) -> &InklingLoopConfig {
        &self.weights.config
    }

    /// Borrows the validated [`LoopedModelWeights`].
    #[must_use]
    pub const fn weights(&self) -> &LoopedModelWeights {
        &self.weights
    }

    /// Allocates a fresh exact-`f32` [`LoopedCoreState`].
    ///
    /// # Errors
    /// Returns [`Error`] on invalid layer dimensions.
    pub fn new_f32_state(&self) -> Result<LoopedCoreState> {
        let kv_bank = LoopedKvBank::F32(LoopedF32KvBank::from_config(&self.weights.config)?);
        self.build_state_with_bank(kv_bank)
    }

    /// Allocates a fresh native `WHT-KV4` [`LoopedCoreState`] compatible with `FLMIKV1` cartridges.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid sparse policy or unsupported `WHT` block size.
    pub fn new_wht_kv4_state(&self, policy: SparseKvPolicy) -> Result<LoopedCoreState> {
        let kv_bank =
            LoopedKvBank::WhtKv4(LoopedWhtKvBank::from_config(&self.weights.config, policy)?);
        self.build_state_with_bank(kv_bank)
    }

    /// Mounts a pre-compiled `FLMIKV1` [`FlmKvCartridge`] into an empty `WHT-KV4`
    /// [`LoopedCoreState`], optionally restoring the trailing `sconv` snapshot and syncing
    /// `state.position` to `cartridge.total_tokens`.
    ///
    /// # Errors
    /// Returns [`Error`] if `state` is not `WhtKv4`, `state` is non-empty, eligibility/fingerprints
    /// fail, or `sconv_snapshot` mismatches.
    pub fn mount_cartridge_into_state(
        &self,
        spec: &ModelSpec,
        cartridge: &FlmKvCartridge,
        expected_model_fingerprint: &[u8; FINGERPRINT_BYTES],
        expected_tokenizer_fingerprint: &[u8; FINGERPRINT_BYTES],
        sconv_snapshot: Option<&LoopedSconvSnapshot>,
        state: &mut LoopedCoreState,
    ) -> Result<LoopedCartridgeMountReceipt> {
        if state.position != ZERO_USIZE {
            return Err(arg_err(
                "destination LoopedCoreState must have position == 0 before mounting".to_owned(),
            ));
        }
        let LoopedKvBank::WhtKv4(ref mut bank) = state.kv_bank else {
            return Err(arg_err(
                "mount_cartridge_into_state requires a WhtKv4 LoopedCoreState".to_owned(),
            ));
        };
        let receipt = mount_cartridge_into_looped_kv(
            spec,
            cartridge,
            expected_model_fingerprint,
            expected_tokenizer_fingerprint,
            bank,
        )?;
        if let Some(snap) = sconv_snapshot {
            state.restore_sconv(snap)?;
        }
        state.position = receipt.global_receipt.mounted_tokens;
        Ok(receipt)
    }

    /// Executes single-token autoregressive decode and returns `[vocab_size]` output logits.
    ///
    /// # Errors
    /// Returns [`Error`] if `token_id >= vocab_size` or any state geometry mismatches.
    pub fn step_token(&self, token_id: u32, state: &mut LoopedCoreState) -> Result<Vec<f32>> {
        self.validate_state(state)?;
        let hidden_dim = self.weights.config.hidden_size;
        let query_pos = state.position;
        let mut hidden = vec![ZERO_F32; hidden_dim];
        self.embed_token_into(token_id, &mut hidden)?;
        let mut attn_res = if self.weights.config.attn_res.enabled {
            Some(AttnResDepthHistory::new(
                self.weights.config.attn_res,
                self.weights.config.rms_norm_eps,
                &hidden,
            )?)
        } else {
            None
        };

        let schedule = self.weights.config.schedule;
        for phys in ZERO_USIZE..schedule.core_start {
            let logical = schedule
                .logical_index_for_prelude(phys)
                .ok_or_else(|| shape_err("prelude logical index OOB".to_owned()))?;
            self.run_single_token_layer(
                phys,
                logical,
                query_pos,
                &mut hidden,
                attn_res.as_mut(),
                state,
            )?;
        }

        let hidden_init = hidden.clone();
        let mut hidden_gated = vec![ZERO_F32; hidden_dim];
        let mut rank_scratch = vec![ZERO_F32; schedule.gate_rank];
        let mut gate_scratch = vec![ZERO_F32; hidden_dim];
        for pass in ZERO_USIZE..schedule.num_passes {
            let gate = self.weights.inter_pass_gates.gate(pass)?;
            gate.apply_token_into(
                &hidden,
                &hidden_init,
                &mut rank_scratch,
                &mut gate_scratch,
                &mut hidden_gated,
            )?;
            hidden.copy_from_slice(&hidden_gated);
            for phys in schedule.core_range() {
                let logical = schedule
                    .logical_index_for_core(phys, pass)
                    .ok_or_else(|| shape_err("core logical index OOB".to_owned()))?;
                self.run_single_token_layer(
                    phys,
                    logical,
                    query_pos,
                    &mut hidden,
                    attn_res.as_mut(),
                    state,
                )?;
            }
        }

        for phys in schedule.core_end..schedule.num_physical_layers {
            let logical = schedule
                .logical_index_for_coda(phys)
                .ok_or_else(|| shape_err("coda logical index OOB".to_owned()))?;
            self.run_single_token_layer(
                phys,
                logical,
                query_pos,
                &mut hidden,
                attn_res.as_mut(),
                state,
            )?;
        }

        if let (Some(hist), Some(res_w)) =
            (attn_res.as_ref(), self.weights.attn_res_weights.as_ref())
        {
            let mut aggregated = vec![ZERO_F32; hidden_dim];
            hist.aggregate_into(&res_w.output_query, &mut aggregated)?;
            hidden.copy_from_slice(&aggregated);
        }
        state.position += ONE_USIZE;
        self.project_logits(&hidden)
    }

    /// Executes **layer-major chunked prefill** over `token_ids`, returning flattened
    /// `[token_ids.len(), vocab_size]` logits with exact causal parity against token-by-token
    /// [`Self::step_token`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `token_ids` is empty or contains an out-of-range ID.
    pub fn prefill_tokens(
        &self,
        token_ids: &[u32],
        state: &mut LoopedCoreState,
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(arg_err(
                "prefill_tokens requires at least one token".to_owned(),
            ));
        }
        self.validate_state(state)?;
        let seq_len = token_ids.len();
        let hidden_dim = self.weights.config.hidden_size;
        let base_pos = state.position;
        let mut h_seq = vec![ZERO_F32; checked_mul(seq_len, hidden_dim, "h_seq")?];
        for (tok_idx, &tok_id) in token_ids.iter().enumerate() {
            self.embed_token_into(tok_id, token_slice_mut(&mut h_seq, tok_idx, hidden_dim)?)?;
        }
        let mut histories = if self.weights.config.attn_res.enabled {
            let mut list = Vec::with_capacity(seq_len);
            for tok_idx in ZERO_USIZE..seq_len {
                list.push(AttnResDepthHistory::new(
                    self.weights.config.attn_res,
                    self.weights.config.rms_norm_eps,
                    token_slice(&h_seq, tok_idx, hidden_dim)?,
                )?);
            }
            Some(list)
        } else {
            None
        };

        let schedule = self.weights.config.schedule;
        for phys in ZERO_USIZE..schedule.core_start {
            let logical = schedule
                .logical_index_for_prelude(phys)
                .ok_or_else(|| shape_err("prelude logical index OOB".to_owned()))?;
            let target = ChunkLayerTarget::new(phys, logical, base_pos, seq_len);
            self.run_chunk_layer(target, &mut h_seq, histories.as_deref_mut(), state)?;
        }

        let h_init_seq = h_seq.clone();
        let mut h_gated_seq = vec![ZERO_F32; h_seq.len()];
        for pass in ZERO_USIZE..schedule.num_passes {
            self.weights.inter_pass_gates.apply_sequence_into(
                pass,
                seq_len,
                &h_seq,
                &h_init_seq,
                &mut h_gated_seq,
            )?;
            h_seq.copy_from_slice(&h_gated_seq);
            for phys in schedule.core_range() {
                let logical = schedule
                    .logical_index_for_core(phys, pass)
                    .ok_or_else(|| shape_err("core logical index OOB".to_owned()))?;
                let target = ChunkLayerTarget::new(phys, logical, base_pos, seq_len);
                self.run_chunk_layer(target, &mut h_seq, histories.as_deref_mut(), state)?;
            }
        }

        for phys in schedule.core_end..schedule.num_physical_layers {
            let logical = schedule
                .logical_index_for_coda(phys)
                .ok_or_else(|| shape_err("coda logical index OOB".to_owned()))?;
            let target = ChunkLayerTarget::new(phys, logical, base_pos, seq_len);
            self.run_chunk_layer(target, &mut h_seq, histories.as_deref_mut(), state)?;
        }

        let vocab = self.weights.config.vocab_size;
        let mut all_logits = Vec::with_capacity(checked_mul(seq_len, vocab, "all_logits")?);
        let mut aggregated = vec![ZERO_F32; hidden_dim];
        for tok_idx in ZERO_USIZE..seq_len {
            let final_h = if let (Some(list), Some(res_w)) =
                (histories.as_ref(), self.weights.attn_res_weights.as_ref())
            {
                let hist = list
                    .get(tok_idx)
                    .ok_or_else(|| shape_err("attn_res history OOB".to_owned()))?;
                hist.aggregate_into(&res_w.output_query, &mut aggregated)?;
                aggregated.as_slice()
            } else {
                token_slice(&h_seq, tok_idx, hidden_dim)?
            };
            all_logits.extend_from_slice(&self.project_logits(final_h)?);
        }
        state.position = base_pos + seq_len;
        Ok(all_logits)
    }

    fn build_state_with_bank(&self, kv_bank: LoopedKvBank) -> Result<LoopedCoreState> {
        let count = self.weights.config.logical_layer_count();
        let kernel = self.weights.config.sconv_kernel_size;
        let mut k_sconv_states = Vec::with_capacity(count);
        let mut v_sconv_states = Vec::with_capacity(count);
        for logical_idx in ZERO_USIZE..count {
            let is_local = self
                .weights
                .config
                .is_logical_layer_local(logical_idx)
                .map_err(|err| Error::Config(err.to_string()))?;
            let kv_dim = if is_local {
                checked_mul(
                    self.weights.config.swa_num_key_value_heads,
                    self.weights.config.swa_head_dim,
                    "swa kv_dim",
                )?
            } else {
                checked_mul(
                    self.weights.config.num_key_value_heads,
                    self.weights.config.head_dim,
                    "global kv_dim",
                )?
            };
            k_sconv_states.push(ShortConvRingState::new(kv_dim, kernel)?);
            v_sconv_states.push(ShortConvRingState::new(kv_dim, kernel)?);
        }
        Ok(LoopedCoreState {
            kv_bank,
            k_sconv_states,
            v_sconv_states,
            position: ZERO_USIZE,
        })
    }

    fn validate_state(&self, state: &LoopedCoreState) -> Result<()> {
        let expected = self.weights.config.logical_layer_count();
        if state.kv_bank.logical_layer_count() != expected
            || state.k_sconv_states.len() != expected
            || state.v_sconv_states.len() != expected
        {
            return Err(shape_err(format!(
                "LoopedCoreState logical layer count mismatch (expected {expected})"
            )));
        }
        Ok(())
    }

    fn embed_token_into(&self, token_id: u32, dst: &mut [f32]) -> Result<()> {
        let idx = usize::try_from(token_id)
            .map_err(|err| arg_err(format!("token_id {token_id} exceeds usize: {err}")))?;
        if idx >= self.weights.config.vocab_size {
            return Err(arg_err(format!(
                "token_id {token_id} out of bounds for vocab_size {}",
                self.weights.config.vocab_size
            )));
        }
        let hidden_dim = self.weights.config.hidden_size;
        dst.copy_from_slice(token_slice(&self.weights.embed, idx, hidden_dim)?);
        if let Some(norm) = &self.weights.embed_norm {
            let mut normed = vec![ZERO_F32; hidden_dim];
            rms_norm_weighted(dst, norm, self.weights.config.rms_norm_eps, &mut normed)?;
            dst.copy_from_slice(&normed);
        }
        Ok(())
    }

    fn run_single_token_layer(
        &self,
        phys_idx: usize,
        logical_idx: usize,
        query_pos: usize,
        hidden: &mut [f32],
        mut attn_res: Option<&mut AttnResDepthHistory>,
        state: &mut LoopedCoreState,
    ) -> Result<()> {
        let layer = self
            .weights
            .physical_layers
            .get(phys_idx)
            .ok_or_else(|| shape_err("physical layer OOB".to_owned()))?;
        let hidden_dim = self.weights.config.hidden_size;
        let eps = self.weights.config.rms_norm_eps;
        let mut attn_in = vec![ZERO_F32; hidden_dim];
        if let (Some(hist), Some(res_w)) =
            (attn_res.as_deref(), self.weights.attn_res_weights.as_ref())
        {
            hist.aggregate_into(res_w.attn_query(logical_idx)?, &mut attn_in)?;
        } else {
            attn_in.copy_from_slice(hidden);
        }
        let mut x_norm = vec![ZERO_F32; hidden_dim];
        rms_norm_weighted(&attn_in, &layer.attn_norm, eps, &mut x_norm)?;

        let q_dim = layer.q_heads * layer.head_dim;
        let kv_dim = layer.kv_heads * layer.head_dim;
        let mut q_buf = vec![ZERO_F32; q_dim];
        let mut k_raw = vec![ZERO_F32; kv_dim];
        let mut v_raw = vec![ZERO_F32; kv_dim];
        matvec(&layer.q_proj, &x_norm, hidden_dim, &mut q_buf);
        matvec(&layer.k_proj, &x_norm, hidden_dim, &mut k_raw);
        matvec(&layer.v_proj, &x_norm, hidden_dim, &mut v_raw);

        let mut k_buf = vec![ZERO_F32; kv_dim];
        let mut v_buf = vec![ZERO_F32; kv_dim];
        layer.k_sconv.step_token(
            state
                .k_sconv_states
                .get_mut(logical_idx)
                .ok_or_else(|| shape_err("k_sconv state OOB".to_owned()))?,
            &k_raw,
            &mut k_buf,
        )?;
        layer.v_sconv.step_token(
            state
                .v_sconv_states
                .get_mut(logical_idx)
                .ok_or_else(|| shape_err("v_sconv state OOB".to_owned()))?,
            &v_raw,
            &mut v_buf,
        )?;
        self.apply_qkv_post_norms(layer, &mut q_buf, &mut k_buf, &mut v_buf)?;

        let mut rel_q = vec![ZERO_F32; layer.q_heads * layer.rel_bias.d_rel];
        layer.rel_bias.project_query_rel_into(&x_norm, &mut rel_q)?;
        state.kv_bank.append_token(logical_idx, &k_buf, &v_buf)?;

        let mut attn_ctx = vec![ZERO_F32; q_dim];
        let query = LoopedAttentionQuery {
            logical_layer: logical_idx,
            q_heads: layer.q_heads,
            head_dim: layer.head_dim,
            q: &q_buf,
            rel_q: &rel_q,
            rel_bias: &layer.rel_bias,
            query_pos,
            max_key_pos_inclusive: query_pos,
            log_scaling_n_floor: self.weights.config.log_scaling_n_floor,
            log_scaling_alpha: self.weights.config.log_scaling_alpha,
            sink_logits: layer.attn_sink_logits.as_deref(),
        };
        state.kv_bank.attend(&query, &mut attn_ctx)?;
        apply_optional_output_gate(
            layer.gate_attn_proj.as_deref(),
            &x_norm,
            hidden_dim,
            &mut attn_ctx,
        );

        let mut attn_delta = vec![ZERO_F32; hidden_dim];
        matvec(&layer.o_proj, &attn_ctx, q_dim, &mut attn_delta);
        add_inplace(hidden, &attn_delta);
        if let Some(hist) = attn_res.as_deref_mut() {
            hist.accumulate_delta(&attn_delta)?;
        }

        let mut mlp_in = vec![ZERO_F32; hidden_dim];
        if let (Some(hist), Some(res_w)) =
            (attn_res.as_deref(), self.weights.attn_res_weights.as_ref())
        {
            hist.aggregate_into(res_w.mlp_query(logical_idx)?, &mut mlp_in)?;
        } else {
            mlp_in.copy_from_slice(hidden);
        }
        rms_norm_weighted(&mlp_in, &layer.mlp_norm, eps, &mut x_norm)?;
        let mut mlp_delta = vec![ZERO_F32; hidden_dim];
        layer.moe.forward_token_into(&x_norm, &mut mlp_delta)?;
        add_inplace(hidden, &mlp_delta);
        if let Some(hist) = attn_res {
            hist.accumulate_delta(&mlp_delta)?;
            hist.finish_logical_layer();
        }
        Ok(())
    }

    fn run_chunk_layer(
        &self,
        target: ChunkLayerTarget,
        h_seq: &mut [f32],
        histories: Option<&mut [AttnResDepthHistory]>,
        state: &mut LoopedCoreState,
    ) -> Result<()> {
        let layer = self
            .weights
            .physical_layers
            .get(target.phys_idx)
            .ok_or_else(|| shape_err("physical layer OOB".to_owned()))?;
        let hidden_dim = self.weights.config.hidden_size;
        let eps = self.weights.config.rms_norm_eps;
        let q_dim = layer.q_heads * layer.head_dim;
        let kv_dim = layer.kv_heads * layer.head_dim;
        let rel_dim = layer.q_heads * layer.rel_bias.d_rel;
        let seq_len = target.seq_len;
        let logical_idx = target.logical_idx;

        let mut x_norm_seq = vec![ZERO_F32; seq_len * hidden_dim];
        let mut q_seq = vec![ZERO_F32; seq_len * q_dim];
        let mut k_raw_seq = vec![ZERO_F32; seq_len * kv_dim];
        let mut v_raw_seq = vec![ZERO_F32; seq_len * kv_dim];
        let mut rel_q_seq = vec![ZERO_F32; seq_len * rel_dim];
        let mut attn_in = vec![ZERO_F32; hidden_dim];
        for tok in ZERO_USIZE..seq_len {
            if let (Some(list), Some(res_w)) =
                (histories.as_deref(), self.weights.attn_res_weights.as_ref())
            {
                let hist = list
                    .get(tok)
                    .ok_or_else(|| shape_err("attn_res chunk OOB".to_owned()))?;
                hist.aggregate_into(res_w.attn_query(logical_idx)?, &mut attn_in)?;
            } else {
                attn_in.copy_from_slice(token_slice(h_seq, tok, hidden_dim)?);
            }
            let x_t = token_slice_mut(&mut x_norm_seq, tok, hidden_dim)?;
            rms_norm_weighted(&attn_in, &layer.attn_norm, eps, x_t)?;
            matvec(
                &layer.q_proj,
                x_t,
                hidden_dim,
                token_slice_mut(&mut q_seq, tok, q_dim)?,
            );
            matvec(
                &layer.k_proj,
                x_t,
                hidden_dim,
                token_slice_mut(&mut k_raw_seq, tok, kv_dim)?,
            );
            matvec(
                &layer.v_proj,
                x_t,
                hidden_dim,
                token_slice_mut(&mut v_raw_seq, tok, kv_dim)?,
            );
            layer
                .rel_bias
                .project_query_rel_into(x_t, token_slice_mut(&mut rel_q_seq, tok, rel_dim)?)?;
        }

        let mut k_seq = vec![ZERO_F32; seq_len * kv_dim];
        let mut v_seq = vec![ZERO_F32; seq_len * kv_dim];
        layer.k_sconv.forward_sequence(
            state
                .k_sconv_states
                .get_mut(logical_idx)
                .ok_or_else(|| shape_err("k_sconv chunk state OOB".to_owned()))?,
            &k_raw_seq,
            seq_len,
            &mut k_seq,
        )?;
        layer.v_sconv.forward_sequence(
            state
                .v_sconv_states
                .get_mut(logical_idx)
                .ok_or_else(|| shape_err("v_sconv chunk state OOB".to_owned()))?,
            &v_raw_seq,
            seq_len,
            &mut v_seq,
        )?;
        for tok in ZERO_USIZE..seq_len {
            let qt = token_slice_mut(&mut q_seq, tok, q_dim)?;
            let kt = token_slice_mut(&mut k_seq, tok, kv_dim)?;
            let vt = token_slice_mut(&mut v_seq, tok, kv_dim)?;
            self.apply_qkv_post_norms(layer, qt, kt, vt)?;
            state.kv_bank.append_token(logical_idx, kt, vt)?;
        }

        let projs = ChunkProjBuffers {
            x_norm: &x_norm_seq,
            queries: &q_seq,
            rel_queries: &rel_q_seq,
        };
        self.run_chunk_attention_and_mlp(layer, target, projs, h_seq, histories, &state.kv_bank)
    }

    fn run_chunk_attention_and_mlp(
        &self,
        layer: &PhysicalLayerWeights,
        target: ChunkLayerTarget,
        projs: ChunkProjBuffers<'_>,
        h_seq: &mut [f32],
        mut histories: Option<&mut [AttnResDepthHistory]>,
        kv_bank: &LoopedKvBank,
    ) -> Result<()> {
        let ChunkProjBuffers {
            x_norm: x_norm_seq,
            queries: q_seq,
            rel_queries: rel_q_seq,
        } = projs;
        let hidden_dim = self.weights.config.hidden_size;
        let eps = self.weights.config.rms_norm_eps;
        let q_dim = layer.q_heads * layer.head_dim;
        let rel_dim = layer.q_heads * layer.rel_bias.d_rel;
        let mut attn_ctx = vec![ZERO_F32; q_dim];
        let mut delta = vec![ZERO_F32; hidden_dim];
        for tok in ZERO_USIZE..target.seq_len {
            let query_pos = target.base_pos + tok;
            let query = LoopedAttentionQuery {
                logical_layer: target.logical_idx,
                q_heads: layer.q_heads,
                head_dim: layer.head_dim,
                q: token_slice(q_seq, tok, q_dim)?,
                rel_q: token_slice(rel_q_seq, tok, rel_dim)?,
                rel_bias: &layer.rel_bias,
                query_pos,
                max_key_pos_inclusive: query_pos,
                log_scaling_n_floor: self.weights.config.log_scaling_n_floor,
                log_scaling_alpha: self.weights.config.log_scaling_alpha,
                sink_logits: layer.attn_sink_logits.as_deref(),
            };
            kv_bank.attend(&query, &mut attn_ctx)?;
            apply_optional_output_gate(
                layer.gate_attn_proj.as_deref(),
                token_slice(x_norm_seq, tok, hidden_dim)?,
                hidden_dim,
                &mut attn_ctx,
            );
            matvec(&layer.o_proj, &attn_ctx, q_dim, &mut delta);
            add_inplace(token_slice_mut(h_seq, tok, hidden_dim)?, &delta);
            if let Some(list) = histories.as_deref_mut() {
                list.get_mut(tok)
                    .ok_or_else(|| shape_err("attn_res chunk OOB".to_owned()))?
                    .accumulate_delta(&delta)?;
            }
        }
        let mut mlp_in = vec![ZERO_F32; hidden_dim];
        let mut mlp_normed = vec![ZERO_F32; hidden_dim];
        for tok in ZERO_USIZE..target.seq_len {
            if let (Some(list), Some(res_w)) =
                (histories.as_deref(), self.weights.attn_res_weights.as_ref())
            {
                let hist = list
                    .get(tok)
                    .ok_or_else(|| shape_err("attn_res chunk OOB".to_owned()))?;
                hist.aggregate_into(res_w.mlp_query(target.logical_idx)?, &mut mlp_in)?;
            } else {
                mlp_in.copy_from_slice(token_slice(h_seq, tok, hidden_dim)?);
            }
            rms_norm_weighted(&mlp_in, &layer.mlp_norm, eps, &mut mlp_normed)?;
            layer.moe.forward_token_into(&mlp_normed, &mut delta)?;
            add_inplace(token_slice_mut(h_seq, tok, hidden_dim)?, &delta);
            if let Some(list) = histories.as_deref_mut() {
                let hist = list
                    .get_mut(tok)
                    .ok_or_else(|| shape_err("attn_res chunk OOB".to_owned()))?;
                hist.accumulate_delta(&delta)?;
                hist.finish_logical_layer();
            }
        }
        Ok(())
    }

    fn apply_qkv_post_norms(
        &self,
        layer: &PhysicalLayerWeights,
        q_buf: &mut [f32],
        k_buf: &mut [f32],
        v_buf: &mut [f32],
    ) -> Result<()> {
        if let Some(clip) = self.weights.config.qk_l2_clip_threshold {
            for qh in q_buf.chunks_exact_mut(layer.head_dim) {
                apply_l2_clip_inplace(qh, clip)?;
            }
            for kh in k_buf.chunks_exact_mut(layer.head_dim) {
                apply_l2_clip_inplace(kh, clip)?;
            }
        }
        if self.weights.config.use_value_norm_no_gamma {
            let eps = self.weights.config.rms_norm_eps;
            for vh in v_buf.chunks_exact_mut(layer.head_dim) {
                rms_norm_no_gamma_inplace(vh, eps)?;
            }
        }
        Ok(())
    }

    fn project_logits(&self, hidden: &[f32]) -> Result<Vec<f32>> {
        let hidden_dim = self.weights.config.hidden_size;
        let mut normed = vec![ZERO_F32; hidden_dim];
        rms_norm_weighted(
            hidden,
            &self.weights.final_norm,
            self.weights.config.rms_norm_eps,
            &mut normed,
        )?;
        let mut logits = vec![ZERO_F32; self.weights.config.vocab_size];
        matvec(&self.weights.lm_head, &normed, hidden_dim, &mut logits);
        if let Some(cap) = self.weights.config.final_logit_softcapping {
            for slot in &mut logits {
                *slot = softcap(*slot, cap)?;
            }
        }
        Ok(logits)
    }
}

#[derive(Debug, Clone, Copy)]
struct ChunkProjBuffers<'a> {
    x_norm: &'a [f32],
    queries: &'a [f32],
    rel_queries: &'a [f32],
}

#[derive(Debug, Clone, Copy)]
struct ChunkLayerTarget {
    phys_idx: usize,
    logical_idx: usize,
    base_pos: usize,
    seq_len: usize,
}

impl ChunkLayerTarget {
    const fn new(phys_idx: usize, logical_idx: usize, base_pos: usize, seq_len: usize) -> Self {
        Self {
            phys_idx,
            logical_idx,
            base_pos,
            seq_len,
        }
    }
}

fn apply_optional_output_gate(
    gate_proj: Option<&[f32]>,
    x_norm: &[f32],
    hidden_size: usize,
    attn_ctx: &mut [f32],
) {
    if let Some(weight) = gate_proj {
        for (row, slot) in weight.chunks_exact(hidden_size).zip(attn_ctx.iter_mut()) {
            let mut acc = ZERO_F32;
            for (&w, &x) in row.iter().zip(x_norm.iter()) {
                acc += w * x;
            }
            *slot *= stable_sigmoid(acc);
        }
    }
}

fn add_inplace(dst: &mut [f32], delta: &[f32]) {
    for (slot, &d) in dst.iter_mut().zip(delta.iter()) {
        *slot += d;
    }
}

fn token_slice(buf: &[f32], tok_idx: usize, stride: usize) -> Result<&[f32]> {
    let start = checked_mul(tok_idx, stride, "token_slice")?;
    buf.get(start..start + stride)
        .ok_or_else(|| shape_err(format!("token_slice {tok_idx} out of bounds")))
}

fn token_slice_mut(buf: &mut [f32], tok_idx: usize, stride: usize) -> Result<&mut [f32]> {
    let start = checked_mul(tok_idx, stride, "token_slice_mut")?;
    buf.get_mut(start..start + stride)
        .ok_or_else(|| shape_err(format!("token_slice_mut {tok_idx} out of bounds")))
}
