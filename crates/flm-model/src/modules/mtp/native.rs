//! Production in-model Multi-Token Prediction (`MTP` / `nextn`) module and KV-consistent state.
//!
//! Covers `DeepSeek-V3` / `DeepSeek-R1` (`model.layers.{L + k}.{enorm,hnorm,eh_proj,shared_head.*}`),
//! `Qwen3-Next` / `Qwen3.5` (`mtp.{pre_fc_norm_embedding,pre_fc_norm_hidden,fc,layers.k.*,norm}`),
//! and `GGUF` (`blk.{L + k}.nextn.{enorm,hnorm,eh_proj,shared_head_norm}` + `blk.{L + k}.{attn,ffn}_*`).

use std::collections::BTreeMap;

use flm_common::{Error, Result};
use gpu_compute::Binding;

use crate::{
    constants::NIBBLES_PER_U32,
    model::{
        DecoderLayer, LayerState,
        layers::{AttentionModule, LayerTokenScratch, MlpModule},
    },
    modules::{
        kda::KdaSpeculativeStepSnapshot,
        linear::{QuantBuffer, QuantLinear},
        norm::RmsNorm,
    },
};

/// Default row-sliced vocabulary cap for fast speculative `MTP` head evaluation (`65_536` rows).
pub const DEFAULT_MTP_DRAFT_VOCAB: usize = 65_536;
/// Exponential moving-average miss-rate threshold above which sliced `MTP` falls back to full vocab (`5%`).
pub const DRAFT_VOCAB_DISABLE_MISS_RATE: f32 = 0.05;
/// Hysteresis miss-rate threshold below which sliced `MTP` automatically re-enables (`2.5%`).
pub const DRAFT_VOCAB_REENABLE_MISS_RATE: f32 = 0.025;
/// Exponential moving-average smoothing factor for verified token `draftVocab` misses (`1/32`).
pub const DRAFT_VOCAB_EMA_ALPHA: f32 = 0.03125;
/// Trailing vocabulary ID window treated as special/EOS/ChatML control tokens and excluded from miss EMA.
pub const DRAFT_VOCAB_CONTROL_TAIL_IDS: usize = 1_024;

/// Concatenation factor of `[enorm(embed), hnorm(hidden)]` entering `eh_proj` / `mtp.fc`.
const MTP_FUSION_CONCAT_FACTOR: usize = 2;

/// Updates `(miss_ema, sliced_active)` for one verified token using hysteresis and control-token filtering.
///
/// Tokens inside the top [`DRAFT_VOCAB_CONTROL_TAIL_IDS`] IDs of `vocab_size` (such as `<|im_start|>`,
/// `<|im_end|>`, or EOS) do not perturb `miss_ema`.
pub fn update_draft_vocab_ema(
    miss_ema: &mut f32,
    sliced_active: &mut bool,
    draft_vocab: usize,
    vocab_size: usize,
    token_id: u32,
) {
    if draft_vocab == 0 || vocab_size <= draft_vocab {
        *sliced_active = false;
        return;
    }
    let Ok(tok) = usize::try_from(token_id) else {
        return;
    };
    if tok >= vocab_size {
        return;
    }
    let control_floor = vocab_size
        .saturating_sub(DRAFT_VOCAB_CONTROL_TAIL_IDS)
        .max(draft_vocab);
    if tok >= control_floor {
        return;
    }
    let miss_sample = if tok >= draft_vocab { 1.0_f32 } else { 0.0_f32 };
    *miss_ema += DRAFT_VOCAB_EMA_ALPHA * (miss_sample - *miss_ema);
    if *sliced_active && *miss_ema > DRAFT_VOCAB_DISABLE_MISS_RATE {
        *sliced_active = false;
    } else if !*sliced_active && *miss_ema < DRAFT_VOCAB_REENABLE_MISS_RATE {
        *sliced_active = true;
    }
}

/// Evaluates `out[..rows] = linear[0..rows, :] * x` and returns `rows`.
///
/// Reads strictly the leading `active_rows.min(linear.out_features)` rows.
///
/// # Errors
/// Returns [`Error::InvalidShape`] on input/output dimension mismatch, or any underlying tile kernel error.
pub fn forward_quant_linear_prefix_rows(
    linear: &QuantLinear,
    x: &[f32],
    active_rows: usize,
    out: &mut [f32],
) -> Result<usize> {
    if x.len() != linear.in_features {
        return Err(Error::InvalidShape(format!(
            "forward_quant_linear_prefix_rows expected x len {}, got {}",
            linear.in_features,
            x.len()
        )));
    }
    let rows = active_rows.min(linear.out_features);
    if rows == 0 {
        return Ok(0);
    }
    let out_len = out.len();
    let dst = out.get_mut(..rows).ok_or_else(|| {
        Error::InvalidShape(format!(
            "forward_quant_linear_prefix_rows output len {out_len} < active rows {rows}",
        ))
    })?;
    if rows == linear.out_features {
        linear.forward(x, dst);
        return Ok(rows);
    }
    if let Some(repacked) = linear.repacked_tile_4x8() {
        repacked.qmv_row_range(0, rows, x, dst)?;
        return Ok(rows);
    }
    let is_device_uploaded = matches!(linear.w_q, QuantBuffer::DeviceUploaded { .. });
    if !is_device_uploaded
        && (!linear.w_q.is_mapped() || !linear.scales.is_mapped() || !linear.biases.is_mapped())
    {
        linear.forward_row_range(0, rows, x, dst);
        return Ok(rows);
    }
    let wpr = linear.in_features.div_euclid(NIBBLES_PER_U32);
    let gs = linear.group_size.max(1);
    let gpr = linear.in_features.div_euclid(gs);
    let need_words = rows.saturating_mul(wpr);
    let need_groups = rows.saturating_mul(gpr);
    let s_full = linear.scales.as_slice();
    let b_full = linear.biases.as_slice();
    let s_prefix = s_full.get(..need_groups).ok_or_else(|| {
        Error::InvalidShape(format!(
            "QuantLinear scales len {} < sliced groups {need_groups}",
            s_full.len()
        ))
    })?;
    let b_prefix = b_full.get(..need_groups).ok_or_else(|| {
        Error::InvalidShape(format!(
            "QuantLinear biases len {} < sliced groups {need_groups}",
            b_full.len()
        ))
    })?;
    let mut device_readback = Vec::new();
    let w_full = linear.w_q.as_slice();
    let w_prefix: &[u32] =
        if is_device_uploaded || (w_full.is_empty() && linear.device_weights.is_some()) {
            let dev_buf = linear.device_weights.as_ref().ok_or_else(|| {
                Error::InvalidShape(
                    "QuantLinear has DeviceUploaded w_q without device_weights buffer".to_owned(),
                )
            })?;
            if dev_buf.element_count() < need_words {
                return Err(Error::InvalidShape(format!(
                    "QuantLinear device_weights len {} < sliced words {need_words}",
                    dev_buf.element_count()
                )));
            }
            device_readback.resize(need_words, 0);
            dev_buf
                .buffer()
                .read_bytes(
                    dev_buf.offset_bytes(),
                    bytemuck::cast_slice_mut(&mut device_readback),
                )
                .map_err(|err| {
                    Error::Compute(format!(
                        "forward_quant_linear_prefix_rows device readback failed: {err}"
                    ))
                })?;
            &device_readback
        } else {
            w_full.get(..need_words).ok_or_else(|| {
                Error::InvalidShape(format!(
                    "QuantLinear w_q len {} < sliced words {need_words}",
                    w_full.len()
                ))
            })?
        };
    let matrix = flm_quant::QuantizedMatrix::from_dims(
        w_prefix,
        s_prefix,
        b_prefix,
        rows,
        linear.in_features,
        gs,
    );
    flm_quant::matmul::qmv_with_optional_repacked_4x8(x, &matrix, None, dst)?;
    Ok(rows)
}

/// Checkpoint layout flavor of an in-model [`NativeMtpModule`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MtpFlavor {
    /// `DeepSeek-V3` / `DeepSeek-R1` `model.layers.{L + k}.{enorm,hnorm,eh_proj,shared_head.*}`.
    DeepSeekNextN,
    /// `Qwen3-Next` / `Qwen3.5` `mtp.{pre_fc_norm_embedding,pre_fc_norm_hidden,fc,layers.k.*,norm}`.
    QwenMtp,
    /// `GGUF` `blk.{L + k}.nextn.{enorm,hnorm,eh_proj,shared_head_norm}` + `blk.{L + k}.{attn,ffn}_*`.
    GgufNextN,
}

impl MtpFlavor {
    /// Canonical lowercase identifier for diagnostics and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DeepSeekNextN => "deepseek_nextn",
            Self::QwenMtp => "qwen_mtp",
            Self::GgufNextN => "gguf_nextn",
        }
    }
}

/// Full quantized in-model Multi-Token Prediction predictor block executing the canonical fusion:
///
/// ```text
/// e_norm = enorm(embed_tokens[next_token_id])
/// h_norm = hnorm(prev_hidden_state)
/// x      = eh_proj([e_norm, h_norm])
/// h_mtp  = decoder_layers(x, pos, state)
/// logits = head_linear(head_norm(h_mtp))
/// ```
#[derive(Debug, Clone)]
pub struct NativeMtpModule {
    /// Checkpoint tensor-naming and architecture flavor.
    pub flavor: MtpFlavor,
    /// Zero-based predictor depth index (`0` = first `nextn` / `mtp` head).
    pub predictor_index: usize,
    /// Token-embedding `RMSNorm` (`enorm` / `mtp.pre_fc_norm_embedding` / `blk.N.nextn.enorm`).
    pub enorm: RmsNorm,
    /// Previous-hidden-state `RMSNorm` (`hnorm` / `mtp.pre_fc_norm_hidden` / `blk.N.nextn.hnorm`).
    pub hnorm: RmsNorm,
    /// Fusion linear projection `Linear(2 * H -> H, bias = false)` (`eh_proj` / `mtp.fc`).
    pub eh_proj: QuantLinear,
    /// Primary transformer decoder layer (`MLA` / `GQA` / `KDA` + `MoE` / `DenseMlp`).
    pub decoder_layer: DecoderLayer,
    /// Additional stacked decoder layers inside the same `MTP` block (e.g. `mtp.layers.1..` when
    /// `mtp_num_hidden_layers > 1` shares one `mtp.fc` and `mtp.norm`).
    pub extra_decoder_layers: Vec<DecoderLayer>,
    /// Final `MTP` head `RMSNorm` (`shared_head.norm` / `mtp.norm` / `blk.N.nextn.shared_head_norm`).
    pub head_norm: RmsNorm,
    /// Optional explicit output head (`shared_head.head`); when `None`, reuses `model.lm_head`.
    pub shared_head: Option<QuantLinear>,
}

impl NativeMtpModule {
    /// Model hidden dimension (`H`) consumed and produced by this `MTP` module.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.enorm.dim
    }

    /// Number of sequential decoder sub-layers inside this `MTP` module (`>= 1`).
    #[must_use]
    pub const fn sub_layer_count(&self) -> usize {
        1usize.saturating_add(self.extra_decoder_layers.len())
    }

    /// Iterates over all decoder sub-layers in execution order (`decoder_layer` then `extra_decoder_layers`).
    pub fn decoder_layers(&self) -> impl Iterator<Item = &DecoderLayer> {
        core::iter::once(&self.decoder_layer).chain(self.extra_decoder_layers.iter())
    }

    /// Mutable iterator over all decoder sub-layers in execution order.
    pub fn decoder_layers_mut(&mut self) -> impl Iterator<Item = &mut DecoderLayer> {
        core::iter::once(&mut self.decoder_layer).chain(self.extra_decoder_layers.iter_mut())
    }

    /// Host-resident weight footprint of this `MTP` module in bytes.
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        let norm_elems = self
            .enorm
            .weight
            .len()
            .saturating_add(self.hnorm.weight.len())
            .saturating_add(self.head_norm.weight.len());
        let norm_bytes = norm_elems.saturating_mul(size_of::<f32>());
        let extra_bytes = self.extra_decoder_layers.iter().fold(0usize, |acc, l| {
            acc.saturating_add(l.resident_weight_bytes())
        });
        let head_bytes = self
            .shared_head
            .as_ref()
            .map_or(0, QuantLinear::resident_weight_bytes);
        norm_bytes
            .saturating_add(self.eh_proj.resident_weight_bytes())
            .saturating_add(self.decoder_layer.resident_weight_bytes())
            .saturating_add(extra_bytes)
            .saturating_add(head_bytes)
    }

    /// Executes one fused token step `(token_embed, prev_hidden)` into `h_out`, advancing the
    /// module's slice of `LayerState`s by one causal position.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Config`] on dimension or state mismatch.
    pub fn forward_hidden_step(
        &self,
        token_embed: &[f32],
        prev_hidden: &[f32],
        layer_states: &mut [LayerState],
        kda_snapshots: &mut [BTreeMap<usize, KdaSpeculativeStepSnapshot>],
        residual_multiplier: Option<f32>,
        scratch: &mut NativeMtpScratch,
    ) -> Result<()> {
        let hidden = self.enorm.dim;
        let concat_dim = hidden.saturating_mul(MTP_FUSION_CONCAT_FACTOR);
        if token_embed.len() != hidden || prev_hidden.len() != hidden {
            return Err(Error::InvalidShape(format!(
                "NativeMtpModule::forward_hidden_step expected hidden {hidden}, got embed={} prev_hidden={}",
                token_embed.len(),
                prev_hidden.len()
            )));
        }
        if self.eh_proj.in_features != concat_dim || self.eh_proj.out_features != hidden {
            return Err(Error::InvalidShape(format!(
                "NativeMtpModule eh_proj shape [out={}, in={}] mismatches expected [{hidden}, {concat_dim}]",
                self.eh_proj.out_features, self.eh_proj.in_features
            )));
        }
        let expected_sub = self.sub_layer_count();
        if layer_states.len() != expected_sub || kda_snapshots.len() != expected_sub {
            return Err(Error::Config(format!(
                "NativeMtpModule predictor {} requires {expected_sub} layer states, got {}",
                self.predictor_index,
                layer_states.len()
            )));
        }

        scratch.ensure_dims(hidden);
        {
            let (e_dst, h_dst) = scratch.eh_concat.split_at_mut(hidden);
            self.enorm.forward(token_embed, e_dst);
            self.hnorm.forward(prev_hidden, h_dst);
        }
        self.finish_fused_step(layer_states, kda_snapshots, residual_multiplier, scratch)
    }

    /// Zero-clone variant reading `token_embed` directly from `scratch.embed` and (when
    /// `prev_hidden` is `None`) reading `prev_hidden` directly from `scratch.h_chain`.
    pub(crate) fn forward_scratch_step(
        &self,
        prev_hidden: Option<&[f32]>,
        layer_states: &mut [LayerState],
        kda_snapshots: &mut [BTreeMap<usize, KdaSpeculativeStepSnapshot>],
        residual_multiplier: Option<f32>,
        scratch: &mut NativeMtpScratch,
    ) -> Result<()> {
        let hidden = self.enorm.dim;
        let concat_dim = hidden.saturating_mul(MTP_FUSION_CONCAT_FACTOR);
        scratch.ensure_dims(hidden);
        let prev = prev_hidden.unwrap_or(&scratch.h_chain);
        if scratch.embed.len() != hidden || prev.len() != hidden {
            return Err(Error::InvalidShape(format!(
                "NativeMtpModule::forward_scratch_step expected hidden {hidden}, got embed={} prev={}",
                scratch.embed.len(),
                prev.len()
            )));
        }
        if self.eh_proj.in_features != concat_dim || self.eh_proj.out_features != hidden {
            return Err(Error::InvalidShape(format!(
                "NativeMtpModule eh_proj shape [out={}, in={}] mismatches expected [{hidden}, {concat_dim}]",
                self.eh_proj.out_features, self.eh_proj.in_features
            )));
        }
        let expected_sub = self.sub_layer_count();
        if layer_states.len() != expected_sub || kda_snapshots.len() != expected_sub {
            return Err(Error::Config(format!(
                "NativeMtpModule predictor {} requires {expected_sub} layer states, got {}",
                self.predictor_index,
                layer_states.len()
            )));
        }
        {
            let (e_dst, h_dst) = scratch.eh_concat.split_at_mut(hidden);
            self.enorm.forward(&scratch.embed, e_dst);
            self.hnorm.forward(prev, h_dst);
        }
        self.finish_fused_step(layer_states, kda_snapshots, residual_multiplier, scratch)
    }

    fn finish_fused_step(
        &self,
        layer_states: &mut [LayerState],
        kda_snapshots: &mut [BTreeMap<usize, KdaSpeculativeStepSnapshot>],
        residual_multiplier: Option<f32>,
        scratch: &mut NativeMtpScratch,
    ) -> Result<()> {
        self.eh_proj.forward(&scratch.eh_concat, &mut scratch.h_cur);

        for (sub_idx, layer) in self.decoder_layers().enumerate() {
            let Some(state) = layer_states.get_mut(sub_idx) else {
                return Err(Error::Config(format!(
                    "NativeMtpModule sub-layer {sub_idx} missing state"
                )));
            };
            let Some(snap_map) = kda_snapshots.get_mut(sub_idx) else {
                return Err(Error::Config(format!(
                    "NativeMtpModule sub-layer {sub_idx} missing KDA snapshot map"
                )));
            };
            forward_mtp_decoder_layer(
                layer,
                &mut scratch.h_cur,
                state,
                snap_map,
                residual_multiplier,
                &mut LayerTokenScratch {
                    h_norm: &mut scratch.h_norm,
                    h_attn: &mut scratch.h_attn,
                    m_in: &mut scratch.m_in,
                    h_mlp: &mut scratch.h_mlp,
                },
            )?;
        }
        Ok(())
    }
}

fn forward_mtp_decoder_layer(
    layer: &DecoderLayer,
    h: &mut [f32],
    state: &mut LayerState,
    kda_snapshots: &mut BTreeMap<usize, KdaSpeculativeStepSnapshot>,
    residual_multiplier: Option<f32>,
    scratch: &mut LayerTokenScratch<'_>,
) -> Result<()> {
    if let (
        AttentionModule::Kda(kda),
        LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        },
    ) = (&layer.attention, &mut *state)
    {
        layer.input_layernorm.forward(h, scratch.h_norm);
        let step_pos = kda_snapshots.len();
        let mut step_snaps = Vec::with_capacity(1);
        kda.forward_batch_with_snapshots(
            scratch.h_norm,
            1,
            (conv_q, conv_k, conv_v),
            ssm,
            scratch.h_attn,
            Some(&mut step_snaps),
        );
        if let Some(snap) = step_snaps.into_iter().next() {
            kda_snapshots.insert(step_pos, snap);
        }
        apply_residual_and_mlp(layer, h, residual_multiplier, scratch)
    } else {
        layer.forward_token(h, state, residual_multiplier, scratch)
    }
}

fn apply_residual_and_mlp(
    layer: &DecoderLayer,
    h: &mut [f32],
    residual_multiplier: Option<f32>,
    scratch: &mut LayerTokenScratch<'_>,
) -> Result<()> {
    if let Some(ref post_sa) = layer.post_self_attn_layernorm {
        post_sa.forward_inplace(scratch.h_attn);
    }
    if let Some(res_mult) = residual_multiplier {
        for (hv, &av) in h.iter_mut().zip(scratch.h_attn.iter()) {
            *hv += av * res_mult;
        }
    } else {
        for (hv, &av) in h.iter_mut().zip(scratch.h_attn.iter()) {
            *hv += av;
        }
    }
    layer.post_attention_layernorm.forward(h, scratch.m_in);
    match &layer.mlp {
        MlpModule::Dense(dense) => dense.try_forward_batch(scratch.m_in, 1, scratch.h_mlp)?,
        MlpModule::Moe(moe) => moe.forward_batch(scratch.m_in, 1, scratch.h_mlp),
    }
    if let Some(ref post_ffn) = layer.post_feedforward_layernorm {
        post_ffn.forward_inplace(scratch.h_mlp);
    }
    if let Some(res_mult) = residual_multiplier {
        for (hv, &mv) in h.iter_mut().zip(scratch.h_mlp.iter()) {
            *hv += mv * res_mult;
        }
    } else {
        for (hv, &mv) in h.iter_mut().zip(scratch.h_mlp.iter()) {
            *hv += mv;
        }
    }
    Ok(())
}

/// Reusable preallocated scratch activations for zero-allocation [`NativeMtpModule`] execution.
#[derive(Debug, Clone, Default)]
pub struct NativeMtpScratch {
    /// Gathered token embedding `[H]`.
    pub embed: Vec<f32>,
    /// Concatenated `[enorm(embed), hnorm(prev_hidden)]` `[2 * H]`.
    pub eh_concat: Vec<f32>,
    /// Current `MTP` residual hidden state `[H]`.
    pub h_cur: Vec<f32>,
    /// Secondary hidden state buffer `[H]` for multi-step drafting chains.
    pub h_chain: Vec<f32>,
    /// Pre-attention norm buffer `[H]`.
    pub h_norm: Vec<f32>,
    /// Attention output buffer `[H]`.
    pub h_attn: Vec<f32>,
    /// Post-attention norm buffer `[H]`.
    pub m_in: Vec<f32>,
    /// MLP output buffer `[H]`.
    pub h_mlp: Vec<f32>,
    /// Final head norm buffer `[H]`.
    pub head_normed: Vec<f32>,
    /// Output vocabulary logits buffer `[V]`.
    pub logits: Vec<f32>,
}

impl NativeMtpScratch {
    /// Resizes all hidden-dimension scratch vectors to `hidden`.
    pub fn ensure_dims(&mut self, hidden: usize) {
        let concat = hidden.saturating_mul(MTP_FUSION_CONCAT_FACTOR);
        if self.eh_concat.len() != concat {
            self.eh_concat.resize(concat, 0.0);
        }
        for buf in [
            &mut self.embed,
            &mut self.h_cur,
            &mut self.h_chain,
            &mut self.h_norm,
            &mut self.h_attn,
            &mut self.m_in,
            &mut self.h_mlp,
            &mut self.head_normed,
        ] {
            if buf.len() != hidden {
                buf.resize(hidden, 0.0);
            }
        }
    }

    /// Resizes the vocabulary logit scratch buffer to `vocab_size`.
    pub fn ensure_vocab(&mut self, vocab_size: usize) {
        if self.logits.len() != vocab_size {
            self.logits.resize(vocab_size, 0.0);
        }
    }

    /// Host memory retained by these scratch vectors in bytes.
    #[must_use]
    pub const fn host_bytes(&self) -> usize {
        let elems = self.embed.capacity()
            + self.eh_concat.capacity()
            + self.h_cur.capacity()
            + self.h_chain.capacity()
            + self.h_norm.capacity()
            + self.h_attn.capacity()
            + self.m_in.capacity()
            + self.h_mlp.capacity()
            + self.head_normed.capacity()
            + self.logits.capacity();
        elems.saturating_mul(size_of::<f32>())
    }
}

/// Borrowed per-module execution slices from [`NativeMtpState`].
pub(crate) type MtpModuleSlices<'a> = (
    &'a mut [LayerState],
    &'a mut [BTreeMap<usize, KdaSpeculativeStepSnapshot>],
    &'a mut NativeMtpScratch,
);

/// KV-consistent causal cache and teacher-forced position state across a [`crate::Model`]'s
/// [`NativeMtpModule`] stack, supporting exact speculative rewind via [`Self::truncate_to`].
#[derive(Debug, Clone)]
pub struct NativeMtpState {
    /// Flattened per-sub-layer KV/recurrent states across all `model.mtp_layers`.
    pub layer_states: Vec<LayerState>,
    /// Start offset into `layer_states` for each `NativeMtpModule` (`len == mtp_layers.len() + 1`).
    module_offsets: Vec<usize>,
    /// Per-sub-layer KDA step snapshots (non-empty only when an `MTP` layer uses linear attention).
    kda_snapshots: Vec<BTreeMap<usize, KdaSpeculativeStepSnapshot>>,
    /// Latest teacher-forced output hidden state `h^{(m+1)}` from predictor `m`, consumed by
    /// predictor `m + 1` on the next verified token when `mtp_layers.len() > 1`.
    pending_chain_hidden: Vec<Option<Vec<f32>>>,
    /// Number of verified teacher-forced positions `(embed(t_{i+1}), h_i)` committed in module `0`.
    pub committed_pos: usize,
    /// Full model vocabulary size used for `draftVocab` slicing and control-token filtering.
    vocab_size: usize,
    /// Configured prefix vocabulary size for fast draft head projection (`0` forces full vocab).
    draft_vocab: usize,
    /// Exponential moving-average miss rate of verified tokens with ID `>= draft_vocab`.
    draft_vocab_miss_ema: f32,
    /// Whether prefix-sliced `0..draft_vocab` head projection is currently active.
    draft_vocab_sliced_active: bool,
    /// Round-boundary sampled token already folded into `draft_vocab_miss_ema` so the subsequent
    /// teacher-forced commit step does not double-count it.
    pending_boundary_token: Option<u32>,
    /// Number of output vocabulary rows evaluated on the most recent draft head projection.
    last_projected_vocab_rows: usize,
    /// Cumulative output vocabulary rows evaluated across draft head projections.
    total_projected_vocab_rows: u64,
    /// Total number of draft head projections executed since creation or last [`Self::reset`].
    total_head_projections: u64,
    /// Reusable zero-allocation forward scratch buffers.
    pub(crate) scratch: NativeMtpScratch,
}

impl NativeMtpState {
    /// Allocates a fresh [`NativeMtpState`] matching `modules`, `hidden_size`, and `vocab_size`.
    #[must_use]
    pub fn for_modules(modules: &[NativeMtpModule], hidden_size: usize, vocab_size: usize) -> Self {
        let mut layer_states = Vec::new();
        let mut module_offsets = Vec::with_capacity(modules.len().saturating_add(1));
        module_offsets.push(0);
        for module in modules {
            for layer in module.decoder_layers() {
                layer_states.push(LayerState::for_layer(layer));
            }
            module_offsets.push(layer_states.len());
        }
        let kda_snapshots = vec![BTreeMap::new(); layer_states.len()];
        let pending_chain_hidden = vec![None; modules.len()];
        let draft_vocab = DEFAULT_MTP_DRAFT_VOCAB;
        let draft_vocab_sliced_active = draft_vocab > 0 && vocab_size > draft_vocab;
        let mut scratch = NativeMtpScratch::default();
        if !modules.is_empty() {
            scratch.ensure_dims(hidden_size);
            let initial_buf = if draft_vocab_sliced_active {
                draft_vocab
            } else {
                vocab_size
            };
            scratch.ensure_vocab(initial_buf);
        }
        Self {
            layer_states,
            module_offsets,
            kda_snapshots,
            pending_chain_hidden,
            committed_pos: 0,
            vocab_size,
            draft_vocab,
            draft_vocab_miss_ema: 0.0,
            draft_vocab_sliced_active,
            pending_boundary_token: None,
            last_projected_vocab_rows: 0,
            total_projected_vocab_rows: 0,
            total_head_projections: 0,
            scratch,
        }
    }

    /// Configures the sliced draft vocabulary cap (`0` disables slicing and always projects full vocab).
    #[must_use]
    pub const fn with_draft_vocab(mut self, draft_vocab: usize) -> Self {
        self.set_draft_vocab(draft_vocab);
        self
    }

    /// Updates the sliced draft vocabulary cap in place (`0` disables slicing and always projects full vocab).
    pub const fn set_draft_vocab(&mut self, draft_vocab: usize) {
        self.draft_vocab = draft_vocab;
        self.draft_vocab_miss_ema = 0.0;
        self.draft_vocab_sliced_active = draft_vocab > 0 && self.vocab_size > draft_vocab;
        self.pending_boundary_token = None;
    }

    /// Returns the configured sliced draft vocabulary cap (`0` = always full vocab).
    #[must_use]
    pub const fn draft_vocab(&self) -> usize {
        self.draft_vocab
    }

    /// Returns the current EMA miss rate of verified non-control tokens with ID `>= draft_vocab`.
    #[must_use]
    pub const fn draft_vocab_miss_ema(&self) -> f32 {
        self.draft_vocab_miss_ema
    }

    /// Returns `true` when fast `0..draft_vocab` row-sliced draft head projection is active.
    #[must_use]
    pub const fn is_draft_vocab_sliced_active(&self) -> bool {
        self.draft_vocab_sliced_active
    }

    /// Returns the active vocabulary row count to compute for a head of `full_vocab` rows.
    #[must_use]
    pub const fn active_projection_vocab(&self, full_vocab: usize) -> usize {
        if self.draft_vocab_sliced_active && self.draft_vocab > 0 && self.draft_vocab < full_vocab {
            self.draft_vocab
        } else {
            full_vocab
        }
    }

    /// Number of output rows computed by the most recent draft head projection.
    #[must_use]
    pub const fn last_projected_vocab_rows(&self) -> usize {
        self.last_projected_vocab_rows
    }

    /// Cumulative output rows computed across all draft head projections.
    #[must_use]
    pub const fn total_projected_vocab_rows(&self) -> u64 {
        self.total_projected_vocab_rows
    }

    /// Total number of draft head projections executed since creation or [`Self::reset`].
    #[must_use]
    pub const fn total_head_projections(&self) -> u64 {
        self.total_head_projections
    }

    /// Observes one verified/prompt token to adapt `draft_vocab_miss_ema` and auto-fallback state.
    pub fn observe_verified_token(&mut self, token_id: u32) {
        update_draft_vocab_ema(
            &mut self.draft_vocab_miss_ema,
            &mut self.draft_vocab_sliced_active,
            self.draft_vocab,
            self.vocab_size,
            token_id,
        );
    }

    /// Observes a newly sampled round-boundary token immediately and remembers it so the next
    /// teacher-forced commit for the same token does not double-count it in `draft_vocab_miss_ema`.
    pub fn observe_pending_verified_token(&mut self, token_id: u32) {
        self.observe_verified_token(token_id);
        self.pending_boundary_token = Some(token_id);
    }

    pub(crate) fn observe_committed_token(&mut self, token_id: u32) {
        if self.pending_boundary_token.take() == Some(token_id) {
            return;
        }
        self.observe_verified_token(token_id);
    }

    /// Observes a slice of verified/prompt tokens in order.
    pub fn observe_verified_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.observe_verified_token(tok);
        }
    }

    pub(crate) const fn record_head_projection(&mut self, rows: usize) {
        self.last_projected_vocab_rows = rows;
        self.total_projected_vocab_rows =
            self.total_projected_vocab_rows.saturating_add(rows as u64);
        self.total_head_projections = self.total_head_projections.saturating_add(1);
    }

    /// Number of verified teacher-forced positions committed in the primary `MTP` module.
    #[must_use]
    pub const fn committed_pos(&self) -> usize {
        self.committed_pos
    }

    /// Clears all cached `MTP` KV/recurrent states and `draftVocab` EMA tracking back to position `0`.
    pub fn reset(&mut self) {
        for state in &mut self.layer_states {
            state.reset();
        }
        for snaps in &mut self.kda_snapshots {
            snaps.clear();
        }
        self.pending_chain_hidden.fill(None);
        self.committed_pos = 0;
        self.draft_vocab_miss_ema = 0.0;
        self.draft_vocab_sliced_active = self.draft_vocab > 0 && self.vocab_size > self.draft_vocab;
        self.pending_boundary_token = None;
        self.last_projected_vocab_rows = 0;
        self.total_projected_vocab_rows = 0;
        self.total_head_projections = 0;
    }

    /// Truncates the `MTP` state in place so primary module `0` holds at most `new_pos` positions
    /// and every higher-order module `m >= 1` holds at most `new_pos.saturating_sub(m)` positions.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `new_pos` exceeds a layer's cached length or a
    /// recurrent layer lacks a snapshot for a non-zero rollback target.
    pub fn truncate_to(&mut self, new_pos: usize) -> Result<()> {
        if new_pos == 0 {
            self.reset();
            return Ok(());
        }
        let dropped_committed = new_pos < self.committed_pos;
        let mod_count = self.module_offsets.len().saturating_sub(1);
        for mod_idx in 0..mod_count {
            let target_len = new_pos.saturating_sub(mod_idx);
            let Some(&start) = self.module_offsets.get(mod_idx) else {
                continue;
            };
            let Some(&end) = self.module_offsets.get(mod_idx.saturating_add(1)) else {
                continue;
            };
            for sub_idx in start..end {
                if let (Some(state), Some(snaps)) = (
                    self.layer_states.get_mut(sub_idx),
                    self.kda_snapshots.get_mut(sub_idx),
                ) {
                    truncate_single_mtp_layer_state(state, snaps, target_len)?;
                }
            }
        }
        if dropped_committed {
            self.pending_chain_hidden.fill(None);
            self.committed_pos = new_pos;
            self.pending_boundary_token = None;
        }
        Ok(())
    }

    /// Approximate host memory footprint in bytes across all `MTP` KV/recurrent caches and scratch.
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        let state_bytes = self.layer_states.iter().fold(0usize, |acc, ls| {
            acc.saturating_add(layer_state_host_bytes(ls))
        });
        let pending_bytes = self.pending_chain_hidden.iter().fold(0usize, |acc, opt| {
            acc.saturating_add(
                opt.as_ref()
                    .map_or(0, |v| v.capacity().saturating_mul(size_of::<f32>())),
            )
        });
        state_bytes
            .saturating_add(pending_bytes)
            .saturating_add(self.scratch.host_bytes())
    }

    pub(crate) fn module_slices_and_scratch(
        &mut self,
        mod_idx: usize,
    ) -> Result<MtpModuleSlices<'_>> {
        let Some(&start) = self.module_offsets.get(mod_idx) else {
            return Err(Error::Config(format!(
                "NativeMtpState missing module index {mod_idx}"
            )));
        };
        let Some(&end) = self.module_offsets.get(mod_idx.saturating_add(1)) else {
            return Err(Error::Config(format!(
                "NativeMtpState missing module end offset for {mod_idx}"
            )));
        };
        let states = self.layer_states.get_mut(start..end).ok_or_else(|| {
            Error::Config(format!(
                "NativeMtpState layer_states slice {start}..{end} out of bounds"
            ))
        })?;
        let snaps = self.kda_snapshots.get_mut(start..end).ok_or_else(|| {
            Error::Config(format!(
                "NativeMtpState kda_snapshots slice {start}..{end} out of bounds"
            ))
        })?;
        Ok((states, snaps, &mut self.scratch))
    }

    pub(crate) fn snapshot_sub_layer_lengths(&self) -> Vec<usize> {
        self.layer_states
            .iter()
            .zip(self.kda_snapshots.iter())
            .map(|(ls, snaps)| match ls {
                LayerState::Gqa(cache) => cache.len(),
                LayerState::Mla(cache) => cache.len(),
                LayerState::Kda { .. } | LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {
                    snaps.len()
                }
            })
            .collect()
    }

    pub(crate) fn restore_sub_layer_lengths(&mut self, saved_lens: &[usize]) -> Result<()> {
        for ((state, snaps), &target_len) in self
            .layer_states
            .iter_mut()
            .zip(self.kda_snapshots.iter_mut())
            .zip(saved_lens.iter())
        {
            truncate_single_mtp_layer_state(state, snaps, target_len)?;
        }
        Ok(())
    }

    pub(crate) fn take_pending_chain(&mut self, mod_idx: usize) -> Option<Vec<f32>> {
        self.pending_chain_hidden
            .get_mut(mod_idx)
            .and_then(Option::take)
    }

    pub(crate) fn clone_pending_chain(&self, mod_idx: usize) -> Option<Vec<f32>> {
        self.pending_chain_hidden
            .get(mod_idx)
            .and_then(Clone::clone)
    }

    pub(crate) fn store_pending_chain_from_cur(&mut self, mod_idx: usize) {
        if let Some(slot) = self.pending_chain_hidden.get_mut(mod_idx) {
            let src = &self.scratch.h_cur;
            let buf = slot.get_or_insert_with(|| Vec::with_capacity(src.len()));
            buf.clear();
            buf.extend_from_slice(src);
        }
    }
}

fn truncate_single_mtp_layer_state(
    state: &mut LayerState,
    snaps: &mut BTreeMap<usize, KdaSpeculativeStepSnapshot>,
    target_len: usize,
) -> Result<()> {
    match state {
        LayerState::Gqa(cache) => {
            if target_len < cache.len() {
                cache.truncate_to(target_len)?;
            }
            Ok(())
        }
        LayerState::Mla(cache) => {
            if target_len < cache.len() {
                cache.truncate_to(target_len)?;
            }
            Ok(())
        }
        LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } => {
            if target_len == 0 {
                conv_q.reset();
                conv_k.reset();
                conv_v.reset();
                ssm.reset();
                snaps.clear();
                return Ok(());
            }
            if target_len >= snaps.len() {
                return Ok(());
            }
            let snap_key = target_len.saturating_sub(1);
            let Some(snap) = snaps.get(&snap_key) else {
                return Err(Error::InvalidArgument(format!(
                    "MTP KDA layer missing rollback snapshot at position {snap_key}"
                )));
            };
            snap.restore_into(conv_q, conv_k, conv_v, ssm);
            snaps.split_off(&target_len);
            Ok(())
        }
        LayerState::Mamba2(_) | LayerState::Rwkv7(_) => {
            if target_len == 0 {
                state.reset();
                snaps.clear();
                Ok(())
            } else {
                Err(Error::InvalidArgument(format!(
                    "MTP recurrent layer cannot truncate to non-zero position {target_len}"
                )))
            }
        }
    }
}

fn layer_state_host_bytes(state: &LayerState) -> usize {
    match state {
        LayerState::Gqa(cache) => cache.host_bytes(),
        LayerState::Mla(cache) => cache.host_bytes(),
        LayerState::Kda {
            conv_q,
            conv_k,
            conv_v,
            ssm,
        } => (conv_q.buffer.capacity()
            + conv_k.buffer.capacity()
            + conv_v.buffer.capacity()
            + ssm.state.capacity())
        .saturating_mul(size_of::<f32>()),
        LayerState::Mamba2(_) | LayerState::Rwkv7(_) => 0,
    }
}
