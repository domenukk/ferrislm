//! `qwen4exp` / Strata Multi-Token Prediction (`MTP` / `blk.{L}.nextn.*` and native `mtp/`) head.
//!
//! Borrows trunk `token_embd.weight` and `output.weight` with `draftVocab = 65_536` auto-slicing
//! and exact causal rollback.

mod confidence;
mod loader;
mod native_dir;
#[cfg(not(target_arch = "wasm32"))]
mod native_experts;
mod step0_cache;

use std::sync::Arc;

use confidence::project_trunk_lm_head_prefix;
pub use confidence::{
    MtpConfidenceConfig, MtpConfidenceDecision, MtpConfidenceGate, MtpDraftOutcome,
    MtpDraftRequest, STRATA_MTP_MIN_CUM_PROB, STRATA_MTP_MIN_FIRST_STEP_PROB,
    STRATA_MTP_MIN_STEP_PROB, Top1Softmax, eval_top1_softmax,
};
use flm_common::{Error, Result};
use flm_quant::{
    q8_act::{BlockQ8_1, quantize_row_q8_1},
    strata::{
        STRATA_TYPE_BF16, StrataSharedInput, SwigluPairSpec, dot_bf16_row_f32, gemv_bf16_f32,
        gemv_swiglu_pair,
    },
};
#[cfg(not(target_arch = "wasm32"))]
use flm_safetensors::ByteSource as _;
use flm_simd::Q8_BLOCK_ELEMS;
use loader::QsaBookmarkShape;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use loader::init_opened_model_sidecars;
pub(crate) use loader::unregister_model_sidecars;
pub use loader::{QsaLayerBookmark, StrataRangeStateSnapshot};
use native_dir::project_trunk_lm_head_selected_rows;
pub use native_dir::{
    DraftVocabTable, NativeMtpCrumbLaw, NativeMtpFusionMode, NativeMtpLoadOptions,
    STRATA_MTP_DENSE_BIN, STRATA_MTP_DENSE_TXT, STRATA_MTP_DRAFT_VOCAB_BIN, STRATA_MTP_EXPERTS_BIN,
    STRATA_MTP_NATIVE_DIR,
};
#[cfg(not(target_arch = "wasm32"))]
use native_dir::{
    MtpNative2BitExperts, SplitFcFusionInputs, SplitFcFusionScratch,
    eval_native_2bit_routed_experts, run_split_fc_fusion,
};
use step0_cache::{CachedMtpStep0, MtpMixerSnapshot, MtpMixerState, MtpRollbackStore};

use super::{
    config::StrataGeometry,
    forward::StrataModel,
    layout::{HcTensorGroup, LayerBytes, LayerMixerLayout, TensorSpan},
    num::{sub, sub_mut, usize_to_f32},
    ops_gdn::{GdnLayerState, GdnScratch, GdnStepCtx, gdn_layer_step_with_arena},
    ops_hc_ple::{HcScratch, hc_read, hc_write, rms_norm_weighted_le, sigmoid_f32},
    ops_moe::{RouterTopKBuffers, router_topk_exact},
    ops_qsa::{QsaLayerCtx, QsaLayerState, QsaScratch, StrataRopeFreqs, qsa_layer_step},
    storage::{StreamStagingBuffers, dispatch_linear_gemv},
};
use crate::modules::mtp::{DEFAULT_MTP_DRAFT_VOCAB, update_draft_vocab_ema};

/// Companion sidecar filename prefix auto-discovered in a Strata pack directory (`mtp-*.gguf`).
pub const STRATA_MTP_SIDECAR_PREFIX: &str = "mtp-";
/// Companion sidecar filename extension (`mtp-*.gguf`).
pub const STRATA_MTP_SIDECAR_SUFFIX: &str = ".gguf";
/// Concatenation factor for `[enorm(embed(t_next)); hnorm(R_trunk[c])]` entering `nextn.eh_proj`.
pub(super) const EH_CONCAT_FACTOR: usize = 2;

/// Final readout collapsing the 4-stream MTP residual `R_mtp` (`[hc * D]`) into `[D]` before `output.weight`.
#[derive(Debug, Clone, Copy)]
pub enum StrataMtpHeadReadout {
    /// `qwen4exp` Hyper-Connection head mixer (`blk.{L}.nextn.hc_head_{norm,down,up}.weight`).
    HcMix(HcTensorGroup),
    /// Mean-pooled stream reduction followed by `blk.{L}.nextn.shared_head_norm.weight` (`[D]`).
    SharedNorm(TensorSpan),
}

#[derive(Debug, Clone, Copy)]
pub(super) struct MtpRoutedExperts {
    pub(super) router: TensorSpan,
    pub(super) gate_exps: TensorSpan,
    pub(super) up_exps: TensorSpan,
    pub(super) down_exps: TensorSpan,
    pub(super) n_expert: usize,
    pub(super) n_expert_used: usize,
    pub(super) expert_ff: usize,
    pub(super) gate_expert_bytes: usize,
    pub(super) up_expert_bytes: usize,
    pub(super) down_expert_bytes: usize,
}

#[derive(Debug, Clone)]
enum MtpWeightsBacking {
    Owned(Vec<u8>),
    #[cfg(not(target_arch = "wasm32"))]
    Mmap(Arc<flm_safetensors::MmapSource>),
}

impl MtpWeightsBacking {
    #[cfg_attr(
        target_arch = "wasm32",
        expect(
            clippy::missing_const_for_fn,
            clippy::unnecessary_wraps,
            reason = "Mmap variant returns fallible Result on native hosts and is cfg-gated off on wasm32"
        )
    )]
    fn as_slice(&self) -> Result<&[u8]> {
        match self {
            Self::Owned(buf) => Ok(buf.as_slice()),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Mmap(mapped) => {
                super::storage::require_mapped_bytes(mapped.as_ref(), "mtp dense")
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn byte_len(&self) -> usize {
        match self {
            Self::Owned(buf) => buf.len(),
            Self::Mmap(mapped) => mapped.as_slice().map_or(0, <[u8]>::len),
        }
    }

    #[cfg(target_arch = "wasm32")]
    const fn byte_len(&self) -> usize {
        match self {
            Self::Owned(buf) => buf.len(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum MtpEhFusion {
    ConcatEh {
        enorm: TensorSpan,
        hnorm: TensorSpan,
        eh_proj: TensorSpan,
    },
    #[cfg(not(target_arch = "wasm32"))]
    SplitFc {
        enorm: TensorSpan,
        hnorm: TensorSpan,
        fc_embedding: TensorSpan,
        fc_hidden: TensorSpan,
        mode: NativeMtpFusionMode,
    },
}

#[derive(Debug, Clone)]
enum MtpRoutedBackend {
    None,
    Gguf(MtpRoutedExperts),
    #[cfg(not(target_arch = "wasm32"))]
    Native2Bit(MtpNative2BitExperts),
}

impl MtpRoutedBackend {
    const fn expert_ff(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Gguf(r) => r.expert_ff,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native2Bit(r) => r.expert_ff,
        }
    }

    const fn n_expert(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Gguf(r) => r.n_expert,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native2Bit(r) => r.n_expert,
        }
    }

    const fn n_expert_used(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Gguf(r) => r.n_expert_used,
            #[cfg(not(target_arch = "wasm32"))]
            Self::Native2Bit(r) => r.n_expert_used,
        }
    }
}

#[derive(Debug, Clone)]
struct MtpFfnGroup {
    pub(super) routed: MtpRoutedBackend,
    pub(super) shared_gate_inp: TensorSpan,
    pub(super) shared_gate: TensorSpan,
    pub(super) shared_up: TensorSpan,
    pub(super) shared_down: TensorSpan,
    pub(super) shared_ff: usize,
}

/// Validated `qwen4exp` / Strata `blk.{block_count}.nextn.*` or native `mtp/`
/// Multi-Token Prediction head.
#[derive(Debug, Clone)]
pub struct StrataMtpHead {
    block_index: usize,
    weights: MtpWeightsBacking,
    fusion: MtpEhFusion,
    hc_attn: HcTensorGroup,
    mixer: LayerMixerLayout,
    hc_ffn: HcTensorGroup,
    ffn: MtpFfnGroup,
    head_readout: StrataMtpHeadReadout,
    rope: StrataRopeFreqs,
    draft_vocab: Option<Arc<DraftVocabTable>>,
}

/// Per-session causal state, bounded `O(1)` QSA bookmarks, scratch buffers, and `draftVocab = 65_536`
/// EMA tracker for [`StrataMtpHead`].
#[derive(Debug, Clone)]
pub struct StrataMtpState {
    mixer_state: MtpMixerState,
    qsa_shape: QsaBookmarkShape,
    rollback: MtpRollbackStore,
    committed_pos: usize,
    vocab_size: usize,
    draft_vocab: usize,
    draft_vocab_table: Option<Arc<DraftVocabTable>>,
    draft_vocab_miss_ema: f32,
    draft_vocab_sliced_active: bool,
    pending_boundary_token: Option<u32>,
    last_projected_rows: usize,
    emb: Vec<f32>,
    enorm_buf: Vec<f32>,
    hnorm_buf: Vec<f32>,
    eh_concat: Vec<f32>,
    eh_q8_1: Vec<BlockQ8_1>,
    r_mtp: Vec<f32>,
    r_chain: Vec<f32>,
    mixed: Vec<f32>,
    block_out: Vec<f32>,
    inject: Vec<f32>,
    hc_xn: Vec<f32>,
    hc_lo: Vec<f32>,
    hc_up: Vec<f32>,
    x_q8_1: Vec<BlockQ8_1>,
    mid_wide_q8_1: Vec<BlockQ8_1>,
    gdn_qkv: Vec<f32>,
    gdn_z: Vec<f32>,
    gdn_alpha: Vec<f32>,
    gdn_beta: Vec<f32>,
    gdn_y: Vec<f32>,
    qsa_q_full: Vec<f32>,
    qsa_qcur: Vec<f32>,
    qsa_kcur: Vec<f32>,
    qsa_vcur: Vec<f32>,
    qsa_idx_raw: Vec<f32>,
    qsa_q_idx: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    qsa_scored: Vec<(f32, u32)>,
    qsa_selected: Vec<u32>,
    qsa_attn_out: Vec<f32>,
    router_logits: Vec<f32>,
    router_probs: Vec<f32>,
    router_taken: Vec<u8>,
    top_ids: Vec<usize>,
    top_weights: Vec<f32>,
    ffn_mid: Vec<f32>,
    ffn_q8_1: Vec<BlockQ8_1>,
    exp_out: Vec<f32>,
    #[cfg(not(target_arch = "wasm32"))]
    native_2bit_scratch: native_dir::Native2BitExpertScratch,
    logits: Vec<f32>,
}

impl StrataMtpState {
    /// Allocates a fresh [`StrataMtpState`] sized for `head`, `geom`, and `context_len`.
    #[must_use]
    pub fn new(head: &StrataMtpHead, geom: &StrataGeometry, context_len: usize) -> Self {
        let h = geom.n_embd;
        let hcd = geom.hc_dim();
        let q_dim = geom.n_head * geom.head_dim;
        let kv_dim = geom.n_head_kv * geom.head_dim;
        let max_wide = geom.ssm_value_dim.max(q_dim);
        let max_ff = head.ffn.shared_ff.max(head.ffn.routed.expert_ff());
        let n_exp = head.ffn.routed.n_expert();
        let top_k = head.ffn.routed.n_expert_used();
        let mixer_state = match head.mixer {
            LayerMixerLayout::Gdn(_) => MtpMixerState::Gdn(GdnLayerState::new(geom)),
            LayerMixerLayout::Qsa(_) => MtpMixerState::Qsa(QsaLayerState::new(geom, context_len)),
        };
        let (draft_vocab, sliced, init_logits_len) = if let Some(ref tbl) = head.draft_vocab {
            let t1 = tbl.tier1_len();
            let tot = tbl.total_len();
            let is_sliced = t1 > 0 && t1 < tot;
            (t1, is_sliced, if is_sliced { t1 } else { tot })
        } else {
            let dv = DEFAULT_MTP_DRAFT_VOCAB;
            let is_sliced = dv > 0 && geom.n_vocab > dv;
            (dv, is_sliced, if is_sliced { dv } else { geom.n_vocab })
        };
        Self {
            mixer_state,
            qsa_shape: QsaBookmarkShape::from_geom(geom),
            rollback: MtpRollbackStore::default(),
            committed_pos: 0,
            vocab_size: geom.n_vocab,
            draft_vocab,
            draft_vocab_table: head.draft_vocab.clone(),
            draft_vocab_miss_ema: 0.0,
            draft_vocab_sliced_active: sliced,
            pending_boundary_token: None,
            last_projected_rows: 0,
            emb: vec![0.0; h],
            enorm_buf: vec![0.0; h],
            hnorm_buf: vec![0.0; h],
            eh_concat: vec![0.0; EH_CONCAT_FACTOR * h],
            eh_q8_1: vec![BlockQ8_1::zeroed(); (EH_CONCAT_FACTOR * h).div_euclid(Q8_BLOCK_ELEMS)],
            r_mtp: vec![0.0; hcd],
            r_chain: vec![0.0; hcd],
            mixed: vec![0.0; h],
            block_out: vec![0.0; h],
            inject: vec![0.0; geom.hc_count],
            hc_xn: vec![0.0; hcd],
            hc_lo: vec![0.0; geom.hc_low_rank],
            hc_up: vec![0.0; hcd],
            x_q8_1: vec![BlockQ8_1::zeroed(); h.div_euclid(Q8_BLOCK_ELEMS)],
            mid_wide_q8_1: vec![BlockQ8_1::zeroed(); max_wide.div_euclid(Q8_BLOCK_ELEMS)],
            gdn_qkv: vec![0.0; geom.ssm_conv_channels],
            gdn_z: vec![0.0; geom.ssm_value_dim],
            gdn_alpha: vec![0.0; geom.ssm_v_heads],
            gdn_beta: vec![0.0; geom.ssm_v_heads],
            gdn_y: vec![0.0; geom.ssm_value_dim],
            qsa_q_full: vec![0.0; 2 * q_dim],
            qsa_qcur: vec![0.0; q_dim],
            qsa_kcur: vec![0.0; kv_dim],
            qsa_vcur: vec![0.0; kv_dim],
            qsa_idx_raw: vec![0.0; geom.idx_key_dim],
            qsa_q_idx: vec![0.0; geom.idx_q_heads * geom.idx_key_dim],
            rope_cos: vec![0.0; geom.n_rot.div_euclid(2)],
            rope_sin: vec![0.0; geom.n_rot.div_euclid(2)],
            qsa_scored: Vec::new(),
            qsa_selected: Vec::new(),
            qsa_attn_out: vec![0.0; q_dim],
            router_logits: vec![0.0; n_exp],
            router_probs: vec![0.0; n_exp],
            router_taken: vec![0; n_exp],
            top_ids: vec![0; top_k],
            top_weights: vec![0.0; top_k],
            ffn_mid: vec![0.0; max_ff],
            ffn_q8_1: vec![BlockQ8_1::zeroed(); max_ff.div_euclid(Q8_BLOCK_ELEMS)],
            exp_out: vec![0.0; h],
            #[cfg(not(target_arch = "wasm32"))]
            native_2bit_scratch: native_dir::Native2BitExpertScratch::new(
                top_k,
                h,
                head.ffn.routed.expert_ff(),
            ),
            logits: vec![0.0; init_logits_len],
        }
    }

    /// Configures the sliced `draftVocab` limit (`0` forces full-vocabulary output projection).
    pub const fn set_draft_vocab(&mut self, draft_vocab: usize) {
        self.draft_vocab = draft_vocab;
        self.draft_vocab_miss_ema = 0.0;
        self.draft_vocab_sliced_active = draft_vocab > 0 && self.vocab_size > draft_vocab;
        self.pending_boundary_token = None;
    }

    /// Number of committed teacher-forced causal steps in this state.
    #[must_use]
    pub const fn committed_pos(&self) -> usize {
        self.committed_pos
    }

    /// Returns `true` when fast prefix-sliced `0..draft_vocab` head projection is active.
    #[must_use]
    pub const fn is_draft_vocab_sliced_active(&self) -> bool {
        self.draft_vocab_sliced_active
    }

    /// Current verified-token `draftVocab` miss-rate EMA.
    #[must_use]
    pub const fn draft_vocab_miss_ema(&self) -> f32 {
        self.draft_vocab_miss_ema
    }

    /// Output vocabulary rows evaluated on the most recent draft head projection.
    #[must_use]
    pub const fn last_projected_rows(&self) -> usize {
        self.last_projected_rows
    }

    /// Active vocabulary row count evaluated against trunk `output.weight`.
    #[must_use]
    pub fn active_vocab(&self) -> usize {
        if self.draft_vocab == 0 {
            return self.vocab_size;
        }
        if let Some(ref tbl) = self.draft_vocab_table {
            return if self.draft_vocab_sliced_active {
                tbl.tier1_len()
            } else {
                tbl.total_len()
            };
        }
        if self.draft_vocab_sliced_active && self.draft_vocab < self.vocab_size {
            self.draft_vocab
        } else {
            self.vocab_size
        }
    }

    /// Updates `draftVocab` miss EMA and hysteresis for a verified token.
    pub fn observe_verified_token(&mut self, token_id: u32) {
        if let Some(ref tbl) = self.draft_vocab_table {
            if self.draft_vocab == 0 {
                return;
            }
            let proxy_tok = tbl.proxy_token_for_ema(token_id);
            update_draft_vocab_ema(
                &mut self.draft_vocab_miss_ema,
                &mut self.draft_vocab_sliced_active,
                tbl.tier1_len(),
                tbl.total_len(),
                proxy_tok,
            );
            return;
        }
        update_draft_vocab_ema(
            &mut self.draft_vocab_miss_ema,
            &mut self.draft_vocab_sliced_active,
            self.draft_vocab,
            self.vocab_size,
            token_id,
        );
    }

    /// Observes a sampled round-boundary token immediately and prevents the matching next
    /// teacher-forced `commit_verified_step` from counting it a second time.
    pub fn observe_pending_verified_token(&mut self, token_id: u32) {
        self.observe_verified_token(token_id);
        self.pending_boundary_token = Some(token_id);
    }

    fn observe_committed_token(&mut self, token_id: u32) {
        if self.pending_boundary_token.take() == Some(token_id) {
            return;
        }
        self.observe_verified_token(token_id);
    }

    /// Prunes retained rollback snapshots strictly older than `min_pos`.
    pub fn prune_snapshots_before(&mut self, min_pos: usize) {
        self.rollback.prune_before(min_pos);
    }

    /// Number of retained rollback snapshots in the active speculative window.
    #[must_use]
    pub fn snapshot_count(&self) -> usize {
        self.rollback.snapshot_count()
    }

    /// Number of teacher-forced step-0 commits satisfied from [`StrataMtpHead::draft_tokens`] cache.
    #[must_use]
    pub const fn step0_cache_hits(&self) -> u64 {
        self.rollback.step0_cache_hits()
    }

    /// Resets causal mixer state, snapshots, and `draftVocab` EMA to position `0`.
    pub fn reset(&mut self) {
        self.mixer_state.reset();
        self.rollback.clear_window();
        self.committed_pos = 0;
        self.draft_vocab_miss_ema = 0.0;
        self.draft_vocab_sliced_active = self.draft_vocab > 0 && self.vocab_size > self.draft_vocab;
        self.pending_boundary_token = None;
        self.last_projected_rows = 0;
    }

    /// Rewinds committed MTP mixer state back to `target_pos`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `target_pos > committed_pos` or its snapshot expired.
    pub fn truncate_to(&mut self, target_pos: usize) -> Result<()> {
        if target_pos == 0 {
            self.reset();
            return Ok(());
        }
        if target_pos == self.committed_pos {
            return Ok(());
        }
        if target_pos > self.committed_pos {
            return Err(Error::InvalidArgument(format!(
                "StrataMtpState cannot truncate_to {target_pos} > committed_pos {}",
                self.committed_pos
            )));
        }
        self.rollback
            .restore_snapshot(target_pos, &mut self.mixer_state, self.qsa_shape)?;
        self.committed_pos = target_pos;
        self.pending_boundary_token = None;
        Ok(())
    }
}

impl StrataMtpHead {
    /// Block index (`geom.n_layers`) served by this MTP predictor.
    #[must_use]
    pub const fn block_index(&self) -> usize {
        self.block_index
    }

    /// Resident dense weight bytes of this MTP block (excluding borrowed trunk `token_embd` / `output`).
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.weights.byte_len()
    }

    /// Resident dense weight bytes of this MTP block (excluding borrowed trunk `token_embd` / `output`).
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.weights.byte_len()
    }

    /// Optional `draft_vocab.bin` Tier-1 / Tier-2 token ID table attached to this MTP head.
    #[must_use]
    pub fn draft_vocab_table(&self) -> Option<&DraftVocabTable> {
        self.draft_vocab.as_deref()
    }

    /// Final head readout variant (`HcMix` vs `SharedNorm`).
    #[must_use]
    pub const fn head_readout(&self) -> StrataMtpHeadReadout {
        self.head_readout
    }

    fn forward_hidden_step(
        &self,
        model: &StrataModel,
        staging: &mut StreamStagingBuffers,
        token_id: u32,
        prev_residual_hc: Option<&[f32]>,
        pos: usize,
        state: &mut StrataMtpState,
    ) -> Result<()> {
        let geom = &model.geom;
        let h = geom.n_embd;
        let hcd = geom.hc_dim();
        let prev_len = prev_residual_hc.map_or(state.r_chain.len(), <[f32]>::len);
        if prev_len != hcd {
            return Err(Error::InvalidShape(format!(
                "StrataMtpHead expected prev_residual_hc len {hcd}, got {prev_len}"
            )));
        }
        let dense_slice = self.weights.as_slice()?;
        let buf = LayerBytes::resident(dense_slice);

        // 4-stream HC fusion (`ConcatEh` for GGUF sidecars or `SplitFc` for native `mtp/` dirs).
        model
            .backend
            .embed_token(&model.layout, geom, token_id, staging, &mut state.emb)?;
        let prev_hc = prev_residual_hc.unwrap_or(&state.r_chain);
        match self.fusion {
            MtpEhFusion::ConcatEh {
                enorm,
                hnorm,
                eh_proj,
            } => {
                rms_norm_weighted_le(
                    &state.emb,
                    enorm.slice(buf),
                    geom.rms_eps,
                    &mut state.enorm_buf,
                );
                sub_mut(&mut state.eh_concat, 0, h).copy_from_slice(&state.enorm_buf);
                let eh_w = eh_proj.slice(buf);
                let eh_need_q8 = eh_proj.ggml_type != STRATA_TYPE_BF16;
                for c in 0..geom.hc_count {
                    rms_norm_weighted_le(
                        sub(prev_hc, c * h, h),
                        hnorm.slice(buf),
                        geom.rms_eps,
                        &mut state.hnorm_buf,
                    );
                    sub_mut(&mut state.eh_concat, h, h).copy_from_slice(&state.hnorm_buf);
                    if eh_need_q8 {
                        quantize_row_q8_1(&state.eh_concat, &mut state.eh_q8_1);
                    }
                    dispatch_linear_gemv(
                        eh_proj.ggml_type,
                        eh_w,
                        EH_CONCAT_FACTOR * h,
                        h,
                        &state.eh_concat,
                        &state.eh_q8_1,
                        sub_mut(&mut state.r_mtp, c * h, h),
                    )?;
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            MtpEhFusion::SplitFc {
                enorm,
                hnorm,
                fc_embedding,
                fc_hidden,
                mode,
            } => {
                run_split_fc_fusion(
                    &SplitFcFusionInputs {
                        buf,
                        geom,
                        enorm,
                        hnorm,
                        fc_embedding,
                        fc_hidden,
                        mode,
                        emb: &state.emb,
                        prev_hc,
                    },
                    &mut SplitFcFusionScratch {
                        enorm_buf: &mut state.enorm_buf,
                        hnorm_all: &mut state.hc_xn,
                        e_proj: &mut state.hnorm_buf,
                        h_proj: &mut state.mixed,
                        x_q8_1: &mut state.x_q8_1,
                        r_mtp: &mut state.r_mtp,
                    },
                )?;
            }
        }

        hc_read(
            &state.r_mtp,
            &self.hc_attn,
            buf,
            geom,
            &mut HcScratch {
                xn: &mut state.hc_xn,
                lo: &mut state.hc_lo,
                up: &mut state.hc_up,
            },
            &mut state.mixed,
            Some(&mut state.inject),
        );
        self.run_mixer_step(buf, geom, pos, state)?;
        hc_write(&mut state.r_mtp, &state.block_out, &state.inject, geom);

        hc_read(
            &state.r_mtp,
            &self.hc_ffn,
            buf,
            geom,
            &mut HcScratch {
                xn: &mut state.hc_xn,
                lo: &mut state.hc_lo,
                up: &mut state.hc_up,
            },
            &mut state.mixed,
            Some(&mut state.inject),
        );
        self.run_ffn_step(buf, geom, state)?;
        hc_write(&mut state.r_mtp, &state.block_out, &state.inject, geom);
        Ok(())
    }

    fn run_mixer_step(
        &self,
        buf: LayerBytes<'_>,
        geom: &StrataGeometry,
        pos: usize,
        state: &mut StrataMtpState,
    ) -> Result<()> {
        let h = geom.n_embd;
        match (&self.mixer, &mut state.mixer_state) {
            (LayerMixerLayout::Gdn(gdn_w), MtpMixerState::Gdn(gdn_st)) => {
                let mut sc = GdnScratch {
                    x_q8_1: sub_mut(&mut state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
                    qkv: &mut state.gdn_qkv,
                    z: &mut state.gdn_z,
                    alpha: &mut state.gdn_alpha,
                    beta: &mut state.gdn_beta,
                    y: &mut state.gdn_y,
                    y_q8_1: sub_mut(
                        &mut state.mid_wide_q8_1,
                        0,
                        geom.ssm_value_dim.div_euclid(Q8_BLOCK_ELEMS),
                    ),
                };
                gdn_layer_step_with_arena(
                    &state.mixed,
                    GdnStepCtx {
                        gdn: gdn_w,
                        layer_buf: buf,
                        geom,
                    },
                    gdn_st,
                    (&mut sc, None),
                    &mut state.block_out,
                )
            }
            (LayerMixerLayout::Qsa(qsa_w), MtpMixerState::Qsa(qsa_st)) => {
                let q_dim = geom.n_head * geom.head_dim;
                qsa_layer_step(
                    &state.mixed,
                    pos,
                    QsaLayerCtx {
                        qsa: qsa_w,
                        layer_buf: buf,
                        geom,
                        rope: &self.rope,
                    },
                    qsa_st,
                    &mut QsaScratch {
                        x_q8_1: sub_mut(&mut state.x_q8_1, 0, h.div_euclid(Q8_BLOCK_ELEMS)),
                        q_full: &mut state.qsa_q_full,
                        qcur: &mut state.qsa_qcur,
                        kcur: &mut state.qsa_kcur,
                        vcur: &mut state.qsa_vcur,
                        idx_raw: &mut state.qsa_idx_raw,
                        q_idx: &mut state.qsa_q_idx,
                        cos: &mut state.rope_cos,
                        sin: &mut state.rope_sin,
                        scored_cells: &mut state.qsa_scored,
                        selected_ids: &mut state.qsa_selected,
                        attn_out: &mut state.qsa_attn_out,
                        attn_q8_1: sub_mut(
                            &mut state.mid_wide_q8_1,
                            0,
                            q_dim.div_euclid(Q8_BLOCK_ELEMS),
                        ),
                    },
                    &mut state.block_out,
                )
            }
            _ => Err(Error::Config(
                "StrataMtpHead mixer/state mismatch".to_owned(),
            )),
        }
    }

    fn run_ffn_step(
        &self,
        buf: LayerBytes<'_>,
        geom: &StrataGeometry,
        state: &mut StrataMtpState,
    ) -> Result<()> {
        let h = geom.n_embd;
        let h_bpr = h.div_euclid(Q8_BLOCK_ELEMS);
        quantize_row_q8_1(&state.mixed, sub_mut(&mut state.x_q8_1, 0, h_bpr));
        state.block_out.fill(0.0);

        match self.ffn.routed {
            MtpRoutedBackend::None => {}
            MtpRoutedBackend::Gguf(routed) => {
                gemv_bf16_f32(
                    routed.router.slice(buf),
                    h,
                    routed.n_expert,
                    &state.mixed,
                    sub_mut(&mut state.router_logits, 0, routed.n_expert),
                );
                router_topk_exact(
                    sub(&state.router_logits, 0, routed.n_expert),
                    routed.n_expert_used,
                    RouterTopKBuffers {
                        probs: sub_mut(&mut state.router_probs, 0, routed.n_expert),
                        taken: sub_mut(&mut state.router_taken, 0, routed.n_expert),
                        out_ids: sub_mut(&mut state.top_ids, 0, routed.n_expert_used),
                        out_weights: sub_mut(&mut state.top_weights, 0, routed.n_expert_used),
                    },
                );
                let (g_all, u_all, d_all) = (
                    routed.gate_exps.slice(buf),
                    routed.up_exps.slice(buf),
                    routed.down_exps.slice(buf),
                );
                let eff = routed.expert_ff;
                let eff_bpr = eff.div_euclid(Q8_BLOCK_ELEMS);
                for ki in 0..routed.n_expert_used {
                    let Some(&eid) = state.top_ids.get(ki) else {
                        continue;
                    };
                    let weight = state.top_weights.get(ki).copied().unwrap_or(0.0);
                    if eid >= routed.n_expert || weight == 0.0 {
                        continue;
                    }
                    eval_swiglu_ffn(
                        (
                            routed.gate_exps.ggml_type,
                            sub(
                                g_all,
                                eid * routed.gate_expert_bytes,
                                routed.gate_expert_bytes,
                            ),
                        ),
                        (
                            routed.up_exps.ggml_type,
                            sub(u_all, eid * routed.up_expert_bytes, routed.up_expert_bytes),
                        ),
                        (
                            routed.down_exps.ggml_type,
                            sub(
                                d_all,
                                eid * routed.down_expert_bytes,
                                routed.down_expert_bytes,
                            ),
                        ),
                        (h, eff),
                        (&state.mixed, sub(&state.x_q8_1, 0, h_bpr)),
                        (
                            sub_mut(&mut state.ffn_mid, 0, eff),
                            sub_mut(&mut state.ffn_q8_1, 0, eff_bpr),
                        ),
                        &mut state.exp_out,
                    )?;
                    for (dst, &ev) in state.block_out.iter_mut().zip(state.exp_out.iter()) {
                        *dst = ev.mul_add(weight, *dst);
                    }
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            MtpRoutedBackend::Native2Bit(ref routed) => {
                gemv_bf16_f32(
                    routed.router.slice(buf),
                    h,
                    routed.n_expert,
                    &state.mixed,
                    sub_mut(&mut state.router_logits, 0, routed.n_expert),
                );
                router_topk_exact(
                    sub(&state.router_logits, 0, routed.n_expert),
                    routed.n_expert_used,
                    RouterTopKBuffers {
                        probs: sub_mut(&mut state.router_probs, 0, routed.n_expert),
                        taken: sub_mut(&mut state.router_taken, 0, routed.n_expert),
                        out_ids: sub_mut(&mut state.top_ids, 0, routed.n_expert_used),
                        out_weights: sub_mut(&mut state.top_weights, 0, routed.n_expert_used),
                    },
                );
                // Native 2-bit MTP experts use unrenormalized softmax top-k probabilities.
                for (w_slot, &eid) in state
                    .top_weights
                    .iter_mut()
                    .zip(state.top_ids.iter())
                    .take(routed.n_expert_used)
                {
                    *w_slot = state.router_probs.get(eid).copied().unwrap_or(0.0);
                }
                eval_native_2bit_routed_experts(
                    routed,
                    sub(&state.x_q8_1, 0, h_bpr),
                    sub(&state.top_ids, 0, routed.n_expert_used),
                    sub(&state.top_weights, 0, routed.n_expert_used),
                    &mut state.native_2bit_scratch,
                    &mut state.block_out,
                )?;
            }
        }

        let sh_scale = sigmoid_f32(dot_bf16_row_f32(
            self.ffn.shared_gate_inp.slice(buf),
            &state.mixed,
        ));
        let sff = self.ffn.shared_ff;
        eval_swiglu_ffn(
            (
                self.ffn.shared_gate.ggml_type,
                self.ffn.shared_gate.slice(buf),
            ),
            (self.ffn.shared_up.ggml_type, self.ffn.shared_up.slice(buf)),
            (
                self.ffn.shared_down.ggml_type,
                self.ffn.shared_down.slice(buf),
            ),
            (h, sff),
            (&state.mixed, sub(&state.x_q8_1, 0, h_bpr)),
            (
                sub_mut(&mut state.ffn_mid, 0, sff),
                sub_mut(&mut state.ffn_q8_1, 0, sff.div_euclid(Q8_BLOCK_ELEMS)),
            ),
            &mut state.exp_out,
        )?;
        for (dst, &sv) in state.block_out.iter_mut().zip(state.exp_out.iter()) {
            *dst = sv.mul_add(sh_scale, *dst);
        }
        Ok(())
    }

    fn project_draft_token_with_prob(
        &self,
        model: &StrataModel,
        staging: &mut StreamStagingBuffers,
        state: &mut StrataMtpState,
    ) -> Result<(u32, Top1Softmax)> {
        let geom = &model.geom;
        let h = geom.n_embd;
        let dense_slice = self.weights.as_slice()?;
        let buf = LayerBytes::resident(dense_slice);
        match self.head_readout {
            StrataMtpHeadReadout::HcMix(ref hc_head) => hc_read(
                &state.r_mtp,
                hc_head,
                buf,
                geom,
                &mut HcScratch {
                    xn: &mut state.hc_xn,
                    lo: &mut state.hc_lo,
                    up: &mut state.hc_up,
                },
                &mut state.mixed,
                None,
            ),
            StrataMtpHeadReadout::SharedNorm(ref norm_span) => {
                let inv_hc = 1.0 / usize_to_f32(geom.hc_count);
                state.enorm_buf.fill(0.0);
                for c in 0..geom.hc_count {
                    for (acc, &rv) in state
                        .enorm_buf
                        .iter_mut()
                        .zip(sub(&state.r_mtp, c * h, h).iter())
                    {
                        *acc += rv;
                    }
                }
                for acc in &mut state.enorm_buf {
                    *acc *= inv_hc;
                }
                rms_norm_weighted_le(
                    &state.enorm_buf,
                    norm_span.slice(buf),
                    geom.rms_eps,
                    &mut state.mixed,
                );
            }
        }
        let h_bpr = h.div_euclid(Q8_BLOCK_ELEMS);
        quantize_row_q8_1(&state.mixed, sub_mut(&mut state.x_q8_1, 0, h_bpr));
        if let Some(ref tbl) = self.draft_vocab
            && state.draft_vocab > 0
        {
            let active_ids = tbl.active_ids(state.draft_vocab_sliced_active);
            let active_rows = active_ids.len();
            if state.logits.len() < active_rows {
                state.logits.resize(active_rows, 0.0);
            }
            project_trunk_lm_head_selected_rows(
                model,
                active_ids,
                &state.mixed,
                sub(&state.x_q8_1, 0, h_bpr),
                staging,
                sub_mut(&mut state.logits, 0, active_rows),
            )?;
            state.last_projected_rows = active_rows;
            let top1 = eval_top1_softmax(sub(&state.logits, 0, active_rows));
            let token_id = active_ids.get(top1.best_index).copied().ok_or_else(|| {
                Error::InvalidShape(format!(
                    "MTP draft_vocab argmax slot {} out of bounds for {active_rows} rows",
                    top1.best_index
                ))
            })?;
            return Ok((token_id, top1));
        }
        let active_rows = state.active_vocab();
        if state.logits.len() < active_rows {
            state.logits.resize(active_rows, 0.0);
        }
        project_trunk_lm_head_prefix(
            model,
            &state.mixed,
            sub(&state.x_q8_1, 0, h_bpr),
            staging,
            sub_mut(&mut state.logits, 0, active_rows),
        )?;
        state.last_projected_rows = active_rows;
        let top1 = eval_top1_softmax(sub(&state.logits, 0, active_rows));
        let token_id = u32::try_from(top1.best_index).map_err(|err| {
            Error::InvalidShape(format!(
                "MTP argmax token index {} overflowed u32: {err}",
                top1.best_index
            ))
        })?;
        Ok((token_id, top1))
    }

    /// Commits one verified teacher-forced transition `(next_token_id, prev_trunk_residual_hc)`.
    ///
    /// # Errors
    /// Propagates shape, embedding, or layer compute errors.
    pub fn commit_verified_step(
        &self,
        model: &StrataModel,
        staging: &mut StreamStagingBuffers,
        next_token_id: u32,
        prev_trunk_residual_hc: &[f32],
        state: &mut StrataMtpState,
    ) -> Result<()> {
        let pos = state.committed_pos;
        let cache_hit = state.rollback.try_apply_step0(
            pos,
            next_token_id,
            prev_trunk_residual_hc,
            &mut state.mixer_state,
            state.qsa_shape,
        );
        if !cache_hit {
            self.forward_hidden_step(
                model,
                staging,
                next_token_id,
                Some(prev_trunk_residual_hc),
                pos,
                state,
            )?;
        }
        let next_pos = pos.saturating_add(1);
        state.committed_pos = next_pos;
        state.rollback.record_snapshot(&state.mixer_state, next_pos);
        state.observe_committed_token(next_token_id);
        Ok(())
    }

    /// Greedily drafts up to `req.max_draft_tokens` continuation tokens in zero network hops with
    /// zero-extra-matmul softmax confidence early stopping, restoring `state`'s causal mixer state
    /// to `committed_pos` (`O(1)` via [`QsaLayerBookmark`] for QSA) while caching step `0`.
    ///
    /// # Errors
    /// Propagates shape, layer compute, or LM-head projection errors.
    pub fn draft_tokens_with_confidence(
        &self,
        model: &StrataModel,
        staging: &mut StreamStagingBuffers,
        req: MtpDraftRequest<'_>,
        state: &mut StrataMtpState,
    ) -> Result<MtpDraftOutcome> {
        if req.max_draft_tokens == 0 {
            return Ok(MtpDraftOutcome {
                tokens: Vec::new(),
                early_stopped: false,
                cumulative_prob: 1.0,
            });
        }
        let hcd = model.geom.hc_dim();
        if req.prev_trunk_residual_hc.len() != hcd {
            return Err(Error::InvalidShape(format!(
                "StrataMtpHead::draft_tokens_with_confidence expected residual len {hcd}, got {}",
                req.prev_trunk_residual_hc.len()
            )));
        }
        let base_pos = state.committed_pos;
        let saved_mixer = MtpMixerSnapshot::capture(&state.mixer_state, base_pos);
        state.r_chain.copy_from_slice(req.prev_trunk_residual_hc);
        let mut cur_tok = req.last_token;
        let mut drafts = Vec::with_capacity(req.max_draft_tokens);
        let mut step0_cache: Option<CachedMtpStep0> = None;
        let mut gate = MtpConfidenceGate::new(req.confidence);

        let res = (|| -> Result<()> {
            for step in 0..req.max_draft_tokens {
                let pos = base_pos.saturating_add(step);
                if pos >= model.fit_plan.context_len {
                    break;
                }
                self.forward_hidden_step(model, staging, cur_tok, None, pos, state)?;
                if step == 0 {
                    step0_cache = CachedMtpStep0::capture(
                        &state.mixer_state,
                        state.qsa_shape,
                        base_pos,
                        req.last_token,
                        req.prev_trunk_residual_hc,
                    );
                }
                let (tok, top1) = self.project_draft_token_with_prob(model, staging, state)?;
                if gate.evaluate_step(step, top1) == MtpConfidenceDecision::EarlyStop {
                    break;
                }
                std::mem::swap(&mut state.r_chain, &mut state.r_mtp);
                drafts.push(tok);
                cur_tok = tok;
            }
            Ok(())
        })();

        saved_mixer.restore_into(&mut state.mixer_state, state.qsa_shape);
        match res {
            Ok(()) => {
                state.rollback.set_cached_step0(step0_cache);
                Ok(MtpDraftOutcome {
                    tokens: drafts,
                    early_stopped: gate.early_stopped(),
                    cumulative_prob: gate.cumulative_prob(),
                })
            }
            Err(err) => {
                state.rollback.set_cached_step0(None);
                Err(err)
            }
        }
    }

    /// Greedily drafts up to `max_draft_tokens` continuation tokens in zero network hops without
    /// confidence early stopping, restoring `state`'s causal mixer state to `committed_pos`.
    ///
    /// # Errors
    /// Propagates shape, layer compute, or LM-head projection errors.
    pub fn draft_tokens(
        &self,
        model: &StrataModel,
        staging: &mut StreamStagingBuffers,
        last_token: u32,
        prev_trunk_residual_hc: &[f32],
        max_draft_tokens: usize,
        state: &mut StrataMtpState,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_with_confidence(
            model,
            staging,
            MtpDraftRequest {
                last_token,
                prev_trunk_residual_hc,
                max_draft_tokens,
                confidence: MtpConfidenceConfig::disabled(),
            },
            state,
        )
        .map(|outcome| outcome.tokens)
    }
}

fn eval_swiglu_ffn(
    gate: (u32, &[u8]),
    up: (u32, &[u8]),
    down: (u32, &[u8]),
    dims: (usize, usize),
    act: (&[f32], &[BlockQ8_1]),
    scratch: (&mut [f32], &mut [BlockQ8_1]),
    out: &mut [f32],
) -> Result<()> {
    let (in_dim, ff_dim) = dims;
    let (mid_buf, mid_q8) = scratch;
    gemv_swiglu_pair(
        StrataSharedInput {
            in_cols: in_dim,
            x_f32: act.0,
            x_bf16: None,
            x_q8_1: Some(act.1),
        },
        SwigluPairSpec {
            gate_type: gate.0,
            gate_weights: gate.1,
            up_type: up.0,
            up_weights: up.1,
            out_rows: ff_dim,
        },
        mid_buf,
    )?;
    if down.0 != STRATA_TYPE_BF16 {
        quantize_row_q8_1(mid_buf, mid_q8);
    }
    dispatch_linear_gemv(down.0, down.1, ff_dim, in_dim, mid_buf, mid_q8, out)
}
