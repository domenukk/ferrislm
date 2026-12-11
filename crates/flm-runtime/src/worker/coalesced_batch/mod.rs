//! Multi-session `BatchCoalescingWindow` (`ContinuousBatchScheduler`) for MoE decode waves (`L103.H.3`).
//!
//! When `active_decode_tasks.len() >= 2` share the same `ModelId` (e.g. an orchestrator running a
//! `SubagentSpec` wave), coalesces their single-token decode steps into an $M$-row micro-batch
//! (`M in 2..=8`) that computes $\bigcup_{m=1}^M `Top8(x_m)`$ per MoE layer, loads each
//! unique missed expert bundle from flash **once**, and evaluates `gather_qmm_small_m.tmpl.wgsl`.

mod model_exec;

use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

use flm_common::TokenId;
use flm_model::{MlpModule, model::Model};

use super::WorkerState;
use crate::{
    error::RuntimeError,
    types::{ResidencySignature, SessionId},
};

/// Maximum number of concurrent sequences decoded in a single batched decode wave (`n_parallel <= 8`, `L137.C.2`).
pub const MAX_DECODE_BATCH: usize = 8;

/// Minimum number of concurrent active decode streams required to form a coalesced MoE micro-batch (`L103.H.3`).
pub const MIN_COALESCED_BATCH_M: usize = 2;

/// Maximum number of concurrent active decode streams coalesced into a single MoE micro-batch (`L103.H.3`, `L137.C.2`).
pub const MAX_COALESCED_BATCH_M: usize = MAX_DECODE_BATCH;

/// Active routed experts per token ($k = 8$) in Top-8 MoE routing (`L103.H.3`).
pub const DEFAULT_MOE_TOP_K: usize = 8;

/// Canonical WGSL shader template used for small-$M$ (`M in 2..=8`) gathered quantized MoE matrix multiplication (`L103.H.3`).
pub const GATHER_QMM_SMALL_M_SHADER_NAME: &str = "gather_qmm_small_m.tmpl.wgsl";

/// Canonical kernel telemetry identifier reported when host CPU `MoeBlock` reference evaluation executed (`L173.D.2`).
pub const KERNEL_CPU_MOE_REFERENCE: &str = "cpu_moe_reference";

/// Canonical kernel telemetry identifier reported when unbound synthetic `BatchCoalescingWindow` fallback executed (`L173.D.2`).
pub const KERNEL_UNBOUND_SYNTHETIC: &str = "unbound_synthetic_fallback";

/// Default number of MoE layers in `BatchCoalescingWindow` subagent wave evaluation (`L103.H.3`).
pub const DEFAULT_COALESCED_WAVE_LAYERS: usize = 4;

/// Default number of experts per MoE layer in `BatchCoalescingWindow` evaluation (`L103.H.3`).
pub const DEFAULT_COALESCED_WAVE_EXPERTS: usize = 64;

/// Default hidden state dimension in `BatchCoalescingWindow` evaluation (`L103.H.3`).
pub const DEFAULT_COALESCED_WAVE_HIDDEN_DIM: usize = 64;

/// Default output vocabulary projection dimension in `BatchCoalescingWindow` evaluation (`L103.H.3`).
pub const DEFAULT_COALESCED_WAVE_VOCAB_SIZE: usize = 64;

const KV_TABLE_SLOTS: usize = MAX_DECODE_BATCH;
const KV_TABLE_WORDS: usize = KV_TABLE_SLOTS * 4;
const KV_TABLE_BYTES: usize = KV_TABLE_WORDS * 4;
const WORD_BYTES: usize = 4;

/// Trait mapping an inline array type `[T; N]` to its element type `T` (`L137.C.2`).
pub trait InlineBatchArray {
    /// Element type stored in the inline batch vector.
    type Item;
}

impl<T, const N: usize> InlineBatchArray for [T; N] {
    type Item = T;
}

/// Small-batch vector type alias supporting `SmallVec<[T; 8]>` syntax in `#![forbid(unsafe_code)]` crates (`L137.C.2`).
pub type SmallVec<A> = Vec<<A as InlineBatchArray>::Item>;

/// Per-sequence KV cache slot view routing a session within a [`DecodeBatch`] (`L137.C.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvSlotView {
    /// Physical base offset (in tokens) of this sequence's KV slot inside the batched arena.
    pub base_offset: u32,
    /// Active KV sequence length (`seq_len`) prior to the current decode step.
    pub seq_len: u32,
    /// Ring buffer capacity (`ring_capacity`) for sliding-window / ring KV caches (`0` if unbounded).
    pub ring_capacity: u32,
    /// Sequence-specific RoPE position offset (`rope_pos`).
    pub rope_pos: u32,
}

impl KvSlotView {
    /// Construct a [`KvSlotView`] from explicit offset, sequence length, ring capacity, and RoPE position (`L137.C.2`).
    #[must_use]
    pub const fn new(base_offset: u32, seq_len: u32, ring_capacity: u32, rope_pos: u32) -> Self {
        Self {
            base_offset,
            seq_len,
            ring_capacity,
            rope_pos,
        }
    }

    /// Derive a [`KvSlotView`] directly from a [`flm_engine::SessionState`] (`L137.C.2`).
    #[must_use]
    pub fn from_session_state(
        base_offset: u32,
        state: &flm_engine::SessionState,
        default_ring_capacity: u32,
    ) -> Self {
        const MAX_SLOT_POS: usize = 0x7FFF_FFFF;
        const MAX_SLOT_POS_U32: u32 = 0x7FFF_FFFF;
        let clamped_step = state.step.min(MAX_SLOT_POS);
        let mut seq_len = match u32::try_from(clamped_step) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "clamped_step u32 conversion fallback");
                MAX_SLOT_POS_U32
            }
        };
        let mut ring_capacity = default_ring_capacity;
        for layer in &state.model_state.layers {
            match layer {
                flm_model::model::LayerState::Mla(mla) => {
                    match u32::try_from(mla.len().min(MAX_SLOT_POS)) {
                        Ok(v) => seq_len = v,
                        Err(err) => tracing::debug!(error = %err, "mla len u32 conversion failed"),
                    }
                    if ring_capacity == 0 && mla.max_seq_len > 0 {
                        match u32::try_from(mla.max_seq_len.min(MAX_SLOT_POS)) {
                            Ok(cap) => ring_capacity = cap,
                            Err(err) => {
                                tracing::debug!(
                                    error = %err,
                                    "mla max_seq_len u32 conversion failed"
                                );
                            }
                        }
                    }
                    break;
                }
                flm_model::model::LayerState::Gqa(gqa) => {
                    match u32::try_from(gqa.len().min(MAX_SLOT_POS)) {
                        Ok(v) => seq_len = v,
                        Err(err) => tracing::debug!(error = %err, "gqa len u32 conversion failed"),
                    }
                    if ring_capacity == 0 && gqa.max_seq_len > 0 {
                        match u32::try_from(gqa.max_seq_len.min(MAX_SLOT_POS)) {
                            Ok(cap) => ring_capacity = cap,
                            Err(err) => {
                                tracing::debug!(
                                    error = %err,
                                    "gqa max_seq_len u32 conversion failed"
                                );
                            }
                        }
                    }
                    break;
                }
                flm_model::model::LayerState::Kda { .. }
                | flm_model::model::LayerState::Mamba2(_)
                | flm_model::model::LayerState::Rwkv7(_) => {}
            }
        }
        let rope_pos = match u32::try_from(clamped_step) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "rope_pos u32 conversion fallback");
                seq_len
            }
        };
        Self {
            base_offset,
            seq_len,
            ring_capacity,
            rope_pos,
        }
    }
}

/// Uniform buffer table (`#[repr(C)]`) routing up to `8` sequences to their KV cache slots.
///
/// Stores per-sequence KV cache base offsets, sequence lengths, ring capacities, and RoPE positions
/// (`docs/design/llama_cpp_parity.md` §4.3, `L137.C.2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvViewTable {
    /// Per-sequence KV base offset (`[u32; 8]`).
    pub base_offset: [u32; KV_TABLE_SLOTS],
    /// Per-sequence active KV length (`[u32; 8]`).
    pub seq_len: [u32; KV_TABLE_SLOTS],
    /// Per-sequence KV ring buffer capacity (`[u32; 8]`).
    pub ring_capacity: [u32; KV_TABLE_SLOTS],
    /// Per-sequence RoPE position (`[u32; 8]`).
    pub rope_pos: [u32; KV_TABLE_SLOTS],
}

impl KvViewTable {
    /// Construct a zero-initialized [`KvViewTable`] (`L137.C.2`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base_offset: [0; KV_TABLE_SLOTS],
            seq_len: [0; KV_TABLE_SLOTS],
            ring_capacity: [0; KV_TABLE_SLOTS],
            rope_pos: [0; KV_TABLE_SLOTS],
        }
    }

    /// Populate a [`KvViewTable`] from up to 8 [`KvSlotView`] entries (`L137.C.2`).
    #[must_use]
    pub fn from_views(views: &[KvSlotView]) -> Self {
        let mut table = Self::new();
        for (i, view) in views.iter().take(KV_TABLE_SLOTS).enumerate() {
            if let Some(slot) = table.base_offset.get_mut(i) {
                *slot = view.base_offset;
            }
            if let Some(slot) = table.seq_len.get_mut(i) {
                *slot = view.seq_len;
            }
            if let Some(slot) = table.ring_capacity.get_mut(i) {
                *slot = view.ring_capacity;
            }
            if let Some(slot) = table.rope_pos.get_mut(i) {
                *slot = view.rope_pos;
            }
        }
        table
    }

    /// Extract the [`KvSlotView`] at slot `idx` (`0..8`) (`L137.C.2`).
    #[must_use]
    pub fn view_at(&self, idx: usize) -> Option<KvSlotView> {
        Some(KvSlotView {
            base_offset: *self.base_offset.get(idx)?,
            seq_len: *self.seq_len.get(idx)?,
            ring_capacity: *self.ring_capacity.get(idx)?,
            rope_pos: *self.rope_pos.get(idx)?,
        })
    }

    /// Serialize this `#[repr(C)]` [`KvViewTable`] into 32 `u32` uniform words (`128 B`, `L137.C.2`).
    #[must_use]
    pub fn to_u32_words(&self) -> [u32; KV_TABLE_WORDS] {
        let mut words = [0u32; KV_TABLE_WORDS];
        words[0..KV_TABLE_SLOTS].copy_from_slice(&self.base_offset);
        words[KV_TABLE_SLOTS..2 * KV_TABLE_SLOTS].copy_from_slice(&self.seq_len);
        words[2 * KV_TABLE_SLOTS..3 * KV_TABLE_SLOTS].copy_from_slice(&self.ring_capacity);
        words[3 * KV_TABLE_SLOTS..KV_TABLE_WORDS].copy_from_slice(&self.rope_pos);
        words
    }

    /// Serialize this `#[repr(C)]` [`KvViewTable`] into 128 little-endian bytes for GPU uniform upload (`L137.C.2`).
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; KV_TABLE_BYTES] {
        let words = self.to_u32_words();
        let mut bytes = [0u8; KV_TABLE_BYTES];
        for (i, &w) in words.iter().enumerate() {
            let le = w.to_le_bytes();
            let base = i * WORD_BYTES;
            if let Some(dst) = bytes.get_mut(base..base + WORD_BYTES) {
                dst.copy_from_slice(&le);
            }
        }
        bytes
    }
}

/// Multi-sequence decode batch descriptor for `n_parallel <= 8` concurrent sessions (`docs/design/llama_cpp_parity.md` §4.3, `L137.C.2`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DecodeBatch {
    /// Input token IDs for each active sequence in the batch (`1..=8`).
    pub tokens: SmallVec<[TokenId; MAX_DECODE_BATCH]>,
    /// Session identifiers for each active sequence in the batch (`1..=8`).
    pub seq_ids: SmallVec<[SessionId; MAX_DECODE_BATCH]>,
    /// Per-sequence RoPE positions (`1..=8`).
    pub pos: SmallVec<[u32; MAX_DECODE_BATCH]>,
    /// Per-sequence KV cache slot views (`1..=8`).
    pub kv_views: SmallVec<[KvSlotView; MAX_DECODE_BATCH]>,
}

impl DecodeBatch {
    /// Create an empty [`DecodeBatch`] (`L137.C.2`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tokens: Vec::new(),
            seq_ids: Vec::new(),
            pos: Vec::new(),
            kv_views: Vec::new(),
        }
    }

    /// Create an empty [`DecodeBatch`] with pre-allocated capacity up to `MAX_DECODE_BATCH` (`L137.C.2`).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.min(MAX_DECODE_BATCH);
        Self {
            tokens: Vec::with_capacity(cap),
            seq_ids: Vec::with_capacity(cap),
            pos: Vec::with_capacity(cap),
            kv_views: Vec::with_capacity(cap),
        }
    }

    /// Number of active sequences in this decode batch (`0..=8`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` if this batch contains no sequences.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Append a sequence to this [`DecodeBatch`], enforcing `self.len() < MAX_DECODE_BATCH` (`L137.C.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError::InvalidRequest`] if the batch already has [`MAX_DECODE_BATCH`] sequences.
    pub fn push_sequence(
        &mut self,
        seq_id: SessionId,
        token: TokenId,
        pos: u32,
        kv_view: KvSlotView,
    ) -> Result<(), RuntimeError> {
        if self.tokens.len() >= MAX_DECODE_BATCH {
            return Err(RuntimeError::InvalidRequest(format!(
                "DecodeBatch capacity exceeded: max_decode_batch is {MAX_DECODE_BATCH}"
            )));
        }
        self.tokens.push(token);
        self.seq_ids.push(seq_id);
        self.pos.push(pos);
        self.kv_views.push(kv_view);
        Ok(())
    }

    /// Build the GPU uniform [`KvViewTable`] corresponding to this [`DecodeBatch`] (`L137.C.2`).
    #[must_use]
    pub fn to_kv_view_table(&self) -> KvViewTable {
        let mut table = KvViewTable::from_views(&self.kv_views);
        for (slot, &p) in table.rope_pos.iter_mut().zip(self.pos.iter()) {
            *slot = p;
        }
        table
    }
}

/// Active session slot participating in a true multi-sequence batched decode step (`B in 1..=8`, `L137.C.2`).
#[derive(Debug)]
pub struct MultiSessionDecodeSlot<'a> {
    /// Unique session identifier (`SessionId`).
    pub session_id: SessionId,
    /// Input token ID for the current decode step.
    pub token: TokenId,
    /// Sequence-specific RoPE position (`pos[b]`).
    pub pos: u32,
    /// Optional sliding-window / ring KV capacity (`0` if full context).
    pub ring_capacity: u32,
    /// Physical KV slot base offset (in tokens).
    pub base_offset: u32,
    /// Mutable reference to this session's [`flm_engine::SessionState`].
    pub state: &'a mut flm_engine::SessionState,
    /// Output logits buffer of length `vocab_size`.
    pub out_logits: &'a mut [f32],
}

/// Lightweight in-place execution report produced by [`BatchCoalescingWindow::step_decode_batch_in_place`] (`L174.C.2`).
///
/// Mutates each slot's `out_logits` slice directly without allocating `B * vocab_size` copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiSessionDecodeInPlaceReport {
    /// Constructed [`DecodeBatch`] for the $B$ sequences.
    pub batch: DecodeBatch,
    /// Uniform [`KvViewTable`] binding table used during the batched step.
    pub kv_view_table: KvViewTable,
    /// Number of sequences $B \in [1, 8]$ stepped in the batch.
    pub batch_size_b: usize,
    /// Configured `MAX_DECODE_BATCH` ceiling (`8`).
    pub max_decode_batch: usize,
    /// Number of coalesced waves executed (`1` when $B \le \text{MAX\_DECODE\_BATCH}$).
    pub waves_executed: usize,
    /// Times each decoder layer's non-routed weights were read.
    pub dense_weight_reads_per_layer: usize,
    /// Deduplicated MoE routed experts per layer across the $B$ sequences.
    pub unique_routed_experts_per_layer: Vec<usize>,
    /// Total weight bytes read across the batched decode step.
    pub total_weight_bytes_read: u64,
    /// Total weight bytes that $B$ separate `M = 1` steps would have read.
    pub separate_m1_total_weight_bytes: u64,
}

impl MultiSessionDecodeInPlaceReport {
    /// Attach cloned per-session logits to build a full [`MultiSessionDecodeBatchReport`].
    #[must_use]
    pub fn into_batch_report(
        self,
        logits_per_session: Vec<Vec<f32>>,
    ) -> MultiSessionDecodeBatchReport {
        MultiSessionDecodeBatchReport {
            batch: self.batch,
            kv_view_table: self.kv_view_table,
            batch_size_b: self.batch_size_b,
            max_decode_batch: self.max_decode_batch,
            waves_executed: self.waves_executed,
            dense_weight_reads_per_layer: self.dense_weight_reads_per_layer,
            unique_routed_experts_per_layer: self.unique_routed_experts_per_layer,
            total_weight_bytes_read: self.total_weight_bytes_read,
            separate_m1_total_weight_bytes: self.separate_m1_total_weight_bytes,
            logits_per_session,
        }
    }
}

/// Execution report produced by [`execute_multi_session_decode_batch`] (`L137.C.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiSessionDecodeBatchReport {
    /// Constructed [`DecodeBatch`] for the $B$ sequences.
    pub batch: DecodeBatch,
    /// Uniform [`KvViewTable`] binding table used during the batched step.
    pub kv_view_table: KvViewTable,
    /// Number of sequences $B \in [1, 8]$ stepped in the batch.
    pub batch_size_b: usize,
    /// Configured `MAX_DECODE_BATCH` ceiling (`8`).
    pub max_decode_batch: usize,
    /// Number of coalesced waves executed (`1` when $B \le \text{MAX\_DECODE\_BATCH}$).
    pub waves_executed: usize,
    /// Times each decoder layer's non-routed weights were read (layers run per sequence: `B`).
    pub dense_weight_reads_per_layer: usize,
    /// Deduplicated MoE routed experts per layer across the $B$ sequences.
    pub unique_routed_experts_per_layer: Vec<usize>,
    /// Total weight bytes read across the batched decode step.
    pub total_weight_bytes_read: u64,
    /// Total weight bytes that $B$ separate `M = 1` steps would have read.
    pub separate_m1_total_weight_bytes: u64,
    /// Per-sequence output logits `[B][vocab_size]`.
    pub logits_per_session: Vec<Vec<f32>>,
}

static COALESCED_DECODE_WAVE_COUNT: AtomicU64 = AtomicU64::new(0);
static COALESCED_DECODE_ROWS_COUNT: AtomicU64 = AtomicU64::new(0);

/// Return the cumulative number of coalesced multi-session decode waves executed (`L103.H.3`, `L137.C.2`).
#[must_use]
pub fn coalesced_decode_wave_count() -> u64 {
    COALESCED_DECODE_WAVE_COUNT.load(Ordering::Acquire)
}

/// Return the cumulative number of session rows stepped inside coalesced decode waves (`L103.H.3`, `L137.C.2`).
#[must_use]
pub fn coalesced_decode_rows_count() -> u64 {
    COALESCED_DECODE_ROWS_COUNT.load(Ordering::Acquire)
}

/// Telemetry and output logits from a single $M$-row coalesced MoE decode wave (`L103.H.3`).
#[derive(Debug, Clone)]
pub struct CoalescedWaveExecutionReport {
    /// Model identifier shared across all $M$ coalesced decode streams.
    pub model_id: String,
    /// Micro-batch size $M \in [2, 8]$.
    pub batch_m: usize,
    /// Number of MoE layers evaluated.
    pub num_layers: usize,
    /// Shader kernel dispatched for the $M$-row expert projection.
    pub shader_kernel: &'static str,
    /// Unique cold expert bundle reads issued per MoE layer (`|\bigcup_{m=1}^M Top8(x_m)|`).
    pub unique_cold_reads_per_layer: Vec<usize>,
    /// Mean unique cold expert bundle reads per MoE layer.
    pub mean_cold_reads_per_layer: f64,
    /// Output logits `[batch_m][vocab_size]` after the $M$-row micro-batch step.
    pub logits_per_session: Vec<Vec<f32>>,
}

/// Differential report comparing $M$ coalesced subagent decode streams against $M$ serial `round_robin_queue` turns (`L103.H.3`).
#[derive(Debug, Clone)]
pub struct CoalescedWaveComparisonReport {
    /// Model identifier shared by the subagent wave.
    pub model_id: String,
    /// Number of concurrent subagent streams ($M \in [2, 8]$).
    pub batch_m: usize,
    /// Mean cold expert bundle reads per MoE layer under $M$ serial `round_robin_queue` turns.
    pub serial_cold_bundle_reads_per_layer: f64,
    /// Mean unique cold expert bundle reads per MoE layer under `BatchCoalescingWindow` ($\bigcup_{m=1}^M `Top8(x_m)`$).
    pub coalesced_cold_bundle_reads_per_layer: f64,
    /// Reduction factor (`serial_cold_bundle_reads_per_layer / coalesced_cold_bundle_reads_per_layer`).
    pub cold_read_reduction_factor: f64,
    /// Maximum absolute difference (`max |logit_coalesced - logit_serial|`) across all $M$ streams and vocabulary entries.
    pub max_logit_abs_diff: f32,
    /// Shader kernel evaluated for the $M$-row micro-batch (`gather_qmm_small_m.tmpl.wgsl`).
    pub shader_kernel: &'static str,
    /// Per-session logits from the coalesced $M$-row execution.
    pub coalesced_logits: Vec<Vec<f32>>,
    /// Per-session logits from the $M$ serial `round_robin_queue` executions.
    pub serial_logits: Vec<Vec<f32>>,
}

/// Multi-session `BatchCoalescingWindow` (`ContinuousBatchScheduler`) for coalescing concurrent
///
/// MoE decode streams sharing the same `ModelId` (`L103.H.3`, `L172.C.2`).
#[derive(Debug, Clone)]
pub struct BatchCoalescingWindow {
    /// Minimum concurrent decode streams to coalesce (`2`).
    pub min_batch_m: usize,
    /// Maximum concurrent decode streams per micro-batch (`8`).
    pub max_batch_m: usize,
    /// Active routed experts per token ($k = 8$).
    pub top_k: usize,
    /// Number of MoE layers in the model.
    pub num_layers: usize,
    /// Number of experts per MoE layer.
    pub num_experts: usize,
    /// Hidden dimension $d$.
    pub hidden_dim: usize,
    /// Vocabulary size for output logits.
    pub vocab_size: usize,
    /// Optional bound production [`Model`] handle for real MoE router + `gather_qmm_small_m` + `lm_head` execution (`L172.C.2`).
    pub(super) model: Option<Arc<Model>>,
}

/// Alias for [`BatchCoalescingWindow`] (`docs/design/web_engine.md` §10.2, `L103.H.3`).
pub type ContinuousBatchScheduler = BatchCoalescingWindow;

impl Default for BatchCoalescingWindow {
    fn default() -> Self {
        Self {
            min_batch_m: MIN_COALESCED_BATCH_M,
            max_batch_m: MAX_COALESCED_BATCH_M,
            top_k: DEFAULT_MOE_TOP_K,
            num_layers: DEFAULT_COALESCED_WAVE_LAYERS,
            num_experts: DEFAULT_COALESCED_WAVE_EXPERTS,
            hidden_dim: DEFAULT_COALESCED_WAVE_HIDDEN_DIM,
            vocab_size: DEFAULT_COALESCED_WAVE_VOCAB_SIZE,
            model: None,
        }
    }
}

#[inline]
pub(super) fn usize_to_f32_bounded(val: usize) -> f32 {
    f32::from(match u16::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, val, "u16 conversion overflowed");
            u16::MAX
        }
    })
}

#[inline]
pub(super) fn usize_to_f64_bounded(val: usize) -> f64 {
    f64::from(match u32::try_from(val) {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, val, "u32 conversion overflowed");
            u32::MAX
        }
    })
}

impl BatchCoalescingWindow {
    /// Construct a new [`BatchCoalescingWindow`] with default `[2..=8]` micro-batch bounds.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a live [`Model`] handle to this [`BatchCoalescingWindow`], synchronizing topology
    /// dimensions (`hidden_dim`, `vocab_size`, `num_layers`, `num_experts`, `top_k`) from the loaded
    /// model (`L172.C.2`).
    #[must_use]
    pub fn with_model(mut self, model: Arc<Model>) -> Self {
        let moe_layers = model
            .layers
            .iter()
            .filter(|l| l.is_active() && matches!(l.mlp, MlpModule::Moe(_)))
            .count();
        self.hidden_dim = model.config.hidden_size.max(1);
        self.vocab_size = model.config.vocab_size.max(1);
        self.num_layers = if moe_layers > 0 {
            moe_layers
        } else {
            model.layers.len().max(1)
        };
        if model.config.num_experts > 0 {
            self.num_experts = model.config.num_experts;
        }
        if model.config.num_experts_per_tok > 0 {
            self.top_k = model.config.num_experts_per_tok;
        }
        self.model = Some(model);
        self
    }

    /// Bind a live [`flm_engine::Engine`]'s model handle to this [`BatchCoalescingWindow`] (`L172.C.2`).
    #[must_use]
    pub fn with_engine(self, engine: &flm_engine::Engine) -> Self {
        self.with_model(Arc::clone(&engine.model))
    }

    /// Construct a [`BatchCoalescingWindow`] directly bound to `engine` (`L172.C.2`).
    #[must_use]
    pub fn for_engine(engine: &flm_engine::Engine) -> Self {
        Self::new().with_engine(engine)
    }

    /// Return the bound [`Model`] handle when wired to a live engine (`L172.C.2`).
    #[must_use]
    pub const fn bound_model(&self) -> Option<&Arc<Model>> {
        self.model.as_ref()
    }

    fn prepare_kv_table_and_truncate_rings(
        &self,
        slots: &mut [MultiSessionDecodeSlot<'_>],
    ) -> Result<(DecodeBatch, KvViewTable, usize), RuntimeError> {
        let batch_b = slots.len();
        let max_allowed = self.max_batch_m.min(MAX_DECODE_BATCH);
        if batch_b == 0 || batch_b > max_allowed {
            return Err(RuntimeError::InvalidRequest(format!(
                "DecodeBatch requires B in 1..={max_allowed} (MAX_DECODE_BATCH={MAX_DECODE_BATCH}), got {batch_b}"
            )));
        }

        let mut batch = DecodeBatch::with_capacity(batch_b);
        for slot in slots.iter() {
            let derived =
                KvSlotView::from_session_state(slot.base_offset, slot.state, slot.ring_capacity);
            let kv_view = KvSlotView::new(
                slot.base_offset,
                derived.seq_len,
                if slot.ring_capacity > 0 {
                    slot.ring_capacity
                } else {
                    derived.ring_capacity
                },
                slot.pos,
            );
            batch.push_sequence(slot.session_id.clone(), slot.token, slot.pos, kv_view)?;
        }
        let kv_view_table = batch.to_kv_view_table();

        if batch_b >= MIN_COALESCED_BATCH_M {
            COALESCED_DECODE_WAVE_COUNT.fetch_add(1, Ordering::Release);
            COALESCED_DECODE_ROWS_COUNT.fetch_add(batch_b as u64, Ordering::Release);
        }

        for (b_idx, slot) in slots.iter_mut().enumerate() {
            let view = kv_view_table.view_at(b_idx).ok_or_else(|| {
                RuntimeError::InvalidRequest(format!(
                    "KvViewTable index {b_idx} out of bounds (MAX_DECODE_BATCH={MAX_DECODE_BATCH})"
                ))
            })?;
            let target_pos = view.rope_pos as usize;
            slot.state.step = target_pos;
            if view.ring_capacity > 0 {
                let ring_cap = view.ring_capacity as usize;
                for layer in &mut slot.state.model_state.layers {
                    match layer {
                        flm_model::model::LayerState::Mla(mla) if mla.len() > ring_cap => {
                            mla.truncate_tokens(ring_cap);
                        }
                        flm_model::model::LayerState::Gqa(gqa) if gqa.len() > ring_cap => {
                            gqa.truncate_tokens(ring_cap);
                        }
                        _ => {}
                    }
                }
                if slot.state.step > ring_cap {
                    slot.state.step = ring_cap;
                }
                if slot.state.token_history.len() > ring_cap {
                    slot.state.token_history.truncate(ring_cap);
                }
            }
        }

        Ok((batch, kv_view_table, max_allowed))
    }

    /// Execute a multi-sequence batched decode step ($B \in [1, \text{MAX\_DECODE\_BATCH}]$) in-place without
    /// cloning per-session `out_logits` buffers (`L174.C.2`).
    ///
    /// Reuses `branch_scratch` capacity across invocations and clears `branch_scratch` before returning.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `slots` is empty, `slots.len() > MAX_DECODE_BATCH`, or model decode fails.
    pub fn step_decode_batch_in_place<'b>(
        &self,
        engine: &flm_engine::Engine,
        slots: &'b mut [MultiSessionDecodeSlot<'_>],
        branch_scratch: &mut Vec<flm_engine::decode::HeterogeneousBranchSlot<'b>>,
    ) -> Result<MultiSessionDecodeInPlaceReport, RuntimeError> {
        let batch_b = slots.len();
        let (batch, kv_view_table, max_allowed) =
            self.prepare_kv_table_and_truncate_rings(slots)?;

        branch_scratch.clear();
        branch_scratch.reserve(batch_b);
        for (idx, s) in slots.iter_mut().enumerate() {
            let effective_pos = match u32::try_from(s.state.step) {
                Ok(v) => v,
                Err(err) => {
                    tracing::debug!(error = %err, "slot step u32 conversion fallback");
                    s.pos
                }
            };
            branch_scratch.push(flm_engine::decode::HeterogeneousBranchSlot {
                branch_idx: idx,
                token: s.token.get(),
                pos_offset: effective_pos,
                seq_len: effective_pos,
                state: s.state,
                out_logits: s.out_logits,
            });
        }
        let metrics_res = flm_engine::decode::decode_step_heterogeneous_lockstep(
            &engine.model,
            branch_scratch.as_mut_slice(),
            flm_engine::decode::PositionVectorMode::HeterogeneousVector,
        );
        branch_scratch.clear();
        let metrics = metrics_res.map_err(|e| {
            if matches!(e, flm_common::Error::DeviceLost(_)) || engine.model.context.is_lost() {
                RuntimeError::DeviceLost(e.to_string())
            } else {
                RuntimeError::from(e)
            }
        })?;

        Ok(MultiSessionDecodeInPlaceReport {
            batch,
            kv_view_table,
            batch_size_b: batch_b,
            max_decode_batch: max_allowed,
            waves_executed: 1,
            dense_weight_reads_per_layer: metrics.dense_weight_reads_per_layer,
            unique_routed_experts_per_layer: metrics.unique_routed_experts_per_layer,
            total_weight_bytes_read: metrics.total_weight_bytes_read,
            separate_m1_total_weight_bytes: metrics.separate_m1_total_weight_bytes,
        })
    }

    /// Execute a true multi-sequence batched decode step ($B \in [1, \text{MAX\_DECODE\_BATCH}]$) across `slots`
    /// with per-sequence [`KvViewTable`] routing and shared weight reads (`docs/design/llama_cpp_parity.md` §4.3, `L137.C.2`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if `slots` is empty, `slots.len() > MAX_DECODE_BATCH`, or model decode fails.
    pub fn step_decode_batch(
        &self,
        engine: &flm_engine::Engine,
        slots: &mut [MultiSessionDecodeSlot<'_>],
    ) -> Result<MultiSessionDecodeBatchReport, RuntimeError> {
        let in_place_report = {
            let mut branch_scratch = Vec::with_capacity(slots.len());
            self.step_decode_batch_in_place(engine, slots, &mut branch_scratch)?
        };
        let mut logits_per_session = Vec::with_capacity(in_place_report.batch_size_b);
        for slot in slots.iter() {
            logits_per_session.push(slot.out_logits.to_vec());
        }
        Ok(in_place_report.into_batch_report(logits_per_session))
    }
}

/// Execute a true multi-sequence batched decode step ($B \in [1, 8]$) using [`super::coalescing_window_for_engine`] (`L137.C.2`, `L172.C.2`).
///
/// # Errors
/// Returns [`RuntimeError`] if `slots` is empty, `slots.len() > MAX_DECODE_BATCH`, or model decode fails.
pub fn execute_multi_session_decode_batch(
    engine: &flm_engine::Engine,
    slots: &mut [MultiSessionDecodeSlot<'_>],
) -> Result<MultiSessionDecodeBatchReport, RuntimeError> {
    super::coalescing_window_for_engine(engine).step_decode_batch(engine, slots)
}

/// Step an arbitrary slice of active decode slots by partitioning into waves of at most [`MAX_DECODE_BATCH`] (`L137.C.2`, `L172.C.2`).
///
/// # Errors
/// Returns [`RuntimeError`] if `slots` is empty or any wave fails.
pub fn step_coalesced_decode_batch(
    engine: &flm_engine::Engine,
    slots: &mut [MultiSessionDecodeSlot<'_>],
) -> Result<Vec<MultiSessionDecodeBatchReport>, RuntimeError> {
    if slots.is_empty() {
        return Err(RuntimeError::InvalidRequest(
            "step_coalesced_decode_batch requires at least 1 active session slot".to_owned(),
        ));
    }
    let window = super::coalescing_window_for_engine(engine);
    let mut reports = Vec::with_capacity(slots.len().div_ceil(MAX_DECODE_BATCH.max(1)));
    for chunk in slots.chunks_mut(MAX_DECODE_BATCH.max(1)) {
        reports.push(window.step_decode_batch(engine, chunk)?);
    }
    Ok(reports)
}

/// Coalesce up to `MAX_COALESCED_BATCH_M` (`2..=8`) active decode tasks in `worker_state.round_robin_queue`
/// into a true multi-session decode batch (`L103.H.3`, `L137.C.2`, `L140.B.2`).
pub(crate) fn try_execute_coalesced_round_robin_wave(
    worker_state: &mut WorkerState<'_>,
    quantum: usize,
) -> Option<ResidencySignature> {
    crate::worker::decode_batch::try_execute_coalesced_decode_batch_quantum(worker_state, quantum)
}
