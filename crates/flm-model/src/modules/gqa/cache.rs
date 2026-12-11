//! Key-Value cache for Grouped-Query Attention (GQA/MHA/MQA) with true packed
//! `F32`, `Bf16`, `Fp8E4m3`, `Q8_0`, and `Q4_0` storage (`L110.I.1`).

use std::sync::Arc;

use flm_common::{KvPrecision as CoreKvPrecision, spec::RopeStyle};
use flm_ops::{
    kernels::{
        kv_precision::{
            extend_packed_bf16_words, pack_kv_bf16_words, pack_kv_iq4_nl_words, pack_kv_q4_0_words,
            pack_kv_q8_0_words, unpack_kv_bf16_words, unpack_kv_iq4_nl_words, unpack_kv_q4_0_words,
            unpack_kv_q8_0_words,
        },
        rope::RopeLayout,
    },
    tensor::GpuTensor,
};
use flm_quant::{f32_to_fp8_e4m3, fp8_e4m3_to_f32};
use gpu_compute::TypedBuffer;

/// Packed 32-bit word storage buffer (`4 B` per word) for GQA KV cache tensors.
///
/// Holds `F32` elements or packed `Bf16` (`2` per word), `Fp8E4m3` (`4` per word),
/// `Q8_0` (`9` words per `32` elements), or `Q4_0` / `Iq4Nl` (`9` words per `64` elements).
pub type PackedKvStorage = Vec<f32>;

/// Alignment granularity (in tokens) for [`KvLayout::Ring`] physical capacity (`docs/design/llama_cpp_parity.md` §4.1).
pub const RING_CAPACITY_ALIGNMENT: usize = flm_common::plan::KV_RING_CAPACITY_ALIGNMENT;

const Q8_0_BLOCK_ELEMS: usize = 32;
const Q8_0_WORDS_PER_BLOCK: usize = 9;
const Q4_0_SUPERBLOCK_ELEMS: usize = 64;
const Q4_0_WORDS_PER_SUPERBLOCK: usize = 9;

/// Per-layer KV cache physical layout (`docs/design/llama_cpp_parity.md` §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvLayout {
    /// Full-context linear buffer (`capacity == 0` means dynamically sized to `max_seq_len`).
    Linear {
        /// Physical capacity in tokens (`0` = unbounded / dynamically sized).
        capacity: usize,
    },
    /// Fixed-capacity ring buffer for interleaved sliding-window attention (ISWA) layers.
    Ring {
        /// Sliding attention window size $W$ in tokens.
        window: usize,
        /// Extra micro-batch / speculative slack tokens beyond $W$.
        ubatch_slack: usize,
    },
}

impl Default for KvLayout {
    fn default() -> Self {
        Self::Linear { capacity: 0 }
    }
}

impl KvLayout {
    /// Compute the physical token capacity for a context bound `max_seq_len` (`docs/design/llama_cpp_parity.md` §4.1).
    #[must_use]
    pub const fn physical_capacity(self, max_seq_len: usize) -> usize {
        match self {
            Self::Linear { capacity } => {
                if max_seq_len == 0 || (capacity > 0 && capacity < max_seq_len) {
                    capacity
                } else {
                    max_seq_len
                }
            }
            Self::Ring {
                window,
                ubatch_slack,
            } => {
                let horizon = window.saturating_add(ubatch_slack);
                let bounded = if max_seq_len > 0 && max_seq_len < horizon {
                    max_seq_len
                } else {
                    horizon
                };
                if bounded == 0 {
                    0
                } else {
                    bounded.div_ceil(RING_CAPACITY_ALIGNMENT) * RING_CAPACITY_ALIGNMENT
                }
            }
        }
    }
}

/// Runtime KV allocation policy for SWA layers (`docs/design/llama_cpp_parity.md` §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvPolicy {
    /// When `true` (`--swa-full` equivalent), disables ring compaction and forces [`KvLayout::Linear`].
    SwaFull(bool),
}

impl Default for KvPolicy {
    fn default() -> Self {
        Self::SwaFull(false)
    }
}

/// Prefix-cache window metadata and trailing $W$-token payload for [`KvLayout::Ring`] layers (`docs/design/llama_cpp_parity.md` §4.1).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PrefixWindowMeta {
    /// Logical sequence index of the first token stored in `k_entries` / `v_entries`.
    pub window_start: usize,
    /// Total logical sequence length (`len`) when the prefix was captured.
    pub logical_len: usize,
    /// Sliding window size $W$ (`0` for linear caches).
    pub window: usize,
    /// Packed `K` words for the trailing `min(logical_len, window)` tokens in chronological order.
    pub k_entries: Vec<f32>,
    /// Packed `V` words for the trailing `min(logical_len, window)` tokens in chronological order.
    pub v_entries: Vec<f32>,
}

/// Snapshot of [`KvLayout::Ring`] slack slots before speculative draft verification (`docs/design/llama_cpp_parity.md` §4.1).
#[derive(Debug, Clone, PartialEq)]
pub struct RingSlackSnapshot {
    /// Logical sequence length (`len`) prior to appending speculative draft tokens.
    pub saved_len: usize,
    /// Physical ring capacity in tokens (`0` if linear).
    pub ring_capacity: usize,
    /// Saved `(slot_idx, k_words, v_words)` for the `draft_budget` ring slots that draft tokens may overwrite.
    pub overwritten_slots: Vec<(usize, Vec<f32>, Vec<f32>)>,
}

/// Extended KV cache precision format for [`GqaKvCache`] supporting sub-byte block quantization (`L110.I.1`, `L137.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GqaKvPrecision {
    /// 32-bit single-precision float (`4.0 B/elem`).
    #[default]
    F32,
    /// 16-bit brain floating point (`2.0 B/elem`).
    Bf16,
    /// 8-bit floating point E4M3 (`1.0 B/elem`).
    Fp8E4m3,
    /// 8-bit block-quantized format (`36 B` per `32` elements = `1.125 B/elem`).
    Q8_0,
    /// 4-bit symmetric block-quantized format (`18 B` per `32` elements = `0.5625 B/elem`).
    Q4_0,
    /// 4-bit non-linear `KVALUES_IQ4NL` block-quantized format (`18 B` per `32` elements = `0.5625 B/elem`).
    Iq4Nl,
    /// Orthogonal Walsh-Hadamard rotated 4-bit Gaussian Lloyd-Max (`9` `u32` words = `36 B` per `64` elements, `Track L197`).
    WhtKv4,
}

/// Tokens per pool task of [`GqaKvCache::unpack_kv_f32_parallel`].
const PARALLEL_UNPACK_TOKENS: usize = 16;

/// Number of tokens per sealed immutable `CoW` GQA KV page (`Rule CoW-1`, `L180.F`).
pub const GQA_PAGE_TOKENS: usize = 16;

/// Sealed immutable GQA KV page (`GQA_PAGE_TOKENS = 16` tokens stored as packed 32-bit words).
pub type GqaKvPage = [f32];

type SealedGqaPageSnapshot = (
    usize,
    Vec<Arc<GqaKvPage>>,
    Vec<Arc<GqaKvPage>>,
    Arc<Vec<f32>>,
    Arc<Vec<f32>>,
);

pub(super) type LazySealedGqaPages = std::sync::Mutex<Option<SealedGqaPageSnapshot>>;

/// Re-export [`GqaKvPrecision`] as `KvPrecision` for GQA cache callers.
pub use GqaKvPrecision as KvPrecision;

/// Forward-pass rotary geometry of the layer that produced a cache's keys.
#[derive(Debug, Clone, Copy)]
pub struct KeyRope<'a> {
    /// Rotary inverse frequencies (`rotary_dim / 2` entries).
    pub inv_freqs: &'a [f32],
    /// Coordinate pairing layout of the rotary lanes.
    pub layout: RopeLayout,
}

impl<'a> KeyRope<'a> {
    /// Geometry of a layer that rotates `inv_freqs` with the model-level `style` pairing.
    #[must_use]
    pub const fn for_style(inv_freqs: &'a [f32], style: RopeStyle) -> Self {
        let layout = match style {
            RopeStyle::Interleaved => RopeLayout::Interleaved,
            RopeStyle::Neox => RopeLayout::NeoX,
        };
        Self { inv_freqs, layout }
    }
}

impl KeyRope<'_> {
    /// Number of rotary lanes (`2 * inv_freqs.len()`).
    #[must_use]
    pub const fn rotary_dim(&self) -> usize {
        self.inv_freqs.len() * 2
    }
}

impl GqaKvPrecision {
    /// Exact number of 32-bit words (`4 B` each) required to store `num_elements` in this precision.
    #[must_use]
    pub const fn words_for_elements(self, num_elements: usize) -> usize {
        match self {
            Self::F32 => num_elements,
            Self::Bf16 => num_elements.div_ceil(2),
            Self::Fp8E4m3 => num_elements.div_ceil(4),
            Self::Q8_0 => num_elements.div_ceil(Q8_0_BLOCK_ELEMS) * Q8_0_WORDS_PER_BLOCK,
            Self::Q4_0 | Self::Iq4Nl | Self::WhtKv4 => {
                num_elements.div_ceil(Q4_0_SUPERBLOCK_ELEMS) * Q4_0_WORDS_PER_SUPERBLOCK
            }
        }
    }

    /// Exact physical byte footprint for `num_elements` elements (`K` or `V`).
    #[must_use]
    pub const fn bytes_for_elements(self, num_elements: usize) -> usize {
        self.words_for_elements(num_elements) * size_of::<u32>()
    }

    /// Convert to the base [`flm_common::KvPrecision`] enum.
    #[must_use]
    pub const fn to_core(self) -> CoreKvPrecision {
        match self {
            Self::F32 => CoreKvPrecision::F32,
            Self::Bf16 => CoreKvPrecision::Bf16,
            Self::Fp8E4m3 | Self::Q8_0 | Self::Q4_0 | Self::Iq4Nl => CoreKvPrecision::Fp8E4m3,
            Self::WhtKv4 => CoreKvPrecision::WhtKv4,
        }
    }
}

impl From<CoreKvPrecision> for GqaKvPrecision {
    fn from(value: CoreKvPrecision) -> Self {
        match value {
            CoreKvPrecision::F32 => Self::F32,
            CoreKvPrecision::Bf16 => Self::Bf16,
            CoreKvPrecision::Fp8E4m3 => Self::Fp8E4m3,
            CoreKvPrecision::WhtKv4 => Self::WhtKv4,
        }
    }
}

impl From<GqaKvPrecision> for CoreKvPrecision {
    fn from(value: GqaKvPrecision) -> Self {
        value.to_core()
    }
}

impl PartialEq<CoreKvPrecision> for GqaKvPrecision {
    fn eq(&self, other: &CoreKvPrecision) -> bool {
        matches!(
            (*self, *other),
            (Self::F32, CoreKvPrecision::F32)
                | (Self::Bf16, CoreKvPrecision::Bf16)
                | (Self::Fp8E4m3, CoreKvPrecision::Fp8E4m3)
                | (Self::WhtKv4, CoreKvPrecision::WhtKv4)
        )
    }
}

impl PartialEq<GqaKvPrecision> for CoreKvPrecision {
    fn eq(&self, other: &GqaKvPrecision) -> bool {
        other == self
    }
}

/// Fallibly pack a slice of `f32` values into 32-bit storage words according to `precision`.
///
/// # Errors
/// Returns [`flm_common::Error`] if `precision` is [`GqaKvPrecision::WhtKv4`] and `values.len()` is
/// incompatible with `WHT-KV4` block alignment or packing fails.
pub fn try_pack_kv_slice_words(
    values: &[f32],
    precision: GqaKvPrecision,
) -> flm_common::Result<Vec<f32>> {
    match precision {
        GqaKvPrecision::F32 => Ok(values.to_vec()),
        GqaKvPrecision::Bf16 => Ok(pack_kv_bf16_words(values)
            .into_iter()
            .map(f32::from_bits)
            .collect()),
        GqaKvPrecision::Fp8E4m3 => Ok(values
            .chunks(4)
            .map(|quad| {
                let b0 = u32::from(f32_to_fp8_e4m3(quad.first().copied().unwrap_or(0.0)));
                let b1 = u32::from(f32_to_fp8_e4m3(quad.get(1).copied().unwrap_or(0.0)));
                let b2 = u32::from(f32_to_fp8_e4m3(quad.get(2).copied().unwrap_or(0.0)));
                let b3 = u32::from(f32_to_fp8_e4m3(quad.get(3).copied().unwrap_or(0.0)));
                f32::from_bits(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
            })
            .collect()),
        GqaKvPrecision::Q8_0 => Ok(pack_kv_q8_0_words(values)),
        GqaKvPrecision::Q4_0 => Ok(pack_kv_q4_0_words(values)),
        GqaKvPrecision::Iq4Nl => Ok(pack_kv_iq4_nl_words(values)
            .into_iter()
            .map(f32::from_bits)
            .collect()),
        GqaKvPrecision::WhtKv4 => super::wht_cache::pack_gqa_wht_kv4_words(values, 0),
    }
}

/// Pack a slice of `f32` values into 32-bit storage words according to `precision`.
///
/// Prefer [`try_pack_kv_slice_words`] when handling `GqaKvPrecision::WhtKv4` so invalid block
/// shapes propagate as `Err`; on error this wrapper logs `tracing::error!` and returns empty.
#[must_use]
pub fn pack_kv_slice_words(values: &[f32], precision: GqaKvPrecision) -> Vec<f32> {
    match try_pack_kv_slice_words(values, precision) {
        Ok(words) => words,
        Err(err) => {
            tracing::error!(
                error = %err,
                ?precision,
                num_values = values.len(),
                "pack_kv_slice_words failed"
            );
            Vec::new()
        }
    }
}

/// Fallibly unpack 32-bit storage words back into `num_elements` `f32` values according to `precision`.
///
/// # Errors
/// Returns [`flm_common::Error`] if `precision` is [`GqaKvPrecision::WhtKv4`] and `num_elements` or
/// `words` violates `WHT-KV4` block alignment or buffer length bounds.
pub fn try_unpack_kv_slice_words(
    words: &[f32],
    precision: GqaKvPrecision,
    num_elements: usize,
) -> flm_common::Result<Vec<f32>> {
    match precision {
        GqaKvPrecision::F32 => {
            let mut out = words
                .get(..num_elements.min(words.len()))
                .unwrap_or(&[])
                .to_vec();
            out.resize(num_elements, 0.0);
            Ok(out)
        }
        GqaKvPrecision::Bf16 => {
            let raw_u32: Vec<u32> = words.iter().map(|w| w.to_bits()).collect();
            Ok(unpack_kv_bf16_words(&raw_u32, num_elements))
        }
        GqaKvPrecision::Fp8E4m3 => {
            let mut out: Vec<f32> = words
                .iter()
                .flat_map(|w| w.to_bits().to_le_bytes().map(fp8_e4m3_to_f32))
                .take(num_elements)
                .collect();
            out.resize(num_elements, 0.0);
            Ok(out)
        }
        GqaKvPrecision::Q8_0 => Ok(unpack_kv_q8_0_words(words, num_elements)),
        GqaKvPrecision::Q4_0 => Ok(unpack_kv_q4_0_words(words, num_elements)),
        GqaKvPrecision::Iq4Nl => {
            let raw_u32: Vec<u32> = words.iter().map(|w| w.to_bits()).collect();
            Ok(unpack_kv_iq4_nl_words(&raw_u32, num_elements))
        }
        GqaKvPrecision::WhtKv4 => {
            super::wht_cache::unpack_gqa_wht_kv4_words(words, 0, 0, num_elements)
        }
    }
}

/// Unpack 32-bit storage words back into `num_elements` `f32` values according to `precision`.
///
/// Prefer [`try_unpack_kv_slice_words`] when handling `GqaKvPrecision::WhtKv4` so invalid block
/// shapes propagate as `Err`; on error this wrapper logs `tracing::error!` and returns empty.
#[must_use]
pub fn unpack_kv_slice_words(
    words: &[f32],
    precision: GqaKvPrecision,
    num_elements: usize,
) -> Vec<f32> {
    match try_unpack_kv_slice_words(words, precision, num_elements) {
        Ok(vals) => vals,
        Err(err) => {
            tracing::error!(
                error = %err,
                ?precision,
                num_words = words.len(),
                num_elements,
                "unpack_kv_slice_words failed"
            );
            Vec::new()
        }
    }
}

/// Key-Value cache storing packed key and value buffers across generated tokens (`L110.I.1`, `L137.C.1`, `L180.F`).
#[derive(Debug)]
pub struct GqaKvCache {
    /// Stored keys on host as packed 32-bit words (`F32`, `Bf16`, `Fp8E4m3`, `Q8_0`, `Q4_0`, or `Iq4Nl`).
    pub k: PackedKvStorage,
    /// Stored values on host as packed 32-bit words (`F32`, `Bf16`, `Fp8E4m3`, `Q8_0`, `Q4_0`, or `Iq4Nl`).
    pub v: PackedKvStorage,
    /// Sealed immutable `GQA_PAGE_TOKENS` key pages shared via `Arc::clone` across `CoW` forks (`L180.F`).
    pub prefix_k_pages: Vec<Arc<GqaKvPage>>,
    /// Sealed immutable `GQA_PAGE_TOKENS` value pages shared via `Arc::clone` across `CoW` forks (`L180.F`).
    pub prefix_v_pages: Vec<Arc<GqaKvPage>>,
    /// Unsealed `< GQA_PAGE_TOKENS` partial tail key words cloned on write via `Arc::make_mut` (`L180.F`).
    pub tail_k: Arc<Vec<f32>>,
    /// Unsealed `< GQA_PAGE_TOKENS` partial tail value words cloned on write via `Arc::make_mut` (`L180.F`).
    pub tail_v: Arc<Vec<f32>>,
    /// Current logical sequence length in tokens.
    pub len: usize,
    /// Number of key/value heads.
    pub kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Optional device-allocated GPU buffer sized to exact packed byte footprint.
    pub device_buffer: Option<Arc<TypedBuffer<f32>>>,
    /// Optional device-allocated GPU tensor.
    pub device_tensor: Option<Arc<GpuTensor>>,
    /// Maximum physical sequence capacity allocated on device.
    pub max_seq_len: usize,
    /// Base precision format for cached K/V activations (defaults to `CoreKvPrecision::F32`).
    pub precision: CoreKvPrecision,
    /// Extended GQA storage precision (`F32`, `Bf16`, `Fp8E4m3`, `Q8_0`, `Q4_0`, or `Iq4Nl`).
    pub gqa_precision: GqaKvPrecision,
    /// Configured physical layout (`Linear` or `Ring`).
    pub layout: KvLayout,
    /// Runtime SWA allocation policy (`SwaFull(bool)`).
    pub policy: KvPolicy,
    /// Whether this instance was created as a paged-only `CoW` fork (`fork_cow`, `L180.F`).
    pub(super) paged_only: bool,
    /// Interior lazy page cache when flat `k`/`v` was populated directly prior to `&self` `fork_cow`.
    pub(super) lazy_pages_slot: Arc<LazySealedGqaPages>,
}

impl Clone for GqaKvCache {
    fn clone(&self) -> Self {
        Self {
            k: self.k.clone(),
            v: self.v.clone(),
            prefix_k_pages: self.prefix_k_pages.clone(),
            prefix_v_pages: self.prefix_v_pages.clone(),
            tail_k: Arc::clone(&self.tail_k),
            tail_v: Arc::clone(&self.tail_v),
            len: self.len,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            device_buffer: self.device_buffer.clone(),
            device_tensor: self.device_tensor.clone(),
            max_seq_len: self.max_seq_len,
            precision: self.precision,
            gqa_precision: self.gqa_precision,
            layout: self.layout,
            policy: self.policy,
            paged_only: self.paged_only,
            lazy_pages_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }
}

impl Default for GqaKvCache {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl GqaKvCache {
    fn empty_with_precision(
        kv_heads: usize,
        head_dim: usize,
        gqa_precision: GqaKvPrecision,
    ) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            prefix_k_pages: Vec::new(),
            prefix_v_pages: Vec::new(),
            tail_k: Arc::new(Vec::new()),
            tail_v: Arc::new(Vec::new()),
            len: 0,
            kv_heads,
            head_dim,
            device_buffer: None,
            device_tensor: None,
            max_seq_len: 0,
            precision: gqa_precision.to_core(),
            gqa_precision,
            layout: KvLayout::Linear { capacity: 0 },
            policy: KvPolicy::SwaFull(false),
            paged_only: false,
            lazy_pages_slot: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    /// Create a new empty KV cache with default `KvPrecision::F32` precision and [`KvLayout::Linear`].
    #[must_use]
    pub fn new(kv_heads: usize, head_dim: usize) -> Self {
        Self::empty_with_precision(kv_heads, head_dim, GqaKvPrecision::F32)
    }

    /// Create a new empty KV cache with the specified precision (`KvPrecision::{F32, Bf16, Fp8E4m3, Q8_0, Q4_0, Iq4Nl}`).
    #[must_use]
    pub fn with_precision(
        kv_heads: usize,
        head_dim: usize,
        precision: impl Into<GqaKvPrecision>,
    ) -> Self {
        Self::empty_with_precision(kv_heads, head_dim, precision.into())
    }

    /// Return the clean per-head dimension.
    #[must_use]
    pub const fn raw_head_dim(&self) -> usize {
        self.head_dim
    }

    /// Ensure the cache is configured with the expected number of KV heads and head dimension.
    pub const fn ensure_geometry(&mut self, kv_heads: usize, head_dim: usize) {
        if self.kv_heads == 0 && self.head_dim == 0 {
            self.kv_heads = kv_heads;
            self.head_dim = head_dim;
        }
    }

    /// Return the configured [`KvLayout`] (`Linear` or `Ring`).
    #[must_use]
    pub const fn layout(&self) -> KvLayout {
        self.layout
    }

    /// Configure the [`KvLayout`] (`Linear` or `Ring`) for this cache.
    pub const fn set_layout(&mut self, layout: KvLayout) {
        self.layout = layout;
    }

    /// Builder-style helper to set [`KvLayout`].
    #[must_use]
    pub const fn with_layout(mut self, layout: KvLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Return the active [`KvPolicy`] (`KvPolicy::SwaFull(bool)`).
    #[must_use]
    pub const fn policy(&self) -> KvPolicy {
        self.policy
    }

    /// Set the [`KvPolicy`] (`KvPolicy::SwaFull(bool)`).
    pub const fn set_policy(&mut self, policy: KvPolicy) {
        self.policy = policy;
    }

    /// Builder-style helper to set [`KvPolicy`].
    #[must_use]
    pub const fn with_policy(mut self, policy: KvPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Return the effective [`KvLayout`] after applying [`Self::policy`] (`KvPolicy::SwaFull(true)` forces `Linear`).
    #[must_use]
    pub const fn effective_layout(&self, max_seq_len: usize) -> KvLayout {
        match self.policy {
            KvPolicy::SwaFull(true) => KvLayout::Linear {
                capacity: max_seq_len,
            },
            KvPolicy::SwaFull(false) => self.layout,
        }
    }

    /// Compute the physical token capacity for `max_seq_len` under [`Self::effective_layout`].
    #[must_use]
    pub const fn physical_capacity(&self, max_seq_len: usize) -> usize {
        self.effective_layout(max_seq_len)
            .physical_capacity(max_seq_len)
    }

    /// Compute the total `K + V` physical byte footprint for `max_seq_len` under [`Self::effective_layout`].
    #[must_use]
    pub const fn footprint_bytes(&self, max_seq_len: usize) -> usize {
        self.words_for_tokens(self.physical_capacity(max_seq_len)) * 2 * size_of::<u32>()
    }

    /// Return the active [`GqaKvPrecision`] (`F32`, `Bf16`, `Fp8E4m3`, `Q8_0`, `Q4_0`, or `Iq4Nl`).
    #[must_use]
    pub const fn gqa_precision(&self) -> GqaKvPrecision {
        match (self.gqa_precision, self.precision) {
            (GqaKvPrecision::Q8_0, CoreKvPrecision::Fp8E4m3) => GqaKvPrecision::Q8_0,
            (GqaKvPrecision::Q4_0, CoreKvPrecision::Fp8E4m3) => GqaKvPrecision::Q4_0,
            (GqaKvPrecision::Iq4Nl, CoreKvPrecision::Fp8E4m3) => GqaKvPrecision::Iq4Nl,
            (_, CoreKvPrecision::F32) => GqaKvPrecision::F32,
            (_, CoreKvPrecision::Bf16) => GqaKvPrecision::Bf16,
            (_, CoreKvPrecision::Fp8E4m3) => GqaKvPrecision::Fp8E4m3,
            (_, CoreKvPrecision::WhtKv4) => GqaKvPrecision::WhtKv4,
        }
    }

    /// Set the cache storage precision (`flm_common::KvPrecision`).
    pub const fn set_precision(&mut self, precision: CoreKvPrecision) {
        self.precision = precision;
        self.gqa_precision = match precision {
            CoreKvPrecision::F32 => GqaKvPrecision::F32,
            CoreKvPrecision::Bf16 => GqaKvPrecision::Bf16,
            CoreKvPrecision::Fp8E4m3 => GqaKvPrecision::Fp8E4m3,
            CoreKvPrecision::WhtKv4 => GqaKvPrecision::WhtKv4,
        };
    }

    /// Set the extended GQA cache storage precision (`KvPrecision::{F32, Bf16, Fp8E4m3, Q8_0, Q4_0, Iq4Nl}`).
    pub fn set_gqa_precision(&mut self, precision: impl Into<GqaKvPrecision>) {
        let gqa_prec = precision.into();
        self.gqa_precision = gqa_prec;
        self.precision = gqa_prec.to_core();
    }

    /// Return the number of 32-bit words per tensor (`K` or `V`) for `num_tokens` tokens.
    #[must_use]
    pub const fn words_for_tokens(&self, num_tokens: usize) -> usize {
        self.gqa_precision()
            .words_for_elements(num_tokens * self.kv_heads * self.raw_head_dim())
    }

    /// Return the physical host buffer footprint in bytes across `K` and `V` (`L110.I.1`, `L180.F`).
    #[must_use]
    pub fn host_bytes(&self) -> usize {
        if self.is_paged_only() {
            let page_words = self.words_for_tokens(GQA_PAGE_TOKENS);
            let k_words = self
                .prefix_k_pages
                .len()
                .saturating_mul(page_words)
                .saturating_add(self.tail_k.len());
            let v_words = self
                .prefix_v_pages
                .len()
                .saturating_mul(page_words)
                .saturating_add(self.tail_v.len());
            (k_words + v_words) * size_of::<f32>()
        } else if self.len > 0 {
            (self.k.len() + self.v.len()) * size_of::<f32>()
        } else {
            (self.k.capacity() + self.v.capacity()) * size_of::<f32>()
        }
    }

    /// Return the logical number of tokens processed by the cache.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Truncate cached KV tokens in place to `new_len` (`L162.C.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidArgument`] if `new_len > self.len()`.
    pub fn truncate_to(&mut self, new_len: usize) -> flm_common::Result<()> {
        let current_len = self.len();
        if new_len > current_len {
            return Err(flm_common::Error::InvalidArgument(format!(
                "cannot truncate GqaKvCache to {new_len} > current_len {current_len}"
            )));
        }
        self.truncate_tokens(new_len);
        Ok(())
    }

    /// Return the number of physically stored tokens in host buffers (`min(len, physical_capacity)` for [`KvLayout::Ring`]).
    #[must_use]
    pub fn stored_tokens(&self) -> usize {
        let w1 = self.words_for_tokens(1);
        if w1 == 0 {
            return 0;
        }
        if self.is_paged_only() {
            let tail_tokens = self.tail_k.len().div_euclid(w1);
            self.sealed_token_count().saturating_add(tail_tokens)
        } else {
            self.k.len().div_euclid(w1)
        }
    }

    /// Return `true` if the cache is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Append a new token's key and value vectors into the cache, packing directly into `self.gqa_precision()`
    /// and writing at modulo `pos % capacity` when [`KvLayout::Ring`] is active (`L137.C.1`).
    ///
    /// # Panics
    /// Panics if `k_token` or `v_token` length does not match `kv_heads * head_dim`.
    pub fn append_token_f32(&mut self, k_token: &[f32], v_token: &[f32]) {
        let stride = self.kv_heads * self.raw_head_dim();
        if stride > 0 {
            assert_eq!(k_token.len(), stride, "GQA key token length mismatch");
            assert_eq!(v_token.len(), stride, "GQA value token length mismatch");
        }
        let prec = self.gqa_precision();
        let words_per_tok = self.words_for_tokens(1);
        let ring_cap = match self.effective_layout(self.max_seq_len) {
            KvLayout::Ring { window, .. } if window > 0 => self.physical_capacity(self.max_seq_len),
            _ => 0,
        };
        if (ring_cap == 0 || (self.stored_tokens() == self.len && self.len < ring_cap))
            && self.extend_linear(k_token, v_token, stride)
        {
            self.len += 1;
            if self.is_paged_only() {
                self.seal_full_tail_pages();
            } else {
                self.sync_sealed_pages_from_flat();
            }
            return;
        }
        let (packed_key, packed_val);
        let (k_words, v_words): (&[f32], &[f32]) = if prec == GqaKvPrecision::F32 {
            (k_token, v_token)
        } else {
            packed_key = match self.try_pack_token_words(k_token, prec) {
                Ok(words) => words,
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        ?prec,
                        head_dim = self.raw_head_dim(),
                        "GqaKvCache key pack failed; skipping token append"
                    );
                    return;
                }
            };
            packed_val = match self.try_pack_token_words(v_token, prec) {
                Ok(words) => words,
                Err(err) => {
                    tracing::error!(
                        error = %err,
                        ?prec,
                        head_dim = self.raw_head_dim(),
                        "GqaKvCache value pack failed; skipping token append"
                    );
                    return;
                }
            };
            (&packed_key, &packed_val)
        };
        if ring_cap > 0 && words_per_tok > 0 {
            let slot = self.len % ring_cap;
            let (start, end) = (slot * words_per_tok, (slot + 1) * words_per_tok);
            if let (Some(kd), Some(vd)) = (self.k.get_mut(start..end), self.v.get_mut(start..end)) {
                kd.copy_from_slice(k_words);
                vd.copy_from_slice(v_words);
            } else {
                self.k.extend_from_slice(k_words);
                self.v.extend_from_slice(v_words);
            }
        } else if self.is_paged_only() {
            Arc::make_mut(&mut self.tail_k).extend_from_slice(k_words);
            Arc::make_mut(&mut self.tail_v).extend_from_slice(v_words);
            self.seal_full_tail_pages();
        } else {
            self.k.extend_from_slice(k_words);
            self.v.extend_from_slice(v_words);
            self.sync_sealed_pages_from_flat();
        }
        self.len += 1;
    }

    /// Appends whole tokens to a linear `F32` / `Bf16` cache straight into the storage vectors
    /// (no per-token packing buffer). Returns `false`, appending nothing, for other precisions or
    /// an odd `stride` (whose `bf16` tokens are padded per token).
    fn extend_linear(&mut self, k_tokens: &[f32], v_tokens: &[f32], stride: usize) -> bool {
        let prec = self.gqa_precision();
        let paged_only = self.is_paged_only();
        let (k_dst, v_dst) = if paged_only {
            (
                Arc::make_mut(&mut self.tail_k),
                Arc::make_mut(&mut self.tail_v),
            )
        } else {
            (&mut self.k, &mut self.v)
        };
        match prec {
            GqaKvPrecision::F32 => {
                k_dst.extend_from_slice(k_tokens);
                v_dst.extend_from_slice(v_tokens);
                true
            }
            GqaKvPrecision::Bf16 if stride.is_multiple_of(2) => {
                extend_packed_bf16_words(k_tokens, k_dst);
                extend_packed_bf16_words(v_tokens, v_dst);
                true
            }
            _ => false,
        }
    }

    /// Appends `k_tokens.len() / stride` consecutive tokens (`[tokens, kv_heads * head_dim]`).
    ///
    /// # Panics
    /// Panics if `k_tokens` and `v_tokens` differ in length or are not whole tokens.
    pub fn append_tokens_f32(&mut self, k_tokens: &[f32], v_tokens: &[f32]) {
        let stride = self.kv_heads * self.raw_head_dim();
        if stride == 0 {
            return;
        }
        assert_eq!(
            k_tokens.len(),
            v_tokens.len(),
            "GQA key/value batch length mismatch"
        );
        assert!(
            k_tokens.len().is_multiple_of(stride),
            "GQA key batch is not a whole number of tokens"
        );
        let num_tokens = k_tokens.len().div_euclid(stride);
        let ring_cap = match self.effective_layout(self.max_seq_len) {
            KvLayout::Ring { window, .. } if window > 0 => self.physical_capacity(self.max_seq_len),
            _ => 0,
        };
        if (ring_cap == 0
            || (self.stored_tokens() == self.len
                && self.len.saturating_add(num_tokens) <= ring_cap))
            && self.extend_linear(k_tokens, v_tokens, stride)
        {
            self.len += num_tokens;
            if self.is_paged_only() {
                self.seal_full_tail_pages();
            } else {
                self.sync_sealed_pages_from_flat();
            }
            return;
        }
        for (k_token, v_token) in k_tokens
            .chunks_exact(stride)
            .zip(v_tokens.chunks_exact(stride))
        {
            self.append_token_f32(k_token, v_token);
        }
    }

    /// Push a new token's key and value vectors into the cache via [`Self::append_token_f32`].
    pub fn push(&mut self, k_token: &[f32], v_token: &[f32]) {
        self.append_token_f32(k_token, v_token);
    }

    fn try_pack_token_words(
        &self,
        token: &[f32],
        prec: GqaKvPrecision,
    ) -> flm_common::Result<Vec<f32>> {
        if prec == GqaKvPrecision::WhtKv4 {
            super::wht_cache::pack_gqa_wht_kv4_words(token, self.raw_head_dim())
        } else {
            try_pack_kv_slice_words(token, prec)
        }
    }

    pub(super) fn unpack_channel_words(
        &self,
        words: &[f32],
        prec: GqaKvPrecision,
        num_elements: usize,
    ) -> Vec<f32> {
        let res = if prec == GqaKvPrecision::WhtKv4 {
            super::wht_cache::unpack_gqa_wht_kv4_words(
                words,
                self.kv_heads,
                self.raw_head_dim(),
                num_elements,
            )
        } else {
            try_unpack_kv_slice_words(words, prec, num_elements)
        };
        match res {
            Ok(vals) => vals,
            Err(err) => {
                tracing::error!(
                    error = %err,
                    ?prec,
                    kv_heads = self.kv_heads,
                    head_dim = self.raw_head_dim(),
                    num_elements,
                    "GqaKvCache unpack_channel_words failed"
                );
                Vec::new()
            }
        }
    }

    fn unpack_paged_channel_f32(&self, pages: &[Arc<GqaKvPage>], tail: &[f32]) -> Vec<f32> {
        let prec = self.gqa_precision();
        let stride = self.kv_heads * self.raw_head_dim();
        let total_elems = self.stored_tokens() * stride;
        let page_elems = GQA_PAGE_TOKENS * stride;
        let mut out = Vec::with_capacity(total_elems);
        for page in pages {
            out.extend(self.unpack_channel_words(page, prec, page_elems));
        }
        let rem_elems = total_elems.saturating_sub(out.len());
        if rem_elems > 0 {
            out.extend(self.unpack_channel_words(tail, prec, rem_elems));
        }
        out.truncate(total_elems);
        out
    }

    /// Unpack the cached keys (`stored_tokens`) to `f32`.
    #[must_use]
    pub fn unpack_k_f32(&self) -> Vec<f32> {
        if self.is_paged_only() {
            return self.unpack_paged_channel_f32(&self.prefix_k_pages, &self.tail_k);
        }
        self.unpack_channel_words(
            &self.k,
            self.gqa_precision(),
            self.stored_tokens() * self.kv_heads * self.raw_head_dim(),
        )
    }

    /// Unpack the cached values (`stored_tokens`) to `f32`.
    #[must_use]
    pub fn unpack_v_f32(&self) -> Vec<f32> {
        if self.is_paged_only() {
            return self.unpack_paged_channel_f32(&self.prefix_v_pages, &self.tail_v);
        }
        self.unpack_channel_words(
            &self.v,
            self.gqa_precision(),
            self.stored_tokens() * self.kv_heads * self.raw_head_dim(),
        )
    }

    /// [`Self::unpack_k_f32`] and [`Self::unpack_v_f32`] with whole-token chunks unpacked across
    /// the CPU pool (serially when the precision packs several tokens into shared words).
    #[must_use]
    pub fn unpack_kv_f32_parallel(&self) -> (Vec<f32>, Vec<f32>) {
        if self.is_paged_only() {
            return (self.unpack_k_f32(), self.unpack_v_f32());
        }
        let words_per_token = self.words_for_tokens(1);
        if self.words_for_tokens(PARALLEL_UNPACK_TOKENS) != PARALLEL_UNPACK_TOKENS * words_per_token
        {
            return (self.unpack_k_f32(), self.unpack_v_f32());
        }
        let precision = self.gqa_precision();
        let stride = self.kv_heads * self.raw_head_dim();
        let elements = self.stored_tokens() * stride;
        let unpack = |words: &[f32]| {
            let mut out = vec![0.0_f32; elements];
            flm_common::parallel_scoped::scoped_chunks_mut(
                &mut out,
                PARALLEL_UNPACK_TOKENS * stride,
                |chunk, dst| {
                    let first = chunk * PARALLEL_UNPACK_TOKENS * words_per_token;
                    let chunk_words = precision.words_for_elements(dst.len());
                    if let Some(src) = words.get(first..first + chunk_words) {
                        let unpacked = self.unpack_channel_words(src, precision, dst.len());
                        if unpacked.len() == dst.len() {
                            dst.copy_from_slice(&unpacked);
                        } else {
                            tracing::error!(
                                ?precision,
                                expected = dst.len(),
                                actual = unpacked.len(),
                                "unpack_kv_f32_parallel chunk length mismatch"
                            );
                        }
                    }
                },
            );
            out
        };
        (unpack(&self.k), unpack(&self.v))
    }

    /// Gather the packed words for the chronological active window `[start_t..self.len)` of a ring or linear cache.
    #[must_use]
    pub fn active_window_packed_words(&self) -> (usize, Vec<f32>, Vec<f32>) {
        let words_per_tok = self.words_for_tokens(1);
        if words_per_tok == 0 || self.len == 0 {
            return (0, Vec::new(), Vec::new());
        }
        if let KvLayout::Ring { window, .. } = self.effective_layout(self.max_seq_len)
            && window > 0
        {
            let cap = self.physical_capacity(self.max_seq_len).max(1);
            let active_tokens = self.len.min(window).min(cap).min(self.stored_tokens());
            let start_t = self.len.saturating_sub(active_tokens);
            let mut k_win = Vec::with_capacity(active_tokens * words_per_tok);
            let mut v_win = Vec::with_capacity(active_tokens * words_per_tok);
            for t in start_t..self.len {
                let slot = t % cap;
                let range = slot * words_per_tok..(slot + 1) * words_per_tok;
                if let (Some(ks), Some(vs)) = (self.k.get(range.clone()), self.v.get(range)) {
                    k_win.extend_from_slice(ks);
                    v_win.extend_from_slice(vs);
                }
            }
            return (active_tokens, k_win, v_win);
        }
        let (k_words, v_words) = self.export_packed_kv_words();
        (self.stored_tokens(), k_words, v_words)
    }

    /// Unpack the chronological active window `(k_f32, v_f32)` (`min(len, window)` for [`KvLayout::Ring`]) (`L137.C.1`).
    #[must_use]
    pub fn active_window_kv_f32(&self) -> (Vec<f32>, Vec<f32>) {
        let (tokens, k_words, v_words) = self.active_window_packed_words();
        let (prec, elems) = (
            self.gqa_precision(),
            tokens * self.kv_heads * self.raw_head_dim(),
        );
        (
            self.unpack_channel_words(&k_words, prec, elems),
            self.unpack_channel_words(&v_words, prec, elems),
        )
    }

    /// Unpack the chronological active window keys (`min(len, window)` for [`KvLayout::Ring`]) to `f32`.
    #[must_use]
    pub fn active_window_k_f32(&self) -> Vec<f32> {
        self.active_window_kv_f32().0
    }

    /// Unpack the chronological active window values (`min(len, window)` for [`KvLayout::Ring`]) to `f32`.
    #[must_use]
    pub fn active_window_v_f32(&self) -> Vec<f32> {
        self.active_window_kv_f32().1
    }

    /// Return whether a speculative branch or prefix fork at `branch_pos` can be resumed
    /// without having lost any of its sliding-window keys to ring buffer wrap-around (`L110.L.1`).
    #[must_use]
    pub const fn can_resume(&self, branch_pos: usize) -> bool {
        if self.len == 0 {
            return false;
        }
        let max_pos = self.len - 1;
        if branch_pos > max_pos {
            return false;
        }
        match self.effective_layout(self.max_seq_len) {
            KvLayout::Linear { .. } => true,
            KvLayout::Ring { window, .. } => {
                let mem_size = self.physical_capacity(self.max_seq_len);
                let horizon_slack = mem_size.saturating_sub(window);
                (max_pos - branch_pos) <= horizon_slack
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gqa_kv_cache_typed_fields_and_can_resume() {
        let mut cache = GqaKvCache::with_precision(4, 128, GqaKvPrecision::Q8_0)
            .with_layout(KvLayout::Ring {
                window: 256,
                ubatch_slack: 64,
            })
            .with_policy(KvPolicy::SwaFull(false));
        assert_eq!(cache.raw_head_dim(), 128);
        assert_eq!(cache.head_dim, 128);
        assert_eq!(cache.gqa_precision(), GqaKvPrecision::Q8_0);
        assert_eq!(
            cache.layout(),
            KvLayout::Ring {
                window: 256,
                ubatch_slack: 64
            }
        );
        assert_eq!(cache.policy(), KvPolicy::SwaFull(false));
        assert!(!cache.can_resume(0));

        cache.len = 400;
        // physical_capacity for Ring { window: 256, ubatch_slack: 64 } is 512 (horizon 320 rounded to 256)
        // horizon_slack = 512 - 256 = 256; max_pos = 399
        assert!(cache.can_resume(399 - 256));
        assert!(!cache.can_resume(399 - 257));

        cache.set_policy(KvPolicy::SwaFull(true));
        assert_eq!(
            cache.effective_layout(1024),
            KvLayout::Linear { capacity: 1024 }
        );
        assert!(cache.can_resume(0));
    }
}
