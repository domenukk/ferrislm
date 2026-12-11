//! DeepSeek-V3.2 / V4 / GLM-DSA Dynamic Sparse Attention (`DSA`) Lightning Indexer (`L137.C.2`,
//! `docs/design/llama_cpp_parity.md` §4.2).
//!
//! Implements:
//! - [`DsaSpec`]: strongly-typed indexer geometry (`index_n_heads`, `index_head_dim`, `index_topk`).
//! - [`IndexerKvCache`]: per-layer indexer key cache storing `k_s^I` (`R^{d_I}`) in
//!   packed `Fp8E4m3` (1 B/elem + per-token scale) or `F32` alongside [`super::MlaKvCache`].
//! - [`dsa_index_score`]: `S_{t,s} = sum_{h=1..=H_I} w_{t,h} * ReLU(q_{t,h}^I . (k_s^I)^T)`.
//! - [`dsa_topk_select`]: `I_t = TopK(S_{t, 0..t}, k_idx)` with deterministic
//!   tie-breaking (higher score first, lower position index on tie) and ascending position order so
//!   the dense limit (`k_idx >= t`) is bit-identical (`0 ULP`) to dense MLA.
//! - [`DsaLightningIndexer`] and sparse MLA latent gathering over `I_t`.
//! - GPU compilation and dispatch helpers for `dsa_index_score.tmpl.wgsl` and `dsa_topk_select.tmpl.wgsl`.

use std::sync::{Arc, Mutex};

use flm_common::{Error, KvPrecision, MlaSpec, Result};
use gpu_compute::{ComputeDevice, ComputeKernel, KernelId};

use super::{MlaAttention, MlaKvCache, MlaTokenView};
use crate::modules::{linear::QuantLinear, norm::RmsNorm};

/// Kernel identifier for `dsa_index_score.tmpl.wgsl` (`L137.C.2`).
pub const ID_DSA_INDEX_SCORE: KernelId = KernelId::new("dsa_index_score");
/// Entry point name for `dsa_index_score.tmpl.wgsl`.
pub const DSA_INDEX_SCORE_ENTRY: &str = "dsa_index_score_main";

/// Kernel identifier for `dsa_topk_select.tmpl.wgsl` (`L137.C.2`).
pub const ID_DSA_TOPK_SELECT: KernelId = KernelId::new("dsa_topk_select");
/// Entry point name for `dsa_topk_select.tmpl.wgsl`.
pub const DSA_TOPK_SELECT_ENTRY: &str = "dsa_topk_select_main";

/// Default workgroup size for DSA lightning indexer compute shaders (`64`).
pub const DSA_WORKGROUP_SIZE: u32 = 64;
/// Workgroup size for `dsa_index_score.tmpl.wgsl` (`64`).
pub const DSA_INDEX_SCORE_WORKGROUP_SIZE: u32 = DSA_WORKGROUP_SIZE;
/// Workgroup size for `dsa_topk_select.tmpl.wgsl` (`64`).
pub const DSA_TOPK_SELECT_WORKGROUP_SIZE: u32 = DSA_WORKGROUP_SIZE;

/// Default number of lightning indexer heads in `DeepSeek-V3.2` / `V4` (`64`, `deepseek.index_n_heads`).
pub const DEFAULT_DSA_INDEX_N_HEADS: u32 = 64;
/// Default head dimension of the lightning indexer in `DeepSeek-V3.2` / `V4` (`128`, `deepseek.index_head_dim`).
pub const DEFAULT_DSA_INDEX_HEAD_DIM: u32 = 128;
/// Default Top-K sparse token budget in `DeepSeek-V3.2` / `V4` (`2048`, `deepseek.index_topk`).
pub const DEFAULT_DSA_INDEX_TOPK: u32 = 2048;

/// DeepSeek-V3.2 / V4 / GLM-DSA Dynamic Sparse Attention (`DSA`) Lightning Indexer specification (`L137.C.2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct DsaSpec {
    /// Number of lightning indexer query heads (`H_I`, e.g. `64`, `deepseek.index_n_heads`).
    pub index_n_heads: u32,
    /// Per-head dimension of the lightning indexer (`d_I`, e.g. `128`, `deepseek.index_head_dim`).
    pub index_head_dim: u32,
    /// Number of top-scoring cached key positions selected per query (`k_idx`, e.g. `2048`, `deepseek.index_topk`).
    pub index_topk: u32,
}

impl Default for DsaSpec {
    fn default() -> Self {
        Self::deepseek_v32_default()
    }
}

impl DsaSpec {
    /// Construct a new [`DsaSpec`].
    #[must_use]
    pub const fn new(index_n_heads: u32, index_head_dim: u32, index_topk: u32) -> Self {
        Self {
            index_n_heads,
            index_head_dim,
            index_topk,
        }
    }

    /// Canonical `DeepSeek-V3.2` / `V4` DSA specification (`64` heads, `128` `head_dim`, `2048` `topk`).
    #[must_use]
    pub const fn deepseek_v32_default() -> Self {
        Self::new(
            DEFAULT_DSA_INDEX_N_HEADS,
            DEFAULT_DSA_INDEX_HEAD_DIM,
            DEFAULT_DSA_INDEX_TOPK,
        )
    }

    /// Validate that all indexer dimensions are non-zero and `index_head_dim` is even (for interleaved `RoPE`).
    ///
    /// # Errors
    /// Returns [`Error::Config`] if any dimension is zero or `index_head_dim` is odd.
    pub fn validate(&self) -> Result<()> {
        if self.index_n_heads == 0 || self.index_head_dim == 0 || self.index_topk == 0 {
            return Err(Error::Config(format!(
                "DsaSpec dimensions must be non-zero, got heads={}, head_dim={}, topk={}",
                self.index_n_heads, self.index_head_dim, self.index_topk
            )));
        }
        if !self.index_head_dim.is_multiple_of(2) {
            return Err(Error::Config(format!(
                "DsaSpec index_head_dim ({}) must be even for interleaved RoPE",
                self.index_head_dim
            )));
        }
        Ok(())
    }

    /// Returns `true` when `index_topk >= seq_len`, so all cached positions `[0..seq_len)` are attended densely.
    #[must_use]
    pub const fn is_dense_at(&self, seq_len: usize) -> bool {
        (self.index_topk as usize) >= seq_len
    }

    /// Effective number of selected positions `min(k_idx, t)` for sequence length `t`.
    #[must_use]
    pub fn effective_topk(&self, seq_len: usize) -> usize {
        (self.index_topk as usize).min(seq_len)
    }

    /// Total query vector width across all indexer heads (`H_I * d_I`).
    #[must_use]
    pub const fn query_total_dim(&self) -> usize {
        (self.index_n_heads as usize).saturating_mul(self.index_head_dim as usize)
    }

    /// Width of one cached indexer key (`d_I`).
    #[must_use]
    pub const fn key_dim(&self) -> usize {
        self.index_head_dim as usize
    }
}

/// Per-layer KV cache for DSA Lightning Indexer keys `k_s^I` (`R^{d_I}`, `L137.C.2`).
///
/// Supports packed `KvPrecision::Fp8E4m3` (`1 B/elem` + per-token `f32` scale) and `KvPrecision::F32`
/// (`4 B/elem`) storage alongside [`MlaKvCache`].
#[derive(Debug, Clone)]
pub struct IndexerKvCache {
    /// Indexer key dimension (`d_I = index_head_dim`).
    pub head_dim: usize,
    /// Storage precision (`KvPrecision::Fp8E4m3` by default, or `KvPrecision::F32` / `KvPrecision::Bf16`).
    pub precision: KvPrecision,
    /// Packed `fp8_e4m3` key bytes (`[seq_len * head_dim]`, 1 byte per element) when `precision == KvPrecision::Fp8E4m3`.
    pub fp8_keys: Vec<u8>,
    /// Per-token dequantization scale (`[seq_len]`) when `precision == KvPrecision::Fp8E4m3`.
    pub fp8_scales: Vec<f32>,
    /// Full-precision key buffer (`[seq_len * head_dim]`) when `precision != KvPrecision::Fp8E4m3`.
    pub f32_keys: Vec<f32>,
    /// Number of cached token positions.
    seq_len: usize,
}

impl Default for IndexerKvCache {
    fn default() -> Self {
        Self::new_fp8(128)
    }
}

impl IndexerKvCache {
    /// Create a new empty [`IndexerKvCache`] with the given `head_dim` and `precision`.
    #[must_use]
    pub const fn new(head_dim: usize, precision: KvPrecision) -> Self {
        Self {
            head_dim,
            precision,
            fp8_keys: Vec::new(),
            fp8_scales: Vec::new(),
            f32_keys: Vec::new(),
            seq_len: 0,
        }
    }

    /// Create a new empty [`IndexerKvCache`], returning [`Error::InvalidArgument`] for unsupported `KvPrecision::WhtKv4`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `precision == KvPrecision::WhtKv4`.
    pub fn try_new(head_dim: usize, precision: KvPrecision) -> Result<Self> {
        if precision == KvPrecision::WhtKv4 {
            return Err(Error::InvalidArgument(
                "IndexerKvCache does not support KvPrecision::WhtKv4; use Fp8E4m3, Bf16, or F32"
                    .to_owned(),
            ));
        }
        Ok(Self::new(head_dim, precision))
    }

    /// Create a new empty [`IndexerKvCache`] using `KvPrecision::Fp8E4m3` (`1 B/elem` + scale).
    #[must_use]
    pub const fn new_fp8(head_dim: usize) -> Self {
        Self::new(head_dim, KvPrecision::Fp8E4m3)
    }

    /// Create a new empty [`IndexerKvCache`] using `KvPrecision::F32` (`4 B/elem`).
    #[must_use]
    pub const fn new_f32(head_dim: usize) -> Self {
        Self::new(head_dim, KvPrecision::F32)
    }

    /// Create a new empty [`IndexerKvCache`] sized from a [`DsaSpec`].
    #[must_use]
    pub const fn from_spec(spec: DsaSpec, precision: KvPrecision) -> Self {
        Self::new(spec.index_head_dim as usize, precision)
    }

    /// Number of cached token key entries.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.seq_len
    }

    /// Returns `true` if no keys are cached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.seq_len == 0
    }

    /// Append a single token's indexer key `k_t^I` (`R^{d_I}`) to the cache.
    ///
    /// # Panics
    /// Panics if `k_idx.len() != self.head_dim`.
    pub fn push(&mut self, k_idx: &[f32]) {
        assert_eq!(
            k_idx.len(),
            self.head_dim,
            "IndexerKvCache::push key length ({}) must equal head_dim ({})",
            k_idx.len(),
            self.head_dim
        );
        match self.precision {
            KvPrecision::Fp8E4m3 => {
                let mut max_abs = 0.0_f32;
                for &v in k_idx {
                    let clean = if v.is_nan() { 0.0 } else { v.abs() };
                    if clean > max_abs {
                        max_abs = clean;
                    }
                }
                let scale = if max_abs <= 0.0 {
                    1.0_f32
                } else {
                    (max_abs / flm_quant::FP8_E4M3_MAX_FINITE).max(1e-12_f32)
                };
                let inv_scale = 1.0_f32 / scale;
                self.fp8_keys.reserve(self.head_dim);
                for &v in k_idx {
                    let clean = if v.is_nan() { 0.0 } else { v };
                    self.fp8_keys
                        .push(flm_quant::f32_to_fp8_e4m3(clean * inv_scale));
                }
                self.fp8_scales.push(scale);
            }
            KvPrecision::F32 => {
                self.f32_keys.reserve(self.head_dim);
                for &v in k_idx {
                    self.f32_keys.push(if v.is_nan() { 0.0 } else { v });
                }
            }
            KvPrecision::Bf16 => {
                self.f32_keys.reserve(self.head_dim);
                for &v in k_idx {
                    let clean = if v.is_nan() { 0.0 } else { v };
                    let bits = flm_quant::f32_to_bf16_bits(clean);
                    self.f32_keys.push(flm_quant::bf16_bits_to_f32(bits));
                }
            }
            KvPrecision::WhtKv4 => {
                tracing::error!(
                    "IndexerKvCache does not support KvPrecision::WhtKv4 (rejected by the constructor); key not appended"
                );
                return;
            }
        }
        self.seq_len += 1;
    }

    /// Alias for [`Self::push`] appending one token's indexer key `k_t^I`.
    pub fn push_key(&mut self, k_idx: &[f32]) {
        self.push(k_idx);
    }

    /// Dequantize and write cached key `token_idx` into `out` (`len == head_dim`).
    #[must_use]
    pub fn unpack_key_into(&self, token_idx: usize, out: &mut [f32]) -> bool {
        if token_idx >= self.seq_len || out.len() != self.head_dim {
            return false;
        }
        let start = token_idx * self.head_dim;
        let end = start + self.head_dim;
        match self.precision {
            KvPrecision::Fp8E4m3 => {
                let Some(bytes) = self.fp8_keys.get(start..end) else {
                    return false;
                };
                let scale = self.fp8_scales.get(token_idx).copied().unwrap_or(1.0);
                for (dst, &b) in out.iter_mut().zip(bytes.iter()) {
                    *dst = flm_quant::fp8_e4m3_to_f32(b) * scale;
                }
                true
            }
            KvPrecision::F32 | KvPrecision::Bf16 => {
                let Some(slice) = self.f32_keys.get(start..end) else {
                    return false;
                };
                out.copy_from_slice(slice);
                true
            }
            KvPrecision::WhtKv4 => false,
        }
    }

    /// Dequantize cached key `token_idx` to a `Vec<f32>` of length `head_dim`.
    #[must_use]
    pub fn unpack_key_f32(&self, token_idx: usize) -> Option<Vec<f32>> {
        let mut out = vec![0.0_f32; self.head_dim];
        self.unpack_key_into(token_idx, &mut out).then_some(out)
    }

    /// Dequantize all `seq_len` cached keys to a contiguous `[seq_len * head_dim]` `f32` buffer.
    #[must_use]
    pub fn dequantize_all_f32(&self) -> Vec<f32> {
        if self.precision != KvPrecision::Fp8E4m3 {
            return self.f32_keys.clone();
        }
        let mut out = vec![0.0_f32; self.seq_len * self.head_dim];
        for t in 0..self.seq_len {
            if let Some(slot) = out.get_mut(t * self.head_dim..(t + 1) * self.head_dim)
                && !self.unpack_key_into(t, slot)
            {
                tracing::warn!(
                    token_idx = t,
                    "unpack_key_into failed during dequantize_all_f32"
                );
            }
        }
        out
    }

    /// Pack `fp8_keys` into `u32` words (`4` `fp8_e4m3` bytes per `u32` word per token) and return
    /// `(packed_words, scales)` for direct GPU binding in `dsa_index_score.tmpl.wgsl`.
    #[must_use]
    pub fn packed_fp8_words_and_scales(&self) -> (Vec<u32>, Vec<f32>) {
        let words_per_tok = self.head_dim.div_ceil(4);
        let mut words = Vec::with_capacity(self.seq_len.saturating_mul(words_per_tok));
        let mut scales = Vec::with_capacity(self.seq_len);
        if self.precision == KvPrecision::Fp8E4m3 {
            for t in 0..self.seq_len {
                let start = t * self.head_dim;
                let end = start + self.head_dim;
                let row = self.fp8_keys.get(start..end).unwrap_or(&[]);
                for quad in row.chunks(4) {
                    let mut packed = 0_u32;
                    for (byte_idx, &b) in quad.iter().enumerate() {
                        packed |= u32::from(b) << (byte_idx * 8);
                    }
                    words.push(packed);
                }
                scales.push(self.fp8_scales.get(t).copied().unwrap_or(1.0));
            }
        } else {
            let mut tmp = Self::new_fp8(self.head_dim);
            for t in 0..self.seq_len {
                let start = t * self.head_dim;
                let end = start + self.head_dim;
                if let Some(row) = self.f32_keys.get(start..end) {
                    tmp.push(row);
                }
            }
            return tmp.packed_fp8_words_and_scales();
        }
        (words, scales)
    }

    /// Total physical host bytes occupied by the cached keys (including `fp8_scales` when `Fp8E4m3`).
    #[must_use]
    pub const fn host_bytes(&self) -> usize {
        match self.precision {
            KvPrecision::Fp8E4m3 => self.fp8_keys.len() + self.fp8_scales.len() * size_of::<f32>(),
            KvPrecision::F32 => self.f32_keys.len() * size_of::<f32>(),
            KvPrecision::Bf16 => self.f32_keys.len() * size_of::<u16>(),
            KvPrecision::WhtKv4 => 0,
        }
    }

    /// Raw key element payload bytes (`1 B/elem` for `Fp8E4m3`, `4 B/elem` for `F32`).
    #[must_use]
    pub const fn key_payload_bytes(&self) -> usize {
        match self.precision {
            KvPrecision::Fp8E4m3 => self.fp8_keys.len(),
            KvPrecision::F32 => self.f32_keys.len() * size_of::<f32>(),
            KvPrecision::Bf16 => self.f32_keys.len() * size_of::<u16>(),
            KvPrecision::WhtKv4 => 0,
        }
    }

    /// Truncate cached keys to `len` tokens (for speculative rollback or context rewind).
    pub fn truncate_tokens(&mut self, len: usize) {
        if len >= self.seq_len {
            return;
        }
        self.seq_len = len;
        match self.precision {
            KvPrecision::Fp8E4m3 => {
                self.fp8_keys.truncate(len * self.head_dim);
                self.fp8_scales.truncate(len);
            }
            KvPrecision::F32 | KvPrecision::Bf16 => {
                self.f32_keys.truncate(len * self.head_dim);
            }
            KvPrecision::WhtKv4 => {}
        }
    }

    /// Clear all cached indexer keys.
    pub fn reset(&mut self) {
        self.fp8_keys.clear();
        self.fp8_scales.clear();
        self.f32_keys.clear();
        self.seq_len = 0;
    }
}

/// Evaluate the DeepSeek-V3.2 / V4 Lightning Indexer score across all cached tokens `s` in `[0, t)` (`L137.C.2`):
///
/// `S_{t,s} = sum_{h=1..=H_I} w_{t,h} * ReLU(q_{t,h}^I . (k_s^I)^T)`
///
/// # Panics
/// Panics if `q_idx.len() != spec.index_n_heads * spec.index_head_dim` or `w_head.len() != spec.index_n_heads`.
#[must_use]
pub fn dsa_index_score(
    spec: &DsaSpec,
    q_idx: &[f32],
    w_head: &[f32],
    indexer_cache: &IndexerKvCache,
) -> Vec<f32> {
    let n_heads = spec.index_n_heads as usize;
    let head_dim = spec.index_head_dim as usize;
    assert_eq!(
        q_idx.len(),
        n_heads * head_dim,
        "dsa_index_score: q_idx.len() ({}) != index_n_heads * index_head_dim ({})",
        q_idx.len(),
        n_heads * head_dim
    );
    assert_eq!(
        w_head.len(),
        n_heads,
        "dsa_index_score: w_head.len() ({}) != index_n_heads ({})",
        w_head.len(),
        n_heads
    );
    assert_eq!(
        indexer_cache.head_dim, head_dim,
        "dsa_index_score: indexer_cache.head_dim ({}) != spec.index_head_dim ({})",
        indexer_cache.head_dim, head_dim
    );

    let seq_len = indexer_cache.len();
    let mut scores = vec![0.0_f32; seq_len];
    let mut k_buf = vec![0.0_f32; head_dim];

    for (s, score_slot) in scores.iter_mut().enumerate() {
        if !indexer_cache.unpack_key_into(s, &mut k_buf) {
            continue;
        }
        let mut acc = 0.0_f32;
        for (&w_h, q_head) in w_head.iter().zip(q_idx.chunks_exact(head_dim)) {
            let mut dot = 0.0_f32;
            for (&q_val, &k_val) in q_head.iter().zip(k_buf.iter()) {
                dot += q_val * k_val;
            }
            let relu = dot.max(0.0_f32);
            acc += w_h * relu;
        }
        *score_slot = acc;
    }

    scores
}

/// Evaluate [`dsa_index_score`] directly over a contiguous `f32` key buffer `[seq_len, index_head_dim]`.
///
/// # Panics
/// Panics if slice dimensions do not match `spec` and `seq_len`.
#[must_use]
pub fn dsa_index_score_f32(
    spec: &DsaSpec,
    q_idx: &[f32],
    w_head: &[f32],
    k_cache_f32: &[f32],
    seq_len: usize,
) -> Vec<f32> {
    let head_dim = spec.index_head_dim as usize;
    assert_eq!(k_cache_f32.len(), seq_len * head_dim);
    let mut cache = IndexerKvCache::new_f32(head_dim);
    cache.f32_keys.extend_from_slice(k_cache_f32);
    cache.seq_len = seq_len;
    dsa_index_score(spec, q_idx, w_head, &cache)
}

/// Select the top `k_idx = index_topk` cached positions `I_t = TopK(S_{t, 0..t}, k_idx)` (`L137.C.2`).
///
/// - **Dense limit (`k_idx >= t`):** returns `[0, 1, ..., t - 1]` directly without reordering.
/// - **Sparse selection (`k_idx < t`):** ranks positions by `(score[s] descending, s ascending)`
///   for deterministic tie-breaking, selects the top `k_idx` positions, and returns them sorted in
///   ascending causal index order (`i_0 < i_1 < ... < i_{k-1}`) so sparse MLA latent gathering preserves
///   causal order and bit-exactness in the dense limit.
#[must_use]
pub fn dsa_topk_select(scores: &[f32], index_topk: u32) -> Vec<u32> {
    let seq_len = scores.len();
    let k = (index_topk as usize).min(seq_len);
    if k >= seq_len {
        let mut all = Vec::with_capacity(seq_len);
        let mut pos_u32 = 0_u32;
        for _ in 0..seq_len {
            all.push(pos_u32);
            pos_u32 = pos_u32.saturating_add(1);
        }
        return all;
    }
    if k == 0 {
        return Vec::new();
    }

    let mut ranked: Vec<(u32, f32)> = Vec::with_capacity(seq_len);
    let mut pos_u32 = 0_u32;
    for &sc in scores {
        let clean_sc = if sc.is_nan() { f32::NEG_INFINITY } else { sc };
        ranked.push((pos_u32, clean_sc));
        pos_u32 = pos_u32.saturating_add(1);
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(k);

    let mut selected: Vec<u32> = ranked.into_iter().map(|(pos, _)| pos).collect();
    selected.sort_unstable();
    selected
}

/// Gather the selected MLA latent/RoPE token views over `I_t` (`L137.C.2`).
#[must_use]
pub fn gather_sparse_mla_latents<'a>(
    views: &[MlaTokenView<'a>],
    selected_positions: &[u32],
) -> Vec<MlaTokenView<'a>> {
    let mut gathered = Vec::with_capacity(selected_positions.len());
    for &pos in selected_positions {
        if let Some(&view) = views.get(pos as usize) {
            gathered.push(view);
        }
    }
    gathered
}

/// CPU reference for sparse absorbed MLA decode over `selected_positions` (`I_t`, `L137.C.2`).
///
/// When `selected_positions == [0, 1, ..., seq_len - 1]` (i.e. `index_topk >= seq_len`), executes the
/// exact same arithmetic sequence as dense absorbed MLA decode (`0 ULP` bit-exact).
///
/// # Panics
/// Panics if `q`, `kv_cache`, `kv_b_proj`, or `out` slice lengths do not match `spec`.
pub fn mla_sparse_decode_cpu(
    spec: &MlaSpec,
    q: &[f32],
    kv_cache: &[f32],
    kv_b_proj: &[f32],
    seq_len: usize,
    selected_positions: &[u32],
    out: &mut [f32],
) {
    let num_heads = spec.num_heads.get();
    let nope_dim = spec.qk_nope_head_dim;
    let rope_dim = spec.qk_rope_head_dim;
    let qk_head_dim = nope_dim + rope_dim;
    let v_head_dim = spec.v_head_dim;
    let kv_lora_rank = spec.kv_lora_rank;
    let latent_cache_dim = kv_lora_rank + rope_dim;
    let head_proj_stride = nope_dim + v_head_dim;

    assert_eq!(q.len(), num_heads * qk_head_dim);
    assert_eq!(kv_cache.len(), seq_len * latent_cache_dim);
    assert_eq!(kv_b_proj.len(), num_heads * head_proj_stride * kv_lora_rank);
    assert_eq!(out.len(), num_heads * v_head_dim);

    let scale = f32::from(u16::try_from(qk_head_dim).unwrap_or(192)).powf(-0.5);
    let active_len = selected_positions.len();
    if active_len == 0 {
        out.fill(0.0);
        return;
    }

    for (h, (q_head, out_head)) in q
        .chunks_exact(qk_head_dim)
        .zip(out.chunks_exact_mut(v_head_dim))
        .enumerate()
        .take(num_heads)
    {
        let (unrotated_q, pe_q) = q_head.split_at(nope_dim);

        let k_proj_base = h * head_proj_stride;
        let v_proj_base = k_proj_base + nope_dim;

        // 1. Absorb W_UK^(h) into query: qc[k] = sum_i unrotated_q[i] * kv_b_proj[k_proj_base + i, k]
        let mut qc = vec![0.0_f32; kv_lora_rank];
        for (k, qc_val) in qc.iter_mut().enumerate() {
            let mut dot = 0.0_f32;
            for (i, &uq) in unrotated_q.iter().enumerate() {
                if let Some(&w_val) = kv_b_proj.get((k_proj_base + i) * kv_lora_rank + k) {
                    dot += uq * w_val;
                }
            }
            *qc_val = dot;
        }

        // 2. Score only the selected positions s in I_t
        let mut scores = vec![0.0_f32; active_len];
        let mut max_score = -1e30_f32;
        for (score_slot, &pos_u32) in scores.iter_mut().zip(selected_positions.iter()) {
            let t = pos_u32 as usize;
            let Some(cache_row) = kv_cache.get(t * latent_cache_dim..(t + 1) * latent_cache_dim)
            else {
                continue;
            };
            let (c_t, k_pe_t) = cache_row.split_at(kv_lora_rank);

            let mut dot = 0.0_f32;
            for (&qc_k, &c_k) in qc.iter().zip(c_t.iter()) {
                dot += qc_k * c_k;
            }
            for (&pe_j, &k_pe_j) in pe_q.iter().zip(k_pe_t.iter()) {
                dot += pe_j * k_pe_j;
            }
            let s = dot * scale;
            *score_slot = s;
            if s > max_score {
                max_score = s;
            }
        }

        // 3. Softmax over I_t
        let mut sum_exp = 0.0_f32;
        for s in &mut scores {
            let exp_s = (*s - max_score).exp();
            *s = exp_s;
            sum_exp += exp_s;
        }
        let inv_sum_exp = 1.0_f32 / (sum_exp + 1e-20_f32);
        for s in &mut scores {
            *s *= inv_sum_exp;
        }

        // 4. Weighted latent sum over I_t
        let mut c_weighted = vec![0.0_f32; kv_lora_rank];
        for (&w, &pos_u32) in scores.iter().zip(selected_positions.iter()) {
            let t = pos_u32 as usize;
            let Some(c_t) = kv_cache.get(t * latent_cache_dim..t * latent_cache_dim + kv_lora_rank)
            else {
                continue;
            };
            for (cw, &ct) in c_weighted.iter_mut().zip(c_t.iter()) {
                *cw += w * ct;
            }
        }

        // 5. Project weighted latent to V head output
        for (i, out_slot) in out_head.iter_mut().enumerate() {
            let v_row = (v_proj_base + i) * kv_lora_rank;
            let mut val = 0.0_f32;
            for (k, &cw) in c_weighted.iter().enumerate() {
                if let Some(&w_val) = kv_b_proj.get(v_row + k) {
                    val += w_val * cw;
                }
            }
            *out_slot = val;
        }
    }
}

type DsaKernelPair = (Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>);

/// Optional custom partial/scaled `RoPE` configuration for [`DsaLightningIndexer`].
#[derive(Debug, Clone)]
pub struct DsaCustomRope {
    /// Partial rotary dimension (`<= index_head_dim`).
    pub rotary_dim: usize,
    /// `RoPE` pairing style (`Interleaved` or `Neox`).
    pub style: flm_common::RopeStyle,
    /// Custom inverse frequency table (`YaRN` / `Linear` / `Llama3`).
    pub inv_freqs: Vec<f32>,
    /// `cos` / `sin` magnitude multiplier (`1.0` unless scaled).
    pub attention_scaling: f32,
    /// Per-device upload cache of `inv_freqs`.
    pub(crate) device_inv_freqs: crate::modules::gqa::rope_cache::DeviceInvFreqs,
}

/// DeepSeek-V3.2 / V4 Dynamic Sparse Attention (`DSA`) Lightning Indexer module (`L137.C.2`).
#[derive(Debug, Clone)]
pub struct DsaLightningIndexer {
    /// Indexer specification (`index_n_heads`, `index_head_dim`, `index_topk`).
    pub spec: DsaSpec,
    /// Query indexer projection `wq_b` (`d_{q,lora} -> H_I * d_I`).
    pub wq_b: QuantLinear,
    /// Key indexer projection `wk` (`d_model -> d_I`).
    pub wk: QuantLinear,
    /// Key `RMSNorm` `k_norm` (`d_I`).
    pub k_norm: RmsNorm,
    /// Per-head query weight projection `weights_proj` (`d_model -> H_I`).
    pub weights_proj: QuantLinear,
    /// `RoPE` base frequency `theta`.
    pub rope_theta: f64,
    /// Optional heap-boxed custom partial/scaled `RoPE` (`GigaChat4` uses `qk_rope_head_dim` + `Neox` + `YaRN`).
    pub custom_rope: Option<Box<DsaCustomRope>>,
    /// Cached compiled compute kernels for score and topk selection.
    pub cached_kernels: Arc<Mutex<Option<DsaKernelPair>>>,
}

impl DsaLightningIndexer {
    /// Construct a new [`DsaLightningIndexer`].
    #[must_use]
    pub fn new(
        spec: DsaSpec,
        wq_b: QuantLinear,
        wk: QuantLinear,
        k_norm: RmsNorm,
        weights_proj: QuantLinear,
        rope_theta: f64,
    ) -> Self {
        Self {
            spec,
            wq_b,
            wk,
            k_norm,
            weights_proj,
            rope_theta,
            custom_rope: None,
            cached_kernels: Arc::new(Mutex::new(None)),
        }
    }

    /// Configure custom partial/scaled `RoPE` (`GigaChat4` uses `qk_rope_head_dim` + `Neox` + `YaRN`).
    #[must_use]
    pub fn with_rope_spec(
        mut self,
        rotary_dim: usize,
        rope: &flm_common::RopeSpec,
        style: flm_common::RopeStyle,
    ) -> Self {
        let clamped_dim = rotary_dim.min(self.spec.index_head_dim as usize).max(2);
        self.rope_theta = rope.theta;
        self.custom_rope = Some(Box::new(DsaCustomRope {
            rotary_dim: clamped_dim,
            style,
            inv_freqs: flm_ops::kernels::rope::compute_rope_inv_freq(
                clamped_dim,
                rope.theta,
                &rope.scaling,
            ),
            attention_scaling: flm_ops::kernels::rope::rope_attention_scaling(&rope.scaling),
            device_inv_freqs: crate::modules::gqa::rope_cache::DeviceInvFreqs::default(),
        }));
        self
    }

    /// Returns cached compiled `(dsa_index_score, dsa_topk_select)` compute kernels on `device`,
    /// compiling them on first call (`L140.B.3`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if shader compilation fails or lock is poisoned.
    pub fn get_or_compile_kernels(&self, device: &dyn ComputeDevice) -> Result<DsaKernelPair> {
        let mut guard = self
            .cached_kernels
            .lock()
            .map_err(|e| Error::Compute(format!("dsa cached_kernels lock poisoned: {e}")))?;
        let existing = guard
            .as_ref()
            .map(|(score, topk)| (Arc::clone(score), Arc::clone(topk)));
        if let Some(pair) = existing {
            return Ok(pair);
        }
        let score = compile_dsa_index_score_kernel(device)?;
        let topk = compile_dsa_topk_select_kernel(device)?;
        *guard = Some((Arc::clone(&score), Arc::clone(&topk)));
        drop(guard);
        Ok((score, topk))
    }

    /// Create a zero-initialized [`DsaLightningIndexer`] for testing and scaffolding.
    #[must_use]
    pub fn zeros(hidden_size: usize, q_lora_rank: usize, spec: DsaSpec, rope_theta: f64) -> Self {
        use crate::constants::QUANT_GROUP_SIZE;
        let q_idx_dim = spec.query_total_dim();
        let k_idx_dim = spec.key_dim();
        let n_heads = spec.index_n_heads as usize;
        let group = QUANT_GROUP_SIZE
            .min(hidden_size.max(1))
            .min(q_lora_rank.max(1));
        Self {
            spec,
            wq_b: QuantLinear::zeros_with_group_size(q_lora_rank, q_idx_dim, group),
            wk: QuantLinear::zeros_with_group_size(hidden_size, k_idx_dim, group),
            k_norm: RmsNorm::unity(k_idx_dim),
            weights_proj: QuantLinear::zeros_with_group_size(hidden_size, n_heads, group),
            rope_theta,
            custom_rope: None,
            cached_kernels: Arc::new(Mutex::new(None)),
        }
    }

    fn apply_interleaved_rope(&self, pos: usize, vec: &mut [f32]) {
        let head_dim = (match usize::try_from(self.spec.index_head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 128,
        })
        .max(2);
        let rotary_dim = self
            .custom_rope
            .as_deref()
            .map_or(head_dim, |c| c.rotary_dim)
            .min(head_dim);
        let pos_hi = match u16::try_from(pos.div_euclid(65_536)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let pos_lo = match u16::try_from(pos.rem_euclid(65_536)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let pos_f32 = f32::from(pos_hi).mul_add(65_536.0_f32, f32::from(pos_lo));
        let theta_f64 = if self.rope_theta >= 1.0 && self.rope_theta <= 10_000_000.0 {
            self.rope_theta
        } else {
            10_000.0_f64
        };
        let owned_freq;
        let inv_freq: &[f32] = if let Some(custom) = self.custom_rope.as_deref() {
            &custom.inv_freqs
        } else {
            owned_freq = flm_ops::kernels::rope::compute_inv_freq_standard(rotary_dim, theta_f64);
            &owned_freq
        };
        let scale = self
            .custom_rope
            .as_deref()
            .map_or(1.0_f32, |c| c.attention_scaling);
        let style = self
            .custom_rope
            .as_deref()
            .map_or(flm_common::RopeStyle::Interleaved, |c| c.style);
        match style {
            flm_common::RopeStyle::Interleaved => {
                let start = head_dim.saturating_sub(rotary_dim);
                if let Some(rot) = vec.get_mut(start..start + rotary_dim) {
                    for ([v_even, v_odd], &freq) in
                        rot.as_chunks_mut::<2>().0.iter_mut().zip(inv_freq.iter())
                    {
                        let angle = pos_f32 * freq;
                        let cos = angle.cos() * scale;
                        let sin = angle.sin() * scale;
                        let old_even = *v_even;
                        let old_odd = *v_odd;
                        *v_even = old_even * cos - old_odd * sin;
                        *v_odd = old_even * sin + old_odd * cos;
                    }
                }
            }
            flm_common::RopeStyle::Neox => {
                let half = rotary_dim.div_euclid(2);
                if let Some(rot) = vec.get_mut(..rotary_dim)
                    && let Some((first, second)) = rot.split_at_mut_checked(half)
                {
                    for ((a, b), &freq) in first.iter_mut().zip(second).zip(inv_freq.iter()) {
                        let angle = pos_f32 * freq;
                        let cos = angle.cos() * scale;
                        let sin = angle.sin() * scale;
                        let old_a = *a;
                        let old_b = *b;
                        *a = old_a * cos - old_b * sin;
                        *b = old_a * sin + old_b * cos;
                    }
                }
            }
        }
    }

    /// Project the current token's `x` and normalized `q_latent` into `(q_idx, w_head, k_idx)` with
    /// interleaved `RoPE` applied at position `pos`.
    #[must_use]
    pub fn project_query_and_key(
        &self,
        x: &[f32],
        q_latent: &[f32],
        pos: usize,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n_heads = self.spec.index_n_heads as usize;
        let head_dim = self.spec.index_head_dim as usize;
        let mut q_idx = vec![0.0_f32; n_heads * head_dim];
        self.wq_b.forward(q_latent, &mut q_idx);
        for q_head in q_idx.chunks_exact_mut(head_dim) {
            self.apply_interleaved_rope(pos, q_head);
        }

        let mut k_idx = vec![0.0_f32; head_dim];
        self.wk.forward(x, &mut k_idx);
        self.k_norm.forward_inplace(&mut k_idx);
        self.apply_interleaved_rope(pos, &mut k_idx);

        let mut w_head = vec![0.0_f32; n_heads];
        self.weights_proj.forward(x, &mut w_head);

        (q_idx, w_head, k_idx)
    }

    /// Project `(q_idx, w_head, k_idx)` at `pos`, append `k_idx` to `indexer_cache`, score all
    /// cached positions `[0..=pos]`, and return `(scores, selected_positions)`.
    pub fn step_and_select_positions(
        &self,
        x: &[f32],
        q_latent: &[f32],
        pos: usize,
        indexer_cache: &mut IndexerKvCache,
    ) -> (Vec<f32>, Vec<u32>) {
        let (q_idx, w_head, k_idx) = self.project_query_and_key(x, q_latent, pos);
        indexer_cache.push(&k_idx);
        let scores = dsa_index_score(&self.spec, &q_idx, &w_head, indexer_cache);
        let selected = dsa_topk_select(&scores, self.spec.index_topk);
        (scores, selected)
    }
}

impl MlaAttention {
    /// Attach a [`DsaLightningIndexer`] to this MLA layer (`L137.C.2`).
    #[must_use]
    pub fn with_dsa_indexer(mut self, indexer: DsaLightningIndexer) -> Self {
        self.dsa_indexer = Some(indexer);
        self
    }

    /// Set or clear the [`DsaLightningIndexer`] on this MLA layer (`L137.C.2`).
    pub fn set_dsa_indexer(&mut self, indexer: Option<DsaLightningIndexer>) {
        self.dsa_indexer = indexer;
    }

    /// Return a reference to the attached [`DsaLightningIndexer`], if configured (`L137.C.2`).
    #[must_use]
    pub const fn dsa_indexer(&self) -> Option<&DsaLightningIndexer> {
        self.dsa_indexer.as_ref()
    }

    /// Execute absorbed MLA attention strictly over the sparse position subset `selected_positions` ($\mathcal{I}_t$) (`L137.C.2`).
    ///
    /// When `selected_positions == [0, 1, ..., cache.len() - 1]` ($k_{\mathrm{idx}} \ge t$), executes the
    /// exact same floating-point operations in the exact same order as dense `attend_absorbed_into`,
    /// yielding `0 ULP` bit-identical output.
    pub fn attend_sparse_absorbed_into(
        &self,
        q: &[f32],
        cache: &MlaKvCache,
        selected_positions: &[u32],
        attn_out: &mut [f32],
    ) {
        let mut unpacked = Vec::new();
        let all_views = self.cache_views(cache, &mut unpacked);
        let views = gather_sparse_mla_latents(&all_views, selected_positions);
        let active_len = views.len();
        attn_out.fill(0.0);
        if active_len == 0 {
            return;
        }

        let head_kv_stride = self.qk_nope_head_dim + self.v_head_dim;
        let kv_rank = self.kv_a_layernorm.dim;
        let mut scores = vec![0.0_f32; active_len];
        let mut q_c = vec![0.0_f32; kv_rank];
        let mut c_weighted = vec![0.0_f32; kv_rank];
        let mut row_buf = vec![0.0_f32; kv_rank];

        for (h, (q_head, out_slice)) in q
            .chunks_exact(self.qk_head_dim)
            .zip(attn_out.chunks_exact_mut(self.v_head_dim))
            .enumerate()
        {
            let (q_non_rotary, q_rope) = q_head.split_at(self.qk_nope_head_dim);
            let head_offset = h * head_kv_stride;

            // 1. Preproject query into latent space: q_c = q_non_rotary @ W_UK^(h)
            q_c.fill(0.0);
            for (i, &q_val) in q_non_rotary.iter().enumerate() {
                if q_val.abs() <= f32::EPSILON {
                    continue;
                }
                self.kv_b_proj.dequant_row(head_offset + i, &mut row_buf);
                for (qc_elem, &w_elem) in q_c.iter_mut().zip(row_buf.iter()) {
                    *qc_elem += q_val * w_elem;
                }
            }

            // 2. Compute attention scores in latent + RoPE space over gathered views
            for (idx, entry) in views.iter().enumerate() {
                let dot_latent: f32 = q_c.iter().zip(entry.latent).map(|(a, b)| a * b).sum();
                let dot_rotary: f32 = q_rope.iter().zip(entry.k_pe).map(|(a, b)| a * b).sum();
                if let Some(score) = scores.get_mut(idx) {
                    *score = (dot_latent + dot_rotary) * self.scale;
                }
            }

            // 3. Softmax over gathered positions
            let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0_f32;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0_f32 / (sum_exp + 1e-9_f32);
            for s in &mut scores {
                *s *= inv_sum;
            }

            // 4. Accumulate weighted latent state c_weighted = sum_{idx in I_t} softmax_idx * latent_idx
            c_weighted.fill(0.0);
            for (idx, &weight) in scores.iter().enumerate() {
                if let Some(entry) = views.get(idx) {
                    for (cw_elem, &lat_elem) in c_weighted.iter_mut().zip(entry.latent) {
                        *cw_elem += weight * lat_elem;
                    }
                }
            }

            // 5. Output projection: out = W_UV^(h) @ c_weighted
            let v_offset = head_offset + self.qk_nope_head_dim;
            self.kv_b_proj
                .forward_row_range(v_offset, self.v_head_dim, &c_weighted, out_slice);
        }
    }

    /// Single-token decode forward pass using the attached [`DsaLightningIndexer`] and [`IndexerKvCache`] (`L137.C.2`).
    ///
    /// Returns the selected top-$k_{\mathrm{idx}}$ position list $\mathcal{I}_t$.
    ///
    /// # Panics
    /// Panics if `x.len() != self.hidden_size` or `out.len() != self.hidden_size`.
    pub fn forward_with_dsa(
        &self,
        x: &[f32],
        pos: usize,
        cache: &mut MlaKvCache,
        indexer_cache: &mut IndexerKvCache,
        out: &mut [f32],
    ) -> Vec<u32> {
        assert_eq!(x.len(), self.hidden_size, "MLA input dimension mismatch");
        assert_eq!(out.len(), self.hidden_size, "MLA output dimension mismatch");

        let rope_pairs = self.qk_rope_head_dim >> 1;
        let mut rope_cos_sin = vec![(0.0_f32, 0.0_f32); rope_pairs];
        self.fill_rope_cos_sin(pos, &mut rope_cos_sin);

        let q_lat_dim = self.q_a_layernorm.dim;
        let mut q_latent = vec![0.0_f32; q_lat_dim];
        self.q_a_proj.forward(x, &mut q_latent);
        self.q_a_layernorm.forward_inplace(&mut q_latent);

        let q_out_dim = self.num_heads * self.qk_head_dim;
        let mut q = vec![0.0_f32; q_out_dim];
        self.q_b_proj.forward(&q_latent, &mut q);
        if let Some(ref lora) = self.q_b_lora {
            lora.apply(&q_latent, &mut q);
        }
        for head_chunk in q.chunks_exact_mut(self.qk_head_dim) {
            if let Some(rope_slice) = head_chunk.get_mut(self.qk_nope_head_dim..self.qk_head_dim) {
                Self::apply_rope_with_cos_sin_style(self.rope_style(), rope_slice, &rope_cos_sin);
            }
        }

        let latent_cache_dim = self.kv_a_layernorm.dim + self.qk_rope_head_dim;
        let mut compressed = vec![0.0_f32; latent_cache_dim];
        self.kv_a_proj_with_mqa.forward(x, &mut compressed);
        let (kv_latent, k_pe) = compressed.split_at_mut(self.kv_a_layernorm.dim);
        self.kv_a_layernorm.forward_inplace(kv_latent);
        Self::apply_rope_with_cos_sin_style(self.rope_style(), k_pe, &rope_cos_sin);
        cache.push(kv_latent, k_pe);

        let selected_positions = if let Some(ref indexer) = self.dsa_indexer {
            indexer
                .step_and_select_positions(x, &q_latent, pos, indexer_cache)
                .1
        } else {
            let mut all = Vec::with_capacity(cache.len());
            let mut pos_u32 = 0_u32;
            for _ in 0..cache.len() {
                all.push(pos_u32);
                pos_u32 = pos_u32.saturating_add(1);
            }
            all
        };

        let total_v_dim = self.num_heads * self.v_head_dim;
        let mut attn_out = vec![0.0_f32; total_v_dim];
        self.attend_sparse_absorbed_into(&q, cache, &selected_positions, &mut attn_out);

        if let Some(ref g_proj) = self.g_proj {
            let mut gate_logits = vec![0.0_f32; g_proj.out_features];
            g_proj.forward(x, &mut gate_logits);
            if let Some(ref lora) = self.g_lora {
                lora.apply(x, &mut gate_logits);
            }
            self.apply_output_gate_cpu(&gate_logits, &mut attn_out);
        }

        self.dense.forward(&attn_out, out);
        if let Some(ref lora) = self.dense_lora {
            lora.apply(&attn_out, out);
        }

        selected_positions
    }
}

pub use super::dsa_gpu::*;
