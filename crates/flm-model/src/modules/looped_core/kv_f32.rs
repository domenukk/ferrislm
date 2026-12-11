//! Exact `f32` per-logical-layer KV bank and shared query validation/scaling helpers
//! (`Track L198.B`).

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};

use super::attn_rel::{DynamicRelPosBias, log_pos_temperature_scale};
use crate::arch::inkling::InklingLoopConfig;

pub(super) const ZERO_USIZE: usize = 0;
pub(super) const ONE_USIZE: usize = 1;
pub(super) const ZERO_F32: f32 = 0.0;
pub(super) const ZERO_F64: f64 = 0.0;
pub(super) const ONE_F32: f32 = 1.0;
pub(super) const ONE_F64: f64 = 1.0;

#[inline]
pub(super) const fn shape_err(msg: String) -> Error {
    Error::InvalidShape(msg)
}

#[inline]
pub(super) const fn arg_err(msg: String) -> Error {
    Error::InvalidArgument(msg)
}

#[inline]
pub(super) fn checked_mul(lhs: usize, rhs: usize, label: &str) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| shape_err(format!("{label} overflow ({lhs} * {rhs})")))
}

/// Shared attention query parameters for attending over a single logical layer's KV cache.
#[derive(Debug, Clone, Copy)]
pub struct LoopedAttentionQuery<'a> {
    /// Zero-based logical layer index (`0..logical_layer_count()`).
    pub logical_layer: usize,
    /// Query head count (`num_attention_heads` or `swa_num_attention_heads`).
    pub q_heads: usize,
    /// Per-head dimension (`head_dim` or `swa_head_dim`).
    pub head_dim: usize,
    /// Query activation slice `[q_heads * head_dim]`.
    pub q: &'a [f32],
    /// Projected relative query slice `[q_heads * d_rel]`.
    pub rel_q: &'a [f32],
    /// Dynamic shift-invariant relative position bias parameters.
    pub rel_bias: &'a DynamicRelPosBias,
    /// Absolute causal query token position (`0`-based).
    pub query_pos: usize,
    /// Maximum inclusive key token position visible (`<= query_pos`).
    pub max_key_pos_inclusive: usize,
    /// `log(pos)` temperature scaling floor (`log_scaling_n_floor`).
    pub log_scaling_n_floor: usize,
    /// `log(pos)` temperature scaling slope (`log_scaling_alpha`).
    pub log_scaling_alpha: f32,
    /// Optional per-query-head explicit attention sink logit (`[q_heads]`).
    pub sink_logits: Option<&'a [f32]>,
}

/// Exact `f32` KV cache for one unrolled logical layer (`prelude`, `core pass p`, or `coda`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoopedF32KvLayer {
    logical_layer: usize,
    kv_heads: usize,
    head_dim: usize,
    sliding_window: Option<usize>,
    keys: Vec<f32>,
    values: Vec<f32>,
    token_count: usize,
}

impl LoopedF32KvLayer {
    /// Creates an empty exact `f32` KV cache for `logical_layer`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `kv_heads == 0`, `head_dim == 0`, or `sliding_window == Some(0)`.
    pub fn new(
        logical_layer: usize,
        kv_heads: usize,
        head_dim: usize,
        sliding_window: Option<usize>,
    ) -> Result<Self> {
        if kv_heads == ZERO_USIZE || head_dim == ZERO_USIZE {
            return Err(shape_err(
                "LoopedF32KvLayer requires non-zero kv_heads and head_dim".to_owned(),
            ));
        }
        if sliding_window == Some(ZERO_USIZE) {
            return Err(shape_err(
                "LoopedF32KvLayer sliding_window must be > 0".to_owned(),
            ));
        }
        Ok(Self {
            logical_layer,
            kv_heads,
            head_dim,
            sliding_window,
            keys: Vec::new(),
            values: Vec::new(),
            token_count: ZERO_USIZE,
        })
    }

    /// Appends one `(k_f32, v_f32)` row (`[kv_heads * head_dim]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on length mismatch.
    pub fn append_token(&mut self, k_f32: &[f32], v_f32: &[f32]) -> Result<()> {
        let row_dim = checked_mul(self.kv_heads, self.head_dim, "f32 kv row_dim")?;
        if k_f32.len() != row_dim || v_f32.len() != row_dim {
            return Err(shape_err(format!(
                "f32 KV token mismatch on logical layer {}: k={}, v={}, expected {row_dim}",
                self.logical_layer,
                k_f32.len(),
                v_f32.len()
            )));
        }
        self.keys.extend_from_slice(k_f32);
        self.values.extend_from_slice(v_f32);
        self.token_count += ONE_USIZE;
        Ok(())
    }

    /// Number of stored tokens in this logical layer.
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.token_count
    }

    /// Flat `[token_count, kv_heads * head_dim]` key buffer.
    #[must_use]
    pub fn keys(&self) -> &[f32] {
        &self.keys
    }

    /// Flat `[token_count, kv_heads * head_dim]` value buffer.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Clears stored keys and values.
    pub fn reset(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.token_count = ZERO_USIZE;
    }

    pub(super) fn attend(&self, query: &LoopedAttentionQuery<'_>, out: &mut [f32]) -> Result<()> {
        validate_query_geometry(query, self.kv_heads, self.head_dim, out.len())?;
        if self.token_count == ZERO_USIZE || query.max_key_pos_inclusive >= self.token_count {
            return Err(arg_err(format!(
                "logical layer {} has {} tokens, cannot attend up to {}",
                self.logical_layer, self.token_count, query.max_key_pos_inclusive
            )));
        }
        let end_exclusive = query.max_key_pos_inclusive + ONE_USIZE;
        let start_pos = match self.sliding_window {
            Some(win) => end_exclusive.saturating_sub(win),
            None => ZERO_USIZE,
        };
        let attn_scale = compute_effective_attn_scale(
            self.head_dim,
            query.query_pos,
            query.log_scaling_n_floor,
            query.log_scaling_alpha,
        )?;
        let group_size = query.q_heads.div_euclid(self.kv_heads);
        let row_dim = checked_mul(self.kv_heads, self.head_dim, "f32 kv row_dim")?;
        let mut logits = Vec::with_capacity(end_exclusive - start_pos);

        for qh in ZERO_USIZE..query.q_heads {
            let kvh = qh.div_euclid(group_size);
            let q_slice = head_slice(query.q, qh, self.head_dim, "q")?;
            let out_slice = head_slice_mut(out, qh, self.head_dim, "attn_out")?;
            logits.clear();
            let mut max_logit = sink_for_head(query.sink_logits, qh)?;
            for key_pos in start_pos..end_exclusive {
                let k_base = key_pos * row_dim + kvh * self.head_dim;
                let k_slice = self
                    .keys
                    .get(k_base..k_base + self.head_dim)
                    .ok_or_else(|| shape_err("f32 key slice OOB".to_owned()))?;
                let mut dot = ZERO_F32;
                for (&qv, &kv) in q_slice.iter().zip(k_slice.iter()) {
                    dot += qv * kv;
                }
                let rel =
                    query
                        .rel_bias
                        .bias_for_positions(query.rel_q, qh, query.query_pos, key_pos)?;
                let score = dot * attn_scale + rel;
                if score > max_logit {
                    max_logit = score;
                }
                logits.push(score);
            }
            let inv_denom =
                normalize_softmax_logits(&mut logits, query.sink_logits, qh, max_logit)?;
            out_slice.fill(ZERO_F32);
            for (offset, &unnorm) in logits.iter().enumerate() {
                let prob = unnorm * inv_denom;
                let v_base = (start_pos + offset) * row_dim + kvh * self.head_dim;
                let v_slice = self
                    .values
                    .get(v_base..v_base + self.head_dim)
                    .ok_or_else(|| shape_err("f32 value slice OOB".to_owned()))?;
                for (dst, &vv) in out_slice.iter_mut().zip(v_slice.iter()) {
                    *dst += prob * vv;
                }
            }
        }
        Ok(())
    }
}

/// Complete exact `f32` KV bank across all `logical_layer_count()` unrolled logical layers.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopedF32KvBank {
    layers: Vec<LoopedF32KvLayer>,
}

impl LoopedF32KvBank {
    /// Allocates one distinct [`LoopedF32KvLayer`] per logical layer in `config`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid layer geometry.
    pub fn from_config(config: &InklingLoopConfig) -> Result<Self> {
        let count = config.logical_layer_count();
        let mut layers = Vec::with_capacity(count);
        for logical_idx in ZERO_USIZE..count {
            let is_local = config
                .is_logical_layer_local(logical_idx)
                .map_err(|err| Error::Config(err.to_string()))?;
            let (kv_heads, head_dim, window) = if is_local {
                (
                    config.swa_num_key_value_heads,
                    config.swa_head_dim,
                    config.sliding_window_size,
                )
            } else {
                (config.num_key_value_heads, config.head_dim, None)
            };
            layers.push(LoopedF32KvLayer::new(
                logical_idx,
                kv_heads,
                head_dim,
                window,
            )?);
        }
        Ok(Self { layers })
    }

    /// Number of logical layers managed by this bank.
    #[must_use]
    pub const fn logical_layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Borrows the exact `f32` cache for `logical_layer`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `logical_layer >= logical_layer_count()`.
    pub fn layer(&self, logical_layer: usize) -> Result<&LoopedF32KvLayer> {
        self.layers.get(logical_layer).ok_or_else(|| {
            arg_err(format!(
                "logical layer {logical_layer} out of bounds (len={})",
                self.layers.len()
            ))
        })
    }

    /// Mutably borrows the exact `f32` cache for `logical_layer`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `logical_layer >= logical_layer_count()`.
    pub fn layer_mut(&mut self, logical_layer: usize) -> Result<&mut LoopedF32KvLayer> {
        let len = self.layers.len();
        self.layers.get_mut(logical_layer).ok_or_else(|| {
            arg_err(format!(
                "logical layer {logical_layer} out of bounds (len={len})"
            ))
        })
    }

    /// Resets all logical layers to zero tokens.
    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }
}

pub(super) fn validate_query_geometry(
    query: &LoopedAttentionQuery<'_>,
    kv_heads: usize,
    head_dim: usize,
    out_len: usize,
) -> Result<()> {
    if query.head_dim != head_dim
        || kv_heads == ZERO_USIZE
        || !query.q_heads.is_multiple_of(kv_heads)
    {
        return Err(shape_err(format!(
            "attention geometry mismatch: q_heads={}, kv_heads={kv_heads}, q_dim={}, cache_dim={head_dim}",
            query.q_heads, query.head_dim
        )));
    }
    let expected_q = checked_mul(query.q_heads, head_dim, "q len")?;
    if query.q.len() != expected_q || out_len != expected_q {
        return Err(shape_err(format!(
            "q/out len mismatch: q={}, out={out_len}, expected {expected_q}",
            query.q.len()
        )));
    }
    if let Some(sinks) = query.sink_logits
        && sinks.len() != query.q_heads
    {
        return Err(shape_err(format!(
            "sink_logits len {} != q_heads {}",
            sinks.len(),
            query.q_heads
        )));
    }
    Ok(())
}

pub(super) fn compute_effective_attn_scale(
    head_dim: usize,
    query_pos: usize,
    n_floor: usize,
    alpha: f32,
) -> Result<f32> {
    let hd_u32 = u32::try_from(head_dim)
        .map_err(|err| arg_err(format!("head_dim {head_dim} exceeds u32: {err}")))?;
    let base_scale = f64_to_f32_lossy(ONE_F64 / f64::from(hd_u32).sqrt(), ONE_F32);
    let log_scale = log_pos_temperature_scale(query_pos, n_floor, alpha)?;
    Ok(base_scale * log_scale)
}

pub(super) fn head_slice<'a>(
    buf: &'a [f32],
    head: usize,
    head_dim: usize,
    label: &str,
) -> Result<&'a [f32]> {
    let start = checked_mul(head, head_dim, label)?;
    buf.get(start..start + head_dim)
        .ok_or_else(|| shape_err(format!("{label} head {head} out of bounds")))
}

pub(super) fn head_slice_mut<'a>(
    buf: &'a mut [f32],
    head: usize,
    head_dim: usize,
    label: &str,
) -> Result<&'a mut [f32]> {
    let start = checked_mul(head, head_dim, label)?;
    buf.get_mut(start..start + head_dim)
        .ok_or_else(|| shape_err(format!("{label} head {head} out of bounds")))
}

pub(super) fn sink_for_head(sink_logits: Option<&[f32]>, head: usize) -> Result<f32> {
    match sink_logits {
        Some(sinks) => sinks
            .get(head)
            .copied()
            .ok_or_else(|| shape_err("sink_logits head OOB".to_owned())),
        None => Ok(f32::NEG_INFINITY),
    }
}

pub(super) fn normalize_softmax_logits(
    logits: &mut [f32],
    sink_logits: Option<&[f32]>,
    head: usize,
    max_logit: f32,
) -> Result<f32> {
    let mut denom = match sink_logits {
        Some(sinks) => {
            let sink = *sinks
                .get(head)
                .ok_or_else(|| shape_err("sink_logits head OOB".to_owned()))?;
            f64::from(sink - max_logit).exp()
        }
        None => ZERO_F64,
    };
    for slot in logits.iter_mut() {
        let exp_val = f64::from(*slot - max_logit).exp();
        denom += exp_val;
        *slot = f64_to_f32_lossy(exp_val, ZERO_F32);
    }
    if !denom.is_finite() || denom <= ZERO_F64 {
        return Err(Error::NanPoisoning(
            "attention softmax denominator became non-positive or non-finite".to_owned(),
        ));
    }
    Ok(f64_to_f32_lossy(ONE_F64 / denom, ZERO_F32))
}
