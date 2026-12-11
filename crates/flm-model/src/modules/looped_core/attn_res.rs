//! Depth-wise inter-block residual attention (`AttnRes`, `Track L198.B`).
//!
//! Maintains committed block representations `[V_0, V_1, ...]` plus the active intra-block
//! partial residual sum and aggregates them via learned depth-wise softmax attention over
//! RMS-normalized keys so depth weights strictly sum to `1.0`.

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};

use crate::arch::inkling::AttnResConfig;

const ZERO_USIZE: usize = 0;
const ONE_USIZE: usize = 1;
const ZERO_F32: f32 = 0.0;
const ZERO_F64: f64 = 0.0;
const ONE_F32: f32 = 1.0;
const ONE_F64: f64 = 1.0;

#[inline]
const fn shape_err(msg: String) -> Error {
    Error::InvalidShape(msg)
}

#[inline]
const fn arg_err(msg: String) -> Error {
    Error::InvalidArgument(msg)
}

#[inline]
fn checked_mul(lhs: usize, rhs: usize, label: &str) -> Result<usize> {
    lhs.checked_mul(rhs)
        .ok_or_else(|| shape_err(format!("{label} overflow ({lhs} * {rhs})")))
}

fn hidden_inv_sqrt(hidden_size: usize) -> Result<f32> {
    let h_u32 = u32::try_from(hidden_size)
        .map_err(|err| arg_err(format!("hidden_size ({hidden_size}) exceeds u32: {err}")))?;
    Ok(f64_to_f32_lossy(ONE_F64 / f64::from(h_u32).sqrt(), ONE_F32))
}

/// Learned depth-wise residual attention query vectors across all unrolled logical layers.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnResWeights {
    /// Model hidden dimension.
    pub hidden_size: usize,
    /// Number of unrolled logical layers (`logical_layer_count()`).
    pub logical_layers: usize,
    /// Flattened `[logical_layers, hidden_size]` queries entering attention sub-layers.
    pub attn_queries: Vec<f32>,
    /// Flattened `[logical_layers, hidden_size]` queries entering MLP/MoE sub-layers.
    pub mlp_queries: Vec<f32>,
    /// Final `[hidden_size]` query before final `RMSNorm` / unembedding.
    pub output_query: Vec<f32>,
}

impl AttnResWeights {
    /// Constructs and validates [`AttnResWeights`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on zero/mismatched tensor sizes or [`Error::InvalidArgument`]
    /// on non-finite query vectors.
    pub fn new(
        hidden_size: usize,
        logical_layers: usize,
        attn_queries: Vec<f32>,
        mlp_queries: Vec<f32>,
        output_query: Vec<f32>,
    ) -> Result<Self> {
        let weights = Self {
            hidden_size,
            logical_layers,
            attn_queries,
            mlp_queries,
            output_query,
        };
        weights.validate()?;
        Ok(weights)
    }

    /// Validates dimensions and finiteness of all depth query vectors.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`].
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == ZERO_USIZE || self.logical_layers == ZERO_USIZE {
            return Err(shape_err(format!(
                "AttnResWeights requires non-zero hidden_size ({}) and logical_layers ({})",
                self.hidden_size, self.logical_layers
            )));
        }
        let table_len = checked_mul(self.logical_layers, self.hidden_size, "attn_res queries")?;
        if self.attn_queries.len() != table_len {
            return Err(shape_err(format!(
                "attn_queries len {} != expected {table_len}",
                self.attn_queries.len()
            )));
        }
        if self.mlp_queries.len() != table_len {
            return Err(shape_err(format!(
                "mlp_queries len {} != expected {table_len}",
                self.mlp_queries.len()
            )));
        }
        if self.output_query.len() != self.hidden_size {
            return Err(shape_err(format!(
                "output_query len {} != hidden_size {}",
                self.output_query.len(),
                self.hidden_size
            )));
        }
        if self.attn_queries.iter().any(|v| !v.is_finite())
            || self.mlp_queries.iter().any(|v| !v.is_finite())
            || self.output_query.iter().any(|v| !v.is_finite())
        {
            return Err(arg_err(
                "AttnResWeights contains non-finite query entries".to_owned(),
            ));
        }
        Ok(())
    }

    /// Borrows the attention-input query vector for `logical_layer`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `logical_layer >= logical_layers`.
    pub fn attn_query(&self, logical_layer: usize) -> Result<&[f32]> {
        slice_query(&self.attn_queries, self.hidden_size, logical_layer)
    }

    /// Borrows the MLP-input query vector for `logical_layer`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `logical_layer >= logical_layers`.
    pub fn mlp_query(&self, logical_layer: usize) -> Result<&[f32]> {
        slice_query(&self.mlp_queries, self.hidden_size, logical_layer)
    }
}

fn slice_query(table: &[f32], hidden_size: usize, logical_layer: usize) -> Result<&[f32]> {
    let start = checked_mul(logical_layer, hidden_size, "attn_res query start")?;
    let end = start
        .checked_add(hidden_size)
        .ok_or_else(|| shape_err("attn_res query end overflow".to_owned()))?;
    table.get(start..end).ok_or_else(|| {
        arg_err(format!(
            "attn_res logical_layer {logical_layer} out of bounds"
        ))
    })
}

/// Per-token depth history of committed block summaries plus the active partial block sum.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnResDepthHistory {
    hidden_size: usize,
    layers_per_block: usize,
    normalize_values: bool,
    rms_norm_eps: f64,
    committed_blocks: Vec<f32>,
    num_committed: usize,
    partial_block: Vec<f32>,
    has_partial_updates: bool,
    layers_in_current_block: usize,
}

impl AttnResDepthHistory {
    /// Initializes a token's depth history with initial embedding `embed_state` as block `0`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `embed_state` is empty or `layers_per_block == 0`, or
    /// [`Error::InvalidArgument`] if `rms_norm_eps` is invalid.
    pub fn new(config: AttnResConfig, rms_norm_eps: f64, embed_state: &[f32]) -> Result<Self> {
        if embed_state.is_empty() || config.layers_per_block == ZERO_USIZE {
            return Err(shape_err(
                "AttnResDepthHistory requires non-empty embed_state and layers_per_block > 0"
                    .to_owned(),
            ));
        }
        if !rms_norm_eps.is_finite() || rms_norm_eps <= ZERO_F64 {
            return Err(arg_err(format!(
                "AttnResDepthHistory requires finite rms_norm_eps > 0, got {rms_norm_eps}"
            )));
        }
        let hidden_size = embed_state.len();
        Ok(Self {
            hidden_size,
            layers_per_block: config.layers_per_block,
            normalize_values: config.normalize_values,
            rms_norm_eps,
            committed_blocks: embed_state.to_vec(),
            num_committed: ONE_USIZE,
            partial_block: vec![ZERO_F32; hidden_size],
            has_partial_updates: false,
            layers_in_current_block: ZERO_USIZE,
        })
    }

    /// Number of candidate depth entries currently visible to softmax aggregation.
    #[must_use]
    pub const fn candidate_count(&self) -> usize {
        if self.has_partial_updates {
            self.num_committed + ONE_USIZE
        } else {
            self.num_committed
        }
    }

    /// Number of committed completed blocks (including initial block `0`).
    #[must_use]
    pub const fn committed_block_count(&self) -> usize {
        self.num_committed
    }

    /// Accumulates a sub-layer delta (attention or MLP output) into the active partial block.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `delta.len() != hidden_size`.
    pub fn accumulate_delta(&mut self, delta: &[f32]) -> Result<()> {
        if delta.len() != self.hidden_size {
            return Err(shape_err(format!(
                "AttnRes delta len {} != hidden_size {}",
                delta.len(),
                self.hidden_size
            )));
        }
        for (dst, &val) in self.partial_block.iter_mut().zip(delta.iter()) {
            *dst += val;
        }
        self.has_partial_updates = true;
        Ok(())
    }

    /// Marks completion of one logical transformer layer, committing `partial_block` whenever
    /// `layers_per_block` logical layers have elapsed.
    pub fn finish_logical_layer(&mut self) {
        self.layers_in_current_block += ONE_USIZE;
        if self.layers_in_current_block >= self.layers_per_block && self.has_partial_updates {
            self.committed_blocks.extend_from_slice(&self.partial_block);
            self.num_committed += ONE_USIZE;
            self.partial_block.fill(ZERO_F32);
            self.has_partial_updates = false;
            self.layers_in_current_block = ZERO_USIZE;
        }
    }

    /// Computes normalized softmax depth attention weights for `query` (guaranteed strictly positive
    /// and summing to `1.0`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `query.len() != hidden_size`.
    pub fn compute_depth_weights(&self, query: &[f32]) -> Result<Vec<f32>> {
        if query.len() != self.hidden_size {
            return Err(shape_err(format!(
                "AttnRes query len {} != hidden_size {}",
                query.len(),
                self.hidden_size
            )));
        }
        let scale = hidden_inv_sqrt(self.hidden_size)?;
        let count = self.candidate_count();
        let mut scores = Vec::with_capacity(count);
        let mut max_score = f32::NEG_INFINITY;
        for cand_idx in ZERO_USIZE..count {
            let cand = self.candidate_slice(cand_idx)?;
            let inv_rms = compute_inv_rms(cand, self.rms_norm_eps)?;
            let mut dot = ZERO_F32;
            for (&q, &v) in query.iter().zip(cand.iter()) {
                dot += q * (v * inv_rms);
            }
            let s = dot * scale;
            if s > max_score {
                max_score = s;
            }
            scores.push(s);
        }
        let mut denom = ZERO_F64;
        for score in &mut scores {
            let e = f64::from(*score - max_score).exp();
            denom += e;
            *score = f64_to_f32_lossy(e, ZERO_F32);
        }
        if !denom.is_finite() || denom <= ZERO_F64 {
            return Err(Error::NanPoisoning(
                "AttnRes softmax denominator became non-positive or non-finite".to_owned(),
            ));
        }
        let inv_denom = f64_to_f32_lossy(ONE_F64 / denom, ZERO_F32);
        for weight in &mut scores {
            *weight *= inv_denom;
        }
        Ok(scores)
    }

    /// Aggregates depth candidates using `query`, writing the weighted representation into `out`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `query` or `out` mismatches `hidden_size`.
    pub fn aggregate_into(&self, query: &[f32], out: &mut [f32]) -> Result<()> {
        if out.len() != self.hidden_size {
            return Err(shape_err(format!(
                "AttnRes output len {} != hidden_size {}",
                out.len(),
                self.hidden_size
            )));
        }
        let weights = self.compute_depth_weights(query)?;
        out.fill(ZERO_F32);
        for (cand_idx, &alpha) in weights.iter().enumerate() {
            let cand = self.candidate_slice(cand_idx)?;
            let val_scale = if self.normalize_values {
                alpha * compute_inv_rms(cand, self.rms_norm_eps)?
            } else {
                alpha
            };
            for (dst, &v) in out.iter_mut().zip(cand.iter()) {
                *dst += val_scale * v;
            }
        }
        Ok(())
    }

    fn candidate_slice(&self, cand_idx: usize) -> Result<&[f32]> {
        if cand_idx < self.num_committed {
            let start = checked_mul(cand_idx, self.hidden_size, "attn_res block start")?;
            let end = start + self.hidden_size;
            self.committed_blocks
                .get(start..end)
                .ok_or_else(|| shape_err("AttnRes committed block OOB".to_owned()))
        } else if self.has_partial_updates && cand_idx == self.num_committed {
            Ok(&self.partial_block)
        } else {
            Err(arg_err(format!(
                "AttnRes candidate index {cand_idx} out of bounds (count={})",
                self.candidate_count()
            )))
        }
    }
}

fn compute_inv_rms(vec: &[f32], eps: f64) -> Result<f32> {
    let len_u32 = u32::try_from(vec.len())
        .map_err(|err| arg_err(format!("AttnRes vec len exceeds u32: {err}")))?;
    let mut sum_sq = ZERO_F64;
    for &x in vec {
        let xf = f64::from(x);
        sum_sq += xf * xf;
    }
    let inv = ONE_F64 / (sum_sq / f64::from(len_u32) + eps).sqrt();
    Ok(f64_to_f32_lossy(inv, ONE_F32))
}
