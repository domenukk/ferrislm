//! Gated delta product mixer of `Dory 2.0`: a gated `DeltaNet` whose state update is a product of
//! several Householder-like rank-one corrections per token.
//!
//! Reference: `build_gdp` in the `dory2` graph of `llama.cpp` (PR #32766).

use flm_common::{Error, Result};

use super::ops::{causal_conv_step, gated_group_rms_norm, silu, softplus};
use crate::modules::{
    dim_to_f32_checked, linear::QuantLinear, looped_core::gate_recurrence::stable_sigmoid,
};

/// Epsilon added to the squared length of keys and queries before normalization.
const KEY_NORM_EPS: f32 = 1e-6;

/// Head geometry of a [`DeltaProductMixer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeltaProductGeometry {
    /// Value heads, each with its own state matrix.
    pub value_heads: usize,
    /// Channels per value head.
    pub value_dim: usize,
    /// Key heads; each serves `value_heads / key_heads` value heads.
    pub key_heads: usize,
    /// Channels per key head.
    pub key_dim: usize,
    /// Rank-one corrections per token.
    pub householder: usize,
    /// Width of the causal depthwise convolution.
    pub conv_kernel: usize,
}

impl DeltaProductGeometry {
    /// Width of all value heads.
    #[must_use]
    pub const fn values(&self) -> usize {
        self.value_heads.saturating_mul(self.value_dim)
    }

    /// Width of all key heads.
    #[must_use]
    pub const fn keys(&self) -> usize {
        self.key_heads.saturating_mul(self.key_dim)
    }

    /// Convolved channels in order: `householder` value blocks, `householder` key blocks, query.
    #[must_use]
    pub const fn conv_dim(&self) -> usize {
        self.values()
            .saturating_add(self.keys())
            .saturating_mul(self.householder)
            .saturating_add(self.keys())
    }

    /// Elements of the convolution history.
    #[must_use]
    pub const fn conv_state_len(&self) -> usize {
        self.conv_dim()
            .saturating_mul(self.conv_kernel.saturating_sub(1))
    }

    /// Elements of the state matrices, `[value_heads, value_dim, key_dim]`.
    #[must_use]
    pub const fn state_len(&self) -> usize {
        self.values().saturating_mul(self.key_dim)
    }
}

/// Weights of a [`DeltaProductMixer`].
#[derive(Debug, Clone)]
pub struct DeltaProductWeights {
    /// `[keys, hidden]`.
    pub query: QuantLinear,
    /// `[householder * keys, hidden]`.
    pub key: QuantLinear,
    /// `[householder * values, hidden]`.
    pub value: QuantLinear,
    /// Output gate `[values, hidden]`.
    pub gate: QuantLinear,
    /// Decay projection `[value_heads, hidden]`.
    pub alpha: QuantLinear,
    /// Step-size projection `[householder * value_heads, hidden]`.
    pub beta: QuantLinear,
    /// Depthwise kernel `[conv_dim, conv_kernel]`, oldest tap first.
    pub conv: Vec<f32>,
    /// Decay projection bias per value head.
    pub dt_bias: Vec<f32>,
    /// Continuous-time decay `A = -exp(A_log)` per value head.
    pub decay: Vec<f32>,
    /// Gated norm scale `[values]`.
    pub norm: Vec<f32>,
    /// Gated norm epsilon.
    pub norm_eps: f32,
    /// `[hidden, values]`.
    pub out: QuantLinear,
}

/// Gated delta product mixer.
#[derive(Debug, Clone)]
pub struct DeltaProductMixer {
    geometry: DeltaProductGeometry,
    weights: DeltaProductWeights,
}

/// Projections of one token.
struct TokenInputs<'a> {
    convolved: &'a [f32],
    alpha: &'a [f32],
    beta: &'a [f32],
}

impl DeltaProductMixer {
    /// Validate `weights` against `geometry`.
    ///
    /// # Errors
    /// Returns [`Error`] if the geometry is degenerate or a weight has the wrong extent.
    pub fn new(geometry: DeltaProductGeometry, weights: DeltaProductWeights) -> Result<Self> {
        let g = &geometry;
        if g.state_len() == 0
            || g.key_heads == 0
            || g.householder == 0
            || g.conv_kernel == 0
            || !g.value_heads.is_multiple_of(g.key_heads)
        {
            return Err(Error::Config(format!(
                "invalid delta product geometry {g:?}"
            )));
        }
        let m = g.householder;
        let expected = [
            ("q_proj", weights.query.out_features, g.keys()),
            (
                "k_proj",
                weights.key.out_features,
                g.keys().saturating_mul(m),
            ),
            (
                "v_proj",
                weights.value.out_features,
                g.values().saturating_mul(m),
            ),
            ("z_proj", weights.gate.out_features, g.values()),
            ("a_proj", weights.alpha.out_features, g.value_heads),
            (
                "b_proj",
                weights.beta.out_features,
                g.value_heads.saturating_mul(m),
            ),
            ("out_proj", weights.out.in_features, g.values()),
            (
                "conv1d",
                weights.conv.len(),
                g.conv_dim().saturating_mul(g.conv_kernel),
            ),
            ("dt_bias", weights.dt_bias.len(), g.value_heads),
            ("A_log", weights.decay.len(), g.value_heads),
            ("norm", weights.norm.len(), g.values()),
        ];
        for (name, got, want) in expected {
            if got != want {
                return Err(Error::InvalidShape(format!(
                    "delta product {name} has extent {got}, expected {want}"
                )));
            }
        }
        Ok(Self { geometry, weights })
    }

    /// Geometry this mixer was built for.
    #[must_use]
    pub const fn geometry(&self) -> &DeltaProductGeometry {
        &self.geometry
    }

    /// Host bytes of all weights.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        let w = &self.weights;
        let floats = w.conv.len() + w.dt_bias.len() + w.decay.len() + w.norm.len();
        [
            &w.query, &w.key, &w.value, &w.gate, &w.alpha, &w.beta, &w.out,
        ]
        .into_iter()
        .map(QuantLinear::resident_weight_bytes)
        .sum::<usize>()
            + floats * size_of::<f32>()
    }

    /// Mix `rows` consecutive tokens of `x` (`[rows, hidden]`) into `out`, advancing both states.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if a buffer does not match the geometry.
    pub fn forward(
        &self,
        x: &[f32],
        rows: usize,
        conv_state: &mut [f32],
        state: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        let g = &self.geometry;
        let w = &self.weights;
        if conv_state.len() != g.conv_state_len() || state.len() != g.state_len() {
            return Err(Error::InvalidShape(format!(
                "delta product state extents ({}, {}) do not match {g:?}",
                conv_state.len(),
                state.len()
            )));
        }
        let project = |linear: &QuantLinear| {
            let mut y = vec![0.0_f32; rows.saturating_mul(linear.out_features)];
            linear.forward_batch(x, rows, &mut y);
            y
        };
        let (query, key, value) = (project(&w.query), project(&w.key), project(&w.value));
        let (gate, alpha, beta) = (project(&w.gate), project(&w.alpha), project(&w.beta));
        let mut mixed = vec![0.0_f32; rows.saturating_mul(g.values())];
        let mut convolved = vec![0.0_f32; g.conv_dim()];
        let tokens = value
            .chunks_exact(w.value.out_features)
            .zip(key.chunks_exact(w.key.out_features))
            .zip(query.chunks_exact(w.query.out_features))
            .zip(gate.chunks_exact(w.gate.out_features))
            .zip(alpha.chunks_exact(w.alpha.out_features))
            .zip(beta.chunks_exact(w.beta.out_features))
            .zip(mixed.chunks_exact_mut(g.values()));
        for ((((((value, key), query), gate), alpha), beta), y) in tokens {
            let conv_in = [value, key, query].concat();
            causal_conv_step(&conv_in, &w.conv, conv_state, &mut convolved)?;
            for v in &mut convolved {
                *v = silu(*v);
            }
            self.normalize_keys(&mut convolved);
            let inputs = TokenInputs {
                convolved: &convolved,
                alpha,
                beta,
            };
            self.update_and_read(&inputs, state, y)?;
            let group = g.values().div_euclid(g.key_heads);
            gated_group_rms_norm(y, gate, &w.norm, group, w.norm_eps);
        }
        w.out.forward_batch(&mixed, rows, out);
        Ok(())
    }

    /// Scale every key and query head to unit length.
    fn normalize_keys(&self, convolved: &mut [f32]) {
        let g = &self.geometry;
        let values = g.values().saturating_mul(g.householder);
        let (_, keys_and_query) = convolved.split_at_mut(values.min(convolved.len()));
        for head in keys_and_query.chunks_exact_mut(g.key_dim) {
            let inv_len = (flm_simd::dot_f32(head, head) + KEY_NORM_EPS)
                .sqrt()
                .recip();
            for v in head {
                *v *= inv_len;
            }
        }
    }

    /// Per value head: decay the state once, apply all corrections, and read it with the query.
    fn update_and_read(
        &self,
        inputs: &TokenInputs<'_>,
        state: &mut [f32],
        y: &mut [f32],
    ) -> Result<()> {
        let g = &self.geometry;
        let w = &self.weights;
        let (values, keys_and_query) = inputs
            .convolved
            .split_at(g.values().saturating_mul(g.householder));
        let (keys, query) = keys_and_query.split_at(g.keys().saturating_mul(g.householder));
        let heads_per_key = g.value_heads.div_euclid(g.key_heads);
        let read_scale = dim_to_f32_checked(g.key_dim).sqrt().recip();
        let head_state_len = g.value_dim.saturating_mul(g.key_dim);
        let heads = state
            .chunks_exact_mut(head_state_len)
            .zip(y.chunks_exact_mut(g.value_dim))
            .zip(inputs.alpha.iter().zip(&w.dt_bias).zip(&w.decay))
            .enumerate();
        for (head, ((matrix, y_head), ((alpha, dt_bias), decay))) in heads {
            let keep = (softplus(alpha + dt_bias) * decay).exp();
            for s in matrix.iter_mut() {
                *s *= keep;
            }
            let key_head = head.div_euclid(heads_per_key);
            let corrections = values
                .chunks_exact(g.values())
                .zip(keys.chunks_exact(g.keys()))
                .zip(inputs.beta.chunks_exact(g.value_heads));
            for ((value, key), beta) in corrections {
                let value = head_slice(value, head, g.value_dim)?;
                let key = head_slice(key, key_head, g.key_dim)?;
                let step = beta
                    .get(head)
                    .map(|b| stable_sigmoid(*b))
                    .ok_or_else(|| Error::InvalidShape(format!("no step size for head {head}")))?;
                for (row, v) in matrix.chunks_exact_mut(g.key_dim).zip(value) {
                    let delta = (v - flm_simd::dot_f32(row, key)) * step;
                    for (s, k) in row.iter_mut().zip(key) {
                        *s = k.mul_add(delta, *s);
                    }
                }
            }
            let query = head_slice(query, key_head, g.key_dim)?;
            for (out, row) in y_head.iter_mut().zip(matrix.chunks_exact(g.key_dim)) {
                *out = flm_simd::dot_f32(row, query) * read_scale;
            }
        }
        Ok(())
    }
}

/// Channels of head `head` in a row of consecutive heads.
fn head_slice(row: &[f32], head: usize, dim: usize) -> Result<&[f32]> {
    let start = head.saturating_mul(dim);
    row.get(start..start.saturating_add(dim))
        .ok_or_else(|| Error::InvalidShape(format!("delta product head {head} missing")))
}
