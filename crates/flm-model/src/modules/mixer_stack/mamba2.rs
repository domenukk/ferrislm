//! `Mamba-2` mixer with grouped `B`/`C`, a biased convolution over all SSM inputs, and a gated group
//! norm, as used by `Nemotron-H` (`modeling_nemotron_h.py`, `NemotronHMamba2Mixer`).

use flm_common::{Error, Result};

use super::ops::{causal_conv_step, gated_group_rms_norm, silu, softplus};
use crate::modules::linear::QuantLinear;

/// Head and state geometry of a [`Mamba2Mixer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mamba2Geometry {
    /// SSM heads.
    pub num_heads: usize,
    /// Channels per head.
    pub head_dim: usize,
    /// State size per channel.
    pub d_state: usize,
    /// Groups of heads that share one `B` and one `C`.
    pub num_groups: usize,
    /// Width of the causal depthwise convolution.
    pub conv_kernel: usize,
}

impl Mamba2Geometry {
    /// Total channel count.
    #[must_use]
    pub const fn inner_dim(&self) -> usize {
        self.num_heads.saturating_mul(self.head_dim)
    }

    const fn projection_group_dim(&self) -> usize {
        self.num_groups.saturating_mul(self.d_state)
    }

    /// Convolved channels: the SSM input followed by `B` and `C`.
    #[must_use]
    pub const fn conv_dim(&self) -> usize {
        self.inner_dim()
            .saturating_add(self.projection_group_dim().saturating_mul(2))
    }

    /// Output width of `in_proj`: gate, convolved channels, and time steps.
    #[must_use]
    pub const fn in_proj_dim(&self) -> usize {
        self.inner_dim()
            .saturating_add(self.conv_dim())
            .saturating_add(self.num_heads)
    }

    /// Elements of the convolution history.
    #[must_use]
    pub const fn conv_state_len(&self) -> usize {
        self.conv_dim()
            .saturating_mul(self.conv_kernel.saturating_sub(1))
    }

    /// Elements of the SSM state.
    #[must_use]
    pub const fn ssm_state_len(&self) -> usize {
        self.inner_dim().saturating_mul(self.d_state)
    }

    fn validate(&self) -> Result<()> {
        if self.inner_dim() == 0
            || self.d_state == 0
            || self.conv_kernel == 0
            || self.num_groups == 0
            || !self.num_heads.is_multiple_of(self.num_groups)
        {
            return Err(Error::Config(format!("invalid Mamba-2 geometry {self:?}")));
        }
        Ok(())
    }
}

/// Weights of a [`Mamba2Mixer`].
#[derive(Debug, Clone)]
pub struct Mamba2Weights {
    /// `[in_proj_dim, hidden]`.
    pub in_proj: QuantLinear,
    /// Depthwise kernel `[conv_dim, conv_kernel]`, oldest tap first.
    pub conv: Vec<f32>,
    /// Convolution bias `[conv_dim]`.
    pub conv_bias: Vec<f32>,
    /// Time-step bias `[num_heads]`.
    pub dt_bias: Vec<f32>,
    /// Continuous-time decay `A = -exp(A_log)` per head.
    pub decay: Vec<f32>,
    /// Skip gain `D` per head.
    pub skip: Vec<f32>,
    /// Gated norm scale `[inner_dim]`.
    pub norm: Vec<f32>,
    /// Gated norm epsilon.
    pub norm_eps: f32,
    /// `[hidden, inner_dim]`.
    pub out_proj: QuantLinear,
}

/// Grouped `Mamba-2` mixer.
#[derive(Debug, Clone)]
pub struct Mamba2Mixer {
    geometry: Mamba2Geometry,
    weights: Mamba2Weights,
}

impl Mamba2Mixer {
    /// Validate `weights` against `geometry`.
    ///
    /// # Errors
    /// Returns [`Error`] if the geometry is degenerate or a weight has the wrong extent.
    pub fn new(geometry: Mamba2Geometry, weights: Mamba2Weights) -> Result<Self> {
        geometry.validate()?;
        let expected = [
            (
                "in_proj",
                weights.in_proj.out_features,
                geometry.in_proj_dim(),
            ),
            (
                "out_proj",
                weights.out_proj.in_features,
                geometry.inner_dim(),
            ),
            (
                "conv1d.weight",
                weights.conv.len(),
                geometry.conv_dim().saturating_mul(geometry.conv_kernel),
            ),
            ("conv1d.bias", weights.conv_bias.len(), geometry.conv_dim()),
            ("dt_bias", weights.dt_bias.len(), geometry.num_heads),
            ("A_log", weights.decay.len(), geometry.num_heads),
            ("D", weights.skip.len(), geometry.num_heads),
            ("norm", weights.norm.len(), geometry.inner_dim()),
        ];
        for (name, got, want) in expected {
            if got != want {
                return Err(Error::InvalidShape(format!(
                    "Mamba-2 {name} has extent {got}, expected {want}"
                )));
            }
        }
        Ok(Self { geometry, weights })
    }

    /// Geometry this mixer was built for.
    #[must_use]
    pub const fn geometry(&self) -> &Mamba2Geometry {
        &self.geometry
    }

    /// Host bytes of all weights.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        let w = &self.weights;
        let floats = w.conv.len()
            + w.conv_bias.len()
            + w.dt_bias.len()
            + w.decay.len()
            + w.skip.len()
            + w.norm.len();
        w.in_proj.resident_weight_bytes()
            + w.out_proj.resident_weight_bytes()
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
        ssm_state: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        let g = &self.geometry;
        let w = &self.weights;
        if conv_state.len() != g.conv_state_len() || ssm_state.len() != g.ssm_state_len() {
            return Err(Error::InvalidShape(format!(
                "Mamba-2 state extents ({}, {}) do not match {g:?}",
                conv_state.len(),
                ssm_state.len()
            )));
        }
        let inner = g.inner_dim();
        let mut projected = vec![0.0_f32; rows.saturating_mul(g.in_proj_dim())];
        w.in_proj.forward_batch(x, rows, &mut projected);
        let mut mixed = vec![0.0_f32; rows.saturating_mul(inner)];
        let mut convolved = vec![0.0_f32; g.conv_dim()];
        for (row, y) in projected
            .chunks_exact(g.in_proj_dim())
            .zip(mixed.chunks_exact_mut(inner))
        {
            let (gate, rest) = row.split_at(inner);
            let (conv_in, dt) = rest.split_at(g.conv_dim());
            causal_conv_step(conv_in, &w.conv, conv_state, &mut convolved)?;
            for (v, bias) in convolved.iter_mut().zip(&w.conv_bias) {
                *v = silu(*v + bias);
            }
            let (input, b_c) = convolved.split_at(inner);
            self.scan_step(input, b_c, dt, ssm_state, y)?;
            gated_group_rms_norm(y, gate, &w.norm, inner.div_euclid(g.num_groups), w.norm_eps);
        }
        w.out_proj.forward_batch(&mixed, rows, out);
        Ok(())
    }

    /// One selective-scan step: `S = S * exp(dt * A) + dt * x * B`, `y = S C + D x`.
    fn scan_step(
        &self,
        input: &[f32],
        b_c: &[f32],
        dt: &[f32],
        state: &mut [f32],
        output: &mut [f32],
    ) -> Result<()> {
        let g = &self.geometry;
        let w = &self.weights;
        let (b, c) = b_c.split_at(g.projection_group_dim());
        let heads_per_group = g.num_heads.div_euclid(g.num_groups);
        let head_state_len = g.head_dim.saturating_mul(g.d_state);
        let heads = input
            .chunks_exact(g.head_dim)
            .zip(output.chunks_exact_mut(g.head_dim))
            .zip(state.chunks_exact_mut(head_state_len))
            .zip(dt.iter().zip(&w.dt_bias))
            .zip(w.decay.iter().zip(&w.skip))
            .enumerate();
        for (h, ((((x_head, y_head), s_head), (raw_dt, dt_bias)), (decay, skip))) in heads {
            let start = h.div_euclid(heads_per_group).saturating_mul(g.d_state);
            let span = start..start.saturating_add(g.d_state);
            let (Some(b_group), Some(c_group)) = (b.get(span.clone()), c.get(span)) else {
                return Err(Error::InvalidShape(format!(
                    "Mamba-2 head {h} has no B/C group"
                )));
            };
            let step = softplus(raw_dt + dt_bias);
            let keep = (step * decay).exp();
            for ((x, y), s_row) in x_head
                .iter()
                .zip(y_head)
                .zip(s_head.chunks_exact_mut(g.d_state))
            {
                let drive = step * x;
                for (s, b) in s_row.iter_mut().zip(b_group) {
                    *s = s.mul_add(keep, drive * b);
                }
                *y = skip.mul_add(*x, flm_simd::dot_f32(s_row, c_group));
            }
        }
        Ok(())
    }
}
