//! Ungated squared-`ReLU` feed-forward blocks: a dense MLP and a sigmoid-routed mixture of experts.

use flm_common::{Error, Result};

use super::ops::squared_relu_inplace;
use crate::modules::{
    linear::QuantLinear,
    moe::{MoeBlock, RouterParams, RouterScratch},
};

/// `down(relu(up(x))^2)`.
#[derive(Debug, Clone)]
pub struct SquaredReluMlp {
    up: QuantLinear,
    down: QuantLinear,
}

impl SquaredReluMlp {
    /// Pair `up` with `down`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if the inner dimensions differ.
    pub fn new(up: QuantLinear, down: QuantLinear) -> Result<Self> {
        if up.out_features != down.in_features || up.in_features != down.out_features {
            return Err(Error::InvalidShape(format!(
                "MLP projections {}x{} and {}x{} do not compose",
                up.in_features, up.out_features, down.in_features, down.out_features
            )));
        }
        Ok(Self { up, down })
    }

    /// Host bytes of both projections.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        self.up.resident_weight_bytes() + self.down.resident_weight_bytes()
    }

    /// Transform `rows` rows of `x` into `out`.
    pub fn forward(&self, x: &[f32], rows: usize, out: &mut [f32]) {
        let mut inner = vec![0.0_f32; rows.saturating_mul(self.up.out_features)];
        self.up.forward_batch(x, rows, &mut inner);
        squared_relu_inplace(&mut inner);
        self.down.forward_batch(&inner, rows, out);
    }
}

/// Sigmoid top-k router of a [`SquaredReluMoe`].
#[derive(Debug, Clone)]
pub struct ExpertRouter {
    /// `[num_experts, hidden]`.
    pub weight: Vec<f32>,
    /// Selection-only bias per expert.
    pub selection_bias: Vec<f32>,
    /// Experts evaluated per token.
    pub top_k: usize,
    /// Whether the selected scores are normalized to sum to one.
    pub normalize: bool,
    /// Gain applied to the final expert weights.
    pub scaling: f32,
}

/// Mixture of [`SquaredReluMlp`] experts plus one shared expert.
#[derive(Debug, Clone)]
pub struct SquaredReluMoe {
    router: ExpertRouter,
    experts: Vec<SquaredReluMlp>,
    shared: SquaredReluMlp,
}

impl SquaredReluMoe {
    /// Validate the router against the expert list.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if router extents or `top_k` do not match `experts`.
    pub fn new(
        router: ExpertRouter,
        experts: Vec<SquaredReluMlp>,
        shared: SquaredReluMlp,
    ) -> Result<Self> {
        let hidden = shared.up.in_features;
        if experts.is_empty()
            || router.top_k == 0
            || router.top_k > experts.len()
            || router.selection_bias.len() != experts.len()
            || router.weight.len() != experts.len().saturating_mul(hidden)
        {
            return Err(Error::InvalidShape(format!(
                "router with {} weights, {} biases, top-{} does not fit {} experts of width {hidden}",
                router.weight.len(),
                router.selection_bias.len(),
                router.top_k,
                experts.len()
            )));
        }
        Ok(Self {
            router,
            experts,
            shared,
        })
    }

    /// Host bytes of the router and all experts.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        (self.router.weight.len() + self.router.selection_bias.len()) * size_of::<f32>()
            + self.shared.resident_weight_bytes()
            + self
                .experts
                .iter()
                .map(SquaredReluMlp::resident_weight_bytes)
                .sum::<usize>()
    }

    /// Transform `rows` rows of `x` into `out`, evaluating each selected expert once per call.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x` or `out` do not hold `rows` rows.
    pub fn forward(&self, x: &[f32], rows: usize, out: &mut [f32]) -> Result<()> {
        let hidden = self.shared.up.in_features;
        let expected = rows.saturating_mul(hidden);
        if x.len() != expected || out.len() != expected {
            return Err(Error::InvalidShape(format!(
                "MoE input {} and output {} must hold {rows} rows of {hidden}",
                x.len(),
                out.len()
            )));
        }
        self.shared.forward(x, rows, out);
        for (assigned, expert) in self.route(x, hidden).iter().zip(&self.experts) {
            if assigned.is_empty() {
                continue;
            }
            let mut inputs = Vec::with_capacity(assigned.len().saturating_mul(hidden));
            for a in assigned {
                inputs.extend_from_slice(row(x, a.row, hidden)?);
            }
            let mut outputs = vec![0.0_f32; inputs.len()];
            expert.forward(&inputs, assigned.len(), &mut outputs);
            for (a, contribution) in assigned.iter().zip(outputs.chunks_exact(hidden)) {
                let start = a.row.saturating_mul(hidden);
                let target = out
                    .get_mut(start..start.saturating_add(hidden))
                    .ok_or_else(|| Error::InvalidShape(format!("MoE row {} missing", a.row)))?;
                for (t, c) in target.iter_mut().zip(contribution) {
                    *t = a.weight.mul_add(*c, *t);
                }
            }
        }
        Ok(())
    }

    /// Tokens assigned to each expert.
    fn route(&self, x: &[f32], hidden: usize) -> Vec<Vec<Assignment>> {
        let r = &self.router;
        let params = RouterParams {
            top_k: r.top_k,
            n_group: 1,
            topk_group: 1,
            routed_scaling: r.scaling,
        };
        let mut scratch = RouterScratch::for_dims(self.experts.len(), 1, r.top_k);
        let mut indices = vec![0_usize; r.top_k];
        let mut weights = vec![0.0_f32; r.top_k];
        let mut assigned = vec![Vec::new(); self.experts.len()];
        for (row, token) in x.chunks_exact(hidden).enumerate() {
            let logits: Vec<f32> = r
                .weight
                .chunks_exact(hidden)
                .map(|w| flm_simd::dot_f32(w, token))
                .collect();
            MoeBlock::select_experts_with_norm_topk_scratch(
                &logits,
                Some(&r.selection_bias),
                params,
                r.normalize,
                &mut indices,
                &mut weights,
                &mut scratch,
            );
            for (&expert, &weight) in indices.iter().zip(&weights) {
                if let Some(rows) = assigned.get_mut(expert) {
                    rows.push(Assignment { row, weight });
                }
            }
        }
        assigned
    }
}

/// One token evaluated by an expert.
#[derive(Debug, Clone, Copy)]
struct Assignment {
    row: usize,
    weight: f32,
}

fn row(x: &[f32], index: usize, width: usize) -> Result<&[f32]> {
    let start = index.saturating_mul(width);
    x.get(start..start.saturating_add(width))
        .ok_or_else(|| Error::InvalidShape(format!("row {index} missing")))
}
