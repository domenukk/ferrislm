//! Pass conditioning of looped mixer stacks (`Dory 2.0`).
//!
//! Every pass has one condition vector derived from its index alone, so all projections of the
//! condition are evaluated once at load time and only their results are kept.

use flm_common::{Error, Result};

use super::ops::silu;
use crate::modules::{dim_to_f32_checked, linear::QuantLinear};

const ONE: f32 = 1.0;
/// Period and argument scale of the sinusoidal pass embedding.
const EMBEDDING_BASE: f32 = 100.0;

/// `y = W x + b` with a dense `f32` matrix, for the small projections of the condition.
#[derive(Debug, Clone)]
pub struct BiasedMatrix {
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
}

impl BiasedMatrix {
    /// Wrap a row-major `[bias.len(), inputs]` matrix.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if the extents disagree or are empty.
    pub fn new(weight: Vec<f32>, bias: Vec<f32>, inputs: usize) -> Result<Self> {
        if weight.is_empty() || weight.len() != bias.len().saturating_mul(inputs) {
            return Err(Error::InvalidShape(format!(
                "matrix of {} weights does not map {inputs} inputs to {} outputs",
                weight.len(),
                bias.len()
            )));
        }
        Ok(Self {
            weight,
            bias,
            inputs,
        })
    }

    /// Evaluate the projection.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `x` has the wrong width.
    pub fn apply(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.inputs {
            return Err(Error::InvalidShape(format!(
                "projection of {} inputs applied to {}",
                self.inputs,
                x.len()
            )));
        }
        Ok(self
            .weight
            .chunks_exact(self.inputs)
            .zip(&self.bias)
            .map(|(row, b)| flm_simd::dot_f32(row, x) + b)
            .collect())
    }

    /// `1 + W x + b`.
    fn apply_around_one(&self, x: &[f32]) -> Result<Vec<f32>> {
        let mut y = self.apply(x)?;
        for v in &mut y {
            *v += ONE;
        }
        Ok(y)
    }
}

/// Condition vectors of all passes: a two-layer MLP over sinusoidal embeddings of the pass progress
/// and of the pass budget.
///
/// # Errors
/// Returns [`Error`] if `num_loops` or `max_loops` is zero or a projection has the wrong width.
pub fn pass_conditions(
    up: &BiasedMatrix,
    down: &BiasedMatrix,
    num_loops: usize,
    max_loops: usize,
) -> Result<Vec<Vec<f32>>> {
    if num_loops == 0 || max_loops == 0 {
        return Err(Error::Config(format!(
            "looped stack with {num_loops} of {max_loops} passes"
        )));
    }
    // The input of `up` concatenates two embeddings of `cos` and `sin` halves.
    let half = up.inputs.div_euclid(4);
    let budget = dim_to_f32_checked(num_loops.min(max_loops)) / dim_to_f32_checked(max_loops);
    (1..=num_loops)
        .map(|pass| {
            let progress = dim_to_f32_checked(pass) / dim_to_f32_checked(num_loops);
            let mut x = sinusoidal_embedding(progress, half);
            x.extend(sinusoidal_embedding(budget, half));
            let mut hidden = up.apply(&x)?;
            for v in &mut hidden {
                *v = silu(*v);
            }
            down.apply(&hidden)
        })
        .collect()
}

/// `[cos(f_i * v), sin(f_i * v)]` with `f_i = base^(1 - i / half)`.
fn sinusoidal_embedding(value: f32, half: usize) -> Vec<f32> {
    let step = -EMBEDDING_BASE.ln() / dim_to_f32_checked(half);
    let args: Vec<f32> = (0..half)
        .map(|i| (dim_to_f32_checked(i) * step).exp() * EMBEDDING_BASE * value)
        .collect();
    let cos = args.iter().map(|a| a.cos());
    cos.chain(args.iter().map(|a| a.sin())).collect()
}

/// Conditioned low-rank adapter `x += up(down(x) * gate(condition))`.
#[derive(Debug, Clone)]
pub struct AdapterWeights {
    /// `[rank, hidden]`.
    pub down: QuantLinear,
    /// `[hidden, rank]`.
    pub up: QuantLinear,
    /// Condition to rank.
    pub gate: BiasedMatrix,
}

/// Condition projections of one block.
#[derive(Debug, Clone)]
pub struct BlockConditioningWeights {
    /// Input scale, relative to one.
    pub gamma: BiasedMatrix,
    /// Input shift.
    pub beta: BiasedMatrix,
    /// Output scale, relative to one.
    pub gate: BiasedMatrix,
    /// Optional adapter on the modulated input.
    pub adapter: Option<AdapterWeights>,
}

#[derive(Debug, Clone)]
struct Modulation {
    input_scale: Vec<f32>,
    input_shift: Vec<f32>,
    output_scale: Vec<f32>,
    adapter_scale: Vec<f32>,
}

/// Conditioning of one block, evaluated for every pass that executes it.
#[derive(Debug, Clone)]
pub struct BlockConditioning {
    passes: Vec<Modulation>,
    adapter: Option<(QuantLinear, QuantLinear)>,
}

impl BlockConditioning {
    /// Evaluate the projections of `weights` for each of `conditions`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if a projection does not fit the condition or the adapter.
    pub fn new(weights: BlockConditioningWeights, conditions: &[Vec<f32>]) -> Result<Self> {
        let passes = conditions
            .iter()
            .map(|c| {
                Ok(Modulation {
                    input_scale: weights.gamma.apply_around_one(c)?,
                    input_shift: weights.beta.apply(c)?,
                    output_scale: weights.gate.apply_around_one(c)?,
                    adapter_scale: match &weights.adapter {
                        Some(adapter) => adapter.gate.apply(c)?,
                        None => Vec::new(),
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(a) = &weights.adapter
            && (a.gate.bias.len() != a.down.out_features || a.down.out_features != a.up.in_features)
        {
            return Err(Error::InvalidShape(format!(
                "adapter ranks {}, {}, and {} differ",
                a.down.out_features,
                a.gate.bias.len(),
                a.up.in_features
            )));
        }
        Ok(Self {
            passes,
            adapter: weights.adapter.map(|a| (a.down, a.up)),
        })
    }

    /// Host bytes of the adapter and all evaluated modulations.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        let floats: usize = self
            .passes
            .iter()
            .map(|m| {
                m.input_scale.len()
                    + m.input_shift.len()
                    + m.output_scale.len()
                    + m.adapter_scale.len()
            })
            .sum();
        floats * size_of::<f32>()
            + self.adapter.as_ref().map_or(0, |(down, up)| {
                down.resident_weight_bytes() + up.resident_weight_bytes()
            })
    }

    fn pass(&self, pass: usize) -> Result<&Modulation> {
        self.passes
            .get(pass)
            .ok_or_else(|| Error::Config(format!("block is not conditioned for pass {pass}")))
    }

    /// Modulate `rows` normed input rows and add the adapter output.
    ///
    /// # Errors
    /// Returns [`Error::Config`] for a pass the block was not conditioned for.
    pub fn condition_input(&self, pass: usize, x: &mut [f32], rows: usize) -> Result<()> {
        let m = self.pass(pass)?;
        for row in x.chunks_exact_mut(m.input_scale.len().max(1)) {
            for ((v, scale), shift) in row.iter_mut().zip(&m.input_scale).zip(&m.input_shift) {
                *v = v.mul_add(*scale, *shift);
            }
        }
        if let Some((down, up)) = &self.adapter {
            let mut reduced = vec![0.0_f32; rows.saturating_mul(down.out_features)];
            down.forward_batch(x, rows, &mut reduced);
            scale_rows(&mut reduced, &m.adapter_scale);
            let mut delta = vec![0.0_f32; x.len()];
            up.forward_batch(&reduced, rows, &mut delta);
            for (v, d) in x.iter_mut().zip(&delta) {
                *v += d;
            }
        }
        Ok(())
    }

    /// Scale the mixer output rows.
    ///
    /// # Errors
    /// Returns [`Error::Config`] for a pass the block was not conditioned for.
    pub fn condition_output(&self, pass: usize, y: &mut [f32]) -> Result<()> {
        scale_rows(y, &self.pass(pass)?.output_scale);
        Ok(())
    }
}

fn scale_rows(rows: &mut [f32], scale: &[f32]) {
    for row in rows.chunks_exact_mut(scale.len().max(1)) {
        for (v, s) in row.iter_mut().zip(scale) {
            *v *= s;
        }
    }
}
