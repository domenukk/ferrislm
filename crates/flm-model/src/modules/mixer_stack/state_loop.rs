//! Gated state recurrence around the looped blocks of a mixer stack (`Dory 2.0`).
//!
//! With `s` the state, `x` the output of the input blocks, and `u = s + x`, one pass computes
//! `s += beta(u) * (blocks(entry(u)) - s) * exit_gate`, where `beta(u) = sigmoid(W u + b) * alpha`.
//! Every pass but the first normalizes and modulates `u` on entry.

use flm_common::{Error, Result, spec::StateLoopSpec};

use super::{conditioning::BiasedMatrix, ops::softplus};
use crate::modules::{
    linear::QuantLinear, looped_core::gate_recurrence::stable_sigmoid, norm::RmsNorm,
};

const ONE: f32 = 1.0;

/// Weights of a [`StateLoop`].
#[derive(Debug, Clone)]
pub struct StateLoopWeights {
    /// Condition to entry scale, relative to one.
    pub entry_gamma: BiasedMatrix,
    /// Condition to entry shift.
    pub entry_beta: BiasedMatrix,
    /// Condition to exit gate.
    pub exit_gate: BiasedMatrix,
    /// Condition to the scale of the re-injected input.
    pub input_mix: Option<BiasedMatrix>,
    /// Norm on entry of later passes.
    pub entry_norm: RmsNorm,
    /// Update gate projection `[hidden, hidden]`.
    pub update: QuantLinear,
    /// Update gate bias.
    pub update_bias: Vec<f32>,
    /// Update step size before `softplus`.
    pub raw_alpha: Vec<f32>,
}

/// Evaluated entry modulation of one pass.
#[derive(Debug, Clone)]
struct Entry {
    scale: Vec<f32>,
    shift: Vec<f32>,
    input_mix: Vec<f32>,
}

/// Recurrence executed around the looped blocks.
#[derive(Debug, Clone)]
pub struct StateLoop {
    spec: StateLoopSpec,
    /// Entries of passes `1..num_loops`.
    entries: Vec<Entry>,
    exit_gates: Vec<Vec<f32>>,
    entry_norm: RmsNorm,
    update: QuantLinear,
    update_bias: Vec<f32>,
    alpha: Vec<f32>,
}

impl StateLoop {
    /// Evaluate the projections of `weights` for the condition vector of every pass.
    ///
    /// # Errors
    /// Returns [`Error`] if there is not one condition per pass or an extent is wrong.
    pub fn new(
        spec: StateLoopSpec,
        weights: StateLoopWeights,
        conditions: &[Vec<f32>],
    ) -> Result<Self> {
        let hidden = weights.entry_norm.dim;
        let entries = conditions
            .iter()
            .skip(1)
            .map(|c| {
                Ok(Entry {
                    scale: weights
                        .entry_gamma
                        .apply(c)?
                        .iter()
                        .map(|v| ONE + v)
                        .collect(),
                    shift: weights.entry_beta.apply(c)?,
                    input_mix: match &weights.input_mix {
                        Some(mix) => mix.apply(c)?,
                        None => vec![0.0; hidden],
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut exit_gates = conditions
            .iter()
            .map(|c| weights.exit_gate.apply(c))
            .collect::<Result<Vec<_>>>()?;
        if let Some(first) = exit_gates.first_mut() {
            for v in first {
                *v += ONE;
            }
        }
        let widths = entries
            .iter()
            .flat_map(|e| [e.scale.len(), e.shift.len(), e.input_mix.len()])
            .chain(exit_gates.iter().map(Vec::len))
            .chain([
                weights.update.in_features,
                weights.update.out_features,
                weights.update_bias.len(),
                weights.raw_alpha.len(),
            ]);
        for width in widths {
            if width != hidden {
                return Err(Error::InvalidShape(format!(
                    "state recurrence of width {hidden} has a weight of width {width}"
                )));
            }
        }
        if conditions.len() != spec.num_loops || conditions.is_empty() {
            return Err(Error::Config(format!(
                "{} conditions for {} passes",
                conditions.len(),
                spec.num_loops
            )));
        }
        Ok(Self {
            spec,
            entries,
            exit_gates,
            entry_norm: weights.entry_norm,
            update: weights.update,
            update_bias: weights.update_bias,
            alpha: weights.raw_alpha.iter().map(|a| softplus(*a)).collect(),
        })
    }

    /// Block ranges and pass count.
    #[must_use]
    pub const fn spec(&self) -> &StateLoopSpec {
        &self.spec
    }

    /// Host bytes of all evaluated modulations and the update gate.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        let hidden_vectors = self
            .entries
            .len()
            .saturating_mul(3)
            .saturating_add(self.exit_gates.len())
            .saturating_add(2);
        self.update.resident_weight_bytes()
            + self.entry_norm.resident_weight_bytes()
            + hidden_vectors * self.entry_norm.dim * size_of::<f32>()
    }

    /// Input of the looped blocks on pass `pass`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `pass` is out of range.
    pub fn enter(&self, pass: usize, loop_input: &[f32], input: &[f32]) -> Result<Vec<f32>> {
        let Some(index) = pass.checked_sub(1) else {
            return Ok(loop_input.to_vec());
        };
        let entry = self
            .entries
            .get(index)
            .ok_or_else(|| Error::Config(format!("pass {pass} is out of range")))?;
        let hidden = self.entry_norm.dim;
        let rows = loop_input.len().div_euclid(hidden.max(1));
        let mut h = vec![0.0_f32; loop_input.len()];
        self.entry_norm.forward_batch(loop_input, rows, &mut h);
        for (row, input_row) in h.chunks_exact_mut(hidden).zip(input.chunks_exact(hidden)) {
            let modulation = entry.scale.iter().zip(&entry.shift).zip(&entry.input_mix);
            for ((v, x), ((scale, shift), mix)) in row.iter_mut().zip(input_row).zip(modulation) {
                *v = v.mul_add(*scale, *shift) + x * mix;
            }
        }
        Ok(h)
    }

    /// Move `state` towards the output `h` of the looped blocks.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `pass` is out of range.
    pub fn leave(
        &self,
        pass: usize,
        loop_input: &[f32],
        h: &[f32],
        state: &mut [f32],
    ) -> Result<()> {
        let exit_gate = self
            .exit_gates
            .get(pass)
            .ok_or_else(|| Error::Config(format!("pass {pass} is out of range")))?;
        let hidden = self.entry_norm.dim;
        let rows = loop_input.len().div_euclid(hidden.max(1));
        let mut update = vec![0.0_f32; loop_input.len()];
        self.update.forward_batch(loop_input, rows, &mut update);
        for ((s_row, h_row), u_row) in state
            .chunks_exact_mut(hidden)
            .zip(h.chunks_exact(hidden))
            .zip(update.chunks_exact(hidden))
        {
            let gates = self.update_bias.iter().zip(&self.alpha).zip(exit_gate);
            for (((s, h), u), ((bias, alpha), gate)) in
                s_row.iter_mut().zip(h_row).zip(u_row).zip(gates)
            {
                let beta = stable_sigmoid(u + bias) * alpha;
                *s += beta * (h - *s) * gate;
            }
        }
        Ok(())
    }
}
