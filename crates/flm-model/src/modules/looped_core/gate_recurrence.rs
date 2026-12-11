//! Low-rank gated inter-pass recurrence (`gate_rank = 64` in `Inkling-2-Mini`, `Track L198.B`).
//!
//! Computes `g = sigmoid(W_up(W_down([h_curr; h_init])))` and blends
//! `h_out = g * h_curr + (1 - g) * h_init` without allocating a concatenated `[2 * hidden_size]`
//! temporary buffer.

use flm_common::{Error, Result};

const ZERO_USIZE: usize = 0;
const CONCAT_INPUT_FACTOR: usize = 2;
const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;
const SIGMOID_NEG_CLAMP: f32 = -80.0;
const SIGMOID_POS_CLAMP: f32 = 80.0;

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
        .ok_or_else(|| shape_err(format!("{label} dimension overflow ({lhs} * {rhs})")))
}

/// Numerically stable logistic sigmoid `1 / (1 + exp(-x))` clamped to `[-80, 80]`.
#[inline]
#[must_use]
pub fn stable_sigmoid(x: f32) -> f32 {
    let clamped = x.clamp(SIGMOID_NEG_CLAMP, SIGMOID_POS_CLAMP);
    ONE_F32 / (ONE_F32 + (-clamped).exp())
}

/// Single rank-`r` gated recurrence projection `g = sigmoid(W_up(W_down([h_curr; h_init])))`.
#[derive(Debug, Clone, PartialEq)]
pub struct InterPassGate {
    /// Model hidden dimension (`d_model`).
    pub hidden_size: usize,
    /// Low-rank bottleneck width (`gate_rank`, `64` in `Inkling-2-Mini`).
    pub gate_rank: usize,
    /// Row-major down-projection `[gate_rank, 2 * hidden_size]`.
    pub w_down: Vec<f32>,
    /// Optional down-projection bias `[gate_rank]`.
    pub b_down: Option<Vec<f32>>,
    /// Row-major up-projection `[hidden_size, gate_rank]`.
    pub w_up: Vec<f32>,
    /// Optional up-projection bias `[hidden_size]`.
    pub b_up: Option<Vec<f32>>,
}

impl InterPassGate {
    /// Constructs and validates an [`InterPassGate`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any dimension is zero or any tensor length mismatches,
    /// or [`Error::InvalidArgument`] if any weight contains non-finite values.
    pub fn new(
        hidden_size: usize,
        gate_rank: usize,
        w_down: Vec<f32>,
        b_down: Option<Vec<f32>>,
        w_up: Vec<f32>,
        b_up: Option<Vec<f32>>,
    ) -> Result<Self> {
        let gate = Self {
            hidden_size,
            gate_rank,
            w_down,
            b_down,
            w_up,
            b_up,
        };
        gate.validate()?;
        Ok(gate)
    }

    /// Validates tensor shapes and finiteness.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on zero/mismatched dimensions and [`Error::InvalidArgument`]
    /// on non-finite weights.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == ZERO_USIZE || self.gate_rank == ZERO_USIZE {
            return Err(shape_err(format!(
                "InterPassGate requires non-zero hidden_size ({}) and gate_rank ({})",
                self.hidden_size, self.gate_rank
            )));
        }
        let concat_dim = checked_mul(self.hidden_size, CONCAT_INPUT_FACTOR, "concat_dim")?;
        let down_len = checked_mul(self.gate_rank, concat_dim, "w_down")?;
        let up_len = checked_mul(self.hidden_size, self.gate_rank, "w_up")?;
        if self.w_down.len() != down_len {
            return Err(shape_err(format!(
                "InterPassGate w_down len {} != expected {down_len}",
                self.w_down.len()
            )));
        }
        if self.w_up.len() != up_len {
            return Err(shape_err(format!(
                "InterPassGate w_up len {} != expected {up_len}",
                self.w_up.len()
            )));
        }
        if let Some(bd) = &self.b_down
            && bd.len() != self.gate_rank
        {
            return Err(shape_err(format!(
                "InterPassGate b_down len {} != gate_rank {}",
                bd.len(),
                self.gate_rank
            )));
        }
        if let Some(bu) = &self.b_up
            && bu.len() != self.hidden_size
        {
            return Err(shape_err(format!(
                "InterPassGate b_up len {} != hidden_size {}",
                bu.len(),
                self.hidden_size
            )));
        }
        ensure_finite(&self.w_down, "w_down")?;
        ensure_finite(&self.w_up, "w_up")?;
        if let Some(bd) = &self.b_down {
            ensure_finite(bd, "b_down")?;
        }
        if let Some(bu) = &self.b_up {
            ensure_finite(bu, "b_up")?;
        }
        Ok(())
    }

    /// Evaluates `gate_out = sigmoid(W_up(W_down([h_curr; h_init])))` into `gate_out` using caller
    /// scratch `rank_scratch` (length `gate_rank`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any slice length mismatches.
    pub fn compute_gate_into(
        &self,
        h_curr: &[f32],
        h_init: &[f32],
        rank_scratch: &mut [f32],
        gate_out: &mut [f32],
    ) -> Result<()> {
        let d = self.hidden_size;
        let r = self.gate_rank;
        if h_curr.len() != d || h_init.len() != d || gate_out.len() != d {
            return Err(shape_err(format!(
                "InterPassGate hidden slice mismatch (expected {d}, got curr={}, init={}, out={})",
                h_curr.len(),
                h_init.len(),
                gate_out.len()
            )));
        }
        if rank_scratch.len() != r {
            return Err(shape_err(format!(
                "InterPassGate rank_scratch len {} != gate_rank {r}",
                rank_scratch.len()
            )));
        }
        let concat_dim = checked_mul(d, CONCAT_INPUT_FACTOR, "concat_dim")?;
        for (row_idx, (row, slot)) in self
            .w_down
            .chunks_exact(concat_dim)
            .zip(rank_scratch.iter_mut())
            .enumerate()
        {
            let (row_curr, row_init) = row.split_at(d);
            let mut acc = match &self.b_down {
                Some(bias) => *bias
                    .get(row_idx)
                    .ok_or_else(|| shape_err("b_down index out of bounds".to_owned()))?,
                None => ZERO_F32,
            };
            for (&w, &x) in row_curr.iter().zip(h_curr.iter()) {
                acc += w * x;
            }
            for (&w, &x) in row_init.iter().zip(h_init.iter()) {
                acc += w * x;
            }
            *slot = acc;
        }
        for (row_idx, (row, out_slot)) in self
            .w_up
            .chunks_exact(r)
            .zip(gate_out.iter_mut())
            .enumerate()
        {
            let mut acc = match &self.b_up {
                Some(bias) => *bias
                    .get(row_idx)
                    .ok_or_else(|| shape_err("b_up index out of bounds".to_owned()))?,
                None => ZERO_F32,
            };
            for (&w, &z) in row.iter().zip(rank_scratch.iter()) {
                acc += w * z;
            }
            *out_slot = stable_sigmoid(acc);
        }
        Ok(())
    }

    /// Blends `h_out = g * h_curr + (1 - g) * h_init` for a single token.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any slice length mismatches.
    pub fn apply_token_into(
        &self,
        h_curr: &[f32],
        h_init: &[f32],
        rank_scratch: &mut [f32],
        gate_scratch: &mut [f32],
        h_out: &mut [f32],
    ) -> Result<()> {
        self.compute_gate_into(h_curr, h_init, rank_scratch, gate_scratch)?;
        if h_out.len() != self.hidden_size {
            return Err(shape_err(format!(
                "InterPassGate h_out len {} != hidden_size {}",
                h_out.len(),
                self.hidden_size
            )));
        }
        for (((&g, &curr), &init), dst) in gate_scratch
            .iter()
            .zip(h_curr.iter())
            .zip(h_init.iter())
            .zip(h_out.iter_mut())
        {
            *dst = g * curr + (ONE_F32 - g) * init;
        }
        Ok(())
    }
}

/// Ordered bank of per-pass [`InterPassGate`] weights indexed by `pass` (`0..num_passes`).
#[derive(Debug, Clone, PartialEq)]
pub struct InterPassGateBank {
    hidden_size: usize,
    gate_rank: usize,
    gates: Vec<InterPassGate>,
}

impl InterPassGateBank {
    /// Builds and validates a per-pass bank of [`InterPassGate`] weights.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `gates` is empty or any gate mismatches `(hidden_size, gate_rank)`.
    pub fn new(hidden_size: usize, gate_rank: usize, gates: Vec<InterPassGate>) -> Result<Self> {
        if gates.is_empty() {
            return Err(shape_err(
                "InterPassGateBank requires at least one pass gate".to_owned(),
            ));
        }
        for (pass_idx, gate) in gates.iter().enumerate() {
            gate.validate()?;
            if gate.hidden_size != hidden_size || gate.gate_rank != gate_rank {
                return Err(shape_err(format!(
                    "InterPassGateBank pass {pass_idx} has ({}, {}) != expected ({hidden_size}, {gate_rank})",
                    gate.hidden_size, gate.gate_rank
                )));
            }
        }
        Ok(Self {
            hidden_size,
            gate_rank,
            gates,
        })
    }

    /// Number of loop passes covered by this gate bank.
    #[must_use]
    pub const fn num_passes(&self) -> usize {
        self.gates.len()
    }

    /// Model hidden dimension.
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Low-rank bottleneck width.
    #[must_use]
    pub const fn gate_rank(&self) -> usize {
        self.gate_rank
    }

    /// Borrows the [`InterPassGate`] for `pass_idx`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `pass_idx >= num_passes()`.
    pub fn gate(&self, pass_idx: usize) -> Result<&InterPassGate> {
        self.gates.get(pass_idx).ok_or_else(|| {
            arg_err(format!(
                "inter-pass gate index {pass_idx} out of bounds (num_passes={})",
                self.gates.len()
            ))
        })
    }

    /// Applies pass `pass_idx`'s gate across a flattened `[seq_len, hidden_size]` sequence buffer.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid `pass_idx` or slice dimension mismatch.
    pub fn apply_sequence_into(
        &self,
        pass_idx: usize,
        seq_len: usize,
        h_curr_seq: &[f32],
        h_init_seq: &[f32],
        h_out_seq: &mut [f32],
    ) -> Result<()> {
        let gate = self.gate(pass_idx)?;
        let expected = checked_mul(seq_len, self.hidden_size, "sequence elements")?;
        if h_curr_seq.len() != expected
            || h_init_seq.len() != expected
            || h_out_seq.len() != expected
        {
            return Err(shape_err(format!(
                "InterPassGateBank sequence len mismatch (expected {expected}, got curr={}, init={}, out={})",
                h_curr_seq.len(),
                h_init_seq.len(),
                h_out_seq.len()
            )));
        }
        let mut rank_scratch = vec![ZERO_F32; self.gate_rank];
        let mut gate_scratch = vec![ZERO_F32; self.hidden_size];
        for ((curr, init), dst) in h_curr_seq
            .chunks_exact(self.hidden_size)
            .zip(h_init_seq.chunks_exact(self.hidden_size))
            .zip(h_out_seq.chunks_exact_mut(self.hidden_size))
        {
            gate.apply_token_into(curr, init, &mut rank_scratch, &mut gate_scratch, dst)?;
        }
        Ok(())
    }
}

fn ensure_finite(slice: &[f32], label: &str) -> Result<()> {
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(arg_err(format!(
            "InterPassGate tensor '{label}' contains non-finite value"
        )));
    }
    Ok(())
}
