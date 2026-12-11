//! General multi-stream Manifold-Constrained Hyper-Connections (`mHC`) module (`Track L201`).
//!
//! Implements input-conditioned and static `mHC` residual mixing over `n >= 2` parallel hidden
//! streams matching `GLM-5.3-Flash` (`glm5_next`) and `DeepSeek-V4`, reusing
//! [`SinkhornMhcSpec::project_doubly_stochastic`] to project residual mixing matrices onto the
//! Birkhoff polytope of doubly-stochastic matrices.

use std::mem;

use flm_common::{ArchId, Error, Result, sampling::f64_to_f32_lossy};

use crate::arch::deepseek::{MIN_ACTIVE_HC_MULT, SinkhornMhcSpec};

/// Default `RMSNorm` denominator stabilizer for flattening multi-stream activations.
pub const DEFAULT_MHC_RMS_EPS: f32 = 1e-6;
/// Scale factor multiplying `sigmoid(logit_post)` so zero-initialized `H_post` equals `1.0`.
pub const MHC_POST_SIGMOID_SCALE: f64 = 2.0;
/// Off-diagonal logit used by [`MhcLayerSiteWeights::static_identity`] for near-identity mixing.
pub const MHC_STATIC_IDENTITY_OFF_DIAG_LOGIT: f32 = -20.0;

const ZERO_USIZE: usize = 0;
const ZERO_F32: f32 = 0.0;
const ZERO_F64: f64 = 0.0;
const ONE_F64: f64 = 1.0;

const ERR_NON_FINITE_STREAMS: &str = "mHC stream buffer contains non-finite values";
const ERR_NON_FINITE_BRANCH_OUT: &str = "mHC branch output contains non-finite values";
const ERR_NON_FINITE_COEFFS: &str = "mHC coefficients contain non-finite values";
const ERR_NEGATIVE_H_RES: &str = "mHC Sinkhorn residual matrix contains negative entry";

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
        .ok_or_else(|| shape_err(format!("mHC {label} overflow ({lhs} * {rhs})")))
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= ZERO_F64 {
        ONE_F64 / (ONE_F64 + (-x).exp())
    } else {
        let exp_x = x.exp();
        exp_x / (ONE_F64 + exp_x)
    }
}

fn usize_to_f64(value: usize, label: &str) -> Result<f64> {
    u32::try_from(value)
        .map(f64::from)
        .map_err(|err| arg_err(format!("mHC {label} ({value}) exceeds u32::MAX: {err}")))
}

fn validate_stream_dims(num_streams: usize, hidden_size: usize) -> Result<usize> {
    if num_streams < MIN_ACTIVE_HC_MULT {
        return Err(shape_err(format!(
            "mHC num_streams must be >= {MIN_ACTIVE_HC_MULT}, got {num_streams}"
        )));
    }
    if hidden_size == ZERO_USIZE {
        return Err(shape_err("mHC hidden_size must be > 0, got 0".to_owned()));
    }
    checked_mul(num_streams, hidden_size, "flat_dim")
}

fn ensure_all_finite(values: &[f32], context: &str) -> Result<()> {
    if let Some(&bad) = values.iter().find(|val| !val.is_finite()) {
        return Err(Error::NanPoisoning(format!("{context}: found {bad}")));
    }
    Ok(())
}

/// Dynamic and static mapping parameters for a single `mHC` sub-layer site (attention or `MLP`).
///
/// When `phi_pre`, `phi_post`, and `phi_res` are all empty, the site operates in static bias-only
/// mode (`h = b`). Mixing empty and non-empty dynamic projections fails validation loudly.
#[derive(Debug, Clone, PartialEq)]
pub struct MhcLayerSiteWeights {
    /// Number of parallel residual streams (`n >= 2`).
    pub num_streams: usize,
    /// Per-stream hidden dimension (`d >= 1`).
    pub hidden_size: usize,
    /// Dynamic pre-mapping matrix `[n, n * d]` row-major, or empty for static mode.
    pub phi_pre: Vec<f32>,
    /// Dynamic post-mapping matrix `[n, n * d]` row-major, or empty for static mode.
    pub phi_post: Vec<f32>,
    /// Dynamic residual mixing matrix `[n * n, n * d]` row-major, or empty for static mode.
    pub phi_res: Vec<f32>,
    /// Dynamic scaling coefficient for `H_pre`.
    pub alpha_pre: f32,
    /// Dynamic scaling coefficient for `H_post`.
    pub alpha_post: f32,
    /// Dynamic scaling coefficient for `H_res`.
    pub alpha_res: f32,
    /// Static bias vector for `H_pre` (`[n]`).
    pub b_pre: Vec<f32>,
    /// Static bias vector for `H_post` (`[n]`).
    pub b_post: Vec<f32>,
    /// Static row-major bias logits for `H_res` (`[n * n]`).
    pub b_res: Vec<f32>,
    /// Positive `RMSNorm` epsilon applied to the flattened `[n * d]` stream input.
    pub rms_eps: f32,
}

impl MhcLayerSiteWeights {
    /// Constructs a validated static (bias-only) `mHC` site with empty dynamic projections.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`], [`Error::InvalidArgument`], or [`Error::NanPoisoning`] if
    /// dimensions, biases, or `rms_eps` are invalid.
    pub fn new_static(
        num_streams: usize,
        hidden_size: usize,
        b_pre: Vec<f32>,
        b_post: Vec<f32>,
        b_res: Vec<f32>,
        rms_eps: f32,
    ) -> Result<Self> {
        let site = Self {
            num_streams,
            hidden_size,
            phi_pre: Vec::new(),
            phi_post: Vec::new(),
            phi_res: Vec::new(),
            alpha_pre: ZERO_F32,
            alpha_post: ZERO_F32,
            alpha_res: ZERO_F32,
            b_pre,
            b_post,
            b_res,
            rms_eps,
        };
        site.validate()?;
        Ok(site)
    }

    /// Constructs a validated static near-identity `mHC` site (`b_pre = 0`, `b_post = 0`,
    /// `b_res` diagonal `0.0` and off-diagonal [`MHC_STATIC_IDENTITY_OFF_DIAG_LOGIT`]).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] if dimensions or `rms_eps`
    /// are invalid.
    pub fn static_identity(num_streams: usize, hidden_size: usize, rms_eps: f32) -> Result<Self> {
        let _flat = validate_stream_dims(num_streams, hidden_size)?;
        let res_len = checked_mul(num_streams, num_streams, "h_res size")?;
        let mut b_res = vec![MHC_STATIC_IDENTITY_OFF_DIAG_LOGIT; res_len];
        for (row_idx, row) in b_res.chunks_exact_mut(num_streams).enumerate() {
            if let Some(diag) = row.get_mut(row_idx) {
                *diag = ZERO_F32;
            }
        }
        Self::new_static(
            num_streams,
            hidden_size,
            vec![ZERO_F32; num_streams],
            vec![ZERO_F32; num_streams],
            b_res,
            rms_eps,
        )
    }

    /// Returns `true` when all three dynamic projection matrices are empty (static bias-only mode).
    #[must_use]
    pub const fn is_static(&self) -> bool {
        self.phi_pre.is_empty() && self.phi_post.is_empty() && self.phi_res.is_empty()
    }

    /// Validates all tensor shapes, scalar parameters, and finiteness invariants.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`], [`Error::InvalidArgument`], or [`Error::NanPoisoning`]
    /// when any shape or scalar invariant is violated.
    pub fn validate(&self) -> Result<()> {
        let flat_dim = validate_stream_dims(self.num_streams, self.hidden_size)?;
        let res_len = checked_mul(self.num_streams, self.num_streams, "h_res size")?;

        if !self.rms_eps.is_finite() || self.rms_eps <= ZERO_F32 {
            return Err(arg_err(format!(
                "mHC rms_eps must be finite and > 0.0, got {}",
                self.rms_eps
            )));
        }
        if !self.alpha_pre.is_finite()
            || !self.alpha_post.is_finite()
            || !self.alpha_res.is_finite()
        {
            return Err(arg_err(format!(
                "mHC alpha factors must be finite, got ({}, {}, {})",
                self.alpha_pre, self.alpha_post, self.alpha_res
            )));
        }
        if self.b_pre.len() != self.num_streams {
            return Err(shape_err(format!(
                "mHC b_pre len {} != num_streams {}",
                self.b_pre.len(),
                self.num_streams
            )));
        }
        if self.b_post.len() != self.num_streams {
            return Err(shape_err(format!(
                "mHC b_post len {} != num_streams {}",
                self.b_post.len(),
                self.num_streams
            )));
        }
        if self.b_res.len() != res_len {
            return Err(shape_err(format!(
                "mHC b_res len {} != num_streams^2 {res_len}",
                self.b_res.len()
            )));
        }

        ensure_all_finite(&self.b_pre, "mHC b_pre")?;
        ensure_all_finite(&self.b_post, "mHC b_post")?;
        ensure_all_finite(&self.b_res, "mHC b_res")?;

        if !self.is_static() {
            let pre_post_len = checked_mul(self.num_streams, flat_dim, "phi_pre/phi_post size")?;
            let phi_res_len = checked_mul(res_len, flat_dim, "phi_res size")?;
            if self.phi_pre.len() != pre_post_len {
                return Err(shape_err(format!(
                    "mHC phi_pre len {} != expected {pre_post_len}",
                    self.phi_pre.len()
                )));
            }
            if self.phi_post.len() != pre_post_len {
                return Err(shape_err(format!(
                    "mHC phi_post len {} != expected {pre_post_len}",
                    self.phi_post.len()
                )));
            }
            if self.phi_res.len() != phi_res_len {
                return Err(shape_err(format!(
                    "mHC phi_res len {} != expected {phi_res_len}",
                    self.phi_res.len()
                )));
            }
            ensure_all_finite(&self.phi_pre, "mHC phi_pre")?;
            ensure_all_finite(&self.phi_post, "mHC phi_post")?;
            ensure_all_finite(&self.phi_res, "mHC phi_res")?;
        }

        Ok(())
    }

    /// Computes per-token `mHC` coefficients (`H_pre`, `H_post`, and doubly-stochastic `H_res`)
    /// from flattened `[num_streams * hidden_size]` stream activations.
    ///
    /// Computes the `RMSNorm`-scaled flattened projection:
    /// - `h_pre = sigmoid(alpha_pre * proj_pre + b_pre)`
    /// - `h_post = 2.0 * sigmoid(alpha_post * proj_post + b_post)`
    /// - `h_res = spec.project_doubly_stochastic(alpha_res * proj_res + b_res)`
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on dimension or `spec.hc_mult` mismatches,
    /// [`Error::InvalidArgument`] if `spec` or site scalars are invalid, or
    /// [`Error::NanPoisoning`] if inputs or projected coefficients are non-finite or negative.
    pub fn compute_coefficients(
        &self,
        streams: &[f32],
        spec: &SinkhornMhcSpec,
    ) -> Result<MhcCoefficients> {
        self.validate()?;
        spec.validate(ArchId::DEEPSEEK_V3)
            .map_err(|err| arg_err(err.to_string()))?;
        if spec.hc_mult != self.num_streams {
            return Err(shape_err(format!(
                "mHC spec hc_mult {} != site num_streams {}",
                spec.hc_mult, self.num_streams
            )));
        }
        let flat_dim = checked_mul(self.num_streams, self.hidden_size, "flat_dim")?;
        if streams.len() != flat_dim {
            return Err(shape_err(format!(
                "mHC streams len {} != expected {flat_dim} ({} * {})",
                streams.len(),
                self.num_streams,
                self.hidden_size
            )));
        }
        ensure_all_finite(streams, ERR_NON_FINITE_STREAMS)?;

        let n = self.num_streams;
        let res_len = checked_mul(n, n, "h_res size")?;
        let mut h_pre = Vec::with_capacity(n);
        let mut h_post = Vec::with_capacity(n);
        let mut res_logits = Vec::with_capacity(res_len);

        if self.is_static() {
            for &bias in &self.b_pre {
                h_pre.push(f64_to_f32_lossy(sigmoid_f64(f64::from(bias)), ZERO_F32));
            }
            for &bias in &self.b_post {
                h_post.push(f64_to_f32_lossy(
                    MHC_POST_SIGMOID_SCALE * sigmoid_f64(f64::from(bias)),
                    ZERO_F32,
                ));
            }
            for &bias in &self.b_res {
                res_logits.push(f64::from(bias));
            }
        } else {
            let inv_rms = compute_inv_rms_f64(streams, self.rms_eps)?;
            let alpha_pre_f64 = f64::from(self.alpha_pre);
            let alpha_post_f64 = f64::from(self.alpha_post);
            let alpha_res_f64 = f64::from(self.alpha_res);

            for (row, &bias) in self.phi_pre.chunks_exact(flat_dim).zip(&self.b_pre) {
                let proj = dot_scaled_f64(row, streams, inv_rms);
                let logit = alpha_pre_f64.mul_add(proj, f64::from(bias));
                h_pre.push(f64_to_f32_lossy(sigmoid_f64(logit), ZERO_F32));
            }
            for (row, &bias) in self.phi_post.chunks_exact(flat_dim).zip(&self.b_post) {
                let proj = dot_scaled_f64(row, streams, inv_rms);
                let logit = alpha_post_f64.mul_add(proj, f64::from(bias));
                h_post.push(f64_to_f32_lossy(
                    MHC_POST_SIGMOID_SCALE * sigmoid_f64(logit),
                    ZERO_F32,
                ));
            }
            for (row, &bias) in self.phi_res.chunks_exact(flat_dim).zip(&self.b_res) {
                let proj = dot_scaled_f64(row, streams, inv_rms);
                res_logits.push(alpha_res_f64.mul_add(proj, f64::from(bias)));
            }
        }

        let projected = spec
            .project_doubly_stochastic(&res_logits)
            .map_err(|err| arg_err(err.to_string()))?;
        let mut h_res = Vec::with_capacity(res_len);
        for val in projected {
            if !val.is_finite() {
                return Err(Error::NanPoisoning(format!(
                    "{ERR_NON_FINITE_COEFFS}: projected h_res={val}"
                )));
            }
            if val < ZERO_F64 {
                return Err(Error::NanPoisoning(format!("{ERR_NEGATIVE_H_RES}: {val}")));
            }
            h_res.push(f64_to_f32_lossy(val, ZERO_F32));
        }

        let coeffs = MhcCoefficients {
            h_pre,
            h_post,
            h_res,
        };
        coeffs.validate(n)?;
        Ok(coeffs)
    }
}

/// Reduction strategy collapsing multi-stream `mHC` activations `[num_streams, hidden_size]`
/// back to a single `[hidden_size]` hidden vector before `final_norm` (`Track L207.B`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum MhcCollapseMode {
    /// Arithmetic mean across all parallel residual streams.
    #[default]
    Mean,
    /// Element-wise sum across all parallel residual streams.
    Sum,
}

impl MhcLayerSiteWeights {
    /// Computes per-token Sinkhorn `mHC` coefficients and reduces `state` into `out_branch_in`
    /// (`[hidden_size]`) prior to evaluating the attention or MLP sub-layer (`Track L207.B`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`], [`Error::InvalidArgument`], or [`Error::NanPoisoning`]
    /// if dimensions or values are invalid.
    pub fn mix_pre(
        &self,
        state: &MhcStreamState,
        spec: &SinkhornMhcSpec,
        out_branch_in: &mut [f32],
    ) -> Result<MhcCoefficients> {
        let coeffs = self.compute_coefficients(&state.streams, spec)?;
        state.read_branch_input(&coeffs.h_pre, out_branch_in)?;
        Ok(coeffs)
    }

    /// Applies the doubly-stochastic residual update (`H_res @ streams + H_post * branch_out`)
    /// after evaluating the attention or MLP sub-layer (`Track L207.B`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::NanPoisoning`] on invalid dimensions or values.
    pub fn mix_post(
        state: &mut MhcStreamState,
        coeffs: &MhcCoefficients,
        branch_out: &[f32],
        next_streams: &mut Vec<f32>,
    ) -> Result<()> {
        state.apply_branch_output_with_scratch(coeffs, branch_out, next_streams)
    }
}

/// Per-token `mHC` mixing coefficients produced by [`MhcLayerSiteWeights::compute_coefficients`].
#[derive(Debug, Clone, PartialEq)]
pub struct MhcCoefficients {
    /// Pre-branch stream reduction weights (`[num_streams]`).
    pub h_pre: Vec<f32>,
    /// Post-branch stream expansion weights (`[num_streams]`).
    pub h_post: Vec<f32>,
    /// Row-major doubly-stochastic residual mixing matrix (`[num_streams * num_streams]`).
    pub h_res: Vec<f32>,
}

impl MhcCoefficients {
    /// Validates vector lengths, finiteness, and non-negativity of `h_res`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on mismatched dimensions or [`Error::NanPoisoning`] on
    /// non-finite values or negative `h_res` entries.
    pub fn validate(&self, num_streams: usize) -> Result<()> {
        if num_streams < MIN_ACTIVE_HC_MULT {
            return Err(shape_err(format!(
                "mHC num_streams must be >= {MIN_ACTIVE_HC_MULT}, got {num_streams}"
            )));
        }
        let res_len = checked_mul(num_streams, num_streams, "h_res size")?;
        if self.h_pre.len() != num_streams {
            return Err(shape_err(format!(
                "mHC h_pre len {} != num_streams {num_streams}",
                self.h_pre.len()
            )));
        }
        if self.h_post.len() != num_streams {
            return Err(shape_err(format!(
                "mHC h_post len {} != num_streams {num_streams}",
                self.h_post.len()
            )));
        }
        if self.h_res.len() != res_len {
            return Err(shape_err(format!(
                "mHC h_res len {} != num_streams^2 {res_len}",
                self.h_res.len()
            )));
        }
        ensure_all_finite(&self.h_pre, ERR_NON_FINITE_COEFFS)?;
        ensure_all_finite(&self.h_post, ERR_NON_FINITE_COEFFS)?;
        ensure_all_finite(&self.h_res, ERR_NON_FINITE_COEFFS)?;
        if let Some(&neg) = self.h_res.iter().find(|val| **val < ZERO_F32) {
            return Err(Error::NanPoisoning(format!("{ERR_NEGATIVE_H_RES}: {neg}")));
        }
        Ok(())
    }

    /// Returns the maximum absolute deviation of any row sum or column sum of `h_res` from `1.0`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::NanPoisoning`] if `self` fails validation.
    pub fn max_birkhoff_deviation(&self, num_streams: usize) -> Result<f32> {
        self.validate(num_streams)?;
        let mut col_sums = vec![ZERO_F64; num_streams];
        let mut max_dev = ZERO_F64;
        for row in self.h_res.chunks_exact(num_streams) {
            let mut row_sum = ZERO_F64;
            for (col_sum, &cell) in col_sums.iter_mut().zip(row) {
                let cell_f64 = f64::from(cell);
                row_sum += cell_f64;
                *col_sum += cell_f64;
            }
            max_dev = max_dev.max((row_sum - ONE_F64).abs());
        }
        for col_sum in col_sums {
            max_dev = max_dev.max((col_sum - ONE_F64).abs());
        }
        Ok(f64_to_f32_lossy(max_dev, f32::INFINITY))
    }
}

/// Reusable scratch buffers for allocation-free multi-layer `mHC` residual propagation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MhcScratch {
    /// Scratch buffer receiving the reduced branch input (`[hidden_size]`).
    pub branch_in: Vec<f32>,
    /// Scratch buffer receiving the sub-layer branch output (`[hidden_size]`).
    pub branch_out: Vec<f32>,
    /// Scratch buffer holding the updated multi-stream tensor (`[num_streams * hidden_size]`).
    pub next_streams: Vec<f32>,
}

impl MhcScratch {
    /// Allocates reusable scratch buffers sized for `(num_streams, hidden_size)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if dimensions are invalid or overflow `usize`.
    pub fn new(num_streams: usize, hidden_size: usize) -> Result<Self> {
        let flat_dim = validate_stream_dims(num_streams, hidden_size)?;
        Ok(Self {
            branch_in: vec![ZERO_F32; hidden_size],
            branch_out: vec![ZERO_F32; hidden_size],
            next_streams: vec![ZERO_F32; flat_dim],
        })
    }

    fn ensure_sized(&mut self, hidden_size: usize, flat_dim: usize) {
        if self.branch_in.len() != hidden_size {
            self.branch_in.resize(hidden_size, ZERO_F32);
        }
        if self.branch_out.len() != hidden_size {
            self.branch_out.resize(hidden_size, ZERO_F32);
        }
        if self.next_streams.len() != flat_dim {
            self.next_streams.resize(flat_dim, ZERO_F32);
        }
    }
}

/// Multi-stream residual hidden state (`[num_streams, hidden_size]`, row-major) for `mHC`.
#[derive(Debug, Clone, PartialEq)]
pub struct MhcStreamState {
    /// Number of parallel residual streams (`n >= 2`).
    pub num_streams: usize,
    /// Per-stream hidden dimension (`d >= 1`).
    pub hidden_size: usize,
    /// Flattened row-major `[num_streams, hidden_size]` stream buffer.
    pub streams: Vec<f32>,
}

impl MhcStreamState {
    /// Initializes an `n`-stream state by replicating a single token `embedding` across all streams.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `num_streams < 2` or `embedding` is empty, or
    /// [`Error::NanPoisoning`] if `embedding` contains non-finite values.
    pub fn init_from_embedding(embedding: &[f32], num_streams: usize) -> Result<Self> {
        let hidden_size = embedding.len();
        let flat_dim = validate_stream_dims(num_streams, hidden_size)?;
        ensure_all_finite(embedding, "mHC initial embedding")?;
        let mut streams = Vec::with_capacity(flat_dim);
        for _stream_idx in ZERO_USIZE..num_streams {
            streams.extend_from_slice(embedding);
        }
        Ok(Self {
            num_streams,
            hidden_size,
            streams,
        })
    }

    /// Constructs a validated multi-stream state from an explicit `[num_streams * hidden_size]` buffer.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on shape mismatch or [`Error::NanPoisoning`] on non-finite data.
    pub fn from_streams(num_streams: usize, hidden_size: usize, streams: Vec<f32>) -> Result<Self> {
        let state = Self {
            num_streams,
            hidden_size,
            streams,
        };
        state.validate()?;
        Ok(state)
    }

    /// Validates internal shape and finiteness invariants.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::NanPoisoning`] on violation.
    pub fn validate(&self) -> Result<()> {
        let flat_dim = validate_stream_dims(self.num_streams, self.hidden_size)?;
        if self.streams.len() != flat_dim {
            return Err(shape_err(format!(
                "mHC streams len {} != expected {flat_dim} ({} * {})",
                self.streams.len(),
                self.num_streams,
                self.hidden_size
            )));
        }
        ensure_all_finite(&self.streams, ERR_NON_FINITE_STREAMS)?;
        Ok(())
    }

    /// Borrows stream slice `index` (`0..num_streams`) of length `hidden_size`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if state invariants fail or `index >= num_streams`.
    pub fn stream(&self, index: usize) -> Result<&[f32]> {
        self.validate()?;
        self.streams
            .chunks_exact(self.hidden_size)
            .nth(index)
            .ok_or_else(|| {
                shape_err(format!(
                    "mHC stream index {index} out of bounds for num_streams={}",
                    self.num_streams
                ))
            })
    }

    /// Collapses all parallel streams into a single `[hidden_size]` vector by arithmetic mean.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`], [`Error::InvalidArgument`], or [`Error::NanPoisoning`].
    pub fn collapse_mean(&self) -> Result<Vec<f32>> {
        self.validate()?;
        let denom = usize_to_f64(self.num_streams, "num_streams")?;
        let mut accum = vec![ZERO_F64; self.hidden_size];
        for stream in self.streams.chunks_exact(self.hidden_size) {
            for (dst, &src) in accum.iter_mut().zip(stream) {
                *dst += f64::from(src);
            }
        }
        let inv_n = ONE_F64 / denom;
        let out: Vec<f32> = accum
            .into_iter()
            .map(|sum| f64_to_f32_lossy(sum * inv_n, f32::NAN))
            .collect();
        ensure_all_finite(&out, "mHC collapse_mean output")?;
        Ok(out)
    }

    /// Collapses all parallel streams into a single `[hidden_size]` vector by element-wise sum.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::NanPoisoning`].
    pub fn collapse_sum(&self) -> Result<Vec<f32>> {
        self.validate()?;
        let mut accum = vec![ZERO_F64; self.hidden_size];
        for stream in self.streams.chunks_exact(self.hidden_size) {
            for (dst, &src) in accum.iter_mut().zip(stream) {
                *dst += f64::from(src);
            }
        }
        let out: Vec<f32> = accum
            .into_iter()
            .map(|sum| f64_to_f32_lossy(sum, f32::NAN))
            .collect();
        ensure_all_finite(&out, "mHC collapse_sum output")?;
        Ok(out)
    }

    /// Computes the branch input `out[j] = sum_i h_pre[i] * streams[i, j]` without heap allocation.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `h_pre.len() != num_streams` or `out.len() != hidden_size`,
    /// or [`Error::NanPoisoning`] if inputs or accumulated output are non-finite.
    pub fn read_branch_input(&self, h_pre: &[f32], out: &mut [f32]) -> Result<()> {
        self.validate()?;
        if h_pre.len() != self.num_streams {
            return Err(shape_err(format!(
                "mHC h_pre len {} != num_streams {}",
                h_pre.len(),
                self.num_streams
            )));
        }
        if out.len() != self.hidden_size {
            return Err(shape_err(format!(
                "mHC branch input buffer len {} != hidden_size {}",
                out.len(),
                self.hidden_size
            )));
        }
        ensure_all_finite(h_pre, ERR_NON_FINITE_COEFFS)?;

        out.fill(ZERO_F32);
        for (&weight, stream) in h_pre
            .iter()
            .zip(self.streams.chunks_exact(self.hidden_size))
        {
            for (dst, &src) in out.iter_mut().zip(stream) {
                *dst = weight.mul_add(src, *dst);
            }
        }
        ensure_all_finite(out, "mHC branch input")?;
        Ok(())
    }

    /// Applies the doubly-stochastic residual update atomically:
    /// `streams'[i, j] = sum_k h_res[i, k] * streams[k, j] + h_post[i] * branch_out[j]`.
    ///
    /// On error, `self.streams` is left unmodified.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on dimension mismatch or [`Error::NanPoisoning`] if any
    /// input or updated activation is non-finite.
    pub fn apply_branch_output(
        &mut self,
        coeffs: &MhcCoefficients,
        branch_out: &[f32],
    ) -> Result<()> {
        let mut next_streams = vec![ZERO_F32; self.streams.len()];
        self.apply_branch_output_with_scratch(coeffs, branch_out, &mut next_streams)
    }

    /// Applies the residual update using a caller-owned `next_streams` scratch buffer.
    ///
    /// On error, `self.streams` is left unmodified.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on dimension mismatch or [`Error::NanPoisoning`] if any
    /// input or updated activation is non-finite.
    pub fn apply_branch_output_with_scratch(
        &mut self,
        coeffs: &MhcCoefficients,
        branch_out: &[f32],
        next_streams: &mut Vec<f32>,
    ) -> Result<()> {
        self.validate()?;
        coeffs.validate(self.num_streams)?;
        if branch_out.len() != self.hidden_size {
            return Err(shape_err(format!(
                "mHC branch_out len {} != hidden_size {}",
                branch_out.len(),
                self.hidden_size
            )));
        }
        ensure_all_finite(branch_out, ERR_NON_FINITE_BRANCH_OUT)?;

        let flat_dim = self.streams.len();
        if next_streams.len() != flat_dim {
            next_streams.resize(flat_dim, ZERO_F32);
        }
        let d = self.hidden_size;
        let n = self.num_streams;
        for ((out_stream, res_row), &post_weight) in next_streams
            .chunks_exact_mut(d)
            .zip(coeffs.h_res.chunks_exact(n))
            .zip(&coeffs.h_post)
        {
            for (dst, &b_val) in out_stream.iter_mut().zip(branch_out) {
                *dst = post_weight * b_val;
            }
            for (&res_weight, in_stream) in res_row.iter().zip(self.streams.chunks_exact(d)) {
                for (dst, &src) in out_stream.iter_mut().zip(in_stream) {
                    *dst = res_weight.mul_add(src, *dst);
                }
            }
        }
        ensure_all_finite(next_streams, "mHC updated streams")?;
        mem::swap(&mut self.streams, next_streams);
        Ok(())
    }

    /// Executes one full `mHC` sub-layer step (coefficient projection, branch input reduction,
    /// `branch_fn(branch_in, branch_out)`, and doubly-stochastic residual update).
    ///
    /// On error, `self.streams` is left unmodified.
    ///
    /// # Errors
    /// Returns any error from [`MhcLayerSiteWeights::compute_coefficients`], `branch_fn`, or
    /// [`Self::apply_branch_output_with_scratch`].
    pub fn step_sublayer<F>(
        &mut self,
        site: &MhcLayerSiteWeights,
        spec: &SinkhornMhcSpec,
        branch_fn: F,
    ) -> Result<()>
    where
        F: FnOnce(&[f32], &mut [f32]) -> Result<()>,
    {
        let mut scratch = MhcScratch::new(self.num_streams, self.hidden_size)?;
        self.step_sublayer_with_scratch(site, spec, &mut scratch, branch_fn)
    }

    /// Executes one full `mHC` sub-layer step reusing caller-owned [`MhcScratch`] buffers to avoid
    /// per-layer `branch_in`, `branch_out`, and `next_streams` allocations.
    ///
    /// On error, `self.streams` is left unmodified.
    ///
    /// # Errors
    /// Returns any error from coefficient calculation, `branch_fn`, or residual application.
    pub fn step_sublayer_with_scratch<F>(
        &mut self,
        site: &MhcLayerSiteWeights,
        spec: &SinkhornMhcSpec,
        scratch: &mut MhcScratch,
        branch_fn: F,
    ) -> Result<()>
    where
        F: FnOnce(&[f32], &mut [f32]) -> Result<()>,
    {
        self.validate()?;
        if site.num_streams != self.num_streams || site.hidden_size != self.hidden_size {
            return Err(shape_err(format!(
                "mHC site dims ({}, {}) != state dims ({}, {})",
                site.num_streams, site.hidden_size, self.num_streams, self.hidden_size
            )));
        }
        let coeffs = site.compute_coefficients(&self.streams, spec)?;
        scratch.ensure_sized(self.hidden_size, self.streams.len());
        self.read_branch_input(&coeffs.h_pre, &mut scratch.branch_in)?;
        scratch.branch_out.fill(ZERO_F32);
        branch_fn(&scratch.branch_in, &mut scratch.branch_out)?;
        self.apply_branch_output_with_scratch(
            &coeffs,
            &scratch.branch_out,
            &mut scratch.next_streams,
        )
    }
}

fn compute_inv_rms_f64(streams: &[f32], rms_eps: f32) -> Result<f64> {
    let len_f64 = usize_to_f64(streams.len(), "streams.len()")?;
    let mut sum_sq = ZERO_F64;
    for &val in streams {
        let v = f64::from(val);
        sum_sq = v.mul_add(v, sum_sq);
    }
    let mean_sq = sum_sq / len_f64;
    let inv_rms = ONE_F64 / (mean_sq + f64::from(rms_eps)).sqrt();
    if !inv_rms.is_finite() {
        return Err(Error::NanPoisoning(format!(
            "mHC inverse RMS became non-finite: {inv_rms}"
        )));
    }
    Ok(inv_rms)
}

fn dot_scaled_f64(weights: &[f32], streams: &[f32], inv_rms: f64) -> f64 {
    let mut sum = ZERO_F64;
    for (&weight, &act) in weights.iter().zip(streams) {
        let scaled = f64::from(act) * inv_rms;
        sum = f64::from(weight).mul_add(scaled, sum);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::deepseek::{DEFAULT_HC_EPS, DEFAULT_HC_MULT, DEFAULT_HC_SINKHORN_ITERS};

    fn default_spec() -> SinkhornMhcSpec {
        SinkhornMhcSpec {
            hc_mult: DEFAULT_HC_MULT,
            sinkhorn_iters: DEFAULT_HC_SINKHORN_ITERS,
            eps: DEFAULT_HC_EPS,
        }
    }

    fn deterministic_angle(seed: usize) -> f64 {
        let seed_u32 = u32::try_from(seed).expect("test seed fits in u32");
        f64::from(seed_u32) * 0.37
    }

    fn make_dynamic_site(
        layer_idx: usize,
        num_streams: usize,
        hidden_size: usize,
    ) -> MhcLayerSiteWeights {
        let flat_dim = num_streams * hidden_size;
        let res_len = num_streams * num_streams;
        let phi_pre: Vec<f32> = (0..(num_streams * flat_dim))
            .map(|i| {
                f64_to_f32_lossy(
                    deterministic_angle(layer_idx * 97 + i * 3 + 1).sin() * 0.15,
                    0.0,
                )
            })
            .collect();
        let phi_post: Vec<f32> = (0..(num_streams * flat_dim))
            .map(|i| {
                f64_to_f32_lossy(
                    deterministic_angle(layer_idx * 101 + i * 5 + 2).cos() * 0.15,
                    0.0,
                )
            })
            .collect();
        let phi_res: Vec<f32> = (0..(res_len * flat_dim))
            .map(|i| {
                f64_to_f32_lossy(
                    deterministic_angle(layer_idx * 103 + i * 7 + 3).sin() * 0.15,
                    0.0,
                )
            })
            .collect();
        let b_pre: Vec<f32> = (0..num_streams)
            .map(|i| f64_to_f32_lossy(deterministic_angle(layer_idx * 11 + i).sin() * 0.8, 0.0))
            .collect();
        let b_post: Vec<f32> = (0..num_streams)
            .map(|i| f64_to_f32_lossy(deterministic_angle(layer_idx * 13 + i).cos() * 0.8, 0.0))
            .collect();
        let b_res: Vec<f32> = (0..res_len)
            .map(|i| f64_to_f32_lossy(deterministic_angle(layer_idx * 17 + i * 2).sin() * 1.2, 0.0))
            .collect();
        MhcLayerSiteWeights {
            num_streams,
            hidden_size,
            phi_pre,
            phi_post,
            phi_res,
            alpha_pre: 0.25,
            alpha_post: 0.25,
            alpha_res: 0.25,
            b_pre,
            b_post,
            b_res,
            rms_eps: DEFAULT_MHC_RMS_EPS,
        }
    }

    fn l2_norm(values: &[f32]) -> f64 {
        values
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn test_mhc_doubly_stochastic_conservation_across_48_sublayers() {
        const STREAMS: usize = 4;
        const HIDDEN: usize = 16;
        const DEPTH: usize = 48;
        const BIRKHOFF_TOL: f32 = 1e-5;

        let spec = default_spec();
        let initial_streams: Vec<f32> = (0..(STREAMS * HIDDEN))
            .map(|i| f64_to_f32_lossy(deterministic_angle(i * 19 + 5).sin() * 1.7 + 0.3, 0.0))
            .collect();
        let mut state = MhcStreamState::from_streams(STREAMS, HIDDEN, initial_streams)
            .expect("valid initial streams");
        let init_sum = state.collapse_sum().expect("collapse_sum");
        let init_norm = l2_norm(&state.streams);
        let mut scratch = MhcScratch::new(STREAMS, HIDDEN).expect("scratch");

        for layer_idx in 0..DEPTH {
            let site = make_dynamic_site(layer_idx, STREAMS, HIDDEN);
            let coeffs = site
                .compute_coefficients(&state.streams, &spec)
                .expect("compute_coefficients");
            assert!(coeffs.h_res.iter().all(|&v| v.is_finite() && v >= 0.0));
            assert!(coeffs.h_pre.iter().all(|&v| v > 0.0 && v < 1.0));
            assert!(coeffs.h_post.iter().all(|&v| v > 0.0 && v < 2.0));
            let dev = coeffs
                .max_birkhoff_deviation(STREAMS)
                .expect("birkhoff deviation");
            assert!(
                dev <= BIRKHOFF_TOL,
                "layer {layer_idx}: max Birkhoff row/col deviation {dev} > {BIRKHOFF_TOL}"
            );

            let prev_norm = l2_norm(&state.streams);
            state
                .step_sublayer_with_scratch(&site, &spec, &mut scratch, |_branch_in, branch_out| {
                    branch_out.fill(0.0);
                    Ok(())
                })
                .expect("zero-branch sublayer step");
            let next_norm = l2_norm(&state.streams);
            assert!(
                next_norm <= prev_norm * (1.0 + 1e-5),
                "layer {layer_idx}: doubly-stochastic mixing expanded norm from {prev_norm} to {next_norm}"
            );
        }

        let final_sum = state.collapse_sum().expect("final collapse_sum");
        for (a, b) in init_sum.iter().zip(&final_sum) {
            assert!(
                (a - b).abs() < 5e-4,
                "stream sum drifted after {DEPTH} layers: init={a}, final={b}"
            );
        }
        assert!(l2_norm(&state.streams) <= init_norm * (1.0 + 1e-5));
    }

    #[test]
    fn test_mhc_uniform_embedding_identity_and_active_branch_stability() {
        const STREAMS: usize = 4;
        const HIDDEN: usize = 12;
        const DEPTH: usize = 48;

        let spec = default_spec();
        let embed: Vec<f32> = (0..HIDDEN)
            .map(|i| f64_to_f32_lossy(deterministic_angle(i + 2).cos() * 1.25, 0.0))
            .collect();

        // 1. Replicated embedding stays identical across all 4 streams under zero-branch mixing.
        let mut uniform_state =
            MhcStreamState::init_from_embedding(&embed, STREAMS).expect("init_from_embedding");
        let mean_before = uniform_state.collapse_mean().expect("collapse_mean");
        for (e, m) in embed.iter().zip(&mean_before) {
            assert!((e - m).abs() < 1e-6);
        }
        for layer_idx in 0..DEPTH {
            let site = make_dynamic_site(layer_idx, STREAMS, HIDDEN);
            uniform_state
                .step_sublayer(&site, &spec, |_branch_in, branch_out| {
                    branch_out.fill(0.0);
                    Ok(())
                })
                .expect("zero-branch step");
        }
        for s_idx in 0..STREAMS {
            let slice = uniform_state.stream(s_idx).expect("stream slice");
            for (e, &v) in embed.iter().zip(slice) {
                assert!(
                    (e - v).abs() < 2e-4,
                    "stream {s_idx} deviated from uniform embedding: expected={e}, got={v}"
                );
            }
        }

        // 2. Static near-identity preserves distinct streams across 48 stacked sublayers.
        let distinct: Vec<f32> = (0..(STREAMS * HIDDEN))
            .map(|i| f64_to_f32_lossy(deterministic_angle(i * 7 + 1).sin() * 2.0, 0.0))
            .collect();
        let id_site = MhcLayerSiteWeights::static_identity(STREAMS, HIDDEN, DEFAULT_MHC_RMS_EPS)
            .expect("static_identity");
        assert!(id_site.is_static());
        let id_coeffs = id_site
            .compute_coefficients(&distinct, &spec)
            .expect("static identity coeffs");
        assert!(
            id_coeffs
                .max_birkhoff_deviation(STREAMS)
                .expect("deviation")
                <= 1e-5
        );
        let mut id_state =
            MhcStreamState::from_streams(STREAMS, HIDDEN, distinct.clone()).expect("from_streams");
        for _layer in 0..DEPTH {
            id_state
                .step_sublayer(&id_site, &spec, |_branch_in, branch_out| {
                    branch_out.fill(0.0);
                    Ok(())
                })
                .expect("identity step");
        }
        for (orig, curr) in distinct.iter().zip(&id_state.streams) {
            assert!((orig - curr).abs() < 2e-4);
        }

        // 3. Non-zero residual branch stays finite and strictly bounded over 48 sublayers.
        let mut active_state =
            MhcStreamState::init_from_embedding(&embed, STREAMS).expect("init_from_embedding");
        let mut scratch = MhcScratch::new(STREAMS, HIDDEN).expect("scratch");
        for layer_idx in 0..DEPTH {
            let site = make_dynamic_site(layer_idx, STREAMS, HIDDEN);
            active_state
                .step_sublayer_with_scratch(&site, &spec, &mut scratch, |branch_in, branch_out| {
                    for (dst, &src) in branch_out.iter_mut().zip(branch_in) {
                        *dst = 0.05 * src.tanh();
                    }
                    Ok(())
                })
                .expect("active branch step");
        }
        assert!(active_state.streams.iter().all(|v| v.is_finite()));
        // Each layer adds at most 2 * 0.05 = 0.1 per coordinate per stream, so norm is tightly bounded.
        let max_abs = active_state
            .streams
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        assert!(max_abs < 8.0, "active stream amplitude blew up: {max_abs}");
    }

    #[test]
    fn test_mhc_rejects_dimension_mismatches_and_preserves_state_on_error() {
        let spec = default_spec();
        let site = make_dynamic_site(0, 4, 8);

        // Wrong stream buffer length.
        assert!(matches!(
            site.compute_coefficients(&[0.0; 16], &spec),
            Err(Error::InvalidShape(_))
        ));

        // Mismatched SinkhornMhcSpec hc_mult.
        let wrong_spec = SinkhornMhcSpec {
            hc_mult: 2,
            sinkhorn_iters: DEFAULT_HC_SINKHORN_ITERS,
            eps: DEFAULT_HC_EPS,
        };
        assert!(matches!(
            site.compute_coefficients(&[0.0; 32], &wrong_spec),
            Err(Error::InvalidShape(_))
        ));

        // Partial dynamic weights (mixed static and dynamic).
        let mut mixed_site = site.clone();
        mixed_site.phi_post.clear();
        assert!(matches!(mixed_site.validate(), Err(Error::InvalidShape(_))));

        // Invalid num_streams < 2 and empty embedding.
        assert!(matches!(
            MhcStreamState::init_from_embedding(&[1.0, 2.0], 1),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            MhcStreamState::init_from_embedding(&[], 4),
            Err(Error::InvalidShape(_))
        ));

        // Wrong rms_eps.
        assert!(matches!(
            MhcLayerSiteWeights::static_identity(4, 8, 0.0),
            Err(Error::InvalidArgument(_))
        ));

        // Wrong branch_out length and NaN branch output leave state untouched.
        let mut state = MhcStreamState::init_from_embedding(&[1.0; 8], 4).expect("state");
        let snapshot = state.streams.clone();
        let coeffs = site
            .compute_coefficients(&state.streams, &spec)
            .expect("coeffs");
        assert!(matches!(
            state.apply_branch_output(&coeffs, &[0.0; 4]),
            Err(Error::InvalidShape(_))
        ));
        assert_eq!(state.streams, snapshot);

        let mut bad_buf = [0.0_f32; 4];
        assert!(matches!(
            state.read_branch_input(&coeffs.h_pre, &mut bad_buf),
            Err(Error::InvalidShape(_))
        ));

        let nan_err = state.step_sublayer(&site, &spec, |_branch_in, branch_out| {
            branch_out[0] = f32::NAN;
            Ok(())
        });
        assert!(matches!(nan_err, Err(Error::NanPoisoning(_))));
        assert_eq!(state.streams, snapshot);

        let wrong_site = make_dynamic_site(1, 4, 6);
        assert!(matches!(
            state.step_sublayer(&wrong_site, &spec, |_branch_in, _branch_out| Ok(())),
            Err(Error::InvalidShape(_))
        ));
        assert_eq!(state.streams, snapshot);
    }
}
