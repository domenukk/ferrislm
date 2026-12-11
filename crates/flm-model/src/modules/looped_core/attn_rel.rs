//! Zero-`RoPE` relative bias, `log(pos)` scaling, and causal short convolution (`Track L198.B`).
//!
//! Includes dynamic relative position bias (`d_rel`), uncapped `log(pos)` temperature scaling,
//! per-head L2 clipping, parameter-free value `RMSNorm`, and rolling ring-buffer causal depthwise
//! 1D short convolution (`sconv_kernel_size = 4`).

use flm_common::{Error, Result, sampling::f64_to_f32_lossy};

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

fn usize_to_f64_exact(value: usize, label: &str) -> Result<f64> {
    let v_u32 = u32::try_from(value)
        .map_err(|err| arg_err(format!("{label} ({value}) exceeds u32 precision: {err}")))?;
    Ok(f64::from(v_u32))
}

/// Computes the uncapped logarithmic attention temperature multiplier:
/// `scale_factor(pos) = 1.0 + alpha * ln(max(pos, n_floor) / n_floor).max(0.0)`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `n_floor == 0`, `alpha` is non-finite or negative, or
/// `pos` / `n_floor` exceeds `u32::MAX`.
pub fn log_pos_temperature_scale(pos: usize, n_floor: usize, alpha: f32) -> Result<f32> {
    if n_floor == ZERO_USIZE {
        return Err(arg_err(
            "log_pos_temperature_scale requires n_floor > 0".to_owned(),
        ));
    }
    if !alpha.is_finite() || alpha < ZERO_F32 {
        return Err(arg_err(format!(
            "log_pos_temperature_scale requires finite alpha >= 0, got {alpha}"
        )));
    }
    let effective = pos.max(n_floor);
    let eff_f64 = usize_to_f64_exact(effective, "effective_pos")?;
    let floor_f64 = usize_to_f64_exact(n_floor, "n_floor")?;
    let ln_ratio = (eff_f64 / floor_f64).ln().max(ZERO_F64);
    let scaled = ONE_F64 + f64::from(alpha) * ln_ratio;
    Ok(f64_to_f32_lossy(scaled, ONE_F32))
}

/// Clips `vec` in place so its Euclidean norm satisfies `||vec||_2 <= threshold`.
///
/// # Errors
/// Returns [`Error::InvalidArgument`] if `threshold` is non-finite or `<= 0.0`.
pub fn apply_l2_clip_inplace(vec: &mut [f32], threshold: f32) -> Result<()> {
    if !threshold.is_finite() || threshold <= ZERO_F32 {
        return Err(arg_err(format!(
            "L2 clip threshold must be finite and > 0, got {threshold}"
        )));
    }
    let mut sum_sq = ZERO_F64;
    for &x in vec.iter() {
        let xf = f64::from(x);
        sum_sq += xf * xf;
    }
    let norm = sum_sq.sqrt();
    let limit = f64::from(threshold);
    if norm > limit {
        let scale = f64_to_f32_lossy(limit / norm, ONE_F32);
        for slot in vec.iter_mut() {
            *slot *= scale;
        }
    }
    Ok(())
}

/// Applies parameter-free root-mean-square normalization in place (`use_value_norm_no_gamma`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `vec` is empty or [`Error::InvalidArgument`] if `eps <= 0.0`.
pub fn rms_norm_no_gamma_inplace(vec: &mut [f32], eps: f64) -> Result<()> {
    if vec.is_empty() {
        return Err(shape_err(
            "rms_norm_no_gamma_inplace requires non-empty vector".to_owned(),
        ));
    }
    if !eps.is_finite() || eps <= ZERO_F64 {
        return Err(arg_err(format!(
            "rms_norm_no_gamma_inplace requires finite eps > 0, got {eps}"
        )));
    }
    let len_f64 = usize_to_f64_exact(vec.len(), "rms_norm_len")?;
    let mut sum_sq = ZERO_F64;
    for &x in vec.iter() {
        let xf = f64::from(x);
        sum_sq += xf * xf;
    }
    let inv_rms = f64_to_f32_lossy(ONE_F64 / (sum_sq / len_f64 + eps).sqrt(), ONE_F32);
    for slot in vec.iter_mut() {
        *slot *= inv_rms;
    }
    Ok(())
}

/// Shift-invariant zero-`RoPE` dynamic relative position bias (`d_rel`, clamped to `rel_extent`).
///
/// Because `bias(h, query_pos, key_pos)` depends only on the query's relative projection `r_q[h]`
/// and the clamped relative distance `min(query_pos - key_pos, rel_extent)`, cached keys and values
/// remain strictly position-free (`NoPE`) and directly mountable from `FLMIKV1` cartridges.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicRelPosBias {
    /// Query attention head count.
    pub num_heads: usize,
    /// Input hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Projected relative feature width per head (`d_rel`, `16` in `Inkling-2-Mini`).
    pub d_rel: usize,
    /// Maximum clamped causal distance (`rel_extent`, `1,024` in `Inkling-2-Mini`).
    pub rel_extent: usize,
    /// Optional per-head L2 clipping threshold for projected `r_q` (`rel_l2_clip_threshold`).
    pub rel_l2_clip_threshold: Option<f32>,
    /// Row-major query relative projection `wr_du` of shape `[num_heads * d_rel, hidden_size]`.
    pub wr_proj: Vec<f32>,
    /// Per-head relative distance table `rel_logits_proj` of shape `[num_heads, rel_extent + 1, d_rel]`.
    pub rel_logits_proj: Vec<f32>,
}

impl DynamicRelPosBias {
    /// Constructs and validates a [`DynamicRelPosBias`] module.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on zero/mismatched tensor sizes or [`Error::InvalidArgument`]
    /// on non-finite parameters.
    pub fn new(
        num_heads: usize,
        hidden_size: usize,
        d_rel: usize,
        rel_extent: usize,
        rel_l2_clip_threshold: Option<f32>,
        wr_proj: Vec<f32>,
        rel_logits_proj: Vec<f32>,
    ) -> Result<Self> {
        let bias = Self {
            num_heads,
            hidden_size,
            d_rel,
            rel_extent,
            rel_l2_clip_threshold,
            wr_proj,
            rel_logits_proj,
        };
        bias.validate()?;
        Ok(bias)
    }

    /// Validates shapes, clipping threshold, and weight finiteness.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] on invalid weights/bounds.
    pub fn validate(&self) -> Result<()> {
        if self.num_heads == ZERO_USIZE
            || self.hidden_size == ZERO_USIZE
            || self.d_rel == ZERO_USIZE
            || self.rel_extent == ZERO_USIZE
        {
            return Err(shape_err(format!(
                "DynamicRelPosBias dimensions must be non-zero (heads={}, hidden={}, d_rel={}, extent={})",
                self.num_heads, self.hidden_size, self.d_rel, self.rel_extent
            )));
        }
        let buckets = self
            .rel_extent
            .checked_add(ONE_USIZE)
            .ok_or_else(|| shape_err("rel_extent + 1 overflow".to_owned()))?;
        let proj_rows = checked_mul(self.num_heads, self.d_rel, "wr_proj rows")?;
        let wr_expected = checked_mul(proj_rows, self.hidden_size, "wr_proj len")?;
        if self.wr_proj.len() != wr_expected {
            return Err(shape_err(format!(
                "wr_proj len {} != expected {wr_expected}",
                self.wr_proj.len()
            )));
        }
        let table_head_stride = checked_mul(buckets, self.d_rel, "rel table head stride")?;
        let table_expected = checked_mul(self.num_heads, table_head_stride, "rel_logits_proj")?;
        if self.rel_logits_proj.len() != table_expected {
            return Err(shape_err(format!(
                "rel_logits_proj len {} != expected {table_expected}",
                self.rel_logits_proj.len()
            )));
        }
        if let Some(clip) = self.rel_l2_clip_threshold
            && (!clip.is_finite() || clip <= ZERO_F32)
        {
            return Err(arg_err(format!(
                "rel_l2_clip_threshold must be finite and > 0, got {clip}"
            )));
        }
        if self.wr_proj.iter().any(|v| !v.is_finite())
            || self.rel_logits_proj.iter().any(|v| !v.is_finite())
        {
            return Err(arg_err(
                "DynamicRelPosBias contains non-finite weights".to_owned(),
            ));
        }
        Ok(())
    }

    /// Projects a normalized token hidden vector `x_norm` (`[hidden_size]`) into
    /// `rel_q_out` (`[num_heads * d_rel]`), applying optional per-head L2 clipping.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if slice lengths mismatch.
    pub fn project_query_rel_into(&self, x_norm: &[f32], rel_q_out: &mut [f32]) -> Result<()> {
        let out_dim = checked_mul(self.num_heads, self.d_rel, "rel_q_out")?;
        if x_norm.len() != self.hidden_size || rel_q_out.len() != out_dim {
            return Err(shape_err(format!(
                "project_query_rel_into mismatch: x={} (expected {}), out={} (expected {out_dim})",
                x_norm.len(),
                self.hidden_size,
                rel_q_out.len()
            )));
        }
        for (row, dst) in self
            .wr_proj
            .chunks_exact(self.hidden_size)
            .zip(rel_q_out.iter_mut())
        {
            let mut acc = ZERO_F32;
            for (&w, &x) in row.iter().zip(x_norm.iter()) {
                acc += w * x;
            }
            *dst = acc;
        }
        if let Some(clip) = self.rel_l2_clip_threshold {
            for head_slice in rel_q_out.chunks_exact_mut(self.d_rel) {
                apply_l2_clip_inplace(head_slice, clip)?;
            }
        }
        Ok(())
    }

    /// Evaluates the shift-invariant causal relative bias `dot(r_q[head], table[head, min(delta, rel_extent)])`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `key_pos > query_pos` or `head >= num_heads`, or
    /// [`Error::InvalidShape`] if `rel_q_all.len() != num_heads * d_rel`.
    pub fn bias_for_positions(
        &self,
        rel_q_all: &[f32],
        head: usize,
        query_pos: usize,
        key_pos: usize,
    ) -> Result<f32> {
        let delta = query_pos.checked_sub(key_pos).ok_or_else(|| {
            arg_err(format!(
                "causal relative bias violation: key_pos ({key_pos}) > query_pos ({query_pos})"
            ))
        })?;
        self.bias_for_distance(rel_q_all, head, delta)
    }

    /// Evaluates the clamped relative bias for causal distance `delta` (`clamped = delta.min(rel_extent)`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `head >= num_heads` or [`Error::InvalidShape`] on slice mismatch.
    pub fn bias_for_distance(&self, rel_q_all: &[f32], head: usize, delta: usize) -> Result<f32> {
        if head >= self.num_heads {
            return Err(arg_err(format!(
                "head {head} out of bounds (num_heads={})",
                self.num_heads
            )));
        }
        let q_start = checked_mul(head, self.d_rel, "rel_q start")?;
        let q_end = q_start
            .checked_add(self.d_rel)
            .ok_or_else(|| shape_err("rel_q end overflow".to_owned()))?;
        let r_q = rel_q_all
            .get(q_start..q_end)
            .ok_or_else(|| shape_err("rel_q_all slice out of bounds".to_owned()))?;
        let clamped_dist = delta.min(self.rel_extent);
        let buckets = self.rel_extent + ONE_USIZE;
        let head_offset = checked_mul(head, buckets, "rel head offset")?;
        let bucket_idx = head_offset
            .checked_add(clamped_dist)
            .ok_or_else(|| shape_err("rel bucket index overflow".to_owned()))?;
        let t_start = checked_mul(bucket_idx, self.d_rel, "rel table start")?;
        let t_end = t_start
            .checked_add(self.d_rel)
            .ok_or_else(|| shape_err("rel table end overflow".to_owned()))?;
        let basis = self
            .rel_logits_proj
            .get(t_start..t_end)
            .ok_or_else(|| shape_err("rel_logits_proj slice out of bounds".to_owned()))?;
        let mut acc = ZERO_F32;
        for (&qv, &bv) in r_q.iter().zip(basis.iter()) {
            acc += qv * bv;
        }
        Ok(acc)
    }
}

/// Rolling ring-buffer state storing the trailing `kernel_size - 1` input frames for a causal
/// depthwise 1D short convolution.
#[derive(Debug, Clone, PartialEq)]
pub struct ShortConvRingState {
    channels: usize,
    history_len: usize,
    ring: Vec<f32>,
    write_slot: usize,
}

impl ShortConvRingState {
    /// Creates a zero-initialized rolling ring buffer for `(channels, kernel_size)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `channels == 0`, `kernel_size == 0`, or size overflows.
    pub fn new(channels: usize, kernel_size: usize) -> Result<Self> {
        if channels == ZERO_USIZE || kernel_size == ZERO_USIZE {
            return Err(shape_err(format!(
                "ShortConvRingState requires non-zero channels ({channels}) and kernel_size ({kernel_size})"
            )));
        }
        let history_len = kernel_size - ONE_USIZE;
        let buf_len = checked_mul(history_len, channels, "sconv ring")?;
        Ok(Self {
            channels,
            history_len,
            ring: vec![ZERO_F32; buf_len],
            write_slot: ZERO_USIZE,
        })
    }

    /// Channel width managed by this ring buffer.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Number of prior frames retained (`kernel_size - 1`).
    #[must_use]
    pub const fn history_len(&self) -> usize {
        self.history_len
    }

    /// Clears all retained history frames back to zero.
    pub fn reset(&mut self) {
        self.ring.fill(ZERO_F32);
        self.write_slot = ZERO_USIZE;
    }

    /// Returns the flat history slice in chronological order (oldest -> most recent).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on internal bounds mismatch.
    pub fn chronological_snapshot(&self) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(self.ring.len());
        for age_idx in ZERO_USIZE..self.history_len {
            let slot = (self.write_slot + age_idx).rem_euclid(self.history_len);
            let start = checked_mul(slot, self.channels, "sconv slot start")?;
            let end = start + self.channels;
            let frame = self
                .ring
                .get(start..end)
                .ok_or_else(|| shape_err("sconv ring snapshot OOB".to_owned()))?;
            out.extend_from_slice(frame);
        }
        Ok(out)
    }

    /// Restores chronological history frames (length `(kernel_size - 1) * channels`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `chronological.len()` mismatches.
    pub fn restore_chronological(&mut self, chronological: &[f32]) -> Result<()> {
        if chronological.len() != self.ring.len() {
            return Err(shape_err(format!(
                "sconv restore len {} != expected {}",
                chronological.len(),
                self.ring.len()
            )));
        }
        self.ring.copy_from_slice(chronological);
        self.write_slot = ZERO_USIZE;
        Ok(())
    }

    fn slot_for_tap(&self, tap_idx: usize) -> Result<&[f32]> {
        let slot = (self.write_slot + tap_idx).rem_euclid(self.history_len);
        let start = checked_mul(slot, self.channels, "sconv tap start")?;
        let end = start + self.channels;
        self.ring
            .get(start..end)
            .ok_or_else(|| shape_err("sconv ring tap OOB".to_owned()))
    }

    fn push_frame(&mut self, x_t: &[f32]) -> Result<()> {
        if self.history_len == ZERO_USIZE {
            return Ok(());
        }
        let start = checked_mul(self.write_slot, self.channels, "sconv push start")?;
        let end = start + self.channels;
        let dst = self
            .ring
            .get_mut(start..end)
            .ok_or_else(|| shape_err("sconv ring push OOB".to_owned()))?;
        dst.copy_from_slice(x_t);
        self.write_slot = (self.write_slot + ONE_USIZE).rem_euclid(self.history_len);
        Ok(())
    }
}

/// Causal depthwise 1D short convolution (`[channels, kernel_size]`, oldest tap at index `0`,
/// current token at index `kernel_size - 1`).
#[derive(Debug, Clone, PartialEq)]
pub struct CausalShortConv1d {
    /// Channel width (`kv_heads * head_dim` or `hidden_size`).
    pub channels: usize,
    /// Convolution kernel width (`4` in `Inkling-2-Mini`).
    pub kernel_size: usize,
    /// Row-major depthwise weights `[channels, kernel_size]`.
    pub weight: Vec<f32>,
    /// Optional per-channel bias `[channels]`.
    pub bias: Option<Vec<f32>>,
}

impl CausalShortConv1d {
    /// Constructs and validates a [`CausalShortConv1d`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on zero/mismatched sizes or [`Error::InvalidArgument`] on
    /// non-finite weights.
    pub fn new(
        channels: usize,
        kernel_size: usize,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> Result<Self> {
        let conv = Self {
            channels,
            kernel_size,
            weight,
            bias,
        };
        conv.validate()?;
        Ok(conv)
    }

    /// Validates dimensions and finiteness.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`].
    pub fn validate(&self) -> Result<()> {
        if self.channels == ZERO_USIZE || self.kernel_size == ZERO_USIZE {
            return Err(shape_err(format!(
                "CausalShortConv1d requires non-zero channels ({}) and kernel_size ({})",
                self.channels, self.kernel_size
            )));
        }
        let expected = checked_mul(self.channels, self.kernel_size, "sconv weight")?;
        if self.weight.len() != expected {
            return Err(shape_err(format!(
                "sconv weight len {} != expected {expected}",
                self.weight.len()
            )));
        }
        if let Some(b) = &self.bias
            && b.len() != self.channels
        {
            return Err(shape_err(format!(
                "sconv bias len {} != channels {}",
                b.len(),
                self.channels
            )));
        }
        if self.weight.iter().any(|v| !v.is_finite()) {
            return Err(arg_err(
                "CausalShortConv1d weight contains non-finite value".to_owned(),
            ));
        }
        if let Some(b) = &self.bias
            && b.iter().any(|v| !v.is_finite())
        {
            return Err(arg_err(
                "CausalShortConv1d bias contains non-finite value".to_owned(),
            ));
        }
        Ok(())
    }

    /// Advances the causal depthwise convolution by one token `x_t` (`[channels]`), updating
    /// `state` in place and writing the convolved output to `out_t` (`[channels]`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if any dimension mismatches `self`.
    pub fn step_token(
        &self,
        state: &mut ShortConvRingState,
        x_t: &[f32],
        out_t: &mut [f32],
    ) -> Result<()> {
        if state.channels != self.channels || state.history_len + ONE_USIZE != self.kernel_size {
            return Err(shape_err(format!(
                "sconv state ({}, k={}) != layer ({}, k={})",
                state.channels,
                state.history_len + ONE_USIZE,
                self.channels,
                self.kernel_size
            )));
        }
        if x_t.len() != self.channels || out_t.len() != self.channels {
            return Err(shape_err(format!(
                "sconv token len mismatch: in={}, out={}, expected {}",
                x_t.len(),
                out_t.len(),
                self.channels
            )));
        }
        match &self.bias {
            Some(bias) => out_t.copy_from_slice(bias),
            None => out_t.fill(ZERO_F32),
        }
        let history_len = state.history_len;
        for tap_idx in ZERO_USIZE..history_len {
            let past_frame = state.slot_for_tap(tap_idx)?;
            for ((dst, &past_val), w_row) in out_t
                .iter_mut()
                .zip(past_frame.iter())
                .zip(self.weight.chunks_exact(self.kernel_size))
            {
                let w_tap = *w_row
                    .get(tap_idx)
                    .ok_or_else(|| shape_err("sconv tap weight OOB".to_owned()))?;
                *dst += w_tap * past_val;
            }
        }
        let curr_tap = self.kernel_size - ONE_USIZE;
        for ((dst, &curr_val), w_row) in out_t
            .iter_mut()
            .zip(x_t.iter())
            .zip(self.weight.chunks_exact(self.kernel_size))
        {
            let w_curr = *w_row
                .get(curr_tap)
                .ok_or_else(|| shape_err("sconv current tap OOB".to_owned()))?;
            *dst += w_curr * curr_val;
        }
        state.push_frame(x_t)
    }

    /// Processes a contiguous sequence `[seq_len, channels]` with exact parity against calling
    /// [`Self::step_token`] once per token.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if input/output lengths mismatch `seq_len * channels`.
    pub fn forward_sequence(
        &self,
        state: &mut ShortConvRingState,
        x_seq: &[f32],
        seq_len: usize,
        out_seq: &mut [f32],
    ) -> Result<()> {
        let total = checked_mul(seq_len, self.channels, "sconv sequence len")?;
        if x_seq.len() != total || out_seq.len() != total {
            return Err(shape_err(format!(
                "sconv sequence len mismatch: in={}, out={}, expected {total}",
                x_seq.len(),
                out_seq.len()
            )));
        }
        for (x_t, out_t) in x_seq
            .chunks_exact(self.channels)
            .zip(out_seq.chunks_exact_mut(self.channels))
        {
            self.step_token(state, x_t, out_t)?;
        }
        Ok(())
    }
}
