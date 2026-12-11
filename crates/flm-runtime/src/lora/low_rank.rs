//! Strongly-typed low-rank `LoRA` matrix pairs and allocation-free projection evaluation.

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

/// Maximum bottleneck rank `r` evaluated directly on the stack without heap allocation.
pub const MAX_STACK_LORA_RANK: usize = 128;

/// Maximum bottleneck rank `r` representable exactly in IEEE-754 single precision (`2^24`).
const MAX_EXACT_F32_RANK: u32 = 1_u32 << 24;
const SHIFT_16_SCALE: f32 = 65_536.0;

/// Default `LoRA` scaling factor `alpha / r` when `lora_alpha` is omitted in metadata.
pub const DEFAULT_BASE_LORA_SCALE: f32 = flm_model::constants::LORA_SCALE;

/// Convert a positive `LoRA` rank `r` into `f32` without precision-loss casts.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `rank == 0` or `rank` exceeds `2^24`.
pub fn rank_to_f32(rank: usize) -> Result<f32> {
    if rank == 0 {
        return Err(Error::InvalidShape(
            "LoRA bottleneck rank must be strictly greater than zero".to_owned(),
        ));
    }
    let rank_u32 = u32::try_from(rank)
        .map_err(|err| Error::InvalidShape(format!("LoRA rank {rank} exceeds u32 range: {err}")))?;
    if rank_u32 > MAX_EXACT_F32_RANK {
        return Err(Error::InvalidShape(format!(
            "LoRA rank {rank} exceeds exact f32 integer bound {MAX_EXACT_F32_RANK}"
        )));
    }
    let hi = u16::try_from(rank_u32 >> 16).map_err(|err| {
        Error::InvalidShape(format!("LoRA rank {rank} high word overflow: {err}"))
    })?;
    let lo_mask: u32 = u32::from(u16::MAX);
    let lo = u16::try_from(rank_u32 & lo_mask)
        .map_err(|err| Error::InvalidShape(format!("LoRA rank {rank} low word overflow: {err}")))?;
    Ok(f32::from(hi).mul_add(SHIFT_16_SCALE, f32::from(lo)))
}

/// Strongly-typed destination of a validated `(lora_A, lora_B)` projection pair.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraProjectionKind {
    /// Decoder layer linear projection (`model.layers.<layer_idx>.<submodule>.<module>`).
    LayerProjection {
        /// Zero-based transformer decoder layer index.
        layer_idx: usize,
        /// Submodule namespace (e.g. `self_attn`, `attention`, `linear_attn`, `mlp`).
        submodule: String,
        /// Target linear module name (e.g. `q_proj`, `k_proj`, `v_proj`, `o_proj`, `down_proj`).
        module: String,
    },
    /// Final language-model output head (`lm_head` / `output`) projecting normalized hidden state
    /// (`[hidden_size]`) to vocabulary logits (`[vocab_size]`).
    LmHead,
}

/// Validated low-rank adaptation matrix pair `(A: [rank, in_features], B: [out_features, rank])`.
///
/// Computes the exact low-rank projection delta:
/// $$\Delta y = \left(\text{scale} \cdot \frac{\alpha}{r}\right) B (A x)
///            = x A^\top B^\top \cdot \frac{\alpha}{r} \cdot \text{scale}.$$
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraLowRankPair {
    /// Canonical target identifier (without `.lora_A` / `.lora_B` suffix).
    pub target: String,
    /// Strongly-typed projection destination.
    pub kind: LoraProjectionKind,
    /// Low-rank bottleneck dimension `r > 0`.
    pub rank: usize,
    /// Input feature dimension `in_features > 0` (`A` has shape `[rank, in_features]`).
    pub in_features: usize,
    /// Output feature dimension `out_features > 0` (`B` has shape `[out_features, rank]`).
    pub out_features: usize,
    /// `LoRA` scaling numerator `alpha` (intrinsic factor is `alpha / rank`).
    pub lora_alpha: f32,
    /// Precomputed intrinsic scaling factor `lora_alpha / rank`.
    base_scale: f32,
    /// Row-major down-projection matrix `A` of length `rank * in_features`.
    pub lora_a: Vec<f32>,
    /// Row-major up-projection matrix `B` of length `out_features * rank`.
    pub lora_b: Vec<f32>,
}

/// Specification for constructing a validated [`LoraLowRankPair`].
#[derive(Debug, Clone)]
pub struct LoraLowRankSpec {
    /// Canonical target path.
    pub target: String,
    /// Target projection classification.
    pub kind: LoraProjectionKind,
    /// Bottleneck rank `r`.
    pub rank: usize,
    /// Input dimension `in_features`.
    pub in_features: usize,
    /// Output dimension `out_features`.
    pub out_features: usize,
    /// Scaling numerator `lora_alpha`.
    pub lora_alpha: f32,
    /// Row-major down-projection matrix `A: [rank, in_features]`.
    pub lora_a: Vec<f32>,
    /// Row-major up-projection matrix `B: [out_features, rank]`.
    pub lora_b: Vec<f32>,
}

impl LoraLowRankPair {
    /// Validate dimensions and finiteness and build a [`LoraLowRankPair`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Config`] if any dimension is zero, overflows,
    /// disagrees with `lora_a` / `lora_b` lengths, or contains non-finite values.
    pub fn new(spec: LoraLowRankSpec) -> Result<Self> {
        let rank_f32 = rank_to_f32(spec.rank)?;
        if spec.in_features == 0 {
            return Err(Error::InvalidShape(format!(
                "LoRA target '{}' has zero in_features",
                spec.target
            )));
        }
        if spec.out_features == 0 {
            return Err(Error::InvalidShape(format!(
                "LoRA target '{}' has zero out_features",
                spec.target
            )));
        }
        if !spec.lora_alpha.is_finite() {
            return Err(Error::Config(format!(
                "LoRA target '{}' has non-finite lora_alpha {}",
                spec.target, spec.lora_alpha
            )));
        }
        let expected_a = spec.rank.checked_mul(spec.in_features).ok_or_else(|| {
            Error::InvalidShape(format!(
                "LoRA A shape [{}, {}] overflows for '{}'",
                spec.rank, spec.in_features, spec.target
            ))
        })?;
        if spec.lora_a.len() != expected_a {
            return Err(Error::InvalidShape(format!(
                "LoRA A length {} does not match [rank={}, in_features={}] ({expected_a}) for '{}'",
                spec.lora_a.len(),
                spec.rank,
                spec.in_features,
                spec.target
            )));
        }
        let expected_b = spec.out_features.checked_mul(spec.rank).ok_or_else(|| {
            Error::InvalidShape(format!(
                "LoRA B shape [{}, {}] overflows for '{}'",
                spec.out_features, spec.rank, spec.target
            ))
        })?;
        if spec.lora_b.len() != expected_b {
            return Err(Error::InvalidShape(format!(
                "LoRA B length {} does not match [out_features={}, rank={}] ({expected_b}) for '{}'",
                spec.lora_b.len(),
                spec.out_features,
                spec.rank,
                spec.target
            )));
        }
        if spec.lora_a.iter().any(|v| !v.is_finite()) {
            return Err(Error::Config(format!(
                "LoRA A tensor for '{}' contains NaN or Inf values",
                spec.target
            )));
        }
        if spec.lora_b.iter().any(|v| !v.is_finite()) {
            return Err(Error::Config(format!(
                "LoRA B tensor for '{}' contains NaN or Inf values",
                spec.target
            )));
        }
        let base_scale = spec.lora_alpha / rank_f32;
        if !base_scale.is_finite() {
            return Err(Error::Config(format!(
                "LoRA base scale alpha/r is non-finite for '{}'",
                spec.target
            )));
        }
        Ok(Self {
            target: spec.target,
            kind: spec.kind,
            rank: spec.rank,
            in_features: spec.in_features,
            out_features: spec.out_features,
            lora_alpha: spec.lora_alpha,
            base_scale,
            lora_a: spec.lora_a,
            lora_b: spec.lora_b,
        })
    }

    /// Intrinsic scaling factor `lora_alpha / rank`.
    #[must_use]
    pub const fn base_scale(&self) -> f32 {
        self.base_scale
    }

    /// Validate that `(input_len, output_len)` match `(self.in_features, self.out_features)`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on any input or output dimension mismatch.
    pub fn validate_io_dims(&self, input_len: usize, output_len: usize) -> Result<()> {
        if input_len != self.in_features {
            return Err(Error::InvalidShape(format!(
                "LoRA '{}' input dimension mismatch: got {input_len}, expected {}",
                self.target, self.in_features
            )));
        }
        if output_len != self.out_features {
            return Err(Error::InvalidShape(format!(
                "LoRA '{}' output dimension mismatch: got {output_len}, expected {}",
                self.target, self.out_features
            )));
        }
        Ok(())
    }

    /// Apply `output += (request_scale * (alpha / rank)) * (B @ (A @ input))` without heap
    /// allocation when `rank <= MAX_STACK_LORA_RANK` or `rank_scratch.len() >= rank`.
    ///
    /// When `request_scale == 0.0` or `self.base_scale == 0.0`, validates dimensions and finiteness
    /// and leaves `output` bit-identical.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `input`, `output`, or `rank_scratch` (for `rank > 128`)
    /// has an incompatible length, or [`Error::Config`] if `request_scale` is non-finite.
    pub fn apply_scaled_with_scratch(
        &self,
        input: &[f32],
        output: &mut [f32],
        request_scale: f32,
        rank_scratch: &mut [f32],
    ) -> Result<()> {
        if !request_scale.is_finite() {
            return Err(Error::Config(format!(
                "LoRA '{}' request scale must be finite, got {request_scale}",
                self.target
            )));
        }
        self.validate_io_dims(input.len(), output.len())?;
        let effective_scale = request_scale * self.base_scale;
        if effective_scale == 0.0 {
            return Ok(());
        }
        if !effective_scale.is_finite() {
            return Err(Error::Config(format!(
                "LoRA '{}' effective scale overflowed to non-finite value",
                self.target
            )));
        }

        let mut stack_arr = [0.0_f32; MAX_STACK_LORA_RANK];
        if let Some(stack_buf) = stack_arr.get_mut(..self.rank) {
            self.accumulate_gemv(effective_scale, input, stack_buf, output);
            return Ok(());
        }

        let Some(caller_buf) = rank_scratch.get_mut(..self.rank) else {
            return Err(Error::InvalidShape(format!(
                "LoRA '{}' rank {} exceeds stack bound {MAX_STACK_LORA_RANK} and caller rank_scratch length {}",
                self.target,
                self.rank,
                rank_scratch.len()
            )));
        };
        self.accumulate_gemv(effective_scale, input, caller_buf, output);
        Ok(())
    }

    fn accumulate_gemv(
        &self,
        effective_scale: f32,
        input: &[f32],
        rank_hidden: &mut [f32],
        output: &mut [f32],
    ) {
        for (slot, a_row) in rank_hidden
            .iter_mut()
            .zip(self.lora_a.chunks_exact(self.in_features))
        {
            let mut dot = 0.0_f32;
            for (&a_val, &x_val) in a_row.iter().zip(input.iter()) {
                dot += a_val * x_val;
            }
            *slot = dot;
        }
        for (y_slot, b_row) in output.iter_mut().zip(self.lora_b.chunks_exact(self.rank)) {
            let mut up = 0.0_f32;
            for (&b_val, &h_val) in b_row.iter().zip(rank_hidden.iter()) {
                up += b_val * h_val;
            }
            *y_slot += effective_scale * up;
        }
    }

    /// Apply `output += (request_scale * (alpha / rank)) * (B @ (A @ input))` using stack rank
    /// storage (`rank <= MAX_STACK_LORA_RANK`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on dimension mismatch or if `rank > MAX_STACK_LORA_RANK`
    /// (use [`Self::apply_scaled_with_scratch`] with a preallocated [`LoraEvalScratch`] for ranks
    /// above `128`), or [`Error::Config`] on non-finite `request_scale`.
    pub fn apply_scaled(
        &self,
        input: &[f32],
        output: &mut [f32],
        request_scale: f32,
    ) -> Result<()> {
        self.apply_scaled_with_scratch(input, output, request_scale, &mut [])
    }
}

/// Reusable preallocated workspace for allocation-free per-token `LoRA` evaluation.
#[derive(Debug, Clone, Default)]
pub struct LoraEvalScratch {
    pub(crate) normed_hidden: Vec<f32>,
    pub(crate) rank_buf: Vec<f32>,
}

impl LoraEvalScratch {
    /// Construct an empty scratch buffer that sizes itself once before the decode loop.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            normed_hidden: Vec::new(),
            rank_buf: Vec::new(),
        }
    }

    /// Construct a preallocated scratch workspace sized for `hidden_size` and `max_rank`.
    #[must_use]
    pub fn with_capacity(hidden_size: usize, max_rank: usize) -> Self {
        let rank_cap = if max_rank > MAX_STACK_LORA_RANK {
            max_rank
        } else {
            0
        };
        Self {
            normed_hidden: vec![0.0_f32; hidden_size],
            rank_buf: vec![0.0_f32; rank_cap],
        }
    }

    /// Ensure buffers are pre-sized for `hidden_size` and `max_rank` once ahead of steady-state decode.
    pub fn prepare(&mut self, hidden_size: usize, max_rank: usize) {
        if self.normed_hidden.len() != hidden_size {
            self.normed_hidden.resize(hidden_size, 0.0_f32);
        }
        if max_rank > MAX_STACK_LORA_RANK && self.rank_buf.len() < max_rank {
            self.rank_buf.resize(max_rank, 0.0_f32);
        }
    }

    /// Mutable access to the rank bottleneck buffer for large-rank (`r > 128`) evaluation.
    pub fn rank_slice_mut(&mut self) -> &mut [f32] {
        &mut self.rank_buf
    }
}
