//! Activation arena layout and memory management for decode activations.
//!
//! Conforms to `docs/design/numerics_and_quant.md` §6.7.2:
//! - Decode activations are small (< 1 MiB total).
//! - One persistent scratch arena allocated once, sized to the worst-case layer.
//! - Sub-regions addressed by push-constant byte offsets aligned to 256 bytes.
//! - Residual stream is double-buffered (`h_a` / `h_b`) to eliminate intra-layer RAW hazards.
//! - Layer-0 dense intermediate scratch and layers 1..23 `MoE` scratch reuse the same arena space.

use std::ops::Range;

use gpu_compute::buffer::{BufferRef, DeviceBuffer};

use crate::{
    ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, NUM_EXPERTS,
        NUM_EXPERTS_PER_TOK, VOCAB_SIZE,
    },
};

/// 256-byte alignment required for Vulkan storage buffer offset alignments (VK-15).
pub const ARENA_BUFFER_ALIGNMENT: usize = 256;

/// Hard ceiling for persistent activation arena memory (1 MiB per `docs/design/numerics_and_quant.md` §6.7.2).
pub const MAX_ARENA_BYTES_BUDGET: usize = 1024 * 1024;

// Named string constants to eliminate bare string literals in library code (AGENTS.md §4).
const NAME_RESIDUAL_A: &str = "h_a";
const NAME_RESIDUAL_B: &str = "h_b";
const NAME_NORM_HIDDEN: &str = "h_norm";
const NAME_ATTENTION_OUT: &str = "h_attn";
const NAME_MLP_INPUT: &str = "m_in";
const NAME_MLP_OUT: &str = "h_mlp";
const NAME_ROUTER_LOGITS: &str = "router_logits";
const NAME_TOPK_INDICES: &str = "topk_indices";
const NAME_TOPK_WEIGHTS: &str = "topk_weights";
const NAME_EXPERT_SCRATCH: &str = "expert_scratch";
const NAME_LOGITS: &str = "logits";

/// Error returned when a requested arena slice exceeds the allocated buffer bounds.
pub const ERR_OUT_OF_BOUNDS: &str = "Requested arena region slice is out of bounds";
/// Error returned when a `DecodeAliased` activation arena exceeds [`MAX_ARENA_BYTES_BUDGET`] (`1 MiB`).
pub const ERR_ARENA_TOO_LARGE: &str = "Activation arena exceeds 1 MiB architectural budget";
/// Error returned when a `TrainingRetained` arena exceeds the admitted `ResourcePlan` activation cap.
pub const ERR_TRAINING_ARENA_CAP_EXCEEDED: &str =
    "TrainingRetained arena exceeds ResourcePlan activation working-set budget";
/// Error returned when `TrainingRetained` dimensions are zero or invalid.
pub const ERR_TRAINING_ARENA_ZERO_DIM: &str = "TrainingRetained arena dimensions must be non-zero";

/// Discrete sub-regions carved out of the persistent decode activation arena (`docs/design/numerics_and_quant.md` §6.7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArenaRegion {
    /// Double-buffered residual stream buffer A ($`h_a`$, whole token lifetime).
    ResidualA,
    /// Double-buffered residual stream buffer B ($`h_b`$, whole token lifetime).
    ResidualB,
    /// Pre-attention normalized hidden activations ($h_{norm}$, intra-layer lifetime).
    NormHidden,
    /// Attention projection output ($h_{attn}$, intra-layer lifetime).
    AttentionOut,
    /// Post-attention normalized hidden state fed into MLP ($m_{in}$, intra-layer lifetime).
    MlpInput,
    /// MLP or `MoE` combined block output ($h_{mlp}$, intra-layer lifetime).
    MlpOut,
    /// Expert router unnormalized/unmasked logits ($128$ floats, intra-layer lifetime).
    RouterLogits,
    /// Selected top-$k$ expert indices ($8$ `u32` elements, intra-layer lifetime).
    TopKIndices,
    /// Selected top-$k$ normalized routing weights ($8$ `f32` elements, intra-layer lifetime).
    TopKWeights,
    /// Worst-case scratch buffer reused between Layer 0 dense `SwiGLU` and `MoE` expert GEMV/down projs.
    ExpertScratch,
    /// Final token vocabulary projection logits ($157\,184$ floats, end of token).
    Logits,
}

impl ArenaRegion {
    /// Canonical name of the arena region corresponding to `docs/design/numerics_and_quant.md` §6.7.2.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ResidualA => NAME_RESIDUAL_A,
            Self::ResidualB => NAME_RESIDUAL_B,
            Self::NormHidden => NAME_NORM_HIDDEN,
            Self::AttentionOut => NAME_ATTENTION_OUT,
            Self::MlpInput => NAME_MLP_INPUT,
            Self::MlpOut => NAME_MLP_OUT,
            Self::RouterLogits => NAME_ROUTER_LOGITS,
            Self::TopKIndices => NAME_TOPK_INDICES,
            Self::TopKWeights => NAME_TOPK_WEIGHTS,
            Self::ExpertScratch => NAME_EXPERT_SCRATCH,
            Self::Logits => NAME_LOGITS,
        }
    }

    /// Zero-based numerical index of the arena region (0..11).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::ResidualA => 0,
            Self::ResidualB => 1,
            Self::NormHidden => 2,
            Self::AttentionOut => 3,
            Self::MlpInput => 4,
            Self::MlpOut => 5,
            Self::RouterLogits => 6,
            Self::TopKIndices => 7,
            Self::TopKWeights => 8,
            Self::ExpertScratch => 9,
            Self::Logits => 10,
        }
    }
}

/// Aligns a byte offset up to the nearest multiple of `ARENA_BUFFER_ALIGNMENT`.
const fn align_up(offset: usize, alignment: usize) -> usize {
    (offset + alignment - 1) & !(alignment - 1)
}

/// Pre-calculated memory layout and push-constant offsets for the activation arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActivationArenaLayout {
    /// Byte offsets for each of the 11 sub-regions.
    offsets: [usize; 11],
    /// Byte sizes for each of the 11 sub-regions.
    sizes: [usize; 11],
    /// Element counts for each of the 11 sub-regions.
    num_elements: [usize; 11],
    /// Total bytes required by the arena including all alignment padding.
    total_bytes: usize,
}

impl ActivationArenaLayout {
    /// Computes the activation arena layout from standard Flm-8B architectural constants.
    #[must_use]
    pub fn default_8b() -> Self {
        Self::from_dims(
            HIDDEN_SIZE,
            VOCAB_SIZE,
            DENSE_INTERMEDIATE_SIZE,
            NUM_EXPERTS,
            NUM_EXPERTS_PER_TOK,
            MOE_INTERMEDIATE_SIZE,
        )
    }

    /// Computes the activation arena layout for a specific model configuration.
    #[must_use]
    pub fn from_config(config: &ModelConfig) -> Self {
        Self::from_dims(
            config.hidden_size,
            config.vocab_size,
            config.intermediate_size,
            config.num_experts,
            config.num_experts_per_tok,
            config.moe_intermediate_size,
        )
    }

    /// Computes the layout from explicit model dimensions.
    #[must_use]
    pub fn from_dims(
        hidden_size: usize,
        vocab_size: usize,
        dense_intermediate_size: usize,
        num_experts: usize,
        num_experts_per_tok: usize,
        moe_intermediate_size: usize,
    ) -> Self {
        let f32_size = size_of::<f32>();
        let u32_size = size_of::<u32>();

        // 1. h_a: residual double buffer A
        let h_primary_elems = hidden_size;
        let h_primary_bytes = h_primary_elems * f32_size;

        // 2. h_b: residual double buffer B
        let h_secondary_elems = hidden_size;
        let h_secondary_bytes = h_secondary_elems * f32_size;

        // 3. h_norm: pre-attention norm
        let h_norm_elems = hidden_size;
        let h_norm_bytes = h_norm_elems * f32_size;

        // 4. h_attn: attention output
        let h_attn_elems = hidden_size;
        let h_attn_bytes = h_attn_elems * f32_size;

        // 5. m_in: post-attention norm (MLP input)
        let m_in_elems = hidden_size;
        let m_in_bytes = m_in_elems * f32_size;

        // 6. h_mlp: MLP / MoE combine output
        let h_mlp_elems = hidden_size;
        let h_mlp_bytes = h_mlp_elems * f32_size;

        // 7. router_logits: unnormalized logits for routed experts
        let router_logits_elems = num_experts;
        let router_logits_bytes = router_logits_elems * f32_size;

        // 8. topk_indices: selected expert indices
        let topk_indices_elems = num_experts_per_tok;
        let topk_indices_bytes = topk_indices_elems * u32_size;

        // 9. topk_weights: selected expert routing weights
        let topk_weights_elems = num_experts_per_tok;
        let topk_weights_bytes = topk_weights_elems * f32_size;

        // 10. expert_scratch: worst-case scratch between Layer 0 dense and layers 1..23 MoE
        // Layer 0 dense SwiGLU requires: gate + up + swiglu = 3 * dense_intermediate_size
        let dense_scratch_elems = dense_intermediate_size * 3;
        // MoE requires:
        // - gate/up/swiglu: num_experts_per_tok * moe_intermediate_size * 3
        // - expert down outputs: num_experts_per_tok * hidden_size
        let moe_scratch_elems =
            num_experts_per_tok * moe_intermediate_size * 3 + num_experts_per_tok * hidden_size;
        let expert_scratch_elems = dense_scratch_elems.max(moe_scratch_elems);
        let expert_scratch_bytes = expert_scratch_elems * f32_size;

        // 11. logits: full vocabulary projection logits
        let logits_elems = vocab_size;
        let logits_bytes = logits_elems * f32_size;

        let region_sizes = [
            h_primary_bytes,
            h_secondary_bytes,
            h_norm_bytes,
            h_attn_bytes,
            m_in_bytes,
            h_mlp_bytes,
            router_logits_bytes,
            topk_indices_bytes,
            topk_weights_bytes,
            expert_scratch_bytes,
            logits_bytes,
        ];

        let region_elems = [
            h_primary_elems,
            h_secondary_elems,
            h_norm_elems,
            h_attn_elems,
            m_in_elems,
            h_mlp_elems,
            router_logits_elems,
            topk_indices_elems,
            topk_weights_elems,
            expert_scratch_elems,
            logits_elems,
        ];

        let mut offsets = [0usize; 11];
        let mut curr_offset = 0;
        for (offset_slot, &sz) in offsets.iter_mut().zip(&region_sizes) {
            *offset_slot = curr_offset;
            let next_raw = curr_offset + sz;
            curr_offset = align_up(next_raw, ARENA_BUFFER_ALIGNMENT);
        }

        Self {
            offsets,
            sizes: region_sizes,
            num_elements: region_elems,
            total_bytes: curr_offset,
        }
    }

    /// Returns the push-constant byte offset for the specified arena region.
    #[must_use]
    pub fn offset(&self, region: ArenaRegion) -> usize {
        if let Some(off) = self.offsets.get(region.index()).copied() {
            off
        } else {
            tracing::error!("invalid arena region index in offset: {}", region.index());
            0
        }
    }

    /// Returns the byte size of the specified arena region.
    #[must_use]
    pub fn size_bytes(&self, region: ArenaRegion) -> usize {
        if let Some(size) = self.sizes.get(region.index()).copied() {
            size
        } else {
            tracing::error!(
                "invalid arena region index in size_bytes: {}",
                region.index()
            );
            0
        }
    }

    /// Returns the element count of the specified arena region.
    #[must_use]
    pub fn num_elements(&self, region: ArenaRegion) -> usize {
        if let Some(count) = self.num_elements.get(region.index()).copied() {
            count
        } else {
            tracing::error!(
                "invalid arena region index in num_elements: {}",
                region.index()
            );
            0
        }
    }

    /// Returns the byte range `[start..end)` for the specified arena region.
    #[must_use]
    pub fn slice_range(&self, region: ArenaRegion) -> Range<usize> {
        let start = self.offset(region);
        let end = start + self.size_bytes(region);
        start..end
    }

    /// Total bytes required to allocate the activation arena.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Checks whether the arena conforms to the < 1 MiB architectural invariant (`docs/design/numerics_and_quant.md` §6.7.2).
    #[must_use]
    pub const fn is_under_1_mib(&self) -> bool {
        self.total_bytes < MAX_ARENA_BYTES_BUDGET
    }

    /// Slices a [`BufferRef`] for the given arena sub-region from a parent device buffer.
    #[must_use]
    pub fn slice_ref<'a>(
        &self,
        parent: &'a dyn DeviceBuffer,
        region: ArenaRegion,
    ) -> BufferRef<'a> {
        let offset = match u64::try_from(self.offset(region)) {
            Ok(off) => off,
            Err(err) => {
                tracing::error!("arena offset conversion error: {err}");
                0
            }
        };
        let len = match u64::try_from(self.size_bytes(region)) {
            Ok(size) => size,
            Err(err) => {
                tracing::error!("arena size conversion error: {err}");
                0
            }
        };
        BufferRef::slice(parent, offset, len)
    }

    /// Validates that all sub-regions are non-overlapping and properly aligned.
    ///
    /// # Errors
    /// Returns an error description if alignment or bounds are violated.
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.is_under_1_mib() {
            return Err(ERR_ARENA_TOO_LARGE);
        }

        for (i, (&offset, &size)) in self.offsets.iter().zip(self.sizes.iter()).enumerate() {
            // Verify 256-byte alignment
            if !offset.is_multiple_of(ARENA_BUFFER_ALIGNMENT) {
                return Err(ERR_OUT_OF_BOUNDS);
            }

            // Verify bounds against total_bytes
            if offset + size > self.total_bytes {
                return Err(ERR_OUT_OF_BOUNDS);
            }

            // Verify non-overlap with subsequent regions
            if self
                .offsets
                .get(i + 1)
                .is_some_and(|&next_offset| offset + size > next_offset)
            {
                return Err(ERR_OUT_OF_BOUNDS);
            }
        }
        Ok(())
    }
}

/// Host CPU backing buffer for the activation arena, used in tests and verification.
#[derive(Debug, Clone)]
pub struct ActivationArenaCpu {
    layout: ActivationArenaLayout,
    data: Vec<u8>,
}

impl ActivationArenaCpu {
    /// Creates a zeroed host CPU activation arena matching the layout.
    #[must_use]
    pub fn new(layout: ActivationArenaLayout) -> Self {
        let total_bytes = layout.total_bytes();
        Self {
            layout,
            data: vec![0u8; total_bytes],
        }
    }

    /// Layout metadata for this arena.
    #[must_use]
    pub const fn layout(&self) -> &ActivationArenaLayout {
        &self.layout
    }

    /// Raw byte slice for a specific arena region.
    #[must_use]
    pub fn region_bytes(&self, region: ArenaRegion) -> &[u8] {
        let range = self.layout.slice_range(region);
        self.data.get(range).unwrap_or(&[])
    }

    /// Mutable raw byte slice for a specific arena region.
    pub fn region_bytes_mut(&mut self, region: ArenaRegion) -> &mut [u8] {
        let range = self.layout.slice_range(region);
        self.data.get_mut(range).unwrap_or(&mut [])
    }

    /// Typed `f32` view of an arena region.
    #[must_use]
    pub fn region_f32(&self, region: ArenaRegion) -> &[f32] {
        let bytes = self.region_bytes(region);
        bytemuck::cast_slice(bytes)
    }

    /// Mutable typed `f32` view of an arena region.
    pub fn region_f32_mut(&mut self, region: ArenaRegion) -> &mut [f32] {
        let bytes = self.region_bytes_mut(region);
        bytemuck::cast_slice_mut(bytes)
    }

    /// Typed `u32` view of an arena region (e.g. `TopKIndices`).
    #[must_use]
    pub fn region_u32(&self, region: ArenaRegion) -> &[u32] {
        let bytes = self.region_bytes(region);
        bytemuck::cast_slice(bytes)
    }

    /// Mutable typed `u32` view of an arena region.
    pub fn region_u32_mut(&mut self, region: ArenaRegion) -> &mut [u32] {
        let bytes = self.region_bytes_mut(region);
        bytemuck::cast_slice_mut(bytes)
    }
}

/// GPU-resident activation arena allocated once on device memory (`docs/design/numerics_and_quant.md` §6.7.2).
#[derive(Debug)]
pub struct ActivationArenaGpu {
    layout: ActivationArenaLayout,
    buffer: gpu_compute::TypedBuffer<u8>,
}

impl ActivationArenaGpu {
    /// Allocates a persistent GPU activation arena from a compute device.
    ///
    /// # Errors
    /// Returns [`gpu_compute::DeviceError`] if device buffer allocation fails.
    pub fn allocate(
        context: &dyn gpu_compute::ComputeDevice,
        layout: ActivationArenaLayout,
    ) -> Result<Self, gpu_compute::DeviceError> {
        let buffer = gpu_compute::TypedBuffer::<u8>::storage(context, layout.total_bytes())?;
        Ok(Self { layout, buffer })
    }

    /// Returns the pre-calculated layout metadata.
    #[must_use]
    pub const fn layout(&self) -> &ActivationArenaLayout {
        &self.layout
    }

    /// Returns the underlying device storage buffer.
    #[must_use]
    pub const fn buffer(&self) -> &gpu_compute::TypedBuffer<u8> {
        &self.buffer
    }

    /// Returns a [`BufferRef`] sub-region slice for the specified arena region.
    #[must_use]
    pub fn slice(&self, region: ArenaRegion) -> BufferRef<'_> {
        self.layout
            .slice_ref(self.buffer.device_buffer().as_ref(), region)
    }
}

/// Closed activation memory policy selected at graph construction (`docs/design/training_and_quant.md` §4.4, §5.4, `L74.G.1`).
///
/// - [`Self::DecodeAliased`] enforces [`MAX_ARENA_BYTES_BUDGET`] (`1 MiB`) via [`ERR_ARENA_TOO_LARGE`],
///   double-buffers the residual stream (`h_a` / `h_b`), and deliberately aliases intra-layer scratch regions.
/// - [`Self::TrainingRetained`] allocates non-aliased per-layer `SavedTensors` boundary activations plus
///   `forward_hidden_states` and recompute buffers sized from [`flm_common::ResourcePlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaPolicy {
    /// Single-token decode arena strictly bounded by [`MAX_ARENA_BYTES_BUDGET`] (`1 MiB`).
    DecodeAliased,
    /// Non-aliased training forward activation plan sized from [`flm_common::ResourcePlan`].
    TrainingRetained {
        /// Number of transformer layers ($L$) whose boundary activations are retained.
        num_layers: usize,
        /// Sequence length ($S$) per micro-batch example.
        seq_len: usize,
        /// Micro-batch size ($B$).
        micro_batch_size: usize,
        /// Model hidden dimension ($D$).
        hidden_size: usize,
        /// Admitted activation working-set byte ceiling from [`flm_common::ResourcePlan`].
        retained_bytes_cap: u64,
    },
}

impl ArenaPolicy {
    /// Construct a [`Self::TrainingRetained`] policy directly from a pre-flight [`flm_common::ResourcePlan`].
    #[must_use]
    pub const fn from_resource_plan(
        plan: &flm_common::ResourcePlan,
        num_layers: usize,
        seq_len: usize,
        micro_batch_size: usize,
        hidden_size: usize,
    ) -> Self {
        Self::TrainingRetained {
            num_layers,
            seq_len,
            micro_batch_size,
            hidden_size,
            retained_bytes_cap: plan.breakdown.activation_working_set_bytes,
        }
    }

    /// Returns `true` if this policy is [`Self::DecodeAliased`].
    #[must_use]
    pub const fn is_decode_aliased(&self) -> bool {
        matches!(self, Self::DecodeAliased)
    }

    /// Returns `true` if this policy is [`Self::TrainingRetained`].
    #[must_use]
    pub const fn is_training_retained(&self) -> bool {
        matches!(self, Self::TrainingRetained { .. })
    }

    /// Closed-form total activation bytes required under this policy (`docs/design/training_and_quant.md` §2.3, §5.4).
    ///
    /// For [`Self::TrainingRetained`], equals `(num_layers + 2) * (seq_len * micro_batch_size) * hidden_size * 4`,
    /// matching [`flm_common::PlanBreakdown::activation_working_set_bytes`].
    #[must_use]
    pub const fn required_bytes(&self, decode_layout: Option<&ActivationArenaLayout>) -> u64 {
        match *self {
            Self::DecodeAliased => match decode_layout {
                Some(layout) => layout.total_bytes() as u64,
                None => 0,
            },
            Self::TrainingRetained {
                num_layers,
                seq_len,
                micro_batch_size,
                hidden_size,
                ..
            } => {
                let batch = if micro_batch_size == 0 {
                    1
                } else {
                    micro_batch_size
                };
                let total_tokens = (seq_len as u64).saturating_mul(batch as u64);
                let boundary_saved_bytes = (num_layers as u64)
                    .saturating_mul(total_tokens)
                    .saturating_mul(hidden_size as u64)
                    .saturating_mul(flm_common::F32_ELEM_BYTES);
                let recompute_scratch_bytes = 2u64
                    .saturating_mul(total_tokens)
                    .saturating_mul(hidden_size as u64)
                    .saturating_mul(flm_common::F32_ELEM_BYTES);
                boundary_saved_bytes.saturating_add(recompute_scratch_bytes)
            }
        }
    }

    /// Validates the arena policy against its architectural invariants.
    ///
    /// - [`Self::DecodeAliased`] enforces [`MAX_ARENA_BYTES_BUDGET`] (`1 MiB`) via [`ERR_ARENA_TOO_LARGE`].
    /// - [`Self::TrainingRetained`] enforces `required_bytes <= retained_bytes_cap` via [`ERR_TRAINING_ARENA_CAP_EXCEEDED`].
    ///
    /// # Errors
    /// Returns a static error message if the policy invariants or budget bounds are violated.
    pub fn validate(
        &self,
        decode_layout: Option<&ActivationArenaLayout>,
    ) -> Result<(), &'static str> {
        match *self {
            Self::DecodeAliased => {
                if MAX_ARENA_BYTES_BUDGET != 1024 * 1024 {
                    return Err(ERR_ARENA_TOO_LARGE);
                }
                let Some(layout) = decode_layout else {
                    return Err(ERR_OUT_OF_BOUNDS);
                };
                layout.validate()
            }
            Self::TrainingRetained {
                num_layers,
                seq_len,
                micro_batch_size,
                hidden_size,
                retained_bytes_cap,
            } => {
                if num_layers == 0 || seq_len == 0 || micro_batch_size == 0 || hidden_size == 0 {
                    return Err(ERR_TRAINING_ARENA_ZERO_DIM);
                }
                let required = self.required_bytes(None);
                if required > retained_bytes_cap {
                    return Err(ERR_TRAINING_ARENA_CAP_EXCEEDED);
                }
                Ok(())
            }
        }
    }
}

/// Non-aliased host/CPU retained activation arena for [`ArenaPolicy::TrainingRetained`] (`L74.G.1`).
///
/// Allocates `num_layers` disjoint per-layer `SavedTensors` boundary buffers (`[total_tokens, hidden_size]`),
/// one `final_hidden_states` buffer (`[total_tokens, hidden_size]`) for `forward_hidden_states`,
/// and one intra-layer `recompute_scratch` buffer (`[total_tokens, hidden_size]`).
/// Unlike [`ActivationArenaCpu`], writing to layer `i` never aliases or overwrites layer `j != i`.
#[derive(Debug, Clone)]
pub struct TrainingRetainedArena {
    num_layers: usize,
    total_tokens: usize,
    hidden_size: usize,
    elems_per_slice: usize,
    total_bytes: u64,
    layer_saved_boundaries: Vec<Vec<f32>>,
    final_hidden_states: Vec<f32>,
    recompute_scratch: Vec<f32>,
}

impl TrainingRetainedArena {
    /// Allocate a non-aliased training activation arena from a validated [`ArenaPolicy::TrainingRetained`].
    ///
    /// # Errors
    /// Returns an error if `policy` is [`ArenaPolicy::DecodeAliased`], has zero dimensions, or exceeds `retained_bytes_cap`.
    pub fn allocate(policy: ArenaPolicy) -> Result<Self, &'static str> {
        policy.validate(None)?;
        let ArenaPolicy::TrainingRetained {
            num_layers,
            seq_len,
            micro_batch_size,
            hidden_size,
            ..
        } = policy
        else {
            return Err(ERR_ARENA_TOO_LARGE);
        };
        let total_tokens = seq_len.saturating_mul(micro_batch_size);
        let elems_per_slice = total_tokens.saturating_mul(hidden_size);
        let total_bytes = policy.required_bytes(None);

        let mut layer_saved_boundaries = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layer_saved_boundaries.push(vec![0.0_f32; elems_per_slice]);
        }

        Ok(Self {
            num_layers,
            total_tokens,
            hidden_size,
            elems_per_slice,
            total_bytes,
            layer_saved_boundaries,
            final_hidden_states: vec![0.0_f32; elems_per_slice],
            recompute_scratch: vec![0.0_f32; elems_per_slice],
        })
    }

    /// Total bytes allocated across all retained boundary buffers and recompute buffers.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Number of retained transformer layers.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Total tokens across the micro-batch (`seq_len * micro_batch_size`).
    #[must_use]
    pub const fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    /// Hidden dimension size ($D$).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Number of `f32` elements in each `[total_tokens, hidden_size]` buffer.
    #[must_use]
    pub const fn elems_per_slice(&self) -> usize {
        self.elems_per_slice
    }

    /// Immutable slice of the retained `SavedTensors` boundary hidden states for `layer_idx`.
    #[must_use]
    pub fn layer_saved_hidden(&self, layer_idx: usize) -> Option<&[f32]> {
        self.layer_saved_boundaries
            .get(layer_idx)
            .map(Vec::as_slice)
    }

    /// Mutable slice of the retained `SavedTensors` boundary hidden states for `layer_idx`.
    pub fn layer_saved_hidden_mut(&mut self, layer_idx: usize) -> Option<&mut [f32]> {
        self.layer_saved_boundaries
            .get_mut(layer_idx)
            .map(Vec::as_mut_slice)
    }

    /// Immutable slice of the per-position `forward_hidden_states` output (`[total_tokens, hidden_size]`).
    #[must_use]
    pub fn final_hidden_states(&self) -> &[f32] {
        &self.final_hidden_states
    }

    /// Mutable slice of the per-position `forward_hidden_states` output (`[total_tokens, hidden_size]`).
    pub fn final_hidden_states_mut(&mut self) -> &mut [f32] {
        &mut self.final_hidden_states
    }

    /// Immutable slice of the intra-layer recompute scratch buffer (`[total_tokens, hidden_size]`).
    #[must_use]
    pub fn recompute_scratch(&self) -> &[f32] {
        &self.recompute_scratch
    }

    /// Mutable slice of the intra-layer recompute scratch buffer (`[total_tokens, hidden_size]`).
    pub fn recompute_scratch_mut(&mut self) -> &mut [f32] {
        &mut self.recompute_scratch
    }
}
