//! Prerouter head evaluation at the token boundary (`L100.A.3`, `L100.B.1`).
//!
//! `SessionState::stage_prerouter` (token boundary) and `SessionState::submit_oracle_features`
//! (token start) in `prerouter_step.rs` both run every per-layer prerouter head over the same
//! `model_state.last_hidden`. A token boundary therefore evaluated the heads up to three times
//! (`stage_prerouter`, `submit_oracle_features`, and `submit_oracle_features` again in the next
//! token's `init`). [`PrerouterStagedStep`] records the decode step whose boundary already
//! evaluated the heads so the token-start submission is skipped for that step and the heads run
//! exactly once per boundary.
//!
//! [`DevicePrerouterStage`] moves that single evaluation into the token's own command stream:
//! feature assembly (`prerouter_features`), the batched head kernel (`prerouter`) and the grouped
//! sigmoid top-k (`moe_router`, one workgroup per head) are recorded back to back, leaving a dense
//! `[num_heads][top_k]` prediction block on the device that can be copied into the token's
//! readback slot without an extra submission or fence.
#![forbid(unsafe_code)]

mod chunk;

use std::{collections::HashMap, mem::size_of, sync::Arc};

pub(crate) use chunk::BoundaryLayerPrerouterInput;
pub use chunk::{
    ChunkLayerLookaheadInput, prefill_prerouter_head_evals_total,
    reset_prefill_prerouter_head_evals_total,
};
use flm_common::Error;
use flm_model::{
    model::Model,
    modules::prerouter::{BatchedPrerouter, PrerouterHead, QuantizedPrerouterHead},
};
use flm_ops::{
    KernelRegistry,
    kernels::{
        EXPERT_HISTORY_EMPTY, ExpertHistorySlot, PrerouterFeaturesBindings,
        PrerouterFeaturesGeometry, compile_prerouter_features_kernel,
        moe::{
            NUM_EXPERTS as ROUTER_KERNEL_NUM_EXPERTS, NUM_GROUPS as ROUTER_KERNEL_NUM_GROUPS,
            RouterParams, SoftmaxTopkParams, TOPK as ROUTER_KERNEL_TOP_K,
        },
        prerouter::{
            PrerouterF16Dispatch, compile_prerouter_f16_kernels, pack_prerouter_rows_f16x2,
            record_prerouter_f16_mlp,
        },
        record_prerouter_features,
    },
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, TypedBuffer, dispatch::Dispatch,
    recorder::Stage,
};

pub use crate::prerouter_cascade::DeviceResidualGateCascade;
use crate::{
    oracle::{PrerouterOracle, PrerouterRoutingConfig},
    state::SessionState,
};

/// Push constants for `residual_gate_lookahead.wgsl` (`L103.D.1`).
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CascadeLookaheadParams {
    /// Model hidden state dimension (`D`).
    pub hidden_dim: u32,
    /// Number of MoE experts (`E`).
    pub num_experts: u32,
    /// Number of cascade MoE layers evaluated in one dispatch.
    pub num_layers: u32,
    /// Early candidate top-M count per layer (`m_early`).
    pub m_early: u32,
    /// `RMSNorm` epsilon bit pattern (`rms_eps.to_bits()`).
    pub rms_eps_bits: u32,
}

/// Decode step for which the prerouter heads were last evaluated (`L100.A.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrerouterStagedStep {
    /// No token boundary of the current generation has evaluated the heads yet.
    #[default]
    Unstaged,
    /// The heads were evaluated at the boundary that advanced `SessionState::step` to this value.
    Staged(usize),
}

impl SessionState {
    /// Whether the prerouter heads were already evaluated for the current `step` (`L100.A.3`).
    #[must_use]
    pub fn prerouter_staged_for_current_step(&self) -> bool {
        self.prerouter_staged_step == PrerouterStagedStep::Staged(self.step)
    }

    /// Whether the device prerouter stage already staged next-token predictions during this
    /// token's per-layer routing readbacks (`L100.A.3`, `L164.D.4`).
    #[must_use]
    pub fn has_staged_next_predictions(&self) -> bool {
        !self
            .oracle
            .as_ref()
            .is_some_and(PrerouterOracle::requires_host_feature_submission)
            && self.next_predicted_experts.values().any(|v| !v.is_empty())
    }

    /// Whether all experts are statically resident, so no prerouter prediction is needed (`L164.D.4`).
    #[must_use]
    pub fn is_resident_mode_fully_resident(&self) -> bool {
        self.oracle.is_none()
            && ((self.is_fully_resident && !self.is_streaming_active())
                || self.coordinator.as_ref().is_some_and(|c| {
                    c.mode() == flm_stream::StreamMode::Resident
                        && c.residency().is_fully_resident()
                }))
    }

    /// Evaluate the prerouter heads once at the token boundary that produced `step` (`L100.A.3`).
    pub fn stage_prerouter_at_token_boundary(&mut self, model: &Model) {
        if self.has_staged_next_predictions() {
            self.predicted_experts.clear();
            for (&layer, next_vec) in &mut self.next_predicted_experts {
                if !next_vec.is_empty() {
                    self.predicted_experts
                        .entry(layer)
                        .or_default()
                        .extend_from_slice(next_vec);
                    next_vec.clear();
                }
            }
            self.predicted_logits.clear();
            if let Some(oracle) = &mut self.oracle {
                oracle.resume_for_decode();
                oracle.reset();
                for (&consumer, indices) in &self.predicted_experts {
                    if !indices.is_empty() {
                        oracle.submit_and_stage_prediction(
                            consumer,
                            &[],
                            Vec::new(),
                            indices.clone(),
                        );
                    }
                }
            }
            self.stage_headless_layer_predictions(model);
            self.prerouter_staged_step = PrerouterStagedStep::Staged(self.step);
            return;
        }
        for next_vec in self.next_predicted_experts.values_mut() {
            next_vec.clear();
        }
        self.stage_prerouter(model);
        self.prerouter_staged_step = PrerouterStagedStep::Staged(self.step);
    }

    /// Submit prerouter features at token start unless the boundary already staged them (`L100.A.3`).
    ///
    /// # Errors
    /// Propagates [`flm_common::Error`] from `submit_oracle_features`.
    pub fn submit_oracle_features_at_token_start(
        &mut self,
        model: &Model,
    ) -> flm_common::Result<()> {
        if self.prerouter_staged_for_current_step() {
            return Ok(());
        }
        self.submit_oracle_features(model)
    }
}

const ELEMENT_BYTES: usize = size_of::<u32>();
const ROUTER_ZERO_BIAS: f32 = 0.0;
const ROUTER_DENOM_EPS: f32 = flm_common::constants::ROUTER_DENOM_EPS;
/// A head predicts the routing of the layer after its owner.
pub(super) const CONSUMER_LAYER_OFFSET: usize = 1;
/// Number of workgroups one router dispatch covers (one head).
const ROUTER_WORKGROUPS_PER_HEAD: u32 = 1;
const SOFTMAX_ROUTER_MAX_EXPERTS: usize = 512;
const SOFTMAX_NORM_TOPK_ENABLED: u32 = 1;
pub(super) const ERR_HISTORY_ROLL_COPY: &str = "history roll copy";
pub(super) const ERR_HISTORY_ROLL_BARRIER: &str = "history roll barrier";
pub(super) const ERR_CHUNK_FINAL_COPY: &str = "chunk final prediction copy";
pub(super) const ERR_CHUNK_FINAL_BARRIER: &str = "chunk final prediction barrier";

/// Why a model's prerouter heads cannot be evaluated inside the token's command stream.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DevicePrerouterUnsupported {
    /// No layer owns a prerouter head.
    #[error("device prerouter: the model has no prerouter heads")]
    NoHeads,
    /// The registry's `moe_router` kernel is compiled for a different routing shape.
    #[error(
        "device prerouter: routing (experts {num_experts}, groups {n_group}, top_k {top_k}) does not \
         match the compiled router kernel (experts {kernel_num_experts}, groups {kernel_n_group}, \
         top_k {kernel_top_k})"
    )]
    RouterKernelMismatch {
        /// Model expert count.
        num_experts: usize,
        /// Model routing group count.
        n_group: usize,
        /// Model routed experts per token.
        top_k: usize,
        /// Expert count the router kernel was compiled for.
        kernel_num_experts: usize,
        /// Group count the router kernel was compiled for.
        kernel_n_group: usize,
        /// Top-k the router kernel was compiled for.
        kernel_top_k: usize,
    },
    /// Per-head logits rows cannot be bound at the device's storage offset alignment.
    #[error(
        "device prerouter: logits row of {row_bytes} B is not a multiple of the storage offset \
         alignment {alignment} B"
    )]
    LogitsRowMisaligned {
        /// Bytes of one head's logits row.
        row_bytes: u64,
        /// `DeviceCaps::min_storage_buffer_offset_alignment`.
        alignment: u64,
    },
    /// A buffer dimension overflows the device's index type.
    #[error("device prerouter: {what} overflows u32")]
    DimensionOverflow {
        /// Name of the overflowing dimension.
        what: &'static str,
    },
}

impl From<DevicePrerouterUnsupported> for Error {
    fn from(err: DevicePrerouterUnsupported) -> Self {
        Self::Compute(err.to_string())
    }
}

pub(crate) fn compute_err(what: &str, err: &dyn std::fmt::Display) -> Error {
    Error::Compute(format!("device prerouter {what}: {err}"))
}

struct SingleHeadMutableScratch {
    feats_buf: TypedBuffer<f32>,
    logits_buf: TypedBuffer<f32>,
    indices_scratch: TypedBuffer<u32>,
    weights_scratch: TypedBuffer<f32>,
}

fn allocate_single_owner_buffers(
    alloc: &dyn ComputeDevice,
    owner_layers: &[usize],
) -> flm_common::Result<Vec<TypedBuffer<u32>>> {
    let mut owner_bufs = Vec::with_capacity(owner_layers.len());
    for &layer in owner_layers {
        let l_u32 =
            u32::try_from(layer).map_err(|_err| DevicePrerouterUnsupported::DimensionOverflow {
                what: "owner layer",
            })?;
        owner_bufs.push(
            TypedBuffer::storage_from(alloc, &[l_u32])
                .map_err(|e| compute_err("single owner layer", &e))?,
        );
    }
    Ok(owner_bufs)
}

fn allocate_single_head_mutable_scratch(
    alloc: &dyn ComputeDevice,
    geometry: &PrerouterFeaturesGeometry,
) -> flm_common::Result<SingleHeadMutableScratch> {
    Ok(SingleHeadMutableScratch {
        feats_buf: TypedBuffer::storage(alloc, geometry.feat_dim())
            .map_err(|e| compute_err("single features", &e))?,
        logits_buf: TypedBuffer::storage(alloc, geometry.num_experts)
            .map_err(|e| compute_err("single logits", &e))?,
        indices_scratch: TypedBuffer::storage(alloc, geometry.top_k)
            .map_err(|e| compute_err("single indices scratch", &e))?,
        weights_scratch: TypedBuffer::storage(alloc, geometry.top_k)
            .map_err(|e| compute_err("single weights scratch", &e))?,
    })
}

const PREDICTION_EMPTY_INIT: u32 = 0;
const PREDICTION_WEIGHT_ZERO_INIT: f32 = 0.0;
const MIN_SCRATCH_ELEMS: usize = 1;
const ROUTER_PAD_ZERO: u32 = 0;
const HISTORY_SLOT_PAIR_COUNT: usize = 2;

/// Stacked device-resident IEEE-754 `f16` (`u32` pair) prerouter weight matrices (`L188.B`).
///
/// Stores a single packed `f16x2` buffer per projection decoded on the fly via WGSL
/// `unpack2x16float`, avoiding lossy Q4 quantization and eliminating dual `f32` shadow copies
/// (`~37.5 MiB` on `edge0-8b`, `132.0 MiB` on `edge0-35b`).
#[derive(Debug)]
pub struct PackedF16BatchedPrerouter {
    /// Owner layer indices sorted ascending (`owner` predicts `owner + 1`).
    pub owner_layers: Vec<usize>,
    /// Input feature dimension per head (`hidden_dim + 2 * num_experts`).
    pub feat_dim: usize,
    /// Intermediate GELU hidden dimension per head.
    pub hidden_dim: usize,
    /// Output expert logit dimension per head.
    pub num_experts: usize,
    /// Packed `f16x2` residual linear projection `[num_heads, num_experts, div_ceil(feat_dim, 2)]`.
    pub w_init_f16x2: TypedBuffer<u32>,
    /// Packed `f16x2` first MLP projection `[num_heads, hidden_dim, div_ceil(feat_dim, 2)]`.
    pub w_fc1_f16x2: TypedBuffer<u32>,
    /// Packed `f16x2` second MLP projection `[num_heads, num_experts, div_ceil(hidden_dim, 2)]`.
    pub w_fc2_f16x2: TypedBuffer<u32>,
}

impl PackedF16BatchedPrerouter {
    /// Pack and upload `batched` onto `alloc` as pure IEEE-754 `f16x2` (`u32` pair) storage buffers.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on shape mismatch or [`Error::Compute`] on allocation failure.
    pub fn upload(
        alloc: &dyn ComputeDevice,
        batched: &BatchedPrerouter,
    ) -> flm_common::Result<Self> {
        let num_heads = batched.owner_layers.len();
        let init_words = pack_prerouter_rows_f16x2(
            &batched.linear_init,
            num_heads.saturating_mul(batched.num_experts),
            batched.feat_dim,
        )?;
        let fc1_words = pack_prerouter_rows_f16x2(
            &batched.fc1,
            num_heads.saturating_mul(batched.hidden_dim),
            batched.feat_dim,
        )?;
        let fc2_words = pack_prerouter_rows_f16x2(
            &batched.fc2,
            num_heads.saturating_mul(batched.num_experts),
            batched.hidden_dim,
        )?;
        let alloc_or_sentinel = |words: &[u32],
                                 label: &'static str|
         -> flm_common::Result<TypedBuffer<u32>> {
            if words.is_empty() {
                TypedBuffer::storage(alloc, MIN_SCRATCH_ELEMS).map_err(|e| compute_err(label, &e))
            } else {
                TypedBuffer::storage_from(alloc, words).map_err(|e| compute_err(label, &e))
            }
        };
        Ok(Self {
            owner_layers: batched.owner_layers.clone(),
            feat_dim: batched.feat_dim,
            hidden_dim: batched.hidden_dim,
            num_experts: batched.num_experts,
            w_init_f16x2: alloc_or_sentinel(&init_words, "w_init f16x2 upload")?,
            w_fc1_f16x2: alloc_or_sentinel(&fc1_words, "w_fc1 f16x2 upload")?,
            w_fc2_f16x2: alloc_or_sentinel(&fc2_words, "w_fc2 f16x2 upload")?,
        })
    }

    /// Whether the stacked weights are stored in packed IEEE-754 `f16` format (`L188.B`).
    #[must_use]
    pub const fn is_f16(&self) -> bool {
        true
    }

    /// Whether the stacked weights use legacy 4-bit Q4 quantization (always `false` after `L188.B`).
    #[must_use]
    pub const fn is_q4(&self) -> bool {
        false
    }

    /// Total device buffer bytes across `w_init_f16x2`, `w_fc1_f16x2`, and `w_fc2_f16x2`.
    #[must_use]
    pub const fn total_weight_bytes(&self) -> u64 {
        self.w_init_f16x2
            .size_bytes()
            .saturating_add(self.w_fc1_f16x2.size_bytes())
            .saturating_add(self.w_fc2_f16x2.size_bytes())
    }
}

/// Immutable device-resident packed-`f16` prerouter weights and compiled kernels shared across
/// concurrent [`GpuDecodeState`](crate::gpu_decode_state::GpuDecodeState) slots (`L184.A`, `L188.B`).
#[derive(Debug)]
pub struct SharedPrerouterWeights {
    device: Arc<dyn ComputeDevice>,
    features_dtype: flm_common::DType,
    pub(super) heads: PackedF16BatchedPrerouter,
    quantized_heads: Vec<QuantizedPrerouterHead>,
    pub(super) geometry: PrerouterFeaturesGeometry,
    routing: PrerouterRoutingConfig,
    router_params: RouterParams,
    softmax_params: SoftmaxTopkParams,
    pub(super) features_kernel: Arc<dyn ComputeKernel>,
    pub(super) fc1_f16_kernel: Arc<dyn ComputeKernel>,
    pub(super) out_f16_kernel: Arc<dyn ComputeKernel>,
    owner_layers_buf: TypedBuffer<u32>,
    zero_bias_buf: TypedBuffer<f32>,
    pub(super) single_owner_bufs: Vec<TypedBuffer<u32>>,
}

impl SharedPrerouterWeights {
    fn from_heads(
        device: &Arc<dyn ComputeDevice>,
        model: &Model,
        kernels: &KernelRegistry,
        heads: PackedF16BatchedPrerouter,
        routing: PrerouterRoutingConfig,
    ) -> flm_common::Result<Self> {
        let geometry = PrerouterFeaturesGeometry {
            hidden_dim: model.config.hidden_size,
            num_experts: routing.num_experts,
            top_k: routing.selected_experts(),
            num_layers: model.layers.len(),
            num_heads: heads.owner_layers.len(),
        };
        let features_kernel = compile_prerouter_features_kernel(device.as_ref(), kernels.dtype)?;
        let (fc1_f16_kernel, out_f16_kernel) =
            compile_prerouter_f16_kernels(device.as_ref(), kernels.dtype)?;
        let alloc = device.as_ref();
        let owner_layers: Vec<u32> = heads
            .owner_layers
            .iter()
            .map(|&layer| {
                u32::try_from(layer).map_err(|_err| DevicePrerouterUnsupported::DimensionOverflow {
                    what: "owner layer",
                })
            })
            .collect::<Result<_, _>>()?;
        let topk_group = u32::try_from(routing.topk_group)
            .map_err(|_err| DevicePrerouterUnsupported::DimensionOverflow { what: "topk_group" })?;
        let num_experts_u32 = u32::try_from(geometry.num_experts).map_err(|_err| {
            DevicePrerouterUnsupported::DimensionOverflow {
                what: "num_experts",
            }
        })?;
        let top_k_u32 = u32::try_from(geometry.top_k)
            .map_err(|_err| DevicePrerouterUnsupported::DimensionOverflow { what: "top_k" })?;
        let single_owner_bufs = allocate_single_owner_buffers(alloc, &heads.owner_layers)?;

        Ok(Self {
            device: Arc::clone(device),
            features_dtype: kernels.dtype,
            owner_layers_buf: TypedBuffer::storage_from(alloc, &owner_layers)
                .map_err(|e| compute_err("owner layers", &e))?,
            zero_bias_buf: TypedBuffer::storage_from(
                alloc,
                &vec![ROUTER_ZERO_BIAS; geometry.num_experts],
            )
            .map_err(|e| compute_err("zero bias", &e))?,
            heads,
            quantized_heads: Vec::new(),
            geometry,
            router_params: RouterParams {
                routed_scaling: routing.routed_scaling,
                topk_group,
                router_denom_eps: ROUTER_DENOM_EPS,
                pad: ROUTER_PAD_ZERO,
            },
            softmax_params: SoftmaxTopkParams {
                num_experts: num_experts_u32,
                top_k: top_k_u32,
                norm_topk: SOFTMAX_NORM_TOPK_ENABLED,
                router_denom_eps: ROUTER_DENOM_EPS,
            },
            routing,
            features_kernel,
            fc1_f16_kernel,
            out_f16_kernel,
            single_owner_bufs,
        })
    }

    /// Pack and upload immutable `f16` prerouter weights and metadata buffers on `device` (`L184.A`, `L188.B`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] for a [`DevicePrerouterUnsupported`] model/device pair, a failed
    /// kernel compile, or a failed buffer allocation.
    pub fn new(
        device: &Arc<dyn ComputeDevice>,
        model: &Model,
        kernels: &KernelRegistry,
    ) -> flm_common::Result<Self> {
        let routing = DevicePrerouterStage::probe(model, device.as_ref())?;
        let owned;
        let batched = if let Some(existing) = &model.batched_prerouter {
            existing
        } else {
            let refs = model
                .layers
                .iter()
                .enumerate()
                .filter_map(|(i, l)| l.prerouter.as_ref().map(|h| (i, h)));
            owned = BatchedPrerouter::from_head_refs(refs);
            &owned
        };
        let heads = PackedF16BatchedPrerouter::upload(device.as_ref(), batched)?;
        Self::from_heads(device, model, kernels, heads, routing)
    }

    pub(crate) fn matches_device_and_dtype(
        &self,
        device: &Arc<dyn ComputeDevice>,
        dtype: flm_common::DType,
    ) -> bool {
        Arc::ptr_eq(&self.device, device) && self.features_dtype == dtype
    }

    /// Total device buffer bytes owned by this shared immutable prerouter bundle (`L184.A`, `L188.B`).
    #[must_use]
    pub fn immutable_buffer_bytes(&self) -> u64 {
        let single_owner_bytes: u64 = self
            .single_owner_bufs
            .iter()
            .map(TypedBuffer::size_bytes)
            .sum();
        self.heads
            .total_weight_bytes()
            .saturating_add(self.owner_layers_buf.size_bytes())
            .saturating_add(self.zero_bias_buf.size_bytes())
            .saturating_add(single_owner_bytes)
    }
}

/// Device-resident batched prerouter heads plus the scratch needed to evaluate them in-stream.
#[derive(Debug)]
pub struct DevicePrerouterStage {
    shared: Arc<SharedPrerouterWeights>,
    expert_history_buf: TypedBuffer<u32>,
    feats_buf: TypedBuffer<f32>,
    h1_buf: TypedBuffer<f32>,
    logits_buf: TypedBuffer<f32>,
    /// Elements between consecutive heads/layers in router & replace-prediction buffers (offset-aligned).
    pub(crate) router_scratch_stride: usize,
    indices_scratch: TypedBuffer<u32>,
    weights_scratch: TypedBuffer<f32>,
    predictions_buf: TypedBuffer<u32>,
    /// Next-token predicted `[num_layers, router_scratch_stride]` expert ids written on-GPU (`L188.C`).
    pub(crate) next_predicted_indices_buf: TypedBuffer<u32>,
    /// Next-token predicted `[num_layers, router_scratch_stride]` normalized weights written on-GPU (`L188.C`).
    pub(crate) next_predicted_weights_buf: TypedBuffer<f32>,
    /// Current-token active `[num_layers, router_scratch_stride]` predicted expert ids for `StreamMode::Replace` (`L188.C`).
    pub(crate) cur_predicted_indices_buf: TypedBuffer<u32>,
    /// Current-token active `[num_layers, router_scratch_stride]` predicted normalized weights for `StreamMode::Replace` (`L188.C`).
    pub(crate) cur_predicted_weights_buf: TypedBuffer<f32>,
    /// Teacher router `[num_layers, top_k]` expert ids recorded on `StreamMode::Replace` layers for
    /// exact set-overlap accuracy telemetry (`L188.B`, `L188.C`).
    pub(crate) teacher_topk_buf: TypedBuffer<u32>,
    /// Set once `next_predicted_{indices,weights}_buf` holds valid GPU-computed routing predictions.
    pub(crate) has_gpu_predicted_routing: std::sync::atomic::AtomicBool,
    pub(super) single_feats_buf: TypedBuffer<f32>,
    pub(super) single_h1_buf: TypedBuffer<f32>,
    pub(super) single_logits_buf: TypedBuffer<f32>,
    pub(super) single_indices_scratch: TypedBuffer<u32>,
    pub(super) single_weights_scratch: TypedBuffer<f32>,
}

impl std::ops::Deref for DevicePrerouterStage {
    type Target = SharedPrerouterWeights;

    fn deref(&self) -> &Self::Target {
        &self.shared
    }
}

impl DevicePrerouterStage {
    /// Checks whether `model` can run its prerouter heads on `device` through the registry's
    /// router kernel, without allocating anything.
    ///
    /// # Errors
    /// Returns the [`DevicePrerouterUnsupported`] reason.
    pub fn probe(
        model: &Model,
        device: &dyn ComputeDevice,
    ) -> Result<PrerouterRoutingConfig, DevicePrerouterUnsupported> {
        if !model.layers.iter().any(|layer| layer.prerouter.is_some()) {
            return Err(DevicePrerouterUnsupported::NoHeads);
        }
        let routing = PrerouterRoutingConfig::from_config(&model.config);
        let matches_grouped_sigmoid = !routing.is_softmax_routing
            && routing.num_experts == ROUTER_KERNEL_NUM_EXPERTS
            && routing.n_group == ROUTER_KERNEL_NUM_GROUPS
            && routing.top_k == ROUTER_KERNEL_TOP_K;
        let matches_topk = (routing.is_softmax_routing
            || routing.n_group <= 1
            || routing.topk_group >= routing.n_group)
            && routing.num_experts > 0
            && routing.num_experts <= SOFTMAX_ROUTER_MAX_EXPERTS
            && routing.top_k > 0
            && routing.top_k <= routing.num_experts;
        if !(matches_grouped_sigmoid || matches_topk) {
            return Err(DevicePrerouterUnsupported::RouterKernelMismatch {
                num_experts: routing.num_experts,
                n_group: routing.n_group,
                top_k: routing.top_k,
                kernel_num_experts: ROUTER_KERNEL_NUM_EXPERTS,
                kernel_n_group: ROUTER_KERNEL_NUM_GROUPS,
                kernel_top_k: ROUTER_KERNEL_TOP_K,
            });
        }
        let alignment = device.caps().min_storage_buffer_offset_alignment;
        let row_bytes = u64::try_from(routing.num_experts * ELEMENT_BYTES)
            .map_err(|_err| DevicePrerouterUnsupported::DimensionOverflow { what: "logits row" })?;
        tracing::trace!(
            row_bytes,
            alignment,
            "DevicePrerouterStage probe validated (unaligned rows stage via single_logits_buf)"
        );
        Ok(routing)
    }

    /// Allocate fresh per-session mutable prerouter scratch buffers backed by `shared` (`L184.A`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if `shared` belongs to a different [`ComputeDevice`] or if
    /// scratch buffer allocation fails.
    pub fn from_shared(
        device: &Arc<dyn ComputeDevice>,
        shared: Arc<SharedPrerouterWeights>,
    ) -> flm_common::Result<Self> {
        if !Arc::ptr_eq(&shared.device, device) {
            return Err(Error::Compute(
                "device prerouter shared weights belong to a different ComputeDevice".to_owned(),
            ));
        }
        let alloc = device.as_ref();
        let geometry = shared.geometry;
        let alignment = usize::try_from(device.caps().min_storage_buffer_offset_alignment)
            .map_err(|_err| DevicePrerouterUnsupported::DimensionOverflow {
                what: "offset alignment",
            })?;
        let router_scratch_stride = aligned_stride(geometry.top_k, alignment);
        let scratch_len = geometry.num_heads * router_scratch_stride;
        let single = allocate_single_head_mutable_scratch(alloc, &geometry)?;
        let predictions_len = geometry.num_heads * geometry.top_k;
        let hidden_dim = shared.heads.hidden_dim;
        let h1_len = geometry
            .num_heads
            .saturating_mul(hidden_dim)
            .max(MIN_SCRATCH_ELEMS);
        let single_h1_len = hidden_dim.max(MIN_SCRATCH_ELEMS);
        let layer_pred_len = geometry
            .num_layers
            .saturating_mul(router_scratch_stride)
            .max(MIN_SCRATCH_ELEMS);
        let init_pred_ids = vec![EXPERT_HISTORY_EMPTY; layer_pred_len];
        let init_pred_w = vec![PREDICTION_WEIGHT_ZERO_INIT; layer_pred_len];
        let predictions_buf = crate::gpu_decode_state::GpuDecodeState::allocate_readback_buffer::<
            u32,
        >(device, predictions_len.max(MIN_SCRATCH_ELEMS))?;
        if predictions_len > 0 {
            predictions_buf
                .write(&vec![PREDICTION_EMPTY_INIT; predictions_buf.len()])
                .map_err(|e| compute_err("predictions init", &e))?;
        }
        let teacher_len = geometry
            .num_layers
            .saturating_mul(geometry.top_k)
            .max(MIN_SCRATCH_ELEMS);
        let teacher_topk_buf = crate::gpu_decode_state::GpuDecodeState::allocate_readback_buffer::<
            u32,
        >(device, teacher_len)?;
        teacher_topk_buf
            .write(&vec![EXPERT_HISTORY_EMPTY; teacher_len])
            .map_err(|e| compute_err("teacher topk init", &e))?;

        Ok(Self {
            shared,
            expert_history_buf: TypedBuffer::storage_from(
                alloc,
                &vec![EXPERT_HISTORY_EMPTY; geometry.history_len()],
            )
            .map_err(|e| compute_err("expert history", &e))?,
            feats_buf: TypedBuffer::storage(alloc, geometry.feats_len())
                .map_err(|e| compute_err("features", &e))?,
            h1_buf: TypedBuffer::storage(alloc, h1_len)
                .map_err(|e| compute_err("h1 scratch", &e))?,
            logits_buf: TypedBuffer::storage(alloc, geometry.num_heads * geometry.num_experts)
                .map_err(|e| compute_err("logits", &e))?,
            router_scratch_stride,
            indices_scratch: TypedBuffer::storage(alloc, scratch_len)
                .map_err(|e| compute_err("router indices scratch", &e))?,
            weights_scratch: TypedBuffer::storage(alloc, scratch_len)
                .map_err(|e| compute_err("router weights scratch", &e))?,
            predictions_buf,
            next_predicted_indices_buf: TypedBuffer::storage_from(alloc, &init_pred_ids)
                .map_err(|e| compute_err("next predicted indices", &e))?,
            next_predicted_weights_buf: TypedBuffer::storage_from(alloc, &init_pred_w)
                .map_err(|e| compute_err("next predicted weights", &e))?,
            cur_predicted_indices_buf: TypedBuffer::storage_from(alloc, &init_pred_ids)
                .map_err(|e| compute_err("cur predicted indices", &e))?,
            cur_predicted_weights_buf: TypedBuffer::storage_from(alloc, &init_pred_w)
                .map_err(|e| compute_err("cur predicted weights", &e))?,
            teacher_topk_buf,
            has_gpu_predicted_routing: std::sync::atomic::AtomicBool::new(false),
            single_feats_buf: single.feats_buf,
            single_h1_buf: TypedBuffer::storage(alloc, single_h1_len)
                .map_err(|e| compute_err("single h1 scratch", &e))?,
            single_logits_buf: single.logits_buf,
            single_indices_scratch: single.indices_scratch,
            single_weights_scratch: single.weights_scratch,
        })
    }

    /// Uploads the model's heads and allocates the in-stream scratch on `device` (`L100.B.1`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] for a [`DevicePrerouterUnsupported`] model/device pair, a failed
    /// kernel compile or a failed allocation.
    pub fn new(
        device: &Arc<dyn ComputeDevice>,
        model: &Model,
        kernels: &KernelRegistry,
    ) -> flm_common::Result<Self> {
        let shared = Arc::new(SharedPrerouterWeights::new(device, model, kernels)?);
        Self::from_shared(device, shared)
    }

    /// Access the shared immutable prerouter weight bundle (`L184.A`).
    #[must_use]
    pub const fn shared_weights(&self) -> &Arc<SharedPrerouterWeights> {
        &self.shared
    }

    /// Access the per-session mutable expert routing history buffer (`L184.A`).
    #[must_use]
    pub const fn expert_history(&self) -> &TypedBuffer<u32> {
        &self.expert_history_buf
    }

    /// Access the 4-bit quantized prerouter heads (`L103.E.1`).
    #[must_use]
    pub fn quantized_heads(&self) -> &[QuantizedPrerouterHead] {
        &self.shared.quantized_heads
    }

    /// Reset `expert_history_buf` to `EXPERT_HISTORY_EMPTY` and clear `predictions_buf`
    /// when reusing this stage for a new session (`L184.A`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing the empty history sentinel fails.
    pub fn reset_history(&self) -> flm_common::Result<()> {
        let len = self.expert_history().len();
        if len > 0 {
            self.expert_history()
                .write(&vec![EXPERT_HISTORY_EMPTY; len])
                .map_err(|e| compute_err("reset expert history", &e))?;
        }
        let pred_len = self.predictions_buf.len();
        if pred_len > 0 {
            self.predictions_buf
                .write(&vec![PREDICTION_EMPTY_INIT; pred_len])
                .map_err(|e| compute_err("reset predictions", &e))?;
        }
        let layer_pred_len = self.next_predicted_indices_buf.len();
        if layer_pred_len > 0 {
            let empty_ids = vec![EXPERT_HISTORY_EMPTY; layer_pred_len];
            let zero_w = vec![PREDICTION_WEIGHT_ZERO_INIT; layer_pred_len];
            self.next_predicted_indices_buf
                .write(&empty_ids)
                .map_err(|e| compute_err("reset next predicted indices", &e))?;
            self.cur_predicted_indices_buf
                .write(&empty_ids)
                .map_err(|e| compute_err("reset cur predicted indices", &e))?;
            self.next_predicted_weights_buf
                .write(&zero_w)
                .map_err(|e| compute_err("reset next predicted weights", &e))?;
            self.cur_predicted_weights_buf
                .write(&zero_w)
                .map_err(|e| compute_err("reset cur predicted weights", &e))?;
        }
        self.has_gpu_predicted_routing
            .store(false, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Promote `next_predicted_{indices,weights}_buf` produced during token `t` into
    /// `cur_predicted_{indices,weights}_buf` for zero-host-sync `StreamMode::Replace` on token `t + 1` (`L188.C`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if recording the device buffer copies fails.
    pub fn record_promote_predicted_routing(
        &self,
        cmd: &mut CommandStream,
    ) -> flm_common::Result<()> {
        let len = self
            .next_predicted_indices_buf
            .len()
            .min(self.cur_predicted_indices_buf.len())
            .min(self.next_predicted_weights_buf.len())
            .min(self.cur_predicted_weights_buf.len());
        if len == 0 {
            return Ok(());
        }
        let bytes = byte_len(len)?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| compute_err("promote predicted routing pre-barrier", &e))?;
        cmd.copy_buffer(
            &self.next_predicted_indices_buf,
            &self.cur_predicted_indices_buf,
            bytes,
        )
        .map_err(|e| compute_err("promote predicted indices", &e))?;
        cmd.copy_buffer(
            &self.next_predicted_weights_buf,
            &self.cur_predicted_weights_buf,
            bytes,
        )
        .map_err(|e| compute_err("promote predicted weights", &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err("promote predicted routing post-barrier", &e))
    }

    /// Copy live GPU `moe_topk_idx` (`[num_layers, top_k]`, slot 0) and `prev_token_topk_idx`
    /// (`[num_layers, top_k]`, slot 1) into `expert_history_buf` before `record_prerouter_features` (`L103.E.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a device buffer copy or barrier fails.
    pub fn bind_live_topk_history(
        &self,
        cmd: &mut CommandStream,
        moe_topk_idx: &TypedBuffer<u32>,
        prev_token_topk_idx: &TypedBuffer<u32>,
    ) -> flm_common::Result<()> {
        let slot_words = self
            .geometry
            .num_layers
            .saturating_mul(self.geometry.top_k)
            .min(moe_topk_idx.len())
            .min(prev_token_topk_idx.len());
        let history_buf = self.expert_history();
        if slot_words == 0 || slot_words.saturating_mul(HISTORY_SLOT_PAIR_COUNT) > history_buf.len()
        {
            return Ok(());
        }
        let slot_bytes = byte_len(slot_words)?;
        let slot0_offset = byte_len(self.geometry.history_offset(ExpertHistorySlot::Current, 0))?;
        let slot1_offset = byte_len(self.geometry.history_offset(ExpertHistorySlot::Previous, 0))?;
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| compute_err("bind_live_topk_history pre-copy barrier", &e))?;
        cmd.copy_buffer_offsets(moe_topk_idx, 0, history_buf, slot0_offset, slot_bytes)
            .map_err(|e| compute_err("bind_live_topk_history cur copy", &e))?;
        cmd.copy_buffer_offsets(
            prev_token_topk_idx,
            0,
            history_buf,
            slot1_offset,
            slot_bytes,
        )
        .map_err(|e| compute_err("bind_live_topk_history prev copy", &e))?;
        cmd.barrier(Stage::Transfer, Stage::Compute)
            .map_err(|e| compute_err("bind_live_topk_history barrier", &e))
    }

    /// Uploads the model's heads in `f16` format, halving head memory footprint (`L100.B.4`).
    ///
    /// # Errors
    /// Returns [`Error::Compute`] for a [`DevicePrerouterUnsupported`] model/device pair, a failed
    /// kernel compile or a failed allocation.
    pub fn new_f16(
        device: &Arc<dyn ComputeDevice>,
        model: &Model,
        kernels: &KernelRegistry,
    ) -> flm_common::Result<Self> {
        let routing = Self::probe(model, device.as_ref())?;
        let heads_map: HashMap<usize, PrerouterHead> = model
            .layers
            .iter()
            .enumerate()
            .filter_map(|(layer, l)| l.prerouter.clone().map(|head| (layer, head)))
            .collect();
        let batched = BatchedPrerouter::from_heads_map(&heads_map);
        let heads = PackedF16BatchedPrerouter::upload(device.as_ref(), &batched)?;
        let shared = Arc::new(SharedPrerouterWeights::from_heads(
            device, model, kernels, heads, routing,
        )?);
        Self::from_shared(device, shared)
    }

    /// Read-only access to stacked packed-`f16` device heads (`L100.B.4`, `L188.B`).
    #[must_use]
    pub fn heads(&self) -> &PackedF16BatchedPrerouter {
        &self.shared.heads
    }

    /// Total weight memory in bytes occupied by the heads (`L100.B.4`).
    #[must_use]
    pub fn total_weight_bytes(&self) -> u64 {
        self.shared.heads.total_weight_bytes()
    }

    /// Owner layer of every head, ascending.
    #[must_use]
    pub fn owner_layers(&self) -> &[usize] {
        &self.shared.heads.owner_layers
    }

    /// Feature geometry the stage was built for.
    #[must_use]
    pub fn geometry(&self) -> &PrerouterFeaturesGeometry {
        &self.shared.geometry
    }

    /// Routing hyper-parameters the device selection mirrors.
    #[must_use]
    pub fn routing(&self) -> &PrerouterRoutingConfig {
        &self.shared.routing
    }

    /// Dense `[num_heads][top_k]` predicted expert ids of the last recorded evaluation.
    #[must_use]
    pub const fn predictions(&self) -> &TypedBuffer<u32> {
        &self.predictions_buf
    }

    /// Bytes of the prediction block (`num_heads × top_k × 4`).
    #[must_use]
    pub const fn prediction_bytes(&self) -> u64 {
        self.predictions_buf.size_bytes()
    }

    /// Returns `true` when both `predictions_buf` and `teacher_topk_buf` reside on persistently
    /// mapped host-visible `Readback` memory (`0` queue submissions on readback, `L195.B`).
    #[must_use]
    pub fn are_replace_outputs_host_mapped(&self) -> bool {
        self.predictions_buf.device_buffer().host_ptr(0).is_some()
            && self.teacher_topk_buf.device_buffer().host_ptr(0).is_some()
    }

    /// Writes one layer's routed expert ids into `slot` of the device history.
    ///
    /// `routed` must hold exactly `top_k` ids; pass [`EXPERT_HISTORY_EMPTY`] entries for a layer
    /// without a routed set.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] for a wrong length or layer and [`Error::Compute`] if the
    /// upload fails.
    pub fn write_expert_history(
        &self,
        slot: ExpertHistorySlot,
        layer: usize,
        routed: &[u32],
    ) -> flm_common::Result<()> {
        if routed.len() != self.geometry.top_k || layer >= self.geometry.num_layers {
            return Err(Error::InvalidShape(format!(
                "device prerouter history: layer {layer} with {} ids (expected layer < {}, {} ids)",
                routed.len(),
                self.geometry.num_layers,
                self.geometry.top_k
            )));
        }
        self.expert_history()
            .write_at(self.geometry.history_offset(slot, layer), routed)
            .map_err(|e| compute_err("history write", &e))
    }

    pub(super) fn dispatch_head_router(
        &self,
        cmd: &mut CommandStream,
        kernels: &KernelRegistry,
        logits: &dyn Binding,
        indices: &dyn Binding,
        weights: &dyn Binding,
    ) -> flm_common::Result<()> {
        let router_dispatch = Dispatch::new(
            ROUTER_WORKGROUPS_PER_HEAD,
            ROUTER_WORKGROUPS_PER_HEAD,
            ROUTER_WORKGROUPS_PER_HEAD,
        );
        let use_grouped_sigmoid = !self.routing.is_softmax_routing
            && self.routing.num_experts == ROUTER_KERNEL_NUM_EXPERTS
            && self.routing.n_group == ROUTER_KERNEL_NUM_GROUPS
            && self.routing.top_k == ROUTER_KERNEL_TOP_K;
        if use_grouped_sigmoid {
            cmd.dispatch_with(
                kernels.moe_router.as_ref(),
                router_dispatch,
                &[logits, &self.zero_bias_buf, indices, weights],
                bytemuck::bytes_of(&self.router_params),
            )
            .map_err(|e| compute_err("router dispatch", &e))
        } else {
            cmd.dispatch_with(
                kernels.softmax_topk.as_ref(),
                router_dispatch,
                &[logits, indices, weights],
                bytemuck::bytes_of(&self.softmax_params),
            )
            .map_err(|e| compute_err("softmax router dispatch", &e))
        }
    }

    /// Records feature assembly, the batched heads, the per-head grouped sigmoid top-k and the
    /// dense pack of the predictions into `cmd`.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] / [`Error::DeviceLost`] if any command cannot be recorded.
    pub fn record(
        &self,
        cmd: &mut CommandStream,
        kernels: &KernelRegistry,
        hidden: &dyn Binding,
    ) -> flm_common::Result<()> {
        record_prerouter_features(
            cmd,
            self.features_kernel.as_ref(),
            &PrerouterFeaturesBindings {
                hidden,
                expert_history: &self.expert_history_buf,
                owner_layers: &self.owner_layers_buf,
                out_feats: &self.feats_buf,
            },
            &self.geometry,
        )?;
        record_prerouter_f16_mlp(
            cmd,
            &PrerouterF16Dispatch {
                fc1_kernel: self.fc1_f16_kernel.as_ref(),
                out_kernel: self.out_f16_kernel.as_ref(),
                in_feats: &self.feats_buf,
                h1_scratch: &self.h1_buf,
                w_init_f16x2: &self.heads.w_init_f16x2,
                w_fc1_f16x2: &self.heads.w_fc1_f16x2,
                w_fc2_f16x2: &self.heads.w_fc2_f16x2,
                out_logits: &self.logits_buf,
                feat_dim: self.geometry.feat_dim(),
                hidden_dim: self.heads.hidden_dim,
                num_experts: self.geometry.num_experts,
                batch_heads: self.geometry.num_heads,
                head_offset: 0,
            },
        )?;
        let min_align = cmd
            .device()
            .caps()
            .min_storage_buffer_offset_alignment
            .max(16);
        let logits_row_bytes = byte_len(self.geometry.num_experts)?;
        let can_slice_logits = logits_row_bytes.is_multiple_of(min_align);
        for head in 0..self.geometry.num_heads {
            let (logits_start, scratch_start) = (
                head * self.geometry.num_experts,
                head * self.router_scratch_stride,
            );
            let indices = self
                .indices_scratch
                .try_slice(scratch_start..scratch_start + self.geometry.top_k)
                .map_err(|e| compute_err("indices slice", &e))?;
            let weights = self
                .weights_scratch
                .try_slice(scratch_start..scratch_start + self.geometry.top_k)
                .map_err(|e| compute_err("weights slice", &e))?;
            if can_slice_logits {
                let logits = self
                    .logits_buf
                    .try_slice(logits_start..logits_start + self.geometry.num_experts)
                    .map_err(|e| compute_err("logits slice", &e))?;
                self.dispatch_head_router(cmd, kernels, &logits, &indices, &weights)?;
            } else {
                cmd.barrier(Stage::Compute, Stage::Transfer)
                    .map_err(|e| compute_err("logits pre-copy barrier", &e))?;
                cmd.copy_buffer_offsets(
                    &self.logits_buf,
                    byte_len(logits_start)?,
                    &self.single_logits_buf,
                    0,
                    logits_row_bytes,
                )
                .map_err(|e| compute_err("logits aligned copy", &e))?;
                cmd.barrier(Stage::Transfer, Stage::Compute)
                    .map_err(|e| compute_err("logits post-copy barrier", &e))?;
                self.dispatch_head_router(
                    cmd,
                    kernels,
                    &self.single_logits_buf,
                    &indices,
                    &weights,
                )?;
            }
        }
        cmd.barrier(Stage::Compute, Stage::Transfer)
            .map_err(|e| compute_err("router barrier", &e))?;
        let row_bytes = byte_len(self.geometry.top_k)?;
        for head in 0..self.geometry.num_heads {
            let src_off = byte_len(head * self.router_scratch_stride)?;
            cmd.copy_buffer_offsets(
                &self.indices_scratch,
                src_off,
                &self.predictions_buf,
                byte_len(head * self.geometry.top_k)?,
                row_bytes,
            )
            .map_err(|e| compute_err("prediction pack", &e))?;
            if let Some(&owner) = self.heads.owner_layers.get(head) {
                let consumer = owner.saturating_add(CONSUMER_LAYER_OFFSET);
                if consumer < self.geometry.num_layers {
                    let dst_off = byte_len(consumer * self.router_scratch_stride)?;
                    cmd.copy_buffer_offsets(
                        &self.indices_scratch,
                        src_off,
                        &self.next_predicted_indices_buf,
                        dst_off,
                        row_bytes,
                    )
                    .map_err(|e| compute_err("batched next predicted indices copy", &e))?;
                    cmd.copy_buffer_offsets(
                        &self.weights_scratch,
                        src_off,
                        &self.next_predicted_weights_buf,
                        dst_off,
                        row_bytes,
                    )
                    .map_err(|e| compute_err("batched next predicted weights copy", &e))?;
                }
            }
        }
        cmd.barrier(Stage::Transfer, Stage::Transfer)
            .map_err(|e| compute_err("pack barrier", &e))?;
        self.has_gpu_predicted_routing
            .store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Reads the dense prediction block back on its own (tests and the CPU-fallback path); the
    /// streaming decode reads it through the token's readback slot instead.
    ///
    /// # Errors
    /// Returns [`Error::Compute`] if the readback fails.
    pub fn read_predictions(&self) -> flm_common::Result<Vec<u32>> {
        self.predictions_buf
            .read()
            .map_err(|e| compute_err("prediction readback", &e))
    }

    /// Stages a read-back prediction block into `oracle` for every head's consumer layer.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `predictions` is not `[num_heads][top_k]`.
    pub fn stage_predictions(
        &self,
        oracle: &mut PrerouterOracle,
        predictions: &[u32],
    ) -> flm_common::Result<()> {
        let expected = self.geometry.num_heads * self.geometry.top_k;
        if predictions.len() != expected {
            return Err(Error::InvalidShape(format!(
                "device prerouter predictions: got {} ids, expected {expected}",
                predictions.len()
            )));
        }
        for (&owner, row) in self
            .heads
            .owner_layers
            .iter()
            .zip(predictions.chunks_exact(self.geometry.top_k))
        {
            let indices = row
                .iter()
                .map(|&e| {
                    usize::try_from(e)
                        .map_err(|err| Error::InvalidShape(format!("expert id {e}: {err}")))
                })
                .collect::<flm_common::Result<Vec<usize>>>()?;
            oracle.stage_prediction(owner + CONSUMER_LAYER_OFFSET, Vec::new(), indices);
        }
        Ok(())
    }
}

fn aligned_stride(top_k: usize, alignment_bytes: usize) -> usize {
    let alignment_elems = alignment_bytes.div_ceil(ELEMENT_BYTES).max(1);
    top_k.div_ceil(alignment_elems) * alignment_elems
}

pub(super) fn byte_len(elements: usize) -> flm_common::Result<u64> {
    u64::try_from(elements * ELEMENT_BYTES).map_err(|e| compute_err("byte length", &e))
}
