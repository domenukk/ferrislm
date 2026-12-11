//! MLP and Mixture of Experts weights on device.

use flm_common::LayerIdx;
use gpu_compute::{ComputeDevice, TypedBuffer};

pub use super::quant::{ExpertBankView as MoeExpertBankView, StackedExpertBank as MoeExpertBank};
use super::{
    quant::{DeviceLoraWeights, DeviceQuantWeights, upload_f32},
    types::{QuantExtent, QuantSchemeTag, TensorRole, WeightRef, length_mismatch},
};
use crate::modules::{dense_mlp::DenseMlp, linear::QuantLinear, moe::MoeBlock};

/// Device-resident weights of the layer-0 dense `SwiGLU` MLP.
#[derive(Debug)]
pub struct DenseWeights {
    /// Gate projection.
    pub gate: DeviceQuantWeights,
    /// Up projection.
    pub up: DeviceQuantWeights,
    /// Concatenated `[gate; up]` view sharing the underlying storage with `gate` and `up` when aligned.
    pub gate_up: Option<DeviceQuantWeights>,
    /// Down projection.
    pub down: DeviceQuantWeights,
    /// Optional `LoRA` adapter for gate projection.
    pub gate_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter for up projection.
    pub up_lora: Option<DeviceLoraWeights>,
    /// Optional `LoRA` adapter for down projection.
    pub down_lora: Option<DeviceLoraWeights>,
}

impl DenseWeights {
    /// Total device memory held by these weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let mut total = self
            .gate
            .device_bytes()
            .saturating_add(self.up.device_bytes())
            .saturating_add(self.down.device_bytes());
        if let Some(ref lora) = self.gate_lora {
            total = total.saturating_add(lora.device_bytes());
        }
        if let Some(ref lora) = self.up_lora {
            total = total.saturating_add(lora.device_bytes());
        }
        if let Some(ref lora) = self.down_lora {
            total = total.saturating_add(lora.device_bytes());
        }
        total
    }
}

/// Device-resident weights of one `MoE` block, routed experts included.
///
/// The routed experts are stacked in expert order into three buffers, which is the layout
/// `gather_qmv.wgsl` indexes. Holding all of them resident is only viable while the whole expert
/// set fits in device memory; the streaming residency path (DESIGN §7) replaces this with a slot
/// pool and uses minimal dummy buffers.
#[derive(Debug, Clone)]
pub struct MoeWeights {
    /// Router gate matrix, `[num_experts, hidden_size]`.
    pub router_gate: TypedBuffer<f32>,
    /// Optional additive linear router bias (`gpt-oss` `ffn_gate_inp.bias`), `[num_experts]`.
    pub router_bias: Option<TypedBuffer<f32>>,
    /// Router per-expert selection bias (`DeepSeek` `exp_probs_b.bias`), `[num_experts]`.
    pub expert_bias: TypedBuffer<f32>,
    /// Optional shared-expert sigmoid gate vector, `[hidden_size]`.
    pub shared_expert_gate: Option<TypedBuffer<f32>>,
    /// Shared-expert gate projection.
    pub shared_gate: DeviceQuantWeights,
    /// Shared-expert up projection.
    pub shared_up: DeviceQuantWeights,
    /// Concatenated `[shared_gate; shared_up]` view sharing storage with `shared_gate` and `shared_up` when aligned.
    pub shared_gate_up: Option<DeviceQuantWeights>,
    /// Shared-expert down projection.
    pub shared_down: DeviceQuantWeights,
    /// Routed-expert gate projections, stacked in expert order (or dummy in streaming mode).
    pub experts_gate: DeviceQuantWeights,
    /// Routed-expert up projections, stacked in expert order (or dummy in streaming mode).
    pub experts_up: DeviceQuantWeights,
    /// Routed-expert down projections, stacked in expert order (or dummy in streaming mode).
    pub experts_down: DeviceQuantWeights,
    /// Optional stacked per-expert gate biases, `[num_experts * moe_intermediate_size]`.
    pub experts_gate_bias: Option<TypedBuffer<f32>>,
    /// Optional stacked per-expert up biases, `[num_experts * moe_intermediate_size]`.
    pub experts_up_bias: Option<TypedBuffer<f32>>,
    /// Optional stacked per-expert down biases, `[num_experts * hidden_size]`.
    pub experts_down_bias: Option<TypedBuffer<f32>>,
    /// Authoritative quantization scheme of routed experts (retained even in `Streaming` mode).
    pub expert_quant_scheme: QuantSchemeTag,
    /// Whether routed experts are streamed dynamically via `SlotPool` arena.
    pub is_streaming: bool,
    /// Base slot offset in `SlotPool` when all experts are resident.
    pub slot_base: u32,
}

impl MoeWeights {
    /// Returns `true` when any per-expert additive projection bias buffer is uploaded.
    #[must_use]
    pub const fn has_expert_biases(&self) -> bool {
        self.experts_gate_bias.is_some()
            || self.experts_up_bias.is_some()
            || self.experts_down_bias.is_some()
    }

    /// Total device memory held by these weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let opt_bytes = |b: Option<&TypedBuffer<f32>>| b.map_or(0, TypedBuffer::size_bytes);
        [
            self.router_gate.size_bytes(),
            opt_bytes(self.router_bias.as_ref()),
            self.expert_bias.size_bytes(),
            opt_bytes(self.shared_expert_gate.as_ref()),
            self.shared_gate.device_bytes(),
            self.shared_up.device_bytes(),
            self.shared_down.device_bytes(),
            self.experts_gate.device_bytes(),
            self.experts_up.device_bytes(),
            self.experts_down.device_bytes(),
            opt_bytes(self.experts_gate_bias.as_ref()),
            opt_bytes(self.experts_up_bias.as_ref()),
            opt_bytes(self.experts_down_bias.as_ref()),
        ]
        .into_iter()
        .fold(0, u64::saturating_add)
    }

    /// Returns `true` when any routed-expert projection (`gate`, `up`, `down`) is partitioned across
    /// multiple SSBO-safe expert banks (`caps.max_storage_buffer_range.min(caps.max_buffer_size)`).
    #[must_use]
    pub const fn is_expert_banked(&self) -> bool {
        self.experts_gate.is_expert_banked()
            || self.experts_up.is_expert_banked()
            || self.experts_down.is_expert_banked()
    }

    /// Maximum expert bank count across routed `gate`, `up`, and `down` projections (`1` when unbanked).
    #[must_use]
    pub fn max_expert_bank_count(&self) -> usize {
        self.experts_gate
            .expert_bank_count()
            .max(self.experts_up.expert_bank_count())
            .max(self.experts_down.expert_bank_count())
    }

    /// Largest single storage-buffer binding byte range across routed `gate`, `up`, and `down` banks.
    #[must_use]
    pub fn max_routed_binding_bytes(&self) -> u64 {
        self.experts_gate
            .max_binding_bytes()
            .max(self.experts_up.max_binding_bytes())
            .max(self.experts_down.max_binding_bytes())
    }
}

/// Strategy for routed expert weights residency on the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertResidency {
    /// Stream routed experts dynamically into a bounded `SlotPool` arena.
    /// Does not allocate the static stacked expert buffers.
    #[default]
    Streaming,
    /// Stack and upload all routed experts statically onto the device.
    /// Used for GPU-rich environments and test fixtures.
    Static,
}

/// Device-resident MLP weights, matching the layer's [`crate::model::MlpModule`].
#[derive(Debug)]
pub enum MlpWeights {
    /// Dense `SwiGLU` MLP.
    Dense(Box<DenseWeights>),
    /// Mixture of experts.
    Moe(Box<MoeWeights>),
}

impl MlpWeights {
    /// Total device memory held by MLP weights.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        match self {
            Self::Dense(dense) => dense.device_bytes(),
            Self::Moe(moe) => moe.device_bytes(),
        }
    }
}

/// Upload dense MLP weights for one layer.
pub(super) fn upload_dense(
    ctx: &dyn ComputeDevice,
    dense: &DenseMlp,
    idx: LayerIdx,
) -> flm_common::Result<DenseWeights> {
    let gate_ref = WeightRef::layer(idx, TensorRole::DenseGateProj);
    let up_ref = WeightRef::layer(idx, TensorRole::DenseUpProj);
    let down_ref = WeightRef::layer(idx, TensorRole::DenseDownProj);

    let gate_lora = match dense.gate_lora.as_ref() {
        Some(l) => Some(DeviceLoraWeights::upload(ctx, l, gate_ref)?),
        None => None,
    };
    let up_lora = match dense.up_lora.as_ref() {
        Some(l) => Some(DeviceLoraWeights::upload(ctx, l, up_ref)?),
        None => None,
    };
    let down_lora = match dense.down_lora.as_ref() {
        Some(l) => Some(DeviceLoraWeights::upload(ctx, l, down_ref)?),
        None => None,
    };

    let (gate_up, views) = DeviceQuantWeights::upload_concat_with_views(
        ctx,
        &[(&dense.gate_proj, gate_ref), (&dense.up_proj, up_ref)],
    )?;
    let [gate, up]: [DeviceQuantWeights; 2] =
        views
            .try_into()
            .map_err(|unfit_views: Vec<DeviceQuantWeights>| {
                flm_common::Error::Compute(format!(
                    "upload_concat_with_views returned {} views, expected 2",
                    unfit_views.len()
                ))
            })?;

    Ok(DenseWeights {
        gate,
        up,
        gate_up,
        down: DeviceQuantWeights::upload(ctx, &dense.down_proj, down_ref)?,
        gate_lora,
        up_lora,
        down_lora,
    })
}

/// Upload stacked routed-expert projections (`gate`, `up`, `down`) for one `MoE` layer.
pub(super) fn upload_moe_routed_experts(
    ctx: &dyn ComputeDevice,
    moe: &MoeBlock,
    idx: LayerIdx,
) -> flm_common::Result<(DeviceQuantWeights, DeviceQuantWeights, DeviceQuantWeights)> {
    let gates: Vec<&QuantLinear> = moe.experts.iter().map(|e| &e.gate_proj).collect();
    let ups: Vec<&QuantLinear> = moe.experts.iter().map(|e| &e.up_proj).collect();
    let downs: Vec<&QuantLinear> = moe.experts.iter().map(|e| &e.down_proj).collect();
    Ok((
        DeviceQuantWeights::upload_stacked(
            ctx,
            &gates,
            WeightRef::layer(idx, TensorRole::MoeExpertsGateProj),
        )?,
        DeviceQuantWeights::upload_stacked(
            ctx,
            &ups,
            WeightRef::layer(idx, TensorRole::MoeExpertsUpProj),
        )?,
        DeviceQuantWeights::upload_stacked(
            ctx,
            &downs,
            WeightRef::layer(idx, TensorRole::MoeExpertsDownProj),
        )?,
    ))
}

/// Upload `MoE` block weights for one layer.
pub(super) fn upload_moe(
    ctx: &dyn ComputeDevice,
    moe: &MoeBlock,
    idx: LayerIdx,
    residency: ExpertResidency,
    slot_base: u32,
) -> flm_common::Result<MoeWeights> {
    let gate_ref = WeightRef::layer(idx, TensorRole::MoeRouterGate);
    let expected_gate = moe.num_experts.saturating_mul(moe.hidden_size);
    if moe.gate_weight.len() != expected_gate {
        return Err(length_mismatch(
            gate_ref,
            expected_gate,
            moe.gate_weight.len(),
        ));
    }

    let bias_ref = WeightRef::layer(idx, TensorRole::MoeExpertBias);
    let expert_bias = if moe.expert_bias.is_empty() {
        let zeros = vec![0.0f32; moe.num_experts];
        upload_f32(ctx, &zeros, bias_ref)?
    } else {
        if moe.expert_bias.len() != moe.num_experts {
            return Err(length_mismatch(
                bias_ref,
                moe.num_experts,
                moe.expert_bias.len(),
            ));
        }
        upload_f32(ctx, &moe.expert_bias, bias_ref)?
    };

    let is_streaming = matches!(residency, ExpertResidency::Streaming);
    let (experts_gate, experts_up, experts_down) = match residency {
        ExpertResidency::Streaming => (
            DeviceQuantWeights::dummy(ctx)?,
            DeviceQuantWeights::dummy(ctx)?,
            DeviceQuantWeights::dummy(ctx)?,
        ),
        ExpertResidency::Static => {
            let gates: Vec<&QuantLinear> = moe.experts.iter().map(|e| &e.gate_proj).collect();
            let ups: Vec<&QuantLinear> = moe.experts.iter().map(|e| &e.up_proj).collect();
            let downs: Vec<&QuantLinear> = moe.experts.iter().map(|e| &e.down_proj).collect();
            (
                DeviceQuantWeights::upload_stacked(
                    ctx,
                    &gates,
                    WeightRef::layer(idx, TensorRole::MoeExpertsGateProj),
                )?,
                DeviceQuantWeights::upload_stacked(
                    ctx,
                    &ups,
                    WeightRef::layer(idx, TensorRole::MoeExpertsUpProj),
                )?,
                DeviceQuantWeights::upload_stacked(
                    ctx,
                    &downs,
                    WeightRef::layer(idx, TensorRole::MoeExpertsDownProj),
                )?,
            )
        }
    };

    let (shared_gate, shared_up, shared_gate_up, shared_down) =
        if moe.shared_gate_proj.out_features == 0 {
            (
                DeviceQuantWeights::dummy(ctx)?,
                DeviceQuantWeights::dummy(ctx)?,
                None,
                DeviceQuantWeights::dummy(ctx)?,
            )
        } else {
            let (concat, views) = DeviceQuantWeights::upload_concat_with_views(
                ctx,
                &[
                    (
                        &moe.shared_gate_proj,
                        WeightRef::layer(idx, TensorRole::MoeSharedGateProj),
                    ),
                    (
                        &moe.shared_up_proj,
                        WeightRef::layer(idx, TensorRole::MoeSharedUpProj),
                    ),
                ],
            )?;
            let [gate, up]: [DeviceQuantWeights; 2] = views.try_into().map_err(
                |unfit_views: Vec<DeviceQuantWeights>| {
                    flm_common::Error::Compute(format!(
                        "upload_concat_with_views returned {} views for shared expert, expected 2",
                        unfit_views.len()
                    ))
                },
            )?;
            let down = DeviceQuantWeights::upload(
                ctx,
                &moe.shared_down_proj,
                WeightRef::layer(idx, TensorRole::MoeSharedDownProj),
            )?;
            (gate, up, concat, down)
        };

    let shared_expert_gate = match moe.shared_expert_gate.as_ref() {
        Some(sg) => Some(upload_f32(
            ctx,
            sg,
            WeightRef::layer(idx, TensorRole::MoeSharedExpertGate),
        )?),
        None => None,
    };

    let router_bias = match moe.router_bias.as_ref() {
        Some(rb) => {
            let rb_ref = WeightRef::layer(idx, TensorRole::MoeRouterBias);
            if rb.len() != moe.num_experts {
                return Err(length_mismatch(rb_ref, moe.num_experts, rb.len()));
            }
            Some(upload_f32(ctx, rb, rb_ref)?)
        }
        None => None,
    };

    let upload_stacked_expert_bias =
        |role: TensorRole,
         feat: usize,
         extract: fn(&crate::modules::moe::ExpertBundle) -> Option<&[f32]>|
         -> flm_common::Result<Option<TypedBuffer<f32>>> {
            if !moe.experts.iter().any(|e| extract(e).is_some()) {
                return Ok(None);
            }
            let b_ref = WeightRef::layer(idx, role);
            let mut flat = Vec::with_capacity(moe.num_experts.saturating_mul(feat));
            for e in &moe.experts {
                if let Some(row) = extract(e) {
                    if row.len() != feat {
                        return Err(length_mismatch(b_ref, feat, row.len()));
                    }
                    flat.extend_from_slice(row);
                } else {
                    flat.extend(core::iter::repeat_n(0.0_f32, feat));
                }
            }
            let buf = upload_f32(ctx, &flat, b_ref)?;
            flm_ops::registry::record_gpu_weight_upload_bytes(buf.size_bytes());
            Ok(Some(buf))
        };

    let experts_gate_bias = upload_stacked_expert_bias(
        TensorRole::MoeExpertsGateBias,
        moe.moe_intermediate_size,
        |e| e.gate_bias.as_deref(),
    )?;
    let experts_up_bias = upload_stacked_expert_bias(
        TensorRole::MoeExpertsUpBias,
        moe.moe_intermediate_size,
        |e| e.up_bias.as_deref(),
    )?;
    let experts_down_bias =
        upload_stacked_expert_bias(TensorRole::MoeExpertsDownBias, moe.hidden_size, |e| {
            e.down_bias.as_deref()
        })?;

    let expert_quant_scheme = if !is_streaming {
        experts_gate.scheme
    } else if let Some(first) = moe.experts.first() {
        QuantExtent::of(
            &first.gate_proj,
            WeightRef::layer(idx, TensorRole::MoeExpertsGateProj),
        )?
        .scheme
    } else {
        QuantSchemeTag::Affine4
    };

    Ok(MoeWeights {
        router_gate: upload_f32(ctx, &moe.gate_weight, gate_ref)?,
        router_bias,
        expert_bias,
        shared_expert_gate,
        shared_gate,
        shared_up,
        shared_gate_up,
        shared_down,
        experts_gate,
        experts_up,
        experts_down,
        experts_gate_bias,
        experts_up_bias,
        experts_down_bias,
        expert_quant_scheme,
        is_streaming,
        slot_base,
    })
}
