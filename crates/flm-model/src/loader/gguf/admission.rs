//! Memory admission for GGUF checkpoints, including the RAM that load-time transcoding adds.

use flm_common::{
    Error, MlpSpec, ModelSpec, QuantScheme, Result,
    memory_budget::{FitPlan, FitStatus, FitTarget},
    policy::{DeviceProfile, MemoryArchitecture},
};
use flm_quant::GgufTranscode;
use gpu_compute::ComputeDevice;

use super::{BLK_PFX, MID_EXPS, Store, W_SFX, gerr, terr};
use crate::loader::ActiveLayerMask;

const BYTES_PER_MIB: u64 = 1024 * 1024;
/// Ending of the stacked expert tensor names, before `.weight`.
const SFX_STACKED_EXPERTS: &str = "_exps";

/// RAM cost of the tensors whose block type has to be transcoded at load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TranscodePlan {
    /// Tensors that are transcoded.
    tensors: usize,
    /// Bytes those tensors occupy in the file.
    file_bytes: u64,
    /// Heap bytes they occupy after transcoding.
    heap_bytes: u64,
    /// The part of `heap_bytes` that belongs to routed experts.
    expert_heap_bytes: u64,
    /// Weight bytes of everything but the routed experts after transcoding, or 0 when nothing is
    /// transcoded.
    resident_floor_bytes: u64,
}

impl TranscodePlan {
    /// Sums the transcoding cost of every tensor that `mask` loads.
    pub(super) fn for_store(store: &Store, mask: ActiveLayerMask) -> Result<Self> {
        let mut plan = Self::default();
        let mut resident = 0_u64;
        for (name, desc) in store.tensors() {
            if !is_loaded_weight(name, mask)? {
                continue;
            }
            let is_expert = is_expert_tensor(name);
            let file_bytes = u64::try_from(desc.byte_len).map_err(terr)?;
            let Some(transcode) = GgufTranscode::for_type(desc.ggml_type) else {
                if !is_expert {
                    resident = resident.saturating_add(file_bytes);
                }
                continue;
            };
            let numel = desc
                .dimensions
                .iter()
                .try_fold(1_u64, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| Error::Tensor(format!("GGUF '{name}': element count overflow")))?;
            let numel = usize::try_from(numel).map_err(terr)?;
            let heap_bytes = u64::try_from(transcode.resident_bytes(numel)?).map_err(terr)?;
            plan.tensors += 1;
            plan.file_bytes = plan.file_bytes.saturating_add(file_bytes);
            plan.heap_bytes = plan.heap_bytes.saturating_add(heap_bytes);
            if is_expert {
                plan.expert_heap_bytes = plan.expert_heap_bytes.saturating_add(heap_bytes);
            } else {
                resident = resident.saturating_add(heap_bytes);
            }
        }
        if plan.tensors > 0 {
            plan.resident_floor_bytes = resident;
        }
        Ok(plan)
    }

    /// Logs the cost and rejects a load whose transcoded tensors exceed the free host RAM.
    pub(super) fn admit_heap(&self, available_bytes: u64) -> Result<()> {
        if self.tensors == 0 {
            return Ok(());
        }
        tracing::warn!(
            tensors = self.tensors,
            file_mib = self.file_bytes.div_euclid(BYTES_PER_MIB),
            heap_mib = self.heap_bytes.div_euclid(BYTES_PER_MIB),
            "GGUF block types without a kernel are transcoded losslessly at load and need this much RAM"
        );
        if self.heap_bytes > available_bytes {
            return Err(Error::FeasibilityFloorExceeded {
                required_bytes: self.heap_bytes,
                available_bytes,
                shortfall_bytes: self.heap_bytes.saturating_sub(available_bytes),
            });
        }
        Ok(())
    }
}

/// Whether `name` holds routed expert weights, stacked (`ffn_up_exps`) or one tensor per expert
/// (`ffn_up.3`).
fn is_expert_tensor(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(W_SFX).and_then(|n| n.strip_suffix('.')) else {
        return false;
    };
    stem.ends_with(SFX_STACKED_EXPERTS)
        || stem.rsplit_once('.').is_some_and(|(projection, index)| {
            index.bytes().all(|b| b.is_ascii_digit())
                && <[&str; 3]>::from(MID_EXPS)
                    .iter()
                    .any(|mid| projection.ends_with(mid))
        })
}

/// In-memory scheme of a checkpoint whose weights are expanded to 8 bits at load, or `None` if its
/// tensors keep the size they have on disk.
///
/// Planners size expert slots and resident weights from [`QuantScheme`], and the bits per weight of
/// the file understate an expanded `IQ1`, `IQ2` or `IQ3` checkpoint by 3 to 8 times. A mixture of
/// experts counts as expanded if any expert tensor is, because one slot has to hold every expert. A
/// dense model counts if at least half of its block weights are. The narrowest group, which has the
/// most parameters, decides.
#[must_use]
pub fn gguf_transcoded_quant_scheme(store: &Store) -> Option<QuantScheme> {
    let mut narrowest: Option<usize> = None;
    let (mut expanded, mut total) = (0_u64, 0_u64);
    let has_experts = store.tensors().keys().any(|name| is_expert_tensor(name));
    for (name, desc) in store.tensors() {
        let relevant = if has_experts {
            is_expert_tensor(name)
        } else {
            name.starts_with(BLK_PFX) && name.ends_with(W_SFX)
        };
        if !relevant {
            continue;
        }
        let weights = desc
            .dimensions
            .iter()
            .fold(1_u64, |acc, &dim| acc.saturating_mul(dim));
        total = total.saturating_add(weights);
        if let Some(GgufTranscode::Affine8 { group }) = GgufTranscode::for_type(desc.ggml_type) {
            expanded = expanded.saturating_add(weights);
            narrowest = Some(narrowest.map_or(group, |current| current.min(group)));
        }
    }
    narrowest
        .filter(|_group| has_experts || expanded.saturating_mul(2) >= total)
        .map(|group_size| QuantScheme::Affine8Bit { group_size })
}

/// Whether `name` is a weight that a load restricted to `mask` materializes.
fn is_loaded_weight(name: &str, mask: ActiveLayerMask) -> Result<bool> {
    if !name.ends_with(W_SFX) {
        return Ok(false);
    }
    let mut parts = name.split('.');
    if parts.next() != Some(BLK_PFX) {
        return Ok(mask.includes_embed() || mask.includes_head());
    }
    let layer = parts
        .next()
        .ok_or_else(|| Error::Tensor(format!("GGUF '{name}': missing block index")))?
        .parse::<usize>()
        .map_err(|err| Error::Tensor(format!("GGUF '{name}': {err}")))?;
    Ok(mask.is_layer_active(layer))
}

const fn sparse_endpoint_bytes(spec: &ModelSpec, mask: ActiveLayerMask) -> u64 {
    let row_b = spec.quant.row_bytes(spec.dims.hidden_size);
    let vocab_b = spec.dims.vocab_size.saturating_mul(row_b) as u64;
    let norm_b = spec.dims.hidden_size.saturating_mul(size_of::<f32>()) as u64;
    let (emb, hd, tied) = (
        mask.includes_embed(),
        mask.includes_head(),
        spec.dims.tie_word_embeddings,
    );
    match (emb, hd, tied) {
        (false, false, _) => 0,
        (true, false, _) => vocab_b,
        (false, true, _) | (true, true, true) => vocab_b.saturating_add(norm_b),
        (true, true, false) => vocab_b.saturating_mul(2).saturating_add(norm_b),
    }
}

fn local_moe_expert_floor_bytes(spec: &ModelSpec, mask: ActiveLayerMask) -> u64 {
    let (mut moe_layers, mut routed_sum) = (0usize, 0usize);
    for plan in &spec.layers {
        if mask.is_layer_active(plan.layer_idx.get())
            && let Some(MlpSpec::Moe(moe)) = spec.mlp_cfgs.get(plan.mlp_cfg.get())
        {
            moe_layers = moe_layers.saturating_add(1);
            routed_sum = routed_sum.saturating_add(moe.n_routed.get());
        }
    }
    if moe_layers == 0 {
        return 0;
    }
    let min_s = moe_layers.saturating_mul(spec.num_experts_per_tok() * 2);
    let slots = min_s.max(flm_common::policy::MIN_SLOTS).min(routed_sum);
    (slots as u64).saturating_mul(spec.expert_bundle_bytes() as u64)
}

/// Memory that a load may use.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LoadBudget {
    pub(crate) available_bytes: u64,
    /// Host heap and device buffers come out of the same memory.
    pub(crate) shares_host_memory: bool,
}

/// Plans the memory of a load, charging the weights at the size they have after transcoding.
///
/// Transcoded experts stay on the host heap whichever of them are cached on the device. Where both
/// share one memory, that heap is resident on top of the expert slots.
pub(super) fn plan_gguf_load(
    budget: LoadBudget,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
    transcodes: &TranscodePlan,
) -> FitPlan {
    let mut p = DeviceProfile::default();
    p.memory.total_ram_bytes = budget.available_bytes.saturating_mul(2);
    (
        p.memory.available_budget_bytes,
        p.memory.device_local_budget_bytes,
    ) = (budget.available_bytes, budget.available_bytes);
    p.memory.architecture = if budget.shares_host_memory {
        MemoryArchitecture::Unified
    } else {
        MemoryArchitecture::Discrete
    };
    let expert_heap = if budget.shares_host_memory {
        transcodes.expert_heap_bytes
    } else {
        0
    };
    let discrete_affine8_scale_extra = |expert_bytes: u64| -> u64 {
        if budget.shares_host_memory || transcodes.expert_heap_bytes == 0 {
            return 0;
        }
        let QuantScheme::Affine8Bit { group_size } = spec.quant else {
            return 0;
        };
        let gs = group_size.max(crate::loader::float_quant::MIN_AFFINE8_GROUP_SIZE) as u64;
        let extra = crate::loader::float_quant::AFFINE8_F32_PARAM_BYTES_PER_GROUP
            .saturating_sub(crate::loader::float_quant::AFFINE8_ROW_BYTES_PARAM_BYTES_PER_GROUP);
        let denom =
            gs.saturating_add(crate::loader::float_quant::AFFINE8_ROW_BYTES_PARAM_BYTES_PER_GROUP);
        expert_bytes.saturating_mul(extra).div_ceil(denom)
    };
    let resident = |estimate: u64| {
        estimate
            .max(transcodes.resident_floor_bytes)
            .saturating_add(expert_heap)
    };
    let total = spec.layers.len();
    let active = mask.active_layer_count(total);
    let remote = total.saturating_sub(active);
    match (matches!(mask, ActiveLayerMask::All), active == 0) {
        (true, _) => {
            let mut t = FitTarget::for_model(spec);
            let floor = local_moe_expert_floor_bytes(spec, mask);
            let planned_expert = t.allocated_expert_cache_bytes.unwrap_or(floor);
            t.resident_weight_bytes = resident(t.resident_weight_bytes)
                .saturating_add(discrete_affine8_scale_extra(planned_expert));
            FitPlan::solve(&p, spec, &t)
        }
        (false, true) => {
            let mut cs = spec.clone();
            (cs.layers, cs.attn_cfgs, cs.mlp_cfgs) = (Vec::new(), Vec::new(), Vec::new());
            let mut t = FitTarget::for_model(&cs);
            (t.resident_weight_bytes, t.remote_layers) =
                (sparse_endpoint_bytes(spec, mask), remote);
            FitPlan::solve(&p, &cs, &t)
        }
        (false, false) => {
            let mut t = FitTarget::for_model(spec);
            let floor = local_moe_expert_floor_bytes(spec, mask);
            t.remote_layers = remote;
            t.resident_weight_bytes = resident(t.resident_weight_bytes)
                .saturating_add(discrete_affine8_scale_extra(floor));
            t.allocated_expert_cache_bytes = (!spec.is_dense()).then_some(floor);
            FitPlan::solve(&p, spec, &t)
        }
    }
}

pub(crate) fn admit_gguf_fit_plan_for_budget(
    budget: LoadBudget,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
    transcodes: &TranscodePlan,
) -> Result<()> {
    let plan = plan_gguf_load(budget, spec, mask, transcodes);
    if let FitStatus::DoesNotFit {
        shortfall_bytes,
        required_bytes,
        available_bytes,
    } = plan.status
    {
        return Err(Error::FeasibilityFloorExceeded {
            required_bytes,
            available_bytes,
            shortfall_bytes,
        });
    }
    Ok(())
}

pub(super) fn admit_gguf_fit_plan(
    context: &dyn ComputeDevice,
    spec: &ModelSpec,
    mask: ActiveLayerMask,
    transcodes: &TranscodePlan,
) -> Result<()> {
    if transcodes.tensors > 0 {
        transcodes.admit_heap(flm_stream::read_mem_available_bytes().map_err(gerr)?)?;
    }
    let caps = flm_common::host_capabilities(context);
    let budget = match caps.device_memory_bytes {
        0 => LoadBudget {
            available_bytes: flm_stream::read_mem_available_bytes().map_err(gerr)?,
            shares_host_memory: true,
        },
        available_bytes => LoadBudget {
            available_bytes,
            shares_host_memory: caps.unified_memory,
        },
    };
    admit_gguf_fit_plan_for_budget(budget, spec, mask, transcodes)
}
