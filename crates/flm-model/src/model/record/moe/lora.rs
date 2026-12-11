//! GPU `LoRA` adapter upload and recording for [`MoeBlock`] (`L172.B.2`).

use std::sync::{Arc, Mutex, Weak};

use flm_ops::kernels::{
    GemvLoraParams,
    elementwise::{SWIGLU_MODE_SILU_MUL, SWIGLU_WORKGROUP_SIZE, SwigluParams},
    scatter_rows::{SCATTER_ROWS_WORKGROUP_SIZE, ScatterRowsParams},
};
use gpu_compute::{
    Binding, BindingSlice, ComputeDevice, ComputeKernel, Dispatch, KernelId, TypedBuffer,
    layout::ShaderType,
};

use super::super::{
    recorder::GraphRecorder,
    types::{ScratchRegion, dimension_overflow},
};
use crate::{
    model::graph_weights::MoeWeights,
    modules::{
        ComputeResultExt, RecordLoraDeltaArgs,
        gpu_weight_cache::{FNV_OFFSET_BASIS, fnv_mix_lora, fnv_mix_u64},
        lora::{LoraDelta, PagedExpertLoraBank},
        moe::MoeBlock,
        record_lora_delta,
    },
};

const MAX_CACHED_MOE_LORA_ENTRIES: usize = 32;
const MAX_CACHED_MOE_LORA_KERNEL_DEVICES: usize = 16;
const MOE_LORA_WORKGROUP_SIZE: u32 = 64;
const CPU_DEVICE_NAME: &str = "cpu";
const SINGLE_COL: u32 = 1;

const ID_MOE_LORA_GATHER_DOWN: KernelId = KernelId::new("moe_lora_gather_down");
const ID_MOE_LORA_GATHER_UP_ADD: KernelId = KernelId::new("moe_lora_gather_up_add");
const ENTRY_MOE_LORA_GATHER_DOWN: &str = "moe_lora_gather_down_kernel";
const ENTRY_MOE_LORA_GATHER_UP_ADD: &str = "moe_lora_gather_up_add_kernel";

const DIM_LORA_IN: &str = "moe_lora_in_features";
const DIM_LORA_OUT: &str = "moe_lora_out_features";
const DIM_LORA_RANK: &str = "moe_lora_rank";
const DIM_LORA_EXPERTS: &str = "moe_lora_num_experts";
const DIM_LORA_TOTAL_RANK: &str = "moe_lora_total_rank";

const ERR_MOE_LORA_CACHE_POISONED: &str = "MOE_LORA_WEIGHT_CACHE mutex poisoned";
const ERR_MOE_LORA_KERNELS_POISONED: &str = "MOE_LORA_KERNELS_CACHE mutex poisoned";
const ERR_MOE_LORA_SCRATCH_MISSING: &str = "MoE LoRA scratch allocation missing";

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, ShaderType)]
struct MoeExpertLoraParams {
    hidden_dim: u32,
    rank: u32,
    num_experts: u32,
    slot_base: u32,
    overwrite: u32,
}

struct UploadedSingleLora {
    lora_a: TypedBuffer<f32>,
    lora_b: TypedBuffer<f32>,
    in_features: u32,
    out_features: u32,
    rank: u32,
    scale: f32,
}

struct UploadedRoutedExpertLora {
    stacked_lora_a: TypedBuffer<f32>,
    stacked_scaled_b: TypedBuffer<f32>,
    cpu_zero_mat: TypedBuffer<f32>,
    rank: u32,
    num_experts: u32,
    hidden_dim: u32,
    total_rank: u32,
}

struct UploadedMoeLoraWeights {
    shared_gate: Option<UploadedSingleLora>,
    shared_up: Option<UploadedSingleLora>,
    shared_down: Option<UploadedSingleLora>,
    router_gate: Option<UploadedSingleLora>,
    routed_experts: Option<UploadedRoutedExpertLora>,
}

struct CachedMoeLoraEntry {
    device: Weak<dyn ComputeDevice>,
    digest: u64,
    weights: Arc<UploadedMoeLoraWeights>,
}

impl CachedMoeLoraEntry {
    fn is_alive(&self) -> bool {
        self.device.strong_count() > 0
    }
}

type MoeLoraKernelPair = (Arc<dyn ComputeKernel>, Arc<dyn ComputeKernel>);
type WeakMoeLoraKernelPair = (Weak<dyn ComputeKernel>, Weak<dyn ComputeKernel>);

struct CachedMoeLoraKernels {
    device: Weak<dyn ComputeDevice>,
    kernels: WeakMoeLoraKernelPair,
}

impl CachedMoeLoraKernels {
    fn is_alive(&self) -> bool {
        self.device.strong_count() > 0
            && self.kernels.0.strong_count() > 0
            && self.kernels.1.strong_count() > 0
    }
}

static MOE_LORA_WEIGHT_CACHE: Mutex<Vec<CachedMoeLoraEntry>> = Mutex::new(Vec::new());
static MOE_LORA_KERNELS_CACHE: Mutex<Vec<CachedMoeLoraKernels>> = Mutex::new(Vec::new());

fn moe_lora_digest(moe: &MoeBlock) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    h = fnv_mix_u64(h, moe.hidden_size as u64);
    h = fnv_mix_u64(h, moe.num_experts as u64);
    h = fnv_mix_lora(h, moe.shared_gate_lora.as_ref());
    h = fnv_mix_lora(h, moe.shared_up_lora.as_ref());
    h = fnv_mix_lora(h, moe.shared_down_lora.as_ref());
    match moe.paged_lora_bank.as_ref() {
        None => fnv_mix_u64(h, 0),
        Some(bank) => {
            h = fnv_mix_u64(h, 1);
            h = fnv_mix_lora(h, Some(&bank.router_gate_lora));
            h = fnv_mix_u64(h, bank.expert_adapters.len() as u64);
            for adapter in &bank.expert_adapters {
                h = fnv_mix_lora(h, Some(adapter));
            }
            h
        }
    }
}

fn upload_single_lora(
    dev: &dyn ComputeDevice,
    delta: Option<&LoraDelta>,
) -> flm_common::Result<Option<UploadedSingleLora>> {
    let Some(d) = delta else {
        return Ok(None);
    };
    if d.rank == 0 {
        return Ok(None);
    }
    let lora_a = TypedBuffer::<f32>::storage_from(dev, &d.lora_a).compute()?;
    let lora_b = TypedBuffer::<f32>::storage_from(dev, &d.lora_b).compute()?;
    Ok(Some(UploadedSingleLora {
        lora_a,
        lora_b,
        in_features: u32::try_from(d.in_features)
            .map_err(|e| dimension_overflow(DIM_LORA_IN, e))?,
        out_features: u32::try_from(d.out_features)
            .map_err(|e| dimension_overflow(DIM_LORA_OUT, e))?,
        rank: u32::try_from(d.rank).map_err(|e| dimension_overflow(DIM_LORA_RANK, e))?,
        scale: d.scale,
    }))
}

fn upload_routed_expert_lora(
    dev: &dyn ComputeDevice,
    moe: &MoeBlock,
    bank: &PagedExpertLoraBank,
) -> flm_common::Result<Option<UploadedRoutedExpertLora>> {
    let max_rank = bank
        .expert_adapters
        .iter()
        .map(|a| a.rank)
        .fold(0usize, usize::max);
    if max_rank == 0 {
        return Ok(None);
    }
    let num_exp = moe.num_experts;
    let hidden = moe.hidden_size;
    let total_rank = num_exp.saturating_mul(max_rank);

    let mut stacked_a = vec![0.0_f32; total_rank.saturating_mul(hidden)];
    let mut stacked_b = vec![0.0_f32; num_exp.saturating_mul(hidden).saturating_mul(max_rank)];
    let zero_mat = vec![0.0_f32; num_exp.saturating_mul(hidden)];

    for e in 0..num_exp {
        let Some(adapter) = bank.expert_adapters.get(e) else {
            continue;
        };
        if adapter.rank == 0 || adapter.in_features != hidden || adapter.out_features != hidden {
            continue;
        }
        let r_use = adapter.rank.min(max_rank);
        for r in 0..r_use {
            let src_off = r * hidden;
            let dst_off = (e * max_rank + r) * hidden;
            if let (Some(dst), Some(src)) = (
                stacked_a.get_mut(dst_off..dst_off + hidden),
                adapter.lora_a.get(src_off..src_off + hidden),
            ) {
                dst.copy_from_slice(src);
            }
        }
        for col in 0..hidden {
            let src_off = col * adapter.rank;
            let dst_off = (e * hidden + col) * max_rank;
            for r in 0..r_use {
                if let (Some(dst), Some(&val)) = (
                    stacked_b.get_mut(dst_off + r),
                    adapter.lora_b.get(src_off + r),
                ) {
                    *dst = adapter.scale * val;
                }
            }
        }
    }

    Ok(Some(UploadedRoutedExpertLora {
        stacked_lora_a: TypedBuffer::<f32>::storage_from(dev, &stacked_a).compute()?,
        stacked_scaled_b: TypedBuffer::<f32>::storage_from(dev, &stacked_b).compute()?,
        cpu_zero_mat: TypedBuffer::<f32>::storage_from(dev, &zero_mat).compute()?,
        rank: u32::try_from(max_rank).map_err(|e| dimension_overflow(DIM_LORA_RANK, e))?,
        num_experts: u32::try_from(num_exp).map_err(|e| dimension_overflow(DIM_LORA_EXPERTS, e))?,
        hidden_dim: u32::try_from(hidden).map_err(|e| dimension_overflow(DIM_LORA_IN, e))?,
        total_rank: u32::try_from(total_rank)
            .map_err(|e| dimension_overflow(DIM_LORA_TOTAL_RANK, e))?,
    }))
}

fn get_or_upload_moe_lora(
    device: &Arc<dyn ComputeDevice>,
    moe: &MoeBlock,
) -> flm_common::Result<Arc<UploadedMoeLoraWeights>> {
    let dev_weak = Arc::downgrade(device);
    let digest = moe_lora_digest(moe);
    {
        let mut cache = MOE_LORA_WEIGHT_CACHE.lock().map_err(|e| {
            flm_common::Error::Compute(format!("{ERR_MOE_LORA_CACHE_POISONED}: {e}"))
        })?;
        cache.retain(CachedMoeLoraEntry::is_alive);
        if let Some(found) = cache
            .iter()
            .find(|e| Weak::ptr_eq(&e.device, &dev_weak) && e.digest == digest)
        {
            return Ok(Arc::clone(&found.weights));
        }
    }

    let dev = device.as_ref();
    let router_gate = match moe.paged_lora_bank.as_ref() {
        Some(bank) => upload_single_lora(dev, Some(&bank.router_gate_lora))?,
        None => None,
    };
    let routed_experts = match moe.paged_lora_bank.as_ref() {
        Some(bank) => upload_routed_expert_lora(dev, moe, bank)?,
        None => None,
    };
    let uploaded = Arc::new(UploadedMoeLoraWeights {
        shared_gate: upload_single_lora(dev, moe.shared_gate_lora.as_ref())?,
        shared_up: upload_single_lora(dev, moe.shared_up_lora.as_ref())?,
        shared_down: upload_single_lora(dev, moe.shared_down_lora.as_ref())?,
        router_gate,
        routed_experts,
    });

    let mut cache = MOE_LORA_WEIGHT_CACHE
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_MOE_LORA_CACHE_POISONED}: {e}")))?;
    cache.retain(CachedMoeLoraEntry::is_alive);
    if cache.len() >= MAX_CACHED_MOE_LORA_ENTRIES {
        cache.remove(0);
    }
    cache.push(CachedMoeLoraEntry {
        device: dev_weak,
        digest,
        weights: Arc::clone(&uploaded),
    });
    drop(cache);
    Ok(uploaded)
}

fn get_or_compile_moe_lora_kernels(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<MoeLoraKernelPair> {
    let dev_weak = Arc::downgrade(device);
    {
        let mut cache = MOE_LORA_KERNELS_CACHE.lock().map_err(|e| {
            flm_common::Error::Compute(format!("{ERR_MOE_LORA_KERNELS_POISONED}: {e}"))
        })?;
        cache.retain(CachedMoeLoraKernels::is_alive);
        if let Some(found) = cache.iter().find(|e| Weak::ptr_eq(&e.device, &dev_weak))
            && let (Some(k0), Some(k1)) = (found.kernels.0.upgrade(), found.kernels.1.upgrade())
        {
            return Ok((k0, k1));
        }
    }

    let dev = device.as_ref();
    let down_tpl = flm_ops::shader::moe_expert_lora::Params::builder()
        .scalar(flm_ops::shader::moe_expert_lora::Scalar::F32)
        .workgroup_size(MOE_LORA_WORKGROUP_SIZE)
        .is_up_add(false)
        .build()
        .template();
    let down_spec = flm_ops::embedded_spirv::resolve_kernel_spec(
        dev,
        ID_MOE_LORA_GATHER_DOWN,
        ENTRY_MOE_LORA_GATHER_DOWN,
        Some(&down_tpl),
        None,
    );
    let down = dev.compile(&down_spec).compute()?;
    let up_tpl = flm_ops::shader::moe_expert_lora::Params::builder()
        .scalar(flm_ops::shader::moe_expert_lora::Scalar::F32)
        .workgroup_size(MOE_LORA_WORKGROUP_SIZE)
        .is_up_add(true)
        .build()
        .template();
    let up_spec = flm_ops::embedded_spirv::resolve_kernel_spec(
        dev,
        ID_MOE_LORA_GATHER_UP_ADD,
        ENTRY_MOE_LORA_GATHER_UP_ADD,
        Some(&up_tpl),
        None,
    );
    let up_add = dev.compile(&up_spec).compute()?;

    let mut cache = MOE_LORA_KERNELS_CACHE
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("{ERR_MOE_LORA_KERNELS_POISONED}: {e}")))?;
    cache.retain(CachedMoeLoraKernels::is_alive);
    if cache.len() >= MAX_CACHED_MOE_LORA_KERNEL_DEVICES {
        cache.remove(0);
    }
    cache.push(CachedMoeLoraKernels {
        device: dev_weak,
        kernels: (Arc::downgrade(&down), Arc::downgrade(&up_add)),
    });
    drop(cache);
    Ok((down, up_add))
}

fn is_cpu_compute_device(dev: &dyn ComputeDevice) -> bool {
    dev.as_any().downcast_ref::<flm_ops::CpuDevice>().is_some() || dev.name() == CPU_DEVICE_NAME
}

impl GraphRecorder<'_, '_> {
    fn record_uploaded_single_lora(
        &mut self,
        lora: &UploadedSingleLora,
        in_x: &dyn Binding,
        out_y: &dyn Binding,
    ) -> flm_common::Result<()> {
        let rank_elems = lora.rank as usize;
        let scratch = self
            .alloc_lora_scratch_with_rank(true, rank_elems)?
            .ok_or_else(|| flm_common::Error::Compute(ERR_MOE_LORA_SCRATCH_MISSING.to_owned()))?;
        let scratch_slice = BindingSlice::elements(&scratch, 0, rank_elems).compute()?;
        record_lora_delta(
            self.cmd,
            &RecordLoraDeltaArgs {
                kernel_a: self.params.kernels.gemv_lora_a.as_ref(),
                kernel_b_add: self.params.kernels.gemv_lora_b_add.as_ref(),
                in_x,
                lora_a: &lora.lora_a,
                lora_b: &lora.lora_b,
                lora_scratch: &scratch_slice,
                out_y,
                in_features: lora.in_features,
                out_features: lora.out_features,
                rank: lora.rank,
                scale: lora.scale,
            },
        )
    }

    pub(super) fn record_moe_router_lora(
        &mut self,
        moe: &MoeBlock,
        in_x: &dyn Binding,
        router_logits: &dyn Binding,
    ) -> flm_common::Result<()> {
        if !moe.has_active_lora() {
            return Ok(());
        }
        let uploaded = get_or_upload_moe_lora(self.cmd.device(), moe)?;
        if let Some(ref router_lora) = uploaded.router_gate {
            self.record_uploaded_single_lora(router_lora, in_x, router_logits)?;
        }
        Ok(())
    }

    pub(super) fn record_moe_shared_gate_up_lora(
        &mut self,
        moe: &MoeBlock,
        in_x: &dyn Binding,
        gate: &dyn Binding,
        up: &dyn Binding,
    ) -> flm_common::Result<()> {
        if moe.shared_gate_lora.is_none() && moe.shared_up_lora.is_none() {
            return Ok(());
        }
        let uploaded = get_or_upload_moe_lora(self.cmd.device(), moe)?;
        if let Some(ref gate_lora) = uploaded.shared_gate {
            self.record_uploaded_single_lora(gate_lora, in_x, gate)?;
        }
        if let Some(ref up_lora) = uploaded.shared_up {
            self.record_uploaded_single_lora(up_lora, in_x, up)?;
        }
        Ok(())
    }

    pub(super) fn record_moe_shared_down_lora(
        &mut self,
        moe: &MoeBlock,
        gate: &dyn Binding,
        up: &dyn Binding,
        inter_u32: u32,
        out_y: &dyn Binding,
    ) -> flm_common::Result<()> {
        if moe.shared_down_lora.is_none() {
            return Ok(());
        }
        let uploaded = get_or_upload_moe_lora(self.cmd.device(), moe)?;
        let Some(ref down_lora) = uploaded.shared_down else {
            return Ok(());
        };
        let act_buf = self
            .scratch
            .alloc(ScratchRegion::DenseAct, inter_u32 as usize)?;
        let swiglu_params = SwigluParams {
            num_elements: inter_u32,
            mode: SWIGLU_MODE_SILU_MUL,
        };
        self.cmd
            .dispatch_with(
                self.params.kernels.swiglu.as_ref(),
                Dispatch::linear(inter_u32.div_ceil(SWIGLU_WORKGROUP_SIZE)),
                &[gate, up, &act_buf],
                bytemuck::bytes_of(&swiglu_params),
            )
            .compute()?;
        self.barrier()?;
        self.record_uploaded_single_lora(down_lora, &act_buf, out_y)
    }

    pub(in crate::model::record) fn record_moe_routed_expert_lora_gpu(
        &mut self,
        moe: &MoeBlock,
        in_x: &dyn Binding,
        indices: &dyn Binding,
        expert_out: &dyn Binding,
        slots: u32,
        slot_base: u32,
    ) -> flm_common::Result<()> {
        self.record_moe_routed_expert_lora_gpu_mode(
            moe,
            in_x,
            indices,
            expert_out,
            (slots, slot_base, false),
        )
    }

    pub(in crate::model::record) fn record_moe_routed_expert_lora_gpu_overwrite(
        &mut self,
        moe: &MoeBlock,
        in_x: &dyn Binding,
        indices: &dyn Binding,
        expert_out: &dyn Binding,
        slots: u32,
        slot_base: u32,
    ) -> flm_common::Result<bool> {
        let has_expert_lora = moe
            .paged_lora_bank
            .as_ref()
            .is_some_and(|b| b.expert_adapters.iter().any(|a| a.rank > 0));
        if !has_expert_lora || slots == 0 || is_cpu_compute_device(self.cmd.device().as_ref()) {
            return Ok(false);
        }
        self.record_moe_routed_expert_lora_gpu_mode(
            moe,
            in_x,
            indices,
            expert_out,
            (slots, slot_base, true),
        )?;
        Ok(true)
    }

    fn record_moe_routed_expert_lora_gpu_mode(
        &mut self,
        moe: &MoeBlock,
        in_x: &dyn Binding,
        indices: &dyn Binding,
        expert_out: &dyn Binding,
        (slots, slot_base, overwrite): (u32, u32, bool),
    ) -> flm_common::Result<()> {
        let has_expert_lora = moe
            .paged_lora_bank
            .as_ref()
            .is_some_and(|b| b.expert_adapters.iter().any(|a| a.rank > 0));
        if !has_expert_lora || slots == 0 || is_cpu_compute_device(self.cmd.device().as_ref()) {
            return Ok(());
        }
        let uploaded = get_or_upload_moe_lora(self.cmd.device(), moe)?;
        let Some(ref routed) = uploaded.routed_experts else {
            return Ok(());
        };
        let (down_kernel, up_add_kernel) = get_or_compile_moe_lora_kernels(self.cmd.device())?;
        let z_words = (slots as usize).saturating_mul(routed.rank as usize).max(1);
        let z_buf = self
            .scratch
            .alloc(ScratchRegion::LoraIntermediate, z_words)?;
        let params = MoeExpertLoraParams {
            hidden_dim: routed.hidden_dim,
            rank: routed.rank,
            num_experts: routed.num_experts,
            slot_base,
            overwrite: u32::from(overwrite),
        };
        self.cmd
            .dispatch_with(
                down_kernel.as_ref(),
                Dispatch::xy(routed.rank, slots),
                &[in_x, indices, &routed.stacked_lora_a, &z_buf],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        self.barrier()?;
        self.cmd
            .dispatch_with(
                up_add_kernel.as_ref(),
                Dispatch::xy(routed.hidden_dim.div_ceil(MOE_LORA_WORKGROUP_SIZE), slots),
                &[&z_buf, indices, &routed.stacked_scaled_b, expert_out],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        self.barrier()
    }

    pub(in crate::model::record) fn record_moe_routed_expert_lora_cpu_fallback(
        &mut self,
        moe: &MoeBlock,
        in_x: &dyn Binding,
        indices: &dyn Binding,
        router_weights: &dyn Binding,
        out_y: &dyn Binding,
        slots: u32,
    ) -> flm_common::Result<()> {
        let has_expert_lora = moe
            .paged_lora_bank
            .as_ref()
            .is_some_and(|b| b.expert_adapters.iter().any(|a| a.rank > 0));
        if !has_expert_lora || slots == 0 || !is_cpu_compute_device(self.cmd.device().as_ref()) {
            return Ok(());
        }
        let uploaded = get_or_upload_moe_lora(self.cmd.device(), moe)?;
        let Some(ref routed) = uploaded.routed_experts else {
            return Ok(());
        };
        let num_exp = routed.num_experts as usize;
        let hidden = routed.hidden_dim as usize;
        let rank = routed.rank as usize;
        let total_rank = routed.total_rank as usize;
        let all_lora_elems = num_exp.saturating_mul(hidden);

        let full_w = self.scratch.alloc(ScratchRegion::RouterLogits, num_exp)?;
        let z_all = self
            .scratch
            .alloc(ScratchRegion::LoraIntermediate, total_rank)?;
        let all_expert_lora = self
            .scratch
            .alloc(ScratchRegion::LoraIntermediate, all_lora_elems)?;

        let full_w_slice = BindingSlice::elements(&full_w, 0, num_exp).compute()?;
        let z_all_slice = BindingSlice::elements(&z_all, 0, total_rank).compute()?;
        let all_lora_slice =
            BindingSlice::elements(&all_expert_lora, 0, all_lora_elems).compute()?;

        let zero_w_params = GemvLoraParams {
            in_features: routed.hidden_dim,
            out_features: routed.num_experts,
            rank: routed.num_experts,
            scale: 1.0,
        };
        self.cmd
            .dispatch_with(
                self.params.kernels.gemv_lora_a.as_ref(),
                Dispatch::linear(routed.num_experts),
                &[in_x, &routed.cpu_zero_mat, &full_w_slice],
                bytemuck::bytes_of(&zero_w_params),
            )
            .compute()?;
        self.barrier()?;

        let scatter_params = ScatterRowsParams {
            num_rows: slots,
            hidden_dim: SINGLE_COL,
        };
        self.cmd
            .dispatch_with(
                self.params.kernels.scatter_rows.as_ref(),
                Dispatch::xy(SINGLE_COL.div_ceil(SCATTER_ROWS_WORKGROUP_SIZE), slots),
                &[router_weights, indices, &full_w_slice],
                bytemuck::bytes_of(&scatter_params),
            )
            .compute()?;
        self.barrier()?;

        let down_params = GemvLoraParams {
            in_features: routed.hidden_dim,
            out_features: routed.total_rank,
            rank: routed.total_rank,
            scale: 1.0,
        };
        self.cmd
            .dispatch_with(
                self.params.kernels.gemv_lora_a.as_ref(),
                Dispatch::linear(routed.total_rank),
                &[in_x, &routed.stacked_lora_a, &z_all_slice],
                bytemuck::bytes_of(&down_params),
            )
            .compute()?;
        self.barrier()?;

        let per_exp_up = GemvLoraParams {
            in_features: routed.rank,
            out_features: routed.hidden_dim,
            rank: routed.hidden_dim,
            scale: 1.0,
        };
        for exp_idx in 0..num_exp {
            let z_slice = BindingSlice::elements(&z_all, exp_idx * rank, rank).compute()?;
            let b_slice = BindingSlice::elements(
                &routed.stacked_scaled_b,
                exp_idx * hidden * rank,
                hidden * rank,
            )
            .compute()?;
            let out_slice =
                BindingSlice::elements(&all_expert_lora, exp_idx * hidden, hidden).compute()?;
            self.cmd
                .dispatch_with(
                    self.params.kernels.gemv_lora_a.as_ref(),
                    Dispatch::linear(routed.hidden_dim),
                    &[&z_slice, &b_slice, &out_slice],
                    bytemuck::bytes_of(&per_exp_up),
                )
                .compute()?;
        }
        self.barrier()?;

        let combine_params = crate::modules::moe::record::moe_combine_params(
            routed.num_experts,
            routed.hidden_dim,
            true,
            false,
        );
        self.dispatch_linear(
            self.params.kernels.moe_combine.as_ref(),
            routed.hidden_dim,
            &[
                &all_lora_slice,
                &full_w_slice,
                out_y,
                in_x,
                &routed.cpu_zero_mat,
            ],
            bytemuck::bytes_of(&combine_params),
        )?;
        self.barrier()
    }

    pub(super) fn record_combine_with_lora(
        &mut self,
        moe: &MoeBlock,
        weights: &MoeWeights,
        in_x: &dyn Binding,
        expert_out: &dyn Binding,
        (indices, router_weights): (&dyn Binding, &dyn Binding),
        out_y: &dyn Binding,
    ) -> flm_common::Result<()> {
        self.record_combine(moe, weights, in_x, expert_out, router_weights, out_y)?;
        let slots =
            u32::try_from(moe.top_k).map_err(|e| dimension_overflow(super::TOP_K_DIMENSION, e))?;
        self.record_moe_routed_expert_lora_cpu_fallback(
            moe,
            in_x,
            indices,
            router_weights,
            out_y,
            slots,
        )
    }
}
