//! Fused multi-row GQA QKV split + per-head `RMSNorm` + table `RoPE` + `F32`/`Bf16` KV-cache write
//! for batched prefill.

use std::sync::Arc;

use flm_common::DType;
use flm_ops::{kernels::rope::RopeLayout, registry::KernelRegistry};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec, PerDevice,
};

use super::{
    GqaAttention, GqaBatchBindings,
    cache::GqaKvPrecision,
    record::{GqaRecordKernels, head_norm},
};
use crate::modules::{
    ComputeResultExt,
    device_kernel_cache::{CachedKernel, get_or_compile_per_device},
};

const BATCH_PREP_FLAG_HAS_Q_NORM: u32 = 1 << 0;
const BATCH_PREP_FLAG_HAS_K_NORM: u32 = 1 << 1;
const BATCH_PREP_FLAG_IS_NEOX: u32 = 1 << 2;
const BATCH_PREP_FLAG_IS_BF16: u32 = 1 << 3;
const BATCH_PREP_FLAG_IS_GATED: u32 = 1 << 4;
const BATCH_PREP_MAX_HEAD_DIM: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GqaQkvPrepBatchParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    start_pos: u32,
    rows: u32,
    value_offset: u32,
    gate_offset: u32,
    flags: u32,
    q_eps: f32,
    k_eps: f32,
    attn_scaling: f32,
}

const BATCH_PREP_WG_SIZE: u32 = 128;
const ID_GQA_QKV_PREP_BATCH_F32: KernelId = KernelId::new("gqa_qkv_prep_batch_f32");

fn compile_qkv_prep_batch_f32(
    device: &dyn ComputeDevice,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let tpl = flm_ops::shader::gqa_qkv_prep::Params::builder()
        .workgroup_size(BATCH_PREP_WG_SIZE)
        .batched(true)
        .subgroup(false)
        .build()
        .template();
    let entry_point: &'static str = flm_ops::shader::gqa_qkv_prep::ENTRY_POINT.into();
    let spec = if device.supports_spirv()
        && let Some(spv) = flm_ops::embedded_spirv::lookup_embedded_for_template(
            flm_ops::shader::gqa_qkv_prep::NAME,
            entry_point,
            &tpl,
        ) {
        KernelSpec::from_spirv(
            ID_GQA_QKV_PREP_BATCH_F32,
            spv.words(),
            spv.bindings(),
            spv.workgroup_size(),
        )
        .with_entry_point(entry_point)
        .with_push_constant_size(spv.push_constant_size())
    } else {
        KernelSpec::new(ID_GQA_QKV_PREP_BATCH_F32, "")
            .with_entry_point(entry_point)
            .with_template(&tpl)
    };
    device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile gqa_qkv_prep_batch_f32: {e}")))
}

fn get_or_compile_qkv_prep_batch_f32_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || {
        compile_qkv_prep_batch_f32(device.as_ref())
    })
}

impl GqaAttention {
    /// Pre-compiles `gqa_qkv_prep_batch_f32` on `device` for batched GQA prefill.
    pub fn prewarm_qkv_prep_batch_f32(device: &Arc<dyn ComputeDevice>) {
        if device
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none()
            && let Err(err) = get_or_compile_qkv_prep_batch_f32_kernel(device)
        {
            tracing::warn!(error = %err, "failed to prewarm gqa_qkv_prep_batch_f32 kernel");
        }
    }

    /// Try to record fused multi-row QKV split + per-head `RMSNorm` + table `RoPE` + `F32`/`Bf16`
    /// KV-cache write in a single dispatch. Returns `Ok(false)` when the fallback path is needed.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if a dimension overflows `u32`, kernel compilation fails, or
    /// dispatch recording fails.
    pub fn try_record_qkv_prep_batch_f32(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        (qkv_cat, qg_buf): (&dyn Binding, &dyn Binding),
        bindings: &GqaBatchBindings<'_>,
        (start_pos, rows, gate_offset): (usize, usize, usize),
    ) -> flm_common::Result<bool> {
        let kernels = GqaRecordKernels::from_registry(registry, self.rope_style);
        let is_cpu = kernels
            .gqa_decode
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>();
        let rotary_dim = self.rotary_dim();
        let is_bf16 = bindings.precision == GqaKvPrecision::Bf16;
        if is_cpu
            || kernels.dtype != DType::F32
            || rows == 0
            || !matches!(
                bindings.precision,
                GqaKvPrecision::F32 | GqaKvPrecision::Bf16
            )
            || self.v_norm_eps.is_some()
            || self.head_dim == 0
            || self.head_dim > BATCH_PREP_MAX_HEAD_DIM
            || !self.head_dim.is_multiple_of(2)
            || rotary_dim > self.head_dim
            || !rotary_dim.is_multiple_of(2)
            || bindings.cache.kv_cache.offset_bytes() != 0
        {
            return Ok(false);
        }

        let to_u32 = |value: usize, what: &str| {
            u32::try_from(value)
                .map_err(|e| flm_common::Error::Config(format!("GQA batch prep {what}: {e}")))
        };
        let q_norm = head_norm("q_norm", self.q_norm.as_ref(), bindings.norm.q)?;
        let k_norm = head_norm("k_norm", self.k_norm.as_ref(), bindings.norm.k)?;
        let is_gated = bindings.gate.is_some();

        let mut flags = 0u32;
        if q_norm.is_some() {
            flags |= BATCH_PREP_FLAG_HAS_Q_NORM;
        }
        if k_norm.is_some() {
            flags |= BATCH_PREP_FLAG_HAS_K_NORM;
        }
        if self.rope_layout() == RopeLayout::NeoX {
            flags |= BATCH_PREP_FLAG_IS_NEOX;
        }
        if is_bf16 {
            flags |= BATCH_PREP_FLAG_IS_BF16;
        }
        if is_gated {
            flags |= BATCH_PREP_FLAG_IS_GATED;
        }

        let device = cmd.device();
        let prep_kernel = get_or_compile_qkv_prep_batch_f32_kernel(device)?;
        let inv_freq = self.device_inv_freqs.buffer_for(device, &self.inv_freqs)?;
        let inv_freq_ref: &dyn Binding = &inv_freq;
        let q_norm_binding: &dyn Binding = q_norm.map_or(inv_freq_ref, |(_, b)| b);
        let k_norm_binding: &dyn Binding = k_norm.map_or(inv_freq_ref, |(_, b)| b);

        let num_heads_u32 = to_u32(self.num_heads, "num_heads")?;
        let num_kv_heads_u32 = to_u32(self.num_kv_heads, "num_kv_heads")?;
        let rows_u32 = to_u32(rows, "rows")?;
        let prep_params = GqaQkvPrepBatchParams {
            num_heads: num_heads_u32,
            num_kv_heads: num_kv_heads_u32,
            head_dim: to_u32(self.head_dim, "head_dim")?,
            rotary_dim: to_u32(rotary_dim, "rotary_dim")?,
            start_pos: to_u32(start_pos, "start_pos")?,
            rows: rows_u32,
            value_offset: to_u32(bindings.value_offset, "value_offset")?,
            gate_offset: to_u32(gate_offset, "gate_offset")?,
            flags,
            q_eps: q_norm.map_or(0.0, |(eps, _)| eps),
            k_eps: k_norm.map_or(0.0, |(eps, _)| eps),
            attn_scaling: self.rope_attention_scaling(),
        };
        let total_wgs_x = num_heads_u32
            .saturating_add(num_kv_heads_u32)
            .saturating_add(1)
            .saturating_add(u32::from(is_gated));
        cmd.dispatch_with(
            prep_kernel.as_ref(),
            Dispatch::xy(total_wgs_x, rows_u32),
            &[
                qkv_cat,
                qg_buf,
                q_norm_binding,
                k_norm_binding,
                inv_freq_ref,
                bindings.cache.kv_cache,
            ],
            bytemuck::bytes_of(&prep_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;
        Ok(true)
    }
}
