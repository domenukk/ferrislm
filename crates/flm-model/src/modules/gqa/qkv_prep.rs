//! Fused single-token Q/K `RMSNorm` + table `RoPE` + `F32`/`Bf16` KV-cache write kernel for GQA decode.

use std::sync::Arc;

use flm_common::DType;
use flm_ops::kernels::rope::RopeLayout;
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec, PerDevice,
};

use super::{
    GqaAttention,
    cache::GqaKvPrecision,
    record::{GqaRecordBindings, GqaRecordKernels, GqaRecordParams, head_norm},
};
use crate::modules::{
    ComputeResultExt,
    device_kernel_cache::{CachedKernel, get_or_compile_per_device},
};

const QKV_PREP_FLAG_HAS_Q_NORM: u32 = 1 << 0;
const QKV_PREP_FLAG_HAS_K_NORM: u32 = 1 << 1;
const QKV_PREP_FLAG_IS_NEOX: u32 = 1 << 2;
const QKV_PREP_FLAG_IS_BF16: u32 = 1 << 3;
const QKV_PREP_MAX_HEAD_DIM: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GqaQkvPrepParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    k_cache_offset: u32,
    v_cache_offset: u32,
    flags: u32,
    q_eps: f32,
    k_eps: f32,
    attn_scaling: f32,
    _pad: u32,
}

const QKV_PREP_WG_SIZE: u32 = 128;
const ID_GQA_QKV_PREP_F32: KernelId = KernelId::new("gqa_qkv_prep_f32");

fn compile_qkv_prep_f32(device: &dyn ComputeDevice) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    let sg = &device.caps().subgroup;
    let subgroup = sg.supports_basic && sg.supports_arithmetic;
    let tpl = flm_ops::shader::gqa_qkv_prep::Params::builder()
        .workgroup_size(QKV_PREP_WG_SIZE)
        .batched(false)
        .subgroup(subgroup)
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
            ID_GQA_QKV_PREP_F32,
            spv.words(),
            spv.bindings(),
            spv.workgroup_size(),
        )
        .with_entry_point(entry_point)
        .with_push_constant_size(spv.push_constant_size())
    } else {
        KernelSpec::new(ID_GQA_QKV_PREP_F32, "")
            .with_entry_point(entry_point)
            .with_template(&tpl)
    };
    device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile gqa_qkv_prep_f32: {e}")))
}

fn get_or_compile_qkv_prep_f32_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: PerDevice<CachedKernel> = PerDevice::new();
    get_or_compile_per_device(&CACHE, device, || compile_qkv_prep_f32(device.as_ref()))
}

impl GqaAttention {
    /// Pre-compiles `gqa_qkv_prep_f32` on `device` so decode incurs zero lazy compilation.
    pub fn prewarm_qkv_prep_f32(device: &Arc<dyn ComputeDevice>) {
        if device
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_none()
        {
            if let Err(err) = get_or_compile_qkv_prep_f32_kernel(device) {
                tracing::warn!(error = %err, "failed to prewarm gqa_qkv_prep_f32 kernel");
            }
            Self::prewarm_qkv_prep_batch_f32(device);
        }
    }
    /// Try to record fused single-token Q/K norm + table `RoPE` + `F32` KV-cache write in a single
    /// dispatch. Returns `Ok(false)` without recording anything when the fallback path is required.
    pub(super) fn try_record_qkv_prep_f32(
        &self,
        cmd: &mut CommandStream,
        kernels: &GqaRecordKernels<'_>,
        bindings: &GqaRecordBindings<'_>,
        params: GqaRecordParams,
        precision: GqaKvPrecision,
    ) -> flm_common::Result<bool> {
        let is_cpu = kernels
            .gqa_decode
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>();
        let rotary_dim = self.rotary_dim();
        let is_bf16 = precision == GqaKvPrecision::Bf16;
        if is_cpu
            || kernels.dtype != DType::F32
            || !matches!(precision, GqaKvPrecision::F32 | GqaKvPrecision::Bf16)
            || self.v_norm_eps.is_some()
            || self.head_dim == 0
            || self.head_dim > QKV_PREP_MAX_HEAD_DIM
            || !self.head_dim.is_multiple_of(2)
            || rotary_dim > self.head_dim
            || !rotary_dim.is_multiple_of(2)
        {
            return Ok(false);
        }

        let kv_buf_ptr = std::ptr::from_ref(bindings.cache.kv_cache.buffer()).cast::<()>();
        if std::ptr::from_ref(bindings.cache.k_slice.buffer()).cast::<()>() != kv_buf_ptr
            || std::ptr::from_ref(bindings.cache.v_slice.buffer()).cast::<()>() != kv_buf_ptr
            || bindings.cache.kv_cache.offset_bytes() != 0
            || !bindings.cache.k_slice.offset_bytes().is_multiple_of(4)
            || !bindings.cache.v_slice.offset_bytes().is_multiple_of(4)
        {
            return Ok(false);
        }

        let to_u32 = |value: usize, what: &str| {
            u32::try_from(value)
                .map_err(|e| flm_common::Error::Config(format!("GQA {what} overflow: {e}")))
        };
        let kv_dim = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| flm_common::Error::Config("GQA kv_dim overflow".to_owned()))?;
        let words_per_token = if is_bf16 { kv_dim >> 1 } else { kv_dim };
        let slot = if params.max_seq_len > 0 {
            params.pos % params.max_seq_len
        } else {
            params.pos
        };
        let slot_words = slot
            .checked_mul(words_per_token)
            .ok_or_else(|| flm_common::Error::Config("GQA slot word offset overflow".to_owned()))?;
        let k_base_words = usize::try_from(bindings.cache.k_slice.offset_bytes() >> 2)
            .map_err(|e| flm_common::Error::Config(format!("GQA k_slice offset overflow: {e}")))?;
        let v_base_words = usize::try_from(bindings.cache.v_slice.offset_bytes() >> 2)
            .map_err(|e| flm_common::Error::Config(format!("GQA v_slice offset overflow: {e}")))?;
        let k_offset = k_base_words
            .checked_add(slot_words)
            .ok_or_else(|| flm_common::Error::Config("GQA key cache offset overflow".to_owned()))?;
        let v_offset = v_base_words.checked_add(slot_words).ok_or_else(|| {
            flm_common::Error::Config("GQA value cache offset overflow".to_owned())
        })?;

        let q_norm = head_norm("q_norm", self.q_norm.as_ref(), bindings.norm.q)?;
        let k_norm = head_norm("k_norm", self.k_norm.as_ref(), bindings.norm.k)?;

        let mut flags = 0u32;
        if q_norm.is_some() {
            flags |= QKV_PREP_FLAG_HAS_Q_NORM;
        }
        if k_norm.is_some() {
            flags |= QKV_PREP_FLAG_HAS_K_NORM;
        }
        if self.rope_layout() == RopeLayout::NeoX {
            flags |= QKV_PREP_FLAG_IS_NEOX;
        }
        if is_bf16 {
            flags |= QKV_PREP_FLAG_IS_BF16;
        }

        let device = cmd.device();
        let prep_kernel = get_or_compile_qkv_prep_f32_kernel(device)?;
        let inv_freq = self.device_inv_freqs.buffer_for(device, &self.inv_freqs)?;
        let inv_freq_ref: &dyn Binding = &inv_freq;
        let q_norm_binding: &dyn Binding = q_norm.map_or(inv_freq_ref, |(_, b)| b);
        let k_norm_binding: &dyn Binding = k_norm.map_or(inv_freq_ref, |(_, b)| b);

        let num_heads_u32 = to_u32(self.num_heads, "num_heads")?;
        let num_kv_heads_u32 = to_u32(self.num_kv_heads, "num_kv_heads")?;
        let prep_params = GqaQkvPrepParams {
            num_heads: num_heads_u32,
            num_kv_heads: num_kv_heads_u32,
            head_dim: to_u32(self.head_dim, "head_dim")?,
            rotary_dim: to_u32(rotary_dim, "rotary_dim")?,
            pos: to_u32(params.pos, "pos")?,
            k_cache_offset: to_u32(k_offset, "k_cache_offset")?,
            v_cache_offset: to_u32(v_offset, "v_cache_offset")?,
            flags,
            q_eps: q_norm.map_or(0.0, |(eps, _)| eps),
            k_eps: k_norm.map_or(0.0, |(eps, _)| eps),
            attn_scaling: self.rope_attention_scaling(),
            _pad: 0,
        };
        let total_wgs = num_heads_u32
            .saturating_add(num_kv_heads_u32)
            .saturating_add(1);
        cmd.dispatch_with(
            prep_kernel.as_ref(),
            Dispatch::x(total_wgs),
            &[
                bindings.scratch.q,
                bindings.scratch.k,
                bindings.scratch.v,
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
