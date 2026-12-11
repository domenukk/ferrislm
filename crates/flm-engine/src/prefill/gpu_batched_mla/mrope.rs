//! 1D Rotary and 3D `M-RoPE` kernel caching and MLA KV-cache append recording (`L180.E`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_ops::kernels::rope::RopeParams;
use gpu_compute::{
    BindingSlice, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelId, Stage,
};

use super::{MlaBatchScratch, MlaLayerRefs, dim_u32};
use crate::{
    decode::helpers::map_compute_error,
    prefill::gpu_batched_mlp::{GpuChunkExecEnv, PrefillChunkPositions},
};

const MROPE_WORKGROUP_SIZE: u32 = 64;
const ROPE_MODE_MROPE: u32 = 1;
const COORDS_PER_MROPE_ROW: usize = 3;
const DEFAULT_MROPE_THETA: f32 = 10_000.0;
const ID_MLA_MROPE_INTERLEAVED: KernelId = KernelId::new("mla_mrope_interleaved");
const ENTRY_ROPE_INTERLEAVED: &str = "rope_interleaved_kernel";
const ENTRY_ROPE_NEOX: &str = "rope_neox_kernel";

pub(crate) fn get_or_compile_mrope_rotary_kernel(
    device: &Arc<dyn ComputeDevice>,
    is_neox: bool,
    rotary_dim: u32,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    type Entry = (
        usize,
        bool,
        u32,
        Weak<dyn ComputeDevice>,
        Arc<dyn ComputeKernel>,
    );
    static CACHE: OnceLock<Mutex<Vec<Entry>>> = OnceLock::new();
    let dev_ptr = Arc::as_ptr(device).cast::<()>().addr();
    let target_weak = Arc::downgrade(device);
    let mutex = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    {
        let mut guard = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.retain(|(_, _, _, w, _)| w.strong_count() > 0);
        if let Some((_, _, _, _, k)) = guard.iter().find(|(p, nx, rd, w, _)| {
            *p == dev_ptr && *nx == is_neox && *rd == rotary_dim && w.ptr_eq(&target_weak)
        }) {
            return Ok(Arc::clone(k));
        }
    }
    let entry_point = if is_neox {
        ENTRY_ROPE_NEOX
    } else {
        ENTRY_ROPE_INTERLEAVED
    };
    let tpl = flm_ops::shader::rope::Params::builder()
        .scalar(flm_ops::shader::Scalar::F32)
        .workgroup_size(MROPE_WORKGROUP_SIZE)
        .rope_theta(DEFAULT_MROPE_THETA)
        .rotary_dim(rotary_dim.max(2))
        .rope_mode(ROPE_MODE_MROPE)
        .custom_freqs(false)
        .build()
        .template();
    let spec = flm_ops::embedded_spirv::resolve_kernel_spec(
        device.as_ref(),
        ID_MLA_MROPE_INTERLEAVED,
        entry_point,
        Some(&tpl),
        None,
    );
    let compiled = device
        .compile(&spec)
        .map_err(|e| flm_common::Error::Compute(format!("compile M-RoPE {entry_point}: {e}")))?;
    let mut guard = mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.retain(|(_, _, _, w, _)| w.strong_count() > 0);
    guard.push((
        dev_ptr,
        is_neox,
        rotary_dim,
        target_weak,
        Arc::clone(&compiled),
    ));
    drop(guard);
    Ok(compiled)
}

pub(super) fn record_mla_rope_and_cache_append(
    cmd: &mut CommandStream,
    env: &GpuChunkExecEnv<'_>,
    block: &MlaBatchScratch,
    refs: &MlaLayerRefs<'_>,
    (q_full, k_pe): (&BindingSlice<'_>, &BindingSlice<'_>),
    (start, past_len, rows): (usize, usize, usize),
) -> flm_common::Result<()> {
    let model = env.model;
    let kernels = env.gpu.kernels.as_ref();
    let mla = refs.mla;
    let map = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
    let rows_u32 = dim_u32(rows, "rows")?;
    let past_len_u32 = dim_u32(past_len, "past_len")?;
    let rope_dim_u32 = dim_u32(mla.qk_rope_head_dim, "qk_rope_head_dim")?;
    let heads_u32 = dim_u32(mla.num_heads, "num_heads")?;
    let qk_head_dim_u32 = dim_u32(mla.qk_head_dim, "qk_head_dim")?;
    let theta_f32 =
        flm_common::sampling::f64_to_f32_lossy(mla.rope_theta.max(0.0), DEFAULT_MROPE_THETA);

    match env.chunk_positions {
        PrefillChunkPositions::MRope {
            coords_buf,
            sub_block_rows,
            sub_block_stride_u32,
            sections,
        } => {
            let sub_idx = start.checked_div(sub_block_rows.max(1)).ok_or_else(|| {
                flm_common::Error::InvalidShape("MLA M-RoPE invalid sub_block_rows".to_owned())
            })?;
            let elem_offset = sub_idx.saturating_mul(sub_block_stride_u32);
            let coords_len = rows.saturating_mul(COORDS_PER_MROPE_ROW);
            let coords_view =
                BindingSlice::elements(coords_buf, elem_offset, coords_len).map_err(map)?;
            let mrope_k = get_or_compile_mrope_rotary_kernel(&model.context, false, rope_dim_u32)?;
            let k_params = RopeParams::mrope(rows_u32, 1, rope_dim_u32, 0, theta_f32, sections);
            cmd.dispatch_with(
                mrope_k.as_ref(),
                Dispatch::new(rows_u32, 1, 1),
                &[k_pe, &coords_view],
                bytemuck::bytes_of(&k_params),
            )
            .map_err(map)?;
            let q_params =
                RopeParams::mrope(rows_u32, heads_u32, qk_head_dim_u32, 0, theta_f32, sections);
            cmd.dispatch_with(
                mrope_k.as_ref(),
                Dispatch::new(rows_u32, heads_u32, 1),
                &[q_full, &coords_view],
                bytemuck::bytes_of(&q_params),
            )
            .map_err(map)?;
        }
        PrefillChunkPositions::Linear => {
            let mut k_rope = RopeParams::linear(rows_u32, 1, rope_dim_u32, past_len_u32, theta_f32);
            k_rope.mrope_section_0 = rope_dim_u32;
            cmd.dispatch_with(
                kernels.rope_interleaved.as_ref(),
                Dispatch::new(rows_u32, 1, 1),
                &[k_pe],
                bytemuck::bytes_of(&k_rope),
            )
            .map_err(map)?;

            let mut q_rope = RopeParams::linear(
                rows_u32,
                heads_u32,
                qk_head_dim_u32,
                past_len_u32,
                theta_f32,
            );
            q_rope.mrope_section_0 = rope_dim_u32;
            cmd.dispatch_with(
                kernels.rope_interleaved.as_ref(),
                Dispatch::new(rows_u32, heads_u32, 1),
                &[q_full],
                bytemuck::bytes_of(&q_rope),
            )
            .map_err(map)?;
        }
    }

    let u64_bytes = |elems: usize| {
        u64::try_from(elems.saturating_mul(size_of::<f32>()))
            .map_err(|e| flm_common::Error::InvalidShape(format!("MLA cache byte offset: {e}")))
    };
    let kv_rank = mla.kv_a_layernorm.dim;
    let rope_dim = mla.qk_rope_head_dim;
    let latent_bytes = u64_bytes(kv_rank)?;
    let rope_bytes = u64_bytes(rope_dim)?;
    let cache_row_bytes = u64_bytes(kv_rank + rope_dim)?;

    cmd.barrier(Stage::Compute, Stage::Transfer).map_err(map)?;
    for r in 0..rows {
        let r_u64 = u64::try_from(r)
            .map_err(|e| flm_common::Error::InvalidShape(format!("MLA row index: {e}")))?;
        let dst_pos_u64 = u64::try_from(past_len + r)
            .map_err(|e| flm_common::Error::InvalidShape(format!("MLA cache pos: {e}")))?;
        let dst_row_bytes = dst_pos_u64 * cache_row_bytes;
        cmd.copy_buffer_offsets(
            &block.kv_latent_normed,
            r_u64 * latent_bytes,
            refs.kv_cache,
            dst_row_bytes,
            latent_bytes,
        )
        .map_err(map)?;
        cmd.copy_buffer_offsets(
            &block.k_pe,
            r_u64 * rope_bytes,
            refs.kv_cache,
            dst_row_bytes + latent_bytes,
            rope_bytes,
        )
        .map_err(map)?;
    }
    cmd.barrier(Stage::Transfer, Stage::Compute).map_err(map)
}
