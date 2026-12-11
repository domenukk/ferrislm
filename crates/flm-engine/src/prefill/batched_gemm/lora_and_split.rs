//! Batched `LoRA` delta recording and concatenated projection deinterleaving (`KDA` / `GQA`)
//! split out of [`super`] to keep every module compact.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock, Weak},
};

use flm_model::{
    model::{Model, graph_weights::DeviceLoraWeights},
    modules::LoraDelta,
};
use flm_ops::{
    kernels::gemm_f32::{GEMM_F32_TILE_M, GEMM_F32_TILE_N, GemmF32Params, GemmLayout},
    registry::KernelRegistry,
};
use gpu_compute::{
    Binding, BindingSlice, CommandStream, ComputeDevice, ComputeKernel, DeviceError, Dispatch,
    KernelId, KernelSpec, TypedBuffer,
};

use super::{GEMM_UNIT_SCALE, GEMM_ZERO_SCALE, min_storage_offset_alignment_bytes};
use crate::decode::helpers::map_compute_error;

const SPLIT_PROJ_WG_SIZE: u32 = 256;
const SPLIT_KIND_KDA: u8 = 0;
const SPLIT_KIND_GQA: u8 = 1;
const ID_SPLIT_KDA_IN_PROJ_F32: KernelId = KernelId::new("split_kda_in_proj_f32");
const ID_SPLIT_GQA_QKV_F32: KernelId = KernelId::new("split_gqa_qkv_f32");
const ERR_LORA_BATCH_ROWS: &str = "LoRA batch rows";
const ERR_SPLIT_CACHE_POISONED: &str = "split kernel cache poisoned";
const ERR_COMPILE_SPLIT: &str = "compile";
const ERR_SPLIT_KDA_DIM: &str = "split KDA dim";
const ERR_SPLIT_GQA_DIM: &str = "split GQA dim";

/// Maximum bottleneck rank across optional `LoRA` adapters (`0` when all are `None`).
#[must_use]
pub(crate) fn max_lora_rank<const N: usize>(loras: [&Option<LoraDelta>; N]) -> usize {
    loras
        .into_iter()
        .flatten()
        .map(|l| l.rank)
        .fold(0, usize::max)
}

/// Record `output[m, n] += scale * (input[m, k] · A[r, k]ᵀ) · B[n, r]ᵀ`.
pub(crate) fn record_batched_lora_delta(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    lora: &DeviceLoraWeights,
    (input, lora_mid_buf, output): (&dyn Binding, &TypedBuffer<f32>, &dyn Binding),
    rows: usize,
) -> flm_common::Result<()> {
    let map = |e: DeviceError| map_compute_error(model, &e);
    let m = u32::try_from(rows)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_LORA_BATCH_ROWS}: {e}")))?;
    let mid = BindingSlice::elements(lora_mid_buf, 0, rows.saturating_mul(lora.rank as usize))
        .map_err(map)?;
    let down = GemmF32Params {
        m,
        n: lora.rank,
        k: lora.in_features,
        layout_mode: GemmLayout::NT.as_u32(),
        alpha: GEMM_UNIT_SCALE,
        beta: GEMM_ZERO_SCALE,
    };
    cmd.dispatch_with(
        kernels.gemm_f32.as_ref(),
        Dispatch::xy(
            lora.rank.div_ceil(GEMM_F32_TILE_N),
            m.div_ceil(GEMM_F32_TILE_M),
        ),
        &[input, lora.lora_a.as_ref(), &mid],
        bytemuck::bytes_of(&down),
    )
    .map_err(map)?;
    cmd.barrier_compute().map_err(map)?;

    let up = GemmF32Params {
        m,
        n: lora.out_features,
        k: lora.rank,
        layout_mode: GemmLayout::NT.as_u32(),
        alpha: lora.scale,
        beta: GEMM_UNIT_SCALE,
    };
    cmd.dispatch_with(
        kernels.gemm_f32.as_ref(),
        Dispatch::xy(
            lora.out_features.div_ceil(GEMM_F32_TILE_N),
            m.div_ceil(GEMM_F32_TILE_M),
        ),
        &[&mid, &lora.lora_b, output],
        bytemuck::bytes_of(&up),
    )
    .map_err(map)?;
    cmd.barrier_compute().map_err(map)
}

/// Computes the storage-offset-aligned element stride per concurrent `LoRA` slot inside a shared
/// `lora_mid` scratch buffer (`L188.D`).
#[must_use]
pub(crate) fn aligned_lora_slot_stride(
    device: &dyn ComputeDevice,
    max_rows: usize,
    max_rank: usize,
) -> usize {
    let min_align = min_storage_offset_alignment_bytes(device);
    let align_f32 = min_align.div_ceil(size_of::<f32>()).max(1);
    max_rows
        .saturating_mul(max_rank)
        .max(1)
        .next_multiple_of(align_f32)
}

/// Records a group of independent `LoRA` deltas sharing the same `input` concurrently in two
/// coarse waves (`all lora_a down` -> 1 barrier -> `all lora_b up` -> 1 barrier) instead of
/// `2 * count` serialized barriers (`L188.D`).
pub(crate) fn record_batched_lora_group(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    input: &dyn Binding,
    (lora_mid_buf, slot_stride): (&TypedBuffer<f32>, usize),
    items: &[(&Option<DeviceLoraWeights>, &dyn Binding)],
    rows: usize,
) -> flm_common::Result<()> {
    let map = |e: DeviceError| map_compute_error(model, &e);
    let m = u32::try_from(rows)
        .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_LORA_BATCH_ROWS}: {e}")))?;
    let mut active_count = 0usize;
    for (slot_idx, &(opt_lora, _)) in items.iter().enumerate() {
        let Some(lora) = opt_lora else {
            continue;
        };
        let offset = slot_idx.saturating_mul(slot_stride);
        let len = rows.saturating_mul(lora.rank as usize);
        let mid = BindingSlice::elements(lora_mid_buf, offset, len).map_err(map)?;
        let down = GemmF32Params {
            m,
            n: lora.rank,
            k: lora.in_features,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: GEMM_UNIT_SCALE,
            beta: GEMM_ZERO_SCALE,
        };
        cmd.dispatch_with(
            kernels.gemm_f32.as_ref(),
            Dispatch::xy(
                lora.rank.div_ceil(GEMM_F32_TILE_N),
                m.div_ceil(GEMM_F32_TILE_M),
            ),
            &[input, lora.lora_a.as_ref(), &mid],
            bytemuck::bytes_of(&down),
        )
        .map_err(map)?;
        active_count = active_count.saturating_add(1);
    }
    if active_count == 0 {
        return Ok(());
    }
    cmd.barrier_compute().map_err(map)?;

    for (slot_idx, &(opt_lora, output)) in items.iter().enumerate() {
        let Some(lora) = opt_lora else {
            continue;
        };
        let offset = slot_idx.saturating_mul(slot_stride);
        let len = rows.saturating_mul(lora.rank as usize);
        let mid = BindingSlice::elements(lora_mid_buf, offset, len).map_err(map)?;
        let up = GemmF32Params {
            m,
            n: lora.out_features,
            k: lora.rank,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: lora.scale,
            beta: GEMM_UNIT_SCALE,
        };
        cmd.dispatch_with(
            kernels.gemm_f32.as_ref(),
            Dispatch::xy(
                lora.out_features.div_ceil(GEMM_F32_TILE_N),
                m.div_ceil(GEMM_F32_TILE_M),
            ),
            &[&mid, &lora.lora_b, output],
            bytemuck::bytes_of(&up),
        )
        .map_err(map)?;
    }
    cmd.barrier_compute().map_err(map)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SplitKdaInProjParams {
    rows: u32,
    proj: u32,
    heads: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SplitGqaQkvParams {
    rows: u32,
    q_dim: u32,
    q_out: u32,
    kv_dim: u32,
    gate_offset: u32,
    gated: u32,
}

type SplitKernelCacheEntry = (Weak<dyn ComputeDevice>, Weak<dyn ComputeKernel>);
type SplitKernelCache = HashMap<(usize, u8), SplitKernelCacheEntry>;

fn get_or_compile_split_kernel(
    device: &Arc<dyn ComputeDevice>,
    kind: u8,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<SplitKernelCache>> = OnceLock::new();
    let device_key = Arc::as_ptr(device).cast::<()>() as usize;
    let map_mutex = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map_mutex
        .lock()
        .map_err(|err| flm_common::Error::Compute(format!("{ERR_SPLIT_CACHE_POISONED}: {err}")))?;
    guard.retain(|_, (dev_w, kern_w)| dev_w.strong_count() > 0 && kern_w.strong_count() > 0);
    if let Some((dev_w, kern_w)) = guard.get(&(device_key, kind))
        && dev_w.upgrade().is_some_and(|d| Arc::ptr_eq(&d, device))
        && let Some(existing) = kern_w.upgrade()
    {
        return Ok(existing);
    }
    let is_gqa = kind != SPLIT_KIND_KDA;
    let id = if is_gqa {
        ID_SPLIT_GQA_QKV_F32
    } else {
        ID_SPLIT_KDA_IN_PROJ_F32
    };
    let tpl = flm_ops::shader::split_proj_f32::Params::builder()
        .workgroup_size(SPLIT_PROJ_WG_SIZE)
        .is_gqa(is_gqa)
        .build()
        .template();
    let entry_point: &'static str = flm_ops::shader::split_proj_f32::ENTRY_POINT.into();
    let spec = if device.supports_spirv()
        && let Some(spv) = flm_ops::embedded_spirv::lookup_embedded_for_template(
            flm_ops::shader::split_proj_f32::NAME,
            entry_point,
            &tpl,
        ) {
        KernelSpec::from_spirv(id, spv.words(), spv.bindings(), spv.workgroup_size())
            .with_entry_point(entry_point)
            .with_push_constant_size(spv.push_constant_size())
    } else {
        KernelSpec::new(id, "")
            .with_entry_point(entry_point)
            .with_template(&tpl)
    };
    let compiled = device.compile(&spec).map_err(|e| {
        flm_common::Error::Compute(format!("{ERR_COMPILE_SPLIT} {}: {e}", id.as_str()))
    })?;
    guard.insert(
        (device_key, kind),
        (Arc::downgrade(device), Arc::downgrade(&compiled)),
    );
    drop(guard);
    Ok(compiled)
}

/// Pre-compiles both `split_kda_in_proj_f32` and `split_gqa_qkv_f32` kernels on `device`.
pub(crate) fn prewarm_split_kernels(device: &Arc<dyn ComputeDevice>) {
    for kind in [SPLIT_KIND_KDA, SPLIT_KIND_GQA] {
        if let Err(err) = get_or_compile_split_kernel(device, kind) {
            tracing::debug!(error = %err, kind, "split projection kernel prewarm skipped");
        }
    }
}

/// Deinterleaves `[rows, 5 * proj + heads]` concatenated KDA `in_proj` GEMM output.
pub(crate) fn record_split_kda_in_proj(
    cmd: &mut CommandStream,
    model: &Model,
    src: &dyn Binding,
    dsts: [&dyn Binding; 6],
    (rows, proj, heads, compact_f): (usize, usize, usize, bool),
) -> flm_common::Result<()> {
    let dim = |v: usize| {
        u32::try_from(v)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_SPLIT_KDA_DIM}: {e}")))
    };
    let rows_u32 = dim(rows)?;
    let proj_u32 = dim(proj)?;
    let heads_u32 = dim(heads)?;
    let total = rows_u32.saturating_mul(proj_u32.saturating_mul(5).saturating_add(heads_u32));
    let kernel = get_or_compile_split_kernel(cmd.device(), SPLIT_KIND_KDA)?;
    let params = SplitKdaInProjParams {
        rows: rows_u32,
        proj: proj_u32,
        heads: heads_u32,
        _pad: u32::from(compact_f),
    };
    let [q_dst, k_dst, v_dst, f_dst, g_dst, b_dst] = dsts;
    cmd.dispatch_with(
        kernel.as_ref(),
        Dispatch::x(total.div_ceil(SPLIT_PROJ_WG_SIZE)),
        &[src, q_dst, k_dst, v_dst, f_dst, g_dst, b_dst],
        bytemuck::bytes_of(&params),
    )
    .map_err(|e| map_compute_error(model, &e))
}

/// Deinterleaves `[rows, q_out + 2 * kv_dim]` concatenated GQA `qkv` GEMM output.
pub(crate) fn record_split_gqa_qkv(
    cmd: &mut CommandStream,
    model: &Model,
    src: &dyn Binding,
    (qg, k_out, v_out): (&dyn Binding, &dyn Binding, &dyn Binding),
    (rows, q_dim, kv_dim, gate_offset, gated): (usize, usize, usize, usize, bool),
) -> flm_common::Result<()> {
    let dim = |v: usize| {
        u32::try_from(v)
            .map_err(|e| flm_common::Error::InvalidShape(format!("{ERR_SPLIT_GQA_DIM}: {e}")))
    };
    let rows_u32 = dim(rows)?;
    let q_dim_u32 = dim(q_dim)?;
    let q_out_u32 = if gated {
        q_dim_u32.saturating_mul(2)
    } else {
        q_dim_u32
    };
    let kv_dim_u32 = dim(kv_dim)?;
    let total = rows_u32.saturating_mul(q_out_u32.saturating_add(kv_dim_u32.saturating_mul(2)));
    let kernel = get_or_compile_split_kernel(cmd.device(), SPLIT_KIND_GQA)?;
    let params = SplitGqaQkvParams {
        rows: rows_u32,
        q_dim: q_dim_u32,
        q_out: q_out_u32,
        kv_dim: kv_dim_u32,
        gate_offset: dim(gate_offset)?,
        gated: u32::from(gated),
    };
    cmd.dispatch_with(
        kernel.as_ref(),
        Dispatch::x(total.div_ceil(SPLIT_PROJ_WG_SIZE)),
        &[src, qg, k_out, v_out],
        bytemuck::bytes_of(&params),
    )
    .map_err(|e| map_compute_error(model, &e))
}
