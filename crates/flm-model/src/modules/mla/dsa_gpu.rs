//! GPU compilation, push constant parameters, and dispatch helpers for DSA Lightning Indexer (`L137.C.2`).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{Error, KvPrecision, Result};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, Dispatch, KernelSource, KernelSpec,
    TypedBuffer,
};

use super::dsa::{
    DSA_INDEX_SCORE_ENTRY, DSA_TOPK_SELECT_ENTRY, DSA_WORKGROUP_SIZE, DsaSpec, ID_DSA_INDEX_SCORE,
    ID_DSA_TOPK_SELECT, IndexerKvCache,
};
use crate::modules::ComputeResultExt;

/// Push constant parameters for `dsa_index_score.tmpl.wgsl` (`L137.C.2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DsaIndexScoreParams {
    /// Number of cached token positions (`seq_len`).
    pub seq_len: u32,
    /// Number of lightning indexer heads (`H_I`).
    pub index_n_heads: u32,
    /// Indexer head dimension (`d_I`).
    pub index_head_dim: u32,
    /// Non-zero when reading `k_idx_fp8_words` + `k_idx_scales`; `0` when reading `k_idx_f32`.
    pub use_fp8_cache: u32,
}

/// Push constant parameters for `dsa_topk_select.tmpl.wgsl` (`L137.C.2`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DsaTopkSelectParams {
    /// Number of cached token positions (`seq_len`).
    pub seq_len: u32,
    /// Top-$k$ budget (`index_topk`).
    pub index_topk: u32,
    /// Optional block granularity (`1` for token-level selection).
    pub block_granularity: u32,
    /// Alignment padding.
    pub pad0: u32,
}

/// Compile `crates/flm-ops/shaders/dsa_index_score.tmpl.wgsl` on `device` (`L137.C.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_dsa_index_score_kernel(
    device: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    let params = flm_ops::shader::dsa_index_score::Params::builder()
        .workgroup_size(DSA_WORKGROUP_SIZE)
        .build();
    let wgsl = params
        .expand()
        .map_err(|e| Error::Compute(format!("expand dsa_index_score failed: {e}")))?;
    device
        .compile(&KernelSpec {
            id: ID_DSA_INDEX_SCORE,
            entry_point: DSA_INDEX_SCORE_ENTRY,
            source: KernelSource::Wgsl {
                source: &wgsl,
                template: None,
            },
        })
        .map_err(|e| Error::Compute(format!("compile dsa_index_score failed: {e}")))
}

/// Compile `crates/flm-ops/shaders/dsa_topk_select.tmpl.wgsl` on `device` (`L137.C.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if template expansion or GPU pipeline compilation fails.
pub fn compile_dsa_topk_select_kernel(
    device: &dyn ComputeDevice,
) -> Result<Arc<dyn ComputeKernel>> {
    let params = flm_ops::shader::dsa_topk_select::Params::builder()
        .workgroup_size(DSA_WORKGROUP_SIZE)
        .subgroup(false)
        .build();
    let wgsl = params
        .expand()
        .map_err(|e| Error::Compute(format!("expand dsa_topk_select failed: {e}")))?;
    device
        .compile(&KernelSpec {
            id: ID_DSA_TOPK_SELECT,
            entry_point: DSA_TOPK_SELECT_ENTRY,
            source: KernelSource::Wgsl {
                source: &wgsl,
                template: None,
            },
        })
        .map_err(|e| Error::Compute(format!("compile dsa_topk_select failed: {e}")))
}

/// Record `dsa_index_score` dispatch into `cmd` (`L137.C.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if command recording fails.
pub fn record_dsa_index_score(
    cmd: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    bindings: [&dyn Binding; 6],
    params: DsaIndexScoreParams,
) -> Result<()> {
    let workgroups = params.seq_len.max(1).div_ceil(DSA_WORKGROUP_SIZE);
    cmd.dispatch_with(
        kernel,
        Dispatch::x(workgroups),
        &bindings,
        bytemuck::bytes_of(&params),
    )
    .compute()?;
    cmd.barrier_compute().compute()
}

/// Record `dsa_topk_select` dispatch into `cmd` (`L137.C.2`).
///
/// # Errors
/// Returns [`Error::Compute`] if command recording fails.
pub fn record_dsa_topk_select(
    cmd: &mut CommandStream,
    kernel: &dyn ComputeKernel,
    in_scores: &dyn Binding,
    out_positions: &dyn Binding,
    params: DsaTopkSelectParams,
) -> Result<()> {
    cmd.dispatch_with(
        kernel,
        Dispatch::x(1),
        &[in_scores, out_positions],
        bytemuck::bytes_of(&params),
    )
    .compute()?;
    cmd.barrier_compute().compute()
}

/// Execute `dsa_index_score.tmpl.wgsl` on `device` against `indexer_cache` (using `Fp8E4m3` or `F32`
/// storage according to `indexer_cache.precision`) and read back the `[seq_len]` scores (`L137.C.2`).
///
/// # Errors
/// Returns [`Error`] if buffer allocation, upload, dispatch, or readback fails.
pub fn dispatch_dsa_index_score_gpu(
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn ComputeKernel,
    spec: &DsaSpec,
    q_idx: &[f32],
    w_head: &[f32],
    indexer_cache: &IndexerKvCache,
) -> Result<Vec<f32>> {
    let seq_len = indexer_cache.len();
    if seq_len == 0 {
        return Ok(Vec::new());
    }
    let dev = device.as_ref();
    let q_buf = TypedBuffer::<f32>::storage_from(dev, q_idx).compute()?;
    let w_buf = TypedBuffer::<f32>::storage_from(dev, w_head).compute()?;

    let use_fp8 = indexer_cache.precision == KvPrecision::Fp8E4m3;
    let f32_host = if use_fp8 {
        vec![0.0_f32; 1]
    } else {
        indexer_cache.dequantize_all_f32()
    };
    let (fp8_words, fp8_scales) = if use_fp8 {
        indexer_cache.packed_fp8_words_and_scales()
    } else {
        (vec![0_u32; 1], vec![1.0_f32; 1])
    };

    let key_f32_buf = TypedBuffer::<f32>::storage_from(dev, &f32_host).compute()?;
    let key_packed_buf = TypedBuffer::<u32>::storage_from(dev, &fp8_words).compute()?;
    let k_scale_buf = TypedBuffer::<f32>::storage_from(dev, &fp8_scales).compute()?;
    let out_scores_buf = TypedBuffer::<f32>::storage(dev, seq_len).compute()?;

    let params = DsaIndexScoreParams {
        seq_len: u32::try_from(seq_len)
            .map_err(|e| Error::Compute(format!("seq_len overflow: {e}")))?,
        index_n_heads: spec.index_n_heads,
        index_head_dim: spec.index_head_dim,
        use_fp8_cache: u32::from(use_fp8),
    };

    let mut cmd = CommandStream::recording(Arc::clone(device)).compute()?;
    record_dsa_index_score(
        &mut cmd,
        kernel,
        [
            &q_buf,
            &w_buf,
            &key_f32_buf,
            &key_packed_buf,
            &k_scale_buf,
            &out_scores_buf,
        ],
        params,
    )?;
    cmd.submit_and_wait().compute()?;

    out_scores_buf.read().compute()
}

/// Execute `dsa_topk_select.tmpl.wgsl` on `device` over `scores` and read back the selected
/// `[min(seq_len, index_topk)]` `u32` positions (`L137.C.2`).
///
/// # Errors
/// Returns [`Error`] if buffer allocation, upload, dispatch, or readback fails.
pub fn dispatch_dsa_topk_select_gpu(
    device: &Arc<dyn ComputeDevice>,
    kernel: &dyn ComputeKernel,
    scores: &[f32],
    index_topk: u32,
) -> Result<Vec<u32>> {
    let seq_len = scores.len();
    let eff_k = (index_topk as usize).min(seq_len);
    if eff_k == 0 {
        return Ok(Vec::new());
    }
    let dev = device.as_ref();
    let scores_buf = TypedBuffer::<f32>::storage_from(dev, scores).compute()?;
    let out_pos_buf = TypedBuffer::<u32>::storage(dev, eff_k).compute()?;

    let params = DsaTopkSelectParams {
        seq_len: u32::try_from(seq_len)
            .map_err(|e| Error::Compute(format!("seq_len overflow: {e}")))?,
        index_topk,
        block_granularity: 1,
        pad0: 0,
    };

    let mut cmd = CommandStream::recording(Arc::clone(device)).compute()?;
    record_dsa_topk_select(&mut cmd, kernel, &scores_buf, &out_pos_buf, params)?;
    cmd.submit_and_wait().compute()?;

    out_pos_buf.read().compute()
}
