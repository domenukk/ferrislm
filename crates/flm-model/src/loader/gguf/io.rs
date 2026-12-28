//! GGUF tensor validation, memory advice, and linear/norm loading helpers (`L144.A.1`, `L207.C`).

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{Error, NormKind, Result};

use super::{
    DEFAULT_NORM_EPS, DevCtx, ERR_MISSING_SHARD_HINT, ERR_MISSING_TENSOR, ERR_UNSUPPORTED_BLOCK,
    GGUF_EXT, GT, LOG_EPS_CONV, LOG_MMPROJ_IO, MMPROJ_EXACT, MMPROJ_PFX, Shape2, Store,
};
use crate::{
    QuantLinear, RmsNorm,
    modules::linear::{
        GgufGpuUploadMode, GgufStoreSubslice, RepackedTiles, decode_gguf_floats,
        is_bonsai_ternary_type,
    },
};

/// Returns `true` if `ggml_type` can be executed (`L144.A.1`, `L207.C`), either by a kernel or after a
/// lossless transcode at load ([`flm_quant::GgufTranscode`]).
#[must_use]
pub const fn is_supported_gguf_block_type(ggml_type: GT) -> bool {
    matches!(
        ggml_type,
        GT::F32 | GT::F16 | GT::BF16 | GT::Q4_0 | GT::Q4_1
    ) || matches!(
        ggml_type,
        GT::Q5_0 | GT::Q5_1 | GT::Q8_0 | GT::Q2K | GT::Q3K | GT::Q4K
    ) || matches!(
        ggml_type,
        GT::Q5K | GT::Q6K | GT::Iq4Nl | GT::Iq4Xs | GT::Mxfp4
    ) || matches!(ggml_type, GT::Q1_0 | GT::Q2_0 | GT::Pq2_0 | GT::Ptq1_0)
        || flm_quant::GgufTranscode::for_type(ggml_type).is_some()
}

pub(super) fn check_gguf_type(name: &str, gt: GT) -> Result<()> {
    is_supported_gguf_block_type(gt)
        .then_some(())
        .ok_or_else(|| Error::Tensor(format!("GGUF '{name}' ({gt:?}) {ERR_UNSUPPORTED_BLOCK}")))
}

/// Validates that all tensors in `store` have compute kernels available (`L144.A.1`).
///
/// # Errors
/// Returns [`Error::Tensor`] naming the first unsupported tensor and its type if kernels are absent.
pub fn validate_gguf_tensor_types(store: &Store) -> Result<()> {
    store
        .tensors()
        .values()
        .try_for_each(|d| check_gguf_type(&d.name, d.ggml_type))
}

/// Searches the parent directory of `model_path` for a sibling multimodal projector (`mmproj-*.gguf` or `mmproj.gguf`, `L145.C.1`).
#[must_use]
pub fn discover_sibling_mmproj(model_path: &Path) -> Option<PathBuf> {
    let dir = match model_path.is_file().then(|| model_path.parent()).flatten() {
        Some(parent) => parent,
        None => model_path,
    };
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(err) => {
            tracing::debug!(error = %err, "{LOG_MMPROJ_IO}");
            return None;
        }
    };
    let ok_nm = |n: &str| n.starts_with(MMPROJ_PFX) || n.eq_ignore_ascii_case(MMPROJ_EXACT);
    for entry in entries {
        let p = match entry {
            Ok(e) => e.path(),
            Err(e) => {
                tracing::debug!(error = %e, "{LOG_MMPROJ_IO}");
                continue;
            }
        };
        if p.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(GGUF_EXT))
            && p.file_name().and_then(|n| n.to_str()).is_some_and(ok_nm)
        {
            return Some(p);
        }
    }
    None
}

pub(super) fn f64_eps_to_f32(eps: f64) -> f32 {
    if !eps.is_finite() || eps <= 0.0 {
        return DEFAULT_NORM_EPS;
    }
    match eps.to_string().parse::<f32>() {
        Ok(v) if v.is_finite() && v > 0.0 => v,
        Ok(_) => DEFAULT_NORM_EPS,
        Err(err) => {
            tracing::warn!(error = %err, eps, "{LOG_EPS_CONV}");
            DEFAULT_NORM_EPS
        }
    }
}

pub(super) fn missing_gguf_tensor(name: &str) -> Error {
    Error::Tensor(format!(
        "{ERR_MISSING_TENSOR} '{name}' ({ERR_MISSING_SHARD_HINT})"
    ))
}

pub(super) fn req_desc<'a>(
    store: &'a Store,
    name: &str,
) -> Result<&'a flm_safetensors::GgufTensorDesc> {
    store
        .tensors()
        .get(name)
        .ok_or_else(|| missing_gguf_tensor(name))
}

pub(super) fn req_bytes<'a>(store: &'a Store, name: &str) -> Result<(GT, &'a [u8])> {
    let d = req_desc(store, name)?;
    check_gguf_type(name, d.ggml_type)?;
    Ok((d.ggml_type, store.tensor_bytes(name)?))
}

pub(super) fn load_float_vec(
    store: &Store,
    name: &str,
    len: usize,
    hadamard: Option<&flm_quant::PrismHadamardMetadata>,
) -> Result<Vec<f32>> {
    let desc = req_desc(store, name)?;
    check_gguf_type(name, desc.ggml_type)?;
    let raw = store.tensor_bytes(name)?;
    let mut out = vec![0.0_f32; len];
    match desc.ggml_type {
        GT::BF16 | GT::F32 | GT::F16 => decode_gguf_floats(name, desc.ggml_type, raw, &mut out)?,
        bt => flm_quant::dequant_gguf_tensor(bt, raw, &mut out)?,
    }
    if let Some(h) = hadamard
        && (h.requires_input_rotation(name) || h.requires_inverse_output_rotation(name))
    {
        let in_dim_u64 = desc.dimensions.first().copied().ok_or_else(|| {
            Error::Tensor(format!("GGUF Hadamard '{name}': missing dim0 row width"))
        })?;
        let in_dim = usize::try_from(in_dim_u64).map_err(|err| {
            Error::Tensor(format!("GGUF Hadamard '{name}': dim0 overflow: {err}"))
        })?;
        if in_dim == 0 || !out.len().is_multiple_of(in_dim) {
            return Err(Error::Tensor(format!(
                "GGUF Hadamard '{name}': float vec len {} not divisible by dim0 {in_dim}",
                out.len()
            )));
        }
        for row in out.chunks_exact_mut(in_dim) {
            h.unrotate_inverse_row_inplace(row)?;
        }
    }
    Ok(out)
}

pub(super) fn load_rmsnorm(
    s: &Store,
    nm: &str,
    dim: usize,
    eps: f32,
    k: NormKind,
) -> Result<RmsNorm> {
    let (gt, raw) = req_bytes(s, nm)?;
    let mut w = vec![0.0_f32; dim];
    decode_gguf_floats(nm, gt, raw, &mut w)?;
    Ok(RmsNorm::new_with_kind(dim, eps, w, k))
}

pub(super) fn advise_gguf_tensor_dontneed(store: &Store, name: &str) {
    if let Err(err) = store.advise_tensor_dontneed(name) {
        tracing::debug!(tensor = name, error = %err, "GGUF tensor DontNeed advice skipped");
    }
}

pub(super) fn advise_gguf_tensor_range_dontneed(
    store: &Store,
    name: &str,
    byte_offset: usize,
    byte_len: usize,
) {
    if let Err(err) = store.advise_tensor_range_dontneed(name, byte_offset, byte_len) {
        tracing::debug!(
            tensor = name,
            byte_offset,
            byte_len,
            error = %err,
            "GGUF tensor sub-range DontNeed advice skipped"
        );
    }
}

pub(super) fn load_store_subslice_lin(
    s: Option<GgufStoreSubslice<'_>>,
    nm: &str,
    (gt, raw): (GT, &[u8]),
    sh: Shape2,
    cx: DevCtx<'_>,
    mode: GgufGpuUploadMode,
    hadamard: Option<&Arc<flm_quant::PrismHadamardMetadata>>,
) -> Result<QuantLinear> {
    check_gguf_type(nm, gt)?;
    let needs_rot = hadamard
        .is_some_and(|h| h.requires_input_rotation(nm) || h.requires_inverse_output_rotation(nm));
    let lin = if is_bonsai_ternary_type(gt)
        && mode != GgufGpuUploadMode::DeferStackedMoeExpertMixedAffine8
    {
        let h_pair = if needs_rot {
            hadamard.map(|h| (Arc::clone(h), h.requires_inverse_output_rotation(nm)))
        } else {
            None
        };
        QuantLinear::from_gguf_bonsai_ternary(s, nm, (gt, raw), sh, cx, mode, h_pair)?
    } else if needs_rot && let Some(h) = hadamard {
        QuantLinear::from_gguf_hadamard_unrotated(nm, (gt, raw), sh, cx, mode, h.as_ref())?
    } else {
        QuantLinear::from_gguf_store_subslice_with_mode(s, nm, (gt, raw), sh, cx, mode)?
    };
    if let Some(sub) = s
        && !lin
            .repacked_tile_4x8()
            .is_some_and(RepackedTiles::is_zero_copy_mapped)
    {
        let is_full_tensor = sub.byte_offset == 0
            && sub
                .store
                .tensors()
                .get(sub.tensor_name)
                .is_some_and(|d| d.byte_len == raw.len());
        if is_full_tensor {
            advise_gguf_tensor_dontneed(sub.store, sub.tensor_name);
        } else {
            advise_gguf_tensor_range_dontneed(
                sub.store,
                sub.tensor_name,
                sub.byte_offset,
                raw.len(),
            );
        }
    }
    Ok(lin)
}

pub(super) fn load_bytes_with_mode(
    nm: &str,
    gt: GT,
    raw: &[u8],
    sh: Shape2,
    cx: DevCtx<'_>,
    mode: GgufGpuUploadMode,
    hadamard: Option<&Arc<flm_quant::PrismHadamardMetadata>>,
) -> Result<QuantLinear> {
    load_store_subslice_lin(None, nm, (gt, raw), sh, cx, mode, hadamard)
}

pub(super) fn load_quant_lin_mode(
    s: &Arc<Store>,
    nm: &str,
    sh: Shape2,
    cx: DevCtx<'_>,
    m: GgufGpuUploadMode,
    hadamard: Option<&Arc<flm_quant::PrismHadamardMetadata>>,
) -> Result<QuantLinear> {
    let sub = GgufStoreSubslice {
        store: s,
        tensor_name: nm,
        byte_offset: 0,
    };
    load_store_subslice_lin(Some(sub), nm, req_bytes(s, nm)?, sh, cx, m, hadamard)
}

pub(super) fn load_quant_lin(
    s: &Arc<Store>,
    nm: &str,
    sh: Shape2,
    cx: DevCtx<'_>,
    hadamard: Option<&Arc<flm_quant::PrismHadamardMetadata>>,
) -> Result<QuantLinear> {
    load_quant_lin_mode(s, nm, sh, cx, GgufGpuUploadMode::EagerStandalone, hadamard)
}

pub(super) fn load_quant_lin_deferred_shared(
    s: &Arc<Store>,
    nm: &str,
    sh: Shape2,
    cx: DevCtx<'_>,
    hadamard: Option<&Arc<flm_quant::PrismHadamardMetadata>>,
) -> Result<QuantLinear> {
    load_quant_lin_mode(
        s,
        nm,
        sh,
        cx,
        GgufGpuUploadMode::DeferToGraphWeights,
        hadamard,
    )
}

pub(super) fn load_quant_lin_deferred(
    s: &Arc<Store>,
    nm: &str,
    sh: Shape2,
    cx: DevCtx<'_>,
    hadamard: Option<&flm_quant::PrismHadamardMetadata>,
) -> Result<QuantLinear> {
    let shared = hadamard.cloned().map(Arc::new);
    load_quant_lin_deferred_shared(s, nm, sh, cx, shared.as_ref())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_quant::{
        PrismHadamardMetadata,
        bonsai_ternary::{
            Q1_0_BLOCK_ELEMS, quantize_matrix_pq2_0_ternary, quantize_matrix_ptq1_0,
            quantize_matrix_q2_0_ternary, quantize_q1_0_block,
        },
        hadamard_prism::{
            META_PRISM_HADAMARD_AXIS, META_PRISM_HADAMARD_BLOCK_SIZE,
            META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES, META_PRISM_HADAMARD_SIGN_MODE,
            META_PRISM_HADAMARD_SIGN_VALUES, META_PRISM_HADAMARD_SIGN_WIDTHS,
            META_PRISM_HADAMARD_TIED_OUTPUT, META_PRISM_HADAMARD_TRANSFORM,
            META_PRISM_HADAMARD_VERSION, META_PRISM_HADAMARD_WEIGHT_NAMES,
        },
    };
    use flm_safetensors::{GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue as MV, build_gguf_v3_bytes};

    use super::*;

    fn test_f32(i: usize) -> f32 {
        match u16::try_from(i % 997) {
            Ok(v) => f32::from(v),
            Err(_overflow) => 0.0,
        }
    }

    fn build_synthetic_bonsai_hadamard_store(
        in_dim: usize,
        out_rows: usize,
        block_size: usize,
    ) -> Result<(Arc<Store>, Vec<f32>, [usize; 4])> {
        let sign_i32: Vec<i32> = (0..in_dim)
            .map(|i| if (i * 5 + 1) % 3 == 0 { -1 } else { 1 })
            .collect();
        let primal: Vec<f32> = (0..out_rows * in_dim)
            .map(|i| (test_f32(i) * 0.17).sin() * 0.75)
            .collect();
        let mut rotated = primal.clone();
        let signs_f32: Vec<f32> = sign_i32
            .iter()
            .map(|&v| if v < 0 { -1.0_f32 } else { 1.0_f32 })
            .collect();
        for row in rotated.chunks_exact_mut(in_dim) {
            flm_quant::hadamard_prism::prism_rotate_input_row_inplace(
                row,
                block_size,
                Some(&signs_f32),
            )?;
        }
        let mut q1_raw = Vec::new();
        for blk in rotated.as_chunks::<Q1_0_BLOCK_ELEMS>().0 {
            q1_raw.extend_from_slice(&quantize_q1_0_block(blk));
        }
        let q2_raw = quantize_matrix_q2_0_ternary(&rotated, out_rows, in_dim)?;
        let pq2_raw = quantize_matrix_pq2_0_ternary(&rotated, out_rows, in_dim)?;
        let ptq1_raw = quantize_matrix_ptq1_0(&rotated, out_rows, in_dim)?;
        let mut router_f32_raw = Vec::with_capacity(rotated.len() * 4);
        for &v in &rotated {
            router_f32_raw.extend_from_slice(&v.to_le_bytes());
        }
        let dims = [
            u64::try_from(in_dim).map_err(|e| Error::InvalidShape(e.to_string()))?,
            u64::try_from(out_rows).map_err(|e| Error::InvalidShape(e.to_string()))?,
        ];
        let gguf = build_gguf_v3_bytes(
            &[
                (META_PRISM_HADAMARD_VERSION, MV::U32(2)),
                (META_PRISM_HADAMARD_TIED_OUTPUT, MV::Bool(true)),
                (META_PRISM_HADAMARD_BLOCK_SIZE, MV::U32(64)),
                (
                    META_PRISM_HADAMARD_TRANSFORM,
                    MV::String("normalized-sylvester-walsh-hadamard".to_owned()),
                ),
                (
                    META_PRISM_HADAMARD_AXIS,
                    MV::String("input-last-dimension".to_owned()),
                ),
                (
                    META_PRISM_HADAMARD_SIGN_MODE,
                    MV::String("explicit".to_owned()),
                ),
                (META_PRISM_HADAMARD_SIGN_WIDTHS, MV::I32Array(vec![128])),
                (META_PRISM_HADAMARD_SIGN_VALUES, MV::I32Array(sign_i32)),
                (
                    META_PRISM_HADAMARD_WEIGHT_NAMES,
                    MV::StringArray(vec![
                        "blk.0.attn_q.weight".to_owned(),
                        "blk.0.attn_k.weight".to_owned(),
                        "blk.0.attn_v.weight".to_owned(),
                        "blk.0.attn_o.weight".to_owned(),
                        "blk.0.ffn_gate_inp.weight".to_owned(),
                    ]),
                ),
                (
                    META_PRISM_HADAMARD_INVERSE_WEIGHT_NAMES,
                    MV::StringArray(vec!["token_embd.weight".to_owned()]),
                ),
            ],
            &[
                ("blk.0.attn_q.weight", &dims, GT::Q2_0, &q2_raw),
                ("blk.0.attn_k.weight", &dims, GT::Pq2_0, &pq2_raw),
                ("blk.0.attn_v.weight", &dims, GT::Ptq1_0, &ptq1_raw),
                ("blk.0.attn_o.weight", &dims, GT::Q1_0, &q1_raw),
                ("token_embd.weight", &dims, GT::Q2_0, &q2_raw),
                ("blk.0.ffn_gate_inp.weight", &dims, GT::F32, &router_f32_raw),
            ],
            GGUF_DEFAULT_ALIGNMENT,
        )?;
        Ok((
            Arc::new(Store::from_vec(gguf)?),
            primal,
            [q2_raw.len(), pq2_raw.len(), ptq1_raw.len(), q1_raw.len()],
        ))
    }

    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    fn verify_bonsai_vulkan_parity(
        store: &Arc<Store>,
        hadamard: &Arc<PrismHadamardMetadata>,
        x_batch: &[f32],
        (in_dim, out_rows): (usize, usize),
    ) -> Result<()> {
        let x0 = x_batch
            .get(..in_dim)
            .ok_or_else(|| Error::InvalidShape("x_batch shorter than in_dim".to_owned()))?;
        match gpu_compute::vulkan::Context::new() {
            Ok(vk) => {
                let gpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(vk);
                let reg = flm_ops::KernelRegistry::new(Arc::clone(&gpu_dev))?;
                for name in [
                    "blk.0.attn_q.weight",
                    "blk.0.attn_k.weight",
                    "blk.0.attn_v.weight",
                    "blk.0.attn_o.weight",
                    "token_embd.weight",
                ] {
                    let lin = load_quant_lin(
                        store,
                        name,
                        (in_dim, out_rows),
                        Some(&gpu_dev),
                        Some(hadamard),
                    )?;
                    assert!(lin.device_weights().is_some());
                    let mut host_out = vec![0.0_f32; 3 * out_rows];
                    lin.forward_batch(x_batch, 3, &mut host_out);
                    let mut vk_single = vec![0.0_f32; out_rows];
                    let _p1 = lin.forward_gpu(&reg, x0, 1, &mut vk_single)?;
                    let mut vk_batch = vec![0.0_f32; 3 * out_rows];
                    let _p3 = lin.forward_gpu(&reg, x_batch, 3, &mut vk_batch)?;
                    let host_first = host_out
                        .get(..out_rows)
                        .ok_or_else(|| Error::InvalidShape("host_out OOB".to_owned()))?;
                    let err1 = vk_single
                        .iter()
                        .zip(host_first)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    let err3 = vk_batch
                        .iter()
                        .zip(&host_out)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(err1 < 1e-4, "{name} GPU m=1 parity err {err1}");
                    assert!(err3 < 1e-4, "{name} GPU m=3 parity err {err3}");
                }
            }
            Err(err) => {
                tracing::warn!(error = %err, "skipping Vulkan Bonsai GPU parity check (no GPU)");
            }
        }
        Ok(())
    }

    #[test]
    fn compact_bonsai_ternary_avoids_affine8_blowup_and_matches_cpu_gpu_and_float_vec() -> Result<()>
    {
        let (in_dim, out_rows, block_size) = (128usize, 8usize, 64usize);
        let (store, primal, [q2_len, pq2_len, ptq1_len, q1_len]) =
            build_synthetic_bonsai_hadamard_store(in_dim, out_rows, block_size)?;
        let hadamard = PrismHadamardMetadata::from_gguf_store(&store)?
            .map(Arc::new)
            .expect("hadamard parsed");
        let cpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

        let router_unrot = load_float_vec(
            &store,
            "blk.0.ffn_gate_inp.weight",
            out_rows * in_dim,
            Some(hadamard.as_ref()),
        )?;
        let router_err = router_unrot
            .iter()
            .zip(primal.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            router_err < 1e-4,
            "load_float_vec failed to unrotate Hadamard router weights (max_err={router_err})"
        );

        let x_batch: Vec<f32> = (0..3 * in_dim)
            .map(|i| (test_f32(i) * 0.23).cos() * 0.9)
            .collect();
        let x0 = &x_batch[..in_dim];

        for (name, expected_raw_len, expected_inv) in [
            ("blk.0.attn_q.weight", q2_len, false),
            ("blk.0.attn_k.weight", pq2_len, false),
            ("blk.0.attn_v.weight", ptq1_len, false),
            ("blk.0.attn_o.weight", q1_len, false),
            ("token_embd.weight", q2_len, true),
        ] {
            let lin = load_quant_lin(
                &store,
                name,
                (in_dim, out_rows),
                Some(&cpu_dev),
                Some(&hadamard),
            )?;
            let Some(RepackedTiles::BonsaiTernary(mat)) = lin.repacked_tile_4x8() else {
                return Err(Error::Tensor(format!(
                    "{name}: expected compact RepackedTiles::BonsaiTernary"
                )));
            };
            assert!(mat.is_zero_copy_mapped(), "{name} must be zero-copy mapped");
            assert_eq!(mat.host_heap_bytes(), 0, "{name} must hold 0 B heap copy");
            assert_eq!(mat.resident_weight_bytes(), expected_raw_len);
            assert_eq!(mat.is_inverse, expected_inv);

            let mut y_single = vec![0.0_f32; out_rows];
            lin.forward(x0, &mut y_single);
            let mut y_batch = vec![0.0_f32; 3 * out_rows];
            lin.forward_batch(&x_batch, 3, &mut y_batch);
            let mut row_w = vec![0.0_f32; in_dim];
            for r in 0..out_rows {
                mat.dequant_row(r, &mut row_w)?;
                let want0: f32 = row_w.iter().zip(x0).map(|(a, b)| a * b).sum();
                assert!(
                    (y_single[r] - want0).abs() < 1e-3,
                    "{name} row {r} qmv mismatch: {} vs {want0}",
                    y_single[r]
                );
                assert!(
                    (y_batch[r] - y_single[r]).abs() < 1e-5,
                    "{name} row {r} batch tok0 mismatch"
                );
            }
            if expected_inv {
                let mut gathered = vec![0.0_f32; 2 * in_dim];
                lin.embed_gather(&[0, 3], None, &mut gathered)?;
                let mut ref3 = vec![0.0_f32; in_dim];
                mat.dequant_row(3, &mut ref3)?;
                let g_err = gathered[in_dim..]
                    .iter()
                    .zip(&ref3)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(g_err < 1e-6, "embed_gather mismatch: {g_err}");
            }
            let deint = lin.deinterleave_heads_2(2, 2)?;
            assert!(matches!(
                deint.repacked_tile_4x8(),
                Some(RepackedTiles::BonsaiTernary(_))
            ));
            assert_eq!(deint.resident_weight_bytes(), expected_raw_len);
        }

        #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
        verify_bonsai_vulkan_parity(&store, &hadamard, &x_batch, (in_dim, out_rows))?;
        Ok(())
    }
}
