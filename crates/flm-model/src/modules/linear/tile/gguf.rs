//! Lossless GGUF native block, tile, and `Affine8` helpers (`L172.C.1`, `L180.B`).

use std::sync::Arc;

use flm_quant::{
    Affine8QuantizedMat, AffineBitsQuantizedMat, BYTES_PER_U32, GgufTranscode, num_groups,
    packed_affine_bits_row_words,
};

use super::{KquantRawMat, KquantWords, RepackedTiles};

const ERR_DIM_MISMATCH: &str = "projection activation/output slice length mismatch";
const ERR_GGUF_HDR: &str = "GGUF sub-block header truncated";
const Q4_0_SCALE_BYTES: usize = 2;
const Q4_0_HALF_ELEMS: usize = 16;
const Q4_0_BLOCK_BYTES: usize = 18;
const Q4_0_ZERO_NIBBLE: u8 = 8;
const Q4_0_BIAS_OFFSET: f32 = -8.0;
const Q4_0_NIBBLE_MASK: u8 = 0x0F;
const Q4_0_HIGH_SHIFT: u32 = 4;
const SUBBLOCK_16_ELEMS: usize = 16;
const SUBBLOCK_16_GROUPS: [usize; 3] = [16, 8, BYTES_PER_U32];
const SUBBLOCK_32_GROUPS: [usize; 4] = [flm_quant::Q8_BLOCK_ELEMS, 16, 8, BYTES_PER_U32];

fn permute_row_blocks<T: Copy>(
    src: &[T],
    dst: &mut [T],
    stride: usize,
    (src_row, dst_row, rows): (usize, usize, usize),
) {
    let s_range = src_row * stride..(src_row + rows) * stride;
    let d_range = dst_row * stride..(dst_row + rows) * stride;
    if let (Some(s), Some(d)) = (src.get(s_range), dst.get_mut(d_range)) {
        d.copy_from_slice(s);
    }
}

pub(super) fn permute_heads_2_rows<T: Copy>(
    src: &[T],
    stride: usize,
    nh: usize,
    hd: usize,
) -> Vec<T> {
    let q_dim = nh.saturating_mul(hd);
    let mut dst = src.to_vec();
    for h in 0..nh {
        let (q_src, q_dst) = (h * 2 * hd, h * hd);
        for (s_r, d_r) in [(q_src, q_dst), (q_src + hd, q_dim + q_dst)] {
            permute_row_blocks(src, &mut dst, stride, (s_r, d_r, hd));
        }
    }
    dst
}

pub(super) fn permute_affine8_heads_2(
    mat: &Affine8QuantizedMat,
    num_heads: usize,
    head_dim: usize,
) -> Affine8QuantizedMat {
    let wpr = mat.in_features.div_ceil(BYTES_PER_U32);
    let gpr = mat.in_features.div_ceil(mat.group_size.max(1));
    Affine8QuantizedMat {
        w_q: permute_heads_2_rows(&mat.w_q, wpr, num_heads, head_dim),
        scales: permute_heads_2_rows(&mat.scales, gpr, num_heads, head_dim),
        biases: permute_heads_2_rows(&mat.biases, gpr, num_heads, head_dim),
        scales_f16: permute_heads_2_rows(&mat.scales_f16, gpr, num_heads, head_dim),
        biases_f16: permute_heads_2_rows(&mat.biases_f16, gpr, num_heads, head_dim),
        out_features: mat.out_features,
        in_features: mat.in_features,
        group_size: mat.group_size,
    }
}

pub(super) fn permute_affine_bits_heads_2(
    mat: &AffineBitsQuantizedMat,
    num_heads: usize,
    head_dim: usize,
) -> flm_common::Result<AffineBitsQuantizedMat> {
    let wpr = packed_affine_bits_row_words(mat.in_features, mat.bits).ok_or_else(|| {
        flm_common::Error::InvalidShape(format!(
            "AffineBits ({}-bit) invalid in_features {} for head permutation",
            mat.bits.bits(),
            mat.in_features
        ))
    })?;
    let gpr = num_groups(mat.in_features, mat.group_size)?;
    Ok(AffineBitsQuantizedMat {
        bits: mat.bits,
        out_features: mat.out_features,
        in_features: mat.in_features,
        group_size: mat.group_size,
        w_q: permute_heads_2_rows(&mat.w_q, wpr, num_heads, head_dim),
        scales_f16: permute_heads_2_rows(&mat.scales_f16, gpr, num_heads, head_dim),
        biases_f16: permute_heads_2_rows(&mat.biases_f16, gpr, num_heads, head_dim),
        scales_are_bf16: mat.scales_are_bf16,
    })
}

fn pack_affine8_words(vals: &[f32], sc: f32, bi: f32, w_dst: &mut [u32]) {
    for (dst, c4) in w_dst.iter_mut().zip(vals.as_chunks::<BYTES_PER_U32>().0) {
        *dst = flm_quant::pack_bytes_u32(c4.map(|v| flm_quant::quantize_element_byte(v, sc, bi)));
    }
}

fn pack_raw_bytes_words(codes: &[u8], w_dst: &mut [u32]) {
    for (dst, c4) in w_dst.iter_mut().zip(codes.as_chunks::<BYTES_PER_U32>().0) {
        *dst = flm_quant::pack_bytes_u32(*c4);
    }
}

fn finish_affine8_mat(
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    (in_f, out_f, gs): (usize, usize, usize),
) -> RepackedTiles {
    let to_f16 = |v: &[f32]| v.iter().copied().map(flm_quant::f32_to_f16_bits).collect();
    let (scales_f16, biases_f16) = (to_f16(&scales), to_f16(&biases));
    RepackedTiles::Affine8(Affine8QuantizedMat {
        w_q,
        scales,
        biases,
        scales_f16,
        biases_f16,
        out_features: out_f,
        in_features: in_f,
        group_size: gs,
    })
}

fn unpack_q4_0_raw_block(
    raw_blk: &[u8],
) -> flm_common::Result<(f32, [u8; flm_quant::Q8_BLOCK_ELEMS])> {
    let Some((scale_raw, quants)) = raw_blk.split_first_chunk::<Q4_0_SCALE_BYTES>() else {
        return Err(flm_common::Error::Quant(ERR_GGUF_HDR.to_owned()));
    };
    if quants.len() != Q4_0_HALF_ELEMS {
        return Err(flm_common::Error::Quant(ERR_GGUF_HDR.to_owned()));
    }
    let d = flm_quant::f16_bits_to_f32(u16::from_le_bytes(*scale_raw));
    let mut codes = [Q4_0_ZERO_NIBBLE; flm_quant::Q8_BLOCK_ELEMS];
    let (lo_codes, hi_codes) = codes.split_at_mut(Q4_0_HALF_ELEMS);
    for ((lo, hi), &q) in lo_codes.iter_mut().zip(hi_codes.iter_mut()).zip(quants) {
        *lo = q & Q4_0_NIBBLE_MASK;
        *hi = q >> Q4_0_HIGH_SHIFT;
    }
    Ok((d, codes))
}

fn build_q4_0_affine8_tiles(
    raw: &[u8],
    (in_f, out_f, gs): (usize, usize, usize),
) -> flm_common::Result<RepackedTiles> {
    let numel = out_f
        .checked_mul(in_f)
        .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
    let (wpg, n_grp) = (gs.div_euclid(BYTES_PER_U32), numel.div_euclid(gs));
    let mut w_q = vec![0_u32; n_grp * wpg];
    let mut scales = Vec::with_capacity(n_grp);
    let mut biases = Vec::with_capacity(n_grp);
    let mut w_chunks = w_q.chunks_exact_mut(wpg);
    for raw_blk in raw.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
        let (d, codes) = unpack_q4_0_raw_block(raw_blk)?;
        let bias = Q4_0_BIAS_OFFSET * d;
        for sub_codes in codes.chunks_exact(gs) {
            let w_dst = w_chunks
                .next()
                .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
            pack_raw_bytes_words(sub_codes, w_dst);
            scales.push(d);
            biases.push(bias);
        }
    }
    Ok(finish_affine8_mat(w_q, scales, biases, (in_f, out_f, gs)))
}

fn unpack_mxfp4_raw_block_to_affine8(
    raw_blk: &[u8; flm_quant::GGUF_MXFP4_BLOCK_BYTES],
) -> (f32, f32, [u8; flm_quant::MXFP4_GROUP_SIZE]) {
    let [e_byte, quants @ ..] = raw_blk;
    let scale = flm_quant::ggml_e8m0_to_fp32_half(*e_byte);
    let bias = scale * flm_quant::GGUF_MXFP4_AFFINE8_BIAS_UNITS;
    let mut codes = [0_u8; flm_quant::MXFP4_GROUP_SIZE];
    let (lo_codes, hi_codes) = codes.split_at_mut(flm_quant::GGUF_MXFP4_QS_BYTES);
    for ((lo, hi), &q) in lo_codes.iter_mut().zip(hi_codes.iter_mut()).zip(quants) {
        *lo = flm_quant::gguf_mxfp4_nibble_to_affine8_code(q);
        *hi = flm_quant::gguf_mxfp4_nibble_to_affine8_code(q >> Q4_0_HIGH_SHIFT);
    }
    (scale, bias, codes)
}

fn build_mxfp4_affine8_tiles(
    raw: &[u8],
    (in_f, out_f, gs): (usize, usize, usize),
) -> flm_common::Result<RepackedTiles> {
    let numel = out_f
        .checked_mul(in_f)
        .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
    let (wpg, n_grp) = (gs.div_euclid(BYTES_PER_U32), numel.div_euclid(gs));
    let mut w_q = vec![0_u32; n_grp * wpg];
    let mut scales = Vec::with_capacity(n_grp);
    let mut biases = Vec::with_capacity(n_grp);
    let mut w_chunks = w_q.chunks_exact_mut(wpg);
    for raw_blk in raw.as_chunks::<{ flm_quant::GGUF_MXFP4_BLOCK_BYTES }>().0 {
        let (scale, bias, codes) = unpack_mxfp4_raw_block_to_affine8(raw_blk);
        for sub_codes in codes.chunks_exact(gs) {
            let w_dst = w_chunks
                .next()
                .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
            pack_raw_bytes_words(sub_codes, w_dst);
            scales.push(scale);
            biases.push(bias);
        }
    }
    Ok(finish_affine8_mat(w_q, scales, biases, (in_f, out_f, gs)))
}

pub(crate) fn try_build_gguf_kquant_tiles_from_store(
    gt: flm_safetensors::GgufTensorType,
    raw: &[u8],
    (in_f, out_f): (usize, usize),
    store_ref: Option<(&Arc<flm_safetensors::GgufMappedStore>, &str)>,
) -> flm_common::Result<Option<RepackedTiles>> {
    use flm_safetensors::GgufTensorType as GT;
    let (scheme, block_elems) = match gt {
        GT::Q6K => (flm_common::WeightScheme::Q6K, flm_quant::QK_K),
        GT::Q5K => (flm_common::WeightScheme::Q5K, flm_quant::QK_K),
        GT::Q4K => (flm_common::WeightScheme::Q4K, flm_quant::QK_K),
        GT::Iq4Xs => (flm_common::WeightScheme::Iq4Xs, flm_quant::QK_K),
        GT::Q3K => (flm_common::WeightScheme::Q3K, flm_quant::QK_K),
        GT::Q2K => (flm_common::WeightScheme::Q2K, flm_quant::QK_K),
        GT::Q4_0 => (
            flm_common::WeightScheme::Affine4 {
                group: flm_quant::Q8_BLOCK_ELEMS,
            },
            flm_quant::Q8_BLOCK_ELEMS,
        ),
        GT::Iq4Nl => (flm_common::WeightScheme::Iq4Nl, flm_quant::Q8_BLOCK_ELEMS),
        GT::Q8_0 => (
            flm_common::WeightScheme::Affine8 {
                group: flm_quant::Q8_BLOCK_ELEMS,
            },
            flm_quant::Q8_BLOCK_ELEMS,
        ),
        _ => return Ok(None),
    };
    if in_f == 0 || out_f == 0 || !(in_f >= flm_quant::QK_K && in_f.is_multiple_of(block_elems)) {
        return Ok(None);
    }
    let row_bytes = flm_ops::kernels::qmv_kquant::kquant_row_bytes(scheme, in_f)?;
    if raw.len() != out_f.saturating_mul(row_bytes) {
        return Err(flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()));
    }
    let w_q = if let Some((store, tensor_name)) = store_ref
        && raw.len().is_multiple_of(BYTES_PER_U32)
        && let Ok(mapped_bytes) = store.tensor_bytes(tensor_name)
        && std::ptr::eq(mapped_bytes.as_ptr(), raw.as_ptr())
        && mapped_bytes.len() == raw.len()
        && bytemuck::try_cast_slice::<u8, u32>(mapped_bytes).is_ok()
    {
        KquantWords::Mapped {
            store: Arc::clone(store),
            tensor_name: Arc::from(tensor_name),
            byte_len: raw.len(),
        }
    } else {
        KquantWords::Owned {
            words: flm_ops::kernels::qmv_kquant::kquant_bytes_to_words(raw).into(),
        }
    };
    Ok(Some(RepackedTiles::Kquant(KquantRawMat {
        ggml_type: gt,
        scheme,
        raw_byte_len: raw.len(),
        w_q,
        out_features: out_f,
        in_features: in_f,
    })))
}

pub(super) fn permute_kquant_heads_2(
    mat: &KquantRawMat,
    nh: usize,
    hd: usize,
) -> flm_common::Result<RepackedTiles> {
    let row_bytes = flm_ops::kernels::qmv_kquant::kquant_row_bytes(mat.scheme, mat.in_features)?;
    let permuted_bytes = permute_heads_2_rows(mat.raw_bytes(), row_bytes, nh, hd);
    let raw_byte_len = permuted_bytes.len();
    let w_q = KquantWords::Owned {
        words: flm_ops::kernels::qmv_kquant::kquant_bytes_to_words(&permuted_bytes).into(),
    };
    Ok(RepackedTiles::Kquant(KquantRawMat {
        ggml_type: mat.ggml_type,
        scheme: mat.scheme,
        raw_byte_len,
        w_q,
        out_features: mat.out_features,
        in_features: mat.in_features,
    }))
}

pub(crate) fn build_gguf_affine8_tiles(
    gt: flm_safetensors::GgufTensorType,
    raw: &[u8],
    (in_f, out_f): (usize, usize),
) -> flm_common::Result<RepackedTiles> {
    use flm_safetensors::GgufTensorType as GT;
    let numel = out_f
        .checked_mul(in_f)
        .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
    if raw.len()
        != gt
            .byte_len_for_numel(numel)
            .map_err(|e| flm_common::Error::Tensor(e.to_string()))?
    {
        return Err(flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()));
    }
    let is_16 = matches!(gt, GT::Q6K | GT::Q3K | GT::Q2K)
        || matches!(
            GgufTranscode::for_type(gt),
            Some(GgufTranscode::Affine8 { group }) if group == SUBBLOCK_16_ELEMS
        );
    let sb_elems = if is_16 {
        SUBBLOCK_16_ELEMS
    } else {
        flm_quant::Q8_BLOCK_ELEMS
    };
    let cands: &[usize] = if is_16 {
        &SUBBLOCK_16_GROUPS
    } else {
        &SUBBLOCK_32_GROUPS
    };
    let gs = cands
        .iter()
        .copied()
        .find(|&c| in_f.is_multiple_of(c))
        .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
    if gt == GT::Q4_0 {
        return build_q4_0_affine8_tiles(raw, (in_f, out_f, gs));
    }
    if gt == GT::Mxfp4 {
        return build_mxfp4_affine8_tiles(raw, (in_f, out_f, gs));
    }
    let (wpg, n_grp) = (gs.div_euclid(BYTES_PER_U32), numel.div_euclid(gs));
    let mut w_q = vec![0_u32; n_grp * wpg];
    let mut scales = vec![0.0_f32; n_grp];
    let mut biases = vec![0.0_f32; n_grp];
    let (be, _, bb) = gt.block_traits();
    let mut stack_buf = [0.0_f32; flm_quant::QK_K];
    let chunk_f32 = stack_buf
        .get_mut(..be)
        .ok_or_else(|| flm_common::Error::Quant(ERR_GGUF_HDR.to_owned()))?;
    let mut grp_out = w_q
        .chunks_exact_mut(wpg)
        .zip(scales.iter_mut().zip(&mut biases));
    for chunk_raw in raw.chunks_exact(bb) {
        flm_quant::dequant_gguf_tensor(gt, chunk_raw, chunk_f32)?;
        for (grp_k, (vals, (w_dst, (s_dst, b_dst)))) in
            chunk_f32.chunks_exact(gs).zip(&mut grp_out).enumerate()
        {
            let (sc, bi) = crate::loader::gguf::gguf_subblock_affine8_sb(
                gt,
                chunk_raw,
                (grp_k * gs).div_euclid(sb_elems),
            )?;
            pack_affine8_words(vals, sc, bi, w_dst);
            (*s_dst, *b_dst) = (sc, bi);
        }
    }
    Ok(finish_affine8_mat(w_q, scales, biases, (in_f, out_f, gs)))
}

const AFFINE8_MAX_U8_F32: f32 = 255.0;

/// Dequantizes a GGUF matrix row-by-row, applies `PrismML` inverse Sylvester Walsh-Hadamard
/// unrotation (`signs * (H_B / sqrt(B) * row)`) into primal coordinates, and packs lossless
/// `Affine8` tiles so CPU, Vulkan, `wgpu`, WebGPU, and Android run with zero runtime transform cost.
pub(crate) fn build_gguf_hadamard_unrotated_affine8_tiles(
    gt: flm_safetensors::GgufTensorType,
    raw: &[u8],
    (in_f, out_f): (usize, usize),
    hadamard: &flm_quant::PrismHadamardMetadata,
) -> flm_common::Result<RepackedTiles> {
    use flm_safetensors::GgufTensorType as GT;
    let numel = out_f
        .checked_mul(in_f)
        .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
    let expected_bytes = gt
        .byte_len_for_numel(numel)
        .map_err(|e| flm_common::Error::Tensor(e.to_string()))?;
    if raw.len() != expected_bytes {
        return Err(flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()));
    }
    let row_bytes = gt
        .byte_len_for_numel(in_f)
        .map_err(|e| flm_common::Error::Tensor(e.to_string()))?;
    let gs = SUBBLOCK_32_GROUPS
        .into_iter()
        .find(|&c| in_f.is_multiple_of(c))
        .ok_or_else(|| flm_common::Error::Tensor(ERR_DIM_MISMATCH.to_owned()))?;
    let wpg = gs.div_euclid(BYTES_PER_U32);
    let gpr = in_f.div_euclid(gs);
    let n_grp = out_f.saturating_mul(gpr);
    let mut w_q = vec![0_u32; n_grp.saturating_mul(wpg)];
    let mut scales = vec![0.0_f32; n_grp];
    let mut biases = vec![0.0_f32; n_grp];
    let mut row_f32 = vec![0.0_f32; in_f];
    let mut grp_out = w_q
        .chunks_exact_mut(wpg)
        .zip(scales.iter_mut().zip(&mut biases));
    for row_raw in raw.chunks_exact(row_bytes) {
        match gt {
            GT::F32 | GT::F16 | GT::BF16 => {
                super::super::decode_gguf_floats("hadamard", gt, row_raw, &mut row_f32)?;
            }
            _ => flm_quant::dequant_gguf_tensor(gt, row_raw, &mut row_f32)?,
        }
        hadamard.unrotate_inverse_row_inplace(&mut row_f32)?;
        for (vals, (w_dst, (s_dst, b_dst))) in row_f32.chunks_exact(gs).zip(&mut grp_out) {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in vals {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            let span = hi - lo;
            let sc = if span > 0.0 && span.is_finite() {
                span / AFFINE8_MAX_U8_F32
            } else {
                0.0
            };
            pack_affine8_words(vals, sc, lo, w_dst);
            (*s_dst, *b_dst) = (sc, lo);
        }
    }
    Ok(finish_affine8_mat(w_q, scales, biases, (in_f, out_f, gs)))
}
