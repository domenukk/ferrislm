//! `CpuDevice` dispatch handlers for `WHT-KV4` packing, GQA/MLA decode, and `WHT-2bit` page scoring (`Track L197`).

#![forbid(unsafe_code)]

use gpu_compute::{buffer::BufferRef, dispatch::Dispatch, error::DeviceError};

use super::common::{
    extract_params, get_binding, read_f32_vec, read_u32_vec, write_f32_slice, write_u32_slice,
};
use crate::kernels::wht_kv::{
    GqaWhtKv4CpuInputs, GqaWhtKv4Params, MlaKvBWeightsRef, MlaWhtKv4CpuInputs, MlaWhtKv4Params,
    WHT_ATTN_FLAG_USE_Q4_KVB, WhtKvPackParams, WhtPageScoreParams, WhtPageTopkParams,
    gqa_decode_wht_kv4_cpu, mla_decode_wht_kv4_cpu, select_gpu_wht_block, wht_kv_pack_cpu,
    wht_page_score_cpu, wht_page_topk_cpu,
};

fn exec_err(err: &flm_common::Error) -> DeviceError {
    DeviceError::ExecutionFailed {
        reason: err.to_string(),
    }
}

pub(super) fn dispatch_wht_kv_pack(
    grid: Dispatch,
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: WhtKvPackParams = extract_params(params)?;
    if p.num_tokens == 0 {
        return Ok(());
    }
    let wht_block = p
        .row_dim
        .checked_div(grid.x)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: "dispatch_wht_kv_pack: grid.x must be non-zero".to_owned(),
        })? as usize;

    let in_f32 = read_f32_vec(get_binding(bindings, 0)?)?;
    let out_kv4_ref = get_binding(bindings, 1)?;
    let mut out_kv4 = read_u32_vec(out_kv4_ref)?;

    let mut next_idx = 2usize;
    let dc_mean_vec = if p.dc_mean_dim > 0 {
        let v = read_f32_vec(get_binding(bindings, next_idx)?)?;
        next_idx += 1;
        Some(v)
    } else {
        None
    };

    let (sk_ref_opt, mut sk_vec_opt) = if p.sketch_words_per_token > 0 {
        let sk_ref = get_binding(bindings, next_idx)?;
        let sk_vec = read_u32_vec(sk_ref)?;
        next_idx += 1;
        (Some(sk_ref), Some(sk_vec))
    } else {
        (None, None)
    };

    let step_vec = if next_idx < bindings.len() {
        Some(read_u32_vec(get_binding(bindings, next_idx)?)?)
    } else {
        None
    };

    wht_kv_pack_cpu(
        &in_f32,
        dc_mean_vec.as_deref(),
        &p,
        wht_block,
        step_vec.as_deref(),
        &mut out_kv4,
        sk_vec_opt.as_deref_mut(),
    )
    .map_err(|e| exec_err(&e))?;

    write_u32_slice(out_kv4_ref, &out_kv4)?;
    if let (Some(sk_ref), Some(sk_vec)) = (sk_ref_opt, sk_vec_opt.as_deref()) {
        write_u32_slice(sk_ref, sk_vec)?;
    }
    Ok(())
}

pub(super) fn dispatch_gqa_decode_wht_kv4(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: GqaWhtKv4Params = extract_params(params)?;
    if p.num_heads == 0 {
        return Ok(());
    }
    let wht_block = select_gpu_wht_block(p.head_dim as usize).map_err(|e| exec_err(&e))? as usize;

    let in_q = read_f32_vec(get_binding(bindings, 0)?)?;
    let in_k = read_u32_vec(get_binding(bindings, 1)?)?;
    let in_v = read_u32_vec(get_binding(bindings, 2)?)?;
    let dc_mean = read_f32_vec(get_binding(bindings, 3)?)?;
    let out_ref = get_binding(bindings, 4)?;
    let mut out_attn = read_f32_vec(out_ref)?;

    let mut next_idx = 5usize;
    let sel_pages = if p.page_tokens > 0 {
        let v = read_u32_vec(get_binding(bindings, next_idx)?)?;
        next_idx += 1;
        Some(v)
    } else {
        None
    };
    let centroids = if p.page_tokens > 0 && p.num_far_pages > 0 {
        let v = read_u32_vec(get_binding(bindings, next_idx)?)?;
        next_idx += 1;
        Some(v)
    } else {
        None
    };
    let step_words = if next_idx < bindings.len() {
        Some(read_u32_vec(get_binding(bindings, next_idx)?)?)
    } else {
        None
    };

    let inputs = GqaWhtKv4CpuInputs {
        in_q: &in_q,
        in_k_words: &in_k,
        in_v_words: &in_v,
        dc_mean: &dc_mean,
        selected_pages: sel_pages.as_deref(),
        page_centroids: centroids.as_deref(),
        step_words: step_words.as_deref(),
        wht_block,
    };
    gqa_decode_wht_kv4_cpu(&inputs, &p, &mut out_attn).map_err(|e| exec_err(&e))?;
    write_f32_slice(out_ref, &out_attn)
}

pub(super) fn dispatch_mla_decode_wht_kv4(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: MlaWhtKv4Params = extract_params(params)?;
    if p.num_heads == 0 {
        return Ok(());
    }
    let in_q = read_f32_vec(get_binding(bindings, 0)?)?;
    let kv_latent = read_u32_vec(get_binding(bindings, 1)?)?;
    let dc_mean = read_f32_vec(get_binding(bindings, 2)?)?;

    let kv_lora_rank = dc_mean.len();
    let wht_block = select_gpu_wht_block(kv_lora_rank).map_err(|e| exec_err(&e))? as usize;
    let q_per_head = in_q
        .len()
        .checked_div(p.num_heads as usize)
        .ok_or_else(|| DeviceError::ExecutionFailed {
            reason: "dispatch_mla_decode_wht_kv4: num_heads must be non-zero".to_owned(),
        })?;
    let qk_rope_dim = q_per_head.saturating_sub(p.qk_nope_dim as usize);

    let use_q4 = (p.flags & WHT_ATTN_FLAG_USE_Q4_KVB) != 0;
    let (kv_b_f32, kv_b_q4, out_idx) = if use_q4 {
        let wq = read_u32_vec(get_binding(bindings, 3)?)?;
        let sb = read_u32_vec(get_binding(bindings, 4)?)?;
        (None, Some((wq, sb)), 5usize)
    } else {
        let w = read_f32_vec(get_binding(bindings, 3)?)?;
        (Some(w), None, 4usize)
    };
    let out_ref = get_binding(bindings, out_idx)?;
    let mut out_attn = read_f32_vec(out_ref)?;

    let mut next_idx = out_idx + 1;
    let sel_pages = if p.page_tokens > 0 {
        let v = read_u32_vec(get_binding(bindings, next_idx)?)?;
        next_idx += 1;
        Some(v)
    } else {
        None
    };
    let step_words = if next_idx < bindings.len() {
        Some(read_u32_vec(get_binding(bindings, next_idx)?)?)
    } else {
        None
    };

    let kv_b_ref = if let Some((ref wq, ref sb)) = kv_b_q4 {
        MlaKvBWeightsRef::Q4 { wq, packed_sb: sb }
    } else if let Some(ref w) = kv_b_f32 {
        MlaKvBWeightsRef::F32(w)
    } else {
        return Err(DeviceError::ExecutionFailed {
            reason: "missing MLA kv_b weights".to_owned(),
        });
    };

    let inputs = MlaWhtKv4CpuInputs {
        in_q: &in_q,
        kv_latent_words: &kv_latent,
        dc_mean: &dc_mean,
        kv_b: kv_b_ref,
        selected_pages: sel_pages.as_deref(),
        step_words: step_words.as_deref(),
        kv_lora_rank,
        qk_rope_dim,
        wht_block,
    };
    mla_decode_wht_kv4_cpu(&inputs, &p, &mut out_attn).map_err(|e| exec_err(&e))?;
    write_f32_slice(out_ref, &out_attn)
}

pub(super) fn dispatch_wht_page_score(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: WhtPageScoreParams = extract_params(params)?;
    if p.score_stride == 0 || p.num_kv_groups == 0 {
        return Ok(());
    }
    let wht_block = select_gpu_wht_block(p.head_dim as usize).map_err(|e| exec_err(&e))? as usize;
    let in_q = read_f32_vec(get_binding(bindings, 0)?)?;
    let sk = read_u32_vec(get_binding(bindings, 1)?)?;
    let out_ref = get_binding(bindings, 2)?;
    let mut out_scores = read_f32_vec(out_ref)?;
    let step_words = if bindings.len() > 3 {
        Some(read_u32_vec(get_binding(bindings, 3)?)?)
    } else {
        None
    };
    wht_page_score_cpu(
        &in_q,
        &sk,
        step_words.as_deref(),
        &p,
        wht_block,
        &mut out_scores,
    )
    .map_err(|e| exec_err(&e))?;
    write_f32_slice(out_ref, &out_scores)
}

pub(super) fn dispatch_wht_page_topk(
    bindings: &[BufferRef<'_>],
    params: &[u8],
) -> Result<(), DeviceError> {
    let p: WhtPageTopkParams = extract_params(params)?;
    if p.num_kv_groups == 0 || p.top_k == 0 {
        return Ok(());
    }
    let scores = read_f32_vec(get_binding(bindings, 0)?)?;
    let out_ref = get_binding(bindings, 1)?;
    let mut out_pages = read_u32_vec(out_ref)?;
    let step_words = if bindings.len() > 2 {
        Some(read_u32_vec(get_binding(bindings, 2)?)?)
    } else {
        None
    };
    wht_page_topk_cpu(&scores, step_words.as_deref(), &p, &mut out_pages)
        .map_err(|e| exec_err(&e))?;
    write_u32_slice(out_ref, &out_pages)
}
