//! Tail of `dspark_distil`: 1-layer `MTP` sidecar optimizer and `.safetensors` serialization
//! (`L120.E.1`, `L120.G.3`).

use std::{collections::BTreeMap, path::Path};

use flm_common::{DType, Shape};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, WriterProvenance};

use super::{
    CachedDistilBlock, CachedTargetBlock, DEFAULT_TARGET_TAPPED_LAYERS, DW_PREV_MIX, DW_SELF_MIX,
    DistilError, DsparkBlockActs, DsparkGradRefs, DsparkWeightRefs, JobSeededRng,
    MARKOV_CANDIDATE_CAP, PROB_EPS, SidecarOptOutcome, SpeculativeHeadTrainConfig,
    SpeculativeHeadTrainMode, SpeculativeHeadTrainReceipt, TARGET_TAPPED_LAYER_COUNT,
    TEACHER_EXTRACTED_BLOCK_COUNT, TEACHER_SOFTMAX_INV_TEMP, TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT,
    TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT, TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT,
    TENSOR_DFLASH_DW_FC1_WEIGHT, TENSOR_DFLASH_DW_FC2_WEIGHT, TENSOR_DFLASH_FC_WEIGHT,
    TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT, TENSOR_DFLASH_SELECTOR_WK_WEIGHT,
    TENSOR_DFLASH_SELECTOR_WQ_WEIGHT, TENSOR_MTP_DECODER_WEIGHT, TENSOR_MTP_EH_PROJ_WEIGHT,
    TENSOR_MTP_ENORM_WEIGHT, TENSOR_MTP_HNORM_WEIGHT, TENSOR_MTP_SHARED_HEAD_NORM_WEIGHT,
    TeacherForwardLayer, build_cached_blocks_and_frozen_vocab, decode_tensor_to_f32,
    dspark_backprop_block, dspark_markov_selector_step, extract_teacher_blocks_from_checkpoint,
    load_teacher_layer_weights, matvec_backward, matvec_forward, rmsnorm_backward, rmsnorm_forward,
    slice_or_project_weight, softmax_and_sparse_kl, usize_to_f32,
};

fn rand_weights(rng: &mut JobSeededRng, scale: f32, n: usize) -> Vec<f32> {
    std::iter::repeat_with(|| rng.uniform_signed_f32(scale))
        .take(n)
        .collect()
}

fn accumulate_dspark_block_step(
    (d, b_len, concat_dim, rank, top_k, num_markov_cands): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    (inv_sqrt_rank, total_positions): (f32, f32),
    frozen_vocab: &[f32],
    block: &CachedTargetBlock,
    (fwd_weights, (sel_query_w, sel_key_w)): (DsparkWeightRefs<'_>, (&[f32], &[f32])),
    (bwd_grads, (grad_sel_query, grad_sel_key)): (DsparkGradRefs<'_>, (&mut [f32], &mut [f32])),
) -> f32 {
    let (u_fc, g_enc, inv_rms_enc, kv_in_per_pos, a_bar_per_pos, m_per_pos, h_per_pos) =
        dspark_forward_block_positions((d, b_len, concat_dim), block, fwd_weights);

    let mut block_kl_sum = 0.0_f32;
    let mut dh_per_pos = vec![vec![0.0_f32; d]; b_len];
    for ((h_pos, t_probs), dh_pos) in h_per_pos
        .iter()
        .zip(block.teacher_probs.iter())
        .zip(dh_per_pos.iter_mut())
    {
        let mut logits = vec![0.0_f32; top_k];
        matvec_forward(frozen_vocab, top_k, d, h_pos, &mut logits);
        let mut d_logits = vec![0.0_f32; top_k];
        block_kl_sum += softmax_and_sparse_kl(&logits, t_probs, &mut d_logits);
        for (&dl_raw, v_row) in d_logits
            .iter()
            .take(top_k)
            .zip(frozen_vocab.chunks_exact(d))
        {
            let dl = dl_raw / total_positions;
            for (dh_j, &vr_j) in dh_pos.iter_mut().zip(v_row.iter()) {
                *dh_j += vr_j * dl;
            }
        }
    }

    dspark_markov_selector_step(
        (d, b_len, rank, num_markov_cands),
        (inv_sqrt_rank, total_positions),
        frozen_vocab,
        block,
        &h_per_pos,
        (sel_query_w, sel_key_w),
        (grad_sel_query, grad_sel_key, &mut dh_per_pos),
    );
    let fwd_acts: DsparkBlockActs<'_> = (
        &u_fc,
        &g_enc,
        &kv_in_per_pos,
        &a_bar_per_pos,
        &m_per_pos,
        &dh_per_pos,
    );
    dspark_backprop_block(
        (d, b_len, concat_dim, inv_rms_enc),
        block,
        fwd_acts,
        fwd_weights,
        bwd_grads,
    );
    block_kl_sum
}

fn init_dspark_weights(
    rng: &mut JobSeededRng,
    (d, concat_dim, rank): (usize, usize, usize),
) -> [Vec<f32>; 9] {
    let init_scale_fc = (1.0_f32 / usize_to_f32(concat_dim)).sqrt() * 0.25;
    let init_scale_d = (1.0_f32 / usize_to_f32(d)).sqrt() * 0.25;
    [
        rand_weights(rng, init_scale_fc, d * concat_dim),
        vec![1.0_f32; d],
        rand_weights(rng, init_scale_d, d * d),
        rand_weights(rng, init_scale_d, d * d),
        rand_weights(rng, init_scale_d, d * d),
        rand_weights(rng, init_scale_d, d * d),
        rand_weights(rng, init_scale_d, d * d),
        rand_weights(rng, init_scale_d, rank * d),
        rand_weights(rng, init_scale_d, rank * d),
    ]
}

pub(super) fn optimize_dspark_sidecar(
    config: &SpeculativeHeadTrainConfig,
    frozen_vocab: &[f32],
    blocks: &[CachedTargetBlock],
    rng: &mut JobSeededRng,
) -> SidecarOptOutcome {
    let d = config.hidden_size.max(4);
    let concat_dim = TARGET_TAPPED_LAYER_COUNT * config.target_hidden_size.max(4);
    let b_len = config.block_size.max(2);
    let rank = config.selector_rank.max(2);
    let top_k = config.top_k_teacher.max(8);
    let steps = config.steps.max(1);
    let lr = config.learning_rate.max(1.0e-4);

    let [
        mut w_fc,
        mut w_norm_enc,
        mut cross_key_w,
        mut cross_val_w,
        mut cross_out_w,
        mut conv_first_w,
        mut conv_second_w,
        mut sel_query_w,
        mut sel_key_w,
    ] = init_dspark_weights(rng, (d, concat_dim, rank));

    let (mut initial_kl, mut final_kl) = (0.0_f32, 0.0_f32);
    let inv_sqrt_rank = 1.0_f32 / usize_to_f32(rank).sqrt();
    let num_markov_cands = top_k.min(MARKOV_CANDIDATE_CAP);
    let total_positions = usize_to_f32((blocks.len() * b_len).max(1));

    for step in 0..steps {
        let mut grad_fc_w = vec![0.0_f32; d * concat_dim];
        let mut dw_norm_enc = vec![0.0_f32; d];
        let [
            mut grad_cross_key,
            mut grad_cross_val,
            mut grad_cross_out,
            mut dw_fc1_grad,
            mut dw_fc2_grad,
        ] = std::array::from_fn(|_idx| vec![0.0_f32; d * d]);
        let (mut grad_sel_query, mut grad_sel_key) =
            (vec![0.0_f32; rank * d], vec![0.0_f32; rank * d]);
        let mut step_kl_sum = 0.0_f32;

        for block in blocks {
            step_kl_sum += accumulate_dspark_block_step(
                (d, b_len, concat_dim, rank, top_k, num_markov_cands),
                (inv_sqrt_rank, total_positions),
                frozen_vocab,
                block,
                (
                    (
                        &w_fc,
                        &w_norm_enc,
                        &cross_key_w,
                        &cross_val_w,
                        &cross_out_w,
                        &conv_first_w,
                        &conv_second_w,
                    ),
                    (&sel_query_w, &sel_key_w),
                ),
                (
                    (
                        &mut grad_fc_w,
                        &mut dw_norm_enc,
                        &mut grad_cross_key,
                        &mut grad_cross_val,
                        &mut grad_cross_out,
                        &mut dw_fc1_grad,
                        &mut dw_fc2_grad,
                    ),
                    (&mut grad_sel_query, &mut grad_sel_key),
                ),
            );
        }

        let mean_kl = step_kl_sum / total_positions;
        if step == 0 {
            initial_kl = mean_kl;
        }
        final_kl = mean_kl;

        for (w, g) in [
            (&mut w_fc, &grad_fc_w),
            (&mut w_norm_enc, &dw_norm_enc),
            (&mut cross_key_w, &grad_cross_key),
            (&mut cross_val_w, &grad_cross_val),
            (&mut cross_out_w, &grad_cross_out),
            (&mut conv_first_w, &dw_fc1_grad),
            (&mut conv_second_w, &dw_fc2_grad),
            (&mut sel_query_w, &grad_sel_query),
            (&mut sel_key_w, &grad_sel_key),
        ] {
            for (wi, &gi) in w.iter_mut().zip(g.iter()) {
                *wi -= lr * gi;
            }
        }
    }

    let (sq, rk) = (Shape::from([d, d]), Shape::from([rank, d]));
    let tensors = [
        (TENSOR_DFLASH_FC_WEIGHT, Shape::from([d, concat_dim]), w_fc),
        (
            TENSOR_DFLASH_OUTPUT_NORM_ENC_WEIGHT,
            Shape::from([d]),
            w_norm_enc,
        ),
        (TENSOR_DFLASH_SELECTOR_WQ_WEIGHT, rk, sel_query_w),
        (TENSOR_DFLASH_SELECTOR_WK_WEIGHT, rk, sel_key_w),
        (TENSOR_DFLASH_DW_FC1_WEIGHT, sq, conv_first_w),
        (TENSOR_DFLASH_DW_FC2_WEIGHT, sq, conv_second_w),
        (TENSOR_DFLASH_CROSS_ATTN_WK_WEIGHT, sq, cross_key_w),
        (TENSOR_DFLASH_CROSS_ATTN_WV_WEIGHT, sq, cross_val_w),
        (TENSOR_DFLASH_CROSS_ATTN_WO_WEIGHT, sq, cross_out_w),
    ]
    .into_iter()
    .map(|(n, s, w)| (n.to_owned(), s, w))
    .collect();

    (initial_kl, final_kl, tensors)
}

pub(super) type ForwardBlockPositions = (
    Vec<f32>,
    Vec<f32>,
    f32,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
    Vec<Vec<f32>>,
);

pub(super) fn dspark_forward_block_positions(
    dims: (usize, usize, usize),
    block: &CachedTargetBlock,
    weights: DsparkWeightRefs<'_>,
) -> ForwardBlockPositions {
    let (d, b_len, concat_dim) = dims;
    let (w_fc, w_norm_enc, cross_key_w, cross_val_w, cross_out_w, conv_first_w, conv_second_w) =
        weights;
    let mut u_fc = vec![0.0_f32; d];
    matvec_forward(w_fc, d, concat_dim, &block.concat_target_hidden, &mut u_fc);
    let mut g_enc = vec![0.0_f32; d];
    let inv_rms_enc = rmsnorm_forward(&u_fc, w_norm_enc, &mut g_enc);
    let mut k_ctx = vec![0.0_f32; d];
    let mut v_ctx = vec![0.0_f32; d];
    matvec_forward(cross_key_w, d, d, &g_enc, &mut k_ctx);
    matvec_forward(cross_val_w, d, d, &g_enc, &mut v_ctx);

    let mut kv_in_per_pos = vec![vec![0.0_f32; d]; b_len];
    let mut a_per_pos = vec![vec![0.0_f32; d]; b_len];
    for (pos, (((kv_in_pos, a_pos), tgt_h_pos), tok_emb_pos)) in kv_in_per_pos
        .iter_mut()
        .zip(a_per_pos.iter_mut())
        .zip(block.per_pos_target_hidden.iter())
        .zip(block.per_pos_token_embed.iter())
        .enumerate()
    {
        let pos_scale = 1.0_f32 / usize_to_f32(pos + 1).sqrt();
        for (((kvi, &vc), &kc), &th) in kv_in_pos
            .iter_mut()
            .zip(v_ctx.iter())
            .zip(k_ctx.iter())
            .zip(tgt_h_pos.iter())
        {
            *kvi = vc + pos_scale * kc + 0.5_f32 * th;
        }
        let mut attn_proj = vec![0.0_f32; d];
        matvec_forward(cross_out_w, d, d, kv_in_pos, &mut attn_proj);
        for ((ap, &te), &atp) in a_pos
            .iter_mut()
            .zip(tok_emb_pos.iter())
            .zip(attn_proj.iter())
        {
            *ap = 0.65_f32 * te + atp;
        }
    }

    let mut a_bar_per_pos = vec![vec![0.0_f32; d]; b_len];
    let mut m_per_pos = vec![vec![0.0_f32; d]; b_len];
    let mut h_per_pos = vec![vec![0.0_f32; d]; b_len];
    for pos in 0..b_len {
        let prev = pos.saturating_sub(1);
        let (Some(a_cur), Some(a_prev)) = (a_per_pos.get(pos), a_per_pos.get(prev)) else {
            continue;
        };
        if let Some(a_bar_pos) = a_bar_per_pos.get_mut(pos) {
            for ((ab_j, &ac_j), &ap_j) in a_bar_pos.iter_mut().zip(a_cur.iter()).zip(a_prev.iter())
            {
                *ab_j = DW_SELF_MIX * ac_j + DW_PREV_MIX * ap_j;
            }
            if let Some(m_pos) = m_per_pos.get_mut(pos) {
                matvec_forward(conv_first_w, d, d, a_bar_pos, m_pos);
                let mut dw2_out = vec![0.0_f32; d];
                matvec_forward(conv_second_w, d, d, m_pos, &mut dw2_out);
                if let Some(h_pos) = h_per_pos.get_mut(pos) {
                    for ((hj, &ac_j), &dw_j) in
                        h_pos.iter_mut().zip(a_cur.iter()).zip(dw2_out.iter())
                    {
                        *hj = ac_j + dw_j;
                    }
                }
            }
        }
    }
    (
        u_fc,
        g_enc,
        inv_rms_enc,
        kv_in_per_pos,
        a_bar_per_pos,
        m_per_pos,
        h_per_pos,
    )
}

const META_KEY_KIND: &str = "kind";
const META_KEY_DFLASH_TARGET_LAYERS: &str = "dflash.target_layers";
const META_KEY_DFLASH_BLOCK_SIZE: &str = "dflash.block_size";
const META_KEY_SHARED_VOCAB_ZERO_COPY: &str = "shared_vocab_zero_copy";
const META_KEY_SPARSE_TEACHER_BYTES_PER_POS: &str = "sparse_teacher_bytes_per_pos";
const META_VAL_TRUE: &str = "true";
const PROVENANCE_SOURCE_DIGEST: &str = "cached_target_multilayer_hidden_and_sparse_topk";
const PROVENANCE_SOURCE_SCHEME: &str = "Plain(F32)";
const PROVENANCE_TARGET_SCHEME: &str = "Plain(F16)";
const PROVENANCE_ESTIMATOR_DSPARK: &str = "SparseKL_BilinearMarkov_DSpark";
const PROVENANCE_ESTIMATOR_MTP: &str = "SparseKL_MtpNextK";
const PROVENANCE_WRITER_VERSION: &str = env!("CARGO_PKG_VERSION");

type MtpWeightRefs<'a> = (&'a [f32], &'a [f32], &'a [f32], &'a [f32], &'a [f32]);
type MtpGradRefs<'a> = (
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
    &'a mut [f32],
);

fn mtp_forward_backward_pos(
    (d, two_d, top_k, total_positions): (usize, usize, usize, f32),
    (tok_emb, tgt_h, teacher_probs): (&[f32], &[f32], &[f32]),
    frozen_vocab: &[f32],
    (w_eh_proj, embed_norm_w, hidden_norm_w, w_decoder, w_shared_head_norm): MtpWeightRefs<'_>,
    (dw_eh_proj, grad_embed_norm, grad_hidden_norm, dw_decoder, dw_shared_head_norm): MtpGradRefs<
        '_,
    >,
) -> f32 {
    let (mut e_normed, mut h_normed) = (vec![0.0_f32; d], vec![0.0_f32; d]);
    let inv_rms_e = rmsnorm_forward(tok_emb, embed_norm_w, &mut e_normed);
    let inv_rms_h = rmsnorm_forward(tgt_h, hidden_norm_w, &mut h_normed);

    let mut eh_concat = vec![0.0_f32; two_d];
    let (eh_left, eh_right) = eh_concat.split_at_mut(d);
    eh_left.copy_from_slice(&e_normed);
    eh_right.copy_from_slice(&h_normed);

    let (mut m_fused, mut dec_proj, mut u_dec, mut out_normed) = (
        vec![0.0_f32; d],
        vec![0.0_f32; d],
        vec![0.0_f32; d],
        vec![0.0_f32; d],
    );
    matvec_forward(w_eh_proj, d, two_d, &eh_concat, &mut m_fused);
    matvec_forward(w_decoder, d, d, &m_fused, &mut dec_proj);
    for ((u_j, &m_j), &dec_j) in u_dec.iter_mut().zip(m_fused.iter()).zip(dec_proj.iter()) {
        *u_j = m_j + dec_j;
    }
    let inv_rms_out = rmsnorm_forward(&u_dec, w_shared_head_norm, &mut out_normed);

    let (mut logits, mut d_logits) = (vec![0.0_f32; top_k], vec![0.0_f32; top_k]);
    matvec_forward(frozen_vocab, top_k, d, &out_normed, &mut logits);
    let kl = softmax_and_sparse_kl(&logits, teacher_probs, &mut d_logits);

    let mut d_out_normed = vec![0.0_f32; d];
    for (&dl_raw, v_row) in d_logits
        .iter()
        .take(top_k)
        .zip(frozen_vocab.chunks_exact(d))
    {
        let dl = dl_raw / total_positions;
        for (do_j, &v_j) in d_out_normed.iter_mut().zip(v_row.iter()) {
            *do_j += v_j * dl;
        }
    }

    let (mut du_dec, mut dm_from_dec, mut dm_fused, mut d_eh_concat) = (
        vec![0.0_f32; d],
        vec![0.0_f32; d],
        vec![0.0_f32; d],
        vec![0.0_f32; two_d],
    );
    rmsnorm_backward(
        &u_dec,
        w_shared_head_norm,
        inv_rms_out,
        &d_out_normed,
        dw_shared_head_norm,
        &mut du_dec,
    );
    matvec_backward(
        w_decoder,
        d,
        d,
        &m_fused,
        &du_dec,
        dw_decoder,
        &mut dm_from_dec,
    );
    for ((dm_j, &du_j), &ddec_j) in dm_fused
        .iter_mut()
        .zip(du_dec.iter())
        .zip(dm_from_dec.iter())
    {
        *dm_j = du_j + ddec_j;
    }
    matvec_backward(
        w_eh_proj,
        d,
        two_d,
        &eh_concat,
        &dm_fused,
        dw_eh_proj,
        &mut d_eh_concat,
    );

    let (deh_embed, deh_hidden) = d_eh_concat.split_at(d);
    let (mut grad_embed_unused, mut grad_hidden_unused) = (vec![0.0_f32; d], vec![0.0_f32; d]);
    rmsnorm_backward(
        tok_emb,
        embed_norm_w,
        inv_rms_e,
        deh_embed,
        grad_embed_norm,
        &mut grad_embed_unused,
    );
    rmsnorm_backward(
        tgt_h,
        hidden_norm_w,
        inv_rms_h,
        deh_hidden,
        grad_hidden_norm,
        &mut grad_hidden_unused,
    );
    kl
}

pub(super) fn optimize_mtp_sidecar(
    config: &SpeculativeHeadTrainConfig,
    frozen_vocab: &[f32],
    blocks: &[CachedTargetBlock],
    rng: &mut JobSeededRng,
) -> SidecarOptOutcome {
    let d = config.hidden_size.max(4);
    let two_d = 2 * d;
    let b_len = config.block_size.max(2);
    let top_k = config.top_k_teacher.max(8);
    let steps = config.steps.max(1);
    let lr = config.learning_rate.max(1.0e-4);

    let init_scale = (1.0_f32 / usize_to_f32(two_d)).sqrt() * 0.25;
    let mut w_eh_proj = rand_weights(rng, init_scale, d * two_d);
    let mut embed_norm_w = vec![1.0_f32; d];
    let mut hidden_norm_w = vec![1.0_f32; d];
    let mut w_decoder = rand_weights(rng, init_scale, d * d);
    let mut w_shared_head_norm = vec![1.0_f32; d];

    let (mut initial_kl, mut final_kl) = (0.0_f32, 0.0_f32);
    let total_positions = usize_to_f32((blocks.len() * b_len).max(1));

    for step in 0..steps {
        let mut dw_eh_proj = vec![0.0_f32; d * two_d];
        let mut grad_embed_norm = vec![0.0_f32; d];
        let mut grad_hidden_norm = vec![0.0_f32; d];
        let mut dw_decoder = vec![0.0_f32; d * d];
        let mut dw_shared_head_norm = vec![0.0_f32; d];
        let mut step_kl_sum = 0.0_f32;

        for block in blocks {
            for ((tok_emb, tgt_h), t_probs) in block
                .per_pos_token_embed
                .iter()
                .zip(block.per_pos_target_hidden.iter())
                .zip(block.teacher_probs.iter())
                .take(b_len)
            {
                step_kl_sum += mtp_forward_backward_pos(
                    (d, two_d, top_k, total_positions),
                    (tok_emb, tgt_h, t_probs),
                    frozen_vocab,
                    (
                        &w_eh_proj,
                        &embed_norm_w,
                        &hidden_norm_w,
                        &w_decoder,
                        &w_shared_head_norm,
                    ),
                    (
                        &mut dw_eh_proj,
                        &mut grad_embed_norm,
                        &mut grad_hidden_norm,
                        &mut dw_decoder,
                        &mut dw_shared_head_norm,
                    ),
                );
            }
        }

        let mean_kl = step_kl_sum / total_positions;
        if step == 0 {
            initial_kl = mean_kl;
        }
        final_kl = mean_kl;

        for (w, g) in [
            (&mut w_eh_proj, &dw_eh_proj),
            (&mut embed_norm_w, &grad_embed_norm),
            (&mut hidden_norm_w, &grad_hidden_norm),
            (&mut w_decoder, &dw_decoder),
            (&mut w_shared_head_norm, &dw_shared_head_norm),
        ] {
            for (wi, &gi) in w.iter_mut().zip(g.iter()) {
                *wi -= lr * gi;
            }
        }
    }

    let tensors = [
        (
            TENSOR_MTP_EH_PROJ_WEIGHT,
            Shape::from([d, two_d]),
            w_eh_proj,
        ),
        (TENSOR_MTP_ENORM_WEIGHT, Shape::from([d]), embed_norm_w),
        (TENSOR_MTP_HNORM_WEIGHT, Shape::from([d]), hidden_norm_w),
        (TENSOR_MTP_DECODER_WEIGHT, Shape::from([d, d]), w_decoder),
        (
            TENSOR_MTP_SHARED_HEAD_NORM_WEIGHT,
            Shape::from([d]),
            w_shared_head_norm,
        ),
    ]
    .into_iter()
    .map(|(n, s, w)| (n.to_owned(), s, w))
    .collect();

    (initial_kl, final_kl, tensors)
}

fn validate_custom_distil_blocks(
    config: &SpeculativeHeadTrainConfig,
    blocks: &[CachedDistilBlock],
) -> Result<(), DistilError> {
    if blocks.is_empty() {
        return Err(DistilError::InvalidConfig(
            "train_speculative_head_with_cached_blocks requires non-empty custom_blocks".to_owned(),
        ));
    }
    let expected_concat_dim = TARGET_TAPPED_LAYER_COUNT * config.target_hidden_size.max(4);
    let expected_b_len = config.block_size.max(2);
    let expected_d = config.hidden_size.max(4);
    let expected_top_k = config.top_k_teacher.max(8);
    for block in blocks {
        if block.concat_target_hidden.len() != expected_concat_dim
            || block.per_pos_target_hidden.len() != expected_b_len
            || block.per_pos_token_embed.len() != expected_b_len
            || block.teacher_probs.len() != expected_b_len
            || block
                .per_pos_target_hidden
                .iter()
                .any(|h| h.len() != expected_d)
            || block
                .per_pos_token_embed
                .iter()
                .any(|e| e.len() != expected_d)
            || block
                .teacher_probs
                .iter()
                .any(|p| p.len() != expected_top_k)
        {
            return Err(DistilError::InvalidConfig(
                "custom_blocks dimensions do not match SpeculativeHeadTrainConfig".to_owned(),
            ));
        }
    }
    Ok(())
}

fn build_sidecar_metadata(config: &SpeculativeHeadTrainConfig) -> BTreeMap<String, String> {
    let bytes_per_pos = CachedDistilBlock::serialized_bytes_per_pos(config.top_k_teacher);
    let provenance = WriterProvenance {
        source_digests: vec![PROVENANCE_SOURCE_DIGEST.to_owned()],
        source_scheme: PROVENANCE_SOURCE_SCHEME.to_owned(),
        target_scheme: PROVENANCE_TARGET_SCHEME.to_owned(),
        group_size: 0,
        estimator: match config.mode {
            SpeculativeHeadTrainMode::DSpark => PROVENANCE_ESTIMATOR_DSPARK.to_owned(),
            SpeculativeHeadTrainMode::Mtp => PROVENANCE_ESTIMATOR_MTP.to_owned(),
        },
        calibration_digest: None,
        writer_version: PROVENANCE_WRITER_VERSION.to_owned(),
        command_line: format!(
            "flm train-head --mode {} --block-size {} --steps {}",
            config.mode.as_str(),
            config.block_size,
            config.steps
        ),
    };
    let mut metadata = BTreeMap::new();
    provenance.insert_into(&mut metadata);
    for (k, v) in [
        (META_KEY_KIND, config.mode.as_str().to_owned()),
        (
            META_KEY_DFLASH_TARGET_LAYERS,
            format!("{DEFAULT_TARGET_TAPPED_LAYERS:?}"),
        ),
        (META_KEY_DFLASH_BLOCK_SIZE, config.block_size.to_string()),
        (META_KEY_SHARED_VOCAB_ZERO_COPY, META_VAL_TRUE.to_owned()),
        (
            META_KEY_SPARSE_TEACHER_BYTES_PER_POS,
            bytes_per_pos.to_string(),
        ),
    ] {
        metadata.insert(k.to_owned(), v);
    }
    metadata
}

/// Train a `DSpark` block-diffusion or `MTP` speculative decoding sidecar head (`L120.E.1`, `L120.G.3`)
/// using optional caller-provided multi-layer target activations (`custom_blocks`) and serialize the
/// weights to `output_path`.
///
/// # Errors
/// Returns [`Error`] if configuration parameters or `custom_blocks` dimensions are invalid, or writing the `.safetensors` file fails.
pub(super) fn train_speculative_head_with_cached_blocks(
    config: &SpeculativeHeadTrainConfig,
    custom_blocks: Option<&[CachedDistilBlock]>,
    output_path: &Path,
) -> Result<SpeculativeHeadTrainReceipt, DistilError> {
    if config.hidden_size == 0 || config.target_hidden_size == 0 || config.block_size == 0 {
        return Err(DistilError::InvalidConfig(
            "train_speculative_head requires non-zero hidden_size, target_hidden_size, and block_size".to_owned(),
        ));
    }
    if let Some(blocks) = custom_blocks {
        validate_custom_distil_blocks(config, blocks)?;
    }
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| DistilError::Checkpoint(e.to_string()))?;
    }

    let mut rng = JobSeededRng::new(config.seed);
    let (frozen_vocab, default_blocks) = if custom_blocks.is_some() {
        build_cached_blocks_and_frozen_vocab(config, output_path.parent(), &mut rng)
    } else {
        extract_teacher_blocks_from_checkpoint(config, output_path.parent())?
    };
    let active_blocks: &[CachedDistilBlock] = custom_blocks.unwrap_or(&default_blocks);
    let (initial_kl_loss, final_kl_loss, tensor_entries) = match config.mode {
        SpeculativeHeadTrainMode::DSpark => {
            optimize_dspark_sidecar(config, &frozen_vocab, active_blocks, &mut rng)
        }
        SpeculativeHeadTrainMode::Mtp => {
            optimize_mtp_sidecar(config, &frozen_vocab, active_blocks, &mut rng)
        }
    };
    let mut declared = Vec::with_capacity(tensor_entries.len());
    let mut payloads = Vec::with_capacity(tensor_entries.len());
    for (name, shape, vals) in tensor_entries {
        declared.push(
            DeclaredTensor::new(name.clone(), DType::F16, shape).map_err(|e| {
                DistilError::InvalidConfig(format!("declare sidecar tensor '{name}': {e}"))
            })?,
        );
        let f16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        payloads.push((name, f16_bytes));
    }
    let metadata = build_sidecar_metadata(config);
    let mut writer = AtomicFileSafeTensorsWriter::create(output_path, declared, metadata)
        .map_err(|e| DistilError::Checkpoint(format!("create sidecar safetensors: {e}")))?;
    for (name, bytes) in &payloads {
        writer
            .write_tensor(name, bytes)
            .map_err(|e| DistilError::Checkpoint(format!("write sidecar tensor '{name}': {e}")))?;
    }
    let writer_receipt = writer
        .finish()
        .map_err(|e| DistilError::Checkpoint(format!("finish sidecar safetensors: {e}")))?;
    Ok(SpeculativeHeadTrainReceipt {
        mode: config.mode,
        initial_kl_loss,
        final_kl_loss,
        steps_completed: config.steps.max(1),
        output_safetensors_path: output_path.to_path_buf(),
        bytes_written: writer_receipt.total_bytes,
        shared_vocab_zero_copy: true,
    })
}

/// Train a `DSpark` block-diffusion or `MTP` speculative decoding sidecar head (`L120.E.1`,
/// `docs/design/ollama_comparison.md` §10.4) and serialize the weights to `output_path`.
///
/// # Errors
/// Returns [`DistilError`] if configuration parameters are invalid or writing the `.safetensors` file fails.
pub(super) fn train_speculative_head(
    config: &SpeculativeHeadTrainConfig,
    output_path: &Path,
) -> Result<SpeculativeHeadTrainReceipt, DistilError> {
    train_speculative_head_with_cached_blocks(config, None, output_path)
}

type MoeExpertsBundle = (
    Option<(usize, Vec<f32>)>,
    Vec<(Vec<f32>, Vec<f32>, Vec<f32>)>,
);

pub(super) fn load_teacher_moe_experts(
    st: &flm_safetensors::SafeTensors,
    prefix_exact: &str,
    d: usize,
) -> MoeExpertsBundle {
    let mut moe_router = None;
    let mut moe_experts = Vec::new();
    if let Some(router_raw) = decode_tensor_to_f32(st, &format!("{prefix_exact}.mlp.gate.weight"))
        .or_else(|| decode_tensor_to_f32(st, &format!("{prefix_exact}.mlp.router.weight")))
        && router_raw.len() >= 2 * d
    {
        let num_exp = router_raw.len().div_euclid(d).clamp(2, 16);
        for exp_idx in 0..num_exp {
            let eg = decode_tensor_to_f32(
                st,
                &format!("{prefix_exact}.mlp.experts.{exp_idx}.gate_proj.weight"),
            );
            let eu = decode_tensor_to_f32(
                st,
                &format!("{prefix_exact}.mlp.experts.{exp_idx}.up_proj.weight"),
            );
            let ed = decode_tensor_to_f32(
                st,
                &format!("{prefix_exact}.mlp.experts.{exp_idx}.down_proj.weight"),
            );
            if let (Some(g_w), Some(u_w), Some(d_w)) = (eg, eu, ed) {
                moe_experts.push((
                    slice_or_project_weight(&g_w, d, d, 0, 0.35),
                    slice_or_project_weight(&u_w, d, d, 0, 0.35),
                    slice_or_project_weight(&d_w, d, d, 0, 0.35),
                ));
            }
        }
        if !moe_experts.is_empty() {
            let n_exp = moe_experts.len();
            moe_router = Some((
                n_exp,
                slice_or_project_weight(&router_raw, n_exp, d, 0, 1.0),
            ));
        }
    }
    (moe_router, moe_experts)
}

fn apply_rope_pair_in_place(vec: &mut [f32], pos: usize) {
    let pairs = vec.len().div_euclid(2);
    let dim_f = usize_to_f32((pairs * 2).max(2));
    let pos_f = usize_to_f32(pos);
    for (p_idx, [x0, x1]) in vec.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let freq = 1.0_f32 / 10_000.0_f32.powf(usize_to_f32(2 * p_idx) / dim_f);
        let (sin_a, cos_a) = (pos_f * freq).sin_cos();
        let (v0, v1) = (*x0, *x1);
        *x0 = v0 * cos_a - v1 * sin_a;
        *x1 = v0 * sin_a + v1 * cos_a;
    }
}

fn eval_teacher_ffn_pos(
    layer: &TeacherForwardLayer,
    x_norm2: &[f32],
    d: usize,
    ffn_out: &mut [f32],
) {
    if let Some((num_exp, ref router_w)) = layer.moe_router
        && !layer.moe_experts.is_empty()
    {
        let mut r_logits = vec![0.0_f32; num_exp];
        matvec_forward(router_w, num_exp, d, x_norm2, &mut r_logits);
        let mut ranked: Vec<(usize, f32)> = r_logits.into_iter().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let top2 = ranked.get(..2.min(ranked.len())).unwrap_or(&ranked);
        let max_r = top2
            .iter()
            .map(|(_, v)| *v)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum_r: f32 = top2
            .iter()
            .map(|(_, v)| (*v - max_r).exp())
            .sum::<f32>()
            .max(PROB_EPS);
        for &(e_idx, rl) in top2 {
            let gw = (rl - max_r).exp() / sum_r;
            if let Some((eg, eu, ed)) = layer.moe_experts.get(e_idx) {
                let (mut g_vec, mut u_vec, mut sw_vec, mut e_out) = (
                    vec![0.0_f32; d],
                    vec![0.0_f32; d],
                    vec![0.0_f32; d],
                    vec![0.0_f32; d],
                );
                matvec_forward(eg, d, d, x_norm2, &mut g_vec);
                matvec_forward(eu, d, d, x_norm2, &mut u_vec);
                for ((sw, &gv), &uv) in sw_vec.iter_mut().zip(g_vec.iter()).zip(u_vec.iter()) {
                    *sw = (gv / (1.0_f32 + (-gv).exp())) * uv;
                }
                matvec_forward(ed, d, d, &sw_vec, &mut e_out);
                for (fo, &eo) in ffn_out.iter_mut().zip(e_out.iter()) {
                    *fo += gw * eo;
                }
            }
        }
    } else {
        let (mut gate_vec, mut up_vec, mut swiglu_vec) =
            (vec![0.0_f32; d], vec![0.0_f32; d], vec![0.0_f32; d]);
        matvec_forward(&layer.gate_proj, d, d, x_norm2, &mut gate_vec);
        matvec_forward(&layer.up_proj, d, d, x_norm2, &mut up_vec);
        for ((sw, &gv), &uv) in swiglu_vec
            .iter_mut()
            .zip(gate_vec.iter())
            .zip(up_vec.iter())
        {
            *sw = (gv / (1.0_f32 + (-gv).exp())) * uv;
        }
        matvec_forward(&layer.down_proj, d, d, &swiglu_vec, ffn_out);
    }
}

fn eval_teacher_layer_forward(
    layer: &TeacherForwardLayer,
    h_seq: &mut [Vec<f32>],
    d: usize,
    residual_scale: f32,
) {
    let b_len = h_seq.len();
    let inv_sqrt_d = 1.0_f32 / usize_to_f32(d).sqrt();
    let mut q_all = vec![vec![0.0_f32; d]; b_len];
    let mut k_all = vec![vec![0.0_f32; d]; b_len];
    let mut v_all = vec![vec![0.0_f32; d]; b_len];

    for pos in 0..b_len {
        let mut x_norm1 = vec![0.0_f32; d];
        if let Some(h_pos) = h_seq.get(pos) {
            rmsnorm_forward(h_pos, &layer.input_norm, &mut x_norm1);
        }
        if let (Some(q_pos), Some(k_pos), Some(v_pos)) =
            (q_all.get_mut(pos), k_all.get_mut(pos), v_all.get_mut(pos))
        {
            matvec_forward(&layer.q_proj, d, d, &x_norm1, q_pos);
            matvec_forward(&layer.k_proj, d, d, &x_norm1, k_pos);
            matvec_forward(&layer.v_proj, d, d, &x_norm1, v_pos);
            apply_rope_pair_in_place(q_pos, pos);
            apply_rope_pair_in_place(k_pos, pos);
        }
    }

    for pos in 0..b_len {
        let Some(q_pos) = q_all.get(pos) else {
            continue;
        };
        let mut scores = vec![0.0_f32; pos + 1];
        for (src, score_slot) in scores.iter_mut().enumerate() {
            if let Some(k_src) = k_all.get(src) {
                *score_slot = q_pos
                    .iter()
                    .zip(k_src.iter())
                    .map(|(&qv, &kv)| qv * kv)
                    .sum::<f32>()
                    * inv_sqrt_d;
            }
        }
        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_s = 0.0_f32;
        for sc in &mut scores {
            *sc = (*sc - max_s).exp();
            sum_s += *sc;
        }
        let inv_sum_s = 1.0_f32 / sum_s.max(PROB_EPS);
        let mut attn_ctx = vec![0.0_f32; d];
        for (src, &sc) in scores.iter().enumerate() {
            let w = sc * inv_sum_s;
            if let Some(v_src) = v_all.get(src) {
                for (ac, &vv) in attn_ctx.iter_mut().zip(v_src.iter()) {
                    *ac += w * vv;
                }
            }
        }
        let mut attn_out = vec![0.0_f32; d];
        matvec_forward(&layer.o_proj, d, d, &attn_ctx, &mut attn_out);

        let Some(h_pos) = h_seq.get_mut(pos) else {
            continue;
        };
        for (hj, &ao) in h_pos.iter_mut().zip(attn_out.iter()) {
            *hj += residual_scale * ao;
        }

        let mut x_norm2 = vec![0.0_f32; d];
        rmsnorm_forward(h_pos, &layer.post_attn_norm, &mut x_norm2);
        let mut ffn_out = vec![0.0_f32; d];
        eval_teacher_ffn_pos(layer, &x_norm2, d, &mut ffn_out);
        for (hj, &fo) in h_pos.iter_mut().zip(ffn_out.iter()) {
            *hj += residual_scale * fo;
        }
    }
}

fn resolve_tapped_layers(
    st: &flm_safetensors::SafeTensors,
) -> (usize, [usize; TARGET_TAPPED_LAYER_COUNT]) {
    let mut max_ckpt_layer = 0_usize;
    let mut found_any_layer = false;
    for name in st.header().tensors.keys() {
        if let Some(rest) = name.strip_prefix("model.layers.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(l_idx) = idx_str.parse::<usize>()
        {
            found_any_layer = true;
            max_ckpt_layer = max_ckpt_layer.max(l_idx);
        }
    }
    let ckpt_layer_count = if found_any_layer {
        max_ckpt_layer + 1
    } else {
        1
    };
    let max_tapped = DEFAULT_TARGET_TAPPED_LAYERS
        .last()
        .copied()
        .unwrap_or(31)
        .max(1);
    let mut tapped_layers = DEFAULT_TARGET_TAPPED_LAYERS;
    if ckpt_layer_count <= max_tapped {
        if ckpt_layer_count >= TARGET_TAPPED_LAYER_COUNT {
            let mut prev = None;
            for (slot, (dst, &def_l)) in tapped_layers
                .iter_mut()
                .zip(DEFAULT_TARGET_TAPPED_LAYERS.iter())
                .enumerate()
            {
                let raw = (def_l * (ckpt_layer_count - 1)).div_euclid(max_tapped);
                let min_allowed = prev.map_or(0, |p: usize| p + 1);
                let max_allowed = ckpt_layer_count - (TARGET_TAPPED_LAYER_COUNT - slot);
                let chosen = raw.clamp(min_allowed, max_allowed);
                *dst = chosen;
                prev = Some(chosen);
            }
        } else {
            for (slot, dst) in tapped_layers.iter_mut().enumerate() {
                *dst = (slot * ckpt_layer_count).div_euclid(TARGET_TAPPED_LAYER_COUNT);
            }
        }
    }
    (ckpt_layer_count.max(1), tapped_layers)
}

fn compute_teacher_pos_probs(
    h_pos: &[f32],
    final_norm: &[f32],
    lm_head_weights: &[f32],
    (d, top_k): (usize, usize),
) -> (Vec<f32>, Vec<f32>) {
    let mut tgt_h = vec![0.0_f32; d];
    rmsnorm_forward(h_pos, final_norm, &mut tgt_h);
    let mut teacher_logits = vec![0.0_f32; top_k];
    matvec_forward(lm_head_weights, top_k, d, &tgt_h, &mut teacher_logits);
    let max_logit = teacher_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |a, b| {
            a.max(b * TEACHER_SOFTMAX_INV_TEMP)
        });
    let mut probs = vec![0.0_f32; top_k];
    let mut sum_exp = 0.0_f32;
    for (p_slot, &l_val) in probs.iter_mut().zip(teacher_logits.iter()) {
        let e = (l_val * TEACHER_SOFTMAX_INV_TEMP - max_logit).exp();
        *p_slot = e;
        sum_exp += e;
    }
    let inv_sum = 1.0_f32 / sum_exp.max(PROB_EPS);
    for p_slot in &mut probs {
        *p_slot *= inv_sum;
    }
    (tgt_h, probs)
}

pub(super) fn run_multilayer_teacher_forward_blocks(
    st: &flm_safetensors::SafeTensors,
    frozen_vocab: &[f32],
    vocab_floats: &[f32],
    corpus_tokens: &[usize],
    (d, d_target, b_len, top_k): (usize, usize, usize, usize),
) -> Vec<CachedDistilBlock> {
    let (total_forward_layers, tapped_layers) = resolve_tapped_layers(st);
    let residual_scale = 1.0_f32 / usize_to_f32(total_forward_layers * 2).sqrt();
    let forward_layers: Vec<TeacherForwardLayer> = (0..total_forward_layers)
        .map(|l_idx| load_teacher_layer_weights(st, l_idx, d, vocab_floats))
        .collect();
    let final_norm = decode_tensor_to_f32(st, "model.norm.weight").map_or_else(
        || vec![1.0_f32; d],
        |v| slice_or_project_weight(&v, 1, d, 0, 1.0),
    );
    let lm_head_weights = decode_tensor_to_f32(st, "lm_head.weight").map_or_else(
        || frozen_vocab.to_vec(),
        |v| slice_or_project_weight(&v, top_k, d, 0, 1.0),
    );
    let concat_dim = TARGET_TAPPED_LAYER_COUNT * d_target;
    let inv_b_len = 1.0_f32 / usize_to_f32(b_len.max(1));
    let mut blocks = Vec::with_capacity(TEACHER_EXTRACTED_BLOCK_COUNT);

    for ex_idx in 0..TEACHER_EXTRACTED_BLOCK_COUNT {
        let per_pos_token_embed: Vec<Vec<f32>> = (0..b_len)
            .map(|pos| {
                let tok_idx = corpus_tokens
                    .get(ex_idx * b_len + pos)
                    .map_or(pos % top_k, |&tok| tok % top_k);
                let tok_start = tok_idx * d;
                (0..d)
                    .map(|j| frozen_vocab.get(tok_start + j).copied().unwrap_or(0.0_f32))
                    .collect()
            })
            .collect();

        let mut h_seq = per_pos_token_embed.clone();
        let mut concat_target_hidden = vec![0.0_f32; concat_dim];

        for (l_idx, layer) in forward_layers.iter().enumerate() {
            eval_teacher_layer_forward(layer, &mut h_seq, d, residual_scale);
            for (tap_slot, &tapped_idx) in tapped_layers.iter().enumerate() {
                if tapped_idx == l_idx {
                    let tap_start = tap_slot * d_target;
                    for j in 0..d_target {
                        let pooled: f32 = h_seq
                            .iter()
                            .enumerate()
                            .map(|(pos, h_pos)| {
                                h_pos.get((j + pos) % d).copied().unwrap_or(0.0_f32) * inv_b_len
                            })
                            .sum();
                        if let Some(dst) = concat_target_hidden.get_mut(tap_start + j) {
                            *dst = pooled;
                        }
                    }
                }
            }
        }

        let mut per_pos_target_hidden = Vec::with_capacity(b_len);
        let mut teacher_probs = Vec::with_capacity(b_len);
        for h_pos in &h_seq {
            let (tgt_h, probs) =
                compute_teacher_pos_probs(h_pos, &final_norm, &lm_head_weights, (d, top_k));
            per_pos_target_hidden.push(tgt_h);
            teacher_probs.push(probs);
        }

        blocks.push(CachedTargetBlock {
            concat_target_hidden,
            per_pos_target_hidden,
            per_pos_token_embed,
            teacher_probs,
        });
    }

    blocks
}
