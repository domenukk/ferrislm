//! Synthetic runtime-gap fixture builders (`Gemma4-Unified`, `GLM-5.3 mHC`, `LFM3`, `DeepSeek-V4`).

use super::{TensorEntry, push_bf16, push_bf16_const, push_f32_vals};

/// Build synthetic `gemma4_unified` `SafeTensors` entries (omitting `v_proj` on full layer 1).
#[must_use]
pub(crate) fn build_gemma4_unified_entries() -> Vec<TensorEntry> {
    let mut e = Vec::new();
    push_bf16(
        &mut e,
        "language_model.model.embed_tokens.weight",
        vec![48, 64],
        1,
        0.3,
    );
    push_bf16_const(&mut e, "language_model.model.norm.weight", vec![64], 1.0);
    for (l, hd) in [(0usize, 16usize), (1usize, 32usize)] {
        let lp = format!("language_model.model.layers.{l}");
        push_bf16_const(
            &mut e,
            format!("{lp}.input_layernorm.weight"),
            vec![64],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.post_attention_layernorm.weight"),
            vec![64],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.pre_feedforward_layernorm.weight"),
            vec![64],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.post_feedforward_layernorm.weight"),
            vec![64],
            1.0,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.q_proj.weight"),
            vec![4 * hd, 64],
            10 + l,
            0.2,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.k_proj.weight"),
            vec![2 * hd, 64],
            12 + l,
            0.2,
        );
        if l == 0 {
            push_bf16(
                &mut e,
                format!("{lp}.self_attn.v_proj.weight"),
                vec![2 * hd, 64],
                14,
                0.2,
            );
        }
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.o_proj.weight"),
            vec![64, 4 * hd],
            16 + l,
            0.2,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.self_attn.q_norm.weight"),
            vec![hd],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.self_attn.k_norm.weight"),
            vec![hd],
            1.0,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.gate_proj.weight"),
            vec![64, 64],
            20 + l,
            0.15,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.up_proj.weight"),
            vec![64, 64],
            22 + l,
            0.15,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.down_proj.weight"),
            vec![64, 64],
            24 + l,
            0.15,
        );
    }
    e
}

/// Build synthetic 2-layer `GLM-5.3-Flash` (`glm5_next`) Sinkhorn `mHC` entries.
#[must_use]
pub(crate) fn build_glm5_mhc_entries(b_res_off_diag: f32) -> Vec<TensorEntry> {
    let (h, v, inter, n_streams) = (64usize, 48usize, 64usize, 4usize);
    let flat_dim = n_streams * h;
    let mut e = Vec::new();
    push_bf16(&mut e, "model.embed_tokens.weight", vec![v, h], 1, 0.3);
    push_bf16_const(&mut e, "model.norm.weight", vec![h], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![v, h], 2, 0.25);

    let mut b_res = vec![b_res_off_diag; n_streams * n_streams];
    for r in 0..n_streams {
        b_res[r * n_streams + r] = 0.8;
    }
    for l in 0..2usize {
        let lp = format!("model.layers.{l}");
        push_bf16_const(&mut e, format!("{lp}.input_layernorm.weight"), vec![h], 1.0);
        push_bf16_const(
            &mut e,
            format!("{lp}.post_attention_layernorm.weight"),
            vec![h],
            1.0,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.q_a_proj.weight"),
            vec![64, h],
            10 + l,
            0.2,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.self_attn.q_a_layernorm.weight"),
            vec![64],
            1.0,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.q_b_proj.weight"),
            vec![96, 64],
            11 + l,
            0.2,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
            vec![72, h],
            12 + l,
            0.2,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.self_attn.kv_a_layernorm.weight"),
            vec![64],
            1.0,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.kv_b_proj.weight"),
            vec![128, 64],
            13 + l,
            0.2,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.o_proj.weight"),
            vec![h, 64],
            14 + l,
            0.2,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, h],
            15 + l,
            0.15,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, h],
            16 + l,
            0.15,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.down_proj.weight"),
            vec![h, inter],
            17 + l,
            0.15,
        );

        for (s_idx, site) in ["attn_mhc", "mlp_mhc"].into_iter().enumerate() {
            let sp = format!("{lp}.{site}");
            push_f32_vals(
                &mut e,
                format!("{sp}.b_pre"),
                vec![n_streams],
                &[0.8, -0.6, 0.4, -0.9],
            );
            push_f32_vals(
                &mut e,
                format!("{sp}.b_post"),
                vec![n_streams],
                &[1.2, -0.8, 0.5, -1.0],
            );
            push_f32_vals(
                &mut e,
                format!("{sp}.b_res"),
                vec![n_streams, n_streams],
                &b_res,
            );
            push_f32_vals(&mut e, format!("{sp}.alpha_pre"), vec![1], &[0.01]);
            push_f32_vals(&mut e, format!("{sp}.alpha_post"), vec![1], &[0.01]);
            push_f32_vals(&mut e, format!("{sp}.alpha_res"), vec![1], &[0.01]);
            push_bf16(
                &mut e,
                format!("{sp}.phi_pre"),
                vec![n_streams, flat_dim],
                50 + l * 10 + s_idx * 3,
                0.1,
            );
            push_bf16(
                &mut e,
                format!("{sp}.phi_post"),
                vec![n_streams, flat_dim],
                51 + l * 10 + s_idx * 3,
                0.1,
            );
            push_bf16(
                &mut e,
                format!("{sp}.phi_res"),
                vec![n_streams * n_streams, flat_dim],
                52 + l * 10 + s_idx * 3,
                0.1,
            );
        }
    }
    e
}

/// Build synthetic 3-layer `LiquidAI/LFM3` (`conv_L_cache = 7` + SWA + full attn + sandwich norms).
#[must_use]
pub(crate) fn build_lfm3_entries(conv_tap0_val: f32, sandwich_scale: f32) -> Vec<TensorEntry> {
    let (h, v, inter, hd, conv_k) = (64usize, 48usize, 64usize, 16usize, 7usize);
    let mut e = Vec::new();
    push_bf16(&mut e, "model.embed_tokens.weight", vec![v, h], 1, 0.35);
    push_bf16_const(&mut e, "model.norm.weight", vec![h], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![v, h], 2, 0.25);

    for l in 0..3usize {
        let lp = format!("model.layers.{l}");
        push_bf16_const(&mut e, format!("{lp}.input_layernorm.weight"), vec![h], 1.0);
        push_bf16_const(
            &mut e,
            format!("{lp}.post_self_attn_layernorm.weight"),
            vec![h],
            sandwich_scale,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.post_attention_layernorm.weight"),
            vec![h],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.post_feedforward_layernorm.weight"),
            vec![h],
            sandwich_scale,
        );
        if l == 0 {
            push_bf16(
                &mut e,
                format!("{lp}.conv.in_proj.weight"),
                vec![3 * h, h],
                10,
                0.25,
            );
            let mut conv_w = vec![0.0_f32; h * conv_k];
            for ch in 0..h {
                conv_w[ch * conv_k] = conv_tap0_val;
                conv_w[ch * conv_k + (conv_k - 1)] = 0.8;
            }
            push_f32_vals(
                &mut e,
                format!("{lp}.conv.conv.weight"),
                vec![h, 1, conv_k],
                &conv_w,
            );
            push_bf16(
                &mut e,
                format!("{lp}.conv.out_proj.weight"),
                vec![h, h],
                11,
                0.25,
            );
        } else {
            push_bf16(
                &mut e,
                format!("{lp}.self_attn.q_proj.weight"),
                vec![64, h],
                20 + l,
                0.2,
            );
            push_bf16(
                &mut e,
                format!("{lp}.self_attn.k_proj.weight"),
                vec![32, h],
                22 + l,
                0.2,
            );
            push_bf16(
                &mut e,
                format!("{lp}.self_attn.v_proj.weight"),
                vec![32, h],
                24 + l,
                0.2,
            );
            push_bf16(
                &mut e,
                format!("{lp}.self_attn.o_proj.weight"),
                vec![h, 64],
                26 + l,
                0.2,
            );
            push_bf16_const(
                &mut e,
                format!("{lp}.self_attn.q_norm.weight"),
                vec![hd],
                1.0,
            );
            push_bf16_const(
                &mut e,
                format!("{lp}.self_attn.k_norm.weight"),
                vec![hd],
                1.0,
            );
        }
        push_bf16(
            &mut e,
            format!("{lp}.mlp.gate_proj.weight"),
            vec![inter, h],
            30 + l,
            0.15,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.up_proj.weight"),
            vec![inter, h],
            32 + l,
            0.15,
        );
        push_bf16(
            &mut e,
            format!("{lp}.mlp.down_proj.weight"),
            vec![h, inter],
            34 + l,
            0.15,
        );
    }
    e
}

/// Build synthetic `DeepSeek-V4` compressed `MQA-512` `wkv` + `o_lora_rank` entries.
#[must_use]
pub(crate) fn build_dsv4_wkv_entries(o_norm_scale: f32, wkv_scale: f32) -> Vec<TensorEntry> {
    let (h, v, inter, nh, wkv_hd, rope_d, q_rank, o_rank) = (
        64usize, 48usize, 64usize, 4usize, 32usize, 8usize, 64usize, 64usize,
    );
    let qk_d = wkv_hd + rope_d;
    let mut e = Vec::new();
    push_bf16(&mut e, "model.embed_tokens.weight", vec![v, h], 1, 0.3);
    push_bf16_const(&mut e, "model.norm.weight", vec![h], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![v, h], 2, 0.25);

    let lp = "model.layers.0";
    push_bf16_const(&mut e, format!("{lp}.input_layernorm.weight"), vec![h], 1.0);
    push_bf16_const(
        &mut e,
        format!("{lp}.post_attention_layernorm.weight"),
        vec![h],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.q_a_proj.weight"),
        vec![q_rank, h],
        10,
        0.2,
    );
    push_bf16_const(
        &mut e,
        format!("{lp}.self_attn.q_a_layernorm.weight"),
        vec![q_rank],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.q_b_proj.weight"),
        vec![nh * qk_d, q_rank],
        11,
        0.2,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.wkv.weight"),
        vec![qk_d, h],
        12,
        wkv_scale,
    );
    push_bf16_const(
        &mut e,
        format!("{lp}.self_attn.kv_a_layernorm.weight"),
        vec![wkv_hd],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.o_a_proj.weight"),
        vec![o_rank, nh * wkv_hd],
        13,
        0.2,
    );
    push_bf16_const(
        &mut e,
        format!("{lp}.self_attn.o_a_layernorm.weight"),
        vec![o_rank],
        o_norm_scale,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.o_b_proj.weight"),
        vec![h, o_rank],
        14,
        0.2,
    );
    push_bf16(
        &mut e,
        format!("{lp}.mlp.gate_proj.weight"),
        vec![inter, h],
        15,
        0.15,
    );
    push_bf16(
        &mut e,
        format!("{lp}.mlp.up_proj.weight"),
        vec![inter, h],
        16,
        0.15,
    );
    push_bf16(
        &mut e,
        format!("{lp}.mlp.down_proj.weight"),
        vec![h, inter],
        17,
        0.15,
    );
    e
}

/// Build synthetic `DeepSeek-V4` standard `MLA` + `o_lora_rank` entries.
#[must_use]
pub(crate) fn build_dsv4_mla_olora_entries() -> Vec<TensorEntry> {
    let mut e = Vec::new();
    push_bf16(&mut e, "model.embed_tokens.weight", vec![48, 64], 1, 0.3);
    push_bf16_const(&mut e, "model.norm.weight", vec![64], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![48, 64], 2, 0.25);
    let lp = "model.layers.0";
    push_bf16_const(
        &mut e,
        format!("{lp}.input_layernorm.weight"),
        vec![64],
        1.0,
    );
    push_bf16_const(
        &mut e,
        format!("{lp}.post_attention_layernorm.weight"),
        vec![64],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.q_a_proj.weight"),
        vec![64, 64],
        10,
        0.2,
    );
    push_bf16_const(
        &mut e,
        format!("{lp}.self_attn.q_a_layernorm.weight"),
        vec![64],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.q_b_proj.weight"),
        vec![96, 64],
        11,
        0.2,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
        vec![72, 64],
        12,
        0.2,
    );
    push_bf16_const(
        &mut e,
        format!("{lp}.self_attn.kv_a_layernorm.weight"),
        vec![64],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.kv_b_proj.weight"),
        vec![128, 64],
        13,
        0.2,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.o_a_proj.weight"),
        vec![64, 64],
        14,
        0.2,
    );
    push_bf16_const(
        &mut e,
        format!("{lp}.self_attn.o_a_layernorm.weight"),
        vec![64],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{lp}.self_attn.o_b_proj.weight"),
        vec![64, 64],
        15,
        0.2,
    );
    push_bf16(
        &mut e,
        format!("{lp}.mlp.gate_proj.weight"),
        vec![64, 64],
        16,
        0.15,
    );
    push_bf16(
        &mut e,
        format!("{lp}.mlp.up_proj.weight"),
        vec![64, 64],
        17,
        0.15,
    );
    push_bf16(
        &mut e,
        format!("{lp}.mlp.down_proj.weight"),
        vec![64, 64],
        18,
        0.15,
    );
    e
}

/// Append `Qwen4` n-gram `PLE` weights at `layer_idx` and sparse Lightning Indexer weights on layer `3`.
pub(crate) fn push_qwen4_ple_and_indexer_entries(
    e: &mut Vec<TensorEntry>,
    pfx: &str,
    hidden: usize,
    ple_scale: f32,
    indexer_q_scale: f32,
) {
    let ple_pfx = format!("{pfx}.layers.2.ple");
    push_bf16(
        e,
        format!("{ple_pfx}.embed.weight"),
        vec![16, hidden],
        201,
        ple_scale,
    );
    let mut conv_w = vec![0.0_f32; hidden * 4];
    for ch in 0..hidden {
        conv_w[ch * 4] = 0.25;
        conv_w[ch * 4 + 3] = 0.75;
    }
    push_f32_vals(
        e,
        format!("{ple_pfx}.conv.weight"),
        vec![hidden, 1, 4],
        &conv_w,
    );
    push_bf16_const(e, format!("{ple_pfx}.norm.weight"), vec![hidden], 1.0);

    let idx_pfx = format!("{pfx}.layers.3.self_attn.indexer");
    push_bf16(
        e,
        format!("{idx_pfx}.q_proj.weight"),
        vec![16, hidden],
        210,
        indexer_q_scale,
    );
    push_bf16(
        e,
        format!("{idx_pfx}.k_proj.weight"),
        vec![8, hidden],
        211,
        0.35,
    );
    push_bf16(
        e,
        format!("{idx_pfx}.weights_proj.weight"),
        vec![2, hidden],
        212,
        0.3,
    );
}

/// Build `Amazon-FMR/Ergo` entries with native `MXFP4` (`U8` + `_scale`) across ALL projections.
#[must_use]
pub(crate) fn build_ergo_all_mxfp4_entries() -> Vec<TensorEntry> {
    use flm_common::DType;

    use super::{deterministic_f32, quantize_mxfp4_raw};

    let (hidden, vocab, inter, num_experts) = (64usize, 48usize, 64usize, 4usize);
    let (q_dim, kv_dim, head_dim) = (64usize, 32usize, 16usize);
    let mut e = Vec::new();
    push_bf16(&mut e, "embed_tokens.weight", vec![vocab, hidden], 1, 0.25);
    push_bf16_const(&mut e, "norm.weight", vec![hidden], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![vocab, hidden], 2, 0.2);

    let push_mx = |buf: &mut Vec<TensorEntry>,
                   w_name: String,
                   s_name: String,
                   rows: usize,
                   cols: usize,
                   seed: usize| {
        let vals = deterministic_f32(rows * cols, seed, 0.25);
        let (w_bytes, s_bytes) = quantize_mxfp4_raw(&vals, rows, cols);
        buf.push((w_name, DType::U8, vec![rows, cols.div_euclid(2)], w_bytes));
        buf.push((s_name, DType::U8, vec![rows, cols.div_euclid(32)], s_bytes));
    };

    for l in 0..2usize {
        let lp = format!("layers.{l}");
        push_bf16_const(
            &mut e,
            format!("{lp}.attention_norm.weight"),
            vec![hidden],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.post_attention_norm.weight"),
            vec![hidden],
            1.0,
        );
        push_f32_vals(
            &mut e,
            format!("{lp}.post_attention_residual.scale"),
            vec![1],
            &[1.25],
        );
        push_bf16_const(&mut e, format!("{lp}.ffn_norm.weight"), vec![hidden], 1.0);
        push_bf16_const(
            &mut e,
            format!("{lp}.post_ffn_norm.weight"),
            vec![hidden],
            1.0,
        );
        push_f32_vals(
            &mut e,
            format!("{lp}.post_ffn_residual.scale"),
            vec![1],
            &[1.15],
        );

        push_mx(
            &mut e,
            format!("{lp}.attention.wqkv.weight"),
            format!("{lp}.attention.wqkv_scale"),
            q_dim + 2 * kv_dim,
            hidden,
            10 + l,
        );
        push_mx(
            &mut e,
            format!("{lp}.attention.wo.weight"),
            format!("{lp}.attention.wo_scale"),
            hidden,
            q_dim,
            12 + l,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.attention.q_norm.weight"),
            vec![head_dim],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.attention.k_norm.weight"),
            vec![head_dim],
            1.0,
        );

        if l == 0 {
            push_mx(
                &mut e,
                format!("{lp}.feed_forward.up.weight"),
                format!("{lp}.feed_forward.up_scale"),
                inter * 2,
                hidden,
                20,
            );
            push_mx(
                &mut e,
                format!("{lp}.feed_forward.down.weight"),
                format!("{lp}.feed_forward.down_scale"),
                hidden,
                inter,
                21,
            );
        } else {
            push_bf16(
                &mut e,
                format!("{lp}.feed_forward.gate_kernel"),
                vec![num_experts, hidden],
                30,
                0.2,
            );
            push_f32_vals(
                &mut e,
                format!("{lp}.feed_forward.router_bias"),
                vec![num_experts],
                &[0.3, -0.1, 0.2, -0.2],
            );
            let up_f32 = deterministic_f32(num_experts * 2 * inter * hidden, 31, 0.25);
            let (up_w, up_s) = quantize_mxfp4_raw(&up_f32, num_experts * 2 * inter, hidden);
            e.push((
                format!("{lp}.feed_forward.up_proj"),
                DType::U8,
                vec![num_experts, 2 * inter, hidden.div_euclid(2)],
                up_w,
            ));
            e.push((
                format!("{lp}.feed_forward.up_proj_scale"),
                DType::U8,
                vec![num_experts, 2 * inter, hidden.div_euclid(32)],
                up_s,
            ));
            let dn_f32 = deterministic_f32(num_experts * hidden * inter, 32, 0.25);
            let (dn_w, dn_s) = quantize_mxfp4_raw(&dn_f32, num_experts * hidden, inter);
            e.push((
                format!("{lp}.feed_forward.down_proj"),
                DType::U8,
                vec![num_experts, hidden, inter.div_euclid(2)],
                dn_w,
            ));
            e.push((
                format!("{lp}.feed_forward.down_proj_scale"),
                DType::U8,
                vec![num_experts, hidden, inter.div_euclid(32)],
                dn_s,
            ));
            push_f32_vals(
                &mut e,
                format!("{lp}.feed_forward.expert_output_norm.scale"),
                vec![hidden],
                &vec![1.0; hidden],
            );
            push_mx(
                &mut e,
                format!("{lp}.feed_forward.shared_up_proj"),
                format!("{lp}.feed_forward.shared_up_proj_scale"),
                inter * 2,
                hidden,
                35,
            );
            push_mx(
                &mut e,
                format!("{lp}.feed_forward.shared_down_proj"),
                format!("{lp}.feed_forward.shared_down_proj_scale"),
                hidden,
                inter,
                36,
            );
            push_f32_vals(
                &mut e,
                format!("{lp}.feed_forward.shared_expert_output_norm.scale"),
                vec![hidden],
                &vec![1.25; hidden],
            );
        }
    }
    e
}
