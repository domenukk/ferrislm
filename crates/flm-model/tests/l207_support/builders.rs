//! Synthetic `SafeTensors` and GGUF fixture builders for late-2026 architectures (`Track L207.B`).

use flm_common::DType;
use flm_safetensors::{GgufMetadataValue as MV, GgufTensorType as GT, build_gguf_v3_bytes};

use super::{
    TensorEntry, deterministic_f32, f32_bytes, push_bf16, push_bf16_const, push_f32_vals,
    quantize_mxfp4_raw,
};

fn push_qwen4_mlp_entries(
    e: &mut Vec<TensorEntry>,
    lp: &str,
    l: usize,
    hidden: usize,
    inter: usize,
    num_experts: usize,
) {
    let mp = format!("{lp}.mlp");
    push_bf16(
        e,
        format!("{mp}.gate.weight"),
        vec![num_experts, hidden],
        70 + l,
        0.2,
    );
    push_bf16(
        e,
        format!("{mp}.experts.gate_proj.weight"),
        vec![num_experts, inter, hidden],
        75 + l,
        0.12,
    );
    push_bf16(
        e,
        format!("{mp}.experts.up_proj.weight"),
        vec![num_experts, inter, hidden],
        80 + l,
        0.12,
    );
    push_bf16(
        e,
        format!("{mp}.experts.down_proj.weight"),
        vec![num_experts, hidden, inter],
        85 + l,
        0.12,
    );
    push_bf16(
        e,
        format!("{mp}.shared_expert.gate_proj.weight"),
        vec![inter, hidden],
        90 + l,
        0.12,
    );
    push_bf16(
        e,
        format!("{mp}.shared_expert.up_proj.weight"),
        vec![inter, hidden],
        95 + l,
        0.12,
    );
    push_bf16(
        e,
        format!("{mp}.shared_expert.down_proj.weight"),
        vec![hidden, inter],
        100 + l,
        0.12,
    );
    push_bf16(
        e,
        format!("{mp}.shared_expert_gate.weight"),
        vec![1, hidden],
        105 + l,
        0.1,
    );
}

/// Build synthetic `Qwen/Qwen4-35B-A3B` `SafeTensors` entries (`model.language_model.*`, 4-stream HC).
#[must_use]
pub(crate) fn build_qwen4_tiny_entries(
    hidden: usize,
    vocab: usize,
    inter: usize,
    num_experts: usize,
    hc_count: usize,
    hc_lowrank: usize,
    inject_val: f32,
) -> Vec<TensorEntry> {
    let mut e = Vec::new();
    let pfx = "model.language_model";
    push_bf16(
        &mut e,
        format!("{pfx}.embed_tokens.weight"),
        vec![vocab, hidden],
        1,
        0.25,
    );
    push_bf16_const(&mut e, format!("{pfx}.norm.weight"), vec![hidden], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![vocab, hidden], 2, 0.2);

    push_bf16_const(
        &mut e,
        format!("{pfx}.hyper_connection_mixer.hc_norm.weight"),
        vec![hidden],
        1.0,
    );
    push_bf16(
        &mut e,
        format!("{pfx}.hyper_connection_mixer.input_mix_weight_down.weight"),
        vec![hc_lowrank, hidden],
        3,
        0.15,
    );
    push_bf16(
        &mut e,
        format!("{pfx}.hyper_connection_mixer.input_mix_weight_up.weight"),
        vec![hc_count, hc_lowrank],
        4,
        0.2,
    );

    let (qk_lin_heads, v_lin_heads, lin_hd) = (2usize, 4usize, 16usize);
    let fused_qkv = qk_lin_heads * lin_hd * 2 + v_lin_heads * lin_hd;
    let v_rows = v_lin_heads * lin_hd;

    for l in 0..4usize {
        let lp = format!("{pfx}.layers.{l}");
        push_bf16_const(
            &mut e,
            format!("{lp}.input_layernorm.weight"),
            vec![hidden],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.post_attention_layernorm.weight"),
            vec![hidden],
            1.0,
        );

        for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
            push_f32_vals(
                &mut e,
                format!("{lp}.{site}.block_inject_weight.weight"),
                vec![hc_count],
                &vec![inject_val; hc_count],
            );
            push_bf16_const(
                &mut e,
                format!("{lp}.{site}.hc_norm.weight"),
                vec![hidden],
                1.0,
            );
            push_bf16(
                &mut e,
                format!("{lp}.{site}.input_mix_weight_down.weight"),
                vec![hc_lowrank, hidden],
                10 + l,
                0.1,
            );
            push_bf16(
                &mut e,
                format!("{lp}.{site}.input_mix_weight_up.weight"),
                vec![hc_count * hc_count + 2 * hc_count, hc_lowrank],
                20 + l,
                0.1,
            );
        }

        if l < 3 {
            let la = format!("{lp}.linear_attn");
            push_bf16(
                &mut e,
                format!("{la}.in_proj_qkv.weight"),
                vec![fused_qkv, hidden],
                30 + l,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{la}.in_proj_z.weight"),
                vec![v_rows, hidden],
                35 + l,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{la}.in_proj_a.weight"),
                vec![v_lin_heads, hidden],
                40 + l,
                0.1,
            );
            push_bf16(
                &mut e,
                format!("{la}.in_proj_b.weight"),
                vec![v_lin_heads, hidden],
                45 + l,
                0.1,
            );
            push_bf16(
                &mut e,
                format!("{la}.conv1d.weight"),
                vec![fused_qkv, 4, 1],
                50 + l,
                0.2,
            );
            push_bf16_const(&mut e, format!("{la}.A_log"), vec![v_lin_heads], -0.5);
            push_bf16_const(&mut e, format!("{la}.dt_bias"), vec![v_lin_heads], -1.0);
            push_bf16_const(&mut e, format!("{la}.norm.weight"), vec![lin_hd], 1.0);
            push_bf16(
                &mut e,
                format!("{la}.out_proj.weight"),
                vec![hidden, v_rows],
                55 + l,
                0.15,
            );
        } else {
            let sa = format!("{lp}.self_attn");
            push_bf16(
                &mut e,
                format!("{sa}.q_proj.weight"),
                vec![128, hidden],
                60,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{sa}.k_proj.weight"),
                vec![32, hidden],
                61,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{sa}.v_proj.weight"),
                vec![32, hidden],
                62,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{sa}.o_proj.weight"),
                vec![hidden, 64],
                63,
                0.15,
            );
            push_bf16_const(&mut e, format!("{sa}.q_norm.weight"), vec![16], 1.0);
            push_bf16_const(&mut e, format!("{sa}.k_norm.weight"), vec![16], 1.0);
        }

        push_qwen4_mlp_entries(&mut e, &lp, l, hidden, inter, num_experts);
    }
    e
}

/// Build synthetic `openbmb/MiniCPM5-15B-A2.5B` `SafeTensors` entries (gated Q + `PerExpert` MoE).
#[must_use]
pub(crate) fn build_minicpm5_entries(
    hidden: usize,
    vocab: usize,
    dense_inter: usize,
    moe_inter: usize,
    num_experts: usize,
    e_bias_val: f32,
    q_gate_scale: f32,
) -> Vec<TensorEntry> {
    let mut e = Vec::new();
    push_bf16(
        &mut e,
        "model.embed_tokens.weight",
        vec![vocab, hidden],
        1,
        0.25,
    );
    push_bf16_const(&mut e, "model.norm.weight", vec![hidden], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![vocab, hidden], 2, 0.2);

    for l in 0..2usize {
        let lp = format!("model.layers.{l}");
        push_bf16_const(
            &mut e,
            format!("{lp}.input_layernorm.weight"),
            vec![hidden],
            1.0,
        );
        push_bf16_const(
            &mut e,
            format!("{lp}.post_attention_layernorm.weight"),
            vec![hidden],
            1.0,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.q_proj.weight"),
            vec![128, hidden],
            10 + l,
            q_gate_scale,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.k_proj.weight"),
            vec![32, hidden],
            12 + l,
            0.2,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.v_proj.weight"),
            vec![32, hidden],
            14 + l,
            0.2,
        );
        push_bf16(
            &mut e,
            format!("{lp}.self_attn.o_proj.weight"),
            vec![hidden, 64],
            16 + l,
            0.2,
        );
        if l == 0 {
            push_bf16(
                &mut e,
                format!("{lp}.mlp.gate_proj.weight"),
                vec![dense_inter, hidden],
                20,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{lp}.mlp.up_proj.weight"),
                vec![dense_inter, hidden],
                21,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{lp}.mlp.down_proj.weight"),
                vec![hidden, dense_inter],
                22,
                0.15,
            );
        } else {
            push_bf16(
                &mut e,
                format!("{lp}.mlp.gate.weight"),
                vec![num_experts, hidden],
                30,
                0.2,
            );
            let bias_vals: Vec<f32> = (0..num_experts)
                .map(|idx| if idx == 0 { e_bias_val } else { -e_bias_val })
                .collect();
            push_f32_vals(
                &mut e,
                format!("{lp}.mlp.gate.e_score_correction_bias"),
                vec![num_experts],
                &bias_vals,
            );
            push_bf16(
                &mut e,
                format!("{lp}.mlp.shared_experts.gate_proj.weight"),
                vec![moe_inter, hidden],
                31,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{lp}.mlp.shared_experts.up_proj.weight"),
                vec![moe_inter, hidden],
                32,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{lp}.mlp.shared_experts.down_proj.weight"),
                vec![hidden, moe_inter],
                33,
                0.15,
            );
            for exp in 0..num_experts {
                let ep = format!("{lp}.mlp.experts.{exp}");
                push_bf16(
                    &mut e,
                    format!("{ep}.gate_proj.weight"),
                    vec![moe_inter, hidden],
                    40 + exp * 3,
                    0.15,
                );
                push_bf16(
                    &mut e,
                    format!("{ep}.up_proj.weight"),
                    vec![moe_inter, hidden],
                    41 + exp * 3,
                    0.15,
                );
                push_bf16(
                    &mut e,
                    format!("{ep}.down_proj.weight"),
                    vec![hidden, moe_inter],
                    42 + exp * 3,
                    0.15,
                );
            }
        }
    }
    e
}

/// Build synthetic `minicpm5_moe` GGUF v3 bytes.
pub(crate) fn build_minicpm5_gguf_bytes() -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    const H: u64 = 64;
    const V: u64 = 48;
    const D_INTER: u64 = 64;
    const M_INTER: u64 = 64;
    const NE: u64 = 4;
    let h_usize = usize::try_from(H)?;
    let meta = vec![
        (
            "general.architecture",
            MV::String("minicpm5_moe".to_owned()),
        ),
        ("minicpm5_moe.embedding_length", MV::U32(64)),
        ("minicpm5_moe.block_count", MV::U32(2)),
        ("minicpm5_moe.context_length", MV::U32(1024)),
        ("minicpm5_moe.vocab_size", MV::U32(48)),
        ("minicpm5_moe.attention.head_count", MV::U32(4)),
        ("minicpm5_moe.attention.head_count_kv", MV::U32(2)),
        ("minicpm5_moe.attention.key_length", MV::U32(16)),
        ("minicpm5_moe.attention.use_gated_attention", MV::Bool(true)),
        ("minicpm5_moe.feed_forward_length", MV::U32(64)),
        ("minicpm5_moe.leading_dense_block_count", MV::U32(1)),
        ("minicpm5_moe.expert_count", MV::U32(4)),
        ("minicpm5_moe.expert_used_count", MV::U32(2)),
        ("minicpm5_moe.expert_feed_forward_length", MV::U32(64)),
        (
            "minicpm5_moe.expert_shared_feed_forward_length",
            MV::U32(64),
        ),
        ("minicpm5_moe.expert_weights_scale", MV::F32(3.66)),
        (
            "minicpm5_moe.attention.layer_norm_rms_epsilon",
            MV::F32(1e-6),
        ),
        ("minicpm5_moe.rope.freq_base", MV::F32(5_000_000.0)),
    ];
    let mut gguf_data: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    let add_f32 = |buf: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                   name: String,
                   dims: Vec<u64>,
                   seed: usize,
                   scale: f32| {
        let numel: usize = dims
            .iter()
            .map(|&d| usize::try_from(d).expect("dim"))
            .product();
        buf.push((
            name,
            dims,
            f32_bytes(&deterministic_f32(numel, seed, scale)),
        ));
    };
    add_f32(
        &mut gguf_data,
        "token_embd.weight".to_owned(),
        vec![H, V],
        1,
        0.25,
    );
    gguf_data.push((
        "output_norm.weight".to_owned(),
        vec![H],
        f32_bytes(&vec![1.0; h_usize]),
    ));
    add_f32(
        &mut gguf_data,
        "output.weight".to_owned(),
        vec![H, V],
        2,
        0.2,
    );
    for l in 0..2usize {
        gguf_data.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![H],
            f32_bytes(&vec![1.0; h_usize]),
        ));
        gguf_data.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![H],
            f32_bytes(&vec![1.0; h_usize]),
        ));
        add_f32(
            &mut gguf_data,
            format!("blk.{l}.attn_q.weight"),
            vec![H, 128],
            10 + l,
            0.2,
        );
        add_f32(
            &mut gguf_data,
            format!("blk.{l}.attn_k.weight"),
            vec![H, 32],
            12 + l,
            0.2,
        );
        add_f32(
            &mut gguf_data,
            format!("blk.{l}.attn_v.weight"),
            vec![H, 32],
            14 + l,
            0.2,
        );
        add_f32(
            &mut gguf_data,
            format!("blk.{l}.attn_output.weight"),
            vec![64, H],
            16 + l,
            0.2,
        );
        if l == 0 {
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_gate.weight"),
                vec![H, D_INTER],
                20,
                0.15,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_up.weight"),
                vec![H, D_INTER],
                21,
                0.15,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_down.weight"),
                vec![D_INTER, H],
                22,
                0.15,
            );
        } else {
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![H, NE],
                30,
                0.2,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_gate_shexp.weight"),
                vec![H, M_INTER],
                31,
                0.15,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_up_shexp.weight"),
                vec![H, M_INTER],
                32,
                0.15,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_down_shexp.weight"),
                vec![M_INTER, H],
                33,
                0.15,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![H, M_INTER, NE],
                34,
                0.15,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![H, M_INTER, NE],
                35,
                0.15,
            );
            add_f32(
                &mut gguf_data,
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![M_INTER, H, NE],
                36,
                0.15,
            );
        }
    }
    let descs: Vec<(&str, &[u64], GT, &[u8])> = gguf_data
        .iter()
        .map(|(n, d, b)| (n.as_str(), d.as_slice(), GT::F32, b.as_slice()))
        .collect();
    Ok(build_gguf_v3_bytes(&meta, &descs, 32)?)
}

/// Build synthetic `Amazon-FMR/Ergo` `SafeTensors` entries (`MXFP4` + fused `wqkv`/`up` + norms).
#[must_use]
pub(crate) fn build_ergo_tiny_entries(
    post_attn_res_scale: f32,
    post_ffn_res_scale: f32,
    expert_out_norm_scale: f32,
) -> Vec<TensorEntry> {
    let (hidden, vocab, dense_inter, moe_inter, shared_inter, num_experts) =
        (64usize, 48usize, 64usize, 64usize, 64usize, 4usize);
    let (q_dim, kv_dim, head_dim) = (64usize, 32usize, 16usize);
    let mut e = Vec::new();
    push_bf16(&mut e, "embed_tokens.weight", vec![vocab, hidden], 1, 0.25);
    push_bf16_const(&mut e, "norm.weight", vec![hidden], 1.0);
    push_bf16(&mut e, "lm_head.weight", vec![vocab, hidden], 2, 0.2);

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
            &[post_attn_res_scale],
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
            &[post_ffn_res_scale],
        );

        push_bf16(
            &mut e,
            format!("{lp}.attention.wqkv.weight"),
            vec![q_dim + 2 * kv_dim, hidden],
            10 + l,
            0.15,
        );
        push_bf16(
            &mut e,
            format!("{lp}.attention.wo.weight"),
            vec![hidden, q_dim],
            12 + l,
            0.15,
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
            push_bf16(
                &mut e,
                format!("{lp}.feed_forward.up.weight"),
                vec![dense_inter * 2, hidden],
                20,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{lp}.feed_forward.down.weight"),
                vec![hidden, dense_inter],
                21,
                0.15,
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

            let up_f32 = deterministic_f32(num_experts * 2 * moe_inter * hidden, 31, 0.25);
            let (up_w, up_s) = quantize_mxfp4_raw(&up_f32, num_experts * 2 * moe_inter, hidden);
            e.push((
                format!("{lp}.feed_forward.up_proj"),
                DType::U8,
                vec![num_experts, 2 * moe_inter, hidden.div_euclid(2)],
                up_w,
            ));
            e.push((
                format!("{lp}.feed_forward.up_proj_scale"),
                DType::U8,
                vec![num_experts, 2 * moe_inter, hidden.div_euclid(32)],
                up_s,
            ));

            let dn_f32 = deterministic_f32(num_experts * hidden * moe_inter, 32, 0.25);
            let (dn_w, dn_s) = quantize_mxfp4_raw(&dn_f32, num_experts * hidden, moe_inter);
            e.push((
                format!("{lp}.feed_forward.down_proj"),
                DType::U8,
                vec![num_experts, hidden, moe_inter.div_euclid(2)],
                dn_w,
            ));
            e.push((
                format!("{lp}.feed_forward.down_proj_scale"),
                DType::U8,
                vec![num_experts, hidden, moe_inter.div_euclid(32)],
                dn_s,
            ));

            push_f32_vals(
                &mut e,
                format!("{lp}.feed_forward.expert_output_norm.scale"),
                vec![hidden],
                &vec![expert_out_norm_scale; hidden],
            );
            push_bf16(
                &mut e,
                format!("{lp}.feed_forward.shared_up_proj"),
                vec![shared_inter * 2, hidden],
                35,
                0.15,
            );
            push_bf16(
                &mut e,
                format!("{lp}.feed_forward.shared_down_proj"),
                vec![hidden, shared_inter],
                36,
                0.15,
            );
            push_f32_vals(
                &mut e,
                format!("{lp}.feed_forward.shared_expert_output_norm.scale"),
                vec![hidden],
                &vec![1.25_f32; hidden],
            );
        }
    }
    e
}
