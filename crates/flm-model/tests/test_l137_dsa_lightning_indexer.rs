// verification-level: V5
//! Acceptance tests for `L137.C.2`: DeepSeek-V3.2 / V4 Dynamic Sparse Attention (`DSA` Lightning Indexer).
//!
//! Verifies:
//! 1. `DsaSpec` (`deepseek.index_n_heads`, `deepseek.index_head_dim`, `deepseek.index_topk`) extraction
//!    and dense limit (`index_topk >= seq_len`) `0 ULP` bit-exact equivalence to dense MLA decode.
//! 2. `dsa_index_score` (`S_{t,s} = \sum w_{t,h} * ReLU(q_{t,h}^I * (k_s^I)^T)`),
//!    `dsa_topk_select` (`I_t = TopK(S_{t, 0..t}, k_{idx})`), `IndexerKvCache`
//!    (`Fp8E4m3` 1 B/elem + scale vs `F32`), and sparse MLA latent gathering invariance to non-selected tokens.
//! 3. WGSL shader compilation (`dsa_index_score.tmpl.wgsl`, `dsa_topk_select.tmpl.wgsl`) and GPU/CPU
//!    dispatch parity (`dispatch_dsa_index_score_gpu`, `dispatch_dsa_topk_select_gpu`, `record_dsa_indexer_topk`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{HeadCount, KvPrecision, MlaSpec};
use flm_model::{
    Architecture, QuantLinear, RmsNorm, WeightPart,
    arch::deepseek::{
        DeepSeekArch, GGUF_KEY_DEEPSEEK_INDEX_HEAD_DIM, GGUF_KEY_DEEPSEEK_INDEX_N_HEADS,
        GGUF_KEY_DEEPSEEK_INDEX_TOPK, extract_deepseek_dsa_spec,
    },
    modules::mla::{
        DEFAULT_DSA_INDEX_HEAD_DIM, DEFAULT_DSA_INDEX_N_HEADS, DEFAULT_DSA_INDEX_TOPK,
        DsaLightningIndexer, DsaSpec, IndexerKvCache, MlaAttention, MlaKvCache, MlaProjections,
        compile_dsa_index_score_kernel, compile_dsa_topk_select_kernel,
        dispatch_dsa_index_score_gpu, dispatch_dsa_topk_select_gpu, dsa_index_score,
        dsa_index_score_f32, dsa_topk_select, mla_sparse_decode_cpu,
    },
};
use gpu_compute::{CommandStream, TypedBuffer};
use serde_json::json;

fn float_to_i32(v: f32) -> i32 {
    let clamped = v.clamp(-128.0, 127.0).round();
    let mut low = -128_i32;
    let mut high = 127_i32;
    while low < high {
        let mid = (low + high).div_euclid(2);
        let mid_i8 = i8::try_from(mid).unwrap_or(0);
        if f32::from(mid_i8) < clamped {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

fn deterministic_weights(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|idx| {
            let rem =
                match u8::try_from((idx.wrapping_mul(17).wrapping_add(seed * 31)) % 29).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
            let v = f32::from(rem) - 14.0_f32;
            v * 0.03125_f32
        })
        .collect()
}

fn build_nontrivial_quant_linear(
    in_features: usize,
    out_features: usize,
    group_size: usize,
    seed: usize,
) -> QuantLinear {
    let f32_w = deterministic_weights(out_features, in_features, seed);
    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(group_size);
    let mut w_q = vec![0_u32; out_features * words_per_row];
    let mut scales = vec![half::bf16::from_f32(1.0); out_features * groups_per_row];
    let biases = vec![half::bf16::from_f32(0.0); out_features * groups_per_row];

    for r in 0..out_features {
        for g in 0..groups_per_row {
            let group_slice =
                &f32_w[r * in_features + g * group_size..r * in_features + (g + 1) * group_size];
            let max_abs = group_slice
                .iter()
                .fold(0.0_f32, |acc, &x| acc.max(x.abs()))
                .max(1e-5_f32);
            let scale = max_abs / 7.0_f32;
            scales[r * groups_per_row + g] = half::bf16::from_f32(scale);
            for (k, &val) in group_slice.iter().enumerate().take(group_size) {
                let col = g * group_size + k;
                let q_signed = float_to_i32(val / scale).clamp(-8, 7);
                let nibble = u32::try_from(q_signed + 8).unwrap_or(8) & 0xF;
                let word_idx = r * words_per_row + col.div_euclid(8);
                let shift = (col % 8) * 4;
                w_q[word_idx] |= nibble << shift;
            }
        }
    }

    QuantLinear::new(in_features, out_features, group_size, w_q, scales, biases)
}

fn build_test_mla_attention(hidden_size: usize, spec: &MlaSpec) -> MlaAttention {
    let group_size = 16;
    let qk_head_dim = spec.qk_nope_head_dim + spec.qk_rope_head_dim;
    let num_heads = spec.num_heads.get();
    let projections = MlaProjections {
        q_a_proj: build_nontrivial_quant_linear(hidden_size, spec.q_lora_rank, group_size, 1),
        q_a_layernorm: RmsNorm::unity(spec.q_lora_rank),
        q_b_proj: build_nontrivial_quant_linear(
            spec.q_lora_rank,
            num_heads * qk_head_dim,
            group_size,
            2,
        ),
        kv_a_proj_with_mqa: build_nontrivial_quant_linear(
            hidden_size,
            spec.kv_lora_rank + spec.qk_rope_head_dim,
            group_size,
            3,
        ),
        kv_a_layernorm: RmsNorm::unity(spec.kv_lora_rank),
        kv_b_proj: build_nontrivial_quant_linear(
            spec.kv_lora_rank,
            num_heads * (spec.qk_nope_head_dim + spec.v_head_dim),
            group_size,
            4,
        ),
        g_proj: None,
        dense: build_nontrivial_quant_linear(
            num_heads * spec.v_head_dim,
            hidden_size,
            group_size,
            5,
        ),
    };
    MlaAttention::from_spec(projections, spec, 10_000.0)
}

fn build_test_dsa_indexer(
    hidden_size: usize,
    q_lora_rank: usize,
    dsa_spec: DsaSpec,
) -> DsaLightningIndexer {
    let group_size = 16;
    let wq_b =
        build_nontrivial_quant_linear(q_lora_rank, dsa_spec.query_total_dim(), group_size, 11);
    let wk = build_nontrivial_quant_linear(hidden_size, dsa_spec.key_dim(), group_size, 13);
    let k_norm = RmsNorm::unity(dsa_spec.key_dim());
    let weights_proj =
        build_nontrivial_quant_linear(hidden_size, dsa_spec.index_n_heads as usize, group_size, 17);
    DsaLightningIndexer::new(dsa_spec, wq_b, wk, k_norm, weights_proj, 10_000.0)
}

#[test]
fn test_dsa_dense_limit_bit_exact() {
    // 1. Verify DeepSeek-V3.2 / V4 DsaSpec metadata parsing (`deepseek.index_n_heads = 64`, `deepseek.index_head_dim = 128`, `deepseek.index_topk = 2048`).
    let default_spec = DsaSpec::deepseek_v32_default();
    assert_eq!(default_spec.index_n_heads, DEFAULT_DSA_INDEX_N_HEADS);
    assert_eq!(default_spec.index_head_dim, DEFAULT_DSA_INDEX_HEAD_DIM);
    assert_eq!(default_spec.index_topk, DEFAULT_DSA_INDEX_TOPK);
    default_spec
        .validate()
        .expect("default DeepSeek-V3.2 DsaSpec must be valid");

    let gguf_cfg = json!({
        "architectures": ["DeepseekV32ForCausalLM"],
        "model_type": "deepseek_v32",
        "hidden_size": 128,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "q_lora_rank": 64,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 32,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 512,
        "max_position_embeddings": 4096,
        GGUF_KEY_DEEPSEEK_INDEX_N_HEADS: 64,
        GGUF_KEY_DEEPSEEK_INDEX_HEAD_DIM: 128,
        GGUF_KEY_DEEPSEEK_INDEX_TOPK: 2048,
    });
    let parsed_spec =
        extract_deepseek_dsa_spec(&gguf_cfg).expect("DeepSeek-V3.2 config must yield DsaSpec");
    assert_eq!(parsed_spec, default_spec);
    assert_eq!(DeepSeekArch.dsa_spec(&gguf_cfg), Some(default_spec));
    let model_spec = DeepSeekArch
        .spec(&gguf_cfg)
        .expect("DeepSeekArch::spec must accept DSA metadata fields");
    assert_eq!(model_spec.dims.hidden_size, 128);
    let [q_tensor_name, k_tensor_name, w_proj_name] =
        DeepSeekArch.dsa_indexer_tensor_names(0, WeightPart::Weight);
    assert_eq!(
        q_tensor_name.as_str(),
        "model.layers.0.self_attn.indexer.wq_b.weight"
    );
    assert_eq!(
        k_tensor_name.as_str(),
        "model.layers.0.self_attn.indexer.wk.weight"
    );
    assert_eq!(
        w_proj_name.as_str(),
        "model.layers.0.self_attn.indexer.weights_proj.weight"
    );

    // 2. Verify `mla_sparse_decode_cpu` is 0-ULP bit-exact to `flm_ops::kernels::mla::mla_decode_cpu`
    // when `index_topk >= seq_len`.
    let mla_full_spec = MlaSpec {
        q_lora_rank: 32,
        kv_lora_rank: 512,
        qk_nope_head_dim: 128,
        qk_rope_head_dim: 64,
        v_head_dim: 128,
        num_heads: HeadCount::new(16),
    };
    let seq_len = 6;
    let q_vec = deterministic_weights(16, 192, 101);
    let kv_cache_flat = deterministic_weights(seq_len, 576, 202);
    let kv_b_proj_flat = deterministic_weights(4096, 512, 303);
    let dummy_scores: Vec<f32> = (0..seq_len)
        .map(|i| {
            let i_u8 = match u8::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            f32::from(i_u8) * 0.1
        })
        .collect();
    let dense_positions = dsa_topk_select(&dummy_scores, 2048);
    assert_eq!(
        dense_positions,
        (0..u32::try_from(seq_len).unwrap()).collect::<Vec<u32>>(),
        "when index_topk >= seq_len, dsa_topk_select must return all positions 0..seq_len in causal order"
    );

    let mut out_dense_ref = vec![0.0_f32; 16 * 128];
    flm_ops::kernels::mla::mla_decode_cpu(
        &q_vec,
        &kv_cache_flat,
        &kv_b_proj_flat,
        seq_len,
        &mut out_dense_ref,
    );
    let mut out_sparse_dense_limit = vec![0.0_f32; 16 * 128];
    mla_sparse_decode_cpu(
        &mla_full_spec,
        &q_vec,
        &kv_cache_flat,
        &kv_b_proj_flat,
        seq_len,
        &dense_positions,
        &mut out_sparse_dense_limit,
    );
    let mla_spec = MlaSpec {
        q_lora_rank: 32,
        kv_lora_rank: 32,
        qk_nope_head_dim: 16,
        qk_rope_head_dim: 16,
        v_head_dim: 16,
        num_heads: HeadCount::new(4),
    };
    for (idx, (&a, &b)) in out_dense_ref
        .iter()
        .zip(out_sparse_dense_limit.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "mla_sparse_decode_cpu dense limit must be 0 ULP bit-identical at index {idx}: {a} vs {b}"
        );
    }

    // 3. Verify `MlaAttention::forward` (with `dsa_indexer` attached and `index_topk = 2048 >= seq_len`)
    // and `MlaAttention::forward_with_dsa` are 0-ULP bit-identical to dense `MlaAttention::forward` across 16 steps.
    let hidden_size = 64;
    let dense_mla = build_test_mla_attention(hidden_size, &mla_spec);
    let dsa_spec = DsaSpec::new(8, 16, 2048);
    let indexer = build_test_dsa_indexer(hidden_size, mla_spec.q_lora_rank, dsa_spec);
    let dsa_mla = dense_mla.clone().with_dsa_indexer(indexer);

    let mut cache_dense = MlaKvCache::new();
    let mut cache_dsa_auto = MlaKvCache::new();
    let mut cache_dsa_explicit = MlaKvCache::new();
    let mut idx_cache_explicit = IndexerKvCache::from_spec(dsa_spec, KvPrecision::Fp8E4m3);

    for pos in 0..16 {
        let x = deterministic_weights(1, hidden_size, 500 + pos);
        let mut out_dense = vec![0.0_f32; hidden_size];
        let mut out_dsa_auto = vec![0.0_f32; hidden_size];
        let mut out_dsa_explicit = vec![0.0_f32; hidden_size];

        dense_mla.forward(&x, pos, &mut cache_dense, &mut out_dense);
        dsa_mla.forward(&x, pos, &mut cache_dsa_auto, &mut out_dsa_auto);
        let selected = dsa_mla.forward_with_dsa(
            &x,
            pos,
            &mut cache_dsa_explicit,
            &mut idx_cache_explicit,
            &mut out_dsa_explicit,
        );
        assert_eq!(selected.len(), pos + 1);

        for d in 0..hidden_size {
            assert_eq!(
                out_dense[d].to_bits(),
                out_dsa_auto[d].to_bits(),
                "step {pos} dim {d}: MlaAttention::forward with DSA (index_topk=2048 >= t) must be 0 ULP bit-identical to dense MLA"
            );
            assert_eq!(
                out_dense[d].to_bits(),
                out_dsa_explicit[d].to_bits(),
                "step {pos} dim {d}: MlaAttention::forward_with_dsa (index_topk=2048 >= t) must be 0 ULP bit-identical to dense MLA"
            );
        }
    }
}

#[test]
fn test_dsa_sparse_topk_selection_and_fp8_indexer_cache() {
    let spec = DsaSpec::new(8, 16, 6);
    let n_heads = spec.index_n_heads as usize;
    let head_dim = spec.index_head_dim as usize;
    let seq_len = 32;
    let planted_positions: [usize; 6] = [2, 7, 11, 19, 25, 30];

    // Query vector with positive unit direction across all heads, positive head weights:
    let mut q_idx = vec![0.0_f32; n_heads * head_dim];
    for h in 0..n_heads {
        for d in 0..head_dim {
            let rem = u8::try_from((h + d) % 5 + 1).unwrap_or(1);
            q_idx[h * head_dim + d] = f32::from(rem) * 0.25_f32;
        }
    }
    let w_head: Vec<f32> = (0..n_heads)
        .map(|h| {
            let h_u8 = match u8::try_from(h).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            0.5_f32 + f32::from(h_u8) * 0.125_f32
        })
        .collect();

    let mut full_prec_cache = IndexerKvCache::new_f32(head_dim);
    let mut quantized_cache = IndexerKvCache::new_fp8(head_dim);

    for s in 0..seq_len {
        let mut k_vec = vec![0.0_f32; head_dim];
        if let Some(rank) = planted_positions.iter().position(|&p| p == s) {
            // Strong positive alignment with query -> large ReLU dot product
            let rank_u8 = u8::try_from(rank).unwrap_or(0);
            let boost = 1.5_f32 + f32::from(rank_u8) * 0.35_f32;
            for (d, slot) in k_vec.iter_mut().enumerate() {
                let rem = u8::try_from((d % 5) + 1).unwrap_or(1);
                *slot = boost * (f32::from(rem) * 0.25_f32);
            }
        } else {
            // Negative or near-zero alignment -> ReLU clamps negative dot products to 0.0
            for (d, slot) in k_vec.iter_mut().enumerate() {
                let rem = u8::try_from((s + d) % 7 + 1).unwrap_or(1);
                *slot = -0.5_f32 * (f32::from(rem) * 0.1_f32);
            }
        }
        full_prec_cache.push_key(&k_vec);
        quantized_cache.push_key(&k_vec);
    }

    // 1. Verify 4x raw key payload byte compression for Fp8E4m3 vs F32:
    assert_eq!(quantized_cache.key_payload_bytes(), seq_len * head_dim);
    assert_eq!(full_prec_cache.key_payload_bytes(), seq_len * head_dim * 4);
    assert_eq!(
        quantized_cache.host_bytes(),
        seq_len * head_dim + seq_len * 4
    );

    // 2. Verify dsa_index_score and dsa_index_score_f32 match and Fp8E4m3 preserves >= 0.999 cosine similarity:
    let full_prec_scores = dsa_index_score(&spec, &q_idx, &w_head, &full_prec_cache);
    let scores_f32_direct = dsa_index_score_f32(
        &spec,
        &q_idx,
        &w_head,
        &full_prec_cache.dequantize_all_f32(),
        seq_len,
    );
    assert_eq!(full_prec_scores, scores_f32_direct);

    let quantized_scores = dsa_index_score(&spec, &q_idx, &w_head, &quantized_cache);
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&a, &b) in full_prec_scores.iter().zip(quantized_scores.iter()) {
        dot += f64::from(a) * f64::from(b);
        norm_a += f64::from(a) * f64::from(a);
        norm_b += f64::from(b) * f64::from(b);
    }
    let cosine = dot / (norm_a.sqrt() * norm_b.sqrt());
    assert!(
        cosine >= 0.999,
        "Fp8E4m3 IndexerKvCache score cosine similarity must be >= 0.999, got {cosine:.6}"
    );

    // All non-planted positions had negative dot products clamped by ReLU to 0.0:
    for s in 0..seq_len {
        if planted_positions.contains(&s) {
            assert!(
                full_prec_scores[s] > 1.0,
                "planted position {s} must have positive score"
            );
            assert!(
                quantized_scores[s] > 1.0,
                "planted position {s} must have positive FP8 score"
            );
        } else {
            assert_eq!(
                full_prec_scores[s].to_bits(),
                0.0_f32.to_bits(),
                "negative dot product at {s} must be ReLU-clamped to 0"
            );
            assert_eq!(
                quantized_scores[s].to_bits(),
                0.0_f32.to_bits(),
                "negative dot product at {s} must be ReLU-clamped to 0"
            );
        }
    }

    // 3. Verify dsa_topk_select selects the exact 6 planted positions in both F32 and Fp8E4m3:
    let full_prec_topk = dsa_topk_select(&full_prec_scores, spec.index_topk);
    let quantized_topk = dsa_topk_select(&quantized_scores, spec.index_topk);
    let expected_topk: Vec<u32> = planted_positions
        .iter()
        .map(|&p| match u32::try_from(p).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        })
        .collect();
    assert_eq!(full_prec_topk, expected_topk);
    assert_eq!(quantized_topk, expected_topk);

    // 4. Gate R proof: Sparse MLA over `quantized_topk` is completely invariant to large perturbations on
    // non-selected distractor tokens, whereas skipping Top-K (dense MLA over all 32 tokens) diverges!
    let mla_spec = MlaSpec {
        q_lora_rank: 32,
        kv_lora_rank: 32,
        qk_nope_head_dim: 16,
        qk_rope_head_dim: 16,
        v_head_dim: 16,
        num_heads: HeadCount::new(4),
    };
    let mla = build_test_mla_attention(64, &mla_spec);
    let q_mla = deterministic_weights(4, 32, 777);
    let mut cache_clean = MlaKvCache::new();
    let mut cache_perturbed_distractors = MlaKvCache::new();
    for s in 0..seq_len {
        let lat = deterministic_weights(1, 32, 800 + s);
        let k_pe = deterministic_weights(1, 16, 900 + s);
        cache_clean.push(&lat, &k_pe);
        if planted_positions.contains(&s) {
            cache_perturbed_distractors.push(&lat, &k_pe);
        } else {
            // Massive perturbation on non-selected distractor token
            let rem = u8::try_from(s % 3 + 1).unwrap_or(1);
            let poisoned_lat = vec![50.0_f32 * f32::from(rem); 32];
            let poisoned_pe = vec![25.0_f32; 16];
            cache_perturbed_distractors.push(&poisoned_lat, &poisoned_pe);
        }
    }

    let mut sparse_out_clean = vec![0.0_f32; 4 * 16];
    let mut sparse_out_perturbed = vec![0.0_f32; 4 * 16];
    mla.attend_sparse_absorbed_into(&q_mla, &cache_clean, &quantized_topk, &mut sparse_out_clean);
    mla.attend_sparse_absorbed_into(
        &q_mla,
        &cache_perturbed_distractors,
        &quantized_topk,
        &mut sparse_out_perturbed,
    );
    for (i, (&a, &b)) in sparse_out_clean
        .iter()
        .zip(sparse_out_perturbed.iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Sparse MLA over Top-K positions must be 0 ULP invariant to distractor perturbations at {i}"
        );
    }

    // Whereas if DSA Top-K were skipped (attending to all 0..seq_len positions), the perturbed distractors
    // change the attention output dramatically:
    let all_positions: Vec<u32> = (0..u32::try_from(seq_len).unwrap_or(0)).collect();
    let mut dense_out_perturbed = vec![0.0_f32; 4 * 16];
    mla.attend_sparse_absorbed_into(
        &q_mla,
        &cache_perturbed_distractors,
        &all_positions,
        &mut dense_out_perturbed,
    );
    let max_diff_without_topk = sparse_out_clean
        .iter()
        .zip(dense_out_perturbed.iter())
        .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_diff_without_topk > 0.5,
        "Gate R: skipping DSA Top-K must cause large divergence when distractors are perturbed, got {max_diff_without_topk}"
    );
}

#[test]
fn test_dsa_wgsl_shader_compile_and_gpu_parity() {
    let ctx = gpu_compute::vulkan::Context::new().expect("Vulkan Context::new must succeed");
    let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx);

    let score_kernel = compile_dsa_index_score_kernel(device.as_ref())
        .expect("dsa_index_score.tmpl.wgsl must compile cleanly");
    let topk_kernel = compile_dsa_topk_select_kernel(device.as_ref())
        .expect("dsa_topk_select.tmpl.wgsl must compile cleanly");

    let spec = DsaSpec::new(16, 32, 8);
    let seq_len = 40;
    let q_idx = deterministic_weights(
        spec.index_n_heads as usize,
        spec.index_head_dim as usize,
        41,
    );
    let w_head: Vec<f32> = (0..spec.index_n_heads as usize)
        .map(|h| {
            let h_u8 = match u8::try_from(h).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            0.2_f32 + f32::from(h_u8) * 0.05_f32
        })
        .collect();

    let mut host_cache_float = IndexerKvCache::new_f32(spec.index_head_dim as usize);
    let mut quantized_cache_storage = IndexerKvCache::new_fp8(spec.index_head_dim as usize);
    for s in 0..seq_len {
        let k_row = deterministic_weights(1, spec.index_head_dim as usize, 600 + s * 7);
        host_cache_float.push(&k_row);
        quantized_cache_storage.push(&k_row);
    }

    // 1. F32 GPU vs CPU score + Top-K parity:
    let float_scores_reference = dsa_index_score(&spec, &q_idx, &w_head, &host_cache_float);
    let gpu_float_eval_scores = dispatch_dsa_index_score_gpu(
        &device,
        score_kernel.as_ref(),
        &spec,
        &q_idx,
        &w_head,
        &host_cache_float,
    )
    .expect("dispatch_dsa_index_score_gpu (F32) must succeed");
    assert_eq!(float_scores_reference.len(), gpu_float_eval_scores.len());
    for (s, (&cpu_s, &gpu_s)) in float_scores_reference
        .iter()
        .zip(gpu_float_eval_scores.iter())
        .enumerate()
    {
        let diff = (cpu_s - gpu_s).abs();
        assert!(
            diff <= 1e-5,
            "F32 DSA score mismatch at token {s}: cpu={cpu_s} vs gpu={gpu_s} (diff={diff})"
        );
    }

    let float_topk_reference = dsa_topk_select(&float_scores_reference, spec.index_topk);
    let gpu_float_topk_eval = dispatch_dsa_topk_select_gpu(
        &device,
        topk_kernel.as_ref(),
        &gpu_float_eval_scores,
        spec.index_topk,
    )
    .expect("dispatch_dsa_topk_select_gpu (sparse) must succeed");
    assert_eq!(float_topk_reference, gpu_float_topk_eval);

    // 2. Fp8E4m3 GPU vs CPU score + Top-K parity:
    let quantized_scores_reference =
        dsa_index_score(&spec, &q_idx, &w_head, &quantized_cache_storage);
    let gpu_quantized_eval_scores = dispatch_dsa_index_score_gpu(
        &device,
        score_kernel.as_ref(),
        &spec,
        &q_idx,
        &w_head,
        &quantized_cache_storage,
    )
    .expect("dispatch_dsa_index_score_gpu (Fp8E4m3) must succeed");
    for (s, (&cpu_s, &gpu_s)) in quantized_scores_reference
        .iter()
        .zip(gpu_quantized_eval_scores.iter())
        .enumerate()
    {
        let diff = (cpu_s - gpu_s).abs();
        assert!(
            diff <= 1e-5,
            "Fp8E4m3 DSA score mismatch at token {s}: cpu={cpu_s} vs gpu={gpu_s} (diff={diff})"
        );
    }

    let quantized_topk_reference = dsa_topk_select(&quantized_scores_reference, spec.index_topk);
    let gpu_quantized_topk_eval = dispatch_dsa_topk_select_gpu(
        &device,
        topk_kernel.as_ref(),
        &gpu_quantized_eval_scores,
        spec.index_topk,
    )
    .expect("dispatch_dsa_topk_select_gpu (Fp8E4m3) must succeed");
    assert_eq!(quantized_topk_reference, gpu_quantized_topk_eval);

    // 3. Dense limit (`index_topk = 2048 >= seq_len`) on GPU:
    let gpu_topk_dense = dispatch_dsa_topk_select_gpu(
        &device,
        topk_kernel.as_ref(),
        &gpu_quantized_eval_scores,
        2048,
    )
    .expect("dispatch_dsa_topk_select_gpu (dense limit) must succeed");
    assert_eq!(
        gpu_topk_dense,
        (0..u32::try_from(seq_len).unwrap_or(0)).collect::<Vec<u32>>()
    );

    // 4. Exercise `MlaAttention::record_dsa_indexer_topk` in a single recorded command stream:
    let mla_spec = MlaSpec {
        q_lora_rank: 32,
        kv_lora_rank: 32,
        qk_nope_head_dim: 16,
        qk_rope_head_dim: 16,
        v_head_dim: 16,
        num_heads: HeadCount::new(4),
    };
    let mla = build_test_mla_attention(64, &mla_spec)
        .with_dsa_indexer(build_test_dsa_indexer(64, 32, spec));
    let (fp8_words, fp8_scales) = quantized_cache_storage.packed_fp8_words_and_scales();
    let dev = device.as_ref();
    let q_buf = TypedBuffer::<f32>::storage_from(dev, &q_idx).expect("alloc q_buf");
    let w_buf = TypedBuffer::<f32>::storage_from(dev, &w_head).expect("alloc w_buf");
    let k_f32_dummy_buf =
        TypedBuffer::<f32>::storage_from(dev, &[0.0_f32; 1]).expect("alloc k_f32");
    let k_fp8_packed_buf = TypedBuffer::<u32>::storage_from(dev, &fp8_words).expect("alloc k_fp8");
    let k_scale_buf = TypedBuffer::<f32>::storage_from(dev, &fp8_scales).expect("alloc scales");
    let scores_buf = TypedBuffer::<f32>::storage(dev, seq_len).expect("alloc scores");
    let out_pos_buf =
        TypedBuffer::<u32>::storage(dev, spec.index_topk as usize).expect("alloc out_pos");

    let mut cmd = CommandStream::recording(Arc::clone(&device)).expect("record cmd");
    let selected_count = mla
        .record_dsa_indexer_topk(
            &mut cmd,
            (score_kernel.as_ref(), topk_kernel.as_ref()),
            [
                &q_buf,
                &w_buf,
                &k_f32_dummy_buf,
                &k_fp8_packed_buf,
                &k_scale_buf,
                &scores_buf,
            ],
            &out_pos_buf,
            seq_len,
            true,
        )
        .expect("record_dsa_indexer_topk must succeed");
    assert_eq!(selected_count, spec.index_topk);
    cmd.submit_and_wait().expect("submit_and_wait must succeed");
    let recorded_positions = out_pos_buf.read().expect("read recorded_positions");
    assert_eq!(recorded_positions, quantized_topk_reference);

    let end_to_end_positions = mla
        .execute_dsa_indexer_topk_gpu(&device, &q_idx, &w_head, &quantized_cache_storage)
        .expect("execute_dsa_indexer_topk_gpu must succeed");
    assert_eq!(end_to_end_positions, quantized_topk_reference);
}
