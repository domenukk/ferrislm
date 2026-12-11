// verification-level: V2
//! Integration test suite for `Track L120.F.1`: Self-Hosted Throughput & Memory Kernel Suite.
//!
//! Covers all 5 deliverables from `docs/design/ollama_comparison.md §10.5` and
//! `docs/design/memory_budget_and_hot_path.md §3.15`:
//! 1. `Fp8E4m3` / `Q8_0` / `Q4_0` KV cache quantization, compression ratios (`2.0x`, `~1.88x`, `~3.56x`),
//!    and `gqa_ratio` (`8x`) shared-memory KV tile broadcast attention decode (`rel_err < 2e-3`).
//! 2. Fused `gather_qmm_swiglu_fused` register-resident MoE execution (`intermediate_vram_bytes_written == 0`)
//!    with exact numerical parity against unfused two-stage execution.
//! 3. `W4A8` `dot4_i8_packed_u32` / `gemv_w4a8_dot4_packed` integer dot-product GEMV parity against `f32`.
//! 4. Pre-grammar sampler ordering (`top-k -> top-p -> min-p` before `llguidance` grammar mask) with
//!    `survivors_checked_by_grammar <= 64` over a `157,184`-token vocabulary.
//! 5. $O(1)$ `SpeculativeConstraintFsmState::rollback(n)` stack truncation exact state equivalence.
#![cfg(test)]

use flm_engine::speculative::sampler_grammar_rollback::{
    ConstraintStackFrame, PreGrammarSamplingConfig, SpeculativeConstraintFsmState,
    sample_with_pre_grammar_filtering,
};
use flm_ops::kernels::self_hosted_suite::{
    KV_QUANT_GROUP_SIZE, KvCacheQuantFormat, QuantizedKvTileBlock, dequantize_kv_cache_tile,
    dot4_i8_packed_u32, gather_qmm_swiglu_fused, gemv_w4a8_dot4_packed,
    gqa_broadcast_attention_decode, quantize_activations_q8_1, quantize_kv_cache_tile,
};

const NUM_Q_HEADS: usize = 32;
const NUM_KV_HEADS: usize = 4;
const EXPECTED_GQA_RATIO: usize = 8;
const SEQ_LEN: usize = 16;
const HEAD_DIM: usize = 64;
const ATTENTION_REL_ERR_BUDGET: f32 = 2.0e-3;
const FULL_VOCAB_SIZE_QWEN: usize = 157_184;
const TOP_K_LIMIT: usize = 64;

#[inline]
fn idx_to_f32(idx: usize) -> f32 {
    f32::from(match u16::try_from(idx).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0_u16,
    })
}

fn relative_l2_error(reference: &[f32], candidate: &[f32]) -> f32 {
    assert_eq!(reference.len(), candidate.len());
    let mut diff_norm_sq = 0.0_f32;
    let mut ref_norm_sq = 0.0_f32;
    for (&r, &c) in reference.iter().zip(candidate.iter()) {
        let d = r - c;
        diff_norm_sq += d * d;
        ref_norm_sq += r * r;
    }
    if ref_norm_sq == 0.0 {
        return 0.0;
    }
    diff_norm_sq.sqrt() / ref_norm_sq.sqrt()
}

#[test]
fn test_kv_cache_quantization_formats_and_8x_gqa_tile_broadcast() {
    let total_kv = NUM_KV_HEADS * SEQ_LEN * HEAD_DIM;
    let dyadic_levels = [-3.5_f32, -2.0, -1.0, 0.0, 1.0, 2.0, 3.5];
    let k_f32: Vec<f32> = (0..total_kv)
        .map(|idx| dyadic_levels[idx % dyadic_levels.len()] * 0.125)
        .collect();
    let v_f32: Vec<f32> = (0..total_kv)
        .map(|idx| dyadic_levels[(idx * 3 + 1) % dyadic_levels.len()] * 0.25)
        .collect();
    let q_f32: Vec<f32> = (0..(NUM_Q_HEADS * HEAD_DIM))
        .map(|idx| {
            let phase = idx_to_f32(idx) * 0.015_625;
            phase.cos() * 0.25
        })
        .collect();

    let attn_scale = 1.0_f32 / idx_to_f32(HEAD_DIM).sqrt();

    let k_fp16 = quantize_kv_cache_tile(
        &k_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Fp16,
    );
    let v_fp16 = quantize_kv_cache_tile(
        &v_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Fp16,
    );
    let (ref_out, ref_tile_reads) =
        gqa_broadcast_attention_decode(&q_f32, &k_fp16, &v_fp16, NUM_Q_HEADS, attn_scale);

    // Verify 8x KV memory read reduction via GQA shared-memory tile broadcast:
    // Naive per-query-head reads = NUM_Q_HEADS * SEQ_LEN = 512.
    // Broadcast KV tile reads = NUM_KV_HEADS * SEQ_LEN = 64 (exact 8x reduction).
    let naive_q_reads = NUM_Q_HEADS * SEQ_LEN;
    assert_eq!(ref_tile_reads, NUM_KV_HEADS * SEQ_LEN);
    assert_eq!(naive_q_reads.div_euclid(ref_tile_reads), EXPECTED_GQA_RATIO);

    // Check compression ratios and attention numerical fidelity (< 2e-3) for Fp8E4m3, Q8_0, and Q4_0.
    let k_fp8_tile = quantize_kv_cache_tile(
        &k_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Fp8E4m3,
    );
    let v_fp8_tile = quantize_kv_cache_tile(
        &v_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Fp8E4m3,
    );
    assert!((k_fp8_tile.memory_compression_ratio() - 2.0).abs() < 1.0e-5);
    let (out_fp8, reads_fp8) =
        gqa_broadcast_attention_decode(&q_f32, &k_fp8_tile, &v_fp8_tile, NUM_Q_HEADS, attn_scale);
    assert_eq!(reads_fp8, NUM_KV_HEADS * SEQ_LEN);
    let err_fp8 = relative_l2_error(&ref_out, &out_fp8);
    assert!(
        err_fp8 < ATTENTION_REL_ERR_BUDGET,
        "Fp8E4m3 GQA attention rel_err {err_fp8} exceeded {ATTENTION_REL_ERR_BUDGET}"
    );

    let k_q8 = quantize_kv_cache_tile(
        &k_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Q8_0,
    );
    let v_q8 = quantize_kv_cache_tile(
        &v_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Q8_0,
    );
    assert!((k_q8.memory_compression_ratio() - 1.882_353).abs() < 1.0e-3);
    let (out_q8, reads_q8) =
        gqa_broadcast_attention_decode(&q_f32, &k_q8, &v_q8, NUM_Q_HEADS, attn_scale);
    assert_eq!(reads_q8, NUM_KV_HEADS * SEQ_LEN);
    let err_q8 = relative_l2_error(&ref_out, &out_q8);
    assert!(
        err_q8 < ATTENTION_REL_ERR_BUDGET,
        "Q8_0 GQA attention rel_err {err_q8} exceeded {ATTENTION_REL_ERR_BUDGET}"
    );

    let k_q4: QuantizedKvTileBlock = quantize_kv_cache_tile(
        &k_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Q4_0,
    );
    let v_q4: QuantizedKvTileBlock = quantize_kv_cache_tile(
        &v_f32,
        NUM_KV_HEADS,
        SEQ_LEN,
        HEAD_DIM,
        KvCacheQuantFormat::Q4_0,
    );
    assert!((k_q4.memory_compression_ratio() - 3.555_555_6).abs() < 1.0e-3);
    let deq_v_q4 = dequantize_kv_cache_tile(&v_q4);
    assert_eq!(deq_v_q4.len(), total_kv);
    let (out_q4, reads_q4) =
        gqa_broadcast_attention_decode(&q_f32, &k_q4, &v_q4, NUM_Q_HEADS, attn_scale);
    assert_eq!(reads_q4, NUM_KV_HEADS * SEQ_LEN);
    let err_q4 = relative_l2_error(&ref_out, &out_q4);
    assert!(
        err_q4 < ATTENTION_REL_ERR_BUDGET,
        "Q4_0 GQA attention rel_err {err_q4} exceeded {ATTENTION_REL_ERR_BUDGET}"
    );
}

#[test]
fn test_gather_qmm_swiglu_fused_parity_and_zero_intermediate_vram() {
    let num_tokens = 3_usize;
    let hidden_size = 16_usize;
    let inter_size = 32_usize;
    let num_experts = 4_usize;
    let top_k = 2_usize;

    let tokens_hidden: Vec<f32> = (0..(num_tokens * hidden_size))
        .map(|i| (idx_to_f32(i) * 0.13).sin() * 0.6)
        .collect();

    let expert_ids = vec![0_usize, 2, 1, 2, 0, 1];
    let expert_weights = vec![0.65_f32, 0.35, 0.55, 0.45, 0.70, 0.30];

    let mut w_gate_per_expert = Vec::with_capacity(num_experts);
    let mut w_up_per_expert = Vec::with_capacity(num_experts);
    let mut w_down_per_expert = Vec::with_capacity(num_experts);

    for e in 0..num_experts {
        let gate: Vec<f32> = (0..(inter_size * hidden_size))
            .map(|i| (idx_to_f32(i + e * 17) * 0.07).cos() * 0.25)
            .collect();
        let up: Vec<f32> = (0..(inter_size * hidden_size))
            .map(|i| (idx_to_f32(i + e * 31) * 0.09).sin() * 0.25)
            .collect();
        let down: Vec<f32> = (0..(hidden_size * inter_size))
            .map(|i| (idx_to_f32(i + e * 11) * 0.05).cos() * 0.2)
            .collect();
        w_gate_per_expert.push(gate);
        w_up_per_expert.push(up);
        w_down_per_expert.push(down);
    }

    let (fused_out, telemetry) = gather_qmm_swiglu_fused(
        &tokens_hidden,
        (num_tokens, hidden_size, inter_size),
        &expert_ids,
        &expert_weights,
        (&w_gate_per_expert, &w_up_per_expert, &w_down_per_expert),
    );

    assert_eq!(telemetry.intermediate_vram_bytes_written, 0);
    assert_eq!(telemetry.active_expert_union_count, 3);

    // Unfused reference with explicit intermediate buffer materialization
    let mut unfused_out = vec![0.0_f32; num_tokens * hidden_size];
    for t in 0..num_tokens {
        let x_t = &tokens_hidden[t * hidden_size..(t + 1) * hidden_size];
        for slot in 0..top_k {
            let eid = expert_ids[t * top_k + slot];
            let weight = expert_weights[t * top_k + slot];
            let mut inter_buf = vec![0.0_f32; inter_size];
            for j in 0..inter_size {
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                for k in 0..hidden_size {
                    g += w_gate_per_expert[eid][j * hidden_size + k] * x_t[k];
                    u += w_up_per_expert[eid][j * hidden_size + k] * x_t[k];
                }
                inter_buf[j] = (g / (1.0 + (-g).exp())) * u;
            }
            for o in 0..hidden_size {
                let mut down_sum = 0.0_f32;
                for j in 0..inter_size {
                    down_sum += w_down_per_expert[eid][o * inter_size + j] * inter_buf[j];
                }
                unfused_out[t * hidden_size + o] += weight * down_sum;
            }
        }
    }

    let rel_err = relative_l2_error(&unfused_out, &fused_out);
    assert!(
        rel_err < 1.0e-6,
        "Fused gather_qmm_swiglu output diverged from unfused reference: rel_err = {rel_err}"
    );
}

#[test]
fn test_w4a8_dot4_i8_packed_and_gemv_parity() {
    let a = u32::from_le_bytes([3_u8, (-4_i8).cast_unsigned(), 7_u8, (-2_i8).cast_unsigned()]);
    let b = u32::from_le_bytes([5_u8, 6_u8, (-3_i8).cast_unsigned(), 8_u8]);
    // 3*5 + (-4)*6 + 7*(-3) + (-2)*8 = 15 - 24 - 21 - 16 = -46
    assert_eq!(dot4_i8_packed_u32(a, b), -46);

    let out_features = 8_usize;
    let in_features = 64_usize;
    let blocks_per_row = in_features.div_euclid(KV_QUANT_GROUP_SIZE);
    let words_per_block = KV_QUANT_GROUP_SIZE.div_euclid(8);

    let x_f32: Vec<f32> = (0..in_features)
        .map(|i| {
            let step = idx_to_f32(i % 32) - 15.0;
            step * 0.125
        })
        .collect();
    let x_q8 = quantize_activations_q8_1(&x_f32);

    let mut w_nibbles_packed = Vec::with_capacity(out_features * blocks_per_row * words_per_block);
    let mut w_scales = Vec::with_capacity(out_features * blocks_per_row);
    let mut w_mins = Vec::with_capacity(out_features * blocks_per_row);
    let mut w_dequant_f32 = vec![0.0_f32; out_features * in_features];

    for row in 0..out_features {
        for blk in 0..blocks_per_row {
            let scale = 0.05_f32;
            let min_val = -0.10_f32;
            w_scales.push(scale);
            w_mins.push(min_val);

            for w_idx in 0..words_per_block {
                let mut word = 0_u32;
                for nib_pos in 0..8_usize {
                    let elem_col = blk * KV_QUANT_GROUP_SIZE + w_idx * 8 + nib_pos;
                    let q_nib_u8 = match u8::try_from((row * 7 + elem_col * 3) % 16).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0_u8,
                    };
                    word |= u32::from(q_nib_u8) << (nib_pos * 4);
                    let w_val = scale * f32::from(q_nib_u8) + min_val;
                    w_dequant_f32[row * in_features + elem_col] = w_val;
                }
                w_nibbles_packed.push(word);
            }
        }
    }

    let y_w4a8 = gemv_w4a8_dot4_packed(
        &w_nibbles_packed,
        &w_scales,
        &w_mins,
        &x_q8,
        out_features,
        in_features,
    );

    let mut y_ref_f32 = vec![0.0_f32; out_features];
    for row in 0..out_features {
        let mut sum = 0.0_f32;
        for col in 0..in_features {
            sum += w_dequant_f32[row * in_features + col] * x_f32[col];
        }
        y_ref_f32[row] = sum;
    }

    let rel_err = relative_l2_error(&y_ref_f32, &y_w4a8);
    assert!(
        rel_err < 5.0e-3,
        "W4A8 dot4_i8_packed GEMV rel_err {rel_err} vs FP32 reference exceeded 5e-3"
    );
}

#[test]
fn test_pre_grammar_sampler_ordering_checks_at_most_64_survivors() {
    let mut logits = vec![-12.0_f32; FULL_VOCAB_SIZE_QWEN];
    // Populate 64 distinct top-k logits with token 42_003 as the third-highest candidate
    for rank in 0..TOP_K_LIMIT {
        let token_idx = 42_000 + rank;
        let score = 10.0_f32 - idx_to_f32(rank) * 0.08;
        logits[token_idx] = score;
    }

    let cfg = PreGrammarSamplingConfig {
        top_k: TOP_K_LIMIT,
        top_p: 0.95,
        min_p: 0.05,
        temperature: 0.8,
    };

    // Grammar accepts token 42_002 (rank 2 inside the active top-k survivor set).
    let report = sample_with_pre_grammar_filtering(&logits, &cfg, |tok| tok == 42_002);
    assert_eq!(report.chosen_token, 42_002);
    assert_eq!(report.full_vocab_size, FULL_VOCAB_SIZE_QWEN);
    assert!(
        report.survivors_checked_by_grammar <= TOP_K_LIMIT,
        "Expected survivors_checked_by_grammar <= {TOP_K_LIMIT}, got {}",
        report.survivors_checked_by_grammar
    );
    assert_eq!(report.survivors_checked_by_grammar, 3);
}

#[test]
fn test_speculative_constraint_fsm_state_o1_rollback_equivalence() {
    let draft_tokens = [102_u32, 205, 308, 411, 514, 617];
    let accepted_count = 3_usize;
    let rejected_tail = draft_tokens.len() - accepted_count;

    // FSM 1: advances all 6 speculative draft tokens, then rolls back the 3 rejected tail tokens in O(1).
    let mut speculative_fsm = SpeculativeConstraintFsmState::new(7);
    for &tok in &draft_tokens {
        assert!(speculative_fsm.advance_speculative_token(tok));
    }
    assert_eq!(speculative_fsm.depth, draft_tokens.len());
    assert!(speculative_fsm.rollback(rejected_tail));

    // FSM 2: ground-truth reference that only advances the 3 accepted tokens.
    let mut reference_fsm = SpeculativeConstraintFsmState::new(7);
    for &tok in &draft_tokens[..accepted_count] {
        assert!(reference_fsm.advance_speculative_token(tok));
    }

    assert_eq!(speculative_fsm.depth, accepted_count);
    assert_eq!(
        speculative_fsm.accepted_tokens,
        reference_fsm.accepted_tokens
    );
    assert_eq!(
        speculative_fsm.stack_snapshots,
        reference_fsm.stack_snapshots
    );
    assert_eq!(
        speculative_fsm.current_state_digest(),
        reference_fsm.current_state_digest()
    );
}

#[test]
fn test_gather_qmm_swiglu_wgsl_shader_and_sampling_workspace_pre_grammar() {
    use flm_engine::{
        sampling::{SamplingOptions, SamplingWorkspace},
        speculative::sampler_grammar_rollback::PushdownDelimiter,
    };
    use flm_ops::kernels::self_hosted_suite::{
        GATHER_QMM_SWIGLU_WGSL_SOURCE, ID_GATHER_QMM_SWIGLU, compile_gather_qmm_swiglu_kernel,
    };

    // 1. Verify GATHER_QMM_SWIGLU_WGSL_SOURCE and CpuDevice kernel compilation.
    assert_eq!(ID_GATHER_QMM_SWIGLU, "gather_qmm_swiglu");
    assert!(GATHER_QMM_SWIGLU_WGSL_SOURCE.contains("fn gather_qmm_swiglu_main"));
    assert!(GATHER_QMM_SWIGLU_WGSL_SOURCE.contains("w_gate"));
    assert!(GATHER_QMM_SWIGLU_WGSL_SOURCE.contains("w_up"));
    assert!(GATHER_QMM_SWIGLU_WGSL_SOURCE.contains("w_down"));
    assert!(GATHER_QMM_SWIGLU_WGSL_SOURCE.contains("silu"));

    let cpu_device = flm_ops::CpuDevice::new();
    let compiled = compile_gather_qmm_swiglu_kernel(&cpu_device);
    match compiled {
        Ok(kernel) => {
            assert_eq!(kernel.id().as_str(), ID_GATHER_QMM_SWIGLU);
            assert_eq!(kernel.workgroup_size(), [64, 1, 1]);
        }
        Err(err) => panic!("compile_gather_qmm_swiglu_kernel failed: {err}"),
    }

    // 2. Verify SamplingWorkspace::sample_token_step_with_pre_grammar.
    let mut ws = SamplingWorkspace::new(256);
    let mut logits = vec![-9.0_f32; 256];
    logits[11] = 8.5;
    logits[22] = 8.2;
    logits[33] = 7.9;
    let options = SamplingOptions {
        temperature: 0.8,
        top_k: Some(16),
        top_p: Some(0.95),
        repetition_penalty: None,
        seed: Some(42),
        greedy: false,
        ..Default::default()
    };
    let report = ws.sample_token_step_with_pre_grammar(&logits, &options, |tok| tok == 22);
    assert_eq!(report.chosen_token, 22);
    assert_eq!(report.full_vocab_size, 256);
    assert_eq!(report.survivors_checked_by_grammar, 2);

    // 3. Verify SpeculativeConstraintFsmState::advance_speculative_piece real pushdown grammar frames:
    //    - Rejects unbalanced `}` at root.
    //    - Tracks nested `{"a":[1,2` and rolls back 2 rejected speculative tail tokens in O(1).
    let mut fsm = SpeculativeConstraintFsmState::new(0);
    assert!(!fsm.advance_speculative_piece(900, b"}"));
    assert_eq!(fsm.depth, 0);

    let accepted_pieces: &[(u32, &[u8])] = &[(10, b"{"), (11, b"\"a\":"), (12, b"["), (13, b"1,2")];
    for &(tok, piece) in accepted_pieces {
        assert!(fsm.advance_speculative_piece(tok, piece));
    }
    assert_eq!(fsm.depth, 4);
    // Top of stack inside `{"a":[1,2` is ArrayBracket (`[`) over ObjectBrace (`{`), so `}` is rejected!
    assert!(!fsm.advance_speculative_piece(901, b"}"));

    // Speculatively advance 2 draft tokens (`",3"` and `"]}"`), then roll back the 2 rejected tokens.
    assert!(fsm.advance_speculative_piece(14, b",3"));
    assert!(fsm.advance_speculative_piece(15, b"]}"));
    assert_eq!(fsm.depth, 6);
    assert_eq!(
        fsm.stack_snapshots.last().map(|f| f.open_delimiter_depth),
        Some(0)
    );

    assert!(fsm.rollback(2));
    assert_eq!(fsm.depth, 4);

    let mut ref_fsm = SpeculativeConstraintFsmState::new(0);
    for &(tok, piece) in accepted_pieces {
        assert!(ref_fsm.advance_speculative_piece(tok, piece));
    }
    assert_eq!(fsm.stack_snapshots, ref_fsm.stack_snapshots);
    assert_eq!(fsm.current_state_digest(), ref_fsm.current_state_digest());
    assert_eq!(
        fsm.stack_snapshots
            .last()
            .and_then(ConstraintStackFrame::top_delimiter),
        Some(PushdownDelimiter::ArrayBracket)
    );
    assert_eq!(
        fsm.stack_snapshots.last().map(|f| f.open_delimiter_depth),
        Some(2)
    );
}
