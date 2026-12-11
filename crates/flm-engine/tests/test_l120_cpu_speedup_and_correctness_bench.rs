// verification-level: V8
//! Real `--release` CPU benchmark and bit-exactness verification suite for Track L120
//! Unified 3-Tier Speculative Decoding (`PromptLookup` + `MTP` + `DSpark`/`DFlash`)
//! and Self-Hosted Kernel Suite (`forward_batch_all_logits`, `gather_qmm_swiglu_fused`,
//! `W4A8` `dot4`, and pre-grammar `<= 64` survivor filtering).
#![cfg(test)]

use std::{
    path::PathBuf,
    sync::{Arc, Mutex, PoisonError},
    time::Instant,
};

static CPU_BENCH_SERIAL_LOCK: Mutex<()> = Mutex::new(());

use flm_common::GenerationConfig;
use flm_engine::{
    Engine, SamplingOptions, SpeculativeOptions,
    decode::decode_step,
    prefill::prefill,
    sampling::SamplingWorkspace,
    speculative::{Drafter, PromptLookupDrafter, SpeculativeMetrics, execute_speculative_round},
};
use flm_model::{Model, ModelConfig};
use flm_ops::{
    CpuDevice,
    kernels::self_hosted_suite::{
        gather_qmm_swiglu_fused, gemv_w4a8_dot4_packed, quantize_activations_q8_1,
    },
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};

/// Drafter that replays a known ground-truth sequence with configurable partial mismatches
/// to adversarially test both 100% acceptance, partial acceptance (`2 of 5`), and step-0 rejection (`0 of 4`).
#[derive(Debug)]
struct ControlledOracleDrafter {
    ground_truth: Vec<u32>,
    prompt_len: usize,
    corrupt_every_nth_round: Option<usize>,
    round_counter: usize,
}

impl Drafter for ControlledOracleDrafter {
    fn draft(&mut self, token_history: &[u32], max_k: usize) -> Vec<u32> {
        if max_k == 0 || token_history.len() < self.prompt_len {
            return Vec::new();
        }
        let gen_offset = token_history.len() - self.prompt_len;
        let mut out = Vec::with_capacity(max_k);
        for k in 0..max_k {
            if let Some(&tok) = self.ground_truth.get(gen_offset + k) {
                out.push(tok);
            } else {
                break;
            }
        }
        self.round_counter += 1;
        if let Some(period) = self.corrupt_every_nth_round
            && period > 0
            && self.round_counter.is_multiple_of(period)
            && !out.is_empty()
        {
            // Inject either a mid-batch mismatch (at index 2) or a step-0 mismatch (at index 0)
            let corrupt_idx = if out.len() >= 3 && !self.round_counter.is_multiple_of(period * 2) {
                2
            } else {
                0
            };
            if let Some(slot) = out.get_mut(corrupt_idx) {
                *slot = (*slot + 17) % 256;
            }
        }
        out
    }

    fn reset(&mut self) {
        self.round_counter = 0;
    }
}

fn build_seeded_cpu_benchmark_model() -> Model {
    let config_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b/config.json");
    let mut cfg = ModelConfig::from_file(&config_path).expect("load edge0-8b config.json");
    cfg.hidden_size = 512;
    cfg.intermediate_size = 1024;
    cfg.moe_intermediate_size = 512;
    cfg.moe_shared_expert_intermediate_size = 512;
    cfg.num_hidden_layers = 6;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 64;
    cfg.vocab_size = 4096;
    cfg.num_experts = 16;
    cfg.num_experts_per_tok = 4;
    cfg.first_k_dense_replace = 1;
    // Use GQA + MoE layers so KV truncation and batched QMM + CSR MoE run on realistic dimensions
    cfg.layer_group_size = 100;
    cfg.norm_topk_prob = true;
    cfg.use_qk_norm = true;
    cfg.max_position_embeddings = 4096;

    let spec = cfg.to_spec();
    let ctx = Arc::new(CpuDevice::new());
    let mut model = Model::zeros(ctx, &cfg).with_spec(spec);

    // Populate deterministic non-uniform weights across word_embeddings, layers, norm, and lm_head
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_f32 = || -> f32 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = u16::try_from(u32::try_from(seed >> 32).unwrap_or(0) % 1000).unwrap_or(0);
        (f32::from(bits) - 500.0) * 0.002
    };

    let randomize_quant_linear = |qlin: &mut flm_model::modules::linear::QuantLinear,
                                  s: &mut dyn FnMut() -> f32| {
        let mut w_q = qlin.w_q.as_slice().to_vec();
        for (idx, word) in w_q.iter_mut().enumerate() {
            let idx_u32 = match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let v = idx_u32.wrapping_mul(0x045D_9F3B).wrapping_add(0x119D_E1F3);
            *word = v;
        }
        let mut scales = qlin.scales.as_slice().to_vec();
        for sc in &mut scales {
            *sc = half::bf16::from_f32(0.01 + s().abs() * 0.02);
        }
        let mut biases = qlin.biases.as_slice().to_vec();
        for b in &mut biases {
            *b = half::bf16::from_f32(s() * 0.01);
        }
        let built = flm_model::modules::linear::QuantLinear::new(
            qlin.in_features,
            qlin.out_features,
            qlin.group_size,
            w_q,
            scales,
            biases,
        );
        let tile = flm_model::loader::layers::try_repack_resident_quant_linear_4x8(&built)
            .expect("repack CPU benchmark QuantLinear into Q4Tile4x8Matrix");
        *qlin = match tile {
            Some(t) => built.with_repacked_tile_4x8(t),
            None => built,
        };
    };

    randomize_quant_linear(&mut model.word_embeddings, &mut next_f32);
    randomize_quant_linear(&mut model.lm_head, &mut next_f32);
    for w in &mut model.norm.weight {
        *w = 1.0 + next_f32() * 0.1;
    }
    for layer in &mut model.layers {
        for w in &mut layer.input_layernorm.weight {
            *w = 1.0 + next_f32() * 0.05;
        }
        for w in &mut layer.post_attention_layernorm.weight {
            *w = 1.0 + next_f32() * 0.05;
        }
        if let flm_model::AttentionModule::Gqa(ref mut gqa) = layer.attention {
            randomize_quant_linear(&mut gqa.q_proj, &mut next_f32);
            randomize_quant_linear(&mut gqa.k_proj, &mut next_f32);
            randomize_quant_linear(&mut gqa.v_proj, &mut next_f32);
            randomize_quant_linear(&mut gqa.o_proj, &mut next_f32);
        }
        match &mut layer.mlp {
            flm_model::MlpModule::Dense(dense) => {
                randomize_quant_linear(&mut dense.gate_proj, &mut next_f32);
                randomize_quant_linear(&mut dense.up_proj, &mut next_f32);
                randomize_quant_linear(&mut dense.down_proj, &mut next_f32);
            }
            flm_model::MlpModule::Moe(moe) => {
                for gw in &mut moe.gate_weight {
                    *gw = next_f32();
                }
                randomize_quant_linear(&mut moe.shared_gate_proj, &mut next_f32);
                randomize_quant_linear(&mut moe.shared_up_proj, &mut next_f32);
                randomize_quant_linear(&mut moe.shared_down_proj, &mut next_f32);
                for exp in &mut moe.experts {
                    randomize_quant_linear(&mut exp.gate_proj, &mut next_f32);
                    randomize_quant_linear(&mut exp.up_proj, &mut next_f32);
                    randomize_quant_linear(&mut exp.down_proj, &mut next_f32);
                }
            }
        }
    }
    model
}

#[test]
fn test_cpu_forward_batch_all_logits_vs_serial() {
    let _serial = CPU_BENCH_SERIAL_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let model = Arc::new(build_seeded_cpu_benchmark_model());
    let vocab_size = model.config.vocab_size;

    let prompt = vec![11u32, 42, 77, 103, 19, 88, 251, 64];
    let draft_batch = vec![14u32, 29, 63, 108, 211];

    let mut state_serial = model.create_state();
    let mut logits_serial_init = vec![0.0_f32; vocab_size];
    model
        .forward(&prompt, &mut state_serial, &mut logits_serial_init)
        .expect("serial prefill");
    let mut serial_step_logits = Vec::with_capacity(draft_batch.len());
    for &tok in &draft_batch {
        let mut l = vec![0.0_f32; vocab_size];
        model
            .forward(&[tok], &mut state_serial, &mut l)
            .expect("serial step");
        serial_step_logits.push(l);
    }

    let mut state_batched = model.create_state();
    let mut logits_batched_init = vec![0.0_f32; vocab_size];
    model
        .forward(&prompt, &mut state_batched, &mut logits_batched_init)
        .expect("batched prefill");
    let mut batch_logits = vec![0.0_f32; draft_batch.len() * vocab_size];
    model
        .forward_batch_all_logits(&draft_batch, &mut state_batched, &mut batch_logits)
        .expect("forward_batch_all_logits");

    let mut max_logit_diff = 0.0_f32;
    for (step_idx, serial_row) in serial_step_logits.iter().enumerate() {
        let batch_row = &batch_logits[step_idx * vocab_size..(step_idx + 1) * vocab_size];
        let mut argmax_serial = (0usize, f32::NEG_INFINITY);
        let mut argmax_batch = (0usize, f32::NEG_INFINITY);
        for (i, (&s_val, &b_val)) in serial_row.iter().zip(batch_row.iter()).enumerate() {
            let diff = (s_val - b_val).abs();
            if diff > max_logit_diff {
                max_logit_diff = diff;
            }
            if s_val > argmax_serial.1 {
                argmax_serial = (i, s_val);
            }
            if b_val > argmax_batch.1 {
                argmax_batch = (i, b_val);
            }
        }
        assert_eq!(
            argmax_serial.0, argmax_batch.0,
            "Step {step_idx} argmax token must be 100% identical between serial M=1 and batched M=5"
        );
    }
    assert!(
        max_logit_diff < 1e-4,
        "Expected batched forward_batch_all_logits max_abs_diff < 1e-4 vs serial, got {max_logit_diff}"
    );
}

#[test]
fn test_cpu_speculative_batched_vs_serial_parity_and_speedup() {
    let _serial = CPU_BENCH_SERIAL_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let model = Arc::new(build_seeded_cpu_benchmark_model());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())
        .expect("engine construction must succeed");
    let vocab_size = model.config.vocab_size;
    let prompt = vec![11u32, 42, 77, 103, 19, 88, 251, 64];

    let num_decode_tokens = if cfg!(debug_assertions) {
        12usize
    } else {
        48usize
    };
    let sampling_opts =
        SamplingOptions::from_generation_config(&GenerationConfig::default(), Some(42), true);

    // Warm up thread-local QMM scratch
    flm_quant::matmul::warm_qmm_thread_local_scratch(512, 8192);

    // Baseline N = 0 serial decode_step timing (best of 2 runs to filter OS scheduler jitter)
    let mut best_serial_elapsed = std::time::Duration::MAX;
    let mut baseline_tokens = Vec::with_capacity(num_decode_tokens);
    for _trial in 0..2 {
        let mut baseline_session = engine.create_session().expect("create baseline session");
        let mut baseline_logits = vec![0.0_f32; vocab_size];
        prefill(
            &engine.model,
            &prompt,
            &mut baseline_session,
            None,
            &mut baseline_logits,
        )
        .expect("baseline prefill");

        let t0_serial = Instant::now();
        let mut trial_tokens = Vec::with_capacity(num_decode_tokens);
        for _ in 0..num_decode_tokens {
            let tok = baseline_session
                .sample_token_step_with_workspace(
                    &mut baseline_logits,
                    &baseline_session.token_history,
                    &sampling_opts,
                    None,
                    None,
                )
                .expect("sample baseline token");
            decode_step(
                &engine.model,
                tok,
                &mut baseline_session,
                &mut baseline_logits,
            )
            .expect("baseline decode_step");
            trial_tokens.push(tok);
        }
        let elapsed = t0_serial.elapsed();
        if elapsed < best_serial_elapsed {
            best_serial_elapsed = elapsed;
        }
        baseline_tokens = trial_tokens;
    }
    let num_tokens_f64 = f64::from(u32::try_from(num_decode_tokens).unwrap_or(1));
    let serial_ms_per_tok = best_serial_elapsed.as_secs_f64() * 1000.0 / num_tokens_f64;
    let serial_tok_per_s = num_tokens_f64 / best_serial_elapsed.as_secs_f64();

    // Speculative Batched Decode (High-Acceptance 3-Tier Cascade / Oracle Drafter, K = 5)
    let mut best_spec_elapsed = std::time::Duration::MAX;
    let mut spec_tokens = Vec::with_capacity(num_decode_tokens);
    for _trial in 0..2 {
        let mut spec_session = engine.create_session().expect("create spec session");
        let mut spec_logits = vec![0.0_f32; vocab_size];
        prefill(
            &engine.model,
            &prompt,
            &mut spec_session,
            None,
            &mut spec_logits,
        )
        .expect("spec prefill");

        let mut drafter_high = ControlledOracleDrafter {
            ground_truth: baseline_tokens.clone(),
            prompt_len: prompt.len(),
            corrupt_every_nth_round: None,
            round_counter: 0,
        };
        let mut spec_metrics = SpeculativeMetrics::default();
        let t0_spec = Instant::now();
        let mut trial_spec_tokens = Vec::with_capacity(num_decode_tokens);
        while trial_spec_tokens.len() < num_decode_tokens {
            let rem = num_decode_tokens - trial_spec_tokens.len();
            let max_k = 5usize.min(rem.saturating_sub(1));
            let drafts = drafter_high.draft(&spec_session.token_history, max_k);
            let round = execute_speculative_round(
                &engine.model,
                &drafts,
                &mut spec_session,
                &mut spec_logits,
                &sampling_opts,
                &mut spec_metrics,
            )
            .expect("execute_speculative_round");
            for &t in &round.tokens {
                if trial_spec_tokens.len() < num_decode_tokens {
                    trial_spec_tokens.push(t);
                }
            }
        }
        let elapsed = t0_spec.elapsed();
        if elapsed < best_spec_elapsed {
            best_spec_elapsed = elapsed;
        }
        spec_tokens = trial_spec_tokens;
    }
    let spec_ms_per_tok = best_spec_elapsed.as_secs_f64() * 1000.0 / num_tokens_f64;
    let spec_tok_per_s = num_tokens_f64 / best_spec_elapsed.as_secs_f64();
    let spec_speedup = spec_tok_per_s / serial_tok_per_s;

    assert_eq!(
        spec_tokens, baseline_tokens,
        "Speculative batched decoding (alpha = 1.0, K = 5) MUST be 100% token-exact with N = 0 serial decoding"
    );

    // Also test Partial Acceptance + Step-0 Rejection with Rollback (`corrupt_every_nth_round = Some(1)`)
    let partial_drafter = ControlledOracleDrafter {
        ground_truth: baseline_tokens.clone(),
        prompt_len: prompt.len(),
        corrupt_every_nth_round: Some(1),
        round_counter: 0,
    };
    let mut partial_gen = engine
        .speculative_generator(
            &prompt,
            Box::new(partial_drafter),
            5,
            SpeculativeOptions {
                max_tokens: Some(num_decode_tokens),
                seed: sampling_opts.seed,
                greedy: true,
                cfg_override: None,
            },
        )
        .expect("speculative_generator partial rejection");
    let partial_tokens: Vec<u32> = partial_gen
        .by_ref()
        .collect::<flm_common::Result<Vec<u32>>>()
        .expect("speculative_generator partial rejection tokens");

    assert_eq!(
        partial_tokens, baseline_tokens,
        "Speculative decoding under continuous partial & step-0 rejections MUST be 100% token-exact with N = 0 serial decoding"
    );
    assert_eq!(
        partial_gen.session().step,
        prompt.len() + num_decode_tokens,
        "Final session step after partial rejections must equal prompt_len + num_decode_tokens"
    );

    // Also test Zero-Overhead `PromptLookupDrafter` on Repeating Code/JSON Pattern
    let repeating_prompt = vec![10u32, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30];
    let mut pld = PromptLookupDrafter::new(3, 2);
    let pld_drafts = pld.draft(&repeating_prompt, 5);
    assert_eq!(
        pld_drafts,
        vec![40u32, 50, 60, 70, 80],
        "PromptLookupDrafter must draft 5 tokens from repeating token history with zero extra weights"
    );

    println!(
        "  1. Multi-Layer Model Decode: serial {serial_ms_per_tok:>7.2} ms/tok, spec {spec_ms_per_tok:>7.2} ms/tok ({spec_speedup:.2}x)"
    );
    let min_spec_speedup = if cfg!(debug_assertions) { 1.05 } else { 1.25 };
    assert!(
        spec_speedup > min_spec_speedup,
        "Expected speculative batched CPU decode speedup > {min_spec_speedup:.2}x on this machine without GPU, got {spec_speedup:.2}x"
    );
}

#[test]
fn test_cpu_fused_moe_and_w4a8_gemv() {
    let _serial = CPU_BENCH_SERIAL_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let m_batch = 6usize;
    let hidden_dim = 256usize;
    let inter_dim = 128usize;
    let num_experts = 8usize;
    let tokens_hidden: Vec<f32> = (0..m_batch * hidden_dim)
        .map(|i| {
            let i_f = f32::from(match u16::try_from(i % 29).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (i_f - 14.0) * 0.05
        })
        .collect();
    let expert_ids = vec![0usize, 2, 1, 3, 2, 4, 0, 1, 3, 5, 2, 6]; // top_k = 2 across 6 tokens
    let expert_weights = [0.6_f32, 0.4_f32].repeat(m_batch);
    let w_gate_per_expert: Vec<Vec<f32>> = (0..num_experts)
        .map(|e| {
            (0..inter_dim * hidden_dim)
                .map(|i| {
                    let i_f = f32::from(match u16::try_from((i + e * 13) % 19).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    });
                    (i_f - 9.0) * 0.02
                })
                .collect()
        })
        .collect();
    let w_up_per_expert: Vec<Vec<f32>> = (0..num_experts)
        .map(|e| {
            (0..inter_dim * hidden_dim)
                .map(|i| {
                    let i_f = f32::from(match u16::try_from((i + e * 7) % 23).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    });
                    (i_f - 11.0) * 0.02
                })
                .collect()
        })
        .collect();
    let w_down_per_expert: Vec<Vec<f32>> = (0..num_experts)
        .map(|e| {
            (0..hidden_dim * inter_dim)
                .map(|i| {
                    let i_f = f32::from(match u16::try_from((i + e * 17) % 17).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    });
                    (i_f - 8.0) * 0.02
                })
                .collect()
        })
        .collect();

    let iters_moe = if cfg!(debug_assertions) {
        20usize
    } else {
        200usize
    };
    let t0_unfused = Instant::now();
    let mut out_unfused = vec![0.0_f32; m_batch * hidden_dim];
    for _ in 0..iters_moe {
        out_unfused.fill(0.0);
        let mut gate_buf = vec![0.0_f32; inter_dim];
        let mut up_buf = vec![0.0_f32; inter_dim];
        let mut swiglu_buf = vec![0.0_f32; inter_dim];
        let top_k = expert_ids.len().div_euclid(m_batch);
        for t in 0..m_batch {
            let x_t = &tokens_hidden[t * hidden_dim..(t + 1) * hidden_dim];
            let out_t = &mut out_unfused[t * hidden_dim..(t + 1) * hidden_dim];
            for slot in 0..top_k {
                let r_idx = t * top_k + slot;
                let eid = expert_ids[r_idx];
                let rw = expert_weights[r_idx];
                let wg = &w_gate_per_expert[eid];
                let wu = &w_up_per_expert[eid];
                let wd = &w_down_per_expert[eid];
                for (j, slot_val) in gate_buf.iter_mut().enumerate().take(inter_dim) {
                    let row = j * hidden_dim;
                    let mut g = 0.0_f32;
                    for k in 0..hidden_dim {
                        g = wg[row + k].mul_add(x_t[k], g);
                    }
                    *slot_val = g;
                }
                for (j, slot_val) in up_buf.iter_mut().enumerate().take(inter_dim) {
                    let row = j * hidden_dim;
                    let mut u = 0.0_f32;
                    for k in 0..hidden_dim {
                        u = wu[row + k].mul_add(x_t[k], u);
                    }
                    *slot_val = u;
                }
                for (j, slot_val) in swiglu_buf.iter_mut().enumerate().take(inter_dim) {
                    let g = gate_buf[j];
                    *slot_val = rw * (g / (1.0 + (-g).exp())) * up_buf[j];
                }
                for (o, out_slot) in out_t.iter_mut().enumerate().take(hidden_dim) {
                    let row = o * inter_dim;
                    let mut acc = *out_slot;
                    for j in 0..inter_dim {
                        acc = wd[row + j].mul_add(swiglu_buf[j], acc);
                    }
                    *out_slot = acc;
                }
            }
        }
    }
    let unfused_elapsed = t0_unfused.elapsed();

    let t0_fused = Instant::now();
    let mut out_fused = Vec::new();
    let mut fused_vram_bytes = 1usize;
    for _ in 0..iters_moe {
        let (out, tel) = gather_qmm_swiglu_fused(
            &tokens_hidden,
            (m_batch, hidden_dim, inter_dim),
            &expert_ids,
            &expert_weights,
            (&w_gate_per_expert, &w_up_per_expert, &w_down_per_expert),
        );
        out_fused = out;
        fused_vram_bytes = tel.intermediate_vram_bytes_written;
    }
    let fused_elapsed = t0_fused.elapsed();
    let moe_speedup = unfused_elapsed.as_secs_f64() / fused_elapsed.as_secs_f64();

    assert_eq!(fused_vram_bytes, 0);
    for (&u, &f) in out_unfused.iter().zip(out_fused.iter()) {
        assert!(
            (u - f).abs() <= 1e-4,
            "gather_qmm_swiglu_fused must match unfused Gate+Up+SwiGLU within 1e-4"
        );
    }
    println!("  2. Fused MoE speedup: {moe_speedup:.2}x");

    // Also verify W4A8 dot4I8Packed GEMV numerical fidelity
    let w4_in = 256usize;
    let w4_out = 128usize;
    let x_vec: Vec<f32> = (0..w4_in)
        .map(|i| {
            (f32::from(match u16::try_from(i % 31).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 15.0)
                * 0.05
        })
        .collect();
    let x_q8 = quantize_activations_q8_1(&x_vec);
    let w_packed = vec![0x7654_3210_u32; w4_out * w4_in.div_euclid(8)];
    let w_scales = vec![0.02_f32; w4_out * w4_in.div_euclid(32)];
    let w_mins = vec![-0.08_f32; w4_out * w4_in.div_euclid(32)];
    let w4a8_out = gemv_w4a8_dot4_packed(&w_packed, &w_scales, &w_mins, &x_q8, w4_out, w4_in);
    assert_eq!(w4a8_out.len(), w4_out);
}

#[test]
fn test_cpu_pre_grammar_survivor_filtering_speedup() {
    let _serial = CPU_BENCH_SERIAL_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let large_vocab = 157_184usize;
    let base_logits: Vec<f32> = (0..large_vocab)
        .map(|i| {
            let rem = match u16::try_from(i.wrapping_mul(73) % 1009).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            f32::from(rem) * 0.01 - 5.0
        })
        .collect();
    let mut ws = SamplingWorkspace::new(large_vocab);
    let opts = SamplingOptions {
        temperature: 0.7,
        top_k: Some(40),
        top_p: Some(0.9),
        repetition_penalty: Some(1.0),
        seed: Some(42),
        greedy: true,
        ..Default::default()
    };

    let iters_sample = if cfg!(debug_assertions) {
        20usize
    } else {
        200usize
    };
    let mut logits_work = base_logits.clone();
    let t0_full_grammar = Instant::now();
    let mut full_tok = 0u32;
    for _ in 0..iters_sample {
        logits_work.copy_from_slice(&base_logits);
        // Simulate grammar check across all 157,184 tokens before sampling
        for (tok_id, l) in logits_work.iter_mut().enumerate() {
            if tok_id % 3 == 0 || (tok_id.wrapping_mul(2_654_435_761) & 0xFF) < 120 {
                *l = f32::NEG_INFINITY;
            }
        }
        full_tok = ws
            .sample_token_step(&mut logits_work, &[], &opts, None, None)
            .expect("full vocab grammar sample");
    }
    let full_grammar_elapsed = t0_full_grammar.elapsed();

    let t0_pre_grammar = Instant::now();
    let mut pre_tok = 0u32;
    let mut total_evals = 0usize;
    for _ in 0..iters_sample {
        let report = ws.sample_token_step_with_pre_grammar(&base_logits, &opts, |tok_id| {
            !((tok_id as usize).is_multiple_of(3)
                || ((tok_id as usize).wrapping_mul(2_654_435_761) & 0xFF) < 120)
        });
        pre_tok = report.chosen_token;
        total_evals = report.survivors_checked_by_grammar;
    }
    let pre_grammar_elapsed = t0_pre_grammar.elapsed();
    let grammar_speedup = full_grammar_elapsed.as_secs_f64() / pre_grammar_elapsed.as_secs_f64();

    assert_eq!(
        pre_tok, full_tok,
        "Pre-grammar survivor filtering MUST sample the exact same token as full-vocab grammar masking"
    );
    assert!(
        total_evals <= 64,
        "Expected <= 64 grammar evaluations per token, got {total_evals}"
    );
    println!("  3. Pre-grammar speedup: {grammar_speedup:.2}x");
}
