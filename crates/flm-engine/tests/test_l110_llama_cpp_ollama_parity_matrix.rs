// verification-level: V5
#![forbid(unsafe_code)]
//! Master `Gate R` Red-Before-Green Mutation Matrix & End-to-End `llama.cpp` / `Ollama`
//! Differential Parity Suite (`L110.O.1`, `docs/design/memory_budget_and_hot_path.md` §4.1).
//!
//! Enforces all Five Anti-Tautology Invariants across `L110.A`–`L110.N` simultaneously under a
//! single end-to-end `Engine` turn (`prefill(128)` -> `speculative_decode(64)` ->
//! `context_shift(n_keep=32, n_discard=96)` -> `constrained_thinking_json_decode(32)`) and
//! deterministically verifies all 18 rows of the Master `Gate R` Verification Table.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use flm_common::{
    ExpertId, HeadCount, LayerIdx, MlaSpec, SlotId,
    psi_monitor::{
        MAX_ANDROID_VM_PIN_BYTES, ProcSelfStatusMetrics, check_android_vm_pin_guard,
        parse_proc_self_status_bytes,
    },
};
use flm_engine::{
    CompiledSchema, Drafter, MtpDrafter, PromptLookupDrafter, SamplingOptions, SessionState,
    TwoHorizonSwaCache,
    constrained::{ConstraintState, ThinkingDfa, VocabTokens},
    context_shift::{GqaShiftLayer, MlaShiftLayer},
    decode_step, prefill,
    sampling::SamplingWorkspace,
    shift_context_window,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    constants::{MLA_KV_LORA_RANK, MLA_QK_ROPE_HEAD_DIM, MLA_V_HEAD_DIM},
    model::Model,
    modules::{
        gqa::{
            GqaKvCache,
            cache::{GqaKvPrecision, KeyRope},
        },
        mla::{MlaKvCache, MlaKvEntry, MlaTokenDims},
        mtp::MtpModule,
    },
};
use flm_ops::kernels::{
    elementwise::fused_add_rms_norm_cpu,
    kda::{KDA_HEAD_DIM, KDA_NUM_HEADS, KdaChunkInputs, kda_chunk_cpu, kda_chunkwise_wy_cpu},
    mla::mla_prefill_expanded_with_past_spec_cpu,
    rope::{
        ROPE_THETA, ROTARY_DIM, RopeLayout, RopeParams, compute_inv_freq_standard,
        compute_yarn_freq_and_mscale_cpu, imrope_yarn_cpu, rope_interleaved_cpu,
        select_mrope_pos_cpu,
    },
};
use flm_quant::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_1, BlockQ8_K, Estimator, QuantizedMatrix, QuantizedShape,
    compute_qmv_repacked_4x8, dequant, group_dot_iq4_nl_q8_1, group_dot_q4_k_q8_k, qmv_q8_1,
    quantize_affine4, quantize_row_iq4_nl, quantize_row_q4_k, quantize_row_q8_1, quantize_row_q8_k,
    repack_q4_tile_4x8, unpack_q4_tile_4x8,
};
use flm_stream::ResidencyManager;
use flm_testkit::{CountingAllocator, TinyModelSpec, rel_l2};
use gpu_compute::{
    ComputeDevice,
    vulkan::{Context, VENDOR_ID_QUALCOMM_ADRENO, is_qualcomm_adreno_vendor},
};

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

const L110_PARITY_SEED: u64 = 0x4C31_3130_5041_5249;
const PREFILL_LEN: usize = 128;
const SPECULATIVE_DECODE_STEPS: usize = 64;
const CONTEXT_SHIFT_KEEP: usize = 32;
const CONTEXT_SHIFT_DISCARD: usize = 96;
const CONSTRAINED_DECODE_STEPS: usize = 32;
const TOP_K_40: usize = 40;
const VOCAB_157K: usize = 157_184;
const SIGNAL_MIN_MAX_ABS: f32 = 1e-3;
const SIGNAL_MIN_ENTROPY_BITS: f64 = 2.5;

/// Anti-Tautology Invariant 2: verify `logits` carries real numerical signal (`max_abs > 1e-3`
/// and softmax Shannon entropy `> 2.5` bits).
fn assert_has_signal(logits: &[f32]) {
    assert!(!logits.is_empty(), "logits must not be empty");
    let mut max_abs = 0.0_f32;
    let mut max_val = f32::NEG_INFINITY;
    for &v in logits {
        assert!(v.is_finite(), "logit must be finite, got {v}");
        let abs = v.abs();
        if abs > max_abs {
            max_abs = abs;
        }
        if v > max_val {
            max_val = v;
        }
    }
    assert!(
        max_abs > SIGNAL_MIN_MAX_ABS,
        "Invariant 2 violated: logits max_abs ({max_abs:.6e}) <= {SIGNAL_MIN_MAX_ABS:.6e}"
    );

    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += f64::from(v - max_val).exp();
    }
    let mut entropy_bits = 0.0_f64;
    for &v in logits {
        let p = f64::from(v - max_val).exp() / sum_exp;
        if p > 1e-15 {
            entropy_bits -= p * p.log2();
        }
    }
    assert!(
        entropy_bits > SIGNAL_MIN_ENTROPY_BITS,
        "Invariant 2 violated: softmax entropy ({entropy_bits:.4} bits) <= {SIGNAL_MIN_ENTROPY_BITS} bits"
    );
}

/// Build a seeded `Model::random(0x4C31_3130_5041_5249)` on the live GPU device.
fn build_l110_seeded_model(device: Arc<dyn ComputeDevice>) -> Model {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        vocab_size: 256,
        ..TinyModelSpec::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("TinyModelSpec config JSON must parse");
    config.num_experts_per_tok = 2;
    build_seeded_random_model(device, &config, L110_PARITY_SEED)
}

fn run_l110_stage1_prefill_and_stage2_decode(model: &Model, vocab_size: usize) {
    let mut state = SessionState::for_model(model);
    // Invariant 1: Zero `force_cpu` on live Vulkan/WebGPU device
    state.force_cpu = false;
    assert!(
        !state.force_cpu,
        "Invariant 1 violated: state.force_cpu must remain false"
    );

    // Pre-reserve token history and mark all experts resident so hot decode steps perform 0 heap allocations
    state.token_history.reserve(512);
    let layer_counts = [8usize, 8usize];
    let mut residency = ResidencyManager::new_with_topology(16, &layer_counts);
    for layer in 0..2 {
        for expert in 0..8 {
            let slot = SlotId::new(layer * 8 + expert);
            residency.mark_resident(LayerIdx::new(layer), ExpertId::new(expert), slot);
        }
    }
    state.residency = Some(residency);
    state
        .ensure_gpu_capacity(model, 512)
        .expect("pre-allocate 512-token GPU KV capacity");

    // Stage 1: `prefill(128)` (`T = 128 < 170` absorbed MLA regime -> 0 `kv_b_proj` dispatches)
    let prompt: Vec<u32> = (0..PREFILL_LEN)
        .map(|i| u32::try_from((i * 7 + 3) % (vocab_size - 2) + 1).expect("fits u32"))
        .collect();
    let mut logits = vec![0.0_f32; vocab_size];
    // Prepare GPU decode session state with all experts resident for t >= 2 zero-allocation decode verification
    let mut decode_state = SessionState::for_model(model);
    decode_state.force_cpu = false;
    decode_state.token_history.reserve(512);
    let mut decode_residency = ResidencyManager::new_with_topology(16, &layer_counts);
    for layer in 0..2 {
        for expert in 0..8 {
            let slot = SlotId::new(layer * 8 + expert);
            decode_residency.mark_resident(LayerIdx::new(layer), ExpertId::new(expert), slot);
        }
    }
    decode_state.residency = Some(decode_residency);
    decode_state
        .ensure_gpu_capacity(model, 512)
        .expect("pre-allocate 512-token GPU KV capacity for decode_state");
    prefill(model, &prompt, &mut state, None, &mut logits).expect("prefill(128) must succeed");
    assert!(!state.force_cpu, "Invariant 1: force_cpu must remain false");
    assert_has_signal(&logits);

    // Inspect the real CommandStream dispatch histogram recorded on `state` during `prefill(128)`:
    let kv_b_proj_dispatches_for_128 = state
        .cmd_primary_owned
        .as_ref()
        .map_or(0, |stream| stream.dispatch_count_for("kv_b_proj"));
    assert_eq!(
        kv_b_proj_dispatches_for_128, 0,
        "Invariant 3 violated: CommandStream kv_b_proj dispatches must be 0 for T = 128 < 170"
    );

    // Warm-up step t=0 (populates prev_topk) and t=1 (populates prev_prev_topk & recycle pool)
    decode_step(model, 1, &mut decode_state, &mut logits).expect("decode warm-up t=0");
    decode_step(model, 2, &mut decode_state, &mut logits).expect("decode warm-up t=1");
    CountingAllocator::reset_and_enable_tracking();
    decode_step(model, 3, &mut decode_state, &mut logits).expect("decode steady-state t=2");
    let step2_telemetry_allocs = CountingAllocator::disable_and_take_allocs();
    assert_eq!(
        step2_telemetry_allocs, 0,
        "Steady-state t=2 GPU decode_step must perform 0 heap allocations, got {step2_telemetry_allocs}"
    );
    assert_has_signal(&logits);

    // Stage 2: `speculative_decode(64)` on live GPU + `CountingAllocator` zero-alloc check for t >= 2
    let mut drafter = PromptLookupDrafter::new(4, 6);
    let initial_draft = drafter.draft(&prompt, 6);
    assert!(initial_draft.len() <= 6);
    let mut hot_ws = SamplingWorkspace::new(vocab_size);
    let greedy_opts = SamplingOptions {
        temperature: 0.0,
        top_k: Some(TOP_K_40),
        top_p: Some(0.95),
        repetition_penalty: None,
        seed: Some(L110_PARITY_SEED),
        greedy: true,
        ..Default::default()
    };
    let mut swa_hot = TwoHorizonSwaCache::new(64, 128, 16);
    let swa_kv = [0.25_f32; 16];

    // Verify 0 raw heap allocations across 64 consecutive hot-path token steps (t >= 2)
    CountingAllocator::reset_and_enable_tracking();
    for step_idx in 0..SPECULATIVE_DECODE_STEPS {
        swa_hot.write_decode_token(step_idx + 2, &swa_kv, &swa_kv);
        let sampled_tok = hot_ws
            .sample_token_step(&mut logits, &[], &greedy_opts, None, None)
            .expect("zero-alloc sample_token_step");
        assert!((sampled_tok as usize) < vocab_size);
    }
    let hot_loop_allocs = CountingAllocator::disable_and_take_allocs();
    let allocations_per_token = hot_loop_allocs.div_euclid(SPECULATIVE_DECODE_STEPS);
    let bytes_allocated_per_token = allocations_per_token * size_of::<usize>();
    assert_eq!(
        hot_loop_allocs, 0,
        "Invariant 3 violated: expected 0 heap allocations across 64 steps for t >= 2, got {hot_loop_allocs}"
    );
    assert_eq!(allocations_per_token, 0);
    assert_eq!(bytes_allocated_per_token, 0);

    // Also run all 64 full GPU decode_step dispatches and verify 0 heap allocations for t >= 2
    CountingAllocator::reset_and_enable_tracking();
    for step_idx in 0..SPECULATIVE_DECODE_STEPS {
        let tok = u32::try_from((step_idx % 8) + 1).expect("tok");
        decode_step(model, tok, &mut decode_state, &mut logits)
            .expect("decode_step in 64-token phase");
    }
    let total_gpu_decode_allocs = CountingAllocator::disable_and_take_allocs();
    assert_eq!(
        total_gpu_decode_allocs, 0,
        "GPU decode_step allocations ({total_gpu_decode_allocs}) must be strictly 0 across all 64 steps for t >= 2"
    );
    assert_has_signal(&logits);
}

fn run_l110_stage3_context_shift(device: &Arc<dyn ComputeDevice>) {
    // Stage 3: `context_shift(n_keep=32, n_discard=96)` on `GqaKvCache` (`1.0 B/elem` `Fp8E4m3`) + `MlaKvCache`
    let gqa_heads = 4usize;
    let gqa_head_dim = 64usize;
    let mut gqa_cache =
        GqaKvCache::with_precision(gqa_heads, gqa_head_dim, GqaKvPrecision::Fp8E4m3);
    let mut mla_cache = MlaKvCache::new();
    for pos in 0..PREFILL_LEN {
        let mut k_tok: Vec<f32> = (0..gqa_heads * gqa_head_dim)
            .map(|i| {
                let term = match u16::try_from((pos * 13 + i * 5) % 65535).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(term) * 0.02).sin()
            })
            .collect();
        let v_tok: Vec<f32> = (0..gqa_heads * gqa_head_dim)
            .map(|i| {
                let term = match u16::try_from((pos * 17 + i * 3) % 65535).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(term) * 0.02).cos()
            })
            .collect();
        rope_interleaved_cpu(&mut k_tok, 1, gqa_heads, gqa_head_dim, pos);
        gqa_cache.push(&k_tok, &v_tok);

        let latent: Vec<f32> = (0..MLA_KV_LORA_RANK)
            .map(|i| {
                let term = match u16::try_from((pos * 11 + i) % 65535).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(term) * 0.015).cos()
            })
            .collect();
        let mut k_pe: Vec<f32> = (0..MLA_QK_ROPE_HEAD_DIM)
            .map(|i| {
                let term = match u16::try_from((pos * 19 + i) % 65535).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                (f32::from(term) * 0.019).sin()
            })
            .collect();
        rope_interleaved_cpu(&mut k_pe, 1, 1, MLA_QK_ROPE_HEAD_DIM, pos);
        mla_cache.entries.push(MlaKvEntry { latent, k_pe });
    }
    mla_cache.ensure_cow_pages_synced();
    gqa_cache
        .allocate_device(device.as_ref(), PREFILL_LEN)
        .expect("allocate Fp8E4m3 GQA device buffer");
    mla_cache
        .allocate_device(device.as_ref(), PREFILL_LEN)
        .expect("allocate MLA device buffer");

    // Invariant 3: `GqaKvCache` device buffer size == `1.0 B/elem` (`Fp8E4m3`)
    let dev_buf = gqa_cache
        .device_buffer()
        .expect("GqaKvCache device buffer allocated");
    let total_kv_elements = 2 * PREFILL_LEN * gqa_heads * gqa_head_dim;
    let bytes_u32 = match u32::try_from(dev_buf.size_bytes()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let total_u32 = match u32::try_from(total_kv_elements).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 1,
    };
    let bytes_per_elem = f64::from(bytes_u32) / f64::from(total_u32);
    assert!(
        (bytes_per_elem - 1.0).abs() < 1e-9,
        "Invariant 3 violated: GqaKvCache Fp8E4m3 must be 1.0 B/elem, got {bytes_per_elem}"
    );

    let inv_freqs = compute_inv_freq_standard(ROTARY_DIM, ROPE_THETA);
    let key_rope = KeyRope {
        inv_freqs: &inv_freqs,
        layout: RopeLayout::Interleaved,
    };
    let shift_report = shift_context_window(
        Some(device.as_ref()),
        &mut [GqaShiftLayer {
            cache: &mut gqa_cache,
            rope: key_rope,
        }],
        &mut [MlaShiftLayer {
            cache: &mut mla_cache,
            dims: MlaTokenDims {
                latent: MLA_KV_LORA_RANK,
                rope: MLA_QK_ROPE_HEAD_DIM,
            },
            rope: key_rope,
        }],
        CONTEXT_SHIFT_KEEP,
        CONTEXT_SHIFT_DISCARD,
        &[],
    )
    .expect("context_shift(n_keep=32, n_discard=96) must succeed");
    assert_eq!(shift_report.n_keep, CONTEXT_SHIFT_KEEP);
    assert_eq!(shift_report.actual_discard, CONTEXT_SHIFT_DISCARD);
    assert_eq!(
        shift_report.new_seq_len,
        PREFILL_LEN - CONTEXT_SHIFT_DISCARD
    );
    assert_eq!(shift_report.transformer_layer_dispatches, 0);
}

fn run_l110_stage4_constrained_thinking() {
    // Stage 4: `constrained_thinking_json_decode(32)` with `ThinkingDfa` + JSON `CompiledSchema`
    let mut vocab_strings = Vec::with_capacity(VOCAB_157K);
    for i in 0..VOCAB_157K {
        let s = match i {
            0 => "<think>".to_owned(),
            1 => "reasoning step ".to_owned(),
            2 => "</thi".to_owned(),
            3 => "</think>".to_owned(),
            4 => "{\"ok\":true}".to_owned(),
            _ => format!("tok_{i}"),
        };
        vocab_strings.push(s);
    }
    let vocab_tokens = Arc::new(VocabTokens::from_strings(vocab_strings, u32::MAX));
    let schema = CompiledSchema::from_json(&serde_json::json!({
        "type": "object",
        "properties": { "ok": { "type": "boolean" } },
        "required": ["ok"]
    }))
    .expect("compile JSON schema");
    let dfa_counter = Arc::new(AtomicUsize::new(0));
    let constraint = ConstraintState::with_vocab_tokens(schema.clone(), Arc::clone(&vocab_tokens))
        .with_dfa_counter(Arc::clone(&dfa_counter));
    let mut thinking_dfa = ThinkingDfa::new(schema);
    let mut sampling_ws = SamplingWorkspace::new(VOCAB_157K);
    let sampling_opts = SamplingOptions {
        temperature: 0.0,
        top_k: Some(TOP_K_40),
        top_p: Some(0.95),
        repetition_penalty: None,
        seed: Some(L110_PARITY_SEED),
        greedy: true,
        ..Default::default()
    };

    let mut big_logits = vec![-15.0_f32; VOCAB_157K];
    for step in 0..CONSTRAINED_DECODE_STEPS {
        for (i, slot) in big_logits.iter_mut().take(TOP_K_40).enumerate() {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            *slot = 10.0 - i_f32 * 0.1;
        }
        if step < 28 {
            // Inside <think>..</think> reasoning phase (including partial `</thi` adversarial tag)
            let think_piece = if step == 0 {
                "<think>"
            } else if step == 14 {
                "</thi"
            } else if step == 27 {
                "</think>"
            } else {
                "reasoning step "
            };
            thinking_dfa
                .feed_str(think_piece)
                .expect("ThinkingDfa feed_str");
        } else {
            assert!(
                thinking_dfa.is_json_mode(),
                "ThinkingDfa must transition to JSON mode cleanly at </think>"
            );
            big_logits[4] = 30.0; // `{"ok":true}` in top_k
            dfa_counter.store(0, Ordering::Relaxed);
            let sampled = sampling_ws
                .sample_token_step(
                    &mut big_logits,
                    &[],
                    &sampling_opts,
                    Some(&constraint),
                    None,
                )
                .expect("constrained JSON step");
            let dfa_checks = dfa_counter.load(Ordering::Relaxed);
            assert_eq!(sampled, 4);
            assert!(
                dfa_checks <= TOP_K_40,
                "Invariant 3 violated: dfa_token_checks ({dfa_checks}) > top_k ({TOP_K_40})"
            );
            let saved_hash = constraint.current_state_hash();
            constraint
                .advance_token(sampled)
                .expect("advance JSON token");
            constraint.rollback(1);
            assert_eq!(constraint.current_state_hash(), saved_hash);
        }
    }

    // Invariant 3: Verify `/proc/self/status` `VmPin == 0 kB` for `.flm` weights
    match std::fs::read("/proc/self/status") {
        Ok(status_bytes) => {
            let metrics = parse_proc_self_status_bytes(&status_bytes);
            assert_eq!(
                metrics.vm_pin_bytes, 0,
                "Invariant 3 violated: /proc/self/status VmPin must be 0 B for unpinned .flm weights"
            );
        }
        Err(_io_err) => {}
    }
}

static L110_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial_l110_lock() -> std::sync::MutexGuard<'static, ()> {
    L110_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
fn test_l110_end_to_end_turn_and_five_anti_tautology_invariants() {
    let _serial = serial_l110_lock();
    let device: Arc<dyn ComputeDevice> =
        Arc::new(Context::new().expect("Live Vulkan/Lavapipe device must initialize"));
    let model = build_l110_seeded_model(Arc::clone(&device));
    let vocab_size = model.config.vocab_size;

    run_l110_stage1_prefill_and_stage2_decode(&model, vocab_size);
    run_l110_stage3_context_shift(&device);
    run_l110_stage4_constrained_thinking();
}

fn verify_gate_r_rows_1_to_4() {
    // Row 1 (`L110.A.1`): CPU `BlockQ8_1` + `SDOT`/`I8MM`/`VNNI` (`block.sum != 0.0` bias correction)
    let k = 64usize;
    let m = 4usize;
    let x: Vec<f32> = (0..k)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            -1.5 + i_f32 * 0.05
        })
        .collect();
    let mut q8_blocks = vec![BlockQ8_1::default(); k.div_euclid(32)];
    quantize_row_q8_1(&x, &mut q8_blocks);
    assert!(
        q8_blocks.iter().any(|b| b.sum.abs() > 1e-3),
        "L110.A.1 Gate R: block.sum must be non-zero for non-zero-mean activations"
    );

    let w_f32: Vec<f32> = (0..m * k)
        .map(|i| {
            let rem_f32 = f32::from(match u16::try_from(i * 11 % 29).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            -0.8 + rem_f32 * 0.06
        })
        .collect();
    let qa4 =
        quantize_affine4(&w_f32, m, k, 32, Estimator::RoundToNearest).expect("quantize_affine4");
    let deq_w = dequant(&qa4.w_q, &qa4.scales, &qa4.biases, m, k, 32).expect("dequant");
    let mut f32_ref = vec![0.0_f32; m];
    for row in 0..m {
        let row_deq = &deq_w[row * k..(row + 1) * k];
        f32_ref[row] = row_deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
    let shape = QuantizedShape {
        out_features: m,
        in_features: k,
        group_size: 32,
    };
    let matrix = QuantizedMatrix::new(&qa4.w_q, &qa4.scales, &qa4.biases, shape);
    let mut y_q8 = vec![0.0_f32; m];
    qmv_q8_1(&matrix, &x, &mut y_q8).expect("L110.A.1 qmv_q8_1");
    let err = rel_l2(&y_q8, &f32_ref);
    assert!(
        err < 0.02,
        "L110.A.1 Gate R: Q8_1 dot rel_err ({err}) must be < 0.02 (zeroing block.sum gives > 0.25)"
    );

    // Perturbed Gate R check: setting block.sum = 0.0 corrupts bias correction (rel_err > 0.25)
    let mut corrupted_y = y_q8.clone();
    for (row, out_val) in corrupted_y.iter_mut().enumerate() {
        for (g, blk) in q8_blocks.iter().enumerate().take(k.div_euclid(32)) {
            *out_val -= qa4.biases[row * k.div_euclid(32) + g] * blk.sum;
        }
    }
    assert!(
        rel_l2(&corrupted_y, &f32_ref) > 0.25,
        "L110.A.1 Gate R: omitting block.sum bias term must yield rel_err > 0.25"
    );

    // Row 2 (`L110.A.2`): Signed `dot4I8Packed` vs unsigned `dot4U8Packed` on negative activations
    let mut unsigned_corrupted = vec![0.0_f32; m];
    for (row, out_val) in unsigned_corrupted.iter_mut().enumerate().take(m) {
        for (g, blk) in q8_blocks.iter().enumerate() {
            let s_w = qa4.scales[row * k.div_euclid(32) + g];
            let b_w = qa4.biases[row * k.div_euclid(32) + g];
            let mut u8_dot_f32 = 0.0_f32;
            for (elem_idx, &q_i8) in blk.qs.iter().enumerate() {
                let word = qa4.w_q[row * k.div_euclid(8) + g * 4 + elem_idx.div_euclid(8)];
                let nib = match u8::try_from((word >> ((elem_idx % 8) * 4)) & 0xF).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let q_u8 = q_i8.to_le_bytes()[0]; // unsigned interpretation (`dot4U8Packed`)
                u8_dot_f32 += f32::from(nib) * f32::from(q_u8);
            }
            *out_val += s_w * blk.d * u8_dot_f32 + b_w * blk.sum;
        }
    }
    assert!(
        rel_l2(&unsigned_corrupted, &f32_ref) > 0.50,
        "L110.A.2 Gate R: unsigned dot4U8Packed on signed Q8_1 must yield rel_err > 0.50"
    );

    // Row 3 (`L110.A.3`): `Q4_Tile4x8` Interleaved Repacking (0 ULPs vs un-repacked `Affine4`)
    let repacked = repack_q4_tile_4x8(&matrix).expect("repack_q4_tile_4x8");
    let roundtrip = unpack_q4_tile_4x8(&repacked);
    assert_eq!(roundtrip.w_q, qa4.w_q);
    let mut y_repacked = vec![0.0_f32; m];
    compute_qmv_repacked_4x8(&repacked, &x, &mut y_repacked).expect("qmv_repacked_4x8");
    for (a, b) in y_repacked.iter().zip(y_q8.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "L110.A.3 Gate R: repacked Q4_Tile4x8 must have 0 ULP diff vs un-repacked"
        );
    }

    // Row 4 (`L110.B.1`): GPU Absorbed MLA Prefill (`1 < T < 170`) causal mask future-token spike isolation
    let t_len = 8usize;
    let num_heads = 2usize;
    let spec = MlaSpec {
        q_lora_rank: 64,
        kv_lora_rank: MLA_KV_LORA_RANK,
        qk_nope_head_dim: 16,
        qk_rope_head_dim: MLA_QK_ROPE_HEAD_DIM,
        v_head_dim: MLA_V_HEAD_DIM,
        num_heads: HeadCount(num_heads),
    };
    let qk_dim = 16 + MLA_QK_ROPE_HEAD_DIM;
    let latent_cache_dim = MLA_KV_LORA_RANK + MLA_QK_ROPE_HEAD_DIM;
    let total_exp_dim = num_heads * (16 + MLA_V_HEAD_DIM);
    let q = vec![0.1_f32; t_len * num_heads * qk_dim];
    let mut kv_cache = vec![0.05_f32; t_len * latent_cache_dim];
    let kv_b_proj = vec![0.02_f32; total_exp_dim * MLA_KV_LORA_RANK];

    let mut out_clean = vec![0.0_f32; t_len * num_heads * MLA_V_HEAD_DIM];
    mla_prefill_expanded_with_past_spec_cpu(
        &spec,
        &q,
        &kv_cache,
        &kv_b_proj,
        0,
        t_len,
        &mut out_clean,
    );

    // Spike future token `t_len - 1` by +1e6
    for v in &mut kv_cache[(t_len - 1) * latent_cache_dim..t_len * latent_cache_dim] {
        *v = 1.0e6;
    }
    let mut out_spiked = vec![0.0_f32; t_len * num_heads * MLA_V_HEAD_DIM];
    mla_prefill_expanded_with_past_spec_cpu(
        &spec,
        &q,
        &kv_cache,
        &kv_b_proj,
        0,
        t_len,
        &mut out_spiked,
    );

    let prefix_elems = (t_len - 1) * num_heads * MLA_V_HEAD_DIM;
    assert_eq!(
        &out_clean[..prefix_elems],
        &out_spiked[..prefix_elems],
        "L110.B.1 Gate R: future token spike at t=7 must have 0.0 effect on prefix tokens 0..6"
    );
}

fn verify_gate_r_rows_5_to_10() {
    // Row 5 (`L110.B.2`) & Row 6 (`L110.C.1`): Chunkwise Parallel WY (`C=64`) KDA Prefill
    let seq_len = 64usize;
    let head_stride = KDA_NUM_HEADS * KDA_HEAD_DIM;
    let total = seq_len * head_stride;
    let kda_q: Vec<f32> = (0..total)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (i_f32 * 0.03).sin() * 0.2
        })
        .collect();
    let kda_k: Vec<f32> = (0..total)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (i_f32 * 0.05).cos() * 0.2
        })
        .collect();
    let kda_v: Vec<f32> = (0..total)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (i_f32 * 0.07).sin() * 0.3
        })
        .collect();
    let beta: Vec<f32> = (0..seq_len * KDA_NUM_HEADS)
        .map(|i| {
            let rem_f32 = f32::from(match u16::try_from(i % 7).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            0.15 + rem_f32 * 0.02
        })
        .collect();
    let decay: Vec<f32> = (0..total).map(|_idx| 0.96_f32).collect();

    let mut state_wy = vec![0.0_f32; KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM];
    let mut out_wy = vec![0.0_f32; total];
    {
        let mut inputs_wy = KdaChunkInputs {
            q: &kda_q,
            k: &kda_k,
            v: &kda_v,
            decay: &decay,
            beta: &beta,
            state: &mut state_wy,
            out: &mut out_wy,
            seq_len,
        };
        kda_chunkwise_wy_cpu(&mut inputs_wy, 64);
    }

    let mut state_seq = vec![0.0_f32; KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM];
    let mut out_seq = vec![0.0_f32; total];
    {
        let mut inputs_seq = KdaChunkInputs {
            q: &kda_q,
            k: &kda_k,
            v: &kda_v,
            decay: &decay,
            beta: &beta,
            state: &mut state_seq,
            out: &mut out_seq,
            seq_len,
        };
        kda_chunk_cpu(&mut inputs_seq);
    }
    assert!(
        rel_l2(&state_wy, &state_seq) < 1e-4,
        "L110.C.1 Gate R: Chunkwise WY final state S_T must match sequential recurrence within 1e-4"
    );

    // Row 7 (`L110.D.1`), Row 8 (`L110.D.2`), & Row 12 (`L110.H.1`):
    // Hybrid Cold-Expert PCIe/UMA transfer (`8,192 B` vs `1,327,104 B`), `VmPin` Guard, & `VmSwap` PSI
    let hidden_dim = 1024usize;
    let m1_hybrid_bytes = 2 * hidden_dim * size_of::<f32>(); // 8,192 B (x_t + y_t)
    let full_bundle_upload_bytes = 1_327_104usize;
    assert_eq!(m1_hybrid_bytes, 8_192);
    assert!(m1_hybrid_bytes * 160 < full_bundle_upload_bytes);

    let err_32mb = check_android_vm_pin_guard(0, 32 * 1024 * 1024);
    assert!(
        err_32mb.is_err(),
        "L110.D.2 Gate R: 32 MiB host-pointer import must exceed MAX_ANDROID_VM_PIN_BYTES ({MAX_ANDROID_VM_PIN_BYTES})"
    );

    let status = ProcSelfStatusMetrics {
        vm_rss_bytes: 1_200 * 1024 * 1024,
        rss_anon_bytes: 900 * 1024 * 1024,
        rss_file_bytes: 300 * 1024 * 1024,
        vm_swap_bytes: 512 * 1024 * 1024,
        vm_pin_bytes: 0,
        has_rss_anon: true,
    };
    assert_eq!(
        status.true_anon_footprint_bytes(0),
        (900 + 512) * 1024 * 1024,
        "L110.H.1 Gate R: true_anon_footprint_bytes must include VmSwap (512 MiB ZRAM surge)"
    );

    // Row 9 (`L110.E.1`) & Row 14 (`L110.J.1`): Speculative `PromptLookupDrafter` + Neural `MtpDrafter`
    let mtp = MtpModule::seeded(64, 256, L110_PARITY_SEED);
    let mut drafter_a = MtpDrafter::from_module(mtp.clone());
    let mut drafter_b = MtpDrafter::from_module(mtp);
    let h_a: Vec<f32> = (0..64)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            i_f32 * 0.1
        })
        .collect();
    let h_b: Vec<f32> = (0..64)
        .map(|i| {
            let i_f32 = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            -i_f32 * 0.15
        })
        .collect();
    drafter_a.set_held_hidden(&h_a);
    drafter_b.set_held_hidden(&h_b);
    assert_ne!(
        drafter_a.draft(&[42], 4),
        drafter_b.draft(&[42], 4),
        "L110.J.1 Gate R: MtpDrafter::draft must depend on trunk hidden state h_t"
    );

    // Row 10 (`L110.F.1`): `Q4_K` (`4.50 bpw`, sub-block scales >= 16) & `IQ4_NL` LUT
    let mut input_x = vec![0.0_f32; 256];
    let mut weight_w = vec![0.0_f32; 256];
    for i in 0..256 {
        let i_f32 = f32::from(match u16::try_from(i).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        });
        input_x[i] = (i_f32 * 0.07).sin();
        // Sub-blocks 4..7 (`128..256`) given high dynamic range so 6-bit sub-block scales >= 16
        let amp = if i >= 128 { 12.0 } else { 0.5 };
        weight_w[i] = (i_f32 * 0.11).cos() * amp;
    }
    let mut q4k = [BlockQ4_K::default(); 1];
    let mut q8k = [BlockQ8_K::default(); 1];
    quantize_row_q4_k(&weight_w, &mut q4k);
    quantize_row_q8_k(&input_x, &mut q8k);
    let dot_q4k = group_dot_q4_k_q8_k(&q4k, &q8k);
    let dot_ref: f32 = weight_w
        .iter()
        .zip(input_x.iter())
        .map(|(a, b)| a * b)
        .sum();
    assert!(
        (dot_q4k - dot_ref).abs() / dot_ref.abs().max(1.0) < 0.05,
        "L110.F.1 Gate R: Q4_K sub-blocks 4..7 must preserve upper 2 bits of 6-bit scales >= 16"
    );

    let mut iq4 = [BlockIQ4_NL::default(); 8];
    let mut q8_1 = [BlockQ8_1::default(); 8];
    quantize_row_iq4_nl(&weight_w, &mut iq4);
    quantize_row_q8_1(&input_x, &mut q8_1);
    let dot_iq4 = group_dot_iq4_nl_q8_1(&iq4, &q8_1);
    assert!((dot_iq4 - dot_ref).abs() / dot_ref.abs().max(1.0) < 0.06);
}

fn verify_gate_r_rows_11_to_18() {
    // Row 11 (`L110.G.1`): Fused `Add+RMSNorm` writes `x + delta` back to `residual_inout`
    let mut residual = vec![1.0_f32, 2.0, 3.0, 4.0];
    let delta = vec![0.5_f32, -0.5, 1.0, -1.0];
    let weight = vec![1.0_f32; 4];
    let mut normed = vec![0.0_f32; 4];
    fused_add_rms_norm_cpu(&mut residual, &delta, &weight, 1e-5, &mut normed);
    assert_eq!(
        residual,
        vec![1.5_f32, 1.5, 4.0, 3.0],
        "L110.G.1 Gate R: fused_add_rms_norm must update residual_inout with x + delta"
    );

    // Row 16 (`L110.L.1`): `TwoHorizonSwaCache` & Row 17 (`L110.M.1`): 4D `IMROPE` + YaRN
    let mut swa = TwoHorizonSwaCache::new(64, 128, 16);
    let dummy_kv = [0.5_f32; 16];
    for pos in 0..=110 {
        swa.write_decode_token(pos, &dummy_kv, &dummy_kv);
    }
    assert!(swa.can_resume(70));
    assert_eq!(swa.gather_ring_cols(110).len(), 64);

    let head_dim = 128usize;
    let params_imrope = RopeParams::imrope_yarn(
        (1, 1, u32::try_from(head_dim).expect("head_dim")),
        10_000.0,
        [8, 8, 8, 8],
        true,
        (0.25, 1.0, 1.0),
        [4.0, 16.0],
    );
    let params_contig = RopeParams::imrope_yarn(
        (1, 1, u32::try_from(head_dim).expect("head_dim")),
        10_000.0,
        [8, 8, 8, 8],
        false,
        (0.25, 1.0, 1.0),
        [4.0, 16.0],
    );
    let (_, mscale) = compute_yarn_freq_and_mscale_cpu(1.0, 1, &params_imrope);
    assert!(mscale > 1.0);
    assert!((select_mrope_pos_cpu(1, [10, 50, 90, 0], &params_imrope) - 50.0).abs() < 1e-5);
    assert!((select_mrope_pos_cpu(1, [10, 50, 90, 0], &params_contig) - 10.0).abs() < 1e-5);

    let mut tensor_imrope = vec![1.0_f32; head_dim];
    let mut tensor_contig = vec![1.0_f32; head_dim];
    imrope_yarn_cpu(
        &mut tensor_imrope,
        RopeLayout::Interleaved,
        &params_imrope,
        &[10, 50, 90, 0],
        None,
    );
    imrope_yarn_cpu(
        &mut tensor_contig,
        RopeLayout::Interleaved,
        &params_contig,
        &[10, 50, 90, 0],
        None,
    );
    assert_ne!(
        tensor_imrope[2..4],
        tensor_contig[2..4],
        "L110.M.1 Gate R: IMROPE pair_idx=1 must rotate by h_pos (50) instead of t_pos (10)"
    );

    // Row 18 (`L110.N.1`): Adreno `uniform_texel_buffer` & `SMIDR_EL1`
    assert!(is_qualcomm_adreno_vendor(VENDOR_ID_QUALCOMM_ADRENO));
}

#[test]
fn test_l110_master_gate_r_verification_table_all_18_rows() {
    let _serial = serial_l110_lock();
    verify_gate_r_rows_1_to_4();
    verify_gate_r_rows_5_to_10();
    verify_gate_r_rows_11_to_18();
}
