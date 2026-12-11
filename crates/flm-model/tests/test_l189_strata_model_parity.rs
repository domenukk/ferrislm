// verification-level: V5
//! Comprehensive hermetic and GPU-parity integration tests for `L189.A`:
//! `qwen4exp` / `strata` Latent Sparse MoE packs (`Edge0-145B` & `Edge0-120B`, `Q3_K`/`IQ4_NL` +
//! `scales/l*.f32` & `NVFP4` + 16 B tails, 4-stream Hyper-Connections, Gated `DeltaNet`, QSA indexed
//! attention + DSA Lightning Indexer `r=4`, 3-gram `ple-fp8` / `nvfp4x16`, `ResidentFast` vs
//! `LowRamStream` parity, Vulkan GPU shader parity, fail-loud validation, chat template, and
//! `flm-common` `StrataFitPlan`).

#![cfg(not(target_arch = "wasm32"))]

use std::{path::Path, sync::Arc};

use flm_common::{
    WeightScheme,
    memory_budget::{
        FitStatus, GIB_BYTES, MIB_BYTES, ResolvedStrataResidency, StrataDuChoice, StrataFitPlan,
        StrataPackSizing, StrataResidencyMode,
    },
    policy::{DeviceProfile, MemoryArchitecture, MemoryPressure, MemoryProfile},
};
use flm_model::strata::{
    BatchedGemvShape, GemvShape, PLE_TOKEN_NULL, StrataChatMessage, StrataExpertFormat,
    StrataGpuAccel, StrataGpuPolicy, StrataPleConfig, StrataReasoningEffort,
    SyntheticStrataOptions, compute_ngram_rows, format_strata_chat_prompt,
    session::{
        StrataEngine, StrataGenerateRequest, StrataLoadOptions, StrataSamplingParams,
        parse_strata_tool_calls,
    },
    write_synthetic_strata_pack,
};
use flm_quant::{
    convert::f32_to_bf16_bits,
    strata::{
        dequant_bf16_row_le, dequant_nvfp4_row, dequant_q8_0_row_raw, quantize_nvfp4_row,
        quantize_q8_0_row_raw,
    },
};

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(
            x.is_finite() && y.is_finite(),
            "non-finite value: {x} vs {y}"
        );
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    (num / (den + 1e-30)).sqrt()
}

fn idx_f32(val: usize) -> f32 {
    match u16::try_from(val) {
        Ok(v) => f32::from(v),
        Err(err) => {
            assert_eq!(val, 0, "test index {val} exceeds u16::MAX: {err}");
            0.0
        }
    }
}

fn synthetic_desktop_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 64 * GIB_BYTES,
            available_budget_bytes: 48 * GIB_BYTES,
            device_local_budget_bytes: 4 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Discrete,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

fn synthetic_mobile_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 12 * GIB_BYTES,
            available_budget_bytes: 7 * GIB_BYTES,
            device_local_budget_bytes: 7 * GIB_BYTES,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    }
}

#[test]
fn q3k_resident_vs_lowram_exact_parity_and_lightning_indexer_long_seq() {
    let tmp = tempfile::tempdir().expect("tempdir");
    write_synthetic_strata_pack(
        tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: 0x145B_0001,
            nvfp4_ple: false,
        },
    )
    .expect("write synthetic Q3_K strata pack");
    assert!(StrataEngine::is_strata_pack_dir(tmp.path()));

    // 1. Same D/U format (Q8): ResidentFast (mmap) and LowRamStream (double-buffered pread + DontNeed)
    //    MUST be bit-for-bit identical across prefill, Lightning Indexer block pooling (pos >= 12 > top_k+r-1=11),
    //    and autoregressive decode!
    let eng_res = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q8,
            max_context_len: 512,
            memory_budget_bytes: None,
            device_profile: Some(synthetic_desktop_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        },
    )
    .expect("load Q3_K ResidentFast");
    assert_eq!(
        eng_res.fit_plan().residency,
        ResolvedStrataResidency::ResidentFast
    );
    assert!(!eng_res.fit_plan().use_q4_latent_dense);

    let eng_low_q8 = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q8,
            max_context_len: 512,
            memory_budget_bytes: Some(512 * MIB_BYTES),
            device_profile: Some(synthetic_mobile_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        },
    )
    .expect("load Q3_K LowRamStream (Q8)");
    assert_eq!(
        eng_low_q8.fit_plan().residency,
        ResolvedStrataResidency::LowRamStream
    );

    // 15 tokens exercises:
    // - 3 complete `r=4` Lightning Indexer blocks (0..4, 4..8, 8..12) + 3-cell incomplete tail (12..15)
    // - sparse top-k selection (`n_kv=15 > idx_top_k + r - 1 = 11`) with `+1e9` tail preservation
    // - full `NG_HIST=9` dilated PLE conv history window (taps at t-9, t-6, t-3, t)
    // - 36-style GDN recurrent state carry across 3 GDN layers
    let prompt: Vec<u32> = (0u32..15).map(|i| i * 7 + 33).collect();
    let req = StrataGenerateRequest {
        max_new_tokens: 6,
        sampling: StrataSamplingParams::greedy(),
        starts_in_thinking: false,
        collect_stage_profile: true,
    };

    let mut s_res = eng_res.new_session().expect("session res");
    let mut s_low = eng_low_q8.new_session().expect("session low");
    let l_res = s_res.prefill(&prompt).expect("prefill res").to_vec();
    let l_low = s_low.prefill(&prompt).expect("prefill low").to_vec();
    assert_eq!(
        l_res, l_low,
        "ResidentFast and LowRamStream must be 100% bit-identical with matching D/U format"
    );

    // Verify layer-major prefill matches step-by-step single-token decode bit-for-bit!
    let mut s_step = eng_res.new_session().expect("session step");
    let mut last_step_logits = Vec::new();
    for &tok in &prompt {
        last_step_logits = s_step.decode_step(tok).expect("decode_step").to_vec();
    }
    assert_eq!(
        l_res, last_step_logits,
        "layer-major prefill must match single-token decode bit-for-bit"
    );

    // Verify full autoregressive generation token parity!
    s_res.reset();
    s_low.reset();
    let out_res = s_res
        .generate_tokens(&prompt, &req, |_, _| true)
        .expect("gen res");
    let out_low = s_low
        .generate_tokens(&prompt, &req, |_, _| true)
        .expect("gen low");
    assert_eq!(out_res.token_ids, out_low.token_ids);
    assert_eq!(out_res.stop_reason, out_low.stop_reason);
    assert_ne!(out_res.token_ids, Vec::<u32>::new());

    // 2. LowRamStream with Auto D/U automatically picks `latent_dense_q4.bin` and stays close to Q8!
    let eng_low_auto = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Auto,
            max_context_len: 512,
            memory_budget_bytes: Some(512 * MIB_BYTES),
            device_profile: Some(synthetic_mobile_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        },
    )
    .expect("load Q3_K LowRamStream (Auto -> Q4)");
    assert!(eng_low_auto.fit_plan().use_q4_latent_dense);
    let mut s_q4 = eng_low_auto.new_session().expect("session q4");
    let l_q4 = s_q4.prefill(&prompt).expect("prefill q4").to_vec();
    let q4_diff = rel_l2(&l_q4, &l_res);
    assert!(
        q4_diff < 0.08,
        "Q4_0 vs Q8_0 D/U logits rel_l2={q4_diff} unexpectedly high"
    );
}

#[test]
fn nvfp4_experts_and_nvfp4x16_ple_resident_vs_lowram_exact_parity() {
    let tmp = tempfile::tempdir().expect("tempdir");
    write_synthetic_strata_pack(
        tmp.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Nvfp4,
            seed: 0x145B_F004,
            nvfp4_ple: true,
        },
    )
    .expect("write synthetic NVFP4 strata pack");

    let eng_res = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::ResidentFast,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 512,
            memory_budget_bytes: None,
            device_profile: Some(synthetic_desktop_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        },
    )
    .expect("load NVFP4 ResidentFast");
    assert_eq!(eng_res.expert_format(), StrataExpertFormat::Nvfp4);

    let eng_low = StrataEngine::load(
        tmp.path(),
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Auto,
            max_context_len: 512,
            memory_budget_bytes: Some(512 * MIB_BYTES),
            device_profile: Some(synthetic_mobile_profile()),
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        },
    )
    .expect("load NVFP4 LowRamStream");

    let prompt = vec![40u32, 41, 42, 43, 44, 45];
    let mut s1 = eng_res.new_session().expect("s1");
    let mut s2 = eng_low.new_session().expect("s2");
    let o1 = s1
        .generate_tokens(
            &prompt,
            &StrataGenerateRequest {
                max_new_tokens: 4,
                sampling: StrataSamplingParams::qwen_default(42),
                starts_in_thinking: false,
                collect_stage_profile: false,
            },
            |_, _| true,
        )
        .expect("gen1");
    let o2 = s2
        .generate_tokens(
            &prompt,
            &StrataGenerateRequest {
                max_new_tokens: 4,
                sampling: StrataSamplingParams::qwen_default(42),
                starts_in_thinking: false,
                collect_stage_profile: false,
            },
            |_, _| true,
        )
        .expect("gen2");
    assert_eq!(o1.token_ids, o2.token_ids);
}

#[test]
fn ple_ngram_hash_enforces_xor_prime_modulo_and_forward_eos_cut() {
    let cfg = StrataPleConfig {
        layers: vec![1],
        ngram_size: 3,
        heads_per_ngram: 8,
        total_heads: 16,
        head_dim: 160,
        conv_kernel: 4,
        hist_rows: 9,
        eos_token_id: 248_044,
        image_token_id: 248_056,
        layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        head_vocab_sizes: vec![
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069,
            20_000_077, 20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159,
            20_000_161, 20_000_171,
        ],
        head_offsets: vec![
            0,
            20_000_003,
            40_000_026,
            60_000_059,
            80_000_106,
            100_000_165,
            120_000_228,
            140_000_297,
            160_000_374,
            180_000_455,
            200_000_548,
            220_000_655,
            240_000_802,
            260_000_955,
            280_001_114,
            300_001_275,
        ],
    };

    // 1. EOS at t_{-1} must cut t_{-2} too: `[999, EOS]` == `[PLE_TOKEN_NULL, PLE_TOKEN_NULL]`.
    let mut rows_after_eos = [0u32; 16];
    let mut rows_fresh = [0u32; 16];
    compute_ngram_rows(1234, &[999, 248_044], &cfg, &mut rows_after_eos);
    compute_ngram_rows(
        1234,
        &[PLE_TOKEN_NULL, PLE_TOKEN_NULL],
        &cfg,
        &mut rows_fresh,
    );
    assert_eq!(
        rows_after_eos, rows_fresh,
        "EOS at t-1 must cut all older history"
    );

    // 2. Token ID 0 is a real token, NOT null!
    let mut rows_zero = [0u32; 16];
    compute_ngram_rows(1234, &[0, 0], &cfg, &mut rows_zero);
    assert_ne!(
        rows_zero, rows_fresh,
        "token_id 0 must not trigger TOKEN_NULL cut"
    );

    // 3. Token's OWN EOS does not cut its predecessors!
    let mut eos_with_ctx = [0u32; 16];
    let mut eos_no_ctx = [0u32; 16];
    compute_ngram_rows(248_044, &[10, 20], &cfg, &mut eos_with_ctx);
    compute_ngram_rows(
        248_044,
        &[PLE_TOKEN_NULL, PLE_TOKEN_NULL],
        &cfg,
        &mut eos_no_ctx,
    );
    assert_ne!(
        eos_with_ctx, eos_no_ctx,
        "current token EOS must retain predecessor history"
    );

    // 4. Verify exact manual XOR formula for `[t-2=7, t-1=13, t=19]`.
    let mut got = [0u32; 16];
    compute_ngram_rows(19, &[7, 13], &cfg, &mut got);
    let bi =
        19u64.wrapping_mul(cfg.layer_multipliers[0]) ^ 13u64.wrapping_mul(cfg.layer_multipliers[1]);
    let tri = bi ^ 7u64.wrapping_mul(cfg.layer_multipliers[2]);
    assert_eq!(
        u64::from(got[0]),
        bi % cfg.head_vocab_sizes[0] + cfg.head_offsets[0]
    );
    assert_eq!(
        u64::from(got[8]),
        tri % cfg.head_vocab_sizes[8] + cfg.head_offsets[8]
    );
    assert_eq!(
        u64::from(got[15]),
        tri % cfg.head_vocab_sizes[15] + cfg.head_offsets[15]
    );
}

#[test]
fn fail_loud_on_corrupt_truncated_and_inconsistent_strata_packs() {
    // A. Bad GGUF magic
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_strata_pack(
            tmp.path(),
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 1,
                nvfp4_ple: false,
            },
        )
        .expect("fixture");
        let skel = tmp.path().join("model-skeleton.gguf");
        let mut b = std::fs::read(&skel).expect("read");
        b[0..4].copy_from_slice(b"BAD!");
        std::fs::write(&skel, b).expect("write");
        let err = StrataEngine::load(tmp.path(), StrataLoadOptions::default()).unwrap_err();
        assert!(err.to_string().contains("magic"), "unexpected err: {err}");
    }

    // B. Missing `scales/l0.f32` on Q3_K pack
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_strata_pack(
            tmp.path(),
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 2,
                nvfp4_ple: false,
            },
        )
        .expect("fixture");
        std::fs::remove_file(tmp.path().join("scales/l0.f32")).expect("rm");
        let err = StrataEngine::load(tmp.path(), StrataLoadOptions::default()).unwrap_err();
        assert!(err.to_string().contains("scales"), "unexpected err: {err}");
    }

    // C. Truncated `experts.bin`
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_strata_pack(
            tmp.path(),
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Nvfp4,
                seed: 3,
                nvfp4_ple: false,
            },
        )
        .expect("fixture");
        let exp = tmp.path().join("experts.bin");
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&exp)
            .expect("open");
        f.set_len(128).expect("truncate");
        drop(f);
        let err = StrataEngine::load(tmp.path(), StrataLoadOptions::default()).unwrap_err();
        assert!(
            err.to_string().contains("experts.bin"),
            "unexpected err: {err}"
        );
    }

    // D. Missing both `latent_dense_q8.bin` and `latent_dense_q4.bin`
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_strata_pack(
            tmp.path(),
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 4,
                nvfp4_ple: false,
            },
        )
        .expect("fixture");
        std::fs::remove_file(tmp.path().join("latent_dense_q8.bin")).expect("rm q8");
        std::fs::remove_file(tmp.path().join("latent_dense_q4.bin")).expect("rm q4");
        let err = StrataEngine::load(tmp.path(), StrataLoadOptions::default()).unwrap_err();
        assert!(
            err.to_string().contains("latent_dense"),
            "unexpected err: {err}"
        );
    }

    // E. Impossible 1 MiB budget fails loudly with DoesNotFit
    {
        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_strata_pack(
            tmp.path(),
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 5,
                nvfp4_ple: false,
            },
        )
        .expect("fixture");
        let err = StrataEngine::load(
            tmp.path(),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::LowRamStream,
                memory_budget_bytes: Some(MIB_BYTES),
                ..StrataLoadOptions::default()
            },
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("does not fit"),
            "unexpected err: {err}"
        );
    }
}

#[test]
fn chat_template_thinking_modes_tool_calls_and_fit_plan() {
    let msgs = vec![StrataChatMessage::user("Hello!")];
    let no_think =
        format_strata_chat_prompt(&msgs, false, StrataReasoningEffort::XHigh, true).expect("fmt");
    assert_eq!(
        no_think,
        "<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    let with_think =
        format_strata_chat_prompt(&msgs, true, StrataReasoningEffort::XHigh, true).expect("fmt");
    assert!(with_think.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."));
    assert!(with_think.ends_with("<|im_start|>assistant\n<think>\n"));

    let calls = parse_strata_tool_calls(
        "Let me check.\n\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=lines>\n1..50\n</parameter>\n</function>\n</tool_call>",
    );
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "read_file");
    assert_eq!(
        calls[0].arguments,
        vec![
            ("path".to_owned(), "src/main.rs".to_owned()),
            ("lines".to_owned(), "1..50".to_owned()),
        ]
    );

    // Verify 120B Q3_K FitPlan on 8 GB mobile phone fits cleanly in LowRamStream!
    let sizing_120b = StrataPackSizing {
        skeleton_bytes: 5_991_569_248,
        max_layer_skeleton_bytes: 161_982_336,
        lm_head_bytes: 675_430_400,
        latent_dense_q8_bytes: 2_673_868_800,
        latent_dense_q4_bytes: 1_415_577_600,
        experts_bytes: 28_626_124_800,
        max_expert_blob_bytes: 1_164_800,
        ple_table_bytes: 51_200_246_112,
        num_layers: 48,
        num_gdn_layers: 36,
        num_qsa_layers: 12,
        hidden_dim: 2560,
        latent_dim: 1280,
        num_groups: 8,
        top_k: 10,
        hc_count: 4,
        ssm_state_size: 128,
        ssm_v_heads: 48,
        ssm_conv_channels: 10240,
        ssm_d_conv: 4,
        qsa_kv_heads: 2,
        qsa_head_dim: 256,
        idx_key_dim: 128,
        idx_block: 4,
        ple_hist_rows: 9,
    };
    let plan = StrataFitPlan::solve(
        &synthetic_mobile_profile(),
        &sizing_120b,
        4096,
        StrataResidencyMode::Auto,
        StrataDuChoice::Auto,
        None,
    );
    assert_eq!(plan.status, FitStatus::Fits);
    assert_eq!(plan.residency, ResolvedStrataResidency::LowRamStream);
    assert!(plan.use_q4_latent_dense);
    assert!(plan.estimated_rss_anon_bytes < 1_024 * MIB_BYTES);
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_gpu_strata_shaders_and_lm_head_match_cpu_reference() {
    let require_gpu = std::env::var("FLM_REQUIRE_GPU").is_ok_and(|v| v == "1");
    let devices: Vec<Arc<dyn gpu_compute::device::ComputeDevice>> =
        match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => {
                let dev: Arc<dyn gpu_compute::device::ComputeDevice> = Arc::new(ctx);
                vec![dev]
            }
            Err(err) => {
                assert!(
                    !require_gpu,
                    "FLM_REQUIRE_GPU=1 set but Vulkan Context::new failed: {err}"
                );
                return;
            }
        };

    for dev in devices {
        let tag = dev.name().to_owned();
        let accel = StrataGpuAccel::new(Arc::clone(&dev), StrataGpuPolicy::Auto, 0, None)
            .expect("compile strata GPU shaders");

        // 1. `strata_bf16_gemv.tmpl.wgsl` batched parity (batch=3, out=29, in=128, scale=0.25).
        let (batch, out_dim, in_dim, scale) = (3usize, 29usize, 128usize, 0.25f32);
        let inputs: Vec<f32> = (0..batch * in_dim)
            .map(|i| (idx_f32(i) * 0.13).sin() * 0.9)
            .collect();
        let mut w_raw = Vec::with_capacity(out_dim * in_dim * 2);
        let mut w_f32 = vec![0.0f32; out_dim * in_dim];
        for row in 0..out_dim {
            let mut row_b = Vec::with_capacity(in_dim * 2);
            for col in 0..in_dim {
                let val = (idx_f32(row * 19 + col) * 0.07).cos() * 0.5;
                row_b.extend_from_slice(&f32_to_bf16_bits(val).to_le_bytes());
            }
            dequant_bf16_row_le(&row_b, &mut w_f32[row * in_dim..(row + 1) * in_dim]);
            w_raw.extend_from_slice(&row_b);
        }
        let mut want_bf = vec![0.0f32; batch * out_dim];
        for bi in 0..batch {
            for row in 0..out_dim {
                let dot: f32 = inputs[bi * in_dim..(bi + 1) * in_dim]
                    .iter()
                    .zip(&w_f32[row * in_dim..(row + 1) * in_dim])
                    .map(|(a, w)| a * w)
                    .sum();
                want_bf[bi * out_dim + row] = dot * scale;
            }
        }
        let got_bf = accel
            .run_bf16_gemv(
                &w_raw,
                &inputs,
                BatchedGemvShape {
                    batch,
                    out_features: out_dim,
                    in_features: in_dim,
                },
                scale,
            )
            .expect("run_bf16_gemv");
        let err_bf = rel_l2(&got_bf, &want_bf);
        assert!(err_bf < 1e-5, "[{tag}] strata_bf16_gemv rel_l2={err_bf}");

        // 2. `strata_nvfp4_gemv.tmpl.wgsl` batched parity (batch=2, out=17, in=128, s=0.375).
        let (nb, nn, nk, gs) = (2usize, 17usize, 128usize, 0.375f32);
        let nx = &inputs[..nb * nk];
        let mut nv_raw = Vec::new();
        let mut want_nv = vec![0.0f32; nb * nn];
        for row in 0..nn {
            let src: Vec<f32> = (0..nk)
                .map(|col| (idx_f32(row * 23 + col) * 0.11).sin() * 2.0)
                .collect();
            let (rb, _) = quantize_nvfp4_row(&src);
            let mut deq = vec![0.0f32; nk];
            dequant_nvfp4_row(&rb, 1.0, &mut deq).expect("deq nvfp4");
            for bi in 0..nb {
                let dot: f32 = nx[bi * nk..(bi + 1) * nk]
                    .iter()
                    .zip(&deq)
                    .map(|(a, w)| a * w)
                    .sum();
                want_nv[bi * nn + row] = dot * gs;
            }
            nv_raw.extend_from_slice(&rb);
        }
        let got_nv = accel
            .run_nvfp4_gemv(
                &nv_raw,
                nx,
                BatchedGemvShape {
                    batch: nb,
                    out_features: nn,
                    in_features: nk,
                },
                gs,
            )
            .expect("run_nvfp4_gemv");
        let err_nv = rel_l2(&got_nv, &want_nv);
        assert!(err_nv < 1e-5, "[{tag}] strata_nvfp4_gemv rel_l2={err_nv}");

        // 3. `qmv_q8_0` parity + end-to-end `StrataEngine` with `ForceLmHead` on GPU!
        let mut q8_raw = Vec::new();
        let mut want_q8 = vec![0.0f32; nn];
        for (row, dst) in want_q8.iter_mut().enumerate() {
            let src: Vec<f32> = (0..nk)
                .map(|col| (idx_f32(row * 11 + col) * 0.05).cos() * 0.6)
                .collect();
            let rb = quantize_q8_0_row_raw(&src);
            let mut deq = vec![0.0f32; nk];
            dequant_q8_0_row_raw(&rb, &mut deq);
            *dst = nx[..nk].iter().zip(&deq).map(|(a, w)| a * w).sum();
            q8_raw.extend_from_slice(&rb);
        }
        let got_q8 = accel
            .run_kquant_gemv(
                WeightScheme::Affine8 { group: 32 },
                &q8_raw,
                &nx[..nk],
                GemvShape {
                    out_features: nn,
                    in_features: nk,
                },
            )
            .expect("qmv_q8_0");
        assert!(
            rel_l2(&got_q8, &want_q8) < 1e-5,
            "[{tag}] qmv_q8_0 mismatch"
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        write_synthetic_strata_pack(
            tmp.path(),
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 77,
                nvfp4_ple: false,
            },
        )
        .expect("fixture");
        let gpu_engine = StrataEngine::load(
            tmp.path(),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::ResidentFast,
                device_profile: Some(synthetic_desktop_profile()),
                gpu_device: Some(Arc::clone(&dev)),
                gpu_policy: StrataGpuPolicy::ForceLmHead,
                ..StrataLoadOptions::default()
            },
        )
        .expect("load gpu engine");
        assert!(gpu_engine.model().gpu().expect("gpu").has_gpu_lm_head());
        let cpu_engine = StrataEngine::load(
            tmp.path(),
            StrataLoadOptions {
                residency_mode: StrataResidencyMode::ResidentFast,
                device_profile: Some(synthetic_desktop_profile()),
                gpu_policy: StrataGpuPolicy::Disabled,
                ..StrataLoadOptions::default()
            },
        )
        .expect("load cpu engine");
        let prompt = vec![35u32, 36, 37, 38, 39];
        let lg = gpu_engine
            .new_session()
            .expect("sg")
            .prefill(&prompt)
            .expect("pg")
            .to_vec();
        let lc = cpu_engine
            .new_session()
            .expect("sc")
            .prefill(&prompt)
            .expect("pc")
            .to_vec();
        let lm_err = rel_l2(&lg, &lc);
        // GPU `qmv_q8_0` dots unquantized `f32` `x` against `Q8_0` weights (`rel_l2 < 1e-5` above),
        // while CPU `vec_dot_q8_0_q8_1` applies `BlockQ8_1` activation rounding (~0.5% L2, same argmax).
        assert!(
            lm_err < 1e-2,
            "[{tag}] GPU vs CPU Q8_0 LM head rel_l2={lm_err}"
        );
        assert_eq!(
            flm_model::strata::session::argmax_tie_lowest(&lg),
            flm_model::strata::session::argmax_tie_lowest(&lc),
            "[{tag}] GPU and CPU LM head greedy argmax must match"
        );
    }
}

#[test]
fn live_edge0_145b_smoke_gated_by_env() {
    if std::env::var("FLM_TEST_EDGE0_145B").as_deref() != Ok("1")
        && std::env::var("FLM_TEST_REAL_WEIGHTS_145B").as_deref() != Ok("1")
    {
        return;
    }
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-145b");
    assert!(
        model_dir.is_dir(),
        "expected live checkpoint at {}",
        model_dir.display()
    );
    let eng = StrataEngine::load(
        &model_dir,
        StrataLoadOptions {
            residency_mode: StrataResidencyMode::LowRamStream,
            du_choice: StrataDuChoice::Q4,
            max_context_len: 1024,
            memory_budget_bytes: Some(8_192 * MIB_BYTES),
            ..StrataLoadOptions::default()
        },
    )
    .expect("load live Edge0-145B in LowRamStream");
    let mut sess = eng.new_session().expect("session");
    let out = sess
        .generate_chat(
            &[StrataChatMessage::user(
                "What is the capital of France? Answer in one sentence.",
            )],
            false,
            StrataReasoningEffort::Medium,
            StrataGenerateRequest {
                max_new_tokens: 24,
                sampling: StrataSamplingParams::greedy(),
                starts_in_thinking: false,
                collect_stage_profile: false,
            },
            |_, _| true,
        )
        .expect("generate_chat");
    assert!(
        out.content_text.contains("Paris"),
        "expected 'Paris' in output, got: {:?}",
        out.content_text
    );
    assert!(
        out.peak_memory.vm_rss_bytes <= 3_584 * MIB_BYTES,
        "peak VmRSS {} B exceeded 3.5 GiB mobile streaming ceiling",
        out.peak_memory.vm_rss_bytes
    );
    assert_eq!(out.peak_memory.vm_swap_bytes, 0, "VmSwap must remain 0");
}
