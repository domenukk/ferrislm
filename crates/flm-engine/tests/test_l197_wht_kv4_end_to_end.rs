// verification-level: V5
//! End-to-end integration tests for `Track L197.B-2` (`KvPrecision::WhtKv4` /
//! `GqaKvPrecision::WhtKv4`, `SparseKvPolicy`, and `run_kv_cache_benchmark`).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use flm_common::{
    AttentionKind, CfgIdx, DeviceProfile, Error, KvPrecision, LayerIdx, LayerPlan, MlpKind, Result,
    RopeStyle, SessionShape,
    memory_budget::{FitPlan, FitTarget},
    plan::compute_kv_budget_bytes,
    policy::plan_with_config,
};
use flm_engine::{
    ContextShiftError, DecodeStateMachine, SessionState,
    decode::replay::{
        dispatches_recorded_last_step, is_decode_replay_enabled, reset_decode_replay_cache,
        reset_decode_replay_invalidations_total, set_decode_replay_enabled, submissions_last_step,
    },
    decode_step,
    eval::kv_cache_bench::{
        KvCacheBenchConfig, format_kv_cache_bench_markdown, run_kv_cache_benchmark,
    },
    shift_session_context_window,
};
use flm_model::{
    ModelConfig,
    arch::ArchRegistry,
    load_model_from_dir,
    model::{
        AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
        LayerState, MlpModule, Model,
    },
    modules::{
        DenseMlp, GqaAttention, GqaConfig, GqaProjections, QuantLinear, RmsNorm,
        gqa::cache::{
            GqaKvPrecision, try_pack_kv_slice_words, try_unpack_kv_slice_words,
            unpack_kv_slice_words,
        },
        mla::IndexerKvCache,
    },
};
use flm_ops::device::cpu::CpuDevice;
use flm_testkit::{
    LlamaVariant, SmokeArchFamily, SmokeCheckpointSpec, TinyLlamaSpec, TinyModelSpec, rel_l2,
};
use gpu_compute::ComputeDevice;
use tempfile::TempDir;

const TEST_SEED_MLA: u64 = 0x197B_2026_0002;
const PROMPT_TOKENS: [u32; 4] = [2, 7, 13, 29];
const DECODE_TOKENS: [u32; 4] = [41, 53, 67, 79];
const MAX_WHT_VS_F32_REL_L2: f64 = 0.25;
const MIN_KL_RATIO_Q4_OVER_WHT_DC: f64 = 4.0;

fn policy_with_precision(
    model: &Model,
    max_context_tokens: usize,
    precision: KvPrecision,
) -> Result<flm_common::ExecutionPolicy> {
    let profile = DeviceProfile {
        memory: flm_common::MemoryProfile {
            total_ram_bytes: 16 * 1024 * 1024 * 1024,
            available_budget_bytes: 8 * 1024 * 1024 * 1024,
            device_local_budget_bytes: 8 * 1024 * 1024 * 1024,
            ..flm_common::MemoryProfile::default()
        },
        ..DeviceProfile::default()
    };
    let shape = SessionShape {
        max_context_tokens,
        batch_size: 1,
        active_sessions: 1,
        expected_query_count: 1,
    };
    let mut policy = plan_with_config(
        &profile,
        model.spec(),
        &shape,
        &flm_common::MemoryConfig::default(),
    )
    .map_err(|err| Error::Config(err.to_string()))?;
    policy.quant.kv = precision;
    Ok(policy)
}

fn write_bounded_nonzero_checkpoint(
    dir: &std::path::Path,
    config_json: &str,
    tensors: &[flm_testkit::SyntheticTensor],
    seed: u64,
) -> Result<()> {
    use std::io::Write as _;

    std::fs::write(dir.join("config.json"), config_json)
        .map_err(|err| Error::Compute(format!("write config.json: {err}")))?;
    let mut header_entries = Vec::with_capacity(tensors.len());
    let mut raw_data = Vec::new();
    let mut state = seed;
    let next_u64 = |st: &mut u64| -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let next_weight = |st: &mut u64| -> f32 {
        // Top 24 bits of the word, split into parts that each convert to `f32` losslessly.
        let [_, _, _, _, _, low, mid, high] = next_u64(st).to_le_bytes();
        let top24 = f32::from(u16::from_le_bytes([low, mid])) + f32::from(high) * 65_536.0;
        let u = top24 / 16_777_216.0;
        (u - 0.5) * 0.22
    };
    for t in tensors {
        let count: usize = t.shape.iter().copied().product();
        let is_norm = t.name.contains("norm") && t.shape.len() == 1;
        let is_scale = t.name.ends_with(".scales");
        let is_bias = t.name.ends_with(".biases");
        let start = raw_data.len();
        let dtype_str = match t.dtype {
            flm_common::DType::F32 => {
                for _ in 0..count {
                    let v = if is_norm {
                        1.0_f32
                    } else {
                        next_weight(&mut state)
                    };
                    raw_data.extend_from_slice(&v.to_le_bytes());
                }
                "F32"
            }
            flm_common::DType::BF16 => {
                for _ in 0..count {
                    let v = if is_norm {
                        1.0_f32
                    } else if is_scale {
                        0.02_f32
                    } else if is_bias {
                        -0.14_f32
                    } else {
                        next_weight(&mut state)
                    };
                    raw_data.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                }
                "BF16"
            }
            flm_common::DType::U32 => {
                for _ in 0..count {
                    let [b0, b1, b2, b3, ..] = next_u64(&mut state).to_le_bytes();
                    let w = u32::from_le_bytes([b0, b1, b2, b3]);
                    raw_data.extend_from_slice(&w.to_le_bytes());
                }
                "U32"
            }
            other => {
                return Err(Error::Config(format!(
                    "unexpected synthetic tensor dtype {other:?} for {}",
                    t.name
                )));
            }
        };
        let end = raw_data.len();
        let shape_str = t
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{}\":{{\"dtype\":\"{dtype_str}\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}",
            t.name
        ));
    }
    let header = format!("{{{}}}", header_entries.join(","));
    let header_bytes = header.as_bytes();
    let header_len = u64::try_from(header_bytes.len())
        .map_err(|err| Error::InvalidShape(format!("safetensors header overflow: {err}")))?;
    let mut file = std::fs::File::create(dir.join("model.safetensors"))
        .map_err(|err| Error::Compute(format!("create model.safetensors: {err}")))?;
    file.write_all(&header_len.to_le_bytes())
        .map_err(|err| Error::Compute(format!("write header len: {err}")))?;
    file.write_all(header_bytes)
        .map_err(|err| Error::Compute(format!("write header: {err}")))?;
    file.write_all(&raw_data)
        .map_err(|err| Error::Compute(format!("write tensor bytes: {err}")))?;
    Ok(())
}

fn build_gqa_head64_checkpoint() -> Result<TempDir> {
    let dir = TempDir::new().map_err(|err| Error::Compute(format!("tempdir gqa: {err}")))?;
    let mut spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.num_layers = 2;
    spec.hidden_size = 128;
    spec.intermediate_size = 256;
    spec.vocab_size = 256;
    let cfg_json = spec
        .config_json_string()
        .replace("\"head_dim\": 32", "\"head_dim\": 64");
    let tensors: Vec<flm_testkit::SyntheticTensor> = spec
        .build_tensors()
        .into_iter()
        .map(|mut t| {
            if t.name.ends_with(".q_proj.weight")
                || t.name.ends_with(".k_proj.weight")
                || t.name.ends_with(".v_proj.weight")
                || t.name.ends_with(".o_proj.weight")
            {
                t.shape = vec![128, 128];
            }
            t
        })
        .collect();
    write_bounded_nonzero_checkpoint(dir.path(), &cfg_json, &tensors, 0x197B_2026_0001)?;
    Ok(dir)
}

fn build_mla_bailing_checkpoint() -> Result<TempDir> {
    let dir = TempDir::new().map_err(|err| Error::Compute(format!("tempdir mla: {err}")))?;
    let mut smoke = SmokeCheckpointSpec::new(SmokeArchFamily::Bailing).with_seed(TEST_SEED_MLA);
    smoke.num_layers = 2;
    smoke.hidden_size = 128;
    smoke.intermediate_size = 256;
    smoke.vocab_size = 256;
    let cfg_json = smoke.config_json_string();
    let tensors = smoke.build_tensors();
    write_bounded_nonzero_checkpoint(dir.path(), &cfg_json, &tensors, TEST_SEED_MLA)?;
    Ok(dir)
}

fn run_prefill_and_decode(
    model: &Model,
    policy: &flm_common::ExecutionPolicy,
    force_cpu: bool,
) -> Result<(SessionState, Vec<f32>)> {
    let mut state = SessionState::for_model_with_policy(model, policy);
    state.force_cpu = force_cpu;
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    DecodeStateMachine::prefill(model, &PROMPT_TOKENS, &mut state, &mut logits)?;
    assert!(
        logits.iter().all(|v| v.is_finite()),
        "prefill logits must be finite (precision={:?}, force_cpu={force_cpu})",
        policy.quant.kv
    );
    for &tok in &DECODE_TOKENS {
        decode_step(model, tok, &mut state, &mut logits)?;
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "decode logits must be finite (precision={:?}, force_cpu={force_cpu}, tok={tok})",
            policy.quant.kv
        );
    }
    Ok((state, logits))
}

fn available_test_devices() -> Vec<(&'static str, Arc<dyn ComputeDevice>)> {
    let mut devs: Vec<(&'static str, Arc<dyn ComputeDevice>)> =
        vec![("cpu", Arc::new(CpuDevice::new()))];
    match gpu_compute::vulkan::Context::new() {
        Ok(vk) => devs.push(("vulkan", Arc::new(vk))),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan unavailable; running L197 E2E on CpuDevice only");
        }
    }
    devs
}

#[test]
fn test_gqa_wht_kv4_budget_parity_decode_and_q4_disambiguation() -> Result<()> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let ckpt_dir = build_gqa_head64_checkpoint()?;
    let max_ctx = 512usize;

    for (label, dev) in available_test_devices() {
        let model = load_model_from_dir(Arc::clone(&dev), ckpt_dir.path())?;
        let spec = model.spec();

        let b_f32 = spec.kv_cache_bytes_per_token(KvPrecision::F32);
        let b_bf16 = spec.kv_cache_bytes_per_token(KvPrecision::Bf16);
        let b_e4m3 = spec.kv_cache_bytes_per_token(KvPrecision::Fp8E4m3);
        let b_wht = spec.kv_cache_bytes_per_token(KvPrecision::WhtKv4);
        assert!(b_wht > 0 && b_wht < b_e4m3 && b_e4m3 < b_bf16 && b_bf16 < b_f32);

        let f32_policy = policy_with_precision(&model, max_ctx, KvPrecision::F32)?;
        let bf16_policy = policy_with_precision(&model, max_ctx, KvPrecision::Bf16)?;
        let e4m3_policy = policy_with_precision(&model, max_ctx, KvPrecision::Fp8E4m3)?;
        let wht_policy = policy_with_precision(&model, max_ctx, KvPrecision::WhtKv4)?;

        let shape = SessionShape {
            max_context_tokens: max_ctx,
            batch_size: 1,
            active_sessions: 1,
            expected_query_count: 1,
        };
        let state_bf16 = SessionState::for_model_with_policy(&model, &bf16_policy);
        let state_fp8 = SessionState::for_model_with_policy(&model, &e4m3_policy);
        let state_wht = SessionState::for_model_with_policy(&model, &wht_policy);
        state_wht.assert_kv_budget_parity(&model, &wht_policy);

        let expected_wht_budget = compute_kv_budget_bytes(spec, &wht_policy, &shape);
        let actual_wht_bytes = state_wht.total_iswa_footprint_bytes(max_ctx);
        assert_eq!(actual_wht_bytes, b_wht * max_ctx);
        assert_eq!(actual_wht_bytes as u64, expected_wht_budget);
        assert!(actual_wht_bytes < state_fp8.total_iswa_footprint_bytes(max_ctx));
        assert!(actual_wht_bytes < state_bf16.total_iswa_footprint_bytes(max_ctx));

        let mut fit_target = FitTarget::for_model(spec);
        fit_target.target_context_len = max_ctx;
        fit_target.target_kv_precision = KvPrecision::WhtKv4;
        let fit_profile = DeviceProfile {
            memory: flm_common::MemoryProfile {
                total_ram_bytes: 16 * 1024 * 1024 * 1024,
                available_budget_bytes: 8 * 1024 * 1024 * 1024,
                device_local_budget_bytes: 8 * 1024 * 1024 * 1024,
                ..flm_common::MemoryProfile::default()
            },
            ..DeviceProfile::default()
        };
        let fit_plan = FitPlan::solve(&fit_profile, spec, &fit_target);
        assert_eq!(fit_plan.kv_precision, KvPrecision::WhtKv4);
        assert_eq!(fit_plan.kv_cache_bytes, expected_wht_budget);

        let is_cpu_dev = label == "cpu";
        let (mut f32_state, f32_logits) = run_prefill_and_decode(&model, &f32_policy, is_cpu_dev)?;
        let (mut wht_state, wht_logits) = run_prefill_and_decode(&model, &wht_policy, is_cpu_dev)?;

        assert!(
            f32_logits.iter().any(|v| v.abs() > 1.0e-4),
            "GQA [{label}] F32 logits must be non-zero"
        );
        let err = rel_l2(&wht_logits, &f32_logits);
        assert!(
            err < MAX_WHT_VS_F32_REL_L2,
            "GQA [{label}] WHT-KV4 vs F32 rel_l2={err:.5} exceeded {MAX_WHT_VS_F32_REL_L2}"
        );

        // Verify raw cache words are genuinely WHT-rotated (NOT Q4_0-compatible):
        // unpacking WHT-KV4 words as Q4_0 must diverge sharply from the F32 key cache.
        if f32_state.is_device_state_dirty() {
            f32_state.model_state.sync_from_device_by_cache_len()?;
        }
        if wht_state.is_device_state_dirty() {
            wht_state.model_state.sync_from_device_by_cache_len()?;
        }
        if let (Some(LayerState::Gqa(k_f32)), Some(LayerState::Gqa(k_wht))) = (
            f32_state.model_state.layers.first(),
            wht_state.model_state.layers.first(),
        ) {
            assert_eq!(k_wht.gqa_precision(), GqaKvPrecision::WhtKv4);
            let expected_elems = k_f32.stored_tokens() * k_f32.kv_heads * k_f32.raw_head_dim();
            let unpacked_wht = k_wht.unpack_k_f32();
            let misdecoded_q4 =
                unpack_kv_slice_words(&k_wht.k, GqaKvPrecision::Q4_0, expected_elems);
            let err_wht = rel_l2(&unpacked_wht, &k_f32.k);
            let err_q4_mis = rel_l2(&misdecoded_q4, &k_f32.k);
            assert!(
                err_wht < err_q4_mis * 0.5,
                "GQA [{label}] WHT-KV4 unpack err ({err_wht:.4}) must be << Q4_0 misdecode err ({err_q4_mis:.4})"
            );
        }

        // GQA WHT-KV4 keys live in rotated R-space; context shift must fail loudly.
        let shift_res = shift_session_context_window(&mut wht_state, &model, None, 1, 2, &[]);
        assert!(
            matches!(shift_res, Err(ContextShiftError::Compute(_))),
            "expected ContextShiftError::Compute for GQA WhtKv4, got {shift_res:?}"
        );
    }
    Ok(())
}

#[test]
fn test_mla_wht_kv4_budget_parity_and_decode() -> Result<()> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    assert!(matches!(
        IndexerKvCache::try_new(64, KvPrecision::WhtKv4),
        Err(Error::InvalidArgument(_))
    ));

    let ckpt_dir = build_mla_bailing_checkpoint()?;
    let max_ctx = 256usize;
    for (label, dev) in available_test_devices() {
        let model = load_model_from_dir(Arc::clone(&dev), ckpt_dir.path())?;
        let spec = model.spec();

        let b_bf16 = spec.kv_cache_bytes_per_token(KvPrecision::Bf16);
        let b_e4m3 = spec.kv_cache_bytes_per_token(KvPrecision::Fp8E4m3);
        let b_wht = spec.kv_cache_bytes_per_token(KvPrecision::WhtKv4);
        assert!(b_wht > 0 && b_wht < b_e4m3 && b_e4m3 < b_bf16);

        let f32_policy = policy_with_precision(&model, max_ctx, KvPrecision::F32)?;
        let bf16_policy = policy_with_precision(&model, max_ctx, KvPrecision::Bf16)?;
        let e4m3_policy = policy_with_precision(&model, max_ctx, KvPrecision::Fp8E4m3)?;
        let wht_policy = policy_with_precision(&model, max_ctx, KvPrecision::WhtKv4)?;

        let shape = SessionShape {
            max_context_tokens: max_ctx,
            batch_size: 1,
            active_sessions: 1,
            expected_query_count: 1,
        };
        let state_bf16 = SessionState::for_model_with_policy(&model, &bf16_policy);
        let state_fp8 = SessionState::for_model_with_policy(&model, &e4m3_policy);
        let state_wht = SessionState::for_model_with_policy(&model, &wht_policy);
        let expected_wht_budget = compute_kv_budget_bytes(spec, &wht_policy, &shape);
        assert_eq!(
            state_wht.total_iswa_footprint_bytes(max_ctx),
            b_wht * max_ctx
        );
        assert_eq!(
            state_wht.total_allocated_kv_bytes(max_ctx),
            expected_wht_budget
        );
        assert!(
            state_wht.total_iswa_footprint_bytes(max_ctx)
                < state_fp8.total_iswa_footprint_bytes(max_ctx)
        );
        assert!(
            state_wht.total_iswa_footprint_bytes(max_ctx)
                < state_bf16.total_iswa_footprint_bytes(max_ctx)
        );

        let is_cpu_dev = label == "cpu";
        let (_, f32_logits) = run_prefill_and_decode(&model, &f32_policy, is_cpu_dev)?;
        let (_, wht_logits) = run_prefill_and_decode(&model, &wht_policy, is_cpu_dev)?;
        assert!(
            f32_logits.iter().any(|v| v.abs() > 1.0e-4),
            "GQA [{label}] F32 logits must be non-zero"
        );
        let err = rel_l2(&wht_logits, &f32_logits);
        assert!(
            err < MAX_WHT_VS_F32_REL_L2,
            "MLA [{label}] WHT-KV4 vs F32 rel_l2={err:.5} exceeded {MAX_WHT_VS_F32_REL_L2}"
        );
    }
    Ok(())
}

#[test]
fn test_run_kv_cache_benchmark_end_to_end() -> Result<()> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let cold_dir = TempDir::new().map_err(|err| Error::Compute(format!("tempdir cold: {err}")))?;
    let cfg = KvCacheBenchConfig {
        seq_lens: vec![256, 2_048],
        reps: 2,
        warmup: 1,
        cold_dir: Some(cold_dir.path().display().to_string()),
    };

    for (label, dev) in available_test_devices() {
        let report = run_kv_cache_benchmark(&dev, &cfg)?;
        let mla_row = report
            .footprints
            .iter()
            .find(|r| r.model == "edge0-8b_mla_6x512_64" && r.format == "wht_kv4")
            .ok_or_else(|| {
                Error::InvalidShape("missing edge0-8b wht_kv4 footprint row".to_owned())
            })?;
        assert!((mla_row.bytes_per_token - 2_496.0).abs() < 1.0e-6);
        assert_eq!(report.gqa_decode_sweep.len(), 2);
        assert_eq!(report.mla_decode_sweep.len(), 2);
        assert!(report.pack_throughput.tokens_per_sec > 0.0);
        assert!(
            report.quality.kl_ratio_q4_over_wht_dc >= MIN_KL_RATIO_Q4_OVER_WHT_DC,
            "[{label}] kl_ratio_q4_over_wht_dc={:.3} < {MIN_KL_RATIO_Q4_OVER_WHT_DC}",
            report.quality.kl_ratio_q4_over_wht_dc
        );
        assert_eq!(report.quality.needle_ranks, [1, 1, 1]);
        assert!(report.cold_and_cartridge.bit_exact_mount);
        assert!(report.cold_and_cartridge.kda_rejected_loudly);
        assert!(report.cold_and_cartridge.cold_fetches > 0);
        assert!(report.cold_and_cartridge.cold_spilled_bytes > 0);
        assert!(report.cold_and_cartridge.cartridge_bytes > 0);
        let md = format_kv_cache_bench_markdown(&report);
        assert!(md.contains("KV Cache Benchmark"));
    }
    Ok(())
}

struct ReplayToggleGuard {
    prev: bool,
}

impl ReplayToggleGuard {
    fn set(enabled: bool) -> Self {
        let prev = is_decode_replay_enabled();
        set_decode_replay_enabled(enabled);
        Self { prev }
    }
}

impl Drop for ReplayToggleGuard {
    fn drop(&mut self) {
        set_decode_replay_enabled(self.prev);
        reset_decode_replay_cache();
    }
}

fn available_gpu_replay_devices() -> Vec<(&'static str, Arc<dyn ComputeDevice>)> {
    let mut devs: Vec<(&'static str, Arc<dyn ComputeDevice>)> = Vec::new();
    match gpu_compute::vulkan::Context::new() {
        Ok(vk) => devs.push(("vulkan", Arc::new(vk))),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan unavailable for WhtKv4 replay parity check");
        }
    }
    #[cfg(feature = "wgpu")]
    match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(wgpu_dev) => devs.push(("wgpu", Arc::new(wgpu_dev))),
        Err(err) => {
            tracing::warn!(error = %err, "WgpuDevice unavailable for WhtKv4 replay parity check");
        }
    }
    devs
}

fn assert_wht_replay_hits_and_parity(tag: &str, model: &Model, max_ctx: usize) -> Result<()> {
    const REPLAY_MAX_ABS_DIFF: f32 = 1.0e-4;
    let wht_policy = policy_with_precision(model, max_ctx, KvPrecision::WhtKv4)?;
    let _guard = ReplayToggleGuard::set(false);

    let run_mode = |replay: bool| -> Result<(Vec<Vec<f32>>, Vec<usize>)> {
        set_decode_replay_enabled(replay);
        if replay {
            reset_decode_replay_cache();
            reset_decode_replay_invalidations_total();
        }
        let mut state = SessionState::for_model_with_policy(model, &wht_policy);
        let mut logits = vec![0.0_f32; model.config.vocab_size];
        DecodeStateMachine::prefill(model, &PROMPT_TOKENS, &mut state, &mut logits)?;
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "{tag}: prefill logits non-finite (replay={replay})"
        );
        let mut step_logits = Vec::with_capacity(DECODE_TOKENS.len());
        let mut recorded = Vec::with_capacity(DECODE_TOKENS.len());
        for &tok in &DECODE_TOKENS {
            decode_step(model, tok, &mut state, &mut logits)?;
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "{tag}: decode logits non-finite (replay={replay}, tok={tok})"
            );
            assert_eq!(
                submissions_last_step(),
                1,
                "{tag}: expected single submission (replay={replay})"
            );
            step_logits.push(logits.clone());
            recorded.push(dispatches_recorded_last_step());
        }
        Ok((step_logits, recorded))
    };

    let (ref_logits, _ref_rec) = run_mode(false)?;
    let (replay_logits, replay_rec) = run_mode(true)?;
    let first_rec = replay_rec
        .first()
        .copied()
        .ok_or_else(|| Error::Compute(format!("{tag}: replay run recorded no steps")))?;
    assert!(
        first_rec > 0,
        "{tag}: capture step 0 must record non-zero dispatches, got {replay_rec:?}"
    );
    for (step_idx, &count) in replay_rec.iter().enumerate().skip(1) {
        assert_eq!(
            count, 0,
            "{tag}: step {step_idx} bailed out of DecodeReplayCache (recorded={replay_rec:?})"
        );
    }
    for (step_idx, (got, expected)) in replay_logits.iter().zip(ref_logits.iter()).enumerate() {
        let max_diff = got
            .iter()
            .zip(expected.iter())
            .fold(0.0_f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_diff <= REPLAY_MAX_ABS_DIFF,
            "{tag}: step {step_idx} replay vs non-replay max_abs_diff={max_diff:.6} > {REPLAY_MAX_ABS_DIFF}"
        );
    }
    Ok(())
}

fn make_seeded_qlin(out_f: usize, in_f: usize, seed: u64, scale_boost: f32) -> Result<QuantLinear> {
    const GROUP_SIZE: usize = 64;
    let words_per_row = in_f.div_euclid(8);
    let groups_per_row = in_f.div_euclid(GROUP_SIZE);
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let w_q: Vec<u32> = (0..(out_f * words_per_row))
        .map(|idx| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1 + (idx as u64));
            (state >> 32) as u32
        })
        .collect();
    let in_u16 = u16::try_from(in_f.max(1))
        .map_err(|err| Error::InvalidShape(format!("in_f {in_f} overflows u16: {err}")))?;
    let base_scale = (scale_boost / f32::from(in_u16).sqrt()).max(1.0e-4);
    let mut scales = Vec::with_capacity(out_f * groups_per_row);
    let mut biases = Vec::with_capacity(out_f * groups_per_row);
    for g in 0..(out_f * groups_per_row) {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(0x1357_9BDF + (g as u64));
        let jitter = 0.75 + 0.50 * (f32::from(((state >> 40) & 0xFF) as u8) / 255.0);
        let s = base_scale * jitter;
        scales.push(half::bf16::from_f32(s));
        biases.push(half::bf16::from_f32(-7.5 * s));
    }
    Ok(QuantLinear::new(
        in_f, out_f, GROUP_SIZE, w_q, scales, biases,
    ))
}

fn make_seeded_norm(dim: usize, seed: u64) -> RmsNorm {
    const RMS_EPS: f32 = 1.0e-6;
    let mut state = seed ^ 0xD1B5_4A32_D192_ED03;
    let weights: Vec<f32> = (0..dim)
        .map(|i| {
            state = state
                .wrapping_mul(2_862_933_555_777_941_757)
                .wrapping_add(3 + (i as u64));
            0.80 + 0.40 * (f32::from(((state >> 40) & 0xFF) as u8) / 255.0)
        })
        .collect();
    RmsNorm::new(dim, RMS_EPS, weights)
}

fn build_seeded_gemma4_wht_model(device: Arc<dyn ComputeDevice>) -> Result<Model> {
    const HIDDEN_DIM: usize = 64;
    const INTER_DIM: usize = 128;
    const VOCAB_SIZE: usize = 128;
    const PLE_DIM: usize = 64;
    const NUM_LAYERS: usize = 4;
    const QUANT_GROUP_SIZE: usize = 64;
    const RMS_EPS: f32 = 1.0e-6;
    const LAYER_HEAD_DIMS: [usize; NUM_LAYERS] = [64, 512, 64, 512];
    const LAYER_SCALARS: [f32; NUM_LAYERS] = [0.88, 1.12, 0.93, 1.07];
    const GEMMA4_SPEC_JSON: &str = r#"{"architectures":["Gemma4ForCausalLM"],"model_type":"gemma4_text","hidden_size":64,"num_hidden_layers":4,"vocab_size":128,"intermediate_size":128,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"max_position_embeddings":512}"#;

    let mut config = ModelConfig::from_json_str(
        &TinyModelSpec {
            num_layers: NUM_LAYERS,
            num_experts: 2,
            hidden_size: HIDDEN_DIM,
            intermediate_size: INTER_DIM,
            group_size: QUANT_GROUP_SIZE,
            vocab_size: VOCAB_SIZE,
        }
        .config_json_string(),
    )?;
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.head_dim = 64;
    config.max_position_embeddings = 512;
    config.tie_word_embeddings = true;

    let mut plans = Vec::with_capacity(NUM_LAYERS);
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    let mut gemma4_layers = Vec::with_capacity(NUM_LAYERS);
    for (l, (&head_dim, &scalar)) in LAYER_HEAD_DIMS.iter().zip(LAYER_SCALARS.iter()).enumerate() {
        let seed_base = 0x197D_4000_0000_u64 + (l as u64) * 0x100;
        let num_heads = if head_dim == 512 { 1 } else { 2 };
        let kv_shared_from = match l {
            2 => Some(0),
            3 => Some(1),
            _ => None,
        };
        let prop_factor = if l % 2 == 1 { Some(0.25) } else { None };
        let plan = LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        };
        plans.push(plan);
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads,
                num_kv_heads: 1,
                head_dim,
                softcap: 0.0,
                sliding_window: if head_dim == 64 { 128 } else { 0 },
                rope_theta: 10_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_seeded_qlin(num_heads * head_dim, HIDDEN_DIM, seed_base + 1, 0.30)?,
                k_proj: make_seeded_qlin(head_dim, HIDDEN_DIM, seed_base + 2, 0.30)?,
                v_proj: make_seeded_qlin(head_dim, HIDDEN_DIM, seed_base + 3, 0.30)?,
                o_proj: make_seeded_qlin(HIDDEN_DIM, num_heads * head_dim, seed_base + 4, 0.30)?,
                q_norm: Some(make_seeded_norm(head_dim, seed_base + 11)),
                k_norm: if kv_shared_from.is_none() {
                    Some(make_seeded_norm(head_dim, seed_base + 12))
                } else {
                    None
                },
            },
        )
        .with_gemma4_options(RMS_EPS, prop_factor);
        let dense = DenseMlp::new(
            make_seeded_qlin(INTER_DIM, HIDDEN_DIM, seed_base + 5, 0.30)?,
            make_seeded_qlin(INTER_DIM, HIDDEN_DIM, seed_base + 6, 0.30)?,
            make_seeded_qlin(HIDDEN_DIM, INTER_DIM, seed_base + 7, 0.30)?,
        )
        .with_geglu(true);
        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 13),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 14),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(dense)),
            prerouter: None,
        });
        gemma4_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 15),
            post_feedforward_layernorm: make_seeded_norm(HIDDEN_DIM, seed_base + 16),
            kv_shared_from,
            per_layer_input_gate: Some(make_seeded_qlin(PLE_DIM, HIDDEN_DIM, seed_base + 8, 0.30)?),
            per_layer_projection: Some(make_seeded_qlin(HIDDEN_DIM, PLE_DIM, seed_base + 9, 0.30)?),
            post_per_layer_input_norm: Some(make_seeded_norm(HIDDEN_DIM, seed_base + 17)),
            layer_scalar: Some(scalar),
        });
    }

    let cfg_val: serde_json::Value = serde_json::from_str(GEMMA4_SPEC_JSON)
        .map_err(|err| Error::Config(format!("parse Gemma4 spec json: {err}")))?;
    let spec = ArchRegistry::resolve(None, &cfg_val)
        .map_err(|err| Error::Config(err.to_string()))?
        .spec(&cfg_val)
        .map_err(|err| Error::Config(err.to_string()))?;
    let shared_embed = make_seeded_qlin(VOCAB_SIZE, HIDDEN_DIM, 0x197D_CAFE_0001, 0.35)?;
    let embed_scale = f32::from(
        u16::try_from(HIDDEN_DIM)
            .map_err(|err| Error::InvalidShape(format!("hidden overflow: {err}")))?,
    )
    .sqrt();
    Ok(Model::new(
        device,
        config,
        plans,
        shared_embed.clone(),
        layers,
        make_seeded_norm(HIDDEN_DIM, 0x197D_CAFE_0002),
        shared_embed,
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale,
        final_logit_softcap: Some(30.0),
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim: PLE_DIM,
            num_layers: NUM_LAYERS,
            embed_tokens_per_layer: make_seeded_qlin(
                VOCAB_SIZE,
                NUM_LAYERS * PLE_DIM,
                0x197D_CAFE_0003,
                0.30,
            )?,
            per_layer_model_projection: make_seeded_qlin(
                NUM_LAYERS * PLE_DIM,
                HIDDEN_DIM,
                0x197D_CAFE_0004,
                0.30,
            )?,
            per_layer_projection_norm: make_seeded_norm(PLE_DIM, 0x197D_CAFE_0005),
        }),
        layers: gemma4_layers,
    }))
}

#[test]
fn test_gqa_and_mla_wht_kv4_decode_replay_parity_and_hits() -> Result<()> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let bad_vals = [0.5_f32; 10];
    assert!(try_pack_kv_slice_words(&bad_vals, GqaKvPrecision::WhtKv4).is_err());
    assert!(try_unpack_kv_slice_words(&bad_vals, GqaKvPrecision::WhtKv4, 10).is_err());

    let gpu_devs = available_gpu_replay_devices();
    assert!(
        !gpu_devs.is_empty(),
        "expected at least one GPU replay backend (Vulkan or wgpu)"
    );
    let gqa_dir = build_gqa_head64_checkpoint()?;
    let mla_dir = build_mla_bailing_checkpoint()?;

    for (label, dev) in gpu_devs {
        let gqa_model = load_model_from_dir(Arc::clone(&dev), gqa_dir.path())?;
        assert_wht_replay_hits_and_parity(&format!("GQA[{label}]"), &gqa_model, 256)?;

        let mla_model = load_model_from_dir(Arc::clone(&dev), mla_dir.path())?;
        assert_wht_replay_hits_and_parity(&format!("MLA[{label}]"), &mla_model, 256)?;
    }
    Ok(())
}

#[test]
fn test_gemma4_wht_kv4_multitoken_prefill_and_replay_parity() -> Result<()> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let gpu_devs = available_gpu_replay_devices();
    assert!(
        !gpu_devs.is_empty(),
        "expected at least one GPU replay backend (Vulkan or wgpu)"
    );
    for (label, dev) in gpu_devs {
        let model = build_seeded_gemma4_wht_model(Arc::clone(&dev))?;
        let f32_policy = policy_with_precision(&model, 256, KvPrecision::F32)?;
        let wht_policy = policy_with_precision(&model, 256, KvPrecision::WhtKv4)?;
        let (_, f32_logits) = run_prefill_and_decode(&model, &f32_policy, false)?;
        let (_, wht_logits) = run_prefill_and_decode(&model, &wht_policy, false)?;
        assert!(
            f32_logits.iter().any(|v| v.abs() > 1.0e-4),
            "Gemma4[{label}] F32 logits must be non-zero"
        );
        let err = rel_l2(&wht_logits, &f32_logits);
        assert!(
            err < MAX_WHT_VS_F32_REL_L2,
            "Gemma4[{label}] WHT-KV4 (head_dim 64 + 512, shared KV) vs F32 rel_l2={err:.5} >= {MAX_WHT_VS_F32_REL_L2}"
        );
        assert_wht_replay_hits_and_parity(&format!("Gemma4[{label}]"), &model, 256)?;
    }
    Ok(())
}
