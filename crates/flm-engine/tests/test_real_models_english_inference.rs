// verification-level: V5
//! End-to-end real-model English inference regression suite (`L102.C.1`, `L185.A`).
//!
//! Verifies `qwen3.5-0.8b` (`Qwen3.5-0.8B-MLX-4bit`), `qwen3.5-2b` (`Qwen3.5-2B-MLX-4bit`),
//! `gemma-4-e2b-it-4bit` (`gemma-4-e4b`), `edge0-8b`, and `edge0-35b` on hardware Vulkan GPU
//! (`< 1 GB` heap allocation per synthetic test, zero multi-token scalar CPU rollouts on `>= 2B`
//! checkpoints), plus `GeGLU` / `GemmaRmsNorm` / `GqaAttention` biases & scaled RoPE invariants
//! and multimodal `PromptPlan` prefill + decode through [`Engine::prefill_plan_with_media`].
#![forbid(unsafe_code)]
#![cfg(test)]

mod real_models_support;

use std::{path::Path, sync::Arc, time::Instant};

use flm_common::{NormKind, RopeScaling, RopeSpec, RopeStyle};
use flm_engine::{Engine, prefill::PrefillChunkSize};
use flm_model::modules::{
    bindings::QuantProjBindings,
    dense_mlp::{
        DenseMlp, DenseMlpKernels, DenseMlpProjBindings, DenseMlpRecordBindings,
        DenseMlpScratchBindings,
    },
    gqa::{
        GqaAttention, GqaCacheBindings, GqaConfig, GqaKvCache, GqaNormBindings, GqaProjBindings,
        GqaProjections, GqaRecordBindings, GqaRecordKernels, GqaRecordParams, GqaScratchBindings,
    },
    linear::QuantLinear,
};
use flm_ops::{CpuDevice, registry::KernelRegistry};
use flm_tokenizer::{ChatMessage, ChatRole, ChatTemplate, MediaRef, PromptPlan, ThinkingOption};
use gpu_compute::{BackendKind, ComputeDevice, TypedBuffer};
use real_models_support::{
    CANDIDATES_EDGE0_8B, CANDIDATES_EDGE0_35B, CANDIDATES_GEMMA4_ANY, CANDIDATES_GEMMA4_E2B,
    CANDIDATES_GEMMA4_E4B, CANDIDATES_MINICPM5_2B, CANDIDATES_QWEN25_05B, CANDIDATES_QWEN35_2B,
    CANDIDATES_QWEN35_08B, EDGE0_8B_GOLDEN_TRACE_FILENAME, EDGE0_8B_JPEG_FILENAME,
    EMPTY_THINK_SUFFIX, ENV_EDGE0_8B_DIR, ENV_EDGE0_35B_DIR, ENV_GEMMA4_E2B_DIR,
    ENV_GEMMA4_E4B_DIR, ENV_MINICPM5_2B_DIR, ENV_QWEN25_05B_DIR, ENV_QWEN35_2B_DIR,
    ENV_QWEN35_08B_DIR, EXPECTED_FOUR, EXPECTED_FOUR_WORD, EXPECTED_PARIS, FORBIDDEN_HTTP_SUBSTR,
    FORBIDDEN_PROVIDE_USER_MESSAGE_SUBSTR, FORBIDDEN_YAHOO_SUBSTR, GpuSerialGuard, LABEL_EDGE0_8B,
    LABEL_EDGE0_35B, LABEL_GEMMA4_E2B, LABEL_GEMMA4_E4B, LABEL_MINICPM5_2B, LABEL_QWEN25_05B,
    LABEL_QWEN35_2B, LABEL_QWEN35_08B, MAX_NEW_TOKENS_BAILING, MAX_NEW_TOKENS_CHAT,
    MAX_NEW_TOKENS_SHORT, MAX_NEW_TOKENS_THINKING, MODEL_SAFETENSORS_FILENAME, PROMPT_FRANCE_CHAT,
    PROMPT_FRANCE_COMPLETION, PROMPT_MATH_CHAT, PROMPT_MATH_COMPLETION,
    PROMPT_PERSONA_HELPFUL_ASSISTANT, PROMPT_TEST_CHAT, THINK_OPEN_TAG, TINY_MODEL_SUBDIR,
    TestResult, assert_clean_english_output, build_test_quant_linear,
    generate_single_line_completion, generate_thinking_chat_answer, greedy_generation_config,
    models_root_dir, real_weights_enabled, require_gpu_enabled, resolve_checkpoint_candidates,
    run_edge0_gpu_english_and_bench, run_multi_turn_gpu_chat, run_three_slice_ffi_flow,
    select_test_gpu_device, verify_edge0_golden_trace, verify_gpu_serial_guard_mutual_exclusion,
};

const PREFIX_PARITY_MIN_CHARS: usize = 40;
const MULTIMODAL_PLACEHOLDER_ID: u32 = 12;
const MULTIMODAL_PREFILL_CHUNK: usize = 64;
const MULTIMODAL_GRID_FRAMES: u16 = 1;
const MULTIMODAL_GRID_HW: u16 = 2;
const MULTIMODAL_SIN_MOD: usize = 1000;
const MULTIMODAL_SIN_FREQ: f32 = 0.019;
const MULTIMODAL_SIN_AMP: f32 = 0.02;
const FALLBACK_JPEG_HEADER: [u8; 6] = [0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10];

const GEGLU_TEST_HIDDEN: usize = 64;
const GEGLU_TEST_INTER: usize = 64;
const GEGLU_TEST_GROUP_SIZE: usize = 64;
const SEED_GATE_PROJ: u32 = 17;
const SEED_UP_PROJ: u32 = 31;
const SEED_DOWN_PROJ: u32 = 53;
const SEED_O_PROJ: u32 = 97;
const SIN_INPUT_STEP: f32 = 0.11;
const TEST_ROPE_THETA: f64 = 10_000.0;
const TEST_PARTIAL_ROTARY: f64 = 0.5;
const TEST_ROPE_SCALE_FACTOR: f64 = 2.0;
const TEST_Q_BIAS_VAL: f32 = 0.25;
const TEST_K_BIAS_VAL: f32 = -0.15;
const TEST_V_BIAS_VAL: f32 = 0.5;
const MIN_NONZERO_ATTN_MAG: f32 = 1e-3;
const PARITY_TOLERANCE: f32 = 1e-4;
const DENSE_MLP_QUANT_PARITY_TOLERANCE: f32 = 0.05;
const EXPECTED_FIVE_CHECKPOINTS: usize = 5;
const MS_PER_SEC: f64 = 1000.0;

#[test]
fn test_minicpm5_2b_real_english_inference() -> TestResult {
    if !real_weights_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let Some(resolved_dir) =
        resolve_checkpoint_candidates(Some(ENV_MINICPM5_2B_DIR), CANDIDATES_MINICPM5_2B)
    else {
        drop(serial);
        return Ok(());
    };
    let dir = resolved_dir.as_path();
    let device = select_test_gpu_device(&serial)?;
    let engine = Engine::load(device, dir)?;
    let cfg = greedy_generation_config(MAX_NEW_TOKENS_SHORT);

    let out_france = generate_single_line_completion(&engine, PROMPT_FRANCE_COMPLETION, &cfg)?;
    assert_clean_english_output(LABEL_MINICPM5_2B, PROMPT_FRANCE_COMPLETION, &out_france);
    assert!(
        out_france.contains(EXPECTED_PARIS),
        "MiniCPM5-2B got: {out_france:?}"
    );

    let out_math = generate_single_line_completion(&engine, PROMPT_MATH_COMPLETION, &cfg)?;
    assert_clean_english_output(LABEL_MINICPM5_2B, PROMPT_MATH_COMPLETION, &out_math);
    let math_lower = out_math.to_ascii_lowercase();
    assert!(out_math.contains(EXPECTED_FOUR) || math_lower.contains(EXPECTED_FOUR_WORD));

    let chat_template = ChatTemplate::for_model_dir(dir)?.with_thinking(ThinkingOption::Off);
    let chat_prompt = chat_template.render(
        &[ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CHAT)],
        true,
    )?;
    let out_chat = engine.generate(&chat_prompt, Some(&cfg), Some(MAX_NEW_TOKENS_SHORT))?;
    drop(engine);
    drop(serial);
    assert_clean_english_output(LABEL_MINICPM5_2B, PROMPT_FRANCE_CHAT, &out_chat);
    assert!(out_chat.contains(EXPECTED_PARIS));
    Ok(())
}

#[test]
fn test_gemma4_e4b_engine_real_english_inference() -> TestResult {
    if !real_weights_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let mut verified_any = false;
    for (label, env_var, candidates) in [
        (LABEL_GEMMA4_E2B, ENV_GEMMA4_E2B_DIR, CANDIDATES_GEMMA4_E2B),
        (LABEL_GEMMA4_E4B, ENV_GEMMA4_E4B_DIR, CANDIDATES_GEMMA4_E4B),
    ] {
        let Some(resolved_dir) = resolve_checkpoint_candidates(Some(env_var), candidates) else {
            continue;
        };
        verified_any = true;
        let dir = resolved_dir.as_path();
        let t_load = Instant::now();
        let device = select_test_gpu_device(&serial)?;
        let backend = flm_engine::backend_kind_of(device.as_ref());
        let dev_name = device.name().to_owned();
        let engine = Engine::load(device, dir)?;
        eprintln!(
            "[{label} @ {}] Loaded on backend={backend:?} ({dev_name}) in {:.2}s",
            dir.display(),
            t_load.elapsed().as_secs_f64()
        );
        let cfg = greedy_generation_config(MAX_NEW_TOKENS_SHORT);

        let out_france = generate_single_line_completion(&engine, PROMPT_FRANCE_COMPLETION, &cfg)?;
        assert_clean_english_output(label, PROMPT_FRANCE_COMPLETION, &out_france);
        assert!(
            out_france.contains(EXPECTED_PARIS),
            "{label} France completion got {out_france:?}"
        );

        let out_math = generate_single_line_completion(&engine, PROMPT_MATH_COMPLETION, &cfg)?;
        assert_clean_english_output(label, PROMPT_MATH_COMPLETION, &out_math);
        let math_lower = out_math.to_ascii_lowercase();
        assert!(
            out_math.contains(EXPECTED_FOUR) || math_lower.contains(EXPECTED_FOUR_WORD),
            "{label} math completion got {out_math:?}"
        );

        let chat_cfg = greedy_generation_config(MAX_NEW_TOKENS_CHAT);
        for thinking_mode in [ThinkingOption::Off, ThinkingOption::On] {
            let chat_template = ChatTemplate::for_model_dir(dir)?.with_thinking(thinking_mode);
            let chat_prompt = chat_template.render(
                &[ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CHAT)],
                true,
            )?;
            let out_chat = if thinking_mode == ThinkingOption::On {
                generate_thinking_chat_answer(&engine, &chat_prompt, MAX_NEW_TOKENS_THINKING)?
            } else {
                engine.generate(&chat_prompt, Some(&chat_cfg), Some(MAX_NEW_TOKENS_CHAT))?
            };
            eprintln!("[{label}] thinking={thinking_mode:?} chat_france={out_chat:?}");
            assert_clean_english_output(label, PROMPT_FRANCE_CHAT, &out_chat);
            assert!(
                out_chat.contains(EXPECTED_PARIS),
                "{label} thinking={thinking_mode:?} expected Paris, got {out_chat:?}"
            );
        }

        let off_template = ChatTemplate::for_model_dir(dir)?.with_thinking(ThinkingOption::Off);
        let math_chat_prompt =
            off_template.render(&[ChatMessage::new(ChatRole::User, PROMPT_MATH_CHAT)], true)?;
        let out_math_chat = engine.generate(
            &math_chat_prompt,
            Some(&chat_cfg),
            Some(MAX_NEW_TOKENS_CHAT),
        )?;
        assert_clean_english_output(label, PROMPT_MATH_CHAT, &out_math_chat);
        assert!(
            out_math_chat.contains(EXPECTED_FOUR),
            "{label} math chat got {out_math_chat:?}"
        );

        run_multi_turn_gpu_chat(label, &engine, &off_template, &cfg, true)?;
        drop(engine);
    }
    drop(serial);
    if require_gpu_enabled() {
        assert!(
            verified_any,
            "FLM_REQUIRE_GPU=1 expected at least one Gemma-4 checkpoint ({CANDIDATES_GEMMA4_ANY:?}) under {:?}",
            models_root_dir()
        );
    }
    Ok(())
}

#[test]
fn test_edge0_8b_bailing_moe_v3_real_english_inference() -> TestResult {
    if !real_weights_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let Some(resolved_dir) =
        resolve_checkpoint_candidates(Some(ENV_EDGE0_8B_DIR), CANDIDATES_EDGE0_8B)
    else {
        drop(serial);
        assert!(
            !require_gpu_enabled(),
            "{LABEL_EDGE0_8B}: required checkpoint missing under {:?}",
            models_root_dir()
        );
        return Ok(());
    };
    let dir = resolved_dir.as_path();
    let t0 = Instant::now();
    let device = select_test_gpu_device(&serial)?;
    let backend = flm_engine::backend_kind_of(device.as_ref());
    let engine = Engine::load(device, dir)?;
    eprintln!(
        "[{LABEL_EDGE0_8B}] Loaded Engine on backend={backend:?} (layers={}, hidden={}, vocab={}) in {:?}",
        engine.model.layers.len(),
        engine.model.config.hidden_size,
        engine.model.config.vocab_size,
        t0.elapsed()
    );

    let trace_path = dir.join(EDGE0_8B_GOLDEN_TRACE_FILENAME);
    if trace_path.is_file() {
        verify_edge0_golden_trace(LABEL_EDGE0_8B, &engine, &trace_path)?;
    } else {
        let cfg = greedy_generation_config(MAX_NEW_TOKENS_SHORT);
        let chat_template = ChatTemplate::for_model_dir(dir)?.with_thinking(ThinkingOption::Off);
        let prompt = chat_template.render(
            &[ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CHAT)],
            true,
        )?;
        let out_gen = generate_single_line_completion(&engine, &prompt, &cfg)?;
        eprintln!("[{LABEL_EDGE0_8B}] GPU chat France -> {out_gen:?}");
        assert_clean_english_output(LABEL_EDGE0_8B, &prompt, &out_gen);
        assert!(
            out_gen.contains(EXPECTED_PARIS),
            "{LABEL_EDGE0_8B} expected Paris, got {out_gen:?}"
        );
    }
    drop(engine);
    drop(serial);
    Ok(())
}

#[test]
fn test_edge0_8b_macos_gpu_english_inference_and_benchmark() -> TestResult {
    if !real_weights_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let result = run_edge0_gpu_english_and_bench(
        &serial,
        LABEL_EDGE0_8B,
        ENV_EDGE0_8B_DIR,
        CANDIDATES_EDGE0_8B,
    );
    drop(serial);
    result
}

#[test]
fn test_edge0_35b_macos_gpu_english_inference_and_benchmark() -> TestResult {
    if !real_weights_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let result = run_edge0_gpu_english_and_bench(
        &serial,
        LABEL_EDGE0_35B,
        ENV_EDGE0_35B_DIR,
        CANDIDATES_EDGE0_35B,
    );
    drop(serial);
    result
}

#[test]
fn test_qwen35_2b_vulkan_gpu_real_english_inference() -> TestResult {
    if !real_weights_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let Some(resolved_dir) =
        resolve_checkpoint_candidates(Some(ENV_QWEN35_2B_DIR), CANDIDATES_QWEN35_2B)
    else {
        drop(serial);
        assert!(
            !require_gpu_enabled(),
            "{LABEL_QWEN35_2B}: required checkpoint ({CANDIDATES_QWEN35_2B:?}) missing under {:?}",
            models_root_dir()
        );
        return Ok(());
    };
    let dir = resolved_dir.as_path();
    let t_load = Instant::now();
    let device = select_test_gpu_device(&serial)?;
    let backend = flm_engine::backend_kind_of(device.as_ref());
    let dev_name = device.name().to_owned();
    let gpu_engine = Engine::load(device, dir)?;
    eprintln!(
        "[{LABEL_QWEN35_2B} @ {}] Loaded on backend={backend:?} ({dev_name}) in {:.2}s",
        dir.display(),
        t_load.elapsed().as_secs_f64()
    );

    let cfg = greedy_generation_config(MAX_NEW_TOKENS_SHORT);
    let out_france = generate_single_line_completion(&gpu_engine, PROMPT_FRANCE_COMPLETION, &cfg)?;
    assert_clean_english_output(LABEL_QWEN35_2B, PROMPT_FRANCE_COMPLETION, &out_france);
    assert!(
        out_france.contains(EXPECTED_PARIS),
        "{LABEL_QWEN35_2B} France completion got {out_france:?}"
    );

    let out_math = generate_single_line_completion(&gpu_engine, PROMPT_MATH_COMPLETION, &cfg)?;
    assert_clean_english_output(LABEL_QWEN35_2B, PROMPT_MATH_COMPLETION, &out_math);
    let math_lower = out_math.to_ascii_lowercase();
    assert!(
        out_math.contains(EXPECTED_FOUR) || math_lower.contains(EXPECTED_FOUR_WORD),
        "{LABEL_QWEN35_2B} math completion got {out_math:?}"
    );

    let chat_template = ChatTemplate::for_model_dir(dir)?;
    assert!(chat_template.supports_thinking);
    let france_msgs = [ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CHAT)];
    let off_rendered = chat_template
        .clone()
        .with_thinking(ThinkingOption::Off)
        .render(&france_msgs, true)?;
    let on_rendered = chat_template
        .clone()
        .with_thinking(ThinkingOption::On)
        .render(&france_msgs, true)?;
    assert!(off_rendered.ends_with(EMPTY_THINK_SUFFIX));
    assert!(on_rendered.contains(THINK_OPEN_TAG) && !on_rendered.ends_with(EMPTY_THINK_SUFFIX));

    let off_out = generate_single_line_completion(&gpu_engine, &off_rendered, &cfg)?;
    eprintln!("[{LABEL_QWEN35_2B}] ThinkingOption::Off out={off_out:?}");
    assert_clean_english_output(LABEL_QWEN35_2B, &off_rendered, &off_out);
    assert!(off_out.contains(EXPECTED_PARIS));

    let on_out = generate_thinking_chat_answer(&gpu_engine, &on_rendered, MAX_NEW_TOKENS_THINKING)?;
    eprintln!("[{LABEL_QWEN35_2B}] ThinkingOption::On post-think out={on_out:?}");
    assert_clean_english_output(LABEL_QWEN35_2B, &on_rendered, &on_out);
    assert!(
        on_out.contains(EXPECTED_PARIS),
        "{LABEL_QWEN35_2B} ThinkingOption::On expected Paris, got {on_out:?}"
    );

    let math_chat_prompt = chat_template
        .clone()
        .with_thinking(ThinkingOption::Off)
        .render(&[ChatMessage::new(ChatRole::User, PROMPT_MATH_CHAT)], true)?;
    let math_chat_out = generate_single_line_completion(&gpu_engine, &math_chat_prompt, &cfg)?;
    assert_clean_english_output(LABEL_QWEN35_2B, &math_chat_prompt, &math_chat_out);
    assert!(math_chat_out.contains(EXPECTED_FOUR));

    run_three_slice_ffi_flow(LABEL_QWEN35_2B, &gpu_engine, &chat_template, &cfg)?;
    run_multi_turn_gpu_chat(LABEL_QWEN35_2B, &gpu_engine, &chat_template, &cfg, true)?;
    drop(gpu_engine);
    drop(serial);
    Ok(())
}

#[test]
fn test_l185a_all_five_installed_checkpoints_verified_on_vulkan_gpu() -> TestResult {
    if !real_weights_enabled() || !require_gpu_enabled() {
        return Ok(());
    }
    let serial = GpuSerialGuard::acquire();
    let canonical_checkpoints: [(&str, &str, &[&str]); EXPECTED_FIVE_CHECKPOINTS] = [
        (LABEL_QWEN35_08B, ENV_QWEN35_08B_DIR, CANDIDATES_QWEN35_08B),
        (LABEL_QWEN35_2B, ENV_QWEN35_2B_DIR, CANDIDATES_QWEN35_2B),
        (LABEL_GEMMA4_E2B, ENV_GEMMA4_E2B_DIR, CANDIDATES_GEMMA4_ANY),
        (LABEL_EDGE0_8B, ENV_EDGE0_8B_DIR, CANDIDATES_EDGE0_8B),
        (LABEL_EDGE0_35B, ENV_EDGE0_35B_DIR, CANDIDATES_EDGE0_35B),
    ];

    let mut present_checkpoints = Vec::with_capacity(EXPECTED_FIVE_CHECKPOINTS);
    for (label, env_var, candidates) in canonical_checkpoints {
        if let Some(dir) = resolve_checkpoint_candidates(Some(env_var), candidates) {
            present_checkpoints.push((label, dir));
        }
    }
    assert!(
        !present_checkpoints.is_empty(),
        "FLM_TEST_REAL_WEIGHTS=1 + FLM_REQUIRE_GPU=1 found 0 canonical checkpoints in {:?}",
        models_root_dir()
    );

    let present_count = present_checkpoints.len();
    let mut verified_count = 0_usize;
    for (label, dir) in present_checkpoints {
        let t0 = Instant::now();
        let device = select_test_gpu_device(&serial)?;
        assert_eq!(
            device.backend_kind(),
            BackendKind::Vulkan,
            "{label} must load on BackendKind::Vulkan when FLM_REQUIRE_GPU=1"
        );
        let gpu_name = device.name().to_owned();
        let engine = Engine::load(device, &dir)?;
        let pool_slots = engine.slot_pool.as_ref().map_or(0, |p| p.num_slots());
        let template = ChatTemplate::for_model_dir(&dir)?.with_thinking(ThinkingOption::Off);
        let prompt = template.render(
            &[ChatMessage::new(ChatRole::User, PROMPT_FRANCE_CHAT)],
            true,
        )?;
        let prompt_ids = engine.tokenizer.encode(&prompt, true)?;
        let mut session = engine.create_session()?;
        let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
        engine.prefill(&prompt_ids, &mut session, None, &mut logits)?;
        assert!(
            session.gpu_state.is_some() && !session.force_cpu,
            "{label} prefill must stay on Vulkan GPU"
        );
        let mut gen_ids = Vec::with_capacity(MAX_NEW_TOKENS_SHORT);
        let mut tok = flm_engine::sample_greedy(&logits)?;
        for _step in 0..MAX_NEW_TOKENS_SHORT {
            if engine.tokenizer.is_eos(tok) {
                break;
            }
            gen_ids.push(tok);
            let partial = engine.tokenizer.decode(&gen_ids, true)?;
            if partial.trim().contains('\n') || partial.trim().ends_with('.') {
                break;
            }
            flm_engine::decode_step(&engine.model, tok, &mut session, &mut logits)?;
            tok = flm_engine::sample_greedy(&logits)?;
        }
        let output = engine.tokenizer.decode(&gen_ids, true)?;
        drop(session);
        drop(logits);
        drop(engine);
        eprintln!(
            "[L185.A Vulkan Gate] {label} ({}) on {gpu_name} (backend=Vulkan, slots={pool_slots}) in {:.2}s -> {output:?}",
            dir.display(),
            t0.elapsed().as_secs_f64()
        );
        assert_clean_english_output(label, &prompt, &output);
        assert!(
            output.contains(EXPECTED_PARIS),
            "[L185.A Vulkan Gate] {label} expected 'Paris', got {output:?}"
        );
        verified_count += 1;
    }
    drop(serial);

    eprintln!(
        "[L185.A Vulkan Summary] verified={verified_count}/{present_count} installed canonical checkpoints on BackendKind::Vulkan (skipped=0)"
    );
    assert_eq!(verified_count, present_count);
    Ok(())
}

mod real_models_parity_and_multimodal;
