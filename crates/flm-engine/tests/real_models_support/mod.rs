//! Shared helpers, constants, device selection, and multi-turn / FFI verification flows for
//! `test_real_models_english_inference.rs` (`L102.C.1`, `L185.A`).

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, MutexGuard,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use flm_common::GenerationConfig;
use flm_engine::{DeviceBackendKind, Engine};
use flm_model::modules::linear::QuantLinear;
use flm_ops::CpuDevice;
use flm_tokenizer::{ChatMessage, ChatRole, ChatTemplate, ThinkingOption};
use gpu_compute::{BackendKind, ComputeDevice};

pub(crate) type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const MODELS_REL_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
pub(crate) const TINY_MODEL_SUBDIR: &str = "flm-tiny";
pub(crate) const EDGE0_8B_GOLDEN_TRACE_FILENAME: &str = "golden_trace.json";
pub(crate) const EDGE0_8B_JPEG_FILENAME: &str = "20260908-223115.jpg";
pub(crate) const MODEL_SAFETENSORS_FILENAME: &str = "model.safetensors";
const MODEL_SAFETENSORS_INDEX_FILENAME: &str = "model.safetensors.index.json";

const ENV_TEST_REAL_WEIGHTS: &str = "FLM_TEST_REAL_WEIGHTS";
const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
const ENV_TEST_MODELS_DIR: &str = "FLM_TEST_MODELS_DIR";
const ENV_TEST_DEVICE: &str = "FLM_TEST_DEVICE";
pub(crate) const ENV_QWEN35_08B_DIR: &str = "FLM_QWEN35_08B_DIR";
pub(crate) const ENV_QWEN35_2B_DIR: &str = "FLM_QWEN35_2B_DIR";
pub(crate) const ENV_QWEN25_05B_DIR: &str = "FLM_QWEN25_05B_DIR";
pub(crate) const ENV_GEMMA4_E2B_DIR: &str = "FLM_GEMMA4_E2B_DIR";
pub(crate) const ENV_GEMMA4_E4B_DIR: &str = "FLM_GEMMA4_E4B_DIR";
pub(crate) const ENV_MINICPM5_2B_DIR: &str = "FLM_MINICPM5_2B_DIR";
pub(crate) const ENV_EDGE0_8B_DIR: &str = "FLM_EDGE0_8B_DIR";
pub(crate) const ENV_EDGE0_35B_DIR: &str = "FLM_EDGE0_35B_DIR";
const ENV_VAL_TRUE: &str = "1";

pub(crate) const LABEL_QWEN35_08B: &str = "qwen3.5-0.8b";
pub(crate) const LABEL_QWEN35_2B: &str = "qwen3.5-2b";
pub(crate) const LABEL_QWEN25_05B: &str = "Qwen2.5-0.5B-Instruct";
pub(crate) const LABEL_GEMMA4_E2B: &str = "gemma-4-e2b-it-4bit";
pub(crate) const LABEL_GEMMA4_E4B: &str = "gemma-4-e4b";
pub(crate) const LABEL_MINICPM5_2B: &str = "minicpm5-2b";
pub(crate) const LABEL_EDGE0_8B: &str = "edge0-8b";
pub(crate) const LABEL_EDGE0_35B: &str = "edge0-35b";

pub(crate) const CANDIDATES_QWEN35_08B: &[&str] = &["qwen3.5-0.8b", "Qwen3.5-0.8B-MLX-4bit"];
pub(crate) const CANDIDATES_QWEN35_2B: &[&str] = &["qwen3.5-2b", "Qwen3.5-2B-MLX-4bit"];
pub(crate) const CANDIDATES_QWEN25_05B: &[&str] = &["Qwen2.5-0.5B-Instruct"];
pub(crate) const CANDIDATES_GEMMA4_E2B: &[&str] = &["gemma-4-e2b-it-4bit"];
pub(crate) const CANDIDATES_GEMMA4_E4B: &[&str] = &["gemma-4-e4b"];
pub(crate) const CANDIDATES_GEMMA4_ANY: &[&str] = &["gemma-4-e2b-it-4bit", "gemma-4-e4b"];
pub(crate) const CANDIDATES_MINICPM5_2B: &[&str] = &["minicpm5-2b"];
pub(crate) const CANDIDATES_EDGE0_8B: &[&str] = &["edge0-8b"];
pub(crate) const CANDIDATES_EDGE0_35B: &[&str] = &["edge0-35b"];

pub(crate) const PROMPT_FRANCE_COMPLETION: &str = "The capital of France is";
pub(crate) const PROMPT_MATH_COMPLETION: &str = "2 + 2 =";
pub(crate) const PROMPT_FRANCE_CHAT: &str = "What is the capital of France? Answer in one word.";
const PROMPT_FRANCE_NO_PUNCT: &str = "What is the capital of France";
const PROMPT_FRANCE_MULTI_TURN: &str = "What is the capital of France?";
pub(crate) const PROMPT_MATH_CHAT: &str = "What is 2 + 2? Answer with just the number.";
pub(crate) const PROMPT_TEST_CHAT: &str = "Test";
pub(crate) const PROMPT_PERSONA_HELPFUL_ASSISTANT: &str =
    "You are a helpful AI assistant running locally on-device. Answer clearly and concisely.";
const PROMPT_MOE_ENGLISH: &str =
    "What is a Mixture of Experts (MoE) model and how does it differ from a dense Transformer?";

pub(crate) const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
pub(crate) const EMPTY_THINK_SUFFIX: &str = "<think>\n\n</think>\n\n";
pub(crate) const FORBIDDEN_PROVIDE_USER_MESSAGE_SUBSTR: &str = "provide the user message";
pub(crate) const FORBIDDEN_HTTP_SUBSTR: &str = "http://";
pub(crate) const FORBIDDEN_YAHOO_SUBSTR: &str = "yahoowebcom";
pub(crate) const EXPECTED_PARIS: &str = "Paris";
pub(crate) const EXPECTED_FOUR: &str = "4";
pub(crate) const EXPECTED_FOUR_WORD: &str = "four";
const LEAKED_THOUGHT_SUBSTR: &str = "The user is asking";
const CUTOFF_MATH_SUBSTR: &str = "If I add 5 to 4";
const EXPECTED_EDGE0_GOLDEN_SUBSTR: &str = "3000 years ago";

pub(crate) const MAX_NEW_TOKENS_SHORT: usize = 16;
pub(crate) const MAX_NEW_TOKENS_CHAT: usize = 96;
pub(crate) const MAX_NEW_TOKENS_THINKING: usize = 256;
pub(crate) const MAX_NEW_TOKENS_BAILING: usize = 8;
const BENCH_WARMUP_STEPS: usize = 5;
const BENCH_DECODE_STEPS: usize = 30;
const BENCH_RUN_COUNT: usize = 2;

const GREEDY_TEMP: f32 = 0.0;
const STOCHASTIC_TEMP: f64 = 0.7;
const STOCHASTIC_TOP_P: f64 = 0.9;
const STOCHASTIC_TOP_K: usize = 50;
const STOCHASTIC_REP_PENALTY: f64 = 1.1;
const STOCHASTIC_SEED: u64 = 42;
const SLICE_BOUNDARY_SYS: usize = 26;
const SLICE_BOUNDARY_USER: usize = 34;
const CHAR_BYTE_LEVEL_SPACE: char = '\u{0120}';
const CHAR_METASPACE: char = '\u{2581}';
const CHAR_REPLACEMENT: char = '\u{FFFD}';
const QUANT_WORDS_DIVISOR: usize = 8;
const QUANT_BASE_WORD: u32 = 0x9753_1ECA;
const QUANT_SCALE_BASE: f32 = 0.02;
const QUANT_SCALE_STEP: f32 = 0.005;
const QUANT_SCALE_MOD: usize = 7;
const QUANT_BIAS_BASE: f32 = -0.08;
const QUANT_BIAS_STEP: f32 = 0.01;
const QUANT_BIAS_MOD: usize = 5;
const PHASE_MAIN_HOLDING: usize = 1;
const PHASE_MAIN_RELEASING: usize = 2;
const PHASE_WORKER_ACQUIRED: usize = 3;
const SERIAL_CONTENTION_HOLD_MS: u64 = 20;

static ACTIVE_GPU_SERIAL_GUARDS: AtomicUsize = AtomicUsize::new(0);

/// Exclusive process-wide GPU lifecycle guard wrapping [`flm_testkit::gpu::serial_guard`] so no
/// two tests in `test_real_models_english_inference` concurrently initialize Vulkan contexts or
/// contend for discrete GPU VRAM during `Engine::load` `SlotPool` sizing (`L185.A`).
#[derive(Debug)]
pub(crate) struct GpuSerialGuard {
    guard: Option<MutexGuard<'static, ()>>,
}

impl GpuSerialGuard {
    /// Acquire the process-wide GPU serialization lock and assert exclusive active ownership.
    #[must_use]
    pub(crate) fn acquire() -> Self {
        let guard = flm_testkit::gpu::serial_guard();
        let prev_active = ACTIVE_GPU_SERIAL_GUARDS.fetch_add(1, Ordering::SeqCst);
        let instance = Self { guard: Some(guard) };
        assert_eq!(
            prev_active, 0,
            "Concurrent GPU test execution detected (active={prev_active}); GpuSerialGuard must hold exclusive access"
        );
        instance
    }

    /// Verify at a device or checkpoint load boundary that the exclusive GPU lock is currently held.
    pub(crate) fn assert_held(&self) {
        assert!(
            self.guard.is_some(),
            "GpuSerialGuard must retain an active flm_testkit::gpu::serial_guard() MutexGuard"
        );
        let active = ACTIVE_GPU_SERIAL_GUARDS.load(Ordering::SeqCst);
        assert_eq!(
            active, 1,
            "Expected exactly 1 active GpuSerialGuard while loading GPU resources, got {active}"
        );
    }
}

impl Drop for GpuSerialGuard {
    fn drop(&mut self) {
        let prev_active = ACTIVE_GPU_SERIAL_GUARDS.fetch_sub(1, Ordering::SeqCst);
        let inner_guard = self.guard.take();
        if !std::thread::panicking() {
            assert_eq!(
                prev_active, 1,
                "GpuSerialGuard drop observed unexpected active count {prev_active}"
            );
        }
        drop(inner_guard);
    }
}

/// Deterministic two-thread contention check verifying that [`GpuSerialGuard::acquire`] blocks a
/// concurrent caller until the active guard drops.
pub(crate) fn verify_gpu_serial_guard_mutual_exclusion() {
    let phase = AtomicUsize::new(PHASE_MAIN_HOLDING);
    let worker_ready = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let guard_main = GpuSerialGuard::acquire();
        let handle = scope.spawn(|| {
            worker_ready.store(true, Ordering::SeqCst);
            let guard_worker = GpuSerialGuard::acquire();
            assert_eq!(
                phase.load(Ordering::SeqCst),
                PHASE_MAIN_RELEASING,
                "GpuSerialGuard must block concurrent threads until the active guard drops"
            );
            phase.store(PHASE_WORKER_ACQUIRED, Ordering::SeqCst);
            guard_worker.assert_held();
            drop(guard_worker);
        });
        while !worker_ready.load(Ordering::SeqCst) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(SERIAL_CONTENTION_HOLD_MS));
        assert_eq!(
            phase.load(Ordering::SeqCst),
            PHASE_MAIN_HOLDING,
            "Concurrent worker bypassed GpuSerialGuard while main thread held the lock"
        );
        guard_main.assert_held();
        phase.store(PHASE_MAIN_RELEASING, Ordering::SeqCst);
        drop(guard_main);
        handle
            .join()
            .expect("GpuSerialGuard contention worker thread must succeed");
    });
    assert_eq!(phase.load(Ordering::SeqCst), PHASE_WORKER_ACQUIRED);
}

pub(crate) fn real_weights_enabled() -> bool {
    match std::env::var(ENV_TEST_REAL_WEIGHTS) {
        Ok(val) => val == ENV_VAL_TRUE,
        Err(_err) => false,
    }
}

pub(crate) fn require_gpu_enabled() -> bool {
    match std::env::var(ENV_REQUIRE_GPU) {
        Ok(val) => val == ENV_VAL_TRUE,
        Err(_err) => false,
    }
}

pub(crate) fn models_root_dir() -> PathBuf {
    if let Some(base_os) = std::env::var_os(ENV_TEST_MODELS_DIR) {
        let base_dir = base_os.to_string_lossy();
        if !base_dir.trim().is_empty() {
            return PathBuf::from(base_dir.as_ref());
        }
    }
    PathBuf::from(MODELS_REL_ROOT)
}

fn has_available_checkpoint(dir: &Path) -> bool {
    dir.is_dir()
        && (dir.join(MODEL_SAFETENSORS_FILENAME).is_file()
            || dir.join(MODEL_SAFETENSORS_INDEX_FILENAME).is_file())
}

pub(crate) fn resolve_checkpoint_candidates(
    env_specific: Option<&str>,
    candidate_subdirs: &[&str],
) -> Option<PathBuf> {
    if let Some(var_name) = env_specific
        && let Some(explicit_os) = std::env::var_os(var_name)
    {
        let explicit = explicit_os.to_string_lossy();
        if !explicit.trim().is_empty() {
            let explicit_path = PathBuf::from(explicit.as_ref());
            if has_available_checkpoint(&explicit_path) {
                return Some(explicit_path);
            }
        }
    }
    let root = models_root_dir();
    for subdir in candidate_subdirs {
        let candidate = root.join(subdir);
        if has_available_checkpoint(&candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Select the hardware GPU compute device (`FLM_TEST_DEVICE` override or auto Vulkan/WGPU cascade),
/// strictly forbidding `CpuDevice` fallback when `FLM_REQUIRE_GPU=1` (and forbidding multi-billion
/// scalar CPU rollouts per `LOOP.md` Gate 7).
pub(crate) fn select_test_gpu_device(
    serial: &GpuSerialGuard,
) -> flm_common::Result<Arc<dyn ComputeDevice>> {
    serial.assert_held();
    let requested_device =
        std::env::var_os(ENV_TEST_DEVICE).map(|v| v.to_string_lossy().into_owned());
    let device = flm_engine::device::select_compute_device_by_name(requested_device.as_deref())?;
    let backend = flm_engine::backend_kind_of(device.as_ref());
    assert!(
        backend != DeviceBackendKind::Cpu && !device.as_any().is::<CpuDevice>(),
        "Real-model GPU inference requires a hardware GPU backend (got {backend:?}); scalar CPU rollout is forbidden"
    );
    if require_gpu_enabled() && requested_device.as_deref() != Some("wgpu") {
        assert_eq!(
            device.backend_kind(),
            BackendKind::Vulkan,
            "FLM_REQUIRE_GPU=1 expected BackendKind::Vulkan, got {:?} ({})",
            device.backend_kind(),
            device.name()
        );
    }
    Ok(device)
}

pub(crate) fn greedy_generation_config(max_new_tokens: usize) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens: Some(max_new_tokens),
        temperature: f64::from(GREEDY_TEMP),
        top_k: 1,
        top_p: 1.0,
        repetition_penalty: None,
        eos_token_id: None,
    }
}

/// Run single-line raw completion, stopping at the first newline (`'\n'`), sentence period (`'.'`),
/// or clause boundary (`','`) once the expected answer entity has been emitted.
pub(crate) fn generate_single_line_completion(
    engine: &Engine,
    prompt: &str,
    cfg: &GenerationConfig,
) -> flm_common::Result<String> {
    let mut accumulated = String::new();
    let raw = engine.generate_stream(
        prompt,
        Some(cfg),
        cfg.max_new_tokens,
        None,
        true,
        |piece, _token_id| {
            accumulated.push_str(piece);
            let trimmed = accumulated.trim();
            let done = !trimmed.is_empty()
                && (trimmed.contains('\n')
                    || trimmed.ends_with('.')
                    || (accumulated.contains(EXPECTED_PARIS) && trimmed.ends_with(',')));
            Ok(!done)
        },
    )?;
    let first_line = match raw.lines().find(|line| !line.trim().is_empty()) {
        Some(line) => line.trim_end().trim_end_matches(','),
        None => raw.trim_end().trim_end_matches(','),
    };
    Ok(first_line.to_owned())
}

/// Stream a `ThinkingOption::On` response that may emit `<think>...</think>` reasoning before the
/// final user-visible answer, stopping once the post-thinking answer finishes its first sentence.
pub(crate) fn generate_thinking_chat_answer(
    engine: &Engine,
    prompt: &str,
    max_new_tokens: usize,
) -> flm_common::Result<String> {
    let cfg = greedy_generation_config(max_new_tokens);
    let mut accumulated = String::new();
    let raw = engine.generate_stream(
        prompt,
        Some(&cfg),
        Some(max_new_tokens),
        None,
        true,
        |piece, _token_id| {
            accumulated.push_str(piece);
            if let Some((_reasoning, post)) = accumulated.split_once(THINK_CLOSE_TAG) {
                let post_trimmed = post.trim();
                let done = !post_trimmed.is_empty()
                    && (post_trimmed.contains('\n') || post_trimmed.ends_with('.'));
                return Ok(!done);
            }
            Ok(true)
        },
    )?;
    let visible = match raw.split_once(THINK_CLOSE_TAG) {
        Some((_reasoning, post)) => post.trim(),
        None => raw.trim(),
    };
    Ok(visible.to_owned())
}

pub(crate) fn build_test_quant_linear(
    in_features: usize,
    out_features: usize,
    group_size: usize,
    seed_offset: u32,
) -> (QuantLinear, Vec<f32>, Vec<f32>) {
    let words_per_row = in_features.div_euclid(QUANT_WORDS_DIVISOR);
    let groups_per_row = in_features.div_euclid(group_size);
    let total_words = out_features * words_per_row;
    let total_groups = out_features * groups_per_row;
    let w_q: Vec<u32> = (0..total_words)
        .map(|i| {
            let i_u32 = match u32::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            QUANT_BASE_WORD.wrapping_add(i_u32.wrapping_mul(seed_offset))
        })
        .collect();
    let scales_f32: Vec<f32> = (0..total_groups)
        .map(|i| {
            let rem = match u8::try_from(i % QUANT_SCALE_MOD).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            QUANT_SCALE_BASE + f32::from(rem) * QUANT_SCALE_STEP
        })
        .collect();
    let biases_f32: Vec<f32> = (0..total_groups)
        .map(|i| {
            let rem = match u8::try_from(i % QUANT_BIAS_MOD).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            QUANT_BIAS_BASE + f32::from(rem) * QUANT_BIAS_STEP
        })
        .collect();
    let scales_bf16: Vec<half::bf16> = scales_f32
        .iter()
        .copied()
        .map(half::bf16::from_f32)
        .collect();
    let biases_bf16: Vec<half::bf16> = biases_f32
        .iter()
        .copied()
        .map(half::bf16::from_f32)
        .collect();
    let scales_roundtrip: Vec<f32> = scales_bf16
        .iter()
        .copied()
        .map(half::bf16::to_f32)
        .collect();
    let biases_roundtrip: Vec<f32> = biases_bf16
        .iter()
        .copied()
        .map(half::bf16::to_f32)
        .collect();
    let ql = QuantLinear::new(
        in_features,
        out_features,
        group_size,
        w_q,
        scales_bf16,
        biases_bf16,
    );
    (ql, scales_roundtrip, biases_roundtrip)
}

pub(crate) fn assert_clean_english_output(model_label: &str, prompt: &str, output: &str) {
    assert!(
        !output.trim().is_empty(),
        "{model_label}: generated empty output for prompt {prompt:?}"
    );
    assert!(
        !output.contains(CHAR_REPLACEMENT),
        "{model_label}: output contains UTF-8 replacement character for prompt {prompt:?}: {output:?}"
    );
    assert!(
        !output.contains(CHAR_BYTE_LEVEL_SPACE),
        "{model_label}: output leaked raw byte-level BPE 'Ġ' marker for prompt {prompt:?}: {output:?}"
    );
    assert!(
        !output.contains(CHAR_METASPACE),
        "{model_label}: output leaked raw SentencePiece '▁' marker for prompt {prompt:?}: {output:?}"
    );
    assert!(
        !output.contains(LEAKED_THOUGHT_SUBSTR),
        "{model_label}: output leaked internal thought channel for prompt {prompt:?}: {output:?}"
    );
    assert!(
        !output.contains(CUTOFF_MATH_SUBSTR),
        "{model_label}: output contains multi-line continuation cutoff for prompt {prompt:?}: {output:?}"
    );
}

pub(crate) fn run_three_slice_ffi_flow(
    label: &str,
    gpu_engine: &Engine,
    chat_template: &ChatTemplate,
    greedy_cfg: &GenerationConfig,
) -> TestResult {
    flm_engine::warmup::warmup_engine(gpu_engine)?;
    let ffi_prompt = chat_template.render(
        &[
            ChatMessage::new(ChatRole::System, PROMPT_PERSONA_HELPFUL_ASSISTANT),
            ChatMessage::new(ChatRole::User, PROMPT_FRANCE_NO_PUNCT),
        ],
        true,
    )?;
    let ffi_tokens = gpu_engine.tokenizer.encode(&ffi_prompt, true)?;
    let total_end = ffi_tokens.len();
    assert!(
        total_end > SLICE_BOUNDARY_USER,
        "{label} 3-slice prompt must exceed {SLICE_BOUNDARY_USER} tokens, got {total_end}"
    );
    let sys_end = SLICE_BOUNDARY_SYS.min(total_end.saturating_sub(2));
    let user_end = SLICE_BOUNDARY_USER.min(total_end.saturating_sub(1));
    let stochastic_cfg = GenerationConfig {
        max_new_tokens: Some(MAX_NEW_TOKENS_SHORT),
        temperature: STOCHASTIC_TEMP,
        top_k: STOCHASTIC_TOP_K,
        top_p: STOCHASTIC_TOP_P,
        repetition_penalty: Some(STOCHASTIC_REP_PENALTY),
        eos_token_id: None,
    };
    let slices = [
        (0, sys_end, true),
        (sys_end, user_end, true),
        (user_end, total_end, false),
    ];
    for (mode_label, mode_cfg, is_greedy) in [
        ("greedy", greedy_cfg, true),
        ("stochastic", &stochastic_cfg, false),
    ] {
        let mut session = gpu_engine.create_session()?;
        let mut logits = vec![0.0_f32; gpu_engine.model.config.vocab_size];
        let opts = flm_engine::SamplingOptions::from_generation_config(
            mode_cfg,
            Some(STOCHASTIC_SEED),
            is_greedy,
        )
        .with_resolved_seed();
        session.set_sampling_options(opts.for_step(true, gpu_engine.first_token_greedy()));
        for (start, end, capture) in slices {
            gpu_engine.prefill(&ffi_tokens[start..end], &mut session, None, &mut logits)?;
            if capture && session.gpu_state.is_some() {
                let _slot = session.capture_device_anchor(&logits)?;
            }
        }
        session.sync_device_to_host_if_dirty()?;
        let mut gen_ids = Vec::with_capacity(MAX_NEW_TOKENS_SHORT);
        for step_idx in 0..MAX_NEW_TOKENS_SHORT {
            let step_opts = opts.for_step(step_idx == 0, gpu_engine.first_token_greedy());
            let hist = session.token_history.clone();
            let tok = session.sample_token_step_with_workspace(
                &mut logits,
                &hist,
                &step_opts,
                None,
                None,
            )?;
            if gpu_engine.tokenizer.is_eos(tok) {
                break;
            }
            gen_ids.push(tok);
            let text_so_far = gpu_engine.tokenizer.decode(&gen_ids, true)?;
            if text_so_far.trim().contains('\n') || text_so_far.trim().ends_with('.') {
                break;
            }
            session.set_sampling_options(opts.for_step(false, gpu_engine.first_token_greedy()));
            flm_engine::decode::decode_step(&gpu_engine.model, tok, &mut session, &mut logits)?;
        }
        let sliced_raw = gpu_engine.tokenizer.decode(&gen_ids, true)?;
        drop(session);
        drop(logits);
        eprintln!("[{label}] 3-slice {mode_label} out={sliced_raw:?}");
        assert_clean_english_output(label, &ffi_prompt, &sliced_raw);
        assert!(
            sliced_raw.contains(EXPECTED_PARIS),
            "{label} 3-slice {mode_label} response must mention 'Paris', got {sliced_raw:?}"
        );
    }
    Ok(())
}

pub(crate) fn run_multi_turn_gpu_chat(
    label: &str,
    gpu_engine: &Engine,
    chat_template: &ChatTemplate,
    cfg: &GenerationConfig,
    include_math_turn: bool,
) -> TestResult {
    let base_template = chat_template.clone().with_thinking(ThinkingOption::Off);
    let turn1_messages = [
        ChatMessage::new(ChatRole::System, PROMPT_PERSONA_HELPFUL_ASSISTANT),
        ChatMessage::new(ChatRole::User, PROMPT_TEST_CHAT),
    ];
    let turn1_prompt = base_template.render(&turn1_messages, true)?;
    let turn1_reply = generate_single_line_completion(gpu_engine, &turn1_prompt, cfg)?;
    assert_clean_english_output(label, &turn1_prompt, &turn1_reply);

    let turn2_messages = [
        ChatMessage::new(ChatRole::System, PROMPT_PERSONA_HELPFUL_ASSISTANT),
        ChatMessage::new(ChatRole::User, PROMPT_TEST_CHAT),
        ChatMessage::new(ChatRole::Assistant, turn1_reply.as_str()),
        ChatMessage::new(ChatRole::User, PROMPT_FRANCE_MULTI_TURN),
    ];
    let turn2_prompt = base_template.render(&turn2_messages, true)?;
    let turn2_out = generate_single_line_completion(gpu_engine, &turn2_prompt, cfg)?;
    assert_clean_english_output(label, &turn2_prompt, &turn2_out);
    assert!(
        turn2_out.contains(EXPECTED_PARIS),
        "{label} Turn 2 got {turn2_out:?}"
    );

    if include_math_turn {
        let turn3_messages = [
            ChatMessage::new(ChatRole::System, PROMPT_PERSONA_HELPFUL_ASSISTANT),
            ChatMessage::new(ChatRole::User, PROMPT_TEST_CHAT),
            ChatMessage::new(ChatRole::Assistant, turn1_reply.as_str()),
            ChatMessage::new(ChatRole::User, PROMPT_FRANCE_MULTI_TURN),
            ChatMessage::new(ChatRole::Assistant, turn2_out.as_str()),
            ChatMessage::new(ChatRole::User, PROMPT_MATH_CHAT),
        ];
        let turn3_prompt = base_template.render(&turn3_messages, true)?;
        let turn3_out = generate_single_line_completion(gpu_engine, &turn3_prompt, cfg)?;
        assert_clean_english_output(label, &turn3_prompt, &turn3_out);
        let math_lower = turn3_out.to_ascii_lowercase();
        assert!(
            turn3_out.contains(EXPECTED_FOUR) || math_lower.contains(EXPECTED_FOUR_WORD),
            "{label} Turn 3 got {turn3_out:?}"
        );
    }
    Ok(())
}

pub(crate) fn run_edge0_gpu_english_and_bench(
    serial: &GpuSerialGuard,
    label: &str,
    env_var: &str,
    candidates: &[&str],
) -> TestResult {
    serial.assert_held();
    if !real_weights_enabled() {
        return Ok(());
    }
    let Some(resolved_dir) = resolve_checkpoint_candidates(Some(env_var), candidates) else {
        assert!(
            !require_gpu_enabled(),
            "{label}: required checkpoint missing under {:?}",
            models_root_dir()
        );
        return Ok(());
    };
    let dir = resolved_dir.as_path();
    let dir_str = dir.to_string_lossy();

    let t_load = Instant::now();
    let device = select_test_gpu_device(serial)?;
    let backend = flm_engine::backend_kind_of(device.as_ref());
    let device_name = device.name().to_owned();
    let engine = Engine::load(device, dir)?;
    let pool_slots = engine.slot_pool.as_ref().map_or(0, |p| p.num_slots());
    eprintln!(
        "[{label} @ {dir_str}] Loaded Engine on backend={backend:?} ({device_name}) (layers={}, hidden={}, experts={}, top_k={}, softmax_routing={}, slots={}, fully_resident={}) in {:.2}s",
        engine.model.layers.len(),
        engine.model.config.hidden_size,
        engine.model.config.num_experts,
        engine.model.config.num_experts_per_tok,
        engine.model.config.is_softmax_routing(),
        pool_slots,
        engine.is_fully_resident,
        t_load.elapsed().as_secs_f64()
    );

    let prompt_ids = engine.tokenizer.encode(PROMPT_MOE_ENGLISH, true)?;
    let mut run_tok_per_sec = Vec::with_capacity(BENCH_RUN_COUNT);
    for run_idx in 0..BENCH_RUN_COUNT {
        let mut session = engine.create_session()?;
        let mut logits = vec![0.0_f32; engine.model.config.vocab_size];

        let t_prefill = Instant::now();
        engine.prefill(&prompt_ids, &mut session, None, &mut logits)?;
        let prefill_sec = t_prefill.elapsed().as_secs_f64();
        let prefill_tps = f64::from(match u32::try_from(prompt_ids.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) / prefill_sec.max(f64::EPSILON);
        assert!(
            session.gpu_state.is_some() && !session.force_cpu,
            "{label} prefill must execute on hardware GPU without CPU fallback"
        );

        let mut next_tok = flm_engine::sample_greedy(&logits)?;
        let mut generated_ids = Vec::with_capacity(BENCH_WARMUP_STEPS + BENCH_DECODE_STEPS);
        generated_ids.push(next_tok);

        for _ in 0..BENCH_WARMUP_STEPS {
            flm_engine::decode_step(&engine.model, next_tok, &mut session, &mut logits)?;
            next_tok = flm_engine::sample_greedy(&logits)?;
            generated_ids.push(next_tok);
        }

        let t_decode = Instant::now();
        for _ in 0..BENCH_DECODE_STEPS {
            flm_engine::decode_step(&engine.model, next_tok, &mut session, &mut logits)?;
            next_tok = flm_engine::sample_greedy(&logits)?;
            generated_ids.push(next_tok);
        }
        let decode_sec = t_decode.elapsed().as_secs_f64();
        let decode_tps = f64::from(match u32::try_from(BENCH_DECODE_STEPS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) / decode_sec.max(f64::EPSILON);
        run_tok_per_sec.push(decode_tps);

        engine.update_live_residency(&session);
        let decoded_text = engine.tokenizer.decode(&generated_ids, true)?;
        let gpu_prerouter_active = session
            .gpu_state
            .as_ref()
            .is_some_and(|g| g.prerouter.is_some());
        let residency_stats = session
            .coordinator
            .as_ref()
            .map(|c| c.residency().metrics());
        eprintln!(
            "[{label}] run={} prompt={} tok, prefill={:.2}s ({:.1} tok/s), decode={}/{:.2}s, tok/s={:.2}, gpu_prerouter={}, residency_stats={:?}\n  output={:?}",
            run_idx + 1,
            prompt_ids.len(),
            prefill_sec,
            prefill_tps,
            BENCH_DECODE_STEPS,
            decode_sec,
            decode_tps,
            gpu_prerouter_active,
            residency_stats,
            decoded_text
        );
        drop(session);
        drop(logits);
        assert_clean_english_output(label, PROMPT_MOE_ENGLISH, &decoded_text);
    }
    drop(engine);
    let count_f64 = f64::from(u32::try_from(run_tok_per_sec.len()).map_or(1, |v| v.max(1)));
    let mean_tps = run_tok_per_sec.iter().sum::<f64>() / count_f64;
    eprintln!(
        "[{label}] summary: cold={:.2} tok/s, warm={:.2} tok/s, mean={:.2} tok/s",
        run_tok_per_sec[0],
        run_tok_per_sec[run_tok_per_sec.len() - 1],
        mean_tps
    );
    Ok(())
}

const JSON_KEY_PROMPT: &str = "prompt";
const JSON_KEY_TOKENS: &str = "tokens";
const JSON_KEY_GREEDY_TOKENS: &str = "greedy_tokens";
const ERR_MISSING_PROMPT: &str = "missing prompt in golden_trace.json";
const ERR_MISSING_TOKENS: &str = "missing tokens in golden_trace.json";
const ERR_MISSING_GREEDY_TOKENS: &str = "missing greedy_tokens in golden_trace.json";
const ERR_EMPTY_LOGITS: &str = "empty logits";
const GOLDEN_TRACE_PREFIX_TOKENS: usize = 24;

pub(crate) fn verify_edge0_golden_trace(
    label: &str,
    engine: &Engine,
    trace_path: &Path,
) -> TestResult {
    let trace_bytes = std::fs::read(trace_path)?;
    let trace_json: serde_json::Value = serde_json::from_slice(&trace_bytes)?;
    let golden_prompt = trace_json
        .get(JSON_KEY_PROMPT)
        .and_then(serde_json::Value::as_str)
        .ok_or(ERR_MISSING_PROMPT)?;
    let golden_tokens: Vec<u32> = trace_json
        .get(JSON_KEY_TOKENS)
        .and_then(serde_json::Value::as_array)
        .ok_or(ERR_MISSING_TOKENS)?
        .iter()
        .filter_map(serde_json::Value::as_u64)
        .map(|v| u32::try_from(v).expect("token id fits in u32"))
        .collect();
    let golden_greedy_tokens: Vec<u32> = trace_json
        .get(JSON_KEY_GREEDY_TOKENS)
        .and_then(serde_json::Value::as_array)
        .ok_or(ERR_MISSING_GREEDY_TOKENS)?
        .iter()
        .take(GOLDEN_TRACE_PREFIX_TOKENS)
        .filter_map(serde_json::Value::as_u64)
        .map(|v| u32::try_from(v).expect("token id fits in u32"))
        .collect();

    let encoded = engine.tokenizer.encode(golden_prompt, true)?;
    assert_eq!(encoded, golden_tokens);
    let decoded_golden = engine.tokenizer.decode(&golden_greedy_tokens, true)?;
    assert_clean_english_output(label, golden_prompt, &decoded_golden);
    assert!(decoded_golden.contains(EXPECTED_EDGE0_GOLDEN_SUBSTR));

    let mut session = engine.create_session()?;
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
    engine.prefill(&golden_tokens, &mut session, None, &mut logits)?;
    assert!(session.gpu_state.is_some() && !session.force_cpu);
    assert!(logits.iter().all(|v| v.is_finite()));
    let top_token = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, _)| match u32::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .ok_or(ERR_EMPTY_LOGITS)?;
    assert_eq!(top_token, golden_greedy_tokens[0]);
    drop(session);
    drop(logits);

    let cfg = greedy_generation_config(MAX_NEW_TOKENS_BAILING);
    let out_gen = engine.generate(golden_prompt, Some(&cfg), Some(MAX_NEW_TOKENS_BAILING))?;
    assert_clean_english_output(label, golden_prompt, &out_gen);
    Ok(())
}
