#![forbid(unsafe_code)]
//! Prefill benchmark harness (`TODO L75.I.1`, `L179.E`):
//! Measures sequential (`M = 1`) vs batched (`ChunkedPrefill` / `qmm_small_m` / `gather_qmm_small_m`)
//! prefill throughput and memory-bandwidth efficiency on real checkpoints.

use std::{
    io::Write as _,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use flm_common::{Error, GenerationConfig};
use flm_engine::{
    Engine, PrefillChunkSize, prefill, prefill::ChunkedPrefill,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::ModelConfig;
use flm_ops::CpuDevice;
use flm_testkit::TinyModelSpec;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{ComputeDevice, vulkan::Context};

const ENV_BENCH_MODEL_DIR: &str = "FLM_BENCH_MODEL_DIR";
const ENV_BENCH_ALLOW_SYNTHETIC: &str = "FLM_BENCH_ALLOW_SYNTHETIC";
const ENV_BENCH_PP: &str = "FLM_BENCH_PP";
const ENV_VAL_ONE: &str = "1";
const ENV_VAL_TRUE: &str = "true";
const FLAG_ALLOW_SYNTHETIC: &str = "--allow-synthetic";
const FLAG_MODEL: &str = "--model";
const FLAG_MODEL_EQ: &str = "--model=";
const FLAG_PP: &str = "--pp";
const FLAG_PP_EQ: &str = "--pp=";
const FILE_CONFIG_JSON: &str = "config.json";
const SUBDIR_MODELS: &str = "models";
const WORKSPACE_MODELS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
const DEFAULT_REAL_MODELS: [&str; 2] = ["qwen3.5-0.8b", "edge0-8b"];
const SYNTHETIC_FALLBACK_MODELS: [&str; 3] = ["flm-tiny", "qwen3.5-0.8b", "edge0-8b"];
const SYNTHETIC_MODEL_LABEL: &str = "seeded-synthetic-tiny-moe";
const PROMPT_TEXT: &str =
    "Explain the architecture and memory bandwidth characteristics of batched transformer prefill.";
const DEFAULT_PROMPT_LEN: usize = 512;
const SINGLE_CHUNK_TOKENS: usize = 1;
const M4_BATCH_TOKENS: usize = 4;
const SYNTHETIC_EXPERTS: usize = 8;
const SYNTHETIC_TOP_K: usize = 2;
const SYNTHETIC_MAX_POS: usize = 1024;
const SYNTHETIC_SEED: u64 = 0x5EED_7511_BEEF_CAFE;
const MILLIS_PER_SEC: f64 = 1000.0;
const MIN_SECS_FLOOR: f64 = 1e-9;

#[derive(Debug, Default)]
struct PrefillBenchArgs {
    model_dir: Option<PathBuf>,
    allow_synthetic: bool,
    prompt_len: Option<usize>,
}

fn env_truthy(name: &str) -> bool {
    match std::env::var(name) {
        Ok(raw) => {
            let trimmed = raw.trim();
            trimmed == ENV_VAL_ONE || trimmed.eq_ignore_ascii_case(ENV_VAL_TRUE)
        }
        Err(err) => {
            tracing::trace!(env = name, error = %err, "env var not set");
            false
        }
    }
}

fn parse_bench_args() -> flm_common::Result<PrefillBenchArgs> {
    let mut out = PrefillBenchArgs {
        model_dir: match std::env::var(ENV_BENCH_MODEL_DIR) {
            Ok(val) if !val.trim().is_empty() => Some(PathBuf::from(val.trim())),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(error = %err, "FLM_BENCH_MODEL_DIR not set");
                None
            }
        },
        allow_synthetic: env_truthy(ENV_BENCH_ALLOW_SYNTHETIC),
        prompt_len: match std::env::var(ENV_BENCH_PP) {
            Ok(val) if !val.trim().is_empty() => Some(
                val.trim()
                    .parse::<usize>()
                    .map_err(|e| Error::Config(format!("invalid {ENV_BENCH_PP} '{val}': {e}")))?,
            ),
            Ok(_) => None,
            Err(err) => {
                tracing::trace!(error = %err, "FLM_BENCH_PP not set");
                None
            }
        },
    };

    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        if arg == FLAG_ALLOW_SYNTHETIC {
            out.allow_synthetic = true;
        } else if arg == FLAG_MODEL {
            let next = iter.next().ok_or_else(|| {
                Error::Config(format!("{FLAG_MODEL} requires a checkpoint directory path"))
            })?;
            out.model_dir = Some(PathBuf::from(next));
        } else if let Some(rest) = arg.strip_prefix(FLAG_MODEL_EQ) {
            out.model_dir = Some(PathBuf::from(rest));
        } else if arg == FLAG_PP {
            let next = iter
                .next()
                .ok_or_else(|| Error::Config(format!("{FLAG_PP} requires a token count")))?;
            out.prompt_len = Some(
                next.parse::<usize>()
                    .map_err(|e| Error::Config(format!("invalid {FLAG_PP} '{next}': {e}")))?,
            );
        } else if let Some(rest) = arg.strip_prefix(FLAG_PP_EQ) {
            out.prompt_len = Some(
                rest.parse::<usize>()
                    .map_err(|e| Error::Config(format!("invalid {FLAG_PP_EQ}{rest}: {e}")))?,
            );
        }
    }
    Ok(out)
}

fn is_valid_checkpoint_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join(FILE_CONFIG_JSON).is_file()
        && flm_safetensors::SafeTensors::has_weights_in_dir(dir)
}

fn try_resolve_candidate(raw: &Path) -> Option<PathBuf> {
    if is_valid_checkpoint_dir(raw) {
        return Some(raw.to_path_buf());
    }
    let rel_models = Path::new(SUBDIR_MODELS).join(raw);
    if is_valid_checkpoint_dir(&rel_models) {
        return Some(rel_models);
    }
    let ws_direct = Path::new(WORKSPACE_MODELS_DIR).join(raw);
    if is_valid_checkpoint_dir(&ws_direct) {
        return Some(ws_direct);
    }
    if let Some(name) = raw.file_name() {
        let ws_named = Path::new(WORKSPACE_MODELS_DIR).join(name);
        if is_valid_checkpoint_dir(&ws_named) {
            return Some(ws_named);
        }
    }
    None
}

fn init_bench_device(allow_synthetic: bool) -> flm_common::Result<(Arc<dyn ComputeDevice>, bool)> {
    match Context::builder()
        .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
        .build()
    {
        Ok(ctx) => {
            if !allow_synthetic && flm_engine::device::is_software_rasterizer(&ctx) {
                return Err(Error::Compute(format!(
                    "physical Vulkan GPU required for `prefill` bench, got software rasterizer '{}' (pass {FLAG_ALLOW_SYNTHETIC} or {ENV_BENCH_ALLOW_SYNTHETIC}=1 to opt in)",
                    ctx.name()
                )));
            }
            Ok((Arc::new(ctx), false))
        }
        Err(err) => {
            if !allow_synthetic {
                return Err(Error::Compute(format!(
                    "Vulkan device initialization failed for `prefill` bench (pass {FLAG_ALLOW_SYNTHETIC} or {ENV_BENCH_ALLOW_SYNTHETIC}=1 for synthetic CPU fallback): {err}"
                )));
            }
            tracing::warn!(
                error = %err,
                "Vulkan device unavailable in synthetic mode; falling back to CpuDevice"
            );
            Ok((Arc::new(CpuDevice::new()), true))
        }
    }
}

fn build_seeded_synthetic_engine(
    device: Arc<dyn ComputeDevice>,
    force_cpu: bool,
) -> flm_common::Result<Engine> {
    let spec = TinyModelSpec {
        num_experts: SYNTHETIC_EXPERTS,
        ..Default::default()
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.num_experts_per_tok = SYNTHETIC_TOP_K;
    config.max_position_embeddings = SYNTHETIC_MAX_POS;
    let model_spec = config.to_spec();
    config.cached_spec = Some(model_spec.clone());
    let model = build_seeded_random_model(device, &config, SYNTHETIC_SEED).with_spec(model_spec);
    let mut engine = Engine::new(
        Arc::new(model),
        Arc::new(BpeTokenizer::dummy()),
        GenerationConfig::default(),
    )?;
    if force_cpu {
        engine = engine.with_force_cpu(true);
    }
    Ok(engine)
}

fn load_prefill_bench_engine(
    args: &PrefillBenchArgs,
    device: Arc<dyn ComputeDevice>,
    force_cpu: bool,
) -> flm_common::Result<(Engine, String)> {
    if let Some(ref explicit) = args.model_dir {
        if let Some(resolved) = try_resolve_candidate(explicit) {
            let mut engine = Engine::load(Arc::clone(&device), &resolved)?;
            if force_cpu {
                engine = engine.with_force_cpu(true);
            }
            return Ok((engine, resolved.display().to_string()));
        }
        return Err(Error::Config(format!(
            "prefill benchmark checkpoint '{}' does not exist or is missing config.json / safetensors weights",
            explicit.display()
        )));
    }

    if !args.allow_synthetic {
        for cand in DEFAULT_REAL_MODELS {
            if let Some(resolved) = try_resolve_candidate(Path::new(cand)) {
                let engine = Engine::load(Arc::clone(&device), &resolved)?;
                return Ok((engine, resolved.display().to_string()));
            }
        }
        return Err(Error::Config(format!(
            "no real checkpoint found for `prefill` bench (checked {DEFAULT_REAL_MODELS:?} under '{SUBDIR_MODELS}' and '{WORKSPACE_MODELS_DIR}'); set {ENV_BENCH_MODEL_DIR} or pass {FLAG_ALLOW_SYNTHETIC}"
        )));
    }

    for cand in SYNTHETIC_FALLBACK_MODELS {
        if let Some(resolved) = try_resolve_candidate(Path::new(cand)) {
            let mut engine = Engine::load(Arc::clone(&device), &resolved)?;
            if force_cpu {
                engine = engine.with_force_cpu(true);
            }
            return Ok((engine, resolved.display().to_string()));
        }
    }

    let engine = build_seeded_synthetic_engine(device, force_cpu)?;
    Ok((engine, SYNTHETIC_MODEL_LABEL.to_owned()))
}

fn encode_bench_prompt(engine: &Engine, prompt_len: usize) -> flm_common::Result<Vec<u32>> {
    let vocab_u32 = u32::try_from(engine.model.config.vocab_size)
        .map_err(|e| Error::InvalidShape(format!("vocab_size overflowed u32: {e}")))?;
    let mut base: Vec<u32> = match engine.tokenizer.encode(PROMPT_TEXT, false) {
        Ok(ids) => ids.into_iter().filter(|&id| id < vocab_u32).collect(),
        Err(err) => {
            tracing::debug!(error = %err, "tokenizer encode unavailable; generating bounded IDs");
            Vec::new()
        }
    };
    if base.is_empty() {
        let span = vocab_u32.saturating_sub(2).max(1);
        for i in 0..prompt_len {
            let idx_u32 = u32::try_from(i).map_err(|e| Error::InvalidShape(e.to_string()))?;
            base.push((idx_u32 % span) + 1);
        }
    }
    let mut out = Vec::with_capacity(prompt_len);
    for i in 0..prompt_len {
        if let Some(&tok) = base.get(i % base.len()) {
            out.push(tok);
        }
    }
    Ok(out)
}

fn u64_to_f64_lossless(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

fn usize_to_f64_lossless(v: usize) -> flm_common::Result<f64> {
    let as_u64 = u64::try_from(v).map_err(|e| Error::InvalidShape(e.to_string()))?;
    Ok(u64_to_f64_lossless(as_u64))
}

fn run_prefill_benchmark() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_bench_args()?;
    let (device, force_cpu) = init_bench_device(args.allow_synthetic)?;
    let device_name = device.name().to_owned();
    let (engine, model_label) = load_prefill_bench_engine(&args, device, force_cpu)?;

    let requested_pp = match args.prompt_len {
        Some(len) => len.max(2),
        None => DEFAULT_PROMPT_LEN,
    };
    let prompt_len = requested_pp
        .min(engine.model.config.max_position_embeddings.max(2))
        .max(2);
    let prompt_tokens = encode_bench_prompt(&engine, prompt_len)?;

    let chunk_1 = PrefillChunkSize::new(SINGLE_CHUNK_TOKENS)?;
    let chunk_batched = PrefillChunkSize::new(prompt_len)?;

    let mut warmup_state = engine.create_session()?;
    let mut warmup_logits = vec![0.0_f32; engine.model.config.vocab_size];
    prefill(
        &engine.model,
        &prompt_tokens,
        &mut warmup_state,
        Some(chunk_batched),
        &mut warmup_logits,
    )?;

    let mut state_m1 = engine.create_session()?;
    let mut logits_m1 = vec![0.0_f32; engine.model.config.vocab_size];
    let t0 = Instant::now();
    prefill(
        &engine.model,
        &prompt_tokens,
        &mut state_m1,
        Some(chunk_1),
        &mut logits_m1,
    )?;
    let dt_m1 = t0.elapsed();

    let mut state_batched = engine.create_session()?;
    let mut logits_batched = vec![0.0_f32; engine.model.config.vocab_size];
    let t1 = Instant::now();
    prefill(
        &engine.model,
        &prompt_tokens,
        &mut state_batched,
        Some(chunk_batched),
        &mut logits_batched,
    )?;
    let dt_batched = t1.elapsed();

    if !logits_m1.iter().all(|v| v.is_finite())
        || !logits_m1.iter().any(|&v| v != 0.0)
        || !logits_batched.iter().all(|v| v.is_finite())
        || !logits_batched.iter().any(|&v| v != 0.0)
    {
        return Err(Error::Compute(
            "prefill benchmark produced non-finite or all-zero logits".to_owned(),
        )
        .into());
    }

    let m4_seq_bytes =
        ChunkedPrefill::estimate_weight_bytes_read(&engine.model, M4_BATCH_TOKENS, false);
    let m4_batched_bytes =
        ChunkedPrefill::estimate_weight_bytes_read(&engine.model, M4_BATCH_TOKENS, true).max(1);
    let prompt_f64 = usize_to_f64_lossless(prompt_len)?;
    let m1_elapsed_secs = dt_m1.as_secs_f64().max(MIN_SECS_FLOOR);
    let batched_elapsed_secs = dt_batched.as_secs_f64().max(MIN_SECS_FLOOR);
    let m1_latency_ms = m1_elapsed_secs * MILLIS_PER_SEC;
    let batched_latency_ms = batched_elapsed_secs * MILLIS_PER_SEC;
    let m1_tok_per_s = prompt_f64 / m1_elapsed_secs;
    let batched_tok_per_s = prompt_f64 / batched_elapsed_secs;
    let speedup = m1_elapsed_secs / batched_elapsed_secs;
    let ratio = u64_to_f64_lossless(m4_seq_bytes) / u64_to_f64_lossless(m4_batched_bytes);

    tracing::info!(
        model = %model_label,
        device = %device_name,
        prompt_len,
        m1_ms = m1_latency_ms,
        batched_ms = batched_latency_ms,
        m1_tok_per_s,
        batched_tok_per_s,
        speedup,
        ratio,
        "prefill M=1 vs ChunkedPrefill benchmark completed"
    );
    {
        let mut stdout = std::io::stdout().lock();
        writeln!(
            stdout,
            "prefill_bench model={model_label} device=\"{device_name}\" prompt_tokens={prompt_len} m1_ms={m1_latency_ms:.3} m1_tok_s={m1_tok_per_s:.2} batched_ms={batched_latency_ms:.3} batched_tok_s={batched_tok_per_s:.2} speedup={speedup:.3} weight_read_ratio={ratio:.3}"
        )?;
        stdout.flush()?;
    }
    Ok(())
}

#[test]
fn bench_prefill_m1_vs_chunked() -> Result<(), Box<dyn std::error::Error>> {
    run_prefill_benchmark()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_prefill_benchmark()
}
