//! Track `L160.B.2` (`B.57`–`B.60`), `L179.E`, & `L187.A` 4-Tier Performance Benchmark Suite:
//! - `flm bench tiers` (`B.57`): 4-tier (`qwen3.5-0.8b`, `qwen3.5-4b`, `edge0-8b`, `edge0-35b`) prefill, decode, and memory footprint matrix.
//! - `flm bench vision` (`B.58`): Multimodal `Qwen3_5` vision-language prefill, `2x2` spatial merger, and perceptual frame deduplication benchmark.
//! - `flm bench stream-moe` (`B.59`): Large-tier (`edge0-35b`) `ExecutionClass::S` streamed MoE under `512`–`4096 MiB` slot budgets vs `ExecutionClass::R`.
//! - `flm bench scheduler` (`B.60`): `SmartTierScheduler` auto-routing (`qwen3.5-0.8b` -> `qwen3.5-4b` / `edge0-8b` / `edge0-35b`), dynamic free-prefill upgrade, and `LCP` prefill coalescing benchmark.

mod vision;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use clap::Args;
use flm_common::{Error, ExecutionClass, GenerationConfig, Result};
use flm_engine::{
    Engine, SessionState,
    decode::{
        decode_step,
        replay::{
            dispatches_recorded_last_step, is_decode_replay_enabled, reset_decode_replay_cache,
            set_decode_replay_enabled,
        },
    },
    prefill, sample_greedy,
    state_machine::drivers::build_seeded_random_model,
    warmup::warmup_engine,
};
use flm_model::ModelConfig;
use flm_ops::CpuDevice;
use flm_tokenizer::BpeTokenizer;
use gpu_compute::{
    ComputeDevice,
    device::{
        PipelineTrackingDevice, mark_warmup_complete, pipeline_compiles_total,
        reset_pipeline_compiles_total, reset_warmup_complete,
    },
};
use serde::{Deserialize, Serialize};
pub use vision::{BenchVisionArgs, VisionBenchEntry, VisionTiersBenchReport, run_bench_vision};

pub use super::four_tier_stream_scheduler::{
    BenchSchedulerArgs, BenchStreamMoeArgs, DEFAULT_SCHEDULER_SHARED_PREFIX_TOKENS,
    SmartTierSchedulerBenchReport, StreamMoeBudgetEntry, StreamMoeBudgetsReport,
    run_bench_scheduler, run_bench_scheduler_with_prefix_len, run_bench_stream_moe,
};
use super::{
    MeasurementProvenanceRecord, SamplingPlan, Statistic, collect_mpr,
    compute_hit_rate_distribution, probe_thermal_state, resolve_operating_point_for_engine,
};
use crate::{
    backend::{BackendKind, FILE_CONFIG_JSON, derive_execution_plan_for_engine},
    rusage::get_peak_rss_bytes,
};

pub(super) const DEFAULT_FOUR_TIERS_CSV: &str = "qwen3.5-0.8b,qwen3.5-4b,edge0-8b,edge0-35b";
pub(super) const MILLIS_PER_SEC: f64 = 1000.0;
const BYTES_PER_MIB_F64: f64 = 1_048_576.0;
pub(super) const MIN_ELAPSED_SECS_FLOOR: f64 = 1e-9;
const DEFAULT_PREFILL_LEN: usize = 32;
const DEFAULT_DECODE_STEPS: usize = 8;
const MIN_PREFILL_LEN: usize = 4;
const MIN_DECODE_STEPS: usize = 2;
const WARMUP_MIN_CONTEXT_LEN: usize = 512;
const WARMUP_MAX_CONTEXT_LEN: usize = 2048;
const WARMUP_MAX_PREFILL_LEN: usize = 256;
const BENCH_SUITE_PROMPT: &str =
    "Explain the architecture and memory hierarchy of mixture-of-experts transformer inference.";
const SYNTH_MODEL_DIR_LABEL: &str = "synthetic-tier-fixture";
const SAMPLE_UNIT_TIER: &str = "tier-benchmark";

const QWEN3_5_TINY_SYNTH_JSON: &str = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4},"text_config":{"hidden_size":128,"num_hidden_layers":4,"vocab_size":256,"max_position_embeddings":4096,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"full_attention_interval":4,"linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_value_head_dim":32,"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;

const QWEN3_5_SMALL_SYNTH_JSON: &str = r#"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","quantization":{"group_size":64,"bits":4},"text_config":{"hidden_size":128,"num_hidden_layers":4,"vocab_size":256,"max_position_embeddings":4096,"intermediate_size":384,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":32,"full_attention_interval":4,"linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_num_key_heads":4,"linear_num_value_heads":4,"linear_value_head_dim":32,"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;

pub(super) const EDGE0_8B_MEDIUM_SYNTH_JSON: &str = r#"{"architectures":["FlmForCausalLM"],"attention_dropout":0.0,"dtype":"bfloat16","embedding_dropout":0.0,"eos_token_id":255,"first_k_dense_replace":1,"group_norm_size":1,"head_dim":32,"hidden_size":64,"hidden_act":"silu","initializer_range":0.02,"intermediate_size":128,"kda_lower_bound":-5.0,"kda_safe_gate":false,"kv_lora_rank":64,"layer_group_size":4,"linear_silu":true,"max_position_embeddings":4096,"moe_intermediate_size":128,"moe_shared_expert_intermediate_size":128,"moe_router_enable_expert_bias":true,"n_group":2,"no_kda_lora":false,"norm_topk_prob":false,"num_attention_heads":2,"num_experts":8,"num_experts_per_tok":2,"num_hidden_layers":4,"num_key_value_heads":2,"num_shared_experts":1,"output_dropout":0.0,"pad_token_id":0,"partial_rotary_factor":0.5,"q_lora_rank":64,"qk_head_dim":32,"qk_nope_head_dim":16,"qk_rope_head_dim":16,"rms_norm_eps":1e-05,"rope_interleave":true,"rope_theta":10000.0,"rotary_dim":16,"routed_scaling_factor":2.5,"router_dtype":"bfloat16","score_function":"sigmoid","short_conv_kernel_size":4,"tie_word_embeddings":false,"topk_group":2,"topk_method":"group_limited_greedy","up_proj_norm":false,"use_bias":false,"use_cache":false,"use_qk_norm":true,"v_head_dim":32,"vocab_size":256,"quantization":{"group_size":64,"bits":4,"mode":"affine"}}"#;

const QWEN3_6_35B_LARGE_SYNTH_JSON: &str = r#"{"architectures":["Qwen3_6_35BForConditionalGeneration"],"model_type":"qwen3_6_35b","quantization":{"group_size":64,"bits":4},"text_config":{"hidden_size":128,"num_hidden_layers":4,"vocab_size":256,"max_position_embeddings":4096,"intermediate_size":256,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"num_experts":8,"num_experts_per_tok":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"full_attention_interval":4,"linear_conv_kernel_dim":4,"linear_key_head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_value_head_dim":32,"rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}}}"#;

const SYNTH_SEED_TINY: u64 = 0xA160_0001;
const SYNTH_SEED_SMALL: u64 = 0xA160_0002;
const SYNTH_SEED_MEDIUM: u64 = 0xA160_0003;
const SYNTH_SEED_LARGE: u64 = 0xA160_0004;

/// CLI arguments for `flm bench tiers` (`B.57` / `L160.B.2` / `L179.E`).
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct BenchTiersArgs {
    /// Comma-separated model tier aliases or checkpoint directory paths (`qwen3.5-0.8b,qwen3.5-4b,edge0-8b,edge0-35b`).
    #[arg(long, default_value = DEFAULT_FOUR_TIERS_CSV)]
    pub models: String,
    /// Optional output path for the Measurement Provenance Record JSON (`benches/mpr/four_tier_perf_matrix_mpr.json`).
    #[arg(long = "out-json", visible_alias = "out-mpr", value_name = "PATH")]
    pub out_json: Option<PathBuf>,
    /// Prefill sequence length in tokens.
    #[arg(long, default_value_t = DEFAULT_PREFILL_LEN)]
    pub pp: usize,
    /// Autoregressive decode steps.
    #[arg(long, default_value_t = DEFAULT_DECODE_STEPS)]
    pub tg: usize,
    /// Explicitly allow synthetic tiny tier configurations when model directories or GPU are absent (for tests).
    #[arg(long = "allow-synthetic", default_value_t = false)]
    pub allow_synthetic: bool,
}

/// Per-tier benchmark entry in [`FourTierPerfMatrixReport`] (`B.57`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TierPerfEntry {
    /// Curated tier alias (`qwen3.5-0.8b`, `qwen3.5-4b`, `edge0-8b`, `edge0-35b`).
    pub tier_alias: String,
    /// Architecture identifier (`qwen3`, `bailing`, `qwen3_6_35b`).
    pub arch_id: String,
    /// Prefill sequence length evaluated.
    pub prefill_tokens: usize,
    /// Decode tokens evaluated.
    pub decode_tokens: usize,
    /// Measured prefill throughput (`tokens/s`).
    pub prefill_tok_per_s: f64,
    /// Measured time-to-first-token (`ms`).
    pub ttft_ms: f64,
    /// Measured decode throughput (`tokens/s`).
    pub decode_tok_per_s: f64,
    /// Measured time-between-tokens (`ms`).
    pub tbt_ms: f64,
    /// Pipeline compiles observed after warmup (`0` required).
    pub warm_pipeline_compiles: u64,
    /// Whether `DecodeReplayCache` secondary command buffer replay hit on step 2+ (`0` new dispatches recorded).
    pub decode_replay_hit: bool,
    /// Maximum CPU-GPU host blocking fence waits per decode step (`1` required on GPU).
    pub host_blocking_waits_per_step: u32,
    /// Peak resident memory (`MiB`).
    pub peak_rss_mib: f64,
}

/// Complete report emitted by `flm bench tiers` (`B.57`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FourTierPerfMatrixReport {
    /// Complete Measurement Provenance Record (`§9.11.2`).
    pub mpr: MeasurementProvenanceRecord,
    /// Measured per-tier rows.
    pub tiers: Vec<TierPerfEntry>,
}

pub(super) fn u64_to_f64_lossless(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

pub(super) fn usize_to_f64_lossless(v: usize) -> f64 {
    let as_u64 = match u64::try_from(v) {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(error = %err, v, "usize exceeded u64 in usize_to_f64_lossless");
            u64::MAX
        }
    };
    u64_to_f64_lossless(as_u64)
}

pub(super) fn has_real_checkpoint(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join(FILE_CONFIG_JSON).is_file()
        && flm_safetensors::SafeTensors::has_weights_in_dir(dir)
}

pub(super) fn require_real_checkpoint_dir(alias: &str) -> Result<PathBuf> {
    let trimmed = alias.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed.eq_ignore_ascii_case(BackendKind::Auto.as_str())
    {
        return Err(Error::Config(
            "model checkpoint identifier must not be empty".to_owned(),
        ));
    }
    let resolved = crate::backend::resolve_model_dir(Path::new(trimmed));
    if has_real_checkpoint(&resolved) {
        return Ok(resolved);
    }
    Err(Error::Config(format!(
        "model checkpoint directory not found or missing safetensors weights for '{trimmed}' (resolved '{}'); install the checkpoint locally or pass --allow-synthetic in tests",
        resolved.display()
    )))
}

pub(super) fn resolve_bench_backend(
    backend: BackendKind,
    allow_synthetic: bool,
) -> Result<BackendKind> {
    if backend == BackendKind::Cpu {
        return Ok(BackendKind::Cpu);
    }
    match crate::backend::init_context(backend) {
        Ok(dev) => {
            let actual = crate::backend::backend_kind_of(dev.as_ref());
            if !allow_synthetic {
                if actual == BackendKind::Cpu {
                    return Err(Error::Compute(
                        "physical GPU backend required for benchmark (auto-detection resolved to CPU); pass --backend cpu or --allow-synthetic explicitly".to_owned(),
                    ));
                }
                if flm_engine::device::is_software_rasterizer(dev.as_ref()) {
                    return Err(Error::Compute(format!(
                        "physical hardware GPU required for benchmark, got software rasterizer '{}'; pass --backend cpu or --allow-synthetic explicitly",
                        dev.name()
                    )));
                }
            }
            Ok(actual)
        }
        Err(err) => {
            if !allow_synthetic {
                return Err(err);
            }
            tracing::warn!(
                error = %err,
                requested = backend.as_str(),
                "GPU backend unavailable in --allow-synthetic mode; falling back to CpuDevice"
            );
            Ok(BackendKind::Cpu)
        }
    }
}

pub(super) fn encode_prompt_to_length(engine: &Engine, target_len: usize) -> Result<Vec<u32>> {
    let vocab_size = engine.model.config.vocab_size;
    if vocab_size == 0 {
        return Err(Error::InvalidShape(
            "model vocab_size must be > 0 for benchmark prompt encoding".to_owned(),
        ));
    }
    let vocab_u32 = u32::try_from(vocab_size)
        .map_err(|e| Error::InvalidShape(format!("vocab_size overflowed u32: {e}")))?;
    let needed = target_len.max(1);
    let mut base: Vec<u32> = match engine.tokenizer.encode(BENCH_SUITE_PROMPT, false) {
        Ok(ids) => ids.into_iter().filter(|&id| id < vocab_u32).collect(),
        Err(err) => {
            tracing::debug!(error = %err, "tokenizer encode unavailable; generating bounded token sequence");
            Vec::new()
        }
    };
    if base.is_empty() {
        let span = vocab_u32.saturating_sub(2).max(1);
        for idx in 0..needed {
            let step_u32 = u32::try_from(idx).map_err(|e| Error::InvalidShape(e.to_string()))?;
            let id = if vocab_u32 > 1 {
                (step_u32 % span) + 1
            } else {
                0
            };
            base.push(id);
        }
    }
    let mut out = Vec::with_capacity(needed);
    for idx in 0..needed {
        if let Some(&tok) = base.get(idx % base.len()) {
            out.push(tok);
        }
    }
    Ok(out)
}

pub(super) fn build_tier_synth_config(alias: &str) -> Result<(ModelConfig, u64)> {
    match alias.trim() {
        "qwen3.5-0.8b" => Ok((
            ModelConfig::from_json_str(QWEN3_5_TINY_SYNTH_JSON)?,
            SYNTH_SEED_TINY,
        )),
        "qwen3.5-4b" => Ok((
            ModelConfig::from_json_str(QWEN3_5_SMALL_SYNTH_JSON)?,
            SYNTH_SEED_SMALL,
        )),
        "edge0-8b" => Ok((
            ModelConfig::from_json_str(EDGE0_8B_MEDIUM_SYNTH_JSON)?,
            SYNTH_SEED_MEDIUM,
        )),
        "edge0-35b" => Ok((
            ModelConfig::from_json_str(QWEN3_6_35B_LARGE_SYNTH_JSON)?,
            SYNTH_SEED_LARGE,
        )),
        other => Err(Error::Config(format!(
            "unsupported tier alias '{other}'; expected one of {DEFAULT_FOUR_TIERS_CSV}"
        ))),
    }
}

/// Releases OS `mmap` page cache, replay buffers, and transient device caches before dropping `engine`
/// so sequential benchmark tiers never retain prior-model UMA/VRAM footprints (`L187.A`).
pub(super) fn reclaim_and_drop_tier_engine(engine: Engine) {
    let mut reclaimed_page_bytes = engine.model.release_safetensors_page_cache();
    if let Some(ref store) = engine.model.expert_store {
        reclaimed_page_bytes = reclaimed_page_bytes.saturating_add(store.release_page_cache());
    }
    match engine.model.cached_gpu_decode_state.lock() {
        Ok(mut cached_gpu) => *cached_gpu = None,
        Err(poisoned) => *poisoned.into_inner() = None,
    }
    prefill::clear_gemma4_prefill_batch_pool();
    reset_decode_replay_cache();
    let device_ctx = Arc::clone(&engine.model.context);
    drop(engine);
    device_ctx.reset_transient_caches();
    tracing::debug!(
        reclaimed_page_bytes,
        "released tier engine safetensors page cache and transient GPU buffers"
    );
}

fn warmup_tier_engine(engine: &Engine, prompt_tokens: &[u32], total_seq_len: usize) -> Result<()> {
    warmup_engine(engine)?;
    let model = &engine.model;
    let mut state = engine.create_session()?;
    if !state.force_cpu {
        let cap = total_seq_len.max(
            model
                .config
                .max_position_embeddings
                .clamp(WARMUP_MIN_CONTEXT_LEN, WARMUP_MAX_CONTEXT_LEN),
        );
        state.ensure_gpu_capacity(model, cap)?;
    }
    let mut logits = vec![0.0_f32; model.config.vocab_size];
    let warm_len = prompt_tokens.len().clamp(1, WARMUP_MAX_PREFILL_LEN);
    if let Some(warm_slice) = prompt_tokens.get(..warm_len) {
        prefill(
            model,
            warm_slice,
            &mut state,
            Some(engine.prefill_chunk_size),
            &mut logits,
        )?;
    }
    let first_tok = match state.last_sampled_token {
        Some(t) => t,
        None => sample_greedy(&logits)?,
    };
    decode_step(model, first_tok, &mut state, &mut logits)?;
    state.detach_device_state();
    drop(state);
    let warm_replay_hit = measure_decode_replay_hit(engine, prompt_tokens, &mut logits)?;
    tracing::trace!(warm_replay_hit, "completed warmup decode replay probe");
    mark_warmup_complete();
    Ok(())
}

pub(super) const fn sample_session_hits_misses(session: &SessionState) -> (u64, u64) {
    let mut hits = 0_u64;
    let mut misses = 0_u64;
    if let Some(coord) = session.coordinator.as_ref() {
        let m = coord.residency().metrics();
        hits = hits.saturating_add(m.cache_hits);
        misses = misses.saturating_add(m.cache_misses);
    } else if let Some(res) = session.residency.as_ref() {
        let m = res.metrics();
        hits = hits.saturating_add(m.cache_hits);
        misses = misses.saturating_add(m.cache_misses);
    }
    (hits, misses)
}

pub(super) fn reset_session_residency_metrics(session: &mut SessionState) {
    if let Some(res) = session.residency.as_mut() {
        res.reset_metrics();
    }
    if let Some(coord) = session.coordinator.as_mut() {
        coord.residency_mut().reset_metrics();
        coord.sync_to_shared_residency();
    }
}

pub(super) struct SuiteMprContext<'a> {
    pub model_dir: &'a Path,
    pub token_deltas: &'a [(u64, u64)],
    pub resident_or_dense: bool,
    pub sample_count: u32,
    pub sample_unit: &'a str,
}

pub(super) fn build_suite_mpr(
    engine: &Engine,
    backend: BackendKind,
    ctx: &SuiteMprContext<'_>,
) -> Result<MeasurementProvenanceRecord> {
    let thermal_pre = probe_thermal_state();
    let plan = derive_execution_plan_for_engine(engine, None)?;
    let measured_h = compute_hit_rate_distribution(ctx.token_deltas, ctx.resident_or_dense);
    let op = resolve_operating_point_for_engine(engine, &plan, None, false, measured_h);
    let sampling = SamplingPlan {
        warmup_count: 1,
        sample_count: ctx.sample_count.max(1),
        sample_unit: ctx.sample_unit.to_owned(),
        headline_statistic: Statistic::Median,
    };
    let thermal_post = probe_thermal_state();
    let mut mpr = collect_mpr(
        engine,
        backend,
        ctx.model_dir,
        op,
        sampling,
        thermal_pre,
        thermal_post,
    );
    if mpr.invocation.command.starts_with('/') {
        let rest = match mpr.invocation.command.split_once(' ') {
            Some((_, tail)) => tail,
            None => "",
        };
        mpr.invocation.command = if rest.is_empty() {
            mpr.invocation.binary_path.clone()
        } else {
            format!("{} {rest}", mpr.invocation.binary_path)
        };
    }
    Ok(mpr)
}

pub(super) fn write_json_if_requested<T: Serialize>(
    report: &T,
    out_json: Option<&Path>,
    print_json: bool,
) -> Result<()> {
    let serialized = serde_json::to_string_pretty(report)
        .map_err(|e| Error::Config(format!("failed serializing benchmark report: {e}")))?;
    if let Some(path) = out_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                Error::Config(format!(
                    "failed creating directory {}: {e}",
                    parent.display()
                ))
            })?;
        }
        std::fs::write(path, &serialized)
            .map_err(|e| Error::Config(format!("failed writing {}: {e}", path.display())))?;
    }
    if print_json && !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!("{serialized}"));
    }
    Ok(())
}

struct DecodeReplayGuard(bool);

impl Drop for DecodeReplayGuard {
    fn drop(&mut self) {
        set_decode_replay_enabled(self.0);
    }
}

pub(super) fn load_or_build_tier_engine(
    alias: &str,
    resolved_backend: BackendKind,
    allow_synthetic: bool,
) -> Result<(Engine, PathBuf)> {
    let direct_path = Path::new(alias.trim());
    if !allow_synthetic {
        let resolved_dir = require_real_checkpoint_dir(alias)?;
        let engine = crate::backend::load_engine_with_slots(
            &resolved_dir,
            None,
            resolved_backend,
            false,
            None,
        )?;
        if resolved_backend != BackendKind::Cpu
            && flm_engine::device::is_software_rasterizer(engine.model.context.as_ref())
        {
            return Err(Error::Compute(format!(
                "physical hardware GPU required for `flm bench tiers`, got software rasterizer '{}'",
                engine.model.context.name()
            )));
        }
        return Ok((engine, resolved_dir));
    }
    if has_real_checkpoint(direct_path) {
        let engine = crate::backend::load_engine_with_slots(
            direct_path,
            None,
            resolved_backend,
            false,
            None,
        )?;
        return Ok((engine, direct_path.to_path_buf()));
    }
    let (cfg, seed) = match build_tier_synth_config(alias) {
        Ok(pair) => pair,
        Err(synth_err) => {
            let resolved_dir = crate::backend::resolve_model_dir(direct_path);
            if has_real_checkpoint(&resolved_dir) {
                let engine = crate::backend::load_engine_with_slots(
                    &resolved_dir,
                    None,
                    resolved_backend,
                    false,
                    None,
                )?;
                return Ok((engine, resolved_dir));
            }
            return Err(synth_err);
        }
    };
    let spec = cfg.to_spec();
    let raw_dev: Arc<dyn ComputeDevice> = match crate::backend::init_context(resolved_backend) {
        Ok(dev) => dev,
        Err(err) => {
            tracing::warn!(error = %err, "GPU context unavailable in synthetic tier bench; using CpuDevice");
            Arc::new(CpuDevice::new())
        }
    };
    let tracking_dev: Arc<dyn ComputeDevice> = Arc::new(PipelineTrackingDevice::new(raw_dev));
    let force_cpu = resolved_backend == BackendKind::Cpu
        || crate::backend::backend_kind_of(tracking_dev.as_ref()) == BackendKind::Cpu;
    let model = build_seeded_random_model(tracking_dev, &cfg, seed).with_spec(spec);
    let mut engine = Engine::new(
        Arc::new(model),
        Arc::new(BpeTokenizer::dummy()),
        GenerationConfig::default(),
    )?;
    if force_cpu {
        engine = engine.with_force_cpu(true);
    }
    Ok((engine, PathBuf::from(SYNTH_MODEL_DIR_LABEL)))
}

struct SingleTierOutcome {
    entry: TierPerfEntry,
    mpr: MeasurementProvenanceRecord,
}

fn measure_decode_replay_hit(
    engine: &Engine,
    prompt_tokens: &[u32],
    logits: &mut [f32],
) -> Result<bool> {
    let is_replay_gpu = !engine.force_cpu
        && matches!(
            engine.model.context.backend_kind(),
            gpu_compute::BackendKind::Vulkan | gpu_compute::BackendKind::Wgpu
        );
    if !is_replay_gpu {
        return Ok(false);
    }
    let prev_enabled = is_decode_replay_enabled();
    set_decode_replay_enabled(true);
    let _guard = DecodeReplayGuard(prev_enabled);
    reset_decode_replay_cache();
    let mut replay_state = if engine.slot_pool.is_some() {
        engine.create_session()?
    } else {
        SessionState::for_model(&engine.model)
    };
    replay_state.set_sampling_options(flm_engine::SamplingOptions {
        temperature: 0.0,
        greedy: true,
        ..Default::default()
    });
    let seed_tok = prompt_tokens.first().copied().unwrap_or(1);
    decode_step(&engine.model, seed_tok, &mut replay_state, logits)?;
    let next_tok = match replay_state.last_sampled_token {
        Some(t) => t,
        None => sample_greedy(logits)?,
    };
    decode_step(&engine.model, next_tok, &mut replay_state, logits)?;
    replay_state.detach_device_state();
    Ok(dispatches_recorded_last_step() == 0)
}

fn evaluate_single_tier_perf(
    alias: &str,
    resolved_backend: BackendKind,
    (pp_len, tg_len): (usize, usize),
    sample_count: u32,
    allow_synthetic: bool,
) -> Result<SingleTierOutcome> {
    reset_warmup_complete();
    reset_pipeline_compiles_total();

    let (engine, model_dir) = load_or_build_tier_engine(alias, resolved_backend, allow_synthetic)?;
    let arch_id = engine.model.spec().arch.as_str().to_owned();
    let prompt_tokens = encode_prompt_to_length(&engine, pp_len)?;

    warmup_tier_engine(&engine, &prompt_tokens, pp_len.saturating_add(tg_len))?;
    let baseline_compiles = pipeline_compiles_total();

    let mut state = engine.create_session()?;
    if !state.force_cpu {
        state.ensure_gpu_capacity(
            &engine.model,
            pp_len.saturating_add(tg_len).max(WARMUP_MIN_CONTEXT_LEN),
        )?;
    }
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];

    let t_prefill = Instant::now();
    prefill(
        &engine.model,
        &prompt_tokens,
        &mut state,
        Some(engine.prefill_chunk_size),
        &mut logits,
    )?;
    let prefill_s = t_prefill
        .elapsed()
        .as_secs_f64()
        .max(MIN_ELAPSED_SECS_FLOOR);
    let ttft_ms = prefill_s * MILLIS_PER_SEC;
    let prefill_tok_per_s = usize_to_f64_lossless(prompt_tokens.len()) / prefill_s;

    reset_session_residency_metrics(&mut state);
    let mut current_tok = match state.last_sampled_token {
        Some(t) => t,
        None => sample_greedy(&logits)?,
    };
    let mut max_waits_per_step = 0_u32;
    let mut prev_hits = 0_u64;
    let mut prev_misses = 0_u64;
    let mut token_deltas = Vec::with_capacity(tg_len);

    let t_decode = Instant::now();
    for _ in 0..tg_len {
        decode_step(&engine.model, current_tok, &mut state, &mut logits)?;
        if !state.force_cpu {
            let prof = state.last_stage_profile().ok_or_else(|| {
                Error::Compute("missing DecodeStageProfile after GPU decode step".to_owned())
            })?;
            let step_fences = u32::try_from(prof.fences_per_token())
                .map_err(|e| Error::Compute(format!("fences_per_token overflowed u32: {e}")))?;
            max_waits_per_step = max_waits_per_step.max(step_fences);
        }
        current_tok = match state.last_sampled_token {
            Some(t) => t,
            None => sample_greedy(&logits)?,
        };
        let (cum_hits, cum_misses) = sample_session_hits_misses(&state);
        token_deltas.push((
            cum_hits.saturating_sub(prev_hits),
            cum_misses.saturating_sub(prev_misses),
        ));
        prev_hits = cum_hits;
        prev_misses = cum_misses;
    }
    let decode_s = t_decode.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS_FLOOR);
    let decode_tok_per_s = usize_to_f64_lossless(tg_len) / decode_s;
    let tbt_ms = (decode_s * MILLIS_PER_SEC) / usize_to_f64_lossless(tg_len);
    state.detach_device_state();
    drop(state);

    let replay_hit = measure_decode_replay_hit(&engine, &prompt_tokens, &mut logits)?;
    let warm_compiles = pipeline_compiles_total().saturating_sub(baseline_compiles);
    let peak_rss_mib = u64_to_f64_lossless(get_peak_rss_bytes()) / BYTES_PER_MIB_F64;

    let plan = derive_execution_plan_for_engine(&engine, None)?;
    let resident_or_dense = matches!(
        plan.class,
        ExecutionClass::Dense | ExecutionClass::ResidentMoe
    ) || engine.is_fully_resident();
    let mpr = build_suite_mpr(
        &engine,
        resolved_backend,
        &SuiteMprContext {
            model_dir: &model_dir,
            token_deltas: &token_deltas,
            resident_or_dense,
            sample_count,
            sample_unit: SAMPLE_UNIT_TIER,
        },
    )?;
    reclaim_and_drop_tier_engine(engine);

    Ok(SingleTierOutcome {
        entry: TierPerfEntry {
            tier_alias: alias.to_owned(),
            arch_id,
            prefill_tokens: prompt_tokens.len(),
            decode_tokens: tg_len,
            prefill_tok_per_s,
            ttft_ms,
            decode_tok_per_s,
            tbt_ms,
            warm_pipeline_compiles: warm_compiles,
            decode_replay_hit: replay_hit,
            host_blocking_waits_per_step: max_waits_per_step,
            peak_rss_mib,
        },
        mpr,
    })
}

/// Execute `flm bench tiers` (`B.57` / `L160.B.2` / `L179.E`).
///
/// # Errors
/// Returns [`Error`] if checkpoints or requested GPU hardware are unavailable (unless `--allow-synthetic` / `--backend cpu` is passed), or if prefill/decode fails.
pub fn run_bench_tiers(
    args: &BenchTiersArgs,
    backend: BackendKind,
    json: bool,
) -> Result<FourTierPerfMatrixReport> {
    let aliases: Vec<&str> = args
        .models
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if aliases.is_empty() {
        return Err(Error::Config(
            "no models specified for `flm bench tiers`".to_owned(),
        ));
    }

    let resolved_backend = resolve_bench_backend(backend, args.allow_synthetic)?;
    let pp_len = args.pp.max(MIN_PREFILL_LEN);
    let tg_len = args.tg.max(MIN_DECODE_STEPS);
    let sample_count = match u32::try_from(aliases.len()) {
        Ok(n) => n,
        Err(err) => {
            tracing::warn!(error = %err, "tier entry count overflowed u32");
            1
        }
    };

    let mut entries = Vec::with_capacity(aliases.len());
    let mut last_mpr: Option<MeasurementProvenanceRecord> = None;

    for alias in aliases {
        let outcome = evaluate_single_tier_perf(
            alias,
            resolved_backend,
            (pp_len, tg_len),
            sample_count,
            args.allow_synthetic,
        )?;
        entries.push(outcome.entry);
        last_mpr = Some(outcome.mpr);
    }

    let mpr = last_mpr.ok_or_else(|| Error::Config("no tier engine constructed".to_owned()))?;
    let report = FourTierPerfMatrixReport {
        mpr,
        tiers: entries,
    };
    write_json_if_requested(&report, args.out_json.as_deref(), json)?;
    Ok(report)
}
