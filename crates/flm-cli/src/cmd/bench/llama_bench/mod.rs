//! `llama-bench`-compatible CLI flags and multi-format output (`md`, `csv`, `json`, `jsonl`, `sql`).
//!
//! Also implements the `flm bench batched` multi-session decode sweep (`docs/design/llama_cpp_parity_ecosystem.md` §8.3, `L146.B.1`).

use std::{
    path::{Path, PathBuf},
    str::FromStr,
    time::Instant,
};

use flm_common::{Error, Result, TokenId};
use flm_engine::{Engine, sample_greedy};
use flm_runtime::{
    MAX_DECODE_BATCH, MultiSessionDecodeSlot, SessionId, execute_multi_session_decode_batch,
    step_coalesced_decode_batch,
};
use serde::{Deserialize, Serialize};

use super::{
    DEFAULT_BENCH_PROMPT, MeasurementProvenanceRecord, SamplingPlan, Statistic, collect_mpr,
    compute_hit_rate_distribution, probe_thermal_state, resolve_operating_point_for_engine,
};
use crate::backend::BackendKind;

/// Column name for the model identifier (`llama-bench` schema).
pub const COL_MODEL: &str = "model";
/// Column name for model weight size in bytes (`llama-bench` schema).
pub const COL_SIZE: &str = "size";
/// Column name for model parameter count (`llama-bench` schema).
pub const COL_PARAMS: &str = "params";
/// Column name for the active compute backend (`llama-bench` schema).
pub const COL_BACKEND: &str = "backend";
/// Column name for CPU thread count (`llama-bench` schema).
pub const COL_THREADS: &str = "threads";
/// Column name for prompt token length (`llama-bench` schema).
pub const COL_N_PROMPT: &str = "n_prompt";
/// Column name for generated token length (`llama-bench` schema).
pub const COL_N_GEN: &str = "n_gen";
/// Column name for pre-existing KV context depth (`llama-bench` schema).
pub const COL_N_DEPTH: &str = "n_depth";
/// Column name for parallel sequence count in `flm bench batched` (`llama-batched-bench` schema).
pub const COL_N_PL: &str = "n_pl";
/// Column name for mean throughput in tokens/sec (`llama-bench` schema).
pub const COL_AVG_TS: &str = "avg_ts";
/// Column name for throughput standard deviation in tokens/sec (`llama-bench` schema).
pub const COL_STDDEV_TS: &str = "stddev_ts";
/// Column name for the normative Measurement Provenance Record ID (`conformance_and_benchmarks.md` §9.11).
pub const COL_MPR_ID: &str = "mpr_id";

/// Canonical required columns for standard `flm bench` (`llama-bench` + `mpr_id`).
pub const LLAMA_BENCH_STANDARD_COLUMNS: &[&str] = &[
    COL_MODEL,
    COL_SIZE,
    COL_PARAMS,
    COL_BACKEND,
    COL_THREADS,
    COL_N_PROMPT,
    COL_N_GEN,
    COL_N_DEPTH,
    COL_AVG_TS,
    COL_STDDEV_TS,
    COL_MPR_ID,
];

/// Canonical required columns for `flm bench batched` (`llama-bench` + `n_pl` + `mpr_id`).
pub const LLAMA_BENCH_BATCHED_COLUMNS: &[&str] = &[
    COL_MODEL,
    COL_SIZE,
    COL_PARAMS,
    COL_BACKEND,
    COL_THREADS,
    COL_N_PROMPT,
    COL_N_GEN,
    COL_N_DEPTH,
    COL_N_PL,
    COL_AVG_TS,
    COL_STDDEV_TS,
    COL_MPR_ID,
];

/// Default prompt length (`--pp`) when no `--pp` or `--pg` is provided.
pub const DEFAULT_LLAMA_BENCH_PP: usize = 512;
/// Default generation length (`--tg`) when no `--tg` or `--pg` is provided.
pub const DEFAULT_LLAMA_BENCH_TG: usize = 128;
/// Default KV context depth (`--depth`).
pub const DEFAULT_LLAMA_BENCH_DEPTH: usize = 0;
/// Default number of repetitions (`--reps`).
pub const DEFAULT_LLAMA_BENCH_REPS: usize = 5;
/// Untimed warm-up reps per workload, matching `llama-bench`'s default warm-up run.
pub const LLAMA_BENCH_WARMUP_REPS: usize = 1;
/// Default prompt length for `flm bench batched` (`--npp`).
pub const DEFAULT_BATCHED_NPP: usize = 128;
/// Default generation length for `flm bench batched` (`--ntg`).
pub const DEFAULT_BATCHED_NTG: usize = 128;
/// Default parallel sequence count for `flm bench batched` (`--npl`).
pub const DEFAULT_BATCHED_NPL: usize = 1;
/// SQL table name emitted by `--output sql`.
pub const SQL_TABLE_NAME: &str = "llama_bench";

const MIN_ELAPSED_SECS: f64 = 1e-9;
const ARCH_TAG_GEMMA4: &str = "gemma4";
const ARCH_TAG_FALLBACK: &str = "model";
const KV_SLOT_OFFSET_STRIDE: u32 = 64;
const MIN_SYNTHETIC_POOL_LEN: usize = 16;
const DEFAULT_FALLBACK_VOCAB_MAX: u32 = 127;
const PARAM_PROJECTION_MULTIPLIER: u64 = 4;
const BYTES_PER_FP16_PARAM_DIVISOR: u64 = 2;

/// Output format for `flm bench` and `flm bench batched` (`--output md|csv|json|jsonl|sql`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LlamaBenchOutputFormat {
    /// GitHub-flavored Markdown table (`md`).
    #[default]
    Md,
    /// Comma-separated values (`csv`).
    Csv,
    /// Pretty-printed JSON array (`json`).
    Json,
    /// Newline-delimited JSON objects (`jsonl`).
    Jsonl,
    /// SQL `CREATE TABLE` and `INSERT INTO` statements (`sql`).
    Sql,
}

impl LlamaBenchOutputFormat {
    /// All five required `llama-bench` output formats.
    pub const ALL: [Self; 5] = [Self::Md, Self::Csv, Self::Json, Self::Jsonl, Self::Sql];

    /// Static lowercase identifier for this format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Md => "md",
            Self::Csv => "csv",
            Self::Json => "json",
            Self::Jsonl => "jsonl",
            Self::Sql => "sql",
        }
    }
}

impl std::fmt::Display for LlamaBenchOutputFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LlamaBenchOutputFormat {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "md" | "markdown" => Ok(Self::Md),
            "csv" => Ok(Self::Csv),
            "json" => Ok(Self::Json),
            "jsonl" | "ndjson" => Ok(Self::Jsonl),
            "sql" => Ok(Self::Sql),
            other => Err(Error::Config(format!(
                "invalid --output format '{other}': expected one of md, csv, json, jsonl, sql"
            ))),
        }
    }
}

/// Schema kind distinguishing standard `flm bench` from `flm bench batched`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LlamaBenchSchemaKind {
    /// Standard `llama-bench` schema (`LLAMA_BENCH_STANDARD_COLUMNS`).
    Standard,
    /// Batched `flm bench batched` schema (`LLAMA_BENCH_BATCHED_COLUMNS`, includes `n_pl`).
    Batched,
}

impl LlamaBenchSchemaKind {
    /// Return the required column names in canonical order for this schema kind.
    #[must_use]
    pub const fn required_columns(self) -> &'static [&'static str] {
        match self {
            Self::Standard => LLAMA_BENCH_STANDARD_COLUMNS,
            Self::Batched => LLAMA_BENCH_BATCHED_COLUMNS,
        }
    }
}

/// Combined prompt and token-generation workload (`--pg N,M`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptGenPair {
    /// Prompt token count (`N`).
    pub n_prompt: usize,
    /// Generated token count (`M`).
    pub n_gen: usize,
}

/// Multi-session batched benchmark parameters (`flm bench batched --npp ... --ntg ... --npl ...`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchedBenchCliArgs {
    /// Prompt lengths (`--npp`).
    pub npp: Vec<usize>,
    /// Generation lengths (`--ntg`).
    pub ntg: Vec<usize>,
    /// Parallel sequence counts (`--npl`).
    pub npl: Vec<usize>,
}

/// Parsed CLI configuration for `llama-bench`-compatible `flm bench` and `flm bench batched` (`L146.B.1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlamaBenchCliArgs {
    /// Model directory containing `config.json` and weights.
    pub model_dir: PathBuf,
    /// Prompt-processing sweep lengths (`--pp`).
    pub pp: Vec<usize>,
    /// Token-generation sweep lengths (`--tg`).
    pub tg: Vec<usize>,
    /// Combined `(n_prompt, n_gen)` pairs (`--pg N,M`).
    pub pg: Vec<PromptGenPair>,
    /// KV context depths (`--depth`).
    pub depth: Vec<usize>,
    /// Number of repetitions per configuration (`--reps`).
    pub reps: usize,
    /// Output format (`--output`).
    pub output: LlamaBenchOutputFormat,
    /// Present when `flm bench batched` mode is requested.
    pub batched: Option<BatchedBenchCliArgs>,
}

/// Typed cell value for uniform rendering across `md`, `csv`, `json`, `jsonl`, and `sql`.
#[derive(Debug, Clone, PartialEq)]
pub enum LlamaBenchCellValue {
    /// String column (`model`, `backend`, `mpr_id`).
    Text(String),
    /// Unsigned integer column (`size`, `params`, `threads`, `n_prompt`, `n_gen`, `n_depth`, `n_pl`).
    UInt(u64),
    /// Floating-point throughput column (`avg_ts`, `stddev_ts`).
    Float(f64),
}

/// A single output row from `flm bench` or `flm bench batched` (`L146.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaBenchRow {
    /// Model identifier (`model`).
    pub model: String,
    /// Model weight size in bytes (`size`).
    pub size: u64,
    /// Model parameter count (`params`).
    pub params: u64,
    /// Compute backend name (`backend`).
    pub backend: String,
    /// Host thread count (`threads`).
    pub threads: usize,
    /// Prompt token count (`n_prompt`).
    pub n_prompt: usize,
    /// Generated token count (`n_gen`).
    pub n_gen: usize,
    /// Pre-existing KV context depth (`n_depth`).
    pub n_depth: usize,
    /// Parallel sequence count (`n_pl`) when running `flm bench batched`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_pl: Option<usize>,
    /// Mean throughput in tokens/sec (`avg_ts`).
    pub avg_ts: f64,
    /// Standard deviation of throughput in tokens/sec (`stddev_ts`).
    pub stddev_ts: f64,
    /// Normative Measurement Provenance Record ID (`mpr_id`).
    pub mpr_id: String,
}

impl LlamaBenchRow {
    /// Return the ordered `(column_name, value)` pairs for this row under `schema_kind`.
    #[must_use]
    pub fn column_entries(
        &self,
        schema_kind: LlamaBenchSchemaKind,
    ) -> Vec<(&'static str, LlamaBenchCellValue)> {
        let mut entries = Vec::with_capacity(LLAMA_BENCH_BATCHED_COLUMNS.len());
        entries.push((COL_MODEL, LlamaBenchCellValue::Text(self.model.clone())));
        entries.push((COL_SIZE, LlamaBenchCellValue::UInt(self.size)));
        entries.push((COL_PARAMS, LlamaBenchCellValue::UInt(self.params)));
        entries.push((COL_BACKEND, LlamaBenchCellValue::Text(self.backend.clone())));
        entries.push((COL_THREADS, LlamaBenchCellValue::UInt(self.threads as u64)));
        entries.push((
            COL_N_PROMPT,
            LlamaBenchCellValue::UInt(self.n_prompt as u64),
        ));
        entries.push((COL_N_GEN, LlamaBenchCellValue::UInt(self.n_gen as u64)));
        entries.push((COL_N_DEPTH, LlamaBenchCellValue::UInt(self.n_depth as u64)));
        if schema_kind == LlamaBenchSchemaKind::Batched {
            entries.push((
                COL_N_PL,
                LlamaBenchCellValue::UInt(self.n_pl.unwrap_or(DEFAULT_BATCHED_NPL) as u64),
            ));
        }
        entries.push((COL_AVG_TS, LlamaBenchCellValue::Float(self.avg_ts)));
        entries.push((COL_STDDEV_TS, LlamaBenchCellValue::Float(self.stddev_ts)));
        entries.push((COL_MPR_ID, LlamaBenchCellValue::Text(self.mpr_id.clone())));
        entries
    }
}

/// Complete report from a `llama-bench` or `flm bench batched` invocation (`L146.B.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LlamaBenchReport {
    /// Schema kind (`Standard` or `Batched`).
    pub schema_kind: LlamaBenchSchemaKind,
    /// Normative Measurement Provenance Record (`MPR`) attached to this run.
    pub mpr: MeasurementProvenanceRecord,
    /// Output rows across the requested parameter grid.
    pub rows: Vec<LlamaBenchRow>,
    /// Number of coalesced multi-session decode waves executed (`> 0` in batched mode).
    pub coalesced_waves_executed: usize,
}

mod format;
pub use format::{
    LlamaBenchFlags, format_llama_bench_rows, parse_llama_bench_cli_args, parse_pg_pairs,
    parse_usize_csv, validate_llama_bench_output_schema,
};

fn usize_to_f64(val: usize) -> f64 {
    match u32::try_from(val) {
        Ok(n) => f64::from(n),
        Err(err) => {
            tracing::debug!(error = %err, val, "benchmark token count exceeded u32::MAX");
            f64::from(u32::MAX)
        }
    }
}

fn compute_mean_and_stddev(samples: &[f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let count_f64 = usize_to_f64(samples.len());
    let mean = samples.iter().sum::<f64>() / count_f64;
    if samples.len() <= 1 {
        return (mean, 0.0);
    }
    let sq_diff_sum: f64 = samples
        .iter()
        .map(|&sample| {
            let delta = sample - mean;
            delta * delta
        })
        .sum();
    let stddev = (sq_diff_sum / (count_f64 - 1.0)).sqrt();
    (mean, stddev)
}

fn compute_model_size_and_params(engine: &Engine, model_dir: &Path) -> (u64, u64) {
    let mut weight_bytes = 0u64;
    match std::fs::read_dir(model_dir) {
        Ok(entries) => {
            for entry_res in entries {
                match entry_res {
                    Ok(entry) => {
                        let path = entry.path();
                        let is_weight = path.extension().is_some_and(|ext| {
                            ext.eq_ignore_ascii_case("safetensors")
                                || ext.eq_ignore_ascii_case("gguf")
                        });
                        if is_weight {
                            match entry.metadata() {
                                Ok(meta) => {
                                    weight_bytes = weight_bytes.saturating_add(meta.len());
                                }
                                Err(err) => {
                                    tracing::debug!(error = %err, "failed to read weight file metadata");
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "failed to read directory entry in model_dir");
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(path = %model_dir.display(), error = %err, "failed to read model_dir for weight size");
        }
    }
    let cfg = &engine.model.config;
    let vocab_params = (cfg.vocab_size as u64).saturating_mul(cfg.hidden_size as u64);
    let layer_params = (cfg.hidden_size as u64)
        .saturating_mul(cfg.intermediate_size.max(cfg.hidden_size) as u64)
        .saturating_mul(PARAM_PROJECTION_MULTIPLIER);
    let total_params = vocab_params
        .saturating_add(layer_params.saturating_mul(cfg.num_hidden_layers.max(1) as u64))
        .max(1);
    let resolved_bytes = if weight_bytes > 0 {
        weight_bytes
    } else {
        total_params
            .checked_div(BYTES_PER_FP16_PARAM_DIVISOR)
            .unwrap_or(1)
            .max(1)
    };
    (resolved_bytes, total_params)
}

fn build_synthetic_token_stream(engine: &Engine, length: usize) -> Vec<u32> {
    let seed = engine
        .tokenizer
        .encode(DEFAULT_BENCH_PROMPT, true)
        .unwrap_or_else(|err| {
            tracing::debug!(error = %err, "using fallback token IDs for synthetic bench stream");
            vec![1, 2, 3, 4]
        });
    let max_tok = u32::try_from(engine.model.config.vocab_size.saturating_sub(1).max(1))
        .unwrap_or(DEFAULT_FALLBACK_VOCAB_MAX);
    let target_len = length.max(1);
    let seed_len = seed.len().max(1);
    let mut stream = Vec::with_capacity(target_len);
    for idx in 0..target_len {
        let rem_idx = idx
            .checked_rem(seed_len)
            .unwrap_or(DEFAULT_LLAMA_BENCH_DEPTH);
        let tok = seed.get(rem_idx).copied().unwrap_or(1);
        stream.push(tok.clamp(1, max_tok));
    }
    stream
}

fn prefill_tokens_bounded(
    engine: &Engine,
    session: &mut flm_engine::SessionState,
    tokens: &[u32],
    logits: &mut [f32],
) -> Result<()> {
    if tokens.is_empty() {
        return Ok(());
    }
    let max_pos = engine.model.config.max_position_embeddings;
    let chunk_cap = if max_pos > 0 {
        max_pos
    } else {
        tokens.len().max(1)
    };
    let num_chunks = tokens.len().div_ceil(chunk_cap);
    for (idx, chunk) in tokens.chunks(chunk_cap).enumerate() {
        if max_pos > 0 && session.step.saturating_add(chunk.len()) > max_pos {
            session.reset();
        }
        if idx + 1 < num_chunks {
            flm_engine::prefill_intermediate_chunk(
                &engine.model,
                chunk,
                session,
                Some(engine.prefill_chunk_size),
            )?;
        } else {
            flm_engine::prefill_with_streamed_mode(
                &engine.model,
                chunk,
                session,
                Some(engine.prefill_chunk_size),
                engine.streamed_prefill_mode(),
                logits,
            )?;
        }
    }
    Ok(())
}

struct BenchMetadata {
    mpr: MeasurementProvenanceRecord,
    model_label: String,
    size_bytes: u64,
    param_count: u64,
    backend_str: String,
    threads: usize,
}

/// Execute a `llama-bench` or `flm bench batched` sweep on an already-loaded [`Engine`] (`L146.B.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if prefill, single-session decode, or multi-session batched decode fails.
pub fn run_llama_bench_with_engine(
    engine: &Engine,
    args: &LlamaBenchCliArgs,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
) -> Result<LlamaBenchReport> {
    let plan = crate::backend::derive_execution_plan_for_engine(engine, slots)?;
    let thermal_pre = probe_thermal_state();
    let (size_bytes, param_count) = compute_model_size_and_params(engine, &args.model_dir);
    let arch_tag = if engine.model.gemma4_ext.is_some()
        || engine.model.spec().quirks.gemma4_unified().is_some()
    {
        ARCH_TAG_GEMMA4
    } else {
        engine
            .model
            .config
            .model_type
            .as_deref()
            .or_else(|| {
                engine
                    .model
                    .config
                    .architectures
                    .first()
                    .map(String::as_str)
            })
            .unwrap_or(ARCH_TAG_FALLBACK)
    };
    let model_label = args
        .model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .map_or_else(
            || arch_tag.to_owned(),
            |dir_name| format!("{arch_tag}:{dir_name}"),
        );
    let threads = flm_common::Parallelism::current().worker_count().max(1);
    let backend_str = backend.as_str().to_owned();

    let prerouter_active = !no_prerouter && engine.model.has_prerouter();
    let operating_point = resolve_operating_point_for_engine(
        engine,
        &plan,
        Some(plan.slot_pool_size),
        prerouter_active,
        compute_hit_rate_distribution(&[], plan.class == flm_common::ExecutionClass::Dense),
    );
    let sampling = SamplingPlan {
        warmup_count: match u32::try_from(LLAMA_BENCH_WARMUP_REPS).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        },
        sample_count: match u32::try_from(args.reps.max(1)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        },
        sample_unit: "bench-rep".to_owned(),
        headline_statistic: Statistic::Mean,
    };
    let thermal_post = probe_thermal_state();
    let mpr = collect_mpr(
        engine,
        backend,
        &args.model_dir,
        operating_point,
        sampling,
        thermal_pre,
        thermal_post,
    );
    let meta = BenchMetadata {
        mpr,
        model_label,
        size_bytes,
        param_count,
        backend_str,
        threads,
    };

    if let Some(ref batched_cfg) = args.batched {
        return run_batched_sweep(engine, &meta, args, batched_cfg);
    }
    run_standard_sweep(engine, &meta, args)
}

fn build_standard_workloads(args: &LlamaBenchCliArgs) -> Vec<PromptGenPair> {
    let mut workloads = Vec::new();
    for &n_prompt in &args.pp {
        workloads.push(PromptGenPair { n_prompt, n_gen: 0 });
    }
    for &n_gen in &args.tg {
        workloads.push(PromptGenPair { n_prompt: 0, n_gen });
    }
    for &pair in &args.pg {
        workloads.push(pair);
    }
    if workloads.is_empty() {
        workloads.push(PromptGenPair {
            n_prompt: DEFAULT_LLAMA_BENCH_PP,
            n_gen: DEFAULT_LLAMA_BENCH_TG,
        });
    }
    workloads
}

fn configure_tg_session_for_decode(session: &flm_engine::SessionState, n_gen: usize) {
    if n_gen > 0 {
        session.set_cpu_logits_required(false);
    }
}

fn run_standard_sweep(
    engine: &Engine,
    meta: &BenchMetadata,
    args: &LlamaBenchCliArgs,
) -> Result<LlamaBenchReport> {
    let workloads = build_standard_workloads(args);
    let max_depth = args
        .depth
        .iter()
        .copied()
        .max()
        .unwrap_or(DEFAULT_LLAMA_BENCH_DEPTH);
    let max_prompt = workloads.iter().map(|w| w.n_prompt).max().unwrap_or(1);
    let token_pool = build_synthetic_token_stream(
        engine,
        max_depth
            .saturating_add(max_prompt)
            .max(MIN_SYNTHETIC_POOL_LEN),
    );
    let mut logits = vec![0.0f32; engine.model.config.vocab_size];
    let reps = args.reps.max(1);
    let max_pos = engine.model.config.max_position_embeddings;
    let mut rows = Vec::with_capacity(args.depth.len().saturating_mul(workloads.len()));

    for &n_depth in &args.depth {
        for workload in &workloads {
            let mut rep_samples = Vec::with_capacity(reps);
            let total_reps = LLAMA_BENCH_WARMUP_REPS.saturating_add(reps);
            for rep in 0..total_reps {
                let mut session = engine.create_session()?;
                if n_depth > 0 {
                    let depth_slice = token_pool.get(..n_depth).unwrap_or(&token_pool);
                    prefill_tokens_bounded(engine, &mut session, depth_slice, &mut logits)?;
                } else if workload.n_prompt == 0 {
                    let seed_tok = token_pool.first().copied().unwrap_or(1);
                    prefill_tokens_bounded(engine, &mut session, &[seed_tok], &mut logits)?;
                }

                let start = Instant::now();
                if workload.n_prompt > 0 {
                    let prompt_slice = token_pool.get(..workload.n_prompt).unwrap_or(&token_pool);
                    prefill_tokens_bounded(engine, &mut session, prompt_slice, &mut logits)?;
                }
                configure_tg_session_for_decode(&session, workload.n_gen);
                for gen_tok in token_pool.iter().copied().cycle().take(workload.n_gen) {
                    if max_pos > 0 && session.step >= max_pos {
                        session.reset();
                        configure_tg_session_for_decode(&session, workload.n_gen);
                    }
                    flm_engine::decode::decode_step(
                        &engine.model,
                        gen_tok,
                        &mut session,
                        &mut logits,
                    )?;
                }
                let elapsed = start.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS);
                if rep >= LLAMA_BENCH_WARMUP_REPS {
                    let total_tokens = workload.n_prompt.saturating_add(workload.n_gen).max(1);
                    rep_samples.push(usize_to_f64(total_tokens) / elapsed);
                }
            }
            let (avg_ts, stddev_ts) = compute_mean_and_stddev(&rep_samples);
            rows.push(LlamaBenchRow {
                model: meta.model_label.clone(),
                size: meta.size_bytes,
                params: meta.param_count,
                backend: meta.backend_str.clone(),
                threads: meta.threads,
                n_prompt: workload.n_prompt,
                n_gen: workload.n_gen,
                n_depth,
                n_pl: None,
                avg_ts,
                stddev_ts,
                mpr_id: meta.mpr.id.clone(),
            });
        }
    }

    Ok(LlamaBenchReport {
        schema_kind: LlamaBenchSchemaKind::Standard,
        mpr: meta.mpr.clone(),
        rows,
        coalesced_waves_executed: 0,
    })
}

fn run_batched_sweep(
    engine: &Engine,
    meta: &BenchMetadata,
    args: &LlamaBenchCliArgs,
    batched_cfg: &BatchedBenchCliArgs,
) -> Result<LlamaBenchReport> {
    let max_depth = args
        .depth
        .iter()
        .copied()
        .max()
        .unwrap_or(DEFAULT_LLAMA_BENCH_DEPTH);
    let max_npp = batched_cfg.npp.iter().copied().max().unwrap_or(1);
    let token_pool = build_synthetic_token_stream(
        engine,
        max_depth
            .saturating_add(max_npp)
            .max(MIN_SYNTHETIC_POOL_LEN),
    );
    let reps = args.reps.max(1);
    let mut rows = Vec::new();
    let mut total_waves = 0usize;

    for &n_depth in &args.depth {
        for &n_prompt in &batched_cfg.npp {
            for &n_gen in &batched_cfg.ntg {
                for &n_pl in &batched_cfg.npl {
                    let parallel = n_pl.max(1);
                    let mut rep_samples = Vec::with_capacity(reps);
                    for _rep in 0..reps {
                        let (tps, waves) = execute_single_batched_rep(
                            engine,
                            &token_pool,
                            n_depth,
                            n_prompt,
                            n_gen,
                            parallel,
                        )?;
                        rep_samples.push(tps);
                        total_waves = total_waves.saturating_add(waves);
                    }
                    let (avg_ts, stddev_ts) = compute_mean_and_stddev(&rep_samples);
                    rows.push(LlamaBenchRow {
                        model: meta.model_label.clone(),
                        size: meta.size_bytes,
                        params: meta.param_count,
                        backend: meta.backend_str.clone(),
                        threads: meta.threads,
                        n_prompt,
                        n_gen,
                        n_depth,
                        n_pl: Some(parallel),
                        avg_ts,
                        stddev_ts,
                        mpr_id: meta.mpr.id.clone(),
                    });
                }
            }
        }
    }

    Ok(LlamaBenchReport {
        schema_kind: LlamaBenchSchemaKind::Batched,
        mpr: meta.mpr.clone(),
        rows,
        coalesced_waves_executed: total_waves,
    })
}

fn execute_single_batched_rep(
    engine: &Engine,
    token_pool: &[u32],
    n_depth: usize,
    n_prompt: usize,
    n_gen: usize,
    parallel: usize,
) -> Result<(f64, usize)> {
    let vocab_size = engine.model.config.vocab_size;
    let max_pos = engine.model.config.max_position_embeddings;
    let mut sessions = Vec::with_capacity(parallel);
    let mut slot_logits = vec![vec![0.0f32; vocab_size]; parallel];
    let mut active_tokens = vec![1u32; parallel];

    for seq_idx in 0..parallel {
        let mut sess = engine.create_session()?;
        if n_depth > 0 {
            let depth_slice = token_pool.get(..n_depth).unwrap_or(token_pool);
            if let Some(logits_buf) = slot_logits.get_mut(seq_idx) {
                prefill_tokens_bounded(engine, &mut sess, depth_slice, logits_buf)?;
            }
        }
        sessions.push(sess);
    }

    let start = Instant::now();
    for (seq_idx, sess) in sessions.iter_mut().enumerate() {
        if let Some(logits_buf) = slot_logits.get_mut(seq_idx) {
            if n_prompt > 0 {
                let prompt_slice = token_pool.get(..n_prompt).unwrap_or(token_pool);
                prefill_tokens_bounded(engine, sess, prompt_slice, logits_buf)?;
            } else if sess.step == 0 {
                let seed_tok = token_pool.first().copied().unwrap_or(1);
                prefill_tokens_bounded(engine, sess, &[seed_tok], logits_buf)?;
            }
            let sampled = sample_greedy(logits_buf)?;
            if let Some(tok_slot) = active_tokens.get_mut(seq_idx) {
                *tok_slot = sampled;
            }
        }
    }

    let mut waves_executed = 0usize;
    for _step_idx in 0..n_gen {
        for sess in &mut sessions {
            if max_pos > 0 && sess.step >= max_pos {
                sess.reset();
            }
        }
        let mut decode_slots = Vec::with_capacity(parallel);
        let mut base_offset = 0u32;
        for ((seq_idx, state), out_logits) in
            sessions.iter_mut().enumerate().zip(slot_logits.iter_mut())
        {
            let tok = active_tokens.get(seq_idx).copied().unwrap_or(1);
            let pos = match u32::try_from(state.step) {
                Ok(p) => p,
                Err(err) => {
                    tracing::debug!(error = %err, step = state.step, "session step exceeded u32::MAX");
                    0
                }
            };
            decode_slots.push(MultiSessionDecodeSlot {
                session_id: SessionId::new(format!("batched-pl{parallel}-s{seq_idx}")),
                token: TokenId::new(tok),
                pos,
                ring_capacity: 0,
                base_offset,
                state,
                out_logits,
            });
            base_offset = base_offset.saturating_add(KV_SLOT_OFFSET_STRIDE);
        }

        if parallel <= MAX_DECODE_BATCH {
            let report = execute_multi_session_decode_batch(engine, &mut decode_slots)
                .map_err(|err| Error::Compute(err.to_string()))?;
            waves_executed = waves_executed.saturating_add(report.waves_executed);
        } else {
            let reports = step_coalesced_decode_batch(engine, &mut decode_slots)
                .map_err(|err| Error::Compute(err.to_string()))?;
            waves_executed = waves_executed.saturating_add(reports.len());
        }

        for (seq_idx, logits_buf) in slot_logits.iter().enumerate() {
            let next_tok = sample_greedy(logits_buf)?;
            if let Some(tok_slot) = active_tokens.get_mut(seq_idx) {
                *tok_slot = next_tok;
            }
        }
    }

    let elapsed = start.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS);
    let total_tokens = n_prompt
        .saturating_add(n_gen)
        .saturating_mul(parallel)
        .max(1);
    Ok((usize_to_f64(total_tokens) / elapsed, waves_executed))
}

/// Load a model [`Engine`] and execute a `llama-bench` or `flm bench batched` sweep (`L146.B.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if model loading or benchmark execution fails.
pub fn run_llama_bench(
    args: &LlamaBenchCliArgs,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: usize,
) -> Result<LlamaBenchReport> {
    let slot_opt = (slots > 0).then_some(slots);
    let engine = crate::backend::load_engine_with_slots(
        &args.model_dir,
        arch,
        backend,
        no_prerouter,
        slot_opt,
    )?;
    run_llama_bench_with_engine(&engine, args, backend, no_prerouter, slot_opt)
}

/// Entry-point dispatcher for `flm bench` when `llama-bench` or `batched` CLI flags are provided (`L146.B.1`).
///
/// Returns `Ok(Some(report))` when `raw_args` selects `llama-bench` or `flm bench batched` mode.
///
/// # Errors
/// Returns [`flm_common::Error`] if CLI parsing, model loading, execution, or output formatting fails.
pub fn dispatch_llama_bench_entry<I, S>(
    raw_args: I,
    fallback_model_dir: Option<&Path>,
    arch: Option<&str>,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    json_flag: bool,
) -> Result<Option<LlamaBenchReport>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let Some(parsed) = parse_llama_bench_cli_args(raw_args, fallback_model_dir, json_flag)? else {
        return Ok(None);
    };
    let resolved_slots = slots.unwrap_or(DEFAULT_LLAMA_BENCH_DEPTH);
    let report = run_llama_bench(&parsed, arch, backend, no_prerouter, resolved_slots)?;
    let rendered = format_llama_bench_rows(&report.rows, parsed.output, report.schema_kind)?;
    validate_llama_bench_output_schema(&rendered, parsed.output, report.schema_kind)?;
    crate::out_print!("{rendered}");
    Ok(Some(report))
}

#[cfg(test)]
mod l195b_tests {
    use std::sync::Arc;

    use flm_common::{ExecutionClass, ExecutionPlan, GenerationConfig, HostTier, SessionShape};
    use flm_engine::{
        SamplingOptions,
        decode::{
            DecodeReplayCache, decode_step, dispatches_recorded_last_step,
            reset_decode_replay_cache, submissions_last_step,
        },
        state_machine::drivers::build_seeded_random_model,
    };
    use flm_model::ModelConfig;
    use flm_testkit::TinyModelSpec;
    use flm_tokenizer::BpeTokenizer;
    use gpu_compute::{ComputeDevice, vulkan::Context};

    use super::*;
    use crate::cmd::bench::{DecodePhasePlan, run_inference_bench_with_cold_cache};

    const TEST_SEED: u64 = 0x195B_C110_5EED;
    const HIDDEN: usize = 64;
    const INTER: usize = 128;
    const GROUP_SIZE: usize = 64;
    const LAYERS: usize = 2;
    const VOCAB: usize = 128;
    const FAST_ARGMAX_SELECTED_LOGIT: f32 = 1.0;
    const FAST_ARGMAX_UNSELECTED_LOGIT: f32 = f32::NEG_INFINITY;

    fn build_gpu_dense_bench_engine(ctx: Arc<dyn ComputeDevice>) -> Engine {
        let mut cfg = ModelConfig::from_json_str(
            &TinyModelSpec {
                num_layers: LAYERS,
                num_experts: 2,
                hidden_size: HIDDEN,
                intermediate_size: INTER,
                group_size: GROUP_SIZE,
                vocab_size: VOCAB,
            }
            .config_json_string(),
        )
        .expect("tiny config");
        cfg.first_k_dense_replace = LAYERS;
        let spec = cfg.to_spec();
        let model = build_seeded_random_model(ctx, &cfg, TEST_SEED).with_spec(spec);
        let tok: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
        Engine::new(Arc::new(model), tok, GenerationConfig::default()).expect("gpu bench engine")
    }

    #[test]
    fn test_l195b_bench_decode_replay_and_llama_bench_zero_cpu_logits() {
        let vk_ctx = match Context::new() {
            Ok(ctx) => Arc::new(ctx),
            Err(err) => {
                tracing::warn!(error = %err, "Vulkan unavailable in L195.B bench unit test");
                return;
            }
        };
        DecodeReplayCache::set_enabled(true);
        reset_decode_replay_cache();

        let engine = build_gpu_dense_bench_engine(vk_ctx);

        // 1. Verify `configure_tg_session_for_decode` + `llama_bench --tg` select `DeviceArgmax`
        //    (`!is_cpu_logits_required`, 4 B fast readback) and hit `DecodeReplayCache` (`0` host dispatches).
        let mut session = engine.create_session().expect("create session");
        session.set_sampling_options(SamplingOptions::greedy());
        configure_tg_session_for_decode(&session, 4);
        assert!(
            !session.is_cpu_logits_required(),
            "llama_bench --tg must disable 1 MiB/tok host logits readback"
        );
        let mut fast_logits = vec![0.0_f32; VOCAB];
        decode_step(&engine.model, 3, &mut session, &mut fast_logits).expect("step 0");
        decode_step(&engine.model, 7, &mut session, &mut fast_logits).expect("step 1");
        let sampled = session.last_sampled_token.expect("sampled token") as usize;
        assert_eq!(
            fast_logits[sampled].to_bits(),
            FAST_ARGMAX_SELECTED_LOGIT.to_bits()
        );
        assert!(
            fast_logits
                .iter()
                .enumerate()
                .all(|(i, &v)| i == sampled || v == FAST_ARGMAX_UNSELECTED_LOGIT),
            "cpu_logits_required(false) must avoid full PCIe logits readback on step >= 1"
        );

        let tmp = tempfile::tempdir().expect("tempdir");
        let args = LlamaBenchCliArgs {
            model_dir: tmp.path().to_path_buf(),
            pp: Vec::new(),
            tg: vec![4],
            pg: Vec::new(),
            depth: vec![0],
            reps: 1,
            output: LlamaBenchOutputFormat::Json,
            batched: None,
        };
        let report = run_llama_bench_with_engine(&engine, &args, BackendKind::Vulkan, false, None)
            .expect("run llama_bench --tg 4");
        assert_eq!(report.rows.len(), 1);
        assert_eq!(
            dispatches_recorded_last_step(),
            0,
            "llama_bench --tg must execute steady-state tokens via DecodeReplayCache"
        );
        assert_eq!(submissions_last_step(), 1);

        // 2. Verify `flm bench` (`execute_decode_step_with_tracking`) hits `DecodeReplayCache`
        //    during timed `measured` steps while preserving GPU timestamp queries in `profiled`.
        reset_decode_replay_cache();
        let spec = engine.model.spec();
        let shape = SessionShape::from_memory_config(&flm_config::MemoryConfig::default());
        let caps = flm_common::host_capabilities(engine.model.context.as_ref());
        let exec_plan = ExecutionPlan::derive_for_tier_override(spec, &caps, &shape, HostTier::T3)
            .expect("derive bench plan");
        assert!(matches!(
            exec_plan.class,
            ExecutionClass::Dense | ExecutionClass::ResidentMoe
        ));

        let measured_only = run_inference_bench_with_cold_cache(
            &engine,
            &exec_plan,
            &[3, 7, 11],
            DecodePhasePlan {
                warmup: 1,
                measured: 3,
                profiled: 0,
            },
            false,
        )
        .expect("run bench measured window");
        assert_eq!(measured_only.generated_tokens.len(), 3);
        assert_eq!(
            dispatches_recorded_last_step(),
            0,
            "execute_decode_step_with_tracking must route non-profiled tokens through DecodeReplayCache"
        );

        let with_profiled = run_inference_bench_with_cold_cache(
            &engine,
            &exec_plan,
            &[3, 7, 11],
            DecodePhasePlan {
                warmup: 1,
                measured: 2,
                profiled: 1,
            },
            false,
        )
        .expect("run bench with profiled token");
        if engine.model.context.caps().supports_timestamps {
            assert!(
                !with_profiled.per_kernel_ms.is_empty(),
                "post-timed profile_tokens window must retain per-op GPU timestamp breakdown"
            );
        }
    }
}
