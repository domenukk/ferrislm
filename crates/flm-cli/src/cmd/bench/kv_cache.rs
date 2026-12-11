//! `flm bench kv-cache` cross-platform `WHT-KV4` & sparse KV paging benchmark subcommand (`Track L197.B-2`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::Args;
use flm_common::{Error, Instant, KvPrecision, Result};
use flm_engine::{
    SessionState,
    decode::replay::dispatches_recorded_last_step,
    decode_step,
    eval::kv_cache_bench::{
        DEFAULT_BENCH_REPS, DEFAULT_BENCH_WARMUP, KvCacheBenchConfig, KvCacheBenchReport,
        format_kv_cache_bench_markdown, run_kv_cache_benchmark,
    },
    sample_greedy,
};
use serde::{Deserialize, Serialize};

use crate::backend::{BackendKind, init_context, load_engine};

const DEFAULT_SEQ_LENS_CSV: &str = "4096,16384,32768,65536,131072";
const DEFAULT_MODEL_TOKENS: usize = 16;
const PAIRED_WARMUP_STEPS: usize = 2;
const SEED_TOKEN_ID: u32 = 1;
/// Label printed for a replay-hit counter the run did not measure.
const UNMEASURED_REPLAY_HITS_LABEL: &str = "unmeasured";

/// Renders a measured replay-hit count, or [`UNMEASURED_REPLAY_HITS_LABEL`] when it was not recorded.
fn format_replay_hits(hits: Option<usize>) -> String {
    match hits {
        Some(count) => count.to_string(),
        None => UNMEASURED_REPLAY_HITS_LABEL.to_owned(),
    }
}

/// CLI arguments for `flm bench kv-cache`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct BenchKvCacheArgs {
    /// Comma-separated sequence lengths to sweep across GQA and MLA decode kernels.
    #[arg(long = "seq-lens", default_value = DEFAULT_SEQ_LENS_CSV)]
    pub seq_lens: String,
    /// Timed decode repetitions averaged per point (`>= 1`).
    #[arg(long, default_value_t = DEFAULT_BENCH_REPS)]
    pub reps: usize,
    /// Untimed warmup repetitions executed before timing each kernel.
    #[arg(long, default_value_t = DEFAULT_BENCH_WARMUP)]
    pub warmup: usize,
    /// Optional host directory for real file (`O_DIRECT`) cold-page benchmarking.
    #[arg(long = "cold-dir")]
    pub cold_dir: Option<PathBuf>,
    /// Optional real model checkpoint directory for paired `Bf16` vs `WhtKv4` live inference comparison.
    #[arg(long = "model")]
    pub model: Option<PathBuf>,
    /// Number of greedy decode steps executed when `--model` is provided.
    #[arg(long, default_value_t = DEFAULT_MODEL_TOKENS)]
    pub tokens: usize,
}

/// Paired live inference & KV byte footprint comparison on a real checkpoint (`--model`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedModelKvReport {
    /// Loaded model directory path.
    pub model_path: String,
    /// Number of decode steps executed for each precision.
    pub tokens: usize,
    /// Analytical bytes per token under `KvPrecision::Bf16`.
    pub bf16_kv_bytes_per_token: usize,
    /// Analytical bytes per token under `KvPrecision::WhtKv4`.
    pub wht_kv4_kv_bytes_per_token: usize,
    /// Allocated session KV bytes under `KvPrecision::Bf16`.
    pub bf16_allocated_kv_bytes: u64,
    /// Allocated session KV bytes under `KvPrecision::WhtKv4`.
    pub wht_kv4_allocated_kv_bytes: u64,
    /// Whether all `Bf16` and `WhtKv4` logits remained finite across all steps.
    pub all_logits_finite: bool,
    /// Maximum absolute logit difference on step `0` (`Bf16` vs `WhtKv4`).
    pub step0_max_abs_logit_diff: f32,
    /// Effective `Bf16` decode throughput in tokens/sec (measured after 2 untimed warmup steps).
    pub bf16_tok_per_s: f64,
    /// Effective `WhtKv4` decode throughput in tokens/sec (measured after 2 untimed warmup steps).
    pub wht_kv4_tok_per_s: f64,
    /// Timed `Bf16` decode steps served via `DecodeReplayCache` (`dispatches_recorded == 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bf16_replay_hits: Option<usize>,
    /// Timed `WhtKv4` decode steps served via `DecodeReplayCache` (`dispatches_recorded == 0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wht_kv4_replay_hits: Option<usize>,
}

/// Top-level JSON output emitted by `flm bench kv-cache --json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchKvCacheCliReport {
    /// Core cross-platform `WHT-KV4` & sparse KV benchmark report.
    pub report: KvCacheBenchReport,
    /// Optional paired real-checkpoint `Bf16` vs `WhtKv4` live check (`--model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_model: Option<PairedModelKvReport>,
}

/// Parses a comma-separated sequence-length list (`"4096,16384,..."`), failing loudly on invalid entries.
///
/// # Errors
///
/// Returns [`Error::Config`] if the list is empty or contains non-integer / zero entries.
pub fn parse_seq_lens_csv(raw: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value = trimmed
            .parse::<usize>()
            .map_err(|err| Error::Config(format!("invalid --seq-lens entry '{trimmed}': {err}")))?;
        if value == 0 {
            return Err(Error::Config(
                "--seq-lens entries must be strictly > 0".to_owned(),
            ));
        }
        out.push(value);
    }
    if out.is_empty() {
        return Err(Error::Config(
            "--seq-lens must specify at least one positive sequence length".to_owned(),
        ));
    }
    Ok(out)
}

fn run_paired_model_check(
    model_dir: &std::path::Path,
    backend: BackendKind,
    tokens: usize,
) -> Result<PairedModelKvReport> {
    let steps = tokens.max(1);
    let engine = load_engine(model_dir, None, backend)?;
    let spec = engine.model.spec();
    let bf16_kv_bytes_per_token = spec.kv_cache_bytes_per_token(KvPrecision::Bf16);
    let wht_kv4_kv_bytes_per_token = spec.kv_cache_bytes_per_token(KvPrecision::WhtKv4);

    let mut bf16_policy = engine.policy.clone();
    bf16_policy.quant.kv = KvPrecision::Bf16;
    let mut wht_policy = engine.policy.clone();
    wht_policy.quant.kv = KvPrecision::WhtKv4;

    let max_ctx = bf16_policy
        .kv_pages
        .max_pages()
        .saturating_mul(bf16_policy.kv_pages.tokens_per_page())
        .max(steps + PAIRED_WARMUP_STEPS + 4);
    let mut bf16_state = SessionState::for_model_with_policy(&engine.model, &bf16_policy);
    let bf16_allocated_kv_bytes = bf16_state.total_allocated_kv_bytes(max_ctx);

    let vocab = engine.model.config.vocab_size;
    let mut logits = vec![0.0_f32; vocab];
    let mut all_logits_finite = true;

    let mut run_precision = |state: &mut SessionState| -> Result<(Vec<f32>, f64, usize)> {
        let mut tok = SEED_TOKEN_ID;
        let mut first_logits = Vec::new();
        for warm_idx in 0..PAIRED_WARMUP_STEPS {
            decode_step(&engine.model, tok, state, &mut logits)?;
            if !logits.iter().all(|v| v.is_finite()) {
                all_logits_finite = false;
            }
            if warm_idx == 0 {
                first_logits.clone_from(&logits);
            }
            tok = sample_greedy(&logits)?;
        }
        let mut replay_hits = 0usize;
        let started = Instant::now();
        for _ in 0..steps {
            decode_step(&engine.model, tok, state, &mut logits)?;
            if dispatches_recorded_last_step() == 0 {
                replay_hits = replay_hits.saturating_add(1);
            }
            if !logits.iter().all(|v| v.is_finite()) {
                all_logits_finite = false;
            }
            tok = sample_greedy(&logits)?;
        }
        let elapsed = started.elapsed().as_secs_f64().max(1.0e-9);
        Ok((first_logits, elapsed, replay_hits))
    };

    let (step0_bf16, bf16_secs, bf16_replay_hits) = run_precision(&mut bf16_state)?;
    drop(bf16_state);

    let mut wht_state = SessionState::for_model_with_policy(&engine.model, &wht_policy);
    let wht_kv4_allocated_kv_bytes = wht_state.total_allocated_kv_bytes(max_ctx);
    let (step0_wht, wht_secs, wht_kv4_replay_hits) = run_precision(&mut wht_state)?;
    drop(wht_state);

    let mut step0_max_abs_logit_diff = 0.0_f32;
    for (&a, &b) in step0_bf16.iter().zip(step0_wht.iter()) {
        step0_max_abs_logit_diff = step0_max_abs_logit_diff.max((a - b).abs());
    }
    let steps_f64 = u32::try_from(steps).map_or(1.0, f64::from);
    Ok(PairedModelKvReport {
        model_path: model_dir.display().to_string(),
        tokens: steps,
        bf16_kv_bytes_per_token,
        wht_kv4_kv_bytes_per_token,
        bf16_allocated_kv_bytes,
        wht_kv4_allocated_kv_bytes,
        all_logits_finite,
        step0_max_abs_logit_diff,
        bf16_tok_per_s: steps_f64 / bf16_secs,
        wht_kv4_tok_per_s: steps_f64 / wht_secs,
        bf16_replay_hits: Some(bf16_replay_hits),
        wht_kv4_replay_hits: Some(wht_kv4_replay_hits),
    })
}

/// Executes `flm bench kv-cache` and prints either JSON (`--json`) or Markdown output.
///
/// # Errors
///
/// Returns [`Error`] if flags are invalid, device initialization fails, or benchmarking fails.
pub fn run_bench_kv_cache(
    args: &BenchKvCacheArgs,
    backend: BackendKind,
    json: bool,
) -> Result<BenchKvCacheCliReport> {
    let seq_lens = parse_seq_lens_csv(&args.seq_lens)?;
    if args.reps == 0 {
        return Err(Error::Config("--reps must be >= 1".to_owned()));
    }
    let device = init_context(backend)?;
    let cfg = KvCacheBenchConfig {
        seq_lens,
        reps: args.reps,
        warmup: args.warmup,
        cold_dir: args.cold_dir.as_ref().map(|p| p.display().to_string()),
    };
    let report = run_kv_cache_benchmark(&device, &cfg)?;
    // Release the microbench device context before loading a second context for the model checkpoint
    // so tight unified-memory GPUs (e.g. Android Mali) do not hold two live `VkDevice` allocations.
    drop(device);
    let paired_model = match args.model.as_deref() {
        Some(path) => Some(run_paired_model_check(path, backend, args.tokens)?),
        None => None,
    };
    let payload = BenchKvCacheCliReport {
        report,
        paired_model,
    };
    if json {
        crate::out_json!(&payload);
    } else {
        crate::out_print!("{}", format_kv_cache_bench_markdown(&payload.report));
        if let Some(ref paired) = payload.paired_model {
            crate::out_print!(
                "\n#### Paired Checkpoint (`{}`)\n- B/tok: `bf16={}` vs `wht_kv4={}` | allocated: `bf16={}` B vs `wht_kv4={}` B\n- Decode ({} steps, {} warmup): `bf16={:.2} tok/s` (replay={}/{}), `wht_kv4={:.2} tok/s` (replay={}/{}), finite={}, step0_max_diff={:.4}\n",
                paired.model_path,
                paired.bf16_kv_bytes_per_token,
                paired.wht_kv4_kv_bytes_per_token,
                paired.bf16_allocated_kv_bytes,
                paired.wht_kv4_allocated_kv_bytes,
                paired.tokens,
                PAIRED_WARMUP_STEPS,
                paired.bf16_tok_per_s,
                format_replay_hits(paired.bf16_replay_hits),
                paired.tokens,
                paired.wht_kv4_tok_per_s,
                format_replay_hits(paired.wht_kv4_replay_hits),
                paired.tokens,
                paired.all_logits_finite,
                paired.step0_max_abs_logit_diff
            );
        }
    }
    Ok(payload)
}
