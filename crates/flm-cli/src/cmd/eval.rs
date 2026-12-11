//! `flm eval` CLI subcommand (`L111.A.4`, `L146.A.1`, `L146.A.2`).
//!
//! Supports:
//! - Sliding-window teacher-forced perplexity (`flm eval --ppl <corpus> [--ctx 2048] [--stride 512]`).
//! - Writing versioned `u16`-quantized base log-probabilities (`flm eval --kld-base-out <FILE>`).
//! - Full KLD distribution statistics against a saved base (`flm eval --kld-base <FILE>`).
//! - Downstream task evaluations (`flm eval --task hellaswag|winogrande|multiple-choice --tasks-file <FILE> [--tasks <N>]`).

use std::path::PathBuf;

use clap::Args;
use flm_common::{Error, Result};
pub use flm_engine::eval::{
    DEFAULT_PPL_CTX, DEFAULT_PPL_STRIDE, DistributionPercentiles, EvalTaskItem, EvalTaskKind,
    GOLDEN_SEEDED_MODEL_SEED, KLD_BASE_MAGIC, KLD_BASE_VERSION, KldBaseFile, KldStatsReport,
    PplReport, TaskEvalReport, TaskItemResult, TaskLengthNorm, TokenQuantizedLogProbs,
    build_seeded_test_engine, collect_kld_base, compute_kld_stats_from_distributions,
    compute_kld_stats_from_log_probs, evaluate_kld_against_base, evaluate_task_file,
    evaluate_task_items, kl_divergence_log_probs, logits_to_log_probs_f64,
    negative_log_likelihood_f64, parse_corpus_str_token_ids, parse_corpus_token_ids,
    parse_task_file, parse_task_items_str, perplexity, probabilities_to_log_probs_f64,
    score_task_item, tokenize_task_span,
};

const DEFAULT_KLD_CORPUS_TOKENS: [u32; 16] = [1, 3, 5, 7, 2, 4, 6, 8, 9, 11, 13, 15, 10, 12, 14, 1];

/// CLI arguments for `flm eval` (`L111.A.4`, `L74.B.2`, `L146.A.1`, `L146.A.2`).
#[derive(Args, Debug, Clone)]
pub struct EvalPplCliArgs {
    /// Optional candidate safetensors checkpoint or model directory path (`flm eval <candidate>`).
    pub candidate: Option<PathBuf>,

    /// Evaluate teacher-forced sliding-window perplexity over `<CORPUS>` (`L111.A.4`).
    #[arg(long, value_name = "CORPUS")]
    pub ppl: Option<PathBuf>,

    /// Context window length in tokens (`--ctx 2048`).
    #[arg(long, default_value_t = DEFAULT_PPL_CTX)]
    pub ctx: usize,

    /// Sliding window stride in tokens (`--stride 512`).
    #[arg(long, default_value_t = DEFAULT_PPL_STRIDE)]
    pub stride: usize,

    /// Optional model directory path when evaluating `--ppl`, `--kld-base*`, or `--task` against a local checkpoint.
    #[arg(long)]
    pub model: Option<PathBuf>,

    /// Optional override for the number of expert LRU cache slots (`--slots 64`).
    #[arg(long)]
    pub slots: Option<usize>,

    /// Metrics to evaluate (`ppl`, `kl`, or `ppl,kl`) when `<CANDIDATE>` is specified (`L74.B.2`).
    #[arg(long, default_value = "ppl,kl")]
    pub metric: String,

    /// Reference safetensors checkpoint file path required when `kl` is enabled (`L74.B.2`).
    #[arg(long)]
    pub against: Option<PathBuf>,

    /// Optional path to a `TokenBinDataset` or whitespace-separated token ID file (`L74.B.2`).
    #[arg(long)]
    pub corpus: Option<PathBuf>,

    /// Write a versioned base-logits file (`u16`-quantized log-probabilities with per-token `(min, scale)`) (`L146.A.1`).
    #[arg(long, value_name = "FILE")]
    pub kld_base_out: Option<PathBuf>,

    /// Compare candidate against a saved base-logits file and report KLD percentiles, top-1 agreement, RMS `Δp`, and `ln(PPL(Q)/PPL(base))` (`L146.A.1`).
    #[arg(long, value_name = "FILE")]
    pub kld_base: Option<PathBuf>,

    /// Downstream task evaluation mode (`hellaswag`, `winogrande`, or `multiple-choice`) (`L146.A.2`).
    #[arg(long, value_name = "TASK")]
    pub task: Option<String>,

    /// Path to the task evaluation dataset file (`--tasks-file FILE`) (`L146.A.2`).
    #[arg(long, value_name = "FILE")]
    pub tasks_file: Option<PathBuf>,

    /// Optional maximum number of task items to evaluate (`--tasks N`) (`L146.A.2`).
    #[arg(long, value_name = "N")]
    pub tasks: Option<usize>,

    /// Optional deterministic PRNG seed when using the built-in seeded test engine (`L146.A.1`).
    #[arg(long)]
    pub seed: Option<u64>,
}

impl Default for EvalPplCliArgs {
    fn default() -> Self {
        Self {
            candidate: None,
            ppl: None,
            ctx: DEFAULT_PPL_CTX,
            stride: DEFAULT_PPL_STRIDE,
            model: None,
            slots: None,
            metric: "ppl,kl".to_owned(),
            against: None,
            corpus: None,
            kld_base_out: None,
            kld_base: None,
            task: None,
            tasks_file: None,
            tasks: None,
            seed: None,
        }
    }
}

fn load_eval_engine(
    args: &EvalPplCliArgs,
    backend: crate::backend::BackendKind,
    no_prerouter: bool,
) -> Result<flm_engine::Engine> {
    if let Some(model_dir) = args.model.as_ref().or(args.candidate.as_ref()) {
        let resolved = crate::backend::resolve_model_dir(model_dir);
        if args.slots.is_some() {
            crate::backend::load_engine_with_slots(
                &resolved,
                None,
                backend,
                no_prerouter,
                args.slots,
            )
        } else {
            crate::backend::load_engine_with_options(&resolved, None, backend, no_prerouter)
        }
    } else {
        build_seeded_test_engine(args.seed.unwrap_or(GOLDEN_SEEDED_MODEL_SEED))
    }
}

fn resolve_eval_corpus_tokens(
    engine: &flm_engine::Engine,
    args: &EvalPplCliArgs,
) -> Result<Option<Vec<u32>>> {
    if let Some(corpus_path) = args.ppl.as_ref().or(args.corpus.as_ref()) {
        let tokens = parse_corpus_token_ids(engine, corpus_path)?;
        return Ok(Some(tokens));
    }
    Ok(None)
}

/// Execute `flm eval --ppl <corpus> [--ctx 2048] [--stride 512] [--json]` (`L111.A.4`).
///
/// # Errors
/// Returns [`Error`] if `--ppl` is missing, corpus loading fails, or engine evaluation fails.
pub fn run_eval_ppl_cli(
    args: &EvalPplCliArgs,
    backend: crate::backend::BackendKind,
    no_prerouter: bool,
    json_output: bool,
) -> Result<PplReport> {
    let corpus_path = args.ppl.as_deref().ok_or_else(|| {
        Error::Config("`flm eval --ppl <CORPUS>` requires a corpus file path".to_owned())
    })?;

    let mut engine = load_eval_engine(args, backend, no_prerouter)?;
    let token_ids = parse_corpus_token_ids(&engine, corpus_path)?;

    if let Some(ref out_path) = args.kld_base_out {
        let (report, base_file) = collect_kld_base(&mut engine, &token_ids, args.ctx, args.stride)?;
        base_file.write_to_file(out_path)?;
        emit_ppl_output(corpus_path, &report, json_output);
        return Ok(report);
    }

    let report = perplexity(&mut engine, &token_ids, args.ctx, args.stride)?;
    emit_ppl_output(corpus_path, &report, json_output);
    Ok(report)
}

fn emit_ppl_output(corpus_path: &std::path::Path, report: &PplReport, json_output: bool) {
    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!(
            "PPL Evaluation ({}): tokens={} num_tokens={} chunks={} nll_sum={:.9} nll_mean={:.6} ppl={:.6}",
            corpus_path.display(),
            report.tokens,
            report.num_tokens,
            report.chunks,
            report.nll_sum,
            report.nll_mean,
            report.ppl
        );
    }
}

#[derive(Debug, serde::Serialize)]
struct EvalKldBaseOutReportJson<'a> {
    kld_base_out: &'a std::path::Path,
    version: u32,
    vocab_size: u32,
    tokens: u64,
    chunks: u32,
    ppl: f64,
    nll_sum: f64,
}

/// Execute `flm eval --kld-base-out <FILE>` (`L146.A.1`).
///
/// # Errors
/// Returns [`Error`] if `--kld-base-out` is missing, corpus loading fails, or writing the base file fails.
pub fn run_eval_kld_base_out_cli(
    args: &EvalPplCliArgs,
    backend: crate::backend::BackendKind,
    no_prerouter: bool,
    json_output: bool,
) -> Result<(PplReport, KldBaseFile)> {
    let out_path = args.kld_base_out.as_deref().ok_or_else(|| {
        Error::Config("`flm eval --kld-base-out <FILE>` requires an output file path".to_owned())
    })?;
    let mut engine = load_eval_engine(args, backend, no_prerouter)?;
    let token_ids = match resolve_eval_corpus_tokens(&engine, args)? {
        Some(tokens) => tokens,
        None => DEFAULT_KLD_CORPUS_TOKENS.to_vec(),
    };
    let (report, base_file) = collect_kld_base(&mut engine, &token_ids, args.ctx, args.stride)?;
    base_file.write_to_file(out_path)?;

    if json_output {
        crate::out_json!(&EvalKldBaseOutReportJson {
            kld_base_out: out_path,
            version: base_file.version,
            vocab_size: base_file.vocab_size,
            tokens: report.tokens,
            chunks: report.chunks,
            ppl: report.ppl,
            nll_sum: report.nll_sum,
        });
    } else {
        crate::out_println!(
            "KLD Base Written ({}): version={} vocab_size={} tokens={} ppl={:.6}",
            out_path.display(),
            base_file.version,
            base_file.vocab_size,
            report.tokens,
            report.ppl
        );
    }

    Ok((report, base_file))
}

/// Execute `flm eval --kld-base <FILE>` and report full KLD statistics (`L146.A.1`).
///
/// # Errors
/// Returns [`Error`] if `--kld-base` is missing, the base file has a magic/version/shape mismatch, or evaluation fails.
pub fn run_eval_kld_base_cli(
    args: &EvalPplCliArgs,
    backend: crate::backend::BackendKind,
    no_prerouter: bool,
    json_output: bool,
) -> Result<KldStatsReport> {
    let base_path = args.kld_base.as_deref().ok_or_else(|| {
        Error::Config("`flm eval --kld-base <FILE>` requires a base-logits file path".to_owned())
    })?;
    if let Some(ref out_path) = args.kld_base_out {
        let mut base_engine = load_eval_engine(args, backend, no_prerouter)?;
        let token_ids = match resolve_eval_corpus_tokens(&base_engine, args)? {
            Some(tokens) => tokens,
            None => DEFAULT_KLD_CORPUS_TOKENS.to_vec(),
        };
        let (_ppl, base_file) =
            collect_kld_base(&mut base_engine, &token_ids, args.ctx, args.stride)?;
        base_file.write_to_file(out_path)?;
    }

    let base_file = KldBaseFile::read_from_file(base_path)?;
    let mut engine = load_eval_engine(args, backend, no_prerouter)?;
    let override_tokens = resolve_eval_corpus_tokens(&engine, args)?;
    let stats = evaluate_kld_against_base(
        &mut engine,
        &base_file,
        override_tokens.as_deref(),
        None,
        None,
    )?;

    if json_output {
        crate::out_json!(&stats);
    } else {
        crate::out_println!(
            "KLD Evaluation against {} ({} tokens, {} chunks):",
            base_path.display(),
            stats.tokens,
            stats.chunks
        );
        crate::out_println!(
            "  PPL(base)      = {:.6} +/- {:.6}",
            stats.ppl_base,
            stats.ppl_base_std_err
        );
        crate::out_println!(
            "  PPL(Q)         = {:.6} +/- {:.6}",
            stats.ppl_candidate,
            stats.ppl_candidate_std_err
        );
        crate::out_println!(
            "  ln(PPL(Q)/PPL(base)) = {:.6} +/- {:.6}",
            stats.ln_ppl_ratio,
            stats.ln_ppl_ratio_std_err
        );
        crate::out_println!(
            "  KLD            : mean={:.6} +/- {:.6} median={:.6} p1={:.6} p5={:.6} p95={:.6} p99={:.6} max={:.6}",
            stats.kld.mean,
            stats.kld.std_err,
            stats.kld.median,
            stats.kld.p1,
            stats.kld.p5,
            stats.kld.p95,
            stats.kld.p99,
            stats.kld.max
        );
        crate::out_println!(
            "  Top-1 agreement: {:.4}% +/- {:.4}%",
            stats.top1_agreement * 100.0,
            stats.top1_agreement_std_err * 100.0
        );
        crate::out_println!(
            "  RMS delta_p    : rms={:.6} +/- {:.6} mean={:.6} median={:.6} p1={:.6} p5={:.6} p95={:.6} p99={:.6} max={:.6}",
            stats.rms_delta_p,
            stats.rms_delta_p_std_err,
            stats.delta_p.mean,
            stats.delta_p.median,
            stats.delta_p.p1,
            stats.delta_p.p5,
            stats.delta_p.p95,
            stats.delta_p.p99,
            stats.delta_p.max
        );
    }

    Ok(stats)
}

/// Execute `flm eval --task <hellaswag|winogrande|multiple-choice> --tasks-file <FILE> [--tasks <N>]` (`L146.A.2`).
///
/// # Errors
/// Returns [`Error`] if `--task` or `--tasks-file` is missing/invalid or task evaluation fails.
pub fn run_eval_task_cli(
    args: &EvalPplCliArgs,
    backend: crate::backend::BackendKind,
    no_prerouter: bool,
    json_output: bool,
) -> Result<TaskEvalReport> {
    let task_raw = args.task.as_deref().ok_or_else(|| {
        Error::Config(
            "`flm eval --tasks-file` requires `--task <hellaswag|winogrande|multiple-choice>`"
                .to_owned(),
        )
    })?;
    let task_kind = EvalTaskKind::parse_cli_str(task_raw)?;
    let tasks_file = args.tasks_file.as_deref().ok_or_else(|| {
        Error::Config(format!(
            "`flm eval --task {task_kind}` requires `--tasks-file <FILE>`"
        ))
    })?;

    let mut engine = load_eval_engine(args, backend, no_prerouter)?;
    let report = evaluate_task_file(&mut engine, task_kind, tasks_file, args.tasks)?;

    if json_output {
        crate::out_json!(&report);
    } else {
        crate::out_println!(
            "Task Evaluation ({}, file={}): {}/{} correct, accuracy={:.4} +/- {:.4}",
            report.task,
            tasks_file.display(),
            report.correct_tasks,
            report.evaluated_tasks,
            report.accuracy,
            report.accuracy_std_err
        );
    }

    Ok(report)
}

/// Unified entry point for `flm eval` subcommands handled by `cmd::eval` (`L111.A.4`, `L146.A.1`, `L146.A.2`).
///
/// Returns `Ok(true)` if the invocation was handled (`--task`, `--kld-base`, `--kld-base-out`, or `--ppl`),
/// or `Ok(false)` if it should fall through to `EvalCliArgs`.
///
/// # Errors
/// Propagates any error from task, KLD, or perplexity evaluation.
pub fn dispatch_eval_entry(
    args: &EvalPplCliArgs,
    backend: crate::backend::BackendKind,
    no_prerouter: bool,
    json_output: bool,
) -> Result<bool> {
    if args.task.is_some() || args.tasks_file.is_some() {
        let report = run_eval_task_cli(args, backend, no_prerouter, json_output)?;
        tracing::debug!(
            task = %report.task,
            evaluated_tasks = report.evaluated_tasks,
            accuracy = report.accuracy,
            "Task evaluation completed"
        );
        return Ok(true);
    }
    if args.kld_base.is_some() {
        let report = run_eval_kld_base_cli(args, backend, no_prerouter, json_output)?;
        tracing::debug!(
            kld_mean = report.kld.mean,
            top1_agreement = report.top1_agreement,
            "KLD evaluation against saved base completed"
        );
        return Ok(true);
    }
    if args.kld_base_out.is_some() {
        let (report, _base) = run_eval_kld_base_out_cli(args, backend, no_prerouter, json_output)?;
        tracing::debug!(ppl = report.ppl, "KLD base output generation completed");
        return Ok(true);
    }
    if args.ppl.is_some() {
        let report = run_eval_ppl_cli(args, backend, no_prerouter, json_output)?;
        tracing::debug!(ppl = report.ppl, "Perplexity evaluation completed");
        return Ok(true);
    }
    Ok(false)
}
