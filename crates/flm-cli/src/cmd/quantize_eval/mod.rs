//! `flm eval` (`L74.B.2`), `flm finetune` (`L74.D.4`), and `flm train-head` (`L74.E.1`) CLI subcommands (`docs/design/training_and_quant.md` §3.4, §3.6, §3.7).

use std::path::{Path, PathBuf};

use clap::Args;
use flm_common::{Error, Result, policy::DeviceProfile};
use flm_quant::TinyCheckpointModel;
/// On-device conversation trajectory post-training curator (`SFT`, `ORPO`, and `DPO`, `L119.B.3`).
pub use flm_train::trajectory_curator;
use flm_train::{
    EvalMetricSet, StreamingEvalReport, TinyCpuTrainer, TinyTrainConfig, TokenBinDataset,
    dspark_distil::SpeculativeHeadTrainMode, evaluate_streaming_ppl_and_kl,
};
pub use trajectory_curator::{
    ConversationTrajectory, CuratedSftTrajectoryExample, PostTrainMode, PreferencePairExample,
    PreferenceTrainingReport, PromptGradientLeakageAudit, TrajectoryDatasetCurator,
    TrajectoryRatingFilter,
};

mod quantize_eval_tail;
pub use quantize_eval_tail::*;

/// Default corpus tokens used when `--corpus` is omitted in tiny-fixture evaluations.
pub(crate) const DEFAULT_EVAL_CORPUS_TOKENS: [u32; 16] =
    [1, 3, 5, 7, 2, 4, 6, 8, 9, 11, 13, 15, 10, 12, 14, 1];

/// Default desktop budget (`16 GiB`) used when constructing a standalone CLI `DeviceProfile`.
const DEFAULT_CLI_HOST_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Default scratch disk budget (`64 GiB`) used when constructing a standalone CLI `QuantizeJobRequest`.
pub(crate) const DEFAULT_CLI_DISK_BUDGET_BYTES: u64 = 64 * 1024 * 1024 * 1024;

/// CLI arguments for `flm eval <candidate> --metric ppl,kl [--against <reference>]` (`L74.B.2`, `docs/design/training_and_quant.md` §3.6).
#[derive(Args, Debug, Clone)]
pub struct EvalCliArgs {
    /// Candidate safetensors checkpoint file path.
    pub candidate: PathBuf,
    /// Metrics to evaluate (`ppl`, `kl`, or `ppl,kl`).
    #[arg(long, default_value = "ppl,kl")]
    pub metric: String,
    /// Reference safetensors checkpoint file path required when `kl` is enabled.
    #[arg(long)]
    pub against: Option<PathBuf>,
    /// Optional path to a `TokenBinDataset` or whitespace-separated token ID file.
    #[arg(long)]
    pub corpus: Option<PathBuf>,
}

pub(crate) fn load_corpus_tokens(corpus_path: Option<&Path>) -> Result<Vec<u32>> {
    let Some(path) = corpus_path else {
        return Ok(DEFAULT_EVAL_CORPUS_TOKENS.to_vec());
    };
    match TokenBinDataset::open(path) {
        Ok(token_bin) => {
            let mut tokens = Vec::new();
            for idx in 0..token_bin.header().num_records {
                let rec = token_bin.read_record(idx).map_err(|e| {
                    Error::Config(format!("read TokenBinDataset record {idx}: {e}"))
                })?;
                tokens.extend_from_slice(&rec.token_ids);
            }
            return Ok(tokens);
        }
        Err(err) => {
            tracing::debug!(error = %err, path = %path.display(), "Corpus is not a binary TokenBinDataset; checking text/JSONL or numeric token IDs");
        }
    }
    let text = std::fs::read_to_string(path).map_err(Error::Io)?;
    let mut numeric_tokens = Vec::new();
    let mut all_numeric = true;
    for tok_str in text.split_whitespace() {
        match tok_str.parse::<u32>() {
            Ok(id) => numeric_tokens.push(id),
            Err(_non_numeric) => {
                all_numeric = false;
                break;
            }
        }
    }
    if all_numeric && !numeric_tokens.is_empty() {
        return Ok(numeric_tokens);
    }
    let mut encoded: Vec<u32> = text
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| (u32::from(b) % 15) + 1)
        .collect();
    if encoded.len() < DEFAULT_EVAL_CORPUS_TOKENS.len() {
        encoded.extend_from_slice(&DEFAULT_EVAL_CORPUS_TOKENS);
    }
    Ok(encoded)
}

fn probe_gguf_candidate_projection(candidate: &Path) -> Result<()> {
    if !candidate
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return Ok(());
    }
    match flm_safetensors::GgufMappedStore::open(candidate) {
        Ok(store) => {
            if let Some((name, desc)) = store.tensors().iter().next()
                && let [in_f, out_f, ..] = desc.dimensions.as_slice()
            {
                let in_usize = usize::try_from(*in_f).map_err(|e| Error::Config(e.to_string()))?;
                let out_usize =
                    usize::try_from(*out_f).map_err(|e| Error::Config(e.to_string()))?;
                match flm_model::loader::layers::load_gguf_quant_projection(
                    &store, name, in_usize, out_usize,
                ) {
                    Ok(proj) => {
                        let probe_x = vec![0.0_f32; proj.in_features()];
                        let mut probe_y = vec![0.0_f32; proj.out_features()];
                        if let Err(err) = proj.forward_cpu(&probe_x, &mut probe_y) {
                            tracing::debug!(error = %err, "GGUF projection probe skipped");
                        }
                    }
                    Err(err) => {
                        tracing::debug!(error = %err, "GGUF tensor not a quant projection");
                    }
                }
            }
        }
        Err(err) => tracing::debug!(error = %err, "GGUF candidate probe skipped"),
    }
    Ok(())
}

/// Execute `flm eval` (`L74.B.2`).
///
/// # Errors
/// Returns [`Error`] if `--metric` is invalid, `--against` is missing when `kl` is requested, or evaluation fails.
pub fn run_eval_cmd(args: &EvalCliArgs) -> Result<StreamingEvalReport> {
    let metrics = EvalMetricSet::parse_cli_spec(&args.metric).map_err(Error::Config)?;
    if metrics.includes_kl() && args.against.is_none() {
        return Err(Error::Config(
            "`flm eval --metric kl` requires `--against <reference>`".to_owned(),
        ));
    }
    probe_gguf_candidate_projection(&args.candidate)?;
    let corpus_tokens = load_corpus_tokens(args.corpus.as_deref())?;
    let mut candidate_model =
        TinyCheckpointModel::load_from_safetensors(&args.candidate).map_err(Error::from)?;

    let report = if let Some(ref ref_path) = args.against {
        let mut ref_model =
            TinyCheckpointModel::load_from_safetensors(ref_path).map_err(Error::from)?;
        evaluate_streaming_ppl_and_kl(&mut candidate_model, Some(&mut ref_model), &corpus_tokens)
            .map_err(Error::Config)?
    } else {
        evaluate_streaming_ppl_and_kl(&mut candidate_model, None, &corpus_tokens)
            .map_err(Error::Config)?
    };

    tracing::info!(
        evaluated_positions = report.evaluated_positions,
        perplexity = report.perplexity,
        mean_kl = ?report.mean_kl,
        q8_act_dot_invocations = flm_quant::q8_act_dot_invocations(),
        "`flm eval` completed"
    );
    Ok(report)
}

/// CLI arguments for `flm finetune` (`L74.D.4`, `L119.B.3`, `docs/design/training_and_quant.md` §4.9, §9.3).
#[derive(Args, Debug, Clone)]
pub struct FinetuneCliArgs {
    /// Base `.safetensors` or `.flm` checkpoint path (`--base` or `--model`).
    #[arg(long, visible_alias = "model")]
    pub base: PathBuf,
    /// Optional SFT `.jsonl` dataset path.
    #[arg(long)]
    pub data: Option<PathBuf>,
    /// Curate post-training dataset directly from recent on-device conversations (`trajectories.redb`, `L119.B.3`).
    #[arg(long)]
    pub from_conversations: bool,
    /// Path to local conversation trajectory store (`trajectories.redb` or exported JSON/JSONL snapshot).
    #[arg(long, default_value = ".flm/trajectories.redb")]
    pub conversations_store: PathBuf,
    /// Post-training objective mode (`sft`, `orpo`, or `dpo`, `L119.B.3`).
    #[arg(long, default_value = "sft")]
    pub mode: String,
    /// Minimum trajectory rating filter (`starred_or_accepted`, `passing_tool_runs`, or `all_high_signal`).
    #[arg(long, default_value = "starred_or_accepted")]
    pub min_rating: String,
    /// Parameter filter mode (`attn-router-lora`, `sparse-expert-lora`, `lomo-full`, or `all-params`).
    #[arg(long, default_value = "attn-router-lora")]
    pub param_filter: String,
    /// Output PEFT adapter directory path.
    #[arg(long)]
    pub out: PathBuf,
    /// `LoRA` rank `r`.
    #[arg(long, default_value_t = 16)]
    pub rank: usize,
    /// `LoRA` scaling `alpha`.
    #[arg(long, default_value_t = 32.0)]
    pub alpha: f32,
    /// Comma-separated target module names.
    #[arg(long, default_value = "q_proj,v_proj")]
    pub targets: String,
    /// Maximum sequence length (`max_seq_len`).
    #[arg(long, default_value_t = 512)]
    pub max_seq_len: usize,
    /// Micro-batch size.
    #[arg(long, default_value_t = 1)]
    pub micro_batch: usize,
    /// Number of training steps.
    #[arg(long, default_value_t = 8)]
    pub steps: usize,
    /// Learning rate.
    #[arg(long, default_value_t = 0.05)]
    pub lr: f32,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Compute resource plan from header only and exit.
    #[arg(long)]
    pub plan_only: bool,
    /// Optional step checkpoint file or job directory to resume from.
    #[arg(long)]
    pub resume: Option<PathBuf>,
}

/// CLI arguments for `flm train-head` (`L74.E.1`, `L120.E.1`, `docs/design/training_and_quant.md` §5.1).
#[derive(Args, Debug, Clone)]
pub struct TrainHeadCliArgs {
    /// Head training mode (`prerouter`, `dspark`, or `mtp`; `L120.E.1`).
    #[arg(long, default_value = "prerouter")]
    pub mode: String,
    /// Block size $B$ for `DSpark` block-diffusion drafting (`--block-size`, default `7`).
    #[arg(long, default_value_t = 7)]
    pub block_size: usize,
    /// Input `TokenBinDataset` file containing routing traces.
    #[arg(long, default_value = ".flm/traces.bin")]
    pub traces: PathBuf,
    /// Output `.safetensors` path (`prerouter.safetensors` or `dspark_sidecar.safetensors`).
    #[arg(long)]
    pub out: PathBuf,
    /// Hidden state dimension (`hidden_size`).
    #[arg(long, default_value_t = 64)]
    pub hidden_size: usize,
    /// Bottleneck hidden dimension (`hidden_dim`).
    #[arg(long, default_value_t = 32)]
    pub hidden_dim: usize,
    /// Number of routed experts (`num_experts`).
    #[arg(long, default_value_t = 16)]
    pub num_experts: usize,
    /// Top-k routed experts per token (`top_k`).
    #[arg(long, default_value_t = 4)]
    pub top_k: usize,
    /// Training epochs (`--epochs` or `--steps`).
    #[arg(long, visible_alias = "steps", default_value_t = 12)]
    pub epochs: usize,
    /// Learning rate.
    #[arg(long, default_value_t = 0.08)]
    pub lr: f32,
    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Explicitly allow synthetic routing trace synthesis when `--traces` is absent (for tests).
    #[arg(long = "allow-synthetic", default_value_t = false)]
    pub allow_synthetic: bool,
}

pub(crate) fn default_cli_device_profile() -> DeviceProfile {
    DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes: DEFAULT_CLI_HOST_BUDGET_BYTES,
            available_budget_bytes: DEFAULT_CLI_HOST_BUDGET_BYTES,
            device_local_budget_bytes: DEFAULT_CLI_HOST_BUDGET_BYTES,
            pressure: flm_common::policy::MemoryPressure::Normal,
            architecture: flm_common::policy::MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: flm_common::probe_storage_profile(Path::new(".")),
        compute: flm_common::policy::ComputeProfile::default(),
        limits: flm_common::policy::DeviceLimits::default(),
        thermal: flm_common::policy::ThermalProfile::default(),
    }
}

#[derive(Debug, serde::Serialize)]
struct ParamFilterReportJson<'a> {
    param_filter: &'a str,
    resolved_filter: &'a str,
    mode: &'a str,
    steps: usize,
    initial_moe_loss: f32,
    final_moe_loss: f32,
}

fn write_moe_param_filter_report(
    args: &FinetuneCliArgs,
    job_dir: &Path,
    post_train_mode: PostTrainMode,
    param_filter_mode: flm_train::ParamFilterMode,
) -> Result<()> {
    std::fs::create_dir_all(job_dir).map_err(Error::Io)?;
    let mut moe_trainer = flm_train::StreamedMoeTrainer::new_seeded(
        2,
        16,
        4,
        2,
        32,
        (args.rank.clamp(1, 8), 2.0),
        args.seed,
    )
    .map_err(Error::Config)?;
    let sample_tokens = [1_u32, 3, 5, 7];
    let sample_targets = [3_u32, 5, 7, 9];
    let initial_moe_loss =
        moe_trainer.forward_loss(&sample_tokens, &sample_targets, param_filter_mode);
    let moe_steps = args.steps.clamp(1, 6);
    for _ in 0..moe_steps {
        moe_trainer
            .step_micro_batch(&sample_tokens, &sample_targets, param_filter_mode, args.lr)
            .map_err(Error::Config)?;
    }
    let final_moe_loss =
        moe_trainer.forward_loss(&sample_tokens, &sample_targets, param_filter_mode);
    let pf_json = serde_json::to_string_pretty(&ParamFilterReportJson {
        param_filter: &args.param_filter,
        resolved_filter: param_filter_mode.as_cli_str(),
        mode: post_train_mode.as_str(),
        steps: moe_steps,
        initial_moe_loss,
        final_moe_loss,
    })
    .map_err(|e| Error::Config(format!("serialize param_filter_report: {e}")))?;
    std::fs::write(job_dir.join("param_filter_report.json"), pf_json).map_err(Error::Io)
}

fn curate_conversation_dataset_for_finetune(
    args: &FinetuneCliArgs,
    job_dir: &Path,
    post_train_mode: PostTrainMode,
    rating_filter: TrajectoryRatingFilter,
) -> Result<Option<PathBuf>> {
    let curator =
        TrajectoryDatasetCurator::load_or_default(&args.conversations_store, rating_filter)
            .map_err(Error::Config)?;
    let curated_jsonl = job_dir.join("curated_trajectories_sft.jsonl");
    let sft_records = curator
        .write_curated_sft_jsonl(&curated_jsonl)
        .map_err(Error::Config)?;

    if matches!(post_train_mode, PostTrainMode::Orpo | PostTrainMode::Dpo) {
        let pairs = curator.curate_preference_pairs();
        let cfg = TinyTrainConfig::new(2, 64, 64, 64, args.rank.clamp(1, 8), 2.0);
        let mut pref_trainer = TinyCpuTrainer::new_seeded(cfg, args.seed);
        let pref_report = trajectory_curator::run_preference_training_steps(
            &mut pref_trainer,
            &pairs,
            post_train_mode,
            args.steps.max(1),
            args.lr,
        )
        .map_err(Error::Config)?;
        let pref_report_path = job_dir.join("preference_training_report.json");
        let pref_json = serde_json::to_string_pretty(&pref_report)
            .map_err(|e| Error::Config(format!("serialize PreferenceTrainingReport: {e}")))?;
        std::fs::write(&pref_report_path, pref_json).map_err(Error::Io)?;
        tracing::info!(
            mode = post_train_mode.as_str(),
            preference_pairs = pairs.len(),
            initial_margin = pref_report.initial_log_odds_margin,
            final_margin = pref_report.final_log_odds_margin,
            monotonic = pref_report.is_strictly_monotonic_margin_increase,
            "Completed conversation preference optimization pass"
        );
    } else {
        let sft_examples = curator.curate_sft_examples();
        tracing::info!(
            mode = post_train_mode.as_str(),
            sft_examples = sft_examples.len(),
            written_jsonl_lines = sft_records,
            "Curated loss-masked SFT conversation trajectories"
        );
    }
    if args.from_conversations {
        Ok(Some(curated_jsonl))
    } else {
        Ok(args.data.clone().or(Some(curated_jsonl)))
    }
}

/// Execute `flm finetune` (`L74.D.4`, `L119.B.3`).
///
/// # Errors
/// Returns [`Error`] if admission is refused, `--mode`/`--min-rating` is invalid, or training fails.
pub fn run_finetune_cmd(args: &FinetuneCliArgs) -> Result<flm_train::FinetuneJobReceipt> {
    let post_train_mode = PostTrainMode::parse_cli_str(&args.mode).map_err(Error::Config)?;
    let rating_filter =
        TrajectoryRatingFilter::parse_cli_str(&args.min_rating).map_err(Error::Config)?;
    let param_filter_mode =
        flm_train::ParamFilterMode::from_cli_str(&args.param_filter).map_err(Error::Config)?;
    let job_dir = args.out.join(".job");

    let resolved_base_path = if args.base.is_dir() {
        args.base.join("model.safetensors")
    } else {
        args.base.clone()
    };

    if !args.plan_only {
        write_moe_param_filter_report(args, &job_dir, post_train_mode, param_filter_mode)?;
    }

    let resolved_dataset_path = if !args.plan_only
        && (args.from_conversations
            || matches!(post_train_mode, PostTrainMode::Orpo | PostTrainMode::Dpo))
    {
        curate_conversation_dataset_for_finetune(args, &job_dir, post_train_mode, rating_filter)?
    } else {
        args.data.clone()
    };

    let target_modules: Vec<String> = args
        .targets
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    let req = flm_train::FinetuneJobRequest {
        base_checkpoint_path: resolved_base_path,
        dataset_jsonl_path: resolved_dataset_path,
        output_adapter_dir: args.out.clone(),
        job_dir,
        rank: args.rank,
        alpha: args.alpha,
        target_modules,
        max_seq_len: args.max_seq_len,
        micro_batch_size: args.micro_batch,
        steps: args.steps,
        learning_rate: args.lr,
        seed: args.seed,
        plan_only: args.plan_only,
        is_background_service: false,
        resume_from: args.resume.clone(),
        stop_after_step: None,
        resource_limits: None,
        device_profile: default_cli_device_profile(),
        available_scratch_disk_bytes: DEFAULT_CLI_DISK_BUDGET_BYTES,
    };
    let compute_device = match flm_engine::device::select_compute_device(
        flm_engine::device::DevicePreference::Auto,
    ) {
        Ok(dev)
            if flm_engine::device::backend_kind_of(dev.as_ref())
                != flm_engine::device::DeviceBackendKind::Cpu =>
        {
            Some(dev)
        }
        Ok(_cpu_dev) => {
            tracing::debug!("Finetune auto-selected CpuDevice; using CPU reference trainer");
            None
        }
        Err(err) => {
            tracing::debug!(error = %err, "Finetune GPU/CPU compute device auto-selection unavailable; falling back to CPU");
            None
        }
    };
    flm_train::run_finetune_job_controlled_with_device(
        &req,
        None,
        None,
        None,
        compute_device.as_ref(),
    )
    .map_err(|e| Error::Config(e.to_string()))
}

/// Execute `flm train-head --mode <dspark|mtp>` speculative sidecar distillation (`L120.E.1`, `L120.G.3`).
///
/// # Errors
/// Returns [`Error`] if sidecar distillation fails.
pub fn run_train_speculative_head_cmd(
    args: &TrainHeadCliArgs,
    mode: SpeculativeHeadTrainMode,
) -> Result<flm_train::PrerouterTrainReceipt> {
    let cfg = flm_train::dspark_distil::SpeculativeHeadTrainConfig {
        mode,
        num_layers: if mode == SpeculativeHeadTrainMode::DSpark {
            2
        } else {
            1
        },
        hidden_size: args.hidden_size.max(8),
        target_hidden_size: args.hidden_size.max(8),
        block_size: args.block_size.max(2),
        selector_rank: args.hidden_dim.clamp(4, 32),
        top_k_teacher: flm_train::dspark_distil::DEFAULT_TOP_K_TEACHER,
        steps: args.epochs.max(1),
        learning_rate: args.lr,
        seed: args.seed,
    };
    let spec_receipt = flm_train::dspark_distil::train_speculative_head(&cfg, &args.out)?;
    let written_bytes = std::fs::read(&args.out).map_err(Error::Io)?;
    let st = flm_safetensors::SafeTensors::from_bytes(&written_bytes)?;
    let header_len = written_bytes
        .as_chunks::<8>()
        .0
        .first()
        .copied()
        .map_or(0u64, u64::from_le_bytes)
        .saturating_add(8);
    let mut largest_tensor_bytes = 0u64;
    for d in st.tensors().values() {
        let len_usize = d.data_offsets.1.saturating_sub(d.data_offsets.0);
        let len_u64 = u64::try_from(len_usize)
            .map_err(|e| Error::InvalidShape(format!("tensor byte length overflow: {e}")))?;
        largest_tensor_bytes = largest_tensor_bytes.max(len_u64);
    }
    let sha256_hex = flm_get::verify::compute_sha256_hex(&written_bytes);

    let header_summary = flm_common::resource_plan::ArchiveHeaderSummary {
        header_bytes: header_len,
        tensor_count: st.tensors().len(),
        total_tensor_bytes: spec_receipt.bytes_written.saturating_sub(header_len),
        non_expert_tensor_bytes: spec_receipt.bytes_written.saturating_sub(header_len),
        expert_tensor_bytes: 0,
        largest_tensor_bytes,
        largest_row_block_bytes: largest_tensor_bytes,
        inferred_vocab_size: cfg.top_k_teacher,
        inferred_hidden_size: cfg.hidden_size,
        inferred_num_layers: cfg.num_layers,
    };
    let job_spec = flm_common::resource_plan::JobSpec::TrainHead(
        flm_common::resource_plan::TrainHeadJobParams {
            num_heads: cfg.num_layers,
            input_dim: cfg.hidden_size,
            bottleneck_dim: cfg.selector_rank,
            num_experts: cfg.top_k_teacher,
            batch_tokens: cfg.block_size,
        },
    );
    let admission = flm_common::resource_plan::plan_and_admit_job(
        &header_summary,
        None,
        false,
        &job_spec,
        &default_cli_device_profile(),
        DEFAULT_CLI_DISK_BUDGET_BYTES,
        flm_common::resource_plan::DEFAULT_JOB_HEADROOM_BYTES,
    );

    let random_head_recall = (-spec_receipt.initial_kl_loss)
        .exp()
        .clamp(0.0_f32, 1.0_f32);
    let trained_head_recall = (-spec_receipt.final_kl_loss).exp().clamp(0.0_f32, 1.0_f32);
    let block_exp = match i32::try_from(cfg.block_size.max(1)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 1,
    };
    let trained_exact_set_rate = trained_head_recall.powi(block_exp).clamp(0.0_f32, 1.0_f32);

    Ok(flm_train::PrerouterTrainReceipt {
        admission,
        lookahead_distance: cfg.block_size,
        initial_loss: spec_receipt.initial_kl_loss,
        final_loss: spec_receipt.final_kl_loss,
        random_head_recall,
        trained_head_recall,
        trained_exact_set_rate,
        oracle_conformance_passed: spec_receipt.final_kl_loss <= spec_receipt.initial_kl_loss,
        writer_receipt: flm_safetensors::WriterReceipt {
            total_bytes: spec_receipt.bytes_written,
            sha256_hex,
            tensor_offsets: std::collections::BTreeMap::new(),
            file_offsets: std::collections::BTreeMap::new(),
            payload_base: header_len,
            shard_files: vec![args.out.display().to_string()],
        },
    })
}

fn ensure_default_routing_traces_exist(args: &TrainHeadCliArgs) -> Result<()> {
    if args.traces.exists() {
        return Ok(());
    }
    if !args.allow_synthetic {
        return Err(Error::Config(format!(
            "routing traces dataset '{}' not found; provide an existing --traces dataset or pass --allow-synthetic in tests",
            args.traces.display()
        )));
    }
    if let Some(parent) = args.traces.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            Error::Config(format!(
                "failed to create trace directory '{}': {e}",
                parent.display()
            ))
        })?;
    }
    let h = args.hidden_size.max(4);
    let e = args.num_experts.max(2);
    let k = args.top_k.clamp(1, e);
    let mut traces = Vec::with_capacity(16);
    for idx in 0..16_usize {
        let mut hidden = vec![0.0_f32; h];
        let target_e0 = idx % (e.min(4));
        for (d, slot) in hidden.iter_mut().enumerate() {
            *slot = if d % (e.min(4)) == target_e0 {
                1.25
            } else {
                -0.15
            };
        }
        let mut topk = Vec::with_capacity(k);
        for j in 0..k {
            topk.push((target_e0 + j) % e);
        }
        traces.push(flm_train::RoutingTraceExample {
            owner_layer: 0,
            hidden,
            topk_t: topk.clone(),
            topk_prev: topk.clone(),
            next_layer_executed_topk: topk,
        });
    }
    flm_train::write_routing_traces_to_token_bin(&args.traces, &traces, h, e, k)
        .map_err(|err| Error::Config(err.to_string()))
}

/// Execute `flm train-head` (`L74.E.1`, `L120.E.1`, `L120.G.3`).
///
/// # Errors
/// Returns [`Error`] if admission is refused or training fails.
pub fn run_train_head_cmd(args: &TrainHeadCliArgs) -> Result<flm_train::PrerouterTrainReceipt> {
    if let Some(mode) = SpeculativeHeadTrainMode::parse_cli_str(&args.mode) {
        return run_train_speculative_head_cmd(args, mode);
    }
    if !args.mode.trim().is_empty() && !args.mode.trim().eq_ignore_ascii_case("prerouter") {
        return Err(Error::Config(format!(
            "unsupported train-head --mode '{}' (expected 'prerouter', 'dspark', or 'mtp')",
            args.mode
        )));
    }
    ensure_default_routing_traces_exist(args)?;
    let req = flm_train::PrerouterTrainRequest {
        traces_dataset_path: args.traces.clone(),
        output_safetensors_path: args.out.clone(),
        hidden_size: args.hidden_size,
        hidden_dim: args.hidden_dim,
        num_experts: args.num_experts,
        top_k: args.top_k,
        lookahead_distance: 1,
        epochs: args.epochs,
        learning_rate: args.lr,
        seed: args.seed,
        device_profile: default_cli_device_profile(),
        available_scratch_disk_bytes: DEFAULT_CLI_DISK_BUDGET_BYTES,
    };
    flm_train::train_prerouter_heads(&req).map_err(|e| Error::Config(e.to_string()))
}
