//! Adapter management (`flm adapter`) and teacher-student distillation / pre-training (`flm distil`, `flm pretrain`) CLI subcommands (`L74.D.3`, `L74.D.4`, `L119.B.4`, `L139.B.1`).

use std::path::{Path, PathBuf};

use clap::{Args, Subcommand};
use flm_common::{Error, Result};
use flm_quant::QuantizationPolicyTable;
use flm_train::{
    AdapterConversionReceipt, AdapterMergeReceipt, AdapterMergeRequest, DEFAULT_MERGE_MAX_KL,
    convert_legacy_adapter_to_peft, merge_adapter_into_quantized_checkpoint,
};

use super::{
    DEFAULT_CLI_DISK_BUDGET_BYTES, DEFAULT_EVAL_CORPUS_TOKENS, default_cli_device_profile,
    load_corpus_tokens,
};

/// CLI subcommands for `flm adapter <list|activate|deactivate|convert|merge>` (`L74.D.3`, `L74.D.4`).
#[derive(Subcommand, Debug, Clone)]
pub enum AdapterSubcommand {
    /// List available PEFT and legacy adapters in a directory (`L74.D.4`).
    List {
        /// Directory containing adapters.
        #[arg(long, default_value = "adapters")]
        dir: PathBuf,
    },
    /// Activate an adapter for a conversation ID (`L74.D.4`).
    Activate {
        /// Conversation ID.
        #[arg(long, default_value = "default")]
        conversation: String,
        /// Path to PEFT adapter directory or `.safetensors` file.
        adapter: PathBuf,
        /// Store directory for conversation adapter persistence (populated from global `--store-dir`).
        #[arg(skip = PathBuf::from(".flm"))]
        store_dir: PathBuf,
    },
    /// Deactivate the active adapter for a conversation ID (`L74.D.4`).
    Deactivate {
        /// Conversation ID.
        #[arg(long, default_value = "default")]
        conversation: String,
        /// Store directory for conversation adapter persistence (populated from global `--store-dir`).
        #[arg(skip = PathBuf::from(".flm"))]
        store_dir: PathBuf,
    },
    /// Convert a legacy `lora_{tier}.safetensors` file into PEFT layout (`adapter_model.safetensors` + `adapter_config.json`).
    Convert {
        /// Source legacy `.safetensors` adapter file path.
        src: PathBuf,
        /// Destination PEFT directory path.
        out_dir: PathBuf,
        /// Optional `lora_alpha` override written to `adapter_config.json`.
        #[arg(long)]
        alpha: Option<f32>,
        /// Optional base checkpoint SHA-256 digest recorded in `adapter_config.json`.
        #[arg(long)]
        base_digest: Option<String>,
    },
    /// Merge a `LoRA` adapter (`dequant(W) + (alpha / r) * B * A`) into a quantized checkpoint gated by `flm eval` (`L74.D.3`).
    Merge {
        /// Source checkpoint path (`Plain`, `Affine4`, or `Affine8`).
        #[arg(long)]
        base: PathBuf,
        /// Adapter directory (`PEFT`) or legacy `.safetensors` file.
        #[arg(long)]
        adapter: PathBuf,
        /// Output merged and re-quantized `.safetensors` checkpoint path.
        #[arg(long)]
        out: PathBuf,
        /// Maximum allowed mean KL divergence vs unmerged adapter forward pass (`default: 0.05`).
        #[arg(long, default_value_t = DEFAULT_MERGE_MAX_KL)]
        max_kl: f64,
    },
}

/// Execute `flm adapter convert` (`L74.D.3`).
///
/// # Errors
/// Returns [`Error`] if conversion or writer verification fails.
pub fn run_adapter_convert_cmd(
    src: &Path,
    out_dir: &Path,
    alpha: Option<f32>,
    base_digest: Option<String>,
) -> Result<AdapterConversionReceipt> {
    convert_legacy_adapter_to_peft(src, out_dir, alpha, base_digest).map_err(Error::Config)
}

/// Execute `flm adapter merge` (`L74.D.3`).
///
/// # Errors
/// Returns [`Error`] if merge or the streaming KL quality gate fails.
pub fn run_adapter_merge_cmd(
    base: &Path,
    adapter: &Path,
    out: &Path,
    max_kl: f64,
) -> Result<AdapterMergeReceipt> {
    let resolved_base = if base.is_dir() {
        base.join("model.safetensors")
    } else {
        base.to_path_buf()
    };
    let req = AdapterMergeRequest {
        base_checkpoint_path: resolved_base,
        adapter_path: adapter.to_path_buf(),
        dst_checkpoint_path: out.to_path_buf(),
        policy: QuantizationPolicyTable::default(),
        eval_corpus_tokens: DEFAULT_EVAL_CORPUS_TOKENS.to_vec(),
        max_allowed_kl: max_kl,
    };
    merge_adapter_into_quantized_checkpoint(&req).map_err(Error::Config)
}

fn execute_adapter_list(dir: &Path) -> Result<()> {
    let entries = flm_train::list_adapters_in_dir(dir).map_err(Error::Config)?;
    if crate::output::is_json() {
        crate::out_json!(&entries);
    } else if entries.is_empty() {
        crate::out_println!("No adapters found in {}", dir.display());
    } else {
        crate::out_println!("Adapters in {} ({}):", dir.display(), entries.len());
        for entry in &entries {
            crate::out_println!(
                "  {} (rank={}, scale={:.2}, path={})",
                entry.name,
                entry.rank,
                entry.scale,
                entry.path.display()
            );
        }
    }
    tracing::info!(count = entries.len(), "`flm adapter list` completed");
    Ok(())
}

const STATUS_ACTIVATED: &str = "activated";
const STATUS_DEACTIVATED: &str = "deactivated";
const STATUS_CONVERTED: &str = "converted";
const STATUS_MERGED: &str = "merged";

#[derive(Debug, serde::Serialize)]
struct AdapterActivateReportJson<'a> {
    status: &'static str,
    conversation: &'a str,
    adapter: &'a str,
    rank: usize,
    scale: f32,
    path: &'a Path,
}

#[derive(Debug, serde::Serialize)]
struct AdapterDeactivateReportJson<'a> {
    status: &'static str,
    conversation: &'a str,
    removed: bool,
}

#[derive(Debug, serde::Serialize)]
struct AdapterConvertReportJson<'a> {
    status: &'static str,
    weights_path: &'a Path,
    config_path: &'a Path,
    converted_targets: usize,
    rank: usize,
    alpha: f32,
}

#[derive(Debug, serde::Serialize)]
struct AdapterMergeReportJson<'a> {
    status: &'static str,
    output_checkpoint_path: &'a Path,
    merged_projection_count: usize,
    applied_scale: f32,
    mean_kl: Option<f64>,
    max_kl: Option<f64>,
}

fn execute_adapter_activate(conversation: &str, adapter: &Path, store_dir: &Path) -> Result<()> {
    let mut store =
        flm_train::ConversationAdapterStore::load_from_dir(store_dir).map_err(Error::Config)?;
    let entry = store
        .activate(conversation, adapter)
        .map_err(Error::Config)?;
    store.save_to_dir(store_dir).map_err(Error::Config)?;
    if crate::output::is_json() {
        crate::out_json!(&AdapterActivateReportJson {
            status: STATUS_ACTIVATED,
            conversation,
            adapter: &entry.name,
            rank: entry.rank,
            scale: entry.scale,
            path: &entry.path,
        });
    } else {
        crate::out_println!(
            "Activated adapter '{}' (rank={}, scale={:.2}) for conversation '{}'",
            entry.name,
            entry.rank,
            entry.scale,
            conversation
        );
    }
    tracing::info!(
        conversation = %conversation,
        adapter = %entry.name,
        scale = entry.scale,
        "`flm adapter activate` completed"
    );
    Ok(())
}

fn execute_adapter_deactivate(conversation: &str, store_dir: &Path) -> Result<()> {
    let mut store =
        flm_train::ConversationAdapterStore::load_from_dir(store_dir).map_err(Error::Config)?;
    let removed = store.deactivate(conversation);
    store.save_to_dir(store_dir).map_err(Error::Config)?;
    if crate::output::is_json() {
        crate::out_json!(&AdapterDeactivateReportJson {
            status: STATUS_DEACTIVATED,
            conversation,
            removed: removed.is_some(),
        });
    } else {
        crate::out_println!("Deactivated adapter for conversation '{conversation}'");
    }
    tracing::info!(conversation = %conversation, "`flm adapter deactivate` completed");
    Ok(())
}

fn execute_adapter_convert(
    src: &Path,
    out_dir: &Path,
    alpha: Option<f32>,
    base_digest: Option<String>,
) -> Result<()> {
    let receipt = run_adapter_convert_cmd(src, out_dir, alpha, base_digest)?;
    if crate::output::is_json() {
        crate::out_json!(&AdapterConvertReportJson {
            status: STATUS_CONVERTED,
            weights_path: &receipt.weights_path,
            config_path: &receipt.config_path,
            converted_targets: receipt.converted_targets,
            rank: receipt.adapter_config.r,
            alpha: receipt.adapter_config.lora_alpha,
        });
    } else {
        crate::out_println!(
            "Converted adapter to PEFT bundle at {} (targets={}, rank={}, alpha={:.1})",
            out_dir.display(),
            receipt.converted_targets,
            receipt.adapter_config.r,
            receipt.adapter_config.lora_alpha
        );
    }
    tracing::info!(
        weights = %receipt.weights_path.display(),
        config = %receipt.config_path.display(),
        targets = receipt.converted_targets,
        "`flm adapter convert` completed"
    );
    Ok(())
}

fn execute_adapter_merge(base: &Path, adapter: &Path, out: &Path, max_kl: f64) -> Result<()> {
    let receipt = run_adapter_merge_cmd(base, adapter, out, max_kl)?;
    if crate::output::is_json() {
        crate::out_json!(&AdapterMergeReportJson {
            status: STATUS_MERGED,
            output_checkpoint_path: out,
            merged_projection_count: receipt.merged_projection_count,
            applied_scale: receipt.applied_scale,
            mean_kl: receipt.eval_report.mean_kl,
            max_kl: receipt.eval_report.max_kl,
        });
    } else {
        crate::out_println!(
            "Merged {} projection(s) into {} (scale={:.2}, mean_kl={:?})",
            receipt.merged_projection_count,
            out.display(),
            receipt.applied_scale,
            receipt.eval_report.mean_kl
        );
    }
    tracing::info!(
        merged_projections = receipt.merged_projection_count,
        applied_scale = receipt.applied_scale,
        mean_kl = ?receipt.eval_report.mean_kl,
        "`flm adapter merge` completed"
    );
    Ok(())
}

/// Dispatch `flm adapter <subcommand>` (`L74.D.3`, `L74.D.4`).
///
/// # Errors
/// Propagates errors from adapter subcommands.
pub fn run_adapter_cmd(sub: &AdapterSubcommand) -> Result<()> {
    match sub {
        AdapterSubcommand::List { dir } => execute_adapter_list(dir),
        AdapterSubcommand::Activate {
            conversation,
            adapter,
            store_dir,
        } => execute_adapter_activate(conversation, adapter, store_dir),
        AdapterSubcommand::Deactivate {
            conversation,
            store_dir,
        } => execute_adapter_deactivate(conversation, store_dir),
        AdapterSubcommand::Convert {
            src,
            out_dir,
            alpha,
            base_digest,
        } => execute_adapter_convert(src, out_dir, *alpha, base_digest.clone()),
        AdapterSubcommand::Merge {
            base,
            adapter,
            out,
            max_kl,
        } => execute_adapter_merge(base, adapter, out, *max_kl),
    }
}

/// Evaluate frequency-stratified mixed-precision expert quantization (`4-bit` hot head / `2-3 bit` cold tail)
/// for a layer activation histogram and expert weight tensors (`L97.C.2`).
///
/// # Errors
/// Returns [`Error`] if quantization of any expert bundle fails.
pub fn evaluate_frequency_stratified_expert_policy(
    histogram: &flm_quant::LayerExpertActivationHistogram,
    hot_fraction: f32,
    cold_bit_width: flm_quant::ExpertBitWidth,
    hidden_size: usize,
    intermediate_size: usize,
    expert_weights: &[(Vec<f32>, Vec<f32>, Vec<f32>)],
) -> Result<flm_quant::FrequencyStratifiedEvalSummary> {
    flm_quant::evaluate_frequency_stratified_layer_quant(
        histogram,
        hot_fraction,
        cold_bit_width,
        hidden_size,
        intermediate_size,
        expert_weights,
    )
}

/// CLI arguments for `flm distil` (`L119.B.4`, `docs/design/training_and_quant.md` §9.2, §9.3).
#[derive(Args, Debug, Clone)]
pub struct DistilCliArgs {
    /// Path to the teacher `.safetensors` or `.flm` checkpoint (`--teacher`).
    #[arg(long)]
    pub teacher: PathBuf,
    /// Optional path to the student `.safetensors` or `.flm` checkpoint (`--student`).
    #[arg(long)]
    pub student: Option<PathBuf>,
    /// Optional corpus / prompts path (`--prompts` or `--corpus`).
    #[arg(long, visible_alias = "corpus")]
    pub prompts: Option<PathBuf>,
    /// Top-$K$ teacher logit truncation count (`64`, `128`, or `256`; default `128`).
    #[arg(long, default_value_t = 128)]
    pub top_k: usize,
    /// Sparse KL blend weight $\alpha \in [0, 1]$ (`alpha * KL + (1 - alpha) * CE`, default `0.7`).
    #[arg(long, default_value_t = 0.7)]
    pub kl_alpha: f32,
    /// Minimum teacher retained probability mass floor (`default: 0.85`).
    #[arg(long, default_value_t = 0.85)]
    pub coverage_floor: f32,
    /// Maximum sequence length (`--seq-len`).
    #[arg(long, default_value_t = 1024)]
    pub seq_len: usize,
    /// Student hidden dimension (`--hidden-size`).
    #[arg(long, default_value_t = 64)]
    pub hidden_size: usize,
    /// Number of student alignment steps (`--steps`).
    #[arg(long, default_value_t = 8)]
    pub steps: usize,
    /// Learning rate (`--lr`).
    #[arg(long, default_value_t = 0.08)]
    pub lr: f32,
    /// Deterministic PRNG seed (`--seed`).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Output distilled student checkpoint path (`--out`).
    #[arg(long)]
    pub out: PathBuf,
    /// Compute the two-phase `ResourcePlan` and exit without executing Phase 1 or Phase 2.
    #[arg(long)]
    pub plan_only: bool,
}

/// CLI arguments for `flm pretrain` (`L119.B.4`, `docs/design/training_and_quant.md` §9.2, §9.3).
#[derive(Args, Debug, Clone)]
pub struct PretrainCliArgs {
    /// Architecture preset (`nano-15m`, `micro-moe-120m`, or `compact-350m`).
    #[arg(long, default_value = "nano-15m")]
    pub arch: String,
    /// Optional corpus path (`TokenBinDataset`, text file, or workspace directory).
    #[arg(long)]
    pub corpus: Option<PathBuf>,
    /// Context window length (`--seq-len`).
    #[arg(long, default_value_t = 16)]
    pub seq_len: usize,
    /// Optional sliding window stride (`--stride`, defaults to `seq_len / 2`).
    #[arg(long)]
    pub stride: Option<usize>,
    /// Vocabulary size (`--vocab-size`, default `256`).
    #[arg(long, default_value_t = 256)]
    pub vocab_size: usize,
    /// Effective hidden dimension (`--hidden-size`, default `64`).
    #[arg(long, default_value_t = 64)]
    pub hidden_size: usize,
    /// Number of optimization steps (`--steps`).
    #[arg(long, default_value_t = 8)]
    pub steps: usize,
    /// Learning rate (`--lr`).
    #[arg(long, default_value_t = 0.08)]
    pub lr: f32,
    /// Deterministic PRNG seed (`--seed`).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Output pretrained checkpoint path (`--out`).
    #[arg(long)]
    pub out: PathBuf,
    /// Compute the `ResourcePlan` and exit without training.
    #[arg(long)]
    pub plan_only: bool,
}

/// Execute `flm distil` (`L119.B.4`).
///
/// # Errors
/// Returns [`Error`] if admission is refused, teacher coverage falls below `coverage_floor`, or distillation fails.
pub fn run_distil_cmd(args: &DistilCliArgs) -> Result<flm_train::student::DistilPlaygroundReceipt> {
    let corpus_tokens = load_corpus_tokens(args.prompts.as_deref())?;
    let req = flm_train::student::DistilPlaygroundRequest {
        teacher_checkpoint_path: args.teacher.clone(),
        student_checkpoint_path: args.student.clone(),
        output_path: args.out.clone(),
        corpus_tokens,
        top_k: args.top_k,
        kl_alpha: args.kl_alpha,
        coverage_floor: args.coverage_floor,
        student_hidden_size: args.hidden_size,
        steps: args.steps,
        learning_rate: args.lr,
        seed: args.seed,
        plan_only: args.plan_only,
        device_profile: default_cli_device_profile(),
        available_scratch_disk_bytes: DEFAULT_CLI_DISK_BUDGET_BYTES,
    };
    flm_train::student::run_two_phase_teacher_student_distil(&req)
        .map_err(|e| Error::Config(e.to_string()))
}

fn validate_pretrain_corpus_path(path: &Path) -> Result<()> {
    if !path.exists() {
        return Err(Error::Config(format!(
            "pretrain corpus path does not exist: {}",
            path.display()
        )));
    }
    if path.is_file() {
        let meta = std::fs::metadata(path).map_err(|e| {
            Error::Config(format!(
                "failed reading pretrain corpus metadata for {}: {e}",
                path.display()
            ))
        })?;
        if meta.len() == 0 {
            return Err(Error::Config(format!(
                "pretrain corpus file is empty: {}",
                path.display()
            )));
        }
        match std::fs::read_to_string(path) {
            Ok(raw) if raw.trim().is_empty() => {
                return Err(Error::Config(format!(
                    "pretrain corpus file contains only whitespace: {}",
                    path.display()
                )));
            }
            Ok(_) => {}
            Err(err) => {
                tracing::debug!(error = %err, path = %path.display(), "pretrain corpus is binary/non-UTF-8; delegating to OptDataset::from_path");
            }
        }
    }
    Ok(())
}

/// Execute `flm pretrain` (`L119.B.4`, `L139.B.1`).
///
/// # Errors
/// Returns [`Error::Config`] if `--corpus` is missing or empty, `--arch` is invalid, admission is refused, or pre-training fails.
pub fn run_pretrain_cmd(args: &PretrainCliArgs) -> Result<flm_train::student::PretrainJobReceipt> {
    let arch =
        flm_train::student::PretrainArchPreset::parse_cli_str(&args.arch).map_err(Error::Config)?;
    let seq_len = args.seq_len.max(2);
    let stride = args.stride.unwrap_or_else(|| (seq_len >> 1).max(1));
    let ds_cfg = flm_train::student::OptDatasetConfig {
        seq_len,
        stride,
        val_split: 0.2,
        seed: args.seed,
    };
    let Some(ref path) = args.corpus else {
        return Err(Error::Config(
            "`flm pretrain` requires `--corpus <PATH>` pointing to a non-empty training corpus"
                .to_owned(),
        ));
    };
    validate_pretrain_corpus_path(path)?;
    let dataset = flm_train::student::OptDataset::from_path(path, args.vocab_size.max(64), ds_cfg)
        .map_err(|e| Error::Config(e.to_string()))?;
    let req = flm_train::student::PretrainJobRequest {
        arch,
        dataset,
        output_path: args.out.clone(),
        vocab_size: args.vocab_size.max(64),
        hidden_size: args.hidden_size.max(64),
        steps: args.steps,
        learning_rate: args.lr,
        seed: args.seed,
        plan_only: args.plan_only,
        device_profile: default_cli_device_profile(),
        available_scratch_disk_bytes: DEFAULT_CLI_DISK_BUDGET_BYTES,
    };
    flm_train::student::run_pretrain_job(&req).map_err(|e| Error::Config(e.to_string()))
}
