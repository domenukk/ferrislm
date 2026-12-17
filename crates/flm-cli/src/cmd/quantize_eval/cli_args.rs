//! Always-compiled CLI argument and subcommand definitions for `flm eval`, `flm finetune`,
//! `flm train-head`, `flm distil`, `flm pretrain`, and `flm adapter`.

use std::path::PathBuf;

use clap::{Args, Subcommand};

const DEFAULT_ADAPTER_MERGE_MAX_KL: f64 = 0.05;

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
        #[arg(long, default_value_t = DEFAULT_ADAPTER_MERGE_MAX_KL)]
        max_kl: f64,
    },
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
