//! CLI subcommands hierarchy and argument structures for flm (`L131.D.1`, `L138.E.1`, `L140.C.2`).

use std::path::PathBuf;

use clap::{Args, Subcommand};
use flm_cli::cmd;

/// CLI arguments for `flm search` (extracted to keep `Commands::augment_subcommands` stack-compact).
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub(crate) struct SearchCliArgs {
    /// Optional free-text query string.
    pub(crate) query: Option<String>,
    /// Sort order (`optimal`, `trending`, `stars`, `novelty`, `downloads`, `velocity`).
    #[arg(long, default_value = "optimal")]
    pub(crate) sort: String,
    /// Modality filter (`all`, `multimodal`, `vision`, `audio`, `video`, `omni`, `text-only`, `reasoning`, `tools`).
    #[arg(long, default_value = "all")]
    pub(crate) modality: String,
    /// Parameter size bucket (`all`, `<1b`, `1b-3b`, `4b`, `8b`, `10b-20b`, `20b+`).
    #[arg(long, default_value = "all")]
    pub(crate) size: String,
    /// Optional single-device or cluster RAM budget for `optimal` ranking & fit (e.g. `40.8G`, `71.4G`).
    #[arg(long, value_name = "SPEC")]
    pub(crate) ram_budget: Option<String>,
    /// Number of cluster/swarm nodes contributing to `--ram-budget` (`1` for single device).
    #[arg(
        long,
        default_value_t = flm_get::DEFAULT_CLUSTER_NODE_COUNT,
        value_name = "N"
    )]
    pub(crate) cluster_nodes: u16,
    /// Maximum number of models to return.
    #[arg(long, default_value_t = 10)]
    pub(crate) limit: usize,
}

/// CLI arguments for `flm init` (extracted to keep `Commands::augment_subcommands` stack-compact).
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub(crate) struct InitCliArgs {
    /// Onboarding pathway (`1`: official ferrisLM, `2`: `HuggingFace` repo, `3`: local checkpoint, `4`: remote server).
    #[arg(long, default_value_t = 1)]
    pub(crate) pathway: u8,
    /// Model ID, Hugging Face repo (`owner/repo`), or remote model identifier.
    #[arg(long)]
    pub(crate) model: Option<String>,
    /// Local checkpoint directory path (required for `--pathway 3`).
    #[arg(long)]
    pub(crate) checkpoint_dir: Option<PathBuf>,
    /// Remote provider preset for `--pathway 4` (`flm-serve`, `openai`, `anthropic`, `gemini`, `ollama`).
    #[arg(long, value_enum, default_value_t = cmd::RemoteProviderPreset::FlmServe)]
    pub(crate) provider: cmd::RemoteProviderPreset,
    /// Optional remote endpoint URL override for `--pathway 4`.
    #[arg(long)]
    pub(crate) endpoint_url: Option<String>,
    /// Optional environment variable name storing the API key for `--pathway 4` (written as `env:<VAR>`).
    #[arg(long)]
    pub(crate) api_key_env: Option<String>,
    /// Output path for generated `agent.toml` configuration file.
    #[arg(long, default_value = cmd::DEFAULT_AGENT_TOML_FILENAME)]
    pub(crate) config_out: PathBuf,
}

/// CLI arguments for `flm replay` (extracted to keep `Commands::augment_subcommands` stack-compact).
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub(crate) struct ReplayCliArgs {
    /// Path to recorded `.json` or `.jsonl` trajectory file.
    pub(crate) trajectory: PathBuf,
    /// Replay mode (`deterministic`, `differential`, or `step-through`).
    #[arg(long, default_value = "deterministic")]
    pub(crate) mode: String,
    /// Candidate model identifier (required when `--mode differential` is selected).
    #[arg(long)]
    pub(crate) candidate_model: Option<String>,
}

/// Specialized benchmark subcommands (`flm bench <subcommand>`).
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub(crate) enum BenchSubcommand {
    // Track L48.2
    /// Measure cross-layer MoE gate lookahead recall, cold-cache stall reduction, and TPOT across slot budgets.
    #[command(name = "moe-prefetch")]
    MoePrefetch {
        /// Path to model directory (auto-discovered from installed models if omitted).
        #[arg(long = "model")]
        model_dir: Option<PathBuf>,
        /// Evict / reset slot cache between tokens to measure cold-cache DMA/OPFS stall latency.
        #[arg(long)]
        cold_cache: bool,
        /// Optional slot budget override in MiB.
        #[arg(long)]
        slot_budget_mb: Option<usize>,
        /// Number of decode steps to evaluate per slot budget.
        #[arg(long, default_value_t = 16)]
        tokens: usize,
        /// Explicitly allow synthetic MoE gate fixtures when full checkpoint or GPU is absent (for tests).
        #[arg(long = "allow-synthetic", default_value_t = false)]
        allow_synthetic: bool,
    },
    // Track L67.7.4
    /// In-browser harness benchmark measuring OPFS->VRAM bandwidth (R) and expert-cache hit rate (h).
    #[command(name = "browser")]
    Browser {
        /// Path to model checkpoint directory (auto-discovered from installed models if omitted).
        #[arg(long = "model")]
        model_dir: Option<PathBuf>,
        /// Optional command invocation override to record in provenance.
        #[arg(long)]
        command_override: Option<String>,
        /// Browser identifier in provenance (e.g. "Headless Chromium 131").
        #[arg(long, default_value = cmd::DEFAULT_BROWSER_NAME)]
        browser: String,
        /// Adapter identifier in provenance (e.g. "Lavapipe / Vulkan software WebGPU adapter").
        #[arg(long, default_value = cmd::DEFAULT_BROWSER_ADAPTER)]
        adapter: String,
        /// Workload / model repository identifier evaluated.
        #[arg(long, default_value = cmd::DEFAULT_BROWSER_WORKLOAD)]
        workload: String,
        /// Run live host I/O buffer upload probe.
        #[arg(long)]
        live_probe: bool,
        /// Slot pool capacity for expert residency evaluation.
        #[arg(long)]
        slots: Option<usize>,
        /// Explicitly allow synthetic browser residency trace when checkpoint or WebGPU adapter is absent (for tests).
        #[arg(long = "allow-synthetic", default_value_t = false)]
        allow_synthetic: bool,
    },
    // Track L142.D.1
    /// Op matrix benchmark and dual-path parity tests.
    #[command(name = "ops")]
    Ops(cmd::BenchOpsArgs),
    // Track L197.B-2
    /// Cross-platform `WHT-KV4` & `WHT-2bit` sparse KV cache benchmark suite (`flm bench kv-cache`).
    #[command(name = "kv-cache")]
    KvCache(cmd::BenchKvCacheArgs),
    // Track L153.G.4
    /// Time-to-First-Token (`TTFT`) ratio-target benchmark gate (`flm bench ttft --check`).
    #[command(name = "ttft")]
    Ttft(cmd::BenchTtftArgs),
    // Track B.57
    /// 4-tier (`qwen3.5-0.8b`, `qwen3.5-4b`, `edge0-8b`, `edge0-35b`) prefill, decode & memory footprint benchmark.
    #[command(name = "tiers")]
    Tiers(cmd::BenchTiersArgs),
    // Track B.58
    /// Multimodal Qwen3.5 vision-language prefill, 2x2 spatial merger & perceptual frame deduplication benchmark.
    #[command(name = "vision")]
    Vision(cmd::BenchVisionArgs),
    // Track B.59
    /// Large-tier (`edge0-35b`) streamed MoE benchmark under constrained memory budgets.
    #[command(name = "stream-moe")]
    StreamMoe(cmd::BenchStreamMoeArgs),
    // Track B.60
    /// Automatic model-tier routing, dynamic upgrade & prefix-cache coalescing benchmark.
    #[command(name = "scheduler")]
    Scheduler(cmd::BenchSchedulerArgs),
}

/// Unified enumeration of all subcommands supported by the `flm` CLI binary.
#[derive(Subcommand, Debug)]
pub(crate) enum Commands {
    /// Download or discover a model repository from Hugging Face or a compatible hub provider.
    #[command(name = "download", visible_aliases = ["pull", "get"])]
    DownloadHub(cmd::download::DownloadHubCliArgs),
    // Track L115.A.2, L198.F
    /// Search Hugging Face Hub models by sort (`optimal`, `trending`, `stars`, `novelty`, `downloads`, `velocity`), modality (`multimodal`, `vision`, `audio`, `video`, `omni`), size, and optional RAM budget.
    Search(SearchCliArgs),
    /// Direct download variant routed to `dispatch.rs` when no discovery flags are set.
    #[command(skip)]
    Download {
        /// Repository identifier (`owner/repo`), URL (`https://huggingface.co/owner/repo/tree/main`), or alias (`edge0-35b`).
        source: String,
        /// Base directory where models are stored (default: `models`).
        models_dir: PathBuf,
        /// Optional explicit folder name inside `models_dir`.
        folder: Option<String>,
        /// Optional git revision override.
        revision: Option<String>,
        /// Name of an environment variable holding the hub access token.
        token_env: Option<String>,
        /// Hub access token passed literally.
        token: Option<String>,
        /// Base URL of a Hugging Face compatible mirror.
        mirror: Option<String>,
        /// Stream-transpose `SEPARATE` MoE `.safetensors` files into `EXPERT_BUNDLE_PACKED` during download.
        stream_transpose: bool,
        /// Optional selective decoder layer-range slice (`START..END`, or `0..0` for coordinator).
        layers: Option<String>,
        /// Optional selective shard role (`worker`, `head`, `coordinator`).
        shard_role: Option<String>,
        /// Optional comma-separated zero-based PLE layers (`--ple-layers`).
        ple_layers: Option<String>,
        /// Optional LAN peer base URL serving `/v1/flm/shards/range` (`--peer-cache`).
        peer_cache: Option<String>,
        /// Environment variable holding the bearer token for `--peer-cache` LAN peers.
        peer_cache_token_env: Option<String>,
        /// Literal bearer token for `--peer-cache` LAN peers.
        peer_cache_token: Option<String>,
    },
    /// Pad safetensors files to 4096-byte page boundaries for Direct I/O (`O_DIRECT`).
    Repack {
        /// Model directory to repack.
        dir: PathBuf,
    },
    /// Remove unused vision-tower tensors from `SafeTensors` checkpoints and recompute `metadata.total_size` (`PR #117`).
    #[command(name = "strip-vision")]
    StripVision(cmd::StripVisionCliArgs),
    /// Stream-quantize a model checkpoint using a per-tensor policy table.
    Quantize(cmd::QuantizeCliArgs),
    /// Evaluate streaming perplexity (`--ppl <corpus>`) and KL-divergence quality gates.
    #[command(name = "eval")]
    EvalPpl(cmd::eval::EvalPplCliArgs),
    /// Train a `QLoRA` or Recover-`LoRA` adapter on a local checkpoint.
    Finetune(cmd::FinetuneCliArgs),
    // Track L119.B.4
    /// Two-phase on-device Teacher -> Student distillation (`flm distil`).
    Distil(cmd::DistilCliArgs),
    // Track L119.B.4
    /// Pre-train a compact dense or micro-MoE student model from scratch (`flm pretrain`).
    Pretrain(cmd::PretrainCliArgs),
    /// Train a speculative MTP / Eagle-3 draft head.
    #[command(name = "train-head")]
    TrainHead(cmd::TrainHeadCliArgs),
    /// List, activate, deactivate, convert, or merge `LoRA` adapters.
    Adapter {
        /// Adapter subcommand.
        #[command(subcommand)]
        command: cmd::AdapterSubcommand,
    },
    /// Inspect model directory, display layer plan, tensor inventory, and memory budget without GPU.
    Inspect {
        /// Path to model directory containing config.json and safetensors files (defaults to auto-picked installed model).
        #[arg(default_value = ".")]
        model_dir: PathBuf,
        /// Explicit architecture identifier override.
        #[arg(long)]
        arch: Option<String>,
        /// Explain architecture detection evaluation for all adapters.
        #[arg(long)]
        explain_arch: bool,
        /// Print the planned execution policy and memory budget breakdown.
        #[arg(long)]
        plan: bool,
        // Track I6 / L13.59
        /// Dump GPU execution dispatch trace and tensor tap statistics.
        #[arg(long)]
        trace: bool,
        // Track L139.B.1
        /// Allow synthetic zero weights if safetensors files are missing.
        #[arg(long)]
        allow_synthetic_zeros: bool,
    },
    /// Run inference generation on a prompt.
    Run {
        /// Path to model directory (defaults to auto-picked installed model).
        #[arg(default_value = ".")]
        model_dir: PathBuf,
        /// Explicit architecture identifier override.
        #[arg(long)]
        arch: Option<String>,
        /// Input prompt text.
        #[arg(short, long, default_value = "")]
        prompt: String,
        /// Maximum tokens to generate.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        /// Temperature for sampling (overrides model default if provided).
        #[arg(long)]
        temp: Option<f32>,
        /// Nucleus sampling probability threshold (top-p).
        #[arg(long)]
        top_p: Option<f32>,
        /// Top-K sampling cutoff.
        #[arg(long)]
        top_k: Option<usize>,
        /// Minimum probability cutoff threshold (min-p).
        #[arg(long)]
        min_p: Option<f32>,
        /// Repetition penalty factor (1.0 = disabled).
        #[arg(long)]
        repeat_penalty: Option<f32>,
        /// Stop sequences that halt generation when encountered.
        #[arg(long)]
        stop: Vec<String>,
        /// Random number generator seed.
        #[arg(long)]
        seed: Option<u64>,
        /// Use greedy sampling.
        #[arg(long)]
        greedy: bool,
        /// Enable visual thinking/reasoning blocks (default: false unless natively supported).
        #[arg(long)]
        thinking: bool,
        /// Explicitly disable visual thinking/reasoning blocks.
        #[arg(long)]
        no_thinking: bool,
        /// Override number of expert LRU cache slots (default: auto-detected from device RAM and storage buffer limits).
        #[arg(long)]
        slots: Option<usize>,
        // Track L140.C.3
        /// Optional reasoning token budget limit for thinking channels.
        #[arg(long)]
        reasoning_budget: Option<usize>,
        // Track L143.C.1
        /// Optional path to a GBNF grammar file constraining output.
        #[arg(long)]
        grammar_file: Option<PathBuf>,
        // Track L141.A.2
        /// Number of CPU threads for inference.
        #[arg(long, value_name = "N")]
        threads: Option<usize>,
        // Track L141.A.2
        /// Number of CPU threads for prompt processing / batch evaluation.
        #[arg(long, value_name = "N")]
        threads_batch: Option<usize>,
        // Track L141.C.2
        /// Lock mapped weight regions into RAM to prevent page swapping.
        #[arg(long)]
        mlock: bool,
        // Track L208.B
        /// Image file(s) attached to the prompt (repeatable).
        #[arg(long = "image", value_name = "PATH")]
        image: Vec<PathBuf>,
        /// Audio file(s) (WAV/PCM) attached to the prompt (repeatable).
        #[arg(long = "audio", value_name = "PATH")]
        audio: Vec<PathBuf>,
        /// Video file(s) attached to the prompt (repeatable).
        #[arg(long = "video", value_name = "PATH")]
        video: Vec<PathBuf>,
        /// Optional Strata loop adapter directory, `.json` manifest, or `.safetensors` path.
        #[arg(long = "loop-adapter", value_name = "PATH")]
        loop_adapter: Option<PathBuf>,
        /// Optional Strata loop recurrence pass count override (`1..=8`).
        #[arg(long = "loop-depth", value_name = "N")]
        loop_depth: Option<usize>,
    },
    /// Interactive chat session with streaming output (local weights or remote Gemini/OpenAI API).
    #[command(subcommand_negates_reqs = true)]
    Chat {
        /// Optional chat subcommand (`fork`).
        #[command(subcommand)]
        subcommand: Option<cmd::chat::ChatSubcommand>,
        /// Path to model directory (optional when using `--provider` or a configured remote provider).
        #[arg(default_value = ".")]
        model_dir: PathBuf,
        /// Explicit architecture identifier override.
        #[arg(long)]
        arch: Option<String>,
        /// Optional system prompt instructions.
        #[arg(long)]
        system: Option<String>,
        /// Sampling temperature.
        #[arg(long)]
        temp: Option<f32>,
        /// Maximum tokens per response.
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Use greedy sampling.
        #[arg(long)]
        greedy: bool,
        /// Run session in ephemeral mode without persisting history to disk.
        #[arg(long)]
        ephemeral: bool,
        /// Escalate Chat mode to Agent mode.
        #[arg(long)]
        agent: bool,
        /// Enable visual thinking/reasoning blocks.
        #[arg(
            long,
            conflicts_with = "no_thinking",
            help_heading = "Sampling & Thinking"
        )]
        thinking: bool,
        /// Explicitly disable visual thinking/reasoning blocks.
        #[arg(
            long,
            conflicts_with = "thinking",
            help_heading = "Sampling & Thinking"
        )]
        no_thinking: bool,
        /// Override number of expert LRU cache slots (default: auto-detected from device RAM and storage buffer limits).
        #[arg(long)]
        slots: Option<usize>,
        /// Resume in-flight turns and continue conversation.
        #[arg(long)]
        resume: bool,
        /// Remote API provider (`gemini`, `openai`, `openrouter`, `custom`).
        #[arg(long)]
        provider: Option<String>,
        /// Remote API key (`AQ....`, `AIza...`, `sk-...`, or `env:GEMINI_API_KEY`).
        #[arg(long)]
        api_key: Option<String>,
        /// Custom remote API endpoint URL override.
        #[arg(long)]
        remote_url: Option<String>,
        /// Explicit remote API model identifier supplied by the user.
        #[arg(long)]
        remote_model: Option<String>,
        // Track L116.D.1
        /// Target model tier slot override (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`).
        #[arg(long)]
        tier: Option<String>,
        // Track L116.D.1
        /// Per-turn cloud routing policy (`auto`, `disable_cloud`, `force_cloud_with_pre_agent`).
        #[arg(long)]
        cloud_policy: Option<String>,
        // Track L140.C.3
        /// Optional reasoning token budget limit for thinking channels.
        #[arg(long)]
        reasoning_budget: Option<usize>,
    },
    /// Benchmark throughput (prefill and decode tokens/sec), memory, and expert hit rate.
    #[command(
        name = "bench",
        visible_alias = "benchmark",
        subcommand_negates_reqs = true
    )]
    Bench {
        /// Optional bench subcommand (e.g. `moe-prefetch`).
        #[command(subcommand)]
        subcommand: Option<BenchSubcommand>,
        /// Path to model directory.
        model_dir: Option<PathBuf>,
        /// Explicit architecture identifier override.
        #[arg(long)]
        arch: Option<String>,
        /// Number of timed decode tokens.
        #[arg(long, default_value_t = 128)]
        tokens: usize,
        /// Untimed decode tokens run first to warm pipelines, caches and clocks.
        #[arg(long, default_value_t = cmd::bench::DEFAULT_BENCH_WARMUP_TOKENS)]
        warmup_tokens: usize,
        /// Decode tokens profiled with GPU timestamp queries after the timed window (`0` disables).
        #[arg(long, default_value_t = cmd::bench::DEFAULT_BENCH_PROFILED_TOKENS)]
        profile_tokens: usize,
        /// Evict the model files from the OS page cache before loading, for cold-load timing
        /// (Linux/Android; elsewhere the measured residency is reported instead).
        #[arg(long)]
        drop_page_cache: bool,
        /// Custom benchmark prompt text.
        #[arg(short, long)]
        prompt: Option<String>,
        /// Optional path to baseline JSON file for comparison against Python/MLX reference.
        #[arg(
            long,
            alias = "compare-baseline",
            num_args = 0..=1,
            default_missing_value = cmd::DEFAULT_BASELINE_PATH
        )]
        baseline: Option<PathBuf>,
        /// Optional path to publish comparative Markdown report (e.g. benches/comparison.md).
        #[arg(long)]
        output_markdown: Option<PathBuf>,
        /// Optional path to generate and write a baseline JSON report (e.g. benches/baseline.json).
        #[arg(
            long,
            alias = "regenerate-baselines",
            num_args = 0..=1,
            default_missing_value = cmd::DEFAULT_BASELINE_PATH
        )]
        generate_baseline: Option<PathBuf>,
        /// Emit community benchmark JSON schema to a file path or `-` for stdout (`PR #151`).
        #[arg(
            long,
            num_args = 0..=1,
            default_missing_value = cmd::bench::COMMUNITY_JSON_STDOUT_SENTINEL
        )]
        community_json: Option<PathBuf>,
        /// Override number of expert LRU cache slots (default: auto-detected from device RAM and storage buffer limits).
        #[arg(long)]
        slots: Option<usize>,
        // Track L48.2
        /// Evict / reset slot cache between tokens for cold-cache benchmarking.
        #[arg(long)]
        cold_cache: bool,
        /// Override streaming mode (`verify`, `replace`, `resident`, `soft-miss`).
        #[arg(long)]
        stream_mode: Option<String>,
        // Track L67.7.4
        /// Run in-browser benchmark harness emitting measured R and h with provenance.
        #[arg(long)]
        browser: bool,
        // Track L71.A.3
        /// Run Direct I/O vs mmap empirical streaming microbenchmark.
        #[arg(long)]
        direct_io: bool,
        /// `llama-bench`-compatible sweep flags (`--pp 512 --tg 128 --reps 5 --output json`).
        #[command(flatten)]
        llama_bench: Box<cmd::bench::LlamaBenchFlags>,
    },
    /// Verify layer-by-layer parity against Python/MLX or HF reference golden trace.
    Verify {
        /// Path to model directory.
        model_dir: PathBuf,
        /// Explicit architecture identifier override.
        #[arg(long)]
        arch: Option<String>,
        /// Path to reference golden trace JSON file.
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Reference engine source to verify against (`mlx` or `hf`).
        #[arg(long, value_enum, default_value_t = cmd::ReferenceSource::Mlx)]
        against: cmd::ReferenceSource,
        // Track L139.B.1
        /// Allow synthetic zero weights if safetensors files are missing.
        #[arg(long)]
        allow_synthetic_zeros: bool,
    },
    /// Serve OpenAI-compatible HTTP inference API server with streaming SSE support.
    Serve {
        /// Path to model directory.
        model_dir: PathBuf,
        /// Explicit architecture identifier override.
        #[arg(long)]
        arch: Option<String>,
        /// Port to listen on.
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
        /// Host address to bind to.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Override number of expert LRU cache slots.
        #[arg(long)]
        slots: Option<usize>,
        /// Bearer API key or named quota spec (`name:secret:rpm=60;budget=500000`).
        #[arg(long)]
        api_key: Option<String>,
        /// Path of a file whose trimmed contents are the bearer API key or named quota specs
        /// (same syntax as `--api-key`, one per line; keeps the secret out of `ps`/shell history).
        #[arg(long, value_name = "PATH", conflicts_with = "api_key")]
        api_key_file: Option<PathBuf>,
        /// Rate limit in requests per minute per key/client.
        #[arg(long)]
        rate_limit_rpm: Option<u32>,
        // Track L141.A.2
        /// Number of CPU threads for inference.
        #[arg(long, value_name = "N")]
        threads: Option<usize>,
        // Track L141.A.2
        /// Number of CPU threads for prompt processing / batch evaluation.
        #[arg(long, value_name = "N")]
        threads_batch: Option<usize>,
        // Track L148.B.1
        /// Serve only transformer layers `A..B` as a layer-range pipeline worker.
        #[arg(long, value_name = "A..B")]
        layers: Option<String>,
        /// Wire activation precision between distributed pipeline phones (`auto`, `f32`, `bf16`, `f16`, `q8_0`).
        #[arg(long, value_name = "DTYPE")]
        activation_dtype: Option<String>,
        /// Distributed pipeline dispatch topology (`auto`, `ring`, `star`).
        #[arg(long, value_name = "TOPOLOGY")]
        topology: Option<String>,
        /// Distributed ring wire transport (`auto`, `binary_direct`, `binary_chain`, `http`).
        #[arg(long, value_name = "MODE")]
        ring_transport: Option<String>,
        /// Wavefront prefill micro-batch size in tokens across distributed pipeline phones.
        #[arg(long, value_name = "TOKENS")]
        prefill_microbatch: Option<usize>,
        /// Native in-model Multi-Token Prediction (`MTP`) draft token count (`0` disables MTP loading/drafting).
        #[arg(long, value_name = "K")]
        mtp_draft_tokens: Option<usize>,
        /// Opt into keeping cluster worker GPU clocks warm between ring hops while charging (default: off; uses more power).
        #[arg(long, default_value_t = false)]
        gpu_prewake: bool,
        // Track L208.B
        /// Optional `LiquidCodec` or `Qwen3-TTS-12Hz` checkpoint directory mounted for `/v1/audio/speech` and chat audio output.
        #[arg(long = "tts-model", value_name = "PATH")]
        tts_model: Option<PathBuf>,
        /// Optional `MoT` image generator or `VQ` visual-token decoder checkpoint directory mounted for `/v1/images/*` and chat image output.
        #[arg(long = "image-model", value_name = "PATH")]
        image_model: Option<PathBuf>,
        /// Additional local model directory or GGUF path registered for multi-model switching on `/v1/models` and `/v1/chat/completions` (repeatable).
        #[arg(long = "extra-model", value_name = "PATH")]
        extra_model: Vec<PathBuf>,
        /// Maximum simultaneously resident models when `--extra-model` is used (default: `1` on Android, `2` on desktop).
        #[arg(long = "max-loaded-models", value_name = "N")]
        max_loaded_models: Option<usize>,
        /// Optional Strata loop adapter directory, `.json` manifest, or `.safetensors` path.
        #[arg(long = "loop-adapter", value_name = "PATH")]
        loop_adapter: Option<PathBuf>,
        /// Optional Strata loop recurrence pass count override (`1..=8`).
        #[arg(long = "loop-depth", value_name = "N")]
        loop_depth: Option<usize>,
    },
    /// Interactive sandboxed agent session with tool execution and multi-turn loops.
    Agent {
        /// Path to model directory (optional when using `--provider` or a configured remote provider).
        #[arg(default_value = ".")]
        model_dir: PathBuf,
        /// Explicit architecture identifier override.
        #[arg(long)]
        arch: Option<String>,
        /// Working directory for filesystem sandbox (defaults to current dir).
        #[arg(long)]
        workdir: Option<PathBuf>,
        /// Optional system prompt instructions.
        #[arg(long)]
        system: Option<String>,
        /// Optional headless prompt to execute non-interactively.
        #[arg(short, long)]
        prompt: Option<String>,
        /// Emit structured JSONL events to stdout.
        #[arg(long)]
        jsonl: bool,
        /// Sampling temperature.
        #[arg(long)]
        temp: Option<f32>,
        /// Maximum tokens per response.
        #[arg(long)]
        max_tokens: Option<usize>,
        /// Use greedy sampling.
        #[arg(long)]
        greedy: bool,
        /// Run session in ephemeral mode without persisting history to disk.
        #[arg(long)]
        ephemeral: bool,
        /// Enable visual thinking/reasoning blocks.
        #[arg(
            long,
            conflicts_with = "no_thinking",
            help_heading = "Sampling & Thinking"
        )]
        thinking: bool,
        /// Explicitly disable visual thinking/reasoning blocks.
        #[arg(
            long,
            conflicts_with = "thinking",
            help_heading = "Sampling & Thinking"
        )]
        no_thinking: bool,
        /// Run in YOLO mode (auto-approves tool permissions in headless mode).
        #[arg(long)]
        yolo: bool,
        /// Optional expert LRU slot capacity override.
        #[arg(long)]
        slots: Option<usize>,
        /// Resume an interrupted turn or conversation on startup.
        #[arg(long)]
        resume: bool,
        /// Remote API provider (`gemini`, `openai`, `openrouter`, `anthropic`, `flm_serve`, `custom`).
        #[arg(long, help_heading = "Remote Provider")]
        provider: Option<String>,
        /// Remote API key (`AQ....`, `AIza...`, `sk-...`, or `env:GEMINI_API_KEY`).
        #[arg(long, help_heading = "Remote Provider")]
        api_key: Option<String>,
        /// Custom remote API endpoint URL override.
        #[arg(long, help_heading = "Remote Provider")]
        remote_url: Option<String>,
        /// Explicit remote API model identifier supplied by the user.
        #[arg(long, help_heading = "Remote Provider")]
        remote_model: Option<String>,
        // Track L116.D.1
        /// Target model tier slot override (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`).
        #[arg(long)]
        tier: Option<String>,
        // Track L116.D.1
        /// Per-turn cloud routing policy (`auto`, `disable_cloud`, `force_cloud_with_pre_agent`).
        #[arg(long)]
        cloud_policy: Option<String>,
        // Track L140.C.3
        /// Optional reasoning token budget limit for thinking channels.
        #[arg(long)]
        reasoning_budget: Option<usize>,
        /// Inactivity timeout in seconds for headless agent turns (`0` = unbounded; default: 600s for local models).
        #[arg(long = "timeout", value_name = "SECS")]
        timeout_secs: Option<u64>,
    },
    // Track L116.D.1
    /// Manage unified model catalogue remote endpoints and active 7-tier assignments (`flm models add-remote`, `flm models set-tier`).
    #[command(visible_alias = "list")]
    Models(cmd::ModelsCliArgs),
    /// Manage, steer, cancel, or grant budget to agent runs.
    Supervise {
        /// Supervision subcommand.
        #[command(subcommand)]
        subcommand: cmd::supervise::SuperviseSubcommand,
    },
    /// List active and recent agent runs.
    Runs,
    /// Attach to a running agent session.
    Attach {
        /// Target run identifier.
        run_id: String,
    },
    /// Send a steering note to an active agent run.
    Steer {
        /// Target run identifier.
        run_id: String,
        /// Guidance note for the subagent.
        note: String,
    },
    /// Cancel an active agent run.
    Cancel {
        /// Target run identifier.
        run_id: String,
    },
    /// Grant additional token budget to a paused agent run.
    Grant {
        /// Target run identifier.
        run_id: String,
        /// Optional token count to add.
        #[arg(long)]
        tokens: Option<usize>,
    },
    /// List recent file changes in the active workspace session.
    Changes,
    /// Print colored unified diff for `<turn_id>`.
    Diff {
        /// Target turn identifier.
        turn_id: String,
    },
    /// Revert workspace file changes from `<turn_id>`.
    Revert {
        /// Target turn identifier.
        turn_id: String,
        /// Optional specific file to revert.
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Record structured code review feedback for `<turn_id>`.
    Review {
        /// Target turn identifier.
        turn_id: String,
        /// Review verdict string.
        #[arg(long)]
        verdict: Option<String>,
        /// Review comment text.
        #[arg(long)]
        comment: Option<String>,
    },
    /// Manage configuration (`agent.toml` and `mcp.json`).
    Config {
        /// Configuration subcommand.
        #[command(subcommand)]
        command: cmd::ConfigSubcommand,
    },
    /// Model Context Protocol (MCP) JSON-RPC 2.0 server transport and tool listing.
    Mcp {
        /// MCP subcommand.
        #[command(subcommand)]
        command: cmd::McpSubcommand,
    },
    /// First-run and model setup wizard (`flm init`).
    Init(InitCliArgs),
    /// Replay a recorded trajectory deterministically or differentially.
    Replay(ReplayCliArgs),
    /// Inspect and manage background tasks, subagents, timers, goals, and open questions.
    Tasks(cmd::TasksCliArgs),
    /// Export and import portable `.flmstate` session bundles.
    State(cmd::StateCliArgs),
    /// Inspect and manage persistent tool permissions.
    Permissions(cmd::PermissionsCliArgs),
    /// Inspect and manage workspace working directory and tracked changes.
    Workspace(cmd::WorkspaceCliArgs),
    /// Query device RAM, thermal, and battery status.
    Device(cmd::DeviceCliArgs),
    // Track L131.D.2
    /// Display ferrisLM environment, workspace, models, device hardware, daemon, and tasks status report (`flm status [--json]`).
    Status(cmd::StatusCliArgs),
    /// Launch the interactive multi-pane terminal dashboard.
    Tui(cmd::TuiCliArgs),
    // Track L131.D.1
    /// Export conversation trajectories to Markdown or JSON (`flm export [--sanitize]`).
    Export(cmd::ExportCliArgs),
    // Track L131.D.1
    /// Display workspace token, model, and tool-call usage statistics (`flm stats [--days N]`).
    Stats(cmd::StatsCliArgs),
    /// Emit shell completion script (`bash`, `zsh`, `fish`) for `flm`.
    Completions {
        /// Target shell (`bash`, `zsh`, or `fish`).
        #[arg(default_value = "bash")]
        shell: String,
    },
    // Track L106.H.2
    /// List loaded/running models and processor (`% CPU / % GPU`), expert cache, context, and keep-alive `UNTIL` (`GET /api/ps`).
    Ps {
        /// Server base URL (`http://127.0.0.1:8080` default).
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional Bearer API key (falls back to `FLM_API_KEY`).
        #[arg(long)]
        api_key: Option<String>,
    },
    // Track L106.H.2
    /// Unload a running model immediately (`POST /api/chat` with `keep_alive: 0`).
    Stop {
        /// Model name or tag to unload.
        model: String,
        /// Server base URL (`http://127.0.0.1:8080` default).
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Optional Bearer API key (falls back to `FLM_API_KEY`).
        #[arg(long)]
        api_key: Option<String>,
    },
    // Track L115.C.2
    /// Create a custom model specification from a `Modelfile` (`FROM`, `SYSTEM`, `PARAMETER`, `ADAPTER`, `TEMPLATE`, `QUANTIZE`).
    Create(cmd::CreateCliArgs),
    // Track L78.F.2
    /// Run environment, workspace, config precedence, MCP latency, and skill token diagnostics (`flm doctor [--deep]`).
    Doctor(cmd::DoctorCliArgs),
    /// Execute built-in `flm-box` pure-Rust POSIX applets (`flm box sh`, `flm box rg ...`, `flm box --install-symlinks <dir>`).
    #[command(
        name = "box",
        visible_alias = "flm-box",
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    Box {
        /// Applet name (`sh`, `rg`, `fd`, `jq`, `sed`, `awk`, ...) or flags (`--list`, `--install-symlinks <dir>`).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    // Track L131.B.1
    /// Start Agent Client Protocol (`flm acp`) JSON-RPC 2.0 server over `stdio` for Zed, Neovim, and `JetBrains` IDEs.
    Acp(cmd::chat::acp::AcpCliArgs),
    // Track L131.B.1
    /// Fetch and check out a GitHub Pull Request (`flm pr checkout <num>`) with review comments and CI logs.
    Pr(cmd::chat::pr_github::PrCliArgs),
    // Track L131.B.1
    /// Execute autonomous GitHub Actions workflow (`flm github run`) when `/flm` is mentioned.
    Github(cmd::chat::pr_github::GithubCliArgs),
    // Track L131.C.1
    /// Execute MCP OAuth 2.0 PKCE loopback authentication (`flm mcp auth <server>`).
    #[command(name = "mcp-auth", hide = true)]
    McpAuth(cmd::chat::mcp_cli::McpAuthCliArgs),
    // Track L138.G.3
    /// Connect an outbound reverse MCP tunnel (`flm mcp tunnel-connect`).
    #[command(name = "mcp-tunnel-connect", hide = true)]
    McpTunnelConnect(cmd::mcp::client::McpTunnelConnectCliArgs),
    // Track L138.E.1
    /// Manage workspace and global agent skills (`flm skills {list, install, remove, doctor}`).
    Skills(cmd::SkillsCliArgs),
    /// Manage installed plugins (`.flm-plugin` / `.claude-plugin` bundles) (`flm plugin {list, install, remove, enable, disable, validate}`).
    Plugin(cmd::PluginCliArgs),
    // Track L138.H.1
    /// Manage Markdown memory vault (`.flm/memory/*.md`), hybrid BM25 + RRF search, and `SOUL.md`/`USER.md`/`MEMORY.md` persona files.
    Memory(cmd::MemoryCliArgs),
    // Track L138.H.1
    /// Manage paired peripheral Universal Device Mesh nodes (`flm node {list, pair, remove, uri}`).
    Node(cmd::NodeCliArgs),
    // Track L138.H.1
    /// Inspect `[heartbeat]` schedule or trigger a heartbeat check.
    Heartbeat(cmd::HeartbeatCliArgs),
    // Track L138.H.1
    /// Inspect messaging channel gateways (`telegram`, `slack`, `discord`, `webhook_chat`) and manage webhook endpoints.
    Channels(cmd::ChannelsCliArgs),
    // Track L140.C.2
    /// Manage persistent static n-gram corpus caches (`flm ngram build`).
    #[command(subcommand)]
    Ngram(cmd::NgramSubcommand),
}
