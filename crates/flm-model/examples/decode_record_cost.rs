//! Per-token CPU graph-recording cost measured against GPU execution cost.
//!
//! [`Model::record_forward`] re-walks every layer and re-records every dispatch, descriptor
//! write and barrier once per decoded token. Whether that CPU work is worth caching is an
//! empirical question, and this example is the measurement that answers it. For each token it
//! times three phases separately:
//!
//! * `acquire` — [`CommandStream::reset`], which waits on the previous submission and asks the
//!   device for a fresh recorder (on Vulkan: a new `VkCommandPool`, `VkDescriptorPool` and
//!   `VkFence`).
//! * `record` — [`Model::record_forward`] alone: arena sub-allocation, descriptor-set cache
//!   lookups and `vkCmd*` calls. This is the work a command-buffer cache would remove.
//! * `execute` — submit plus fence wait, i.e. what the device actually spends.
//!
//! The synthetic model keeps the reference dispatch *topology* (`hidden_size`, `top_k`, the
//! per-layer kernel sequence and the real `vocab_size`) and shrinks only `num_experts`, which
//! no recorded dispatch count depends on: the routed experts are gathered `top_k` slots at a
//! time regardless of how many experts exist, so only the router's own weight matrix and the
//! resident expert bytes shrink.
//!
//! Run it under Mesa Lavapipe with:
//!
//! ```text
//! cargo run --release -p flm-model --example decode_record_cost
//! ```

use std::{
    io::Write,
    sync::Arc,
    time::{Duration, Instant},
};

use fast_rands::RomuDuoJrRand;
use flm_common::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind};
use flm_model::{
    ModelConfig,
    constants::{
        DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM,
        MLA_Q_LORA_RANK, MLA_QK_HEAD_DIM, MLA_QK_NOPE_HEAD_DIM, MLA_V_HEAD_DIM,
        MOE_INTERMEDIATE_SIZE, NIBBLES_PER_U32, NUM_ATTENTION_HEADS, NUM_EXPERTS_PER_TOK,
        QUANT_GROUP_SIZE,
    },
    model::{
        AttentionModule, DecoderLayer, ForwardParams, GraphWeights, MlpModule, Model, ModelState,
    },
    modules::{
        dense_mlp::DenseMlp,
        linear::QuantLinear,
        mla::{MlaAttention, MlaProjections},
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_ops::registry::KernelRegistry;
use flm_testkit::rng::{bf16_exact_signed, next_u32};
use gpu_compute::{CommandStream, ComputeDevice, DeviceAlloc, vulkan::Context};

/// Environment variable selecting the decoder layer count.
const ENV_LAYERS: &str = "FLM_BENCH_LAYERS";
/// Environment variable selecting the routed expert count per `MoE` layer.
const ENV_EXPERTS: &str = "FLM_BENCH_EXPERTS";
/// Environment variable selecting the vocabulary size of the LM head.
const ENV_VOCAB: &str = "FLM_BENCH_VOCAB";
/// Environment variable selecting the number of measured tokens.
const ENV_TOKENS: &str = "FLM_BENCH_TOKENS";
/// Environment variable selecting the number of unmeasured warm-up tokens.
const ENV_WARMUP: &str = "FLM_BENCH_WARMUP";

/// Reference decoder depth of `models/edge0-8b`.
const DEFAULT_LAYERS: usize = 24;
/// Routed experts per `MoE` layer. The reference model has 128; the recorded dispatch count is
/// identical for any value at or above [`NUM_EXPERTS_PER_TOK`], so this only trades resident
/// bytes for benchmark runtime.
const DEFAULT_EXPERTS: usize = NUM_EXPERTS_PER_TOK;
/// Reference vocabulary of `models/edge0-8b`, kept exact because the LM head is the single
/// largest dispatch in the graph.
const DEFAULT_VOCAB: usize = 157_184;
/// Measured decode steps.
const DEFAULT_TOKENS: usize = 16;
/// Unmeasured decode steps run before measurement to warm the descriptor caches.
const DEFAULT_WARMUP: usize = 4;

/// Longest sequence the MLA state allocation is sized for.
const MAX_SEQ_LEN: usize = 128;
/// Activation arena size in `u32` words.
const ARENA_WORDS: usize = 256 * 1024;
/// Relative path from this crate to the reference architecture configuration.
const CONFIG_RELATIVE_PATH: &str = "../../models/edge0-8b/config.json";
/// Quantisation amplitude for projection matrices.
const AMP_PROJECTION: f32 = 1.0 / 1024.0;
/// Amplitude of the router logit matrix.
const AMP_ROUTER: f32 = 1.0 / 32.0;
/// Amplitude of the per-expert router bias.
const AMP_ROUTER_BIAS: f32 = 0.1;
/// Amplitude of the word embedding table.
const AMP_EMBEDDING: f32 = 1.0 / 16.0;
/// Amplitude of the LM head.
const AMP_HEAD: f32 = 1.0 / 64.0;
/// Token id embedded into the residual stream before the first decode step.
const SEED_TOKEN: usize = 42;
/// Milliseconds in a second, for reporting.
const MILLIS_PER_SEC: f64 = 1_000.0;
/// Microseconds in a millisecond, for the per-dispatch figure.
const MICROS_PER_MILLI: f64 = 1_000.0;

/// Full percentage scale.
const PERCENT: f64 = 100.0;

/// Everything the benchmark reads from the environment.
#[derive(Debug, Clone, Copy)]
struct BenchConfig {
    layers: usize,
    experts: usize,
    vocab: usize,
    tokens: usize,
    warmup: usize,
}

/// A malformed benchmark environment variable.
#[derive(Debug)]
struct EnvVarError {
    name: &'static str,
    value: String,
    source: std::num::ParseIntError,
}

impl std::fmt::Display for EnvVarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} is set to {:?}, which is not a positive integer: {}",
            self.name, self.value, self.source
        )
    }
}

impl std::error::Error for EnvVarError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Reads `name` as a `usize`, falling back to `default` only when it is unset.
///
/// A present-but-malformed value is a hard error: silently substituting a default would report
/// timings for a configuration the caller never asked for.
fn env_usize(name: &'static str, default: usize) -> Result<usize, EnvVarError> {
    match std::env::var(name) {
        Err(_missing) => Ok(default),
        Ok(raw) => raw.parse::<usize>().map_err(|source| EnvVarError {
            name,
            value: raw,
            source,
        }),
    }
}

impl BenchConfig {
    fn from_env() -> Result<Self, EnvVarError> {
        Ok(Self {
            layers: env_usize(ENV_LAYERS, DEFAULT_LAYERS)?,
            experts: env_usize(ENV_EXPERTS, DEFAULT_EXPERTS)?,
            vocab: env_usize(ENV_VOCAB, DEFAULT_VOCAB)?,
            tokens: env_usize(ENV_TOKENS, DEFAULT_TOKENS)?,
            warmup: env_usize(ENV_WARMUP, DEFAULT_WARMUP)?,
        })
    }
}

/// A quantised matrix with deterministic, non-trivial contents.
fn random_quant(in_features: usize, out_features: usize, seed: u64, amplitude: f32) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_features * in_features.div_euclid(NIBBLES_PER_U32);
    let groups = out_features * in_features.div_euclid(QUANT_GROUP_SIZE);
    let mut w_q = Vec::with_capacity(words);
    for _word in 0..words {
        w_q.push(next_u32(&mut rng));
    }
    let mut scales = Vec::with_capacity(groups);
    let mut biases = Vec::with_capacity(groups);
    for _group in 0..groups {
        scales.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amplitude)));
        biases.push(half::bf16::from_f32(bf16_exact_signed(&mut rng, amplitude)));
    }
    QuantLinear::new(
        in_features,
        out_features,
        QUANT_GROUP_SIZE,
        w_q,
        scales,
        biases,
    )
}

fn random_vec(len: usize, seed: u64, amplitude: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    (0..len)
        .map(|_idx| bf16_exact_signed(&mut rng, amplitude))
        .collect()
}

fn random_mla(seed: u64) -> Result<MlaAttention, Box<dyn std::error::Error>> {
    Ok(MlaAttention::new(
        MlaProjections {
            q_a_proj: random_quant(HIDDEN_SIZE, MLA_Q_LORA_RANK, seed + 1, AMP_PROJECTION),
            q_a_layernorm: RmsNorm::unity(MLA_Q_LORA_RANK),
            q_b_proj: random_quant(
                MLA_Q_LORA_RANK,
                NUM_ATTENTION_HEADS * MLA_QK_HEAD_DIM,
                seed + 2,
                AMP_PROJECTION,
            ),
            kv_a_proj_with_mqa: random_quant(
                HIDDEN_SIZE,
                MLA_LATENT_CACHE_DIM,
                seed + 3,
                AMP_PROJECTION,
            ),
            kv_a_layernorm: RmsNorm::unity(MLA_KV_LORA_RANK),
            kv_b_proj: random_quant(
                MLA_KV_LORA_RANK,
                NUM_ATTENTION_HEADS * (MLA_QK_NOPE_HEAD_DIM + MLA_V_HEAD_DIM),
                seed + 4,
                AMP_PROJECTION,
            ),
            g_proj: Some(random_quant(
                HIDDEN_SIZE,
                NUM_ATTENTION_HEADS,
                seed + 5,
                AMP_PROJECTION,
            )),
            dense: random_quant(
                NUM_ATTENTION_HEADS * MLA_V_HEAD_DIM,
                HIDDEN_SIZE,
                seed + 6,
                AMP_PROJECTION,
            ),
        },
        flm_ops::kernels::rope::ROPE_THETA,
    )?)
}

fn random_moe(experts: usize, seed: u64) -> Result<MlpModule, Box<dyn std::error::Error>> {
    let mut bundles = Vec::with_capacity(experts);
    for expert_id in 0..experts {
        let base = seed + u64::try_from(expert_id)? * 3;
        bundles.push(ExpertBundle::new(
            expert_id,
            random_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, base + 1, AMP_PROJECTION),
            random_quant(HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, base + 2, AMP_PROJECTION),
            random_quant(MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE, base + 3, AMP_PROJECTION),
        ));
    }
    Ok(MlpModule::Moe(MoeBlock::new(
        random_vec(experts * HIDDEN_SIZE, seed + 0x0f01, AMP_ROUTER),
        random_vec(experts, seed + 0x0f02, AMP_ROUTER_BIAS),
        random_quant(
            HIDDEN_SIZE,
            MOE_INTERMEDIATE_SIZE,
            seed + 0x0f03,
            AMP_PROJECTION,
        ),
        random_quant(
            HIDDEN_SIZE,
            MOE_INTERMEDIATE_SIZE,
            seed + 0x0f04,
            AMP_PROJECTION,
        ),
        random_quant(
            MOE_INTERMEDIATE_SIZE,
            HIDDEN_SIZE,
            seed + 0x0f05,
            AMP_PROJECTION,
        ),
        bundles,
    )?))
}

/// The reference layer mix: layer 0 dense, every later layer `MoE`, MLA attention throughout.
fn build_layer(idx: usize, experts: usize) -> Result<DecoderLayer, Box<dyn std::error::Error>> {
    let layer_idx = LayerIdx::new(idx);
    let seed = 0x1000 + u64::try_from(idx)? * 0x1_0000;
    let mlp_kind = if idx == 0 {
        MlpKind::Dense
    } else {
        MlpKind::Moe
    };
    let mlp = if idx == 0 {
        MlpModule::Dense(Box::new(DenseMlp::new(
            random_quant(
                HIDDEN_SIZE,
                DENSE_INTERMEDIATE_SIZE,
                seed + 0x0c01,
                AMP_PROJECTION,
            ),
            random_quant(
                HIDDEN_SIZE,
                DENSE_INTERMEDIATE_SIZE,
                seed + 0x0c02,
                AMP_PROJECTION,
            ),
            random_quant(
                DENSE_INTERMEDIATE_SIZE,
                HIDDEN_SIZE,
                seed + 0x0c03,
                AMP_PROJECTION,
            ),
        )))
    } else {
        random_moe(experts, seed)?
    };
    Ok(DecoderLayer {
        layer_idx,
        plan: LayerPlan {
            layer_idx,
            attention: AttentionKind::Mla,
            attn_cfg: CfgIdx::new(0),
            mlp: mlp_kind,
            mlp_cfg: CfgIdx::new(0),
        },
        input_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_self_attn_layernorm: None,
        attention: AttentionModule::Mla(random_mla(seed)?),
        post_attention_layernorm: RmsNorm::unity(HIDDEN_SIZE),
        post_feedforward_layernorm: None,
        mlp,
        prerouter: None,
    })
}

fn build_model(
    ctx: &Arc<dyn ComputeDevice>,
    cfg: BenchConfig,
) -> Result<Model, Box<dyn std::error::Error>> {
    let mut layers = Vec::with_capacity(cfg.layers);
    for idx in 0..cfg.layers {
        layers.push(build_layer(idx, cfg.experts)?);
    }
    let plans: Vec<LayerPlan> = layers.iter().map(|layer| layer.plan).collect();

    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(CONFIG_RELATIVE_PATH);
    let mut config = ModelConfig::from_file(path)?;
    config.num_hidden_layers = layers.len();
    config.vocab_size = cfg.vocab;
    config.num_experts = cfg.experts;

    Ok(Model::new(
        Arc::clone(ctx),
        config,
        plans,
        random_quant(HIDDEN_SIZE, cfg.vocab, 0x0d01, AMP_EMBEDDING),
        layers,
        RmsNorm::unity(HIDDEN_SIZE),
        random_quant(HIDDEN_SIZE, cfg.vocab, 0x0d02, AMP_HEAD),
    ))
}

/// Summary statistics of one timed phase, in milliseconds.
#[derive(Debug, Clone, Copy)]
struct Stats {
    mean: f64,
    median: f64,
    min: f64,
    max: f64,
}

impl Stats {
    /// Summarises `samples`, reordering it in place. `None` when there is nothing to summarise.
    fn of(samples: &mut [Duration]) -> Option<Self> {
        samples.sort_unstable();
        let count = match u32::try_from(samples.len()) {
            Ok(0) => return None,
            Ok(c) => c,
            Err(err) => {
                tracing::debug!("samples count overflow: {err}");
                return None;
            }
        };
        let total: Duration = samples.iter().sum();
        Some(Self {
            mean: ms(total) / f64::from(count),
            median: ms(*samples.get(samples.len().div_euclid(2))?),
            min: ms(*samples.first()?),
            max: ms(*samples.last()?),
        })
    }
}

/// A duration in milliseconds.
fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * MILLIS_PER_SEC
}

/// Timings of one decoded token.
#[derive(Debug, Clone, Copy)]
struct TokenTiming {
    acquire: Duration,
    record: Duration,
    execute: Duration,
}

/// Records and executes one token, returning its phase timings and the dispatch count recorded.
fn decode_once(
    cmd: &mut CommandStream,
    model: &Model,
    params: &ForwardParams<'_>,
) -> Result<(TokenTiming, usize), Box<dyn std::error::Error>> {
    let t_acquire = Instant::now();
    cmd.reset()?;
    let acquire = t_acquire.elapsed();

    let t_record = Instant::now();
    model.record_forward(cmd, params)?;
    let record = t_record.elapsed();

    let dispatches = cmd
        .recorder_any_mut()?
        .downcast_ref::<gpu_compute::vulkan::CommandList>()
        .map_or(0, gpu_compute::vulkan::CommandList::recorded_dispatches);

    let t_execute = Instant::now();
    cmd.submit_and_wait()?;
    let execute = t_execute.elapsed();

    Ok((
        TokenTiming {
            acquire,
            record,
            execute,
        },
        dispatches,
    ))
}

fn report(
    out: &mut impl Write,
    cfg: BenchConfig,
    device_name: &str,
    dispatches: usize,
    timings: &[TokenTiming],
) -> Result<(), Box<dyn std::error::Error>> {
    let mut acquire: Vec<Duration> = timings.iter().map(|t| t.acquire).collect();
    let mut record: Vec<Duration> = timings.iter().map(|t| t.record).collect();
    let mut execute: Vec<Duration> = timings.iter().map(|t| t.execute).collect();
    let mut cpu: Vec<Duration> = timings.iter().map(|t| t.acquire + t.record).collect();

    let Some(acquire_stats) = Stats::of(&mut acquire) else {
        return Err("no samples collected".into());
    };
    let Some(record_stats) = Stats::of(&mut record) else {
        return Err("no samples collected".into());
    };
    let Some(execute_stats) = Stats::of(&mut execute) else {
        return Err("no samples collected".into());
    };
    let Some(cpu_stats) = Stats::of(&mut cpu) else {
        return Err("no samples collected".into());
    };

    writeln!(out, "device                 : {device_name}")?;
    writeln!(
        out,
        "layers / experts / vocab: {} / {} / {}",
        cfg.layers, cfg.experts, cfg.vocab
    )?;
    writeln!(
        out,
        "tokens (warmup)        : {} ({})",
        cfg.tokens, cfg.warmup
    )?;
    writeln!(out, "dispatches per token   : {dispatches}")?;
    writeln!(out)?;
    writeln!(
        out,
        "{:<22} {:>10} {:>10} {:>10} {:>10}",
        "phase", "mean ms", "median ms", "min ms", "max ms"
    )?;
    for (label, s) in [
        ("acquire recorder", acquire_stats),
        ("record (CPU)", record_stats),
        ("cpu total", cpu_stats),
        ("execute (GPU)", execute_stats),
    ] {
        writeln!(
            out,
            "{:<22} {:>10.3} {:>10.3} {:>10.3} {:>10.3}",
            label, s.mean, s.median, s.min, s.max
        )?;
    }
    writeln!(out)?;

    let total_median = cpu_stats.median + execute_stats.median;
    if total_median > 0.0 {
        writeln!(
            out,
            "CPU share of a token   : {:.2} % (record alone {:.2} %)",
            cpu_stats.median / total_median * PERCENT,
            record_stats.median / total_median * PERCENT,
        )?;
    }
    if record_stats.median > 0.0 {
        writeln!(
            out,
            "per-dispatch record cost: {:.3} us",
            record_stats.median * MICROS_PER_MILLI
                / f64::from(u32::try_from(dispatches.max(1)).unwrap_or(1)),
        )?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = BenchConfig::from_env()?;
    let context = Arc::new(Context::new()?);
    let device_name = context.device_info().name.clone();
    let ctx: Arc<dyn ComputeDevice> = context;

    let kernels = KernelRegistry::new(Arc::clone(&ctx))?;
    let model = build_model(&ctx, cfg)?;
    let weights = GraphWeights::upload(&model)?;

    let mut state = ModelState::from_plans(&model.plans);
    state.allocate_device(ctx.as_ref(), MAX_SEQ_LEN)?;

    let mut embedded = vec![0.0f32; HIDDEN_SIZE];
    model.word_embeddings.dequant_row(SEED_TOKEN, &mut embedded);
    let h_buf = ctx.storage_from(&embedded)?;
    let arena = ctx.storage::<u32>(ARENA_WORDS)?;
    let out_logits = ctx.storage::<f32>(cfg.vocab)?;
    let counter_buf = ctx.storage_from(&[0u32])?;

    let params = ForwardParams {
        region_pool: None,
        kernels: &kernels,
        weights: &weights,
        state: &state,
        h_buf: &h_buf,
        arena: &arena,
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: Some(&counter_buf),
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: None,
    };

    let mut cmd = CommandStream::recording(Arc::clone(&ctx))?;
    let mut dispatches = 0usize;
    for _warm in 0..cfg.warmup {
        let (_timing, count) = decode_once(&mut cmd, &model, &params)?;
        dispatches = count;
    }

    let mut timings = Vec::with_capacity(cfg.tokens);
    for _token in 0..cfg.tokens {
        let (timing, count) = decode_once(&mut cmd, &model, &params)?;
        dispatches = count;
        timings.push(timing);
    }

    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    report(&mut out, cfg, &device_name, dispatches, &timings)?;
    out.flush()?;
    Ok(())
}
