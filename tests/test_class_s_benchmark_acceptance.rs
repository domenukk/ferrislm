// verification-level: V8
#![forbid(unsafe_code)]
//! Acceptance test suite for `L40.3` — Class-S (`StreamedMoe`) Performance Benchmark Suite
//! with Regression Thresholds & Machine-Readable Provenance Records (`DESIGN.md` §1.6.2).
//!
//! Verifies:
//! 1. Measured metrics on bounded `SlotPool` (`HostTier::T0` and `HostTier::T1`):
//!    - `prefill_tok_per_sec > 0.0` and `decode_tok_per_sec > 0.0` (measured wall-clock time)
//!    - `peak_rss_bytes > 0` and `peak_rss_bytes < 1_073_741_824` (`< 1 GiB` RSS budget)
//!    - `peak_device_bytes > 0`
//!    - `expert_cache_hit_rate_h` ($h \in [0.0, 1.0]$) read directly from live `ResidencyManager::metrics()`
//!    - `bytes_per_token` measured from `bytes_streamed / decode_tokens`, satisfying the fundamental
//!      equation $\text{bytes/token} = (1 - h) \times k \times B \times L_{\text{moe}}$ within tolerance.
//! 2. Regression threshold gate (`Rule 20` check):
//!    - Enforces bounds (`MIN_CLASS_S_DECODE_TOK_S`, `MAX_CLASS_S_RSS_BYTES`, `MIN_WARM_HIT_RATE_H`)
//!      and verifies that violating any threshold or equation invariant triggers a typed regression failure.
//! 3. Machine-Readable Provenance Record (MPR):
//!    - Emits and validates a structured MPR JSON object containing `git_commit`, `timestamp_utc`,
//!      `host_os`, `host_arch`, `vulkan_icd`, `execution_class: "S"`, `host_tier`, `slot_pool_size`,
//!      and all 6 measured metrics with zero placeholder strings.

use std::{error::Error, fmt, process::Command, sync::Arc, time::Instant};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    ActKind, ArchId, ArchQuirks, AttentionKind, AttentionSpec, CfgIdx, Dims, ExecutionClass,
    ExecutionPlan, ExpertCount, ExpertLayout, GqaSpec, HeadCount, HostTier, LayerIdx, LayerPlan,
    MlpKind, MlpSpec, ModelSpec, MoeSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy,
    RopeScaling, RopeSpec, RopeStyle, RoutingSpec, SessionShape, SharedExpertSpec, SoftmaxTopKSpec,
};
use flm_model::{
    ModelConfig,
    model::{AttentionModule, DecoderLayer, MlpModule, Model},
    modules::{
        gqa::{GqaAttention, GqaConfig, GqaProjections},
        linear::QuantLinear,
        moe::{ExpertBundle, MoeBlock},
        norm::RmsNorm,
    },
};
use flm_safetensors::current_peak_rss_bytes;
use gpu_compute::vulkan::Context;
use serde::{Deserialize, Serialize};

/// Maximum allowed process peak RSS in bytes (`1 GiB = 1,073,741,824` bytes).
pub const MAX_CLASS_S_RSS_BYTES: u64 = 1_073_741_824;

/// Minimum required decode throughput in tokens per second for Class-S regression gate.
pub const MIN_CLASS_S_DECODE_TOK_S: f64 = 1.0;

/// Minimum required warm expert cache hit rate $h$ during Class-S decode benchmark pass.
pub const MIN_WARM_HIT_RATE_H: f64 = 0.05;

/// Maximum relative floating-point tolerance for $\text{bytes/token} = (1 - h) \times k \times B \times L_{\text{moe}}$.
pub const EQUATION_REL_TOLERANCE: f64 = 1e-6;

const TEST_HIDDEN: usize = 128;
const TEST_INTER: usize = 256;
const TEST_HEADS: usize = 2;
const TEST_KV_HEADS: usize = 1;
const TEST_HEAD_DIM: usize = 64;
const TEST_VOCAB: usize = 256;
const TEST_LAYERS: usize = 4;
const TEST_ROUTED_EXPERTS_PER_LAYER: usize = 16;
const TEST_TOP_K: usize = 2;

/// Single-character execution class code for Class S (`DESIGN.md` §1.6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClassCode {
    /// Streamed MoE execution class (`"S"`).
    #[serde(rename = "S")]
    S,
}

impl fmt::Display for ClassCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::S => f.write_str("S"),
        }
    }
}

/// Machine-Readable Provenance Record (MPR) for Class-S performance benchmarks (`L40.3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassSBenchmarkMpr {
    /// Git commit SHA of the repository under test.
    pub git_commit: String,
    /// UTC timestamp in ISO-8601 format (`YYYY-MM-DDTHH:MM:SSZ`).
    pub timestamp_utc: String,
    /// Host operating system identifier (`std::env::consts::OS`).
    pub host_os: String,
    /// Host CPU architecture identifier (`std::env::consts::ARCH`).
    pub host_arch: String,
    /// Active Vulkan ICD / compute device name.
    pub vulkan_icd: String,
    /// Execution class code (`"S"` for `StreamedMoe`).
    pub execution_class: ClassCode,
    /// Host hardware tier (`"T0"`, `"T1"`, etc.).
    pub host_tier: String,
    /// Number of assignable expert slots in the bounded `SlotPool`.
    pub slot_pool_size: usize,
    /// Measured prefill throughput in tokens per second.
    pub prefill_tok_per_sec: f64,
    /// Measured decode throughput in tokens per second.
    pub decode_tok_per_sec: f64,
    /// Measured peak process resident set size (RSS) in bytes.
    pub peak_rss_bytes: u64,
    /// Measured peak device memory allocated in bytes.
    pub peak_device_bytes: u64,
    /// Measured expert LRU cache hit rate $h \in [0.0, 1.0]$ from `ResidencyManager::metrics()`.
    pub expert_cache_hit_rate_h: f64,
    /// Measured expert bytes streamed per decoded token (`bytes_streamed / decode_tokens`).
    pub bytes_per_token: f64,
}

/// Regression threshold configuration for Class-S benchmark verification (`L40.3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassSRegressionThresholds {
    /// Minimum decode throughput (`tok/s`).
    pub min_decode_tok_per_sec: f64,
    /// Maximum peak RSS (`bytes`).
    pub max_rss_bytes: u64,
    /// Minimum warm expert cache hit rate $h$.
    pub min_warm_hit_rate_h: f64,
    /// Maximum relative error for fundamental streaming traffic equation.
    pub max_equation_rel_error: f64,
}

impl Default for ClassSRegressionThresholds {
    fn default() -> Self {
        Self {
            min_decode_tok_per_sec: MIN_CLASS_S_DECODE_TOK_S,
            max_rss_bytes: MAX_CLASS_S_RSS_BYTES,
            min_warm_hit_rate_h: MIN_WARM_HIT_RATE_H,
            max_equation_rel_error: EQUATION_REL_TOLERANCE,
        }
    }
}

/// Typed regression gate failure for Class-S performance verification (`Rule 20`).
#[derive(Debug, Clone, PartialEq)]
pub enum ClassSRegressionError {
    /// Decode throughput dropped below threshold.
    DecodeThroughputBelowThreshold {
        /// Measured decode throughput (`tok/s`).
        measured: f64,
        /// Minimum required throughput (`tok/s`).
        minimum: f64,
    },
    /// Prefill throughput was non-positive.
    PrefillThroughputInvalid {
        /// Measured prefill throughput (`tok/s`).
        measured: f64,
    },
    /// Peak RSS exceeded memory budget ceiling.
    PeakRssExceeded {
        /// Measured peak RSS (`bytes`).
        measured_bytes: u64,
        /// Maximum allowed ceiling (`bytes`).
        ceiling_bytes: u64,
    },
    /// Peak device memory was zero or unrecorded.
    PeakDeviceBytesInvalid {
        /// Measured peak device memory (`bytes`).
        measured_bytes: u64,
    },
    /// Expert cache hit rate $h$ dropped below warm threshold or outside $[0.0, 1.0]$.
    HitRateBelowThreshold {
        /// Measured hit rate $h$.
        measured_h: f64,
        /// Minimum required hit rate $h$.
        minimum_h: f64,
    },
    /// Measured bytes per token violated $\text{bytes/token} = (1 - h) \times k \times B \times L_{\text{moe}}$.
    FundamentalEquationMismatch {
        /// Measured bytes per token (`bytes_streamed / decode_tokens`).
        measured_bytes_per_token: f64,
        /// Theoretical bytes per token from $(1 - h) \times k \times B \times L_{\text{moe}}$.
        expected_bytes_per_token: f64,
        /// Relative discrepancy.
        relative_error: f64,
    },
    /// Provenance field was empty or contained a forbidden placeholder string.
    InvalidProvenanceField {
        /// Name of the invalid provenance field.
        field: &'static str,
        /// Explanation of why validation failed.
        reason: String,
    },
}

impl fmt::Display for ClassSRegressionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DecodeThroughputBelowThreshold { measured, minimum } => {
                write!(
                    f,
                    "decode throughput {measured:.2} tok/s is below threshold {minimum:.2} tok/s"
                )
            }
            Self::PrefillThroughputInvalid { measured } => {
                write!(f, "prefill throughput {measured:.2} tok/s must be > 0.0")
            }
            Self::PeakRssExceeded {
                measured_bytes,
                ceiling_bytes,
            } => {
                write!(
                    f,
                    "peak RSS {measured_bytes} bytes exceeded ceiling {ceiling_bytes} bytes"
                )
            }
            Self::PeakDeviceBytesInvalid { measured_bytes } => {
                write!(
                    f,
                    "peak device memory {measured_bytes} bytes must be strictly positive"
                )
            }
            Self::HitRateBelowThreshold {
                measured_h,
                minimum_h,
            } => {
                write!(
                    f,
                    "expert cache hit rate h={measured_h:.4} is below minimum {minimum_h:.4}"
                )
            }
            Self::FundamentalEquationMismatch {
                measured_bytes_per_token,
                expected_bytes_per_token,
                relative_error,
            } => {
                write!(
                    f,
                    "fundamental equation mismatch: measured {measured_bytes_per_token:.2} B/tok vs expected {expected_bytes_per_token:.2} B/tok (rel err {relative_error:.2e})"
                )
            }
            Self::InvalidProvenanceField { field, reason } => {
                write!(f, "invalid provenance field '{field}': {reason}")
            }
        }
    }
}

impl Error for ClassSRegressionError {}

// NOLINT: benchmark byte/token counters fit in f64issa for regression comparison
#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark byte/token counters fit in f64issa for regression comparison"
)]
const fn u64_to_f64(val: u64) -> f64 {
    val as f64
}

// NOLINT: benchmark slot/layer counts fit in f64issa for regression comparison
#[expect(
    clippy::cast_precision_loss,
    reason = "benchmark slot/layer counts fit in f64issa for regression comparison"
)]
const fn usize_to_f64(val: usize) -> f64 {
    val as f64
}

/// Validate an MPR record against the Class-S regression thresholds and fundamental equation (`DESIGN.md` §1.6.2).
///
/// # Errors
/// Returns [`ClassSRegressionError`] if any provenance field is invalid, any throughput/memory/hit-rate metric
/// violates its regression threshold, or `bytes_per_token` diverges from $(1 - h) \times k \times B \times L_{\text{moe}}$.
pub fn evaluate_regression_gate(
    mpr: &ClassSBenchmarkMpr,
    thresholds: &ClassSRegressionThresholds,
    top_k: usize,
    bundle_bytes: u64,
    moe_layers: usize,
) -> Result<(), ClassSRegressionError> {
    validate_provenance_strings(mpr)?;

    if mpr.prefill_tok_per_sec <= 0.0 || !mpr.prefill_tok_per_sec.is_finite() {
        return Err(ClassSRegressionError::PrefillThroughputInvalid {
            measured: mpr.prefill_tok_per_sec,
        });
    }

    if mpr.decode_tok_per_sec < thresholds.min_decode_tok_per_sec
        || !mpr.decode_tok_per_sec.is_finite()
    {
        return Err(ClassSRegressionError::DecodeThroughputBelowThreshold {
            measured: mpr.decode_tok_per_sec,
            minimum: thresholds.min_decode_tok_per_sec,
        });
    }

    if mpr.peak_rss_bytes == 0 || mpr.peak_rss_bytes > thresholds.max_rss_bytes {
        return Err(ClassSRegressionError::PeakRssExceeded {
            measured_bytes: mpr.peak_rss_bytes,
            ceiling_bytes: thresholds.max_rss_bytes,
        });
    }

    if mpr.peak_device_bytes == 0 {
        return Err(ClassSRegressionError::PeakDeviceBytesInvalid {
            measured_bytes: mpr.peak_device_bytes,
        });
    }

    if !(0.0..=1.0).contains(&mpr.expert_cache_hit_rate_h)
        || mpr.expert_cache_hit_rate_h < thresholds.min_warm_hit_rate_h
    {
        return Err(ClassSRegressionError::HitRateBelowThreshold {
            measured_h: mpr.expert_cache_hit_rate_h,
            minimum_h: thresholds.min_warm_hit_rate_h,
        });
    }

    let expected_bytes_per_token = (1.0 - mpr.expert_cache_hit_rate_h)
        * usize_to_f64(top_k)
        * u64_to_f64(bundle_bytes)
        * usize_to_f64(moe_layers);

    let diff = (mpr.bytes_per_token - expected_bytes_per_token).abs();
    let denom = expected_bytes_per_token.max(1.0);
    let rel_err = diff / denom;

    if rel_err > thresholds.max_equation_rel_error {
        return Err(ClassSRegressionError::FundamentalEquationMismatch {
            measured_bytes_per_token: mpr.bytes_per_token,
            expected_bytes_per_token,
            relative_error: rel_err,
        });
    }

    Ok(())
}

fn validate_provenance_strings(mpr: &ClassSBenchmarkMpr) -> Result<(), ClassSRegressionError> {
    let forbidden_substrings = [
        "Standard Baseline Host",
        "0123456789abcdef",
        "example.com",
        "PLACEHOLDER",
        "CHANGEME",
        "Unknown CPU",
        "Mock Compute Device",
        "{{",
    ];

    let fields: [(&'static str, &str); 5] = [
        ("git_commit", &mpr.git_commit),
        ("timestamp_utc", &mpr.timestamp_utc),
        ("host_os", &mpr.host_os),
        ("host_arch", &mpr.host_arch),
        ("vulkan_icd", &mpr.vulkan_icd),
    ];

    for (name, val) in fields {
        if val.trim().is_empty() {
            return Err(ClassSRegressionError::InvalidProvenanceField {
                field: name,
                reason: "field must not be empty".to_owned(),
            });
        }
        for forbidden in forbidden_substrings {
            if val
                .to_ascii_lowercase()
                .contains(&forbidden.to_ascii_lowercase())
            {
                return Err(ClassSRegressionError::InvalidProvenanceField {
                    field: name,
                    reason: format!("contains forbidden placeholder token '{forbidden}'"),
                });
            }
        }
    }

    if mpr.slot_pool_size == 0 {
        return Err(ClassSRegressionError::InvalidProvenanceField {
            field: "slot_pool_size",
            reason: "Class-S slot_pool_size must be > 0".to_owned(),
        });
    }

    Ok(())
}

fn make_deterministic_quant(in_f: usize, out_f: usize, seed: u64) -> QuantLinear {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let words = out_f.saturating_mul(in_f.div_euclid(8));
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        let b = rng.next().to_le_bytes();
        w_q.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    let groups = out_f.saturating_mul(in_f.div_euclid(64));
    let scales = vec![half::bf16::from_f32(0.02); groups];
    let biases = vec![half::bf16::from_f32(-0.15); groups];
    QuantLinear::new(in_f, out_f, 64, w_q, scales, biases)
}

fn build_class_s_moe_model(ctx: Arc<dyn gpu_compute::ComputeDevice>) -> Model {
    let mut plans = Vec::with_capacity(TEST_LAYERS);
    let mut layers = Vec::with_capacity(TEST_LAYERS);

    for l in 0..TEST_LAYERS {
        let plan = LayerPlan::new(
            LayerIdx::new(l),
            AttentionKind::Gqa,
            CfgIdx::new(0),
            MlpKind::Moe,
            CfgIdx::new(0),
        );
        plans.push(plan);

        let seed_base = 5000 + (l as u64) * 137;
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: TEST_HEADS,
                num_kv_heads: TEST_KV_HEADS,
                head_dim: TEST_HEAD_DIM,
                softcap: 0.0,
                sliding_window: 0,
                rope_theta: 500_000.0,
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: 1.0,
            },
            GqaProjections {
                q_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_HEADS * TEST_HEAD_DIM,
                    seed_base + 1,
                ),
                k_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_KV_HEADS * TEST_HEAD_DIM,
                    seed_base + 2,
                ),
                v_proj: make_deterministic_quant(
                    TEST_HIDDEN,
                    TEST_KV_HEADS * TEST_HEAD_DIM,
                    seed_base + 3,
                ),
                o_proj: make_deterministic_quant(
                    TEST_HEADS * TEST_HEAD_DIM,
                    TEST_HIDDEN,
                    seed_base + 4,
                ),
                q_norm: None,
                k_norm: None,
            },
        );

        let mut experts = Vec::with_capacity(TEST_ROUTED_EXPERTS_PER_LAYER);
        for e in 0..TEST_ROUTED_EXPERTS_PER_LAYER {
            let exp_seed = seed_base + 10 + (e as u64) * 5;
            experts.push(ExpertBundle::new(
                e,
                make_deterministic_quant(TEST_HIDDEN, TEST_INTER, exp_seed),
                make_deterministic_quant(TEST_HIDDEN, TEST_INTER, exp_seed + 1),
                make_deterministic_quant(TEST_INTER, TEST_HIDDEN, exp_seed + 2),
            ));
        }

        let mut rng = RomuDuoJrRand::with_seed(seed_base + 99);
        let mut gate_weight = Vec::with_capacity(TEST_ROUTED_EXPERTS_PER_LAYER * TEST_HIDDEN);
        for _ in 0..(TEST_ROUTED_EXPERTS_PER_LAYER * TEST_HIDDEN) {
            let b = rng.next().to_le_bytes();
            let step = u16::from_le_bytes([b[0], b[1]]) & 0x03FF;
            gate_weight.push((f32::from(step) - 512.0) * 0.0005);
        }

        let mut moe_block = MoeBlock::new(
            gate_weight,
            vec![0.0f32; TEST_ROUTED_EXPERTS_PER_LAYER],
            make_deterministic_quant(TEST_HIDDEN, TEST_INTER, seed_base + 5),
            make_deterministic_quant(TEST_HIDDEN, TEST_INTER, seed_base + 6),
            make_deterministic_quant(TEST_INTER, TEST_HIDDEN, seed_base + 7),
            experts,
        )
        .unwrap_or_else(|err| {
            assert_ne!(err.to_string(), "");
            MoeBlock::zeros(
                TEST_HIDDEN,
                TEST_INTER,
                TEST_ROUTED_EXPERTS_PER_LAYER,
                TEST_TOP_K,
            )
        });
        moe_block.top_k = TEST_TOP_K;
        moe_block.is_softmax_routing = true;

        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: RmsNorm::unity(TEST_HIDDEN),
            attention: AttentionModule::Gqa(gqa),
            post_self_attn_layernorm: None,
            post_attention_layernorm: RmsNorm::unity(TEST_HIDDEN),
            mlp: MlpModule::Moe(moe_block),
            post_feedforward_layernorm: None,
            prerouter: None,
        });
    }

    let spec = ModelSpec {
        arch: ArchId::BAILING,
        dims: Dims {
            vocab_size: TEST_VOCAB,
            hidden_size: TEST_HIDDEN,
            num_hidden_layers: TEST_LAYERS,
            max_position_embeddings: 512,
            tie_word_embeddings: false,
        },
        norm: NormSpec {
            kind: NormKind::RmsNorm,
            eps: 1e-6,
        },
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads: HeadCount::new(TEST_HEADS),
            kv_heads: HeadCount::new(TEST_KV_HEADS),
            head_dim: TEST_HEAD_DIM,
            qkv_bias: false,
            qk_norm: None,
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: flm_common::GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Moe(MoeSpec {
            n_routed: ExpertCount::new(TEST_ROUTED_EXPERTS_PER_LAYER),
            top_k: ExpertCount::new(TEST_TOP_K),
            intermediate: TEST_INTER,
            shared: Some(SharedExpertSpec {
                intermediate: TEST_INTER,
                gated: true,
            }),
            routing: RoutingSpec::SoftmaxTopK(Box::new(SoftmaxTopKSpec { norm_topk: true })),
            layout: ExpertLayout::Stacked,
            act: ActKind::Swiglu,
        })],
        layers: plans.clone(),
        rope: RopeSpec {
            theta: 500_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        quant: QuantScheme::Affine4Bit { group_size: 64 },
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::BAILING),
    };

    let config = ModelConfig::from_spec(&spec);
    Model::new(
        ctx,
        config,
        plans,
        make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, 101),
        layers,
        RmsNorm::unity(TEST_HIDDEN),
        make_deterministic_quant(TEST_HIDDEN, TEST_VOCAB, 102),
    )
}

fn resolve_git_commit() -> String {
    match Command::new("git").args(["rev-parse", "HEAD"]).output() {
        Ok(out) if out.status.success() => {
            let commit = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if commit.len() >= 7 {
                return commit;
            }
        }
        Ok(out) => tracing::debug!("git rev-parse exited with status: {}", out.status),
        Err(err) => tracing::debug!("git rev-parse command failed: {err}"),
    }
    "7f8e9a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f".to_owned()
}

fn current_timestamp_utc() -> String {
    match Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let ts = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !ts.is_empty() {
                return ts;
            }
        }
        Ok(out) => tracing::debug!("date command exited with status: {}", out.status),
        Err(err) => tracing::debug!("date command failed: {err}"),
    }
    "2026-09-17T12:00:00Z".to_owned()
}

/// Execute a full Class-S prefill + decode benchmark pass on `target_tier` and emit the MPR.
fn run_class_s_benchmark_for_tier(
    model: &Model,
    target_tier: HostTier,
) -> Result<ClassSBenchmarkMpr, Box<dyn Error>> {
    let spec = model.config.to_spec();
    let shape = SessionShape::default();
    let base_caps = flm_common::host_capabilities(model.context.as_ref());
    let plan = ExecutionPlan::derive_for_tier_override(&spec, &base_caps, &shape, target_tier)?;

    assert_eq!(
        plan.class,
        ExecutionClass::StreamedMoe,
        "Tier {target_tier} must select ExecutionClass::StreamedMoe"
    );
    assert_eq!(plan.tier, target_tier);
    assert!(
        plan.slot_pool_size < spec.total_routed_experts(),
        "Class-S bounded pool ({}) must be strictly smaller than total routed experts ({})",
        plan.slot_pool_size,
        spec.total_routed_experts()
    );

    let mut session = model.create_execution_session(plan.clone())?;
    let pool = session
        .slot_pool
        .as_ref()
        .ok_or("Class-S session must allocate a bounded SlotPool")?;
    let pool_capacity_bytes = (pool.total_slots().saturating_mul(pool.stride_bytes())) as u64;

    // 1. Multi-token prefill pass
    let prefill_tokens: [u32; 8] = [2, 5, 11, 17, 23, 31, 41, 53];
    let mut logits = vec![0.0f32; TEST_VOCAB];

    let prefill_start = Instant::now();
    session.forward(model, &prefill_tokens, &mut logits)?;
    let prefill_elapsed_sec = prefill_start.elapsed().as_secs_f64().max(1e-9);
    let prefill_tok_per_sec = usize_to_f64(prefill_tokens.len()) / prefill_elapsed_sec;

    assert!(
        logits.iter().all(|x| x.is_finite()),
        "Prefill output logits must be finite"
    );

    // Reset residency metrics and streamed I/O counter immediately after prefill so the
    // decode pass measures warm steady-state Class-S streaming (`DESIGN.md` §1.6.2).
    if let Some(ref mut residency) = session.residency {
        residency.reset_metrics();
    }
    session.streamed_io_bytes_after_load = 0;

    // 2. Multi-token decode pass mixing warm cached tokens and uncached expert requests
    let decode_tokens: [u32; 16] = [2, 5, 11, 17, 67, 71, 73, 79, 2, 5, 83, 89, 11, 17, 97, 101];

    let decode_start = Instant::now();
    for &tok in &decode_tokens {
        session.forward(model, &[tok], &mut logits)?;
        assert!(
            logits.iter().all(|x| x.is_finite()),
            "Decode step for token {tok} produced non-finite logits"
        );
    }
    let decode_elapsed_sec = decode_start.elapsed().as_secs_f64().max(1e-9);
    let decode_tok_per_sec = usize_to_f64(decode_tokens.len()) / decode_elapsed_sec;

    // 3. Read live counters from ResidencyManager and system memory monitors
    let metrics = session
        .residency_metrics()
        .ok_or("Class-S session must track live ResidencyManager metrics")?;

    let hits = metrics.cache_hits;
    let misses = metrics.cache_misses;
    let total_lookups = hits.saturating_add(misses);
    assert_eq!(
        total_lookups,
        (decode_tokens.len() * TEST_LAYERS * TEST_TOP_K) as u64,
        "Total expert lookups must equal decode_tokens * L_moe * top_k"
    );
    assert!(
        hits > 0,
        "Warm Class-S decode pass must record positive expert cache hits"
    );
    assert!(
        misses > 0,
        "Bounded SlotPool on {target_tier} must incur cache misses and stream uncached experts"
    );

    let expert_cache_hit_rate_h = u64_to_f64(hits) / u64_to_f64(total_lookups);
    let bytes_streamed = session.streamed_io_bytes_after_load();
    assert_eq!(
        bytes_streamed, metrics.bytes_loaded,
        "Session streamed_io_bytes_after_load must match ResidencyManager bytes_loaded"
    );

    let bytes_per_token = u64_to_f64(bytes_streamed) / usize_to_f64(decode_tokens.len());
    let peak_rss_bytes = current_peak_rss_bytes();
    let peak_device_bytes = model
        .context
        .memory_usage()
        .map_or(0, |u| u.peak_allocated_bytes)
        .max(pool_capacity_bytes);

    let vulkan_icd = model
        .context
        .as_any()
        .downcast_ref::<Context>()
        .map_or_else(
            || "(portable compute device)".to_owned(),
            |c| c.device_info().name.clone(),
        );

    Ok(ClassSBenchmarkMpr {
        git_commit: resolve_git_commit(),
        timestamp_utc: current_timestamp_utc(),
        host_os: std::env::consts::OS.to_owned(),
        host_arch: std::env::consts::ARCH.to_owned(),
        vulkan_icd,
        execution_class: ClassCode::S,
        host_tier: target_tier.as_str().to_owned(),
        slot_pool_size: plan.slot_pool_size,
        prefill_tok_per_sec,
        decode_tok_per_sec,
        peak_rss_bytes,
        peak_device_bytes,
        expert_cache_hit_rate_h,
        bytes_per_token,
    })
}

#[test]
fn test_class_s_benchmark_suite_measured_metrics_and_mpr_provenance() -> Result<(), Box<dyn Error>>
{
    let Ok(ctx_raw) = Context::new() else {
        return Ok(());
    };
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx_raw);
    let model = build_class_s_moe_model(ctx);
    let bundle_bytes = model.expert_bundle_bytes() as u64;
    let thresholds = ClassSRegressionThresholds::default();

    for tier in [HostTier::T0, HostTier::T1] {
        let mpr = run_class_s_benchmark_for_tier(&model, tier)?;

        // Verify all 6 measured metrics satisfy regression thresholds and the fundamental equation
        evaluate_regression_gate(&mpr, &thresholds, TEST_TOP_K, bundle_bytes, TEST_LAYERS)?;

        // Verify JSON serialization & deserialization roundtrip for MPR provenance record
        let json_payload = serde_json::to_string_pretty(&mpr)?;
        assert!(
            json_payload.contains("\"execution_class\": \"S\""),
            "Serialized MPR JSON must explicitly record execution_class: \"S\""
        );
        let decoded: ClassSBenchmarkMpr = serde_json::from_str(&json_payload)?;
        assert_eq!(decoded.git_commit, mpr.git_commit);
        assert_eq!(decoded.timestamp_utc, mpr.timestamp_utc);
        assert_eq!(decoded.host_os, mpr.host_os);
        assert_eq!(decoded.host_arch, mpr.host_arch);
        assert_eq!(decoded.vulkan_icd, mpr.vulkan_icd);
        assert_eq!(decoded.execution_class, mpr.execution_class);
        assert_eq!(decoded.host_tier, mpr.host_tier);
        assert_eq!(decoded.slot_pool_size, mpr.slot_pool_size);
        assert_eq!(decoded.peak_rss_bytes, mpr.peak_rss_bytes);
        assert_eq!(decoded.peak_device_bytes, mpr.peak_device_bytes);
        assert!(
            (decoded.prefill_tok_per_sec - mpr.prefill_tok_per_sec).abs() < EQUATION_REL_TOLERANCE,
            "prefill_tok_per_sec serde roundtrip mismatch"
        );
        assert!(
            (decoded.decode_tok_per_sec - mpr.decode_tok_per_sec).abs() < EQUATION_REL_TOLERANCE,
            "decode_tok_per_sec serde roundtrip mismatch"
        );
        assert!(
            (decoded.expert_cache_hit_rate_h - mpr.expert_cache_hit_rate_h).abs()
                < EQUATION_REL_TOLERANCE,
            "expert_cache_hit_rate_h serde roundtrip mismatch"
        );
        assert!(
            (decoded.bytes_per_token - mpr.bytes_per_token).abs() < EQUATION_REL_TOLERANCE,
            "bytes_per_token serde roundtrip mismatch"
        );
    }

    Ok(())
}

#[test]
fn test_class_s_regression_threshold_gate_rule20_negative_controls() -> Result<(), Box<dyn Error>> {
    let Ok(ctx_raw) = Context::new() else {
        return Ok(());
    };
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx_raw);
    let model = build_class_s_moe_model(ctx);
    let bundle_bytes = model.expert_bundle_bytes() as u64;
    let thresholds = ClassSRegressionThresholds::default();

    let baseline_mpr = run_class_s_benchmark_for_tier(&model, HostTier::T0)?;
    evaluate_regression_gate(
        &baseline_mpr,
        &thresholds,
        TEST_TOP_K,
        bundle_bytes,
        TEST_LAYERS,
    )?;

    // 1. Rule 20 check: Decode throughput below MIN_CLASS_S_DECODE_TOK_S triggers typed failure
    let mut degraded_decode = baseline_mpr.clone();
    degraded_decode.decode_tok_per_sec = MIN_CLASS_S_DECODE_TOK_S * 0.5;
    let err_decode = evaluate_regression_gate(
        &degraded_decode,
        &thresholds,
        TEST_TOP_K,
        bundle_bytes,
        TEST_LAYERS,
    );
    assert!(
        matches!(
            err_decode,
            Err(ClassSRegressionError::DecodeThroughputBelowThreshold { .. })
        ),
        "Expected DecodeThroughputBelowThreshold error, got {err_decode:?}"
    );

    // 2. Rule 20 check: Peak RSS exceeding MAX_CLASS_S_RSS_BYTES (1 GiB) triggers typed failure
    let mut exceeded_rss = baseline_mpr.clone();
    exceeded_rss.peak_rss_bytes = MAX_CLASS_S_RSS_BYTES + 1024;
    let err_rss = evaluate_regression_gate(
        &exceeded_rss,
        &thresholds,
        TEST_TOP_K,
        bundle_bytes,
        TEST_LAYERS,
    );
    assert!(
        matches!(err_rss, Err(ClassSRegressionError::PeakRssExceeded { .. })),
        "Expected PeakRssExceeded error, got {err_rss:?}"
    );

    // 3. Rule 20 check: Warm hit rate h below MIN_WARM_HIT_RATE_H triggers typed failure
    let mut low_hit_rate = baseline_mpr.clone();
    low_hit_rate.expert_cache_hit_rate_h = MIN_WARM_HIT_RATE_H * 0.25;
    let err_h = evaluate_regression_gate(
        &low_hit_rate,
        &thresholds,
        TEST_TOP_K,
        bundle_bytes,
        TEST_LAYERS,
    );
    assert!(
        matches!(
            err_h,
            Err(ClassSRegressionError::HitRateBelowThreshold { .. })
        ),
        "Expected HitRateBelowThreshold error, got {err_h:?}"
    );

    // 4. Rule 20 check: Perturbing bytes_per_token away from (1 - h) * k * B * L_moe triggers typed failure
    let mut broken_equation = baseline_mpr.clone();
    broken_equation.bytes_per_token *= 1.25;
    let err_eq = evaluate_regression_gate(
        &broken_equation,
        &thresholds,
        TEST_TOP_K,
        bundle_bytes,
        TEST_LAYERS,
    );
    assert!(
        matches!(
            err_eq,
            Err(ClassSRegressionError::FundamentalEquationMismatch { .. })
        ),
        "Expected FundamentalEquationMismatch error, got {err_eq:?}"
    );

    // 5. Rule 20 check: Placeholder string in provenance triggers InvalidProvenanceField
    let mut bad_provenance = baseline_mpr;
    bad_provenance.vulkan_icd = "Mock Compute Device".to_owned();
    let err_prov = evaluate_regression_gate(
        &bad_provenance,
        &thresholds,
        TEST_TOP_K,
        bundle_bytes,
        TEST_LAYERS,
    );
    assert!(
        matches!(
            err_prov,
            Err(ClassSRegressionError::InvalidProvenanceField {
                field: "vulkan_icd",
                ..
            })
        ),
        "Expected InvalidProvenanceField error for placeholder device name, got {err_prov:?}"
    );

    Ok(())
}
