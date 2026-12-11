// verification-level: V5
//! Parity of the batched GPU prefill paths (`L170.B.2`) against the per-token reference.
//!
//! The batched paths record each KDA layer's attention once per block of [`KDA_BATCH_TOKENS`]
//! tokens (GEMM projections, block convolutions, a single recurrence scan per head), each GQA
//! layer's attention once per block of [`GQA_BATCH_TOKENS`] tokens (GEMM projections, block head
//! norms and `RoPE`, one cache write and one attention dispatch over every `(head, row)` pair), and
//! each dense MLP once per block of [`DENSE_BATCH_TOKENS`] tokens (gate/up/down GEMMs, one
//! activation and one residual add per block). They must produce the same logits as recording
//! token by token, across partial blocks, multi-block chunks, multi-chunk prompts, `f32` and packed
//! (`Bf16`, `Fp8E4m3`) KV caches, and for the decode step that follows prefill (which reads the
//! conv, recurrent and KV state the batched paths left behind).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex, OnceLock};

use flm_common::{AttentionKind, KvPrecision};
use flm_engine::{
    ModelConfig, PrefillChunkSize, SessionState, decode_step,
    prefill::{
        DENSE_BATCH_TOKENS, GQA_BATCH_TOKENS, KDA_BATCH_TOKENS, MLA_BATCH_TOKENS,
        PrefillAttentionMode, batched_dense_blocks_total, batched_gqa_blocks_total,
        batched_kda_blocks_total, batched_mla_blocks_total, prefill,
        reset_batched_dense_blocks_total, reset_batched_gqa_blocks_total,
        reset_batched_kda_blocks_total, reset_batched_mla_blocks_total, set_prefill_attention_mode,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{AttentionModule, MlpModule, model::Model, modules::LoraDelta};
use flm_testkit::{
    TinyModelSpec,
    gpu::{DEVICE_NAME_VULKAN, DEVICE_NAME_WGPU, TestDevice, require_gpu_env, warn_gpu_skip},
    tiny::TinyLlamaSpec,
};
use gpu_compute::{ComputeDevice, vulkan::Context, wgpu::WgpuDevice};

static TEST_MUTEX: Mutex<()> = Mutex::new(());

const VOCAB_SIZE: usize = 256;
const NUM_LAYERS: usize = 2;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const GROUP_SIZE: usize = 64;
const MAX_POSITIONS: usize = 2048;
const SEED_KDA_DENSE: u64 = 0x170B_2001;
const SEED_KDA_MOE: u64 = 0x170B_2002;
const SEED_GQA_DENSE: u64 = 0x170B_2003;
const SEED_KDA_QWEN: u64 = 0x170B_2004;
const SEED_QWEN35: u64 = 0x170B_2005;
/// Residual-stream bound for the clipped fixture: small enough that the Trap T1 guard clips the
/// seeded activations, so the batched clip pass is compared against the per-token one.
const TIGHT_HIDDEN_CLIP: f32 = 0.5;
/// Same bound as the per-token batched-attention parity test (`numerics_and_quant.md`), scaled by
/// the logit magnitude so long prompts with larger activations are compared fairly.
const RELATIVE_TOLERANCE: f32 = 1e-4;
/// `Fp8E4m3` quantizes K/V projections onto a 3-bit mantissa grid (`step = 2^-3`), so a 1-ULP
/// `f32` reduction-order difference between `gemm_4bit_tiled` and `qmv_4bit` straddling an FP8
/// rounding midpoint flips one cached entry by 1 FP8 ULP (`~0.0625 / seq_len` after attention).
const RELATIVE_TOLERANCE_FP8: f32 = 5e-4;
const DECODE_TOKEN: u32 = 7;

/// Two-layer miniature of the `Qwen3.5-0.8B-MLX-4bit` layout: a Gated `DeltaNet` layer followed by
/// a full-attention layer with Q/K head norms, a gated attention output and partial `RoPE`, both
/// with dense `SwiGLU` MLPs.
const QWEN35_HYBRID_CONFIG: &str = r#"{
  "architectures": ["Qwen3_5ForConditionalGeneration"],
  "model_type": "qwen3_5",
  "text_config": {
    "attn_output_gate": true,
    "full_attention_interval": 2,
    "head_dim": 32,
    "hidden_act": "silu",
    "hidden_size": 64,
    "intermediate_size": 128,
    "layer_types": ["linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 32,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 2,
    "linear_value_head_dim": 32,
    "max_position_embeddings": 2048,
    "model_type": "qwen3_5_text",
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "num_key_value_heads": 1,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": false,
    "vocab_size": 256,
    "rope_parameters": {
      "rope_type": "default",
      "rope_theta": 10000000,
      "partial_rotary_factor": 0.25
    }
  }
}"#;

/// Restores the process-wide prefill switches this test flips, even if an assertion fails.
struct PrefillSwitchResetGuard;

impl Drop for PrefillSwitchResetGuard {
    fn drop(&mut self) {
        set_prefill_attention_mode(PrefillAttentionMode::BatchedAttention);
    }
}

/// Which recording strategy a prefill run uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrefillPath {
    /// Block-batched attention and dense MLP (the production default).
    Batched,
    /// Token-by-token attention and the small-M tile MLP (the reference).
    PerToken,
}

/// What a parity check runs after prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FollowUp {
    /// One decode step, which reads the state the prefill left behind.
    Decode,
    /// Nothing: the decode step of a deliberately clipped model trips the sustained-overflow
    /// trap, which is decode behaviour rather than prefill parity.
    PrefillOnly,
}

/// Blocks recorded by each batched path during one run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BatchedBlocks {
    kda: u64,
    gqa: u64,
    mla: u64,
    dense: u64,
}

fn gpu_devices() -> &'static [TestDevice] {
    static GPU_DEVICES: OnceLock<Vec<TestDevice>> = OnceLock::new();
    GPU_DEVICES.get_or_init(|| {
        let mut devices = Vec::with_capacity(2);
        match Context::new() {
            Ok(ctx) => devices.push(TestDevice {
                name: DEVICE_NAME_VULKAN,
                device: Arc::new(ctx),
            }),
            Err(err) => {
                assert!(
                    !require_gpu_env(),
                    "Vulkan compute context is required but failed to initialize: {err}"
                );
                warn_gpu_skip(DEVICE_NAME_VULKAN, &err.to_string());
            }
        }
        match WgpuDevice::new() {
            Ok(dev) => devices.push(TestDevice {
                name: DEVICE_NAME_WGPU,
                device: Arc::new(dev),
            }),
            Err(err) => {
                assert!(
                    !require_gpu_env(),
                    "WGPU compute device is required but failed to initialize: {err}"
                );
                warn_gpu_skip(DEVICE_NAME_WGPU, &err.to_string());
            }
        }
        devices
    })
}

fn build(device: Arc<dyn ComputeDevice>, config_json: &str, seed: u64) -> Model {
    let mut cfg = ModelConfig::from_json_str(config_json).expect("fixture config must parse");
    cfg.max_position_embeddings = MAX_POSITIONS;
    build_seeded_random_model(device, &cfg, seed)
}

/// Two-layer hybrid (KDA + MLA) model; `num_experts == 0` gives dense MLPs, otherwise `MoE`
/// layers that need the per-token router after the batched attention.
fn hybrid_kda_model(device: Arc<dyn ComputeDevice>, num_experts: usize, seed: u64) -> Model {
    let spec = TinyModelSpec {
        num_layers: NUM_LAYERS,
        num_experts,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        group_size: GROUP_SIZE,
        vocab_size: VOCAB_SIZE,
    };
    let mut cfg = ModelConfig::from_json_str(&spec.config_json_string())
        .expect("tiny hybrid config must parse");
    cfg.layer_group_size = 2;
    cfg.max_position_embeddings = MAX_POSITIONS;
    build_seeded_random_model(device, &cfg, seed)
}

/// Two-layer Llama-style model: plain GQA attention and dense `SwiGLU` MLPs.
fn gqa_dense_model(device: Arc<dyn ComputeDevice>, seed: u64) -> Model {
    let spec = TinyLlamaSpec {
        num_layers: NUM_LAYERS,
        hidden_size: HIDDEN_SIZE,
        intermediate_size: INTERMEDIATE_SIZE,
        vocab_size: VOCAB_SIZE,
        ..TinyLlamaSpec::default()
    };
    build(device, &spec.config_json_string(), seed)
}

/// Switch every KDA layer of `model` to Qwen `GatedDeltaNet` numerics (softplus decay, normalised
/// Q/K, `SiLU` output gate), the linear-attention variant of `Qwen3.5-0.8B-MLX-4bit`. The flag only
/// selects kernel modes at record time, so flipping it on a built model is sound.
fn with_qwen_gated_delta_net(mut model: Model) -> Model {
    for layer in &mut model.layers {
        if let AttentionModule::Kda(kda) = &mut layer.attention {
            kda.is_qwen = true;
        }
    }
    model
}

fn synthetic_lora(target: &str, in_features: usize, out_features: usize, seed: usize) -> LoraDelta {
    const RANK: usize = 4;
    let fill = |len: usize, salt: usize| -> Vec<f32> {
        (0..len)
            .map(|i| {
                let raw = i16::try_from((i * 17 + seed * 31 + salt) % 29)
                    .expect("mod 29 fits in i16")
                    - 14;
                f32::from(raw) * 0.01
            })
            .collect()
    };
    LoraDelta::new_with_scale(
        target,
        in_features,
        out_features,
        2.0,
        fill(RANK * in_features, 3),
        fill(out_features * RANK, 11),
    )
    .expect("synthetic LoRA dimensions must be valid")
}

/// Attach residual `LoRA` adapters to every KDA, MLA, and dense MLP projection of `model`
/// (mirroring `edge0-8b`'s built-in `LoRA` deltas on `KDA`, `MLA`, and layer-0 `DenseMlp`).
fn with_kda_mla_dense_lora(mut model: Model) -> Model {
    for (idx, layer) in model.layers.iter_mut().enumerate() {
        let base = format!("model.layers.{idx}");
        match &mut layer.attention {
            AttentionModule::Kda(kda) => {
                let (h, p, n) = (kda.hidden_size, kda.proj_dim, kda.num_heads);
                kda.q_lora = Some(synthetic_lora(&format!("{base}.attention.q_proj"), h, p, 1));
                kda.k_lora = Some(synthetic_lora(&format!("{base}.attention.k_proj"), h, p, 2));
                kda.v_lora = Some(synthetic_lora(&format!("{base}.attention.v_proj"), h, p, 3));
                kda.f_lora = Some(synthetic_lora(&format!("{base}.attention.f_proj"), h, p, 4));
                kda.b_lora = Some(synthetic_lora(&format!("{base}.attention.b_proj"), h, n, 5));
                kda.g_lora = Some(synthetic_lora(&format!("{base}.attention.g_proj"), h, p, 6));
                kda.o_lora = Some(synthetic_lora(&format!("{base}.attention.o_proj"), p, h, 7));
            }
            AttentionModule::Mla(mla) => {
                let h = mla.hidden_size;
                let q_r = mla.q_a_layernorm.dim;
                let q_full = mla.num_heads * mla.qk_head_dim;
                let kv_r = mla.kv_a_layernorm.dim;
                let kv_out = mla.kv_b_proj.out_features;
                let v_full = mla.num_heads * mla.v_head_dim;
                mla.q_b_lora = Some(synthetic_lora(
                    &format!("{base}.attention.q_b_proj"),
                    q_r,
                    q_full,
                    8,
                ));
                mla.kv_b_lora = Some(synthetic_lora(
                    &format!("{base}.attention.kv_b_proj"),
                    kv_r,
                    kv_out,
                    9,
                ));
                if mla.g_proj.is_some() {
                    mla.g_lora = Some(synthetic_lora(
                        &format!("{base}.attention.g_proj"),
                        h,
                        mla.num_heads,
                        10,
                    ));
                }
                mla.dense_lora = Some(synthetic_lora(
                    &format!("{base}.attention.dense"),
                    v_full,
                    h,
                    11,
                ));
            }
            AttentionModule::Gqa(_) | AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
        if let MlpModule::Dense(dense) = &mut layer.mlp {
            let (h, inter) = (dense.hidden_size, dense.intermediate_size);
            dense.gate_lora = Some(synthetic_lora(
                &format!("{base}.mlp.gate_proj"),
                h,
                inter,
                12,
            ));
            dense.up_lora = Some(synthetic_lora(&format!("{base}.mlp.up_proj"), h, inter, 13));
            dense.down_lora = Some(synthetic_lora(
                &format!("{base}.mlp.down_proj"),
                inter,
                h,
                14,
            ));
        }
    }
    model
}

fn has_attention(model: &Model, kind: AttentionKind) -> bool {
    model.plans.iter().any(|plan| plan.attention == kind)
}

fn has_dense_layer(model: &Model) -> bool {
    model
        .layers
        .iter()
        .any(|layer| matches!(layer.mlp, MlpModule::Dense(_)))
}

fn prompt(len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| u32::try_from((i * 37 + 11) % (VOCAB_SIZE - 1) + 1).unwrap_or(1))
        .collect()
}

/// One prefill scenario: prompt length, chunk length, KV-cache format and what runs after prefill.
#[derive(Debug, Clone, Copy)]
struct Scenario {
    prompt_len: usize,
    chunk_len: usize,
    kv: KvPrecision,
    follow_up: FollowUp,
}

/// Prefill `tokens` along `path` as `scenario` describes, then run its follow-up; returns the
/// prefill logits and, for [`FollowUp::Decode`], the decode logits.
fn run(
    model: &Model,
    tokens: &[u32],
    scenario: Scenario,
    path: PrefillPath,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let per_token = path == PrefillPath::PerToken;
    set_prefill_attention_mode(if per_token {
        PrefillAttentionMode::PerTokenReference
    } else {
        PrefillAttentionMode::BatchedAttention
    });
    let mut state = SessionState::for_model(model);
    state.is_fully_resident = true;
    state.set_kv_precision(scenario.kv);
    let mut prefill_logits = vec![0.0_f32; model.config.vocab_size];
    prefill(
        model,
        tokens,
        &mut state,
        Some(PrefillChunkSize::new(scenario.chunk_len).expect("valid chunk size")),
        &mut prefill_logits,
    )
    .expect("prefill must succeed");
    assert_eq!(
        state.kv_precision(),
        scenario.kv,
        "the session must cache keys and values in the requested format"
    );
    if scenario.follow_up == FollowUp::PrefillOnly {
        return (prefill_logits, None);
    }
    let mut decode_logits = vec![0.0_f32; model.config.vocab_size];
    decode_step(model, DECODE_TOKEN, &mut state, &mut decode_logits)
        .expect("decode after prefill must succeed");
    (prefill_logits, Some(decode_logits))
}

fn assert_close(label: &str, kv: KvPrecision, batched: &[f32], reference: &[f32]) {
    assert_eq!(batched.len(), reference.len(), "{label}: length mismatch");
    let scale = reference.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
    let mut max_diff = 0.0_f32;
    for (&b, &r) in batched.iter().zip(reference) {
        assert!(b.is_finite() && r.is_finite(), "{label}: non-finite logit");
        max_diff = max_diff.max((b - r).abs());
    }
    let tol = if kv == KvPrecision::Fp8E4m3 {
        RELATIVE_TOLERANCE_FP8
    } else {
        RELATIVE_TOLERANCE
    };
    assert!(
        max_diff <= tol * scale,
        "{label}: batched logits diverge from the per-token reference (max_diff={max_diff}, scale={scale}, tol={tol})"
    );
}

/// Reset the batched-block counters and return them after `f` ran.
fn count_batched_blocks<T>(f: impl FnOnce() -> T) -> (T, BatchedBlocks) {
    reset_batched_kda_blocks_total();
    reset_batched_gqa_blocks_total();
    reset_batched_mla_blocks_total();
    reset_batched_dense_blocks_total();
    let out = f();
    let blocks = BatchedBlocks {
        kda: batched_kda_blocks_total(),
        gqa: batched_gqa_blocks_total(),
        mla: batched_mla_blocks_total(),
        dense: batched_dense_blocks_total(),
    };
    (out, blocks)
}

fn check_parity(model: &Model, label: &str, scenario: Scenario) {
    let tokens = prompt(scenario.prompt_len);
    let ((batched_prefill, batched_decode), blocks) =
        count_batched_blocks(|| run(model, &tokens, scenario, PrefillPath::Batched));
    for (path, recorded, expected) in [
        (
            "KDA attention",
            blocks.kda,
            has_attention(model, AttentionKind::Kda),
        ),
        (
            "GQA attention",
            blocks.gqa,
            has_attention(model, AttentionKind::Gqa),
        ),
        (
            "MLA attention",
            blocks.mla,
            has_attention(model, AttentionKind::Mla),
        ),
        ("dense MLP", blocks.dense, has_dense_layer(model)),
    ] {
        assert_eq!(
            recorded > 0,
            expected,
            "{label}: batched {path} must run exactly when the model has such a layer \
             ({recorded} blocks)"
        );
    }
    let ((reference_prefill, reference_decode), reference_blocks) =
        count_batched_blocks(|| run(model, &tokens, scenario, PrefillPath::PerToken));
    assert_eq!(
        reference_blocks,
        BatchedBlocks {
            kda: 0,
            gqa: 0,
            mla: 0,
            dense: 0
        },
        "{label}: the per-token reference must not take a batched path"
    );
    assert_close(
        &format!("{label} prefill"),
        scenario.kv,
        &batched_prefill,
        &reference_prefill,
    );
    if let (Some(batched), Some(reference)) = (batched_decode, reference_decode) {
        assert_close(
            &format!("{label} decode"),
            scenario.kv,
            &batched,
            &reference,
        );
    }
}

/// Partial block, exactly one block, several blocks with a ragged tail, and a prompt spanning
/// several chunks (state carried across chunk boundaries), with an `f32` KV cache; then the
/// multi-chunk prompt with the packed `Bf16` and `Fp8E4m3` caches.
fn check_all_shapes(model: &Model, label: &str) {
    let block = KDA_BATCH_TOKENS
        .max(GQA_BATCH_TOKENS)
        .max(MLA_BATCH_TOKENS)
        .max(DENSE_BATCH_TOKENS);
    for (shape, prompt_len, chunk_len, kv) in [
        ("partial", 5, 64, KvPrecision::F32),
        ("one-block", block, block, KvPrecision::F32),
        ("multi-block", 2 * block + 37, 512, KvPrecision::F32),
        ("multi-chunk", 300, 96, KvPrecision::F32),
        ("multi-chunk-bf16", 300, 96, KvPrecision::Bf16),
        ("multi-chunk-fp8", 300, 96, KvPrecision::Fp8E4m3),
    ] {
        check_parity(
            model,
            &format!("{label}/{shape}"),
            Scenario {
                prompt_len,
                chunk_len,
                kv,
                follow_up: FollowUp::Decode,
            },
        );
    }
}

#[test]
fn batched_prefill_matches_per_token_reference() {
    let _lock = TEST_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _switch_guard = PrefillSwitchResetGuard;
    for TestDevice {
        name: backend,
        device,
    } in gpu_devices()
    {
        let kda_dense = hybrid_kda_model(Arc::clone(device), 0, SEED_KDA_DENSE);
        assert!(
            has_attention(&kda_dense, AttentionKind::Kda) && has_dense_layer(&kda_dense),
            "[{backend}] kda-dense fixture must contain KDA attention and dense MLPs"
        );
        check_all_shapes(&kda_dense, &format!("{backend}/kda-dense"));
        drop(kda_dense);

        let kda_lora =
            with_kda_mla_dense_lora(hybrid_kda_model(Arc::clone(device), 0, SEED_KDA_DENSE));
        check_all_shapes(&kda_lora, &format!("{backend}/kda-mla-dense-lora"));
        drop(kda_lora);

        let kda_qwen =
            with_qwen_gated_delta_net(hybrid_kda_model(Arc::clone(device), 0, SEED_KDA_QWEN));
        check_all_shapes(&kda_qwen, &format!("{backend}/kda-qwen-dense"));
        drop(kda_qwen);

        let kda_moe = hybrid_kda_model(Arc::clone(device), 4, SEED_KDA_MOE);
        assert!(
            kda_moe
                .layers
                .iter()
                .any(|layer| matches!(layer.mlp, MlpModule::Moe(_))),
            "[{backend}] kda-moe fixture must contain an MoE layer"
        );
        check_all_shapes(&kda_moe, &format!("{backend}/kda-moe"));
        drop(kda_moe);

        let gqa_dense = gqa_dense_model(Arc::clone(device), SEED_GQA_DENSE);
        assert!(
            has_attention(&gqa_dense, AttentionKind::Gqa) && has_dense_layer(&gqa_dense),
            "[{backend}] gqa-dense fixture must contain GQA attention and dense MLPs"
        );
        check_all_shapes(&gqa_dense, &format!("{backend}/gqa-dense"));
        drop(gqa_dense);

        let qwen35 = build(Arc::clone(device), QWEN35_HYBRID_CONFIG, SEED_QWEN35);
        let gated_qk_normed_gqa = qwen35.layers.iter().any(|layer| {
            matches!(&layer.attention, AttentionModule::Gqa(gqa)
                if gqa.attn_output_gate && gqa.q_norm.is_some() && gqa.rotary_dim() < gqa.head_dim)
        });
        let qwen_delta_net = qwen35
            .layers
            .iter()
            .any(|layer| matches!(&layer.attention, AttentionModule::Kda(kda) if kda.is_qwen));
        assert!(
            gated_qk_normed_gqa && qwen_delta_net,
            "[{backend}] qwen3.5 fixture must pair a Qwen Gated DeltaNet layer with a gated, \
             Q/K-normed, partially rotated GQA layer"
        );
        check_all_shapes(&qwen35, &format!("{backend}/qwen3.5-hybrid"));
        drop(qwen35);

        let mut clipped = hybrid_kda_model(Arc::clone(device), 0, SEED_KDA_DENSE);
        clipped.hidden_clip = Some(TIGHT_HIDDEN_CLIP);
        check_parity(
            &clipped,
            &format!("{backend}/kda-dense-clipped/multi-block"),
            Scenario {
                prompt_len: 300,
                chunk_len: 512,
                kv: KvPrecision::F32,
                follow_up: FollowUp::PrefillOnly,
            },
        );
    }
}
