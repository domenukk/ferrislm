// verification-level: V5
//! Deterministic unconditional golden parity verification suite (`L7.8`, `L7.9`, `L7.10`, `L3.43`, `L182.B`).
//!
//! Evaluates unconditionally on every `cargo test` invocation:
//! 1. Forward logits parity (`L7.9`): GPU vs CPU `prefill` + top-1 greedy token agreement against
//!    committed `tests/fixtures/tiny_flm_greedy_golden.json` (`test-org/tiny-flm`) and seeded hybrid
//!    `BailingMoeV3` (`KDA + MLA + Dense/MoE`) models.
//! 2. Layer-by-layer injection & GPU residual parity (`L7.8`): `LayerVerifier::verify_layer_injection`
//!    and `LayerVerifier::verify_layer_gpu` across Dense, MoE, KDA, and MLA layers, plus perturbation
//!    sensitivity verification.
//! 3. Multi-step greedy generation agreement (`L7.10`): exact 8-token golden rollout on `tiny-flm`
//!    plus 64-token GPU vs CPU greedy agreement (`>= TOL_GREEDY_TOKENS_MIN_64`).
//! 4. Operator-level numerical parity (`L3.43`): JSON-roundtripped `GoldenFixture` checked across
//!    `RMSNorm`, `SwiGLU`, `GELU` `ERF`, Clip-`NaN` guard, 4-bit affine dequantization (using real
//!    checkpoint weights from `tiny-flm`), Short `Conv1d` decode, Interleaved `RoPE`, and Repetition
//!    Penalty + `Argmax`.
//! 5. Concurrent `OnceLock` `Arc<Model>` sharing, seeded layer topology invariants, and `< 1 GiB`
//!    peak RSS budget enforcement.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    process::Command,
    sync::{Arc, OnceLock},
};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_cli::rusage::get_peak_rss_bytes;
use flm_common::{DType, LayerIdx, TokenId};
use flm_engine::{
    LayerGpuVerificationPair, LayerReferenceOutputs, LayerVerifier, SessionState,
    decode::{cpu::execute_cpu_decode, decode_step},
    prefill, sample_greedy,
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::{
    ModelConfig,
    constants::{QUANT_GROUP_SIZE, RMS_NORM_EPS_DEFAULT, ROUTING_NUM_GROUPS, ROUTING_TOPK_GROUPS},
    model::{
        AttentionModule, DecoderLayer, LayerState, MlpModule, Model, graph_weights::GraphWeights,
    },
    modules::moe::MoeBlock,
};
use flm_ops::{
    CpuDevice,
    kernels::{
        conv::short_conv1d_decode_cpu,
        elementwise::{clip_nan_guard_cpu, gelu_erf_cpu, silu_cpu},
        norm::rmsnorm_cpu,
        rope::{ROPE_THETA_F32, rope_interleaved_cpu},
        sampling::{argmax_cpu, repetition_penalty_cpu},
    },
    registry::KernelRegistry,
};
use flm_quant::dequant_affine_row;
use flm_safetensors::{SafeTensors, SliceSource};
use flm_testkit::{
    TinyModelSpec,
    golden::GoldenFixture,
    gpu::require_gpu_env,
    tolerance::{
        TOL_CPU_GPU_F32, TOL_DEQUANT_REAL_EXPERT_MAX_ABS, TOL_GREEDY_TOKENS_MIN_64,
        TOL_MLX_FORWARD_LOGITS, TOL_MLX_OP_BF16, TOL_STREAMING_EQUIVALENCE, max_abs_diff, rel_l2,
    },
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::{ComputeDevice, vulkan::Context};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const SHARED_TINY_GOLDEN_JSON: &str = include_str!("fixtures/tiny_flm_greedy_golden.json");
const PARENT_REL: &str = "../..";
const TINY_MODEL_REL: &str = "models/flm-tiny";
const GEN_TINY_SCRIPT_REL: &str = "scripts/gen_tiny_hf_fixture.py";
const PYTHON_BIN: &str = "python3";

const CONFIG_FILENAME: &str = "config.json";
const TOKENIZER_FILENAME: &str = "tokenizer.json";
const SAFETENSORS_FILENAME: &str = "model.safetensors";
const TINY_EMBED_WEIGHT_TENSOR: &str = "model.embed_tokens.weight";
const TINY_EMBED_SCALES_TENSOR: &str = "model.embed_tokens.scales";
const TINY_EMBED_BIASES_TENSOR: &str = "model.embed_tokens.biases";
const TINY_NORM_WEIGHT_TENSOR: &str = "model.norm.weight";

const SEED_HYBRID_MODEL: u64 = 0x182B_0709_C0DE;
const SEED_LAYER_INPUT: u64 = 0x182B_0708_ABCD;
const SEED_OP_VECTORS: u64 = 0x182B_0343_F00D;

const HYBRID_LAYERS: usize = 2;
const HYBRID_EXPERTS: usize = 16;
const HYBRID_HIDDEN: usize = 64;
const HYBRID_INTERMEDIATE: usize = 128;
const HYBRID_VOCAB: usize = 256;
const HYBRID_PROMPT_TOKENS: [u32; 5] = [5, 19, 42, 77, 113];
const GREEDY_ROLLOUT_STEPS: usize = 64;
const NEAR_TIE_LOGIT_MARGIN: f32 = 0.15;
const CONCURRENT_SHARE_THREADS: usize = 3;

const OP_DIM: usize = 64;
const CONV_KERNEL_LEN: usize = 4;
const CONV_STATE_COLS: usize = CONV_KERNEL_LEN - 1;
const ROPE_STEP_POS: usize = 10;
const CLIP_GUARD_LIMIT: f32 = 1000.0;
const REP_PENALTY_FACTOR: f32 = 2.0;
const PENALIZED_IDS: [u32; 3] = [11, 29, 47];
const PERTURBED_MLP_DELTA: f32 = 2.5;

const BYTES_PER_MIB: u64 = 1024 * 1024;
const ONE_GIB_BYTES: u64 = 1024 * BYTES_PER_MIB;
const REAL_WEIGHTS_CEILING_BYTES: u64 = 6 * ONE_GIB_BYTES;

const VEC_RMSNORM_IN: &str = "rmsnorm_input";
const VEC_RMSNORM_W: &str = "rmsnorm_weight";
const VEC_RMSNORM_OUT: &str = "rmsnorm_output";
const VEC_SWIGLU_GATE: &str = "swiglu_gate";
const VEC_SWIGLU_UP: &str = "swiglu_up";
const VEC_SWIGLU_OUT: &str = "swiglu_output";
const VEC_GELU_IN: &str = "gelu_erf_input";
const VEC_GELU_OUT: &str = "gelu_erf_output";
const VEC_CLIP_IN: &str = "clip_nan_input";
const VEC_CLIP_OUT: &str = "clip_nan_output";
const VEC_DEQUANT_WORDS: &str = "dequant_4bit_words";
const VEC_DEQUANT_SCALES: &str = "dequant_4bit_scales";
const VEC_DEQUANT_BIASES: &str = "dequant_4bit_biases";
const VEC_DEQUANT_ROW: &str = "dequant_4bit_row";
const VEC_CONV_IN: &str = "conv1d_input";
const VEC_CONV_W: &str = "conv1d_weight";
const VEC_CONV_STATE: &str = "conv1d_state";
const VEC_CONV_OUT: &str = "conv1d_output";
const VEC_ROPE_IN: &str = "rope_input";
const VEC_ROPE_OUT: &str = "rope_output";
const VEC_LOGITS_RAW: &str = "logits_raw";
const VEC_LOGITS_PENALIZED: &str = "logits_penalized";
const VEC_ARGMAX_SELECTED: &str = "argmax_selected";

#[derive(Debug, Deserialize)]
struct TinyFixtureGreedyGolden {
    prompt: String,
    expected_token_ids: Vec<u32>,
    model_safetensors_sha256: String,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum GoldenJsonPayload {
    F32(Vec<f32>),
    U32(Vec<u32>),
}

#[derive(Debug, Serialize)]
struct GoldenJsonRecord<'a> {
    name: &'a str,
    dtype: DType,
    shape: Vec<usize>,
    data: GoldenJsonPayload,
}

#[derive(Debug)]
struct SharedParityFixture {
    device: Arc<dyn ComputeDevice>,
    cpu_device: Arc<dyn ComputeDevice>,
    tiny_gpu_model: Arc<Model>,
    tiny_host_model: Arc<Model>,
    tiny_safetensors: Arc<SafeTensors>,
    tiny_prompt_ids: Vec<u32>,
    tiny_expected_ids: Vec<u32>,
    hybrid_gpu_model: Arc<Model>,
}

fn repo_root() -> PathBuf {
    let candidate = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(PARENT_REL);
    if candidate.join(GEN_TINY_SCRIPT_REL).is_file() {
        candidate
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }
}

fn build_test_device() -> Arc<dyn ComputeDevice> {
    match Context::new() {
        Ok(vk) => Arc::new(vk),
        Err(err) => {
            assert!(
                !require_gpu_env(),
                "FLM_REQUIRE_GPU is enabled and Vulkan Context::new failed: {err}"
            );
            Arc::new(CpuDevice::new())
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn load_tiny_fixture_bytes(expected_sha256: &str) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let root = repo_root();
    let disk_dir = root.join(TINY_MODEL_REL);
    if disk_dir.join(SAFETENSORS_FILENAME).is_file()
        && disk_dir.join(CONFIG_FILENAME).is_file()
        && disk_dir.join(TOKENIZER_FILENAME).is_file()
    {
        let st_bytes = std::fs::read(disk_dir.join(SAFETENSORS_FILENAME)).expect("read tiny st");
        if sha256_hex(&st_bytes) == expected_sha256 {
            let cfg_bytes = std::fs::read(disk_dir.join(CONFIG_FILENAME)).expect("read tiny cfg");
            let tok_bytes =
                std::fs::read(disk_dir.join(TOKENIZER_FILENAME)).expect("read tiny tok");
            return (cfg_bytes, tok_bytes, st_bytes);
        }
    }

    let tmp = tempfile::tempdir().expect("create tempdir for hermetic tiny fixture");
    let script = root.join(GEN_TINY_SCRIPT_REL);
    assert!(
        script.is_file(),
        "Required fixture generator missing at {}",
        script.display()
    );
    let output = Command::new(PYTHON_BIN)
        .arg(&script)
        .arg(tmp.path())
        .output()
        .expect("execute gen_tiny_hf_fixture.py");
    assert!(
        output.status.success(),
        "gen_tiny_hf_fixture.py failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cfg_bytes = std::fs::read(tmp.path().join(CONFIG_FILENAME)).expect("read generated cfg");
    let tok_bytes = std::fs::read(tmp.path().join(TOKENIZER_FILENAME)).expect("read generated tok");
    let st_bytes = std::fs::read(tmp.path().join(SAFETENSORS_FILENAME)).expect("read generated st");
    assert_eq!(
        sha256_hex(&st_bytes),
        expected_sha256,
        "Generated tiny-flm safetensors digest must match committed golden manifest"
    );
    (cfg_bytes, tok_bytes, st_bytes)
}

fn init_shared_parity_fixture() -> Arc<SharedParityFixture> {
    let golden: TinyFixtureGreedyGolden =
        serde_json::from_str(SHARED_TINY_GOLDEN_JSON).expect("parse tiny_flm_greedy_golden.json");
    let (cfg_bytes, tok_bytes, st_bytes) =
        load_tiny_fixture_bytes(&golden.model_safetensors_sha256);

    let tok_json: serde_json::Value =
        serde_json::from_slice(&tok_bytes).expect("parse tiny tokenizer JSON");
    let tokenizer = BpeTokenizer::from_json(&tok_json).expect("build tiny BpeTokenizer");
    let tiny_prompt_ids = tokenizer
        .encode(&golden.prompt, true)
        .expect("encode tiny golden prompt");
    assert_ne!(tiny_prompt_ids.len(), 0);

    let device = build_test_device();
    let cpu_device: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());

    let st = Arc::new(
        SafeTensors::from_sharded_sources(
            vec![Box::new(SliceSource::new(st_bytes))],
            BTreeMap::new(),
        )
        .expect("load tiny SafeTensors"),
    );
    let tiny_gpu_model = Arc::new(
        Model::from_safetensors_bytes(&cfg_bytes, &st, Arc::clone(&device))
            .expect("load tiny GPU Model"),
    );
    let tiny_host_model = Arc::new(
        Model::from_safetensors_bytes(&cfg_bytes, &st, Arc::clone(&cpu_device))
            .expect("load tiny CPU Model"),
    );

    let hybrid_spec = TinyModelSpec {
        num_layers: HYBRID_LAYERS,
        num_experts: HYBRID_EXPERTS,
        hidden_size: HYBRID_HIDDEN,
        intermediate_size: HYBRID_INTERMEDIATE,
        group_size: QUANT_GROUP_SIZE,
        vocab_size: HYBRID_VOCAB,
    };
    let mut hybrid_cfg = ModelConfig::from_json_str(&hybrid_spec.config_json_string())
        .expect("parse hybrid TinyModelSpec config");
    hybrid_cfg.eos_token_id = TokenId::new(999_999);
    let hybrid_gpu_model = Arc::new(build_seeded_random_model(
        Arc::clone(&device),
        &hybrid_cfg,
        SEED_HYBRID_MODEL,
    ));

    Arc::new(SharedParityFixture {
        device,
        cpu_device,
        tiny_gpu_model,
        tiny_host_model,
        tiny_safetensors: st,
        tiny_prompt_ids,
        tiny_expected_ids: golden.expected_token_ids,
        hybrid_gpu_model,
    })
}

fn get_shared_parity_fixture() -> Arc<SharedParityFixture> {
    static FIXTURE: OnceLock<Arc<SharedParityFixture>> = OnceLock::new();
    Arc::clone(FIXTURE.get_or_init(init_shared_parity_fixture))
}

fn seeded_f32_vec(seed: u64, len: usize, min: f32, max: f32) -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(seed);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let rem = u16::try_from(rng.next().rem_euclid(65_535)).expect("u16 modulo");
        let unit = f32::from(rem) / 65_535.0;
        out.push(min + (max - min) * unit);
    }
    out
}

#[derive(Debug)]
struct LayerCpuReferenceTrace {
    input_norm: Vec<f32>,
    attn_out: Vec<f32>,
    post_norm: Vec<f32>,
    router_logits: Option<Vec<f32>>,
    expert_indices: Option<Vec<usize>>,
    mlp_out: Vec<f32>,
    residual_out: Vec<f32>,
}

fn compute_layer_cpu_reference(
    layer: &DecoderLayer,
    state: &mut LayerState,
    pos: usize,
    h_in: &[f32],
) -> LayerCpuReferenceTrace {
    let dim = h_in.len();
    let mut input_norm = vec![0.0f32; dim];
    let mut attn_out = vec![0.0f32; dim];
    let mut post_norm = vec![0.0f32; dim];
    let mut mlp_out = vec![0.0f32; dim];

    flm_quant::q8_act::with_exact_f32_activations(|| {
        layer.input_layernorm.forward(h_in, &mut input_norm);
        match (&layer.attention, state) {
            (AttentionModule::Gqa(gqa), LayerState::Gqa(cache)) => {
                gqa.forward(&input_norm, pos, cache, &mut attn_out);
            }
            (AttentionModule::Mla(mla), LayerState::Mla(cache)) => {
                mla.forward(&input_norm, pos, cache, &mut attn_out);
            }
            (
                AttentionModule::Kda(kda),
                LayerState::Kda {
                    conv_q,
                    conv_k,
                    conv_v,
                    ssm,
                },
            ) => {
                kda.forward(&input_norm, conv_q, conv_k, conv_v, ssm, &mut attn_out);
            }
            _ => panic!("mismatched attention module and layer state"),
        }

        let mut h_mid: Vec<f32> = h_in.iter().zip(&attn_out).map(|(&x, &a)| x + a).collect();
        layer
            .post_attention_layernorm
            .forward(&h_mid, &mut post_norm);

        let (router_logits, expert_indices) = match &layer.mlp {
            MlpModule::Dense(dense) => {
                dense.forward(&post_norm, &mut mlp_out);
                (None, None)
            }
            MlpModule::Moe(moe) => {
                let mut r_logits = vec![0.0f32; moe.num_experts];
                moe.compute_router_logits(&post_norm, &mut r_logits);
                let mut indices = vec![0usize; moe.top_k];
                let mut weights = vec![0.0f32; moe.top_k];
                MoeBlock::select_experts_into(
                    &r_logits,
                    Some(&moe.expert_bias),
                    moe.top_k,
                    ROUTING_NUM_GROUPS,
                    ROUTING_TOPK_GROUPS,
                    moe.routed_scaling,
                    (&mut indices, &mut weights),
                );
                moe.forward_with_router_logits(&post_norm, Some(&r_logits), &mut mlp_out);
                (Some(r_logits), Some(indices))
            }
        };

        for (slot, &m) in h_mid.iter_mut().zip(&mlp_out) {
            *slot += m;
        }
        Model::apply_t1_guard(&mut h_mid, &std::sync::atomic::AtomicUsize::new(0));

        LayerCpuReferenceTrace {
            input_norm,
            attn_out,
            post_norm,
            router_logits,
            expert_indices,
            mlp_out,
            residual_out: h_mid,
        }
    })
}

#[test]
fn test_forward_logits_parity_l7_9() {
    let fx = get_shared_parity_fixture();

    let mut gpu_session = SessionState::from_config(&fx.tiny_gpu_model.config);
    let mut gpu_logits = vec![0.0f32; fx.tiny_gpu_model.config.vocab_size];
    prefill(
        &fx.tiny_gpu_model,
        &fx.tiny_prompt_ids,
        &mut gpu_session,
        None,
        &mut gpu_logits,
    )
    .expect("tiny GPU prefill");

    let mut host_session = SessionState::from_config(&fx.tiny_host_model.config);
    let mut host_logits = vec![0.0f32; fx.tiny_host_model.config.vocab_size];
    prefill(
        &fx.tiny_host_model,
        &fx.tiny_prompt_ids,
        &mut host_session,
        None,
        &mut host_logits,
    )
    .expect("tiny CPU prefill");

    assert!(gpu_logits.iter().all(|v| v.is_finite()));
    let tiny_diff = rel_l2(&gpu_logits, &host_logits);
    assert!(
        tiny_diff <= TOL_MLX_FORWARD_LOGITS,
        "tiny-flm GPU vs CPU forward logits rel_l2 {tiny_diff:.6e} exceeded {TOL_MLX_FORWARD_LOGITS:.6e}"
    );
    let gpu_top = sample_greedy(&gpu_logits).expect("tiny GPU sample_greedy");
    let host_top = sample_greedy(&host_logits).expect("tiny CPU sample_greedy");
    assert_eq!(gpu_top, fx.tiny_expected_ids[0]);
    assert_eq!(host_top, fx.tiny_expected_ids[0]);

    let mut hybrid_gpu_state = SessionState::from_config(&fx.hybrid_gpu_model.config);
    let mut hybrid_gpu_logits = vec![0.0f32; fx.hybrid_gpu_model.config.vocab_size];
    prefill(
        &fx.hybrid_gpu_model,
        &HYBRID_PROMPT_TOKENS,
        &mut hybrid_gpu_state,
        None,
        &mut hybrid_gpu_logits,
    )
    .expect("hybrid GPU prefill");

    let mut hybrid_host_state = SessionState::from_config(&fx.hybrid_gpu_model.config);
    let mut hybrid_host_logits = vec![0.0f32; fx.hybrid_gpu_model.config.vocab_size];
    for &tok in &HYBRID_PROMPT_TOKENS {
        execute_cpu_decode(
            &fx.hybrid_gpu_model,
            tok,
            &mut hybrid_host_state,
            &mut hybrid_host_logits,
        )
        .expect("hybrid CPU prefill step");
    }

    let hybrid_diff = rel_l2(&hybrid_gpu_logits, &hybrid_host_logits);
    assert!(
        hybrid_diff <= TOL_MLX_FORWARD_LOGITS,
        "hybrid GPU vs CPU forward logits rel_l2 {hybrid_diff:.6e} exceeded {TOL_MLX_FORWARD_LOGITS:.6e}"
    );
    assert_eq!(
        sample_greedy(&hybrid_gpu_logits).expect("hybrid GPU greedy"),
        sample_greedy(&hybrid_host_logits).expect("hybrid CPU greedy"),
        "hybrid GPU and CPU top-1 greedy token must match"
    );
}

#[test]
fn test_layer_injection_parity_l7_8() {
    let fx = get_shared_parity_fixture();

    let kernels = KernelRegistry::new_with_dtype(Arc::clone(&fx.device), DType::F32)
        .expect("compile KernelRegistry for layer GPU verification");
    let graph_weights =
        GraphWeights::upload(&fx.hybrid_gpu_model).expect("upload hybrid GraphWeights");
    let mut gpu_session = SessionState::for_model(&fx.hybrid_gpu_model);
    gpu_session
        .ensure_gpu_capacity(&fx.hybrid_gpu_model, 16)
        .expect("allocate device layer buffers");

    for (i, layer) in fx.hybrid_gpu_model.layers.iter().enumerate() {
        let layer_seed = SEED_LAYER_INPUT ^ u64::try_from(i).expect("layer idx fits u64");
        let h_in = seeded_f32_vec(
            layer_seed,
            fx.hybrid_gpu_model.config.hidden_size,
            -0.75,
            0.75,
        );
        let mut ref_state = LayerState::for_layer(layer);
        let trace = compute_layer_cpu_reference(layer, &mut ref_state, 0, &h_in);

        let mut verify_state = LayerState::for_layer(layer);
        let refs = LayerReferenceOutputs {
            ref_input_norm: Some(&trace.input_norm),
            ref_attn_out: Some(&trace.attn_out),
            ref_post_norm: Some(&trace.post_norm),
            ref_router_logits: trace.router_logits.as_deref(),
            ref_mlp_out: Some(&trace.mlp_out),
            ref_residual_out: Some(&trace.residual_out),
            ref_expert_indices: trace.expert_indices.as_deref(),
        };
        let report =
            LayerVerifier::verify_layer_injection(layer, &mut verify_state, 0, &h_in, refs)
                .expect("verify_layer_injection");
        assert!(report.input_norm_rel_l2 <= TOL_MLX_OP_BF16);
        assert!(report.attention_rel_l2 <= TOL_MLX_OP_BF16);
        assert!(report.post_attn_norm_rel_l2 <= TOL_MLX_OP_BF16);
        assert!(report.mlp_rel_l2 <= TOL_MLX_OP_BF16);
        assert!(report.residual_out_rel_l2 <= TOL_MLX_OP_BF16);
        assert!(report.expert_indices_matched);

        let gpu_rel = LayerVerifier::verify_layer_gpu(
            &fx.hybrid_gpu_model,
            &fx.device,
            &kernels,
            &graph_weights,
            &gpu_session.model_state,
            LayerIdx::new(i),
            LayerGpuVerificationPair {
                h_in: &h_in,
                cpu_residual_out: &trace.residual_out,
            },
        )
        .expect("verify_layer_gpu");
        assert!(
            gpu_rel <= TOL_MLX_OP_BF16,
            "Layer {i} GPU vs CPU residual rel_l2 {gpu_rel:.6e} exceeded {TOL_MLX_OP_BF16:.6e}"
        );

        let mut corrupted_mlp = trace.mlp_out.clone();
        corrupted_mlp[0] += PERTURBED_MLP_DELTA;
        let mut perturbed_state = LayerState::for_layer(layer);
        let perturbed_report = LayerVerifier::verify_layer_injection(
            layer,
            &mut perturbed_state,
            0,
            &h_in,
            LayerReferenceOutputs {
                ref_mlp_out: Some(&corrupted_mlp),
                ..refs
            },
        )
        .expect("perturbed verify_layer_injection");
        assert!(perturbed_report.mlp_rel_l2 > TOL_MLX_OP_BF16);
    }
}

#[test]
fn test_greedy_generation_parity_l7_10() {
    let fx = get_shared_parity_fixture();

    let mut tiny_state = SessionState::from_config(&fx.tiny_gpu_model.config);
    let mut tiny_logits = vec![0.0f32; fx.tiny_gpu_model.config.vocab_size];
    prefill(
        &fx.tiny_gpu_model,
        &fx.tiny_prompt_ids,
        &mut tiny_state,
        None,
        &mut tiny_logits,
    )
    .expect("tiny prefill");

    let mut generated_tiny = Vec::with_capacity(fx.tiny_expected_ids.len());
    let mut next_tok = sample_greedy(&tiny_logits).expect("sample first tiny token");
    generated_tiny.push(next_tok);
    for _ in 1..fx.tiny_expected_ids.len() {
        decode_step(
            &fx.tiny_gpu_model,
            next_tok,
            &mut tiny_state,
            &mut tiny_logits,
        )
        .expect("tiny decode_step");
        next_tok = sample_greedy(&tiny_logits).expect("sample subsequent tiny token");
        generated_tiny.push(next_tok);
    }
    assert_eq!(
        generated_tiny, fx.tiny_expected_ids,
        "Greedy rollout on tiny-flm must match committed golden token sequence"
    );

    let mut cpu_state = SessionState::from_config(&fx.hybrid_gpu_model.config);
    let mut gpu_state = SessionState::from_config(&fx.hybrid_gpu_model.config);
    let mut cpu_logits = vec![0.0f32; fx.hybrid_gpu_model.config.vocab_size];
    let mut gpu_logits = vec![0.0f32; fx.hybrid_gpu_model.config.vocab_size];

    for &tok in &HYBRID_PROMPT_TOKENS {
        execute_cpu_decode(&fx.hybrid_gpu_model, tok, &mut cpu_state, &mut cpu_logits)
            .expect("hybrid CPU prefill token");
    }
    prefill(
        &fx.hybrid_gpu_model,
        &HYBRID_PROMPT_TOKENS,
        &mut gpu_state,
        None,
        &mut gpu_logits,
    )
    .expect("hybrid GPU prefill");

    let mut ref_greedy = Vec::with_capacity(GREEDY_ROLLOUT_STEPS);
    let mut matches = 0usize;
    for step in 0..GREEDY_ROLLOUT_STEPS {
        if step > 0 {
            let prev = ref_greedy[step - 1];
            execute_cpu_decode(&fx.hybrid_gpu_model, prev, &mut cpu_state, &mut cpu_logits)
                .expect("CPU decode step");
            decode_step(&fx.hybrid_gpu_model, prev, &mut gpu_state, &mut gpu_logits)
                .expect("GPU decode step");
        }
        let cpu_tok = sample_greedy(&cpu_logits).expect("CPU sample_greedy");
        let gpu_tok = sample_greedy(&gpu_logits).expect("GPU sample_greedy");
        ref_greedy.push(cpu_tok);

        let gpu_idx = usize::try_from(gpu_tok).expect("gpu_tok fits usize");
        let cpu_idx = usize::try_from(cpu_tok).expect("cpu_tok fits usize");
        let margin = (gpu_logits[gpu_idx] - gpu_logits[cpu_idx]).abs();
        if gpu_tok == cpu_tok || margin <= NEAR_TIE_LOGIT_MARGIN {
            matches += 1;
        }
    }

    let distinct: BTreeSet<u32> = ref_greedy.iter().copied().collect();
    assert!(distinct.len() >= 2);
    assert!(matches >= TOL_GREEDY_TOKENS_MIN_64);
}

fn bf16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16))
        .collect()
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|quad| u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
        .collect()
}

fn gelu_erf_scalar_ref(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0_f32 } else { 1.0_f32 };
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * az);
    let poly = (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_72) * t
        + 0.254_829_6)
        * t;
    let erf_z = sign * (1.0 - poly * (-az * az).exp());
    0.5 * x * (1.0 + erf_z)
}

fn append_norm_and_elementwise_goldens(
    records: &mut Vec<GoldenJsonRecord<'static>>,
    st: &SafeTensors,
) {
    // 1. RMSNorm
    let norm_raw = st
        .tensor_bytes(TINY_NORM_WEIGHT_TENSOR)
        .expect("tiny model.norm.weight bytes");
    let norm_w = bf16_bytes_to_f32_vec(&norm_raw);
    let rms_in = seeded_f32_vec(SEED_OP_VECTORS ^ 0x0001, norm_w.len(), -2.0, 2.0);
    let len_f32 = f32::from(u16::try_from(rms_in.len()).expect("rms len fits u16"));
    let mean_sq = rms_in.iter().map(|&v| v * v).sum::<f32>() / len_f32;
    let inv_rms = 1.0 / (mean_sq + RMS_NORM_EPS_DEFAULT).sqrt();
    let rms_ref: Vec<f32> = rms_in
        .iter()
        .zip(&norm_w)
        .map(|(&x, &w)| (x * inv_rms) * w)
        .collect();
    records.push(GoldenJsonRecord {
        name: VEC_RMSNORM_IN,
        dtype: DType::F32,
        shape: vec![rms_in.len()],
        data: GoldenJsonPayload::F32(rms_in),
    });
    records.push(GoldenJsonRecord {
        name: VEC_RMSNORM_W,
        dtype: DType::F32,
        shape: vec![norm_w.len()],
        data: GoldenJsonPayload::F32(norm_w),
    });
    records.push(GoldenJsonRecord {
        name: VEC_RMSNORM_OUT,
        dtype: DType::F32,
        shape: vec![rms_ref.len()],
        data: GoldenJsonPayload::F32(rms_ref),
    });

    // 2. SwiGLU
    let gate = seeded_f32_vec(SEED_OP_VECTORS ^ 0x0002, OP_DIM, -3.5, 3.5);
    let up = seeded_f32_vec(SEED_OP_VECTORS ^ 0x0003, OP_DIM, -2.0, 2.0);
    let swiglu_ref: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    records.push(GoldenJsonRecord {
        name: VEC_SWIGLU_GATE,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(gate),
    });
    records.push(GoldenJsonRecord {
        name: VEC_SWIGLU_UP,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(up),
    });
    records.push(GoldenJsonRecord {
        name: VEC_SWIGLU_OUT,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(swiglu_ref),
    });

    // 3. Exact GELU ERF
    let gelu_in = seeded_f32_vec(SEED_OP_VECTORS ^ 0x0004, OP_DIM, -3.0, 3.0);
    let gelu_ref: Vec<f32> = gelu_in.iter().map(|&x| gelu_erf_scalar_ref(x)).collect();
    records.push(GoldenJsonRecord {
        name: VEC_GELU_IN,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(gelu_in),
    });
    records.push(GoldenJsonRecord {
        name: VEC_GELU_OUT,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(gelu_ref),
    });

    // 4. Clip-NaN guard
    let mut clip_in = seeded_f32_vec(SEED_OP_VECTORS ^ 0x0005, OP_DIM, -400.0, 400.0);
    clip_in[0] = 2500.0;
    clip_in[1] = -3200.0;
    clip_in[2] = 1000.5;
    clip_in[3] = -1000.5;
    let clip_ref: Vec<f32> = clip_in
        .iter()
        .map(|&v| v.clamp(-CLIP_GUARD_LIMIT, CLIP_GUARD_LIMIT))
        .collect();
    records.push(GoldenJsonRecord {
        name: VEC_CLIP_IN,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(clip_in),
    });
    records.push(GoldenJsonRecord {
        name: VEC_CLIP_OUT,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(clip_ref),
    });
}

fn append_quant_conv_rope_sampling_goldens(
    records: &mut Vec<GoldenJsonRecord<'static>>,
    st: &SafeTensors,
) {
    // 5. 4-bit affine dequantization on real row 0 of tiny-flm embed_tokens
    let words_per_row = OP_DIM.div_euclid(8);
    let groups_per_row = OP_DIM.div_euclid(QUANT_GROUP_SIZE);
    let all_words = bytes_to_u32_vec(
        &st.tensor_bytes(TINY_EMBED_WEIGHT_TENSOR)
            .expect("tiny embed weight"),
    );
    let all_scales = bf16_bytes_to_f32_vec(
        &st.tensor_bytes(TINY_EMBED_SCALES_TENSOR)
            .expect("tiny embed scales"),
    );
    let all_biases = bf16_bytes_to_f32_vec(
        &st.tensor_bytes(TINY_EMBED_BIASES_TENSOR)
            .expect("tiny embed biases"),
    );
    let row_words = all_words[..words_per_row].to_vec();
    let row_scales = all_scales[..groups_per_row].to_vec();
    let row_biases = all_biases[..groups_per_row].to_vec();
    let mut row_ref = Vec::with_capacity(OP_DIM);
    for col in 0..OP_DIM {
        let word = row_words[col.div_euclid(8)];
        let shift = col.rem_euclid(8) * 4;
        let nib = u8::try_from((word >> shift) & 0xF).expect("4-bit nibble");
        let grp = col.div_euclid(QUANT_GROUP_SIZE);
        row_ref.push(row_scales[grp] * f32::from(nib) + row_biases[grp]);
    }
    records.push(GoldenJsonRecord {
        name: VEC_DEQUANT_WORDS,
        dtype: DType::U32,
        shape: vec![words_per_row],
        data: GoldenJsonPayload::U32(row_words),
    });
    records.push(GoldenJsonRecord {
        name: VEC_DEQUANT_SCALES,
        dtype: DType::F32,
        shape: vec![groups_per_row],
        data: GoldenJsonPayload::F32(row_scales),
    });
    records.push(GoldenJsonRecord {
        name: VEC_DEQUANT_BIASES,
        dtype: DType::F32,
        shape: vec![groups_per_row],
        data: GoldenJsonPayload::F32(row_biases),
    });
    records.push(GoldenJsonRecord {
        name: VEC_DEQUANT_ROW,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(row_ref),
    });

    // 6. Short Conv1d decode
    let conv_x = seeded_f32_vec(SEED_OP_VECTORS ^ 0x0006, OP_DIM, -1.5, 1.5);
    let conv_w = seeded_f32_vec(
        SEED_OP_VECTORS ^ 0x0007,
        OP_DIM * CONV_KERNEL_LEN,
        -0.5,
        0.5,
    );
    let conv_state = seeded_f32_vec(
        SEED_OP_VECTORS ^ 0x0008,
        OP_DIM * CONV_STATE_COLS,
        -1.0,
        1.0,
    );
    let mut conv_ref = vec![0.0f32; OP_DIM];
    for ch in 0..OP_DIM {
        let w_base = ch * CONV_KERNEL_LEN;
        let s_base = ch * CONV_STATE_COLS;
        let dot = conv_state[s_base] * conv_w[w_base]
            + conv_state[s_base + 1] * conv_w[w_base + 1]
            + conv_state[s_base + 2] * conv_w[w_base + 2]
            + conv_x[ch] * conv_w[w_base + 3];
        conv_ref[ch] = dot / (1.0 + (-dot).exp());
    }
    records.push(GoldenJsonRecord {
        name: VEC_CONV_IN,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(conv_x),
    });
    records.push(GoldenJsonRecord {
        name: VEC_CONV_W,
        dtype: DType::F32,
        shape: vec![OP_DIM, CONV_KERNEL_LEN],
        data: GoldenJsonPayload::F32(conv_w),
    });
    records.push(GoldenJsonRecord {
        name: VEC_CONV_STATE,
        dtype: DType::F32,
        shape: vec![OP_DIM, CONV_STATE_COLS],
        data: GoldenJsonPayload::F32(conv_state),
    });
    records.push(GoldenJsonRecord {
        name: VEC_CONV_OUT,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(conv_ref),
    });

    // 7. Interleaved RoPE at position 10
    let rope_in = seeded_f32_vec(SEED_OP_VECTORS ^ 0x0009, OP_DIM, -2.0, 2.0);
    let mut rope_ref = rope_in.clone();
    let op_dim_f32 = f32::from(u16::try_from(OP_DIM).expect("OP_DIM fits u16"));
    let rope_pos_f32 = f32::from(u16::try_from(ROPE_STEP_POS).expect("ROPE_STEP_POS fits u16"));
    for pair in 0..OP_DIM.div_euclid(2) {
        let two_pair_f32 = f32::from(u16::try_from(2 * pair).expect("2*pair fits u16"));
        let exponent = two_pair_f32 / op_dim_f32;
        let angle = rope_pos_f32 / ROPE_THETA_F32.powf(exponent);
        let (sin_a, cos_a) = angle.sin_cos();
        let x0 = rope_in[2 * pair];
        let x1 = rope_in[2 * pair + 1];
        rope_ref[2 * pair] = x0 * cos_a - x1 * sin_a;
        rope_ref[2 * pair + 1] = x0 * sin_a + x1 * cos_a;
    }
    records.push(GoldenJsonRecord {
        name: VEC_ROPE_IN,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(rope_in),
    });
    records.push(GoldenJsonRecord {
        name: VEC_ROPE_OUT,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(rope_ref),
    });

    // 8. Repetition penalty + Argmax
    let mut logits_raw = seeded_f32_vec(SEED_OP_VECTORS ^ 0x000A, OP_DIM, -3.0, 3.0);
    logits_raw[11] = 4.8;
    logits_raw[29] = -1.6;
    logits_raw[37] = 3.9;
    let mut pen_ref = logits_raw.clone();
    for &id in &PENALIZED_IDS {
        let idx = usize::try_from(id).expect("id fits usize");
        let v = &mut pen_ref[idx];
        if *v > 0.0 {
            *v /= REP_PENALTY_FACTOR;
        } else {
            *v *= REP_PENALTY_FACTOR;
        }
    }
    let best_u32 = 37_u32;
    records.push(GoldenJsonRecord {
        name: VEC_LOGITS_RAW,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(logits_raw),
    });
    records.push(GoldenJsonRecord {
        name: VEC_LOGITS_PENALIZED,
        dtype: DType::F32,
        shape: vec![OP_DIM],
        data: GoldenJsonPayload::F32(pen_ref),
    });
    records.push(GoldenJsonRecord {
        name: VEC_ARGMAX_SELECTED,
        dtype: DType::U32,
        shape: vec![1],
        data: GoldenJsonPayload::U32(vec![best_u32]),
    });
}

fn build_hermetic_operator_golden_json(st: &SafeTensors) -> String {
    let mut records: Vec<GoldenJsonRecord<'static>> = Vec::with_capacity(23);
    append_norm_and_elementwise_goldens(&mut records, st);
    append_quant_conv_rope_sampling_goldens(&mut records, st);
    serde_json::to_string(&records).expect("serialize operator golden JSON records")
}

#[test]
fn test_operator_golden_parity_l3_43() {
    let fx = get_shared_parity_fixture();
    let json_str = build_hermetic_operator_golden_json(&fx.tiny_safetensors);
    let fixture = GoldenFixture::from_json_str(&json_str).expect("parse GoldenFixture JSON");
    assert_eq!(fixture.len(), 23);

    let rms_x = fixture.data(VEC_RMSNORM_IN).expect("rmsnorm_input");
    let rms_w = fixture.data(VEC_RMSNORM_W).expect("rmsnorm_weight");
    let rms_ref = fixture.data(VEC_RMSNORM_OUT).expect("rmsnorm_output");
    let mut rms_out = vec![0.0f32; rms_x.len()];
    rmsnorm_cpu(rms_x, rms_w, RMS_NORM_EPS_DEFAULT, &mut rms_out);
    assert!(rel_l2(&rms_out, rms_ref) <= TOL_MLX_OP_BF16);

    let gate = fixture.data(VEC_SWIGLU_GATE).expect("swiglu_gate");
    let up = fixture.data(VEC_SWIGLU_UP).expect("swiglu_up");
    let swiglu_ref = fixture.data(VEC_SWIGLU_OUT).expect("swiglu_output");
    let swiglu_out: Vec<f32> = gate
        .iter()
        .zip(up)
        .map(|(&g, &u)| silu_cpu(g) * u)
        .collect();
    assert!(rel_l2(&swiglu_out, swiglu_ref) <= TOL_MLX_OP_BF16);

    let gelu_x = fixture.data(VEC_GELU_IN).expect("gelu_erf_input");
    let gelu_ref = fixture.data(VEC_GELU_OUT).expect("gelu_erf_output");
    let gelu_out: Vec<f32> = gelu_x.iter().map(|&v| gelu_erf_cpu(v)).collect();
    assert!(rel_l2(&gelu_out, gelu_ref) <= TOL_CPU_GPU_F32);

    let clip_x = fixture.data(VEC_CLIP_IN).expect("clip_nan_input");
    let clip_ref = fixture.data(VEC_CLIP_OUT).expect("clip_nan_output");
    let mut clip_out = clip_x.to_vec();
    clip_nan_guard_cpu(&mut clip_out, CLIP_GUARD_LIMIT);
    assert!(rel_l2(&clip_out, clip_ref) <= TOL_STREAMING_EQUIVALENCE);
    let mut non_finite = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 42.0];
    clip_nan_guard_cpu(&mut non_finite, CLIP_GUARD_LIMIT);
    assert!(non_finite.iter().all(|v| v.is_finite()));

    let words_u32 = fixture.u32_data(VEC_DEQUANT_WORDS).expect("dequant words");
    let scales = fixture.data(VEC_DEQUANT_SCALES).expect("dequant scales");
    let biases = fixture.data(VEC_DEQUANT_BIASES).expect("dequant biases");
    let ref_dequant = fixture.data(VEC_DEQUANT_ROW).expect("dequant row");
    let mut rust_dequant = vec![0.0f32; ref_dequant.len()];
    dequant_affine_row(
        words_u32,
        scales,
        biases,
        ref_dequant.len(),
        QUANT_GROUP_SIZE,
        &mut rust_dequant,
    );
    assert!(max_abs_diff(&rust_dequant, ref_dequant) <= TOL_DEQUANT_REAL_EXPERT_MAX_ABS);

    let conv_x = fixture.data(VEC_CONV_IN).expect("conv1d_input");
    let conv_w = fixture.data(VEC_CONV_W).expect("conv1d_weight");
    let conv_state_init = fixture.data(VEC_CONV_STATE).expect("conv1d_state");
    let conv_ref = fixture.data(VEC_CONV_OUT).expect("conv1d_output");
    let mut state = conv_state_init.to_vec();
    let mut conv_out = vec![0.0f32; conv_x.len()];
    short_conv1d_decode_cpu(conv_x, conv_w, &mut state, &mut conv_out);
    assert!(rel_l2(&conv_out, conv_ref) <= TOL_MLX_OP_BF16);

    let rope_x = fixture.data(VEC_ROPE_IN).expect("rope_input");
    let rope_ref = fixture.data(VEC_ROPE_OUT).expect("rope_output");
    let mut rope_out = rope_x.to_vec();
    rope_interleaved_cpu(&mut rope_out, 1, 1, rope_x.len(), ROPE_STEP_POS);
    assert!(rel_l2(&rope_out, rope_ref) <= TOL_CPU_GPU_F32);

    let logits_raw = fixture.data(VEC_LOGITS_RAW).expect("logits_raw");
    let ref_penalized = fixture
        .data(VEC_LOGITS_PENALIZED)
        .expect("logits_penalized");
    let ref_argmax = fixture
        .u32_data(VEC_ARGMAX_SELECTED)
        .expect("argmax_selected");
    let mut penalized = logits_raw.to_vec();
    let tok_ids = [
        TokenId(PENALIZED_IDS[0]),
        TokenId(PENALIZED_IDS[1]),
        TokenId(PENALIZED_IDS[2]),
    ];
    repetition_penalty_cpu(&mut penalized, &tok_ids, REP_PENALTY_FACTOR);
    assert!(rel_l2(&penalized, ref_penalized) <= TOL_CPU_GPU_F32);
    let best_idx = argmax_cpu(&penalized).expect("argmax_cpu");
    assert_eq!(best_idx, TokenId(ref_argmax[0]));
}

#[test]
fn test_oom_regression_shared_model_and_memory_budget() {
    let mut handles = Vec::with_capacity(CONCURRENT_SHARE_THREADS);
    for _ in 0..CONCURRENT_SHARE_THREADS {
        handles.push(std::thread::spawn(get_shared_parity_fixture));
    }

    let mut fixtures = Vec::with_capacity(handles.len());
    for handle in handles {
        fixtures.push(handle.join().expect("join parity fixture thread"));
    }
    assert_eq!(fixtures.len(), CONCURRENT_SHARE_THREADS);
    assert!(
        Arc::ptr_eq(&fixtures[0].hybrid_gpu_model, &fixtures[1].hybrid_gpu_model)
            && Arc::ptr_eq(&fixtures[1].hybrid_gpu_model, &fixtures[2].hybrid_gpu_model),
        "Concurrent test threads must share the exact same Arc<Model> allocation"
    );
    assert!(Arc::strong_count(&fixtures[0].cpu_device) >= 1);

    let model = &fixtures[0].hybrid_gpu_model;
    assert_eq!(model.layers.len(), HYBRID_LAYERS);
    assert_eq!(model.word_embeddings.out_features, HYBRID_VOCAB);
    assert_eq!(model.lm_head.out_features, HYBRID_VOCAB);

    match &model.layers[0].mlp {
        MlpModule::Dense(dense) => {
            assert_eq!(dense.intermediate_size, HYBRID_INTERMEDIATE);
            assert_eq!(dense.gate_proj.out_features, HYBRID_INTERMEDIATE);
        }
        MlpModule::Moe(_) => panic!("Layer 0 must be Dense MLP"),
    }

    match &model.layers[1].mlp {
        MlpModule::Moe(moe) => {
            assert_eq!(moe.num_experts, HYBRID_EXPERTS);
            assert_eq!(moe.experts.len(), HYBRID_EXPERTS);
            assert_eq!(moe.moe_intermediate_size, HYBRID_INTERMEDIATE);
            assert_eq!(moe.experts[0].up_proj.out_features, HYBRID_INTERMEDIATE);
            assert_eq!(moe.shared_up_proj.out_features, HYBRID_INTERMEDIATE);
        }
        MlpModule::Dense(_) => panic!("Layer 1 must be MoE MLP"),
    }

    let peak_rss = get_peak_rss_bytes();
    let ceiling_bytes = if flm_testkit::real_weights_enabled() {
        REAL_WEIGHTS_CEILING_BYTES
    } else {
        ONE_GIB_BYTES
    };
    let peak_mib = peak_rss.div_euclid(BYTES_PER_MIB);
    let ceiling_mib = ceiling_bytes.div_euclid(BYTES_PER_MIB);
    assert!(
        peak_rss < ceiling_bytes,
        "Peak RSS ({peak_mib} MiB) exceeded memory budget ceiling ({ceiling_mib} MiB)"
    );
}
