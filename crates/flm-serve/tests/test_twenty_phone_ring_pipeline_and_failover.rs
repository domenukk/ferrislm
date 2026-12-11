// verification-level: V5
//! End-to-end 20-phone distributed ring transport, wavefront prefill micro-batch pipelining,
//! speculative `K = 4` draft verification + rollback, hybrid Qwen GDN (KDA) + Full-Attention MoE
//! parity, mid-generation phone death + automatic hot-standby failover, and bounded worker session
//! LRU verification across real in-process Axum HTTP servers (`flm-serve` + `flm-runtime` + `flm-engine`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, net::SocketAddr, sync::Arc};

use flm_common::{DType, GenerationConfig, QuantScheme};
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
    PlacementConfig, WireActivationDType,
};
use flm_engine::{
    ComputeDevice, Engine, Model, ModelConfig, decode_step,
    device::{
        ActivationDType, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS, HEADER_END_LAYER,
        HEADER_FLM_RING_HOPS, HEADER_FLM_SESSION, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS,
        HEADER_START_LAYER, LayerRange, LayerRangeExecutor, LocalLayerRangeExecutor, RingHopSpec,
    },
    speculative::tree_verifier::argmax_logits,
    state_machine::drivers::build_seeded_random_model,
};
use flm_runtime::{
    layer_range_placement::build_layer_range_pipeline_with_options,
    prefix_cache::io::flm_model::loader::{
        ActiveLayerMask, LoadOptions, load_model_from_sources_with_arch,
    },
};
use flm_safetensors::SafeTensors;
use flm_serve::{
    AppState, InferenceBackend, ServeConfig,
    api::{
        layer_range::{LayerRangeServingBackend, MAX_RING_HOPS},
        layer_range_pipeline::LayerRangePipelineBackend,
        tool_dto::CapabilitiesResponse,
    },
    backend::{ChatTemplateStyle, ModelDescriptor},
    build_router,
    names::PATH_V1_FLM_LAYER_RANGE_FORWARD,
};
use flm_testkit::{
    MockBackend,
    tiny::{SyntheticTensor, TinyDeepSeekSpec},
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use reqwest::{StatusCode, header::CONTENT_TYPE};
use serde_json::json;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const TWENTY_PHONES: usize = 20;
const DEEPSEEK_LAYERS: usize = 24;
const DEEPSEEK_FIRST_K_DENSE: usize = 2;
const DEEPSEEK_HIDDEN: usize = 64;
const DEEPSEEK_INTER: usize = 128;
const DEEPSEEK_MOE_INTER: usize = 64;
const DEEPSEEK_EXPERTS: usize = 8;
const DEEPSEEK_VOCAB: usize = 128;
const DEEPSEEK_SEED: u64 = 0xD5EE_2064_0001;

const QWEN_HYBRID_PHONES: usize = 8;
const QWEN_HYBRID_LAYERS: usize = 8;
const QWEN_HYBRID_HIDDEN: usize = 64;
const QWEN_HYBRID_VOCAB: usize = 96;
const QWEN_HYBRID_SEED: u64 = 0x5135_F1A5_0002;

const FAILOVER_LAYERS: usize = 6;
const FAILOVER_SEED: u64 = 0xFA11_07E2_0003;

const WORKER_BEARER_KEY: &str = "twenty-phone-ring-secret";
const OCTET_STREAM: &str = "application/octet-stream";
const LCG_MUL: u64 = 6_364_136_223_846_793_005;
const LCG_INC: u64 = 1_442_695_040_888_963_407;

fn ensure_crypto_provider() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => tracing::debug!("installed rustls crypto provider"),
        Err(err) => tracing::trace!(error = ?err, "rustls crypto provider already installed"),
    }
}

fn f32_to_bf16_le(val: f32) -> [u8; 2] {
    let bits = val.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF_u32.wrapping_add(lsb));
    let [_, _, b0, b1] = rounded.to_le_bytes();
    [b0, b1]
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom > 0.0 { dot / denom } else { 0.0 }
}

fn assert_logits_bit_identical(want: &[f32], got: &[f32], context: &str) {
    assert_eq!(want.len(), got.len(), "{context}: logit length mismatch");
    assert!(
        want.iter().any(|v| v.abs() > 1e-6),
        "{context}: reference logits are degenerate zero"
    );
    for (idx, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(
            w.to_bits(),
            g.to_bits(),
            "{context}: logit[{idx}] differs: monolithic={w} (0x{:08x}) vs pipeline={g} (0x{:08x})",
            w.to_bits(),
            g.to_bits()
        );
    }
}

/// Builds a 24-layer DeepSeek-V3 checkpoint (MLA + Sigmoid Group Top-K MoE + `first_k_dense_replace = 2`)
/// with deterministic seeded non-zero BF16 weights so every layer's MLA cache and expert router
/// produce distinct, token-position-sensitive activations.
fn build_24_layer_deepseek_checkpoint() -> TestResult<(Vec<u8>, Arc<SafeTensors>)> {
    let config_json = json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "hidden_size": DEEPSEEK_HIDDEN,
        "intermediate_size": DEEPSEEK_INTER,
        "moe_intermediate_size": DEEPSEEK_MOE_INTER,
        "first_k_dense_replace": DEEPSEEK_FIRST_K_DENSE,
        "n_routed_experts": DEEPSEEK_EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "num_attention_heads": 2,
        "num_hidden_layers": DEEPSEEK_LAYERS,
        "vocab_size": DEEPSEEK_VOCAB,
        "max_position_embeddings": 512,
        "q_lora_rank": 64,
        "kv_lora_rank": 64,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 32,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": true,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "hidden_act": "silu"
    });
    let config_bytes = serde_json::to_vec(&config_json)?;

    // Start from `TinyDeepSeekSpec` tensor layout and swap layers `0..first_k_dense_replace`
    // from routed MoE tensors to canonical dense SwiGLU (`gate_proj`, `up_proj`, `down_proj`).
    let base_spec = TinyDeepSeekSpec {
        num_layers: DEEPSEEK_LAYERS,
        num_experts: DEEPSEEK_EXPERTS,
        hidden_size: DEEPSEEK_HIDDEN,
        intermediate_size: DEEPSEEK_MOE_INTER,
        vocab_size: DEEPSEEK_VOCAB,
        quant: QuantScheme::Plain { dtype: DType::BF16 },
    };
    let mut tensors: Vec<SyntheticTensor> = base_spec
        .build_tensors()
        .into_iter()
        .filter(|t| {
            !(0..DEEPSEEK_FIRST_K_DENSE)
                .any(|dl| t.name.starts_with(&format!("model.layers.{dl}.mlp.")))
                && !t.name.contains(".self_attn.")
        })
        .collect();
    for l in 0..DEEPSEEK_LAYERS {
        let pfx = format!("model.layers.{l}.self_attn");
        for (sfx, dims) in [
            ("q_a_proj.weight", vec![64, DEEPSEEK_HIDDEN]),
            ("q_a_layernorm.weight", vec![64]),
            ("q_b_proj.weight", vec![64, 64]),
            ("kv_a_proj_with_mqa.weight", vec![80, DEEPSEEK_HIDDEN]),
            ("kv_a_layernorm.weight", vec![64]),
            ("kv_b_proj.weight", vec![96, 64]),
            ("o_proj.weight", vec![DEEPSEEK_HIDDEN, 64]),
        ] {
            tensors.push(SyntheticTensor::new(
                format!("{pfx}.{sfx}"),
                DType::BF16,
                dims,
            ));
        }
    }
    for dl in 0..DEEPSEEK_FIRST_K_DENSE {
        for (sfx, dims) in [
            ("gate_proj.weight", vec![DEEPSEEK_INTER, DEEPSEEK_HIDDEN]),
            ("up_proj.weight", vec![DEEPSEEK_INTER, DEEPSEEK_HIDDEN]),
            ("down_proj.weight", vec![DEEPSEEK_HIDDEN, DEEPSEEK_INTER]),
        ] {
            tensors.push(SyntheticTensor::new(
                format!("model.layers.{dl}.mlp.{sfx}"),
                DType::BF16,
                dims,
            ));
        }
    }

    let mut header: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut offset = 0usize;
    for t in &tensors {
        let numel: usize = t.shape.iter().product();
        let nbytes = numel * t.dtype.size_bytes();
        header.insert(
            t.name.clone(),
            json!({
                "dtype": t.dtype.as_safetensors_str(),
                "shape": t.shape,
                "data_offsets": [offset, offset + nbytes],
            }),
        );
        offset += nbytes;
    }
    let hdr_bytes = serde_json::to_vec(&header)?;
    let mut raw = Vec::with_capacity(8 + hdr_bytes.len() + offset);
    raw.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hdr_bytes);

    let mut state = DEEPSEEK_SEED;
    let mut next_unit = || -> f32 {
        state = state.wrapping_mul(LCG_MUL).wrapping_add(LCG_INC);
        let top = u16::try_from(state >> 48).expect("upper 16 bits of u64 fit in u16");
        (f32::from(top) / 65535.0) - 0.5
    };
    for t in &tensors {
        let numel: usize = t.shape.iter().product();
        let is_norm = t.name.ends_with("norm.weight");
        let is_bias = t.name.ends_with("expert_bias");
        for _ in 0..numel {
            let v = if is_norm {
                1.0 + next_unit() * 0.15
            } else if is_bias {
                next_unit() * 0.05
            } else {
                next_unit() * 0.22
            };
            raw.extend_from_slice(&f32_to_bf16_le(v));
        }
    }

    let st = Arc::new(SafeTensors::from_bytes(raw)?);
    Ok((config_bytes, st))
}

fn load_deepseek_with_mask(
    config_bytes: &[u8],
    st: &Arc<SafeTensors>,
    layer_mask: ActiveLayerMask,
) -> TestResult<Arc<Model>> {
    let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let opts = LoadOptions {
        prerouter_weights: None,
        lora_weights: None,
        layer_mask,
    };
    let model = load_model_from_sources_with_arch(config_bytes, st, device, None, &opts)?;
    Ok(Arc::new(model))
}

/// Builds a hybrid Qwen3-Next / Qwen3.5 style 3:1 GDN (`KDA`) + Full-Attention + MoE model:
/// `layer_group_size = 4` places 3 stateful recurrent KDA layers followed by 1 attention layer in
/// every 4-layer group, paired with sparse routed + shared experts.
fn build_hybrid_gdn_moe_model(
    num_layers: usize,
    layer_group_size: usize,
    seed: u64,
) -> TestResult<(Arc<Model>, Engine)> {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = num_layers;
    cfg.layer_group_size = layer_group_size;
    cfg.first_k_dense_replace = 0;
    cfg.hidden_size = QWEN_HYBRID_HIDDEN;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 16;
    cfg.intermediate_size = 128;
    cfg.moe_intermediate_size = 64;
    cfg.moe_shared_expert_intermediate_size = 64;
    cfg.num_experts = 8;
    cfg.num_experts_per_tok = 2;
    cfg.kv_lora_rank = 16;
    cfg.q_lora_rank = 32;
    cfg.qk_nope_head_dim = 8;
    cfg.qk_rope_head_dim = 8;
    cfg.v_head_dim = 16;
    cfg.vocab_size = QWEN_HYBRID_VOCAB;
    cfg.max_position_embeddings = 256;

    let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let model = Arc::new(build_seeded_random_model(device, &cfg, seed));
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut engine = Engine::new(Arc::clone(&model), tokenizer, GenerationConfig::default())?
        .with_force_cpu(true);
    engine.policy.quant.kv = flm_common::KvPrecision::F32;
    Ok((model, engine))
}

struct LivePhoneWorker {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl LivePhoneWorker {
    async fn spawn(
        name: &str,
        executor: Arc<LocalLayerRangeExecutor>,
        cluster_peers: Vec<ClusterPeerConfig>,
        api_key: Option<&str>,
    ) -> TestResult<Self> {
        let exec_dyn: Arc<dyn LayerRangeExecutor> = executor;
        let backend = Arc::new(LayerRangeServingBackend::new(
            Arc::new(MockBackend::new(name)),
            exec_dyn,
        ));
        let serve_cfg = ServeConfig {
            api_key: api_key.map(str::to_owned),
            cluster_peers,
            ..ServeConfig::default()
        };
        let state = Arc::new(AppState::new(backend, serve_cfg));
        let router = build_router(state);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let (tx, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let server = axum::serve(listener, router).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "worker shutdown sender dropped");
                }
            });
            if let Err(err) = server.await {
                tracing::debug!(error = %err, "worker HTTP server exited");
            }
        });
        Ok(Self {
            addr,
            shutdown_tx: Some(tx),
            task: Some(task),
        })
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    async fn kill(mut self) {
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("worker already shutting down");
        }
        if let Some(task) = self.task.take() {
            task.abort();
            if let Err(err) = task.await {
                tracing::trace!(error = %err, "killed worker task joined");
            }
        }
    }
}

impl Drop for LivePhoneWorker {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("worker shutdown channel closed on drop");
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

fn pipeline_peer(name: &str, addr: SocketAddr, layers: LayerRangeSpec) -> ClusterPeerConfig {
    ClusterPeerConfig {
        name: name.to_owned(),
        url: format!("http://{addr}"),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::pipeline_only(),
        layer_range: Some(layers),
    }
}

/// Partitions 24 `DeepSeek` layers across 20 phones: phones 0..4 host 2 layers each (`0..8`,
/// including dense layers `0..2` on phone 0), phones 4..20 host 1 MoE layer each (`8..24`).
fn twenty_phone_deepseek_ranges() -> Vec<LayerRangeSpec> {
    let mut out = Vec::with_capacity(TWENTY_PHONES);
    let mut cursor = 0usize;
    for phone_idx in 0..TWENTY_PHONES {
        let span = if phone_idx < 4 { 2 } else { 1 };
        out.push(LayerRangeSpec {
            start: cursor,
            end: cursor + span,
        });
        cursor += span;
    }
    assert_eq!(cursor, DEEPSEEK_LAYERS);
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_twenty_phone_deepseek_mla_moe_o1_ring_wavefront_prefill_and_speculative() -> TestResult
{
    ensure_crypto_provider();
    assert_eq!(
        MAX_RING_HOPS, 64,
        "MAX_RING_HOPS must support 20..64 phone rings"
    );

    let (config_bytes, st) = build_24_layer_deepseek_checkpoint()?;

    // Full single-device monolithic reference model & policy (F32 KV for exact bit-for-bit check).
    let full_model = load_deepseek_with_mask(&config_bytes, &st, ActiveLayerMask::All)?;
    let full_layer_bytes = full_model.active_layer_weight_bytes();
    assert!(full_layer_bytes > 0);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut ref_engine = Engine::new(
        Arc::clone(&full_model),
        Arc::clone(&tokenizer),
        GenerationConfig::default(),
    )?
    .with_force_cpu(true);
    ref_engine.policy.quant.kv = flm_common::KvPrecision::F32;
    let worker_policy = ref_engine.policy.clone();

    // Thin CoordinatorOnly head model: 0 active decoder layers, only embed_tokens + norm + lm_head!
    let head_model = load_deepseek_with_mask(
        &config_bytes,
        &st,
        ActiveLayerMask::for_head_with_remote_ranges(DEEPSEEK_LAYERS, &[(0, DEEPSEEK_LAYERS)]),
    )?;
    assert_eq!(
        head_model.active_layer_weight_bytes(),
        0,
        "thin coordinator head must load 0 bytes of decoder layer weights"
    );

    // Spawn all 20 REAL Axum HTTP worker servers in reverse order (phone 19 -> phone 0) so each
    // phone registers STRICTLY its single O(1) immediate next-hop neighbor!
    let shard_specs = twenty_phone_deepseek_ranges();
    let mut workers_rev: Vec<LivePhoneWorker> = Vec::with_capacity(TWENTY_PHONES);
    let mut next_neighbor: Option<(String, SocketAddr, LayerRangeSpec)> = None;

    for (phone_idx, &spec) in shard_specs.iter().enumerate().rev() {
        let sparse_model = load_deepseek_with_mask(
            &config_bytes,
            &st,
            ActiveLayerMask::for_worker_range(spec.start, spec.end),
        )?;
        let shard_bytes = sparse_model.active_layer_weight_bytes();
        assert!(
            shard_bytes > 0 && shard_bytes * 8 < full_layer_bytes,
            "phone {phone_idx} [{spec}] must hold sparse shard weights only ({shard_bytes} vs full {full_layer_bytes})"
        );
        let range = LayerRange {
            start: spec.start,
            end: spec.end,
            device: 0,
        };
        let exec = Arc::new(
            LocalLayerRangeExecutor::new(sparse_model, range, worker_policy.clone())?
                .with_cpu_only(),
        );
        let o1_peers = match next_neighbor.take() {
            Some((n_name, n_addr, n_spec)) => vec![pipeline_peer(&n_name, n_addr, n_spec)],
            None => Vec::new(),
        };
        assert!(
            o1_peers.len() <= 1,
            "O(1) ring auth: each phone registers at most 1 peer"
        );
        let slug = format!("phone-{phone_idx:02}");
        let worker = LivePhoneWorker::spawn(&slug, exec, o1_peers, None).await?;
        next_neighbor = Some((slug, worker.addr, spec));
        workers_rev.push(worker);
    }
    workers_rev.reverse();
    assert_eq!(workers_rev.len(), TWENTY_PHONES);

    // Verify `/v1/flm/capabilities` surfaces live `layer_range_info` + `max_ring_hops == 64`,
    // AND verify O(1) security invariant: phone-00 rejects jumping directly to phone-05 with 403!
    let probe_client = reqwest::Client::new();
    let caps0: CapabilitiesResponse = probe_client
        .get(format!("{}/v1/flm/capabilities", workers_rev[0].url()))
        .send()
        .await?
        .json()
        .await?;
    let info0 = caps0
        .layer_range_info
        .expect("worker /v1/flm/capabilities must report layer_range_info");
    assert_eq!(info0.start_layer, 0);
    assert_eq!(info0.end_layer, 2);
    assert!(info0.active_layer_weight_bytes > 0);
    assert_eq!(info0.max_ring_hops, 64);

    let unauthorized_skip_hop = vec![RingHopSpec {
        endpoint: format!("{}{PATH_V1_FLM_LAYER_RANGE_FORWARD}", workers_rev[5].url()),
        start_layer: shard_specs[5].start,
        end_layer: shard_specs[5].end,
        dtype: ActivationDType::F32,
        bearer_token: None,
    }];
    let skip_resp = probe_client
        .post(format!(
            "{}{PATH_V1_FLM_LAYER_RANGE_FORWARD}",
            workers_rev[0].url()
        ))
        .header(CONTENT_TYPE, OCTET_STREAM)
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_BATCH_TOKENS, 1)
        .header(HEADER_HIDDEN_SIZE, DEEPSEEK_HIDDEN)
        .header(HEADER_START_LAYER, 0)
        .header(HEADER_END_LAYER, 2)
        .header(HEADER_SEQ_POS, 0)
        .header(HEADER_FLM_SESSION, "sec-probe")
        .header(
            HEADER_FLM_RING_HOPS,
            serde_json::to_string(&unauthorized_skip_hop)?,
        )
        .body(vec![0_u8; DEEPSEEK_HIDDEN * size_of::<f32>()])
        .send()
        .await?;
    assert_eq!(
        skip_resp.status(),
        StatusCode::FORBIDDEN,
        "O(1) next-hop security guard MUST reject unregistered immediate hop[0]"
    );

    let head_peers: Vec<ClusterPeerConfig> = workers_rev
        .iter()
        .enumerate()
        .map(|(idx, w)| pipeline_peer(&format!("phone-{idx:02}"), w.addr, shard_specs[idx]))
        .collect();

    // Compute monolithic single-device reference for a 14-token prompt + 8 greedy decode tokens!
    let prompt_tokens: Vec<u32> = vec![3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91, 99, 107];
    let mut ref_session = ref_engine.create_session()?;
    let mut ref_prompt_step_logits = Vec::with_capacity(prompt_tokens.len());
    for &tok in &prompt_tokens {
        let mut logits = vec![0.0_f32; DEEPSEEK_VOCAB];
        decode_step(&full_model, tok, &mut ref_session, &mut logits)?;
        ref_prompt_step_logits.push(logits);
    }
    let ref_post_prefill_logits = ref_prompt_step_logits
        .last()
        .cloned()
        .ok_or("non-empty prompt")?;

    let decode_budget = 8usize;
    let mut ref_decoded_tokens = Vec::with_capacity(decode_budget);
    let mut ref_decoded_logits = Vec::with_capacity(decode_budget);
    let first_greedy = argmax_logits(&ref_post_prefill_logits);
    ref_decoded_tokens.push(first_greedy);
    let mut cur_tok = first_greedy;
    for _ in 1..decode_budget {
        let mut logits = vec![0.0_f32; DEEPSEEK_VOCAB];
        decode_step(&full_model, cur_tok, &mut ref_session, &mut logits)?;
        let next = argmax_logits(&logits);
        ref_decoded_logits.push(logits);
        ref_decoded_tokens.push(next);
        cur_tok = next;
    }

    let refs = DeepseekRingRefs {
        head_model,
        policy: worker_policy,
        tokenizer,
        head_peers,
        prompt: prompt_tokens,
        step_logits: ref_prompt_step_logits,
        post_prefill: ref_post_prefill_logits,
        decoded_tokens: ref_decoded_tokens,
        decoded_logits: ref_decoded_logits,
    };
    tokio::task::spawn_blocking(move || run_deepseek_ring_checks(refs)).await??;
    Ok(())
}

/// Head-side handles and monolithic reference outputs consumed by [`run_deepseek_ring_checks`].
struct DeepseekRingRefs {
    head_model: Arc<Model>,
    policy: flm_common::policy::ExecutionPolicy,
    tokenizer: Arc<dyn Tokenizer>,
    head_peers: Vec<ClusterPeerConfig>,
    prompt: Vec<u32>,
    step_logits: Vec<Vec<f32>>,
    post_prefill: Vec<f32>,
    decoded_tokens: Vec<u32>,
    decoded_logits: Vec<Vec<f32>>,
}

/// Blocking 20-phone ring phases (A)-(D) plus the `LayerRangePipelineBackend` wavefront check.
fn run_deepseek_ring_checks(refs: DeepseekRingRefs) -> TestResult {
    let make_placement = |dtype: WireActivationDType, topology: PipelineTopology| PlacementConfig {
        layer_range: None,
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: dtype,
        topology,
        prefill_microbatch_tokens: Some(3),
        max_worker_sessions: Some(8),
        remote: Vec::new(),
        peers: refs.head_peers.clone(),
        ..PlacementConfig::default()
    };

    // (A) 20-hop O(1) Ring forward in F32: BIT-FOR-BIT parity with monolithic single device!
    let mut ring_f32 = build_layer_range_pipeline_with_options(
        Arc::clone(&refs.head_model),
        &refs.policy,
        &make_placement(WireActivationDType::F32, PipelineTopology::Ring),
        None,
    )?
    .with_session_id("ds-ring-f32");
    assert_eq!(ring_f32.plan().ranges.len(), TWENTY_PHONES);
    for (step, &tok) in refs.prompt.iter().take(4).enumerate() {
        let mut got = vec![0.0_f32; DEEPSEEK_VOCAB];
        ring_f32.forward(&[tok], &mut got)?;
        assert_logits_bit_identical(
            &refs.step_logits[step],
            &got,
            &format!("20-phone F32 ring step {step}"),
        );
    }

    // (B) 20-hop O(1) Ring forward in Bf16 and Auto->Q8_0: cosine similarity > 0.99!
    for (label, wire_dt) in [
        ("bf16", WireActivationDType::Bf16),
        ("auto-q8_0", WireActivationDType::Auto),
    ] {
        let mut pipe = build_layer_range_pipeline_with_options(
            Arc::clone(&refs.head_model),
            &refs.policy,
            &make_placement(wire_dt, PipelineTopology::Ring),
            None,
        )?
        .with_session_id(format!("ds-ring-{label}"));
        if wire_dt == WireActivationDType::Auto {
            // Q8_0 wire bytes for D=64 = 2 * 34 = 68 bytes (< Bf16 = 128 bytes < F32 = 256 bytes)
            assert_eq!(pipe.max_wire_bytes_for_batch(1), 68);
        }
        let mut got = vec![0.0_f32; DEEPSEEK_VOCAB];
        pipe.forward(&refs.prompt[..4], &mut got)?;
        let cos = cosine_similarity(&refs.step_logits[3], &got);
        assert!(
            cos > 0.99,
            "20-phone {label} ring cosine similarity vs F32 monolithic = {cos:.6} (expected > 0.99)"
        );
    }

    // (C) True Concurrent Wavefront Prefill Pipelining (`microbatch_tokens = 3`, 5 concurrent
    //     micro-batches `[3, 3, 3, 3, 2]` across all 20 HTTP phones) -> BIT-FOR-BIT parity!
    let mut wave_pipe = build_layer_range_pipeline_with_options(
        Arc::clone(&refs.head_model),
        &refs.policy,
        &make_placement(WireActivationDType::F32, PipelineTopology::Ring),
        None,
    )?
    .with_session_id("ds-wavefront-spec");
    let mut wave_logits = vec![0.0_f32; DEEPSEEK_VOCAB];
    wave_pipe.forward_prefill_pipelined(&refs.prompt, 3, &mut wave_logits)?;
    assert_eq!(wave_pipe.seq_pos(), refs.prompt.len());
    assert_logits_bit_identical(
        &refs.post_prefill,
        &wave_logits,
        "20-phone concurrent wavefront prefill (5 micro-batches across 20 HTTP servers)",
    );

    // (D) Speculative `K = 4` batched draft verification + KV rollback over the 20-phone ring!
    let mut emitted = vec![argmax_logits(&wave_logits)];
    assert_eq!(emitted[0], refs.decoded_tokens[0]);

    // Round 1: first 2 drafts match target, 3rd draft intentionally wrong, 4th draft garbage
    // -> accepts 2 drafts + 1 corrected target token (= 3 tokens in 1 ring pass!) and rolls back!
    let bad_draft = (refs.decoded_tokens[3] + 1) % u32::try_from(DEEPSEEK_VOCAB)?;
    let drafts_r1 = [refs.decoded_tokens[1], refs.decoded_tokens[2], bad_draft, 7];
    let mut spec_logits = vec![0.0_f32; DEEPSEEK_VOCAB];
    let v1 = wave_pipe.verify_speculative_draft_batch(emitted[0], &drafts_r1, &mut spec_logits)?;
    assert_eq!(v1.draft_accepted_count, 2);
    assert_eq!(v1.accepted_tokens.len(), 3);
    assert_eq!(v1.committed_seq_pos, refs.prompt.len() + 3);
    assert_logits_bit_identical(
        &refs.decoded_logits[2],
        &spec_logits,
        "20-phone speculative K=4 rollback step logits",
    );
    emitted.extend_from_slice(&v1.accepted_tokens);

    // Round 2: all `K = 4` drafts match target -> emits remaining 4 tokens cleanly after rollback!
    let last_tok = *emitted.last().ok_or("emitted non-empty")?;
    let drafts_r2 = [
        refs.decoded_tokens[4],
        refs.decoded_tokens[5],
        refs.decoded_tokens[6],
        (refs.decoded_tokens[7] + 3) % u32::try_from(DEEPSEEK_VOCAB)?,
    ];
    let v2 = wave_pipe.verify_speculative_draft_batch(last_tok, &drafts_r2, &mut spec_logits)?;
    assert_eq!(v2.draft_accepted_count, 3);
    assert_eq!(v2.accepted_tokens.len(), 4);
    emitted.extend_from_slice(&v2.accepted_tokens);
    assert_eq!(
        emitted, refs.decoded_tokens,
        "20-phone speculative K=4 + rollback must match monolithic greedy decode token-for-token"
    );

    // Also verify `LayerRangePipelineBackend` drives wavefront prefill over all 20 phones!
    let backend_pipe = build_layer_range_pipeline_with_options(
        Arc::clone(&refs.head_model),
        &refs.policy,
        &make_placement(WireActivationDType::F32, PipelineTopology::Ring),
        None,
    )?
    .with_session_id("ds-backend");
    let head_engine = Arc::new(
        Engine::new(refs.head_model, refs.tokenizer, GenerationConfig::default())?
            .with_force_cpu(true),
    );
    let backend = LayerRangePipelineBackend::new(
        head_engine,
        backend_pipe,
        "deepseek-20phone".to_owned(),
        ChatTemplateStyle::ChatMl,
        ModelDescriptor::unknown(),
    )
    .with_layer_range_chunk_tokens(3);
    let mut backend_toks = Vec::new();
    backend
        .generate_stream(
            "distributed twenty phone ring prefill test",
            None,
            Some(3),
            None,
            true,
            &mut |_piece, tok| {
                backend_toks.push(tok);
                Ok(true)
            },
        )
        .map_err(|e| format!("backend generate_stream failed: {e}"))?;
    assert_eq!(backend_toks.len(), 3);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_qwen_hybrid_gdn_kda_and_attn_moe_wavefront_prefill_and_speculative_rollback()
-> TestResult {
    ensure_crypto_provider();
    // 8-layer 3:1 hybrid GDN (KDA) + Full-Attention + sparse MoE model across 8 HTTP phones.
    let (model, engine) = build_hybrid_gdn_moe_model(QWEN_HYBRID_LAYERS, 4, QWEN_HYBRID_SEED)?;
    let policy = engine.policy.clone();

    // Confirm 3:1 hybrid recurrent schedule: 6 KDA layers + 2 attention layers, all MoE.
    let kda_layers = model
        .layers
        .iter()
        .filter(|l| l.plan.attention == flm_common::AttentionKind::Kda)
        .count();
    assert_eq!(
        kda_layers, 6,
        "expected 3:1 hybrid GDN/KDA schedule (6 of 8 layers)"
    );

    let mut workers_rev = Vec::with_capacity(QWEN_HYBRID_PHONES);
    let mut next_peer: Option<ClusterPeerConfig> = None;
    for idx in (0..QWEN_HYBRID_PHONES).rev() {
        let spec = LayerRangeSpec {
            start: idx,
            end: idx + 1,
        };
        let range = LayerRange {
            start: idx,
            end: idx + 1,
            device: 0,
        };
        let exec = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(&model), range, policy.clone())?
                .with_cpu_only(),
        );
        let peers = next_peer.take().into_iter().collect();
        let name = format!("qwen-phone-{idx:02}");
        let worker = LivePhoneWorker::spawn(&name, exec, peers, None).await?;
        next_peer = Some(pipeline_peer(&name, worker.addr, spec));
        workers_rev.push(worker);
    }
    workers_rev.reverse();

    let peers: Vec<ClusterPeerConfig> = workers_rev
        .iter()
        .enumerate()
        .map(|(i, w)| {
            pipeline_peer(
                &format!("qwen-phone-{i:02}"),
                w.addr,
                LayerRangeSpec {
                    start: i,
                    end: i + 1,
                },
            )
        })
        .collect();

    // Monolithic reference: 13-token prompt + 7 greedy tokens
    let prompt: Vec<u32> = vec![2, 9, 14, 21, 28, 33, 41, 49, 54, 62, 70, 77, 85];
    let mut ref_session = engine.create_session()?;
    let mut ref_prefill_logits = vec![0.0_f32; QWEN_HYBRID_VOCAB];
    for &tok in &prompt {
        decode_step(&model, tok, &mut ref_session, &mut ref_prefill_logits)?;
    }
    let mut ref_tokens = vec![argmax_logits(&ref_prefill_logits)];
    let mut cur = ref_tokens[0];
    let mut ref_final_logits = vec![0.0_f32; QWEN_HYBRID_VOCAB];
    for _ in 1..7 {
        decode_step(&model, cur, &mut ref_session, &mut ref_final_logits)?;
        cur = argmax_logits(&ref_final_logits);
        ref_tokens.push(cur);
    }

    let model_c = Arc::clone(&model);
    tokio::task::spawn_blocking(move || -> TestResult {
        let placement = PlacementConfig {
            layer_range: None,
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: WireActivationDType::F32,
            topology: PipelineTopology::Ring,
            prefill_microbatch_tokens: Some(3),
            max_worker_sessions: Some(8),
            remote: Vec::new(),
            peers,
            ..PlacementConfig::default()
        };
        let mut pipe = build_layer_range_pipeline_with_options(model_c, &policy, &placement, None)?
            .with_session_id("qwen-hybrid-session");

        // Concurrent wavefront prefill `[3, 3, 3, 3, 1]` across 6 KDA + 2 Attn HTTP shards!
        let mut got_prefill = vec![0.0_f32; QWEN_HYBRID_VOCAB];
        pipe.forward_prefill_pipelined(&prompt, 3, &mut got_prefill)?;
        assert_logits_bit_identical(
            &ref_prefill_logits,
            &got_prefill,
            "hybrid Qwen GDN/KDA wavefront prefill",
        );

        // Speculative `K = 4` with mid-batch mismatch forcing KDA SSM + conv state rollback!
        let wrong = (ref_tokens[2] + 5) % u32::try_from(QWEN_HYBRID_VOCAB)?;
        let mut step_logits = vec![0.0_f32; QWEN_HYBRID_VOCAB];
        let v1 = pipe.verify_speculative_draft_batch(
            ref_tokens[0],
            &[ref_tokens[1], wrong, 11, 17],
            &mut step_logits,
        )?;
        assert_eq!(v1.draft_accepted_count, 1);
        assert_eq!(v1.accepted_tokens, vec![ref_tokens[1], ref_tokens[2]]);

        // Continue decoding remaining tokens after KDA rollback: must match token-for-token & bit-for-bit!
        let v2 = pipe.verify_speculative_draft_batch(
            ref_tokens[2],
            &[
                ref_tokens[3],
                ref_tokens[4],
                ref_tokens[5],
                (ref_tokens[6] + 1) % u32::try_from(QWEN_HYBRID_VOCAB)?,
            ],
            &mut step_logits,
        )?;
        assert_eq!(v2.draft_accepted_count, 3);
        assert_eq!(
            v2.accepted_tokens,
            vec![ref_tokens[3], ref_tokens[4], ref_tokens[5], ref_tokens[6]]
        );
        assert_logits_bit_identical(
            &ref_final_logits,
            &step_logits,
            "hybrid Qwen GDN/KDA post-speculative-rollback final logits",
        );
        Ok(())
    })
    .await??;

    Ok(())
}

fn local_cpu_exec(
    model: Arc<Model>,
    start: usize,
    end: usize,
    policy: flm_common::policy::ExecutionPolicy,
) -> TestResult<Arc<LocalLayerRangeExecutor>> {
    Ok(Arc::new(
        LocalLayerRangeExecutor::new(
            model,
            LayerRange {
                start,
                end,
                device: 0,
            },
            policy,
        )?
        .with_cpu_only(),
    ))
}

async fn post_zero_layer_range(
    client: &reqwest::Client,
    endpoint: &str,
    session_id: &str,
    seq_pos: usize,
    batch_tokens: usize,
    end_layer: usize,
) -> TestResult<reqwest::Response> {
    Ok(client
        .post(endpoint)
        .bearer_auth(WORKER_BEARER_KEY)
        .header(CONTENT_TYPE, OCTET_STREAM)
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_BATCH_TOKENS, batch_tokens)
        .header(HEADER_HIDDEN_SIZE, QWEN_HYBRID_HIDDEN)
        .header(HEADER_START_LAYER, 0)
        .header(HEADER_END_LAYER, end_layer)
        .header(HEADER_SEQ_POS, seq_pos)
        .header(HEADER_FLM_SESSION, session_id)
        .body(vec![
            0_u8;
            batch_tokens * QWEN_HYBRID_HIDDEN * size_of::<f32>()
        ])
        .send()
        .await?)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_mid_generation_phone_death_promotes_hot_standby_without_dropping_tokens() -> TestResult
{
    ensure_crypto_provider();
    let (model, engine) = build_hybrid_gdn_moe_model(FAILOVER_LAYERS, 2, FAILOVER_SEED)?;
    let policy = engine.policy.clone();
    let s0 = LayerRangeSpec { start: 0, end: 2 };
    let s1 = LayerRangeSpec { start: 2, end: 4 };
    let s2 = LayerRangeSpec { start: 4, end: 6 };

    let tail = LivePhoneWorker::spawn(
        "tail-primary",
        local_cpu_exec(Arc::clone(&model), 4, 6, policy.clone())?,
        Vec::new(),
        Some(WORKER_BEARER_KEY),
    )
    .await?;
    let mid_primary = LivePhoneWorker::spawn(
        "mid-primary",
        local_cpu_exec(Arc::clone(&model), 2, 4, policy.clone())?,
        vec![pipeline_peer("tail-primary", tail.addr, s2)],
        Some(WORKER_BEARER_KEY),
    )
    .await?;
    let mid_standby_exec = local_cpu_exec(Arc::clone(&model), 2, 4, policy.clone())?;
    let mid_standby = LivePhoneWorker::spawn(
        "mid-standby",
        Arc::clone(&mid_standby_exec),
        vec![pipeline_peer("tail-primary", tail.addr, s2)],
        Some(WORKER_BEARER_KEY),
    )
    .await?;
    let front = LivePhoneWorker::spawn(
        "front-primary",
        local_cpu_exec(Arc::clone(&model), 0, 2, policy.clone())?,
        vec![
            pipeline_peer("mid-primary", mid_primary.addr, s1),
            pipeline_peer("mid-standby", mid_standby.addr, s1),
        ],
        Some(WORKER_BEARER_KEY),
    )
    .await?;

    let prompt: Vec<u32> = vec![4, 12, 18, 25, 31, 39, 46, 53];
    let mut ref_session = engine.create_session()?;
    let mut ref_logits = vec![0.0_f32; QWEN_HYBRID_VOCAB];
    for &t in &prompt {
        decode_step(&model, t, &mut ref_session, &mut ref_logits)?;
    }
    let mut expected_tokens = vec![argmax_logits(&ref_logits)];
    let mut expected_step_logits = vec![ref_logits];
    for step in 0..5 {
        let mut next_logits = vec![0.0_f32; QWEN_HYBRID_VOCAB];
        decode_step(
            &model,
            expected_tokens[step],
            &mut ref_session,
            &mut next_logits,
        )?;
        expected_tokens.push(argmax_logits(&next_logits));
        expected_step_logits.push(next_logits);
    }

    let addrs = (front.addr, mid_primary.addr, mid_standby.addr, tail.addr);
    let model_c = Arc::clone(&model);
    let prompt_c = prompt.clone();
    let (mut pipe, pre_crash_tokens) = tokio::task::spawn_blocking(move || -> TestResult<_> {
        use flm_engine::device::{DevicePlacementPlan, LayerRangePipeline, SplitMode};
        use flm_runtime::{
            failover_layer_range::FailoverLayerRangeDevice,
            remote_layer_range::{RemoteLayerRangeDevice, RemotePeerAuth},
        };

        let auth = RemotePeerAuth::Bearer(WORKER_BEARER_KEY.to_owned());
        let mk_dev = |addr: SocketAddr, r: LayerRange| {
            RemoteLayerRangeDevice::new(
                &format!("http://{addr}"),
                r,
                QWEN_HYBRID_HIDDEN,
                ActivationDType::F32,
                &auth,
            )
        };
        let ranges = [
            LayerRange {
                start: s0.start,
                end: s0.end,
                device: 0,
            },
            LayerRange {
                start: s1.start,
                end: s1.end,
                device: 1,
            },
            LayerRange {
                start: s2.start,
                end: s2.end,
                device: 2,
            },
        ];
        let execs: Vec<Arc<dyn LayerRangeExecutor>> = vec![
            Arc::new(mk_dev(addrs.0, ranges[0])?),
            Arc::new(FailoverLayerRangeDevice::new(vec![
                mk_dev(addrs.1, ranges[1])?,
                mk_dev(addrs.2, ranges[1])?,
            ])?),
            Arc::new(mk_dev(addrs.3, ranges[2])?),
        ];
        let plan = DevicePlacementPlan {
            split_mode: SplitMode::Layer,
            ranges: ranges.to_vec(),
            embed_device: 0,
            head_device: 2,
        };
        let mut pipe = LayerRangePipeline::new(model_c, plan, execs)?
            .with_topology(PipelineTopology::Ring)
            .with_session_id("failover-live-chat");

        let mut logits = vec![0.0_f32; QWEN_HYBRID_VOCAB];
        pipe.forward_prefill_pipelined(&prompt_c, 3, &mut logits)?;
        let tok0 = argmax_logits(&logits);
        pipe.forward(&[tok0], &mut logits)?;
        let tok1 = argmax_logits(&logits);
        Ok((pipe, vec![tok0, tok1]))
    })
    .await??;

    assert_eq!(pre_crash_tokens, expected_tokens[..2]);
    assert_eq!(mid_standby_exec.active_session_count()?, 0);

    // Kill the middle primary phone mid-generation and decode 4 more tokens seamlessly!
    mid_primary.kill().await;

    let mut all_tokens = pre_crash_tokens;
    let resume_tok = expected_tokens[1];
    let (post_tokens, final_logits) = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let mut emitted = Vec::with_capacity(4);
        let mut prev = resume_tok;
        let mut logits = vec![0.0_f32; QWEN_HYBRID_VOCAB];
        for _ in 0..4 {
            pipe.forward(&[prev], &mut logits)?;
            let next = argmax_logits(&logits);
            emitted.push(next);
            prev = next;
        }
        Ok((emitted, logits))
    })
    .await??;

    all_tokens.extend(post_tokens);
    assert_eq!(all_tokens, expected_tokens);
    assert_logits_bit_identical(
        &expected_step_logits[5],
        &final_logits,
        "post-failover final logits",
    );
    assert_eq!(
        mid_standby_exec.seq_pos_for_session("failover-live-chat")?,
        prompt.len() + 5
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_bounded_worker_session_lru_evicts_oldest_idle_sessions() -> TestResult {
    ensure_crypto_provider();
    let (model, engine) = build_hybrid_gdn_moe_model(2, 2, 0x1200_5E55)?;
    let max_sessions = 3usize;
    let exec = Arc::new(
        LocalLayerRangeExecutor::new(
            model,
            LayerRange {
                start: 0,
                end: 2,
                device: 0,
            },
            engine.policy,
        )?
        .with_cpu_only()
        .with_max_sessions(max_sessions),
    );
    assert_eq!(exec.max_sessions(), max_sessions);
    assert_eq!(exec.active_session_count()?, 0);

    let worker = LivePhoneWorker::spawn(
        "lru-worker",
        Arc::clone(&exec),
        Vec::new(),
        Some(WORKER_BEARER_KEY),
    )
    .await?;
    let client = reqwest::Client::new();
    let endpoint = format!("{}{PATH_V1_FLM_LAYER_RANGE_FORWARD}", worker.url());

    for idx in 0..6usize {
        let resp =
            post_zero_layer_range(&client, &endpoint, &format!("sess-{idx}"), 0, 2, 2).await?;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(exec.active_session_count()? <= max_sessions);
    }
    assert_eq!(exec.active_session_count()?, max_sessions);
    for evicted in 0..3usize {
        assert_eq!(exec.seq_pos_for_session(&format!("sess-{evicted}"))?, 0);
    }
    for kept in 3..6usize {
        assert_eq!(exec.seq_pos_for_session(&format!("sess-{kept}"))?, 2);
    }

    // Touch `sess-3` (refreshing its LRU clock), then insert `sess-6` -> evicts `sess-4`!
    assert_eq!(
        post_zero_layer_range(&client, &endpoint, "sess-3", 2, 1, 2)
            .await?
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        post_zero_layer_range(&client, &endpoint, "sess-6", 0, 1, 2)
            .await?
            .status(),
        StatusCode::OK
    );
    assert_eq!(exec.active_session_count()?, 3);
    assert_eq!(exec.seq_pos_for_session("sess-3")?, 3);
    assert_eq!(exec.seq_pos_for_session("sess-4")?, 0);
    assert_eq!(exec.seq_pos_for_session("sess-5")?, 2);
    assert_eq!(exec.seq_pos_for_session("sess-6")?, 1);

    let caps: CapabilitiesResponse = client
        .get(format!("{}/v1/flm/capabilities", worker.url()))
        .bearer_auth(WORKER_BEARER_KEY)
        .send()
        .await?
        .json()
        .await?;
    let info = caps.layer_range_info.expect("layer_range_info present");
    assert_eq!(info.active_sessions, 3);
    assert_eq!(info.max_sessions, 3);
    assert_eq!(info.start_layer, 0);
    assert_eq!(info.end_layer, 2);
    assert_eq!(info.max_ring_hops, 64);
    Ok(())
}
