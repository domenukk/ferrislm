// verification-level: V5
//! End-to-end live Axum HTTP + Binary WebSocket (`BinaryDirect`, `BinaryChain`, `Http`) Gate-R
//! tests for Track `L203.F(2)` (4-phone sparse Gemma-4 `PLE` + cross-shard `kv_shared_from`
//! parity, non-Gemma-4 wire backwards-compatibility) and Track `L203.F(5)` (`[placement]`
//! `worker_request_timeout_secs` production bootstrap wiring).

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use flm_common::{
    AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind,
    policy::{MemoryConfig, MemoryPressure},
    spec::{FULL_ROTARY_FACTOR, RopeStyle},
};
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
    PlacementConfig, RingTransportMode, WireActivationDType,
};
use flm_engine::{
    ModelConfig, SessionState,
    device::{
        ActivationDType, CONTENT_TYPE_OCTET_STREAM, DevicePreference, HEADER_ACTIVATION_DTYPE,
        HEADER_BATCH_TOKENS, HEADER_END_LAYER, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS,
        HEADER_START_LAYER, LAYER_RANGE_FORWARD_PATH, LayerRange, LayerRangeExecutor,
        LocalLayerRangeExecutor, RemoteLayerRangeRequest, RemoteLayerRangeResponse,
        layer_range::HEADER_FLM_AUX_BYTES, select_compute_device,
    },
    speculative::tree_verifier::argmax_logits,
    state_machine::drivers::build_seeded_random_model,
    stream_init::derive_policy_for_model,
};
use flm_model::{
    arch::ArchRegistry,
    model::{
        AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
        MlpModule, Model,
    },
    modules::{DenseMlp, GqaAttention, GqaConfig, GqaProjections, QuantLinear, RmsNorm},
};
use flm_runtime::{
    layer_range_placement::build_layer_range_pipeline_with_return,
    ring_stream::{BinaryRingTelemetry, DirectReturnEndpoint, LAYER_RANGE_RETURN_PATH},
};
use flm_serve::{
    AppState, InferenceBackend, ServeConfig, api::layer_range::LayerRangeServingBackend,
    build_router,
};
use flm_testkit::MockBackend;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const NUM_LAYERS: usize = 4;
const HIDDEN_DIM: usize = 64;
const INTERMEDIATE_DIM: usize = 64;
const VOCAB_SIZE: usize = 64;
const QUANT_GROUP_SIZE: usize = 32;
const PLE_DIM: usize = 32;
const NUM_HEADS: usize = 2;
const NUM_KV_HEADS: usize = 1;
const SLIDING_HEAD_DIM: usize = 32;
const FULL_HEAD_DIM: usize = 64;
const SLIDING_WINDOW: usize = 16;
const RMS_EPS: f32 = 1.0e-5;
const FINAL_SOFTCAP: f32 = 30.0;
const LAYER_SCALARS: [f32; NUM_LAYERS] = [0.95, 1.05, 0.90, 1.10];
const PARITY_TOL: f32 = 1.0e-4;

struct LiveWorkerNode {
    addr: SocketAddr,
    state: Arc<AppState>,
    stop_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl LiveWorkerNode {
    async fn spawn(backend: Arc<dyn InferenceBackend>, mut cfg: ServeConfig) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        "127.0.0.1".clone_into(&mut cfg.host);
        cfg.port = addr.port();
        let state = Arc::new(AppState::new(backend, cfg));
        let app = build_router(Arc::clone(&state));
        let (tx, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let srv = axum::serve(listener, app).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "shutdown channel dropped");
                }
            });
            if let Err(err) = srv.await {
                tracing::debug!(error = %err, "LiveWorkerNode exited");
            }
        });
        Ok(Self {
            addr,
            state,
            stop_tx: Some(tx),
            task: Some(task),
        })
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for LiveWorkerNode {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("LiveWorkerNode already stopped");
        }
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

fn usize_to_f32(val: usize) -> f32 {
    let [lo, hi, ..] = val.min(usize::from(u16::MAX)).to_le_bytes();
    f32::from(u16::from_le_bytes([lo, hi]))
}

fn make_analytic_qlin(out_f: usize, in_f: usize, phase: f32, scale_boost: f32) -> QuantLinear {
    let words_per_row = in_f.div_euclid(8);
    let groups_per_row = in_f.div_euclid(QUANT_GROUP_SIZE);
    let w_q: Vec<u32> = (0..out_f.saturating_mul(words_per_row))
        .map(|idx| {
            let mut packed = 0_u32;
            for nib in 0_u8..8 {
                let sample = (usize_to_f32(idx).mul_add(8.0, f32::from(nib)) * 0.317 + phase).sin();
                let scaled = (sample.mul_add(0.5, 0.5) * 15.0).round().clamp(0.0, 15.0);
                let mut q = 0_u32;
                for candidate in 0_u8..=15 {
                    if (scaled - f32::from(candidate)).abs() <= 0.5 {
                        q = u32::from(candidate);
                        break;
                    }
                }
                packed |= q << (u32::from(nib) * 4);
            }
            packed
        })
        .collect();
    let base_scale = (scale_boost / usize_to_f32(in_f.max(1)).sqrt()).max(1.0e-4);
    let mut scales = Vec::with_capacity(out_f.saturating_mul(groups_per_row));
    let mut biases = Vec::with_capacity(out_f.saturating_mul(groups_per_row));
    for g in 0..out_f.saturating_mul(groups_per_row) {
        let jitter =
            (usize_to_f32(g).mul_add(0.43, phase).cos().mul_add(0.5, 0.5)).mul_add(0.50, 0.75);
        let s = base_scale * jitter;
        scales.push(flm_engine::bf16::from_f32(s));
        biases.push(flm_engine::bf16::from_f32(-7.5 * s));
    }
    QuantLinear::new(in_f, out_f, QUANT_GROUP_SIZE, w_q, scales, biases)
}

fn make_analytic_norm(dim: usize, phase: f32) -> RmsNorm {
    let weight: Vec<f32> = (0..dim)
        .map(|i| {
            usize_to_f32(i)
                .mul_add(0.29, phase)
                .cos()
                .mul_add(0.25, 1.0)
        })
        .collect();
    RmsNorm::new(dim, RMS_EPS, weight)
}

fn build_gemma4_test_model() -> TestResult<Model> {
    let dev = select_compute_device(DevicePreference::Cpu)?;
    let cfg_json = format!(
        r#"{{
            "architectures": ["Gemma4ForCausalLM"],
            "model_type": "gemma4_text",
            "hidden_size": {HIDDEN_DIM},
            "num_hidden_layers": {NUM_LAYERS},
            "vocab_size": {VOCAB_SIZE},
            "intermediate_size": {INTERMEDIATE_DIM},
            "num_attention_heads": {NUM_HEADS},
            "num_key_value_heads": {NUM_KV_HEADS},
            "head_dim": {SLIDING_HEAD_DIM},
            "global_head_dim": {FULL_HEAD_DIM},
            "sliding_window": {SLIDING_WINDOW},
            "num_kv_shared_layers": 2,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            "max_position_embeddings": 128,
            "rms_norm_eps": {RMS_EPS},
            "final_logit_softcapping": {FINAL_SOFTCAP},
            "tie_word_embeddings": true
        }}"#
    );
    let mut cfg = ModelConfig::from_json_str(
        &flm_testkit::TinyModelSpec {
            num_layers: NUM_LAYERS,
            num_experts: 2,
            hidden_size: HIDDEN_DIM,
            intermediate_size: INTERMEDIATE_DIM,
            group_size: QUANT_GROUP_SIZE,
            vocab_size: VOCAB_SIZE,
        }
        .config_json_string(),
    )?;
    cfg.num_attention_heads = NUM_HEADS;
    cfg.num_key_value_heads = NUM_KV_HEADS;
    cfg.head_dim = SLIDING_HEAD_DIM;
    cfg.max_position_embeddings = 128;
    cfg.tie_word_embeddings = true;

    let raw_json: serde_json::Value = serde_json::from_str(&cfg_json)?;
    let spec = ArchRegistry::resolve(None, &raw_json)?.spec(&raw_json)?;

    let mut plans = Vec::with_capacity(NUM_LAYERS);
    let mut layers = Vec::with_capacity(NUM_LAYERS);
    let mut ext_layers = Vec::with_capacity(NUM_LAYERS);
    for (l, &scalar) in LAYER_SCALARS.iter().enumerate() {
        let p = usize_to_f32(l) * std::f32::consts::PI;
        let is_full = l % 2 == 1;
        let head_dim = if is_full {
            FULL_HEAD_DIM
        } else {
            SLIDING_HEAD_DIM
        };
        let kv_shared_from = match l {
            2 => Some(0),
            3 => Some(1),
            _ => None,
        };
        let plan = spec.layers.get(l).copied().unwrap_or_else(|| LayerPlan {
            layer_idx: LayerIdx::new(l),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(u16::from(is_full)),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        });
        plans.push(plan);

        let (k_proj, v_proj, k_norm) = if kv_shared_from.is_none() {
            (
                make_analytic_qlin(NUM_KV_HEADS * head_dim, HIDDEN_DIM, p + 0.2, 0.35),
                make_analytic_qlin(NUM_KV_HEADS * head_dim, HIDDEN_DIM, p + 0.3, 0.35),
                Some(make_analytic_norm(head_dim, p + 1.2)),
            )
        } else {
            (
                QuantLinear::zeros_with_group_size(
                    HIDDEN_DIM,
                    NUM_KV_HEADS * head_dim,
                    QUANT_GROUP_SIZE,
                ),
                QuantLinear::zeros_with_group_size(
                    HIDDEN_DIM,
                    NUM_KV_HEADS * head_dim,
                    QUANT_GROUP_SIZE,
                ),
                None,
            )
        };
        let gqa = GqaAttention::new(
            GqaConfig {
                num_heads: NUM_HEADS,
                num_kv_heads: NUM_KV_HEADS,
                head_dim,
                softcap: 0.0,
                sliding_window: if is_full { 0 } else { SLIDING_WINDOW },
                rope_theta: if is_full { 1_000_000.0 } else { 10_000.0 },
                rope_style: RopeStyle::Neox,
                attn_output_gate: false,
                partial_rotary_factor: FULL_ROTARY_FACTOR,
            },
            GqaProjections {
                q_proj: make_analytic_qlin(NUM_HEADS * head_dim, HIDDEN_DIM, p + 0.1, 0.35),
                k_proj,
                v_proj,
                o_proj: make_analytic_qlin(HIDDEN_DIM, NUM_HEADS * head_dim, p + 0.4, 0.35),
                q_norm: Some(make_analytic_norm(head_dim, p + 1.1)),
                k_norm,
            },
        )
        .with_gemma4_options(RMS_EPS, is_full.then_some(0.25));
        let mlp = DenseMlp::new(
            make_analytic_qlin(INTERMEDIATE_DIM, HIDDEN_DIM, p + 0.5, 0.35),
            make_analytic_qlin(INTERMEDIATE_DIM, HIDDEN_DIM, p + 0.6, 0.35),
            make_analytic_qlin(HIDDEN_DIM, INTERMEDIATE_DIM, p + 0.7, 0.35),
        )
        .with_geglu(true);
        layers.push(DecoderLayer {
            layer_idx: LayerIdx::new(l),
            plan,
            input_layernorm: make_analytic_norm(HIDDEN_DIM, p + 1.3),
            post_self_attn_layernorm: None,
            attention: AttentionModule::Gqa(gqa),
            post_attention_layernorm: make_analytic_norm(HIDDEN_DIM, p + 1.4),
            post_feedforward_layernorm: None,
            mlp: MlpModule::Dense(Box::new(mlp)),
            prerouter: None,
        });
        ext_layers.push(Gemma4LayerExt {
            pre_feedforward_layernorm: make_analytic_norm(HIDDEN_DIM, p + 1.5),
            post_feedforward_layernorm: make_analytic_norm(HIDDEN_DIM, p + 1.6),
            kv_shared_from,
            per_layer_input_gate: Some(make_analytic_qlin(PLE_DIM, HIDDEN_DIM, p + 0.8, 0.45)),
            per_layer_projection: Some(make_analytic_qlin(HIDDEN_DIM, PLE_DIM, p + 0.9, 0.45)),
            post_per_layer_input_norm: Some(make_analytic_norm(HIDDEN_DIM, p + 1.7)),
            layer_scalar: Some(scalar),
        });
    }

    let embed_head = make_analytic_qlin(VOCAB_SIZE, HIDDEN_DIM, 9.1, 0.40);
    let embed_scale = f32::from(u16::try_from(HIDDEN_DIM)?).sqrt();
    Ok(Model::new(
        dev,
        cfg,
        plans,
        embed_head.clone(),
        layers,
        make_analytic_norm(HIDDEN_DIM, 9.2),
        embed_head,
    )
    .with_spec(spec)
    .with_gemma4_ext(Gemma4ModelExt {
        embed_scale,
        final_logit_softcap: Some(FINAL_SOFTCAP),
        per_layer_embed: Some(Gemma4PerLayerInput {
            ple_dim: PLE_DIM,
            num_layers: NUM_LAYERS,
            embed_tokens_per_layer: make_analytic_qlin(VOCAB_SIZE, NUM_LAYERS * PLE_DIM, 9.3, 0.45),
            per_layer_model_projection: make_analytic_qlin(
                NUM_LAYERS * PLE_DIM,
                HIDDEN_DIM,
                9.4,
                0.45,
            ),
            per_layer_projection_norm: make_analytic_norm(PLE_DIM, 9.5),
        }),
        layers: ext_layers,
    }))
}

fn build_sparse_gemma4_worker(full: &Model, start: usize, end: usize) -> TestResult<Model> {
    let mut worker = build_gemma4_test_model()?;
    for (idx, (layer, plan)) in worker.layers.iter_mut().zip(full.plans.iter()).enumerate() {
        if idx < start || idx >= end {
            *layer = DecoderLayer::inactive_placeholder(plan, &full.config);
        }
    }
    worker.word_embeddings = QuantLinear::zeros_with_group_size(0, 0, QUANT_GROUP_SIZE);
    worker.lm_head = QuantLinear::zeros_with_group_size(0, 0, QUANT_GROUP_SIZE);
    worker.norm = RmsNorm::empty_placeholder(RMS_EPS);
    if let Some(ref ext_arc) = worker.gemma4_ext {
        let mut stripped = (**ext_arc).clone();
        stripped.per_layer_embed = None;
        for (idx, layer_ext) in stripped.layers.iter_mut().enumerate() {
            if idx < start || idx >= end {
                layer_ext.per_layer_input_gate = None;
                layer_ext.per_layer_projection = None;
                layer_ext.post_per_layer_input_norm = None;
                layer_ext.layer_scalar = None;
            }
        }
        worker.gemma4_ext = Some(Arc::new(stripped));
    }
    Ok(worker)
}

fn assert_logits_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let mut max_diff = 0.0_f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite() && w.is_finite(), "{label}: non-finite");
        max_diff = max_diff.max((g - w).abs());
    }
    assert!(
        max_diff <= PARITY_TOL,
        "{label}: max_abs_diff {max_diff} > {PARITY_TOL}"
    );
    assert_eq!(
        argmax_logits(got),
        argmax_logits(want),
        "{label}: greedy argmax diverged"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_gemma4_4p_live_ws_direct_ws_chain_and_http_ring_parity() -> TestResult {
    let full = Arc::new(build_gemma4_test_model()?);
    let policy = derive_policy_for_model(&full, MemoryPressure::Normal, &MemoryConfig::default())?;

    // Compute monolithic single-node reference across prefill, decode, rollback, and reset.
    let prompt = [4_u32, 13, 29, 8];
    let mut ref_sess = SessionState::for_model_with_policy(&full, &policy);
    ref_sess.configure_iswa_ring_layouts(&full, 0, false);
    let mut ref_prefill = vec![0.0_f32; VOCAB_SIZE];
    full.forward(&prompt, &mut ref_sess.model_state, &mut ref_prefill)?;
    let tok1 = argmax_logits(&ref_prefill);
    let mut ref_dec1 = vec![0.0_f32; VOCAB_SIZE];
    full.forward(&[tok1], &mut ref_sess.model_state, &mut ref_dec1)?;
    let tok2 = argmax_logits(&ref_dec1);
    let mut ref_dec2 = vec![0.0_f32; VOCAB_SIZE];
    full.forward(&[tok2], &mut ref_sess.model_state, &mut ref_dec2)?;

    let mut fresh_sess = SessionState::for_model_with_policy(&full, &policy);
    fresh_sess.configure_iswa_ring_layouts(&full, 0, false);
    let fresh_prompt = [17_u32, 3, 41];
    let mut ref_reset = vec![0.0_f32; VOCAB_SIZE];
    full.forward(&fresh_prompt, &mut fresh_sess.model_state, &mut ref_reset)?;

    // Spawn Phone 0 return receiver + 3 live sparse Axum workers (layers 1..2, 2..3, 3..4).
    let phone0 = LiveWorkerNode::spawn(
        Arc::new(MockBackend::new("phone0-return")),
        ServeConfig::default(),
    )
    .await?;
    let phone0_peer = ClusterPeerConfig {
        name: "phone-00".to_owned(),
        url: phone0.base_url(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles {
            request_routing: true,
            layer_range_worker: false,
            mcp_tools: false,
        },
        layer_range: None,
    };

    // Bind in reverse (tail -> mid -> entry) so each worker's [placement.peers] allows its neighbor.
    let mut workers: Vec<LiveWorkerNode> = Vec::with_capacity(3);
    let mut next_peer_cfg: Option<ClusterPeerConfig> = None;
    for l in (1..NUM_LAYERS).rev() {
        let sparse_model = Arc::new(build_sparse_gemma4_worker(&full, l, l + 1)?);
        let exec = Arc::new(LocalLayerRangeExecutor::new(
            sparse_model,
            LayerRange {
                start: l,
                end: l + 1,
                device: 0,
            },
            policy.clone(),
        )?);
        let serving = Arc::new(LayerRangeServingBackend::new(
            Arc::new(MockBackend::new(&format!("gemma4-worker-{l}"))),
            exec,
        ));
        let mut peer_list = vec![phone0_peer.clone()];
        if let Some(ref downstream) = next_peer_cfg {
            peer_list.push(downstream.clone());
        }
        let cfg = ServeConfig {
            cluster_peers: peer_list,
            ..ServeConfig::default()
        };
        let node = LiveWorkerNode::spawn(serving, cfg).await?;
        next_peer_cfg = Some(ClusterPeerConfig {
            name: format!("phone-{l:02}"),
            url: node.base_url(),
            token_ref: None,
            tls_cert_fp: None,
            roles: ClusterPeerRoles::pipeline_only(),
            layer_range: Some(LayerRangeSpec {
                start: l,
                end: l + 1,
            }),
        });
        workers.push(node);
    }
    workers.reverse();
    let remote_peers: Vec<ClusterPeerConfig> = workers
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let l = i + 1;
            ClusterPeerConfig {
                name: format!("phone-{l:02}"),
                url: node.base_url(),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: Some(LayerRangeSpec {
                    start: l,
                    end: l + 1,
                }),
            }
        })
        .collect();

    let return_ep = DirectReturnEndpoint::new(
        format!("ws://{}{}", phone0.addr, LAYER_RANGE_RETURN_PATH),
        None,
        Arc::clone(&phone0.state.direct_return_registry),
    )?;

    // Exercise ALL THREE wire transports (`BinaryDirect`, `BinaryChain`, `Http`) across both
    // `Ring` and `Star` topologies!
    let cases = [
        (
            "ws-binary-direct-ring",
            RingTransportMode::BinaryDirect,
            PipelineTopology::Ring,
        ),
        (
            "ws-binary-chain-ring",
            RingTransportMode::BinaryChain,
            PipelineTopology::Ring,
        ),
        ("http-ring", RingTransportMode::Http, PipelineTopology::Ring),
        ("http-star", RingTransportMode::Http, PipelineTopology::Star),
    ];
    for (label, transport, topology) in cases {
        let placement = PlacementConfig {
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: WireActivationDType::F32,
            topology,
            ring_transport: transport,
            peers: remote_peers.clone(),
            ..PlacementConfig::default()
        };
        let tel = Arc::new(BinaryRingTelemetry::new());
        let full_c = Arc::clone(&full);
        let policy_c = policy.clone();
        let return_ep_c = return_ep.clone();
        let tel_c = Arc::clone(&tel);
        let full_ref_prefill = ref_prefill.clone();
        let full_ref_dec1 = ref_dec1.clone();
        let full_ref_dec2 = ref_dec2.clone();
        let full_ref_reset = ref_reset.clone();
        let label_owned = label.to_owned();
        let handle = std::thread::spawn(move || -> TestResult {
            let mut pipe = build_layer_range_pipeline_with_return(
                full_c,
                &policy_c,
                &placement,
                Some(ActivationDType::F32),
                Some(&return_ep_c),
                Some(tel_c),
            )?
            .with_session_id(format!("sess-{label_owned}"));
            let mut logits = vec![0.0_f32; VOCAB_SIZE];
            pipe.forward_prefill_pipelined(&prompt, 2, &mut logits)?;
            assert_logits_close(
                &format!("{label_owned} prefill"),
                &logits,
                &full_ref_prefill,
            );

            pipe.forward_step(tok1, &mut logits)?;
            assert_logits_close(&format!("{label_owned} decode1"), &logits, &full_ref_dec1);

            pipe.forward_step(tok2, &mut logits)?;
            assert_logits_close(&format!("{label_owned} decode2"), &logits, &full_ref_dec2);

            pipe.begin_sequence();
            pipe.forward(&fresh_prompt, &mut logits)?;
            assert_logits_close(&format!("{label_owned} reset"), &logits, &full_ref_reset);
            drop(pipe);
            Ok(())
        });
        tokio::task::spawn_blocking(move || handle.join())
            .await?
            .map_err(|_panic| "gemma4 4p parity thread panicked")??;

        let snap = tel.snapshot();
        match transport {
            RingTransportMode::BinaryDirect => {
                assert!(
                    snap.direct_return_frames > 0,
                    "{label}: expected direct_return WS frames"
                );
            }
            RingTransportMode::BinaryChain => {
                assert!(
                    snap.ws_chained_result_frames > 0,
                    "{label}: expected ws_chained WS frames"
                );
            }
            RingTransportMode::Http => {
                assert!(
                    snap.http_fallback_requests > 0,
                    "{label}: expected HTTP transport frames"
                );
            }
            RingTransportMode::Auto => {}
        }
    }

    drop(workers);
    drop(phone0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_non_gemma4_wire_backwards_compatibility_zero_aux_overhead() -> TestResult {
    let dev = select_compute_device(DevicePreference::Cpu)?;
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = 2;
    cfg.layer_group_size = 1;
    cfg.hidden_size = HIDDEN_DIM;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.vocab_size = VOCAB_SIZE;
    cfg.max_position_embeddings = 64;
    let model = Arc::new(build_seeded_random_model(dev, &cfg, 0x203F_8888));
    let policy = derive_policy_for_model(&model, MemoryPressure::Normal, &MemoryConfig::default())?;
    let exec = Arc::new(LocalLayerRangeExecutor::new(
        Arc::clone(&model),
        LayerRange {
            start: 0,
            end: 2,
            device: 0,
        },
        policy,
    )?);
    let serving = Arc::new(LayerRangeServingBackend::new(
        Arc::new(MockBackend::new("non-gemma4-worker")),
        exec,
    ));
    let worker = LiveWorkerNode::spawn(serving, ServeConfig::default()).await?;

    // Send a legacy HTTP request with NO `x-flm-aux-bytes` header and verify response omits it too.
    let mut body = Vec::new();
    ActivationDType::F32.encode(&vec![0.25_f32; HIDDEN_DIM], &mut body);
    let url = format!("{}{}", worker.base_url(), LAYER_RANGE_FORWARD_PATH);
    let client = reqwest::Client::new();
    let resp = client
        .post(&url)
        .header(reqwest::header::CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_BATCH_TOKENS, "1")
        .header(HEADER_HIDDEN_SIZE, HIDDEN_DIM.to_string())
        .header(HEADER_START_LAYER, "0")
        .header(HEADER_END_LAYER, "2")
        .header(HEADER_SEQ_POS, "0")
        .body(body)
        .send()
        .await?;
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    assert!(
        resp.headers().get(HEADER_FLM_AUX_BYTES).is_none(),
        "non-Gemma-4 response must omit x-flm-aux-bytes for backwards compatibility"
    );
    let resp_bytes = resp.bytes().await?;
    assert_eq!(
        resp_bytes.len(),
        ActivationDType::F32.wire_byte_len(HIDDEN_DIM)
    );
    drop(worker);
    Ok(())
}

#[derive(Debug)]
struct SlowDelayExecutor {
    range: LayerRange,
    delay: Duration,
    calls: Arc<AtomicUsize>,
}

impl LayerRangeExecutor for SlowDelayExecutor {
    fn served_range(&self) -> LayerRange {
        self.range
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        std::thread::sleep(self.delay);
        Ok(RemoteLayerRangeResponse {
            start_layer: req.start_layer,
            end_layer: req.end_layer,
            device: self.range.device,
            hidden_state: req.hidden_state.clone(),
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_r_placement_worker_request_timeout_secs_wires_into_production_bootstrap() -> TestResult
{
    let dev = select_compute_device(DevicePreference::Cpu)?;
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = 2;
    cfg.layer_group_size = 1;
    cfg.hidden_size = HIDDEN_DIM;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 16;
    cfg.vocab_size = VOCAB_SIZE;
    cfg.max_position_embeddings = 64;
    let model = Arc::new(build_seeded_random_model(dev, &cfg, 0x203F_7777));
    let policy = derive_policy_for_model(&model, MemoryPressure::Normal, &MemoryConfig::default())?;

    let calls = Arc::new(AtomicUsize::new(0));
    let slow_exec = Arc::new(SlowDelayExecutor {
        range: LayerRange {
            start: 1,
            end: 2,
            device: 0,
        },
        delay: Duration::from_millis(1_300),
        calls: Arc::clone(&calls),
    });
    let serving = Arc::new(LayerRangeServingBackend::new(
        Arc::new(MockBackend::new("slow-worker")),
        slow_exec,
    ));
    let worker = LiveWorkerNode::spawn(serving, ServeConfig::default()).await?;

    // 1. Tight canonical `[placement].worker_request_timeout_secs = 1` times out cleanly on a 1.3s worker.
    let short_placement: PlacementConfig = serde_json::from_str(&format!(
        r#"{{
            "routing_mode": "layer_range_pipeline",
            "ring_transport": "binary_chain",
            "worker_request_timeout_secs": 1,
            "peers": [{{
                "name": "slow-phone",
                "url": "{}",
                "roles": {{ "request_routing": false, "layer_range_worker": true, "mcp_tools": false }},
                "layer_range": "1..2"
            }}]
        }}"#,
        worker.base_url()
    ))?;
    short_placement.validate()?;
    let short_model = Arc::clone(&model);
    let short_policy = policy.clone();
    let short_placement_c = short_placement.clone();
    let short_handle = std::thread::spawn(move || {
        let mut short_pipe = build_layer_range_pipeline_with_return(
            short_model,
            &short_policy,
            &short_placement_c,
            Some(ActivationDType::F32),
            None,
            None,
        )?;
        let mut logits = vec![0.0_f32; VOCAB_SIZE];
        let res = short_pipe.forward(&[1], &mut logits);
        drop(short_pipe);
        res
    });
    let short_res = tokio::task::spawn_blocking(move || short_handle.join())
        .await?
        .map_err(|_panic| "short timeout thread panicked")?;
    assert!(
        short_res.is_err(),
        "worker_request_timeout_secs = 1 must enforce 1s timeout on 1.3s worker"
    );

    // 2. Generous `[placement].worker_request_timeout_secs = 5` completes cleanly.
    let generous_placement = PlacementConfig {
        worker_request_timeout_secs: Some(5),
        ..short_placement
    };
    generous_placement.validate()?;
    let gen_model = Arc::clone(&model);
    let gen_policy = policy.clone();
    let generous_handle = std::thread::spawn(move || {
        let mut generous_pipe = build_layer_range_pipeline_with_return(
            gen_model,
            &gen_policy,
            &generous_placement,
            Some(ActivationDType::F32),
            None,
            None,
        )?;
        let mut logits = vec![0.0_f32; VOCAB_SIZE];
        generous_pipe.forward(&[1], &mut logits)?;
        drop(generous_pipe);
        Ok::<Vec<f32>, flm_common::Error>(logits)
    });
    let generous_res = tokio::task::spawn_blocking(move || generous_handle.join())
        .await?
        .map_err(|_panic| "generous timeout thread panicked")??;
    assert!(generous_res.iter().all(|v| v.is_finite()));
    assert!(calls.load(Ordering::Relaxed) >= 2);
    drop(worker);
    Ok(())
}
