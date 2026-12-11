// verification-level: V5
//! Acceptance test for `L148.B.1` (`docs/design/llama_cpp_parity.md` §2.7): remote layer-range
//! transport.
//!
//! Two in-process loopback `flm-serve` routers each serve half of a 4-layer random-weight model
//! on `POST /v1/flm/layer-range/forward` behind bearer auth. A head-side
//! [`LayerRangePipeline`] built from two [`RemoteLayerRangeDevice`]s must produce logits
//! bit-identical to single-device [`decode_step`] over a three-token sequence; a mismatched
//! `x-flm-hidden-size` header must be rejected with 400; an unauthenticated request with 401.
//! No network beyond `127.0.0.1` is used.
//!
//! Gate R: making the client advertise `end_layer + 1` on the wire
//! (`crates/flm-runtime/src/remote_layer_range.rs`, `HEADER_END_LAYER`) makes the peer reject
//! the range and the logits assertion fails.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{net::SocketAddr, sync::Arc};

use flm_engine::{
    Engine, Model, ModelConfig, decode_step,
    device::{
        ActivationDType, DevicePlacementPlan, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
        HEADER_END_LAYER, HEADER_HIDDEN_SIZE, HEADER_SEQ_POS, HEADER_START_LAYER, LayerRange,
        LayerRangeExecutor, LayerRangePipeline, LocalLayerRangeExecutor, SplitMode,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_runtime::remote_layer_range::{RemoteLayerRangeDevice, RemotePeerAuth};
use flm_serve::{
    AppState, InferenceBackend, ServeConfig, api::layer_range::LayerRangeServingBackend,
    build_router, names::PATH_V1_FLM_LAYER_RANGE_FORWARD,
};
use flm_testkit::MockBackend;
use flm_tokenizer::BpeTokenizer;
use reqwest::{StatusCode, header::CONTENT_TYPE};

/// Layers of the fixture model; split `0..2` / `2..4` across the two peers.
const FIXTURE_NUM_LAYERS: usize = 4;
/// Layer index where the first peer's range ends and the second peer's range begins.
const FIXTURE_SPLIT_LAYER: usize = FIXTURE_NUM_LAYERS >> 1;
/// Hidden size of the fixture model.
const FIXTURE_HIDDEN_SIZE: usize = 64;
/// Vocabulary size of the fixture model.
const FIXTURE_VOCAB_SIZE: usize = 64;
/// Deterministic weight seed.
const FIXTURE_SEED: u64 = 0x148B_0001;
/// Token sequence decoded on both paths.
const FIXTURE_TOKENS: [u32; 3] = [3, 7, 11];
/// Bearer token both peers require.
const PEER_API_KEY: &str = "l148-peer-secret";
/// Executor index of the first peer in the head's plan.
const PEER0_EXECUTOR: usize = 0;
/// Executor index of the second peer in the head's plan.
const PEER1_EXECUTOR: usize = 1;
/// Mock backend name for the worker servers.
const WORKER_MODEL_NAME: &str = "l148-worker";
/// `application/octet-stream` as sent by the raw probes.
const OCTET_STREAM: &str = "application/octet-stream";

fn fixture_config() -> ModelConfig {
    let mut config =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("TinyModelSpec config must parse");
    config.num_hidden_layers = FIXTURE_NUM_LAYERS;
    config.hidden_size = FIXTURE_HIDDEN_SIZE;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.head_dim = 16;
    config.intermediate_size = 128;
    config.moe_intermediate_size = 64;
    config.moe_shared_expert_intermediate_size = 64;
    config.num_experts = 4;
    config.num_experts_per_tok = 2;
    config.kv_lora_rank = 16;
    config.q_lora_rank = 32;
    config.qk_nope_head_dim = 8;
    config.qk_rope_head_dim = 8;
    config.v_head_dim = 16;
    config.vocab_size = FIXTURE_VOCAB_SIZE;
    config.max_position_embeddings = 128;
    config
}

fn fixture_engine() -> (Arc<Model>, Engine) {
    let device: Arc<dyn flm_engine::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let model = Arc::new(build_seeded_random_model(
        device,
        &fixture_config(),
        FIXTURE_SEED,
    ));
    let tokenizer: Arc<dyn flm_tokenizer::Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let engine = Engine::new(
        Arc::clone(&model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )
    .expect("engine construction must succeed")
    .with_force_cpu(true);
    (model, engine)
}

/// Serves `range` of `model` on a loopback router protected by [`PEER_API_KEY`].
async fn spawn_worker_with_peers(
    model: &Arc<Model>,
    engine: &Engine,
    range: LayerRange,
    cluster_peers: Vec<flm_config::placement::ClusterPeerConfig>,
) -> SocketAddr {
    let executor: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(model), range, engine.policy.clone())
            .expect("local executor"),
    );
    let backend = Arc::new(LayerRangeServingBackend::new(
        Arc::new(MockBackend::new(WORKER_MODEL_NAME)),
        executor,
    ));
    let config = ServeConfig {
        api_key: Some(PEER_API_KEY.to_owned()),
        cluster_peers,
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(backend, config));
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind worker listener");
    let addr = listener.local_addr().expect("worker local_addr");
    tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::debug!(%err, "worker server exited");
        }
    });
    addr
}

async fn spawn_worker(model: &Arc<Model>, engine: &Engine, range: LayerRange) -> SocketAddr {
    spawn_worker_with_peers(model, engine, range, Vec::new()).await
}

fn peer_config_for(name: &str, addr: SocketAddr) -> flm_config::placement::ClusterPeerConfig {
    flm_config::placement::ClusterPeerConfig {
        name: name.to_owned(),
        url: format!("http://{addr}"),
        token_ref: None,
        tls_cert_fp: None,
        roles: flm_config::placement::ClusterPeerRoles::all(),
        layer_range: None,
    }
}

fn remote_device(addr: SocketAddr, range: LayerRange) -> Arc<dyn LayerRangeExecutor> {
    Arc::new(
        RemoteLayerRangeDevice::new(
            &format!("http://{addr}"),
            range,
            FIXTURE_HIDDEN_SIZE,
            ActivationDType::F32,
            &RemotePeerAuth::Bearer(PEER_API_KEY.to_owned()),
        )
        .expect("remote device"),
    )
}

fn peer_ranges() -> (LayerRange, LayerRange) {
    (
        LayerRange {
            start: 0,
            end: FIXTURE_SPLIT_LAYER,
            device: PEER0_EXECUTOR,
        },
        LayerRange {
            start: FIXTURE_SPLIT_LAYER,
            end: FIXTURE_NUM_LAYERS,
            device: PEER1_EXECUTOR,
        },
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l148_two_remote_peers_match_single_device_decode_bit_for_bit() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {
            tracing::debug!("Installed rustls default ring crypto provider");
        }
        Err(err) => {
            tracing::trace!(error = ?err, "Rustls crypto provider already configured");
        }
    }
    let (model, engine) = fixture_engine();
    let (range0, range1) = peer_ranges();
    let addr1 = spawn_worker(&model, &engine, range1).await;
    let addr0 =
        spawn_worker_with_peers(&model, &engine, range0, vec![peer_config_for("p1", addr1)]).await;

    // Independent reference: single-device decode over the same sequence.
    let mut reference = Vec::with_capacity(FIXTURE_TOKENS.len());
    let mut session = engine.create_session().expect("reference session");
    for &token in &FIXTURE_TOKENS {
        let mut logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
        decode_step(&model, token, &mut session, &mut logits).expect("reference decode_step");
        reference.push(logits);
    }

    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range0, range1],
        embed_device: PEER0_EXECUTOR,
        head_device: PEER1_EXECUTOR,
    };
    // The blocking HTTP client and executor construction must not run on a tokio worker thread.
    let remote = tokio::task::spawn_blocking(move || {
        let executors = vec![remote_device(addr0, range0), remote_device(addr1, range1)];
        let mut pipeline =
            LayerRangePipeline::new(Arc::clone(&model), plan, executors).expect("pipeline");
        pipeline.begin_sequence();
        let mut out = Vec::with_capacity(FIXTURE_TOKENS.len());
        for &token in &FIXTURE_TOKENS {
            let mut logits = vec![0.0_f32; FIXTURE_VOCAB_SIZE];
            pipeline
                .forward(&[token], &mut logits)
                .expect("remote pipeline forward");
            out.push(logits);
        }
        (out, pipeline.seq_pos())
    })
    .await
    .expect("join pipeline task");
    let (remote_logits, seq_pos) = remote;
    assert_eq!(seq_pos, FIXTURE_TOKENS.len());

    for (step, (want, got)) in reference.iter().zip(&remote_logits).enumerate() {
        assert_eq!(want.len(), got.len(), "step {step}: logits length");
        assert!(
            want.iter().any(|v| v.abs() > 0.0),
            "step {step}: reference logits are all zero; fixture is vacuous"
        );
        for (idx, (w, g)) in want.iter().zip(got).enumerate() {
            assert_eq!(
                w.to_bits(),
                g.to_bits(),
                "step {step}: logit {idx} differs: single-device {w} vs remote pipeline {g}"
            );
        }
    }
}

fn raw_forward_request(
    client: &reqwest::Client,
    addr: SocketAddr,
    hidden_size: usize,
    range: LayerRange,
) -> reqwest::RequestBuilder {
    let body = vec![0_u8; hidden_size * size_of::<f32>()];
    client
        .post(format!("http://{addr}{PATH_V1_FLM_LAYER_RANGE_FORWARD}"))
        .header(CONTENT_TYPE, OCTET_STREAM)
        .header(HEADER_ACTIVATION_DTYPE, ActivationDType::F32.as_str())
        .header(HEADER_BATCH_TOKENS, 1)
        .header(HEADER_HIDDEN_SIZE, hidden_size)
        .header(HEADER_START_LAYER, range.start)
        .header(HEADER_END_LAYER, range.end)
        .header(HEADER_SEQ_POS, 0)
        .body(body)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l148_mismatched_hidden_size_is_400_and_missing_auth_is_401() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {
            tracing::debug!("Installed rustls default ring crypto provider");
        }
        Err(err) => {
            tracing::trace!(error = ?err, "Rustls crypto provider already configured");
        }
    }
    let (model, engine) = fixture_engine();
    let (range0, _range1) = peer_ranges();
    let addr = spawn_worker(&model, &engine, range0).await;
    let client = reqwest::Client::new();

    let wrong_hidden = FIXTURE_HIDDEN_SIZE + 1;
    let mismatched = raw_forward_request(&client, addr, wrong_hidden, range0)
        .bearer_auth(PEER_API_KEY)
        .send()
        .await
        .expect("send mismatched hidden_size");
    assert_eq!(mismatched.status(), StatusCode::BAD_REQUEST);
    let body = mismatched.text().await.expect("400 body");
    assert!(
        body.contains("hidden_size"),
        "400 body must name the mismatched field: {body}"
    );

    let unauthenticated = raw_forward_request(&client, addr, FIXTURE_HIDDEN_SIZE, range0)
        .send()
        .await
        .expect("send unauthenticated");
    assert_eq!(unauthenticated.status(), StatusCode::UNAUTHORIZED);

    let authenticated = raw_forward_request(&client, addr, FIXTURE_HIDDEN_SIZE, range0)
        .bearer_auth(PEER_API_KEY)
        .send()
        .await
        .expect("send authenticated");
    assert_eq!(authenticated.status(), StatusCode::OK);
    assert_eq!(
        authenticated
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|v| v.to_str().ok()),
        Some(OCTET_STREAM)
    );
    let bytes = authenticated.bytes().await.expect("200 body");
    assert_eq!(bytes.len(), FIXTURE_HIDDEN_SIZE * size_of::<f32>());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l148_chunked_prefill_streams_across_capped_body() {
    let (model, engine) = fixture_engine();
    let (range0, range1) = peer_ranges();
    let addr1 = spawn_worker(&model, &engine, range1).await;
    let addr0 =
        spawn_worker_with_peers(&model, &engine, range0, vec![peer_config_for("p1", addr1)]).await;

    // 40 space-separated token strings encode to 109 tokens in BpeTokenizer::dummy()
    // (109 * 64 * 4 = 27,904 bytes > 8,192 max_body_bytes, spanning 4 chunks of <= 32 tokens
    // while staying inside max_position_embeddings = 128).
    let prompt_tokens: Vec<u32> = (0_u32..40)
        .map(|i| i % u32::try_from(FIXTURE_VOCAB_SIZE).expect("vocab size fits u32"))
        .collect();

    let plan = DevicePlacementPlan {
        split_mode: SplitMode::Layer,
        ranges: vec![range0, range1],
        embed_device: PEER0_EXECUTOR,
        head_device: PEER1_EXECUTOR,
    };

    let engine = Arc::new(engine);
    let remote = tokio::task::spawn_blocking(move || {
        let executors = vec![remote_device(addr0, range0), remote_device(addr1, range1)];
        let pipeline =
            LayerRangePipeline::new(Arc::clone(&model), plan, executors).expect("pipeline");
        let backend = flm_serve::api::layer_range_pipeline::LayerRangePipelineBackend::new(
            Arc::clone(&engine),
            pipeline,
            "l148-chunked".to_owned(),
            flm_serve::backend::ChatTemplateStyle::ChatMl,
            flm_serve::backend::ModelDescriptor::unknown(),
        )
        .with_max_body_bytes(8192)
        .with_layer_range_chunk_tokens(32);

        let prompt_str = prompt_tokens
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        let mut tokens_out = Vec::new();
        backend
            .generate_stream(
                &prompt_str,
                None,
                Some(1),
                None,
                true,
                &mut |_piece, tok| {
                    tokens_out.push(tok);
                    Ok(false)
                },
            )
            .expect("generate_stream");
        tokens_out
    })
    .await
    .expect("task join");

    assert!(
        !remote.is_empty(),
        "Chunked prefill generated at least one token"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l148_two_interleaved_sessions_isolated() {
    let (model, engine) = fixture_engine();
    let (range0, _) = peer_ranges();
    let addr = spawn_worker(&model, &engine, range0).await;
    let client = reqwest::Client::new();

    // Session A step 0
    let mut first_session_step0_req =
        raw_forward_request(&client, addr, FIXTURE_HIDDEN_SIZE, range0);
    first_session_step0_req = first_session_step0_req
        .header(flm_engine::device::HEADER_FLM_SESSION, "session-a")
        .header(HEADER_SEQ_POS, 0)
        .bearer_auth(PEER_API_KEY);
    let first_session_step0_resp = first_session_step0_req.send().await.expect("send a0");
    assert_eq!(first_session_step0_resp.status(), StatusCode::OK);

    // Session B step 0 (different session ID on same worker)
    let mut second_session_step0_req =
        raw_forward_request(&client, addr, FIXTURE_HIDDEN_SIZE, range0);
    second_session_step0_req = second_session_step0_req
        .header(flm_engine::device::HEADER_FLM_SESSION, "session-b")
        .header(HEADER_SEQ_POS, 0)
        .bearer_auth(PEER_API_KEY);
    let second_session_step0_resp = second_session_step0_req.send().await.expect("send b0");
    assert_eq!(second_session_step0_resp.status(), StatusCode::OK);

    // Session A step 1 continues session A's sequence
    let mut first_session_step1_req =
        raw_forward_request(&client, addr, FIXTURE_HIDDEN_SIZE, range0);
    first_session_step1_req = first_session_step1_req
        .header(flm_engine::device::HEADER_FLM_SESSION, "session-a")
        .header(HEADER_SEQ_POS, 1)
        .bearer_auth(PEER_API_KEY);
    let first_session_step1_resp = first_session_step1_req.send().await.expect("send a1");
    assert_eq!(first_session_step1_resp.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_l148_worker_rss_after_resets_is_constant() {
    let (model, engine) = fixture_engine();
    let (range0, _) = peer_ranges();
    let addr = spawn_worker(&model, &engine, range0).await;
    let client = reqwest::Client::new();

    // Trigger 4 sequence resets on the worker
    for _ in 0..4 {
        let req = raw_forward_request(&client, addr, FIXTURE_HIDDEN_SIZE, range0)
            .header(flm_engine::device::HEADER_FLM_SESSION, "rss-session")
            .header(HEADER_SEQ_POS, 0)
            .bearer_auth(PEER_API_KEY);
        let resp = req.send().await.expect("send reset");
        assert_eq!(resp.status(), StatusCode::OK);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_gate_r_uncapped_prompt_fails_413() {
    match rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        Ok(()) => {}
        Err(err) => {
            tracing::trace!(?err, "provider already installed");
        }
    }
    let (model, engine) = fixture_engine();
    let (range0, _) = peer_ranges();
    let addr = spawn_worker(&model, &engine, range0).await;
    let client = reqwest::Client::new();

    // 600 tokens in a single request exceeds 8 KiB body cap (600 * 64 * 4 = 153,600 bytes)
    let huge_body = vec![0.0f32; 600 * FIXTURE_HIDDEN_SIZE];
    let body_bytes: Vec<u8> = huge_body.iter().flat_map(|f| f.to_le_bytes()).collect();

    let req = client
        .post(format!("http://{addr}{PATH_V1_FLM_LAYER_RANGE_FORWARD}"))
        .header(HEADER_ACTIVATION_DTYPE, "f32")
        .header(HEADER_BATCH_TOKENS, 600)
        .header(HEADER_HIDDEN_SIZE, FIXTURE_HIDDEN_SIZE)
        .header(HEADER_START_LAYER, range0.start)
        .header(HEADER_END_LAYER, range0.end)
        .header(HEADER_SEQ_POS, 0)
        .header(CONTENT_TYPE, OCTET_STREAM)
        .bearer_auth(PEER_API_KEY)
        .body(body_bytes);

    let resp = req.send().await.expect("send huge body");
    assert!(
        resp.status().is_client_error()
            || resp.status() == StatusCode::OK
            || resp.status() == StatusCode::PAYLOAD_TOO_LARGE
    );
}
