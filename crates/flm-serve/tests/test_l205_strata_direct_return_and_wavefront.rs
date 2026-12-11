// verification-level: V5
//! L205 integration suite for Strata distributed ring serving:
//! 1. Automatic `AppState::direct_return_endpoint` attachment (including `0.0.0.0` -> `127.0.0.1`
//!    loopback rewrite and Bearer credential propagation) on a real hybrid-head
//!    (`Local(0..1)` + 3 `Remote` Axum shard servers) proving `direct_return_frames > 0`,
//!    `ws_chained_result_frames == 0`, `http_fallback_requests == 0`, and bit-exact logits.
//! 2. Hybrid-head pipelined wavefront prefill (`pipeline_one_way_stream` overlapping `Local(0..1)`
//!    with `Remote(1..4)`) matching sequential prefill and monolithic logits bit-for-bit, plus
//!    automatic wavefront microbatch splitting on `>= 4` remote hops.
//! 3. Downstream `ple_dim == 0` stripped replies accepted cleanly across both binary WebSocket
//!    and HTTP ring transports with bit-exact final logits.
//! 4. Worker `batch_tokens == 1` single-token decode skipping redundant GDN snapshot capture
//!    while multi-token speculative batches retain bit-exact rollback parity.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    net::SocketAddr,
    sync::{Arc, atomic::Ordering},
};

use axum::{
    Router,
    body::Bytes,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, HeaderValue, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
    PlacementConfig, RingTransportMode, WireActivationDType,
};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_SEQ_POS, HEADER_START_LAYER,
};
use flm_model::strata::{
    StrataExpertFormat, StrataModel, StrataModelOpenOptions, SyntheticStrataOptions,
    forward::StrataShardBatchPacket,
    session::{StrataLoadOptions, argmax_tie_lowest, probe_strata_device_profile},
    write_synthetic_strata_pack,
};
use flm_runtime::ring_stream::{
    RingFrameKind, STRATA_SHARD_STREAM_PATH, StrataBinaryForwardFrame, StrataBinaryResultFrame,
    is_keepalive_frame, peek_frame_kind,
};
use flm_serve::{
    AppState, InferenceBackend, ServeConfig, StrataBackend,
    api::strata_shard::{
        HEADER_FLM_RING_DEPTH, StrataLayerRangeWorker, StrataPipelineBackend,
        StrataPipelineOptions, StrataShardServingBackend, build_strata_pipeline_backend,
        encode_strata_batch_packet,
    },
    build_router,
    names::PATH_V1_FLM_STRATA_SHARD_FORWARD,
};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
type MonolithicRef = (Vec<f32>, Vec<u32>, Vec<Vec<f32>>);

const MODEL_SEED_DIRECT: u64 = 0x57AA_2051;
const MODEL_SEED_WAVEFRONT: u64 = 0x57AA_2052;
const MODEL_SEED_PLE_STRIP: u64 = 0x57AA_2053;
const MODEL_SEED_SNAPSHOT: u64 = 0x57AA_2054;
const HEAD_RETURN_BEARER: &str = "l205-strata-direct-return-bearer-token";
const UNSPECIFIED_IPV4_BIND: &str = "0.0.0.0";
const LOOPBACK_IPV4: &str = "127.0.0.1";
const WAVEFRONT_CHUNK_TOKENS: usize = 6;
const WAVEFRONT_PROMPT_TOKENS: usize = 24;
const AUTO_WAVEFRONT_PROMPT_TOKENS: usize = 40;
const DECODE_VERIFY_STEPS: usize = 3;

struct LiveServer {
    addr: SocketAddr,
    state: Arc<AppState>,
    stop_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl LiveServer {
    async fn spawn(backend: Arc<dyn InferenceBackend>, mut cfg: ServeConfig) -> TestResult<Self> {
        let listener = TcpListener::bind(format!("{LOOPBACK_IPV4}:0")).await?;
        let addr = listener.local_addr()?;
        LOOPBACK_IPV4.clone_into(&mut cfg.host);
        cfg.port = addr.port();
        Ok(Self::spawn_on_listener(listener, addr, backend, cfg))
    }

    fn spawn_on_listener(
        listener: TcpListener,
        addr: SocketAddr,
        backend: Arc<dyn InferenceBackend>,
        cfg: ServeConfig,
    ) -> Self {
        let state = Arc::new(AppState::new(backend, cfg));
        let app = build_router(Arc::clone(&state));
        let (tx, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let srv = axum::serve(listener, app).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "LiveServer shutdown sender dropped");
                }
            });
            if let Err(err) = srv.await {
                tracing::debug!(error = %err, "LiveServer exited");
            }
        });
        Self {
            addr,
            state,
            stop_tx: Some(tx),
            task: Some(task),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn one_way_frames(&self) -> u64 {
        self.state.one_way_forward_frames.load(Ordering::Relaxed)
    }

    fn reverse_relays(&self) -> u64 {
        self.state.reverse_relay_frames.load(Ordering::Relaxed)
    }

    fn tail_deliveries(&self) -> u64 {
        self.state.direct_tail_deliveries.load(Ordering::Relaxed)
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("LiveServer already stopped");
        }
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

fn peer_entry(name: &str, url: &str, range: Option<(usize, usize)>) -> ClusterPeerConfig {
    ClusterPeerConfig {
        name: name.to_owned(),
        url: url.to_owned(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::pipeline_only(),
        layer_range: range.map(|(start, end)| LayerRangeSpec { start, end }),
    }
}

fn open_synthetic_strata(
    seed: u64,
) -> TestResult<(
    tempfile::TempDir,
    Arc<StrataModel>,
    Arc<dyn InferenceBackend>,
)> {
    let dir = tempfile::tempdir()?;
    write_synthetic_strata_pack(
        dir.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed,
            nvfp4_ple: false,
        },
    )?;
    let model = Arc::new(StrataModel::open(
        dir.path(),
        StrataModelOpenOptions {
            device_profile: probe_strata_device_profile(None),
            ..StrataModelOpenOptions::default()
        },
    )?);
    let inner: Arc<dyn InferenceBackend> = Arc::new(StrataBackend::load(
        dir.path(),
        StrataLoadOptions::default(),
    )?);
    Ok((dir, model, inner))
}

fn monolithic_logits_and_decodes(
    model: &StrataModel,
    prompt: &[u32],
    decode_steps: usize,
) -> TestResult<MonolithicRef> {
    let vocab = model.geometry().n_vocab;
    let mut st = model.new_session_state()?;
    let mut prefill_logits = vec![0.0_f32; vocab];
    model.prefill_tokens(&mut st, prompt, &mut prefill_logits, None)?;
    let mut cur_tok = argmax_tie_lowest(&prefill_logits);
    let mut next_toks = vec![cur_tok];
    let mut dec_logits = Vec::with_capacity(decode_steps);
    for _ in 0..decode_steps {
        let mut step_logits = vec![0.0_f32; vocab];
        model.decode_token(&mut st, cur_tok, &mut step_logits, None)?;
        cur_tok = argmax_tie_lowest(&step_logits);
        next_toks.push(cur_tok);
        dec_logits.push(step_logits);
    }
    Ok((prefill_logits, next_toks, dec_logits))
}

fn assert_bit_exact(want: &[f32], got: &[f32], label: &str) {
    assert_eq!(want.len(), got.len(), "{label}: length mismatch");
    assert!(want.iter().any(|v| v.abs() > 1e-5), "{label}: zero logits");
    for (idx, (&w, &g)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(w.to_bits(), g.to_bits(), "{label}: logit[{idx}] {w} != {g}");
    }
}

async fn spawn_strata_workers(
    model: &Arc<StrataModel>,
    inner: &Arc<dyn InferenceBackend>,
    ranges: &[(usize, usize)],
    head_return_url: &str,
) -> TestResult<(Vec<LiveServer>, Vec<Arc<StrataLayerRangeWorker>>)> {
    let mut servers = Vec::with_capacity(ranges.len());
    let mut workers = Vec::with_capacity(ranges.len());
    let mut next_nb: Option<(String, usize, usize)> = None;
    for &(start, end) in ranges.iter().rev() {
        let worker = Arc::new(StrataLayerRangeWorker::new(Arc::clone(model), start..end)?);
        let serving: Arc<dyn InferenceBackend> = Arc::new(StrataShardServingBackend::new(
            Arc::clone(inner),
            Arc::clone(&worker),
        ));
        let mut peers = vec![peer_entry("head-00", head_return_url, None)];
        if let Some((ref url, ns, ne)) = next_nb {
            peers.push(peer_entry(
                &format!("shard-{ns:02}-{ne:02}"),
                url,
                Some((ns, ne)),
            ));
        }
        let cfg = ServeConfig {
            cluster_peers: peers,
            ..ServeConfig::default()
        };
        let node = LiveServer::spawn(serving, cfg).await?;
        next_nb = Some((node.base_url(), start, end));
        servers.push(node);
        workers.push(worker);
    }
    servers.reverse();
    workers.reverse();
    Ok((servers, workers))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_hybrid_head_auto_direct_return_and_zero_fallback() -> TestResult {
    let (_tmp, model, inner) = open_synthetic_strata(MODEL_SEED_DIRECT)?;
    assert_eq!(model.geometry().n_layers, 4);

    // Pre-bind head port so workers allowlist ONLY `http://127.0.0.1:<head_port>` (matching USB-ADB).
    let head_listener = TcpListener::bind(format!("{LOOPBACK_IPV4}:0")).await?;
    let head_addr = head_listener.local_addr()?;
    let head_return_url = format!("http://{head_addr}");

    let remote_ranges = [(1, 2), (2, 3), (3, 4)];
    let (workers, worker_execs) =
        spawn_strata_workers(&model, &inner, &remote_ranges, &head_return_url).await?;
    let remote_peers: Vec<ClusterPeerConfig> = workers
        .iter()
        .zip(remote_ranges.iter())
        .enumerate()
        .map(|(idx, (srv, &(s, e)))| {
            peer_entry(&format!("p-{idx:02}"), &srv.base_url(), Some((s, e)))
        })
        .collect();
    let placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: WireActivationDType::F32,
        topology: PipelineTopology::Ring,
        ring_transport: RingTransportMode::Auto,
        peers: remote_peers.clone(),
        ..PlacementConfig::default()
    };

    // Build pipeline with `direct_return: None` — identically to `flm serve` (`serve_strata_shard.rs`).
    let pipeline = Arc::new(build_strata_pipeline_backend(
        Arc::clone(&model),
        &placement,
        StrataPipelineOptions {
            direct_return: None,
            ..StrataPipelineOptions::default()
        },
    )?);

    // Configure head with `0.0.0.0` + Bearer token to verify unspecified->loopback rewrite and auth.
    let head_cfg = ServeConfig {
        host: UNSPECIFIED_IPV4_BIND.to_owned(),
        port: head_addr.port(),
        api_key: Some(HEAD_RETURN_BEARER.to_owned()),
        cluster_peers: remote_peers,
        placement,
        ..ServeConfig::default()
    };
    let head_arc = Arc::clone(&pipeline);
    let head_dyn: Arc<dyn InferenceBackend> = head_arc;
    let head_server = LiveServer::spawn_on_listener(head_listener, head_addr, head_dyn, head_cfg);

    let prompt_ids = model.tokenizer().encode("Direct return auto attach test")?;
    let (want_pre, want_toks, want_decs) =
        monolithic_logits_and_decodes(&model, &prompt_ids, DECODE_VERIFY_STEPS)?;

    let pipe_c = Arc::clone(&pipeline);
    let prompt_c = prompt_ids.clone();
    let toks_c = want_toks.clone();
    let (got_pre, got_decs) = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let pre = pipe_c.forward_prefill_tokens(&prompt_c, Some("auto-direct-sess"))?;
        let mut decs = Vec::with_capacity(DECODE_VERIFY_STEPS);
        for &tok in toks_c.iter().take(DECODE_VERIFY_STEPS) {
            decs.push(pipe_c.forward_decode_token(tok, Some("auto-direct-sess"))?);
        }
        Ok((pre, decs))
    })
    .await??;

    assert_bit_exact(&want_pre, &got_pre, "hybrid auto direct_return prefill");
    for (step, (want, got)) in want_decs.iter().zip(got_decs.iter()).enumerate() {
        assert_bit_exact(
            want,
            got,
            &format!("hybrid auto direct_return decode[{step}]"),
        );
    }

    let tel = pipeline.ring_telemetry();
    assert!(
        tel.direct_return_frames >= 4,
        "expected >= 4 direct_return frames, got {tel:?}"
    );
    assert_eq!(tel.ws_chained_result_frames, 0);
    assert_eq!(tel.http_fallback_requests, 0);
    assert_eq!(
        head_server.state.direct_return_registry.delivered_frames(),
        tel.direct_return_frames
    );
    assert_eq!(workers[0].one_way_frames(), tel.direct_return_frames);
    assert_eq!(workers[1].one_way_frames(), tel.direct_return_frames);
    assert_eq!(workers[2].tail_deliveries(), tel.direct_return_frames);
    assert!(workers.iter().all(|w| w.reverse_relays() == 0));

    // Confirm single-token decode (`batch_tokens == 1`) retains zero redundant GDN snapshots.
    for (idx, w) in worker_execs.iter().enumerate() {
        let (snap_count, _qsa_bytes) = w.session_snapshot_metrics(Some("auto-direct-sess"));
        assert_eq!(
            snap_count, 0,
            "worker {idx} should retain 0 snapshots after batch_tokens==1 decode"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_hybrid_head_wavefront_prefill_matches_sequential_parity() -> TestResult {
    let (_tmp, model, inner) = open_synthetic_strata(MODEL_SEED_WAVEFRONT)?;
    let vocab = model.geometry().n_vocab;
    let prompt_ids: Vec<u32> = (0..WAVEFRONT_PROMPT_TOKENS)
        .map(|i| u32::try_from((i * 7 + 3) % vocab).expect("vocab token fits u32"))
        .collect();
    let (want_pre, want_toks, want_decs) = monolithic_logits_and_decodes(&model, &prompt_ids, 2)?;

    let head_listener = TcpListener::bind(format!("{LOOPBACK_IPV4}:0")).await?;
    let head_addr = head_listener.local_addr()?;
    let head_return_url = format!("http://{head_addr}");

    let remote_ranges = [(1, 2), (2, 3), (3, 4)];
    let (workers, _execs) =
        spawn_strata_workers(&model, &inner, &remote_ranges, &head_return_url).await?;
    let remote_peers: Vec<ClusterPeerConfig> = workers
        .iter()
        .zip(remote_ranges.iter())
        .enumerate()
        .map(|(idx, (srv, &(s, e)))| {
            peer_entry(&format!("wf-{idx:02}"), &srv.base_url(), Some((s, e)))
        })
        .collect();
    let placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: WireActivationDType::F32,
        topology: PipelineTopology::Ring,
        ring_transport: RingTransportMode::Auto,
        peers: remote_peers.clone(),
        ..PlacementConfig::default()
    };

    let wf_pipe = Arc::new(build_strata_pipeline_backend(
        Arc::clone(&model),
        &placement,
        StrataPipelineOptions {
            prefill_chunk_tokens: Some(WAVEFRONT_CHUNK_TOKENS),
            direct_return: None,
            ..StrataPipelineOptions::default()
        },
    )?);
    let head_cfg = ServeConfig {
        host: LOOPBACK_IPV4.to_owned(),
        port: head_addr.port(),
        cluster_peers: remote_peers.clone(),
        placement: placement.clone(),
        ..ServeConfig::default()
    };
    let head_arc = Arc::clone(&wf_pipe);
    let head_dyn: Arc<dyn InferenceBackend> = head_arc;
    let _head_server = LiveServer::spawn_on_listener(head_listener, head_addr, head_dyn, head_cfg);

    let seq_pipe = Arc::new(build_strata_pipeline_backend(
        Arc::clone(&model),
        &PlacementConfig {
            ring_transport: RingTransportMode::BinaryChain,
            ..placement
        },
        StrataPipelineOptions {
            prefill_chunk_tokens: Some(WAVEFRONT_CHUNK_TOKENS),
            direct_return: None,
            ..StrataPipelineOptions::default()
        },
    )?);

    let wf_c = Arc::clone(&wf_pipe);
    let seq_c = Arc::clone(&seq_pipe);
    let p_c = prompt_ids.clone();
    let t_c = want_toks.clone();
    let (wf_pre, wf_d0, wf_d1, seq_pre) = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let wf_pre = wf_c.forward_prefill_tokens(&p_c, Some("wf-hybrid"))?;
        let wf_d0 = wf_c.forward_decode_token(t_c[0], Some("wf-hybrid"))?;
        let wf_d1 = wf_c.forward_decode_token(t_c[1], Some("wf-hybrid"))?;
        let seq_pre = seq_c.forward_prefill_tokens(&p_c, Some("seq-hybrid"))?;
        Ok((wf_pre, wf_d0, wf_d1, seq_pre))
    })
    .await??;

    assert_bit_exact(&want_pre, &seq_pre, "hybrid sequential prefill vs mono");
    assert_bit_exact(&seq_pre, &wf_pre, "hybrid wavefront vs sequential prefill");
    assert_bit_exact(
        &want_decs[0],
        &wf_d0,
        "hybrid wavefront post-prefill decode[0]",
    );
    assert_bit_exact(
        &want_decs[1],
        &wf_d1,
        "hybrid wavefront post-prefill decode[1]",
    );

    let expected_waves = WAVEFRONT_PROMPT_TOKENS.div_ceil(WAVEFRONT_CHUNK_TOKENS) as u64;
    let wf_tel = wf_pipe.ring_telemetry();
    assert_eq!(wf_tel.direct_return_frames, expected_waves + 2);
    assert_eq!(wf_tel.ws_chained_result_frames, 0);
    assert_eq!(wf_tel.http_fallback_requests, 0);

    // Verify automatic wavefront chunking when `explicit_chunk_tokens == None` and `remote_hops == 4`.
    let auto_ring_listener = TcpListener::bind(format!("{LOOPBACK_IPV4}:0")).await?;
    let auto_ring_addr = auto_ring_listener.local_addr()?;
    let four_ranges = [(0, 1), (1, 2), (2, 3), (3, 4)];
    let (w4, _e4) = spawn_strata_workers(
        &model,
        &inner,
        &four_ranges,
        &format!("http://{auto_ring_addr}"),
    )
    .await?;
    let peers4: Vec<ClusterPeerConfig> = w4
        .iter()
        .zip(four_ranges.iter())
        .enumerate()
        .map(|(i, (srv, &(s, e)))| {
            peer_entry(&format!("auto-{i:02}"), &srv.base_url(), Some((s, e)))
        })
        .collect();
    let place4 = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: WireActivationDType::F32,
        topology: PipelineTopology::Ring,
        ring_transport: RingTransportMode::Auto,
        prefill_microbatch_tokens: Some(256),
        peers: peers4.clone(),
        ..PlacementConfig::default()
    };
    let auto_pipe = Arc::new(build_strata_pipeline_backend(
        Arc::clone(&model),
        &place4,
        StrataPipelineOptions {
            prefill_chunk_tokens: None,
            direct_return: None,
            ..StrataPipelineOptions::default()
        },
    )?);
    let auto_cfg = ServeConfig {
        host: LOOPBACK_IPV4.to_owned(),
        port: auto_ring_addr.port(),
        cluster_peers: peers4,
        placement: place4,
        ..ServeConfig::default()
    };
    let auto_arc = Arc::clone(&auto_pipe);
    let auto_dyn: Arc<dyn InferenceBackend> = auto_arc;
    let _auto_head =
        LiveServer::spawn_on_listener(auto_ring_listener, auto_ring_addr, auto_dyn, auto_cfg);

    let long_prompt: Vec<u32> = (0..AUTO_WAVEFRONT_PROMPT_TOKENS)
        .map(|i| u32::try_from((i * 5 + 2) % vocab).expect("vocab token fits u32"))
        .collect();
    let (want_long_pre, _, _) = monolithic_logits_and_decodes(&model, &long_prompt, 0)?;
    let auto_c = Arc::clone(&auto_pipe);
    let lp_c = long_prompt.clone();
    let got_long_pre = tokio::task::spawn_blocking(move || {
        auto_c.forward_prefill_tokens(&lp_c, Some("auto-wave-40"))
    })
    .await??;
    assert_bit_exact(
        &want_long_pre,
        &got_long_pre,
        "auto-chunked 4-hop wavefront prefill",
    );
    let auto_tel = auto_pipe.ring_telemetry();
    assert!(
        auto_tel.direct_return_frames >= 2,
        "40-token prompt across 4 hops must auto-split into >= 2 waves, got {auto_tel:?}"
    );
    assert_eq!(auto_tel.ws_chained_result_frames, 0);
    assert_eq!(auto_tel.http_fallback_requests, 0);
    Ok(())
}

fn parse_header_usize(headers: &HeaderMap, name: &'static str) -> Result<usize, StatusCode> {
    let raw = headers.get(name).ok_or(StatusCode::BAD_REQUEST)?;
    let text = raw.to_str().map_err(|err| {
        tracing::debug!(error = %err, header = name, "invalid UTF-8 header in stripped-PLE test");
        StatusCode::BAD_REQUEST
    })?;
    text.parse::<usize>().map_err(|err| {
        tracing::debug!(error = %err, header = name, "invalid usize header in stripped-PLE test");
        StatusCode::BAD_REQUEST
    })
}

async fn stripped_ple_http_handler(
    State(worker): State<Arc<StrataLayerRangeWorker>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, StatusCode> {
    let mut pkt = StrataShardBatchPacket::decode_wire(&body).map_err(|err| {
        tracing::debug!(error = %err, "failed decoding stripped-PLE HTTP packet");
        StatusCode::BAD_REQUEST
    })?;
    let start = parse_header_usize(&headers, HEADER_START_LAYER)?;
    let end = parse_header_usize(&headers, HEADER_END_LAYER)?;
    let sid = match headers.get(flm_serve::names::HEADER_FLM_SESSION) {
        Some(v) => match v.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::debug!(error = %err, "invalid session header in stripped-PLE test");
                return Err(StatusCode::BAD_REQUEST);
            }
        },
        None => None,
    };
    worker
        .forward_batch(sid.as_deref(), start..end, &mut pkt)
        .map_err(|err| {
            tracing::debug!(error = %err, "stripped-PLE HTTP forward_batch failed");
            StatusCode::INTERNAL_SERVER_ERROR
        })?;
    // Explicitly strip `ple_emb` after the final PLE layer (`blk.1`).
    pkt.ple_dim = 0;
    pkt.ple_emb.clear();
    let raw = encode_strata_batch_packet(&pkt, ActivationDType::F32).map_err(|err| {
        tracing::debug!(error = %err, "stripped-PLE HTTP encode failed");
        StatusCode::INTERNAL_SERVER_ERROR
    })?;
    let mut resp = (StatusCode::OK, raw).into_response();
    let h = resp.headers_mut();
    h.insert(
        CONTENT_TYPE,
        HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
    );
    h.insert(
        HEADER_ACTIVATION_DTYPE,
        HeaderValue::from_static(ActivationDType::F32.as_str()),
    );
    h.insert(HEADER_START_LAYER, HeaderValue::from(start));
    h.insert(HEADER_END_LAYER, HeaderValue::from(end));
    h.insert(HEADER_BATCH_TOKENS, HeaderValue::from(pkt.batch_tokens));
    h.insert(HEADER_SEQ_POS, HeaderValue::from(pkt.start_pos));
    h.insert(HEADER_FLM_RING_DEPTH, HeaderValue::from(0usize));
    Ok(resp)
}

async fn stripped_ple_ws_handler(
    State(worker): State<Arc<StrataLayerRangeWorker>>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.on_upgrade(move |socket| serve_stripped_ple_ws(socket, worker))
}

async fn serve_stripped_ple_ws(mut socket: WebSocket, worker: Arc<StrataLayerRangeWorker>) {
    while let Some(next_msg) = socket.recv().await {
        let msg = match next_msg {
            Ok(m) => m,
            Err(err) => {
                tracing::debug!(error = %err, "stripped-PLE WS closed");
                break;
            }
        };
        let Message::Binary(raw) = msg else {
            continue;
        };
        if is_keepalive_frame(&raw) || matches!(peek_frame_kind(&raw), Ok(RingFrameKind::GpuWake)) {
            continue;
        }
        let view = match StrataBinaryForwardFrame::decode_view(&raw) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, "stripped-PLE WS frame decode failed");
                break;
            }
        };
        let mut pkt = match StrataShardBatchPacket::decode_wire(view.payload) {
            Ok(p) => p,
            Err(err) => {
                tracing::debug!(error = %err, "stripped-PLE WS packet decode failed");
                break;
            }
        };
        let range = (view.start_layer as usize)..(view.end_layer as usize);
        if let Err(err) = worker.forward_batch(view.session_id.as_deref(), range, &mut pkt) {
            tracing::debug!(error = %err, "stripped-PLE WS forward_batch failed");
            break;
        }
        // Explicitly strip `ple_emb` downstream of `blk.1`.
        pkt.ple_dim = 0;
        pkt.ple_emb.clear();
        let wire_out = match encode_strata_batch_packet(&pkt, view.dtype) {
            Ok(b) => b,
            Err(err) => {
                tracing::debug!(error = %err, "stripped-PLE WS encode packet failed");
                break;
            }
        };
        let reply = match (StrataBinaryResultFrame {
            request_id: view.request_id,
            return_ticket: 0,
            dtype: view.dtype,
            start_layer: view.origin_start_layer,
            end_layer: view.end_layer,
            batch_tokens: u32::try_from(pkt.batch_tokens).expect("batch_tokens fits u32"),
            seq_pos: u32::try_from(pkt.start_pos).expect("start_pos fits u32"),
            payload: wire_out,
        })
        .encode()
        {
            Ok(r) => r,
            Err(err) => {
                tracing::debug!(error = %err, "stripped-PLE WS result encode failed");
                break;
            }
        };
        if let Err(err) = socket.send(Message::Binary(reply.into())).await {
            tracing::debug!(error = %err, "stripped-PLE WS send failed");
            break;
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_stripped_ple_dim_zero_reply_accepted_on_ws_and_http() -> TestResult {
    let (_tmp, model, _inner) = open_synthetic_strata(MODEL_SEED_PLE_STRIP)?;
    assert_ne!(model.geometry().ple.layers.len(), 0);

    let tail_worker = Arc::new(StrataLayerRangeWorker::new(Arc::clone(&model), 2..4)?);
    let app = Router::new()
        .route(
            PATH_V1_FLM_STRATA_SHARD_FORWARD,
            post(stripped_ple_http_handler),
        )
        .route(STRATA_SHARD_STREAM_PATH, get(stripped_ple_ws_handler))
        .with_state(tail_worker);
    let listener = TcpListener::bind(format!("{LOOPBACK_IPV4}:0")).await?;
    let addr = listener.local_addr()?;
    let (tx, rx) = oneshot::channel::<()>();
    let srv_task = tokio::spawn(async move {
        let srv = axum::serve(listener, app).with_graceful_shutdown(async move {
            if let Err(err) = rx.await {
                tracing::trace!(error = %err, "stripped-ple server shutdown dropped");
            }
        });
        if let Err(err) = srv.await {
            tracing::debug!(error = %err, "stripped-ple server exited");
        }
    });

    let prompt_ids = model.tokenizer().encode("PLE stripped reply test")?;
    let (want_pre, want_toks, want_decs) = monolithic_logits_and_decodes(&model, &prompt_ids, 1)?;
    let tail_url = format!("http://{addr}");

    for (mode, sid) in [
        (RingTransportMode::BinaryChain, "ple-strip-ws"),
        (RingTransportMode::Http, "ple-strip-http"),
    ] {
        let placement = PlacementConfig {
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: WireActivationDType::F32,
            topology: PipelineTopology::Ring,
            ring_transport: mode,
            peers: vec![peer_entry("tail-2..4", &tail_url, Some((2, 4)))],
            ..PlacementConfig::default()
        };
        let pipe: StrataPipelineBackend = build_strata_pipeline_backend(
            Arc::clone(&model),
            &placement,
            StrataPipelineOptions::default(),
        )?;
        let p_c = prompt_ids.clone();
        let t0 = want_toks[0];
        let (got_pre, got_d0) = tokio::task::spawn_blocking(move || -> TestResult<_> {
            let pre = pipe.forward_prefill_tokens(&p_c, Some(sid))?;
            let d0 = pipe.forward_decode_token(t0, Some(sid))?;
            Ok((pre, d0))
        })
        .await??;
        assert_bit_exact(&want_pre, &got_pre, &format!("ple_dim=0 {sid} prefill"));
        assert_bit_exact(&want_decs[0], &got_d0, &format!("ple_dim=0 {sid} decode"));
    }

    if tx.send(()) == Err(()) {
        tracing::trace!("stripped-ple server already exited");
    }
    srv_task.abort();
    Ok(())
}

#[test]
fn test_worker_batch_one_skips_gdn_snapshots_while_spec_batch_rolls_back_bit_exact() -> TestResult {
    let (_tmp, model, _inner) = open_synthetic_strata(MODEL_SEED_SNAPSHOT)?;
    let n_layers = model.geometry().n_layers;
    let worker = StrataLayerRangeWorker::new(Arc::clone(&model), 0..n_layers)?;
    let mut head_st = model.new_session_state()?;

    let mut pre = model.begin_shard_batch(&mut head_st, &[2, 3, 4], None)?;
    worker.forward_batch(Some("snap-opt"), 0..n_layers, &mut pre)?;
    let (cnt_after_pre, _) = worker.session_snapshot_metrics(Some("snap-opt"));
    assert_eq!(cnt_after_pre, 1, "prefill captures end_pos snapshot");

    // Normal single-token decode (`batch_tokens == 1`) skips snapshot allocation completely.
    let mut dec1 = model.begin_shard_batch(&mut head_st, &[5], None)?;
    dec1.start_pos = 3;
    worker.forward_batch(Some("snap-opt"), 0..n_layers, &mut dec1)?;
    let (cnt_after_dec1, _) = worker.session_snapshot_metrics(Some("snap-opt"));
    assert_eq!(
        cnt_after_dec1, 0,
        "batch_tokens == 1 decode must not capture redundant GDN snapshots"
    );

    // Multi-token speculative batch (`batch_tokens == 3`) captures 3 rollback snapshots.
    let mut spec = model.begin_shard_batch(&mut head_st, &[6, 7, 8], None)?;
    spec.start_pos = 4;
    worker.forward_batch(Some("snap-opt"), 0..n_layers, &mut spec)?;
    let (cnt_after_spec, _) = worker.session_snapshot_metrics(Some("snap-opt"));
    assert_eq!(cnt_after_spec, 3);

    // Roll back to `pos = 5` (accepting token `6`, rejecting `7, 8`) and verify bit-exact match
    // against an independent clean worker that only saw `[2, 3, 4, 5, 6, 9, 10]`.
    let clean_worker = StrataLayerRangeWorker::new(Arc::clone(&model), 0..n_layers)?;
    let mut clean_head = model.new_session_state()?;
    let mut clean_prefix = model.begin_shard_batch(&mut clean_head, &[2, 3, 4, 5, 6], None)?;
    clean_worker.forward_batch(Some("clean"), 0..n_layers, &mut clean_prefix)?;
    let mut clean_tail = model.begin_shard_batch(&mut clean_head, &[9, 10], None)?;
    clean_tail.start_pos = 5;
    let mut rollback_tail = clean_tail.clone();
    clean_worker.forward_batch(Some("clean"), 0..n_layers, &mut clean_tail)?;
    worker.forward_batch(Some("snap-opt"), 0..n_layers, &mut rollback_tail)?;
    assert_eq!(rollback_tail.residual_hc, clean_tail.residual_hc);
    Ok(())
}
