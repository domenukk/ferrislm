// verification-level: V5
//! End-to-end verification for ring protocol optimizations and flow-controlled P2P shard sharing:
//! 1. Active `8 ms` 6-byte `KeepAlive` during compute + strictly `0` idle frames after `1.5 s`.
//! 2. Byte-aware `WireActivationDType::Auto` (`Bf16` decode `<= 16 KiB`, `Q8_0` prefill `> 16 KiB`).
//! 3. In-band `RingFrameControl`, per-hop `RingStageTelemetry`, exact `NaN` stage localization,
//!    chained wavefront `lapWait`, `< 200 ms` link-lost fast-fail, and battery-gated `GpuWake`.
//! 4. Flow-controlled P2P LAN shard download (`20 MiB` across `<= 8 MiB` SHA-256 windows), path /
//!    extension / symlink / window rejection, and battery-paused peer + origin fallback.
#![cfg(test)]
#![forbid(unsafe_code)]

mod p2p;

use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use flm_common::{GenerationConfig, KvPrecision};
use flm_config::placement::{
    ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
    PlacementConfig, RingTransportMode, WireActivationDType,
};
use flm_engine::{
    ComputeDevice, Engine, Model, ModelConfig,
    device::{
        ActivationDType, LayerRange, LayerRangeExecutor, LocalLayerRangeExecutor,
        RemoteLayerRangeRequest, RemoteLayerRangeResponse, RingHopSpec,
    },
    state_machine::drivers::build_seeded_random_model,
};
use flm_model::strata::{
    StrataExpertFormat, StrataModel, StrataModelOpenOptions, SyntheticStrataOptions,
    session::probe_strata_device_profile, write_synthetic_strata_pack,
};
use flm_runtime::{
    layer_range_placement::build_layer_range_pipeline_with_return,
    remote_layer_range::{RemoteLayerRangeDevice, RemoteLayerRangeError, RemotePeerAuth},
    ring_stream::{
        BinaryRingTelemetry, BinaryRingWsPool, DROP_ALL_CHECKPOINT_SLOTS, KEEPALIVE_WIRE_FRAME,
        LocalDirectReturnListener, RingBinaryGpuWakeFrame, RingFrameControl,
        STRATA_SHARD_STREAM_PATH,
    },
};
use flm_serve::{
    AppState, ServeConfig,
    api::{
        layer_range::{LayerRangeServingBackend, WorkerRingTelemetrySnapshot},
        strata_shard::{StrataLayerRangeWorker, StrataShardServingBackend},
        tool_dto::DevicePowerTelemetryDto,
    },
    backend::InferenceBackend,
    build_router,
    embedded::{THERMAL_STATUS_MODERATE, set_embedded_gpu_prewake_opt_in},
};
use flm_testkit::MockBackend;
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use futures::{SinkExt as _, StreamExt as _};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};
use tokio_tungstenite::tungstenite::Message as WsMessage;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const SHARD_API_KEY: &str = "p2p-shard-cluster-secret";
const MIB: usize = 1024 * 1024;
const SHARD_1_BYTES: usize = 17 * MIB;
const SHARD_2_BYTES: usize = 3 * MIB;
const SHARD_1_NAME: &str = "model-00001-of-00002.safetensors";
const SHARD_2_NAME: &str = "model-00002-of-00002.safetensors";
const MODEL_SUBDIR: &str = "flm-test-20m";

fn install_rustls() {
    if let Err(err) = rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    ) {
        tracing::trace!(error = ?err, "rustls ring provider already installed");
    }
}

fn cosine_similarity(lhs: &[f32], rhs: &[f32]) -> f64 {
    let (mut dot, mut nl, mut nr) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        let (af, bf) = (f64::from(a), f64::from(b));
        dot += af * bf;
        nl += af * af;
        nr += bf * bf;
    }
    let denom = (nl * nr).sqrt();
    if denom > 0.0 { dot / denom } else { 0.0 }
}

fn build_test_model(
    num_layers: usize,
    group_size: usize,
    hidden: usize,
    max_pos: usize,
    seed: u64,
) -> TestResult<(Arc<Model>, Engine)> {
    let mut cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())?;
    cfg.num_hidden_layers = num_layers;
    cfg.layer_group_size = group_size;
    cfg.first_k_dense_replace = 0;
    cfg.hidden_size = hidden;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = hidden.div_euclid(4);
    cfg.intermediate_size = hidden * 2;
    cfg.moe_intermediate_size = hidden;
    cfg.moe_shared_expert_intermediate_size = hidden;
    cfg.num_experts = 4;
    cfg.num_experts_per_tok = 2;
    cfg.kv_lora_rank = 16;
    cfg.q_lora_rank = 32;
    cfg.qk_nope_head_dim = 8;
    cfg.qk_rope_head_dim = 8;
    cfg.v_head_dim = 16;
    cfg.vocab_size = 96;
    cfg.max_position_embeddings = max_pos;

    let dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let model = Arc::new(build_seeded_random_model(dev, &cfg, seed));
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut engine =
        Engine::new(Arc::clone(&model), tok, GenerationConfig::default())?.with_force_cpu(true);
    engine.policy.quant.kv = KvPrecision::F32;
    Ok((model, engine))
}

fn peer_entry(name: &str, url: String, layers: Option<LayerRangeSpec>) -> ClusterPeerConfig {
    ClusterPeerConfig {
        name: name.to_owned(),
        url,
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::pipeline_only(),
        layer_range: layers,
    }
}

fn make_hidden_req(sid: &str, seq_pos: usize, batch: usize, scale: f32) -> RemoteLayerRangeRequest {
    let hidden_state = (0..(batch * 64))
        .map(|i| (u16::try_from(i.rem_euclid(31)).map_or(1.0, f32::from) - 15.0) * scale)
        .collect();
    RemoteLayerRangeRequest {
        start_layer: 0,
        end_layer: 1,
        seq_pos,
        batch_tokens: batch,
        hidden_size: 64,
        hidden_state,
        session_id: Some(sid.to_owned()),
        tokens: None,
        capture_speculative_snapshots: false,
    }
}

async fn drop_blocking<T: Send + 'static>(val: T) -> TestResult {
    tokio::task::spawn_blocking(move || drop(val)).await?;
    Ok(())
}

async fn build_ring_client_async(
    url: String,
    dtype: ActivationDType,
    ret: &LocalDirectReturnListener,
    pool: Arc<BinaryRingWsPool>,
) -> TestResult<Arc<RemoteLayerRangeDevice>> {
    let ep = ret.endpoint().clone();
    let range0 = LayerRange {
        start: 0,
        end: 1,
        device: 0,
    };
    let dev = tokio::task::spawn_blocking(move || {
        RemoteLayerRangeDevice::new(&url, range0, 64, dtype, &RemotePeerAuth::None).map(|d| {
            Arc::new(
                d.with_ring_transport(RingTransportMode::BinaryDirect)
                    .with_direct_return(ep)
                    .with_ws_pool(pool),
            )
        })
    })
    .await??;
    Ok(dev)
}

fn power_dto(battery: u8, charging: bool, throttling: bool) -> DevicePowerTelemetryDto {
    DevicePowerTelemetryDto {
        battery_percent: battery,
        is_charging: charging,
        thermal_status_level: if throttling { 4 } else { 0 },
        thermal_throttling: throttling,
        preferred_transport: Some("wifi_6ghz".to_owned()),
    }
}

#[derive(Default)]
struct WorkerOptions {
    cluster_peers: Vec<ClusterPeerConfig>,
    placement: PlacementConfig,
    models_dir: Option<PathBuf>,
    api_key: Option<String>,
}

struct LiveWorker {
    addr: SocketAddr,
    state: Arc<AppState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: Option<JoinHandle<()>>,
}

impl LiveWorker {
    async fn spawn(
        name: &str,
        executor: Arc<dyn LayerRangeExecutor>,
        opts: WorkerOptions,
    ) -> TestResult<Self> {
        let backend: Arc<dyn InferenceBackend> = Arc::new(LayerRangeServingBackend::new(
            Arc::new(MockBackend::new(name)),
            executor,
        ));
        Self::spawn_backend(backend, opts).await
    }

    async fn spawn_backend(
        backend: Arc<dyn InferenceBackend>,
        opts: WorkerOptions,
    ) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        // Populate `models_dir` and `placement` strictly via `ServeConfig` so every worker
        // verifies `AppState::new` propagates both automatically without builder workarounds.
        let serve_cfg = ServeConfig {
            host: "127.0.0.1".to_owned(),
            port: addr.port(),
            api_key: opts.api_key,
            cluster_peers: opts.cluster_peers,
            models_dir: opts.models_dir,
            placement: opts.placement,
            ..ServeConfig::default()
        };
        let state = Arc::new(AppState::new(backend, serve_cfg));
        let router = build_router(Arc::clone(&state));
        let (tx, rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let srv = axum::serve(listener, router).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "shutdown dropped");
                }
            });
            if let Err(err) = srv.await {
                tracing::trace!(error = %err, "worker exited");
            }
        });
        Ok(Self {
            addr,
            state,
            shutdown_tx: Some(tx),
            task: Some(task),
        })
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn telemetry(&self) -> WorkerRingTelemetrySnapshot {
        self.state.ring_telemetry.snapshot()
    }

    fn set_power(&self, power: Option<DevicePowerTelemetryDto>) {
        self.state.config.set_device_power(power);
    }

    async fn kill(&mut self) {
        self.state.shutdown.store(true, Ordering::Release);
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("worker already stopped");
        }
        if let Some(task) = self.task.take() {
            task.abort();
            if let Err(err) = task.await {
                tracing::trace!(error = %err, "aborted worker joined");
            }
        }
    }
}

impl Drop for LiveWorker {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take()
            && tx.send(()) == Err(())
        {
            tracing::trace!("worker drop");
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

#[derive(Debug)]
struct InstrumentedExecutor {
    inner: Arc<LocalLayerRangeExecutor>,
    inject_nan: Arc<AtomicBool>,
    delay: Duration,
}

impl LayerRangeExecutor for InstrumentedExecutor {
    fn served_range(&self) -> LayerRange {
        self.inner.served_range()
    }

    fn forward_layer_range(
        &self,
        req: &RemoteLayerRangeRequest,
    ) -> flm_common::Result<RemoteLayerRangeResponse> {
        if !self.delay.is_zero() {
            std::thread::sleep(self.delay);
        }
        let mut resp = self.inner.forward_layer_range(req)?;
        if self.inject_nan.load(Ordering::Acquire) {
            let idx = if req.batch_tokens > 1 {
                req.hidden_size + 1
            } else {
                0
            };
            if let Some(slot) = resp.hidden_state.get_mut(idx) {
                *slot = f32::NAN;
            }
        }
        Ok(resp)
    }

    fn save_checkpoint_slot(&self, sid: Option<&str>, slot: u16) -> flm_common::Result<()> {
        self.inner.save_checkpoint_slot(sid, slot)
    }

    fn load_checkpoint_slot(&self, sid: Option<&str>, slot: u16) -> flm_common::Result<bool> {
        self.inner.load_checkpoint_slot(sid, slot)
    }

    fn drop_checkpoint_slot(&self, sid: Option<&str>, slot: u16) -> flm_common::Result<()> {
        self.inner.drop_checkpoint_slot(sid, slot)
    }

    fn rollback_session(&self, sid: Option<&str>, seq_pos: usize) -> flm_common::Result<()> {
        self.inner.rollback_session(sid, seq_pos)
    }

    fn reset_session(&self, sid: Option<&str>) -> flm_common::Result<()> {
        self.inner.reset_session(sid)
    }

    fn prewake_gpu(&self, budget_ms: u16) -> bool {
        self.inner.prewake_gpu(budget_ms)
    }
}

async fn spawn_ring_workers(
    model: &Arc<Model>,
    policy: &flm_common::policy::ExecutionPolicy,
    return_http_url: &str,
    delay: Duration,
) -> TestResult<(Vec<LiveWorker>, Vec<Arc<AtomicBool>>)> {
    spawn_ring_workers_with_placement(
        model,
        policy,
        return_http_url,
        delay,
        &PlacementConfig::default(),
    )
    .await
}

async fn spawn_ring_workers_with_placement(
    model: &Arc<Model>,
    policy: &flm_common::policy::ExecutionPolicy,
    return_http_url: &str,
    delay: Duration,
    placement: &PlacementConfig,
) -> TestResult<(Vec<LiveWorker>, Vec<Arc<AtomicBool>>)> {
    let n = model.layers.len();
    let (mut workers_rev, mut nans_rev) = (Vec::with_capacity(n), Vec::with_capacity(n));
    let mut next_peer: Option<ClusterPeerConfig> = None;
    let ret_peer = peer_entry("head-return", return_http_url.to_owned(), None);
    for idx in (0..n).rev() {
        let range = LayerRange {
            start: idx,
            end: idx + 1,
            device: 0,
        };
        let local = Arc::new(
            LocalLayerRangeExecutor::new(Arc::clone(model), range, policy.clone())?.with_cpu_only(),
        );
        let nan_flag = Arc::new(AtomicBool::new(false));
        let exec: Arc<dyn LayerRangeExecutor> = Arc::new(InstrumentedExecutor {
            inner: local,
            inject_nan: Arc::clone(&nan_flag),
            delay,
        });
        let mut peers = vec![ret_peer.clone()];
        if let Some(np) = next_peer.take() {
            peers.push(np);
        }
        let name = format!("ring-w-{idx:02}");
        let w = LiveWorker::spawn(
            &name,
            exec,
            WorkerOptions {
                cluster_peers: peers,
                placement: placement.clone(),
                ..WorkerOptions::default()
            },
        )
        .await?;
        let spec = LayerRangeSpec {
            start: idx,
            end: idx + 1,
        };
        next_peer = Some(peer_entry(&name, w.url(), Some(spec)));
        workers_rev.push(w);
        nans_rev.push(nan_flag);
    }
    workers_rev.reverse();
    nans_rev.reverse();
    Ok((workers_rev, nans_rev))
}

fn build_hops(workers: &[LiveWorker], dtype: ActivationDType) -> Vec<RingHopSpec> {
    workers
        .iter()
        .enumerate()
        .skip(1)
        .map(|(idx, w)| RingHopSpec {
            endpoint: w.url(),
            start_layer: idx,
            end_layer: idx + 1,
            dtype,
            bearer_token: None,
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_active_8ms_wifi_keepalive_fires_during_compute_and_suspends_to_zero_when_idle()
-> TestResult {
    install_rustls();
    let (model, engine) = build_test_model(3, 2, 64, 128, 0xA11E_0001)?;
    let ret = LocalDirectReturnListener::bind_loopback()?;
    let (workers, _nans) =
        spawn_ring_workers(&model, &engine.policy, ret.http_peer_url(), Duration::ZERO).await?;

    let active_pool = Arc::new(BinaryRingWsPool::new());
    assert_eq!(active_pool.keepalive_ms(), 8);
    let dev = build_ring_client_async(
        workers[0].url(),
        ActivationDType::Bf16,
        &ret,
        Arc::clone(&active_pool),
    )
    .await?;
    let hops = build_hops(&workers, ActivationDType::Bf16);

    for step in 0..6_usize {
        let (dc, hc) = (Arc::clone(&dev), hops.clone());
        tokio::task::spawn_blocking(move || {
            dc.forward_layer_range_chain(&make_hidden_req("ka-active", step, 1, 0.05), &hc)
        })
        .await??;
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(active_pool.keepalive_snapshot().keepalive_frames_sent > 0);
    assert!(workers[0].telemetry().keepalive_frames_received > 0);
    assert!(workers[0].telemetry().last_rx_epoch_ms > 0);

    // Explicit `wire_keepalive_ms = Some(0)` on head AND workers emits strictly 0 keep-alives!
    let quiet_cfg = PlacementConfig {
        wire_keepalive_ms: Some(0),
        ..PlacementConfig::default()
    };
    let (quiet_w, _) = spawn_ring_workers_with_placement(
        &model,
        &engine.policy,
        ret.http_peer_url(),
        Duration::ZERO,
        &quiet_cfg,
    )
    .await?;
    let quiet_hops = build_hops(&quiet_w, ActivationDType::Bf16);
    let off_pool = Arc::new(BinaryRingWsPool::with_keepalive_ms(0));
    let dev_off = build_ring_client_async(
        quiet_w[0].url(),
        ActivationDType::Bf16,
        &ret,
        Arc::clone(&off_pool),
    )
    .await?;
    for step in 0..4_usize {
        let (dev_off_c, hc) = (Arc::clone(&dev_off), quiet_hops.clone());
        tokio::task::spawn_blocking(move || {
            dev_off_c.forward_layer_range_chain(&make_hidden_req("ka-off", step, 1, 0.05), &hc)
        })
        .await??;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(off_pool.keepalive_snapshot().keepalive_frames_sent, 0);
    for w in &quiet_w {
        assert_eq!(w.telemetry().keepalive_frames_received, 0);
    }

    // Default auto (`wire_keepalive_ms: None`) auto-suppresses worker-to-worker keep-alives when
    // unplugged (`is_charging: false`) OR on wired Ethernet/USB (`preferred_transport`), and stays
    // active (`8 ms`) when charging on Wi-Fi!
    let (auto_w, _) = spawn_ring_workers_with_placement(
        &model,
        &engine.policy,
        ret.http_peer_url(),
        Duration::ZERO,
        &PlacementConfig::default(),
    )
    .await?;
    let auto_hops = build_hops(&auto_w, ActivationDType::Bf16);
    for (idx, w) in auto_w.iter().enumerate() {
        let mut p = power_dto(85, idx != 0, false);
        p.preferred_transport = Some(
            if idx == 0 {
                "wifi"
            } else if idx == 1 {
                "ethernet"
            } else {
                "usb"
            }
            .to_owned(),
        );
        w.set_power(Some(p));
    }
    let dev_auto = build_ring_client_async(
        auto_w[0].url(),
        ActivationDType::Bf16,
        &ret,
        Arc::clone(&off_pool),
    )
    .await?;
    for step in 0..4_usize {
        let (dev_c, hc) = (Arc::clone(&dev_auto), auto_hops.clone());
        tokio::task::spawn_blocking(move || {
            dev_c.forward_layer_range_chain(&make_hidden_req("ka-auto-off", step, 1, 0.05), &hc)
        })
        .await??;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for w in &auto_w {
        assert_eq!(
            w.telemetry().keepalive_frames_received,
            0,
            "unplugged or wired ethernet/usb worker must emit 0 auto keep-alives"
        );
    }
    for w in &auto_w {
        let mut wifi_charging = power_dto(95, true, false);
        wifi_charging.preferred_transport = Some("wifi_6ghz".to_owned());
        w.set_power(Some(wifi_charging));
    }
    for step in 0..4_usize {
        let (dev_c, hc) = (Arc::clone(&dev_auto), auto_hops.clone());
        tokio::task::spawn_blocking(move || {
            dev_c.forward_layer_range_chain(&make_hidden_req("ka-auto-wifi", step, 1, 0.05), &hc)
        })
        .await??;
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        auto_w[1].telemetry().keepalive_frames_received > 0,
        "charging Wi-Fi worker should automatically enable 8 ms active keep-alive"
    );
    drop_blocking((dev_auto, auto_w)).await?;

    // After 1.6 s idle (> 1,500 ms window), strictly 0 new frames fire over a 200 ms sleep!
    tokio::time::sleep(Duration::from_millis(1_600)).await;
    let total_rx = || {
        workers
            .iter()
            .map(|w| w.telemetry().keepalive_frames_received)
            .sum::<u64>()
            .saturating_add(
                ret.registry()
                    .keepalive_snapshot()
                    .keepalive_frames_received,
            )
    };
    let sent0 = active_pool.keepalive_snapshot().keepalive_frames_sent;
    let rx0 = total_rx();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        active_pool.keepalive_snapshot().keepalive_frames_sent,
        sent0
    );
    assert_eq!(total_rx(), rx0);
    drop_blocking((dev, dev_off)).await?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_byte_aware_auto_activation_dtype_10_phone_ring_bf16_decode_and_q8_0_prefill()
-> TestResult {
    install_rustls();
    let llama_cfg_json = r#"{
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 10,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "vocab_size": 64,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0
    }"#;
    let cfg = ModelConfig::from_json_str(llama_cfg_json)?;
    let cdev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let model = Arc::new(build_seeded_random_model(cdev, &cfg, 0xA070_0010));
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
    let mut ref_engine =
        Engine::new(Arc::clone(&model), tok, GenerationConfig::default())?.with_force_cpu(true);
    ref_engine.policy.quant.kv = KvPrecision::F32;
    let ret = LocalDirectReturnListener::bind_loopback()?;
    let (workers, _nans) = spawn_ring_workers(
        &model,
        &ref_engine.policy,
        ret.http_peer_url(),
        Duration::ZERO,
    )
    .await?;

    let prefill_toks: Vec<u32> = (0..256_u32)
        .map(|i| (i * 7 + 3).rem_euclid(60) + 1)
        .collect();
    let decode_toks: [u32; 3] = [17, 43, 59];
    let full_range = LayerRange {
        start: 0,
        end: 10,
        device: 0,
    };
    let mono_exec: Arc<dyn LayerRangeExecutor> = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(&model), full_range, ref_engine.policy.clone())?
            .with_cpu_only(),
    );
    let mono_plan = flm_engine::device::DevicePlacementPlan {
        split_mode: flm_engine::device::SplitMode::Layer,
        ranges: vec![full_range],
        embed_device: 0,
        head_device: 0,
    };
    let mut ref_pipe = flm_engine::device::LayerRangePipeline::new(
        Arc::clone(&model),
        mono_plan,
        vec![mono_exec],
    )?;
    let mut ref_pre = vec![0.0_f32; 64];
    ref_pipe.forward(&prefill_toks, &mut ref_pre)?;
    let mut ref_dec = Vec::with_capacity(decode_toks.len());
    for &t in &decode_toks {
        let mut out = vec![0.0_f32; 64];
        ref_pipe.forward(&[t], &mut out)?;
        ref_dec.push(out);
    }

    let peers: Vec<_> = workers
        .iter()
        .enumerate()
        .map(|(i, w)| {
            peer_entry(
                &format!("auto-w-{i:02}"),
                w.url(),
                Some(LayerRangeSpec {
                    start: i,
                    end: i + 1,
                }),
            )
        })
        .collect();
    let placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: WireActivationDType::Auto,
        topology: PipelineTopology::Ring,
        ring_transport: RingTransportMode::BinaryDirect,
        prefill_microbatch_tokens: Some(256),
        wire_keepalive_ms: Some(0),
        peers,
        ..PlacementConfig::default()
    };
    placement.validate()?;

    let tel = Arc::new(BinaryRingTelemetry::new());
    let (mc, pc, re) = (
        Arc::clone(&model),
        ref_engine.policy.clone(),
        ret.endpoint().clone(),
    );
    tokio::task::spawn_blocking(move || -> TestResult {
        let mut pipe = build_layer_range_pipeline_with_return(
            mc,
            &pc,
            &placement,
            None,
            Some(&re),
            Some(Arc::clone(&tel)),
        )?
        .with_session_id("auto-10phone");

        // 256-tok prefill micro-batch = 32 KiB as bf16 (> 16 KiB) -> Q8_0 on 10-phone ring!
        let mut got_pre = vec![0.0_f32; 64];
        pipe.forward(&prefill_toks, &mut got_pre)?;
        let s_pre = tel.snapshot();
        assert_eq!(
            (s_pre.q8_0_forward_frames, s_pre.bf16_forward_frames),
            (1, 0)
        );
        let pre_cos = cosine_similarity(&ref_pre, &got_pre);
        assert!(pre_cos > 0.995, "prefill cosine {pre_cos:.6} <= 0.995");

        // 1-tok decode = 128 B as bf16 (<= 16 KiB) -> stays Bf16 on 10-phone ring!
        for (&tok, want) in decode_toks.iter().zip(&ref_dec) {
            let mut got = vec![0.0_f32; 64];
            pipe.forward(&[tok], &mut got)?;
            let dec_cos = cosine_similarity(want, &got);
            assert!(dec_cos > 0.995, "decode cosine {dec_cos:.6} <= 0.995");
        }
        let s_dec = tel.snapshot();
        assert_eq!(
            (s_dec.q8_0_forward_frames, s_dec.bf16_forward_frames),
            (1, 3)
        );
        Ok(())
    })
    .await??;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_inband_ring_controls_checkpoints_telemetry_nan_lapwait_linklost_and_gpu_wake()
-> TestResult {
    install_rustls();
    let (model, engine) = build_test_model(4, 2, 64, 256, 0xC077_0004)?;
    let ret = LocalDirectReturnListener::bind_loopback()?;
    let (mut workers, nan_flags) =
        spawn_ring_workers(&model, &engine.policy, ret.http_peer_url(), Duration::ZERO).await?;
    let hops = build_hops(&workers, ActivationDType::F32);
    let pool = Arc::new(BinaryRingWsPool::with_keepalive_ms(0));
    let dev = build_ring_client_async(workers[0].url(), ActivationDType::F32, &ret, pool).await?;
    assert!(!dev.is_gpu_prewake_enabled());

    let (dc, hc) = (Arc::clone(&dev), hops.clone());
    tokio::task::spawn_blocking(move || -> TestResult {
        let req = |pos, m, sc| make_hidden_req("ctrl-ring", pos, m, sc);
        let _pre =
            dc.forward_chain_with_control(&req(0, 4, 0.03), &hc, RingFrameControl::default())?;
        // Save slot 0 (pinned system prefix) and slot 1 cleanly across the binary WS ring.
        let save0 = RingFrameControl {
            save_slot: Some(0),
            ..RingFrameControl::default()
        };
        let golden4 = dc.forward_chain_with_control(&req(4, 1, 0.05), &hc, save0)?;
        let save1 = RingFrameControl {
            save_slot: Some(1),
            ..RingFrameControl::default()
        };
        let golden5 = dc.forward_chain_with_control(&req(5, 1, 0.02), &hc, save1)?;
        let spec = RingFrameControl {
            spec_verify: true,
            ..RingFrameControl::default()
        };
        let _sp = dc.forward_chain_with_control(&req(6, 3, 0.04), &hc, spec)?;
        // Truncate `seq_pos` 9 -> 5 FIRST, then save slot 2 (must match `golden5` bit-exactly!).
        let rb_save = RingFrameControl {
            rollback_to_pos: Some(5),
            save_slot: Some(2),
            ..RingFrameControl::default()
        };
        let _rb = dc.forward_chain_with_control(&req(5, 1, 0.08), &hc, rb_save)?;
        let load2 = RingFrameControl {
            reset_before: true,
            load_slot: Some(2),
            ..RingFrameControl::default()
        };
        let from_rb_slot2 = dc.forward_chain_with_control(&req(5, 1, 0.02), &hc, load2)?;
        for (&w, &g) in golden5.hidden_state.iter().zip(&from_rb_slot2.hidden_state) {
            assert_eq!(w.to_bits(), g.to_bits());
        }
        // Ambiguous simultaneous `save_slot` + `load_slot` must reject with 400 Bad Request.
        let ambig = RingFrameControl {
            save_slot: Some(1),
            load_slot: Some(1),
            ..RingFrameControl::default()
        };
        let ambig_err = dc
            .forward_chain_with_control(&req(6, 1, 0.01), &hc, ambig)
            .expect_err("simultaneous save_slot + load_slot must return 400");
        assert!(ambig_err.to_string().contains("ambiguous simultaneous"));
        // Drop slot 2, reset to 0, then restore slot 0 (pinned prefix at pos 4) bit-identically.
        let rst_drop = RingFrameControl {
            reset_before: true,
            drop_slots: [Some(2), None],
            ..RingFrameControl::default()
        };
        let _other = dc.forward_chain_with_control(&req(0, 2, 0.09), &hc, rst_drop)?;
        let rst_load0 = RingFrameControl {
            reset_before: true,
            load_slot: Some(0),
            ..RingFrameControl::default()
        };
        let restored0 = dc.forward_chain_with_control(&req(4, 1, 0.05), &hc, rst_load0)?;
        for (&w, &g) in golden4.hidden_state.iter().zip(&restored0.hidden_state) {
            assert_eq!(w.to_bits(), g.to_bits());
        }

        let lap = dc.latest_lap_telemetry().ok_or("missing lap telemetry")?;
        assert_eq!(lap.hop_count, 4);
        assert!(lap.total_worker_compute_ms > 0.0 && lap.last_lap_ms > 0.0);
        assert!((0.0..=1.0).contains(&lap.network_share));
        assert!(lap.one_ema_ms > 0.0 && lap.spec_ema_ms > 0.0 && lap.prefill_ema_ms > 0.0);
        assert!(lap.wire_amax.is_finite() && lap.wire_amax > 0.0);
        assert!(dc.latest_network_share().is_some());

        let drop_all = RingFrameControl {
            drop_slots: [Some(DROP_ALL_CHECKPOINT_SLOTS), None],
            ..RingFrameControl::default()
        };
        let _d = dc.forward_chain_with_control(&req(5, 1, 0.02), &hc, drop_all)?;
        let load_miss = RingFrameControl {
            load_slot: Some(0),
            ..RingFrameControl::default()
        };
        let err = dc
            .forward_chain_with_control(&req(4, 1, 0.05), &hc, load_miss)
            .expect_err("load_slot=0 must fail after DROP_ALL_CHECKPOINT_SLOTS");
        assert!(err.to_string().contains("404") && err.to_string().contains("checkpoint slot 0"));
        Ok(())
    })
    .await??;

    for w in &workers {
        let wt = w.telemetry();
        assert_eq!(
            (
                wt.checkpoints_saved,
                wt.checkpoints_loaded,
                wt.checkpoints_dropped
            ),
            (3, 2, 2)
        );
    }

    // Exact wire NaN worker stage localization (`layers 2..3`, token offset 1 -> `seq_pos=7`).
    nan_flags[2].store(true, Ordering::Release);
    let (dn, hn) = (Arc::clone(&dev), hops.clone());
    let nan_err = tokio::task::spawn_blocking(move || {
        dn.forward_chain_with_control(
            &make_hidden_req("ctrl-ring", 6, 2, 0.03),
            &hn,
            RingFrameControl::default(),
        )
    })
    .await?
    .expect_err("synthetic NaN must fail immediately");
    nan_flags[2].store(false, Ordering::Release);
    let msg = nan_err.to_string();
    assert!(msg.contains("NaN") && msg.contains("layers 2..3") && msg.contains("seq_pos=7"));

    verify_chained_wavefront_lap_wait(&model, &engine.policy, &ret).await?;
    verify_battery_gated_gpu_wake(&model, &engine.policy, &dev).await?;

    // Instant `< 200 ms` fail-fast when mid-ring neighbor `1..2` is dead.
    workers[1].kill().await;
    let (dd, t0) = (Arc::clone(&dev), Instant::now());
    let dead_err = tokio::task::spawn_blocking(move || {
        dd.forward_chain_with_control(
            &make_hidden_req("dead-hop", 0, 1, 0.05),
            &hops,
            RingFrameControl::default(),
        )
    })
    .await?
    .expect_err("dead mid-ring worker must fail fast");
    assert!(t0.elapsed() < Duration::from_millis(200));
    match dead_err {
        RemoteLayerRangeError::PeerStatus { status, body, .. } => {
            assert_eq!(status, 502);
            assert!(body.contains("ring link lost to downstream stage 1..2"));
        }
        other => return Err(format!("expected 502 PeerStatus, got {other}").into()),
    }
    drop_blocking(dev).await?;
    Ok(())
}

async fn verify_chained_wavefront_lap_wait(
    _model: &Arc<Model>,
    _policy: &flm_common::policy::ExecutionPolicy,
    ret: &LocalDirectReturnListener,
) -> TestResult {
    // 2-stage ring with 85 ms per-stage latency: lap 0 takes ~170 ms, subsequent chained chunks
    // complete ~85 ms apart (each well within the 450 ms per-lap timeout even under heavy CI load),
    // while total wall time across 6 queued chunks exceeds 550 ms (> 450 ms un-chained budget!).
    let (m2, e2) = build_test_model(2, 2, 64, 64, 0x1A90_0002)?;
    let (slow, _) = spawn_ring_workers(
        &m2,
        &e2.policy,
        ret.http_peer_url(),
        Duration::from_millis(85),
    )
    .await?;
    let hops = build_hops(&slow, ActivationDType::Bf16);
    let (url0, ep) = (slow[0].url(), ret.endpoint().clone());
    let t0 = Instant::now();
    let out = tokio::task::spawn_blocking(move || -> TestResult<_> {
        let range0 = LayerRange {
            start: 0,
            end: 1,
            device: 0,
        };
        let dev = RemoteLayerRangeDevice::new(
            &url0,
            range0,
            64,
            ActivationDType::Bf16,
            &RemotePeerAuth::None,
        )?
        .with_ring_transport(RingTransportMode::BinaryDirect)
        .with_direct_return(ep)
        .with_ws_pool(Arc::new(BinaryRingWsPool::with_keepalive_ms(0)))
        .with_lap_timeout(Duration::from_millis(450));
        let batch: Vec<_> = (0..6)
            .map(|k| make_hidden_req("lapwait", k, 1, 0.1))
            .collect();
        Ok(dev.forward_chain_wavefront(&batch, &hops)?)
    })
    .await??;
    assert_eq!(out.len(), 6);
    assert!(t0.elapsed() > Duration::from_millis(450));
    Ok(())
}

struct ResetEmbeddedOptIn;

impl Drop for ResetEmbeddedOptIn {
    fn drop(&mut self) {
        set_embedded_gpu_prewake_opt_in(false);
    }
}

async fn verify_battery_gated_gpu_wake(
    model: &Arc<Model>,
    policy: &flm_common::policy::ExecutionPolicy,
    disabled_client: &Arc<RemoteLayerRangeDevice>,
) -> TestResult {
    let dc = Arc::clone(disabled_client);
    assert!(!tokio::task::spawn_blocking(move || dc.send_gpu_prewake(0, 10)).await??);

    let r0 = LayerRange {
        start: 0,
        end: 1,
        device: 0,
    };
    let e_off = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(model), r0, policy.clone())?.with_cpu_only(),
    );
    let e_off_copy = Arc::clone(&e_off);
    let w_off = LiveWorker::spawn("wake-off", e_off_copy, WorkerOptions::default()).await?;

    let e_on = Arc::new(
        LocalLayerRangeExecutor::new(Arc::clone(model), r0, policy.clone())?
            .with_cpu_only()
            .with_gpu_prewake(true),
    );
    let w_on = LiveWorker::spawn(
        "wake-on",
        e_on,
        WorkerOptions {
            placement: PlacementConfig {
                gpu_prewake: true,
                ..PlacementConfig::default()
            },
            ..WorkerOptions::default()
        },
    )
    .await?;

    let mk_client = |url: String| async move {
        tokio::task::spawn_blocking(move || {
            RemoteLayerRangeDevice::new(&url, r0, 64, ActivationDType::Bf16, &RemotePeerAuth::None)
                .map(|d| {
                    Arc::new(
                        d.with_ws_pool(Arc::new(BinaryRingWsPool::with_keepalive_ms(0)))
                            .with_gpu_prewake(true),
                    )
                })
        })
        .await
    };
    let wake = |c: &Arc<RemoteLayerRangeDevice>, pos: u32, ms: u16| {
        let cc = Arc::clone(c);
        async move {
            assert!(tokio::task::spawn_blocking(move || cc.send_gpu_prewake(pos, ms)).await??);
            tokio::time::sleep(Duration::from_millis(25)).await;
            TestResult::Ok(())
        }
    };

    let c_off = mk_client(w_off.url()).await??;
    wake(&c_off, 1, 12).await?;
    assert_eq!(w_off.telemetry().gpu_prewake_rejected_disabled, 1);
    assert_eq!(w_off.telemetry().gpu_prewake_accepted, 0);

    let c_on = mk_client(w_on.url()).await??;
    w_on.set_power(Some(power_dto(95, false, false)));
    wake(&c_on, 2, 12).await?;
    assert_eq!(w_on.telemetry().gpu_prewake_suppressed_battery, 1);
    assert_eq!(w_on.telemetry().gpu_prewake_accepted, 0);

    w_on.set_power(Some(power_dto(100, true, true)));
    wake(&c_on, 3, 12).await?;
    assert_eq!(w_on.telemetry().gpu_prewake_suppressed_battery, 2);

    // `thermal_status_level >= THERMAL_STATUS_MODERATE` suppresses even when `thermal_throttling == false`.
    let mut moderate = power_dto(100, true, false);
    moderate.thermal_status_level = THERMAL_STATUS_MODERATE;
    w_on.set_power(Some(moderate));
    wake(&c_on, 4, 12).await?;
    assert_eq!(w_on.telemetry().gpu_prewake_suppressed_battery, 3);
    assert_eq!(w_on.telemetry().gpu_prewake_accepted, 0);

    // Embedded opt-in without CLI opt-in and 0 paired peers suppresses even when plugged & cool!
    {
        let _guard = ResetEmbeddedOptIn;
        flm_serve::embedded::set_embedded_paired_peer_count(0);
        set_embedded_gpu_prewake_opt_in(true);
        w_off.set_power(Some(power_dto(100, true, false)));
        wake(&c_off, 5, 12).await?;
        assert_eq!(w_off.telemetry().gpu_prewake_suppressed_battery, 1);
        assert_eq!(w_off.telemetry().gpu_prewake_accepted, 0);

        // Live-paired peer with executor flag STILL false must reject (never lie on `accepted`)!
        let adm = flm_serve::embedded::update_embedded_server_mobile_telemetry(
            flm_serve::embedded::MobileDeviceTelemetryDto {
                thermal_status: 0,
                battery_percent: 100,
                is_plugged_in: true,
                requested_speculative_depth: 2,
            },
        );
        assert!(adm.allow_request);
        flm_serve::embedded::set_embedded_paired_peer_count(1);
        let rejected_before = w_off.telemetry().gpu_prewake_rejected_disabled;
        wake(&c_off, 51, 12).await?;
        assert_eq!(
            w_off.telemetry().gpu_prewake_rejected_disabled,
            rejected_before + 1
        );
        assert_eq!(w_off.telemetry().gpu_prewake_accepted, 0);

        // Once live toggle activates `e_off.set_gpu_prewake(true)` on a charging peer, accept!
        e_off.set_gpu_prewake(true);
        wake(&c_off, 52, 12).await?;
        assert_eq!(w_off.telemetry().gpu_prewake_accepted, 1);
        e_off.set_gpu_prewake(false);
        flm_serve::embedded::set_embedded_paired_peer_count(0);
    }

    w_on.set_power(Some(power_dto(100, true, false)));
    wake(&c_on, 6, 500).await?;
    assert_eq!(w_on.telemetry().gpu_prewake_accepted, 1);

    // Strata binary WS stream accepts `KeepAlive` and `GpuWake` without returning `400 Error`.
    let pack = tempfile::tempdir()?;
    write_synthetic_strata_pack(
        pack.path(),
        SyntheticStrataOptions {
            expert_format: StrataExpertFormat::Q3kIq4Nl,
            seed: 0x57AA_0001,
            nvfp4_ple: false,
        },
    )?;
    let sm = Arc::new(StrataModel::open(
        pack.path(),
        StrataModelOpenOptions {
            device_profile: probe_strata_device_profile(None),
            ..StrataModelOpenOptions::default()
        },
    )?);
    let sw = Arc::new(StrataLayerRangeWorker::new(sm, 0..1)?);
    let sb: Arc<dyn InferenceBackend> = Arc::new(StrataShardServingBackend::new(
        Arc::new(MockBackend::new("strata-ka")),
        sw,
    ));
    let ws_srv = LiveWorker::spawn_backend(sb, WorkerOptions::default()).await?;
    let ws_url = format!("ws://{}{STRATA_SHARD_STREAM_PATH}", ws_srv.addr);
    let (mut sock, _) = tokio_tungstenite::connect_async(&ws_url).await?;
    sock.send(WsMessage::Binary(KEEPALIVE_WIRE_FRAME.as_slice().into()))
        .await?;
    let wake_raw = RingBinaryGpuWakeFrame {
        seq_pos: 2,
        budget_ms: 10,
    }
    .encode();
    sock.send(WsMessage::Binary(wake_raw.into())).await?;
    let reply = tokio::time::timeout(Duration::from_millis(120), sock.next()).await;
    assert!(
        matches!(reply, Err(_elapsed)),
        "Strata KeepAlive/GpuWake must not return a 400 error frame"
    );
    assert_eq!(ws_srv.telemetry().keepalive_frames_received, 1);
    assert_eq!(ws_srv.telemetry().gpu_prewake_rejected_disabled, 1);
    drop_blocking((c_off, c_on)).await?;
    Ok(())
}
