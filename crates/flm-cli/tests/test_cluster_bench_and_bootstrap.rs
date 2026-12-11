// verification-level: V5
//! End-to-end verification for the Day-1 20-Phone Arrival Toolkit:
//! 1. `flm cluster bench --iters 5 --json` and `--live-forward` across **20 live Axum HTTP workers**
//!    with 1 intentionally delayed `35 ms` straggler phone (`phone-13`), verifying all 20 phones
//!    measured, the exact straggler flagged, `q8_0` wire payloads computed, and live end-to-end
//!    1-token decode + `K = 4` speculative batch ring latency & `tok/s` reported!
//! 2. `flm cluster plan --model deepseek-v3-671b --phones 4x12G,10x16G,6x24G --bits 3.4 --sort-by-ram --emit-bootstrap`:
//!    verifies descending-RAM sorting, mobile Vulkan `maxStorageBufferRange` advisory note,
//!    `python3 -m py_compile`, `--dry-run`, `--adb --dry-run`, and full `--output-dir` bundle
//!    where every generated head & worker `O(1)` ring-neighbor `agent.toml` validates in Rust!
//! 3. Zero-copy remote HTTP `Range` (`206 Partial Content`) Strata shard serving via
//!    `prepare_strata_serve_backends("http://127.0.0.1:<port>/pack")` (workers + ring head) +
//!    live `OpenAI` `/v1/completions` and `flm cluster bench --live-forward`!
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap, net::SocketAddr, path::Path, process::Command, sync::Arc, time::Duration,
};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path as AxumPath, State},
    http::{
        HeaderMap, HeaderValue, StatusCode,
        header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, RANGE},
    },
    response::{IntoResponse, Response},
    routing::{get, post},
};
use flm_cli::{
    backend::BackendKind,
    cmd::{
        ServeArgs,
        cluster::{
            ClusterBenchCliArgs, ClusterPlanCliArgs, PeerReachability,
            execute_cluster_bench_command, execute_cluster_plan_command,
            format_cluster_bench_table, format_cluster_bootstrap_python, format_cluster_plan_table,
            try_dispatch_cluster_or_pair_cli,
        },
        serve_layer_range::LayerRangeRole,
        serve_strata_shard::prepare_strata_serve_backends,
    },
};
use flm_config::{
    CONFIG_FILE_NAME, FlmConfig,
    placement::{
        ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
        PlacementConfig, WireActivationDType,
    },
};
use flm_engine::device::{
    ActivationDType, CONTENT_TYPE_OCTET_STREAM, HEADER_ACTIVATION_DTYPE, HEADER_BATCH_TOKENS,
    HEADER_END_LAYER, HEADER_EXECUTED_DEVICE, HEADER_FLM_RING_HOPS, HEADER_HIDDEN_SIZE,
    HEADER_SEQ_POS, HEADER_START_LAYER, LAYER_RANGE_FORWARD_PATH, RingHopSpec,
};
use flm_model::strata::{
    StrataExpertFormat, SyntheticStrataOptions, build_synthetic_strata_pack_files,
};
use flm_runtime::cluster_planner::{BYTES_PER_GIB, PlannedNodeRole};
use flm_serve::{
    AppState, CapabilitiesResponse, ServeConfig,
    api::layer_range::MAX_RING_HOPS,
    build_router,
    names::{PATH_V1_COMPLETIONS, PATH_V1_FLM_CAPABILITIES},
};
use serde::{Deserialize, Serialize};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

const TWENTY_PHONES: usize = 20;
const LAYERS_PER_PHONE: usize = 3;
const STRAGGLER_INDEX: usize = 13;
const STRAGGLER_DELAY: Duration = Duration::from_millis(35);
const BENCH_HIDDEN: usize = 64;

#[derive(Clone)]
struct MockPhoneState {
    index: usize,
    start_layer: usize,
    end_layer: usize,
    delay: Duration,
    client: reqwest::Client,
}

#[derive(Serialize)]
struct MockPhoneDevice {
    device_name: String,
    platform: &'static str,
    execution_path: &'static str,
    unified_memory: bool,
    vram_free_mb: u64,
    vram_total_mb: u64,
}

#[derive(Serialize)]
struct MockPhoneLayerInfo {
    start_layer: usize,
    end_layer: usize,
    active_layer_weight_bytes: u64,
    active_sessions: usize,
    max_sessions: usize,
    gpu_enabled: bool,
    max_ring_hops: usize,
}

#[derive(Serialize)]
struct MockPhoneCaps {
    model: &'static str,
    supports_reasoning: bool,
    supports_tools: bool,
    constrained_decoding: bool,
    max_context_length: usize,
    quantization: &'static str,
    device: MockPhoneDevice,
    layer_range_info: MockPhoneLayerInfo,
}

struct SpawnedServer {
    addr: SocketAddr,
    stop_tx: Option<oneshot::Sender<()>>,
    handle: Option<JoinHandle<()>>,
}

impl SpawnedServer {
    async fn spawn(app: Router) -> TestResult<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        Self::spawn_on(listener, app)
    }

    fn spawn_on(listener: TcpListener, app: Router) -> TestResult<Self> {
        let addr = listener.local_addr()?;
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let srv = axum::serve(listener, app).with_graceful_shutdown(async move {
                if let Err(err) = rx.await {
                    tracing::trace!(error = %err, "SpawnedServer shutdown sender dropped");
                }
            });
            if let Err(err) = srv.await {
                tracing::debug!(error = %err, "SpawnedServer finished with error");
            }
        });
        Ok(Self {
            addr,
            stop_tx: Some(tx),
            handle: Some(handle),
        })
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    async fn shutdown(&mut self) {
        if let Some(tx) = self.stop_tx.take()
            && tx.send(()).is_err()
        {
            tracing::trace!("SpawnedServer already terminated");
        }
        if let Some(h) = self.handle.take()
            && let Err(err) = h.await
        {
            tracing::debug!(error = %err, "SpawnedServer join error");
        }
    }
}

impl Drop for SpawnedServer {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let sent = tx.send(());
            tracing::trace!(closed = sent.is_err(), "SpawnedServer dropped");
        }
    }
}

async fn mock_phone_capabilities(State(st): State<MockPhoneState>) -> Json<MockPhoneCaps> {
    if !st.delay.is_zero() {
        tokio::time::sleep(st.delay).await;
    }
    Json(MockPhoneCaps {
        model: "qwen3.5-397b-a17b",
        supports_reasoning: true,
        supports_tools: true,
        constrained_decoding: true,
        max_context_length: 32_768,
        quantization: "q4_k",
        device: MockPhoneDevice {
            device_name: format!("Adreno-Phone-{:02}", st.index),
            platform: "vulkan",
            execution_path: "gpu-vulkan",
            unified_memory: true,
            vram_free_mb: 12_288 + (st.index as u64) * 64,
            vram_total_mb: 16_384,
        },
        layer_range_info: MockPhoneLayerInfo {
            start_layer: st.start_layer,
            end_layer: st.end_layer,
            active_layer_weight_bytes: 128 * 1024 * 1024,
            active_sessions: 1,
            max_sessions: 8,
            gpu_enabled: true,
            max_ring_hops: MAX_RING_HOPS,
        },
    })
}

fn header_to_usize(headers: &HeaderMap, name: &'static str) -> Option<usize> {
    let val = headers.get(name)?;
    let text = match val.to_str() {
        Ok(s) => s,
        Err(err) => {
            tracing::trace!(error = %err, "non-utf8 mock header");
            return None;
        }
    };
    match text.trim().parse() {
        Ok(n) => Some(n),
        Err(err) => {
            tracing::trace!(error = %err, "non-integer mock header");
            None
        }
    }
}

async fn mock_phone_forward(
    State(st): State<MockPhoneState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !st.delay.is_zero() {
        tokio::time::sleep(st.delay).await;
    }
    let Some(dtype_hdr) = headers.get(HEADER_ACTIVATION_DTYPE) else {
        return (StatusCode::BAD_REQUEST, "missing dtype").into_response();
    };
    let Ok(dtype_str) = dtype_hdr.to_str() else {
        return (StatusCode::BAD_REQUEST, "non-utf8 dtype").into_response();
    };
    let Ok(dtype) = ActivationDType::parse(dtype_str) else {
        return (StatusCode::BAD_REQUEST, "bad dtype").into_response();
    };
    let (Some(batch_tokens), Some(hidden_size), Some(start_layer), Some(end_layer)) = (
        header_to_usize(&headers, HEADER_BATCH_TOKENS),
        header_to_usize(&headers, HEADER_HIDDEN_SIZE),
        header_to_usize(&headers, HEADER_START_LAYER),
        header_to_usize(&headers, HEADER_END_LAYER),
    ) else {
        return (StatusCode::BAD_REQUEST, "missing shape headers").into_response();
    };
    let mut vals = vec![0.0_f32; batch_tokens * hidden_size];
    if let Err(err) = dtype.decode(&body, &mut vals) {
        return (StatusCode::BAD_REQUEST, err.to_string()).into_response();
    }
    for v in &mut vals {
        *v *= 0.999;
    }

    let hops: Vec<RingHopSpec> = match headers.get(HEADER_FLM_RING_HOPS) {
        Some(raw) => {
            let Ok(raw_str) = raw.to_str() else {
                return (StatusCode::BAD_REQUEST, "non-utf8 ring hops").into_response();
            };
            match serde_json::from_str(raw_str) {
                Ok(parsed) => parsed,
                Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
            }
        }
        None => Vec::new(),
    };

    let (final_bytes, final_dtype, final_end) = if let Some((next, rest)) = hops.split_first() {
        let mut next_body = Vec::with_capacity(next.dtype.wire_byte_len(vals.len()));
        next.dtype.encode(&vals, &mut next_body);
        let url = format!(
            "{}{LAYER_RANGE_FORWARD_PATH}",
            next.endpoint.trim_end_matches('/')
        );
        let mut req = st
            .client
            .post(&url)
            .header(CONTENT_TYPE, CONTENT_TYPE_OCTET_STREAM)
            .header(HEADER_ACTIVATION_DTYPE, next.dtype.as_str())
            .header(HEADER_BATCH_TOKENS, batch_tokens.to_string())
            .header(HEADER_HIDDEN_SIZE, hidden_size.to_string())
            .header(HEADER_START_LAYER, next.start_layer.to_string())
            .header(HEADER_END_LAYER, next.end_layer.to_string())
            .header(HEADER_SEQ_POS, "0")
            .body(next_body);
        if !rest.is_empty() {
            match serde_json::to_string(rest) {
                Ok(j) => req = req.header(HEADER_FLM_RING_HOPS, j),
                Err(err) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response();
                }
            }
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(err) => return (StatusCode::BAD_GATEWAY, err.to_string()).into_response(),
        };
        if !resp.status().is_success() {
            return (StatusCode::BAD_GATEWAY, "downstream hop failed").into_response();
        }
        let end_l = header_to_usize(resp.headers(), HEADER_END_LAYER).unwrap_or(next.end_layer);
        let out_dt = rest.last().map_or(next.dtype, |h| h.dtype);
        match resp.bytes().await {
            Ok(b) => (b.to_vec(), out_dt, end_l),
            Err(err) => return (StatusCode::BAD_GATEWAY, err.to_string()).into_response(),
        }
    } else {
        let mut out = Vec::with_capacity(dtype.wire_byte_len(vals.len()));
        dtype.encode(&vals, &mut out);
        (out, dtype, end_layer)
    };

    let mut resp = (StatusCode::OK, final_bytes).into_response();
    let hdrs = resp.headers_mut();
    hdrs.insert(
        CONTENT_TYPE,
        HeaderValue::from_static(CONTENT_TYPE_OCTET_STREAM),
    );
    hdrs.insert(
        HEADER_ACTIVATION_DTYPE,
        HeaderValue::from_static(final_dtype.as_str()),
    );
    hdrs.insert(HEADER_BATCH_TOKENS, HeaderValue::from(batch_tokens));
    hdrs.insert(HEADER_HIDDEN_SIZE, HeaderValue::from(hidden_size));
    hdrs.insert(HEADER_START_LAYER, HeaderValue::from(start_layer));
    hdrs.insert(HEADER_END_LAYER, HeaderValue::from(final_end));
    hdrs.insert(HEADER_EXECUTED_DEVICE, HeaderValue::from(st.index));
    resp
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_cluster_bench_twenty_phones_straggler_detection_and_live_forward() -> TestResult {
    let shared_client =
        flm_get::ReqwestHubTransport::from_config(&flm_get::HubClientConfig::default())
            .client()
            .clone();
    let mut servers = Vec::with_capacity(TWENTY_PHONES);
    let mut peers = Vec::with_capacity(TWENTY_PHONES);

    for idx in 0..TWENTY_PHONES {
        let start_layer = idx * LAYERS_PER_PHONE;
        let end_layer = start_layer + LAYERS_PER_PHONE;
        let delay = if idx == STRAGGLER_INDEX {
            STRAGGLER_DELAY
        } else {
            Duration::ZERO
        };
        let app = Router::new()
            .route(PATH_V1_FLM_CAPABILITIES, get(mock_phone_capabilities))
            .route(LAYER_RANGE_FORWARD_PATH, post(mock_phone_forward))
            .with_state(MockPhoneState {
                index: idx,
                start_layer,
                end_layer,
                delay,
                client: shared_client.clone(),
            });
        let srv = SpawnedServer::spawn(app).await?;
        peers.push(ClusterPeerConfig {
            name: format!("phone-{idx:02}"),
            url: srv.base_url(),
            token_ref: None,
            tls_cert_fp: None,
            roles: ClusterPeerRoles::pipeline_only(),
            layer_range: Some(LayerRangeSpec {
                start: start_layer,
                end: end_layer,
            }),
        });
        servers.push(srv);
    }

    let workdir = tempfile::tempdir()?;
    let cfg = FlmConfig {
        placement: PlacementConfig {
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: WireActivationDType::Auto,
            topology: PipelineTopology::Ring,
            peers,
            ..PlacementConfig::default()
        },
        ..FlmConfig::default()
    };
    std::fs::write(workdir.path().join(CONFIG_FILE_NAME), cfg.to_toml()?)?;

    // 1. Run `flm cluster bench --iters 5` + JSON roundtrip + human table check.
    let rtt_report = execute_cluster_bench_command(&ClusterBenchCliArgs {
        iters: 5,
        warmup: 1,
        hidden_size: 4096,
        batch_tokens: 1,
        prefill_tokens: 256,
        activation_dtype: "auto".to_owned(),
        live_forward: false,
        workdir: Some(workdir.path().to_path_buf()),
        ..ClusterBenchCliArgs::default()
    })?;
    let json_text = serde_json::to_string_pretty(&rtt_report)?;
    let parsed_back: flm_cli::cmd::cluster::ClusterBenchReport = serde_json::from_str(&json_text)?;
    assert_eq!(parsed_back.total_peers, TWENTY_PHONES);
    assert_eq!(parsed_back.healthy_peers, TWENTY_PHONES);
    assert_eq!(parsed_back.unreachable_peers, 0);
    assert_eq!(parsed_back.active_ring_stages, TWENTY_PHONES);
    assert_eq!(
        parsed_back.straggler_phones,
        vec![format!("phone-{STRAGGLER_INDEX:02}")],
        "must flag strictly the delayed 35 ms straggler phone, got {:?}",
        parsed_back.straggler_phones
    );
    assert_eq!(parsed_back.straggler_count, 1);
    for (idx, phone) in parsed_back.phones.iter().enumerate() {
        assert_eq!(phone.reachability, PeerReachability::Healthy);
        assert_eq!(phone.straggler, idx == STRAGGLER_INDEX);
        assert!(phone.p50_ms.is_some_and(|v| v > 0.0));
        assert!(
            phone
                .p95_ms
                .is_some_and(|v| v >= phone.p50_ms.unwrap_or(0.0))
        );
        assert!(
            phone
                .max_ms
                .is_some_and(|v| v >= phone.p95_ms.unwrap_or(0.0))
        );
        assert!(phone.jitter_ms.is_some_and(|v| v >= 0.0));
        assert_eq!(
            phone.device_name.as_deref(),
            Some(format!("Adreno-Phone-{idx:02}").as_str())
        );
        assert_eq!(phone.vram_free_mb, Some(12_288 + (idx as u64) * 64));
        assert_eq!(
            phone.served_layers.as_deref(),
            Some(
                format!(
                    "{}..{}",
                    idx * LAYERS_PER_PHONE,
                    (idx + 1) * LAYERS_PER_PHONE
                )
                .as_str()
            )
        );
    }
    assert!(
        parsed_back.phones[STRAGGLER_INDEX]
            .p50_ms
            .is_some_and(|ms| ms >= 30.0),
        "straggler p50 must reflect 35 ms delay"
    );
    // 20-phone ring auto-selects `q8_0`: 4096 / 32 * 34 = 4,352 B decode, 21,760 B spec(K=4), 1,114,112 B prefill(256)
    assert_eq!(parsed_back.wire_payload.activation_dtype, "q8_0");
    assert_eq!(parsed_back.wire_payload.decode_bytes, 4_352);
    assert_eq!(parsed_back.wire_payload.speculative_k4_bytes, 4_352 * 5);
    assert_eq!(parsed_back.wire_payload.prefill_bytes, 4_352 * 256);
    assert!(parsed_back.ring_rtt_sum_p50_ms >= 35.0);
    assert!(parsed_back.network_ceiling_decode_tok_per_s > 0.0);
    assert!(
        parsed_back.network_ceiling_speculative_k4_tok_per_s
            > parsed_back.network_ceiling_decode_tok_per_s * 2.5
    );

    // 2. Run `flm cluster bench --iters 5 --live-forward` across all 20 live phones!
    let live_report = execute_cluster_bench_command(&ClusterBenchCliArgs {
        iters: 5,
        warmup: 1,
        hidden_size: BENCH_HIDDEN,
        batch_tokens: 1,
        prefill_tokens: 256,
        activation_dtype: "auto".to_owned(),
        live_forward: true,
        workdir: Some(workdir.path().to_path_buf()),
        ..ClusterBenchCliArgs::default()
    })?;
    let live = live_report
        .live_forward
        .as_ref()
        .ok_or("live_forward report must be populated")?;
    assert_eq!(live.topology, "ring");
    assert_eq!(live.stages_traversed, TWENTY_PHONES);
    assert_eq!(
        live.total_layers_traversed,
        TWENTY_PHONES * LAYERS_PER_PHONE
    );
    assert!(
        live.decode_step_p50_ms >= 30.0,
        "20-phone live ring forward must traverse the 35 ms straggler, got {} ms",
        live.decode_step_p50_ms
    );
    assert!(live.decode_tok_per_s > 0.0);
    assert!(live.speculative_k4_step_p50_ms >= 30.0);
    assert!(live.speculative_k4_effective_tok_per_s > live.decode_tok_per_s);
    assert!(live.speculative_k4_peak_tok_per_s > live.speculative_k4_effective_tok_per_s);

    let table = format_cluster_bench_table(&live_report);
    assert!(
        table.contains("STRAGGLER"),
        "table must flag STRAGGLER: {table}"
    );
    assert!(
        table.contains("phone-13"),
        "table must name phone-13: {table}"
    );
    assert!(table.contains("Live Forward (ring, 20 stages, 60 layers)"));

    // Verify top-level CLI dispatch parses `flm --json cluster bench --iters 2 --warmup 0 --workdir ...` cleanly.
    let dispatched = try_dispatch_cluster_or_pair_cli([
        "flm",
        "--json",
        "cluster",
        "bench",
        "--iters",
        "2",
        "--warmup",
        "0",
        "--workdir",
        &workdir.path().to_string_lossy(),
    ])?;
    assert_eq!(dispatched, Some(()));

    for srv in &mut servers {
        srv.shutdown().await;
    }
    Ok(())
}

fn twenty_phone_plan_args() -> ClusterPlanCliArgs {
    ClusterPlanCliArgs {
        model: USB_ADB_TEST_MODEL.to_owned(),
        phones: Some(USB_ADB_TEST_PHONES.to_owned()),
        from_peers: false,
        adb_probe: false,
        serials: Vec::new(),
        exclude_serial: Vec::new(),
        arch: None,
        bits: Some(USB_ADB_TEST_BITS.to_owned()),
        context: 32_768,
        activation_dtype: "auto".to_owned(),
        topology: "ring".to_owned(),
        head_mode: "hybrid".to_owned(),
        microbatch: 256,
        draft_k: 4,
        prompt_tokens: 4096,
        no_standby: false,
        sort_by_ram: true,
        emit_toml: false,
        emit_bootstrap: true,
        workdir: None,
    }
}

#[test]
fn test_cluster_plan_sort_by_ram_and_emit_bootstrap_python_compiles_and_validates() -> TestResult {
    let base_args = twenty_phone_plan_args();

    let sorted_report = execute_cluster_plan_command(&base_args)?;
    assert_eq!(sorted_report.plan.num_layers, 61);
    assert_eq!(sorted_report.plan.assignments.len(), TWENTY_PHONES);
    assert!(sorted_report.plan.options.sort_nodes_by_ram);

    // Head is 24 GiB, and all primary workers are sorted in monotonically non-increasing RAM order!
    assert_eq!(
        sorted_report.plan.assignments[0].usable_ram_bytes,
        24 * BYTES_PER_GIB
    );
    let primary_rams: Vec<u64> = sorted_report
        .plan
        .assignments
        .iter()
        .filter(|a| {
            matches!(
                a.role,
                PlannedNodeRole::HeadAndPrimary { .. } | PlannedNodeRole::PrimaryWorker { .. }
            )
        })
        .map(|a| a.usable_ram_bytes)
        .collect();
    for pair in primary_rams.windows(2) {
        assert!(
            pair[0] >= pair[1],
            "--sort-by-ram must order primary phones descending by RAM, got {primary_rams:?}"
        );
    }
    assert!(
        sorted_report
            .plan
            .advisories
            .iter()
            .any(|note| note.contains("maxStorageBufferRange")),
        "plan must include mobile Vulkan maxStorageBufferRange note: {:?}",
        sorted_report.plan.advisories
    );
    let plan_table = format_cluster_plan_table(&sorted_report);
    assert!(plan_table.contains("maxStorageBufferRange"));

    // Contrast: `sort_by_ram: false` with `--use-all-nodes` preserves caller's explicit 12G-first worker ring order!
    let unsorted_report = flm_cli::cmd::cluster::execute_cluster_plan_command_with_use_all_nodes(
        &ClusterPlanCliArgs {
            sort_by_ram: false,
            emit_bootstrap: false,
            ..base_args
        },
        true,
    )?;
    assert_eq!(
        unsorted_report.plan.assignments[1].usable_ram_bytes,
        12 * BYTES_PER_GIB,
        "without --sort-by-ram, phone-00 (12 GiB) must stay first worker in caller ring order"
    );

    // Verify emitted Python 3 bootstrap script passes `py_compile`, `--dry-run`, `--adb --dry-run`,
    // and writes valid `head/agent.toml` + `workers/*/agent.toml` with strictly O(1) neighbor lists!
    let py_script = format_cluster_bootstrap_python(&sorted_report)?;
    assert!(py_script.starts_with("#!/usr/bin/env python3\n"));
    let tmp = tempfile::tempdir()?;
    let script_path = tmp.path().join("bootstrap_cluster.py");
    std::fs::write(&script_path, &py_script)?;

    let compile_out = Command::new("python3")
        .args(["-m", "py_compile"])
        .arg(&script_path)
        .output()?;
    assert!(
        compile_out.status.success(),
        "python3 -m py_compile failed: {}",
        String::from_utf8_lossy(&compile_out.stderr)
    );

    let dry_out = Command::new("python3")
        .arg(&script_path)
        .arg("--dry-run")
        .output()?;
    assert!(
        dry_out.status.success(),
        "bootstrap --dry-run failed: {}",
        String::from_utf8_lossy(&dry_out.stderr)
    );
    let dry_stdout = String::from_utf8_lossy(&dry_out.stdout);
    assert!(dry_stdout.contains("flm pull deepseek-v3-671b --layers"));
    assert!(dry_stdout.contains("flm serve deepseek-v3-671b"));
    assert!(dry_stdout.contains("Dry-run verified:"));

    let adb_dry_out = Command::new("python3")
        .arg(&script_path)
        .args([
            "--dry-run",
            "--adb",
            "--model-url",
            "http://192.168.1.50:8000/edge0-145b",
        ])
        .output()?;
    assert!(
        adb_dry_out.status.success(),
        "bootstrap --dry-run --adb failed: {}",
        String::from_utf8_lossy(&adb_dry_out.stderr)
    );
    let adb_stdout = String::from_utf8_lossy(&adb_dry_out.stdout);
    assert!(adb_stdout.contains("ADB dry-run plan"));
    assert!(
        adb_stdout
            .contains("streaming zero-copy HTTP Range from http://192.168.1.50:8000/edge0-145b")
    );

    let bundle_dir = tmp.path().join("emitted_configs");
    let emit_out = Command::new("python3")
        .arg(&script_path)
        .arg("--output-dir")
        .arg(&bundle_dir)
        .output()?;
    assert!(
        emit_out.status.success(),
        "bootstrap --output-dir failed: {}",
        String::from_utf8_lossy(&emit_out.stderr)
    );

    let head_toml_str = std::fs::read_to_string(bundle_dir.join("head").join("agent.toml"))?;
    let head_cfg = FlmConfig::from_toml(&head_toml_str)?;
    head_cfg.placement.validate()?;
    let expected_workers =
        sorted_report.plan.perf.remote_stage_count + sorted_report.plan.perf.standby_replica_count;
    assert!((15..TWENTY_PHONES).contains(&expected_workers));
    assert_eq!(head_cfg.placement.peers.len(), expected_workers);

    let workers_dir = bundle_dir.join("workers");
    let mut worker_count = 0usize;
    for entry_res in std::fs::read_dir(&workers_dir)? {
        let entry = entry_res?;
        let w_toml = std::fs::read_to_string(entry.path().join("agent.toml"))?;
        let w_cfg = FlmConfig::from_toml(&w_toml)?;
        w_cfg.placement.validate()?;
        assert!(w_cfg.placement.layer_range.is_some());
        assert!(
            w_cfg.placement.peers.len() <= 3,
            "worker O(1) neighbor list must hold only immediate next stage + its standbys, got {}",
            w_cfg.placement.peers.len()
        );
        worker_count += 1;
    }
    assert_eq!(worker_count, expected_workers);
    Ok(())
}

async fn serve_http_range_pack_file(
    State(files): State<Arc<BTreeMap<String, Vec<u8>>>>,
    AxumPath(rel): AxumPath<String>,
    headers: HeaderMap,
) -> Response {
    let Some(data) = files.get(&rel) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let total = data.len();
    if let Some(range_hdr) = headers.get(RANGE)
        && let Ok(range_val) = range_hdr.to_str()
        && let Some(spec) = range_val.strip_prefix("bytes=")
        && let Some((s_str, e_str)) = spec.split_once('-')
        && let Ok(start) = s_str.trim().parse::<usize>()
    {
        if start >= total {
            return StatusCode::RANGE_NOT_SATISFIABLE.into_response();
        }
        let end_incl = if e_str.trim().is_empty() {
            total - 1
        } else {
            e_str
                .trim()
                .parse::<usize>()
                .map_or(total - 1, |e| e.min(total - 1))
        };
        if start <= end_incl {
            let slice = data[start..=end_incl].to_vec();
            let len = slice.len();
            let mut resp = (StatusCode::PARTIAL_CONTENT, slice).into_response();
            let h = resp.headers_mut();
            h.insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
            h.insert(CONTENT_LENGTH, HeaderValue::from(len));
            match HeaderValue::from_str(&format!("bytes {start}-{end_incl}/{total}")) {
                Ok(cr) => {
                    h.insert(CONTENT_RANGE, cr);
                }
                Err(err) => tracing::warn!(error = %err, "invalid Content-Range header"),
            }
            return resp;
        }
    }
    let mut resp = (StatusCode::OK, data.clone()).into_response();
    resp.headers_mut()
        .insert(ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    resp.headers_mut()
        .insert(CONTENT_LENGTH, HeaderValue::from(total));
    resp
}

#[derive(Serialize)]
struct SimpleCompReq<'a> {
    model: &'a str,
    prompt: &'a str,
    max_tokens: usize,
    temperature: f32,
}

#[derive(Deserialize)]
struct SimpleCompChoice {
    text: String,
}

#[derive(Deserialize)]
struct SimpleCompResp {
    choices: Vec<SimpleCompChoice>,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn test_serve_strata_shards_from_zero_copy_http_range_url_and_bench_live() -> TestResult {
    let pack_files = Arc::new(build_synthetic_strata_pack_files(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 77,
        nvfp4_ple: false,
    })?);
    let pack_router = Router::new()
        .route("/strata-pack/{*rel}", get(serve_http_range_pack_file))
        .with_state(pack_files);
    let mut laptop_http = SpawnedServer::spawn(pack_router).await?;
    let pack_url = format!("{}/strata-pack", laptop_http.base_url());
    let pack_path = Path::new(&pack_url);

    let make_serve_args = |layers: Option<&'static str>| ServeArgs {
        model_dir: pack_path,
        arch: None,
        host: "127.0.0.1",
        port: 0,
        verbose: false,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: None,
        moe_prefetch: None,
        threads: Some(1),
        threads_batch: Some(1),
        layers,
        activation_dtype: Some("f32"),
        topology: Some("ring"),
        ring_transport: None,
        prefill_microbatch: Some(16),
        mtp_draft_tokens: None,
        gpu_prewake: false,
        pair_listen: false,
        node_name: None,
        prefill_ondemand: false,
    };

    let make_peer =
        |name: &str, url: String, layer_range: Option<LayerRangeSpec>| ClusterPeerConfig {
            name: name.to_owned(),
            url,
            token_ref: None,
            tls_cert_fp: None,
            roles: ClusterPeerRoles::pipeline_only(),
            layer_range,
        };
    let w2_listener = TcpListener::bind("127.0.0.1:0").await?;
    let w1_listener = TcpListener::bind("127.0.0.1:0").await?;
    let head_listener = TcpListener::bind("127.0.0.1:0").await?;
    let (w2_port, w1_port, head_addr) = (
        w2_listener.local_addr()?.port(),
        w1_listener.local_addr()?.port(),
        head_listener.local_addr()?,
    );
    let head_peer = make_peer("strata-head", format!("http://{head_addr}"), None);
    let w2_peer = make_peer(
        "strata-phone-02",
        format!("http://127.0.0.1:{w2_port}"),
        Some(LayerRangeSpec { start: 2, end: 4 }),
    );
    let w1_peer = make_peer(
        "strata-phone-01",
        format!("http://127.0.0.1:{w1_port}"),
        Some(LayerRangeSpec { start: 0, end: 2 }),
    );

    let flm_cfg = FlmConfig::default();
    let w2_serve_cfg = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: w2_port,
        cluster_peers: vec![head_peer.clone()],
        ..ServeConfig::default()
    };
    let (w2_backend, _w2_agent) = tokio::task::block_in_place(|| {
        prepare_strata_serve_backends(
            &make_serve_args(Some("2..4")),
            &flm_cfg,
            &w2_serve_cfg,
            &LayerRangeRole::Worker(LayerRangeSpec { start: 2, end: 4 }),
        )
    })?;
    let mut worker_2 = SpawnedServer::spawn_on(
        w2_listener,
        build_router(Arc::new(AppState::new(w2_backend, w2_serve_cfg))),
    )?;

    let w1_serve_cfg = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: w1_port,
        cluster_peers: vec![w2_peer.clone(), head_peer],
        ..ServeConfig::default()
    };
    let (w1_backend, _w1_agent) = tokio::task::block_in_place(|| {
        prepare_strata_serve_backends(
            &make_serve_args(Some("0..2")),
            &flm_cfg,
            &w1_serve_cfg,
            &LayerRangeRole::Worker(LayerRangeSpec { start: 0, end: 2 }),
        )
    })?;
    let mut worker_1 = SpawnedServer::spawn_on(
        w1_listener,
        build_router(Arc::new(AppState::new(w1_backend, w1_serve_cfg))),
    )?;

    // Boot ring head directly off the SAME zero-copy HTTP Range URL!
    let head_placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        activation_dtype: WireActivationDType::F32,
        topology: PipelineTopology::Ring,
        peers: vec![w1_peer, w2_peer],
        ..PlacementConfig::default()
    };
    let head_serve_cfg = ServeConfig {
        host: "127.0.0.1".to_owned(),
        port: head_addr.port(),
        ..ServeConfig::default()
    };
    let (head_backend, _head_agent) = tokio::task::block_in_place(|| {
        prepare_strata_serve_backends(
            &make_serve_args(None),
            &flm_cfg,
            &head_serve_cfg,
            &LayerRangeRole::Head(head_placement.clone()),
        )
    })?;
    let head_model_name = head_backend.model_name().to_owned();
    let mut head_srv = SpawnedServer::spawn_on(
        head_listener,
        build_router(Arc::new(AppState::new(head_backend, head_serve_cfg))),
    )?;

    let http = reqwest::Client::new();
    let caps: CapabilitiesResponse = http
        .get(format!("{}{PATH_V1_FLM_CAPABILITIES}", worker_1.base_url()))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let lri = caps
        .layer_range_info
        .ok_or("missing Strata worker layer_range_info")?;
    assert_eq!(
        (lri.start_layer, lri.end_layer, lri.max_ring_hops),
        (0, 2, 64)
    );

    let comp_resp = http
        .post(format!("{}{PATH_V1_COMPLETIONS}", head_srv.base_url()))
        .json(&SimpleCompReq {
            model: &head_model_name,
            prompt: "Zero copy HTTP Range Strata ring",
            max_tokens: 4,
            temperature: 0.0,
        })
        .send()
        .await?;
    let comp_status = comp_resp.status();
    let comp_body = comp_resp.text().await?;
    assert!(
        comp_status.is_success(),
        "POST {PATH_V1_COMPLETIONS} returned {comp_status}: {comp_body}"
    );
    let comp: SimpleCompResp = serde_json::from_str(&comp_body)?;
    assert!(!comp.choices.is_empty());
    assert_ne!(comp.choices[0].text, "");

    // Run `flm cluster bench --live-forward` against the two live Strata phone workers!
    let bench_dir = tempfile::tempdir()?;
    let bench_cfg = FlmConfig {
        placement: head_placement,
        ..FlmConfig::default()
    };
    std::fs::write(
        bench_dir.path().join(CONFIG_FILE_NAME),
        bench_cfg.to_toml()?,
    )?;
    let strata_bench = execute_cluster_bench_command(&ClusterBenchCliArgs {
        iters: 3,
        warmup: 1,
        hidden_size: 256, // `FIX_HC (4) * FIX_H (64) = 256`
        batch_tokens: 1,
        prefill_tokens: 16,
        activation_dtype: "auto".to_owned(),
        live_forward: true,
        workdir: Some(bench_dir.path().to_path_buf()),
        ..ClusterBenchCliArgs::default()
    })?;
    let live_strata = strata_bench
        .live_forward
        .ok_or("Strata live_forward report missing")?;
    assert_eq!(live_strata.topology, "ring");
    assert_eq!(live_strata.stages_traversed, 2);
    assert_eq!(live_strata.total_layers_traversed, 4);
    assert!(live_strata.decode_tok_per_s > 0.0);
    assert!(live_strata.speculative_k4_effective_tok_per_s > 0.0);

    head_srv.shutdown().await;
    worker_1.shutdown().await;
    worker_2.shutdown().await;
    laptop_http.shutdown().await;
    Ok(())
}

const USB_ADB_TEST_MODEL: &str = "deepseek-v3-671b";
const USB_ADB_TEST_PHONES: &str = "4x12G,10x16G,6x24G";
const USB_ADB_TEST_BITS: &str = "3.4";
const USB_ADB_TEST_PACK_PORT: &str = "19000";
const USB_ADB_SCRIPT_FILENAME: &str = "bootstrap_usb_adb.py";
const USB_ADB_RING_PLAN_FILE: &str = "usb_adb_ring_plan.json";
const PYTHON_USB_ADB_ASSERTIONS: &str = r##"
import http.client, importlib.util, os, pathlib, stat, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer

script_path, tmp_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
spec = importlib.util.spec_from_file_location("flm_bootstrap", script_path)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
sys.modules["flm_bootstrap"] = mod
spec.loader.exec_module(mod)

def expect_val_err(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")

# 1. RFC 7335 464XLAT (192.0.0.0/29) and v4-* CLAT interface rejection.
assert "v4-" in mod.CLAT_IFACE_PREFIXES and mod.IPV4_464XLAT_NET_PREFIX == "192.0.0." and mod.IPV4_464XLAT_MAX_HOST_OCTET == 7
clat_only = "\n".join([
    "1: lo    inet 127.0.0.1/8 scope host lo",
    "7: v4-wlan0    inet 192.0.0.4/32 scope global v4-wlan0",
    "8: v4-rmnet_data0    inet 192.168.1.99/24 scope global v4-rmnet_data0",
    "9: wlan0    inet 192.0.0.0/29 scope global wlan0",
    "10: wlan0    inet 192.0.0.4/32 scope global wlan0",
    "11: wlan0    inet 192.0.0.7/29 scope global wlan0",
])
assert mod.parse_adb_ipv4_candidates(clat_only) == [] and mod.select_adb_preferred_ip(clat_only) is None
mixed_ip = clat_only + "\n12: wlan0    inet 192.0.0.8/29 scope global wlan0\n13: eth0    inet 192.168.50.21/24 scope global eth0"
assert mod.select_adb_preferred_ip(mixed_ip) == ("eth0", "192.168.50.21")
assert [ip for _p, _i, ip in mod.parse_adb_ipv4_candidates(mixed_ip)] == ["192.168.50.21", "192.0.0.8"]

# 2. build_usb_adb_ring_plan ports, forward/reverse tunnels, serve rewrite, and collision rejection.
assert mod.DEFAULT_USB_RING_BASE_PORT == 18080 and mod.SOFTAP_DEFAULT_MAX_CLIENTS == 10
sample_nodes = [
    {"name": "phone-00", "url": "http://10.0.0.10:8080", "is_head": True, "serve_command": "flm serve m --host 0.0.0.0 --port 8080"},
    {"name": "phone-01", "url": "http://10.0.0.11:8080", "is_head": False, "serve_command": "flm serve m --host 0.0.0.0 --port 8080 --layers 0..20"},
    {"name": "phone-02", "url": "http://10.0.0.12:8080", "is_head": False, "serve_command": "flm serve m --host 0.0.0.0 --port 8080 --layers 20..40"},
]
ring = mod.build_usb_adb_ring_plan(sample_nodes, ["SER0", "SER1", "SER2"], pack_http_port=8000)
assert (ring.base_port, ring.head_port, ring.pack_http_port) == (18080, 18080, 8000)
assert [n.port for n in ring.nodes] == [18080, 18081, 18082]
assert ring.nodes[0].forward_cmd == ("-s", "SER0", "forward", "tcp:18080", "tcp:18080")
assert ring.nodes[0].reverse_cmds == (("-s", "SER0", "reverse", "tcp:18081", "tcp:18081"), ("-s", "SER0", "reverse", "tcp:18082", "tcp:18082"), ("-s", "SER0", "reverse", "tcp:8000", "tcp:8000"))
assert ring.nodes[1].reverse_cmds == (("-s", "SER1", "reverse", "tcp:18082", "tcp:18082"), ("-s", "SER1", "reverse", "tcp:18080", "tcp:18080"), ("-s", "SER1", "reverse", "tcp:8000", "tcp:8000"))
assert ring.nodes[2].reverse_cmds == (("-s", "SER2", "reverse", "tcp:18080", "tcp:18080"), ("-s", "SER2", "reverse", "tcp:8000", "tcp:8000"))
for idx, item in enumerate(ring.nodes):
    for needle in ("FLM_STORE_DIR=/data/local/tmp/flm/state", "--host 127.0.0.1", f"--port {18080 + idx}", "--backend vulkan", "--kv-precision wht_kv4", "--store-dir /data/local/tmp/flm/state", "--gpu-prewake"):
        assert needle in item.serve_command, f"missing {needle} in {item.serve_command}"
expect_val_err(lambda: mod.build_usb_adb_ring_plan(sample_nodes, ["SER0", "SER1", "SER2"], pack_http_port=18081))

# 3. --exclude-serial filtering + explicit --serials conflict hard-fail.
assert mod.resolve_target_serials(["SER0", "SER_EXCL", "SER1"], [], ["SER_EXCL"]) == ["SER0", "SER1"]
expect_val_err(lambda: mod.resolve_target_serials(["SER0", "SER_EXCL"], ["SER0", "SER_EXCL"], ["SER_EXCL"]))

# 4. --max-parallel-pushes validation + bounded parallel adb push -z none execution.
assert mod.DEFAULT_MAX_PARALLEL_ADB_PUSHES == 4
assert mod.DEFAULT_MAX_PARALLEL_PUSHES_PER_USB_BUS == 2
for bad_par in (0, -1, 9, True):
    expect_val_err(lambda v=bad_par: mod.validate_max_parallel_pushes(v))
lock, state = threading.Lock(), {"active": 0, "peak": 0, "cmds": []}
def fake_push(args):
    with lock:
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        state["cmds"].append(args)
    time.sleep(0.02)
    with lock:
        state["active"] -= 1
    return "ok"
tasks = [mod.AdbPushTask(f"SER{i}", f"/tmp/f{i}", "/data/local/tmp/flm/agent.toml", True) for i in range(6)]
assert len(mod.push_files_bounded_parallel(tasks, max_parallel_pushes=2, push_fn=fake_push)) == 6
assert 1 <= state["peak"] <= 2 and all(cmd[2:5] == ["push", "-z", "none"] for cmd in state["cmds"])

# 5. --expose-gateway bearer auth enforcement + live authenticated reverse-proxy forwarding.
expect_val_err(lambda: mod.resolve_gateway_auth_config("0.0.0.0:8090", allow_generate=False, env={}))
expect_val_err(lambda: mod.resolve_gateway_auth_config("0.0.0.0:8090", env={"FLM_SWARM_API_KEY": "   "}))
expect_val_err(lambda: mod.create_authenticated_gateway_server("0.0.0.0", 0, "127.0.0.1", 18080, ""))
gen_cfg = mod.resolve_gateway_auth_config("0.0.0.0:8090", env={})
assert len(gen_cfg.bearer_token) == 64 and not gen_cfg.is_loopback
assert mod.resolve_gateway_auth_config("0.0.0.0:8090", env={"FLM_SWARM_API_KEY": "secret-tok"}).bearer_token == "secret-tok"

seen_auth = []
class UpstreamHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args): return
    def do_GET(self):
        seen_auth.append(self.headers.get("Authorization"))
        body = b'{"ok":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
upstream = HTTPServer(("127.0.0.1", 0), UpstreamHandler)
gw = mod.create_authenticated_gateway_server("127.0.0.1", 0, "127.0.0.1", upstream.server_address[1], "secret-tok")
for srv in (upstream, gw):
    threading.Thread(target=srv.serve_forever, daemon=True).start()
try:
    def req(hdrs):
        conn = http.client.HTTPConnection("127.0.0.1", gw.server_address[1], timeout=5)
        conn.request("GET", "/v1/models", headers=hdrs)
        resp = conn.getresponse()
        data = (resp.status, resp.getheader("WWW-Authenticate") or "", resp.read())
        conn.close()
        return data
    s1, w1, _ = req({})
    s2, _, _ = req({"Authorization": "Bearer wrong"})
    s3, _, b3 = req({"Authorization": "Bearer secret-tok"})
    assert s1 == 401 and "Bearer" in w1 and s2 == 401 and s3 == 200 and b3 == b'{"ok":true}' and seen_auth == [None]
finally:
    for srv in (gw, upstream):
        srv.shutdown()
        srv.server_close()

# 6. CLI dry-run, fail-closed rejections, and --stop exclusion isolation.
def run_cli(cli_args, extra_env=None):
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, str(script_path), *cli_args], capture_output=True, text=True, env=env)

dry = run_cli(["--transport", "usb-adb", "--pack-http-port", "19000", "--max-parallel-pushes", "4", "--exclude-serial", "EXCL_DEV_01", "--expose-gateway", "0.0.0.0:18999", "--dry-run", "--adb"])
assert dry.returncode == 0, dry.stderr
for needle in ("SoftAP default limit=10", "2x10=20", "forward tcp:18080 tcp:18080", "reverse tcp:18081 tcp:18081", "reverse tcp:19000 tcp:19000", "push -z none", "--backend vulkan --kv-precision wht_kv4", "/data/local/tmp/flm/state", "Gateway dry-run: 0.0.0.0:18999 -> 127.0.0.1:18080"):
    assert needle in dry.stdout, f"missing {needle}:\n{dry.stdout}"
for bad in (["--dry-run", "--exclude-serial", "SER_EXCL", "--serials", "SER_OK,SER_EXCL"], ["--dry-run", "--max-parallel-pushes", "9"], ["--dry-run", "--max-parallel-pushes", "0"]):
    assert run_cli(bad).returncode != 0
assert run_cli(["--dry-run", "--expose-gateway", "0.0.0.0:18999"], {"FLM_SWARM_API_KEY": ""}).returncode != 0

if os.name == "posix":
    fake_bin, stop_log = tmp_dir / "fake_bin", tmp_dir / "stop.log"
    fake_bin.mkdir(exist_ok=True)
    fake_adb = fake_bin / "adb"
    fake_adb.write_text(
        f"#!/usr/bin/env python3\nimport pathlib, sys\na = sys.argv[1:]\n"
        f"pathlib.Path({str(stop_log)!r}).open('a').write(' '.join(a) + '\\n')\n"
        f"if a == ['devices']:\n"
        f"    print('List of devices attached\\nSWARM_01\\tdevice\\nEXCL_DEV_01\\tdevice\\nSWARM_02\\tdevice')\n"
        f"elif a == ['forward', '--list']:\n"
        f"    print('SWARM_01 tcp:18080 tcp:18080\\nEXCL_DEV_01 tcp:18765 tcp:18765\\nSWARM_02 tcp:18081 tcp:18081')\n",
        encoding="utf-8",
    )
    fake_adb.chmod(fake_adb.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    stop = run_cli(["--stop", "--exclude-serial", "EXCL_DEV_01"], {"PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"})
    assert stop.returncode == 0, stop.stderr
    logged = stop_log.read_text(encoding="utf-8")
    assert "forward --remove-all" not in logged, f"global forward --remove-all must never run:\n{logged}"
    assert "-s SWARM_01 forward --remove tcp:18080" in logged
    assert "-s SWARM_02 forward --remove tcp:18081" in logged
    assert "18765" not in logged and "-s SWARM_02 reverse --remove-all" in logged
    assert "-s SWARM_01 shell pkill -x flm" in logged and "EXCL_DEV_01" not in logged
"##;

#[test]
fn test_bootstrap_python_usb_adb_ring_464xlat_exclusions_parallel_push_and_gateway() -> TestResult {
    let report = execute_cluster_plan_command(&twenty_phone_plan_args())?;
    let tmp = tempfile::tempdir()?;
    let script_path = tmp.path().join(USB_ADB_SCRIPT_FILENAME);
    std::fs::write(&script_path, format_cluster_bootstrap_python(&report)?)?;

    let py_check = Command::new("python3")
        .args(["-c", PYTHON_USB_ADB_ASSERTIONS])
        .arg(&script_path)
        .arg(tmp.path())
        .output()?;
    assert!(
        py_check.status.success(),
        "python3 assertions failed:\n{}",
        String::from_utf8_lossy(&py_check.stderr)
    );

    let usb_bundle = tmp.path().join("usb_bundle");
    let emit = Command::new("python3")
        .arg(&script_path)
        .args([
            "--transport",
            "usb-adb",
            "--pack-http-port",
            USB_ADB_TEST_PACK_PORT,
            "--output-dir",
        ])
        .arg(&usb_bundle)
        .output()?;
    assert!(
        emit.status.success(),
        "{}",
        String::from_utf8_lossy(&emit.stderr)
    );
    assert!(usb_bundle.join(USB_ADB_RING_PLAN_FILE).is_file());
    let head_toml = std::fs::read_to_string(usb_bundle.join("head").join(CONFIG_FILE_NAME))?;
    assert!(head_toml.contains("http://127.0.0.1:18081"));
    FlmConfig::from_toml(&head_toml)?.placement.validate()?;
    for entry_res in std::fs::read_dir(usb_bundle.join("workers"))? {
        let w_toml = std::fs::read_to_string(entry_res?.path().join(CONFIG_FILE_NAME))?;
        FlmConfig::from_toml(&w_toml)?.placement.validate()?;
    }
    Ok(())
}
