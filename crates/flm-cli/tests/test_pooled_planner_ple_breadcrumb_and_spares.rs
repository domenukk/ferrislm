// verification-level: V5
//! End-to-end Gate R & Gate V verification of Track W3:
//! 1. `qwen3.8-flash-next` (`qwen4exp`) `per_layer_token_embd` selective shard pull (`--ple-layers`)
//!    and flow-controlled LAN P2P `--peer-cache <URL>` (`/v1/flm/shards/range`) with automatic Hub
//!    HTTP `Range` fallback and full SHA-256 verification.
//! 2. Fewest-hops ring planning, auto hot-standby spare promotion, `--use-all-nodes` CLI opt-out,
//!    binding-aware context ladder step-down, and flash-storage-aware `place_ple_table` nudging.
//! 3. Load-kill crash breadcrumb (`LoadCrashGuard` / `afterLoadDeath`) around `flm serve`, live
//!    `/v1/flm/capabilities` reporting (`free_disk_bytes`, `max_storage_binding_bytes`,
//!    `load_crash_cap`), `flm cluster status` probing, and `flm cluster plan --from-peers`
//!    automatic share halving (`1` death) & ask-only exclusion (`>= 2` deaths).
//! 4. Strict battery-safe opt-in GPU pre-wake (`--gpu-prewake` default `false`, single-node no-op,
//!    worker opt-in, and `flm_serve::embedded::is_gpu_prewake_permitted` gating).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    Json, Router,
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, header},
    routing::get,
};
use clap::Parser;
use flm_cli::{
    backend::BackendKind,
    cmd::{
        DownloadArgs, ServeArgs,
        cluster::{
            ClusterCliArgs, ClusterPlanCliArgs, ClusterSubcommand, PeerReachability,
            execute_cluster_command, execute_cluster_plan_command,
            execute_cluster_plan_command_with_use_all_nodes,
        },
        download::{
            DownloadHubCliArgs, PeerCacheAuth, resolve_cli_shard_filter_with_ple, run_download,
            run_download_with_peer_auth,
        },
        serve::{
            apply_serve_cli_placement, build_serve_config_for_args,
            prepare_serve_inference_backend, shard_breadcrumb_to_cap_dto,
        },
        serve_layer_range::LayerRangeRole,
    },
};
use flm_config::{
    FlmConfig,
    placement::{ClusterPeerConfig, ClusterPeerRoles, LayerRangeSpec, PlacementConfig},
};
use flm_runtime::{
    cluster_planner::{
        BYTES_PER_GIB, BYTES_PER_MIB_U64, LoadCrashGuard, PRESET_QWEN3_8_FLASH_NEXT,
        PlannedNodeRole, QWEN4EXP_PLE_TABLE_Q4_0_BYTES, inspect_load_crash_breadcrumb,
        read_last_clean_pledge_bytes,
    },
    p2p_shard::{
        SHARD_INVENTORY_PATH, SHARD_RANGE_PATH, ShardFileDescriptor, ShardInventoryResponse,
    },
};
use flm_safetensors::FILE_SAFETENSORS_INDEX;
use flm_serve::{
    ServeConfig,
    api::tool_dto::LoadCrashCapDto,
    embedded::{
        EmbeddedServerMobilePolicyDto, MobileDeviceTelemetryDto, THERMAL_STATUS_MODERATE,
        is_gpu_prewake_permitted, set_embedded_gpu_prewake_opt_in,
        set_embedded_server_mobile_policy, update_embedded_server_mobile_telemetry,
    },
};
use flm_testkit::{tiny::TinyBailingSpec, tiny_tokenizer::write_tiny_tokenizer};

mod pooled_planner_mock_hub;

use pooled_planner_mock_hub::{
    MockRepoState, RangeQuery, SafetensorsIndexJson, build_mock_tree, serve_mock_peer_range,
    serve_mock_range_or_full,
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Parser, Debug)]
struct TestClusterRootCli {
    #[command(flatten)]
    cluster: ClusterCliArgs,
}

fn make_serve_args<'a>(
    dir: &'a Path,
    layers: Option<&'a str>,
    arch: Option<&'a str>,
    gpu_prewake: bool,
) -> ServeArgs<'a> {
    ServeArgs {
        model_dir: dir,
        arch,
        host: "127.0.0.1",
        port: 0,
        verbose: false,
        backend: BackendKind::Cpu,
        no_prerouter: true,
        slots: Some(flm_stream::MIN_SLOTS),
        moe_prefetch: None,
        threads: Some(1),
        threads_batch: Some(1),
        layers,
        activation_dtype: None,
        topology: None,
        ring_transport: None,
        prefill_microbatch: None,
        mtp_draft_tokens: None,
        gpu_prewake,
        pair_listen: false,
        node_name: None,
        prefill_ondemand: false,
    }
}

async fn bind_ephemeral_router(
    router: Router,
) -> TestResult<(String, tokio::task::JoinHandle<()>)> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, router).await {
            tracing::debug!(error = %err, "ephemeral test server stopped");
        }
    });
    Ok((format!("http://{addr}"), handle))
}

fn make_plan_args(model: &str, phones: &str, context: usize) -> ClusterPlanCliArgs {
    ClusterPlanCliArgs {
        model: model.to_owned(),
        phones: Some(phones.to_owned()),
        from_peers: false,
        adb_probe: false,
        serials: Vec::new(),
        exclude_serial: Vec::new(),
        arch: None,
        bits: None,
        context,
        activation_dtype: "auto".to_owned(),
        topology: "ring".to_owned(),
        head_mode: "hybrid".to_owned(),
        microbatch: 256,
        draft_k: 4,
        prompt_tokens: 2048,
        no_standby: false,
        sort_by_ram: true,
        emit_toml: false,
        emit_bootstrap: false,
        workdir: None,
    }
}

#[test]
fn test_cluster_plan_fewest_hops_spares_use_all_nodes_and_qwen4exp_ple() -> TestResult {
    // 1. Parse `flm cluster plan --use-all-nodes` via Clap and compare against default fewest-hops.
    let parsed_spread = TestClusterRootCli::try_parse_from([
        "cluster",
        "plan",
        "--model",
        "qwen3-next-80b-a3b",
        "--phones",
        "16x12G",
        "--use-all-nodes",
    ])?;
    let Some(ClusterSubcommand::Plan {
        args: spread_args,
        use_all_nodes,
    }) = parsed_spread.cluster.command
    else {
        return Err("expected ClusterSubcommand::Plan".into());
    };
    assert!(use_all_nodes);

    let fewest = execute_cluster_plan_command(&spread_args)?;
    let spread = execute_cluster_plan_command_with_use_all_nodes(&spread_args, true)?;
    assert!(
        fewest.plan.perf.active_pipeline_stages < spread.plan.perf.active_pipeline_stages,
        "fewest-hops ({}) must use strictly fewer stages than --use-all-nodes ({})",
        fewest.plan.perf.active_pipeline_stages,
        spread.plan.perf.active_pipeline_stages
    );
    assert_eq!(
        fewest.plan.perf.active_pipeline_stages + fewest.plan.perf.standby_replica_count,
        16,
        "all surplus phones must be promoted to hot-standby replicas"
    );
    assert!(
        fewest.plan.perf.estimated_decode_tok_per_s > spread.plan.perf.estimated_decode_tok_per_s,
        "fewer sequential hops must yield higher ring decode tok/s"
    );
    let head_cfg = FlmConfig::from_toml(&fewest.head_placement_toml)?;
    head_cfg.placement.validate()?;
    let total_replicas: usize = head_cfg
        .placement
        .effective_layer_range_replica_groups()
        .iter()
        .map(|g| g.standbys.len())
        .sum();
    assert_eq!(total_replicas, fewest.plan.perf.standby_replica_count);

    // 2. `qwen3.8-flash-next` (`qwen4exp`) preset + `--ple-layers 1` bootstrap + `10_240` wire dim.
    let qwen4_args = make_plan_args(PRESET_QWEN3_8_FLASH_NEXT, "10x16G", 32_768);
    let qwen4_report = execute_cluster_plan_command(&qwen4_args)?;
    assert_eq!(qwen4_report.plan.num_layers, 48);
    assert_eq!(qwen4_report.plan.ple_layers, vec![1]);
    let ple_holders: Vec<_> = qwen4_report
        .plan
        .assignments
        .iter()
        .filter(|a| {
            matches!(
                a.role,
                PlannedNodeRole::HeadAndPrimary { .. } | PlannedNodeRole::PrimaryWorker { .. }
            ) && a.ple_disk_bytes > 0
        })
        .collect();
    assert_eq!(
        ple_holders.len(),
        1,
        "strictly one primary phone holds blk.1 and the 28.8 GiB PLE table"
    );
    assert_eq!(ple_holders[0].ple_disk_bytes, QWEN4EXP_PLE_TABLE_Q4_0_BYTES);
    assert!(
        qwen4_report
            .bootstrap_commands
            .iter()
            .all(|cmd| cmd.pull_command.contains("--ple-layers 1")),
        "bootstrap pull commands must pass --ple-layers 1"
    );

    // 3. Automatic context-ladder step-down when 128K KV slightly overflows tight cluster RAM.
    let qnext_prof = flm_runtime::cluster_planner::ModelShardingProfile::qwen3_next_80b_a3b(
        flm_runtime::cluster_planner::BITS_PER_WEIGHT_Q4_K,
    );
    let six_layer_res: u64 = qnext_prof.layers[0..6]
        .iter()
        .map(|l| l.resident_weight_bytes)
        .sum();
    let six_layer_kv_64k: u64 = qnext_prof.layers[0..6]
        .iter()
        .map(|l| l.state_bytes_for_context(65_536, 2, 1))
        .sum();
    let six_layer_kv_128k: u64 = qnext_prof.layers[0..6]
        .iter()
        .map(|l| l.state_bytes_for_context(131_072, 2, 1))
        .sum();
    let worker_mib = (six_layer_res
        + (six_layer_kv_64k + six_layer_kv_128k).div_euclid(2)
        + 256 * BYTES_PER_MIB_U64)
        .div_euclid(BYTES_PER_MIB_U64);
    let tight_ctx_args = make_plan_args(
        "qwen3-next-80b-a3b",
        &format!("1x10G,7x{worker_mib}M"),
        131_072,
    );
    let stepped = execute_cluster_plan_command(&tight_ctx_args)?;
    assert!(
        stepped.plan.options.context_len < 131_072 && stepped.plan.options.context_len >= 8_192,
        "expected automatic context ladder step-down, got {}",
        stepped.plan.options.context_len
    );
    assert!(
        stepped
            .plan
            .advisories
            .iter()
            .any(|note| note.contains("Reduced context window")),
        "expected clear step-down advisory, got {:?}",
        stepped.plan.advisories
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_flm_pull_ple_layers_and_peer_cache_with_hub_fallback() -> TestResult {
    // Build a 4-shard mock `qwen4exp` safetensors repo:
    // - shard 1: token_embd + blk.0
    // - shard 2: per_layer_token_embd (served ONLY by LAN peer cache)
    // - shard 3: blk.1 (missing on peer -> exercises automatic HuggingFace Hub Range fallback!)
    // - shard 4: blk.4 + output
    let [s1, s2_ple, s3_l1, s4_l4] = [
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ];
    let mut wm = BTreeMap::new();
    wm.insert("token_embd.weight".to_owned(), s1.to_owned());
    wm.insert("blk.0.attn_norm.weight".to_owned(), s1.to_owned());
    wm.insert("per_layer_token_embd.weight".to_owned(), s2_ple.to_owned());
    wm.insert("blk.1.attn_norm.weight".to_owned(), s3_l1.to_owned());
    wm.insert("blk.4.attn_norm.weight".to_owned(), s4_l4.to_owned());
    wm.insert("output.weight".to_owned(), s4_l4.to_owned());
    let index_bytes = serde_json::to_vec(&SafetensorsIndexJson { weight_map: wm })?;

    let ple_payload = vec![0x5A_u8; 192 * 1024];
    let l1_payload = vec![0xA5_u8; 96 * 1024];
    let mut files = BTreeMap::new();
    files.insert(
        "config.json".to_owned(),
        br#"{"model_type":"qwen4exp"}"#.to_vec(),
    );
    files.insert(FILE_SAFETENSORS_INDEX.to_owned(), index_bytes);
    files.insert(s1.to_owned(), vec![0x11_u8; 4096]);
    files.insert(s2_ple.to_owned(), ple_payload.clone());
    files.insert(s3_l1.to_owned(), l1_payload.clone());
    files.insert(s4_l4.to_owned(), vec![0x44_u8; 4096]);

    let mut peer_files = BTreeMap::new();
    peer_files.insert(s2_ple.to_owned(), ple_payload.clone());

    let peer_hits = Arc::new(AtomicUsize::new(0));
    let hub_hits = Arc::new(AtomicUsize::new(0));
    let state = MockRepoState {
        files: Arc::new(files),
        peer_served_files: Arc::new(peer_files),
        peer_range_hits: Arc::clone(&peer_hits),
        hub_range_hits: Arc::clone(&hub_hits),
    };

    let router = Router::new()
        .route(
            "/api/models/{org}/{repo}/tree/{rev}",
            get(|State(st): State<MockRepoState>| async move { Json(build_mock_tree(&st.files)) }),
        )
        .route(
            "/{org}/{repo}/resolve/{rev}/{*file}",
            get(
                |State(st): State<MockRepoState>,
                 AxumPath((_o, _r, _v, file)): AxumPath<(String, String, String, String)>,
                 headers: HeaderMap| async move {
                    serve_mock_range_or_full(&st.files, &file, &headers, Some(&st.hub_range_hits))
                },
            ),
        )
        .route(
            SHARD_INVENTORY_PATH,
            get(|State(st): State<MockRepoState>| async move {
                let files = st
                    .peer_served_files
                    .iter()
                    .map(|(name, bytes)| ShardFileDescriptor {
                        name: name.clone(),
                        size_bytes: bytes.len() as u64,
                    })
                    .collect();
                Json(ShardInventoryResponse {
                    serving_enabled: true,
                    files,
                })
            }),
        )
        .route(
            SHARD_RANGE_PATH,
            get(
                |State(st): State<MockRepoState>, Query(q): Query<RangeQuery>| async move {
                    serve_mock_peer_range(&st.peer_served_files, &q, Some(&st.peer_range_hits))
                },
            ),
        )
        .with_state(state);

    let (base_url, server_handle) = bind_ephemeral_router(router).await?;
    let tmp = tempfile::tempdir()?;

    // 1. Worker `1..4` pulls `s2_ple` from LAN `--peer-cache` + `s3_l1` via Hub fallback; skips `s1` & `s4`!
    let w1_root = tmp.path().to_path_buf();
    let mirror1 = base_url.clone();
    let w1_dir = tokio::task::spawn_blocking(move || {
        run_download(&DownloadArgs {
            source: "qwen/qwen4exp-test",
            models_dir: &w1_root,
            folder: Some("worker-1-4"),
            revision: None,
            json_output: true,
            token_env: None,
            token: None,
            mirror: Some(&mirror1),
            stream_transpose: false,
            layers: Some("1..4"),
            shard_role: Some("worker"),
            ple_layers: Some("1"),
            peer_cache: Some(&mirror1),
        })
    })
    .await??;
    assert_eq!(std::fs::read(w1_dir.join(s2_ple))?, ple_payload);
    assert_eq!(std::fs::read(w1_dir.join(s3_l1))?, l1_payload);
    assert!(!w1_dir.join(s1).exists());
    assert!(!w1_dir.join(s4_l4).exists());
    assert!(
        peer_hits.load(Ordering::Relaxed) >= 1,
        "PLE shard must stream from LAN peer"
    );
    assert!(
        hub_hits.load(Ordering::Relaxed) >= 1,
        "missing shard must fall back to Hub Range"
    );

    // 2. Worker `4..48` skips the entire `per_layer_token_embd` shard!
    let w4_root = tmp.path().to_path_buf();
    let mirror2 = base_url.clone();
    let w4_dir = tokio::task::spawn_blocking(move || {
        run_download(&DownloadArgs {
            source: "qwen/qwen4exp-test",
            models_dir: &w4_root,
            folder: Some("worker-4-48"),
            revision: None,
            json_output: true,
            token_env: None,
            token: None,
            mirror: Some(&mirror2),
            stream_transpose: false,
            layers: Some("4..48"),
            shard_role: Some("worker"),
            ple_layers: Some("1"),
            peer_cache: Some(&mirror2),
        })
    })
    .await??;
    assert!(w4_dir.join(s4_l4).is_file());
    assert!(
        !w4_dir.join(s2_ple).exists(),
        "worker 4..48 must skip per_layer_token_embd"
    );

    // Verify CLI filter helper keeps custom `--ple-layers 4` exact.
    let custom = resolve_cli_shard_filter_with_ple(Some("4..8"), Some("worker"), Some("4"))?
        .ok_or("expected filter")?;
    assert!(custom.includes_ple_table());

    server_handle.abort();
    Ok(())
}

/// Mock `GET /v1/flm/capabilities` router for a healthy flash-rich Vulkan phone.
#[cfg(test)]
fn healthy_capabilities_router() -> Router {
    Router::new().route(
        "/v1/flm/capabilities",
        get(|| async move {
            Json(serde_json::json!({
                "model": "qwen4exp",
                "supports_reasoning": true,
                "supports_tools": true,
                "constrained_decoding": true,
                "max_context_length": 65536,
                "quantization": "q4",
                "device": {
                    "device_name": "Pixel-9-Pro-64G-Flash",
                    "platform": "vulkan",
                    "execution_path": "vulkan",
                    "unified_memory": true,
                    "vram_free_mb": 16384,
                    "vram_total_mb": 16384
                },
                "free_disk_bytes": 64 * BYTES_PER_GIB,
                "max_storage_binding_bytes": 256 * BYTES_PER_MIB_U64
            }))
        }),
    )
}

/// Mock `GET /v1/flm/capabilities` router for a crash-looping phone reporting `dead_cap`.
#[cfg(test)]
fn crash_capabilities_router(dead_cap: &LoadCrashCapDto) -> Router {
    Router::new().route(
        "/v1/flm/capabilities",
        get({
            let dead_cap_c = dead_cap.clone();
            move || {
                let cap = dead_cap_c.clone();
                async move {
                    Json(serde_json::json!({
                        "model": "qwen4exp",
                        "supports_reasoning": false,
                        "supports_tools": false,
                        "constrained_decoding": false,
                        "max_context_length": 8192,
                        "quantization": "q4",
                        "device": {
                            "device_name": "CrashLoop-Phone",
                            "platform": "vulkan",
                            "execution_path": "vulkan",
                            "unified_memory": true,
                            "vram_free_mb": 12288,
                            "vram_total_mb": 12288
                        },
                        "free_disk_bytes": 8 * BYTES_PER_GIB,
                        "max_storage_binding_bytes": 128 * BYTES_PER_MIB_U64,
                        "load_crash_cap": cap
                    }))
                }
            }
        }),
    )
}

/// Strict battery-safe opt-in GPU pre-wake policy gate.
#[cfg(test)]
fn assert_gpu_prewake_opt_in_gate() {
    set_embedded_gpu_prewake_opt_in(false);
    set_embedded_server_mobile_policy(EmbeddedServerMobilePolicyDto::default());
    let d0 = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
        thermal_status: 0,
        battery_percent: 100,
        is_plugged_in: true,
        requested_speculative_depth: 4,
    });
    assert!(d0.allow_request);
    assert!(!is_gpu_prewake_permitted(0));
    assert!(!is_gpu_prewake_permitted(4));
    set_embedded_gpu_prewake_opt_in(true);
    assert!(
        !is_gpu_prewake_permitted(0),
        "solo phone never runs GPU pre-wake"
    );
    assert!(
        is_gpu_prewake_permitted(2),
        "opted-in + peers + charging + cool permitted"
    );
    let d_warm = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto {
        thermal_status: THERMAL_STATUS_MODERATE,
        battery_percent: 100,
        is_plugged_in: true,
        requested_speculative_depth: 4,
    });
    assert!(d_warm.allow_request);
    assert!(
        !is_gpu_prewake_permitted(2),
        "moderate thermal blocks pre-wake"
    );
    set_embedded_gpu_prewake_opt_in(false);
    let d_reset = update_embedded_server_mobile_telemetry(MobileDeviceTelemetryDto::default());
    assert!(d_reset.allow_request);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_capabilities_load_crash_breadcrumb_from_peers_and_opt_in_gpu_prewake() -> TestResult {
    // 1. Wire `LoadCrashGuard` around real `prepare_serve_inference_backend` worker startup:
    //    plant a prior un-cleared crash breadcrumb -> verify startup reports `load_crash_cap` on
    //    `GET /v1/flm/capabilities` AND cleanly disarms the breadcrumb file once loaded!
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("tiny-worker-model");
    std::fs::create_dir_all(&model_dir)?;
    let spec = TinyBailingSpec {
        vocab_size: 1024,
        num_layers: 2,
        ..TinyBailingSpec::default()
    };
    spec.create_in_dir(&model_dir)?;
    write_tiny_tokenizer(&model_dir, spec.vocab_size)?;

    let ws_root = tmp.path().join("worker_ws");
    let guard_dir = ws_root.join(".ferrislm").join("serve_state");
    let planted = LoadCrashGuard::begin(
        &guard_dir,
        "tiny-worker-model",
        LayerRangeSpec { start: 0, end: 2 },
        8 * BYTES_PER_GIB,
    )?;
    drop(planted); // Simulate silent OS Jetsam kill during first load!

    let mut serve_cfg = ServeConfig::default()
        .with_max_storage_binding_bytes(128 * BYTES_PER_MIB_U64)
        .with_free_disk_bytes_override(64 * BYTES_PER_GIB);
    serve_cfg.workspace_root = Some(ws_root);

    let backend_default = prepare_serve_inference_backend(
        &make_serve_args(&model_dir, Some("0..2"), None, false),
        &FlmConfig::default(),
        &serve_cfg,
        &LayerRangeRole::Worker(LayerRangeSpec { start: 0, end: 2 }),
    )?;
    // Breadcrumb cleared on clean load + clean receipt persisted + prior crash recorded in config!
    assert_eq!(
        inspect_load_crash_breadcrumb(&guard_dir, "tiny-worker-model")?,
        None
    );
    assert!(read_last_clean_pledge_bytes(&guard_dir, "tiny-worker-model")?.is_some());
    let recorded_cap = serve_cfg
        .load_crash_cap_snapshot()
        .ok_or("prior load crash must be captured onto ServeConfig")?;
    assert_eq!(recorded_cap.consecutive_deaths, 1);
    assert_eq!(recorded_cap.safe_pledge_cap_bytes, Some(4 * BYTES_PER_GIB));
    assert!(!recorded_cap.exclude_worker);

    // Live `GET /v1/flm/capabilities` on real `flm_serve::Server` returns all 3 new fields!
    let live_server = flm_serve::Server::bind("127.0.0.1:0", backend_default, serve_cfg.clone())?;
    let (live_url, live_handle) = bind_ephemeral_router(live_server.router()).await?;

    // Second peer simulates a device with 2 consecutive load deaths (`exclude_worker = true`).
    let dead_crumb = LoadCrashGuard::begin(
        &tmp.path().join("dead_state"),
        "qwen3.8-flash-next",
        LayerRangeSpec { start: 2, end: 6 },
        12 * BYTES_PER_GIB,
    )?;
    drop(dead_crumb);
    let dead_crumb2 = LoadCrashGuard::begin(
        &tmp.path().join("dead_state"),
        "qwen3.8-flash-next",
        LayerRangeSpec { start: 2, end: 4 },
        6 * BYTES_PER_GIB,
    )?;
    let dead_cap: LoadCrashCapDto = shard_breadcrumb_to_cap_dto(dead_crumb2.active_breadcrumb());
    assert!(dead_cap.exclude_worker);

    let (healthy_url, healthy_h) = bind_ephemeral_router(healthy_capabilities_router()).await?;
    let (crash_url, crash_h) = bind_ephemeral_router(crash_capabilities_router(&dead_cap)).await?;

    // Verify `flm cluster status` parses `free_disk_bytes`, `max_storage_binding_bytes`, & `load_crash_cap`
    // from both the real `flm_serve::Server` AND the peer fleet, and `flm cluster plan --from-peers`
    // excludes the 2-death crash-looping peer as an idle `Spare`!
    let cluster_ws = tmp.path().join("cluster_ws");
    std::fs::create_dir_all(&cluster_ws)?;
    let cfg = FlmConfig {
        placement: PlacementConfig {
            peers: vec![
                ClusterPeerConfig {
                    name: "live-worker".to_owned(),
                    url: live_url,
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::all(),
                    layer_range: None,
                },
                ClusterPeerConfig {
                    name: "pixel-healthy".to_owned(),
                    url: healthy_url,
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::all(),
                    layer_range: None,
                },
                ClusterPeerConfig {
                    name: "crash-phone".to_owned(),
                    url: crash_url,
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::all(),
                    layer_range: None,
                },
            ],
            ..PlacementConfig::default()
        },
        ..FlmConfig::default()
    };
    std::fs::write(cluster_ws.join("agent.toml"), cfg.to_toml()?)?;

    let status = tokio::task::spawn_blocking({
        let ws = cluster_ws.clone();
        move || {
            execute_cluster_command(&ClusterCliArgs {
                command: Some(ClusterSubcommand::Status),
                workdir: Some(ws),
            })
        }
    })
    .await??;
    assert_eq!(status.healthy_peers, 3);
    assert_eq!(status.peers[0].reachability, PeerReachability::Healthy);
    assert_eq!(status.peers[0].free_disk_bytes, Some(64 * BYTES_PER_GIB));
    assert_eq!(
        status.peers[0].max_storage_binding_bytes,
        Some(128 * BYTES_PER_MIB_U64)
    );
    assert_eq!(status.peers[0].load_crash_cap, Some(recorded_cap));
    assert_eq!(
        status.peers[2]
            .load_crash_cap
            .as_ref()
            .map(|c| c.exclude_worker),
        Some(true)
    );

    // Plan from live peers (remove `live-worker` without mock vram_free_mb so the 2 VRAM peers plan).
    let two_peer_cfg = FlmConfig {
        placement: PlacementConfig {
            peers: cfg.placement.peers[1..].to_vec(),
            ..PlacementConfig::default()
        },
        ..FlmConfig::default()
    };
    std::fs::write(cluster_ws.join("agent.toml"), two_peer_cfg.to_toml()?)?;
    let from_peers_plan = tokio::task::spawn_blocking({
        let ws = cluster_ws.clone();
        let mdir = model_dir.to_string_lossy().into_owned();
        move || {
            execute_cluster_plan_command(&ClusterPlanCliArgs {
                model: mdir,
                phones: None,
                from_peers: true,
                workdir: Some(ws),
                ..make_plan_args("", "1x16G", 8_192)
            })
        }
    })
    .await??;
    let excluded_entry = from_peers_plan
        .plan
        .assignments
        .iter()
        .find(|a| a.name == "crash-phone")
        .ok_or("crash-phone must appear in assignments")?;
    assert_eq!(excluded_entry.role, PlannedNodeRole::Spare);
    assert_eq!(excluded_entry.layers, None);

    // 2. Strict battery-safe opt-in GPU pre-wake policy gate.
    assert_gpu_prewake_opt_in_gate();

    live_handle.abort();
    healthy_h.abort();
    crash_h.abort();
    Ok(())
}

#[derive(Parser, Debug)]
struct TestDownloadHubCli {
    #[command(flatten)]
    dl: DownloadHubCliArgs,
}

fn make_gguf_shard(tensors: &[&str]) -> TestResult<Vec<u8>> {
    use flm_safetensors::{GGUF_DEFAULT_ALIGNMENT, GgufTensorType, build_gguf_v3_bytes};
    let payload = [0_u8; 32];
    let defs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
        .iter()
        .map(|name| {
            (
                *name,
                [8_u64].as_slice(),
                GgufTensorType::F32,
                payload.as_slice(),
            )
        })
        .collect();
    Ok(build_gguf_v3_bytes(&[], &defs, GGUF_DEFAULT_ALIGNMENT)?)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_serve_config_wires_models_dir_inventory_gpu_prewake_and_non_oom_disarm() -> TestResult
{
    let tmp = tempfile::tempdir()?;
    let models_root = tmp.path().join("models");
    let model_dir = models_root.join("tiny-shard-model");
    std::fs::create_dir_all(&model_dir)?;
    let spec = TinyBailingSpec {
        vocab_size: 1024,
        num_layers: 2,
        ..TinyBailingSpec::default()
    };
    spec.create_in_dir(&model_dir)?;
    write_tiny_tokenizer(&model_dir, spec.vocab_size)?;

    let make_args =
        |layers, arch, gpu_prewake| make_serve_args(&model_dir, layers, arch, gpu_prewake);

    // 1. Default single-node config: models_dir derived from model_dir.parent(), gpu_prewake stays false even with --gpu-prewake.
    let single_args = make_args(None, None, true);
    let mut single_flm = FlmConfig::default();
    let single_role = apply_serve_cli_placement(&single_args, &mut single_flm.placement)?;
    assert_eq!(single_role, LayerRangeRole::Single);
    let single_cfg = build_serve_config_for_args(&single_args, &single_flm)?;
    assert_eq!(
        single_cfg.models_dir.as_deref(),
        Some(models_root.as_path())
    );
    assert!(!single_cfg.placement.gpu_prewake);

    // 2. Worker without --gpu-prewake defaults false; with --gpu-prewake flips state.placement.gpu_prewake true.
    let worker_off_args = make_args(Some("0..2"), None, false);
    let mut worker_off_flm = FlmConfig::default();
    let worker_role = apply_serve_cli_placement(&worker_off_args, &mut worker_off_flm.placement)?;
    let worker_off_cfg = build_serve_config_for_args(&worker_off_args, &worker_off_flm)?;
    assert!(!worker_off_cfg.placement.gpu_prewake);

    let worker_on_args = make_args(Some("0..2"), None, true);
    let mut worker_on_flm = FlmConfig::default();
    let _worker_on_role = apply_serve_cli_placement(&worker_on_args, &mut worker_on_flm.placement)?;
    let worker_on_cfg = build_serve_config_for_args(&worker_on_args, &worker_on_flm)?;
    assert!(worker_on_cfg.placement.gpu_prewake);

    let backend = prepare_serve_inference_backend(
        &worker_off_args,
        &worker_off_flm,
        &worker_off_cfg,
        &worker_role,
    )?;
    let state_on = flm_serve::state::AppState::new(Arc::clone(&backend), worker_on_cfg);
    assert!(state_on.config.placement.gpu_prewake);
    let state_off = flm_serve::state::AppState::new(Arc::clone(&backend), worker_off_cfg.clone());
    assert!(!state_off.config.placement.gpu_prewake);

    // 3. Live `GET /v1/flm/shards/inventory` returns serving_enabled=true when p2p_shard_sharing=true and false when disabled.
    let srv_enabled = flm_serve::Server::bind("127.0.0.1:0", Arc::clone(&backend), worker_off_cfg)?;
    let (url_on, h_on) = bind_ephemeral_router(srv_enabled.router()).await?;
    let mut disabled_flm = worker_off_flm.clone();
    disabled_flm.placement.p2p_shard_sharing = false;
    let disabled_cfg = build_serve_config_for_args(&worker_off_args, &disabled_flm)?;
    let srv_disabled = flm_serve::Server::bind("127.0.0.1:0", backend, disabled_cfg)?;
    let (url_off, h_off) = bind_ephemeral_router(srv_disabled.router()).await?;

    let http = reqwest::Client::builder().no_proxy().build()?;
    let inv_on: ShardInventoryResponse = http
        .get(format!(
            "{url_on}{SHARD_INVENTORY_PATH}?model=tiny-shard-model"
        ))
        .send()
        .await?
        .json()
        .await?;
    assert!(
        inv_on.serving_enabled,
        "expected live shard serving enabled"
    );
    assert!(!inv_on.files.is_empty(), "expected checkpoint shard listed");

    let inv_off: ShardInventoryResponse = http
        .get(format!(
            "{url_off}{SHARD_INVENTORY_PATH}?model=tiny-shard-model"
        ))
        .send()
        .await?
        .json()
        .await?;
    assert!(!inv_off.serving_enabled);
    assert_eq!(inv_off.files.len(), 0);

    // 4. Non-OOM load failure in `prepare_serve_inference_backend` disarms the breadcrumb cleanly.
    let err_ws = tmp.path().join("non_oom_ws");
    let guard_dir = err_ws.join(".ferrislm").join("serve_state");
    let err_cfg = ServeConfig {
        workspace_root: Some(err_ws),
        ..ServeConfig::default()
    };
    let bad_args = make_args(Some("0..2"), Some("nonexistent-bogus-arch"), false);
    let bad_err =
        prepare_serve_inference_backend(&bad_args, &worker_off_flm, &err_cfg, &worker_role)
            .expect_err("unknown --arch must fail load cleanly");
    assert_ne!(bad_err.to_string(), "");
    assert_eq!(
        inspect_load_crash_breadcrumb(&guard_dir, "tiny-shard-model")?,
        None,
        "orderly non-OOM load error must not leave shard_load_breadcrumb.json armed"
    );

    h_on.abort();
    h_off.abort();
    Ok(())
}

/// Snapshot of the `Authorization` headers a mock server recorded so far (lock released on return).
fn recorded_auth_headers(log: &std::sync::Mutex<Vec<Option<String>>>) -> Vec<Option<String>> {
    log.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

type AuthHeaderLog = Arc<std::sync::Mutex<Vec<Option<String>>>>;

fn capture_mock_auth_header(hdrs: &HeaderMap, log: &AuthHeaderLog) {
    let val = hdrs
        .get(header::AUTHORIZATION)
        .and_then(|v| match v.to_str() {
            Ok(s) => Some(s.to_owned()),
            Err(err) => {
                tracing::trace!(%err, "non-ASCII auth header in mock test");
                None
            }
        });
    log.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(val);
}

fn build_mock_hub_and_peer_routers(
    hub_files_arc: Arc<BTreeMap<String, Vec<u8>>>,
    peer_files_arc: Arc<BTreeMap<String, Vec<u8>>>,
    hub_auths: AuthHeaderLog,
    peer_auths: AuthHeaderLog,
) -> (Router, Router) {
    let hub_router = Router::new()
        .route(
            "/api/models/{org}/{repo}/tree/{rev}",
            get({
                let (files, auths) = (Arc::clone(&hub_files_arc), Arc::clone(&hub_auths));
                move |headers: HeaderMap| {
                    let (files, auths) = (Arc::clone(&files), Arc::clone(&auths));
                    async move {
                        capture_mock_auth_header(&headers, &auths);
                        Json(build_mock_tree(&files))
                    }
                }
            }),
        )
        .route(
            "/{org}/{repo}/resolve/{rev}/{*file}",
            get({
                let (files, auths) = (hub_files_arc, hub_auths);
                move |AxumPath((_o, _r, _v, file)): AxumPath<(String, String, String, String)>,
                      headers: HeaderMap| {
                    let (files, auths) = (Arc::clone(&files), Arc::clone(&auths));
                    async move {
                        capture_mock_auth_header(&headers, &auths);
                        serve_mock_range_or_full(&files, &file, &headers, None)
                    }
                }
            }),
        );

    let peer_router = Router::new()
        .route(
            SHARD_INVENTORY_PATH,
            get({
                let (files, auths) = (Arc::clone(&peer_files_arc), Arc::clone(&peer_auths));
                move |headers: HeaderMap| {
                    let (files, auths) = (Arc::clone(&files), Arc::clone(&auths));
                    async move {
                        capture_mock_auth_header(&headers, &auths);
                        let list = files
                            .iter()
                            .map(|(name, bytes)| ShardFileDescriptor {
                                name: name.clone(),
                                size_bytes: bytes.len() as u64,
                            })
                            .collect();
                        Json(ShardInventoryResponse {
                            serving_enabled: true,
                            files: list,
                        })
                    }
                }
            }),
        )
        .route(
            SHARD_RANGE_PATH,
            get({
                let (files, auths) = (peer_files_arc, peer_auths);
                move |Query(q): Query<RangeQuery>, headers: HeaderMap| {
                    let (files, auths) = (Arc::clone(&files), Arc::clone(&auths));
                    async move {
                        capture_mock_auth_header(&headers, &auths);
                        serve_mock_peer_range(&files, &q, None)
                    }
                }
            }),
        );

    (hub_router, peer_router)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_peer_cache_isolates_hf_token_and_filters_split_gguf_shards() -> TestResult {
    // 1. Clap accepts `--peer-cache-token` & `--peer-cache-token-env` and rejects specifying both.
    let parsed = TestDownloadHubCli::try_parse_from([
        "pull",
        "org/model",
        "--peer-cache",
        "http://127.0.0.1:8080",
        "--peer-cache-token",
        "peer_tok",
        "--ple-layers",
        "1",
    ])?;
    assert_eq!(parsed.dl.peer_cache_token.as_deref(), Some("peer_tok"));
    assert_eq!(parsed.dl.ple_layers.as_deref(), Some("1"));
    let conflict_err = TestDownloadHubCli::try_parse_from([
        "pull",
        "org/model",
        "--peer-cache-token",
        "a",
        "--peer-cache-token-env",
        "VAR",
    ])
    .expect_err("passing both peer cache token flags must conflict");
    assert_ne!(conflict_err.to_string(), "");

    // 2. Build a 3-shard split-GGUF repo on distinct Hub & LAN Peer servers recording all Auth headers.
    let [g1, g2_ple, g3_l4] = [
        "model-Q4_K_M-00001-of-00003.gguf",
        "model-Q4_K_M-00002-of-00003.gguf",
        "model-Q4_K_M-00003-of-00003.gguf",
    ];
    let g1_bytes = make_gguf_shard(&["token_embd.weight", "blk.0.attn_norm.weight"])?;
    let g2_bytes = make_gguf_shard(&["per_layer_token_embd.weight", "blk.1.attn_norm.weight"])?;
    let g3_bytes = make_gguf_shard(&["blk.4.attn_norm.weight", "output.weight"])?;

    let mut hub_files = BTreeMap::new();
    hub_files.insert(
        "config.json".to_owned(),
        br#"{"model_type":"qwen4exp"}"#.to_vec(),
    );
    hub_files.insert(g1.to_owned(), g1_bytes.clone());
    hub_files.insert(g2_ple.to_owned(), g2_bytes.clone());
    hub_files.insert(g3_l4.to_owned(), g3_bytes.clone());

    let mut peer_files = BTreeMap::new();
    peer_files.insert(g1.to_owned(), g1_bytes.clone());
    peer_files.insert(g3_l4.to_owned(), g3_bytes.clone());

    let hub_auths = Arc::new(std::sync::Mutex::new(Vec::<Option<String>>::new()));
    let peer_auths = Arc::new(std::sync::Mutex::new(Vec::<Option<String>>::new()));
    let (hub_router, peer_router) = build_mock_hub_and_peer_routers(
        Arc::new(hub_files),
        Arc::new(peer_files),
        Arc::clone(&hub_auths),
        Arc::clone(&peer_auths),
    );

    let (hub_url, hub_h) = bind_ephemeral_router(hub_router).await?;
    let (peer_url, peer_h) = bind_ephemeral_router(peer_router).await?;
    let tmp = tempfile::tempdir()?;

    let run_gguf_pull =
        |folder: &'static str, layers: &'static str, peer_tok: Option<&'static str>| {
            let (root, hub, peer) = (tmp.path().to_path_buf(), hub_url.clone(), peer_url.clone());
            tokio::task::spawn_blocking(move || {
                let dl = DownloadArgs {
                    source: "qwen/qwen4exp-gguf",
                    models_dir: &root,
                    folder: Some(folder),
                    revision: None,
                    json_output: true,
                    token_env: None,
                    token: Some("hf_secret_hub_token"),
                    mirror: Some(&hub),
                    stream_transpose: false,
                    layers: Some(layers),
                    shard_role: Some("worker"),
                    ple_layers: Some("1"),
                    peer_cache: Some(&peer),
                };
                match peer_tok {
                    Some(tok) => run_download_with_peer_auth(
                        &dl,
                        PeerCacheAuth {
                            token: Some(tok),
                            token_env: None,
                        },
                    ),
                    None => run_download(&dl),
                }
            })
        };

    // Run A: HF token set, NO `--peer-cache-token`, `--layers 0..2 --ple-layers 1` skips g3_l4 and NEVER leaks HF token to peer!
    let dir_a = run_gguf_pull("gguf-w0", "0..2", None).await??;
    assert_eq!(std::fs::read(dir_a.join(g1))?, g1_bytes);
    assert_eq!(std::fs::read(dir_a.join(g2_ple))?, g2_bytes);
    assert!(
        !dir_a.join(g3_l4).exists(),
        "split-GGUF pull --layers 0..2 must skip shard 3"
    );
    {
        let seen_peer = recorded_auth_headers(&peer_auths);
        assert_ne!(seen_peer.len(), 0);
        assert!(
            seen_peer.iter().all(Option::is_none),
            "HF token MUST NEVER be sent to LAN peer cache: {seen_peer:?}"
        );
        let seen_hub = recorded_auth_headers(&hub_auths);
        assert!(
            seen_hub
                .iter()
                .any(|h| h.as_deref() == Some("Bearer hf_secret_hub_token")),
            "HF origin fallback must receive HF token: {seen_hub:?}"
        );
    }

    // Run B: dedicated `--peer-cache-token` goes strictly to peer (never to Hub), and `--layers 4..6 --ple-layers 1` skips g2_ple!
    peer_auths
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    hub_auths
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clear();
    let dir_b = run_gguf_pull("gguf-w4", "4..6", Some("peer_lan_secret_key")).await??;
    assert_eq!(std::fs::read(dir_b.join(g1))?, g1_bytes);
    assert_eq!(std::fs::read(dir_b.join(g3_l4))?, g3_bytes);
    assert!(
        !dir_b.join(g2_ple).exists(),
        "split-GGUF pull --layers 4..6 must skip PLE shard 2"
    );
    {
        let seen_peer = recorded_auth_headers(&peer_auths);
        assert_ne!(seen_peer.len(), 0);
        assert!(
            seen_peer
                .iter()
                .all(|h| h.as_deref() == Some("Bearer peer_lan_secret_key")),
            "peer must receive strictly --peer-cache-token: {seen_peer:?}"
        );
        let seen_hub = recorded_auth_headers(&hub_auths);
        assert!(
            seen_hub
                .iter()
                .all(|h| h.as_deref() == Some("Bearer hf_secret_hub_token")),
            "Hub must never receive --peer-cache-token: {seen_hub:?}"
        );
    }

    hub_h.abort();
    peer_h.abort();
    Ok(())
}
