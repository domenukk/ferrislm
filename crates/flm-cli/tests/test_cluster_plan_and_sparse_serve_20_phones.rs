// verification-level: V5
#![forbid(unsafe_code)]
//! End-to-end verification for 20-phone distributed CLI workflows:
//! 1. `flm cluster plan --model deepseek-v3-671b --phones 20x16G --bits 3.4 --context 32768`
//!    (human table, `--json`, and `--emit-toml` round-tripping through `PlacementConfig::validate`).
//! 2. `flm cluster plan --model qwen3.5-397b-a17b --phones 20x16G --bits 4.5 --head-mode coordinator`
//!    and `flm cluster plan --model qwen3-next-80b-a3b --phones 20x8G --context 131072`.
//! 3. `flm cluster plan --model <sharded_dir> --phones 6x24G,8x16G,6x12G` selective shard lists +
//!    `flm pull --layers` partial-disk checkpoint download over a live local mirror.
//! 4. Real `prepare_serve_inference_backend` with `LayerRangeRole::Worker` AND `LayerRangeRole::Head`
//!    (hybrid + `0..0` thin coordinator) on multi-shard safetensors directories where **all
//!    non-owned `.safetensors` shard files were physically DELETED from disk**, driving live
//!    `POST /v1/flm/layer-range/forward` and `POST /v1/completions` end-to-end!
//! 5. Parallel `flm cluster status` probing **20 live HTTP worker servers** in `< 2s`, verifying
//!    `healthy_peers == 20`, deterministic order, `served_layers`, `pipeline_covered_layers`,
//!    `standby_replica_count`, and aggregate VRAM.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    process::Command,
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{Json, Router, extract::Path as AxumPath, http::StatusCode, routing::get};
use flm_cli::{
    backend::BackendKind,
    cmd::{
        DownloadArgs, ServeArgs,
        cluster::{
            ClusterCliArgs, ClusterPlanCliArgs, ClusterPlanCommandReport, ClusterSubcommand,
            PeerReachability, execute_cluster_command, execute_cluster_plan_command,
            format_cluster_plan_table, format_cluster_plan_toml_bundle,
            format_cluster_status_table,
        },
        run_download,
        serve::prepare_serve_inference_backend,
        serve_layer_range::{LayerRangeRole, resolve_layer_range_role},
    },
};
use flm_config::{
    FlmConfig,
    placement::{
        ClusterPeerConfig, ClusterPeerRoles, ClusterRoutingMode, LayerRangeSpec, PipelineTopology,
        PlacementConfig, WireActivationDType,
    },
};
use flm_runtime::cluster_planner::PlannedNodeRole;
use flm_safetensors::{
    AtomicFileSafeTensorsWriter, DeclaredTensor, FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX,
    SafeTensors,
};
use flm_serve::{CapabilitiesResponse, ServeConfig, Server};
use serde::{Deserialize, Serialize};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const TWENTY_PHONES: usize = 20;
const DEEPSEEK_LAYERS: usize = 61;
const QWEN35_LAYERS: usize = 60;
const QWEN_NEXT_LAYERS: usize = 48;
const TEST_SHARDED_LAYERS: usize = 4;
const TEST_VOCAB_SIZE: usize = 1024;
const PARALLEL_STATUS_BUDGET: Duration = Duration::from_secs(2);
const MOCK_PRIMARY_WORKERS: usize = 18;
const MOCK_STANDBY_WORKERS: usize = 2;
const MOCK_LAYERS_TOTAL: usize = 54;
const MOCK_LAYERS_PER_WORKER: usize = 3;
const MOCK_VRAM_FREE_BASE_MB: u64 = 12_000;
const MOCK_VRAM_TOTAL_MB: u64 = 16_384;
const MOCK_WEIGHT_BYTES_PER_WORKER: u64 = 64 * 1024 * 1024;
const MOCK_MAX_SESSIONS: usize = 8;

#[derive(Debug, Serialize)]
struct SafetensorsIndexManifest {
    metadata: SafetensorsIndexMeta,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
struct SafetensorsIndexMeta {
    total_size: u64,
}

#[derive(Debug, Serialize)]
struct CompletionReq<'a> {
    model: &'a str,
    prompt: &'a str,
    max_tokens: usize,
    temperature: f32,
}

#[derive(Debug, Deserialize)]
struct CompletionChoice {
    text: String,
}

#[derive(Debug, Deserialize)]
struct CompletionResp {
    choices: Vec<CompletionChoice>,
}

#[derive(Debug, Clone, Serialize)]
struct MockHubLfs {
    oid: String,
    size: u64,
}

#[derive(Debug, Clone, Serialize)]
struct MockHubTreeEntry {
    #[serde(rename = "type")]
    entry_type: &'static str,
    path: String,
    size: u64,
    lfs: MockHubLfs,
}

#[derive(Debug, Clone, Serialize)]
struct MockWorkerDeviceDto {
    device_name: String,
    platform: &'static str,
    execution_path: &'static str,
    unified_memory: bool,
    vram_free_mb: u64,
    vram_total_mb: u64,
}

#[derive(Debug, Clone, Serialize)]
struct MockWorkerLayerRangeDto {
    start_layer: usize,
    end_layer: usize,
    active_layer_weight_bytes: u64,
    active_sessions: usize,
    max_sessions: usize,
    gpu_enabled: bool,
    max_ring_hops: usize,
}

#[derive(Debug, Clone, Serialize)]
struct MockWorkerCapsDto {
    model: &'static str,
    supports_reasoning: bool,
    supports_tools: bool,
    constrained_decoding: bool,
    max_context_length: usize,
    quantization: &'static str,
    device: MockWorkerDeviceDto,
    layer_range_info: MockWorkerLayerRangeDto,
}

#[derive(Debug, Clone, Serialize)]
struct MockWorkerStatsDto {
    active_requests: usize,
    queue_depth: usize,
}

fn bucket_name_for_tensor(name: &str, num_layers: usize) -> String {
    for layer_idx in 0..num_layers {
        let prefix = format!("model.layers.{layer_idx}.");
        if name.starts_with(&prefix) {
            return format!("layer_{layer_idx:02}");
        }
    }
    if name.contains("word_embeddings") || name.contains("embed_tokens") {
        return "embed".to_owned();
    }
    "head".to_owned()
}

/// Builds a genuine multi-shard safetensors checkpoint where `embed`, each decoder layer
/// `0..num_layers`, and `norm + lm_head` live in strictly disjoint `model-0000k-of-0000N.safetensors`
/// shard files backed by `model.safetensors.index.json` (removing the monolithic `model.safetensors`).
fn create_disjoint_sharded_checkpoint(dir: &Path, num_layers: usize) -> TestResult<Vec<String>> {
    std::fs::create_dir_all(dir)?;
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: TEST_VOCAB_SIZE,
        num_layers,
        ..Default::default()
    };
    spec.create_in_dir(dir)?;
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(dir, spec.vocab_size)?;

    let mono_path = dir.join(FILE_MODEL_SAFETENSORS);
    let st = SafeTensors::open(&mono_path)?;
    let mut bucket_order = vec!["embed".to_owned()];
    for l in 0..num_layers {
        bucket_order.push(format!("layer_{l:02}"));
    }
    bucket_order.push("head".to_owned());

    let mut buckets: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut names: Vec<String> = st.tensor_names().map(str::to_owned).collect();
    names.sort();
    for name in names {
        let bucket = bucket_name_for_tensor(&name, num_layers);
        buckets.entry(bucket).or_default().push(name);
    }

    let non_empty_buckets: Vec<(String, Vec<String>)> = bucket_order
        .into_iter()
        .filter_map(|key| buckets.remove(&key).map(|tensors| (key, tensors)))
        .filter(|(_k, tensors)| !tensors.is_empty())
        .collect();
    let total_shards = non_empty_buckets.len();
    let mut weight_map = BTreeMap::new();
    let mut shard_filenames = Vec::with_capacity(total_shards);
    let mut total_size = 0_u64;

    for (idx, (_bucket, tensor_names)) in non_empty_buckets.into_iter().enumerate() {
        let shard_name = format!("model-{:05}-of-{total_shards:05}.safetensors", idx + 1);
        let mut declared = Vec::with_capacity(tensor_names.len());
        for tname in &tensor_names {
            let desc = st.desc(tname).ok_or("missing tensor descriptor")?;
            let bytes = st.bytes(tname)?;
            total_size = total_size.saturating_add(bytes.len() as u64);
            declared.push(DeclaredTensor::new(tname.clone(), desc.dtype, desc.shape)?);
            weight_map.insert(tname.clone(), shard_name.clone());
        }
        let shard_path = dir.join(&shard_name);
        let mut writer =
            AtomicFileSafeTensorsWriter::create(&shard_path, declared, BTreeMap::new())?;
        for tname in &tensor_names {
            writer.write_tensor(tname, st.bytes(tname)?)?;
        }
        let _digest = writer.finish()?;
        shard_filenames.push(shard_name);
    }

    drop(st);
    std::fs::remove_file(&mono_path)?;
    let index_manifest = SafetensorsIndexManifest {
        metadata: SafetensorsIndexMeta { total_size },
        weight_map,
    };
    std::fs::write(
        dir.join(FILE_SAFETENSORS_INDEX),
        serde_json::to_vec_pretty(&index_manifest)?,
    )?;
    Ok(shard_filenames)
}

/// Copies `src_dir` to `dst_dir`, physically omitting every `.safetensors` file not in `keep_shards`.
fn copy_checkpoint_with_only_shards(
    src_dir: &Path,
    dst_dir: &Path,
    keep_shards: &BTreeSet<&str>,
) -> TestResult {
    std::fs::create_dir_all(dst_dir)?;
    for entry_res in std::fs::read_dir(src_dir)? {
        let entry = entry_res?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let fname = entry
            .file_name()
            .into_string()
            .map_err(|_os| "non-UTF8 filename in test dir")?;
        let is_st = Path::new(&fname)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"));
        if is_st && !keep_shards.contains(fname.as_str()) {
            continue;
        }
        std::fs::copy(&path, dst_dir.join(&fname))?;
    }
    Ok(())
}

struct RunningServeNode {
    server: Arc<Server>,
    handle: Option<std::thread::JoinHandle<()>>,
    url: String,
}

impl RunningServeNode {
    fn start(backend: Arc<dyn flm_serve::InferenceBackend>) -> TestResult<Self> {
        let server = Arc::new(Server::bind(
            "127.0.0.1:0",
            backend,
            ServeConfig::default(),
        )?);
        let port = server.local_addr()?.port();
        let runner = Arc::clone(&server);
        let handle = std::thread::spawn(move || {
            if let Err(err) = runner.run_sync() {
                tracing::debug!(error = %err, "test flm-serve node exited");
            }
        });
        let url = format!("http://127.0.0.1:{port}");
        for _ in 0..100 {
            match std::net::TcpStream::connect(("127.0.0.1", port)) {
                Ok(_sock) => break,
                Err(_err) => std::thread::sleep(Duration::from_millis(10)),
            }
        }
        Ok(Self {
            server,
            handle: Some(handle),
            url,
        })
    }
}

impl Drop for RunningServeNode {
    fn drop(&mut self) {
        self.server.shutdown();
        if let Some(handle) = self.handle.take()
            && let Err(panic_payload) = handle.join()
        {
            tracing::warn!(?panic_payload, "test flm-serve node join panicked");
        }
    }
}

fn default_plan_args(model: &str, phones: &str) -> ClusterPlanCliArgs {
    ClusterPlanCliArgs {
        model: model.to_owned(),
        phones: Some(phones.to_owned()),
        from_peers: false,
        adb_probe: false,
        serials: Vec::new(),
        exclude_serial: Vec::new(),
        arch: None,
        bits: None,
        context: 32_768,
        activation_dtype: "auto".to_owned(),
        topology: "auto".to_owned(),
        head_mode: "hybrid".to_owned(),
        microbatch: 256,
        draft_k: 4,
        prompt_tokens: 4_096,
        no_standby: false,
        sort_by_ram: false,
        emit_toml: false,
        emit_bootstrap: false,
        workdir: None,
    }
}

#[test]
fn cluster_plan_20_phones_deepseek_qwen35_qwen_flash_human_json_and_toml() -> TestResult {
    // 1. DeepSeek-V3 671B across 20x16G @ 3.4 bpw, 32K context (human, JSON, and --emit-toml).
    let mut ds_args = default_plan_args("deepseek-v3-671b", "20x16G");
    ds_args.bits = Some("3.4".to_owned());
    ds_args.context = 32_768;
    let ds_report = execute_cluster_plan_command(&ds_args)?;
    assert_eq!(ds_report.plan.num_layers, DEEPSEEK_LAYERS);
    assert_eq!(ds_report.plan.assignments.len(), TWENTY_PHONES);
    assert_eq!(
        ds_report.plan.perf.resolved_activation_dtype,
        WireActivationDType::Q8_0
    );
    assert!(ds_report.plan.perf.prefill_pipeline_speedup_x > 1.5);
    assert!(
        ds_report.plan.perf.estimated_speculative_tok_per_s
            > ds_report.plan.perf.estimated_decode_tok_per_s
    );
    for node in &ds_report.plan.assignments {
        assert!(
            node.total_used_bytes <= node.usable_ram_bytes,
            "node {} exceeded budget ({} > {})",
            node.name,
            node.total_used_bytes,
            node.usable_ram_bytes
        );
    }

    let human = format_cluster_plan_table(&ds_report);
    assert!(human.contains("Node"));
    assert!(human.contains("Wire DType=q8_0"));
    assert!(human.contains("Prefill TTFT"));
    assert!(human.contains("Speculative (K=4)"));
    assert!(human.contains("flm pull"));
    assert!(human.contains("flm serve"));

    let toml_bundle = format_cluster_plan_toml_bundle(&ds_report);
    assert!(toml_bundle.contains("flm pull"));
    assert!(toml_bundle.contains("flm serve"));
    let parsed_cfg = FlmConfig::from_toml(&toml_bundle)?;
    parsed_cfg.placement.validate()?;
    assert_eq!(
        parsed_cfg.placement.routing_mode,
        ClusterRoutingMode::LayerRangePipeline
    );
    assert_eq!(
        parsed_cfg.placement.activation_dtype,
        WireActivationDType::Auto
    );
    assert!(
        ds_report.bootstrap_commands[0]
            .serve_command
            .contains("--activation-dtype auto"),
        "expected head serve command to preserve `--activation-dtype auto`, got: {}",
        ds_report.bootstrap_commands[0].serve_command
    );
    assert_eq!(parsed_cfg.placement.peers.len(), TWENTY_PHONES - 1);

    // Also verify real `flm` CLI binary subprocess invocation for `--json` and `--emit-toml`.
    let flm_bin = env!("CARGO_BIN_EXE_flm");
    let json_out = Command::new(flm_bin)
        .args([
            "cluster",
            "plan",
            "--model",
            "deepseek-v3-671b",
            "--phones",
            "20x16G",
            "--bits",
            "3.4",
            "--context",
            "32768",
            "--json",
        ])
        .output()?;
    assert!(
        json_out.status.success(),
        "flm cluster plan --json failed: {}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let cli_json: ClusterPlanCommandReport = serde_json::from_slice(&json_out.stdout)?;
    assert_eq!(cli_json.plan.num_layers, DEEPSEEK_LAYERS);
    assert_eq!(cli_json.bootstrap_commands.len(), TWENTY_PHONES);

    let emit_out = Command::new(flm_bin)
        .args([
            "cluster",
            "plan",
            "--model",
            "deepseek-v3-671b",
            "--phones",
            "20x16G",
            "--bits",
            "3.4",
            "--context",
            "32768",
            "--emit-toml",
        ])
        .output()?;
    assert!(
        emit_out.status.success(),
        "flm cluster plan --emit-toml failed: {}",
        String::from_utf8_lossy(&emit_out.stderr)
    );
    let cli_toml = FlmConfig::from_toml(std::str::from_utf8(&emit_out.stdout)?)?;
    cli_toml.placement.validate()?;

    // 2a. Qwen3.5-397B-A17B across 20x16G @ 4.5 bpw with coordinator-only head (`0..0`).
    let mut q35_args = default_plan_args("qwen3.5-397b-a17b", "20x16G");
    q35_args.bits = Some("4.5".to_owned());
    q35_args.head_mode = "coordinator".to_owned();
    let q35_report = execute_cluster_plan_command(&q35_args)?;
    assert_eq!(q35_report.plan.num_layers, QWEN35_LAYERS);
    assert_eq!(
        q35_report.plan.assignments[0].role,
        PlannedNodeRole::HeadCoordinator
    );
    assert_eq!(q35_report.plan.assignments[0].layers, None);
    assert!(
        q35_report.bootstrap_commands[0]
            .pull_command
            .contains("--layers 0..0 --shard-role coordinator")
    );
    let q35_cfg = FlmConfig::from_toml(&q35_report.head_placement_toml)?;
    q35_cfg.placement.validate()?;
    let q35_covered: usize = q35_cfg
        .placement
        .effective_remote_layer_range_peers()
        .iter()
        .map(|p| p.layers.len())
        .sum();
    assert_eq!(q35_covered, QWEN35_LAYERS);

    // 2b. Qwen3-Next-80B-A3B (Qwen Flash) across 20x8G @ 131072 context:
    //     Default packs onto fewest hops + hot-standby spares; `--use-all-nodes` spreads across Q8_0 ring.
    let mut qnext_args = default_plan_args("qwen3-next-80b-a3b", "20x8G");
    qnext_args.context = 131_072;
    let qnext_fewest = execute_cluster_plan_command(&qnext_args)?;
    assert_eq!(qnext_fewest.plan.num_layers, QWEN_NEXT_LAYERS);
    assert_eq!(qnext_fewest.plan.assignments.len(), TWENTY_PHONES);
    assert!(qnext_fewest.plan.perf.standby_replica_count >= 10);
    let qnext_report =
        flm_cli::cmd::cluster::execute_cluster_plan_command_with_use_all_nodes(&qnext_args, true)?;
    assert_eq!(qnext_report.plan.num_layers, QWEN_NEXT_LAYERS);
    assert_eq!(qnext_report.plan.assignments.len(), TWENTY_PHONES);
    assert_eq!(
        qnext_report.plan.perf.resolved_activation_dtype,
        WireActivationDType::Q8_0
    );
    let qnext_cfg = FlmConfig::from_toml(&qnext_report.head_placement_toml)?;
    qnext_cfg.placement.validate()?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cluster_plan_sharded_dir_and_flm_pull_layers_download_only_assigned_shards() -> TestResult
{
    let temp = tempfile::tempdir()?;
    let sharded_dir = temp.path().join("qwen-sharded-20p");
    // 6-layer sharded checkpoint -> 8 shard files (embed + 6 layers + head).
    let shard_files = create_disjoint_sharded_checkpoint(&sharded_dir, 6)?;
    assert_eq!(shard_files.len(), 8);

    // 3a. `flm cluster plan --model <sharded_dir> --phones 6x24G,8x16G,6x12G` (20 phones):
    //     - Default fewest-hops fits the tiny 6-layer model on phone-00 with 0 remote hops + 19 spares!
    //     - `--use-all-nodes` distributes 1 layer/phone across 6 primaries + 14 hot-standby replicas!
    let model_path_str = sharded_dir.to_string_lossy().into_owned();
    let plan_args = default_plan_args(&model_path_str, "6x24G,8x16G,6x12G");
    let single_hop = execute_cluster_plan_command(&plan_args)?;
    assert_eq!(single_hop.plan.perf.active_pipeline_stages, 1);
    assert_eq!(single_hop.plan.perf.remote_stage_count, 0);
    let report =
        flm_cli::cmd::cluster::execute_cluster_plan_command_with_use_all_nodes(&plan_args, true)?;
    assert_eq!(report.plan.num_layers, 6);
    assert_eq!(report.plan.assignments.len(), TWENTY_PHONES);
    // 6 layers across 20 phones -> 1 hybrid head + 5 primary workers + 14 hot-standby replicas!
    assert!(report.plan.perf.standby_replica_count > 0);
    for node in &report.plan.assignments {
        if let PlannedNodeRole::PrimaryWorker { .. } = node.role {
            assert_ne!(node.shard_files, Vec::<String>::new());
            assert!(
                node.shard_files.len() < shard_files.len(),
                "worker {} must only pull its own layer shard(s), got {:?}",
                node.name,
                node.shard_files
            );
            assert!(
                !node.shard_files.contains(&shard_files[0]),
                "worker {} must not download embed shard {}",
                node.name,
                shard_files[0]
            );
            assert!(
                !node.shard_files.contains(&shard_files[7]),
                "worker {} must not download lm_head shard {}",
                node.name,
                shard_files[7]
            );
        }
    }
    let worker_boot = report
        .bootstrap_commands
        .iter()
        .find(|c| c.role.starts_with("worker["))
        .ok_or("expected at least one worker bootstrap command")?;
    assert!(worker_boot.pull_command.contains("flm pull"));
    assert!(worker_boot.pull_command.contains("--layers "));
    assert!(worker_boot.pull_command.contains("--shard-role worker"));
    assert!(worker_boot.serve_command.contains("flm serve"));
    assert!(worker_boot.serve_command.contains("--layers "));

    // 3b. Serve `sharded_dir` via a live mock HF Hub mirror and execute `flm pull --layers 2..4`.
    let mut file_blobs: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut tree_entries: Vec<MockHubTreeEntry> = Vec::new();
    for entry_res in std::fs::read_dir(&sharded_dir)? {
        let entry = entry_res?;
        let fname = entry
            .file_name()
            .into_string()
            .map_err(|_os| "non-UTF8 filename")?;
        let bytes = std::fs::read(entry.path())?;
        let sha256 = flm_get::compute_sha256_hex(&bytes);
        tree_entries.push(MockHubTreeEntry {
            entry_type: "file",
            path: fname.clone(),
            size: bytes.len() as u64,
            lfs: MockHubLfs {
                oid: sha256,
                size: bytes.len() as u64,
            },
        });
        file_blobs.insert(fname, bytes);
    }
    tree_entries.sort_by(|a, b| a.path.cmp(&b.path));
    let tree = Arc::new(tree_entries);
    let blobs = Arc::new(file_blobs);

    let tree_clone = Arc::clone(&tree);
    let blobs_clone = Arc::clone(&blobs);
    let hub_router = Router::new()
        .route(
            "/api/models/testorg/sharded-model/tree/main",
            get(move || {
                let payload = Arc::clone(&tree_clone);
                async move { Json((*payload).clone()) }
            }),
        )
        .route(
            "/testorg/sharded-model/resolve/main/{filename}",
            get(move |AxumPath(filename): AxumPath<String>| {
                let map = Arc::clone(&blobs_clone);
                async move {
                    match map.get(&filename) {
                        Some(bytes) => (StatusCode::OK, bytes.clone()),
                        None => (StatusCode::NOT_FOUND, Vec::new()),
                    }
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let hub_port = listener.local_addr()?.port();
    let mirror_url = format!("http://127.0.0.1:{hub_port}");
    let hub_handle = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, hub_router).await {
            tracing::debug!(error = %err, "mock HF hub exited");
        }
    });

    let pull_dest_root = temp.path().join("pulled_worker");
    let mirror_owned = mirror_url.clone();
    let pull_root_owned = pull_dest_root.clone();
    let pulled_dir = tokio::task::spawn_blocking(move || {
        run_download(&DownloadArgs {
            source: "testorg/sharded-model",
            models_dir: &pull_root_owned,
            folder: Some("phone-worker-2-4"),
            revision: None,
            json_output: true,
            token_env: None,
            token: None,
            mirror: Some(&mirror_owned),
            stream_transpose: false,
            layers: Some("2..4"),
            shard_role: Some("worker"),
            ple_layers: None,
            peer_cache: None,
        })
    })
    .await??;

    // Layers 2 and 3 live strictly in shards `model-00004-of-00008.safetensors` & `model-00005-of-00008.safetensors`.
    assert!(pulled_dir.join("config.json").is_file());
    assert!(pulled_dir.join("tokenizer.json").is_file());
    assert!(pulled_dir.join(FILE_SAFETENSORS_INDEX).is_file());
    assert!(pulled_dir.join(&shard_files[3]).is_file());
    assert!(pulled_dir.join(&shard_files[4]).is_file());
    for forbidden_idx in [0usize, 1, 2, 5, 6, 7] {
        assert!(
            !pulled_dir.join(&shard_files[forbidden_idx]).exists(),
            "worker pull --layers 2..4 must NOT download non-owned shard {}",
            shard_files[forbidden_idx]
        );
    }

    // Also pull a `0..0` thin coordinator slice and verify only embed + lm_head shards land on disk.
    let coord_root = temp.path().join("pulled_coord");
    let coord_dir = tokio::task::spawn_blocking(move || {
        run_download(&DownloadArgs {
            source: "testorg/sharded-model",
            models_dir: &coord_root,
            folder: Some("phone-coord"),
            revision: None,
            json_output: true,
            token_env: None,
            token: None,
            mirror: Some(&mirror_url),
            stream_transpose: false,
            layers: Some("0..0"),
            shard_role: None,
            ple_layers: None,
            peer_cache: None,
        })
    })
    .await??;
    assert!(coord_dir.join(&shard_files[0]).is_file());
    assert!(coord_dir.join(&shard_files[7]).is_file());
    for layer_shard in shard_files.iter().take(7).skip(1) {
        assert!(
            !coord_dir.join(layer_shard).exists(),
            "coordinator pull --layers 0..0 must NOT download decoder shard {layer_shard}"
        );
    }

    hub_handle.abort();
    Ok(())
}

const fn make_sparse_test_serve_args<'a>(
    model_dir: &'a Path,
    layers: Option<&'a str>,
    activation_dtype: Option<&'a str>,
    topology: Option<&'a str>,
    prefill_microbatch: Option<usize>,
) -> ServeArgs<'a> {
    ServeArgs {
        model_dir,
        arch: None,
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
        activation_dtype,
        topology,
        ring_transport: None,
        prefill_microbatch,
        mtp_draft_tokens: None,
        gpu_prewake: false,
        pair_listen: false,
        node_name: None,
        prefill_ondemand: false,
    }
}

fn spawn_partial_worker_node(
    full_dir: &Path,
    worker_dir: &Path,
    shards: &[String],
    keep_indices: &[usize],
    range_spec: &str,
    max_sessions: Option<usize>,
) -> TestResult<RunningServeNode> {
    let keep_set: BTreeSet<&str> = keep_indices
        .iter()
        .filter_map(|&idx| shards.get(idx).map(String::as_str))
        .collect();
    copy_checkpoint_with_only_shards(full_dir, worker_dir, &keep_set)?;
    for (idx, shard_name) in shards.iter().enumerate() {
        if !keep_indices.contains(&idx) {
            assert!(!worker_dir.join(shard_name).exists());
        }
    }
    let mut cfg = FlmConfig::default();
    cfg.placement.max_worker_sessions = max_sessions;
    let role = resolve_layer_range_role(&cfg.placement, Some(range_spec))?;
    let backend = prepare_serve_inference_backend(
        &make_sparse_test_serve_args(worker_dir, Some(range_spec), None, None, None),
        &cfg,
        &ServeConfig::default(),
        &role,
    )?;
    RunningServeNode::start(backend)
}

#[test]
fn sparse_serve_worker_and_head_run_with_non_owned_safetensors_shards_physically_deleted()
-> TestResult {
    let temp = tempfile::tempdir()?;
    let full_dir = temp.path().join("full_4layer_sharded");
    // Shards: [0]=embed, [1]=layer0, [2]=layer1, [3]=layer2, [4]=layer3, [5]=head
    let shards = create_disjoint_sharded_checkpoint(&full_dir, TEST_SHARDED_LAYERS)?;
    assert_eq!(shards.len(), 6);

    // Baseline single-device greedy completion on the full checkpoint.
    let single_backend = prepare_serve_inference_backend(
        &make_sparse_test_serve_args(&full_dir, None, None, None, None),
        &FlmConfig::default(),
        &ServeConfig::default(),
        &LayerRangeRole::Single,
    )?;
    let single_node = RunningServeNode::start(single_backend)?;

    // First worker serves layers 0..2 with ONLY shard[1] & shard[2] on disk.
    let first_worker = spawn_partial_worker_node(
        &full_dir,
        &temp.path().join("phone_worker_0_2"),
        &shards,
        &[1, 2],
        "0..2",
        None,
    )?;

    // Second worker serves layers 2..4 with ONLY shard[3] & shard[4] on disk.
    let second_worker = spawn_partial_worker_node(
        &full_dir,
        &temp.path().join("phone_worker_2_4"),
        &shards,
        &[3, 4],
        "2..4",
        Some(6),
    )?;

    // Hybrid Head holds ONLY embed + layers 0..2 + head (shards 3 & 4 DELETED!) and routes 2..4 -> Second worker.
    let hybrid_head_dir = temp.path().join("phone_hybrid_head");
    let keep_hybrid: BTreeSet<&str> = [
        shards[0].as_str(),
        shards[1].as_str(),
        shards[2].as_str(),
        shards[5].as_str(),
    ]
    .into_iter()
    .collect();
    copy_checkpoint_with_only_shards(&full_dir, &hybrid_head_dir, &keep_hybrid)?;
    assert!(!hybrid_head_dir.join(&shards[3]).exists());
    assert!(!hybrid_head_dir.join(&shards[4]).exists());

    let hybrid_placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        peers: vec![ClusterPeerConfig {
            name: "phone-worker-b".to_owned(),
            url: second_worker.url.clone(),
            token_ref: None,
            tls_cert_fp: None,
            roles: ClusterPeerRoles::pipeline_only(),
            layer_range: Some(LayerRangeSpec { start: 2, end: 4 }),
        }],
        ..PlacementConfig::default()
    };
    let hybrid_role = resolve_layer_range_role(&hybrid_placement, None)?;
    let hybrid_backend = prepare_serve_inference_backend(
        &make_sparse_test_serve_args(&hybrid_head_dir, None, Some("f32"), Some("ring"), Some(4)),
        &FlmConfig {
            placement: hybrid_placement,
            ..FlmConfig::default()
        },
        &ServeConfig::default(),
        &hybrid_role,
    )?;
    let hybrid_head_node = RunningServeNode::start(hybrid_backend)?;

    // Thin Coordinator Head (`0..0` decoder layers!) holds ONLY embed + head (ALL 4 layer shards DELETED!)
    // and drives First worker (0..2) + Second worker (2..4) via star topology with Q8_0 wire framing!
    let coord_head_dir = temp.path().join("phone_coord_head");
    let keep_coord: BTreeSet<&str> = [shards[0].as_str(), shards[5].as_str()]
        .into_iter()
        .collect();
    copy_checkpoint_with_only_shards(&full_dir, &coord_head_dir, &keep_coord)?;
    for deleted_shard in shards.iter().take(5).skip(1) {
        assert!(!coord_head_dir.join(deleted_shard).exists());
    }
    let coord_placement = PlacementConfig {
        routing_mode: ClusterRoutingMode::LayerRangePipeline,
        peers: vec![
            ClusterPeerConfig {
                name: "phone-worker-a".to_owned(),
                url: first_worker.url.clone(),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: Some(LayerRangeSpec { start: 0, end: 2 }),
            },
            ClusterPeerConfig {
                name: "phone-worker-b".to_owned(),
                url: second_worker.url.clone(),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles::pipeline_only(),
                layer_range: Some(LayerRangeSpec { start: 2, end: 4 }),
            },
        ],
        ..PlacementConfig::default()
    };
    let coord_role = resolve_layer_range_role(&coord_placement, None)?;
    let coord_backend = prepare_serve_inference_backend(
        &make_sparse_test_serve_args(&coord_head_dir, None, Some("f32"), Some("star"), Some(3)),
        &FlmConfig {
            placement: coord_placement.clone(),
            ..FlmConfig::default()
        },
        &ServeConfig::default(),
        &coord_role,
    )?;
    let coord_f32_node = RunningServeNode::start(coord_backend)?;

    let coord_q8_backend = prepare_serve_inference_backend(
        &make_sparse_test_serve_args(&coord_head_dir, None, Some("q8_0"), Some("star"), Some(3)),
        &FlmConfig {
            placement: coord_placement,
            ..FlmConfig::default()
        },
        &ServeConfig::default(),
        &coord_role,
    )?;
    let coord_q8_node = RunningServeNode::start(coord_q8_backend)?;

    // Execute live HTTP capabilities & completions against all partial-disk nodes!
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let client = reqwest::Client::new();

    // Check Second worker reports accurate sparse `layer_range_info` and configured `max_sessions = 6`.
    let wb_caps: CapabilitiesResponse = rt.block_on(async {
        client
            .get(format!("{}/v1/flm/capabilities", second_worker.url))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await
    })?;
    let lr_info = wb_caps
        .layer_range_info
        .ok_or("worker B must expose layer_range_info")?;
    assert_eq!(lr_info.start_layer, 2);
    assert_eq!(lr_info.end_layer, 4);
    assert!(lr_info.active_layer_weight_bytes > 0);
    assert_eq!(lr_info.max_sessions, 6);
    assert_eq!(
        lr_info.max_ring_hops,
        flm_serve::api::layer_range::MAX_RING_HOPS
    );

    let run_completion = |base_url: &str, model: &str| -> TestResult<String> {
        let resp: CompletionResp = rt.block_on(async {
            client
                .post(format!("{base_url}/v1/completions"))
                .json(&CompletionReq {
                    model,
                    prompt: "hello distributed phones",
                    max_tokens: 6,
                    temperature: 0.0,
                })
                .send()
                .await?
                .error_for_status()?
                .json()
                .await
        })?;
        Ok(resp
            .choices
            .into_iter()
            .next()
            .ok_or("missing completion choice")?
            .text)
    };

    let expected_text = run_completion(&single_node.url, "full_4layer_sharded")?;
    assert_ne!(expected_text, "");

    // Hybrid sparse head (missing shards 3..4) + sparse Worker B (missing shards 0,1,2,5) matches 100% bit-exact!
    let hybrid_text = run_completion(&hybrid_head_node.url, "phone_hybrid_head")?;
    assert_eq!(
        hybrid_text, expected_text,
        "partial-disk hybrid head + partial-disk worker B must match full single-device decode bit-for-bit"
    );

    // 0-layer Coordinator head (missing ALL 4 decoder layer shards!) + Worker A + Worker B matches 100% bit-exact!
    let coord_f32_text = run_completion(&coord_f32_node.url, "phone_coord_head")?;
    assert_eq!(
        coord_f32_text, expected_text,
        "partial-disk 0..0 coordinator head + two partial-disk workers must match single-device decode bit-for-bit"
    );

    // Q8_0 compressed activation transport over partial-disk workers also generates cleanly!
    let coord_q8_text = run_completion(&coord_q8_node.url, "phone_coord_head")?;
    assert_ne!(coord_q8_text, "");

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parallel_cluster_status_and_from_peers_plan_across_20_live_phone_servers() -> TestResult {
    assert_eq!(MOCK_PRIMARY_WORKERS + MOCK_STANDBY_WORKERS, TWENTY_PHONES);
    let temp = tempfile::tempdir()?;
    let mut server_handles = Vec::with_capacity(TWENTY_PHONES);
    let mut peers = Vec::with_capacity(TWENTY_PHONES);
    let mut expected_free_sum = 0_u64;

    for idx in 0..TWENTY_PHONES {
        // First 18 phones cover disjoint 3-layer slices [0..3), [3..6), ..., [51..54);
        // phones 18 & 19 are hot-standby replicas mirroring [0..3) and [3..6).
        let stage_idx = if idx < MOCK_PRIMARY_WORKERS {
            idx
        } else {
            idx - MOCK_PRIMARY_WORKERS
        };
        let start_layer = stage_idx * MOCK_LAYERS_PER_WORKER;
        let end_layer = start_layer + MOCK_LAYERS_PER_WORKER;
        let vram_free_mb = MOCK_VRAM_FREE_BASE_MB + (idx as u64) * 64;
        expected_free_sum += vram_free_mb;

        let caps = MockWorkerCapsDto {
            model: "deepseek-v3-671b-q3k",
            supports_reasoning: true,
            supports_tools: true,
            constrained_decoding: true,
            max_context_length: 32_768,
            quantization: "Q3_K",
            device: MockWorkerDeviceDto {
                device_name: format!("Adreno-Phone-{idx:02}"),
                platform: "android_vulkan",
                execution_path: "gpu_vulkan",
                unified_memory: true,
                vram_free_mb,
                vram_total_mb: MOCK_VRAM_TOTAL_MB,
            },
            layer_range_info: MockWorkerLayerRangeDto {
                start_layer,
                end_layer,
                active_layer_weight_bytes: MOCK_WEIGHT_BYTES_PER_WORKER,
                active_sessions: idx % 3,
                max_sessions: MOCK_MAX_SESSIONS,
                gpu_enabled: true,
                max_ring_hops: flm_serve::api::layer_range::MAX_RING_HOPS,
            },
        };
        let stats = MockWorkerStatsDto {
            active_requests: idx % 2,
            queue_depth: 0,
        };
        let app = Router::new()
            .route(
                "/v1/flm/capabilities",
                get(move || {
                    let c = caps.clone();
                    async move {
                        // Simulate realistic 25 ms Wi-Fi RTT: sequential probing would take >= 1.0s,
                        // whereas 16-way parallel probing completes in ~60-150 ms!
                        tokio::time::sleep(Duration::from_millis(25)).await;
                        Json(c)
                    }
                }),
            )
            .route(
                "/v1/flm/stats",
                get(move || {
                    let s = stats.clone();
                    async move { Json(s) }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        server_handles.push(tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                tracing::debug!(error = %err, "mock phone worker server exited");
            }
        }));
        peers.push(ClusterPeerConfig {
            name: format!("phone-{idx:02}"),
            url: format!("http://127.0.0.1:{port}"),
            token_ref: None,
            tls_cert_fp: None,
            roles: ClusterPeerRoles::pipeline_only(),
            layer_range: Some(LayerRangeSpec {
                start: start_layer,
                end: end_layer,
            }),
        });
    }

    let cfg = FlmConfig {
        placement: PlacementConfig {
            routing_mode: ClusterRoutingMode::LayerRangePipeline,
            activation_dtype: WireActivationDType::Q8_0,
            topology: PipelineTopology::Ring,
            peers,
            ..PlacementConfig::default()
        },
        ..FlmConfig::default()
    };
    cfg.placement.validate()?;
    std::fs::write(temp.path().join("agent.toml"), cfg.to_toml()?)?;

    // 5. Probe all 20 live worker servers in parallel in strictly < 2s!
    let workdir: PathBuf = temp.path().to_path_buf();
    let t0 = Instant::now();
    let status = execute_cluster_command(&ClusterCliArgs {
        command: Some(ClusterSubcommand::Status),
        workdir: Some(workdir.clone()),
    })?;
    let elapsed = t0.elapsed();
    assert!(
        elapsed < PARALLEL_STATUS_BUDGET,
        "20-phone parallel cluster status took {elapsed:?}, exceeding {PARALLEL_STATUS_BUDGET:?}"
    );
    assert_eq!(status.total_peers, TWENTY_PHONES);
    assert_eq!(status.healthy_peers, TWENTY_PHONES);
    assert_eq!(status.unreachable_peers, 0);
    assert_eq!(status.pipeline_covered_layers, MOCK_LAYERS_TOTAL);
    assert_eq!(status.standby_replica_count, MOCK_STANDBY_WORKERS);
    assert_eq!(status.total_vram_free_mb, expected_free_sum);
    assert_eq!(
        status.total_vram_total_mb,
        (TWENTY_PHONES as u64) * MOCK_VRAM_TOTAL_MB
    );

    // Deterministic config order + exact per-phone layer_range_info telemetry.
    for (idx, entry) in status.peers.iter().enumerate() {
        assert_eq!(entry.name, format!("phone-{idx:02}"));
        assert_eq!(entry.reachability, PeerReachability::Healthy);
        assert_eq!(entry.active_layer_weight_mb, Some(64));
        assert_eq!(entry.active_sessions, Some(idx % 3));
        assert_eq!(entry.max_sessions, Some(MOCK_MAX_SESSIONS));
        if idx < MOCK_PRIMARY_WORKERS {
            let s = idx * MOCK_LAYERS_PER_WORKER;
            assert_eq!(
                entry.served_layers.as_deref(),
                Some(&*format!("{s}..{}", s + 3))
            );
            assert!(!entry.is_standby);
        } else {
            assert!(entry.is_standby);
        }
    }
    let table = format_cluster_status_table(&status);
    assert!(table.contains("Covered Layers: 54"));
    assert!(table.contains("Standbys: 2"));
    assert!(table.contains("[sb]"));

    // Also verify `flm cluster plan --model qwen3-next-80b-a3b --from-peers` uses live probed VRAM + RTT!
    let mut from_peers_args = default_plan_args("qwen3-next-80b-a3b", "");
    from_peers_args.phones = None;
    from_peers_args.from_peers = true;
    from_peers_args.workdir = Some(workdir);
    let live_plan = execute_cluster_plan_command(&from_peers_args)?;
    assert_eq!(live_plan.plan.assignments.len(), TWENTY_PHONES);
    assert_eq!(live_plan.plan.num_layers, QWEN_NEXT_LAYERS);

    for handle in server_handles {
        handle.abort();
    }
    Ok(())
}
