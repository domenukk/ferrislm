// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Acceptance tests for `L191.A`:
//! 1. 100% structural `CheckpointPackKind` classification (`SafeTensors`, `Gguf`, `StrataPack`)
//!    across remote `RepoTreeEntry` trees and local filesystem directories with zero hardcoded model names.
//! 2. Host-RAM-aware `StrataDownloadProfile::Auto` selection (`<= 24 GiB` -> `MobileLowRam`, `> 24 GiB` -> `Full`).
//! 3. Content-addressed HF LFS SHA-256 (`oid`) cross-directory hardlink deduplication (`0` HTTP GETs
//!    for shared LFS blobs, `st_nlink >= 2`, while mismatched SHA-256 or `.part` files are never reused).

use std::{
    collections::HashMap,
    error::Error,
    net::SocketAddr,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    Router,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    routing::get,
};
use flm_get::{
    CheckpointPackKind, DownloadCancel, HubClient, HubClientConfig, HubSource, LfsPointer,
    RepoTreeEntry, STRATA_AUTO_LOW_RAM_THRESHOLD_BYTES, StrataDownloadProfile, TreeEntryType,
    VerifiedManifest, candidate_folder_names, classify_local_checkpoint_kind,
    classify_repo_checkpoint_kind, compute_git_blob_sha1_hex, compute_sha256_hex,
    filter_strata_repo_files_for_ram, hub::is_gguf_only_repo_tree, inspect_local_strata_pack,
    is_strata_pack_dir, resolve_short_alias,
};

const GIB: u64 = 1024 * 1024 * 1024;

fn insert_ascii_header(headers: &mut HeaderMap, name: header::HeaderName, value: &str) {
    match HeaderValue::from_str(value) {
        Ok(hv) => {
            headers.insert(name, hv);
        }
        Err(err) => {
            tracing::warn!(error = %err, "invalid header value in mock HF server");
        }
    }
}

fn make_git_entry(path: &str, bytes: &[u8]) -> RepoTreeEntry {
    RepoTreeEntry {
        entry_type: TreeEntryType::File,
        oid: compute_git_blob_sha1_hex(bytes),
        size: bytes.len() as u64,
        path: path.to_owned(),
        lfs: None,
    }
}

fn make_lfs_entry(path: &str, bytes: &[u8]) -> RepoTreeEntry {
    let sha256 = compute_sha256_hex(bytes);
    let pointer_text = format!(
        "version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {}\n",
        bytes.len()
    );
    RepoTreeEntry {
        entry_type: TreeEntryType::File,
        oid: compute_git_blob_sha1_hex(pointer_text.as_bytes()),
        size: bytes.len() as u64,
        path: path.to_owned(),
        lfs: Some(LfsPointer {
            oid: sha256,
            size: bytes.len() as u64,
            pointer_size: Some(pointer_text.len() as u64),
        }),
    }
}

fn build_mini_gguf_v3(arch: &str, layers: u32, context_len: u32) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&3u64.to_le_bytes());

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };

    push_str(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut out, arch);

    push_str(&mut out, &format!("{arch}.block_count"));
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&layers.to_le_bytes());

    push_str(&mut out, &format!("{arch}.context_length"));
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&context_len.to_le_bytes());

    push_str(&mut out, "token_embd.weight");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&16u64.to_le_bytes());
    out.extend_from_slice(&32u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());

    let padded = out.len().next_multiple_of(32);
    out.resize(padded + 16 * 32 * 4, 0u8);
    out
}

#[test]
fn test_structural_checkpoint_pack_kind_remote_and_local_zero_codenames()
-> Result<(), Box<dyn Error>> {
    assert_eq!(resolve_short_alias("145b"), None);
    assert_eq!(resolve_short_alias("120b"), None);
    assert_eq!(resolve_short_alias("145b-nvfp4"), None);
    assert_eq!(resolve_short_alias("120b-nvfp4"), None);

    let generic_cands = candidate_folder_names("SynthOrg/Latent-MoE-99B-q3k");
    assert!(
        generic_cands.contains(&"latent-moe-99b".to_owned()),
        "generic quant suffix stripping must derive base folder name without hardcoded model names: {generic_cands:?}"
    );

    let skeleton = build_mini_gguf_v3("qwen4exp", 48, 262_144);
    let strata_tree = vec![
        make_git_entry("index.txt", b"# strata pack index v3\n"),
        make_git_entry(
            "native_experts.txt",
            b"# strata native experts v6: Q3_K (expert_embd 1280, expert_ff 640)\n0 11 20 0 1024\n",
        ),
        make_lfs_entry("model-skeleton.gguf", &skeleton),
        make_lfs_entry("experts.bin", &[0xAB; 4096]),
        make_lfs_entry("ple-fp8.gguf", &[0xCD; 2048]),
    ];
    assert_eq!(
        classify_repo_checkpoint_kind(&strata_tree),
        Some(CheckpointPackKind::StrataPack)
    );
    assert!(
        !is_gguf_only_repo_tree(&strata_tree),
        "StrataPack repository containing model-skeleton.gguf must NEVER be classified as GGUF-only"
    );

    let safetensors_tree = vec![
        make_git_entry("config.json", br#"{"model_type":"llama"}"#),
        make_lfs_entry("model.safetensors", &[0x11; 1024]),
    ];
    assert_eq!(
        classify_repo_checkpoint_kind(&safetensors_tree),
        Some(CheckpointPackKind::SafeTensors)
    );
    assert!(!is_gguf_only_repo_tree(&safetensors_tree));

    let gguf_tree = vec![
        make_git_entry("README.md", b"# Arbitrary GGUF repo\n"),
        make_lfs_entry("arbitrary-checkpoint-Q4_K_M.gguf", &skeleton),
        make_lfs_entry("mmproj-model-f16.gguf", &[0x22; 512]),
    ];
    assert_eq!(
        classify_repo_checkpoint_kind(&gguf_tree),
        Some(CheckpointPackKind::Gguf)
    );
    assert!(is_gguf_only_repo_tree(&gguf_tree));

    let mmproj_only_tree = vec![make_lfs_entry("mmproj-f16.gguf", &[0x33; 512])];
    assert_eq!(classify_repo_checkpoint_kind(&mmproj_only_tree), None);

    let tmp = tempfile::tempdir()?;
    let strata_dir = tmp.path().join("arbitrary-strata-pack");
    std::fs::create_dir_all(strata_dir.join("scales"))?;
    std::fs::create_dir_all(strata_dir.join("tokenizer"))?;
    std::fs::write(strata_dir.join("index.txt"), b"# strata pack index v3\n")?;
    std::fs::write(
        strata_dir.join("native_experts.txt"),
        b"# strata native experts v6: Q3_K (expert_embd 1280, expert_ff 640)\n0 11 20 0 1024\n",
    )?;
    std::fs::write(strata_dir.join("model-skeleton.gguf"), &skeleton)?;
    std::fs::write(strata_dir.join("experts.bin"), [0x55u8; 1024])?;
    std::fs::write(strata_dir.join("labels.bin"), [0u8; 64])?;
    std::fs::write(strata_dir.join("latent_dense_q4.bin"), [0x77u8; 576])?;
    std::fs::write(strata_dir.join("scales").join("l0.f32"), [0u8; 64])?;
    std::fs::write(
        strata_dir.join("tokenizer").join("tokenizer.json"),
        br#"{"version":"1.0"}"#,
    )?;

    assert_eq!(
        classify_local_checkpoint_kind(&strata_dir),
        Some(CheckpointPackKind::StrataPack)
    );
    let summary = inspect_local_strata_pack(&strata_dir).ok_or("missing strata summary")?;
    assert!(
        summary.is_complete(),
        "missing: {:?}",
        summary.missing_required
    );
    assert_eq!(summary.skeleton_architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(summary.layers, Some(48));
    assert_eq!(summary.max_context, Some(262_144));

    let incomplete_strata = tmp.path().join("incomplete-strata");
    std::fs::create_dir_all(&incomplete_strata)?;
    std::fs::write(incomplete_strata.join("model-skeleton.gguf"), &skeleton)?;
    std::fs::write(
        incomplete_strata.join("native_experts.txt"),
        b"# strata native experts v6\n",
    )?;
    assert!(is_strata_pack_dir(&incomplete_strata));
    assert_eq!(
        classify_local_checkpoint_kind(&incomplete_strata),
        None,
        "incomplete Strata directory must never fall through to Gguf"
    );

    let st_dir = tmp.path().join("st-model");
    std::fs::create_dir_all(&st_dir)?;
    std::fs::write(st_dir.join("config.json"), br#"{"model_type":"qwen2"}"#)?;
    std::fs::write(st_dir.join("model.safetensors"), [1u8; 64])?;
    assert_eq!(
        classify_local_checkpoint_kind(&st_dir),
        Some(CheckpointPackKind::SafeTensors)
    );

    let gguf_file = tmp.path().join("standalone-model-Q4_K_M.gguf");
    std::fs::write(&gguf_file, &skeleton)?;
    assert_eq!(
        classify_local_checkpoint_kind(&gguf_file),
        Some(CheckpointPackKind::Gguf)
    );
    Ok(())
}

#[test]
fn test_strata_download_profile_auto_selects_mobile_low_ram_from_host_budget() {
    assert_eq!(
        HubClientConfig::default().strata_profile,
        StrataDownloadProfile::Auto,
        "HubClientConfig::default() must auto-select StrataDownloadProfile from host memory budget"
    );
    assert_eq!(STRATA_AUTO_LOW_RAM_THRESHOLD_BYTES, 24 * GIB);

    for low_ram_gib in [8u64, 12, 16, 24] {
        assert_eq!(
            StrataDownloadProfile::Auto.resolve_for_total_ram_bytes(Some(low_ram_gib * GIB)),
            StrataDownloadProfile::MobileLowRam,
            "host with {low_ram_gib} GiB RAM must auto-select MobileLowRam"
        );
    }
    for high_ram_gib in [25u64, 32, 64, 128] {
        assert_eq!(
            StrataDownloadProfile::Auto.resolve_for_total_ram_bytes(Some(high_ram_gib * GIB)),
            StrataDownloadProfile::Full,
            "host with {high_ram_gib} GiB RAM must auto-select Full"
        );
    }

    let skeleton = build_mini_gguf_v3("qwen4exp", 4, 8192);
    let tree = vec![
        make_git_entry("model.json", br#"{"pack_format":"strata pack index v3"}"#),
        make_git_entry("index.txt", b"# strata pack index v3\n"),
        make_git_entry("native_experts.txt", b"# strata native experts v6\n"),
        make_lfs_entry("model-skeleton.gguf", &skeleton),
        make_lfs_entry("experts.bin", &[1u8; 512]),
        make_lfs_entry("labels.bin", &[2u8; 64]),
        make_lfs_entry("latent_dense_q4.bin", &[3u8; 256]),
        make_lfs_entry("latent_dense_q8.bin", &[4u8; 512]),
        make_lfs_entry("dense.bin", &[5u8; 512]),
        make_lfs_entry("ple-fp8.gguf", &[6u8; 512]),
        make_git_entry("scales/l0.f32", &[7u8; 32]),
        make_git_entry("tokenizer/tokenizer.json", br#"{"version":"1.0"}"#),
        make_lfs_entry("mtp/dense.bin", &[8u8; 128]),
        make_lfs_entry("mmproj-BF16.gguf", &[9u8; 256]),
        make_lfs_entry("profile.bin", &[10u8; 64]),
    ];

    let filtered_12gb =
        filter_strata_repo_files_for_ram(tree.clone(), StrataDownloadProfile::Auto, Some(12 * GIB));
    let paths_12gb: Vec<&str> = filtered_12gb.iter().map(|e| e.path.as_str()).collect();
    assert!(paths_12gb.contains(&"latent_dense_q4.bin"));
    assert!(paths_12gb.contains(&"ple-fp8.gguf"));
    assert!(!paths_12gb.contains(&"latent_dense_q8.bin"));
    assert!(!paths_12gb.contains(&"dense.bin"));
    assert!(!paths_12gb.contains(&"mtp/dense.bin"));
    assert!(!paths_12gb.contains(&"mmproj-BF16.gguf"));
    assert!(!paths_12gb.contains(&"profile.bin"));

    let filtered_64gb =
        filter_strata_repo_files_for_ram(tree, StrataDownloadProfile::Auto, Some(64 * GIB));
    let paths_64gb: Vec<&str> = filtered_64gb.iter().map(|e| e.path.as_str()).collect();
    assert!(paths_64gb.contains(&"latent_dense_q8.bin"));
    assert!(paths_64gb.contains(&"dense.bin"));
    assert!(paths_64gb.contains(&"mtp/dense.bin"));
    assert!(paths_64gb.contains(&"mmproj-BF16.gguf"));
}

struct MockHfRepo {
    tree_json: Vec<u8>,
    files: HashMap<String, Vec<u8>>,
}

struct MockHfServerState {
    repos: HashMap<String, MockHfRepo>,
    file_get_counts: Mutex<HashMap<String, Arc<AtomicUsize>>>,
}

impl MockHfServerState {
    fn record_get(&self, key: &str) {
        let mut guard = self
            .file_get_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let counter = Arc::clone(
            guard
                .entry(key.to_owned())
                .or_insert_with(|| Arc::new(AtomicUsize::new(0))),
        );
        drop(guard);
        counter.fetch_add(1, Ordering::SeqCst);
    }

    fn get_count(&self, key: &str) -> usize {
        let guard = self
            .file_get_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.get(key).map_or(0, |c| c.load(Ordering::SeqCst))
    }

    fn reset_counts(&self) {
        let mut guard = self
            .file_get_counts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.clear();
    }
}

async fn handle_tree_api(
    State(state): State<Arc<MockHfServerState>>,
    AxumPath((owner, repo, _rev)): AxumPath<(String, String, String)>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let key = format!("{owner}/{repo}");
    let mut hdrs = HeaderMap::new();
    match state.repos.get(&key) {
        Some(r) => {
            hdrs.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            );
            (StatusCode::OK, hdrs, r.tree_json.clone())
        }
        None => (StatusCode::NOT_FOUND, hdrs, b"repo not found".to_vec()),
    }
}

async fn handle_resolve_file(
    State(state): State<Arc<MockHfServerState>>,
    AxumPath((owner, repo, _rev, rel_path)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let repo_key = format!("{owner}/{repo}");
    let metric_key = format!("{repo_key}:{rel_path}");
    state.record_get(&metric_key);

    let mut resp_headers = HeaderMap::new();
    let Some(r) = state.repos.get(&repo_key) else {
        return (
            StatusCode::NOT_FOUND,
            resp_headers,
            b"repo not found".to_vec(),
        );
    };
    let Some(full_bytes) = r.files.get(&rel_path) else {
        return (
            StatusCode::NOT_FOUND,
            resp_headers,
            b"file not found".to_vec(),
        );
    };

    if let Some(hdr_val) = headers.get(header::RANGE)
        && let Ok(range_hdr) = hdr_val.to_str()
        && let Some(spec) = range_hdr.strip_prefix("bytes=")
        && let Some((start_s, end_s)) = spec.split_once('-')
        && let Ok(start) = start_s.parse::<usize>()
        && start < full_bytes.len()
    {
        let end_incl = if end_s.is_empty() {
            full_bytes.len() - 1
        } else {
            end_s
                .parse::<usize>()
                .unwrap_or(full_bytes.len() - 1)
                .min(full_bytes.len() - 1)
        };
        if let Some(slice) = full_bytes.get(start..=end_incl) {
            let cr = format!("bytes {start}-{end_incl}/{}", full_bytes.len());
            insert_ascii_header(&mut resp_headers, header::CONTENT_RANGE, &cr);
            insert_ascii_header(
                &mut resp_headers,
                header::CONTENT_LENGTH,
                &slice.len().to_string(),
            );
            return (StatusCode::PARTIAL_CONTENT, resp_headers, slice.to_vec());
        }
    }

    insert_ascii_header(
        &mut resp_headers,
        header::CONTENT_LENGTH,
        &full_bytes.len().to_string(),
    );
    (StatusCode::OK, resp_headers, full_bytes.clone())
}

async fn spawn_mock_hf_server(
    state: Arc<MockHfServerState>,
) -> Result<(SocketAddr, tokio::task::JoinHandle<()>), Box<dyn Error>> {
    let app = Router::new()
        .route(
            "/api/models/{owner}/{repo}/tree/{rev}",
            get(handle_tree_api),
        )
        .route(
            "/{owner}/{repo}/resolve/{rev}/{*rel_path}",
            get(handle_resolve_file),
        )
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!(error = %err, "mock HF server stopped");
        }
    });
    Ok((addr, task))
}

fn build_strata_mock_repo(
    shared_skeleton: &[u8],
    shared_ple: &[u8],
    unique_experts: &[u8],
) -> Result<MockHfRepo, Box<dyn Error>> {
    let index_bytes = b"# strata pack index v3\n".to_vec();
    let native_bytes =
        b"# strata native experts v6: Q3_K (expert_embd 256, expert_ff 64)\n0 11 20 0 1024\n"
            .to_vec();
    let labels_bytes = vec![0u8; 64];
    let q4_bytes = vec![0x3Cu8; 576];
    let scale_bytes = vec![0u8; 32];
    let tok_bytes = br#"{"version":"1.0"}"#.to_vec();

    let entries = vec![
        make_git_entry("index.txt", &index_bytes),
        make_git_entry("native_experts.txt", &native_bytes),
        make_lfs_entry("model-skeleton.gguf", shared_skeleton),
        make_lfs_entry("experts.bin", unique_experts),
        make_lfs_entry("labels.bin", &labels_bytes),
        make_lfs_entry("latent_dense_q4.bin", &q4_bytes),
        make_lfs_entry("ple-fp8.gguf", shared_ple),
        make_git_entry("scales/l0.f32", &scale_bytes),
        make_git_entry("tokenizer/tokenizer.json", &tok_bytes),
    ];
    let tree_json = serde_json::to_vec(&entries)?;

    let mut files = HashMap::new();
    files.insert("index.txt".to_owned(), index_bytes);
    files.insert("native_experts.txt".to_owned(), native_bytes);
    files.insert("model-skeleton.gguf".to_owned(), shared_skeleton.to_vec());
    files.insert("experts.bin".to_owned(), unique_experts.to_vec());
    files.insert("labels.bin".to_owned(), labels_bytes);
    files.insert("latent_dense_q4.bin".to_owned(), q4_bytes);
    files.insert("ple-fp8.gguf".to_owned(), shared_ple.to_vec());
    files.insert("scales/l0.f32".to_owned(), scale_bytes);
    files.insert("tokenizer/tokenizer.json".to_owned(), tok_bytes);

    Ok(MockHfRepo { tree_json, files })
}

#[tokio::test]
async fn test_lfs_sha256_cross_directory_hardlink_dedup_zero_http_gets_and_rejects_corrupt_or_part()
-> Result<(), Box<dyn Error>> {
    let shared_skeleton = build_mini_gguf_v3("qwen4exp", 4, 32_768);
    let mut shared_ple = Vec::with_capacity(65_536);
    for i in 0..65_536u32 {
        shared_ple.push(u8::try_from(i.wrapping_mul(31) & 0xFF)?);
    }
    let experts_alpha = vec![0xA1u8; 16_384];
    let experts_beta = vec![0xB2u8; 16_384];

    let corrupt_target_good = vec![0x7Eu8; 8_192];
    let part_target_good = vec![0x9Du8; 8_192];
    let gamma_entries = vec![
        make_git_entry("config.json", br#"{"model_type":"llama"}"#),
        make_lfs_entry("shared_corrupt.bin", &corrupt_target_good),
        make_lfs_entry("partial_blob.bin", &part_target_good),
    ];
    let mut gamma_files = HashMap::new();
    gamma_files.insert(
        "config.json".to_owned(),
        br#"{"model_type":"llama"}"#.to_vec(),
    );
    gamma_files.insert("shared_corrupt.bin".to_owned(), corrupt_target_good.clone());
    gamma_files.insert("partial_blob.bin".to_owned(), part_target_good.clone());

    let mut repos = HashMap::new();
    repos.insert(
        "org/pack-alpha".to_owned(),
        build_strata_mock_repo(&shared_skeleton, &shared_ple, &experts_alpha)?,
    );
    repos.insert(
        "org/pack-beta".to_owned(),
        build_strata_mock_repo(&shared_skeleton, &shared_ple, &experts_beta)?,
    );
    repos.insert(
        "org/pack-gamma".to_owned(),
        MockHfRepo {
            tree_json: serde_json::to_vec(&gamma_entries)?,
            files: gamma_files,
        },
    );

    let state = Arc::new(MockHfServerState {
        repos,
        file_get_counts: Mutex::new(HashMap::new()),
    });
    let (addr, server_task) = spawn_mock_hf_server(Arc::clone(&state)).await?;

    let tmp = tempfile::tempdir()?;
    let models_root = tmp.path().join("models");
    std::fs::create_dir_all(&models_root)?;

    let config = HubClientConfig::default()
        .with_endpoint(&format!("http://{addr}"))?
        .with_strata_profile(StrataDownloadProfile::CoreText);
    let client = HubClient::with_config(config);

    let src_alpha = HubSource::parse("org/pack-alpha")?;
    let (alpha_dir, _) = client
        .download_model_with_quant_cancel(
            &src_alpha,
            None,
            &models_root,
            Some("pack-alpha"),
            DownloadCancel::never(),
            |_prog| {},
        )
        .await?;
    assert_eq!(state.get_count("org/pack-alpha:ple-fp8.gguf"), 1);
    assert_eq!(state.get_count("org/pack-alpha:model-skeleton.gguf"), 1);
    assert_eq!(state.get_count("org/pack-alpha:experts.bin"), 1);
    assert_eq!(std::fs::read(alpha_dir.join("ple-fp8.gguf"))?, shared_ple);

    state.reset_counts();
    let src_beta = HubSource::parse("org/pack-beta")?;
    let mut beta_ready_seen = false;
    let (beta_dir, _) = client
        .download_model_with_quant_cancel(
            &src_beta,
            None,
            &models_root,
            Some("pack-beta"),
            DownloadCancel::never(),
            |prog| {
                if matches!(prog, flm_get::HubDownloadProgress::Ready { .. }) {
                    beta_ready_seen = true;
                }
            },
        )
        .await?;
    assert!(beta_ready_seen, "Ready progress event must be emitted");

    assert_eq!(
        state.get_count("org/pack-beta:ple-fp8.gguf"),
        0,
        "shared LFS blob ple-fp8.gguf MUST achieve 0 HTTP GET requests"
    );
    assert_eq!(
        state.get_count("org/pack-beta:model-skeleton.gguf"),
        0,
        "shared LFS blob model-skeleton.gguf MUST achieve 0 HTTP GET requests"
    );
    assert_eq!(
        state.get_count("org/pack-beta:experts.bin"),
        1,
        "distinct LFS blob experts.bin must still be downloaded over HTTP"
    );

    assert_eq!(std::fs::read(beta_dir.join("ple-fp8.gguf"))?, shared_ple);
    assert_eq!(std::fs::read(beta_dir.join("experts.bin"))?, experts_beta);

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        let alpha_ple_meta = std::fs::metadata(alpha_dir.join("ple-fp8.gguf"))?;
        let beta_ple_meta = std::fs::metadata(beta_dir.join("ple-fp8.gguf"))?;
        assert_eq!(
            alpha_ple_meta.ino(),
            beta_ple_meta.ino(),
            "deduplicated ple-fp8.gguf must share the same inode via hard_link"
        );
        assert!(beta_ple_meta.nlink() >= 2);
    }

    let bad_sib = models_root.join("corrupted-sibling");
    std::fs::create_dir_all(&bad_sib)?;
    let mut corrupted_bytes = corrupt_target_good.clone();
    if let Some(byte) = corrupted_bytes.get_mut(123) {
        *byte ^= 0xFF;
    }
    std::fs::write(bad_sib.join("shared_corrupt.bin"), &corrupted_bytes)?;
    let mut forged_manifest = VerifiedManifest::new();
    forged_manifest.add_verified_file(
        "shared_corrupt.bin",
        corrupt_target_good.len() as u64,
        compute_sha256_hex(&corrupt_target_good),
    );
    std::fs::write(
        bad_sib.join(VerifiedManifest::FILE_NAME),
        forged_manifest.to_json_bytes()?,
    )?;
    std::fs::write(bad_sib.join("partial_blob.bin.part"), &part_target_good)?;

    state.reset_counts();
    let src_gamma = HubSource::parse("org/pack-gamma")?;
    let (gamma_dir, _) = client
        .download_model_with_quant_cancel(
            &src_gamma,
            None,
            &models_root,
            Some("pack-gamma"),
            DownloadCancel::never(),
            |_prog| {},
        )
        .await?;

    assert_eq!(
        state.get_count("org/pack-gamma:shared_corrupt.bin"),
        1,
        "corrupted sibling file with mismatched SHA-256 must NEVER be reused"
    );
    assert_eq!(
        state.get_count("org/pack-gamma:partial_blob.bin"),
        1,
        "incomplete .part sibling file must NEVER be reused"
    );
    assert_eq!(
        std::fs::read(gamma_dir.join("shared_corrupt.bin"))?,
        corrupt_target_good
    );
    assert_eq!(
        std::fs::read(bad_sib.join("shared_corrupt.bin"))?,
        corrupted_bytes,
        "dedup scanner must never mutate or delete files inside sibling directories"
    );
    assert!(Path::new(&gamma_dir).join("partial_blob.bin").is_file());

    server_task.abort();
    Ok(())
}

#[tokio::test]
async fn live_pull_strata_pack_with_lfs_dedup() -> Result<(), Box<dyn Error>> {
    let repo_str = match std::env::var("FLM_PULL_STRATA_REPO") {
        Ok(val) if !val.trim().is_empty() => val,
        _ => return Ok(()),
    };
    let folder_name = match std::env::var("FLM_PULL_STRATA_FOLDER") {
        Ok(val) if !val.trim().is_empty() => Some(val),
        _ => None,
    };

    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let config = HubClientConfig::default().with_strata_profile(StrataDownloadProfile::CoreText);
    let client = HubClient::with_config(config);
    let source = HubSource::parse(&repo_str)?;

    let mut last_log = std::time::Instant::now();
    let (pulled_dir, selected_gguf) = client
        .download_model_with_quant_cancel(
            &source,
            None,
            &models_dir,
            folder_name.as_deref(),
            DownloadCancel::never(),
            |prog| match prog {
                flm_get::HubDownloadProgress::FetchingManifest { repo } => {
                    println!("[L191.A] Fetching manifest for {repo}...");
                }
                flm_get::HubDownloadProgress::Verifying {
                    current_file,
                    bytes_done,
                    bytes_total,
                } => {
                    if last_log.elapsed() >= std::time::Duration::from_secs(2)
                        || bytes_done == bytes_total
                    {
                        println!(
                            "[L191.A] Verifying {current_file}: {} / {} MiB",
                            bytes_done.div_euclid(1024 * 1024),
                            bytes_total.div_euclid(1024 * 1024)
                        );
                        last_log = std::time::Instant::now();
                    }
                }
                flm_get::HubDownloadProgress::Downloading {
                    current_file,
                    file_index,
                    total_files,
                    done_bytes,
                    total_bytes,
                    bytes_per_s,
                    ..
                } => {
                    if last_log.elapsed() >= std::time::Duration::from_secs(2)
                        || done_bytes == total_bytes
                    {
                        println!(
                            "[L191.A] [{file_index}/{total_files}] {current_file}: {} / {} MiB ({:.1} MB/s)",
                            done_bytes.div_euclid(1024 * 1024),
                            total_bytes.div_euclid(1024 * 1024),
                            bytes_per_s / 1_000_000.0
                        );
                        last_log = std::time::Instant::now();
                    }
                }
                flm_get::HubDownloadProgress::Ready {
                    path,
                    bytes_on_disk,
                    files_count,
                } => {
                    println!(
                        "[L191.A] Ready: {} ({files_count} files, {} bytes)",
                        path.display(),
                        bytes_on_disk
                    );
                }
                _ => {}
            },
        )
        .await?;

    assert!(selected_gguf.is_none());
    assert_eq!(
        classify_local_checkpoint_kind(&pulled_dir),
        Some(CheckpointPackKind::StrataPack)
    );
    let summary = inspect_local_strata_pack(&pulled_dir).ok_or("missing strata summary")?;
    assert!(
        summary.is_complete(),
        "pulled Strata pack must be complete, missing: {:?}",
        summary.missing_required
    );

    for req_rel in [
        "ple-fp8.gguf",
        "model-skeleton.gguf",
        "experts.bin",
        "latent_dense_q4.bin",
        "latent_dense_q8.bin",
        "dense.bin",
        "labels.bin",
        "index.txt",
        "native_experts.txt",
        "model.json",
    ] {
        let meta = std::fs::metadata(pulled_dir.join(req_rel))?;
        assert!(meta.is_file() && meta.len() > 0, "missing {req_rel}");
    }
    assert!(pulled_dir.join("tokenizer").is_dir());

    Ok(())
}
