// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Acceptance tests for `L191.A` (`ModelCatalogue` & `ModelCard` multi-file Strata pack SSOT):
//! (a) Complete Strata pack directory (`Q3_K` & `NVFP4`) -> `ModelStatus::Ready` (never misclassified as `model-skeleton` GGUF).
//! (b) Incomplete Strata pack missing `experts.bin` or having `experts.bin.part` -> NOT `Ready` (`ModelStatus::Failed`).
//! (c) Accurate recursive `disk_usage_bytes` across subdirectories (`scales/`, `tokenizer/`, `mtp/`) & structural `ModelCard`.
//! (d) Simulated Hub download + HTTP `206 Partial Content` `Range` `.part` resume + `prune_model` via `ModelCatalogue`.

use std::{
    collections::HashMap,
    error::Error,
    fmt::Write as _,
    net::SocketAddr,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use axum::{
    Router,
    extract::{Path as AxumPath, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    routing::get,
};
use flm_agent::{RosterModelResidency, capabilities::ModelCapabilities};
use flm_chat::{
    ModelCard, ModelMeasurements,
    catalogue::{
        ModelCatalogue, ModelStatus, ResidencyClass, download_model_to_dir_with_client,
        model_card_from_directory, verify_downloaded_model_complete,
    },
};
use flm_get::{
    CheckpointPackKind, DownloadCancel, HubClient, HubClientConfig, HubDownloadProgress,
    LfsPointer, RepoTreeEntry, StrataDownloadProfile, TreeEntryType, compute_git_blob_sha1_hex,
    compute_sha256_hex,
};

struct RawGgufTensor<'a> {
    name: &'a str,
    dims: &'a [u64],
    ggml_type: u32,
    bytes: Vec<u8>,
}

struct SkeletonBuildSpec<'a> {
    arch: &'a str,
    layers: u32,
    context_len: u32,
    n_embd: u32,
    n_experts: u32,
    n_experts_used: u32,
    expert_ff: u32,
}

fn build_gguf_v3_skeleton(
    spec: &SkeletonBuildSpec<'_>,
    tensors: &[RawGgufTensor<'_>],
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&7u64.to_le_bytes());

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_u32_kv = |buf: &mut Vec<u8>, key: &str, val: u32| {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };

    let arch = spec.arch;
    push_str(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut out, arch);

    push_u32_kv(&mut out, &format!("{arch}.block_count"), spec.layers);
    push_u32_kv(
        &mut out,
        &format!("{arch}.context_length"),
        spec.context_len,
    );
    push_u32_kv(&mut out, &format!("{arch}.embedding_length"), spec.n_embd);
    push_u32_kv(&mut out, &format!("{arch}.expert_count"), spec.n_experts);
    push_u32_kv(
        &mut out,
        &format!("{arch}.expert_used_count"),
        spec.n_experts_used,
    );
    push_u32_kv(
        &mut out,
        &format!("{arch}.expert_feed_forward_length"),
        spec.expert_ff,
    );

    let mut rel_off = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offsets.push(rel_off);
        push_str(&mut out, t.name);
        let ndims = u32::try_from(t.dims.len())?;
        out.extend_from_slice(&ndims.to_le_bytes());
        for &d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.to_le_bytes());
        out.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off = (rel_off + t.bytes.len()).next_multiple_of(32);
    }

    let data_start = out.len().next_multiple_of(32);
    out.resize(data_start + rel_off, 0u8);
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        if let Some(dst) = out.get_mut(data_start + off..data_start + off + t.bytes.len()) {
            dst.copy_from_slice(&t.bytes);
        }
    }
    Ok(out)
}

fn write_strata_pack_fixture(dir: &Path, is_nvfp4: bool) -> Result<u64, Box<dyn Error>> {
    std::fs::create_dir_all(dir.join("tokenizer"))?;
    std::fs::create_dir_all(dir.join("mtp"))?;
    if !is_nvfp4 {
        std::fs::create_dir_all(dir.join("scales"))?;
    }

    let skeleton = build_gguf_v3_skeleton(
        &SkeletonBuildSpec {
            arch: "qwen4exp",
            layers: 48,
            context_len: 262_144,
            n_embd: 256,
            n_experts: 64,
            n_experts_used: 8,
            expert_ff: 128,
        },
        &[
            RawGgufTensor {
                name: "token_embd.weight",
                dims: &[256, 1024],
                ggml_type: 8,
                bytes: vec![0x11; 8 * 34 * 1024],
            },
            RawGgufTensor {
                name: "output.weight",
                dims: &[256, 1024],
                ggml_type: 8,
                bytes: vec![0x22; 8 * 34 * 1024],
            },
        ],
    )?;
    let build_str = if is_nvfp4 { "NVFP4" } else { "Q3_K" };
    let (gu_t, dn_t) = if is_nvfp4 {
        (40u32, 40u32)
    } else {
        (11u32, 20u32)
    };
    let model_json = format!(
        r#"{{"architecture":"latent sparse MoE","layers":48,"experts":64,"experts_per_token":"8 routed + 1 shared","latent_dim":256,"context":262144,"build":"{build_str}","pack_format":"strata pack index v3"}}"#
    );
    let mut native_txt =
        format!("# strata native experts v6: {build_str} (expert_embd 256, expert_ff 128)\n");
    for l in 0..48u64 {
        let off = l * 64 * 512;
        writeln!(&mut native_txt, "{l} {gu_t} {dn_t} {off} 512")?;
    }

    let mut total_bytes = 0u64;
    let files_to_write: Vec<(&str, Vec<u8>)> = vec![
        ("model.json", model_json.into_bytes()),
        ("index.txt", b"# strata pack index v3\n".to_vec()),
        ("native_experts.txt", native_txt.into_bytes()),
        ("model-skeleton.gguf", skeleton),
        ("experts.bin", vec![0x5Au8; 16_384]),
        ("labels.bin", vec![0x01u8; 3_072]),
        ("latent_dense_q4.bin", vec![0x33u8; 4_608]),
        (
            "tokenizer/tokenizer.json",
            br#"{"version":"1.0","model":{"type":"BPE"}}"#.to_vec(),
        ),
        ("tokenizer/vocab.json", br#"{"hello":0,"world":1}"#.to_vec()),
        ("mtp/dense.bin", vec![0x77u8; 2_048]),
    ];
    for (rel, data) in files_to_write {
        std::fs::write(dir.join(rel), &data)?;
        total_bytes += data.len() as u64;
    }
    if !is_nvfp4 {
        for scale_rel in ["scales/l0.f32", "scales/l1.f32"] {
            let scale_data = vec![0u8; 1_024];
            std::fs::write(dir.join(scale_rel), &scale_data)?;
            total_bytes += scale_data.len() as u64;
        }
    }

    Ok(total_bytes)
}

#[tokio::test]
async fn test_catalogue_strata_ready_vs_incomplete_and_structural_model_card()
-> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir()?;
    let models_dir = tmp.path().join("models");
    std::fs::create_dir_all(&models_dir)?;

    let q3k_dir = models_dir.join("latent-pack-q3k");
    let expected_q3k_bytes = write_strata_pack_fixture(&q3k_dir, false)?;

    let nvfp4_dir = models_dir.join("latent-pack-nvfp4");
    let expected_nvfp4_bytes = write_strata_pack_fixture(&nvfp4_dir, true)?;

    let standalone_gguf_bytes = build_gguf_v3_skeleton(
        &SkeletonBuildSpec {
            arch: "llama",
            layers: 24,
            context_len: 16_384,
            n_embd: 512,
            n_experts: 0,
            n_experts_used: 0,
            expert_ff: 2048,
        },
        &[RawGgufTensor {
            name: "token_embd.weight",
            dims: &[512, 1024],
            ggml_type: 12,
            bytes: vec![0x44; 2 * 144 * 1024],
        }],
    )?;
    std::fs::write(
        models_dir.join("dense-chat-Q4_K_M.gguf"),
        &standalone_gguf_bytes,
    )?;

    let missing_exp_dir = models_dir.join("incomplete-missing-experts");
    let _b1 = write_strata_pack_fixture(&missing_exp_dir, false)?;
    std::fs::remove_file(missing_exp_dir.join("experts.bin"))?;

    let part_exp_dir = models_dir.join("incomplete-part-experts");
    let _b2 = write_strata_pack_fixture(&part_exp_dir, false)?;
    std::fs::write(part_exp_dir.join("experts.bin.part"), [0xAAu8; 512])?;

    let mut catalogue = ModelCatalogue::new(&models_dir);
    let scanned = catalogue.scan().await?;
    let ids: Vec<&str> = scanned.iter().map(|e| e.id.as_str()).collect();

    assert!(
        !ids.contains(&"model-skeleton"),
        "model-skeleton.gguf inside a Strata pack must NEVER be registered as a standalone GGUF model: {ids:?}"
    );

    assert_eq!(catalogue.get_status("latent-pack-q3k"), ModelStatus::Ready);
    assert_eq!(
        catalogue.get_status("latent-pack-nvfp4"),
        ModelStatus::Ready
    );
    assert_eq!(
        catalogue.get_status("dense-chat-Q4_K_M"),
        ModelStatus::Ready
    );
    assert!(verify_downloaded_model_complete(&q3k_dir).await.is_ok());
    assert!(verify_downloaded_model_complete(&nvfp4_dir).await.is_ok());

    let missing_entry = catalogue
        .get_model("incomplete-missing-experts")
        .ok_or("incomplete-missing-experts must be catalogued")?;
    assert_eq!(missing_entry.status, ModelStatus::Failed);
    assert!(!missing_entry.status.is_ready());
    let missing_msg = missing_entry
        .status_message
        .as_deref()
        .ok_or("missing diagnostic")?;
    assert!(
        missing_msg.contains("experts.bin"),
        "expected missing experts.bin diagnostic, got: {missing_msg}"
    );

    let part_entry = catalogue
        .get_model("incomplete-part-experts")
        .ok_or("incomplete-part-experts must be catalogued")?;
    assert_eq!(part_entry.status, ModelStatus::Failed);
    assert!(!part_entry.status.is_ready());
    let part_msg = part_entry
        .status_message
        .as_deref()
        .ok_or("missing part diagnostic")?;
    assert!(
        part_msg.contains("experts.bin.part"),
        "expected incomplete .part diagnostic, got: {part_msg}"
    );

    let q3k_entry = catalogue
        .get_model("latent-pack-q3k")
        .ok_or("missing q3k entry")?;
    assert_eq!(
        q3k_entry.disk_usage_bytes, expected_q3k_bytes,
        "disk_usage_bytes must sum all pack files including scales/, tokenizer/, and mtp/"
    );

    let q3k_card = ModelCard::from_entry(
        q3k_entry,
        RosterModelResidency::Unloaded,
        ModelMeasurements::Unmeasured,
        ModelCapabilities::local_default(flm_agent::TokenCount(0)),
    );
    assert_eq!(q3k_card.disk_bytes(), expected_q3k_bytes);
    assert_eq!(q3k_card.pack_kind(), Some(CheckpointPackKind::StrataPack));
    assert_eq!(
        q3k_card.skeleton_architecture().as_deref(),
        Some("qwen4exp")
    );
    let arch_label = q3k_card.architecture().ok_or("missing arch label")?;
    assert!(
        arch_label.contains("latent sparse MoE") && arch_label.contains("qwen4exp"),
        "unexpected architecture label: {arch_label}"
    );
    assert_eq!(q3k_card.geometry.layers, 48);
    assert_eq!(q3k_card.geometry.max_context, 262_144);
    assert_eq!(q3k_card.geometry.quantisation, "Q3_K");
    assert_eq!(q3k_card.geometry.residency_class, ResidencyClass::Streaming);
    assert!(q3k_card.geometry.params_total > q3k_card.geometry.params_active);
    assert!(q3k_card.geometry.params_total > 100_000_000);

    let via_entry = q3k_entry.to_model_card();
    let via_dir = model_card_from_directory(&q3k_dir)?;
    assert_eq!(via_entry.geometry, q3k_card.geometry);
    assert_eq!(via_dir.geometry, q3k_card.geometry);

    let nvfp4_card = model_card_from_directory(&nvfp4_dir)?;
    assert_eq!(nvfp4_card.disk_bytes(), expected_nvfp4_bytes);
    assert_eq!(nvfp4_card.geometry.quantisation, "NVFP4");
    assert_eq!(nvfp4_card.geometry.layers, 48);
    assert_eq!(nvfp4_card.geometry.max_context, 262_144);
    Ok(())
}

struct RangeResumeMockState {
    tree_json: Vec<u8>,
    files: HashMap<String, Vec<u8>>,
    range_206_hits: AtomicUsize,
}

async fn handle_strata_tree(
    State(st): State<Arc<RangeResumeMockState>>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut hdrs = HeaderMap::new();
    hdrs.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    (StatusCode::OK, hdrs, st.tree_json.clone())
}

fn insert_ascii_hdr(headers: &mut HeaderMap, name: header::HeaderName, value: &str) {
    match HeaderValue::from_str(value) {
        Ok(hv) => {
            headers.insert(name, hv);
        }
        Err(err) => {
            tracing::warn!(error = %err, "invalid header value in mock server");
        }
    }
}

async fn handle_strata_file(
    State(st): State<Arc<RangeResumeMockState>>,
    AxumPath((_owner, _repo, _rev, rel_path)): AxumPath<(String, String, String, String)>,
    headers: HeaderMap,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut resp_headers = HeaderMap::new();
    let Some(bytes) = st.files.get(&rel_path) else {
        return (StatusCode::NOT_FOUND, resp_headers, b"missing".to_vec());
    };
    resp_headers.insert(header::ETAG, HeaderValue::from_static("\"strata-etag-v1\""));
    if let Some(hdr_val) = headers.get(header::RANGE)
        && let Ok(range_str) = hdr_val.to_str()
        && let Some(spec) = range_str.strip_prefix("bytes=")
        && let Some((start_s, end_s)) = spec.split_once('-')
        && let Ok(start) = start_s.parse::<usize>()
        && start > 0
        && start < bytes.len()
    {
        st.range_206_hits.fetch_add(1, Ordering::SeqCst);
        let end_incl = if end_s.is_empty() {
            bytes.len() - 1
        } else {
            end_s
                .parse::<usize>()
                .unwrap_or(bytes.len() - 1)
                .min(bytes.len() - 1)
        };
        if let Some(slice) = bytes.get(start..=end_incl) {
            let cr = format!("bytes {start}-{end_incl}/{}", bytes.len());
            insert_ascii_hdr(&mut resp_headers, header::CONTENT_RANGE, &cr);
            insert_ascii_hdr(
                &mut resp_headers,
                header::CONTENT_LENGTH,
                &slice.len().to_string(),
            );
            return (StatusCode::PARTIAL_CONTENT, resp_headers, slice.to_vec());
        }
    }

    insert_ascii_hdr(
        &mut resp_headers,
        header::CONTENT_LENGTH,
        &bytes.len().to_string(),
    );
    (StatusCode::OK, resp_headers, bytes.clone())
}

#[tokio::test]
async fn test_catalogue_strata_hub_download_http_206_part_resume_and_prune()
-> Result<(), Box<dyn Error>> {
    let staging = tempfile::tempdir()?;
    let source_pack_dir = staging.path().join("source_pack");
    let expected_total_bytes = write_strata_pack_fixture(&source_pack_dir, false)?;

    let rel_paths = [
        "model.json",
        "index.txt",
        "native_experts.txt",
        "model-skeleton.gguf",
        "experts.bin",
        "labels.bin",
        "latent_dense_q4.bin",
        "tokenizer/tokenizer.json",
        "tokenizer/vocab.json",
        "mtp/dense.bin",
        "scales/l0.f32",
        "scales/l1.f32",
    ];
    let mut entries = Vec::new();
    let mut files = HashMap::new();
    for rel in rel_paths {
        let data = std::fs::read(source_pack_dir.join(rel))?;
        let is_lfs = Path::new(rel)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bin") || ext.eq_ignore_ascii_case("gguf"));
        let entry = if is_lfs {
            let sha = compute_sha256_hex(&data);
            let ptr = format!(
                "version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {}\n",
                data.len()
            );
            RepoTreeEntry {
                entry_type: TreeEntryType::File,
                oid: compute_git_blob_sha1_hex(ptr.as_bytes()),
                size: data.len() as u64,
                path: rel.to_owned(),
                lfs: Some(LfsPointer {
                    oid: sha,
                    size: data.len() as u64,
                    pointer_size: Some(ptr.len() as u64),
                }),
            }
        } else {
            RepoTreeEntry {
                entry_type: TreeEntryType::File,
                oid: compute_git_blob_sha1_hex(&data),
                size: data.len() as u64,
                path: rel.to_owned(),
                lfs: None,
            }
        };
        entries.push(entry);
        files.insert(rel.to_owned(), data);
    }

    let mock_state = Arc::new(RangeResumeMockState {
        tree_json: serde_json::to_vec(&entries)?,
        files: files.clone(),
        range_206_hits: AtomicUsize::new(0),
    });

    let app = Router::new()
        .route(
            "/api/models/{owner}/{repo}/tree/{rev}",
            get(handle_strata_tree),
        )
        .route(
            "/{owner}/{repo}/resolve/{rev}/{*rel_path}",
            get(handle_strata_file),
        )
        .with_state(Arc::clone(&mock_state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr: SocketAddr = listener.local_addr()?;
    let server_task = tokio::spawn(async move {
        if let Err(err) = axum::serve(listener, app).await {
            tracing::error!(error = %err, "mock server error");
        }
    });

    let workspace = tempfile::tempdir()?;
    let models_dir = workspace.path().join("models");
    let target_pack_dir = models_dir.join("streamed-strata-pack");
    std::fs::create_dir_all(&target_pack_dir)?;

    let full_experts = files.get("experts.bin").ok_or("missing experts.bin")?;
    let half_len = full_experts.len().div_euclid(2);
    let half_slice = full_experts.get(..half_len).ok_or("missing half_slice")?;
    std::fs::write(target_pack_dir.join("experts.bin.part"), half_slice)?;

    let mut catalogue = ModelCatalogue::new(&models_dir);
    let initial_scan = catalogue.scan().await?;
    assert_eq!(initial_scan.len(), 1);
    assert_eq!(
        catalogue.get_status("streamed-strata-pack"),
        ModelStatus::Failed
    );

    let client = HubClient::with_config(
        HubClientConfig::default()
            .with_endpoint(&format!("http://{addr}"))?
            .with_strata_profile(StrataDownloadProfile::Full),
    );
    let mut saw_resuming = false;
    let downloaded_entry = download_model_to_dir_with_client(
        &client,
        &models_dir,
        "synth-org/streamed-strata-pack",
        DownloadCancel::never(),
        |evt| {
            if let HubDownloadProgress::Resuming {
                current_file,
                resumed_file_bytes,
                ..
            } = evt
                && current_file == "experts.bin"
                && resumed_file_bytes == half_len as u64
            {
                saw_resuming = true;
            }
        },
    )
    .await?;

    assert!(
        saw_resuming,
        "must emit Resuming progress event for experts.bin.part"
    );
    assert!(
        mock_state.range_206_hits.load(Ordering::SeqCst) >= 1,
        "server must serve HTTP 206 Partial Content for resumed experts.bin.part"
    );
    assert_eq!(downloaded_entry.status, ModelStatus::Ready);
    assert!(!target_pack_dir.join("experts.bin.part").exists());
    assert!(
        downloaded_entry.disk_usage_bytes >= expected_total_bytes,
        "disk_usage_bytes ({}) must include all pack files ({expected_total_bytes}) + .flm_verified.json",
        downloaded_entry.disk_usage_bytes
    );

    let rescanned = catalogue.scan().await?;
    assert_eq!(rescanned.len(), 1);
    assert_eq!(
        catalogue.get_status("streamed-strata-pack"),
        ModelStatus::Ready
    );

    let pruned = catalogue
        .prune_model("synth-org/streamed-strata-pack")
        .await?
        .ok_or("expected pruned ModelEntry")?;
    assert_eq!(pruned.id, "streamed-strata-pack");
    assert!(
        !target_pack_dir.exists(),
        "prune_model must remove the Strata pack directory from disk"
    );
    assert_eq!(
        catalogue.get_status("streamed-strata-pack"),
        ModelStatus::Failed
    );
    let after_prune = catalogue.scan().await?;
    assert_eq!(after_prune.len(), 0);

    server_task.abort();
    Ok(())
}

#[tokio::test]
async fn test_live_workspace_strata_packs_catalogued_ready_with_model_card()
-> Result<(), Box<dyn Error>> {
    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    if !models_dir.is_dir() {
        return Ok(());
    }
    let mut installed_strata_slugs = Vec::new();
    for entry in std::fs::read_dir(&models_dir)?.flatten() {
        let path = entry.path();
        if path.is_dir()
            && flm_get::is_strata_pack_dir(&path)
            && flm_get::inspect_local_strata_pack(&path).is_some_and(|s| s.is_complete())
            && let Some(slug) = path.file_name().and_then(|s| s.to_str())
        {
            installed_strata_slugs.push(slug.to_owned());
        }
    }
    if installed_strata_slugs.is_empty() {
        return Ok(());
    }

    let mut catalogue = ModelCatalogue::new(&models_dir);
    let _scanned = catalogue.scan().await?;

    for slug in installed_strata_slugs {
        let entry = catalogue
            .get_model(&slug)
            .ok_or_else(|| format!("missing {slug} in ModelCatalogue"))?;
        assert_eq!(entry.status, ModelStatus::Ready, "{slug} must be Ready");
        assert!(
            entry.disk_usage_bytes > 80_000_000_000,
            "{slug} disk_usage_bytes ({}) must sum entire Strata pack",
            entry.disk_usage_bytes
        );
        let card = entry.to_model_card();
        assert_eq!(card.pack_kind(), Some(CheckpointPackKind::StrataPack));
        assert_eq!(card.skeleton_architecture().as_deref(), Some("qwen4exp"));
        assert_eq!(card.geometry.layers, 48);
        assert_eq!(card.geometry.max_context, 262_144);
        assert_eq!(card.geometry.quantisation, "Q3_K");
        assert_eq!(card.geometry.residency_class, ResidencyClass::Streaming);
        assert!(card.geometry.params_total >= 115_000_000_000);
        assert!(
            card.geometry.params_active >= 5_500_000_000
                && card.geometry.params_active < card.geometry.params_total
        );
    }
    Ok(())
}
