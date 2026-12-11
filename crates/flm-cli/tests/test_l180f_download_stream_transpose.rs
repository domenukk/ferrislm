// verification-level: V5
//! End-to-end CLI integration test for `flm download --stream-transpose` (`L180.F` Group 3):
//! Spawns a local in-process HTTP `Range` fixture server serving a synthetic `SEPARATE` MoE
//! `.safetensors` checkpoint (`config.json` + `model.safetensors`), executes the real `flm`
//! CLI binary under BOTH:
//! 1. `flm download testorg/moe-cli-test --mirror <url> --models-dir <dir> --stream-transpose`
//! 2. `flm download <url>/testorg/moe-cli-test/resolve/main/model.safetensors --models-dir <dir2> --folder direct-url --stream-transpose`
//!
//! Verifies both outputs are 16 KiB-aligned `EXPERT_BUNDLE_PACKED` files readable via
//! [`flm_safetensors::PackedBundleDirectReader`] and byte-identical to `repack_safetensors_in_place`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Duration,
};

use flm_common::DType;
use flm_get::compute_sha256_hex;
use flm_safetensors::{
    COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT, PackedBundleDirectReader,
    repack_safetensors_in_place,
};
use tempfile::tempdir;

type TestResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

const NUM_LAYERS: usize = 2;
const NUM_EXPERTS: usize = 4;
const COMP_SLICE_BYTES: [usize; 9] = [
    16_384, 2_048, 2_048, 16_384, 2_048, 2_048, 16_384, 4_096, 4_096,
];
const BUNDLE_BYTES_PER_EXPERT: usize = 65_536;
const CONFIG_JSON_BYTES: &[u8] = br#"{"model_type":"qwen3_moe","hidden_size":64}"#;

fn build_synthetic_separate_moe_safetensors(seed_tag: u64) -> Vec<u8> {
    let mut root = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    root.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));

    let mut cursor = 0_u64;
    let mut payload = Vec::new();
    for layer in 0..NUM_LAYERS {
        for (comp_idx, (&suffix, &slice_len)) in COMPONENT_SUFFIXES_UP_FIRST
            .iter()
            .zip(COMP_SLICE_BYTES.iter())
            .enumerate()
        {
            let tensor_len = (NUM_EXPERTS * slice_len) as u64;
            let begin = cursor;
            let end = begin + tensor_len;
            cursor = end;
            let name = format!("model.layers.{layer}.mlp.experts.{suffix}");
            root.insert(
                name,
                serde_json::json!({
                    "dtype": DType::U8.as_safetensors_str(),
                    "shape": [NUM_EXPERTS, slice_len],
                    "data_offsets": [begin, end],
                }),
            );
            for expert in 0..NUM_EXPERTS {
                let mut slice = vec![0_u8; slice_len];
                let base_seed = seed_tag
                    .wrapping_add((layer as u64) * 101)
                    .wrapping_add((comp_idx as u64) * 37)
                    .wrapping_add((expert as u64) * 17);
                for (i, slot) in slice.iter_mut().enumerate() {
                    let mixed = base_seed
                        .wrapping_add(i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    *slot = u8::try_from((mixed >> 24) & 0xFF).unwrap_or_else(|err| {
                        tracing::error!("{err}");
                        0
                    });
                }
                payload.extend_from_slice(&slice);
            }
        }
    }

    let mut json_bytes = serde_json::to_vec(&root).unwrap_or_else(|err| {
        tracing::error!("{err}");
        Vec::new()
    });
    let align_usize = usize::try_from(EXPERT_BUNDLE_ALIGNMENT).unwrap_or(4096);
    let target_header_len = align_usize.saturating_sub(8);
    json_bytes.resize(target_header_len, b' ');

    let mut out = Vec::with_capacity(align_usize + payload.len());
    out.extend_from_slice(&(target_header_len as u64).to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&payload);
    out
}

fn parse_raw_http_range(req_text: &str, total_len: usize) -> Option<(usize, usize)> {
    for line in req_text.lines() {
        let lower = line.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("range:") {
            let spec = rest.trim().strip_prefix("bytes=")?;
            let (start_s, end_s) = spec.split_once('-')?;
            let start = match start_s.trim().parse::<usize>() {
                Ok(v) => v,
                Err(_err) => return None,
            };
            let last = total_len.saturating_sub(1);
            let end = if end_s.trim().is_empty() {
                last
            } else {
                match end_s.trim().parse::<usize>() {
                    Ok(v) => v.min(last),
                    Err(_err) => return None,
                }
            };
            if start <= end && start < total_len {
                return Some((start, end));
            }
        }
    }
    None
}

type SpawnedRangeServer = (
    String,
    Arc<AtomicBool>,
    Arc<AtomicUsize>,
    thread::JoinHandle<()>,
);

fn spawn_local_range_hub_server(
    moe_bytes: Arc<[u8]>,
) -> Result<SpawnedRangeServer, std::io::Error> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let addr = listener.local_addr()?;
    let base_url = format!("http://{addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let range_hits = Arc::new(AtomicUsize::new(0));
    let stop_flag = Arc::clone(&stop);
    let range_hits_clone = Arc::clone(&range_hits);

    let moe_sha = compute_sha256_hex(&moe_bytes);
    let cfg_sha = compute_sha256_hex(CONFIG_JSON_BYTES);
    let tree_json = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": CONFIG_JSON_BYTES.len(),
            "oid": "1111111111111111111111111111111111111111",
            "lfs": { "oid": cfg_sha, "size": CONFIG_JSON_BYTES.len() }
        },
        {
            "type": "file",
            "path": "model.safetensors",
            "size": moe_bytes.len(),
            "oid": "2222222222222222222222222222222222222222",
            "lfs": { "oid": moe_sha, "size": moe_bytes.len() }
        }
    ])
    .to_string();

    let handle = thread::spawn(move || {
        let mut weights_get_count = 0_usize;
        while !stop_flag.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    if let Err(err) = stream.set_nonblocking(false) {
                        tracing::debug!(error = %err, "set_nonblocking failed");
                        continue;
                    }
                    let mut buf = [0_u8; 8192];
                    let n = match stream.read(&mut buf) {
                        Ok(n) if n > 0 => n,
                        _ => continue,
                    };
                    let req_text = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req_text.lines().next().unwrap_or("");
                    let path = first_line.split_whitespace().nth(1).unwrap_or("/");

                    if path.contains("/tree/") {
                        let body = tree_json.as_bytes();
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        if let Err(err) = stream
                            .write_all(hdr.as_bytes())
                            .and_then(|()| stream.write_all(body))
                        {
                            tracing::debug!(error = %err, "tree write failed");
                        }
                    } else if path.ends_with("/config.json") {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nETag: \"{cfg_sha}\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            CONFIG_JSON_BYTES.len()
                        );
                        if let Err(err) = stream
                            .write_all(hdr.as_bytes())
                            .and_then(|()| stream.write_all(CONFIG_JSON_BYTES))
                        {
                            tracing::debug!(error = %err, "config write failed");
                        }
                    } else if path.ends_with("/model.safetensors") {
                        let total = moe_bytes.len();
                        if let Some((start, end)) = parse_raw_http_range(&req_text, total) {
                            range_hits_clone.fetch_add(1, Ordering::AcqRel);
                            let slice = moe_bytes.get(start..=end).unwrap_or(&[]);
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Type: application/octet-stream\r\nAccept-Ranges: bytes\r\nETag: \"{moe_sha}\"\r\nx-checksum-sha256: {moe_sha}\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                slice.len()
                            );
                            if let Err(err) = stream
                                .write_all(hdr.as_bytes())
                                .and_then(|()| stream.write_all(slice))
                            {
                                tracing::debug!(error = %err, "range write failed");
                            }
                        } else {
                            let call_idx = weights_get_count;
                            weights_get_count = weights_get_count.saturating_add(1);
                            // Cut stream at 50% on the very first full GET so StreamingBundleIngestor
                            // also exercises HTTP Range resumption against this fixture server!
                            let body_slice = if call_idx == 0 {
                                let half = total.div_euclid(2).max(16_384);
                                moe_bytes.get(..half).unwrap_or(&[])
                            } else {
                                &moe_bytes[..]
                            };
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nAccept-Ranges: bytes\r\nETag: \"{moe_sha}\"\r\nx-checksum-sha256: {moe_sha}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body_slice.len()
                            );
                            if let Err(err) = stream
                                .write_all(hdr.as_bytes())
                                .and_then(|()| stream.write_all(body_slice))
                            {
                                tracing::debug!(error = %err, "full weights write failed");
                            }
                        }
                    } else {
                        let hdr = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nnot found";
                        if let Err(err) = stream.write_all(hdr.as_bytes()) {
                            tracing::debug!(error = %err, "404 write failed");
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(_err) => break,
            }
        }
    });

    Ok((base_url, stop, range_hits, handle))
}

#[test]
fn test_cli_download_stream_transpose_repo_and_direct_url_against_range_server() -> TestResult {
    let raw_moe = build_synthetic_separate_moe_safetensors(0xC11_180F);
    let moe_arc: Arc<[u8]> = Arc::from(raw_moe.clone().into_boxed_slice());
    let (base_url, stop, range_hits, srv_handle) = spawn_local_range_hub_server(moe_arc)?;

    let ref_dir = tempdir()?;
    let ref_path = ref_dir.path().join("reference_packed.safetensors");
    fs::write(&ref_path, &raw_moe)?;
    repack_safetensors_in_place(&ref_path)?;
    let expected_packed_bytes = fs::read(&ref_path)?;

    let flm_bin = env!("CARGO_BIN_EXE_flm");

    // 1. Repository mode: `flm download testorg/moe-cli-test --mirror <url> --models-dir <dir> --stream-transpose`
    let models_dir_repo = tempdir()?;
    let repo_out = Command::new(flm_bin)
        .args([
            "download",
            "testorg/moe-cli-test",
            "--mirror",
            &base_url,
            "--models-dir",
            &models_dir_repo.path().to_string_lossy(),
            "--folder",
            "moe-repo-packed",
            "--stream-transpose",
        ])
        .output()?;
    assert!(
        repo_out.status.success(),
        "flm download <repo> --stream-transpose failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&repo_out.stdout),
        String::from_utf8_lossy(&repo_out.stderr)
    );
    let repo_st_path = models_dir_repo
        .path()
        .join("moe-repo-packed")
        .join("model.safetensors");
    assert_eq!(
        fs::read(&repo_st_path)?,
        expected_packed_bytes,
        "CLI repo --stream-transpose output must match repack_safetensors_in_place byte-for-byte"
    );

    // 2. Direct `.safetensors` URL mode: `flm download <url>/.../model.safetensors --stream-transpose`
    let models_dir_url = tempdir()?;
    let direct_url = format!("{base_url}/testorg/moe-cli-test/resolve/main/model.safetensors");
    let url_out = Command::new(flm_bin)
        .args([
            "download",
            &direct_url,
            "--models-dir",
            &models_dir_url.path().to_string_lossy(),
            "--folder",
            "moe-url-packed",
            "--stream-transpose",
            "--json",
        ])
        .output()?;
    assert!(
        url_out.status.success(),
        "flm download <direct-url> --stream-transpose failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&url_out.stdout),
        String::from_utf8_lossy(&url_out.stderr)
    );
    let url_st_path = models_dir_url
        .path()
        .join("moe-url-packed")
        .join("model.safetensors");
    let reader = PackedBundleDirectReader::open(&url_st_path)?;
    let mut bundle_buf = vec![0_u8; BUNDLE_BYTES_PER_EXPERT];
    for layer in 0..NUM_LAYERS {
        for expert in 0..NUM_EXPERTS {
            let rep = reader.read_expert_bundle(layer, expert, &mut bundle_buf)?;
            assert_eq!(rep.iovec_count, 1);
            assert!(rep.all_weight_slices_16k_aligned);
        }
    }
    assert_eq!(
        fs::read(&url_st_path)?,
        expected_packed_bytes,
        "CLI direct URL --stream-transpose output must match repack_safetensors_in_place byte-for-byte"
    );
    assert!(
        range_hits.load(Ordering::Acquire) >= 2,
        "Local HTTP Range fixture server must serve >= 2 Partial Content 206 Range requests"
    );

    stop.store(true, Ordering::Release);
    if let Err(err) = srv_handle.join() {
        tracing::debug!("Range server thread panicked: {err:?}");
    }
    Ok(())
}
