// verification-level: V5
//! Integration test for `flm download --size 4b --trending --mirror <mock_server_url>`
//! covering human-readable discovery table output, `--json` output, and `--install-first` (`L98.B.1`).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    io::{Read, Write},
    net::TcpListener,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use flm_get::{HubModelSummary, ModelSizeBucket, compute_git_blob_sha1_hex, compute_sha256_hex};

fn start_mock_hub_server() -> (String, Arc<AtomicBool>, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral localhost port");
    listener
        .set_nonblocking(true)
        .expect("set nonblocking listener");
    let addr = listener.local_addr().expect("read local addr");
    let base_url = format!("http://{addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);

    let config_bytes = br#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":256,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"intermediate_size":512,"vocab_size":1024}"#.to_vec();
    let config_oid = compute_git_blob_sha1_hex(&config_bytes);

    let safetensors_bytes = {
        let header_json = br#"{"weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}}"#;
        let mut buf = Vec::with_capacity(8 + header_json.len() + 64);
        buf.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_json);
        buf.extend_from_slice(&[0u8; 64]);
        buf
    };
    let safetensors_sha256 = compute_sha256_hex(&safetensors_bytes);
    let safetensors_len = safetensors_bytes.len();

    let tree_json = format!(
        r#"[
          {{
            "type": "file",
            "oid": "{config_oid}",
            "size": {cfg_len},
            "path": "config.json"
          }},
          {{
            "type": "file",
            "oid": "0000000000000000000000000000000000000000",
            "size": {safetensors_len},
            "path": "model.safetensors",
            "lfs": {{
              "oid": "{safetensors_sha256}",
              "size": {safetensors_len}
            }}
          }}
        ]"#,
        cfg_len = config_bytes.len()
    );

    let api_models_json = r#"[
      {
        "id": "Qwen/Qwen2.5-1.5B-Instruct",
        "author": "Qwen",
        "downloads": 540000,
        "likes": 820,
        "trendingScore": 310.0,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen2", "1.5B"],
        "safetensors": { "total": 1543714304 }
      },
      {
        "id": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "author": "mlx-community",
        "downloads": 245000,
        "likes": 712,
        "trendingScore": 188.5,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen3", "4bit", "4B"],
        "safetensors": { "total": 4022468096 },
        "siblings": [
          { "rfilename": "model.safetensors", "size": 2264924160 }
        ],
        "config": {
          "model_type": "qwen3",
          "architectures": ["Qwen3ForCausalLM"]
        }
      },
      {
        "id": "google/gemma-3-4b-it",
        "author": "google",
        "downloads": 410000,
        "likes": 1240,
        "trendingScore": 142.0,
        "pipeline_tag": "image-text-to-text",
        "tags": ["safetensors", "gemma3", "4B"],
        "safetensors": { "total": 4300079616 },
        "siblings": [
          { "rfilename": "model.safetensors", "size": 8600159232 }
        ],
        "config": {
          "model_type": "gemma3",
          "architectures": ["Gemma3ForConditionalGeneration"]
        }
      },
      {
        "id": "Edge0/Edge0-35B-A3B-preview",
        "author": "Edge0",
        "downloads": 310000,
        "likes": 1450,
        "trendingScore": 275.0,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen3_moe", "35B", "4bit"],
        "safetensors": { "total": 35120000000 }
      }
    ]"#
    .to_owned();

    let handle = thread::spawn(move || {
        while !stop_flag.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .expect("set read timeout");
                    let mut req_buf = [0u8; 4096];
                    let n = stream.read(&mut req_buf).expect("read HTTP request");
                    let req_str = String::from_utf8_lossy(&req_buf[..n]);
                    let first_line = req_str.lines().next().unwrap_or("");
                    let path = first_line.split_whitespace().nth(1).unwrap_or("/");

                    let (status, content_type, body): (&str, &str, Vec<u8>) =
                        if path.starts_with("/api/models?") {
                            (
                                "200 OK",
                                "application/json",
                                api_models_json.as_bytes().to_vec(),
                            )
                        } else if path.contains("/tree/") {
                            ("200 OK", "application/json", tree_json.as_bytes().to_vec())
                        } else if path.ends_with("/config.json") {
                            ("200 OK", "application/json", config_bytes.clone())
                        } else if path.ends_with("/model.safetensors") {
                            (
                                "200 OK",
                                "application/octet-stream",
                                safetensors_bytes.clone(),
                            )
                        } else {
                            ("404 Not Found", "text/plain", b"not found".to_vec())
                        };

                    let header = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    stream
                        .write_all(header.as_bytes())
                        .expect("write HTTP response headers");
                    stream
                        .write_all(&body)
                        .expect("write HTTP response payload");
                    stream.flush().expect("flush HTTP stream");
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_err) => break,
            }
        }
    });

    (base_url, stop, handle)
}

#[test]
fn test_cli_hub_search_and_trending_4b_table_json_and_install_first() {
    let (base_url, stop, server_handle) = start_mock_hub_server();
    let flm_bin = env!("CARGO_BIN_EXE_flm");

    // 1. Human-readable table output for `flm download --size 4b --trending --mirror <url>`
    let table_out = Command::new(flm_bin)
        .args([
            "download",
            "--size",
            "4b",
            "--trending",
            "--mirror",
            &base_url,
        ])
        .output()
        .expect("execute flm download --size 4b --trending");

    assert!(
        table_out.status.success(),
        "flm download --size 4b --trending failed: stderr={}",
        String::from_utf8_lossy(&table_out.stderr)
    );
    let stdout_table = String::from_utf8_lossy(&table_out.stdout);
    assert!(stdout_table.contains("Rank"));
    assert!(stdout_table.contains("Repo ID"));
    assert!(stdout_table.contains("Params"));
    assert!(stdout_table.contains("mlx-community/Qwen3-4B-Instruct-2507-4bit"));
    assert!(stdout_table.contains("google/gemma-3-4b-it"));
    assert!(stdout_table.contains("4.0B"));
    // Non-4B models must be filtered out
    assert!(!stdout_table.contains("Qwen/Qwen2.5-1.5B-Instruct"));
    assert!(!stdout_table.contains("Edge0/Edge0-35B-A3B-preview"));

    // 2. JSON array output for `flm download --size 4b --trending --mirror <url> --json`
    let json_out = Command::new(flm_bin)
        .args([
            "download",
            "--size",
            "4b",
            "--trending",
            "--mirror",
            &base_url,
            "--json",
        ])
        .output()
        .expect("execute flm download --size 4b --trending --json");

    assert!(
        json_out.status.success(),
        "flm download --size 4b --trending --json failed: stderr={}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let parsed_models: Vec<HubModelSummary> = serde_json::from_slice(&json_out.stdout)
        .expect("parse JSON output as Vec<HubModelSummary>");
    assert_ne!(parsed_models.len(), 0);
    assert_eq!(
        parsed_models[0].repo_id,
        "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    );
    for m in &parsed_models {
        assert!(
            ModelSizeBucket::B3To5.matches(m.parameter_count),
            "expected 4B bucket match for {}, got {:?}",
            m.repo_id,
            m.parameter_count
        );
    }
    for pair in parsed_models.windows(2) {
        assert!(
            pair[0].trending_score >= pair[1].trending_score,
            "expected descending trending_score order: {} ({}) vs {} ({})",
            pair[0].repo_id,
            pair[0].trending_score,
            pair[1].repo_id,
            pair[1].trending_score
        );
    }

    // 3. Automatic installation of #1 model via `--install-first`
    let temp_dir = tempfile::tempdir().expect("create temp models dir");
    let install_out = Command::new(flm_bin)
        .args([
            "download",
            "--size",
            "4b",
            "--trending",
            "--install-first",
            "--mirror",
            &base_url,
            "--models-dir",
            temp_dir.path().to_str().expect("utf8 path"),
        ])
        .output()
        .expect("execute flm download --size 4b --trending --install-first");

    assert!(
        install_out.status.success(),
        "flm download --install-first failed: stderr={}",
        String::from_utf8_lossy(&install_out.stderr)
    );
    let installed_repo_dir = temp_dir.path().join("Qwen3-4B-Instruct-2507-4bit");
    assert!(
        installed_repo_dir.join("config.json").exists(),
        "expected config.json to be downloaded for #1 model"
    );
    assert!(
        installed_repo_dir.join("model.safetensors").exists(),
        "expected model.safetensors to be downloaded for #1 model"
    );
    assert!(
        installed_repo_dir.join(".flm_verified.json").exists(),
        "expected .flm_verified.json manifest for #1 model"
    );

    stop.store(true, Ordering::Relaxed);
    server_handle.join().expect("join mock server thread");
}
