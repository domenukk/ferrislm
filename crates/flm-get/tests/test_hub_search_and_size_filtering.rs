// verification-level: V5
//! Integration tests for dynamic Hugging Face Hub `/api/models` discovery, `ModelSizeBucket`
//! filtering (including trending `4B` models), `PinnedModelCatalog`, and `HubClient::search_models` (`L98.A.1`).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use flm_get::{
    BoxFuture, ChunkSink, FlmCompatibilityVerdict, HubClient, HubClientConfig, HubError,
    HubProvider, HubSearchQuery, HubSortOrder, HubToken, HubTransport, ModelSizeBucket,
    PinnedModelCatalog, RangeRequestHeaders, RangeResponseMeta, parse_hub_models_search_json,
};

#[derive(Debug)]
struct MockSearchTransport {
    payload: Vec<u8>,
}

impl HubTransport for MockSearchTransport {
    fn get_json<'a>(
        &'a self,
        _url: &'a str,
        _token: Option<&'a HubToken>,
    ) -> BoxFuture<'a, flm_get::Result<Vec<u8>>> {
        let out = self.payload.clone();
        Box::pin(async move { Ok(out) })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        _headers: &'a RangeRequestHeaders,
        _token: Option<&'a HubToken>,
        _sink: ChunkSink<'a>,
    ) -> BoxFuture<'a, flm_get::Result<RangeResponseMeta>> {
        Box::pin(async move {
            Err(HubError::UnsupportedPlatform(format!(
                "range streaming not used in search test for {url}"
            )))
        })
    }
}

const fn sample_hub_models_payload() -> &'static [u8] {
    br#"[
      {
        "id": "Qwen/Qwen2.5-1.5B-Instruct",
        "author": "Qwen",
        "downloads": 540000,
        "likes": 820,
        "trendingScore": 45.0,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen2", "1.5B", "text-generation"],
        "lastModified": "2026-03-01T12:00:00.000Z",
        "safetensors": {
          "total": 1543714304,
          "parameters": { "BF16": 1543714304 }
        },
        "siblings": [
          { "rfilename": "model.safetensors", "size": 3087428608 }
        ],
        "config": {
          "model_type": "qwen2",
          "architectures": ["Qwen2ForCausalLM"]
        }
      },
      {
        "id": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
        "author": "mlx-community",
        "downloads": 182000,
        "likes": 512,
        "trendingScore": 142.5,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen3", "4bit", "4B"],
        "lastModified": "2026-03-18T09:30:00.000Z",
        "safetensors": {
          "total": 4022468096,
          "parameters": { "U32": 4022468096 }
        },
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
        "trendingScore": 118.0,
        "pipeline_tag": "image-text-to-text",
        "tags": ["safetensors", "gemma3", "image-text-to-text"],
        "lastModified": "2026-03-15T18:10:00.000Z",
        "safetensors": {
          "parameters": { "BF16": 4300079616 }
        },
        "siblings": [
          { "rfilename": "model-00001-of-00002.safetensors", "size": 4980000000 },
          { "rfilename": "model-00002-of-00002.safetensors", "size": 3620159232 }
        ],
        "config": {
          "model_type": "gemma3",
          "architectures": ["Gemma3ForConditionalGeneration"]
        }
      },
      {
        "id": "unsloth/Phi-4-mini-instruct-4B-4bit",
        "config": {"model_type": "phi3", "architectures": ["Phi3ForCausalLM"]},
        "author": "unsloth",
        "downloads": 94000,
        "likes": 310,
        "trendingScore": 165.2,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "phi3", "4B", "4-bit"],
        "lastModified": "2026-03-20T21:00:00.000Z",
        "siblings": []
      },
      {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "config": {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
        "author": "meta-llama",
        "downloads": 1950000,
        "likes": 4300,
        "trendingScore": 89.4,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "llama", "8B"],
        "lastModified": "2026-02-10T08:00:00.000Z",
        "safetensors": {
          "total": 8030261248
        },
        "siblings": [
          { "rfilename": "model.safetensors", "size": 16060522496 }
        ]
      },
      {
        "id": "Edge0/Edge0-35B-A3B-preview",
        "config": {"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"]},
        "author": "Edge0",
        "downloads": 310000,
        "likes": 1450,
        "trendingScore": 210.0,
        "pipeline_tag": "text-generation",
        "tags": ["safetensors", "qwen3_moe", "35B", "4bit"],
        "lastModified": "2026-03-21T10:00:00.000Z",
        "safetensors": {
          "total": 35120000000
        },
        "siblings": [
          { "rfilename": "model-00001-of-00004.safetensors", "size": 19316000000 }
        ]
      }
    ]"#
}

#[test]
fn test_api_models_search_url_includes_expands_and_encoded_params() {
    let mut query = HubSearchQuery::trending_4b();
    query.search = Some("qwen3 4b".to_owned());
    query.author = Some("mlx-community".to_owned());
    query.pipeline_tag = Some("text-generation".to_owned());
    query.filter_tags = vec!["safetensors".to_owned(), "4-bit".to_owned()];

    let url = HubProvider::HuggingFace.api_models_search_url(&query);
    assert!(url.starts_with("https://huggingface.co/api/models?"));
    assert!(url.contains("sort=trendingScore"));
    assert!(url.contains("direction=-1"));
    assert!(url.contains("expand[]=safetensors"));
    assert!(url.contains("expand[]=trendingScore"));
    assert!(url.contains("expand[]=downloads"));
    assert!(url.contains("expand[]=likes"));
    assert!(url.contains("expand[]=siblings"));
    assert!(url.contains("expand[]=config"));
    assert!(url.contains("expand[]=gated"));
    assert!(url.contains("&search=qwen3%204b"));
    assert!(url.contains("&author=mlx-community"));
    assert!(url.contains("&pipeline_tag=text-generation"));
    assert!(url.contains("&filter=safetensors"));
    assert!(url.contains("&filter=4-bit"));
}

#[test]
fn test_parse_hub_models_filters_trending_4b_in_descending_score_order() {
    let mut query = HubSearchQuery::trending_4b();
    query.include_pinned = false;

    let results = parse_hub_models_search_json(sample_hub_models_payload(), &query)
        .expect("JSON payload must parse cleanly");

    // Only the three 4B (3.2B..=5.5B) models from the payload should match; 1.5B, 8B, and 35B must be excluded.
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].repo_id, "unsloth/Phi-4-mini-instruct-4B-4bit");
    assert_eq!(
        results[1].repo_id,
        "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    );
    assert_eq!(results[2].repo_id, "google/gemma-3-4b-it");

    // Verify descending trending_score order
    assert!(results[0].trending_score > results[1].trending_score);
    assert!(results[1].trending_score > results[2].trending_score);

    // Verify parameter count extraction across safetensors.total, safetensors.parameters, and tag fallback
    assert_eq!(results[0].parameter_count, Some(4_000_000_000));
    assert_eq!(results[0].formatted_params, "4.0B");
    assert_eq!(results[1].parameter_count, Some(4_022_468_096));
    assert_eq!(results[1].formatted_params, "4.0B");
    assert_eq!(results[2].parameter_count, Some(4_300_079_616));
    assert_eq!(results[2].formatted_params, "4.3B");

    // Verify disk size estimation from siblings and fallback from quantization hint
    assert_eq!(results[1].estimated_disk_bytes, Some(2_264_924_160));
    assert_eq!(results[2].estimated_disk_bytes, Some(8_600_159_232));
    assert_eq!(results[0].estimated_disk_bytes, Some(2_200_000_000));

    assert!(matches!(
        results[1].compatibility,
        FlmCompatibilityVerdict::SupportedQuantized { ref arch, bits: 4 } if arch == "qwen3"
    ));
}

#[test]
fn test_pinned_catalog_merge_and_cli_bucket_parsers() {
    let query = HubSearchQuery {
        include_pinned: true,
        ..Default::default()
    };
    let parsed = parse_hub_models_search_json(sample_hub_models_payload(), &query)
        .expect("parse sample hub models");
    assert_eq!(parsed.len(), 6);

    let cached = PinnedModelCatalog::official_models();
    assert!(cached.len() >= 6);
    assert!(
        cached
            .iter()
            .any(|m| m.repo_id == "mlx-community/Qwen3-4B-Instruct-2507-4bit")
    );
    assert!(
        cached
            .iter()
            .any(|m| m.repo_id == "Edge0/Edge0-35B-A3B-preview" && m.is_pinned_official)
    );

    assert_eq!(
        ModelSizeBucket::from_cli_str("4b").expect("4b must parse"),
        ModelSizeBucket::B3To5
    );
    assert_eq!(
        ModelSizeBucket::from_cli_str("3b-5b").expect("3b-5b must parse"),
        ModelSizeBucket::B3To5
    );
    assert_eq!(
        ModelSizeBucket::from_cli_str("<1b").expect("<1b must parse"),
        ModelSizeBucket::Sub1B
    );
    assert_eq!(
        ModelSizeBucket::from_cli_str("8b").expect("8b must parse"),
        ModelSizeBucket::B7To10
    );
    assert_eq!(
        HubSortOrder::from_cli_str("trending").expect("trending must parse"),
        HubSortOrder::Trending
    );
    assert_eq!(
        HubSortOrder::from_cli_str("downloads").expect("downloads must parse"),
        HubSortOrder::Downloads
    );

    let descriptors = ModelSizeBucket::all_descriptors();
    assert!(
        descriptors
            .iter()
            .any(|d| d.bucket == ModelSizeBucket::B3To5 && d.id == "4b")
    );
}

#[tokio::test]
async fn test_hub_client_search_models_and_offline_mode() {
    let offline_cfg = HubClientConfig {
        offline: true,
        ..Default::default()
    };
    let offline_client = HubClient::with_config(offline_cfg);
    let err = offline_client
        .search_models(&HubSearchQuery::trending_4b())
        .await
        .expect_err("offline HubClient must reject search_models with HubError::Offline");
    assert!(err.is_offline());

    let online_cfg = HubClientConfig::default();
    let transport = Arc::new(MockSearchTransport {
        payload: sample_hub_models_payload().to_vec(),
    });
    let client = HubClient::with_transport(online_cfg, transport);
    let mut query = HubSearchQuery::trending_4b();
    query.include_pinned = true;

    let models = client
        .search_models(&query)
        .await
        .expect("mock transport search_models must succeed");
    assert_eq!(models.len(), 3);
    for model in &models {
        assert!(
            ModelSizeBucket::B3To5.matches(model.parameter_count),
            "every model returned for B3To5 must fall within 3.2B..=5.5B, got {:?}",
            model.parameter_count
        );
    }
}

#[tokio::test]
async fn test_live_http_mock_mirror_trending_4b_and_install_first() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::atomic::{AtomicBool, Ordering},
        time::Duration,
    };

    use flm_get::{HubSource, compute_git_blob_sha1_hex, compute_sha256_hex};

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost mock hub");
    listener
        .set_nonblocking(true)
        .expect("set nonblocking listener");
    let addr = listener.local_addr().expect("read local addr");
    let base_url = format!("http://{addr}");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = Arc::clone(&stop);

    let config_bytes = br#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}"#.to_vec();
    let config_oid = compute_git_blob_sha1_hex(&config_bytes);
    let base_header = br#"{"__metadata__":{"format":"pt"},"weight":{"dtype":"F32","shape":[1024],"data_offsets":[0,4096]}}"#;
    let rem = (8 + base_header.len()) % 4096;
    let pad = if rem != 0 { 4096 - rem } else { 0 };
    let mut header = base_header.to_vec();
    header.extend(std::iter::repeat_n(b' ', pad));
    let n = header.len() as u64;
    let mut safetensors_bytes = Vec::with_capacity(8 + header.len() + 4096);
    safetensors_bytes.extend_from_slice(&n.to_le_bytes());
    safetensors_bytes.extend_from_slice(&header);
    safetensors_bytes.extend(std::iter::repeat_n(0u8, 4096));
    let safetensors_sha256 = compute_sha256_hex(&safetensors_bytes);
    let safetensors_len = safetensors_bytes.len();

    let tree_json = format!(
        r#"[
          {{"type":"file","oid":"{config_oid}","size":{cfg_len},"path":"config.json"}},
          {{"type":"file","oid":"0000000000000000000000000000000000000000","size":{safetensors_len},"path":"model.safetensors","lfs":{{"oid":"{safetensors_sha256}","size":{safetensors_len}}}}}
        ]"#,
        cfg_len = config_bytes.len()
    );
    let models_payload = sample_hub_models_payload().to_vec();

    let server_handle = std::thread::spawn(move || {
        while !stop_flag.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    stream.set_nonblocking(false).expect("set blocking stream");
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .expect("set read timeout");
                    let mut buf = [0u8; 4096];
                    let n = stream.read(&mut buf).expect("read HTTP request");
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");

                    let (status, body): (&str, Vec<u8>) = if path.starts_with("/api/models?") {
                        ("200 OK", models_payload.clone())
                    } else if path.contains("/tree/") {
                        ("200 OK", tree_json.as_bytes().to_vec())
                    } else if path.ends_with("/config.json") {
                        ("200 OK", config_bytes.clone())
                    } else if path.ends_with("/model.safetensors") {
                        ("200 OK", safetensors_bytes.clone())
                    } else {
                        ("404 Not Found", b"not found".to_vec())
                    };
                    let header = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    stream.write_all(header.as_bytes()).expect("write header");
                    stream.write_all(&body).expect("write body");
                    stream.flush().expect("flush stream");
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(_err) => break,
            }
        }
    });

    let cfg = HubClientConfig::default()
        .with_endpoint(&base_url)
        .expect("valid mock endpoint");
    let client = HubClient::with_config(cfg);

    let mut query = HubSearchQuery::trending_4b();
    query.include_pinned = false;
    let discovered = client
        .search_models(&query)
        .await
        .expect("search_models over HTTP mirror must succeed");
    assert_eq!(discovered.len(), 3);
    assert_eq!(discovered[0].repo_id, "unsloth/Phi-4-mini-instruct-4B-4bit");

    let top_source = HubSource::parse(&discovered[0].repo_id)
        .expect("parse #1 discovered repo")
        .with_endpoint_override(Some(&base_url));
    let tmp = tempfile::tempdir().expect("tempdir");
    let installed_dir = client
        .download(&top_source, tmp.path())
        .await
        .expect("download #1 discovered 4B model");
    assert!(installed_dir.join("config.json").exists());
    assert!(installed_dir.join("model.safetensors").exists());
    assert!(installed_dir.join(".flm_verified.json").exists());

    stop.store(true, Ordering::Relaxed);
    server_handle.join().expect("join server thread");
}

#[test]
fn test_b7_to_10_search_hints_and_packed_4bit_param_extraction() {
    assert_eq!(ModelSizeBucket::B7To10.search_hints(), &["8B", "9B"]);
    let custom_b7_to_10 = ModelSizeBucket::Custom {
        min_params: 5_500_000_001,
        max_params: 10_000_000_000,
    };
    assert_eq!(custom_b7_to_10.search_hints(), &["8B", "9B"]);

    let payload = br#"[
        {
            "id": "mlx-community/Qwen3.5-9B-MLX-4bit",
            "config": {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]},
            "downloads": 82000,
            "likes": 210,
            "trendingScore": 65.0,
            "pipeline_tag": "image-text-to-text",
            "tags": ["safetensors", "mlx", "4-bit"],
            "safetensors": {
                "total": 2150000000,
                "parameters": { "U32": 1050000000, "BF16": 1100000000 }
            }
        },
        {
            "id": "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
            "config": {"model_type": "llama", "architectures": ["LlamaForCausalLM"]},
            "downloads": 195000,
            "likes": 540,
            "trendingScore": 52.0,
            "pipeline_tag": "text-generation",
            "tags": ["safetensors", "4-bit"],
            "safetensors": {
                "total": 4550000000,
                "parameters": { "U8": 3500000000, "BF16": 1050000000 }
            }
        }
    ]"#;
    let query = HubSearchQuery {
        size_bucket: custom_b7_to_10,
        compatible_only: true,
        ..HubSearchQuery::default()
    };
    let parsed = parse_hub_models_search_json(payload, &query).expect("parse b7To10 payload");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].repo_id, "mlx-community/Qwen3.5-9B-MLX-4bit");
    assert_eq!(parsed[0].parameter_count, Some(9_000_000_000));
    assert_eq!(
        parsed[1].repo_id,
        "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
    );
    assert_eq!(parsed[1].parameter_count, Some(8_000_000_000));
}
