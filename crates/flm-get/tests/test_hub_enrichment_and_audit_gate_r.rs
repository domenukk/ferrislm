// verification-level: V5
//! Gate R behavioral acceptance tests for `HubClient::enrich_summaries` 404/401 storm elimination:
//! 1. GGUF-only and `StrataPack` repositories skip `config.json` fetches.
//! 2. Populated `siblings` without `config.json` or `README.md` skip those fetches.
//! 3. Gated repositories (`true`, `"auto"`, `"manual"`) skip file/tree fetches when anonymous and
//!    proceed when authenticated with a `HubToken`.
//! 4. Positive and permanent negative (`404`/`401`) enrichment outcomes are memoized per
//!    `(endpoint, repo_id, auth_scope)` across fresh `HubClient` instances.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use flm_get::{
    BoxFuture, ChunkSink, HubClient, HubClientConfig, HubError, HubToken, HubTransport,
    RangeRequestHeaders, RangeResponseMeta, parse_hub_model_single_json,
};

#[derive(Debug, Clone)]
enum MockRoute {
    Ok(Vec<u8>),
    Status(u16),
}

#[derive(Debug)]
struct CountingMockTransport {
    routes: BTreeMap<String, MockRoute>,
    requests: Mutex<Vec<String>>,
}

impl CountingMockTransport {
    fn new(routes: BTreeMap<String, MockRoute>) -> Self {
        Self {
            routes,
            requests: Mutex::new(Vec::new()),
        }
    }

    fn recorded_requests(&self) -> Vec<String> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl HubTransport for CountingMockTransport {
    fn get_json<'a>(
        &'a self,
        url: &'a str,
        _auth: Option<&'a HubToken>,
    ) -> BoxFuture<'a, flm_get::Result<Vec<u8>>> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(url.to_owned());
        let outcome = match self.routes.get(url).cloned() {
            Some(MockRoute::Ok(bytes)) => Ok(bytes),
            Some(MockRoute::Status(status)) => Err(HubError::Http {
                url: url.to_owned(),
                status,
                message: format!("mock HTTP {status}"),
            }),
            None => Err(HubError::Http {
                url: url.to_owned(),
                status: 404,
                message: "mock not found".to_owned(),
            }),
        };
        Box::pin(async move { outcome })
    }

    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        _req: &'a RangeRequestHeaders,
        _auth: Option<&'a HubToken>,
        _sink: ChunkSink<'a>,
    ) -> BoxFuture<'a, flm_get::Result<RangeResponseMeta>> {
        Box::pin(async move {
            Err(HubError::Http {
                url: url.to_owned(),
                status: 404,
                message: "unused".to_owned(),
            })
        })
    }
}

#[tokio::test]
async fn gate_r_enrich_summaries_skips_gguf_stratapack_absent_siblings_and_gated_anonymous() {
    let endpoint = "https://enrich-skip-test.invalid";
    let mut routes = BTreeMap::new();
    routes.insert(
        format!("{endpoint}/unsloth/SkipCfg-GGUF/resolve/main/README.md"),
        MockRoute::Ok(
            b"Unsloth SkipCfg is a quantized GGUF release built for fast local inference.".to_vec(),
        ),
    );
    routes.insert(
        format!("{endpoint}/api/models/unsloth/SkipCfg-GGUF/tree/main?recursive=true"),
        MockRoute::Ok(
            br#"[{"type":"file","oid":"1111111111111111111111111111111111111111","size":4500000000,"path":"SkipCfg-Q4_K_M.gguf"}]"#
                .to_vec(),
        ),
    );
    routes.insert(
        format!("{endpoint}/gated-org/Private-Gated-7B/resolve/main/config.json"),
        MockRoute::Ok(br#"{"model_type":"qwen3","max_position_embeddings":65536}"#.to_vec()),
    );
    routes.insert(
        format!("{endpoint}/gated-org/Private-Gated-7B/resolve/main/README.md"),
        MockRoute::Ok(
            b"Private Gated 7B is an authenticated checkpoint unlocked with a bearer token."
                .to_vec(),
        ),
    );

    let gguf_summary = parse_hub_model_single_json(
        br#"{
            "id": "unsloth/SkipCfg-GGUF",
            "tags": ["gguf"],
            "siblings": [
                {"rfilename": "SkipCfg-Q4_K_M.gguf"},
                {"rfilename": "README.md"}
            ]
        }"#,
    )
    .expect("parse GGUF summary");
    let strata_summary = parse_hub_model_single_json(
        br#"{
            "id": "Edge0/Edge0-145B-q3k",
            "gguf": {"architecture": "qwen4exp"},
            "tags": ["edge0", "gguf", "latent-moe"],
            "siblings": [
                {"rfilename": "model-skeleton.gguf", "size": 4200000000},
                {"rfilename": "experts.bin", "size": 62000000000}
            ]
        }"#,
    )
    .expect("parse StrataPack summary");
    let absent_files_summary = parse_hub_model_single_json(
        br#"{
            "id": "acme/NoConfigOrReadme-4B",
            "tags": ["safetensors"],
            "siblings": [
                {"rfilename": "model.safetensors", "size": 2500000000}
            ]
        }"#,
    )
    .expect("parse repo without config.json or README.md");
    let gated_summary = parse_hub_model_single_json(
        br#"{
            "id": "gated-org/Private-Gated-7B",
            "gated": "manual",
            "tags": ["safetensors"],
            "siblings": [
                {"rfilename": "config.json"},
                {"rfilename": "README.md"},
                {"rfilename": "model.safetensors"}
            ]
        }"#,
    )
    .expect("parse gated summary");

    let mut summaries = vec![
        gguf_summary,
        strata_summary,
        absent_files_summary,
        gated_summary.clone(),
    ];

    let anon_transport = Arc::new(CountingMockTransport::new(routes.clone()));
    let anon_cfg = HubClientConfig::default()
        .with_hub_token(None)
        .with_endpoint(endpoint)
        .expect("valid endpoint");
    let anon_transport_dyn: Arc<dyn HubTransport> =
        Arc::<CountingMockTransport>::clone(&anon_transport);
    let anon_client = HubClient::with_transport(anon_cfg, anon_transport_dyn);
    anon_client.enrich_summaries(&mut summaries, 8).await;

    let anon_urls = anon_transport.recorded_requests();
    assert!(
        !anon_urls.iter().any(|u| u.ends_with("/config.json")),
        "GGUF-only, StrataPack, absent-sibling, and anonymous gated repos must not fetch config.json: {anon_urls:?}"
    );
    assert!(
        !anon_urls.iter().any(|u| u.contains("Edge0-145B-q3k")),
        "StrataPack repo lacking README.md must issue zero requests: {anon_urls:?}"
    );
    assert!(
        !anon_urls.iter().any(|u| u.contains("NoConfigOrReadme-4B")),
        "repo with siblings lacking config.json and README.md must issue zero requests: {anon_urls:?}"
    );
    assert!(
        !anon_urls.iter().any(|u| u.contains("Private-Gated-7B")),
        "anonymous enrich_summaries must skip gated repo fetches: {anon_urls:?}"
    );
    assert_eq!(summaries[0].estimated_disk_bytes, Some(4_500_000_000));
    assert!(
        summaries[0]
            .card_summary()
            .is_some_and(|desc| desc.contains("Unsloth SkipCfg")),
        "GGUF repo with README.md in siblings must still enrich model card summary"
    );

    // Authenticated client must be allowed to enrich the gated repo.
    let auth_transport = Arc::new(CountingMockTransport::new(routes));
    let auth_cfg = HubClientConfig::default()
        .with_hub_token(Some(HubToken::new("hf_valid_gate_r_token")))
        .with_endpoint(endpoint)
        .expect("valid endpoint");
    let auth_transport_dyn: Arc<dyn HubTransport> =
        Arc::<CountingMockTransport>::clone(&auth_transport);
    let auth_client = HubClient::with_transport(auth_cfg, auth_transport_dyn);
    let mut gated_batch = vec![gated_summary];
    auth_client.enrich_summaries(&mut gated_batch, 4).await;

    let auth_urls = auth_transport.recorded_requests();
    assert!(
        auth_urls
            .iter()
            .any(|u| u.ends_with("/Private-Gated-7B/resolve/main/config.json")),
        "authenticated client must fetch gated config.json: {auth_urls:?}"
    );
    assert_eq!(gated_batch[0].context_length(), Some(65_536));
    assert!(
        gated_batch[0]
            .card_summary()
            .is_some_and(|desc| desc.contains("Private Gated 7B"))
    );
}

#[tokio::test]
async fn gate_r_enrich_summaries_memoizes_positive_and_negative_outcomes_across_clients() {
    let endpoint = "https://enrich-memo-test.invalid";
    let mut routes = BTreeMap::new();
    routes.insert(
        format!("{endpoint}/memo-org/Ok-Model-4B/resolve/main/config.json"),
        MockRoute::Ok(br#"{"model_type":"qwen3","max_position_embeddings":32768}"#.to_vec()),
    );
    routes.insert(
        format!("{endpoint}/memo-org/Ok-Model-4B/resolve/main/README.md"),
        MockRoute::Ok(
            b"Memo Ok Model 4B is a compact language model verified for cache reuse.".to_vec(),
        ),
    );
    routes.insert(
        format!("{endpoint}/memo-org/Missing-404/resolve/main/config.json"),
        MockRoute::Status(404),
    );
    routes.insert(
        format!("{endpoint}/memo-org/Missing-404/resolve/main/README.md"),
        MockRoute::Status(404),
    );
    routes.insert(
        format!("{endpoint}/memo-org/Unauth-401/resolve/main/config.json"),
        MockRoute::Status(401),
    );
    routes.insert(
        format!("{endpoint}/memo-org/Unauth-401/resolve/main/README.md"),
        MockRoute::Status(401),
    );

    let build_batch = || {
        vec![
            parse_hub_model_single_json(
                br#"{"id":"memo-org/Ok-Model-4B","tags":["safetensors"],"siblings":[]}"#,
            )
            .expect("ok model"),
            parse_hub_model_single_json(
                br#"{"id":"memo-org/Missing-404","tags":["safetensors"],"siblings":[]}"#,
            )
            .expect("404 model"),
            parse_hub_model_single_json(
                br#"{"id":"memo-org/Unauth-401","tags":["safetensors"],"siblings":[]}"#,
            )
            .expect("401 model"),
        ]
    };

    // Pass 1: populates positive (200) and negative (404 / 401) cache entries.
    let first_transport = Arc::new(CountingMockTransport::new(routes.clone()));
    let first_cfg = HubClientConfig::default()
        .with_hub_token(None)
        .with_endpoint(endpoint)
        .expect("valid endpoint");
    let first_transport_dyn: Arc<dyn HubTransport> =
        Arc::<CountingMockTransport>::clone(&first_transport);
    let first_client = HubClient::with_transport(first_cfg, first_transport_dyn);
    let mut first_batch = build_batch();
    first_client.enrich_summaries(&mut first_batch, 8).await;

    assert_eq!(first_batch[0].context_length(), Some(32_768));
    assert!(
        first_batch[0]
            .card_summary()
            .is_some_and(|desc| desc.contains("Memo Ok Model 4B"))
    );
    assert_eq!(
        first_transport.recorded_requests().len(),
        6,
        "first pass should probe config.json and README.md once per uncached repo"
    );

    // Pass 2: brand-new HubClient instance (mirroring browser execute_web_hub_search)
    // must issue ZERO HTTP requests while still applying cached positive metadata.
    let second_transport = Arc::new(CountingMockTransport::new(routes));
    let second_cfg = HubClientConfig::default()
        .with_hub_token(None)
        .with_endpoint(endpoint)
        .expect("valid endpoint");
    let second_transport_dyn: Arc<dyn HubTransport> =
        Arc::<CountingMockTransport>::clone(&second_transport);
    let second_client = HubClient::with_transport(second_cfg, second_transport_dyn);
    let mut second_batch = build_batch();
    second_client.enrich_summaries(&mut second_batch, 8).await;

    assert!(
        second_transport.recorded_requests().is_empty(),
        "second pass must hit positive + negative enrichment cache with zero HTTP fetches, got: {:?}",
        second_transport.recorded_requests()
    );
    assert_eq!(
        second_batch[0].context_length(),
        Some(32_768),
        "cached config.json must still enrich fresh summaries"
    );
    assert!(
        second_batch[0]
            .card_summary()
            .is_some_and(|desc| desc.contains("Memo Ok Model 4B")),
        "cached README.md summary must still enrich fresh summaries"
    );
}
