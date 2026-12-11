// verification-level: V5
//! Integration tests verifying RFC 8878 `block_type = 2` (`Compressed_Block`) Zstandard decoding,
//! cross-tenant stream control isolation & bounded pause timeout cancellation, and strict
//! `is_non_global_ip` SSRF + `validate_transport_url` outbound transport enforcement.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{sync::Arc, time::Duration};

use axum::{
    body::Body,
    http::{HeaderValue, Request, StatusCode, header},
};
use flm_common::GenerationConfig;
use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles};
use flm_serve::{
    AppState, ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
    NamedApiKey, ServeConfig,
    api::{
        llamacpp::{
            StreamControlAction, apply_stream_control_action_scoped, lookup_stream_entry_scoped,
            record_active_stream_started_scoped, wait_if_stream_paused_or_cancelled_bounded,
        },
        models::validate_remote_endpoint_ssrf,
        responses::{ZSTD_MAGIC, decompress_zstd_payload},
        responses_zstd::zstd_content_checksum,
    },
    build_router, names,
};
use tower::ServiceExt as _;

#[derive(Debug)]
struct MockServeBackend;

impl InferenceBackend for MockServeBackend {
    fn model_name(&self) -> &'static str {
        "flm-wave-opt-mock"
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::ChatMl)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(4096)
    }

    fn adapter_name(&self) -> String {
        "mock".to_owned()
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(prompt.bytes().take(32).map(u32::from).collect())
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok("ok".to_owned())
    }

    fn default_gen_config(&self) -> GenerationConfig {
        GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let _keep = callback("zstd-ok", 7)?;
        Ok("zstd-ok".to_owned())
    }
}

/// Construct a genuine RFC 8878 Zstandard frame whose payload block has `Block_Type = 2`
/// (`Compressed_Block`: `Raw_Literals_Block` header + literal bytes + `Number_of_Sequences = 0`)
/// and a verified 32-bit `XXH64` content checksum (`payload.len() < 32`).
fn build_rfc8878_compressed_block_type2_frame(payload: &[u8]) -> Vec<u8> {
    assert!(
        payload.len() < 32,
        "compact 1-byte Raw_Literals_Block header expects < 32 bytes"
    );
    let lit_header = u8::try_from(payload.len() << 3).expect("fits u8");
    let block_body_len = 1usize + payload.len() + 1usize; // 1B lit_hdr + literals + 1B num_seq=0

    let mut frame = Vec::new();
    frame.extend_from_slice(&ZSTD_MAGIC);
    // FHD: FCS_Field_Size = 0 + Single_Segment_Flag = 1 (1-byte FCS) + Content_Checksum_Flag = 1 => 0x24
    frame.push(0x24);
    frame.push(u8::try_from(payload.len()).expect("1-byte FCS"));

    // Block_Header: Last_Block = 1, Block_Type = 2 (Compressed_Block), Block_Size = block_body_len
    let block_size_u32 = u32::try_from(block_body_len).expect("fits u21");
    let bh_u24 = 1_u32 | (2_u32 << 1) | (block_size_u32 << 3);
    let [bh0, bh1, bh2, _] = bh_u24.to_le_bytes();
    assert_eq!(
        (bh_u24 >> 1) & 0b11,
        2,
        "block header must encode Block_Type = 2"
    );
    frame.extend_from_slice(&[bh0, bh1, bh2]);
    frame.push(lit_header);
    frame.extend_from_slice(payload);
    frame.push(0x00); // Sequences_Section_Header: Number_of_Sequences = 0

    let cksum = zstd_content_checksum(payload);
    frame.extend_from_slice(&cksum.to_le_bytes());
    frame
}

#[tokio::test]
async fn test_rfc8878_block_type_2_zstd_decompress_and_v1_responses_roundtrip() {
    let json_body = br#"{"input":"hi"}"#;
    let compressed = build_rfc8878_compressed_block_type2_frame(json_body);

    let decoded =
        decompress_zstd_payload(&compressed).expect("decode RFC 8878 Compressed_Block (type=2)");
    assert_eq!(decoded, json_body);

    let cfg = ServeConfig {
        insecure_no_auth: true,
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(Arc::new(MockServeBackend), cfg));
    let app = build_router(state);

    let req = Request::builder()
        .method("POST")
        .uri("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_ENCODING, "zstd")
        .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from((
            [127, 0, 0, 1],
            41000,
        ))))
        .body(Body::from(compressed))
        .expect("build zstd /v1/responses request");

    let resp = app.oneshot(req).await.expect("execute /v1/responses");
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn test_cross_tenant_stream_control_isolation_and_pause_timeout_release() {
    let key_alpha = NamedApiKey::generate("tenant-alpha", 101).expect("alpha key");
    let key_beta = NamedApiKey::generate("tenant-beta", 202).expect("beta key");
    let secret_beta = key_beta.secret.clone();

    let cfg = ServeConfig {
        named_api_keys: vec![key_alpha, key_beta],
        ..ServeConfig::default()
    };
    let state = Arc::new(AppState::new(Arc::new(MockServeBackend), cfg));
    let sid = state.state_id();
    let stream_id = "cmpl-wave-opt-tenant-alpha-1";

    record_active_stream_started_scoped(
        stream_id,
        Some("req-alpha-1"),
        "flm-wave-opt-mock",
        Some(sid),
        Some("tenant-alpha"),
    );

    // Cross-tenant lookup and control by tenant-beta must be denied (None / 404).
    assert!(lookup_stream_entry_scoped(stream_id, sid, Some("tenant-beta")).is_none());
    assert!(
        apply_stream_control_action_scoped(
            stream_id,
            StreamControlAction::Cancel,
            sid,
            Some("tenant-beta"),
        )
        .is_none()
    );

    let app = build_router(Arc::clone(&state));
    let cross_req = Request::builder()
        .method("POST")
        .uri(names::PATH_V1_CHAT_COMPLETIONS_CONTROL)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, format!("Bearer {secret_beta}"))
        .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from((
            [127, 0, 0, 1],
            41001,
        ))))
        .body(Body::from(format!(
            r#"{{"request_id":"{stream_id}","action":"cancel"}}"#
        )))
        .expect("build cross-tenant control request");
    let cross_resp = app.oneshot(cross_req).await.expect("control response");
    assert_eq!(cross_resp.status(), StatusCode::NOT_FOUND);

    // Owning tenant-alpha pauses the stream, then bounded wait expires at request_deadline and cancels it.
    let paused_ack = apply_stream_control_action_scoped(
        stream_id,
        StreamControlAction::Pause,
        sid,
        Some("tenant-alpha"),
    )
    .expect("owner can pause");
    assert!(paused_ack.paused);

    let deadline = tokio::time::Instant::now() + Duration::from_millis(30);
    let can_continue =
        wait_if_stream_paused_or_cancelled_bounded(stream_id, deadline, || false).await;
    assert!(
        !can_continue,
        "paused stream exceeding request_deadline must abort cleanly"
    );

    let after_timeout =
        lookup_stream_entry_scoped(stream_id, sid, Some("tenant-alpha")).expect("owner lookup");
    assert!(!after_timeout.paused);
    assert!(after_timeout.cancelled);
}

#[tokio::test]
async fn test_ssrf_non_global_ip_rejection_and_outbound_transport_validation() {
    for blocked_url in [
        "http://127.0.0.1:8080/v1/models",
        "https://169.254.169.254/latest/meta-data",
        "https://metadata.google.internal/computeMetadata/v1",
        "https://[::ffff:93.184.216.34]:443/v1/models",
        "https://[64:ff9b::8.8.8.8]:443/v1/models",
        "https://198.18.0.10:443/v1/models",
        "http://0x7f000001:8080/v1/models",
    ] {
        let err = validate_remote_endpoint_ssrf(blocked_url)
            .await
            .expect_err("non-global/transition/metadata target must fail SSRF check");
        assert_eq!(
            err.http_status(),
            StatusCode::FORBIDDEN,
            "unexpected status for {blocked_url}: {err:?}"
        );
    }

    // Cleartext non-loopback cluster peer URL must be rejected unless allow_insecure_transport is true.
    let peer = ClusterPeerConfig {
        name: "remote-node".to_owned(),
        url: "http://example.com:8080".to_owned(),
        token_ref: None,
        tls_cert_fp: None,
        roles: ClusterPeerRoles::default(),
        layer_range: None,
    };
    let insecure_cfg = ServeConfig {
        cluster_peers: vec![peer.clone()],
        allow_insecure_transport: false,
        ..ServeConfig::default()
    };
    assert!(
        insecure_cfg.validate().is_err(),
        "cleartext non-loopback cluster peer must be rejected by validate_transport_url"
    );

    let explicit_allowed_cfg = ServeConfig {
        cluster_peers: vec![peer],
        allow_insecure_transport: true,
        ..ServeConfig::default()
    };
    assert!(explicit_allowed_cfg.validate().is_ok());

    // Verify CORS layer exposes x-flm-session and x-flm-cached-tokens on preflight/GET.
    let state = Arc::new(AppState::new(
        Arc::new(MockServeBackend),
        ServeConfig::default(),
    ));
    let app = build_router(state);
    let cors_req = Request::builder()
        .method("GET")
        .uri("/health")
        .header(
            header::ORIGIN,
            HeaderValue::from_static(names::ORIGIN_LOCALHOST),
        )
        .body(Body::empty())
        .expect("cors request");
    let cors_resp = app.oneshot(cors_req).await.expect("cors health response");
    let exposed = cors_resp
        .headers()
        .get(header::ACCESS_CONTROL_EXPOSE_HEADERS)
        .map(|v| {
            v.to_str()
                .expect("ASCII expose header")
                .to_ascii_lowercase()
        })
        .expect("expose headers");
    assert!(exposed.contains(names::HEADER_FLM_SESSION));
    assert!(exposed.contains(names::HEADER_FLM_CACHED_TOKENS));
}
