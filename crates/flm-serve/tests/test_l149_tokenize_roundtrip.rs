// verification-level: V5
//! `L149.B.3`: `/tokenize` through the real runtime-backed router fails on text the `flm-tiny`
//! vocabulary cannot represent instead of encoding the missing byte as token `0`, and
//! `with_pieces` reports every piece.
//!
//! Before the fix `/tokenize` → `/detokenize` of `"Grüße 🦀"` returned `"Grü!e !"`: `flm-tiny`
//! has no symbol for byte `0x9F`, which the encoder silently mapped to token `0` (`!`).
#![cfg(test)]
#![forbid(unsafe_code)]

mod real_engine;

use std::path::Path;

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_engine::device::DevicePreference;
use serde_json::{Value, json};
use tower::ServiceExt;

const MODEL_NAME: &str = "flm-tiny";
const MODELS_DIR_FROM_MANIFEST: &str = "../../models";
const GPT2_BYTE_0X9F_SYMBOL: &str = "\u{0141}";
const TOKENIZE_URI: &str = "/tokenize";
const DETOKENIZE_URI: &str = "/detokenize";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_BYTES: usize = 1 << 20;
/// `ß` is `C3 9F` and `🦀` is `F0 9F A6 80`; staged `flm-tiny` has no symbol for `0x9F`.
const UNENCODABLE_TEXT: &str = "Grüße 🦀";
/// How the failure names the byte without a symbol.
const MISSING_BYTE_FRAGMENT: &str = "0x9F";
/// Text the `flm-tiny` vocabulary covers.
const ASCII_TEXT: &str = "Hello world";

fn stage_partial_vocab_tiny_model(dst_dir: &Path) -> Result<(), String> {
    let src_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(MODELS_DIR_FROM_MANIFEST)
        .join(MODEL_NAME);
    std::fs::create_dir_all(dst_dir).map_err(|err| format!("create staged dir: {err}"))?;
    for file_name in ["config.json", "generation_config.json", "model.safetensors"] {
        let copied = std::fs::copy(src_dir.join(file_name), dst_dir.join(file_name))
            .map_err(|err| format!("copy {file_name}: {err}"))?;
        assert!(copied > 0);
    }
    let raw_tok = std::fs::read(src_dir.join("tokenizer.json"))
        .map_err(|err| format!("read tokenizer.json: {err}"))?;
    let mut tok_json: Value =
        serde_json::from_slice(&raw_tok).map_err(|err| format!("parse tokenizer.json: {err}"))?;
    if let Some(vocab) = tok_json
        .get_mut("model")
        .and_then(|m| m.get_mut("vocab"))
        .and_then(Value::as_object_mut)
    {
        if vocab.contains_key(GPT2_BYTE_0X9F_SYMBOL) {
            assert!(
                vocab.remove(GPT2_BYTE_0X9F_SYMBOL).is_some(),
                "staged tokenizer.json must drop 0x9F ByteLevel symbol"
            );
        }
        assert!(
            !vocab.contains_key(GPT2_BYTE_0X9F_SYMBOL),
            "staged tokenizer.json must omit 0x9F ByteLevel symbol"
        );
    }
    let staged_bytes =
        serde_json::to_vec(&tok_json).map_err(|err| format!("encode tokenizer.json: {err}"))?;
    std::fs::write(dst_dir.join("tokenizer.json"), staged_bytes)
        .map_err(|err| format!("write tokenizer.json: {err}"))
}

async fn post(
    router: &axum::Router,
    uri: &str,
    body: &Value,
) -> Result<(StatusCode, Value), String> {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", CONTENT_TYPE_JSON)
        .body(Body::from(body.to_string()))
        .map_err(|err| format!("{uri}: build the request: {err}"))?;
    let response = router
        .clone()
        .oneshot(request)
        .await
        .map_err(|err| format!("{uri}: {err}"))?;
    let status = response.status();
    let raw = to_bytes(response.into_body(), MAX_BODY_BYTES)
        .await
        .map_err(|err| format!("{uri}: read the body: {err}"))?;
    let json = serde_json::from_slice(&raw).map_err(|err| {
        format!(
            "{uri}: the response is not JSON ({err}): {}",
            String::from_utf8_lossy(&raw)
        )
    })?;
    Ok((status, json))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tokenize_rejects_unencodable_text_and_reports_every_piece() -> Result<(), String> {
    let temp = tempfile::tempdir().expect("create temporary directory");
    let staged_model = temp.path().join(MODEL_NAME);
    let spill_dir = temp.path().join("spill");
    std::fs::create_dir_all(&spill_dir).map_err(|err| format!("create spill dir: {err}"))?;
    stage_partial_vocab_tiny_model(&staged_model)?;
    let router = real_engine::build_router_for(
        &staged_model,
        MODEL_NAME,
        DevicePreference::Cpu,
        &spill_dir,
    )?;

    let (status, body) = post(&router, TOKENIZE_URI, &json!({"content": UNENCODABLE_TEXT})).await?;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "unencodable text must fail with 400: {body}"
    );
    assert!(
        body.to_string().contains(MISSING_BYTE_FRAGMENT),
        "the failure must name the byte: {body}"
    );

    let (status, body) = post(
        &router,
        TOKENIZE_URI,
        &json!({"content": ASCII_TEXT, "with_pieces": true}),
    )
    .await?;
    assert_eq!(status, StatusCode::OK, "{body}");
    let tokens = body["tokens"].as_array().expect("tokens array");
    let pieces: String = tokens
        .iter()
        .map(|token| token["piece"].as_str().expect("piece string"))
        .collect();
    assert_eq!(pieces, ASCII_TEXT);

    let ids: Vec<Value> = tokens.iter().map(|token| token["id"].clone()).collect();
    let (status, body) = post(&router, DETOKENIZE_URI, &json!({"tokens": ids})).await?;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["content"], ASCII_TEXT);
    Ok(())
}
