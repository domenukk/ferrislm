// verification-level: V5
//! `POST /v1/models/pull` and `POST /api/pull` both refuse with the same typed 501 and never
//! touch the model directory (`L84.E.2`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use flm_serve::{
    ErrorResponse, ServeConfig,
    backend::{InferenceBackend, ModelDescriptor},
    names,
    router::build_router,
    state::AppState,
};
use flm_testkit::MockBackend;
use tower::ServiceExt;

/// Model name reported by the mock and requested by the pull payloads.
const MODEL_NAME: &str = "pull-refusal-mock";
/// Upper bound for reading a response body.
const BODY_LIMIT: usize = 64 * 1024;
/// Weight shard written into the temp model directory.
const WEIGHT_FILE: &str = "model.safetensors";
/// Config written into the temp model directory.
const CONFIG_FILE: &str = "config.json";
/// Minimal `config.json` accepted by `flm_common::RawConfig`.
const CONFIG_JSON: &str = r#"{"model_type":"bailing_moe_v3","architectures":["BailingMoeV3ForCausalLM"],"hidden_size":8,"num_hidden_layers":1,"vocab_size":16,"num_attention_heads":1}"#;

/// Temp model directory removed on drop.
struct TempModelDir(PathBuf);

impl TempModelDir {
    fn create(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "flm_serve_models_pull_{tag}_{}_{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(WEIGHT_FILE), [0_u8; 1024])?;
        std::fs::write(dir.join(CONFIG_FILE), CONFIG_JSON)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }

    /// `relative path → size` listing, the invariant the pull refusals must preserve.
    fn listing(&self) -> Result<BTreeMap<String, u64>, Box<dyn std::error::Error>> {
        let mut out = BTreeMap::new();
        for entry in std::fs::read_dir(&self.0)? {
            let entry = entry?;
            out.insert(
                entry.file_name().to_string_lossy().into_owned(),
                entry.metadata()?.len(),
            );
        }
        Ok(out)
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            tracing::warn!(
                "failed to remove temp model dir {}: {err}",
                self.0.display()
            );
        }
    }
}

fn state_for(
    model_dir: &Path,
    api_key: Option<String>,
) -> Result<Arc<AppState>, Box<dyn std::error::Error>> {
    let descriptor = ModelDescriptor::from_model_dir(model_dir)?;
    let backend: Arc<dyn InferenceBackend> =
        Arc::new(MockBackend::new(MODEL_NAME).with_model_descriptor(descriptor));
    let config = ServeConfig {
        api_key,
        ..ServeConfig::default()
    };
    Ok(Arc::new(AppState::new(backend, config)))
}

async fn post_json(
    state: Arc<AppState>,
    path: &str,
    body: &str,
    bearer: Option<&str>,
) -> Result<(StatusCode, ErrorResponse), Box<dyn std::error::Error>> {
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(token) = bearer {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
    }
    let request = builder.body(Body::from(body.to_owned()))?;
    let response = build_router(state).oneshot(request).await?;
    let status = response.status();
    let bytes = to_bytes(response.into_body(), BODY_LIMIT).await?;
    let parsed: ErrorResponse = match serde_json::from_slice::<ErrorResponse>(&bytes) {
        Ok(resp) => resp,
        Err(err_obj) => match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(val) => {
                let msg = val
                    .get("error")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        format!(
                            "missing error field in JSON (object parse error: {err_obj}): {val}"
                        )
                    })?;
                ErrorResponse {
                    error: flm_serve::ErrorDetails {
                        message: msg.to_owned(),
                        r#type: "invalid_request_error".to_owned(),
                        param: None,
                        code: None,
                    },
                }
            }
            Err(err_val) => {
                return Err(format!(
                    "failed parsing JSON response (as ErrorResponse: {err_obj}, as Value: {err_val}): {}",
                    String::from_utf8_lossy(&bytes)
                )
                .into());
            }
        },
    };
    Ok((status, parsed))
}

#[tokio::test]
async fn test_both_pull_routes_refuse_identically_and_leave_models_dir_untouched()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TempModelDir::create("identical")?;
    let before = dir.listing()?;
    assert_eq!(
        before.len(),
        2,
        "fixture must contain exactly the two files written"
    );

    let payload = serde_json::json!({
        "name": MODEL_NAME,
        "model": MODEL_NAME,
        "stream": false
    })
    .to_string();

    let (openai_status, openai_err) = post_json(
        state_for(dir.path(), None)?,
        names::PATH_V1_MODELS_PULL,
        &payload,
        None,
    )
    .await?;
    let (ollama_status, ollama_err) = post_json(
        state_for(dir.path(), None)?,
        names::PATH_API_PULL,
        &payload,
        None,
    )
    .await?;

    assert_eq!(openai_status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(ollama_status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(openai_err.error.message, names::ERR_MSG_PULL_UNSUPPORTED);
    assert_eq!(openai_err.error.message, ollama_err.error.message);
    assert_eq!(openai_err.error.r#type, ollama_err.error.r#type);
    assert_eq!(openai_err.error.code, ollama_err.error.code);

    assert_eq!(
        dir.listing()?,
        before,
        "pull refusals must not touch the model directory"
    );
    Ok(())
}

#[tokio::test]
async fn test_v1_models_pull_refuses_regardless_of_body_shape()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TempModelDir::create("body_shapes")?;
    let before = dir.listing()?;
    let bodies = [
        "{}",
        r#"{"name":""}"#,
        r#"{"name":"../../etc/passwd"}"#,
        "not json at all",
    ];
    for body in bodies {
        let (status, err) = post_json(
            state_for(dir.path(), None)?,
            names::PATH_V1_MODELS_PULL,
            body,
            None,
        )
        .await?;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "body {body:?}");
        assert_eq!(
            err.error.message,
            names::ERR_MSG_PULL_UNSUPPORTED,
            "body {body:?}"
        );
    }
    assert_eq!(dir.listing()?, before);
    Ok(())
}

#[tokio::test]
async fn test_v1_models_pull_refuses_even_when_authenticated()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TempModelDir::create("authenticated")?;
    let before = dir.listing()?;
    let key = "pull-refusal-test-key";
    let payload = serde_json::json!({ "name": MODEL_NAME }).to_string();
    let (status, err) = post_json(
        state_for(dir.path(), Some(key.to_owned()))?,
        names::PATH_V1_MODELS_PULL,
        &payload,
        Some(key),
    )
    .await?;
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(err.error.message, names::ERR_MSG_PULL_UNSUPPORTED);
    assert_eq!(dir.listing()?, before);
    Ok(())
}
