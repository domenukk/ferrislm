// verification-level: V5
//! `/api/tags` and `/api/show` render real on-disk metadata from the backend's
//! [`ModelDescriptor`] and omit/empty every unknown field (`L84.E.3`).
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    fs::File,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode, header},
};
use flm_serve::{
    OllamaShowResponse, OllamaTagsResponse, ServeConfig,
    api::ollama::format_iso8601,
    backend::{ChatTemplateStyle, InferenceBackend, ModelDescriptor, ModelFormat},
    names,
    router::build_router,
    state::AppState,
};
use flm_testkit::MockBackend;
use flm_tokenizer::chat_template::markers;
use tower::ServiceExt;

/// Model name reported by the mock.
const MODEL_NAME: &str = "tags-metadata-mock";
/// Upper bound for reading a response body.
const BODY_LIMIT: usize = 256 * 1024;
/// First weight shard and its exact size.
const SHARD_A: (&str, usize) = ("model-00001-of-00002.safetensors", 4096);
/// Second weight shard and its exact size.
const SHARD_B: (&str, usize) = ("model-00002-of-00002.safetensors", 1536);
/// `config.json` with a Bailing topology and an affine 4-bit quantization block.
const CONFIG_JSON: &str = r#"{"model_type":"bailing_moe_v3","architectures":["BailingMoeV3ForCausalLM"],"hidden_size":8,"num_hidden_layers":1,"vocab_size":16,"num_attention_heads":1,"quantization":{"group_size":64,"bits":4,"mode":"affine"}}"#;
/// License text written to `LICENSE`.
const LICENSE_TEXT: &str = "Test License 1.0\n";
/// Modification time (seconds since the epoch) given to every file except the newest shard.
const OLDER_MTIME_SECS: u64 = 1_600_000_000;
/// Newest modification time in the fixture (given to the second shard).
const NEWEST_MTIME_SECS: u64 = 1_700_000_000;

/// Temp model directory removed on drop.
struct TempModelDir(PathBuf);

impl TempModelDir {
    fn create(tag: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "flm_serve_ollama_tags_{tag}_{}_{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir)?;
        let older = UNIX_EPOCH + Duration::from_secs(OLDER_MTIME_SECS);
        let newest = UNIX_EPOCH + Duration::from_secs(NEWEST_MTIME_SECS);
        write_with_mtime(&dir.join(SHARD_A.0), &vec![1_u8; SHARD_A.1], older)?;
        write_with_mtime(&dir.join(SHARD_B.0), &vec![2_u8; SHARD_B.1], newest)?;
        write_with_mtime(
            &dir.join(names::MODEL_FILE_CONFIG_JSON),
            CONFIG_JSON.as_bytes(),
            older,
        )?;
        write_with_mtime(
            &dir.join(names::MODEL_LICENSE_FILE_NAMES[0]),
            LICENSE_TEXT.as_bytes(),
            older,
        )?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn newest_mtime(&self) -> Result<SystemTime, Box<dyn std::error::Error>> {
        let mut newest = UNIX_EPOCH;
        for entry in std::fs::read_dir(&self.0)? {
            let modified = entry?.metadata()?.modified()?;
            if modified > newest {
                newest = modified;
            }
        }
        Ok(newest)
    }

    fn total_size(&self) -> Result<u64, Box<dyn std::error::Error>> {
        let mut total = 0_u64;
        for entry in std::fs::read_dir(&self.0)? {
            total = total.saturating_add(entry?.metadata()?.len());
        }
        Ok(total)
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

fn write_with_mtime(
    path: &Path,
    bytes: &[u8],
    mtime: SystemTime,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::write(path, bytes)?;
    File::options()
        .write(true)
        .open(path)?
        .set_modified(mtime)?;
    Ok(())
}

fn state_with(descriptor: ModelDescriptor) -> Arc<AppState> {
    let backend: Arc<dyn InferenceBackend> = Arc::new(
        MockBackend::new(MODEL_NAME)
            .with_chat_template_style(ChatTemplateStyle::Bailing)
            .with_model_descriptor(descriptor),
    );
    Arc::new(AppState::new(backend, ServeConfig::default()))
}

async fn get_tags(state: &Arc<AppState>) -> Result<OllamaTagsResponse, Box<dyn std::error::Error>> {
    let request = Request::builder()
        .method("GET")
        .uri(names::PATH_API_TAGS)
        .body(Body::empty())?;
    let response = build_router(Arc::clone(state)).oneshot(request).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), BODY_LIMIT).await?;
    Ok(serde_json::from_slice(&bytes)?)
}

async fn post_show(
    state: &Arc<AppState>,
) -> Result<(OllamaShowResponse, serde_json::Value), Box<dyn std::error::Error>> {
    let payload = serde_json::json!({ "name": MODEL_NAME }).to_string();
    let request = Request::builder()
        .method("POST")
        .uri(names::PATH_API_SHOW)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload))?;
    let response = build_router(Arc::clone(state)).oneshot(request).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), BODY_LIMIT).await?;
    let raw: serde_json::Value = serde_json::from_slice(&bytes)?;
    Ok((serde_json::from_slice(&bytes)?, raw))
}

#[tokio::test]
async fn test_tags_render_real_size_digest_and_newest_mtime()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TempModelDir::create("tags")?;
    let expected_size = dir.total_size()?;
    let expected_mtime = dir.newest_mtime()?;
    assert_eq!(
        expected_mtime,
        UNIX_EPOCH + Duration::from_secs(NEWEST_MTIME_SECS),
        "fixture mtimes must be set as requested"
    );
    let state = state_with(ModelDescriptor::from_model_dir(dir.path())?);

    let first = get_tags(&state).await?;
    let second = get_tags(&state).await?;
    assert_eq!(first.models.len(), 1);
    let tag = first.models.first().ok_or("missing model tag")?;
    let again = second.models.first().ok_or("missing model tag")?;

    assert_eq!(tag.name, format!("{MODEL_NAME}{}", names::TAG_LATEST));
    assert_eq!(tag.size, Some(expected_size));
    assert_eq!(
        tag.size,
        Some(
            u64::try_from(SHARD_A.1 + SHARD_B.1)?
                + u64::try_from(CONFIG_JSON.len())?
                + u64::try_from(LICENSE_TEXT.len())?
        )
    );
    assert_eq!(
        tag.modified_at.as_deref(),
        Some(format_iso8601(expected_mtime).as_str())
    );
    let digest = tag
        .digest
        .as_deref()
        .ok_or("digest must be present for an on-disk model")?;
    assert!(digest.starts_with(names::DIGEST_PREFIX_SHA256));
    assert_eq!(digest.len(), names::DIGEST_PREFIX_SHA256.len() + 64);
    assert_eq!(
        tag.digest, again.digest,
        "digest must be stable across requests"
    );
    assert_eq!(tag, again, "tags payload must be stable across requests");

    assert_eq!(tag.details.format, ModelFormat::Safetensors.wire_name());
    assert_eq!(tag.details.family, "bailing_moe_v3");
    assert_eq!(tag.details.families, vec!["bailing_moe_v3".to_owned()]);
    assert_eq!(tag.details.quantization_level, "affine-4bit");
    assert!(
        tag.details.parameter_size.is_empty(),
        "no parameter-count helper exists, so the size label must stay empty"
    );
    Ok(())
}

#[tokio::test]
async fn test_digest_changes_when_a_shard_is_rewritten() -> Result<(), Box<dyn std::error::Error>> {
    let dir = TempModelDir::create("digest")?;
    let before = ModelDescriptor::from_model_dir(dir.path())?;
    write_with_mtime(
        &dir.path().join(SHARD_B.0),
        &vec![3_u8; SHARD_B.1 + 1],
        UNIX_EPOCH + Duration::from_secs(NEWEST_MTIME_SECS + 1),
    )?;
    let after = ModelDescriptor::from_model_dir(dir.path())?;
    assert_ne!(before.digest, after.digest);
    assert_ne!(before.size_bytes, after.size_bytes);
    assert!(after.modified_at > before.modified_at);
    Ok(())
}

#[tokio::test]
async fn test_show_renders_descriptor_and_declared_template()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = TempModelDir::create("show")?;
    let state = state_with(ModelDescriptor::from_model_dir(dir.path())?);
    let (show, raw) = post_show(&state).await?;

    assert_eq!(show.license, LICENSE_TEXT);
    assert!(show.modelfile.contains(MODEL_NAME));
    assert!(
        show.template.contains(markers::ROLE_START),
        "{}",
        show.template
    );
    assert!(show.template.contains("{{ .Prompt }}"), "{}", show.template);
    assert!(
        show.parameters.contains(markers::ROLE_BLOCK_END),
        "{}",
        show.parameters
    );
    assert_eq!(show.details.family, "bailing_moe_v3");
    assert_eq!(show.details.quantization_level, "affine-4bit");
    assert_eq!(
        raw.pointer("/model_info/general.architecture")
            .and_then(serde_json::Value::as_str),
        Some("bailing_moe_v3")
    );
    assert!(
        raw.pointer("/model_info/general.parameter_count").is_none(),
        "unknown parameter count must be omitted, not defaulted"
    );
    Ok(())
}

#[tokio::test]
async fn test_unknown_descriptor_omits_and_empties_metadata()
-> Result<(), Box<dyn std::error::Error>> {
    let state = state_with(ModelDescriptor::unknown());

    let request = Request::builder()
        .method("GET")
        .uri(names::PATH_API_TAGS)
        .body(Body::empty())?;
    let response = build_router(Arc::clone(&state)).oneshot(request).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), BODY_LIMIT).await?;
    let raw: serde_json::Value = serde_json::from_slice(&bytes)?;
    let model = raw
        .pointer("/models/0")
        .ok_or("tags payload must list the served model")?;
    for absent in ["size", "digest", "modified_at"] {
        assert!(
            model.get(absent).is_none(),
            "unknown `{absent}` must be omitted from the wire, got {model}"
        );
    }
    let details = model.get("details").ok_or("details must be present")?;
    for empty in ["format", "family", "parameter_size", "quantization_level"] {
        assert_eq!(
            details.get(empty).and_then(serde_json::Value::as_str),
            Some(""),
            "unknown `{empty}` must be an empty string"
        );
    }
    assert_eq!(
        details
            .get("families")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(0)
    );

    let (show, raw_show) = post_show(&state).await?;
    assert_eq!(show.license, "");
    assert_eq!(show.details.family, "");
    assert!(
        raw_show
            .pointer("/model_info/general.architecture")
            .is_none(),
        "unknown family must not be reported as an architecture"
    );
    assert!(
        show.template.contains(markers::ROLE_START),
        "template still follows the declared style even without on-disk metadata"
    );
    Ok(())
}
