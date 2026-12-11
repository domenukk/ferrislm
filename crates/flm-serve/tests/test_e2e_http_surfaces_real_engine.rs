// verification-level: V5
//! `L149.E.1`: the HTTP surfaces answer a known fact on every local checkpoint, on CPU and Vulkan.
//!
//! Each row serves the checkpoint through the production router over a runtime-backed engine
//! (`support/real_engine.rs`) and asks the question three times with greedy sampling: `OpenAI`
//! `/v1/chat/completions` without and with streaming, then the Ollama `/api/chat` stream. The
//! answer must name the fact and leak no template, role, tool or think tags; every request must
//! stop on its own (`finish_reason` / `done_reason` `stop`); the streams must end with
//! `data: [DONE]` and a `"done": true` object; and all three answers must be identical.
//! Checkpoints are discovered by `flm_testkit::e2e_models`; set `FLM_E2E_REQUIRE_MODELS=1` to
//! fail when none is present. Real checkpoints need an optimised build:
//! `cargo test --release -p flm-serve --test test_e2e_http_surfaces_real_engine`.
#![cfg(test)]
#![forbid(unsafe_code)]

mod real_engine;

use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_engine::device::{DevicePreference, select_compute_device};
use flm_testkit::e2e_models::{
    E2eBackend, E2eMatrix, E2eModel, ENV_E2E_MODELS, ENV_E2E_MODELS_DIR, FACT_ANSWER,
    FACT_MAX_TOKENS, FACT_PROMPT, check_repeatable,
};
use real_engine::build_router_for;
use serde::Deserialize;
use serde_json::{Value, json};
use tower::ServiceExt;

const ENTRY_POINT: &str = "flm serve (OpenAI + Ollama)";
const OPENAI_CHAT_URI: &str = "/v1/chat/completions";
const OLLAMA_CHAT_URI: &str = "/api/chat";
const CONTENT_TYPE_JSON: &str = "application/json";
const MAX_BODY_BYTES: usize = 1 << 20;
const SSE_DATA_PREFIX: &str = "data: ";
const SSE_DONE: &str = "[DONE]";
/// `finish_reason` / `done_reason` of a generation that ended on an end-of-turn token.
const REASON_STOP: &str = "stop";
const FIXTURE_MANIFEST_FILE: &str = "fixture_manifest.json";
const DEFAULT_COMPACT_CHECKPOINT_REL: &str = "../../models/qwen3.5-0.8b";
const DEFAULT_COMPACT_MODEL_NAME: &str = "qwen3.5-0.8b";
const TOKENIZER_FILE: &str = "tokenizer.json";
const SAFETENSORS_EXT: &str = "safetensors";
const MAX_CPU_REF_WEIGHT_BYTES: u64 = 256 * 1024 * 1024;
const RAW_PIECE_MARKERS: [char; 3] = ['\u{FFFD}', '\u{0120}', '\u{2581}'];

const fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct TokenizerAddedTokens {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    #[serde(default = "default_true")]
    special: bool,
}

async fn post(router: &Router, uri: &str, body: &Value) -> Result<String, String> {
    let request = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", CONTENT_TYPE_JSON)
        .body(Body::from(body.to_string()))
        .map_err(|err| format!("build the {uri} request: {err}"))?;
    let response = router
        .clone()
        .oneshot(request)
        .await
        .map_err(|err| format!("request failed: {err}"))?;
    let status = response.status();
    let raw = to_bytes(response.into_body(), MAX_BODY_BYTES)
        .await
        .map_err(|err| format!("read the {uri} body: {err}"))?;
    let text =
        String::from_utf8(raw.to_vec()).map_err(|err| format!("{uri} body is not UTF-8: {err}"))?;
    if status == StatusCode::OK {
        Ok(text)
    } else {
        Err(format!("{uri} answered {status}: {text}"))
    }
}

fn parse(label: &str, text: &str) -> Result<Value, String> {
    serde_json::from_str(text).map_err(|err| format!("{label} is not JSON ({err}): {text}"))
}

fn expect_stop(label: &str, reason: Option<&Value>) -> Result<(), String> {
    match reason {
        Some(reason) if reason.as_str() == Some(REASON_STOP) => Ok(()),
        Some(reason) => Err(format!("{label} is {reason}, expected {REASON_STOP:?}")),
        None => Err(format!("{label} is missing, expected {REASON_STOP:?}")),
    }
}

fn openai_body_for_name(model_name: &str, stream: bool) -> Value {
    json!({
        "model": model_name,
        "messages": [{"role": "user", "content": FACT_PROMPT}],
        "max_tokens": FACT_MAX_TOKENS,
        "temperature": 0.0,
        "stream": stream,
    })
}

async fn openai_chat_by_name(router: &Router, model_name: &str) -> Result<String, String> {
    let label = "OpenAI chat completion";
    let response = parse(
        label,
        &post(
            router,
            OPENAI_CHAT_URI,
            &openai_body_for_name(model_name, false),
        )
        .await?,
    )?;
    expect_stop(
        "OpenAI finish_reason",
        response.pointer("/choices/0/finish_reason"),
    )?;
    response
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("{label} has no assistant content: {response}"))
}

async fn openai_chat_stream_by_name(router: &Router, model_name: &str) -> Result<String, String> {
    let text = post(
        router,
        OPENAI_CHAT_URI,
        &openai_body_for_name(model_name, true),
    )
    .await?;
    let events: Vec<&str> = text
        .lines()
        .filter_map(|line| line.strip_prefix(SSE_DATA_PREFIX))
        .collect();
    let Some((&SSE_DONE, chunks)) = events.split_last() else {
        return Err(format!(
            "OpenAI stream does not end with data: {SSE_DONE}: {text}"
        ));
    };
    let mut answer = String::new();
    let mut finish_reason = None;
    for chunk in chunks {
        let chunk = parse("OpenAI stream chunk", chunk)?;
        let choices = chunk.get("choices").and_then(Value::as_array);
        for choice in choices.into_iter().flatten() {
            if let Some(piece) = choice.pointer("/delta/content").and_then(Value::as_str) {
                answer.push_str(piece);
            }
            if let Some(reason) = choice
                .get("finish_reason")
                .filter(|reason| !reason.is_null())
            {
                finish_reason = Some(reason.clone());
            }
        }
    }
    expect_stop("OpenAI stream finish_reason", finish_reason.as_ref())?;
    Ok(answer)
}

async fn ollama_chat_stream_by_name(router: &Router, model_name: &str) -> Result<String, String> {
    let body = json!({
        "model": model_name,
        "messages": [{"role": "user", "content": FACT_PROMPT}],
        "stream": true,
        "options": {"temperature": 0.0, "num_predict": FACT_MAX_TOKENS},
    });
    let text = post(router, OLLAMA_CHAT_URI, &body).await?;
    let objects = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| parse("Ollama stream object", line))
        .collect::<Result<Vec<_>, _>>()?;
    let Some((last, _)) = objects.split_last() else {
        return Err("the Ollama stream is empty".to_owned());
    };
    if last.get("done").and_then(Value::as_bool) != Some(true) {
        return Err(format!(
            "the Ollama stream does not end with \"done\": true: {text}"
        ));
    }
    expect_stop("Ollama done_reason", last.get("done_reason"))?;
    Ok(objects
        .iter()
        .filter_map(|object| object.pointer("/message/content").and_then(Value::as_str))
        .collect())
}

async fn run_row(
    model: &E2eModel,
    backend: E2eBackend,
    spill_dir: &Path,
) -> Result<String, String> {
    let device = match backend {
        E2eBackend::Cpu => DevicePreference::Cpu,
        E2eBackend::Vulkan => DevicePreference::Vulkan,
    };
    let router = build_router_for(model.dir(), model.name(), device, spill_dir)?;
    let answer = openai_chat_by_name(&router, model.name()).await?;
    model.check_answer(&answer)?;
    check_repeatable(
        &answer,
        &openai_chat_stream_by_name(&router, model.name()).await?,
    )?;
    check_repeatable(
        &answer,
        &ollama_chat_stream_by_name(&router, model.name()).await?,
    )?;
    Ok(answer)
}

fn checkpoint_weight_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0_u64;
    for entry in entries {
        let Ok(entry) = entry else { continue };
        if entry
            .path()
            .extension()
            .is_some_and(|ext| ext == SAFETENSORS_EXT)
            && let Ok(meta) = entry.metadata()
        {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

fn check_answer_for_dir(model_dir: &Path, answer: &str) -> Result<(), String> {
    let tok_path = model_dir.join(TOKENIZER_FILE);
    let raw = fs::read(&tok_path).map_err(|err| format!("read {}: {err}", tok_path.display()))?;
    let parsed: TokenizerAddedTokens = serde_json::from_slice(&raw)
        .map_err(|err| format!("parse {}: {err}", tok_path.display()))?;
    for tok in parsed.added_tokens {
        if tok.special && !tok.content.trim().is_empty() && answer.contains(tok.content.as_str()) {
            return Err(format!("leaked {:?} into {answer:?}", tok.content));
        }
    }
    if let Some(raw_piece) = RAW_PIECE_MARKERS.iter().find(|c| answer.contains(**c)) {
        return Err(format!("raw tokenizer piece {raw_piece:?} in {answer:?}"));
    }
    if !answer.to_lowercase().contains(&FACT_ANSWER.to_lowercase()) {
        return Err(format!("{answer:?} does not name {FACT_ANSWER:?}"));
    }
    Ok(())
}

fn default_compact_checkpoint_dir() -> Option<PathBuf> {
    if std::env::var_os(ENV_E2E_MODELS_DIR).is_some() || std::env::var_os(ENV_E2E_MODELS).is_some()
    {
        return None;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(DEFAULT_COMPACT_CHECKPOINT_REL);
    (dir.join(TOKENIZER_FILE).is_file() && checkpoint_weight_bytes(&dir) > 0).then_some(dir)
}

fn probe_vulkan() -> Result<(), String> {
    select_compute_device(DevicePreference::Vulkan)
        .map(drop)
        .map_err(|err| err.to_string())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_surfaces_answer_on_every_local_checkpoint_and_backend() {
    let mut matrix = E2eMatrix::new(ENTRY_POINT);
    let models: Vec<E2eModel> = matrix
        .models()
        .unwrap_or_else(|err| panic!("{err}"))
        .into_iter()
        .filter(|m| !m.dir().join(FIXTURE_MANIFEST_FILE).is_file())
        .collect();
    let backends = matrix
        .backends(probe_vulkan())
        .unwrap_or_else(|err| panic!("{err}"));
    for model in &models {
        let weight_bytes = checkpoint_weight_bytes(model.dir());
        for &backend in &backends {
            if backend == E2eBackend::Cpu && weight_bytes > MAX_CPU_REF_WEIGHT_BYTES {
                continue;
            }
            let spill = tempfile::tempdir().expect("create the spill directory");
            let started = Instant::now();
            let outcome = run_row(model, backend, spill.path()).await;
            matrix.record(model, backend, started, outcome);
        }
    }
    if models.is_empty()
        && backends.contains(&E2eBackend::Vulkan)
        && let Some(compact_dir) = default_compact_checkpoint_dir()
    {
        let spill = tempfile::tempdir().expect("create compact spill directory");
        let router = build_router_for(
            &compact_dir,
            DEFAULT_COMPACT_MODEL_NAME,
            DevicePreference::Vulkan,
            spill.path(),
        )
        .unwrap_or_else(|err| panic!("compact Vulkan router failed: {err}"));
        let answer = openai_chat_by_name(&router, DEFAULT_COMPACT_MODEL_NAME)
            .await
            .unwrap_or_else(|err| panic!("compact OpenAI chat failed: {err}"));
        check_answer_for_dir(&compact_dir, &answer)
            .unwrap_or_else(|err| panic!("compact OpenAI answer validation failed: {err}"));
        let sse = openai_chat_stream_by_name(&router, DEFAULT_COMPACT_MODEL_NAME)
            .await
            .unwrap_or_else(|err| panic!("compact OpenAI stream failed: {err}"));
        check_repeatable(&answer, &sse)
            .unwrap_or_else(|err| panic!("compact OpenAI stream repeatability failed: {err}"));
        let ollama = ollama_chat_stream_by_name(&router, DEFAULT_COMPACT_MODEL_NAME)
            .await
            .unwrap_or_else(|err| panic!("compact Ollama stream failed: {err}"));
        check_repeatable(&answer, &ollama)
            .unwrap_or_else(|err| panic!("compact Ollama stream repeatability failed: {err}"));
    }
    let report = matrix.finish().unwrap_or_else(|err| panic!("{err}"));
    println!("{report}");
}
