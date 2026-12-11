//! Shared asset-path, WAV/PCM metric, and HTTP/SSE test helpers for Track L208 integration tests.

use std::path::{Path, PathBuf};

use axum::{
    Router,
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_serve::api::dto::ChatCompletionChunk;
use serde::Serialize;
use tower::ServiceExt;

pub(crate) const SPEECH_DISPATCHER_WAV: &str =
    "/usr/share/sounds/speech-dispatcher/dummy-message.wav";
pub(crate) const AUDIO_SPEECH_PATH: &str = "/v1/audio/speech";
const BODY_LIMIT_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const WAV_HEADER_LEN: usize = 44;

#[derive(Serialize)]
pub(crate) struct SpeechWirePayload {
    pub(crate) model: String,
    pub(crate) input: String,
    pub(crate) voice: String,
    pub(crate) response_format: Option<String>,
    pub(crate) rvq_tokens: Option<Vec<Vec<u32>>>,
}

pub(crate) fn staged_assets_root() -> Option<PathBuf> {
    std::env::var_os("FLM_L208_ASSETS_DIR").map(PathBuf::from)
}

pub(crate) fn staged_codec_dir(sub: &str) -> PathBuf {
    staged_assets_root().map_or_else(PathBuf::new, |r| r.join(sub))
}

pub(crate) fn repo_models_root() -> PathBuf {
    std::env::var_os("FLM_MODELS_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models"),
        PathBuf::from,
    )
}

pub(crate) fn pcm_rms_and_finite(samples: &[f32]) -> (f32, bool) {
    let mut sum_sq = 0.0_f64;
    let mut all_finite = !samples.is_empty();
    for &s in samples {
        if !s.is_finite() {
            all_finite = false;
        }
        sum_sq += f64::from(s) * f64::from(s);
    }
    let count = u32::try_from(samples.len()).map_or(1.0_f64, f64::from);
    let rms_f64 = (sum_sq / count.max(1.0)).sqrt();
    let rms = flm_common::sampling::f64_to_f32_lossy(rms_f64, 0.0);
    (rms, all_finite)
}

pub(crate) fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

pub(crate) fn parse_wav_sample_rate_hz(wav: &[u8]) -> u32 {
    assert!(wav.len() >= WAV_HEADER_LEN, "WAV shorter than 44B header");
    assert_eq!(wav.get(0..4), Some(b"RIFF".as_slice()));
    assert_eq!(wav.get(8..12), Some(b"WAVE".as_slice()));
    let sr_bytes = wav.get(24..28).expect("sample_rate bytes");
    u32::from_le_bytes([sr_bytes[0], sr_bytes[1], sr_bytes[2], sr_bytes[3]])
}

pub(crate) async fn post_typed_json<T: Serialize + Sync>(
    app: Router,
    uri: &str,
    payload: &T,
) -> (StatusCode, Vec<u8>) {
    let raw = serde_json::to_vec(payload).expect("serialize request");
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(raw))
        .expect("build POST request");
    let resp = app.oneshot(req).await.expect("execute request");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), BODY_LIMIT_BYTES)
        .await
        .expect("read response body");
    (status, bytes.to_vec())
}

pub(crate) async fn get_bytes(app: Router, uri: &str) -> (StatusCode, Vec<u8>) {
    let req = Request::builder()
        .method("GET")
        .uri(uri)
        .body(Body::empty())
        .expect("build GET request");
    let resp = app.oneshot(req).await.expect("execute GET");
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), BODY_LIMIT_BYTES)
        .await
        .expect("read GET body");
    (status, bytes.to_vec())
}

pub(crate) fn parse_sse_chunks(body_bytes: &[u8]) -> (Vec<ChatCompletionChunk>, bool) {
    let text = String::from_utf8(body_bytes.to_vec()).expect("SSE UTF-8");
    let mut chunks = Vec::new();
    let mut saw_done = false;
    for line in text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        let trimmed = data.trim();
        if trimmed == "[DONE]" {
            saw_done = true;
            continue;
        }
        if !trimmed.is_empty() {
            let chunk: ChatCompletionChunk =
                serde_json::from_str(trimmed).expect("parse SSE ChatCompletionChunk");
            chunks.push(chunk);
        }
    }
    (chunks, saw_done)
}

#[cfg(unix)]
pub(crate) fn symlink_file(src: &Path, dst: &Path) {
    std::os::unix::fs::symlink(src, dst).expect("symlink safetensors");
}

#[cfg(not(unix))]
pub(crate) fn symlink_file(src: &Path, dst: &Path) {
    std::fs::copy(src, dst).expect("copy safetensors");
}
