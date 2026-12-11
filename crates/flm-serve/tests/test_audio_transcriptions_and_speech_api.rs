// verification-level: V5
//! Acceptance test for `L115.C.4` and `L115.C.2`: `POST /v1/audio/transcriptions`,
//! `POST /v1/audio/speech`, and `POST /api/create` end-to-end round-trips on `flm-serve`.
#![cfg(test)]

use std::sync::Arc;

use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use flm_serve::{ServeConfig, router::build_router, state::AppState};
use flm_testkit::MockBackend;
use tower::ServiceExt;

#[tokio::test]
async fn test_audio_transcriptions_and_speech_and_ollama_create_round_trip() {
    let state = Arc::new(AppState::new(
        Arc::new(MockBackend::with_responses(
            "test-model",
            vec!["Hello ferrislm multimodal audio!".to_owned()],
        )),
        ServeConfig::default(),
    ));
    let app = build_router(state);

    // 1. POST /v1/audio/transcriptions
    let transcribe_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "whisper-1",
                "prompt": "Hello ferrislm multimodal audio!",
                "audio_base64": "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA="
            })
            .to_string(),
        ))
        .unwrap();
    let transcribe_resp = app.clone().oneshot(transcribe_req).await.unwrap();
    assert_eq!(transcribe_resp.status(), StatusCode::OK);
    let transcribe_bytes = axum::body::to_bytes(transcribe_resp.into_body(), 65536)
        .await
        .unwrap();
    let transcribe_json: serde_json::Value = serde_json::from_slice(&transcribe_bytes).unwrap();
    assert_eq!(
        transcribe_json
            .get("text")
            .and_then(serde_json::Value::as_str),
        Some("Hello ferrislm multimodal audio!")
    );

    // 2. POST /v1/audio/speech (routes tts-1 to PocketTtsModel when present on disk, or honest 503 when unloaded)
    let speech_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "tts-1",
                "input": "Synthesize speech on ferrislm.",
                "voice": "alloy"
            })
            .to_string(),
        ))
        .unwrap();
    let speech_resp = app.clone().oneshot(speech_req).await.unwrap();
    if flm_model::PocketTtsModel::global_or_load_default().is_some() {
        assert_eq!(speech_resp.status(), StatusCode::OK);
        assert_eq!(
            speech_resp
                .headers()
                .get(header::CONTENT_TYPE)
                .map(http::HeaderValue::as_bytes),
            Some(b"audio/wav".as_slice())
        );
        let wav_bytes = axum::body::to_bytes(speech_resp.into_body(), 1_048_576)
            .await
            .unwrap();
        assert!(wav_bytes.starts_with(b"RIFF"));
        assert_eq!(&wav_bytes[8..12], b"WAVE");
    } else {
        assert_eq!(speech_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let err_bytes = axum::body::to_bytes(speech_resp.into_body(), 65_536)
            .await
            .unwrap();
        let err_json: serde_json::Value = serde_json::from_slice(&err_bytes).unwrap();
        assert_eq!(err_json["error"]["code"], "tts_model_not_loaded");
    }

    let unsupported_tts_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "nonexistent-tts-v99",
                "input": "Hello",
                "voice": "alloy"
            })
            .to_string(),
        ))
        .unwrap();
    let unsupported_tts_resp = app.clone().oneshot(unsupported_tts_req).await.unwrap();
    assert_eq!(
        unsupported_tts_resp.status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // 3. POST /api/create (Modelfile)
    let create_req = Request::builder()
        .method("POST")
        .uri("/api/create")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "name": "custom-ferrislm:latest",
                "modelfile": "FROM edge0-8b\nSYSTEM \"Fast edge assistant\"\nQUANTIZE q4_k\nPARAMETER temperature 0.3"
            })
            .to_string(),
        ))
        .unwrap();
    let create_resp = app.oneshot(create_req).await.unwrap();
    assert_eq!(create_resp.status(), StatusCode::OK);
    let create_bytes = axum::body::to_bytes(create_resp.into_body(), 65536)
        .await
        .unwrap();
    let create_json: serde_json::Value = serde_json::from_slice(&create_bytes).unwrap();
    assert_eq!(
        create_json
            .get("status")
            .and_then(serde_json::Value::as_str),
        Some("success")
    );
    assert_eq!(
        create_json.get("from").and_then(serde_json::Value::as_str),
        Some("edge0-8b")
    );
}

#[derive(Debug)]
struct FailingTranscriptionBackend;

impl flm_serve::InferenceBackend for FailingTranscriptionBackend {
    fn model_name(&self) -> &'static str {
        "failing-stt-model"
    }

    fn chat_template_style(
        &self,
    ) -> Result<flm_serve::backend::ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError>
    {
        Ok(flm_serve::backend::ChatTemplateStyle::Bailing)
    }

    fn model_descriptor(&self) -> flm_serve::backend::ModelDescriptor {
        flm_serve::backend::ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        None
    }

    fn adapter_name(&self) -> String {
        String::new()
    }

    fn encode(&self, _prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        Ok(vec![1, 2])
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok("decoded".to_owned())
    }

    fn default_gen_config(&self) -> flm_common::GenerationConfig {
        flm_common::GenerationConfig::default()
    }

    fn generate_stream(
        &self,
        _prompt: &str,
        _config: Option<&flm_common::GenerationConfig>,
        _max_tokens: Option<usize>,
        _seed: Option<u64>,
        _greedy: bool,
        on_token: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let _keep_going = on_token("partial transcript before crash", 1)?;
        Err("simulated mid-stream backend failure".to_owned())
    }
}

#[tokio::test]
async fn test_l167_a2_mounted_rvq_speech_vocoder_and_transcription_error_propagation() {
    use std::collections::BTreeMap;

    use flm_common::{DType, Shape};
    use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors};

    // 1. Build a SafeTensors checkpoint containing `speech_vocoder.rvq.0.weight` ([4, 4])
    //    and `speech_vocoder.upsample_conv.weight` ([16, 4]) (`upsample_stride = 16`).
    let dir = tempfile::tempdir().unwrap();
    let st_path = dir.path().join("vocoder.safetensors");
    let rvq_vals: Vec<f32> = (0..16)
        .map(|i| if (4..8).contains(&i) { 0.75 } else { 0.1 })
        .collect();
    let rvq_bytes: Vec<u8> = rvq_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let conv_vals: Vec<f32> = vec![0.25_f32; 16 * 4];
    let conv_bytes: Vec<u8> = conv_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let declared = vec![
        DeclaredTensor::new(
            "speech_vocoder.rvq.0.weight".to_owned(),
            DType::F32,
            Shape::from([4, 4]),
        )
        .unwrap(),
        DeclaredTensor::new(
            "speech_vocoder.upsample_conv.weight".to_owned(),
            DType::F32,
            Shape::from([16, 4]),
        )
        .unwrap(),
    ];
    let mut writer =
        AtomicFileSafeTensorsWriter::create(&st_path, declared, BTreeMap::new()).unwrap();
    writer
        .write_tensor("speech_vocoder.rvq.0.weight", &rvq_bytes)
        .unwrap();
    writer
        .write_tensor("speech_vocoder.upsample_conv.weight", &conv_bytes)
        .unwrap();
    writer.finish().unwrap();

    let st = SafeTensors::open(&st_path).unwrap();
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 2,
        hidden_size: 64,
        intermediate_size: 64,
        group_size: 64,
        vocab_size: 64,
    };
    let cfg = flm_engine::ModelConfig::from_json_str(&spec.config_json_string()).unwrap();
    let mut engine = flm_engine::Engine::with_dummy(
        Arc::new(flm_ops::CpuDevice::new()),
        &cfg,
        Arc::new(flm_tokenizer::BpeTokenizer::dummy()),
    )
    .unwrap();
    engine.model = Arc::new(
        Arc::into_inner(engine.model)
            .unwrap()
            .load_multimodal_towers_if_present(&st, 64)
            .unwrap(),
    );
    assert!(
        engine.model.speech_vocoder().is_some(),
        "load_multimodal_towers_if_present must attach speech_vocoder on Model"
    );

    let runtime = Arc::new(
        flm_runtime::Runtime::new(Arc::new(engine), flm_runtime::RuntimeOptions::default())
            .unwrap(),
    );
    let state_with_vocoder = Arc::new(
        AppState::new(
            Arc::new(MockBackend::with_responses("vocoder-model", vec![])),
            ServeConfig::default(),
        )
        .with_runtime(runtime),
    );
    let app_with_vocoder = build_router(state_with_vocoder);

    let speech_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/speech")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "tts-1",
                "input": "RVQ synthesis test",
                "rvq_tokens": [[1], [1]]
            })
            .to_string(),
        ))
        .unwrap();
    let speech_resp = app_with_vocoder.oneshot(speech_req).await.unwrap();
    assert_eq!(speech_resp.status(), StatusCode::OK);
    let wav_bytes = axum::body::to_bytes(speech_resp.into_body(), 65536)
        .await
        .unwrap();
    // 44-byte RIFF header + 2 frames * 16 stride * 2 bytes/sample = 108 bytes total!
    assert_eq!(
        wav_bytes.len(),
        44 + 2 * 16 * 2,
        "handle_audio_speech must use mounted Model::speech_vocoder (stride=16, 2 frames -> 108 bytes)"
    );

    // 2. Verify handle_audio_transcriptions propagates mid-stream backend errors as 500 INTERNAL_SERVER_ERROR
    //    instead of returning partial streamed_text with 200 OK.
    let failing_state = Arc::new(AppState::new(
        Arc::new(FailingTranscriptionBackend),
        ServeConfig::default(),
    ));
    let failing_app = build_router(failing_state);
    let transcribe_req = Request::builder()
        .method("POST")
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            serde_json::json!({
                "model": "whisper-1",
                "prompt": "test",
                "audio_base64": "UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA="
            })
            .to_string(),
        ))
        .unwrap();
    let transcribe_resp = failing_app.oneshot(transcribe_req).await.unwrap();
    assert_eq!(
        transcribe_resp.status(),
        StatusCode::INTERNAL_SERVER_ERROR,
        "handle_audio_transcriptions must propagate backend generation errors as 500 instead of returning partial streamed_text with 200 OK"
    );
}
