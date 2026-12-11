// verification-level: V5
//! End-to-end acceptance and Gate R tests for `Track L207.D`: Full Multimodal Input & Output + Hub Discovery.
//!
//! Covers:
//! 1. Real PNG encode/decode through `Inkling2VisionEncoder`, real visual embedding injection into
//!    `InklingBackend` + `InklingGgufRunner` (Gate R logit divergence on distinct PNGs), and loud
//!    failure when image input arrives without vision weights.
//! 2. Real `24 kHz` RIFF/WAVE and raw LE `i16` PCM synthesis via `POST /v1/audio/speech` for
//!    `liquid-codec` (`LiquidCodecDecoder`) and `qwen3-tts` (`Qwen3TtsCodecDecoder`), speed
//!    resampling (`2.0x` / `0.5x`), unconditional model validation, char/frame caps, and `503`.
//! 3. `POST /v1/images/generations` and `POST /v1/images/edits` (JSON base64 + `multipart/form-data`),
//!    pre-auth quota enforcement before body decoding, combined pixel-step caps (`422`), PNG
//!    decompression bomb rejection (`422`), Gate R prompt conditioning divergence, and `503`.
//! 4. `POST /v1/chat/completions` with `modalities: ["text", "audio"]` and `["text", "image"]`
//!    (non-stream + SSE `delta.audio`/`delta.images`), VQ-only missing-token `422`
//!    (`image_tokens_not_emitted`) and SSE error without `FinishReason::Stop` or `[DONE]`.

#![forbid(unsafe_code)]
#![cfg(test)]

use std::{collections::HashMap, io::Cursor, sync::Arc};

use axum::{
    Router,
    body::Body,
    http::{HeaderMap, Request, StatusCode},
};
use base64::Engine as _;
use flm_audio::{
    LIQUID_CODEC_SAMPLE_RATE_HZ, LiquidCodecConfig, LiquidCodecDecoder, QWEN3_TTS_SAMPLE_RATE_HZ,
    Qwen3TtsCodecDecoder, Qwen3TtsConfig, format_discrete_audio_tokens,
};
use flm_common::{GenerationConfig, KvPrecision};
use flm_model::{
    arch::inkling::{
        GGUF_ARCH_INKLING2_LOOP, GGUF_KEY_ATTN_RES_BLOCK_SIZE, GGUF_KEY_BLOCK_COUNT,
        GGUF_KEY_CONTEXT_LENGTH, GGUF_KEY_EMBEDDING_LENGTH, GGUF_KEY_EXPERT_COUNT,
        GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH, GGUF_KEY_EXPERT_USED_COUNT,
        GGUF_KEY_EXPERT_WEIGHTS_SCALE, GGUF_KEY_FEED_FORWARD_LENGTH,
        GGUF_KEY_FINAL_LOGIT_SOFTCAPPING, GGUF_KEY_GENERAL_ARCHITECTURE, GGUF_KEY_HEAD_COUNT,
        GGUF_KEY_HEAD_COUNT_KV, GGUF_KEY_KEY_LENGTH, GGUF_KEY_LOG_SCALE_ALPHA,
        GGUF_KEY_LOG_SCALE_FLOOR, GGUF_KEY_LOOP_COUNT, GGUF_KEY_LOOP_END, GGUF_KEY_LOOP_GATE_RANK,
        GGUF_KEY_LOOP_START, GGUF_KEY_LOOP_VARYING, GGUF_KEY_QK_CLIP, GGUF_KEY_RELATIVE_CLIP,
        GGUF_KEY_RELATIVE_EXTENT, GGUF_KEY_RELATIVE_LENGTH, GGUF_KEY_RMS_EPSILON,
        GGUF_KEY_ROPE_DIMENSION_COUNT, GGUF_KEY_SHORTCONV_L_CACHE, GGUF_KEY_SITU_BETA,
        GGUF_KEY_SITU_LINEAR_BETA, GGUF_KEY_SLIDING_WINDOW, GGUF_KEY_VOCAB_SIZE,
    },
    modules::looped_core::{InklingGgufReader, InklingGgufRunner},
    vision::{
        ImageGeneratorBackend, Inkling2VisionConfig, Inkling2VisionEncoder, MotFlowMatchingConfig,
        MotFlowMatchingImageGenerator, VqImageDecoderConfig, VqImageTokenDecoder,
        format_discrete_image_tokens,
    },
};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMappedStore, GgufMetadataValue, GgufTensorType, build_gguf_v3_bytes,
};
use flm_serve::{
    api::{
        audio::{MAX_SPEECH_INPUT_CHARS, MAX_SPEECH_RVQ_FRAMES},
        chat_multimodal_out::ERROR_CODE_IMAGE_TOKENS_NOT_EMITTED,
        dto::{
            ChatAudioFormat, ChatAudioOutputConfig, ChatCompletionChunk, ChatCompletionRequest,
            ChatCompletionResponse, ImageUrlPayload, IncomingChatMessage, IncomingContentPart,
            IncomingMessageContent, OutputModality,
        },
        images::ImagesResponse,
        prep::prepare_chat_request_with_session,
    },
    auth_keys::{NamedApiKey, TokenQuotaPolicy},
    backend::{
        ChatTemplateStyle, ChatTemplateStyleError, InferenceBackend, ModelDescriptor,
        StreamGenerationOptions,
    },
    config::ServeConfig,
    error::ErrorResponse,
    inkling_backend::{InklingBackend, validate_and_encode_prompt_plan_images},
    names,
    router::build_router,
    state::AppState,
};
use flm_tokenizer::{
    BpeTokenizer, MediaGrid, MediaKind, MediaSlot, MediaSource, PositionPlan, PromptPlan, Tokenizer,
};
use image::{ImageFormat, Rgb, RgbImage};
use tower::ServiceExt;

const BODY_LIMIT_BYTES: usize = 8 * 1024 * 1024;
const WAV_HEADER_LEN: usize = 44;
const AUDIO_SPEECH_PATH: &str = "/v1/audio/speech";

#[derive(Debug)]
struct ScriptedMultimodalBackend {
    model: String,
    reply: String,
}

impl InferenceBackend for ScriptedMultimodalBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn chat_template_style(&self) -> Result<ChatTemplateStyle, ChatTemplateStyleError> {
        Ok(ChatTemplateStyle::Inkling2)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8_192)
    }

    fn encode(&self, prompt: &str, _add_special: bool) -> Result<Vec<u32>, String> {
        let mut ids: Vec<u32> = prompt
            .bytes()
            .take(64)
            .map(|b| u32::from(b).saturating_add(1))
            .collect();
        if ids.is_empty() {
            ids.push(1);
        }
        Ok(ids)
    }

    fn decode(&self, _tokens: &[u32]) -> Result<String, String> {
        Ok(self.reply.clone())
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
        let keep = callback(&self.reply, 1)?;
        assert!(keep, "scripted backend callback should accept reply");
        Ok(self.reply.clone())
    }

    fn adapter_name(&self) -> String {
        names::MOCK_ADAPTER_NAME.to_owned()
    }
}

async fn post_json(
    app: Router,
    uri: &str,
    body: impl Into<Body>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(body.into())
        .expect("build POST json request");
    let resp = app.oneshot(req).await.expect("oneshot POST json");
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), BODY_LIMIT_BYTES)
        .await
        .expect("read POST json response body");
    (status, headers, bytes.to_vec())
}

fn build_solid_png_bytes(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    for px in img.pixels_mut() {
        *px = Rgb(color);
    }
    let mut cursor = Cursor::new(Vec::new());
    img.write_to(&mut cursor, ImageFormat::Png)
        .expect("encode solid png");
    cursor.into_inner()
}

fn build_png_ihdr_bomb(width: u32, height: u32) -> Vec<u8> {
    let mut png = Vec::from([0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(17);
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8u8, 2, 0, 0, 0]);
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in &ihdr {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc ^= 0xFFFF_FFFF;
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(&ihdr);
    png.extend_from_slice(&crc.to_be_bytes());
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(b"IEND");
    png.extend_from_slice(&0xAE42_6082u32.to_be_bytes());
    png
}

fn verify_non_silent_wav_24khz(wav: &[u8], expected_sr: u32) -> Vec<i16> {
    assert!(
        wav.len() > WAV_HEADER_LEN,
        "WAV must exceed 44-byte header, got {} bytes",
        wav.len()
    );
    assert_eq!(&wav[0..4], b"RIFF", "missing RIFF magic");
    assert_eq!(&wav[8..16], b"WAVEfmt ", "missing WAVEfmt header");
    let sr = u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]);
    assert_eq!(sr, expected_sr, "unexpected WAV sample rate");
    let pcm_bytes = &wav[WAV_HEADER_LEN..];
    assert!(pcm_bytes.len().is_multiple_of(2));
    let samples: Vec<i16> = pcm_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| i16::from_le_bytes(c))
        .collect();
    let rms = (samples
        .iter()
        .map(|&s| {
            let f = f64::from(s) / 32_768.0;
            f * f
        })
        .sum::<f64>()
        / f64::from(u32::try_from(samples.len()).expect("len")))
    .sqrt();
    assert!(rms > 0.005, "WAV waveform must be non-silent (rms={rms})");
    samples
}

fn synth_seeded_f32_bytes(len: usize, seed: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for idx in 0..len {
        let [rem, ..] = (idx % 97).to_le_bytes();
        let v = ((f32::from(rem) + seed) * 0.11).sin() * 0.35;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn synth_ones_f32_bytes(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for _ in 0..len {
        out.extend_from_slice(&1.0_f32.to_le_bytes());
    }
    out
}

fn build_tiny_inkling_cpu_runner() -> InklingGgufRunner {
    const H: u64 = 64;
    const INTER: u64 = 64;
    const V: u64 = 8;
    const QH: u64 = 4;
    const KVH: u64 = 2;
    const HD: u64 = 16;
    const QDIM: u64 = QH * HD;
    const KVDIM: u64 = KVH * HD;
    const DREL: u64 = 4;
    const REXT: u64 = 8;
    const SCONV: u64 = 4;
    const EXP: u64 = 2;
    const GR: u64 = 8;

    let meta = vec![
        (
            GGUF_KEY_GENERAL_ARCHITECTURE,
            GgufMetadataValue::String(GGUF_ARCH_INKLING2_LOOP.to_owned()),
        ),
        (GGUF_KEY_BLOCK_COUNT, GgufMetadataValue::U32(6)),
        (GGUF_KEY_CONTEXT_LENGTH, GgufMetadataValue::U32(128)),
        (GGUF_KEY_EMBEDDING_LENGTH, GgufMetadataValue::U32(64)),
        (GGUF_KEY_FEED_FORWARD_LENGTH, GgufMetadataValue::U32(64)),
        (
            GGUF_KEY_EXPERT_FEED_FORWARD_LENGTH,
            GgufMetadataValue::U32(64),
        ),
        (
            GGUF_KEY_HEAD_COUNT,
            GgufMetadataValue::I32Array(vec![4, 4, 4, 4, 4, 4]),
        ),
        (
            GGUF_KEY_HEAD_COUNT_KV,
            GgufMetadataValue::I32Array(vec![2, 2, 2, 2, 2, 2]),
        ),
        (GGUF_KEY_KEY_LENGTH, GgufMetadataValue::U32(16)),
        (GGUF_KEY_RMS_EPSILON, GgufMetadataValue::F32(1.0e-6)),
        (GGUF_KEY_EXPERT_COUNT, GgufMetadataValue::U32(2)),
        (GGUF_KEY_EXPERT_USED_COUNT, GgufMetadataValue::U32(1)),
        (GGUF_KEY_LOOP_COUNT, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOOP_START, GgufMetadataValue::U32(2)),
        (GGUF_KEY_LOOP_END, GgufMetadataValue::U32(4)),
        (GGUF_KEY_LOOP_GATE_RANK, GgufMetadataValue::U32(8)),
        (GGUF_KEY_LOOP_VARYING, GgufMetadataValue::Bool(false)),
        (GGUF_KEY_VOCAB_SIZE, GgufMetadataValue::U32(8)),
        (GGUF_KEY_ROPE_DIMENSION_COUNT, GgufMetadataValue::U32(0)),
        (GGUF_KEY_SLIDING_WINDOW, GgufMetadataValue::U32(16)),
        (
            "inkling2_loop.attention.sliding_window_pattern",
            GgufMetadataValue::BoolArray(vec![true, false, true, false, true, false]),
        ),
        (GGUF_KEY_SHORTCONV_L_CACHE, GgufMetadataValue::U32(4)),
        (GGUF_KEY_EXPERT_WEIGHTS_SCALE, GgufMetadataValue::F32(8.0)),
        (GGUF_KEY_SITU_BETA, GgufMetadataValue::F32(4.0)),
        (GGUF_KEY_SITU_LINEAR_BETA, GgufMetadataValue::F32(25.0)),
        (GGUF_KEY_ATTN_RES_BLOCK_SIZE, GgufMetadataValue::U32(2)),
        (
            GGUF_KEY_FINAL_LOGIT_SOFTCAPPING,
            GgufMetadataValue::F32(30.0),
        ),
        (GGUF_KEY_RELATIVE_LENGTH, GgufMetadataValue::U32(4)),
        (GGUF_KEY_RELATIVE_EXTENT, GgufMetadataValue::U32(8)),
        (GGUF_KEY_QK_CLIP, GgufMetadataValue::F32(22.0)),
        (GGUF_KEY_RELATIVE_CLIP, GgufMetadataValue::F32(8.0)),
        (GGUF_KEY_LOG_SCALE_FLOOR, GgufMetadataValue::U32(64)),
        (GGUF_KEY_LOG_SCALE_ALPHA, GgufMetadataValue::F32(0.1)),
    ];
    let mut ts: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    let push_f32 = |ts: &mut Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)>,
                    name: String,
                    dims: Vec<u64>,
                    seed: f32| {
        let numel = dims
            .iter()
            .fold(1usize, |a, &d| a * usize::try_from(d).expect("dim"));
        ts.push((
            name,
            dims,
            GgufTensorType::F32,
            synth_seeded_f32_bytes(numel, seed),
        ));
    };
    push_f32(&mut ts, "token_embd.weight".to_owned(), vec![H, V], 1.1);
    ts.push((
        "token_embd_norm.weight".to_owned(),
        vec![H],
        GgufTensorType::F32,
        synth_ones_f32_bytes(64),
    ));
    push_f32(&mut ts, "output.weight".to_owned(), vec![H, V], 2.0);
    ts.push((
        "output_norm.weight".to_owned(),
        vec![H],
        GgufTensorType::F32,
        synth_ones_f32_bytes(64),
    ));
    push_f32(&mut ts, "output_res_query.weight".to_owned(), vec![H], 3.0);

    for layer in 0..6usize {
        let s = f32::from(u8::try_from(layer + 1).expect("l")) * 1.5;
        let p = |sfx: &str| format!("blk.{layer}.{sfx}");
        for (sfx, dims, seed) in [
            ("attn_q.weight", vec![H, QDIM], 4.0),
            ("attn_k.weight", vec![H, KVDIM], 5.0),
            ("attn_v.weight", vec![H, KVDIM], 6.0),
            ("attn_gate.weight", vec![H, QDIM], 7.0),
            ("attn_output.weight", vec![QDIM, H], 8.0),
            ("attn_k_conv.weight", vec![SCONV, KVDIM], 9.0),
            ("attn_v_conv.weight", vec![SCONV, KVDIM], 10.0),
            ("attn_post_conv.weight", vec![SCONV, H], 11.0),
            ("attn_q_clip.weight", vec![HD, QH], 12.0),
            ("attn_rel.weight", vec![H, QH * DREL], 13.0),
            ("attn_rel_bias.weight", vec![DREL, REXT], 14.0),
            ("attn_rel_clip.weight", vec![DREL, QH], 15.0),
            ("attn_sink_proj.weight", vec![H, QH], 16.0),
            ("exp_probs_b.bias", vec![EXP], 17.0),
            ("ffn_gate_inp.weight", vec![H, EXP], 18.0),
            ("ffn_post_conv.weight", vec![SCONV, H], 19.0),
            ("ffn_res_query.weight", vec![H], 20.0),
            ("ffn_down_exps.weight", vec![INTER, H, EXP], 23.0),
            ("ffn_gate_up_exps.weight", vec![2 * INTER, H, EXP], 24.0),
        ] {
            push_f32(&mut ts, p(sfx), dims, seed + s);
        }
        ts.push((
            p("ffn_norm.weight"),
            vec![H],
            GgufTensorType::F32,
            synth_ones_f32_bytes(64),
        ));
        if layer.is_multiple_of(2) {
            ts.push((
                p("attn_norm.weight"),
                vec![H],
                GgufTensorType::F32,
                synth_ones_f32_bytes(64),
            ));
            if layer > 0 {
                push_f32(&mut ts, p("attn_res_query.weight"), vec![H], 25.0 + s);
            }
        } else {
            for (sfx, dims, seed) in [
                ("attn_q_inp_norm.weight", vec![H], 26.0),
                ("attn_k_inp_norm.weight", vec![H], 27.0),
                ("attn_v_inp_norm.weight", vec![H], 28.0),
                ("attn_k_conv_proj.weight", vec![H, SCONV * KVH], 29.0),
                ("attn_v_conv_proj.weight", vec![H, SCONV * KVH], 30.0),
                ("attn_res_query.weight", vec![H, 3], 31.0),
            ] {
                push_f32(&mut ts, p(sfx), dims, seed + s);
            }
        }
        if (2..4).contains(&layer) {
            push_f32(&mut ts, p("loop_msg_query.weight"), vec![H, 4], 32.0 + s);
            for tgt in ["q", "k", "v", "ffn"] {
                push_f32(
                    &mut ts,
                    format!("blk.{layer}.loop_{tgt}_ctrl_down.weight"),
                    vec![2 * H, GR],
                    33.0 + s,
                );
                push_f32(
                    &mut ts,
                    format!("blk.{layer}.loop_{tgt}_ctrl_forget.weight"),
                    vec![GR, H],
                    34.0 + s,
                );
                push_f32(
                    &mut ts,
                    format!("blk.{layer}.loop_{tgt}_ctrl_gain.weight"),
                    vec![GR, H],
                    35.0 + s,
                );
            }
        }
    }
    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = ts
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&meta, &refs, GGUF_DEFAULT_ALIGNMENT).expect("build gguf");
    let store = GgufMappedStore::from_vec(bytes).expect("parse gguf store");
    let reader = InklingGgufReader::from_store(store).expect("inkling gguf reader");
    InklingGgufRunner::from_reader(reader).expect("inkling gguf runner")
}

#[tokio::test]
async fn test_l207_inkling2_image_url_encoding_and_fail_loud_without_vision_weights() {
    let backend = ScriptedMultimodalBackend {
        model: "thinkingmachines/Inkling-2-Mini".to_owned(),
        reply: "I see a red square.".to_owned(),
    };
    let png_bytes = build_solid_png_bytes(16, 16, [235, 30, 30]);
    let data_uri = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&png_bytes)
    );
    let chat_req = ChatCompletionRequest {
        model: Some(backend.model.clone()),
        messages: vec![IncomingChatMessage {
            role: flm_serve::api::dto::Role::User,
            content: Some(IncomingMessageContent::Parts(vec![
                IncomingContentPart::ImageUrl {
                    image_url: ImageUrlPayload {
                        url: data_uri,
                        detail: Some("high".to_owned()),
                    },
                },
                IncomingContentPart::Text {
                    text: "Describe this image.".to_owned(),
                },
            ])),
            images: None,
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        ..ChatCompletionRequest::default()
    };
    let prep =
        prepare_chat_request_with_session(&chat_req, &backend, &ServeConfig::default(), None)
            .expect("prepare multimodal Inkling chat request");

    let missing_err = validate_and_encode_prompt_plan_images(None, &prep.prompt_plan)
        .expect_err("image_url without vision weights must fail loudly");
    assert!(missing_err.contains("vision weights"));

    let encoder =
        Inkling2VisionEncoder::from_deterministic_seed(Inkling2VisionConfig::test_fixture(), 77)
            .expect("build Inkling2VisionEncoder");
    let visual_outputs = validate_and_encode_prompt_plan_images(Some(&encoder), &prep.prompt_plan)
        .expect("encode image_url via Inkling2VisionEncoder");
    assert_eq!(visual_outputs.len(), 1);
    assert_eq!(visual_outputs[0].num_visual_tokens, 4);
    assert_eq!(
        visual_outputs[0].embeddings.len(),
        4 * encoder.config().text_hidden_size
    );
    assert!(visual_outputs[0].embeddings.iter().all(|v| v.is_finite()));
}

#[test]
fn test_l207_inkling_backend_injects_visual_embeddings_and_diverges_logits() {
    let runner = build_tiny_inkling_cpu_runner();
    let vocab_map: HashMap<String, u32> = [
        ("<bos>", 0),
        ("<eos>", 1),
        ("<|image|>", 2),
        ("a", 3),
        ("b", 4),
        ("c", 5),
        ("d", 6),
        ("e", 7),
    ]
    .into_iter()
    .map(|(tok, id)| (tok.to_owned(), id))
    .collect();
    let tok: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::from_vocab(&vocab_map, Some(0), Some(1)));
    let mut vis_cfg = Inkling2VisionConfig::test_fixture();
    vis_cfg.text_hidden_size = 64;
    let vis_enc = Arc::new(
        Inkling2VisionEncoder::from_deterministic_seed(vis_cfg, 31).expect("build vision enc"),
    );
    let backend = InklingBackend::from_cpu_runner(runner, tok, KvPrecision::F32, "inkling-2-mini")
        .expect("build inkling backend")
        .with_vision_encoder(vis_enc);

    let red_png = build_solid_png_bytes(16, 16, [245, 15, 15]);
    let blue_png = build_solid_png_bytes(16, 16, [15, 15, 245]);
    let make_plan = |png: Vec<u8>, tag: u8| {
        PromptPlan::new(
            vec![0, 2, 3],
            Vec::new(),
            vec![MediaSlot::new(
                [tag; 32],
                MediaKind::Image,
                MediaGrid { t: 1, h: 2, w: 2 },
                MediaSource::Bytes(png),
            )],
            PositionPlan::Linear,
        )
    };
    let red_plan = make_plan(red_png, 1);
    let blue_plan = make_plan(blue_png, 2);

    let prompt = "a<|image|>b";
    let red_logits = backend
        .prefill_logits_with_plan(prompt, &red_plan)
        .expect("prefill red image");
    let blue_logits = backend
        .prefill_logits_with_plan(prompt, &blue_plan)
        .expect("prefill blue image");
    assert_eq!(red_logits.len(), 8);
    assert!(red_logits.iter().all(|v| v.is_finite()));
    assert!(blue_logits.iter().all(|v| v.is_finite()));
    let max_logit_diff = red_logits
        .iter()
        .zip(blue_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_logit_diff > 1e-3,
        "Gate R: distinct PNG images must produce measurably different Inkling logits (max_diff={max_logit_diff})"
    );

    let mut streamed = Vec::new();
    let stream_opts = StreamGenerationOptions {
        prompt_plan: &red_plan,
        config: None,
        max_tokens: Some(2),
        seed: Some(7),
        greedy: true,
        tools: &[],
        tool_choice: None,
        session_id: None,
    };
    let _out = backend
        .generate_stream_with_plan(prompt, &stream_opts, &mut |_chunk, tok_id| {
            streamed.push(tok_id);
            Ok(true)
        })
        .expect("generate_stream_with_plan red");
    assert_ne!(streamed.len(), 0);
}

#[tokio::test]
async fn test_l207_images_generations_and_edits_e2e_and_503_fail_closed() {
    let backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedMultimodalBackend {
        model: "sensenova/SenseNova-U1.6-8B-MoT".to_owned(),
        reply: "ok".to_owned(),
    });
    let unmounted_app = build_router(Arc::new(AppState::new(
        Arc::clone(&backend),
        ServeConfig::default(),
    )));
    let (st_503, _, err_bytes) = post_json(
        unmounted_app,
        names::PATH_V1_IMAGES_GENERATIONS,
        r#"{"prompt":"mountain sunrise","size":"32x32","n":1}"#,
    )
    .await;
    assert_eq!(st_503, StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        String::from_utf8(err_bytes)
            .expect("utf8 503")
            .contains("image_model_not_loaded")
    );

    let generator = Arc::new(
        MotFlowMatchingImageGenerator::from_deterministic_seed(
            MotFlowMatchingConfig::test_fixture(),
            101,
        )
        .expect("build MoT generator"),
    );
    let app = build_router(Arc::new(
        AppState::new(Arc::clone(&backend), ServeConfig::default()).with_image_generator(generator),
    ));

    let (st_a, _, body_a) = post_json(
        app.clone(),
        names::PATH_V1_IMAGES_GENERATIONS,
        r#"{"model":"sensenova/SenseNova-U1.6-8B-MoT","prompt":"neon cyber forest","size":"32x32","n":2,"response_format":"b64_json","steps":4,"guidance_scale":3.5,"seed":77}"#,
    )
    .await;
    assert_eq!(st_a, StatusCode::OK);
    let parsed_a: ImagesResponse = serde_json::from_slice(&body_a).expect("parse ImagesResponse A");
    assert_eq!(parsed_a.data.len(), 2);
    let png_a0 = base64::engine::general_purpose::STANDARD
        .decode(parsed_a.data[0].b64_json.as_deref().expect("b64_json"))
        .expect("decode b64 PNG A0");
    let img_a0 = image::load_from_memory(&png_a0)
        .expect("decode PNG A0")
        .to_rgb8();
    assert_eq!((img_a0.width(), img_a0.height()), (32, 32));

    let (st_b, _, body_b) = post_json(
        app.clone(),
        names::PATH_V1_IMAGES_GENERATIONS,
        r#"{"prompt":"calm desert dunes at dusk","size":"32x32","n":1,"response_format":"url","steps":4,"guidance_scale":3.5,"seed":77}"#,
    )
    .await;
    assert_eq!(st_b, StatusCode::OK);
    let parsed_b: ImagesResponse = serde_json::from_slice(&body_b).expect("parse ImagesResponse B");
    let b64_b = parsed_b.data[0]
        .url
        .as_deref()
        .expect("data URI url")
        .strip_prefix("data:image/png;base64,")
        .expect("PNG data URI prefix");
    let png_b = base64::engine::general_purpose::STANDARD
        .decode(b64_b)
        .expect("decode b64 PNG B");
    let img_b = image::load_from_memory(&png_b)
        .expect("decode PNG B")
        .to_rgb8();
    assert_ne!(img_a0.as_raw(), img_b.as_raw());

    let boundary = "----flmL207Boundary";
    let mut mp = Vec::new();
    mp.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nconvert to watercolor\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n32x32\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"strength\"\r\n\r\n0.5\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"input.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    mp.extend_from_slice(&png_a0);
    mp.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let edit_resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(names::PATH_V1_IMAGES_EDITS)
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(Body::from(mp))
                .expect("build multipart edit req"),
        )
        .await
        .expect("multipart edit");
    assert_eq!(edit_resp.status(), StatusCode::OK);
    let edit_body = axum::body::to_bytes(edit_resp.into_body(), BODY_LIMIT_BYTES)
        .await
        .expect("read edit body");
    let parsed_edit: ImagesResponse =
        serde_json::from_slice(&edit_body).expect("parse edit ImagesResponse");
    let edited_png = base64::engine::general_purpose::STANDARD
        .decode(parsed_edit.data[0].b64_json.as_deref().expect("edit b64"))
        .expect("decode edited b64");
    let edited_img = image::load_from_memory(&edited_png)
        .expect("decode edited PNG")
        .to_rgb8();
    assert_eq!((edited_img.width(), edited_img.height()), (32, 32));
    assert_ne!(edited_img.as_raw(), img_a0.as_raw());
}

#[tokio::test]
async fn test_l207_images_preauth_work_cap_and_png_bomb_rejection() {
    let backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedMultimodalBackend {
        model: "sensenova/SenseNova-U1.6-8B-MoT".to_owned(),
        reply: "ok".to_owned(),
    });
    let generator: Arc<dyn ImageGeneratorBackend> = Arc::new(
        MotFlowMatchingImageGenerator::from_deterministic_seed(
            MotFlowMatchingConfig::test_fixture(),
            41,
        )
        .expect("build MoT generator"),
    );

    let secret = "flm_sk_l207_restricted_test_key_0001";
    let key = NamedApiKey::new("restricted", secret)
        .expect("named key")
        .with_quota(TokenQuotaPolicy {
            allowed_models: vec!["only-other-model".to_owned()],
            ..TokenQuotaPolicy::default()
        });
    let auth_app = build_router(Arc::new(
        AppState::new(
            Arc::clone(&backend),
            ServeConfig {
                named_api_keys: vec![key],
                ..ServeConfig::default()
            },
        )
        .with_image_generator(Arc::clone(&generator)),
    ));
    let preauth_resp = auth_app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(names::PATH_V1_IMAGES_EDITS)
                .header("authorization", format!("Bearer {secret}"))
                .header("content-type", "application/json")
                .body(Body::from("{malformed-json-before-auth"))
                .expect("preauth req"),
        )
        .await
        .expect("preauth resp");
    assert_eq!(
        preauth_resp.status(),
        StatusCode::FORBIDDEN,
        "Auth/quota check must reject forbidden client BEFORE parsing malformed body"
    );

    let app = build_router(Arc::new(
        AppState::new(backend, ServeConfig::default()).with_image_generator(generator),
    ));
    for bad_body in [
        r#"{"prompt":"wide","size":"1024x1024","n":4,"steps":50}"#,
        r#"{"prompt":"oversized","size":"2048x256"}"#,
        r#"{"prompt":"many","size":"64x64","n":5}"#,
        r#"{"prompt":"too many steps","size":"64x64","steps":51}"#,
    ] {
        let (st, _, _) = post_json(app.clone(), names::PATH_V1_IMAGES_GENERATIONS, bad_body).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "body={bad_body}");
    }

    let bomb_b64 =
        base64::engine::general_purpose::STANDARD.encode(build_png_ihdr_bomb(16_384, 16_384));
    let (st_bomb, _, _) = post_json(
        app,
        names::PATH_V1_IMAGES_EDITS,
        format!(r#"{{"prompt":"edit","image":"{bomb_b64}","size":"32x32","steps":2}}"#),
    )
    .await;
    assert_eq!(st_bomb, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn test_l207_audio_speech_liquid_codec_qwen3_tts_limits_pcm_and_speed() {
    let backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedMultimodalBackend {
        model: "LiquidAI/LFM3-Omni-2B".to_owned(),
        reply: "hello".to_owned(),
    });
    let unmounted = build_router(Arc::new(AppState::new(
        Arc::clone(&backend),
        ServeConfig::default(),
    )));
    for model_name in ["liquid-codec", "qwen3-tts"] {
        let (st, _, _) = post_json(
            unmounted.clone(),
            AUDIO_SPEECH_PATH,
            format!(r#"{{"model":"{model_name}","input":"Hello speech world"}}"#),
        )
        .await;
        assert_eq!(st, StatusCode::SERVICE_UNAVAILABLE);
    }

    let liquid = Arc::new(
        LiquidCodecDecoder::from_deterministic_weights(LiquidCodecConfig::test_fixture())
            .expect("build LiquidCodecDecoder"),
    );
    let qwen3_tts = Arc::new(
        Qwen3TtsCodecDecoder::from_deterministic_weights(Qwen3TtsConfig::test_fixture())
            .expect("build Qwen3TtsCodecDecoder"),
    );
    let app = build_router(Arc::new(
        AppState::new(Arc::clone(&backend), ServeConfig::default())
            .with_liquid_codec_decoder(liquid)
            .with_qwen3_tts_decoder(qwen3_tts),
    ));

    // Unknown model & unknown format & over-char & over-frame caps MUST all return 422 even when mounted!
    let (st_bad_model, _, _) = post_json(
        app.clone(),
        AUDIO_SPEECH_PATH,
        r#"{"model":"bogus-unknown-tts","input":"hello"}"#,
    )
    .await;
    assert_eq!(st_bad_model, StatusCode::UNPROCESSABLE_ENTITY);

    let (st_bad_fmt, _, _) = post_json(
        app.clone(),
        AUDIO_SPEECH_PATH,
        r#"{"model":"liquid-codec","input":"hello","response_format":"ogg"}"#,
    )
    .await;
    assert_eq!(st_bad_fmt, StatusCode::UNPROCESSABLE_ENTITY);

    let long_input = "a".repeat(MAX_SPEECH_INPUT_CHARS + 1);
    let (st_chars, _, _) = post_json(
        app.clone(),
        AUDIO_SPEECH_PATH,
        format!(r#"{{"model":"liquid-codec","input":"{long_input}"}}"#),
    )
    .await;
    assert_eq!(st_chars, StatusCode::UNPROCESSABLE_ENTITY);

    let too_many_frames = vec![vec![1u32; 12]; MAX_SPEECH_RVQ_FRAMES + 1];
    let frames_json = serde_json::to_string(&too_many_frames).expect("ser frames");
    let (st_frames, _, _) = post_json(
        app.clone(),
        AUDIO_SPEECH_PATH,
        format!(r#"{{"model":"liquid-codec","input":"hi","rvq_tokens":{frames_json}}}"#),
    )
    .await;
    assert_eq!(st_frames, StatusCode::UNPROCESSABLE_ENTITY);

    // WAV synthesis on LiquidCodec & Qwen3Tts + Gate R distinct waveforms.
    let (st_first, hdr_first, wav_first) = post_json(
        app.clone(),
        AUDIO_SPEECH_PATH,
        r#"{"model":"lfm3-omni","input":"Hello from LiquidCodec twenty four kilohertz"}"#,
    )
    .await;
    assert_eq!(st_first, StatusCode::OK);
    assert_eq!(
        hdr_first
            .get("content-type")
            .expect("content-type")
            .to_str()
            .expect("utf8"),
        "audio/wav"
    );
    let pcm_first = verify_non_silent_wav_24khz(&wav_first, LIQUID_CODEC_SAMPLE_RATE_HZ);

    let (_, _, wav_second) = post_json(
        app.clone(),
        AUDIO_SPEECH_PATH,
        r#"{"model":"liquid-codec","input":"Completely different acoustic tokens"}"#,
    )
    .await;
    let pcm_second = verify_non_silent_wav_24khz(&wav_second, LIQUID_CODEC_SAMPLE_RATE_HZ);
    assert_ne!(pcm_first, pcm_second);

    let (st_q, _, wav_q) = post_json(
        app.clone(),
        AUDIO_SPEECH_PATH,
        r#"{"model":"qwen3-tts","input":"Custom voice neural speech synthesis"}"#,
    )
    .await;
    assert_eq!(st_q, StatusCode::OK);
    let _pcm_q = verify_non_silent_wav_24khz(&wav_q, QWEN3_TTS_SAMPLE_RATE_HZ);

    // response_format="pcm" returns raw LE i16 audio/pcm, and speed=2.0 / 0.5 resample duration!
    let pcm_body = |speed: f32| {
        format!(
            r#"{{"model":"liquid-codec","input":"hi","response_format":"pcm","speed":{speed},"rvq_tokens":[[12,45,88,120,300,512,700,901,1100,1400,1750,2000],[200,150,410,600,820,1024,1280,1500,1600,1800,1900,2015]]}}"#
        )
    };
    let (st_1x, hdr_1x, bytes_1x) = post_json(app.clone(), AUDIO_SPEECH_PATH, pcm_body(1.0)).await;
    assert_eq!(st_1x, StatusCode::OK);
    assert_eq!(
        hdr_1x
            .get("content-type")
            .expect("ct")
            .to_str()
            .expect("utf8"),
        "audio/pcm"
    );
    assert!(!bytes_1x.starts_with(b"RIFF"));
    assert_eq!(bytes_1x.len(), 2 * 1920 * 2);

    let (st_2x, _, bytes_2x) = post_json(app.clone(), AUDIO_SPEECH_PATH, pcm_body(2.0)).await;
    assert_eq!(st_2x, StatusCode::OK);
    assert_eq!(bytes_2x.len(), bytes_1x.len().div_euclid(2));

    let (st_half, _, bytes_half) = post_json(app, AUDIO_SPEECH_PATH, pcm_body(0.5)).await;
    assert_eq!(st_half, StatusCode::OK);
    assert_eq!(bytes_half.len(), bytes_1x.len() * 2);
}

#[tokio::test]
async fn test_l207_chat_completions_multimodal_audio_output_stream_and_non_stream() {
    let audio_tokens =
        format_discrete_audio_tokens(&[12, 34, 56, 78, 90, 112, 134, 156, 178, 190, 212, 234]);
    let audio_backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedMultimodalBackend {
        model: "LiquidAI/LFM3-Omni-2B".to_owned(),
        reply: format!("{audio_tokens} Spoken greeting from LFM3."),
    });
    let liquid = Arc::new(
        LiquidCodecDecoder::from_deterministic_weights(LiquidCodecConfig::test_fixture())
            .expect("build LiquidCodecDecoder"),
    );
    let audio_app = build_router(Arc::new(
        AppState::new(Arc::clone(&audio_backend), ServeConfig::default())
            .with_liquid_codec_decoder(liquid),
    ));

    let audio_chat_req = ChatCompletionRequest {
        model: Some(audio_backend.model_name().to_owned()),
        messages: vec![IncomingChatMessage::user("Say hello out loud")],
        modalities: Some(vec![OutputModality::Text, OutputModality::Audio]),
        audio: Some(ChatAudioOutputConfig {
            voice: "alloy".to_owned(),
            format: ChatAudioFormat::Wav,
        }),
        ..ChatCompletionRequest::default()
    };
    let (st_audio, _, body_audio) = post_json(
        audio_app.clone(),
        names::PATH_V1_CHAT_COMPLETIONS,
        serde_json::to_string(&audio_chat_req).expect("ser audio"),
    )
    .await;
    assert_eq!(st_audio, StatusCode::OK);
    let parsed_audio: ChatCompletionResponse =
        serde_json::from_slice(&body_audio).expect("parse audio ChatCompletionResponse");
    let msg_audio = parsed_audio.choices[0]
        .message
        .audio
        .as_ref()
        .expect("choices[0].message.audio must be populated");
    assert_eq!(msg_audio.transcript, "Spoken greeting from LFM3.");
    let decoded_wav = base64::engine::general_purpose::STANDARD
        .decode(&msg_audio.data)
        .expect("decode base64 WAV");
    let _samples = verify_non_silent_wav_24khz(&decoded_wav, LIQUID_CODEC_SAMPLE_RATE_HZ);

    let stream_audio_req = ChatCompletionRequest {
        stream: Some(true),
        ..audio_chat_req
    };
    let (st_sse, _, sse_bytes) = post_json(
        audio_app,
        names::PATH_V1_CHAT_COMPLETIONS,
        serde_json::to_string(&stream_audio_req).expect("ser sse"),
    )
    .await;
    assert_eq!(st_sse, StatusCode::OK);
    let sse_text = String::from_utf8(sse_bytes).expect("utf8 sse");
    let mut found_audio_delta = false;
    for line in sse_text.lines() {
        if let Some(payload) = line.strip_prefix(names::SSE_DATA_PREFIX)
            && payload != names::SSE_DONE_PAYLOAD
        {
            let chunk: ChatCompletionChunk =
                serde_json::from_str(payload).expect("valid SSE chunk json");
            if let Some(choice) = chunk.choices.first()
                && let Some(ref audio_delta) = choice.delta.audio
            {
                let wav = base64::engine::general_purpose::STANDARD
                    .decode(audio_delta.data.as_deref().expect("delta.audio.data"))
                    .expect("decode sse wav");
                let _pcm = verify_non_silent_wav_24khz(&wav, LIQUID_CODEC_SAMPLE_RATE_HZ);
                found_audio_delta = true;
            }
        }
    }
    assert!(
        found_audio_delta,
        "SSE stream must emit delta.audio: {sse_text}"
    );
}

#[tokio::test]
async fn test_l207_chat_completions_multimodal_image_output_and_vq_422_and_sse_error() {
    let image_tokens = format_discrete_image_tokens(&[
        3, 17, 42, 108, 7, 19, 64, 91, 11, 22, 33, 44, 55, 66, 77, 88,
    ]);
    let image_backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedMultimodalBackend {
        model: "sensenova/SenseNova-U1.6-8B-MoT".to_owned(),
        reply: format!("Generated illustration: {image_tokens}"),
    });
    let unmounted_app = build_router(Arc::new(AppState::new(
        Arc::clone(&image_backend),
        ServeConfig::default(),
    )));
    let req_503 = ChatCompletionRequest {
        model: Some(image_backend.model_name().to_owned()),
        messages: vec![IncomingChatMessage::user("Draw a lighthouse")],
        modalities: Some(vec![OutputModality::Text, OutputModality::Image]),
        ..ChatCompletionRequest::default()
    };
    let (st_503, _, _) = post_json(
        unmounted_app,
        names::PATH_V1_CHAT_COMPLETIONS,
        serde_json::to_string(&req_503).expect("ser"),
    )
    .await;
    assert_eq!(st_503, StatusCode::SERVICE_UNAVAILABLE);

    let vq_dec = Arc::new(
        VqImageTokenDecoder::from_deterministic_seed(VqImageDecoderConfig::test_fixture(), 19)
            .expect("build VqImageTokenDecoder"),
    );
    let img_app = build_router(Arc::new(
        AppState::new(Arc::clone(&image_backend), ServeConfig::default())
            .with_vq_image_decoder(Arc::clone(&vq_dec)),
    ));
    let (st_img, _, body_img) = post_json(
        img_app.clone(),
        names::PATH_V1_CHAT_COMPLETIONS,
        serde_json::to_string(&req_503).expect("ser img chat"),
    )
    .await;
    assert_eq!(st_img, StatusCode::OK);
    let parsed_img: ChatCompletionResponse =
        serde_json::from_slice(&body_img).expect("parse img ChatCompletionResponse");
    let images = parsed_img.choices[0]
        .message
        .images
        .as_ref()
        .expect("choices[0].message.images");
    let png = base64::engine::general_purpose::STANDARD
        .decode(
            images[0]
                .image_url
                .url
                .strip_prefix("data:image/png;base64,")
                .expect("inline PNG data URI"),
        )
        .expect("decode chat PNG");
    let rgb = image::load_from_memory(&png).expect("load PNG").to_rgb8();
    assert_eq!((rgb.width(), rgb.height()), (32, 32));

    let sse_img_req = ChatCompletionRequest {
        stream: Some(true),
        ..req_503
    };
    let (st_sse, _, sse_bytes) = post_json(
        img_app,
        names::PATH_V1_CHAT_COMPLETIONS,
        serde_json::to_string(&sse_img_req).expect("ser sse img"),
    )
    .await;
    assert_eq!(st_sse, StatusCode::OK);
    let sse_text = String::from_utf8(sse_bytes).expect("utf8 sse img");
    let mut found_image_delta = false;
    for line in sse_text.lines() {
        if let Some(payload) = line.strip_prefix(names::SSE_DATA_PREFIX)
            && payload != names::SSE_DONE_PAYLOAD
        {
            let chunk: ChatCompletionChunk =
                serde_json::from_str(payload).expect("valid SSE image chunk");
            if let Some(choice) = chunk.choices.first()
                && let Some(ref delta_imgs) = choice.delta.images
                && !delta_imgs.is_empty()
            {
                let raw = base64::engine::general_purpose::STANDARD
                    .decode(
                        delta_imgs[0]
                            .image_url
                            .url
                            .strip_prefix("data:image/png;base64,")
                            .expect("SSE PNG data URI"),
                    )
                    .expect("decode SSE PNG");
                let decoded = image::load_from_memory(&raw)
                    .expect("load SSE PNG")
                    .to_rgb8();
                assert_eq!((decoded.width(), decoded.height()), (32, 32));
                found_image_delta = true;
            }
        }
    }
    assert!(
        found_image_delta,
        "SSE stream must emit delta.images: {sse_text}"
    );

    // P2 #12 & P1 #10: VQ-only decoder + prose-only reply -> HTTP 422 (`image_tokens_not_emitted`)
    // on non-stream AND SSE error with ZERO FinishReason::Stop / [DONE] on stream!
    let prose_backend: Arc<dyn InferenceBackend> = Arc::new(ScriptedMultimodalBackend {
        model: "vq-only-model".to_owned(),
        reply: "Plain prose response without discrete visual tokens.".to_owned(),
    });
    let vq_only_app = build_router(Arc::new(
        AppState::new(Arc::clone(&prose_backend), ServeConfig::default())
            .with_vq_image_decoder(vq_dec),
    ));
    let vq_req = ChatCompletionRequest {
        model: Some(prose_backend.model_name().to_owned()),
        messages: vec![IncomingChatMessage::user("Draw a sunrise")],
        modalities: Some(vec![OutputModality::Text, OutputModality::Image]),
        ..ChatCompletionRequest::default()
    };
    let (st_422, _, body_422) = post_json(
        vq_only_app.clone(),
        names::PATH_V1_CHAT_COMPLETIONS,
        serde_json::to_string(&vq_req).expect("ser vq 422"),
    )
    .await;
    assert_eq!(st_422, StatusCode::UNPROCESSABLE_ENTITY);
    let err_resp: ErrorResponse = serde_json::from_slice(&body_422).expect("parse ErrorResponse");
    assert_eq!(
        err_resp.error.code.as_deref(),
        Some(ERROR_CODE_IMAGE_TOKENS_NOT_EMITTED)
    );

    let vq_sse_req = ChatCompletionRequest {
        stream: Some(true),
        ..vq_req
    };
    let (st_vq_sse, _, vq_sse_bytes) = post_json(
        vq_only_app,
        names::PATH_V1_CHAT_COMPLETIONS,
        serde_json::to_string(&vq_sse_req).expect("ser vq sse"),
    )
    .await;
    assert_eq!(st_vq_sse, StatusCode::OK);
    let vq_sse_text = String::from_utf8(vq_sse_bytes).expect("utf8 vq sse");
    assert!(
        vq_sse_text.contains("event: error") && vq_sse_text.contains("VqImageTokenDecoder"),
        "SSE stream must emit multimodal error event: {vq_sse_text}"
    );
    assert!(
        !vq_sse_text.contains("\"finish_reason\":\"stop\""),
        "SSE stream must NEVER emit finish_reason:stop after multimodal error: {vq_sse_text}"
    );
    assert!(
        !vq_sse_text.contains(names::SSE_DONE_PAYLOAD),
        "SSE stream must NEVER emit [DONE] after multimodal error: {vq_sse_text}"
    );
}
