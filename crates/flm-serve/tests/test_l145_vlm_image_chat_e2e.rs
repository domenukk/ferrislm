// verification-level: V5
//! Acceptance test for `L145.C.1`: End-to-end VLM image chat completion (`docs/design/llama_cpp_parity_ecosystem.md` §5.3).
//!
//! Verifies that `POST /v1/chat/completions` with an `image_url` (`data:image/png;base64,...`)
//! content part against a tiny VLM fixture with an attached `mmproj-*.gguf` projector:
//! 1. Lowers the image content part onto the prefill `PromptPlan` (`PlanSegment::Media` + `MediaSlot`).
//! 2. Runs vision encoding (`Model::encode_image_bytes` -> `assemble_prompt_plan_embeddings`) and
//!    prefills the combined text + visual token sequence through the engine to return HTTP 200 OK.
//! 3. Produces distinct visual embeddings in the prefill residual buffer for distinct base64 images.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use flm_engine::{
    ComputeDevice, Engine,
    prefill::{assemble_prompt_plan_embeddings, collect_prompt_plan_gather_and_scatter},
};
use flm_runtime::{Runtime, RuntimeOptions};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GgufMetadataValue, GgufTensorType, build_gguf_v3_bytes,
};
use flm_serve::{
    AppState, InferenceBackend, RuntimeBackend, ServeConfig,
    backend::{ChatTemplateStyle, ModelDescriptor},
    build_router,
};
use flm_testkit::tiny::llama::{LlamaVariant, TinyLlamaSpec};
use flm_tokenizer::plan::{MediaKind, PlanSegment};
use tower::ServiceExt;

const TEST_VLM_MODEL_ID: &str = "tiny-vlm-qwen25vl";

/// 1x1 red PNG encoded as a `data:image/png;base64,...` URI.
const DATA_URL_PNG_RED: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/// 1x1 blue PNG encoded as a `data:image/png;base64,...` URI.
const DATA_URL_PNG_BLUE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPj/HwADBwIAMCbHYQAAAABJRU5ErkJggg==";

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn seeded_f32(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let rem = match u8::try_from((i * 11 + seed * 19) % 37).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            (f32::from(rem) - 18.0) * 0.025
        })
        .collect()
}

fn u32_val(v: usize) -> GgufMetadataValue {
    GgufMetadataValue::U32(u32::try_from(v).expect("fits u32"))
}

fn u64_dim(v: usize) -> u64 {
    u64::try_from(v).expect("fits u64")
}

fn write_tiny_mmproj_gguf(path: &Path, projection_dim: usize) {
    let patch_size = 4_usize;
    let temporal_patch_size = 2_usize;
    let hidden_size = 16_usize;
    let intermediate_size = 32_usize;
    let num_layers = 2_usize;
    let num_heads = 4_usize;
    let spatial_merge_size = 2_usize;
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let merged_dim = hidden_size * spatial_merge_size * spatial_merge_size;

    let metadata: Vec<(&str, GgufMetadataValue)> = vec![
        (
            "general.architecture",
            GgufMetadataValue::String("clip".to_owned()),
        ),
        ("clip.has_vision_encoder", GgufMetadataValue::U32(1)),
        (
            "clip.projector_type",
            GgufMetadataValue::String("qwen2.5vl_merger".to_owned()),
        ),
        ("clip.vision.image_size", GgufMetadataValue::U32(28)),
        ("clip.vision.patch_size", u32_val(patch_size)),
        (
            "clip.vision.temporal_patch_size",
            u32_val(temporal_patch_size),
        ),
        ("clip.vision.embedding_length", u32_val(hidden_size)),
        (
            "clip.vision.feed_forward_length",
            u32_val(intermediate_size),
        ),
        ("clip.vision.block_count", u32_val(num_layers)),
        ("clip.vision.attention.head_count", u32_val(num_heads)),
        ("clip.vision.projection_dim", u32_val(projection_dim)),
        (
            "clip.vision.spatial_merge_size",
            u32_val(spatial_merge_size),
        ),
    ];

    let mut specs: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    let mut push = |name: &str, dims: Vec<u64>, vals: &[f32]| {
        specs.push((
            name.to_owned(),
            dims,
            GgufTensorType::F32,
            f32_to_le_bytes(vals),
        ));
    };

    push(
        "v.patch_embd.weight",
        vec![u64_dim(patch_dim), u64_dim(hidden_size)],
        &seeded_f32(hidden_size * patch_dim, 1),
    );
    push(
        "v.patch_embd.bias",
        vec![u64_dim(hidden_size)],
        &seeded_f32(hidden_size, 2),
    );
    push(
        "v.post_ln.weight",
        vec![u64_dim(hidden_size)],
        &vec![1.0_f32; hidden_size],
    );
    push(
        "v.post_ln.bias",
        vec![u64_dim(hidden_size)],
        &vec![0.0_f32; hidden_size],
    );

    for l in 0..num_layers {
        push(
            &format!("v.blk.{l}.ln1.weight"),
            vec![u64_dim(hidden_size)],
            &vec![1.0_f32; hidden_size],
        );
        push(
            &format!("v.blk.{l}.ln1.bias"),
            vec![u64_dim(hidden_size)],
            &vec![0.0_f32; hidden_size],
        );
        push(
            &format!("v.blk.{l}.attn_qkv.weight"),
            vec![u64_dim(hidden_size), u64_dim(3 * hidden_size)],
            &seeded_f32(3 * hidden_size * hidden_size, 10 + l),
        );
        push(
            &format!("v.blk.{l}.attn_out.weight"),
            vec![u64_dim(hidden_size), u64_dim(hidden_size)],
            &seeded_f32(hidden_size * hidden_size, 20 + l),
        );
        push(
            &format!("v.blk.{l}.ln2.weight"),
            vec![u64_dim(hidden_size)],
            &vec![1.0_f32; hidden_size],
        );
        push(
            &format!("v.blk.{l}.ln2.bias"),
            vec![u64_dim(hidden_size)],
            &vec![0.0_f32; hidden_size],
        );
        push(
            &format!("v.blk.{l}.ffn_up.weight"),
            vec![u64_dim(hidden_size), u64_dim(intermediate_size)],
            &seeded_f32(intermediate_size * hidden_size, 30 + l),
        );
        push(
            &format!("v.blk.{l}.ffn_down.weight"),
            vec![u64_dim(intermediate_size), u64_dim(hidden_size)],
            &seeded_f32(hidden_size * intermediate_size, 40 + l),
        );
    }

    push(
        "mm.0.norm.weight",
        vec![u64_dim(merged_dim)],
        &vec![1.0_f32; merged_dim],
    );
    push(
        "mm.0.weight",
        vec![u64_dim(merged_dim), u64_dim(merged_dim)],
        &seeded_f32(merged_dim * merged_dim, 50),
    );
    push(
        "mm.2.weight",
        vec![u64_dim(merged_dim), u64_dim(projection_dim)],
        &seeded_f32(projection_dim * merged_dim, 60),
    );

    let refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_gguf_v3_bytes(&metadata, &refs, GGUF_DEFAULT_ALIGNMENT)
        .expect("build synthetic mmproj gguf");
    std::fs::write(path, bytes).expect("write synthetic mmproj gguf");
}

#[tokio::test]
async fn test_vlm_image_chat_completions_e2e_reaches_prefill_plan() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let model_dir = temp_dir.path().join("vlm_fixture");
    let spill_dir = temp_dir.path().join("spill");
    std::fs::create_dir_all(&spill_dir).expect("create spill_dir");

    let mut spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.vocab_size = 512;
    spec.create_in_dir(&model_dir)
        .expect("create tiny llama checkpoint");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(&model_dir, spec.vocab_size)
        .expect("write tiny tokenizer");

    let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = flm_model::loader::load_model_from_dir(Arc::clone(&device), &model_dir)
        .expect("load base model from model_dir");
    let mmproj_path = model_dir.join("mmproj-qwen25vl-f32.gguf");
    write_tiny_mmproj_gguf(&mmproj_path, model.config.hidden_size);
    let mmproj_meta = model
        .attach_mmproj_gguf(&mmproj_path)
        .expect("attach mmproj to model");
    assert_eq!(mmproj_meta.projector_kind.canonical_name(), "qwen2_5_vl");
    assert!(model.vision_projector.is_some());
    let tokenizer =
        flm_tokenizer::load_tokenizer_from_dir(&model_dir).expect("load tiny tokenizer");
    let engine = Engine::new(
        Arc::new(model),
        tokenizer,
        flm_common::GenerationConfig::default(),
    )
    .expect("construct Engine with attached mmproj");

    let engine = Arc::new(engine);
    let mut rt_opts = RuntimeOptions::concurrent();
    rt_opts.state_tiering.spill_dir = Some(spill_dir.clone());
    let runtime = Arc::new(Runtime::new(Arc::clone(&engine), rt_opts).expect("create Runtime"));

    let descriptor = ModelDescriptor::from_model_dir(&model_dir).expect("model descriptor");
    let backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), TEST_VLM_MODEL_ID)
            .with_chat_template_style(ChatTemplateStyle::ChatMl)
            .with_model_descriptor(descriptor)
            .with_prefix_ring_dir(spill_dir),
    );
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let state =
        AppState::new(dyn_backend, ServeConfig::default()).with_runtime(Arc::clone(&runtime));
    let app = build_router(Arc::new(state));

    // 1. POST /v1/chat/completions with a red PNG data URL
    let req_body_red = serde_json::json!({
        "model": TEST_VLM_MODEL_ID,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "What color is this pixel?" },
                    { "type": "image_url", "image_url": { "url": DATA_URL_PNG_RED } }
                ]
            }
        ],
        "max_tokens": 4,
        "temperature": 0.0,
        "seed": 42
    });

    let response_red = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_body_red.to_string()))
                .expect("build request"),
        )
        .await
        .expect("execute request");

    assert_eq!(response_red.status(), StatusCode::OK);
    let body_bytes_red = to_bytes(response_red.into_body(), 1 << 20)
        .await
        .expect("collect body");
    let json_red: serde_json::Value =
        serde_json::from_slice(&body_bytes_red).expect("parse response json");
    assert!(
        json_red["choices"][0]["message"]["content"].is_string(),
        "Expected string content in choices[0].message.content: {json_red}"
    );
    assert!(
        json_red["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
        "Expected positive prompt_tokens in usage: {json_red}"
    );

    // Inspect the PromptPlan that reached prefill on RuntimeBackend
    let plan_red = backend
        .last_prompt_plan()
        .expect("RuntimeBackend must record the PromptPlan reaching prefill");
    assert!(
        plan_red.has_media(),
        "PromptPlan reaching prefill must contain a media slot"
    );
    assert_eq!(plan_red.media().len(), 1);
    assert_eq!(plan_red.media()[0].kind, MediaKind::Image);

    let media_segments: Vec<_> = plan_red
        .segments()
        .iter()
        .filter_map(|seg| match seg {
            PlanSegment::Media { slot, kind, grid } => Some((*slot, *kind, *grid)),
            _ => None,
        })
        .collect();
    assert_eq!(
        media_segments.len(),
        1,
        "PromptPlan must contain exactly 1 PlanSegment::Media segment"
    );
    let (slot_id, kind, grid) = media_segments[0];
    assert_eq!(slot_id.as_usize(), 0);
    assert_eq!(kind, MediaKind::Image);
    assert_eq!(
        grid.token_count(),
        flm_serve::api::chat::DEFAULT_SERVE_IMAGE_GRID.token_count()
    );

    let bracket_media_plan = |plan: &flm_tokenizer::PromptPlan| -> flm_tokenizer::PromptPlan {
        let ids = plan.ids().to_vec();
        assert!(
            ids.len() >= 2,
            "Expected at least 2 text tokens in PromptPlan, got {}",
            ids.len()
        );
        let slot = plan.media()[0].clone();
        let grid = slot.grid;
        let kind = slot.kind;
        let total_ids = u32::try_from(ids.len()).expect("ids len fits u32");
        let segments = vec![
            PlanSegment::Text { ids: 0..1 },
            PlanSegment::Media {
                slot: flm_tokenizer::MediaSlotId::new(0),
                kind,
                grid,
            },
            PlanSegment::Text { ids: 1..total_ids },
        ];
        flm_tokenizer::PromptPlan::new(
            ids,
            segments,
            vec![slot],
            flm_tokenizer::PositionPlan::Linear,
        )
    };

    let bracketed_red = bracket_media_plan(&plan_red);
    let schedule_red = collect_prompt_plan_gather_and_scatter(&bracketed_red)
        .expect("compile gather/scatter schedule");
    assert_eq!(schedule_red.media_scatters.len(), 1);
    assert_eq!(
        schedule_red.media_scatters[0].num_rows,
        flm_serve::api::chat::DEFAULT_SERVE_IMAGE_GRID.token_count()
    );

    let hidden_size = engine.model.config.hidden_size;
    let mut residual_red = vec![0.0_f32; bracketed_red.len() * hidden_size];
    assemble_prompt_plan_embeddings(&engine.model, &bracketed_red, &[], &mut residual_red)
        .expect("assemble_prompt_plan_embeddings for red image");

    // 2. POST /v1/chat/completions with a blue PNG data URL
    let req_body_blue = serde_json::json!({
        "model": TEST_VLM_MODEL_ID,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "What color is this pixel?" },
                    { "type": "image_url", "image_url": { "url": DATA_URL_PNG_BLUE } }
                ]
            }
        ],
        "max_tokens": 4,
        "temperature": 0.0,
        "seed": 42
    });

    let response_blue = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_body_blue.to_string()))
                .expect("build request"),
        )
        .await
        .expect("execute request");
    assert_eq!(response_blue.status(), StatusCode::OK);

    let plan_blue = backend
        .last_prompt_plan()
        .expect("RuntimeBackend must record blue PromptPlan");
    assert_ne!(
        plan_red.media()[0].digest,
        plan_blue.media()[0].digest,
        "Distinct base64 PNG payloads must produce distinct MediaSlot digests on the PromptPlan"
    );

    let bracketed_blue = bracket_media_plan(&plan_blue);
    let mut residual_blue = vec![0.0_f32; bracketed_blue.len() * hidden_size];
    assemble_prompt_plan_embeddings(&engine.model, &bracketed_blue, &[], &mut residual_blue)
        .expect("assemble_prompt_plan_embeddings for blue image");
    assert_ne!(
        residual_red, residual_blue,
        "Distinct images must scatter distinct visual token embeddings into the prefill residual buffer"
    );
}

fn assert_dynamic_row_expansion_prefill(engine: &Engine) {
    use flm_engine::prefill::multimodal::{
        rebuild_prompt_plan_with_actual_row_counts, resolve_dynamic_media_plan_and_embeddings,
    };
    use flm_tokenizer::{MediaGrid, MediaRef, MediaSlot, MediaSource, PositionPlan, PromptPlan};

    let initial_slot = MediaSlot::new(
        MediaRef::from_bytes(b"dynamic-img").as_bytes(),
        MediaKind::Image,
        MediaGrid::new(1, 16, 16),
        MediaSource::Bytes(b"dynamic-img".to_vec()),
    );
    let mut initial_plan = PromptPlan::new_empty(PositionPlan::Linear);
    let sid = initial_plan.add_media_slot(initial_slot);
    initial_plan.push_tokens(&[1, 2, 3]);
    initial_plan.push_media_segment(sid, MediaKind::Image, MediaGrid::new(1, 16, 16));
    initial_plan.push_tokens(&[4, 5]);
    assert_eq!(initial_plan.len(), 5 + 256);

    let resized_280 = rebuild_prompt_plan_with_actual_row_counts(&initial_plan, &[280])
        .expect("resize 256 -> 280 (Gemma-4)");
    assert_eq!(resized_280.len(), 5 + 280);
    assert_eq!(resized_280.media()[0].grid.token_count(), 280);

    let hidden = engine.model.config.hidden_size;
    let emb_12_a = seeded_f32(12 * hidden, 3);
    let emb_12_b = seeded_f32(12 * hidden, 9);
    let (resolved_plan, _) = resolve_dynamic_media_plan_and_embeddings(
        &engine.model,
        &initial_plan,
        &[emb_12_a.as_slice()],
    )
    .expect("resolve dynamic plan for 12 rows");
    assert_eq!(resolved_plan.len(), 5 + 12);

    let mut res_a = vec![0.0_f32; resolved_plan.len() * hidden];
    let mut res_b = vec![0.0_f32; resolved_plan.len() * hidden];
    assemble_prompt_plan_embeddings(
        &engine.model,
        &resolved_plan,
        &[emb_12_a.as_slice()],
        &mut res_a,
    )
    .expect("assemble resolved_plan a");
    assemble_prompt_plan_embeddings(
        &engine.model,
        &resolved_plan,
        &[emb_12_b.as_slice()],
        &mut res_b,
    )
    .expect("assemble resolved_plan b");
    assert_eq!(
        res_a.get(3 * hidden..15 * hidden),
        Some(emb_12_a.as_slice()),
        "Dynamic 12-row media embeddings must scatter verbatim into positions 3..15"
    );
    assert_ne!(
        res_a, res_b,
        "Gate R: distinct dynamic media embeddings must yield distinct assembled residual buffers"
    );

    let mut sess_a = engine.create_session().expect("session a");
    let mut logits_a = vec![0.0_f32; engine.model.config.vocab_size];
    engine
        .prefill_plan_with_media(
            &initial_plan,
            &[emb_12_a.as_slice()],
            &mut sess_a,
            Some(engine.prefill_chunk_size),
            &mut logits_a,
        )
        .expect("prefill with dynamic 12 != 256 rows must succeed");
    assert_eq!(sess_a.step, 5 + 12);
    assert_eq!(sess_a.token_history.len(), 5 + 12);
}

#[tokio::test]
async fn test_l208_dynamic_media_row_expansion_multi_image_and_sse_prompt_tokens() {
    use flm_serve::api::dto::{
        ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ImageUrlPayload,
        IncomingChatMessage, IncomingContentPart, IncomingMessageContent, StreamOptions,
    };

    let temp_dir = tempfile::tempdir().expect("tempdir");
    let model_dir = temp_dir.path().join("vlm_l208");
    let spill_dir = temp_dir.path().join("spill");
    std::fs::create_dir_all(&spill_dir).expect("create spill_dir");

    let mut spec = TinyLlamaSpec::new(LlamaVariant::Llama);
    spec.vocab_size = 512;
    spec.create_in_dir(&model_dir).expect("create tiny llama");
    let cfg_path = model_dir.join("config.json");
    let cfg_text = std::fs::read_to_string(&cfg_path)
        .expect("read config.json")
        .replace(
            "\"max_position_embeddings\": 512",
            "\"max_position_embeddings\": 1024",
        );
    std::fs::write(&cfg_path, cfg_text).expect("update max_position_embeddings");
    flm_testkit::tiny_tokenizer::write_tiny_tokenizer(&model_dir, spec.vocab_size)
        .expect("write tiny tokenizer");

    let device: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let mut model = flm_model::loader::load_model_from_dir(Arc::clone(&device), &model_dir)
        .expect("load base model");
    let mmproj_path = model_dir.join("mmproj-qwen25vl-f32.gguf");
    write_tiny_mmproj_gguf(&mmproj_path, model.config.hidden_size);
    let _meta = model
        .attach_mmproj_gguf(&mmproj_path)
        .expect("attach mmproj");
    let tokenizer = flm_tokenizer::load_tokenizer_from_dir(&model_dir).expect("load tokenizer");
    let engine = Arc::new(
        Engine::new(
            Arc::new(model),
            tokenizer,
            flm_common::GenerationConfig::default(),
        )
        .expect("construct Engine"),
    );

    assert_dynamic_row_expansion_prefill(&engine);

    // 2. HTTP /v1/chat/completions with 2 images (non-stream + SSE stream: true with include_usage).
    let mut rt_opts = RuntimeOptions::concurrent();
    rt_opts.state_tiering.spill_dir = Some(spill_dir.clone());
    let runtime = Arc::new(Runtime::new(Arc::clone(&engine), rt_opts).expect("Runtime"));
    let descriptor = ModelDescriptor::from_model_dir(&model_dir).expect("descriptor");
    let backend = Arc::new(
        RuntimeBackend::new_with_model(Arc::clone(&runtime), "tiny-vlm-l208")
            .with_chat_template_style(ChatTemplateStyle::ChatMl)
            .with_model_descriptor(descriptor)
            .with_model_dir(&model_dir)
            .with_prefix_ring_dir(spill_dir),
    );
    let dyn_backend: Arc<dyn InferenceBackend> = backend.clone();
    let state =
        AppState::new(dyn_backend, ServeConfig::default()).with_runtime(Arc::clone(&runtime));
    let app = build_router(Arc::new(state));

    let two_img_req = ChatCompletionRequest {
        model: Some("tiny-vlm-l208".to_owned()),
        messages: vec![IncomingChatMessage {
            role: flm_serve::Role::User,
            content: Some(IncomingMessageContent::Parts(vec![
                IncomingContentPart::Text {
                    text: "First:".to_owned(),
                },
                IncomingContentPart::ImageUrl {
                    image_url: ImageUrlPayload {
                        url: DATA_URL_PNG_RED.to_owned(),
                        detail: None,
                    },
                },
                IncomingContentPart::Text {
                    text: "Second:".to_owned(),
                },
                IncomingContentPart::ImageUrl {
                    image_url: ImageUrlPayload {
                        url: DATA_URL_PNG_BLUE.to_owned(),
                        detail: None,
                    },
                },
            ])),
            ..IncomingChatMessage::user("")
        }],
        max_tokens: Some(3),
        temperature: Some(0.0),
        seed: Some(7),
        ..ChatCompletionRequest::default()
    };

    let post_req = |body_bytes: Vec<u8>| {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body_bytes))
            .expect("build request")
    };

    let resp_json = app
        .clone()
        .oneshot(post_req(serde_json::to_vec(&two_img_req).expect("ser")))
        .await
        .expect("exec");
    assert_eq!(resp_json.status(), StatusCode::OK);
    let json_bytes = to_bytes(resp_json.into_body(), 1 << 20)
        .await
        .expect("read body");
    let parsed_json: ChatCompletionResponse =
        serde_json::from_slice(&json_bytes).expect("parse 2-img response");
    let recorded_plan = backend.last_prompt_plan().expect("recorded PromptPlan");
    assert_eq!(recorded_plan.media().len(), 2);
    assert_eq!(
        parsed_json.usage.prompt_tokens,
        recorded_plan.len(),
        "Non-stream usage.prompt_tokens must equal true prefilled token count (text + 2 images)"
    );
    assert!(parsed_json.usage.prompt_tokens > 512);

    // SSE streaming with 2 images + include_usage: true.
    let mut sse_two_img = two_img_req.clone();
    sse_two_img.stream = Some(true);
    sse_two_img.stream_options = Some(StreamOptions {
        include_usage: Some(true),
    });
    let resp_sse = app
        .clone()
        .oneshot(post_req(serde_json::to_vec(&sse_two_img).expect("ser sse")))
        .await
        .expect("exec sse");
    assert_eq!(resp_sse.status(), StatusCode::OK);
    let sse_bytes = to_bytes(resp_sse.into_body(), 1 << 20)
        .await
        .expect("read sse body");
    let sse_text = String::from_utf8(sse_bytes.to_vec()).expect("utf8 sse");
    let mut usage_tokens = None;
    let mut saw_done = false;
    for line in sse_text.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data.trim() == "[DONE]" {
            saw_done = true;
            continue;
        }
        if !data.trim().is_empty() {
            let chunk: ChatCompletionChunk = serde_json::from_str(data).expect("chunk");
            if let Some(u) = chunk.usage {
                usage_tokens = Some(u.prompt_tokens);
            }
        }
    }
    assert!(saw_done, "SSE multimodal stream must end with [DONE]");
    assert_eq!(
        usage_tokens,
        Some(recorded_plan.len()),
        "SSE usage.prompt_tokens must equal true prefilled token count (text + 2 images)"
    );

    // Empty modalities array must fail loudly with 422.
    let mut bad_mod_req = two_img_req;
    bad_mod_req.modalities = Some(Vec::new());
    let resp_422 = app
        .oneshot(post_req(serde_json::to_vec(&bad_mod_req).expect("ser 422")))
        .await
        .expect("exec 422");
    assert_eq!(resp_422.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let err_bytes = to_bytes(resp_422.into_body(), 1 << 20)
        .await
        .expect("read 422");
    assert!(
        String::from_utf8(err_bytes.to_vec())
            .expect("utf8 422")
            .contains("invalid_modalities")
    );
}

#[derive(Debug)]
struct StrictSpecialOptionsBackend {
    model: String,
    style: ChatTemplateStyle,
    config_tokens: Option<flm_serve::api::multimodal_plan::MultimodalConfigTokens>,
    special_vocab: std::collections::BTreeMap<String, u32>,
}

impl StrictSpecialOptionsBackend {
    fn new(model: &str, style: ChatTemplateStyle) -> Self {
        Self {
            model: model.to_owned(),
            style,
            config_tokens: None,
            special_vocab: std::collections::BTreeMap::new(),
        }
    }

    fn encode_impl(&self, prompt: &str, options: flm_tokenizer::EncodeOptions) -> Vec<u32> {
        if options.parse_special {
            let mut out = Vec::new();
            if options.add_special {
                out.push(1);
            }
            let mut rest = prompt;
            while !rest.is_empty() {
                let mut earliest: Option<(usize, usize, u32)> = None;
                for (tok_str, &id) in &self.special_vocab {
                    if let Some(pos) = rest.find(tok_str.as_str()) {
                        let better = earliest.is_none_or(|(best_pos, _, _)| pos < best_pos);
                        if better {
                            earliest = Some((pos, tok_str.len(), id));
                        }
                    }
                }
                if let Some((pos, tok_len, id)) = earliest {
                    if let Some(prefix) = rest.get(..pos) {
                        for b in prefix.bytes() {
                            out.push(u32::from(b).saturating_add(10));
                        }
                    }
                    out.push(id);
                    rest = rest.get(pos.saturating_add(tok_len)..).unwrap_or("");
                } else {
                    for b in rest.bytes() {
                        out.push(u32::from(b).saturating_add(10));
                    }
                    break;
                }
            }
            return if out.is_empty() { vec![2] } else { out };
        }
        // When `parse_special == false` (NO_SPECIAL), shatter everything into ASCII bytes!
        let ids: Vec<u32> = prompt
            .bytes()
            .map(|b| u32::from(b).saturating_add(10))
            .collect();
        if ids.is_empty() { vec![2] } else { ids }
    }
}

impl InferenceBackend for StrictSpecialOptionsBackend {
    fn model_name(&self) -> &str {
        &self.model
    }

    fn chat_template_style(
        &self,
    ) -> Result<ChatTemplateStyle, flm_serve::backend::ChatTemplateStyleError> {
        Ok(self.style)
    }

    fn model_descriptor(&self) -> ModelDescriptor {
        ModelDescriptor::unknown()
    }

    fn multimodal_config_tokens(
        &self,
    ) -> Option<flm_serve::api::multimodal_plan::MultimodalConfigTokens> {
        self.config_tokens.clone()
    }

    fn max_context_length(&self) -> Option<usize> {
        Some(8_192)
    }

    fn encode(&self, prompt: &str, add_special: bool) -> Result<Vec<u32>, String> {
        Ok(self.encode_impl(prompt, flm_tokenizer::EncodeOptions::from(add_special)))
    }

    fn encode_with_options(
        &self,
        prompt: &str,
        options: flm_tokenizer::EncodeOptions,
    ) -> Result<Vec<u32>, String> {
        Ok(self.encode_impl(prompt, options))
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, String> {
        if let [single] = tokens {
            for (text, &id) in &self.special_vocab {
                if id == *single {
                    return Ok(text.clone());
                }
            }
        }
        Ok("ok".to_owned())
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
        callback: &mut dyn FnMut(&str, u32) -> Result<bool, String>,
    ) -> Result<String, String> {
        let keep = callback("ok", 1)?;
        assert!(keep);
        Ok("ok".to_owned())
    }

    fn adapter_name(&self) -> String {
        flm_serve::names::MOCK_ADAPTER_NAME.to_owned()
    }
}

#[test]
fn test_l208_p0_1_p0_5_p1_1_delimiters_template_continuation_d1_omni_and_hex_store_ref() {
    use base64::Engine as _;
    use flm_serve::api::{
        chat::lower_chat_request_to_prompt_plan,
        dto::{
            ChatCompletionRequest, ImageUrlPayload, IncomingChatMessage, IncomingContentPart,
            IncomingMessageContent, InputAudioPayload,
        },
        multimodal_plan::{
            MultimodalConfigTokens, PendingMediaAttachment, ResolvedMultimodalDelimiters,
            splice_media_at_placeholder_tokens,
        },
    };
    use flm_tokenizer::{MediaRef, MediaSource};

    let cfg = ServeConfig::default();

    // 1. P0-1 + P0-5: `d1-Omni-2B-Q8_0.gguf` style (no config.json, paired vision 125009/125010,
    //    unpaired `<|audio_start|>` = 125012 and NO `<|audio_end|>`, plus `<|im_start|>`/`<|im_end|>`).
    let mut d1_omni =
        StrictSpecialOptionsBackend::new("d1-Omni-2B-Q8_0", ChatTemplateStyle::ChatMl);
    d1_omni
        .special_vocab
        .insert("<|im_start|>".to_owned(), 125_001);
    d1_omni
        .special_vocab
        .insert("<|im_end|>".to_owned(), 125_002);
    d1_omni
        .special_vocab
        .insert("<|vision_start|>".to_owned(), 125_009);
    d1_omni
        .special_vocab
        .insert("<|vision_end|>".to_owned(), 125_010);
    d1_omni
        .special_vocab
        .insert("<|audio_start|>".to_owned(), 125_012);

    // Raw whitespace-wrapped unpadded base64 audio (P1-1) + 64-char hex StoreRef image (P1-1).
    let hex_digest = MediaRef::from_bytes(b"external-store-image").to_hex();
    assert_eq!(hex_digest.len(), 64);
    let raw_b64_wrapped = format!(
        "  {}\n  {}  ",
        base64::engine::general_purpose::STANDARD_NO_PAD.encode(b"RIFF____WAVEfmt "),
        ""
    );
    let req = ChatCompletionRequest {
        model: Some("d1-Omni-2B-Q8_0".to_owned()),
        messages: vec![IncomingChatMessage {
            role: flm_serve::Role::User,
            content: Some(IncomingMessageContent::Parts(vec![
                IncomingContentPart::ImageUrl {
                    image_url: ImageUrlPayload {
                        url: hex_digest,
                        detail: None,
                    },
                },
                IncomingContentPart::InputAudio {
                    input_audio: InputAudioPayload {
                        data: raw_b64_wrapped,
                        format: "wav".to_owned(),
                    },
                },
                IncomingContentPart::Text {
                    text: "Transcribe".to_owned(),
                },
            ])),
            ..IncomingChatMessage::user("")
        }],
        ..ChatCompletionRequest::default()
    };
    let plan = lower_chat_request_to_prompt_plan(&req, &d1_omni, &cfg).expect("d1-omni plan");
    assert_eq!(plan.media().len(), 2);
    // P1-1: 64-char hex digest stays StoreRef (NOT misdecoded as 48B base64!); wrapped unpadded raw base64 decodes cleanly!
    assert!(
        matches!(plan.media()[0].source, MediaSource::StoreRef(_)),
        "64-char hex StoreRef digest must not be misdecoded as base64"
    );
    assert_eq!(
        plan.media()[1].resolve_payload_bytes().as_deref(),
        Some(b"RIFF____WAVEfmt ".as_slice()),
        "Whitespace-wrapped unpadded raw base64 input_audio must decode cleanly"
    );
    // P0-1: Post-media spans MUST keep `<|im_end|>` (125002) and `<|im_start|>` (125001) intact via TEMPLATE_CONTINUATION!
    let im_end_count = plan.ids().iter().filter(|&&id| id == 125_002).count();
    let im_start_count = plan.ids().iter().filter(|&&id| id == 125_001).count();
    assert!(
        im_end_count >= 1 && im_start_count >= 2,
        "Post-media control tokens must not shatter into ASCII BPE: ids={:?}",
        plan.ids()
    );
    // P0-5: Unpaired `<|audio_start|>` (125012) must NOT be emitted; BOTH image & audio must use paired (125009, 125010)!
    assert!(
        !plan.ids().contains(&125_012),
        "Unpaired <|audio_start|> (125012) must not be emitted without matching end token"
    );
    assert_eq!(
        plan.ids().iter().filter(|&&id| id == 125_009).count(),
        2,
        "Both image and audio must open with paired <|vision_start|> (125009)"
    );
    assert_eq!(
        plan.ids().iter().filter(|&&id| id == 125_010).count(),
        2,
        "Both image and audio must close with paired <|vision_end|> (125010)"
    );

    // 2. Qwen2.5-VL, Qwen3.5-VL, and Gemma-4 exact config.json delimiters + PLE placeholder IDs.
    let mut g4_toks = MultimodalConfigTokens::default();
    g4_toks.model_type = Some("gemma4".to_owned());
    g4_toks.boi_token_id = Some(255_999);
    g4_toks.image_token_id = Some(258_880);
    g4_toks.eoi_token_id = Some(258_882);
    g4_toks.boa_token_id = Some(256_000);
    g4_toks.audio_token_id = Some(258_881);
    g4_toks.eoa_token_id = Some(258_883);
    g4_toks.vision_soft_tokens_per_image = Some(280);
    let mut gemma4 = StrictSpecialOptionsBackend::new("gemma-4-e2b", ChatTemplateStyle::Gemma2);
    gemma4.config_tokens = Some(g4_toks);
    let plan_g4 = lower_chat_request_to_prompt_plan(&req, &gemma4, &cfg).expect("gemma4 plan");
    assert_eq!(plan_g4.media()[0].placeholder_id, Some(258_880));
    assert_eq!(plan_g4.media()[1].placeholder_id, Some(258_881));
    assert_eq!(
        plan_g4
            .flatten_tokens()
            .iter()
            .filter(|&&t| t == 258_880)
            .count(),
        280
    );
    let g4_delims = ResolvedMultimodalDelimiters::resolve(
        gemma4.config_tokens.as_ref(),
        &|s, opts| gemma4.encode_with_options(s, opts),
        &|ids| gemma4.decode(ids),
    );
    let spliced = splice_media_at_placeholder_tokens(
        &[2, 101, 258_880, 102, 258_881, 103],
        &[
            PendingMediaAttachment {
                kind: MediaKind::Image,
                media_ref: MediaRef::from_bytes(b"img"),
                inline_bytes: Some(b"img".to_vec()),
            },
            PendingMediaAttachment {
                kind: MediaKind::Audio,
                media_ref: MediaRef::from_bytes(b"aud"),
                inline_bytes: Some(b"aud".to_vec()),
            },
        ],
        &g4_delims,
        &|s, opts| gemma4.encode_with_options(s, opts),
    )
    .expect("splice_media_at_placeholder_tokens");
    assert_eq!(
        spliced.ids(),
        &[2, 101, 255_999, 258_882, 102, 256_000, 258_883, 103]
    );
}

#[tokio::test]
async fn test_l208_image_model_loader_safetensors_roundtrip_generations_and_edits() {
    use base64::Engine as _;
    use flm_model::vision::{
        MotFlowMatchingConfig, MotFlowMatchingImageGenerator, VqImageDecoderConfig,
        VqImageTokenDecoder,
    };
    use flm_serve::{
        LoadedImageModel, api::images::ImagesResponse, load_image_model_from_path, names,
    };

    #[derive(serde::Serialize, Clone)]
    struct ImageGenWirePayload {
        model: Option<String>,
        prompt: String,
        n: Option<usize>,
        size: Option<String>,
        response_format: Option<String>,
        steps: Option<usize>,
        seed: Option<u64>,
    }
    #[derive(serde::Serialize)]
    struct ImageEditWirePayload {
        model: Option<String>,
        image: String,
        prompt: String,
        n: Option<usize>,
        size: Option<String>,
        response_format: Option<String>,
        steps: Option<usize>,
        strength: Option<f32>,
        seed: Option<u64>,
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let mot_dir = tmp.path().join("mot_ckpt");
    std::fs::create_dir_all(&mot_dir).expect("create mot_dir");
    MotFlowMatchingImageGenerator::from_deterministic_seed(
        MotFlowMatchingConfig::test_fixture(),
        77,
    )
    .expect("build MoT fixture")
    .save_safetensors(mot_dir.join("model.safetensors"))
    .expect("save MoT safetensors");
    let loaded_mot = load_image_model_from_path(&mot_dir).expect("load MoT via --image-model");
    assert_eq!(loaded_mot.label(), "mot-flow-matching-image-generator");
    assert!(matches!(loaded_mot, LoadedImageModel::Generator(_)));

    let backend: Arc<dyn InferenceBackend> = Arc::new(StrictSpecialOptionsBackend::new(
        "img-host",
        ChatTemplateStyle::ChatMl,
    ));
    let app = build_router(Arc::new(
        AppState::new(backend, ServeConfig::default()).with_loaded_image_model(loaded_mot),
    ));
    let post = |uri: &str, body: Vec<u8>| {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body))
            .expect("req")
    };
    let gen_a = ImageGenWirePayload {
        model: Some("mot".to_owned()),
        prompt: "red lighthouse by calm sea".to_owned(),
        n: Some(1),
        size: Some("32x32".to_owned()),
        response_format: Some("b64_json".to_owned()),
        steps: Some(2),
        seed: Some(11),
    };
    let gen_b = ImageGenWirePayload {
        prompt: "green forest in morning mist".to_owned(),
        ..gen_a.clone()
    };
    let r_a = app
        .clone()
        .oneshot(post(
            names::PATH_V1_IMAGES_GENERATIONS,
            serde_json::to_vec(&gen_a).expect("ser"),
        ))
        .await
        .expect("a");
    let r_b = app
        .clone()
        .oneshot(post(
            names::PATH_V1_IMAGES_GENERATIONS,
            serde_json::to_vec(&gen_b).expect("ser"),
        ))
        .await
        .expect("b");
    assert_eq!(r_a.status(), StatusCode::OK);
    assert_eq!(r_b.status(), StatusCode::OK);
    let resp_a: ImagesResponse =
        serde_json::from_slice(&to_bytes(r_a.into_body(), 1 << 20).await.expect("b"))
            .expect("parse a");
    let resp_b: ImagesResponse =
        serde_json::from_slice(&to_bytes(r_b.into_body(), 1 << 20).await.expect("b"))
            .expect("parse b");
    let png_a = base64::engine::general_purpose::STANDARD
        .decode(resp_a.data[0].b64_json.as_deref().expect("b64 a"))
        .expect("png a");
    let png_b = base64::engine::general_purpose::STANDARD
        .decode(resp_b.data[0].b64_json.as_deref().expect("b64 b"))
        .expect("png b");
    assert_eq!(png_a.get(0..8), Some(b"\x89PNG\r\n\x1a\n".as_slice()));
    assert_ne!(png_a, png_b, "Gate R: distinct prompts -> distinct PNGs");

    let edit_req = ImageEditWirePayload {
        model: Some("mot".to_owned()),
        image: DATA_URL_PNG_RED.to_owned(),
        prompt: "turn sky golden".to_owned(),
        n: Some(1),
        size: Some("32x32".to_owned()),
        response_format: Some("b64_json".to_owned()),
        steps: Some(2),
        strength: Some(0.5),
        seed: Some(11),
    };
    let r_e = app
        .oneshot(post(
            names::PATH_V1_IMAGES_EDITS,
            serde_json::to_vec(&edit_req).expect("ser"),
        ))
        .await
        .expect("edit");
    assert_eq!(r_e.status(), StatusCode::OK);
    let edit_resp: ImagesResponse =
        serde_json::from_slice(&to_bytes(r_e.into_body(), 1 << 20).await.expect("e"))
            .expect("parse edit");
    let edit_png = base64::engine::general_purpose::STANDARD
        .decode(edit_resp.data[0].b64_json.as_deref().expect("edit b64"))
        .expect("edit png");
    assert_eq!(edit_png.get(0..8), Some(b"\x89PNG\r\n\x1a\n".as_slice()));

    let vq_dir = tmp.path().join("vq_ckpt");
    std::fs::create_dir_all(&vq_dir).expect("create vq_dir");
    VqImageTokenDecoder::from_deterministic_seed(VqImageDecoderConfig::test_fixture(), 55)
        .expect("build VQ fixture")
        .save_safetensors(vq_dir.join("model.safetensors"))
        .expect("save VQ safetensors");
    let loaded_vq = load_image_model_from_path(&vq_dir).expect("load VQ via --image-model");
    assert_eq!(loaded_vq.label(), "vq-image-token-decoder");
    assert!(matches!(loaded_vq, LoadedImageModel::VqDecoder(_)));
}
