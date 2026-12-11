// verification-level: V5
//! Gate R regression suite for Wave 3D `flm-web` P0 remediations & WASM RPC wiring:
//! 1. `flm_terminal_dispatch_json` handles `"parse_deeplink"`, `"parse_turn_routing_directive"`,
//!    and `"slash_command"` matching the Dart contracts in `deeplink_service.dart`,
//!    `composer_routing_override_provider.dart`, and `slash_command_evaluator.dart`.
//! 2. `CapabilityProbe` clamps `max_buffer_size` to actual WGPU/WASM allocatable limits (`DEFAULT_MAX_BUFFER_SIZE`).
//! 3. `WebLocalBackend::sessions` isolates cached sessions by `SessionId` without aliasing/clobbering.
//! 4. `prefill_attached_media_slots_if_any` preserves multimodal media KV positions across generation without `session.reset()` wiping them.
#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use flm_agent::{
    ContentPart, GenerateRequest, GenerationHandle, Message, MessageId, MessageMeta, Role,
    RunPriority, SessionExecutionMode, TokenCount, TokenEvent, types::SessionId,
};
use flm_engine::Engine;
use flm_model::modules::vision::VisionPatchProjector;
use flm_ops::CpuDevice;
use flm_tokenizer::{MediaRef, load_tokenizer_from_json};
use flm_web::{
    BrowserModelVerdict, CapabilityProbe, ProbeOptions, WebLocalBackend, WorkerHost,
    flm_terminal_dispatch_json,
};
use gpu_compute::ComputeDevice;
use serde_json::{Value, json};

const FOUR_GIB_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const EIGHT_GIB_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[test]
fn test_wasm_rpc_parse_deeplink_routing_directive_and_slash_command_contracts() {
    // 1. parse_deeplink: valid open + chat + preset, and invalid path traversal
    let ok_open_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "parse_deeplink",
            "uri": "flm://open?file=/workspace/src/main.rs&line=42"
        })
        .to_string(),
    );
    let ok_open: Value = serde_json::from_str(&ok_open_raw).expect("valid parse_deeplink JSON");
    assert_eq!(ok_open["ok"], json!(true), "got: {ok_open_raw}");
    assert_eq!(ok_open["deeplink"]["kind"], json!("open"));
    assert_eq!(ok_open["deeplink"]["file"], json!("/workspace/src/main.rs"));
    assert_eq!(ok_open["deeplink"]["line"], json!(42));

    let bad_open_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "parse_deeplink",
            "uri": "flm://open?file=/workspace/../etc/passwd"
        })
        .to_string(),
    );
    let bad_open: Value = serde_json::from_str(&bad_open_raw).expect("valid error JSON");
    assert_eq!(bad_open["ok"], json!(false), "got: {bad_open_raw}");
    assert!(
        bad_open.get("type").is_none() && bad_open.get("status").is_none(),
        "parse_deeplink validation error must use {{ok:false,error:...}} without terminal_rpc_error so RustMarkdownBridge preserves error message: {bad_open_raw}"
    );

    // 2. parse_turn_routing_directive: disable_cloud, force_cloud_with_pre_agent, pin_model_id, pin_tier
    let disable_cloud_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "parse_turn_routing_directive",
            "op": "parse_turn_routing_directive",
            "cloud_policy": "disable_cloud",
            "pin_model_id": null,
            "pin_tier": null
        })
        .to_string(),
    );
    let disable_cloud: Value =
        serde_json::from_str(&disable_cloud_raw).expect("valid routing directive JSON");
    assert_eq!(
        disable_cloud,
        json!({
            "kind": "smart_schedule",
            "cloud_policy": "disable_cloud"
        })
    );

    let force_cloud_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "parse_turn_routing_directive",
            "cloud_policy": "force_cloud_with_pre_agent"
        })
        .to_string(),
    );
    let force_cloud: Value =
        serde_json::from_str(&force_cloud_raw).expect("valid force_cloud JSON");
    assert_eq!(
        force_cloud,
        json!({
            "kind": "smart_schedule",
            "cloud_policy": "force_cloud_with_pre_agent"
        })
    );

    let pin_model_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "parse_turn_routing_directive",
            "cloud_policy": "disable_cloud",
            "pin_model_id": "edge0-8b",
            "pin_tier": "large"
        })
        .to_string(),
    );
    let pin_model: Value = serde_json::from_str(&pin_model_raw).expect("valid pin_model JSON");
    assert_eq!(
        pin_model,
        json!({
            "kind": "pin_model",
            "model_id": "edge0-8b"
        })
    );

    let pin_tier_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "parse_turn_routing_directive",
            "pin_tier": "small_cloud"
        })
        .to_string(),
    );
    let pin_tier: Value = serde_json::from_str(&pin_tier_raw).expect("valid pin_tier JSON");
    assert_eq!(
        pin_tier,
        json!({
            "kind": "pin_tier",
            "tier": "small_cloud"
        })
    );

    // 3. slash_command: structured SlashCommandOutcome JSON contract
    let think_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "slash_command",
            "conv_id": "conv-web-1",
            "command": "/think on"
        })
        .to_string(),
    );
    let think_json: Value = serde_json::from_str(&think_raw).expect("valid slash_command JSON");
    assert_eq!(
        think_json,
        json!({
            "kind": "thinking_changed",
            "mode": "on"
        })
    );

    let clear_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "slash_command",
            "conv_id": "conv-web-1",
            "command": "/clear"
        })
        .to_string(),
    );
    let clear_json: Value = serde_json::from_str(&clear_raw).expect("valid /clear JSON");
    assert_eq!(clear_json, json!({ "kind": "clear" }));

    let rewind_raw = flm_terminal_dispatch_json(
        &json!({
            "type": "slash_command",
            "conv_id": "conv-web-1",
            "command": "/rewind 2 both"
        })
        .to_string(),
    );
    let rewind_json: Value = serde_json::from_str(&rewind_raw).expect("valid /rewind JSON");
    assert_eq!(rewind_json["kind"], json!("rewound"));
    assert_eq!(rewind_json["turns"], json!(2));
    assert_eq!(rewind_json["mode"], json!("both"));
}

fn flm_tiny_fixture_dir() -> Result<&'static Path, &'static str> {
    static FIXTURE: std::sync::OnceLock<Result<(tempfile::TempDir, std::path::PathBuf), String>> =
        std::sync::OnceLock::new();
    let res = FIXTURE.get_or_init(|| {
        let td = tempfile::TempDir::new()
            .map_err(|e| format!("create tempdir for flm-tiny fixture: {e}"))?;
        let out_dir = td.path().join("flm-tiny");
        let script =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/gen_tiny_hf_fixture.py");
        let py_bin = if cfg!(windows) { "python" } else { "python3" };
        let status = std::process::Command::new(py_bin)
            .arg(&script)
            .arg(&out_dir)
            .status()
            .map_err(|e| format!("invoke gen_tiny_hf_fixture.py: {e}"))?;
        if !status.success() {
            return Err(format!("gen_tiny_hf_fixture.py failed: {status}"));
        }
        Ok((td, out_dir))
    });
    match res {
        Ok((_, dir)) => Ok(dir.as_path()),
        Err(msg) => Err(msg.as_str()),
    }
}

#[test]
fn test_probe_clamps_max_buffer_size_to_wgpu_allocatable_limit() {
    let unclamped_limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 10,
        max_storage_buffer_binding_size: FOUR_GIB_BYTES,
        max_buffer_size: EIGHT_GIB_BYTES,
        max_compute_invocations_per_workgroup: 256,
        max_compute_workgroup_storage_size: 16_384,
        ..wgpu::Limits::downlevel_defaults()
    };

    let tiny_dir = flm_tiny_fixture_dir().expect("flm-tiny fixture");
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let engine = Engine::load(cpu_dev, tiny_dir).expect("load flm-tiny");
    let mut big_dense_spec = engine.model.spec().clone();
    // Dense 4-bit > 2 GiB single-buffer requirement (`262_144 * 20_480 / 2 = 2.5 GiB` with tied
    // embeddings so total floor stays < 4 GiB device memory while the single weight buffer exceeds
    // WGPU's 2 GiB `DEFAULT_MAX_BUFFER_SIZE` yet sits below the unclamped 4 GiB / 8 GiB limits).
    big_dense_spec.dims.tie_word_embeddings = true;
    big_dense_spec.dims.vocab_size = 262_144;
    big_dense_spec.dims.hidden_size = 20_480;

    let verdict = CapabilityProbe::evaluate_limits_verdict(
        &ProbeOptions::for_model("custom-dense-3gib"),
        Some(&big_dense_spec),
        &unclamped_limits,
    );
    let two_gib = gpu_compute::wgpu::limits::DEFAULT_MAX_BUFFER_SIZE;
    assert!(
        matches!(
            verdict,
            Some(
                BrowserModelVerdict::ExceedsBufferLimit { limit, .. }
                | BrowserModelVerdict::ExceedsBindingLimit { limit, .. }
            ) if limit <= two_gib
        ),
        "probe must clamp both 4 GiB max_storage_buffer_binding_size and 8 GiB max_buffer_size to WGPU's 2 GiB ceiling ({two_gib}), got {verdict:?}"
    );
}

async fn drain_handle_text(mut handle: flm_web::WebGenerationHandle) -> String {
    let mut out = String::new();
    while let Some(ev) = handle.next_event().await {
        if let TokenEvent::Content(text) = ev {
            out.push_str(&text);
        }
    }
    out
}

fn build_vision_web_local_backend(
    tiny_dir: &Path,
) -> Result<WebLocalBackend, Box<dyn std::error::Error>> {
    let tok_bytes = std::fs::read(tiny_dir.join("tokenizer.json"))?;
    let tok_val: Value = serde_json::from_slice(&tok_bytes)?;
    let tokenizer = load_tokenizer_from_json(&tok_val)?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let config_bytes = std::fs::read(tiny_dir.join("config.json"))?;
    let st = Arc::new(flm_safetensors::SafeTensors::open(
        tiny_dir.join("model.safetensors"),
    )?);
    let mut model = flm_model::Model::from_safetensors_bytes(&config_bytes, &st, cpu_dev)?;
    let hidden = model.config.hidden_size;
    let patch_size = 2_usize;
    let patch_dim = patch_size * patch_size * 3;
    let proj_weights: Vec<f32> = (0..(hidden * patch_dim))
        .map(|i| {
            let v = match u16::try_from((i % 19) + 1).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 1,
            };
            (f32::from(v) * 0.25 - 2.0) * 16.0
        })
        .collect();
    let proj_bias = vec![0.5_f32; hidden];
    model.vision_projector = Some(Arc::new(VisionPatchProjector::new(
        patch_size,
        hidden,
        proj_weights,
        Some(proj_bias),
    )?));
    let engine = Arc::new(
        Engine::new(
            Arc::new(model),
            Arc::clone(&tokenizer),
            flm_common::GenerationConfig::default(),
        )?
        .with_force_cpu(true),
    );
    Ok(WebLocalBackend::from_engine(engine, tokenizer))
}

fn make_text_generate_request(sid: &str, text: &str) -> GenerateRequest {
    GenerateRequest {
        messages: vec![Message {
            id: MessageId::new("u1"),
            role: Role::User,
            content: vec![ContentPart::Text(text.to_owned())],
            meta: MessageMeta::default(),
        }],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        enable_thinking: None,
        reasoning_budget: None,
        max_tokens: Some(TokenCount::new(2)),
        session_id: Some(SessionId::new(sid)),
        priority: RunPriority::Interactive,
        mode: SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: Some(7),
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    }
}

fn assert_multimodal_prefill_modulates_logits(
    engine: &Engine,
    dark_ppm: &[u8],
    bright_ppm: &[u8],
    text_ids: &[u32],
) -> Result<(), Box<dyn std::error::Error>> {
    let run_with_image = |ppm: &[u8]| -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let media_ref = MediaRef::from_bytes(ppm);
        let grid = flm_tokenizer::MediaGrid::new(1, 2, 2);
        let slot = flm_tokenizer::MediaSlot::new(
            media_ref.as_bytes(),
            flm_tokenizer::MediaKind::Image,
            grid,
            flm_tokenizer::MediaSource::Bytes(ppm.to_vec()),
        );
        let mut plan = flm_tokenizer::PromptPlan::new_empty(flm_tokenizer::PositionPlan::Linear);
        plan.push_token(1);
        let slot_id = plan.add_media_slot(slot);
        plan.push_media_segment(slot_id, flm_tokenizer::MediaKind::Image, grid);
        plan.push_token(2);
        let mut session = engine.create_session()?;
        let mut logits = vec![0.0_f32; engine.model.config.vocab_size];
        flm_engine::prefill::prefill_plan_with_media(
            &engine.model,
            &plan,
            &[],
            &mut session,
            None,
            &mut logits,
        )?;
        engine
            .model
            .forward(text_ids, &mut session.model_state, &mut logits)?;
        Ok(logits)
    };
    let dark_logits = run_with_image(dark_ppm)?;
    let bright_logits = run_with_image(bright_ppm)?;
    let max_diff = dark_logits
        .iter()
        .zip(&bright_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 1e-6,
        "dark vs bright PPM image prefill must modulate post-text-prefill logits (max_diff={max_diff})"
    );
    Ok(())
}

async fn assert_unregistered_and_text_only_media_fail_loudly(
    backend: &WebLocalBackend,
    tiny_dir: &Path,
    dark_hex: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let unregistered_hex = "feedfacefeedfacefeedfacefeedfacefeedfacefeedfacefeedfacefeedface";
    let unreg_xml_req = make_text_generate_request(
        "session-unreg",
        &format!(
            "Inspect <attachment name=\"missing.png\" mime_type=\"image/png\" hash=\"{unregistered_hex}\" />"
        ),
    );
    assert!(
        backend
            .execute_generation_pipeline(&unreg_xml_req)
            .await
            .is_err(),
        "unregistered <attachment> hash must fail loudly instead of substituting 32-byte digest as fake image bytes"
    );

    let text_only_engine =
        Arc::new(Engine::load(Arc::new(CpuDevice::new()), tiny_dir)?.with_force_cpu(true));
    let tok = backend
        .tokenizer()
        .ok_or("vision backend missing tokenizer")?;
    let text_only_backend = WebLocalBackend::from_engine(text_only_engine, Arc::clone(tok));
    let unsupported_media_req = make_text_generate_request(
        "session-unsupported-mm",
        &format!("[Image: test.ppm sha256={dark_hex}] Describe:"),
    );
    assert!(
        text_only_backend
            .execute_generation_pipeline(&unsupported_media_req)
            .await
            .is_err(),
        "attached image on text-only model lacking vision_projector must fail loudly instead of silently dropping media"
    );
    Ok(())
}

fn encode_image_embeddings_max_diff(
    engine: &Engine,
    dark_bytes: &[u8],
    bright_bytes: &[u8],
) -> flm_common::Result<f32> {
    let dark_emb = engine.model.encode_image_bytes(dark_bytes, 2, 2)?;
    let bright_emb = engine.model.encode_image_bytes(bright_bytes, 2, 2)?;
    Ok(dark_emb
        .iter()
        .zip(bright_emb.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max))
}

#[tokio::test]
async fn test_web_local_backend_isolates_sessions_and_preserves_multimodal_media_slots() {
    let tiny_dir = flm_tiny_fixture_dir().expect("flm-tiny fixture");
    let backend = build_vision_web_local_backend(tiny_dir).expect("build vision web local backend");

    // 1. Session isolation: two distinct SessionIds sharing a prefix must NOT steal/alias each other!
    let _out_alpha_t1 = drain_handle_text(
        backend
            .execute_generation_pipeline(&make_text_generate_request(
                "session-alpha",
                "The capital of France",
            ))
            .await
            .expect("alpha turn 1"),
    )
    .await;
    let _out_beta_t1 = drain_handle_text(
        backend
            .execute_generation_pipeline(&make_text_generate_request(
                "session-beta",
                "The capital of France is Paris, and the capital of Germany is",
            ))
            .await
            .expect("beta turn 1"),
    )
    .await;
    assert_eq!(
        backend.cached_sessions_count(),
        2,
        "session-beta must NOT steal or overwrite session-alpha even when sharing a prompt prefix!"
    );

    // 2. Multimodal media prefill survival: registered dark vs bright PPM images must prefill
    //    into KV state without being wiped by `session.reset()` before text prefill + decode!
    let mut dark_ppm = b"P6\n4 4\n255\n".to_vec();
    dark_ppm.extend_from_slice(&[5_u8; 4 * 4 * 3]);
    let mut bright_ppm = b"P6\n4 4\n255\n".to_vec();
    bright_ppm.extend_from_slice(&[250_u8; 4 * 4 * 3]);
    let dark_hex = hex::encode(MediaRef::from_bytes(&dark_ppm).as_bytes());
    let bright_hex = hex::encode(MediaRef::from_bytes(&bright_ppm).as_bytes());

    let dark_req = make_text_generate_request(
        "session-mm-dark",
        &format!("[Image: test.ppm sha256={dark_hex}] Describe:"),
    );
    let bright_req = make_text_generate_request(
        "session-mm-bright",
        &format!("[Image: test.ppm sha256={bright_hex}] Describe:"),
    );
    let mut dark_progress_total = None;
    let mut dark_budget = flm_engine::YieldBudget::default_budget();
    let out_dark = drain_handle_text(
        backend
            .execute_generation_pipeline_with_budget(&dark_req, &mut dark_budget, |_, total| {
                dark_progress_total = Some(total);
                true
            })
            .await
            .expect("dark image turn"),
    )
    .await;
    let mut bright_progress_total = None;
    let mut bright_budget = flm_engine::YieldBudget::default_budget();
    let out_bright = drain_handle_text(
        backend
            .execute_generation_pipeline_with_budget(&bright_req, &mut bright_budget, |_, total| {
                bright_progress_total = Some(total);
                true
            })
            .await
            .expect("bright image turn"),
    )
    .await;
    assert!(!out_dark.is_empty() && !out_bright.is_empty());

    let eng_ref = backend.engine().expect("engine");
    let tok_ref = backend.tokenizer().expect("tokenizer");
    let dark_prompt_text = flm_web::prompt_media::collect_prompt_text_for_model_with_tools(
        &dark_req.messages,
        None,
        &dark_req.tools,
    )
    .expect("collect dark prompt text");
    let text_only_ids = tok_ref
        .encode(&dark_prompt_text, false)
        .expect("encode dark prompt text");
    // Inline lowering strips `[Image: test.ppm sha256=...]` and prefills `<|im_start|>user\n`,
    // the media segment, and 1 closing token inside `media_prefix_plan`, leaving only the
    // post-media suffix (`Describe:<|im_end|>\n<|im_start|>assistant\n`) for async prefill.
    let post_media_span_ids = tok_ref
        .encode_with_options(
            " Describe:<|im_end|>\n<|im_start|>assistant\n",
            flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION,
        )
        .expect("encode post-media span");
    let expected_inline_suffix_len = post_media_span_ids.len().saturating_sub(1);
    assert!(
        expected_inline_suffix_len > 0 && expected_inline_suffix_len < text_only_ids.len(),
        "inline media lowering must strip raw [Image:...] marker ({expected_inline_suffix_len} < {})",
        text_only_ids.len()
    );
    assert_eq!(
        dark_progress_total,
        Some(expected_inline_suffix_len),
        "dark Turn 1 must reuse the prefilled inline multimodal prefix without resetting"
    );
    assert_eq!(
        bright_progress_total,
        Some(expected_inline_suffix_len),
        "bright Turn 1 must reuse the prefilled inline multimodal prefix without resetting"
    );
    let emb_diff = encode_image_embeddings_max_diff(eng_ref, &dark_ppm, &bright_ppm)
        .expect("encode dark and bright PPM embeddings");
    assert!(
        emb_diff > 1e-2,
        "dark vs bright PPM must project distinct continuous embeddings (max_abs_diff={emb_diff})"
    );
    assert_multimodal_prefill_modulates_logits(eng_ref, &dark_ppm, &bright_ppm, &text_only_ids)
        .expect("multimodal prefill must modulate decode logits");

    // 3. Multi-turn follow-up after a media turn MUST reuse `[media_plan_tokens ++ prompt_ids_turn1 ++ gen_ids_turn1]`
    //    without resetting and re-prefilling Turn 1 media slots at index 0!
    let mut turn2_progress_total = None;
    let turn2_media_req = GenerateRequest {
        messages: vec![
            Message {
                id: MessageId::new("u1"),
                role: Role::User,
                content: vec![ContentPart::Text(format!(
                    "[Image: test.ppm sha256={dark_hex}] Describe:"
                ))],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("a1"),
                role: Role::Assistant,
                content: vec![ContentPart::Text(out_dark.clone())],
                meta: MessageMeta::default(),
            },
            Message {
                id: MessageId::new("u2"),
                role: Role::User,
                content: vec![ContentPart::Text("Give one more word:".to_owned())],
                meta: MessageMeta::default(),
            },
        ],
        session_id: Some(SessionId::new("session-mm-dark")),
        ..make_text_generate_request("session-mm-dark", "")
    };
    let mut budget = flm_engine::YieldBudget::default_budget();
    let _out_dark_t2 = drain_handle_text(
        backend
            .execute_generation_pipeline_with_budget(&turn2_media_req, &mut budget, |_, total| {
                turn2_progress_total = Some(total);
                true
            })
            .await
            .expect("dark image turn 2 follow-up"),
    )
    .await;
    let turn2_prompt_text = flm_web::prompt_media::collect_prompt_text_for_model_with_tools(
        &turn2_media_req.messages,
        None,
        &turn2_media_req.tools,
    )
    .expect("collect turn 2 prompt text");
    let turn2_full_text_ids = backend
        .tokenizer()
        .expect("tokenizer")
        .encode(&turn2_prompt_text, false)
        .expect("encode turn 2 prompt text");
    let reused_turn1_text_plus_decoded = text_only_ids.len() + 1;
    let expected_turn2_delta = turn2_full_text_ids
        .len()
        .saturating_sub(reused_turn1_text_plus_decoded);
    assert!(
        expected_turn2_delta < text_only_ids.len(),
        "Turn 2 delta ({expected_turn2_delta}) must be strictly smaller than full Turn 1 prompt ({})",
        text_only_ids.len()
    );
    assert_eq!(
        turn2_progress_total,
        Some(expected_turn2_delta),
        "Turn 2 after media turn must prefill only the new Turn 2 delta tokens ({expected_turn2_delta}), got {turn2_progress_total:?}"
    );
}

#[tokio::test]
async fn test_web_local_backend_rejects_anonymous_aliasing_and_unregistered_media() {
    let tiny_dir = flm_tiny_fixture_dir().expect("flm-tiny fixture");
    let backend = build_vision_web_local_backend(tiny_dir).expect("build vision web local backend");
    let mut dark_rgb = b"P6\n4 4\n255\n".to_vec();
    dark_rgb.extend_from_slice(&[5_u8; 4 * 4 * 3]);
    let dark_hex = hex::encode(MediaRef::from_bytes(&dark_rgb).as_bytes());

    // 4. Anonymous (`session_id: None`) requests sharing a prompt prefix must NEVER steal each other's SessionState!
    let anon_backend = WebLocalBackend::from_engine(
        Arc::clone(backend.engine().expect("engine")),
        Arc::clone(backend.tokenizer().expect("tokenizer")),
    );
    let mut anon_a = make_text_generate_request("unused", "The capital of France");
    anon_a.session_id = None;
    let mut anon_b =
        make_text_generate_request("unused", "The capital of France is Paris, and Italy is");
    anon_b.session_id = None;
    let out_anon_a = drain_handle_text(
        anon_backend
            .execute_generation_pipeline(&anon_a)
            .await
            .expect("anon A"),
    )
    .await;
    let out_anon_b = drain_handle_text(
        anon_backend
            .execute_generation_pipeline(&anon_b)
            .await
            .expect("anon B"),
    )
    .await;
    assert!(!out_anon_a.is_empty() && !out_anon_b.is_empty());
    assert_eq!(
        anon_backend.cached_sessions_count(),
        2,
        "anonymous session_id: None requests must NOT steal another anonymous request's mutable SessionState via prefix match"
    );

    // 5. Unregistered attachment SHA-256 and attached media on text-only models must fail loudly!
    assert_unregistered_and_text_only_media_fail_loudly(&backend, tiny_dir, &dark_hex)
        .await
        .expect("unregistered and text-only media rejection checks");
}

#[test]
fn test_deeplink_parity_with_flm_chat_and_browser_tool_call_validation() {
    // 1. Verify exact parity between flm_terminal_dispatch_json("parse_deeplink") and flm_chat::deeplink::parse_flm_deeplink
    let test_uris = [
        "flm://chat?prompt=Explain+WebGPU+workgroups",
        "FLM://CHAT?prompt=Case+insensitive+scheme",
        "flm://open?file=/workspace/crates/lib.rs&line=128#top",
        "flm://preset?id=coder-fast_1.0",
        "",
        "https://example.com/chat",
        "flm://open?file=relative/path.rs",
        "flm://open?file=/workspace/../secret",
        "flm://open?file=/workspace/%2e%2e/secret",
        "flm://open?file=/workspace\\evil.rs",
        "flm://open?file=/workspace/a.rs&line=0",
        "flm://chat?prompt=$(whoami)",
        "flm://chat?prompt=${IFS}id",
        "flm://chat?prompt=bad%00null",
        "flm://chat?prompt=bad%ZZhex",
        "flm://preset?id=bad/id",
        "flm://preset?id=bad;id",
    ];
    for uri in test_uris {
        let web_raw = flm_terminal_dispatch_json(
            &json!({
                "type": "parse_deeplink",
                "uri": uri,
            })
            .to_string(),
        );
        let web_val: Value = serde_json::from_str(&web_raw).expect("valid web deeplink JSON");
        match flm_chat::deeplink::parse_flm_deeplink(uri) {
            Ok(chat_dl) => {
                let expected_dl = serde_json::to_value(chat_dl).expect("serialize FlmDeepLink");
                assert_eq!(web_val["ok"], json!(true), "URI {uri:?}");
                assert_eq!(web_val["deeplink"], expected_dl, "URI {uri:?}");
            }
            Err(chat_err) => {
                assert_eq!(web_val["ok"], json!(false), "URI {uri:?}");
                assert_eq!(
                    web_val["error"].as_str(),
                    Some(chat_err.to_string().as_str()),
                    "error string parity mismatch on URI {uri:?}"
                );
            }
        }
    }

    // 2. Verify invalid routing directive & slash command error shapes
    let bad_route: Value = serde_json::from_str(&flm_terminal_dispatch_json(
        r#"{"type":"parse_turn_routing_directive","cloud_policy":"bogus_policy"}"#,
    ))
    .expect("bad_route json");
    assert_eq!(bad_route["ok"], json!(false));
    assert!(bad_route.get("error").is_some());

    let bad_slash: Value = serde_json::from_str(&flm_terminal_dispatch_json(
        r#"{"type":"slash_command","conv_id":"c1","command":"/nonexistent_slash_cmd"}"#,
    ))
    .expect("bad_slash json");
    assert_eq!(bad_slash["ok"], json!(false));
    assert!(
        bad_slash.get("status").is_none(),
        "slash_command parse error must omit status='error' so RustMarkdownBridge surfaces structured error: {bad_slash}"
    );
    assert!(bad_slash["error"].as_str().is_some_and(|s| !s.is_empty()));

    let btw_slash: Value = serde_json::from_str(&flm_terminal_dispatch_json(
        r#"{"type":"slash_command","conv_id":"c1","command":"/btw what is WebGPU?"}"#,
    ))
    .expect("btw_slash json");
    assert_eq!(
        btw_slash["ok"],
        json!(false),
        "/btw without active model backend must return loud {{\"ok\":false,\"error\":...}}, never fake empty answer: {btw_slash}"
    );
    assert!(btw_slash.get("answer").is_none());

    // 3. Verify execute_parsed_browser_tool_calls rejects malformed JSON, non-object JSON, and empty/whitespace tool_name!
    for (bad_name, bad_args) in [
        ("write_file", "{truncated"),
        ("write_file", "[1, 2, 3]"),
        ("write_file", "\"string_not_object\""),
        ("   ", "{\"path\":\"x.txt\",\"content\":\"hi\"}"),
    ] {
        let bad_call = flm_agent::ToolCallDelta {
            id: flm_agent::ToolCallId::new("call_bad"),
            index: 0,
            name: Some(bad_name.to_owned()),
            arguments_delta: bad_args.to_owned(),
            arguments_buffer: bad_args.to_owned(),
            is_complete: true,
            parsed_arguments: None,
        };
        let bad_out = WorkerHost::execute_parsed_browser_tool_calls(99, &[bad_call]);
        assert_eq!(bad_out.len(), 1);
        let bad_out_val: Value = serde_json::from_str(&bad_out[0]).expect("tool error JSON");
        assert_eq!(
            bad_out_val["status"],
            json!("error"),
            "case ({bad_name:?}, {bad_args:?})"
        );
    }

    // And valid write_file + read_file tool calls execute cleanly against WebTerminalSession VFS!
    let write_call = flm_agent::ToolCallDelta {
        id: flm_agent::ToolCallId::new("call_write_1"),
        index: 0,
        name: Some("write_file".to_owned()),
        arguments_delta: String::new(),
        arguments_buffer: r#"{"path":"wave3d_tool_roundtrip.txt","content":"hello_wave3d"}"#
            .to_owned(),
        is_complete: true,
        parsed_arguments: None,
    };
    let write_out = WorkerHost::execute_parsed_browser_tool_calls(100, &[write_call]);
    assert_eq!(write_out.len(), 1);
    let write_val: Value = serde_json::from_str(&write_out[0]).expect("write_file JSON");
    assert_eq!(write_val["status"], json!("ok"));
    assert_eq!(write_val["result"]["bytes_written"], json!(12));
}

#[derive(Debug)]
struct ScriptedTwoStepToolTokenizer {
    vocab_size: usize,
    saw_tool_result_in_step1: std::sync::atomic::AtomicBool,
    active_step: std::sync::atomic::AtomicUsize,
}

impl flm_tokenizer::Tokenizer for ScriptedTwoStepToolTokenizer {
    fn encode_into(
        &self,
        text: &str,
        _options: flm_tokenizer::EncodeOptions,
        _scratch: &mut flm_tokenizer::EncodeScratch,
        out: &mut Vec<u32>,
    ) -> flm_common::Result<()> {
        if text.contains("bytes_written") && text.contains("worker_loop_proof.txt") {
            self.saw_tool_result_in_step1
                .store(true, std::sync::atomic::Ordering::SeqCst);
            self.active_step
                .store(1, std::sync::atomic::Ordering::SeqCst);
            out.extend_from_slice(&[1, 2, 3, 4]);
        } else {
            self.active_step
                .store(0, std::sync::atomic::Ordering::SeqCst);
            out.extend_from_slice(&[1, 2, 3]);
        }
        Ok(())
    }

    fn decode_into(
        &self,
        _ids: &[u32],
        _options: flm_tokenizer::DecodeOptions,
        out: &mut Vec<u8>,
    ) -> flm_common::Result<()> {
        let step = self.active_step.load(std::sync::atomic::Ordering::SeqCst);
        if step == 0 {
            out.extend_from_slice(
                br#"<tool_call>{"name":"write_file","arguments":{"path":"worker_loop_proof.txt","content":"loop_ok"}}</tool_call>"#,
            );
        } else {
            out.extend_from_slice(b"Wrote 7 bytes!");
        }
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(253)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

#[tokio::test]
async fn test_worker_host_multi_step_browser_tool_call_feedback_loop() {
    let tiny_dir = flm_tiny_fixture_dir().expect("flm-tiny fixture");
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let config_bytes = std::fs::read(tiny_dir.join("config.json")).expect("read config.json");
    let st = Arc::new(
        flm_safetensors::SafeTensors::open(tiny_dir.join("model.safetensors"))
            .expect("open model.safetensors"),
    );
    let model = Arc::new(
        flm_model::Model::from_safetensors_bytes(&config_bytes, &st, cpu_dev)
            .expect("load flm-tiny model"),
    );
    let scripted_tok = Arc::new(ScriptedTwoStepToolTokenizer {
        vocab_size: model.config.vocab_size,
        saw_tool_result_in_step1: std::sync::atomic::AtomicBool::new(false),
        active_step: std::sync::atomic::AtomicUsize::new(0),
    });
    let tok_dyn: Arc<dyn flm_tokenizer::Tokenizer> = scripted_tok.clone();
    let engine = Arc::new(
        Engine::new(
            model,
            Arc::clone(&tok_dyn),
            flm_common::GenerationConfig::default(),
        )
        .expect("Engine::new"),
    );
    let backend = WebLocalBackend::from_engine(engine, tok_dyn);
    let mut host = WorkerHost::with_backend(backend);

    let mut responses = Vec::new();
    host.handle_request(
        flm_web::WorkerRequest::Generate {
            request_id: 501,
            messages: vec![Message {
                id: MessageId::new("u_tool_loop"),
                role: Role::User,
                content: vec![ContentPart::Text(
                    "Please write file worker_loop_proof.txt in workspace".to_owned(),
                )],
                meta: MessageMeta::default(),
            }],
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            max_tokens: Some(1),
            seed: None,
            session_id: Some("conv-tool-loop".to_owned()),
            enable_thinking: None,
            reasoning_budget: None,
            client_handles_tool_calls: false,
        },
        |resp| responses.push(resp),
    )
    .await
    .expect("WorkerHost::handle_request must complete multi-step tool loop");

    assert!(
        scripted_tok
            .saw_tool_result_in_step1
            .load(std::sync::atomic::Ordering::SeqCst),
        "WorkerHost must feed executed browser tool results back into Step 1 prompt instead of dropping rpc_results!"
    );
    let streamed: String = responses
        .iter()
        .filter_map(|r| match r {
            flm_web::WorkerResponse::TokenChunk {
                text,
                is_reasoning: false,
                ..
            } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed, "Wrote 7 bytes!");
    assert!(matches!(
        responses.last(),
        Some(flm_web::WorkerResponse::Finish {
            request_id: 501,
            reason
        }) if reason == "stop"
    ));

    let vfs_read: Value = serde_json::from_str(&flm_terminal_dispatch_json(
        r#"{"type":"workspace_read_file","path":"worker_loop_proof.txt"}"#,
    ))
    .expect("workspace_read_file json");
    assert_eq!(vfs_read["status"], json!("ok"));
    assert_eq!(vfs_read["content"], json!("loop_ok"));
}

#[derive(Debug)]
struct ScriptedLoopingReadOnlyTokenizer {
    vocab_size: usize,
    saw_loop_warning: std::sync::atomic::AtomicBool,
    encode_calls: std::sync::atomic::AtomicUsize,
}

impl flm_tokenizer::Tokenizer for ScriptedLoopingReadOnlyTokenizer {
    fn encode_into(
        &self,
        text: &str,
        _options: flm_tokenizer::EncodeOptions,
        _scratch: &mut flm_tokenizer::EncodeScratch,
        out: &mut Vec<u32>,
    ) -> flm_common::Result<()> {
        self.encode_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if text.contains("<loop_warning>") {
            self.saw_loop_warning
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        out.extend_from_slice(&[1, 2, 3]);
        Ok(())
    }

    fn decode_into(
        &self,
        _ids: &[u32],
        _options: flm_tokenizer::DecodeOptions,
        out: &mut Vec<u8>,
    ) -> flm_common::Result<()> {
        out.extend_from_slice(
            br#"<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>"#,
        );
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(253)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

#[tokio::test]
async fn test_worker_host_loop_detector_nudges_then_aborts_before_third_execution() {
    let tiny_dir = flm_tiny_fixture_dir().expect("flm-tiny fixture");
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let config_bytes = std::fs::read(tiny_dir.join("config.json")).expect("read config.json");
    let st = Arc::new(
        flm_safetensors::SafeTensors::open(tiny_dir.join("model.safetensors"))
            .expect("open model.safetensors"),
    );
    let model = Arc::new(
        flm_model::Model::from_safetensors_bytes(&config_bytes, &st, cpu_dev)
            .expect("load flm-tiny model"),
    );
    let loop_tok = Arc::new(ScriptedLoopingReadOnlyTokenizer {
        vocab_size: model.config.vocab_size,
        saw_loop_warning: std::sync::atomic::AtomicBool::new(false),
        encode_calls: std::sync::atomic::AtomicUsize::new(0),
    });
    let tok_dyn: Arc<dyn flm_tokenizer::Tokenizer> = loop_tok.clone();
    let engine = Arc::new(
        Engine::new(
            model,
            Arc::clone(&tok_dyn),
            flm_common::GenerationConfig::default(),
        )
        .expect("Engine::new"),
    );
    let backend = WebLocalBackend::from_engine(engine, tok_dyn);
    let mut host = WorkerHost::with_backend(backend);

    let mut responses = Vec::new();
    host.handle_request(
        flm_web::WorkerRequest::Generate {
            request_id: 602,
            messages: vec![Message {
                id: MessageId::new("u_loop_guard"),
                role: Role::User,
                content: vec![ContentPart::Text("List files in workspace".to_owned())],
                meta: MessageMeta::default(),
            }],
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            max_tokens: Some(1),
            seed: None,
            session_id: None,
            enable_thinking: None,
            reasoning_budget: None,
            client_handles_tool_calls: false,
        },
        |resp| responses.push(resp),
    )
    .await
    .expect("loop guard turn");

    assert!(
        loop_tok
            .saw_loop_warning
            .load(std::sync::atomic::Ordering::SeqCst),
        "LoopVerdict::Nudge on step 1 must inject <loop_warning> into step 2 prompt"
    );
    // Step 0 (Fresh) -> Step 1 (Nudge) -> Step 2 (Abort BEFORE executing 3rd tool call or entering Step 3):
    // exactly 3 model encode_into calls (< MAX_WORKER_TOOL_LOOP_STEPS = 4)!
    assert_eq!(
        loop_tok
            .encode_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        3,
        "LoopVerdict::Abort must stop on step 2 before running step 3"
    );
    assert!(matches!(
        responses.last(),
        Some(flm_web::WorkerResponse::Finish {
            request_id: 602,
            reason
        }) if reason == "stop"
    ));
}

#[derive(Debug)]
struct ScriptedSameStepWriteThenReadTokenizer {
    vocab_size: usize,
    encode_step: std::sync::atomic::AtomicUsize,
    saw_loop_warning: std::sync::atomic::AtomicBool,
    saw_v2_read_result: std::sync::atomic::AtomicBool,
}

impl flm_tokenizer::Tokenizer for ScriptedSameStepWriteThenReadTokenizer {
    fn encode_into(
        &self,
        text: &str,
        _options: flm_tokenizer::EncodeOptions,
        _scratch: &mut flm_tokenizer::EncodeScratch,
        out: &mut Vec<u32>,
    ) -> flm_common::Result<()> {
        let step = self
            .encode_step
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if text.contains("<loop_warning>") {
            self.saw_loop_warning
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        if step == 2 && text.contains("v2_updated_payload") {
            self.saw_v2_read_result
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        out.extend_from_slice(&[1, 2]);
        Ok(())
    }

    fn decode_into(
        &self,
        _ids: &[u32],
        _options: flm_tokenizer::DecodeOptions,
        out: &mut Vec<u8>,
    ) -> flm_common::Result<()> {
        let step = self.encode_step.load(std::sync::atomic::Ordering::SeqCst);
        match step {
            1 => out.extend_from_slice(
                br#"<tool_call>{"name":"read_file","arguments":{"path":"interleaved_same_step.txt"}}</tool_call>"#,
            ),
            2 => out.extend_from_slice(
                br#"<tool_call>{"name":"write_file","arguments":{"path":"interleaved_same_step.txt","content":"v2_updated_payload"}}</tool_call><tool_call>{"name":"read_file","arguments":{"path":"interleaved_same_step.txt"}}</tool_call>"#,
            ),
            _ => out.extend_from_slice(b"Confirmed v2"),
        }
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(253)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

#[tokio::test]
async fn test_worker_host_interleaves_per_call_mutation_epoch_within_single_step() {
    let seed_res: Value = serde_json::from_str(&flm_terminal_dispatch_json(
        r#"{"type":"workspace_write_file","path":"interleaved_same_step.txt","content":"v1_initial"}"#,
    ))
    .expect("seed write json");
    assert_eq!(seed_res["status"], json!("ok"));

    let tiny_dir = flm_tiny_fixture_dir().expect("flm-tiny fixture");
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let config_bytes = std::fs::read(tiny_dir.join("config.json")).expect("read config.json");
    let st = Arc::new(
        flm_safetensors::SafeTensors::open(tiny_dir.join("model.safetensors"))
            .expect("open model.safetensors"),
    );
    let model = Arc::new(
        flm_model::Model::from_safetensors_bytes(&config_bytes, &st, cpu_dev)
            .expect("load flm-tiny model"),
    );
    let tok = Arc::new(ScriptedSameStepWriteThenReadTokenizer {
        vocab_size: model.config.vocab_size,
        encode_step: std::sync::atomic::AtomicUsize::new(0),
        saw_loop_warning: std::sync::atomic::AtomicBool::new(false),
        saw_v2_read_result: std::sync::atomic::AtomicBool::new(false),
    });
    let tok_dyn: Arc<dyn flm_tokenizer::Tokenizer> = tok.clone();
    let engine = Arc::new(
        Engine::new(
            model,
            Arc::clone(&tok_dyn),
            flm_common::GenerationConfig::default(),
        )
        .expect("Engine::new"),
    );
    let backend = WebLocalBackend::from_engine(engine, tok_dyn);
    let mut host = WorkerHost::with_backend(backend);

    let mut responses = Vec::new();
    host.handle_request(
        flm_web::WorkerRequest::Generate {
            request_id: 603,
            messages: vec![Message {
                id: MessageId::new("u_same_step"),
                role: Role::User,
                content: vec![ContentPart::Text("Update and verify file".to_owned())],
                meta: MessageMeta::default(),
            }],
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            max_tokens: Some(1),
            seed: None,
            session_id: None,
            enable_thinking: None,
            reasoning_budget: None,
            client_handles_tool_calls: false,
        },
        |resp| responses.push(resp),
    )
    .await
    .expect("same-step write+read turn");

    assert!(
        !responses.is_empty(),
        "same-step write+read turn must emit at least one WorkerResponse"
    );
    assert!(
        !tok.saw_loop_warning
            .load(std::sync::atomic::Ordering::SeqCst),
        "write_file followed by read_file in the same step must advance WorkspaceEpoch before checking read_file"
    );
    assert!(
        tok.saw_v2_read_result
            .load(std::sync::atomic::Ordering::SeqCst),
        "read_file after write_file in the same step must execute and return v2_updated_payload"
    );
}
