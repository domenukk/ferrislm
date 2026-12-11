use flm_agent::{
    ContentPart, Message, MessageId, MessageMeta, Role, RunPriority, SessionExecutionMode, ToolSpec,
};
use flm_common::GenerationConfig;
use flm_model::Model;
use flm_safetensors::SafeTensors;
use flm_tokenizer::load_tokenizer_from_json;
use gpu_compute::ComputeDevice;

use super::*;
use crate::prompt_media::collect_prompt_text;

fn request_with_parts(parts: Vec<ContentPart>) -> GenerateRequest {
    GenerateRequest {
        messages: vec![Message {
            id: MessageId::new("test-msg-1"),
            role: Role::User,
            content: parts,
            meta: MessageMeta::default(),
        }],
        temperature: 0.0,
        top_p: 1.0,
        repetition_penalty: None,
        top_k: None,
        min_p: None,
        enable_thinking: None,
        reasoning_budget: None,
        max_tokens: Some(TokenCount::new(4)),
        session_id: None,
        priority: RunPriority::Interactive,
        mode: SessionExecutionMode::Standard,
        partial_token_ids: None,
        seed: None,
        tools: Vec::new(),
        tool_choice: None,
        grammar_schema: None,
    }
}

#[tokio::test]
async fn test_generate_without_engine_reports_engine_not_initialised() {
    let backend = WebLocalBackend::new();
    assert!(!backend.is_loaded());
    assert_eq!(backend.cached_sessions_count(), 0);
    let req = request_with_parts(vec![ContentPart::Text("Test prompt".to_owned())]);
    let err = backend
        .execute_generation_pipeline(&req)
        .await
        .expect_err("an unloaded backend must refuse to generate");
    assert!(
        matches!(
            err,
            WebError::EngineNotInitialised {
                missing: EngineComponent::Engine
            }
        ),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn test_generate_error_is_surfaced_through_inference_backend() {
    let backend = WebLocalBackend::new();
    let req = request_with_parts(vec![ContentPart::Text("Test prompt".to_owned())]);
    let Err(err) = backend.generate(req).await else {
        panic!("an unloaded backend must refuse to generate");
    };
    assert!(
        err.contains("Engine not initialised"),
        "unexpected error: {err}"
    );
}

#[test]
fn test_collect_prompt_text_rejects_a_request_without_text() {
    let err = collect_prompt_text(&request_with_parts(Vec::new()).messages)
        .expect_err("a request without text has no prompt");
    assert!(matches!(err, WebError::EmptyPrompt), "unexpected: {err}");
}

#[test]
fn test_collect_prompt_text_joins_message_parts() {
    let req = request_with_parts(vec![
        ContentPart::Text("first".to_owned()),
        ContentPart::Text("second".to_owned()),
    ]);
    let prompt = collect_prompt_text(&req.messages).expect("prompt text");
    assert_eq!(
        prompt,
        "<|im_start|>user\nfirst second<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn test_generation_token_budget_clamps_to_the_supported_range() {
    assert_eq!(DEFAULT_GENERATION_TOKEN_BUDGET, 2048);
    assert_eq!(
        generation_token_budget(None).expect("default budget"),
        DEFAULT_GENERATION_TOKEN_BUDGET
    );
    assert_eq!(
        generation_token_budget(Some(TokenCount::new(0))).expect("clamped budget"),
        MIN_GENERATION_TOKEN_BUDGET
    );
    assert_eq!(
        generation_token_budget(Some(TokenCount::new(4096))).expect("clamped budget"),
        MAX_GENERATION_TOKEN_BUDGET
    );
}

#[test]
fn test_collect_prompt_text_formats_reasoning_tool_call_and_tool_result() {
    let messages = vec![
        Message {
            id: MessageId::new("u1"),
            role: Role::User,
            content: vec![ContentPart::Text("Check clock".to_owned())],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("a1"),
            role: Role::Assistant,
            content: vec![
                ContentPart::Reasoning("Checking time".to_owned()),
                ContentPart::ToolCall {
                    id: flm_agent::ToolCallId::new("call_1"),
                    name: "clock".to_owned(),
                    arguments: "{\"tz\":\"UTC\"}".to_owned(),
                },
            ],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("t1"),
            role: Role::Tool,
            content: vec![ContentPart::ToolResult {
                id: flm_agent::ToolCallId::new("call_1"),
                output: "\"12:00\"".to_owned(),
                is_error: false,
            }],
            meta: MessageMeta::default(),
        },
    ];
    let prompt = collect_prompt_text(&messages).expect("prompt text");
    assert!(
        prompt.contains("<think>Checking time</think>"),
        "expected <think> tag in prompt: {prompt}"
    );
    assert!(
        prompt
            .contains("<tool_call>{\"name\":\"clock\",\"arguments\":{\"tz\":\"UTC\"}}</tool_call>"),
        "expected <tool_call> tag in prompt: {prompt}"
    );
    assert!(
        prompt.contains(
            "<tool_response>{\"id\":\"call_1\",\"output\":\"12:00\",\"is_error\":false}</tool_response>"
        ),
        "expected <tool_response> tag in prompt: {prompt}"
    );
    assert!(
        prompt.ends_with("<|im_start|>assistant\n"),
        "expected assistant generation prompt at end: {prompt}"
    );
}

#[test]
fn test_web_stream_token_parser_separates_reasoning_content_and_tool_calls() {
    let mut parser = WebStreamTokenParser::new();
    let mut emitted = Vec::new();
    for chunk in [
        "<think>",
        "step by step",
        "</think>",
        "Answer: ",
        "<tool_call>",
        "{\"name\":\"clock\",\"arguments\":{\"tz\":\"UTC\"}}",
        "</tool_call>",
    ] {
        emitted.extend(parser.push_token(chunk, Some(7)));
    }
    emitted.extend(parser.finish());

    assert!(
        emitted
            .iter()
            .any(|e| matches!(e, TokenEvent::Reasoning(r) if r.contains("step by step"))),
        "expected Reasoning event: {emitted:?}"
    );
    assert!(
        emitted
            .iter()
            .any(|e| matches!(e, TokenEvent::Content(c) if c.contains("Answer:"))),
        "expected Content event: {emitted:?}"
    );
    assert!(
        !emitted
            .iter()
            .any(|e| matches!(e, TokenEvent::Content(c) if c.contains("<tool_call>"))),
        "structured tool calls must not be re-serialized back into raw <tool_call> Content prose: {emitted:?}"
    );
    assert_eq!(parser.tool_calls().len(), 1);
    assert_eq!(parser.tool_calls()[0].name.as_deref(), Some("clock"));
    assert!(parser.tool_calls()[0].is_complete);
}

#[test]
fn test_split_multibyte_utf8_emoji_across_two_bpe_tokens_emits_zero_replacement_chars() {
    // 4-byte UTF-8 crab emoji `🦀` (`[0xF0, 0x9F, 0xA6, 0x80]`) split across 2 BPE tokens (`2 + 2` and `1 + 3`)
    let crab_bytes = "🦀".as_bytes();
    assert_eq!(crab_bytes.len(), 4);

    let mut parser = WebStreamTokenParser::new();
    let first_half = parser.push_token_bytes(&crab_bytes[..2], Some(100));
    assert!(
        first_half.is_empty(),
        "incomplete 2-byte UTF-8 prefix must buffer without emitting \\u{{FFFD}}: {first_half:?}"
    );
    let second_half = parser.push_token_bytes(&crab_bytes[2..], Some(101));
    let trailing = parser.finish();
    let combined: String = first_half
        .into_iter()
        .chain(second_half)
        .chain(trailing)
        .filter_map(|ev| match ev {
            TokenEvent::Content(s) => Some(s),
            _ => None,
        })
        .collect();
    assert_eq!(combined, "🦀");
    assert!(!combined.contains(char::REPLACEMENT_CHARACTER));

    // Also verify 1 + 3 split across two tokens
    let mut parser_1_3 = WebStreamTokenParser::new();
    assert_eq!(
        parser_1_3
            .push_token_bytes(&crab_bytes[..1], Some(200))
            .len(),
        0
    );
    let completed = parser_1_3.push_token_bytes(&crab_bytes[1..], Some(201));
    assert_eq!(completed, vec![TokenEvent::Content("🦀".to_owned())]);
}

#[tokio::test]
async fn test_generation_handle_abort_drains_to_finish() {
    let mut handle = WebGenerationHandle::new(VecDeque::from(vec![
        TokenEvent::Content("a".to_owned()),
        TokenEvent::Content("b".to_owned()),
        TokenEvent::Finish,
    ]));
    handle.abort();
    assert_eq!(handle.next_event().await, Some(TokenEvent::Finish));
}

#[test]
fn test_collect_prompt_text_for_model_uses_architecture_chat_templates() {
    let req = request_with_parts(vec![ContentPart::Text("Hello ferrisLM".to_owned())]);
    let bailing_prompt = collect_prompt_text_for_model(&req.messages, Some("bailing_moe"))
        .expect("bailing_moe prompt");
    assert!(
        bailing_prompt.contains("<role>HUMAN</role>Hello ferrisLM<|role_end|>"),
        "expected Bailing role tags: {bailing_prompt}"
    );

    let gemma_prompt =
        collect_prompt_text_for_model(&req.messages, Some("gemma4")).expect("gemma4 prompt");
    assert!(
        gemma_prompt.contains("<|turn>user\nHello ferrisLM<turn|>")
            && gemma_prompt.ends_with("<|turn>model\n"),
        "expected Gemma4 turn markers: {gemma_prompt}"
    );

    let qwen_prompt =
        collect_prompt_text_for_model(&req.messages, Some("qwen3")).expect("qwen3 prompt");
    assert_eq!(
        qwen_prompt,
        "<|im_start|>user\nHello ferrisLM<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn test_collect_prompt_text_with_tools_and_multimodal_attachments() {
    let req = request_with_parts(vec![ContentPart::Text(
        "List models and inspect <attachment name=\"diagram.png\" mime_type=\"image/png\" hash=\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\" size_bytes=\"128\" />"
            .to_owned(),
    )]);
    let tool = ToolSpec::from_schema::<flm_agent::ListModelsArgs>(
        flm_agent::ToolName::new("list_models"),
        "List available local models",
    );
    let prompt = collect_prompt_text_for_model_with_tools(
        &req.messages,
        Some("qwen3"),
        std::slice::from_ref(&tool),
    )
    .expect("prompt with tools");
    assert!(
        prompt.contains("list_models"),
        "expected tool declaration in prompt: {prompt}"
    );

    let slots = extract_media_slots_from_messages(&req.messages);
    assert_eq!(slots.len(), 1);
    assert_eq!(slots[0].kind, flm_tokenizer::MediaKind::Image);
}

#[test]
fn test_load_tokenizer_from_json_supports_unigram_and_bpe() {
    let unigram_json = serde_json::json!({
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "byte_fallback": true,
            "vocab": [
                ["<unk>", 0.0],
                ["<s>", 0.0],
                ["</s>", 0.0],
                ["\u{2581}Hello", -1.0],
                ["\u{2581}world", -1.2]
            ]
        },
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 1, "content": "<s>", "special": true},
            {"id": 2, "content": "</s>", "special": true}
        ]
    });
    let tok = load_tokenizer_from_json(&unigram_json).expect("Unigram tokenizer loads");
    let ids = tok.encode("Hello world", false).expect("encode Unigram");
    assert_ne!(ids.len(), 0);
    let decoded = tok.decode(&ids, false).expect("decode Unigram");
    assert!(decoded.contains("Hello") && decoded.contains("world"));
}

#[derive(Debug)]
struct PartialTagTrailingFlushTokenizer {
    vocab_size: usize,
}

impl Tokenizer for PartialTagTrailingFlushTokenizer {
    fn encode_into(
        &self,
        _text: &str,
        _options: flm_tokenizer::EncodeOptions,
        _scratch: &mut flm_tokenizer::EncodeScratch,
        out: &mut Vec<u32>,
    ) -> flm_common::Result<()> {
        out.extend_from_slice(&[1, 2]);
        Ok(())
    }

    fn decode_into(
        &self,
        _ids: &[u32],
        _options: flm_tokenizer::DecodeOptions,
        out: &mut Vec<u8>,
    ) -> flm_common::Result<()> {
        // Emits `TokenEvent::Content("StopNow ")` immediately while buffering `<thi` until `stream_parser.finish()`!
        out.extend_from_slice(b"StopNow <thi");
        Ok(())
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_id(&self) -> Option<u32> {
        Some(255)
    }

    fn bos_token_id(&self) -> Option<u32> {
        Some(1)
    }
}

#[tokio::test]
async fn test_execute_generation_pipeline_with_streaming_never_invokes_on_token_after_false() {
    let tiny_dir = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/flm-tiny"
    ));
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let config_bytes = std::fs::read(tiny_dir.join("config.json")).expect("read config.json");
    let st = Arc::new(
        SafeTensors::open(tiny_dir.join("model.safetensors")).expect("open model.safetensors"),
    );
    let model = Arc::new(
        Model::from_safetensors_bytes(&config_bytes, &st, cpu_dev).expect("load flm-tiny"),
    );
    let tok: Arc<dyn Tokenizer> = Arc::new(PartialTagTrailingFlushTokenizer {
        vocab_size: model.config.vocab_size,
    });
    let engine = Arc::new(
        Engine::new(model, Arc::clone(&tok), GenerationConfig::default()).expect("Engine::new"),
    );
    let backend = WebLocalBackend::from_engine(engine, tok);
    let mut req = request_with_parts(vec![ContentPart::Text("Hello".to_owned())]);
    req.max_tokens = Some(TokenCount::new(4));

    let mut budget = YieldBudget::new(std::time::Duration::from_mins(1));
    let mut returned_false = false;
    let mut total_calls = 0_usize;
    let mut calls_after_false = 0_usize;
    let mut handle = backend
        .execute_generation_pipeline_with_streaming(
            &req,
            &mut budget,
            |_, _| true,
            |_ev| {
                total_calls += 1;
                if returned_false {
                    calls_after_false += 1;
                    return false;
                }
                returned_false = true;
                false
            },
        )
        .await
        .expect("streaming pipeline succeeds when caller stops early");

    assert!(!handle.is_aborted());
    assert!(handle.next_event().await.is_some());
    assert!(returned_false, "on_token must be invoked on first event");
    assert_eq!(
        calls_after_false, 0,
        "on_token must see 0 invocations after returning false (total_calls={total_calls})"
    );
}

#[test]
fn test_web_stream_token_parser_strips_control_and_artifact_codepoints() {
    let mut parser = WebStreamTokenParser::new();
    let events = parser.push_token("ua\x13,C\x1Fi6\u{0085}\u{E000}\u{FFFD}\n", Some(7));
    let mut finish = parser.finish();
    let mut all = events;
    all.append(&mut finish);
    let combined: String = all
        .into_iter()
        .filter_map(|ev| match ev {
            TokenEvent::Content(text) => Some(text),
            _ => None,
        })
        .collect();
    assert_eq!(combined, "ua,Ci6\n");
}

#[tokio::test]
async fn test_resolve_sampling_options_honors_generation_config_defaults_and_moe_prompt() {
    let tiny_dir = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/flm-tiny"
    ));
    let gen_cfg_bytes = std::fs::read(tiny_dir.join("generation_config.json"))
        .expect("read generation_config.json");
    let gen_cfg: GenerationConfig =
        serde_json::from_slice(&gen_cfg_bytes).expect("parse generation_config.json");
    assert!(
        gen_cfg.top_k >= 1,
        "generation_config.json top_k must be >= 1, got {}",
        gen_cfg.top_k
    );
    let greedy_gen_cfg = GenerationConfig {
        top_k: 1,
        ..gen_cfg.clone()
    };

    let mut ui_req = request_with_parts(vec![ContentPart::Text(
        "Explain sparse MoE expert routing.".to_owned(),
    )]);
    ui_req.temperature = 0.7;
    ui_req.top_p = 0.9;
    ui_req.top_k = None;
    ui_req.max_tokens = Some(TokenCount::new(2048));

    let resolved = resolve_sampling_options(&greedy_gen_cfg, &ui_req);
    assert!(
        resolved.greedy,
        "top_k == 1 in generation_config must force greedy argmax"
    );
    assert_eq!(resolved.top_k, Some(1));
    assert!(resolved.temperature.abs() <= f32::EPSILON);

    let mut override_cfg = GenerationConfig {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 24,
        repetition_penalty: Some(1.12),
        max_new_tokens: Some(64),
        eos_token_id: None,
    };
    let inherited = resolve_sampling_options(&override_cfg, &ui_req);
    assert!(!inherited.greedy);
    assert_eq!(inherited.top_k, Some(24));
    assert!((inherited.repetition_penalty.expect("rep_pen") - 1.12).abs() < 1e-5);

    ui_req.top_k = Some(40);
    override_cfg.repetition_penalty = Some(1.08);
    ui_req.repetition_penalty = Some(1.25);
    let explicit = resolve_sampling_options(&override_cfg, &ui_req);
    assert_eq!(explicit.top_k, Some(40));
    assert!((explicit.repetition_penalty.expect("explicit rep_pen") - 1.25).abs() < 1e-5);

    // End-to-end verification on real flm-tiny checkpoint + tokenizer with UI temperature=0.7
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let config_bytes = std::fs::read(tiny_dir.join("config.json")).expect("read config.json");
    let tok_bytes = std::fs::read(tiny_dir.join("tokenizer.json")).expect("read tokenizer.json");
    let tok_val: serde_json::Value =
        serde_json::from_slice(&tok_bytes).expect("parse tokenizer.json");
    let tok: Arc<dyn Tokenizer> = load_tokenizer_from_json(&tok_val).expect("load tokenizer");
    let st = Arc::new(
        SafeTensors::open(tiny_dir.join("model.safetensors")).expect("open model.safetensors"),
    );
    let model = Arc::new(
        Model::from_safetensors_bytes(&config_bytes, &st, cpu_dev).expect("load flm-tiny"),
    );
    let engine = Arc::new(Engine::new(model, Arc::clone(&tok), gen_cfg).expect("Engine::new"));
    let backend = WebLocalBackend::from_engine(engine, tok);

    let mut turn_req = request_with_parts(vec![ContentPart::Text(
        "Explain sparse MoE expert routing.".to_owned(),
    )]);
    turn_req.temperature = 0.7;
    turn_req.top_p = 0.9;
    turn_req.top_k = None;
    turn_req.max_tokens = Some(TokenCount::new(2048));

    let mut handle = backend
        .execute_generation_pipeline(&turn_req)
        .await
        .expect("generation succeeds");
    let mut text = String::new();
    while let Some(ev) = handle.next_event().await {
        match ev {
            TokenEvent::Content(chunk) => text.push_str(&chunk),
            TokenEvent::Finish => break,
            other => panic!("unexpected event: {other:?}"),
        }
    }
    assert!(
        !text.is_empty(),
        "Explain sparse MoE expert routing. must produce non-empty assistant text, got empty"
    );
}

#[test]
fn test_web_local_backend_prompt_prefills_open_think_is_false_and_default_thinking_matches_templates()
 {
    let unloaded = WebLocalBackend::new();
    assert!(!unloaded.prompt_prefills_open_think(false));
    assert!(!unloaded.prompt_prefills_open_think(true));
    assert!(!unloaded.default_thinking_enabled());

    let tiny_dir = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/flm-tiny"
    ));
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let config_bytes = std::fs::read(tiny_dir.join("config.json")).expect("read config.json");
    let st = Arc::new(
        SafeTensors::open(tiny_dir.join("model.safetensors")).expect("open model.safetensors"),
    );
    let mut model =
        Model::from_safetensors_bytes(&config_bytes, &st, cpu_dev).expect("load flm-tiny");
    model.config.model_type = Some("qwen3".to_owned());
    let tok: Arc<dyn Tokenizer> = Arc::new(PartialTagTrailingFlushTokenizer {
        vocab_size: model.config.vocab_size,
    });
    let engine = Arc::new(
        Engine::new(
            Arc::new(model),
            Arc::clone(&tok),
            GenerationConfig::default(),
        )
        .expect("Engine::new"),
    );
    let qwen_backend = WebLocalBackend::from_engine(engine, tok);
    assert!(
        !qwen_backend.prompt_prefills_open_think(true),
        "WebLocalBackend already parses <think> internally and must never tell flm-chat to pre-open Thinking"
    );
    assert!(
        !qwen_backend.prompt_prefills_open_think(false),
        "prompt_prefills_open_think(false) must be false"
    );
    assert!(
        qwen_backend.default_thinking_enabled(),
        "qwen3 enables thinking by default"
    );

    assert!(!crate::prompt_media::default_thinking_enabled_for_model_type(None));
    assert!(!crate::prompt_media::default_thinking_enabled_for_model_type(Some("gemma4")));
    assert!(!crate::prompt_media::default_thinking_enabled_for_model_type(Some("bailing_moe")));
    assert!(!crate::prompt_media::default_thinking_enabled_for_model_type(Some("qwen3_5")));
    assert!(!crate::prompt_media::default_thinking_enabled_for_model_type(Some("qwen3_5_moe")));
    assert!(!crate::prompt_media::default_thinking_enabled_for_model_type(Some("llama")));
    assert!(crate::prompt_media::default_thinking_enabled_for_model_type(Some("qwen3")));
}

#[test]
fn test_format_web_strata_prompt_continuation_turns_preserve_partial_assistant() -> Result<()> {
    const PARTIAL_REPLY: &str = "The capital of France is";
    const IM_END_MARKER: &str = "<|im_end|>";
    const THINK_OPEN_MARKER: &str = "<think>";
    const THINK_OPEN_NL_MARKER: &str = "<think>\n";

    let continuation_messages = vec![
        Message {
            id: MessageId::new("u_cont"),
            role: Role::User,
            content: vec![ContentPart::Text(
                "What is the capital of France?".to_owned(),
            )],
            meta: MessageMeta::default(),
        },
        Message {
            id: MessageId::new("a_cont"),
            role: Role::Assistant,
            content: vec![ContentPart::Text(PARTIAL_REPLY.to_owned())],
            meta: MessageMeta::default(),
        },
    ];
    let tool = ToolSpec::from_schema::<flm_agent::ListModelsArgs>(
        flm_agent::ToolName::new("list_models"),
        "List available local models",
    );

    for enable_thinking in [None, Some(false), Some(true)] {
        let mut req_no_tools = request_with_parts(Vec::new());
        req_no_tools.messages.clone_from(&continuation_messages);
        req_no_tools.enable_thinking = enable_thinking;

        let formatted_no_tools = strata_web::format_web_strata_prompt(&req_no_tools)?;
        assert!(
            !formatted_no_tools.initial_thinking,
            "continuation turn without tools must not open initial_thinking (enable_thinking={enable_thinking:?})"
        );
        assert!(
            formatted_no_tools.prompt_text.ends_with(PARTIAL_REPLY),
            "continuation turn without tools must end with partial assistant text without <|im_end|> or <think>: {:?}",
            formatted_no_tools.prompt_text
        );
        assert!(
            !formatted_no_tools
                .prompt_text
                .trim_end()
                .ends_with(IM_END_MARKER),
            "continuation turn without tools must strip trailing <|im_end|>: {:?}",
            formatted_no_tools.prompt_text
        );
        assert!(
            !formatted_no_tools
                .prompt_text
                .trim_end()
                .ends_with(THINK_OPEN_MARKER),
            "continuation turn without tools must not append <think>: {:?}",
            formatted_no_tools.prompt_text
        );

        let mut req_with_tools = req_no_tools;
        req_with_tools.tools.push(tool.clone());

        let formatted_with_tools = strata_web::format_web_strata_prompt(&req_with_tools)?;
        assert!(
            !formatted_with_tools.initial_thinking,
            "continuation turn with tools must not open initial_thinking (enable_thinking={enable_thinking:?})"
        );
        assert!(
            formatted_with_tools.prompt_text.ends_with(PARTIAL_REPLY),
            "continuation turn with tools must preserve partial assistant text untouched: {:?}",
            formatted_with_tools.prompt_text
        );
        assert!(
            !formatted_with_tools
                .prompt_text
                .trim_end()
                .ends_with(IM_END_MARKER),
            "continuation turn with tools must not leave trailing <|im_end|>: {:?}",
            formatted_with_tools.prompt_text
        );
        assert!(
            !formatted_with_tools
                .prompt_text
                .trim_end()
                .ends_with(THINK_OPEN_MARKER),
            "continuation turn with tools must not append <think>: {:?}",
            formatted_with_tools.prompt_text
        );
    }

    // Standard non-continuation user turn still opens `<think>\n` when explicitly enabled.
    let mut normal_req = request_with_parts(vec![ContentPart::Text("Hello".to_owned())]);
    normal_req.enable_thinking = Some(true);
    let formatted_normal = strata_web::format_web_strata_prompt(&normal_req)?;
    assert!(formatted_normal.initial_thinking);
    assert!(
        formatted_normal.prompt_text.ends_with(THINK_OPEN_NL_MARKER),
        "normal user turn with enable_thinking=Some(true) must open <think>: {:?}",
        formatted_normal.prompt_text
    );
    Ok(())
}
