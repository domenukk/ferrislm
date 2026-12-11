// verification-level: V5
//! Integration tests for `L114.C.1`:
//! - `ChatTemplateStyle::resolve` returns `Err(UnknownChatTemplate)` for unknown `model_type`
//!   when no on-disk `chat_template.jinja` is present (never silently defaulting to `Bailing`).
//! - An on-disk `chat_template.jinja` containing `<|im_start|>` resolves to `ChatMl` even when
//!   `model_type` is `"gemma4"`, proving the authoritative on-disk template wins.
//! - `validate_turn_close_in_tokenizer` catches style/tokenizer mismatches before decode.
#![cfg(test)]

use std::fs;

use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatRole, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource,
    ContentPart, EncodeScratch, MediaRef, PromptPlan, ThinkingOption, ToolCallFormat, ToolSpec,
    UnknownChatTemplate,
    chat_template::{ParserDialect, ToolCallSpec},
};

#[test]
fn unknown_model_type_without_jinja_returns_err_unknown_chat_template() {
    let source = CheckpointTemplateSource::from_model_type("totally_unknown_arch");
    let resolved_style = ChatTemplateStyle::resolve(&source);
    let err =
        resolved_style.expect_err("totally_unknown_arch must return Err(UnknownChatTemplate)");
    assert_eq!(
        err,
        UnknownChatTemplate {
            model_type: "totally_unknown_arch".to_owned(),
            missing_turn_close_marker: None,
        }
    );

    let resolved_tpl = ChatTemplate::resolve(&source);
    assert!(
        resolved_tpl.is_err(),
        "ChatTemplate::resolve must propagate Err(UnknownChatTemplate) for unknown architecture"
    );
}

#[test]
fn on_disk_chat_template_jinja_with_im_start_wins_over_gemma_model_type() {
    let tmp_dir =
        std::env::temp_dir().join(format!("flm_test_chat_tpl_resolve_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir).expect("create temp checkpoint dir");

    let jinja_path = tmp_dir.join("chat_template.jinja");
    fs::write(
        &jinja_path,
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}",
    )
    .expect("write chat_template.jinja");

    let cfg_path = tmp_dir.join("config.json");
    fs::write(&cfg_path, r#"{"model_type": "gemma4"}"#).expect("write config.json");

    let source = CheckpointTemplateSource::from_model_dir(&tmp_dir).with_model_type("gemma4");
    let style = ChatTemplateStyle::resolve(&source)
        .expect("on-disk chat_template.jinja must resolve deterministically");
    assert_eq!(
        style,
        ChatTemplateStyle::ChatMl,
        "On-disk chat_template.jinja containing <|im_start|> must resolve to ChatMl even when model_type is gemma4"
    );

    let tpl = ChatTemplate::resolve(&source)
        .expect("ChatTemplate::resolve must succeed for on-disk chat_template.jinja");
    assert!(
        !tpl.supports_thinking,
        "ChatML template without <think> markers must resolve with supports_thinking == false"
    );

    for opt in [ThinkingOption::On, ThinkingOption::Off] {
        let rendered = tpl
            .clone()
            .with_thinking(opt)
            .render(&[ChatMessage::new(ChatRole::User, "Test")], true)
            .expect("render non-reasoning ChatML prompt");
        assert_eq!(
            rendered, "<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n",
            "Non-reasoning ChatML template must never inject <think> tags (opt={opt:?})"
        );
    }

    fs::remove_dir_all(&tmp_dir).expect("cleanup temp checkpoint dir");
}

#[test]
fn chatml_template_with_think_marker_sets_supports_thinking_true() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "flm_test_chat_tpl_resolve_think_{}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("create temp checkpoint dir");

    let jinja_path = tmp_dir.join("chat_template.jinja");
    fs::write(
        &jinja_path,
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}",
    )
    .expect("write reasoning chat_template.jinja");

    let source = CheckpointTemplateSource::from_model_dir(&tmp_dir).with_model_type("qwen3");
    let tpl = ChatTemplate::resolve(&source)
        .expect("ChatTemplate::resolve must succeed for Qwen3 reasoning template");
    assert_eq!(tpl.style, ChatTemplateStyle::ChatMl);
    assert!(
        tpl.supports_thinking,
        "ChatML template containing <think> must resolve with supports_thinking == true"
    );

    let rendered_on = tpl
        .clone()
        .with_thinking(ThinkingOption::On)
        .render(&[ChatMessage::new(ChatRole::User, "Test")], true)
        .expect("render reasoning ChatML prompt On");
    assert_eq!(
        rendered_on,
        "<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );

    let rendered_off = tpl
        .with_thinking(ThinkingOption::Off)
        .render(&[ChatMessage::new(ChatRole::User, "Test")], true)
        .expect("render reasoning ChatML prompt Off");
    assert_eq!(
        rendered_off,
        "<|im_start|>user\nTest<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    fs::remove_dir_all(&tmp_dir).expect("cleanup temp checkpoint dir");
}

#[test]
fn validate_turn_close_in_tokenizer_enforces_special_token_presence() {
    let mock_tok = BpeTokenizer::mock();
    ChatTemplateStyle::ChatMl
        .validate_turn_close_in_tokenizer(&mock_tok)
        .expect("ChatMl <|im_end|> is in BpeTokenizer::mock() special vocabulary");

    let mismatch_err = ChatTemplateStyle::Gemma4
        .validate_turn_close_in_tokenizer(&mock_tok)
        .expect_err("Gemma4 <turn|> is not in BpeTokenizer::mock() single-token vocabulary");
    assert_eq!(mismatch_err.missing_turn_close_marker, Some("<turn|>"));
}

#[test]
fn llama3_chat_template_in_tokenizer_config_resolves_and_renders_llama3_headers() {
    let tmp_dir =
        std::env::temp_dir().join(format!("flm_test_chat_tpl_llama3_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir).expect("create temp checkpoint dir");

    let tok_cfg_path = tmp_dir.join("tokenizer_config.json");
    fs::write(
        &tok_cfg_path,
        r#"{"chat_template": "{% for message in messages %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n{{ message['content'] | trim }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"}"#,
    )
    .expect("write tokenizer_config.json");

    let source = CheckpointTemplateSource::from_model_dir(&tmp_dir).with_model_type("llama");
    let tpl = ChatTemplate::resolve(&source)
        .expect("ChatTemplate::resolve must succeed for Llama 3.1 tokenizer_config.json");
    assert_eq!(tpl.style, ChatTemplateStyle::ChatMl);
    assert!(tpl.llama3_headers);
    assert!(!tpl.supports_thinking);

    let rendered = tpl
        .render(
            &[
                ChatMessage::system("You are a concise assistant."),
                ChatMessage::user("What is the capital of France?"),
            ],
            true,
        )
        .expect("render Llama 3.1 prompt");
    assert_eq!(
        rendered,
        "<|start_header_id|>system<|end_header_id|>\n\nYou are a concise assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWhat is the capital of France?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    );

    let fixture_dir = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/llama3_minimal"
    ));
    let llama3_tok = BpeTokenizer::from_directory(fixture_dir).expect("load llama3_minimal");
    tpl.style
        .validate_turn_close_in_tokenizer(&llama3_tok)
        .expect("Llama 3 <|eot_id|> must pass validate_turn_close_in_tokenizer");

    let tools = vec![ToolSpec::new(
        "get_current_time",
        "Returns the current UTC time.",
        ToolSpec::empty_parameters(),
    )];
    let agentic_rendered = tpl
        .render_with_tools(
            &[
                ChatMessage::system("You are a concise assistant."),
                ChatMessage::user("What time is it?"),
                ChatMessage::assistant("").with_tool_calls(vec![ToolCallSpec::new(
                    "get_current_time",
                    serde_json::json!({}),
                )]),
                ChatMessage::tool("{\"utc\":\"2026-10-23T05:38:00Z\"}"),
            ],
            &tools,
            true,
        )
        .expect("render Llama 3.1 agentic multi-turn prompt");
    assert!(
        agentic_rendered.starts_with("<|start_header_id|>system<|end_header_id|>\n\n# Tools\n"),
        "Llama 3.1 tools system header missing: {agentic_rendered}"
    );
    assert!(
        agentic_rendered.contains("<|start_header_id|>ipython<|end_header_id|>\n\n<tool_response>\n{\"utc\":\"2026-10-23T05:38:00Z\"}\n</tool_response><|eot_id|>"),
        "Llama 3.1 tool observation ipython turn missing: {agentic_rendered}"
    );

    fs::remove_dir_all(&tmp_dir).expect("cleanup temp checkpoint dir");
}

#[test]
fn opt_in_enable_thinking_template_defaults_to_thinking_off() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "flm_test_chat_tpl_opt_in_think_{}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("create temp checkpoint dir");

    let jinja_path = tmp_dir.join("chat_template.jinja");
    fs::write(
        &jinja_path,
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is true %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}{% endif %}",
    )
    .expect("write opt-in thinking chat_template.jinja");

    let source = CheckpointTemplateSource::from_model_dir(&tmp_dir).with_model_type("qwen3_5");
    let tpl = ChatTemplate::resolve(&source)
        .expect("ChatTemplate::resolve must succeed for opt-in Qwen3.5 template");
    assert!(
        tpl.supports_thinking,
        "Opt-in thinking template must still report supports_thinking == true"
    );
    assert_eq!(
        tpl.thinking,
        ThinkingOption::Off,
        "Opt-in enable_thinking template must default to ThinkingOption::Off"
    );

    let default_rendered = tpl
        .render(&[ChatMessage::new(ChatRole::User, "Paris")], true)
        .expect("render default Off");
    assert_eq!(
        default_rendered,
        "<|im_start|>user\nParis<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    let explicit_on = tpl
        .with_thinking(ThinkingOption::On)
        .render(&[ChatMessage::new(ChatRole::User, "Paris")], true)
        .expect("render explicit On");
    assert_eq!(
        explicit_on,
        "<|im_start|>user\nParis<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );

    fs::remove_dir_all(&tmp_dir).expect("cleanup temp checkpoint dir");
}

#[test]
fn minicpm_elif_enable_thinking_template_defaults_to_thinking_off() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "flm_test_chat_tpl_minicpm_opt_in_think_{}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("create temp checkpoint dir");

    let jinja_path = tmp_dir.join("chat_template.jinja");
    fs::write(
        &jinja_path,
        "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined %}{% if enable_thinking is false %}<think>\n\n</think>\n\n{% elif enable_thinking is true %}<think>\n{% endif %}{% endif %}{% endif %}",
    )
    .expect("write MiniCPM5 opt-in thinking chat_template.jinja");

    let source = CheckpointTemplateSource::from_model_dir(&tmp_dir).with_model_type("minicpm");
    let tpl = ChatTemplate::resolve(&source)
        .expect("ChatTemplate::resolve must succeed for MiniCPM5 opt-in template");
    assert!(
        tpl.supports_thinking,
        "MiniCPM5 opt-in thinking template must still report supports_thinking == true"
    );
    assert_eq!(
        tpl.thinking,
        ThinkingOption::Off,
        "MiniCPM5 `if enable_thinking is false ... elif enable_thinking is true` template must default to ThinkingOption::Off"
    );

    fs::remove_dir_all(&tmp_dir).expect("cleanup temp checkpoint dir");
}

const GIGACHAT4_SNIPPET_JINJA: &str = concat!(
    "{%- set add_tokens = namespace(role_sep=\"<|role_sep|>\\n\", message_sep=\"<|message_sep|>\\n\\n\") -%}",
    "{%- for message in messages -%}",
    "{{- message['role'] + add_tokens.role_sep + message['content'] + add_tokens.message_sep -}}",
    "{%- endfor -%}",
    "{%- if add_generation_prompt -%}",
    "{%- if reasoning -%}assistant<|role_sep|>\n<think>{%- else -%}assistant<|role_sep|>\n<think></think>\n\n{%- endif -%}",
    "{%- endif -%}"
);

#[test]
fn gigachat4_classify_and_resolve_from_jinja_model_type_and_arch() {
    use flm_tokenizer::{Tokenizer, chat_template::dialects::extended};

    assert_eq!(
        ChatTemplateStyle::classify_jinja(GIGACHAT4_SNIPPET_JINJA),
        Some(ChatTemplateStyle::GigaChat4)
    );
    assert_eq!(
        ChatTemplateStyle::classify_jinja("user<|role_sep|>\nhello"),
        None,
        "only <|role_sep|> without <|message_sep|> must not classify as GigaChat4"
    );
    assert_eq!(
        ChatTemplateStyle::classify_jinja("hello<|message_sep|>\n\n"),
        None,
        "only <|message_sep|> without <|role_sep|> must not classify as GigaChat4"
    );

    for model_type in ["gigachat4", "gigachat-4", "gigachat_4", "GigaChat4"] {
        let resolved =
            ChatTemplateStyle::resolve(&CheckpointTemplateSource::from_model_type(model_type))
                .unwrap_or_else(|err| panic!("model_type '{model_type}' failed to resolve: {err}"));
        assert_eq!(resolved, ChatTemplateStyle::GigaChat4);
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "flm_test_chat_tpl_gigachat4_{}",
        std::process::id()
    ));
    fs::create_dir_all(&tmp_dir).expect("create temp checkpoint dir");
    fs::write(
        tmp_dir.join("config.json"),
        r#"{"architectures": ["GigaChat4ForCausalLM"]}"#,
    )
    .expect("write config.json");
    let arch_style =
        ChatTemplateStyle::resolve(&CheckpointTemplateSource::from_model_dir(&tmp_dir))
            .expect("GigaChat4ForCausalLM architecture must resolve");
    assert_eq!(arch_style, ChatTemplateStyle::GigaChat4);
    fs::remove_dir_all(&tmp_dir).expect("cleanup temp checkpoint dir");

    let inline_src = CheckpointTemplateSource::from_model_type("qwen2")
        .with_chat_template_jinja(GIGACHAT4_SNIPPET_JINJA);
    assert_eq!(
        ChatTemplateStyle::resolve(&inline_src).expect("inline GigaChat4 jinja must resolve"),
        ChatTemplateStyle::GigaChat4
    );
    let tpl = ChatTemplate::resolve(&inline_src).expect("ChatTemplate::resolve GigaChat4");
    assert_eq!(tpl.style, ChatTemplateStyle::GigaChat4);
    assert_eq!(
        tpl.style.turn_close_marker(),
        extended::GIGACHAT4_MESSAGE_SEP
    );
    assert!(tpl.supports_thinking);
    assert_eq!(tpl.thinking, ThinkingOption::On);

    let real_checkpoint_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/gigachat4-37b-a4b-4bit");
    if real_checkpoint_dir.join("chat_template.jinja").is_file() {
        let real_src = CheckpointTemplateSource::from_model_dir(&real_checkpoint_dir);
        assert_eq!(
            ChatTemplateStyle::resolve(&real_src)
                .expect("real GigaChat4 chat_template.jinja must resolve"),
            ChatTemplateStyle::GigaChat4
        );
        let real_tpl =
            ChatTemplate::resolve(&real_src).expect("ChatTemplate::resolve on real GigaChat4 dir");
        assert_eq!(real_tpl.style, ChatTemplateStyle::GigaChat4);
        assert_eq!(real_tpl.tool_call_format, ToolCallFormat::GigaChat4Gcml);
        assert_eq!(real_tpl.parser_dialect(), ParserDialect::GigaChat4Gcml);
        assert!(real_tpl.supports_thinking);
        assert_eq!(real_tpl.thinking, ThinkingOption::On);

        let real_tok = BpeTokenizer::from_directory(&real_checkpoint_dir)
            .expect("load real GigaChat4 tokenizer.json");
        real_tpl
            .style
            .validate_turn_close_in_tokenizer(&real_tok)
            .expect("GigaChat4 <|message_sep|>\\n\\n must pass validate_turn_close_in_tokenizer");
        let role_sep_ids = real_tok
            .encode_with_options(
                extended::GIGACHAT4_ROLE_SEP,
                flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION,
            )
            .expect("encode <|role_sep|>\\n");
        let msg_sep_ids = real_tok
            .encode_with_options(
                extended::GIGACHAT4_MESSAGE_SEP,
                flm_tokenizer::EncodeOptions::TEMPLATE_CONTINUATION,
            )
            .expect("encode <|message_sep|>\\n\\n");
        assert_eq!(
            role_sep_ids.len(),
            1,
            "<|role_sep|>\\n must encode as a single special token: {role_sep_ids:?}"
        );
        assert_eq!(
            msg_sep_ids.len(),
            1,
            "<|message_sep|>\\n\\n must encode as a single special token: {msg_sep_ids:?}"
        );
        assert!(
            real_tok.eos_token_ids().contains(&msg_sep_ids[0]),
            "GigaChat4 <|message_sep|>\\n\\n (id={}) must be resolved as an EOS token: {:?}",
            msg_sep_ids[0],
            real_tok.eos_token_ids()
        );
    }
}

#[test]
fn gigachat4_renders_messages_and_thinking_toggle_on_and_off() {
    let tpl = ChatTemplate::for_model_type("gigachat4").expect("resolve gigachat4 template");
    assert_eq!(tpl.style, ChatTemplateStyle::GigaChat4);
    assert_eq!(tpl.tool_call_format, ToolCallFormat::GigaChat4Gcml);
    assert_eq!(tpl.parser_dialect(), ParserDialect::GigaChat4Gcml);
    assert!(tpl.supports_thinking);
    assert_eq!(tpl.thinking, ThinkingOption::On);

    let full_msgs = vec![
        ChatMessage::system("You are concise."),
        ChatMessage::user("What is 2+2?"),
        ChatMessage::assistant_with_thinking("4", "2 plus 2 equals 4."),
        ChatMessage::user("Check tool"),
        ChatMessage::assistant("Calling tool."),
        ChatMessage::tool("{\"ok\":true}"),
    ];
    let expected_prefix_on = concat!(
        "system<|role_sep|>\nYou are concise.<|message_sep|>\n\n",
        "user<|role_sep|>\nWhat is 2+2?<|message_sep|>\n\n",
        "assistant<|role_sep|>\n<think>2 plus 2 equals 4.</think>\n\n4<|message_sep|>\n\n",
        "user<|role_sep|>\nCheck tool<|message_sep|>\n\n",
        "assistant<|role_sep|>\n<think></think>\n\nCalling tool.<|message_sep|>\n\n",
        "function result<|role_sep|>\n<function_response name=\"tool\">{\"ok\":true}</function_response><|message_sep|>\n\n",
    );
    let expected_prefix_off = concat!(
        "system<|role_sep|>\nYou are concise.<|message_sep|>\n\n",
        "user<|role_sep|>\nWhat is 2+2?<|message_sep|>\n\n",
        "assistant<|role_sep|>\n<think></think>\n\n4<|message_sep|>\n\n",
        "user<|role_sep|>\nCheck tool<|message_sep|>\n\n",
        "assistant<|role_sep|>\n<think></think>\n\nCalling tool.<|message_sep|>\n\n",
        "function result<|role_sep|>\n<function_response name=\"tool\">{\"ok\":true}</function_response><|message_sep|>\n\n",
    );

    let rendered_on = tpl
        .clone()
        .with_thinking(ThinkingOption::On)
        .render(&full_msgs, true)
        .expect("render GigaChat4 thinking ON");
    assert_eq!(
        rendered_on,
        format!("{expected_prefix_on}assistant<|role_sep|>\n<think>")
    );
    assert_eq!(
        tpl.clone()
            .with_thinking(ThinkingOption::On)
            .render_via_md_tmpl(&full_msgs, &[], true)
            .expect("render_via_md_tmpl GigaChat4 ON"),
        rendered_on
    );

    let rendered_off = tpl
        .clone()
        .with_thinking(ThinkingOption::Off)
        .render(&full_msgs, true)
        .expect("render GigaChat4 thinking OFF");
    assert_eq!(
        rendered_off,
        format!("{expected_prefix_off}assistant<|role_sep|>\n<think></think>\n\n")
    );
    assert_eq!(
        tpl.clone()
            .with_thinking(ThinkingOption::Off)
            .render_via_md_tmpl(&full_msgs, &[], true)
            .expect("render_via_md_tmpl GigaChat4 OFF"),
        rendered_off
    );

    let no_sys = tpl
        .render(&[ChatMessage::user("Hi")], true)
        .expect("render GigaChat4 without explicit system message");
    assert_eq!(
        no_sys,
        "system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nHi<|message_sep|>\n\nassistant<|role_sep|>\n<think>"
    );
}

#[test]
fn gigachat4_gcml_tool_declarations_calls_and_merged_tool_responses() {
    let tpl = ChatTemplate::for_model_type("gigachat4").expect("resolve gigachat4");
    assert_eq!(
        ToolCallFormat::classify_jinja("<｜GCML｜tool_calls>\n</｜GCML｜tool_calls>"),
        Some(ToolCallFormat::GigaChat4Gcml)
    );

    let tools = vec![
        ToolSpec::new(
            "get_weather",
            "Fetch weather for a city.",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Target city"},
                    "days": {"type": "integer"}
                },
                "required": ["city"]
            }),
        ),
        ToolSpec::new(
            "get_time",
            "Return current UTC time.",
            ToolSpec::empty_parameters(),
        ),
    ];

    let msgs = vec![
        ChatMessage::system("Be helpful."),
        ChatMessage::user("Weather in Zurich and current time?"),
        ChatMessage::assistant_with_thinking("", "Call both tools.").with_tool_calls(vec![
            ToolCallSpec::new(
                "get_weather",
                serde_json::json!({"city": "Zurich", "days": 3}),
            )
            .with_id("call_a"),
            ToolCallSpec::new("get_time", serde_json::json!({})).with_id("call_b"),
        ]),
        // Intentionally out-of-order tool_call_id replies to verify ID reordering and merging.
        ChatMessage::tool("{\"utc\":\"12:00\"}").with_tool_call_id("call_b"),
        ChatMessage::tool("{\"temp_c\":18}").with_tool_call_id("call_a"),
    ];

    let expected_tools_block = concat!(
        "system<|role_sep|>\nBe helpful.<|message_sep|>\n\n",
        "function descriptions<|role_sep|>\n",
        "namespace functions {\n",
        "// Fetch weather for a city.\n",
        "type get_weather = (_: {\n",
        "  // Target city\n",
        "  city: string,\n",
        "  days?: integer,\n",
        "}) => any;\n\n",
        "// Return current UTC time.\n",
        "type get_time = () => any;\n\n",
        "} // namespace functions\n\n",
        "<|message_sep|>\n\n",
    );
    let expected_gcml_turn_on = concat!(
        "user<|role_sep|>\nWeather in Zurich and current time?<|message_sep|>\n\n",
        "assistant<|role_sep|>\n<think>Call both tools.</think>\n\n",
        "<｜GCML｜tool_calls>\n",
        "<｜GCML｜invoke name=\"get_weather\">\n",
        "<｜GCML｜parameter name=\"city\" string=\"true\">Zurich</｜GCML｜parameter>\n",
        "<｜GCML｜parameter name=\"days\" string=\"false\">3</｜GCML｜parameter>\n",
        "</｜GCML｜invoke>\n",
        "<｜GCML｜invoke name=\"get_time\">\n",
        "</｜GCML｜invoke>\n",
        "</｜GCML｜tool_calls><|message_sep|>\n\n",
        "function result<|role_sep|>\n",
        "<function_response name=\"get_weather\">{\"temp_c\":18}</function_response>\n",
        "<function_response name=\"get_time\">{\"utc\":\"12:00\"}</function_response>",
        "<|message_sep|>\n\n",
    );

    let rendered_on = tpl
        .clone()
        .with_thinking(ThinkingOption::On)
        .render_with_tools(&msgs, &tools, true)
        .expect("render GigaChat4 GCML ON");
    assert!(
        !rendered_on.contains("<tools>"),
        "must not emit Qwen <tools>: {rendered_on}"
    );
    assert_eq!(
        rendered_on,
        format!("{expected_tools_block}{expected_gcml_turn_on}assistant<|role_sep|>\n<think>")
    );
    assert_eq!(
        tpl.clone()
            .with_thinking(ThinkingOption::On)
            .render_via_md_tmpl(&msgs, &tools, true)
            .expect("md-tmpl GigaChat4 GCML ON"),
        rendered_on
    );

    let rendered_off = tpl
        .clone()
        .with_thinking(ThinkingOption::Off)
        .render_with_tools(&msgs, &tools, true)
        .expect("render GigaChat4 GCML OFF");
    let expected_off = format!(
        "{expected_tools_block}{}assistant<|role_sep|>\n<think></think>\n\n",
        expected_gcml_turn_on.replace("<think>Call both tools.</think>", "<think></think>")
    );
    assert_eq!(rendered_off, expected_off);
    assert_eq!(
        tpl.with_thinking(ThinkingOption::Off)
            .render_via_md_tmpl(&msgs, &tools, true)
            .expect("md-tmpl GigaChat4 GCML OFF"),
        rendered_off
    );
}

#[test]
fn gigachat4_skips_generation_prompt_after_assistant_and_preserves_multimodal_think() {
    #[derive(Debug)]
    struct RecordingTokenizer(std::sync::Mutex<String>);
    impl flm_tokenizer::Tokenizer for RecordingTokenizer {
        fn encode_into(
            &self,
            text: &str,
            _opts: flm_tokenizer::EncodeOptions,
            _scratch: &mut EncodeScratch,
            out: &mut Vec<u32>,
        ) -> flm_common::Result<()> {
            self.0.lock().expect("lock").push_str(text);
            out.push(1);
            Ok(())
        }
        fn decode_into(
            &self,
            _ids: &[u32],
            _opts: flm_tokenizer::DecodeOptions,
            out: &mut Vec<u8>,
        ) -> flm_common::Result<()> {
            out.extend_from_slice(self.0.lock().expect("lock").as_bytes());
            Ok(())
        }
        fn eos_token_id(&self) -> Option<u32> {
            Some(2)
        }
        fn bos_token_id(&self) -> Option<u32> {
            Some(1)
        }
        fn vocab_size(&self) -> usize {
            16
        }
    }

    let tpl = ChatTemplate::for_model_type("gigachat4").expect("resolve gigachat4");
    let trailing_asst = vec![
        ChatMessage::user("Hi"),
        ChatMessage::assistant_with_thinking("Hello!", "greet"),
    ];
    let rendered = tpl
        .render(&trailing_asst, true)
        .expect("render trailing assistant");
    assert_eq!(
        rendered,
        concat!(
            "system<|role_sep|>\n<|message_sep|>\n\n",
            "user<|role_sep|>\nHi<|message_sep|>\n\n",
            "assistant<|role_sep|>\n<think>greet</think>\n\nHello!<|message_sep|>\n\n",
        )
    );
    assert_eq!(
        tpl.render_via_md_tmpl(&trailing_asst, &[], true)
            .expect("md-tmpl trailing assistant"),
        rendered
    );
    let media_msgs = vec![
        ChatMessage::user(vec![
            ContentPart::image(MediaRef::from_bytes(b"img-bytes")),
            ContentPart::text("Describe."),
        ]),
        ChatMessage::assistant_with_thinking("A cat.", "saw a cat"),
        ChatMessage::user("More?"),
    ];
    let tok_on = RecordingTokenizer(std::sync::Mutex::new(String::new()));
    let mut plan_on = PromptPlan::from_tokens(Vec::new());
    let mut scratch = EncodeScratch::new();
    tpl.clone()
        .with_thinking(ThinkingOption::On)
        .render_into_with_tokenizer(&media_msgs, &[], true, &tok_on, &mut plan_on, &mut scratch)
        .expect("multimodal render ON");
    let decoded_on = tok_on.0.lock().expect("lock").clone();
    assert!(
        decoded_on.contains("assistant<|role_sep|>\n<think>saw a cat</think>\n\nA cat."),
        "multimodal ON must use GigaChat4 think delimiters: {decoded_on}"
    );
    assert!(
        !decoded_on.contains("<|role_sep|>\n\n<think>"),
        "multimodal ON must not inject Bailing double newline before <think>: {decoded_on}"
    );

    let tok_off = RecordingTokenizer(std::sync::Mutex::new(String::new()));
    let mut plan_off = PromptPlan::from_tokens(Vec::new());
    tpl.with_thinking(ThinkingOption::Off)
        .render_into_with_tokenizer(
            &media_msgs,
            &[],
            true,
            &tok_off,
            &mut plan_off,
            &mut scratch,
        )
        .expect("multimodal render OFF");
    let decoded_off = tok_off.0.lock().expect("lock").clone();
    assert!(
        decoded_off.contains("<think></think>\n\nA cat."),
        "multimodal OFF must collapse prior reasoning to empty <think></think>\\n\\n: {decoded_off}"
    );
    assert!(
        !decoded_off.contains("saw a cat"),
        "multimodal OFF must not retain collapsed reasoning body: {decoded_off}"
    );
}
