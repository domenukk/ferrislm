// verification-level: V1
//! Gate R integration tests for `ChatTemplateStyle::Inkling2` and `ToolCallFormat::Inkling2Json`
//! (`thinkingmachines/Inkling-2-Mini` `chat_template.jinja` parity + exact special-token ID
//! encoding).

#![forbid(unsafe_code)]

use std::path::Path;

use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource,
    ContentPart, MediaRef, ThinkingOption, ToolSpec,
    chat_template::{
        ParserDialect, ToolCallSpec,
        dialects::{
            ToolCallFormat,
            inkling2::{
                INKLING2_CONTENT_IMAGE, INKLING2_CONTENT_INVOKE_TOOL_JSON, INKLING2_CONTENT_TEXT,
                INKLING2_CONTENT_THINKING, INKLING2_CONTENT_XML, INKLING2_END_MESSAGE,
                INKLING2_IMAGE_PLACEHOLDER, INKLING2_MESSAGE_MODEL, INKLING2_MESSAGE_SYSTEM,
                INKLING2_MESSAGE_TOOL, INKLING2_MESSAGE_USER, INKLING2_MODEL_END_SAMPLING,
                Inkling2ReasoningEffort, render_inkling2_with_effort_into,
            },
        },
    },
    load_tokenizer_from_dir,
};
use serde_json::json;

const REAL_INKLING_MODEL_DIR: &str = "../../models/inkling-2-mini-q4km";

const TOKEN_ID_MESSAGE_USER: u32 = 200_000;
const TOKEN_ID_MESSAGE_MODEL: u32 = 200_001;
const TOKEN_ID_MESSAGE_SYSTEM: u32 = 200_002;
const TOKEN_ID_MESSAGE_TOOL: u32 = 200_003;
const TOKEN_ID_CONTENT_TEXT: u32 = 200_004;
const TOKEN_ID_CONTENT_MODEL_END_SAMPLING: u32 = 200_006;
const TOKEN_ID_CONTENT_THINKING: u32 = 200_008;
const TOKEN_ID_END_MESSAGE: u32 = 200_010;
const TOKEN_ID_CONTENT_XML: u32 = 200_024;
const TOKEN_ID_CONTENT_INVOKE_TOOL_JSON: u32 = 200_049;

const INKLING2_JINJA_SNIPPET: &str = concat!(
    "{%- set role_token = {\"user\": \"<|message_user|>\", \"assistant\": \"<|message_model|>\", \"system\": \"<|message_system|>\", \"tool\": \"<|message_tool|>\"} -%}",
    "{%- for message in messages -%}",
    "{%- generation -%}<|message_model|><|content_thinking|><|end_message|><|content_invoke_tool_json|><|content_model_end_sampling|>{%- endgeneration -%}",
    "{%- endfor -%}"
);

#[test]
fn inkling2_style_and_format_auto_detection() {
    assert_eq!(
        ChatTemplateStyle::classify_jinja(INKLING2_JINJA_SNIPPET),
        Some(ChatTemplateStyle::Inkling2)
    );
    assert_eq!(
        ToolCallFormat::classify_jinja(INKLING2_JINJA_SNIPPET),
        Some(ToolCallFormat::Inkling2Json)
    );
    assert_eq!(
        ChatTemplateStyle::Inkling2.default_tool_call_format(),
        ToolCallFormat::Inkling2Json
    );
    assert_eq!(
        ChatTemplateStyle::Inkling2.parser_dialect(),
        ParserDialect::Inkling2Json
    );
    assert_eq!(
        ChatTemplateStyle::Inkling2.turn_close_marker(),
        INKLING2_MODEL_END_SAMPLING
    );

    for model_type in [
        "inkling2",
        "inkling2_text",
        "inkling2_loop",
        "inkling2_loop_text",
        "INKLING2_LOOP",
    ] {
        let src = CheckpointTemplateSource::from_model_type(model_type);
        let style = ChatTemplateStyle::resolve(&src).expect("resolve inkling2 model_type");
        assert_eq!(style, ChatTemplateStyle::Inkling2);
        let tpl = ChatTemplate::resolve(&src).expect("resolve ChatTemplate for inkling2");
        assert_eq!(tpl.style, ChatTemplateStyle::Inkling2);
        assert_eq!(tpl.tool_call_format, ToolCallFormat::Inkling2Json);
        assert_eq!(tpl.parser_dialect(), ParserDialect::Inkling2Json);
        assert!(tpl.supports_thinking);
    }

    let jinja_src =
        CheckpointTemplateSource::default().with_chat_template_jinja(INKLING2_JINJA_SNIPPET);
    assert_eq!(
        ChatTemplateStyle::resolve(&jinja_src).expect("resolve inline inkling2 jinja"),
        ChatTemplateStyle::Inkling2
    );
}

#[test]
fn inkling2_exact_jinja_rendering_thinking_off_on_and_efforts() {
    let msgs = vec![
        ChatMessage::system("You are concise."),
        ChatMessage::user("What is the capital of France?"),
    ];

    let tpl_off = ChatTemplate::new()
        .with_style(ChatTemplateStyle::Inkling2)
        .with_thinking(ThinkingOption::Off);
    let rendered_off = tpl_off.render(&msgs, true).expect("render effort 0");
    let expected_off = concat!(
        "<|message_system|><|content_text|>You are concise.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
        "<|message_user|><|content_text|>What is the capital of France?<|end_message|>"
    );
    assert_eq!(rendered_off, expected_off);
    assert_eq!(
        tpl_off
            .render_via_md_tmpl(&msgs, &[], true)
            .expect("md-tmpl effort 0"),
        expected_off
    );
    assert!(
        !rendered_off.ends_with(INKLING2_MESSAGE_MODEL),
        "Inkling-2 add_generation_prompt must NOT append <|message_model|>"
    );

    let tpl_on = ChatTemplate::new()
        .with_style(ChatTemplateStyle::Inkling2)
        .with_thinking(ThinkingOption::On);
    let rendered_on = tpl_on.render(&msgs, true).expect("render effort 0.9");
    let expected_on = concat!(
        "<|message_system|><|content_text|>You are concise.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
        "<|message_user|><|content_text|>What is the capital of France?<|end_message|>"
    );
    assert_eq!(rendered_on, expected_on);
    assert_eq!(
        tpl_on
            .render_via_md_tmpl(&msgs, &[], true)
            .expect("md-tmpl effort 0.9"),
        expected_on
    );

    // System-only conversation appends thinking effort at the end.
    let sys_only = vec![ChatMessage::system("Only system.")];
    let rendered_sys_only = tpl_off.render(&sys_only, true).expect("render system-only");
    let expected_sys_only = concat!(
        "<|message_system|><|content_text|>Only system.<|end_message|>",
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    );
    assert_eq!(rendered_sys_only, expected_sys_only);
    assert_eq!(
        tpl_off
            .render_via_md_tmpl(&sys_only, &[], true)
            .expect("md-tmpl system-only"),
        expected_sys_only
    );

    // Explicit effort labels match exact Jinja effort_map.
    for (label, wire) in [
        ("none", "0"),
        ("minimal", "0.1"),
        ("low", "0.2"),
        ("medium", "0.7"),
        ("high", "0.9"),
        ("xhigh", "0.99"),
        ("max", "0.99"),
    ] {
        let effort = Inkling2ReasoningEffort::from_label(label).expect("valid effort");
        assert_eq!(effort.as_wire_str(), wire);
        let mut buf = String::new();
        render_inkling2_with_effort_into(&[ChatMessage::user("Hi")], &[], effort, &mut buf)
            .expect("render explicit effort");
        assert_eq!(
            buf,
            format!(
                "<|message_system|><|content_text|>Thinking effort level: {wire}<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
            )
        );
    }
    assert!(Inkling2ReasoningEffort::from_label("invalid").is_err());
}

#[test]
fn inkling2_tools_assistant_history_and_image_parts() {
    let tools = vec![ToolSpec::new(
        "get_weather",
        "Fetch forecast",
        json!({
            "type": "object",
            "required": ["city"],
            "properties": {
                "unit": { "type": "string" },
                "city": { "type": "string" }
            }
        }),
    )];
    let msgs = vec![
        ChatMessage::user("Weather in Paris?"),
        ChatMessage::assistant_with_thinking("", "Need weather lookup.").with_tool_calls(vec![
            ToolCallSpec::new("get_weather", json!({"unit": "c", "city": "Paris"}))
                .with_id("call_42"),
        ]),
        ChatMessage::tool("{\"temp\":22}").with_tool_call_id("call_42"),
        ChatMessage::assistant("It is 22C in Paris."),
        ChatMessage::new(
            flm_tokenizer::ChatRole::User,
            vec![
                ContentPart::text("Describe this:"),
                ContentPart::image(MediaRef::from_bytes(b"img-bytes")),
            ],
        ),
    ];

    let tpl = ChatTemplate::new()
        .with_style(ChatTemplateStyle::Inkling2)
        .with_thinking(ThinkingOption::On);
    let rendered = tpl
        .render_with_tools(&msgs, &tools, true)
        .expect("render full tool conversation");

    let expected_tool_decl = concat!(
        "<|message_system|>tool_declare<|content_xml|>",
        "[{\"description\":\"Fetch forecast\",\"name\":\"get_weather\",",
        "\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"},\"unit\":{\"type\":\"string\"}},",
        "\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]",
        "<|end_message|>"
    );
    assert!(
        rendered.starts_with(expected_tool_decl),
        "tool declaration block mismatch:\n{rendered}"
    );
    assert!(
        rendered.contains(concat!(
            "<|message_model|><|content_thinking|>Need weather lookup.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"c\"}}",
            "<|end_message|>",
            "<|content_model_end_sampling|>"
        )),
        "assistant reasoning + tool call block mismatch:\n{rendered}"
    );
    assert!(
        rendered
            .contains("<|message_tool|>get_weather<|content_text|>{\"temp\":22}<|end_message|>"),
        "tool reply must resolve fn_name from prior tool_call_id:\n{rendered}"
    );
    assert!(
        rendered.contains(concat!(
            "<|message_model|><|content_text|>It is 22C in Paris.<|end_message|>",
            "<|content_model_end_sampling|>"
        )),
        "assistant text turn mismatch:\n{rendered}"
    );
    assert!(
        rendered.contains(&format!(
            "{INKLING2_MESSAGE_USER}{INKLING2_CONTENT_TEXT}Describe this:{INKLING2_END_MESSAGE}{INKLING2_MESSAGE_USER}{INKLING2_CONTENT_IMAGE}{INKLING2_IMAGE_PLACEHOLDER}{INKLING2_END_MESSAGE}"
        )),
        "multimodal user image block mismatch:\n{rendered}"
    );

    let md_rendered = tpl
        .render_via_md_tmpl(&msgs, &tools, true)
        .expect("md-tmpl full tool conversation");
    assert_eq!(md_rendered, rendered);
}

#[test]
fn inkling2_synthetic_and_real_tokenizer_encode_special_tokens_atomically() {
    // 1. Synthetic BPE tokenizer with Inkling-2 special tokens.
    let synth_tok_json = r#"{
        "version": "1.0",
        "added_tokens": [
            {"id": 6, "content": "<|message_user|>", "special": true},
            {"id": 7, "content": "<|message_model|>", "special": true},
            {"id": 8, "content": "<|message_system|>", "special": true},
            {"id": 9, "content": "<|message_tool|>", "special": true},
            {"id": 10, "content": "<|content_text|>", "special": true},
            {"id": 11, "content": "<|content_model_end_sampling|>", "special": true},
            {"id": 12, "content": "<|content_thinking|>", "special": true},
            {"id": 13, "content": "<|end_message|>", "special": true},
            {"id": 14, "content": "<|content_xml|>", "special": true},
            {"id": 15, "content": "<|content_invoke_tool_json|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {"<": 0, "|": 1, ">": 2, "H": 3, "i": 4, "0": 5},
            "merges": []
        }
    }"#;
    let synth_tok =
        BpeTokenizer::from_json_bytes(synth_tok_json.as_bytes()).expect("load synth bpe");
    let synth_prompt = format!(
        "{INKLING2_MESSAGE_SYSTEM}{INKLING2_CONTENT_TEXT}0{INKLING2_END_MESSAGE}{INKLING2_MESSAGE_USER}{INKLING2_CONTENT_TEXT}Hi{INKLING2_END_MESSAGE}"
    );
    let synth_ids = flm_tokenizer::Tokenizer::encode(&synth_tok, &synth_prompt, true)
        .expect("encode synth prompt");
    assert_eq!(synth_ids, vec![8, 10, 5, 13, 6, 10, 3, 4, 13]);
    assert_eq!(
        flm_tokenizer::Tokenizer::decode(&synth_tok, &synth_ids, false).expect("decode synth"),
        synth_prompt
    );

    // 2. Real models/inkling-2-mini-q4km tokenizer when present on disk.
    let model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(REAL_INKLING_MODEL_DIR);
    if !model_dir.join("tokenizer.json").is_file() {
        return;
    }
    let real_tok = load_tokenizer_from_dir(&model_dir).expect("load real Inkling tokenizer");
    assert_eq!(
        real_tok.eos_token_id(),
        Some(TOKEN_ID_CONTENT_MODEL_END_SAMPLING)
    );
    let special_pairs = [
        (INKLING2_MESSAGE_USER, TOKEN_ID_MESSAGE_USER),
        (INKLING2_MESSAGE_MODEL, TOKEN_ID_MESSAGE_MODEL),
        (INKLING2_MESSAGE_SYSTEM, TOKEN_ID_MESSAGE_SYSTEM),
        (INKLING2_MESSAGE_TOOL, TOKEN_ID_MESSAGE_TOOL),
        (INKLING2_CONTENT_TEXT, TOKEN_ID_CONTENT_TEXT),
        (
            INKLING2_MODEL_END_SAMPLING,
            TOKEN_ID_CONTENT_MODEL_END_SAMPLING,
        ),
        (INKLING2_CONTENT_THINKING, TOKEN_ID_CONTENT_THINKING),
        (INKLING2_END_MESSAGE, TOKEN_ID_END_MESSAGE),
        (INKLING2_CONTENT_XML, TOKEN_ID_CONTENT_XML),
        (
            INKLING2_CONTENT_INVOKE_TOOL_JSON,
            TOKEN_ID_CONTENT_INVOKE_TOOL_JSON,
        ),
    ];
    for (token_str, expected_id) in special_pairs {
        let ids = real_tok.encode(token_str, true).expect("encode special");
        assert_eq!(
            ids,
            vec![expected_id],
            "Inkling special token '{token_str}' must encode to exact single ID {expected_id}, got {ids:?}"
        );
        let decoded = real_tok
            .decode(&[expected_id], false)
            .expect("decode special with skip_special=false");
        assert_eq!(decoded, token_str);
    }

    let tpl = ChatTemplate::for_model_dir(&model_dir).expect("resolve real Inkling dir template");
    assert_eq!(tpl.style, ChatTemplateStyle::Inkling2);
    let prompt = tpl
        .with_thinking(ThinkingOption::Off)
        .render(
            &[ChatMessage::user(
                "What is the capital of France? Answer in one short sentence.",
            )],
            true,
        )
        .expect("render real prompt");
    let ids = real_tok.encode(&prompt, true).expect("encode real prompt");
    assert_eq!(ids.first().copied(), Some(TOKEN_ID_MESSAGE_SYSTEM));
    assert_eq!(ids.get(1).copied(), Some(TOKEN_ID_CONTENT_TEXT));
    assert!(ids.contains(&TOKEN_ID_END_MESSAGE));
    assert!(ids.contains(&TOKEN_ID_MESSAGE_USER));
    assert_eq!(ids.last().copied(), Some(TOKEN_ID_END_MESSAGE));
}
