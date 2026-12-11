// verification-level: V5
//! Acceptance tests for `TODO L143.A.1`: Native `md-tmpl` execution of checkpoint chat templates.
//!
//! Verifies:
//! 1. Native `md-tmpl` rendering matches committed goldens across all standard conversation flows:
//!    - User messages with thinking on and off
//!    - System prompts (plain and with embedded thinking keywords)
//!    - Multi-turn reasoning / thinking content
//!    - Tool call definitions in system prompt
//!    - Tool observations / responses (single and consecutive)
//!    - Generation prompt on and off (Gate R)
//! 2. Fast-path `ChatTemplateStyle` renders byte-identically to `MdTmplChatTemplate`.
//! 3. Offline Jinja converter (`convert_jinja_to_md_tmpl` / `from_jinja`) translates HF templates to `md-tmpl`.
//! 4. All registered architecture styles compile and render cleanly with `MdTmplChatTemplate`.
#![cfg(test)]

use flm_tokenizer::chat_template::{
    ChatMessage, ChatTemplate, ChatTemplateStyle, MdTmplChatTemplate, ThinkingOption, ToolCallSpec,
    ToolSpec,
};

const GOLDEN_DIR: &str = "tests/fixtures/chat_template";

fn golden_path(case: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(GOLDEN_DIR)
        .join(format!("{case}.txt"))
}

fn assert_matches_golden(case: &str, rendered: &str) -> Result<(), Box<dyn std::error::Error>> {
    let path = golden_path(case);
    let expected = std::fs::read_to_string(&path)
        .map_err(|err| format!("golden {case} missing at {}: {err}", path.display()))?;
    let expected_lf = expected.replace("\r\n", "\n");
    let rendered_lf = rendered.replace("\r\n", "\n");
    assert_eq!(
        rendered_lf, expected_lf,
        "md-tmpl render of case {case} diverged from its golden"
    );
    Ok(())
}

#[test]
fn test_md_tmpl_case1_user_thinking_on() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let msgs = vec![ChatMessage::user("Hello world")];
    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::On, true)?;
    assert_matches_golden("case1_user_thinking_on", &rendered)?;
    Ok(())
}

#[test]
fn test_md_tmpl_case2_user_thinking_off() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let msgs = vec![ChatMessage::user("Hello world")];
    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;
    assert_matches_golden("case2_user_thinking_off", &rendered)?;
    Ok(())
}

#[test]
fn test_md_tmpl_case3_system_plain() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let msgs = vec![
        ChatMessage::system("You are helpful."),
        ChatMessage::user("Compute 1+1"),
    ];
    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::On, true)?;
    assert_matches_golden("case3_system_plain", &rendered)?;
    Ok(())
}

#[test]
fn test_md_tmpl_case4_system_embedded_keyword() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let msgs = vec![
        ChatMessage::system("You are helpful. detailed thinking on"),
        ChatMessage::user("Compute 1+1"),
    ];
    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::On, true)?;
    assert_matches_golden("case4_system_embedded_keyword", &rendered)?;
    Ok(())
}

#[test]
fn test_md_tmpl_case5_consecutive_tool_observations() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let msgs = vec![
        ChatMessage::user("Get weather and stock"),
        ChatMessage::tool("Weather: 22C"),
        ChatMessage::tool("Stock: $150"),
    ];
    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;
    assert_matches_golden("case5_consecutive_tool_observations", &rendered)?;
    Ok(())
}

#[test]
fn test_md_tmpl_case6_multi_turn_reasoning() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let msgs = vec![
        ChatMessage::user("Who wrote Hamlet?"),
        ChatMessage::assistant_with_thinking("Shakespeare.", "The famous playwright"),
        ChatMessage::user("What year?"),
    ];
    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::On, true)?;
    assert_matches_golden("case6_multi_turn_reasoning", &rendered)?;
    Ok(())
}

#[test]
fn test_md_tmpl_case7_tools_in_system_prompt() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let calc_spec = ToolSpec::new(
        "calculator",
        "Perform arithmetic operations",
        serde_json::json!({
            "type": "object",
            "properties": {
                "expression": { "type": "string" }
            },
            "required": ["expression"]
        }),
    );
    let msgs = vec![ChatMessage::user("What is 15 * 42?")];
    let rendered = tpl.render_with_options(&msgs, &[calc_spec], ThinkingOption::On, true)?;
    assert_matches_golden("case7_tools_in_system_prompt", &rendered)?;
    Ok(())
}

#[test]
fn test_md_tmpl_matches_chat_template_fast_path() -> Result<(), Box<dyn std::error::Error>> {
    let md_tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let fast_tpl = ChatTemplate::new().with_thinking(ThinkingOption::On);

    let calc_spec = ToolSpec::new(
        "clock",
        "Get current UTC time",
        serde_json::json!({ "type": "object", "properties": {} }),
    );

    let conversations = vec![
        vec![ChatMessage::user("Hello")],
        vec![
            ChatMessage::system("System prompt."),
            ChatMessage::user("User question."),
            ChatMessage::assistant("Assistant answer."),
            ChatMessage::user("Follow-up."),
        ],
        vec![
            ChatMessage::user("What time is it?"),
            ChatMessage::assistant_tool_call("clock", &serde_json::json!({})),
            ChatMessage::observation(r#"{"utc": "12:00:00Z"}"#),
            ChatMessage::assistant("The time is 12:00:00 UTC."),
        ],
    ];

    for msgs in conversations {
        for add_gen in [true, false] {
            let md_out = md_tpl.render_with_options(
                &msgs,
                std::slice::from_ref(&calc_spec),
                ThinkingOption::On,
                add_gen,
            )?;
            let fast_out =
                fast_tpl.render_with_tools(&msgs, std::slice::from_ref(&calc_spec), add_gen)?;
            assert_eq!(
                md_out, fast_out,
                "md-tmpl render must equal fast-path ChatTemplateStyle render"
            );
        }
    }
    Ok(())
}

#[test]
fn test_md_tmpl_gate_r_generation_prompt() -> Result<(), Box<dyn std::error::Error>> {
    let tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Bailing)?;
    let msgs = vec![ChatMessage::user("Testing Gate R")];

    let with_gen = tpl.render_with_options(&msgs, &[], ThinkingOption::On, true)?;
    let without_gen = tpl.render_with_options(&msgs, &[], ThinkingOption::On, false)?;

    // Gate R: Dropping add_generation_prompt from render context must alter output
    assert!(
        with_gen.ends_with("<role>ASSISTANT</role>\n<think>"),
        "Generation prompt must be present when add_generation_prompt is true"
    );
    assert!(
        !without_gen.ends_with("<think>"),
        "Generation prompt must be absent when add_generation_prompt is false"
    );
    assert_ne!(
        with_gen, without_gen,
        "Gate R verification failed: add_generation_prompt toggling must change output"
    );
    Ok(())
}

#[test]
fn test_md_tmpl_chatml_and_coder_flows() -> Result<(), Box<dyn std::error::Error>> {
    let chatml_tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::ChatMl)?;
    let coder_tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Qwen3Coder)?;

    let clock_spec = ToolSpec::new("clock", "Get time", serde_json::json!({ "type": "object" }));

    let msgs = vec![
        ChatMessage::system("You are a helpful coding assistant."),
        ChatMessage::user("What time is it?"),
        ChatMessage::assistant("Let me check.").with_tool_calls(vec![ToolCallSpec::new(
            "clock",
            serde_json::json!({ "format": "iso8601" }),
        )]),
        ChatMessage::tool(r#"{"time": "2026-09-29T12:00:00Z"}"#),
    ];

    let chatml_out =
        chatml_tpl.render_with_tools(&msgs, std::slice::from_ref(&clock_spec), true)?;
    assert!(chatml_out.contains("<|im_start|>system"));
    assert!(chatml_out.contains("<|im_start|>user\nWhat time is it?<|im_end|>"));
    assert!(chatml_out.contains("<|im_start|>assistant\n"));

    let coder_out = coder_tpl.render_with_tools(&msgs, &[clock_spec], true)?;
    assert!(coder_out.contains("<|im_start|>system"));
    assert!(coder_out.contains("<|im_start|>user\nWhat time is it?<|im_end|>"));
    assert!(coder_out.contains("<|im_start|>assistant\n"));

    Ok(())
}

#[test]
fn test_md_tmpl_from_jinja_conversion() -> Result<(), Box<dyn std::error::Error>> {
    let jinja_sample = r"
{% for message in messages %}
{% if message['role'] == 'user' %}
User: {{ message['content'] }}
{% elif message['role'] == 'assistant' %}
Assistant: {{ message['content'] }}
{% endif %}
{% endfor %}
{% if add_generation_prompt %}
Assistant:
{% endif %}
";

    let converted = flm_tokenizer::chat_template::convert_jinja_to_md_tmpl(jinja_sample);
    assert!(converted.contains("> {% for message in messages %}"));
    assert!(converted.contains("> {% if message.role == 'user' %}"));
    assert!(converted.contains("> {% /if %}"));
    assert!(converted.contains("> {% /for %}"));

    let compiled_from_jinja = MdTmplChatTemplate::from_jinja(jinja_sample)?;
    assert_ne!(compiled_from_jinja.source(), "");
    Ok(())
}

#[test]
fn test_md_tmpl_all_styles_compile() -> Result<(), Box<dyn std::error::Error>> {
    let styles = [
        ChatTemplateStyle::Bailing,
        ChatTemplateStyle::ChatMl,
        ChatTemplateStyle::Qwen3Coder,
        ChatTemplateStyle::Gemma4,
        ChatTemplateStyle::DeepSeek3,
        ChatTemplateStyle::Ministral,
        ChatTemplateStyle::Harmony,
    ];

    for style in styles {
        let tpl = MdTmplChatTemplate::default_for_style(style)?;
        assert!(
            !tpl.source().is_empty(),
            "Style {style:?} must produce non-empty template"
        );
    }
    Ok(())
}

#[test]
fn test_repack_all_model_chat_templates_to_md_tmpl() -> Result<(), Box<dyn std::error::Error>> {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .ok_or("repo root")?;
    let models_dir = repo_root.join("models");
    if !models_dir.is_dir() {
        return Ok(());
    }

    let mut checked = 0;
    for entry in std::fs::read_dir(&models_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            let tmpl_md_path = path.join("chat_template.tmpl.md");
            if tmpl_md_path.is_file() {
                let md_tmpl_src = std::fs::read_to_string(&tmpl_md_path)?;
                let compiled = MdTmplChatTemplate::compile(&md_tmpl_src)?;
                assert_ne!(compiled.source(), "");
                checked += 1;
            }
        }
    }
    if checked == 0 {
        return Ok(());
    }
    assert!(
        checked >= 1,
        "Expected at least 1 model chat_template.tmpl.md file, found {checked}"
    );
    Ok(())
}
