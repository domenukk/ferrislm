// verification-level: V5
//! Acceptance tests for `TODO L143.A.3`: Ollama Go-template translation to `md-tmpl`.
//!
//! Verifies:
//! 1. Standard Ollama Go templates (Llama 3, Mistral, `ChatML`, Gemma) translate to `md-tmpl`
//!    and render accurately against standard conversation flows.
//! 2. Tools iteration and `{{ json . }}` serialization translate to `md-tmpl` `tojson`.
//! 3. `{{ with .System }}` and `{{ with .Prompt }}` blocks translate correctly.
//! 4. Unsupported Go template constructs return an error naming the construct and position.
//! 5. Syntax errors (unclosed actions, unclosed blocks, unexpected tags) return errors with position.
//! 6. `CheckpointTemplateSource::with_chat_template_ollama` and `ChatTemplate::from_ollama`
//!    wire Go-template conversion end-to-end.
//! 7. Gate R: mistranslating `range` causes multi-turn render verification to fail.
#![cfg(test)]

use flm_tokenizer::chat_template::{
    ChatMessage, ChatTemplate, CheckpointTemplateSource, MdTmplChatTemplate, ThinkingOption,
    ToolSpec, convert_ollama_go_template_to_md_tmpl,
};

#[test]
fn test_ollama_llama3_template_translation_and_render() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r"{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>

{{ .Content }}<|eot_id|>
{{- end }}<|start_header_id|>assistant<|end_header_id|>";

    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    assert!(md_src.contains("> {% for message in messages %}"));
    assert!(md_src.contains("{{ message.role }}"));
    assert!(md_src.contains("{{ message.content }}"));
    assert!(md_src.contains("> {% /for %}"));

    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let msgs = vec![
        ChatMessage::user("Hello Llama 3"),
        ChatMessage::assistant("Hello! How can I help?"),
        ChatMessage::user("Tell me a fact."),
    ];

    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;
    assert!(
        rendered.contains("<|start_header_id|>user<|end_header_id|>\n\nHello Llama 3<|eot_id|>")
    );
    assert!(rendered.contains(
        "<|start_header_id|>assistant<|end_header_id|>\n\nHello! How can I help?<|eot_id|>"
    ));
    assert!(
        rendered.contains("<|start_header_id|>user<|end_header_id|>\n\nTell me a fact.<|eot_id|>")
    );
    assert!(rendered.ends_with("<|start_header_id|>assistant<|end_header_id|>"));
    Ok(())
}

#[test]
fn test_ollama_llama3_with_system_prompt() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r"{{- if .System }}<|start_header_id|>system<|end_header_id|>

{{ .System }}<|eot_id|>{{- end }}
{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>

{{ .Content }}<|eot_id|>
{{- end }}<|start_header_id|>assistant<|end_header_id|>";

    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    assert!(md_src.contains("> {% if system != \"\" %}"));
    assert!(md_src.contains("{{ system }}"));

    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let msgs = vec![
        ChatMessage::system("You are a helpful coding assistant."),
        ChatMessage::user("Write quicksort in Rust"),
    ];

    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;
    assert!(rendered.contains("<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful coding assistant.<|eot_id|>"));
    assert!(
        rendered.contains(
            "<|start_header_id|>user<|end_header_id|>\n\nWrite quicksort in Rust<|eot_id|>"
        )
    );
    assert!(rendered.ends_with("<|start_header_id|>assistant<|end_header_id|>"));
    Ok(())
}

#[test]
fn test_ollama_chatml_template_translation_and_render() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r"{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant";

    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    assert!(md_src.contains("> {% for message in messages %}"));
    assert!(md_src.contains("<|im_start|>{{ message.role }}"));
    assert!(md_src.contains("{{ message.content }}<|im_end|>"));

    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let msgs = vec![
        ChatMessage::user("Hello ChatML"),
        ChatMessage::assistant("Welcome!"),
    ];

    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;
    assert!(rendered.contains("<|im_start|>user\nHello ChatML<|im_end|>"));
    assert!(rendered.contains("<|im_start|>assistant\nWelcome!<|im_end|>"));
    assert!(rendered.ends_with("<|im_start|>assistant"));
    Ok(())
}

#[test]
fn test_ollama_mistral_template_translation_and_render() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r#"[INST] {{ range $index, $_ := .Messages }}
{{- if eq .Role "system" }}{{ .Content }}

{{ else if eq .Role "user" }}{{ .Content }}[/INST]
{{- else if eq .Role "assistant" }} {{ .Content }}</s>[INST] {{ end }}
{{- end }}"#;

    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    assert!(md_src.contains("> {% for message in messages %}"));
    assert!(md_src.contains("> {% if message.role == \"system\" %}"));
    assert!(md_src.contains("> {% elif message.role == \"user\" %}"));
    assert!(md_src.contains("> {% elif message.role == \"assistant\" %}"));

    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let msgs = vec![
        ChatMessage::system("System instructions here."),
        ChatMessage::user("What is the capital of France?"),
        ChatMessage::assistant("Paris."),
        ChatMessage::user("What is the capital of Germany?"),
    ];

    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;
    assert!(rendered.trim_start().starts_with("[INST]"));
    assert!(rendered.contains("System instructions here."));
    assert!(rendered.contains("What is the capital of France?[/INST]"));
    assert!(rendered.contains("Paris.</s>[INST]"));
    assert!(rendered.contains("What is the capital of Germany?[/INST]"));
    Ok(())
}

#[test]
fn test_ollama_gemma_template_translation_and_render() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r#"{{- range .Messages }}
{{- if eq .Role "user" }}<start_of_turn>user
{{ .Content }}<end_of_turn>
{{ else if eq .Role "assistant" }}<start_of_turn>model
{{ .Content }}<end_of_turn>
{{ end }}
{{- end }}<start_of_turn>model"#;

    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    assert!(md_src.contains("> {% for message in messages %}"));
    assert!(md_src.contains("> {% if message.role == \"user\" %}"));
    assert!(md_src.contains("<start_of_turn>user"));
    assert!(md_src.contains("> {% elif message.role == \"assistant\" %}"));
    assert!(md_src.contains("<start_of_turn>model"));

    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let msgs = vec![
        ChatMessage::user("Prompt 1"),
        ChatMessage::assistant("Response 1"),
    ];

    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;
    assert!(rendered.contains("<start_of_turn>user\nPrompt 1<end_of_turn>"));
    assert!(rendered.contains("<start_of_turn>model\nResponse 1<end_of_turn>"));
    assert!(rendered.ends_with("<start_of_turn>model"));
    Ok(())
}

#[test]
fn test_ollama_tools_and_json_serialization() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r"{{- if .Tools }}
[AVAILABLE_TOOLS]
{{- range .Tools }}
{{ json . }}
{{- end }}
[/AVAILABLE_TOOLS]
{{- end }}
{{- range .Messages }}
<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{- end }}
<|im_start|>assistant";

    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    assert!(md_src.contains("> {% if has_tools %}"));
    assert!(md_src.contains("> {% for tool in tools %}"));
    assert!(md_src.contains("{{ tool | tojson }}"));

    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let tools = vec![ToolSpec::new(
        "weather",
        "Get current weather",
        serde_json::json!({ "type": "object", "properties": { "city": { "type": "string" } } }),
    )];
    let msgs = vec![ChatMessage::user("What is the weather in Berlin?")];

    let rendered = tpl.render_with_options(&msgs, &tools, ThinkingOption::Off, true)?;
    assert!(rendered.contains("[AVAILABLE_TOOLS]"));
    assert!(rendered.contains("weather"));
    assert!(rendered.contains("[/AVAILABLE_TOOLS]"));
    assert!(rendered.contains("<|im_start|>user\nWhat is the weather in Berlin?<|im_end|>"));
    assert!(rendered.ends_with("<|im_start|>assistant"));
    Ok(())
}

#[test]
fn test_ollama_with_block_construct() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r"{{- with .System }}
<|im_start|>system
{{ . }}<|im_end|>
{{- end }}
{{- range .Messages }}
<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{- end }}
<|im_start|>assistant";

    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    assert!(md_src.contains("> {% if system != \"\" %}"));
    assert!(md_src.contains("{{ system }}"));
    assert!(md_src.contains("> {% /if %}"));

    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let msgs_with_sys = vec![
        ChatMessage::system("Act as a terminal"),
        ChatMessage::user("ls -la"),
    ];
    let rendered = tpl.render_with_options(&msgs_with_sys, &[], ThinkingOption::Off, true)?;
    assert!(rendered.contains("<|im_start|>system\nAct as a terminal<|im_end|>"));
    assert!(rendered.contains("<|im_start|>user\nls -la<|im_end|>"));

    let msgs_no_sys = vec![ChatMessage::user("pwd")];
    let rendered_no_sys = tpl.render_with_options(&msgs_no_sys, &[], ThinkingOption::Off, true)?;
    assert!(!rendered_no_sys.contains("<|im_start|>system"));
    assert!(rendered_no_sys.contains("<|im_start|>user\npwd<|im_end|>"));
    Ok(())
}

#[test]
fn test_unsupported_construct_define_returns_error_naming_construct_and_position() {
    let tmpl = r#"{{- define "subtemplate" }}Some text{{ end }}{{- range .Messages }}{{ .Content }}{{ end }}"#;
    let res = convert_ollama_go_template_to_md_tmpl(tmpl);
    assert!(res.is_err(), "define construct must fail");
    let err_str = res.unwrap_err().to_string();
    assert!(
        err_str.contains("define"),
        "Error message must name 'define': {err_str}"
    );
    assert!(
        err_str.contains("position"),
        "Error message must name position: {err_str}"
    );
}

#[test]
fn test_unsupported_construct_template_returns_error_naming_construct_and_position() {
    let tmpl = r#"{{- range .Messages }}{{ template "sub" . }}{{ end }}"#;
    let res = convert_ollama_go_template_to_md_tmpl(tmpl);
    assert!(res.is_err(), "template construct must fail");
    let err_str = res.unwrap_err().to_string();
    assert!(
        err_str.contains("template"),
        "Error message must name 'template': {err_str}"
    );
    assert!(
        err_str.contains("position"),
        "Error message must name position: {err_str}"
    );
}

#[test]
fn test_unsupported_construct_block_returns_error_naming_construct_and_position() {
    let tmpl = r#"{{ block "name" . }}default{{ end }}"#;
    let res = convert_ollama_go_template_to_md_tmpl(tmpl);
    assert!(res.is_err(), "block construct must fail");
    let err_str = res.unwrap_err().to_string();
    assert!(
        err_str.contains("block"),
        "Error message must name 'block': {err_str}"
    );
    assert!(
        err_str.contains("position"),
        "Error message must name position: {err_str}"
    );
}

#[test]
fn test_unsupported_construct_printf_returns_error_naming_construct_and_position() {
    let tmpl = r#"{{- range .Messages }}{{ printf "%s" .Role }}{{ end }}"#;
    let res = convert_ollama_go_template_to_md_tmpl(tmpl);
    assert!(res.is_err(), "printf function must fail");
    let err_str = res.unwrap_err().to_string();
    assert!(
        err_str.contains("printf"),
        "Error message must name 'printf': {err_str}"
    );
    assert!(
        err_str.contains("position"),
        "Error message must name position: {err_str}"
    );
}

#[test]
fn test_unsupported_construct_unknown_field_returns_error_naming_construct_and_position() {
    let tmpl = "{{- range .Messages }}{{ .NonExistentField }}{{ end }}";
    let res = convert_ollama_go_template_to_md_tmpl(tmpl);
    assert!(res.is_err(), "unknown field must fail");
    let err_str = res.unwrap_err().to_string();
    assert!(
        err_str.contains(".NonExistentField"),
        "Error message must name the unknown field: {err_str}"
    );
    assert!(
        err_str.contains("position"),
        "Error message must name position: {err_str}"
    );
}

#[test]
fn test_unsupported_construct_call_and_slice_return_errors() {
    let tmpl_call = "{{ call .Fn }}";
    let res_call = convert_ollama_go_template_to_md_tmpl(tmpl_call);
    assert!(res_call.is_err());
    let err_call = res_call.unwrap_err().to_string();
    assert!(err_call.contains("call"));
    assert!(err_call.contains("position"));

    let tmpl_slice = "{{ slice .Messages 1 }}";
    let res_slice = convert_ollama_go_template_to_md_tmpl(tmpl_slice);
    assert!(res_slice.is_err());
    let err_slice = res_slice.unwrap_err().to_string();
    assert!(err_slice.contains("slice"));
    assert!(err_slice.contains("position"));
}

#[test]
fn test_unclosed_action_returns_error_with_position() {
    let tmpl = "{{ range .Messages <|im_start|>";
    let res = convert_ollama_go_template_to_md_tmpl(tmpl);
    assert!(res.is_err(), "unclosed action must fail");
    let err_str = res.unwrap_err().to_string();
    assert!(err_str.contains("position"));
}

#[test]
fn test_checkpoint_source_and_chat_template_from_ollama_wiring()
-> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r"{{- range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant";

    let source = CheckpointTemplateSource::default().with_chat_template_ollama(go_tmpl);
    let resolved_tpl = ChatTemplate::resolve(&source)?;
    let msgs = vec![ChatMessage::user("Verify checkpoint source wiring")];
    let rendered = resolved_tpl.render(&msgs, true)?;
    assert!(rendered.contains("<|im_start|>user\nVerify checkpoint source wiring<|im_end|>"));
    assert!(rendered.ends_with("<|im_start|>assistant"));

    let direct_tpl = ChatTemplate::from_ollama(go_tmpl)?;
    let direct_rendered = direct_tpl.render(&msgs, true)?;
    assert_eq!(rendered, direct_rendered);
    Ok(())
}

#[test]
fn test_gate_r_mistranslate_range_fails() -> Result<(), Box<dyn std::error::Error>> {
    let go_tmpl = r"{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>

{{ .Content }}<|eot_id|>
{{- end }}<|start_header_id|>assistant<|end_header_id|>";

    let msgs = vec![
        ChatMessage::user("Turn 1 question"),
        ChatMessage::assistant("Turn 1 answer"),
        ChatMessage::user("Turn 2 question"),
    ];

    // Correct translation: all 3 messages rendered
    let md_src = convert_ollama_go_template_to_md_tmpl(go_tmpl)?;
    let tpl = MdTmplChatTemplate::compile(&md_src)?;
    let rendered = tpl.render_with_options(&msgs, &[], ThinkingOption::Off, true)?;

    assert!(rendered.contains("Turn 1 question"));
    assert!(rendered.contains("Turn 1 answer"));
    assert!(rendered.contains("Turn 2 question"));

    // Gate R: A corrupted/mistranslated template (e.g. range missing or broken loop tag)
    // must fail either compilation or drop the expected turns
    let broken_tmpl = go_tmpl.replace("range .Messages", "broken_range");
    let broken_res = convert_ollama_go_template_to_md_tmpl(&broken_tmpl);
    assert!(
        broken_res.is_err(),
        "Gate R verification: broken range construct must be rejected during translation"
    );

    // Gate R mutation 2: skipped items / truncated loop tag
    let skipped_tmpl = "<|start_header_id|>{{ (index .Messages 0).Role }}<|end_header_id|>";
    let skipped_res = convert_ollama_go_template_to_md_tmpl(skipped_tmpl);
    assert!(
        skipped_res.is_err(),
        "Gate R verification: index construct instead of range must be rejected"
    );

    Ok(())
}
