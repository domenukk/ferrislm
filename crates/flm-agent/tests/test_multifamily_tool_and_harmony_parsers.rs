// verification-level: V5
//! Verification suite for `L106.B.1`: Family-Specific Streaming Tool & Thinking Parsers
//! (`Gemma4`, `Qwen3Coder`, `DeepSeek3`, `Ministral`, `Harmony`) and `ChatTemplateStyle` pairing.
//!
//! Peak RSS budget: < 50 MB (pure in-memory streaming parser state machines, zero model weights).
#![cfg(test)]

use std::error::Error;

use flm_agent::{
    FunctionNameMap, ParserDialect, StreamEvent, StreamingToolParser, coalesce_stream_events,
};
use flm_tokenizer::chat_template::{
    ChatMessage, ChatTemplate, ChatTemplateStyle, ThinkingOption, ToolSpec,
};
use serde_json::json;

fn feed_chunk_size(
    input: &str,
    chunk_size: usize,
    dialect: ParserDialect,
    tools: &[ToolSpec],
) -> Vec<StreamEvent> {
    let mut parser = StreamingToolParser::new()
        .with_dialect(dialect)
        .with_tools(tools.to_vec());
    let mut raw_events = Vec::new();
    let bytes = input.as_bytes();
    let mut cursor = 0;
    while cursor < bytes.len() {
        let end = cursor.saturating_add(chunk_size).min(bytes.len());
        let slice = bytes.get(cursor..end).unwrap_or(&[]);
        raw_events.extend(parser.push_bytes(slice));
        cursor = end;
    }
    raw_events.extend(parser.finish());
    coalesce_stream_events(raw_events)
}

#[test]
fn test_chat_template_style_dialect_pairing_and_gemma4_tool_rendering() -> Result<(), Box<dyn Error>>
{
    assert_eq!(
        ChatTemplateStyle::Bailing.parser_dialect(),
        ParserDialect::Standard
    );
    assert_eq!(
        ChatTemplateStyle::ChatMl.parser_dialect(),
        ParserDialect::Standard
    );
    assert_eq!(
        ChatTemplateStyle::Gemma4.parser_dialect(),
        ParserDialect::Gemma4
    );
    assert_eq!(
        ChatTemplateStyle::Qwen3Coder.parser_dialect(),
        ParserDialect::Qwen3Coder
    );
    assert_eq!(
        ChatTemplateStyle::DeepSeek3.parser_dialect(),
        ParserDialect::DeepSeek3
    );
    assert_eq!(
        ChatTemplateStyle::Ministral.parser_dialect(),
        ParserDialect::Ministral
    );
    assert_eq!(
        ChatTemplateStyle::Harmony.parser_dialect(),
        ParserDialect::Harmony
    );

    let tool = ToolSpec::new(
        "search_docs",
        "Search documentation",
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" }
            }
        }),
    );
    let tpl = ChatTemplate::new()
        .with_style(ChatTemplateStyle::Gemma4)
        .with_thinking(ThinkingOption::On);
    let rendered = tpl.render_with_tools(
        &[
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("Find rust async docs"),
        ],
        std::slice::from_ref(&tool),
        true,
    )?;
    assert!(
        rendered.contains("<|tool>") && rendered.contains("<tool|>"),
        "Gemma4 template must render <|tool>...<tool|> declarations: {rendered}"
    );
    assert!(rendered.contains("search_docs"));
    Ok(())
}

#[test]
fn test_differential_equivalence_across_all_five_dialects_with_multibyte_utf8() {
    let tools = vec![
        ToolSpec::new(
            "weather_lookup",
            "Look up weather",
            json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "days": { "type": "integer" },
                    "notes": { "type": "string" }
                }
            }),
        ),
        ToolSpec::new(
            "mcp.weather/forecast",
            "Forecast via MCP",
            json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "unit": { "type": "string" }
                }
            }),
        ),
    ];

    // 1. Gemma4 (`<|thought>...<thought|>` and `<|tool_call>call:<name>{...}<tool_call|>`)
    let gemma4_stream = concat!(
        "<|thought>\n  Checking 東京 weather 🚀  \n<thought|>\n",
        "Here is the lookup: ",
        "<|tool_call>call:weather_lookup{city: \"東京 🚀\", days: 3, notes: \"\"\"line 1\nline 2 café\"\"\"}<tool_call|>"
    );

    // 2. Qwen3Coder (`<tool_call><function=<name>><parameter=<key>><value></parameter></function></tool_call>`)
    let qwen3_stream = concat!(
        "<think>\n  Planning query for 東京  \n</think>\n",
        "<tool_call><function=weather_lookup><parameter=city>東京 🚀</parameter><parameter=days>3</parameter><parameter=notes>café</parameter></function></tool_call>"
    );

    // 3. DeepSeek3 (`<｜begin▁of▁thought｜>...<｜end▁of▁thought｜>` and `<｜tool▁calls▁begin｜>...`)
    let deepseek3_stream = concat!(
        "<｜begin▁of▁thought｜>\n  Analyzing 東京 request  \n<｜end▁of▁thought｜>\n",
        "Executing tool:\n",
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather_lookup\n```json\n{\"city\":\"東京 🚀\",\"days\":3,\"notes\":\"café\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    );

    // 4. Ministral (`[THINK]...[/THINK]` and `[TOOL_CALLS][{"name": "...", "arguments": {...}}]`)
    let ministral_stream = concat!(
        "[THINK]\n  Thinking about 東京 🚀  \n[/THINK]\n",
        "[TOOL_CALLS][{\"name\": \"weather_lookup\", \"arguments\": {\"city\": \"東京 🚀\", \"days\": 3, \"notes\": \"café\"}}]"
    );

    // 5. Harmony (`<|start|>assistant<|channel|>analysis<|message|>...<|end|><|start|>assistant to=functions.mcp_weather_forecast<|channel|>commentary<|message|>{...}<|call|>`)
    let harmony_stream = concat!(
        "<|start|>assistant<|channel|>analysis<|message|>\n  Reasoning about 東京 🚀  \n<|end|>",
        "<|start|>assistant to=functions.mcp_weather_forecast<|channel|>commentary<|constrain|>json<|message|>{\"city\":\"東京 🚀\",\"unit\":\"celsius\"}<|call|>",
        "<|start|>assistant<|channel|>final<|message|>Done checking 東京!<|end|>"
    );

    let dialect_cases = [
        (ParserDialect::Gemma4, gemma4_stream, "weather_lookup"),
        (ParserDialect::Qwen3Coder, qwen3_stream, "weather_lookup"),
        (ParserDialect::DeepSeek3, deepseek3_stream, "weather_lookup"),
        (ParserDialect::Ministral, ministral_stream, "weather_lookup"),
        (
            ParserDialect::Harmony,
            harmony_stream,
            "mcp.weather/forecast",
        ),
    ];

    for (dialect, stream_input, expected_tool_name) in dialect_cases {
        let full_events = feed_chunk_size(stream_input, stream_input.len(), dialect, &tools);
        let events_1b = feed_chunk_size(stream_input, 1, dialect, &tools);
        let events_2b = feed_chunk_size(stream_input, 2, dialect, &tools);
        let events_5b = feed_chunk_size(stream_input, 5, dialect, &tools);

        assert_eq!(
            events_1b, full_events,
            "1-byte feed must match full-string feed for {dialect:?}"
        );
        assert_eq!(
            events_2b, full_events,
            "2-byte feed must match full-string feed for {dialect:?}"
        );
        assert_eq!(
            events_5b, full_events,
            "5-byte feed must match full-string feed for {dialect:?}"
        );

        let has_reasoning = full_events
            .iter()
            .any(|ev| matches!(ev, StreamEvent::Reasoning(r) if r.contains("東京")));
        assert!(
            has_reasoning,
            "Dialect {dialect:?} must emit Reasoning event containing '東京', got {full_events:?}"
        );

        let tool_ev = full_events.iter().find_map(|ev| match ev {
            StreamEvent::ToolCall(tc) => Some(tc),
            _ => None,
        });
        assert!(
            tool_ev.is_some(),
            "Dialect {dialect:?} must emit ToolCall event, got {full_events:?}"
        );
        if let Some(tc) = tool_ev {
            assert_eq!(tc.name.as_deref(), Some(expected_tool_name));
            assert!(tc.is_complete);
            let args = tc.parsed_arguments.as_ref();
            assert_eq!(
                args.and_then(|a| a.get("city")).and_then(|v| v.as_str()),
                Some("東京 🚀")
            );
        }
    }
}

#[test]
fn test_qwen3_coder_schema_driven_type_coercion() {
    let tools = vec![ToolSpec::new(
        "configure_port",
        "Configure network port and label",
        json!({
            "type": "object",
            "properties": {
                "port_int": { "type": "integer" },
                "port_str": { "type": "string" },
                "enabled": { "type": "boolean" },
                "tags": { "type": "array" }
            }
        }),
    )];

    let stream = concat!(
        "<tool_call><function=configure_port>",
        "<parameter=port_int>42</parameter>",
        "<parameter=port_str>42</parameter>",
        "<parameter=enabled>true</parameter>",
        "<parameter=tags>[\"edge\", \"fast\"]</parameter>",
        "</function></tool_call>"
    );

    let events = feed_chunk_size(stream, 3, ParserDialect::Qwen3Coder, &tools);
    let tc = events.iter().find_map(|ev| match ev {
        StreamEvent::ToolCall(d) => Some(d),
        _ => None,
    });
    assert!(tc.is_some(), "Expected ToolCall event from Qwen3Coder");
    if let Some(delta) = tc {
        assert_eq!(delta.name.as_deref(), Some("configure_port"));
        assert_eq!(
            delta.parsed_arguments,
            Some(json!({
                "port_int": 42,
                "port_str": "42",
                "enabled": true,
                "tags": ["edge", "fast"]
            }))
        );
    }
}

#[test]
fn test_longest_prefix_tool_name_ambiguity_buffering() {
    let mut parser = StreamingToolParser::new()
        .with_registered_tool_names(vec!["get_user".to_owned(), "get_user_profile".to_owned()]);

    let stream =
        "<tool_call>get_user_profile\n<arg_key>id</arg_key><arg_value>7</arg_value></tool_call>";
    let mut observed_names = Vec::new();

    for b in stream.as_bytes() {
        for ev in parser.push_bytes(std::slice::from_ref(b)) {
            if let StreamEvent::ToolCall(delta) = ev
                && let Some(name) = delta.name
            {
                observed_names.push(name);
            }
        }
    }
    for ev in parser.finish() {
        if let StreamEvent::ToolCall(delta) = ev
            && let Some(name) = delta.name
        {
            observed_names.push(name);
        }
    }

    assert!(
        !observed_names.is_empty(),
        "Must emit tool call name once disambiguated"
    );
    for name in &observed_names {
        assert_eq!(
            name, "get_user_profile",
            "Ambiguous prefix 'get_user' must never be emitted prematurely before delimiter"
        );
    }

    // Also verify that when `get_user` IS followed by a delimiter, it emits `get_user` cleanly
    let mut parser2 = StreamingToolParser::new()
        .with_registered_tool_names(vec!["get_user".to_owned(), "get_user_profile".to_owned()]);
    let stream2 = "<tool_call>get_user\n<arg_key>id</arg_key><arg_value>7</arg_value></tool_call>";
    let mut names2 = Vec::new();
    for b in stream2.as_bytes() {
        for ev in parser2.push_bytes(std::slice::from_ref(b)) {
            if let StreamEvent::ToolCall(delta) = ev
                && let Some(name) = delta.name
            {
                names2.push(name);
            }
        }
    }
    for ev in parser2.finish() {
        if let StreamEvent::ToolCall(delta) = ev
            && let Some(name) = delta.name
        {
            names2.push(name);
        }
    }
    assert!(names2.iter().all(|n| n == "get_user"));
    assert_ne!(names2.len(), 0);

    // And verify FunctionNameMap bidirectional normalization
    let mut map = FunctionNameMap::new();
    let harmony_id = map.register("mcp.server/tool");
    assert_eq!(harmony_id, "mcp_server_tool");
    assert_eq!(map.to_harmony("mcp.server/tool"), "mcp_server_tool");
    assert_eq!(map.from_harmony("mcp_server_tool"), "mcp.server/tool");
}

#[test]
fn test_bailing_tool_call_streaming_and_batch_parsing() {
    use flm_agent::parse_tool_calls;

    let input = "<|tool_code_start|><|tool_start|>calculator<|tool_code_end|><|tool_start|>{\"query\": \"7*8\"}<|tool_assistantsp_start|>";

    // 1. Single-byte streaming test
    let mut parser = StreamingToolParser::new();
    let mut events = Vec::new();
    for b in input.as_bytes() {
        events.extend(parser.push_bytes(std::slice::from_ref(b)));
    }
    events.extend(parser.finish());
    let coalesced = coalesce_stream_events(events);

    // Verify no tool tokens leaked into Content
    for ev in &coalesced {
        if let StreamEvent::Content(text) = ev {
            assert!(
                !text.contains("<|tool_"),
                "Tool tag leaked into content: {text}"
            );
        }
    }

    let tool_call_events: Vec<_> = coalesced
        .iter()
        .filter_map(|ev| match ev {
            StreamEvent::ToolCall(delta) => Some(delta),
            _ => None,
        })
        .collect();

    assert!(
        !tool_call_events.is_empty(),
        "Expected at least one tool call event"
    );
    let completed = tool_call_events
        .iter()
        .find(|d| d.is_complete)
        .expect("Expected a completed tool call delta");
    assert_eq!(completed.name.as_deref(), Some("calculator"));
    assert_eq!(completed.parsed_arguments, Some(json!({ "query": "7*8" })));

    // 2. Text before and after tool call
    let full_text = "I will calculate this for you.\n<|tool_code_start|><|tool_start|>calculator<|tool_code_end|><|tool_start|>{\"query\": \"7*8\"}<|tool_assistantsp_start|>The answer is 56.";
    let mut parser2 = StreamingToolParser::new();
    let mut events2 = Vec::new();
    for chunk in full_text.as_bytes().chunks(4) {
        events2.extend(parser2.push_bytes(chunk));
    }
    events2.extend(parser2.finish());
    let coalesced2 = coalesce_stream_events(events2);

    let mut full_content = String::new();
    let mut found_call = false;
    for ev in coalesced2 {
        match ev {
            StreamEvent::Content(c) => {
                assert!(!c.contains("<|tool_"), "Tool tag leaked into content: {c}");
                full_content.push_str(&c);
            }
            StreamEvent::ToolCall(d) => {
                if d.is_complete {
                    assert_eq!(d.name.as_deref(), Some("calculator"));
                    assert_eq!(d.parsed_arguments, Some(json!({ "query": "7*8" })));
                    found_call = true;
                }
            }
            StreamEvent::Reasoning(_) => {}
        }
    }
    assert!(found_call, "Expected tool call to be found");
    assert!(full_content.contains("I will calculate this for you."));
    assert!(full_content.contains("The answer is 56."));

    // 3. Batch parse verification
    let (clean_text, parsed_calls) = parse_tool_calls(full_text);
    assert!(
        !clean_text.contains("<|tool_"),
        "Tool tags must be stripped in batch parse: {clean_text}"
    );
    assert_eq!(parsed_calls.len(), 1);
    assert_eq!(parsed_calls[0].name, "calculator");
    assert_eq!(parsed_calls[0].arguments, json!({ "query": "7*8" }));
}

#[test]
fn test_gemma4_native_raw_string_quote_delimiter_and_nested_containers() {
    use flm_agent::parser::parse_tool_calls;
    let py_code = concat!(
        "html_content = \"\"\"\n<!DOCTYPE html>\n<html><body>\n",
        "<span id=\"count\">0</span>\n",
        "<button id=\"btn\" onclick=\"() => { count = count + 1; }\">Inc</button>\n",
        "</body></html>\n\"\"\"\n",
        "with open(\"counter.html\", \"w\") as f:\n    f.write(html_content)\n",
    );
    let raw_py = format!("<|tool_call>call:python{{code:<|\"|>{py_code}<|\"|>}}<tool_call|>");
    let (_clean, calls) = parse_tool_calls(&raw_py);
    assert_eq!(
        calls.len(),
        1,
        "expected 1 Gemma 4 python call, got {calls:?}"
    );
    assert_eq!(calls[0].name, "python");
    assert_eq!(calls[0].arguments["code"], json!(py_code));

    let raw_nested = concat!(
        "<|tool_call>call:spawn_subagent{",
        "requested_capabilities:[<|\"|>pure<|\"|>,<|\"|>read_local<|\"|>,<|\"|>write_local<|\"|>],",
        "tasks:[",
        "{role:<|\"|>header_dev<|\"|>,task_description:<|\"|>Write header.js with {a: 1, b: 2}<|\"|>},",
        "{role:<|\"|>footer_dev<|\"|>,task_description:<|\"|>Write footer.js, then report<|\"|>}",
        "],",
        "wait:true",
        "}<tool_call|>",
    );
    let (_clean_nested, nested_calls) = parse_tool_calls(raw_nested);
    assert_eq!(nested_calls.len(), 1);
    assert_eq!(nested_calls[0].name, "spawn_subagent");
    assert_eq!(
        nested_calls[0].arguments["requested_capabilities"],
        json!(["pure", "read_local", "write_local"])
    );
    assert_eq!(
        nested_calls[0].arguments["tasks"][0]["role"],
        json!("header_dev")
    );
    assert_eq!(
        nested_calls[0].arguments["tasks"][0]["task_description"],
        json!("Write header.js with {a: 1, b: 2}")
    );
    assert_eq!(
        nested_calls[0].arguments["tasks"][1]["role"],
        json!("footer_dev")
    );
    assert_eq!(nested_calls[0].arguments["wait"], json!(true));
}

#[test]
fn test_harmony_streaming_fsm_implicit_channel_start_1byte_splits_and_zero_tag_leak() {
    use flm_agent::parser::{FunctionNameMap, parse_harmony_complete};

    let tools = vec![
        ToolSpec::new(
            "get_weather",
            "Get current weather",
            ToolSpec::empty_parameters(),
        ),
        ToolSpec::new("get_time", "Get local time", ToolSpec::empty_parameters()),
    ];

    // 1. Bare `<|channel|>analysis<|message|>...<|end|><|start|>assistant<|channel|>final<|message|>...<|return|>`
    //    (exact continuation after `<|start|>assistant` generation prompt)
    let analysis_to_final = concat!(
        "<|channel|>analysis<|message|>The user asks for the capital of France.<|end|>",
        "<|start|>assistant<|channel|>final<|message|>The capital of France is Paris.<|return|>"
    );
    let full_analysis_final = feed_chunk_size(
        analysis_to_final,
        analysis_to_final.len(),
        ParserDialect::Harmony,
        &tools,
    );
    for chunk_sz in [1usize, 2, 3, 5, 11] {
        let streamed = feed_chunk_size(analysis_to_final, chunk_sz, ParserDialect::Harmony, &tools);
        assert_eq!(
            streamed, full_analysis_final,
            "chunk_size={chunk_sz} diverged on analysis->final Harmony stream"
        );
    }
    let (batch_reasoning, batch_content, batch_tool_calls) =
        parse_harmony_complete(analysis_to_final, &FunctionNameMap::from_tools(&tools));
    assert_eq!(
        batch_reasoning.as_deref(),
        Some("The user asks for the capital of France.")
    );
    assert_eq!(batch_content, "The capital of France is Paris.");
    assert_eq!(batch_tool_calls.len(), 0);
    for forbidden in [
        "<|channel|>",
        "<|message|>",
        "<|end|>",
        "<|start|>",
        "<|return|>",
        "<|call|>",
    ] {
        assert!(!batch_content.contains(forbidden));
        assert!(!batch_reasoning.as_deref().unwrap_or("").contains(forbidden));
    }

    // 2. Analysis -> commentary tool call (`<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{...}<|call|>`)
    let analysis_to_tool = concat!(
        "<|channel|>analysis<|message|>Check weather for Paris.<|end|>",
        "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>"
    );
    let full_tool_stream = feed_chunk_size(
        analysis_to_tool,
        analysis_to_tool.len(),
        ParserDialect::Harmony,
        &tools,
    );
    let one_byte_tool_stream = feed_chunk_size(analysis_to_tool, 1, ParserDialect::Harmony, &tools);
    assert_eq!(one_byte_tool_stream, full_tool_stream);
    let (tool_reasoning, tool_content, parsed_tool_calls) =
        parse_harmony_complete(analysis_to_tool, &FunctionNameMap::from_tools(&tools));
    assert_eq!(tool_reasoning.as_deref(), Some("Check weather for Paris."));
    assert_eq!(
        tool_content, "",
        "tool-only turn must have empty content: {tool_content:?}"
    );
    assert_eq!(parsed_tool_calls.len(), 1);
    assert_eq!(parsed_tool_calls[0].name.as_deref(), Some("get_weather"));
    assert_eq!(parsed_tool_calls[0].arguments_buffer, r#"{"city":"Paris"}"#);

    // 3. Direct stream-start ` to=functions.NAME<|channel|>commentary json<|message|>{...}` with EOF
    //    (simulating engine stop on `<|call|>` token before `<|call|>` text is emitted)
    let eof_tool =
        " to=functions.get_weather<|channel|>commentary json<|message|>{\"city\":\"Zurich\"}";
    let full_eof = feed_chunk_size(eof_tool, eof_tool.len(), ParserDialect::Harmony, &tools);
    let one_byte_eof = feed_chunk_size(eof_tool, 1, ParserDialect::Harmony, &tools);
    assert_eq!(one_byte_eof, full_eof);
    let (_eof_reasoning, eof_content, eof_tool_calls) =
        parse_harmony_complete(eof_tool, &FunctionNameMap::from_tools(&tools));
    assert_eq!(eof_content, "");
    assert_eq!(eof_tool_calls.len(), 1);
    assert_eq!(eof_tool_calls[0].name.as_deref(), Some("get_weather"));
    assert_eq!(eof_tool_calls[0].arguments_buffer, r#"{"city":"Zurich"}"#);

    // 4. Multi-tool sequence across 1-byte splits
    let multi_tool = concat!(
        "<|channel|>analysis<|message|>Need weather and time.<|end|>",
        "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>",
        "<|start|>assistant<|channel|>commentary to=functions.get_time <|constrain|>json<|message|>{\"tz\":\"CET\"}<|call|>"
    );
    let full_multi = feed_chunk_size(multi_tool, multi_tool.len(), ParserDialect::Harmony, &tools);
    let one_byte_multi = feed_chunk_size(multi_tool, 1, ParserDialect::Harmony, &tools);
    assert_eq!(one_byte_multi, full_multi);
    let (multi_reasoning, multi_content, multi_tool_calls) =
        parse_harmony_complete(multi_tool, &FunctionNameMap::from_tools(&tools));
    assert_eq!(multi_reasoning.as_deref(), Some("Need weather and time."));
    assert_eq!(multi_content, "");
    assert_eq!(multi_tool_calls.len(), 2);
    assert_eq!(multi_tool_calls[0].name.as_deref(), Some("get_weather"));
    assert_eq!(multi_tool_calls[1].name.as_deref(), Some("get_time"));
}
