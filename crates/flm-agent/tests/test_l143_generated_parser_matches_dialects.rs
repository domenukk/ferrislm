// verification-level: V5
//! Verification suite for `L143.B.1`: Parsers generated from templates.
//!
//! Validates:
//! 1. [`TemplateDiffAnalyzer`] extracts boundary markers ([`ToolCallParserSpec`]) from template
//!    rendering outputs (rendering with vs without tool call, and with vs without reasoning).
//! 2. [`StreamingSpecParser`] driven by the generated spec matches hand-tuned dialect parsers
//!    ([`ChatML`], [`Bailing`], [`Mistral`], [`Harmony`], [`Gemma4`], [`DeepSeek3`], [`Qwen3Coder`])
//!    on exact tool names, parsed JSON arguments, and reasoning thoughts.
//! 3. Chunk-split invariance: 1-byte, 2-byte, 5-byte, and whole-message feeds produce identical coalesced events.
//! 4. Gate R: breaking close-marker detection in the analyzer causes extraction to differ and fail.
#![cfg(test)]

use std::error::Error;

use flm_agent::{
    FunctionNameMap, ParserDialect, StreamEvent, StreamingSpecParser, StreamingToolParser,
    TemplateDiffAnalyzer, ToolCallParserSpec, coalesce_stream_events,
};
use flm_tokenizer::chat_template::{ChatTemplateStyle, MdTmplChatTemplate, ToolSpec};
use serde_json::json;

fn feed_with_spec_chunks(
    input: &str,
    chunk_size: usize,
    spec: ToolCallParserSpec,
    tools: &[ToolSpec],
    fn_map: Option<FunctionNameMap>,
) -> Vec<StreamEvent> {
    let mut parser = StreamingSpecParser::new(spec).with_tools(tools.to_vec());
    if let Some(map) = fn_map {
        parser = parser.with_function_name_map(map);
    }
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

fn feed_hand_tuned_chunks(
    input: &str,
    chunk_size: usize,
    dialect: ParserDialect,
    tools: &[ToolSpec],
    fn_map: Option<FunctionNameMap>,
) -> Vec<StreamEvent> {
    let mut parser = StreamingToolParser::new()
        .with_dialect(dialect)
        .with_tools(tools.to_vec());
    if let Some(map) = fn_map {
        parser = parser.with_function_name_map(map);
    }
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

fn standard_test_tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec::new(
            "weather_lookup",
            "Look up weather in a city",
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
            "calculator",
            "Evaluate arithmetic expressions",
            json!({
                "type": "object",
                "properties": {
                    "expression": { "type": "string" }
                }
            }),
        ),
        ToolSpec::new(
            "clock",
            "Get current time",
            json!({
                "type": "object",
                "properties": {
                    "format": { "type": "string" }
                }
            }),
        ),
        ToolSpec::new(
            "mcp.weather/forecast",
            "Forecast via MCP server",
            json!({
                "type": "object",
                "properties": {
                    "city": { "type": "string" },
                    "unit": { "type": "string" }
                }
            }),
        ),
    ]
}

#[test]
fn test_template_diff_analyzer_extracts_markers_for_all_styles() -> Result<(), Box<dyn Error>> {
    let analyzer = TemplateDiffAnalyzer::new();

    // 1. ChatML
    let spec_chatml = analyzer.analyze_style(ChatTemplateStyle::ChatMl)?;
    assert_eq!(spec_chatml.call_open, "<tool_call>");
    assert_eq!(spec_chatml.call_close, "</tool_call>");
    assert_eq!(spec_chatml.reasoning_open.as_deref(), Some("<think>"));
    assert_eq!(spec_chatml.reasoning_close.as_deref(), Some("</think>"));

    // 2. Bailing
    let spec_bailing = analyzer.analyze_style(ChatTemplateStyle::Bailing)?;
    assert_eq!(spec_bailing.call_open, "<tool_call>");
    assert_eq!(spec_bailing.call_close, "</tool_call>");
    assert_eq!(spec_bailing.reasoning_open.as_deref(), Some("<think>"));
    assert_eq!(spec_bailing.reasoning_close.as_deref(), Some("</think>"));

    // 3. Gemma 4
    let spec_gemma = analyzer.analyze_style(ChatTemplateStyle::Gemma4)?;
    assert_eq!(spec_gemma.call_open, "<|tool_call>");
    assert_eq!(spec_gemma.call_close, "<tool_call|>");
    assert_eq!(spec_gemma.reasoning_open.as_deref(), Some("<|thought>"));
    assert_eq!(spec_gemma.reasoning_close.as_deref(), Some("<thought|>"));

    // 4. Qwen3-Coder
    let spec_coder = analyzer.analyze_style(ChatTemplateStyle::Qwen3Coder)?;
    assert_eq!(spec_coder.call_open, "<tool_call>");
    assert_eq!(spec_coder.call_close, "</tool_call>");
    assert_eq!(spec_coder.name_open.as_deref(), Some("<function="));
    assert_eq!(spec_coder.name_close.as_deref(), Some(">"));

    // 5. DeepSeek 3
    let spec_deepseek = analyzer.analyze_style(ChatTemplateStyle::DeepSeek3)?;
    assert_eq!(spec_deepseek.call_open, "<｜tool▁call▁begin｜>");
    assert_eq!(spec_deepseek.call_close, "<｜tool▁call▁end｜>");
    assert_eq!(
        spec_deepseek.reasoning_open.as_deref(),
        Some("<｜begin▁of▁thought｜>")
    );
    assert_eq!(
        spec_deepseek.reasoning_close.as_deref(),
        Some("<｜end▁of▁thought｜>")
    );

    // 6. Ministral
    let spec_ministral = analyzer.analyze_style(ChatTemplateStyle::Ministral)?;
    assert_eq!(spec_ministral.call_open, "[TOOL_CALLS]");
    assert_eq!(spec_ministral.call_close, "]");
    assert_eq!(spec_ministral.reasoning_open.as_deref(), Some("[THINK]"));
    assert_eq!(spec_ministral.reasoning_close.as_deref(), Some("[/THINK]"));

    // 7. Harmony
    let spec_harmony = analyzer.analyze_style(ChatTemplateStyle::Harmony)?;
    assert_eq!(spec_harmony.call_open, "<|start|>assistant to=");
    assert_eq!(spec_harmony.call_close, "<|call|>");
    assert_eq!(
        spec_harmony.reasoning_open.as_deref(),
        Some("<|start|>assistant<|channel|>analysis<|message|>")
    );
    assert_eq!(spec_harmony.reasoning_close.as_deref(), Some("<|end|>"));

    Ok(())
}

#[test]
fn test_template_diff_analyzer_from_md_tmpl() -> Result<(), Box<dyn Error>> {
    let analyzer = TemplateDiffAnalyzer::new();
    let tpl_chatml = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::ChatMl)?;
    let spec = analyzer.analyze_md_tmpl(&tpl_chatml)?;

    assert_eq!(spec.call_open, "<tool_call>");
    assert_eq!(spec.call_close, "</tool_call>");
    assert_eq!(spec.reasoning_open.as_deref(), Some("<think>"));
    assert_eq!(spec.reasoning_close.as_deref(), Some("</think>"));

    Ok(())
}

#[test]
fn test_generated_parser_matches_chatml_and_bailing() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let analyzer = TemplateDiffAnalyzer::new();
    let spec = analyzer.analyze_dialect(ParserDialect::Standard)?;

    // 1. ChatML format with reasoning and single tool call
    let chatml_input = concat!(
        "<think>\n  Evaluating 10 + 25  \n</think>\n",
        "Executing calculator:\n",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"10 + 25\"}}</tool_call>"
    );

    let spec_events =
        feed_with_spec_chunks(chatml_input, chatml_input.len(), spec.clone(), &tools, None);
    let hand_events = feed_hand_tuned_chunks(
        chatml_input,
        chatml_input.len(),
        ParserDialect::Standard,
        &tools,
        None,
    );

    assert_eq!(
        spec_events, hand_events,
        "Generated parser must match hand-tuned ChatML parser"
    );

    // 2. ChatML multi-call
    let chatml_multi = concat!(
        "Calculating sum and checking time:\n",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"10 + 25\"}}</tool_call>\n",
        "And clock:\n",
        "<tool_call>{\"name\": \"clock\", \"arguments\": {\"format\": \"iso8601\"}}</tool_call>"
    );

    let spec_multi = feed_with_spec_chunks(chatml_multi, chatml_multi.len(), spec, &tools, None);
    let hand_multi = feed_hand_tuned_chunks(
        chatml_multi,
        chatml_multi.len(),
        ParserDialect::Standard,
        &tools,
        None,
    );

    assert_eq!(spec_multi, hand_multi);
    assert_eq!(
        spec_multi
            .iter()
            .filter(|e| matches!(e, StreamEvent::ToolCall(_)))
            .count(),
        2
    );

    // 3. Bailing XML format
    let bailing_input = concat!(
        "<think>\n  Looking up weather  \n</think>\n",
        "<tool_call>weather_lookup\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n</tool_call>"
    );

    let spec_bailing = analyzer.analyze_style(ChatTemplateStyle::Bailing)?;
    let spec_bailing_events = feed_with_spec_chunks(
        bailing_input,
        bailing_input.len(),
        spec_bailing,
        &tools,
        None,
    );
    let hand_bailing_events = feed_hand_tuned_chunks(
        bailing_input,
        bailing_input.len(),
        ParserDialect::Standard,
        &tools,
        None,
    );

    assert_eq!(
        spec_bailing_events, hand_bailing_events,
        "Generated parser must match hand-tuned Bailing parser"
    );

    Ok(())
}

#[test]
fn test_generated_parser_matches_gemma4() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let analyzer = TemplateDiffAnalyzer::new();
    let spec = analyzer.analyze_dialect(ParserDialect::Gemma4)?;

    let gemma4_stream = concat!(
        "<|thought>\n  Checking 東京 weather 🚀  \n<thought|>\n",
        "Here is the lookup: ",
        "<|tool_call>call:weather_lookup{city: \"東京 🚀\", days: 3, notes: \"\"\"line 1\nline 2 café\"\"\"}<tool_call|>"
    );

    let spec_events = feed_with_spec_chunks(gemma4_stream, gemma4_stream.len(), spec, &tools, None);
    let hand_events = feed_hand_tuned_chunks(
        gemma4_stream,
        gemma4_stream.len(),
        ParserDialect::Gemma4,
        &tools,
        None,
    );

    assert_eq!(
        spec_events, hand_events,
        "Generated parser must match hand-tuned Gemma4 parser"
    );

    let tc = spec_events.iter().find_map(|ev| match ev {
        StreamEvent::ToolCall(t) => Some(t),
        _ => None,
    });
    assert!(tc.is_some());
    let delta = tc.unwrap();
    assert_eq!(delta.name.as_deref(), Some("weather_lookup"));
    assert_eq!(
        delta.parsed_arguments,
        Some(json!({
            "city": "東京 🚀",
            "days": 3,
            "notes": "line 1\nline 2 café"
        }))
    );

    Ok(())
}

#[test]
fn test_generated_parser_matches_qwen3_coder() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let analyzer = TemplateDiffAnalyzer::new();
    let spec = analyzer.analyze_dialect(ParserDialect::Qwen3Coder)?;

    let qwen3_stream = concat!(
        "<think>\n  Planning query for 東京  \n</think>\n",
        "<tool_call><function=weather_lookup><parameter=city>東京 🚀</parameter><parameter=days>3</parameter><parameter=notes>café</parameter></function></tool_call>"
    );

    let spec_events = feed_with_spec_chunks(qwen3_stream, qwen3_stream.len(), spec, &tools, None);
    let hand_events = feed_hand_tuned_chunks(
        qwen3_stream,
        qwen3_stream.len(),
        ParserDialect::Qwen3Coder,
        &tools,
        None,
    );

    assert_eq!(
        spec_events, hand_events,
        "Generated parser must match hand-tuned Qwen3Coder parser"
    );

    let tc = spec_events.iter().find_map(|ev| match ev {
        StreamEvent::ToolCall(t) => Some(t),
        _ => None,
    });
    assert!(tc.is_some());
    let delta = tc.unwrap();
    assert_eq!(delta.name.as_deref(), Some("weather_lookup"));
    assert_eq!(
        delta.parsed_arguments,
        Some(json!({
            "city": "東京 🚀",
            "days": 3,
            "notes": "café"
        }))
    );

    Ok(())
}

#[test]
fn test_generated_parser_matches_deepseek3() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let analyzer = TemplateDiffAnalyzer::new();
    let spec = analyzer.analyze_dialect(ParserDialect::DeepSeek3)?;

    let deepseek3_stream = concat!(
        "<｜begin▁of▁thought｜>\n  Analyzing 東京 request  \n<｜end▁of▁thought｜>\n",
        "Executing tool:\n",
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather_lookup\n```json\n{\"city\":\"東京 🚀\",\"days\":3,\"notes\":\"café\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    );

    let spec_events =
        feed_with_spec_chunks(deepseek3_stream, deepseek3_stream.len(), spec, &tools, None);
    let hand_events = feed_hand_tuned_chunks(
        deepseek3_stream,
        deepseek3_stream.len(),
        ParserDialect::DeepSeek3,
        &tools,
        None,
    );

    assert_eq!(
        spec_events, hand_events,
        "Generated parser must match hand-tuned DeepSeek3 parser"
    );

    let tc = spec_events.iter().find_map(|ev| match ev {
        StreamEvent::ToolCall(t) => Some(t),
        _ => None,
    });
    assert!(tc.is_some());
    let delta = tc.unwrap();
    assert_eq!(delta.name.as_deref(), Some("weather_lookup"));
    assert_eq!(
        delta.parsed_arguments,
        Some(json!({
            "city": "東京 🚀",
            "days": 3,
            "notes": "café"
        }))
    );

    Ok(())
}

#[test]
fn test_generated_parser_matches_ministral() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let analyzer = TemplateDiffAnalyzer::new();
    let spec = analyzer.analyze_dialect(ParserDialect::Ministral)?;

    let ministral_stream = concat!(
        "[THINK]\n  Thinking about 東京 🚀  \n[/THINK]\n",
        "[TOOL_CALLS][{\"name\": \"weather_lookup\", \"arguments\": {\"city\": \"東京 🚀\", \"days\": 3, \"notes\": \"café\"}}]"
    );

    let spec_events =
        feed_with_spec_chunks(ministral_stream, ministral_stream.len(), spec, &tools, None);
    let hand_events = feed_hand_tuned_chunks(
        ministral_stream,
        ministral_stream.len(),
        ParserDialect::Ministral,
        &tools,
        None,
    );

    assert_eq!(
        spec_events, hand_events,
        "Generated parser must match hand-tuned Ministral parser"
    );

    let tc = spec_events.iter().find_map(|ev| match ev {
        StreamEvent::ToolCall(t) => Some(t),
        _ => None,
    });
    assert!(tc.is_some());
    let delta = tc.unwrap();
    assert_eq!(delta.name.as_deref(), Some("weather_lookup"));
    assert_eq!(
        delta.parsed_arguments,
        Some(json!({
            "city": "東京 🚀",
            "days": 3,
            "notes": "café"
        }))
    );

    Ok(())
}

#[test]
fn test_generated_parser_matches_harmony() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let fn_map = FunctionNameMap::from_tools(&tools);
    let analyzer = TemplateDiffAnalyzer::new();
    let spec = analyzer.analyze_dialect(ParserDialect::Harmony)?;

    let harmony_stream = concat!(
        "<|start|>assistant<|channel|>analysis<|message|>\n  Reasoning about 東京 🚀  \n<|end|>",
        "<|start|>assistant to=functions.mcp_weather_forecast<|channel|>commentary<|constrain|>json<|message|>{\"city\":\"東京 🚀\",\"unit\":\"celsius\"}<|call|>",
        "<|start|>assistant<|channel|>final<|message|>Done checking 東京!<|end|>"
    );

    let spec_events = feed_with_spec_chunks(
        harmony_stream,
        harmony_stream.len(),
        spec,
        &tools,
        Some(fn_map.clone()),
    );
    let hand_events = feed_hand_tuned_chunks(
        harmony_stream,
        harmony_stream.len(),
        ParserDialect::Harmony,
        &tools,
        Some(fn_map),
    );

    assert_eq!(
        spec_events, hand_events,
        "Generated parser must match hand-tuned Harmony parser"
    );

    let tc = spec_events.iter().find_map(|ev| match ev {
        StreamEvent::ToolCall(t) => Some(t),
        _ => None,
    });
    assert!(tc.is_some());
    let delta = tc.unwrap();
    assert_eq!(delta.name.as_deref(), Some("mcp.weather/forecast"));
    assert_eq!(
        delta.parsed_arguments,
        Some(json!({
            "city": "東京 🚀",
            "unit": "celsius"
        }))
    );

    Ok(())
}

#[test]
fn test_chunk_split_invariance_generated_parser() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let analyzer = TemplateDiffAnalyzer::new();

    let test_cases = [
        (
            ParserDialect::Gemma4,
            concat!(
                "<|thought>\n  Checking 東京 weather 🚀  \n<thought|>\n",
                "Here is the lookup: ",
                "<|tool_call>call:weather_lookup{city: \"東京 🚀\", days: 3, notes: \"\"\"line 1\nline 2 café\"\"\"}<tool_call|>"
            ),
        ),
        (
            ParserDialect::Qwen3Coder,
            concat!(
                "<think>\n  Planning query for 東京  \n</think>\n",
                "<tool_call><function=weather_lookup><parameter=city>東京 🚀</parameter><parameter=days>3</parameter><parameter=notes>café</parameter></function></tool_call>"
            ),
        ),
        (
            ParserDialect::DeepSeek3,
            concat!(
                "<｜begin▁of▁thought｜>\n  Analyzing 東京 request  \n<｜end▁of▁thought｜>\n",
                "Executing tool:\n",
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather_lookup\n```json\n{\"city\":\"東京 🚀\",\"days\":3,\"notes\":\"café\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
        ),
        (
            ParserDialect::Ministral,
            concat!(
                "[THINK]\n  Thinking about 東京 🚀  \n[/THINK]\n",
                "[TOOL_CALLS][{\"name\": \"weather_lookup\", \"arguments\": {\"city\": \"東京 🚀\", \"days\": 3, \"notes\": \"café\"}}]"
            ),
        ),
    ];

    for (dialect, input_text) in test_cases {
        let spec = analyzer.analyze_dialect(dialect)?;
        let full = feed_with_spec_chunks(input_text, input_text.len(), spec.clone(), &tools, None);
        let chunk1 = feed_with_spec_chunks(input_text, 1, spec.clone(), &tools, None);
        let chunk2 = feed_with_spec_chunks(input_text, 2, spec.clone(), &tools, None);
        let chunk5 = feed_with_spec_chunks(input_text, 5, spec, &tools, None);

        assert_eq!(
            chunk1, full,
            "1-byte chunks must match full text for {dialect:?}"
        );
        assert_eq!(
            chunk2, full,
            "2-byte chunks must match full text for {dialect:?}"
        );
        assert_eq!(
            chunk5, full,
            "5-byte chunks must match full text for {dialect:?}"
        );
    }

    Ok(())
}

#[test]
fn test_gate_r_broken_close_marker_fails() -> Result<(), Box<dyn Error>> {
    let tools = standard_test_tools();
    let analyzer = TemplateDiffAnalyzer::new();

    // 1. ChatML: break close-marker detection -> extraction differs and fails
    let chatml_input = concat!(
        "<think>\n  Thinking  \n</think>\n",
        "Calling tool:\n",
        "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2 + 2\"}}</tool_call>\n",
        "Tool call finished."
    );
    let hand_events = feed_hand_tuned_chunks(
        chatml_input,
        chatml_input.len(),
        ParserDialect::Standard,
        &tools,
        None,
    );

    let intact_spec = analyzer.analyze_dialect(ParserDialect::Standard)?;
    let intact_events = feed_with_spec_chunks(
        chatml_input,
        chatml_input.len(),
        intact_spec.clone(),
        &tools,
        None,
    );
    assert_eq!(
        intact_events, hand_events,
        "Gate R baseline: intact spec must equal hand-tuned parser"
    );

    // Corrupt close-marker detection in the analyzer
    let mut broken_spec = intact_spec;
    broken_spec.call_close = "</broken_tool_call_tag>".to_owned();

    let broken_events =
        feed_with_spec_chunks(chatml_input, chatml_input.len(), broken_spec, &tools, None);
    assert_ne!(
        broken_events, hand_events,
        "Gate R: broken close-marker must cause extraction to differ from hand-tuned parser"
    );

    // 2. Gemma 4: break close-marker detection
    let gemma_input =
        "<|tool_call>call:weather_lookup{city: \"Tokyo\"}<tool_call|>Done looking up.";
    let gemma_hand = feed_hand_tuned_chunks(
        gemma_input,
        gemma_input.len(),
        ParserDialect::Gemma4,
        &tools,
        None,
    );
    let gemma_intact_spec = analyzer.analyze_dialect(ParserDialect::Gemma4)?;
    let gemma_intact = feed_with_spec_chunks(
        gemma_input,
        gemma_input.len(),
        gemma_intact_spec.clone(),
        &tools,
        None,
    );
    assert_eq!(gemma_intact, gemma_hand);

    let mut gemma_broken = gemma_intact_spec;
    gemma_broken.call_close = "<broken_close|>".to_owned();
    let gemma_broken_events =
        feed_with_spec_chunks(gemma_input, gemma_input.len(), gemma_broken, &tools, None);
    assert_ne!(
        gemma_broken_events, gemma_hand,
        "Gate R: broken close-marker on Gemma4 must cause extraction to differ"
    );

    // 3. Harmony: break close-marker detection
    let harmony_input = "<|start|>assistant to=functions.calculator<|channel|>commentary<|message|>{\"expression\":\"1+1\"}<|call|><|start|>assistant<|channel|>final<|message|>Done calculating!<|end|>";
    let fn_map = FunctionNameMap::from_tools(&tools);
    let harmony_hand = feed_hand_tuned_chunks(
        harmony_input,
        harmony_input.len(),
        ParserDialect::Harmony,
        &tools,
        Some(fn_map.clone()),
    );
    let harmony_intact_spec = analyzer.analyze_dialect(ParserDialect::Harmony)?;
    let harmony_intact = feed_with_spec_chunks(
        harmony_input,
        harmony_input.len(),
        harmony_intact_spec.clone(),
        &tools,
        Some(fn_map.clone()),
    );
    assert_eq!(harmony_intact, harmony_hand);

    let mut harmony_broken = harmony_intact_spec;
    harmony_broken.call_close = "<|broken_call|>".to_owned();
    let harmony_broken_events = feed_with_spec_chunks(
        harmony_input,
        harmony_input.len(),
        harmony_broken,
        &tools,
        Some(fn_map),
    );
    assert_ne!(
        harmony_broken_events, harmony_hand,
        "Gate R: broken close-marker on Harmony must cause extraction to differ"
    );

    Ok(())
}
