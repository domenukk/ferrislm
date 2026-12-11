#![forbid(unsafe_code)]
//! `L182.A` Harness (d) — `tool_call_stream_grammar_fuzz`: streaming & batch tool-call fuzzer.
//!
//! Combines `LibAFL Nautilus` (`NautilusRandomMutator`, `NautilusRecursionMutator`,
//! `NautilusSpliceMutator`) + `#[derive(Autarkie)]` dialect/chunk schedules against
//! `flm-agent::parsing` (`StreamingToolParser` fed `1..=17`-byte chunks + `parse_tool_calls_outcome`).
//!
//! Exercises all 6 tool-call formats (`QwenXml`, `BailingXml`, `MiniCpmXml`, `DeepSeek`,
//! `LlamaJson`, `ChatMlJson`), `<think>...</think>`, `<![CDATA[...]]>`, duplicate `<arg_key>`,
//! unclosed `<tool_call>` degenerate repetition, and nested JSON/XML.

use std::sync::Arc;

use flm_agent::{
    parser::{
        ExpectedToolCall, ParserDialect, StreamEvent, StreamingToolParser, coalesce_stream_events,
        parse_tool_calls_outcome,
    },
    parsing::corpora::chatml_corpus,
    types::ToolCallId,
};
use flm_tokenizer::chat_template::ToolSpec;
use libafl::executors::ExitKind;
use serde::{Deserialize, Serialize};

use crate::{
    autarkie::{Autarkie, run_autarkie_campaign},
    coverage::{CorpusGrowthReport, CoverageRecorder, acquire_non_inproc_test_guard},
    nautilus::{NautilusContext, NautilusInput, NautilusSymbol, run_nautilus_campaign},
};

const MAX_STREAM_CHUNK_BYTES: usize = 17;

/// All 6 tool-call grammar formats fuzzed by `tool_call_stream_grammar_fuzz` (`L182.A`).
#[derive(Autarkie, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FuzzToolDialect {
    /// `Qwen` XML (`<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`).
    QwenXml,
    /// `Bailing` XML (`<tool_call>name\n<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`).
    BailingXml,
    /// `MiniCPM` XML (`<function name="..."><param name="...">...</param></function>`).
    MiniCpmXml,
    /// `DeepSeek` V3/R1 (`<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>...`).
    DeepSeek,
    /// `Llama` / `Mistral` JSON (`[TOOL_CALLS][{"name":...,"arguments":{...}}]`).
    LlamaJson,
    /// `ChatML` JSON (`<think>...</think><tool_call>{"name":...,"arguments":{...}}</tool_call>`).
    ChatMlJson,
}

impl FuzzToolDialect {
    const fn parser_dialect(self) -> ParserDialect {
        match self {
            Self::QwenXml => ParserDialect::Qwen3Coder,
            Self::BailingXml | Self::MiniCpmXml | Self::ChatMlJson => ParserDialect::Standard,
            Self::DeepSeek => ParserDialect::DeepSeek3,
            Self::LlamaJson => ParserDialect::Ministral,
        }
    }

    const fn arm_index(self) -> usize {
        match self {
            Self::QwenXml => 0,
            Self::BailingXml => 1,
            Self::MiniCpmXml => 2,
            Self::DeepSeek => 3,
            Self::LlamaJson => 4,
            Self::ChatMlJson => 5,
        }
    }
}

/// `#[derive(Autarkie)]` schedule selecting tool-call dialect, `1..=17`-byte chunking pattern,
/// and well-formed vs adversarial mutation regime (`L182.A`).
#[derive(Autarkie, Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AutarkieToolStreamSchedule {
    /// Target tool-call dialect (`QwenXml`, `BailingXml`, `MiniCpmXml`, `DeepSeek`, `LlamaJson`, `ChatMlJson`).
    pub dialect: FuzzToolDialect,
    /// Variable byte chunk stride selectors (`1..=17` bytes).
    pub chunk_strides: [u8; 6],
    /// Include `<think>...</think>` prefix with partial `</thi` false-alarms.
    pub include_thinking: bool,
    /// Adversarial perturbation selector (`0..=3` well-formed, `4` CDATA, `5` duplicate `<arg_key>`,
    /// `6` unclosed degenerate repetition, `7` raw byte corruption).
    pub perturbation_mode: u8,
    /// City selector (`Tokyo` vs multi-byte `東京 🚀 café`).
    pub multibyte_utf8: bool,
}

/// Summary report returned by [`run_tool_call_stream_grammar_fuzz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallStreamGrammarFuzzReport {
    /// Coverage-guided corpus growth telemetry for the `LibAFL Nautilus` grammar stage.
    pub nautilus_growth: CorpusGrowthReport,
    /// Coverage-guided corpus growth telemetry for the `Autarkie` dialect/chunk schedule stage.
    pub autarkie_growth: CorpusGrowthReport,
    /// Bitmask of the 6 `FuzzToolDialect`s exercised (`0b11_1111 == 63` when all 6 are covered).
    pub dialects_covered_mask: u8,
    /// Number of streaming-vs-single-shot and streaming-vs-batch equivalences verified.
    pub streaming_equivalences_verified: usize,
    /// Number of adversarial/malformed tool-call streams handled without panic.
    pub adversarial_streams_survived: usize,
}

fn fuzz_tool_specs() -> Vec<ToolSpec> {
    chatml_corpus()
        .into_iter()
        .next()
        .map_or_else(Vec::new, |entry| entry.tools)
}

/// Build the `LibAFL Nautilus` context-free grammar for all 6 tool-call formats (`L182.A`).
///
/// Covers `QwenXml`, `BailingXml`, `MiniCpmXml`, `DeepSeek`, `LlamaJson`, and `ChatMlJson`, plus
/// `<think>...</think>`, `<![CDATA[...]]>`, duplicate `<arg_key>`, nested JSON/XML, and unclosed
/// degenerate repetition.
#[must_use]
pub fn build_tool_call_nautilus_context() -> NautilusContext {
    let mut ctx = NautilusContext::new(5);
    ctx.add_rule(
        "TURN",
        vec![
            NautilusSymbol::Terminal("D_QWEN|".to_owned()),
            NautilusSymbol::NonTerminal("STD_THINK".to_owned()),
            NautilusSymbol::NonTerminal("QWEN_CALL".to_owned()),
        ],
    );
    ctx.add_rule(
        "TURN",
        vec![
            NautilusSymbol::Terminal("D_BAIL|".to_owned()),
            NautilusSymbol::NonTerminal("STD_THINK".to_owned()),
            NautilusSymbol::NonTerminal("BAILING_CALL".to_owned()),
        ],
    );
    ctx.add_rule(
        "TURN",
        vec![
            NautilusSymbol::Terminal("D_MINI|".to_owned()),
            NautilusSymbol::NonTerminal("STD_THINK".to_owned()),
            NautilusSymbol::NonTerminal("MINICPM_CALL".to_owned()),
        ],
    );
    ctx.add_rule(
        "TURN",
        vec![
            NautilusSymbol::Terminal("D_DEEP|".to_owned()),
            NautilusSymbol::NonTerminal("DEEP_THINK".to_owned()),
            NautilusSymbol::NonTerminal("DEEP_CALL".to_owned()),
        ],
    );
    ctx.add_rule(
        "TURN",
        vec![
            NautilusSymbol::Terminal("D_LLAMA|".to_owned()),
            NautilusSymbol::NonTerminal("MIST_THINK".to_owned()),
            NautilusSymbol::NonTerminal("LLAMA_CALL".to_owned()),
        ],
    );
    ctx.add_rule(
        "TURN",
        vec![
            NautilusSymbol::Terminal("D_CHATML|".to_owned()),
            NautilusSymbol::NonTerminal("STD_THINK".to_owned()),
            NautilusSymbol::NonTerminal("CHATML_CALL".to_owned()),
        ],
    );
    ctx.add_rule(
        "TURN",
        vec![
            NautilusSymbol::Terminal("D_ADV|".to_owned()),
            NautilusSymbol::NonTerminal("STD_THINK".to_owned()),
            NautilusSymbol::NonTerminal("ADV_CALL".to_owned()),
        ],
    );

    ctx.add_rule(
        "STD_THINK",
        vec![
            NautilusSymbol::Terminal("<think>\n".to_owned()),
            NautilusSymbol::NonTerminal("THINK_SEQ".to_owned()),
            NautilusSymbol::Terminal("\n</think>\n".to_owned()),
        ],
    );
    ctx.add_terminal_rules("STD_THINK", &[""]);
    ctx.add_rule(
        "THINK_SEQ",
        vec![NautilusSymbol::NonTerminal("THINK_ATOM".to_owned())],
    );
    ctx.add_rule(
        "THINK_SEQ",
        vec![
            NautilusSymbol::NonTerminal("THINK_ATOM".to_owned()),
            NautilusSymbol::NonTerminal("THINK_SEQ".to_owned()),
        ],
    );
    ctx.add_terminal_rules(
        "THINK_ATOM",
        &["checking 東京 🚀 ", "</thi_false_alarm ", "step_ok "],
    );

    ctx.add_terminal_rules(
        "DEEP_THINK",
        &[
            "",
            "<｜begin▁of▁thought｜>\nPlanning lookup.\n<｜end▁of▁thought｜>\n",
        ],
    );
    ctx.add_terminal_rules("MIST_THINK", &["", "[THINK]\nPlanning lookup.\n[/THINK]\n"]);

    ctx.add_rule(
        "QWEN_CALL",
        vec![
            NautilusSymbol::Terminal(
                "<tool_call><function=weather_lookup><parameter=city>".to_owned(),
            ),
            NautilusSymbol::NonTerminal("CITY_RAW".to_owned()),
            NautilusSymbol::Terminal(
                "</parameter><parameter=days>3</parameter></function></tool_call>".to_owned(),
            ),
        ],
    );
    ctx.add_rule(
        "BAILING_CALL",
        vec![
            NautilusSymbol::Terminal(
                "<tool_call>weather_lookup\n<arg_key>city</arg_key>\n<arg_value>".to_owned(),
            ),
            NautilusSymbol::NonTerminal("CITY_RAW".to_owned()),
            NautilusSymbol::Terminal(
                "</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>"
                    .to_owned(),
            ),
        ],
    );
    ctx.add_rule(
        "MINICPM_CALL",
        vec![
            NautilusSymbol::Terminal(
                "<function name=\"weather_lookup\"><param name=\"city\">".to_owned(),
            ),
            NautilusSymbol::NonTerminal("CITY_RAW".to_owned()),
            NautilusSymbol::Terminal(
                "</param><param name=\"days\">3</param></function>".to_owned(),
            ),
        ],
    );
    ctx.add_rule(
        "DEEP_CALL",
        vec![
            NautilusSymbol::Terminal("<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather_lookup\n```json\n{\"city\":\"".to_owned()),
            NautilusSymbol::NonTerminal("CITY_RAW".to_owned()),
            NautilusSymbol::Terminal("\",\"days\":3}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>".to_owned()),
        ],
    );
    ctx.add_rule(
        "LLAMA_CALL",
        vec![
            NautilusSymbol::Terminal(
                "[TOOL_CALLS][{\"name\":\"weather_lookup\",\"arguments\":{\"city\":\"".to_owned(),
            ),
            NautilusSymbol::NonTerminal("CITY_RAW".to_owned()),
            NautilusSymbol::Terminal("\",\"days\":3}}]".to_owned()),
        ],
    );
    ctx.add_rule(
        "CHATML_CALL",
        vec![
            NautilusSymbol::Terminal(
                "<tool_call>\n{\"name\":\"weather_lookup\",\"arguments\":{\"city\":\"".to_owned(),
            ),
            NautilusSymbol::NonTerminal("CITY_RAW".to_owned()),
            NautilusSymbol::Terminal("\",\"days\":3}}\n</tool_call>".to_owned()),
        ],
    );

    ctx.add_terminal_rules("CITY_RAW", &["Tokyo", "Paris", "東京 🚀 café"]);
    ctx.add_terminal_rules(
        "ADV_CALL",
        &[
            "<tool_call>weather_lookup\n<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>raw_xml</arg_key><arg_value><![CDATA[<tag>&raw</tag>]]></arg_value></tool_call>",
            "<tool_call>weather_lookup\n<arg_key>city</arg_key><arg_value>Old</arg_value><arg_key>city</arg_key><arg_value>Override</arg_value></tool_call>",
            "<tool_call>{\"name\":\"weather_lookup\",\"arguments\":{\"city\":\"loop_loop_loop_loop_loop_loop_loop_loop_loop_loop",
            "<tool_call>{\"name\":\"weather_lookup\",\"arguments\":{\"nested\":{\"a\":[1,2,{\"b\":\"c\"}]}}}</tool_call>",
        ],
    );
    ctx
}

fn extract_completed_calls(events: &[StreamEvent]) -> (Vec<ExpectedToolCall>, String) {
    let mut calls = Vec::new();
    let mut reasoning = String::new();
    for ev in events {
        match ev {
            StreamEvent::Reasoning(r) => reasoning.push_str(r),
            StreamEvent::ToolCall(delta) if delta.is_complete => {
                let parsed = match &delta.parsed_arguments {
                    Some(args) => args.clone(),
                    None => serde_json::Value::Null,
                };
                calls.push(ExpectedToolCall::new(
                    delta.name.clone().unwrap_or_else(String::new),
                    parsed,
                ));
            }
            StreamEvent::Content(_) | StreamEvent::ToolCall(_) => {}
        }
    }
    (calls, reasoning.trim().to_owned())
}

fn run_streaming_oneshot(
    dialect: ParserDialect,
    specs: &[ToolSpec],
    raw: &[u8],
) -> (Vec<ExpectedToolCall>, String) {
    let mut parser = StreamingToolParser::new()
        .with_dialect(dialect)
        .with_tools(specs.to_vec());
    let mut events = parser.push_bytes(raw);
    events.extend(parser.finish());
    let coalesced = coalesce_stream_events(events);
    extract_completed_calls(&coalesced)
}

fn run_streaming_variable_chunks(
    dialect: ParserDialect,
    specs: &[ToolSpec],
    raw: &[u8],
    strides: &[u8],
) -> (Vec<ExpectedToolCall>, String) {
    let mut parser = StreamingToolParser::new()
        .with_dialect(dialect)
        .with_tools(specs.to_vec());
    let mut events = Vec::new();
    let mut pos = 0usize;
    let mut step_idx = 0usize;
    while pos < raw.len() {
        let s_raw = strides
            .get(step_idx % strides.len().max(1))
            .copied()
            .unwrap_or(3);
        let chunk_len = (usize::from(s_raw) % MAX_STREAM_CHUNK_BYTES) + 1;
        let end = pos.saturating_add(chunk_len).min(raw.len());
        if let Some(slice) = raw.get(pos..end) {
            events.extend(parser.push_bytes(slice));
        }
        pos = end;
        step_idx = step_idx.saturating_add(1);
    }
    events.extend(parser.finish());
    let coalesced = coalesce_stream_events(events);
    extract_completed_calls(&coalesced)
}

fn render_well_formed_turn(dialect: FuzzToolDialect, city: &str, include_thinking: bool) -> String {
    match dialect {
        FuzzToolDialect::QwenXml => {
            let think = if include_thinking {
                "<think>\nChecking weather </thi false alarm.\n</think>\n"
            } else {
                ""
            };
            format!(
                "{think}<tool_call><function=weather_lookup><parameter=city>{city}</parameter><parameter=days>3</parameter></function></tool_call>"
            )
        }
        FuzzToolDialect::BailingXml => {
            let think = if include_thinking {
                "<think>\nDispatching Bailing XML.\n</think>\n"
            } else {
                ""
            };
            format!(
                "{think}<tool_call>weather_lookup\n<arg_key>city</arg_key>\n<arg_value>{city}</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>"
            )
        }
        FuzzToolDialect::MiniCpmXml => {
            let think = if include_thinking {
                "<think>\nDispatching MiniCPM XML.\n</think>\n"
            } else {
                ""
            };
            format!(
                "{think}<function name=\"weather_lookup\"><param name=\"city\">{city}</param><param name=\"days\">3</param></function>"
            )
        }
        FuzzToolDialect::DeepSeek => {
            let think = if include_thinking {
                "<｜begin▁of▁thought｜>\nDispatching DeepSeek.\n<｜end▁of▁thought｜>\n"
            } else {
                ""
            };
            format!(
                "{think}<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather_lookup\n```json\n{{\"city\":\"{city}\",\"days\":3}}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            )
        }
        FuzzToolDialect::LlamaJson => {
            let think = if include_thinking {
                "[THINK]\nDispatching Llama/Mistral JSON.\n[/THINK]\n"
            } else {
                ""
            };
            format!(
                "{think}[TOOL_CALLS][{{\"name\":\"weather_lookup\",\"arguments\":{{\"city\":\"{city}\",\"days\":3}}}}]"
            )
        }
        FuzzToolDialect::ChatMlJson => {
            let think = if include_thinking {
                "<think>\nDispatching ChatML JSON.\n</think>\n"
            } else {
                ""
            };
            format!(
                "{think}<tool_call>\n{{\"name\":\"weather_lookup\",\"arguments\":{{\"city\":\"{city}\",\"days\":3}}}}\n</tool_call>"
            )
        }
    }
}

fn verify_batch_equivalence_when_supported(
    dialect: FuzzToolDialect,
    text: &str,
    stream_calls: &[ExpectedToolCall],
    cov: &CoverageRecorder,
) {
    let outcome = parse_tool_calls_outcome(text, 0, &|idx| ToolCallId::new(format!("fuzz_{idx}")));
    cov.record_value_bucket(
        8,
        match u64::try_from(outcome.malformed.len()).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
    );
    if matches!(
        dialect,
        FuzzToolDialect::BailingXml
            | FuzzToolDialect::MiniCpmXml
            | FuzzToolDialect::DeepSeek
            | FuzzToolDialect::LlamaJson
            | FuzzToolDialect::ChatMlJson
    ) {
        let batch_calls: Vec<ExpectedToolCall> = outcome
            .calls
            .iter()
            .map(|c| ExpectedToolCall::new(c.name.clone(), c.arguments.clone()))
            .collect();
        assert_eq!(
            batch_calls, stream_calls,
            "parse_tool_calls_outcome diverged from StreamingToolParser on {dialect:?}: {text}"
        );
    }
}

fn parse_nautilus_header(rendered: &str) -> (Option<FuzzToolDialect>, ParserDialect, &str) {
    if let Some(r) = rendered.strip_prefix("D_QWEN|") {
        (Some(FuzzToolDialect::QwenXml), ParserDialect::Qwen3Coder, r)
    } else if let Some(r) = rendered.strip_prefix("D_BAIL|") {
        (
            Some(FuzzToolDialect::BailingXml),
            ParserDialect::Standard,
            r,
        )
    } else if let Some(r) = rendered.strip_prefix("D_MINI|") {
        (
            Some(FuzzToolDialect::MiniCpmXml),
            ParserDialect::Standard,
            r,
        )
    } else if let Some(r) = rendered.strip_prefix("D_DEEP|") {
        (Some(FuzzToolDialect::DeepSeek), ParserDialect::DeepSeek3, r)
    } else if let Some(r) = rendered.strip_prefix("D_LLAMA|") {
        (
            Some(FuzzToolDialect::LlamaJson),
            ParserDialect::Ministral,
            r,
        )
    } else if let Some(r) = rendered.strip_prefix("D_CHATML|") {
        (
            Some(FuzzToolDialect::ChatMlJson),
            ParserDialect::Standard,
            r,
        )
    } else if let Some(r) = rendered.strip_prefix("D_ADV|") {
        (None, ParserDialect::Standard, r)
    } else {
        (None, ParserDialect::Standard, rendered)
    }
}

/// Run the `tool_call_stream_grammar_fuzz` campaign (`LibAFL Nautilus` + `Autarkie` + `MaxMapFeedback`).
///
/// # Errors
/// Returns an error if `LibAFL` campaign initialization or execution fails.
///
/// # Panics
/// Panics if any UTF-8 char-boundary panic occurs, if streaming-vs-oneshot/batch equivalence fails
/// on well-formed turns, or if coverage growth is zero.
pub fn run_tool_call_stream_grammar_fuzz(
    seed: u64,
    iterations: usize,
) -> Result<ToolCallStreamGrammarFuzzReport, Box<dyn std::error::Error>> {
    let half_iters = iterations.div_euclid(2).max(24);
    let second_iters = iterations.saturating_sub(half_iters).max(24);
    let specs = fuzz_tool_specs();

    let mut dialects_covered_mask = 0_u8;
    let mut streaming_equivalences_verified = 0usize;
    let mut adversarial_streams_survived = 0usize;

    let nautilus_ctx = Arc::new(build_tool_call_nautilus_context());
    let nautilus_growth = run_nautilus_campaign(
        seed,
        &nautilus_ctx,
        "TURN",
        4,
        half_iters,
        |tree: &NautilusInput, cov: &CoverageRecorder| {
            let rendered_bytes = tree.unparse_bytes();
            let rendered = String::from_utf8_lossy(&rendered_bytes);
            let (well_formed_dialect, parser_dialect, body) = parse_nautilus_header(&rendered);
            cov.record_value_bucket(1, u64::try_from(tree.node_count()).unwrap_or(1));

            let strides = [1_u8, 2, 3, 5, 11, 17];
            let (oneshot_calls, oneshot_reason) =
                run_streaming_oneshot(parser_dialect, &specs, body.as_bytes());
            let (chunked_calls, chunked_reason) =
                run_streaming_variable_chunks(parser_dialect, &specs, body.as_bytes(), &strides);

            if let Some(d_kind) = well_formed_dialect {
                let bit = 1_u8 << d_kind.arm_index();
                dialects_covered_mask |= bit;
                cov.record_branch(2, d_kind.arm_index());
                assert_eq!(
                    chunked_calls, oneshot_calls,
                    "Nautilus well-formed {d_kind:?} chunked calls diverged from one-shot: {body}"
                );
                assert_eq!(
                    chunked_reason, oneshot_reason,
                    "Nautilus well-formed {d_kind:?} chunked reasoning diverged from one-shot"
                );
                assert_eq!(oneshot_calls.len(), 1);
                verify_batch_equivalence_when_supported(d_kind, body, &oneshot_calls, cov);
                streaming_equivalences_verified = streaming_equivalences_verified.saturating_add(1);
            } else {
                cov.record_branch(2, 6);
                drop(parse_tool_calls_outcome(body, 0, &|idx| {
                    ToolCallId::new(format!("adv_{idx}"))
                }));
                adversarial_streams_survived = adversarial_streams_survived.saturating_add(1);
            }
            ExitKind::Ok
        },
    )?;

    let autarkie_growth = run_autarkie_campaign::<AutarkieToolStreamSchedule, _>(
        seed ^ 0x7001_CA11_182A_u64,
        second_iters,
        |sched: &AutarkieToolStreamSchedule, cov: &CoverageRecorder| {
            let bit = 1_u8 << sched.dialect.arm_index();
            dialects_covered_mask |= bit;
            cov.record_branch(10, sched.dialect.arm_index());
            cov.record_branch(11, usize::from(sched.include_thinking));

            let city = if sched.multibyte_utf8 {
                "東京 🚀 café"
            } else {
                "Tokyo"
            };
            let mode = sched.perturbation_mode % 8;
            cov.record_branch(12, usize::from(mode));

            if mode <= 3 {
                let text = render_well_formed_turn(sched.dialect, city, sched.include_thinking);
                let p_dialect = sched.dialect.parser_dialect();
                let (one_calls, one_reason) =
                    run_streaming_oneshot(p_dialect, &specs, text.as_bytes());
                let (chk_calls, chk_reason) = run_streaming_variable_chunks(
                    p_dialect,
                    &specs,
                    text.as_bytes(),
                    &sched.chunk_strides,
                );
                assert_eq!(chk_calls, one_calls);
                assert_eq!(chk_reason, one_reason);
                assert_eq!(one_calls.len(), 1);
                verify_batch_equivalence_when_supported(sched.dialect, &text, &one_calls, cov);
                streaming_equivalences_verified = streaming_equivalences_verified.saturating_add(1);
            } else {
                let adv_bytes: Vec<u8> = match mode {
                    4 => b"<tool_call>weather_lookup\n<arg_key>city</arg_key><arg_value>Tokyo</arg_value><arg_key>raw_xml</arg_key><arg_value><![CDATA[<a>1 & 2</a>]]></arg_value></tool_call>".to_vec(),
                    5 => b"<tool_call>weather_lookup\n<arg_key>city</arg_key><arg_value>First</arg_value><arg_key>city</arg_key><arg_value>Second</arg_value></tool_call>".to_vec(),
                    6 => {
                        let mut deg = b"<tool_call>{\"name\":\"weather_lookup\",\"arguments\":{\"city\":\"".to_vec();
                        for _ in 0..32 {
                            deg.extend_from_slice(b"repeat_tok_");
                        }
                        deg
                    }
                    _ => {
                        let mut raw = render_well_formed_turn(sched.dialect, city, true).into_bytes();
                        raw.extend_from_slice(&[0xF0, 0x9F, 0xFF, 0xFE]);
                        raw
                    }
                };
                let p_dialect = sched.dialect.parser_dialect();
                let (_c1, _r1) = run_streaming_variable_chunks(
                    p_dialect,
                    &specs,
                    &adv_bytes,
                    &sched.chunk_strides,
                );
                let lossy = String::from_utf8_lossy(&adv_bytes);
                drop(parse_tool_calls_outcome(&lossy, 0, &|idx| {
                    ToolCallId::new(format!("m_{idx}"))
                }));
                adversarial_streams_survived = adversarial_streams_survived.saturating_add(1);
            }
            ExitKind::Ok
        },
    )?;

    {
        let _assert_guard = acquire_non_inproc_test_guard();
        assert!(nautilus_growth.nonzero_map_edges > 0);
        assert!(autarkie_growth.nonzero_map_edges > 0);
        assert!(
            nautilus_growth.corpus_grew(),
            "tool_call Nautilus campaign must grow corpus: {nautilus_growth:?}"
        );
        assert!(
            autarkie_growth.corpus_grew(),
            "tool_call Autarkie campaign must grow corpus: {autarkie_growth:?}"
        );
        if iterations >= 64 {
            assert_eq!(
                dialects_covered_mask.count_ones(),
                6,
                "all 6 tool-call dialects must be exercised, got mask {dialects_covered_mask:#08b}"
            );
        } else {
            assert!(
                dialects_covered_mask.count_ones() >= 4,
                "expected >= 4 tool-call dialects on short smoke run, got {dialects_covered_mask:#08b}"
            );
        }
        assert!(streaming_equivalences_verified > 0);
        assert!(adversarial_streams_survived > 0);
    }

    Ok(ToolCallStreamGrammarFuzzReport {
        nautilus_growth,
        autarkie_growth,
        dialects_covered_mask,
        streaming_equivalences_verified,
        adversarial_streams_survived,
    })
}
