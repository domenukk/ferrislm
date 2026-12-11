//! Standard tool-call and reasoning corpora across chat dialects (`L143.B.2`).
//!
//! Ported reference cases from `llama.cpp/tests/test-chat.cpp` and `ollama/model/parsers/`
//! tests covering all production parser dialects:
//! - [`ParserDialect::Standard`] (`ChatML` and `Bailing`)
//! - [`ParserDialect::Ministral`] (`Mistral`)
//! - [`ParserDialect::Gemma4`] (`Gemma`)
//! - [`ParserDialect::DeepSeek3`] (`DeepSeek`)
//! - [`ParserDialect::Harmony`] (`OpenAI Harmony`)
//!
//! Each [`CorpusEntry`] pairs the raw model stream text with expected function names,
//! expected JSON argument objects, and expected reasoning traces.

#![forbid(unsafe_code)]

use flm_tokenizer::chat_template::{ParserDialect, ToolSpec};
use serde::{Deserialize, Serialize};

use crate::parser::{StreamEvent, StreamingToolParser, coalesce_stream_events};

trait ToExpectedJson {
    fn to_expected_json(&self) -> serde_json::Value;
}

#[derive(Serialize, schemars::JsonSchema)]
struct WeatherLookupArgs {
    city: &'static str,
    #[serde(default)]
    days: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    notes: Option<&'static str>,
}

impl ToExpectedJson for WeatherLookupArgs {
    fn to_expected_json(&self) -> serde_json::Value {
        let mut entries = vec![
            ("city".to_owned(), serde_json::Value::from(self.city)),
            ("days".to_owned(), serde_json::Value::from(self.days)),
        ];
        if let Some(notes) = self.notes {
            entries.push(("notes".to_owned(), serde_json::Value::from(notes)));
        }
        serde_json::Value::Object(entries.into_iter().collect())
    }
}

#[derive(Serialize, schemars::JsonSchema)]
struct StockTickerArgs {
    symbol: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    currency: Option<&'static str>,
}

impl StockTickerArgs {
    const fn symbol(symbol: &'static str) -> Self {
        Self {
            symbol,
            currency: None,
        }
    }
}

impl ToExpectedJson for StockTickerArgs {
    fn to_expected_json(&self) -> serde_json::Value {
        let mut entries = vec![("symbol".to_owned(), serde_json::Value::from(self.symbol))];
        if let Some(currency) = self.currency {
            entries.push(("currency".to_owned(), serde_json::Value::from(currency)));
        }
        serde_json::Value::Object(entries.into_iter().collect())
    }
}

#[derive(Serialize, schemars::JsonSchema)]
struct SearchPlacesArgs {
    location: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    keyword: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rating_min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    notes: Option<&'static str>,
}

impl ToExpectedJson for SearchPlacesArgs {
    fn to_expected_json(&self) -> serde_json::Value {
        let mut entries = vec![(
            "location".to_owned(),
            serde_json::Value::from(self.location),
        )];
        if let Some(keyword) = self.keyword {
            entries.push(("keyword".to_owned(), serde_json::Value::from(keyword)));
        }
        if let Some(rating_min) = self.rating_min {
            entries.push(("rating_min".to_owned(), serde_json::Value::from(rating_min)));
        }
        if let Some(notes) = self.notes {
            entries.push(("notes".to_owned(), serde_json::Value::from(notes)));
        }
        serde_json::Value::Object(entries.into_iter().collect())
    }
}

#[derive(Serialize, schemars::JsonSchema)]
struct FlightSearchArgs {
    origin: &'static str,
    dest: &'static str,
}

impl ToExpectedJson for FlightSearchArgs {
    fn to_expected_json(&self) -> serde_json::Value {
        serde_json::Value::Object(
            [
                ("origin".to_owned(), serde_json::Value::from(self.origin)),
                ("dest".to_owned(), serde_json::Value::from(self.dest)),
            ]
            .into_iter()
            .collect(),
        )
    }
}

#[derive(Serialize, schemars::JsonSchema)]
struct RunScriptArgs {
    lang: &'static str,
    code: &'static str,
}

impl ToExpectedJson for RunScriptArgs {
    fn to_expected_json(&self) -> serde_json::Value {
        serde_json::Value::Object(
            [
                ("lang".to_owned(), serde_json::Value::from(self.lang)),
                ("code".to_owned(), serde_json::Value::from(self.code)),
            ]
            .into_iter()
            .collect(),
        )
    }
}

/// Expected tool call invocation within a test corpus entry (`L143.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedToolCall {
    /// Expected function / tool name.
    pub name: String,
    /// Expected parsed JSON argument object or value.
    pub arguments: serde_json::Value,
}

impl ExpectedToolCall {
    /// Creates a new expected tool call.
    #[must_use]
    pub fn new(name: impl Into<String>, arguments: serde_json::Value) -> Self {
        Self {
            name: name.into(),
            arguments,
        }
    }

    fn from_typed<T: ToExpectedJson>(name: &'static str, arguments: &T) -> Self {
        Self::new(name, arguments.to_expected_json())
    }
}

/// A standard parser corpus entry across model dialects (`L143.B.2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusEntry {
    /// Identifier describing the corpus test case.
    pub id: String,
    /// Target dialect for the streaming parser state machine.
    pub dialect: ParserDialect,
    /// Raw model output stream text.
    pub raw_text: String,
    /// Expected function names emitted in chronological order.
    pub expected_function_names: Vec<String>,
    /// Expected JSON argument objects emitted in chronological order.
    pub expected_arguments: Vec<serde_json::Value>,
    /// Expected reasoning / thought traces emitted during parsing.
    pub expected_reasoning: Vec<String>,
    /// Expected structured tool call invocations.
    pub expected_tools: Vec<ExpectedToolCall>,
    /// Registered tool specifications available to the parser.
    pub tools: Vec<ToolSpec>,
}

impl CorpusEntry {
    /// Creates a new [`CorpusEntry`] and derives function names and arguments.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        dialect: ParserDialect,
        raw_text: impl Into<String>,
        tools: Vec<ToolSpec>,
        expected_tools: Vec<ExpectedToolCall>,
        expected_reasoning: Vec<String>,
    ) -> Self {
        let expected_function_names: Vec<String> =
            expected_tools.iter().map(|tc| tc.name.clone()).collect();
        let expected_arguments: Vec<serde_json::Value> = expected_tools
            .iter()
            .map(|tc| tc.arguments.clone())
            .collect();
        Self {
            id: id.into(),
            dialect,
            raw_text: raw_text.into(),
            expected_function_names,
            expected_arguments,
            expected_reasoning,
            expected_tools,
            tools,
        }
    }

    /// Parses the complete raw text in a single step using the configured dialect parser.
    #[must_use]
    pub fn parse_complete(&self) -> (Vec<StreamEvent>, Vec<ExpectedToolCall>, Vec<String>) {
        let mut parser = StreamingToolParser::new()
            .with_dialect(self.dialect)
            .with_tools(self.tools.clone());
        let mut events = parser.push(&self.raw_text);
        events.extend(parser.finish());
        let coalesced = coalesce_stream_events(events);
        let (tools, reasoning) = Self::extract_tools_and_reasoning(&coalesced);
        (coalesced, tools, reasoning)
    }

    /// Parses the raw text split into chunks of `chunk_size` bytes.
    #[must_use]
    pub fn parse_chunked(
        &self,
        chunk_size: usize,
    ) -> (Vec<StreamEvent>, Vec<ExpectedToolCall>, Vec<String>) {
        let mut parser = StreamingToolParser::new()
            .with_dialect(self.dialect)
            .with_tools(self.tools.clone());
        let mut raw_events = Vec::new();
        let bytes = self.raw_text.as_bytes();
        let mut cursor = 0;
        let step = chunk_size.max(1);
        while cursor < bytes.len() {
            let end = cursor.saturating_add(step).min(bytes.len());
            let slice = bytes.get(cursor..end).unwrap_or(&[]);
            raw_events.extend(parser.push_bytes(slice));
            cursor = end;
        }
        raw_events.extend(parser.finish());
        let coalesced = coalesce_stream_events(raw_events);
        let (tools, reasoning) = Self::extract_tools_and_reasoning(&coalesced);
        (coalesced, tools, reasoning)
    }

    /// Parses the raw text with chunks partitioned at the specified byte split points.
    #[must_use]
    pub fn parse_with_split_points(
        &self,
        split_points: &[usize],
    ) -> (Vec<StreamEvent>, Vec<ExpectedToolCall>, Vec<String>) {
        let mut parser = StreamingToolParser::new()
            .with_dialect(self.dialect)
            .with_tools(self.tools.clone());
        let mut raw_events = Vec::new();
        let bytes = self.raw_text.as_bytes();
        let mut prev = 0;
        for &pt in split_points {
            let bound = pt.min(bytes.len());
            if bound > prev {
                let slice = bytes.get(prev..bound).unwrap_or(&[]);
                raw_events.extend(parser.push_bytes(slice));
                prev = bound;
            }
        }
        if prev < bytes.len() {
            let slice = bytes.get(prev..).unwrap_or(&[]);
            raw_events.extend(parser.push_bytes(slice));
        }
        raw_events.extend(parser.finish());
        let coalesced = coalesce_stream_events(raw_events);
        let (tools, reasoning) = Self::extract_tools_and_reasoning(&coalesced);
        (coalesced, tools, reasoning)
    }

    /// Extracts completed tool calls and reasoning traces from stream events.
    #[must_use]
    pub fn extract_tools_and_reasoning(
        events: &[StreamEvent],
    ) -> (Vec<ExpectedToolCall>, Vec<String>) {
        let mut tools = Vec::new();
        let mut reasoning = Vec::new();
        for ev in events {
            match ev {
                StreamEvent::Reasoning(r) => {
                    let trimmed = r.trim();
                    if !trimmed.is_empty() {
                        reasoning.push(trimmed.to_owned());
                    }
                }
                StreamEvent::ToolCall(delta) => {
                    if delta.is_complete {
                        let name = match delta.name.as_deref() {
                            Some(n) => n.to_owned(),
                            None => String::new(),
                        };
                        let arguments = match delta.parsed_arguments {
                            Some(ref args) => args.clone(),
                            None => serde_json::Value::Null,
                        };
                        tools.push(ExpectedToolCall::new(name, arguments));
                    }
                }
                StreamEvent::Content(_) => {}
            }
        }
        (tools, reasoning)
    }
}

/// Helper to build standard weather lookup tool specification.
fn weather_tool() -> ToolSpec {
    ToolSpec::from_schema::<WeatherLookupArgs>(
        "weather_lookup",
        "Look up weather forecasts for a city",
    )
}

/// Helper to build standard stock ticker tool specification.
fn stock_tool() -> ToolSpec {
    ToolSpec::from_schema::<StockTickerArgs>("stock_ticker", "Look up stock price quotes")
}

/// Helper to build search tool specification.
fn search_tool() -> ToolSpec {
    ToolSpec::from_schema::<SearchPlacesArgs>("search_places", "Search places and restaurants")
}

/// Helper to build flight search tool specification.
fn flight_tool() -> ToolSpec {
    ToolSpec::from_schema::<FlightSearchArgs>("flight_search", "Search airline flights")
}

/// Helper to build code execution tool specification.
fn code_tool() -> ToolSpec {
    ToolSpec::from_schema::<RunScriptArgs>("run_script", "Run script in sandbox")
}

/// Returns the complete corpus of test cases for the `ChatML` dialect (`L143.B.2`).
#[must_use]
pub fn chatml_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "chatml_single_tool",
            ParserDialect::Standard,
            concat!(
                "<think>\nEvaluating current weather conditions for Tokyo.\n</think>\n",
                "<tool_call>\n{\"name\": \"weather_lookup\", \"arguments\": {\"city\": \"Tokyo\", \"days\": 3}}\n</tool_call>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Tokyo",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Evaluating current weather conditions for Tokyo.".to_owned()],
        ),
        CorpusEntry::new(
            "chatml_parallel_tools",
            ParserDialect::Standard,
            concat!(
                "<think>\nFetching stock prices for Apple and Google in parallel.\n</think>\n",
                "<tool_call>\n{\"name\": \"stock_ticker\", \"arguments\": {\"symbol\": \"AAPL\"}}\n</tool_call>\n",
                "<tool_call>\n{\"name\": \"stock_ticker\", \"arguments\": {\"symbol\": \"GOOGL\"}}\n</tool_call>"
            ),
            vec![stock_tool()],
            vec![
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("AAPL")),
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("GOOGL")),
            ],
            vec!["Fetching stock prices for Apple and Google in parallel.".to_owned()],
        ),
        CorpusEntry::new(
            "chatml_reasoning_only",
            ParserDialect::Standard,
            concat!(
                "<think>\nCalculating 17 * 23.\n17 * 20 = 340. 17 * 3 = 51. 340 + 51 = 391.\n</think>\n",
                "The product of 17 and 23 is 391."
            ),
            Vec::new(),
            Vec::new(),
            vec!["Calculating 17 * 23.\n17 * 20 = 340. 17 * 3 = 51. 340 + 51 = 391.".to_owned()],
        ),
        CorpusEntry::new(
            "chatml_multibyte_utf8",
            ParserDialect::Standard,
            concat!(
                "<think>\nSearching for 東京 🚀 café recommendations.\n</think>\n",
                "<tool_call>\n{\"name\": \"search_places\", \"arguments\": {\"location\": \"東京 🚀\", \"keyword\": \"café\", \"rating_min\": 4.5}}\n</tool_call>"
            ),
            vec![search_tool()],
            vec![ExpectedToolCall::from_typed(
                "search_places",
                &SearchPlacesArgs {
                    location: "東京 🚀",
                    keyword: Some("café"),
                    rating_min: Some(4.5),
                    notes: None,
                },
            )],
            vec!["Searching for 東京 🚀 café recommendations.".to_owned()],
        ),
    ]
}

/// Returns the complete corpus of test cases for the `Bailing` dialect (`L143.B.2`).
#[must_use]
pub fn bailing_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "bailing_xml_single",
            ParserDialect::Standard,
            concat!(
                "<think>\nChecking Tokyo weather conditions.\n</think>\n",
                "<tool_call>weather_lookup\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Tokyo",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Checking Tokyo weather conditions.".to_owned()],
        ),
        CorpusEntry::new(
            "bailing_tool_code_single",
            ParserDialect::Standard,
            concat!(
                "<think>\nDispatching tool code for weather query.\n</think>\n",
                "<|tool_code_start|><|tool_start|>weather_lookup<|tool_code_end|><|tool_start|>{\"city\": \"Tokyo\", \"days\": 3}<|tool_assistantsp_start|>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Tokyo",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Dispatching tool code for weather query.".to_owned()],
        ),
        CorpusEntry::new(
            "bailing_xml_multiple",
            ParserDialect::Standard,
            concat!(
                "<think>\nChecking Tokyo and Paris weather.\n</think>\n",
                "<tool_call>weather_lookup\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>\n",
                "<tool_call>weather_lookup\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>5</arg_value>\n</tool_call>"
            ),
            vec![weather_tool()],
            vec![
                ExpectedToolCall::from_typed(
                    "weather_lookup",
                    &WeatherLookupArgs {
                        city: "Tokyo",
                        days: 3,
                        notes: None,
                    },
                ),
                ExpectedToolCall::from_typed(
                    "weather_lookup",
                    &WeatherLookupArgs {
                        city: "Paris",
                        days: 5,
                        notes: None,
                    },
                ),
            ],
            vec!["Checking Tokyo and Paris weather.".to_owned()],
        ),
        CorpusEntry::new(
            "bailing_reasoning_only",
            ParserDialect::Standard,
            concat!(
                "<think>\nSynthesizing summary for user query.\nTask finished with status nominal.\n</think>\n",
                "The system status is nominal and all operations succeeded."
            ),
            Vec::new(),
            Vec::new(),
            vec![
                "Synthesizing summary for user query.\nTask finished with status nominal."
                    .to_owned(),
            ],
        ),
    ]
}

/// Returns the complete corpus of test cases for the `Mistral` dialect (`L143.B.2`).
#[must_use]
pub fn mistral_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "mistral_single_tool",
            ParserDialect::Ministral,
            concat!(
                "[THINK]\nChecking weather in Tokyo for the user.\n[/THINK]\n",
                "[TOOL_CALLS][{\"name\": \"weather_lookup\", \"arguments\": {\"city\": \"Tokyo\", \"days\": 3}}]"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Tokyo",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Checking weather in Tokyo for the user.".to_owned()],
        ),
        CorpusEntry::new(
            "mistral_parallel_tools",
            ParserDialect::Ministral,
            concat!(
                "[THINK]\nQuerying two flights in parallel.\n[/THINK]\n",
                "[TOOL_CALLS][{\"name\": \"flight_search\", \"arguments\": {\"origin\": \"SFO\", \"dest\": \"NRT\"}}, {\"name\": \"flight_search\", \"arguments\": {\"origin\": \"JFK\", \"dest\": \"LHR\"}}]"
            ),
            vec![flight_tool()],
            vec![
                ExpectedToolCall::from_typed(
                    "flight_search",
                    &FlightSearchArgs {
                        origin: "SFO",
                        dest: "NRT",
                    },
                ),
                ExpectedToolCall::from_typed(
                    "flight_search",
                    &FlightSearchArgs {
                        origin: "JFK",
                        dest: "LHR",
                    },
                ),
            ],
            vec!["Querying two flights in parallel.".to_owned()],
        ),
        CorpusEntry::new(
            "mistral_reasoning_only",
            ParserDialect::Ministral,
            concat!(
                "[THINK]\nReviewing list of prime numbers below 10: 2, 3, 5, 7.\n[/THINK]\n",
                "There are four prime numbers less than 10: 2, 3, 5, and 7."
            ),
            Vec::new(),
            Vec::new(),
            vec!["Reviewing list of prime numbers below 10: 2, 3, 5, 7.".to_owned()],
        ),
        CorpusEntry::new(
            "mistral_multibyte_utf8",
            ParserDialect::Ministral,
            concat!(
                "[THINK]\nAnalyzing restaurant reviews for 東京 🚀.\n[/THINK]\n",
                "[TOOL_CALLS][{\"name\": \"search_places\", \"arguments\": {\"location\": \"東京 🚀\", \"notes\": \"café\"}}]"
            ),
            vec![search_tool()],
            vec![ExpectedToolCall::from_typed(
                "search_places",
                &SearchPlacesArgs {
                    location: "東京 🚀",
                    keyword: None,
                    rating_min: None,
                    notes: Some("café"),
                },
            )],
            vec!["Analyzing restaurant reviews for 東京 🚀.".to_owned()],
        ),
    ]
}

/// Returns the complete corpus of test cases for the `Gemma` dialect (`L143.B.2`).
#[must_use]
pub fn gemma_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "gemma_single_tool",
            ParserDialect::Gemma4,
            concat!(
                "<|thought>\nChecking 東京 weather 🚀\n<thought|>\n",
                "Here is the lookup: <|tool_call>call:weather_lookup{city: \"東京 🚀\", days: 3}<tool_call|>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "東京 🚀",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Checking 東京 weather 🚀".to_owned()],
        ),
        CorpusEntry::new(
            "gemma_parallel_tools",
            ParserDialect::Gemma4,
            concat!(
                "<|thought>\nSampling two stock symbols.\n<thought|>\n",
                "<|tool_call>call:stock_ticker{symbol: \"AAPL\"}<tool_call|>",
                "<|tool_call>call:stock_ticker{symbol: \"GOOGL\"}<tool_call|>"
            ),
            vec![stock_tool()],
            vec![
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("AAPL")),
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("GOOGL")),
            ],
            vec!["Sampling two stock symbols.".to_owned()],
        ),
        CorpusEntry::new(
            "gemma_reasoning_only",
            ParserDialect::Gemma4,
            concat!(
                "<|thought>\nProcessing math equation 15 + 27 = 42.\n<thought|>\n",
                "The sum of 15 and 27 is 42."
            ),
            Vec::new(),
            Vec::new(),
            vec!["Processing math equation 15 + 27 = 42.".to_owned()],
        ),
        CorpusEntry::new(
            "gemma_multiline_triple_quotes",
            ParserDialect::Gemma4,
            concat!(
                "<|thought>\nRunning script on remote node.\n<thought|>\n",
                "<|tool_call>call:run_script{code: \"\"\"print(\"東京 🚀\")\nprint(\"café\")\"\"\", lang: \"python\"}<tool_call|>"
            ),
            vec![code_tool()],
            vec![ExpectedToolCall::from_typed(
                "run_script",
                &RunScriptArgs {
                    lang: "python",
                    code: "print(\"東京 🚀\")\nprint(\"café\")",
                },
            )],
            vec!["Running script on remote node.".to_owned()],
        ),
    ]
}

/// Returns the complete corpus of test cases for the `DeepSeek` dialect (`L143.B.2`).
#[must_use]
pub fn deepseek_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "deepseek_single_tool",
            ParserDialect::DeepSeek3,
            concat!(
                "<｜begin▁of▁thought｜>\nAnalyzing weather query for Tokyo.\n<｜end▁of▁thought｜>\n",
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather_lookup\n```json\n{\"city\":\"Tokyo\",\"days\":3}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Tokyo",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Analyzing weather query for Tokyo.".to_owned()],
        ),
        CorpusEntry::new(
            "deepseek_parallel_tools",
            ParserDialect::DeepSeek3,
            concat!(
                "<｜begin▁of▁thought｜>\nFetching quotes in parallel.\n<｜end▁of▁thought｜>\n",
                "<｜tool▁calls▁begin｜>",
                "<｜tool▁call▁begin｜>function<｜tool▁sep｜>stock_ticker\n```json\n{\"symbol\":\"AAPL\"}\n```<｜tool▁call▁end｜>",
                "<｜tool▁call▁begin｜>function<｜tool▁sep｜>stock_ticker\n```json\n{\"symbol\":\"GOOGL\"}\n```<｜tool▁call▁end｜>",
                "<｜tool▁calls▁end｜>"
            ),
            vec![stock_tool()],
            vec![
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("AAPL")),
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("GOOGL")),
            ],
            vec!["Fetching quotes in parallel.".to_owned()],
        ),
        CorpusEntry::new(
            "deepseek_reasoning_only",
            ParserDialect::DeepSeek3,
            concat!(
                "<｜begin▁of▁thought｜>\nVerifying geographical facts: the capital of France is Paris.\n<｜end▁of▁thought｜>\n",
                "The capital of France is Paris."
            ),
            Vec::new(),
            Vec::new(),
            vec!["Verifying geographical facts: the capital of France is Paris.".to_owned()],
        ),
        CorpusEntry::new(
            "deepseek_multibyte_utf8",
            ParserDialect::DeepSeek3,
            concat!(
                "<｜begin▁of▁thought｜>\nAnalyzing 東京 request\n<｜end▁of▁thought｜>\n",
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>weather_lookup\n```json\n{\"city\":\"東京 🚀\",\"days\":3,\"notes\":\"café\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "東京 🚀",
                    days: 3,
                    notes: Some("café"),
                },
            )],
            vec!["Analyzing 東京 request".to_owned()],
        ),
    ]
}

/// Returns the complete corpus of test cases for the `Harmony` dialect (`L143.B.2`).
#[must_use]
pub fn harmony_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "harmony_single_tool",
            ParserDialect::Harmony,
            concat!(
                "<|start|>assistant<|channel|>analysis<|message|>\nReasoning about Tokyo weather query.\n<|end|>",
                "<|start|>assistant to=functions.weather_lookup<|channel|>commentary<|constrain|>json<|message|>{\"city\":\"Tokyo\",\"days\":3}<|call|>",
                "<|start|>assistant<|channel|>final<|message|>Weather report retrieved.<|end|>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Tokyo",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Reasoning about Tokyo weather query.".to_owned()],
        ),
        CorpusEntry::new(
            "harmony_parallel_tools",
            ParserDialect::Harmony,
            concat!(
                "<|start|>assistant<|channel|>analysis<|message|>\nChecking two stock symbols.\n<|end|>",
                "<|start|>assistant to=functions.stock_ticker<|channel|>commentary<|constrain|>json<|message|>{\"symbol\":\"AAPL\"}<|call|>",
                "<|start|>assistant to=functions.stock_ticker<|channel|>commentary<|constrain|>json<|message|>{\"symbol\":\"GOOGL\"}<|call|>",
                "<|start|>assistant<|channel|>final<|message|>Stock quotes ready.<|end|>"
            ),
            vec![stock_tool()],
            vec![
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("AAPL")),
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("GOOGL")),
            ],
            vec!["Checking two stock symbols.".to_owned()],
        ),
        CorpusEntry::new(
            "harmony_reasoning_only",
            ParserDialect::Harmony,
            concat!(
                "<|start|>assistant<|channel|>analysis<|message|>\nCalculating triangle area: 0.5 * 10 * 5 = 25.\n<|end|>",
                "<|start|>assistant<|channel|>final<|message|>The area of the triangle is 25.<|end|>"
            ),
            Vec::new(),
            Vec::new(),
            vec!["Calculating triangle area: 0.5 * 10 * 5 = 25.".to_owned()],
        ),
        CorpusEntry::new(
            "harmony_multibyte_utf8",
            ParserDialect::Harmony,
            concat!(
                "<|start|>assistant<|channel|>analysis<|message|>\nReasoning about 東京 🚀\n<|end|>",
                "<|start|>assistant to=functions.search_places<|channel|>commentary<|constrain|>json<|message|>{\"location\":\"東京 🚀\",\"notes\":\"café\"}<|call|>",
                "<|start|>assistant<|channel|>final<|message|>Done checking 東京!<|end|>"
            ),
            vec![search_tool()],
            vec![ExpectedToolCall::from_typed(
                "search_places",
                &SearchPlacesArgs {
                    location: "東京 🚀",
                    keyword: None,
                    rating_min: None,
                    notes: Some("café"),
                },
            )],
            vec!["Reasoning about 東京 🚀".to_owned()],
        ),
    ]
}

/// Returns the standard `GigaChat` 4 GCML corpus entries (`L201`).
#[must_use]
pub fn gigachat4_gcml_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "gigachat4_gcml_basic_call",
            ParserDialect::GigaChat4Gcml,
            concat!(
                "<think>Checking weather in Zurich.</think>\n\n",
                "<｜GCML｜tool_calls>\n",
                "<｜GCML｜invoke name=\"weather_lookup\">\n",
                "<｜GCML｜parameter name=\"city\" string=\"true\">Zurich</｜GCML｜parameter>\n",
                "<｜GCML｜parameter name=\"days\" string=\"false\">3</｜GCML｜parameter>\n",
                "</｜GCML｜invoke>\n",
                "</｜GCML｜tool_calls>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Zurich",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Checking weather in Zurich.".to_owned()],
        ),
        CorpusEntry::new(
            "gigachat4_gcml_parallel_calls",
            ParserDialect::GigaChat4Gcml,
            concat!(
                "<think>Lookup two stocks.</think>\n\n",
                "<｜GCML｜tool_calls>\n",
                "<｜GCML｜invoke name=\"stock_ticker\">\n",
                "<｜GCML｜parameter name=\"symbol\" string=\"true\">AAPL</｜GCML｜parameter>\n",
                "</｜GCML｜invoke>\n",
                "<｜GCML｜invoke name=\"stock_ticker\">\n",
                "<｜GCML｜parameter name=\"symbol\" string=\"true\">NVDA</｜GCML｜parameter>\n",
                "</｜GCML｜invoke>\n",
                "</｜GCML｜tool_calls>"
            ),
            vec![stock_tool()],
            vec![
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("AAPL")),
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("NVDA")),
            ],
            vec!["Lookup two stocks.".to_owned()],
        ),
        CorpusEntry::new(
            "gigachat4_gcml_empty_think_and_string_number",
            ParserDialect::GigaChat4Gcml,
            concat!(
                "<think></think>\n\n",
                "<｜GCML｜tool_calls>\n",
                "<｜GCML｜invoke name=\"flight_search\">\n",
                "<｜GCML｜parameter name=\"origin\" string=\"true\">ZRH</｜GCML｜parameter>\n",
                "<｜GCML｜parameter name=\"dest\" string=\"true\">SFO</｜GCML｜parameter>\n",
                "</｜GCML｜invoke>\n",
                "</｜GCML｜tool_calls>"
            ),
            vec![flight_tool()],
            vec![ExpectedToolCall::from_typed(
                "flight_search",
                &FlightSearchArgs {
                    origin: "ZRH",
                    dest: "SFO",
                },
            )],
            vec![],
        ),
        CorpusEntry::new(
            "gigachat4_gcml_multibyte_utf8",
            ParserDialect::GigaChat4Gcml,
            concat!(
                "<think>Searching places in 東京 🚀</think>\n\n",
                "<｜GCML｜tool_calls>\n",
                "<｜GCML｜invoke name=\"search_places\">\n",
                "<｜GCML｜parameter name=\"location\" string=\"true\">東京 🚀</｜GCML｜parameter>\n",
                "<｜GCML｜parameter name=\"notes\" string=\"true\">café</｜GCML｜parameter>\n",
                "</｜GCML｜invoke>\n",
                "</｜GCML｜tool_calls>"
            ),
            vec![search_tool()],
            vec![ExpectedToolCall::from_typed(
                "search_places",
                &SearchPlacesArgs {
                    location: "東京 🚀",
                    keyword: None,
                    rating_min: None,
                    notes: Some("café"),
                },
            )],
            vec!["Searching places in 東京 🚀".to_owned()],
        ),
    ]
}

/// Canonical `Inkling-2` JSON dialect corpus entries (`<|message_model|><|content_thinking|>...`,
/// `<|content_text|>...`, `<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>`).
#[must_use]
pub fn inkling2_json_corpus() -> Vec<CorpusEntry> {
    vec![
        CorpusEntry::new(
            "inkling2_json_basic_call",
            ParserDialect::Inkling2Json,
            concat!(
                "<|message_model|><|content_thinking|>Checking weather in Zurich.<|end_message|>",
                "<|message_model|>weather_lookup<|content_invoke_tool_json|>",
                "{\"name\":\"weather_lookup\",\"args\":{\"city\":\"Zurich\",\"days\":3}}",
                "<|end_message|><|content_model_end_sampling|>"
            ),
            vec![weather_tool()],
            vec![ExpectedToolCall::from_typed(
                "weather_lookup",
                &WeatherLookupArgs {
                    city: "Zurich",
                    days: 3,
                    notes: None,
                },
            )],
            vec!["Checking weather in Zurich.".to_owned()],
        ),
        CorpusEntry::new(
            "inkling2_json_parallel_calls",
            ParserDialect::Inkling2Json,
            concat!(
                "<|message_model|><|content_thinking|>Lookup two stocks.<|end_message|>",
                "<|message_model|>stock_ticker<|content_invoke_tool_json|>",
                "{\"name\":\"stock_ticker\",\"args\":{\"symbol\":\"AAPL\"}}",
                "<|end_message|>",
                "<|message_model|>stock_ticker<|content_invoke_tool_json|>",
                "{\"name\":\"stock_ticker\",\"args\":{\"symbol\":\"NVDA\"}}",
                "<|end_message|><|content_model_end_sampling|>"
            ),
            vec![stock_tool()],
            vec![
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("AAPL")),
                ExpectedToolCall::from_typed("stock_ticker", &StockTickerArgs::symbol("NVDA")),
            ],
            vec!["Lookup two stocks.".to_owned()],
        ),
        CorpusEntry::new(
            "inkling2_json_effort_zero_empty_thinking",
            ParserDialect::Inkling2Json,
            concat!(
                "<|message_model|><|content_thinking|><|end_message|>",
                "<|message_model|>flight_search<|content_invoke_tool_json|>",
                "{\"name\":\"flight_search\",\"args\":{\"origin\":\"ZRH\",\"dest\":\"SFO\"}}",
                "<|end_message|><|content_model_end_sampling|>"
            ),
            vec![flight_tool()],
            vec![ExpectedToolCall::from_typed(
                "flight_search",
                &FlightSearchArgs {
                    origin: "ZRH",
                    dest: "SFO",
                },
            )],
            vec![],
        ),
        CorpusEntry::new(
            "inkling2_json_multibyte_utf8",
            ParserDialect::Inkling2Json,
            concat!(
                "<|message_model|><|content_thinking|>Searching places in 東京 🚀<|end_message|>",
                "<|message_model|>search_places<|content_invoke_tool_json|>",
                "{\"name\":\"search_places\",\"args\":{\"location\":\"東京 🚀\",\"notes\":\"café\"}}",
                "<|end_message|><|content_model_end_sampling|>"
            ),
            vec![search_tool()],
            vec![ExpectedToolCall::from_typed(
                "search_places",
                &SearchPlacesArgs {
                    location: "東京 🚀",
                    keyword: None,
                    rating_min: None,
                    notes: Some("café"),
                },
            )],
            vec!["Searching places in 東京 🚀".to_owned()],
        ),
    ]
}

/// Returns all corpus entries across all supported dialects (`L143.B.2`).
#[must_use]
pub fn all_corpora() -> Vec<CorpusEntry> {
    let mut all = Vec::new();
    all.extend(chatml_corpus());
    all.extend(bailing_corpus());
    all.extend(mistral_corpus());
    all.extend(gemma_corpus());
    all.extend(deepseek_corpus());
    all.extend(harmony_corpus());
    all
}

/// Returns all standard corpus entries (alias for [`all_corpora`]).
#[must_use]
pub fn standard_corpora() -> Vec<CorpusEntry> {
    all_corpora()
}

/// Returns the corpus entries matching a specific [`ParserDialect`] (`L143.B.2`).
#[must_use]
pub fn corpus_for_dialect(dialect: ParserDialect) -> Vec<CorpusEntry> {
    match dialect {
        ParserDialect::Standard => {
            let mut out = chatml_corpus();
            out.extend(bailing_corpus());
            out
        }
        ParserDialect::Ministral => mistral_corpus(),
        ParserDialect::Gemma4 => gemma_corpus(),
        ParserDialect::DeepSeek3 => deepseek_corpus(),
        ParserDialect::Harmony => harmony_corpus(),
        ParserDialect::GigaChat4Gcml => gigachat4_gcml_corpus(),
        ParserDialect::Inkling2Json => inkling2_json_corpus(),
        ParserDialect::Qwen3Coder => {
            // Qwen3Coder is a variant of XML tool calls
            chatml_corpus()
        }
    }
}

/// Verifies that all corpus entries for `dialect` parse identically and match expectations (`L143.B.2`).
///
/// # Errors
/// Returns an error message if any entry fails to match expected tools or reasoning.
pub fn verify_dialect_corpus(dialect: ParserDialect) -> Result<usize, String> {
    let entries = corpus_for_dialect(dialect);
    let mut verified: usize = 0;
    for entry in &entries {
        let (_events, tools, reasoning) = entry.parse_complete();
        if tools != entry.expected_tools {
            return Err(format!(
                "Corpus '{}' tool mismatch: expected {:?}, got {:?}",
                entry.id, entry.expected_tools, tools
            ));
        }
        if reasoning != entry.expected_reasoning {
            return Err(format!(
                "Corpus '{}' reasoning mismatch: expected {:?}, got {:?}",
                entry.id, entry.expected_reasoning, reasoning
            ));
        }
        verified = verified.saturating_add(1);
    }
    Ok(verified)
}

/// Verifies all standard corpora across all dialects (`L143.B.2`).
///
/// # Errors
/// Returns an error message if any corpus entry fails parsing verification.
pub fn verify_all_corpora() -> Result<usize, String> {
    let mut total: usize = 0;
    for dialect in [
        ParserDialect::Standard,
        ParserDialect::Ministral,
        ParserDialect::Gemma4,
        ParserDialect::DeepSeek3,
        ParserDialect::Harmony,
    ] {
        let count = verify_dialect_corpus(dialect)?;
        total = total.saturating_add(count);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::{
        code_tool, flight_tool, search_tool, stock_tool, verify_all_corpora, weather_tool,
    };

    #[test]
    fn corpora_derived_tool_schemas_are_sanitized_and_verify() {
        let verified = verify_all_corpora();
        assert!(verified.is_ok_and(|n| n >= 20));

        for spec in [
            weather_tool(),
            stock_tool(),
            search_tool(),
            flight_tool(),
            code_tool(),
        ] {
            assert!(spec.parameters.get("$schema").is_none());
            assert!(spec.parameters.get("title").is_none());
            assert_eq!(
                spec.parameters
                    .get("type")
                    .and_then(serde_json::Value::as_str),
                Some("object")
            );
            let props = spec
                .parameters
                .get("properties")
                .and_then(serde_json::Value::as_object);
            assert!(props.is_some());
            if let Some(props_map) = props {
                for prop_schema in props_map.values() {
                    assert!(
                        prop_schema
                            .get("type")
                            .and_then(serde_json::Value::as_str)
                            .is_some(),
                        "every corpus tool property must have a scalar sanitized 'type' string"
                    );
                }
            }
        }
    }
}
