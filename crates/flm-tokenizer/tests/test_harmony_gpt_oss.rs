// verification-level: V5
//! Gate R verification for `OpenAI` Harmony (`gpt-oss-20b` / `gpt-oss-120b`):
//! 1. Header-only GGUF BPE tokenizer loading from `gpt-oss-20b-Q4_K_M.gguf` (control token exact
//!    single-ID encoding, `o200k`/`gpt-4o` pre-tokenization, no spurious `<|startoftext|>` prefix,
//!    clean EOS stop set `<|return|>`, `<|endoftext|>`, `<|call|>` with `<|end|>` NOT an EOS stop).
//! 2. Character-for-character official Harmony chat template rendering (system block, `Reasoning:`
//!    effort levels, developer `# Instructions` + TypeScript `namespace functions`, `CoT` drop on
//!    prior turns, tool-call + tool-result formatting, bare `<|start|>assistant` generation prompt,
//!    and `MdTmplChatTemplate` parity).
//! 3. Auto-detection of `ChatTemplateStyle::Harmony` on standalone `.gguf` files, GGUF + `config.json`
//!    directories, and `model_type` `"gpt-oss"` / `"gpt_oss"`.

#![cfg(test)]
#![forbid(unsafe_code)]

use std::{collections::HashMap, path::PathBuf};

use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource,
    HarmonyReasoningEffort, PreTokenizerKind, ThinkingOption, Tokenizer, ToolCallFormat, ToolSpec,
    chat_template::{MdTmplChatTemplate, ToolCallSpec, dialects::harmony},
};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const HARMONY_CONTROL_TOKEN_IDS: &[(&str, u32)] = &[
    ("<|startoftext|>", 199_998),
    ("<|endoftext|>", 199_999),
    ("<|return|>", 200_002),
    ("<|constrain|>", 200_003),
    ("<|channel|>", 200_005),
    ("<|start|>", 200_006),
    ("<|end|>", 200_007),
    ("<|message|>", 200_008),
    ("<|call|>", 200_012),
    ("<|endofprompt|>", 200_018),
];

const ID_STARTOFTEXT: u32 = 199_998;
const ID_ENDOFTEXT: u32 = 199_999;
const ID_RETURN: u32 = 200_002;
const ID_END: u32 = 200_007;
const ID_CALL: u32 = 200_012;

fn real_gpt_oss_gguf_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/gpt-oss-20b-q4km/gpt-oss-20b-Q4_K_M.gguf")
}

#[derive(Debug, PartialEq, Eq, serde::Deserialize, schemars::JsonSchema)]
struct WeatherArgs {
    /// City to look up.
    city: String,
    /// Optional forecast horizon in days.
    days: Option<u32>,
}

#[test]
fn test_gpt4o_o200k_pre_tokenizer_matches_spec_and_scalar_parity() {
    let kind = PreTokenizerKind::Gpt4o;
    let cases: &[(&str, &[&str])] = &[
        ("Hello world", &["Hello", " world"]),
        ("CamelCase", &["Camel", "Case"]),
        ("HTTPServer", &["HTTPServer"]),
        ("HTML", &["HTML"]),
        ("don't I'm we've", &["don't", " I'm", " we've"]),
        ("1234567", &["123", "456", "7"]),
        ("foo/bar", &["foo", "/bar"]),
        ("a  \n b", &["a", "  \n", " b"]),
        ("   hello", &["  ", " hello"]),
    ];
    for &(input, expected) in cases {
        let fast: Vec<&str> = kind.pre_tokens(input).collect();
        let scalar: Vec<&str> = kind.pre_tokens_scalar(input).collect();
        assert_eq!(fast, expected, "Gpt4o fast split mismatch on {input:?}");
        assert_eq!(scalar, fast, "Gpt4o scalar != fast on {input:?}");
        assert_eq!(fast.concat(), input, "concat invariant failed on {input:?}");
    }
}

#[test]
fn test_harmony_exact_template_rendering_and_md_tmpl_parity() -> TestResult {
    let tpl_default = ChatTemplate::for_model_type("gpt_oss")?;
    assert_eq!(tpl_default.style, ChatTemplateStyle::Harmony);
    assert_eq!(tpl_default.tool_call_format, ToolCallFormat::Harmony);
    assert_eq!(
        tpl_default.style.turn_close_marker(),
        harmony::HARMONY_RETURN
    );

    let tpl_hyphen = ChatTemplate::for_model_type("gpt-oss")?;
    assert_eq!(tpl_hyphen.style, ChatTemplateStyle::Harmony);

    let simple_msgs = [ChatMessage::user("What is the capital of France?")];
    let expected_medium = concat!(
        "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n",
        "Knowledge cutoff: 2024-06\n\n",
        "Reasoning: medium\n\n",
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>",
        "<|start|>user<|message|>What is the capital of France?<|end|>",
        "<|start|>assistant"
    );
    let rendered_medium = tpl_default.render(&simple_msgs, true)?;
    assert_eq!(rendered_medium, expected_medium);
    assert!(
        !rendered_medium.contains("<|end|>\n"),
        "Harmony must not insert spurious newline after <|end|>"
    );

    // enable_thinking: false / ThinkingOption::Off maps to `Reasoning: low`.
    let rendered_low = tpl_default
        .clone()
        .with_thinking(ThinkingOption::Off)
        .render(&simple_msgs, true)?;
    assert!(rendered_low.contains("Reasoning: low\n\n"));
    assert!(rendered_low.ends_with("<|start|>assistant"));

    // Explicit `HarmonyReasoningEffort::High` maps to `Reasoning: high`.
    let rendered_high = tpl_default
        .clone()
        .with_reasoning_effort(HarmonyReasoningEffort::High)
        .render(&simple_msgs, true)?;
    assert!(rendered_high.contains("Reasoning: high\n\n"));

    // Developer instructions + TypeScript tools namespace + tool call/result + CoT drop on prior turns.
    let parsed_sample: WeatherArgs = serde_json::from_str(r#"{"city":"Paris","days":2}"#)?;
    assert_eq!(parsed_sample.city, "Paris");
    assert_eq!(parsed_sample.days, Some(2));
    let weather_tool = ToolSpec::from_schema::<WeatherArgs>("get_weather", "Get city weather.");
    let conv_msgs = vec![
        ChatMessage::system("Be concise."),
        ChatMessage::user("Hi"),
        ChatMessage::assistant_with_thinking("Hello!", "Hidden prior CoT must drop"),
        ChatMessage::user("Weather in Paris?"),
        ChatMessage::assistant_with_thinking("", "Need to call get_weather").with_tool_calls(vec![
            ToolCallSpec::new("get_weather", serde_json::from_str(r#"{"city":"Paris"}"#)?)
                .with_id("call_1"),
        ]),
        ChatMessage::tool(r#"{"temp_c":18}"#).with_tool_call_id("call_1"),
    ];
    let rendered_tools =
        tpl_default.render_with_tools(&conv_msgs, std::slice::from_ref(&weather_tool), true)?;
    assert!(rendered_tools.contains(
        "# Valid channels: analysis, commentary, final. Channel must be included for every message.\nCalls to these tools must go to the commentary channel: 'functions'.<|end|>"
    ));
    assert!(rendered_tools.contains("<|start|>developer<|message|># Instructions\n\nBe concise.\n\n# Tools\n\n## functions\n\nnamespace functions {\n\n// Get city weather.\ntype get_weather = (_: {\n"));
    assert!(rendered_tools.contains("} // namespace functions<|end|>"));
    assert!(
        !rendered_tools.contains("Hidden prior CoT must drop"),
        "Prior final assistant CoT must be dropped per official Harmony template: {rendered_tools}"
    );
    assert!(
        rendered_tools.contains("<|start|>assistant<|channel|>final<|message|>Hello!<|end|>"),
        "Prior assistant final turn mismatch: {rendered_tools}"
    );
    assert!(
        rendered_tools.contains(
            "<|start|>assistant<|channel|>analysis<|message|>Need to call get_weather<|end|>"
        ),
        "In-flight tool-call analysis must be retained before final answer: {rendered_tools}"
    );
    assert!(
        rendered_tools.contains(
            "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>"
        ),
        "Tool call format mismatch: {rendered_tools}"
    );
    assert!(
        rendered_tools.contains(
            "<|start|>functions.get_weather to=assistant<|channel|>commentary<|message|>{\"temp_c\":18}<|end|>"
        ),
        "Tool result format mismatch: {rendered_tools}"
    );
    assert!(rendered_tools.ends_with("<|start|>assistant"));

    // Verify `MdTmplChatTemplate` parity including `reasoning_effort` kwarg.
    let md_tpl = MdTmplChatTemplate::default_for_style(ChatTemplateStyle::Harmony)?;
    let md_rendered =
        md_tpl.render_with_options(&conv_msgs, &[weather_tool], ThinkingOption::On, true)?;
    assert_eq!(md_rendered, rendered_tools);

    let mut kwargs = HashMap::new();
    kwargs.insert(
        "reasoning_effort".to_owned(),
        serde_json::Value::String("high".to_owned()),
    );
    let md_high = md_tpl.render_with_options_and_kwargs(
        &simple_msgs,
        &[],
        ThinkingOption::On,
        true,
        &kwargs,
    )?;
    assert_eq!(md_high, rendered_high);
    assert!(md_tpl.compute_caps().supports_reasoning());
    Ok(())
}

#[test]
fn test_real_gpt_oss_gguf_tokenizer_control_tokens_stop_ids_and_template_autodetect() -> TestResult
{
    let gguf_path = real_gpt_oss_gguf_path();
    if !gguf_path.is_file() {
        return Ok(());
    }
    let model_dir = gguf_path.parent().ok_or("missing parent dir")?;

    // Auto-detection must resolve Harmony on BOTH standalone GGUF and model dir with config.json.
    let dir_tpl = ChatTemplate::for_model_dir(model_dir)?;
    assert_eq!(dir_tpl.style, ChatTemplateStyle::Harmony);
    let file_tpl = ChatTemplate::resolve(&CheckpointTemplateSource::from_model_dir(&gguf_path))?;
    assert_eq!(file_tpl.style, ChatTemplateStyle::Harmony);

    let tok = BpeTokenizer::from_gguf_file(&gguf_path)?;
    assert_eq!(tok.bos_token_id(), Some(ID_STARTOFTEXT));
    assert_eq!(tok.eos_token_id(), Some(ID_RETURN));

    // Every Harmony control token must encode to its single exact token ID (never split into BPE pieces).
    for &(token_str, expected_id) in HARMONY_CONTROL_TOKEN_IDS {
        let ids = tok.encode(token_str, true)?;
        assert_eq!(
            ids,
            vec![expected_id],
            "Control token {token_str} must encode as single ID [{expected_id}], got {ids:?}"
        );
        let decoded = tok.decode(&[expected_id], false)?;
        assert_eq!(decoded, token_str, "Decode mismatch for ID {expected_id}");
    }

    // Stop-token contract: <|return|>, <|endoftext|>, and <|call|> stop; <|end|> MUST NOT stop!
    assert!(tok.is_eos(ID_RETURN), "<|return|> (200002) must be EOS");
    assert!(
        tok.is_eos(ID_ENDOFTEXT),
        "<|endoftext|> (199999) must be EOS"
    );
    assert!(tok.is_eos(ID_CALL), "<|call|> (200012) must be EOS");
    assert!(
        !tok.is_eos(ID_END),
        "<|end|> (200007) closes analysis channel and must NOT be an EOS stop token"
    );

    // Rendering Harmony chat and encoding with `add_special = true` must NOT prepend <|startoftext|>.
    let prompt = dir_tpl.render(&[ChatMessage::user("What is 2+2?")], true)?;
    let encoded = tok.encode(&prompt, true)?;
    assert_eq!(
        encoded.first().copied(),
        Some(200_006),
        "Harmony prompt must open directly with <|start|> (200006), not <|startoftext|> (199998): {:?}",
        encoded.get(..8)
    );
    assert!(
        !encoded.contains(&ID_STARTOFTEXT),
        "Rendered Harmony prompt must not contain spurious <|startoftext|>"
    );
    let assistant_ids = tok.encode("assistant", false)?;
    assert_ne!(assistant_ids.len(), 0);
    let mut expected_tail = vec![200_006];
    expected_tail.extend_from_slice(&assistant_ids);
    let tail_start = encoded.len().saturating_sub(expected_tail.len());
    assert_eq!(
        encoded.get(tail_start..),
        Some(expected_tail.as_slice()),
        "Rendered Harmony prompt must end with <|start|> + assistant"
    );

    // `validate_turn_close_in_tokenizer` checks `<|return|>` cleanly.
    ChatTemplateStyle::Harmony.validate_turn_close_in_tokenizer(&tok)?;
    Ok(())
}
