// verification-level: V5
//! Gate R integration tests for `flm-web` reasoning toggle plumbing, multi-family prompt rendering,
//! and `ReasoningGovernor` + `WebStreamTokenParser` forced-close integration.
#![cfg(test)]
#![cfg(not(target_arch = "wasm32"))]

use std::{collections::BTreeMap, sync::Arc};

use flm_agent::{ContentPart, Message, MessageId, MessageMeta, ParserDialect, Role, TokenEvent};
use flm_engine::{
    DecodeStream, ForceCloseReason, GovernorAction, ReasoningGovernor, SUPPRESS_EOS_LOGIT,
    forced_close_text_for_marker, resolve_reasoning_budget, suppress_eos_logits,
    think_pair_opened_by_prompt_tail,
};
use flm_web::{
    OpfsConfigStore, WorkerHost, WorkerRequest, WorkerRpcDispatch, all_browser_agent_tool_specs,
    backend::{WebStreamTokenParser, prompt_ends_with_open_thought_tag},
    browser_tool_config_alias, is_browser_tool_enabled, parse_worker_rpc_request,
    prompt_media::collect_prompt_text_for_model_with_tools_and_thinking,
};

const MODEL_GEMMA4: &str = "gemma4";
const MODEL_QWEN3_5: &str = "qwen3_5";
const MODEL_QWEN3: &str = "qwen3";
const MODEL_BAILING_MOE: &str = "bailing_moe";

const GEMMA4_THINK_DIRECTIVE: &str = "<|think|>";
const GEMMA4_MODEL_TURN_SUFFIX: &str = "<|turn>model\n";
const GEMMA4_CHANNEL_OPEN_PREFIX: &str = "<|channel>";
const GEMMA4_CHANNEL_THOUGHT_SUFFIX: &str = "thought\n";
const GEMMA4_CHANNEL_CLOSE: &str = "<channel|>";
const THINK_OPEN_NL: &str = "<think>\n";
const THINK_EMPTY_BLOCK: &str = "<think>\n\n</think>";
const THINK_CLOSE_TAG: &str = "</think>";
const CHATML_ASSISTANT_HEADER: &str = "<|im_start|>assistant\n";

fn user_message(id: &str, text: &str) -> Message {
    Message {
        id: MessageId::new(id),
        role: Role::User,
        content: vec![ContentPart::Text(text.to_owned())],
        meta: MessageMeta::default(),
    }
}

struct ParsedStreamSplit {
    reasoning: String,
    content: String,
}

fn collect_reasoning_and_content(events: &[TokenEvent]) -> ParsedStreamSplit {
    let mut reasoning = String::new();
    let mut content = String::new();
    for ev in events {
        match ev {
            TokenEvent::Reasoning(text) => reasoning.push_str(text),
            TokenEvent::Content(text) => content.push_str(text),
            _ => {}
        }
    }
    ParsedStreamSplit { reasoning, content }
}

#[test]
fn test_worker_request_generate_thinking_and_budget_serde_and_rpc_roundtrip() {
    let deep_req = WorkerRequest::Generate {
        request_id: 101,
        messages: vec![user_message("m1", "Solve 17 * 23")],
        temperature: 0.6,
        top_p: 0.95,
        top_k: Some(40),
        max_tokens: Some(1024),
        seed: Some(42),
        session_id: Some("sess-deep".to_owned()),
        enable_thinking: Some(true),
        reasoning_budget: Some(256),
        client_handles_tool_calls: false,
    };
    let deep_json = serde_json::to_string(&deep_req).expect("serialize deep generate request");
    assert!(deep_json.contains("\"enable_thinking\":true"));
    assert!(deep_json.contains("\"reasoning_budget\":256"));
    let decoded_deep: WorkerRequest =
        serde_json::from_str(&deep_json).expect("deserialize deep generate request");
    assert_eq!(decoded_deep, deep_req);
    let rpc_deep = parse_worker_rpc_request(&deep_json)
        .expect("parse deep generate request via RPC")
        .into_dispatch();
    assert_eq!(rpc_deep, WorkerRpcDispatch::Worker(deep_req.clone()));
    let debug_deep = format!("{deep_req:?}");
    assert!(debug_deep.contains("enable_thinking: Some(true)"));
    assert!(debug_deep.contains("reasoning_budget: Some(256)"));

    let fast_req = WorkerRequest::Generate {
        request_id: 102,
        messages: vec![user_message("m2", "Capital of France?")],
        temperature: 0.0,
        top_p: 1.0,
        top_k: None,
        max_tokens: Some(128),
        seed: None,
        session_id: None,
        enable_thinking: Some(false),
        reasoning_budget: None,
        client_handles_tool_calls: false,
    };
    let fast_json = serde_json::to_string(&fast_req).expect("serialize fast generate request");
    assert!(fast_json.contains("\"enable_thinking\":false"));
    assert!(!fast_json.contains("reasoning_budget"));
    let decoded_fast: WorkerRequest =
        serde_json::from_str(&fast_json).expect("deserialize fast generate request");
    assert_eq!(decoded_fast, fast_req);

    let auto_req = WorkerRequest::Generate {
        request_id: 103,
        messages: vec![user_message("m3", "Hello")],
        temperature: 0.7,
        top_p: 0.9,
        top_k: None,
        max_tokens: Some(256),
        seed: None,
        session_id: None,
        enable_thinking: None,
        reasoning_budget: None,
        client_handles_tool_calls: false,
    };
    let auto_json = serde_json::to_string(&auto_req).expect("serialize auto generate request");
    assert!(!auto_json.contains("enable_thinking"));
    assert!(!auto_json.contains("reasoning_budget"));

    let legacy_json = r#"{"type":"generate","request_id":104,"messages":[],"temperature":0.5,"top_p":0.9,"max_tokens":64}"#;
    let legacy_req: WorkerRequest =
        serde_json::from_str(legacy_json).expect("deserialize legacy generate JSON");
    assert!(matches!(
        legacy_req,
        WorkerRequest::Generate {
            request_id: 104,
            enable_thinking: None,
            reasoning_budget: None,
            client_handles_tool_calls: false,
            ..
        }
    ));
    let legacy_rpc = parse_worker_rpc_request(legacy_json)
        .expect("parse legacy generate JSON via RPC")
        .into_dispatch();
    assert_eq!(legacy_rpc, WorkerRpcDispatch::Worker(legacy_req));
}

#[test]
fn test_prompt_media_thinking_modes_across_model_families() {
    let messages = vec![user_message("u1", "What is the capital of France?")];

    // Gemma 4: opt-in <|think|> directive in system turn, never prefills open thought tag.
    let gemma_on = collect_prompt_text_for_model_with_tools_and_thinking(
        &messages,
        Some(MODEL_GEMMA4),
        &[],
        Some(true),
    )
    .expect("gemma4 thinking on");
    assert!(
        gemma_on.contains(GEMMA4_THINK_DIRECTIVE),
        "gemma4 enable_thinking=Some(true) must inject <|think|>: {gemma_on}"
    );
    assert!(gemma_on.ends_with(GEMMA4_MODEL_TURN_SUFFIX));
    assert!(!prompt_ends_with_open_thought_tag(&gemma_on));
    assert_eq!(think_pair_opened_by_prompt_tail(&gemma_on), None);

    for mode in [Some(false), None] {
        let gemma_off = collect_prompt_text_for_model_with_tools_and_thinking(
            &messages,
            Some(MODEL_GEMMA4),
            &[],
            mode,
        )
        .expect("gemma4 thinking off/auto");
        assert!(
            !gemma_off.contains(GEMMA4_THINK_DIRECTIVE),
            "gemma4 mode={mode:?} must omit <|think|>: {gemma_off}"
        );
        assert!(gemma_off.ends_with(GEMMA4_MODEL_TURN_SUFFIX));
        assert!(!prompt_ends_with_open_thought_tag(&gemma_off));
    }

    // Qwen 3.5: opens <think>\n on Some(true); closes <think>\n\n</think> on Some(false) and None.
    let qwen35_on = collect_prompt_text_for_model_with_tools_and_thinking(
        &messages,
        Some(MODEL_QWEN3_5),
        &[],
        Some(true),
    )
    .expect("qwen3_5 thinking on");
    assert!(
        qwen35_on.ends_with(THINK_OPEN_NL),
        "qwen3_5 enable_thinking=Some(true) must open <think>: {qwen35_on}"
    );
    assert!(prompt_ends_with_open_thought_tag(&qwen35_on));
    assert!(think_pair_opened_by_prompt_tail(&qwen35_on).is_some());

    for mode in [Some(false), None] {
        let qwen35_off = collect_prompt_text_for_model_with_tools_and_thinking(
            &messages,
            Some(MODEL_QWEN3_5),
            &[],
            mode,
        )
        .expect("qwen3_5 thinking off/auto");
        assert!(
            qwen35_off.contains(THINK_EMPTY_BLOCK),
            "qwen3_5 mode={mode:?} must emit empty closed think block: {qwen35_off}"
        );
        assert!(!prompt_ends_with_open_thought_tag(&qwen35_off));
        assert_eq!(think_pair_opened_by_prompt_tail(&qwen35_off), None);
    }

    // Qwen 3 (ChatML): explicit Some(true) opens <think>, Some(false) closes empty think, None keeps bare ChatML.
    let chatml_qwen3_on = collect_prompt_text_for_model_with_tools_and_thinking(
        &messages,
        Some(MODEL_QWEN3),
        &[],
        Some(true),
    )
    .expect("qwen3 thinking on");
    assert!(chatml_qwen3_on.ends_with(THINK_OPEN_NL));
    assert!(prompt_ends_with_open_thought_tag(&chatml_qwen3_on));

    let qwen3_off = collect_prompt_text_for_model_with_tools_and_thinking(
        &messages,
        Some(MODEL_QWEN3),
        &[],
        Some(false),
    )
    .expect("qwen3 thinking off");
    assert!(qwen3_off.contains(THINK_EMPTY_BLOCK));
    assert!(!prompt_ends_with_open_thought_tag(&qwen3_off));

    let qwen3_auto = collect_prompt_text_for_model_with_tools_and_thinking(
        &messages,
        Some(MODEL_QWEN3),
        &[],
        None,
    )
    .expect("qwen3 thinking auto");
    assert!(qwen3_auto.ends_with(CHATML_ASSISTANT_HEADER));
    assert!(!prompt_ends_with_open_thought_tag(&qwen3_auto));

    // Bailing MoE: opens <think> on Some(true); fast closed <think>\n\n</think> on Some(false) and None.
    let bailing_on = collect_prompt_text_for_model_with_tools_and_thinking(
        &messages,
        Some(MODEL_BAILING_MOE),
        &[],
        Some(true),
    )
    .expect("bailing_moe thinking on");
    assert!(bailing_on.trim_end().ends_with(flm_agent::TAG_THINK_START));
    assert!(prompt_ends_with_open_thought_tag(&bailing_on));

    for mode in [Some(false), None] {
        let bailing_off = collect_prompt_text_for_model_with_tools_and_thinking(
            &messages,
            Some(MODEL_BAILING_MOE),
            &[],
            mode,
        )
        .expect("bailing_moe thinking off/auto");
        assert!(bailing_off.contains(flm_tokenizer::chat_template::markers::THINK_EMPTY));
        assert!(!prompt_ends_with_open_thought_tag(&bailing_off));
    }

    // Open-thought detector handles both XML and Gemma 4 channel/thought tags.
    assert!(prompt_ends_with_open_thought_tag(
        "<|turn>model\n<|channel>thought\n"
    ));
    assert!(prompt_ends_with_open_thought_tag(
        "<|turn>model\n<|thought>\n"
    ));
    assert!(!prompt_ends_with_open_thought_tag(GEMMA4_MODEL_TURN_SUFFIX));
}

#[test]
fn test_reasoning_governor_gemma4_and_standard_think_force_close_with_stream_parser() {
    // 1. Gemma 4: <|channel>thought opened at token 0 -> budget force-close emits \n<channel|>\n.
    let effective_budget = resolve_reasoning_budget(Some(2), 1_000_000_000, 64);
    assert_eq!(effective_budget, 2);

    let mut gemma_gov = ReasoningGovernor::awaiting_open(effective_budget);
    let mut gemma_parser =
        WebStreamTokenParser::with_dialect_and_initial_thinking(ParserDialect::Gemma4, false);
    let mut gemma_events = Vec::new();

    assert_eq!(
        gemma_gov.observe(10, GEMMA4_CHANNEL_OPEN_PREFIX),
        GovernorAction::Continue
    );
    gemma_events.extend(gemma_parser.push_token(GEMMA4_CHANNEL_OPEN_PREFIX, Some(10)));

    assert_eq!(
        gemma_gov.observe(11, GEMMA4_CHANNEL_THOUGHT_SUFFIX),
        GovernorAction::Continue
    );
    assert!(gemma_gov.is_reasoning());
    gemma_events.extend(gemma_parser.push_token(GEMMA4_CHANNEL_THOUGHT_SUFFIX, Some(11)));

    assert_eq!(
        gemma_gov.observe(12, "Step 1: analyze input.\n"),
        GovernorAction::Continue
    );
    gemma_events.extend(gemma_parser.push_token("Step 1: analyze input.\n", Some(12)));

    let close_action = gemma_gov.observe(13, "Step 2: verify constraints.\n");
    assert_eq!(
        close_action,
        GovernorAction::ForceClose {
            reason: ForceCloseReason::Budget,
            close_marker: GEMMA4_CHANNEL_CLOSE,
        }
    );
    gemma_events.extend(gemma_parser.push_token("Step 2: verify constraints.\n", Some(13)));
    assert!(gemma_gov.awaits_answer_content());

    // Post-think EOS suppression holds until visible answer text arrives.
    let mut logits = [1.0_f32, 9.5, 2.0];
    suppress_eos_logits(&mut logits, &[1]);
    assert_eq!(logits[1].to_bits(), SUPPRESS_EOS_LOGIT.to_bits());

    let gemma_forced_close = forced_close_text_for_marker(GEMMA4_CHANNEL_CLOSE);
    assert_eq!(gemma_forced_close, "\n<channel|>\n");
    gemma_events.extend(gemma_parser.push_token(&gemma_forced_close, Some(900)));

    assert_eq!(
        gemma_gov.observe(14, "Final answer: 42."),
        GovernorAction::Continue
    );
    assert!(!gemma_gov.awaits_answer_content());
    gemma_events.extend(gemma_parser.push_token("Final answer: 42.", Some(14)));
    gemma_events.extend(gemma_parser.finish());

    let gemma_split = collect_reasoning_and_content(&gemma_events);
    let gemma_reasoning = gemma_split.reasoning;
    let gemma_content = gemma_split.content;
    assert!(
        gemma_reasoning.contains("Step 1: analyze input.")
            && gemma_reasoning.contains("Step 2: verify constraints."),
        "gemma reasoning={gemma_reasoning:?}"
    );
    assert!(
        !gemma_reasoning.contains("Final answer: 42."),
        "gemma reasoning must not absorb content: {gemma_reasoning:?}"
    );
    assert!(
        gemma_content.contains("Final answer: 42."),
        "gemma content must contain non-empty final answer: {gemma_content:?}"
    );
    assert!(
        !gemma_content.contains(GEMMA4_CHANNEL_CLOSE)
            && !gemma_content.contains(GEMMA4_CHANNEL_OPEN_PREFIX),
        "gemma content must not leak channel delimiters: {gemma_content:?}"
    );

    // 2. Standard <think> (Qwen3.5 / Bailing / Strata): prompt opens <think>\n -> DecodeStream
    //    force-closes with \n</think>\n\n and separates reasoning from final answer.
    let messages = vec![user_message("u2", "Capital of France?")];
    let qwen_prompt = collect_prompt_text_for_model_with_tools_and_thinking(
        &messages,
        Some(MODEL_QWEN3_5),
        &[],
        Some(true),
    )
    .expect("qwen3_5 prompt");
    let opened_pair =
        think_pair_opened_by_prompt_tail(&qwen_prompt).expect("qwen3_5 prompt opens think pair");
    let mut decode_stream = DecodeStream::with_governor(ReasoningGovernor::inside_think(
        opened_pair,
        effective_budget,
    ));
    let mut qwen_parser = WebStreamTokenParser::with_dialect_and_initial_thinking(
        ParserDialect::Qwen3Coder,
        prompt_ends_with_open_thought_tag(&qwen_prompt),
    );
    let mut qwen_events = Vec::new();
    let mut encoded_forced_close = String::new();

    assert_eq!(
        decode_stream.observe_and_queue_close(20, "Checking European capitals.\n", |_| None),
        None
    );
    qwen_events.extend(qwen_parser.push_token("Checking European capitals.\n", Some(20)));

    let forced_reason =
        decode_stream.observe_and_queue_close(21, "France maps to Paris.\n", |close_text| {
            close_text.clone_into(&mut encoded_forced_close);
            Some(vec![999])
        });
    assert_eq!(forced_reason, Some(ForceCloseReason::Budget));
    assert_eq!(encoded_forced_close, "\n</think>\n\n");
    qwen_events.extend(qwen_parser.push_token("France maps to Paris.\n", Some(21)));

    assert_eq!(decode_stream.next_forced_token(), Some(999));
    assert_eq!(decode_stream.next_forced_token(), None);
    qwen_events.extend(qwen_parser.push_token(&encoded_forced_close, Some(999)));
    assert!(decode_stream.needs_post_think_eos_suppression());

    assert_eq!(
        decode_stream.observe(22, "Paris."),
        GovernorAction::Continue
    );
    assert!(!decode_stream.needs_post_think_eos_suppression());
    qwen_events.extend(qwen_parser.push_token("Paris.", Some(22)));
    qwen_events.extend(qwen_parser.finish());

    let qwen_split = collect_reasoning_and_content(&qwen_events);
    let qwen_reasoning = qwen_split.reasoning;
    let qwen_content = qwen_split.content;
    assert!(
        qwen_reasoning.contains("Checking European capitals.")
            && qwen_reasoning.contains("France maps to Paris."),
        "qwen reasoning={qwen_reasoning:?}"
    );
    assert_eq!(qwen_content.trim(), "Paris.");
    assert!(!qwen_content.contains(THINK_CLOSE_TAG));
}

#[test]
fn test_browser_tool_disable_alias_mapping_and_schema_descriptions() {
    for (browser_tool, config_alias) in [
        ("run_script", "python"),
        ("read_file", "file_read"),
        ("write_file", "file_write"),
        ("grep", "search_files"),
    ] {
        assert_eq!(browser_tool_config_alias(browser_tool), Some(config_alias));
        assert_eq!(browser_tool_config_alias(config_alias), Some(browser_tool));

        let mut disabled_by_alias = BTreeMap::new();
        disabled_by_alias.insert(config_alias.to_owned(), false);
        assert!(
            !is_browser_tool_enabled(browser_tool, &disabled_by_alias),
            "disabling config key '{config_alias}' must disable browser tool '{browser_tool}'"
        );

        let mut disabled_by_browser = BTreeMap::new();
        disabled_by_browser.insert(browser_tool.to_owned(), false);
        assert!(
            !is_browser_tool_enabled(config_alias, &disabled_by_browser),
            "disabling browser tool '{browser_tool}' must disable config alias '{config_alias}'"
        );
    }

    let specs = all_browser_agent_tool_specs();
    let edit_spec = specs
        .iter()
        .find(|s| s.name.as_str() == "edit_file")
        .expect("edit_file spec");
    assert!(
        edit_spec.description.contains("old_str") && edit_spec.description.contains("new_str"),
        "edit_file description must match canonical schema fields old_str/new_str: {}",
        edit_spec.description
    );
    let grep_spec = specs
        .iter()
        .find(|s| s.name.as_str() == "grep")
        .expect("grep spec");
    assert!(
        grep_spec.description.contains("query"),
        "grep description must match canonical schema field query: {}",
        grep_spec.description
    );
}

#[test]
fn test_session_pinned_sorted_browser_tools_stay_stable_across_turns_and_invalidate_on_config() {
    let _mock_lock = flm_web::lock_mock_test();
    let store = OpfsConfigStore::new_mock_at_path(
        "config/test_session_pinned_tools.toml",
        Some("schema_version = 1\n"),
    )
    .expect("create mock OpfsConfigStore");
    let cfg_engine = Arc::new(
        flm_config::HotReloadConfigEngine::new(flm_config::ConfigLoader::with_store(Arc::new(
            store,
        )))
        .expect("build HotReloadConfigEngine"),
    );
    let host = WorkerHost::new().with_config_engine(Arc::clone(&cfg_engine));

    let turn1 = vec![user_message(
        "u1",
        "Please write_file /workspace/app.py, run_script python, and grep for TODO",
    )];
    let tools_turn1 = host.resolve_tools_for_session("conv-pin-1", &turn1);
    let names_turn1: Vec<&str> = tools_turn1.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names_turn1, vec!["grep", "run_script", "write_file"]);

    // Turn 2 shifts query wording toward a completely different tool (`wikipedia` / `read_file`),
    // yet the session-pinned alphabetically sorted list stays byte-identical to preserve Zone-0 KV prefix.
    let turn2 = vec![
        turn1[0].clone(),
        Message {
            id: MessageId::new("a1"),
            role: Role::Assistant,
            content: vec![ContentPart::Text("Done.".to_owned())],
            meta: MessageMeta::default(),
        },
        user_message(
            "u2",
            "Now search wikipedia and read_file /workspace/out.txt",
        ),
    ];
    let tools_turn2 = host.resolve_tools_for_session("conv-pin-1", &turn2);
    let names_turn2: Vec<&str> = tools_turn2.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names_turn2, names_turn1);

    // Different session stays isolated and selects its own sorted tools.
    let other_session = host.resolve_tools_for_session(
        "conv-pin-2",
        &[user_message("u_other", "Check wikipedia for Rust")],
    );
    assert_eq!(
        other_session
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>(),
        vec!["wikipedia"]
    );

    // Disabling `python` via `[tools.enabled_tools]` invalidates the pinned list and removes `run_script`.
    let snap = cfg_engine
        .apply_patches(&[flm_config::ConfigPatch::ToolEnabled {
            tool: "python".to_owned(),
            enabled: false,
        }])
        .expect("disable python in config");
    assert_eq!(snap.config.tools.enabled_tools.get("python"), Some(&false));
    let tools_after_disable = host.resolve_tools_for_session("conv-pin-1", &turn1);
    let names_after_disable: Vec<&str> = tools_after_disable
        .iter()
        .map(|s| s.name.as_str())
        .collect();
    assert!(
        !names_after_disable.contains(&"run_script"),
        "disabling python must evict run_script after config invalidation: {names_after_disable:?}"
    );
    assert!(
        names_after_disable
            .windows(2)
            .all(|pair| pair[0] <= pair[1]),
        "resolved session tools must remain alphabetically sorted: {names_after_disable:?}"
    );
}
