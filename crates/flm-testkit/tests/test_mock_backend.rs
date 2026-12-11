// verification-level: V5
//! Comprehensive unit and integration tests for `MockBackend` in `flm-testkit`.
//!
//! Enforces TODO L14.0b and `docs/design/application_surface.md` §15.2: verifies deterministic token stream replay,
//! JSONL fixtures, prompt assertions, tool calling, TTFT, cancellation, and simulated errors.
#![cfg(feature = "serve")]
#![cfg(test)]

use std::time::Duration;

use flm_serve::InferenceBackend;
use flm_testkit::{
    DEFAULT_MODEL_NAME, EmitDirective, MOCK_DEFAULT_RESPONSE, MockBackend, MockDirective,
    MockScript, MockScriptBuilder, REASON_LENGTH, REASON_STOP, REASON_TOOL_CALLS, ScriptLoopMode,
    TAG_TOOL_CALL_END, TAG_TOOL_CALL_START,
};

#[test]
fn test_mock_backend_constants_and_directives() {
    assert_eq!(DEFAULT_MODEL_NAME, "flm-mock");
    let directive = MockDirective::Emit(EmitDirective::Text {
        text: "hello".to_owned(),
        token_id: Some(42),
    });
    let script = MockScript::from_directives(vec![directive]);
    assert_eq!(script.directives().len(), 1);

    let built = MockScriptBuilder::new().emit_text("test").build();
    assert_eq!(built.directives().len(), 1);
}

#[test]
fn test_default_mock_backend() {
    let backend = MockBackend::new("flm-default");
    assert_eq!(backend.model_name(), "flm-default");

    let tokens = backend.encode("one two three", false).expect("encode");
    assert_eq!(tokens.len(), 3);
    assert_eq!(tokens, vec![1, 2, 3]);

    let mut stream_tokens = Vec::new();
    let accumulated = backend
        .generate_stream("Hello test", None, None, None, false, &mut |text, id| {
            stream_tokens.push((text.to_owned(), id));
            Ok(true)
        })
        .expect("generate_stream");

    assert_eq!(accumulated, MOCK_DEFAULT_RESPONSE);
    assert_ne!(stream_tokens.len(), 0);
    assert_eq!(backend.invocation_count(), 1);
    assert_eq!(backend.last_finish_reason().as_deref(), Some(REASON_STOP));
    assert_eq!(backend.last_prompt().as_deref(), Some("Hello test"));
}

#[test]
fn test_mock_backend_with_canned_responses() {
    let responses = vec![
        "First turn answer".to_owned(),
        "Second turn response".to_owned(),
    ];
    let backend = MockBackend::with_responses("flm-multi", responses);

    // First invocation
    let mut chunks_1 = Vec::new();
    let resp_1 = backend
        .generate_stream("prompt 1", None, None, None, false, &mut |chunk, _id| {
            chunks_1.push(chunk.to_owned());
            Ok(true)
        })
        .expect("turn 1");
    assert_eq!(resp_1, "First turn answer");
    assert_eq!(chunks_1.join(""), "First turn answer");

    // Second invocation
    let mut chunks_2 = Vec::new();
    let resp_2 = backend
        .generate_stream("prompt 2", None, None, None, false, &mut |chunk, _id| {
            chunks_2.push(chunk.to_owned());
            Ok(true)
        })
        .expect("turn 2");
    assert_eq!(resp_2, "Second turn response");
    assert_eq!(chunks_2.join(""), "Second turn response");

    assert_eq!(backend.invocation_count(), 2);
}

#[test]
fn test_jsonl_script_replay_with_prompt_assertion() {
    let jsonl = r#"
{"expect_prompt_contains":"<tools>"}
{"emit":"reasoning","text":"Thinking about user request"}
{"emit":"text","text":"Hello "}
{"emit":"text","text":"world!"}
{"emit":"done","reason":"stop"}
"#;

    let backend = MockBackend::from_jsonl("flm-jsonl", jsonl).expect("parse jsonl");

    let mut emitted = Vec::new();
    let result = backend.generate_stream(
        "System prompt with <tools> available",
        None,
        None,
        None,
        false,
        &mut |text, id| {
            emitted.push((text.to_owned(), id));
            Ok(true)
        },
    );

    assert!(result.is_ok());
    let full_text = result.unwrap();
    assert_eq!(full_text, "Thinking about user requestHello world!");
    assert_eq!(emitted.len(), 3);
    assert_eq!(backend.last_finish_reason().as_deref(), Some(REASON_STOP));
}

#[test]
fn test_jsonl_prompt_containment_failure() {
    let jsonl = r#"
{"expect_prompt_contains":"<required_tag>"}
{"emit":"text","text":"Never reached"}
{"emit":"done","reason":"stop"}
"#;

    let backend = MockBackend::from_jsonl("flm-fail", jsonl).expect("parse jsonl");
    let res = backend.generate_stream(
        "A prompt without the required tag",
        None,
        None,
        None,
        false,
        &mut |_chunk, _id| Ok(true),
    );

    assert!(res.is_err());
    let err_msg = res.unwrap_err();
    assert!(err_msg.contains("missing expected substring"));
    assert!(err_msg.contains("<required_tag>"));
}

#[test]
fn test_jsonl_prompt_golden_check() {
    let jsonl = r#"
{"expect_prompt_golden":"Exact prompt line"}
{"emit":"text","text":"OK"}
{"emit":"done","reason":"stop"}
"#;

    let backend = MockBackend::from_jsonl("flm-golden", jsonl).expect("parse jsonl");

    // Fails on mismatch
    let bad_res = backend.generate_stream(
        "Different prompt line",
        None,
        None,
        None,
        false,
        &mut |_, _| Ok(true),
    );
    assert!(bad_res.is_err());

    // Succeeds on exact match (ignoring leading/trailing whitespace)
    backend.reset();
    let ok_res = backend.generate_stream(
        "  Exact prompt line  ",
        None,
        None,
        None,
        false,
        &mut |_, _| Ok(true),
    );
    assert!(ok_res.is_ok());
    assert_eq!(ok_res.unwrap(), "OK");
}

#[test]
fn test_tool_call_emission() {
    let jsonl = r#"
{"emit":"tool_call","name":"read_file","arguments":"{\"path\":\"README.md\"}"}
{"emit":"done","reason":"tool_calls"}
"#;

    let backend = MockBackend::from_jsonl("flm-tools", jsonl).expect("parse jsonl");

    let mut emitted = String::new();
    let res = backend
        .generate_stream(
            "Please read README",
            None,
            None,
            None,
            false,
            &mut |chunk, _| {
                emitted.push_str(chunk);
                Ok(true)
            },
        )
        .expect("stream");

    assert!(res.contains(TAG_TOOL_CALL_START));
    assert!(res.contains(TAG_TOOL_CALL_END));
    assert!(res.contains("read_file"));
    assert!(res.contains("README.md"));
    assert_eq!(emitted, res);
    assert_eq!(
        backend.last_finish_reason().as_deref(),
        Some(REASON_TOOL_CALLS)
    );
}

#[test]
fn test_cancellation_tracking() {
    let script = MockScript::builder()
        .emit_text("Chunk 1 ")
        .emit_text("Chunk 2 ")
        .emit_text("Chunk 3 ")
        .emit_done("stop")
        .build();

    let backend = MockBackend::from_script("flm-cancel", script);

    let mut count = 0;
    let res = backend.generate_stream("prompt", None, None, None, false, &mut |_chunk, _| {
        count += 1;
        // Stop after 2 tokens
        Ok(count < 2)
    });

    assert!(res.is_ok());
    assert_eq!(backend.cancellation_count(), 1);
    assert!(backend.was_cancelled());
    assert_eq!(res.unwrap(), "Chunk 1 Chunk 2 ");
}

#[test]
fn test_virtual_ttft_and_inter_token_delay() {
    let script = MockScript::builder()
        .delay_ms(15)
        .emit_text("TokenA")
        .emit_text("TokenB")
        .emit_done("stop")
        .build();

    let backend = MockBackend::from_script("flm-timing", script)
        .with_ttft(Duration::from_millis(50))
        .with_inter_token_delay(Duration::from_millis(10));

    let res = backend.generate_stream("prompt", None, None, None, false, &mut |_, _| Ok(true));
    assert!(res.is_ok());

    // Total simulated delay: TTFT (50) + script delay (15) + 2 tokens * 10 ms = 85 ms
    assert_eq!(backend.simulated_delay_ms(), 85);
}

#[test]
fn test_simulated_errors() {
    // 1. Script directive Fail
    let script_fail = MockScript::builder()
        .emit_text("Starting...")
        .emit_fail("Out of memory on device")
        .build();
    let backend_1 = MockBackend::from_script("flm-err1", script_fail);
    let err_1 = backend_1
        .generate_stream("prompt", None, None, None, false, &mut |_, _| Ok(true))
        .unwrap_err();
    assert_eq!(err_1, "Out of memory on device");

    // 2. Global simulated error
    let backend_2 = MockBackend::new("flm-err2").with_simulated_error("Hardware bus fault");
    let err_2 = backend_2
        .generate_stream("prompt", None, None, None, false, &mut |_, _| Ok(true))
        .unwrap_err();
    assert_eq!(err_2, "Hardware bus fault");

    // 3. Fail after N tokens
    let script_tokens = MockScript::builder()
        .emit_text("tok1 ")
        .emit_text("tok2 ")
        .emit_text("tok3 ")
        .emit_done("stop")
        .build();
    let backend_3 = MockBackend::from_script("flm-err3", script_tokens).with_fail_after_tokens(2);
    let err_3 = backend_3
        .generate_stream("prompt", None, None, None, false, &mut |_, _| Ok(true))
        .unwrap_err();
    assert!(err_3.contains("reached failure threshold of 2 tokens"));
}

#[test]
fn test_max_tokens_clamping() {
    let script = MockScript::builder()
        .emit_text("one ")
        .emit_text("two ")
        .emit_text("three ")
        .emit_text("four ")
        .emit_done("stop")
        .build();

    let backend = MockBackend::from_script("flm-clamp", script);
    let res = backend
        .generate_stream("prompt", None, Some(2), None, false, &mut |_, _| Ok(true))
        .expect("stream");

    assert_eq!(res, "one two ");
    assert_eq!(backend.last_finish_reason().as_deref(), Some(REASON_LENGTH));
}

#[test]
fn test_loop_mode_exhaust() {
    let script = MockScript::builder().emit_text("Single turn").build();
    let backend =
        MockBackend::from_script("flm-once", script).with_loop_mode(ScriptLoopMode::Exhaust);

    // First call succeeds
    let res1 = backend.generate_stream("p1", None, None, None, false, &mut |_, _| Ok(true));
    assert!(res1.is_ok());

    // Second call exhausts script
    let res2 = backend.generate_stream("p2", None, None, None, false, &mut |_, _| Ok(true));
    assert!(res2.is_err());
    assert!(res2.unwrap_err().contains("script exhausted"));
}

#[test]
fn test_mock_backend_decode() {
    let backend = MockBackend::new("flm-default");
    let decoded = backend.decode(&[0, 1, 2, 3, 4, 5, 99]).expect("decode");
    assert_eq!(
        decoded,
        "<pad> Hello world from llama.cpp test mock_token_99"
    );
}
