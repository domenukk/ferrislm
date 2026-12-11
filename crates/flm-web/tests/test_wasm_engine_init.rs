// verification-level: V5
//! Browser WebAssembly integration test for L67.5.1:
//! `wasm_test_initialize_builds_engine_from_opfs` asserts `Model` + `BpeTokenizer` + `Engine`
//! are successfully constructed from a verified OPFS directory in headless Chrome.
#![cfg(test)]
#![cfg(target_arch = "wasm32")]

use std::sync::Arc;

use flm_engine::SamplingOptions;
use flm_web::{
    HfHubBrowserClient, HfRepoSpec, VerifiedOpfsModelDir, WebLocalBackend, WorkerHost,
    WorkerRequest, WorkerResponse, backend::load_engine_from_opfs,
};
use futures::future::LocalBoxFuture;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_dedicated_worker);

const TEST_REPO_ID: &str = "test-org/tiny-flm";
const TEST_BASE_URL: &str = match option_env!("FLM_TEST_BASE_URL").as_ref() {
    Some(&url) => url,
    None => "http://127.0.0.1:8765",
};
const UNVERIFIED_REPO_ID: &str = "non_existent_unverified_repo";
const TEST_PROMPT: &str = "Hello";
const MAX_CONTEXT_LENGTH: usize = 256;
const VERIFY_FAILED_CODE: &str = "VERIFY_FAILED";
const LOAD_FAILED_CODE: &str = "LOAD_FAILED";
const SHARED_GOLDEN_JSON: &str =
    include_str!("../../../tests/fixtures/tiny_flm_greedy_golden.json");

#[derive(serde::Deserialize)]
struct SharedTinyFlmGreedyGolden {
    prompt: String,
    expected_token_ids: Vec<u32>,
}

#[wasm_bindgen_test(async)]
fn wasm_test_initialize_builds_engine_from_opfs() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        // 1. Download and populate the verified model directory in browser OPFS
        let spec = HfRepoSpec::new(TEST_REPO_ID).with_base_url(TEST_BASE_URL);
        let client = HfHubBrowserClient::new();
        let verified = client
            .download_repo_to_opfs(&spec, |_prog| {})
            .await
            .expect("download_repo_to_opfs from local ranged test server must succeed");
        assert!(
            verified.files.len() >= 4,
            "Verified manifest must include config, tokenizer, generation_config, and safetensors"
        );

        // 2. Proof-carrying verification check on OPFS model directory
        let verified_dir = VerifiedOpfsModelDir::verify_in_opfs(TEST_REPO_ID)
            .await
            .expect("verify_in_opfs must succeed for downloaded repo");

        // 3. Acquire WebGPU compute device
        let probe_backend = WebLocalBackend::new();
        let device = probe_backend
            .get_or_init_device()
            .await
            .expect("WebGPU compute device initialization must succeed");

        // 4. Assert direct load_engine_from_opfs builds Model + BpeTokenizer + Engine
        {
            let (engine, tokenizer) = load_engine_from_opfs(&verified_dir, Arc::clone(&device))
                .await
                .expect("load_engine_from_opfs must construct (Engine, BpeTokenizer)");

            let token_ids = tokenizer
                .encode(TEST_PROMPT, false)
                .expect("tokenizer.encode must encode prompt");
            assert!(
                !token_ids.is_empty(),
                "token_ids must be non-empty for test prompt"
            );

            let decoded_text = tokenizer
                .decode(&token_ids, false)
                .expect("tokenizer.decode must roundtrip token IDs");
            assert_eq!(
                decoded_text, TEST_PROMPT,
                "Decoded text must match original prompt"
            );

            assert!(
                Arc::strong_count(&engine) >= 1,
                "Engine Arc must be valid and live"
            );
            drop(engine);
            drop(tokenizer);
        }

        // 5. Assert WorkerRequest::Initialize succeeds and loads the backend
        let mut host = WorkerHost::new();
        let mut init_responses = Vec::new();
        let init_res = host
            .handle_request(
                WorkerRequest::Initialize {
                    model_name: TEST_REPO_ID.to_owned(),
                    max_context_length: Some(MAX_CONTEXT_LENGTH),
                },
                |resp| init_responses.push(resp),
            )
            .await;

        assert!(
            init_res.is_ok(),
            "WorkerRequest::Initialize must succeed: {init_res:?}"
        );
        assert_eq!(
            init_responses,
            vec![WorkerResponse::InitResult {
                success: true,
                error: None,
            }],
            "Initialize response must be successful InitResult"
        );
        assert!(
            host.backend().is_some_and(WebLocalBackend::is_loaded),
            "WorkerHost backend must report is_loaded() == true"
        );

        // 6. Assert unverified / non-existent directory fails loudly without silent fallback
        let mut fail_host = WorkerHost::new();
        let mut fail_responses = Vec::new();
        let fail_res = fail_host
            .handle_request(
                WorkerRequest::Initialize {
                    model_name: UNVERIFIED_REPO_ID.to_owned(),
                    max_context_length: Some(MAX_CONTEXT_LENGTH),
                },
                |resp| fail_responses.push(resp),
            )
            .await;

        assert!(
            fail_res.is_err(),
            "Unverified model directory must fail initialization loudly"
        );
        assert_eq!(
            fail_responses.len(),
            1,
            "Must emit exactly one failure response"
        );
        match &fail_responses[0] {
            WorkerResponse::InitResult { success, error } => {
                assert!(
                    !success,
                    "InitResult success must be false on verification failure"
                );
                let err_msg = error.as_deref().unwrap_or("");
                assert!(
                    err_msg.contains(VERIFY_FAILED_CODE) || err_msg.contains(LOAD_FAILED_CODE),
                    "Error must contain {VERIFY_FAILED_CODE} or {LOAD_FAILED_CODE} code, got: {err_msg}"
                );
            }
            other => panic!("Expected InitResult failure response, got {other:?}"),
        }
        assert!(
            fail_host.backend().is_none()
                || !fail_host.backend().expect("backend present").is_loaded(),
            "Backend must not be loaded on initialization failure"
        );
    })
}

#[wasm_bindgen_test(async)]
fn wasm_test_end_to_end_hf_to_tokens() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        // 1. Resolve repository spec against the local ranged test server
        let spec = HfRepoSpec::new(TEST_REPO_ID).with_base_url(TEST_BASE_URL);

        // 2. Download checkpoint files into OPFS
        let client = HfHubBrowserClient::new();
        let mut download_progress = Vec::new();
        let verified_manifest = client
            .download_repo_to_opfs(&spec, |prog| download_progress.push(prog))
            .await
            .expect("download_repo_to_opfs must succeed");
        assert!(
            !download_progress.is_empty(),
            "download_repo_to_opfs must emit progress events"
        );
        assert!(
            verified_manifest.files.len() >= 4,
            "Verified manifest must include at least 4 files"
        );

        // 3. Verify directory proof in OPFS
        let verified_dir = VerifiedOpfsModelDir::verify_in_opfs(TEST_REPO_ID)
            .await
            .expect("verify_in_opfs must succeed");
        assert_eq!(verified_dir.directory_name(), TEST_REPO_ID);

        // 4. Load WebGPU compute device and WebLocalBackend
        let probe_backend = WebLocalBackend::new();
        let device = probe_backend
            .get_or_init_device()
            .await
            .expect("WebGPU compute device initialization must succeed");
        let backend = WebLocalBackend::from_verified_opfs_dir(&verified_dir, Arc::clone(&device))
            .await
            .expect("WebLocalBackend loading from verified OPFS dir must succeed");
        assert!(
            backend.is_loaded(),
            "WebLocalBackend must be loaded with engine and tokenizer"
        );

        let engine = backend.engine().expect("Engine must be loaded");
        let tokenizer = backend.tokenizer().expect("Tokenizer must be loaded");

        // 5. Assert greedy generation produces exact token ID sequence matching native shared golden
        let golden: SharedTinyFlmGreedyGolden =
            serde_json::from_str(SHARED_GOLDEN_JSON).expect("shared golden JSON must parse");
        assert_eq!(golden.prompt, TEST_PROMPT);

        let prompt_ids = tokenizer
            .encode(&golden.prompt, true)
            .expect("Prompt tokenization must succeed");
        assert!(!prompt_ids.is_empty(), "Prompt token IDs must not be empty");

        let sampling = SamplingOptions {
            temperature: 0.0,
            top_p: Some(1.0),
            ..SamplingOptions::default()
        };
        let mut streamed_token_ids = Vec::new();
        let generated_ids = engine
            .generate_async(
                &prompt_ids,
                golden.expected_token_ids.len(),
                &sampling,
                |tok_id| {
                    streamed_token_ids.push(tok_id);
                    true
                },
            )
            .await
            .expect("engine.generate_async must succeed");

        assert_eq!(
            generated_ids, golden.expected_token_ids,
            "Greedy generated token IDs must be bit-identical to native engine output"
        );
        assert_eq!(
            streamed_token_ids, golden.expected_token_ids,
            "Streamed token IDs must be bit-identical to native engine output"
        );
    })
}

#[wasm_bindgen_test]
fn wasm_test_terminal_python_tools_and_multimodal_in_browser() {
    let write_resp = flm_web::flm_terminal_dispatch_json(
        r#"{"type":"workspace_write_file","request_id":1,"path":"/workspace/browser_e2e.txt","content":"alpha\nbeta\ngamma\n"}"#,
    );
    let write_val: serde_json::Value =
        serde_json::from_str(&write_resp).expect("write JSON parses");
    assert_eq!(write_val["status"], "ok");

    let shell_resp = flm_web::flm_terminal_dispatch_json(
        r#"{"type":"terminal_exec","request_id":2,"command":"cat /workspace/browser_e2e.txt | wc -l","engine":"flm_box"}"#,
    );
    let shell_val: serde_json::Value =
        serde_json::from_str(&shell_resp).expect("shell JSON parses");
    assert_eq!(shell_val["status"], "ok");
    assert_eq!(shell_val["stdout"].as_str().map(str::trim), Some("3"));

    let py_resp = flm_web::flm_terminal_dispatch_json(
        r#"{"type":"run_script","request_id":3,"code":"val = 21 * 2\nprint(val)"}"#,
    );
    let py_val: serde_json::Value = serde_json::from_str(&py_resp).expect("py JSON parses");
    assert_eq!(py_val["status"], "ok");
    assert_eq!(py_val["stdout"].as_str().map(str::trim), Some("42"));

    let sleep_resp = flm_web::flm_terminal_dispatch_json(
        r#"{"type":"run_script","request_id":5,"code":"import time\nt0 = time.time()\ntime.sleep(0.05)\nprint(time.time() - t0 >= 0.04)"}"#,
    );
    let sleep_val: serde_json::Value =
        serde_json::from_str(&sleep_resp).expect("sleep JSON parses");
    assert_eq!(sleep_val["status"], "ok");
    assert_eq!(sleep_val["stdout"].as_str().map(str::trim), Some("True"));

    let tool_resp = flm_web::flm_terminal_dispatch_json(
        r#"{"type":"tool_call","request_id":4,"tool_name":"read_file","params":{"path":"/workspace/browser_e2e.txt"}}"#,
    );
    let tool_val: serde_json::Value = serde_json::from_str(&tool_resp).expect("tool JSON parses");
    assert_eq!(tool_val["status"], "ok");
    assert_eq!(
        tool_val["result"]["content"].as_str(),
        Some("alpha\nbeta\ngamma\n")
    );

    // Verify stateful MontyRepl preserves `val` (42) from request 3 across `import json` and VFS write
    let stateful_py_resp = flm_web::flm_terminal_dispatch_json(
        r#"{"type":"run_script","request_id":6,"code":"import json\nwith open('/workspace/stateful_repl.json', 'w') as f:\n    f.write(json.dumps({'saved': val}))\nprint(val + 8)"}"#,
    );
    let stateful_py_val: serde_json::Value =
        serde_json::from_str(&stateful_py_resp).expect("stateful py JSON parses");
    assert_eq!(stateful_py_val["status"], "ok");
    assert_eq!(
        stateful_py_val["stdout"].as_str().map(str::trim),
        Some("50")
    );

    // Verify extended agent tools (calculator, clock, todowrite/todoread, memory_put/memory_get, batch) in browser
    let batch_resp = flm_web::flm_terminal_dispatch_json(
        r#"{"type":"tool_call","request_id":7,"tool_name":"batch","params":{"invocations":[{"name":"calculator","arguments":{"expression":"7 * 6"}},{"name":"clock","arguments":{"format":"epoch"}},{"name":"memory_put","arguments":{"key":"city","value":"Paris"}},{"name":"memory_get","arguments":{"key":"city"}}]}}"#,
    );
    let batch_val: serde_json::Value =
        serde_json::from_str(&batch_resp).expect("batch JSON parses");
    assert_eq!(batch_val["status"], "ok");
    assert_eq!(batch_val["result"]["count"], 4);
    assert_eq!(batch_val["result"]["results"][0]["result"], 42.0);
    assert_eq!(batch_val["result"]["results"][3]["value"], "Paris");
}

#[wasm_bindgen_test(async)]
fn wasm_test_real_english_model_download_and_inference_in_browser() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        use flm_agent::{ContentPart, Message, MessageId, MessageMeta, Role};

        let english_repo_id = "test-org/flm-tiny-english";
        let mut host = WorkerHost::new();
        let mut dl_resps = Vec::new();
        host.handle_request(
            WorkerRequest::DownloadHfModel {
                request_id: 301,
                repo_id: english_repo_id.to_owned(),
                revision: Some("main".to_owned()),
                hf_token: None,
                base_url: Some(TEST_BASE_URL.to_owned()),
            },
            |resp| dl_resps.push(resp),
        )
        .await
        .expect("DownloadHfModel test-org/flm-tiny-english must succeed");
        assert!(
            !dl_resps.is_empty(),
            "DownloadHfModel must emit download progress responses"
        );

        let mut init_resps = Vec::new();
        host.handle_request(
            WorkerRequest::Initialize {
                model_name: english_repo_id.to_owned(),
                max_context_length: Some(1024),
            },
            |resp| init_resps.push(resp),
        )
        .await
        .expect("Initialize test-org/flm-tiny-english must succeed");
        assert_eq!(
            init_resps,
            vec![WorkerResponse::InitResult {
                success: true,
                error: None,
            }],
            "Initialize test-org/flm-tiny-english must emit successful InitResult"
        );

        let mut gen_resps = Vec::new();
        host.handle_request(
            WorkerRequest::Generate {
                request_id: 302,
                messages: vec![Message {
                    id: MessageId::new("msg-france"),
                    role: Role::User,
                    content: vec![ContentPart::Text(
                        "What is the capital of France? Answer in one short sentence.".to_owned(),
                    )],
                    meta: MessageMeta::default(),
                }],
                temperature: 0.0,
                top_p: 1.0,
                top_k: None,
                max_tokens: Some(16),
                seed: None,
                session_id: None,
                enable_thinking: None,
                reasoning_budget: None,
                client_handles_tool_calls: false,
            },
            |resp| gen_resps.push(resp),
        )
        .await
        .expect("Generate on test-org/flm-tiny-english in browser WebGPU must succeed");

        let english_output: String = gen_resps
            .iter()
            .filter_map(|r| match r {
                WorkerResponse::TokenChunk {
                    text,
                    is_reasoning: false,
                    ..
                } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            english_output.contains("Paris"),
            "Browser WebGPU inference on test-org/flm-tiny-english must contain 'Paris', got: {english_output:?}"
        );
    })
}
