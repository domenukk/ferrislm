// verification-level: V6
//! End-to-end verification that the full `llama.cpp` / `OpenAI` / `Ollama` sampler chain
//! parameters reach `flm_common::sampling::SamplingParams` and `flm_common::sampling::LogitSamplerPipeline`
//! across all five HTTP completion and chat surfaces (`L140.C.4`).
//!
//! Surfaces tested:
//! 1. `POST /completion` (`llama.cpp` completion)
//! 2. `POST /v1/completions` (`OpenAI` legacy completion)
//! 3. `POST /v1/chat/completions` (`OpenAI` chat completion)
//! 4. `POST /api/generate` (`Ollama` completion)
//! 5. `POST /api/chat` (`Ollama` chat)
#![cfg(test)]
#![forbid(unsafe_code)]

mod l140_sampler_harness;

use axum::{Router, http::StatusCode};
use flm_common::{
    GenerationConfig,
    sampling::{
        DryConfig, MirostatV2Config, SamplerStage, SamplingOptions, SamplingParams, XtcConfig,
    },
};
use flm_serve::{RuntimeBackend, names};
use l140_sampler_harness::{
    TEST_MAX_TOKENS, TEST_MODEL, TEST_PROMPT, TEST_SEED, build_test_app,
    call_all_five_non_stream_surfaces, merge_json_objects, post_json,
};
use serde_json::{Value, json};

#[tokio::test]
async fn test_l140_sampler_fields_fixed_seed_parity_across_all_surfaces() {
    let (router, backend) = build_test_app();

    // Baseline (greedy, no extended samplers): picks [16, 17, 16, 17, 16, 17]
    let baseline_params = SamplingOptions::from_generation_config(
        &GenerationConfig::default(),
        Some(TEST_SEED),
        true,
    )
    .to_sampling_params();
    let baseline_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &baseline_params)
        .expect("baseline engine run must succeed");
    assert_eq!(baseline_run.tokens.len(), TEST_MAX_TOKENS);

    let dry_params =
        verify_dry_sampler_parity(&router, &backend, &baseline_params, &baseline_run.tokens).await;
    verify_filter_and_mirostat_sampler_parity(&router, &backend).await;
    verify_chain_repeat_and_n_probs_parity(
        &router,
        &backend,
        &baseline_params,
        &baseline_run.text,
        &baseline_run.tokens,
        &dry_params,
    )
    .await;
}

async fn verify_dry_sampler_parity(
    router: &Router,
    backend: &RuntimeBackend,
    baseline_params: &SamplingParams,
    baseline_tokens: &[u32],
) -> SamplingParams {
    // Case 1: DRY sampler (`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`)
    // Gate R: Dropping `dry_multiplier` in the conversion leaves `dry_config: None`, which produces
    // `baseline_run.tokens` ([16, 17, 16, 17, 16, 17]) instead of penalizing the repeating
    // [16, 17] tail and selecting token 18 on step 0.
    let mut dry_params = baseline_params.clone();
    dry_params.dry_config = Some(DryConfig {
        multiplier: 5.0,
        base: 2.0,
        allowed_length: 2,
        penalty_last_n: 64,
        seq_breakers: Vec::new(),
    });
    let dry_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &dry_params)
        .expect("dry engine run must succeed");
    assert_ne!(
        dry_run.tokens, baseline_tokens,
        "Gate R precondition: DRY multiplier must change sampled tokens relative to baseline"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "dry_multiplier": 5.0,
            "dry_base": 2.0,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 64
        }),
        &dry_params,
        &dry_run.text,
        &dry_run.tokens,
        "dry_multiplier_active",
    )
    .await;

    // Case 2: `dry_allowed_length` sensitivity (allowed_length = 10 prevents length-2 match from firing)
    let mut dry_high_allowed = dry_params.clone();
    dry_high_allowed
        .dry_config
        .as_mut()
        .expect("dry present")
        .allowed_length = 10;
    let dry_high_allowed_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &dry_high_allowed)
        .expect("dry_allowed_length engine run must succeed");
    assert_ne!(
        dry_high_allowed_run.tokens, dry_run.tokens,
        "dry_allowed_length=10 must diverge from dry_allowed_length=2"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "dry_multiplier": 5.0,
            "dry_base": 2.0,
            "dry_allowed_length": 10,
            "dry_penalty_last_n": 64
        }),
        &dry_high_allowed,
        &dry_high_allowed_run.text,
        &dry_high_allowed_run.tokens,
        "dry_allowed_length_10",
    )
    .await;

    // Case 3: `dry_penalty_last_n` sensitivity (penalty_last_n = 2 restricts window to 2 tokens)
    let mut dry_short_window = dry_params.clone();
    dry_short_window
        .dry_config
        .as_mut()
        .expect("dry present")
        .penalty_last_n = 2;
    let dry_short_window_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &dry_short_window)
        .expect("dry_penalty_last_n engine run must succeed");
    assert_ne!(
        dry_short_window_run.tokens, dry_run.tokens,
        "dry_penalty_last_n=2 must diverge from dry_penalty_last_n=64"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "dry_multiplier": 5.0,
            "dry_base": 2.0,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 2
        }),
        &dry_short_window,
        &dry_short_window_run.text,
        &dry_short_window_run.tokens,
        "dry_penalty_last_n_2",
    )
    .await;

    // Case 4: `dry_base` sensitivity (multiplier = 0.08, allowed_length = 2: base = 1.1 vs base = 5.0)
    let mut dry_high_base = baseline_params.clone();
    dry_high_base.dry_config = Some(DryConfig {
        multiplier: 0.08,
        base: 5.0,
        allowed_length: 2,
        penalty_last_n: 0,
        seq_breakers: Vec::new(),
    });
    let mut dry_low_base = dry_high_base.clone();
    dry_low_base.dry_config.as_mut().expect("dry present").base = 1.1;
    let dry_high_base_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &dry_high_base)
        .expect("dry_high_base run");
    let dry_low_base_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &dry_low_base)
        .expect("dry_low_base run");
    assert_ne!(
        dry_high_base_run.tokens, dry_low_base_run.tokens,
        "dry_base=5.0 must diverge from dry_base=1.1"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "dry_multiplier": 0.08,
            "dry_base": 5.0,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": -1
        }),
        &dry_high_base,
        &dry_high_base_run.text,
        &dry_high_base_run.tokens,
        "dry_base_5",
    )
    .await;

    // Case 5: `dry_sequence_breakers` (breaking on "\n" -> [16, 17, 18, 19] neutralizes the [16, 17] DRY match)
    let mut dry_with_breakers = dry_params.clone();
    dry_with_breakers
        .dry_config
        .as_mut()
        .expect("dry present")
        .seq_breakers = vec![16, 17, 18, 19];
    let dry_breakers_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &dry_with_breakers)
        .expect("dry_sequence_breakers run");
    assert_ne!(
        dry_breakers_run.tokens, dry_run.tokens,
        "dry_sequence_breakers must diverge from un-broken DRY run"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "dry_multiplier": 5.0,
            "dry_base": 2.0,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 64,
            "dry_sequence_breakers": ["\n"]
        }),
        &dry_with_breakers,
        &dry_breakers_run.text,
        &dry_breakers_run.tokens,
        "dry_sequence_breakers",
    )
    .await;

    dry_params
}

async fn verify_filter_and_mirostat_sampler_parity(router: &Router, backend: &RuntimeBackend) {
    // Case 6: `min_p` filtering (`min_p: 0.78` filters out secondary tail tokens vs `min_p: 0.0`)
    let mut min_p_off = SamplingOptions::from_generation_config(
        &GenerationConfig {
            temperature: 1.5,
            top_p: 1.0,
            top_k: 0,
            ..GenerationConfig::default()
        },
        Some(7),
        false,
    )
    .to_sampling_params();
    min_p_off.min_p = None;
    let mut min_p_on = min_p_off.clone();
    min_p_on.min_p = Some(0.78);
    let min_p_off_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &min_p_off)
        .expect("min_p_off run");
    let min_p_on_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &min_p_on)
        .expect("min_p_on run");
    assert_ne!(
        min_p_on_run.tokens, min_p_off_run.tokens,
        "min_p=0.78 must diverge from min_p=None"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 1.5,
            "top_k": 0,
            "top_p": 1.0,
            "min_p": 0.78,
            "seed": 7
        }),
        &min_p_on,
        &min_p_on_run.text,
        &min_p_on_run.tokens,
        "min_p_0_78",
    )
    .await;

    // Case 7: `typical_p` locally typical sampling
    let mut typical_on = min_p_off.clone();
    typical_on.seed = Some(19);
    typical_on.typical_p = Some(0.20);
    let mut typical_off = typical_on.clone();
    typical_off.typical_p = None;
    let typical_on_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &typical_on)
        .expect("typical_on run");
    let typical_off_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &typical_off)
        .expect("typical_off run");
    assert_ne!(
        typical_on_run.tokens, typical_off_run.tokens,
        "typical_p=0.20 must diverge from typical_p=None"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 1.5,
            "top_k": 0,
            "top_p": 1.0,
            "typical_p": 0.20,
            "seed": 19
        }),
        &typical_on,
        &typical_on_run.text,
        &typical_on_run.tokens,
        "typical_p_0_20",
    )
    .await;

    // Case 8: `top_n_sigma` filtering
    let mut sigma_on = min_p_off.clone();
    sigma_on.seed = Some(7);
    sigma_on.top_n_sigma = Some(0.10);
    let sigma_on_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &sigma_on)
        .expect("sigma_on run");
    assert_ne!(
        sigma_on_run.tokens, min_p_off_run.tokens,
        "top_n_sigma=0.10 must diverge from unconstrained sampling"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 1.5,
            "top_k": 0,
            "top_p": 1.0,
            "top_n_sigma": 0.10,
            "seed": 7
        }),
        &sigma_on,
        &sigma_on_run.text,
        &sigma_on_run.tokens,
        "top_n_sigma_0_10",
    )
    .await;

    // Case 9: `xtc_probability` & `xtc_threshold`
    let mut xtc_off = SamplingOptions::from_generation_config(
        &GenerationConfig {
            temperature: 0.05,
            top_p: 1.0,
            top_k: 4,
            ..GenerationConfig::default()
        },
        Some(TEST_SEED),
        false,
    )
    .to_sampling_params();
    xtc_off.xtc_config = None;
    let mut xtc_params = xtc_off.clone();
    xtc_params.xtc_config = Some(XtcConfig {
        probability: 1.0,
        threshold: 0.10,
    });
    let xtc_off_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &xtc_off)
        .expect("xtc_off run");
    let xtc_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &xtc_params)
        .expect("xtc run");
    assert_ne!(
        xtc_run.tokens, xtc_off_run.tokens,
        "xtc(prob=1.0, threshold=0.10) must remove top candidates and diverge from xtc=None"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.05,
            "top_k": 4,
            "top_p": 1.0,
            "seed": TEST_SEED,
            "xtc_probability": 1.0,
            "xtc_threshold": 0.10
        }),
        &xtc_params,
        &xtc_run.text,
        &xtc_run.tokens,
        "xtc_active",
    )
    .await;

    // Case 10: `mirostat`, `mirostat_tau`, `mirostat_eta`
    let mut mirostat_params = SamplingOptions::from_generation_config(
        &GenerationConfig {
            temperature: 1.5,
            top_p: 1.0,
            top_k: 0,
            ..GenerationConfig::default()
        },
        Some(7),
        false,
    )
    .to_sampling_params();
    mirostat_params.mirostat_v2 = Some(MirostatV2Config { tau: 0.3, eta: 0.5 });
    let mut mirostat_alt = mirostat_params.clone();
    mirostat_alt.mirostat_v2 = Some(MirostatV2Config { tau: 9.0, eta: 0.1 });
    let mirostat_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &mirostat_params)
        .expect("mirostat run");
    let mirostat_alt_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &mirostat_alt)
        .expect("mirostat alt run");
    assert_ne!(
        mirostat_run.tokens, mirostat_alt_run.tokens,
        "mirostat_tau/eta changes must alter Mirostat v2 trajectory"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 1.5,
            "top_k": 0,
            "top_p": 1.0,
            "seed": 7,
            "mirostat": 2,
            "mirostat_tau": 0.3,
            "mirostat_eta": 0.5
        }),
        &mirostat_params,
        &mirostat_run.text,
        &mirostat_run.tokens,
        "mirostat_v2",
    )
    .await;
}

async fn verify_chain_repeat_and_n_probs_parity(
    router: &Router,
    backend: &RuntimeBackend,
    baseline_params: &SamplingParams,
    baseline_text: &str,
    baseline_tokens: &[u32],
    dry_params: &SamplingParams,
) {
    // Case 11: `samplers` custom stage sequence (omitting "dry" from `samplers` bypasses DRY even when dry_multiplier=5.0)
    let mut custom_chain_params = dry_params.clone();
    custom_chain_params.sampler_chain = vec![
        SamplerStage::TopK,
        SamplerStage::TempExt,
        SamplerStage::Dist,
    ];
    let custom_chain_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &custom_chain_params)
        .expect("custom samplers chain run");
    assert_eq!(
        custom_chain_run.tokens, baseline_tokens,
        "Omitting 'dry' from custom `samplers` sequence must bypass the DRY stage"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "dry_multiplier": 5.0,
            "dry_base": 2.0,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 64,
            "samplers": ["top_k", "temperature", "dist"]
        }),
        &custom_chain_params,
        &custom_chain_run.text,
        &custom_chain_run.tokens,
        "custom_samplers_chain",
    )
    .await;

    // Case 12: `repeat_penalty` & `repeat_last_n`
    let mut repeat_params = baseline_params.clone();
    repeat_params.repetition_penalty = Some(5.0);
    let repeat_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &repeat_params)
        .expect("repeat_penalty run");
    assert_ne!(
        repeat_run.tokens, baseline_tokens,
        "repeat_penalty=5.0, repeat_last_n=64 must penalize seed history tokens and diverge from baseline"
    );
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "repeat_penalty": 5.0,
            "repeat_last_n": 64
        }),
        &repeat_params,
        &repeat_run.text,
        &repeat_run.tokens,
        "repeat_penalty_and_last_n",
    )
    .await;

    // Also verify `repeat_last_n: 0` disables repetition penalty and restores baseline tokens
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.0,
            "seed": TEST_SEED,
            "repeat_penalty": 5.0,
            "repeat_last_n": 0
        }),
        baseline_params,
        baseline_text,
        baseline_tokens,
        "repeat_last_n_0_disables_penalty",
    )
    .await;

    // Case 13: `n_probs` top-K probability inspection
    let mut n_probs_params = SamplingOptions::from_generation_config(
        &GenerationConfig {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 6,
            ..GenerationConfig::default()
        },
        Some(TEST_SEED),
        false,
    )
    .to_sampling_params();
    n_probs_params.logprobs = true;
    n_probs_params.top_logprobs = Some(4);
    let n_probs_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &n_probs_params)
        .expect("n_probs run");
    assert_eq!(n_probs_run.outputs.len(), TEST_MAX_TOKENS);
    for step_out in &n_probs_run.outputs {
        assert!(step_out.logprob.is_some());
        assert_eq!(step_out.top_logprobs.len(), 4);
    }
    call_all_five_non_stream_surfaces(
        router,
        backend,
        &json!({
            "temperature": 0.8,
            "top_k": 6,
            "top_p": 0.95,
            "n_probs": 4,
            "seed": TEST_SEED
        }),
        &n_probs_params,
        &n_probs_run.text,
        &n_probs_run.tokens,
        "n_probs_4",
    )
    .await;
    assert_eq!(
        backend.last_sample_outputs(),
        n_probs_run.outputs,
        "RuntimeBackend::last_sample_outputs must match direct engine SampleOutput::top_logprobs"
    );
}

#[tokio::test]
async fn test_l140_streaming_surfaces_thread_full_sampler_chain() {
    let (router, backend) = build_test_app();

    let mut expected_params = SamplingOptions::from_generation_config(
        &GenerationConfig::default(),
        Some(TEST_SEED),
        true,
    )
    .to_sampling_params();
    expected_params.min_p = Some(0.05);
    expected_params.logprobs = true;
    expected_params.top_logprobs = Some(3);
    expected_params.dry_config = Some(DryConfig {
        multiplier: 5.0,
        base: 2.0,
        allowed_length: 2,
        penalty_last_n: 64,
        seq_breakers: Vec::new(),
    });
    let expected_run = backend
        .run_engine_with_sampling_params(TEST_PROMPT, TEST_MAX_TOKENS, &expected_params)
        .expect("expected engine run");

    let stream_fields = json!({
        "temperature": 0.0,
        "top_k": 50,
        "top_p": 0.9,
        "seed": TEST_SEED,
        "min_p": 0.05,
        "n_probs": 3,
        "dry_multiplier": 5.0,
        "dry_base": 2.0,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": 64,
        "stream": true
    });

    // 1. Streaming /completion (SSE)
    let (status, body) = post_json(
        &router,
        names::PATH_COMPLETION,
        merge_json_objects(
            json!({ "prompt": TEST_PROMPT, "n_predict": TEST_MAX_TOKENS }),
            &stream_fields,
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "streaming /completion failed: {body}"
    );
    let mut llama_stream_text = String::new();
    for line in body.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
            && let Ok(val) = serde_json::from_str::<Value>(data)
            && let Some(piece) = val["content"].as_str()
        {
            llama_stream_text.push_str(piece);
        }
    }
    assert_eq!(llama_stream_text, expected_run.text);

    // 2. Streaming /v1/completions (SSE)
    let (status, body) = post_json(
        &router,
        names::PATH_V1_COMPLETIONS,
        merge_json_objects(
            json!({ "model": TEST_MODEL, "prompt": TEST_PROMPT, "max_tokens": TEST_MAX_TOKENS }),
            &stream_fields,
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "streaming /v1/completions failed: {body}"
    );
    let mut oai_comp_stream_text = String::new();
    for line in body.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
            && let Ok(val) = serde_json::from_str::<Value>(data)
            && let Some(piece) = val["choices"][0]["text"].as_str()
        {
            oai_comp_stream_text.push_str(piece);
        }
    }
    assert_eq!(oai_comp_stream_text, expected_run.text);

    // 3. Streaming /v1/chat/completions (SSE)
    let (status, body) = post_json(
        &router,
        names::PATH_V1_CHAT_COMPLETIONS,
        merge_json_objects(
            json!({
                "model": TEST_MODEL,
                "messages": [{"role": "user", "content": TEST_PROMPT}],
                "max_tokens": TEST_MAX_TOKENS
            }),
            &stream_fields,
        ),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "streaming /v1/chat/completions failed: {body}"
    );
    let mut oai_chat_stream_text = String::new();
    for line in body.lines() {
        if let Some(data) = line.strip_prefix("data: ")
            && data != "[DONE]"
            && let Ok(val) = serde_json::from_str::<Value>(data)
            && let Some(piece) = val["choices"][0]["delta"]["content"].as_str()
        {
            oai_chat_stream_text.push_str(piece);
        }
    }
    assert_eq!(oai_chat_stream_text, expected_run.text);

    // 4. Streaming /api/generate (NDJSON)
    let ollama_opts = merge_json_objects(
        json!({ "num_predict": TEST_MAX_TOKENS }),
        &json!({
            "temperature": 0.0,
            "top_k": 50,
            "top_p": 0.9,
            "seed": TEST_SEED,
            "min_p": 0.05,
            "n_probs": 3,
            "dry_multiplier": 5.0,
            "dry_base": 2.0,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 64
        }),
    );
    let (status, body) = post_json(
        &router,
        names::PATH_API_GENERATE,
        json!({
            "model": TEST_MODEL,
            "prompt": TEST_PROMPT,
            "stream": true,
            "options": ollama_opts
        }),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "streaming /api/generate failed: {body}"
    );
    let mut ollama_gen_stream_text = String::new();
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        let val: Value = serde_json::from_str(line).expect("valid NDJSON line");
        if let Some(piece) = val["response"].as_str() {
            ollama_gen_stream_text.push_str(piece);
        }
    }
    assert_eq!(ollama_gen_stream_text, expected_run.text);

    // 5. Streaming /api/chat (NDJSON)
    let (status, body) = post_json(
        &router,
        names::PATH_API_CHAT,
        json!({
            "model": TEST_MODEL,
            "messages": [{"role": "user", "content": TEST_PROMPT}],
            "stream": true,
            "options": ollama_opts
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "streaming /api/chat failed: {body}");
    let mut ollama_chat_stream_text = String::new();
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        let val: Value = serde_json::from_str(line).expect("valid NDJSON line");
        if let Some(piece) = val["message"]["content"].as_str() {
            ollama_chat_stream_text.push_str(piece);
        }
    }
    assert_eq!(ollama_chat_stream_text, expected_run.text);
}

#[tokio::test]
async fn test_l140_out_of_range_sampler_fields_return_400_naming_field() {
    let (router, _backend) = build_test_app();

    let invalid_cases: Vec<(&str, Value)> = vec![
        ("min_p", json!({ "min_p": 1.5 })),
        ("min_p", json!({ "min_p": -0.1 })),
        ("typical_p", json!({ "typical_p": 0.0 })),
        ("typical_p", json!({ "typical_p": 1.5 })),
        ("top_n_sigma", json!({ "top_n_sigma": 0.0 })),
        ("top_n_sigma", json!({ "top_n_sigma": -2.0 })),
        ("dry_multiplier", json!({ "dry_multiplier": -0.5 })),
        ("dry_base", json!({ "dry_base": 0.5 })),
        ("dry_allowed_length", json!({ "dry_allowed_length": 0 })),
        ("dry_penalty_last_n", json!({ "dry_penalty_last_n": -2 })),
        (
            "dry_sequence_breakers",
            json!({ "dry_sequence_breakers": [""] }),
        ),
        ("xtc_probability", json!({ "xtc_probability": 1.2 })),
        ("xtc_probability", json!({ "xtc_probability": -0.1 })),
        ("xtc_threshold", json!({ "xtc_threshold": 0.0 })),
        ("xtc_threshold", json!({ "xtc_threshold": 0.75 })),
        ("mirostat", json!({ "mirostat": 1 })),
        ("mirostat", json!({ "mirostat": 3 })),
        ("mirostat_tau", json!({ "mirostat_tau": 0.0 })),
        ("mirostat_eta", json!({ "mirostat_eta": 0.0 })),
        ("samplers", json!({ "samplers": [] })),
        ("samplers", json!({ "samplers": ["nonexistent_sampler"] })),
        ("n_probs", json!({ "n_probs": 2048 })),
        ("repeat_penalty", json!({ "repeat_penalty": 0.0 })),
        ("repeat_penalty", json!({ "repeat_penalty": -1.0 })),
        ("repeat_last_n", json!({ "repeat_last_n": -2 })),
    ];

    for (field_name, invalid_patch) in invalid_cases {
        let user_msgs = json!([{"role": "user", "content": TEST_PROMPT}]);
        let targets = [
            (
                names::PATH_COMPLETION,
                merge_json_objects(
                    json!({ "prompt": TEST_PROMPT, "n_predict": 4 }),
                    &invalid_patch,
                ),
            ),
            (
                names::PATH_V1_COMPLETIONS,
                merge_json_objects(
                    json!({ "model": TEST_MODEL, "prompt": TEST_PROMPT, "max_tokens": 4 }),
                    &invalid_patch,
                ),
            ),
            (
                names::PATH_V1_CHAT_COMPLETIONS,
                merge_json_objects(
                    json!({ "model": TEST_MODEL, "messages": user_msgs, "max_tokens": 4 }),
                    &invalid_patch,
                ),
            ),
            (
                names::PATH_API_GENERATE,
                json!({ "model": TEST_MODEL, "prompt": TEST_PROMPT, "stream": false, "options": invalid_patch }),
            ),
            (
                names::PATH_API_CHAT,
                json!({ "model": TEST_MODEL, "messages": user_msgs, "stream": false, "options": invalid_patch }),
            ),
        ];
        for (path, payload) in targets {
            let (status, body) = post_json(&router, path, payload).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "{path} should reject invalid {field_name}: {invalid_patch}"
            );
            assert!(
                body.contains(field_name),
                "{path} 400 body must name '{field_name}', got: {body}"
            );
        }
    }
}
