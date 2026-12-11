// verification-level: V5
//! Integration tests for `L137.E.1`: unified `SamplingParams`, full 15-stage `llama.cpp`
//! `SamplerStage` chain (`logit_bias -> penalties -> dry -> top_n_sigma -> top_k -> typical ->
//! top_p -> min_p -> xtc -> temp/temp_ext -> adaptive_p -> mirostat_v2 -> grammar_lazy_patterns
//! -> infill -> dist`), GPU epilogue helpers, and `top_logprobs <= 20` on `DeviceTokenState`.
#![cfg(test)]
#![forbid(unsafe_code)]

use flm_common::{
    SamplerConfig, TokenId,
    sampling::{
        AdaptivePConfig, DryConfig, LogitSamplerPipeline, MAX_TOP_LOGPROBS, MirostatV2Config,
        SamplerStage, SamplingOptions as CoreSamplingOptions, SamplingParams as CoreSamplingParams,
        TempExtConfig, XtcConfig, compute_dry_penalties, compute_logprobs,
    },
};
use flm_engine::sampling::{
    SamplingOptions as EngineSamplingOptions, SamplingParams as EngineSamplingParams,
    SamplingWorkspace, sample_token_with_output,
};
use flm_ops::kernels::sampling::{
    DeviceTokenState, compute_top_logprobs_cpu, compute_top_n_sigma_threshold, pack_token_f32_pairs,
};

#[test]
fn test_sampler_chain_default_order() {
    let expected = [
        SamplerStage::LogitBias,
        SamplerStage::Penalties,
        SamplerStage::Dry,
        SamplerStage::TopNSigma,
        SamplerStage::TopK,
        SamplerStage::Typical,
        SamplerStage::TopP,
        SamplerStage::MinP,
        SamplerStage::Xtc,
        SamplerStage::TempExt,
        SamplerStage::AdaptiveP,
        SamplerStage::MirostatV2,
        SamplerStage::GrammarLazy,
        SamplerStage::Infill,
        SamplerStage::Dist,
    ];
    assert_eq!(SamplerStage::DEFAULT_CHAIN, expected);

    let core_default = CoreSamplingParams::default();
    assert_eq!(core_default.effective_chain(), &expected);

    let engine_default = EngineSamplingParams::default();
    assert_eq!(engine_default.to_core_params().effective_chain(), &expected);

    // Execute full chain through SamplingWorkspace::sample_token_with_output
    let mut ws = SamplingWorkspace::new(16);
    let mut logits = vec![
        0.1_f32, 0.5, 1.2, 2.4, 3.8, 0.2, -0.5, 0.9, 1.1, 0.4, 0.3, 0.7, 1.5, 0.8, 0.6, 2.1,
    ];
    let history = [1_u32, 2, 3, 1, 2];
    let params = EngineSamplingParams {
        temperature: 0.8,
        top_k: Some(8),
        top_p: Some(0.95),
        min_p: Some(0.02),
        repetition_penalty: Some(1.1),
        frequency_penalty: Some(0.05),
        presence_penalty: Some(0.05),
        seed: Some(1337),
        greedy: false,
        logit_bias: vec![(TokenId::new(4), 1.5)],
        dry_config: Some(DryConfig {
            multiplier: 0.8,
            base: 1.75,
            allowed_length: 2,
            penalty_last_n: 16,
            seq_breakers: Vec::new(),
        }),
        xtc_config: Some(XtcConfig {
            probability: 0.5,
            threshold: 0.2,
        }),
        top_n_sigma: Some(2.5),
        typical_p: Some(0.95),
        temp_ext: Some(TempExtConfig {
            delta: 0.1,
            exponent: 1.0,
        }),
        adaptive_p: Some(AdaptivePConfig {
            target: 0.5,
            decay: 0.9,
        }),
        mirostat_v2: Some(MirostatV2Config { tau: 5.0, eta: 0.1 }),
        grammar_lazy_patterns: Vec::new(),
        infill_eog_tokens: vec![4],
        logprobs: true,
        top_logprobs: Some(5),
        sampler_chain: Vec::new(),
        schema_constraint: None,
        logits_processor: None,
    };

    let out = ws
        .sample_token_with_output(&mut logits, &history, &params)
        .expect("sample_token_with_output should succeed");
    assert!(out.token_id.get() < 16);
    let lp = out.logprob.expect("logprob must be present");
    assert!(lp.is_finite());
    assert_eq!(out.top_logprobs.len(), 5);

    // Verify stage ordering in executed_stages matches DEFAULT_CHAIN subsequence
    let mut prev_pos = 0usize;
    for stage in &out.executed_stages {
        let pos = expected
            .iter()
            .position(|s| s == stage)
            .expect("stage must be in DEFAULT_CHAIN");
        assert!(
            pos >= prev_pos,
            "executed stage {stage:?} at {pos} out of order after {prev_pos}"
        );
        prev_pos = pos;
    }
}

#[test]
fn test_dry_penalises_repeated_sequence() {
    // History: [10, 20, 30, 40, 10, 20, 30]
    // Current tail is [10, 20, 30] of length 3; earlier occurrence at [0..3] is followed by token 40.
    // With allowed_length = 2, match length 3 >= 2 penalises token 40 by:
    // multiplier * base^(3 - 2) = 1.5 * 2.0^1 = 3.0.
    let history = [10_u32, 20, 30, 40, 10, 20, 30];
    let dry = DryConfig {
        multiplier: 1.5,
        base: 2.0,
        allowed_length: 2,
        penalty_last_n: 64,
        seq_breakers: vec![99],
    };

    let penalties = compute_dry_penalties(&history, &dry);
    assert_eq!(penalties.len(), 1);
    let first_pen = penalties.first().copied().expect("one dry penalty");
    assert_eq!(first_pen.0, TokenId::new(40));
    assert!(
        (first_pen.1 - 3.0_f32).abs() < 1e-5,
        "expected DRY penalty 3.0, got {}",
        first_pen.1
    );

    // Verify DRY flips greedy selection away from the repeated continuation token 40
    let mut logits = vec![0.0_f32; 64];
    if let Some(slot40) = logits.get_mut(40) {
        *slot40 = 5.0;
    }
    if let Some(slot41) = logits.get_mut(41) {
        *slot41 = 3.5;
    }

    let mut params = EngineSamplingParams::greedy();
    params.dry_config = Some(dry.clone());
    let out = sample_token_with_output(&mut logits, &history, &params)
        .expect("DRY-penalised greedy sample should succeed");
    // Token 40 had 5.0 - 3.0 = 2.0 < token 41's 3.5
    assert_eq!(out.token_id, TokenId::new(41));

    // Verify sequence breaker prevents match across breaker token
    let broken_history = [10_u32, 99, 30, 40, 10, 99, 30];
    let broken_penalties = compute_dry_penalties(&broken_history, &dry);
    assert!(
        broken_penalties.is_empty(),
        "sequence breaker 99 must stop suffix match below allowed_length=2"
    );
}

#[test]
fn test_xtc_typical_top_n_sigma_and_temp_ext_stages() {
    // 1. top_n_sigma filters low-logit tail below max_val - n*sigma
    let logits_sigma = vec![10.0_f32, 10.0, 10.0, 10.0, 0.0];
    let threshold = compute_top_n_sigma_threshold(&logits_sigma, 1.0)
        .expect("threshold should be Some for finite logits");
    // max = 10.0, mean = 8.0, variance = 16.0, std = 4.0, threshold = 10.0 - 4.0 = 6.0
    assert!((threshold - 6.0_f32).abs() < 1e-4);

    let mut pipe = LogitSamplerPipeline::new(8);
    let mut params_sigma = CoreSamplingParams::default().with_seed(42);
    params_sigma.top_n_sigma = Some(1.0);
    let mut work_sigma = logits_sigma;
    let out_sigma = pipe
        .sample_with_output(&mut work_sigma, &[], None, &params_sigma)
        .expect("top_n_sigma sample");
    assert!(out_sigma.executed_stages.contains(&SamplerStage::TopNSigma));
    assert!(work_sigma.get(4).copied().unwrap_or(0.0).is_infinite());

    // 2. XTC removes top candidates when probability = 1.0 and >= 2 candidates exceed threshold
    let mut params_xtc = CoreSamplingParams::default()
        .with_temperature(1.0)
        .with_seed(7);
    params_xtc.xtc_config = Some(XtcConfig {
        probability: 1.0,
        threshold: 0.20,
    });
    let mut logits_xtc = vec![5.0_f32, 4.9, 4.8, -10.0];
    let out_xtc = pipe
        .sample_with_output(&mut logits_xtc, &[], None, &params_xtc)
        .expect("xtc sample");
    assert!(out_xtc.executed_stages.contains(&SamplerStage::Xtc));
    assert_eq!(out_xtc.token_id, TokenId::new(2));

    // 3. Typical sampling retains locally typical tokens
    let mut params_typ = CoreSamplingParams::default()
        .with_temperature(1.0)
        .with_seed(99);
    params_typ.typical_p = Some(0.5);
    let mut logits_typ = vec![4.0_f32, 1.2, 1.1, 1.0, -5.0];
    let out_typ = pipe
        .sample_with_output(&mut logits_typ, &[], None, &params_typ)
        .expect("typical sample");
    assert!(out_typ.executed_stages.contains(&SamplerStage::Typical));
    let finite_count = logits_typ.iter().filter(|v| v.is_finite()).count();
    assert!(finite_count >= 1 && finite_count < logits_typ.len());

    // 4. Dynamic temperature (temp_ext) scales logits by dynamic temperature in [T - delta, T + delta]
    let mut params_te = CoreSamplingParams::default()
        .with_temperature(1.0)
        .with_seed(55);
    params_te.temp_ext = Some(TempExtConfig {
        delta: 0.4,
        exponent: 1.0,
    });
    let mut logits_te = vec![3.0_f32, 1.0, 0.0];
    let _out_te = pipe
        .sample_with_output(&mut logits_te, &[], None, &params_te)
        .expect("temp_ext sample");
    let first_after = logits_te.first().copied().unwrap_or(0.0);
    assert!(
        first_after > 3.0_f32,
        "expected dynamic temperature < 1.0 to amplify peak logit above 3.0, got {first_after}"
    );
}

#[test]
fn test_adaptive_p_and_mirostat_v2_stateful_updates() {
    let mut ws = SamplingWorkspace::new(8);
    let params = EngineSamplingParams {
        temperature: 1.0,
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        frequency_penalty: None,
        presence_penalty: None,
        seed: Some(777),
        greedy: false,
        logit_bias: Vec::new(),
        dry_config: None,
        xtc_config: None,
        top_n_sigma: None,
        typical_p: None,
        temp_ext: None,
        adaptive_p: Some(AdaptivePConfig {
            target: 0.6,
            decay: 0.9,
        }),
        mirostat_v2: Some(MirostatV2Config { tau: 3.0, eta: 0.2 }),
        grammar_lazy_patterns: Vec::new(),
        infill_eog_tokens: Vec::new(),
        logprobs: true,
        top_logprobs: Some(3),
        sampler_chain: Vec::new(),
        schema_constraint: None,
        logits_processor: None,
    };

    assert!(ws.pipeline.mirostat_mu.is_nan());
    assert!(ws.pipeline.adaptive_p_ema.is_nan());

    let mut logits = vec![4.0_f32, 2.0, 1.0, 0.5, 0.1, -1.0, -2.0, -3.0];
    let out = ws
        .sample_token_with_output(&mut logits, &[], &params)
        .expect("mirostat_v2 sample should succeed");
    assert!(out.token_id.get() < 8);
    assert!(ws.pipeline.mirostat_mu.is_finite());
    assert!(ws.pipeline.adaptive_p_ema.is_finite());
    assert!(
        (ws.pipeline.mirostat_mu - 6.0_f32).abs() > 1e-5,
        "mirostat_v2 must update stateful mu from initial 2*tau=6.0 after sampling"
    );
}

#[test]
fn test_logit_bias_grammar_lazy_and_infill_stages() {
    let mut pipe = LogitSamplerPipeline::new(8);
    let mut params = CoreSamplingParams::greedy();
    params.logit_bias = vec![(TokenId::new(2), 10.0)];
    params.grammar_lazy_patterns = vec![vec![5_u32]];

    // Allowed bitmask: only tokens 2 and 3 (0b1100 = 12)
    let bitmask = [12_u32];

    // Without trigger pattern [5] at end of history, token 1 (logit 20.0) is allowed
    let mut logits_untriggered = vec![0.0_f32, 20.0, 1.0, 1.0, 0.0, 0.0];
    let out1 = pipe
        .sample_with_output(&mut logits_untriggered, &[0], Some(&bitmask), &params)
        .expect("untriggered sample");
    assert_eq!(out1.token_id, TokenId::new(1));

    // With trigger pattern [5] at end of history, grammar mask restricts to {2, 3}, and logit_bias selects 2
    let mut logits_triggered = vec![0.0_f32, 20.0, 1.0, 1.0, 0.0, 0.0];
    let out2 = pipe
        .sample_with_output(&mut logits_triggered, &[0, 5], Some(&bitmask), &params)
        .expect("triggered sample");
    assert_eq!(out2.token_id, TokenId::new(2));

    // Infill EOG stage: when 3 * sum_eog >= sum_all, non-EOG tokens are masked
    let mut infill_params = CoreSamplingParams::greedy();
    infill_params.infill_eog_tokens = vec![4];
    let mut logits_infill = vec![1.0_f32, 1.0, 1.0, 1.0, 1.5];
    let out_infill = pipe
        .sample_with_output(&mut logits_infill, &[], None, &infill_params)
        .expect("infill sample");
    assert_eq!(out_infill.token_id, TokenId::new(4));
}

#[test]
fn test_top_logprobs_and_device_token_state_roundtrip() {
    let logits = vec![1.0_f32, 3.0, 2.0, 0.5, -1.0];
    let (chosen_lp, top) = compute_logprobs(&logits, TokenId::new(1), 25);
    assert_eq!(top.len(), 5);
    assert!(top.len() <= MAX_TOP_LOGPROBS);

    let first_top = top.first().copied().expect("top[0]");
    assert_eq!(first_top.0, TokenId::new(1));
    assert!((first_top.1 - chosen_lp).abs() < 1e-6);

    // Probabilities of all 5 tokens must sum to 1.0
    let prob_sum: f32 = top.iter().map(|&(_, lp)| lp.exp()).sum();
    assert!((prob_sum - 1.0_f32).abs() < 1e-5);

    // DeviceTokenState roundtrip via compute_top_logprobs_cpu
    let mut state = DeviceTokenState::new(1, 0);
    let (cpu_chosen_lp, cpu_top) = compute_top_logprobs_cpu(&logits, TokenId::new(1), 3);
    state.record_logprobs(cpu_chosen_lp, &cpu_top);
    assert!((state.chosen_logprob - chosen_lp).abs() < 1e-6);
    assert_eq!(state.top_logprobs().len(), 3);
    assert_eq!(
        state.top_logprobs().first().map(|p| p.0),
        Some(TokenId::new(1))
    );

    // GPU epilogue pair packing roundtrip
    let packed = pack_token_f32_pairs(
        &[(TokenId::new(2), 1.5_f32), (TokenId::new(4), -2.25_f32)],
        true,
    );
    assert_eq!(packed.len(), 4);
    assert_eq!(packed.first().copied(), Some(2));
    assert_eq!(packed.get(1).copied(), Some(1.5_f32.to_bits()));
    assert_eq!(packed.get(2).copied(), Some(4));
    assert_eq!(packed.get(3).copied(), Some((-2.25_f32).to_bits()));

    // Verify SamplingOptions / SamplingParams SSOT unification
    let opts = CoreSamplingOptions::greedy();
    let engine_opts: EngineSamplingOptions = opts;
    assert_eq!(opts, engine_opts);
    let cfg: SamplerConfig = engine_opts.to_sampling_params();
    assert!(cfg.temperature.abs() < f32::EPSILON);
}
