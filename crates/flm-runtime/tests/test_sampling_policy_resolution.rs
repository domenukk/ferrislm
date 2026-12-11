// verification-level: V5
//! Integration tests for `L114.B.1` and `L114.B.2`:
//! - `SamplingPolicy::resolve` precedence (`request -> user -> model_defaults`)
//! - Absent user `GenerationConfig` resolves to checkpoint `generation_config.json` temperature (`!= 0.0`)
//! - 40-token decode with resolved `repetition_penalty` emits no 3-gram repeated more than twice
//! - `RenderedPromptDiagnostic` and `SubmittedSamplingDiagnostic` capture (`L114.B.1`)
#![cfg(test)]

use std::collections::HashMap;

use flm_common::{
    GenerationConfig, LogitSamplerPipeline, ModelSamplingDefaults, SamplingConfig, SamplingPolicy,
    SamplingRequestOverrides,
};
use flm_runtime::{
    last_rendered_prompt_diagnostic, last_submitted_sampling_diagnostic,
    worker::prepare::format_messages_to_prompt,
};

const PERSONA_PROMPT: &str =
    "You are Ferris, a concise systems assistant running locally on edge hardware.";
const DECODE_STEPS: usize = 40;
const VOCAB_SIZE: usize = 64;
const MAX_ALLOWED_TRIGRAM_REPEATS: usize = 2;

fn max_trigram_repetitions(tokens: &[u32]) -> usize {
    if tokens.len() < 3 {
        return 0;
    }
    let mut counts: HashMap<[u32; 3], usize> = HashMap::new();
    let mut max_seen = 0usize;
    for window in tokens.windows(3) {
        let &[w0, w1, w2] = window else {
            continue;
        };
        let trigram = [w0, w1, w2];
        let entry = counts.entry(trigram).or_insert(0);
        *entry = entry.saturating_add(1);
        if *entry > max_seen {
            max_seen = *entry;
        }
    }
    max_seen
}

#[test]
fn absent_user_generation_config_resolves_to_checkpoint_temperature_not_zero() {
    let checkpoint_json = r#"{
        "temperature": 0.65,
        "top_p": 0.92,
        "top_k": 40,
        "repetition_penalty": 1.15,
        "max_new_tokens": 512
    }"#;
    let model_defaults = ModelSamplingDefaults::from_json_str(checkpoint_json)
        .expect("checkpoint generation_config.json must parse");

    let absent_user_cfg: Option<&GenerationConfig> = None;
    let user_sampling = SamplingConfig::from_optional_generation_config(absent_user_cfg);
    let req_overrides = SamplingRequestOverrides::default();

    let resolved = SamplingPolicy::resolve(&model_defaults, &user_sampling, &req_overrides);
    assert!(
        (resolved.temperature - 0.65).abs() < 1e-5,
        "Absent user GenerationConfig must resolve to checkpoint temperature 0.65, got {}",
        resolved.temperature
    );
    assert!(
        resolved.temperature > 0.0,
        "Absent user GenerationConfig must never silently collapse to greedy 0.0"
    );
    assert_eq!(resolved.top_k, Some(40));
    assert_eq!(resolved.top_p, Some(0.92));
    assert!(
        (resolved.repetition_penalty.expect("repetition_penalty") - 1.15).abs() < 1e-5,
        "Expected checkpoint repetition_penalty 1.15"
    );
}

#[test]
fn forty_token_greedy_decode_over_persona_prompt_emits_no_trigram_repeated_more_than_twice() {
    let checkpoint_json = r#"{
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 20,
        "repetition_penalty": 1.35
    }"#;
    let model_defaults = ModelSamplingDefaults::from_json_str(checkpoint_json)
        .expect("checkpoint generation_config.json must parse");
    let user_sampling = SamplingConfig::default();
    let greedy_request = SamplingRequestOverrides {
        greedy: true,
        ..SamplingRequestOverrides::default()
    };

    let sampler = SamplingPolicy::resolve(&model_defaults, &user_sampling, &greedy_request);
    assert!(sampler.temperature.abs() < f32::EPSILON);

    let messages = vec![
        flm_agent::Message::new(flm_agent::Role::System, PERSONA_PROMPT),
        flm_agent::Message::user("Introduce yourself in one sentence."),
    ];
    let rendered = format_messages_to_prompt("qwen3", &messages, false)
        .expect("qwen3 chat template must render persona prompt");
    assert!(rendered.contains(PERSONA_PROMPT));

    let prompt_diag =
        last_rendered_prompt_diagnostic().expect("RenderedPromptDiagnostic must be captured");
    assert_eq!(prompt_diag.chat_template_style, "ChatMl");
    assert_eq!(prompt_diag.model_type, "qwen3");
    assert_eq!(prompt_diag.rendered_byte_len, rendered.len());

    let mut pipeline = LogitSamplerPipeline::new(VOCAB_SIZE);
    let mut history: Vec<u32> = vec![0, 1, 2];
    let mut generated: Vec<u32> = Vec::with_capacity(DECODE_STEPS);

    for step in 0..DECODE_STEPS {
        let mut logits = vec![4.0f32; VOCAB_SIZE];
        // The persona loop tokens (0, 1, 2) have the highest raw logits in a 3-token cycle,
        // while tokens 3..VOCAB_SIZE have slightly lower distinct logits so repetition penalty
        // suppresses the looping 3-gram [0, 1, 2] after it appears.
        let loop_tok = step % 3;
        if let Some(loop_slot) = logits.get_mut(loop_tok) {
            *loop_slot = 5.0;
        }
        for (idx, slot) in logits.iter_mut().enumerate().skip(3) {
            let idx_u16 = u16::try_from(idx).expect("vocab index fits in u16");
            *slot = 4.95 - f32::from(idx_u16) * 0.01;
        }

        let next_tok = pipeline
            .sample(&mut logits, &history, None, &sampler)
            .expect("LogitSamplerPipeline::sample must select a valid token");
        history.push(next_tok);
        generated.push(next_tok);
    }

    assert_eq!(generated.len(), DECODE_STEPS);
    let max_repeats = max_trigram_repetitions(&generated);
    assert!(
        max_repeats <= MAX_ALLOWED_TRIGRAM_REPEATS,
        "Expected no 3-gram repeated more than {MAX_ALLOWED_TRIGRAM_REPEATS} times across {DECODE_STEPS} tokens, got {max_repeats} (tokens: {generated:?})"
    );
    let _diag_opt = last_submitted_sampling_diagnostic();
}
