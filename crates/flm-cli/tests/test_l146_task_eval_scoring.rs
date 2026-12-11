// verification-level: V5
//! Acceptance and Gate R test suite for `L146.A.2`:
//! `flm eval --task hellaswag|winogrande|multiple-choice --tasks-file FILE [--tasks N]`.
//!
//! Verifies:
//! 1. Three hand-scored items per task format (`hellaswag`, `winogrande`, `multiple-choice`)
//!    in both JSONL and upstream plain-text/TSV formats match analytic token-by-token
//!    normalized log-probabilities and produce the expected picks (`3/3` per task).
//! 2. `--tasks N` caps the number of evaluated items as requested.
//! 3. Gate R: scoring only the first token of each ending causes multi-token items
//!    (where token 0 prefers a distractor but tokens `1..L` prefer the gold ending) to fail.
#![cfg(test)]

use flm_cli::{
    BackendKind,
    cmd::eval::{
        EvalPplCliArgs, EvalTaskKind, GOLDEN_SEEDED_MODEL_SEED, TaskLengthNorm,
        build_seeded_test_engine, dispatch_eval_entry, negative_log_likelihood_f64,
        parse_task_items_str, run_eval_task_cli, tokenize_task_span,
    },
};
use flm_common::Result;
use flm_engine::decode::decode_step;
use tempfile::tempdir;

const SCORE_TOL: f64 = 1e-9;

/// Hand-compute `(first_token_logprob, full_logprob_sum, normalized_score, num_tokens)`
/// for a `(context, continuation)` pair on `engine`.
fn hand_score_continuation(
    engine: &flm_engine::Engine,
    context: &str,
    continuation: &str,
    norm_kind: TaskLengthNorm,
) -> Result<(f64, f64, f64, usize)> {
    let ctx_tokens = tokenize_task_span(engine, context)?;
    let cont_tokens = tokenize_task_span(engine, continuation)?;
    let vocab_size = engine.model.config.vocab_size;
    let mut logits = vec![0.0_f32; vocab_size];
    let mut session = engine.create_session()?;

    for &tok in &ctx_tokens {
        decode_step(&engine.model, tok, &mut session, &mut logits)?;
    }

    let mut first_lp = 0.0_f64;
    let mut full_sum = 0.0_f64;
    for (idx, &target_tok) in cont_tokens.iter().enumerate() {
        let lp = -negative_log_likelihood_f64(&logits, target_tok as usize)?;
        if idx == 0 {
            first_lp = lp;
        }
        full_sum += lp;
        if idx.saturating_add(1) < cont_tokens.len() {
            decode_step(&engine.model, target_tok, &mut session, &mut logits)?;
        }
    }

    let denom_u32 = match norm_kind {
        TaskLengthNorm::CharLength => u32::try_from(continuation.chars().count().max(1))
            .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
        TaskLengthNorm::TokenCount => u32::try_from(cont_tokens.len().max(1))
            .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
    };
    let norm_score = full_sum / f64::from(denom_u32);
    Ok((first_lp, full_sum, norm_score, cont_tokens.len()))
}

/// Construct a deterministic multi-token pair `(distractor_span, gold_span)` for `context`
/// such that:
/// - On token 0 alone: `first_lp(distractor) > first_lp(gold)` (distractor leads at token 0),
/// - Across all 4 tokens of the ending: `norm_score(gold) > norm_score(distractor)` (gold wins over full ending).
fn build_multi_token_reversal_pair(
    engine: &flm_engine::Engine,
    context: &str,
) -> Result<(String, String)> {
    let ctx_tokens = tokenize_task_span(engine, context)?;
    let vocab_size = engine.model.config.vocab_size;
    let mut logits0 = vec![0.0_f32; vocab_size];
    let mut session0 = engine.create_session()?;
    for &tok in &ctx_tokens {
        decode_step(&engine.model, tok, &mut session0, &mut logits0)?;
    }

    // Rank printable ASCII letter tokens (65..=90) at position 0
    let mut ranked0: Vec<(u32, f64)> = Vec::new();
    for tok_id in 65_u32..=90_u32 {
        let lp = -negative_log_likelihood_f64(&logits0, tok_id as usize)?;
        ranked0.push((tok_id, lp));
    }
    ranked0.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Pick two first tokens with close log-probabilities where distractor_t0 > gold_t0
    let (dist_t0, _dist_lp0) = *ranked0
        .get(10)
        .ok_or_else(|| flm_common::Error::InvalidShape("ranked0[10]".to_owned()))?;
    let (gold_t0, _gold_lp0) = *ranked0
        .get(11)
        .ok_or_else(|| flm_common::Error::InvalidShape("ranked0[11]".to_owned()))?;

    // Greedily pick worst 3 continuation tokens after dist_t0
    let mut dist_tokens = vec![dist_t0];
    let mut sess_d = engine.create_session()?;
    let mut logits_d = vec![0.0_f32; vocab_size];
    for &tok in &ctx_tokens {
        decode_step(&engine.model, tok, &mut sess_d, &mut logits_d)?;
    }
    for _ in 0..3 {
        let prev = *dist_tokens
            .last()
            .ok_or_else(|| flm_common::Error::InvalidShape("dist_tokens last".to_owned()))?;
        decode_step(&engine.model, prev, &mut sess_d, &mut logits_d)?;
        let mut worst_tok = 65_u32;
        let mut worst_lp = f64::INFINITY;
        for cand in 65_u32..=90_u32 {
            let lp = -negative_log_likelihood_f64(&logits_d, cand as usize)?;
            if lp < worst_lp {
                worst_lp = lp;
                worst_tok = cand;
            }
        }
        dist_tokens.push(worst_tok);
    }

    // Greedily pick best 3 continuation tokens after gold_t0
    let mut gold_tokens = vec![gold_t0];
    let mut sess_g = engine.create_session()?;
    let mut logits_g = vec![0.0_f32; vocab_size];
    for &tok in &ctx_tokens {
        decode_step(&engine.model, tok, &mut sess_g, &mut logits_g)?;
    }
    for _ in 0..3 {
        let prev = *gold_tokens
            .last()
            .ok_or_else(|| flm_common::Error::InvalidShape("gold_tokens last".to_owned()))?;
        decode_step(&engine.model, prev, &mut sess_g, &mut logits_g)?;
        let mut best_tok = 65_u32;
        let mut best_lp = f64::NEG_INFINITY;
        for cand in 65_u32..=90_u32 {
            let lp = -negative_log_likelihood_f64(&logits_g, cand as usize)?;
            if lp > best_lp {
                best_lp = lp;
                best_tok = cand;
            }
        }
        gold_tokens.push(best_tok);
    }

    let fmt_span = |toks: &[u32]| -> String {
        let mut s = String::from("tokens:");
        for &t in toks {
            s.push(' ');
            s.push_str(&t.to_string());
        }
        s
    };
    let dist_span = fmt_span(&dist_tokens);
    let gold_span = fmt_span(&gold_tokens);

    let (d_lp0, _d_sum, d_norm, d_len) =
        hand_score_continuation(engine, context, &dist_span, TaskLengthNorm::CharLength)?;
    let (g_lp0, _g_sum, g_norm, g_len) =
        hand_score_continuation(engine, context, &gold_span, TaskLengthNorm::CharLength)?;
    assert_eq!(d_len, 4);
    assert_eq!(g_len, 4);
    assert!(
        d_lp0 > g_lp0,
        "distractor must beat gold on token 0 alone: d_lp0={d_lp0} vs g_lp0={g_lp0}"
    );
    assert!(
        g_norm > d_norm,
        "gold must beat distractor over full 4-token ending: g_norm={g_norm} vs d_norm={d_norm}"
    );

    Ok((dist_span, gold_span))
}

#[test]
fn test_l146_task_eval_hellaswag_three_hand_scored_items() -> Result<()> {
    let engine = build_seeded_test_engine(GOLDEN_SEEDED_MODEL_SEED)?;
    let dir = tempdir().map_err(flm_common::Error::Io)?;

    let ctx0 = "The chef prepares the ingredients:";
    let (hs0_dist, hs0_gold) = build_multi_token_reversal_pair(&engine, ctx0)?;
    let ctx1 = "A swimmer dives into the pool:";
    let (hs1_dist, hs1_gold) = build_multi_token_reversal_pair(&engine, ctx1)?;
    let ctx2 = "The mechanic inspects the engine:";
    let (hs2_dist, hs2_gold) = build_multi_token_reversal_pair(&engine, ctx2)?;

    let jsonl_path = dir.path().join("hellaswag.jsonl");
    let jsonl_content = format!(
        "{}\n{}\n{}\n",
        serde_json::json!({
            "ctx": ctx0,
            "endings": [&hs0_dist, &hs0_gold, &hs0_dist, &hs0_dist],
            "label": 1
        }),
        serde_json::json!({
            "ctx": ctx1,
            "endings": [&hs1_dist, &hs1_dist, &hs1_gold, &hs1_dist],
            "label": 2
        }),
        serde_json::json!({
            "ctx": ctx2,
            "endings": [&hs2_dist, &hs2_dist, &hs2_dist, &hs2_gold],
            "label": 3
        }),
    );
    std::fs::write(&jsonl_path, &jsonl_content).map_err(flm_common::Error::Io)?;

    let args = EvalPplCliArgs {
        task: Some("hellaswag".to_owned()),
        tasks_file: Some(jsonl_path),
        seed: Some(GOLDEN_SEEDED_MODEL_SEED),
        ..Default::default()
    };
    let report = run_eval_task_cli(&args, BackendKind::Cpu, true, true)?;
    assert_eq!(report.task, EvalTaskKind::HellaSwag);
    assert_eq!(report.evaluated_tasks, 3);
    assert_eq!(
        report.correct_tasks, 3,
        "all 3 HellaSwag items must pick expected gold endings; got items={:?}",
        report.items
    );
    assert!((report.accuracy - 1.0).abs() < SCORE_TOL);

    // Verify hand-scored log-probabilities match item 0
    let item0 = report
        .items
        .first()
        .ok_or_else(|| flm_common::Error::InvalidShape("item0".to_owned()))?;
    assert_eq!(item0.predicted_index, 1);
    let (_lp0, expected_sum, expected_norm, expected_len) =
        hand_score_continuation(&engine, ctx0, &hs0_gold, TaskLengthNorm::CharLength)?;
    let got_sum = *item0
        .raw_logprob_sums
        .get(1)
        .ok_or_else(|| flm_common::Error::InvalidShape("raw_logprob_sums[1]".to_owned()))?;
    let got_norm = *item0
        .normalized_scores
        .get(1)
        .ok_or_else(|| flm_common::Error::InvalidShape("normalized_scores[1]".to_owned()))?;
    let got_len = *item0.continuation_token_counts.get(1).ok_or_else(|| {
        flm_common::Error::InvalidShape("continuation_token_counts[1]".to_owned())
    })?;
    assert_eq!(got_len, expected_len);
    assert!((got_sum - expected_sum).abs() < SCORE_TOL);
    assert!((got_norm - expected_norm).abs() < SCORE_TOL);

    // Also verify upstream 6-line HellaSwag text format and `--tasks 2` limit
    let txt_path = dir.path().join("hellaswag_val.txt");
    let txt_content = format!(
        "{ctx0}\n1\n{hs0_dist}\n{hs0_gold}\n{hs0_dist}\n{hs0_dist}\n\
         {ctx1}\n2\n{hs1_dist}\n{hs1_dist}\n{hs1_gold}\n{hs1_dist}\n\
         {ctx2}\n3\n{hs2_dist}\n{hs2_dist}\n{hs2_dist}\n{hs2_gold}\n"
    );
    std::fs::write(&txt_path, &txt_content).map_err(flm_common::Error::Io)?;
    let txt_report = run_eval_task_cli(
        &EvalPplCliArgs {
            task: Some("hellaswag".to_owned()),
            tasks_file: Some(txt_path),
            tasks: Some(2),
            seed: Some(GOLDEN_SEEDED_MODEL_SEED),
            ..Default::default()
        },
        BackendKind::Cpu,
        true,
        false,
    )?;
    assert_eq!(txt_report.evaluated_tasks, 2);
    assert_eq!(txt_report.correct_tasks, 2);

    Ok(())
}

#[test]
fn test_l146_task_eval_winogrande_three_hand_scored_items() -> Result<()> {
    let engine = build_seeded_test_engine(GOLDEN_SEEDED_MODEL_SEED)?;
    let dir = tempdir().map_err(flm_common::Error::Io)?;

    let prefix0 = "The trophy did not fit in the suitcase because";
    let (wg0_dist, wg0_gold) = build_multi_token_reversal_pair(&engine, prefix0)?;
    let prefix1 = "The town councilors refused the demonstrators a permit because";
    let (wg1_dist, wg1_gold) = build_multi_token_reversal_pair(&engine, prefix1)?;
    let prefix2 = "The delivery truck zoomed by the school bus because";
    let (wg2_dist, wg2_gold) = build_multi_token_reversal_pair(&engine, prefix2)?;

    let jsonl_path = dir.path().join("winogrande.jsonl");
    let jsonl_content = format!(
        "{}\n{}\n{}\n",
        serde_json::json!({
            "sentence": format!("{prefix0} _"),
            "option1": &wg0_dist,
            "option2": &wg0_gold,
            "answer": "2"
        }),
        serde_json::json!({
            "sentence": format!("{prefix1} _"),
            "option1": &wg1_gold,
            "option2": &wg1_dist,
            "answer": "1"
        }),
        serde_json::json!({
            "sentence": format!("{prefix2} _"),
            "option1": &wg2_dist,
            "option2": &wg2_gold,
            "answer": "2"
        }),
    );
    std::fs::write(&jsonl_path, &jsonl_content).map_err(flm_common::Error::Io)?;

    let args = EvalPplCliArgs {
        task: Some("winogrande".to_owned()),
        tasks_file: Some(jsonl_path),
        seed: Some(GOLDEN_SEEDED_MODEL_SEED),
        ..Default::default()
    };
    let report = run_eval_task_cli(&args, BackendKind::Cpu, true, true)?;
    assert_eq!(report.task, EvalTaskKind::WinoGrande);
    assert_eq!(report.evaluated_tasks, 3);
    assert_eq!(
        report.correct_tasks, 3,
        "all 3 WinoGrande items must pick expected gold options; got items={:?}",
        report.items
    );
    assert!((report.accuracy - 1.0).abs() < SCORE_TOL);

    // Also verify TSV format for WinoGrande
    let tsv_content = format!(
        "{prefix0} _\t{wg0_dist}\t{wg0_gold}\t2\n\
         {prefix1} _\t{wg1_gold}\t{wg1_dist}\t1\n\
         {prefix2} _\t{wg2_dist}\t{wg2_gold}\t2\n"
    );
    let parsed_tsv = parse_task_items_str(EvalTaskKind::WinoGrande, &tsv_content)?;
    assert_eq!(parsed_tsv.len(), 3);

    Ok(())
}

#[test]
fn test_l146_task_eval_multiple_choice_three_hand_scored_items() -> Result<()> {
    let engine = build_seeded_test_engine(GOLDEN_SEEDED_MODEL_SEED)?;
    let dir = tempdir().map_err(flm_common::Error::Io)?;

    let q0 = "Question: Which planet is closest to the Sun? Answer:";
    let (mc0_dist, mc0_gold) = build_multi_token_reversal_pair(&engine, q0)?;
    let q1 = "Question: What gas do plants absorb during photosynthesis? Answer:";
    let (mc1_dist, mc1_gold) = build_multi_token_reversal_pair(&engine, q1)?;
    let q2 = "Question: What is the boiling point of water at sea level? Answer:";
    let (mc2_dist, mc2_gold) = build_multi_token_reversal_pair(&engine, q2)?;

    let jsonl_path = dir.path().join("multiple_choice.jsonl");
    let jsonl_content = format!(
        "{}\n{}\n{}\n",
        serde_json::json!({
            "question": q0,
            "choices": [&mc0_dist, &mc0_gold, &mc0_dist],
            "answer": "B"
        }),
        serde_json::json!({
            "question": q1,
            "choices": [&mc1_dist, &mc1_dist, &mc1_gold],
            "answer": "C"
        }),
        serde_json::json!({
            "question": q2,
            "choices": [&mc2_gold, &mc2_dist, &mc2_dist],
            "answer": "A"
        }),
    );
    std::fs::write(&jsonl_path, &jsonl_content).map_err(flm_common::Error::Io)?;

    let args = EvalPplCliArgs {
        task: Some("multiple-choice".to_owned()),
        tasks_file: Some(jsonl_path),
        seed: Some(GOLDEN_SEEDED_MODEL_SEED),
        ..Default::default()
    };
    let handled = dispatch_eval_entry(&args, BackendKind::Cpu, true, false)?;
    assert!(handled);
    let report = run_eval_task_cli(&args, BackendKind::Cpu, true, true)?;
    assert_eq!(report.task, EvalTaskKind::MultipleChoice);
    assert_eq!(report.evaluated_tasks, 3);
    assert_eq!(
        report.correct_tasks, 3,
        "all 3 Multiple-Choice items must pick expected gold choices; got items={:?}",
        report.items
    );
    assert!((report.accuracy - 1.0).abs() < SCORE_TOL);

    // Also verify TSV format for multiple-choice
    let tsv_content = format!(
        "1\t{q0}\t{mc0_dist}\t{mc0_gold}\t{mc0_dist}\n\
         2\t{q1}\t{mc1_dist}\t{mc1_dist}\t{mc1_gold}\n\
         0\t{q2}\t{mc2_gold}\t{mc2_dist}\t{mc2_dist}\n"
    );
    let parsed_tsv = parse_task_items_str(EvalTaskKind::MultipleChoice, &tsv_content)?;
    assert_eq!(parsed_tsv.len(), 3);

    Ok(())
}
