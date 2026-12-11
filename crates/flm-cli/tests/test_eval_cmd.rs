// verification-level: V7
//! Acceptance tests for `flm eval --metric ppl,kl --against <reference>` streaming quality gate (`L74.B.2`, `docs/design/training_and_quant.md` §3.6).
#![cfg(test)]

use flm_cli::{EvalCliArgs, QuantizeCliArgs, run_eval_cmd, run_quantize_cmd};
use flm_quant::{GROUP_SIZE, TinyCheckpointModel};
use flm_train::evaluate_streaming_ppl_and_kl;
use tempfile::tempdir;

#[test]
fn test_eval_cmd_self_kl_is_exact_zero_and_corrupted_quantization_increases_kl() {
    let dir = tempdir().expect("create tempdir");
    let ref_path = dir.path().join("ref_bf16.safetensors");
    let quant_path = dir.path().join("quant_clean.safetensors");
    let corrupted_src_path = dir.path().join("corrupted_bf16.safetensors");
    let corrupted_quant_path = dir.path().join("quant_corrupted.safetensors");
    let corpus_path = dir.path().join("eval_corpus.txt");

    let vocab_size = 32_usize;
    let hidden_size = 64_usize;
    let intermediate_size = 128_usize;

    TinyCheckpointModel::write_tiny_bf16_fixture(
        &ref_path,
        vocab_size,
        hidden_size,
        intermediate_size,
        0x74B2_1111,
    )
    .expect("write ref_bf16 fixture");

    // Deliberately different seed / perturbed weights representing a corrupted quantization
    TinyCheckpointModel::write_tiny_bf16_fixture(
        &corrupted_src_path,
        vocab_size,
        hidden_size,
        intermediate_size,
        0x74B2_9999,
    )
    .expect("write corrupted_bf16 fixture");

    std::fs::write(&corpus_path, "1 4 7 11 3 8 15 2 9 14 6 12\n").expect("write corpus_path");

    // 1. Quantize clean and corrupted models via `run_quantize_cmd`
    let clean_receipt = run_quantize_cmd(&QuantizeCliArgs {
        src: ref_path.clone(),
        dst: Some(quant_path.clone()),
        scheme: Some("affine4".to_owned()),
        group: GROUP_SIZE,
        estimator: "mse".to_owned(),
        policy: None,
        tie_word_embeddings: false,
        max_disk_bytes: None,
        plan_only: false,
        ..Default::default()
    })
    .expect("quantize clean model");
    assert!(clean_receipt.verified_4096_aligned);

    let corrupt_receipt = run_quantize_cmd(&QuantizeCliArgs {
        src: corrupted_src_path,
        dst: Some(corrupted_quant_path.clone()),
        scheme: Some("affine4".to_owned()),
        group: GROUP_SIZE,
        estimator: "rtn".to_owned(),
        policy: None,
        tie_word_embeddings: false,
        max_disk_bytes: None,
        plan_only: false,
        ..Default::default()
    })
    .expect("quantize corrupted model");
    assert!(corrupt_receipt.verified_4096_aligned);

    // 2. Evaluate `eval(ref_model, ref_model)`: KL must be exactly 0.0 and PPL must equal direct CPU reference
    let self_report = run_eval_cmd(&EvalCliArgs {
        candidate: ref_path.clone(),
        metric: "ppl,kl".to_owned(),
        against: Some(ref_path.clone()),
        corpus: Some(corpus_path.clone()),
    })
    .expect("run_eval_cmd self");

    assert_eq!(self_report.mean_kl, Some(0.0));
    assert_eq!(self_report.max_kl, Some(0.0));
    assert_eq!(self_report.peak_live_logit_elements, 2 * vocab_size);

    let mut cpu_ref_model =
        TinyCheckpointModel::load_from_safetensors(&ref_path).expect("load cpu_ref_model");
    let direct_cpu_report = evaluate_streaming_ppl_and_kl(
        &mut cpu_ref_model,
        None,
        &[1, 4, 7, 11, 3, 8, 15, 2, 9, 14, 6, 12],
    )
    .expect("direct CPU eval");
    assert!(
        (self_report.perplexity - direct_cpu_report.perplexity).abs() < 1e-12,
        "CLI perplexity {} != direct CPU reference {}",
        self_report.perplexity,
        direct_cpu_report.perplexity
    );

    // 3. Evaluate clean quantized model vs reference
    let clean_eval = run_eval_cmd(&EvalCliArgs {
        candidate: quant_path,
        metric: "ppl,kl".to_owned(),
        against: Some(ref_path.clone()),
        corpus: Some(corpus_path.clone()),
    })
    .expect("run_eval_cmd clean quantized");

    // 4. Evaluate deliberately corrupted quantized model vs reference
    let corrupt_eval = run_eval_cmd(&EvalCliArgs {
        candidate: corrupted_quant_path,
        metric: "ppl,kl".to_owned(),
        against: Some(ref_path),
        corpus: Some(corpus_path),
    })
    .expect("run_eval_cmd corrupted quantized");

    let kl_clean = clean_eval.mean_kl.expect("clean mean_kl");
    let kl_corrupt = corrupt_eval.mean_kl.expect("corrupt mean_kl");
    assert!(
        kl_clean >= 0.0,
        "KL divergence must be non-negative: {kl_clean}"
    );
    assert!(
        kl_corrupt > kl_clean,
        "corrupted quantization KL ({kl_corrupt}) must be strictly larger than clean quantization KL ({kl_clean})"
    );
}

#[test]
fn test_cli_json_tui_once_and_train_head_and_eval_kl_output() {
    let dir = tempdir().expect("create tempdir");
    let flm_bin = env!("CARGO_BIN_EXE_flm");

    // 1. Verify `flm --json tui --once` outputs structured JSON snapshot
    let tui_out = std::process::Command::new(flm_bin)
        .args([
            "--json",
            "tui",
            "--once",
            "--store-dir",
            dir.path().to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run flm --json tui --once");
    assert!(
        tui_out.status.success(),
        "flm --json tui --once failed: {}",
        String::from_utf8_lossy(&tui_out.stderr)
    );
    let tui_json: serde_json::Value =
        serde_json::from_slice(&tui_out.stdout).expect("parse flm --json tui --once stdout");
    assert_eq!(tui_json["once"], serde_json::json!(true));
    assert_eq!(tui_json["active_pane"], serde_json::json!("Overview"));
    assert!(
        tui_json["rendered_frame"]
            .as_str()
            .is_some_and(|s| s.contains("ferrisLM TUI Dashboard")),
        "rendered_frame should contain dashboard header: {tui_json}"
    );

    // 2. Verify `flm --json train-head` rejects missing traces without `--allow-synthetic` and succeeds with `--allow-synthetic`
    let traces_path = dir.path().join("traces.bin");
    let head_out_path = dir.path().join("prerouter.safetensors");
    let missing_traces_out = std::process::Command::new(flm_bin)
        .args([
            "--json",
            "train-head",
            "--mode",
            "prerouter",
            "--traces",
            traces_path.to_str().expect("utf8 path"),
            "--epochs",
            "2",
            "--out",
            head_out_path.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run flm --json train-head with missing traces");
    assert!(
        !missing_traces_out.status.success(),
        "flm train-head must fail when traces file is missing and --allow-synthetic is not passed"
    );

    let train_head_out = std::process::Command::new(flm_bin)
        .args([
            "--json",
            "train-head",
            "--mode",
            "prerouter",
            "--traces",
            traces_path.to_str().expect("utf8 path"),
            "--epochs",
            "2",
            "--out",
            head_out_path.to_str().expect("utf8 path"),
            "--allow-synthetic",
        ])
        .output()
        .expect("run flm --json train-head");
    assert!(
        train_head_out.status.success(),
        "flm --json train-head failed: {}",
        String::from_utf8_lossy(&train_head_out.stderr)
    );
    let train_head_json: serde_json::Value =
        serde_json::from_slice(&train_head_out.stdout).expect("parse flm --json train-head stdout");
    assert_eq!(train_head_json["mode"], serde_json::json!("prerouter"));
    assert_eq!(train_head_json["lookahead_distance"], serde_json::json!(1));
    assert!(train_head_json["trained_exact_set_rate"].is_number());
    assert_eq!(
        train_head_json["oracle_conformance_passed"],
        serde_json::json!(true)
    );

    // 3. Verify human-readable `flm eval --against` includes mean KL and max KL
    let ref_path = dir.path().join("ref_bf16.safetensors");
    let corpus_path = dir.path().join("corpus.txt");
    TinyCheckpointModel::write_tiny_bf16_fixture(&ref_path, 32, 64, 128, 0x1234)
        .expect("write ref fixture");
    std::fs::write(&corpus_path, "1 2 3 4 5\n").expect("write corpus");

    let eval_out = std::process::Command::new(flm_bin)
        .args([
            "eval",
            ref_path.to_str().expect("utf8 path"),
            "--metric",
            "ppl,kl",
            "--against",
            ref_path.to_str().expect("utf8 path"),
            "--corpus",
            corpus_path.to_str().expect("utf8 path"),
        ])
        .output()
        .expect("run flm eval");
    assert!(
        eval_out.status.success(),
        "flm eval failed: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );
    let eval_stdout = String::from_utf8_lossy(&eval_out.stdout);
    assert!(
        eval_stdout.contains("mean KL 0.0000, max KL 0.0000"),
        "expected mean KL and max KL in human-readable flm eval output, got: {eval_stdout}"
    );
}
