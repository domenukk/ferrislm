// verification-level: V5
//! Integration tests for `L146.B.1`: `llama-bench`-compatible output schema (`md`, `csv`, `json`,
//! `jsonl`, `sql`) and `flm bench batched` multi-session decode sweep (`docs/design/llama_cpp_parity_ecosystem.md` §8.3–§8.4).
#![cfg(test)]

use flm_cli::{
    backend::BackendKind,
    cmd::bench::{
        BatchedBenchCliArgs, LLAMA_BENCH_BATCHED_COLUMNS, LLAMA_BENCH_STANDARD_COLUMNS,
        LlamaBenchCliArgs, LlamaBenchOutputFormat, LlamaBenchSchemaKind, PromptGenPair,
        format_llama_bench_rows, parse_llama_bench_cli_args, run_llama_bench,
        validate_llama_bench_output_schema,
    },
};

const CLI_PP_ARG: &str = "512";
const CLI_TG_ARG: &str = "128";
const CLI_PG_ARG: &str = "512,128";
const CLI_DEPTH_ARG: &str = "0,4096";
const CLI_REPS_ARG: &str = "5";
const CLI_NPP_ARG: &str = "128,512";
const CLI_NTG_ARG: &str = "128";
const CLI_NPL_ARG: &str = "1,2,4,8";

const EXPECTED_CLI_PP: usize = 512;
const EXPECTED_CLI_TG: usize = 128;
const EXPECTED_CLI_DEPTH_ZERO: usize = 0;
const EXPECTED_CLI_DEPTH_HIGH: usize = 4096;
const EXPECTED_CLI_REPS: usize = 5;
const EXPECTED_CLI_NPP_FIRST: usize = 128;
const EXPECTED_CLI_NPP_SECOND: usize = 512;
const EXPECTED_CLI_NPL_VALUES: [usize; 4] = [1, 2, 4, 8];

const FIXTURE_VOCAB_SIZE: usize = flm_testkit::tiny_tokenizer::TINY_MODEL_VOCAB_SIZE;
const FIXTURE_NUM_LAYERS: usize = 2;
const FIXTURE_INTERMEDIATE: usize = 128;

const TEST_PP_FIRST: usize = 4;
const TEST_PP_SECOND: usize = 8;
const TEST_TG: usize = 2;
const TEST_DEPTH_ZERO: usize = 0;
const TEST_DEPTH_NONZERO: usize = 4;
const TEST_STANDARD_REPS: usize = 2;
const TEST_BATCHED_REPS: usize = 1;
const TEST_NPL_SINGLE: usize = 1;
const TEST_NPL_PAIR: usize = 2;
const TEST_NPL_QUAD: usize = 4;
const TEST_SLOTS: usize = 4;

const EXPECTED_STANDARD_ROW_COUNT: usize = 8;
const EXPECTED_BATCHED_ROW_COUNT: usize = 6;
const MARKDOWN_HEADER_EXTRA_LINES: usize = 2;
const CSV_HEADER_EXTRA_LINES: usize = 1;

fn select_test_backend() -> BackendKind {
    match gpu_compute::vulkan::Context::new() {
        Ok(_) => BackendKind::Vulkan,
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "Vulkan context creation failed while {} is set: {err}",
                flm_testkit::gpu::ENV_REQUIRE_GPU
            );
            flm_testkit::gpu::warn_no_gpu();
            BackendKind::Cpu
        }
    }
}

fn setup_tiny_bench_dir() -> tempfile::TempDir {
    let temp_dir_res = tempfile::Builder::new()
        .prefix("flm_test_l146_bench_output_schema")
        .tempdir();
    assert!(
        temp_dir_res.is_ok(),
        "failed to create tempdir: {temp_dir_res:?}"
    );
    let temp_dir = match temp_dir_res {
        Ok(dir) => dir,
        Err(err) => panic!("failed to create tempdir: {err}"),
    };
    let spec = flm_testkit::tiny::TinyBailingSpec {
        vocab_size: FIXTURE_VOCAB_SIZE,
        num_layers: FIXTURE_NUM_LAYERS,
        intermediate_size: FIXTURE_INTERMEDIATE,
        ..Default::default()
    };
    let create_res = spec.create_in_dir(temp_dir.path());
    assert!(
        create_res.is_ok(),
        "failed to create tiny model fixture: {create_res:?}"
    );
    let tok_res =
        flm_testkit::tiny_tokenizer::write_tiny_tokenizer(temp_dir.path(), spec.vocab_size);
    assert!(
        tok_res.is_ok(),
        "failed to write tiny tokenizer fixture: {tok_res:?}"
    );
    temp_dir
}

#[test]
fn test_l146_parse_cli_args_standard_and_batched() {
    for fmt in LlamaBenchOutputFormat::ALL {
        let fmt_str = fmt.as_str();
        let raw_args = vec![
            "flm".to_owned(),
            "bench".to_owned(),
            "/tmp/fake-model".to_owned(),
            "--pp".to_owned(),
            CLI_PP_ARG.to_owned(),
            "--tg".to_owned(),
            CLI_TG_ARG.to_owned(),
            "--pg".to_owned(),
            CLI_PG_ARG.to_owned(),
            "--depth".to_owned(),
            CLI_DEPTH_ARG.to_owned(),
            "--reps".to_owned(),
            CLI_REPS_ARG.to_owned(),
            "--output".to_owned(),
            fmt_str.to_owned(),
        ];
        let parsed_res = parse_llama_bench_cli_args(raw_args, None, false);
        assert!(
            parsed_res.is_ok(),
            "standard CLI parse failed for format {fmt_str}: {parsed_res:?}"
        );
        let parsed_opt = parsed_res.unwrap_or(None);
        assert!(
            parsed_opt.is_some(),
            "expected Some(LlamaBenchCliArgs) for standard CLI flags"
        );
        if let Some(parsed) = parsed_opt {
            assert_eq!(parsed.pp, vec![EXPECTED_CLI_PP]);
            assert_eq!(parsed.tg, vec![EXPECTED_CLI_TG]);
            assert_eq!(
                parsed.pg,
                vec![PromptGenPair {
                    n_prompt: EXPECTED_CLI_PP,
                    n_gen: EXPECTED_CLI_TG,
                }]
            );
            assert_eq!(
                parsed.depth,
                vec![EXPECTED_CLI_DEPTH_ZERO, EXPECTED_CLI_DEPTH_HIGH]
            );
            assert_eq!(parsed.reps, EXPECTED_CLI_REPS);
            assert_eq!(parsed.output, fmt);
            assert!(parsed.batched.is_none());
        }
    }

    for fmt in LlamaBenchOutputFormat::ALL {
        let fmt_str = fmt.as_str();
        let raw_batched = vec![
            "flm".to_owned(),
            "bench".to_owned(),
            "batched".to_owned(),
            "/tmp/fake-model".to_owned(),
            "--npp".to_owned(),
            CLI_NPP_ARG.to_owned(),
            "--ntg".to_owned(),
            CLI_NTG_ARG.to_owned(),
            "--npl".to_owned(),
            CLI_NPL_ARG.to_owned(),
            "--output".to_owned(),
            fmt_str.to_owned(),
        ];
        let batched_res = parse_llama_bench_cli_args(raw_batched, None, false);
        assert!(
            batched_res.is_ok(),
            "batched CLI parse failed for format {fmt_str}: {batched_res:?}"
        );
        let batched_opt = batched_res.unwrap_or(None);
        assert!(
            batched_opt.is_some(),
            "expected Some(LlamaBenchCliArgs) for batched subcommand"
        );
        if let Some(parsed) = batched_opt {
            assert_eq!(parsed.output, fmt);
            assert!(parsed.batched.is_some());
            if let Some(batched) = parsed.batched {
                assert_eq!(
                    batched.npp,
                    vec![EXPECTED_CLI_NPP_FIRST, EXPECTED_CLI_NPP_SECOND]
                );
                assert_eq!(batched.ntg, vec![EXPECTED_CLI_TG]);
                assert_eq!(batched.npl, EXPECTED_CLI_NPL_VALUES.to_vec());
            }
        }
    }
}

#[test]
fn test_l146_standard_llama_bench_all_five_output_formats() {
    let temp_dir = setup_tiny_bench_dir();
    let backend = select_test_backend();

    let args = LlamaBenchCliArgs {
        model_dir: temp_dir.path().to_path_buf(),
        pp: vec![TEST_PP_FIRST, TEST_PP_SECOND],
        tg: vec![TEST_TG],
        pg: vec![PromptGenPair {
            n_prompt: TEST_PP_FIRST,
            n_gen: TEST_TG,
        }],
        depth: vec![TEST_DEPTH_ZERO, TEST_DEPTH_NONZERO],
        reps: TEST_STANDARD_REPS,
        output: LlamaBenchOutputFormat::Md,
        batched: None,
    };

    let report_res = run_llama_bench(&args, None, backend, true, TEST_SLOTS);
    assert!(
        report_res.is_ok(),
        "run_llama_bench (standard) failed: {report_res:?}"
    );
    let Ok(report) = report_res else {
        return;
    };

    assert_eq!(report.schema_kind, LlamaBenchSchemaKind::Standard);
    assert_eq!(report.rows.len(), EXPECTED_STANDARD_ROW_COUNT);
    assert!(
        !report.mpr.id.is_empty(),
        "MeasurementProvenanceRecord.id must be non-empty"
    );

    for row in &report.rows {
        assert_eq!(row.mpr_id, report.mpr.id);
        assert!(row.n_pl.is_none());
        assert!(
            row.n_depth == TEST_DEPTH_ZERO || row.n_depth == TEST_DEPTH_NONZERO,
            "unexpected row.n_depth: {}",
            row.n_depth
        );
        assert!(row.avg_ts.is_finite() && row.avg_ts >= 0.0);
        assert!(row.stddev_ts.is_finite() && row.stddev_ts >= 0.0);
    }

    for format in LlamaBenchOutputFormat::ALL {
        let rendered_res =
            format_llama_bench_rows(&report.rows, format, LlamaBenchSchemaKind::Standard);
        assert!(
            rendered_res.is_ok(),
            "format_llama_bench_rows failed for {}: {rendered_res:?}",
            format.as_str()
        );
        let Ok(rendered) = rendered_res else {
            return;
        };

        let schema_res =
            validate_llama_bench_output_schema(&rendered, format, LlamaBenchSchemaKind::Standard);
        assert!(
            schema_res.is_ok(),
            "schema validation failed for standard format {}: {schema_res:?}\nrendered:\n{rendered}",
            format.as_str()
        );

        let lines: Vec<&str> = rendered.lines().collect();
        match format {
            LlamaBenchOutputFormat::Md => {
                assert_eq!(
                    lines.len(),
                    EXPECTED_STANDARD_ROW_COUNT + MARKDOWN_HEADER_EXTRA_LINES
                );
            }
            LlamaBenchOutputFormat::Csv => {
                assert_eq!(
                    lines.len(),
                    EXPECTED_STANDARD_ROW_COUNT + CSV_HEADER_EXTRA_LINES
                );
            }
            LlamaBenchOutputFormat::Json => {
                let parsed_json: Result<Vec<serde_json::Value>, _> =
                    serde_json::from_str(&rendered);
                assert!(parsed_json.is_ok());
                let Ok(arr) = parsed_json else {
                    return;
                };
                assert_eq!(arr.len(), EXPECTED_STANDARD_ROW_COUNT);
                for item in &arr {
                    for &col in LLAMA_BENCH_STANDARD_COLUMNS {
                        assert!(
                            item.get(col).is_some(),
                            "JSON object missing standard column {col}"
                        );
                    }
                }
            }
            LlamaBenchOutputFormat::Jsonl => {
                assert_eq!(lines.len(), EXPECTED_STANDARD_ROW_COUNT);
            }
            LlamaBenchOutputFormat::Sql => {
                assert!(rendered.contains("CREATE TABLE IF NOT EXISTS llama_bench"));
                let insert_count = lines
                    .iter()
                    .filter(|line| line.starts_with("INSERT INTO llama_bench"))
                    .count();
                assert_eq!(insert_count, EXPECTED_STANDARD_ROW_COUNT);
            }
        }
    }
}

#[test]
fn test_l146_batched_llama_bench_all_five_output_formats() {
    let temp_dir = setup_tiny_bench_dir();
    let backend = select_test_backend();

    let args = LlamaBenchCliArgs {
        model_dir: temp_dir.path().to_path_buf(),
        pp: Vec::new(),
        tg: Vec::new(),
        pg: Vec::new(),
        depth: vec![TEST_DEPTH_ZERO],
        reps: TEST_BATCHED_REPS,
        output: LlamaBenchOutputFormat::Md,
        batched: Some(BatchedBenchCliArgs {
            npp: vec![TEST_PP_FIRST, TEST_PP_SECOND],
            ntg: vec![TEST_TG],
            npl: vec![TEST_NPL_SINGLE, TEST_NPL_PAIR, TEST_NPL_QUAD],
        }),
    };

    let report_res = run_llama_bench(&args, None, backend, true, TEST_SLOTS);
    assert!(
        report_res.is_ok(),
        "run_llama_bench (batched) failed: {report_res:?}"
    );
    let Ok(report) = report_res else {
        return;
    };

    assert_eq!(report.schema_kind, LlamaBenchSchemaKind::Batched);
    assert_eq!(report.rows.len(), EXPECTED_BATCHED_ROW_COUNT);
    assert!(report.coalesced_waves_executed > 0);
    assert_ne!(report.mpr.id, "");

    for row in &report.rows {
        assert_eq!(row.mpr_id, report.mpr.id);
        assert!(
            matches!(
                row.n_pl,
                Some(TEST_NPL_SINGLE | TEST_NPL_PAIR | TEST_NPL_QUAD)
            ),
            "unexpected row.n_pl: {:?}",
            row.n_pl
        );
        assert!(row.avg_ts.is_finite() && row.avg_ts >= 0.0);
        assert!(row.stddev_ts.is_finite() && row.stddev_ts >= 0.0);
    }

    for format in LlamaBenchOutputFormat::ALL {
        let rendered_res =
            format_llama_bench_rows(&report.rows, format, LlamaBenchSchemaKind::Batched);
        assert!(
            rendered_res.is_ok(),
            "format_llama_bench_rows failed for batched {}: {rendered_res:?}",
            format.as_str()
        );
        let Ok(rendered) = rendered_res else {
            return;
        };

        let schema_res =
            validate_llama_bench_output_schema(&rendered, format, LlamaBenchSchemaKind::Batched);
        assert!(
            schema_res.is_ok(),
            "schema validation failed for batched format {}: {schema_res:?}\nrendered:\n{rendered}",
            format.as_str()
        );

        if format == LlamaBenchOutputFormat::Json {
            let parsed_json: Result<Vec<serde_json::Value>, _> = serde_json::from_str(&rendered);
            assert!(parsed_json.is_ok());
            let Ok(arr) = parsed_json else {
                return;
            };
            assert_eq!(arr.len(), EXPECTED_BATCHED_ROW_COUNT);
            for item in &arr {
                for &col in LLAMA_BENCH_BATCHED_COLUMNS {
                    assert!(
                        item.get(col).is_some(),
                        "JSON object missing batched column {col}"
                    );
                }
            }
        }
    }
}
