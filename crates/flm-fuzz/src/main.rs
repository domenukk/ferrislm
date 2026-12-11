//! Coverage-guided `flm-fuzz` CLI runner (`L182.A`).
//!
//! Supports `cargo run -p flm-fuzz -- --iterations <N>` as well as
//! `flm-fuzz run <parser_test|parser_stream|box_containment|format_header|mcp_sse_wire|tool_call_grammar|all>`.
#![forbid(unsafe_code)]

use std::{collections::BTreeMap, env, fs, io::Write};

use flm_common::cache::PrefixCompatibilityKey;
use flm_fuzz::{
    CorpusGrowthReport, CoverageRecorder, DEFAULT_PARSER_STREAM_SEED,
    async_lifecycle_fuzz::run_libafl_async_lifecycle_fuzzer_with_growth, int_dot_fuzz_with_growth,
    l110_grammar_thinking_rollback::run_fuzz_l110_grammar_thinking_rollback_with_growth,
    l110_kv_shift_and_swa_ring::run_fuzz_l110_kv_shift_and_swa_ring_with_growth,
    l110_quant_simd_and_flash_attn::run_fuzz_l110_quant_simd_and_flash_attn_with_growth,
    linkifier_fuzz::run_libafl_linkifier_fuzzer_with_growth, parser_stream_fuzz_with_growth,
    run_all_l137_fuzz_harnesses, run_coverage_guided_bytes_campaign, run_flm_box_containment_fuzz,
    run_mcp_sse_wire_fuzz, run_safetensors_gguf_header_fuzz, run_tool_call_stream_grammar_fuzz,
};
use flm_runtime::prefix_cache::io;
use libafl::{executors::ExitKind, inputs::BytesInput};
use tempfile::tempdir;

const DEFAULT_CLI_ITERATIONS: usize = 64;
const LEGACY_SUBCOMMAND_ITERATIONS: usize = 256;
const PREFIX_FUZZ_SEED: u64 = 1337;
const USAGE_LINE: &str = "Usage: flm-fuzz [--iterations <N>] | flm-fuzz run <parser_test|parser_stream|box_containment|format_header|mcp_sse_wire|tool_call_grammar|all>\n";

fn classify_prefix_error(msg: &str) -> Option<usize> {
    if msg.contains("header length") || msg.contains("Header length") {
        Some(1)
    } else if msg.contains("Header extends beyond file") {
        Some(2)
    } else if msg.contains("Failed to parse safetensors header") {
        Some(3)
    } else if msg.contains("Header JSON is not an object") {
        Some(4)
    } else if msg.contains("Missing __metadata__") {
        Some(5)
    } else if msg.contains("length overflows usize") {
        Some(6)
    } else if msg.contains("Failed to read") {
        Some(7)
    } else if msg.contains("Tensor") {
        Some(8)
    } else if msg.contains("Payload") {
        Some(9)
    } else if msg.contains("safetensors") || msg.contains("Invalid") {
        Some(10)
    } else {
        None
    }
}

fn run_prefix_parser_campaign(
    iterations: usize,
) -> Result<CorpusGrowthReport, Box<dyn std::error::Error>> {
    let dir = tempdir()?;
    let path = dir.path().join("fuzz.flmprefix");
    let key = PrefixCompatibilityKey {
        checkpoint_id: "fuzz".into(),
        config_revision: "fuzz".into(),
        active_lora_map: BTreeMap::new(),
        quant_struct: "fuzz".into(),
        dtype_sizes: BTreeMap::new(),
        shader_revision_hash: "fuzz".into(),
    };

    let mut small_header = Vec::with_capacity(24);
    small_header.extend_from_slice(&2_u64.to_le_bytes());
    small_header.extend_from_slice(b"{}");

    let growth = run_coverage_guided_bytes_campaign(
        PREFIX_FUZZ_SEED,
        vec![
            BytesInput::new(vec![0_u8; 4]),
            BytesInput::new(small_header),
        ],
        iterations.max(16),
        |input: &BytesInput, cov: &CoverageRecorder| {
            let raw = input.as_ref();
            cov.record_value_bucket(
                1,
                match u64::try_from(raw.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                },
            );
            if let Err(write_err) = fs::write(&path, raw) {
                tracing::warn!(error = %write_err, "failed writing fuzz.flmprefix");
                return ExitKind::Ok;
            }
            match io::load_prefix_std(&path, &key) {
                Ok(_loaded) => {
                    cov.record_branch(2, 0);
                }
                Err(err) => {
                    let err_msg = err.to_string();
                    let arm = classify_prefix_error(&err_msg);
                    assert!(
                        arm.is_some(),
                        "Unexpected typed error during prefix fuzzing: {err_msg}"
                    );
                    cov.record_branch(
                        2,
                        match arm.as_ref() {
                            Some(&val) => val,
                            None => 11,
                        },
                    );
                }
            }
            ExitKind::Ok
        },
    )?;

    Ok(growth)
}

enum RunTarget {
    ParserTest,
    ParserStream,
    BoxContainment,
    FormatHeader,
    McpSseWire,
    ToolCallGrammar,
    All,
}

enum CliCommand {
    Help,
    RunNamed {
        target: RunTarget,
        iterations: usize,
    },
    RunSuite {
        iterations: usize,
    },
}

fn parse_run_target(name: &str) -> Result<RunTarget, String> {
    match name {
        "parser_test" => Ok(RunTarget::ParserTest),
        "parser_stream" => Ok(RunTarget::ParserStream),
        "box_containment" => Ok(RunTarget::BoxContainment),
        "format_header" => Ok(RunTarget::FormatHeader),
        "mcp_sse_wire" => Ok(RunTarget::McpSseWire),
        "tool_call_grammar" => Ok(RunTarget::ToolCallGrammar),
        "all" => Ok(RunTarget::All),
        other => Err(format!("unrecognized run target '{other}'")),
    }
}

fn parse_cli_args(args: &[String]) -> Result<CliCommand, String> {
    if args.len() <= 1 {
        return Ok(CliCommand::RunSuite {
            iterations: DEFAULT_CLI_ITERATIONS,
        });
    }
    if args.get(1).map(String::as_str) == Some("--help")
        || args.get(1).map(String::as_str) == Some("-h")
    {
        return Ok(CliCommand::Help);
    }
    if args.get(1).map(String::as_str) == Some("run") {
        let target_str = args
            .get(2)
            .map(String::as_str)
            .ok_or_else(|| "missing target after 'run'".to_owned())?;
        return Ok(CliCommand::RunNamed {
            target: parse_run_target(target_str)?,
            iterations: LEGACY_SUBCOMMAND_ITERATIONS,
        });
    }
    let mut idx = 1usize;
    let mut iterations = DEFAULT_CLI_ITERATIONS;
    while idx < args.len() {
        let flag = args.get(idx).map_or("", String::as_str);
        if flag == "--iterations" || flag == "-n" {
            let val_str = args
                .get(idx.saturating_add(1))
                .ok_or_else(|| "missing value after --iterations".to_owned())?;
            iterations = val_str
                .parse::<usize>()
                .map_err(|e| format!("invalid --iterations '{val_str}': {e}"))?;
            idx = idx.saturating_add(2);
        } else if let Some(num_str) = flag.strip_prefix("--iterations=") {
            iterations = num_str
                .parse::<usize>()
                .map_err(|e| format!("invalid --iterations '{num_str}': {e}"))?;
            idx = idx.saturating_add(1);
        } else {
            return Err(format!("unrecognized argument '{flag}'"));
        }
    }
    Ok(CliCommand::RunSuite {
        iterations: iterations.max(16),
    })
}

fn log_and_verify_growth(
    name: &str,
    growth: &CorpusGrowthReport,
    require_corpus_growth: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let line = format!(
        "[flm-fuzz] {name:<36} execs={:<5} edges={:<4} corpus={}->{} (+{})\n",
        growth.executions,
        growth.nonzero_map_edges,
        growth.initial_corpus_count,
        growth.final_corpus_count,
        growth.new_corpus_entries(),
    );
    std::io::stderr().write_all(line.as_bytes())?;
    if growth.nonzero_map_edges == 0 {
        return Err(format!("campaign `{name}` recorded zero coverage map edges").into());
    }
    if require_corpus_growth && !growth.corpus_grew() {
        return Err(format!(
            "campaign `{name}` did not grow corpus under MaxMapFeedback: {growth:?}"
        )
        .into());
    }
    Ok(())
}

fn run_named_target(target: &RunTarget, iters: usize) -> Result<(), Box<dyn std::error::Error>> {
    match target {
        RunTarget::ParserTest => {
            let growth = run_prefix_parser_campaign(iters)?;
            log_and_verify_growth("parser_test", &growth, true)?;
        }
        RunTarget::ParserStream => {
            let (_rep, growth) = parser_stream_fuzz_with_growth(iters, DEFAULT_PARSER_STREAM_SEED);
            log_and_verify_growth("parser_stream", &growth, true)?;
        }
        RunTarget::BoxContainment => {
            let rep = run_flm_box_containment_fuzz(0x182A_0001, iters)?;
            log_and_verify_growth("flm_box_containment[nautilus]", &rep.nautilus_growth, true)?;
            log_and_verify_growth("flm_box_containment[autarkie]", &rep.autarkie_growth, true)?;
        }
        RunTarget::FormatHeader => {
            let rep = run_safetensors_gguf_header_fuzz(0x182A_0002, iters)?;
            log_and_verify_growth("safetensors_gguf[autarkie]", &rep.autarkie_growth, true)?;
            log_and_verify_growth("safetensors_gguf[havoc]", &rep.havoc_growth, true)?;
        }
        RunTarget::McpSseWire => {
            let rep = run_mcp_sse_wire_fuzz(0x182A_0003, iters)?;
            log_and_verify_growth("mcp_sse_wire[mcp_nautilus]", &rep.mcp_nautilus_growth, true)?;
            log_and_verify_growth("mcp_sse_wire[sse_nautilus]", &rep.sse_nautilus_growth, true)?;
            log_and_verify_growth("mcp_sse_wire[havoc]", &rep.havoc_growth, true)?;
        }
        RunTarget::ToolCallGrammar => {
            let rep = run_tool_call_stream_grammar_fuzz(0x182A_0004, iters)?;
            log_and_verify_growth("tool_call_stream[nautilus]", &rep.nautilus_growth, true)?;
            log_and_verify_growth("tool_call_stream[autarkie]", &rep.autarkie_growth, true)?;
        }
        RunTarget::All => {
            run_full_coverage_suite(iters)?;
        }
    }
    Ok(())
}

fn run_full_coverage_suite(iterations: usize) -> Result<(), Box<dyn std::error::Error>> {
    let banner = format!(
        "Running coverage-guided LibAFL + Autarkie + Nautilus suite (25 campaigns, iterations={iterations})...\n"
    );
    std::io::stderr().write_all(banner.as_bytes())?;
    let require_growth = iterations >= 32;

    let prefix_growth = run_prefix_parser_campaign(iterations)?;
    log_and_verify_growth("prefix_cache_header", &prefix_growth, require_growth)?;

    let box_rep = run_flm_box_containment_fuzz(0x182A_0001, iterations)?;
    log_and_verify_growth(
        "flm_box_containment[nautilus]",
        &box_rep.nautilus_growth,
        require_growth,
    )?;
    log_and_verify_growth(
        "flm_box_containment[autarkie]",
        &box_rep.autarkie_growth,
        require_growth,
    )?;

    let st_rep = run_safetensors_gguf_header_fuzz(0x182A_0002, iterations)?;
    log_and_verify_growth(
        "safetensors_gguf[autarkie]",
        &st_rep.autarkie_growth,
        require_growth,
    )?;
    log_and_verify_growth(
        "safetensors_gguf[havoc]",
        &st_rep.havoc_growth,
        require_growth,
    )?;

    let wire_rep = run_mcp_sse_wire_fuzz(0x182A_0003, iterations)?;
    log_and_verify_growth(
        "mcp_sse_wire[mcp_nautilus]",
        &wire_rep.mcp_nautilus_growth,
        require_growth,
    )?;
    log_and_verify_growth(
        "mcp_sse_wire[sse_nautilus]",
        &wire_rep.sse_nautilus_growth,
        require_growth,
    )?;
    log_and_verify_growth(
        "mcp_sse_wire[havoc]",
        &wire_rep.havoc_growth,
        require_growth,
    )?;

    let tool_rep = run_tool_call_stream_grammar_fuzz(0x182A_0004, iterations)?;
    log_and_verify_growth(
        "tool_call_stream[nautilus]",
        &tool_rep.nautilus_growth,
        require_growth,
    )?;
    log_and_verify_growth(
        "tool_call_stream[autarkie]",
        &tool_rep.autarkie_growth,
        require_growth,
    )?;

    let (_async_rep, async_growth) =
        run_libafl_async_lifecycle_fuzzer_with_growth(0x182A_0005, iterations)?;
    log_and_verify_growth("async_lifecycle", &async_growth, require_growth)?;

    let (_n, l110_nautilus, l110_autarkie) =
        run_fuzz_l110_grammar_thinking_rollback_with_growth(0x182A_0006, iterations)?;
    log_and_verify_growth(
        "l110_thinking_rollback[nautilus]",
        &l110_nautilus,
        require_growth,
    )?;
    log_and_verify_growth(
        "l110_thinking_rollback[autarkie]",
        &l110_autarkie,
        require_growth,
    )?;

    let kv_growth = run_fuzz_l110_kv_shift_and_swa_ring_with_growth(0x182A_0007, iterations)?;
    log_and_verify_growth("l110_kv_shift_and_swa_ring", &kv_growth, require_growth)?;

    let quant_growth =
        run_fuzz_l110_quant_simd_and_flash_attn_with_growth(0x182A_0008, iterations)?;
    log_and_verify_growth("l110_quant_simd_flash_attn", &quant_growth, require_growth)?;

    let (_dot_rep, dot_growth) = int_dot_fuzz_with_growth(iterations);
    log_and_verify_growth("l141_int_dot_simd", &dot_growth, require_growth)?;

    let (_link_rep, link_growth) =
        run_libafl_linkifier_fuzzer_with_growth(0x182A_0009, iterations)?;
    log_and_verify_growth("linkifier_ast_idempotency", &link_growth, require_growth)?;

    let (_ps_rep, ps_growth) = parser_stream_fuzz_with_growth(iterations, 0x182A_000A);
    log_and_verify_growth("parser_stream_partitions", &ps_growth, require_growth)?;

    let l137_reports = run_all_l137_fuzz_harnesses(iterations);
    for (name, growth) in l137_reports.campaign_growths() {
        log_and_verify_growth(name, &growth, require_growth)?;
    }

    std::io::stderr()
        .write_all(b"[flm-fuzz] All 25 coverage-guided campaigns completed cleanly.\n")?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    match parse_cli_args(&args) {
        Ok(CliCommand::Help) => {
            std::io::stderr().write_all(USAGE_LINE.as_bytes())?;
            Ok(())
        }
        Ok(CliCommand::RunNamed { target, iterations }) => run_named_target(&target, iterations),
        Ok(CliCommand::RunSuite { iterations }) => run_full_coverage_suite(iterations),
        Err(msg) => {
            let formatted = format!("Error: {msg}\n{USAGE_LINE}");
            std::io::stderr().write_all(formatted.as_bytes())?;
            Err(msg.into())
        }
    }
}
