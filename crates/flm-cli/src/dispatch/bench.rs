//! Benchmark subcommand dispatch extracted from `dispatch/mod.rs` (`L85.D.2`, `L195.C`, `L202`).

use std::path::{Path, PathBuf};

use flm_cli::{backend::BackendKind, cmd};
use flm_common::Result;

use crate::{BenchSubcommand, Commands};

const STREAM_MODE_REPLACE: &str = "replace";
const STREAM_MODE_RESIDENT: &str = "resident";
const STREAM_MODE_VERIFY: &str = "verify";
const STREAM_MODE_SOFT_MISS: &str = "soft-miss";
const STREAM_MODE_SOFT_MISS_UNDERSCORE: &str = "soft_miss";
const STREAM_MODE_SOFT_MISS_COMPACT: &str = "softmiss";

#[derive(Debug)]
struct BenchDispatchArgs {
    model_dir: PathBuf,
    arch: Option<String>,
    tokens: usize,
    warmup_tokens: usize,
    profile_tokens: usize,
    drop_page_cache: bool,
    prompt: Option<String>,
    baseline: Option<PathBuf>,
    output_markdown: Option<PathBuf>,
    generate_baseline: Option<PathBuf>,
    community_json: Option<PathBuf>,
    json: bool,
    backend: BackendKind,
    no_prerouter: bool,
    slots: Option<usize>,
    cold_cache: bool,
    stream_mode: Option<flm_stream::StreamMode>,
    prefill_ondemand: bool,
    llama_bench: cmd::bench::LlamaBenchFlags,
}

struct BenchSubcommandFlags {
    cold_cache: bool,
    output_markdown: Option<PathBuf>,
    browser: bool,
    direct_io: bool,
    model_dir: Option<PathBuf>,
    slots: Option<usize>,
    backend: BackendKind,
}

struct BenchExtraFlags {
    browser: bool,
    direct_io: bool,
    stream_mode: Option<String>,
}

/// Returns `true` when `model_dir` uses a dedicated native benchmark runner (`Strata` or `Inkling`)
/// that consumes `--pp` / `--tg` directly and must bypass generic `dispatch_llama_bench_entry`.
fn should_bypass_generic_llama_bench(model_dir: Option<&Path>) -> bool {
    model_dir.is_some_and(|dir| {
        cmd::strata_cmd::is_strata_pack(dir) || cmd::inkling_cmd::is_inkling_model(dir)
    })
}

fn dispatch_bench(args: &BenchDispatchArgs) -> Result<()> {
    let opts = cmd::BenchOptions {
        model_dir: &args.model_dir,
        arch: args.arch.as_deref(),
        tokens: args.tokens,
        warmup_tokens: args.warmup_tokens,
        profile_tokens: args.profile_tokens,
        drop_page_cache: args.drop_page_cache,
        prompt: args.prompt.as_deref(),
        json_output: args.json,
        baseline_path: args.baseline.as_deref(),
        output_markdown: args.output_markdown.as_deref(),
        generate_baseline: args.generate_baseline.as_deref(),
        community_json: args.community_json.as_deref(),
        backend: args.backend,
        no_prerouter: args.no_prerouter,
        slots: args.slots,
        cold_cache: args.cold_cache,
        stream_mode: args.stream_mode,
        prefill_ondemand: args.prefill_ondemand,
    };
    if cmd::strata_cmd::is_strata_pack(&args.model_dir) {
        return cmd::strata_cmd::run_strata_bench_with_sweep(&opts, &args.llama_bench);
    }
    if cmd::inkling_cmd::is_inkling_model(&args.model_dir) {
        let report = cmd::inkling_cmd::run_inkling_benchmark_with_sweep(&opts, &args.llama_bench)?;
        tracing::debug!(
            prefill_tps = report.prefill_tok_per_sec,
            decode_tps = report.decode_tok_per_sec,
            "Inkling benchmark completed successfully"
        );
        return Ok(());
    }
    let report = cmd::run_bench_with_options(&opts)?;
    tracing::debug!(
        prefill_tps = report.prefill_tok_per_sec,
        decode_tps = report.decode_tok_per_sec,
        "Benchmark completed successfully"
    );
    Ok(())
}

fn run_moe_prefetch_bench_subcommand(
    opts: &cmd::MoePrefetchBenchOptions,
    backend: BackendKind,
) -> Result<()> {
    let report = cmd::run_moe_prefetch_benchmark_with_backend(opts, backend)?;
    if opts.json {
        flm_cli::out_json!(&report);
    } else {
        let md_text = cmd::format_moe_prefetch_markdown(&report);
        flm_cli::out_println!("{md_text}");
    }
    Ok(())
}

fn run_and_print_browser_bench(opts: &cmd::BrowserBenchOptions) -> Result<()> {
    let report = cmd::run_browser_benchmark(opts)?;
    if opts.json {
        flm_cli::out_json!(&report);
    } else {
        flm_cli::out_println!("{}", report.to_terminal());
    }
    Ok(())
}

fn dispatch_bench_subcommand(
    subcommand: Option<BenchSubcommand>,
    flags: BenchSubcommandFlags,
    json: bool,
) -> Result<Option<()>> {
    match subcommand {
        Some(BenchSubcommand::Ops(ref args)) => {
            let device = flm_cli::backend::init_context(flags.backend)?;
            cmd::bench::run_bench_ops(args, &device)?;
            return Ok(Some(()));
        }
        Some(BenchSubcommand::KvCache(ref args)) => {
            let report = cmd::run_bench_kv_cache(args, flags.backend, json)?;
            tracing::trace!(?report, "completed bench kv-cache");
            return Ok(Some(()));
        }
        Some(BenchSubcommand::Ttft(ref args)) => {
            let report = cmd::run_bench_ttft(args, json)?;
            tracing::trace!(?report, "completed bench ttft");
            return Ok(Some(()));
        }
        Some(BenchSubcommand::Tiers(ref args)) => {
            let report = cmd::run_bench_tiers(args, flags.backend, json)?;
            tracing::trace!(?report, "completed bench tiers");
            return Ok(Some(()));
        }
        Some(BenchSubcommand::Vision(ref args)) => {
            let report = cmd::run_bench_vision(args, flags.backend, json)?;
            tracing::trace!(?report, "completed bench vision");
            return Ok(Some(()));
        }
        Some(BenchSubcommand::StreamMoe(ref args)) => {
            let report = cmd::run_bench_stream_moe(args, flags.backend, json)?;
            tracing::trace!(?report, "completed bench stream_moe");
            return Ok(Some(()));
        }
        Some(BenchSubcommand::Scheduler(ref args)) => {
            let report = cmd::run_bench_scheduler(args, flags.backend, json)?;
            tracing::trace!(?report, "completed bench scheduler");
            return Ok(Some(()));
        }
        Some(BenchSubcommand::MoePrefetch {
            model_dir: sub_model_dir,
            cold_cache: sub_cold,
            slot_budget_mb,
            tokens: sub_tokens,
            allow_synthetic,
        }) => {
            let resolved_dir = match sub_model_dir {
                Some(d) => d,
                None => flm_cli::backend::auto_pick_installed_model_dir().ok_or_else(|| {
                    flm_common::Error::Config(
                        "`flm bench moe-prefetch` requires `--model <MODEL_DIR>` when no model is installed locally".to_owned(),
                    )
                })?,
            };
            let slot_budgets = match slot_budget_mb {
                Some(mb) => vec![flm_runtime::slot_budget_from_mib(mb)],
                None => cmd::DEFAULT_MOE_PREFETCH_SLOT_BUDGETS.to_vec(),
            };
            return run_moe_prefetch_bench_subcommand(
                &cmd::MoePrefetchBenchOptions {
                    model_dir: resolved_dir,
                    cold_cache: sub_cold || flags.cold_cache,
                    slot_budgets,
                    decode_steps: sub_tokens,
                    json,
                    allow_synthetic,
                },
                flags.backend,
            )
            .map(Some);
        }
        Some(BenchSubcommand::Browser {
            model_dir: sub_model_dir,
            command_override,
            browser: sub_browser,
            adapter: sub_adapter,
            workload: sub_workload,
            live_probe,
            slots: sub_slots,
            allow_synthetic,
        }) => {
            let resolved_model_dir = match sub_model_dir.or_else(|| flags.model_dir.clone()) {
                Some(d) => Some(d),
                None if !allow_synthetic && sub_workload == cmd::DEFAULT_BROWSER_WORKLOAD => {
                    flm_cli::backend::auto_pick_installed_model_dir()
                }
                None => None,
            };
            let slot_budget = match sub_slots.or(flags.slots) {
                Some(s) => s,
                None => cmd::DEFAULT_BROWSER_SLOT_BUDGET,
            };
            return run_and_print_browser_bench(&cmd::BrowserBenchOptions {
                command: command_override,
                browser: Some(sub_browser),
                adapter: Some(sub_adapter),
                workload: Some(sub_workload),
                model_dir: resolved_model_dir,
                output_markdown: flags.output_markdown,
                live_probe,
                json,
                slot_budget,
                allow_synthetic,
            })
            .map(Some);
        }
        None => {}
    }
    if flags.browser {
        let slot_budget = match flags.slots {
            Some(s) => s,
            None => cmd::DEFAULT_BROWSER_SLOT_BUDGET,
        };
        return run_and_print_browser_bench(&cmd::BrowserBenchOptions {
            command: None,
            browser: None,
            adapter: None,
            workload: None,
            model_dir: flags
                .model_dir
                .clone()
                .or_else(flm_cli::backend::auto_pick_installed_model_dir),
            output_markdown: flags.output_markdown,
            live_probe: false,
            json,
            slot_budget,
            allow_synthetic: false,
        })
        .map(Some);
    }
    if flags.direct_io {
        cmd::run_direct_io_bench_cli(
            flags.model_dir.as_deref(),
            flags.output_markdown.as_deref(),
            json,
        )?;
        return Ok(Some(()));
    }
    Ok(None)
}

pub(super) fn dispatch_bench_command(
    cmd: Commands,
    json: bool,
    backend: BackendKind,
    no_prerouter: bool,
    prefill_ondemand: bool,
) -> Result<()> {
    let Commands::Bench {
        subcommand,
        model_dir,
        arch,
        tokens,
        warmup_tokens,
        profile_tokens,
        drop_page_cache,
        prompt,
        baseline,
        output_markdown,
        generate_baseline,
        community_json,
        slots,
        cold_cache,
        stream_mode,
        browser,
        direct_io,
        llama_bench,
    } = cmd
    else {
        return Err(flm_common::Error::Config(
            "Expected Commands::Bench in dispatch_bench_command".to_owned(),
        ));
    };
    dispatch_bench_arm(
        subcommand,
        BenchDispatchArgs {
            model_dir: model_dir.unwrap_or_else(PathBuf::new),
            arch,
            tokens,
            warmup_tokens,
            profile_tokens,
            drop_page_cache,
            prompt,
            baseline,
            output_markdown,
            generate_baseline,
            community_json,
            json,
            backend,
            no_prerouter,
            slots,
            cold_cache,
            stream_mode: None,
            prefill_ondemand,
            llama_bench: *llama_bench,
        },
        &BenchExtraFlags {
            browser,
            direct_io,
            stream_mode,
        },
    )
}

fn dispatch_bench_arm(
    subcommand: Option<BenchSubcommand>,
    mut args: BenchDispatchArgs,
    extra: &BenchExtraFlags,
) -> Result<()> {
    let opt_model_dir = (!args.model_dir.as_os_str().is_empty()).then(|| args.model_dir.clone());
    if dispatch_bench_subcommand(
        subcommand,
        BenchSubcommandFlags {
            cold_cache: args.cold_cache,
            output_markdown: args.output_markdown.clone(),
            browser: extra.browser,
            direct_io: extra.direct_io,
            model_dir: opt_model_dir.clone(),
            slots: args.slots,
            backend: args.backend,
        },
        args.json,
    )?
    .is_some()
    {
        return Ok(());
    }
    if cmd::bench::dispatch_cpu_bench_entry(std::env::args(), opt_model_dir.as_deref(), args.json)?
        .is_some()
    {
        return Ok(());
    }
    if !should_bypass_generic_llama_bench(opt_model_dir.as_deref())
        && cmd::bench::dispatch_llama_bench_entry(
            args.llama_bench.to_raw_args(opt_model_dir.as_deref()),
            opt_model_dir.as_deref(),
            args.arch.as_deref(),
            args.backend,
            args.no_prerouter,
            args.slots,
            args.json,
        )?
        .is_some()
    {
        return Ok(());
    }
    let resolved_model_dir = opt_model_dir.ok_or_else(|| {
        flm_common::Error::Config(
            "missing <MODEL_DIR> for `flm bench` (or use `flm bench browser` / `flm bench moe-prefetch --cold-cache`)".to_owned(),
        )
    })?;
    args.model_dir = resolved_model_dir;
    args.stream_mode = match extra.stream_mode.as_deref() {
        Some(STREAM_MODE_REPLACE) => Some(flm_stream::StreamMode::Replace),
        Some(STREAM_MODE_RESIDENT) => Some(flm_stream::StreamMode::Resident),
        Some(STREAM_MODE_VERIFY) => Some(flm_stream::StreamMode::Verify),
        Some(
            STREAM_MODE_SOFT_MISS
            | STREAM_MODE_SOFT_MISS_UNDERSCORE
            | STREAM_MODE_SOFT_MISS_COMPACT,
        ) => Some(flm_stream::StreamMode::SoftMiss),
        Some(other) => {
            return Err(flm_common::Error::Config(format!(
                "unknown stream mode '{other}'; valid options are '{STREAM_MODE_VERIFY}', '{STREAM_MODE_REPLACE}', '{STREAM_MODE_RESIDENT}', '{STREAM_MODE_SOFT_MISS}'"
            )));
        }
        None => None,
    };
    dispatch_bench(&args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cli;

    #[test]
    fn inkling_safetensors_dir_bypasses_generic_llama_bench_and_parses_pp_tg() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = r#"{
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForCausalLM"],
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "vocab_size": 256
        }"#;
        std::fs::write(tmp.path().join("config.json"), cfg).expect("write config.json");
        std::fs::write(tmp.path().join("model.safetensors"), b"stub").expect("write stub");

        assert!(cmd::inkling_cmd::is_inkling_model(tmp.path()));
        assert!(
            should_bypass_generic_llama_bench(Some(tmp.path())),
            "Inkling checkpoints must bypass generic dispatch_llama_bench_entry"
        );

        let parsed = Cli::try_parse_from([
            "flm",
            "bench",
            &tmp.path().display().to_string(),
            "--pp",
            "512",
            "--tg",
            "64",
            "--json",
        ])
        .expect("`flm bench <inkling_dir> --pp 512 --tg 64 --json` must parse");
        assert!(parsed.json);
        match parsed.command {
            Commands::Bench {
                model_dir,
                llama_bench,
                ..
            } => {
                assert_eq!(model_dir.as_deref(), Some(tmp.path()));
                assert_eq!(llama_bench.pp.as_deref(), Some("512"));
                assert_eq!(llama_bench.tg.as_deref(), Some("64"));
            }
            other => panic!("expected Commands::Bench, got {other:?}"),
        }
    }
}
