//! Canonical fit-flag parsing, validation, argv sanitization, and `--fit-print` execution
//! (`L140.A.3`, `L181.A`).

use std::{ffi::OsString, path::PathBuf, process::ExitCode};

use clap::Parser;
use flm_cli::cmd;

use crate::{Cli, Commands, RawCli, normalize_l131_argv, write_stderr_line};

const FLAG_FIT_PRINT: &str = "--fit-print";
const FLAG_FIT_PRINT_EQ: &str = "--fit-print=";
const DEFAULT_FIT_MODEL_DIR: &str = ".";

const RETIRED_FIT_FLAG_REPLACEMENTS: &[(&str, &str)] = &[
    ("--context-len", flm_config::schema::FLAG_FIT_CTX_SIZE),
    ("--max-context", flm_config::schema::FLAG_FIT_CTX_SIZE),
    ("--memory-ceiling", flm_config::schema::FLAG_FIT_MAX_RAM),
    ("--ram-limit", flm_config::schema::FLAG_FIT_MAX_RAM),
    (
        "--host-reserve",
        flm_config::schema::FLAG_FIT_LEAVE_FREE_RAM,
    ),
    ("--coexistence", flm_config::schema::FLAG_FIT_MEMORY_MODE),
    ("--prefill-chunk", flm_config::schema::FLAG_FIT_BATCH_SIZE),
    ("--draft", flm_config::schema::FLAG_FIT_MODEL_DRAFT),
];

/// Pre-clap fit flags (`--ctx-size`, `--batch-size`, `--model-draft`) extracted before argv
/// sanitization so normal `flm` execution captures them into `active_fit_overrides()`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct StrippedFitFlags {
    pub(crate) explicit_context: Option<usize>,
    pub(crate) explicit_batch: Option<usize>,
    pub(crate) draft_model: Option<PathBuf>,
}

pub(crate) fn is_passthrough_delimiter(arg: &str) -> bool {
    matches!(arg, "--" | "box" | "flm-box")
}

fn retired_fit_flag_diagnostic(arg: &str) -> Option<String> {
    for &(retired, canonical) in RETIRED_FIT_FLAG_REPLACEMENTS {
        if arg == retired
            || arg
                .strip_prefix(retired)
                .is_some_and(|rest| rest.starts_with('='))
        {
            return Some(format!(
                "retired fit flag `{retired}` is no longer supported; use `{canonical}` instead"
            ));
        }
    }
    None
}

pub(crate) fn find_retired_fit_flag_in_argv<I, S>(itr: I) -> Option<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    for (idx, raw) in itr.into_iter().enumerate() {
        let arg = raw.as_ref();
        if idx > 0 && is_passthrough_delimiter(arg) {
            break;
        }
        if idx > 0
            && let Some(diag) = retired_fit_flag_diagnostic(arg)
        {
            return Some(diag);
        }
    }
    None
}

pub(crate) fn detect_fit_print_flag() -> bool {
    for (idx, arg) in std::env::args().enumerate() {
        if idx > 0 && is_passthrough_delimiter(&arg) {
            return false;
        }
        if idx > 0 && (arg == FLAG_FIT_PRINT || arg.starts_with(FLAG_FIT_PRINT_EQ)) {
            return true;
        }
    }
    false
}

#[derive(Debug, PartialEq, Eq)]
struct FitPrintCliArgs {
    model_dir: PathBuf,
    is_json: bool,
    arch: Option<String>,
    backend: flm_cli::backend::BackendKind,
    explicit_context: Option<usize>,
    explicit_batch: Option<usize>,
    memory_ceiling: Option<String>,
    leave_free_ram: Option<String>,
    memory_mode: Option<flm_config::MemoryCoexistenceMode>,
    draft_model: Option<PathBuf>,
    store_dir: Option<PathBuf>,
}

fn match_fit_flag_value<'a>(
    args: &'a [String],
    idx: usize,
    flag: &str,
    flag_eq: &str,
) -> Result<Option<(&'a str, usize)>, String> {
    let Some(cur) = args.get(idx) else {
        return Ok(None);
    };
    if cur == flag {
        let val = args
            .get(idx + 1)
            .ok_or_else(|| format!("missing value for `{flag}`"))?;
        return Ok(Some((val.as_str(), 2)));
    }
    if let Some(val) = cur.strip_prefix(flag_eq) {
        if val.is_empty() {
            return Err(format!("empty value for `{flag}`"));
        }
        return Ok(Some((val, 1)));
    }
    Ok(None)
}

fn parse_positive_usize_fit_flag(raw: &str, flag: &str) -> Result<usize, String> {
    let parsed = raw
        .parse::<usize>()
        .map_err(|err| format!("invalid value `{raw}` for `{flag}`: {err}"))?;
    if parsed == 0 {
        return Err(format!("`{flag}` must be at least 1, got 0"));
    }
    Ok(parsed)
}

fn consume_stripped_fit_arg(
    args: &[String],
    idx: usize,
    explicit_context: &mut Option<usize>,
    explicit_batch: &mut Option<usize>,
    draft_model: &mut Option<PathBuf>,
) -> Result<Option<usize>, String> {
    if let Some((raw, step)) = match_fit_flag_value(
        args,
        idx,
        flm_config::schema::FLAG_FIT_CTX_SIZE,
        flm_config::schema::FLAG_FIT_CTX_SIZE_EQ,
    )? {
        *explicit_context = Some(parse_positive_usize_fit_flag(
            raw,
            flm_config::schema::FLAG_FIT_CTX_SIZE,
        )?);
        return Ok(Some(step));
    }
    if let Some((raw, step)) = match_fit_flag_value(
        args,
        idx,
        flm_config::schema::FLAG_FIT_BATCH_SIZE,
        flm_config::schema::FLAG_FIT_BATCH_SIZE_EQ,
    )? {
        *explicit_batch = Some(parse_positive_usize_fit_flag(
            raw,
            flm_config::schema::FLAG_FIT_BATCH_SIZE,
        )?);
        return Ok(Some(step));
    }
    if let Some((raw, step)) = match_fit_flag_value(
        args,
        idx,
        flm_config::schema::FLAG_FIT_MODEL_DRAFT,
        flm_config::schema::FLAG_FIT_MODEL_DRAFT_EQ,
    )? {
        *draft_model = Some(PathBuf::from(raw));
        return Ok(Some(step));
    }
    Ok(None)
}

/// Extracts and validates `--ctx-size`, `--batch-size`, and `--model-draft` from raw process argv
/// before [`sanitize_argv_for_clap`] removes them for `RawCli`.
pub(crate) fn extract_stripped_fit_flags_from_os(
    raw_args: &[OsString],
) -> Result<StrippedFitFlags, String> {
    let args: Vec<String> = raw_args
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let mut flags = StrippedFitFlags::default();
    let mut i = 1usize;
    while let Some(arg) = args.get(i) {
        if is_passthrough_delimiter(arg) {
            break;
        }
        if let Some(step) = consume_stripped_fit_arg(
            &args,
            i,
            &mut flags.explicit_context,
            &mut flags.explicit_batch,
            &mut flags.draft_model,
        )? {
            i += step;
            continue;
        }
        i += 1;
    }
    Ok(flags)
}

/// Resolves and installs process-wide [`flm_cli::backend::CliFitOverrides`] from `agent.toml`,
/// `FLM_*` environment variables, parsed [`Cli`] flags, and extracted [`StrippedFitFlags`].
pub(crate) fn apply_cli_fit_overrides_from_main(
    cli: &Cli,
    stripped: &StrippedFitFlags,
) -> Result<(), String> {
    let mut overrides = flm_cli::backend::seed_fit_overrides_from_config_and_env();
    if let Some(ctx) = stripped.explicit_context {
        overrides.explicit_context = Some(ctx);
    }
    if let Some(batch) = stripped.explicit_batch {
        overrides.explicit_batch = Some(batch);
    }
    if let Some(ref draft) = stripped.draft_model {
        overrides.draft_model = Some(draft.clone());
    }
    if let Some(ref max_ram) = cli.max_ram {
        overrides.memory_ceiling = Some(max_ram.clone());
    }
    if let Some(ref leave_free_ram) = cli.leave_free_ram {
        overrides.leave_free_ram = Some(leave_free_ram.clone());
    }
    if let Some(ref mode_str) = cli.memory_mode {
        let parsed = mode_str
            .parse::<flm_config::MemoryCoexistenceMode>()
            .map_err(|err| err.to_string())?;
        overrides.memory_mode = Some(parsed);
    }
    flm_cli::backend::set_cli_fit_overrides(Some(overrides));
    Ok(())
}

fn extract_model_dir_and_arch_from_raw_cli(raw: &RawCli) -> (PathBuf, Option<String>) {
    match raw.command {
        Some(
            Commands::Run {
                ref model_dir,
                ref arch,
                ..
            }
            | Commands::Serve {
                ref model_dir,
                ref arch,
                ..
            }
            | Commands::Chat {
                ref model_dir,
                ref arch,
                ..
            }
            | Commands::Agent {
                ref model_dir,
                ref arch,
                ..
            }
            | Commands::Inspect {
                ref model_dir,
                ref arch,
                ..
            }
            | Commands::Verify {
                ref model_dir,
                ref arch,
                ..
            },
        ) => (model_dir.clone(), arch.clone()),
        Some(Commands::Bench {
            ref model_dir,
            ref arch,
            ..
        }) => (
            model_dir
                .clone()
                .unwrap_or_else(|| PathBuf::from(DEFAULT_FIT_MODEL_DIR)),
            arch.clone(),
        ),
        None => (
            raw.prompt
                .as_deref()
                .map_or_else(|| PathBuf::from(DEFAULT_FIT_MODEL_DIR), PathBuf::from),
            None,
        ),
        Some(_) => (PathBuf::from(DEFAULT_FIT_MODEL_DIR), None),
    }
}

fn is_stripped_pre_clap_pair_flag(arg: &str) -> bool {
    matches!(
        arg,
        "--draft-max"
            | "--draft-min"
            | "--draft-p-min"
            | "--split-mode"
            | "--devices"
            | "--tensor-split"
            | "--node-name"
    )
}

fn is_stripped_pre_clap_single_flag(arg: &str) -> bool {
    arg.starts_with("--draft-max=")
        || arg.starts_with("--draft-min=")
        || arg.starts_with("--draft-p-min=")
        || arg.starts_with("--split-mode=")
        || arg.starts_with("--devices=")
        || arg.starts_with("--tensor-split=")
        || arg.starts_with("--node-name=")
        || arg == "--pair-listen"
        || arg.starts_with("--pair-listen=")
}

fn parse_fit_print_args(args: &[String]) -> Result<FitPrintCliArgs, String> {
    let mut explicit_context = None;
    let mut explicit_batch = None;
    let mut draft_model = None;
    let mut clap_argv = Vec::with_capacity(args.len().max(1));
    clap_argv.push(args.first().cloned().unwrap_or_else(|| "flm".to_owned()));

    let mut i = 1usize;
    while let Some(arg) = args.get(i) {
        if is_passthrough_delimiter(arg) {
            if let Some(tail) = args.get(i..) {
                clap_argv.extend_from_slice(tail);
            }
            break;
        }
        if let Some(diag) = retired_fit_flag_diagnostic(arg) {
            return Err(diag);
        }
        if arg == FLAG_FIT_PRINT {
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix(FLAG_FIT_PRINT_EQ) {
            if matches!(val, "true" | "1") {
                i += 1;
                continue;
            }
            return Err(format!("invalid value `{val}` for `{FLAG_FIT_PRINT}`"));
        }
        if let Some(step) = consume_stripped_fit_arg(
            args,
            i,
            &mut explicit_context,
            &mut explicit_batch,
            &mut draft_model,
        )? {
            i += step;
            continue;
        }
        if is_stripped_pre_clap_pair_flag(arg) {
            if args.get(i + 1).is_none() {
                return Err(format!("missing value for `{arg}`"));
            }
            i += 2;
            continue;
        }
        if is_stripped_pre_clap_single_flag(arg) {
            i += 1;
            continue;
        }
        clap_argv.push(arg.clone());
        i += 1;
    }

    let normalized = normalize_l131_argv(clap_argv);
    let raw = RawCli::try_parse_from(normalized).map_err(|err| err.to_string())?;
    let memory_mode = match raw.memory_mode {
        Some(ref mode_str) => Some(
            mode_str
                .parse::<flm_config::MemoryCoexistenceMode>()
                .map_err(|err| err.to_string())?,
        ),
        None => None,
    };
    let (model_dir, arch) = extract_model_dir_and_arch_from_raw_cli(&raw);
    let is_json = raw.json || matches!(raw.output_format, Some(cmd::chat::CliOutputFormat::Json));

    Ok(FitPrintCliArgs {
        model_dir,
        is_json,
        arch,
        backend: raw.backend,
        explicit_context,
        explicit_batch,
        memory_ceiling: raw.max_ram,
        leave_free_ram: raw.leave_free_ram,
        memory_mode,
        draft_model,
        store_dir: raw.store_dir,
    })
}

pub(crate) fn execute_fit_print_cli() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let parsed = match parse_fit_print_args(&args) {
        Ok(p) => p,
        Err(err) => {
            write_stderr_line(format_args!("Error: {err}"));
            return ExitCode::FAILURE;
        }
    };

    flm_config::set_cli_store_dir_override(parsed.store_dir.clone());
    if parsed.leave_free_ram.is_some() || parsed.memory_mode.is_some() {
        let mut overrides = flm_cli::backend::active_fit_overrides();
        if let Some(ref leave_free_ram) = parsed.leave_free_ram {
            overrides.leave_free_ram = Some(leave_free_ram.clone());
        }
        if let Some(mode) = parsed.memory_mode {
            overrides.memory_mode = Some(mode);
        }
        flm_cli::backend::set_cli_fit_overrides(Some(overrides));
    }

    flm_cli::output::init(false, parsed.is_json);

    let plan_res = flm_cli::backend::compute_fit_plan_for_model(
        &parsed.model_dir,
        parsed.arch.as_deref(),
        parsed.backend,
        parsed.explicit_context,
        parsed.explicit_batch,
        parsed.memory_ceiling.as_deref(),
        parsed.draft_model.as_deref(),
    );

    match plan_res {
        Ok((plan, _spec)) => {
            if parsed.is_json {
                flm_cli::out_json!(&plan);
            } else {
                flm_cli::out_println!("{}", cmd::doctor::format_doctor_fit_plan(&plan));
            }
            ExitCode::SUCCESS
        }
        Err(err) => {
            write_stderr_line(format_args!("Error: {err}"));
            ExitCode::FAILURE
        }
    }
}

pub(crate) fn sanitize_argv_for_clap<I, T>(itr: I) -> Vec<OsString>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString>,
{
    let raw: Vec<OsString> = itr.into_iter().map(Into::into).collect();
    let mut out = Vec::with_capacity(raw.len() + 1);
    let mut i = 0usize;
    while let Some(raw_arg) = raw.get(i) {
        let s = raw_arg.to_string_lossy();
        if i > 0 && (s == "--" || s == "box" || s == "flm-box") {
            out.push(raw_arg.clone());
            i += 1;
            if s == "box" || s == "flm-box" {
                while let Some(opt_arg) = raw.get(i) {
                    let os = opt_arg.to_string_lossy();
                    if os == "--json" || os == "--quiet" || os == "-q" {
                        out.push(opt_arg.clone());
                        i += 1;
                    } else {
                        break;
                    }
                }
                if let Some(next_os) = raw.get(i) {
                    let next_s = next_os.to_string_lossy();
                    let is_single_help =
                        raw.len() == i + 1 && (next_s == "-h" || next_s == "--help");
                    if next_s != "--" && !is_single_help {
                        out.push(OsString::from("--"));
                    }
                }
            }
            while let Some(rem) = raw.get(i) {
                out.push(rem.clone());
                i += 1;
            }
            break;
        }
        if s == flm_config::schema::FLAG_FIT_CTX_SIZE
            || s == flm_config::schema::FLAG_FIT_BATCH_SIZE
            || s == flm_config::schema::FLAG_FIT_MODEL_DRAFT
            || s == "--draft-max"
            || s == "--draft-min"
            || s == "--draft-p-min"
            || s == "--split-mode"
            || s == "--devices"
            || s == "--tensor-split"
            || s == "--node-name"
        {
            i += 2;
            continue;
        }
        if s.starts_with(flm_config::schema::FLAG_FIT_CTX_SIZE_EQ)
            || s.starts_with(flm_config::schema::FLAG_FIT_BATCH_SIZE_EQ)
            || s.starts_with(flm_config::schema::FLAG_FIT_MODEL_DRAFT_EQ)
            || s.starts_with("--draft-max=")
            || s.starts_with("--draft-min=")
            || s.starts_with("--draft-p-min=")
            || s.starts_with("--split-mode=")
            || s.starts_with("--devices=")
            || s.starts_with("--tensor-split=")
            || s.starts_with("--node-name=")
            || s == "--pair-listen"
            || s.starts_with("--pair-listen=")
            || s == "--fit-print"
            || s.starts_with("--fit-print=")
        {
            i += 1;
            continue;
        }
        out.push(raw_arg.clone());
        i += 1;
    }
    out
}
