//! Unified Command-Line Interface & Server Entry Point for ferrisLM.
#![forbid(unsafe_code)]

use std::{path::PathBuf, process::ExitCode};

use clap::Parser;
use flm_cli::cmd;

mod cli_args;
pub(crate) use cli_args::{Cli, RawCli, normalize_l131_argv};
mod cli_commands;
pub(crate) use cli_commands::{BenchSubcommand, Commands};

mod dispatch;
mod dispatch_interactive;
mod fit_flags;

use dispatch::dispatch_command;
use fit_flags::{
    apply_cli_fit_overrides_from_main, detect_fit_print_flag, execute_fit_print_cli,
    extract_stripped_fit_flags_from_os, find_retired_fit_flag_in_argv, sanitize_argv_for_clap,
};

pub(crate) fn write_stderr_line(args: std::fmt::Arguments<'_>) {
    use std::io::Write;
    let mut stderr = std::io::stderr().lock();
    if let Err(err) = stderr
        .write_fmt(args)
        .and_then(|()| stderr.write_all(b"\n"))
    {
        tracing::trace!("failed writing to stderr: {err}");
    }
}

#[derive(Debug, serde::Serialize)]
struct RepackInPlaceCliReceipt<'a> {
    file_bytes: u64,
    peak_wal_bytes: u64,
    peak_total_disk_bytes: u64,
    peak_disk_overhead_ratio: f64,
    layers_repacked: usize,
    cycles_executed: usize,
    recovered_from_wal: bool,
    sha256_hex: &'a str,
}

/// Execute `flm repack --in-place <path>` using [`flm_safetensors::repack_safetensors_in_place`] (`L103.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if in-place repacking fails.
pub fn run_repack_in_place_cli(
    path: &std::path::Path,
    json_output: bool,
) -> flm_common::Result<flm_safetensors::RepackInPlaceReceipt> {
    let target = if path.is_dir() {
        path.join(flm_safetensors::FILE_MODEL_SAFETENSORS)
    } else {
        path.to_path_buf()
    };
    let receipt = flm_safetensors::repack_safetensors_in_place(&target)?;
    if json_output {
        flm_cli::out_json!(&RepackInPlaceCliReceipt {
            file_bytes: receipt.file_bytes,
            peak_wal_bytes: receipt.peak_wal_bytes,
            peak_total_disk_bytes: receipt.peak_total_disk_bytes,
            peak_disk_overhead_ratio: receipt.peak_disk_overhead_ratio,
            layers_repacked: receipt.layers_repacked,
            cycles_executed: receipt.cycles_executed,
            recovered_from_wal: receipt.recovered_from_wal,
            sha256_hex: &receipt.sha256_hex,
        });
    } else {
        flm_cli::out_println!(
            "Repacked {} in-place ({} layers, peak disk ratio {:.4}x, sha256={})",
            target.display(),
            receipt.layers_repacked,
            receipt.peak_disk_overhead_ratio,
            receipt.sha256_hex
        );
    }
    Ok(receipt)
}

fn result_to_exit_code(res: flm_common::Result<()>) -> ExitCode {
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            write_stderr_line(format_args!("Error: {err}"));
            ExitCode::FAILURE
        }
    }
}

fn try_dispatch_early_command(cli: &Cli) -> Option<ExitCode> {
    match cli.command {
        Commands::Acp(ref acp_args) => {
            Some(result_to_exit_code(cmd::chat::acp::run_acp_stdio(acp_args)))
        }
        Commands::Pr(ref pr_args) => Some(result_to_exit_code(
            cmd::chat::pr_github::run_pr_cli(pr_args, cli.json).map(|r| {
                tracing::debug!(pr = r.pr_number, "PR command complete");
            }),
        )),
        Commands::Github(ref gh_args) => Some(result_to_exit_code(
            cmd::chat::pr_github::run_github_cli(gh_args, cli.json).map(|r| {
                tracing::debug!(event = %r.event_name, "GitHub command complete");
            }),
        )),
        Commands::McpAuth(ref auth_args) => Some(result_to_exit_code(
            cmd::chat::mcp_cli::run_mcp_auth_command(auth_args, cli.json).map(|r| {
                tracing::debug!(server = %r.server, "MCP auth complete");
            }),
        )),
        Commands::McpTunnelConnect(ref args) => Some(result_to_exit_code(
            cmd::mcp::client::run_mcp_tunnel_connect(
                &args.hub_url,
                &args.token,
                &args.node_slug,
                args.max_polls,
            )
            .map(|n| tracing::debug!(serviced = n, "MCP tunnel-connect complete")),
        )),
        Commands::Ngram(ref ngram_args) => {
            Some(result_to_exit_code(cmd::run_ngram_command(ngram_args)))
        }
        _ => None,
    }
}

fn try_intercept_tts_cli() -> Option<ExitCode> {
    let args: Vec<String> = std::env::args().collect();
    let sub = args.get(1).map(String::as_str)?;
    if !matches!(sub, "tts" | "speech") {
        return None;
    }
    let mut voice = String::from("alba");
    let mut out_path: Option<PathBuf> = None;
    let mut model_dir: Option<PathBuf> = None;
    let mut text_parts: Vec<String> = Vec::new();
    let mut i = 2usize;
    while let Some(arg) = args.get(i) {
        if let Some(v) = arg
            .strip_prefix("--voice=")
            .or_else(|| arg.strip_prefix("-v="))
        {
            v.clone_into(&mut voice);
        } else if (arg == "--voice" || arg == "-v")
            && let Some(next) = args.get(i + 1)
        {
            voice.clone_from(next);
            i += 1;
        } else if let Some(o) = arg
            .strip_prefix("--output=")
            .or_else(|| arg.strip_prefix("-o="))
        {
            out_path = Some(PathBuf::from(o));
        } else if (arg == "--output" || arg == "-o")
            && let Some(next) = args.get(i + 1)
        {
            out_path = Some(PathBuf::from(next));
            i += 1;
        } else if let Some(m) = arg
            .strip_prefix("--model=")
            .or_else(|| arg.strip_prefix("-m="))
        {
            model_dir = Some(PathBuf::from(m));
        } else if (arg == "--model" || arg == "-m")
            && let Some(next) = args.get(i + 1)
        {
            model_dir = Some(PathBuf::from(next));
            i += 1;
        } else if !arg.starts_with('-') {
            text_parts.push(arg.clone());
        }
        i += 1;
    }
    let text = text_parts.join(" ");
    let Some(dst) = out_path else {
        write_stderr_line(format_args!("Error: `flm tts` requires `-o <output.wav>`"));
        return Some(ExitCode::FAILURE);
    };
    let model_opt = if let Some(ref dir) = model_dir {
        match flm_model::PocketTtsModel::load_from_dir(dir) {
            Ok(m) => Some(std::sync::Arc::new(m)),
            Err(err) => {
                write_stderr_line(format_args!(
                    "Error loading PocketTTS from {}: {err}",
                    dir.display()
                ));
                return Some(ExitCode::FAILURE);
            }
        }
    } else {
        flm_model::PocketTtsModel::global_or_load_default()
    };
    let Some(model) = model_opt else {
        write_stderr_line(format_args!(
            "Error: offline PocketTTS model not found in `models/pocket-tts`"
        ));
        return Some(ExitCode::FAILURE);
    };
    let pcm = model.synthesize(&text, &voice);
    if pcm.is_empty() {
        write_stderr_line(format_args!("Error: PocketTTS produced empty audio"));
        return Some(ExitCode::FAILURE);
    }
    let sr = model.sample_rate_hz();
    let wav = match flm_model::encode_wav_pcm16_mono(&pcm, sr) {
        Ok(bytes) => bytes,
        Err(err) => {
            write_stderr_line(format_args!("Error: {err}"));
            return Some(ExitCode::FAILURE);
        }
    };
    if let Err(err) = std::fs::write(&dst, &wav) {
        write_stderr_line(format_args!("Error writing WAV {}: {err}", dst.display()));
        return Some(ExitCode::FAILURE);
    }
    Some(ExitCode::SUCCESS)
}

fn try_run_pre_clap_intercepts() -> Option<ExitCode> {
    if let Some(code) = try_intercept_tts_cli() {
        return Some(code);
    }
    if let Some(code) = flm_box::try_intercept_multicall_from_env() {
        return Some(if code == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(u8::try_from(code).unwrap_or(1))
        });
    }

    if detect_fit_print_flag() {
        return Some(execute_fit_print_cli());
    }

    match cmd::bench::dispatch_cpu_bench_entry(
        std::env::args(),
        None,
        std::env::args().any(|a| a == "--json"),
    ) {
        Ok(Some(_report)) => return Some(ExitCode::SUCCESS),
        Ok(None) => {}
        Err(err) => {
            write_stderr_line(format_args!("Error: {err}"));
            return Some(ExitCode::FAILURE);
        }
    }

    match dispatch::dispatch_cluster_or_pair_from_env() {
        Ok(Some(())) => Some(ExitCode::SUCCESS),
        Ok(None) => None,
        Err(err) => {
            write_stderr_line(format_args!("Error: {err}"));
            Some(ExitCode::FAILURE)
        }
    }
}

fn try_dispatch_special_cli_commands(cli: &mut Cli) -> Option<ExitCode> {
    if cli.in_place
        && let Commands::Repack { ref dir } = cli.command
    {
        return Some(match run_repack_in_place_cli(dir, cli.json) {
            Ok(receipt) => {
                tracing::debug!(layers = receipt.layers_repacked, "Repack complete");
                ExitCode::SUCCESS
            }
            Err(err) => {
                write_stderr_line(format_args!("Error: {err}"));
                ExitCode::FAILURE
            }
        });
    }

    if let Commands::Search(ref search_args) = cli.command {
        let dl_args = cmd::download::DownloadCliArgs {
            source: None,
            search: Some(search_args.query.clone().unwrap_or_else(String::new)),
            size: Some(search_args.size.clone()),
            modality: Some(search_args.modality.clone()),
            sort: Some(search_args.sort.clone()),
            ram_budget: search_args.ram_budget.clone(),
            cluster_nodes: search_args.cluster_nodes,
            trending: false,
            latest: false,
            limit: search_args.limit,
            install_first: false,
            stream_transpose: false,
            models_dir: PathBuf::from("models"),
            folder: None,
            revision: None,
            token_env: None,
            token: None,
            mirror: None,
            layers: None,
            shard_role: None,
        };
        return Some(result_to_exit_code(
            cmd::download::run_download_cli(&dl_args, cli.json).map(|_outcome| ()),
        ));
    }

    if let Commands::DownloadHub(ref dl_args) = cli.command {
        if !dl_args.has_discovery_flags()
            && let Some(source) = dl_args
                .source
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            cli.command = Commands::Download {
                source: source.to_owned(),
                models_dir: dl_args.models_dir.clone(),
                folder: dl_args.folder.clone(),
                revision: dl_args.revision.clone(),
                token_env: dl_args.token_env.clone(),
                token: dl_args.token.clone(),
                mirror: dl_args.mirror.clone(),
                stream_transpose: dl_args.stream_transpose,
                layers: dl_args.layers.clone(),
                shard_role: dl_args.shard_role.clone(),
                ple_layers: dl_args.ple_layers.clone(),
                peer_cache: dl_args.peer_cache.clone(),
                peer_cache_token_env: dl_args.peer_cache_token_env.clone(),
                peer_cache_token: dl_args.peer_cache_token.clone(),
            };
        } else {
            return Some(result_to_exit_code(
                cmd::download::run_download_hub_cli(dl_args, cli.json).map(|_outcome| ()),
            ));
        }
    }

    if let Some(exit_code) = try_dispatch_early_command(cli) {
        return Some(exit_code);
    }

    if let Commands::Attach { ref run_id } = cli.command
        && (run_id.starts_with("http://")
            || run_id.starts_with("https://")
            || run_id.starts_with("ws://")
            || run_id.starts_with("wss://"))
    {
        let mut launch_opts = cli.to_launch_options(None);
        launch_opts.attach_url = Some(run_id.clone());
        return Some(result_to_exit_code(
            cmd::chat::run_remote_attach_session(run_id, &launch_opts, cli.json).map(|_outcome| ()),
        ));
    }

    None
}

fn is_run_without_checkpoint(cli: &Cli) -> bool {
    matches!(
        cli.command,
        Commands::Run { ref model_dir, .. }
            if model_dir == std::path::Path::new(".") && !cmd::init::is_local_checkpoint_path(model_dir)
    )
}

fn should_read_stdin_for_headless_pipe(cli: &Cli, stdin_is_tty: bool) -> bool {
    !stdin_is_tty && (cli.zero_arg_entry || is_run_without_checkpoint(cli))
}

fn try_execute_headless_pipe_entry(cli: &Cli) -> Option<ExitCode> {
    let stdin_is_tty = std::io::IsTerminal::is_terminal(&std::io::stdin());
    let run_without_checkpoint = is_run_without_checkpoint(cli);
    let piped_stdin_buf = if should_read_stdin_for_headless_pipe(cli, stdin_is_tty) {
        let stdin = std::io::stdin();
        match cmd::agent::read_bounded_utf8(stdin.lock(), cmd::agent::MAX_PIPED_STDIN_BYTES) {
            Ok(text) => text,
            Err(e) => {
                tracing::debug!("Failed reading piped stdin: {e}");
                String::new()
            }
        }
    } else {
        String::new()
    };

    if (cli.zero_arg_entry
        && (!stdin_is_tty
            || cli.headless_ci.print_mode
            || cli.output_format.is_some()
            || cli.slash_command.is_some()
            || cli.initial_prompt.is_some()))
        || (run_without_checkpoint && (cli.output_format.is_some() || !piped_stdin_buf.is_empty()))
    {
        let prompt_str = match &cli.command {
            Commands::Run { prompt, .. } if !prompt.is_empty() => Some(prompt.as_str()),
            _ => cli.initial_prompt.as_deref(),
        };
        let fmt = cli.output_format.unwrap_or(if cli.json {
            cmd::chat::CliOutputFormat::Json
        } else {
            cmd::chat::CliOutputFormat::Text
        });
        let launch_opts = cli.to_launch_options(Some(piped_stdin_buf.clone()));
        return Some(result_to_exit_code(
            cmd::chat::execute_headless_pipe_turn(prompt_str, &piped_stdin_buf, fmt, &launch_opts)
                .map(|_outcome| ()),
        ));
    }
    None
}

fn enter_session_worktree_with<F>(
    base_cwd: &std::path::Path,
    wt_name: &str,
    chdir: F,
) -> Result<(), String>
where
    F: FnOnce(&std::path::Path) -> std::io::Result<()>,
{
    let wt_dir = flm_chat::ChatApp::materialize_session_worktree(base_cwd, wt_name)
        .map_err(|err| format!("Error creating session worktree `{wt_name}`: {err}"))?;
    chdir(&wt_dir).map_err(|err| {
        format!(
            "Error switching cwd to session worktree `{wt_name}` at `{}`: {err}",
            wt_dir.display()
        )
    })
}

/// CLI binary entrypoint.
pub fn main() -> ExitCode {
    let missing_isa = flm_cpu_kernels::CpuFeatureSet::missing_compiled_features();
    if !missing_isa.is_empty() {
        write_stderr_line(format_args!(
            "error: this flm build requires CPU features {} that this processor lacks; \
             use a build for a baseline target CPU",
            missing_isa.join(", ")
        ));
        return ExitCode::FAILURE;
    }
    flm_serve::ensure_rustls_crypto_provider();
    flm_box::register_default_box_command_handler(std::sync::Arc::new(
        flm_agent::terminal::flm_box::FlmBoxCompositeHandler::with_defaults(),
    ));

    if let Some(exit_code) = try_run_pre_clap_intercepts() {
        return exit_code;
    }

    if let Some(diag) = find_retired_fit_flag_in_argv(std::env::args()) {
        write_stderr_line(format_args!("Error: {diag}"));
        return ExitCode::FAILURE;
    }

    let raw_args_os: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let stripped_fit = match extract_stripped_fit_flags_from_os(&raw_args_os) {
        Ok(flags) => flags,
        Err(err) => {
            write_stderr_line(format_args!("Error: {err}"));
            return ExitCode::FAILURE;
        }
    };

    let sanitized = sanitize_argv_for_clap(raw_args_os);
    let normalized = normalize_l131_argv(sanitized);
    let mut cli = Cli::from_raw(RawCli::parse_from(normalized));
    let parsed_kv_precision = match cli.kv_precision.as_deref() {
        Some(raw) => match flm_common::KvPrecision::parse(raw) {
            Ok(prec) => Some(prec),
            Err(err) => {
                write_stderr_line(format_args!("invalid --kv-precision: {err}"));
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let parsed_sparse_kv = match cli.sparse_kv.as_deref() {
        Some(raw) => match flm_common::SparseKvMode::parse(raw) {
            Ok(mode) => Some(mode),
            Err(err) => {
                write_stderr_line(format_args!("invalid --sparse-kv: {err}"));
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    flm_cli::backend::set_cli_kv_precision_override(parsed_kv_precision);
    flm_cli::backend::set_cli_sparse_kv_mode_override(parsed_sparse_kv);
    flm_config::set_cli_store_dir_override(cli.store_dir.clone());

    flm_cli::output::init(cli.quiet, cli.json);

    if let Commands::Box { ref args } = cli.command {
        return match flm_box::run_box_subcommand_with_options(args, cli.json, cli.quiet) {
            Ok(0) => ExitCode::SUCCESS,
            Ok(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
            Err(err) => {
                write_stderr_line(format_args!("flm box: {err}"));
                ExitCode::FAILURE
            }
        };
    }

    let is_interactive_repl = matches!(
        cli.command,
        Commands::Chat { .. } | Commands::Agent { prompt: None, .. } | Commands::Tui(_)
    );
    let log_level = if is_interactive_repl {
        flm_cli::output::resolve_repl_log_level(cli.log_level, cli.verbose, cli.quiet)
    } else {
        flm_cli::output::resolve_log_level(cli.log_level, cli.verbose, cli.quiet)
    };
    let log_file = flm_cli::output::resolve_log_file(cli.log_file.as_deref());
    if let Err(e) = flm_cli::output::init_tracing(log_level, log_file.as_deref()) {
        write_stderr_line(format_args!("Failed to initialize tracing subscriber: {e}"));
    }

    if let Some(ref wt_name) = cli.worktree {
        let base_cwd = std::env::current_dir().unwrap_or_else(|err| {
            tracing::debug!(error = %err, "Failed resolving current_dir for --worktree");
            PathBuf::from(".")
        });
        if let Err(msg) =
            enter_session_worktree_with(&base_cwd, wt_name, |p| std::env::set_current_dir(p))
        {
            write_stderr_line(format_args!("{msg}"));
            return ExitCode::FAILURE;
        }
    }

    if let Err(err) = apply_cli_fit_overrides_from_main(&cli, &stripped_fit) {
        write_stderr_line(format_args!("Error: {err}"));
        return ExitCode::FAILURE;
    }

    if let Some(exit_code) = try_dispatch_special_cli_commands(&mut cli) {
        return exit_code;
    }

    if let Some(exit_code) = try_execute_headless_pipe_entry(&cli) {
        return exit_code;
    }

    if matches!(cli.output_format, Some(cmd::chat::CliOutputFormat::Json)) {
        flm_cli::output::init(cli.quiet, true);
    }

    result_to_exit_code(dispatch_command(cli))
}

#[cfg(test)]
mod main_tests;

#[cfg(test)]
mod worktree_fail_closed_tests {
    use super::enter_session_worktree_with;

    #[test]
    fn test_worktree_chdir_failure_fails_closed() {
        let temp = tempfile::tempdir().expect("tempdir");
        std::fs::write(temp.path().join("README.md"), b"init\n").expect("seed file");
        let err = enter_session_worktree_with(temp.path(), "wt-fail-closed", |_wt_dir| {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "simulated set_current_dir EACCES",
            ))
        })
        .expect_err("worktree chdir failure must fail closed rather than running unisolated");
        assert!(
            err.contains("Error switching cwd to session worktree `wt-fail-closed`"),
            "unexpected error diagnostic: {err}"
        );
    }
}
