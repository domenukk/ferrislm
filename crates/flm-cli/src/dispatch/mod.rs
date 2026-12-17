//! Top-level CLI subcommand dispatch logic extracted from `main.rs` (`L85.D.2`, `L85.E.1`).

mod bench;

use std::path::{Path, PathBuf};

use flm_cli::{backend::BackendKind, cmd};
use flm_common::Result;

use self::bench::dispatch_bench_command;
use crate::{
    Cli, Commands,
    dispatch_interactive::{InteractiveDispatchContext, dispatch_text_or_agent_command},
};

#[derive(Debug)]
struct InspectDispatchArgs {
    model_dir: PathBuf,
    arch: Option<String>,
    explain_arch: bool,
    plan: bool,
    trace: bool,
    allow_synthetic_zeros: bool,
}

fn dispatch_inspect(args: &InspectDispatchArgs, backend: BackendKind) -> Result<()> {
    cmd::run_inspect_with_synthetic_zeros(
        &cmd::InspectArgs {
            model_dir: &args.model_dir,
            arch_override: args.arch.as_deref(),
            explain_arch: args.explain_arch,
            plan: args.plan,
            trace: args.trace,
            backend,
        },
        args.allow_synthetic_zeros,
    )
}

fn dispatch_repack(dir: PathBuf) -> Result<()> {
    cmd::run_repack(&cmd::RepackArgs { dir })
}

fn dispatch_verify(
    model_dir: &Path,
    arch: Option<&str>,
    trace: Option<&Path>,
    against: cmd::ReferenceSource,
    backend: BackendKind,
    allow_synthetic_zeros: bool,
) -> Result<()> {
    cmd::run_verify_with_synthetic_zeros(
        model_dir,
        arch,
        trace,
        against,
        backend,
        allow_synthetic_zeros,
    )
}

const STATUS_STOPPED: &str = "stopped";

#[derive(Debug, serde::Serialize)]
struct QuantizeDispatchReportJson {
    verified_tensor_count: usize,
    verified_4096_aligned: bool,
    peak_row_working_set_bytes: u64,
}

#[cfg(feature = "train")]
#[derive(Debug, serde::Serialize)]
struct EvalDispatchReportJson {
    evaluated_positions: usize,
    mean_nll: f64,
    perplexity: f64,
    mean_kl: Option<f64>,
    max_kl: Option<f64>,
    peak_live_logit_elements: usize,
}

#[cfg(feature = "train")]
#[derive(Debug, serde::Serialize)]
struct FinetuneDispatchReportJson<'a> {
    completed_steps: usize,
    initial_loss: f32,
    final_loss: f32,
    loss_history: &'a [f32],
    status: flm_train::FinetuneJobStatus,
    resumed_from_step: Option<usize>,
    plan_only: bool,
    mode: &'a str,
    param_filter: &'a str,
    output_adapter_dir: &'a Path,
    step_checkpoint_path: &'a Path,
    durable_ledger_path: &'a Path,
}

#[cfg(feature = "train")]
#[derive(Debug, serde::Serialize)]
struct TrainHeadDispatchReportJson<'a> {
    mode: &'a str,
    lookahead_distance: usize,
    initial_loss: f32,
    final_loss: f32,
    initial_top1_recall: f32,
    final_top1_recall: f32,
    random_head_recall: f32,
    trained_head_recall: f32,
    trained_exact_set_rate: f32,
    oracle_conformance_passed: bool,
    output_path: String,
}

#[cfg(feature = "train")]
#[derive(Debug, serde::Serialize)]
struct DistilDispatchReportJson<'a, M> {
    plan_only: bool,
    top_k: usize,
    mean_retained_mass: M,
    p10_retained_mass: M,
    bytes_per_position: u64,
    max_concurrent_models: usize,
    initial_kl: f32,
    final_kl: f32,
    initial_loss: f32,
    final_loss: f32,
    initial_total_loss: f32,
    final_total_loss: f32,
    student_safetensors_path: &'a Path,
}

#[cfg(feature = "train")]
#[derive(Debug, serde::Serialize)]
struct PretrainDispatchReportJson<'a> {
    plan_only: bool,
    arch: &'a str,
    initial_loss: f32,
    final_loss: f32,
    initial_train_loss: f32,
    final_train_loss: f32,
    initial_val_ppl: f32,
    final_val_ppl: f32,
    expert_activation_counts: &'a [usize],
    config_json_path: &'a Path,
    model_safetensors_path: &'a Path,
}

#[derive(Debug, serde::Serialize)]
struct StopModelDispatchReportJson<'a> {
    status: &'static str,
    model: &'a str,
    url: &'a str,
}

#[derive(Debug, serde::Serialize)]
struct CompletionsDispatchReportJson<'a> {
    shell: &'a str,
    subcommands: Vec<&'static str>,
    script: &'a str,
}

fn dispatch_quantize_cmd(args: &cmd::QuantizeCliArgs, json: bool) -> Result<()> {
    let receipt = cmd::run_quantize_cmd(args)?;
    if json {
        flm_cli::out_json!(&QuantizeDispatchReportJson {
            verified_tensor_count: receipt.verified_tensor_count,
            verified_4096_aligned: receipt.verified_4096_aligned,
            peak_row_working_set_bytes: receipt.peak_row_working_set_bytes,
        });
    } else {
        flm_cli::out_println!(
            "Quantization complete: {} tensors verified (4096-aligned={}, peak working set {} bytes)",
            receipt.verified_tensor_count,
            receipt.verified_4096_aligned,
            receipt.peak_row_working_set_bytes
        );
    }
    Ok(())
}

fn dispatch_eval_ppl_cmd(
    args: &cmd::eval::EvalPplCliArgs,
    backend: BackendKind,
    no_prerouter: bool,
    json: bool,
) -> Result<()> {
    if cmd::eval::dispatch_eval_entry(args, backend, no_prerouter, json)? {
        return Ok(());
    }
    if let Some(ref candidate) = args.candidate {
        return dispatch_eval_cmd(
            &cmd::EvalCliArgs {
                candidate: candidate.clone(),
                metric: args.metric.clone(),
                against: args.against.clone(),
                corpus: args.corpus.clone(),
            },
            json,
        );
    }
    Err(flm_common::Error::Config(
        "`flm eval` requires `--ppl <CORPUS>`, `--kld-base-out <FILE>`, `--kld-base <FILE>`, `--task <TASK> --tasks-file <FILE>`, or `<CANDIDATE>` checkpoint path".to_owned(),
    ))
}

#[cfg(feature = "train")]
fn dispatch_eval_cmd(args: &cmd::EvalCliArgs, json: bool) -> Result<()> {
    let report = cmd::run_eval_cmd(args)?;
    if json {
        flm_cli::out_json!(&EvalDispatchReportJson {
            evaluated_positions: report.evaluated_positions,
            mean_nll: report.mean_nll,
            perplexity: report.perplexity,
            mean_kl: report.mean_kl,
            max_kl: report.max_kl,
            peak_live_logit_elements: report.peak_live_logit_elements,
        });
    } else if let (Some(mean_kl), Some(max_kl)) = (report.mean_kl, report.max_kl) {
        flm_cli::out_println!(
            "Evaluation complete: {} positions, mean NLL {:.4}, perplexity {:.4}, mean KL {:.4}, max KL {:.4}",
            report.evaluated_positions,
            report.mean_nll,
            report.perplexity,
            mean_kl,
            max_kl
        );
    } else {
        flm_cli::out_println!(
            "Evaluation complete: {} positions, mean NLL {:.4}, perplexity {:.4}",
            report.evaluated_positions,
            report.mean_nll,
            report.perplexity
        );
    }
    Ok(())
}

#[cfg(feature = "train")]
fn dispatch_finetune_cmd(args: &cmd::FinetuneCliArgs, json: bool) -> Result<()> {
    let receipt = cmd::run_finetune_cmd(args)?;
    if json {
        flm_cli::out_json!(&FinetuneDispatchReportJson {
            completed_steps: receipt.completed_steps,
            initial_loss: receipt.initial_loss,
            final_loss: receipt.final_loss,
            loss_history: &receipt.loss_history,
            status: receipt.status,
            resumed_from_step: receipt.resumed_from_step,
            plan_only: args.plan_only,
            mode: &args.mode,
            param_filter: &args.param_filter,
            output_adapter_dir: &receipt.output_adapter_dir,
            step_checkpoint_path: &receipt.step_checkpoint_path,
            durable_ledger_path: &receipt.durable_ledger_path,
        });
    } else {
        flm_cli::out_println!(
            "Finetune complete: {} steps, loss {:.4} -> {:.4}",
            receipt.completed_steps,
            receipt.initial_loss,
            receipt.final_loss
        );
    }
    Ok(())
}

#[cfg(feature = "train")]
fn dispatch_train_head_cmd(args: &cmd::TrainHeadCliArgs, json: bool) -> Result<()> {
    let receipt = cmd::run_train_head_cmd(args)?;
    if json {
        flm_cli::out_json!(&TrainHeadDispatchReportJson {
            mode: &args.mode,
            lookahead_distance: receipt.lookahead_distance,
            initial_loss: receipt.initial_loss,
            final_loss: receipt.final_loss,
            initial_top1_recall: receipt.random_head_recall,
            final_top1_recall: receipt.trained_head_recall,
            random_head_recall: receipt.random_head_recall,
            trained_head_recall: receipt.trained_head_recall,
            trained_exact_set_rate: receipt.trained_exact_set_rate,
            oracle_conformance_passed: receipt.oracle_conformance_passed,
            output_path: args.out.display().to_string(),
        });
    } else {
        flm_cli::out_println!(
            "Prerouter training complete (mode={}): loss {:.4} -> {:.4} (recall {:.2}% -> {:.2}%, exact-set {:.2}%)",
            args.mode,
            receipt.initial_loss,
            receipt.final_loss,
            receipt.random_head_recall * 100.0,
            receipt.trained_head_recall * 100.0,
            receipt.trained_exact_set_rate * 100.0
        );
    }
    Ok(())
}

#[cfg(feature = "train")]
fn dispatch_distil_cmd(args: &cmd::DistilCliArgs, json: bool) -> Result<()> {
    let receipt = cmd::run_distil_cmd(args)?;
    if json {
        flm_cli::out_json!(&DistilDispatchReportJson {
            plan_only: args.plan_only,
            top_k: receipt.coverage_audit.top_k,
            mean_retained_mass: receipt.coverage_audit.mean_retained_mass,
            p10_retained_mass: receipt.coverage_audit.p10_retained_mass,
            bytes_per_position: receipt.bytes_per_position,
            max_concurrent_models: receipt.max_concurrent_models,
            initial_kl: receipt.initial_kl,
            final_kl: receipt.final_kl,
            initial_loss: receipt.initial_total_loss,
            final_loss: receipt.final_total_loss,
            initial_total_loss: receipt.initial_total_loss,
            final_total_loss: receipt.final_total_loss,
            student_safetensors_path: &receipt.student_safetensors_path,
        });
    } else {
        flm_cli::out_println!(
            "Distillation complete: top_k={}, retained_mass={:.4}, KL {:.4} -> {:.4}, total_loss {:.4} -> {:.4}",
            receipt.coverage_audit.top_k,
            receipt.coverage_audit.mean_retained_mass,
            receipt.initial_kl,
            receipt.final_kl,
            receipt.initial_total_loss,
            receipt.final_total_loss
        );
    }
    Ok(())
}

#[cfg(feature = "train")]
fn dispatch_pretrain_cmd(args: &cmd::PretrainCliArgs, json: bool) -> Result<()> {
    let receipt = cmd::run_pretrain_cmd(args)?;
    if json {
        flm_cli::out_json!(&PretrainDispatchReportJson {
            plan_only: args.plan_only,
            arch: receipt.arch.as_str(),
            initial_loss: receipt.initial_loss,
            final_loss: receipt.final_loss,
            initial_train_loss: receipt.initial_loss,
            final_train_loss: receipt.final_loss,
            initial_val_ppl: receipt.initial_val_ppl,
            final_val_ppl: receipt.final_val_ppl,
            expert_activation_counts: &receipt.expert_activation_counts,
            config_json_path: &receipt.config_json_path,
            model_safetensors_path: &receipt.model_safetensors_path,
        });
    } else {
        flm_cli::out_println!(
            "Pretrain ({}) complete: loss {:.4} -> {:.4}, val PPL {:.4} -> {:.4}",
            receipt.arch.as_str(),
            receipt.initial_loss,
            receipt.final_loss,
            receipt.initial_val_ppl,
            receipt.final_val_ppl
        );
    }
    Ok(())
}

#[cfg(not(feature = "train"))]
fn train_feature_disabled_err(subcommand: &str) -> Result<()> {
    Err(flm_common::Error::Config(format!(
        "flm-cli was compiled without the `train` Cargo feature; rebuild with `--features train` to run `flm {subcommand}`"
    )))
}

#[cfg(not(feature = "train"))]
fn dispatch_eval_cmd(_args: &cmd::EvalCliArgs, _json: bool) -> Result<()> {
    train_feature_disabled_err("eval")
}

#[cfg(not(feature = "train"))]
fn dispatch_finetune_cmd(_args: &cmd::FinetuneCliArgs, _json: bool) -> Result<()> {
    train_feature_disabled_err("finetune")
}

#[cfg(not(feature = "train"))]
fn dispatch_train_head_cmd(_args: &cmd::TrainHeadCliArgs, _json: bool) -> Result<()> {
    train_feature_disabled_err("train-head")
}

#[cfg(not(feature = "train"))]
fn dispatch_distil_cmd(_args: &cmd::DistilCliArgs, _json: bool) -> Result<()> {
    train_feature_disabled_err("distil")
}

#[cfg(not(feature = "train"))]
fn dispatch_pretrain_cmd(_args: &cmd::PretrainCliArgs, _json: bool) -> Result<()> {
    train_feature_disabled_err("pretrain")
}

fn dispatch_system_command(
    command: &Commands,
    json: bool,
    backend: BackendKind,
) -> Option<Result<()>> {
    match command {
        Commands::Tasks(tasks_args) => {
            Some(tokio_block_on(cmd::run_tasks_cmd(tasks_args.clone(), json)))
        }
        Commands::State(args) => Some(tokio_block_on(cmd::run_state_cmd(args.clone(), json))),
        Commands::Permissions(args) => Some(cmd::run_permissions_cmd(args, json)),
        Commands::Workspace(args) => Some(cmd::run_workspace_cmd(args.clone(), json)),
        Commands::Device(args) => Some(cmd::run_device_cmd(args, json)),
        Commands::Status(args) => Some(cmd::run_status_cmd(args, json, backend)),
        Commands::Tui(args) => Some(cmd::run_tui_cmd(args)),
        Commands::Export(args) => Some(cmd::run_export_cmd(args, json)),
        Commands::Stats(args) => Some(cmd::run_stats_cmd(args, json)),
        Commands::Completions { shell } => Some(dispatch_completions(shell, json)),
        Commands::Ps { url, api_key } => Some(dispatch_ps(url, api_key.as_deref(), json)),
        Commands::Stop {
            model,
            url,
            api_key,
        } => Some(dispatch_stop(url, model, api_key.as_deref(), json)),
        Commands::Create(args) => Some(cmd::run_create_cmd(args, json).map(|spec| {
            tracing::debug!(from = %spec.from, "Created Modelfile spec");
        })),
        Commands::Doctor(args) => Some(cmd::run_doctor_cmd(args, json)),
        Commands::Skills(args) => Some(cmd::run_skills_cmd(args, json).map(|r| {
            tracing::debug!(action = %r.action, "Executed `flm skills` command");
        })),
        Commands::Plugin(args) => Some(cmd::run_plugin_cmd(args, json).map(|r| {
            tracing::debug!(action = %r.action, "Executed `flm plugin` command");
        })),
        Commands::Memory(args) => Some(cmd::run_memory_cmd(args, json).map(|r| {
            tracing::debug!(action = %r.action, "Executed `flm memory` command");
        })),
        Commands::Node(args) => Some(cmd::run_node_cmd(args, json).map(|r| {
            tracing::debug!(action = %r.action, "Executed `flm node` command");
        })),
        Commands::Heartbeat(args) => Some(cmd::run_heartbeat_cmd(args, json).map(|r| {
            tracing::debug!(action = %r.action, "Executed `flm heartbeat` command");
        })),
        Commands::Channels(args) => Some(cmd::run_channels_cmd(args, json).map(|r| {
            tracing::debug!(action = %r.action, "Executed `flm channels` command");
        })),
        Commands::Models(args) => Some(cmd::run_models_cmd(args, json).map(|roster| {
            tracing::debug!(?roster, "Executed `flm models` command");
        })),
        Commands::Config { command } => Some(cmd::run_config_command(command)),
        Commands::Mcp { command } => Some(cmd::run_mcp_command(command)),
        Commands::Runs => Some(cmd::supervise::run_list()),
        Commands::Attach { run_id } => Some(cmd::supervise::run_attach(run_id)),
        Commands::Steer { run_id, note } => Some(cmd::supervise::run_steer(run_id, note)),
        Commands::Cancel { run_id } => Some(cmd::supervise::run_cancel(run_id)),
        Commands::Grant { run_id, tokens } => Some(cmd::supervise::run_grant(run_id, *tokens)),
        _ => None,
    }
}

fn dispatch_pipeline_or_vcs_command(
    command: &Commands,
    json: bool,
    backend: BackendKind,
    no_prerouter: bool,
) -> Option<Result<()>> {
    match command {
        Commands::Inspect {
            model_dir,
            arch,
            explain_arch,
            plan,
            trace,
            allow_synthetic_zeros,
        } => Some(dispatch_inspect(
            &InspectDispatchArgs {
                model_dir: model_dir.clone(),
                arch: arch.clone(),
                explain_arch: *explain_arch,
                plan: *plan,
                trace: *trace,
                allow_synthetic_zeros: *allow_synthetic_zeros,
            },
            backend,
        )),
        Commands::Repack { dir } => Some(dispatch_repack(dir.clone())),
        Commands::StripVision(args) => Some(cmd::run_strip_vision(args, json).map(|report| {
            tracing::debug!(
                tensors_removed = report.tensors_removed,
                bytes_saved = report.bytes_saved,
                "Executed strip-vision"
            );
        })),
        Commands::Quantize(args) => Some(dispatch_quantize_cmd(args, json)),
        Commands::EvalPpl(args) => Some(dispatch_eval_ppl_cmd(args, backend, no_prerouter, json)),
        Commands::Finetune(args) => Some(dispatch_finetune_cmd(args, json)),
        Commands::Distil(args) => Some(dispatch_distil_cmd(args, json)),
        Commands::Pretrain(args) => Some(dispatch_pretrain_cmd(args, json)),
        Commands::TrainHead(args) => Some(dispatch_train_head_cmd(args, json)),
        Commands::Adapter { command } => Some(cmd::run_adapter_cmd(command)),
        Commands::Verify {
            model_dir,
            arch,
            trace,
            against,
            allow_synthetic_zeros,
        } => Some(dispatch_verify(
            model_dir,
            arch.as_deref(),
            trace.as_deref(),
            *against,
            backend,
            *allow_synthetic_zeros,
        )),
        Commands::Changes => {
            Some(cmd::run_changes().map_err(|e| flm_common::Error::Config(e.to_string())))
        }
        Commands::Diff { turn_id } => {
            Some(cmd::run_diff(turn_id).map_err(|e| flm_common::Error::Config(e.to_string())))
        }
        Commands::Revert { turn_id, file } => Some(
            cmd::run_revert(turn_id, file.as_deref())
                .map_err(|e| flm_common::Error::Config(e.to_string())),
        ),
        Commands::Review {
            turn_id,
            verdict,
            comment,
        } => Some(
            cmd::run_review(turn_id, verdict.as_deref(), comment.as_deref())
                .map_err(|e| flm_common::Error::Config(e.to_string())),
        ),
        Commands::Supervise { subcommand } => {
            Some(cmd::supervise::run_supervise(subcommand.clone()))
        }
        _ => None,
    }
}

fn dispatch_serve_command(
    cmd: Commands,
    verbose: bool,
    backend: BackendKind,
    no_prerouter: bool,
    prefill_ondemand: bool,
    moe_prefetch: Option<flm_stream::MoePrefetchStrategy>,
) -> Result<()> {
    let Commands::Serve {
        model_dir,
        arch,
        port,
        host,
        slots,
        api_key,
        api_key_file,
        rate_limit_rpm,
        threads,
        threads_batch,
        layers,
        activation_dtype,
        topology,
        ring_transport,
        prefill_microbatch,
        mtp_draft_tokens,
        gpu_prewake,
        tts_model,
        image_model,
        extra_model,
        max_loaded_models,
        loop_adapter,
        loop_depth,
    } = cmd
    else {
        return Err(flm_common::Error::Config(
            "Expected Commands::Serve in dispatch_serve_command".to_owned(),
        ));
    };
    let cli_api_key =
        cmd::serve::resolve_cli_api_key_override(api_key.as_deref(), api_key_file.as_deref())?;
    let (pair_listen, node_name) = cmd::serve::detect_serve_pair_listen_flags();
    let extra_opts = cmd::serve::ServeExtraOptions {
        tts_model,
        image_model,
        extra_models: extra_model,
        max_loaded_models,
        loop_adapter,
        loop_depth,
    };
    cmd::serve::run_serve_with_extra_options(
        &cmd::ServeArgs {
            model_dir: &model_dir,
            arch: arch.as_deref(),
            host: &host,
            port,
            verbose,
            backend,
            no_prerouter,
            slots,
            moe_prefetch,
            threads,
            threads_batch,
            layers: layers.as_deref(),
            activation_dtype: activation_dtype.as_deref(),
            topology: topology.as_deref(),
            ring_transport: ring_transport.as_deref(),
            prefill_microbatch,
            mtp_draft_tokens,
            gpu_prewake,
            pair_listen,
            node_name: node_name.as_deref(),
            prefill_ondemand,
        },
        cli_api_key.as_deref(),
        rate_limit_rpm,
        &extra_opts,
    )
}

pub(crate) fn dispatch_command(cli: Cli) -> Result<()> {
    tracing::debug!(
        history_slots = cli.history_slots,
        memory_mode = ?cli.memory_mode,
        max_ram = ?cli.max_ram,
        leave_free_ram = ?cli.leave_free_ram,
        "Resolved CLI resource overrides"
    );
    let backend = cli.backend;
    let no_prerouter = cli.no_prerouter && !cli.prerouter;
    if let Some(res) = dispatch_system_command(&cli.command, cli.json, backend) {
        return res;
    }
    if let Some(res) =
        dispatch_pipeline_or_vcs_command(&cli.command, cli.json, backend, no_prerouter)
    {
        return res;
    }
    match cli.command {
        Commands::Download {
            source,
            models_dir,
            folder,
            revision,
            token_env,
            token,
            mirror,
            stream_transpose,
            layers,
            shard_role,
            ple_layers,
            peer_cache,
            peer_cache_token_env,
            peer_cache_token,
        } => {
            let path = cmd::download::run_download_with_peer_auth(
                &cmd::DownloadArgs {
                    source: &source,
                    models_dir: &models_dir,
                    folder: folder.as_deref(),
                    revision: revision.as_deref(),
                    json_output: cli.json,
                    token_env: token_env.as_deref(),
                    token: token.as_deref(),
                    mirror: mirror.as_deref(),
                    stream_transpose,
                    layers: layers.as_deref(),
                    shard_role: shard_role.as_deref(),
                    ple_layers: ple_layers.as_deref(),
                    peer_cache: peer_cache.as_deref(),
                },
                cmd::download::PeerCacheAuth {
                    token_env: peer_cache_token_env.as_deref(),
                    token: peer_cache_token.as_deref(),
                },
            )?;
            tracing::info!(path = %path.display(), "Model download command completed");
            Ok(())
        }
        serve @ Commands::Serve { .. } => dispatch_serve_command(
            serve,
            cli.verbose,
            backend,
            no_prerouter,
            cli.prefill_ondemand,
            cli.moe_prefetch,
        ),
        bench @ Commands::Bench { .. } => {
            dispatch_bench_command(bench, cli.json, backend, no_prerouter, cli.prefill_ondemand)
        }
        Commands::Init(init) => dispatch_init(InitDispatchArgs {
            pathway: init.pathway,
            model: init.model,
            checkpoint_dir: init.checkpoint_dir,
            provider: init.provider,
            endpoint_url: init.endpoint_url,
            api_key_env: init.api_key_env,
            config_out: init.config_out,
            json_output: cli.json,
        }),
        Commands::Replay(rep) => dispatch_replay(
            rep.trajectory,
            &rep.mode,
            rep.candidate_model,
            backend,
            cli.json,
        ),
        other => dispatch_text_or_agent_command(
            other,
            &InteractiveDispatchContext {
                backend,
                no_prerouter,
                prefill_ondemand: cli.prefill_ondemand,
                moe_prefetch: cli.moe_prefetch,
                resume_id: cli.resume_id.as_deref(),
                continue_session: cli.continue_session,
                fork: cli.fork,
                agent_profile: cli.agent_profile.as_deref(),
                slash_command: cli.slash_command.as_deref(),
            },
        ),
    }
}

fn tokio_block_on<F: Future<Output = Result<()>>>(fut: F) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| flm_common::Error::Config(format!("tokio runtime error: {e}")))?;
    rt.block_on(fut)
}

fn dispatch_ps(url: &str, api_key: Option<&str>, json: bool) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| flm_common::Error::Config(format!("tokio runtime error: {e}")))?;
    let resp = rt.block_on(cmd::query_ps_endpoint_with_auth_async(url, api_key))?;
    if json {
        flm_cli::out_json!(&resp);
    } else {
        flm_cli::out_print!("{}", cmd::format_ps_table(&resp));
    }
    Ok(())
}

fn dispatch_stop(url: &str, model: &str, api_key: Option<&str>, json: bool) -> Result<()> {
    let rt = tokio::runtime::Runtime::new()
        .map_err(|e| flm_common::Error::Config(format!("tokio runtime error: {e}")))?;
    rt.block_on(cmd::stop_model_endpoint_with_auth_async(
        url, model, api_key,
    ))?;
    if json {
        flm_cli::out_json!(&StopModelDispatchReportJson {
            status: STATUS_STOPPED,
            model,
            url,
        });
    } else {
        flm_cli::out_println!("Stopped model: {model}");
    }
    Ok(())
}

const COMPLETION_SUBCOMMANDS: &str = "download search repack quantize eval finetune distil pretrain train-head adapter inspect run chat bench verify serve agent models create doctor supervise runs attach steer cancel grant changes diff review revert config mcp init replay tasks state permissions workspace device status tui export stats box acp pr github skills plugin memory node pair cluster heartbeat channels ngram completions ps stop";

fn dispatch_completions(shell: &str, json: bool) -> Result<()> {
    let script = match shell {
        "bash" => format!(
            "_flm() {{\n    local cur prev opts\n    COMPREPLY=()\n    cur=\"${{COMP_WORDS[COMP_CWORD]}}\"\n    prev=\"${{COMP_WORDS[COMP_CWORD-1]}}\"\n    opts=\"{COMPLETION_SUBCOMMANDS} --help --version\"\n    if [[ ${{cur}} == -* || ${{COMP_CWORD}} -eq 1 ]] ; then\n        COMPREPLY=( $(compgen -W \"${{opts}}\" -- ${{cur}}) )\n        return 0\n    fi\n}}\ncomplete -F _flm flm\n"
        ),
        "zsh" => format!(
            "#compdef flm\n_flm() {{\n    local -a subcmds\n    subcmds=({COMPLETION_SUBCOMMANDS})\n    _describe 'flm subcommand' subcmds\n}}\n_flm\n"
        ),
        "fish" => format!("complete -c flm -f -a '{COMPLETION_SUBCOMMANDS}'\n"),
        other => {
            return Err(flm_common::Error::Config(format!(
                "unsupported shell '{other}' for `flm completions`: expected bash, zsh, or fish"
            )));
        }
    };
    if json {
        flm_cli::out_json!(&CompletionsDispatchReportJson {
            shell,
            subcommands: COMPLETION_SUBCOMMANDS.split_whitespace().collect(),
            script: &script,
        });
    } else {
        flm_cli::out_print!("{script}");
    }
    Ok(())
}

struct InitDispatchArgs {
    pathway: u8,
    model: Option<String>,
    checkpoint_dir: Option<PathBuf>,
    provider: cmd::RemoteProviderPreset,
    endpoint_url: Option<String>,
    api_key_env: Option<String>,
    config_out: PathBuf,
    json_output: bool,
}

fn dispatch_init(args: InitDispatchArgs) -> Result<()> {
    let resolved_pathway = match args.pathway {
        1 => cmd::OnboardingPathway::OfficialFlm {
            preferred_model: args.model,
            override_available_ram_bytes: None,
        },
        2 => cmd::OnboardingPathway::CustomHuggingFace {
            repo_or_url: args.model.ok_or_else(|| {
                flm_common::Error::Config(
                    "`flm init --pathway 2` requires `--model <owner/repo>`".to_owned(),
                )
            })?,
            revision: None,
        },
        3 => cmd::OnboardingPathway::LocalCheckpoint {
            checkpoint_dir: args.checkpoint_dir.ok_or_else(|| {
                flm_common::Error::Config(
                    "`flm init --pathway 3` requires `--checkpoint-dir <PATH>`".to_owned(),
                )
            })?,
        },
        4 => cmd::OnboardingPathway::RemoteServer {
            provider: args.provider,
            endpoint_url: args.endpoint_url,
            api_key_env: args.api_key_env,
            remote_model: args.model.ok_or_else(|| {
                flm_common::Error::Config(
                    "`flm init --pathway 4` requires `--model <model-id>`".to_owned(),
                )
            })?,
        },
        other => {
            return Err(flm_common::Error::Config(format!(
                "unsupported onboarding pathway '{other}': expected 1, 2, 3, or 4"
            )));
        }
    };
    let report = cmd::run_init(&cmd::InitArgs {
        pathway: resolved_pathway,
        config_path: args.config_out,
        json_output: args.json_output,
    })?;
    tracing::info!(
        pathway = report.pathway_number,
        model = %report.configured_model,
        "`flm init` completed"
    );
    Ok(())
}

fn dispatch_replay(
    trajectory: PathBuf,
    mode: &str,
    candidate_model: Option<String>,
    backend: BackendKind,
    json_output: bool,
) -> Result<()> {
    let parsed_mode = cmd::serve::parse_cli_replay_mode(mode, candidate_model)?;
    let summary = cmd::run_replay(&cmd::ReplayArgs {
        trajectory_path: trajectory,
        mode: parsed_mode,
        backend,
        json_output,
    })?;
    tracing::info!(
        trajectory_id = %summary.trajectory_id,
        exact_matched_turns = summary.exact_matched_turns,
        "`flm replay` completed"
    );
    Ok(())
}

/// Dispatches `flm pair ...` and `flm cluster ...` CLI invocations from process argv (`L162.A.1`).
pub(crate) fn dispatch_cluster_or_pair_from_env() -> Result<Option<()>> {
    cmd::try_dispatch_cluster_or_pair_cli(std::env::args_os())
}
