//! Serve command running an OpenAI-compatible HTTP server.

#![forbid(unsafe_code)]

mod config;
mod gateway;

use std::{path::Path, sync::Arc};

use flm_common::Result;
use flm_engine::Engine;
use flm_runtime::{Runtime, RuntimeOptions};
use flm_serve::{
    InferenceBackend, RuntimeBackend, ServeConfig,
    backend::{ArchEvidence, ModelDescriptor},
};

pub(crate) use self::config::{begin_serve_load_crash_guard, finish_serve_load_crash_guard};
pub use self::{
    config::{
        FLAG_MTP_DRAFT_TOKENS, SERVE_STATE_SUBDIR, ServeArgs, ServeExtraOptions,
        apply_api_key_override, apply_serve_cli_placement, build_serve_config_for_args,
        detect_serve_mtp_draft_tokens_flag, detect_serve_mtp_draft_tokens_from_iter,
        parse_cli_replay_mode, read_api_key_file, resolve_cli_api_key_override,
        resolve_serve_models_dir, shard_breadcrumb_to_cap_dto,
    },
    gateway::{
        poll_channel_gateway_once, poll_channel_gateway_since_seq,
        spawn_background_channel_gateway_worker, spawn_background_scheduled_script_ticker,
    },
};
pub use super::{
    cluster::{
        build_serve_pairing_uri, detect_serve_pair_listen_flags,
        detect_serve_pair_listen_flags_from_iter,
    },
    serve_speculative::SpeculativeServeBackend,
    tasks_cmd::{generate_desktop_daemon_service_unit, run_daemon_scheduled_script_tick},
};
use crate::{
    backend::BackendKind,
    banner::{format_startup_banner, log_startup_diagnostics},
};

/// File name for Hugging Face model configuration (`config.json`).
const FILE_CONFIG_JSON: &str = "config.json";
/// Error text prefix when the served model's chat template style cannot be detected (`L84.E.1`).
const MSG_CHAT_TEMPLATE_DETECT_FAILED: &str = "Cannot determine the chat template style of the model directory; refusing to serve with a guessed template";
/// Error text prefix when the served model's on-disk metadata cannot be read (`L84.E.3`).
const MSG_MODEL_DESCRIPTOR_FAILED: &str = "Cannot read model directory metadata";
/// Subdirectory under the shared state store where rolling `.flmprefix.slot{0,1}` checkpoints are stored (`L139.B.2`).
const PREFIX_RING_SUBDIR: &str = "prefix_ring";

fn resolve_platform_and_execution_path(
    engine: &Engine,
    backend: BackendKind,
) -> (flm_serve::api::tool_dto::Platform, &'static str) {
    let caps = engine.model.context.caps();
    let is_cpu = backend == BackendKind::Cpu
        || engine.force_cpu
        || caps.kind_hint == gpu_compute::device::DeviceKindHint::Cpu;
    let platform = if is_cpu {
        flm_serve::api::tool_dto::Platform::Cpu
    } else if backend == BackendKind::Wgpu {
        flm_serve::api::tool_dto::Platform::Webgpu
    } else {
        flm_serve::api::tool_dto::Platform::Vulkan
    };
    let execution_path = if is_cpu {
        flm_serve::names::EXECUTION_PATH_CPU_REF
    } else {
        flm_serve::names::EXECUTION_PATH_VULKAN
    };
    (platform, execution_path)
}

/// Construct a multi-session [`RuntimeBackend`] from a loaded [`Engine`] using [`Runtime::from_engine`] (`L139.B.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the runtime cannot be initialized or if chat template
/// style or model directory metadata cannot be resolved.
pub fn build_serve_runtime_backend_default(
    engine: Arc<Engine>,
    model_name: String,
    backend: BackendKind,
    model_dir: &Path,
    arch_hint: Option<&str>,
) -> Result<RuntimeBackend> {
    build_serve_runtime_backend(
        engine,
        model_name,
        backend,
        model_dir,
        arch_hint,
        RuntimeOptions::default(),
    )
}

/// Construct a multi-session [`RuntimeBackend`] from a loaded [`Engine`] and explicit [`RuntimeOptions`]
/// using [`Runtime::new`] (`L139.B.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the runtime cannot be initialized or if chat template
/// style or model directory metadata cannot be resolved.
pub fn build_serve_runtime_backend(
    engine: Arc<Engine>,
    model_name: String,
    backend: BackendKind,
    model_dir: &Path,
    arch_hint: Option<&str>,
    mut runtime_opts: RuntimeOptions,
) -> Result<RuntimeBackend> {
    let resolved_arch = engine.model.spec().arch.as_str();
    let chat_template_style = flm_serve::backend::detect_chat_template_style(
        model_dir,
        ArchEvidence {
            operator_override: arch_hint,
            loaded_arch: Some(resolved_arch),
        },
    )
    .map_err(|e| {
        flm_common::Error::Config(format!(
            "{MSG_CHAT_TEMPLATE_DETECT_FAILED}: {} ({e})",
            model_dir.display()
        ))
    })?;
    let model_descriptor = ModelDescriptor::from_model_dir(model_dir).map_err(|e| {
        flm_common::Error::Config(format!(
            "{MSG_MODEL_DESCRIPTOR_FAILED}: {} ({e})",
            model_dir.display()
        ))
    })?;
    let (platform, execution_path) = resolve_platform_and_execution_path(&engine, backend);
    let prefix_ring_dir = if let Some(dir) = runtime_opts.state_tiering.spill_dir.clone() {
        dir
    } else {
        let dir = super::state_cmd::resolve_shared_store_dir(None).join(PREFIX_RING_SUBDIR);
        runtime_opts.state_tiering.spill_dir = Some(dir.clone());
        dir
    };
    let runtime =
        Runtime::new(engine, runtime_opts).map_err(|e| flm_common::Error::Config(e.to_string()))?;
    Ok(
        RuntimeBackend::new_with_model(Arc::new(runtime), model_name)
            .with_chat_template_style(chat_template_style)
            .with_model_descriptor(model_descriptor)
            .with_model_dir(model_dir)
            .with_platform_and_execution_path(platform, execution_path)
            .with_prefix_ring_dir(prefix_ring_dir),
    )
}

#[derive(Debug, Default, serde::Deserialize)]
struct BertConfigProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    architectures: Option<Vec<String>>,
}

fn is_bert_encoder_model_dir(model_dir: &Path) -> bool {
    let config_path = model_dir.join(FILE_CONFIG_JSON);
    if !config_path.exists() {
        return false;
    }
    match std::fs::read(&config_path) {
        Ok(config_bytes) => match serde_json::from_slice::<BertConfigProbe>(&config_bytes) {
            Ok(parsed) => {
                parsed
                    .model_type
                    .as_deref()
                    .is_some_and(|m| m.contains("bert"))
                    || parsed
                        .architectures
                        .as_deref()
                        .is_some_and(|archs| archs.iter().any(|s| s.contains("Bert")))
            }
            Err(err) => {
                tracing::trace!(error = %err, "Config json parse not an encoder");
                false
            }
        },
        Err(err) => {
            tracing::trace!(error = %err, "Config read not an encoder");
            false
        }
    }
}

fn load_validated_draft_engine(
    draft_model: Option<&str>,
    target_engine: &Engine,
    backend: BackendKind,
    no_prerouter: bool,
) -> Result<Option<Arc<Engine>>> {
    let Some(draft_m) = draft_model else {
        return Ok(None);
    };
    let draft_path = Path::new(draft_m);
    let resolved_draft = crate::backend::resolve_model_dir(draft_path);
    let d_engine =
        crate::backend::load_engine_with_slots(&resolved_draft, None, backend, no_prerouter, None)?;
    let target_vocab = target_engine.model.config.vocab_size;
    let draft_vocab = d_engine.model.config.vocab_size;
    if target_vocab != draft_vocab {
        return Err(flm_common::Error::Config(format!(
            "Draft model vocabulary size ({draft_vocab}) does not match target model vocabulary size ({target_vocab})"
        )));
    }
    let target_tok_vocab = target_engine.tokenizer.vocab_size();
    let draft_tok_vocab = d_engine.tokenizer.vocab_size();
    if target_tok_vocab != draft_tok_vocab {
        return Err(flm_common::Error::Config(format!(
            "Draft model tokenizer vocabulary size ({draft_tok_vocab}) does not match target model tokenizer vocabulary size ({target_tok_vocab})"
        )));
    }
    Ok(Some(Arc::new(d_engine)))
}

fn print_auth_key_ring_banner(config: &ServeConfig) {
    match config.key_ring() {
        Ok(ring) if !ring.is_empty() => {
            crate::out_println!(
                "  Auth Tokens: {} configured (inspect live usage at GET /v1/flm/quotas)",
                ring.len()
            );
            for k in ring.keys() {
                crate::out_println!(
                    "    - {} ({}) | rpm={:?} tpm={:?} daily_budget={:?} total_budget={:?}",
                    k.name,
                    k.fingerprint(),
                    k.quota.rpm,
                    k.quota.tpm,
                    k.quota.daily_token_budget,
                    k.quota.total_token_budget
                );
            }
        }
        Ok(_) => {}
        Err(err) => {
            tracing::warn!(error = %err, "Failed building auth key ring during serve startup banner");
        }
    }
}

fn print_serve_auth_and_pairing_banners(
    args: &ServeArgs<'_>,
    config: &ServeConfig,
    model_name: &str,
    layer_range_role: &super::serve_layer_range::LayerRangeRole,
) -> Result<Option<flm_chat::universal_mesh::MeshPairingUri>> {
    print_auth_key_ring_banner(config);
    let pair_token = config
        .api_key
        .as_deref()
        .or_else(|| config.named_api_keys.first().map(|k| k.secret.as_str()));
    let worker_layer_range = match layer_range_role {
        super::serve_layer_range::LayerRangeRole::Worker(spec) => Some(*spec),
        super::serve_layer_range::LayerRangeRole::Single
        | super::serve_layer_range::LayerRangeRole::Head(_) => None,
    };
    let pair_uri = super::cluster::maybe_print_serve_pairing_banner(
        &config.host,
        config.port,
        model_name,
        args.pair_listen,
        args.node_name,
        pair_token,
        worker_layer_range,
    )?;
    if let Some(ref uri) = pair_uri {
        tracing::info!(uri = %uri, "Emitted cluster pairing URI banner");
    }
    Ok(pair_uri)
}

fn print_serve_startup_banners(
    engine: &Engine,
    args: &ServeArgs<'_>,
    config: &ServeConfig,
) -> Result<()> {
    let exec_plan = crate::backend::derive_execution_plan_for_engine(engine, args.slots)?;
    let banner = format_startup_banner(engine, &exec_plan, &config.host, config.port, args.verbose);
    crate::out_println!("{banner}");
    if let Some(fit_summary) = crate::backend::last_load_fit_plan_summary() {
        tracing::info!("{fit_summary}");
        crate::out_println!("{fit_summary}");
    }
    log_startup_diagnostics(engine, &config.host, config.port);
    Ok(())
}

fn build_head_pipeline_drafter(
    target_engine: &Engine,
    draft_engine: Option<&Arc<Engine>>,
    static_ngram_cache: Option<flm_engine::speculative::StaticNgramCache>,
    draft_cfg: flm_engine::speculative::ExternalDraftConfig,
) -> Result<Option<(Box<dyn flm_engine::speculative::Drafter>, usize)>> {
    if draft_engine.is_none() && static_ngram_cache.is_none() {
        return Ok(None);
    }
    let mut cascade = flm_engine::speculative::SpeculativeCascadeDrafter::new();
    if let Some(cache) = static_ngram_cache {
        cascade = cascade.with_static_ngram_cache(cache);
    }
    if let Some(d_eng) = draft_engine {
        let external = flm_engine::speculative::ExternalModelDrafter::from_engines(
            target_engine,
            d_eng.as_ref(),
            draft_cfg.draft_k,
            draft_cfg.draft_min,
            draft_cfg.draft_p_min,
        )?;
        cascade = cascade.with_external_drafter(external);
    }
    Ok(Some((Box::new(cascade), draft_cfg.draft_k)))
}

fn resolve_effective_serve_role(
    args: &ServeArgs<'_>,
    flm_cfg: &flm_config::FlmConfig,
    layer_range_role: &super::serve_layer_range::LayerRangeRole,
) -> Result<super::serve_layer_range::LayerRangeRole> {
    match layer_range_role {
        super::serve_layer_range::LayerRangeRole::Head(placement) => {
            let mut merged = placement.clone();
            super::serve_layer_range::apply_serve_placement_cli_overrides(
                &mut merged,
                args.activation_dtype,
                args.topology,
                args.prefill_microbatch,
            )?;
            if let Some(raw_transport) = args.ring_transport {
                merged.ring_transport =
                    flm_config::placement::RingTransportMode::parse(raw_transport)
                        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            }
            if args.gpu_prewake || flm_cfg.placement.gpu_prewake {
                merged.gpu_prewake = true;
            }
            merged
                .validate()
                .map_err(|e| flm_common::Error::Config(e.to_string()))?;
            Ok(super::serve_layer_range::LayerRangeRole::Head(merged))
        }
        super::serve_layer_range::LayerRangeRole::Single
        | super::serve_layer_range::LayerRangeRole::Worker(_) => Ok(layer_range_role.clone()),
    }
}

/// Constructs the [`InferenceBackend`] for `flm serve` with sparse layer masking for distributed
/// worker/head phones and optional speculative draft verification (`L168.A.5`).
///
/// # Errors
/// Returns [`flm_common::Error`] if loading the target or draft engine fails.
pub fn prepare_serve_inference_backend(
    args: &ServeArgs<'_>,
    flm_cfg: &flm_config::FlmConfig,
    config: &ServeConfig,
    layer_range_role: &super::serve_layer_range::LayerRangeRole,
) -> Result<Arc<dyn InferenceBackend>> {
    let effective_role = resolve_effective_serve_role(args, flm_cfg, layer_range_role)?;
    let cli_mtp_draft_tokens = args
        .mtp_draft_tokens
        .or_else(detect_serve_mtp_draft_tokens_flag);
    let base_mask = match effective_role {
        super::serve_layer_range::LayerRangeRole::Single => flm_model::loader::ActiveLayerMask::All,
        super::serve_layer_range::LayerRangeRole::Worker(_)
        | super::serve_layer_range::LayerRangeRole::Head(_) => {
            let num_layers = crate::backend::inspect_model_num_layers(args.model_dir, args.arch)?;
            super::serve_layer_range::resolve_active_layer_mask(&effective_role, num_layers)?
        }
    };
    let layer_mask = if cli_mtp_draft_tokens == Some(0) {
        base_mask.with_mtp(false)
    } else {
        base_mask
    };
    let model_name = args
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("local-model")
        .to_owned();
    let load_crash_guard = begin_serve_load_crash_guard(&effective_role, config, &model_name);
    let mut engine = finish_serve_load_crash_guard(
        load_crash_guard,
        crate::backend::load_engine_with_slots_ondemand_and_layer_mask(
            args.model_dir,
            args.arch,
            args.backend,
            args.no_prerouter,
            args.slots,
            args.prefill_ondemand,
            layer_mask,
        ),
    )?;
    let granted_binding = engine.model.context.caps().max_storage_buffer_range;
    if granted_binding > 0 && granted_binding < (u64::MAX >> 2) {
        config.set_live_storage_binding_bytes(Some(granted_binding));
    }
    let is_worker = matches!(
        effective_role,
        super::serve_layer_range::LayerRangeRole::Worker(_)
    );
    let is_head = matches!(
        effective_role,
        super::serve_layer_range::LayerRangeRole::Head(_)
    );
    let effective_draft_model = if is_worker {
        None
    } else {
        flm_cfg.speculative.draft_model.clone().or_else(|| {
            crate::backend::active_fit_overrides()
                .draft_model
                .map(|p| p.to_string_lossy().into_owned())
        })
    };
    let draft_engine = load_validated_draft_engine(
        effective_draft_model.as_deref(),
        &engine,
        args.backend,
        args.no_prerouter,
    )?;
    let static_ngram_cache = if is_worker {
        None
    } else {
        flm_engine::speculative::StaticNgramCache::load_from_config(
            flm_cfg,
            engine.tokenizer.as_ref(),
        )?
    };
    let draft_cfg = flm_engine::speculative::ExternalDraftConfig {
        draft_k: flm_cfg
            .speculative
            .draft_max
            .unwrap_or(flm_engine::speculative::DEFAULT_EXTERNAL_DRAFT_K),
        draft_min: flm_cfg
            .speculative
            .draft_min
            .unwrap_or(flm_engine::speculative::DEFAULT_EXTERNAL_DRAFT_MIN),
        draft_p_min: flm_cfg.speculative.draft_p_min.map_or(
            flm_engine::speculative::DEFAULT_EXTERNAL_DRAFT_P_MIN,
            flm_config::sampling::FiniteF64::as_f32,
        ),
    };
    let head_speculative_drafter = if is_head {
        build_head_pipeline_drafter(
            &engine,
            draft_engine.as_ref(),
            static_ngram_cache.clone(),
            draft_cfg,
        )?
    } else {
        None
    };
    let mut runtime_opts = RuntimeOptions::concurrent();
    if let Some(strategy) = args.moe_prefetch {
        runtime_opts.moe_prefetch_strategy = strategy;
        engine.set_moe_prefetch_strategy(strategy);
    } else if args.no_prerouter {
        runtime_opts.moe_prefetch_strategy = flm_stream::MoePrefetchStrategy::Disabled;
        engine.set_moe_prefetch_strategy(flm_stream::MoePrefetchStrategy::Disabled);
    }
    print_serve_startup_banners(&engine, args, config)?;
    let engine = Arc::new(engine);
    let runtime_backend = Arc::new(build_serve_runtime_backend(
        Arc::clone(&engine),
        model_name.clone(),
        args.backend,
        args.model_dir,
        args.arch,
        runtime_opts,
    )?);
    let has_external_head_drafter = head_speculative_drafter.is_some();
    let prev_mtp_override =
        flm_serve::api::layer_range_pipeline::default_native_mtp_draft_tokens_override();
    if cli_mtp_draft_tokens.is_some() {
        flm_serve::api::layer_range_pipeline::set_default_native_mtp_draft_tokens_override(
            cli_mtp_draft_tokens,
        );
    }
    let apply_res = super::serve_layer_range::apply_layer_range_role_with_options(
        &effective_role,
        &engine,
        runtime_backend,
        &model_name,
        super::serve_layer_range::LayerRangeApplyOptions {
            source: super::serve_layer_range::HeadModelSource {
                model_dir: args.model_dir,
                arch_hint: args.arch,
            },
            max_body_bytes: Some(config.max_body_bytes),
            max_worker_sessions: flm_cfg.placement.max_worker_sessions,
            speculative_drafter: head_speculative_drafter,
            gpu_prewake: (is_worker || is_head)
                && (args.gpu_prewake || flm_cfg.placement.gpu_prewake),
        },
    );
    if cli_mtp_draft_tokens.is_some() {
        flm_serve::api::layer_range_pipeline::set_default_native_mtp_draft_tokens_override(
            prev_mtp_override,
        );
    }
    let base_serve_backend: Arc<dyn InferenceBackend> = apply_res?;
    if is_head && !has_external_head_drafter && engine.model.has_mtp() {
        let active_k = cli_mtp_draft_tokens.unwrap_or_else(|| {
            flm_serve::api::layer_range_pipeline::default_native_mtp_draft_tokens_for_model(
                &engine.model,
            )
        });
        if active_k > 0 {
            tracing::info!(
                mtp_layers = engine.model.mtp_layer_count(),
                mtp_draft_tokens = active_k,
                mtp_host_bytes = engine.model.mtp_host_bytes(),
                "Native in-model MTP self-speculative drafting active on distributed pipeline head"
            );
        }
    }
    if !is_head && !is_worker && (draft_engine.is_some() || static_ngram_cache.is_some()) {
        tracing::info!(
            has_draft_model = draft_engine.is_some(),
            has_static_ngram = static_ngram_cache.is_some(),
            draft_k = draft_cfg.draft_k,
            draft_min = draft_cfg.draft_min,
            draft_p_min = draft_cfg.draft_p_min,
            "Speculative decoding active for HTTP server"
        );
        Ok(Arc::new(SpeculativeServeBackend::new(
            base_serve_backend,
            engine,
            draft_engine,
            static_ngram_cache,
            draft_cfg,
        )))
    } else {
        Ok(base_serve_backend)
    }
}

async fn open_serve_trajectory_store_async(
    shared_store_dir: &Path,
    workdir: &Path,
    flm_cfg: &flm_config::FlmConfig,
    orchestrator_mode_override: Option<flm_config::OrchestratorSubagentMode>,
    backend: Option<Arc<dyn flm_agent::InferenceBackend>>,
    local_model_mounter: Option<Arc<dyn flm_chat::app::LocalModelMounter>>,
) -> (
    flm_serve::state::TrajectoryStoreAttachment,
    std::path::PathBuf,
) {
    let user_config_path = shared_store_dir.join(super::DEFAULT_AGENT_TOML_FILENAME);
    let make_options = || super::state_cmd::SharedChatAppOptions {
        user_config_path: Some(user_config_path.clone()),
        workdir: Some(workdir.to_path_buf()),
        effective_config: Some(flm_cfg.clone()),
        orchestrator_mode_override,
        backend: backend.as_ref().map(Arc::clone),
        local_model_mounter: local_model_mounter.as_ref().map(Arc::clone),
    };
    let primary_serve_dir = shared_store_dir.join(SERVE_STATE_SUBDIR);
    let open_outcome = match super::state_cmd::open_shared_chat_app_with_options(
        &primary_serve_dir,
        make_options(),
    )
    .await
    {
        Ok(pair) => Ok((primary_serve_dir.clone(), pair)),
        Err(primary_err) => {
            let fallback_serve_dir =
                shared_store_dir.join(format!("{SERVE_STATE_SUBDIR}.{}", std::process::id()));
            tracing::warn!(
                primary_dir = %primary_serve_dir.display(),
                fallback_dir = %fallback_serve_dir.display(),
                error = %primary_err,
                "Primary flm serve state directory busy or unavailable; trying per-process fallback directory"
            );
            super::state_cmd::open_shared_chat_app_with_options(&fallback_serve_dir, make_options())
                .await
                .map(|pair| (fallback_serve_dir, pair))
        }
    };
    match open_outcome {
        Ok((opened_dir, (app, hot_reload))) => {
            tracing::trace!(
                store_dir = %opened_dir.display(),
                toml_bytes = hot_reload.active_toml().len(),
                "Initialized dedicated TrajectoryStore for standalone flm serve"
            );
            if let Err(err) = app.attach_workspace_memory_vault(&opened_dir) {
                tracing::debug!(
                    store_dir = %opened_dir.display(),
                    error = %err,
                    "Skipping workspace memory vault attachment for standalone flm serve"
                );
            }
            let arc_app = Arc::new(app);
            (
                flm_serve::state::TrajectoryStoreAttachment::Attached(arc_app),
                opened_dir,
            )
        }
        Err(err) => {
            tracing::warn!(
                store_dir = %shared_store_dir.display(),
                error = %err,
                "Could not open dedicated TrajectoryStore for standalone flm serve; continuing with NotAttached"
            );
            (
                flm_serve::state::TrajectoryStoreAttachment::NotAttached,
                primary_serve_dir,
            )
        }
    }
}

#[derive(Debug, Default, serde::Deserialize)]
struct LocalModelConfigCapProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    vision_config: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    audio_config: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    boi_token_id: Option<u32>,
    #[serde(default)]
    boa_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    audio_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
}

fn probe_sibling_mmproj_capabilities(dir: &Path) -> (bool, bool) {
    let entries = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(dir = %dir.display(), error = %err, "cannot scan directory for mmproj");
            return (false, false);
        }
    };
    let (mut has_vision, mut has_audio) = (false, false);
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                let entry_path = entry.path();
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if name.contains("mmproj")
                    && entry_path
                        .extension()
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
                {
                    match flm_safetensors::GgufMappedStore::open(&entry_path) {
                        Ok(store) => {
                            match flm_model::vision::mmproj::parse_mmproj_metadata(store.metadata())
                            {
                                Ok(meta) => {
                                    has_vision |= meta.has_vision_encoder;
                                    has_audio |= meta.has_audio_encoder;
                                }
                                Err(err) => {
                                    tracing::debug!(
                                        path = %entry_path.display(),
                                        error = %err,
                                        "failed parsing sibling mmproj GGUF metadata; assuming vision"
                                    );
                                    has_vision = true;
                                }
                            }
                        }
                        Err(err) => {
                            tracing::debug!(
                                path = %entry_path.display(),
                                error = %err,
                                "failed opening sibling mmproj GGUF; assuming vision"
                            );
                            has_vision = true;
                        }
                    }
                }
            }
            Err(err) => {
                tracing::trace!(dir = %dir.display(), error = %err, "skipping unreadable directory entry");
            }
        }
    }
    (has_vision, has_audio)
}

/// Probe static capability metadata (`vision`, `audio`, `video`, `tools`, `thinking`, `family`)
/// from a local checkpoint directory or file without loading full model weights (`L208.B`).
#[must_use]
pub fn probe_local_model_capabilities(path: &Path) -> flm_serve::ModelCapabilitiesDto {
    let resolved = crate::backend::resolve_model_dir(path);
    let dir = if resolved.is_file() {
        resolved.parent().unwrap_or(resolved.as_path())
    } else {
        resolved.as_path()
    };
    let (mmproj_vision, mmproj_audio) = probe_sibling_mmproj_capabilities(dir);
    let mut caps = flm_serve::ModelCapabilitiesDto {
        vision: mmproj_vision,
        audio: mmproj_audio,
        video: false,
        tools: true,
        thinking: false,
        family: None,
    };
    let cfg_path = dir.join(FILE_CONFIG_JSON);
    if cfg_path.is_file() {
        match std::fs::read(&cfg_path) {
            Ok(raw) => match serde_json::from_slice::<LocalModelConfigCapProbe>(&raw) {
                Ok(parsed) => {
                    if parsed.vision_config.is_some()
                        || parsed.boi_token_id.is_some()
                        || parsed.vision_start_token_id.is_some()
                    {
                        caps.vision = true;
                    }
                    if parsed.audio_config.is_some()
                        || parsed.boa_token_id.is_some()
                        || parsed.audio_token_id.is_some()
                    {
                        caps.audio = true;
                    }
                    if parsed.video_token_id.is_some() {
                        caps.video = true;
                    }
                    if let Some(ref mt) = parsed.model_type {
                        let lower = mt.to_ascii_lowercase();
                        if lower.contains("omni") || lower.contains("audio") {
                            caps.audio = true;
                        }
                        if lower.contains("vl")
                            || lower.contains("omni")
                            || lower.contains("gemma4")
                        {
                            caps.vision = true;
                        }
                        if lower.contains("qwen3")
                            || lower.contains("qwen4")
                            || lower.contains("gemma4")
                        {
                            caps.thinking = true;
                        }
                        caps.family = Some(mt.clone());
                    }
                }
                Err(err) => {
                    tracing::debug!(path = %cfg_path.display(), error = %err, "failed parsing config.json during capability probe");
                }
            },
            Err(err) => {
                tracing::debug!(path = %cfg_path.display(), error = %err, "failed reading config.json during capability probe");
            }
        }
    }
    if super::strata_cmd::is_strata_pack(&resolved) {
        caps.family = Some("qwen4exp".to_owned());
        caps.thinking = true;
    } else if super::inkling_cmd::is_inkling_model(&resolved) {
        caps.family = Some("inkling2_loop".to_owned());
        caps.thinking = true;
    }
    caps
}

fn load_single_serve_backend(
    model_dir: &Path,
    args: &ServeArgs<'_>,
    flm_cfg: &flm_config::FlmConfig,
    config: &ServeConfig,
    layer_range_role: &super::serve_layer_range::LayerRangeRole,
    loop_adapter: Option<&Path>,
    loop_depth: Option<usize>,
) -> Result<(
    Arc<dyn InferenceBackend>,
    Arc<dyn flm_agent::InferenceBackend>,
)> {
    let mut local_args = args.clone();
    local_args.model_dir = model_dir;
    if super::strata_cmd::is_strata_pack(model_dir) {
        super::serve_strata_shard::prepare_strata_serve_backends_with_loop(
            &local_args,
            flm_cfg,
            config,
            layer_range_role,
            loop_adapter,
            loop_depth,
        )
    } else {
        if loop_adapter.is_some() || loop_depth.is_some() {
            return Err(flm_common::Error::Config(format!(
                "--loop-adapter and --loop-depth are only supported for Strata packs; '{}' is not a Strata pack",
                model_dir.display()
            )));
        }
        if super::inkling_cmd::is_inkling_model(model_dir) {
            super::inkling_cmd::prepare_inkling_serve_backends(&local_args, config)
        } else if is_bert_encoder_model_dir(model_dir) {
            let bert_backend: Arc<dyn InferenceBackend> = Arc::new(
                flm_serve::backend::BertBackend::from_model_dir(model_dir)
                    .map_err(|e| flm_common::Error::Config(e.to_string()))?,
            );
            crate::out_println!(
                "Serving BERT encoder model '{}' on {}:{}",
                bert_backend.model_name(),
                config.host,
                config.port
            );
            let agent_b: Arc<dyn flm_agent::InferenceBackend> = Arc::new(
                flm_serve::api::flm_slash::ServeAgentBackendAdapter::new(Arc::clone(&bert_backend)),
            );
            Ok((bert_backend, agent_b))
        } else {
            let serve_b =
                prepare_serve_inference_backend(&local_args, flm_cfg, config, layer_range_role)?;
            let agent_b: Arc<dyn flm_agent::InferenceBackend> = Arc::new(
                flm_serve::api::flm_slash::ServeAgentBackendAdapter::new(Arc::clone(&serve_b)),
            );
            Ok((serve_b, agent_b))
        }
    }
}

/// Serve an OpenAI-compatible HTTP inference API with optional CLI authentication/rate-limit overrides.
///
/// Automatically loads `[server]` and `[[server.tokens]]` from `agent.toml` / `agent.local.toml`.
/// `api_key_override` is the already-resolved `--api-key` value or `--api-key-file` contents
/// (see [`resolve_cli_api_key_override`]).
///
/// # Errors
/// Returns an error if the model fails to load, configuration is invalid, or HTTP binding fails.
pub fn run_serve_with_options(
    args: &ServeArgs<'_>,
    api_key_override: Option<&str>,
    rate_limit_rpm_override: Option<u32>,
) -> Result<()> {
    run_serve_with_extra_options(
        args,
        api_key_override,
        rate_limit_rpm_override,
        &ServeExtraOptions::default(),
    )
}

/// Serve an `OpenAI`-compatible HTTP inference API with extended multimodal and multi-model flags.
///
/// Supports `--tts-model`, `--image-model`, multi-model LRU switching (`--extra-model`,
/// `--max-loaded-models`), and Strata loop overrides (`--loop-adapter`, `--loop-depth`) (`L208.B`).
///
/// # Errors
/// Returns an error if any requested model/codec fails to load, configuration is invalid, or HTTP
/// binding fails.
pub fn run_serve_with_extra_options(
    args: &ServeArgs<'_>,
    api_key_override: Option<&str>,
    rate_limit_rpm_override: Option<u32>,
    extra: &ServeExtraOptions,
) -> Result<()> {
    let (flm_cfg, layer_range_role, workdir) = config::load_serve_flm_config(args)?;
    let mut config = build_serve_config_for_args(args, &flm_cfg)?;
    if let Some(raw_key) = api_key_override {
        apply_api_key_override(&mut config, raw_key)?;
    }
    if let Some(rpm) = rate_limit_rpm_override {
        config.rate_limit_rpm = Some(rpm);
    }
    if !flm_serve::config::is_loopback_host(&config.host)
        && !config.insecure_no_auth
        && config.api_key.is_none()
        && config.named_api_keys.is_empty()
    {
        return Err(flm_common::Error::Config(format!(
            "Refusing to bind non-loopback host '{}' without authentication: pass `--api-key <SECRET>` / `--api-key-file <PATH>` or explicitly opt into `--allow-insecure-no-auth`",
            config.host
        )));
    }
    let tts_codec = match extra.tts_model.as_deref() {
        Some(path) => {
            let loaded = flm_serve::load_tts_codec_from_path(path)?;
            crate::out_println!("  TTS Codec:      {} ({})", loaded.label(), path.display());
            Some(loaded)
        }
        None => None,
    };
    let image_model = match extra.image_model.as_deref() {
        Some(path) => {
            let loaded = flm_serve::load_image_model_from_path(path)?;
            crate::out_println!("  Image Model:    {} ({})", loaded.label(), path.display());
            Some(loaded)
        }
        None => None,
    };

    let shared_store_dir = super::state_cmd::resolve_shared_store_dir(None);
    let serve_rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(flm_common::Error::Io)?;

    let (primary_serve_backend, primary_agent_backend) = load_single_serve_backend(
        args.model_dir,
        args,
        &flm_cfg,
        &config,
        &layer_range_role,
        extra.loop_adapter.as_deref(),
        extra.loop_depth,
    )?;

    let (serve_backend, agent_backend): (
        Arc<dyn InferenceBackend>,
        Arc<dyn flm_agent::InferenceBackend>,
    ) = if extra.extra_models.is_empty() {
        (primary_serve_backend, primary_agent_backend)
    } else {
        let primary_resolved = crate::backend::resolve_model_dir(args.model_dir);
        let primary_id = primary_serve_backend.model_name().to_owned();
        let primary_entry = flm_serve::RegisteredLocalModel::new(
            primary_id,
            primary_resolved,
            probe_local_model_capabilities(args.model_dir),
        );
        let extra_entries: Vec<flm_serve::RegisteredLocalModel> = extra
            .extra_models
            .iter()
            .map(|p| {
                let resolved = crate::backend::resolve_model_dir(p);
                let id = flm_serve::RegisteredLocalModel::model_id_from_path(&resolved);
                let caps = probe_local_model_capabilities(&resolved);
                flm_serve::RegisteredLocalModel::new(id, resolved, caps)
            })
            .collect();
        let max_loaded = extra
            .max_loaded_models
            .unwrap_or_else(flm_serve::default_max_loaded_models);
        let host_owned = args.host.to_owned();
        let port = args.port;
        let verbose = args.verbose;
        let backend_kind = args.backend;
        let no_prerouter = args.no_prerouter;
        let slots = args.slots;
        let moe_prefetch = args.moe_prefetch;
        let threads = args.threads;
        let threads_batch = args.threads_batch;
        let prefill_ondemand = args.prefill_ondemand;
        let flm_cfg_clone = flm_cfg.clone();
        let serve_cfg_clone = config.clone();
        let loop_adapter_owned = extra.loop_adapter.clone();
        let loop_depth = extra.loop_depth;
        let loader: flm_serve::MultiModelLoaderFn = Arc::new(move |entry| {
            let owned_args = ServeArgs {
                model_dir: &entry.path,
                arch: None,
                host: &host_owned,
                port,
                verbose,
                backend: backend_kind,
                no_prerouter,
                slots,
                moe_prefetch,
                threads,
                threads_batch,
                layers: None,
                activation_dtype: None,
                topology: None,
                ring_transport: None,
                prefill_microbatch: None,
                mtp_draft_tokens: None,
                gpu_prewake: false,
                pair_listen: false,
                node_name: None,
                prefill_ondemand,
            };
            let (entry_loop_adapter, entry_loop_depth) =
                if super::strata_cmd::is_strata_pack(&entry.path) {
                    (loop_adapter_owned.as_deref(), loop_depth)
                } else {
                    (None, None)
                };
            let (serve_b, _agent_b) = load_single_serve_backend(
                &entry.path,
                &owned_args,
                &flm_cfg_clone,
                &serve_cfg_clone,
                &super::serve_layer_range::LayerRangeRole::Single,
                entry_loop_adapter,
                entry_loop_depth,
            )
            .map_err(|err| err.to_string())?;
            Ok(serve_b)
        });
        let switcher = Arc::new(
            flm_serve::MultiModelSwitcherBackend::new(
                primary_entry,
                primary_serve_backend,
                extra_entries,
                max_loaded,
                loader,
            )
            .map_err(flm_common::Error::Config)?,
        );
        crate::out_println!(
            "  Multi-Model:    {} models registered (max_loaded_models={})",
            switcher.registered_models().len(),
            switcher.max_loaded_models()
        );
        let serve_dyn: Arc<dyn InferenceBackend> = switcher;
        let agent_dyn: Arc<dyn flm_agent::InferenceBackend> = Arc::new(
            flm_serve::api::flm_slash::ServeAgentBackendAdapter::new(Arc::clone(&serve_dyn)),
        );
        (serve_dyn, agent_dyn)
    };

    let startup = gateway::start_serve_unified_startup(gateway::ServeUnifiedStartupContext {
        args,
        flm_cfg: &flm_cfg,
        workdir: &workdir,
        config: &config,
        layer_range_role: &layer_range_role,
        shared_store_dir: &shared_store_dir,
        serve_backend: &serve_backend,
        agent_backend,
        rt_handle: serve_rt.handle().clone(),
    })?;
    tracing::trace!(
        store_dir = %startup.serve_state_dir.display(),
        has_pairing_uri = startup.pairing_uri.is_some(),
        "Started unified flm serve gateway, ticker, and live ChatApp runtime"
    );
    let attachments = flm_serve::ServeServerAttachments {
        tts_codec,
        image_model,
    };
    let serve_res = serve_rt
        .block_on(flm_serve::run_with_attachments_async(
            config,
            serve_backend,
            Arc::clone(&startup.webhook_hub),
            startup.trajectory_store.clone(),
            attachments,
        ))
        .map_err(flm_common::Error::Io);
    startup.shutdown_and_join();
    serve_res?;
    Ok(())
}

/// Serve an OpenAI-compatible HTTP inference API.
///
/// # Errors
/// Returns an error if the model fails to load, configuration is missing, or HTTP binding fails.
pub fn run_serve(args: &ServeArgs<'_>) -> Result<()> {
    run_serve_with_options(args, None, None)
}

#[cfg(test)]
mod tests;
