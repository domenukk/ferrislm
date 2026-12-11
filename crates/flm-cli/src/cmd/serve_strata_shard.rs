//! Distributed `flm serve <strata_dir_or_http_url> --layers a..b` worker and ring-pipeline head
//! wiring for `qwen4exp` / `Strata` (`Qwen Flash` / `Edge0-145B`).
//!
//! Supports both local Strata pack directories and zero-copy remote `http://` / `https://` `Range`
//! packs so an entire 20..=64-phone cluster can boot directly off a single laptop HTTP server
//! without copying multi-tens-of-GB archives onto every phone.

#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use flm_common::{Error, Result};
use flm_config::{
    FlmConfig,
    placement::{DEFAULT_MAX_WORKER_SESSIONS, LayerRangeSpec},
};
use flm_engine::strata_exec::StrataEngine;
use flm_serve::{
    InferenceBackend, ServeConfig, StrataBackend,
    api::{
        flm_slash::ServeAgentBackendAdapter,
        strata_shard::{
            StrataLayerRangeWorker, StrataPipelineBackend, StrataPipelineOptions,
            StrataShardServingBackend,
        },
    },
};

use super::{
    ServeArgs,
    cluster::maybe_print_serve_pairing_banner,
    serve_layer_range::{LayerRangeRole, apply_serve_placement_cli_overrides},
    strata_cmd::{build_strata_load_options, format_strata_banner},
    strata_remote::{StrataHttpCacheRole, is_http_pack_url, load_remote_strata_engine_for_role},
};
use crate::backend::{BackendKind, resolve_model_dir};

const SOURCE_KIND_HTTP_RANGE: &str = "http-range";
const SOURCE_KIND_LOCAL_PACK: &str = "local-pack";

/// Loads a [`StrataEngine`] from either a local pack directory or an `http(s)://` `Range` URL.
///
/// # Errors
/// Propagates pack header validation, memory-budget, or HTTP `Range` transport failures.
pub fn load_strata_engine_local_or_remote(
    model_dir: &Path,
    backend: BackendKind,
) -> Result<(StrataEngine, &'static str)> {
    load_strata_engine_local_or_remote_for_role(
        model_dir,
        backend,
        StrataHttpCacheRole::HeadOrSingle,
    )
}

fn load_strata_engine_local_or_remote_for_role(
    model_dir: &Path,
    backend: BackendKind,
    cache_role: StrataHttpCacheRole,
) -> Result<(StrataEngine, &'static str)> {
    let opts = build_strata_load_options(backend)?;
    if is_http_pack_url(model_dir) {
        let raw_url = model_dir.to_string_lossy();
        let (engine, range_handles) =
            load_remote_strata_engine_for_role(&raw_url, opts, cache_role)?;
        let (reqs, bytes, hits) = range_handles.aggregate_stats();
        tracing::info!(
            url = %raw_url,
            cache_role = cache_role.as_str(),
            startup_range_requests = reqs,
            startup_bytes_fetched = bytes,
            startup_cache_hits = hits,
            "Mounted remote HTTP Range Strata pack with zero local weight copy"
        );
        return Ok((engine, SOURCE_KIND_HTTP_RANGE));
    }
    let resolved = resolve_model_dir(model_dir);
    let engine = StrataEngine::load(&resolved, opts)?;
    Ok((engine, SOURCE_KIND_LOCAL_PACK))
}

fn emit_optional_pairing_banner(
    args: &ServeArgs<'_>,
    config: &ServeConfig,
    model_name: &str,
    worker_range: Option<LayerRangeSpec>,
) -> Result<()> {
    let token = config
        .api_key
        .as_deref()
        .or_else(|| config.named_api_keys.first().map(|k| k.secret.as_str()));
    let maybe_uri = maybe_print_serve_pairing_banner(
        &config.host,
        config.port,
        model_name,
        args.pair_listen,
        args.node_name,
        token,
        worker_range,
    )?;
    if let Some(uri) = maybe_uri {
        tracing::debug!(node = %uri.node_slug, "Emitted Strata cluster pairing URI");
    }
    Ok(())
}

/// Constructs the HTTP serving and agent backends for `flm serve` on a local or HTTP `Range`
/// Strata pack across [`LayerRangeRole::Single`], [`LayerRangeRole::Worker`], and
/// [`LayerRangeRole::Head`].
///
/// # Errors
/// Returns [`flm_common::Error`] if pack loading, layer-range bounds, placement overrides, or peer
/// authentication setup fail.
pub fn prepare_strata_serve_backends(
    args: &ServeArgs<'_>,
    flm_cfg: &FlmConfig,
    config: &ServeConfig,
    layer_range_role: &LayerRangeRole,
) -> Result<(
    Arc<dyn InferenceBackend>,
    Arc<dyn flm_agent::InferenceBackend>,
)> {
    prepare_strata_serve_backends_with_loop(args, flm_cfg, config, layer_range_role, None, None)
}

/// Constructs the HTTP serving and agent backends for `flm serve` on a Strata pack with optional
/// `--loop-adapter` and `--loop-depth` overrides (`L208.B`).
///
/// # Errors
/// Returns [`flm_common::Error`] if pack loading, loop adapter attachment, layer-range bounds,
/// placement overrides, or peer authentication setup fail.
pub fn prepare_strata_serve_backends_with_loop(
    args: &ServeArgs<'_>,
    flm_cfg: &FlmConfig,
    config: &ServeConfig,
    layer_range_role: &LayerRangeRole,
    loop_adapter: Option<&Path>,
    loop_depth: Option<usize>,
) -> Result<(
    Arc<dyn InferenceBackend>,
    Arc<dyn flm_agent::InferenceBackend>,
)> {
    let strata_label = args
        .model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("strata-model");
    let cache_role = match layer_range_role {
        LayerRangeRole::Worker(_) => StrataHttpCacheRole::Worker,
        LayerRangeRole::Single | LayerRangeRole::Head(_) => StrataHttpCacheRole::HeadOrSingle,
    };
    let crash_guard =
        super::serve::begin_serve_load_crash_guard(layer_range_role, config, strata_label);
    let (engine, source_kind) = super::serve::finish_serve_load_crash_guard(
        crash_guard,
        load_strata_engine_local_or_remote_for_role(args.model_dir, args.backend, cache_role),
    )?;
    super::strata_cmd::apply_strata_loop_overrides(&engine, loop_adapter, loop_depth)?;

    match layer_range_role {
        LayerRangeRole::Single => {
            let strata = Arc::new(StrataBackend::from_engine(engine)?);
            crate::out_println!(
                "Serving Strata model '{}' on {}:{} ({}, source={source_kind})",
                strata.model_name(),
                config.host,
                config.port,
                format_strata_banner(&strata)
            );
            emit_optional_pairing_banner(args, config, strata.model_name(), None)?;
            let strata_clone = Arc::clone(&strata);
            let serve_b: Arc<dyn InferenceBackend> = strata_clone;
            let agent_b: Arc<dyn flm_agent::InferenceBackend> = strata;
            Ok((serve_b, agent_b))
        }
        LayerRangeRole::Worker(spec) => {
            let max_sessions = flm_cfg
                .placement
                .max_worker_sessions
                .unwrap_or(DEFAULT_MAX_WORKER_SESSIONS)
                .max(1);
            let worker = Arc::new(
                StrataLayerRangeWorker::from_engine(engine.clone(), spec.start..spec.end)?
                    .with_max_sessions(max_sessions),
            );
            let strata = Arc::new(StrataBackend::from_engine(engine)?);
            let banner = format_strata_banner(&strata);
            let model_name = strata.model_name().to_owned();
            let inner: Arc<dyn InferenceBackend> = strata;
            let serving: Arc<dyn InferenceBackend> =
                Arc::new(StrataShardServingBackend::new(inner, worker));
            crate::out_println!(
                "Serving Strata shard '{}' layers {}..{} on {}:{} ({banner}, max_sessions={max_sessions}, source={source_kind})",
                model_name,
                spec.start,
                spec.end,
                config.host,
                config.port,
            );
            emit_optional_pairing_banner(args, config, &model_name, Some(*spec))?;
            let agent_b: Arc<dyn flm_agent::InferenceBackend> =
                Arc::new(ServeAgentBackendAdapter::new(Arc::clone(&serving)));
            Ok((serving, agent_b))
        }
        LayerRangeRole::Head(placement) => {
            let mut merged = placement.clone();
            apply_serve_placement_cli_overrides(
                &mut merged,
                args.activation_dtype,
                args.topology,
                args.prefill_microbatch,
            )?;
            if let Some(raw_transport) = args.ring_transport {
                merged.ring_transport =
                    flm_config::placement::RingTransportMode::parse(raw_transport)
                        .map_err(|err| Error::Config(err.to_string()))?;
            }
            if args.gpu_prewake || flm_cfg.placement.gpu_prewake {
                merged.gpu_prewake = true;
            }
            merged
                .validate()
                .map_err(|err| Error::Config(err.to_string()))?;
            let stage_count = merged.effective_layer_range_replica_groups().len();
            let mut pipeline = StrataPipelineBackend::from_engine(
                engine,
                &merged,
                StrataPipelineOptions {
                    dtype_override: None,
                    model_name: None,
                    max_body_bytes: Some(config.max_body_bytes),
                    prefill_chunk_tokens: merged.prefill_microbatch_tokens,
                    ring_transport: Some(merged.ring_transport),
                    direct_return: None,
                },
            )?;
            if let Some(max_k) = args
                .mtp_draft_tokens
                .or_else(super::serve::detect_serve_mtp_draft_tokens_flag)
            {
                pipeline = pipeline.with_speculative_draft_tokens(max_k);
            }
            let pipeline = Arc::new(pipeline);
            crate::out_println!(
                "Serving Strata pipeline head '{}' on {}:{} (remote_stages={stage_count}, topology={}, wire_dtype={}, mtp_k={}, has_mtp={}, source={source_kind})",
                pipeline.model_name(),
                config.host,
                config.port,
                pipeline.topology().as_str(),
                pipeline.resolved_activation_dtype().as_str(),
                pipeline.speculative_draft_tokens(),
                pipeline.has_mtp(),
            );
            emit_optional_pairing_banner(args, config, pipeline.model_name(), None)?;
            let serve_b: Arc<dyn InferenceBackend> = pipeline;
            let agent_b: Arc<dyn flm_agent::InferenceBackend> =
                Arc::new(ServeAgentBackendAdapter::new(Arc::clone(&serve_b)));
            Ok((serve_b, agent_b))
        }
    }
}
