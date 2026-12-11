//! `flm serve` layer-range placement glue (`L148.B.1`, `docs/design/llama_cpp_parity.md` §2.7).
//!
//! Resolves the process role from `--layers a..b` / `[placement]`:
//!
//! * [`LayerRangeRole::Worker`] — wrap the normal backend in
//!   [`LayerRangeServingBackend`] so `POST /v1/flm/layer-range/forward` executes `a..b`.
//! * [`LayerRangeRole::Head`] — replace the backend by a [`LayerRangePipelineBackend`] whose
//!   remote ranges are served by the configured peers.
//! * [`LayerRangeRole::Single`] — nothing changes.

#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use flm_common::Result;
use flm_config::placement::{
    DEFAULT_MAX_WORKER_SESSIONS, LayerRangeSpec, PLACEMENT_LAYER_RANGE_KEY,
    PLACEMENT_PREFILL_MICROBATCH_KEY, PipelineTopology, PlacementConfig, WireActivationDType,
};
use flm_engine::{
    Engine,
    device::{ActivationDType, LayerRange, LocalLayerRangeExecutor},
    speculative::Drafter,
};
use flm_model::loader::ActiveLayerMask;
use flm_runtime::layer_range_placement::{
    build_layer_range_pipeline_with_options, remote_layer_count, resolve_wire_activation_dtype,
};
use flm_serve::{
    InferenceBackend,
    api::{layer_range::LayerRangeServingBackend, layer_range_pipeline::LayerRangePipelineBackend},
    backend::{ArchEvidence, ModelDescriptor},
};

/// Activation encoding used on the wire between the head and its peers. `f32` keeps the
/// remote pipeline bit-identical to single-device decode; the peers' own compute precision
/// is unaffected.
pub const HEAD_ACTIVATION_DTYPE: ActivationDType = ActivationDType::F32;
/// Executor index of the in-process executor when this host serves a layer range.
const WORKER_EXECUTOR_INDEX: usize = 0;
/// Error text when both roles are configured at once.
const MSG_WORKER_AND_HEAD_CONFLICT: &str =
    "[placement] cannot both serve a layer_range (worker) and declare remote peers (head)";
/// Error text prefix when the served model's chat template style cannot be detected.
const MSG_CHAT_TEMPLATE_DETECT_FAILED: &str =
    "Cannot determine the chat template style of the model directory for the layer-range head";
/// Error text prefix when the served model's on-disk metadata cannot be read.
const MSG_MODEL_DESCRIPTOR_FAILED: &str =
    "Cannot read model directory metadata for the layer-range head";

/// Layer-range role of this `flm serve` process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerRangeRole {
    /// Ordinary single-process serving.
    Single,
    /// Execute only `range` and expose it on the layer-range endpoint.
    Worker(LayerRangeSpec),
    /// Drive a pipeline whose remote ranges are served by `placement.remote`.
    Head(PlacementConfig),
}

impl LayerRangeRole {
    /// Layers that leave this host without knowing `num_layers` (non-zero only for [`Self::Head`]).
    #[must_use]
    pub fn remote_layers(&self) -> usize {
        match self {
            Self::Head(placement) => remote_layer_count(placement),
            Self::Single | Self::Worker(_) => 0,
        }
    }

    /// Layers NOT executed locally given a model of `num_layers` total decoder layers.
    ///
    /// For [`Self::Worker`], returns `num_layers - spec.len()` so fit planning checks strictly the
    /// worker's own slice; for [`Self::Head`], returns all remote peer layers (up to `num_layers`
    /// on a `0..0` thin coordinator head).
    #[must_use]
    pub fn remote_layers_for_model(&self, num_layers: usize) -> usize {
        match self {
            Self::Single => 0,
            Self::Worker(spec) => {
                let active = spec.end.min(num_layers).saturating_sub(spec.start);
                num_layers.saturating_sub(active)
            }
            Self::Head(placement) => remote_layer_count(placement).min(num_layers),
        }
    }
}

/// Applies optional CLI transport and prefill overrides (`--activation-dtype`, `--topology`,
/// `--prefill-microbatch`) onto `placement`.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any override token is malformed or microbatch is `0`.
pub fn apply_serve_placement_cli_overrides(
    placement: &mut PlacementConfig,
    activation_dtype: Option<&str>,
    topology: Option<&str>,
    prefill_microbatch: Option<usize>,
) -> Result<()> {
    if let Some(raw_dtype) = activation_dtype {
        placement.activation_dtype = WireActivationDType::parse(raw_dtype)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    }
    if let Some(raw_topo) = topology {
        placement.topology = PipelineTopology::parse(raw_topo)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    }
    if let Some(tokens) = prefill_microbatch {
        if tokens == 0 {
            return Err(flm_common::Error::Config(format!(
                "invalid `{PLACEMENT_PREFILL_MICROBATCH_KEY}` value `0`: expected >= 1 token"
            )));
        }
        placement.prefill_microbatch_tokens = Some(tokens);
    }
    Ok(())
}

/// Applies all `flm serve` placement CLI flags (`--activation-dtype`, `--topology`,
/// `--ring-transport`, `--prefill-microbatch`, `--gpu-prewake`), validates `placement`, and
/// resolves the active [`LayerRangeRole`].
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if any override or resulting placement config is invalid.
pub fn apply_and_resolve_serve_placement(
    placement: &mut PlacementConfig,
    layers_flag: Option<&str>,
    activation_dtype: Option<&str>,
    topology: Option<&str>,
    ring_transport: Option<&str>,
    prefill_microbatch: Option<usize>,
    gpu_prewake: bool,
) -> Result<LayerRangeRole> {
    apply_serve_placement_cli_overrides(placement, activation_dtype, topology, prefill_microbatch)?;
    if let Some(raw_transport) = ring_transport {
        placement.ring_transport = flm_config::placement::RingTransportMode::parse(raw_transport)
            .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    }
    placement
        .validate()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let mut role = resolve_layer_range_role(placement, layers_flag)?;
    // Strictly opt-in: `--gpu-prewake` ONLY activates on distributed cluster workers or heads,
    // NEVER on standalone single-node servers.
    if gpu_prewake {
        match role {
            LayerRangeRole::Single => {
                tracing::debug!(
                    "Ignoring --gpu-prewake on single-node server without cluster peers"
                );
            }
            LayerRangeRole::Worker(_) => {
                placement.gpu_prewake = true;
            }
            LayerRangeRole::Head(ref mut head_placement) => {
                placement.gpu_prewake = true;
                head_placement.gpu_prewake = true;
            }
        }
    }
    Ok(role)
}

/// Derives the sparse [`ActiveLayerMask`] for `role` against a checkpoint with `num_layers`
/// decoder layers so workers and heads only map and retain their assigned shards.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if a worker or remote peer range exceeds `num_layers`.
pub fn resolve_active_layer_mask(
    role: &LayerRangeRole,
    num_layers: usize,
) -> Result<ActiveLayerMask> {
    match role {
        LayerRangeRole::Single => Ok(ActiveLayerMask::All),
        LayerRangeRole::Worker(spec) => {
            if spec.end > num_layers {
                return Err(flm_common::Error::Config(format!(
                    "worker layer range [{}, {}) exceeds model layer count ({num_layers})",
                    spec.start, spec.end
                )));
            }
            Ok(ActiveLayerMask::for_worker_range(spec.start, spec.end))
        }
        LayerRangeRole::Head(placement) => {
            let groups = placement.effective_layer_range_replica_groups();
            let mut remote_ranges = Vec::with_capacity(groups.len());
            for group in &groups {
                if group.layers.end > num_layers {
                    return Err(flm_common::Error::Config(format!(
                        "layer-range peer {} claims layers [{}, {}) but model has {num_layers} layers",
                        group.primary.url, group.layers.start, group.layers.end
                    )));
                }
                remote_ranges.push((group.layers.start, group.layers.end));
            }
            Ok(ActiveLayerMask::for_head_with_remote_ranges(
                num_layers,
                &remote_ranges,
            ))
        }
    }
}

/// Resolves the role from the `--layers` flag (highest precedence) and `[placement]`.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `--layers` is malformed or both roles are set.
pub fn resolve_layer_range_role(
    placement: &PlacementConfig,
    layers_flag: Option<&str>,
) -> Result<LayerRangeRole> {
    let worker = match layers_flag {
        Some(text) => Some(
            LayerRangeSpec::parse(text, PLACEMENT_LAYER_RANGE_KEY)
                .map_err(|e| flm_common::Error::Config(e.to_string()))?,
        ),
        None => placement.layer_range,
    };
    let effective_remote = placement.effective_remote_layer_range_peers();
    match (
        worker,
        !placement.remote.is_empty(),
        effective_remote.is_empty(),
    ) {
        // Legacy `[placement.remote]` is strictly head-only and conflicts with worker `layer_range`.
        (Some(_), true, _) => Err(flm_common::Error::Config(
            MSG_WORKER_AND_HEAD_CONFLICT.to_owned(),
        )),
        // Workers emitted by `flm cluster plan` carry disjoint `[[placement.peers]]` entries
        // authorizing their O(1) downstream ring hop and head direct-return SSRF allowlist.
        (Some(range), false, _) => {
            for peer in &effective_remote {
                if peer.layers.overlaps(&range) {
                    return Err(flm_common::Error::Config(format!(
                        "{MSG_WORKER_AND_HEAD_CONFLICT}: peer {} range {} overlaps local worker range {range}",
                        peer.url, peer.layers
                    )));
                }
            }
            Ok(LayerRangeRole::Worker(range))
        }
        (None, _, false) => Ok(LayerRangeRole::Head(placement.clone())),
        (None, _, true) => Ok(LayerRangeRole::Single),
    }
}

/// Model-directory inputs needed to describe the head backend to API clients.
#[derive(Debug, Clone, Copy)]
pub struct HeadModelSource<'a> {
    /// Served model directory.
    pub model_dir: &'a Path,
    /// Operator `--arch` override, if any.
    pub arch_hint: Option<&'a str>,
}

/// Additional runtime/transport options applied when wrapping a worker or head backend.
#[derive(Debug)]
pub struct LayerRangeApplyOptions<'a> {
    /// Model-directory inputs for chat template & descriptor metadata.
    pub source: HeadModelSource<'a>,
    /// Optional HTTP request body cap propagated to head chunk sizing.
    pub max_body_bytes: Option<usize>,
    /// Optional LRU session cap per worker shard (`DEFAULT_MAX_WORKER_SESSIONS` when `None`).
    pub max_worker_sessions: Option<usize>,
    /// Optional speculative `(drafter, max_draft_k)` attached to the pipeline head.
    pub speculative_drafter: Option<(Box<dyn Drafter>, usize)>,
    /// Explicit opt-in for GPU DVFS pre-wake between cluster hops (strictly `false` by default).
    pub gpu_prewake: bool,
}

/// Applies `role` to `base`: wraps it (worker), replaces it (head) or returns it unchanged.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the range is outside the model, a peer cannot be
/// built, or the head's chat template / model descriptor cannot be resolved.
pub fn apply_layer_range_role(
    role: &LayerRangeRole,
    engine: &Arc<Engine>,
    base: Arc<dyn InferenceBackend>,
    model_name: &str,
    source: HeadModelSource<'_>,
) -> Result<Arc<dyn InferenceBackend>> {
    apply_layer_range_role_with_options(
        role,
        engine,
        base,
        model_name,
        LayerRangeApplyOptions {
            source,
            max_body_bytes: None,
            max_worker_sessions: None,
            speculative_drafter: None,
            gpu_prewake: false,
        },
    )
}

/// Returns the effective fitted maximum context window (in tokens) for `engine`, taking the
/// minimum of `engine.model.config.max_position_embeddings` and `engine.policy.kv_pages`.
#[must_use]
pub fn fitted_engine_max_context_tokens(engine: &Engine) -> usize {
    let model_max = engine.model.config.max_position_embeddings.max(1);
    let policy_kv_tokens = engine
        .policy
        .kv_pages
        .max_pages()
        .saturating_mul(engine.policy.kv_pages.tokens_per_page());
    if policy_kv_tokens > 0 {
        model_max.min(policy_kv_tokens)
    } else {
        model_max
    }
}

/// Applies `role` to `base` with full multi-phone worker session bounds, wire activation dtype,
/// ring/star topology, wavefront prefill micro-batch sizing, and speculative draft verification.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if the range is outside the model, a peer cannot be
/// built, or the head's chat template / model descriptor cannot be resolved.
pub fn apply_layer_range_role_with_options(
    role: &LayerRangeRole,
    engine: &Arc<Engine>,
    base: Arc<dyn InferenceBackend>,
    model_name: &str,
    options: LayerRangeApplyOptions<'_>,
) -> Result<Arc<dyn InferenceBackend>> {
    let fitted_max_context = fitted_engine_max_context_tokens(engine);
    match role {
        LayerRangeRole::Single => Ok(base),
        LayerRangeRole::Worker(spec) => {
            let max_sessions = options
                .max_worker_sessions
                .unwrap_or(DEFAULT_MAX_WORKER_SESSIONS)
                .max(1);
            let mut executor = LocalLayerRangeExecutor::new_with_streaming(
                Arc::clone(&engine.model),
                LayerRange {
                    start: spec.start,
                    end: spec.end,
                    device: WORKER_EXECUTOR_INDEX,
                },
                engine.policy.clone(),
                engine.slot_pool.clone(),
                engine.residency_template.clone(),
                engine.io_pool.clone(),
            )?
            .with_max_sessions(max_sessions);
            if options.gpu_prewake {
                executor = executor.with_gpu_prewake(true);
            }
            tracing::info!(
                start = spec.start,
                end = spec.end,
                max_sessions,
                max_context = executor.fitted_max_context_tokens(),
                gpu_prewake = options.gpu_prewake,
                "Serving sparse layer range as worker"
            );
            Ok(Arc::new(LayerRangeServingBackend::new(
                base,
                Arc::new(executor),
            )))
        }
        LayerRangeRole::Head(placement) => {
            let groups = placement.effective_layer_range_replica_groups();
            let resolved_dtype =
                resolve_wire_activation_dtype(placement.activation_dtype, groups.len());
            let mut pipeline = build_layer_range_pipeline_with_options(
                Arc::clone(&engine.model),
                &engine.policy,
                placement,
                None,
            )?
            .with_max_context(fitted_max_context);
            if placement.gpu_prewake || options.gpu_prewake {
                pipeline.set_gpu_prewake_enabled(true);
            }
            let effective_head_ctx = pipeline.effective_max_context();
            let source = options.source;
            let chat_template_style = flm_serve::backend::detect_chat_template_style(
                source.model_dir,
                ArchEvidence {
                    operator_override: source.arch_hint,
                    loaded_arch: Some(engine.model.spec().arch.as_str()),
                },
            )
            .map_err(|e| {
                flm_common::Error::Config(format!(
                    "{MSG_CHAT_TEMPLATE_DETECT_FAILED}: {} ({e})",
                    source.model_dir.display()
                ))
            })?;
            let model_descriptor =
                ModelDescriptor::from_model_dir(source.model_dir).map_err(|e| {
                    flm_common::Error::Config(format!(
                        "{MSG_MODEL_DESCRIPTOR_FAILED}: {} ({e})",
                        source.model_dir.display()
                    ))
                })?;
            let mut head_backend = LayerRangePipelineBackend::new(
                Arc::clone(engine),
                pipeline,
                model_name.to_owned(),
                chat_template_style,
                model_descriptor,
            );
            if let Some(max_body_bytes) = options.max_body_bytes {
                head_backend = head_backend.with_max_body_bytes(max_body_bytes);
            }
            if let Some(chunk_tokens) = placement.prefill_microbatch_tokens {
                head_backend = head_backend.with_layer_range_chunk_tokens(chunk_tokens);
            }
            let has_speculative = options.speculative_drafter.is_some();
            if let Some((drafter, draft_k)) = options.speculative_drafter {
                head_backend = head_backend.with_speculative_drafter(drafter, draft_k);
            }
            tracing::info!(
                stages = groups.len(),
                peers = placement.peers.len().max(placement.remote.len()),
                remote_layers = remote_layer_count(placement),
                max_context = effective_head_ctx,
                activation_dtype = ?resolved_dtype,
                topology = placement.topology.as_str(),
                prefill_microbatch = ?placement.prefill_microbatch_tokens,
                speculative = has_speculative,
                "Serving as layer-range pipeline head"
            );
            Ok(Arc::new(head_backend))
        }
    }
}

#[cfg(test)]
mod tests {
    use flm_config::placement::{ClusterPeerConfig, ClusterPeerRoles};

    use super::*;

    #[test]
    fn resolve_layer_range_role_promotes_cluster_peers_with_layer_range_to_head() {
        let placement = PlacementConfig {
            routing_mode: flm_config::placement::ClusterRoutingMode::LayerRangePipeline,
            peers: vec![ClusterPeerConfig {
                name: "worker-b".to_owned(),
                url: "http://127.0.0.1:19081".to_owned(),
                token_ref: None,
                tls_cert_fp: None,
                roles: ClusterPeerRoles::all(),
                layer_range: Some(LayerRangeSpec { start: 2, end: 4 }),
            }],
            ..PlacementConfig::default()
        };
        let role = resolve_layer_range_role(&placement, None)
            .expect("resolve_layer_range_role should succeed");
        assert_eq!(role, LayerRangeRole::Head(placement));
        assert_eq!(role.remote_layers(), 2);
    }

    #[test]
    fn resolve_layer_range_role_allows_worker_with_disjoint_ring_neighbor_peers() {
        let local_range = LayerRangeSpec { start: 6, end: 13 };
        let placement = PlacementConfig {
            layer_range: Some(local_range),
            routing_mode: flm_config::placement::ClusterRoutingMode::LayerRangePipeline,
            peers: vec![
                ClusterPeerConfig {
                    name: "phone-02".to_owned(),
                    url: "http://127.0.0.1:18082".to_owned(),
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::pipeline_only(),
                    layer_range: Some(LayerRangeSpec { start: 13, end: 20 }),
                },
                ClusterPeerConfig {
                    name: "phone-00".to_owned(),
                    url: "http://127.0.0.1:18080".to_owned(),
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles {
                        request_routing: true,
                        layer_range_worker: false,
                        mcp_tools: false,
                    },
                    layer_range: None,
                },
            ],
            ..PlacementConfig::default()
        };
        let role = resolve_layer_range_role(&placement, None);
        assert!(
            matches!(role, Ok(LayerRangeRole::Worker(r)) if r == local_range),
            "expected Worker({local_range}), got {role:?}"
        );

        // Overlapping peer range must still fail loudly.
        let mut overlapping = placement;
        overlapping.peers[0].layer_range = Some(LayerRangeSpec { start: 12, end: 18 });
        assert!(resolve_layer_range_role(&overlapping, None).is_err());

        // Legacy `[placement.remote]` paired with worker `layer_range` must still fail loudly.
        let legacy_conflict = PlacementConfig {
            layer_range: Some(local_range),
            remote: vec![flm_config::placement::RemoteLayerRangePeerConfig {
                url: "http://127.0.0.1:18082".to_owned(),
                layers: LayerRangeSpec { start: 13, end: 20 },
                token_ref: None,
            }],
            ..PlacementConfig::default()
        };
        assert!(resolve_layer_range_role(&legacy_conflict, None).is_err());
    }

    #[test]
    fn apply_layer_range_role_enforces_fitted_ctx_size_on_worker_and_head() {
        use flm_engine::device::RemoteLayerRangeRequest;

        const TRAINED_MAX_POS: usize = 1_048_576;
        const FITTED_CTX: usize = 512;
        const NUM_LAYERS: usize = 4;

        let tmp = tempfile::tempdir().expect("tempdir");
        let spec = flm_testkit::tiny::TinyBailingSpec {
            vocab_size: 1024,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: NUM_LAYERS,
            num_experts: 4,
            ..Default::default()
        };
        spec.create_in_dir(tmp.path()).expect("create tiny model");
        flm_testkit::tiny_tokenizer::write_tiny_tokenizer(tmp.path(), spec.vocab_size)
            .expect("write tokenizer");
        let cfg_path = tmp.path().join("config.json");
        let mut cfg_val: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&cfg_path).expect("read config.json"))
                .expect("parse config.json");
        cfg_val["max_position_embeddings"] = serde_json::Value::from(TRAINED_MAX_POS as u64);
        std::fs::write(
            &cfg_path,
            serde_json::to_string_pretty(&cfg_val).expect("serialize config.json"),
        )
        .expect("write config.json");

        let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let raw_model = flm_model::loader::load_model_from_dir_with_arch_and_layer_mask(
            dev,
            tmp.path(),
            None,
            ActiveLayerMask::All,
        )
        .expect("load model");
        assert_eq!(raw_model.config.max_position_embeddings, TRAINED_MAX_POS);

        let capped_model = crate::backend::cap_model_max_position_embeddings(raw_model, FITTED_CTX);
        let tokenizer = flm_tokenizer::load_tokenizer_from_dir(tmp.path()).expect("tokenizer");
        let mut engine = Engine::with_stream_options(
            Arc::new(capped_model),
            tokenizer,
            flm_common::GenerationConfig::default(),
            flm_stream::StreamOptions::default(),
        )
        .expect("engine");
        let tpp = flm_common::policy::DEFAULT_TOKENS_PER_PAGE;
        engine.policy.kv_pages = flm_common::policy::PageBudget::Auto {
            max_pages: FITTED_CTX.div_ceil(tpp),
            tokens_per_page: tpp,
        };
        assert_eq!(fitted_engine_max_context_tokens(&engine), FITTED_CTX);

        let engine = Arc::new(engine);
        let base_backend: Arc<dyn InferenceBackend> = Arc::new(
            crate::cmd::serve::build_serve_runtime_backend_default(
                Arc::clone(&engine),
                "tiny-ctx-test".to_owned(),
                crate::backend::BackendKind::Cpu,
                tmp.path(),
                None,
            )
            .expect("base runtime backend"),
        );

        // 1. Worker role strictly enforces fitted_max_context == FITTED_CTX and rejects seq_pos >= FITTED_CTX.
        let worker_backend = apply_layer_range_role(
            &LayerRangeRole::Worker(LayerRangeSpec { start: 2, end: 4 }),
            &engine,
            Arc::clone(&base_backend),
            "tiny-ctx-test",
            HeadModelSource {
                model_dir: tmp.path(),
                arch_hint: None,
            },
        )
        .expect("worker backend");
        let worker_exec = worker_backend
            .layer_range_executor()
            .expect("worker must expose layer_range_executor");
        assert_eq!(worker_exec.fitted_max_context(), Some(FITTED_CTX));
        let over_ctx_req = RemoteLayerRangeRequest {
            hidden_state: vec![0.0_f32; spec.hidden_size],
            batch_tokens: 1,
            hidden_size: spec.hidden_size,
            start_layer: 2,
            end_layer: 4,
            seq_pos: FITTED_CTX,
            session_id: None,
            tokens: None,
            capture_speculative_snapshots: false,
        };
        let err = worker_exec
            .forward_layer_range(&over_ctx_req)
            .expect_err("worker must reject seq_pos + batch_tokens > fitted max_context");
        assert!(
            err.to_string().contains(&FITTED_CTX.to_string()),
            "expected error citing {FITTED_CTX}, got: {err}"
        );

        // 2. Distributed head role (both hybrid and 0..0 coordinator) strictly caps max_context_length.
        for remote_start in [2usize, 0usize] {
            let placement = PlacementConfig {
                routing_mode: flm_config::placement::ClusterRoutingMode::LayerRangePipeline,
                peers: vec![ClusterPeerConfig {
                    name: "worker-b".to_owned(),
                    url: "http://127.0.0.1:19091".to_owned(),
                    token_ref: None,
                    tls_cert_fp: None,
                    roles: ClusterPeerRoles::pipeline_only(),
                    layer_range: Some(LayerRangeSpec {
                        start: remote_start,
                        end: NUM_LAYERS,
                    }),
                }],
                ..PlacementConfig::default()
            };
            let head_backend = apply_layer_range_role(
                &LayerRangeRole::Head(placement),
                &engine,
                Arc::clone(&base_backend),
                "tiny-ctx-test",
                HeadModelSource {
                    model_dir: tmp.path(),
                    arch_hint: None,
                },
            )
            .expect("head backend");
            assert_eq!(
                head_backend.max_context_length(),
                Some(FITTED_CTX),
                "head backend (remote_start={remote_start}) must advertise capped context {FITTED_CTX}"
            );
        }
    }
}
