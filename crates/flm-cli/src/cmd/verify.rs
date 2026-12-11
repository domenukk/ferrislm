//! Layer parity verification against golden reference traces.

use std::{path::Path, sync::Arc};

use flm_common::Result;
use flm_engine::{LayerParityReport, LayerReferenceOutputs, LayerVerifier};
use flm_model::{
    ModelConfig,
    arch::{ArchRegistry, Architecture},
    model::{LayerState, Model},
};
use gpu_compute::ComputeDevice;
use serde::{Deserialize, Serialize};

use crate::backend::{BackendKind, init_context};

const FILE_CONFIG_JSON: &str = "config.json";
const FILE_GOLDEN_TRACE: &str = "golden_trace.json";
const FILE_HF_GOLDEN_TRACE: &str = "hf_golden_trace.json";
const DEFAULT_VERIFY_TOLERANCE: f64 = 1e-4;
const MLX_GOLDEN_VERIFY_TOLERANCE: f64 = 2e-2;

/// Reference engine backend source to verify layer outputs against.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Default, Serialize, Deserialize)]
pub enum ReferenceSource {
    /// Apple Silicon MLX reference trace format (Bailing / MLX).
    #[default]
    Mlx,
    /// Hugging Face / `PyTorch` CPU fp32 reference trace format (multi-family baseline).
    Hf,
}

/// Per-layer reference data in golden trace JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerTraceData {
    /// Layer index.
    pub layer: usize,
    /// Injected input hidden state vector.
    pub input: Vec<f32>,
    /// Post input layernorm reference.
    pub input_norm: Option<Vec<f32>>,
    /// Attention output reference.
    pub attn_out: Option<Vec<f32>>,
    /// Post attention layernorm reference.
    pub post_norm: Option<Vec<f32>>,
    /// Router logits reference.
    pub router_logits: Option<Vec<f32>>,
    /// MLP / `MoE` output reference.
    pub mlp_out: Option<Vec<f32>>,
    /// Final residual layer output reference.
    pub residual_out: Option<Vec<f32>>,
    /// Router top-k expert indices.
    pub expert_indices: Option<Vec<usize>>,
}

/// Full golden trace schema exported by `scripts/dump_trace.py` or HF trace dumper.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoldenTrace {
    /// List of per-layer trace vectors.
    pub layers: Vec<LayerTraceData>,
}

/// GPU verification harness executing layerwise GPU comparisons (`L88.A.1`).
pub struct GpuVerificationHarness {
    context: Arc<dyn ComputeDevice>,
    kernels: flm_ops::registry::KernelRegistry,
    weights: flm_model::model::GraphWeights,
    state: flm_model::model::ModelState,
}

impl std::fmt::Debug for GpuVerificationHarness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuVerificationHarness")
            .finish_non_exhaustive()
    }
}

impl GpuVerificationHarness {
    /// Initialize GPU verification state when `backend` is not [`BackendKind::Cpu`].
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if kernel compilation, weight upload, or device state allocation fails.
    pub fn try_init(
        context: &Arc<dyn ComputeDevice>,
        model: &Model,
        backend: BackendKind,
    ) -> Result<Option<Self>> {
        let device: Arc<dyn ComputeDevice> = Arc::clone(context);

        if backend == BackendKind::Cpu || (backend == BackendKind::Auto && context.name() == "cpu")
        {
            return Ok(None);
        }

        if context.name() == "cpu" {
            return Err(flm_common::Error::Compute(format!(
                "Cannot initialize GPU verification harness: device '{}' is incompatible with {backend:?} backend",
                context.name()
            )));
        }

        let kernels = match flm_ops::registry::KernelRegistry::new(device) {
            Ok(k) => k,
            Err(err) => {
                return Err(flm_common::Error::Compute(format!(
                    "Failed to initialize kernel registry for verification: {err}"
                )));
            }
        };
        let weights = match flm_model::model::GraphWeights::upload(model) {
            Ok(w) => w,
            Err(err) => {
                return Err(flm_common::Error::Compute(format!(
                    "Failed to upload graph weights for verification: {err}"
                )));
            }
        };
        let mut state = model.create_state();
        if let Err(err) = state.allocate_device(context.as_ref(), 128) {
            return Err(flm_common::Error::Compute(format!(
                "Failed to allocate device state for verification: {err}"
            )));
        }
        Ok(Some(Self {
            context: Arc::clone(context),
            kernels,
            weights,
            state,
        }))
    }

    /// Execute GPU verification for `layer_idx` and return the relative L2 residual distance (`L88.A.1`).
    ///
    /// # Errors
    /// Propagates GPU dispatch or readback errors instead of swallowing them into `None`.
    pub fn verify_layer(
        &self,
        model: &Model,
        layer_idx: flm_common::LayerIdx,
        h_in: &[f32],
        expected_out: &[f32],
    ) -> Result<f64> {
        LayerVerifier::verify_layer_gpu(
            model,
            &self.context,
            &self.kernels,
            &self.weights,
            &self.state,
            layer_idx,
            flm_engine::LayerGpuVerificationPair {
                h_in,
                cpu_residual_out: expected_out,
            },
        )
    }
}

fn compute_exact_cpu_layer_residual(
    layer: &flm_model::model::DecoderLayer,
    input: &[f32],
) -> Vec<f32> {
    flm_quant::q8_act::with_exact_f32_activations(|| {
        let hidden_dim = input.len();
        let mut h_out = input.to_vec();
        let mut h_norm = vec![0.0f32; hidden_dim];
        let mut h_attn = vec![0.0f32; hidden_dim];
        let mut m_in = vec![0.0f32; hidden_dim];
        let mut h_mlp = vec![0.0f32; hidden_dim];

        layer.input_layernorm.forward(input, &mut h_norm);
        let mut cpu_state = LayerState::for_layer(layer);
        match LayerVerifier::forward_attention_injection(
            layer,
            &mut cpu_state,
            0,
            &h_norm,
            &mut h_attn,
        ) {
            Ok(()) => {
                for (idx, val) in h_out.iter_mut().enumerate() {
                    if let Some(&res) = h_attn.get(idx) {
                        *val += res;
                    }
                }
                layer.post_attention_layernorm.forward(&h_out, &mut m_in);
                if LayerVerifier::forward_mlp_injection(layer, &m_in, &mut h_mlp, None, None) {
                    for (idx, val) in h_out.iter_mut().enumerate() {
                        if let Some(&mlp) = h_mlp.get(idx) {
                            *val += mlp;
                        }
                    }
                }
            }
            Err(err) => {
                tracing::debug!(
                    "Attention injection failed for layer {}: {err}",
                    layer.layer_idx.get()
                );
            }
        }
        Model::apply_t1_guard(&mut h_out, &std::sync::atomic::AtomicUsize::new(0));
        h_out
    })
}

fn verify_golden_trace(
    model: &Model,
    context: &Arc<dyn ComputeDevice>,
    path: &Path,
    backend: BackendKind,
) -> Result<Vec<LayerParityReport>> {
    crate::out_println!("Loading reference trace from {}...", path.display());
    // Read the trace whole rather than streaming it: `from_reader` over an unbuffered `File`
    // pulls one byte at a time, which costs seconds on a multi-megabyte golden trace.
    let bytes = std::fs::read(path)?;
    let golden: GoldenTrace = serde_json::from_slice(&bytes)?;
    let gpu_harness = GpuVerificationHarness::try_init(context, model, backend)?;

    let mut out_reports = Vec::with_capacity(model.layers.len());
    for (i, layer) in model.layers.iter().enumerate() {
        let mut layer_state = LayerState::for_layer(layer);
        if let Some(trace_data) = golden.layers.get(i) {
            let ref_outputs = LayerReferenceOutputs {
                ref_input_norm: trace_data.input_norm.as_deref(),
                ref_attn_out: trace_data.attn_out.as_deref(),
                ref_post_norm: trace_data.post_norm.as_deref(),
                ref_router_logits: trace_data.router_logits.as_deref(),
                ref_mlp_out: trace_data.mlp_out.as_deref(),
                ref_residual_out: trace_data.residual_out.as_deref(),
                ref_expert_indices: trace_data.expert_indices.as_deref(),
            };
            let mut report = flm_quant::q8_act::with_exact_f32_activations(|| {
                LayerVerifier::verify_layer_injection(
                    layer,
                    &mut layer_state,
                    0,
                    &trace_data.input,
                    ref_outputs,
                )
            })?;
            if let Some(harness) = &gpu_harness {
                let cpu_h_out = compute_exact_cpu_layer_residual(layer, &trace_data.input);
                let gpu_l2 =
                    harness.verify_layer(model, layer.layer_idx, &trace_data.input, &cpu_h_out)?;
                report.gpu_rel_l2 = Some(gpu_l2);
            }
            out_reports.push(report);
        }
    }
    Ok(out_reports)
}

fn verify_synthetic_trace(
    model: &Model,
    context: &Arc<dyn ComputeDevice>,
    hidden_dim: usize,
    against: ReferenceSource,
    backend: BackendKind,
) -> Result<Vec<LayerParityReport>> {
    crate::out_println!(
        "No external trace supplied; generating synthetic deterministic reference vectors (against: {against:?})...",
    );
    let gpu_harness = GpuVerificationHarness::try_init(context, model, backend)?;
    let mut out_reports = Vec::with_capacity(model.layers.len());

    for layer in &model.layers {
        let mut layer_state = LayerState::for_layer(layer);
        // Deterministic normalized test pattern
        let mut test_input = vec![0.0f32; hidden_dim];
        for (idx, v) in test_input.iter_mut().enumerate() {
            let rem = match u8::try_from(idx % 17).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0_u8,
            };
            let val = (f32::from(rem) - 8.0) * 0.05;
            *v = val;
        }

        let h_out = compute_exact_cpu_layer_residual(layer, &test_input);

        // Verify layer execution self-consistency
        let mut report = flm_quant::q8_act::with_exact_f32_activations(|| {
            LayerVerifier::verify_layer_injection(
                layer,
                &mut layer_state,
                0,
                &test_input,
                LayerReferenceOutputs::default(),
            )
        })?;
        if let Some(harness) = &gpu_harness {
            let gpu_l2 = harness.verify_layer(model, layer.layer_idx, &test_input, &h_out)?;
            report.gpu_rel_l2 = Some(gpu_l2);
        }
        out_reports.push(report);
    }
    Ok(out_reports)
}

/// Load model weights from `model_dir`, or construct a zero-initialized synthetic model
/// only when `allow_synthetic_zeros` is explicitly `true` (`L139.B.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] when `SafeTensors::has_weights_in_dir(model_dir)` is `false`
/// and `allow_synthetic_zeros` is `false`.
pub fn load_or_create_dummy_model(
    context: &Arc<dyn ComputeDevice>,
    model_dir: &Path,
    arch: Option<&str>,
    resolved: &dyn Architecture,
    config_json: &serde_json::Value,
    is_golden_trace: bool,
    allow_synthetic_zeros: bool,
) -> Result<Model> {
    if flm_safetensors::SafeTensors::has_weights_in_dir(model_dir) {
        if is_golden_trace {
            flm_model::load_model_from_dir_with_adapters(
                Arc::clone(context),
                model_dir,
                arch,
                false,
                false,
            )
        } else {
            flm_model::load_model_from_dir_with_arch(Arc::clone(context), model_dir, arch)
        }
    } else if allow_synthetic_zeros {
        match ModelConfig::deserialize(config_json) {
            Ok(config) => {
                crate::out_println!(
                    "Notice: model weights (model.safetensors / model.safetensors.index.json) not found in {}; using zero-initialized dummy model (--allow-synthetic-zeros)",
                    model_dir.display()
                );
                Ok(Model::zeros(Arc::clone(context), &config))
            }
            Err(err) => {
                tracing::debug!("Failed to deserialize config_json directly: {err}");
                let spec = resolved
                    .spec(config_json)
                    .map_err(|e| flm_common::Error::Config(format!("{e}")))?;
                let dummy_config = ModelConfig::from_spec(&spec);
                crate::out_println!(
                    "Notice: model weights (model.safetensors / model.safetensors.index.json) not found in {}; using synthetic dummy model for architecture '{}' (--allow-synthetic-zeros)",
                    model_dir.display(),
                    resolved.id()
                );
                Ok(Model::zeros(Arc::clone(context), &dummy_config))
            }
        }
    } else {
        Err(flm_common::Error::Config(format!(
            "model weights (model.safetensors / model.safetensors.index.json) not found in {}; pass --allow-synthetic-zeros to verify with synthetic zero weights",
            model_dir.display()
        )))
    }
}

fn resolve_trace_file(
    model_dir: &Path,
    trace_path: Option<&Path>,
    against: ReferenceSource,
) -> Option<std::path::PathBuf> {
    if let Some(p) = trace_path {
        return Some(p.to_path_buf());
    }
    let default_trace_path = match against {
        ReferenceSource::Mlx => model_dir.join(FILE_GOLDEN_TRACE),
        ReferenceSource::Hf => model_dir.join(FILE_HF_GOLDEN_TRACE),
    };
    if default_trace_path.exists() {
        Some(default_trace_path)
    } else {
        None
    }
}

fn execute_verification(
    model: &Model,
    context: &Arc<dyn ComputeDevice>,
    trace_file: Option<&Path>,
    against: ReferenceSource,
    hidden_size: usize,
    backend: BackendKind,
) -> Result<Vec<LayerParityReport>> {
    if let Some(path) = trace_file {
        verify_golden_trace(model, context, path, backend)
    } else {
        verify_synthetic_trace(model, context, hidden_size, against, backend)
    }
}

#[derive(Debug, Serialize)]
struct VerifyLayerParityJson {
    layer_idx: usize,
    input_norm_rel_l2: f64,
    attention_rel_l2: f64,
    post_attn_norm_rel_l2: f64,
    mlp_rel_l2: f64,
    residual_out_rel_l2: f64,
    gpu_rel_l2: Option<f64>,
    expert_indices_matched: bool,
    passed: bool,
}

#[derive(Debug, Serialize)]
struct VerifyParityReportJson {
    passed: bool,
    reference: ReferenceSource,
    is_golden_trace: bool,
    require_gpu: bool,
    tolerance: f64,
    num_layers: usize,
    gpu_verified_layer_count: usize,
    layers: Vec<VerifyLayerParityJson>,
    error: Option<String>,
}

/// Validate and print parity verification results for `num_layers` layers (`L88.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Compute`] if `gpu_verified_layer_count != num_layers` when
/// `require_gpu` is `true`, or if any layer exceeds CPU (`tol`) or GPU (`5e-3`) tolerance.
pub fn report_verification_results(
    reports: &[LayerParityReport],
    num_layers: usize,
    against: ReferenceSource,
    is_golden_trace: bool,
    require_gpu: bool,
) -> Result<()> {
    let tol = if is_golden_trace && against == ReferenceSource::Mlx {
        MLX_GOLDEN_VERIFY_TOLERANCE
    } else {
        DEFAULT_VERIFY_TOLERANCE
    };
    let table = LayerVerifier::format_table(reports, tol);
    crate::out_println!("{table}");

    let validation = LayerVerifier::validate_parity_reports(reports, num_layers, tol, require_gpu);
    if crate::output::is_json() {
        let gpu_verified_count = reports.iter().filter(|r| r.gpu_rel_l2.is_some()).count();
        let layers_json: Vec<VerifyLayerParityJson> = reports
            .iter()
            .map(|r| {
                let layer_passed = if require_gpu {
                    r.is_within_tolerance(tol)
                } else {
                    r.is_within_cpu_tolerance(tol)
                };
                VerifyLayerParityJson {
                    layer_idx: r.layer.get(),
                    input_norm_rel_l2: r.input_norm_rel_l2,
                    attention_rel_l2: r.attention_rel_l2,
                    post_attn_norm_rel_l2: r.post_attn_norm_rel_l2,
                    mlp_rel_l2: r.mlp_rel_l2,
                    residual_out_rel_l2: r.residual_out_rel_l2,
                    gpu_rel_l2: r.gpu_rel_l2,
                    expert_indices_matched: r.expert_indices_matched,
                    passed: layer_passed,
                }
            })
            .collect();
        let (passed, err_msg) = match &validation {
            Ok(_) => (true, None),
            Err(err) => (false, Some(err.to_string())),
        };
        crate::out_json!(&VerifyParityReportJson {
            passed,
            reference: against,
            is_golden_trace,
            require_gpu,
            tolerance: tol,
            num_layers,
            gpu_verified_layer_count: gpu_verified_count,
            layers: layers_json,
            error: err_msg,
        });
    }

    match validation {
        Ok(gpu_verified_layer_count) => {
            crate::out_println!(
                "Parity Verification Result: PASS (all {} layers within tolerance, gpu_verified_layer_count={gpu_verified_layer_count}, reference: {against:?})",
                reports.len()
            );
            Ok(())
        }
        Err(err) => {
            tracing::error!(
                error = %err,
                ?against,
                "Parity Verification Result: FAIL (one or more layers exceeded tolerance)"
            );
            crate::out_println!(
                "Parity Verification Result: FAIL (one or more layers exceeded tolerance against {against:?}: {err})"
            );
            Err(err)
        }
    }
}

/// Run layer-by-layer parity verification against a golden reference trace or self-consistency run.
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `.safetensors` weights are missing, or [`flm_common::Error`]
/// if model files or golden trace cannot be opened or if verification fails.
pub fn run_verify(
    model_dir: &Path,
    arch: Option<&str>,
    trace_path: Option<&Path>,
    against: ReferenceSource,
    backend: BackendKind,
) -> Result<()> {
    run_verify_with_synthetic_zeros(model_dir, arch, trace_path, against, backend, false)
}

/// Run layer-by-layer parity verification, optionally permitting synthetic all-zero weights (`--allow-synthetic-zeros`, `L139.B.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `.safetensors` weights are missing and `allow_synthetic_zeros` is `false`.
pub fn run_verify_with_synthetic_zeros(
    model_dir: &Path,
    arch: Option<&str>,
    trace_path: Option<&Path>,
    against: ReferenceSource,
    backend: BackendKind,
    allow_synthetic_zeros: bool,
) -> Result<()> {
    let config_path = model_dir.join(FILE_CONFIG_JSON);
    if !config_path.exists() {
        return Err(flm_common::Error::Config(format!(
            "{FILE_CONFIG_JSON} not found in {}",
            model_dir.display()
        )));
    }

    let config_bytes = std::fs::read(&config_path)?;
    let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;
    let resolved = ArchRegistry::resolve(arch, &config_json)
        .map_err(|e| flm_common::Error::Config(format!("{e}")))?;
    let spec = resolved
        .spec(&config_json)
        .map_err(|e| flm_common::Error::Config(format!("{e}")))?;

    let trace_file = resolve_trace_file(model_dir, trace_path, against);
    let is_golden_trace = trace_file.is_some();

    let context = init_context(backend)?;
    let model = load_or_create_dummy_model(
        &context,
        model_dir,
        arch,
        resolved,
        &config_json,
        is_golden_trace,
        allow_synthetic_zeros,
    )?;

    let reports = execute_verification(
        &model,
        &context,
        trace_file.as_deref(),
        against,
        spec.dims.hidden_size,
        backend,
    )?;

    let require_gpu =
        backend != BackendKind::Cpu && !(backend == BackendKind::Auto && context.name() == "cpu");
    report_verification_results(
        &reports,
        model.layers.len(),
        against,
        is_golden_trace,
        require_gpu,
    )
}
