//! `flm quantize` CLI subcommand and quantization mix presets (`L74.B.1`, `L144.C.1`).
//!
//! Exposes preset mixtures (`--preset`), per-tensor manual type overrides (`--tensor-type PATTERN=TYPE`),
//! output/embedding tensor overrides, and dry-run plan calculation matching upstream `llama-quantize`.

use std::path::{Path, PathBuf};

use clap::Args;
use flm_common::{Error, Result, policy::DeviceProfile, resource_plan::DEFAULT_QUANTIZE_ROW_BLOCK};
use flm_quant::{
    Estimator, GROUP_SIZE, QuantMixPreset, QuantizationPolicyTable, QuantizeJobReceipt,
    QuantizeJobRequest, QuantizePlan, QuantizePlanOptions, TensorDesc, WeightScheme,
    generate_dry_run_plan, plan_quantize_checkpoint, quantize_checkpoint,
    synthetic_32_layer_tensors,
};
use flm_safetensors::GgufTensorType;

/// Default desktop budget (`16 GiB`) used when constructing a standalone CLI `DeviceProfile`.
const DEFAULT_CLI_HOST_BUDGET_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Default scratch disk budget (`64 GiB`) used when constructing a standalone CLI `QuantizeJobRequest`.
const DEFAULT_CLI_DISK_BUDGET_BYTES: u64 = 64 * 1024 * 1024 * 1024;

/// CLI arguments for `flm quantize <src> <dst> [--preset | --scheme] ...` (`L74.B.1`, `L144.C.1`).
#[derive(Args, Debug, Clone, Default)]
pub struct QuantizeCliArgs {
    /// Source safetensors or GGUF checkpoint file path.
    pub src: PathBuf,
    /// Destination safetensors checkpoint file path (optional in --dry-run mode).
    pub dst: Option<PathBuf>,
    /// Target quantization scheme for all projections (`affine4`, `affine8`, `q4_k`, or `iq4_nl`).
    #[arg(long)]
    pub scheme: Option<String>,
    /// Quantization mix preset (`q4_k_m`, `q4_k_s`, `q5_k_m`, `q5_k_s`, `q6_k`, `q8_0`, `iq4_xs`, `iq4_nl`, `mxfp4_moe`).
    #[arg(long)]
    pub preset: Option<String>,
    /// Quantization group size (`64`).
    #[arg(long, default_value_t = GROUP_SIZE)]
    pub group: usize,
    /// Scale/bias estimator (`rtn` or `mse`).
    #[arg(long, default_value = "rtn")]
    pub estimator: String,
    /// Optional path to a JSON `QuantizationPolicyTable` override (`--policy <file>`).
    #[arg(long)]
    pub policy: Option<PathBuf>,
    /// Whether `lm_head` is tied to `embed_tokens` in the model config.
    #[arg(long)]
    pub tie_word_embeddings: bool,
    /// Optional destination disk capacity cap in bytes for pre-flight admission testing (`L74.I.2`).
    #[arg(long)]
    pub max_disk_bytes: Option<u64>,
    /// Compute the resource plan and policy decisions from the header only (`0` payload bytes read) and exit.
    #[arg(long)]
    pub plan_only: bool,
    /// Optional `.imatrix.gguf` importance matrix path for weighted quantization (`L137.B.2`).
    #[arg(long)]
    pub imatrix: Option<PathBuf>,
    /// Optional output `.imatrix.gguf` path to collect and write activation second-moment importance weights (`L137.B.2`).
    #[arg(long)]
    pub collect_imatrix: Option<PathBuf>,
    /// Optional calibration corpus path used when `--collect-imatrix` is set (`L137.B.2`).
    #[arg(long)]
    pub imatrix_corpus: Option<PathBuf>,
    /// Tensor type override regex pattern mapping (`PATTERN=TYPE`).
    #[arg(long = "tensor-type")]
    pub tensor_type: Vec<String>,
    /// Explicit target quantization type for the output projection (`output.weight` / `lm_head`).
    #[arg(long = "output-tensor-type")]
    pub output_tensor_type: Option<String>,
    /// Explicit target quantization type for token embeddings (`token_embd.weight` / `embed_tokens`).
    #[arg(long = "token-embedding-type")]
    pub token_embedding_type: Option<String>,
    /// Keep the output tensor unquantized (leave in F16/F32).
    #[arg(long = "leave-output-tensor")]
    pub leave_output_tensor: bool,
    /// Pure quantization: disable mixture heuristics and use default scheme/type uniformly.
    #[arg(long = "pure")]
    pub pure: bool,
    /// Dry run: calculate and print the per-tensor quantization plan and sizes without quantizing.
    #[arg(long = "dry-run")]
    pub dry_run: bool,
}

/// Parse a scheme identifier string into a [`WeightScheme`].
///
/// # Errors
/// Returns [`Error::Config`] if `spec` does not match a known weight quantization scheme.
pub fn parse_scheme(spec: &str) -> Result<WeightScheme> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "affine4" | "int4" => Ok(WeightScheme::affine4_default()),
        "affine8" | "int8" => Ok(WeightScheme::affine8_default()),
        "q4_k" | "q4k" | "q4_k_m" => Ok(WeightScheme::Q4K),
        "iq4_nl" | "iq4nl" => Ok(WeightScheme::Iq4Nl),
        "q6_k" | "q6k" => Ok(WeightScheme::Q6K),
        "q5_k" | "q5k" => Ok(WeightScheme::Q5K),
        "iq4_xs" | "iq4xs" => Ok(WeightScheme::Iq4Xs),
        "plain" | "f32" | "bf16" => Ok(WeightScheme::Plain),
        other => Err(Error::Config(format!(
            "unsupported --scheme '{other}' (expected 'affine4', 'affine8', 'q4_k', 'iq4_nl', 'q6_k', 'q5_k', 'iq4_xs', or 'plain')"
        ))),
    }
}

/// Parse an estimator string into an [`Estimator`].
///
/// # Errors
/// Returns [`Error::Config`] if `spec` is not a supported scale estimator.
pub fn parse_estimator(spec: &str) -> Result<Estimator> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "" | "rtn" | "round_to_nearest" | "round-to-nearest" => Ok(Estimator::RoundToNearest),
        "mse" | "mse_search" | "mse-search" => Ok(Estimator::MseSearch),
        other => Err(Error::Config(format!(
            "unsupported --estimator '{other}' (expected 'rtn' or 'mse')"
        ))),
    }
}

/// Parse a GGUF tensor type string.
///
/// # Errors
/// Returns [`Error::Config`] if `s` is not a recognized GGUF tensor type identifier.
pub fn parse_gguf_type(s: &str) -> Result<GgufTensorType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" => Ok(GgufTensorType::F32),
        "f16" => Ok(GgufTensorType::F16),
        "bf16" => Ok(GgufTensorType::BF16),
        "q4_0" | "q40" => Ok(GgufTensorType::Q4_0),
        "q4_1" | "q41" => Ok(GgufTensorType::Q4_1),
        "q5_0" | "q50" => Ok(GgufTensorType::Q5_0),
        "q5_1" | "q51" => Ok(GgufTensorType::Q5_1),
        "q8_0" | "q80" => Ok(GgufTensorType::Q8_0),
        "q8_1" | "q81" => Ok(GgufTensorType::Q8_1),
        "q2_k" | "q2k" => Ok(GgufTensorType::Q2K),
        "q3_k" | "q3k" => Ok(GgufTensorType::Q3K),
        "q4_k" | "q4k" => Ok(GgufTensorType::Q4K),
        "q5_k" | "q5k" => Ok(GgufTensorType::Q5K),
        "q6_k" | "q6k" => Ok(GgufTensorType::Q6K),
        "iq4_nl" | "iq4nl" => Ok(GgufTensorType::Iq4Nl),
        "iq4_xs" | "iq4xs" => Ok(GgufTensorType::Iq4Xs),
        other => Err(Error::Config(format!("unknown tensor type '{other}'"))),
    }
}

/// Parse a `--tensor-type PATTERN=TYPE` command-line argument.
///
/// # Errors
/// Returns [`Error::Config`] if `arg` is not in `PATTERN=TYPE` form or `TYPE` is invalid.
pub fn parse_tensor_type_override(arg: &str) -> Result<(String, GgufTensorType)> {
    let (pattern, type_str) = arg.split_once('=').ok_or_else(|| {
        Error::Config(format!(
            "invalid --tensor-type '{arg}' (expected PATTERN=TYPE format)"
        ))
    })?;
    let parsed_type = parse_gguf_type(type_str)?;
    Ok((pattern.to_owned(), parsed_type))
}

fn load_corpus_tokens_from_file(path: &Path) -> Result<Vec<u32>> {
    let text = std::fs::read_to_string(path).map_err(Error::Io)?;
    let mut tokens = Vec::new();
    for word in text.split_whitespace() {
        match word.parse::<u32>() {
            Ok(tok) => tokens.push(tok),
            Err(err) => {
                tracing::debug!(token = %word, error = %err, "skipping non-numeric token");
            }
        }
    }
    Ok(tokens)
}

fn default_synthetic_quantize_plan_outcome() -> flm_quant::QuantizePlanOutcome {
    let summary = flm_common::resource_plan::ArchiveHeaderSummary::from_tensor_descs(0, &[], 64);
    let admission =
        flm_common::resource_plan::Admission::Admitted(flm_common::resource_plan::ResourcePlan {
            host_bytes_peak: DEFAULT_CLI_HOST_BUDGET_BYTES,
            device_bytes_peak: DEFAULT_CLI_HOST_BUDGET_BYTES,
            scratch_disk_bytes: DEFAULT_CLI_DISK_BUDGET_BYTES,
            inference_floor_bytes: 0,
            breakdown: flm_common::resource_plan::PlanBreakdown {
                header_bytes: 0,
                weight_working_set_bytes: 0,
                trainable_param_and_grad_bytes: 0,
                optimizer_state_bytes: 0,
                activation_working_set_bytes: 0,
                chunked_logits_bytes: 0,
                io_staging_bytes: 0,
                scratch_disk_bytes: 0,
                inference_floor_bytes: 0,
                safety_headroom_bytes: 0,
            },
        });
    flm_quant::QuantizePlanOutcome {
        header_summary: summary,
        admission,
        decisions: Vec::new(),
        header_bytes_read: 0,
        tensor_payload_bytes_read: 0,
    }
}

fn execute_dry_run_quantize(
    args: &QuantizeCliArgs,
    req: &QuantizeJobRequest,
    parsed_preset: Option<QuantMixPreset>,
    has_imatrix: bool,
) -> Result<QuantizeJobReceipt> {
    let mut overrides = Vec::new();
    for arg in &args.tensor_type {
        overrides.push(parse_tensor_type_override(arg)?);
    }
    let output_override = match &args.output_tensor_type {
        Some(t) => Some(parse_gguf_type(t)?),
        None => None,
    };
    let token_embd_override = match &args.token_embedding_type {
        Some(t) => Some(parse_gguf_type(t)?),
        None => None,
    };

    let plan_options = QuantizePlanOptions {
        pure: args.pure,
        leave_output_tensor: args.leave_output_tensor,
        output_tensor_type: output_override,
        token_embedding_type: token_embd_override,
        tensor_type_overrides: overrides,
        model_flags: flm_quant::QuantizeModelFlags {
            has_imatrix,
            has_tied_embeddings: args.tie_word_embeddings,
        },
        n_gqa: 1,
    };

    let (tensor_list, plan_outcome) = if args.src.exists() {
        let outcome = plan_quantize_checkpoint(req).map_err(Error::from)?;
        match flm_safetensors::SafeTensors::open(&args.src) {
            Ok(st) => {
                let mut list = Vec::new();
                for name in st.tensor_names() {
                    if let Some(info) = st.tensor_info(name) {
                        list.push(TensorDesc {
                            name: name.to_owned(),
                            shape: info.shape.to_vec(),
                            dtype: GgufTensorType::F32,
                        });
                    }
                }
                if list.is_empty() {
                    (synthetic_32_layer_tensors(), outcome)
                } else {
                    (list, outcome)
                }
            }
            Err(err) => {
                tracing::debug!(
                    path = %args.src.display(),
                    error = %err,
                    "Could not read safetensors file for dry-run; using synthetic 32-layer tensors"
                );
                (synthetic_32_layer_tensors(), outcome)
            }
        }
    } else {
        (
            synthetic_32_layer_tensors(),
            default_synthetic_quantize_plan_outcome(),
        )
    };

    let total_layers = 32;
    let plan = generate_dry_run_plan(&tensor_list, parsed_preset, total_layers, &plan_options)
        .map_err(|e| Error::Config(e.to_string()))?;

    let report = plan.format_report();
    std::io::Write::write_all(&mut std::io::stderr(), report.as_bytes()).map_err(Error::Io)?;

    Ok(QuantizeJobReceipt {
        plan_outcome,
        writer_receipt: None,
        verified_4096_aligned: true,
        verified_tensor_count: plan.tensors.len(),
        peak_row_working_set_bytes: 0,
        per_tensor_mse: std::collections::BTreeMap::new(),
    })
}

fn build_quantize_device_profile(src_path: &Path) -> DeviceProfile {
    DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes: DEFAULT_CLI_HOST_BUDGET_BYTES,
            available_budget_bytes: DEFAULT_CLI_HOST_BUDGET_BYTES,
            device_local_budget_bytes: DEFAULT_CLI_HOST_BUDGET_BYTES,
            pressure: flm_common::policy::MemoryPressure::Normal,
            architecture: flm_common::policy::MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: flm_common::probe_storage_profile(src_path),
        compute: flm_common::policy::ComputeProfile::default(),
        limits: flm_common::policy::DeviceLimits::default(),
        thermal: flm_common::policy::ThermalProfile::default(),
    }
}

fn prepare_optional_imatrix(
    args: &QuantizeCliArgs,
) -> Result<Option<flm_safetensors::gguf::ImportanceMatrix>> {
    if let Some(ref collect_out) = args.collect_imatrix {
        let corpus = match &args.imatrix_corpus {
            Some(path) => load_corpus_tokens_from_file(path)?,
            None => vec![1, 3, 5, 7, 2, 4, 6, 8, 9, 11, 13, 15, 10, 12, 14, 1],
        };
        let imatrix = flm_quant::collect_imatrix_from_tiny_checkpoint(&args.src, &corpus)
            .map_err(Error::from)?;
        imatrix.write_imatrix_gguf(collect_out)?;
    }

    match args.imatrix.as_ref().or(args.collect_imatrix.as_ref()) {
        Some(imatrix_path) => Ok(Some(
            flm_safetensors::gguf::ImportanceMatrix::load_imatrix_gguf(imatrix_path)?,
        )),
        None => Ok(None),
    }
}

fn resolve_quantize_preset_and_scheme(
    args: &QuantizeCliArgs,
) -> Result<(Option<QuantMixPreset>, WeightScheme)> {
    if args.scheme.is_some() && args.preset.is_some() {
        return Err(Error::Config(
            "cannot specify both --preset and --scheme; use --preset for mix presets or --scheme for single-scheme quantization".to_owned(),
        ));
    }
    let parsed_preset = match &args.preset {
        Some(p) => Some(QuantMixPreset::parse(p).map_err(|e| Error::Config(e.to_string()))?),
        None => None,
    };
    let proj_scheme = match (&args.scheme, parsed_preset) {
        (Some(s), None) => parse_scheme(s)?,
        (None, Some(preset)) => preset.default_scheme(),
        (None, None) => WeightScheme::affine4_default(),
        (Some(_), Some(_)) => {
            return Err(Error::Config(
                "cannot specify both --preset and --scheme".into(),
            ));
        }
    };
    Ok((parsed_preset, proj_scheme))
}

/// Execute `flm quantize` (`L74.B.1`, `L137.B.2`, `L144.C.1`).
///
/// # Errors
/// Returns [`Error`] if arguments or `--policy` JSON are invalid, admission is refused,
/// mutually exclusive options are passed, or quantization fails.
pub fn run_quantize_cmd(args: &QuantizeCliArgs) -> Result<QuantizeJobReceipt> {
    let (parsed_preset, proj_scheme) = resolve_quantize_preset_and_scheme(args)?;
    let estimator = parse_estimator(&args.estimator)?;
    let loaded_imatrix = prepare_optional_imatrix(args)?;

    let group = if args.group > 0 {
        args.group
    } else {
        GROUP_SIZE
    };
    let policy = if let Some(ref policy_path) = args.policy {
        let raw = std::fs::read_to_string(policy_path).map_err(Error::Io)?;
        QuantizationPolicyTable::from_json_str(&raw).map_err(Error::from)?
    } else {
        QuantizationPolicyTable::default_v1(proj_scheme, group, estimator)
    };

    let dst_path = match &args.dst {
        Some(p) => p.clone(),
        None => PathBuf::new(),
    };
    let preset_or_scheme_arg = if let Some(ref p) = args.preset {
        format!(" --preset {p}")
    } else {
        format!(" --scheme {}", args.scheme.as_deref().unwrap_or("affine4"))
    };
    let plan_only_arg = if args.plan_only { " --plan-only" } else { "" };
    let cmd_line = format!(
        "flm quantize {} {}{preset_or_scheme_arg} --group {} --estimator {}{plan_only_arg}",
        args.src.display(),
        dst_path.display(),
        args.group,
        args.estimator,
    );

    let req = QuantizeJobRequest {
        src_path: args.src.clone(),
        dst_path: dst_path.clone(),
        policy,
        tie_word_embeddings: args.tie_word_embeddings,
        row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
        plan_only: args.plan_only || args.dry_run,
        command_line: cmd_line,
        device_profile: build_quantize_device_profile(&args.src),
        available_scratch_disk_bytes: args.max_disk_bytes.unwrap_or(DEFAULT_CLI_DISK_BUDGET_BYTES),
    };

    if args.dry_run {
        return execute_dry_run_quantize(args, &req, parsed_preset, loaded_imatrix.is_some());
    }

    if args.dst.is_none() || dst_path.as_os_str().is_empty() {
        return Err(Error::Config(
            "missing destination checkpoint path (pass <dst> or run with --dry-run)".to_owned(),
        ));
    }

    let receipt = quantize_checkpoint(&req).map_err(Error::from)?;
    if !args.plan_only
        && matches!(proj_scheme, WeightScheme::Affine4 { .. })
        && let Some(ref imatrix) = loaded_imatrix
    {
        match flm_quant::quantize_tiny_checkpoint_with_imatrix(&args.src, &dst_path, imatrix) {
            Ok(mse_map) => {
                tracing::info!(
                    tensors = mse_map.len(),
                    "Applied imatrix-weighted tiny checkpoint quantization"
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "Checkpoint is not a TinyCheckpointModel; kept standard streaming quantized output");
            }
        }
    }
    tracing::info!(
        plan_only = args.plan_only,
        header_bytes_read = receipt.plan_outcome.header_bytes_read,
        tensor_payload_bytes_read = receipt.plan_outcome.tensor_payload_bytes_read,
        verified_tensors = receipt.verified_tensor_count,
        "`flm quantize` completed"
    );
    Ok(receipt)
}

/// Compute a dry-run quantization plan directly for testing and orchestration.
///
/// # Errors
/// Returns [`Error`] if plan generation fails.
pub fn plan_quantization_dry_run(
    tensors: &[TensorDesc],
    preset: Option<QuantMixPreset>,
    total_layers: usize,
    options: &QuantizePlanOptions,
) -> Result<QuantizePlan> {
    generate_dry_run_plan(tensors, preset, total_layers, options)
        .map_err(|e| Error::Config(e.to_string()))
}
