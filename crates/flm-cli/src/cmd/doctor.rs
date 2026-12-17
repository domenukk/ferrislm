//! `flm doctor [--deep] [--fit]` CLI subcommand (`L78.F.2`, `L137.B.2`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use clap::Args;
use flm_chat::{
    SlashCommandOutcome,
    permissions_doctor::{DeepDoctorInput, run_deep_doctor},
    types::ConversationId,
};
use flm_common::{
    Error, Result,
    memory_budget::{ExtraModel, FitPlan, FitStatus, FitTarget},
    plan::{AttentionKind, LayerPlan, MlpKind},
    policy::{DeviceProfile, KvPrecision, MemoryArchitecture, MemoryPressure, MemoryProfile},
    spec::{
        ActKind, ArchId, ArchQuirks, AttentionSpec, CfgIdx, DenseMlpSpec, Dims, GqaRopeMode,
        GqaSpec, MlpSpec, ModelSpec, NormKind, NormSpec, QuantScheme, ResidencyPolicy, RopeScaling,
        RopeSpec, RopeStyle,
    },
    types::{HeadCount, LayerIdx},
};

use super::state_cmd::resolve_shared_store_dir;

/// CLI arguments for `flm doctor [--deep] [--fit]` (`L78.F.2`, `L137.B.2`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct DoctorCliArgs {
    /// Run deep diagnostics across config layers, shadowed keys, MCP ping latency, skill token waste, and instruction files.
    #[arg(long)]
    pub deep: bool,
    /// Compute and display a closed-form pre-load `FitPlan` (`Fits | FitsReduced | DoesNotFit`) for the active device profile (`L137.B.2`).
    #[arg(long)]
    pub fit: bool,
    /// Optional explicit device memory budget override in bytes when computing `FitPlan` (`L137.B.2`).
    #[arg(long)]
    pub fit_budget_bytes: Option<u64>,
    /// Optional target context length override in tokens when computing `FitPlan` (`L137.B.2`).
    #[arg(long)]
    pub fit_context_len: Option<usize>,
    /// Optional companion draft model weight footprint in bytes for `ExtraModel` fitting (`L137.B.2`).
    #[arg(long)]
    pub fit_draft_weight_bytes: Option<u64>,
    /// Optional explicit store directory override (populated from global `--store-dir`).
    #[arg(skip)]
    pub store_dir: Option<PathBuf>,
    /// Optional workspace root directory override.
    #[arg(long)]
    pub workdir: Option<PathBuf>,
}

fn build_reference_tier_spec(
    hidden_size: usize,
    intermediate: usize,
    num_layers: usize,
    q_heads_count: usize,
    kv_heads_count: usize,
) -> ModelSpec {
    let q_heads = HeadCount::new(q_heads_count);
    let kv_heads = HeadCount::new(kv_heads_count);
    let mut layers = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        layers.push(LayerPlan {
            layer_idx: LayerIdx::new(layer_idx),
            attention: AttentionKind::Gqa,
            attn_cfg: CfgIdx::new(0),
            mlp: MlpKind::Dense,
            mlp_cfg: CfgIdx::new(0),
        });
    }
    ModelSpec {
        arch: ArchId::QWEN3,
        dims: Dims {
            hidden_size,
            vocab_size: 32_768,
            num_hidden_layers: num_layers,
            max_position_embeddings: 8192,
            tie_word_embeddings: true,
        },
        layers,
        attn_cfgs: vec![AttentionSpec::Gqa(GqaSpec {
            q_heads,
            kv_heads,
            head_dim: 128,
            qkv_bias: false,
            qk_norm: Some(NormKind::RmsNorm),
            sliding_window: None,
            logit_softcap: None,
            attn_output_gate: false,
            rope_mode: GqaRopeMode::Rotary,
        })],
        mlp_cfgs: vec![MlpSpec::Dense(DenseMlpSpec {
            intermediate,
            act: ActKind::Swiglu,
        })],
        rope: RopeSpec {
            theta: 10_000.0,
            style: RopeStyle::Neox,
            partial_rotary_factor: 1.0,
            scaling: RopeScaling::None,
        },
        norm: NormSpec {
            eps: 1e-6,
            kind: NormKind::RmsNorm,
        },
        quant: QuantScheme::from(flm_common::WeightScheme::affine4_default()),
        residency: ResidencyPolicy::Resident,
        quirks: ArchQuirks::for_arch(ArchId::QWEN3),
    }
}

fn default_diagnostic_model_spec() -> ModelSpec {
    build_reference_tier_spec(2048, 5632, 16, 16, 4)
}

fn try_load_model_spec_from_dir(dir: &std::path::Path) -> Option<ModelSpec> {
    let config_path = dir.join("config.json");
    if !config_path.exists() {
        let gguf_path = crate::backend::gguf::resolve_gguf_entry(dir)?;
        return match crate::backend::fit_planner::resolve_primary_gguf_model_spec(&gguf_path, None)
        {
            Ok(spec) => Some(spec),
            Err(err) => {
                tracing::debug!(
                    path = %gguf_path.display(),
                    error = %err,
                    "Failed constructing GGUF ModelSpec in doctor fit check"
                );
                None
            }
        };
    }
    let bytes = match std::fs::read(&config_path) {
        Ok(b) => b,
        Err(err) => {
            tracing::debug!(path = %config_path.display(), error = %err, "Failed reading model config.json in doctor fit check");
            return None;
        }
    };
    let json: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(path = %config_path.display(), error = %err, "Failed parsing model config.json in doctor fit check");
            return None;
        }
    };
    let resolved = match flm_model::ArchRegistry::resolve(None, &json) {
        Ok(r) => r,
        Err(err) => {
            tracing::debug!(path = %config_path.display(), error = %err, "Failed resolving model architecture in doctor fit check");
            return None;
        }
    };
    match resolved.spec(&json) {
        Ok(spec) => Some(spec),
        Err(err) => {
            tracing::debug!(path = %config_path.display(), error = %err, "Failed constructing ModelSpec in doctor fit check");
            None
        }
    }
}

fn resolve_doctor_model_spec(args: &DoctorCliArgs) -> ModelSpec {
    if let Some(ref workdir) = args.workdir {
        let resolved_workdir = crate::backend::resolve_model_dir(workdir);
        if let Some(spec) = try_load_model_spec_from_dir(&resolved_workdir) {
            return spec;
        }
    }
    if let Some(auto_dir) = crate::backend::auto_pick_installed_model_dir()
        && let Some(spec) = try_load_model_spec_from_dir(&auto_dir)
    {
        return spec;
    }
    default_diagnostic_model_spec()
}

fn solve_fit_plan_for_spec_with_host_mem(
    args: &DoctorCliArgs,
    spec: &ModelSpec,
    avail_bytes: u64,
    total_bytes: u64,
) -> FitPlan {
    let budget_bytes = args.fit_budget_bytes.unwrap_or(if avail_bytes > 0 {
        avail_bytes
    } else {
        total_bytes
    });
    let total_ram_bytes = total_bytes.max(budget_bytes);
    let profile = DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes,
            available_budget_bytes: budget_bytes,
            device_local_budget_bytes: budget_bytes,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        ..DeviceProfile::default()
    };
    let mut target = FitTarget::for_model(spec);
    if let Some(ctx_len) = args.fit_context_len {
        target.target_context_len = ctx_len;
    }
    target.target_kv_precision = KvPrecision::Bf16;
    if let Some(draft_bytes) = args.fit_draft_weight_bytes {
        target.extra_models.push(ExtraModel {
            weight_bytes: draft_bytes,
            kv_bytes_per_token: 512,
            shares_model: false,
        });
    }
    FitPlan::solve(&profile, spec, &target)
}

fn solve_fit_plan_for_spec(args: &DoctorCliArgs, spec: &ModelSpec) -> FitPlan {
    let (avail_bytes, total_bytes) = flm_common::probe_host_memory()
        .map_or((8 * 1024 * 1024 * 1024, 8 * 1024 * 1024 * 1024), |info| {
            (info.available_bytes, info.total_bytes)
        });
    solve_fit_plan_for_spec_with_host_mem(args, spec, avail_bytes, total_bytes)
}

/// Build a closed-form [`FitPlan`] for `flm doctor [--fit]` (`L137.B.2`).
#[must_use]
pub fn build_doctor_fit_plan(args: &DoctorCliArgs) -> FitPlan {
    let spec = resolve_doctor_model_spec(args);
    solve_fit_plan_for_spec(args, &spec)
}

/// Evaluate `FitPlan` across reference model tiers (`small-1.5b`, `medium-4b`, `large-8b`) for `flm doctor --fit`.
#[must_use]
pub fn evaluate_doctor_fit_matrix(args: &DoctorCliArgs) -> Vec<(String, FitPlan)> {
    let tiers = [
        (
            "small-1.5b".to_owned(),
            build_reference_tier_spec(1536, 4096, 12, 12, 4),
        ),
        ("medium-4b".to_owned(), default_diagnostic_model_spec()),
        (
            "large-8b".to_owned(),
            build_reference_tier_spec(4096, 11_008, 32, 32, 8),
        ),
    ];
    tiers
        .into_iter()
        .map(|(label, spec)| (label, solve_fit_plan_for_spec(args, &spec)))
        .collect()
}

/// Render a human-readable summary line for a [`FitPlan`] (`L137.B.2`).
#[must_use]
pub fn format_doctor_fit_plan(plan: &FitPlan) -> String {
    let status_label = match &plan.status {
        FitStatus::Fits => "Fits".to_owned(),
        FitStatus::FitsReduced {
            step_downs_applied, ..
        } => format!("FitsReduced ({})", step_downs_applied.join(", ")),
        FitStatus::DoesNotFit {
            shortfall_bytes, ..
        } => format!("DoesNotFit (shortfall={shortfall_bytes} B)"),
    };
    format!(
        "FitPlan: status={status_label}, ctx={}, chunk={}, kv={:?}, planned={} B / avail={} B",
        plan.context_len,
        plan.prefill_chunk,
        plan.kv_precision,
        plan.total_planned_bytes,
        plan.available_bytes
    )
}

/// Execute `flm doctor [--deep] [--fit]` against the shared store and workspace (`L78.F.2`, `L137.B.2`).
///
/// # Errors
/// Returns [`Error`] if opening the shared store or running diagnostics fails.
pub fn run_doctor_cmd(args: &DoctorCliArgs, json_output: bool) -> Result<()> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| Error::Config(format!("tokio runtime error: {e}")))?;
    rt.block_on(run_doctor_cmd_async(args, json_output))
}

const DOCTOR_STATUS_OK: &str = "ok";
const GPU_GENERIC_NAME: &str = "generic";

#[derive(Debug, serde::Serialize)]
struct DoctorKernelTuningJson {
    workgroup_size: u32,
    rows_per_workgroup: u32,
    subgroup_size: u32,
    cooperative_matrix_tile_m: u32,
    cooperative_matrix_tile_n: u32,
    cooperative_matrix_tile_k: u32,
}

impl From<gpu_compute::caps::KernelTuning> for DoctorKernelTuningJson {
    fn from(tuning: gpu_compute::caps::KernelTuning) -> Self {
        Self {
            workgroup_size: tuning.workgroup_size,
            rows_per_workgroup: tuning.rows_per_workgroup,
            subgroup_size: tuning.subgroup_size,
            cooperative_matrix_tile_m: tuning.cooperative_matrix_tile_m,
            cooperative_matrix_tile_n: tuning.cooperative_matrix_tile_n,
            cooperative_matrix_tile_k: tuning.cooperative_matrix_tile_k,
        }
    }
}

#[derive(Debug, serde::Serialize)]
struct DoctorFitMatrixEntryJson {
    tier: String,
    summary: String,
    plan: FitPlan,
}

#[derive(Debug, serde::Serialize)]
struct DoctorDeepDiagnosticsJson<'a> {
    config_precedence_chain: &'a [String],
    shadowed_config_keys: &'a std::collections::BTreeMap<String, String>,
    slow_mcp_servers: &'a [(String, u64)],
    unused_skill_token_waste: usize,
    flagged_unused_skills: &'a [String],
    bloated_instruction_files: &'a [(String, usize, usize)],
}

#[derive(Debug, serde::Serialize)]
struct DoctorReportJson<'a> {
    status: &'static str,
    deep: bool,
    fit: bool,
    fits: bool,
    store_dir: &'a std::path::Path,
    workdir: &'a std::path::Path,
    report: &'a str,
    gpu_architecture: &'a str,
    gpu_device_name: &'a str,
    kernel_tuning: DoctorKernelTuningJson,
    gpu_summary: &'a str,
    fit_plan: &'a FitPlan,
    fit_summary: &'a str,
    fit_matrix: &'a [DoctorFitMatrixEntryJson],
    deep_diagnostics: DoctorDeepDiagnosticsJson<'a>,
}

fn gpu_tuning_json_fields(
    info: Option<&(
        String,
        gpu_compute::caps::GpuArchitecture,
        gpu_compute::caps::KernelTuning,
    )>,
) -> (String, String, DoctorKernelTuningJson) {
    if let Some((name, arch, tuning)) = info {
        (
            arch.to_string(),
            name.clone(),
            DoctorKernelTuningJson::from(*tuning),
        )
    } else {
        (
            GPU_GENERIC_NAME.to_owned(),
            GPU_GENERIC_NAME.to_owned(),
            DoctorKernelTuningJson::from(gpu_compute::caps::TUNING_GENERIC),
        )
    }
}

async fn run_doctor_cmd_async(args: &DoctorCliArgs, json_output: bool) -> Result<()> {
    let store_dir = resolve_shared_store_dir(args.store_dir.as_deref());
    let workdir = match args.workdir.clone() {
        Some(dir) => dir,
        None => std::env::current_dir().map_err(Error::Io)?,
    };
    let (app, hot_reload) = Box::pin(super::state_cmd::open_shared_chat_app_with_options(
        &store_dir,
        super::state_cmd::SharedChatAppOptions {
            workdir: Some(workdir.clone()),
            ..Default::default()
        },
    ))
    .await?;
    let conv_id = ConversationId::new("doctor_diagnostic");
    let slash_cmd = if args.deep {
        "/doctor --deep"
    } else {
        "/doctor"
    };
    let outcome = app
        .execute_slash_command(&conv_id, slash_cmd)
        .await
        .map_err(|e| Error::Config(format!("doctor command failed: {e}")))?;
    let report_text = match outcome {
        SlashCommandOutcome::Doctor { report } => report,
        other => format!("{other:?}"),
    };

    let snap = hot_reload.current_snapshot();
    let mut layer_map: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for item in &snap.provenance {
        layer_map
            .entry(item.layer.clone())
            .or_default()
            .push(item.key.clone());
    }
    let config_layers = if layer_map.is_empty() {
        vec![("Default".to_owned(), vec!["model".to_owned()])]
    } else {
        layer_map.into_iter().collect()
    };
    let deep_input = DeepDoctorInput {
        config_layers,
        mcp_ping_latencies_ms: Vec::new(),
        skill_usage: Vec::new(),
    };
    let deep_report = run_deep_doctor(&workdir, &deep_input);
    let fit_plan = build_doctor_fit_plan(args);
    let fits = !matches!(fit_plan.status, FitStatus::DoesNotFit { .. });
    let fit_summary = format_doctor_fit_plan(&fit_plan);
    let fit_matrix: Vec<DoctorFitMatrixEntryJson> = evaluate_doctor_fit_matrix(args)
        .into_iter()
        .map(|(tier, plan)| DoctorFitMatrixEntryJson {
            tier,
            summary: format_doctor_fit_plan(&plan),
            plan,
        })
        .collect();

    let gpu_tuning_info = probe_gpu_tuning_info();
    let gpu_summary = format_gpu_tuning_summary(gpu_tuning_info.as_ref());

    if json_output {
        let (gpu_arch_str, gpu_dev_name, gpu_tuning_val) =
            gpu_tuning_json_fields(gpu_tuning_info.as_ref());

        crate::out_json!(&DoctorReportJson {
            status: DOCTOR_STATUS_OK,
            deep: args.deep,
            fit: args.fit,
            fits,
            store_dir: &store_dir,
            workdir: &workdir,
            report: &report_text,
            gpu_architecture: &gpu_arch_str,
            gpu_device_name: &gpu_dev_name,
            kernel_tuning: gpu_tuning_val,
            gpu_summary: &gpu_summary,
            fit_plan: &fit_plan,
            fit_summary: &fit_summary,
            fit_matrix: &fit_matrix,
            deep_diagnostics: DoctorDeepDiagnosticsJson {
                config_precedence_chain: &deep_report.config_precedence_chain,
                shadowed_config_keys: &deep_report.shadowed_config_keys,
                slow_mcp_servers: &deep_report.slow_mcp_servers,
                unused_skill_token_waste: deep_report.unused_skill_token_waste,
                flagged_unused_skills: &deep_report.flagged_unused_skills,
                bloated_instruction_files: &deep_report.bloated_instruction_files,
            },
        });
    } else if args.fit {
        crate::out_println!("{report_text}\n{gpu_summary}\n{fit_summary}");
    } else {
        crate::out_println!("{report_text}\n{gpu_summary}");
    }
    Ok(())
}

fn probe_gpu_tuning_info() -> Option<(
    String,
    gpu_compute::caps::GpuArchitecture,
    gpu_compute::caps::KernelTuning,
)> {
    match gpu_compute::vulkan::Context::builder()
        .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
        .build()
    {
        Ok(ctx) => {
            let info = ctx.device_info();
            let caps = ctx.caps();
            Some((info.name.clone(), caps.architecture, caps.kernel_tuning))
        }
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan context unavailable during doctor GPU inspection");
            None
        }
    }
}

fn format_gpu_tuning_summary(
    info: Option<&(
        String,
        gpu_compute::caps::GpuArchitecture,
        gpu_compute::caps::KernelTuning,
    )>,
) -> String {
    if let Some((name, arch, tuning)) = info {
        format!(
            "GPU Architecture: {arch} ({name})\nKernel Tuning: workgroup_size={}, rows_per_workgroup={}, subgroup_size={}, coopmat=[{}, {}, {}]",
            tuning.workgroup_size,
            tuning.rows_per_workgroup,
            tuning.subgroup_size,
            tuning.cooperative_matrix_tile_m,
            tuning.cooperative_matrix_tile_n,
            tuning.cooperative_matrix_tile_k,
        )
    } else {
        let tuning = gpu_compute::caps::TUNING_GENERIC;
        format!(
            "GPU Architecture: generic (no physical GPU context)\nKernel Tuning: workgroup_size={}, rows_per_workgroup={}, subgroup_size={}, coopmat=[{}, {}, {}]",
            tuning.workgroup_size,
            tuning.rows_per_workgroup,
            tuning.subgroup_size,
            tuning.cooperative_matrix_tile_m,
            tuning.cooperative_matrix_tile_n,
            tuning.cooperative_matrix_tile_k,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE_GIB_BYTES: u64 = 1024 * 1024 * 1024;
    const SIXTEEN_GIB_BYTES: u64 = 16 * ONE_GIB_BYTES;

    #[test]
    fn test_solve_fit_plan_for_spec_respects_available_ram_below_total_ram() {
        let args = DoctorCliArgs::default();
        let spec = default_diagnostic_model_spec();
        let plan_with_low_avail =
            solve_fit_plan_for_spec_with_host_mem(&args, &spec, ONE_GIB_BYTES, SIXTEEN_GIB_BYTES);
        assert!(
            plan_with_low_avail.available_bytes <= ONE_GIB_BYTES,
            "FitPlan must budget against available RAM (1 GiB) rather than clamping up to total RAM (16 GiB), got {} B",
            plan_with_low_avail.available_bytes
        );

        let fallback_when_zero_avail =
            solve_fit_plan_for_spec_with_host_mem(&args, &spec, 0, SIXTEEN_GIB_BYTES);
        assert!(
            fallback_when_zero_avail.available_bytes > ONE_GIB_BYTES,
            "When avail_bytes == 0, FitPlan must fall back to total_bytes"
        );

        if let Some(host_mem) = flm_common::probe_host_memory()
            && host_mem.available_bytes > 0
            && host_mem.available_bytes < host_mem.total_bytes
        {
            let host_plan = solve_fit_plan_for_spec(&args, &spec);
            let after_avail = flm_common::probe_host_memory()
                .map_or(host_mem.available_bytes, |m| m.available_bytes);
            let upper_bound = host_mem
                .available_bytes
                .max(after_avail)
                .saturating_add(64 * 1024 * 1024)
                .min(host_mem.total_bytes.saturating_sub(1));
            assert!(
                host_plan.available_bytes <= upper_bound,
                "solve_fit_plan_for_spec must respect host available_bytes ({}) < total_bytes ({}), got {}",
                host_mem.available_bytes,
                host_mem.total_bytes,
                host_plan.available_bytes
            );
        }
    }
}
