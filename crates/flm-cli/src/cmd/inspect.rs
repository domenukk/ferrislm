//! Offline and online model inspection and dispatch tracing.

use std::{path::Path, sync::Arc};

use flm_common::{AttentionSpec, Result, spec::ArchId};
use flm_model::{
    ModelConfig,
    arch::{ArchRegistry, Architecture, Confidence, Detection},
    model::{ForwardParams, GraphWeights, Model, ScratchRegionPool, TensorTapRegistry},
};
use flm_ops::registry::KernelRegistry;
use gpu_compute::{CommandStream, ComputeDevice, TypedBuffer};

use crate::backend::BackendKind;

const FILE_CONFIG_JSON: &str = "config.json";
const EXT_GGUF: &str = "gguf";
const HEADER_INSPECT_DIVIDER: &str = "============================================================";
const ERR_CONFIG_NOT_FOUND: &str = "config.json not found at ";
const ERR_TRACE_NOT_RECORDED: &str =
    "dispatch tracing was enabled but the backend recorded no trace";
const ERR_TRACE_REQUIRES_VULKAN: &str =
    "dispatch tracing is only implemented by the Vulkan backend; rerun with --backend vulkan";

/// Borrow the open recorder of `cmd` as the Vulkan command list that owns the dispatch trace.
fn vulkan_command_list(cmd: &mut CommandStream) -> Result<&mut gpu_compute::vulkan::CommandList> {
    let recorder = cmd
        .recorder_any_mut()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    match recorder.downcast_mut::<gpu_compute::vulkan::CommandList>() {
        Some(list) => Ok(list),
        None => Err(flm_common::Error::Compute(
            ERR_TRACE_REQUIRES_VULKAN.to_owned(),
        )),
    }
}

fn print_arch_explanation(config_json: &serde_json::Value) {
    crate::out_println!("{HEADER_INSPECT_DIVIDER}");
    crate::out_println!(
        "Architecture Detection Explanation ({} adapters registered):",
        ArchRegistry::builtin().len()
    );
    crate::out_println!("{HEADER_INSPECT_DIVIDER}");
    for &arch in ArchRegistry::builtin() {
        match arch.detect(config_json) {
            Detection::Claim(conf) => {
                crate::out_println!(
                    "  [Claimed]  {:<16} ({:?}) - confidence: {:?}",
                    arch.id(),
                    arch,
                    conf
                );
            }
            Detection::Reject(reason) => {
                crate::out_println!(
                    "  [Rejected] {:<16} ({:?}) - reason: {:?}",
                    arch.id(),
                    arch,
                    reason
                );
            }
        }
    }
}

fn print_model_header(
    model_dir: &Path,
    arch_id: ArchId,
    claim_info: &str,
    spec: &flm_common::ModelSpec,
    size_gb: f64,
) {
    let regime_str = if spec.is_dense() {
        "dense            → residency: Resident, streaming not applicable"
    } else {
        "streamed         → residency: StreamedExperts, SSD expert offload active"
    };

    let (resident_gb, expert_cache_gb, kv_arena_gb, total_weights_gb, _slots) =
        compute_dynamic_budget_gb(spec, size_gb);
    let predicted_rss = if spec.is_dense() {
        let dense_rss = total_weights_gb + kv_arena_gb;
        format!("{dense_rss:.2} GB          (no streaming win: 100 % of weights active per token)")
    } else {
        let streamed_rss = resident_gb + expert_cache_gb + kv_arena_gb;
        format!("~{streamed_rss:.2} GB         (sparsity win: routed experts streamed on demand)")
    };

    crate::out_println!("{HEADER_INSPECT_DIVIDER}");
    crate::out_println!("Flm Model Inspection: {}", model_dir.display());
    crate::out_println!("{HEADER_INSPECT_DIVIDER}");
    crate::out_println!("{:<14} {:<16} ({claim_info})", "architecture", arch_id);
    crate::out_println!("{:<14} {regime_str}", "regime");
    crate::out_println!("{:<14} {predicted_rss}", "predicted RSS");
    crate::out_println!("{HEADER_INSPECT_DIVIDER}");
}

fn print_topology(spec: &flm_common::ModelSpec) {
    crate::out_println!("Dimensions & Topology:");
    crate::out_println!("  Hidden Size:  {}", spec.dims.hidden_size);
    crate::out_println!("  Layers:       {}", spec.dims.num_hidden_layers);
    crate::out_println!("  Vocab Size:   {}", spec.dims.vocab_size);
    crate::out_println!("  Tied Embeds:  {}", spec.dims.tie_word_embeddings);
    if let Some(first_attn) = spec.attn_cfgs.first() {
        match first_attn {
            AttentionSpec::Gqa(gqa) => {
                crate::out_println!(
                    "  Attention:    GQA (q_heads: {}, kv_heads: {}, head_dim: {})",
                    gqa.q_heads.get(),
                    gqa.kv_heads.get(),
                    gqa.head_dim
                );
            }
            AttentionSpec::Mla(mla) => {
                crate::out_println!(
                    "  Attention:    MLA (heads: {}, q_lora: {}, kv_lora: {})",
                    mla.num_heads.get(),
                    mla.q_lora_rank,
                    mla.kv_lora_rank
                );
            }
            AttentionSpec::Kda(kda) => {
                crate::out_println!(
                    "  Attention:    KDA (heads: {}, head_dim: {}, conv_dim: {})",
                    kda.num_heads.get(),
                    kda.head_dim,
                    kda.conv_dim,
                );
            }
            AttentionSpec::Mamba2(m2) => {
                crate::out_println!(
                    "  Attention:    Mamba2 (heads: {}, head_dim: {}, d_state: {})",
                    m2.num_heads.get(),
                    m2.head_dim,
                    m2.d_state,
                );
            }
            AttentionSpec::Rwkv7(rwkv) => {
                crate::out_println!(
                    "  Attention:    RWKV7 (heads: {}, head_dim: {})",
                    rwkv.num_heads.get(),
                    rwkv.head_dim,
                );
            }
        }
    }

    crate::out_println!("\nLayer Execution Plans ({} total):", spec.layers.len());
    for plan in &spec.layers {
        crate::out_println!(
            "  Layer {:02}: {:?} attention (cfg {}), {:?} MLP (cfg {})",
            plan.layer_idx.get(),
            plan.attention,
            plan.attn_cfg.get(),
            plan.mlp,
            plan.mlp_cfg.get()
        );
    }
}

fn bytes_to_gb(bytes: u64) -> f64 {
    let hi = match u32::try_from(bytes >> 32).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    let lo = match u32::try_from(bytes & 0xFFFF_FFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    };
    (f64::from(hi) * 4_294_967_296.0 + f64::from(lo)) / 1e9
}

fn compute_dynamic_budget_gb(
    spec: &flm_common::ModelSpec,
    size_gb: f64,
) -> (f64, f64, f64, f64, usize) {
    let shape =
        flm_common::policy::SessionShape::from_memory_config(&flm_config::MemoryConfig::default());
    let floor = flm_common::policy::compute_feasibility_floor(
        spec,
        &shape,
        flm_common::policy::DEFAULT_IO_THREADS,
    );
    let caps = flm_common::HostCapabilities {
        device_memory_bytes: flm_common::HostTier::T1.representative_memory_bytes(),
        max_storage_buffer_binding_size: u64::MAX,
        max_buffer_size: u64::MAX,
        unified_memory: true,
    };
    let plan = match flm_common::ExecutionPlan::derive(spec, &caps, &shape) {
        Ok(p) => Some(p),
        Err(err) => {
            tracing::debug!(error = %err, "Failed deriving execution plan during model inspection");
            None
        }
    };
    let slot_count = plan.as_ref().map_or_else(
        || floor.min_slots(spec.expert_bundle_bytes()),
        |p| p.slot_pool_size,
    );
    let resident_gb = bytes_to_gb(floor.non_expert_resident_bytes);
    let expert_cache_bytes = (slot_count as u64).saturating_mul(spec.expert_bundle_bytes() as u64);
    let expert_cache_gb = bytes_to_gb(expert_cache_bytes);
    let kv_bytes = plan.as_ref().map_or(0, |p| p.kv_budget_bytes);
    let kv_arena_gb = bytes_to_gb(
        kv_bytes
            .saturating_add(floor.recurrent_state_bytes)
            .saturating_add(floor.activation_arena_bytes),
    );
    let all_experts_bytes =
        (spec.total_routed_experts() as u64).saturating_mul(spec.expert_bundle_bytes() as u64);
    let total_weights_gb = if size_gb > 0.0 {
        size_gb
    } else {
        bytes_to_gb(
            floor
                .non_expert_resident_bytes
                .saturating_add(all_experts_bytes),
        )
    };
    (
        resident_gb,
        expert_cache_gb,
        kv_arena_gb,
        total_weights_gb,
        slot_count,
    )
}

fn derive_execution_policy_plan(
    model_dir: &Path,
    spec: &flm_common::ModelSpec,
) -> std::result::Result<flm_common::policy::ExecutionPolicy, flm_common::policy::ConfigError> {
    let total_ram_bytes =
        flm_stream::read_mem_total_bytes().unwrap_or(16 * flm_common::policy::GIB_BYTES);
    let available_budget_bytes = flm_stream::read_mem_available_bytes().unwrap_or(total_ram_bytes);
    let (architecture, device_local_budget_bytes) = match gpu_compute::vulkan::Context::builder()
        .shader_bundle_blake3(flm_ops::shader_bundle_blake3())
        .build()
    {
        Ok(ctx) => {
            let caps = ctx.caps();
            let is_unified = caps.upload_strategy == gpu_compute::UploadStrategy::DirectUnified
                || caps.kind_hint == gpu_compute::DeviceKindHint::IntegratedGpu;
            let arch = if is_unified {
                flm_common::policy::MemoryArchitecture::Unified
            } else {
                flm_common::policy::MemoryArchitecture::Discrete
            };
            let dev_mem = ctx
                .memory_usage()
                .and_then(|u| u.available_bytes)
                .unwrap_or(available_budget_bytes);
            (arch, dev_mem)
        }
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan context unavailable during inspect; assuming unified memory architecture");
            (
                flm_common::policy::MemoryArchitecture::Unified,
                available_budget_bytes,
            )
        }
    };
    let profile = flm_common::policy::DeviceProfile {
        memory: flm_common::policy::MemoryProfile {
            total_ram_bytes,
            available_budget_bytes,
            device_local_budget_bytes,
            pressure: flm_common::policy::MemoryPressure::Normal,
            architecture,
            reclaimable_breakdown: None,
        },
        storage: flm_common::probe_storage_profile(if model_dir.is_file() {
            model_dir.parent().unwrap_or(model_dir)
        } else {
            model_dir
        }),
        compute: flm_common::policy::ComputeProfile::default(),
        limits: flm_common::policy::DeviceLimits::default(),
        thermal: flm_common::policy::ThermalProfile::default(),
    };
    let config = flm_config::MemoryConfig::default();
    let shape = flm_common::policy::SessionShape::from_memory_config(&config);
    flm_common::policy::plan_with_config(&profile, spec, &shape, &config)
}

fn print_execution_policy_plan(model_dir: &Path, spec: &flm_common::ModelSpec) {
    let policy = match derive_execution_policy_plan(model_dir, spec) {
        Ok(p) => p,
        Err(err) => {
            crate::out_println!("\nExecution Policy Plan error: {err}");
            return;
        }
    };
    let mb = &policy.memory_budget;
    crate::out_println!("\nExecution Policy Plan (flm_common::policy::plan_with_config):");
    crate::out_println!("  MemoryBudget.source:            {:?}", mb.source);
    crate::out_println!("  MemoryBudget.usable_pool_bytes: {}", mb.usable_pool_bytes);
    crate::out_println!(
        "  MemoryBudget.expert_cache:      {} bytes",
        mb.expert_cache.max
    );
    crate::out_println!(
        "  MemoryBudget.kv_cache:          {} bytes",
        mb.kv_cache.max
    );
    crate::out_println!(
        "  MemoryBudget.host_reserve:      {} bytes",
        mb.host_reserve.max
    );
    crate::out_println!(
        "  MemoryBudget.io_staging:        {} bytes",
        mb.io_staging.max
    );
    crate::out_println!("  Planned Slots:                  {:?}", policy.slots);
    crate::out_println!("  Planned IO Threads:             {}", policy.io_threads);
    crate::out_println!("{HEADER_INSPECT_DIVIDER}");
}

fn format_gb_with_human(gb: f64) -> String {
    if gb >= 0.01 || gb <= 0.0 {
        format!("{gb:.2} GB")
    } else {
        let mb = gb * 1024.0;
        if mb >= 0.1 {
            format!("{gb:.2} GB ({mb:.2} MB)")
        } else {
            let kb = mb * 1024.0;
            format!("{gb:.2} GB ({kb:.1} KB)")
        }
    }
}

fn print_memory_budget(spec: &flm_common::ModelSpec, size_gb: f64) {
    let (resident_gb, expert_cache_gb, kv_arena_gb, total_weights_gb, slot_count) =
        compute_dynamic_budget_gb(spec, size_gb);
    crate::out_println!("\nMemory Budget Breakdown:");
    if spec.is_dense() {
        let total_peak_gb = total_weights_gb + kv_arena_gb;
        crate::out_println!(
            "  Model Weights:     {}",
            format_gb_with_human(total_weights_gb)
        );
        crate::out_println!(
            "  KV Cache & Arena:  ~{}",
            format_gb_with_human(kv_arena_gb)
        );
        crate::out_println!(
            "  Total Peak RSS:    {}",
            format_gb_with_human(total_peak_gb)
        );
    } else {
        let total_peak_gb = resident_gb + expert_cache_gb + kv_arena_gb;
        crate::out_println!(
            "  Resident Weights:  ~{}",
            format_gb_with_human(resident_gb)
        );
        crate::out_println!(
            "  Expert Cache:      ~{} ({slot_count} slots)",
            format_gb_with_human(expert_cache_gb)
        );
        crate::out_println!(
            "  KV Cache & Arena:  ~{}",
            format_gb_with_human(kv_arena_gb)
        );
        crate::out_println!(
            "  Total Peak RSS:    ~{}",
            format_gb_with_human(total_peak_gb)
        );
    }
    crate::out_println!("{HEADER_INSPECT_DIVIDER}");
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
    _resolved: &dyn Architecture,
    spec: &flm_common::ModelSpec,
    config_json: &serde_json::Value,
    allow_synthetic_zeros: bool,
) -> Result<Model> {
    if flm_safetensors::SafeTensors::has_weights_in_dir(model_dir) {
        flm_model::load_model_from_dir_with_arch(Arc::clone(context), model_dir, arch)
    } else if allow_synthetic_zeros {
        match ModelConfig::from_json_str(&config_json.to_string()) {
            Ok(config) => Ok(Model::zeros(Arc::clone(context), &config)),
            Err(err) => {
                tracing::debug!("Failed to parse config_json directly: {err}");
                let dummy_config = ModelConfig::from_spec(spec);
                Ok(Model::zeros(Arc::clone(context), &dummy_config))
            }
        }
    } else {
        Err(flm_common::Error::Config(format!(
            "model weights (model.safetensors / model.safetensors.index.json) not found in {}; pass --allow-synthetic-zeros to inspect with synthetic zero weights",
            model_dir.display()
        )))
    }
}

fn print_tap_snapshots(snapshots: &[flm_model::model::TappedTensorSnapshot]) {
    crate::out_println!(
        "\nCaptured {} GPU Intermediate Tensor Taps:",
        snapshots.len()
    );
    crate::out_println!(
        "------------------------------------------------------------------------------------------------"
    );
    crate::out_println!(
        "Layer  Stage                Elements        Min             Max            Mean          L2-Norm"
    );
    crate::out_println!(
        "------------------------------------------------------------------------------------------------"
    );
    for s in snapshots {
        let layer_str = s
            .layer
            .map_or_else(|| " -".to_owned(), |l| format!("{l:02}"));
        crate::out_println!(
            "  {:2}   {:<18}   {:8}   {:13.4e}   {:13.4e}   {:13.4e}   {:13.4e}",
            layer_str,
            s.stage,
            s.num_elements,
            s.min,
            s.max,
            s.mean,
            s.l2_norm,
        );
    }
    crate::out_println!(
        "------------------------------------------------------------------------------------------------"
    );
}

fn print_dispatch_trace_report(
    dispatch_trace: &gpu_compute::vulkan::DispatchTrace,
    taps: &TensorTapRegistry,
) -> Result<()> {
    let audit_res = dispatch_trace.audit_barriers();
    crate::out_println!(
        "Recorded {} trace events ({} compute dispatches, {} memory barriers)",
        dispatch_trace.len(),
        dispatch_trace.dispatch_count(),
        dispatch_trace.barrier_count(),
    );
    match &audit_res {
        Ok(()) => crate::out_println!(
            "Barrier Hazard Audit: PASS (all RAW dependencies explicitly barriered)"
        ),
        Err(e) => crate::out_println!("Barrier Hazard Audit: FAIL ({e})"),
    }
    let snapshots = taps.read_snapshots()?;
    print_tap_snapshots(&snapshots);
    let json_trace = dispatch_trace
        .export_json()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    crate::out_println!("\nStructured JSON Dispatch Trace:");
    crate::out_println!("{json_trace}");
    Ok(())
}

fn run_inspect_trace(
    model_dir: &Path,
    arch_override: Option<&str>,
    resolved_arch: &dyn Architecture,
    spec: &flm_common::ModelSpec,
    config_json: &serde_json::Value,
    backend: BackendKind,
    allow_synthetic_zeros: bool,
) -> Result<()> {
    crate::out_println!("\n{HEADER_INSPECT_DIVIDER}");
    crate::out_println!("GPU Forward Execution Trace & Tensor Taps (I6 / L13.59):");
    crate::out_println!("{HEADER_INSPECT_DIVIDER}");

    let context = crate::backend::init_context(backend)?;
    let model = load_or_create_dummy_model(
        &context,
        model_dir,
        arch_override,
        resolved_arch,
        spec,
        config_json,
        allow_synthetic_zeros,
    )?;

    let kernels = KernelRegistry::new(Arc::clone(&context))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let weights = GraphWeights::upload(&model)?;
    let mut model_state = model.create_state();
    model_state.allocate_device(context.as_ref(), 128)?;

    let hidden_size = spec.dims.hidden_size;
    let vocab_size = spec.dims.vocab_size.max(1);
    let arena_words = 256 * 1024;

    let mut test_input = vec![0.0f32; hidden_size];
    for (idx, v) in test_input.iter_mut().enumerate() {
        let rem = match u8::try_from(idx % 17).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0_u8,
        };
        *v = (f32::from(rem) - 8.0) * 0.05;
    }

    let h_buf = TypedBuffer::storage_from(context.as_ref(), &test_input)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let arena = TypedBuffer::<u32>::storage(context.as_ref(), arena_words)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let out_logits = TypedBuffer::<f32>::storage(context.as_ref(), vocab_size)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let counter_buf = TypedBuffer::storage_from(context.as_ref(), &[0u32])
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let mut taps = TensorTapRegistry::new(Arc::clone(&context));
    taps.enable_all();

    let mut cmd = CommandStream::recording(Arc::clone(&context))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    vulkan_command_list(&mut cmd)?.enable_tracing(true);

    let region_pool = ScratchRegionPool::new();
    let params = ForwardParams {
        kernels: &kernels,
        weights: &weights,
        state: &model_state,
        h_buf: &h_buf,
        arena: &arena,
        region_pool: Some(&region_pool),
        out_logits: &out_logits,
        hidden_clip: model.hidden_clip,
        clip_counter_buf: Some(&counter_buf),
        out_token_id: None,
        slot_pool: None,
        profiler: None,
        taps: Some(&taps),
    };

    model.record_forward(&mut cmd, &params)?;
    let Some(dispatch_trace) = vulkan_command_list(&mut cmd)?.take_trace() else {
        return Err(flm_common::Error::Compute(
            ERR_TRACE_NOT_RECORDED.to_owned(),
        ));
    };
    cmd.submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    print_dispatch_trace_report(&dispatch_trace, &taps)
}

/// Options and arguments for model inspection.
#[derive(Debug, Clone)]
pub struct InspectArgs<'a> {
    /// Path to model directory.
    pub model_dir: &'a Path,
    /// Architecture override if specified.
    pub arch_override: Option<&'a str>,
    /// Whether to print architecture detection breakdown.
    pub explain_arch: bool,
    /// Whether to print the planned `ExecutionPolicy` and `MemoryBudget.source`.
    pub plan: bool,
    /// Whether to run execution dispatch tracing on GPU (I6 / L13.59).
    pub trace: bool,
    /// Backend kind for GPU tracing.
    pub backend: BackendKind,
}

fn print_safetensors_and_budget(
    model_dir: &Path,
    has_weights: bool,
    spec: &flm_common::ModelSpec,
    size_gb: f64,
) -> Result<()> {
    if has_weights {
        let st = flm_safetensors::SafeTensors::open(model_dir)?;
        crate::out_println!("\nSafetensors Inventory:");
        crate::out_println!("  Tensors:    {}", st.len());
        crate::out_println!("  File Size:  {}", format_gb_with_human(size_gb));
    } else {
        crate::out_println!(
            "\nWeights: model weights (model.safetensors / model.safetensors.index.json) not present."
        );
    }
    print_memory_budget(spec, size_gb);
    Ok(())
}

#[derive(Debug, serde::Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
enum ArchDetectionEntryJson {
    Claimed { id: ArchId, confidence: String },
    Rejected { id: ArchId, reason: String },
}

#[derive(Debug, serde::Serialize)]
#[serde(untagged)]
enum InspectExecutionPolicyJson {
    Plan {
        budget_source: String,
        usable_pool_bytes: u64,
        expert_cache_bytes: u64,
        kv_cache_bytes: u64,
        host_reserve_bytes: u64,
        io_staging_bytes: u64,
        planned_slots: String,
        planned_io_threads: usize,
    },
    Error {
        error: String,
    },
}

#[derive(Debug, serde::Serialize)]
struct InspectModelTopologyJson {
    is_dense: bool,
    hidden_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    tie_word_embeddings: bool,
}

#[derive(Debug, serde::Serialize)]
struct InspectReportJson<'a> {
    model_dir: &'a Path,
    architecture: ArchId,
    claim_info: &'a str,
    #[serde(flatten)]
    topology: InspectModelTopologyJson,
    has_weights: bool,
    size_gb: f64,
    resident_gb: f64,
    expert_cache_gb: f64,
    kv_arena_gb: f64,
    total_weights_gb: f64,
    planned_slots: usize,
    explain_arch: Vec<ArchDetectionEntryJson>,
    plan: bool,
    execution_policy: Option<InspectExecutionPolicyJson>,
}

fn print_gguf_and_budget(
    gguf_path: &Path,
    tensor_count: usize,
    spec: &flm_common::ModelSpec,
    size_gb: f64,
) {
    let file_label = gguf_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.gguf");
    crate::out_println!("\nGGUF Inventory:");
    crate::out_println!("  Primary:    {file_label}");
    crate::out_println!("  Tensors:    {tensor_count}");
    crate::out_println!("  File Size:  {}", format_gb_with_human(size_gb));
    print_memory_budget(spec, size_gb);
}

fn emit_inspect_json(
    args: &InspectArgs<'_>,
    model_dir: &Path,
    arch_and_claim: (ArchId, &str),
    spec: &flm_common::ModelSpec,
    config_json: Option<&serde_json::Value>,
    has_weights: bool,
    size_gb: f64,
) {
    let (arch_id, claim_info) = arch_and_claim;
    let (resident_gb, expert_cache_gb, kv_arena_gb, total_weights_gb, slot_count) =
        compute_dynamic_budget_gb(spec, size_gb);
    let mut adapters = Vec::new();
    if args.explain_arch {
        if let Some(cfg_json) = config_json {
            for &arch in ArchRegistry::builtin() {
                match arch.detect(cfg_json) {
                    Detection::Claim(conf) => {
                        adapters.push(ArchDetectionEntryJson::Claimed {
                            id: arch.id(),
                            confidence: format!("{conf:?}"),
                        });
                    }
                    Detection::Reject(reason) => {
                        adapters.push(ArchDetectionEntryJson::Rejected {
                            id: arch.id(),
                            reason: format!("{reason:?}"),
                        });
                    }
                }
            }
        } else {
            adapters.push(ArchDetectionEntryJson::Claimed {
                id: arch_id,
                confidence: "GgufMetadata".to_owned(),
            });
        }
    }
    let execution_policy = if args.plan {
        Some(match derive_execution_policy_plan(model_dir, spec) {
            Ok(policy) => {
                let mb = &policy.memory_budget;
                InspectExecutionPolicyJson::Plan {
                    budget_source: format!("{:?}", mb.source),
                    usable_pool_bytes: mb.usable_pool_bytes,
                    expert_cache_bytes: mb.expert_cache.max,
                    kv_cache_bytes: mb.kv_cache.max,
                    host_reserve_bytes: mb.host_reserve.max,
                    io_staging_bytes: mb.io_staging.max,
                    planned_slots: format!("{:?}", policy.slots),
                    planned_io_threads: policy.io_threads,
                }
            }
            Err(err) => InspectExecutionPolicyJson::Error {
                error: err.to_string(),
            },
        })
    } else {
        None
    };
    crate::out_json!(&InspectReportJson {
        model_dir,
        architecture: arch_id,
        claim_info,
        topology: InspectModelTopologyJson {
            is_dense: spec.is_dense(),
            hidden_size: spec.dims.hidden_size,
            num_hidden_layers: spec.dims.num_hidden_layers,
            vocab_size: spec.dims.vocab_size,
            tie_word_embeddings: spec.dims.tie_word_embeddings,
        },
        has_weights,
        size_gb,
        resident_gb,
        expert_cache_gb,
        kv_arena_gb,
        total_weights_gb,
        planned_slots: slot_count,
        explain_arch: adapters,
        plan: args.plan,
        execution_policy,
    });
}

/// Inspect a model directory without requiring a GPU (or with GPU when `--trace` is passed).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `.safetensors` weights are missing, or [`flm_common::Error`]
/// if the model configuration cannot be read or if tracing fails.
pub fn run_inspect(args: &InspectArgs<'_>) -> Result<()> {
    run_inspect_with_synthetic_zeros(args, false)
}

/// Inspect a model directory, optionally permitting synthetic all-zero weights (`--allow-synthetic-zeros`, `L139.B.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Config`] if `.safetensors` weights are missing and `allow_synthetic_zeros` is `false`.
pub fn run_inspect_with_synthetic_zeros(
    args: &InspectArgs<'_>,
    allow_synthetic_zeros: bool,
) -> Result<()> {
    let resolved = crate::backend::resolve_model_dir(args.model_dir);
    let model_dir = resolved.as_path();
    if super::strata_cmd::is_strata_pack(model_dir) {
        return super::strata_cmd::run_strata_inspect(args);
    }
    let config_path = model_dir.join(FILE_CONFIG_JSON);
    if !config_path.exists() {
        if let Some(gguf_path) = crate::backend::gguf::resolve_gguf_entry(model_dir) {
            return run_gguf_inspect(args, model_dir, &gguf_path);
        }
        return Err(flm_common::Error::Config(format!(
            "{ERR_CONFIG_NOT_FOUND}{}",
            config_path.display()
        )));
    }

    let config_bytes = std::fs::read(&config_path)?;
    let config_json: serde_json::Value = serde_json::from_slice(&config_bytes)?;

    let resolved_arch = ArchRegistry::resolve(args.arch_override, &config_json)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    let spec = resolved_arch
        .spec(&config_json)
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let detection = resolved_arch.detect(&config_json);
    let claim_info = match detection {
        Detection::Claim(conf) => {
            let conf_str = match conf {
                Confidence::Exact => "exact via architectures[0]",
                Confidence::Heuristic => "heuristic",
            };
            format!("claimed by {resolved_arch:?}, confidence: {conf_str}")
        }
        Detection::Reject(_) => "explicit override via --arch".to_owned(),
    };

    let has_weights = flm_safetensors::SafeTensors::has_weights_in_dir(model_dir);
    if !has_weights {
        if let Some(gguf_path) = crate::backend::gguf::resolve_gguf_entry(model_dir) {
            return run_gguf_inspect(args, model_dir, &gguf_path);
        }
        if !allow_synthetic_zeros {
            return Err(flm_common::Error::Config(format!(
                "model weights (model.safetensors / model.safetensors.index.json) not found in {}; pass --allow-synthetic-zeros to inspect with synthetic zero weights",
                model_dir.display()
            )));
        }
    }
    let size_gb = if has_weights {
        flm_safetensors::SafeTensors::open(model_dir)
            .map_or(0.0, |st| bytes_to_gb(st.source().len()))
    } else {
        let context = crate::backend::init_context(BackendKind::Cpu)?;
        let synthetic_model = load_or_create_dummy_model(
            &context,
            model_dir,
            args.arch_override,
            resolved_arch,
            &spec,
            &config_json,
            allow_synthetic_zeros,
        )?;
        tracing::trace!(
            layers = synthetic_model.layers.len(),
            "verified synthetic model layout"
        );
        0.0
    };

    if crate::output::is_json() {
        emit_inspect_json(
            args,
            model_dir,
            (resolved_arch.id(), &claim_info),
            &spec,
            Some(&config_json),
            has_weights,
            size_gb,
        );
        return Ok(());
    }

    if args.explain_arch {
        print_arch_explanation(&config_json);
    }

    print_model_header(model_dir, resolved_arch.id(), &claim_info, &spec, size_gb);
    print_topology(&spec);
    print_safetensors_and_budget(model_dir, has_weights, &spec, size_gb)?;

    if args.plan {
        print_execution_policy_plan(model_dir, &spec);
    }

    if args.trace {
        run_inspect_trace(
            model_dir,
            args.arch_override,
            resolved_arch,
            &spec,
            &config_json,
            args.backend,
            allow_synthetic_zeros,
        )?;
    }

    Ok(())
}

fn total_gguf_bytes(model_dir: &Path, primary_gguf: &Path) -> u64 {
    if model_dir.is_file() {
        return match std::fs::metadata(model_dir) {
            Ok(m) => m.len(),
            Err(err) => {
                tracing::debug!(path = %model_dir.display(), error = %err, "Failed reading GGUF file metadata");
                0
            }
        };
    }
    let mut sum = 0u64;
    match std::fs::read_dir(model_dir) {
        Ok(rd) => {
            for entry_res in rd {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::debug!(error = %err, "Skipping unreadable GGUF directory entry");
                        continue;
                    }
                };
                let p = entry.path();
                if p.is_file()
                    && p.extension()
                        .is_some_and(|e| e.eq_ignore_ascii_case(EXT_GGUF))
                    && !p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(flm_get::hub::is_mmproj_file)
                {
                    match entry.metadata() {
                        Ok(meta) => sum = sum.saturating_add(meta.len()),
                        Err(err) => {
                            tracing::debug!(path = %p.display(), error = %err, "Failed reading GGUF shard metadata");
                        }
                    }
                }
            }
        }
        Err(err) => {
            tracing::debug!(path = %model_dir.display(), error = %err, "Failed reading GGUF directory");
        }
    }
    if sum > 0 {
        sum
    } else {
        match std::fs::metadata(primary_gguf) {
            Ok(m) => m.len(),
            Err(err) => {
                tracing::debug!(path = %primary_gguf.display(), error = %err, "Failed reading primary GGUF metadata");
                0
            }
        }
    }
}

fn run_gguf_inspect(args: &InspectArgs<'_>, model_dir: &Path, gguf_path: &Path) -> Result<()> {
    let spec = crate::backend::fit_planner::resolve_primary_gguf_model_spec(
        gguf_path,
        args.arch_override,
    )?;
    let store = flm_safetensors::gguf::GgufMappedStore::open(gguf_path).map_err(|err| {
        flm_common::Error::Config(format!(
            "failed opening GGUF checkpoint '{}': {err}",
            gguf_path.display()
        ))
    })?;
    let tensor_count = store.tensors().len();
    let size_gb = bytes_to_gb(total_gguf_bytes(model_dir, gguf_path));
    let file_label = gguf_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model.gguf");
    let claim_info = if args.arch_override.is_some() {
        format!("GGUF metadata ({file_label}, explicit override via --arch)")
    } else {
        format!("GGUF metadata ({file_label})")
    };

    if crate::output::is_json() {
        emit_inspect_json(
            args,
            model_dir,
            (spec.arch, &claim_info),
            &spec,
            None,
            true,
            size_gb,
        );
        return Ok(());
    }

    if args.explain_arch {
        crate::out_println!("{HEADER_INSPECT_DIVIDER}");
        crate::out_println!("Architecture Detection Explanation (GGUF general.architecture):");
        crate::out_println!("{HEADER_INSPECT_DIVIDER}");
        crate::out_println!("  [Claimed]  {:<16} ({claim_info})", spec.arch);
    }

    print_model_header(model_dir, spec.arch, &claim_info, &spec, size_gb);
    print_topology(&spec);
    print_gguf_and_budget(gguf_path, tensor_count, &spec, size_gb);

    if args.plan {
        print_execution_policy_plan(model_dir, &spec);
    }

    if args.trace {
        return Err(flm_common::Error::Config(
            "GPU dispatch tracing (--trace) requires a SafeTensors directory; GGUF inspection completed offline"
                .to_owned(),
        ));
    }

    Ok(())
}
