//! Diagnostics and startup banner formatting for Flm inference server.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use flm_common::{AttentionKind, MlpKind};
use flm_engine::Engine;
use gpu_compute::{ComputeDevice, DeviceCaps};

use crate::{backend::vulkan_context, rusage::get_peak_rss_bytes};

macro_rules! append_fmt {
    ($dst:expr, $($arg:tt)*) => {
        match write!($dst, $($arg)*) {
            Ok(()) => {}
            Err(err) => {
                tracing::error!("Banner format error: {err}");
            }
        }
    };
}

/// Device label logged when the backend exposes no vendor-specific identity.
const BACKEND_LABEL_NEUTRAL: &str = "(portable compute device)";

/// Bytes in one mebibyte, used for human-readable memory reporting.
const BYTES_PER_MIB: u64 = 1024 * 1024;

fn u64_to_f64(bytes: u64) -> f64 {
    f64::from((bytes >> 32) as u32) * 4_294_967_296.0 + f64::from((bytes & 0xFFFF_FFFF) as u32)
}

/// Device limits that every backend reports, for backends whose details we cannot enumerate.
fn format_neutral_device_section(out: &mut String, device: &dyn ComputeDevice, caps: &DeviceCaps) {
    out.push_str("[Compute Device]\n");
    append_fmt!(
        out,
        "  Backend:             {}\n",
        crate::backend::backend_kind_of(device).as_str()
    );
    append_fmt!(out, "  Device Name:         {}\n", device.name());
    append_fmt!(out, "  Device Kind:         {:?}\n", caps.kind_hint);
    append_fmt!(out, "  Architecture:        {}\n", caps.architecture);
    append_fmt!(
        out,
        "  Max Invocations:     {}\n",
        caps.max_workgroup_invocations
    );
    append_fmt!(
        out,
        "  Storage Bindings:    {}\n",
        caps.max_bindings_per_dispatch
    );
    append_fmt!(
        out,
        "  Push Constants:      {} bytes\n\n",
        caps.max_push_constant_size
    );
}

fn format_neutral_features_section(out: &mut String, caps: &DeviceCaps) {
    out.push_str("[Device Features]\n");
    append_fmt!(out, "  Native f16:          {}\n", caps.supports_f16);
    append_fmt!(out, "  Timestamp Queries:   {}\n", caps.supports_timestamps);
    append_fmt!(
        out,
        "  Cooperative Matrix:  {}\n",
        caps.supports_cooperative_matrix
    );
    append_fmt!(out, "  Upload Strategy:     {:?}\n", caps.upload_strategy);
    append_fmt!(
        out,
        "  Subgroup Width:      {}\n\n",
        caps.subgroup.subgroup_size
    );
}

fn format_neutral_memory_section(
    out: &mut String,
    device: &dyn ComputeDevice,
    exec_plan: &flm_common::ExecutionPlan,
    expert_bundle_bytes: usize,
) {
    let mib = u64_to_f64(BYTES_PER_MIB);
    let peak_rss_mb = u64_to_f64(get_peak_rss_bytes()) / mib;
    let slot_bytes = (exec_plan.slot_pool_size as u64).saturating_mul(expert_bundle_bytes as u64);
    let slot_mb = u64_to_f64(slot_bytes) / mib;

    out.push_str("[Memory Budget (Target)]\n");
    append_fmt!(
        out,
        "  Execution Class:     {} ({})\n",
        exec_plan.class.code(),
        exec_plan.class.as_str()
    );
    append_fmt!(out, "  Host Tier:           {}\n", exec_plan.tier.as_str());
    match device.memory_usage() {
        Some(usage) => {
            let allocated_mb = u64_to_f64(usage.allocated_bytes) / mib;
            let peak_mb = u64_to_f64(usage.peak_allocated_bytes) / mib;
            append_fmt!(out, "  Device Allocated:    {allocated_mb:.1} MB\n");
            append_fmt!(out, "  Device Peak:         {peak_mb:.1} MB\n");
            match usage.available_bytes {
                Some(available) => {
                    let available_mb = u64_to_f64(available) / mib;
                    append_fmt!(out, "  Device Available:    {available_mb:.1} MB\n");
                }
                None => out.push_str("  Device Available:    (not reported by backend)\n"),
            }
        }
        None => out.push_str("  Device Memory:       (not reported by backend)\n"),
    }
    append_fmt!(
        out,
        "  Expert Slot Pool:    {} active slots ({slot_mb:.1} MB)\n",
        exec_plan.slot_pool_size
    );
    append_fmt!(out, "  Current Host RSS:    {peak_rss_mb:.2} MB\n\n");
}

fn format_device_section(out: &mut String, info: &gpu_compute::vulkan::DeviceInfo) {
    out.push_str("[Vulkan Compute Device]\n");
    out.push_str("  Backend:             vulkan\n");
    append_fmt!(out, "  Device Name:         {}\n", info.name);
    append_fmt!(out, "  Device Kind:         {:?}\n", info.kind);
    append_fmt!(out, "  Architecture:        {}\n", info.caps.architecture);
    append_fmt!(out, "  Driver Version:      0x{:x}\n", info.driver_version);
    append_fmt!(
        out,
        "  Vendor / Device ID:  0x{:04x} / 0x{:04x}\n\n",
        info.vendor_id,
        info.device_id
    );
}

fn format_limits_section(out: &mut String, info: &gpu_compute::vulkan::DeviceInfo) {
    out.push_str("[Device Limits]\n");
    append_fmt!(
        out,
        "  Max Workgroup Size:  {:?}\n",
        info.max_workgroup_size
    );
    append_fmt!(
        out,
        "  Max Workgroup Count: {:?}\n",
        info.max_workgroup_count
    );
    append_fmt!(
        out,
        "  Max Invocations:     {}\n",
        info.max_workgroup_invocations
    );
    append_fmt!(
        out,
        "  Storage Buffers:     {} per stage\n",
        info.max_storage_buffer_bindings
    );
    append_fmt!(
        out,
        "  Uniform Buffers:     {} per stage\n",
        info.max_uniform_buffer_bindings
    );
    append_fmt!(
        out,
        "  Storage Alignment:   {} bytes\n",
        info.min_storage_buffer_offset_alignment
    );
    let max_gb = u64_to_f64(info.max_storage_buffer_range) / 1e9;
    append_fmt!(out, "  Max Storage Range:   {max_gb:.1} GB\n");
    append_fmt!(
        out,
        "  Push Constant Limit: {} bytes\n",
        info.max_push_constant_size
    );
    append_fmt!(
        out,
        "  Timestamp Period:    {:.2} ns\n\n",
        info.timestamp_period
    );
}

fn format_features_section(out: &mut String) {
    out.push_str("[Granted Vulkan Features]\n");
    out.push_str("  API Version:         Vulkan 1.1 (Compute Baseline)\n");
    out.push_str("  Compute Shaders:     Granted\n");
    out.push_str("  Storage Buffers:     Granted\n");
    out.push_str("  Push Constants:      Granted\n");
    out.push_str("  Memory Suballocation: Granted (Device / Upload / Unified)\n");
    out.push_str("  Pipeline Cache:      Active (Persistent disk cache enabled)\n\n");
}

fn format_memory_section(
    out: &mut String,
    info: &gpu_compute::vulkan::DeviceInfo,
    spec: &flm_common::ModelSpec,
    exec_plan: &flm_common::ExecutionPlan,
    expert_bundle_bytes: usize,
) {
    let mut heaps_str = String::new();
    for h in &info.memory_heaps {
        let size_mb = u64_to_f64(h.size) / (1024.0 * 1024.0);
        let loc = if h.is_device_local {
            "DeviceLocal"
        } else {
            "Host"
        };
        append_fmt!(heaps_str, "\n    Heap {}: {size_mb:.1} MB ({loc})", h.index);
    }

    let peak_rss_mb = u64_to_f64(get_peak_rss_bytes()) / (1024.0 * 1024.0);
    let slot_bytes = (exec_plan.slot_pool_size as u64).saturating_mul(expert_bundle_bytes as u64);
    let slot_mb = u64_to_f64(slot_bytes) / (1024.0 * 1024.0);

    out.push_str("[Memory Budget (Target)]\n");
    append_fmt!(
        out,
        "  Execution Class:     {} ({})\n",
        exec_plan.class.code(),
        exec_plan.class.as_str()
    );
    append_fmt!(out, "  Host Tier:           {}\n", exec_plan.tier.as_str());
    append_fmt!(out, "  Memory Heaps:       {heaps_str}\n");
    let floor = flm_common::policy::compute_feasibility_floor(
        spec,
        &flm_common::policy::SessionShape::from_memory_config(
            &flm_common::policy::MemoryConfig::default(),
        ),
        flm_common::policy::DEFAULT_IO_THREADS,
    );
    let resident_mb = u64_to_f64(floor.non_expert_resident_bytes) / (1024.0 * 1024.0);
    let attn_state_bytes = exec_plan
        .kv_budget_bytes
        .saturating_add(floor.recurrent_state_bytes);
    let attn_state_mb = u64_to_f64(attn_state_bytes) / (1024.0 * 1024.0);
    let peak_target_gpu_gb = u64_to_f64(
        floor
            .non_expert_resident_bytes
            .saturating_add(slot_bytes)
            .saturating_add(attn_state_bytes)
            .saturating_add(floor.activation_arena_bytes),
    ) / (1024.0 * 1024.0 * 1024.0);
    append_fmt!(
        out,
        "  Resident Weights:    ~{resident_mb:.1} MB (4-bit affine quantized embeddings + norms + layer 0)\n"
    );
    match exec_plan.class {
        flm_common::ExecutionClass::Dense => {
            out.push_str("  Expert Slot Pool:    Dense (0 routed slots)\n");
        }
        flm_common::ExecutionClass::TrainLora => {
            out.push_str("  Expert Slot Pool:    TrainLora (frozen base + trainable LoRA)\n");
        }
        flm_common::ExecutionClass::ResidentMoe => {
            append_fmt!(
                out,
                "  Expert Slot Pool:    {} active slots ({slot_mb:.1} MB, All Resident)\n",
                exec_plan.slot_pool_size
            );
        }
        flm_common::ExecutionClass::StreamedMoe => {
            append_fmt!(
                out,
                "  Expert Slot Pool:    {} active slots ({slot_mb:.1} MB)\n",
                exec_plan.slot_pool_size
            );
        }
    }
    append_fmt!(
        out,
        "  Attention State:     ~{attn_state_mb:.1} MB (MLA KV cache + KDA recurrent state)\n"
    );
    append_fmt!(out, "  Peak Target GPU:     ~{peak_target_gpu_gb:.2} GB\n");
    append_fmt!(out, "  Current Host RSS:    {peak_rss_mb:.2} MB\n\n");
}

fn format_providers_section(out: &mut String, engine: &Engine) {
    out.push_str("[Kernel Providers (Seam B)]\n");
    let active_providers = engine
        .model
        .ensure_kernels()
        .map_or_else(|_err| Vec::new(), |k| k.active_providers().to_vec());
    if active_providers.is_empty() {
        out.push_str("  Active Providers:    None (Portable WGSL Baseline)\n\n");
    } else {
        let names = active_providers
            .iter()
            .map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        append_fmt!(out, "  Active Providers:    {names}\n\n");
    }
}

fn format_plan_section(out: &mut String, plans: &[flm_common::LayerPlan], verbose: bool) {
    let mla_count = plans
        .iter()
        .filter(|p| p.attention == AttentionKind::Mla)
        .count();
    let kda_count = plans
        .iter()
        .filter(|p| p.attention == AttentionKind::Kda)
        .count();
    let gqa_count = plans
        .iter()
        .filter(|p| p.attention == AttentionKind::Gqa)
        .count();
    let mamba2_count = plans
        .iter()
        .filter(|p| p.attention == AttentionKind::Mamba2)
        .count();
    let rwkv7_count = plans
        .iter()
        .filter(|p| p.attention == AttentionKind::Rwkv7)
        .count();
    let dense_count = plans.iter().filter(|p| p.mlp == MlpKind::Dense).count();
    let moe_count = plans.iter().filter(|p| p.mlp == MlpKind::Moe).count();

    append_fmt!(
        out,
        "[Layer Execution Plan] (Total Layers: {})\n",
        plans.len()
    );
    if mamba2_count > 0 || rwkv7_count > 0 {
        append_fmt!(
            out,
            "  Attention:           {mla_count} MLA layers, {kda_count} KDA layers, {gqa_count} GQA layers, {mamba2_count} Mamba2 layers, {rwkv7_count} RWKV7 layers\n"
        );
    } else if gqa_count > 0 {
        append_fmt!(
            out,
            "  Attention:           {mla_count} MLA layers, {kda_count} KDA layers, {gqa_count} GQA layers\n"
        );
    } else {
        append_fmt!(
            out,
            "  Attention:           {mla_count} MLA layers, {kda_count} KDA layers\n"
        );
    }
    append_fmt!(
        out,
        "  MLP:                 {dense_count} Dense layer, {moe_count} MoE layers\n"
    );

    if verbose {
        out.push_str("  Detailed Breakdown:\n");
        for plan in plans {
            append_fmt!(
                out,
                "    Layer {:02}: {:?} attention, {:?} MLP\n",
                plan.layer_idx.get(),
                plan.attention,
                plan.mlp
            );
        }
    } else {
        out.push_str("  (Pass --verbose to list all layer plans individually)\n");
    }
}

/// Format the comprehensive startup banner reporting device limits, features, memory budget, and
/// layer plan.
#[must_use]
pub fn format_startup_banner(
    engine: &Engine,
    exec_plan: &flm_common::ExecutionPlan,
    host: &str,
    port: u16,
    verbose: bool,
) -> String {
    let device: &dyn ComputeDevice = engine.model.context.as_ref();
    let plans = &engine.model.plans;
    let expert_bundle_bytes = engine.model.expert_bundle_bytes();

    let mut out = String::new();
    out.push_str(&crate::mascot::render_default_ferris_cli_banner(
        crate::mascot::FerrisCliMood::Friendly,
        crate::mascot::ColorMode::detect(),
    ));
    out.push_str(
        "================================================================================\n",
    );
    out.push_str("                    Flm OpenAI-Compatible Inference Server                   \n");
    out.push_str(
        "================================================================================\n",
    );
    let backend = crate::backend::backend_kind_of(device);
    append_fmt!(out, "Listening:           http://{host}:{port}\n");
    append_fmt!(out, "Backend:             {}\n", backend.as_str());
    out.push_str("API Endpoints:\n");
    out.push_str("  - GET  /v1/models\n");
    out.push_str("  - POST /v1/chat/completions (supports streaming SSE)\n");
    out.push_str("  - GET  /health\n\n");

    if let Some(context) = vulkan_context(device) {
        let info = context.device_info();
        format_device_section(&mut out, info);
        format_limits_section(&mut out, info);
        format_features_section(&mut out);
        format_providers_section(&mut out, engine);
        let model_spec = engine.model.spec();
        format_memory_section(&mut out, info, model_spec, exec_plan, expert_bundle_bytes);
    } else {
        let caps = device.caps();
        format_neutral_device_section(&mut out, device, caps);
        format_neutral_features_section(&mut out, caps);
        format_providers_section(&mut out, engine);
        format_neutral_memory_section(&mut out, device, exec_plan, expert_bundle_bytes);
    }
    format_plan_section(&mut out, plans, verbose);

    out.push_str(
        "================================================================================\n",
    );
    out
}

fn log_plan_diagnostics(plans: &[flm_common::LayerPlan]) {
    let mla_count = plans
        .iter()
        .filter(|p| p.attention == AttentionKind::Mla)
        .count();
    let kda_count = plans
        .iter()
        .filter(|p| p.attention == AttentionKind::Kda)
        .count();
    let dense_count = plans.iter().filter(|p| p.mlp == MlpKind::Dense).count();
    let moe_count = plans.iter().filter(|p| p.mlp == MlpKind::Moe).count();

    tracing::info!(
        total_layers = plans.len(),
        mla_layers = mla_count,
        kda_layers = kda_count,
        dense_mlp_layers = dense_count,
        moe_mlp_layers = moe_count,
        "Startup: Layer execution plans loaded"
    );
}

fn log_memory_diagnostics(engine: &Engine) {
    let device: &dyn ComputeDevice = engine.model.context.as_ref();
    let Some(usage) = device.memory_usage() else {
        tracing::info!(
            peak_rss_bytes = get_peak_rss_bytes(),
            "Startup: backend does not report device memory accounting"
        );
        return;
    };

    tracing::info!(
        gpu_allocated_mb = usage.allocated_bytes.div_euclid(BYTES_PER_MIB),
        peak_gpu_mb = usage.peak_allocated_bytes.div_euclid(BYTES_PER_MIB),
        peak_rss_bytes = get_peak_rss_bytes(),
        "Startup: GPU memory allocated"
    );
}

/// Emit diagnostic tracing logs at startup with device limits, features, memory budget, and layer
/// plan.
pub fn log_startup_diagnostics(engine: &Engine, host: &str, port: u16) {
    let device: &dyn ComputeDevice = engine.model.context.as_ref();
    let caps = device.caps();
    let vulkan = vulkan_context(device).map(gpu_compute::vulkan::Context::device_info);
    let backend = crate::backend::backend_kind_of(device);

    tracing::info!(
        host = %host,
        port = port,
        backend = backend.as_str(),
        device = vulkan.map_or(BACKEND_LABEL_NEUTRAL, |info| info.name.as_str()),
        device_kind = ?caps.kind_hint,
        "Startup: Flm inference server initialized"
    );

    tracing::info!(
        max_workgroup_invocations = caps.max_workgroup_invocations,
        storage_buffer_bindings = caps.max_bindings_per_dispatch,
        push_constants_bytes = caps.max_push_constant_size,
        max_storage_buffer_range = caps.max_storage_buffer_range,
        "Startup: Device limits verified"
    );

    tracing::info!(
        native_f16 = caps.supports_f16,
        timestamp_queries = caps.supports_timestamps,
        cooperative_matrix = caps.supports_cooperative_matrix,
        upload_strategy = ?caps.upload_strategy,
        "Startup: Device features detected"
    );

    let active_providers = engine
        .model
        .ensure_kernels()
        .map_or_else(|_err| Vec::new(), |k| k.active_providers().to_vec());
    let provider_names = active_providers
        .iter()
        .map(|p| p.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let active_str = if provider_names.is_empty() {
        "none (wgsl baseline)"
    } else {
        &provider_names
    };
    tracing::info!(
        active_kernel_providers = active_str,
        "Startup: Kernel provider overrides active"
    );

    log_memory_diagnostics(engine);
    log_plan_diagnostics(&engine.model.plans);
}
