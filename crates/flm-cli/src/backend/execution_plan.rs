//! Device capability profiling and execution plan derivation for CLI engines (`L41.1`, `L41.2`).

use flm_common::{ModelSpec, Result};
use flm_engine::Engine;
use flm_model::{loader::ActiveLayerMask, model::Model};

/// Minimal placeholder vocabulary size (`1`) when sizing a worker shard without embeddings/head.
const WORKER_PLACEHOLDER_VOCAB_SIZE: usize = 1;

/// Scopes a [`ModelSpec`] down to only the decoder layers and embedding/head weights resident
/// under `layer_mask` so fit and slot-pool planning checks strictly this device's shard.
#[must_use]
pub fn scope_model_spec_for_layer_mask(spec: &ModelSpec, layer_mask: ActiveLayerMask) -> ModelSpec {
    if matches!(layer_mask, ActiveLayerMask::All) {
        return spec.clone();
    }
    let mut scoped = spec.clone();
    scoped.layers = spec
        .layers
        .iter()
        .enumerate()
        .filter(|&(idx, _plan)| layer_mask.is_layer_active(idx))
        .map(|(_idx, &plan)| plan)
        .collect();
    scoped.dims.num_hidden_layers = scoped.layers.len();
    if !layer_mask.includes_embed() && !layer_mask.includes_head() {
        scoped.dims.vocab_size = WORKER_PLACEHOLDER_VOCAB_SIZE;
    }
    scoped
}

fn scope_model_spec_for_loaded_model(model: &Model) -> ModelSpec {
    let base = model.spec();
    let active_count = model.layers.iter().filter(|l| l.is_active()).count();
    if active_count == model.layers.len() {
        return base.clone();
    }
    let mut scoped = base.clone();
    scoped.layers = base
        .layers
        .iter()
        .enumerate()
        .filter(|&(idx, _plan)| {
            model
                .layers
                .get(idx)
                .is_some_and(flm_model::model::DecoderLayer::is_active)
        })
        .map(|(_idx, &plan)| plan)
        .collect();
    scoped.dims.num_hidden_layers = scoped.layers.len();
    if model.word_embeddings.out_features == 0 && model.lm_head.out_features == 0 {
        scoped.dims.vocab_size = WORKER_PLACEHOLDER_VOCAB_SIZE;
    }
    scoped
}

/// Builds a structured [`flm_common::DeviceProfile`] matching host capabilities and memory allocations.
#[must_use]
pub fn build_device_profile(
    caps: &flm_common::HostCapabilities,
    available_mem: u64,
    total_ram: u64,
) -> flm_common::DeviceProfile {
    flm_common::DeviceProfile {
        memory: flm_common::MemoryProfile {
            total_ram_bytes: total_ram,
            available_budget_bytes: available_mem,
            device_local_budget_bytes: available_mem,
            pressure: flm_common::MemoryPressure::Normal,
            architecture: if caps.unified_memory {
                flm_common::MemoryArchitecture::Unified
            } else {
                flm_common::MemoryArchitecture::Discrete
            },
            reclaimable_breakdown: None,
        },
        storage: flm_common::StorageProfile::default(),
        compute: flm_common::ComputeProfile::default(),
        limits: flm_common::DeviceLimits {
            max_storage_buffer_range: caps.max_storage_buffer_binding_size,
            ..flm_common::DeviceLimits::default()
        },
        thermal: flm_common::ThermalProfile::default(),
    }
}

/// Derive the [`flm_common::ExecutionPlan`] for a loaded [`Engine`] using honest device capabilities (`L41.1`, `L41.2`).
///
/// # Errors
/// Returns [`flm_common::Error::PlanShortfall`] if host capabilities cannot satisfy model requirements.
pub fn derive_execution_plan_for_engine(
    engine: &Engine,
    slots_override: Option<usize>,
) -> Result<flm_common::ExecutionPlan> {
    let spec = scope_model_spec_for_loaded_model(&engine.model);
    let mem_cfg = engine.model.model_dir().map_or_else(
        flm_config::MemoryConfig::default,
        flm_engine::load_memory_config_from_dir,
    );
    let mut shape = flm_common::SessionShape::from_memory_config(&mem_cfg);
    let paged_context = engine
        .policy
        .kv_pages
        .max_pages()
        .saturating_mul(engine.policy.kv_pages.tokens_per_page());
    if paged_context > 0 {
        shape.max_context_tokens = paged_context;
    }
    let mut caps = flm_common::host_capabilities(engine.model.context.as_ref());
    if caps.unified_memory {
        const NO_SLOT_POOL_BYTES: u64 = 0;
        let resident_pool_bytes = if let Some(pool) = &engine.slot_pool {
            (pool.num_slots() * pool.slot_bytes()) as u64
        } else {
            NO_SLOT_POOL_BYTES
        };
        let already_allocated =
            (spec.non_expert_resident_bytes() as u64).saturating_add(resident_pool_bytes);
        caps.device_memory_bytes = caps.device_memory_bytes.saturating_add(already_allocated);
    }
    let active_kv = super::cli_kv_precision_override().unwrap_or(engine.policy.quant.kv);
    let live_total_ram = match flm_stream::read_mem_total_bytes() {
        Ok(total) => total.max(caps.device_memory_bytes),
        Err(err) => {
            tracing::debug!(error = %err, "read_mem_total_bytes unavailable; falling back to caps.device_memory_bytes");
            caps.device_memory_bytes
        }
    };
    let mut plan = flm_common::ExecutionPlan::derive_with_total_ram_and_kv_precision(
        &spec,
        &caps,
        &shape,
        live_total_ram,
        active_kv,
    )?;
    if !mem_cfg.is_empty() {
        let profile = build_device_profile(&caps, live_total_ram, caps.device_memory_bytes);
        match flm_common::policy::plan_with_config(&profile, &spec, &shape, &mem_cfg) {
            Ok(policy) => {
                plan.slot_pool_size = policy.slots.count();
                plan.policy = policy;
            }
            Err(err) => {
                tracing::warn!("MemoryConfig override failed validation, using base plan: {err}");
            }
        }
    }
    plan.policy.quant.kv = active_kv;
    if let flm_common::ResidencyPolicy::StreamedExperts(ref opts) = plan.policy.residency {
        plan.prefetch_depth = opts.prefetch_depth;
    }

    if !spec.is_dense() {
        if let Some(pool) = &engine.slot_pool {
            let realized_slots = pool.num_slots();
            reconcile_streamed_moe_plan(
                &mut plan,
                realized_slots,
                spec.total_routed_experts(),
                engine.stream_options().prefetch_depth,
            );
        } else if let Some(s) = slots_override {
            let target_slots = s.max(spec.min_slots());
            let prefetch_depth = engine
                .stream_options()
                .prefetch_depth
                .max(plan.prefetch_depth)
                .max(flm_engine::stream_init::STREAMED_MOE_PREROUTER_MIN_PREFETCH_DEPTH);
            reconcile_streamed_moe_plan(
                &mut plan,
                target_slots,
                spec.total_routed_experts(),
                prefetch_depth,
            );
        }
    }
    Ok(plan)
}

fn reconcile_streamed_moe_plan(
    plan: &mut flm_common::ExecutionPlan,
    realized_slots: usize,
    total_routed_experts: usize,
    prefetch_depth: usize,
) {
    *plan = plan
        .clone()
        .with_resolved_residency(realized_slots, total_routed_experts);
    if matches!(plan.class, flm_common::ExecutionClass::StreamedMoe) {
        plan.prefetch_depth = prefetch_depth;
        let mut stream_opts = match &plan.policy.residency {
            flm_common::ResidencyPolicy::StreamedExperts(opts) => opts.clone(),
            flm_common::ResidencyPolicy::Resident => flm_common::StreamOptions::baseline(),
        };
        stream_opts.slots = realized_slots;
        stream_opts.prefetch_depth = prefetch_depth;
        plan.policy.residency = flm_common::ResidencyPolicy::StreamedExperts(stream_opts);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_common::{
        ExecutionClass, GenerationConfig, ResidencyPolicy, plan::MeasuredHitRateDistribution,
    };
    use flm_engine::Engine;
    use flm_model::{ModelConfig, model::Model};
    use flm_stream::{StreamMode, StreamOptions, VulkanSlotPool};
    use flm_testkit::TinyModelSpec;
    use flm_tokenizer::{BpeTokenizer, Tokenizer};

    use super::*;

    const NUM_LAYERS: usize = 4;
    const NUM_EXPERTS: usize = 8;
    const TOTAL_ROUTED_EXPERTS: usize = (NUM_LAYERS - 1) * NUM_EXPERTS;
    const REQUESTED_RESIDENT_SLOTS: usize = 2_944;
    const REALIZED_PARTIAL_SLOTS: usize = 12;
    const EXPECTED_PREFETCH_DEPTH: usize = 2;

    fn build_moe_engine_with_realized_pool(realized_slots: usize, prefetch_depth: usize) -> Engine {
        let tiny = TinyModelSpec {
            num_layers: NUM_LAYERS,
            num_experts: NUM_EXPERTS,
            hidden_size: 64,
            intermediate_size: 128,
            group_size: 64,
            vocab_size: 256,
        };
        let config =
            ModelConfig::from_json_str(&tiny.config_json_string()).expect("tiny MoE config parses");
        let device: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let model = Arc::new(Model::zeros(device, &config));
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(BpeTokenizer::dummy());
        let mut opts = StreamOptions {
            mode: if realized_slots < TOTAL_ROUTED_EXPERTS {
                StreamMode::Verify
            } else {
                StreamMode::Resident
            },
            prefetch_depth,
            ..StreamOptions::default()
        };
        opts.set_explicit_slots(realized_slots);
        let mut engine = Engine::with_stream_options(
            Arc::clone(&model),
            tokenizer,
            GenerationConfig::default(),
            opts,
        )
        .expect("engine builds");
        let pool: Arc<dyn flm_stream::SlotPool> = Arc::new(
            VulkanSlotPool::new_host(realized_slots, model.expert_bundle_bytes())
                .expect("host slot pool"),
        );
        engine.slot_pool = Some(pool);
        engine.stream_options.slots = realized_slots;
        engine.stream_options.prefetch_depth = prefetch_depth;
        engine
    }

    #[test]
    fn test_execution_plan_reconciles_realized_slot_pool_when_slots_override_exceeds_realized() {
        let engine =
            build_moe_engine_with_realized_pool(REALIZED_PARTIAL_SLOTS, EXPECTED_PREFETCH_DEPTH);

        // Requesting `--slots 2944` while post-trunk slot sizing realized `< total_routed_experts`
        // must report StreamedMoe, the realized slot count, and engine's non-zero prefetch_depth.
        let plan = derive_execution_plan_for_engine(&engine, Some(REQUESTED_RESIDENT_SLOTS))
            .expect("derive_execution_plan_for_engine must succeed");
        assert_eq!(plan.class, ExecutionClass::StreamedMoe);
        assert_eq!(plan.slot_pool_size, REALIZED_PARTIAL_SLOTS);
        assert_eq!(plan.prefetch_depth, EXPECTED_PREFETCH_DEPTH);
        match &plan.policy.residency {
            ResidencyPolicy::StreamedExperts(opts) => {
                assert_eq!(opts.slots, REALIZED_PARTIAL_SLOTS);
                assert_eq!(opts.prefetch_depth, EXPECTED_PREFETCH_DEPTH);
            }
            ResidencyPolicy::Resident => {
                panic!("realized partial slot pool must never report ResidencyPolicy::Resident");
            }
        }
        let op = plan.resolve_operating_point(
            REALIZED_PARTIAL_SLOTS,
            TOTAL_ROUTED_EXPERTS,
            true,
            MeasuredHitRateDistribution::default(),
        );
        assert_eq!(op.execution_class, ExecutionClass::StreamedMoe);
        assert_eq!(op.slot_pool_size as usize, REALIZED_PARTIAL_SLOTS);
        assert_eq!(
            op.prefetch_depth,
            Some(u32::try_from(EXPECTED_PREFETCH_DEPTH).expect("depth fits u32")),
            "operating_point.prefetch_depth must be non-null for StreamedMoe with prerouter"
        );
        let banner = plan.banner_summary();
        assert!(banner.contains("StreamedMoe"), "banner: {banner}");
        assert!(
            banner.contains(&format!("slot_pool_size={REALIZED_PARTIAL_SLOTS}")),
            "banner: {banner}"
        );
        assert!(
            banner.contains(&format!("prefetch_depth={EXPECTED_PREFETCH_DEPTH}")),
            "banner: {banner}"
        );

        // Omitting `--slots` must reconcile identically against the realized pool & prefetch depth.
        let auto_plan = derive_execution_plan_for_engine(&engine, None)
            .expect("derive_execution_plan_for_engine(None) must succeed");
        assert_eq!(auto_plan.class, ExecutionClass::StreamedMoe);
        assert_eq!(auto_plan.slot_pool_size, REALIZED_PARTIAL_SLOTS);
        assert_eq!(auto_plan.prefetch_depth, EXPECTED_PREFETCH_DEPTH);
    }

    #[test]
    fn test_execution_plan_preserves_resident_moe_and_explicit_zero_ablation() {
        let resident_engine = build_moe_engine_with_realized_pool(TOTAL_ROUTED_EXPERTS, 0);
        let resident_plan =
            derive_execution_plan_for_engine(&resident_engine, Some(REQUESTED_RESIDENT_SLOTS))
                .expect("resident plan");
        assert_eq!(resident_plan.class, ExecutionClass::ResidentMoe);
        assert_eq!(resident_plan.slot_pool_size, TOTAL_ROUTED_EXPERTS);
        assert_eq!(resident_plan.prefetch_depth, 0);
        assert!(matches!(
            resident_plan.policy.residency,
            ResidencyPolicy::Resident
        ));

        let ablation_engine = build_moe_engine_with_realized_pool(REALIZED_PARTIAL_SLOTS, 0);
        let ablation_plan =
            derive_execution_plan_for_engine(&ablation_engine, Some(REQUESTED_RESIDENT_SLOTS))
                .expect("ablation plan");
        assert_eq!(ablation_plan.class, ExecutionClass::StreamedMoe);
        assert_eq!(ablation_plan.slot_pool_size, REALIZED_PARTIAL_SLOTS);
        assert_eq!(ablation_plan.prefetch_depth, 0);
    }
}
