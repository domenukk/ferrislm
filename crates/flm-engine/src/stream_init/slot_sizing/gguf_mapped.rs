//! Zero-copy `GGUF`-mapped routed expert detection, `RssFile` advice, and post-trunk live slot
//! sizing reconciliation (`L203.F(1)`).
//!
//! Zero-copy `GGUF` checkpoints (`Mxfp4Tile::MappedGguf`, `KquantWords::Mapped`) stream routed
//! experts directly from [`flm_safetensors::GgufMappedStore`] with `model.expert_store == None`.
//! Without this module, post-trunk live `MemAvailable` and Android two-tier LMK slot sizing would
//! be bypassed on real devices because `ExpertStore` is only populated for `SafeTensors` archives.

use flm_common::{ExpertId, LayerIdx};
use flm_model::{
    model::{MlpModule, Model},
    modules::linear::{QuantLinear, RepackedTiles},
};
use flm_stream::{SlotSizingDecision, StreamOptions};

use super::{
    LivePostTrunkCapInputs, compute_live_post_trunk_slot_cap_inner, is_significant_slot_shortfall,
    shard_scoped_model_spec,
};

fn linear_is_zero_copy_mapped(linear: &QuantLinear) -> bool {
    linear
        .repacked_tile_4x8()
        .is_some_and(RepackedTiles::is_zero_copy_mapped)
}

fn advise_linear_zero_copy_dontneed(linear: &QuantLinear) -> bool {
    if !linear_is_zero_copy_mapped(linear) {
        return false;
    }
    linear.w_q.advise_range_dontneed();
    true
}

/// Returns `true` when any active MoE layer in `model` holds zero-copy file-backed `GGUF` routed
/// expert tiles (`Mxfp4Tile::MappedGguf` or `KquantWords::Mapped`).
#[must_use]
pub(super) fn model_has_zero_copy_mapped_routed_experts(model: &Model) -> bool {
    for layer in &model.layers {
        if !layer.is_active() {
            continue;
        }
        if let MlpModule::Moe(moe) = &layer.mlp {
            for expert in &moe.experts {
                if linear_is_zero_copy_mapped(&expert.up_proj)
                    || linear_is_zero_copy_mapped(&expert.gate_proj)
                    || linear_is_zero_copy_mapped(&expert.down_proj)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Issues page-safe `Advice::DontNeed` across zero-copy file-backed `GGUF` routed expert
/// projections selected by `include_expert(layer_idx, expert_id)`, returning the number of mapped
/// projections advised (`Track L207.A`).
pub(super) fn advise_zero_copy_mapped_routed_experts_where(
    model: &Model,
    mut include_expert: impl FnMut(LayerIdx, ExpertId) -> bool,
) -> usize {
    let mut advised = 0usize;
    for (layer_idx, layer) in model.layers.iter().enumerate() {
        if !layer.is_active() {
            continue;
        }
        let lid = LayerIdx::new(layer_idx);
        if let MlpModule::Moe(moe) = &layer.mlp {
            for expert in &moe.experts {
                if !include_expert(lid, ExpertId::new(expert.expert_id)) {
                    continue;
                }
                for proj in [&expert.up_proj, &expert.gate_proj, &expert.down_proj] {
                    if advise_linear_zero_copy_dontneed(proj) {
                        advised = advised.saturating_add(1);
                    }
                }
            }
        }
    }
    advised
}

/// Issues page-safe `Advice::DontNeed` across every zero-copy file-backed `GGUF` routed expert
/// projection in active MoE layers, returning the number of mapped projections advised.
pub(in crate::stream_init) fn advise_zero_copy_mapped_routed_experts_dontneed(
    model: &Model,
) -> usize {
    advise_zero_copy_mapped_routed_experts_where(model, |_lid, _eid| true)
}

/// Backing storage category of a model's active routed MoE experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RoutedExpertBacking {
    /// Routed experts stream from an attached `SafeTensors` [`flm_stream::ExpertStore`].
    SafetensorsStore,
    /// Routed experts borrow zero-copy slices directly from a `GGUF` archive (`model.expert_store == None`).
    ZeroCopyGgufMapped,
    /// Routed experts reside in heap-owned host matrices (unit fixtures or materialized checkpoints).
    HeapOwned,
}

impl RoutedExpertBacking {
    pub(super) fn from_model(model: &Model) -> Self {
        if model.expert_store.is_some() {
            Self::SafetensorsStore
        } else if model_has_zero_copy_mapped_routed_experts(model) {
            Self::ZeroCopyGgufMapped
        } else {
            Self::HeapOwned
        }
    }
}

/// Source of host available-memory readings for post-trunk slot sizing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemoryProbeMode {
    /// Live host `/proc/meminfo` / Mach VM probe (no test override).
    LiveOs,
    /// Deterministic test override via `set_simulated_mem_available`.
    SimulatedOverride,
}

/// Pure predicate deciding whether `allocate_device_slot_pool` must apply post-trunk live memory
/// sizing for a zero-copy `GGUF` MoE checkpoint whose `post_preload` caller skipped live sizing.
///
/// Returns `true` strictly when:
/// - `backing == RoutedExpertBacking::ZeroCopyGgufMapped` (so `SafeTensors` and heap-owned models
///   are never double-capped),
/// - `probe_mode == MemoryProbeMode::LiveOs` (because `post_preload` already ran live sizing under
///   simulated memory),
/// - and either auto-sizing is active (`SlotSizingPolicy::DefaultAuto | DynamicAuto`) or a partial
///   slot pool (`requested_slots < total_experts`) was requested.
#[must_use]
pub(super) const fn should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
    backing: RoutedExpertBacking,
    probe_mode: MemoryProbeMode,
    slot_sizing: flm_stream::SlotSizingPolicy,
    requested_slots: usize,
    total_experts: usize,
) -> bool {
    let auto_sizing = matches!(
        slot_sizing,
        flm_stream::SlotSizingPolicy::DefaultAuto | flm_stream::SlotSizingPolicy::DynamicAuto
    );
    matches!(backing, RoutedExpertBacking::ZeroCopyGgufMapped)
        && matches!(probe_mode, MemoryProbeMode::LiveOs)
        && total_experts > 0
        && (auto_sizing || requested_slots < total_experts)
}

/// Reconciles `stream_options.slots` against live post-trunk host/GPU memory and Android/iOS
/// two-tier LMK headroom for zero-copy `GGUF`-mapped MoE models (`Mxfp4Tile::MappedGguf` /
/// `KquantWords::Mapped`) when `model.expert_store` is `None`.
pub(super) fn reconcile_zero_copy_gguf_live_slot_cap(
    model: &Model,
    stream_options: &mut StreamOptions,
    slot_bytes: usize,
    total_experts: usize,
) {
    let backing = RoutedExpertBacking::from_model(model);
    let probe_mode = if flm_stream::simulated_mem_available().is_some() {
        MemoryProbeMode::SimulatedOverride
    } else {
        MemoryProbeMode::LiveOs
    };
    if !should_apply_zero_copy_gguf_live_cap_in_pool_alloc(
        backing,
        probe_mode,
        stream_options.slot_sizing,
        stream_options.slots,
        total_experts,
    ) {
        return;
    }

    let requested_slots = stream_options.slots;
    let decision = stream_options.slot_sizing_decision();
    let shard_spec = shard_scoped_model_spec(model);
    let io_threads = stream_options.io_threads.max(1);
    let mem_cfg = model.model_dir().map_or_else(
        flm_config::MemoryConfig::default,
        crate::stream_init::load_memory_config_from_dir,
    );
    let is_configured = mem_cfg.expert_cache_max_bytes.is_some()
        || mem_cfg.expert_cache_fraction.is_some()
        || mem_cfg.max_total_bytes.is_some();
    let shard_floor = flm_common::policy::compute_feasibility_floor(
        &shard_spec,
        &flm_common::policy::SessionShape::default(),
        io_threads,
    );
    let state_floor = shard_floor
        .recurrent_state_bytes
        .saturating_add(shard_floor.activation_arena_bytes)
        .saturating_add(shard_floor.io_staging_bytes);

    let live_slots = compute_live_post_trunk_slot_cap_inner(
        model,
        &shard_spec,
        &LivePostTrunkCapInputs {
            slot_bytes,
            total_experts,
            candidate_slots: requested_slots,
            state_floor_bytes: state_floor,
            kv_precision: flm_common::policy::KvPrecision::Bf16,
            auto_sizing: stream_options.is_auto_sizing_enabled(),
            is_configured_budget: is_configured,
        },
    );
    stream_options.slots = live_slots;

    if decision == SlotSizingDecision::HonourRequested {
        if is_significant_slot_shortfall(requested_slots, live_slots, total_experts) {
            tracing::warn!(
                requested_slots,
                realised_slots = live_slots,
                total_experts,
                slot_bytes,
                "Zero-copy GGUF expert slot pool capped below requested count by post-trunk live memory"
            );
        } else if live_slots < requested_slots.min(total_experts) {
            tracing::info!(
                requested_slots,
                realised_slots = live_slots,
                total_experts,
                slot_bytes,
                "Zero-copy GGUF expert slot pool adjusted within 5% post-trunk live memory drift"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use flm_common::{ExpertId, LayerIdx};
    use flm_model::{
        ModelConfig,
        model::{MlpModule, Model},
        modules::linear::{MappedGgufMxfp4Mat, Mxfp4Tile, QuantLinear, RepackedTiles},
    };
    use flm_safetensors::{GgufMappedStore, GgufTensorType, GgufWriter};

    use super::advise_zero_copy_mapped_routed_experts_where;

    const TEST_ROWS: usize = 128;
    const TEST_COLS: usize = 512;
    const GROUP_SIZE: usize = 32;
    const BLOCK_BYTES: usize = 17;
    const PROJ_BYTES: usize = TEST_ROWS * TEST_COLS.div_euclid(GROUP_SIZE) * BLOCK_BYTES;

    #[test]
    fn advise_zero_copy_mapped_routed_experts_where_evicts_only_selected_experts() {
        let tiny = flm_testkit::TinyModelSpec {
            num_layers: 2,
            num_experts: 2,
            hidden_size: 64,
            intermediate_size: 64,
            group_size: 64,
            vocab_size: 128,
        };
        let cfg = ModelConfig::from_json_str(&tiny.config_json_string()).expect("parse config");
        let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
        let mut model = Model::zeros(dev, &cfg);

        let tmp = tempfile::tempdir().expect("create tempdir");
        let gguf_path = tmp.path().join("selective_mxfp4.gguf");
        let mut writer = GgufWriter::new();
        writer.add_string("general.architecture", "gpt-oss");
        for name in [
            "blk.1.ffn_up_exps.weight",
            "blk.1.ffn_gate_exps.weight",
            "blk.1.ffn_down_exps.weight",
        ] {
            writer.add_tensor(
                name,
                vec![TEST_COLS as u64, TEST_ROWS as u64, 2],
                GgufTensorType::Mxfp4,
                vec![0x3C_u8; PROJ_BYTES * 2],
            );
        }
        writer
            .write_to_file(&gguf_path)
            .expect("write synthetic 2-expert MXFP4 GGUF");
        let store = Arc::new(GgufMappedStore::open(&gguf_path).expect("open mapped GGUF"));

        let make_mapped = |tensor_name: &str, exp_idx: usize| {
            let start = exp_idx * PROJ_BYTES;
            let mat = MappedGgufMxfp4Mat::try_new(
                &store,
                tensor_name,
                start..start + PROJ_BYTES,
                (TEST_ROWS, TEST_COLS),
            )
            .expect("valid MappedGgufMxfp4Mat slice");
            QuantLinear::from_repacked_tiles(RepackedTiles::Mxfp4(Mxfp4Tile::MappedGguf(mat)))
        };

        let moe_layer = model.layers.get_mut(1).expect("layer 1 exists");
        let MlpModule::Moe(moe) = &mut moe_layer.mlp else {
            panic!("layer 1 must be MoE");
        };
        for (idx, expert) in moe.experts.iter_mut().enumerate().take(2) {
            expert.expert_id = idx;
            expert.up_proj = make_mapped("blk.1.ffn_up_exps.weight", idx);
            expert.gate_proj = make_mapped("blk.1.ffn_gate_exps.weight", idx);
            expert.down_proj = make_mapped("blk.1.ffn_down_exps.weight", idx);
        }

        flm_safetensors::advise::reset_advise_syscall_count();
        let advised_exp0 = advise_zero_copy_mapped_routed_experts_where(&model, |lid, eid| {
            lid == LayerIdx::new(1) && eid == ExpertId::new(0)
        });
        let syscalls_exp0 = flm_safetensors::advise::advise_syscall_count();
        assert_eq!(
            advised_exp0, 3,
            "only expert 0's 3 projections must be advised"
        );
        assert_eq!(
            syscalls_exp0, 3,
            "selective eviction must issue exactly 3 OS madvise calls (not 6 for unplaced expert 1)"
        );

        flm_safetensors::advise::reset_advise_syscall_count();
        let advised_none = advise_zero_copy_mapped_routed_experts_where(&model, |_, _| false);
        assert_eq!(advised_none, 0);
        assert_eq!(flm_safetensors::advise::advise_syscall_count(), 0);
    }
}
