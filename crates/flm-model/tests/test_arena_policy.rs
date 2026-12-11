// verification-level: V5
//! Integration tests for `L74.G.1`: Closed `ArenaPolicy` Split (`crates/flm-model/src/arena.rs`, `docs/design/training_and_quant.md` §4.4 & §5.4).
#![cfg(test)]

use flm_common::{
    Admission, ArchiveHeaderSummary, ComputeProfile, DEFAULT_JOB_HEADROOM_BYTES, DeviceLimits,
    DeviceProfile, FinetuneJobParams, GIB, JobSpec, MemoryArchitecture, MemoryPressure,
    MemoryProfile, StorageProfile, ThermalProfile, ThermalState, plan_and_admit_job,
};
use flm_model::{
    ActivationArenaCpu, ActivationArenaLayout, ArenaPolicy, ArenaRegion, ERR_ARENA_TOO_LARGE,
    ERR_TRAINING_ARENA_CAP_EXCEEDED, MAX_ARENA_BYTES_BUDGET, TrainingRetainedArena,
};

fn make_desktop_device() -> DeviceProfile {
    let available_budget_bytes = 16 * GIB;
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: 32 * GIB,
            available_budget_bytes,
            device_local_budget_bytes: 0,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits {
            max_storage_buffer_range: 4 * GIB,
            ..DeviceLimits::default()
        },
        thermal: ThermalProfile {
            state: ThermalState::Nominal,
            ..ThermalProfile::default()
        },
    }
}

#[test]
fn test_decode_aliased_enforces_one_mib_ceiling_under_regression_guard() {
    // Hard regression guard: MAX_ARENA_BYTES_BUDGET must never be raised above 1 MiB.
    assert_eq!(
        MAX_ARENA_BYTES_BUDGET,
        1024 * 1024,
        "Decode activation arena ceiling must remain strictly 1 MiB (1,048,576 bytes)"
    );

    // Default 8B single-token decode layout fits within 1 MiB (~869 KiB).
    let valid_decode_layout = ActivationArenaLayout::default_8b();
    assert!(valid_decode_layout.is_under_1_mib());
    assert!(
        ArenaPolicy::DecodeAliased
            .validate(Some(&valid_decode_layout))
            .is_ok()
    );

    // An oversized layout (e.g., vocabulary or sequence-scaled hidden buffers exceeding 1 MiB)
    // MUST be refused by DecodeAliased with ERR_ARENA_TOO_LARGE.
    let oversized_layout = ActivationArenaLayout::from_dims(4096, 300_000, 16_384, 128, 8, 2048);
    assert!(!oversized_layout.is_under_1_mib());
    assert_eq!(oversized_layout.validate(), Err(ERR_ARENA_TOO_LARGE));
    assert_eq!(
        ArenaPolicy::DecodeAliased.validate(Some(&oversized_layout)),
        Err(ERR_ARENA_TOO_LARGE)
    );
}

#[test]
fn test_training_retained_matches_resource_plan_and_preserves_per_layer_saved_tensors() {
    // TinyModelSpec geometry (2 layers, hidden_size = 64, vocab_size = 256)
    let num_layers = 2usize;
    let hidden_size = 64usize;
    let vocab_size = 256usize;
    let seq_len = 32usize;
    let micro_batch_size = 2usize;

    let header = ArchiveHeaderSummary {
        header_bytes: 2048,
        total_tensor_bytes: 65_536,
        non_expert_tensor_bytes: 16_384,
        expert_tensor_bytes: 49_152,
        largest_tensor_bytes: 16_384,
        largest_row_block_bytes: 4096,
        tensor_count: 16,
        inferred_num_layers: num_layers,
        inferred_hidden_size: hidden_size,
        inferred_vocab_size: vocab_size,
    };

    let finetune_job = JobSpec::Finetune(FinetuneJobParams {
        rank: 8,
        adapted_projections_per_layer: 4,
        max_seq_len: seq_len,
        micro_batch_size,
        loss_chunk_tokens: 16,
        is_background_service: false,
    });

    let device = make_desktop_device();
    let admission = plan_and_admit_job(
        &header,
        None,
        false,
        &finetune_job,
        &device,
        4 * GIB,
        DEFAULT_JOB_HEADROOM_BYTES,
    );
    let Admission::Admitted(resource_plan) = admission else {
        panic!("Expected Finetune job on TinyModelSpec to be admitted: {admission:?}");
    };

    let policy = ArenaPolicy::from_resource_plan(
        &resource_plan,
        num_layers,
        seq_len,
        micro_batch_size,
        hidden_size,
    );
    assert!(policy.is_training_retained());
    assert!(!policy.is_decode_aliased());

    // Exact closed-form byte agreement between ArenaPolicy::TrainingRetained and ResourcePlan
    assert_eq!(
        policy.required_bytes(None),
        resource_plan.breakdown.activation_working_set_bytes,
        "TrainingRetained required_bytes must equal ResourcePlan activation_working_set_bytes"
    );

    let mut training_arena =
        TrainingRetainedArena::allocate(policy).expect("allocate TrainingRetainedArena");
    assert_eq!(
        training_arena.total_bytes(),
        resource_plan.breakdown.activation_working_set_bytes
    );

    // Also verify a multi-megabyte TrainingRetained configuration (> 1 MiB MAX_ARENA_BYTES_BUDGET)
    // is admitted when backed by ResourcePlan, proving training forward is NOT bound by 1 MiB.
    let large_policy = ArenaPolicy::TrainingRetained {
        num_layers: 8,
        seq_len: 128,
        micro_batch_size: 1,
        hidden_size: 512,
        retained_bytes_cap: 16 * 1024 * 1024,
    };
    assert!(large_policy.required_bytes(None) > (MAX_ARENA_BYTES_BUDGET as u64));
    assert!(large_policy.validate(None).is_ok());

    // Verify that if retained_bytes_cap is undersized, TrainingRetainedArena refuses pre-allocation.
    let undersized_policy = ArenaPolicy::TrainingRetained {
        num_layers,
        seq_len,
        micro_batch_size,
        hidden_size,
        retained_bytes_cap: policy.required_bytes(None) - 1,
    };
    assert_eq!(
        TrainingRetainedArena::allocate(undersized_policy).unwrap_err(),
        ERR_TRAINING_ARENA_CAP_EXCEEDED
    );

    // Contrast DecodeAliased (overwrites intra-layer buffers across layers) vs TrainingRetained (retains every layer).
    let decode_layout = ActivationArenaLayout::from_dims(hidden_size, vocab_size, 128, 128, 8, 128);
    let mut decode_arena = ActivationArenaCpu::new(decode_layout);

    // Simulate Layer 0 and Layer 1 writing to NormHidden in DecodeAliased: Layer 1 overwrites Layer 0.
    decode_arena
        .region_f32_mut(ArenaRegion::NormHidden)
        .fill(10.0_f32);
    assert_eq!(
        decode_arena.region_f32(ArenaRegion::NormHidden)[0].to_bits(),
        10.0_f32.to_bits()
    );
    decode_arena
        .region_f32_mut(ArenaRegion::NormHidden)
        .fill(20.0_f32);
    assert_eq!(
        decode_arena.region_f32(ArenaRegion::NormHidden)[0].to_bits(),
        20.0_f32.to_bits(),
        "DecodeAliased intentionally aliases NormHidden across layers"
    );

    // Simulate a full forward pass across all layers in TrainingRetainedArena:
    // Layer 0 and Layer 1 write distinct SavedTensors boundary values, plus final_hidden_states and recompute_scratch.
    let elems = training_arena.elems_per_slice();
    for layer_idx in 0..num_layers {
        let slice = training_arena
            .layer_saved_hidden_mut(layer_idx)
            .expect("layer boundary exists");
        for (pos, slot) in slice.iter_mut().enumerate() {
            let layer_base = f32::from(u16::try_from((layer_idx + 1) * 1000).expect("fits u16"));
            let pos_offset = f32::from(u16::try_from(pos % 251).expect("fits u16"));
            *slot = layer_base + pos_offset;
        }
    }
    training_arena.final_hidden_states_mut().fill(999.0_f32);
    training_arena.recompute_scratch_mut().fill(-42.0_f32);

    // Verify every layer's retained segment survived the full forward and scratch writes without any aliasing!
    assert_eq!(training_arena.elems_per_slice(), elems);
    for layer_idx in 0..num_layers {
        let slice = training_arena
            .layer_saved_hidden(layer_idx)
            .expect("layer boundary exists");
        let layer_base = f32::from(u16::try_from((layer_idx + 1) * 1000).expect("fits u16"));
        for (pos, &val) in slice.iter().enumerate() {
            let pos_offset = f32::from(u16::try_from(pos % 251).expect("fits u16"));
            assert!(
                (val - (layer_base + pos_offset)).abs() < f32::EPSILON,
                "Layer {layer_idx} retained tensor was corrupted at index {pos}"
            );
        }
    }
    assert!(
        training_arena
            .final_hidden_states()
            .iter()
            .all(|&v| (v - 999.0).abs() < f32::EPSILON)
    );
}
