// verification-level: V5
//! Verification of safetensors page-alignment audits, persistent mapping of
//! `UnifiedDeviceLocal` slots, and live timed host I/O micro-benchmark probes.
#![cfg(not(target_arch = "wasm32"))]
#![cfg(test)]

use flm_stream::{
    MIN_PAGE_ALIGNMENT_ARM64, MIN_PAGE_ALIGNMENT_X86_64, VulkanSlotPool, audit_offset_alignment,
    run_host_io_microbenchmark,
};
use gpu_compute::vulkan::{Context, MemoryPolicy};

const NUM_TEST_SLOTS: usize = 4;
const TEST_SLOT_BYTES: usize = 65_536;
const TEST_PROBE_BYTES: usize = 262_144;
const SYNTHETIC_HEADER_JSON_LEN: usize = 104_729;
const SAFETENSORS_HEADER_PREFIX_BYTES: usize = 8;

#[test]
fn test_host_io_microbenchmark_alignment_and_failure_invariants()
-> Result<(), Box<dyn std::error::Error>> {
    let bench_4k = run_host_io_microbenchmark(TEST_PROBE_BYTES, MIN_PAGE_ALIGNMENT_X86_64)?;
    assert_eq!(bench_4k.verified_bytes, TEST_PROBE_BYTES);
    assert_eq!(bench_4k.verified_alignment_bytes, MIN_PAGE_ALIGNMENT_X86_64);
    assert_eq!(bench_4k.aligned_addr_rem, 0);
    assert_ne!(bench_4k.unaligned_addr_rem, 0);

    let bench_16k = run_host_io_microbenchmark(TEST_PROBE_BYTES, MIN_PAGE_ALIGNMENT_ARM64)?;
    assert_eq!(bench_16k.verified_bytes, TEST_PROBE_BYTES);
    assert_eq!(bench_16k.verified_alignment_bytes, MIN_PAGE_ALIGNMENT_ARM64);
    assert_eq!(bench_16k.aligned_addr_rem, 0);
    assert_ne!(bench_16k.unaligned_addr_rem, 0);

    assert!(
        run_host_io_microbenchmark(0, MIN_PAGE_ALIGNMENT_X86_64).is_err(),
        "Zero-byte probe must fail validation"
    );
    assert!(
        run_host_io_microbenchmark(TEST_PROBE_BYTES, 0).is_err(),
        "Zero alignment must fail validation"
    );
    assert!(
        run_host_io_microbenchmark(TEST_PROBE_BYTES, 3000).is_err(),
        "Non-power-of-two alignment (3000) must fail validation"
    );

    Ok(())
}

#[test]
fn test_safetensors_alignment_audit_demonstrates_unaligned_vs_aligned_packing() {
    let payload_base = SAFETENSORS_HEADER_PREFIX_BYTES + SYNTHETIC_HEADER_JSON_LEN;
    let tensor_sizes = [
        393_216usize,
        24_576,
        24_576,
        393_216,
        24_576,
        24_576,
        393_216,
        24_576,
        24_576,
    ];

    let mut current_offset = payload_base;
    let mut offsets = Vec::new();
    for _expert_idx in 0..8 {
        for &sz in &tensor_sizes {
            offsets.push(current_offset);
            current_offset += sz;
        }
    }

    let audit_arm64 = audit_offset_alignment(&offsets, MIN_PAGE_ALIGNMENT_ARM64);
    let audit_x86 = audit_offset_alignment(&offsets, MIN_PAGE_ALIGNMENT_X86_64);

    assert!(
        !audit_arm64.all_aligned(),
        "Unpadded safetensors tensors must fail 16KB page alignment"
    );
    assert!(
        !audit_x86.all_aligned(),
        "Unpadded safetensors tensors must fail 4KB page alignment"
    );
    assert_eq!(audit_arm64.aligned_tensors, 0);
    assert_eq!(audit_x86.aligned_tensors, 0);

    let aligned_offsets: Vec<usize> = (1..=8).map(|i| i * MIN_PAGE_ALIGNMENT_ARM64).collect();
    let audit_aligned = audit_offset_alignment(&aligned_offsets, MIN_PAGE_ALIGNMENT_ARM64);
    assert!(
        audit_aligned.all_aligned(),
        "16KB-aligned offsets must pass alignment audit"
    );
    assert_eq!(audit_aligned.unaligned_tensors, 0);

    let mut perturbed = aligned_offsets;
    perturbed[3] += 1;
    let audit_perturbed = audit_offset_alignment(&perturbed, MIN_PAGE_ALIGNMENT_ARM64);
    assert!(
        !audit_perturbed.all_aligned(),
        "Perturbing a single tensor offset by 1 byte must fail alignment audit"
    );
    assert_eq!(audit_perturbed.unaligned_tensors, 1);
}

#[test]
fn test_unified_device_local_persistent_mapping_and_direct_io_safety()
-> Result<(), Box<dyn std::error::Error>> {
    let (slot_pool, expect_host_mapped) = match Context::new() {
        Ok(ctx) => {
            let unified = matches!(
                ctx.caps().upload_strategy,
                gpu_compute::UploadStrategy::DirectUnified
            ) && ctx.caps().kind_hint != gpu_compute::DeviceKindHint::DiscreteGpu;
            let pool = VulkanSlotPool::new_with_slot_size(
                &ctx,
                NUM_TEST_SLOTS,
                TEST_SLOT_BYTES,
                MemoryPolicy::UnifiedDeviceLocal,
            )?;
            (pool, unified)
        }
        Err(err) => {
            tracing::info!("No Vulkan ICD available ({err}); verifying host-mapped VulkanSlotPool");
            (
                VulkanSlotPool::new_host(NUM_TEST_SLOTS, TEST_SLOT_BYTES)?,
                true,
            )
        }
    };

    if expect_host_mapped {
        assert!(
            slot_pool.is_mapped(),
            "UnifiedDeviceLocal slot pool on UMA/ReBAR must be persistently host-mapped"
        );
    } else {
        assert!(
            slot_pool.is_mapped() || slot_pool.supports_upload_timeline_gate(),
            "Discrete DEVICE_LOCAL slot pool must either be mapped (full ReBAR) or support staged UploadTimelineGate"
        );
    }
    assert_eq!(
        slot_pool.memory_priority(),
        gpu_compute::device::MemoryPriority::Low,
        "Streaming VulkanSlotPool must carry MemoryPriority::Low"
    );
    assert_eq!(slot_pool.num_slots(), NUM_TEST_SLOTS);
    assert_eq!(slot_pool.total_slots(), NUM_TEST_SLOTS + 1);
    assert!(
        slot_pool.is_overflow_zeroed()?,
        "Overflow slot must be genuinely all zeros (Trap T8)"
    );

    let test_data = vec![0x42u8; TEST_SLOT_BYTES];
    let slot_0 = flm_stream::SlotId(0);
    slot_pool.write_slot(slot_0, &test_data)?;

    let mut readback = vec![0u8; TEST_SLOT_BYTES];
    slot_pool.read_slot(slot_0, &mut readback)?;
    assert_eq!(readback, test_data);

    let zero_data = vec![0u8; TEST_SLOT_BYTES];
    slot_pool.write_slot(slot_0, &zero_data)?;
    slot_pool.read_slot(slot_0, &mut readback)?;
    assert_eq!(readback, zero_data);

    Ok(())
}
