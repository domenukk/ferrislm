// verification-level: V5
//! Round-2 Gate R regression tests for `gpu-compute`:
//! 1. `CommandList::barrier_sub_buffer_ranges` global `VkMemoryBarrier` visibility across
//!    transitive RAW chains (`dispatch_0(writes A) -> dispatch_1(writes B) -> dispatch_2(reads B, writes C) -> dispatch_3(reads A, writes D)`)
//!    and preservation of `dirty_transfer_since_barrier`.
//! 2. `Heap::host_ptr` (`offset == capacity`) and `TypedBuffer::host_ptr` sub-slice out-of-bounds
//!    returning `None`.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#![forbid(unsafe_code)]

use std::sync::Arc;

use gpu_compute::{
    CommandStream, ComputeDevice, DeviceBuffer, DeviceError, Dispatch, KernelId, KernelSpec,
    TypedBuffer, conformance,
    stream::BarrierScheduleMode,
    vulkan::{
        Binding as VulkanBinding, Buffer as VulkanBuffer, CommandList, Context, MemoryPolicy,
        Stage as VulkanStage,
    },
};

const AFFINE_WGSL: &str = include_str!("shaders/test_l142_hazard_tracker_affine.tmpl.wgsl");
const SLICE_WORDS_U32: u32 = 64;
const SLICE_WORDS: usize = SLICE_WORDS_U32 as usize;
const GRID_ONE_WG: Dispatch = Dispatch::x(1);
const HEAP_CAPACITY_BYTES: u64 = 256;
const SUB_BUFFER_BARRIER_BYTES: u64 = 64;

#[test]
fn test_gate_r_hazard_tracked_stream_emits_global_memory_barrier_covering_transitive_raw()
-> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let vk_ctx = Context::new().map_err(|err| DeviceError::Backend {
        message: format!("Vulkan context required: {err}"),
    })?;
    let device: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);

    let k0 = device.compile(&KernelSpec::new(
        KernelId::new("dispatch_0_write_a"),
        AFFINE_WGSL,
    ))?;
    let k1 = device.compile(&KernelSpec::new(
        KernelId::new("dispatch_1_write_b"),
        AFFINE_WGSL,
    ))?;
    let k2 = device.compile(&KernelSpec::new(
        KernelId::new("dispatch_2_read_b_write_c"),
        AFFINE_WGSL,
    ))?;
    let k3 = device.compile(&KernelSpec::new(
        KernelId::new("dispatch_3_read_a_write_d"),
        AFFINE_WGSL,
    ))?;

    let seed_data: Vec<u32> = (0_u32..SLICE_WORDS_U32).map(|i| i + 1).collect();
    let zeroes = vec![0_u32; SLICE_WORDS];
    let buf_seed = TypedBuffer::<u32>::storage_from(device.as_ref(), &seed_data)?;
    let buf_a = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes)?;
    let buf_b = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes)?;
    let buf_c = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes)?;
    let buf_d = TypedBuffer::<u32>::storage_from(device.as_ref(), &zeroes)?;

    let raw_a = buf_a
        .device_buffer()
        .as_any()
        .downcast_ref::<VulkanBuffer<u8>>()
        .ok_or_else(|| DeviceError::Backend {
            message: "expected VulkanBuffer<u8> backing buf_a".to_owned(),
        })?
        .raw_buffer();

    let mut stream = CommandStream::recording_with_mode(
        Arc::clone(&device),
        BarrierScheduleMode::HazardTracked,
    )?;

    // dispatch_0(writes A) -> dispatch_1(writes B) -> dispatch_2(reads B, writes C) -> dispatch_3(reads A, writes D)
    stream.dispatch_pushed(
        k0.as_ref(),
        GRID_ONE_WG,
        &[&buf_seed, &buf_a],
        &[2_u32, 1_u32],
    )?;
    stream.dispatch_pushed(
        k1.as_ref(),
        GRID_ONE_WG,
        &[&buf_seed, &buf_b],
        &[3_u32, 2_u32],
    )?;
    stream.dispatch_pushed(k2.as_ref(), GRID_ONE_WG, &[&buf_b, &buf_c], &[4_u32, 3_u32])?;
    stream.dispatch_pushed(k3.as_ref(), GRID_ONE_WG, &[&buf_a, &buf_d], &[5_u32, 4_u32])?;

    {
        let cmd_list = stream
            .recorder_any_mut()?
            .downcast_mut::<CommandList>()
            .ok_or_else(|| DeviceError::Backend {
                message: "expected Vulkan CommandList recorder".to_owned(),
            })?;
        let sub_barriers = cmd_list.recorded_sub_buffer_barriers();
        assert_eq!(
            sub_barriers.len(),
            1,
            "sub-buffer barrier telemetry must stay intact for B hazard"
        );
        let global_barriers = cmd_list.recorded_global_memory_barriers();
        let sub_covers_a = sub_barriers.iter().any(|&(buf, _, _)| buf == raw_a);
        assert!(
            global_barriers >= 1 || sub_covers_a,
            "SYNC-HAZARD-READ-AFTER-WRITE: dispatch_0(writes A) -> dispatch_3(reads A) had 0 global memory barriers and 0 sub-buffer barriers covering A (sub_barriers={sub_barriers:?})"
        );
    }

    stream.submit_and_wait()?;

    let out_c = buf_c.read()?;
    let out_d = buf_d.read()?;
    for (idx, &seed) in seed_data.iter().enumerate() {
        let expected_a = seed * 2 + 1;
        let expected_b = seed * 3 + 2;
        let expected_c = expected_b * 4 + 3;
        let expected_d = expected_a * 5 + 4;
        assert_eq!(out_c.get(idx).copied(), Some(expected_c));
        assert_eq!(out_d.get(idx).copied(), Some(expected_d));
    }
    Ok(())
}

#[test]
fn test_gate_r_barrier_sub_buffer_ranges_clears_dirty_transfer_since_barrier()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let src = ctx.storage_from(&[11_u32; 16])?;
    let dst = ctx.storage_from(&[0_u32; 16])?;
    let unrelated = ctx.storage_from(&[3_u32; 16])?;

    let mut cmd = ctx.command_list()?;
    assert!(!cmd.has_pending_transfer_barrier());

    cmd.copy(&src, &dst)?;
    assert!(
        cmd.has_pending_transfer_barrier(),
        "copy must mark dirty_transfer_since_barrier"
    );

    // `barrier_sub_buffer_ranges` emits a global `COMPUTE | TRANSFER -> COMPUTE` `VkMemoryBarrier`,
    // which flushes pending transfer writes to compute, so it must clear
    // `dirty_transfer_since_barrier` to avoid stalling subsequent barriers on stale transfer flags.
    cmd.barrier_sub_buffer_range(unrelated.raw_buffer(), 0, SUB_BUFFER_BARRIER_BYTES)?;
    assert!(
        !cmd.has_pending_transfer_barrier(),
        "global barrier inside barrier_sub_buffer_ranges clears dirty_transfer_since_barrier"
    );

    // A subsequent copy re-marks the flag, and an explicit Transfer -> Compute barrier clears it.
    cmd.copy(&src, &dst)?;
    assert!(cmd.has_pending_transfer_barrier());
    cmd.barrier(VulkanStage::Transfer, VulkanStage::Compute)?;
    assert!(
        !cmd.has_pending_transfer_barrier(),
        "explicit Transfer -> Compute barrier must clear dirty_transfer_since_barrier"
    );

    cmd.submit()?.wait()?;
    assert_eq!(dst.read()?, vec![11_u32; 16]);
    Ok(())
}

#[test]
fn test_gate_r_heap_and_typed_buffer_host_ptr_reject_capacity_and_subslice_oob()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let heap = ctx.heap(MemoryPolicy::Upload, HEAP_CAPACITY_BYTES)?;
    let cap_u64 = HEAP_CAPACITY_BYTES;

    assert!(
        DeviceBuffer::host_ptr(&heap, 0).is_some(),
        "offset 0 within Upload heap must return Some"
    );
    assert!(
        DeviceBuffer::host_ptr(&heap, cap_u64 - 1).is_some(),
        "last valid byte capacity - 1 must return Some"
    );
    assert!(
        DeviceBuffer::host_ptr(&heap, cap_u64).is_none(),
        "Heap::host_ptr(capacity) must return None, not a one-past-the-end pointer"
    );
    assert!(
        DeviceBuffer::host_ptr(&heap, cap_u64 + 4).is_none(),
        "Heap::host_ptr(> capacity) must return None"
    );

    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let parent = TypedBuffer::<u32>::storage_from(device.as_ref(), &[9_u32; 16])?;
    let sub = parent.sub_view(2..6)?;
    assert_eq!(sub.size_bytes(), 16);

    assert!(
        sub.host_ptr(0).is_some(),
        "sub-slice offset 0 must return Some on mapped Lavapipe buffer"
    );
    assert!(
        sub.host_ptr(15).is_some(),
        "sub-slice offset size_bytes - 1 must return Some"
    );
    assert!(
        sub.host_ptr(16).is_none(),
        "TypedBuffer::host_ptr(size_bytes) on sub-slice must return None"
    );
    assert!(
        sub.host_ptr(20).is_none(),
        "TypedBuffer::host_ptr(> size_bytes) on sub-slice must return None even when inside parent buffer"
    );

    let empty = parent.sub_view(4..4)?;
    assert_eq!(empty.size_bytes(), 0);
    assert!(
        empty.host_ptr(0).is_none(),
        "zero-sized TypedBuffer slice must return None at offset 0"
    );

    Ok(())
}
