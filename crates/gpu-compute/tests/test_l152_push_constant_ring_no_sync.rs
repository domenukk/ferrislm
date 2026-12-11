// verification-level: V5
//! Live Vulkan `CommandList` and `CommandStream` inline push-constant zero-sync execution tests
//! (`Track L152.B.2`, `L180.C`).
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::sync::Arc;

use gpu_compute::{
    CommandStream, ComputeDevice, DeviceError, Dispatch, TypedBuffer,
    stream::BarrierScheduleMode,
    vulkan::{Context, command::ConstantRecordingMetrics},
};

const WRITE_PARAM_WGSL: &str = include_str!("shaders/write_param.tmpl.wgsl");
const PUSH_CONSTANT_BYTES: usize = 16;
const DISPATCH_SLOT_COUNT: u32 = 128;
/// 64 u32 elements = 256 bytes, satisfying maximum Vulkan `minStorageBufferOffsetAlignment`.
const SLICE_STRIDE_U32: usize = 64;
const VALUE_MULTIPLIER: u32 = 17;
const VALUE_BIAS: u32 = 1_000;
const SECOND_PASS_BIAS: u32 = 9_000;
const REQUIRE_GPU_ENV: &str = "FLM_REQUIRE_GPU";

fn vulkan_context_or_skip() -> Option<Context> {
    match Context::new() {
        Ok(ctx) => Some(ctx),
        Err(err) => {
            assert!(
                std::env::var_os(REQUIRE_GPU_ENV).is_none(),
                "FLM_REQUIRE_GPU set but Vulkan Context::new failed: {err}"
            );
            tracing::warn!(error = %err, "Vulkan unavailable; skipping live push-constant test");
            None
        }
    }
}

fn encode_write_param(slot_idx: u32, value: u32) -> [u8; PUSH_CONSTANT_BYTES] {
    let mut bytes = [0_u8; PUSH_CONSTANT_BYTES];
    bytes[0..4].copy_from_slice(&slot_idx.to_le_bytes());
    bytes[4..8].copy_from_slice(&value.to_le_bytes());
    bytes
}

#[test]
fn test_vulkan_command_list_128_push_constant_dispatches_zero_barriers_single_submit() {
    let Some(ctx) = vulkan_context_or_skip() else {
        return;
    };
    let kernel = ctx
        .kernel(WRITE_PARAM_WGSL)
        .expect("compile write_param kernel");
    let zero_init = vec![0_u32; DISPATCH_SLOT_COUNT as usize];
    let out_buf = ctx
        .storage_from(&zero_init)
        .expect("allocate output storage buffer");
    let mut cmd = ctx.command_list().expect("create Vulkan CommandList");
    cmd.enable_tracing(true);

    for slot in 0..DISPATCH_SLOT_COUNT {
        let expected_val = slot * VALUE_MULTIPLIER + VALUE_BIAS;
        let push_bytes = encode_write_param(slot, expected_val);
        cmd.dispatch_with(&kernel, Dispatch::x(1), &[&out_buf], &push_bytes)
            .expect("record inline push-constant dispatch");
    }

    assert_eq!(cmd.recorded_dispatches(), DISPATCH_SLOT_COUNT as usize);
    assert_eq!(
        cmd.recorded_global_memory_barriers(),
        0,
        "independent slot push-constant dispatches must emit zero global memory barriers"
    );
    assert_eq!(
        cmd.recorded_sub_buffer_barriers().len(),
        0,
        "independent slot push-constant dispatches must emit zero sub-buffer barriers"
    );
    assert_eq!(
        cmd.constant_recording_metrics(),
        ConstantRecordingMetrics {
            constant_dispatches: DISPATCH_SLOT_COUNT as usize,
            inline_constant_bytes: (DISPATCH_SLOT_COUNT as usize) * PUSH_CONSTANT_BYTES,
        },
        "every push-constant payload must stream directly through vkCmdPushConstants"
    );
    assert!(
        !cmd.is_submitted(),
        "recording 128 push-constant dispatches must not implicitly submit or wait"
    );

    cmd.submit()
        .expect("submit single batched CommandList")
        .wait()
        .expect("wait single batched CommandList");

    let actual = out_buf.read().expect("read back output buffer");
    let expected: Vec<u32> = (0..DISPATCH_SLOT_COUNT)
        .map(|slot| slot * VALUE_MULTIPLIER + VALUE_BIAS)
        .collect();
    assert_eq!(actual, expected);

    // Reset and re-record with updated push constants to verify zero stale state across reuse.
    cmd.begin().expect("reset CommandList for second pass");
    assert_eq!(
        cmd.constant_recording_metrics(),
        ConstantRecordingMetrics::default(),
        "begin() must reset constant recording metrics"
    );
    assert_eq!(cmd.recorded_global_memory_barriers(), 0);

    for slot in 0..DISPATCH_SLOT_COUNT {
        let expected_val = slot + SECOND_PASS_BIAS;
        let push_bytes = encode_write_param(slot, expected_val);
        cmd.dispatch_with(&kernel, Dispatch::x(1), &[&out_buf], &push_bytes)
            .expect("record second-pass inline push-constant dispatch");
    }
    assert_eq!(cmd.recorded_global_memory_barriers(), 0);
    cmd.submit()
        .expect("submit second-pass CommandList")
        .wait()
        .expect("wait second-pass CommandList");

    let actual_second = out_buf.read().expect("read second-pass output buffer");
    let expected_second: Vec<u32> = (0..DISPATCH_SLOT_COUNT)
        .map(|slot| slot + SECOND_PASS_BIAS)
        .collect();
    assert_eq!(actual_second, expected_second);
}

#[test]
fn test_vulkan_command_stream_push_constants_zero_sync_and_in_place_reuse()
-> Result<(), DeviceError> {
    let Some(ctx) = vulkan_context_or_skip() else {
        return Ok(());
    };
    let kernel = ctx
        .kernel(WRITE_PARAM_WGSL)
        .map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);

    let total_elems = (DISPATCH_SLOT_COUNT as usize) * SLICE_STRIDE_U32;
    let zero_init = vec![0_u32; total_elems];
    let arena = TypedBuffer::<u32>::storage_from(device.as_ref(), &zero_init)?;

    let mut stream = CommandStream::new(Arc::clone(&device));
    assert_eq!(
        stream.barrier_schedule_mode(),
        BarrierScheduleMode::HazardTracked
    );
    stream.begin()?;

    // Record 128 changing push-constant dispatches targeting disjoint 256B-aligned slices.
    for slot in 0..DISPATCH_SLOT_COUNT {
        let start = (slot as usize) * SLICE_STRIDE_U32;
        let slice = arena.try_slice(start..start + SLICE_STRIDE_U32)?;
        let expected_val = (DISPATCH_SLOT_COUNT - slot) * VALUE_MULTIPLIER + VALUE_BIAS;
        let push_bytes = encode_write_param(0, expected_val);
        stream.dispatch_with(&kernel, Dispatch::x(1), &[&slice], &push_bytes)?;
    }

    assert_eq!(
        stream.hazard_tracker().emitted_barriers(),
        0,
        "disjoint push-constant dispatches on Vulkan CommandStream must emit zero barriers"
    );
    assert_eq!(
        stream.hazard_tracker().elided_barriers(),
        (DISPATCH_SLOT_COUNT as usize) - 1,
        "all 127 inter-dispatch checks must elide barriers"
    );

    // Before submit, device memory must remain untouched (zero mid-record implicit flushes).
    let pre_submit = arena.read()?;
    assert!(
        pre_submit.iter().all(|&v| v == 0),
        "Vulkan CommandStream must not flush push-constant dispatches prior to submit"
    );

    stream.submit_and_wait()?;

    let after_first = arena.read()?;
    for slot in 0..DISPATCH_SLOT_COUNT {
        let idx = (slot as usize) * SLICE_STRIDE_U32;
        let expected_val = (DISPATCH_SLOT_COUNT - slot) * VALUE_MULTIPLIER + VALUE_BIAS;
        assert_eq!(
            after_first[idx], expected_val,
            "slot {slot} mismatch after first Vulkan CommandStream submit"
        );
    }

    // Reuse the exact same CommandStream via begin() (reset_in_place) for a second pass.
    stream.begin()?;
    for slot in 0..DISPATCH_SLOT_COUNT {
        let start = (slot as usize) * SLICE_STRIDE_U32;
        let slice = arena.try_slice(start..start + SLICE_STRIDE_U32)?;
        let push_bytes = encode_write_param(0, slot + SECOND_PASS_BIAS);
        stream.dispatch_with(&kernel, Dispatch::x(1), &[&slice], &push_bytes)?;
    }
    assert_eq!(stream.hazard_tracker().emitted_barriers(), 0);
    stream.submit_async()?;
    stream.wait()?;

    let after_second = arena.read()?;
    for slot in 0..DISPATCH_SLOT_COUNT {
        let idx = (slot as usize) * SLICE_STRIDE_U32;
        assert_eq!(
            after_second[idx],
            slot + SECOND_PASS_BIAS,
            "slot {slot} mismatch after recycled Vulkan CommandStream submit"
        );
    }
    Ok(())
}
