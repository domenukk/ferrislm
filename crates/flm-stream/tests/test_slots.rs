// verification-level: V5
//! Tests for `SlotPool` and Trap T8 overflow handling.
#![cfg(not(target_arch = "wasm32"))]
#![cfg(test)]

use flm_common::SlotId;
use flm_stream::{ExpertBundleRef, VulkanSlotPool, WebGpuSlotPool};
use gpu_compute::vulkan::{Context, MemoryPolicy};

#[test]
fn test_host_slot_pool_and_trap_t8_overflow() {
    let num_slots = 4;
    let slot_bytes = 1024;
    let pool =
        VulkanSlotPool::new_host(num_slots, slot_bytes).expect("Failed to create host slot pool");

    assert_eq!(pool.num_slots(), 4);
    assert_eq!(pool.total_slots(), 5); // 4 assignable + 1 overflow slot
    assert_eq!(pool.slot_bytes(), 1024);

    let overflow = pool.overflow_slot();
    assert_eq!(overflow, SlotId::new(4));
    assert!(pool.is_overflow(overflow));
    assert!(!pool.is_overflow(SlotId::new(0)));

    // Trap T8: Verify that overflow slot is a genuine allocated zero row
    assert!(
        pool.is_overflow_zeroed()
            .expect("Failed to check overflow zeros")
    );

    // Write to normal slot 0
    let test_data = vec![0x42u8; slot_bytes];
    pool.write_slot(SlotId::new(0), &test_data)
        .expect("Failed to write slot 0");

    let mut read_buf = vec![0u8; slot_bytes];
    pool.read_slot(SlotId::new(0), &mut read_buf)
        .expect("Failed to read slot 0");
    assert_eq!(read_buf, test_data);

    // Overflow slot must still be genuine zeros
    assert!(pool.is_overflow_zeroed().expect("Overflow zeros corrupted"));

    // Writing to overflow slot must be rejected
    let err = pool.write_slot(overflow, &test_data);
    assert!(err.is_err());
}

#[test]
fn test_gpu_slot_pool_and_trap_t8_overflow() {
    let Ok(ctx) = Context::new() else {
        eprintln!("Skipping GPU slot pool test: no Vulkan device available");
        return;
    };

    let num_slots = 8;
    let slot_bytes = 2048;
    let pool = VulkanSlotPool::new_with_slot_size(
        &ctx,
        num_slots,
        slot_bytes,
        MemoryPolicy::UnifiedDeviceLocal,
    )
    .expect("Failed to create GPU slot pool");

    assert_eq!(pool.num_slots(), 8);
    assert_eq!(pool.total_slots(), 9);

    let overflow = pool.overflow_slot();
    assert_eq!(overflow, SlotId::new(8));
    assert!(pool.is_overflow(overflow));

    // Trap T8: Verify genuine zeros in overflow slot
    assert!(
        pool.is_overflow_zeroed()
            .expect("Failed to check GPU overflow zeros")
    );

    // Write to slot 3
    let test_data = vec![0x7Fu8; slot_bytes];
    pool.write_slot(SlotId::new(3), &test_data)
        .expect("Failed to write GPU slot 3");

    let mut read_buf = vec![0u8; slot_bytes];
    pool.read_slot(SlotId::new(3), &mut read_buf)
        .expect("Failed to read GPU slot 3");
    assert_eq!(read_buf, test_data);

    // Overflow slot must still be completely zeros
    assert!(
        pool.is_overflow_zeroed()
            .expect("GPU overflow zeros corrupted")
    );

    // Writing to overflow slot must be rejected
    assert!(pool.write_slot(overflow, &test_data).is_err());
}

#[test]
fn test_gpu_slot_pool_upload_strategy() {
    let Ok(ctx) = Context::new() else {
        eprintln!("Skipping GPU slot pool test: no Vulkan device available");
        return;
    };

    let num_slots = 4;
    let slot_bytes = 1024;
    for strategy in [
        gpu_compute::UploadStrategy::DirectUnified,
        gpu_compute::UploadStrategy::StagingBufferCopy,
    ] {
        let pool = VulkanSlotPool::new_with_slot_size_and_upload_strategy(
            &ctx, num_slots, slot_bytes, strategy,
        )
        .expect("Failed to create GPU slot pool with upload strategy");

        assert_eq!(pool.num_slots(), 4);
        assert_eq!(pool.total_slots(), 5);
        assert!(pool.is_mapped());
        assert!(
            pool.is_overflow_zeroed()
                .expect("Failed to check GPU overflow zeros")
        );
    }

    let options = flm_stream::StreamOptions {
        slots: 2,
        ..Default::default()
    };
    let pool_opt = VulkanSlotPool::from_options(&ctx, &options)
        .expect("Failed to create SlotPool from options");
    assert_eq!(pool_opt.num_slots(), 2);
    assert_eq!(pool_opt.total_slots(), 3);
    let is_uma = matches!(
        ctx.caps().upload_strategy,
        gpu_compute::UploadStrategy::DirectUnified
    ) && ctx.caps().kind_hint != gpu_compute::DeviceKindHint::DiscreteGpu;
    if is_uma {
        assert!(pool_opt.is_mapped());
    } else {
        assert!(pool_opt.is_mapped() || pool_opt.supports_upload_timeline_gate());
    }
    assert_eq!(
        pool_opt.memory_priority(),
        gpu_compute::device::MemoryPriority::Low
    );
    assert!(
        pool_opt
            .is_overflow_zeroed()
            .expect("Failed to check from_options overflow zeros")
    );
}

#[test]
fn test_gpu_discrete_staging_buffer_copy() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(ctx) = Context::new() else {
        eprintln!("Skipping discrete staging test: no Vulkan device available");
        return Ok(());
    };

    let num_slots = 4;
    let slot_bytes = 1024;
    let bytes_u64 = u64::try_from(slot_bytes)?;

    // 1. Host-visible staging slot pool (UploadStrategy::StagingBufferCopy)
    let staging_pool = VulkanSlotPool::new_with_slot_size_and_upload_strategy(
        &ctx,
        num_slots,
        slot_bytes,
        gpu_compute::UploadStrategy::StagingBufferCopy,
    )?;
    assert!(staging_pool.is_mapped());

    // 2. Pure device-local VRAM heap and readback staging heap
    let device_heap = ctx.heap(MemoryPolicy::Device, bytes_u64)?;
    let readback_heap = ctx.heap(MemoryPolicy::Readback, bytes_u64)?;

    // 3. Write test payload into staging slot 2
    let test_payload = vec![0xABu8; slot_bytes];
    staging_pool.write_slot(SlotId::new(2), &test_payload)?;

    let staging_slice = staging_pool.slot_slice(SlotId::new(2))?;
    let device_slice = gpu_compute::TypedSlice::<u8>::from_buffer(
        &device_heap,
        0,
        slot_bytes,
        gpu_compute::BindingType::Storage,
    )?;
    let readback_slice = gpu_compute::TypedSlice::<u8>::from_buffer(
        &readback_heap,
        0,
        slot_bytes,
        gpu_compute::BindingType::Storage,
    )?;

    // 4. Record transfer: Staging -> Device VRAM
    let mut upload_cmd = gpu_compute::CommandStream::new(std::sync::Arc::new(ctx.clone()));
    upload_cmd.begin()?;
    upload_cmd.copy_buffer(&staging_slice, &device_slice, bytes_u64)?;
    upload_cmd.submit_and_wait()?;

    // 5. Record transfer: Device VRAM -> Readback Staging
    let mut download_cmd = gpu_compute::CommandStream::new(std::sync::Arc::new(ctx));
    download_cmd.begin()?;
    download_cmd.copy_buffer(&device_slice, &readback_slice, bytes_u64)?;
    download_cmd.submit_and_wait()?;

    // 6. Verify data integrity across the discrete staging pipeline
    let mut read_back = vec![0u8; slot_bytes];
    readback_heap.read_bytes(0, &mut read_back)?;
    assert_eq!(read_back, test_payload);

    Ok(())
}

#[test]
fn test_webgpu_slot_pool_spans_chunks() {
    let dev = match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(d) => d,
        Err(err) => {
            eprintln!("Skipping WebGPU slot pool test: WgpuDevice unavailable ({err})");
            return;
        }
    };

    let slot_bytes = 1024;
    let stride_bytes = slot_bytes;
    let slots_per_chunk = 4;
    let max_chunk_bytes = slots_per_chunk * stride_bytes;
    let num_slots = 16;

    let pool = WebGpuSlotPool::new_device(&dev, num_slots, slot_bytes, max_chunk_bytes)
        .expect("Failed to allocate WebGpuSlotPool on WgpuDevice");

    assert_eq!(pool.num_slots(), 16);
    assert_eq!(pool.slots_per_chunk(), 4);
    assert_eq!(pool.num_chunks(), 4);
    assert_eq!(pool.total_slots(), 17);
    assert_eq!(pool.device_buffers().len(), 4);

    // Verify deterministic SlotId -> (chunk_index, byte_offset) mapping
    for slot_idx in 0..num_slots {
        let slot = SlotId::new(slot_idx);
        let expected_chunk = slot_idx.div_euclid(slots_per_chunk);
        let expected_local_slot = slot_idx % slots_per_chunk;
        let expected_offset = (expected_local_slot * stride_bytes) as u64;

        assert_eq!(pool.chunk_idx(slot).expect("chunk_idx"), expected_chunk);
        assert_eq!(
            pool.chunk_slot_offset(slot).expect("chunk_slot_offset"),
            expected_local_slot
        );
        assert_eq!(
            pool.chunk_byte_offset(slot).expect("chunk_byte_offset"),
            expected_offset
        );
    }

    // Verify Trap T8 overflow slot
    let overflow = pool.overflow_slot();
    assert_eq!(overflow, SlotId::new(16));
    assert!(pool.is_overflow(overflow));
    assert!(pool.is_overflow_zeroed().expect("check overflow zeros"));
    assert!(pool.write_slot(overflow, &[0xFF; 16]).is_err());

    // Write distinctive markers across slots that span all 4 chunks
    let spanned_slots = [
        (SlotId::new(0), 0x11u8),
        (SlotId::new(3), 0x22u8),
        (SlotId::new(4), 0x33u8),
        (SlotId::new(7), 0x44u8),
        (SlotId::new(8), 0x55u8),
        (SlotId::new(11), 0x66u8),
        (SlotId::new(12), 0x77u8),
        (SlotId::new(15), 0x88u8),
    ];

    for &(slot, marker) in &spanned_slots {
        let data = vec![marker; slot_bytes];
        pool.write_slot(slot, &data).expect("write_slot");
    }

    // Read back and verify exact byte matching across chunks
    for &(slot, marker) in &spanned_slots {
        let mut readback = vec![0u8; slot_bytes];
        pool.read_slot(slot, &mut readback).expect("read_slot");
        assert_eq!(
            readback,
            vec![marker; slot_bytes],
            "Mismatch in slot {slot}"
        );
    }

    // Test routing top-8 experts that straddle chunk boundaries:
    // Slots 2, 3 (chunk 0), 4, 5, 6, 7 (chunk 1), 8, 9 (chunk 2).
    let routed_slots: Vec<SlotId> = (2..10).map(SlotId::new).collect();
    let dispatches = pool
        .plan_chunk_dispatches(&routed_slots)
        .expect("plan_chunk_dispatches");

    // Grouping must yield at most min(k=8, C=4) = 4 dispatches
    assert!(dispatches.len() <= routed_slots.len().min(pool.num_chunks()));
    assert_eq!(dispatches.len(), 3);

    // Chunk 0 has slots 2, 3 (positions 0, 1)
    assert_eq!(dispatches[0].chunk_index, 0);
    assert_eq!(dispatches[0].routed_positions, vec![0, 1]);
    assert_eq!(
        dispatches[0].local_slots,
        vec![SlotId::new(2), SlotId::new(3)]
    );

    // Chunk 1 has slots 4, 5, 6, 7 (positions 2, 3, 4, 5)
    assert_eq!(dispatches[1].chunk_index, 1);
    assert_eq!(dispatches[1].routed_positions, vec![2, 3, 4, 5]);
    assert_eq!(
        dispatches[1].local_slots,
        vec![
            SlotId::new(0),
            SlotId::new(1),
            SlotId::new(2),
            SlotId::new(3)
        ]
    );

    // Chunk 2 has slots 8, 9 (positions 6, 7)
    assert_eq!(dispatches[2].chunk_index, 2);
    assert_eq!(dispatches[2].routed_positions, vec![6, 7]);
    assert_eq!(
        dispatches[2].local_slots,
        vec![SlotId::new(0), SlotId::new(1)]
    );

    // Verify chunk_slice and chunk_device_buffer for each dispatch
    for d in &dispatches {
        assert!(pool.chunk_device_buffer(d.chunk_index).is_some());
        assert!(pool.chunk_slice(d.chunk_index).is_ok());
    }
}

const TEST_MOE_HIDDEN: usize = 64;
const TEST_MOE_INTER: usize = 64;
const TEST_MOE_GROUP: usize = 32;

const MOE_PROJ_W_BYTES: usize = TEST_MOE_INTER * TEST_MOE_HIDDEN.div_euclid(8) * 4;
const MOE_PROJ_S_BYTES: usize = TEST_MOE_INTER * TEST_MOE_HIDDEN.div_euclid(TEST_MOE_GROUP) * 2;
const MOE_PROJ_B_BYTES: usize = MOE_PROJ_S_BYTES;
const TEST_BUNDLE_BYTES: usize = 3 * (MOE_PROJ_W_BYTES + MOE_PROJ_S_BYTES + MOE_PROJ_B_BYTES);

struct SyntheticMoEExpert {
    up_w: Vec<u8>,
    up_s: Vec<u8>,
    up_b: Vec<u8>,
    gate_w: Vec<u8>,
    gate_s: Vec<u8>,
    gate_b: Vec<u8>,
    down_w: Vec<u8>,
    down_s: Vec<u8>,
    down_b: Vec<u8>,
}

impl SyntheticMoEExpert {
    fn generate(seed: u8) -> Self {
        let scale_bytes = flm_quant::f32_to_bf16_bits(0.05).to_le_bytes();
        let bias_bytes = flm_quant::f32_to_bf16_bits(0.01).to_le_bytes();

        let mut up_s = Vec::with_capacity(MOE_PROJ_S_BYTES);
        let mut up_b = Vec::with_capacity(MOE_PROJ_B_BYTES);
        let mut gate_s = Vec::with_capacity(MOE_PROJ_S_BYTES);
        let mut gate_b = Vec::with_capacity(MOE_PROJ_B_BYTES);
        let mut down_s = Vec::with_capacity(MOE_PROJ_S_BYTES);
        let mut down_b = Vec::with_capacity(MOE_PROJ_B_BYTES);

        for _ in 0..MOE_PROJ_S_BYTES.div_euclid(2) {
            up_s.extend_from_slice(&scale_bytes);
            up_b.extend_from_slice(&bias_bytes);
            gate_s.extend_from_slice(&scale_bytes);
            gate_b.extend_from_slice(&bias_bytes);
            down_s.extend_from_slice(&scale_bytes);
            down_b.extend_from_slice(&bias_bytes);
        }

        Self {
            up_w: vec![seed.wrapping_add(1); MOE_PROJ_W_BYTES],
            up_s,
            up_b,
            gate_w: vec![seed.wrapping_add(2); MOE_PROJ_W_BYTES],
            gate_s,
            gate_b,
            down_w: vec![seed.wrapping_add(3); MOE_PROJ_W_BYTES],
            down_s,
            down_b,
        }
    }

    fn as_bundle_ref(&self) -> ExpertBundleRef<'_> {
        ExpertBundleRef {
            gate_w: &self.gate_w,
            gate_s: &self.gate_s,
            gate_b: &self.gate_b,
            up_w: &self.up_w,
            up_s: &self.up_s,
            up_b: &self.up_b,
            down_w: &self.down_w,
            down_s: &self.down_s,
            down_b: &self.down_b,
            bit_width: 4,
        }
    }
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| {
            let arr: [u8; 4] = [c[0], c[1], c[2], c[3]];
            u32::from_le_bytes(arr)
        })
        .collect()
}

// Helper evaluates quantized SwiGLU forward pass for a single expert bundle
fn eval_expert_forward(x: &[f32], bundle: &ExpertBundleRef<'_>) -> Vec<f32> {
    let gate_scale = flm_quant::bf16_bytes_to_f32_vec(bundle.gate_s).expect("gate scale");
    let gate_bias = flm_quant::bf16_bytes_to_f32_vec(bundle.gate_b).expect("gate bias");
    let up_scale = flm_quant::bf16_bytes_to_f32_vec(bundle.up_s).expect("up scale");
    let up_bias = flm_quant::bf16_bytes_to_f32_vec(bundle.up_b).expect("up bias");
    let down_scale = flm_quant::bf16_bytes_to_f32_vec(bundle.down_s).expect("down scale");
    let down_bias = flm_quant::bf16_bytes_to_f32_vec(bundle.down_b).expect("down bias");

    let gate_words = bytes_to_u32_vec(bundle.gate_w);
    let up_words = bytes_to_u32_vec(bundle.up_w);
    let down_words = bytes_to_u32_vec(bundle.down_w);

    let mut gate_out = vec![0.0f32; TEST_MOE_INTER];
    let mut up_out = vec![0.0f32; TEST_MOE_INTER];

    let gate_mat = flm_quant::QuantizedMatrix::from_dims(
        &gate_words,
        &gate_scale,
        &gate_bias,
        TEST_MOE_INTER,
        TEST_MOE_HIDDEN,
        TEST_MOE_GROUP,
    );
    flm_quant::qmv(x, &gate_mat, &mut gate_out).expect("qmv gate");

    let up_mat = flm_quant::QuantizedMatrix::from_dims(
        &up_words,
        &up_scale,
        &up_bias,
        TEST_MOE_INTER,
        TEST_MOE_HIDDEN,
        TEST_MOE_GROUP,
    );
    flm_quant::qmv(x, &up_mat, &mut up_out).expect("qmv up");

    let mut swiglu = vec![0.0f32; TEST_MOE_INTER];
    for i in 0..TEST_MOE_INTER {
        let g = gate_out[i];
        let silu = g / (1.0 + (-g).exp());
        swiglu[i] = silu * up_out[i];
    }

    let mut down_out = vec![0.0f32; TEST_MOE_HIDDEN];
    let down_mat = flm_quant::QuantizedMatrix::from_dims(
        &down_words,
        &down_scale,
        &down_bias,
        TEST_MOE_HIDDEN,
        TEST_MOE_INTER,
        TEST_MOE_GROUP,
    );
    flm_quant::qmv(&swiglu, &down_mat, &mut down_out).expect("qmv down");

    down_out
}

#[test]
fn test_webgpu_moe_layer_straddles_chunk_boundary() {
    let dev = match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(d) => d,
        Err(err) => {
            eprintln!("Skipping MoE straddle test: WgpuDevice unavailable ({err})");
            return;
        }
    };

    let align = VulkanSlotPool::DEFAULT_ALIGNMENT;
    let stride_bytes = (TEST_BUNDLE_BYTES + align - 1) & !(align - 1);
    let slots_per_chunk = 4;
    let max_chunk_bytes = slots_per_chunk * stride_bytes;
    let num_slots = 16;

    let pool = WebGpuSlotPool::new_device(&dev, num_slots, TEST_BUNDLE_BYTES, max_chunk_bytes)
        .expect("allocate multi-chunk slot pool");

    // Generate 8 synthetic experts
    let experts: Vec<SyntheticMoEExpert> = (0..8)
        .map(|i| SyntheticMoEExpert::generate(i * 17))
        .collect();

    // Route top-8 experts to slots 2..10 (straddling chunk 0, chunk 1, and chunk 2)
    let routed_slots: Vec<SlotId> = (2..10).map(SlotId::new).collect();
    for (i, expert) in experts.iter().enumerate() {
        let slot = routed_slots[i];
        let bundle = expert.as_bundle_ref();
        pool.write_slot_bundle(slot, &bundle).expect("write bundle");
    }

    // Input activation and routing weights (sum to 1.0)
    let x: Vec<f32> = (0..TEST_MOE_HIDDEN)
        .map(|d| {
            (f32::from(match u16::try_from(d).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.13)
                .sin()
                * 0.5
        })
        .collect();
    let weights: [f32; 8] = [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04];

    // 1. Unstreamed reference execution
    let mut ref_out = vec![0.0f32; TEST_MOE_HIDDEN];
    for (i, expert) in experts.iter().enumerate() {
        let bundle = expert.as_bundle_ref();
        let exp_out = eval_expert_forward(&x, &bundle);
        let w = weights[i];
        for d in 0..TEST_MOE_HIDDEN {
            ref_out[d] += w * exp_out[d];
        }
    }

    // 2. Streamed execution using WebGpuSlotPool dispatches across chunks
    let dispatches = pool
        .plan_chunk_dispatches(&routed_slots)
        .expect("dispatches");
    assert_eq!(dispatches.len(), 3, "Top-8 experts must span 3 chunks");
    assert!(dispatches.len() <= 8.min(pool.num_chunks()));

    let mut streamed_out = vec![0.0f32; TEST_MOE_HIDDEN];
    for dispatch in &dispatches {
        for (&pos, &local_slot) in dispatch.routed_positions.iter().zip(&dispatch.local_slots) {
            let global_slot = routed_slots[pos];
            assert_eq!(
                pool.chunk_slot_offset(global_slot).expect("offset"),
                local_slot.get()
            );

            let mut slot_data = vec![0u8; TEST_BUNDLE_BYTES];
            pool.read_slot(global_slot, &mut slot_data)
                .expect("read slot");

            // Unpack up-first layout: [up, gate, down]
            let mut off = 0;
            let up_w = &slot_data[off..off + MOE_PROJ_W_BYTES];
            off += MOE_PROJ_W_BYTES;
            let up_s = &slot_data[off..off + MOE_PROJ_S_BYTES];
            off += MOE_PROJ_S_BYTES;
            let up_b = &slot_data[off..off + MOE_PROJ_B_BYTES];
            off += MOE_PROJ_B_BYTES;
            let gate_w = &slot_data[off..off + MOE_PROJ_W_BYTES];
            off += MOE_PROJ_W_BYTES;
            let gate_s = &slot_data[off..off + MOE_PROJ_S_BYTES];
            off += MOE_PROJ_S_BYTES;
            let gate_b = &slot_data[off..off + MOE_PROJ_B_BYTES];
            off += MOE_PROJ_B_BYTES;
            let down_w = &slot_data[off..off + MOE_PROJ_W_BYTES];
            off += MOE_PROJ_W_BYTES;
            let down_s = &slot_data[off..off + MOE_PROJ_S_BYTES];
            off += MOE_PROJ_S_BYTES;
            let down_b = &slot_data[off..off + MOE_PROJ_B_BYTES];

            let bundle = ExpertBundleRef {
                gate_w,
                gate_s,
                gate_b,
                up_w,
                up_s,
                up_b,
                down_w,
                down_s,
                down_b,
                bit_width: 4,
            };
            let exp_out = eval_expert_forward(&x, &bundle);
            let w = weights[pos];
            for d in 0..TEST_MOE_HIDDEN {
                streamed_out[d] += w * exp_out[d];
            }
        }
    }

    // 3. Bit-identical parity assert (rel_l2 < 1e-6)
    let diff = flm_testkit::tolerance::rel_l2(&streamed_out, &ref_out);
    assert!(
        diff < 1e-6,
        "MoE streamed across WebGPU chunks disparity: rel_l2 {diff} >= 1e-6"
    );
}

/// `L165.E.2`: ranged slot writes fill disjoint byte ranges of one slot without touching the rest
/// of it, and reject the overflow slot and ranges that run past the slot.
#[test]
fn test_host_slot_pool_write_slot_range_fills_disjoint_ranges() {
    let slot_bytes = 64;
    let pool = VulkanSlotPool::new_host(2, slot_bytes).expect("host slot pool");
    let slot = SlotId::new(1);
    pool.write_slot(slot, &[0xAA; 64]).expect("prefill slot");
    pool.write_slot_range(slot, 8, &[1; 8])
        .expect("first range");
    pool.write_slot_range(slot, 32, &[2; 16])
        .expect("second range");

    let mut out = vec![0u8; slot_bytes];
    pool.read_slot(slot, &mut out).expect("read slot");
    let mut expected = vec![0xAAu8; slot_bytes];
    expected[8..16].fill(1);
    expected[32..48].fill(2);
    assert_eq!(out, expected);

    assert!(
        pool.write_slot_range(pool.overflow_slot(), 0, &[1; 4])
            .is_err(),
        "the zero overflow slot must stay read-only"
    );
    assert!(
        pool.write_slot_range(slot, 60, &[1; 8]).is_err(),
        "a range past the end of the slot must be rejected"
    );
    assert!(
        pool.write_slot_range(SlotId::new(7), 0, &[1; 4]).is_err(),
        "an out-of-range slot must be rejected"
    );
    let mut unchanged = vec![0u8; slot_bytes];
    pool.read_slot(slot, &mut unchanged).expect("read slot");
    assert_eq!(
        unchanged, expected,
        "rejected writes must not modify the slot"
    );
}
