// verification-level: V5
//! Tests for WASM L67 streaming behaviour.
#![cfg(test)]

const MAX_CLOCK_ADVANCE_SPINS: u64 = 100_000_000;
const CLOCK_MIX_MULTIPLIER: u64 = 6_364_136_223_846_793_005;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn test_l67_0_5_clock_non_zero_elapsed() {
    let start = flm_common::Clock::now();
    let mut acc = 0u64;
    let mut end = flm_common::Clock::now();
    for step in 0..MAX_CLOCK_ADVANCE_SPINS {
        acc = std::hint::black_box(acc.wrapping_add(step).wrapping_mul(CLOCK_MIX_MULTIPLIER));
        end = flm_common::Clock::now();
        if end > start {
            break;
        }
    }
    std::hint::black_box(acc);
    assert!(end > start);
    let elapsed = end.duration_since(start);
    assert!(elapsed > std::time::Duration::ZERO);
}

#[cfg(target_arch = "wasm32")]
mod wasm_tests {
    use wasm_bindgen_test::*;
    wasm_bindgen_test_configure!(run_in_browser);

    #[wasm_bindgen_test]
    fn test_l67_0_7_filesystem_probes_unsupported() {
        let budget = flm_stream::meminfo::read_system_budget();
        assert!(matches!(
            budget,
            Err(flm_stream::StreamError::Unsupported(_))
        ));

        let detected = flm_stream::meminfo::detect_system_budget();
        assert!(matches!(
            detected,
            Err(flm_stream::StreamError::Unsupported(_))
        ));

        let avail = flm_stream::meminfo::read_mem_available_bytes();
        assert!(matches!(
            avail,
            Err(flm_stream::StreamError::Unsupported(_))
        ));

        let total = flm_stream::meminfo::read_mem_total_bytes();
        assert!(matches!(
            total,
            Err(flm_stream::StreamError::Unsupported(_))
        ));

        let free = flm_stream::meminfo::read_mem_free_bytes();
        assert!(matches!(free, Err(flm_stream::StreamError::Unsupported(_))));

        let watermark = flm_stream::meminfo::read_safety_watermark_bytes();
        assert!(matches!(
            watermark,
            Err(flm_stream::StreamError::Unsupported(_))
        ));

        let floor = flm_stream::meminfo::read_free_floor_bytes();
        assert!(matches!(
            floor,
            Err(flm_stream::StreamError::Unsupported(_))
        ));

        let probe = flm_stream::meminfo::MemAvailableProbe::try_new();
        assert!(matches!(
            probe,
            Err(flm_stream::StreamError::Unsupported(_))
        ));

        let io_bench = flm_stream::eval::run_host_io_microbenchmark(
            flm_stream::DEFAULT_IO_PROBE_BYTES,
            flm_stream::MIN_PAGE_ALIGNMENT_X86_64,
        );
        assert!(matches!(
            io_bench,
            Err(flm_stream::StreamError::Unsupported(_))
        ));
    }

    #[wasm_bindgen_test]
    fn test_l67_0_6_cpu_moe_fallback_no_thread_spawn() {
        let cap = flm_common::plan::Parallelism::host();
        assert_eq!(cap, flm_common::plan::Parallelism::Sequential);
        assert_eq!(cap.worker_count(), 1);
        assert!(!cap.supports_threads());
        assert_eq!(cap.effective_pool_threads(4), 0);

        // IoPool under Sequential parallelism spawns 0 worker threads and operates inline
        let header_json = b"{\"__metadata__\":{}}";
        let header_len = (header_json.len() as u64).to_le_bytes();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&header_len);
        bytes.extend_from_slice(header_json);
        let st =
            flm_safetensors::SafeTensors::from_bytes(&bytes).expect("minimal safetensors parsing");
        let store = std::sync::Arc::new(flm_stream::ExpertStore::new(std::sync::Arc::new(st)));
        let slot_pool = std::sync::Arc::new(
            flm_stream::VulkanSlotPool::new_host(2, 64).expect("slot pool creation"),
        );
        let io_pool = flm_stream::IoPool::new(store, slot_pool, 4);
        assert_eq!(io_pool.num_threads(), 0);
    }

    const TEST_MOE_HIDDEN: usize = 64;
    const TEST_MOE_INTER: usize = 64;
    const TEST_MOE_GROUP: usize = 32;

    const MOE_PROJ_W_BYTES: usize = TEST_MOE_INTER * (TEST_MOE_HIDDEN / 8) * 4;
    const MOE_PROJ_S_BYTES: usize = TEST_MOE_INTER * (TEST_MOE_HIDDEN / TEST_MOE_GROUP) * 2;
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

            for _ in 0..(MOE_PROJ_S_BYTES / 2) {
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

        fn as_bundle_ref(&self) -> flm_stream::ExpertBundleRef<'_> {
            flm_stream::ExpertBundleRef {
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
            .chunks_exact(4)
            .map(|c| {
                let arr: [u8; 4] = [c[0], c[1], c[2], c[3]];
                u32::from_le_bytes(arr)
            })
            .collect()
    }

    fn eval_expert_forward(x: &[f32], bundle: &flm_stream::ExpertBundleRef<'_>) -> Vec<f32> {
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

    #[wasm_bindgen_test]
    async fn test_l67_1_2_webgpu_moe_layer_straddles_chunk_boundary() {
        use flm_common::SlotId;
        use flm_stream::{VulkanSlotPool, WebGpuSlotPool};

        let align = VulkanSlotPool::DEFAULT_ALIGNMENT;
        let stride_bytes = (TEST_BUNDLE_BYTES + align - 1) & !(align - 1);
        let slots_per_chunk = 4;
        let max_chunk_bytes = slots_per_chunk * stride_bytes;
        let num_slots = 16;

        #[cfg(feature = "wgpu")]
        let pool = match gpu_compute::wgpu::WgpuDevice::new_async(Default::default()).await {
            Ok(dev) => {
                WebGpuSlotPool::new_device(&dev, num_slots, TEST_BUNDLE_BYTES, max_chunk_bytes)
                    .expect("allocate WebGPU device slot pool")
            }
            Err(err) => {
                tracing::info!(%err, "WebGPU device unavailable in test environment, using host slot pool");
                WebGpuSlotPool::new_host(num_slots, TEST_BUNDLE_BYTES, max_chunk_bytes)
                    .expect("allocate host multi-chunk slot pool")
            }
        };

        #[cfg(not(feature = "wgpu"))]
        let pool = WebGpuSlotPool::new_host(num_slots, TEST_BUNDLE_BYTES, max_chunk_bytes)
            .expect("allocate host multi-chunk slot pool");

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
            .map(|d| ((d as f32) * 0.13).sin() * 0.5)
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

                let bundle = flm_stream::ExpertBundleRef {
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
}
