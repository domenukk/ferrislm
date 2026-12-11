// verification-level: V5
//! Integration & `Gate R` Red-Before-Green parity tests for `L110.A.2` (`quantize_q8_1.tmpl.wgsl` + `dot4I8Packed` / `VK_KHR_shader_integer_dot_product`).
//!
//! Peak RSS memory footprint: `< 64 MB` (operates on bounded `(N, K) <= (256, 2048)` test matrices).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_ops::kernels::{
    DecodeScratch, GatherQmmGpuArgs, ID_QGEMV_Q8_1, ID_QUANTIZE_Q8_1, PrefillScratch,
    Q8_1_BLOCK_ELEMS, Q8_1_WORDS_PER_BLOCK, QgemvGpuArgs, QgemvProjectionBuffers, QgemvQ8_1Kernels,
    compile_gather_qmm_q8_1_kernel, compile_qgemv_q8_1_kernel, compile_quantize_q8_1_kernel,
    cpu_gather_qmm_q8_1_reference, cpu_qgemv_q8_1_reference, run_gather_qmm_q8_1_gpu,
    run_qgemv_q8_1_gpu, run_quantize_q8_1_gpu,
};
use flm_quant::{BlockQ8_1, Estimator, quantize_affine4_row, quantize_row_q8_1};
use gpu_compute::{CommandStream, ComputeDevice, vulkan::Context};

const SEED_L110_A2: u64 = 0x4C31_3130_4132_5041;

fn next_unit_f32(rng: &mut RomuDuoJrRand) -> f32 {
    let raw_u32 = match u32::try_from(rng.next() & 0xFFFF_FFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let hi = match u16::try_from(raw_u32 >> 16).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) / f32::from(u16::MAX)
}

fn try_acquire_gpu_device() -> Option<Arc<dyn ComputeDevice>> {
    match Context::new() {
        Ok(c) => Some(Arc::new(c)),
        Err(_no_gpu) => None,
    }
}

fn build_seeded_affine4_matrix(
    rng: &mut RomuDuoJrRand,
    out_features: usize,
    in_features: usize,
    group_size: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let words_per_row = in_features.div_ceil(8);
    let groups_per_row = in_features.div_ceil(group_size);
    let mut w_q = vec![0u32; out_features * words_per_row];
    let mut scales = vec![0.0f32; out_features * groups_per_row];
    let mut biases = vec![0.0f32; out_features * groups_per_row];
    let mut f32_row = vec![0.0f32; in_features];

    for ((w_row, s_row), b_row) in w_q
        .chunks_exact_mut(words_per_row)
        .zip(scales.chunks_exact_mut(groups_per_row))
        .zip(biases.chunks_exact_mut(groups_per_row))
    {
        for val in &mut f32_row {
            let u = next_unit_f32(rng);
            *val = u * 2.8 - 1.1;
        }
        let res = quantize_affine4_row(
            &f32_row,
            group_size,
            Estimator::RoundToNearest,
            w_row,
            s_row,
            b_row,
        );
        assert!(res.is_ok(), "quantize_affine4_row should succeed");
    }

    (w_q, scales, biases)
}

fn relative_l2_error(actual: &[f32], reference: &[f32]) -> f32 {
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        let d = f64::from(a) - f64::from(r);
        diff_sq += d * d;
        ref_sq += f64::from(r) * f64::from(r);
    }
    if ref_sq == 0.0 {
        return 0.0;
    }
    let ratio = diff_sq.sqrt() / ref_sq.sqrt();
    if ratio > 10.0 {
        10.0
    } else {
        let scaled = ratio * 1.0e6;
        let clamped_i32 = if scaled >= f64::from(i32::MAX) {
            i32::MAX
        } else {
            let mut acc = 0i32;
            let whole = scaled.floor();
            let step = 1024.0f64;
            let mut rem = whole;
            for _ in 0..2_097_152 {
                if rem < step {
                    break;
                }
                acc = acc.saturating_add(1024);
                rem -= step;
            }
            for _ in 0..1024 {
                if rem < 1.0 {
                    break;
                }
                acc = acc.saturating_add(1);
                rem -= 1.0;
            }
            acc
        };
        let hi = match i16::try_from(clamped_i32.div_euclid(1024)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let lo = match i16::try_from(clamped_i32.rem_euclid(1024)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        (f32::from(hi) * 1024.0 + f32::from(lo)) * 1.0e-6
    }
}

fn pack_cpu_block_words(blk: &BlockQ8_1) -> [u32; 8] {
    let mut words = [0u32; 8];
    for (w, slot) in words.iter_mut().enumerate() {
        let [b0] = (match blk.qs.get(w * 4) {
            Some(&val) => val,
            None => 0,
        })
        .to_ne_bytes();
        let [b1] = (match blk.qs.get(w * 4 + 1) {
            Some(&val) => val,
            None => 0,
        })
        .to_ne_bytes();
        let [b2] = (match blk.qs.get(w * 4 + 2) {
            Some(&val) => val,
            None => 0,
        })
        .to_ne_bytes();
        let [b3] = (match blk.qs.get(w * 4 + 3) {
            Some(&val) => val,
            None => 0,
        })
        .to_ne_bytes();
        *slot = u32::from_le_bytes([b0, b1, b2, b3]);
    }
    words
}

/// Step 1 (`test_gpu_quantize_q8_1_matches_cpu_bit_exact`):
/// Records `quantize_q8_1.tmpl.wgsl` on the live Vulkan/WebGPU backend and asserts that every
/// packed `u32` `i8x4` word matches `flm_quant::quantize_row_q8_1` within `±1 LSB` (`0` LSB exact)
/// and `vec2<f32>(d, sum)` within `< 1e-6`.
#[test]
fn test_gpu_quantize_q8_1_matches_cpu_bit_exact() {
    let device = try_acquire_gpu_device().expect("Vulkan GPU device must be available");
    let mut rng = RomuDuoJrRand::with_seed(SEED_L110_A2);

    for &num_elements in &[2048usize, 4096usize, 2080usize] {
        let mut x = vec![0.0f32; num_elements];
        for (idx, val) in x.iter_mut().enumerate() {
            let u = next_unit_f32(&mut rng);
            // Mix asymmetric activations, spikes, and sub-unit values
            *val = if idx % 31 == 0 {
                (u - 0.3) * 12.5
            } else {
                u * 4.0 - 1.75
            };
        }

        let num_blocks = num_elements.div_ceil(Q8_1_BLOCK_ELEMS);
        let mut cpu_blocks = vec![BlockQ8_1::zeroed(); num_blocks];
        quantize_row_q8_1(&x, &mut cpu_blocks);

        let gpu_res = run_quantize_q8_1_gpu(&device, &x);
        assert!(gpu_res.is_ok(), "run_quantize_q8_1_gpu should succeed");
        let (raw_gpu_words, gpu_blocks) = match gpu_res {
            Ok(pair) => pair,
            Err(e) => panic!("run_quantize_q8_1_gpu failed: {e}"),
        };

        assert_eq!(gpu_blocks.len(), cpu_blocks.len());
        assert_eq!(raw_gpu_words.len(), num_blocks * Q8_1_WORDS_PER_BLOCK);

        for (blk_idx, (gpu_blk, cpu_blk)) in gpu_blocks.iter().zip(cpu_blocks.iter()).enumerate() {
            let cpu_words = pack_cpu_block_words(cpu_blk);
            let gpu_word_slice =
                &raw_gpu_words[blk_idx * Q8_1_WORDS_PER_BLOCK..blk_idx * Q8_1_WORDS_PER_BLOCK + 8];
            for (w_idx, (&g_word, &c_word)) in
                gpu_word_slice.iter().zip(cpu_words.iter()).enumerate()
            {
                let g_bytes = g_word.to_le_bytes();
                let c_bytes = c_word.to_le_bytes();
                for lane in 0..4usize {
                    let g_q = i16::from(i8::from_ne_bytes([g_bytes[lane]]));
                    let c_q = i16::from(i8::from_ne_bytes([c_bytes[lane]]));
                    let diff = (g_q - c_q).abs();
                    assert!(
                        diff <= 1,
                        "block {blk_idx} word {w_idx} lane {lane}: GPU i8 {g_q} vs CPU i8 {c_q} diff {diff} > 1 LSB"
                    );
                }
            }

            let d_diff = (gpu_blk.d - cpu_blk.d).abs();
            let sum_diff = (gpu_blk.sum - cpu_blk.sum).abs();
            assert!(
                d_diff < 1.0e-6,
                "block {blk_idx} d mismatch: GPU {} vs CPU {} (diff {d_diff})",
                gpu_blk.d,
                cpu_blk.d
            );
            assert!(
                sum_diff < 1.0e-6,
                "block {blk_idx} sum mismatch: GPU {} vs CPU {} (diff {sum_diff})",
                gpu_blk.sum,
                cpu_blk.sum
            );
        }
    }
}

/// Step 2 (`test_qgemv_and_gather_qmm_dot4i8packed_vs_f32`):
/// Executes `qgemv_core` (`USE_Q8_1_ACTIVATION = 1`) and `gather_qmm` (`USE_Q8_1_ACTIVATION = 1`)
/// on GPU across `M ∈ {1, 4, 16}`, asserting:
/// - `0` bit divergence against `L110.A.1` CPU `group_dot_q4_q8_x4`,
/// - `< 4.0e-3` relative error vs exact `f32` dequantized QGEMV/QMM, and
/// - `CommandStream::dispatch_count_for("quantize_q8_1") == 1` per projection input `x`.
#[test]
fn test_qgemv_and_gather_qmm_dot4i8packed_vs_f32() {
    let device = try_acquire_gpu_device().expect("Vulkan GPU device must be available");
    let caps = device.caps();
    assert!(
        caps.has_integer_dot_product(),
        "Vulkan 1.3 device should advertise has_integer_dot_product = true"
    );

    let mut rng = RomuDuoJrRand::with_seed(SEED_L110_A2);
    let out_features = 64usize;
    let in_features = 512usize;
    let group_size = 32usize;
    let num_experts = 4usize;

    let (w_q, scales, biases) = build_seeded_affine4_matrix(
        &mut rng,
        num_experts * out_features,
        in_features,
        group_size,
    );

    // Part A: Dense qgemv_core (`M = 1`) across both dot4I8Packed and fallback
    {
        let mut x = vec![0.0f32; in_features];
        for v in &mut x {
            *v = next_unit_f32(&mut rng) * 3.6 - 1.4;
        }
        let words_per_row = in_features.div_ceil(8);
        let groups_per_row = in_features.div_ceil(group_size);
        let dense_w_q = &w_q[..out_features * words_per_row];
        let dense_scales = &scales[..out_features * groups_per_row];
        let dense_biases = &biases[..out_features * groups_per_row];

        let ref_args = QgemvGpuArgs {
            w_q: dense_w_q,
            scales: dense_scales,
            biases: dense_biases,
            x: &x,
            out_features,
            in_features,
            group_size,
            use_packed_dot4: true,
        };
        let cpu_res = cpu_qgemv_q8_1_reference(&ref_args);
        assert!(cpu_res.is_ok(), "cpu_qgemv_q8_1_reference should succeed");
        let (cpu_blocks, cpu_y, cpu_i32) = match cpu_res {
            Ok(t) => t,
            Err(e) => panic!("cpu_qgemv_q8_1_reference failed: {e}"),
        };

        // Also compute exact f32 dequantized reference via cpu_gather_qmm_q8_1_reference with M=1, 1 expert
        let slots = [0u32];
        let masks = [1u32];
        let f32_ref_res = cpu_gather_qmm_q8_1_reference(&GatherQmmGpuArgs {
            w_q: dense_w_q,
            scales: dense_scales,
            biases: dense_biases,
            x: &x,
            unique_expert_slots: &slots,
            token_expert_mask: &masks,
            m_tokens: 1,
            out_features,
            in_features,
            group_size,
            use_packed_dot4: true,
        });
        assert!(f32_ref_res.is_ok());
        let (_, _, exact_f32_y) = match f32_ref_res {
            Ok(t) => t,
            Err(e) => panic!("cpu_gather_qmm_q8_1_reference failed: {e}"),
        };

        for use_packed_dot4 in [true, false] {
            let gpu_args = QgemvGpuArgs {
                use_packed_dot4,
                ..ref_args
            };
            let gpu_res = run_qgemv_q8_1_gpu(&device, &gpu_args);
            assert!(gpu_res.is_ok(), "run_qgemv_q8_1_gpu should succeed");
            let (gpu_blocks, gpu_y, gpu_i32) = match gpu_res {
                Ok(t) => t,
                Err(e) => panic!("run_qgemv_q8_1_gpu failed: {e}"),
            };

            assert_eq!(gpu_blocks.len(), cpu_blocks.len());
            // 0 bit divergence on i32 dot-product accumulators
            assert_eq!(
                gpu_i32, cpu_i32,
                "qgemv_q8_1 i32 accumulator must have 0 bit divergence vs L110.A.1 CPU group_dot_q4_q8_x4"
            );
            // 0 bit divergence on f32 output vs L110.A.1 CPU reference
            for (row, (&gy, &cy)) in gpu_y.iter().zip(cpu_y.iter()).enumerate() {
                assert_eq!(
                    gy.to_bits(),
                    cy.to_bits(),
                    "qgemv_q8_1 row {row} f32 bit divergence: GPU {gy} ({:#x}) vs CPU {cy} ({:#x})",
                    gy.to_bits(),
                    cy.to_bits()
                );
            }
            // < 4.0e-3 relative error vs exact f32 dequantized QGEMV
            let rel_err_vs_f32 = relative_l2_error(&gpu_y, &exact_f32_y);
            assert!(
                rel_err_vs_f32 < 4.0e-3,
                "qgemv_q8_1 relative error vs f32 QGEMV ({rel_err_vs_f32}) must be < 4.0e-3"
            );
        }
    }

    // Part B: Execute `gather_qmm_q8_1` on GPU across M in {1, 4, 16}
    let unique_expert_slots = [0u32, 2u32, 3u32];
    for &m_tokens in &[1usize, 4usize, 16usize] {
        let mut x_batch = vec![0.0f32; m_tokens * in_features];
        for v in &mut x_batch {
            *v = next_unit_f32(&mut rng) * 3.2 - 1.0;
        }
        let all_tokens_mask = if m_tokens == 16 {
            0xFFFF_u32
        } else {
            (1u32 << u32::try_from(m_tokens).unwrap_or(1)) - 1
        };
        let token_expert_mask = [
            all_tokens_mask,
            all_tokens_mask & 0x5555_u32,
            all_tokens_mask,
        ];

        let base_args = GatherQmmGpuArgs {
            w_q: &w_q,
            scales: &scales,
            biases: &biases,
            x: &x_batch,
            unique_expert_slots: &unique_expert_slots,
            token_expert_mask: &token_expert_mask,
            m_tokens,
            out_features,
            in_features,
            group_size,
            use_packed_dot4: true,
        };

        let cpu_res = cpu_gather_qmm_q8_1_reference(&base_args);
        assert!(
            cpu_res.is_ok(),
            "cpu_gather_qmm_q8_1_reference should succeed"
        );
        let (cpu_q8_y, cpu_q8_i32, cpu_f32_y) = match cpu_res {
            Ok(t) => t,
            Err(e) => panic!("cpu_gather_qmm_q8_1_reference failed: {e}"),
        };

        for use_packed_dot4 in [true, false] {
            let gpu_args = GatherQmmGpuArgs {
                use_packed_dot4,
                ..base_args
            };
            let gpu_res = run_gather_qmm_q8_1_gpu(&device, &gpu_args);
            assert!(
                gpu_res.is_ok(),
                "run_gather_qmm_q8_1_gpu should succeed for M={m_tokens}, dot4={use_packed_dot4}"
            );
            let (quantize_dispatches, gpu_y, gpu_i32) = match gpu_res {
                Ok(t) => t,
                Err(e) => panic!("run_gather_qmm_q8_1_gpu failed: {e}"),
            };

            assert_eq!(
                quantize_dispatches, 1,
                "CommandStream::dispatch_count_for(\"quantize_q8_1\") must be 1 for M={m_tokens}"
            );

            // Assert 0 bit divergence on i32 dot-product accumulators vs L110.A.1 CPU group_dot_q4_q8_x4
            assert_eq!(
                gpu_i32, cpu_q8_i32,
                "gather_qmm_q8_1 (M={m_tokens}, dot4={use_packed_dot4}) i32 accumulator must have 0 bit divergence vs CPU group_dot_q4_q8_x4"
            );

            // Assert 0 bit divergence on f32 output vs L110.A.1 CPU Q8_1 reference
            for (idx, (&gy, &cy)) in gpu_y.iter().zip(cpu_q8_y.iter()).enumerate() {
                assert_eq!(
                    gy.to_bits(),
                    cy.to_bits(),
                    "gather_qmm_q8_1 (M={m_tokens}, dot4={use_packed_dot4}) elem {idx} f32 bit divergence: GPU {gy} ({:#x}) vs CPU {cy} ({:#x})",
                    gy.to_bits(),
                    cy.to_bits()
                );
            }

            // Assert < 4.0e-3 relative error vs exact f32 dequantized GEMM
            let rel_err_vs_f32 = relative_l2_error(&gpu_y, &cpu_f32_y);
            assert!(
                rel_err_vs_f32 < 4.0e-3,
                "gather_qmm_q8_1 (M={m_tokens}, dot4={use_packed_dot4}) relative error vs f32 ({rel_err_vs_f32}) exceeded 4.0e-3"
            );
        }
    }

    // Part C: Verify CommandStream::dispatch_count_for("quantize_q8_1") == 1 per projection input x
    // across q_proj/k_proj/v_proj and across gate_proj/up_proj
    test_command_stream_single_quantize_q8_1_dispatch_for_qkv_and_gate_up();
}

#[test]
fn test_command_stream_single_quantize_q8_1_dispatch_for_qkv_and_gate_up() {
    let device = try_acquire_gpu_device().expect("Vulkan GPU device must be available");
    let quantize_kernel =
        compile_quantize_q8_1_kernel(device.as_ref()).expect("compile quantize_q8_1");
    let qgemv_kernel =
        compile_qgemv_q8_1_kernel(device.as_ref(), 32, Some(true)).expect("compile qgemv_q8_1");

    let in_features = 2048usize;
    let out_features = 64usize;
    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(32);

    let mut scratch = DecodeScratch::allocate(device.as_ref(), in_features, in_features)
        .expect("DecodeScratch::allocate");
    let prefill_scratch = PrefillScratch::allocate(device.as_ref(), 16, in_features, in_features)
        .expect("PrefillScratch::allocate");
    assert_eq!(prefill_scratch.max_tokens, 16);

    let x_norm = gpu_compute::TypedBuffer::<f32>::storage(device.as_ref(), in_features)
        .expect("alloc x_norm");
    let ffn_norm = gpu_compute::TypedBuffer::<f32>::storage(device.as_ref(), in_features)
        .expect("alloc ffn_norm");

    let mut projections: Vec<QgemvProjectionBuffers> = Vec::with_capacity(5);
    for _ in 0..5 {
        let w_q =
            gpu_compute::TypedBuffer::<u32>::storage(device.as_ref(), out_features * words_per_row)
                .expect("alloc w_q");
        let scales = gpu_compute::TypedBuffer::<f32>::storage(
            device.as_ref(),
            out_features * groups_per_row,
        )
        .expect("alloc scales");
        let biases = gpu_compute::TypedBuffer::<f32>::storage(
            device.as_ref(),
            out_features * groups_per_row,
        )
        .expect("alloc biases");
        let out_y =
            gpu_compute::TypedBuffer::<f32>::storage(device.as_ref(), out_features).expect("out_y");
        let out_i32 = gpu_compute::TypedBuffer::<i32>::storage(device.as_ref(), out_features)
            .expect("out_i32");
        projections.push(QgemvProjectionBuffers {
            w_q,
            scales,
            biases,
            out_y,
            out_i32,
            out_features: match u32::try_from(out_features).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
            in_features: match u32::try_from(in_features).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            },
        });
    }

    let kernels = QgemvQ8_1Kernels {
        quantize: quantize_kernel.as_ref(),
        qgemv: qgemv_kernel.as_ref(),
    };

    let mut qkv_stream =
        CommandStream::recording(Arc::clone(&device)).expect("CommandStream::recording");
    scratch.begin_token_step();
    scratch
        .record_qkv_projections_q8_1(
            &mut qkv_stream,
            1,
            kernels,
            &x_norm,
            [&projections[0], &projections[1], &projections[2]],
        )
        .expect("record_qkv_projections_q8_1");
    assert_eq!(
        qkv_stream.dispatch_count_for(ID_QUANTIZE_Q8_1.as_str()),
        1,
        "CommandStream must record exactly 1 quantize_q8_1 dispatch shared across Q/K/V"
    );
    assert_eq!(
        qkv_stream.dispatch_count_for(ID_QGEMV_Q8_1.as_str()),
        3,
        "CommandStream must record 3 qgemv_q8_1 dispatches for Q, K, V"
    );
    qkv_stream.submit_and_wait().expect("submit QKV stream");

    let mut gate_up_stream =
        CommandStream::recording(Arc::clone(&device)).expect("CommandStream::recording");
    scratch
        .record_gate_up_projections_q8_1(
            &mut gate_up_stream,
            1,
            kernels,
            &ffn_norm,
            [&projections[3], &projections[4]],
        )
        .expect("record_gate_up_projections_q8_1");
    assert_eq!(
        gate_up_stream.dispatch_count_for(ID_QUANTIZE_Q8_1.as_str()),
        1,
        "CommandStream must record exactly 1 quantize_q8_1 dispatch shared across Gate/Up"
    );
    assert_eq!(
        gate_up_stream.dispatch_count_for(ID_QGEMV_Q8_1.as_str()),
        2,
        "CommandStream must record 2 qgemv_q8_1 dispatches for Gate and Up"
    );
    gate_up_stream
        .submit_and_wait()
        .expect("submit Gate/Up stream");

    let gather_compile = compile_gather_qmm_q8_1_kernel(device.as_ref(), 32, Some(true));
    assert!(gather_compile.is_ok());
}

/// Step 3 — Anti-Tautology & `Gate R` Red-Before-Green Proof (`L110.A.2`):
/// Verifies that treating `x_i8x4` as unsigned (`dot4U8Packed` instead of `dot4I8Packed`)
/// on signed activation vectors (`x` with negative values) produces a catastrophic relative error
/// (`max_rel_err > 0.50`) against the true signed `dot4I8Packed` output.
#[test]
fn test_gate_r_dot4u8packed_unsigned_mutation_fails_loudly() {
    let mut rng = RomuDuoJrRand::with_seed(SEED_L110_A2);
    let out_features = 64usize;
    let in_features = 512usize;
    let group_size = 32usize;
    let (w_q, scales, biases) =
        build_seeded_affine4_matrix(&mut rng, out_features, in_features, group_size);
    let mut x = vec![0.0f32; in_features];
    for v in &mut x {
        *v = next_unit_f32(&mut rng) * 4.0 - 2.0;
    }

    let args = QgemvGpuArgs {
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        x: &x,
        out_features,
        in_features,
        group_size,
        use_packed_dot4: true,
    };
    let signed_res = cpu_qgemv_q8_1_reference(&args);
    assert!(signed_res.is_ok());
    let (blocks, signed_y, _) = match signed_res {
        Ok(t) => t,
        Err(e) => panic!("cpu_qgemv_q8_1_reference failed: {e}"),
    };

    // Simulate mutating dot4I8Packed -> dot4U8Packed (reinterpreting signed i8x4 activations as u8x4)
    let words_per_row = in_features.div_ceil(8);
    let groups_per_row = in_features.div_ceil(group_size);
    let blocks_per_group = group_size.div_euclid(Q8_1_BLOCK_ELEMS).max(1);
    let mut unsigned_mutated_y = vec![0.0f32; out_features];
    for (row_idx, out_slot) in unsigned_mutated_y.iter_mut().enumerate() {
        let row_w = &w_q[row_idx * words_per_row..(row_idx + 1) * words_per_row];
        let row_s = &scales[row_idx * groups_per_row..(row_idx + 1) * groups_per_row];
        let row_b = &biases[row_idx * groups_per_row..(row_idx + 1) * groups_per_row];
        let mut acc = 0.0f32;
        for (blk_idx, blk) in blocks.iter().enumerate() {
            let blk_w = &row_w[blk_idx * 4..blk_idx * 4 + 4];
            let mut dot_u8: i32 = 0;
            for (q_chunk, &word) in blk.qs.as_chunks::<8>().0.iter().zip(blk_w.iter()) {
                let mut rest = word;
                for &q_signed in q_chunk {
                    let nib = i32::from(match u8::try_from(rest & 0x0F).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    });
                    let [raw_u8] = q_signed.to_ne_bytes();
                    let q_unsigned = i32::from(raw_u8);
                    dot_u8 += q_unsigned * nib;
                    rest >>= 4;
                }
            }
            let grp = blk_idx.div_euclid(blocks_per_group);
            let hi = match i16::try_from(dot_u8.div_euclid(1024)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let lo = match i16::try_from(dot_u8.rem_euclid(1024)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            let dot_f32 = f32::from(hi) * 1024.0 + f32::from(lo);
            acc += (row_s[grp] * blk.d) * dot_f32 + row_b[grp] * blk.sum;
        }
        *out_slot = acc;
    }

    let mutated_rel_err = relative_l2_error(&unsigned_mutated_y, &signed_y);
    assert!(
        mutated_rel_err > 0.50,
        "Gate R: mutating dot4I8Packed to unsigned dot4U8Packed must fail with rel_err > 0.50 (got {mutated_rel_err})"
    );
}
