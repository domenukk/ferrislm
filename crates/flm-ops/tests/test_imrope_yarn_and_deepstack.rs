// verification-level: V5
//! Acceptance tests for `L110.M.1`:
//! 1. `M.1a` / `M.1b`: Interleaved 4D M-RoPE (`IMROPE` `sector % 3`) + `YaRN` `mscale` + `corr_dims` ramp (`rope.tmpl.wgsl`).
//! 2. `M.1c` (1): Qwen3-VL `DeepStack` intermediate visual residual injection (`0..deepstack_layers`).
//! 3. `M.1c` (2): Ollama 3-Phase `Fit -> Alloc -> Commit` worst-case graph reservation & `mmproj` CPU fallback.
#![cfg(test)]

use std::sync::Arc;

use flm_common::Shape;
use flm_ops::{
    kernels::{
        AllocationPhase, DeepStackVisualEmbeds, MmprojPlacement, Qwen3VlTextDecoder, RopeParams,
        WorstCaseGraphSpec, compute_yarn_freq_and_mscale_cpu, imrope_yarn_cpu, imrope_yarn_gpu,
        mrope_interleaved_cpu, reserve_worst_case_graph,
        rope::{MROPE_ROTARY_DIM, ROPE_THETA, RopeLayout, compute_inv_freq_standard},
        select_mrope_pos_cpu,
    },
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use flm_testkit::devices_under_test;

const MIB: u64 = 1024 * 1024;

#[test]
fn test_imrope_interleaved_sector_mod_3_and_yarn_mscale_parity() {
    let sections = [16u32, 24, 24, 0];
    let pos_4d = [5u32, 12, 19, 0];
    let freq_scale = 0.25f32;
    let attn_factor = 1.0f32;
    let ext_factor = 1.0f32;
    let corr_dims = [8.0f32, 32.0f32];
    let total_tokens = 1usize;
    let num_heads = 2usize;
    let head_dim = MROPE_ROTARY_DIM;

    let params = RopeParams::imrope_yarn(
        (1, 2, 128),
        0.0,
        sections,
        true,
        (freq_scale, attn_factor, ext_factor),
        corr_dims,
    );

    // 1. Verify sector % 3 interleaving: pair 0 -> t=5, pair 1 -> h=12, pair 2 -> w=19
    let p0_pos = select_mrope_pos_cpu(0, pos_4d, &params);
    let p1_pos = select_mrope_pos_cpu(1, pos_4d, &params);
    let p2_pos = select_mrope_pos_cpu(2, pos_4d, &params);
    assert!(
        (p0_pos - 5.0).abs() < 1e-6,
        "pair 0 must use t=5, got {p0_pos}"
    );
    assert!(
        (p1_pos - 12.0).abs() < 1e-6,
        "pair 1 must use h=12, got {p1_pos}"
    );
    assert!(
        (p2_pos - 19.0).abs() < 1e-6,
        "pair 2 must use w=19, got {p2_pos}"
    );

    // Contrast against contiguous MROPE (is_imrope = 0) which uses t=5 for all pairs 0..16:
    let contiguous_params = RopeParams::imrope_yarn(
        (1, 2, 128),
        0.0,
        sections,
        false,
        (freq_scale, attn_factor, ext_factor),
        corr_dims,
    );
    for pair_idx in 0..16u32 {
        let c_pos = select_mrope_pos_cpu(pair_idx, pos_4d, &contiguous_params);
        assert!(
            (c_pos - 5.0).abs() < 1e-6,
            "contiguous MROPE pair {pair_idx} must use t=5, got {c_pos}"
        );
    }

    // 2. Verify YaRN amplitude scaling mscale = attn_factor * (1.0 + 0.1 * ln(1.0 / freq_scale))
    let expected_mscale = attn_factor * (1.0 + 0.1 * (1.0 / freq_scale).ln());
    assert!(
        (expected_mscale - 1.138_629_4).abs() < 1e-5,
        "expected mscale ~ 1.1386, got {expected_mscale}"
    );
    let base_freqs = compute_inv_freq_standard(MROPE_ROTARY_DIM, ROPE_THETA);
    let (_, cpu_mscale) = compute_yarn_freq_and_mscale_cpu(base_freqs[1], 1, &params);
    assert!(
        (cpu_mscale - expected_mscale).abs() < 1e-6,
        "CPU mscale mismatch: {cpu_mscale} vs {expected_mscale}"
    );

    // 3. Prepare input vector with rotary pairs [0.3, 0.4] (norm 0.5) so amplitude norm ratio directly reflects mscale
    let input_pair_norm = 0.5f32;
    let mut base_input = vec![0.0f32; total_tokens * num_heads * head_dim];
    for (idx, val) in base_input.iter_mut().enumerate() {
        *val = if idx % 2 == 0 { 0.3 } else { 0.4 };
    }

    // Also compute contiguous unscaled M-RoPE output to prove pair 1 and amplitude norm diverge
    let mut contiguous_unscaled = base_input.clone();
    mrope_interleaved_cpu(
        &mut contiguous_unscaled,
        total_tokens,
        num_heads,
        head_dim,
        &[[pos_4d[0], pos_4d[1], pos_4d[2]]],
        [sections[0], sections[1], sections[2]],
    );

    for layout in [RopeLayout::Interleaved, RopeLayout::NeoX] {
        let mut expected_cpu = base_input.clone();
        imrope_yarn_cpu(&mut expected_cpu, layout, &params, &pos_4d, None);

        if layout == RopeLayout::Interleaved {
            // Pair 1 in head 0 is at indices [2, 3]. Input pair norm is sqrt(0.3^2 + 0.4^2) = 0.5.
            // After YaRN mscale rotation, (pair 1 norm / input_pair_norm) MUST equal mscale (1.1386294 != 1.0),
            // and pair 1 values MUST differ from contiguous M-RoPE (which rotated by t=5 instead of h=12).
            let pair1_mscale = expected_cpu[2].hypot(expected_cpu[3]) / input_pair_norm;
            assert!(
                (pair1_mscale - expected_mscale).abs() < 1e-5,
                "pair 1 amplitude norm ratio {pair1_mscale} must match YaRN mscale {expected_mscale}"
            );
            let diff_vs_contiguous = (expected_cpu[2] - contiguous_unscaled[2])
                .abs()
                .max((expected_cpu[3] - contiguous_unscaled[3]).abs());
            assert!(
                diff_vs_contiguous > 1e-2,
                "pair 1 must rotate by h=12 instead of contiguous t=5 (diff = {diff_vs_contiguous})"
            );
        }

        for td in devices_under_test() {
            let registry = KernelRegistry::new(Arc::clone(&td.device)).expect("registry init");
            let kernel = match layout {
                RopeLayout::Interleaved => registry.mrope_interleaved.as_ref(),
                RopeLayout::NeoX => registry.mrope_neox.as_ref(),
            };
            let tensor_shape =
                Shape::new(&[total_tokens, num_heads, head_dim]).expect("valid shape");
            let gpu_in_out = GpuTensor::from_f32(Arc::clone(&td.device), tensor_shape, &base_input)
                .expect("upload in_out");
            let pos_shape = Shape::new(&[total_tokens, 4]).expect("valid pos shape");
            let gpu_pos = GpuTensor::from_u32(Arc::clone(&td.device), pos_shape, &pos_4d)
                .expect("upload pos_4d");

            imrope_yarn_gpu(kernel, &gpu_in_out, &gpu_pos, &params)
                .expect("imrope_yarn_gpu dispatch should succeed");

            let actual_gpu = gpu_in_out.read_f32().expect("readback gpu_in_out");
            let mut max_abs_err = 0.0f32;
            for (&a, &e) in actual_gpu.iter().zip(expected_cpu.iter()) {
                max_abs_err = max_abs_err.max((a - e).abs());
            }
            assert!(
                max_abs_err < 1e-6,
                "GPU vs llama.cpp reference max_abs_err = {max_abs_err} >= 1e-6 on device {} ({layout:?})",
                td.name
            );

            if layout == RopeLayout::Interleaved {
                let gpu_pair1_mscale = actual_gpu[2].hypot(actual_gpu[3]) / input_pair_norm;
                assert!(
                    (gpu_pair1_mscale - expected_mscale).abs() < 1e-5,
                    "GPU pair 1 amplitude norm ratio {gpu_pair1_mscale} != expected YaRN mscale {expected_mscale} on {}",
                    td.name
                );
                let gpu_diff_vs_contiguous = (actual_gpu[2] - contiguous_unscaled[2])
                    .abs()
                    .max((actual_gpu[3] - contiguous_unscaled[3]).abs());
                assert!(
                    gpu_diff_vs_contiguous > 1e-2,
                    "GPU pair 1 on {} rotated with contiguous t=5 instead of IMROPE h=12",
                    td.name
                );
            }
        }
    }
}

#[test]
fn test_qwen3vl_deepstack_layerwise_visual_injection() {
    let total_tokens = 32usize;
    let hidden_size = 16usize;
    let vision_span = 8..24usize;
    let vision_tokens = vision_span.len();

    let decoder = Qwen3VlTextDecoder::new(4, hidden_size);

    // Initial hidden states across 32 tokens: token t, channel c = (t * 100 + c) as f32
    let mut initial_hidden = vec![0.0f32; total_tokens * hidden_size];
    for tok in 0..total_tokens {
        for c in 0..hidden_size {
            let val = match u16::try_from(tok * 100 + c).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            initial_hidden[tok * hidden_size + c] = f32::from(val);
        }
    }

    // 3 DeepStack visual feature maps for early layers 0, 1, 2 (layer 3 has no DeepStack injection)
    let mut deepstack_layers = Vec::with_capacity(3);
    for l in 0..3usize {
        let mut layer_map = vec![0.0f32; vision_tokens * hidden_size];
        for v_tok in 0..vision_tokens {
            for c in 0..hidden_size {
                let base = match u16::try_from((l + 1) * 10 + v_tok).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                let frac = match u16::try_from(c).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                };
                layer_map[v_tok * hidden_size + c] = f32::from(base) + f32::from(frac) * 0.25;
            }
        }
        deepstack_layers.push(layer_map);
    }

    let deepstack =
        DeepStackVisualEmbeds::new(deepstack_layers.clone(), vision_span.clone(), hidden_size)
            .expect("valid DeepStackVisualEmbeds");

    let mut hidden_states = initial_hidden.clone();
    let injected_count = decoder
        .forward_with_deepstack(&mut hidden_states, total_tokens, Some(&deepstack))
        .expect("forward_with_deepstack should succeed");
    assert_eq!(
        injected_count, 3,
        "exactly layers 0, 1, 2 must inject DeepStack residuals"
    );

    // Verify text prefix rows [0..8) and text suffix rows [24..32) are strictly unmodified
    for tok in (0..8).chain(24..32) {
        for c in 0..hidden_size {
            let idx = tok * hidden_size + c;
            assert!(
                (hidden_states[idx] - initial_hidden[idx]).abs() == 0.0,
                "text token row {tok} channel {c} was modified: {} vs {}",
                hidden_states[idx],
                initial_hidden[idx]
            );
        }
    }

    // Verify vision token rows [8..24) received the exact sum of deepstack_visual_embeds[0..3]
    for (v_idx, tok) in vision_span.enumerate() {
        for c in 0..hidden_size {
            let idx = tok * hidden_size + c;
            let expected_delta = deepstack_layers[0][v_idx * hidden_size + c]
                + deepstack_layers[1][v_idx * hidden_size + c]
                + deepstack_layers[2][v_idx * hidden_size + c];
            let expected = initial_hidden[idx] + expected_delta;
            assert!(
                (hidden_states[idx] - expected).abs() < 1e-6,
                "vision token row {tok} channel {c} mismatch: got {}, expected {expected}",
                hidden_states[idx]
            );
        }
    }
}

#[test]
fn test_three_phase_fit_alloc_commit_mmproj_cpu_fallback() {
    // Simulate GPU with 2.4 GiB (2400 MiB) free VRAM loading:
    // - 1.6 GiB (1600 MiB) LLM weights
    // - 650 MiB mmproj weights
    // - 350 MiB worst-case 2048x2048 vision graph
    // Total = 2600 MiB (2.6 GiB) > 2400 MiB (2.4 GiB) -> 200 MiB overflow!
    let free_vram = 2400 * MIB;
    let llm_bytes = 1600 * MIB;
    let mmproj_bytes = 650 * MIB;
    let graph_bytes = 350 * MIB;

    let spec = WorstCaseGraphSpec::new(free_vram, llm_bytes, mmproj_bytes, graph_bytes);
    let reservation = reserve_worst_case_graph(&spec)
        .expect("reserve_worst_case_graph should succeed by falling back to CpuOffload");

    assert_eq!(reservation.phase, AllocationPhase::Commit);
    assert_eq!(reservation.mmproj_placement, MmprojPlacement::CpuOffload);
    assert_eq!(
        reservation.gpu_overflow_avoided_bytes,
        200 * MIB,
        "Fit phase must catch the exact 200 MiB overflow before vkAllocateMemory OOMs"
    );
    assert_eq!(
        reservation.gpu_committed_bytes,
        1950 * MIB,
        "1.6 GiB + 0.35 GiB = 1.95 GiB (1950 MiB) <= 2.4 GiB (2400 MiB)"
    );
    assert_eq!(reservation.cpu_offloaded_bytes, 650 * MIB);
}
