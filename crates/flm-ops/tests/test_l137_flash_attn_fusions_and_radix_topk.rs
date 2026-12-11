// verification-level: V5
//! Integration tests for `L137.A.2` (`docs/design/llama_cpp_parity.md` §2.4, §2.5, §8.5):
//! - CoopMat-tiled `FlashAttention` prefill (`Br = 16`, `Bc = 16`) and causal block-mask skipping
//! - Fused `Add + RMSNorm` and Gemma `(1.0 + w)` unit-offset `RMSNorm` (`rms_norm_unit_offset`)
//! - `GluKind` variants (`SwiGlu`, `GeGlu`, `GeGluErf`, `GeGluQuick`, `SwiGluOai`, `SwiGluClamp`)
//! - 4-pass 8-bit radix-select MoE top-$k$ for $E \in \{256, 512\}$ and $k \in \{6, 8\}$
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_common::{DType, Shape};
use flm_ops::{
    CpuDevice, GpuTensor, KernelRegistry,
    kernels::{
        AttentionGqaParams, COOPMAT_FA_MIN_SEQ_LEN, COOPMAT_FA_TILE_BC, COOPMAT_FA_TILE_BR,
        CausalTileMask, DEFAULT_SWIGLU_OAI_ALPHA, DEFAULT_SWIGLU_OAI_LIMIT, GluKind,
        MASK_OPT_ALL_MASKED, MASK_OPT_UNMASKED, QUICK_GELU_ALPHA,
        attention_gqa::{GqaParams, gqa_prefill_cpu},
        attention_gqa_coopmat_cpu, attention_gqa_coopmat_gpu, attention_gqa_coopmat_stats_cpu,
        compile_attention_gqa_coopmat_kernel, compile_fused_add_rms_norm_kernel,
        elementwise::{add_cpu, erf_approx},
        flash_attn_mask_opt, float_to_sortable_u32, fused_add_rms_norm_cpu, fused_add_rms_norm_gpu,
        fused_add_rms_norm_unit_offset_cpu, glu_cpu, glu_down_proj_cpu, glu_eval_scalar, glu_gpu,
        glu_inplace_cpu, moe_topk_bitonic_select_cpu, moe_topk_radix_select_cpu,
        moe_topk_select_probs_cpu,
        norm::rmsnorm_cpu,
        rms_norm_unit_offset_cpu, rms_norm_unit_offset_gpu,
        router::router_softmax_topk_cpu,
        sortable_u32_to_float,
    },
};

fn det_val(idx: usize, salt: u32) -> f32 {
    let x = u32::try_from(idx)
        .expect("idx fits u32")
        .wrapping_mul(1_664_525)
        .wrapping_add(0x3c6e_f35f ^ salt);
    let centered = f32::from(u16::try_from(x & 0xFFFF).expect("fits u16")) - 32_768.0_f32;
    centered / 32_768.0_f32
}

#[test]
fn test_flash_attn_coopmat_prefill_parity() {
    let seq_len = 128usize;
    let num_heads = 16usize;
    let num_kv_heads = 4usize;
    let head_dim = 128usize;
    assert!(seq_len >= COOPMAT_FA_MIN_SEQ_LEN as usize);

    let q_len = seq_len * num_heads * head_dim;
    let kv_len = seq_len * num_kv_heads * head_dim;
    let q: Vec<f32> = (0..q_len).map(|i| det_val(i, 0xA1) * 0.5).collect();
    let k: Vec<f32> = (0..kv_len).map(|i| det_val(i, 0xB2) * 0.5).collect();
    let v: Vec<f32> = (0..kv_len).map(|i| det_val(i, 0xC3) * 0.5).collect();

    let scale = 1.0f32 / f32::from(u16::try_from(head_dim).expect("head_dim fits u16")).sqrt();
    let gqa_params = GqaParams {
        seq_len: u32::try_from(seq_len).expect("seq_len u32"),
        num_heads: u32::try_from(num_heads).expect("num_heads u32"),
        num_kv_heads: u32::try_from(num_kv_heads).expect("num_kv_heads u32"),
        head_dim: u32::try_from(head_dim).expect("head_dim u32"),
        scale,
        softcap: 0.0,
        sliding_window: 0,
    };

    let mut ref_out = vec![0.0f32; q_len];
    gqa_prefill_cpu(&q, &k, &v, &gqa_params, &mut ref_out).expect("reference prefill");

    let coop_params =
        AttentionGqaParams::from_gqa(gqa_params, MASK_OPT_ALL_MASKED | MASK_OPT_UNMASKED);
    let mut coop_out = vec![0.0f32; q_len];
    attention_gqa_coopmat_cpu(&q, &k, &v, &coop_params, &mut coop_out)
        .expect("coopmat prefill cpu");

    let max_abs_err = ref_out
        .iter()
        .zip(coop_out.iter())
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_abs_err < 1e-4,
        "CoopMat FlashAttention prefill max_abs_err {max_abs_err} exceeded 1e-4"
    );

    // Also verify shader compilation & dispatch on WgpuDevice when available.
    match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(wgpu_dev) => {
            let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(wgpu_dev);
            let kernel =
                compile_attention_gqa_coopmat_kernel(dev.as_ref()).expect("compile coopmat shader");
            let q_gpu = GpuTensor::from_f32(
                Arc::clone(&dev),
                Shape::from([seq_len, num_heads * head_dim]),
                &q,
            )
            .expect("q_gpu");
            let k_gpu = GpuTensor::from_f32(
                Arc::clone(&dev),
                Shape::from([seq_len, num_kv_heads * head_dim]),
                &k,
            )
            .expect("k_gpu");
            let v_gpu = GpuTensor::from_f32(
                Arc::clone(&dev),
                Shape::from([seq_len, num_kv_heads * head_dim]),
                &v,
            )
            .expect("v_gpu");
            let out_gpu = GpuTensor::alloc_f32(
                Arc::clone(&dev),
                Shape::from([seq_len, num_heads * head_dim]),
            )
            .expect("out_gpu");
            attention_gqa_coopmat_gpu(
                kernel.as_ref(),
                &q_gpu,
                &k_gpu,
                &v_gpu,
                &out_gpu,
                coop_params,
            )
            .expect("dispatch coopmat gpu");
            let gpu_vec = out_gpu.read_f32().expect("readback coopmat gpu");
            let gpu_err = ref_out
                .iter()
                .zip(gpu_vec.iter())
                .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
            assert!(
                gpu_err < 1e-4,
                "GPU CoopMat FlashAttention max_abs_err {gpu_err} exceeded 1e-4"
            );
        }
        Err(err) => {
            tracing::warn!(
                ?err,
                "WgpuDevice unavailable; skipping GPU CoopMat dispatch check"
            );
        }
    }
}

#[test]
fn test_flash_attn_causal_block_mask_skip() {
    let seq_len = 128u32;
    let br = COOPMAT_FA_TILE_BR;
    let bc = COOPMAT_FA_TILE_BC;
    let num_tiles = seq_len.div_euclid(br); // 8x8 = 64 tiles

    let mut all_masked = 0usize;
    let mut unmasked = 0usize;
    let mut partial = 0usize;
    for qt in 0..num_tiles {
        for kt in 0..num_tiles {
            match flash_attn_mask_opt(qt * br, kt * bc, br, bc, 0) {
                CausalTileMask::AllMasked => {
                    assert!(kt > qt, "Strictly upper-triangular tiles must be AllMasked");
                    all_masked += 1;
                }
                CausalTileMask::Unmasked => {
                    assert!(kt < qt, "Strictly lower-triangular tiles must be Unmasked");
                    unmasked += 1;
                }
                CausalTileMask::Partial => {
                    assert_eq!(
                        kt, qt,
                        "Diagonal tiles without sliding window must be Partial"
                    );
                    partial += 1;
                }
            }
        }
    }
    // For an 8x8 tile grid: 28 upper-triangular, 28 lower-triangular, 8 diagonal.
    assert_eq!(all_masked, 28);
    assert_eq!(unmasked, 28);
    assert_eq!(partial, 8);

    // Verify sliding-window tile skipping as well (window = 32 -> 2 tiles).
    assert_eq!(
        flash_attn_mask_opt(64, 0, br, bc, 32),
        CausalTileMask::AllMasked
    );

    // Compare full per-element masking (flags = 0) vs causal block-mask skipping (flags = ALL_MASKED | UNMASKED).
    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let s = seq_len as usize;
    let q: Vec<f32> = (0..s * num_heads * head_dim)
        .map(|i| det_val(i, 0x11))
        .collect();
    let k: Vec<f32> = (0..s * num_kv_heads * head_dim)
        .map(|i| det_val(i, 0x22))
        .collect();
    let v: Vec<f32> = (0..s * num_kv_heads * head_dim)
        .map(|i| det_val(i, 0x33))
        .collect();

    let base_gqa = GqaParams {
        seq_len,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        scale: 1.0 / f32::from(u16::try_from(head_dim).expect("head_dim fits u16")).sqrt(),
        softcap: 30.0,
        sliding_window: 48,
    };

    let params_no_skip = AttentionGqaParams::from_gqa(base_gqa, 0);
    let params_skip =
        AttentionGqaParams::from_gqa(base_gqa, MASK_OPT_ALL_MASKED | MASK_OPT_UNMASKED);

    let mut out_no_skip = vec![0.0f32; q.len()];
    let mut out_skip = vec![0.0f32; q.len()];
    let stats_no_skip =
        attention_gqa_coopmat_stats_cpu(&q, &k, &v, &params_no_skip, &mut out_no_skip)
            .expect("no_skip stats");
    let stats_skip = attention_gqa_coopmat_stats_cpu(&q, &k, &v, &params_skip, &mut out_skip)
        .expect("skip stats");

    assert_eq!(stats_no_skip.all_masked_skipped, 0);
    assert!(stats_skip.all_masked_skipped > 28);
    assert!(stats_skip.unmasked_evaluated > 0);
    assert_eq!(out_no_skip, out_skip);
}

#[test]
fn test_fused_add_rms_norm_and_unit_offset_parity() {
    let dim = 256usize;
    let eps = 1e-5f32;
    let residual_init: Vec<f32> = (0..dim).map(|i| det_val(i, 0x44)).collect();
    let delta: Vec<f32> = (0..dim).map(|i| det_val(i, 0x55) * 0.25).collect();
    let weight: Vec<f32> = (0..dim).map(|i| det_val(i, 0x66) * 0.5).collect();

    // 1. Sequential Add + standard RMSNorm vs fused_add_rms_norm_cpu and GPU
    let mut seq_res = vec![0.0f32; dim];
    let mut seq_norm = vec![0.0f32; dim];
    add_cpu(&residual_init, &delta, &mut seq_res);
    rmsnorm_cpu(&seq_res, &weight, eps, &mut seq_norm);

    let mut fused_res = residual_init.clone();
    let mut fused_norm = vec![0.0f32; dim];
    fused_add_rms_norm_cpu(&mut fused_res, &delta, &weight, eps, &mut fused_norm);

    for i in 0..dim {
        assert!((seq_res[i] - fused_res[i]).abs() < 1e-5);
        assert!((seq_norm[i] - fused_norm[i]).abs() < 1e-5);
    }

    let cpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());
    let fused_kernel =
        compile_fused_add_rms_norm_kernel(cpu_dev.as_ref(), DType::F32).expect("compile fused");
    let res_gpu = GpuTensor::from_f32(Arc::clone(&cpu_dev), Shape::from([dim]), &residual_init)
        .expect("res_gpu");
    let delta_gpu =
        GpuTensor::from_f32(Arc::clone(&cpu_dev), Shape::from([dim]), &delta).expect("delta");
    let weight_gpu =
        GpuTensor::from_f32(Arc::clone(&cpu_dev), Shape::from([dim]), &weight).expect("weight");
    let norm_gpu = GpuTensor::alloc_f32(Arc::clone(&cpu_dev), Shape::from([dim])).expect("norm");

    fused_add_rms_norm_gpu(
        fused_kernel.as_ref(),
        &res_gpu,
        &delta_gpu,
        &weight_gpu,
        &norm_gpu,
        eps,
    )
    .expect("fused_add_rms_norm_gpu");

    let gpu_res_out = res_gpu.read_f32().expect("res readback");
    let gpu_norm_out = norm_gpu.read_f32().expect("norm readback");
    for i in 0..dim {
        assert!((seq_res[i] - gpu_res_out[i]).abs() < 1e-5);
        assert!((seq_norm[i] - gpu_norm_out[i]).abs() < 1e-5);
    }

    // 2. Gemma (1.0 + w) unit-offset RMSNorm parity
    let weight_plus_one: Vec<f32> = weight.iter().map(|&w| 1.0 + w).collect();
    let mut expected_gemma = vec![0.0f32; dim];
    rmsnorm_cpu(&seq_res, &weight_plus_one, eps, &mut expected_gemma);

    let mut unit_offset_out = vec![0.0f32; dim];
    rms_norm_unit_offset_cpu(&seq_res, &weight, eps, &mut unit_offset_out);
    for i in 0..dim {
        assert!((expected_gemma[i] - unit_offset_out[i]).abs() < 1e-5);
    }

    let mut fused_gemma_res = residual_init;
    let mut fused_gemma_out = vec![0.0f32; dim];
    fused_add_rms_norm_unit_offset_cpu(
        &mut fused_gemma_res,
        &delta,
        &weight,
        eps,
        &mut fused_gemma_out,
    );
    for i in 0..dim {
        assert!((seq_res[i] - fused_gemma_res[i]).abs() < 1e-5);
        assert!((expected_gemma[i] - fused_gemma_out[i]).abs() < 1e-5);
    }

    let registry = KernelRegistry::new(Arc::clone(&cpu_dev)).expect("registry");
    let gemma_kernel = &registry.rmsnorm_gemma;
    let x_gemma_gpu =
        GpuTensor::from_f32(Arc::clone(&cpu_dev), Shape::from([dim]), &seq_res).expect("x");
    let out_gemma_gpu =
        GpuTensor::alloc_f32(Arc::clone(&cpu_dev), Shape::from([dim])).expect("out");
    rms_norm_unit_offset_gpu(
        gemma_kernel.as_ref(),
        &x_gemma_gpu,
        &weight_gpu,
        &out_gemma_gpu,
        eps,
    )
    .expect("rms_norm_unit_offset_gpu");
    let gemma_gpu_vec = out_gemma_gpu.read_f32().expect("gemma readback");
    for i in 0..dim {
        assert!((expected_gemma[i] - gemma_gpu_vec[i]).abs() < 1e-5);
    }
}

#[test]
fn test_glu_variants_oai_quick_clamp_parity() {
    let n = 64usize;
    let gate: Vec<f32> = (0..n).map(|i| det_val(i, 0x77) * 10.0).collect();
    let up: Vec<f32> = (0..n).map(|i| det_val(i, 0x88) * 10.0).collect();

    let alpha = DEFAULT_SWIGLU_OAI_ALPHA;
    let limit = DEFAULT_SWIGLU_OAI_LIMIT;
    let clamp_min = -1.5f32;
    let clamp_max = 2.25f32;

    let variants = [
        GluKind::SwiGlu,
        GluKind::GeGlu,
        GluKind::GeGluErf,
        GluKind::GeGluQuick,
        GluKind::SwiGluOai { alpha, limit },
        GluKind::SwiGluClamp {
            min: clamp_min,
            max: clamp_max,
        },
    ];

    let cpu_dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(CpuDevice::new());
    let registry = KernelRegistry::new(Arc::clone(&cpu_dev)).expect("registry");
    let swiglu_kernel = &registry.swiglu;

    for kind in variants {
        let mut out = vec![0.0f32; n];
        glu_cpu(kind, &gate, &up, &mut out).expect("glu_cpu");

        let mut inplace = gate.clone();
        glu_inplace_cpu(kind, &mut inplace, &up).expect("glu_inplace_cpu");
        assert_eq!(out, inplace);

        for i in 0..n {
            let g = gate[i];
            let u = up[i];
            let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
            let expected = match kind {
                GluKind::SwiGlu => (g * sig(g)) * u,
                GluKind::GeGlu => {
                    let inner = 0.797_884_6f32 * (g + 0.044_715f32 * g * g * g);
                    0.5f32 * g * (1.0f32 + inner.tanh()) * u
                }
                GluKind::GeGluErf => {
                    0.5f32 * g * (1.0f32 + erf_approx(g * std::f32::consts::FRAC_1_SQRT_2)) * u
                }
                GluKind::GeGluQuick => g * sig(QUICK_GELU_ALPHA * g) * u,
                GluKind::SwiGluOai { alpha, limit } => {
                    let gc = g.min(limit);
                    let uc = u.max(-limit).min(limit);
                    gc * sig(alpha * gc) * (uc + 1.0f32)
                }
                GluKind::SwiGluClamp { min, max } => ((g * sig(g)) * u).max(min).min(max),
            };
            assert!(
                (out[i] - expected).abs() < 1e-5,
                "kind {kind:?} mismatch at {i}: got {}, expected {expected}",
                out[i]
            );
            assert!((glu_eval_scalar(kind, g, u) - out[i]).abs() < 1e-5);
            assert!((kind.eval_scalar(g, u) - out[i]).abs() < 1e-5);
        }

        // Verify GPU helper parity
        let g_gpu =
            GpuTensor::from_f32(Arc::clone(&cpu_dev), Shape::from([n]), &gate).expect("g_gpu");
        let u_gpu =
            GpuTensor::from_f32(Arc::clone(&cpu_dev), Shape::from([n]), &up).expect("u_gpu");
        let o_gpu = GpuTensor::alloc_f32(Arc::clone(&cpu_dev), Shape::from([n])).expect("o_gpu");
        glu_gpu(swiglu_kernel.as_ref(), kind, &g_gpu, &u_gpu, &o_gpu).expect("glu_gpu");
        let o_vec = o_gpu.read_f32().expect("readback");
        for i in 0..n {
            assert!((out[i] - o_vec[i]).abs() < 1e-5);
        }
    }

    // Verify fused glu_down_proj_cpu
    let hidden_dim = 8usize;
    let down_w: Vec<f32> = (0..hidden_dim * n)
        .map(|i| det_val(i, 0x99) * 0.1)
        .collect();
    let mut down_out = vec![0.0f32; hidden_dim];
    glu_down_proj_cpu(
        GluKind::SwiGluOai { alpha, limit },
        &gate,
        &up,
        &down_w,
        hidden_dim,
        n,
        &mut down_out,
    )
    .expect("glu_down_proj_cpu");
    assert!(down_out.iter().all(|v| v.is_finite() && v.abs() > 0.0));
}

#[test]
fn test_radix_select_moe_topk_256_512_experts() {
    // Round-trip sortable key check across negative, zero, subnormal, and positive values
    let edge_floats = [
        -1e30f32,
        -1.0,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        f32::from_bits(2),
        1.0,
        1e30,
    ];
    for window in edge_floats.windows(2) {
        let a = window[0];
        let b = window[1];
        let ka = float_to_sortable_u32(a);
        let kb = float_to_sortable_u32(b);
        if (a.to_bits().trailing_zeros() >= 31) && (b.to_bits().trailing_zeros() >= 31) {
            assert_eq!(ka, kb);
        } else {
            assert!(ka < kb, "expected sortable({a}) < sortable({b})");
        }
        assert_eq!(
            sortable_u32_to_float(ka).to_bits(),
            if a.to_bits().trailing_zeros() >= 31 {
                0
            } else {
                a.to_bits()
            }
        );
    }

    for &num_experts in &[256usize, 512usize] {
        for &top_k in &[6usize, 8usize] {
            // Case 1: mixed negative, positive, subnormal, and exact ties
            let mut logits = Vec::with_capacity(num_experts);
            for i in 0..num_experts {
                let i_u32 = u32::try_from(i + 1).expect("i fits u32");
                let v = match i % 16 {
                    0 => -12.5 - f32::from(u16::try_from(i).expect("i fits u16")) * 0.01,
                    1 => f32::from_bits(i_u32), // positive subnormal
                    2 => f32::from_bits(0x8000_0000 | i_u32), // negative subnormal
                    3 | 7 | 11 => 4.25,         // exact high ties
                    _ => det_val(i, 0xDEAD_BEEF) * 5.0 - 2.5,
                };
                logits.push(v);
            }

            // Full O(E log E) sort reference with ascending expert index tie-break
            let mut sorted_ref: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            sorted_ref.sort_by(|&(ia, va), &(ib, vb)| {
                let ka = float_to_sortable_u32(va);
                let kb = float_to_sortable_u32(vb);
                kb.cmp(&ka).then_with(|| ia.cmp(&ib))
            });

            let mut radix_indices = vec![0u32; top_k];
            let mut radix_weights = vec![0.0f32; top_k];
            moe_topk_radix_select_cpu(&logits, top_k, &mut radix_indices, &mut radix_weights);

            for r in 0..top_k {
                let expected_idx = u32::try_from(sorted_ref[r].0).expect("idx u32");
                let expected_val = sorted_ref[r].1;
                assert_eq!(
                    radix_indices[r], expected_idx,
                    "E={num_experts}, k={top_k}, rank={r}: index mismatch"
                );
                assert_eq!(
                    radix_weights[r].to_bits(),
                    expected_val.to_bits(),
                    "E={num_experts}, k={top_k}, rank={r}: weight mismatch"
                );
            }

            // Also verify dispatcher and router_softmax_topk_cpu
            let mut disp_indices = vec![0u32; top_k];
            let mut disp_weights = vec![0.0f32; top_k];
            moe_topk_select_probs_cpu(&logits, top_k, &mut disp_indices, &mut disp_weights);
            assert_eq!(disp_indices, radix_indices);
            assert_eq!(disp_weights, radix_weights);

            let mut router_indices = vec![0u32; top_k];
            let mut router_weights = vec![0.0f32; top_k];
            router_softmax_topk_cpu(
                &logits,
                top_k,
                true,
                &mut router_indices,
                &mut router_weights,
            );
            assert_eq!(router_indices, radix_indices);
            let weight_sum: f32 = router_weights.iter().sum();
            assert!((weight_sum - 1.0).abs() < 1e-5);
        }
    }

    // Also verify bitonic top-k for E = 128 matches radix select
    let scores_128: Vec<f32> = (0..128).map(|i| det_val(i, 0x1234)).collect();
    let mut bitonic_idx = [0u32; 8];
    let mut bitonic_w = [0.0f32; 8];
    let mut radix_idx = [0u32; 8];
    let mut radix_w = [0.0f32; 8];
    moe_topk_bitonic_select_cpu(&scores_128, 8, &mut bitonic_idx, &mut bitonic_w);
    moe_topk_radix_select_cpu(&scores_128, 8, &mut radix_idx, &mut radix_w);
    assert_eq!(bitonic_idx, radix_idx);
    assert_eq!(bitonic_w.map(f32::to_bits), radix_w.map(f32::to_bits));
}
