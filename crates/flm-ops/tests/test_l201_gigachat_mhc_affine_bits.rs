// verification-level: V2
//! `Track L201` multi-backend (`vulkan`, `wgpu-default`, `wgpu-checked`) and dual-path
//! (`SUBGROUP = false` and `SUBGROUP = true`) GPU vs CPU parity tests for:
//! - `norm_lowrank_gated` (`GigaChat4` `GatedNorm` at `dim = 2560` and `dim = 512`, `rank = 16`, `batch = 1 | 3`)
//! - `clamped_swiglu` (`limit = 10.0` hitting both bounds + `limit = 0.0` unclamped)
//! - `mul_sigmoid` (`dim = 4096` + non-aligned tail)
//! - `mhc_stream_mix` (`4`-stream `Sinkhorn-Knopp` doubly-stochastic `PreRead` & `ResPostWrite`)
//! - `qmv_affine_bits`, `gather_qmv_affine_bits`, and `swiglu_down_affine_bits` across
//!   `bits in {2, 3, 5, 6}` with both `BF16` and `F16` scales/biases (plus multi-bank windowing).

#![forbid(unsafe_code)]

mod l201_gigachat_support;

use std::sync::Arc;

use flm_ops::kernels::{
    affine_bits::{
        GatherQmvAffineBitsBindings, MoeAffineBitsDims, QmvAffineBitsBindings, QmvAffineBitsDims,
        SwigluDownAffineBitsBindings, affine_bits_dispatch_grid,
        compile_gather_qmv_affine_bits_kernel, compile_qmv_affine_bits_kernel,
        compile_swiglu_down_affine_bits_kernel, device_supports_affine_bits_subgroups,
        gather_qmv_affine_bits_cpu, qmv_affine_bits_batch_cpu, record_gather_qmv_affine_bits,
        record_qmv_affine_bits, record_swiglu_down_affine_bits, swiglu_down_affine_bits_cpu,
    },
    norm_lowrank_gated::{
        ClampGateUpBindings, ClampedSwigluBindings, LOWRANK_GATED_NORM_MAX_RANK,
        LowRankGateWeightLayout, LowRankGatedNormBindings, LowRankGatedNormParams,
        MHC_DEFAULT_SINKHORN_ITERS, MhcMixMode, MhcStreamMixBindings, MulSigmoidBindings,
        clamp_gate_up_cpu, clamped_swiglu_cpu, clamped_swiglu_scalar, compile_clamp_gate_up_kernel,
        compile_clamped_swiglu_kernel, compile_mhc_stream_mix_kernel, compile_mul_sigmoid_kernel,
        compile_norm_lowrank_gated_kernel, compile_norm_lowrank_gated_with_layout,
        device_supports_lowrank_norm_subgroups, mhc_pack_coeffs, mhc_pre_read_cpu,
        mhc_res_post_write_cpu, mhc_sinkhorn_project_cpu, mul_sigmoid_cpu,
        pack_lowrank_gate_bf16x2, record_clamp_gate_up, record_clamped_swiglu,
        record_mhc_stream_mix, record_mul_sigmoid, record_norm_lowrank_gated,
        record_norm_lowrank_gated_with_layout, rmsnorm_lowrank_gated_batch_cpu,
        rmsnorm_lowrank_gated_cpu, transpose_lowrank_gate_down,
    },
};
use flm_quant::{AffineSubByteBits, quantize_affine_bits_with_scale_dtype};
use gpu_compute::{BindingSlice, ComputeDevice};
use l201_gigachat_support::{
    DetRng, SENTINEL_F32, TestResult, assert_close, collect_all_devices, round_bf16_vec,
    run_stream, stack_experts_packed, subgroup_modes, tf32, tf32_sentinel, tu32,
};

const ELEMENTWISE_TOL: f32 = 1.0e-5_f32;
const PARITY_TOL: f32 = 1.0e-3_f32;
const SINKHORN_TOL: f32 = 1.0e-5_f32;
const RMS_EPS: f32 = 1.0e-6_f32;
const GIGACHAT_DIM_LARGE: usize = 2560;
const GIGACHAT_DIM_UNCACHED: usize = 3200;
const GIGACHAT_DIM_SMALL: usize = 512;
const GIGACHAT_DIM_ODD: usize = 17;
const GIGACHAT_DIM_MID: usize = 300;
const GIGACHAT_RANK: usize = 16;
const GIGACHAT_BATCH: usize = 3;
const SWIGLU_CLAMP_LIMIT: f32 = 10.0_f32;
const SWIGLU_TEST_LEN: usize = 1037;
const MUL_SIGMOID_DIM: usize = 4096;
const MHC_STREAMS: usize = 4;
const MHC_DIM_MAIN: usize = 512;
const MHC_DIM_TAIL: usize = 300;
const AFFINE_GROUP_64: usize = 64;
const AFFINE_GROUP_32: usize = 32;
const AFFINE_GROUP_128: usize = 128;
const AFFINE_DENSE_OUT: usize = 17;
const AFFINE_DENSE_IN: usize = 192;
const AFFINE_DENSE_BATCH: usize = 3;
const AFFINE_MOE_EXPERTS: usize = 6;
const AFFINE_MOE_OUT: usize = 21;
const AFFINE_MOE_IN: usize = 192;
const AFFINE_MOE_SLOTS: [u32; 4] = [5, 0, 3, 2];

fn run_lowrank_case(
    dev_label: &str,
    dev: &Arc<dyn ComputeDevice>,
    dim: usize,
    rank: usize,
    batch: usize,
    seed: u64,
) -> TestResult {
    let mut rng = DetRng::new(seed);
    let x = rng.vec_f32(batch * dim, 1.25_f32);
    let weight: Vec<f32> = rng
        .vec_f32(dim, 0.35_f32)
        .into_iter()
        .map(|v| 1.0_f32 + v)
        .collect();
    let gate_up = round_bf16_vec(&rng.vec_f32(rank * dim, 0.08_f32));
    let gate_down = round_bf16_vec(&rng.vec_f32(dim * rank, 0.25_f32));
    let gate_down_t = transpose_lowrank_gate_down(&gate_down, dim, rank)?;
    let params = LowRankGatedNormParams {
        hidden_dim: u32::try_from(dim)?,
        rank: u32::try_from(rank)?,
        eps: RMS_EPS,
        gating_weight: 1.75_f32,
    };

    let mut want = vec![0.0_f32; batch * dim];
    if batch == 1 {
        rmsnorm_lowrank_gated_cpu(&x, &weight, &gate_up, &gate_down, params, &mut want)?;
    } else {
        rmsnorm_lowrank_gated_batch_cpu(&x, &weight, &gate_up, &gate_down, params, &mut want)?;
    }

    let x_gpu = tf32(dev, &x)?;
    let w_gpu = tf32(dev, &weight)?;
    let up_f32_gpu = tf32(dev, &gate_up)?;
    let down_row_gpu = tf32(dev, &gate_down)?;
    let down_t_gpu = tf32(dev, &gate_down_t)?;
    let bf16_pair = if dim.is_multiple_of(2) {
        Some((
            tu32(dev, &pack_lowrank_gate_bf16x2(&gate_up)?)?,
            tu32(dev, &pack_lowrank_gate_bf16x2(&gate_down_t)?)?,
        ))
    } else {
        None
    };

    let mut layouts = vec![
        LowRankGateWeightLayout::RowMajorF32,
        LowRankGateWeightLayout::TransposedF32,
    ];
    if bf16_pair.is_some() {
        layouts.push(LowRankGateWeightLayout::TransposedBf16x2);
    }

    for layout in layouts {
        for sg in subgroup_modes(device_supports_lowrank_norm_subgroups(dev.as_ref())) {
            let out_gpu = tf32_sentinel(dev, batch * dim)?;
            let kernel = if layout == LowRankGateWeightLayout::RowMajorF32 {
                compile_norm_lowrank_gated_kernel(dev.as_ref(), Some(sg))?
            } else {
                compile_norm_lowrank_gated_with_layout(dev.as_ref(), layout, Some(sg))?
            };
            let (in_gate_up, in_gate_down): (&dyn gpu_compute::Binding, &dyn gpu_compute::Binding) =
                match (layout, bf16_pair.as_ref()) {
                    (LowRankGateWeightLayout::RowMajorF32, _) => (&up_f32_gpu, &down_row_gpu),
                    (LowRankGateWeightLayout::TransposedF32, _) => (&up_f32_gpu, &down_t_gpu),
                    (LowRankGateWeightLayout::TransposedBf16x2, Some((up_b, dn_b))) => (up_b, dn_b),
                    (LowRankGateWeightLayout::TransposedBf16x2, None) => {
                        return Err("missing BF16x2 lowrank gate tensors".into());
                    }
                };
            let bindings = LowRankGatedNormBindings {
                in_x: &x_gpu,
                in_weight: &w_gpu,
                in_gate_up,
                in_gate_down,
                out_y: &out_gpu,
            };
            run_stream(dev, |stream| {
                if layout == LowRankGateWeightLayout::RowMajorF32 {
                    record_norm_lowrank_gated(stream, kernel.as_ref(), &bindings, batch, params)
                } else {
                    record_norm_lowrank_gated_with_layout(
                        stream,
                        kernel.as_ref(),
                        &bindings,
                        batch,
                        params,
                        layout,
                    )
                }
            })?;
            let got = out_gpu.read_f32()?;
            let tag = format!(
                "{dev_label}:norm_lowrank_gated layout={layout:?} dim={dim} rank={rank} batch={batch} sg={sg}"
            );
            assert_close(&tag, &got, &want, ELEMENTWISE_TOL)?;
        }
    }
    Ok(())
}

#[test]
fn l201_norm_lowrank_gated_gpu_parity() -> TestResult {
    let devices = collect_all_devices()?;
    for (label, dev) in &devices {
        for (dim, rank, batch, seed) in [
            (GIGACHAT_DIM_ODD, 1, 1, 0x1000),
            (GIGACHAT_DIM_ODD, GIGACHAT_RANK, 2, 0x1001),
            (GIGACHAT_DIM_MID, 1, 1, 0x1002),
            (GIGACHAT_DIM_MID, LOWRANK_GATED_NORM_MAX_RANK, 2, 0x1003),
            (GIGACHAT_DIM_SMALL, GIGACHAT_RANK, GIGACHAT_BATCH, 0x1004),
            (GIGACHAT_DIM_LARGE, GIGACHAT_RANK, 1, 0x1005),
            (GIGACHAT_DIM_LARGE, LOWRANK_GATED_NORM_MAX_RANK, 1, 0x1006),
            (GIGACHAT_DIM_UNCACHED, GIGACHAT_RANK, 2, 0x1007),
            (
                GIGACHAT_DIM_UNCACHED,
                LOWRANK_GATED_NORM_MAX_RANK,
                1,
                0x1008,
            ),
        ] {
            run_lowrank_case(label, dev, dim, rank, batch, seed)?;
        }
        // Reject in-place aliasing of out_y == in_x loudly.
        let alias_buf = tf32(dev, &[1.0_f32; 32])?;
        let proj_buf = tf32(dev, &[0.1_f32; 64])?;
        let k = compile_norm_lowrank_gated_kernel(dev.as_ref(), Some(false))?;
        let bad_alias = run_stream(dev, |stream| {
            record_norm_lowrank_gated(
                stream,
                k.as_ref(),
                &LowRankGatedNormBindings {
                    in_x: &alias_buf,
                    in_weight: &alias_buf,
                    in_gate_up: &proj_buf,
                    in_gate_down: &proj_buf,
                    out_y: &alias_buf,
                },
                1,
                LowRankGatedNormParams {
                    hidden_dim: 32,
                    rank: 2,
                    eps: RMS_EPS,
                    gating_weight: 1.0,
                },
            )
        });
        assert!(
            bad_alias.is_err(),
            "{label}: must reject in_x/out_y aliasing"
        );
    }

    // Negative validation: reject rank 0, rank > 64, and eps <= 0.0 loudly.
    let mut bad_out = vec![0.0_f32; 64];
    let dummy = vec![1.0_f32; 64];
    for (rank, eps) in [
        (0u32, RMS_EPS),
        (65u32, RMS_EPS),
        (2u32, 0.0_f32),
        (2u32, -1e-6),
    ] {
        let p = LowRankGatedNormParams {
            hidden_dim: 64,
            rank,
            eps,
            gating_weight: 1.0_f32,
        };
        let proj = vec![0.0_f32; 64 * (rank as usize)];
        assert!(rmsnorm_lowrank_gated_cpu(&dummy, &dummy, &proj, &proj, p, &mut bad_out).is_err());
    }
    Ok(())
}

fn verify_swiglu_and_cgu_nan_propagation(
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
    sw_kernel: &dyn gpu_compute::ComputeKernel,
    cgu_kernel: &dyn gpu_compute::ComputeKernel,
) -> TestResult {
    let nan_gate_in = tf32(dev, &[f32::NAN, 2.0_f32, -200.0_f32, 3.0_f32])?;
    let nan_up_in = tf32(dev, &[1.5_f32, f32::NAN, f32::NAN, 4.0_f32])?;
    let nan_sw_out = tf32_sentinel(dev, 4)?;
    let nan_out_gate = tf32_sentinel(dev, 4)?;
    let nan_out_up = tf32_sentinel(dev, 4)?;
    run_stream(dev, |stream| {
        record_clamped_swiglu(
            stream,
            sw_kernel,
            &ClampedSwigluBindings {
                in_gate: &nan_gate_in,
                in_up: &nan_up_in,
                out_y: &nan_sw_out,
            },
            4,
            SWIGLU_CLAMP_LIMIT,
        )?;
        record_clamp_gate_up(
            stream,
            cgu_kernel,
            &ClampGateUpBindings {
                in_gate: &nan_gate_in,
                in_up: &nan_up_in,
                out_gate: &nan_out_gate,
                out_up: &nan_out_up,
            },
            4,
            SWIGLU_CLAMP_LIMIT,
        )
    })?;
    let sw_nan_v = nan_sw_out.read_f32()?;
    let [s0, s1, s2, s3] = sw_nan_v.as_slice() else {
        return Err(format!("{label}: expected 4 clamped_swiglu NaN outputs").into());
    };
    assert!(
        s0.is_nan() && s1.is_nan() && s2.is_nan(),
        "{label}: clamped_swiglu swallowed NaN: {sw_nan_v:?}"
    );
    assert!(s3.is_finite());
    let (gate_nan_out, up_nan_out) = (nan_out_gate.read_f32()?, nan_out_up.read_f32()?);
    let [g0, ..] = gate_nan_out.as_slice() else {
        return Err(format!("{label}: empty clamp_gate_up gate outputs").into());
    };
    let [_, u1, u2, ..] = up_nan_out.as_slice() else {
        return Err(format!("{label}: expected >= 3 clamp_gate_up up outputs").into());
    };
    assert!(
        g0.is_nan() && u1.is_nan() && u2.is_nan(),
        "{label}: clamp_gate_up swallowed NaN: g={gate_nan_out:?} u={up_nan_out:?}"
    );
    Ok(())
}

#[test]
fn l201_clamped_swiglu_and_mul_sigmoid_gpu_parity() -> TestResult {
    let mut rng = DetRng::new(0x2001);
    let mut gate = rng.vec_f32(SWIGLU_TEST_LEN, 18.0_f32);
    let mut up = rng.vec_f32(SWIGLU_TEST_LEN, 18.0_f32);
    // Explicitly force all boundary branches: +upper gate, -negative unclamped gate, +/- up clamp, deep negative gate.
    gate[0] = 25.0_f32;
    up[0] = 22.0_f32;
    gate[1] = -25.0_f32;
    up[1] = -22.0_f32;
    gate[2] = 10.0_f32;
    up[2] = -14.5_f32;
    gate[3] = -120.0_f32;
    up[3] = 19.0_f32;
    gate[4] = 14.0_f32;
    up[4] = 15.0_f32;

    let mut want_clamped = vec![0.0_f32; SWIGLU_TEST_LEN];
    let mut want_unclamped = vec![0.0_f32; SWIGLU_TEST_LEN];
    clamped_swiglu_cpu(&gate, &up, SWIGLU_CLAMP_LIMIT, &mut want_clamped)?;
    clamped_swiglu_cpu(&gate, &up, 0.0_f32, &mut want_unclamped)?;
    // Verify gate/up clamping actually changed extreme element 0 and element 4.
    assert!((want_clamped[0] - want_unclamped[0]).abs() > 100.0_f32);
    assert!((want_clamped[4] - want_unclamped[4]).abs() > 50.0_f32);

    let ms_x = rng.vec_f32(MUL_SIGMOID_DIM, 2.0_f32);
    let ms_gate = rng.vec_f32(MUL_SIGMOID_DIM, 8.0_f32);
    let mut want_ms_unit = vec![0.0_f32; MUL_SIGMOID_DIM];
    let mut want_ms_scaled = vec![0.0_f32; MUL_SIGMOID_DIM];
    mul_sigmoid_cpu(&ms_x, &ms_gate, 1.0_f32, &mut want_ms_unit)?;
    mul_sigmoid_cpu(&ms_x, &ms_gate, 0.75_f32, &mut want_ms_scaled)?;

    assert!(clamped_swiglu_scalar(f32::NAN, 1.0, SWIGLU_CLAMP_LIMIT).is_nan());
    assert!(clamped_swiglu_scalar(1.0, f32::NAN, SWIGLU_CLAMP_LIMIT).is_nan());
    assert!(clamped_swiglu_scalar(-200.0, f32::NAN, SWIGLU_CLAMP_LIMIT).is_nan());

    let mut want_gate_clamped = vec![0.0_f32; SWIGLU_TEST_LEN];
    let mut want_up_clamped = vec![0.0_f32; SWIGLU_TEST_LEN];
    let mut want_gate_open = vec![0.0_f32; SWIGLU_TEST_LEN];
    let mut want_up_open = vec![0.0_f32; SWIGLU_TEST_LEN];
    clamp_gate_up_cpu(
        &gate,
        &up,
        SWIGLU_CLAMP_LIMIT,
        &mut want_gate_clamped,
        &mut want_up_clamped,
    )?;
    clamp_gate_up_cpu(&gate, &up, 0.0_f32, &mut want_gate_open, &mut want_up_open)?;

    let all_devices = collect_all_devices()?;
    for (label, dev) in &all_devices {
        let sw_kernel = compile_clamped_swiglu_kernel(dev.as_ref())?;
        let cgu_kernel = compile_clamp_gate_up_kernel(dev.as_ref())?;
        let g_gpu = tf32(dev, &gate)?;
        let u_gpu = tf32(dev, &up)?;
        for (limit, want, suffix) in [
            (SWIGLU_CLAMP_LIMIT, &want_clamped, "limit10"),
            (0.0_f32, &want_unclamped, "limit0"),
        ] {
            let out_gpu = tf32_sentinel(dev, SWIGLU_TEST_LEN)?;
            let sw_bindings = ClampedSwigluBindings {
                in_gate: &g_gpu,
                in_up: &u_gpu,
                out_y: &out_gpu,
            };
            run_stream(dev, |stream| {
                record_clamped_swiglu(
                    stream,
                    sw_kernel.as_ref(),
                    &sw_bindings,
                    SWIGLU_TEST_LEN,
                    limit,
                )
            })?;
            let got = out_gpu.read_f32()?;
            assert_close(
                &format!("{label}:clamped_swiglu:{suffix}"),
                &got,
                want,
                ELEMENTWISE_TOL,
            )?;
        }

        // GPU/CPU parity + aliasing rejection for `clamp_gate_up_kernel`.
        for (limit, want_g, want_u, suffix) in [
            (
                SWIGLU_CLAMP_LIMIT,
                &want_gate_clamped,
                &want_up_clamped,
                "lim10",
            ),
            (0.0_f32, &want_gate_open, &want_up_open, "lim0"),
        ] {
            let og = tf32_sentinel(dev, SWIGLU_TEST_LEN)?;
            let ou = tf32_sentinel(dev, SWIGLU_TEST_LEN)?;
            run_stream(dev, |stream| {
                record_clamp_gate_up(
                    stream,
                    cgu_kernel.as_ref(),
                    &ClampGateUpBindings {
                        in_gate: &g_gpu,
                        in_up: &u_gpu,
                        out_gate: &og,
                        out_up: &ou,
                    },
                    SWIGLU_TEST_LEN,
                    limit,
                )
            })?;
            assert_close(
                &format!("{label}:clamp_gate_up:g:{suffix}"),
                &og.read_f32()?,
                want_g,
                ELEMENTWISE_TOL,
            )?;
            assert_close(
                &format!("{label}:clamp_gate_up:u:{suffix}"),
                &ou.read_f32()?,
                want_u,
                ELEMENTWISE_TOL,
            )?;
        }
        let og_alias = tf32_sentinel(dev, SWIGLU_TEST_LEN)?;
        assert!(
            matches!(
                run_stream(dev, |stream| {
                    record_clamp_gate_up(
                        stream,
                        cgu_kernel.as_ref(),
                        &ClampGateUpBindings {
                            in_gate: &g_gpu,
                            in_up: &u_gpu,
                            out_gate: &g_gpu,
                            out_up: &og_alias,
                        },
                        SWIGLU_TEST_LEN,
                        SWIGLU_CLAMP_LIMIT,
                    )
                }),
                Err(_alias_err)
            ),
            "{label}: clamp_gate_up must reject aliased out_gate"
        );

        verify_swiglu_and_cgu_nan_propagation(label, dev, sw_kernel.as_ref(), cgu_kernel.as_ref())?;

        let ms_kernel = compile_mul_sigmoid_kernel(dev.as_ref())?;
        let x_gpu = tf32(dev, &ms_x)?;
        let mg_gpu = tf32(dev, &ms_gate)?;
        for (scale, want, suffix) in [
            (1.0_f32, &want_ms_unit, "scale1"),
            (0.75_f32, &want_ms_scaled, "scale075"),
        ] {
            let ms_out = tf32_sentinel(dev, MUL_SIGMOID_DIM)?;
            let ms_bindings = MulSigmoidBindings {
                in_x: &x_gpu,
                in_gate: &mg_gpu,
                out_y: &ms_out,
            };
            run_stream(dev, |stream| {
                record_mul_sigmoid(
                    stream,
                    ms_kernel.as_ref(),
                    &ms_bindings,
                    MUL_SIGMOID_DIM,
                    scale,
                )
            })?;
            let got = ms_out.read_f32()?;
            assert_close(
                &format!("{label}:mul_sigmoid:{suffix}"),
                &got,
                want,
                ELEMENTWISE_TOL,
            )?;
        }
    }
    Ok(())
}

#[test]
fn l201_mhc_sinkhorn_and_stream_mix_gpu_parity() -> TestResult {
    let raw_logits = vec![
        1.5_f32, -0.4_f32, 0.8_f32, -1.2_f32, -0.9_f32, 2.1_f32, 0.3_f32, 0.1_f32, 0.2_f32,
        -0.7_f32, 1.9_f32, 0.4_f32, -1.5_f32, 0.6_f32, -0.2_f32, 2.4_f32,
    ];
    let h_res = mhc_sinkhorn_project_cpu(&raw_logits, MHC_STREAMS, MHC_DEFAULT_SINKHORN_ITERS)?;
    for &entry in &h_res {
        assert!(entry.is_finite() && entry > 0.0_f32);
    }
    for r in 0..MHC_STREAMS {
        let row_sum: f32 = h_res[r * MHC_STREAMS..(r + 1) * MHC_STREAMS].iter().sum();
        assert!(
            (row_sum - 1.0_f32).abs() < SINKHORN_TOL,
            "row {r} sum={row_sum}"
        );
    }
    for c in 0..MHC_STREAMS {
        let col_sum: f32 = (0..MHC_STREAMS).map(|r| h_res[r * MHC_STREAMS + c]).sum();
        assert!(
            (col_sum - 1.0_f32).abs() < SINKHORN_TOL,
            "col {c} sum={col_sum}"
        );
    }

    // Extreme finite logits (including +-2e38) must stay strictly finite without `inf - inf = NaN`.
    let extreme_logits: Vec<f32> = raw_logits.iter().map(|&v| v * 45.0_f32).collect();
    let extreme_p = mhc_sinkhorn_project_cpu(&extreme_logits, MHC_STREAMS, 40)?;
    assert!(extreme_p.iter().all(|v| v.is_finite() && *v >= 0.0_f32));
    let huge_f32 = [2.0e38_f32, -2.0e38_f32, -2.0e38_f32, 2.0e38_f32];
    let huge_p = mhc_sinkhorn_project_cpu(&huge_f32, 2, MHC_DEFAULT_SINKHORN_ITERS)?;
    assert!(
        huge_p
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    assert!((huge_p[0] - 1.0).abs() < ELEMENTWISE_TOL && (huge_p[3] - 1.0).abs() < ELEMENTWISE_TOL);

    let h_pre = vec![0.42_f32, 0.18_f32, 0.27_f32, 0.13_f32];
    let h_post = vec![0.35_f32, 0.85_f32, 0.55_f32, 0.25_f32];
    let packed_coeffs = mhc_pack_coeffs(&h_pre, &h_post, &h_res, MHC_STREAMS)?;

    let devices = collect_all_devices()?;
    let mut rng = DetRng::new(0x3001);
    for dim in [MHC_DIM_MAIN, MHC_DIM_TAIL] {
        let streams = rng.vec_f32(MHC_STREAMS * dim, 1.5_f32);
        let branch = rng.vec_f32(dim, 1.2_f32);
        let mut want_pre = vec![0.0_f32; dim];
        let mut want_post = vec![0.0_f32; MHC_STREAMS * dim];
        mhc_pre_read_cpu(&streams, &h_pre, MHC_STREAMS, dim, &mut want_pre)?;
        mhc_res_post_write_cpu(
            &streams,
            &branch,
            &h_post,
            &h_res,
            MHC_STREAMS,
            dim,
            &mut want_post,
        )?;

        // Zero-branch energy conservation across streams for doubly-stochastic h_res.
        let zeros = vec![0.0_f32; dim];
        let mut mixed_only = vec![0.0_f32; MHC_STREAMS * dim];
        mhc_res_post_write_cpu(
            &streams,
            &zeros,
            &h_post,
            &h_res,
            MHC_STREAMS,
            dim,
            &mut mixed_only,
        )?;
        for col in 0..dim {
            let sum_in: f32 = (0..MHC_STREAMS).map(|s| streams[s * dim + col]).sum();
            let sum_out: f32 = (0..MHC_STREAMS).map(|s| mixed_only[s * dim + col]).sum();
            assert!((sum_in - sum_out).abs() < 1.0e-4_f32);
        }

        for (label, dev) in &devices {
            let kernel = compile_mhc_stream_mix_kernel(dev.as_ref())?;
            let s_gpu = tf32(dev, &streams)?;
            let b_gpu = tf32(dev, &branch)?;
            let dummy_gpu = tf32(dev, &[0.0_f32])?;
            let c_gpu = tf32(dev, &packed_coeffs)?;
            let out_pre = tf32_sentinel(dev, dim)?;
            let out_post = tf32_sentinel(dev, MHC_STREAMS * dim)?;

            let pre_bindings = MhcStreamMixBindings {
                in_streams: &s_gpu,
                in_branch: &dummy_gpu,
                coeffs: &c_gpu,
                out_buf: &out_pre,
            };
            run_stream(dev, |stream| {
                record_mhc_stream_mix(
                    stream,
                    kernel.as_ref(),
                    &pre_bindings,
                    dim,
                    MHC_STREAMS,
                    MhcMixMode::PreRead,
                )
            })?;
            assert_close(
                &format!("{label}:mhc_pre_read:dim={dim}"),
                &out_pre.read_f32()?,
                &want_pre,
                ELEMENTWISE_TOL,
            )?;

            let post_bindings = MhcStreamMixBindings {
                in_streams: &s_gpu,
                in_branch: &b_gpu,
                coeffs: &c_gpu,
                out_buf: &out_post,
            };
            run_stream(dev, |stream| {
                record_mhc_stream_mix(
                    stream,
                    kernel.as_ref(),
                    &post_bindings,
                    dim,
                    MHC_STREAMS,
                    MhcMixMode::ResPostWrite,
                )
            })?;
            assert_close(
                &format!("{label}:mhc_res_post:dim={dim}"),
                &out_post.read_f32()?,
                &want_post,
                ELEMENTWISE_TOL,
            )?;

            // Reject in-place aliasing of `out_buf == in_streams`.
            assert!(
                matches!(
                    run_stream(dev, |stream| {
                        record_mhc_stream_mix(
                            stream,
                            kernel.as_ref(),
                            &MhcStreamMixBindings {
                                in_streams: &s_gpu,
                                in_branch: &b_gpu,
                                coeffs: &c_gpu,
                                out_buf: &s_gpu,
                            },
                            dim,
                            MHC_STREAMS,
                            MhcMixMode::ResPostWrite,
                        )
                    }),
                    Err(_alias_err)
                ),
                "{label}: mhc_stream_mix must reject in_streams/out_buf aliasing"
            );
        }
    }
    Ok(())
}

fn check_dense_affine_bits_case(
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
    bits: AffineSubByteBits,
    group_size: usize,
    in_features: usize,
    scales_bf16: bool,
    sg: bool,
) -> TestResult {
    let mut rng = DetRng::new(0x4000 + u64::from(bits.bits_u8()) * 17 + u64::from(scales_bf16));
    let w_f32 = rng.vec_f32(AFFINE_DENSE_OUT * in_features, 0.8_f32);
    let mat = quantize_affine_bits_with_scale_dtype(
        &w_f32,
        AFFINE_DENSE_OUT,
        in_features,
        group_size,
        bits,
        scales_bf16,
    )?;
    let w_gpu = tu32(dev, &mat.w_q)?;
    let s_gpu = tu32(dev, &mat.scales_packed_u32())?;
    let b_gpu = tu32(dev, &mat.biases_packed_u32())?;
    let kernel =
        compile_qmv_affine_bits_kernel(dev.as_ref(), bits, group_size, scales_bf16, Some(sg))?;

    for batch in [1usize, AFFINE_DENSE_BATCH] {
        let in_x = rng.vec_f32(batch * in_features, 0.9_f32);
        let mut want = vec![0.0_f32; batch * AFFINE_DENSE_OUT];
        qmv_affine_bits_batch_cpu(&mat, &in_x, batch, &mut want)?;

        let x_gpu = tf32(dev, &in_x)?;
        let y_gpu = tf32_sentinel(dev, batch * AFFINE_DENSE_OUT)?;
        let bindings = QmvAffineBitsBindings {
            in_x: &x_gpu,
            w_q: &w_gpu,
            scales_u32: &s_gpu,
            biases_u32: &b_gpu,
            out_y: &y_gpu,
        };
        let dims =
            QmvAffineBitsDims::contiguous(bits, AFFINE_DENSE_OUT, in_features, group_size, batch)?;
        run_stream(dev, |stream| {
            record_qmv_affine_bits(stream, kernel.as_ref(), &bindings, &dims)
        })?;
        let tag = format!(
            "{label}:qmv_abits b={} g={group_size} bf16={scales_bf16} sg={sg} batch={batch}",
            bits.bits()
        );
        assert_close(&tag, &y_gpu.read_f32()?, &want, PARITY_TOL)?;
    }
    Ok(())
}

#[test]
fn l201_qmv_affine_bits_all_widths_gpu_parity() -> TestResult {
    // Verify huge-vocab grid wrap across wid.z while keeping wid.y for batch_tokens.
    let (wrapped, stride_x) = affine_bits_dispatch_grid(260_000, 2)?;
    assert_eq!(stride_x, 65_535);
    assert_eq!(wrapped.x, 65_535);
    assert_eq!(wrapped.y, 2);
    assert_eq!(wrapped.z, 4);

    let devices = collect_all_devices()?;
    for (label, dev) in &devices {
        let sg_list = subgroup_modes(device_supports_affine_bits_subgroups(dev.as_ref()));
        for bits in AffineSubByteBits::ALL {
            for scales_bf16 in [false, true] {
                for &sg in &sg_list {
                    check_dense_affine_bits_case(
                        label,
                        dev,
                        bits,
                        AFFINE_GROUP_64,
                        AFFINE_DENSE_IN,
                        scales_bf16,
                        sg,
                    )?;
                }
            }
            // Non-multiple-of-group_size `in_features = 96` at `group_size = 64` across scalar + subgroup.
            for &sg in &sg_list {
                check_dense_affine_bits_case(label, dev, bits, AFFINE_GROUP_64, 96, true, sg)?;
            }
        }
        // Group sizes 32 and 128 across both scalar and subgroup paths + non-zero BindingSlice offset.
        for &sg in &sg_list {
            check_dense_affine_bits_case(
                label,
                dev,
                AffineSubByteBits::Three,
                AFFINE_GROUP_32,
                96,
                false,
                sg,
            )?;
            check_dense_affine_bits_case(
                label,
                dev,
                AffineSubByteBits::Six,
                AFFINE_GROUP_128,
                256,
                true,
                sg,
            )?;
        }
        // Verify non-zero 256B-aligned BindingSlice row offset on CpuDevice and GPU.
        let mut rng = DetRng::new(0x4777);
        let mat = quantize_affine_bits_with_scale_dtype(
            &rng.vec_f32(128 * 128, 0.7),
            128,
            128,
            AFFINE_GROUP_64,
            AffineSubByteBits::Six,
            true,
        )?;
        let x_vec = rng.vec_f32(128, 0.8);
        let want_all = mat.qmv(&x_vec)?;
        let (x_g, w_g, s_g, b_g) = (
            tf32(dev, &x_vec)?,
            tu32(dev, &mat.w_q)?,
            tu32(dev, &mat.scales_packed_u32())?,
            tu32(dev, &mat.biases_packed_u32())?,
        );
        let y_g = tf32_sentinel(dev, 128)?;
        let k = compile_qmv_affine_bits_kernel(
            dev.as_ref(),
            AffineSubByteBits::Six,
            AFFINE_GROUP_64,
            true,
            None,
        )?;
        let w_sub = BindingSlice::elements(&w_g, 64 * 24, 64 * 24)?;
        let s_sub = BindingSlice::elements(&s_g, 64, 64)?;
        let b_sub = BindingSlice::elements(&b_g, 64, 64)?;
        let y_sub = BindingSlice::elements(&y_g, 64, 64)?;
        let d_sub = QmvAffineBitsDims::contiguous(AffineSubByteBits::Six, 64, 128, 64, 1)?;
        run_stream(dev, |stream| {
            record_qmv_affine_bits(
                stream,
                k.as_ref(),
                &QmvAffineBitsBindings {
                    in_x: &x_g,
                    w_q: &w_sub,
                    scales_u32: &s_sub,
                    biases_u32: &b_sub,
                    out_y: &y_sub,
                },
                &d_sub,
            )
        })?;
        let got_y = y_g.read_f32()?;
        assert!(
            got_y
                .get(..64)
                .ok_or("got_y prefix OOB")?
                .iter()
                .all(|&v| v.to_bits() == SENTINEL_F32.to_bits())
        );
        assert_close(
            &format!("{label}:qmv_abits_slice"),
            &got_y[64..],
            &want_all[64..],
            PARITY_TOL,
        )?;
    }
    Ok(())
}

fn check_moe_affine_bits_case(
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
    bits: AffineSubByteBits,
    scales_bf16: bool,
    sg: bool,
) -> TestResult {
    let mut rng = DetRng::new(0x5000 + u64::from(bits.bits_u8()) * 31 + u64::from(scales_bf16));
    let mut experts = Vec::with_capacity(AFFINE_MOE_EXPERTS);
    for _exp in 0..AFFINE_MOE_EXPERTS {
        let w = rng.vec_f32(AFFINE_MOE_OUT * AFFINE_MOE_IN, 0.75_f32);
        experts.push(quantize_affine_bits_with_scale_dtype(
            &w,
            AFFINE_MOE_OUT,
            AFFINE_MOE_IN,
            AFFINE_GROUP_64,
            bits,
            scales_bf16,
        )?);
    }
    let (w_all, s_all, b_all) = stack_experts_packed(&experts);
    let slots = AFFINE_MOE_SLOTS;
    let num_slots = slots.len();

    let in_x = rng.vec_f32(AFFINE_MOE_IN, 0.85_f32);
    let mut want_gather = vec![0.0_f32; num_slots * AFFINE_MOE_OUT];
    gather_qmv_affine_bits_cpu(&experts, &slots, &in_x, &mut want_gather)?;

    let mut in_gate = rng.vec_f32(num_slots * AFFINE_MOE_IN, 16.0_f32);
    let mut in_up = rng.vec_f32(num_slots * AFFINE_MOE_IN, 16.0_f32);
    if let Some(slot) = in_gate.get_mut(0) {
        *slot = 24.0_f32;
    }
    if let Some(slot) = in_up.get_mut(0) {
        *slot = -20.0_f32;
    }
    if let Some(slot) = in_gate.get_mut(1) {
        *slot = -24.0_f32;
    }
    if let Some(slot) = in_up.get_mut(1) {
        *slot = 20.0_f32;
    }
    let mut want_down_clamped = vec![0.0_f32; num_slots * AFFINE_MOE_OUT];
    let mut want_down_open = vec![0.0_f32; num_slots * AFFINE_MOE_OUT];
    swiglu_down_affine_bits_cpu(
        &experts,
        &slots,
        &in_gate,
        &in_up,
        SWIGLU_CLAMP_LIMIT,
        &mut want_down_clamped,
    )?;
    swiglu_down_affine_bits_cpu(
        &experts,
        &slots,
        &in_gate,
        &in_up,
        0.0_f32,
        &mut want_down_open,
    )?;

    let idx_gpu = tu32(dev, &slots)?;
    let w_gpu = tu32(dev, &w_all)?;
    let s_gpu = tu32(dev, &s_all)?;
    let b_gpu = tu32(dev, &b_all)?;
    let x_gpu = tf32(dev, &in_x)?;
    let out_gather = tf32_sentinel(dev, num_slots * AFFINE_MOE_OUT)?;

    let gather_kernel = compile_gather_qmv_affine_bits_kernel(
        dev.as_ref(),
        bits,
        AFFINE_GROUP_64,
        scales_bf16,
        Some(sg),
    )?;
    let gather_dims = MoeAffineBitsDims::contiguous(
        bits,
        (AFFINE_MOE_OUT, AFFINE_MOE_IN, AFFINE_GROUP_64),
        (num_slots, AFFINE_MOE_EXPERTS, 0),
        0.0_f32,
    )?;
    let gather_bindings = GatherQmvAffineBitsBindings {
        in_x: &x_gpu,
        expert_indices: &idx_gpu,
        w_q: &w_gpu,
        scales_u32: &s_gpu,
        biases_u32: &b_gpu,
        out_y: &out_gather,
    };
    run_stream(dev, |stream| {
        record_gather_qmv_affine_bits(
            stream,
            gather_kernel.as_ref(),
            &gather_bindings,
            &gather_dims,
        )
    })?;
    assert_close(
        &format!(
            "{label}:gather_abits b={} bf16={scales_bf16} sg={sg}",
            bits.bits()
        ),
        &out_gather.read_f32()?,
        &want_gather,
        PARITY_TOL,
    )?;

    // Also test two-bank windowed dispatch for 6-bit BF16 ensuring banks do not clobber sibling slots.
    if bits == AffineSubByteBits::Six && scales_bf16 {
        let half = AFFINE_MOE_EXPERTS >> 1;
        let (w0, s0, b0) = stack_experts_packed(experts.get(..half).ok_or("bank0 OOB")?);
        let (w1, s1, b1) = stack_experts_packed(experts.get(half..).ok_or("bank1 OOB")?);
        let (w0_g, s0_g, b0_g) = (tu32(dev, &w0)?, tu32(dev, &s0)?, tu32(dev, &b0)?);
        let (w1_g, s1_g, b1_g) = (tu32(dev, &w1)?, tu32(dev, &s1)?, tu32(dev, &b1)?);
        let out_banked = tf32(dev, &vec![-999.0_f32; num_slots * AFFINE_MOE_OUT])?;
        let d0 = MoeAffineBitsDims::contiguous(
            bits,
            (AFFINE_MOE_OUT, AFFINE_MOE_IN, AFFINE_GROUP_64),
            (num_slots, half, 0),
            0.0_f32,
        )?
        .with_overflow_slot_idx(u32::try_from(AFFINE_MOE_EXPERTS)?);
        let d1 = MoeAffineBitsDims::contiguous(
            bits,
            (AFFINE_MOE_OUT, AFFINE_MOE_IN, AFFINE_GROUP_64),
            (num_slots, AFFINE_MOE_EXPERTS - half, half),
            0.0_f32,
        )?
        .with_overflow_slot_idx(u32::try_from(AFFINE_MOE_EXPERTS)?);
        let bind0 = GatherQmvAffineBitsBindings {
            in_x: &x_gpu,
            expert_indices: &idx_gpu,
            w_q: &w0_g,
            scales_u32: &s0_g,
            biases_u32: &b0_g,
            out_y: &out_banked,
        };
        let bind1 = GatherQmvAffineBitsBindings {
            in_x: &x_gpu,
            expert_indices: &idx_gpu,
            w_q: &w1_g,
            scales_u32: &s1_g,
            biases_u32: &b1_g,
            out_y: &out_banked,
        };
        run_stream(dev, |stream| {
            record_gather_qmv_affine_bits(stream, gather_kernel.as_ref(), &bind0, &d0)?;
            record_gather_qmv_affine_bits(stream, gather_kernel.as_ref(), &bind1, &d1)
        })?;
        assert_close(
            &format!("{label}:gather_abits_banked b=6 bf16=true sg={sg}"),
            &out_banked.read_f32()?,
            &want_gather,
            PARITY_TOL,
        )?;
    }

    let down_kernel = compile_swiglu_down_affine_bits_kernel(
        dev.as_ref(),
        bits,
        AFFINE_GROUP_64,
        scales_bf16,
        Some(sg),
    )?;
    let gate_gpu = tf32(dev, &in_gate)?;
    let up_gpu = tf32(dev, &in_up)?;
    for (limit, want, suffix) in [
        (SWIGLU_CLAMP_LIMIT, &want_down_clamped, "limit10"),
        (0.0_f32, &want_down_open, "limit0"),
    ] {
        let out_down = tf32_sentinel(dev, num_slots * AFFINE_MOE_OUT)?;
        let down_bindings = SwigluDownAffineBitsBindings {
            in_gate: &gate_gpu,
            in_up: &up_gpu,
            expert_indices: &idx_gpu,
            w_q: &w_gpu,
            scales_u32: &s_gpu,
            biases_u32: &b_gpu,
            out_y: &out_down,
        };
        let down_dims = MoeAffineBitsDims::contiguous(
            bits,
            (AFFINE_MOE_OUT, AFFINE_MOE_IN, AFFINE_GROUP_64),
            (num_slots, AFFINE_MOE_EXPERTS, 0),
            limit,
        )?;
        run_stream(dev, |stream| {
            record_swiglu_down_affine_bits(stream, down_kernel.as_ref(), &down_bindings, &down_dims)
        })?;
        assert_close(
            &format!(
                "{label}:swiglu_down_abits:{suffix} b={} bf16={scales_bf16} sg={sg}",
                bits.bits()
            ),
            &out_down.read_f32()?,
            want,
            PARITY_TOL,
        )?;
    }

    // Verify duplicate-slot padding (slots 1 & 3 == slot 0) AND Trap T8 overflow-slot (slot 2 == 99)
    // zero sentinel `-999.0` scratch on both `gather_qmv_affine_bits` and `swiglu_down_affine_bits`.
    if bits == AffineSubByteBits::Five && scales_bf16 {
        check_moe_affine_bits_dup_and_oob_zeroing(
            label,
            dev,
            (&experts, bits, num_slots, sg),
            (gather_kernel.as_ref(), down_kernel.as_ref()),
            (&in_x, &in_gate, &in_up),
            (&x_gpu, &gate_gpu, &up_gpu, &w_gpu, &s_gpu, &b_gpu),
        )?;
    }
    Ok(())
}

fn check_moe_affine_bits_dup_and_oob_zeroing(
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
    (experts, bits, num_slots, sg): (
        &[flm_quant::AffineBitsQuantizedMat],
        AffineSubByteBits,
        usize,
        bool,
    ),
    (gather_kernel, down_kernel): (
        &dyn gpu_compute::ComputeKernel,
        &dyn gpu_compute::ComputeKernel,
    ),
    (in_x, in_gate, in_up): (&[f32], &[f32], &[f32]),
    (x_gpu, gate_gpu, up_gpu, w_gpu, s_gpu, b_gpu): (
        &flm_ops::GpuTensor,
        &flm_ops::GpuTensor,
        &flm_ops::GpuTensor,
        &flm_ops::GpuTensor,
        &flm_ops::GpuTensor,
        &flm_ops::GpuTensor,
    ),
) -> TestResult {
    let edge_slots = [2u32, 2u32, 99u32, 2u32];
    let edge_idx = tu32(dev, &edge_slots)?;
    let g_edge_out = tf32_sentinel(dev, num_slots * AFFINE_MOE_OUT)?;
    let d_edge_out = tf32_sentinel(dev, num_slots * AFFINE_MOE_OUT)?;
    let d_edge = MoeAffineBitsDims::contiguous(
        bits,
        (AFFINE_MOE_OUT, AFFINE_MOE_IN, AFFINE_GROUP_64),
        (num_slots, AFFINE_MOE_EXPERTS, 0),
        SWIGLU_CLAMP_LIMIT,
    )?;
    run_stream(dev, |stream| {
        record_gather_qmv_affine_bits(
            stream,
            gather_kernel,
            &GatherQmvAffineBitsBindings {
                in_x: x_gpu,
                expert_indices: &edge_idx,
                w_q: w_gpu,
                scales_u32: s_gpu,
                biases_u32: b_gpu,
                out_y: &g_edge_out,
            },
            &d_edge,
        )?;
        record_swiglu_down_affine_bits(
            stream,
            down_kernel,
            &SwigluDownAffineBitsBindings {
                in_gate: gate_gpu,
                in_up: up_gpu,
                expert_indices: &edge_idx,
                w_q: w_gpu,
                scales_u32: s_gpu,
                biases_u32: b_gpu,
                out_y: &d_edge_out,
            },
            &d_edge,
        )
    })?;
    let mut want_slot0_g = vec![0.0_f32; AFFINE_MOE_OUT];
    gather_qmv_affine_bits_cpu(experts, &[2u32], in_x, &mut want_slot0_g)?;
    let mut want_slot0_d = vec![0.0_f32; AFFINE_MOE_OUT];
    swiglu_down_affine_bits_cpu(
        experts,
        &[2u32],
        in_gate.get(..AFFINE_MOE_IN).ok_or("in_gate prefix OOB")?,
        in_up.get(..AFFINE_MOE_IN).ok_or("in_up prefix OOB")?,
        SWIGLU_CLAMP_LIMIT,
        &mut want_slot0_d,
    )?;
    let got_g = g_edge_out.read_f32()?;
    let got_d = d_edge_out.read_f32()?;
    assert_close(
        &format!("{label}:dup_oob_gather_s0 sg={sg}"),
        got_g.get(..AFFINE_MOE_OUT).ok_or("got_g prefix OOB")?,
        &want_slot0_g,
        PARITY_TOL,
    )?;
    assert_close(
        &format!("{label}:dup_oob_down_s0 sg={sg}"),
        got_d.get(..AFFINE_MOE_OUT).ok_or("got_d prefix OOB")?,
        &want_slot0_d,
        PARITY_TOL,
    )?;
    let zeros = vec![0.0_f32; 3 * AFFINE_MOE_OUT];
    assert_close(
        &format!("{label}:dup_oob_gather_zero sg={sg}"),
        got_g.get(AFFINE_MOE_OUT..).ok_or("got_g tail OOB")?,
        &zeros,
        0.0,
    )?;
    assert_close(
        &format!("{label}:dup_oob_down_zero sg={sg}"),
        got_d.get(AFFINE_MOE_OUT..).ok_or("got_d tail OOB")?,
        &zeros,
        0.0,
    )?;
    Ok(())
}

#[test]
fn l201_moe_affine_bits_gather_and_swiglu_down_gpu_parity() -> TestResult {
    let devices = collect_all_devices()?;
    for (label, dev) in &devices {
        let sg_list = subgroup_modes(device_supports_affine_bits_subgroups(dev.as_ref()));
        for bits in AffineSubByteBits::ALL {
            for scales_bf16 in [false, true] {
                for &sg in &sg_list {
                    check_moe_affine_bits_case(label, dev, bits, scales_bf16, sg)?;
                }
            }
        }
    }
    Ok(())
}
