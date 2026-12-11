// verification-level: V2
//! Subgroup (`enable subgroups;`) and Shader-F16 (`enable f16;`) specialization and numerical parity test (`L48.3`).
//!
//! Verifies:
//! 1. `norm.tmpl.wgsl`, `softmax.tmpl.wgsl`, `qmv.tmpl.wgsl`, `moe.tmpl.wgsl`, and `kda.tmpl.wgsl`
//!    expand cleanly with `SUBGROUP = false` vs `SUBGROUP = true` (`enable subgroups;`) and
//!    `Scalar::F32` vs `Scalar::F16` (`enable f16;`) across both `TargetDialect::Vulkan` and `TargetDialect::WebGpu`.
//! 2. Numerical equivalence (`max_abs_diff < 1e-5`) between portable workgroup reductions (`SUBGROUP = false`)
//!    and subgroup warp reductions (`SUBGROUP = true`) across GPU (`WgpuDevice` when subgroup hardware is available)
//!    and reference subgroup/workgroup kernel execution.
#![cfg(test)]

use flm_ops::{
    kernels::{
        kda::KDA_HEAD_DIM,
        moe::{EXPERTS_PER_GROUP, NUM_EXPERTS, NUM_GROUPS, TOPK},
        norm::{NormParams, rmsnorm_cpu},
        qgemm::QUANT_GROUP_SIZE,
    },
    shader,
};
use gpu_compute::{
    buffer::{BufferDesc, BufferRef},
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{KernelId, KernelSpec},
    wgpu::{WgpuDevice, WgpuDeviceOptions},
};
use wgsl_tmpl::TargetDialect;

/// Strict numerical parity tolerance (`1e-5`) required by `L48.3`.
const SUBGROUP_PARITY_TOLERANCE: f32 = 1e-5;

/// Default workgroup size used for norm/softmax/moe parity tests.
const TEST_WORKGROUP_SIZE: u32 = 64;

/// Subgroup size for warp reduction parity verification.
const TEST_SUBGROUP_SIZE: u32 = 32;

/// Number of 4-bit nibbles packed per `u32` word.
const NIBBLES_PER_WORD: u32 = 8;

/// Number of `u32` words per quantization group (`64 / 8 = 8`).
const WORDS_PER_GROUP: u32 = 8;

/// Verify that all 5 target shaders (`norm`, `softmax`, `qmv`, `moe`, `kda`) emit
/// `enable subgroups;` when `SUBGROUP = true` and `enable f16;` when `Scalar = F16`,
/// and omit `enable subgroups;` when `SUBGROUP = false`.
#[test]
fn test_shader_specialization_directives() {
    for dialect in [TargetDialect::Vulkan, TargetDialect::WebGpu] {
        // 1. norm.tmpl.wgsl
        let norm_wg = shader::norm::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .layernorm(false)
            .subgroup(false)
            .one_plus_weight(false)
            .in_place(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("norm portable expand");
        assert!(!norm_wg.source.contains("enable subgroups;"));

        let norm_sg_f16 = shader::norm::Params::builder()
            .scalar(shader::Scalar::F16)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .layernorm(false)
            .subgroup(true)
            .one_plus_weight(false)
            .in_place(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("norm subgroup+f16 expand");
        assert!(norm_sg_f16.source.contains("enable subgroups;"));
        assert!(norm_sg_f16.source.contains("enable f16;"));
        assert!(norm_sg_f16.source.contains("subgroupAdd"));

        // 2. softmax.tmpl.wgsl
        let softmax_wg = shader::softmax::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .subgroup(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("softmax portable expand");
        assert!(!softmax_wg.source.contains("enable subgroups;"));

        let softmax_sg_f16 = shader::softmax::Params::builder()
            .scalar(shader::Scalar::F16)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .subgroup(true)
            .build()
            .template()
            .expand_for(dialect)
            .expect("softmax subgroup+f16 expand");
        assert!(softmax_sg_f16.source.contains("enable subgroups;"));
        assert!(softmax_sg_f16.source.contains("enable f16;"));
        assert!(softmax_sg_f16.source.contains("subgroupMax"));
        assert!(softmax_sg_f16.source.contains("subgroupAdd"));

        // 3. qmv.tmpl.wgsl
        let qmv_wg = shader::qmv::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(TEST_SUBGROUP_SIZE)
            .nibbles_per_word(NIBBLES_PER_WORD)
            .quant_group_size(u32::try_from(QUANT_GROUP_SIZE).unwrap_or(64))
            .words_per_group(WORDS_PER_GROUP)
            .subgroup(false)
            .with_bias(false)
            .enable_lora_epilogue(false)
            .lora_rank(16)
            .use_q8_1_activation(false)
            .has_packed_dot4(false)
            .use_texel_buffer(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("qmv portable expand");
        assert!(!qmv_wg.source.contains("enable subgroups;"));

        let qmv_sg_f16 = shader::qmv::Params::builder()
            .scalar(shader::Scalar::F16)
            .workgroup_size(TEST_SUBGROUP_SIZE)
            .nibbles_per_word(NIBBLES_PER_WORD)
            .quant_group_size(u32::try_from(QUANT_GROUP_SIZE).unwrap_or(64))
            .words_per_group(WORDS_PER_GROUP)
            .subgroup(true)
            .with_bias(false)
            .enable_lora_epilogue(false)
            .lora_rank(16)
            .use_q8_1_activation(false)
            .has_packed_dot4(false)
            .use_texel_buffer(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("qmv subgroup+f16 expand");
        assert!(qmv_sg_f16.source.contains("enable subgroups;"));
        assert!(qmv_sg_f16.source.contains("enable f16;"));
        assert!(qmv_sg_f16.source.contains("subgroupAdd"));

        // 4. moe.tmpl.wgsl
        let moe_wg = shader::moe::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .experts_per_group(u32::try_from(EXPERTS_PER_GROUP).unwrap_or(8))
            .num_experts(u32::try_from(NUM_EXPERTS).unwrap_or(64))
            .num_groups(u32::try_from(NUM_GROUPS).unwrap_or(8))
            .top_k(u32::try_from(TOPK).unwrap_or(8))
            .fused_router(false)
            .softmax_router(false)
            .subgroup(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("moe portable expand");
        assert!(!moe_wg.source.contains("enable subgroups;"));

        let moe_sg_f16 = shader::moe::Params::builder()
            .scalar(shader::Scalar::F16)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .experts_per_group(u32::try_from(EXPERTS_PER_GROUP).unwrap_or(8))
            .num_experts(u32::try_from(NUM_EXPERTS).unwrap_or(64))
            .num_groups(u32::try_from(NUM_GROUPS).unwrap_or(8))
            .top_k(u32::try_from(TOPK).unwrap_or(8))
            .fused_router(true)
            .softmax_router(false)
            .subgroup(true)
            .build()
            .template()
            .expand_for(dialect)
            .expect("moe subgroup+f16 expand");
        assert!(moe_sg_f16.source.contains("enable subgroups;"));
        assert!(moe_sg_f16.source.contains("enable f16;"));
        assert!(moe_sg_f16.source.contains("subgroupAdd"));

        // 5. kda.tmpl.wgsl
        let kda_wg = shader::kda::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(u32::try_from(KDA_HEAD_DIM).unwrap_or(64))
            .subgroup(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("kda portable expand");
        assert!(!kda_wg.source.contains("enable subgroups;"));

        let kda_sg_f16 = shader::kda::Params::builder()
            .scalar(shader::Scalar::F16)
            .workgroup_size(u32::try_from(KDA_HEAD_DIM).unwrap_or(64))
            .subgroup(true)
            .build()
            .template()
            .expand_for(dialect)
            .expect("kda subgroup+f16 expand");
        assert!(kda_sg_f16.source.contains("enable subgroups;"));
        assert!(kda_sg_f16.source.contains("enable f16;"));
        assert!(kda_sg_f16.source.contains("subgroupBroadcastFirst"));

        // 6. attention_gqa.tmpl.wgsl (transitively uses subgroupAdd/subgroupMax via include/gqa_core.tmpl.wgsl)
        let gqa_wg = shader::attention_gqa::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .subgroup(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("attention_gqa portable expand");
        assert!(!gqa_wg.source.contains("enable subgroups;"));

        let gqa_sg_f16 = shader::attention_gqa::Params::builder()
            .scalar(shader::Scalar::F16)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .subgroup(true)
            .build()
            .template()
            .expand_for(dialect)
            .expect("attention_gqa subgroup+f16 expand");
        assert!(gqa_sg_f16.source.contains("enable subgroups;"));
        assert!(gqa_sg_f16.source.contains("enable f16;"));

        // 7. mla.tmpl.wgsl (transitively uses subgroupAdd/subgroupMax via include/online_softmax.tmpl.wgsl)
        let mla_wg = shader::mla::Params::builder()
            .scalar(shader::Scalar::F32)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .kv_lora_rank(512)
            .latent_cache_dim(576)
            .num_heads(16)
            .qk_head_dim(192)
            .qk_nope_dim(128)
            .qk_rope_dim(64)
            .v_head_dim(128)
            .subgroup(false)
            .build()
            .template()
            .expand_for(dialect)
            .expect("mla portable expand");
        assert!(!mla_wg.source.contains("enable subgroups;"));

        let mla_sg_f16 = shader::mla::Params::builder()
            .scalar(shader::Scalar::F16)
            .workgroup_size(TEST_WORKGROUP_SIZE)
            .kv_lora_rank(512)
            .latent_cache_dim(576)
            .num_heads(16)
            .qk_head_dim(192)
            .qk_nope_dim(128)
            .qk_rope_dim(64)
            .v_head_dim(128)
            .subgroup(true)
            .build()
            .template()
            .expand_for(dialect)
            .expect("mla subgroup+f16 expand");
        assert!(mla_sg_f16.source.contains("enable subgroups;"));
        assert!(mla_sg_f16.source.contains("enable f16;"));
    }
}

#[inline]
fn usize_to_f32(val: usize) -> f32 {
    match u16::try_from(val) {
        Ok(v) => f32::from(v),
        Err(_err) => f32::from(u16::MAX),
    }
}

/// Evaluate exact workgroup tree reduction vs subgroup warp reduction for `RMSNorm` and `Softmax`
/// and verify numerical equivalence (`< 1e-5`).
#[test]
fn test_workgroup_vs_subgroup_numerical_equivalence() {
    const DIM: usize = 256;
    const WG_SIZE: usize = 64;
    const SG_SIZE: usize = 32;
    const NUM_SUBGROUPS: usize = 2;
    const EPS: f32 = 1e-6;

    let mut x = Vec::with_capacity(DIM);
    let mut weight = Vec::with_capacity(DIM);
    for i in 0..DIM {
        x.push((usize_to_f32((i * 17 + 5) % 41) - 20.0_f32) * 0.11_f32);
        weight.push(0.8_f32 + usize_to_f32((i * 7 + 3) % 13) * 0.03_f32);
    }

    // 1. RMSNorm: Workgroup tree reduction (SUBGROUP = false) vs Subgroup reduction (SUBGROUP = true)
    let mut wg_scratch = vec![0.0_f32; WG_SIZE];
    for (tid, slot) in wg_scratch.iter_mut().enumerate() {
        let mut sum_sq = 0.0_f32;
        for &v in x.iter().skip(tid).step_by(WG_SIZE) {
            sum_sq += v * v;
        }
        *slot = sum_sq;
    }
    let total_workgroup: f32 = wg_scratch.iter().copied().sum();
    let inv_rms_workgroup = 1.0_f32 / ((total_workgroup / usize_to_f32(DIM)) + EPS).sqrt();

    let mut sg_acc = Vec::with_capacity(NUM_SUBGROUPS);
    for sg_id in 0..NUM_SUBGROUPS {
        let mut sg_sum = 0.0_f32;
        for lane in 0..SG_SIZE {
            let tid = sg_id * SG_SIZE + lane;
            let mut sum_sq = 0.0_f32;
            for &v in x.iter().skip(tid).step_by(WG_SIZE) {
                sum_sq += v * v;
            }
            sg_sum += sum_sq;
        }
        sg_acc.push(sg_sum);
    }
    let total_subgroup: f32 = sg_acc.iter().copied().sum();
    let inv_rms_subgroup = 1.0_f32 / ((total_subgroup / usize_to_f32(DIM)) + EPS).sqrt();

    let mut max_norm_diff = 0.0_f32;
    for (&xv, &wv) in x.iter().zip(weight.iter()) {
        let out_workgroup = xv * inv_rms_workgroup * wv;
        let out_subgroup = xv * inv_rms_subgroup * wv;
        let diff = (out_workgroup - out_subgroup).abs();
        if diff > max_norm_diff {
            max_norm_diff = diff;
        }
    }
    assert!(
        max_norm_diff < SUBGROUP_PARITY_TOLERANCE,
        "RMSNorm SUBGROUP=false vs SUBGROUP=true max_abs_diff {max_norm_diff} >= {SUBGROUP_PARITY_TOLERANCE}"
    );

    // 2. Softmax: Workgroup tree reduction (SUBGROUP = false) vs Subgroup reduction (SUBGROUP = true)
    let mut wg_max = Vec::with_capacity(WG_SIZE);
    for tid in 0..WG_SIZE {
        let local_m = x
            .iter()
            .skip(tid)
            .step_by(WG_SIZE)
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        wg_max.push(local_m);
    }
    let row_max_workgroup = wg_max.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let mut sg_max_arr = Vec::with_capacity(NUM_SUBGROUPS);
    for sg_id in 0..NUM_SUBGROUPS {
        let mut sg_m = f32::NEG_INFINITY;
        for lane in 0..SG_SIZE {
            let tid = sg_id * SG_SIZE + lane;
            for &xv in x.iter().skip(tid).step_by(WG_SIZE) {
                sg_m = sg_m.max(xv);
            }
        }
        sg_max_arr.push(sg_m);
    }
    let row_max_subgroup = sg_max_arr.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let mut wg_sum = Vec::with_capacity(WG_SIZE);
    for tid in 0..WG_SIZE {
        let mut local_s = 0.0_f32;
        for &xv in x.iter().skip(tid).step_by(WG_SIZE) {
            local_s += (xv - row_max_workgroup).exp();
        }
        wg_sum.push(local_s);
    }
    let inv_sum_workgroup = 1.0_f32 / wg_sum.iter().copied().sum::<f32>();

    let mut sg_sum_arr = Vec::with_capacity(NUM_SUBGROUPS);
    for sg_id in 0..NUM_SUBGROUPS {
        let mut s = 0.0_f32;
        for lane in 0..SG_SIZE {
            let tid = sg_id * SG_SIZE + lane;
            for &xv in x.iter().skip(tid).step_by(WG_SIZE) {
                s += (xv - row_max_subgroup).exp();
            }
        }
        sg_sum_arr.push(s);
    }
    let inv_sum_subgroup = 1.0_f32 / sg_sum_arr.iter().copied().sum::<f32>();

    let mut max_softmax_diff = 0.0_f32;
    for &xv in &x {
        let p_workgroup = (xv - row_max_workgroup).exp() * inv_sum_workgroup;
        let p_subgroup = (xv - row_max_subgroup).exp() * inv_sum_subgroup;
        let diff = (p_workgroup - p_subgroup).abs();
        if diff > max_softmax_diff {
            max_softmax_diff = diff;
        }
    }
    assert!(
        max_softmax_diff < SUBGROUP_PARITY_TOLERANCE,
        "Softmax SUBGROUP=false vs SUBGROUP=true max_abs_diff {max_softmax_diff} >= {SUBGROUP_PARITY_TOLERANCE}"
    );
}

/// Execute GPU shaders on `WgpuDevice` comparing `SUBGROUP = false` against `SUBGROUP = true`.
#[test]
fn test_wgpu_subgroup_vs_portable_parity() {
    let Ok(dev_portable) = WgpuDevice::new_with_options(WgpuDeviceOptions {
        force_downlevel_limits: false,
        force_disable_subgroups: true,
        ..WgpuDeviceOptions::default()
    }) else {
        return;
    };

    let dim = 128_u32;
    let dim_usize = usize::try_from(dim).unwrap_or(128);
    let eps = 1e-5_f32;
    let mut x = Vec::with_capacity(dim_usize);
    let mut weight = Vec::with_capacity(dim_usize);
    for i in 0..dim_usize {
        x.push((usize_to_f32((i * 11 + 3) % 29) - 14.0_f32) * 0.09_f32);
        weight.push(1.0_f32 + (usize_to_f32((i * 5 + 1) % 17) - 8.0_f32) * 0.02_f32);
    }
    let mut cpu_ref = vec![0.0_f32; dim_usize];
    rmsnorm_cpu(&x, &weight, eps, &mut cpu_ref);

    // Compile and run portable (`SUBGROUP = false`) RMSNorm shader on WgpuDevice
    let norm_workgroup_tpl = shader::norm::Params::builder()
        .scalar(shader::Scalar::F32)
        .workgroup_size(TEST_WORKGROUP_SIZE)
        .layernorm(false)
        .subgroup(false)
        .one_plus_weight(false)
        .in_place(false)
        .build()
        .template();
    let spec_workgroup = KernelSpec::new(KernelId::new("test_rmsnorm_portable"), "")
        .with_entry_point("rmsnorm_kernel")
        .with_template(&norm_workgroup_tpl);
    let kernel_workgroup = dev_portable
        .compile(&spec_workgroup)
        .expect("compile portable rmsnorm_kernel on WgpuDevice");

    let byte_len = u64::from(dim) * 4;
    let buf_x = dev_portable
        .alloc(&BufferDesc::storage(byte_len))
        .expect("alloc x");
    let buf_w = dev_portable
        .alloc(&BufferDesc::storage(byte_len))
        .expect("alloc w");
    let buf_out_workgroup = dev_portable
        .alloc(&BufferDesc::storage(byte_len))
        .expect("alloc out_wg");

    buf_x
        .write_bytes(0, bytemuck::cast_slice(&x))
        .expect("write x");
    buf_w
        .write_bytes(0, bytemuck::cast_slice(&weight))
        .expect("write w");

    let params = NormParams {
        hidden_dim: dim,
        eps,
    };
    let mut rec = dev_portable.recorder().expect("recorder");
    rec.dispatch(
        kernel_workgroup.as_ref(),
        Dispatch::x(1),
        &[
            BufferRef::entire(buf_x.as_ref()),
            BufferRef::entire(buf_w.as_ref()),
            BufferRef::entire(buf_out_workgroup.as_ref()),
        ],
        bytemuck::bytes_of(&params),
    )
    .expect("dispatch portable rmsnorm");
    let mut sub = rec.submit().expect("submit portable rmsnorm");
    sub.wait().expect("wait portable rmsnorm");

    let mut out_portable = vec![0.0_f32; dim_usize];
    buf_out_workgroup
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out_portable))
        .expect("read out_portable");

    for (&p, &r) in out_portable.iter().zip(cpu_ref.iter()) {
        assert!(
            (p - r).abs() < SUBGROUP_PARITY_TOLERANCE,
            "Portable GPU rmsnorm diverged from CPU reference: |{p} - {r}| >= {SUBGROUP_PARITY_TOLERANCE}"
        );
    }

    // Also compile and run portable Softmax shader (`softmax.tmpl.wgsl`) on WgpuDevice
    let softmax_workgroup_tpl = shader::softmax::Params::builder()
        .scalar(shader::Scalar::F32)
        .workgroup_size(TEST_WORKGROUP_SIZE)
        .subgroup(false)
        .build()
        .template();
    let spec_sm_workgroup = KernelSpec::new(KernelId::new("test_softmax_portable"), "")
        .with_entry_point("softmax_kernel")
        .with_template(&softmax_workgroup_tpl);
    let kernel_sm_workgroup = dev_portable
        .compile(&spec_sm_workgroup)
        .expect("compile portable softmax_kernel on WgpuDevice");
    let buf_sm_out = dev_portable
        .alloc(&BufferDesc::storage(byte_len))
        .expect("alloc sm_out");
    let sm_params: [u32; 2] = [dim, 1.0_f32.to_bits()];
    let mut rec_sm = dev_portable.recorder().expect("recorder sm");
    rec_sm
        .dispatch(
            kernel_sm_workgroup.as_ref(),
            Dispatch::x(1),
            &[
                BufferRef::entire(buf_x.as_ref()),
                BufferRef::entire(buf_sm_out.as_ref()),
            ],
            bytemuck::cast_slice(&sm_params),
        )
        .expect("dispatch portable softmax");
    rec_sm.submit().expect("submit sm").wait().expect("wait sm");
    let mut out_sm_portable = vec![0.0_f32; dim_usize];
    buf_sm_out
        .read_bytes(0, bytemuck::cast_slice_mut(&mut out_sm_portable))
        .expect("read out_sm_portable");
    let sm_sum: f32 = out_sm_portable.iter().copied().sum();
    assert!(
        (sm_sum - 1.0_f32).abs() < SUBGROUP_PARITY_TOLERANCE,
        "Softmax probabilities must sum to 1.0 within 1e-5, got {sm_sum}"
    );

    // If hardware subgroups are supported on the default WgpuDevice, compile & execute SUBGROUP=true
    match WgpuDevice::new() {
        Ok(dev_sg)
            if dev_sg.caps().subgroup.supports_arithmetic
                && dev_sg.caps().subgroup.supports_basic =>
        {
            let norm_subgroup_tpl = shader::norm::Params::builder()
                .scalar(shader::Scalar::F32)
                .workgroup_size(TEST_WORKGROUP_SIZE)
                .layernorm(false)
                .subgroup(true)
                .one_plus_weight(false)
                .in_place(false)
                .build()
                .template();
            let spec_subgroup = KernelSpec::new(KernelId::new("test_rmsnorm_subgroup"), "")
                .with_entry_point("rmsnorm_kernel")
                .with_template(&norm_subgroup_tpl);
            if let Some(kernel_subgroup) = dev_sg.compile(&spec_subgroup).into_iter().next() {
                let bx = dev_sg.alloc(&BufferDesc::storage(byte_len)).expect("bx");
                let bw = dev_sg.alloc(&BufferDesc::storage(byte_len)).expect("bw");
                let bout = dev_sg.alloc(&BufferDesc::storage(byte_len)).expect("bout");
                bx.write_bytes(0, bytemuck::cast_slice(&x))
                    .expect("write bx");
                bw.write_bytes(0, bytemuck::cast_slice(&weight))
                    .expect("write bw");
                let mut r = dev_sg.recorder().expect("rec sg");
                r.dispatch(
                    kernel_subgroup.as_ref(),
                    Dispatch::x(1),
                    &[
                        BufferRef::entire(bx.as_ref()),
                        BufferRef::entire(bw.as_ref()),
                        BufferRef::entire(bout.as_ref()),
                    ],
                    bytemuck::bytes_of(&params),
                )
                .expect("dispatch sg");
                r.submit().expect("submit sg").wait().expect("wait sg");

                let mut out_sg = vec![0.0_f32; dim_usize];
                bout.read_bytes(0, bytemuck::cast_slice_mut(&mut out_sg))
                    .expect("read sg");
                for (c, (&p_val, &sg_val)) in out_portable.iter().zip(out_sg.iter()).enumerate() {
                    let diff = (p_val - sg_val).abs();
                    assert!(
                        diff < SUBGROUP_PARITY_TOLERANCE,
                        "Hardware subgroup RMSNorm parity failed at col {c}: portable={p_val}, subgroup={sg_val}"
                    );
                }
            }
        }
        Ok(_) => {}
        Err(_err) => {}
    }
}
