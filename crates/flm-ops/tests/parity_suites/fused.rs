//! Fused kernel parity tests: `RMSNorm` + QMV, `SwiGLU` + Down-projection, Fused router.

use flm_ops::{
    kernels::{
        moe::{MAX_MOE_EXPERTS, NUM_EXPERTS, ROUTED_SCALING, TOPK, TOPK_GROUP},
        qgemm::{
            QUANT_GROUP_SIZE, RmsnormQmvCpuInputs, RmsnormQmvTensors, SwigluDownProjCpuInputs,
            SwigluDownProjTensors, rmsnorm_qmv_cpu, rmsnorm_qmv_gpu, swiglu_down_proj_cpu,
            swiglu_down_proj_gpu,
        },
        router::{
            RouterSingleDispatchCpuInputs, RouterSingleDispatchTensors, router_single_dispatch_cpu,
            router_single_dispatch_gpu,
        },
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, TOL_QMV_CPU_GPU_F32, assert_rel_l2};

use super::{FastRng, setup_env, shape1};

#[test]
fn test_fused_rmsnorm_qmv_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let out_features: usize = 128;
    let in_features: usize = 256;
    let eps = 1e-6f32;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);

    let mut rng = FastRng::new(12345);
    let mut x = Vec::with_capacity(in_features);
    let mut norm_weight = Vec::with_capacity(in_features);
    for _ in 0..in_features {
        x.push(rng.next_f32_range(-2.0, 2.0));
        norm_weight.push(rng.next_f32_range(0.5, 1.5));
    }

    let total_words = out_features * words_per_row;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(rng.next_u32());
    }

    let total_groups = out_features * num_groups;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        scales.push(rng.next_f32_range(0.01, 0.05));
        biases.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_out = vec![0.0f32; out_features];
    let mut inputs = RmsnormQmvCpuInputs {
        x: &x,
        norm_weight: &norm_weight,
        eps,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features,
        in_features,
        out: &mut cpu_out,
    };
    rmsnorm_qmv_cpu(&mut inputs).unwrap();

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &x).unwrap();
    let nw_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &norm_weight).unwrap();
    let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(out_features)).unwrap();

    let tensors = RmsnormQmvTensors {
        x: &x_gpu,
        norm_weight: &nw_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    rmsnorm_qmv_gpu(&reg.rmsnorm_qmv, &tensors, out_features, in_features, eps).unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    assert_rel_l2(&gpu_res, &cpu_out, TOL_QMV_CPU_GPU_F32);
}

#[test]
fn test_fused_swiglu_down_proj_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let in_features: usize = 256;
    let out_features: usize = 128;
    let num_groups = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row = in_features.div_ceil(8);

    let mut rng = FastRng::new(67890);
    let mut gate = Vec::with_capacity(in_features);
    let mut up = Vec::with_capacity(in_features);
    for _ in 0..in_features {
        gate.push(rng.next_f32_range(-3.0, 3.0));
        up.push(rng.next_f32_range(-3.0, 3.0));
    }

    let total_words = out_features * words_per_row;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(rng.next_u32());
    }

    let total_groups = out_features * num_groups;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        scales.push(rng.next_f32_range(0.01, 0.05));
        biases.push(rng.next_f32_range(-0.5, 0.5));
    }

    let expert_indices = vec![0u32];
    let mut cpu_out = vec![0.0f32; out_features];
    let mut inputs = SwigluDownProjCpuInputs {
        gate: &gate,
        up: &up,
        expert_indices: &expert_indices,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features,
        in_features,
        out: &mut cpu_out,
    };
    swiglu_down_proj_cpu(&mut inputs).unwrap();

    let gate_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &gate).unwrap();
    let up_gpu = GpuTensor::from_f32(ctx.clone(), shape1(in_features), &up).unwrap();
    let indices_gpu = GpuTensor::from_u32(ctx.clone(), shape1(1), &expert_indices).unwrap();
    let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(out_features)).unwrap();

    let tensors = SwigluDownProjTensors {
        gate: &gate_gpu,
        up: &up_gpu,
        expert_indices: &indices_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    swiglu_down_proj_gpu(&reg.swiglu_down_proj, &tensors, out_features, in_features).unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    assert_rel_l2(&gpu_res, &cpu_out, TOL_QMV_CPU_GPU_F32);
}

#[test]
fn test_fused_swiglu_down_proj_multi_expert_dynamic_routing_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let in_features: usize = 256;
    let out_features: usize = 128;
    let num_experts: usize = 8;
    let num_selected: usize = 4;
    let selected_indices: Vec<u32> = vec![7, 2, 5, 1]; // non-sequential router selection

    let num_groups_per_exp = in_features.div_ceil(QUANT_GROUP_SIZE);
    let words_per_row_per_exp = in_features.div_ceil(8);

    let mut rng = FastRng::new(54321);
    let mut gate = Vec::with_capacity(num_selected * in_features);
    let mut up = Vec::with_capacity(num_selected * in_features);
    for _ in 0..(num_selected * in_features) {
        gate.push(rng.next_f32_range(-3.0, 3.0));
        up.push(rng.next_f32_range(-3.0, 3.0));
    }

    let total_words = num_experts * out_features * words_per_row_per_exp;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(rng.next_u32());
    }

    let total_groups = num_experts * out_features * num_groups_per_exp;
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        scales.push(rng.next_f32_range(0.01, 0.05));
        biases.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_out = vec![0.0f32; num_selected * out_features];
    let mut inputs = SwigluDownProjCpuInputs {
        gate: &gate,
        up: &up,
        expert_indices: &selected_indices,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features,
        in_features,
        out: &mut cpu_out,
    };
    swiglu_down_proj_cpu(&mut inputs).unwrap();

    let gate_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(num_selected * in_features), &gate).unwrap();
    let up_gpu = GpuTensor::from_f32(ctx.clone(), shape1(num_selected * in_features), &up).unwrap();
    let indices_gpu =
        GpuTensor::from_u32(ctx.clone(), shape1(num_selected), &selected_indices).unwrap();
    let w_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_words), &w_q).unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(num_selected * out_features)).unwrap();

    let tensors = SwigluDownProjTensors {
        gate: &gate_gpu,
        up: &up_gpu,
        expert_indices: &indices_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    swiglu_down_proj_gpu(&reg.swiglu_down_proj, &tensors, out_features, in_features).unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    assert_rel_l2(&gpu_res, &cpu_out, TOL_QMV_CPU_GPU_F32);
}

#[test]
fn test_fused_router_single_dispatch_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let hidden_dim = 256;
    let mut rng = FastRng::new(424_242);
    let mut x = Vec::with_capacity(hidden_dim);
    for _ in 0..hidden_dim {
        x.push(rng.next_f32_range(-2.0, 2.0));
    }

    let total_weights = NUM_EXPERTS * hidden_dim;
    let mut gate_weight = Vec::with_capacity(total_weights);
    for _ in 0..total_weights {
        gate_weight.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut expert_bias = Vec::with_capacity(NUM_EXPERTS);
    for _ in 0..NUM_EXPERTS {
        expert_bias.push(rng.next_f32_range(-0.5, 0.5));
    }

    // 1. TOPK_GROUP = 4 (standard group routing)
    let mut cpu_indices = [0u32; TOPK];
    let mut cpu_weights = [0.0f32; TOPK];
    let mut cpu_inputs = RouterSingleDispatchCpuInputs {
        x: &x,
        gate_weight: &gate_weight,
        expert_bias: &expert_bias,
        hidden_dim,
        routed_scaling: ROUTED_SCALING,
        topk_group: TOPK_GROUP,
        out_indices: &mut cpu_indices,
        out_weights: &mut cpu_weights,
    };
    router_single_dispatch_cpu(&mut cpu_inputs);

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(hidden_dim), &x).unwrap();
    let gw_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_weights), &gate_weight).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(NUM_EXPERTS), &expert_bias).unwrap();
    let idx_gpu = GpuTensor::alloc_u32(ctx.clone(), shape1(TOPK)).unwrap();
    let w_gpu = GpuTensor::alloc_f32(ctx, shape1(TOPK)).unwrap();

    let tensors = RouterSingleDispatchTensors {
        x: &x_gpu,
        gate_weight: &gw_gpu,
        expert_bias: &b_gpu,
        out_indices: &idx_gpu,
        out_weights: &w_gpu,
    };

    router_single_dispatch_gpu(
        &reg.fused_moe_router,
        &tensors,
        hidden_dim,
        ROUTED_SCALING,
        TOPK_GROUP,
    )
    .unwrap();

    let gpu_idx_res = idx_gpu.read_u32().unwrap();
    let gpu_w_res = w_gpu.read_f32().unwrap();

    assert_eq!(
        gpu_idx_res.as_slice(),
        &cpu_indices,
        "Fused router top-8 indices mismatch"
    );
    assert_rel_l2(&gpu_w_res, &cpu_weights, TOL_CPU_GPU_F32);

    // 2. TOPK_GROUP = 8 (Trap T5: skip group masking)
    let mut cpu_indices_all = [0u32; TOPK];
    let mut cpu_weights_all = [0.0f32; TOPK];
    let mut cpu_inputs_all = RouterSingleDispatchCpuInputs {
        x: &x,
        gate_weight: &gate_weight,
        expert_bias: &expert_bias,
        hidden_dim,
        routed_scaling: ROUTED_SCALING,
        topk_group: 8,
        out_indices: &mut cpu_indices_all,
        out_weights: &mut cpu_weights_all,
    };
    router_single_dispatch_cpu(&mut cpu_inputs_all);

    router_single_dispatch_gpu(
        &reg.fused_moe_router,
        &tensors,
        hidden_dim,
        ROUTED_SCALING,
        8,
    )
    .unwrap();

    let gpu_idx_all = idx_gpu.read_u32().unwrap();
    let gpu_w_all = w_gpu.read_f32().unwrap();

    assert_eq!(
        gpu_idx_all.as_slice(),
        &cpu_indices_all,
        "Fused router all-groups top-8 indices mismatch"
    );
    assert_rel_l2(&gpu_w_all, &cpu_weights_all, TOL_CPU_GPU_F32);
}

#[test]
fn test_fused_router_single_dispatch_256_experts_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let hidden_dim = 256;
    let num_experts = MAX_MOE_EXPERTS;
    let mut rng = FastRng::new(350_256);
    let mut x = Vec::with_capacity(hidden_dim);
    for _ in 0..hidden_dim {
        x.push(rng.next_f32_range(-2.0, 2.0));
    }

    let total_weights = num_experts * hidden_dim;
    let mut gate_weight = Vec::with_capacity(total_weights);
    for _ in 0..total_weights {
        gate_weight.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut expert_bias = Vec::with_capacity(num_experts);
    for i in 0..num_experts {
        // Boost upper groups (experts 128..256) so topk_group = 4 selects groups >= 4.
        let group_boost = if i >= NUM_EXPERTS { 0.75 } else { -0.25 };
        expert_bias.push(rng.next_f32_range(-0.3, 0.3) + group_boost);
    }

    let mut cpu_indices = [0u32; TOPK];
    let mut cpu_weights = [0.0f32; TOPK];
    let mut cpu_inputs = RouterSingleDispatchCpuInputs {
        x: &x,
        gate_weight: &gate_weight,
        expert_bias: &expert_bias,
        hidden_dim,
        routed_scaling: ROUTED_SCALING,
        topk_group: TOPK_GROUP,
        out_indices: &mut cpu_indices,
        out_weights: &mut cpu_weights,
    };
    router_single_dispatch_cpu(&mut cpu_inputs);
    assert!(
        cpu_indices.iter().any(|&idx| idx as usize >= NUM_EXPERTS),
        "Expected 256-expert test fixture to select experts >= 128, got {cpu_indices:?}"
    );

    let x_gpu = GpuTensor::from_f32(ctx.clone(), shape1(hidden_dim), &x).unwrap();
    let gw_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_weights), &gate_weight).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(num_experts), &expert_bias).unwrap();
    let idx_gpu = GpuTensor::alloc_u32(ctx.clone(), shape1(TOPK)).unwrap();
    let w_gpu = GpuTensor::alloc_f32(ctx, shape1(TOPK)).unwrap();

    let tensors = RouterSingleDispatchTensors {
        x: &x_gpu,
        gate_weight: &gw_gpu,
        expert_bias: &b_gpu,
        out_indices: &idx_gpu,
        out_weights: &w_gpu,
    };

    router_single_dispatch_gpu(
        &reg.fused_moe_router,
        &tensors,
        hidden_dim,
        ROUTED_SCALING,
        TOPK_GROUP,
    )
    .unwrap();

    let gpu_idx_res = idx_gpu.read_u32().unwrap();
    let gpu_w_res = w_gpu.read_f32().unwrap();

    assert_eq!(
        gpu_idx_res.as_slice(),
        &cpu_indices,
        "256-expert fused router top-8 indices mismatch"
    );
    assert_rel_l2(&gpu_w_res, &cpu_weights, TOL_CPU_GPU_F32);
}

#[test]
fn test_swiglu_down_proj_and_qmv_affine8_multi_row_wg128_parity() {
    use flm_ops::kernels::{
        affine8::{
            compile_qmv_affine8_kernel_with_wg, qmv_affine8_cpu, qmv_affine8_gpu,
            qmv_affine8_workgroups_x, quantize_affine8_cpu,
        },
        qgemm::{compile_swiglu_down_proj_kernel_with_wg, swiglu_down_proj_workgroups_x},
    };

    let Some((ctx, _reg)) = setup_env() else {
        return;
    };
    let supports_subgroup =
        ctx.caps().subgroup.supports_basic && ctx.caps().subgroup.supports_arithmetic;

    let out_features = 128usize;
    let in_features = 512usize;
    let num_experts = 4usize;
    let num_selected = 2usize;
    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = in_features.div_euclid(32);
    assert_eq!(words_per_row, 64);
    let in_features_u32 = u32::try_from(in_features).unwrap_or(0);
    let out_features_u32 = u32::try_from(out_features).unwrap_or(0);
    assert_eq!(
        swiglu_down_proj_workgroups_x(128, out_features_u32, in_features_u32),
        out_features_u32.div_ceil(2)
    );

    let mut rng = FastRng::new(115_001);
    let mut gate = Vec::with_capacity(num_selected * in_features);
    let mut up = Vec::with_capacity(num_selected * in_features);
    for _ in 0..(num_selected * in_features) {
        gate.push(rng.next_f32_range(-1.5, 1.5));
        up.push(rng.next_f32_range(-1.5, 1.5));
    }
    let selected_indices = vec![1u32, 3u32];
    let total_words = num_experts * out_features * words_per_row;
    let total_groups = num_experts * out_features * groups_per_row;
    let mut w_q = Vec::with_capacity(total_words);
    for _ in 0..total_words {
        w_q.push(rng.next_u32());
    }
    let mut scales = Vec::with_capacity(total_groups);
    let mut biases = Vec::with_capacity(total_groups);
    for _ in 0..total_groups {
        scales.push(rng.next_f32_range(0.01, 0.15));
        biases.push(rng.next_f32_range(-0.4, 0.4));
    }

    let mut cpu_out = vec![0.0f32; num_selected * out_features];
    let mut inputs = SwigluDownProjCpuInputs {
        gate: &gate,
        up: &up,
        expert_indices: &selected_indices,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        out_features,
        in_features,
        out: &mut cpu_out,
    };
    swiglu_down_proj_cpu(&mut inputs).unwrap();

    let kernel_128 =
        compile_swiglu_down_proj_kernel_with_wg(ctx.as_ref(), 128, supports_subgroup).unwrap();
    assert_eq!(kernel_128.workgroup_size()[0], 128);

    let gate_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(num_selected * in_features), &gate).unwrap();
    let up_gpu = GpuTensor::from_f32(ctx.clone(), shape1(num_selected * in_features), &up).unwrap();
    let indices_gpu =
        GpuTensor::from_u32(ctx.clone(), shape1(num_selected), &selected_indices).unwrap();
    let w_gpu = GpuTensor::from_u32(
        ctx.clone(),
        flm_common::Shape::from([num_experts, out_features * words_per_row]),
        &w_q,
    )
    .unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &scales).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_groups), &biases).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(num_selected * out_features)).unwrap();

    let tensors = SwigluDownProjTensors {
        gate: &gate_gpu,
        up: &up_gpu,
        expert_indices: &indices_gpu,
        w_q: &w_gpu,
        scales: &s_gpu,
        biases: &b_gpu,
        out: &out_gpu,
    };
    swiglu_down_proj_gpu(kernel_128.as_ref(), &tensors, out_features, in_features).unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    assert_rel_l2(&gpu_res, &cpu_out, TOL_QMV_CPU_GPU_F32);

    // Also verify qmv_affine8 with WORKGROUP_SIZE = 128 and active_u32_per_row = 64 (in_features = 256)
    let aff_in = 256usize;
    let aff_out = 64usize;
    let aff_in_u32 = u32::try_from(aff_in).unwrap_or(0);
    let aff_out_u32 = match u32::try_from(aff_out).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    assert_eq!(
        qmv_affine8_workgroups_x(128, aff_out_u32, aff_in_u32),
        aff_out_u32.div_ceil(2)
    );
    let mut aff_x = Vec::with_capacity(aff_in);
    for _ in 0..aff_in {
        aff_x.push(rng.next_f32_range(-1.0, 1.0));
    }
    let mut aff_w = Vec::with_capacity(aff_out * aff_in);
    for _ in 0..(aff_out * aff_in) {
        aff_w.push(rng.next_f32_range(-0.5, 0.5));
    }
    let quant = quantize_affine8_cpu(
        &aff_w,
        aff_out,
        aff_in,
        flm_quant::Estimator::RoundToNearest,
    )
    .unwrap();
    let mut aff_cpu_out = vec![0.0f32; aff_out];
    qmv_affine8_cpu(
        &aff_x,
        &quant.w_q,
        &quant.scales,
        &quant.biases,
        &mut aff_cpu_out,
        aff_out,
        aff_in,
    )
    .unwrap();

    let aff_kernel_128 =
        compile_qmv_affine8_kernel_with_wg(ctx.as_ref(), 128, supports_subgroup, false).unwrap();
    let aff_input_gpu = GpuTensor::from_f32(ctx.clone(), shape1(aff_in), &aff_x).unwrap();
    let aff_weights_gpu =
        GpuTensor::from_u32(ctx.clone(), shape1(quant.w_q.len()), &quant.w_q).unwrap();
    let aff_scales_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(quant.scales.len()), &quant.scales).unwrap();
    let aff_biases_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(quant.biases.len()), &quant.biases).unwrap();
    let aff_out_gpu = GpuTensor::alloc_f32(ctx, shape1(aff_out)).unwrap();

    qmv_affine8_gpu(
        aff_kernel_128.as_ref(),
        &aff_input_gpu,
        (&aff_weights_gpu, &aff_scales_gpu, &aff_biases_gpu),
        &aff_out_gpu,
        None,
        (aff_out, aff_in),
    )
    .unwrap();

    let aff_gpu_res = aff_out_gpu.read_f32().unwrap();
    let aff_max_err = aff_gpu_res
        .iter()
        .zip(aff_cpu_out.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        aff_max_err < 1e-4,
        "qmv_affine8 WG=128 ROWS_PER_WORKGROUP=2 max_abs_err {aff_max_err} >= 1e-4"
    );
}
