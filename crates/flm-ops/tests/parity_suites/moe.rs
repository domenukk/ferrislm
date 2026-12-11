//! Mixture-of-experts router, expert sorting, and token combine parity tests.

use flm_common::Shape;
use flm_ops::{
    kernels::moe::{
        NUM_EXPERTS, ROUTED_SCALING, SORT_BY_EXPERT_THRESHOLD, TOPK, TOPK_GROUP,
        compute_expert_sort_order, moe_combine_cpu, moe_combine_gpu, router_sigmoid_group_cpu,
        router_sigmoid_group_gpu, router_softmax_topk_cpu, router_softmax_topk_gpu,
        sort_by_expert_cpu, sort_by_expert_gpu, unsort_cpu, unsort_gpu,
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, rel_l2};

use super::{FastRng, setup_env, shape1};

#[test]
fn test_moe_router_traps_and_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let mut rng = FastRng::new(2024);
    let mut logits = Vec::with_capacity(NUM_EXPERTS);
    let mut expert_bias = Vec::with_capacity(NUM_EXPERTS);
    for _ in 0..NUM_EXPERTS {
        logits.push(rng.next_f32_range(-6.0, 6.0));
        expert_bias.push(rng.next_f32_range(-0.5, 0.5));
    }

    // 1. Test standard routing with TOPK_GROUP = 4 (Trap T5 group masking, T6 bias, T7 epsilon)
    let mut cpu_indices = [0u32; TOPK];
    let mut cpu_weights = [0.0f32; TOPK];
    router_sigmoid_group_cpu(
        &logits,
        &expert_bias,
        ROUTED_SCALING,
        TOPK_GROUP,
        &mut cpu_indices,
        &mut cpu_weights,
    );

    let l_gpu = GpuTensor::from_f32(ctx.clone(), shape1(NUM_EXPERTS), &logits).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(NUM_EXPERTS), &expert_bias).unwrap();
    let idx_gpu = GpuTensor::alloc_u32(ctx.clone(), shape1(TOPK)).unwrap();
    let w_gpu = GpuTensor::alloc_f32(ctx, shape1(TOPK)).unwrap();

    router_sigmoid_group_gpu(
        &reg.moe_router,
        &l_gpu,
        &b_gpu,
        &idx_gpu,
        &w_gpu,
        ROUTED_SCALING,
        TOPK_GROUP,
    )
    .unwrap();

    let gpu_idx_res = idx_gpu.read_u32().unwrap();
    let gpu_w_res = w_gpu.read_f32().unwrap();

    assert_eq!(
        gpu_idx_res.as_slice(),
        &cpu_indices,
        "Router top-8 indices mismatch"
    );
    let diff = rel_l2(&gpu_w_res, &cpu_weights);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Router weights rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );

    // 2. Test Trap T5 branch: topk_group == NUM_GROUPS (skip group masking)
    let mut cpu_indices_all = [0u32; TOPK];
    let mut cpu_weights_all = [0.0f32; TOPK];
    router_sigmoid_group_cpu(
        &logits,
        &expert_bias,
        ROUTED_SCALING,
        8, // NUM_GROUPS
        &mut cpu_indices_all,
        &mut cpu_weights_all,
    );

    router_sigmoid_group_gpu(
        &reg.moe_router,
        &l_gpu,
        &b_gpu,
        &idx_gpu,
        &w_gpu,
        ROUTED_SCALING,
        8,
    )
    .unwrap();
    let gpu_idx_all = idx_gpu.read_u32().unwrap();
    let gpu_w_all = w_gpu.read_f32().unwrap();

    assert_eq!(gpu_idx_all.as_slice(), &cpu_indices_all);
    let diff_all = rel_l2(&gpu_w_all, &cpu_weights_all);
    assert!(diff_all < TOL_CPU_GPU_F32);
}

#[test]
fn test_sort_by_expert_and_unsort_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let total_tokens = 64; // Threshold count >= 64
    assert!(total_tokens >= SORT_BY_EXPERT_THRESHOLD);
    let hidden_dim = 128;
    let num_experts = 16;

    let mut rng = FastRng::new(888_123);
    let mut expert_indices = Vec::with_capacity(total_tokens);
    for _ in 0..total_tokens {
        expert_indices.push(rng.next_u32() % u32::try_from(num_experts).unwrap());
    }

    let mut input_x = Vec::with_capacity(total_tokens * hidden_dim);
    for _ in 0..(total_tokens * hidden_dim) {
        input_x.push(rng.next_f32_range(-5.0, 5.0));
    }

    let (_sorted_indices, order, inv_order) = compute_expert_sort_order(&expert_indices);

    // CPU gather-sort and unsort
    let mut sorted_x_cpu = vec![0.0f32; total_tokens * hidden_dim];
    sort_by_expert_cpu(&input_x, &order, hidden_dim, &mut sorted_x_cpu);

    let mut unsorted_x_cpu = vec![0.0f32; total_tokens * hidden_dim];
    unsort_cpu(&sorted_x_cpu, &inv_order, hidden_dim, &mut unsorted_x_cpu);

    // Assert CPU round-trip identity
    assert_eq!(unsorted_x_cpu, input_x);

    // GPU gather-sort
    let in_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[total_tokens, hidden_dim]).unwrap(),
        &input_x,
    )
    .unwrap();
    let order_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_tokens), &order).unwrap();
    let sorted_gpu = GpuTensor::alloc_f32(
        ctx.clone(),
        Shape::new(&[total_tokens, hidden_dim]).unwrap(),
    )
    .unwrap();

    sort_by_expert_gpu(
        &reg.sort_by_expert,
        &in_gpu,
        &order_gpu,
        &sorted_gpu,
        total_tokens,
        hidden_dim,
    )
    .unwrap();

    let sorted_res = sorted_gpu.read_f32().unwrap();
    let diff_sort = rel_l2(&sorted_res, &sorted_x_cpu);
    assert!(
        diff_sort < TOL_CPU_GPU_F32,
        "sort_by_expert rel_l2 {diff_sort} >= {TOL_CPU_GPU_F32}"
    );

    // GPU scatter-unsort
    let inv_order_gpu = GpuTensor::from_u32(ctx.clone(), shape1(total_tokens), &inv_order).unwrap();
    let unsorted_gpu =
        GpuTensor::alloc_f32(ctx, Shape::new(&[total_tokens, hidden_dim]).unwrap()).unwrap();

    unsort_gpu(
        &reg.unsort,
        &sorted_gpu,
        &inv_order_gpu,
        &unsorted_gpu,
        total_tokens,
        hidden_dim,
    )
    .unwrap();

    let unsorted_res = unsorted_gpu.read_f32().unwrap();
    let diff_unsort = rel_l2(&unsorted_res, &unsorted_x_cpu);
    assert!(
        diff_unsort < TOL_CPU_GPU_F32,
        "unsort rel_l2 {diff_unsort} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_moe_combine_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let total_tokens = 4;
    let top_k = 8;
    let hidden_dim = 1536;

    let mut rng = FastRng::new(60606);
    let mut expert_outputs = Vec::with_capacity(total_tokens * top_k * hidden_dim);
    for _ in 0..(total_tokens * top_k * hidden_dim) {
        expert_outputs.push(rng.next_f32_range(-2.0, 2.0));
    }

    let mut weights = Vec::with_capacity(total_tokens * top_k);
    for _ in 0..(total_tokens * top_k) {
        weights.push(rng.next_f32_range(0.0, 1.0));
    }

    // CPU moe_combine
    let mut cpu_out = vec![0.0f32; total_tokens * hidden_dim];
    moe_combine_cpu(
        &expert_outputs,
        &weights,
        total_tokens,
        top_k,
        hidden_dim,
        &mut cpu_out,
    );

    // GPU moe_combine
    let exp_out_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[total_tokens, top_k, hidden_dim]).unwrap(),
        &expert_outputs,
    )
    .unwrap();
    let weights_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[total_tokens, top_k]).unwrap(),
        &weights,
    )
    .unwrap();
    let out_gpu = GpuTensor::alloc_f32(
        ctx.clone(),
        Shape::new(&[total_tokens, hidden_dim]).unwrap(),
    )
    .unwrap();

    moe_combine_gpu(
        &reg.moe_combine,
        &exp_out_gpu,
        &weights_gpu,
        &out_gpu,
        total_tokens,
        top_k,
        hidden_dim,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "moe_combine rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );

    // Verify router_resolve_slots_kernel renormalizes router_weights in shared memory when experts miss
    let raw_indices = [0u32, 1, 2, 3, 4, 5, 6, 7];
    let mut lut = vec![0x8000_0000u32; 16];
    lut[0] = 10;
    lut[1] = 11;
    lut[2] = 12;
    let raw_w = [0.20f32, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10];
    let total_w0: f32 = raw_w.iter().sum();
    let hit_w0: f32 = raw_w[..3].iter().sum();
    let expected_scale = total_w0 / hit_w0;

    let idx_buf =
        gpu_compute::TypedBuffer::<u32>::storage_from(ctx.as_ref(), &raw_indices).unwrap();
    let lut_buf = gpu_compute::TypedBuffer::<u32>::storage_from(ctx.as_ref(), &lut).unwrap();
    let slots_buf = gpu_compute::TypedBuffer::<u32>::storage(ctx.as_ref(), top_k).unwrap();
    let masks_buf =
        gpu_compute::TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[0u32; 4]).unwrap();
    let w_buf = gpu_compute::TypedBuffer::<f32>::storage_from(ctx.as_ref(), &raw_w).unwrap();
    let verify_params = flm_ops::kernels::sampling::RouterResolveParams {
        layer_idx: 0,
        top_k: u32::try_from(top_k).unwrap(),
        lut_stride: 16,
        slots_per_chunk: 0,
    };
    let mut cmd = gpu_compute::CommandStream::new(ctx);
    cmd.reset().unwrap();
    cmd.dispatch_with(
        reg.router_resolve_slots.as_ref(),
        gpu_compute::Dispatch::linear(1),
        &[&idx_buf, &lut_buf, &slots_buf, &masks_buf, &w_buf],
        bytemuck::bytes_of(&verify_params),
    )
    .unwrap();
    cmd.submit_async().unwrap();
    cmd.wait().unwrap();
    let verify_w = w_buf.read().unwrap();
    assert_eq!(
        verify_w.as_slice(),
        &raw_w,
        "StreamMode::Verify must preserve raw router_weights for host repair"
    );

    let soft_miss_params = flm_ops::kernels::sampling::RouterResolveParams {
        layer_idx: 0,
        top_k: u32::try_from(top_k).unwrap()
            | flm_ops::kernels::sampling::ROUTER_RESOLVE_SOFT_MISS_BIT,
        lut_stride: 16,
        slots_per_chunk: 0,
    };
    cmd.reset().unwrap();
    cmd.dispatch_with(
        reg.router_resolve_slots.as_ref(),
        gpu_compute::Dispatch::linear(1),
        &[&idx_buf, &lut_buf, &slots_buf, &masks_buf, &w_buf],
        bytemuck::bytes_of(&soft_miss_params),
    )
    .unwrap();
    cmd.submit_async().unwrap();
    cmd.wait().unwrap();
    let resolved_w = w_buf.read().unwrap();
    for (k, (&res_wk, &raw_wk)) in resolved_w.iter().zip(raw_w.iter()).enumerate().take(3) {
        assert!(
            (res_wk - raw_wk * expected_scale).abs() < 1e-5,
            "Hit weight {k} must be scaled by {expected_scale}: got {res_wk}"
        );
    }
    for (k, &res_wk) in resolved_w.iter().enumerate().take(top_k).skip(3) {
        assert_eq!(res_wk.to_bits(), 0, "Missed weight {k} must be zeroed");
    }
}

#[test]
fn test_router_softmax_topk_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let num_experts = 8usize;
    let top_k = 2usize;
    let mut rng = FastRng::new(777_888);
    let mut logits = Vec::with_capacity(num_experts);
    for _ in 0..num_experts {
        logits.push(rng.next_f32_range(-4.0, 4.0));
    }

    // 1. Normalized top-k
    let mut cpu_indices = vec![0u32; top_k];
    let mut cpu_weights = vec![0.0f32; top_k];
    router_softmax_topk_cpu(&logits, top_k, true, &mut cpu_indices, &mut cpu_weights);

    let l_gpu = GpuTensor::from_f32(ctx.clone(), shape1(num_experts), &logits).unwrap();
    let idx_gpu = GpuTensor::alloc_u32(ctx.clone(), shape1(top_k)).unwrap();
    let w_gpu = GpuTensor::alloc_f32(ctx, shape1(top_k)).unwrap();

    router_softmax_topk_gpu(&reg.softmax_topk, &l_gpu, &idx_gpu, &w_gpu, top_k, true).unwrap();

    let gpu_idx = idx_gpu.read_u32().unwrap();
    let gpu_w = w_gpu.read_f32().unwrap();

    assert_eq!(gpu_idx, cpu_indices);
    let diff = rel_l2(&gpu_w, &cpu_weights);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "softmax_topk weights rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );

    // 2. Unnormalized top-k
    let mut cpu_indices_unnorm = vec![0u32; top_k];
    let mut cpu_weights_unnorm = vec![0.0f32; top_k];
    router_softmax_topk_cpu(
        &logits,
        top_k,
        false,
        &mut cpu_indices_unnorm,
        &mut cpu_weights_unnorm,
    );

    router_softmax_topk_gpu(&reg.softmax_topk, &l_gpu, &idx_gpu, &w_gpu, top_k, false).unwrap();

    let gpu_idx_unnorm = idx_gpu.read_u32().unwrap();
    let gpu_w_unnorm = w_gpu.read_f32().unwrap();

    assert_eq!(gpu_idx_unnorm, cpu_indices_unnorm);
    let diff_unnorm = rel_l2(&gpu_w_unnorm, &cpu_weights_unnorm);
    assert!(
        diff_unnorm < TOL_CPU_GPU_F32,
        "softmax_topk unnorm weights rel_l2 {diff_unnorm} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_moe_router_tie_hazard_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    // 1. Identical zero logits/biases (all experts tie at exact 0.5)
    let logits_zero = vec![0.0f32; NUM_EXPERTS];
    let bias_zero = vec![0.0f32; NUM_EXPERTS];
    let mut cpu_idx = [0u32; TOPK];
    let mut cpu_w = [0.0f32; TOPK];
    router_sigmoid_group_cpu(
        &logits_zero,
        &bias_zero,
        ROUTED_SCALING,
        TOPK_GROUP,
        &mut cpu_idx,
        &mut cpu_w,
    );

    let l_gpu = GpuTensor::from_f32(ctx.clone(), shape1(NUM_EXPERTS), &logits_zero).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(NUM_EXPERTS), &bias_zero).unwrap();
    let idx_gpu = GpuTensor::alloc_u32(ctx.clone(), shape1(TOPK)).unwrap();
    let w_gpu = GpuTensor::alloc_f32(ctx, shape1(TOPK)).unwrap();

    router_sigmoid_group_gpu(
        &reg.moe_router,
        &l_gpu,
        &b_gpu,
        &idx_gpu,
        &w_gpu,
        ROUTED_SCALING,
        TOPK_GROUP,
    )
    .unwrap();

    let gpu_idx = idx_gpu.read_u32().unwrap();
    let gpu_w = w_gpu.read_f32().unwrap();

    assert_eq!(
        gpu_idx.as_slice(),
        &cpu_idx,
        "Exact tie all-zero router indices mismatch"
    );
    let diff = rel_l2(&gpu_w, &cpu_w);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "Exact tie weights rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );

    // Ensure all 8 chosen experts are unique (no duplicated picks)
    let mut unique_experts = gpu_idx;
    unique_experts.sort_unstable();
    unique_experts.dedup();
    assert_eq!(
        unique_experts.len(),
        TOPK,
        "Router elected duplicated lanes under exact tie hazard!"
    );
}
