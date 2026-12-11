// verification-level: V3
//! Parity and Gate R tests for `L169.C.1`: Multi-Workgroup Coalesced MoE Router
//! (`router_gemv_logits_kernel` + `router_topk_group_select_kernel`).

use std::sync::Arc;

use flm_common::{Result, Shape};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{
        dispatch_kernel_sync,
        moe::{
            FusedRouterParams, ID_FUSED_MOE_ROUTER, ID_ROUTER_GEMV_LOGITS,
            ID_ROUTER_TOPK_GROUP_SELECT, MOE_ROUTER_WORKGROUP_SIZE, NUM_GROUPS, ROUTED_SCALING,
            ROUTER_DENOM_EPS, ROUTER_GEMV_LOGITS_ENTRY, ROUTER_TOPK_GROUP_SELECT_ENTRY,
            RouterSingleDispatchTensors, TOPK,
        },
        router::{
            router_gemv_logits_cpu, router_sigmoid_group_cpu, router_softmax_topk_cpu,
            router_split_dispatch_gpu, router_split_gemv_cpu,
        },
    },
    shader,
};
use gpu_compute::{ComputeDevice, Dispatch, KernelSource, KernelSpec, vulkan::Context};

const TEST_HIDDEN_DIM: usize = 256;
const WEIGHT_TOLERANCE: f32 = 1e-6;

struct CompiledSplitRouter {
    fused: Arc<dyn gpu_compute::ComputeKernel>,
    gemv: Arc<dyn gpu_compute::ComputeKernel>,
    select: Arc<dyn gpu_compute::ComputeKernel>,
}

fn compile_router_suite(
    device: &dyn ComputeDevice,
    num_experts: usize,
    subgroup: bool,
) -> Result<CompiledSplitRouter> {
    let num_experts_u32 = u32::try_from(num_experts)
        .map_err(|e| flm_common::Error::Compute(format!("num_experts overflow: {e}")))?;
    let num_groups_u32 = u32::try_from(NUM_GROUPS)
        .map_err(|e| flm_common::Error::Compute(format!("NUM_GROUPS overflow: {e}")))?;
    let experts_per_group_u32 = num_experts_u32.div_euclid(num_groups_u32);
    let top_k_u32 = u32::try_from(TOPK)
        .map_err(|e| flm_common::Error::Compute(format!("TOPK overflow: {e}")))?;

    let fused_wgsl = shader::moe::Params::builder()
        .scalar(shader::moe::Scalar::F32)
        .workgroup_size(MOE_ROUTER_WORKGROUP_SIZE)
        .num_experts(num_experts_u32)
        .num_groups(num_groups_u32)
        .experts_per_group(experts_per_group_u32)
        .top_k(top_k_u32)
        .fused_router(true)
        .softmax_router(false)
        .subgroup(subgroup)
        .build()
        .expand()
        .map_err(|e| flm_common::Error::Compute(format!("expand fused moe shader: {e}")))?;

    let gemv_wgsl = shader::moe::Params::builder()
        .scalar(shader::moe::Scalar::F32)
        .workgroup_size(MOE_ROUTER_WORKGROUP_SIZE)
        .num_experts(num_experts_u32)
        .num_groups(num_groups_u32)
        .experts_per_group(experts_per_group_u32)
        .top_k(0)
        .fused_router(true)
        .softmax_router(true)
        .subgroup(subgroup)
        .build()
        .expand()
        .map_err(|e| {
            flm_common::Error::Compute(format!("expand router_gemv_logits shader: {e}"))
        })?;

    let select_wgsl = shader::moe::Params::builder()
        .scalar(shader::moe::Scalar::F32)
        .workgroup_size(MOE_ROUTER_WORKGROUP_SIZE)
        .num_experts(num_experts_u32)
        .num_groups(num_groups_u32)
        .experts_per_group(experts_per_group_u32)
        .top_k(top_k_u32)
        .fused_router(true)
        .softmax_router(true)
        .subgroup(subgroup)
        .build()
        .expand()
        .map_err(|e| {
            flm_common::Error::Compute(format!("expand router_topk_group_select shader: {e}"))
        })?;

    let fused = device
        .compile(&KernelSpec {
            id: ID_FUSED_MOE_ROUTER,
            entry_point: "router_sigmoid_group_kernel",
            source: KernelSource::Wgsl {
                source: &fused_wgsl,
                template: None,
            },
        })
        .map_err(|e| flm_common::Error::Compute(format!("compile fused router: {e}")))?;
    let gemv = device
        .compile(&KernelSpec {
            id: ID_ROUTER_GEMV_LOGITS,
            entry_point: ROUTER_GEMV_LOGITS_ENTRY,
            source: KernelSource::Wgsl {
                source: &gemv_wgsl,
                template: None,
            },
        })
        .map_err(|e| flm_common::Error::Compute(format!("compile router_gemv_logits: {e}")))?;
    let select = device
        .compile(&KernelSpec {
            id: ID_ROUTER_TOPK_GROUP_SELECT,
            entry_point: ROUTER_TOPK_GROUP_SELECT_ENTRY,
            source: KernelSource::Wgsl {
                source: &select_wgsl,
                template: None,
            },
        })
        .map_err(|e| {
            flm_common::Error::Compute(format!("compile router_topk_group_select: {e}"))
        })?;

    Ok(CompiledSplitRouter {
        fused,
        gemv,
        select,
    })
}

fn build_deterministic_inputs(
    num_experts: usize,
    hidden_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let mut x = Vec::with_capacity(hidden_dim);
    for col in 0..hidden_dim {
        let raw_col = u16::try_from((col * 17 + 5) % 97)
            .map_err(|e| flm_common::Error::Compute(format!("col overflow: {e}")))?;
        let v = f32::from(raw_col) * 0.02 - 0.95;
        x.push(v);
    }
    let mut gate_weight = Vec::with_capacity(num_experts * hidden_dim);
    for e in 0..num_experts {
        let e_u16 = u16::try_from(e)
            .map_err(|e_err| flm_common::Error::Compute(format!("expert overflow: {e_err}")))?;
        for col in 0..hidden_dim {
            let raw = u16::try_from((e * 131 + col * 37 + 11) % 251)
                .map_err(|e_err| flm_common::Error::Compute(format!("raw overflow: {e_err}")))?;
            let v = (f32::from(raw) - 125.0) * 0.008 + f32::from(e_u16) * 1e-4;
            gate_weight.push(v);
        }
    }
    let mut expert_bias = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let raw = u16::try_from((e * 29 + 7) % 53)
            .map_err(|e_err| flm_common::Error::Compute(format!("bias overflow: {e_err}")))?;
        expert_bias.push((f32::from(raw) - 26.0) * 0.01);
    }
    Ok((x, gate_weight, expert_bias))
}

fn assert_split_router_case(
    device: &Arc<dyn ComputeDevice>,
    num_experts: usize,
    is_softmax: bool,
    topk_group: usize,
    subgroup: bool,
) -> Result<()> {
    let suite = compile_router_suite(device.as_ref(), num_experts, subgroup)?;
    let (x, gate_weight, expert_bias) = build_deterministic_inputs(num_experts, TEST_HIDDEN_DIM)?;

    // 1. CPU reference
    let mut cpu_logits = vec![0.0f32; num_experts];
    router_gemv_logits_cpu(&x, &gate_weight, TEST_HIDDEN_DIM, &mut cpu_logits);
    let mut cpu_indices = [0u32; TOPK];
    let mut cpu_weights = [0.0f32; TOPK];
    if is_softmax {
        router_softmax_topk_cpu(&cpu_logits, TOPK, true, &mut cpu_indices, &mut cpu_weights);
        for w in &mut cpu_weights {
            *w *= ROUTED_SCALING;
        }
    } else {
        router_sigmoid_group_cpu(
            &cpu_logits,
            &expert_bias,
            ROUTED_SCALING,
            topk_group,
            &mut cpu_indices,
            &mut cpu_weights,
        );
    }

    // 2. Upload GPU buffers
    let x_gpu = GpuTensor::from_f32(Arc::clone(device), Shape::new(&[TEST_HIDDEN_DIM])?, &x)?;
    let w_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[num_experts, TEST_HIDDEN_DIM])?,
        &gate_weight,
    )?;
    let bias_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[num_experts])?,
        &expert_bias,
    )?;
    let logits_gpu = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::new(&[num_experts])?,
        &vec![0.0f32; num_experts],
    )?;

    let fused_idx_gpu =
        GpuTensor::from_u32(Arc::clone(device), Shape::new(&[TOPK])?, &[0u32; TOPK])?;
    let fused_w_gpu =
        GpuTensor::from_f32(Arc::clone(device), Shape::new(&[TOPK])?, &[0.0f32; TOPK])?;

    let split_idx_gpu =
        GpuTensor::from_u32(Arc::clone(device), Shape::new(&[TOPK])?, &[0u32; TOPK])?;
    let split_w_gpu =
        GpuTensor::from_f32(Arc::clone(device), Shape::new(&[TOPK])?, &[0.0f32; TOPK])?;

    let hidden_dim_u32 = u32::try_from(TEST_HIDDEN_DIM)
        .map_err(|e| flm_common::Error::Compute(format!("hidden_dim overflow: {e}")))?;
    let topk_group_u32 = u32::try_from(topk_group)
        .map_err(|e| flm_common::Error::Compute(format!("topk_group overflow: {e}")))?;
    let num_experts_u32 = u32::try_from(num_experts)
        .map_err(|e| flm_common::Error::Compute(format!("num_experts overflow: {e}")))?;
    let top_k_u32 = u32::try_from(TOPK)
        .map_err(|e| flm_common::Error::Compute(format!("TOPK overflow: {e}")))?;

    let params = FusedRouterParams {
        hidden_dim: hidden_dim_u32,
        routed_scaling: ROUTED_SCALING,
        topk_group: topk_group_u32,
        router_denom_eps: ROUTER_DENOM_EPS,
        slot_base: 0,
        num_experts: num_experts_u32,
        is_softmax: u32::from(is_softmax),
        top_k: top_k_u32,
    };

    let mut split_cpu_logits = vec![0.0f32; num_experts];
    let mut split_cpu_indices = [0u32; TOPK];
    let mut split_cpu_weights = [0.0f32; TOPK];
    router_split_gemv_cpu(
        &x,
        &gate_weight,
        &expert_bias,
        &params,
        &mut split_cpu_logits,
        &mut split_cpu_indices,
        &mut split_cpu_weights,
    );
    assert_eq!(split_cpu_indices, cpu_indices);

    // 3. Single-dispatch fused_moe_router
    dispatch_kernel_sync(
        device.as_ref(),
        suite.fused.as_ref(),
        Dispatch::linear(1),
        &[&x_gpu, &w_gpu, &bias_gpu, &fused_idx_gpu, &fused_w_gpu],
        &params,
    )?;

    // 4. Two-pass split router (router_gemv_logits + router_topk_group_select)
    let split_tensors = RouterSingleDispatchTensors {
        x: &x_gpu,
        gate_weight: &w_gpu,
        expert_bias: &bias_gpu,
        out_indices: &split_idx_gpu,
        out_weights: &split_w_gpu,
    };
    router_split_dispatch_gpu(
        suite.gemv.as_ref(),
        suite.select.as_ref(),
        &split_tensors,
        &logits_gpu,
        &params,
    )?;

    let fused_idx = fused_idx_gpu.read_u32()?;
    let fused_w = fused_w_gpu.read_f32()?;
    let split_idx = split_idx_gpu.read_u32()?;
    let split_w = split_w_gpu.read_f32()?;

    assert_eq!(
        split_idx.as_slice(),
        &cpu_indices,
        "split router indices mismatch vs CPU (num_experts={num_experts}, is_softmax={is_softmax}, topk_group={topk_group}, subgroup={subgroup})"
    );
    assert_eq!(
        split_idx, fused_idx,
        "split router indices mismatch vs fused_moe_router (num_experts={num_experts}, is_softmax={is_softmax}, topk_group={topk_group}, subgroup={subgroup})"
    );

    for k in 0..TOPK {
        let split_wk = split_w
            .get(k)
            .copied()
            .ok_or_else(|| flm_common::Error::Compute("missing split_w element".to_owned()))?;
        let cpu_wk = cpu_weights
            .get(k)
            .copied()
            .ok_or_else(|| flm_common::Error::Compute("missing cpu_weights element".to_owned()))?;
        let fused_wk = fused_w
            .get(k)
            .copied()
            .ok_or_else(|| flm_common::Error::Compute("missing fused_w element".to_owned()))?;
        let diff_cpu = (split_wk - cpu_wk).abs();
        let diff_fused = (split_wk - fused_wk).abs();
        assert!(
            diff_cpu < WEIGHT_TOLERANCE,
            "split router weight[{k}] diff vs CPU = {diff_cpu} >= {WEIGHT_TOLERANCE} (split={split_wk}, cpu={cpu_wk})"
        );
        assert!(
            diff_fused < WEIGHT_TOLERANCE,
            "split router weight[{k}] diff vs fused = {diff_fused} >= {WEIGHT_TOLERANCE} (split={split_wk}, fused={fused_wk})"
        );
    }
    Ok(())
}

#[test]
fn test_moe_router_split_gemv_parity_matrix() -> Result<()> {
    let ctx = Context::new()
        .map_err(|e| flm_common::Error::Compute(format!("Context::new failed: {e}")))?;
    let device: Arc<dyn ComputeDevice> = Arc::new(ctx);
    let supports_sg =
        device.caps().subgroup.supports_arithmetic && device.caps().subgroup.supports_basic;
    let max_sg_experts = usize::try_from(MOE_ROUTER_WORKGROUP_SIZE)
        .map_err(|e| flm_common::Error::Compute(format!("wg size overflow: {e}")))?;

    for &num_experts in &[64usize, 128, 256] {
        for &is_softmax in &[false, true] {
            for &topk_group in &[0usize, 4] {
                let effective_group = if topk_group == 0 {
                    NUM_GROUPS
                } else {
                    topk_group
                };
                assert_split_router_case(&device, num_experts, is_softmax, effective_group, false)?;
                if supports_sg && num_experts <= max_sg_experts {
                    assert_split_router_case(
                        &device,
                        num_experts,
                        is_softmax,
                        effective_group,
                        true,
                    )?;
                }
            }
        }
    }

    // Verify KernelRegistry exposes both split router kernels
    let registry = KernelRegistry::new(Arc::clone(&device))?;
    assert_eq!(registry.router_gemv_logits.id(), ID_ROUTER_GEMV_LOGITS);
    assert_eq!(
        registry.router_topk_group_select.id(),
        ID_ROUTER_TOPK_GROUP_SELECT
    );
    Ok(())
}
