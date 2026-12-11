// verification-level: V5
//! Round-2 Gate R regression tests for `flm-ops`:
//! - Fix 3: All 4 static `OnceLock<Mutex<Vec<Cached*>>>` caches hold `Weak<dyn ComputeKernel>`
//!   so dropped `VkDevice`/`wgpu::Device` instances are freed immediately.
//! - Fix 4: `router_single_dispatch_gpu`, `router_softmax_topk_gpu`, and `router_split_gemv_dispatch_gpu`
//!   reject `num_experts > 512` with `Error::InvalidShape`, and host `gqa_qkv_prep` dispatchers
//!   reject `head_dim > 512` with `Error::InvalidShape`.
//! - Fix 5: `Affine8` ceiling division and tail-lane masking for `in_features` not divisible by `4`
//!   on Vulkan (`dequant_core`, `qgemv_row_prologue`, `qmv_affine8`, `qmv_affine8_workgroups_x`).
//! - Fix 6b: `select_qmm_backend`, `CoopMatrixQmmProvider::is_hardware_supported`, and
//!   `CoopMatrixQmmProvider::claims` require `caps.supports_f16`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use flm_common::{DType, Error, Result, Shape};
use flm_ops::{
    CoopMatrixQmmProvider, CpuDevice, GpuTensor, KernelRegistry, QmmBackendVariant,
    kernels::{
        affine8::{
            compile_dequant_affine8_kernel, compile_qmv_affine8_kernel,
            compile_qmv_affine8_kernel_with_wg, compile_quantize_affine8_kernel,
            dequant_affine8_cpu, dequant_affine8_gpu, qmv_affine8_cpu, qmv_affine8_gpu,
            quantize_affine8_cpu, quantize_affine8_gpu,
        },
        attention_gqa::{
            MAX_GQA_HEAD_DIM, compile_gqa_qkv_prep_indirect_kernel,
            get_or_compile_gqa_prefill_chunk_kernel,
        },
        dispatch_kernel_sync,
        gemm::get_or_compile_gemm_4bit_tiled_kernel,
        kda::get_or_compile_kda_chunk_rows_kernel,
        kv_precision::get_or_compile_gqa_prefill_chunk_packed_kernel,
        router::{
            FusedRouterParams, ROUTER_DENOM_EPS, RouterSingleDispatchTensors,
            RouterSplitDispatchTensors, compile_router_split_kernels, router_single_dispatch_gpu,
            router_softmax_topk_gpu, router_split_gemv_dispatch_gpu,
        },
    },
    select_qmm_backend,
};
use flm_quant::{Estimator, GROUP_SIZE, packed_affine8_row_words};
use gpu_compute::{
    BufferDesc, CommandRecorder, ComputeDevice, ComputeKernel, DeviceBuffer, DeviceCaps,
    DeviceError, DeviceKindHint, Dispatch, KernelProvider, KernelSpec, MailboxSupport,
    ReadbackTicket, SubgroupSupport, UploadStrategy, layout::ShaderType, vulkan::Context,
};

const OVERSIZED_EXPERTS: usize = 513;
const OVERSIZED_HEAD_DIM: usize = MAX_GQA_HEAD_DIM + 1;
const ROUTER_HIDDEN_DIM: usize = 16;
const ROUTER_TOPK: usize = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ShaderType)]
struct TestPrepParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    pos: u32,
    k_cache_offset: u32,
    v_cache_offset: u32,
    flags: u32,
    q_eps: f32,
    k_eps: f32,
    attn_scaling: f32,
    pad: u32,
}

#[derive(Debug)]
struct CapsStubDevice {
    caps: DeviceCaps,
}

impl ComputeDevice for CapsStubDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn alloc(&self, desc: &BufferDesc) -> std::result::Result<Arc<dyn DeviceBuffer>, DeviceError> {
        Err(DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: "stub".to_owned(),
        })
    }

    fn compile(
        &self,
        spec: &KernelSpec<'_>,
    ) -> std::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        Err(DeviceError::CompilationFailed {
            id: spec.id,
            reason: "stub".to_owned(),
        })
    }

    fn recorder(&self) -> std::result::Result<Box<dyn CommandRecorder>, DeviceError> {
        Err(DeviceError::Backend {
            message: "stub".to_owned(),
        })
    }

    fn enqueue_read(
        &self,
        _buffer: &dyn DeviceBuffer,
        _offset: usize,
        _len: usize,
    ) -> std::result::Result<ReadbackTicket, DeviceError> {
        Err(DeviceError::Backend {
            message: "stub".to_owned(),
        })
    }

    fn poll_read(
        &self,
        _ticket: ReadbackTicket,
    ) -> std::result::Result<Option<Vec<u8>>, DeviceError> {
        Ok(None)
    }
}

const fn make_coop_caps(supports_f16: bool) -> DeviceCaps {
    DeviceCaps {
        subgroup: SubgroupSupport {
            subgroup_size: 32,
            supports_basic: true,
            supports_arithmetic: true,
        },
        max_storage_buffer_range: 128 * 1024 * 1024,
        max_buffer_size: 128 * 1024 * 1024,
        min_storage_buffer_offset_alignment: 64,
        max_bindings_per_dispatch: 8,
        max_push_constant_size: 128,
        supports_f16,
        supports_timestamps: false,
        supports_cooperative_matrix: true,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: false,
        max_workgroup_invocations: 256,
        supports_aliased_storage_bindings: true,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::DiscreteGpu,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: gpu_compute::caps::GpuArchitecture::Generic,
        kernel_tuning: gpu_compute::caps::TUNING_GENERIC,
    }
}

fn vulkan_device() -> Result<Arc<dyn ComputeDevice>> {
    let ctx = Context::new().map_err(|e| Error::Compute(e.to_string()))?;
    Ok(Arc::new(ctx))
}

#[test]
fn test_gate_r_static_kernel_caches_hold_weak_refs_and_free_dropped_device() -> Result<()> {
    let (weak_dev, weak_gqa, weak_gemm, weak_kda, weak_packed) = {
        let dev = vulkan_device()?;
        let gqa1 = get_or_compile_gqa_prefill_chunk_kernel(&dev, DType::F32)?;
        let gqa2 = get_or_compile_gqa_prefill_chunk_kernel(&dev, DType::F32)?;
        assert!(Arc::ptr_eq(&gqa1, &gqa2));

        let gemm1 = get_or_compile_gemm_4bit_tiled_kernel(&dev, DType::F32)?;
        let gemm2 = get_or_compile_gemm_4bit_tiled_kernel(&dev, DType::F32)?;
        assert!(Arc::ptr_eq(&gemm1, &gemm2));

        let kda1 = get_or_compile_kda_chunk_rows_kernel(&dev, DType::F32)?;
        let kda2 = get_or_compile_kda_chunk_rows_kernel(&dev, DType::F32)?;
        assert!(Arc::ptr_eq(&kda1, &kda2));

        let packed1 = get_or_compile_gqa_prefill_chunk_packed_kernel(&dev, false)?;
        let packed2 = get_or_compile_gqa_prefill_chunk_packed_kernel(&dev, false)?;
        assert!(Arc::ptr_eq(&packed1, &packed2));

        (
            Arc::downgrade(&dev),
            Arc::downgrade(&gqa1),
            Arc::downgrade(&gemm1),
            Arc::downgrade(&kda1),
            Arc::downgrade(&packed1),
        )
    };

    assert_eq!(
        weak_dev.strong_count(),
        0,
        "ComputeDevice Arc must be dropped"
    );
    assert_eq!(
        weak_gqa.strong_count(),
        0,
        "CachedGqaPrefillChunkKernel leaked strong ComputeKernel Arc after device drop"
    );
    assert_eq!(
        weak_gemm.strong_count(),
        0,
        "CachedGemmTiledKernel leaked strong ComputeKernel Arc after device drop"
    );
    assert_eq!(
        weak_kda.strong_count(),
        0,
        "CachedKdaChunkRowsKernel leaked strong ComputeKernel Arc after device drop"
    );
    assert_eq!(
        weak_packed.strong_count(),
        0,
        "CachedGqaPrefillChunkPacked leaked strong ComputeKernel Arc after device drop"
    );
    Ok(())
}

#[test]
fn test_gate_r_router_gpu_rejects_num_experts_above_512() -> Result<()> {
    let dev = vulkan_device()?;
    let reg = KernelRegistry::new(Arc::clone(&dev))?;
    let split_kernels = compile_router_split_kernels(dev.as_ref(), 128, false)?;

    let x = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([ROUTER_HIDDEN_DIM]),
        &vec![0.5_f32; ROUTER_HIDDEN_DIM],
    )?;
    let gate_w = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([OVERSIZED_EXPERTS * ROUTER_HIDDEN_DIM]),
        &vec![0.1_f32; OVERSIZED_EXPERTS * ROUTER_HIDDEN_DIM],
    )?;
    let logits = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([OVERSIZED_EXPERTS]),
        &vec![0.2_f32; OVERSIZED_EXPERTS],
    )?;
    let bias = GpuTensor::from_f32(
        Arc::clone(&dev),
        Shape::from([OVERSIZED_EXPERTS]),
        &vec![0.0_f32; OVERSIZED_EXPERTS],
    )?;
    let out_idx = GpuTensor::alloc_u32(Arc::clone(&dev), Shape::from([ROUTER_TOPK]))?;
    let out_w = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([ROUTER_TOPK]))?;

    let single_tensors = RouterSingleDispatchTensors {
        x: &x,
        gate_weight: &gate_w,
        expert_bias: &bias,
        out_indices: &out_idx,
        out_weights: &out_w,
    };
    let single_err = router_single_dispatch_gpu(
        reg.fused_moe_router.as_ref(),
        &single_tensors,
        ROUTER_HIDDEN_DIM,
        2.5,
        4,
    )
    .expect_err("router_single_dispatch_gpu must reject num_experts > 512");
    assert!(
        matches!(single_err, Error::InvalidShape(_)),
        "expected Error::InvalidShape from router_single_dispatch_gpu, got {single_err:?}"
    );

    let softmax_err = router_softmax_topk_gpu(
        reg.softmax_topk.as_ref(),
        &logits,
        &out_idx,
        &out_w,
        ROUTER_TOPK,
        true,
    )
    .expect_err("router_softmax_topk_gpu must reject num_experts > 512");
    assert!(
        matches!(softmax_err, Error::InvalidShape(_)),
        "expected Error::InvalidShape from router_softmax_topk_gpu, got {softmax_err:?}"
    );

    let split_tensors = RouterSplitDispatchTensors {
        x: &x,
        gate_weight: &gate_w,
        router_logits: &logits,
        expert_bias: &bias,
        out_indices: &out_idx,
        out_weights: &out_w,
    };
    let split_params = FusedRouterParams {
        hidden_dim: u32::try_from(ROUTER_HIDDEN_DIM).expect("fits u32"),
        routed_scaling: 2.5,
        topk_group: 4,
        router_denom_eps: ROUTER_DENOM_EPS,
        slot_base: 0,
        num_experts: u32::try_from(OVERSIZED_EXPERTS).expect("fits u32"),
        is_softmax: 0,
        top_k: u32::try_from(ROUTER_TOPK).expect("fits u32"),
    };
    let split_err = router_split_gemv_dispatch_gpu(
        split_kernels.router_gemv_logits.as_ref(),
        split_kernels.router_topk_group_select.as_ref(),
        &split_tensors,
        &split_params,
    )
    .expect_err("router_split_gemv_dispatch_gpu must reject num_experts > 512");
    assert!(
        matches!(split_err, Error::InvalidShape(_)),
        "expected Error::InvalidShape from router_split_gemv_dispatch_gpu, got {split_err:?}"
    );

    Ok(())
}

#[test]
fn test_gate_r_gqa_qkv_prep_rejects_head_dim_above_512() -> Result<()> {
    let vk_dev = vulkan_device()?;
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());

    for (label, dev) in [("vulkan", &vk_dev), ("cpu", &cpu_dev)] {
        let kernel = compile_gqa_qkv_prep_indirect_kernel(dev.as_ref())?;
        let half_rotary = OVERSIZED_HEAD_DIM.div_euclid(2);
        let q = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([OVERSIZED_HEAD_DIM]))?;
        let k = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([OVERSIZED_HEAD_DIM]))?;
        let v = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([OVERSIZED_HEAD_DIM]))?;
        let qw = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([OVERSIZED_HEAD_DIM]))?;
        let kw = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([OVERSIZED_HEAD_DIM]))?;
        let freq = GpuTensor::alloc_f32(Arc::clone(dev), Shape::from([half_rotary]))?;
        let kv = GpuTensor::alloc_u32(Arc::clone(dev), Shape::from([OVERSIZED_HEAD_DIM * 4]))?;
        let step = GpuTensor::from_u32(Arc::clone(dev), Shape::from([2]), &[0_u32, 1_u32])?;

        let params = TestPrepParams {
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: u32::try_from(OVERSIZED_HEAD_DIM).expect("fits u32"),
            rotary_dim: 64,
            pos: 0,
            k_cache_offset: 0,
            v_cache_offset: u32::try_from(OVERSIZED_HEAD_DIM * 2).expect("fits u32"),
            flags: 1 | 2 | 4,
            q_eps: 1e-6,
            k_eps: 1e-6,
            attn_scaling: 1.0,
            pad: 0,
        };
        let err = dispatch_kernel_sync(
            dev.as_ref(),
            kernel.as_ref(),
            Dispatch::x(3),
            &[&q, &k, &v, &qw, &kw, &freq, &kv, &step],
            &params,
        )
        .expect_err("gqa_qkv_prep must reject head_dim > 512");
        assert!(
            matches!(err, Error::InvalidShape(_)),
            "{label}: expected Error::InvalidShape for head_dim={OVERSIZED_HEAD_DIM}, got {err:?}"
        );
    }
    Ok(())
}

#[test]
fn test_gate_r_affine8_non_divisible_by_4_in_features_vulkan_parity() -> Result<()> {
    let dev = vulkan_device()?;
    let quant_kernel = compile_quantize_affine8_kernel(dev.as_ref(), DType::F32)?;
    let dequant_kernel = compile_dequant_affine8_kernel(dev.as_ref(), DType::F32)?;
    let qmv_kernel = compile_qmv_affine8_kernel(dev.as_ref(), DType::F32, false)?;
    let qmv_bias_kernel = compile_qmv_affine8_kernel(dev.as_ref(), DType::F32, true)?;
    let qmv_wg128_kernel = compile_qmv_affine8_kernel_with_wg(dev.as_ref(), 128, false, false)?;

    for (out_features, in_features) in [(5_usize, 67_usize), (5_usize, 259_usize)] {
        let total = out_features * in_features;
        let weights: Vec<f32> = (0..total)
            .map(|idx| {
                let phase = f32::from(u16::try_from(idx + 11).expect("fits u16"));
                0.9 * (phase * 0.137).sin() - 0.55 * (phase * 0.071).cos() + 0.35
            })
            .collect();
        let in_x: Vec<f32> = (0..in_features)
            .map(|idx| {
                let phase = f32::from(u16::try_from(idx + 29).expect("fits u16"));
                0.75 * (phase * 0.193).cos() + 0.4
            })
            .collect();
        let proj_bias: Vec<f32> = (0..out_features)
            .map(|idx| -0.25 + 0.15 * f32::from(u16::try_from(idx).expect("fits u16")))
            .collect();

        let words_per_row = packed_affine8_row_words(in_features);
        let groups_per_row = in_features.div_ceil(GROUP_SIZE);

        let cpu_q = quantize_affine8_cpu(
            &weights,
            out_features,
            in_features,
            Estimator::RoundToNearest,
        )?;
        let gpu_in_w = GpuTensor::from_f32(
            Arc::clone(&dev),
            Shape::from([out_features, in_features]),
            &weights,
        )?;
        let gpu_w_q =
            GpuTensor::alloc_u32(Arc::clone(&dev), Shape::from([out_features, words_per_row]))?;
        let gpu_scales = GpuTensor::alloc_f32(
            Arc::clone(&dev),
            Shape::from([out_features, groups_per_row]),
        )?;
        let gpu_biases = GpuTensor::alloc_f32(
            Arc::clone(&dev),
            Shape::from([out_features, groups_per_row]),
        )?;

        quantize_affine8_gpu(
            quant_kernel.as_ref(),
            &gpu_in_w,
            &gpu_w_q,
            &gpu_scales,
            &gpu_biases,
            (out_features, in_features),
            Estimator::RoundToNearest,
        )?;
        assert_eq!(gpu_w_q.read_u32()?, cpu_q.w_q);

        let mut cpu_deq = vec![0.0_f32; total];
        dequant_affine8_cpu(
            &cpu_q.w_q,
            &cpu_q.scales,
            &cpu_q.biases,
            &mut cpu_deq,
            out_features,
            in_features,
        )?;
        let gpu_deq =
            GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_features, in_features]))?;
        dequant_affine8_gpu(
            dequant_kernel.as_ref(),
            &gpu_w_q,
            &gpu_scales,
            &gpu_biases,
            &gpu_deq,
            out_features,
            in_features,
        )?;
        let gpu_deq_host = gpu_deq.read_f32()?;
        for (i, (&g, &c)) in gpu_deq_host.iter().zip(cpu_deq.iter()).enumerate() {
            assert!(
                (g - c).abs() < 1e-5,
                "dequant_affine8 mismatch for ({out_features}, {in_features}) at {i}: gpu={g} vs cpu={c}"
            );
        }

        let mut cpu_y = vec![0.0_f32; out_features];
        qmv_affine8_cpu(
            &in_x,
            &cpu_q.w_q,
            &cpu_q.scales,
            &cpu_q.biases,
            &mut cpu_y,
            out_features,
            in_features,
        )?;
        let gpu_x = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([in_features]), &in_x)?;
        let gpu_y = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_features]))?;
        let gpu_y_wg128 = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_features]))?;
        let gpu_bias_vec =
            GpuTensor::from_f32(Arc::clone(&dev), Shape::from([out_features]), &proj_bias)?;
        let gpu_y_bias = GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_features]))?;

        qmv_affine8_gpu(
            qmv_kernel.as_ref(),
            &gpu_x,
            (&gpu_w_q, &gpu_scales, &gpu_biases),
            &gpu_y,
            None,
            (out_features, in_features),
        )?;
        qmv_affine8_gpu(
            qmv_wg128_kernel.as_ref(),
            &gpu_x,
            (&gpu_w_q, &gpu_scales, &gpu_biases),
            &gpu_y_wg128,
            None,
            (out_features, in_features),
        )?;
        qmv_affine8_gpu(
            qmv_bias_kernel.as_ref(),
            &gpu_x,
            (&gpu_w_q, &gpu_scales, &gpu_biases),
            &gpu_y_bias,
            Some(&gpu_bias_vec),
            (out_features, in_features),
        )?;

        let y_host = gpu_y.read_f32()?;
        let y_wg128_host = gpu_y_wg128.read_f32()?;
        let y_bias_host = gpu_y_bias.read_f32()?;
        for r in 0..out_features {
            assert!(
                (y_host[r] - cpu_y[r]).abs() < 1e-4,
                "qmv_affine8 mismatch for ({out_features}, {in_features}) row {r}: gpu={} vs cpu={}",
                y_host[r],
                cpu_y[r]
            );
            assert!(
                (y_wg128_host[r] - cpu_y[r]).abs() < 1e-4,
                "qmv_affine8 wg128 mismatch for ({out_features}, {in_features}) row {r}: gpu={} vs cpu={}",
                y_wg128_host[r],
                cpu_y[r]
            );
            let expected_biased = cpu_y[r] + proj_bias[r];
            assert!(
                (y_bias_host[r] - expected_biased).abs() < 1e-4,
                "qmv_affine8_bias mismatch for ({out_features}, {in_features}) row {r}: gpu={} vs cpu={expected_biased}",
                y_bias_host[r]
            );
        }
    }
    Ok(())
}

#[test]
fn test_gate_r_coop_matrix_qmm_requires_supports_f16() {
    let caps_no_f16 = make_coop_caps(false);
    assert!(caps_no_f16.has_cooperative_matrix());
    assert!(!caps_no_f16.supports_f16);

    assert_eq!(
        select_qmm_backend(&caps_no_f16),
        QmmBackendVariant::HandTiledWgsl,
        "select_qmm_backend must reject cooperative matrix when supports_f16 is false"
    );

    let provider = CoopMatrixQmmProvider::new();
    assert!(
        provider.claims(&caps_no_f16).is_empty(),
        "CoopMatrixQmmProvider::claims must return empty slice when supports_f16 is false"
    );

    let stub_no_f16 = CapsStubDevice { caps: caps_no_f16 };
    assert!(
        !CoopMatrixQmmProvider::is_hardware_supported(&stub_no_f16),
        "CoopMatrixQmmProvider::is_hardware_supported must return false when supports_f16 is false"
    );

    let caps_with_f16 = make_coop_caps(true);
    let stub_with_f16 = CapsStubDevice {
        caps: caps_with_f16.clone(),
    };
    assert_eq!(
        select_qmm_backend(&caps_with_f16),
        QmmBackendVariant::VulkanCooperativeMatrix
    );
    assert_eq!(provider.claims(&caps_with_f16).len(), 1);
    assert!(CoopMatrixQmmProvider::is_hardware_supported(&stub_with_f16));
}
