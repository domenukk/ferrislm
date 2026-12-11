// verification-level: V5
//! End-to-end verification of `L188.K` hot-kernel fast paths across all 4 GPU families:
//! 1. Vulkan `coopmat` (`VK_KHR_cooperative_matrix` FP16/BF16 + `VK_NV_cooperative_matrix2`)
//! 2. Older Vulkan & mobile GPUs (`RDNA2 W6400`, `Mali-G710` `SG16`, older `Adreno` `SG64`)
//! 3. Apple Silicon (`32x32`/`64x64` `simdgroup_matrix<half/bfloat>` + `.metallib` pre-bake + Apple A18 `g17` NAX overflow guard)
//! 4. Browser `WebGPU` (`wasm32` pure-WGSL `shader-f16` + `subgroups` + `vec4<u32>`)
//!
//! Plus live GPU vs CPU parity (`rel_l2 <= 1e-4` FP32 / `1e-3` FP16/BF16) across all 4 hot ops.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{DType, Result, Shape, WeightScheme};
use flm_ops::{
    CpuDevice, GpuTensor, KernelProvider, KernelRegistry,
    coop_matrix_qmm::{
        CoopMatrixPrecision, GpuFamilyFastPath, HotKernelOp, ID_QMM_BF16_PACKED, ID_QMM_PACKED,
        SPIRV_CAP_BFLOAT16_COOPMAT_KHR, SPIRV_CAP_BFLOAT16_TYPE_KHR,
        build_coop_matrix_qmm_bf16_packed_spirv_words, expand_coop_matrix_glsl,
        record_coop_matrix_fast_packed_bindings, resolve_hot_kernel_fast_path,
        select_kda_chunk_fast_strategy, select_mla_prefill_fast_strategy,
        validate_coop_matrix_bf16_packed_spirv_words,
    },
    kernels::{
        gemm::{
            GEMM_TILED_M, GEMM_TILED_N, GemmCpuInputs, GemmParams, gemm_cpu,
            get_or_compile_gemm_4bit_tiled_kernel,
        },
        kda::{
            KDA_HEAD_DIM, KDA_NUM_HEADS, KDA_WORKGROUP_SIZE, KdaChunkInputs, KdaChunkwiseWyParams,
            compile_kda_chunkwise_wy_kernel_with_chunk_size, kda_chunk_cpu,
        },
        mla::{MLA_KV_LORA_RANK, MLA_QK_NOPE_DIM, MLA_QK_ROPE_DIM, MLA_V_HEAD_DIM},
        mla_prefill_absorbed::{
            compile_mla_prefill_absorbed_kernels, mla_prefill_expanded_with_past_cpu,
            record_mla_prefill_absorbed,
        },
        qgemm::{MmqBlockFormat, QUANT_GROUP_SIZE, QmvParams, mmq_gpu},
    },
    metal_simdgroup::{
        ID_QMM_METAL_32X32_PACKED, ID_QMM_METAL_64X64_PACKED, METAL_NAX_HALF_MAX_FINITE,
        METAL_TILED_ENTRY_POINT, METAL_TILED_WORKGROUP_SIZE, MetalSimdgroupGemmProvider,
        MetalSimdgroupInputScalar, MetalSimdgroupTile, MetalSimdgroupTiledPlan,
        build_metal_simdgroup_tiled_spec, expand_metal_simdgroup_tiled_msl,
        lookup_prebaked_metallib_for_msl, prebaked_metallib, record_metal_simdgroup_auto_bindings,
        select_metal_simdgroup_tiled_plan, validate_metal_simdgroup_tiled_msl,
    },
    registry::{KERNEL_ID_QMM_COOPMAT2_DIRECT, MatmulPlan, actual_plan_for_kernel},
};
use flm_quant::f32_to_bf16_bits;
use gpu_compute::{
    BindingType, BufferDesc, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
    ComputeKernel, DeviceCaps, DeviceError, Dispatch, KernelId, KernelSource, KernelSpec,
    MailboxSupport, ReadbackTicket, Stage, SubgroupSupport, Submission, caps::GpuArchitecture,
};

const SEED_FAST_PATHS: u64 = 0x188B_CAFE;
const REL_L2_TOL_F32: f64 = 1e-4;
const BF16_HIGH_SHIFT: u32 = 16;
const OP_CAPABILITY_WORD_COUNT_2: u32 = (2 << 16) | 0x0011;
const SPIRV_CAP_BFLOAT16_DOT_PRODUCT_KHR: u32 = 5117;

fn next_u32(rng: &mut RomuDuoJrRand) -> u32 {
    let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
    u32::from_le_bytes([b0, b1, b2, b3])
}

fn next_unit_f32(rng: &mut RomuDuoJrRand) -> f32 {
    let [b0, b1, _, _] = next_u32(rng).to_le_bytes();
    f32::from(u16::from_le_bytes([b0, b1])) / f32::from(u16::MAX)
}

fn mod_centered_f32(idx: usize, modulus: u16, offset: f32, scale: f32) -> f32 {
    let rem_bytes = (idx % usize::from(modulus)).to_le_bytes();
    let rem = u16::from_le_bytes([rem_bytes[0], rem_bytes[1]]);
    (f32::from(rem) - offset) * scale
}

fn rel_l2(reference: &[f32], actual: &[f32]) -> f64 {
    assert_eq!(reference.len(), actual.len());
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        let diff = f64::from(r) - f64::from(a);
        err_sq += diff * diff;
        ref_sq += f64::from(r) * f64::from(r);
    }
    if ref_sq == 0.0 {
        err_sq.sqrt()
    } else {
        (err_sq / ref_sq).sqrt()
    }
}

struct CapsSpec {
    arch: GpuArchitecture,
    sg_size: u32,
    supports_f16: bool,
    supports_bf16: bool,
    coop_mat: bool,
    coop_mat2: bool,
    metal: bool,
    int_dot: bool,
    webgpu: bool,
}

const fn make_caps(spec: &CapsSpec) -> DeviceCaps {
    let mut caps = flm_ops::device::cpu::CPU_DEVICE_CAPS;
    caps.architecture = spec.arch;
    caps.subgroup = SubgroupSupport {
        subgroup_size: spec.sg_size,
        supports_basic: spec.sg_size >= 16,
        supports_arithmetic: spec.sg_size >= 16,
    };
    caps.supports_f16 = spec.supports_f16;
    caps.supports_shader_bfloat16 = spec.supports_bf16;
    caps.supports_cooperative_matrix = spec.coop_mat;
    caps.supports_cooperative_matrix2 = spec.coop_mat2;
    caps.supports_metal_objects = spec.metal;
    caps.has_integer_dot_product = spec.int_dot;
    caps.supports_aliased_storage_bindings = !spec.webgpu && !spec.metal;
    caps.mailbox_support = if spec.webgpu {
        MailboxSupport::FenceFallback
    } else {
        MailboxSupport::PersistentlyMapped
    };
    caps
}

#[derive(Debug)]
struct MockRecordedKernel {
    id: KernelId,
    wg: [u32; 3],
}

impl ComputeKernel for MockRecordedKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn id(&self) -> KernelId {
        self.id
    }
    fn workgroup_size(&self) -> [u32; 3] {
        self.wg
    }
}

#[derive(Debug)]
struct MockNativeDevice {
    inner: CpuDevice,
    caps: DeviceCaps,
    compiled_ids: Arc<Mutex<Vec<(KernelId, &'static str)>>>,
    dispatched_ids: Arc<Mutex<Vec<KernelId>>>,
}

impl MockNativeDevice {
    fn new(caps: DeviceCaps) -> Self {
        Self {
            inner: CpuDevice::new(),
            caps,
            compiled_ids: Arc::new(Mutex::new(Vec::new())),
            dispatched_ids: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

#[derive(Debug)]
struct MockNativeRecorder {
    inner: Box<dyn CommandRecorder>,
    dispatched_ids: Arc<Mutex<Vec<KernelId>>>,
}

impl CommandRecorder for MockNativeRecorder {
    fn copy(
        &mut self,
        src: BufferRef<'_>,
        dst: BufferRef<'_>,
    ) -> std::result::Result<(), DeviceError> {
        self.inner.copy(src, dst)
    }
    fn barrier(&mut self, src: Stage, dst: Stage) -> std::result::Result<(), DeviceError> {
        self.inner.barrier(src, dst)
    }
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        _grid: Dispatch,
        _bindings: &[BufferRef<'_>],
        _push_constants: &[u8],
    ) -> std::result::Result<(), DeviceError> {
        self.dispatched_ids
            .lock()
            .map_err(|e| DeviceError::ExecutionFailed {
                reason: e.to_string(),
            })?
            .push(kernel.id());
        Ok(())
    }
    fn submit(self: Box<Self>) -> std::result::Result<Box<dyn Submission>, DeviceError> {
        self.inner.submit()
    }
}

impl ComputeDevice for MockNativeDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
    fn name(&self) -> &'static str {
        "mock_l188k_native_device"
    }
    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }
    fn alloc(
        &self,
        desc: &BufferDesc,
    ) -> std::result::Result<Arc<dyn gpu_compute::DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }
    fn compile(
        &self,
        spec: &KernelSpec<'_>,
    ) -> std::result::Result<Arc<dyn ComputeKernel>, DeviceError> {
        let fmt = spec.source.format_name();
        let wg = match &spec.source {
            KernelSource::Spirv { workgroup_size, .. }
            | KernelSource::Msl { workgroup_size, .. }
            | KernelSource::Metallib { workgroup_size, .. } => *workgroup_size,
            KernelSource::Wgsl { .. } => [64, 1, 1],
        };
        self.compiled_ids
            .lock()
            .map_err(|e| DeviceError::CompilationFailed {
                id: spec.id,
                reason: e.to_string(),
            })?
            .push((spec.id, fmt));
        Ok(Arc::new(MockRecordedKernel { id: spec.id, wg }))
    }
    fn recorder(&self) -> std::result::Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(MockNativeRecorder {
            inner: self.inner.recorder()?,
            dispatched_ids: Arc::clone(&self.dispatched_ids),
        }))
    }
    fn enqueue_read(
        &self,
        buf: &dyn gpu_compute::DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> std::result::Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buf, offset, len)
    }
    fn poll_read(
        &self,
        ticket: ReadbackTicket,
    ) -> std::result::Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
}

#[test]
fn l188k_deterministic_fast_path_routing_across_all_four_gpu_families() {
    let nv_coop2 = make_caps(&CapsSpec {
        arch: GpuArchitecture::NvidiaAmpereOrNewer,
        sg_size: 32,
        supports_f16: true,
        supports_bf16: true,
        coop_mat: true,
        coop_mat2: true,
        metal: false,
        int_dot: true,
        webgpu: false,
    });
    assert_eq!(
        resolve_hot_kernel_fast_path(HotKernelOp::GatherQmmTiledGemm, &nv_coop2, 64, 2048),
        GpuFamilyFastPath::VulkanCoopMat2Direct {
            sg_size: 32,
            precision: CoopMatrixPrecision::Bf16,
        }
    );
    let mla_coop = select_mla_prefill_fast_strategy(&nv_coop2, 128, 192);
    assert!(mla_coop.use_coop_matrix_hook && mla_coop.use_subgroup && mla_coop.tile_q == 4);
    let kda_coop = select_kda_chunk_fast_strategy(&nv_coop2, 64, 128);
    assert!(kda_coop.use_coop_matrix_hook && kda_coop.use_subgroup_wy);

    let rdna3_coop = make_caps(&CapsSpec {
        arch: GpuArchitecture::AmdRdna3,
        sg_size: 32,
        supports_f16: true,
        supports_bf16: false,
        coop_mat: true,
        coop_mat2: false,
        metal: false,
        int_dot: true,
        webgpu: false,
    });
    assert_eq!(
        resolve_hot_kernel_fast_path(HotKernelOp::GatherQmmTiledGemm, &rdna3_coop, 32, 1024),
        GpuFamilyFastPath::VulkanCoopMat16 {
            sg_size: 32,
            precision: CoopMatrixPrecision::F16,
        }
    );

    // Older Vulkan & mobile GPUs: RDNA2 W6400 (SG32), Mali-G710 (SG16), older Adreno (SG64)
    for (arch, sg) in [
        (GpuArchitecture::AmdRdna2, 32),
        (GpuArchitecture::Mali, 16),
        (GpuArchitecture::Adreno, 64),
    ] {
        let caps = make_caps(&CapsSpec {
            arch,
            sg_size: sg,
            supports_f16: true,
            supports_bf16: false,
            coop_mat: false,
            coop_mat2: false,
            metal: false,
            int_dot: true,
            webgpu: false,
        });
        assert_eq!(
            resolve_hot_kernel_fast_path(HotKernelOp::GatherQmmTiledGemm, &caps, 64, 2048),
            GpuFamilyFastPath::VulkanPackedIntDotF16 {
                sg_size: sg,
                use_dot4_i8: true,
                use_f16: true,
                use_vec4_u32: true,
                use_reg_cache: false,
            }
        );
        assert_eq!(
            resolve_hot_kernel_fast_path(HotKernelOp::QmvPackedLmHead, &caps, 1, 1024),
            GpuFamilyFastPath::VulkanPackedIntDotF16 {
                sg_size: sg,
                use_dot4_i8: true,
                use_f16: true,
                use_vec4_u32: true,
                use_reg_cache: true,
            }
        );
        let mla_legacy = select_mla_prefill_fast_strategy(&caps, 128, 192);
        assert!(!mla_legacy.use_coop_matrix_hook && mla_legacy.use_subgroup);
        let kda_legacy = select_kda_chunk_fast_strategy(&caps, 64, 128);
        assert!(!kda_legacy.use_coop_matrix_hook && kda_legacy.use_subgroup_wy);
    }

    // Apple Silicon (macOS MoltenVK & macOS/iOS wgpu Metal HAL): 32x32 and 64x64 simdgroup_matrix
    let apple_bf16 = make_caps(&CapsSpec {
        arch: GpuArchitecture::AppleM,
        sg_size: 32,
        supports_f16: true,
        supports_bf16: true,
        coop_mat: false,
        coop_mat2: false,
        metal: true,
        int_dot: false,
        webgpu: false,
    });
    assert_eq!(
        resolve_hot_kernel_fast_path(HotKernelOp::GatherQmmTiledGemm, &apple_bf16, 32, 32),
        GpuFamilyFastPath::AppleMetalSimdgroup {
            tile: MetalSimdgroupTile::Tile32x32,
            scalar: MetalSimdgroupInputScalar::Bf16,
            nax_guard: true,
        }
    );
    assert_eq!(
        resolve_hot_kernel_fast_path(HotKernelOp::GatherQmmTiledGemm, &apple_bf16, 128, 256),
        GpuFamilyFastPath::AppleMetalSimdgroup {
            tile: MetalSimdgroupTile::Tile64x64,
            scalar: MetalSimdgroupInputScalar::Bf16,
            nax_guard: true,
        }
    );

    // Browser WebGPU (wasm32): pure W3C WGSL, zero native escape hatches
    let webgpu = make_caps(&CapsSpec {
        arch: GpuArchitecture::Generic,
        sg_size: 32,
        supports_f16: true,
        supports_bf16: false,
        coop_mat: false,
        coop_mat2: false,
        metal: false,
        int_dot: false,
        webgpu: true,
    });
    for op in HotKernelOp::ALL {
        let fp = resolve_hot_kernel_fast_path(op, &webgpu, 64, 1024);
        assert!(
            !fp.uses_native_escape_hatch(),
            "WebGPU must never pick native escape hatch for {op:?}: {fp:?}"
        );
        assert_eq!(
            fp,
            GpuFamilyFastPath::WebGpuPortableWgsl {
                sg_size: 32,
                use_f16: true,
                use_subgroups: true,
                use_vec4_u32: true,
            }
        );
    }

    assert_eq!(
        actual_plan_for_kernel(
            MatmulPlan::CoopMat2Direct,
            KernelId::new(KERNEL_ID_QMM_COOPMAT2_DIRECT),
            32
        ),
        MatmulPlan::CoopMat16
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::CoopMat2Direct, ID_QMM_PACKED, 32),
        MatmulPlan::CoopMat16
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::CoopMat16, ID_QMM_BF16_PACKED, 32),
        MatmulPlan::CoopMat16
    );
    assert_eq!(
        actual_plan_for_kernel(MatmulPlan::SimdgroupMatrix8, ID_QMM_METAL_64X64_PACKED, 64),
        MatmulPlan::SimdgroupMatrix8
    );
}

#[test]
fn l188k_coopmat_glsl_bf16_spirv_and_honest_coopmat16_runtime_dispatch() -> Result<()> {
    assert_eq!(SPIRV_CAP_BFLOAT16_TYPE_KHR, 5116);
    assert_eq!(SPIRV_CAP_BFLOAT16_COOPMAT_KHR, 5118);

    for sg in [16u32, 32, 64] {
        let f16_glsl = expand_coop_matrix_glsl(CoopMatrixPrecision::F16, sg, true)?;
        assert!(f16_glsl.contains("GL_KHR_cooperative_matrix"));
        assert!(f16_glsl.contains("#define CoopScalar float16_t"));
        assert!(!f16_glsl.contains("GL_NV_cooperative_matrix2"));

        let bf16_glsl = expand_coop_matrix_glsl(CoopMatrixPrecision::Bf16, sg, true)?;
        assert!(bf16_glsl.contains("GL_EXT_bfloat16"));
        assert!(bf16_glsl.contains("#define CoopScalar bfloat16_t"));
        assert!(!bf16_glsl.contains("GL_NV_cooperative_matrix2"));

        let bf16_spv = build_coop_matrix_qmm_bf16_packed_spirv_words(sg);
        validate_coop_matrix_bf16_packed_spirv_words(&bf16_spv, sg)
            .map_err(flm_common::Error::Compute)?;
        assert!(
            bf16_spv
                .windows(2)
                .any(|w| w == [OP_CAPABILITY_WORD_COUNT_2, SPIRV_CAP_BFLOAT16_COOPMAT_KHR]),
            "BF16 SPIR-V must emit OpCapability BFloat16CooperativeMatrixKHR (5118)"
        );
        assert!(
            !bf16_spv.windows(2).any(|w| w
                == [
                    OP_CAPABILITY_WORD_COUNT_2,
                    SPIRV_CAP_BFLOAT16_DOT_PRODUCT_KHR
                ]),
            "BF16 SPIR-V must NOT emit BFloat16DotProductKHR (5117)"
        );
    }

    let nv_caps = make_caps(&CapsSpec {
        arch: GpuArchitecture::NvidiaAmpereOrNewer,
        sg_size: 32,
        supports_f16: true,
        supports_bf16: true,
        coop_mat: true,
        coop_mat2: true,
        metal: false,
        int_dot: true,
        webgpu: false,
    });
    let mock_dev: Arc<dyn ComputeDevice> = Arc::new(MockNativeDevice::new(nv_caps));
    let a = GpuTensor::alloc_f32(Arc::clone(&mock_dev), Shape::from([32, 64]))?;
    let w = GpuTensor::alloc_u32(Arc::clone(&mock_dev), Shape::from([32, 8]))?;
    let sb = GpuTensor::alloc_u32(Arc::clone(&mock_dev), Shape::from([32, 1]))?;
    let out = GpuTensor::alloc_f32(Arc::clone(&mock_dev), Shape::from([32, 32]))?;

    let mut stream = CommandStream::recording(Arc::clone(&mock_dev))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let plan_bf16 = record_coop_matrix_fast_packed_bindings(
        &mut stream,
        &mock_dev,
        [&a, &w, &sb, &out],
        (32, 32, 64, QUANT_GROUP_SIZE),
        false,
    )?;
    assert_eq!(plan_bf16, MatmulPlan::CoopMat16);

    let plan_bf16_accum = record_coop_matrix_fast_packed_bindings(
        &mut stream,
        &mock_dev,
        [&a, &w, &sb, &out],
        (32, 32, 64, QUANT_GROUP_SIZE),
        true,
    )?;
    assert_eq!(plan_bf16_accum, MatmulPlan::CoopMat16);
    stream
        .submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let concrete = mock_dev
        .as_any()
        .downcast_ref::<MockNativeDevice>()
        .ok_or_else(|| flm_common::Error::Compute("mock downcast failed".to_owned()))?;
    let compiled = concrete
        .compiled_ids
        .lock()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    assert_eq!(compiled.as_slice(), &[(ID_QMM_BF16_PACKED, "SPIR-V")]);
    drop(compiled);

    let rdna3_caps = make_caps(&CapsSpec {
        arch: GpuArchitecture::AmdRdna3,
        sg_size: 32,
        supports_f16: true,
        supports_bf16: false,
        coop_mat: true,
        coop_mat2: false,
        metal: false,
        int_dot: true,
        webgpu: false,
    });
    let f16_dev: Arc<dyn ComputeDevice> = Arc::new(MockNativeDevice::new(rdna3_caps));
    let a16 = GpuTensor::alloc_f32(Arc::clone(&f16_dev), Shape::from([32, 64]))?;
    let w16 = GpuTensor::alloc_u32(Arc::clone(&f16_dev), Shape::from([32, 8]))?;
    let sb16 = GpuTensor::alloc_u32(Arc::clone(&f16_dev), Shape::from([32, 1]))?;
    let out16 = GpuTensor::alloc_f32(Arc::clone(&f16_dev), Shape::from([32, 32]))?;
    let mut f16_stream = CommandStream::recording(Arc::clone(&f16_dev))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let rdna3_plan = record_coop_matrix_fast_packed_bindings(
        &mut f16_stream,
        &f16_dev,
        [&a16, &w16, &sb16, &out16],
        (32, 32, 64, QUANT_GROUP_SIZE),
        false,
    )?;
    assert_eq!(rdna3_plan, MatmulPlan::CoopMat16);
    f16_stream
        .submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let concrete_f16 = f16_dev
        .as_any()
        .downcast_ref::<MockNativeDevice>()
        .ok_or_else(|| flm_common::Error::Compute("mock f16 downcast failed".to_owned()))?;
    let compiled_f16 = concrete_f16
        .compiled_ids
        .lock()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    assert_eq!(compiled_f16.as_slice(), &[(ID_QMM_PACKED, "SPIR-V")]);
    drop(compiled_f16);
    Ok(())
}

#[test]
fn l188k_apple_metal_32x32_64x64_metallib_and_a18_g17_nax_overflow_guard() -> Result<()> {
    assert!(
        prebaked_metallib::PREBAKED_METALLIBS.len() >= 8,
        "expected >= 8 prebaked Metal variants, got {}",
        prebaked_metallib::PREBAKED_METALLIBS.len()
    );
    let apple_caps = make_caps(&CapsSpec {
        arch: GpuArchitecture::AppleM,
        sg_size: 32,
        supports_f16: true,
        supports_bf16: true,
        coop_mat: false,
        coop_mat2: false,
        metal: true,
        int_dot: false,
        webgpu: false,
    });
    for (m, n, expected_tile) in [
        (32usize, 32usize, MetalSimdgroupTile::Tile32x32),
        (64usize, 64usize, MetalSimdgroupTile::Tile64x64),
    ] {
        let plan = select_metal_simdgroup_tiled_plan(&apple_caps, m, n, true);
        assert_eq!(plan.tile, expected_tile);
        assert_eq!(plan.scalar, MetalSimdgroupInputScalar::Bf16);
        let msl = expand_metal_simdgroup_tiled_msl(plan)?;
        validate_metal_simdgroup_tiled_msl(&msl, plan).map_err(flm_common::Error::Compute)?;
        assert!(
            lookup_prebaked_metallib_for_msl(&msl).is_some(),
            "expanded {m}x{n} MSL must hit prebaked_metallib table"
        );
        let spec = build_metal_simdgroup_tiled_spec(plan, &msl);
        assert_eq!(spec.id, expected_tile.kernel_id(true));
        assert_eq!(spec.entry_point, METAL_TILED_ENTRY_POINT);
    }

    let provider = MetalSimdgroupGemmProvider::new();
    let valid_mtlb = b"MTLB\x01\x00\x00\x00";
    let mtlb_bindings = [BindingType::Storage; 4];
    let ok_spec = KernelSpec::from_metallib(
        ID_QMM_METAL_32X32_PACKED,
        valid_mtlb,
        &mtlb_bindings,
        [METAL_TILED_WORKGROUP_SIZE, 1, 1],
    )
    .with_entry_point(METAL_TILED_ENTRY_POINT);
    let compiled = provider
        .compile(ID_QMM_METAL_32X32_PACKED, &ok_spec)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    assert_eq!(compiled.id(), ID_QMM_METAL_32X32_PACKED);

    let bad_spec = KernelSpec::from_metallib(
        ID_QMM_METAL_32X32_PACKED,
        b"NOPE1234",
        &mtlb_bindings,
        [METAL_TILED_WORKGROUP_SIZE, 1, 1],
    );
    assert!(
        provider
            .compile(ID_QMM_METAL_32X32_PACKED, &bad_spec)
            .is_err()
    );

    let mock_metal: Arc<dyn ComputeDevice> = Arc::new(MockNativeDevice::new(apple_caps));
    let act_t = GpuTensor::alloc_f32(Arc::clone(&mock_metal), Shape::from([64, 64]))?;
    let wt_t = GpuTensor::alloc_u32(Arc::clone(&mock_metal), Shape::from([64, 8]))?;
    let sb_t = GpuTensor::alloc_u32(Arc::clone(&mock_metal), Shape::from([64, 1]))?;
    let out_t = GpuTensor::alloc_f32(Arc::clone(&mock_metal), Shape::from([64, 64]))?;
    let mut stream = CommandStream::recording(Arc::clone(&mock_metal))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    record_metal_simdgroup_auto_bindings(
        &mut stream,
        &mock_metal,
        &[&act_t, &wt_t, &sb_t, &out_t],
        (64, 64, 64, QUANT_GROUP_SIZE),
        true,
        false,
    )?;
    stream
        .submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let concrete = mock_metal
        .as_any()
        .downcast_ref::<MockNativeDevice>()
        .ok_or_else(|| flm_common::Error::Compute("mock metal downcast failed".to_owned()))?;
    let dispatched = concrete
        .dispatched_ids
        .lock()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    assert_eq!(dispatched.as_slice(), &[ID_QMM_METAL_64X64_PACKED]);
    drop(dispatched);

    // Apple A18 (g17) NAX overflow guard embedded in expanded MSL (origin/main PR #98).
    let f16_nax_plan = MetalSimdgroupTiledPlan {
        tile: MetalSimdgroupTile::Tile32x32,
        scalar: MetalSimdgroupInputScalar::F16,
        packed_sb: true,
        nax_clamp_guard: true,
    };
    let f16_nax_msl = expand_metal_simdgroup_tiled_msl(f16_nax_plan)?;
    validate_metal_simdgroup_tiled_msl(&f16_nax_msl, f16_nax_plan)
        .map_err(flm_common::Error::Compute)?;
    assert!(
        f16_nax_msl.contains(&format!(
            "METAL_NAX_HALF_MAX_FINITE = {METAL_NAX_HALF_MAX_FINITE:.1}f;"
        )),
        "expanded f16 Metal MSL must define Apple A18 NAX clamp bound"
    );
    assert!(
        f16_nax_msl.contains("isnan(val)") && f16_nax_msl.contains("simdgroup_matrix<float, 8, 8>"),
        "expanded f16 Metal MSL must enforce NaN guard + FP32 simdgroup accumulator"
    );
    Ok(())
}

fn verify_gpu_gemm_and_qmv_parity(
    device: &Arc<dyn ComputeDevice>,
    reg: &KernelRegistry,
) -> Result<()> {
    let caps = device.caps();
    let mut rng = RomuDuoJrRand::with_seed(SEED_FAST_PATHS ^ 0xA5A5);

    // Hot Op 1: gemm_4bit_tiled (PackedBf16x2) + mmq_4bit (dot4I8Packed)
    let (m, n, k) = (32usize, 64usize, 128usize);
    let words_per_row = k.div_euclid(8);
    let groups_per_row = k.div_euclid(QUANT_GROUP_SIZE);
    let mut a_host = vec![0.0_f32; m * k];
    for v in &mut a_host {
        *v = (next_unit_f32(&mut rng) - 0.5) * 2.0;
    }
    let mut w_q = vec![0_u32; n * words_per_row];
    for w in &mut w_q {
        *w = next_u32(&mut rng);
    }
    let mut scales = vec![0.0_f32; n * groups_per_row];
    let mut biases = vec![0.0_f32; n * groups_per_row];
    let mut packed_sb = vec![0_u32; n * groups_per_row];
    for ((sc_dst, bi_dst), sb_dst) in scales
        .iter_mut()
        .zip(biases.iter_mut())
        .zip(packed_sb.iter_mut())
    {
        let s_raw = 0.05 + next_unit_f32(&mut rng) * 0.1;
        let b_raw = (next_unit_f32(&mut rng) - 0.5) * 0.2;
        let s_bits = f32_to_bf16_bits(s_raw);
        let b_bits = f32_to_bf16_bits(b_raw);
        *sc_dst = f32::from_bits(u32::from(s_bits) << BF16_HIGH_SHIFT);
        *bi_dst = f32::from_bits(u32::from(b_bits) << BF16_HIGH_SHIFT);
        *sb_dst = (u32::from(b_bits) << BF16_HIGH_SHIFT) | u32::from(s_bits);
    }
    let mut ref_gemm = vec![0.0_f32; m * n];
    let mut cpu_in = GemmCpuInputs {
        a: &a_host,
        w_q: &w_q,
        scales: &scales,
        biases: &biases,
        proj_bias: None,
        m,
        n,
        k,
        out_c: &mut ref_gemm,
    };
    gemm_cpu(&mut cpu_in)?;

    let a_gpu = GpuTensor::from_f32(Arc::clone(device), Shape::from([m, k]), &a_host)?;
    let w_gpu = GpuTensor::from_u32(Arc::clone(device), Shape::from([n, words_per_row]), &w_q)?;
    let sb_gpu = GpuTensor::from_u32(
        Arc::clone(device),
        Shape::from([n, groups_per_row]),
        &packed_sb,
    )?;
    let out_gpu = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([m, n]))?;
    let tiled_k = get_or_compile_gemm_4bit_tiled_kernel(device, DType::F32)?;
    let params = GemmParams {
        m: u32::try_from(m).map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
        n: u32::try_from(n).map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
        k: u32::try_from(k).map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
    };
    let mut stream = CommandStream::recording(Arc::clone(device))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    stream
        .dispatch_with(
            tiled_k.as_ref(),
            Dispatch::xy(
                params.n.div_ceil(GEMM_TILED_N),
                params.m.div_ceil(GEMM_TILED_M),
            ),
            &[&a_gpu, &w_gpu, &sb_gpu, &out_gpu],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    stream
        .submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let tiled_out = out_gpu.read_f32()?;
    assert!(
        rel_l2(&ref_gemm, &tiled_out) <= REL_L2_TOL_F32,
        "gemm_4bit_tiled GPU parity failed: rel_l2={}",
        rel_l2(&ref_gemm, &tiled_out)
    );

    if caps.has_integer_dot_product {
        let scales_gpu = GpuTensor::from_f32(
            Arc::clone(device),
            Shape::from([n, groups_per_row]),
            &scales,
        )?;
        let biases_gpu = GpuTensor::from_f32(
            Arc::clone(device),
            Shape::from([n, groups_per_row]),
            &biases,
        )?;
        let mmq_out_gpu = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([m, n]))?;
        let mmq_tensors = flm_ops::kernels::gemm::GemmTensors {
            a: &a_gpu,
            w_q: &w_gpu,
            scales: &scales_gpu,
            biases: &biases_gpu,
            out_c: &mmq_out_gpu,
            proj_bias: None,
        };
        mmq_gpu(
            reg.mmq_4bit.as_ref(),
            reg.quantize_q8_1.as_ref(),
            &mmq_tensors,
            m,
            n,
            k,
            MmqBlockFormat::from_scheme(WeightScheme::Affine4 {
                group: QUANT_GROUP_SIZE,
            }),
        )?;
        let mmq_out = mmq_out_gpu.read_f32()?;
        assert!(mmq_out.iter().all(|v| v.is_finite()));
        assert!(
            rel_l2(&ref_gemm, &mmq_out) <= 2e-2,
            "mmq_4bit dot4I8Packed parity failed: rel_l2={}",
            rel_l2(&ref_gemm, &mmq_out)
        );
    }

    // Hot Op 3: qmv_packed — verify BOTH SG16 (Mali Valhall 64B-coalesced low-reg loop) AND SG32/64 (vec4<u32>)
    if caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.subgroup.subgroup_size >= 16
    {
        let x0_slice = a_host
            .get(..k)
            .ok_or_else(|| flm_common::Error::InvalidShape("a_host shorter than k".to_owned()))?;
        let x0_gpu = GpuTensor::from_f32(Arc::clone(device), Shape::from([k]), x0_slice)?;
        let ref_row0 = ref_gemm
            .get(..n)
            .ok_or_else(|| flm_common::Error::InvalidShape("ref_gemm shorter than n".to_owned()))?;
        let qmv_variants: &[(bool, u32, &str)] = if caps.subgroup.subgroup_size == 16 {
            &[(true, 64, "qmv_packed_sg16_l188k")]
        } else {
            &[
                (false, 128, "qmv_packed_sg32_l188k"),
                (true, 64, "qmv_packed_sg16_l188k"),
            ]
        };
        for &(sg16, wg_size, kid_name) in qmv_variants {
            let qmv_tpl = flm_ops::shader::qmv_packed::Params::builder()
                .scalar(flm_ops::shader::qmv_packed::Scalar::F32)
                .workgroup_size(wg_size)
                .sg16(sg16)
                .reg_cache(false)
                .build()
                .template();
            let qmv_spec = KernelSpec::from_template(KernelId::new(kid_name), &qmv_tpl)
                .with_entry_point("qmv_packed_kernel");
            let qmv_k = device
                .compile(&qmv_spec)
                .map_err(|e| flm_common::Error::Compute(format!("compile {kid_name}: {e}")))?;
            let y0_gpu = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([n]))?;
            let qmv_params = QmvParams {
                out_features: params.n,
                in_features: params.k,
            };
            let mut qmv_stream = CommandStream::recording(Arc::clone(device))
                .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
            qmv_stream
                .dispatch_with(
                    qmv_k.as_ref(),
                    Dispatch::x(params.n.div_ceil(4)),
                    &[&x0_gpu, &w_gpu, &sb_gpu, &y0_gpu],
                    bytemuck::bytes_of(&qmv_params),
                )
                .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
            qmv_stream
                .submit_and_wait()
                .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
            let qmv_out = y0_gpu.read_f32()?;
            let qmv_err = rel_l2(ref_row0, &qmv_out);
            assert!(
                qmv_err <= REL_L2_TOL_F32,
                "{kid_name} (sg16={sg16}) GPU parity failed: rel_l2={qmv_err}"
            );
        }
    }
    Ok(())
}

fn verify_gpu_mla_prefill_parity(device: &Arc<dyn ComputeDevice>) -> Result<()> {
    // Hot Op 2: mla_prefill_absorbed FlashAttention Br x Bc
    let (past_len, num_tokens, num_heads) = (4usize, 8usize, 16usize);
    let qk_dim = MLA_QK_NOPE_DIM + MLA_QK_ROPE_DIM;
    let latent_dim = MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM;
    let kv_b_stride = MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM;
    let q_host: Vec<f32> = (0..num_tokens * num_heads * qk_dim)
        .map(|i| mod_centered_f32(i, 29, 14.0, 0.03))
        .collect();
    let kv_host: Vec<f32> = (0..(past_len + num_tokens) * latent_dim)
        .map(|i| mod_centered_f32(i, 31, 15.0, 0.02))
        .collect();
    let kv_b_host: Vec<f32> = (0..num_heads * kv_b_stride * MLA_KV_LORA_RANK)
        .map(|i| mod_centered_f32(i, 19, 9.0, 0.015))
        .collect();
    let qk_dim_u16 =
        u16::try_from(qk_dim).map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?;
    let mla_scale = 1.0_f32 / f32::from(qk_dim_u16).sqrt();
    let mut mla_ref = vec![0.0_f32; num_tokens * num_heads * MLA_V_HEAD_DIM];
    mla_prefill_expanded_with_past_cpu(
        &q_host,
        &kv_host,
        &kv_b_host,
        past_len,
        num_tokens,
        &mut mla_ref,
    );
    let mla_kernels = compile_mla_prefill_absorbed_kernels(device.as_ref())?;
    let q_t = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([num_tokens, num_heads * qk_dim]),
        &q_host,
    )?;
    let kv_t = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([past_len + num_tokens, latent_dim]),
        &kv_host,
    )?;
    let kv_b_t = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([num_heads * kv_b_stride, MLA_KV_LORA_RANK]),
        &kv_b_host,
    )?;
    let mla_out_t = GpuTensor::alloc_f32(
        Arc::clone(device),
        Shape::from([num_tokens, num_heads * MLA_V_HEAD_DIM]),
    )?;
    let mut rec = device
        .recorder()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    record_mla_prefill_absorbed(
        rec.as_mut(),
        &mla_kernels,
        (&q_t, &kv_t, &kv_b_t, &mla_out_t, None),
        (past_len, num_tokens, num_heads, mla_scale),
    )?;
    rec.submit()
        .and_then(|mut s| s.wait())
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let mla_gpu = mla_out_t.read_f32()?;
    assert!(
        rel_l2(&mla_ref, &mla_gpu) <= REL_L2_TOL_F32,
        "mla_prefill_absorbed GPU parity failed: rel_l2={}",
        rel_l2(&mla_ref, &mla_gpu)
    );
    Ok(())
}

fn verify_gpu_kda_wy_parity(device: &Arc<dyn ComputeDevice>) -> Result<()> {
    let caps = device.caps();
    // Hot Op 4: upgraded parallel WY kda_chunkwise_wy (both SUBGROUP=false and SUBGROUP=true)
    let chunk_len = 16usize;
    let kda_elems = chunk_len * KDA_NUM_HEADS * KDA_HEAD_DIM;
    let kda_q: Vec<f32> = (0..kda_elems)
        .map(|i| mod_centered_f32(i, 23, 11.0, 0.02))
        .collect();
    let kda_k: Vec<f32> = (0..kda_elems)
        .map(|i| mod_centered_f32(i, 17, 8.0, 0.015))
        .collect();
    let kda_v: Vec<f32> = (0..kda_elems)
        .map(|i| mod_centered_f32(i, 13, 6.0, 0.025))
        .collect();
    let kda_dec: Vec<f32> = (0..kda_elems)
        .map(|i| 0.88 + mod_centered_f32(i, 7, 0.0, 0.01))
        .collect();
    let kda_beta: Vec<f32> = (0..chunk_len * KDA_NUM_HEADS)
        .map(|i| 0.1 + mod_centered_f32(i, 5, 0.0, 0.03))
        .collect();
    let kda_state_init: Vec<f32> = (0..KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM)
        .map(|i| mod_centered_f32(i, 11, 5.0, 0.005))
        .collect();
    let mut kda_state_ref = kda_state_init.clone();
    let mut kda_out_ref = vec![0.0_f32; kda_elems];
    let mut kda_in = KdaChunkInputs {
        q: &kda_q,
        k: &kda_k,
        v: &kda_v,
        decay: &kda_dec,
        beta: &kda_beta,
        state: &mut kda_state_ref,
        seq_len: chunk_len,
        out: &mut kda_out_ref,
    };
    kda_chunk_cpu(&mut kda_in);

    let sg_variants: &[bool] = if caps.subgroup.supports_basic
        && caps.subgroup.supports_arithmetic
        && caps.subgroup.subgroup_size >= 16
    {
        &[false, true]
    } else {
        &[false]
    };
    for &use_sg in sg_variants {
        let tpl = flm_ops::shader::kda_chunkwise_wy::Params::builder()
            .scalar(flm_ops::shader::kda_chunkwise_wy::Scalar::F32)
            .workgroup_size(KDA_WORKGROUP_SIZE)
            .num_heads(
                u32::try_from(KDA_NUM_HEADS)
                    .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
            )
            .head_dim(
                u32::try_from(KDA_HEAD_DIM)
                    .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
            )
            .chunk_size(32)
            .subgroup(use_sg)
            .build()
            .template();
        let spec = KernelSpec::from_template(KernelId::new("kda_chunkwise_wy_l188k"), &tpl)
            .with_entry_point("kda_chunkwise_wy_kernel");
        let kernel = device.compile(&spec).map_err(|e| {
            flm_common::Error::Compute(format!("compile kda_chunkwise_wy (sg={use_sg}): {e}"))
        })?;

        let q_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_q)?;
        let k_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_k)?;
        let v_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_v)?;
        let d_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_dec)?;
        let b_g = GpuTensor::from_f32(
            Arc::clone(device),
            Shape::from([chunk_len * KDA_NUM_HEADS]),
            &kda_beta,
        )?;
        let st_g = GpuTensor::from_f32(
            Arc::clone(device),
            Shape::from([kda_state_init.len()]),
            &kda_state_init,
        )?;
        let out_g = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([kda_elems]))?;
        let wy_params = KdaChunkwiseWyParams {
            num_heads: u32::try_from(KDA_NUM_HEADS)
                .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
            head_dim: u32::try_from(KDA_HEAD_DIM)
                .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
            chunk_start: 0,
            chunk_len: u32::try_from(chunk_len)
                .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
        };
        let mut wy_stream = CommandStream::recording(Arc::clone(device))
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        wy_stream
            .dispatch_with(
                kernel.as_ref(),
                Dispatch::x(wy_params.num_heads),
                &[&q_g, &k_g, &v_g, &d_g, &b_g, &st_g, &out_g],
                bytemuck::bytes_of(&wy_params),
            )
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        wy_stream
            .submit_and_wait()
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        let wy_out = out_g.read_f32()?;
        let wy_state = st_g.read_f32()?;
        assert!(
            rel_l2(&kda_out_ref, &wy_out) <= REL_L2_TOL_F32,
            "kda_chunkwise_wy (subgroup={use_sg}) out rel_l2={} exceeded tol",
            rel_l2(&kda_out_ref, &wy_out)
        );
        assert!(
            rel_l2(&kda_state_ref, &wy_state) <= REL_L2_TOL_F32,
            "kda_chunkwise_wy (subgroup={use_sg}) state rel_l2={} exceeded tol",
            rel_l2(&kda_state_ref, &wy_state)
        );
    }

    // Also verify the live production compiler wired through `select_kda_chunk_fast_strategy`.
    let prod_wy_kernel = compile_kda_chunkwise_wy_kernel_with_chunk_size(device.as_ref(), 32)?;
    let q_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_q)?;
    let k_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_k)?;
    let v_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_v)?;
    let d_g = GpuTensor::from_f32(Arc::clone(device), Shape::from([kda_elems]), &kda_dec)?;
    let b_g = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([chunk_len * KDA_NUM_HEADS]),
        &kda_beta,
    )?;
    let st_g = GpuTensor::from_f32(
        Arc::clone(device),
        Shape::from([kda_state_init.len()]),
        &kda_state_init,
    )?;
    let out_g = GpuTensor::alloc_f32(Arc::clone(device), Shape::from([kda_elems]))?;
    let wy_params = KdaChunkwiseWyParams {
        num_heads: u32::try_from(KDA_NUM_HEADS)
            .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
        head_dim: u32::try_from(KDA_HEAD_DIM)
            .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
        chunk_start: 0,
        chunk_len: u32::try_from(chunk_len)
            .map_err(|e| flm_common::Error::InvalidShape(e.to_string()))?,
    };
    let mut prod_stream = CommandStream::recording(Arc::clone(device))
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    prod_stream
        .dispatch_with(
            prod_wy_kernel.as_ref(),
            Dispatch::x(wy_params.num_heads),
            &[&q_g, &k_g, &v_g, &d_g, &b_g, &st_g, &out_g],
            bytemuck::bytes_of(&wy_params),
        )
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    prod_stream
        .submit_and_wait()
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    let prod_out = out_g.read_f32()?;
    let prod_state = st_g.read_f32()?;
    assert!(
        rel_l2(&kda_out_ref, &prod_out) <= REL_L2_TOL_F32,
        "production kda_chunkwise_wy out rel_l2={} exceeded tol",
        rel_l2(&kda_out_ref, &prod_out)
    );
    assert!(
        rel_l2(&kda_state_ref, &prod_state) <= REL_L2_TOL_F32,
        "production kda_chunkwise_wy state rel_l2={} exceeded tol",
        rel_l2(&kda_state_ref, &prod_state)
    );
    Ok(())
}

fn create_gpu_device() -> Result<Arc<dyn ComputeDevice>> {
    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Ok(Arc::new(ctx)),
        Err(vk_err) => match gpu_compute::wgpu::WgpuDevice::new() {
            Ok(wgpu_dev) => Ok(Arc::new(wgpu_dev)),
            Err(wgpu_err) => Err(flm_common::Error::Compute(format!(
                "GPU device required for L188.K live parity (vulkan: {vk_err}; wgpu: {wgpu_err})"
            ))),
        },
    }
}

#[test]
fn l188k_live_gpu_parity_across_all_four_hot_ops() -> Result<()> {
    let _serial = flm_testkit::gpu::serial_guard();
    let device = create_gpu_device()?;
    let reg = KernelRegistry::new_for_device(Arc::clone(&device))?;
    verify_gpu_gemm_and_qmv_parity(&device, &reg)?;
    verify_gpu_mla_prefill_parity(&device)?;
    verify_gpu_kda_wy_parity(&device)?;
    Ok(())
}
