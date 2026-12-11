//! Compute kernel compilation, reflection, and pipeline management.

use core::{
    fmt,
    sync::atomic::{AtomicU64, Ordering},
};

use super::{error::WgpuError, pipeline_cache::WgpuPipelineCacheKey};
#[cfg(not(target_arch = "wasm32"))]
use crate::reflect::sanitize_wgsl_for_naga;
#[cfg(target_arch = "wasm32")]
use crate::reflect::sanitize_wgsl_for_webgpu_browser;
use crate::{
    dispatch::{Dispatch, workgroups_for},
    kernel::{ComputeKernel, KernelId, KernelSource, KernelSpec},
    reflect::{BindingInfo, reflect_wgsl_layout_cached},
    trusted_shader::{WgpuShaderBoundsPolicy, resolve_wgpu_shader_bounds_policy},
};

static NEXT_WGPU_PIPELINE_UID: AtomicU64 = AtomicU64::new(1);

/// Origin format of a compiled [`WgpuKernel`] (`L196.B`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WgpuKernelSourceKind {
    /// Portable WGSL shader lowered by Naga (`Checked` or `Trusted`).
    Wgsl,
    /// Native Apple Metal Shading Language (`.metal`) compiled directly on `MTLDevice`.
    MetalMsl,
    /// Precompiled Apple Metal library (`.metallib` `MTLB`) loaded directly on `MTLDevice`.
    MetalLib,
}

impl WgpuKernelSourceKind {
    /// Returns `true` when this kernel executes a native Apple Metal (`MSL` / `.metallib`) pipeline.
    #[must_use]
    pub const fn is_metal_native(self) -> bool {
        matches!(self, Self::MetalMsl | Self::MetalLib)
    }
}

#[cfg(target_vendor = "apple")]
struct ExtractedMetalSpec<'a> {
    source_kind: WgpuKernelSourceKind,
    expanded_msl: String,
    raw_metallib: Option<&'a [u8]>,
    declared_bindings: &'a [crate::layout::BindingType],
    workgroup_size: [u32; 3],
    push_constant_size: u32,
}

#[cfg(target_vendor = "apple")]
fn extract_metal_spec<'a>(
    spec: &KernelSpec<'a>,
) -> Result<ExtractedMetalSpec<'a>, crate::error::DeviceError> {
    match &spec.source {
        KernelSource::Msl {
            source,
            template,
            bindings,
            workgroup_size,
            push_constant_size,
        } => {
            let expanded_msl = match template {
                Some(tmpl) => tmpl
                    .expand_for(wgsl_tmpl::TargetDialect::Msl)
                    .map_err(|err| crate::error::DeviceError::CompilationFailed {
                        id: spec.id,
                        reason: err.to_string(),
                    })?
                    .into_string(),
                None => (*source).to_owned(),
            };
            Ok(ExtractedMetalSpec {
                source_kind: WgpuKernelSourceKind::MetalMsl,
                expanded_msl,
                raw_metallib: None,
                declared_bindings: bindings,
                workgroup_size: *workgroup_size,
                push_constant_size: *push_constant_size,
            })
        }
        KernelSource::Metallib {
            bytes,
            bindings,
            workgroup_size,
            push_constant_size,
        } => Ok(ExtractedMetalSpec {
            source_kind: WgpuKernelSourceKind::MetalLib,
            expanded_msl: format!("metallib:{}", blake3::hash(bytes).to_hex()),
            raw_metallib: Some(bytes),
            declared_bindings: bindings,
            workgroup_size: *workgroup_size,
            push_constant_size: *push_constant_size,
        }),
        other => Err(crate::error::DeviceError::CompilationFailed {
            id: spec.id,
            reason: format!(
                "expected KernelSource::Msl or Metallib (got {})",
                other.format_name()
            ),
        }),
    }
}

#[cfg(target_vendor = "apple")]
fn binding_infos_from_declared_types(bindings: &[crate::layout::BindingType]) -> Vec<BindingInfo> {
    bindings
        .iter()
        .copied()
        .map(|kind| BindingInfo {
            name: None,
            kind,
            is_write: matches!(
                kind,
                crate::layout::BindingType::Storage | crate::layout::BindingType::StorageImage2D
            ),
            ty: None,
        })
        .collect()
}

const fn binding_kind_code(kind: crate::layout::BindingType) -> u64 {
    match kind {
        crate::layout::BindingType::Storage | crate::layout::BindingType::StorageReadOnly => 1,
        crate::layout::BindingType::Uniform => 2,
        crate::layout::BindingType::StorageImage2D => 3,
        crate::layout::BindingType::SampledImage2D => 4,
        crate::layout::BindingType::SampledImage3D => 5,
        crate::layout::BindingType::Sampler => 6,
    }
}

fn compute_layout_signature(bindings: &[BindingInfo], has_push_constants: bool) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET ^ (bindings.len() as u64) ^ (u64::from(has_push_constants) << 32);
    h = h.wrapping_mul(FNV_PRIME);
    for info in bindings {
        let word = (binding_kind_code(info.kind) << 1) | u64::from(info.is_write);
        h = (h ^ word).wrapping_mul(FNV_PRIME);
    }
    h
}

/// A compiled, device-ready compute kernel for the WGPU backend.
pub struct WgpuKernel {
    id: KernelId,
    source_kind: WgpuKernelSourceKind,
    pipeline_uid: u64,
    layout_signature: u64,
    shader_bounds_policy: WgpuShaderBoundsPolicy,
    cache_key: WgpuPipelineCacheKey,
    entry_point: String,
    workgroup_size: [u32; 3],
    max_total_threads_per_threadgroup: u32,
    declared_push_constant_size: u32,
    has_push_constants: bool,
    /// Reflected or declared resource bindings in group 0.
    bindings: Vec<BindingInfo>,
    /// Per-binding read-only flag, in binding order.
    binding_read_only: Vec<bool>,
    /// Precomputed bitmask where bit `i` is `1` iff binding `i` is writable (`!read_only`).
    writable_binding_mask: u32,
    bind_group_layout_0: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::BindGroupLayout>,
    pipeline: crate::wgpu_send_sync::SendSyncWgpu<::wgpu::ComputePipeline>,
    #[cfg(target_vendor = "apple")]
    native_metal_kernel: Option<std::sync::Arc<crate::metal::MetalComputeKernel>>,
}

impl fmt::Debug for WgpuKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WgpuKernel")
            .field("id", &self.id)
            .field("source_kind", &self.source_kind)
            .field("pipeline_uid", &self.pipeline_uid)
            .field("shader_bounds_policy", &self.shader_bounds_policy)
            .field("entry_point", &self.entry_point)
            .field("workgroup_size", &self.workgroup_size)
            .field(
                "max_total_threads_per_threadgroup",
                &self.max_total_threads_per_threadgroup,
            )
            .field("has_push_constants", &self.has_push_constants)
            .field("binding_count", &self.binding_read_only.len())
            .field("writable_binding_mask", &self.writable_binding_mask)
            .finish_non_exhaustive()
    }
}

impl WgpuKernel {
    /// Compiles a new compute kernel from a specification without an explicit pipeline cache.
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::CompilationFailed`] on Naga parsing, validation, or pipeline failure.
    pub fn compile(
        device: &::wgpu::Device,
        uniform_ring_layout: &::wgpu::BindGroupLayout,
        spec: &KernelSpec<'_>,
    ) -> Result<Self, WgpuError> {
        Self::compile_with_cache(device, uniform_ring_layout, None, spec)
    }

    /// Compiles a new compute kernel from a specification using an optional [`::wgpu::PipelineCache`] (`L169.B.3`).
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::CompilationFailed`] on Naga parsing, validation, or pipeline failure.
    pub fn compile_with_cache(
        device: &::wgpu::Device,
        uniform_ring_layout: &::wgpu::BindGroupLayout,
        pipeline_cache: Option<&::wgpu::PipelineCache>,
        spec: &KernelSpec<'_>,
    ) -> Result<Self, WgpuError> {
        let effective_policy = resolve_wgpu_shader_bounds_policy(WgpuShaderBoundsPolicy::Checked);
        Self::compile_with_cache_and_policy(
            device,
            uniform_ring_layout,
            pipeline_cache,
            effective_policy,
            spec,
        )
    }

    /// Compiles a new compute kernel with explicit cache and native trusted-shader opt-in (`L188.M`).
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::CompilationFailed`] on Naga parsing, validation, or pipeline failure.
    pub fn compile_with_options(
        device: &::wgpu::Device,
        uniform_ring_layout: &::wgpu::BindGroupLayout,
        pipeline_cache: Option<&::wgpu::PipelineCache>,
        trusted_shaders: bool,
        spec: &KernelSpec<'_>,
    ) -> Result<Self, WgpuError> {
        let requested = if trusted_shaders {
            WgpuShaderBoundsPolicy::Trusted
        } else {
            WgpuShaderBoundsPolicy::Checked
        };
        let effective_policy = resolve_wgpu_shader_bounds_policy(requested);
        Self::compile_with_cache_and_policy(
            device,
            uniform_ring_layout,
            pipeline_cache,
            effective_policy,
            spec,
        )
    }

    /// Compiles a new compute kernel with an explicit [`WgpuShaderBoundsPolicy`] (`L192.B`).
    ///
    /// On `wasm32`, `bounds_policy` is unconditionally clamped to
    /// [`WgpuShaderBoundsPolicy::Checked`].
    ///
    /// # Errors
    ///
    /// Returns [`WgpuError::CompilationFailed`] on Naga parsing, validation, or pipeline failure.
    pub fn compile_with_cache_and_policy(
        device: &::wgpu::Device,
        uniform_ring_layout: &::wgpu::BindGroupLayout,
        pipeline_cache: Option<&::wgpu::PipelineCache>,
        bounds_policy: WgpuShaderBoundsPolicy,
        spec: &KernelSpec<'_>,
    ) -> Result<Self, WgpuError> {
        let effective_policy = if cfg!(target_arch = "wasm32") {
            WgpuShaderBoundsPolicy::Checked
        } else {
            bounds_policy
        };
        let (wgsl_source, template) = match &spec.source {
            KernelSource::Wgsl { source, template } => (*source, *template),
            other => {
                return Err(WgpuError::CompilationFailed {
                    id: spec.id,
                    reason: format!(
                        "WebGPU backend requires WGSL kernel source (got {})",
                        other.format_name()
                    ),
                });
            }
        };

        let expanded = if let Some(tmpl) = template {
            tmpl.expand_for(wgsl_tmpl::TargetDialect::WebGpu)
                .map_err(|e| WgpuError::CompilationFailed {
                    id: spec.id,
                    reason: e.to_string(),
                })?
        } else {
            wgsl_tmpl::lower_dialect(wgsl_source, wgsl_tmpl::TargetDialect::WebGpu)
        };

        let preprocessed: &str = &expanded.source;
        let has_push_constants =
            expanded.has_push_constants || preprocessed.contains(concat!("@", "group(1)"));
        let reflected = reflect_wgsl_layout_cached(preprocessed, Some(spec.entry_point), true)
            .map_err(|e| WgpuError::CompilationFailed {
                id: spec.id,
                reason: e.to_string(),
            })?;
        let binding_read_only: Vec<bool> = reflected.bindings.iter().map(|b| !b.is_write).collect();
        let writable_binding_mask =
            reflected
                .bindings
                .iter()
                .enumerate()
                .fold(0u32, |mask, (idx, b)| {
                    if b.is_write && idx < u32::BITS as usize {
                        mask | (1u32 << idx)
                    } else {
                        mask
                    }
                });

        let limits = device.limits();
        let [wx, wy, wz] = reflected.workgroup_size;
        let total_invocations = u64::from(wx)
            .saturating_mul(u64::from(wy))
            .saturating_mul(u64::from(wz));
        if total_invocations > u64::from(limits.max_compute_invocations_per_workgroup)
            || wx > limits.max_compute_workgroup_size_x
            || wy > limits.max_compute_workgroup_size_y
            || wz > limits.max_compute_workgroup_size_z
        {
            return Err(WgpuError::CompilationFailed {
                id: spec.id,
                reason: format!(
                    "workgroup size [{wx}, {wy}, {wz}] ({total_invocations} invocations) exceeds device limits (max invocations {})",
                    limits.max_compute_invocations_per_workgroup
                ),
            });
        }
        let storage_bindings = reflected
            .bindings
            .iter()
            .filter(|b| {
                matches!(
                    b.kind,
                    crate::layout::BindingType::Storage
                        | crate::layout::BindingType::StorageReadOnly
                )
            })
            .count();
        if storage_bindings > limits.max_storage_buffers_per_shader_stage as usize {
            return Err(WgpuError::CompilationFailed {
                id: spec.id,
                reason: format!(
                    "storage binding count {storage_bindings} exceeds max_storage_buffers_per_shader_stage {}",
                    limits.max_storage_buffers_per_shader_stage
                ),
            });
        }

        let layout_signature = compute_layout_signature(&reflected.bindings, has_push_constants);
        let pipeline_uid = NEXT_WGPU_PIPELINE_UID.fetch_add(1, Ordering::Relaxed);
        let bind_group_layout_0 = create_bind_group_layout_0(device, spec.id, &reflected.bindings);
        let (pipeline, executed_policy) = create_pipeline(
            device,
            &PipelineBuildInput {
                id: spec.id,
                layout_0: &bind_group_layout_0,
                uniform_layout: has_push_constants.then_some(uniform_ring_layout),
                source: preprocessed,
                entry_point: &reflected.entry_point,
                pipeline_cache,
                bounds_policy: effective_policy,
            },
        );
        let cache_key = WgpuPipelineCacheKey::compute_with_policy(
            preprocessed,
            &reflected.entry_point,
            &reflected.bindings,
            has_push_constants,
            executed_policy,
        );

        Ok(Self {
            id: spec.id,
            source_kind: WgpuKernelSourceKind::Wgsl,
            pipeline_uid,
            layout_signature,
            shader_bounds_policy: executed_policy,
            cache_key,
            entry_point: reflected.entry_point,
            workgroup_size: reflected.workgroup_size,
            max_total_threads_per_threadgroup: limits.max_compute_invocations_per_workgroup,
            declared_push_constant_size: 0,
            has_push_constants,
            bindings: reflected.bindings,
            binding_read_only,
            writable_binding_mask,
            bind_group_layout_0: crate::wgpu_send_sync::SendSyncWgpu::new(bind_group_layout_0),
            pipeline: crate::wgpu_send_sync::SendSyncWgpu::new(pipeline),
            #[cfg(target_vendor = "apple")]
            native_metal_kernel: None,
        })
    }

    /// Compiles a native Apple Metal (`KernelSource::Msl` or `KernelSource::Metallib`) compute
    /// kernel through [`crate::metal::MetalInteropContext`] + zero-copy `wgpu` Metal passthrough (`L196.B`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::DeviceError`] if `spec` is not `Msl`/`Metallib`, template expansion
    /// fails, hardware threadgroup/binding/param limits are exceeded, or Metal compilation fails.
    #[cfg(target_vendor = "apple")]
    pub fn compile_metal_with_interop(
        device: &::wgpu::Device,
        uniform_ring_layout: &::wgpu::BindGroupLayout,
        interop: &crate::metal::MetalInteropContext,
        spec: &KernelSpec<'_>,
    ) -> Result<Self, crate::error::DeviceError> {
        if !interop.is_msl_active() {
            return Err(crate::error::DeviceError::CompilationFailed {
                id: spec.id,
                reason: "wgpu Apple Metal MSL interop is inactive or disabled by environment"
                    .to_owned(),
            });
        }
        let extracted = extract_metal_spec(spec)?;
        let source_kind = extracted.source_kind;
        let declared_bindings = extracted.declared_bindings;
        let workgroup_size = extracted.workgroup_size;
        let push_constant_size = extracted.push_constant_size;
        let fp_tag = extracted.expanded_msl.as_str();
        let mtl_source = match extracted.raw_metallib {
            Some(bytes) => crate::metal::MetalPassthroughSource::Metallib(bytes),
            None => crate::metal::MetalPassthroughSource::Msl(fp_tag),
        };

        let [wx, wy, wz] = workgroup_size;
        if wx == 0 || wy == 0 || wz == 0 {
            return Err(crate::error::DeviceError::CompilationFailed {
                id: spec.id,
                reason: format!("Metal threadgroup size {workgroup_size:?} contains zero axis"),
            });
        }
        let limits = device.limits();
        let total_threads = u64::from(wx)
            .saturating_mul(u64::from(wy))
            .saturating_mul(u64::from(wz));
        if total_threads > u64::from(limits.max_compute_invocations_per_workgroup)
            || wx > limits.max_compute_workgroup_size_x
            || wy > limits.max_compute_workgroup_size_y
            || wz > limits.max_compute_workgroup_size_z
        {
            return Err(crate::error::DeviceError::CompilationFailed {
                id: spec.id,
                reason: format!(
                    "Metal threadgroup size {workgroup_size:?} ({total_threads} threads) exceeds device limits ({})",
                    limits.max_compute_invocations_per_workgroup
                ),
            });
        }
        if u64::from(push_constant_size) > super::uniform_ring::MAX_PARAM_BLOCK_SIZE_BYTES {
            return Err(crate::error::DeviceError::CompilationFailed {
                id: spec.id,
                reason: format!(
                    "Metal inline constant size {push_constant_size}B exceeds {}",
                    super::uniform_ring::MAX_PARAM_BLOCK_SIZE_BYTES
                ),
            });
        }
        let bindings = binding_infos_from_declared_types(declared_bindings);
        let storage_bindings = bindings
            .iter()
            .filter(|b| {
                matches!(
                    b.kind,
                    crate::layout::BindingType::Storage
                        | crate::layout::BindingType::StorageReadOnly
                )
            })
            .count();
        if storage_bindings > limits.max_storage_buffers_per_shader_stage as usize {
            return Err(crate::error::DeviceError::CompilationFailed {
                id: spec.id,
                reason: format!(
                    "Metal storage binding count {storage_bindings} exceeds max_storage_buffers_per_shader_stage {}",
                    limits.max_storage_buffers_per_shader_stage
                ),
            });
        }

        // Validate basic payload integrity before single-pass compilation via `wgpu-hal` Metal
        // passthrough (`PASSTHROUGH_SHADERS`). Avoids redundant eager `MTLComputePipelineState`
        // compilation on raw `MTLDevice` while capturing any Metal validation/compile failure
        // through scoped `wgpu` error capture.
        match mtl_source {
            crate::metal::MetalPassthroughSource::Msl(src) if src.trim().is_empty() => {
                return Err(crate::error::DeviceError::CompilationFailed {
                    id: spec.id,
                    reason: "Metal MSL shader source is empty".to_owned(),
                });
            }
            crate::metal::MetalPassthroughSource::Metallib(bytes)
                if bytes.len() < 4 || !bytes.starts_with(b"MTLB") =>
            {
                return Err(crate::error::DeviceError::CompilationFailed {
                    id: spec.id,
                    reason: "Metal library payload does not start with MTLB header".to_owned(),
                });
            }
            _ => {}
        }
        let label = non_empty_kernel_label(spec.id);
        let has_push_constants = push_constant_size > 0;
        let binding_read_only: Vec<bool> = bindings.iter().map(|b| !b.is_write).collect();
        let writable_binding_mask = bindings.iter().enumerate().fold(0u32, |mask, (idx, b)| {
            if b.is_write && idx < u32::BITS as usize {
                mask | (1u32 << idx)
            } else {
                mask
            }
        });
        let layout_signature = compute_layout_signature(&bindings, has_push_constants);
        let pipeline_uid = NEXT_WGPU_PIPELINE_UID.fetch_add(1, Ordering::Relaxed);
        let bind_group_layout_0 = create_bind_group_layout_0(device, spec.id, &bindings);
        let pipeline_layout = if has_push_constants {
            device.create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bind_group_layout_0), Some(uniform_ring_layout)],
                immediate_size: 0,
            })
        } else {
            device.create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(&bind_group_layout_0)],
                immediate_size: 0,
            })
        };

        let internal_guard = device.push_error_scope(::wgpu::ErrorFilter::Internal);
        let validation_guard = device.push_error_scope(::wgpu::ErrorFilter::Validation);
        let shader_module_res = crate::metal::create_wgpu_metal_passthrough_module(
            device,
            label,
            spec.entry_point,
            workgroup_size,
            mtl_source,
        );
        let pipeline_res = shader_module_res.map(|shader_module| {
            device.create_compute_pipeline(&::wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: Some(spec.entry_point),
                compilation_options: kernel_compilation_options(),
                cache: None,
            })
        });
        let validation_err = futures::executor::block_on(validation_guard.pop());
        let internal_err = futures::executor::block_on(internal_guard.pop());
        let pipeline = pipeline_res?;
        if let Some(err) = validation_err.or(internal_err) {
            return Err(crate::error::DeviceError::CompilationFailed {
                id: spec.id,
                reason: format!("wgpu Metal passthrough compile failed: {err}"),
            });
        }
        let cache_key = WgpuPipelineCacheKey::compute_with_policy(
            fp_tag,
            spec.entry_point,
            &bindings,
            has_push_constants,
            WgpuShaderBoundsPolicy::Trusted,
        );
        Ok(Self {
            id: spec.id,
            source_kind,
            pipeline_uid,
            layout_signature,
            shader_bounds_policy: WgpuShaderBoundsPolicy::Trusted,
            cache_key,
            entry_point: spec.entry_point.to_owned(),
            workgroup_size,
            max_total_threads_per_threadgroup: limits.max_compute_invocations_per_workgroup,
            declared_push_constant_size: push_constant_size,
            has_push_constants,
            bindings,
            binding_read_only,
            writable_binding_mask,
            bind_group_layout_0: crate::wgpu_send_sync::SendSyncWgpu::new(bind_group_layout_0),
            pipeline: crate::wgpu_send_sync::SendSyncWgpu::new(pipeline),
            native_metal_kernel: None,
        })
    }

    /// Returns the origin source format (`Wgsl`, `MetalMsl`, or `MetalLib`) of this kernel (`L196.B`).
    #[must_use]
    pub const fn source_kind(&self) -> WgpuKernelSourceKind {
        self.source_kind
    }

    /// Returns `true` when this kernel executes a native Apple Metal pipeline (`L196.B`).
    #[must_use]
    pub const fn is_metal_native(&self) -> bool {
        self.source_kind.is_metal_native()
    }

    /// Returns the hardware `maxTotalThreadsPerThreadgroup` ceiling for this compiled pipeline (`L196.B`).
    #[must_use]
    pub const fn max_total_threads_per_threadgroup(&self) -> u32 {
        self.max_total_threads_per_threadgroup
    }

    /// Returns the explicitly declared inline constant size in bytes (`> 0` on Metal `Msl`/`Metallib`
    /// kernels with `constant` parameters; `0` on WGSL kernels reflected dynamically).
    #[must_use]
    pub const fn declared_push_constant_size(&self) -> u32 {
        self.declared_push_constant_size
    }

    /// Returns the underlying validated [`crate::metal::MetalComputeKernel`] on Apple Metal kernels.
    #[cfg(target_vendor = "apple")]
    #[must_use]
    pub fn native_metal_kernel(&self) -> Option<&crate::metal::MetalComputeKernel> {
        self.native_metal_kernel.as_deref()
    }

    /// Returns the effective [`WgpuShaderBoundsPolicy`] compiled into this kernel (`L192.B`).
    #[must_use]
    pub const fn shader_bounds_policy(&self) -> WgpuShaderBoundsPolicy {
        self.shader_bounds_policy
    }

    /// Returns the deterministic [`WgpuPipelineCacheKey`] for this kernel (incorporating
    /// [`Self::shader_bounds_policy`], `L192.B`).
    #[must_use]
    pub const fn pipeline_cache_key(&self) -> WgpuPipelineCacheKey {
        self.cache_key
    }

    /// Returns the monotonic unique identifier of this compiled [`::wgpu::ComputePipeline`].
    #[must_use]
    pub const fn pipeline_uid(&self) -> u64 {
        self.pipeline_uid
    }

    /// Returns the structural group-0 binding layout signature of this kernel.
    #[must_use]
    pub const fn layout_signature(&self) -> u64 {
        self.layout_signature
    }

    /// Returns the group 0 bind group layout.
    #[must_use]
    pub const fn bind_group_layout_0(&self) -> &::wgpu::BindGroupLayout {
        self.bind_group_layout_0.inner()
    }

    /// Returns the reflected group 0 bindings in ascending binding order.
    #[must_use]
    pub fn bindings(&self) -> &[BindingInfo] {
        &self.bindings
    }

    /// Returns the number of storage buffer bindings expected by this kernel in group 0.
    #[must_use]
    pub const fn binding_count(&self) -> usize {
        self.binding_read_only.len()
    }

    /// Per-binding read-only flags in binding order, as declared by the shader's address spaces.
    #[must_use]
    pub fn binding_read_only(&self) -> &[bool] {
        &self.binding_read_only
    }

    /// Precomputed bitmask of writable bindings (`bit i == 1` iff binding `i` has `read_write` access).
    #[must_use]
    pub const fn writable_binding_mask(&self) -> u32 {
        self.writable_binding_mask
    }

    /// Returns a reference to the compiled [`::wgpu::ComputePipeline`].
    #[must_use]
    pub const fn pipeline(&self) -> &::wgpu::ComputePipeline {
        self.pipeline.inner()
    }

    pub(super) fn pipeline_handle(
        &self,
    ) -> crate::wgpu_send_sync::SendSyncWgpu<::wgpu::ComputePipeline> {
        self.pipeline.clone()
    }

    /// Whether this kernel consumes push constants via uniform ring buffer (Group 1).
    #[must_use]
    pub const fn has_push_constants(&self) -> bool {
        self.has_push_constants
    }
}

impl ComputeKernel for WgpuKernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }

    fn push_constant_size(&self) -> u32 {
        self.declared_push_constant_size
    }

    fn bindings(&self) -> &[BindingInfo] {
        &self.bindings
    }

    fn binding_count(&self) -> usize {
        self.bindings.len()
    }

    fn linear(&self, items: u32) -> Dispatch {
        Dispatch::x(workgroups_for(items, self.workgroup_size[0]))
    }

    fn grid(&self, width: u32, height: u32) -> Dispatch {
        Dispatch::xy(
            workgroups_for(width, self.workgroup_size[0]),
            workgroups_for(height, self.workgroup_size[1]),
        )
    }
}

fn non_empty_kernel_label(id: KernelId) -> &'static str {
    let raw = id.as_str();
    if raw.trim().is_empty() {
        "wgpu_kernel"
    } else {
        raw
    }
}

fn create_bind_group_layout_0(
    device: &::wgpu::Device,
    id: KernelId,
    bindings: &[BindingInfo],
) -> ::wgpu::BindGroupLayout {
    let mut entries = Vec::with_capacity(bindings.len());
    for (idx, info) in bindings.iter().enumerate() {
        let Ok(binding) = u32::try_from(idx) else {
            continue;
        };
        let ty = match info.kind {
            crate::layout::BindingType::Storage | crate::layout::BindingType::StorageReadOnly => {
                ::wgpu::BindingType::Buffer {
                    ty: ::wgpu::BufferBindingType::Storage {
                        read_only: !info.is_write,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            }
            crate::layout::BindingType::Uniform => ::wgpu::BindingType::Buffer {
                ty: ::wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            crate::layout::BindingType::StorageImage2D => ::wgpu::BindingType::StorageTexture {
                access: ::wgpu::StorageTextureAccess::WriteOnly,
                format: ::wgpu::TextureFormat::Rgba16Float,
                view_dimension: ::wgpu::TextureViewDimension::D2,
            },
            crate::layout::BindingType::SampledImage2D => ::wgpu::BindingType::Texture {
                sample_type: ::wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: ::wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            crate::layout::BindingType::SampledImage3D => ::wgpu::BindingType::Texture {
                sample_type: ::wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: ::wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            crate::layout::BindingType::Sampler => {
                ::wgpu::BindingType::Sampler(::wgpu::SamplerBindingType::Filtering)
            }
        };
        entries.push(::wgpu::BindGroupLayoutEntry {
            binding,
            visibility: ::wgpu::ShaderStages::COMPUTE,
            ty,
            count: None,
        });
    }

    device.create_bind_group_layout(&::wgpu::BindGroupLayoutDescriptor {
        label: Some(non_empty_kernel_label(id)),
        entries: &entries,
    })
}

/// Compilation options shared by every wgpu compute kernel.
///
/// `zero_initialize_workgroup_memory` is off: naga's polyfill makes one invocation of every
/// workgroup clear all `var<workgroup>` storage serially before a barrier, so kernels that
/// dispatch one workgroup per expert tile and return early for empty buckets pay for the clear
/// on every workgroup. First-party kernels never read workgroup storage before writing it: the
/// Vulkan backend already compiles them with `ZeroInitializeWorkgroupMemoryMode::None`, and the
/// `L188.L` conformance audit checks `var<workgroup>` barrier coverage. Browser WebGPU ignores
/// this option and always zero-initializes.
fn kernel_compilation_options() -> ::wgpu::PipelineCompilationOptions<'static> {
    ::wgpu::PipelineCompilationOptions {
        zero_initialize_workgroup_memory: false,
        ..::wgpu::PipelineCompilationOptions::default()
    }
}

struct PipelineBuildInput<'a> {
    id: KernelId,
    layout_0: &'a ::wgpu::BindGroupLayout,
    uniform_layout: Option<&'a ::wgpu::BindGroupLayout>,
    source: &'a str,
    entry_point: &'a str,
    pipeline_cache: Option<&'a ::wgpu::PipelineCache>,
    bounds_policy: WgpuShaderBoundsPolicy,
}

fn create_pipeline(
    device: &::wgpu::Device,
    input: &PipelineBuildInput<'_>,
) -> (::wgpu::ComputePipeline, WgpuShaderBoundsPolicy) {
    let label = Some(non_empty_kernel_label(input.id));
    let pipeline_layout = if let Some(uniform_layout) = input.uniform_layout {
        device.create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(input.layout_0), Some(uniform_layout)],
            immediate_size: 0,
        })
    } else {
        device.create_pipeline_layout(&::wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(input.layout_0)],
            immediate_size: 0,
        })
    };

    #[cfg(target_arch = "wasm32")]
    let sanitized_source = sanitize_wgsl_for_webgpu_browser(input.source);
    #[cfg(not(target_arch = "wasm32"))]
    let sanitized_source = sanitize_wgsl_for_naga(input.source);
    let shader_descriptor = ::wgpu::ShaderModuleDescriptor {
        label,
        source: ::wgpu::ShaderSource::Wgsl(sanitized_source),
    };
    let (shader_module, executed_policy) =
        crate::trusted_shader::create_shader_module(device, shader_descriptor, input.bounds_policy);

    let pipeline = device.create_compute_pipeline(&::wgpu::ComputePipelineDescriptor {
        label,
        layout: Some(&pipeline_layout),
        module: &shader_module,
        entry_point: Some(input.entry_point),
        compilation_options: kernel_compilation_options(),
        cache: input.pipeline_cache,
    });
    (pipeline, executed_policy)
}
