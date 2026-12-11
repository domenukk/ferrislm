//! Native Vulkan 1.1–1.3 compute backend (`ash` + `naga`).

pub mod buffer;
pub mod command;
pub mod context;
pub mod device;
pub mod dispatch;
pub mod error;
pub mod external_host_mem;
pub mod heap;
pub mod image;
pub mod kernel;
pub mod layout;
pub mod limits;
pub mod pipeline_cache;
pub mod readback;
#[cfg(feature = "wgsl")]
pub mod reflect;
#[cfg(feature = "wgsl")]
pub mod spirv_cache;
pub mod texel_buffer;
pub mod trace;

pub use ash;
pub use bytemuck;
/// Shader templating: includes, conditionals, and typed parameters lowered to WGSL
/// `alias` and `const` declarations.
///
/// Lives in `wgsl-tmpl` so that build scripts can validate shader sources with the
/// same engine that expands them at runtime, without pulling in Vulkan.
#[cfg(feature = "wgsl")]
pub use wgsl_tmpl::{Template, WgslType};

#[cfg(feature = "wgsl")]
pub use crate::vulkan::spirv_cache::{
    PrebakedSpirvEntry, ReflectError, clear_prebaked_spirv_registry, compile_wgsl_to_spirv_cached,
    compile_wgsl_to_spirv_words_cached, lookup_prebaked_spirv, prebaked_spirv_digest,
    register_prebaked_spirv,
};
#[cfg(feature = "wgsl")]
pub use crate::vulkan::texel_buffer::{
    UniformTexelBufferDispatchSpec, UniformTexelBufferGpuBindings, UniformTexelBufferHostInputs,
    execute_uniform_texel_buffer_r32g32b32a32_uint,
    execute_uniform_texel_buffer_r32g32b32a32_uint_buffers,
};
pub use crate::{
    metal::MetalObjectsExport,
    vulkan::{
        buffer::{Binding, BindingType, Buffer, BufferSlice, StagingPoolTelemetry},
        command::{
            CommandList, Fence, ImageBarrier, QueryPool, QueueType, SecondaryCommandList, Stage,
            TimelineSemaphore,
        },
        context::{
            Context, ContextBuilder, DEFAULT_TIMEOUT, DeviceInfo, DeviceKind,
            EXT_COOPERATIVE_MATRIX, EXT_EXTERNAL_MEMORY_HOST, EXT_METAL_OBJECTS,
            EXT_SUBGROUP_SIZE_CONTROL, FEATURE_NAME_COOPERATIVE_MATRIX,
            FEATURE_NAME_EXTERNAL_MEMORY_HOST, FEATURE_NAME_METAL_OBJECTS,
            FEATURE_NAME_SUBGROUP_SIZE_CONTROL, Feature,
        },
        dispatch::Dispatch,
        error::{Error, Result},
        external_host_mem::{
            DEFAULT_MIN_IMPORTED_HOST_POINTER_ALIGNMENT, ExternalHostMemoryImporter,
            FALLBACK_REASON_ALIGNMENT_MISMATCH, FALLBACK_REASON_ANDROID_VM_PIN_BUDGET_EXCEEDED,
            FALLBACK_REASON_EXTENSION_UNAVAILABLE, FALLBACK_REASON_NOT_UNIFIED_MEMORY,
            FallbackLogGateRMode, GpuError, HostImportExtensionPolicy, HostImportPolicy,
            HostImportedMappingReceipt, HostPointerFallbackDiagnostic, HostPointerFallbackReason,
            HostPointerWeightImportOutcome, HostWeightOwner, HostWeightStorage,
            ImportedHostVkBuffer, KIB_TO_BYTES, MAX_ANDROID_VM_PIN_BYTES, PROC_SELF_STATUS_PATH,
            VM_PIN_FIELD_PREFIX, check_host_pointer_import_eligibility,
            clear_host_pointer_fallback_log, host_pointer_fallback_log_count,
            import_host_pointer_vk, import_host_weight_owner,
            import_or_copy_weight_pages_with_diagnostic, last_host_pointer_fallback_log,
            min_host_pointer_alignment, parse_proc_status_vm_pin_bytes,
            read_proc_self_vm_pin_bytes, set_simulated_proc_status_vm_pin,
            set_simulated_vm_pin_bytes, set_suppress_host_pointer_fallback_log_for_gate_r,
            validate_host_pointer_import,
        },
        heap::{Heap, MemoryPolicy},
        image::{
            INTERMEDIATE_IMAGE_2D_USAGE, Image2D, Image3D, SampledImage2DBinding, Sampler,
            StorageImage2DBinding,
        },
        kernel::{Kernel, KernelBuilder, SpecializationConstant},
        layout::{Member, Scalar, ScalarKind, ShaderType, TypeLayout},
        limits::{HeapBudget, MemoryBudgetReport, MemoryHeapInfo, MemoryTypeInfo},
        texel_buffer::{
            AdrenoUniformTexelBufferView, U32_WORDS_PER_RGBA32_TEXEL, VENDOR_ID_QUALCOMM_ADRENO,
            is_qualcomm_adreno_vendor, patch_spirv_texture_1d_to_uniform_texel_buffer,
        },
        trace::{
            BarrierAuditError, BindingTraceRecord, DispatchTrace, DispatchTraceRecord, TraceEvent,
        },
    },
};
