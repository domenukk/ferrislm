//! Hardware capabilities, limits, and upload strategies.

#![forbid(unsafe_code)]

use crate::device::DeviceKindHint;

/// Minimum required storage buffer bindings per shader stage (architectural floor: 8).
pub const MIN_STORAGE_BUFFERS_PER_STAGE: u32 = 8;

/// Minimum required storage buffer binding size in bytes (architectural floor: 128 MiB).
pub const MIN_STORAGE_BUFFER_BINDING_SIZE: u64 = 128 * 1024 * 1024;

/// Minimum required maximum buffer size in bytes (architectural floor: 128 MiB).
pub const MIN_BUFFER_SIZE: u64 = 128 * 1024 * 1024;

/// Minimum required compute invocations per workgroup (architectural floor: 256).
pub const MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP: u32 = 256;

/// Minimum required workgroup shared memory size in bytes (architectural floor: 16 KiB).
pub const MIN_COMPUTE_WORKGROUP_STORAGE_SIZE: u32 = 16_384;

/// Maximum emulated push constant parameter buffer capacity in bytes.
pub const MAX_EMULATED_PUSH_CONSTANT_SIZE: usize = 1024;

/// Strategy for uploading host memory into device-accessible buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UploadStrategy {
    /// Unified host/device memory; host writes are directly visible.
    DirectUnified,
    /// Discrete device memory; host writes should stage through a transfer buffer.
    StagingBufferCopy,
}

/// Hardware SIMD / subgroup execution capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubgroupSupport {
    /// Workgroup/subgroup execution width in invocations.
    pub subgroup_size: u32,
    /// Whether basic subgroup operations (e.g. vote, ballot) are supported.
    pub supports_basic: bool,
    /// Whether subgroup arithmetic operations (e.g. subgroupAdd) are supported.
    pub supports_arithmetic: bool,
}

impl SubgroupSupport {
    /// Standard subgroup support configuration for a single-threaded CPU device.
    pub const CPU_REFERENCE: Self = Self {
        subgroup_size: 1,
        supports_basic: true,
        supports_arithmetic: true,
    };
}

/// Host mailbox support for device-side miss and synchronization decisions (`L100.C.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MailboxSupport {
    /// Persistently mapped host-visible memory accessible concurrently with GPU execution.
    PersistentlyMapped,
    /// WebGPU/wgpu fallback requiring fence synchronization or async mapping.
    FenceFallback,
}

/// Policy governing how a device may bind multiple storage-buffer regions in a single compute pass (`L188.I`).
///
/// Explicitly separates **same-buffer read+write aliasing** (`AliasedSameBufferAllowed`, unsupported
/// on WebGPU and MoltenVK) from **distinct-buffer multi-output dispatches** (always supported on
/// every backend so fused multi-output kernels can run safely everywhere).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageBindingPolicy {
    /// Two non-overlapping sub-ranges of the *same* storage buffer may be bound concurrently
    /// (including one `read` + one `read_write` slice), in addition to distinct buffers.
    AliasedSameBufferAllowed,
    /// Each `read_write` output binding must reside in a distinct buffer from any `read` binding
    /// in the same dispatch (WebGPU / MoltenVK rule); distinct-buffer multi-output kernels remain
    /// fully supported.
    DistinctBuffersOnly,
}

/// Hardware capabilities and limits of a compute device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCaps {
    /// Subgroup/SIMD execution capabilities.
    pub subgroup: SubgroupSupport,
    /// Maximum size of a single storage buffer binding in bytes.
    pub max_storage_buffer_range: u64,
    /// Maximum size of a single buffer allocation in bytes.
    ///
    /// Distinct from [`Self::max_storage_buffer_range`]: a backend may allow a buffer larger than
    /// any single binding can address, and require the caller to bind it in windows.
    pub max_buffer_size: u64,
    /// Minimum required storage-buffer offset alignment in bytes.
    pub min_storage_buffer_offset_alignment: u64,
    /// Maximum number of buffers bound per single dispatch.
    pub max_bindings_per_dispatch: u32,
    /// Maximum push constant / parameter size in bytes.
    pub max_push_constant_size: usize,
    /// Whether hardware 16-bit floating point math is natively supported.
    pub supports_f16: bool,
    /// Whether timestamp queries for GPU profiling are supported.
    pub supports_timestamps: bool,
    /// Whether cooperative matrix math instructions are natively supported (`VK_KHR_cooperative_matrix`).
    pub supports_cooperative_matrix: bool,
    /// Whether direct-dequant cooperative matrix tensor loads are advertised (`VK_NV_cooperative_matrix2`,
    /// `L148.E.1`, `docs/design/llama_cpp_parity.md` §2.2).
    pub supports_cooperative_matrix2: bool,
    /// Whether native `bfloat16` shader arithmetic and storage are advertised (`VK_KHR_shader_bfloat16`,
    /// `L148.E.1`, `docs/design/llama_cpp_parity.md` §2.6).
    pub supports_shader_bfloat16: bool,
    /// Whether native Metal objects interop is supported (`VK_EXT_metal_objects`).
    pub supports_metal_objects: bool,
    /// Whether 4-element packed 8-bit integer dot product instructions (`VK_KHR_shader_integer_dot_product` / `packed_4x8_integer_dot_product` / `dot4I8Packed`) are natively supported (`L110.A.2`).
    pub has_integer_dot_product: bool,
    /// Maximum number of invocations in a single workgroup.
    pub max_workgroup_invocations: u32,
    /// Whether two non-overlapping slices of the same storage buffer may be bound to one dispatch.
    ///
    /// WebGPU and `MoltenVK` (whose underlying Metal runtime rejects binding read-only and
    /// read-write sub-ranges of the same `VkBuffer` in one compute dispatch, `L184.C`) reject
    /// that aliasing, so a recorder targeting such a device backs each binding with a distinct
    /// buffer instead of sub-allocating one arena.
    pub supports_aliased_storage_bindings: bool,
    /// Recommended upload strategy for host-to-device transfers.
    pub upload_strategy: UploadStrategy,
    /// Coarse classification hint for this device.
    pub kind_hint: DeviceKindHint,
    /// Host mailbox support strategy (`L100.C.3`).
    pub mailbox_support: MailboxSupport,
    /// PCI / Vulkan vendor ID (e.g. `0x1002` for AMD, `0x10DE` for NVIDIA).
    pub vendor_id: u32,
    /// PCI / Vulkan device ID.
    pub device_id: u32,
    /// Driver version encoded as reported by driver.
    pub driver_version: u32,
    /// Detected hardware architecture classification (`L142.B.1`).
    pub architecture: GpuArchitecture,
    /// Architecture-tuned execution parameters (`L142.B.1`).
    pub kernel_tuning: KernelTuning,
}

/// Canonical alias for [`DeviceCaps`] (`L110.A.2`).
pub type Capabilities = DeviceCaps;

/// PCI / Vulkan vendor ID for AMD (`0x1002`).
pub const VENDOR_ID_AMD: u32 = 0x1002;
/// PCI / Vulkan vendor ID for NVIDIA (`0x10DE`).
pub const VENDOR_ID_NVIDIA: u32 = 0x10DE;
/// PCI / Vulkan vendor ID for Intel (`0x8086`).
pub const VENDOR_ID_INTEL: u32 = 0x8086;
/// PCI / Vulkan vendor ID for Apple (`0x106B`).
pub const VENDOR_ID_APPLE: u32 = 0x106B;
/// PCI / Vulkan vendor ID for Qualcomm (`0x5143`).
pub const VENDOR_ID_QUALCOMM: u32 = 0x5143;
/// PCI / Vulkan vendor ID for ARM (`0x13B5`).
pub const VENDOR_ID_ARM: u32 = 0x13B5;

/// GPU microarchitecture classification modelled on `vk_device_architecture` in upstream
/// `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`L142.B.1`, `docs/design/llama_cpp_parity.md` §12.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum GpuArchitecture {
    /// AMD RDNA 1 microarchitecture (Navi 10, Navi 12, Navi 14, RX 5000 series).
    AmdRdna1,
    /// AMD RDNA 2 microarchitecture (Navi 21, Navi 22, Navi 23, Navi 24, RX 6000 series).
    AmdRdna2,
    /// AMD RDNA 3 microarchitecture (Navi 31, Navi 32, Navi 33, RX 7000 series).
    AmdRdna3,
    /// Intel Xe2 microarchitecture (Battlemage discrete, Lunar Lake integrated).
    IntelXe2,
    /// NVIDIA Turing microarchitecture (TU102, TU104, TU106, TU116, TU117, GTX 16xx, RTX 20xx).
    NvidiaTuring,
    /// NVIDIA Ampere or newer microarchitecture (Ampere GA10x/RTX 30xx, Ada AD10x/RTX 40xx, Hopper GH100, Blackwell `GB20x`).
    NvidiaAmpereOrNewer,
    /// Apple Silicon GPU microarchitecture (M1, M2, M3, M4 and variants).
    AppleM,
    /// Qualcomm Adreno mobile GPU microarchitecture.
    Adreno,
    /// ARM Mali / Immortalis mobile GPU microarchitecture.
    Mali,
    /// Unclassified, software emulation, or generic fallback architecture.
    #[default]
    Generic,
}

impl GpuArchitecture {
    /// Returns the canonical kebab-case identifier for this architecture.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AmdRdna1 => "amd-rdna1",
            Self::AmdRdna2 => "amd-rdna2",
            Self::AmdRdna3 => "amd-rdna3",
            Self::IntelXe2 => "intel-xe2",
            Self::NvidiaTuring => "nvidia-turing",
            Self::NvidiaAmpereOrNewer => "nvidia-ampere-or-newer",
            Self::AppleM => "apple-m",
            Self::Adreno => "adreno",
            Self::Mali => "mali",
            Self::Generic => "generic",
        }
    }

    /// Derives the GPU architecture classification from vendor ID, device ID, and device name string
    /// modelled on `vk_device_architecture` in `llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` (`L142.B.1`).
    #[must_use]
    pub fn derive(vendor_id: u32, device_id: u32, device_name: &str) -> Self {
        match vendor_id {
            VENDOR_ID_AMD => Self::derive_amd(device_id, device_name),
            VENDOR_ID_INTEL => Self::derive_intel(device_id, device_name),
            VENDOR_ID_NVIDIA => Self::derive_nvidia(device_id, device_name),
            VENDOR_ID_APPLE => Self::AppleM,
            VENDOR_ID_QUALCOMM => Self::Adreno,
            VENDOR_ID_ARM => Self::Mali,
            _ => Self::derive_from_name(device_name),
        }
    }

    fn derive_amd(device_id: u32, device_name: &str) -> Self {
        if matches!(device_id, 0x7440..=0x749F)
            || contains_ignore_ascii_case(device_name, "rdna3")
            || contains_ignore_ascii_case(device_name, "rdna 3")
            || contains_ignore_ascii_case(device_name, "navi 3")
        {
            return Self::AmdRdna3;
        }
        if matches!(device_id, 0x73A0..=0x743F)
            || contains_ignore_ascii_case(device_name, "rdna2")
            || contains_ignore_ascii_case(device_name, "rdna 2")
            || contains_ignore_ascii_case(device_name, "navi 2")
        {
            return Self::AmdRdna2;
        }
        if matches!(device_id, 0x7310..=0x731F | 0x7340..=0x734F | 0x7360..=0x736F)
            || contains_ignore_ascii_case(device_name, "rdna1")
            || contains_ignore_ascii_case(device_name, "rdna 1")
            || contains_ignore_ascii_case(device_name, "navi 1")
        {
            return Self::AmdRdna1;
        }
        Self::Generic
    }

    fn derive_intel(device_id: u32, device_name: &str) -> Self {
        if matches!(device_id, 0xE200..=0xE2FF | 0x6400..=0x64FF)
            || contains_ignore_ascii_case(device_name, "xe2")
            || contains_ignore_ascii_case(device_name, "battlemage")
            || contains_ignore_ascii_case(device_name, "lunar lake")
        {
            return Self::IntelXe2;
        }
        Self::Generic
    }

    fn derive_nvidia(device_id: u32, device_name: &str) -> Self {
        if matches!(device_id, 0x1E00..=0x1FFF | 0x2180..=0x21FF)
            || contains_ignore_ascii_case(device_name, "turing")
            || contains_ignore_ascii_case(device_name, "gtx 16")
            || contains_ignore_ascii_case(device_name, "rtx 20")
        {
            return Self::NvidiaTuring;
        }
        if matches!(device_id, 0x2080..=0x20FF | 0x2200..=0x28FF | 0x2900..=0x2FFF)
            || contains_ignore_ascii_case(device_name, "ampere")
            || contains_ignore_ascii_case(device_name, "ada")
            || contains_ignore_ascii_case(device_name, "hopper")
            || contains_ignore_ascii_case(device_name, "blackwell")
            || contains_ignore_ascii_case(device_name, "rtx 30")
            || contains_ignore_ascii_case(device_name, "rtx 40")
            || contains_ignore_ascii_case(device_name, "rtx 50")
            || contains_ignore_ascii_case(device_name, "a100")
            || contains_ignore_ascii_case(device_name, "h100")
            || contains_ignore_ascii_case(device_name, "b200")
        {
            return Self::NvidiaAmpereOrNewer;
        }
        Self::Generic
    }

    fn derive_from_name(device_name: &str) -> Self {
        if contains_ignore_ascii_case(device_name, "apple m")
            || contains_ignore_ascii_case(device_name, "apple")
        {
            Self::AppleM
        } else if contains_ignore_ascii_case(device_name, "adreno") {
            Self::Adreno
        } else if contains_ignore_ascii_case(device_name, "mali")
            || contains_ignore_ascii_case(device_name, "immortalis")
        {
            Self::Mali
        } else {
            Self::Generic
        }
    }

    /// Returns the tuned kernel execution constants for this architecture (`L142.B.1`).
    #[must_use]
    pub const fn kernel_tuning(self) -> KernelTuning {
        match self {
            Self::AmdRdna1 => TUNING_AMD_RDNA1,
            Self::AmdRdna2 => TUNING_AMD_RDNA2,
            Self::AmdRdna3 => TUNING_AMD_RDNA3,
            Self::IntelXe2 => TUNING_INTEL_XE2,
            Self::NvidiaTuring => TUNING_NVIDIA_TURING,
            Self::NvidiaAmpereOrNewer => TUNING_NVIDIA_AMPERE_OR_NEWER,
            Self::AppleM => TUNING_APPLE_M,
            Self::Adreno => TUNING_ADRENO,
            Self::Mali => TUNING_MALI,
            Self::Generic => TUNING_GENERIC,
        }
    }
}

impl core::fmt::Display for GpuArchitecture {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Architecture-specific kernel tuning constants (`L142.B.1`, `docs/design/llama_cpp_parity.md` §12.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KernelTuning {
    /// Workgroup size in invocations.
    pub workgroup_size: u32,
    /// Number of rows processed per workgroup.
    pub rows_per_workgroup: u32,
    /// Subgroup size in invocations.
    pub subgroup_size: u32,
    /// Cooperative matrix tile M dimension.
    pub cooperative_matrix_tile_m: u32,
    /// Cooperative matrix tile N dimension.
    pub cooperative_matrix_tile_n: u32,
    /// Cooperative matrix tile K dimension.
    pub cooperative_matrix_tile_k: u32,
}

impl Default for KernelTuning {
    fn default() -> Self {
        TUNING_GENERIC
    }
}

/// Tuning constants for AMD RDNA1 architectures (Wave32).
pub const TUNING_AMD_RDNA1: KernelTuning = KernelTuning {
    workgroup_size: 256,
    rows_per_workgroup: 2,
    subgroup_size: 32,
    cooperative_matrix_tile_m: 16,
    cooperative_matrix_tile_n: 16,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for AMD RDNA2 architectures (Wave32).
pub const TUNING_AMD_RDNA2: KernelTuning = KernelTuning {
    workgroup_size: 256,
    rows_per_workgroup: 2,
    subgroup_size: 32,
    cooperative_matrix_tile_m: 16,
    cooperative_matrix_tile_n: 16,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for AMD RDNA3 architectures (Dual-issue Wave32).
pub const TUNING_AMD_RDNA3: KernelTuning = KernelTuning {
    workgroup_size: 256,
    rows_per_workgroup: 4,
    subgroup_size: 32,
    cooperative_matrix_tile_m: 16,
    cooperative_matrix_tile_n: 16,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for Intel Xe2 architectures (16-wide XMX execution).
pub const TUNING_INTEL_XE2: KernelTuning = KernelTuning {
    workgroup_size: 128,
    rows_per_workgroup: 4,
    subgroup_size: 16,
    cooperative_matrix_tile_m: 8,
    cooperative_matrix_tile_n: 8,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for NVIDIA Turing architectures (Warp32).
pub const TUNING_NVIDIA_TURING: KernelTuning = KernelTuning {
    workgroup_size: 128,
    rows_per_workgroup: 2,
    subgroup_size: 32,
    cooperative_matrix_tile_m: 16,
    cooperative_matrix_tile_n: 8,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for NVIDIA Ampere and newer architectures (Warp32).
pub const TUNING_NVIDIA_AMPERE_OR_NEWER: KernelTuning = KernelTuning {
    workgroup_size: 128,
    rows_per_workgroup: 4,
    subgroup_size: 32,
    cooperative_matrix_tile_m: 16,
    cooperative_matrix_tile_n: 16,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for Apple Silicon GPU architectures (SIMD32).
pub const TUNING_APPLE_M: KernelTuning = KernelTuning {
    workgroup_size: 256,
    rows_per_workgroup: 4,
    subgroup_size: 32,
    cooperative_matrix_tile_m: 16,
    cooperative_matrix_tile_n: 16,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for Qualcomm Adreno mobile GPU architectures (Wave64).
pub const TUNING_ADRENO: KernelTuning = KernelTuning {
    workgroup_size: 128,
    rows_per_workgroup: 2,
    subgroup_size: 64,
    cooperative_matrix_tile_m: 8,
    cooperative_matrix_tile_n: 8,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for ARM Mali / Immortalis architectures (Warp16).
pub const TUNING_MALI: KernelTuning = KernelTuning {
    workgroup_size: 64,
    rows_per_workgroup: 2,
    subgroup_size: 16,
    cooperative_matrix_tile_m: 8,
    cooperative_matrix_tile_n: 8,
    cooperative_matrix_tile_k: 16,
};

/// Tuning constants for generic / unclassified GPU architectures.
pub const TUNING_GENERIC: KernelTuning = KernelTuning {
    workgroup_size: 128,
    rows_per_workgroup: 2,
    subgroup_size: 32,
    cooperative_matrix_tile_m: 16,
    cooperative_matrix_tile_n: 16,
    cooperative_matrix_tile_k: 16,
};

pub(crate) fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() {
        return true;
    }
    if h.len() < n.len() {
        return false;
    }
    h.windows(n.len()).any(|w| {
        w.iter()
            .zip(n.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    })
}

impl DeviceCaps {
    /// Returns the vendor ID if known, or 0.
    #[must_use]
    pub const fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    /// Returns the device ID if known, or 0.
    #[must_use]
    pub const fn device_id(&self) -> u32 {
        self.device_id
    }

    /// Returns the driver version if known, or 0.
    #[must_use]
    pub const fn driver_version(&self) -> u32 {
        self.driver_version
    }

    /// Returns the detected hardware architecture.
    #[must_use]
    pub const fn architecture(&self) -> GpuArchitecture {
        self.architecture
    }

    /// Returns the kernel tuning parameters.
    #[must_use]
    pub const fn kernel_tuning(&self) -> KernelTuning {
        self.kernel_tuning
    }

    /// Returns whether native Metal objects interop (`VK_EXT_metal_objects`) is supported.
    #[must_use]
    pub const fn has_metal_objects(&self) -> bool {
        self.supports_metal_objects
    }

    /// Returns whether native cooperative matrix math (`VK_KHR_cooperative_matrix`) is supported.
    #[must_use]
    pub const fn has_cooperative_matrix(&self) -> bool {
        self.supports_cooperative_matrix
    }

    /// Returns whether `dot4I8Packed` / `VK_KHR_shader_integer_dot_product` is supported (`L110.A.2`).
    #[must_use]
    pub const fn has_integer_dot_product(&self) -> bool {
        self.has_integer_dot_product
    }

    /// Returns whether native `bfloat16` math/storage is supported — either via Vulkan
    /// `VK_KHR_shader_bfloat16` (`supports_shader_bfloat16`) or Apple Silicon Metal `bfloat`
    /// (`architecture == GpuArchitecture::AppleM && supports_metal_objects`) (`L188.I`).
    #[must_use]
    pub const fn supports_bfloat16(&self) -> bool {
        self.supports_shader_bfloat16
            || (matches!(self.architecture, GpuArchitecture::AppleM) && self.supports_metal_objects)
    }

    /// Returns whether the backend advertises fine-grained subgroup size control
    /// (`VK_EXT_subgroup_size_control` on Vulkan native drivers with fixed subgroup width) (`L188.I`).
    #[must_use]
    pub const fn supports_subgroup_size_control(&self) -> bool {
        self.subgroup.supports_basic
            && self.subgroup.subgroup_size > 1
            && matches!(self.mailbox_support, MailboxSupport::PersistentlyMapped)
            && !matches!(self.kind_hint, DeviceKindHint::Cpu)
    }

    /// Returns `true` when fused multi-output kernels writing to **distinct** non-aliased storage
    /// output buffers are supported (`L188.I`).
    ///
    /// Cleanly separated from [`Self::supports_aliased_storage_bindings`]: even backends that
    /// forbid read+write aliasing within a single buffer (WebGPU, `MoltenVK`) safely run fused
    /// multi-output kernels when each output slice resides in its own buffer.
    #[must_use]
    pub const fn allow_distinct_slice_outputs(&self) -> bool {
        self.max_bindings_per_dispatch >= MIN_STORAGE_BUFFERS_PER_STAGE
    }

    /// Returns the exact [`StorageBindingPolicy`] for this device (`L188.I`).
    #[must_use]
    pub const fn storage_binding_policy(&self) -> StorageBindingPolicy {
        if self.supports_aliased_storage_bindings {
            StorageBindingPolicy::AliasedSameBufferAllowed
        } else {
            StorageBindingPolicy::DistinctBuffersOnly
        }
    }

    /// Returns the host mailbox support strategy (`L100.C.3`).
    #[must_use]
    pub const fn mailbox_support(&self) -> MailboxSupport {
        self.mailbox_support
    }

    /// Returns the minimum guaranteed power-of-two hardware subgroup width for lane-isolated
    /// `subgroupShuffleXor` butterfly reductions (`L196.A`).
    ///
    /// On variable-width `wgpu` adapters (`subgroup_size == 1`), resolves `32` for architectures
    /// whose hardware waves are always a multiple of `32` (`AmdRdna1/2/3`, `Adreno`, `AppleM`,
    /// `Nvidia*`) and `16` for `Mali` / `IntelXe2`, while keeping `1` on CPU or unknown adapters.
    #[must_use]
    pub const fn effective_subgroup_size(&self) -> u32 {
        const DYNAMIC_SENTINEL: u32 = 1;
        const KNOWN_SUBGROUP_16: u32 = 16;
        const KNOWN_SUBGROUP_32: u32 = 32;

        let sg = self.subgroup.subgroup_size;
        if sg == DYNAMIC_SENTINEL
            && self.subgroup.supports_basic
            && self.subgroup.supports_arithmetic
            && !matches!(self.kind_hint, DeviceKindHint::Cpu)
        {
            match self.architecture {
                GpuArchitecture::AmdRdna1
                | GpuArchitecture::AmdRdna2
                | GpuArchitecture::AmdRdna3
                | GpuArchitecture::Adreno
                | GpuArchitecture::AppleM
                | GpuArchitecture::NvidiaTuring
                | GpuArchitecture::NvidiaAmpereOrNewer => KNOWN_SUBGROUP_32,
                GpuArchitecture::Mali | GpuArchitecture::IntelXe2 => KNOWN_SUBGROUP_16,
                GpuArchitecture::Generic => DYNAMIC_SENTINEL,
            }
        } else {
            sg
        }
    }
}

/// Device memory accounting reported by a backend that tracks its own allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryUsage {
    /// Bytes currently allocated on the device through this handle.
    pub allocated_bytes: u64,
    /// High-water mark of [`Self::allocated_bytes`] since the device was created.
    pub peak_allocated_bytes: u64,
    /// Device memory still available for allocation, when the backend can report a budget.
    pub available_bytes: Option<u64>,
}

pub use crate::device::{
    PIPELINE_COMPILES_TOTAL, PipelineTrackingDevice, WARMUP_COMPLETE, is_warmup_complete,
    mark_warmup_complete, pipeline_compiles_total, record_pipeline_compile,
    reset_pipeline_compiles_total, reset_warmup_complete,
};

#[cfg(test)]
pub(crate) const fn stub_test_caps() -> DeviceCaps {
    DeviceCaps {
        subgroup: SubgroupSupport::CPU_REFERENCE,
        max_storage_buffer_range: MIN_STORAGE_BUFFER_BINDING_SIZE,
        max_buffer_size: MIN_BUFFER_SIZE,
        min_storage_buffer_offset_alignment: 256,
        max_bindings_per_dispatch: MIN_STORAGE_BUFFERS_PER_STAGE,
        max_push_constant_size: MAX_EMULATED_PUSH_CONSTANT_SIZE,
        supports_f16: false,
        supports_timestamps: false,
        supports_cooperative_matrix: false,
        supports_cooperative_matrix2: false,
        supports_shader_bfloat16: false,
        supports_metal_objects: false,
        has_integer_dot_product: false,
        max_workgroup_invocations: MIN_COMPUTE_INVOCATIONS_PER_WORKGROUP,
        supports_aliased_storage_bindings: true,
        upload_strategy: UploadStrategy::DirectUnified,
        kind_hint: DeviceKindHint::Cpu,
        mailbox_support: MailboxSupport::PersistentlyMapped,
        vendor_id: 0,
        device_id: 0,
        driver_version: 0,
        architecture: GpuArchitecture::Generic,
        kernel_tuning: GpuArchitecture::Generic.kernel_tuning(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_reference_subgroup_is_valid() {
        let sub = SubgroupSupport::CPU_REFERENCE;
        assert_eq!(sub.subgroup_size, 1);
        assert!(sub.supports_basic);
        assert!(sub.supports_arithmetic);
    }
}
