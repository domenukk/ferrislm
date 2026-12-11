//! Feature flags and capabilities for Vulkan compute devices.

/// Canonical extension name for `VK_EXT_external_memory_host`.
pub const EXT_EXTERNAL_MEMORY_HOST: &std::ffi::CStr = c"VK_EXT_external_memory_host";
/// Canonical extension name for `VK_KHR_cooperative_matrix`.
pub const EXT_COOPERATIVE_MATRIX: &std::ffi::CStr = c"VK_KHR_cooperative_matrix";
/// Canonical extension name for `VK_EXT_metal_objects`.
pub const EXT_METAL_OBJECTS: &std::ffi::CStr = c"VK_EXT_metal_objects";
/// Canonical extension name for `VK_KHR_shader_integer_dot_product` (`L110.A.2`).
pub const EXT_SHADER_INTEGER_DOT_PRODUCT: &std::ffi::CStr = c"VK_KHR_shader_integer_dot_product";
/// Canonical extension name for `VK_EXT_memory_budget`.
pub const EXT_MEMORY_BUDGET: &std::ffi::CStr = c"VK_EXT_memory_budget";
/// Canonical extension name for `VK_NV_cooperative_matrix2` (`L148.E.1`,
/// `docs/design/llama_cpp_parity.md` §2.2).
pub const EXT_COOPERATIVE_MATRIX2: &std::ffi::CStr = c"VK_NV_cooperative_matrix2";
/// Canonical extension name for `VK_KHR_shader_bfloat16` (`L148.E.1`,
/// `docs/design/llama_cpp_parity.md` §2.6).
pub const EXT_SHADER_BFLOAT16: &std::ffi::CStr = c"VK_KHR_shader_bfloat16";
/// Canonical extension name for `VK_EXT_memory_priority` (`L89.E.1`).
pub const EXT_MEMORY_PRIORITY: &std::ffi::CStr = c"VK_EXT_memory_priority";
/// Canonical extension name for `VK_EXT_subgroup_size_control` (`L188.I`).
pub const EXT_SUBGROUP_SIZE_CONTROL: &std::ffi::CStr = c"VK_EXT_subgroup_size_control";

/// Feature name string for [`Feature::SUBGROUPS`].
pub const FEATURE_NAME_SUBGROUPS: &str = "Subgroups";
/// Feature name string for [`Feature::F16`].
pub const FEATURE_NAME_F16: &str = "F16";
/// Feature name string for [`Feature::INT64`].
pub const FEATURE_NAME_INT64: &str = "Int64";
/// Feature name string for [`Feature::ATOMICS`].
pub const FEATURE_NAME_ATOMICS: &str = "Atomics";
/// Feature name string for [`Feature::TIMESTAMPS`].
pub const FEATURE_NAME_TIMESTAMPS: &str = "Timestamps";
/// Feature name string for [`Feature::TIMELINE_SEMAPHORES`].
pub const FEATURE_NAME_TIMELINE_SEMAPHORES: &str = "TimelineSemaphores";
/// Feature name string for [`Feature::BUFFER_DEVICE_ADDRESS`].
pub const FEATURE_NAME_BUFFER_DEVICE_ADDRESS: &str = "BufferDeviceAddress";
/// Feature name string for [`Feature::MEMORY_BUDGET`].
pub const FEATURE_NAME_MEMORY_BUDGET: &str = "MemoryBudget";
/// Feature name string for [`Feature::EXTERNAL_MEMORY_HOST`].
pub const FEATURE_NAME_EXTERNAL_MEMORY_HOST: &str = "ExternalMemoryHost";
/// Feature name string for [`Feature::COOPERATIVE_MATRIX`].
pub const FEATURE_NAME_COOPERATIVE_MATRIX: &str = "CooperativeMatrix";
/// Feature name string for [`Feature::METAL_OBJECTS`].
pub const FEATURE_NAME_METAL_OBJECTS: &str = "MetalObjects";
/// Feature name string for [`Feature::INTEGER_DOT_PRODUCT`].
pub const FEATURE_NAME_INTEGER_DOT_PRODUCT: &str = "IntegerDotProduct";
/// Feature name string for [`Feature::COOPERATIVE_MATRIX2`].
pub const FEATURE_NAME_COOPERATIVE_MATRIX2: &str = "CooperativeMatrix2";
/// Feature name string for [`Feature::SHADER_BFLOAT16`].
pub const FEATURE_NAME_SHADER_BFLOAT16: &str = "ShaderBfloat16";
/// Feature name string for [`Feature::MEMORY_PRIORITY`].
pub const FEATURE_NAME_MEMORY_PRIORITY: &str = "MemoryPriority";
/// Feature name string for [`Feature::SUBGROUP_SIZE_CONTROL`].
pub const FEATURE_NAME_SUBGROUP_SIZE_CONTROL: &str = "SubgroupSizeControl";

/// Device capabilities and optional Vulkan features that can be queried or required.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Feature(pub u32);

impl Feature {
    /// No features.
    pub const NONE: Self = Self(0);
    /// SPIR-V subgroup operations in compute shaders (Vulkan 1.1 subgroups).
    pub const SUBGROUPS: Self = Self(1 << 0);
    /// 16-bit floating point arithmetic (`shader_float16` / `VK_KHR_shader_float16_int8`).
    pub const F16: Self = Self(1 << 1);
    /// 64-bit integer arithmetic in shaders (`shaderInt64`).
    pub const INT64: Self = Self(1 << 2);
    /// Atomic operations in storage buffers (Vulkan 1.0 core 32-bit atomics).
    pub const ATOMICS: Self = Self(1 << 3);
    /// GPU timestamp queries in compute queues (`timestampValidBits > 0`).
    pub const TIMESTAMPS: Self = Self(1 << 4);
    /// Timeline semaphores (`VK_KHR_timeline_semaphore` or Vulkan 1.2 core).
    pub const TIMELINE_SEMAPHORES: Self = Self(1 << 5);
    /// Buffer device address (`bufferDeviceAddress`).
    pub const BUFFER_DEVICE_ADDRESS: Self = Self(1 << 6);
    /// Memory budget query support (`VK_EXT_memory_budget`).
    pub const MEMORY_BUDGET: Self = Self(1 << 7);
    /// Host pointer importation support (`VK_EXT_external_memory_host`).
    pub const EXTERNAL_MEMORY_HOST: Self = Self(1 << 8);
    /// Cooperative matrix support (`VK_KHR_cooperative_matrix`).
    pub const COOPERATIVE_MATRIX: Self = Self(1 << 9);
    /// Metal objects interop support (`VK_EXT_metal_objects`).
    pub const METAL_OBJECTS: Self = Self(1 << 10);
    /// 4x8 packed integer dot product support (`VK_KHR_shader_integer_dot_product` / `dot4I8Packed`) (`L110.A.2`).
    pub const INTEGER_DOT_PRODUCT: Self = Self(1 << 11);
    /// Direct-dequant cooperative matrix tensor loads (`VK_NV_cooperative_matrix2`,
    /// `coopMatLoadTensorNV` with a decode callback) (`L148.E.1`).
    pub const COOPERATIVE_MATRIX2: Self = Self(1 << 12);
    /// Native `bfloat16` shader arithmetic and storage (`VK_KHR_shader_bfloat16`) (`L148.E.1`).
    pub const SHADER_BFLOAT16: Self = Self(1 << 13);
    /// VRAM allocation priority hints (`VK_EXT_memory_priority`) (`L89.E.1`).
    pub const MEMORY_PRIORITY: Self = Self(1 << 14);
    /// Explicit subgroup size control (`VK_EXT_subgroup_size_control`) (`L188.I`).
    pub const SUBGROUP_SIZE_CONTROL: Self = Self(1 << 15);

    /// Checks whether `self` contains all flags present in `other`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Combines two sets of features.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Checks whether any flag is shared between `self` and `other`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Checks if no features are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns the names of all set features as a list of strings.
    #[must_use]
    pub fn names(self) -> Vec<&'static str> {
        let mut list = Vec::new();
        if self.contains(Self::SUBGROUPS) {
            list.push(FEATURE_NAME_SUBGROUPS);
        }
        if self.contains(Self::F16) {
            list.push(FEATURE_NAME_F16);
        }
        if self.contains(Self::INT64) {
            list.push(FEATURE_NAME_INT64);
        }
        if self.contains(Self::ATOMICS) {
            list.push(FEATURE_NAME_ATOMICS);
        }
        if self.contains(Self::TIMESTAMPS) {
            list.push(FEATURE_NAME_TIMESTAMPS);
        }
        if self.contains(Self::TIMELINE_SEMAPHORES) {
            list.push(FEATURE_NAME_TIMELINE_SEMAPHORES);
        }
        if self.contains(Self::BUFFER_DEVICE_ADDRESS) {
            list.push(FEATURE_NAME_BUFFER_DEVICE_ADDRESS);
        }
        if self.contains(Self::MEMORY_BUDGET) {
            list.push(FEATURE_NAME_MEMORY_BUDGET);
        }
        if self.contains(Self::EXTERNAL_MEMORY_HOST) {
            list.push(FEATURE_NAME_EXTERNAL_MEMORY_HOST);
        }
        if self.contains(Self::COOPERATIVE_MATRIX) {
            list.push(FEATURE_NAME_COOPERATIVE_MATRIX);
        }
        if self.contains(Self::METAL_OBJECTS) {
            list.push(FEATURE_NAME_METAL_OBJECTS);
        }
        if self.contains(Self::INTEGER_DOT_PRODUCT) {
            list.push(FEATURE_NAME_INTEGER_DOT_PRODUCT);
        }
        if self.contains(Self::COOPERATIVE_MATRIX2) {
            list.push(FEATURE_NAME_COOPERATIVE_MATRIX2);
        }
        if self.contains(Self::SHADER_BFLOAT16) {
            list.push(FEATURE_NAME_SHADER_BFLOAT16);
        }
        if self.contains(Self::MEMORY_PRIORITY) {
            list.push(FEATURE_NAME_MEMORY_PRIORITY);
        }
        if self.contains(Self::SUBGROUP_SIZE_CONTROL) {
            list.push(FEATURE_NAME_SUBGROUP_SIZE_CONTROL);
        }
        list
    }
}

impl std::ops::BitOr for Feature {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for Feature {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAnd for Feature {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

impl std::ops::BitAndAssign for Feature {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl std::ops::Not for Feature {
    type Output = Self;
    fn not(self) -> Self {
        Self(!self.0)
    }
}

impl std::ops::Sub for Feature {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 & !rhs.0)
    }
}

impl std::fmt::Debug for Feature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = self.names();
        if names.is_empty() {
            f.write_str("Feature(NONE)")
        } else {
            write!(f, "Feature({})", names.join(" | "))
        }
    }
}

impl std::fmt::Display for Feature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names = self.names();
        if names.is_empty() {
            f.write_str("NONE")
        } else {
            write!(f, "{}", names.join(" | "))
        }
    }
}
