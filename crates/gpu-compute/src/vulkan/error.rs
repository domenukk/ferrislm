//! Error and result types for the crate.

use std::time::Duration;

use crate::vulkan::BindingType;

/// Convenience alias for results produced by this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while setting up or running GPU compute work.
///
/// The enum is `#[non_exhaustive]`: new variants may be added in minor releases,
/// so always include a `_ =>` arm when matching exhaustively.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The Vulkan loader (`libvulkan` / `vulkan-1.dll` / `libMoltenVK`) could not be loaded.
    ///
    /// On macOS this usually means `MoltenVK` is not installed
    /// (`brew install molten-vk`).
    #[error(
        "could not load the Vulkan loader: {0}. \
         On macOS install MoltenVK with `brew install molten-vk`"
    )]
    LoaderUnavailable(#[from] ash::LoadingError),

    /// A Vulkan API call returned an error code.
    #[error("Vulkan call failed: {0}")]
    Vulkan(#[from] ash::vk::Result),

    /// No Vulkan-capable physical device is present on this machine.
    #[error("no Vulkan physical device is available")]
    NoDevice,

    /// The requested device index is out of range.
    #[error("device index {requested} is out of range ({available} device(s) available)")]
    DeviceIndexOutOfRange {
        /// The index that was requested.
        requested: usize,
        /// How many devices are actually present.
        available: usize,
    },

    /// The selected physical device exposes no queue family that supports compute.
    #[error("the selected device has no queue family supporting compute")]
    NoComputeQueue,

    /// No memory type matching the required properties was found.
    #[error("no host-visible memory type is available for a {size} byte allocation")]
    NoSuitableMemoryType {
        /// The allocation size that could not be satisfied.
        size: u64,
    },

    /// The requested buffer is so large that its size in bytes does not fit in a `u64`.
    #[error(
        "a buffer of {elements} element(s) of {element_size} byte(s) each \
         is larger than the addressable address space"
    )]
    AllocationTooLarge {
        /// Number of elements the caller asked for.
        elements: usize,
        /// Size of a single element, in bytes.
        element_size: usize,
    },

    /// The application name passed to [`crate::vulkan::ContextBuilder::app_name`] is not a valid
    /// C string.
    #[error("the application name must not contain interior NUL bytes")]
    InvalidAppName,

    /// Vulkan validation layers were requested, but `VK_LAYER_KHRONOS_validation` is not available.
    #[error(
        "Vulkan validation layers were requested, but `VK_LAYER_KHRONOS_validation` is not installed"
    )]
    ValidationLayersUnavailable,

    /// An object name passed to `set_object_name` contained interior NUL bytes.
    #[error("the object name must not contain interior NUL bytes")]
    InvalidObjectName,

    /// A [`crate::vulkan::Template`] directive or placeholder could not be resolved.
    ///
    /// Converted from [`wgsl_tmpl::Error`], which build scripts report directly.
    #[error("shader template error in {unit} at line {line}: {message}")]
    Template {
        /// The include the error occurred in, or `<root>` for the entry point source.
        unit: String,
        /// One-based line number within that unit.
        line: usize,
        /// What went wrong.
        message: String,
    },

    /// Translating the shader source to SPIR-V failed.
    #[error("shader compilation failed: {0}")]
    ShaderCompilation(String),

    /// The shader could be compiled but its resource layout could not be reflected.
    #[error("shader reflection failed: {0}")]
    Reflection(String),

    /// The shader declares no compute entry point, or the requested one does not exist.
    #[error("no compute entry point named {name:?} was found in the shader")]
    EntryPointNotFound {
        /// The entry point that was looked up.
        name: String,
    },

    /// The shader declares several compute entry points and none was selected.
    #[error(
        "the shader declares {} compute entry points ({}); \
         select one with `KernelBuilder::entry_point`",
        .available.len(),
        .available.join(", ")
    )]
    AmbiguousEntryPoint {
        /// The names of all compute entry points found in the shader.
        available: Vec<String>,
    },

    /// A required piece of information was not supplied to [`crate::vulkan::KernelBuilder`].
    #[error("`KernelBuilder::{field}` must be set when building a kernel from raw SPIR-V")]
    MissingKernelInfo {
        /// The name of the builder method that must be called.
        field: &'static str,
    },

    /// The number of bindings passed to a dispatch does not match the kernel's layout.
    #[error("kernel expects {expected} binding(s) but {actual} were provided")]
    BindingCount {
        /// Number of bindings the kernel declares.
        expected: usize,
        /// Number of bindings supplied by the caller.
        actual: usize,
    },

    /// A binding was supplied with the wrong descriptor type.
    #[error("binding {index} must be a {expected:?} but a {actual:?} was provided")]
    BindingTypeMismatch {
        /// Index of the offending binding.
        index: usize,
        /// The type the kernel declares.
        expected: BindingType,
        /// The type of the resource that was supplied.
        actual: BindingType,
    },

    /// The shader uses binding indices that are not a contiguous `0..n` range.
    #[error(
        "bindings in group 0 must form a contiguous range starting at 0, \
         but binding {missing} is unused while higher bindings are declared"
    )]
    NonContiguousBindings {
        /// The first binding slot that is missing.
        missing: u32,
    },

    /// The shader declares more descriptors of one kind than the device can bind.
    #[error(
        "the shader declares {count} {kind:?} binding(s) but the device supports \
         at most {limit} per stage"
    )]
    TooManyBindings {
        /// Which descriptor kind ran out of slots.
        kind: BindingType,
        /// How many the shader declares.
        count: usize,
        /// The per-stage device limit for that kind.
        limit: u32,
    },

    /// The Rust type bound to a slot does not have the layout the shader declares.
    ///
    /// The two types occupy different bytes, so binding them would make the shader
    /// read or write the wrong values. Note that WGSL's alignment rules differ from
    /// C's: `struct { a: f32, b: vec3<f32> }` places `b` at offset 16, whereas the
    /// corresponding `#[repr(C)]` Rust struct places it at offset 4.
    #[error(
        "binding {index} ({binding}) expects {expected} but was given {actual}, \
         whose memory layout differs"
    )]
    LayoutMismatch {
        /// Index of the offending binding.
        index: usize,
        /// The shader's name for the binding, or `<unnamed>`.
        binding: String,
        /// The layout the shader declares.
        expected: String,
        /// The layout of the Rust type that was supplied.
        actual: String,
    },

    /// The push constant type does not match the shader's block field for field.
    ///
    /// Distinct from [`Error::PushConstantSize`], which only compares totals: this is
    /// the mismatch a size check cannot see, where the block is the right length but a
    /// field sits at the wrong offset. See [`Error::LayoutMismatch`] for why the two
    /// disagree.
    #[error(
        "the push constant block does not match the shader: shader has {expected}, host has {actual}"
    )]
    PushConstantLayout {
        /// The block the shader declares.
        expected: String,
        /// The layout of the Rust type that was supplied.
        actual: String,
    },

    /// A buffer is too small for the fixed-size binding it was bound to.
    #[error(
        "binding {index} ({binding}) declares {required} element(s) \
         but the buffer holds {len}"
    )]
    BufferTooSmall {
        /// Index of the offending binding.
        index: usize,
        /// The shader's name for the binding, or `<unnamed>`.
        binding: String,
        /// Number of elements the shader requires.
        required: usize,
        /// Number of elements the buffer holds.
        len: usize,
    },

    /// A name passed to [`crate::vulkan::Kernel::dispatch_named`] is not declared by the shader.
    #[error("the shader has no binding named {name:?} (declared: {})", .available.join(", "))]
    UnknownBinding {
        /// The name that was looked up.
        name: String,
        /// Every binding name the shader declares.
        available: Vec<String>,
    },

    /// [`crate::vulkan::Kernel::dispatch_named`] was called without a value for a binding.
    #[error("no value was supplied for binding {index} ({name:?})")]
    MissingBinding {
        /// Index of the binding that was left unbound.
        index: usize,
        /// The shader's name for it.
        name: String,
    },

    /// The same binding was supplied twice to [`crate::vulkan::Kernel::dispatch_named`].
    #[error("binding {name:?} was supplied more than once")]
    DuplicateBinding {
        /// The name that was repeated.
        name: String,
    },

    /// The shader module carries no name for a binding, so it cannot be bound by name.
    ///
    /// WGSL always preserves names. This only happens with pre-compiled SPIR-V whose
    /// debug information has been stripped; use the positional
    /// [`crate::vulkan::Kernel::dispatch`] for such modules.
    #[error(
        "binding {index} has no name in the shader module, so it cannot be bound by \
         name; use `Kernel::dispatch` instead"
    )]
    UnnamedBinding {
        /// Index of the unnamed binding.
        index: usize,
    },

    /// The shader binds resources outside descriptor set 0.
    #[error("all bindings must live in `@group(0)`, but `@group({group})` was used")]
    UnsupportedBindingGroup {
        /// The unsupported descriptor set index.
        group: u32,
    },

    /// The shader uses a resource class this crate does not support yet.
    #[error("unsupported resource `{name}`: {reason}")]
    UnsupportedResource {
        /// Name of the shader variable.
        name: String,
        /// Why it cannot be bound.
        reason: String,
    },

    /// The push constant block supplied at dispatch time does not match the shader's.
    #[error(
        "push constant size mismatch for kernel '{kernel}': it declares {expected} byte(s) \
         but {actual} byte(s) were provided"
    )]
    PushConstantSize {
        /// Identifier of the kernel whose push constant block was violated.
        kernel: String,
        /// Size declared by the shader, in bytes.
        expected: u32,
        /// Size of the value supplied by the caller, in bytes.
        actual: u32,
    },

    /// The push constant block is larger than the device supports.
    #[error("push constants of {size} bytes exceed the device limit of {limit} bytes")]
    PushConstantLimit {
        /// Requested size in bytes.
        size: u32,
        /// `VkPhysicalDeviceLimits::maxPushConstantsSize`.
        limit: u32,
    },

    /// A slice access on a [`crate::vulkan::Buffer`] fell outside its bounds.
    #[error(
        "buffer access out of bounds: {requested} element(s) at offset {offset}, length is {len}"
    )]
    OutOfBounds {
        /// Offset the caller asked for, in elements.
        offset: usize,
        /// Number of elements the caller asked for.
        requested: usize,
        /// Actual buffer length, in elements.
        len: usize,
    },

    /// The kernel's workgroup size has a zero-sized axis.
    ///
    /// A workgroup with a zero extent would launch no invocations, so the number of
    /// workgroups needed to cover a workload is undefined.
    #[error("the workgroup size {size:?} must be non-zero on every axis")]
    InvalidWorkgroupSize {
        /// The rejected workgroup size.
        size: [u32; 3],
    },

    /// The kernel's workgroup size exceeds what the device supports.
    #[error(
        "workgroup size {size:?} exceeds the device limits \
         (per-axis {max_size:?}, {invocations} total invocations)"
    )]
    WorkgroupSizeLimit {
        /// The requested workgroup size.
        size: [u32; 3],
        /// `VkPhysicalDeviceLimits::maxComputeWorkGroupSize`.
        max_size: [u32; 3],
        /// `VkPhysicalDeviceLimits::maxComputeWorkGroupInvocations`.
        invocations: u32,
    },

    /// The dispatch exceeds `VkPhysicalDeviceLimits::maxComputeWorkGroupCount`.
    #[error(
        "dispatch of {requested} workgroups on the {axis} axis exceeds the device limit of {limit}"
    )]
    WorkgroupCountLimit {
        /// Which axis overflowed (`'x'`, `'y'` or `'z'`).
        axis: char,
        /// Requested workgroup count.
        requested: u32,
        /// The device limit for that axis.
        limit: u32,
    },

    /// The GPU did not signal completion within the configured timeout.
    #[error("GPU execution did not complete within {0:?}")]
    Timeout(Duration),

    /// The internal submission mutex was poisoned by a panic on another thread.
    #[error("the internal submission lock was poisoned by a panic on another thread")]
    Poisoned,

    /// The Vulkan logical device was lost or poisoned by a previous error or timeout.
    #[error("the Vulkan device was lost or poisoned by a previous error")]
    DeviceLost,

    /// A buffer offset does not meet the device's alignment requirement for this descriptor type.
    #[error("buffer offset {offset} is not aligned to the required {alignment} bytes for {kind:?}")]
    MisalignedBufferOffset {
        /// The byte offset that was provided.
        offset: u64,
        /// The required alignment in bytes.
        alignment: u64,
        /// The binding kind (`Storage` or `Uniform`).
        kind: BindingType,
    },

    /// A heap or arena ran out of memory for a requested allocation.
    #[error(
        "heap allocation of {requested} bytes failed; {available} bytes available in heap of {capacity} bytes"
    )]
    HeapExhausted {
        /// The requested allocation size in bytes.
        requested: u64,
        /// The available bytes remaining in the heap.
        available: u64,
        /// The total capacity of the heap in bytes.
        capacity: u64,
    },

    /// An operation requiring host-visible memory was attempted on non-host-visible memory.
    #[error(
        "the requested operation requires host-visible memory, but the heap/buffer is device-local only"
    )]
    NotHostVisible,

    /// A command list operation was attempted in an invalid state.
    #[error("command list error: {0}")]
    CommandListState(String),

    /// A requested feature was not supported by the Vulkan device.
    #[error("one or more requested features are not supported by the device: {0}")]
    UnsupportedFeature(crate::vulkan::context::Feature),

    /// Android `VmPin` budget cap exceeded when attempting `VK_EXT_external_memory_host` import (`L110.D.2`).
    #[error(
        "Android VmPin cap exceeded: requested {requested_bytes} B + current VmPin {current_vm_pin_bytes} B > cap {cap_bytes} B"
    )]
    AndroidVmPinCapExceeded {
        /// Size of the host memory range requested for import, in bytes.
        requested_bytes: u64,
        /// Current pinned virtual memory (`VmPin`) reported by `/proc/self/status`, in bytes.
        current_vm_pin_bytes: u64,
        /// Configured maximum `VmPin` cap (`MAX_ANDROID_VM_PIN_BYTES`), in bytes.
        cap_bytes: u64,
    },

    /// An invalid argument was supplied to a Vulkan helper.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// A requested format or capability is unsupported on the device.
    #[error("unsupported capability: {0}")]
    Unsupported(String),
}

impl From<wgsl_tmpl::Error> for Error {
    /// Flattens a located template error into [`Error::Template`].
    ///
    /// The location is carried in the variant's own fields, so the message is taken
    /// from [`wgsl_tmpl::ErrorKind`] rather than from the full `Display`, which
    /// would repeat `unit:line` inside the text.
    fn from(error: wgsl_tmpl::Error) -> Self {
        Self::Template {
            unit: error.unit().to_owned(),
            line: error.line(),
            message: error.kind().to_string(),
        }
    }
}
