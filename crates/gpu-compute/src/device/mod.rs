//! Device abstraction and hardware classification hints.

#![forbid(unsafe_code)]

use core::{fmt, future::Future, pin::Pin, time::Duration};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

use crate::{
    buffer::{BufferDesc, BufferRef, DeviceBuffer},
    caps::{DeviceCaps, MemoryUsage},
    error::DeviceError,
    kernel::{ComputeKernel, KernelSpec},
    metal::MetalObjectsExport,
    recorder::CommandRecorder,
};

/// Boxed future returned by [`ComputeDevice::read_bytes_async`].
pub type ReadBytesFuture<'a> = Pin<Box<dyn Future<Output = Result<Vec<u8>, DeviceError>> + 'a>>;

static NEXT_READBACK_TICKET_ID: AtomicU64 = AtomicU64::new(1);

/// Total count of compute pipelines created or compiled across all devices (`L142.A.2`).
pub static PIPELINE_COMPILES_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Flag indicating whether engine and pipeline warm-up has completed (`L142.A.2`).
pub static WARMUP_COMPLETE: AtomicBool = AtomicBool::new(false);

/// Returns the total number of compute pipelines created or compiled (`L142.A.2`).
#[must_use]
pub fn pipeline_compiles_total() -> u64 {
    PIPELINE_COMPILES_TOTAL.load(Ordering::SeqCst)
}

/// Resets the total compute pipeline compilation counter to zero (`L142.A.2`).
pub fn reset_pipeline_compiles_total() {
    PIPELINE_COMPILES_TOTAL.store(0, Ordering::SeqCst);
}

/// Marks that engine and pipeline warm-up has completed (`L142.A.2`).
///
/// Any subsequent pipeline compilations in debug builds will log an error-level message.
pub fn mark_warmup_complete() {
    WARMUP_COMPLETE.store(true, Ordering::SeqCst);
}

/// Returns whether warm-up has been marked complete (`L142.A.2`).
#[must_use]
pub fn is_warmup_complete() -> bool {
    WARMUP_COMPLETE.load(Ordering::SeqCst)
}

/// Resets the warm-up complete flag back to false (`L142.A.2`).
pub fn reset_warmup_complete() {
    WARMUP_COMPLETE.store(false, Ordering::SeqCst);
}

/// ID of the most recently compiled kernel (`L142.A.2`).
pub static LAST_COMPILED_KERNEL_ID: Mutex<Option<&'static str>> = Mutex::new(None);

/// Returns the kernel ID of the most recently compiled pipeline, if any (`L142.A.2`).
#[must_use]
pub fn last_compiled_kernel_id() -> Option<&'static str> {
    match LAST_COMPILED_KERNEL_ID.lock() {
        Ok(guard) => *guard,
        Err(poisoned) => *poisoned.into_inner(),
    }
}

/// Records that a compute pipeline compile occurred for the given kernel ID (`L142.A.2`).
pub fn record_pipeline_compile(kernel_id: &crate::kernel::KernelId) {
    PIPELINE_COMPILES_TOTAL.fetch_add(1, Ordering::SeqCst);
    let id_str = kernel_id.as_str();
    match LAST_COMPILED_KERNEL_ID.lock() {
        Ok(mut guard) => *guard = Some(id_str),
        Err(poisoned) => *poisoned.into_inner() = Some(id_str),
    }
    #[cfg(debug_assertions)]
    if is_warmup_complete() {
        tracing::error!(kernel_id = %kernel_id, "Pipeline compiled after warm-up");
    }
}

/// First pause between two polls in the default [`ComputeDevice::wait_read`] (`L89.A.1`).
pub const WAIT_READ_BACKOFF_INITIAL: Duration = Duration::from_micros(50);

/// Longest pause between two polls in the default [`ComputeDevice::wait_read`] (`L89.A.1`).
///
/// The pause doubles from [`WAIT_READ_BACKOFF_INITIAL`] up to this bound, so a readback that
/// completes while the thread is parked is observed at most this much later.
pub const WAIT_READ_BACKOFF_MAX: Duration = Duration::from_millis(1);

/// Factor by which the pause between two polls grows in the default [`ComputeDevice::wait_read`].
const WAIT_READ_BACKOFF_GROWTH: u32 = 2;

/// Maximum number of concurrent worker threads used by [`ComputeDevice::compile_batch`] (`L169.B.3`).
pub const MAX_PARALLEL_COMPILE_THREADS: usize = 4;

/// Opaque ticket representing an in-flight non-blocking GPU buffer readback operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReadbackTicket(pub u64);

impl ReadbackTicket {
    /// Allocates a new globally unique [`ReadbackTicket`].
    #[must_use]
    pub fn next() -> Self {
        Self(NEXT_READBACK_TICKET_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// Returns the numeric ticket identifier.
    #[must_use]
    pub const fn id(self) -> u64 {
        self.0
    }
}

/// Execution backend family for a GPU [`ComputeDevice`].
///
/// Portable multi-platform GPU execution across Metal, DX12, Vulkan, and browser WebGPU is
/// abstracted by [`Self::Wgpu`] (the universal default), while [`Self::Vulkan`] provides direct
/// Vulkan 1.1+ access (including CPU software execution via Lavapipe `lvp_icd`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BackendKind {
    /// Portable WebGPU / `wgpu` compute backend (Metal, DX12, Vulkan/Lavapipe, and browser WebGPU).
    #[default]
    Wgpu,
    /// Vulkan 1.1+ compute backend (`ash`, including Lavapipe software Vulkan).
    Vulkan,
}

impl BackendKind {
    /// Canonical static identifier string for this backend family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wgpu => "wgpu",
            Self::Vulkan => "vulkan",
        }
    }

    /// Returns the corresponding [`wgsl_tmpl::TargetDialect`] for WGSL template lowering.
    #[cfg(feature = "wgsl")]
    #[must_use]
    pub const fn target_dialect(self) -> wgsl_tmpl::TargetDialect {
        match self {
            Self::Wgpu => wgsl_tmpl::TargetDialect::WebGpu,
            Self::Vulkan => wgsl_tmpl::TargetDialect::Vulkan,
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Coarse hardware classification hint for a compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceKindHint {
    /// Dedicated discrete GPU (e.g. `PCIe` AMD/NVIDIA/Intel).
    DiscreteGpu,
    /// Integrated GPU sharing host memory (e.g. Apple Silicon).
    IntegratedGpu,
    /// Virtual GPU, software rasterizer, or emulation.
    VirtualGpu,
    /// Host CPU execution engine or software Vulkan ICD (e.g. Lavapipe `llvmpipe`).
    Cpu,
    /// Unrecognized or foreign execution device.
    Other,
}

/// Allocation priority float (`0.1`) for evictable streaming arenas (`SlotPool` expert pages)
/// passed via `VK_EXT_memory_priority` (`VkMemoryPriorityAllocateInfoEXT`).
pub const MEMORY_PRIORITY_LOW: f32 = 0.1;

/// Allocation priority float (`0.5`) for general-purpose GPU memory allocations.
pub const MEMORY_PRIORITY_NORMAL: f32 = 0.5;

/// Allocation priority float (`1.0`) for hot resident trunk/spine weights, KV/recurrent caches,
/// and active decode scratch buffers.
pub const MEMORY_PRIORITY_HIGH: f32 = 1.0;

/// Number of distinct [`MemoryPriority`] tiers.
pub const MEMORY_PRIORITY_TIER_COUNT: usize = 3;

const MEMORY_PRIORITY_LOW_STR: &str = "low";
const MEMORY_PRIORITY_NORMAL_STR: &str = "normal";
const MEMORY_PRIORITY_HIGH_STR: &str = "high";

const MEMORY_PRIORITY_LOW_TAG: u8 = 0;
const MEMORY_PRIORITY_NORMAL_TAG: u8 = 1;
const MEMORY_PRIORITY_HIGH_TAG: u8 = 2;

/// Strongly-typed GPU memory residency priority hint wired to `VK_EXT_memory_priority`
/// (`VkMemoryPriorityAllocateInfoEXT`) when supported by the active Vulkan device (`L180.D`).
///
/// Under discrete VRAM pressure, drivers page [`Self::Low`] streaming `SlotPool` allocations out
/// to host `GTT` ahead of [`Self::High`] trunk, spine, KV/recurrent state, and decode scratch.
/// Backends and drivers without `VK_EXT_memory_priority` treat this hint as a clean no-op.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum MemoryPriority {
    /// Evictable streaming pages ([`MEMORY_PRIORITY_LOW`] = `0.1`), used for `SlotPool` heaps.
    Low,
    /// Default general-purpose allocation priority ([`MEMORY_PRIORITY_NORMAL`] = `0.5`).
    #[default]
    Normal,
    /// Latency-critical resident state ([`MEMORY_PRIORITY_HIGH`] = `1.0`), used for trunk, spine,
    /// KV/recurrent caches, and active decode scratch.
    High,
}

impl MemoryPriority {
    /// Returns the clamped `[0.0, 1.0]` Vulkan priority scalar for `VkMemoryPriorityAllocateInfoEXT`.
    #[must_use]
    pub const fn as_f32(self) -> f32 {
        match self {
            Self::Low => MEMORY_PRIORITY_LOW,
            Self::Normal => MEMORY_PRIORITY_NORMAL,
            Self::High => MEMORY_PRIORITY_HIGH,
        }
    }

    /// Returns the static identifier string for diagnostics and logging.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => MEMORY_PRIORITY_LOW_STR,
            Self::Normal => MEMORY_PRIORITY_NORMAL_STR,
            Self::High => MEMORY_PRIORITY_HIGH_STR,
        }
    }

    /// Returns the dense `[0, MEMORY_PRIORITY_TIER_COUNT)` index for atomic storage and telemetry.
    #[must_use]
    pub const fn as_index(self) -> usize {
        self.to_tag() as usize
    }

    /// Encodes `self` into a compact `u8` tag for lock-free atomic storage.
    #[must_use]
    pub const fn to_tag(self) -> u8 {
        match self {
            Self::Low => MEMORY_PRIORITY_LOW_TAG,
            Self::Normal => MEMORY_PRIORITY_NORMAL_TAG,
            Self::High => MEMORY_PRIORITY_HIGH_TAG,
        }
    }

    /// Decodes a compact `u8` tag produced by [`Self::to_tag`], defaulting unknown tags to [`Self::Normal`].
    #[must_use]
    pub const fn from_tag(tag: u8) -> Self {
        match tag {
            MEMORY_PRIORITY_LOW_TAG => Self::Low,
            MEMORY_PRIORITY_HIGH_TAG => Self::High,
            _ => Self::Normal,
        }
    }
}

impl fmt::Display for MemoryPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// RAII scope guard that overrides a [`ComputeDevice`]'s default [`MemoryPriority`] for the
/// lifetime of the guard and restores the prior priority on drop (`L180.D`).
#[derive(Debug)]
pub struct MemoryPriorityScope<'a> {
    device: &'a dyn ComputeDevice,
    previous: MemoryPriority,
}

impl<'a> MemoryPriorityScope<'a> {
    /// Enters a scoped default memory priority on `device`, restoring the previous priority on drop.
    #[must_use]
    pub fn new(device: &'a dyn ComputeDevice, priority: MemoryPriority) -> Self {
        let previous = device.default_memory_priority();
        device.set_default_memory_priority(priority);
        Self { device, previous }
    }
}

impl Drop for MemoryPriorityScope<'_> {
    fn drop(&mut self) {
        self.device.set_default_memory_priority(self.previous);
    }
}

/// Reason reported when a backend has no way to enter the lost state on demand.
const ERR_NO_DEVICE_LOSS_SWITCH: &str = "backend cannot be marked lost on demand";

/// Lower bound on chunk size for [`ComputeDevice::alloc_init_chunks`] to avoid tiny staging uploads.
pub(crate) const MIN_ALLOC_INIT_CHUNK_BYTES: usize = 4096;

/// Abstract compute device capable of allocating buffers, compiling kernels, and recording commands.
pub trait ComputeDevice: Send + Sync + fmt::Debug + 'static {
    /// Returns `self` as [`core::any::Any`] for downcasting.
    fn as_any(&self) -> &dyn core::any::Any;

    /// Execution backend family (`Wgpu` or `Vulkan`).
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Wgpu
    }

    /// Whether this compute device backend accepts precompiled SPIR-V binaries.
    ///
    /// Currently only the native Vulkan backend consumes SPIR-V directly;
    /// WebGPU backends require WGSL kernel source.
    fn supports_spirv(&self) -> bool {
        self.backend_kind() == BackendKind::Vulkan
    }

    /// Whether this compute device accepts `KernelSource::Msl` / `KernelSource::Metallib`
    /// directly in [`ComputeDevice::compile`] and command-recorder dispatch.
    ///
    /// MoltenVK (`Vulkan` + `VK_EXT_metal_objects`) compiles and records MSL kernels directly;
    /// `WgpuDevice` exposes Metal HAL interop (`caps().supports_metal_objects`) for zero-copy UMA
    /// and explicit synchronized helpers, while `WgpuDevice::compile` only accepts WGSL.
    fn supports_msl(&self) -> bool {
        self.backend_kind() == BackendKind::Vulkan && self.caps().supports_metal_objects
    }

    /// Human-readable device or backend name.
    fn name(&self) -> &str {
        match self.caps().kind_hint {
            DeviceKindHint::Cpu => "cpu",
            DeviceKindHint::DiscreteGpu => "discrete-gpu",
            DeviceKindHint::IntegratedGpu => "integrated-gpu",
            DeviceKindHint::VirtualGpu => "virtual-gpu",
            DeviceKindHint::Other => "compute-device",
        }
    }

    /// Returns the device capabilities and execution limits.
    fn caps(&self) -> &DeviceCaps;

    /// Returns the detected hardware GPU architecture for this device (`L142.B.1`).
    fn architecture(&self) -> crate::caps::GpuArchitecture {
        self.caps().architecture
    }

    /// Returns the kernel tuning parameters for this device (`L142.B.1`).
    fn kernel_tuning(&self) -> crate::caps::KernelTuning {
        self.caps().kernel_tuning
    }

    /// Returns the PCI / Vulkan vendor ID if known.
    fn vendor_id(&self) -> u32 {
        self.caps().vendor_id
    }

    /// Returns the PCI / Vulkan device ID if known.
    fn device_id(&self) -> u32 {
        self.caps().device_id
    }

    /// Returns the driver version encoded as an integer if known.
    fn driver_version(&self) -> u32 {
        self.caps().driver_version
    }

    /// Returns the WGSL target dialect (`Vulkan` push-constants vs `WebGpu` uniform ring buffer)
    /// used by this backend when expanding [`wgsl_tmpl::Template`] shaders.
    #[cfg(feature = "wgsl")]
    fn target_dialect(&self) -> wgsl_tmpl::TargetDialect {
        self.backend_kind().target_dialect()
    }

    /// Device memory accounting, or `None` on backends that do not track their allocations.
    ///
    /// Absence is a real answer, not a zero: a caller sizing a cache must fall back to a host
    /// measurement rather than believe the device has no memory in use.
    fn memory_usage(&self) -> Option<MemoryUsage> {
        None
    }

    /// Available host-visible `GTT` (non-`DEVICE_LOCAL`) aperture budget in bytes on discrete
    /// GPUs when reported by the driver (`VK_EXT_memory_budget`), or `None` otherwise.
    fn gtt_available_bytes(&self) -> Option<u64> {
        None
    }

    /// Reserves `reserve_bytes` of pure `DEVICE_LOCAL` VRAM (`Heap 0`) for active runtime state
    /// (`KV` caches, recurrent state, and scratch buffers) so bulk cold weight uploads spill into
    /// `GTT` before exhausting on-card VRAM.
    fn set_pure_vram_reserve_bytes(&self, _reserve_bytes: u64) {}

    /// Whether the active device supports hardware memory-residency priority hints
    /// (`VK_EXT_memory_priority` on Vulkan; `false` on backends without priority allocation).
    fn supports_memory_priority(&self) -> bool {
        false
    }

    /// Returns the default [`MemoryPriority`] applied to allocations made via [`Self::alloc`].
    fn default_memory_priority(&self) -> MemoryPriority {
        MemoryPriority::Normal
    }

    /// Updates the default [`MemoryPriority`] applied to subsequent [`Self::alloc`] calls.
    fn set_default_memory_priority(&self, _priority: MemoryPriority) {}

    /// Whether the device has entered an unrecoverable lost state.
    ///
    /// Once true this never becomes false again; the caller must rebuild the device. Backends
    /// that cannot lose their device report `false`.
    fn is_lost(&self) -> bool {
        false
    }

    /// Forces the device into the unrecoverable lost state reported by [`Self::is_lost`].
    ///
    /// This is the injection point device-loss recovery paths are exercised through. Backends
    /// with no loss switch report it; treating the error as success would make a recovery test
    /// pass against a device that never failed.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Unsupported`] if this backend cannot be placed in a lost state.
    fn mark_lost(&self) -> Result<(), DeviceError> {
        Err(DeviceError::Unsupported(format!(
            "{ERR_NO_DEVICE_LOSS_SWITCH}: {}",
            self.name()
        )))
    }

    /// Allocates a new buffer on this device according to the description.
    ///
    /// Initial contents are backend-defined (e.g. WebGPU zero-initializes buffers while raw
    /// Vulkan allocations may retain recycled VRAM bytes). Use [`Self::alloc_init`] or
    /// [`Self::alloc_init_with`] when deterministic initial contents are required.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails or exceeds memory limits.
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError>;

    /// Allocates a new buffer on this device with an explicit [`MemoryPriority`] residency hint (`L180.D`).
    ///
    /// On Vulkan devices with `VK_EXT_memory_priority` enabled, chains `VkMemoryPriorityAllocateInfoEXT`
    /// onto `vkAllocateMemory`; on all other devices and backends, delegates cleanly to [`Self::alloc`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails or exceeds memory limits.
    fn alloc_with_priority(
        &self,
        desc: &BufferDesc,
        _priority: MemoryPriority,
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc(desc)
    }

    /// Allocates a new buffer on this device and initializes its contents from `data`.
    ///
    /// Backends that support mapping buffers at creation (such as `wgpu` on unified memory)
    /// override this to copy `data` directly into the newly created buffer without allocating
    /// an intermediate staging buffer in the queue.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails, or [`DeviceError::OutOfBounds`]
    /// if `data.len()` exceeds `desc.size_bytes`.
    fn alloc_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buffer = self.alloc(desc)?;
        if !data.is_empty() {
            buffer.write_bytes(0, data)?;
        }
        Ok(buffer)
    }

    /// Allocates a new buffer on this device and initializes its contents in-place via `init`.
    ///
    /// Backends that support mapping buffers at creation (such as `wgpu`) or persistently mapped
    /// unified memory (such as Vulkan UMA / Android `dmabuf`) execute `init` directly on the
    /// mapped GPU buffer without allocating any intermediate host heap buffer.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails, or [`DeviceError::Backend`]
    /// if uploading the initialized contents fails.
    fn alloc_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let len = usize::try_from(desc.size_bytes).map_err(|e| DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: e.to_string(),
        })?;
        if len == 0 {
            init(&mut []);
            return self.alloc(desc);
        }
        let mut tmp = vec![0u8; len];
        init(&mut tmp);
        self.alloc_init(desc, &tmp)
    }

    /// Allocates a buffer matching `desc` and initializes its contents in chunks of up to
    /// `chunk_bytes` via `init_chunk(byte_offset, chunk_slice)` (`L170.B.1`).
    ///
    /// On backends whose `mapped_at_creation` view is write-only (`wgpu`), this avoids allocating
    /// a full-tensor host `Vec<u8>` staging buffer (`500+ MB` for large `lm_head` tensors), bounding
    /// transient host staging to `chunk_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::AllocationFailed`] if allocation fails, or [`DeviceError::Backend`]
    /// if uploading the initialized contents fails.
    fn alloc_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let step = chunk_bytes.max(MIN_ALLOC_INIT_CHUNK_BYTES);
        let mut init_all = |dst: &mut [u8]| {
            if dst.is_empty() {
                init_chunk(0, &mut []);
                return;
            }
            let mut offset = 0usize;
            for chunk_slice in dst.chunks_mut(step) {
                let len = chunk_slice.len();
                init_chunk(offset, chunk_slice);
                offset = offset.saturating_add(len);
            }
        };
        self.alloc_init_with(desc, &mut init_all)
    }

    /// Whether `bytes` (e.g. host `mmap` pages) can be wrapped as a device buffer zero-copy
    /// instead of being copied.
    ///
    /// Backends own every precondition (extension support, unified memory, pinned-memory
    /// budgets such as the Android `VmPin` cap, import alignment), so callers stay
    /// platform-agnostic. The default is `false`: the backend has no host-pointer import.
    fn can_import_host_pages_zero_copy(&self, _bytes: &[u8]) -> bool {
        false
    }

    /// Compiles a compute kernel from the given specification.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::CompilationFailed`] if WGSL compilation or specialization fails.
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError>;

    /// Compiles a batch of compute kernels in parallel across up to [`MAX_PARALLEL_COMPILE_THREADS`]
    /// host threads on non-`wasm32` targets while preserving the exact input order `0..specs.len()` (`L169.B.3`).
    ///
    /// # Errors
    ///
    /// Returns the first [`DeviceError`] encountered if any kernel in `specs` fails to compile.
    fn compile_batch(
        &self,
        specs: &[KernelSpec<'_>],
    ) -> Result<Vec<Arc<dyn ComputeKernel>>, DeviceError> {
        #[cfg(target_arch = "wasm32")]
        {
            specs.iter().map(|spec| self.compile(spec)).collect()
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if specs.len() <= 1 {
                return specs.iter().map(|spec| self.compile(spec)).collect();
            }
            let worker_count = specs.len().min(MAX_PARALLEL_COMPILE_THREADS);
            let chunk_size = specs.len().div_ceil(worker_count);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(worker_count);
                for chunk in specs.chunks(chunk_size) {
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|spec| self.compile(spec))
                            .collect::<Result<Vec<Arc<dyn ComputeKernel>>, DeviceError>>()
                    }));
                }
                let mut compiled = Vec::with_capacity(specs.len());
                for handle in handles {
                    let chunk_res = handle.join().map_err(|_panic| DeviceError::Backend {
                        message: "parallel compile_batch worker thread panicked".to_owned(),
                    })?;
                    compiled.extend(chunk_res?);
                }
                Ok(compiled)
            })
        }
    }

    /// Compiles a compute kernel directly from a [`wgsl_tmpl::Template`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::CompilationFailed`] if template expansion or compilation fails.
    #[cfg(feature = "wgsl")]
    fn compile_template(
        &self,
        id: crate::kernel::KernelId,
        template: &wgsl_tmpl::Template,
    ) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.compile(&KernelSpec::from_template(id, template))
    }

    /// Returns the total number of kernel compilation operations performed by this device (`L83.G.1`).
    fn compile_count(&self) -> usize {
        0
    }

    /// Returns whether this device automatically tracks compute pipeline compilations (`L142.A.2`).
    fn is_pipeline_compilation_tracked(&self) -> bool {
        false
    }

    /// Creates a new command recorder for batching dispatches and copies.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if initialization fails.
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError>;

    /// Creates a command recorder targeting the secondary queue (queue 1 / transfer queue)
    /// for tier-2 async queue overlap, or degrades gracefully to the primary command recorder
    /// on single-queue backends without branching.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if initialization fails.
    fn transfer_recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.recorder()
    }

    /// Returns the number of distinct queues available on this compute device (1 for single-queue, 2 for dual-queue).
    fn queue_count(&self) -> usize {
        1
    }

    /// Enqueues a non-blocking readback of `len` bytes starting at `offset` from `buffer`.
    ///
    /// Returns a [`ReadbackTicket`] that [`ComputeDevice::poll_read`] later exchanges for the
    /// bytes. The readback must observe the data as of the work already submitted to the device,
    /// which is why this has no default implementation (`L67.2.1`): a backend inheriting a
    /// synchronous `read_bytes` would block the calling thread natively and fail on `wasm32`,
    /// where no thread may block. Backends whose buffers are ordinary host memory answer with
    /// [`crate::readback::HostReadbackQueue`]; backends with a device timeline stage a copy and
    /// report completion through [`ComputeDevice::poll_read`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::OutOfBounds`] if `offset + len` exceeds `buffer.size_bytes`,
    /// or [`DeviceError::Backend`] if scheduling the readback fails.
    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError>;

    /// Polls an in-flight readback identified by `ticket` without blocking the thread or event loop.
    ///
    /// Returns `Ok(Some(bytes))` once the readback has completed, or `Ok(None)` if the transfer is
    /// still in flight. A ticket is consumed by the poll that returns its bytes.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if `ticket` is invalid or the readback failed.
    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError>;

    /// Polls an in-flight readback identified by `ticket` and registers `waker` to be notified
    /// directly when the underlying device readback callback (`map_async`) completes.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if `ticket` is invalid or the readback failed.
    fn poll_read_with_waker(
        &self,
        ticket: ReadbackTicket,
        _waker: &core::task::Waker,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        self.poll_read(ticket)
    }

    /// Blocks the calling thread until the readback identified by `ticket` completes and returns
    /// its bytes (`L89.A.1`).
    ///
    /// This is the synchronous counterpart of [`ComputeDevice::poll_read`] for a caller with
    /// nothing to do until the bytes arrive, such as the native decode loop waiting on a router
    /// top-k. The contract is that the waiting thread burns no CPU while the device works: a
    /// backend with a blocking completion primitive (`vkWaitForFences`, `wgpu::PollType::Wait`)
    /// overrides this to park in it. The default polls, and between two polls parks the thread
    /// with [`std::thread::park_timeout`] for a pause that doubles from
    /// [`WAIT_READ_BACKOFF_INITIAL`] up to [`WAIT_READ_BACKOFF_MAX`]; it never spins and never
    /// yields.
    ///
    /// A default exists because [`ComputeDevice`] has many implementations — the GPU backends,
    /// the host `CpuDevice`, and a long tail of test mocks — and for the host-memory ones
    /// [`ComputeDevice::poll_read`] answers on the first call, so the loop returns before it ever
    /// parks. On `wasm32` no thread may block; browser callers use
    /// [`ComputeDevice::read_bytes_async`] instead and never reach this method.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError::Backend`] if `ticket` is invalid or the readback failed.
    fn wait_read(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
        let mut pause = WAIT_READ_BACKOFF_INITIAL;
        loop {
            if let Some(bytes) = self.poll_read(ticket)? {
                return Ok(bytes);
            }
            std::thread::park_timeout(pause);
            pause = pause
                .saturating_mul(WAIT_READ_BACKOFF_GROWTH)
                .min(WAIT_READ_BACKOFF_MAX);
        }
    }

    /// Read `src` bytes asynchronously back to the host.
    ///
    /// On `WgpuDevice` (`wasm32` and native), maps a `MAP_READ` staging buffer via `mapAsync`.
    /// On synchronous devices (`VulkanContext`, `CpuDevice`), delegates to `src.buffer.read_bytes`.
    fn read_bytes_async<'a>(&'a self, src: BufferRef<'a>) -> ReadBytesFuture<'a> {
        Box::pin(async move {
            let len = usize::try_from(src.len_bytes).map_err(|err| DeviceError::Backend {
                message: format!("read_bytes_async size overflow: {err}"),
            })?;
            let mut out = vec![0u8; len];
            src.buffer.read_bytes(src.offset_bytes, &mut out)?;
            Ok(out)
        })
    }

    /// Exports native Apple Metal objects (`MTLDevice`, `MTLCommandQueue`, `MTLSharedEvent`)
    /// via `VK_EXT_metal_objects` if supported by the backend.
    fn export_metal_objects(&self) -> Option<MetalObjectsExport> {
        None
    }

    /// Exports the native `MTLBuffer` handle backing `buffer` via `VK_EXT_metal_objects`
    /// if supported by the backend.
    fn export_metal_buffer(
        &self,
        _buffer: &dyn DeviceBuffer,
    ) -> Option<crate::metal::MtlBufferHandle> {
        None
    }

    /// Flushes any persistent pipeline caches to disk (`L153.D.2`).
    ///
    /// # Errors
    /// Returns [`DeviceError::Backend`] if writing the pipeline cache fails.
    fn sync_pipeline_cache(&self) -> Result<(), DeviceError> {
        Ok(())
    }

    /// Reclaims ephemeral scratch buffers (shadow buffers and overflow uniform slabs) without
    /// evicting warm bind-group caches during periodic prefill or decode maintenance.
    ///
    /// Unlike [`Self::reclaim_transient_caches`], implementations should retain cached compute
    /// bind groups so steady-state token loops do not recreate hundreds of bind groups every cycle.
    fn reclaim_ephemeral_buffers(&self) {}

    /// Reclaims transient device caches (bind groups, shadow buffers, overflow uniform slabs)
    /// and polls the device to release deferred allocations (`L165.E.1`).
    fn reclaim_transient_caches(&self) {}

    /// Resets transient device caches (`UniformBufferRing`, `ShadowBufferCache`, `BindGroupCache`)
    /// and clears non-explicit transient error state across model teardowns (`L165.E.1`).
    fn reset_transient_caches(&self) {
        self.reclaim_transient_caches();
    }
}

/// Transparent [`ComputeDevice`] wrapper that increments [`PIPELINE_COMPILES_TOTAL`]
/// on every new compute pipeline compilation (`L142.A.2`).
#[derive(Debug)]
pub struct PipelineTrackingDevice {
    /// Inner compute device being wrapped.
    pub inner: Arc<dyn ComputeDevice>,
    cache: Mutex<std::collections::HashMap<(crate::kernel::KernelId, u64), Arc<dyn ComputeKernel>>>,
}

impl PipelineTrackingDevice {
    /// Constructs a new [`PipelineTrackingDevice`] wrapping `inner`.
    #[must_use]
    pub fn new(inner: Arc<dyn ComputeDevice>) -> Self {
        Self {
            inner,
            cache: Mutex::new(std::collections::HashMap::new()),
        }
    }
}

impl ComputeDevice for PipelineTrackingDevice {
    fn as_any(&self) -> &dyn core::any::Any {
        self.inner.as_any()
    }
    fn backend_kind(&self) -> BackendKind {
        self.inner.backend_kind()
    }
    fn supports_spirv(&self) -> bool {
        self.inner.supports_spirv()
    }
    fn supports_msl(&self) -> bool {
        self.inner.supports_msl()
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn caps(&self) -> &DeviceCaps {
        self.inner.caps()
    }
    #[cfg(feature = "wgsl")]
    fn target_dialect(&self) -> wgsl_tmpl::TargetDialect {
        self.inner.target_dialect()
    }
    fn memory_usage(&self) -> Option<MemoryUsage> {
        self.inner.memory_usage()
    }
    fn gtt_available_bytes(&self) -> Option<u64> {
        self.inner.gtt_available_bytes()
    }
    fn set_pure_vram_reserve_bytes(&self, reserve_bytes: u64) {
        self.inner.set_pure_vram_reserve_bytes(reserve_bytes);
    }
    fn supports_memory_priority(&self) -> bool {
        self.inner.supports_memory_priority()
    }
    fn default_memory_priority(&self) -> MemoryPriority {
        self.inner.default_memory_priority()
    }
    fn set_default_memory_priority(&self, priority: MemoryPriority) {
        self.inner.set_default_memory_priority(priority);
    }
    fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }
    fn mark_lost(&self) -> Result<(), DeviceError> {
        self.inner.mark_lost()
    }
    fn is_pipeline_compilation_tracked(&self) -> bool {
        true
    }
    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }
    fn alloc_with_priority(
        &self,
        desc: &BufferDesc,
        priority: MemoryPriority,
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc_with_priority(desc, priority)
    }
    fn alloc_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc_init(desc, data)
    }
    fn alloc_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc_init_with(desc, init)
    }
    fn alloc_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc_init_chunks(desc, chunk_bytes, init_chunk)
    }
    fn can_import_host_pages_zero_copy(&self, bytes: &[u8]) -> bool {
        self.inner.can_import_host_pages_zero_copy(bytes)
    }
    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        let key = (spec.id, spec.key().get());
        {
            let guard = match self.cache.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(cached) = guard.get(&key) {
                return Ok(Arc::clone(cached));
            }
        }
        let kernel = self.inner.compile(spec)?;
        record_pipeline_compile(&spec.id);
        let mut guard = match self.cache.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(key, Arc::clone(&kernel));
        drop(guard);
        Ok(kernel)
    }
    #[cfg(feature = "wgsl")]
    fn compile_template(
        &self,
        id: crate::kernel::KernelId,
        template: &wgsl_tmpl::Template,
    ) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.compile(&KernelSpec::from_template(id, template))
    }
    fn compile_count(&self) -> usize {
        self.inner.compile_count()
    }
    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.recorder()
    }
    fn transfer_recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.inner.transfer_recorder()
    }
    fn queue_count(&self) -> usize {
        self.inner.queue_count()
    }
    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }
    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }
    fn poll_read_with_waker(
        &self,
        ticket: ReadbackTicket,
        waker: &core::task::Waker,
    ) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read_with_waker(ticket, waker)
    }
    fn wait_read(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
        self.inner.wait_read(ticket)
    }
    fn read_bytes_async<'a>(&'a self, src: BufferRef<'a>) -> ReadBytesFuture<'a> {
        self.inner.read_bytes_async(src)
    }
    fn export_metal_objects(&self) -> Option<MetalObjectsExport> {
        self.inner.export_metal_objects()
    }
    fn export_metal_buffer(
        &self,
        buffer: &dyn DeviceBuffer,
    ) -> Option<crate::metal::MtlBufferHandle> {
        self.inner.export_metal_buffer(buffer)
    }
    fn sync_pipeline_cache(&self) -> Result<(), DeviceError> {
        self.inner.sync_pipeline_cache()
    }
    fn reclaim_ephemeral_buffers(&self) {
        self.inner.reclaim_ephemeral_buffers();
    }
    fn reclaim_transient_caches(&self) {
        self.inner.reclaim_transient_caches();
    }
    fn reset_transient_caches(&self) {
        self.inner.reset_transient_caches();
    }
}

#[cfg(test)]
mod tests;
