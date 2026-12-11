//! Compute kernel abstraction, identifiers, and compilation specifications.

#![forbid(unsafe_code)]

use core::fmt;

use crate::dispatch::Dispatch;

/// A stable, statically-named identifier for a compute kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KernelId(pub &'static str);

impl KernelId {
    /// Creates a new static kernel identifier.
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    /// Returns the string slice identifying the kernel.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Display for KernelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

/// Default entry point function name for WGSL compute shaders.
pub const DEFAULT_ENTRY_POINT: &str = "main";

use crate::layout::BindingType;

/// Source representation for compiling a compute kernel across backends and providers.
#[derive(Debug, Clone)]
pub enum KernelSource<'a> {
    /// WGSL shader source (with optional `wgsl-tmpl` template specializations).
    Wgsl {
        /// Raw or templated WGSL shader source code.
        source: &'a str,
        /// Optional template definitions to expand before compilation.
        template: Option<&'a wgsl_tmpl::Template>,
    },
    /// Pre-compiled SPIR-V binary words (`&[u32]`), e.g. for `VK_KHR_cooperative_matrix`,
    /// `glslc`, `slangc`, or offline compilation.
    Spirv {
        /// 32-bit SPIR-V words.
        words: &'a [u32],
        /// Descriptor binding kinds in binding index order (`0..N`).
        bindings: &'a [BindingType],
        /// Workgroup dimensions `[x, y, z]`.
        workgroup_size: [u32; 3],
        /// Push constant block size in bytes (`0` if none).
        push_constant_size: u32,
    },
    /// Metal Shading Language (`.metal`) source for Apple Metal / `VK_EXT_metal_objects`.
    Msl {
        /// Raw or templated MSL shader source string.
        source: &'a str,
        /// Optional `wgsl-tmpl` template definitions to expand (`TargetDialect::Msl`) before compilation.
        template: Option<&'a wgsl_tmpl::Template>,
        /// Descriptor binding kinds in buffer index order.
        bindings: &'a [BindingType],
        /// Threadgroup dimensions `[x, y, z]`.
        workgroup_size: [u32; 3],
        /// Inline constant buffer size in bytes (`0` if none).
        push_constant_size: u32,
    },
    /// Pre-compiled Apple Metal binary library (`.metallib` `MTLB` payload) for zero-JIT
    /// cold startup on macOS and iOS (`L188.I`).
    Metallib {
        /// Raw `.metallib` binary bytes (must start with `b"MTLB"`).
        bytes: &'a [u8],
        /// Descriptor binding kinds in buffer index order.
        bindings: &'a [BindingType],
        /// Threadgroup dimensions `[x, y, z]`.
        workgroup_size: [u32; 3],
        /// Inline constant buffer size in bytes (`0` if none).
        push_constant_size: u32,
    },
}

impl KernelSource<'_> {
    /// Returns a human-readable format name for diagnostics.
    #[must_use]
    pub const fn format_name(&self) -> &'static str {
        match self {
            Self::Wgsl { .. } => "WGSL",
            Self::Spirv { .. } => "SPIR-V",
            Self::Msl { .. } => "MSL",
            Self::Metallib { .. } => "Metallib",
        }
    }
}

/// Specification for compiling a compute kernel.
#[derive(Debug, Clone)]
pub struct KernelSpec<'a> {
    /// Unique identifier for the kernel.
    pub id: KernelId,
    /// Kernel source representation (`Wgsl`, `Spirv`, or `Msl`).
    pub source: KernelSource<'a>,
    /// Entry point function name in the shader/module.
    pub entry_point: &'a str,
}

impl<'a> KernelSpec<'a> {
    /// Creates a new WGSL kernel specification with the default entry point.
    #[must_use]
    pub const fn new(id: KernelId, wgsl_source: &'a str) -> Self {
        Self {
            id,
            source: KernelSource::Wgsl {
                source: wgsl_source,
                template: None,
            },
            entry_point: DEFAULT_ENTRY_POINT,
        }
    }

    /// Creates a new WGSL kernel specification backed by a [`wgsl_tmpl::Template`].
    #[must_use]
    pub fn from_template(id: KernelId, template: &'a wgsl_tmpl::Template) -> Self {
        Self {
            id,
            source: KernelSource::Wgsl {
                source: template.source(),
                template: Some(template),
            },
            entry_point: DEFAULT_ENTRY_POINT,
        }
    }

    /// Creates a new kernel specification from an explicit [`KernelSource`].
    #[must_use]
    pub const fn from_source(id: KernelId, source: KernelSource<'a>) -> Self {
        Self {
            id,
            source,
            entry_point: DEFAULT_ENTRY_POINT,
        }
    }

    /// Creates a new SPIR-V kernel specification.
    #[must_use]
    pub const fn from_spirv(
        id: KernelId,
        words: &'a [u32],
        bindings: &'a [BindingType],
        workgroup_size: [u32; 3],
    ) -> Self {
        Self {
            id,
            source: KernelSource::Spirv {
                words,
                bindings,
                workgroup_size,
                push_constant_size: 0,
            },
            entry_point: DEFAULT_ENTRY_POINT,
        }
    }

    /// Creates a new Metal Shading Language (MSL) kernel specification.
    #[must_use]
    pub const fn from_msl(
        id: KernelId,
        source: &'a str,
        bindings: &'a [BindingType],
        workgroup_size: [u32; 3],
    ) -> Self {
        Self {
            id,
            source: KernelSource::Msl {
                source,
                template: None,
                bindings,
                workgroup_size,
                push_constant_size: 0,
            },
            entry_point: DEFAULT_ENTRY_POINT,
        }
    }

    /// Creates a new precompiled Apple `.metallib` kernel specification (`L188.I`).
    #[must_use]
    pub const fn from_metallib(
        id: KernelId,
        bytes: &'a [u8],
        bindings: &'a [BindingType],
        workgroup_size: [u32; 3],
    ) -> Self {
        Self {
            id,
            source: KernelSource::Metallib {
                bytes,
                bindings,
                workgroup_size,
                push_constant_size: 0,
            },
            entry_point: DEFAULT_ENTRY_POINT,
        }
    }

    /// Sets a custom entry point function name.
    #[must_use]
    pub const fn with_entry_point(mut self, entry_point: &'a str) -> Self {
        self.entry_point = entry_point;
        self
    }

    /// Attaches [`wgsl_tmpl::Template`] definitions for WGSL (`TargetDialect::Vulkan`/`WebGpu`)
    /// or MSL (`TargetDialect::Msl`) shader expansion.
    #[must_use]
    pub fn with_template(mut self, template: &'a wgsl_tmpl::Template) -> Self {
        match self.source {
            KernelSource::Wgsl { .. } => {
                self.source = KernelSource::Wgsl {
                    source: template.source(),
                    template: Some(template),
                };
            }
            KernelSource::Msl {
                source,
                bindings,
                workgroup_size,
                push_constant_size,
                ..
            } => {
                self.source = KernelSource::Msl {
                    source,
                    template: Some(template),
                    bindings,
                    workgroup_size,
                    push_constant_size,
                };
            }
            KernelSource::Spirv { .. } | KernelSource::Metallib { .. } => {}
        }
        self
    }

    /// Sets the push constant block size in bytes for SPIR-V, MSL, or Metallib kernels.
    #[must_use]
    pub const fn with_push_constant_size(mut self, push_constant_size: u32) -> Self {
        match self.source {
            KernelSource::Spirv {
                words,
                bindings,
                workgroup_size,
                ..
            } => {
                self.source = KernelSource::Spirv {
                    words,
                    bindings,
                    workgroup_size,
                    push_constant_size,
                };
            }
            KernelSource::Msl {
                source,
                template,
                bindings,
                workgroup_size,
                ..
            } => {
                self.source = KernelSource::Msl {
                    source,
                    template,
                    bindings,
                    workgroup_size,
                    push_constant_size,
                };
            }
            KernelSource::Metallib {
                bytes,
                bindings,
                workgroup_size,
                ..
            } => {
                self.source = KernelSource::Metallib {
                    bytes,
                    bindings,
                    workgroup_size,
                    push_constant_size,
                };
            }
            KernelSource::Wgsl { .. } => {}
        }
        self
    }
}

/// Process-local identity of a [`KernelSpec`], computed **without** expanding its template.
///
/// Backends key their compiled-kernel caches on this so that a repeated
/// [`ComputeDevice::compile`] of the same spec is a hash-map probe rather than a template
/// expansion plus a hash of the expanded source. Templated sources use
/// [`wgsl_tmpl::Template::key`] (which hashes `'static` text by address), and every other
/// source is hashed by content.
///
/// Equal keys imply the specs compile to the same kernel (up to a 64-bit hash collision);
/// different keys may still compile to the same kernel, which costs a cache miss, never a
/// wrong result. Keys are only meaningful within one process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct KernelSpecKey(u64);

impl KernelSpecKey {
    /// The raw 64-bit identity, for callers that fold it into a larger key.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Hashes a source string that may be the template's own source by identity, else by content.
fn hash_templated_source(
    source: &str,
    template: &wgsl_tmpl::Template,
    state: &mut impl core::hash::Hasher,
) {
    use core::hash::Hash as _;
    template.key().hash(state);
    let own = template.source();
    if core::ptr::eq(source.as_ptr(), own.as_ptr()) && source.len() == own.len() {
        0u8.hash(state);
    } else {
        1u8.hash(state);
        source.hash(state);
    }
}

impl KernelSpec<'_> {
    /// Returns this spec's [`KernelSpecKey`] without expanding any attached template.
    ///
    /// ```rust
    /// use gpu_compute::{KernelId, KernelSpec};
    ///
    /// const ID: KernelId = KernelId::new("doc_kernel");
    /// let a = KernelSpec::new(ID, "fn main() {}");
    /// let b = KernelSpec::new(ID, "fn main() {}");
    /// let c = KernelSpec::new(ID, "fn main() {}").with_entry_point("other");
    /// assert_eq!(a.key(), b.key());
    /// assert_ne!(a.key(), c.key());
    /// ```
    #[must_use]
    pub fn key(&self) -> KernelSpecKey {
        use core::hash::{Hash as _, Hasher as _};
        let mut state = std::hash::DefaultHasher::new();
        self.id.as_str().hash(&mut state);
        self.entry_point.hash(&mut state);
        match &self.source {
            KernelSource::Wgsl { source, template } => {
                0u8.hash(&mut state);
                match template {
                    Some(tmpl) => hash_templated_source(source, tmpl, &mut state),
                    None => source.hash(&mut state),
                }
            }
            KernelSource::Spirv {
                words,
                bindings,
                workgroup_size,
                push_constant_size,
            } => {
                1u8.hash(&mut state);
                words.hash(&mut state);
                bindings.hash(&mut state);
                workgroup_size.hash(&mut state);
                push_constant_size.hash(&mut state);
            }
            KernelSource::Msl {
                source,
                template,
                bindings,
                workgroup_size,
                push_constant_size,
            } => {
                2u8.hash(&mut state);
                match template {
                    Some(tmpl) => hash_templated_source(source, tmpl, &mut state),
                    None => source.hash(&mut state),
                }
                bindings.hash(&mut state);
                workgroup_size.hash(&mut state);
                push_constant_size.hash(&mut state);
            }
            KernelSource::Metallib {
                bytes,
                bindings,
                workgroup_size,
                push_constant_size,
            } => {
                3u8.hash(&mut state);
                blake3::hash(bytes).as_bytes().hash(&mut state);
                bindings.hash(&mut state);
                workgroup_size.hash(&mut state);
                push_constant_size.hash(&mut state);
            }
        }
        KernelSpecKey(state.finish())
    }
}

/// A compiled, device-ready compute kernel.
pub trait ComputeKernel: Send + Sync + fmt::Debug + 'static {
    /// Returns `self` as [`core::any::Any`] for downcasting.
    fn as_any(&self) -> &dyn core::any::Any;

    /// Stable identifier for this kernel.
    fn id(&self) -> KernelId;

    /// Workgroup invocations on `[x, y, z]` axes.
    fn workgroup_size(&self) -> [u32; 3];

    /// Reflected descriptor bindings declared by this kernel in ascending binding order.
    fn bindings(&self) -> &[crate::reflect::BindingInfo] {
        &[]
    }

    /// Number of descriptor bindings expected by this kernel.
    fn binding_count(&self) -> usize {
        self.bindings().len()
    }

    /// Size of the push constant / inline uniform parameter block in bytes (`0` if none).
    fn push_constant_size(&self) -> u32 {
        0
    }

    /// Calculates the 1D dispatch grid needed to cover `items` elements.
    fn linear(&self, items: u32) -> Dispatch {
        let size_x = self.workgroup_size()[0];
        Dispatch::x(crate::dispatch::workgroups_for(items, size_x))
    }

    /// Calculates the 2D dispatch grid needed to cover `width x height` elements.
    fn grid(&self, width: u32, height: u32) -> Dispatch {
        let wg = self.workgroup_size();
        Dispatch::xy(
            crate::dispatch::workgroups_for(width, wg[0]),
            crate::dispatch::workgroups_for(height, wg[1]),
        )
    }

    /// Calculates the 3D dispatch grid needed to cover `width x height x depth` elements.
    fn grid_3d(&self, width: u32, height: u32, depth: u32) -> Dispatch {
        let wg = self.workgroup_size();
        Dispatch::new(
            crate::dispatch::workgroups_for(width, wg[0]),
            crate::dispatch::workgroups_for(height, wg[1]),
            crate::dispatch::workgroups_for(depth, wg[2]),
        )
    }
}

extern crate alloc;
use alloc::sync::Arc;

impl<T: ?Sized + ComputeKernel> ComputeKernel for Arc<T> {
    fn as_any(&self) -> &dyn core::any::Any {
        (**self).as_any()
    }

    fn id(&self) -> KernelId {
        (**self).id()
    }

    fn workgroup_size(&self) -> [u32; 3] {
        (**self).workgroup_size()
    }

    fn bindings(&self) -> &[crate::reflect::BindingInfo] {
        (**self).bindings()
    }

    fn binding_count(&self) -> usize {
        (**self).binding_count()
    }

    fn push_constant_size(&self) -> u32 {
        (**self).push_constant_size()
    }

    fn linear(&self, items: u32) -> Dispatch {
        (**self).linear(items)
    }

    fn grid(&self, width: u32, height: u32) -> Dispatch {
        (**self).grid(width, height)
    }

    fn grid_3d(&self, width: u32, height: u32, depth: u32) -> Dispatch {
        (**self).grid_3d(width, height, depth)
    }
}

use std::sync::OnceLock;

use crate::{device::ComputeDevice, error::DeviceError};

type LazyCompileFn =
    Box<dyn Fn(&dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>, DeviceError> + Send + Sync>;

enum LazyKernelInit {
    Wgsl {
        source: &'static str,
        #[cfg(feature = "wgsl")]
        template: Option<Box<wgsl_tmpl::Template>>,
        entry_point: &'static str,
    },
    Custom(LazyCompileFn),
}

struct CompiledLazyEntry {
    kernel: Arc<dyn ComputeKernel>,
    /// Opaque identity token of the device that compiled `kernel` (`None` when populated via
    /// [`LazyComputeKernel::get_or_try_init`] without a device reference).
    device_identity: Option<usize>,
}

fn device_identity_token(device: &dyn ComputeDevice) -> usize {
    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    if let Some(ctx) = device.as_any().downcast_ref::<crate::vulkan::Context>() {
        return Arc::as_ptr(&ctx.inner).addr();
    }
    #[cfg(feature = "wgpu")]
    if let Some(wgpu_dev) = device.as_any().downcast_ref::<crate::wgpu::WgpuDevice>() {
        return wgpu_dev.device_identity_token();
    }
    core::ptr::from_ref::<dyn core::any::Any>(device.as_any())
        .cast::<()>()
        .addr()
}

/// Thread-safe lazily compiled compute kernel (`L169.D.1`).
///
/// Defers WGSL/template or custom pipeline compilation until the first [`Self::get_or_compile`]
/// call, serializes concurrent first-access compilation via an internal mutex so two racing
/// threads never compile the same pipeline twice, and caches the compiled
/// [`Arc<dyn ComputeKernel>`] in a [`OnceLock`] for lock-free subsequent dispatches.
///
/// Each instance is bound to the first [`ComputeDevice`] that compiles it; calling
/// [`Self::get_or_compile`] later with a **different** device returns an explicit error instead
/// of handing back a foreign pipeline handle.
pub struct LazyComputeKernel {
    id: KernelId,
    compiled: OnceLock<CompiledLazyEntry>,
    compile_lock: std::sync::Mutex<()>,
    init: LazyKernelInit,
}

impl fmt::Debug for LazyComputeKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazyComputeKernel")
            .field("id", &self.id)
            .field("is_compiled", &self.is_compiled())
            .finish_non_exhaustive()
    }
}

impl LazyComputeKernel {
    /// Creates a new lazily compiled WGSL compute kernel with the default entry point.
    #[must_use]
    pub const fn new(id: KernelId, wgsl_source: &'static str) -> Self {
        Self {
            id,
            compiled: OnceLock::new(),
            compile_lock: std::sync::Mutex::new(()),
            init: LazyKernelInit::Wgsl {
                source: wgsl_source,
                #[cfg(feature = "wgsl")]
                template: None,
                entry_point: DEFAULT_ENTRY_POINT,
            },
        }
    }

    /// Creates a new lazily compiled compute kernel backed by a [`wgsl_tmpl::Template`].
    #[cfg(feature = "wgsl")]
    #[must_use]
    pub fn from_template(id: KernelId, template: wgsl_tmpl::Template) -> Self {
        Self {
            id,
            compiled: OnceLock::new(),
            compile_lock: std::sync::Mutex::new(()),
            init: LazyKernelInit::Wgsl {
                source: "",
                template: Some(Box::new(template)),
                entry_point: DEFAULT_ENTRY_POINT,
            },
        }
    }

    /// Creates a new lazily compiled compute kernel backed by a custom compilation closure.
    #[must_use]
    pub fn from_fn<F>(id: KernelId, builder: F) -> Self
    where
        F: Fn(&dyn ComputeDevice) -> Result<Arc<dyn ComputeKernel>, DeviceError>
            + Send
            + Sync
            + 'static,
    {
        Self {
            id,
            compiled: OnceLock::new(),
            compile_lock: std::sync::Mutex::new(()),
            init: LazyKernelInit::Custom(Box::new(builder)),
        }
    }

    /// Overrides the shader entry point function name for a WGSL or template lazy kernel.
    #[must_use]
    pub const fn with_entry_point(mut self, entry_point: &'static str) -> Self {
        if let LazyKernelInit::Wgsl {
            entry_point: ref mut ep,
            ..
        } = self.init
        {
            *ep = entry_point;
        }
        self
    }

    /// Returns the static identifier for this kernel.
    #[must_use]
    pub const fn id(&self) -> KernelId {
        self.id
    }

    /// Returns `true` if the compute pipeline has already been compiled and cached.
    #[must_use]
    pub fn is_compiled(&self) -> bool {
        self.compiled.get().is_some()
    }

    /// Returns a reference to the compiled kernel if it has already been initialized.
    #[must_use]
    pub fn get(&self) -> Option<&Arc<dyn ComputeKernel>> {
        self.compiled.get().map(|entry| &entry.kernel)
    }

    /// Returns the already-compiled kernel or compiles it on `device` on first access.
    ///
    /// Concurrent callers racing on the first compilation are serialized so the kernel is
    /// compiled at most once. Passing a **different** [`ComputeDevice`] than the one that
    /// initially compiled this kernel returns [`DeviceError::Backend`].
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if kernel compilation fails or if called with a different device
    /// than the one already bound to this [`LazyComputeKernel`].
    pub fn get_or_compile(
        &self,
        device: &dyn ComputeDevice,
    ) -> Result<&Arc<dyn ComputeKernel>, DeviceError> {
        let token = device_identity_token(device);
        if let Some(existing) = self.compiled.get() {
            return self.check_device_match(existing, token);
        }
        let _guard = self
            .compile_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = self.compiled.get() {
            return self.check_device_match(existing, token);
        }
        let kernel = match &self.init {
            LazyKernelInit::Wgsl {
                source,
                #[cfg(feature = "wgsl")]
                template,
                entry_point,
            } => {
                let spec = KernelSpec::new(self.id, source).with_entry_point(entry_point);
                #[cfg(feature = "wgsl")]
                let spec = match template {
                    Some(tmpl) => spec.with_template(tmpl.as_ref()),
                    None => spec,
                };
                device.compile(&spec)?
            }
            LazyKernelInit::Custom(builder) => builder(device)?,
        };
        let entry = CompiledLazyEntry {
            kernel,
            device_identity: Some(token),
        };
        if let Err(_race) = self.compiled.set(entry) {
            tracing::trace!(
                id = %self.id,
                "LazyComputeKernel entry already populated before OnceLock::set"
            );
        }
        let stored = self.compiled.get().ok_or_else(|| DeviceError::Backend {
            message: format!("LazyComputeKernel({}) missing after OnceLock::set", self.id),
        })?;
        self.check_device_match(stored, token)
    }

    fn check_device_match<'a>(
        &self,
        entry: &'a CompiledLazyEntry,
        token: usize,
    ) -> Result<&'a Arc<dyn ComputeKernel>, DeviceError> {
        if let Some(bound_token) = entry.device_identity
            && bound_token != token
        {
            return Err(DeviceError::Backend {
                message: format!(
                    "LazyComputeKernel({}) is already compiled for a different ComputeDevice \
                     (use PerDevice<LazyComputeKernel> for multi-device sharing)",
                    self.id
                ),
            });
        }
        Ok(&entry.kernel)
    }

    /// Returns the already-compiled kernel or initializes it via `init` on first access.
    ///
    /// Concurrent callers racing on the first call are serialized by an internal lock so `init`
    /// runs at most once on success.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceError`] if `init` fails.
    pub fn get_or_try_init<F>(&self, init: F) -> Result<&Arc<dyn ComputeKernel>, DeviceError>
    where
        F: FnOnce() -> Result<Arc<dyn ComputeKernel>, DeviceError>,
    {
        if let Some(existing) = self.compiled.get() {
            return Ok(&existing.kernel);
        }
        let _guard = self
            .compile_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = self.compiled.get() {
            return Ok(&existing.kernel);
        }
        let kernel = init()?;
        let entry = CompiledLazyEntry {
            kernel,
            device_identity: None,
        };
        if let Err(_race) = self.compiled.set(entry) {
            tracing::trace!(
                id = %self.id,
                "LazyComputeKernel entry already populated before OnceLock::set"
            );
        }
        self.compiled
            .get()
            .map(|e| &e.kernel)
            .ok_or_else(|| DeviceError::Backend {
                message: format!("LazyComputeKernel({}) missing after OnceLock::set", self.id),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ID: KernelId = KernelId::new("test_kernel");

    #[test]
    fn kernel_id_as_str_matches() {
        assert_eq!(TEST_ID.as_str(), "test_kernel");
        assert_eq!(format!("{TEST_ID}"), "test_kernel");
    }

    #[test]
    fn kernel_spec_defaults() {
        let spec = KernelSpec::new(TEST_ID, "fn main() {}");
        assert_eq!(spec.entry_point, DEFAULT_ENTRY_POINT);
        assert_eq!(spec.id, TEST_ID);
        assert_eq!(spec.source.format_name(), "WGSL");
        match spec.source {
            KernelSource::Wgsl { source, template } => {
                assert_eq!(source, "fn main() {}");
                assert!(template.is_none());
            }
            _ => panic!("expected WGSL source"),
        }
    }

    #[test]
    fn kernel_spec_multi_language_sources() {
        let spirv_words = [0x0723_0203_u32, 0x0001_0000];
        let bindings = [BindingType::Storage, BindingType::Uniform];
        let spirv_spec = KernelSpec::from_spirv(TEST_ID, &spirv_words, &bindings, [64, 1, 1])
            .with_push_constant_size(16);
        assert_eq!(spirv_spec.source.format_name(), "SPIR-V");
        match spirv_spec.source {
            KernelSource::Spirv {
                words,
                bindings: b,
                workgroup_size,
                push_constant_size,
            } => {
                assert_eq!(words, &spirv_words);
                assert_eq!(b, &bindings);
                assert_eq!(workgroup_size, [64, 1, 1]);
                assert_eq!(push_constant_size, 16);
            }
            _ => panic!("expected SPIR-V source"),
        }

        let msl_spec =
            KernelSpec::from_msl(TEST_ID, "kernel void main0() {}", &bindings, [128, 1, 1])
                .with_entry_point("main0")
                .with_push_constant_size(32);
        assert_eq!(msl_spec.source.format_name(), "MSL");
        assert_eq!(msl_spec.entry_point, "main0");
    }

    #[test]
    fn lazy_compute_kernel_serializes_compile_and_rejects_foreign_device() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct StubKernel;
        impl ComputeKernel for StubKernel {
            fn id(&self) -> KernelId {
                TEST_ID
            }
            fn workgroup_size(&self) -> [u32; 3] {
                [1, 1, 1]
            }
            fn push_constant_size(&self) -> u32 {
                0
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
        }

        #[derive(Debug)]
        struct StubDevice {
            compiles: AtomicUsize,
        }
        impl ComputeDevice for StubDevice {
            fn caps(&self) -> &crate::caps::DeviceCaps {
                static CAPS: OnceLock<crate::caps::DeviceCaps> = OnceLock::new();
                CAPS.get_or_init(crate::caps::stub_test_caps)
            }
            fn alloc(
                &self,
                _desc: &crate::buffer::BufferDesc,
            ) -> crate::Result<Arc<dyn crate::buffer::DeviceBuffer>> {
                Err(DeviceError::Unsupported("stub".to_owned()))
            }
            fn compile(&self, _spec: &KernelSpec<'_>) -> crate::Result<Arc<dyn ComputeKernel>> {
                self.compiles.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(core::time::Duration::from_millis(5));
                Ok(Arc::new(StubKernel))
            }
            fn recorder(&self) -> crate::Result<Box<dyn crate::recorder::CommandRecorder>> {
                Err(DeviceError::Unsupported("stub".to_owned()))
            }
            fn enqueue_read(
                &self,
                _buffer: &dyn crate::buffer::DeviceBuffer,
                _offset: usize,
                _len: usize,
            ) -> crate::Result<crate::device::ReadbackTicket> {
                Err(DeviceError::Unsupported("stub".to_owned()))
            }
            fn poll_read(
                &self,
                _ticket: crate::device::ReadbackTicket,
            ) -> crate::Result<Option<Vec<u8>>> {
                Err(DeviceError::Unsupported("stub".to_owned()))
            }
            fn as_any(&self) -> &dyn core::any::Any {
                self
            }
        }

        let dev_a = Arc::new(StubDevice {
            compiles: AtomicUsize::new(0),
        });
        let dev_b = Arc::new(StubDevice {
            compiles: AtomicUsize::new(0),
        });
        let lazy = Arc::new(LazyComputeKernel::new(TEST_ID, "fn main() {}"));

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let d = Arc::clone(&dev_a);
                let l = Arc::clone(&lazy);
                handles.push(s.spawn(move || {
                    l.get_or_compile(d.as_ref()).expect("compile on dev_a");
                }));
            }
            for h in handles {
                h.join().expect("thread join");
            }
        });
        assert_eq!(
            dev_a.compiles.load(Ordering::SeqCst),
            1,
            "concurrent first compile must execute only once"
        );

        let err = lazy
            .get_or_compile(dev_b.as_ref())
            .expect_err("different device must be rejected");
        assert!(matches!(err, DeviceError::Backend { .. }));
        assert_eq!(dev_b.compiles.load(Ordering::SeqCst), 0);
    }
}
