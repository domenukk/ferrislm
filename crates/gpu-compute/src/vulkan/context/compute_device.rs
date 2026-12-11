//! `ComputeDevice` trait implementation for Vulkan `Context`.

use std::{
    borrow::Cow,
    collections::HashMap,
    hash::{Hash, Hasher},
    sync::{Arc, Mutex, atomic::Ordering},
};

use ash::vk::{self, Handle as _};

use crate::{
    buffer::{BufferDesc, DeviceBuffer},
    caps::DeviceCaps,
    device::{ComputeDevice, MIN_ALLOC_INIT_CHUNK_BYTES, ReadbackTicket, record_pipeline_compile},
    error::DeviceError,
    kernel::{ComputeKernel, KernelId, KernelSource, KernelSpec, KernelSpecKey},
    metal::MetalObjectsExport,
    recorder::CommandRecorder,
    vulkan::{Context, Error},
};

const ERR_SIZE_OVERFLOW: &str = "requested allocation size exceeds host address space";
const ERR_METAL_OBJECTS_NOT_ENABLED: &str =
    "VK_EXT_metal_objects is not enabled on this Vulkan compute device";
#[cfg(not(feature = "wgsl"))]
const FEATURE_NAME_WGSL: &str = "wgsl";

const TAG_SOURCE_WGSL: u8 = 0;
const TAG_SOURCE_SPIRV: u8 = 1;
const TAG_SOURCE_MSL: u8 = 2;
const TAG_SOURCE_METALLIB: u8 = 3;
const WGSL_WORKGROUP_SIZE_ATTR: &str = concat!("@", "workgroup_size(");
const WGSL_CONST_PREFIX: &str = "const ";
const WORKGROUP_AXES: usize = 3;
const DEFAULT_WORKGROUP_AXIS_LEN: u32 = 1;
const UNSPECIFIED_WORKGROUP_SIZE: [u32; WORKGROUP_AXES] = [0, 0, 0];
const DUAL_QUEUE_COUNT: usize = 2;
const SINGLE_QUEUE_COUNT: usize = 1;
const DECIMAL_RADIX: u32 = 10;

/// Two-level memo of compiled [`ComputeKernel`] pipelines.
///
/// `by_spec` is probed first with the cheap [`KernelSpecKey`] (no template expansion), so a
/// repeated compile of the same spec costs one hash-map lookup. `by_key` is the authoritative
/// map keyed on the expanded source; it deduplicates specs that differ in identity but expand
/// to the same shader (for example the same template rebuilt with owned text).
#[derive(Debug, Default)]
pub(crate) struct KernelCacheMap {
    by_key: HashMap<KernelCacheKey, Arc<dyn ComputeKernel>>,
    by_spec: HashMap<KernelSpecKey, Arc<dyn ComputeKernel>>,
}

impl KernelCacheMap {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Number of distinct compiled pipelines.
    pub(crate) fn len(&self) -> usize {
        self.by_key.len()
    }

    pub(crate) fn contains_key(&self, key: &KernelCacheKey) -> bool {
        self.by_key.contains_key(key)
    }

    fn get_by_spec(&self, key: KernelSpecKey) -> Option<Arc<dyn ComputeKernel>> {
        self.by_spec.get(&key).cloned()
    }

    /// Resolves an expanded-source hit and remembers it under `spec_key` too.
    fn get_by_key(
        &mut self,
        spec_key: KernelSpecKey,
        key: &KernelCacheKey,
    ) -> Option<Arc<dyn ComputeKernel>> {
        let hit = self.by_key.get(key).cloned()?;
        self.by_spec.insert(spec_key, Arc::clone(&hit));
        Some(hit)
    }

    /// Inserts `kernel` unless another thread won the race; returns the cached pipeline.
    fn insert(
        &mut self,
        spec_key: KernelSpecKey,
        key: KernelCacheKey,
        kernel: Arc<dyn ComputeKernel>,
    ) -> Arc<dyn ComputeKernel> {
        let cached = Arc::clone(self.by_key.entry(key).or_insert(kernel));
        self.by_spec.insert(spec_key, Arc::clone(&cached));
        cached
    }
}

/// Memoization key for compiled [`ComputeKernel`] pipelines on a Vulkan [`Context`] (`L153.D.1`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KernelCacheKey {
    /// Kernel / template identifier (`KernelSpec::id`).
    pub template_id: KernelId,
    /// Shader entry point function name (`KernelSpec::entry_point`).
    pub entry_point: String,
    /// 64-bit hash of the expanded shader source or SPIR-V binary words and binding layout.
    pub expanded_source_hash: u64,
    /// Specialization constants bound to the pipeline (`(constant_id, raw_bytes)`).
    pub specialization_constants: Vec<(u32, Vec<u8>)>,
    /// Workgroup dimensions `[x, y, z]`.
    pub workgroup_size: [u32; WORKGROUP_AXES],
}

enum PreparedKernelSource<'a> {
    #[cfg(feature = "wgsl")]
    Wgsl(Cow<'a, str>),
    Spirv {
        words: &'a [u32],
        bindings: &'a [crate::layout::BindingType],
        workgroup_size: [u32; WORKGROUP_AXES],
        push_constant_size: u32,
    },
    Msl {
        source: Cow<'a, str>,
        workgroup_size: [u32; WORKGROUP_AXES],
        push_constant_size: u32,
    },
    Metallib {
        bytes: &'a [u8],
        workgroup_size: [u32; WORKGROUP_AXES],
        push_constant_size: u32,
    },
}

impl KernelCacheKey {
    /// Constructs a new [`KernelCacheKey`] from its constituent fields.
    #[must_use]
    pub fn new(
        template_id: KernelId,
        entry_point: impl Into<String>,
        expanded_source_hash: u64,
        specialization_constants: Vec<(u32, Vec<u8>)>,
        workgroup_size: [u32; WORKGROUP_AXES],
    ) -> Self {
        Self {
            template_id,
            entry_point: entry_point.into(),
            expanded_source_hash,
            specialization_constants,
            workgroup_size,
        }
    }

    /// Derives a [`KernelCacheKey`] from a [`KernelSpec`], expanding any attached shader template.
    ///
    /// # Errors
    /// Returns [`DeviceError::CompilationFailed`] if template expansion fails, or
    /// [`DeviceError::UnsupportedFeature`] if WGSL support is disabled.
    pub fn from_spec(spec: &KernelSpec<'_>) -> Result<Self, DeviceError> {
        let (key, _prepared) = prepare_spec_and_key(spec)?;
        Ok(key)
    }

    /// Attaches specialization constant `(id, bytes)` pairs to this cache key.
    #[must_use]
    pub fn with_specialization_constants(
        mut self,
        specialization_constants: Vec<(u32, Vec<u8>)>,
    ) -> Self {
        self.specialization_constants = specialization_constants;
        self
    }

    /// Overrides the `[x, y, z]` workgroup size recorded in this cache key.
    #[must_use]
    pub const fn with_workgroup_size(mut self, workgroup_size: [u32; WORKGROUP_AXES]) -> Self {
        self.workgroup_size = workgroup_size;
        self
    }
}

fn hash_wgsl_source(expanded_source: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    TAG_SOURCE_WGSL.hash(&mut hasher);
    expanded_source.hash(&mut hasher);
    hasher.finish()
}

fn hash_spirv_source(
    words: &[u32],
    bindings: &[crate::layout::BindingType],
    push_constant_size: u32,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    TAG_SOURCE_SPIRV.hash(&mut hasher);
    words.hash(&mut hasher);
    bindings.hash(&mut hasher);
    push_constant_size.hash(&mut hasher);
    hasher.finish()
}

fn hash_msl_source(
    expanded_source: &str,
    bindings: &[crate::layout::BindingType],
    push_constant_size: u32,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    TAG_SOURCE_MSL.hash(&mut hasher);
    expanded_source.hash(&mut hasher);
    bindings.hash(&mut hasher);
    push_constant_size.hash(&mut hasher);
    hasher.finish()
}

fn hash_metallib_source(
    bytes: &[u8],
    bindings: &[crate::layout::BindingType],
    push_constant_size: u32,
) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    TAG_SOURCE_METALLIB.hash(&mut hasher);
    blake3::hash(bytes).as_bytes().hash(&mut hasher);
    bindings.hash(&mut hasher);
    push_constant_size.hash(&mut hasher);
    hasher.finish()
}

fn parse_wgsl_u32_literal(raw: &str) -> Option<u32> {
    let trimmed = raw.trim().trim_end_matches(['u', 'i']);
    if trimmed.is_empty() {
        return None;
    }
    let mut acc = 0_u32;
    for ch in trimmed.chars() {
        let digit = ch.to_digit(DECIMAL_RADIX)?;
        acc = acc.checked_mul(DECIMAL_RADIX)?.checked_add(digit)?;
    }
    Some(acc)
}

fn resolve_wgsl_u32_token(expanded_src: &str, token: &str) -> Option<u32> {
    let ident = token.trim();
    if let Some(literal) = parse_wgsl_u32_literal(ident) {
        return Some(literal);
    }
    for line in expanded_src.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix(WGSL_CONST_PREFIX) else {
            continue;
        };
        let Some((lhs, rhs)) = rest.split_once('=') else {
            continue;
        };
        let name = match lhs.split_once(':') {
            Some((n, _ty)) => n.trim(),
            None => lhs.trim(),
        };
        if name == ident {
            let value_str = rhs.trim().trim_end_matches(';').trim();
            if let Some(resolved) = parse_wgsl_u32_literal(value_str) {
                return Some(resolved);
            }
        }
    }
    None
}

#[must_use]
fn extract_wgsl_workgroup_size(expanded_src: &str) -> [u32; WORKGROUP_AXES] {
    let Some((_before, after_attr)) = expanded_src.split_once(WGSL_WORKGROUP_SIZE_ATTR) else {
        return UNSPECIFIED_WORKGROUP_SIZE;
    };
    let Some((inside_parens, _rest)) = after_attr.split_once(')') else {
        return UNSPECIFIED_WORKGROUP_SIZE;
    };
    let mut size = [
        DEFAULT_WORKGROUP_AXIS_LEN,
        DEFAULT_WORKGROUP_AXIS_LEN,
        DEFAULT_WORKGROUP_AXIS_LEN,
    ];
    let mut parsed_any = false;
    for (axis, part) in inside_parens.split(',').take(WORKGROUP_AXES).enumerate() {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some(val) = resolve_wgsl_u32_token(expanded_src, trimmed) else {
            return UNSPECIFIED_WORKGROUP_SIZE;
        };
        if let Some(slot) = size.get_mut(axis) {
            *slot = val;
            parsed_any = true;
        }
    }
    if parsed_any {
        size
    } else {
        UNSPECIFIED_WORKGROUP_SIZE
    }
}

fn prepare_spec_and_key<'a>(
    spec: &'a KernelSpec<'a>,
) -> Result<(KernelCacheKey, PreparedKernelSource<'a>), DeviceError> {
    match &spec.source {
        #[cfg(feature = "wgsl")]
        KernelSource::Wgsl { source, template } => {
            let expanded_src: Cow<'a, str> = match template {
                Some(tmpl) => {
                    tmpl.expand_for(wgsl_tmpl::TargetDialect::Vulkan)
                        .map_err(|e| DeviceError::CompilationFailed {
                            id: spec.id,
                            reason: e.to_string(),
                        })?
                        .source
                }
                None => Cow::Borrowed(*source),
            };
            let expanded_source_hash = hash_wgsl_source(&expanded_src);
            let workgroup_size = extract_wgsl_workgroup_size(&expanded_src);
            let key = KernelCacheKey::new(
                spec.id,
                spec.entry_point,
                expanded_source_hash,
                Vec::new(),
                workgroup_size,
            );
            Ok((key, PreparedKernelSource::Wgsl(expanded_src)))
        }
        #[cfg(not(feature = "wgsl"))]
        KernelSource::Wgsl { .. } => Err(DeviceError::UnsupportedFeature {
            feature: FEATURE_NAME_WGSL,
        }),
        KernelSource::Spirv {
            words,
            bindings,
            workgroup_size,
            push_constant_size,
        } => {
            let expanded_source_hash = hash_spirv_source(words, bindings, *push_constant_size);
            let key = KernelCacheKey::new(
                spec.id,
                spec.entry_point,
                expanded_source_hash,
                Vec::new(),
                *workgroup_size,
            );
            Ok((
                key,
                PreparedKernelSource::Spirv {
                    words,
                    bindings,
                    workgroup_size: *workgroup_size,
                    push_constant_size: *push_constant_size,
                },
            ))
        }
        KernelSource::Msl {
            source,
            template,
            bindings,
            workgroup_size,
            push_constant_size,
        } => {
            let msl_src: Cow<'a, str> = match template {
                Some(t) => {
                    t.expand_for(wgsl_tmpl::TargetDialect::Msl)
                        .map_err(|e| DeviceError::CompilationFailed {
                            id: spec.id,
                            reason: e.to_string(),
                        })?
                        .source
                }
                None => Cow::Borrowed(*source),
            };
            let expanded_source_hash = hash_msl_source(&msl_src, bindings, *push_constant_size);
            let key = KernelCacheKey::new(
                spec.id,
                spec.entry_point,
                expanded_source_hash,
                Vec::new(),
                *workgroup_size,
            );
            Ok((
                key,
                PreparedKernelSource::Msl {
                    source: msl_src,
                    workgroup_size: *workgroup_size,
                    push_constant_size: *push_constant_size,
                },
            ))
        }
        KernelSource::Metallib {
            bytes,
            bindings,
            workgroup_size,
            push_constant_size,
        } => {
            let expanded_source_hash = hash_metallib_source(bytes, bindings, *push_constant_size);
            let key = KernelCacheKey::new(
                spec.id,
                spec.entry_point,
                expanded_source_hash,
                Vec::new(),
                *workgroup_size,
            );
            Ok((
                key,
                PreparedKernelSource::Metallib {
                    bytes,
                    workgroup_size: *workgroup_size,
                    push_constant_size: *push_constant_size,
                },
            ))
        }
    }
}

fn lock_kernel_cache(cache: &Mutex<KernelCacheMap>) -> std::sync::MutexGuard<'_, KernelCacheMap> {
    match cache.lock() {
        Ok(guard) => guard,
        Err(poisoned) => {
            tracing::warn!("vulkan kernel_cache mutex poisoned; recovering inner map: {poisoned}");
            poisoned.into_inner()
        }
    }
}

impl Context {
    /// Returns the total number of Vulkan compute pipelines compiled on this device (`L153.D.1`).
    ///
    /// Increments only when an actual Vulkan pipeline is compiled (cache miss), never when a
    /// memoized [`ComputeKernel`] is returned from the [`KernelCacheKey`] cache.
    #[must_use]
    pub fn pipeline_compile_count(&self) -> usize {
        self.inner.compile_counter.load(Ordering::Relaxed)
    }

    /// Returns the number of [`ComputeDevice::compile`] invocations that missed the memoization
    /// cache and compiled a new Vulkan pipeline (`L153.D.1`).
    #[must_use]
    pub fn kernel_cache_misses(&self) -> usize {
        self.inner.kernel_cache_misses.load(Ordering::Relaxed)
    }

    /// Returns the number of [`ComputeDevice::compile`] invocations satisfied directly from the
    /// [`KernelCacheKey`] memoization cache without compiling a Vulkan pipeline (`L153.D.1`).
    #[must_use]
    pub fn kernel_cache_hits(&self) -> usize {
        self.inner.kernel_cache_hits.load(Ordering::Relaxed)
    }

    /// Returns the number of distinct [`KernelCacheKey`] entries currently memoized on this device (`L153.D.1`).
    #[must_use]
    pub fn kernel_cache_len(&self) -> usize {
        lock_kernel_cache(&self.kernel_cache).len()
    }

    /// Returns `true` if `key` is currently present in this context's kernel memoization cache (`L153.D.1`).
    #[must_use]
    pub fn contains_cached_kernel(&self, key: &KernelCacheKey) -> bool {
        lock_kernel_cache(&self.kernel_cache).contains_key(key)
    }
}

impl crate::typed::BufferAllocator for Context {
    fn alloc_buffer(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc(self, desc)
    }

    fn alloc_buffer_init(
        &self,
        desc: &BufferDesc,
        data: &[u8],
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc_init(self, desc, data)
    }

    fn alloc_buffer_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc_init_with(self, desc, init)
    }

    fn alloc_buffer_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        ComputeDevice::alloc_init_chunks(self, desc, chunk_bytes, init_chunk)
    }
}

impl ComputeDevice for Context {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn backend_kind(&self) -> crate::device::BackendKind {
        crate::device::BackendKind::Vulkan
    }

    fn name(&self) -> &str {
        &self.inner.info.name
    }

    fn caps(&self) -> &DeviceCaps {
        &self.inner.info.caps
    }

    fn is_lost(&self) -> bool {
        Self::is_lost(self)
    }

    fn mark_lost(&self) -> Result<(), DeviceError> {
        Self::mark_lost(self);
        Ok(())
    }

    fn is_pipeline_compilation_tracked(&self) -> bool {
        true
    }

    fn memory_usage(&self) -> Option<crate::MemoryUsage> {
        Some(crate::MemoryUsage {
            allocated_bytes: self.device_memory_bytes(),
            peak_allocated_bytes: self.peak_device_memory_bytes(),
            available_bytes: self
                .memory_budget()
                .map(|report| report.available_device_memory),
        })
    }

    fn gtt_available_bytes(&self) -> Option<u64> {
        let report = self.memory_budget()?;
        let gtt_avail = report
            .heaps
            .iter()
            .filter(|h| !h.is_device_local)
            .fold(0u64, |acc, h| acc.saturating_add(h.available()));
        (gtt_avail > 0).then_some(gtt_avail)
    }

    fn set_pure_vram_reserve_bytes(&self, reserve_bytes: u64) {
        self.inner
            .pure_vram_reserve_bytes
            .store(reserve_bytes, Ordering::Relaxed);
    }

    fn supports_memory_priority(&self) -> bool {
        self.inner.has_memory_priority
    }

    fn default_memory_priority(&self) -> crate::device::MemoryPriority {
        self.inner.default_memory_priority()
    }

    fn set_default_memory_priority(&self, priority: crate::device::MemoryPriority) {
        self.inner.set_default_memory_priority(priority);
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.alloc_with_priority(desc, self.inner.default_memory_priority())
    }

    fn alloc_with_priority(
        &self,
        desc: &BufferDesc,
        priority: crate::device::MemoryPriority,
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.check_not_lost().map_err(|e| DeviceError::DeviceLost {
            reason: e.to_string(),
        })?;
        let len =
            usize::try_from(desc.size_bytes).map_err(|_err| DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: ERR_SIZE_OVERFLOW.to_owned(),
            })?;
        let buffer = crate::vulkan::Buffer::<u8>::allocate_with_priority(
            &self.inner,
            len,
            desc.binding_type,
            priority,
        )
        .map_err(|e| DeviceError::AllocationFailed {
            size_bytes: desc.size_bytes,
            reason: e.to_string(),
        })?;
        Ok(Arc::new(buffer))
    }

    fn alloc_init_with(
        &self,
        desc: &BufferDesc,
        init: &mut dyn FnMut(&mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buffer = self.alloc(desc)?;
        let len =
            usize::try_from(desc.size_bytes).map_err(|_err| DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: ERR_SIZE_OVERFLOW.to_owned(),
            })?;
        if len == 0 {
            init(&mut []);
            return Ok(buffer);
        }
        if let Some(ptr) = buffer.host_ptr(0) {
            // SAFETY: `ptr` points to `len` valid mapped bytes owned by `buffer`.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            init(bytes);
            buffer.flush_mapped_range(0, desc.size_bytes)?;
            return Ok(buffer);
        }
        let mut tmp = vec![0u8; len];
        init(&mut tmp);
        buffer.write_bytes(0, &tmp)?;
        Ok(buffer)
    }

    fn alloc_init_chunks(
        &self,
        desc: &BufferDesc,
        chunk_bytes: usize,
        init_chunk: &mut dyn FnMut(usize, &mut [u8]),
    ) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        let buffer = self.alloc(desc)?;
        let len =
            usize::try_from(desc.size_bytes).map_err(|_err| DeviceError::AllocationFailed {
                size_bytes: desc.size_bytes,
                reason: ERR_SIZE_OVERFLOW.to_owned(),
            })?;
        if len == 0 {
            init_chunk(0, &mut []);
            return Ok(buffer);
        }
        let step = chunk_bytes.max(MIN_ALLOC_INIT_CHUNK_BYTES).min(len);
        if let Some(ptr) = buffer.host_ptr(0) {
            // SAFETY: `ptr` points to `len` valid mapped bytes owned by `buffer`.
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
            let mut offset = 0usize;
            for chunk_slice in bytes.chunks_mut(step) {
                let cur_len = chunk_slice.len();
                init_chunk(offset, chunk_slice);
                offset = offset.saturating_add(cur_len);
            }
            buffer.flush_mapped_range(0, desc.size_bytes)?;
            return Ok(buffer);
        }
        let mut staged = vec![0u8; step];
        let mut offset = 0usize;
        while offset < len {
            let cur_len = (len - offset).min(step);
            if let Some(window) = staged.get_mut(..cur_len) {
                init_chunk(offset, window);
                let off_u64 =
                    u64::try_from(offset).map_err(|_err| DeviceError::AllocationFailed {
                        size_bytes: desc.size_bytes,
                        reason: ERR_SIZE_OVERFLOW.to_owned(),
                    })?;
                buffer.write_bytes(off_u64, window)?;
            }
            offset = offset.saturating_add(cur_len);
        }
        Ok(buffer)
    }

    fn can_import_host_pages_zero_copy(&self, bytes: &[u8]) -> bool {
        match crate::vulkan::external_host_mem::check_host_pointer_import_eligibility(
            self,
            self.default_host_import_policy(),
            bytes,
            crate::vulkan::external_host_mem::HostImportExtensionPolicy::UseDeviceCapabilities,
        ) {
            Ok(()) => true,
            Err(reason) => {
                tracing::trace!(?reason, "host pointer zero-copy import not eligible");
                false
            }
        }
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.check_not_lost().map_err(|e| DeviceError::DeviceLost {
            reason: e.to_string(),
        })?;
        let spec_key = spec.key();
        let spec_hit = lock_kernel_cache(&self.kernel_cache).get_by_spec(spec_key);
        if let Some(cached) = spec_hit {
            self.inner.kernel_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(cached);
        }
        let (cache_key, prepared) = prepare_spec_and_key(spec)?;
        let source_hit = lock_kernel_cache(&self.kernel_cache).get_by_key(spec_key, &cache_key);
        if let Some(cached) = source_hit {
            self.inner.kernel_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(cached);
        }

        let compiled: Arc<dyn ComputeKernel> = match prepared {
            #[cfg(feature = "wgsl")]
            PreparedKernelSource::Wgsl(expanded_src) => {
                let kernel = self
                    .kernel_builder()
                    .id(spec.id)
                    .entry_point(spec.entry_point)
                    .wgsl(&expanded_src)
                    .build()
                    .map_err(|e| DeviceError::CompilationFailed {
                        id: spec.id,
                        reason: e.to_string(),
                    })?;
                Arc::new(kernel)
            }
            PreparedKernelSource::Spirv {
                words,
                bindings,
                workgroup_size,
                push_constant_size,
            } => {
                let kernel = self
                    .kernel_builder()
                    .id(spec.id)
                    .entry_point(spec.entry_point)
                    .spirv(words)
                    .bindings(bindings.to_vec())
                    .workgroup_size(workgroup_size)
                    .push_constant_size(push_constant_size)
                    .build()
                    .map_err(|e| DeviceError::CompilationFailed {
                        id: spec.id,
                        reason: e.to_string(),
                    })?;
                Arc::new(kernel)
            }
            PreparedKernelSource::Msl {
                source,
                workgroup_size,
                push_constant_size,
            } => {
                let metal_objs =
                    self.export_metal_objects()
                        .ok_or_else(|| DeviceError::CompilationFailed {
                            id: spec.id,
                            reason: ERR_METAL_OBJECTS_NOT_ENABLED.to_owned(),
                        })?;
                let kernel = metal_objs.compile_msl_kernel(
                    spec.id,
                    spec.entry_point,
                    &source,
                    workgroup_size,
                    push_constant_size,
                )?;
                self.inner.compile_counter.fetch_add(1, Ordering::Relaxed);
                Arc::new(kernel)
            }
            PreparedKernelSource::Metallib {
                bytes,
                workgroup_size,
                push_constant_size,
            } => {
                let metal_objs =
                    self.export_metal_objects()
                        .ok_or_else(|| DeviceError::CompilationFailed {
                            id: spec.id,
                            reason: ERR_METAL_OBJECTS_NOT_ENABLED.to_owned(),
                        })?;
                let kernel = metal_objs.compile_metallib_kernel(
                    spec.id,
                    spec.entry_point,
                    bytes,
                    workgroup_size,
                    push_constant_size,
                )?;
                self.inner.compile_counter.fetch_add(1, Ordering::Relaxed);
                Arc::new(kernel)
            }
        };

        self.inner
            .kernel_cache_misses
            .fetch_add(1, Ordering::Relaxed);
        record_pipeline_compile(&spec.id);

        Ok(lock_kernel_cache(&self.kernel_cache).insert(spec_key, cache_key, compiled))
    }

    fn compile_count(&self) -> usize {
        self.inner.compile_counter.load(Ordering::Relaxed)
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.check_not_lost().map_err(|e| DeviceError::DeviceLost {
            reason: e.to_string(),
        })?;
        let cmd = self.command_list().map_err(|e| {
            let reason = e.to_string();
            if matches!(e, Error::DeviceLost) {
                DeviceError::DeviceLost { reason }
            } else {
                DeviceError::Backend { message: reason }
            }
        })?;
        Ok(Box::new(cmd))
    }

    fn transfer_recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        self.check_not_lost().map_err(|e| DeviceError::DeviceLost {
            reason: e.to_string(),
        })?;
        let cmd = self.transfer_command_list().map_err(|e| {
            let reason = e.to_string();
            if matches!(e, Error::DeviceLost) {
                DeviceError::DeviceLost { reason }
            } else {
                DeviceError::Backend { message: reason }
            }
        })?;
        Ok(Box::new(cmd))
    }

    fn queue_count(&self) -> usize {
        if self.inner.transfer_queue.is_some() {
            DUAL_QUEUE_COUNT
        } else {
            SINGLE_QUEUE_COUNT
        }
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.readbacks.enqueue(self, buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.readbacks.poll(ticket)
    }

    fn wait_read(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
        self.readbacks.wait(ticket)
    }

    fn export_metal_objects(&self) -> Option<MetalObjectsExport> {
        self.export_metal_objects()
    }

    fn export_metal_buffer(
        &self,
        buffer: &dyn DeviceBuffer,
    ) -> Option<crate::metal::MtlBufferHandle> {
        let raw_mem = buffer.raw_device_memory()?;
        self.export_metal_buffer(vk::DeviceMemory::from_raw(raw_mem))
    }

    fn sync_pipeline_cache(&self) -> Result<(), DeviceError> {
        self.sync_pipeline_cache()
            .map_err(|err| DeviceError::Backend {
                message: format!("sync_pipeline_cache error: {err}"),
            })
    }
}
