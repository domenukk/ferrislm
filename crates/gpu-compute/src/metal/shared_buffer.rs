//! Sealed Apple Metal `StorageModeShared | CPUCacheModeDefaultCache` `wgpu::Buffer` allocator.
//!
//! Dropping below `wgpu` via `as_hal::<Metal>()` bypasses two internal `wgpu` contracts:
//! 1. `wgpu-core`'s `BufferInitTracker` lazily zero-fills freshly allocated buffers on their first
//!    GPU use unless initialized via `mapped_at_creation + unmap()` or `encoder.clear_buffer`.
//! 2. `wgpu-hal 30.0.2` maps `BufferUsages::MAP_WRITE` to `CPUCacheModeWriteCombined`, which slows
//!    small kernel `pread()` copies ~55× on Apple Silicon; `BufferUsages::MAP_READ` without
//!    `MAP_WRITE` selects normal L1/L2 write-back cached coherent UMA (`CPUCacheModeDefaultCache`).
//!
//! By making [`allocate_metal_shared_buffer`] the sole constructor of [`MetalSharedPtr`], both
//! invariants are enforced at the type boundary rather than by caller-supplied booleans.

use core::{
    ptr::NonNull,
    sync::atomic::{AtomicBool, Ordering},
};

/// Bounds-checked `Send + Sync` handle to an Apple Metal `StorageModeShared`
/// `MTLBuffer.contents()` base pointer valid for the lifetime of its owning `wgpu::Buffer`.
#[derive(Debug, Clone, Copy)]
pub struct MetalSharedPtr {
    base: NonNull<u8>,
    len_bytes: u64,
}

// SAFETY: `MTLBuffer.contents()` is a stable coherent unified-memory address for the lifetime of
// the owning `MTLBuffer`; callers synchronize disjoint ranges and GPU command buffer submission.
unsafe impl Send for MetalSharedPtr {}

// SAFETY: Concurrent access to disjoint byte ranges of a coherent `StorageModeShared` buffer is
// sound; `DeviceBuffer::host_ptr` callers uphold aliasing and GPU command submission fences.
unsafe impl Sync for MetalSharedPtr {}

impl MetalSharedPtr {
    /// Returns a raw mutable byte pointer at `offset`, or `None` if `offset >= len_bytes`.
    #[must_use]
    pub fn ptr_at(self, offset: u64) -> Option<*mut u8> {
        if offset >= self.len_bytes {
            return None;
        }
        let off_usize = match usize::try_from(offset) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(offset, error = %err, "MetalSharedPtr offset overflowed usize");
                return None;
            }
        };
        // SAFETY: `offset < self.len_bytes <= buffer.size()` inside the owned `MTLBuffer`.
        Some(unsafe { self.base.as_ptr().add(off_usize) })
    }

    /// Reads `dst.len()` bytes starting at `offset` directly from the coherent Apple Silicon UMA
    /// mapping. Returns `false` if `offset + dst.len()` exceeds the buffer bounds.
    ///
    /// Callers must guarantee all prior GPU writes targeting this range have completed.
    #[must_use]
    pub fn read_slice(self, offset: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return offset <= self.len_bytes;
        }
        let Ok(len_u64) = u64::try_from(dst.len()) else {
            return false;
        };
        if offset
            .checked_add(len_u64)
            .is_none_or(|end| end > self.len_bytes)
        {
            return false;
        }
        let Some(src_ptr) = self.ptr_at(offset) else {
            return false;
        };
        core::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `offset + dst.len() <= self.len_bytes` is checked above; caller guarantees GPU
        // completion and `dst` is a distinct host buffer so ranges do not overlap.
        unsafe {
            core::ptr::copy_nonoverlapping(src_ptr.cast_const(), dst.as_mut_ptr(), dst.len());
        }
        true
    }

    /// Writes `src` starting at `offset` directly into the coherent Apple Silicon UMA mapping.
    /// Returns `false` if `offset + src.len()` exceeds the buffer bounds.
    ///
    /// Callers must guarantee no in-flight GPU work is concurrently accessing this range.
    #[must_use]
    pub fn write_slice(self, offset: u64, src: &[u8]) -> bool {
        if src.is_empty() {
            return offset <= self.len_bytes;
        }
        let Ok(len_u64) = u64::try_from(src.len()) else {
            return false;
        };
        if offset
            .checked_add(len_u64)
            .is_none_or(|end| end > self.len_bytes)
        {
            return false;
        }
        let Some(dst_ptr) = self.ptr_at(offset) else {
            return false;
        };
        // SAFETY: `offset + src.len() <= self.len_bytes` is checked above; caller guarantees GPU
        // idle and `src` is a distinct host slice so ranges do not overlap.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len());
        }
        core::sync::atomic::fence(Ordering::Release);
        true
    }
}

/// Host CPU cache mode guaranteed by `wgpu-hal` Metal's `create_buffer` usage mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalSharedCacheMode {
    /// Requests `MAP_READ` without `MAP_WRITE`, so `wgpu-hal` Metal allocates
    /// `StorageModeShared | CPUCacheModeDefaultCache` (L1/L2 write-back coherent UMA).
    ///
    /// `MAP_WRITE` is intentionally excluded because `wgpu-hal 30.0.2` maps it to
    /// `CPUCacheModeWriteCombined`.
    DefaultCached,
}

impl MetalSharedCacheMode {
    /// Returns the `wgpu::BufferUsages` flag selecting this Metal CPU cache mode.
    #[must_use]
    pub const fn required_usage(self) -> ::wgpu::BufferUsages {
        match self {
            Self::DefaultCached => ::wgpu::BufferUsages::MAP_READ,
        }
    }

    /// Returns `true` iff `usage` satisfies this cache mode without enabling an incompatible flag
    /// (such as `MAP_WRITE` / `CPUCacheModeWriteCombined` under [`Self::DefaultCached`]).
    #[must_use]
    pub const fn matches_usage(self, usage: ::wgpu::BufferUsages) -> bool {
        match self {
            Self::DefaultCached => {
                usage.contains(::wgpu::BufferUsages::MAP_READ)
                    && !usage.contains(::wgpu::BufferUsages::MAP_WRITE)
            }
        }
    }
}

/// Initialization strategy satisfying `wgpu-core`'s `BufferInitTracker` before a
/// [`MetalSharedPtr`] is exposed.
pub enum MetalSharedInit<'a> {
    /// Copies `data` via `mapped_at_creation: true` and immediately unmaps (falls back to
    /// [`Self::GpuZeroClear`] when `data` is empty).
    CopySlice(&'a [u8]),
    /// Fills `0..len` in bounded `chunk_bytes` windows via `mapped_at_creation: true` and unmaps
    /// (falls back to [`Self::GpuZeroClear`] when `len == 0`).
    FillChunks {
        /// Logical byte count to initialize.
        len: usize,
        /// Maximum staging chunk size per callback invocation.
        chunk_bytes: usize,
        /// Writer callback receiving `(byte_offset, slice)`.
        init: &'a mut dyn FnMut(usize, &mut [u8]),
    },
    /// Allocates `mapped_at_creation: false` and marks `BufferInitTracker` initialized via a single
    /// synchronous GPU `clear_buffer` (zero CPU staging buffer or CPU zero-fill loop).
    GpuZeroClear,
}

impl core::fmt::Debug for MetalSharedInit<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CopySlice(data) => f
                .debug_struct("CopySlice")
                .field("len", &data.len())
                .finish(),
            Self::FillChunks {
                len, chunk_bytes, ..
            } => f
                .debug_struct("FillChunks")
                .field("len", len)
                .field("chunk_bytes", chunk_bytes)
                .finish_non_exhaustive(),
            Self::GpuZeroClear => f.write_str("GpuZeroClear"),
        }
    }
}

/// Parameters for [`allocate_metal_shared_buffer`].
#[derive(Debug)]
pub struct MetalSharedBufferDesc<'init, 'lost> {
    /// Non-empty debug label.
    pub label: &'static str,
    /// Aligned physical byte size (`> 0`).
    pub aligned_size_bytes: u64,
    /// Base non-map `wgpu::BufferUsages` (must not include `MAP_WRITE` for `DefaultCached`).
    pub base_usage: ::wgpu::BufferUsages,
    /// Required Metal CPU cache mode.
    pub cache_mode: MetalSharedCacheMode,
    /// Initialization strategy that satisfies `wgpu-core`'s `BufferInitTracker`.
    pub init: MetalSharedInit<'init>,
    /// Optional device-lost flag checked immediately before and after `create_buffer`.
    pub lost: Option<&'lost AtomicBool>,
}

/// Result of [`allocate_metal_shared_buffer`].
#[derive(Debug)]
pub enum MetalSharedAllocation {
    /// `BufferInitTracker` is initialized and `ptr` is a coherent `MTLBuffer.contents()` handle
    /// verified against `cache_mode`.
    Mapped {
        /// Owning `wgpu::Buffer`.
        buffer: ::wgpu::Buffer,
        /// Persistent coherent host pointer valid for the lifetime of `buffer`.
        ptr: MetalSharedPtr,
        /// Verified Metal CPU cache mode.
        cache_mode: MetalSharedCacheMode,
        /// True when `mapped_at_creation: true` was used for initial population.
        mapped_at_creation: bool,
    },
    /// Coherent Metal HAL mapping was unavailable; fall back to staged `wgpu` transfers.
    StagedFallback {
        /// Owning `wgpu::Buffer`.
        buffer: ::wgpu::Buffer,
        /// True when `mapped_at_creation: true` was used for initial population.
        mapped_at_creation: bool,
        /// True when `BufferInitTracker` was initialized during allocation.
        tracker_initialized: bool,
    },
}

/// Private HAL probe: callers MUST go through [`allocate_metal_shared_buffer`] so both cache mode
/// and `wgpu-core`'s `BufferInitTracker` are guaranteed before any [`MetalSharedPtr`] exists.
fn persistent_wgpu_metal_shared_ptr(
    device: &::wgpu::Device,
    buffer: &::wgpu::Buffer,
    size_bytes: u64,
    cache_mode: MetalSharedCacheMode,
) -> Option<MetalSharedPtr> {
    #[cfg(target_vendor = "apple")]
    use ::wgpu::hal::Device as _;

    if size_bytes == 0 || size_bytes > buffer.size() || !cache_mode.matches_usage(buffer.usage()) {
        return None;
    }
    #[cfg(target_vendor = "apple")]
    {
        // SAFETY: Borrows the underlying Metal HAL device read-only to query `MTLBuffer.contents()`.
        let hal_dev = unsafe { device.as_hal::<::wgpu::hal::api::Metal>() }?;
        // SAFETY: Borrows the underlying Metal HAL buffer owned by `buffer`.
        let hal_buf = unsafe { buffer.as_hal::<::wgpu::hal::api::Metal>() }?;
        // SAFETY: `0..size_bytes` is bounds-checked above; on Apple Metal `StorageModeShared`,
        // `map_buffer` returns the fixed `MTLBuffer.contents()` address (`unmap_buffer` is a no-op).
        match unsafe { hal_dev.map_buffer(&hal_buf, 0..size_bytes) } {
            Ok(mapping) if mapping.is_coherent => Some(MetalSharedPtr {
                base: mapping.ptr,
                len_bytes: size_bytes,
            }),
            Ok(_) => None,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    size_bytes,
                    "wgpu Metal HAL persistent map_buffer failed; falling back to staged writes"
                );
                None
            }
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _unused = (device.features(), size_bytes);
        None
    }
}

/// Marks `buffer` initialized in `wgpu-core`'s `BufferInitTracker` via a single synchronous GPU
/// `clear_buffer` so later `wgpu` dispatches never insert a lazy zero-fill over direct HAL writes.
///
/// # Errors
/// Returns a reason string if waiting on the clear submission fails.
pub(crate) fn clear_wgpu_buffer_init_tracker(
    device: &::wgpu::Device,
    queue: &::wgpu::Queue,
    buffer: &::wgpu::Buffer,
    size_bytes: u64,
) -> Result<(), String> {
    let mut encoder = device.create_command_encoder(&::wgpu::CommandEncoderDescriptor {
        label: Some("metal_shared_init_clear"),
    });
    encoder.clear_buffer(buffer, 0, None);
    let sub_idx = queue.submit(core::iter::once(encoder.finish()));
    device
        .poll(::wgpu::PollType::Wait {
            submission_index: Some(sub_idx),
            timeout: None,
        })
        .map(|_status| ())
        .map_err(|err| {
            tracing::debug!(error = %err, size_bytes, "metal_shared_init_clear poll failed");
            err.to_string()
        })
}

/// Populates a freshly allocated `mapped_at_creation` buffer according to `init` and unmaps it.
pub(crate) fn populate_mapped_at_creation(
    buffer: &::wgpu::Buffer,
    init: MetalSharedInit<'_>,
) -> Result<(), String> {
    match init {
        MetalSharedInit::CopySlice(data) if !data.is_empty() => {
            {
                let mut view = buffer
                    .slice(..)
                    .get_mapped_range_mut()
                    .map_err(|err| err.to_string())?;
                view.slice(..data.len()).copy_from_slice(data);
            }
            buffer.unmap();
        }
        MetalSharedInit::FillChunks {
            len,
            chunk_bytes,
            init: fill,
        } if len > 0 => {
            {
                let mut view = buffer
                    .slice(..)
                    .get_mapped_range_mut()
                    .map_err(|err| err.to_string())?;
                // wgpu 30 exposes mapped ranges as write-only memory (`WriteOnly`), so stage in
                // bounded `chunk_bytes` windows instead of allocating a full-tensor `Vec<u8>`.
                let step = chunk_bytes.max(4096).min(len);
                let mut staged = vec![0u8; step];
                let mut offset = 0usize;
                while offset < len {
                    let end = (offset + step).min(len);
                    if let Some(window) = staged.get_mut(..end - offset) {
                        fill(offset, window);
                        view.slice(offset..end).copy_from_slice(window);
                    }
                    offset = end;
                }
            }
            buffer.unmap();
        }
        MetalSharedInit::FillChunks { init: fill, .. } => fill(0, &mut []),
        MetalSharedInit::CopySlice(_) | MetalSharedInit::GpuZeroClear => {}
    }
    Ok(())
}

/// Writes `init` directly into a freshly cleared coherent `MTLBuffer.contents()` pointer
/// (bypassing `wgpu-core`'s `PendingWrites` staging buffer that `mapped_at_creation: true` uses on
/// `MAP_READ`-only buffers without `MAP_WRITE`).
fn populate_mapped_ptr_direct(
    ptr: MetalSharedPtr,
    init: MetalSharedInit<'_>,
) -> Result<(), String> {
    match init {
        MetalSharedInit::CopySlice(data) if !data.is_empty() => {
            let len_u64 = u64::try_from(data.len()).map_err(|err| err.to_string())?;
            if len_u64 > ptr.len_bytes {
                return Err(format!(
                    "CopySlice length {} exceeds mapped buffer size {}",
                    data.len(),
                    ptr.len_bytes
                ));
            }
            let Some(base) = ptr.ptr_at(0) else {
                return Err("mapped MetalSharedPtr has zero length".to_owned());
            };
            // SAFETY: `clear_wgpu_buffer_init_tracker` waited for GPU completion; `0..data.len()`
            // is bounds-checked against `ptr.len_bytes` with exclusive ownership before return.
            let dst = unsafe { core::slice::from_raw_parts_mut(base, data.len()) };
            dst.copy_from_slice(data);
        }
        MetalSharedInit::FillChunks {
            len,
            chunk_bytes,
            init: fill,
        } if len > 0 => {
            let len_u64 = u64::try_from(len).map_err(|err| err.to_string())?;
            if len_u64 > ptr.len_bytes {
                return Err(format!(
                    "FillChunks length {len} exceeds mapped buffer size {}",
                    ptr.len_bytes
                ));
            }
            let step = chunk_bytes.max(4096).min(len);
            let mut offset = 0usize;
            while offset < len {
                let end = (offset + step).min(len);
                let Some(chunk_ptr) = ptr.ptr_at(offset as u64) else {
                    return Err(format!("FillChunks offset {offset} out of bounds"));
                };
                // SAFETY: `clear_wgpu_buffer_init_tracker` completed; `offset..end <= len <= ptr.len_bytes`.
                let window = unsafe { core::slice::from_raw_parts_mut(chunk_ptr, end - offset) };
                fill(offset, window);
                offset = end;
            }
        }
        MetalSharedInit::FillChunks { init: fill, .. } => fill(0, &mut []),
        MetalSharedInit::CopySlice(_) | MetalSharedInit::GpuZeroClear => {}
    }
    Ok(())
}

/// Allocates a `wgpu::Buffer` under `desc.cache_mode`, initializes `wgpu-core`'s
/// `BufferInitTracker` via `desc.init`, and returns a sealed [`MetalSharedAllocation`].
///
/// This is the sole constructor capable of producing a [`MetalSharedPtr`].
///
/// For `MAP_READ`-only (`DefaultCached`) Apple Metal buffers, `wgpu-core` would stage
/// `mapped_at_creation: true` through `PendingWrites` (deferring the copy until the next
/// `queue.submit`, which would leave `MTLBuffer.contents()` stale and later clobber direct CPU
/// writes). Instead, on Apple Metal we allocate `mapped_at_creation: false`, run one synchronous
/// GPU `clear_buffer` to mark `BufferInitTracker` initialized, verify the coherent `MTLBuffer`
/// pointer, and populate `CopySlice`/`FillChunks` straight in place with zero staging buffer.
///
/// # Errors
/// Returns a descriptive reason string if `device` is lost, `base_usage` violates `cache_mode`, or
/// mapping/initialization fails.
pub fn allocate_metal_shared_buffer(
    device: &::wgpu::Device,
    queue: &::wgpu::Queue,
    desc: MetalSharedBufferDesc<'_, '_>,
) -> Result<MetalSharedAllocation, String> {
    let usage = desc.base_usage | desc.cache_mode.required_usage();
    if !desc.cache_mode.matches_usage(usage) {
        return Err(format!(
            "buffer usage {usage:?} is incompatible with Metal cache mode {:?}",
            desc.cache_mode
        ));
    }
    if desc.lost.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err("wgpu device is already lost".to_owned());
    }
    let has_cpu_init = match &desc.init {
        MetalSharedInit::CopySlice(data) => !data.is_empty(),
        MetalSharedInit::FillChunks { len, .. } => *len > 0,
        MetalSharedInit::GpuZeroClear => false,
    };
    let is_apple_metal = super::wgpu_interop::wgpu_supports_metal_interop(device);
    let mapped_at_creation = has_cpu_init && !is_apple_metal;
    let buffer = device.create_buffer(&::wgpu::BufferDescriptor {
        label: Some(desc.label),
        size: desc.aligned_size_bytes,
        usage,
        mapped_at_creation,
    });
    if desc.lost.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(
            "wgpu create_buffer failed (out of memory, lost device, or validation error)"
                .to_owned(),
        );
    }
    if mapped_at_creation {
        populate_mapped_at_creation(&buffer, desc.init)?;
        return Ok(MetalSharedAllocation::StagedFallback {
            buffer,
            mapped_at_creation: true,
            tracker_initialized: true,
        });
    }

    let tracker_initialized =
        match clear_wgpu_buffer_init_tracker(device, queue, &buffer, desc.aligned_size_bytes) {
            Ok(()) => true,
            Err(reason) => {
                tracing::debug!(
                    label = desc.label,
                    %reason,
                    "falling back to staged wgpu buffer after init clear wait failure"
                );
                false
            }
        };
    if tracker_initialized
        && let Some(ptr) = persistent_wgpu_metal_shared_ptr(
            device,
            &buffer,
            desc.aligned_size_bytes,
            desc.cache_mode,
        )
    {
        populate_mapped_ptr_direct(ptr, desc.init)?;
        return Ok(MetalSharedAllocation::Mapped {
            buffer,
            ptr,
            cache_mode: desc.cache_mode,
            mapped_at_creation: false,
        });
    }
    if has_cpu_init {
        let mut staged =
            vec![0_u8; usize::try_from(desc.aligned_size_bytes).map_err(|e| e.to_string())?];
        match desc.init {
            MetalSharedInit::CopySlice(data) => {
                if let Some(dst) = staged.get_mut(..data.len()) {
                    dst.copy_from_slice(data);
                }
            }
            MetalSharedInit::FillChunks {
                len,
                chunk_bytes,
                init: fill,
            } => {
                let step = chunk_bytes.max(4096).min(len);
                let mut offset = 0usize;
                while offset < len {
                    let end = (offset + step).min(len);
                    if let Some(window) = staged.get_mut(offset..end) {
                        fill(offset, window);
                    }
                    offset = end;
                }
            }
            MetalSharedInit::GpuZeroClear => {}
        }
        queue.write_buffer(&buffer, 0, &staged);
        return Ok(MetalSharedAllocation::StagedFallback {
            buffer,
            mapped_at_creation: false,
            tracker_initialized: true,
        });
    }
    if let MetalSharedInit::FillChunks { init: fill, .. } = desc.init {
        fill(0, &mut []);
    }
    Ok(MetalSharedAllocation::StagedFallback {
        buffer,
        mapped_at_creation: false,
        tracker_initialized,
    })
}

#[cfg(test)]
mod tests {
    use super::MetalSharedCacheMode;

    #[test]
    fn default_cached_mode_requires_map_read_and_rejects_map_write() {
        let storage = ::wgpu::BufferUsages::STORAGE | ::wgpu::BufferUsages::COPY_DST;
        assert!(!MetalSharedCacheMode::DefaultCached.matches_usage(storage));
        assert!(
            MetalSharedCacheMode::DefaultCached
                .matches_usage(storage | ::wgpu::BufferUsages::MAP_READ)
        );
        assert!(
            !MetalSharedCacheMode::DefaultCached
                .matches_usage(storage | ::wgpu::BufferUsages::MAP_WRITE),
            "MAP_WRITE selects WriteCombined in wgpu-hal Metal and must be rejected"
        );
        assert!(
            !MetalSharedCacheMode::DefaultCached.matches_usage(
                storage | ::wgpu::BufferUsages::MAP_READ | ::wgpu::BufferUsages::MAP_WRITE
            ),
            "combined MAP_READ | MAP_WRITE must also be rejected for DefaultCached"
        );
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn apple_metal_host_visible_storage_buffer_rejects_map_write_and_supports_nocache_pread() {
        use std::os::{fd::AsRawFd as _, unix::fs::FileExt as _};

        use super::{MetalSharedBufferDesc, MetalSharedInit, allocate_metal_shared_buffer};
        use crate::{
            buffer::{BufferDesc, BufferRef},
            device::ComputeDevice as _,
            dispatch::Dispatch,
            kernel::{KernelId, KernelSpec},
            wgpu::{WgpuBuffer, WgpuDevice},
        };

        const COUNT_U32: u32 = 65_536; // 256 KiB (< 1 MB RSS)
        const BYTE_LEN: usize = 65_536 * 4;
        const BYTES_U64: u64 = 65_536 * 4;
        const TEST_ID: KernelId = KernelId::new("test_metal_shared_double");
        const WGSL: &str = include_str!("../../tests/shaders/test_metal_shared_double.tmpl.wgsl");

        let dev = WgpuDevice::new().expect("Apple Metal WgpuDevice");
        // Verify allocator rejects MAP_WRITE under DefaultCached at the API boundary.
        let rejected = allocate_metal_shared_buffer(
            dev.raw_device(),
            dev.raw_queue(),
            MetalSharedBufferDesc {
                label: "reject_write_combined",
                aligned_size_bytes: 256,
                base_usage: ::wgpu::BufferUsages::STORAGE | ::wgpu::BufferUsages::MAP_WRITE,
                cache_mode: MetalSharedCacheMode::DefaultCached,
                init: MetalSharedInit::GpuZeroClear,
                lost: None,
            },
        );
        assert!(rejected.is_err(), "MAP_WRITE must be rejected");

        let in_buf = dev
            .alloc(
                &BufferDesc::storage(BYTES_U64)
                    .with_label("test_metal_shared_in")
                    .with_host_visible(),
            )
            .expect("host-visible StorageModeShared/DefaultCache buffer");
        let wgpu_in = in_buf
            .as_any()
            .downcast_ref::<WgpuBuffer>()
            .expect("WgpuBuffer");
        assert!(
            MetalSharedCacheMode::DefaultCached.matches_usage(wgpu_in.raw_buffer().usage()),
            "host_visible buffer must allocate MAP_READ without MAP_WRITE (DefaultCache)"
        );

        let out_buf = dev
            .alloc(&BufferDesc::storage(BYTES_U64).with_label("test_metal_shared_out"))
            .expect("private output storage buffer");
        assert!(out_buf.host_ptr(0).is_none());

        let base = in_buf
            .host_ptr(0)
            .expect("Apple Metal host_visible storage buffer must expose coherent host_ptr");
        assert!(in_buf.host_ptr(BYTES_U64).is_none());

        // F_NOCACHE pread straight into MTLBuffer.contents() without lazy zero-fill overwrite.
        let expected_in: Vec<u32> = (0..COUNT_U32)
            .map(|i| i.wrapping_mul(3).wrapping_add(7))
            .collect();
        let tmp = tempfile::NamedTempFile::new().expect("temp file");
        std::fs::write(tmp.path(), bytemuck::cast_slice(&expected_in)).expect("write fixture");
        let nocache_file = std::fs::File::open(tmp.path()).expect("open fixture");
        // SAFETY: valid file descriptor; F_NOCACHE takes integer 1 on Apple Darwin.
        let rc = unsafe { libc::fcntl(nocache_file.as_raw_fd(), libc::F_NOCACHE, 1) };
        assert_eq!(rc, 0, "fcntl(F_NOCACHE) failed");
        // SAFETY: `base` points to `BYTE_LEN` coherent bytes owned by `in_buf` with no GPU use.
        let dst = unsafe { std::slice::from_raw_parts_mut(base, BYTE_LEN) };
        nocache_file
            .read_exact_at(dst, 0)
            .expect("F_NOCACHE pread straight into MTLBuffer.contents()");

        let kernel = dev
            .compile(&KernelSpec::new(TEST_ID, WGSL))
            .expect("compile WGSL");
        let mut cmd = dev.recorder().expect("recorder");
        cmd.dispatch(
            kernel.as_ref(),
            Dispatch::x(COUNT_U32.div_euclid(64)),
            &[
                BufferRef::entire(in_buf.as_ref()),
                BufferRef::entire(out_buf.as_ref()),
            ],
            &[],
        )
        .expect("dispatch");
        cmd.submit().expect("submit").wait().expect("wait");

        let mut got_bytes = vec![0u8; BYTE_LEN];
        out_buf.read_bytes(0, &mut got_bytes).expect("read out");
        for (i, (&src_v, &got_v)) in expected_in
            .iter()
            .zip(bytemuck::cast_slice::<u8, u32>(&got_bytes).iter())
            .enumerate()
        {
            assert_eq!(
                got_v,
                src_v.wrapping_mul(2).wrapping_add(1),
                "pass 1 mismatch at {i}"
            );
        }

        // Second direct overwrite + GPU dispatch verifies ongoing coherence with zero blit.
        let expected_in2: Vec<u32> = (0..COUNT_U32)
            .map(|i| i.wrapping_mul(5).wrapping_add(19))
            .collect();
        // SAFETY: previous submission completed; `base` owns `BYTE_LEN` coherent bytes.
        let dst2 = unsafe { std::slice::from_raw_parts_mut(base, BYTE_LEN) };
        dst2.copy_from_slice(bytemuck::cast_slice(&expected_in2));
        let mut cmd2 = dev.recorder().expect("recorder 2");
        cmd2.dispatch(
            kernel.as_ref(),
            Dispatch::x(COUNT_U32.div_euclid(64)),
            &[
                BufferRef::entire(in_buf.as_ref()),
                BufferRef::entire(out_buf.as_ref()),
            ],
            &[],
        )
        .expect("dispatch 2");
        cmd2.submit().expect("submit 2").wait().expect("wait 2");
        out_buf.read_bytes(0, &mut got_bytes).expect("read out 2");
        for (i, (&src_v, &got_v)) in expected_in2
            .iter()
            .zip(bytemuck::cast_slice::<u8, u32>(&got_bytes).iter())
            .enumerate()
        {
            assert_eq!(
                got_v,
                src_v.wrapping_mul(2).wrapping_add(1),
                "pass 2 mismatch at {i}"
            );
        }

        // Also verify `CopySlice` populates coherent `MTLBuffer.contents()` immediately (no stale
        // `PendingWrites` staging blit) and is visible to both CPU `host_ptr` and GPU compute.
        let seed: [u32; 4] = [11, 22, 33, 44];
        let init_buf = dev
            .alloc_init(
                &BufferDesc::storage(16)
                    .with_label("test_metal_shared_copy_slice")
                    .with_host_visible(),
                bytemuck::cast_slice(&seed),
            )
            .expect("alloc_init host_visible");
        let seed_ptr = init_buf
            .host_ptr(0)
            .expect("alloc_init host_visible must expose coherent host_ptr");
        // SAFETY: `seed_ptr` owns 16 coherent initialized bytes with no GPU work in flight.
        let observed = unsafe { std::slice::from_raw_parts(seed_ptr, 16) };
        assert_eq!(bytemuck::cast_slice::<u8, u32>(observed), &seed);
        let init_out = dev
            .alloc(&BufferDesc::storage(16).with_label("test_metal_shared_copy_out"))
            .expect("small out");
        let mut cmd3 = dev.recorder().expect("recorder 3");
        cmd3.dispatch(
            kernel.as_ref(),
            Dispatch::x(1),
            &[
                BufferRef::entire(init_buf.as_ref()),
                BufferRef::entire(init_out.as_ref()),
            ],
            &[],
        )
        .expect("dispatch 3");
        cmd3.submit().expect("submit 3").wait().expect("wait 3");
        let mut small_out = [0_u8; 16];
        init_out.read_bytes(0, &mut small_out).expect("read small");
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&small_out),
            &[23_u32, 45, 67, 89]
        );
    }
}
