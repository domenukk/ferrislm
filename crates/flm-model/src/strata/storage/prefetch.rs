//! Native `mmap`, `pread` + `DontNeed`, and double-buffered layer prefetcher (`L189.A`, `L191.C`).

use std::{
    fs::File,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::JoinHandle,
};

use flm_common::{Error, Result};
use flm_safetensors::{Advice, ByteSource, MmapSource};

use super::super::layout::{LayerBytes, LayerFileExtent, LayerLayout};

/// Page size used when aligning `fadvise(DontNeed)` calls (`4096 B`).
#[cfg(unix)]
const PAGE_ALIGN_BYTES: u64 = 4_096;
/// Number of double-buffer slots in the async layer-span prefetcher (`2`).
pub(super) const PREFETCH_SLOTS: usize = 2;
/// Page stride used to populate resident mmaps into RAM (`4 KiB`).
const PREFAULT_PAGE_STRIDE: usize = 4_096;
/// Parallel reader count for sequential NVMe-friendly resident mmap warm-up (`8`).
const PREFAULT_IO_STRIPES: usize = 8;
/// Maximum free-memory headroom cap (`16 GiB`) before eager prefault on large workstations.
const PREFAULT_HEADROOM_MAX_BYTES: u64 = 16 * 1_024 * 1_024 * 1_024;
/// Minimum free-memory headroom (`1 GiB`) preserved before eager prefault on constrained devices.
const PREFAULT_HEADROOM_MIN_BYTES: u64 = 1_024 * 1_024 * 1_024;
/// Divisor (`3` ≈ `33%`) scaling prefault headroom with live `MemAvailable` so 12 GB phones
/// (`~7.4 GiB` available) prefault `~3.5 GiB` sliced shards while desktops keep `16 GiB` headroom.
const PREFAULT_HEADROOM_AVAIL_DIVISOR: u64 = 3;
/// Minimum total mmap bytes before spawning parallel prefault stripes (`64 MiB`).
const MIN_PARALLEL_PREFAULT_BYTES: usize = 64 * 1_024 * 1_024;

/// Borrow the mapped byte slice of `src`, failing loudly if unmapped (`L191.C`: zero `.unwrap_or(&[])`).
#[inline]
pub(crate) fn require_mapped_bytes<'a>(
    src: &'a MmapSource,
    label: &'static str,
) -> Result<&'a [u8]> {
    src.as_slice().ok_or_else(|| {
        Error::Tensor(format!(
            "mapped strata weight source '{label}' unexpectedly returned no slice"
        ))
    })
}

/// Issue `Advice::DontNeed` across the full mapped range of `src`, returning reclaimed byte span.
pub(super) fn advise_mmap_dontneed(src: &MmapSource, label: &'static str) -> u64 {
    let len_u64 = src.len();
    let Ok(len_usize) = usize::try_from(len_u64) else {
        return 0;
    };
    if len_usize == 0 {
        return 0;
    }
    match src.advise(0..len_usize, Advice::DontNeed) {
        Ok(()) => len_u64,
        Err(err) => {
            tracing::debug!(source = label, error = %err, "mmap advise(DontNeed) returned error");
            0
        }
    }
}

/// Advise the OS to release clean page-cache pages covering `[offset, offset + len)`.
pub(crate) fn drop_file_cache_range(file: &File, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    #[cfg(unix)]
    {
        let lo = offset & !(PAGE_ALIGN_BYTES - 1);
        let hi = offset.saturating_add(len).div_ceil(PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES;
        fadvise_best_effort(
            file,
            lo,
            core::num::NonZeroU64::new(hi.saturating_sub(lo)),
            Advice::DontNeed,
            "streamed weight slice",
        );
    }
    #[cfg(not(unix))]
    {
        tracing::trace!(
            ?file,
            offset,
            len,
            "page-cache drop skipped on non-Unix target"
        );
    }
}

/// Best-effort `posix_fadvise` page-cache hint on `[offset, offset + len)` of `file`
/// (`len == None` extends to the end of the file).
pub(crate) fn fadvise_best_effort(
    file: &File,
    offset: u64,
    len: Option<core::num::NonZeroU64>,
    advice: Advice,
    what: &'static str,
) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let posix_advice = match advice {
            Advice::Normal => rustix::fs::Advice::Normal,
            Advice::Sequential => rustix::fs::Advice::Sequential,
            Advice::Random => rustix::fs::Advice::Random,
            Advice::WillNeed => rustix::fs::Advice::WillNeed,
            Advice::DontNeed => rustix::fs::Advice::DontNeed,
        };
        if let Err(err) = rustix::fs::fadvise(file, offset, len, posix_advice) {
            tracing::trace!(error = %err, ?advice, what, "posix_fadvise hint ignored");
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    tracing::trace!(
        file = ?file,
        offset,
        ?len,
        ?advice,
        what,
        "posix_fadvise is unavailable on this platform; hint skipped"
    );
}

/// Minimum `MemAvailable` cushion (`1.5 GiB`) preserved before keeping streamed pages in clean
/// kernel page cache; below this floor, `LowRamStream` actively issues `DontNeed` after reads.
const LOW_RAM_PAGE_CACHE_RESERVE_BYTES: u64 = 1_536 * 1_024 * 1_024;
/// Byte interval (`32 MiB`) between `/proc/meminfo` headroom refreshes during `LowRamStream` I/O.
const PAGE_CACHE_CHECK_INTERVAL_BYTES: u64 = 32 * 1_024 * 1_024;

static STREAMED_BYTES_SINCE_MEMINFO: AtomicU64 = AtomicU64::new(PAGE_CACHE_CHECK_INTERVAL_BYTES);
static DROP_STREAMED_PAGE_CACHE: AtomicBool = AtomicBool::new(false);

/// Returns `true` when `LowRamStream` should actively evict streamed file ranges via `DontNeed`.
///
/// Unmapped `pread` pages reside in clean global kernel page cache (`Cached`, outside `VmRSS` and
/// `RssAnon`) and are reclaimed automatically by the OS before `lmkd`. Keeping them warm when
/// `MemAvailable >= 1.5 GiB` avoids re-reading `4.9+ GiB/token` of `model-skeleton.gguf` and hot
/// Zipfian MoE experts from flash on 12+ GB devices while falling back to eager `DontNeed` under
/// tight memory pressure.
#[inline]
pub(crate) fn should_drop_streamed_page_cache(bytes_just_read: usize) -> bool {
    let prev = STREAMED_BYTES_SINCE_MEMINFO.fetch_add(bytes_just_read as u64, Ordering::Relaxed);
    if prev >= PAGE_CACHE_CHECK_INTERVAL_BYTES {
        STREAMED_BYTES_SINCE_MEMINFO.store(0, Ordering::Relaxed);
        let low_headroom = super::super::session::read_linux_meminfo()
            .is_some_and(|(_total, avail)| avail < LOW_RAM_PAGE_CACHE_RESERVE_BYTES);
        DROP_STREAMED_PAGE_CACHE.store(low_headroom, Ordering::Relaxed);
        return low_headroom;
    }
    DROP_STREAMED_PAGE_CACHE.load(Ordering::Relaxed)
}

/// Positional exact read from `file` at 64-bit `offset`, optionally releasing page cache via `DontNeed`.
pub(crate) fn pread_file_exact(
    file: &File,
    offset: u64,
    dst: &mut [u8],
    drop_cache: bool,
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt as _;
        file.read_exact_at(dst, offset).map_err(Error::Io)?;
        if drop_cache {
            drop_file_cache_range(file, offset, dst.len() as u64);
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt as _;
        if drop_cache {
            tracing::trace!(
                offset,
                len = dst.len(),
                "page-cache drop hint ignored on Windows seek_read"
            );
        }
        let mut done = 0usize;
        while let Some(remaining) = dst.get_mut(done..) {
            if remaining.is_empty() {
                break;
            }
            let n = file
                .seek_read(remaining, offset.saturating_add(done as u64))
                .map_err(Error::Io)?;
            if n == 0 {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short seek_read on strata weight file",
                )));
            }
            done = done.saturating_add(n);
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        tracing::trace!(
            ?file,
            offset,
            len = dst.len(),
            drop_cache,
            "pread unsupported"
        );
        Err(Error::Config(
            "positional pread unsupported on this target".to_owned(),
        ))
    }
}

/// Shared state for a single slot of the double-buffered skeleton layer prefetcher.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SlotState {
    Idle,
    Requested {
        layer: usize,
        extents: Vec<LayerFileExtent>,
        packed_len: usize,
    },
    Ready {
        layer: usize,
        packed_len: usize,
    },
    Failed,
}

struct PrefetchShared {
    state: Mutex<PrefetchCtrl>,
    cv: Condvar,
    buffers: [Mutex<Vec<u8>>; PREFETCH_SLOTS],
}

struct PrefetchCtrl {
    states: [SlotState; PREFETCH_SLOTS],
    error: Option<String>,
    shutdown: bool,
}

/// Persistent single-thread async double-buffered reader for `model-skeleton.gguf` in `LowRamStream`.
pub struct DoubleBufferLayerStream {
    shared: Arc<PrefetchShared>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for DoubleBufferLayerStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DoubleBufferLayerStream")
            .finish_non_exhaustive()
    }
}

impl DoubleBufferLayerStream {
    /// Allocate two `max_layer_bytes` staging buffers and start the background `pread` worker.
    ///
    /// # Errors
    /// Returns [`Error::Io`] if cloning the file handle or spawning the worker thread fails.
    pub fn start(skeleton_file: &File, max_layer_bytes: usize) -> Result<Self> {
        let worker_file = skeleton_file.try_clone().map_err(Error::Io)?;
        let shared = Arc::new(PrefetchShared {
            state: Mutex::new(PrefetchCtrl {
                states: [SlotState::Idle, SlotState::Idle],
                error: None,
                shutdown: false,
            }),
            cv: Condvar::new(),
            buffers: [
                Mutex::new(vec![0u8; max_layer_bytes]),
                Mutex::new(vec![0u8; max_layer_bytes]),
            ],
        });
        let worker_shared = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("flm-strata-io".to_owned())
            .spawn(move || prefetch_worker_loop(&worker_file, &worker_shared))
            .map_err(Error::Io)?;
        Ok(Self {
            shared,
            worker: Some(handle),
        })
    }

    /// Issue an asynchronous prefetch of `layer` into `slot` (`0` or `1`) if not already loaded/in-flight.
    pub fn request(&self, slot: usize, layer: &LayerLayout) {
        let s = slot % PREFETCH_SLOTS;
        {
            let mut st = match self.shared.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            match st.states.get(s) {
                Some(
                    SlotState::Ready { layer: cur, .. } | SlotState::Requested { layer: cur, .. },
                ) if *cur == layer.index => {
                    return;
                }
                Some(SlotState::Requested { .. }) => {
                    while matches!(st.states.get(s), Some(SlotState::Requested { .. }))
                        && !st.shutdown
                    {
                        st = match self.shared.cv.wait(st) {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                    }
                }
                _ => {}
            }
            if let Some(dst) = st.states.get_mut(s) {
                *dst = SlotState::Requested {
                    layer: layer.index,
                    extents: layer.extents.clone(),
                    packed_len: layer.packed_bytes,
                };
            }
        }
        self.shared.cv.notify_all();
    }

    /// Wait until `slot` holds `layer` and invoke `f(LayerBytes::packed(&buf))` while the OTHER slot prefetches.
    ///
    /// # Errors
    /// Returns [`Error::Io`] if the background `pread` failed, or propagates `f`'s error.
    pub fn with_layer<R>(
        &self,
        slot: usize,
        layer: &LayerLayout,
        f: impl FnOnce(LayerBytes<'_>) -> Result<R>,
    ) -> Result<R> {
        let s = slot % PREFETCH_SLOTS;
        self.request(s, layer);
        let err_msg = {
            let mut st = match self.shared.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            while matches!(st.states.get(s), Some(SlotState::Requested { .. })) {
                st = match self.shared.cv.wait(st) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
            if matches!(st.states.get(s), Some(SlotState::Failed)) {
                Some(
                    st.error
                        .clone()
                        .unwrap_or_else(|| "strata layer prefetch failed".to_owned()),
                )
            } else {
                None
            }
        };
        if let Some(msg) = err_msg {
            return Err(Error::Io(std::io::Error::other(msg)));
        }
        let Some(buf_mtx) = self.shared.buffers.get(s) else {
            return Err(Error::InvalidShape("invalid prefetch slot".to_owned()));
        };
        let buf_guard = match buf_mtx.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let out = f(LayerBytes::packed(super::super::num::sub(
            &buf_guard,
            0,
            layer.packed_bytes,
        )));
        drop(buf_guard);
        out
    }
}

fn prefetch_worker_loop(file: &File, shared: &PrefetchShared) {
    loop {
        let (slot_idx, layer, extents, packed_len) = {
            let mut st = match shared.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if st.shutdown {
                    return;
                }
                let found = st.states.iter().enumerate().find_map(|(idx, s)| match s {
                    SlotState::Requested {
                        layer,
                        extents,
                        packed_len,
                    } => Some((idx, *layer, extents.clone(), *packed_len)),
                    _ => None,
                });
                if let Some(j) = found {
                    break j;
                }
                st = match shared.cv.wait(st) {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
            }
        };
        let io_res = if let Some(buf_mtx) = shared.buffers.get(slot_idx) {
            let mut bg = match buf_mtx.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let mut res = Ok(());
            for ext in &extents {
                let drop_cache = should_drop_streamed_page_cache(ext.len);
                if let Err(err) = pread_file_exact(
                    file,
                    ext.file_offset,
                    super::super::num::sub_mut(&mut bg, ext.dst_offset, ext.len),
                    drop_cache,
                ) {
                    res = Err(err);
                    break;
                }
            }
            res
        } else {
            Ok(())
        };
        {
            let mut st = match shared.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            match io_res {
                Ok(()) => {
                    if let Some(dst) = st.states.get_mut(slot_idx) {
                        *dst = SlotState::Ready { layer, packed_len };
                    }
                }
                Err(err) => {
                    if let Some(dst) = st.states.get_mut(slot_idx) {
                        *dst = SlotState::Failed;
                    }
                    st.error = Some(err.to_string());
                }
            }
        }
        shared.cv.notify_all();
    }
}

impl Drop for DoubleBufferLayerStream {
    fn drop(&mut self) {
        {
            let mut st = match self.shared.state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            st.shutdown = true;
        }
        self.shared.cv.notify_all();
        if let Some(h) = self.worker.take()
            && let Err(_panic) = h.join()
        {
            tracing::warn!("flm-strata-io prefetch worker panicked on shutdown");
        }
    }
}

/// Prefault memory-mapped Strata weight archives in parallel stripes when host RAM has safe headroom.
pub(super) fn prefault_resident_maps_if_headroom(maps: &[&[u8]]) {
    let total_bytes: u64 = maps.iter().map(|m| m.len() as u64).sum();
    if total_bytes < MIN_PARALLEL_PREFAULT_BYTES as u64 {
        return;
    }
    let Some((_total, avail)) = super::super::session::read_linux_meminfo() else {
        return;
    };
    let headroom = avail
        .div_euclid(PREFAULT_HEADROOM_AVAIL_DIVISOR)
        .clamp(PREFAULT_HEADROOM_MIN_BYTES, PREFAULT_HEADROOM_MAX_BYTES);
    if avail < total_bytes.saturating_add(headroom) {
        return;
    }
    for bytes in maps {
        if bytes.len() < MIN_PARALLEL_PREFAULT_BYTES {
            continue;
        }
        let stripe = bytes.len().div_ceil(PREFAULT_IO_STRIPES);
        let mut checksums = [0u8; PREFAULT_IO_STRIPES];
        flm_common::parallel_scoped::scoped_chunks_mut(&mut checksums, 1, |idx, out| {
            let start = idx * stripe;
            let end = (start + stripe).min(bytes.len());
            if let Some(region) = bytes.get(start..end) {
                let mut acc = 0u8;
                let mut pos = 0usize;
                while let Some(&b) = region.get(pos) {
                    acc ^= b;
                    pos += PREFAULT_PAGE_STRIDE;
                }
                if let Some(slot) = out.first_mut() {
                    *slot = acc;
                }
            }
        });
        std::hint::black_box(checksums);
    }
}
