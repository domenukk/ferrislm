//! Platform Direct I/O file reader (`L71.A.1`) supporting 4096-byte page-aligned unbuffered reads.
//!
//! Provides [`DirectIoReader`] and [`AlignedPageBuffer`] implementing unbuffered DMA streaming
//! using `libc::O_DIRECT` on Linux/Android and `libc::fcntl(fd, F_NOCACHE, 1)` on macOS/iOS.
//! Bypasses the OS page cache entirely, keeping `RssFile` constant and preventing major page faults.
//! Includes clean fallback to `pread` when filesystems reject `O_DIRECT` with `EINVAL` or when
//! tensor offsets are not 4096-byte aligned.

use std::{
    collections::HashMap,
    ops::Range,
    path::{Path, PathBuf},
};

use flm_common::LayerIdx;

use crate::{
    error::{Result, StreamError},
    eval::SafetensorsAlignmentAudit,
    store::{ExpertLayout, NamingScheme, QuantScheme},
};

pub mod aligned_buf;
pub mod ranges;
pub mod shards;

pub use aligned_buf::{
    AlignedPageBuffer, BouncePageGuard, BouncePagePool, PAGE_ALIGNMENT, SectorAlignedWindow,
    compute_sector_aligned_window,
};
pub use ranges::{
    CoalescedRanges, EXPERT_BUNDLE_TENSOR_COUNT, UP_FIRST_PROJECTION_PARTS,
    coalesce_contiguous_ranges,
};
pub use shards::{
    CoalescedShardRanges, MODEL_SAFETENSORS_FILE, MODEL_SAFETENSORS_INDEX_FILE, ShardIdx,
    ShardSpan, coalesce_contiguous_shard_ranges, parse_safetensors_index_shards,
    resolve_checkpoint_shard_paths,
};
use shards::{DirectIoShard, derive_quant_scheme_from_shards, resolve_shards_layout};

const HEADER_LEN_PREFIX_BYTES: usize = 8;
const ERR_FILE_TOO_SMALL: &str = "File too small to contain a valid safetensors header";
const ERR_HEADER_READ_FAILED: &str = "Failed to read safetensors header prefix from file";
const ERR_FILE_SMALLER_THAN_HEADER: &str = "File size is smaller than header byte range";
const ERR_READ_OUT_OF_BOUNDS: &str = "Requested read range extends beyond file bounds";

#[cfg(unix)]
fn read_at_once_file(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::unix::fs::FileExt;
    loop {
        match file.read_at(buf, offset) {
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            other => return other,
        }
    }
}

#[cfg(windows)]
fn read_at_once_file(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    loop {
        match file.seek_read(buf, offset) {
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            other => return other,
        }
    }
}

#[cfg(unix)]
fn read_exact_at_file(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(windows)]
fn read_exact_at_file(
    file: &std::fs::File,
    mut buf: &mut [u8],
    mut offset: u64,
) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    const ERR_UNEXPECTED_EOF: &str = "failed to fill whole buffer in positioned seek_read";
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    ERR_UNEXPECTED_EOF,
                ));
            }
            Ok(n) => {
                let Some(rem) = buf.get_mut(n..) else {
                    break;
                };
                buf = rem;
                offset = offset.saturating_add(n as u64);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn is_direct_io_invalid_arg(err: &std::io::Error) -> bool {
    err.raw_os_error() == Some(libc::EINVAL)
}

/// Returns `true` when `O_DIRECT` rejected a destination buffer with `EFAULT` because the pointer
/// resides in a GPU driver `VM_PFNMAP` / `VM_IO` (`vkMapMemory` BAR or TTM GTT) mapping lacking
/// `struct page` entries for `pin_user_pages_fast` (`L180.D`).
#[cfg(unix)]
fn is_direct_io_unpinnable_buf(err: &std::io::Error) -> bool {
    err.raw_os_error() == Some(libc::EFAULT)
}

#[cfg(windows)]
fn is_direct_io_invalid_arg(err: &std::io::Error) -> bool {
    const ERROR_INVALID_PARAMETER: i32 = 87;
    err.raw_os_error() == Some(ERROR_INVALID_PARAMETER)
}

#[cfg(windows)]
fn is_direct_io_unpinnable_buf(err: &std::io::Error) -> bool {
    const ERROR_NOACCESS: i32 = 998;
    err.raw_os_error() == Some(ERROR_NOACCESS)
}

#[cfg(windows)]
fn query_windows_sector_size(path: &Path) -> usize {
    use std::os::windows::ffi::OsStrExt;
    const MIN_WIN_SECTOR_BYTES: u32 = 512;
    unsafe extern "system" {
        fn GetDiskFreeSpaceW(
            lp_root_path_name: *const u16,
            lp_sectors_per_cluster: *mut u32,
            lp_bytes_per_sector: *mut u32,
            lp_number_of_free_clusters: *mut u32,
            lp_total_number_of_clusters: *mut u32,
        ) -> i32;
    }
    let root_wide: Option<Vec<u16>> = path
        .ancestors()
        .last()
        .filter(|anc| !anc.as_os_str().is_empty())
        .map(|anc| {
            anc.as_os_str()
                .encode_wide()
                .chain(std::iter::once(0u16))
                .collect()
        });
    let root_ptr = root_wide.as_ref().map_or(std::ptr::null(), Vec::as_ptr);
    let mut sectors_per_cluster = 0u32;
    let mut bytes_per_sector = 0u32;
    let mut free_clusters = 0u32;
    let mut total_clusters = 0u32;
    // SAFETY: `root_ptr` is either null (current drive root) or a valid NUL-terminated UTF-16 path,
    // and all output pointers reference valid stack variables.
    let ok = unsafe {
        GetDiskFreeSpaceW(
            root_ptr,
            &raw mut sectors_per_cluster,
            &raw mut bytes_per_sector,
            &raw mut free_clusters,
            &raw mut total_clusters,
        )
    };
    if ok != 0
        && bytes_per_sector >= MIN_WIN_SECTOR_BYTES
        && (bytes_per_sector as usize).is_power_of_two()
    {
        (bytes_per_sector as usize).max(PAGE_ALIGNMENT)
    } else {
        PAGE_ALIGNMENT
    }
}

/// Operating mode of the [`DirectIoReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectIoMode {
    /// True kernel Direct I/O (`O_DIRECT` on Linux/Android or `F_NOCACHE` on macOS/iOS).
    Direct,
    /// Fallback to standard buffered `pread` when filesystem or alignment disallows Direct I/O.
    FallbackPread,
}

impl DirectIoMode {
    /// Returns `true` if operating in unbuffered Direct I/O mode.
    #[must_use]
    pub const fn is_direct(&self) -> bool {
        matches!(self, Self::Direct)
    }

    /// Returns `true` if operating in fallback `pread` mode.
    #[must_use]
    pub const fn is_fallback(&self) -> bool {
        matches!(self, Self::FallbackPread)
    }
}

/// High-performance unbuffered single- and multi-shard file reader streaming safetensors tensors
/// directly into host/device buffers (`L71.A.1`, `L180.D`).
pub struct DirectIoReader {
    path: PathBuf,
    total_file_size: u64,
    primary_shard: DirectIoShard,
    extra_shards: Box<[DirectIoShard]>,
    tensor_to_shard: HashMap<String, ShardIdx>,
    mode: DirectIoMode,
    naming: NamingScheme,
    layout: ExpertLayout,
    quant: QuantScheme,
    packed_layer_tensors: HashMap<LayerIdx, (ShardIdx, String)>,
    #[cfg(any(unix, windows))]
    bounce_pool: BouncePagePool,
}

impl DirectIoReader {
    /// Open a single-file or sharded safetensors checkpoint (file, `.index.json`, or directory)
    /// with automatic Direct I/O detection and alignment verification (`L71.A.1`, `L180.D`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if any shard cannot be opened or header parsing fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let shard_paths = resolve_checkpoint_shard_paths(p)?;
        Self::open_shards_internal(p, &shard_paths, None, None)
    }

    /// Open a single-file or sharded safetensors checkpoint with an explicit [`QuantScheme`]
    /// (`L71.A.1`, `L180.D`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if any shard cannot be opened or header parsing fails.
    pub fn open_with_quant(path: impl AsRef<Path>, quant: QuantScheme) -> Result<Self> {
        let p = path.as_ref();
        let shard_paths = resolve_checkpoint_shard_paths(p)?;
        Self::open_shards_internal(p, &shard_paths, None, Some(quant))
    }

    /// Open a single-file or sharded safetensors checkpoint with an explicit [`DirectIoMode`].
    ///
    /// # Errors
    /// Returns [`StreamError`] if any shard cannot be opened or header parsing fails.
    pub fn open_with_mode(path: impl AsRef<Path>, mode: DirectIoMode) -> Result<Self> {
        let p = path.as_ref();
        let shard_paths = resolve_checkpoint_shard_paths(p)?;
        Self::open_shards_internal(p, &shard_paths, Some(mode), None)
    }

    /// Open an explicit ordered list of multi-shard safetensors files (`L180.D`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if `shard_paths` is empty, any shard cannot be opened, or parsing fails.
    pub fn open_sharded<P: AsRef<Path>>(shard_paths: &[P]) -> Result<Self> {
        let owned = shards::validate_non_empty_shards(shard_paths)?;
        let root = owned
            .first()
            .cloned()
            .unwrap_or_else(|| PathBuf::from(MODEL_SAFETENSORS_FILE));
        Self::open_shards_internal(&root, &owned, None, None)
    }

    /// Open an explicit ordered list of multi-shard safetensors files with a known [`QuantScheme`]
    /// (`L180.D`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if `shard_paths` is empty, any shard cannot be opened, or parsing fails.
    pub fn open_sharded_with_quant<P: AsRef<Path>>(
        shard_paths: &[P],
        quant: QuantScheme,
    ) -> Result<Self> {
        let owned = shards::validate_non_empty_shards(shard_paths)?;
        let root = owned
            .first()
            .cloned()
            .unwrap_or_else(|| PathBuf::from(MODEL_SAFETENSORS_FILE));
        Self::open_shards_internal(&root, &owned, None, Some(quant))
    }

    /// Open a checkpoint directory (either single `model.safetensors`, `model.safetensors.index.json`,
    /// or multi-shard `model-*.safetensors`) with an explicit [`QuantScheme`] (`L180.D`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if no safetensors shard is present or opening fails.
    pub fn open_dir_with_quant(dir: impl AsRef<Path>, quant: QuantScheme) -> Result<Self> {
        Self::open_with_quant(dir, quant)
    }

    #[cfg(any(unix, windows))]
    fn parse_and_audit_header(
        standard_file: &std::fs::File,
        file_size: u64,
    ) -> Result<(flm_safetensors::Header, SafetensorsAlignmentAudit)> {
        let mut prefix = [0u8; HEADER_LEN_PREFIX_BYTES];
        read_exact_at_file(standard_file, &mut prefix, 0).map_err(StreamError::Io)?;
        let header_len_u64 = u64::from_le_bytes(prefix);
        let header_len = match usize::try_from(header_len_u64) {
            Ok(len) if len <= flm_safetensors::MAX_HEADER_BYTES => len,
            _ => {
                return Err(StreamError::Core(flm_common::Error::Header(
                    ERR_HEADER_READ_FAILED.to_owned(),
                )));
            }
        };
        let total_header_bytes =
            HEADER_LEN_PREFIX_BYTES
                .checked_add(header_len)
                .ok_or_else(|| {
                    StreamError::Core(flm_common::Error::Header(ERR_HEADER_READ_FAILED.to_owned()))
                })?;
        if file_size < total_header_bytes as u64 {
            return Err(StreamError::Core(flm_common::Error::Header(
                ERR_FILE_SMALLER_THAN_HEADER.to_owned(),
            )));
        }

        let mut header_buf = vec![0u8; total_header_bytes];
        let (prefix_dst, body_dst) = header_buf
            .split_at_mut_checked(HEADER_LEN_PREFIX_BYTES)
            .ok_or_else(|| {
                StreamError::Core(flm_common::Error::Header(
                    ERR_FILE_SMALLER_THAN_HEADER.to_owned(),
                ))
            })?;
        prefix_dst.copy_from_slice(&prefix);
        read_exact_at_file(standard_file, body_dst, HEADER_LEN_PREFIX_BYTES as u64)
            .map_err(StreamError::Io)?;
        let header = flm_safetensors::Header::parse_with_u64_len(&header_buf, file_size)
            .map_err(StreamError::Core)?;

        let abs_offsets: Vec<usize> = header
            .tensor_infos
            .values()
            .map(|info| {
                let abs_u64 = header.payload_base_u64.saturating_add(info.data_offsets.0);
                usize::try_from(abs_u64).map_err(|err| {
                    StreamError::Core(flm_common::Error::InvalidShape(format!(
                        "safetensors tensor offset exceeds usize: {err}"
                    )))
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        let audit = crate::eval::audit_offset_alignment(&abs_offsets, PAGE_ALIGNMENT);
        Ok((header, audit))
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn open_linux_direct(path: &Path) -> (Option<std::fs::File>, DirectIoMode) {
        use std::os::unix::fs::OpenOptionsExt;
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => (Some(file), DirectIoMode::Direct),
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "O_DIRECT open rejected by filesystem; falling back to pread"
                );
                (None, DirectIoMode::FallbackPread)
            }
        }
    }

    #[cfg(windows)]
    fn open_windows_direct(path: &Path) -> (Option<std::fs::File>, DirectIoMode) {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        let sector_sz = query_windows_sector_size(path);
        tracing::debug!(
            path = %path.display(),
            sector_size = sector_sz,
            "Opening safetensors archive with FILE_FLAG_NO_BUFFERING"
        );
        match std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
        {
            Ok(file) => (Some(file), DirectIoMode::Direct),
            Err(err) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %err,
                    "FILE_FLAG_NO_BUFFERING open rejected by filesystem; falling back to positioned seek_read"
                );
                (None, DirectIoMode::FallbackPread)
            }
        }
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn enable_macos_nocache(path: &Path, standard_file: &std::fs::File) -> DirectIoMode {
        use std::os::fd::AsRawFd;
        // SAFETY: `standard_file` is an open, valid file descriptor owned exclusively by `DirectIoReader`.
        // Passing `libc::F_NOCACHE` with argument `1` modifies the kernel caching policy for this descriptor
        // to bypass the unified page cache, without mutating, reassigning, or closing the descriptor.
        let res = unsafe { libc::fcntl(standard_file.as_raw_fd(), libc::F_NOCACHE, 1) };
        if res != 0 {
            let err = std::io::Error::last_os_error();
            tracing::warn!(
                path = %path.display(),
                errno = match err.raw_os_error().as_ref() {
                    Some(&e) => e,
                    None => 0,
                },
                "fcntl F_NOCACHE failed; falling back to standard pread"
            );
            DirectIoMode::FallbackPread
        } else {
            DirectIoMode::Direct
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn open_shard_non_unix_windows(
        path: &Path,
        file_size: u64,
        virtual_base: u64,
        forced_mode: Option<DirectIoMode>,
    ) -> Result<DirectIoShard> {
        use std::io::Read;
        if forced_mode.is_some() {
            tracing::debug!("forced_mode is unused on non-unix/non-windows platforms");
        }
        let mut file = std::fs::File::open(path).map_err(StreamError::Io)?;
        let mut prefix = [0u8; HEADER_LEN_PREFIX_BYTES];
        file.read_exact(&mut prefix).map_err(StreamError::Io)?;
        let header_len_u64 = u64::from_le_bytes(prefix);
        let header_len = match usize::try_from(header_len_u64) {
            Ok(len) if len <= flm_safetensors::MAX_HEADER_BYTES => len,
            _ => {
                return Err(StreamError::Core(flm_common::Error::Header(
                    ERR_HEADER_READ_FAILED.to_owned(),
                )));
            }
        };
        let total_header_bytes =
            HEADER_LEN_PREFIX_BYTES
                .checked_add(header_len)
                .ok_or_else(|| {
                    StreamError::Core(flm_common::Error::Header(ERR_HEADER_READ_FAILED.to_owned()))
                })?;
        if file_size < total_header_bytes as u64 {
            return Err(StreamError::Core(flm_common::Error::Header(
                ERR_FILE_SMALLER_THAN_HEADER.to_owned(),
            )));
        }
        let mut header_buf = vec![0u8; total_header_bytes];
        if let Some(prefix_slice) = header_buf.get_mut(..HEADER_LEN_PREFIX_BYTES) {
            prefix_slice.copy_from_slice(&prefix);
        }
        if let Some(body_slice) = header_buf.get_mut(HEADER_LEN_PREFIX_BYTES..) {
            file.read_exact(body_slice).map_err(StreamError::Io)?;
        }
        let header = flm_safetensors::Header::parse_with_u64_len(&header_buf, file_size)
            .map_err(StreamError::Core)?;
        Ok(DirectIoShard {
            path: path.to_path_buf(),
            file_size,
            virtual_base,
            file: std::sync::Mutex::new(file),
            mode: DirectIoMode::FallbackPread,
            header,
        })
    }

    fn open_single_shard(
        path: &Path,
        virtual_base: u64,
        forced_mode: Option<DirectIoMode>,
    ) -> Result<DirectIoShard> {
        let metadata = std::fs::metadata(path).map_err(StreamError::Io)?;
        let file_size = metadata.len();
        if file_size < HEADER_LEN_PREFIX_BYTES as u64 {
            return Err(StreamError::Core(flm_common::Error::Header(
                ERR_FILE_TOO_SMALL.to_owned(),
            )));
        }

        #[cfg(any(unix, windows))]
        {
            let standard_file = std::fs::File::open(path).map_err(StreamError::Io)?;
            let (header, audit) = Self::parse_and_audit_header(&standard_file, file_size)?;
            let is_aligned = audit.unaligned_tensors == 0 && audit.total_tensors > 0;
            let mut resolved_mode = DirectIoMode::Direct;

            if let Some(mode) = forced_mode {
                resolved_mode = mode;
            } else if !is_aligned {
                tracing::warn!(
                    path = %path.display(),
                    unaligned = audit.unaligned_tensors,
                    total = audit.total_tensors,
                    "Safetensors shard has unaligned tensor offsets; DirectIo falling back to pread"
                );
                resolved_mode = DirectIoMode::FallbackPread;
            }

            #[cfg(any(target_os = "linux", target_os = "android"))]
            let (direct_file, resolved_mode) = if resolved_mode == DirectIoMode::Direct {
                Self::open_linux_direct(path)
            } else {
                (None, resolved_mode)
            };

            #[cfg(windows)]
            let (direct_file, resolved_mode) = if resolved_mode == DirectIoMode::Direct {
                Self::open_windows_direct(path)
            } else {
                (None, resolved_mode)
            };

            #[cfg(not(any(target_os = "linux", target_os = "android", windows)))]
            let direct_file: Option<std::fs::File> = None;

            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let resolved_mode = if resolved_mode == DirectIoMode::Direct {
                Self::enable_macos_nocache(path, &standard_file)
            } else {
                resolved_mode
            };

            Ok(DirectIoShard {
                path: path.to_path_buf(),
                file_size,
                virtual_base,
                direct_file,
                standard_file,
                mode: resolved_mode,
                header,
            })
        }

        #[cfg(not(any(unix, windows)))]
        {
            Self::open_shard_non_unix_windows(path, file_size, virtual_base, forced_mode)
        }
    }

    fn open_shards_internal(
        root_path: &Path,
        shard_paths: &[PathBuf],
        forced_mode: Option<DirectIoMode>,
        explicit_quant: Option<QuantScheme>,
    ) -> Result<Self> {
        if shard_paths.is_empty() {
            return Err(StreamError::Core(flm_common::Error::Header(
                ERR_FILE_TOO_SMALL.to_owned(),
            )));
        }
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut total_file_size = 0u64;
        for shard_path in shard_paths {
            let shard = Self::open_single_shard(shard_path, total_file_size, forced_mode)?;
            total_file_size = total_file_size.saturating_add(shard.file_size);
            shards.push(shard);
        }
        let aggregate_mode = if shards
            .iter()
            .all(|shard| shard.mode == DirectIoMode::Direct)
        {
            DirectIoMode::Direct
        } else {
            DirectIoMode::FallbackPread
        };
        let (naming, layout, tensor_to_shard, packed_layer_tensors) =
            resolve_shards_layout(&shards);
        let quant = explicit_quant
            .unwrap_or_else(|| derive_quant_scheme_from_shards(&shards, &tensor_to_shard));
        let mut shard_iter = shards.into_iter();
        let primary_shard = shard_iter.next().ok_or_else(|| {
            StreamError::Core(flm_common::Error::Header(ERR_FILE_TOO_SMALL.to_owned()))
        })?;
        let extra_shards: Box<[DirectIoShard]> = shard_iter.collect();
        #[cfg(any(unix, windows))]
        let bounce_pool = BouncePagePool::new()?;

        Ok(Self {
            path: root_path.to_path_buf(),
            total_file_size,
            primary_shard,
            extra_shards,
            tensor_to_shard,
            mode: aggregate_mode,
            naming,
            layout,
            quant,
            packed_layer_tensors,
            #[cfg(any(unix, windows))]
            bounce_pool,
        })
    }

    #[inline]
    fn shard_at(&self, shard: ShardIdx) -> Option<&DirectIoShard> {
        match shard.get() {
            0 => Some(&self.primary_shard),
            idx => self.extra_shards.get(idx - 1),
        }
    }

    fn iter_shards(&self) -> impl Iterator<Item = &DirectIoShard> {
        std::iter::once(&self.primary_shard).chain(self.extra_shards.iter())
    }

    /// Returns the active operating mode (`Direct` when every shard uses Direct I/O, else `FallbackPread`).
    #[must_use]
    pub const fn mode(&self) -> DirectIoMode {
        self.mode
    }

    /// Number of open safetensors shard files managed by this reader (`>= 1`, `L180.D`).
    #[must_use]
    pub const fn shard_count(&self) -> usize {
        1 + self.extra_shards.len()
    }

    /// Returns the operating mode of `shard`, or `None` if `shard` is out of range (`L180.D`).
    #[must_use]
    pub fn shard_mode(&self, shard: ShardIdx) -> Option<DirectIoMode> {
        self.shard_at(shard).map(|s| s.mode)
    }

    /// Returns the byte length of `shard`, or `None` if `shard` is out of range (`L180.D`).
    #[must_use]
    pub fn shard_file_size(&self, shard: ShardIdx) -> Option<u64> {
        self.shard_at(shard).map(|s| s.file_size)
    }

    /// Returns the filesystem path of `shard`, or `None` if `shard` is out of range (`L180.D`).
    #[must_use]
    pub fn shard_path(&self, shard: ShardIdx) -> Option<&Path> {
        self.shard_at(shard).map(|s| s.path.as_path())
    }

    /// Returns the raw file descriptor and byte length `(fd, file_len)` backing `shard` (`L180.D`).
    #[cfg(unix)]
    #[must_use]
    pub fn shard_fd_and_len(&self, shard: ShardIdx) -> Option<(std::os::fd::RawFd, u64)> {
        use std::os::fd::AsRawFd;
        let entry = self.shard_at(shard)?;
        let fd = entry
            .direct_file
            .as_ref()
            .map_or_else(|| entry.standard_file.as_raw_fd(), AsRawFd::as_raw_fd);
        Some((fd, entry.file_size))
    }

    /// Returns the parsed [`flm_safetensors::Header`] for `shard` (`L180.D`).
    #[must_use]
    pub fn shard_header(&self, shard: ShardIdx) -> Option<&flm_safetensors::Header> {
        self.shard_at(shard).map(|s| &s.header)
    }

    /// Returns the [`ShardIdx`] owning tensor `name`, if present (`L180.D`).
    #[must_use]
    pub fn tensor_shard(&self, name: &str) -> Option<ShardIdx> {
        self.tensor_to_shard.get(name).copied()
    }

    /// Path to the checkpoint file, index, or directory passed when opening this reader.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Combined byte size across all safetensors shards managed by this reader.
    #[must_use]
    pub const fn file_size(&self) -> u64 {
        self.total_file_size
    }

    /// Parsed safetensors [`flm_safetensors::Header`] of shard `0`.
    #[must_use]
    pub const fn header(&self) -> &flm_safetensors::Header {
        &self.primary_shard.header
    }

    /// Detected tensor naming convention.
    #[must_use]
    pub const fn naming(&self) -> &NamingScheme {
        &self.naming
    }

    /// Physical expert layout (`Stacked`, `PerExpert`, or `ContiguousBundle`).
    #[must_use]
    pub const fn layout(&self) -> ExpertLayout {
        self.layout
    }

    /// Quantization scheme.
    #[must_use]
    pub const fn quant(&self) -> QuantScheme {
        self.quant
    }

    /// Retrieve 64-bit metadata descriptor for a named tensor across any shard.
    #[must_use]
    pub fn tensor_info(&self, name: &str) -> Option<&flm_safetensors::TensorInfo> {
        let shard_id = *self.tensor_to_shard.get(name)?;
        self.shard_at(shard_id)?.header.tensor_infos.get(name)
    }

    /// Audit 4096-byte alignment of all tensor offsets across every shard in the checkpoint.
    #[must_use]
    pub fn audit_alignment(&self) -> SafetensorsAlignmentAudit {
        let mut abs_offsets = Vec::new();
        for shard in self.iter_shards() {
            for info in shard.header.tensor_infos.values() {
                let abs_u64 = shard
                    .header
                    .payload_base_u64
                    .saturating_add(info.data_offsets.0);
                match usize::try_from(abs_u64) {
                    Ok(v) => abs_offsets.push(v),
                    Err(err) => {
                        tracing::debug!(
                            abs_u64,
                            error = %err,
                            "offset exceeds usize::MAX in direct_io audit; skipping"
                        );
                    }
                }
            }
        }
        crate::eval::audit_offset_alignment(&abs_offsets, PAGE_ALIGNMENT)
    }

    /// Streams an offset-aligned range through a single pre-allocated 4 KiB anonymous bounce page
    /// when `buf` lives in an unpinnable GPU `vkMapMemory` (`VM_PFNMAP`/`VM_IO`) VMA, preserving
    /// full `O_DIRECT` OS page-cache bypass and zero steady-state heap allocations (`L180.D`).
    #[cfg(any(unix, windows))]
    fn read_aligned_offset_via_bounce_pages(
        &self,
        shard: &DirectIoShard,
        direct_file: &std::fs::File,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<Option<u64>> {
        let mut bounce = self.bounce_pool.checkout()?;
        let Some(bounce_slice) = bounce.page_slice_mut() else {
            return Ok(None);
        };
        let page_mask = PAGE_ALIGNMENT - 1;
        let full_len = buf.len() & !page_mask;
        let mut cur = 0usize;
        while cur < full_len {
            let page_off = offset.saturating_add(cur as u64);
            match read_exact_at_file(direct_file, bounce_slice, page_off) {
                Ok(()) => {
                    if let Some(dst) = buf.get_mut(cur..cur + PAGE_ALIGNMENT) {
                        dst.copy_from_slice(bounce_slice);
                    }
                }
                Err(err) if is_direct_io_invalid_arg(&err) => return Ok(None),
                Err(err) => return Err(StreamError::Io(err)),
            }
            cur += PAGE_ALIGNMENT;
        }
        let mut direct_bytes = full_len as u64;
        let tail_len = buf.len() - full_len;
        if tail_len > 0 {
            let tail_off = offset.saturating_add(full_len as u64);
            let mut copied = false;
            match read_at_once_file(direct_file, bounce_slice, tail_off) {
                Ok(read_n) if read_n >= tail_len => {
                    if let (Some(dst), Some(src)) =
                        (buf.get_mut(full_len..), bounce_slice.get(..tail_len))
                    {
                        dst.copy_from_slice(src);
                        copied = true;
                        direct_bytes = direct_bytes.saturating_add(tail_len as u64);
                    }
                }
                Ok(_) => {}
                Err(err) if is_direct_io_invalid_arg(&err) => {}
                Err(err) => return Err(StreamError::Io(err)),
            }
            if !copied && let Some(dst) = buf.get_mut(full_len..) {
                read_exact_at_file(&shard.standard_file, dst, tail_off).map_err(StreamError::Io)?;
            }
        }
        Ok(Some(direct_bytes))
    }

    #[cfg(any(unix, windows))]
    fn read_aligned_prefix_and_bounce_tail(
        &self,
        shard: &DirectIoShard,
        direct_file: &std::fs::File,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<Option<u64>> {
        let page_mask = PAGE_ALIGNMENT - 1;
        let aligned_len = buf.len() & !page_mask;
        if aligned_len > 0
            && let Some(aligned_buf) = buf.get_mut(..aligned_len)
        {
            match read_exact_at_file(direct_file, aligned_buf, offset) {
                Ok(()) => {}
                Err(err) if is_direct_io_unpinnable_buf(&err) => {
                    return self.read_aligned_offset_via_bounce_pages(
                        shard,
                        direct_file,
                        offset,
                        buf,
                    );
                }
                Err(err) if is_direct_io_invalid_arg(&err) => {
                    tracing::debug!(
                        offset,
                        aligned_len,
                        "Direct I/O aligned prefix rejected by kernel; falling back to pread"
                    );
                    return Ok(None);
                }
                Err(err) => return Err(StreamError::Io(err)),
            }
        }
        let mut direct_bytes = aligned_len as u64;
        let tail_len = buf.len() - aligned_len;
        if tail_len > 0 {
            let tail_offset = offset.saturating_add(aligned_len as u64);
            let mut bounce = self.bounce_pool.checkout()?;
            let mut copied_via_direct = false;
            if let Some(bounce_slice) = bounce.page_slice_mut() {
                match read_at_once_file(direct_file, bounce_slice, tail_offset) {
                    Ok(read_n) if read_n >= tail_len => {
                        if let (Some(dest_tail), Some(src_tail)) =
                            (buf.get_mut(aligned_len..), bounce_slice.get(..tail_len))
                        {
                            dest_tail.copy_from_slice(src_tail);
                            copied_via_direct = true;
                            direct_bytes = direct_bytes.saturating_add(tail_len as u64);
                        }
                    }
                    Ok(short_n) => {
                        tracing::debug!(
                            tail_offset,
                            tail_len,
                            short_n,
                            "Short O_DIRECT EOF bounce read; completing tail via standard pread"
                        );
                    }
                    Err(err) if is_direct_io_invalid_arg(&err) => {
                        tracing::debug!(
                            tail_offset,
                            tail_len,
                            "O_DIRECT EOF bounce read rejected with EINVAL; completing tail via standard pread"
                        );
                    }
                    Err(err) => return Err(StreamError::Io(err)),
                }
            }
            if !copied_via_direct && let Some(dest_tail) = buf.get_mut(aligned_len..) {
                read_exact_at_file(&shard.standard_file, dest_tail, tail_offset)
                    .map_err(StreamError::Io)?;
            }
        }
        Ok(Some(direct_bytes))
    }

    #[cfg(any(unix, windows))]
    fn try_read_shard_direct_io(
        &self,
        shard: &DirectIoShard,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<Option<u64>> {
        let is_buf_aligned = (buf.as_ptr() as usize).is_multiple_of(PAGE_ALIGNMENT);
        let is_off_aligned = offset.is_multiple_of(PAGE_ALIGNMENT as u64);
        let is_len_aligned = buf.len().is_multiple_of(PAGE_ALIGNMENT);
        let total_bytes = buf.len() as u64;

        if is_buf_aligned && is_off_aligned && is_len_aligned {
            let target_file = match shard.direct_file.as_ref() {
                Some(f) => f,
                None => &shard.standard_file,
            };
            match read_exact_at_file(target_file, buf, offset) {
                Ok(()) => return Ok(Some(total_bytes)),
                Err(err) if is_direct_io_unpinnable_buf(&err) => {
                    if let Some(ref direct_file) = shard.direct_file {
                        return self.read_aligned_offset_via_bounce_pages(
                            shard,
                            direct_file,
                            offset,
                            buf,
                        );
                    }
                    return Ok(None);
                }
                Err(err) if is_direct_io_invalid_arg(&err) => {
                    tracing::warn!(
                        offset,
                        len = buf.len(),
                        "Direct I/O rejected by kernel; falling back to standard positioned read"
                    );
                    return Ok(None);
                }
                Err(err) => return Err(StreamError::Io(err)),
            }
        }
        if is_buf_aligned
            && is_off_aligned
            && let Some(ref direct_file) = shard.direct_file
        {
            return self.read_aligned_prefix_and_bounce_tail(shard, direct_file, offset, buf);
        }
        if let Some(ref direct_file) = shard.direct_file {
            let window = compute_sector_aligned_window(offset, buf.len(), PAGE_ALIGNMENT);
            if window.aligned_len <= PAGE_ALIGNMENT {
                let mut bounce = self.bounce_pool.checkout()?;
                let end_in_page = window.prefix_skip.saturating_add(buf.len());
                if let Some(bounce_slice) = bounce.page_slice_mut() {
                    match read_at_once_file(direct_file, bounce_slice, window.aligned_offset) {
                        Ok(read_n) if read_n >= end_in_page => {
                            if let Some(slice) = bounce_slice.get(window.prefix_skip..end_in_page) {
                                buf.copy_from_slice(slice);
                                return Ok(Some(total_bytes));
                            }
                        }
                        Ok(_) => {
                            tracing::debug!(
                                offset,
                                len = buf.len(),
                                "Short O_DIRECT bounce-window read near EOF; falling back to standard positioned read"
                            );
                        }
                        Err(err) if is_direct_io_invalid_arg(&err) => {
                            tracing::debug!(
                                offset,
                                len = buf.len(),
                                "Direct I/O bounce page read rejected by kernel; falling back to standard positioned read"
                            );
                        }
                        Err(err) => return Err(StreamError::Io(err)),
                    }
                }
            }
        }
        Ok(None)
    }

    /// Read exact bytes from `shard` at shard-local `offset` into `buf` (`L180.D`).
    ///
    /// # Errors
    /// Returns [`StreamError`] if `shard` or `[offset, offset + buf.len())` is out of bounds or on I/O failure.
    pub fn read_shard_exact_at(&self, shard: ShardIdx, offset: u64, buf: &mut [u8]) -> Result<()> {
        let entry = self.shard_at(shard).ok_or_else(|| {
            StreamError::Core(flm_common::Error::Tensor(ERR_READ_OUT_OF_BOUNDS.to_owned()))
        })?;
        #[cfg(any(unix, windows))]
        {
            self.read_shard_entry_exact_at(entry, offset, buf)
        }
        #[cfg(not(any(unix, windows)))]
        {
            Self::read_shard_entry_exact_at_locked(entry, offset, buf)
        }
    }

    fn validate_shard_read_bounds(entry: &DirectIoShard, offset: u64, len: usize) -> Result<()> {
        let end = offset.checked_add(len as u64).ok_or_else(|| {
            StreamError::Core(flm_common::Error::Tensor(ERR_READ_OUT_OF_BOUNDS.to_owned()))
        })?;
        if end > entry.file_size {
            return Err(StreamError::Core(flm_common::Error::Tensor(
                ERR_READ_OUT_OF_BOUNDS.to_owned(),
            )));
        }
        Ok(())
    }

    #[cfg(any(unix, windows))]
    fn read_shard_entry_exact_at(
        &self,
        entry: &DirectIoShard,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        Self::validate_shard_read_bounds(entry, offset, buf.len())?;
        let started = std::time::Instant::now();
        let bytes = buf.len() as u64;
        if entry.mode == DirectIoMode::Direct
            && let Some(direct_bytes) = self.try_read_shard_direct_io(entry, offset, buf)?
        {
            let elapsed = started.elapsed();
            if direct_bytes > 0 {
                flm_safetensors::pread_stats::record_weight_read(false, direct_bytes, elapsed);
            }
            let cached_tail = bytes.saturating_sub(direct_bytes);
            if cached_tail > 0 {
                flm_safetensors::pread_stats::record_weight_read(
                    true,
                    cached_tail,
                    std::time::Duration::ZERO,
                );
            }
            return Ok(());
        }
        read_exact_at_file(&entry.standard_file, buf, offset).map_err(StreamError::Io)?;
        flm_safetensors::pread_stats::record_weight_read(true, bytes, started.elapsed());
        Ok(())
    }

    #[cfg(not(any(unix, windows)))]
    fn read_shard_entry_exact_at_locked(
        entry: &DirectIoShard,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        if buf.is_empty() {
            return Ok(());
        }
        Self::validate_shard_read_bounds(entry, offset, buf.len())?;
        let mut file = entry
            .file
            .lock()
            .map_err(|err| StreamError::IoTask(format!("File lock poisoned: {err}")))?;
        file.seek(SeekFrom::Start(offset))
            .map_err(StreamError::Io)?;
        file.read_exact(buf).map_err(StreamError::Io)
    }

    /// Read exact bytes at `offset` (shard-local for single-shard readers; virtual concatenated
    /// offset across shards for multi-shard readers) into `buf`.
    ///
    /// # Errors
    /// Returns [`StreamError`] on out of bounds or read failure.
    pub fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.extra_shards.is_empty() {
            #[cfg(any(unix, windows))]
            {
                return self.read_shard_entry_exact_at(&self.primary_shard, offset, buf);
            }
            #[cfg(not(any(unix, windows)))]
            {
                return Self::read_shard_entry_exact_at_locked(&self.primary_shard, offset, buf);
            }
        }
        let end = offset.checked_add(buf.len() as u64).ok_or_else(|| {
            StreamError::Core(flm_common::Error::Tensor(ERR_READ_OUT_OF_BOUNDS.to_owned()))
        })?;
        if end > self.total_file_size {
            return Err(StreamError::Core(flm_common::Error::Tensor(
                ERR_READ_OUT_OF_BOUNDS.to_owned(),
            )));
        }
        let mut cursor = offset;
        let mut written = 0usize;
        for entry in self.iter_shards() {
            if written >= buf.len() {
                break;
            }
            let shard_end = entry.virtual_base.saturating_add(entry.file_size);
            if cursor >= shard_end {
                continue;
            }
            let local_off = cursor.saturating_sub(entry.virtual_base);
            let avail_u64 = entry.file_size.saturating_sub(local_off);
            let rem = buf.len() - written;
            let take = match usize::try_from(avail_u64.min(rem as u64)) {
                Ok(val) => val,
                Err(_overflow) => rem,
            };
            if let Some(dst) = buf.get_mut(written..written + take) {
                #[cfg(any(unix, windows))]
                self.read_shard_entry_exact_at(entry, local_off, dst)?;
                #[cfg(not(any(unix, windows)))]
                Self::read_shard_entry_exact_at_locked(entry, local_off, dst)?;
            }
            written += take;
            cursor = cursor.saturating_add(take as u64);
        }
        if written != buf.len() {
            return Err(StreamError::Core(flm_common::Error::Tensor(
                ERR_READ_OUT_OF_BOUNDS.to_owned(),
            )));
        }
        Ok(())
    }

    /// Read `len` bytes starting at `offset` into a freshly allocated [`AlignedPageBuffer`].
    ///
    /// # Errors
    /// Returns [`StreamError`] on allocation failure or read error.
    pub fn read_into_aligned_buffer(&self, offset: u64, len: usize) -> Result<AlignedPageBuffer> {
        let mut buffer = AlignedPageBuffer::new(len)?;
        self.read_exact_at(offset, buffer.as_mut_slice())?;
        Ok(buffer)
    }
}

impl flm_safetensors::ByteSource for DirectIoReader {
    fn len(&self) -> u64 {
        self.total_file_size
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
        self.read_exact_at(offset, buf).map_err(|err| match err {
            StreamError::Core(core) => core,
            StreamError::Io(io_err) => flm_common::Error::Io(io_err),
            other => flm_common::Error::Compute(other.to_string()),
        })
    }

    fn advise(
        &self,
        _range: Range<usize>,
        _advice: flm_safetensors::Advice,
    ) -> flm_common::Result<()> {
        Ok(())
    }

    fn warm(&self, _range: Range<usize>) {}
}

impl std::fmt::Debug for DirectIoReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectIoReader")
            .field("path", &self.path)
            .field("shard_count", &self.shard_count())
            .field("total_file_size", &self.total_file_size)
            .field("mode", &self.mode)
            .field("layout", &self.layout)
            .field("naming", &self.naming)
            .finish_non_exhaustive()
    }
}
