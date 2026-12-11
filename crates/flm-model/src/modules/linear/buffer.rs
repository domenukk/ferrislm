//! Backing storage [`QuantBuffer`] for quantized weight, scale, and bias tensors.

use std::{
    mem::{align_of, size_of},
    ops::Range,
    sync::{Arc, OnceLock, Weak},
};

use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::tile::RepackedTiles;

const ERR_RANGE_OUT_OF_BOUNDS: &str = "SafeTensors byte range out of bounds";
const ERR_DEVICE_UPLOADED_BYTES: &str =
    "QuantBuffer::try_as_bytes called on GPU-only DeviceUploaded buffer";
const ERR_DEVICE_UPLOADED_COPY: &str = "copy_bytes_into called on DeviceUploaded QuantBuffer";
const ERR_AS_BYTES_FAILED: &str = "QuantBuffer::as_bytes failed";
const ERR_SLICE_FALLBACK_PREAD: &str =
    "zero-copy slice unavailable; reading tensor range via read_exact_at_u64";
const ERR_ADVISE_ARCHIVE: &str = "Advisory DontNeed on SafeTensors archive returned warning";
const ERR_ADVISE_WILLNEED: &str = "Advisory WillNeed on SafeTensors byte range returned warning";
const ERR_ADVISE_DONTNEED: &str = "Advisory DontNeed on SafeTensors byte range returned warning";
const ERR_F32_SLICE_PREAD: &str =
    "zero-copy F32 slice unavailable; reading tensor range via read_exact_at_u64";
const LOG_UNMAPPED_SLICE: &str = "SafeTensors source range is not memory-mapped";
const DEBUG_OWNED: &str = "Owned";
const DEBUG_DEVICE_UPLOADED: &str = "DeviceUploaded";
const DEBUG_ZERO_COPY: &str = "ZeroCopy";
const DEBUG_REPACKED_TILE: &str = "RepackedTile4x8";
const DEBUG_FIELD_LEN: &str = "len";
const DEBUG_FIELD_BYTE_RANGE: &str = "byte_range";
const BF16_PAIR_BYTES: usize = 2;
const F32_CHUNK_BYTES: usize = 4;

/// Backing storage for quantized layer parameters (weights, scales, biases).
///
/// Supports zero-copy slice references into a memory-mapped `SafeTensors` archive,
/// heap-allocated slices, or a lossless [`RepackedTiles`] matrix (`L141.C.1`, `L172.C.1`).
#[derive(Clone)]
pub enum QuantBuffer<T> {
    /// Heap-allocated owned slice of elements.
    Owned(Arc<[T]>),
    /// Tensor already uploaded to `device_weights` on GPU (`0` host `RssAnon` bytes retained).
    DeviceUploaded {
        /// Logical element count preserved for shape/extent validation.
        len: usize,
    },
    /// Zero-copy byte range into a mapped `SafeTensors` file.
    ZeroCopy {
        /// Shared handle to the mapped archive.
        source: Arc<SafeTensors>,
        /// 64-bit byte offset range of this tensor within the mapped or virtual sharded archive.
        byte_range: Range<u64>,
        /// Whether the source bytes are IEEE-754 `f16` that convert to `bf16` on read (`L170.B.1`).
        f16_source: bool,
        /// Lazy fallback slice initialized only if `as_slice` is called on an unaligned or `f16` byte range.
        fallback: Arc<OnceLock<Arc<[T]>>>,
    },
    /// Resident projection repacked into a [`RepackedTiles`] matrix (`L141.C.1`, `L172.C.1`).
    ///
    /// Replaces the row-major buffer in place so both copies are never retained simultaneously.
    RepackedTile4x8 {
        /// Shared tile matrix.
        tile: Arc<RepackedTiles>,
        /// Monotonic unique tile identifier (`AtomicU64`, ABA-free).
        tile_id: u64,
        /// Optional weak handle to the compute device owning `QuantLinear::device_weights`.
        device_ctx: Option<Weak<dyn ComputeDevice>>,
        /// Logical element count in the unpacked representation.
        len: usize,
        /// Lazy unpack function used only by cold paths that request a row-major `&[T]`.
        unpack_fn: fn(&RepackedTiles, u64) -> Arc<[T]>,
        /// Lazy unpacked fallback slice.
        fallback: Arc<OnceLock<Arc<[T]>>>,
    },
}

impl<T: std::fmt::Debug> std::fmt::Debug for QuantBuffer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Owned(slice) => f.debug_tuple(DEBUG_OWNED).field(&slice.len()).finish(),
            Self::DeviceUploaded { len } => f
                .debug_struct(DEBUG_DEVICE_UPLOADED)
                .field(DEBUG_FIELD_LEN, len)
                .finish(),
            Self::ZeroCopy { byte_range, .. } => f
                .debug_struct(DEBUG_ZERO_COPY)
                .field(DEBUG_FIELD_BYTE_RANGE, byte_range)
                .finish(),
            Self::RepackedTile4x8 { len, .. } => f
                .debug_struct(DEBUG_REPACKED_TILE)
                .field(DEBUG_FIELD_LEN, len)
                .finish(),
        }
    }
}

#[inline]
fn convert_f16_bytes_to_bf16_in_place(bytes: &mut [u8]) {
    for pair in bytes.as_chunks_mut::<BF16_PAIR_BYTES>().0 {
        *pair = half::bf16::from_f32(half::f16::from_le_bytes(*pair).to_f32()).to_le_bytes();
    }
}

impl<T: bytemuck::Pod> QuantBuffer<T> {
    /// Return the raw byte slice backing this buffer without alignment casting.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match self.try_as_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::error!(error = %err, "{ERR_AS_BYTES_FAILED}");
                &[]
            }
        }
    }

    /// Return the raw byte slice backing this buffer, propagating zero-copy slice and
    /// positional-read failures instead of masking them as `&[]` (`L165.E.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Tensor`] if the underlying source fails to yield `byte_range`.
    pub fn try_as_bytes(&self) -> flm_common::Result<&[u8]> {
        match self {
            Self::Owned(slice) => Ok(bytemuck::cast_slice(slice.as_ref())),
            Self::DeviceUploaded { .. } => Err(flm_common::Error::Tensor(
                ERR_DEVICE_UPLOADED_BYTES.to_owned(),
            )),
            Self::ZeroCopy {
                source,
                byte_range,
                f16_source,
                fallback,
            } => {
                if let Some(fb) = fallback.get() {
                    return Ok(bytemuck::cast_slice(fb.as_ref()));
                }
                if *f16_source {
                    let fb = Self::materialize_zero_copy_fallback(
                        source, byte_range, true, fallback, None,
                    )?;
                    return Ok(bytemuck::cast_slice(fb));
                }
                match source.source().slice_u64(byte_range.clone()) {
                    Ok(bytes) => Ok(bytes),
                    Err(slice_err) => {
                        let fb = Self::materialize_zero_copy_fallback(
                            source,
                            byte_range,
                            false,
                            fallback,
                            Some(&slice_err),
                        )?;
                        Ok(bytemuck::cast_slice(fb))
                    }
                }
            }
            Self::RepackedTile4x8 { .. } => Ok(bytemuck::cast_slice(self.as_slice())),
        }
    }

    /// Returns `true` when the backing source is already resident in memory (owned or `mmap`).
    #[must_use]
    pub fn is_mapped(&self) -> bool {
        match self {
            Self::Owned(_) | Self::DeviceUploaded { .. } | Self::RepackedTile4x8 { .. } => true,
            Self::ZeroCopy {
                source, byte_range, ..
            } => match source.source().slice_u64(byte_range.clone()) {
                Ok(_mapped) => true,
                Err(err) => {
                    tracing::debug!(error = %err, ?byte_range, "{LOG_UNMAPPED_SLICE}");
                    false
                }
            },
        }
    }

    /// Returns `true` when backed by raw IEEE-754 `f16` bytes in a `SafeTensors` archive.
    #[must_use]
    pub const fn is_f16_source(&self) -> bool {
        matches!(
            self,
            Self::ZeroCopy {
                f16_source: true,
                ..
            }
        )
    }

    /// Copy raw source bytes at `rel_byte_offset` directly into `dst` without `f16 -> bf16`
    /// conversion or `fallback` materialization when backed by `Self::ZeroCopy`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Tensor`] if the sub-range is out of bounds or source I/O fails.
    pub fn copy_raw_zero_copy_bytes(
        &self,
        rel_byte_offset: usize,
        dst: &mut [u8],
    ) -> flm_common::Result<bool> {
        let Self::ZeroCopy {
            source, byte_range, ..
        } = self
        else {
            return Ok(false);
        };
        let sub_start = byte_range.start.saturating_add(rel_byte_offset as u64);
        let sub_end = sub_start.saturating_add(dst.len() as u64);
        if sub_end > byte_range.end {
            return Err(flm_common::Error::Tensor(
                ERR_RANGE_OUT_OF_BOUNDS.to_owned(),
            ));
        }
        match source.source().slice_u64(sub_start..sub_end) {
            Ok(bytes) => dst.copy_from_slice(bytes),
            Err(slice_err) => {
                tracing::debug!(error = %slice_err, "{ERR_SLICE_FALLBACK_PREAD}");
                source.source().read_exact_at_u64(sub_start, dst)?;
            }
        }
        Ok(true)
    }

    /// Borrow the underlying [`SafeTensors`] archive and 64-bit byte range when zero-copy backed
    /// without `f16 -> bf16` conversion.
    #[must_use]
    pub fn zero_copy_safetensors_range(&self) -> Option<(&Arc<SafeTensors>, Range<u64>)> {
        match self {
            Self::ZeroCopy {
                source,
                byte_range,
                f16_source: false,
                ..
            } => Some((source, byte_range.clone())),
            Self::Owned(_)
            | Self::DeviceUploaded { .. }
            | Self::ZeroCopy {
                f16_source: true, ..
            }
            | Self::RepackedTile4x8 { .. } => None,
        }
    }

    /// Borrow the raw bytes of this buffer for the duration of `f` without populating `self.fallback`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Tensor`] if reading from the underlying source fails.
    pub fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> flm_common::Result<R> {
        match self {
            Self::Owned(slice) => Ok(f(bytemuck::cast_slice(slice.as_ref()))),
            Self::DeviceUploaded { .. } => Err(flm_common::Error::Tensor(
                ERR_DEVICE_UPLOADED_BYTES.to_owned(),
            )),
            Self::ZeroCopy {
                source,
                byte_range,
                f16_source,
                fallback,
            } => {
                if let Some(fb) = fallback.get() {
                    return Ok(f(bytemuck::cast_slice(fb.as_ref())));
                }
                if !*f16_source && let Ok(bytes) = source.source().slice_u64(byte_range.clone()) {
                    return Ok(f(bytes));
                }
                let byte_len_u64 = byte_range.end.saturating_sub(byte_range.start);
                let byte_len = usize::try_from(byte_len_u64).map_err(|err| {
                    flm_common::Error::Tensor(format!(
                        "QuantBuffer::with_bytes tensor length {byte_len_u64} exceeds usize: {err}"
                    ))
                })?;
                let mut transient = vec![0u8; byte_len];
                self.copy_bytes_into(&mut transient)?;
                Ok(f(&transient))
            }
            Self::RepackedTile4x8 { .. } => Ok(f(bytemuck::cast_slice(self.as_slice()))),
        }
    }

    /// Copy the raw bytes of this buffer directly into `dst` without populating `self.fallback`
    /// or allocating an intermediate buffer when backed by [`flm_safetensors::FilePreadSource`] (`L170.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Tensor`] if `dst.len()` does not match the buffer byte length
    /// or if reading from the underlying source fails.
    pub fn copy_bytes_into(&self, dst: &mut [u8]) -> flm_common::Result<()> {
        match self {
            Self::Owned(slice) => {
                let src: &[u8] = bytemuck::cast_slice(slice.as_ref());
                if dst.len() != src.len() {
                    return Err(flm_common::Error::Tensor(format!(
                        "copy_bytes_into length mismatch: dst {} vs src {}",
                        dst.len(),
                        src.len()
                    )));
                }
                dst.copy_from_slice(src);
                Ok(())
            }
            Self::DeviceUploaded { .. } => Err(flm_common::Error::Tensor(
                ERR_DEVICE_UPLOADED_COPY.to_owned(),
            )),
            Self::ZeroCopy {
                source,
                byte_range,
                f16_source,
                fallback,
            } => {
                let byte_len_u64 = byte_range.end.saturating_sub(byte_range.start);
                if dst.len() as u64 != byte_len_u64 {
                    return Err(flm_common::Error::Tensor(format!(
                        "copy_bytes_into length mismatch: dst {} vs range {byte_len_u64}",
                        dst.len()
                    )));
                }
                if let Some(fb) = fallback.get() {
                    dst.copy_from_slice(bytemuck::cast_slice(fb.as_ref()));
                    return Ok(());
                }
                match source.source().slice_u64(byte_range.clone()) {
                    Ok(bytes) => dst.copy_from_slice(bytes),
                    Err(slice_err) => {
                        tracing::debug!(error = %slice_err, "{ERR_SLICE_FALLBACK_PREAD}");
                        source.source().read_exact_at_u64(byte_range.start, dst)?;
                    }
                }
                if *f16_source {
                    convert_f16_bytes_to_bf16_in_place(dst);
                }
                Ok(())
            }
            Self::RepackedTile4x8 { .. } => {
                let src: &[u8] = bytemuck::cast_slice(self.as_slice());
                if dst.len() != src.len() {
                    return Err(flm_common::Error::Tensor(format!(
                        "copy_bytes_into length mismatch: dst {} vs repacked {}",
                        dst.len(),
                        src.len()
                    )));
                }
                dst.copy_from_slice(src);
                Ok(())
            }
        }
    }

    /// Copy a sub-range of elements `elem_range` into `dst` without materializing the full
    /// tensor into `self.fallback` when backed by a non-mapped source (`L170.B.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Tensor`] if `elem_range` is out of bounds or reading fails.
    pub fn copy_elem_range(
        &self,
        elem_range: Range<usize>,
        dst: &mut [T],
    ) -> flm_common::Result<()> {
        let req_elems = elem_range.end.saturating_sub(elem_range.start);
        if elem_range.start > elem_range.end
            || dst.len() != req_elems
            || elem_range.end > self.len()
        {
            return Err(flm_common::Error::Tensor(format!(
                "copy_elem_range {elem_range:?} out of bounds for len {} (dst len {})",
                self.len(),
                dst.len()
            )));
        }
        if let Self::ZeroCopy {
            source,
            byte_range,
            f16_source,
            fallback,
        } = self
            && fallback.get().is_none()
            && (*f16_source || source.source().slice_u64(byte_range.clone()).is_err())
        {
            let elem_bytes = size_of::<T>() as u64;
            let byte_offset = byte_range
                .start
                .saturating_add((elem_range.start as u64).saturating_mul(elem_bytes));
            let dst_bytes = bytemuck::cast_slice_mut(dst);
            let sub_end = byte_offset.saturating_add(dst_bytes.len() as u64);
            match source.source().slice_u64(byte_offset..sub_end) {
                Ok(src_bytes) => dst_bytes.copy_from_slice(src_bytes),
                Err(slice_err) => {
                    tracing::debug!(error = %slice_err, "{ERR_SLICE_FALLBACK_PREAD}");
                    source.source().read_exact_at_u64(byte_offset, dst_bytes)?;
                }
            }
            if *f16_source {
                convert_f16_bytes_to_bf16_in_place(dst_bytes);
            }
            return Ok(());
        }
        let slice = self.as_slice().get(elem_range.clone()).ok_or_else(|| {
            flm_common::Error::Tensor(format!(
                "copy_elem_range {elem_range:?} slice out of bounds"
            ))
        })?;
        dst.copy_from_slice(slice);
        Ok(())
    }

    /// Return the buffer contents as a contiguous slice of `T`.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Owned(slice) => slice,
            Self::DeviceUploaded { .. } => &[],
            Self::ZeroCopy {
                source,
                byte_range,
                f16_source,
                fallback,
            } => {
                if let Some(fb) = fallback.get() {
                    return fb.as_ref();
                }
                if *f16_source {
                    return match Self::materialize_zero_copy_fallback(
                        source, byte_range, true, fallback, None,
                    ) {
                        Ok(slice) => slice,
                        Err(err) => {
                            tracing::error!(error = %err, range = ?byte_range, "QuantBuffer::as_slice f16 conversion failed");
                            &[]
                        }
                    };
                }
                let bytes = match source.source().slice_u64(byte_range.clone()) {
                    Ok(bytes) => bytes,
                    Err(slice_err) => {
                        return match Self::materialize_zero_copy_fallback(
                            source,
                            byte_range,
                            false,
                            fallback,
                            Some(&slice_err),
                        ) {
                            Ok(slice) => slice,
                            Err(err) => {
                                tracing::error!(error = %err, range = ?byte_range, "QuantBuffer::as_slice pread materialization failed");
                                &[]
                            }
                        };
                    }
                };
                match bytemuck::try_cast_slice(bytes) {
                    Ok(slice) => slice,
                    Err(cast_err) => {
                        tracing::debug!(
                            align_required = align_of::<T>(),
                            byte_len = bytes.len(),
                            reason = %cast_err,
                            "SafeTensors slice unaligned for element type; caching aligned copy"
                        );
                        let aligned = fallback.get_or_init(|| {
                            let elem_size = size_of::<T>().max(1);
                            let count = bytes.len().div_euclid(elem_size);
                            let mut vec = vec![T::zeroed(); count];
                            let dst_bytes = bytemuck::cast_slice_mut(&mut vec);
                            if dst_bytes.len() == bytes.len() {
                                dst_bytes.copy_from_slice(bytes);
                            }
                            vec.into()
                        });
                        aligned.as_ref()
                    }
                }
            }
            Self::RepackedTile4x8 {
                tile,
                tile_id,
                unpack_fn,
                fallback,
                ..
            } => fallback.get_or_init(|| unpack_fn(tile, *tile_id)).as_ref(),
        }
    }

    /// Number of elements of type `T` in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(slice) => slice.len(),
            Self::DeviceUploaded { len } | Self::RepackedTile4x8 { len, .. } => *len,
            Self::ZeroCopy {
                byte_range,
                fallback,
                ..
            } => {
                if let Some(fb) = fallback.get() {
                    fb.len()
                } else {
                    let elem_bytes = (size_of::<T>().max(1)) as u64;
                    let elems_u64 = byte_range
                        .end
                        .saturating_sub(byte_range.start)
                        .div_euclid(elem_bytes);
                    match usize::try_from(elems_u64) {
                        Ok(n) => n,
                        Err(err) => {
                            tracing::error!(error = %err, ?byte_range, "QuantBuffer::len element count overflow");
                            0
                        }
                    }
                }
            }
        }
    }

    /// Byte length of the buffer (`self.len() * size_of::<T>()`).
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.len().saturating_mul(size_of::<T>())
    }

    /// Returns `true` if the buffer contains no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if a heap fallback slice has been materialized.
    #[must_use]
    pub fn has_fallback(&self) -> bool {
        match self {
            Self::ZeroCopy { fallback, .. } | Self::RepackedTile4x8 { fallback, .. } => {
                fallback.get().is_some()
            }
            Self::Owned(_) | Self::DeviceUploaded { .. } => false,
        }
    }

    /// Create an empty buffer.
    #[must_use]
    pub fn empty() -> Self {
        Self::Owned(Arc::from([]))
    }

    /// Release OS page-cache frames (`Advice::DontNeed`) for the underlying `SafeTensors` or mapped GGUF tensor.
    pub fn advise_archive_dontneed(&self) {
        match self {
            Self::ZeroCopy { source, .. } => {
                if let Err(err) = source.advise_all(flm_safetensors::Advice::DontNeed) {
                    tracing::debug!(error = %err, "{ERR_ADVISE_ARCHIVE}");
                }
            }
            Self::RepackedTile4x8 { tile, .. } => tile.advise_dontneed(),
            Self::Owned(_) | Self::DeviceUploaded { .. } => {}
        }
    }

    /// Advise the OS page cache (`Advice::WillNeed`) for this tensor's byte range.
    pub fn advise_range_willneed(&self) {
        if let Self::ZeroCopy {
            source, byte_range, ..
        } = self
            && let (Ok(start), Ok(end)) = (
                usize::try_from(byte_range.start),
                usize::try_from(byte_range.end),
            )
            && let Err(err) = source.advise(start..end, flm_safetensors::Advice::WillNeed)
        {
            tracing::debug!(error = %err, "{ERR_ADVISE_WILLNEED}");
        }
    }

    /// Release OS page-table mappings (`Advice::DontNeed`) for this tensor's byte range.
    pub fn advise_range_dontneed(&self) {
        match self {
            Self::ZeroCopy {
                source, byte_range, ..
            } => {
                if let (Ok(start), Ok(end)) = (
                    usize::try_from(byte_range.start),
                    usize::try_from(byte_range.end),
                ) && let Err(err) = source.advise(start..end, flm_safetensors::Advice::DontNeed)
                {
                    tracing::debug!(error = %err, "{ERR_ADVISE_DONTNEED}");
                }
            }
            Self::RepackedTile4x8 { tile, .. } => tile.advise_dontneed(),
            Self::Owned(_) | Self::DeviceUploaded { .. } => {}
        }
    }

    /// Create a zero-copy or streamed buffer from an exact 64-bit byte range of a `SafeTensors` archive.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the range is out of bounds for the archive or its length exceeds `usize`.
    pub fn from_safetensors_range(
        st: &Arc<SafeTensors>,
        byte_range: Range<u64>,
    ) -> flm_common::Result<Self> {
        let total_len = st.source().len_u64();
        if byte_range.start > byte_range.end || byte_range.end > total_len {
            return Err(flm_common::Error::Tensor(
                ERR_RANGE_OUT_OF_BOUNDS.to_owned(),
            ));
        }
        let byte_len_u64 = byte_range.end - byte_range.start;
        usize::try_from(byte_len_u64).map_err(|err| {
            flm_common::Error::Tensor(format!(
                "SafeTensors tensor byte length {byte_len_u64} exceeds usize: {err}"
            ))
        })?;
        Ok(Self::ZeroCopy {
            source: Arc::clone(st),
            byte_range,
            f16_source: false,
            fallback: Arc::new(OnceLock::new()),
        })
    }

    fn materialize_zero_copy_fallback<'a>(
        st: &SafeTensors,
        byte_range: &Range<u64>,
        f16_source: bool,
        fallback: &'a OnceLock<Arc<[T]>>,
        slice_err: Option<&flm_common::Error>,
    ) -> flm_common::Result<&'a [T]> {
        if let Some(fb) = fallback.get() {
            return Ok(fb.as_ref());
        }
        let byte_len_u64 = byte_range.end.saturating_sub(byte_range.start);
        let byte_len = usize::try_from(byte_len_u64).map_err(|err| {
            flm_common::Error::Tensor(format!(
                "tensor byte range {byte_range:?} length {byte_len_u64} exceeds usize: {err}"
            ))
        })?;
        let elem = size_of::<T>().max(1);
        if !byte_len.is_multiple_of(elem) {
            return Err(flm_common::Error::Tensor(format!(
                "tensor byte range {byte_range:?} ({byte_len} B) is not a multiple of element size {elem} \
                 (zero-copy slice error: {slice_err:?})"
            )));
        }
        let mut vec = vec![T::zeroed(); byte_len.div_euclid(elem)];
        let dst_bytes = bytemuck::cast_slice_mut(&mut vec);
        match st.source().slice_u64(byte_range.clone()) {
            Ok(src_bytes) => dst_bytes.copy_from_slice(src_bytes),
            Err(err) => {
                st.source()
                    .read_exact_at_u64(byte_range.start, dst_bytes)
                    .map_err(|read_err| {
                        let first_err = match slice_err {
                            Some(prev) => prev,
                            None => &err,
                        };
                        flm_common::Error::Tensor(format!(
                            "tensor byte range {byte_range:?}: zero-copy slice failed ({first_err}) and \
                             positional read failed ({read_err})"
                        ))
                    })?;
            }
        }
        if f16_source {
            convert_f16_bytes_to_bf16_in_place(dst_bytes);
        }
        Ok(fallback.get_or_init(|| vec.into()).as_ref())
    }

    /// Create a zero-copy buffer from a named tensor in a `SafeTensors` archive.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the named tensor cannot be found.
    pub fn from_safetensors(st: &Arc<SafeTensors>, name: &str) -> flm_common::Result<Self> {
        let range = st.tensor_file_range_u64(name)?;
        Self::from_safetensors_range(st, range)
    }
}

impl QuantBuffer<half::bf16> {
    /// Load a `bf16` buffer from a named tensor, zero-copy when stored as `BF16` and converting
    /// from `F16` or `F32` when stored in another float dtype.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor is missing or has an unsupported dtype.
    pub fn from_safetensors_float(st: &Arc<SafeTensors>, name: &str) -> flm_common::Result<Self> {
        let desc = st.desc(name).ok_or_else(|| {
            flm_common::Error::Tensor(format!("Tensor '{name}' not found in safetensors"))
        })?;
        let range = st.tensor_file_range_u64(name)?;
        Self::from_safetensors_float_range(st, range, desc.dtype)
    }

    /// Load a `bf16` buffer for a single stacked expert row.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the tensor or row is out of bounds or has an unsupported dtype.
    pub fn from_safetensors_float_row(
        st: &Arc<SafeTensors>,
        name: &str,
        row: flm_common::ExpertId,
    ) -> flm_common::Result<Self> {
        let desc = st.desc(name).ok_or_else(|| {
            flm_common::Error::Tensor(format!("Tensor '{name}' not found in safetensors"))
        })?;
        let range = st.row_range_u64(name, row)?;
        Self::from_safetensors_float_range(st, range, desc.dtype)
    }

    /// Load a `bf16` buffer from a 64-bit byte range with the given source `dtype`.
    ///
    /// # Errors
    /// Returns `Error::Tensor` if the range is out of bounds or `dtype` is not a float type.
    pub fn from_safetensors_float_range(
        st: &Arc<SafeTensors>,
        byte_range: Range<u64>,
        dtype: flm_common::DType,
    ) -> flm_common::Result<Self> {
        match dtype {
            flm_common::DType::BF16 => Self::from_safetensors_range(st, byte_range),
            flm_common::DType::F16 => {
                let total_len = st.source().len_u64();
                if byte_range.start > byte_range.end || byte_range.end > total_len {
                    return Err(flm_common::Error::Tensor(
                        ERR_RANGE_OUT_OF_BOUNDS.to_owned(),
                    ));
                }
                let byte_len_u64 = byte_range.end - byte_range.start;
                usize::try_from(byte_len_u64).map_err(|err| {
                    flm_common::Error::Tensor(format!(
                        "SafeTensors F16 tensor byte length {byte_len_u64} exceeds usize: {err}"
                    ))
                })?;
                Ok(Self::ZeroCopy {
                    source: Arc::clone(st),
                    byte_range,
                    f16_source: true,
                    fallback: Arc::new(OnceLock::new()),
                })
            }
            flm_common::DType::F32 => {
                let total_len = st.source().len_u64();
                if byte_range.start > byte_range.end || byte_range.end > total_len {
                    return Err(flm_common::Error::Tensor(
                        ERR_RANGE_OUT_OF_BOUNDS.to_owned(),
                    ));
                }
                let byte_len_u64 = byte_range.end - byte_range.start;
                let byte_len = usize::try_from(byte_len_u64).map_err(|err| {
                    flm_common::Error::Tensor(format!(
                        "SafeTensors F32 tensor byte length {byte_len_u64} exceeds usize: {err}"
                    ))
                })?;
                let convert = |bytes: &[u8]| -> Vec<half::bf16> {
                    bytes
                        .as_chunks::<F32_CHUNK_BYTES>()
                        .0
                        .iter()
                        .map(|&chunk| half::bf16::from_f32(f32::from_le_bytes(chunk)))
                        .collect()
                };
                match st.source().slice_u64(byte_range.clone()) {
                    Ok(bytes) => Ok(Self::Owned(convert(bytes).into())),
                    Err(slice_err) => {
                        tracing::debug!(
                            error = %slice_err,
                            start = byte_range.start,
                            end = byte_range.end,
                            "{ERR_F32_SLICE_PREAD}"
                        );
                        let mut raw = vec![0u8; byte_len];
                        st.source().read_exact_at_u64(byte_range.start, &mut raw)?;
                        Ok(Self::Owned(convert(&raw).into()))
                    }
                }
            }
            other => Err(flm_common::Error::Tensor(format!(
                "Unsupported dtype {other:?} for bf16 quant buffer"
            ))),
        }
    }
}

impl<T: bytemuck::Pod> std::ops::Deref for QuantBuffer<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl<T: bytemuck::Pod> From<Vec<T>> for QuantBuffer<T> {
    fn from(v: Vec<T>) -> Self {
        Self::Owned(v.into())
    }
}
