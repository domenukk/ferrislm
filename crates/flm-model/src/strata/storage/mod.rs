//! Unified `mmap`, `pread` + `DontNeed`, and [`flm_safetensors::ByteSource`] weight store (`L189.A`, `L191.C`).

mod byte_source;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod io_pool;
mod latent_dense;
#[cfg(not(target_arch = "wasm32"))]
mod prefetch;

use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::{fs::File, path::Path};

pub use byte_source::StrataByteSourceStore;
use flm_common::{
    Error, Result,
    memory_budget::{ResolvedStrataResidency, STRATA_LM_HEAD_STREAM_CHUNK_BYTES},
};
use flm_quant::{
    q8_act::BlockQ8_1,
    strata::{
        STRATA_TYPE_BF16, STRATA_TYPE_Q4_0, STRATA_TYPE_Q8_0, dequant_bf16_row_le,
        dequant_q4_0_row_raw, dequant_q8_0_row_raw, gemm_bf16_f32, gemm_q4_0_f32, gemm_q4_0_q8_1,
        gemm_q8_0_f32, gemm_q8_0_q8_1, gemv_bf16_f32, gemv_q4_0_f32, gemv_q4_0_q8_1, gemv_q8_0_f32,
        gemv_q8_0_q8_1, strata_type_row_bytes,
    },
};
use flm_safetensors::ByteSource;
#[cfg(not(target_arch = "wasm32"))]
use flm_safetensors::MmapSource;
#[cfg(not(target_arch = "wasm32"))]
pub use io_pool::LowRamIoPool;
pub use latent_dense::LatentDenseSpec;
#[cfg(not(target_arch = "wasm32"))]
pub use prefetch::DoubleBufferLayerStream;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use prefetch::{
    drop_file_cache_range, fadvise_best_effort, pread_file_exact, require_mapped_bytes,
    should_drop_streamed_page_cache,
};

#[cfg(not(target_arch = "wasm32"))]
use super::num::{sub, sub_mut};
use super::{
    config::{StrataExpertsManifest, StrataGeometry},
    layout::{LayerBytes, LayerLayout, TrunkLayout},
    num::u64_to_usize,
};

/// Coalesce a sorted expert ID slice into contiguous `(first_eid, slot_start, run_count)` spans.
pub(crate) fn coalesce_sorted_expert_runs(sorted_eids: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::with_capacity(sorted_eids.len());
    for (slot, &eid) in sorted_eids.iter().enumerate() {
        if let Some(last) = runs.last_mut()
            && eid == last.0 + last.2
        {
            last.2 += 1;
            continue;
        }
        runs.push((eid, slot, 1));
    }
    runs
}

/// Reusable pre-allocated staging buffers for streamed Strata execution (`0 B` when resident).
#[derive(Debug)]
pub struct StreamStagingBuffers {
    /// Reusable buffer holding one group's `D[l, g]` (`d_group_bytes`).
    pub d_group_buf: Vec<u8>,
    /// Reusable buffer holding one group's `U[l, g]` (`u_group_bytes`).
    pub u_group_buf: Vec<u8>,
    /// Reusable buffer holding `K` routed experts (`top_k * max_blob_bytes`).
    pub experts_buf: Vec<u8>,
    /// Reusable chunk buffer for streaming `output.weight` (`~32 MiB`).
    pub lm_head_chunk: Vec<u8>,
    /// Reusable buffer holding a single `token_embd.weight` row (`~2,720 B`).
    pub emb_row_buf: Vec<u8>,
}

impl StreamStagingBuffers {
    /// Pre-allocate fixed streaming buffers according to what `backend` holds resident vs streamed.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] only if a mapped source unexpectedly fails slice verification.
    pub fn allocate_for_backend(
        backend: &StrataWeightBackend,
        layout: &TrunkLayout,
        du: &LatentDenseSpec,
        experts: &StrataExpertsManifest,
        top_k: usize,
        emb_row_bytes: usize,
        lm_head_row_bytes: usize,
    ) -> Result<Self> {
        let need_du = backend.resident_du_bytes()?.is_none();
        let need_exp = backend.resident_experts_bytes()?.is_none();
        let need_lm = backend.resident_lm_head_bytes(layout)?.is_none();
        let need_emb = !backend.has_resident_skeleton();
        let rows_per_chunk = u64_to_usize(STRATA_LM_HEAD_STREAM_CHUNK_BYTES)
            .div_euclid(lm_head_row_bytes.max(1))
            .max(64)
            .min(layout.output_weight.ne1.max(1));
        Ok(Self {
            d_group_buf: if need_du {
                vec![0u8; du.layer_d_bytes]
            } else {
                Vec::new()
            },
            u_group_buf: if need_du {
                vec![0u8; du.layer_u_bytes]
            } else {
                Vec::new()
            },
            experts_buf: if need_exp {
                vec![0u8; top_k * experts.max_blob_bytes]
            } else {
                Vec::new()
            },
            lm_head_chunk: if need_lm {
                vec![0u8; rows_per_chunk * lm_head_row_bytes]
            } else {
                Vec::new()
            },
            emb_row_buf: if need_emb {
                vec![0u8; emb_row_bytes]
            } else {
                Vec::new()
            },
        })
    }
}

/// Clean file-backed `mmap` residency options for `LowRamStream` (`L189.B`, `L195.C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LowRamPinOptions {
    /// Pin `latent_dense_q{4,8}.bin` as a clean read-only `MmapSource` (`RssFile`).
    pub pin_du_mmap: bool,
    /// Map `output.weight` (`lm_head`) as a clean read-only `MmapSource` (`RssFile`, `0 B` `RssAnon`).
    pub keep_lm_head_resident: bool,
}

/// Backing store for `latent_dense_q{4,8}.bin` in native `LowRamStream` (`L189.B`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub enum LowRamDuStore {
    /// Clean read-only file-backed `mmap` (`RssFile`, reclaimable via `trim_memory`, zero `pread` stalls).
    PinnedMmap(Box<MmapSource>),
    /// Unmapped file handle streamed per active group via `pread` + `fadvise(DontNeed)`.
    StreamedFile(File),
}

/// Unified backing store for `model-skeleton.gguf`, `latent_dense_q{8,4}.bin`, and `experts.bin`.
#[derive(Debug)]
pub enum StrataWeightBackend {
    /// Full memory-mapped desktop fast path.
    #[cfg(not(target_arch = "wasm32"))]
    Resident {
        /// Mapped `model-skeleton.gguf`.
        skeleton: MmapSource,
        /// Mapped `latent_dense_q{8,4}.bin` (`None` on `0`-layer coordinator shards).
        latent_dense: Option<MmapSource>,
        /// Mapped `experts.bin` (`None` on `0`-layer coordinator shards).
        experts: Option<MmapSource>,
    },
    /// Bounded-RAM native streaming path (`pread` + `fadvise(DontNeed)` + double-buffered layers).
    #[cfg(not(target_arch = "wasm32"))]
    LowRamStream {
        /// Unmapped `model-skeleton.gguf` file handle.
        skeleton_file: File,
        /// Optional clean read-only `MmapSource` covering `output.weight` (`(mmap, start, len)`, `L195.C`).
        lm_head_mmap: Option<(Box<MmapSource>, usize, usize)>,
        /// Double-buffered background skeleton layer prefetcher.
        layer_stream: DoubleBufferLayerStream,
        /// Clean file-backed `mmap` (when budget allows) or `pread` handle for `latent_dense_q{4,8}.bin`.
        latent_dense: LowRamDuStore,
        /// Persistent 4-worker `pread` pool for `experts.bin` and active-group `D`/`U` (`L195.C`).
        io_pool: LowRamIoPool,
        /// Unmapped `experts.bin` file handle.
        experts_file: File,
        /// Small resident copy of `output_hc_{norm,down,up}` (`13.1 MB`).
        output_hc_bytes: Vec<u8>,
    },
    /// Platform-agnostic 64-bit [`ByteSource`] store (`wasm32` `OpfsByteSource` or custom `ByteSource`).
    ByteSources(Box<StrataByteSourceStore>),
}

impl StrataWeightBackend {
    /// Open the three binary archives on native filesystems in the resolved residency mode (`L189.A`, `L189.B`).
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Config`], or [`Error::Tensor`] on open/map failure or size mismatch.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(
        residency: ResolvedStrataResidency,
        pins: LowRamPinOptions,
        skeleton_path: &Path,
        du_path: &Path,
        experts_path: &Path,
        layout: &TrunkLayout,
        experts_total_bytes: u64,
    ) -> Result<Self> {
        let exp_meta = std::fs::metadata(experts_path).map_err(Error::Io)?;
        if exp_meta.len() != experts_total_bytes {
            return Err(Error::Config(format!(
                "{}: size {} B != expected {experts_total_bytes} B from native_experts.txt",
                experts_path.display(),
                exp_meta.len()
            )));
        }
        let du_meta_len = std::fs::metadata(du_path).map_err(Error::Io)?.len();
        match residency {
            ResolvedStrataResidency::ResidentFast => {
                #[cfg(unix)]
                for (p, non_empty) in [
                    (skeleton_path, true),
                    (du_path, du_meta_len > 0),
                    (experts_path, experts_total_bytes > 0),
                ] {
                    if !non_empty {
                        continue;
                    }
                    match File::open(p) {
                        Ok(f) => fadvise_best_effort(
                            &f,
                            0,
                            None,
                            flm_safetensors::Advice::WillNeed,
                            "resident strata pack",
                        ),
                        Err(err) => {
                            tracing::debug!(path = %p.display(), error = %err, "pre-open for WillNeed failed");
                        }
                    }
                }
                let skeleton = MmapSource::open(skeleton_path)?;
                let latent_dense = if du_meta_len > 0 {
                    Some(MmapSource::open(du_path)?)
                } else {
                    None
                };
                let experts = if experts_total_bytes > 0 {
                    Some(MmapSource::open(experts_path)?)
                } else {
                    None
                };
                let mut prefault_slices = vec![require_mapped_bytes(&skeleton, "skeleton")?];
                if let Some(ref du_map) = latent_dense {
                    prefault_slices.push(require_mapped_bytes(du_map, "latent_dense")?);
                }
                if let Some(ref exp_map) = experts {
                    prefault_slices.push(require_mapped_bytes(exp_map, "experts")?);
                }
                prefetch::prefault_resident_maps_if_headroom(&prefault_slices);
                Ok(Self::Resident {
                    skeleton,
                    latent_dense,
                    experts,
                })
            }
            ResolvedStrataResidency::LowRamStream => {
                let skeleton_file = File::open(skeleton_path).map_err(Error::Io)?;
                let lm_head_mmap = if pins.keep_lm_head_resident
                    && layout.output_weight.byte_len > 0
                {
                    let mapped = MmapSource::open(skeleton_path)?;
                    let start = u64_to_usize(layout.output_weight.file_offset);
                    let len = layout.output_weight.byte_len;
                    let slice = require_mapped_bytes(&mapped, "lm_head")?;
                    if slice.get(start..start + len).is_none() {
                        return Err(Error::Tensor(
                            "output.weight span exceeds model-skeleton.gguf mmap bounds".to_owned(),
                        ));
                    }
                    fadvise_best_effort(
                        &skeleton_file,
                        layout.output_weight.file_offset,
                        core::num::NonZeroU64::new(len as u64),
                        flm_safetensors::Advice::WillNeed,
                        "low-ram clean lm_head mmap",
                    );
                    Some((Box::new(mapped), start, len))
                } else {
                    None
                };
                let latent_dense = if pins.pin_du_mmap && du_meta_len > 0 {
                    #[cfg(unix)]
                    match File::open(du_path) {
                        Ok(f) => fadvise_best_effort(
                            &f,
                            0,
                            None,
                            flm_safetensors::Advice::WillNeed,
                            "adaptive low-ram latent_dense mmap",
                        ),
                        Err(err) => {
                            tracing::debug!(path = %du_path.display(), error = %err, "pre-open for WillNeed failed");
                        }
                    }
                    let mapped = MmapSource::open(du_path)?;
                    let slice = require_mapped_bytes(&mapped, "latent_dense")?;
                    debug_assert_ne!(slice.len(), 0);
                    LowRamDuStore::PinnedMmap(Box::new(mapped))
                } else {
                    LowRamDuStore::StreamedFile(File::open(du_path).map_err(Error::Io)?)
                };
                let experts_file = File::open(experts_path).map_err(Error::Io)?;
                let du_file_opt = match &latent_dense {
                    LowRamDuStore::StreamedFile(f) => Some(f),
                    LowRamDuStore::PinnedMmap(_) => None,
                };
                let io_pool = LowRamIoPool::start(&experts_file, du_file_opt)?;
                let mut output_hc_bytes = vec![0u8; layout.output_hc_bytes];
                if layout.output_hc_bytes > 0 {
                    pread_file_exact(
                        &skeleton_file,
                        layout.output_hc_start,
                        &mut output_hc_bytes,
                        true,
                    )?;
                }
                let layer_stream =
                    DoubleBufferLayerStream::start(&skeleton_file, layout.max_packed_layer_bytes)?;
                Ok(Self::LowRamStream {
                    skeleton_file,
                    lm_head_mmap,
                    layer_stream,
                    latent_dense,
                    io_pool,
                    experts_file,
                    output_hc_bytes,
                })
            }
        }
    }

    /// Construct a [`StrataWeightBackend`] over platform-agnostic 64-bit [`ByteSource`] handles (`L191.C`).
    ///
    /// # Errors
    /// Propagates size-mismatch or read errors from [`StrataByteSourceStore::open`].
    pub fn from_byte_sources(
        residency: ResolvedStrataResidency,
        pins: LowRamPinOptions,
        skeleton: Arc<dyn ByteSource>,
        latent_dense: Arc<dyn ByteSource>,
        experts: Arc<dyn ByteSource>,
        layout: &TrunkLayout,
        experts_total_bytes: u64,
    ) -> Result<Self> {
        let store = StrataByteSourceStore::open(
            residency,
            pins,
            skeleton,
            latent_dense,
            experts,
            layout,
            experts_total_bytes,
        )?;
        Ok(Self::ByteSources(Box::new(store)))
    }

    /// Residency tier of this backend.
    #[inline]
    #[must_use]
    pub const fn residency(&self) -> ResolvedStrataResidency {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { .. } => ResolvedStrataResidency::ResidentFast,
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { .. } => ResolvedStrataResidency::LowRamStream,
            Self::ByteSources(s) => s.residency(),
        }
    }

    /// Returns `true` when `model-skeleton.gguf` can be borrowed directly without staging.
    #[inline]
    #[must_use]
    pub fn has_resident_skeleton(&self) -> bool {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { .. } => true,
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { .. } => false,
            Self::ByteSources(s) => s.has_resident_skeleton(),
        }
    }

    /// Borrow the full mapped `latent_dense` slice when resident (`ResidentFast` or adaptive pinned `LowRamStream`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if a mapped weight file unexpectedly exposes no slice.
    #[inline]
    pub fn resident_du_bytes(&self) -> Result<Option<&[u8]>> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident {
                latent_dense: Some(mapped),
                ..
            } => Ok(Some(require_mapped_bytes(mapped, "latent_dense")?)),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident {
                latent_dense: None, ..
            } => Ok(Some(&[])),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                latent_dense: LowRamDuStore::PinnedMmap(mapped),
                ..
            } => Ok(Some(require_mapped_bytes(mapped.as_ref(), "latent_dense")?)),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                latent_dense: LowRamDuStore::StreamedFile(_),
                ..
            } => Ok(None),
            Self::ByteSources(s) => Ok(s.resident_du_bytes()),
        }
    }

    /// Stream a byte range `[offset, offset + dst.len())` from `model-skeleton.gguf` into `dst` (`L191.C`).
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Tensor`], or [`Error::Config`] on read failure.
    pub fn read_skeleton_range(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { skeleton, .. } => skeleton.read_exact_at(offset, dst),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { skeleton_file, .. } => {
                let drop_cache = should_drop_streamed_page_cache(dst.len());
                pread_file_exact(skeleton_file, offset, dst, drop_cache)
            }
            Self::ByteSources(s) => s.read_skeleton_range(offset, dst),
        }
    }

    /// Stream an unpinned `latent_dense` group matrix `[offset, offset + dst.len())` into `dst`.
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Tensor`], or [`Error::Config`] on read failure.
    pub fn read_du_range(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                latent_dense: LowRamDuStore::StreamedFile(file),
                ..
            } => {
                let drop_cache = should_drop_streamed_page_cache(dst.len());
                pread_file_exact(file, offset, dst, drop_cache)
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident {
                latent_dense: Some(mapped),
                ..
            } => mapped.read_exact_at(offset, dst),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident {
                latent_dense: None, ..
            } => {
                if dst.is_empty() {
                    Ok(())
                } else {
                    Err(Error::Config(
                        "cannot read latent_dense from 0-layer coordinator shard".to_owned(),
                    ))
                }
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                latent_dense: LowRamDuStore::PinnedMmap(mapped),
                ..
            } => mapped.read_exact_at(offset, dst),
            Self::ByteSources(s) => s.read_du_range(offset, dst),
        }
    }

    /// Read `active_groups` (`group_bytes` each) from `layer_base_off` into `dst_packed` in parallel (`L195.C`).
    pub(crate) fn read_du_groups_parallel(
        &self,
        layer_base_off: u64,
        group_bytes: usize,
        active_groups: &[usize],
        dst_packed: &mut [u8],
    ) -> Result<()> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                latent_dense: LowRamDuStore::StreamedFile(_),
                io_pool,
                ..
            } => io_pool.read_du_groups_parallel(
                layer_base_off,
                group_bytes,
                active_groups,
                dst_packed,
            ),
            _ => {
                for (slot, &grp) in active_groups.iter().enumerate() {
                    let off = layer_base_off + (grp as u64) * (group_bytes as u64);
                    let dst = dst_packed
                        .get_mut(slot * group_bytes..(slot + 1) * group_bytes)
                        .ok_or_else(|| {
                            Error::InvalidShape("du staging buffer undersized".to_owned())
                        })?;
                    self.read_du_range(off, dst)?;
                }
                Ok(())
            }
        }
    }

    /// Borrow the full mapped `experts.bin` slice when resident.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if a mapped `experts.bin` unexpectedly exposes no slice.
    #[inline]
    pub fn resident_experts_bytes(&self) -> Result<Option<&[u8]>> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident {
                experts: Some(mapped),
                ..
            } => Ok(Some(require_mapped_bytes(mapped, "experts")?)),
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { experts: None, .. } => Ok(Some(&[])),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { .. } => Ok(None),
            Self::ByteSources(s) => Ok(s.resident_experts_bytes()),
        }
    }

    /// Launch asynchronous multi-worker `pread` of `sorted_eids` so the caller can overlap
    /// `project_active_d` compute on the CPU (`L195.C`).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn begin_read_experts_sorted<'a>(
        &'a self,
        layer_offset: u64,
        blob_bytes: usize,
        sorted_eids: &[usize],
        dst_all: &'a mut [u8],
    ) -> Result<io_pool::PendingExpertsRead<'a>> {
        match self {
            Self::LowRamStream { io_pool, .. } => {
                io_pool.begin_read_experts_sorted(layer_offset, blob_bytes, sorted_eids, dst_all)
            }
            Self::Resident { .. } | Self::ByteSources(_) => {
                self.read_experts_sorted(layer_offset, blob_bytes, sorted_eids, dst_all)?;
                io_pool::PendingExpertsRead::ready(dst_all, sorted_eids.len() * blob_bytes)
            }
        }
    }

    /// Stream `sorted_eids` expert blobs (`blob_bytes` each) from `layer_offset` into `dst_all`.
    ///
    /// # Errors
    /// Propagates any positional `pread` or `ByteSource` read error.
    pub fn read_experts_sorted(
        &self,
        layer_offset: u64,
        blob_bytes: usize,
        sorted_eids: &[usize],
        dst_all: &mut [u8],
    ) -> Result<()> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { io_pool, .. } => {
                let pending = io_pool.begin_read_experts_sorted(
                    layer_offset,
                    blob_bytes,
                    sorted_eids,
                    dst_all,
                )?;
                let staged = pending.wait()?;
                debug_assert_eq!(staged.len(), sorted_eids.len() * blob_bytes);
                Ok(())
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident {
                experts: Some(mapped),
                ..
            } => {
                for (slot, &eid) in sorted_eids.iter().enumerate() {
                    let file_off = layer_offset + (eid as u64) * (blob_bytes as u64);
                    mapped
                        .read_exact_at(file_off, sub_mut(dst_all, slot * blob_bytes, blob_bytes))?;
                }
                Ok(())
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { experts: None, .. } => {
                if sorted_eids.is_empty() || blob_bytes == 0 {
                    Ok(())
                } else {
                    Err(Error::Config(
                        "cannot read experts from 0-layer coordinator shard".to_owned(),
                    ))
                }
            }
            Self::ByteSources(s) => {
                s.read_experts_sorted(layer_offset, blob_bytes, sorted_eids, dst_all)
            }
        }
    }

    /// Dequantize token embedding row `token_id` into `out` (`len == geom.n_embd`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Io`] on out-of-range token or read failure.
    pub fn embed_token(
        &self,
        layout: &TrunkLayout,
        geom: &StrataGeometry,
        token_id: u32,
        staging: &mut StreamStagingBuffers,
        out: &mut [f32],
    ) -> Result<()> {
        let tok = token_id as usize;
        if tok >= geom.n_vocab || out.len() != geom.n_embd {
            return Err(Error::InvalidShape(format!(
                "embed_token: token_id={tok} (vocab={}), out_len={} (n_embd={})",
                geom.n_vocab,
                out.len(),
                geom.n_embd
            )));
        }
        let span = layout.token_embd;
        let row_bytes = strata_type_row_bytes(span.ggml_type, span.ne0)?;
        let file_off = span.file_offset + (tok as u64) * (row_bytes as u64);
        let raw_row: &[u8] = match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { skeleton, .. } => {
                let start = usize::try_from(file_off)
                    .map_err(|_e| Error::InvalidShape("token_embd offset overflow".to_owned()))?;
                sub(
                    require_mapped_bytes(skeleton, "skeleton")?,
                    start,
                    row_bytes,
                )
            }
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { skeleton_file, .. } => {
                let buf = sub_mut(&mut staging.emb_row_buf, 0, row_bytes);
                let drop_cache = should_drop_streamed_page_cache(row_bytes);
                pread_file_exact(skeleton_file, file_off, buf, drop_cache)?;
                buf
            }
            Self::ByteSources(s) => s.embed_token_raw(file_off, row_bytes, staging)?,
        };
        match span.ggml_type {
            STRATA_TYPE_Q8_0 => dequant_q8_0_row_raw(raw_row, out),
            STRATA_TYPE_Q4_0 => dequant_q4_0_row_raw(raw_row, out),
            STRATA_TYPE_BF16 => dequant_bf16_row_le(raw_row, out),
            other => {
                return Err(Error::InvalidDType(format!(
                    "unsupported token_embd type {other}"
                )));
            }
        }
        Ok(())
    }

    /// Borrow the contiguous `output_hc_{norm,down,up}` bytes as a [`LayerBytes`] view.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if a mapped skeleton source fails slice verification.
    #[inline]
    pub fn output_hc_slice(&self, layout: &TrunkLayout) -> Result<LayerBytes<'_>> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { skeleton, .. } => Ok(LayerBytes::resident(sub(
                require_mapped_bytes(skeleton, "skeleton")?,
                u64_to_usize(layout.output_hc_start),
                layout.output_hc_bytes,
            ))),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                output_hc_bytes, ..
            } => Ok(LayerBytes::resident(output_hc_bytes.as_slice())),
            Self::ByteSources(s) => {
                debug_assert!(layout.output_hc_bytes > 0);
                Ok(s.output_hc_slice())
            }
        }
    }

    /// Borrow the full raw `output.weight` slice if memory-mapped (`ResidentFast` or clean `LowRamStream` `mmap`).
    ///
    /// # Errors
    /// Returns [`Error::Tensor`] if a mapped skeleton source fails slice verification.
    #[inline]
    pub fn resident_lm_head_bytes(&self, layout: &TrunkLayout) -> Result<Option<&[u8]>> {
        if layout.output_weight.byte_len == 0 {
            return Ok(None);
        }
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { skeleton, .. } => Ok(Some(sub(
                require_mapped_bytes(skeleton, "skeleton")?,
                u64_to_usize(layout.output_weight.file_offset),
                layout.output_weight.byte_len,
            ))),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                lm_head_mmap: Some((mapped, start, len)),
                ..
            } => Ok(Some(sub(
                require_mapped_bytes(mapped.as_ref(), "lm_head")?,
                *start,
                *len,
            ))),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                lm_head_mmap: None, ..
            } => Ok(None),
            Self::ByteSources(s) => s.resident_lm_head_bytes(layout),
        }
    }

    /// Issue a background prefetch of `layer` in `LowRamStream` (no-op in `ResidentFast` / `ByteSources`).
    #[inline]
    pub fn prefetch_layer(&self, layer: &LayerLayout) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Self::LowRamStream { layer_stream, .. } = self {
            layer_stream.request(layer.index % prefetch::PREFETCH_SLOTS, layer);
        }
        #[cfg(target_arch = "wasm32")]
        if layer.packed_bytes == 0 {
            tracing::trace!("empty layer in prefetch_layer");
        }
    }

    /// Execute `f` with `layer`'s weight view, overlapping `next_layer` prefetch in `LowRamStream`.
    ///
    /// # Errors
    /// Propagates any I/O or compute error.
    pub fn with_layer_bytes<R>(
        &self,
        layer: &LayerLayout,
        next_layer: Option<&LayerLayout>,
        f: impl FnOnce(LayerBytes<'_>) -> Result<R>,
    ) -> Result<R> {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { skeleton, .. } => f(LayerBytes::resident(sub(
                require_mapped_bytes(skeleton, "skeleton")?,
                u64_to_usize(layer.span_start),
                layer.span_bytes,
            ))),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { layer_stream, .. } => {
                let slot = layer.index % prefetch::PREFETCH_SLOTS;
                layer_stream.request(slot, layer);
                if let Some(nxt) = next_layer {
                    layer_stream.request((layer.index + 1) % prefetch::PREFETCH_SLOTS, nxt);
                }
                layer_stream.with_layer(slot, layer, f)
            }
            Self::ByteSources(s) => {
                if next_layer.is_some() {
                    tracing::trace!(layer = layer.index, "streaming ByteSource layer");
                }
                s.with_layer_bytes(layer, f)
            }
        }
    }

    /// Compute `logits = output.weight @ x` on CPU (resident/clean mmap, double-buffered `pread`, or `ByteSource`).
    ///
    /// # Errors
    /// Returns [`Error::Io`], [`Error::Tensor`], or [`Error::InvalidDType`] on failure.
    pub fn lm_head_cpu(
        &self,
        layout: &TrunkLayout,
        x_f32: &[f32],
        x_q8_1: &[BlockQ8_1],
        staging: &mut StreamStagingBuffers,
        logits: &mut [f32],
    ) -> Result<()> {
        if let Some(w) = self.resident_lm_head_bytes(layout)? {
            let span = layout.output_weight;
            return dispatch_linear_gemv(
                span.ggml_type,
                w,
                span.ne0,
                span.ne1,
                x_f32,
                x_q8_1,
                logits,
            );
        }
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident { .. } => Err(Error::Tensor(
                "Resident backend unexpectedly lacked resident_lm_head_bytes".to_owned(),
            )),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream { skeleton_file, .. } => {
                stream_lm_head_file(skeleton_file, layout, x_f32, x_q8_1, staging, logits)
            }
            Self::ByteSources(s) => s.lm_head_cpu(layout, x_f32, x_q8_1, staging, logits),
        }
    }

    /// Release clean file-backed page cache (`madvise`/`fadvise` `DontNeed`) under OS memory pressure (`L191.C`).
    #[must_use]
    pub fn trim_memory(&self) -> u64 {
        match self {
            #[cfg(not(target_arch = "wasm32"))]
            Self::Resident {
                skeleton,
                latent_dense,
                experts,
            } => prefetch::advise_mmap_dontneed(skeleton, "skeleton")
                .saturating_add(
                    latent_dense
                        .as_ref()
                        .map_or(0, |m| prefetch::advise_mmap_dontneed(m, "latent_dense")),
                )
                .saturating_add(
                    experts
                        .as_ref()
                        .map_or(0, |m| prefetch::advise_mmap_dontneed(m, "experts")),
                ),
            #[cfg(not(target_arch = "wasm32"))]
            Self::LowRamStream {
                skeleton_file,
                lm_head_mmap,
                latent_dense,
                io_pool,
                experts_file,
                ..
            } => {
                let mut reclaimed = io_pool.trim_buffers();
                if let Some((mapped, start, len)) = lm_head_mmap
                    && *len > 0
                {
                    match mapped.advise(*start..*start + *len, flm_safetensors::Advice::DontNeed) {
                        Ok(()) => reclaimed = reclaimed.saturating_add(*len as u64),
                        Err(err) => {
                            tracing::debug!(error = %err, "lm_head mmap advise(DontNeed) ignored");
                        }
                    }
                }
                fadvise_best_effort(
                    skeleton_file,
                    0,
                    None,
                    flm_safetensors::Advice::DontNeed,
                    "skeleton trim",
                );
                fadvise_best_effort(
                    experts_file,
                    0,
                    None,
                    flm_safetensors::Advice::DontNeed,
                    "experts trim",
                );
                let du_reclaimed = match latent_dense {
                    LowRamDuStore::PinnedMmap(mapped) => {
                        prefetch::advise_mmap_dontneed(mapped.as_ref(), "latent_dense")
                    }
                    LowRamDuStore::StreamedFile(du_f) => {
                        fadvise_best_effort(
                            du_f,
                            0,
                            None,
                            flm_safetensors::Advice::DontNeed,
                            "latent_dense trim",
                        );
                        0
                    }
                };
                reclaimed.saturating_add(du_reclaimed)
            }
            Self::ByteSources(s) => s.trim_memory(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn stream_lm_head_file(
    skeleton_file: &File,
    layout: &TrunkLayout,
    x_f32: &[f32],
    x_q8_1: &[BlockQ8_1],
    staging: &mut StreamStagingBuffers,
    logits: &mut [f32],
) -> Result<()> {
    let span = layout.output_weight;
    let row_bytes = strata_type_row_bytes(span.ggml_type, span.ne0)?;
    let half_bytes = staging
        .lm_head_chunk
        .len()
        .div_euclid(prefetch::PREFETCH_SLOTS);
    let chunk_rows = half_bytes.div_euclid(row_bytes).max(1);
    let slot_bytes = chunk_rows * row_bytes;
    if slot_bytes * prefetch::PREFETCH_SLOTS > staging.lm_head_chunk.len() || span.ne1 <= chunk_rows
    {
        let fallback_rows = staging.lm_head_chunk.len().div_euclid(row_bytes).max(1);
        let mut r0 = 0usize;
        while r0 < span.ne1 {
            let take = (span.ne1 - r0).min(fallback_rows);
            let bytes = take * row_bytes;
            let off = span.file_offset + (r0 as u64) * (row_bytes as u64);
            let buf = sub_mut(&mut staging.lm_head_chunk, 0, bytes);
            let drop_cache = should_drop_streamed_page_cache(bytes);
            pread_file_exact(skeleton_file, off, buf, drop_cache)?;
            dispatch_linear_gemv(
                span.ggml_type,
                buf,
                span.ne0,
                take,
                x_f32,
                x_q8_1,
                sub_mut(logits, r0, take),
            )?;
            r0 += take;
        }
        return Ok(());
    }

    let (mut buf_a, rest) = staging.lm_head_chunk.split_at_mut(slot_bytes);
    let mut buf_b = sub_mut(rest, 0, slot_bytes);
    let mut cur_r0 = 0usize;
    let mut cur_rows = span.ne1.min(chunk_rows);
    let init_bytes = cur_rows * row_bytes;
    pread_file_exact(
        skeleton_file,
        span.file_offset,
        sub_mut(buf_a, 0, init_bytes),
        should_drop_streamed_page_cache(init_bytes),
    )?;
    while cur_r0 < span.ne1 {
        let next_r0 = cur_r0 + cur_rows;
        let next_rows = span.ne1.saturating_sub(next_r0).min(chunk_rows);
        let cur_slice = sub(buf_a, 0, cur_rows * row_bytes);
        let out_slice = sub_mut(logits, cur_r0, cur_rows);
        if next_rows > 0 {
            let next_off = span.file_offset + (next_r0 as u64) * (row_bytes as u64);
            let next_bytes = next_rows * row_bytes;
            let next_dst = sub_mut(buf_b, 0, next_bytes);
            let drop_next = should_drop_streamed_page_cache(next_bytes);
            let (io_res, cmp_res) = std::thread::scope(|sc| {
                let io_h =
                    sc.spawn(|| pread_file_exact(skeleton_file, next_off, next_dst, drop_next));
                let c_res = dispatch_linear_gemv(
                    span.ggml_type,
                    cur_slice,
                    span.ne0,
                    cur_rows,
                    x_f32,
                    x_q8_1,
                    out_slice,
                );
                let i_res = match io_h.join() {
                    Ok(r) => r,
                    Err(_panic) => Err(Error::Io(std::io::Error::other(
                        "lm_head prefetch thread panicked",
                    ))),
                };
                (i_res, c_res)
            });
            cmp_res?;
            io_res?;
            std::mem::swap(&mut buf_a, &mut buf_b);
        } else {
            dispatch_linear_gemv(
                span.ggml_type,
                cur_slice,
                span.ne0,
                cur_rows,
                x_f32,
                x_q8_1,
                out_slice,
            )?;
        }
        cur_r0 = next_r0;
        cur_rows = next_rows;
    }
    Ok(())
}

/// Dispatch a linear GEMV over raw GGUF/Strata weight bytes (`Q8_0`, `Q4_0`, or `BF16`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported tensor types.
pub fn dispatch_linear_gemv(
    ggml_type: u32,
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_f32: &[f32],
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) -> Result<()> {
    match ggml_type {
        STRATA_TYPE_Q8_0 => {
            gemv_q8_0_q8_1(weights, in_cols, out_rows, x_q8_1, y);
            Ok(())
        }
        STRATA_TYPE_Q4_0 => {
            gemv_q4_0_q8_1(weights, in_cols, out_rows, x_q8_1, y);
            Ok(())
        }
        STRATA_TYPE_BF16 => {
            gemv_bf16_f32(weights, in_cols, out_rows, x_f32, y);
            Ok(())
        }
        other => Err(Error::InvalidDType(format!(
            "unsupported strata linear weight type {other}"
        ))),
    }
}

/// Dispatch a linear GEMV over unquantized `f32` activations (`shared_down`, matching fused GPU `SwiGLU`, `L195.C`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported tensor types.
pub fn dispatch_linear_gemv_f32(
    ggml_type: u32,
    weights: &[u8],
    in_cols: usize,
    out_rows: usize,
    x_f32: &[f32],
    y: &mut [f32],
) -> Result<()> {
    match ggml_type {
        STRATA_TYPE_Q8_0 => {
            gemv_q8_0_f32(weights, in_cols, out_rows, x_f32, y);
            Ok(())
        }
        STRATA_TYPE_Q4_0 => {
            gemv_q4_0_f32(weights, in_cols, out_rows, x_f32, y);
            Ok(())
        }
        STRATA_TYPE_BF16 => {
            gemv_bf16_f32(weights, in_cols, out_rows, x_f32, y);
            Ok(())
        }
        other => Err(Error::InvalidDType(format!(
            "unsupported strata f32-activation linear weight type {other}"
        ))),
    }
}

/// Dispatch a multi-token GEMM over unquantized `f32` activations (`shared_down`, `L195.C`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported tensor types.
pub fn dispatch_linear_gemm_f32(
    ggml_type: u32,
    weights: &[u8],
    shape: LinearGemmShape,
    x_f32: &[f32],
    y: &mut [f32],
) -> Result<()> {
    match ggml_type {
        STRATA_TYPE_Q8_0 => {
            gemm_q8_0_f32(
                weights,
                shape.in_cols,
                shape.out_rows,
                shape.batch,
                x_f32,
                y,
            );
            Ok(())
        }
        STRATA_TYPE_Q4_0 => {
            gemm_q4_0_f32(
                weights,
                shape.in_cols,
                shape.out_rows,
                shape.batch,
                x_f32,
                y,
            );
            Ok(())
        }
        STRATA_TYPE_BF16 => {
            gemm_bf16_f32(
                weights,
                shape.in_cols,
                shape.out_rows,
                shape.batch,
                x_f32,
                y,
            );
            Ok(())
        }
        other => Err(Error::InvalidDType(format!(
            "unsupported strata f32-activation linear GEMM weight type {other}"
        ))),
    }
}

/// Matrix multiplication dimensions (`y[batch, out_rows] = x[batch, in_cols] @ W^T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinearGemmShape {
    /// Input feature dimension (`K`).
    pub in_cols: usize,
    /// Output feature dimension (`N`).
    pub out_rows: usize,
    /// Number of tokens / rows in the batch (`M`).
    pub batch: usize,
}

/// Dispatch a multi-token row-parallel GEMM over raw Strata weight bytes (`Q8_0`, `Q4_0`, `BF16`).
///
/// # Errors
/// Returns [`Error::InvalidDType`] for unsupported tensor types.
pub fn dispatch_linear_gemm(
    ggml_type: u32,
    weights: &[u8],
    shape: LinearGemmShape,
    x_f32: &[f32],
    x_q8_1: &[BlockQ8_1],
    y: &mut [f32],
) -> Result<()> {
    let LinearGemmShape {
        in_cols,
        out_rows,
        batch,
    } = shape;
    match ggml_type {
        STRATA_TYPE_Q8_0 => {
            gemm_q8_0_q8_1(weights, in_cols, out_rows, batch, x_q8_1, y);
            Ok(())
        }
        STRATA_TYPE_Q4_0 => {
            gemm_q4_0_q8_1(weights, in_cols, out_rows, batch, x_q8_1, y);
            Ok(())
        }
        STRATA_TYPE_BF16 => {
            gemm_bf16_f32(weights, in_cols, out_rows, batch, x_f32, y);
            Ok(())
        }
        other => Err(Error::InvalidDType(format!(
            "unsupported strata linear weight type {other}"
        ))),
    }
}
