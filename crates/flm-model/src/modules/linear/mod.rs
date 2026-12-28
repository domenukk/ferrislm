//! Linear layers: quantized `QuantLinear` and unquantized `Linear`.

mod buffer;
mod tail;
mod tile;

use std::{
    mem::size_of,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicU64, Ordering},
    },
};

pub use buffer::QuantBuffer;
use gpu_compute::{ComputeDevice, TypedBuffer};
pub use tail::*;
pub use tile::{
    BonsaiRawBytes, BonsaiTernaryMat, KquantRawMat, KquantWords, MappedGgufMxfp4Mat, Mxfp4Tile,
    RepackedTiles, UnpackedQuantArcs, is_bonsai_ternary_type,
};

use crate::constants::{NIBBLES_PER_U32, QUANT_GROUP_SIZE};

const ERR_WEIGHT_LEN_MISMATCH: &str = "QuantLinear packed weights length mismatch";
const ERR_SCALES_LEN_MISMATCH: &str = "QuantLinear scales length mismatch";
const ERR_BIASES_LEN_MISMATCH: &str = "QuantLinear biases length mismatch";
const ERR_GGUF_SHAPE: &str = "invalid GGUF float or block tensor shape";
const CPU_DEV_NAME: &str = "cpu";
const F16_ELEM_BYTES: usize = 2;
const GGUF_FLOAT_GROUPS: [usize; 4] = [
    QUANT_GROUP_SIZE,
    flm_quant::Q8_BLOCK_ELEMS,
    16,
    NIBBLES_PER_U32,
];

/// Controls whether a GPU-targeted GGUF projection eagerly allocates an individual
/// `QuantLinear::device_weights` buffer at load time or defers GPU allocation to
/// [`crate::model::graph_weights::GraphWeights`] (`L172.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GgufGpuUploadMode {
    /// Eagerly allocate `QuantLinear::device_weights` on the target GPU (for standalone top-level
    /// `lm_head`, tied `word_embeddings`, and single-projection GPU callers).
    EagerStandalone,
    /// Build GPU-compatible `RepackedTiles` on host with `device_weights: None`, deferring
    /// `VkBuffer` allocation to `GraphWeights`.
    DeferToGraphWeights,
    /// Retain native `RepackedTiles::Kquant` (or `Affine8` fallback when `in_features < QK_K`)
    /// with `device_weights: None` for stacked MoE experts and MoE shared experts (`L190.C`).
    DeferStackedMoeExpert,
    /// Build `RepackedTiles::Affine8` when per-expert tensors of one MoE projection mix
    /// incompatible GGUF quantization types across experts.
    DeferStackedMoeExpertMixedAffine8,
}

#[derive(Clone, Copy)]
struct GgufFloatAffine8Shape {
    in_features: usize,
    out_features: usize,
    group_size: usize,
    row_byte_len: usize,
    groups_per_row: usize,
}

/// Optional zero-copy backing sub-slice inside an open [`flm_safetensors::GgufMappedStore`] (`L203.F(1)`).
#[derive(Clone, Copy)]
pub(crate) struct GgufStoreSubslice<'a> {
    pub(crate) store: &'a Arc<flm_safetensors::GgufMappedStore>,
    pub(crate) tensor_name: &'a str,
    pub(crate) byte_offset: usize,
}

static LOSSY_AFFINE4_REQUANT_CALLS: AtomicU64 = AtomicU64::new(0);

/// Returns how many times a non-`Affine4` tile was lossily re-quantized to 4-bit `Affine4` (`L172.C.1`).
#[must_use]
pub fn lossy_affine4_requant_call_count() -> u64 {
    LOSSY_AFFINE4_REQUANT_CALLS.load(Ordering::Relaxed)
}

/// Resets the lossy 4-bit `Affine4` re-quantization counter (`L172.C.1`).
pub fn reset_lossy_affine4_requant_call_count() {
    LOSSY_AFFINE4_REQUANT_CALLS.store(0, Ordering::Relaxed);
}

fn copy_head_rows<T: Copy>(
    src: &[T],
    dst: &mut [T],
    stride: usize,
    (s_r, d_r, n): (usize, usize, usize),
) {
    if let (Some(s), Some(d)) = (
        src.get(s_r * stride..(s_r + n) * stride),
        dst.get_mut(d_r * stride..(d_r + n) * stride),
    ) {
        d.copy_from_slice(s);
    }
}

pub(crate) fn is_cpu_reference_device(dev: &dyn ComputeDevice) -> bool {
    dev.as_any().is::<flm_ops::CpuDevice>() || dev.name() == CPU_DEV_NAME
}

pub(crate) fn is_cpu_compute_device(cx: Option<&Arc<dyn ComputeDevice>>) -> bool {
    cx.is_none_or(|c| is_cpu_reference_device(c.as_ref()))
}

pub(crate) fn decode_gguf_floats(
    name: &str,
    gt: flm_safetensors::GgufTensorType,
    raw: &[u8],
    out: &mut [f32],
) -> flm_common::Result<()> {
    use flm_safetensors::GgufTensorType as GT;
    match gt {
        GT::BF16 => flm_quant::bf16_bytes_to_f32_slice(raw, out),
        GT::F16 => flm_quant::f16_bytes_to_f32_slice(raw, out),
        GT::F32 if raw.len() == out.len() * flm_quant::BYTES_PER_U32 => {
            for (d, &c) in out
                .iter_mut()
                .zip(raw.as_chunks::<{ flm_quant::BYTES_PER_U32 }>().0)
            {
                *d = f32::from_le_bytes(c);
            }
            Ok(())
        }
        other => Err(flm_common::Error::Tensor(format!(
            "GGUF '{name}' ({other:?}): {ERR_GGUF_SHAPE}"
        ))),
    }
}

/// Quantized linear layer ($y = x @ W^T$).
#[derive(Debug, Clone)]
pub struct QuantLinear {
    /// Input feature dimension.
    pub in_features: usize,
    /// Output feature dimension.
    pub out_features: usize,
    /// Quantization group size (typically 64 for `Affine4`, or 16/32/64 for `Affine8`).
    pub group_size: usize,
    /// Packed weights (`u32` words).
    pub w_q: QuantBuffer<u32>,
    /// Per-group affine scales in BF16 (for `Affine4` projections).
    pub scales: QuantBuffer<half::bf16>,
    /// Per-group affine biases in BF16 (for `Affine4` projections).
    pub biases: QuantBuffer<half::bf16>,
    /// Optional persistent device-resident weights buffer.
    pub device_weights: Option<Arc<TypedBuffer<u32>>>,
}

impl QuantLinear {
    /// Release OS page-cache frames (`Advice::DontNeed`) for the underlying `SafeTensors` archive.
    pub fn advise_archive_dontneed(&self) {
        self.w_q.advise_archive_dontneed();
    }

    /// Advise the OS page cache (`Advice::WillNeed`) for this linear layer's weights, scales, and biases.
    pub fn advise_willneed(&self) {
        self.w_q.advise_range_willneed();
        self.scales.advise_range_willneed();
        self.biases.advise_range_willneed();
    }

    /// Returns `true` when this projection stores non-`Affine4` tiles (`Affine8`, `Q4_0`, `Gguf`, `Mxfp4`, `Fp8E4m3`).
    #[must_use]
    pub fn is_non_affine4(&self) -> bool {
        self.repacked_tile_4x8()
            .is_some_and(|tile| !matches!(tile, RepackedTiles::Affine4Bf16(_)))
    }

    /// Returns the weak compute-device handle associated with a pre-uploaded `RepackedTiles` buffer.
    #[must_use]
    pub fn repacked_device_weak(&self) -> Option<&Weak<dyn ComputeDevice>> {
        match &self.w_q {
            QuantBuffer::RepackedTile4x8 { device_ctx, .. } => device_ctx.as_ref(),
            QuantBuffer::Owned(_)
            | QuantBuffer::DeviceUploaded { .. }
            | QuantBuffer::ZeroCopy { .. } => None,
        }
    }

    /// Returns the compute device associated with a pre-uploaded `RepackedTiles` buffer, if still live.
    #[must_use]
    pub fn repacked_compute_device(&self) -> Option<Arc<dyn ComputeDevice>> {
        self.repacked_device_weak().and_then(Weak::upgrade)
    }

    /// Permutes rows from interleaved `[q_0, gate_0, q_1, gate_1, ...]` per head
    /// to split `[q_0, q_1, ..., gate_0, gate_1, ...]`, propagating any repack or GPU upload error (`L172.C.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if lossless tile permutation or GPU buffer upload fails.
    pub fn deinterleave_heads_2(
        &self,
        num_heads: usize,
        head_dim: usize,
    ) -> flm_common::Result<Self> {
        let q_dim = num_heads.saturating_mul(head_dim);
        if self.out_features != q_dim.saturating_mul(2) {
            return Ok(self.clone());
        }
        if let Some(tile) = self.repacked_tile_4x8()
            && let Some(permuted) = tile.deinterleave_heads_2(num_heads, head_dim)?
        {
            if self.device_weights.is_some()
                && let Some(dev) = self.repacked_compute_device()
            {
                return Self::from_repacked_tiles_for_ctx(permuted, Some(&dev));
            }
            return Ok(Self::from_repacked_tiles(permuted));
        }
        let words_per_row = self.in_features.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let (old_wq, old_s, old_b) = (
            self.w_q.as_slice(),
            self.scales.as_slice(),
            self.biases.as_slice(),
        );
        let (mut new_wq, mut new_s, mut new_b) = (
            vec![0u32; old_wq.len()],
            vec![half::bf16::ZERO; old_s.len()],
            vec![half::bf16::ZERO; old_b.len()],
        );
        for h in 0..num_heads {
            let (q_src, q_dst) = (h * 2 * head_dim, h * head_dim);
            for (s_r, d_r) in [(q_src, q_dst), (q_src + head_dim, q_dim + q_dst)] {
                let span = (s_r, d_r, head_dim);
                copy_head_rows(old_wq, &mut new_wq, words_per_row, span);
                copy_head_rows(old_s, &mut new_s, groups_per_row, span);
                copy_head_rows(old_b, &mut new_b, groups_per_row, span);
            }
        }

        Ok(Self {
            in_features: self.in_features,
            out_features: self.out_features,
            group_size: self.group_size,
            w_q: QuantBuffer::from(new_wq),
            scales: QuantBuffer::from(new_s),
            biases: QuantBuffer::from(new_b),
            device_weights: None,
        })
    }

    /// Splits interleaved `[q_0, gate_0, q_1, gate_1, ...]` rows per head into
    /// two separate projections `(q_proj, g_proj)`, each with `out_features = num_heads * head_dim`.
    #[must_use]
    pub fn split_heads_2(&self, num_heads: usize, head_dim: usize) -> (Self, Self) {
        let q_dim = num_heads.saturating_mul(head_dim);
        if self.out_features != q_dim.saturating_mul(2) {
            return (self.clone(), self.clone());
        }
        let words_per_row = self.in_features.div_euclid(NIBBLES_PER_U32);
        let groups_per_row = self.in_features.div_euclid(self.group_size);
        let (old_wq, old_s, old_b) = (
            self.w_q.as_slice(),
            self.scales.as_slice(),
            self.biases.as_slice(),
        );

        let (half_words, half_groups) = (q_dim * words_per_row, q_dim * groups_per_row);
        let mut q_wq = vec![0u32; half_words];
        let mut q_s = vec![half::bf16::ZERO; half_groups];
        let mut q_b = vec![half::bf16::ZERO; half_groups];
        let mut g_wq = vec![0u32; half_words];
        let mut g_s = vec![half::bf16::ZERO; half_groups];
        let mut g_b = vec![half::bf16::ZERO; half_groups];

        for h in 0..num_heads {
            let q_src = h * 2 * head_dim;
            let g_src = q_src + head_dim;
            let dst_r = h * head_dim;
            copy_head_rows(old_wq, &mut q_wq, words_per_row, (q_src, dst_r, head_dim));
            copy_head_rows(old_wq, &mut g_wq, words_per_row, (g_src, dst_r, head_dim));
            copy_head_rows(old_s, &mut q_s, groups_per_row, (q_src, dst_r, head_dim));
            copy_head_rows(old_s, &mut g_s, groups_per_row, (g_src, dst_r, head_dim));
            copy_head_rows(old_b, &mut q_b, groups_per_row, (q_src, dst_r, head_dim));
            copy_head_rows(old_b, &mut g_b, groups_per_row, (g_src, dst_r, head_dim));
        }

        let q_proj = Self {
            in_features: self.in_features,
            out_features: q_dim,
            group_size: self.group_size,
            w_q: QuantBuffer::from(q_wq),
            scales: QuantBuffer::from(q_s),
            biases: QuantBuffer::from(q_b),
            device_weights: None,
        };
        let g_proj = Self {
            in_features: self.in_features,
            out_features: q_dim,
            group_size: self.group_size,
            w_q: QuantBuffer::from(g_wq),
            scales: QuantBuffer::from(g_s),
            biases: QuantBuffer::from(g_b),
            device_weights: None,
        };
        (q_proj, g_proj)
    }

    /// Create a new 4-bit affine quantized linear layer from owned host vectors.
    ///
    /// # Panics
    /// Panics if weights, scales, or biases lengths do not match expected dimensions.
    #[must_use]
    pub fn new(
        in_features: usize,
        out_features: usize,
        group_size: usize,
        w_q: Vec<u32>,
        scales: Vec<half::bf16>,
        biases: Vec<half::bf16>,
    ) -> Self {
        let expected_words = out_features * in_features.div_euclid(NIBBLES_PER_U32);
        let expected_groups = out_features * in_features.div_euclid(group_size);
        assert_eq!(w_q.len(), expected_words, "{ERR_WEIGHT_LEN_MISMATCH}");
        assert_eq!(scales.len(), expected_groups, "{ERR_SCALES_LEN_MISMATCH}");
        assert_eq!(biases.len(), expected_groups, "{ERR_BIASES_LEN_MISMATCH}");

        Self {
            in_features,
            out_features,
            group_size,
            w_q: QuantBuffer::Owned(w_q.into()),
            scales: QuantBuffer::Owned(scales.into()),
            biases: QuantBuffer::Owned(biases.into()),
            device_weights: None,
        }
    }

    /// Create a `QuantLinear` from explicit buffers and optional device-resident storage.
    #[must_use]
    pub const fn from_buffers(
        in_features: usize,
        out_features: usize,
        group_size: usize,
        w_q: QuantBuffer<u32>,
        scales: QuantBuffer<half::bf16>,
        biases: QuantBuffer<half::bf16>,
        device_weights: Option<Arc<TypedBuffer<u32>>>,
    ) -> Self {
        Self {
            in_features,
            out_features,
            group_size,
            w_q,
            scales,
            biases,
            device_weights,
        }
    }

    /// Attach device-resident weights buffer.
    #[must_use]
    pub fn with_device_weights(mut self, device_weights: Arc<TypedBuffer<u32>>) -> Self {
        self.device_weights = Some(device_weights);
        self
    }

    /// Return the device-resident weights buffer binding, if present.
    #[must_use]
    pub fn device_weights(&self) -> Option<&TypedBuffer<u32>> {
        self.device_weights.as_deref()
    }

    /// Return the interleaved or lossless tile weights when repacked at load (`L141.C.1`).
    #[must_use]
    pub fn repacked_tile_4x8(&self) -> Option<&RepackedTiles> {
        if let QuantBuffer::RepackedTile4x8 { tile, .. } = &self.w_q {
            Some(tile.as_ref())
        } else {
            None
        }
    }

    /// Replace the row-major host buffers in place with a repacked 4-row interleaved tile matrix (`L141.C.1`).
    #[must_use]
    pub fn with_repacked_tile_4x8(
        self,
        tile: flm_quant::Q4Tile4x8Matrix<half::bf16, half::bf16>,
    ) -> Self {
        self.w_q.advise_range_dontneed();
        self.scales.advise_range_dontneed();
        self.biases.advise_range_dontneed();
        Self::from_repacked_tiles(RepackedTiles::Affine4Bf16(tile))
    }

    fn build_from_repacked_tiles(
        tile: RepackedTiles,
        device_ctx: Option<Weak<dyn ComputeDevice>>,
        device_weights: Option<Arc<TypedBuffer<u32>>>,
    ) -> Self {
        let in_features = tile.in_features();
        let out_features = tile.out_features();
        let group_size = tile.group_size().max(1);
        let (w_len, param_len) = match &tile {
            RepackedTiles::Affine8(mat) => (mat.w_q.len(), mat.scales.len()),
            RepackedTiles::AffineBits(mat) => (mat.w_q.len(), mat.scales_f16.len()),
            RepackedTiles::Kquant(mat) => (mat.w_q.len(), 1),
            RepackedTiles::BonsaiTernary(mat) => (mat.packed_u32_word_len(), 1),
            RepackedTiles::Affine4Bf16(_) => (
                out_features.saturating_mul(in_features.div_euclid(NIBBLES_PER_U32)),
                out_features.saturating_mul(in_features.div_euclid(group_size)),
            ),
            RepackedTiles::Q4_0(_)
            | RepackedTiles::Gguf(_)
            | RepackedTiles::Mxfp4(_)
            | RepackedTiles::Fp8E4m3(_) => (
                out_features.saturating_mul(in_features.div_ceil(NIBBLES_PER_U32)),
                out_features.saturating_mul(in_features.div_ceil(group_size)),
            ),
        };
        let tile_id = tile::next_repacked_tile_id();
        let shared_tile = Arc::new(tile);
        Self {
            in_features,
            out_features,
            group_size,
            w_q: QuantBuffer::RepackedTile4x8 {
                tile: Arc::clone(&shared_tile),
                tile_id,
                device_ctx: device_ctx.clone(),
                len: w_len,
                unpack_fn: unpack_repacked_w_q,
                fallback: Arc::new(OnceLock::new()),
            },
            scales: QuantBuffer::RepackedTile4x8 {
                tile: Arc::clone(&shared_tile),
                tile_id,
                device_ctx: device_ctx.clone(),
                len: param_len,
                unpack_fn: unpack_repacked_scales,
                fallback: Arc::new(OnceLock::new()),
            },
            biases: QuantBuffer::RepackedTile4x8 {
                tile: shared_tile,
                tile_id,
                device_ctx,
                len: param_len,
                unpack_fn: unpack_repacked_biases,
                fallback: Arc::new(OnceLock::new()),
            },
            device_weights,
        }
    }

    /// Create a projection whose primary weight storage is `tile` (`L141.C.1`, `L172.C.1`).
    #[must_use]
    pub fn from_repacked_tiles(tile: RepackedTiles) -> Self {
        Self::build_from_repacked_tiles(tile, None, None)
    }

    /// Create a projection backed by `tile` with a pre-uploaded GPU `device_weights` buffer (`L172.C.1`).
    #[must_use]
    pub fn from_repacked_tiles_with_device(
        tile: RepackedTiles,
        dev: &Arc<dyn ComputeDevice>,
        device_weights: Arc<TypedBuffer<u32>>,
    ) -> Self {
        crate::model::graph_weights::quant::affine8::register_affine8_compute_device(dev);
        Self::build_from_repacked_tiles(tile, Some(Arc::downgrade(dev)), Some(device_weights))
    }

    pub(crate) fn from_repacked_tiles_for_ctx(
        tiles: RepackedTiles,
        cx: Option<&Arc<dyn ComputeDevice>>,
    ) -> flm_common::Result<Self> {
        Self::from_repacked_tiles_with_upload_mode(tiles, cx, GgufGpuUploadMode::EagerStandalone)
    }

    pub(crate) fn from_repacked_tiles_with_upload_mode(
        tiles: RepackedTiles,
        cx: Option<&Arc<dyn ComputeDevice>>,
        mode: GgufGpuUploadMode,
    ) -> flm_common::Result<Self> {
        if let Some(dev) = cx
            && !is_cpu_compute_device(cx)
        {
            crate::model::graph_weights::quant::affine8::register_affine8_compute_device(dev);
        }
        if mode == GgufGpuUploadMode::EagerStandalone
            && !is_cpu_compute_device(cx)
            && let Some(dev) = cx
        {
            match &tiles {
                RepackedTiles::Affine8(mat) if !mat.w_q.is_empty() => {
                    let buf = TypedBuffer::storage_from(dev.as_ref(), &mat.w_q)
                        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                    let arc_buf = Arc::new(buf);
                    crate::model::graph_weights::quant::affine8::register_affine8_typed_buffer(
                        &arc_buf,
                        mat.group_size,
                    );
                    return Ok(Self::from_repacked_tiles_with_device(tiles, dev, arc_buf));
                }
                RepackedTiles::AffineBits(mat) if !mat.w_q.is_empty() => {
                    let buf = TypedBuffer::storage_from(dev.as_ref(), &mat.w_q)
                        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                    let arc_buf = Arc::new(buf);
                    crate::model::graph_weights::register_affine_bits_buffer(
                        &arc_buf,
                        crate::model::graph_weights::AffineBitsBufferMeta {
                            bits: mat.bits,
                            group_size: mat.group_size,
                            scales_bf16: mat.scales_are_bf16,
                            in_features: mat.in_features,
                            out_features: mat.out_features,
                            stored_experts: 1,
                        },
                    );
                    return Ok(Self::from_repacked_tiles_with_device(tiles, dev, arc_buf));
                }
                RepackedTiles::Kquant(mat) if !mat.w_q.is_empty() => {
                    let buf = TypedBuffer::storage_from(dev.as_ref(), &mat.w_q)
                        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                    let arc_buf = Arc::new(buf);
                    crate::model::graph_weights::quant::affine8::register_kquant_typed_buffer(
                        &arc_buf, mat.scheme,
                    );
                    return Ok(Self::from_repacked_tiles_with_device(tiles, dev, arc_buf));
                }
                RepackedTiles::BonsaiTernary(mat) if mat.byte_len() > 0 => {
                    let words = mat.packed_u32_words()?;
                    let buf = TypedBuffer::storage_from(dev.as_ref(), &words)
                        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
                    return Ok(Self::from_repacked_tiles_with_device(
                        tiles,
                        dev,
                        Arc::new(buf),
                    ));
                }
                _ => {}
            }
        }
        Ok(Self::from_repacked_tiles(tiles))
    }

    pub(crate) fn from_gguf_store_embedding_zero_copy(
        store: &Arc<flm_safetensors::GgufMappedStore>,
        nm: &str,
        gt: flm_safetensors::GgufTensorType,
        raw: &[u8],
        (in_f, out_f): (usize, usize),
    ) -> flm_common::Result<Self> {
        if in_f > 0
            && out_f > 0
            && let Some(kq_tiles) = tile::try_build_gguf_kquant_tiles_from_store(
                gt,
                raw,
                (in_f, out_f),
                Some((store, nm)),
            )
            .map_err(|e| flm_common::Error::Tensor(format!("GGUF '{nm}': {e}")))?
        {
            return Ok(Self::from_repacked_tiles(kq_tiles));
        }
        Self::from_gguf_store_bytes_with_mode(
            Some(store),
            nm,
            gt,
            raw,
            (in_f, out_f),
            None,
            GgufGpuUploadMode::EagerStandalone,
        )
    }

    pub(crate) fn from_gguf_store_bytes_with_mode(
        store: Option<&Arc<flm_safetensors::GgufMappedStore>>,
        nm: &str,
        gt: flm_safetensors::GgufTensorType,
        raw: &[u8],
        shape: (usize, usize),
        cx: Option<&Arc<dyn ComputeDevice>>,
        mode: GgufGpuUploadMode,
    ) -> flm_common::Result<Self> {
        let subslice = store.map(|s| GgufStoreSubslice {
            store: s,
            tensor_name: nm,
            byte_offset: 0,
        });
        Self::from_gguf_store_subslice_with_mode(subslice, nm, (gt, raw), shape, cx, mode)
    }

    fn build_gguf_mxfp4_linear(
        store_slice: Option<GgufStoreSubslice<'_>>,
        nm: &str,
        raw: &[u8],
        (in_f, out_f): (usize, usize),
    ) -> flm_common::Result<Self> {
        if let Some(slice_ref) = store_slice {
            let end = slice_ref
                .byte_offset
                .checked_add(raw.len())
                .ok_or_else(|| {
                    flm_common::Error::Tensor(format!("GGUF '{nm}': {ERR_GGUF_SHAPE}"))
                })?;
            let mapped = MappedGgufMxfp4Mat::try_new(
                slice_ref.store,
                slice_ref.tensor_name,
                slice_ref.byte_offset..end,
                (out_f, in_f),
            )
            .map_err(|e| flm_common::Error::Tensor(format!("GGUF '{nm}': {e}")))?;
            let mapped_bytes = mapped
                .raw_bytes()
                .map_err(|e| flm_common::Error::Tensor(format!("GGUF '{nm}': {e}")))?;
            if std::ptr::eq(mapped_bytes.as_ptr(), raw.as_ptr()) && mapped_bytes.len() == raw.len()
            {
                return Ok(Self::from_repacked_tiles(RepackedTiles::Mxfp4(
                    Mxfp4Tile::MappedGguf(mapped),
                )));
            }
        }
        let m = flm_quant::gguf_mxfp4_to_quantized_mat(raw, out_f, in_f)
            .map_err(|e| flm_common::Error::Tensor(format!("GGUF '{nm}': {e}")))?;
        Ok(Self::from_repacked_tiles(RepackedTiles::Mxfp4(
            Mxfp4Tile::Owned(m),
        )))
    }

    /// Builds a compact `RepackedTiles::BonsaiTernary` linear projection (`1.125..2.25 bpw`, zero
    /// `Affine8` expansion) with optional shared `PrismML` Hadamard metadata (`Track L207.C`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] on invalid shape, format, Hadamard sign mismatch, or GPU upload failure.
    pub(crate) fn from_gguf_bonsai_ternary(
        store_slice: Option<GgufStoreSubslice<'_>>,
        nm: &str,
        (gt, raw): (flm_safetensors::GgufTensorType, &[u8]),
        (in_f, out_f): (usize, usize),
        cx: Option<&Arc<dyn ComputeDevice>>,
        mode: GgufGpuUploadMode,
        hadamard: Option<(Arc<flm_quant::PrismHadamardMetadata>, bool)>,
    ) -> flm_common::Result<Self> {
        if in_f == 0 || out_f == 0 {
            return Ok(Self::zeros_with_group_size(in_f, out_f, QUANT_GROUP_SIZE));
        }
        let (hadamard_meta, is_inverse) = match hadamard {
            Some((meta, inv)) => (Some(meta), inv),
            None => (None, false),
        };
        let mat = BonsaiTernaryMat::from_gguf_subslice(
            store_slice,
            nm,
            (gt, raw),
            (in_f, out_f),
            hadamard_meta,
            is_inverse,
        )?;
        Self::from_repacked_tiles_with_upload_mode(
            RepackedTiles::BonsaiTernary(Box::new(mat)),
            cx,
            mode,
        )
    }

    pub(crate) fn from_gguf_hadamard_unrotated(
        nm: &str,
        (gt, raw): (flm_safetensors::GgufTensorType, &[u8]),
        (in_f, out_f): (usize, usize),
        cx: Option<&Arc<dyn ComputeDevice>>,
        mode: GgufGpuUploadMode,
        hadamard: &flm_quant::PrismHadamardMetadata,
    ) -> flm_common::Result<Self> {
        if in_f == 0 || out_f == 0 {
            return Ok(Self::zeros_with_group_size(in_f, out_f, QUANT_GROUP_SIZE));
        }
        let tiles =
            tile::build_gguf_hadamard_unrotated_affine8_tiles(gt, raw, (in_f, out_f), hadamard)
                .map_err(|e| flm_common::Error::Tensor(format!("GGUF Hadamard '{nm}': {e}")))?;
        Self::from_repacked_tiles_with_upload_mode(tiles, cx, mode)
    }

    fn build_gguf_float_affine8_linear(
        nm: &str,
        gt: flm_safetensors::GgufTensorType,
        raw: &[u8],
        shape: GgufFloatAffine8Shape,
        cx: Option<&Arc<dyn ComputeDevice>>,
        mode: GgufGpuUploadMode,
    ) -> flm_common::Result<Self> {
        let wpr = flm_quant::packed_affine8_row_words(shape.in_features);
        let mut w_q = vec![0_u32; shape.out_features.saturating_mul(wpr)];
        let mut scales = vec![0.0_f32; shape.out_features.saturating_mul(shape.groups_per_row)];
        let mut biases = vec![0.0_f32; shape.out_features.saturating_mul(shape.groups_per_row)];
        let mut row_f32 = vec![0.0_f32; shape.in_features];
        let sb = scales
            .chunks_exact_mut(shape.groups_per_row)
            .zip(biases.chunks_exact_mut(shape.groups_per_row));
        for ((rb, wr), (sd, bd)) in raw
            .chunks_exact(shape.row_byte_len)
            .zip(w_q.chunks_exact_mut(wpr))
            .zip(sb)
        {
            decode_gguf_floats(nm, gt, rb, &mut row_f32)?;
            flm_quant::quantize_affine8_row(
                &row_f32,
                shape.group_size,
                flm_quant::Estimator::RoundToNearest,
                wr,
                sd,
                bd,
            )?;
        }
        let scales_f16: Vec<u16> = scales
            .iter()
            .copied()
            .map(flm_quant::f32_to_f16_bits)
            .collect();
        let biases_f16: Vec<u16> = biases
            .iter()
            .copied()
            .map(flm_quant::f32_to_f16_bits)
            .collect();
        let mat = flm_quant::Affine8QuantizedMat {
            w_q,
            scales,
            biases,
            scales_f16,
            biases_f16,
            out_features: shape.out_features,
            in_features: shape.in_features,
            group_size: shape.group_size,
        };
        Self::from_repacked_tiles_with_upload_mode(RepackedTiles::Affine8(mat), cx, mode)
    }

    pub(crate) fn from_gguf_store_subslice_with_mode(
        store_slice: Option<GgufStoreSubslice<'_>>,
        nm: &str,
        (gt, raw): (flm_safetensors::GgufTensorType, &[u8]),
        (in_f, out_f): (usize, usize),
        cx: Option<&Arc<dyn ComputeDevice>>,
        mode: GgufGpuUploadMode,
    ) -> flm_common::Result<Self> {
        use flm_safetensors::GgufTensorType as GT;
        if gt == GT::Mxfp4
            && in_f > 0
            && out_f > 0
            && mode != GgufGpuUploadMode::DeferStackedMoeExpertMixedAffine8
        {
            return Self::build_gguf_mxfp4_linear(store_slice, nm, raw, (in_f, out_f));
        }
        if is_bonsai_ternary_type(gt)
            && in_f > 0
            && out_f > 0
            && mode != GgufGpuUploadMode::DeferStackedMoeExpertMixedAffine8
        {
            return Self::from_gguf_bonsai_ternary(
                store_slice,
                nm,
                (gt, raw),
                (in_f, out_f),
                cx,
                mode,
                None,
            );
        }
        if is_cpu_compute_device(cx) {
            if gt == GT::Q4_0 {
                let m = flm_quant::Q4_0x8Matrix::from_gguf_bytes(raw, out_f, in_f)?;
                return Ok(Self::from_repacked_tiles(RepackedTiles::Q4_0(m)));
            }
            if let Some(t) = flm_quant::repack_gguf_bytes_tile_4x8(gt, raw, out_f, in_f)
                .map_err(|e| flm_common::Error::Tensor(format!("GGUF '{nm}': {e}")))?
            {
                return Ok(Self::from_repacked_tiles(RepackedTiles::Gguf(t)));
            }
        }
        if !matches!(gt, GT::BF16 | GT::F16 | GT::F32) {
            if in_f == 0 || out_f == 0 {
                return Ok(Self::zeros_with_group_size(in_f, out_f, QUANT_GROUP_SIZE));
            }
            let store_ref =
                store_slice.and_then(|s| (s.byte_offset == 0).then_some((s.store, s.tensor_name)));
            if mode != GgufGpuUploadMode::DeferStackedMoeExpertMixedAffine8
                && !is_cpu_compute_device(cx)
                && let Some(kq_tiles) =
                    tile::try_build_gguf_kquant_tiles_from_store(gt, raw, (in_f, out_f), store_ref)
                        .map_err(|e| flm_common::Error::Tensor(format!("GGUF '{nm}': {e}")))?
            {
                return Self::from_repacked_tiles_with_upload_mode(kq_tiles, cx, mode);
            }
            let tiles = tile::build_gguf_affine8_tiles(gt, raw, (in_f, out_f))
                .map_err(|e| flm_common::Error::Tensor(format!("GGUF '{nm}': {e}")))?;
            return Self::from_repacked_tiles_with_upload_mode(tiles, cx, mode);
        }
        if in_f == 0 || out_f == 0 {
            return Ok(Self::zeros_with_group_size(in_f, out_f, QUANT_GROUP_SIZE));
        }
        let gs = GGUF_FLOAT_GROUPS
            .into_iter()
            .find(|&c| in_f.is_multiple_of(c))
            .ok_or_else(|| flm_common::Error::Tensor(format!("GGUF '{nm}': {ERR_GGUF_SHAPE}")))?;
        let elem_bytes = if gt == GT::F32 {
            flm_quant::BYTES_PER_U32
        } else {
            F16_ELEM_BYTES
        };
        let rbl = in_f * elem_bytes;
        if raw.len() != out_f.saturating_mul(rbl) {
            return Err(flm_common::Error::Tensor(format!(
                "GGUF '{nm}': {ERR_GGUF_SHAPE}"
            )));
        }
        let gpr =
            flm_quant::num_groups(in_f, gs).map_err(|e| flm_common::Error::Quant(e.to_string()))?;
        if gs >= crate::loader::float_quant::MIN_AFFINE8_GROUP_SIZE {
            return Self::build_gguf_float_affine8_linear(
                nm,
                gt,
                raw,
                GgufFloatAffine8Shape {
                    in_features: in_f,
                    out_features: out_f,
                    group_size: gs,
                    row_byte_len: rbl,
                    groups_per_row: gpr,
                },
                cx,
                mode,
            );
        }
        let wpr = flm_quant::packed_row_words(in_f);
        let mut w_q = vec![0_u32; out_f * wpr];
        let mut s_bf16 = vec![half::bf16::ZERO; out_f * gpr];
        let mut b_bf16 = vec![half::bf16::ZERO; out_f * gpr];
        let mut row_f32 = vec![0.0_f32; in_f];
        let sb = s_bf16
            .chunks_exact_mut(gpr)
            .zip(b_bf16.chunks_exact_mut(gpr));
        for ((rb, wr), (sd, bd)) in raw.chunks_exact(rbl).zip(w_q.chunks_exact_mut(wpr)).zip(sb) {
            decode_gguf_floats(nm, gt, rb, &mut row_f32)?;
            let (su, bu) = (bytemuck::cast_slice_mut(sd), bytemuck::cast_slice_mut(bd));
            flm_quant::quantize_affine4_row_bf16(
                &row_f32,
                gs,
                flm_quant::Estimator::RoundToNearest,
                wr,
                su,
                bu,
            )?;
        }
        let wb = QuantBuffer::Owned(w_q.into());
        let dw = if mode == GgufGpuUploadMode::EagerStandalone
            && !is_cpu_compute_device(cx)
            && let Some(c) = cx
        {
            let buf = TypedBuffer::storage_from_bytes(c.as_ref(), wb.as_bytes())
                .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
            Some(Arc::new(buf))
        } else {
            None
        };
        let lin = Self::from_buffers(in_f, out_f, gs, wb, s_bf16.into(), b_bf16.into(), dw);
        crate::loader::layers::maybe_repack_resident_quant_linear(lin, cx)
    }

    /// `true` unless the quantized weights live only on the GPU (`QuantBuffer::DeviceUploaded`).
    #[must_use]
    pub const fn has_host_weights(&self) -> bool {
        !matches!(self.w_q, QuantBuffer::DeviceUploaded { .. })
    }

    /// Logical resident weight bytes of this projection (`w_q + scales + biases`).
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        if let Some(tile) = self.repacked_tile_4x8() {
            tile.resident_weight_bytes()
        } else {
            self.w_q
                .len()
                .saturating_mul(size_of::<u32>())
                .saturating_add(self.scales.len().saturating_mul(size_of::<half::bf16>()))
                .saturating_add(self.biases.len().saturating_mul(size_of::<half::bf16>()))
        }
    }

    /// Create an empty or zero-initialized `QuantLinear` layer with default group size 64.
    #[must_use]
    pub fn zeros(in_features: usize, out_features: usize) -> Self {
        Self::zeros_with_group_size(in_features, out_features, QUANT_GROUP_SIZE)
    }

    /// Create an empty or zero-initialized `QuantLinear` layer with custom group size.
    #[must_use]
    pub fn zeros_with_group_size(
        in_features: usize,
        out_features: usize,
        group_size: usize,
    ) -> Self {
        let raw_gs = if group_size == 0 {
            QUANT_GROUP_SIZE
        } else {
            group_size
        };
        let gs = if in_features > 0 && in_features < raw_gs {
            in_features.max(NIBBLES_PER_U32)
        } else {
            raw_gs
        };
        let words = out_features * in_features.div_euclid(NIBBLES_PER_U32);
        let groups = out_features * in_features.div_euclid(gs);
        Self {
            in_features,
            out_features,
            group_size: gs,
            w_q: QuantBuffer::Owned(vec![0u32; words].into()),
            scales: QuantBuffer::Owned(vec![half::bf16::ZERO; groups].into()),
            biases: QuantBuffer::Owned(vec![half::bf16::ZERO; groups].into()),
            device_weights: None,
        }
    }
}

fn unpack_repacked_w_q(tile: &RepackedTiles, tile_id: u64) -> Arc<[u32]> {
    if let Some((w_q, _, _)) = tile.unpack_affine4_bf16() {
        return w_q;
    }
    let bytes = tile_id.to_le_bytes();
    let low = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let high = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    Arc::from([low, high])
}

fn unpack_repacked_scales(tile: &RepackedTiles, _tile_id: u64) -> Arc<[half::bf16]> {
    match tile.unpack_affine4_bf16() {
        Some((_, scales, _)) => scales,
        None => Arc::from([]),
    }
}

fn unpack_repacked_biases(tile: &RepackedTiles, _tile_id: u64) -> Arc<[half::bf16]> {
    match tile.unpack_affine4_bf16() {
        Some((_, _, biases)) => biases,
        None => Arc::from([]),
    }
}
