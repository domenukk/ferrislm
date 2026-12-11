//! 16 KiB (`16384` byte) page-aligned Copy-on-Write (`.flm.delta`) safetensors overlay (`L119.B.2`, `docs/design/training_and_quant.md` §9.1, §9.2).
//!
//! Enables full-parameter layer-streamed tuning (`LOMO` / `GaLore`) over an immutable 4-bit
//! `mmap`-backed `.flm` / `.safetensors` checkpoint without `LLAMA_LOAD_MODE_NONE` (which would
//! require loading the entire checkpoint into writable RAM).
//!
//! Every modified tensor payload (`w_q`, `scales`, `biases`) and the data section start offset
//! inside `.flm.delta` are aligned to [`DELTA_OVERLAY_PAGE_ALIGNMENT`] (`16384` bytes = 16 KiB),
//! and the serialized `.flm.delta` file length is padded to an exact multiple of `16384` bytes.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::Path,
};

use flm_common::{DType, Error, Result, Shape};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{SafeTensors, writer::METADATA_HEADER_KEY};

/// Page alignment boundary (`16384` bytes = 16 KiB) for `.flm.delta` Copy-on-Write overlay pages
/// (`docs/design/training_and_quant.md` §9.2).
///
/// 16 KiB satisfies 4 KiB and 16 KiB OS virtual-memory page sizes (Linux `x86_64/aarch64`, Apple Silicon,
/// Android 16K page-size kernels) as well as `O_DIRECT` and SIMD cache-line alignments.
pub const DELTA_OVERLAY_PAGE_ALIGNMENT: u64 = 16_384;

/// Page size in `usize` bytes (`16384` bytes = 16 KiB).
pub const DELTA_OVERLAY_PAGE_BYTES: usize = 16_384;

/// Canonical file extension for Copy-on-Write delta overlays.
pub const DELTA_OVERLAY_EXTENSION: &str = "flm.delta";

/// Format version stored in `__metadata__` under [`META_DELTA_VERSION`].
pub const DELTA_OVERLAY_VERSION: &str = "1";

/// Metadata key recording the `.flm.delta` format version.
pub const META_DELTA_VERSION: &str = "flm.delta.version";

/// Metadata key recording the immutable base checkpoint SHA-256 digest.
pub const META_DELTA_BASE_DIGEST: &str = "flm.delta.base_digest";

/// Metadata key recording the guaranteed page alignment in bytes (`"16384"`).
pub const META_DELTA_PAGE_ALIGNMENT: &str = "flm.delta.page_alignment";

/// Metadata key recording the total transformer layer count of the base model.
pub const META_DELTA_LAYER_COUNT: &str = "flm.delta.layer_count";

/// Metadata key prefix recording the resolved scale dtype (`"f16"` or `"bf16"`) per overlaid tensor.
pub const META_DELTA_SCALE_DTYPE_PREFIX: &str = "flm.delta.scale_dtype.";

/// Canonical string label for `DType::F16` group scales and biases.
pub const SCALE_DTYPE_F16_LABEL: &str = "f16";

/// Canonical string label for `DType::BF16` group scales and biases (escalated by the subnormal guard).
pub const SCALE_DTYPE_BF16_LABEL: &str = "bf16";

/// Length of the safetensors little-endian `u64` header size prefix.
const HEADER_PREFIX_LEN: usize = 8;

/// ASCII space byte (`0x20`) used to pad the safetensors JSON header to a 16 KiB boundary.
const HEADER_PAD_SPACE: u8 = b' ';

/// Suffix for packed 4-bit weight words in a `.flm.delta` archive.
pub const SUFFIX_WQ: &str = ".w_q";

/// Suffix for 16-bit group scales in a `.flm.delta` archive.
pub const SUFFIX_SCALES: &str = ".scales";

/// Suffix for 16-bit group biases in a `.flm.delta` archive.
pub const SUFFIX_BIASES: &str = ".biases";

/// Aligns a byte offset up to the next multiple of [`DELTA_OVERLAY_PAGE_ALIGNMENT`] (`16384` bytes).
#[inline]
#[must_use]
pub const fn align_up_16kib(offset: u64) -> u64 {
    let mask = DELTA_OVERLAY_PAGE_ALIGNMENT - 1;
    offset.saturating_add(mask) & !mask
}

/// Returns `true` if `offset` is an exact multiple of [`DELTA_OVERLAY_PAGE_ALIGNMENT`] (`16384` bytes).
#[inline]
#[must_use]
pub const fn is_16kib_aligned(offset: u64) -> bool {
    offset.is_multiple_of(DELTA_OVERLAY_PAGE_ALIGNMENT)
}

/// Convert a resolved scale [`DType`] (`F16` or `BF16`) into its metadata label.
///
/// # Errors
/// Returns [`Error::Header`] if `dtype` is neither [`DType::F16`] nor [`DType::BF16`].
pub fn scale_dtype_label(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F16 => Ok(SCALE_DTYPE_F16_LABEL),
        DType::BF16 => Ok(SCALE_DTYPE_BF16_LABEL),
        other => Err(Error::Header(format!(
            "Invalid Affine4 scale_dtype {other:?} for .flm.delta overlay; expected F16 or BF16"
        ))),
    }
}

/// Quantized `Affine4` layer tensor entry stored in a Copy-on-Write `.flm.delta` overlay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaAffine4Payload {
    /// Zero-based decoder layer index ($l \in [0, L)$).
    pub layer_idx: usize,
    /// Canonical logical tensor name (e.g. `"model.layers.0.self_attn.q_proj"`).
    pub tensor_name: String,
    /// Output dimension ($M$).
    pub out_features: usize,
    /// Input dimension ($K$).
    pub in_features: usize,
    /// Quantization group size (e.g. `64`).
    pub group_size: usize,
    /// Resolved 16-bit scale and bias storage type ([`DType::F16`] or subnormal-guarded [`DType::BF16`]).
    pub scale_dtype: DType,
    /// Little-endian packed `u32` nibble words (`[out_features, in_features / 8]`).
    pub w_q_bytes: Vec<u8>,
    /// Little-endian 16-bit (`f16` or `bf16`) scale bytes (`[out_features, in_features / group_size]`).
    pub scales_bytes: Vec<u8>,
    /// Little-endian 16-bit (`f16` or `bf16`) bias bytes (`[out_features, in_features / group_size]`).
    pub biases_bytes: Vec<u8>,
}

impl DeltaAffine4Payload {
    /// Construct a validated [`DeltaAffine4Payload`] from packed `u32` words and 16-bit scale/bias words.
    ///
    /// # Errors
    /// Returns [`Error::Header`] if dimensions or buffer lengths are inconsistent, or if `scale_dtype`
    /// is not [`DType::F16`] / [`DType::BF16`].
    pub fn from_words(
        layer_idx: usize,
        tensor_name: impl Into<String>,
        shape_and_group: (usize, usize, usize),
        scale_dtype: DType,
        w_q_words: &[u32],
        scale_words_16: &[u16],
        bias_words_16: &[u16],
    ) -> Result<Self> {
        let (out_features, in_features, group_size) = shape_and_group;
        let tensor_name = tensor_name.into();
        if scale_dtype_label(scale_dtype)?.is_empty() {
            return Err(Error::Header(format!(
                "DeltaAffine4Payload '{tensor_name}' resolved empty scale_dtype label"
            )));
        }
        if out_features == 0 || in_features == 0 || group_size == 0 {
            return Err(Error::Header(format!(
                "DeltaAffine4Payload '{tensor_name}' requires non-zero dimensions"
            )));
        }
        if !in_features.is_multiple_of(8) || !in_features.is_multiple_of(group_size) {
            return Err(Error::Header(format!(
                "DeltaAffine4Payload '{tensor_name}' in_features={in_features} must be divisible by 8 and group_size={group_size}"
            )));
        }
        let expected_wq_words = out_features.saturating_mul(in_features >> 3);
        let groups_per_row = in_features.div_ceil(group_size);
        let expected_sb_words = out_features.saturating_mul(groups_per_row);

        if w_q_words.len() != expected_wq_words {
            return Err(Error::Header(format!(
                "DeltaAffine4Payload '{tensor_name}' w_q_words len {} != expected {expected_wq_words}",
                w_q_words.len()
            )));
        }
        if scale_words_16.len() != expected_sb_words || bias_words_16.len() != expected_sb_words {
            return Err(Error::Header(format!(
                "DeltaAffine4Payload '{tensor_name}' scale/bias len ({}/{}) != expected {expected_sb_words}",
                scale_words_16.len(),
                bias_words_16.len()
            )));
        }

        let w_q_bytes = bytemuck::cast_slice::<u32, u8>(w_q_words).to_vec();
        let scales_bytes = bytemuck::cast_slice::<u16, u8>(scale_words_16).to_vec();
        let biases_bytes = bytemuck::cast_slice::<u16, u8>(bias_words_16).to_vec();

        Ok(Self {
            layer_idx,
            tensor_name,
            out_features,
            in_features,
            group_size,
            scale_dtype,
            w_q_bytes,
            scales_bytes,
            biases_bytes,
        })
    }
}

/// Descriptor for a single 16 KiB page-aligned tensor slot inside a serialized `.flm.delta` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaAlignedTensorSlot {
    /// Physical safetensors key inside `.flm.delta` (e.g. `"model.layers.1.self_attn.q_proj.w_q"`).
    pub name: String,
    /// Element [`DType`].
    pub dtype: DType,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Start offset relative to the safetensors data section (`data_offsets.0`), guaranteed multiple of `16384`.
    pub relative_data_offset: u64,
    /// Absolute byte offset from the start of the `.flm.delta` file, guaranteed multiple of `16384`.
    pub absolute_file_offset: u64,
    /// Exact byte length of the tensor payload.
    pub byte_len: u64,
}

/// Receipt returned after serializing or verifying a 16 KiB page-aligned `.flm.delta` overlay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaOverlayReceipt {
    /// Base checkpoint SHA-256 digest recorded in the overlay header.
    pub base_digest: String,
    /// Byte offset where the data payload region starts (guaranteed multiple of `16384`).
    pub data_section_offset: u64,
    /// Total file size in bytes (guaranteed multiple of `16384`).
    pub total_file_bytes: u64,
    /// Number of dirty logical `Affine4` projections materialized in the overlay.
    pub dirty_projection_count: usize,
    /// Ordered list of 16 KiB page-aligned physical tensor slots written.
    pub slots: Vec<DeltaAlignedTensorSlot>,
    /// Lowercase hex SHA-256 digest of the complete `.flm.delta` image.
    pub overlay_sha256: String,
}

/// Internal header serializer entry matching the safetensors JSON schema.
#[derive(Serialize)]
struct HeaderJsonEntry {
    dtype: &'static str,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Copy-on-Write (`.flm.delta`) overlay table mapping mutated layer tensors to 16 KiB-aligned pages.
///
/// Unmodified layers are never duplicated in [`FlmDeltaOverlay`]; callers read clean layers directly
/// from the frozen `mmap` base checkpoint and read mutated layers from [`FlmDeltaOverlay`].
#[derive(Debug, Clone)]
pub struct FlmDeltaOverlay {
    base_digest: String,
    num_layers: usize,
    dirty_projections: BTreeMap<String, DeltaAffine4Payload>,
    mutation_count: u64,
}

struct PlannedDeltaSlot<'a> {
    phys_name: String,
    dtype: DType,
    shape_dims: Vec<usize>,
    aligned_start: u64,
    byte_len: u64,
    slice: &'a [u8],
}

type RawDeltaEntry<'a> = (String, DType, Vec<usize>, &'a [u8]);

fn sha256_hex(bytes: &[u8]) -> Result<String> {
    use std::fmt::Write as _;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        write!(&mut out, "{byte:02x}")
            .map_err(|e| Error::Header(format!("Failed to format SHA-256 hex: {e}")))?;
    }
    Ok(out)
}

fn plan_aligned_delta_slots<'a>(
    metadata: &BTreeMap<String, String>,
    raw_entries: Vec<RawDeltaEntry<'a>>,
) -> Result<(Vec<u8>, u64, u64, Vec<PlannedDeltaSlot<'a>>)> {
    let mut header_map: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
    let metadata_val = serde_json::to_value(metadata)?;
    header_map.insert(METADATA_HEADER_KEY.to_owned(), metadata_val);

    let mut current_rel_offset: u64 = 0;
    let mut planned_slots: Vec<PlannedDeltaSlot<'a>> = Vec::with_capacity(raw_entries.len());

    for (phys_name, dtype, shape_dims, slice) in raw_entries {
        let shape = Shape::new(&shape_dims)?;
        let expected_bytes = shape.byte_size(dtype.size_bytes())? as u64;
        let byte_len = slice.len() as u64;
        if byte_len != expected_bytes {
            return Err(Error::Header(format!(
                "Tensor '{phys_name}' payload length {byte_len} != shape byte size {expected_bytes}"
            )));
        }
        let aligned_start = align_up_16kib(current_rel_offset);
        let end_offset = aligned_start.saturating_add(byte_len);
        let entry = HeaderJsonEntry {
            dtype: dtype_header_str(dtype),
            shape: shape_dims.clone(),
            data_offsets: [aligned_start, end_offset],
        };
        header_map.insert(phys_name.clone(), serde_json::to_value(entry)?);
        planned_slots.push(PlannedDeltaSlot {
            phys_name,
            dtype,
            shape_dims,
            aligned_start,
            byte_len,
            slice,
        });
        current_rel_offset = align_up_16kib(end_offset);
    }

    let mut header_bytes = serde_json::to_vec(&header_map)?;
    let unaligned_header_total = (HEADER_PREFIX_LEN + header_bytes.len()) as u64;
    let data_section_offset =
        align_up_16kib(unaligned_header_total).max(DELTA_OVERLAY_PAGE_ALIGNMENT);
    let pad_spaces = usize::try_from(data_section_offset - unaligned_header_total)
        .map_err(|e| Error::Header(e.to_string()))?;
    header_bytes.resize(header_bytes.len() + pad_spaces, HEADER_PAD_SPACE);

    let total_data_bytes = align_up_16kib(current_rel_offset);
    let total_file_bytes = data_section_offset.saturating_add(total_data_bytes);
    Ok((
        header_bytes,
        data_section_offset,
        total_file_bytes,
        planned_slots,
    ))
}

impl FlmDeltaOverlay {
    /// Create a new empty Copy-on-Write `.flm.delta` overlay bound to `base_digest`.
    #[must_use]
    pub fn new(base_digest: impl Into<String>, num_layers: usize) -> Self {
        Self {
            base_digest: base_digest.into(),
            num_layers,
            dirty_projections: BTreeMap::new(),
            mutation_count: 0,
        }
    }

    /// Base checkpoint SHA-256 digest.
    #[must_use]
    pub fn base_digest(&self) -> &str {
        &self.base_digest
    }

    /// Total layers in the underlying model.
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Total number of Copy-on-Write tensor updates applied to this overlay.
    #[must_use]
    pub const fn mutation_count(&self) -> u64 {
        self.mutation_count
    }

    /// Number of distinct logical projections currently stored in the `CoW` overlay.
    #[must_use]
    pub fn dirty_projection_count(&self) -> usize {
        self.dirty_projections.len()
    }

    /// Returns `true` if `tensor_name` has been modified and resides in the `.flm.delta` overlay.
    #[must_use]
    pub fn is_tensor_dirty(&self, tensor_name: &str) -> bool {
        self.dirty_projections.contains_key(tensor_name)
    }

    /// Returns `true` if any projection belonging to `layer_idx` has been modified in the `CoW` overlay.
    #[must_use]
    pub fn is_layer_dirty(&self, layer_idx: usize) -> bool {
        self.dirty_projections
            .values()
            .any(|entry| entry.layer_idx == layer_idx)
    }

    /// Write or overwrite a layer's `Affine4` projection inside the Copy-on-Write overlay.
    ///
    /// # Errors
    /// Returns [`Error::Header`] if `payload.layer_idx >= self.num_layers`.
    pub fn write_cow_affine4(&mut self, payload: DeltaAffine4Payload) -> Result<()> {
        if payload.layer_idx >= self.num_layers {
            return Err(Error::Header(format!(
                "DeltaAffine4Payload layer_idx {} exceeds overlay num_layers {}",
                payload.layer_idx, self.num_layers
            )));
        }
        self.dirty_projections
            .insert(payload.tensor_name.clone(), payload);
        self.mutation_count = self.mutation_count.saturating_add(1);
        Ok(())
    }

    /// Retrieve an overlaid [`DeltaAffine4Payload`] if `tensor_name` was modified.
    #[must_use]
    pub fn get_dirty_affine4(&self, tensor_name: &str) -> Option<&DeltaAffine4Payload> {
        self.dirty_projections.get(tensor_name)
    }

    /// Copy-on-Write resolver: returns the mutated `.flm.delta` payload if `tensor_name` is dirty,
    /// or falls back to `base_payload` without copying if the tensor is clean.
    #[must_use]
    pub fn resolve_affine4_or_base<'a>(
        &'a self,
        tensor_name: &str,
        base_payload: &'a DeltaAffine4Payload,
    ) -> &'a DeltaAffine4Payload {
        self.dirty_projections
            .get(tensor_name)
            .unwrap_or(base_payload)
    }

    fn collect_delta_raw_entries(
        &self,
    ) -> Result<(BTreeMap<String, String>, Vec<RawDeltaEntry<'_>>)> {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            META_DELTA_VERSION.to_owned(),
            DELTA_OVERLAY_VERSION.to_owned(),
        );
        metadata.insert(META_DELTA_BASE_DIGEST.to_owned(), self.base_digest.clone());
        metadata.insert(
            META_DELTA_PAGE_ALIGNMENT.to_owned(),
            DELTA_OVERLAY_PAGE_ALIGNMENT.to_string(),
        );
        metadata.insert(
            META_DELTA_LAYER_COUNT.to_owned(),
            self.num_layers.to_string(),
        );

        let mut raw_entries: Vec<RawDeltaEntry<'_>> =
            Vec::with_capacity(self.dirty_projections.len().saturating_mul(3));

        for (name, proj) in &self.dirty_projections {
            let label = scale_dtype_label(proj.scale_dtype)?;
            metadata.insert(
                format!("{META_DELTA_SCALE_DTYPE_PREFIX}{name}"),
                label.to_owned(),
            );
            let wq_cols = proj.in_features >> 3;
            let groups_per_row = proj.in_features.div_ceil(proj.group_size);

            raw_entries.push((
                format!("{name}{SUFFIX_WQ}"),
                DType::U32,
                vec![proj.out_features, wq_cols],
                proj.w_q_bytes.as_slice(),
            ));
            raw_entries.push((
                format!("{name}{SUFFIX_SCALES}"),
                proj.scale_dtype,
                vec![proj.out_features, groups_per_row],
                proj.scales_bytes.as_slice(),
            ));
            raw_entries.push((
                format!("{name}{SUFFIX_BIASES}"),
                proj.scale_dtype,
                vec![proj.out_features, groups_per_row],
                proj.biases_bytes.as_slice(),
            ));
        }

        Ok((metadata, raw_entries))
    }

    /// Serialize the Copy-on-Write overlay into a 16 KiB (`16384` byte) page-aligned `.flm.delta` image.
    ///
    /// Every tensor payload (`w_q`, `scales`, `biases`) starts at a relative `data_offsets.0` that is an
    /// exact multiple of `16384`, the header is space-padded so the data section starts at an exact
    /// multiple of `16384`, and the trailing bytes are zero-padded to an exact multiple of `16384`.
    ///
    /// # Errors
    /// Returns [`Error::Header`] or [`Error::Json`] if serialization fails.
    pub fn to_aligned_delta_bytes(&self) -> Result<(Vec<u8>, DeltaOverlayReceipt)> {
        let (metadata, raw_entries) = self.collect_delta_raw_entries()?;
        let (header_bytes, data_section_offset, total_file_bytes, planned_slots) =
            plan_aligned_delta_slots(&metadata, raw_entries)?;
        let total_file_bytes_usize =
            usize::try_from(total_file_bytes).map_err(|e| Error::Header(e.to_string()))?;

        let mut file_buf = Vec::with_capacity(total_file_bytes_usize);
        let header_len_u64 = header_bytes.len() as u64;
        file_buf.extend_from_slice(&header_len_u64.to_le_bytes());
        file_buf.extend_from_slice(&header_bytes);

        let mut receipt_slots = Vec::with_capacity(planned_slots.len());
        for slot in planned_slots {
            let abs_start = data_section_offset.saturating_add(slot.aligned_start);
            let abs_start_usize =
                usize::try_from(abs_start).map_err(|e| Error::Header(e.to_string()))?;
            if file_buf.len() < abs_start_usize {
                file_buf.resize(abs_start_usize, 0u8);
            }
            file_buf.extend_from_slice(slot.slice);
            receipt_slots.push(DeltaAlignedTensorSlot {
                name: slot.phys_name,
                dtype: slot.dtype,
                shape: slot.shape_dims,
                relative_data_offset: slot.aligned_start,
                absolute_file_offset: abs_start,
                byte_len: slot.byte_len,
            });
        }

        if file_buf.len() < total_file_bytes_usize {
            file_buf.resize(total_file_bytes_usize, 0u8);
        }

        let overlay_sha256 = sha256_hex(&file_buf)?;
        let receipt = DeltaOverlayReceipt {
            base_digest: self.base_digest.clone(),
            data_section_offset,
            total_file_bytes,
            dirty_projection_count: self.dirty_projections.len(),
            slots: receipt_slots,
            overlay_sha256,
        };

        Ok((file_buf, receipt))
    }

    /// Persist the 16 KiB page-aligned `.flm.delta` overlay atomically to `path`.
    ///
    /// # Errors
    /// Returns an error if serialization or file I/O fails.
    pub fn write_to_path(&self, path: &Path) -> Result<DeltaOverlayReceipt> {
        let (bytes, receipt) = self.to_aligned_delta_bytes()?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = path.with_extension("flm.delta.tmp");
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(receipt)
    }
}

/// Verify that a `.flm.delta` byte image satisfies all 16 KiB alignment invariants.
///
/// Checks that the data section start, every tensor payload offset (`relative` and `absolute`),
/// and total file size are exact multiples of [`DELTA_OVERLAY_PAGE_ALIGNMENT`] (`16384` bytes = 16 KiB).
///
/// # Errors
/// Returns [`Error::Header`] if any offset or length violates 16 KiB alignment or if the safetensors header is invalid.
pub fn verify_delta_overlay_16kib_alignment(bytes: &[u8]) -> Result<DeltaOverlayReceipt> {
    if bytes.len() < DELTA_OVERLAY_PAGE_BYTES || !is_16kib_aligned(bytes.len() as u64) {
        return Err(Error::Header(format!(
            ".flm.delta file size {} is not a positive multiple of 16 KiB ({DELTA_OVERLAY_PAGE_ALIGNMENT})",
            bytes.len()
        )));
    }
    let st = SafeTensors::from_bytes(bytes)?;
    let data_section_offset =
        crate::SafetensorsHeaderPrefix::parse_prefix(bytes)?.data_section_offset();
    if !is_16kib_aligned(data_section_offset) {
        return Err(Error::Header(format!(
            ".flm.delta data_section_offset {data_section_offset} is not 16 KiB aligned"
        )));
    }

    let mut slots = Vec::with_capacity(st.header().tensors.len());
    for (name, info) in &st.header().tensors {
        let rel_start = info.data_offsets.0 as u64;
        let rel_end = info.data_offsets.1 as u64;
        let abs_start = data_section_offset.saturating_add(rel_start);
        if !is_16kib_aligned(rel_start) || !is_16kib_aligned(abs_start) {
            return Err(Error::Header(format!(
                ".flm.delta tensor '{name}' offset (rel={rel_start}, abs={abs_start}) is not 16 KiB ({DELTA_OVERLAY_PAGE_ALIGNMENT}) aligned"
            )));
        }
        slots.push(DeltaAlignedTensorSlot {
            name: name.clone(),
            dtype: info.dtype,
            shape: info.shape.as_slice().to_vec(),
            relative_data_offset: rel_start,
            absolute_file_offset: abs_start,
            byte_len: rel_end.saturating_sub(rel_start),
        });
    }

    let base_digest = st
        .header()
        .metadata
        .get(META_DELTA_BASE_DIGEST)
        .cloned()
        .unwrap_or_else(String::new);

    let overlay_sha256 = sha256_hex(bytes)?;

    let dirty_projection_count = slots
        .iter()
        .filter(|slot| slot.name.ends_with(".w_q"))
        .count();

    Ok(DeltaOverlayReceipt {
        base_digest,
        data_section_offset,
        total_file_bytes: bytes.len() as u64,
        dirty_projection_count,
        slots,
        overlay_sha256,
    })
}

const fn dtype_header_str(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::U32 => "U32",
        DType::U8 | _ => "U8",
    }
}
