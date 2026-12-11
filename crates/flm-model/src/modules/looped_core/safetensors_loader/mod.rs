//! Native `SafeTensors` + `modelopt` (`NVFP4` + `MXFP8` + `BF16`/`F16`/`F32`) checkpoint reader
//! and unified [`InklingWeightReader`] for `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`,
//! `Track L202`).
//!
//! Maps Hugging Face `model.llm.*` tensors lazily from zero-copy mmap'd `SafeTensors` archives
//! (single-file or sharded) onto the exact canonical `Inkling` tensor schema shared by both
//! [`super::InklingGgufRunner`] (CPU) and [`super::InklingGpuRunner`] (Vulkan / `wgpu` / WebGPU),
//! ignoring vision (`model.visual.*`) and MTP (`mtp.*`) auxiliary weights.

#![forbid(unsafe_code)]

pub mod bind;
pub mod quant;
pub mod schema;

use std::{borrow::Cow, collections::BTreeMap, path::Path};

use bind::build_canonical_entries;
use flm_common::{Error, ExpertId, Result};
use flm_quant::NVFP4_SUBBLOCK_ELEMS;
use flm_safetensors::{GgufTensorType, SafeTensors};
use quant::{
    MXFP8_BLOCK_ELEMS, decode_float_slice_f32, deinterleave_w13_row_bytes,
    dequant_modelopt_mxfp8_expert_f32, dequant_modelopt_nvfp4_expert_f32,
    flip_axis0_and_transpose_2d_f32, repack_modelopt_nvfp4_expert, stack_cross_pass_msg_queries,
    transpose_2d_f32,
};
use schema::{
    CanonicalTensorEntry, CanonicalTensorSource, ExpertQuantScheme, F32TransformKind,
    open_inkling_safetensors_archive,
};
pub use schema::{
    FILE_CONFIG_JSON, FILE_HF_QUANT_CONFIG_JSON, is_ignored_auxiliary_tensor,
    is_inkling_safetensors_checkpoint, resolve_safetensors_model_dir,
};

use super::{
    gguf_loader::InklingGgufReader,
    gguf_runner::resolve_unpadded_vocab_size,
    kv_f32::{ONE_F32, ZERO_F32, ZERO_USIZE, arg_err, checked_mul, shape_err},
};
use crate::arch::inkling::InklingLoopConfig;

const TWO_USIZE: usize = 2;
const F32_BYTES: usize = size_of::<f32>();

const ERR_MISSING_ENTRY: &str = "missing canonical Inkling tensor";
const ERR_RANK_MISMATCH: &str = "Inkling tensor rank mismatch";
const ERR_INDEX_OOB: &str = "Inkling tensor slice index out of bounds";
const ERR_SLICE_OOB: &str = "Inkling SafeTensors slice out of bounds";

/// Format-agnostic metadata for one validated canonical `Inkling` tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InklingTensorMeta {
    /// Exposed `GGML` quantization/float type consumed by CPU and GPU runners.
    pub dtype: GgufTensorType,
    /// `GGUF`-ordered dimensions (`[ne0, ne1, ...]`).
    pub dims: Vec<u64>,
    /// Exposed total byte length of the full tensor.
    pub byte_len: usize,
}

/// Validated summary header for an `inkling2_loop` `SafeTensors` checkpoint.
#[derive(Debug, Clone)]
pub struct InklingSafetensorsHeader {
    /// Validated [`InklingLoopConfig`] parsed from `config.json`.
    pub config: InklingLoopConfig,
    /// Number of `modelopt` `NVFP4` stacked expert tensors indexed.
    pub nvfp4_tensor_count: usize,
    /// Number of `modelopt` `MXFP8` stacked expert tensors indexed.
    pub mxfp8_tensor_count: usize,
    /// Total canonical text backbone tensors indexed.
    pub tensor_count: usize,
}

/// Zero-copy mmap-backed lazy `SafeTensors` reader for `thinkingmachines/Inkling-2-Mini`
/// (`inkling2_loop`).
#[derive(Debug)]
pub struct InklingSafetensorsReader {
    header: InklingSafetensorsHeader,
    archive: SafeTensors,
    entries: BTreeMap<String, CanonicalTensorEntry>,
    unpadded_vocab_size: usize,
}

impl InklingSafetensorsReader {
    /// Opens and strictly validates an `inkling2_loop` `SafeTensors` checkpoint directory, shard, or
    /// `model.safetensors.index.json`.
    ///
    /// # Errors
    /// Returns [`Error`] if `config.json` is invalid, shards cannot be mapped, or any required text
    /// tensor/companion fails validation.
    pub fn open(path: &Path) -> Result<Self> {
        let (_model_dir, config, archive, quant_schemes) = open_inkling_safetensors_archive(path)?;
        Self::from_parts(config, archive, &quant_schemes)
    }

    /// Constructs a validated reader from an already-parsed [`InklingLoopConfig`] and mapped
    /// [`SafeTensors`] archive.
    ///
    /// # Errors
    /// Returns [`Error`] if any required text tensor or companion fails validation.
    pub fn from_parts(
        config: InklingLoopConfig,
        archive: SafeTensors,
        quant_schemes: &BTreeMap<String, String>,
    ) -> Result<Self> {
        let (entries, nvfp4_tensor_count, mxfp8_tensor_count) =
            build_canonical_entries(&config, &archive, quant_schemes)?;
        let unpadded_vocab_size = match config.unpadded_vocab_size {
            Some(v) if v > ZERO_USIZE && v <= config.vocab_size => v,
            Some(v) => {
                return Err(Error::Config(format!(
                    "Invalid Inkling unpadded_vocab_size {v} outside 1..={}",
                    config.vocab_size
                )));
            }
            None => config.vocab_size,
        };
        let header = InklingSafetensorsHeader {
            config,
            nvfp4_tensor_count,
            mxfp8_tensor_count,
            tensor_count: entries.len(),
        };
        Ok(Self {
            header,
            archive,
            entries,
            unpadded_vocab_size,
        })
    }

    /// Borrows the validated [`InklingSafetensorsHeader`].
    #[must_use]
    pub const fn header(&self) -> &InklingSafetensorsHeader {
        &self.header
    }

    /// Borrows the validated [`InklingLoopConfig`].
    #[must_use]
    pub const fn config(&self) -> &InklingLoopConfig {
        &self.header.config
    }

    /// Unpadded vocabulary size (`unpadded_vocab_size` or `vocab_size`).
    #[must_use]
    pub const fn unpadded_vocab_size(&self) -> usize {
        self.unpadded_vocab_size
    }

    fn require_entry(&self, name: &str) -> Result<&CanonicalTensorEntry> {
        self.entries
            .get(name)
            .ok_or_else(|| Error::MissingTensor(format!("{ERR_MISSING_ENTRY}: '{name}'")))
    }

    fn read_row_cow<'a>(
        &'a self,
        hf_name: &str,
        row_idx: usize,
        expected_len: usize,
    ) -> Result<Cow<'a, [u8]>> {
        match self.archive.row_bytes(hf_name, ExpertId(row_idx)) {
            Ok(slice) => {
                if slice.len() != expected_len {
                    return Err(Error::Tensor(format!(
                        "{ERR_SLICE_OOB}: '{hf_name}' row {row_idx} len {} != expected {expected_len}",
                        slice.len()
                    )));
                }
                Ok(Cow::Borrowed(slice))
            }
            Err(err) => {
                tracing::trace!(
                    tensor = hf_name,
                    row = row_idx,
                    error = %err,
                    "row not resident in mmap; streaming via read_row_exact"
                );
                let mut buf = vec![0u8; expected_len];
                self.archive
                    .read_row_exact(hf_name, ExpertId(row_idx), &mut buf)?;
                Ok(Cow::Owned(buf))
            }
        }
    }

    /// Returns format-agnostic descriptor metadata for canonical tensor `name`.
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] if `name` is absent.
    pub fn tensor_meta(&self, name: &str) -> Result<InklingTensorMeta> {
        let entry = self.require_entry(name)?;
        Ok(InklingTensorMeta {
            dtype: entry.exposed_dtype,
            dims: entry.dims.clone(),
            byte_len: entry.byte_len,
        })
    }

    /// Reads and decodes a canonical tensor into `Vec<f32>`, applying any required transpose,
    /// flip+transpose, cross-pass stacking, or expert dequantization.
    ///
    /// # Errors
    /// Returns [`Error`] if `name` is absent or decoding/validation fails.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let entry = self.require_entry(name)?;
        match &entry.source {
            CanonicalTensorSource::Direct { hf_name, st_dtype } => {
                let raw = self.archive.tensor_bytes(hf_name)?;
                let info = self
                    .archive
                    .header()
                    .tensor_infos
                    .get(hf_name)
                    .ok_or_else(|| {
                        Error::MissingTensor(format!("{ERR_MISSING_ENTRY}: '{hf_name}'"))
                    })?;
                let numel = info
                    .shape
                    .numel()
                    .map_err(|err| shape_err(format!("'{hf_name}' numel overflow: {err}")))?;
                let mut out = vec![ZERO_F32; numel];
                decode_float_slice_f32(*st_dtype, &raw, &mut out, hf_name)?;
                Ok(out)
            }
            CanonicalTensorSource::TransformedF32 {
                hf_name,
                st_dtype,
                transform,
            } => {
                let raw = self.archive.tensor_bytes(hf_name)?;
                let (rows, cols) = match *transform {
                    F32TransformKind::Transpose2d { rows, cols }
                    | F32TransformKind::FlipAxis0Transpose2d { rows, cols } => (rows, cols),
                };
                let mut decoded = vec![ZERO_F32; checked_mul(rows, cols, hf_name)?];
                decode_float_slice_f32(*st_dtype, &raw, &mut decoded, hf_name)?;
                match *transform {
                    F32TransformKind::Transpose2d { rows, cols } => {
                        transpose_2d_f32(&decoded, rows, cols, hf_name)
                    }
                    F32TransformKind::FlipAxis0Transpose2d { rows, cols } => {
                        flip_axis0_and_transpose_2d_f32(&decoded, rows, cols, hf_name)
                    }
                }
            }
            CanonicalTensorSource::CrossPassMsgQuery {
                q_name,
                q_dtype,
                kv_name,
                kv_dtype,
                core_offset,
                hidden,
            } => {
                let q_info = self
                    .archive
                    .header()
                    .tensor_infos
                    .get(q_name)
                    .ok_or_else(|| {
                        Error::MissingTensor(format!("{ERR_MISSING_ENTRY}: '{q_name}'"))
                    })?;
                let kv_info = self
                    .archive
                    .header()
                    .tensor_infos
                    .get(kv_name)
                    .ok_or_else(|| {
                        Error::MissingTensor(format!("{ERR_MISSING_ENTRY}: '{kv_name}'"))
                    })?;
                let q_numel = q_info
                    .shape
                    .numel()
                    .map_err(|err| shape_err(format!("'{q_name}' numel overflow: {err}")))?;
                let kv_numel = kv_info
                    .shape
                    .numel()
                    .map_err(|err| shape_err(format!("'{kv_name}' numel overflow: {err}")))?;
                let mut q_vals = vec![ZERO_F32; q_numel];
                let mut kv_vals = vec![ZERO_F32; kv_numel];
                let q_raw = self.archive.tensor_bytes(q_name)?;
                decode_float_slice_f32(*q_dtype, &q_raw, &mut q_vals, q_name)?;
                let kv_raw = self.archive.tensor_bytes(kv_name)?;
                decode_float_slice_f32(*kv_dtype, &kv_raw, &mut kv_vals, kv_name)?;
                stack_cross_pass_msg_queries(&q_vals, &kv_vals, *core_offset, *hidden)
            }
            CanonicalTensorSource::Experts { num_experts, .. } => {
                let mut out = Vec::new();
                for e in ZERO_USIZE..*num_experts {
                    out.extend_from_slice(&self.read_expert_slice_f32(name, e)?);
                }
                Ok(out)
            }
        }
    }

    /// Lazily reads and decodes row `row_idx` of a 2D canonical tensor `[row_len, num_rows]`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid rank, OOB `row_idx`, or decode error.
    pub fn read_row_f32(&self, name: &str, row_idx: usize) -> Result<Vec<f32>> {
        let entry = self.require_entry(name)?;
        let [raw_row_len, raw_num_rows] = entry.dims.as_slice() else {
            return Err(shape_err(format!(
                "{ERR_RANK_MISMATCH}: '{name}' has rank {}, expected 2",
                entry.dims.len()
            )));
        };
        let row_len = usize::try_from(*raw_row_len)
            .map_err(|err| shape_err(format!("'{name}' dim0 overflow: {err}")))?;
        let num_rows = usize::try_from(*raw_num_rows)
            .map_err(|err| shape_err(format!("'{name}' dim1 overflow: {err}")))?;
        if row_idx >= num_rows {
            return Err(arg_err(format!(
                "{ERR_INDEX_OOB}: '{name}' row {row_idx} >= {num_rows}"
            )));
        }
        if let CanonicalTensorSource::Direct { hf_name, st_dtype } = &entry.source {
            let row_bytes = checked_mul(row_len, st_dtype.size_bytes(), hf_name)?;
            let raw = self.read_row_cow(hf_name, row_idx, row_bytes)?;
            let mut out = vec![ZERO_F32; row_len];
            decode_float_slice_f32(*st_dtype, &raw, &mut out, hf_name)?;
            Ok(out)
        } else {
            let full = self.read_tensor_f32(name)?;
            let start = checked_mul(row_idx, row_len, name)?;
            let slice = full
                .get(start..start + row_len)
                .ok_or_else(|| Error::Tensor(format!("{ERR_SLICE_OOB}: '{name}' row {row_idx}")))?;
            Ok(slice.to_vec())
        }
    }

    /// Reads raw bytes for a slice `[byte_start..byte_start + byte_len]` of a linear weight matrix.
    ///
    /// # Errors
    /// Returns [`Error`] on missing tensor or out-of-bounds range.
    pub fn read_linear_raw_slice(
        &self,
        name: &str,
        byte_start: usize,
        byte_len: usize,
    ) -> Result<Cow<'_, [u8]>> {
        let entry = self.require_entry(name)?;
        let end = byte_start
            .checked_add(byte_len)
            .ok_or_else(|| shape_err("linear raw slice end overflow".to_owned()))?;
        if let CanonicalTensorSource::Direct { hf_name, .. } = &entry.source {
            match self.archive.tensor_bytes(hf_name)? {
                Cow::Borrowed(all) => {
                    let slice = all.get(byte_start..end).ok_or_else(|| {
                        Error::Tensor(format!("{ERR_SLICE_OOB}: '{hf_name}' {byte_start}..{end}"))
                    })?;
                    Ok(Cow::Borrowed(slice))
                }
                Cow::Owned(all) => {
                    let slice = all.get(byte_start..end).ok_or_else(|| {
                        Error::Tensor(format!("{ERR_SLICE_OOB}: '{hf_name}' {byte_start}..{end}"))
                    })?;
                    Ok(Cow::Owned(slice.to_vec()))
                }
            }
        } else {
            let vals = self.read_tensor_f32(name)?;
            let all_bytes: &[u8] = bytemuck::cast_slice(&vals);
            let slice = all_bytes.get(byte_start..end).ok_or_else(|| {
                Error::Tensor(format!("{ERR_SLICE_OOB}: '{name}' {byte_start}..{end}"))
            })?;
            Ok(Cow::Owned(slice.to_vec()))
        }
    }

    /// Lazily reads one expert's canonical raw byte slice (native `GGML_TYPE_NVFP4` for `NVFP4`,
    /// exact `F32` bytes for `MXFP8` or non-64-aligned `NVFP4`, and `BF16`/`F16`/`F32` bytes for
    /// unquantized experts), returning `(raw_bytes, slice_elems)`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid expert index, missing companion, or non-finite values.
    pub fn read_expert_raw_bytes(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Result<(Cow<'_, [u8]>, usize)> {
        let entry = self.require_entry(name)?;
        let CanonicalTensorSource::Experts {
            hf_name,
            is_w13,
            num_experts,
            rows,
            cols,
            scheme,
        } = &entry.source
        else {
            return Err(shape_err(format!(
                "'{name}' is not a 3D stacked expert tensor"
            )));
        };
        if expert_idx >= *num_experts {
            return Err(arg_err(format!(
                "{ERR_INDEX_OOB}: '{name}' expert {expert_idx} >= {num_experts}"
            )));
        }
        let slice_elems = checked_mul(*rows, *cols, hf_name)?;
        match scheme {
            ExpertQuantScheme::Unquantized { dtype } => {
                let row_bytes = checked_mul(*cols, dtype.size_bytes(), hf_name)?;
                let exp_bytes = checked_mul(*rows, row_bytes, hf_name)?;
                let exp_raw = self.read_row_cow(hf_name, expert_idx, exp_bytes)?;
                if *is_w13 {
                    let reordered =
                        deinterleave_w13_row_bytes(&exp_raw, *rows, row_bytes, hf_name)?;
                    Ok((Cow::Owned(reordered), slice_elems))
                } else {
                    Ok((exp_raw, slice_elems))
                }
            }
            ExpertQuantScheme::ModeloptNvfp4 {
                scale_name,
                outer_scales,
                native_ggml_nvfp4,
            } => {
                let packed_exp_bytes = checked_mul(*rows, cols.div_euclid(TWO_USIZE), hf_name)?;
                let scale_exp_bytes =
                    checked_mul(*rows, cols.div_euclid(NVFP4_SUBBLOCK_ELEMS), scale_name)?;
                let packed = self.read_row_cow(hf_name, expert_idx, packed_exp_bytes)?;
                let scales = self.read_row_cow(scale_name, expert_idx, scale_exp_bytes)?;
                if *native_ggml_nvfp4 {
                    let repacked = repack_modelopt_nvfp4_expert(
                        &packed, &scales, *rows, *cols, *is_w13, hf_name,
                    )?;
                    Ok((Cow::Owned(repacked), slice_elems))
                } else {
                    let outer = *outer_scales
                        .get(expert_idx)
                        .ok_or_else(|| shape_err("NVFP4 outer_scale OOB".to_owned()))?;
                    let vals = dequant_modelopt_nvfp4_expert_f32(
                        &packed, &scales, outer, *rows, *cols, *is_w13, hf_name,
                    )?;
                    Ok((Cow::Owned(f32_vec_to_le_bytes(&vals)), slice_elems))
                }
            }
            ExpertQuantScheme::ModeloptMxfp8 { scale_name } => {
                let w_exp_bytes = checked_mul(*rows, *cols, hf_name)?;
                let s_exp_bytes =
                    checked_mul(*rows, cols.div_euclid(MXFP8_BLOCK_ELEMS), scale_name)?;
                let weights = self.read_row_cow(hf_name, expert_idx, w_exp_bytes)?;
                let scales = self.read_row_cow(scale_name, expert_idx, s_exp_bytes)?;
                let vals = dequant_modelopt_mxfp8_expert_f32(
                    &weights, &scales, *rows, *cols, *is_w13, hf_name,
                )?;
                Ok((Cow::Owned(f32_vec_to_le_bytes(&vals)), slice_elems))
            }
        }
    }

    /// Lazily reads and dequantizes a single expert slice `expert_idx` into `Vec<f32>`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid expert index or decoding/validation failure.
    pub fn read_expert_slice_f32(&self, name: &str, expert_idx: usize) -> Result<Vec<f32>> {
        let entry = self.require_entry(name)?;
        let CanonicalTensorSource::Experts {
            hf_name,
            is_w13,
            num_experts,
            rows,
            cols,
            scheme,
        } = &entry.source
        else {
            return Err(shape_err(format!(
                "'{name}' is not a 3D stacked expert tensor"
            )));
        };
        if expert_idx >= *num_experts {
            return Err(arg_err(format!(
                "{ERR_INDEX_OOB}: '{name}' expert {expert_idx} >= {num_experts}"
            )));
        }
        match scheme {
            ExpertQuantScheme::Unquantized { dtype } => {
                let (raw, elems) = self.read_expert_raw_bytes(name, expert_idx)?;
                let mut out = vec![ZERO_F32; elems];
                decode_float_slice_f32(*dtype, &raw, &mut out, hf_name)?;
                Ok(out)
            }
            ExpertQuantScheme::ModeloptNvfp4 {
                scale_name,
                outer_scales,
                ..
            } => {
                let packed_exp_bytes = checked_mul(*rows, cols.div_euclid(TWO_USIZE), hf_name)?;
                let scale_exp_bytes =
                    checked_mul(*rows, cols.div_euclid(NVFP4_SUBBLOCK_ELEMS), scale_name)?;
                let packed = self.read_row_cow(hf_name, expert_idx, packed_exp_bytes)?;
                let scales = self.read_row_cow(scale_name, expert_idx, scale_exp_bytes)?;
                let outer = *outer_scales
                    .get(expert_idx)
                    .ok_or_else(|| shape_err("NVFP4 outer_scale OOB".to_owned()))?;
                dequant_modelopt_nvfp4_expert_f32(
                    &packed, &scales, outer, *rows, *cols, *is_w13, hf_name,
                )
            }
            ExpertQuantScheme::ModeloptMxfp8 { scale_name } => {
                let w_exp_bytes = checked_mul(*rows, *cols, hf_name)?;
                let s_exp_bytes =
                    checked_mul(*rows, cols.div_euclid(MXFP8_BLOCK_ELEMS), scale_name)?;
                let weights = self.read_row_cow(hf_name, expert_idx, w_exp_bytes)?;
                let scales = self.read_row_cow(scale_name, expert_idx, s_exp_bytes)?;
                dequant_modelopt_mxfp8_expert_f32(&weights, &scales, *rows, *cols, *is_w13, hf_name)
            }
        }
    }

    /// Reads the `F32` outer scale `outer_scale[expert_idx]` paired with a `NVFP4` expert tensor.
    ///
    /// # Errors
    /// Returns [`Error`] if `name` is not an `NVFP4` expert tensor or `expert_idx` is out of bounds.
    pub fn read_nvfp4_expert_scale(&self, name: &str, expert_idx: usize) -> Result<f32> {
        let entry = self.require_entry(name)?;
        match &entry.source {
            CanonicalTensorSource::Experts {
                scheme: ExpertQuantScheme::ModeloptNvfp4 { outer_scales, .. },
                ..
            } => outer_scales.get(expert_idx).copied().ok_or_else(|| {
                arg_err(format!(
                    "{ERR_INDEX_OOB}: NVFP4 scale '{name}'[{expert_idx}]"
                ))
            }),
            _ => Ok(ONE_F32),
        }
    }
}

fn f32_vec_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len().saturating_mul(F32_BYTES));
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// Unified checkpoint reader supporting both `GGUF` and Hugging Face `SafeTensors` (`modelopt`
/// `NVFP4` + `MXFP8` + `BF16`/`F16`/`F32`) for `Inkling-2-Mini` (`inkling2_loop`).
#[derive(Debug)]
pub enum InklingWeightReader {
    /// Zero-copy `GGUF` checkpoint reader.
    Gguf(InklingGgufReader),
    /// Zero-copy `SafeTensors` checkpoint reader.
    Safetensors(InklingSafetensorsReader),
}

impl InklingWeightReader {
    /// Opens an `inkling2_loop` checkpoint from either a `.gguf` file, a `.safetensors` file /
    /// index, or a model directory containing either format.
    ///
    /// # Errors
    /// Returns [`Error`] if neither format can be opened or validation fails.
    pub fn open_auto(path: &Path) -> Result<Self> {
        if is_inkling_safetensors_checkpoint(path) {
            return Self::open_safetensors(path);
        }
        Self::open_gguf(path)
    }

    /// Opens an `inkling2_loop` `.gguf` checkpoint.
    ///
    /// # Errors
    /// Returns [`Error`] on mapping or validation failure.
    pub fn open_gguf(path: &Path) -> Result<Self> {
        Ok(Self::Gguf(InklingGgufReader::open(path)?))
    }

    /// Opens an `inkling2_loop` `SafeTensors` checkpoint directory, shard, or index.
    ///
    /// # Errors
    /// Returns [`Error`] on mapping or validation failure.
    pub fn open_safetensors(path: &Path) -> Result<Self> {
        Ok(Self::Safetensors(InklingSafetensorsReader::open(path)?))
    }

    /// Borrows the validated [`InklingLoopConfig`].
    #[must_use]
    pub const fn config(&self) -> &InklingLoopConfig {
        match self {
            Self::Gguf(r) => r.config(),
            Self::Safetensors(r) => r.config(),
        }
    }

    /// Resolves the validated unpadded vocabulary size.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if unpadded vocabulary metadata is invalid.
    pub fn unpadded_vocab_size(&self) -> Result<usize> {
        match self {
            Self::Gguf(r) => resolve_unpadded_vocab_size(r),
            Self::Safetensors(r) => Ok(r.unpadded_vocab_size()),
        }
    }

    /// Returns `true` when backed by a `SafeTensors` checkpoint.
    #[must_use]
    pub const fn is_safetensors(&self) -> bool {
        matches!(self, Self::Safetensors(_))
    }

    /// Number of `NVFP4` expert tensors indexed in the checkpoint.
    #[must_use]
    pub const fn nvfp4_tensor_count(&self) -> usize {
        match self {
            Self::Gguf(r) => r.header().nvfp4_tensor_count,
            Self::Safetensors(r) => r.header().nvfp4_tensor_count,
        }
    }

    /// Number of `MXFP8` expert tensors indexed in the checkpoint (`0` for GGUF).
    #[must_use]
    pub const fn mxfp8_tensor_count(&self) -> usize {
        match self {
            Self::Gguf(_) => ZERO_USIZE,
            Self::Safetensors(r) => r.header().mxfp8_tensor_count,
        }
    }

    /// Borrows the underlying [`InklingGgufReader`] when backed by `GGUF`.
    #[must_use]
    pub const fn gguf_reader(&self) -> Option<&InklingGgufReader> {
        match self {
            Self::Gguf(r) => Some(r),
            Self::Safetensors(_) => None,
        }
    }

    /// Borrows the underlying [`InklingSafetensorsReader`] when backed by `SafeTensors`.
    #[must_use]
    pub const fn safetensors_reader(&self) -> Option<&InklingSafetensorsReader> {
        match self {
            Self::Gguf(_) => None,
            Self::Safetensors(r) => Some(r),
        }
    }

    /// Returns format-agnostic descriptor metadata for canonical tensor `name`.
    ///
    /// # Errors
    /// Returns [`Error::MissingTensor`] if `name` is absent.
    pub fn tensor_meta(&self, name: &str) -> Result<InklingTensorMeta> {
        match self {
            Self::Gguf(r) => {
                let desc = r.require_desc(name)?;
                Ok(InklingTensorMeta {
                    dtype: desc.ggml_type,
                    dims: desc.dimensions.clone(),
                    byte_len: desc.byte_len,
                })
            }
            Self::Safetensors(r) => r.tensor_meta(name),
        }
    }

    /// Reads and decodes canonical tensor `name` into `Vec<f32>`.
    ///
    /// # Errors
    /// Returns [`Error`] on missing tensor or decode failure.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        match self {
            Self::Gguf(r) => r.read_tensor_f32(name),
            Self::Safetensors(r) => r.read_tensor_f32(name),
        }
    }

    /// Lazily reads and decodes row `row_idx` of a 2D canonical tensor.
    ///
    /// # Errors
    /// Returns [`Error`] on rank/bounds mismatch or decode failure.
    pub fn read_row_f32(&self, name: &str, row_idx: usize) -> Result<Vec<f32>> {
        match self {
            Self::Gguf(r) => r.read_row_f32(name, row_idx),
            Self::Safetensors(r) => r.read_row_f32(name, row_idx),
        }
    }

    /// Reads raw bytes for a slice `[byte_start..byte_start + byte_len]` of a linear weight tensor.
    ///
    /// # Errors
    /// Returns [`Error`] on missing tensor or out-of-bounds range.
    pub fn read_linear_raw_slice(
        &self,
        name: &str,
        byte_start: usize,
        byte_len: usize,
    ) -> Result<Cow<'_, [u8]>> {
        match self {
            Self::Gguf(r) => {
                let raw_all = r.store().tensor_bytes(name)?;
                let end = byte_start
                    .checked_add(byte_len)
                    .ok_or_else(|| shape_err("linear raw slice end overflow".to_owned()))?;
                let slice = raw_all
                    .get(byte_start..end)
                    .ok_or_else(|| shape_err(format!("tensor '{name}' slice OOB")))?;
                Ok(Cow::Borrowed(slice))
            }
            Self::Safetensors(r) => r.read_linear_raw_slice(name, byte_start, byte_len),
        }
    }

    /// Lazily reads one expert slice's raw canonical bytes (`(bytes, slice_elems)`).
    ///
    /// # Errors
    /// Returns [`Error`] on invalid rank, OOB `expert_idx`, or decode/repack error.
    pub fn read_expert_raw_bytes(
        &self,
        name: &str,
        expert_idx: usize,
    ) -> Result<(Cow<'_, [u8]>, usize)> {
        match self {
            Self::Gguf(r) => {
                let desc = r.require_desc(name)?;
                let (slice, elems) = r.expert_raw_slice(desc, name, expert_idx)?;
                Ok((Cow::Borrowed(slice), elems))
            }
            Self::Safetensors(r) => r.read_expert_raw_bytes(name, expert_idx),
        }
    }

    /// Lazily reads and dequantizes a single expert slice into `Vec<f32>`.
    ///
    /// # Errors
    /// Returns [`Error`] on invalid expert index or decoding failure.
    pub fn read_expert_slice_f32(&self, name: &str, expert_idx: usize) -> Result<Vec<f32>> {
        match self {
            Self::Gguf(r) => r.read_expert_slice_f32(name, expert_idx),
            Self::Safetensors(r) => r.read_expert_slice_f32(name, expert_idx),
        }
    }

    /// Reads the `F32` outer scale `scale[expert_idx]` paired with an `NVFP4` expert tensor.
    ///
    /// # Errors
    /// Returns [`Error`] on missing/invalid scale or OOB `expert_idx`.
    pub fn read_nvfp4_expert_scale(&self, name: &str, expert_idx: usize) -> Result<f32> {
        match self {
            Self::Gguf(r) => r.read_nvfp4_expert_scale(name, expert_idx),
            Self::Safetensors(r) => r.read_nvfp4_expert_scale(name, expert_idx),
        }
    }

    /// Fast-path zero-copy contiguous expert bank slice for `GGUF` when experts are tightly packed;
    /// returns `Ok(None)` for `SafeTensors` so callers use per-expert lazy reading/repacking.
    ///
    /// # Errors
    /// Returns [`Error`] if the `GGUF` slice range is out of bounds.
    pub fn read_expert_bank_contiguous(
        &self,
        name: &str,
        base: usize,
        count: usize,
        exp_bytes: usize,
    ) -> Result<Option<&[u8]>> {
        match self {
            Self::Gguf(r) => {
                let bank_bytes = checked_mul(count, exp_bytes, "bank_bytes")?;
                let start = checked_mul(base, exp_bytes, "bank raw start")?;
                let all_raw = r.store().tensor_bytes(name)?;
                let slice = all_raw
                    .get(start..start + bank_bytes)
                    .ok_or_else(|| shape_err(format!("expert bank slice OOB for '{name}'")))?;
                Ok(Some(slice))
            }
            Self::Safetensors(_) => Ok(None),
        }
    }
}
