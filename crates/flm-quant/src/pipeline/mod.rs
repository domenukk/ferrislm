//! Streaming `flm quantize` pipeline and verify pass (`L74.B.1`, `L74.B.2`, `L74.I.2`).
//!
//! Implements header-only `--plan-only` admission, policy-resolver couplings (`L74.I.2`),
//! pre-rename verification, and the tiny-checkpoint loader (`docs/design/training_and_quant.md` §3.4, §3.6).

pub mod couplings;
pub mod model;

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub use couplings::{
    CONFIG_JSON_FILENAME, META_BASE_DIGEST_SHA256, META_PREROUTER_STALE,
    META_PREROUTER_STALE_REASON, META_PREROUTER_TRAINED_BASE_DIGEST, PrerouterSpeculationPolicy,
    detect_tied_word_embeddings, estimate_quantized_output_bytes, evaluate_prerouter_staleness,
    find_colocated_prerouter, inspect_prerouter_speculation_policy, query_destination_free_bytes,
};
use flm_common::{
    DType, Shape,
    policy::DeviceProfile,
    resource_plan::{
        Admission, ArchiveHeaderSummary, ByteShortfall, DEFAULT_JOB_HEADROOM_BYTES,
        HEADER_PREFIX_LEN, HeaderByteReader, JobSpec, QuantizeJobParams, RefusalReason,
        plan_and_admit_job,
    },
};
use flm_safetensors::{
    AtomicFileSafeTensorsWriter, DeclaredTensor, Header, SafeTensors, TENSOR_PAYLOAD_ALIGNMENT,
    WriterProvenance, WriterReceipt,
};
pub use model::{LoadedMatrix, TinyCheckpointModel};
use sha2::{Digest, Sha256};

use crate::{
    affine8::{dequant_affine8_row, estimate_group_scale_bias_affine8, quantize_affine8},
    convert::{bf16_bytes_to_f32_vec, f16_bytes_to_f32_vec, f32_to_bf16_bits, f32_to_f16_bits},
    dequant::dequant_affine_row,
    error::QuantError,
    format::{BYTES_PER_U32, GROUP_SIZE, num_groups, packed_affine8_row_words, packed_row_words},
    iq4_nl::{BlockIQ4_NL, dequantize_row_iq4_nl, quantize_row_iq4_nl},
    k_quants::{BlockQ4_K, dequantize_row_q4_k, quantize_row_q4_k},
    policy::{PolicyDecision, QuantizationPolicyTable, WeightScheme},
    q8_act::{encode_iq4_nl_block_into, encode_q4_k_block_into},
    quantize::{
        Estimator, estimate_group_scale_bias, is_f16_subnormal, quantize_affine4,
        resolve_scale_dtype,
    },
};

/// Metadata key prefix recording the resolved [`WeightScheme`] for each logical tensor.
pub const META_TENSOR_SCHEME_PREFIX: &str = "flm.scheme.";

/// Metadata key prefix recording the logical `in_features` count for block-quantized tensors.
pub const META_TENSOR_IN_FEATURES_PREFIX: &str = "flm.in_features.";

/// Metadata key prefix recording the per-tensor reconstruction MSE computed during verification.
pub const META_TENSOR_MSE_PREFIX: &str = "flm.mse.";

/// Metadata key prefix recording the per-tensor scale storage dtype (`"f16"` or `"bf16"`).
pub const META_TENSOR_SCALE_DTYPE_PREFIX: &str = "flm.scale_dtype.";

/// Canonical metadata string for `f16` scale dtype.
pub const SCALE_DTYPE_STR_F16: &str = "f16";

/// Canonical metadata string for `bf16` scale dtype.
pub const SCALE_DTYPE_STR_BF16: &str = "bf16";

/// Return the canonical safetensors metadata string (`"f16"` or `"bf16"`) for a scale dtype.
#[must_use]
pub const fn scale_dtype_as_str(dtype: DType) -> &'static str {
    match dtype {
        DType::BF16 => SCALE_DTYPE_STR_BF16,
        _ => SCALE_DTYPE_STR_F16,
    }
}

/// Header-only file reader that tracks header vs payload bytes read (`L74.B.1`).
///
/// Used to prove `--plan-only` touches `0` tensor payload bytes.
#[derive(Debug)]
pub struct FileHeaderReader {
    path: PathBuf,
    file_len: u64,
    payload_base_hint: AtomicU64,
    header_bytes_read: AtomicU64,
    tensor_payload_bytes_read: AtomicU64,
}

impl FileHeaderReader {
    /// Open `path` and inspect its file metadata without reading any tensor bytes.
    ///
    /// # Errors
    /// Returns [`QuantError::Io`] if opening or querying file metadata fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, QuantError> {
        let p = path.as_ref().to_path_buf();
        let file =
            File::open(&p).map_err(|e| QuantError::Io(format!("open {}: {e}", p.display())))?;
        let file_len = file
            .metadata()
            .map_err(|e| QuantError::Io(format!("metadata {}: {e}", p.display())))?
            .len();
        Ok(Self {
            path: p,
            file_len,
            payload_base_hint: AtomicU64::new(u64::MAX),
            header_bytes_read: AtomicU64::new(0),
            tensor_payload_bytes_read: AtomicU64::new(0),
        })
    }

    /// Total header bytes read (`0..8 + header_len`).
    #[must_use]
    pub fn header_bytes_read(&self) -> u64 {
        self.header_bytes_read.load(Ordering::Relaxed)
    }

    /// Total tensor payload bytes read (`>= 8 + header_len`). Guaranteed `0` during `--plan-only`.
    #[must_use]
    pub fn tensor_payload_bytes_read(&self) -> u64 {
        self.tensor_payload_bytes_read.load(Ordering::Relaxed)
    }
}

impl HeaderByteReader for FileHeaderReader {
    fn archive_len(&self) -> u64 {
        self.file_len
    }

    fn read_header_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
        let mut f = File::open(&self.path).map_err(flm_common::Error::Io)?;
        f.seek(SeekFrom::Start(offset))
            .map_err(flm_common::Error::Io)?;
        f.read_exact(buf).map_err(flm_common::Error::Io)?;

        if offset == 0 && buf.len() == HEADER_PREFIX_LEN {
            let mut prefix = [0_u8; HEADER_PREFIX_LEN];
            prefix.copy_from_slice(buf);
            let h_len = u64::from_le_bytes(prefix);
            self.payload_base_hint.store(
                (HEADER_PREFIX_LEN as u64).saturating_add(h_len),
                Ordering::Relaxed,
            );
        }
        let end = offset.saturating_add(buf.len() as u64);
        let payload_base = self.payload_base_hint.load(Ordering::Relaxed);
        if end <= payload_base {
            self.header_bytes_read
                .fetch_add(buf.len() as u64, Ordering::Relaxed);
        } else {
            let payload_read = end.saturating_sub(payload_base.max(offset));
            self.tensor_payload_bytes_read
                .fetch_add(payload_read, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// Request parameters for [`plan_quantize_checkpoint`] and [`quantize_checkpoint`] (`L74.B.1`, `L74.I.2`).
#[derive(Debug, Clone)]
pub struct QuantizeJobRequest {
    /// Source safetensors file path.
    pub src_path: PathBuf,
    /// Destination safetensors file path.
    pub dst_path: PathBuf,
    /// Versioned per-tensor policy table.
    pub policy: QuantizationPolicyTable,
    /// Whether `config.json` ties `lm_head` to `embed_tokens`.
    pub tie_word_embeddings: bool,
    /// Row block height used during streaming quantization (`DEFAULT_QUANTIZE_ROW_BLOCK = 256`).
    pub row_block_rows: usize,
    /// If `true`, computes the resource plan and policy resolution from the header only (`0` payload bytes read) and exits without writing `dst_path`.
    pub plan_only: bool,
    /// Exact CLI or API command string recorded in `__metadata__`.
    pub command_line: String,
    /// Target device profile for admission gating (`L74.0.1`).
    pub device_profile: DeviceProfile,
    /// Available free space cap on the destination filesystem in bytes (min-combined with `fs4::available_space`).
    pub available_scratch_disk_bytes: u64,
}

/// Result of the header-only planning phase (`--plan-only`, `L74.B.1` & `L74.I.2`).
#[derive(Debug, Clone)]
pub struct QuantizePlanOutcome {
    /// Parsed archive header summary.
    pub header_summary: ArchiveHeaderSummary,
    /// Pre-flight [`Admission`] decision (`Admitted` or `Refused` with [`ByteShortfall`]).
    pub admission: Admission,
    /// Per-tensor resolved policy decisions.
    pub decisions: Vec<PolicyDecision>,
    /// Number of header bytes read from `src_path`.
    pub header_bytes_read: u64,
    /// Number of tensor payload bytes read during planning (`0`).
    pub tensor_payload_bytes_read: u64,
}

/// Complete receipt returned by [`quantize_checkpoint`].
#[derive(Debug, Clone)]
pub struct QuantizeJobReceipt {
    /// Pre-flight planning outcome.
    pub plan_outcome: QuantizePlanOutcome,
    /// Writer receipt if `plan_only == false`.
    pub writer_receipt: Option<WriterReceipt>,
    /// Number of output tensors verified by reopening with [`SafeTensors::open`].
    pub verified_tensor_count: usize,
    /// Whether all output tensor payloads were verified to start on a 4096-byte boundary.
    pub verified_4096_aligned: bool,
    /// Largest host row-block working set bytes allocated during streaming quantization.
    pub peak_row_working_set_bytes: u64,
    /// Per-tensor reconstruction mean-squared error (`dequant(quantize(W))` vs `W`).
    pub per_tensor_mse: BTreeMap<String, f64>,
}

/// Run the pre-flight header-only planner (`--plan-only`) for `req` (`L74.B.1`, `L74.I.2`).
///
/// Reads only the safetensors header without touching any tensor payload byte (`tensor_payload_bytes_read == 0`).
/// Enforces:
/// - **(a)** Tied `lm_head` detection (`detect_tied_word_embeddings`) and mixed-scheme refusal (`QuantError::TiedEmbeddingSchemeMismatch`).
/// - **(c)** Destination capacity pre-flight check (`estimate_quantized_output_bytes` + `query_destination_free_bytes` via `fs4::available_space`).
///
/// # Errors
/// Returns [`QuantError`] if the header is invalid, tied embeddings disagree on scheme, or I/O fails.
pub fn plan_quantize_checkpoint(
    req: &QuantizeJobRequest,
) -> Result<QuantizePlanOutcome, QuantError> {
    let reader = FileHeaderReader::open(&req.src_path)?;
    let row_block = req.row_block_rows.max(1);
    let summary = ArchiveHeaderSummary::parse_header_only(&reader, row_block)
        .map_err(|e| QuantError::Io(e.to_string()))?;

    let header_len = byte_len_to_usize(summary.header_bytes, "safetensors header length")?;
    let mut header_buf = vec![0_u8; header_len];
    reader
        .read_header_at(0, &mut header_buf)
        .map_err(|e| QuantError::Io(e.to_string()))?;
    let archive_len = byte_len_to_usize(reader.archive_len(), "safetensors archive length")?;
    let parsed_header =
        Header::parse(&header_buf, archive_len).map_err(|e| QuantError::Io(e.to_string()))?;

    let effective_tie =
        detect_tied_word_embeddings(&req.src_path, &parsed_header, req.tie_word_embeddings);

    let tensor_pairs: Vec<(&str, &[usize])> = parsed_header
        .tensors
        .iter()
        .map(|(name, desc)| (name.as_str(), desc.shape.as_slice()))
        .collect();
    let decisions = req
        .policy
        .resolve_checkpoint_tensors(&tensor_pairs, effective_tie)?;

    let estimated_output_bytes = estimate_quantized_output_bytes(&parsed_header, &decisions);
    let effective_free_disk_bytes =
        query_destination_free_bytes(&req.dst_path, req.available_scratch_disk_bytes)?;

    let job_spec = JobSpec::Quantize(QuantizeJobParams {
        source_bpw_den: 16,
        target_bpw_num: 5,
        row_block_rows: row_block,
        use_device_kernel: false,
        is_background_service: false,
    });
    let mut admission = plan_and_admit_job(
        &summary,
        None,
        false,
        &job_spec,
        &req.device_profile,
        effective_free_disk_bytes,
        DEFAULT_JOB_HEADROOM_BYTES,
    );
    admission = reconcile_output_disk_admission(
        admission,
        req,
        estimated_output_bytes,
        effective_free_disk_bytes,
    );

    Ok(QuantizePlanOutcome {
        header_summary: summary,
        admission,
        decisions,
        header_bytes_read: reader.header_bytes_read(),
        tensor_payload_bytes_read: reader.tensor_payload_bytes_read(),
    })
}

const fn reconcile_output_disk_admission(
    mut admission: Admission,
    req: &QuantizeJobRequest,
    estimated_output_bytes: u64,
    effective_free_disk_bytes: u64,
) -> Admission {
    // Ensure the 4096-aligned output file size (fourth plan term) is enforced against effective_free_disk_bytes
    let mut plan = *admission.plan();
    if estimated_output_bytes > plan.scratch_disk_bytes {
        plan.scratch_disk_bytes = estimated_output_bytes;
        plan.breakdown.scratch_disk_bytes = estimated_output_bytes;
    }
    if plan.scratch_disk_bytes > effective_free_disk_bytes {
        let disk_shortfall = plan
            .scratch_disk_bytes
            .saturating_sub(effective_free_disk_bytes);
        let (host_shortfall, device_shortfall, host_cap, device_cap) = match admission {
            Admission::Refused { shortfall, .. } => (
                shortfall.host_shortfall_bytes,
                shortfall.device_shortfall_bytes,
                shortfall.effective_host_cap_bytes,
                shortfall.effective_device_cap_bytes,
            ),
            Admission::Admitted(_) => {
                let cap = req
                    .device_profile
                    .memory
                    .available_budget_bytes
                    .saturating_sub(DEFAULT_JOB_HEADROOM_BYTES);
                (0, 0, cap, cap)
            }
        };
        let reason = if host_shortfall > 0 || device_shortfall > 0 {
            RefusalReason::MultipleCapsExceeded
        } else {
            RefusalReason::ScratchDiskExceeded
        };
        admission = Admission::Refused {
            plan,
            shortfall: ByteShortfall {
                host_shortfall_bytes: host_shortfall,
                device_shortfall_bytes: device_shortfall,
                scratch_disk_shortfall_bytes: disk_shortfall,
                effective_host_cap_bytes: host_cap,
                effective_device_cap_bytes: device_cap,
                available_scratch_disk_bytes: effective_free_disk_bytes,
            },
            reason,
            breakdown: plan.breakdown,
        };
    } else if let Admission::Admitted(_) = admission {
        admission = Admission::Admitted(plan);
    }
    admission
}

/// Convert a `u64` byte length to `usize`, failing loudly instead of truncating on narrow targets.
fn byte_len_to_usize(len: u64, what: &str) -> Result<usize, QuantError> {
    usize::try_from(len)
        .map_err(|err| QuantError::CastError(format!("{what} {len} does not fit in usize: {err}")))
}

/// Convert an element count to `f64` for MSE normalisation without silent precision loss.
pub(crate) fn element_count_f64(count: usize) -> Result<f64, QuantError> {
    u32::try_from(count).map(f64::from).map_err(|err| {
        QuantError::CastError(format!(
            "element count {count} exceeds the exactly representable u32 range: {err}"
        ))
    })
}

/// Borrow the bytes of `elem_count` elements of `elem_bytes` each starting at element `elem_start`.
fn element_byte_range(
    raw_bytes: &[u8],
    elem_start: usize,
    elem_count: usize,
    elem_bytes: usize,
) -> Result<&[u8], QuantError> {
    let byte_start = elem_start.saturating_mul(elem_bytes);
    let byte_end = elem_start
        .saturating_add(elem_count)
        .saturating_mul(elem_bytes);
    raw_bytes.get(byte_start..byte_end).ok_or_else(|| {
        QuantError::SliceBounds(format!(
            "row block bytes {byte_start}..{byte_end} exceed tensor payload length {}",
            raw_bytes.len()
        ))
    })
}

pub(crate) fn decode_row_block_to_f32(
    raw_bytes: &[u8],
    dtype: DType,
    row_start: usize,
    row_count: usize,
    in_features: usize,
) -> Result<Vec<f32>, QuantError> {
    let elem_start = row_start * in_features;
    let elem_count = row_count * in_features;
    match dtype {
        DType::F32 => {
            let slice = element_byte_range(raw_bytes, elem_start, elem_count, BYTES_PER_U32)?;
            let (words, _aligned_by_range) = slice.as_chunks::<BYTES_PER_U32>();
            Ok(words.iter().map(|word| f32::from_le_bytes(*word)).collect())
        }
        DType::BF16 => {
            let slice = element_byte_range(raw_bytes, elem_start, elem_count, 2)?;
            bf16_bytes_to_f32_vec(slice).map_err(|e| QuantError::Io(e.to_string()))
        }
        DType::F16 => {
            let slice = element_byte_range(raw_bytes, elem_start, elem_count, 2)?;
            f16_bytes_to_f32_vec(slice).map_err(|e| QuantError::Io(e.to_string()))
        }
        other => Err(QuantError::UnsupportedDType(format!(
            "source tensor dtype {other:?} is not supported for quantization"
        ))),
    }
}

pub(crate) fn strip_weight_suffix(name: &str) -> &str {
    name.strip_suffix(".weight").unwrap_or(name)
}

/// Verify a newly written quantized safetensors file before final commit (`L74.B.1`).
///
/// Reopens `path` with [`SafeTensors::open`] and validates 4096-byte alignment and tensor descriptors.
///
/// # Errors
/// Returns [`QuantError::VerifyFailed`] if any tensor is missing, misaligned, or has mismatched shape/dtype.
pub fn verify_quantized_checkpoint(
    path: &Path,
    expected_declarations: &[DeclaredTensor],
) -> Result<(usize, bool), QuantError> {
    let st = SafeTensors::open(path).map_err(|e| {
        QuantError::VerifyFailed(format!("failed to reopen {}: {e}", path.display()))
    })?;
    let header = st.header();
    let payload_base = header.payload_base_u64;

    for decl in expected_declarations {
        let info = header.tensor_infos.get(&decl.name).ok_or_else(|| {
            QuantError::VerifyFailed(format!("missing declared tensor '{}' in output", decl.name))
        })?;
        if info.dtype != decl.dtype {
            return Err(QuantError::VerifyFailed(format!(
                "tensor '{}' dtype mismatch: got {:?}, expected {:?}",
                decl.name, info.dtype, decl.dtype
            )));
        }
        if info.shape != decl.shape {
            return Err(QuantError::VerifyFailed(format!(
                "tensor '{}' shape mismatch: got {:?}, expected {:?}",
                decl.name, info.shape, decl.shape
            )));
        }
        let abs_start = payload_base.saturating_add(info.data_offsets.0);
        if !abs_start.is_multiple_of(TENSOR_PAYLOAD_ALIGNMENT) {
            return Err(QuantError::VerifyFailed(format!(
                "tensor '{}' payload offset {abs_start} is not aligned to {TENSOR_PAYLOAD_ALIGNMENT}",
                decl.name
            )));
        }
    }

    Ok((expected_declarations.len(), true))
}

/// `[out_features, in_features]` of a 2-D weight matrix selected for grouped quantization.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MatrixDims {
    pub(crate) out_f: usize,
    pub(crate) in_f: usize,
}

impl MatrixDims {
    /// Leading two dimensions of `dims`, or a typed error for rank-<2 tensors.
    pub(crate) fn from_shape(name: &str, dims: &[usize]) -> Result<Self, QuantError> {
        match *dims {
            [out_f, in_f, ..] => Ok(Self { out_f, in_f }),
            _ => Err(QuantError::DimensionMismatch(format!(
                "{name}: grouped quantization requires a 2-D matrix, got shape {dims:?}"
            ))),
        }
    }

    /// Packed `u32` words per row for `scheme` (`Affine4` nibbles or `Affine8` bytes).
    pub(crate) fn packed_words_per_row(self, scheme: WeightScheme) -> Result<usize, QuantError> {
        match scheme {
            WeightScheme::Affine4 { .. } => Ok(packed_row_words(self.in_f)),
            WeightScheme::Affine8 { .. } => Ok(packed_affine8_row_words(self.in_f)),
            other => Err(QuantError::UnsupportedDType(format!(
                "scheme {other:?} not supported by quantize_checkpoint"
            ))),
        }
    }

    /// Scale / bias groups per row with the pipeline's fixed `GROUP_SIZE`.
    pub(crate) const fn groups_per_row(self) -> Result<usize, QuantError> {
        num_groups(self.in_f, GROUP_SIZE)
    }
}

/// Declare the `weight` (`U32`), `.scales`, and `.biases` (`scale_dtype`) tensors of one grouped
/// affine matrix named `name` with `words_per_row` packed words per row.
pub(crate) fn declare_grouped_affine_tensors(
    declared: &mut Vec<DeclaredTensor>,
    name: &str,
    dims: MatrixDims,
    words_per_row: usize,
    scale_dtype: DType,
) -> Result<(), QuantError> {
    let stem = strip_weight_suffix(name);
    let groups_per_row = dims.groups_per_row()?;
    declared.push(
        DeclaredTensor::new(
            name.to_owned(),
            DType::U32,
            Shape::from([dims.out_f, words_per_row]),
        )
        .map_err(|e| QuantError::Io(e.to_string()))?,
    );
    declared.push(
        DeclaredTensor::new(
            format!("{stem}.scales"),
            scale_dtype,
            Shape::from([dims.out_f, groups_per_row]),
        )
        .map_err(|e| QuantError::Io(e.to_string()))?,
    );
    declared.push(
        DeclaredTensor::new(
            format!("{stem}.biases"),
            scale_dtype,
            Shape::from([dims.out_f, groups_per_row]),
        )
        .map_err(|e| QuantError::Io(e.to_string()))?,
    );
    Ok(())
}

/// Inspect a matrix's groups to resolve whether scale/bias storage should be [`DType::F16`]
/// or escalated to [`DType::BF16`] due to subnormal values.
fn resolve_tensor_scale_dtype(
    raw_bytes: &[u8],
    dtype: DType,
    dims: MatrixDims,
    scheme: WeightScheme,
    estimator: Estimator,
    row_block_rows: usize,
) -> Result<DType, QuantError> {
    let block_rows = row_block_rows.max(1);
    let mut row_start = 0_usize;
    let groups_per_row = dims.groups_per_row()?;
    while row_start < dims.out_f {
        let count = (dims.out_f - row_start).min(block_rows);
        let block_f32 = decode_row_block_to_f32(raw_bytes, dtype, row_start, count, dims.in_f)?;
        for row in block_f32.chunks_exact(dims.in_f) {
            for g in 0..groups_per_row {
                let elem_start = g * GROUP_SIZE;
                let elem_end = (elem_start + GROUP_SIZE).min(dims.in_f);
                let Some(group_slice) = row.get(elem_start..elem_end) else {
                    break;
                };
                let (scale, bias) = match scheme {
                    WeightScheme::Affine4 { .. } => {
                        estimate_group_scale_bias(group_slice, estimator)
                    }
                    WeightScheme::Affine8 { .. } => {
                        estimate_group_scale_bias_affine8(group_slice, estimator)
                    }
                    _ => (0.0, 0.0),
                };
                if is_f16_subnormal(scale) || is_f16_subnormal(bias) {
                    return Ok(DType::BF16);
                }
            }
        }
        row_start += count;
    }
    Ok(DType::F16)
}

fn build_checkpoint_declarations(
    src_st: &SafeTensors,
    decisions: &[PolicyDecision],
    custom_meta: &mut BTreeMap<String, String>,
    row_block_rows: usize,
) -> Result<Vec<DeclaredTensor>, QuantError> {
    let mut declared = Vec::new();
    for decision in decisions {
        let desc = src_st
            .header()
            .tensors
            .get(&decision.tensor_name)
            .ok_or_else(|| QuantError::MissingPart(decision.tensor_name.clone()))?;
        custom_meta.insert(
            format!("{META_TENSOR_SCHEME_PREFIX}{}", decision.tensor_name),
            format!("{:?}", decision.scheme),
        );
        match decision.scheme {
            WeightScheme::Plain => {
                declared.push(
                    DeclaredTensor::new(decision.tensor_name.clone(), DType::F32, desc.shape)
                        .map_err(|e| QuantError::Io(e.to_string()))?,
                );
            }
            WeightScheme::Affine4 { .. } | WeightScheme::Affine8 { .. } => {
                let dims = MatrixDims::from_shape(&decision.tensor_name, desc.shape.as_slice())?;
                let raw_bytes = src_st
                    .tensor_bytes(&decision.tensor_name)
                    .map_err(|e| QuantError::Io(e.to_string()))?;
                let scale_dtype = resolve_tensor_scale_dtype(
                    &raw_bytes,
                    desc.dtype,
                    dims,
                    decision.scheme,
                    decision.estimator,
                    row_block_rows,
                )?;
                custom_meta.insert(
                    format!("{META_TENSOR_SCALE_DTYPE_PREFIX}{}", decision.tensor_name),
                    scale_dtype_as_str(scale_dtype).to_owned(),
                );
                declare_grouped_affine_tensors(
                    &mut declared,
                    &decision.tensor_name,
                    dims,
                    dims.packed_words_per_row(decision.scheme)?,
                    scale_dtype,
                )?;
            }
            WeightScheme::Q4K | WeightScheme::Iq4Nl => {
                let dims = MatrixDims::from_shape(&decision.tensor_name, desc.shape.as_slice())?;
                let blocks_per_row = dims.in_f.div_ceil(decision.scheme.block_elems());
                let row_bytes = blocks_per_row * decision.scheme.bytes_per_block();
                tracing::debug!(
                    tensor = %decision.tensor_name,
                    scale_layout = ?decision.scheme.scale_layout(),
                    "Declaring block-quantized checkpoint tensor"
                );
                custom_meta.insert(
                    format!("{META_TENSOR_IN_FEATURES_PREFIX}{}", decision.tensor_name),
                    dims.in_f.to_string(),
                );
                declared.push(
                    DeclaredTensor::new(
                        decision.tensor_name.clone(),
                        DType::U8,
                        Shape::from([dims.out_f, row_bytes]),
                    )
                    .map_err(|e| QuantError::Io(e.to_string()))?,
                );
            }
            other => {
                return Err(QuantError::UnsupportedDType(format!(
                    "scheme {other:?} not supported by quantize_checkpoint"
                )));
            }
        }
    }
    Ok(declared)
}

/// Execute the streaming `flm quantize` pipeline (`L74.B.1` & `L74.I.2`, `docs/design/training_and_quant.md` §3.4).
///
/// 1. Runs [`plan_quantize_checkpoint`] reading only the header (`0` tensor payload bytes).
/// 2. If refused by admission (`Admission::Refused`), returns [`QuantError::AdmissionRefused`] with the exact [`ByteShortfall`] without touching `dst_path`.
/// 3. If `req.plan_only` is `true`, returns immediately without writing `dst_path`.
/// 4. Evaluates prerouter staleness (`evaluate_prerouter_staleness`) and streams each tensor in `row_block_rows` blocks (`mmap -> quantize -> append`).
/// 5. Runs [`verify_quantized_checkpoint`] by reopening with [`SafeTensors::open`] to verify 4096-byte alignment and tensor shapes.
///
/// # Errors
/// Returns [`QuantError`] if admission is refused, quantization fails, or verification fails.
pub fn quantize_checkpoint(req: &QuantizeJobRequest) -> Result<QuantizeJobReceipt, QuantError> {
    let plan_outcome = plan_quantize_checkpoint(req)?;
    if let Admission::Refused {
        plan,
        shortfall,
        reason,
        ..
    } = plan_outcome.admission
    {
        return Err(QuantError::AdmissionRefused {
            reason,
            shortfall,
            required_disk_bytes: plan.scratch_disk_bytes,
            available_disk_bytes: shortfall.available_scratch_disk_bytes,
            scratch_disk_shortfall_bytes: shortfall.scratch_disk_shortfall_bytes,
        });
    }
    if req.plan_only {
        return Ok(QuantizeJobReceipt {
            plan_outcome,
            writer_receipt: None,
            verified_tensor_count: 0,
            verified_4096_aligned: true,
            peak_row_working_set_bytes: 0,
            per_tensor_mse: BTreeMap::new(),
        });
    }

    let src_st = SafeTensors::open(&req.src_path)
        .map_err(|e| QuantError::Io(format!("open source safetensors: {e}")))?;
    let mut hasher = Sha256::new();
    hasher.update(req.src_path.to_string_lossy().as_bytes());
    hasher.update(src_st.header().header_len.to_le_bytes());
    hasher.update(format!("{:?}", req.policy.default_projection_scheme).as_bytes());
    let quantized_base_digest = hex::encode(hasher.finalize());

    let mut custom_meta = BTreeMap::new();
    let _prerouter_policy = evaluate_prerouter_staleness(
        &req.src_path,
        &req.dst_path,
        &quantized_base_digest,
        &mut custom_meta,
    )?;

    let row_block = req.row_block_rows.max(1);
    let declared = build_checkpoint_declarations(
        &src_st,
        &plan_outcome.decisions,
        &mut custom_meta,
        row_block,
    )?;

    let group_size_u32 = u32::try_from(req.policy.default_group_size).unwrap_or(64);
    let provenance = WriterProvenance {
        source_digests: vec![quantized_base_digest],
        source_scheme: "Plain".to_owned(),
        target_scheme: format!("{:?}", req.policy.default_projection_scheme),
        group_size: group_size_u32,
        estimator: format!("{:?}", req.policy.default_estimator),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: req.command_line.clone(),
    };
    provenance.insert_into(&mut custom_meta);

    let mut writer =
        AtomicFileSafeTensorsWriter::create(&req.dst_path, declared.clone(), custom_meta)
            .map_err(|e| QuantError::Io(format!("create AtomicFileSafeTensorsWriter: {e}")))?;

    let mut peak_row_working_set_bytes = 0_u64;
    let mut per_tensor_mse = BTreeMap::new();

    for decision in &plan_outcome.decisions {
        let (mse, working_bytes) =
            quantize_and_write_decision_tensor(&src_st, decision, row_block, &mut writer)?;
        peak_row_working_set_bytes = peak_row_working_set_bytes.max(working_bytes);
        per_tensor_mse.insert(decision.tensor_name.clone(), mse);
    }

    let receipt = writer
        .finish()
        .map_err(|e| QuantError::Io(format!("finish AtomicFileSafeTensorsWriter: {e}")))?;

    let (verified_tensor_count, verified_4096_aligned) =
        verify_quantized_checkpoint(&req.dst_path, &declared)?;

    Ok(QuantizeJobReceipt {
        plan_outcome,
        writer_receipt: Some(receipt),
        verified_tensor_count,
        verified_4096_aligned,
        peak_row_working_set_bytes,
        per_tensor_mse,
    })
}

fn quantize_and_write_decision_tensor(
    src_st: &SafeTensors,
    decision: &PolicyDecision,
    row_block: usize,
    writer: &mut AtomicFileSafeTensorsWriter,
) -> Result<(f64, u64), QuantError> {
    let desc = src_st
        .header()
        .tensors
        .get(&decision.tensor_name)
        .ok_or_else(|| QuantError::MissingPart(decision.tensor_name.clone()))?;
    let raw_bytes = src_st
        .tensor_bytes(&decision.tensor_name)
        .map_err(|e| QuantError::Io(e.to_string()))?;

    match decision.scheme {
        WeightScheme::Plain => {
            let numel = desc
                .shape
                .numel()
                .map_err(|e| QuantError::Io(e.to_string()))?;
            let f32_vals = decode_row_block_to_f32(&raw_bytes, desc.dtype, 0, 1, numel)?;
            let payload: &[u8] = bytemuck::cast_slice(&f32_vals);
            writer
                .write_tensor(&decision.tensor_name, payload)
                .map_err(|e| QuantError::Io(e.to_string()))?;
            Ok((0.0, payload.len() as u64))
        }
        WeightScheme::Affine4 { .. } | WeightScheme::Affine8 { .. } => {
            let dims = MatrixDims::from_shape(&decision.tensor_name, desc.shape.as_slice())?;
            let streamed = stream_quantize_matrix(
                &raw_bytes,
                desc.dtype,
                dims,
                row_block,
                decision.scheme,
                decision.estimator,
            )?;
            let scale_dtype = resolve_scale_dtype(&streamed.scales, &streamed.biases);
            let pack_fn = if scale_dtype == DType::BF16 {
                f32_to_bf16_bits
            } else {
                f32_to_f16_bits
            };
            let scales_16: Vec<u16> = streamed.scales.iter().copied().map(pack_fn).collect();
            let biases_16: Vec<u16> = streamed.biases.iter().copied().map(pack_fn).collect();
            write_grouped_affine_tensors(
                writer,
                &decision.tensor_name,
                &streamed.w_q,
                &scales_16,
                &biases_16,
            )?;
            let mse = streamed.sq_err_sum / element_count_f64(dims.out_f * dims.in_f)?;
            Ok((mse, streamed.peak_working_bytes))
        }
        WeightScheme::Q4K | WeightScheme::Iq4Nl => {
            let dims = MatrixDims::from_shape(&decision.tensor_name, desc.shape.as_slice())?;
            let (payload, sq_err_sum, peak_working_bytes) = stream_quantize_block_matrix(
                &raw_bytes,
                desc.dtype,
                dims,
                row_block,
                decision.scheme,
            )?;
            writer
                .write_tensor(&decision.tensor_name, &payload)
                .map_err(|e| QuantError::Io(e.to_string()))?;
            let mse = sq_err_sum / element_count_f64(dims.out_f * dims.in_f)?;
            Ok((mse, peak_working_bytes))
        }
        other => Err(QuantError::UnsupportedDType(format!("scheme {other:?}"))),
    }
}

/// Stream one `[out_f, in_f]` matrix into `Q4_K` or `IQ4_NL` block bytes (`L137.B.1`).
fn stream_quantize_block_matrix(
    raw_bytes: &[u8],
    dtype: DType,
    dims: MatrixDims,
    row_block: usize,
    scheme: WeightScheme,
) -> Result<(Vec<u8>, f64, u64), QuantError> {
    let block_elems = scheme.block_elems();
    let padded_in_f = dims.in_f.next_multiple_of(block_elems);
    let bytes_per_row = padded_in_f.wrapping_div(block_elems) * scheme.bytes_per_block();
    let mut payload = Vec::with_capacity(dims.out_f * bytes_per_row);
    let mut padded_row = vec![0.0_f32; padded_in_f];
    let mut deq_row = vec![0.0_f32; padded_in_f];
    let mut sq_err_sum = 0.0_f64;
    let mut peak_working_bytes = 0_u64;

    let mut row_start = 0_usize;
    let mut q4k_row_scratch = if matches!(scheme, WeightScheme::Q4K) {
        vec![BlockQ4_K::default(); BlockQ4_K::blocks_for_len(padded_in_f)]
    } else {
        Vec::new()
    };
    let mut iq4_row_scratch = if matches!(scheme, WeightScheme::Iq4Nl) {
        vec![BlockIQ4_NL::default(); BlockIQ4_NL::blocks_for_len(padded_in_f)]
    } else {
        Vec::new()
    };
    while row_start < dims.out_f {
        let count = (dims.out_f - row_start).min(row_block);
        let block_f32 = decode_row_block_to_f32(raw_bytes, dtype, row_start, count, dims.in_f)?;
        peak_working_bytes = peak_working_bytes.max((block_f32.len() * BYTES_PER_U32) as u64);
        for src_row in block_f32.chunks_exact(dims.in_f) {
            if let Some(dst) = padded_row.get_mut(..dims.in_f) {
                dst.copy_from_slice(src_row);
            }
            if let Some(tail) = padded_row.get_mut(dims.in_f..) {
                tail.fill(0.0);
            }
            match scheme {
                WeightScheme::Q4K => {
                    quantize_row_q4_k(&padded_row, &mut q4k_row_scratch);
                    for blk in &q4k_row_scratch {
                        encode_q4_k_block_into(blk, &mut payload);
                    }
                    dequantize_row_q4_k(&q4k_row_scratch, &mut deq_row);
                }
                WeightScheme::Iq4Nl => {
                    quantize_row_iq4_nl(&padded_row, &mut iq4_row_scratch);
                    for blk in &iq4_row_scratch {
                        encode_iq4_nl_block_into(blk, &mut payload);
                    }
                    dequantize_row_iq4_nl(&iq4_row_scratch, &mut deq_row);
                }
                other => return Err(QuantError::UnsupportedDType(format!("scheme {other:?}"))),
            }
            for (&orig, &rec) in src_row.iter().zip(deq_row.iter().take(dims.in_f)) {
                let diff = f64::from(orig) - f64::from(rec);
                sq_err_sum += diff * diff;
            }
        }
        row_start += count;
    }
    Ok((payload, sq_err_sum, peak_working_bytes))
}

/// Packed output of a streamed `Affine4` / `Affine8` matrix plus its reconstruction statistics.
struct StreamedQuantizedMatrix {
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
    /// Sum of squared `dequant(quantize(W)) - W` errors over every element.
    sq_err_sum: f64,
    /// Largest decoded `f32` row block in bytes (host working set).
    peak_working_bytes: u64,
}

/// One quantized row block (`count` rows) in the common packed layout of both grouped schemes.
struct QuantizedRowBlock {
    w_q: Vec<u32>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

fn quantize_row_block(
    scheme: WeightScheme,
    block: &[f32],
    count: usize,
    in_f: usize,
    estimator: Estimator,
) -> Result<QuantizedRowBlock, QuantError> {
    match scheme {
        WeightScheme::Affine4 { .. } => {
            let q = quantize_affine4(block, count, in_f, GROUP_SIZE, estimator)?;
            Ok(QuantizedRowBlock {
                w_q: q.w_q,
                scales: q.scales,
                biases: q.biases,
            })
        }
        WeightScheme::Affine8 { .. } => {
            let q = quantize_affine8(block, count, in_f, GROUP_SIZE, estimator)?;
            Ok(QuantizedRowBlock {
                w_q: q.w_q,
                scales: q.scales,
                biases: q.biases,
            })
        }
        other => Err(QuantError::UnsupportedDType(format!("scheme {other:?}"))),
    }
}

fn dequant_row_for_scheme(
    scheme: WeightScheme,
    w_row: &[u32],
    s_row: &[f32],
    b_row: &[f32],
    in_f: usize,
    out_row: &mut [f32],
) -> Result<(), QuantError> {
    match scheme {
        WeightScheme::Affine4 { .. } => {
            dequant_affine_row(w_row, s_row, b_row, in_f, GROUP_SIZE, out_row);
            Ok(())
        }
        WeightScheme::Affine8 { .. } => {
            dequant_affine8_row(w_row, s_row, b_row, GROUP_SIZE, out_row)?;
            Ok(())
        }
        other => Err(QuantError::UnsupportedDType(format!("scheme {other:?}"))),
    }
}

/// Sum of squared reconstruction errors of one quantized row block against its `f32` source rows.
fn row_block_sq_err(
    scheme: WeightScheme,
    dims: MatrixDims,
    block_f32: &[f32],
    q: &QuantizedRowBlock,
    deq_row: &mut [f32],
) -> Result<f64, QuantError> {
    let words_per_row = dims.packed_words_per_row(scheme)?;
    let groups_per_row = dims.groups_per_row()?;
    let mut sq_err_sum = 0.0_f64;
    let rows = q
        .w_q
        .chunks_exact(words_per_row)
        .zip(q.scales.chunks_exact(groups_per_row))
        .zip(q.biases.chunks_exact(groups_per_row))
        .zip(block_f32.chunks_exact(dims.in_f));
    for (((w_row, s_row), b_row), src_row) in rows {
        dequant_row_for_scheme(scheme, w_row, s_row, b_row, dims.in_f, deq_row)?;
        for (&orig, &rec) in src_row.iter().zip(deq_row.iter()) {
            let diff = f64::from(orig) - f64::from(rec);
            sq_err_sum += diff * diff;
        }
    }
    Ok(sq_err_sum)
}

/// Stream one `[out_f, in_f]` matrix through `mmap -> decode -> quantize` in `row_block` row blocks.
fn stream_quantize_matrix(
    raw_bytes: &[u8],
    dtype: DType,
    dims: MatrixDims,
    row_block: usize,
    scheme: WeightScheme,
    estimator: Estimator,
) -> Result<StreamedQuantizedMatrix, QuantError> {
    let words_per_row = dims.packed_words_per_row(scheme)?;
    let groups_per_row = dims.groups_per_row()?;
    let mut streamed = StreamedQuantizedMatrix {
        w_q: Vec::with_capacity(dims.out_f * words_per_row),
        scales: Vec::with_capacity(dims.out_f * groups_per_row),
        biases: Vec::with_capacity(dims.out_f * groups_per_row),
        sq_err_sum: 0.0,
        peak_working_bytes: 0,
    };
    let mut deq_row = vec![0.0_f32; dims.in_f];

    let mut row_start = 0_usize;
    while row_start < dims.out_f {
        let count = (dims.out_f - row_start).min(row_block);
        let block_f32 = decode_row_block_to_f32(raw_bytes, dtype, row_start, count, dims.in_f)?;
        let working_bytes = (block_f32.len() * BYTES_PER_U32) as u64;
        streamed.peak_working_bytes = streamed.peak_working_bytes.max(working_bytes);

        let q = quantize_row_block(scheme, &block_f32, count, dims.in_f, estimator)?;
        streamed.sq_err_sum += row_block_sq_err(scheme, dims, &block_f32, &q, &mut deq_row)?;
        streamed.w_q.extend_from_slice(&q.w_q);
        streamed.scales.extend_from_slice(&q.scales);
        streamed.biases.extend_from_slice(&q.biases);
        row_start += count;
    }
    Ok(streamed)
}

/// Write the `weight` (`w_q`), `.scales`, and `.biases` payloads of a grouped affine matrix
/// named `name`; `scales` / `biases` may be `f32`, `BF16`, or `F16` group parameters.
pub(crate) fn write_grouped_affine_tensors<S: bytemuck::Pod>(
    writer: &mut AtomicFileSafeTensorsWriter,
    name: &str,
    w_q: &[u32],
    scales: &[S],
    biases: &[S],
) -> Result<(), QuantError> {
    let stem = strip_weight_suffix(name);
    writer
        .write_tensor(name, bytemuck::cast_slice(w_q))
        .map_err(|e| QuantError::Io(e.to_string()))?;
    writer
        .write_tensor(&format!("{stem}.scales"), bytemuck::cast_slice(scales))
        .map_err(|e| QuantError::Io(e.to_string()))?;
    writer
        .write_tensor(&format!("{stem}.biases"), bytemuck::cast_slice(biases))
        .map_err(|e| QuantError::Io(e.to_string()))?;
    Ok(())
}
