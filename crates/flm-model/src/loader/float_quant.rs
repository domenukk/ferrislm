//! Fit-aware on-load quantization precision for unquantized (`BF16`/`F16`/`F32`) `SafeTensors` weights.
//!
//! When an unquantized checkpoint fits comfortably inside the available host/device memory budget
//! as `Affine8`, [`FloatQuantScope`] selects `Affine8` instead of 4-bit RTN to avoid severe logit
//! degradation on small models; otherwise it falls back to `Affine4` and logs a warning.

use std::{cell::Cell, sync::Arc};

use flm_common::{DType, Error, ModelSpec, QuantScheme, Result};
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use crate::modules::linear::{GgufGpuUploadMode, QuantLinear, RepackedTiles};

/// Minimum `Affine8` group size aligned with GPU QMV/GEMM kernels.
pub(crate) const MIN_AFFINE8_GROUP_SIZE: usize = 16;
/// Candidate `Affine8` group sizes checked when the nominal group size does not divide `in_features`.
pub(crate) const AFFINE8_GROUP_FALLBACKS: [usize; 3] = [
    crate::constants::QUANT_GROUP_SIZE,
    flm_quant::Q8_BLOCK_ELEMS,
    MIN_AFFINE8_GROUP_SIZE,
];
/// Context window reserved alongside `Affine8` weights when deciding whether 8-bit fits.
const AFFINE8_FIT_CONTEXT_TOKENS: usize = 4096;
/// Extra host/device headroom kept free when promoting plain float checkpoints to `Affine8` (512 MiB).
const AFFINE8_FIT_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
/// Minimum element count before parallelizing row-wise `Affine8` quantization across worker threads.
const PARALLEL_QUANT_MIN_ELEMS: usize = 65_536;
/// Minimum output row count before spawning parallel quantization workers.
const PARALLEL_QUANT_MIN_ROWS: usize = 16;
/// Upper bound on worker threads spawned for a single matrix quantization pass.
const MAX_QUANT_WORKERS: usize = 8;
/// Default worker count when querying hardware parallelism fails.
const DEFAULT_QUANT_WORKERS: usize = 4;
/// Byte width of one `F16` / `BF16` scalar element.
const HALF_ELEM_BYTES: usize = 2;
/// Byte width of one `F32` scalar element.
const F32_ELEM_BYTES: usize = 4;
/// Combined `f32` scale + bias overhead per `Affine8` group in bytes.
pub(crate) const AFFINE8_F32_PARAM_BYTES_PER_GROUP: u64 = 8;
/// Combined `f16` scale + bias overhead per `Affine8` group in bytes.
const AFFINE8_F16_PARAM_BYTES_PER_GROUP: u64 = 4;
/// On-disk `bf16` scale + bias overhead already counted by [`QuantScheme::Affine8Bit::row_bytes`].
pub(crate) const AFFINE8_ROW_BYTES_PARAM_BYTES_PER_GROUP: u64 = 4;
const ERR_UNSUPPORTED_FLOAT_DTYPE: &str = "Unsupported dtype";
const ERR_WORKER_PANIC: &str = "Affine8 quantization worker panicked";

/// On-load quantization target used for unquantized `SafeTensors` linear tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FloatOnLoadPrecision {
    /// Compact 4-bit asymmetric affine quantization (default for tight budgets and standalone helpers).
    Affine4,
    /// Higher-precision 8-bit asymmetric affine quantization (`RepackedTiles::Affine8`).
    Affine8,
}

thread_local! {
    #[cfg_attr(target_os = "android", expect(clippy::missing_const_for_thread_local, reason = "rust-clippy#13422: std::thread_local! os::Storage false-positive on const init"))]
    static ACTIVE_FLOAT_PRECISION: Cell<FloatOnLoadPrecision> =
        const { Cell::new(FloatOnLoadPrecision::Affine4) };
}

/// Returns the active on-load precision for the calling thread.
#[must_use]
pub(crate) fn active_precision() -> FloatOnLoadPrecision {
    ACTIVE_FLOAT_PRECISION.with(Cell::get)
}

/// Estimates total in-memory bytes for `spec` if all plain weights are stored as `Affine8`.
#[must_use]
pub(crate) fn estimate_affine8_weight_bytes(spec: &ModelSpec, group_size: usize) -> u64 {
    let gs = group_size.max(MIN_AFFINE8_GROUP_SIZE);
    let mut a8_spec = spec.clone();
    a8_spec.quant = QuantScheme::Affine8Bit { group_size: gs };
    let total_routed_experts = a8_spec
        .layers
        .iter()
        .filter_map(|plan| match a8_spec.mlp_cfgs.get(plan.mlp_cfg.get()) {
            Some(flm_common::MlpSpec::Moe(moe)) => Some(moe.n_routed.get() as u64),
            Some(flm_common::MlpSpec::Dense(_)) | None => None,
        })
        .fold(0_u64, u64::saturating_add);
    let base_bytes = (a8_spec.non_expert_resident_bytes() as u64)
        .saturating_add(total_routed_experts.saturating_mul(a8_spec.expert_bundle_bytes() as u64));
    // `QuantScheme::Affine8Bit::row_bytes` counts 4 B/group (`bf16`), while
    // `Affine8QuantizedMat` keeps `f32` (8 B/group) + `f16` (4 B/group) parameters in memory.
    let extra_per_group = AFFINE8_F32_PARAM_BYTES_PER_GROUP
        .saturating_add(AFFINE8_F16_PARAM_BYTES_PER_GROUP)
        .saturating_sub(AFFINE8_ROW_BYTES_PARAM_BYTES_PER_GROUP);
    let denom = (gs as u64).saturating_add(AFFINE8_ROW_BYTES_PARAM_BYTES_PER_GROUP);
    base_bytes.saturating_add(base_bytes.saturating_mul(extra_per_group).div_ceil(denom))
}

/// Chooses [`FloatOnLoadPrecision::Affine8`] when `spec` is an unquantized `Plain` float checkpoint
/// whose estimated `Affine8` footprint plus session state and headroom fits inside `budget_bytes`.
#[must_use]
pub(crate) fn select_precision_for_budget(
    spec: &ModelSpec,
    group_size: usize,
    budget_bytes: u64,
) -> (FloatOnLoadPrecision, u64) {
    if !matches!(spec.quant, QuantScheme::Plain { .. }) {
        return (FloatOnLoadPrecision::Affine4, 0);
    }
    let required = estimate_affine8_weight_bytes(spec, group_size)
        .saturating_add(spec.session_state_bytes(AFFINE8_FIT_CONTEXT_TOKENS) as u64)
        .saturating_add(spec.recurrent_state_bytes() as u64)
        .saturating_add(AFFINE8_FIT_HEADROOM_BYTES);
    let precision = if required <= budget_bytes {
        FloatOnLoadPrecision::Affine8
    } else {
        FloatOnLoadPrecision::Affine4
    };
    (precision, required)
}

/// RAII scope setting the on-load float quantization precision on the current thread.
#[must_use = "float quantization precision reverts as soon as the scope is dropped"]
pub(crate) struct FloatQuantScope {
    prev: FloatOnLoadPrecision,
}

impl FloatQuantScope {
    /// Enters a scope with an explicit `precision`.
    pub(crate) fn enter(precision: FloatOnLoadPrecision) -> Self {
        let prev = ACTIVE_FLOAT_PRECISION.with(|cell| cell.replace(precision));
        Self { prev }
    }

    /// Selects and activates the fit-aware on-load precision for `spec` on `context`.
    pub(crate) fn for_safetensors_load(
        spec: &ModelSpec,
        context: &dyn ComputeDevice,
        group_size: usize,
    ) -> Self {
        if !matches!(spec.quant, QuantScheme::Plain { .. }) {
            return Self::enter(FloatOnLoadPrecision::Affine4);
        }
        let host_avail = match flm_stream::read_mem_available_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    "Memory probe failed while choosing float SafeTensors precision; keeping Affine4"
                );
                return Self::enter(FloatOnLoadPrecision::Affine4);
            }
        };
        let caps = flm_common::host_capabilities(context);
        let budget = if caps.device_memory_bytes > 0 {
            host_avail.min(caps.device_memory_bytes)
        } else {
            host_avail
        };
        let (precision, required) = select_precision_for_budget(spec, group_size, budget);
        match precision {
            FloatOnLoadPrecision::Affine8 => tracing::info!(
                arch = spec.arch.as_str(),
                required_mib = required >> 20,
                budget_mib = budget >> 20,
                "Loading unquantized float SafeTensors weights as Affine8"
            ),
            FloatOnLoadPrecision::Affine4 => tracing::warn!(
                arch = spec.arch.as_str(),
                required_mib = required >> 20,
                budget_mib = budget >> 20,
                "Unquantized float SafeTensors exceeds Affine8 memory budget; downcasting to Affine4 on load"
            ),
        }
        Self::enter(precision)
    }
}

impl Drop for FloatQuantScope {
    fn drop(&mut self) {
        ACTIVE_FLOAT_PRECISION.with(|cell| cell.set(self.prev));
    }
}

/// Resolves an `Affine8` group size dividing `in_features`, or `None` when none applies.
#[must_use]
fn resolve_affine8_group_size(in_features: usize, preferred: usize) -> Option<usize> {
    std::iter::once(preferred)
        .chain(AFFINE8_GROUP_FALLBACKS)
        .find(|&gs| {
            gs >= MIN_AFFINE8_GROUP_SIZE
                && gs.is_multiple_of(flm_quant::BYTES_PER_U32)
                && in_features.is_multiple_of(gs)
        })
}

struct QuantChunkSlices<'a> {
    bytes: &'a [u8],
    rows: usize,
    w_q: &'a mut [u32],
    scales: &'a mut [f32],
    biases: &'a mut [f32],
}

#[derive(Clone, Copy)]
struct QuantMatrixLayout {
    dtype: DType,
    in_features: usize,
    row_byte_stride: usize,
    group_size: usize,
    words_per_row: usize,
    groups_per_row: usize,
}

fn quantize_chunk(layout: QuantMatrixLayout, chunk: &mut QuantChunkSlices<'_>) -> Result<()> {
    let mut row_f32 = vec![0.0_f32; layout.in_features];
    for r in 0..chunk.rows {
        let b_start = r.saturating_mul(layout.row_byte_stride);
        let w_start = r.saturating_mul(layout.words_per_row);
        let g_start = r.saturating_mul(layout.groups_per_row);
        let rb = chunk
            .bytes
            .get(b_start..b_start + layout.row_byte_stride)
            .ok_or_else(|| Error::Tensor("float tensor row slice out of bounds".to_owned()))?;
        let wq_r = chunk
            .w_q
            .get_mut(w_start..w_start + layout.words_per_row)
            .ok_or_else(|| Error::Tensor("Affine8 weight row slice out of bounds".to_owned()))?;
        let sc_r = chunk
            .scales
            .get_mut(g_start..g_start + layout.groups_per_row)
            .ok_or_else(|| Error::Tensor("Affine8 scale row slice out of bounds".to_owned()))?;
        let bi_r = chunk
            .biases
            .get_mut(g_start..g_start + layout.groups_per_row)
            .ok_or_else(|| Error::Tensor("Affine8 bias row slice out of bounds".to_owned()))?;
        super::tensors::decode_row_to_f32(layout.dtype, rb, &mut row_f32);
        flm_quant::quantize_affine8_row(
            &row_f32,
            layout.group_size,
            flm_quant::Estimator::RoundToNearest,
            wq_r,
            sc_r,
            bi_r,
        )?;
    }
    Ok(())
}

fn worker_count(expected_elems: usize, out_features: usize) -> usize {
    if expected_elems < PARALLEL_QUANT_MIN_ELEMS || out_features < PARALLEL_QUANT_MIN_ROWS {
        return 1;
    }
    let hw = match std::thread::available_parallelism() {
        Ok(n) => n.get(),
        Err(err) => {
            tracing::debug!(error = %err, "available_parallelism failed; using default worker count");
            DEFAULT_QUANT_WORKERS
        }
    };
    hw.min(MAX_QUANT_WORKERS).min(out_features)
}

fn quantize_rows_parallel(
    layout: QuantMatrixLayout,
    bytes: &[u8],
    out_features: usize,
    num_threads: usize,
    w_q: &mut [u32],
    scales: &mut [f32],
    biases: &mut [f32],
) -> Result<()> {
    let rows_per_chunk = out_features.div_ceil(num_threads);
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_threads);
        let (mut wq_rem, mut sc_rem, mut bi_rem) = (w_q, scales, biases);
        let mut row_start = 0_usize;
        while row_start < out_features {
            let rows = rows_per_chunk.min(out_features - row_start);
            let (w_part, w_next) = wq_rem.split_at_mut(rows.saturating_mul(layout.words_per_row));
            let (s_part, s_next) = sc_rem.split_at_mut(rows.saturating_mul(layout.groups_per_row));
            let (b_part, b_next) = bi_rem.split_at_mut(rows.saturating_mul(layout.groups_per_row));
            (wq_rem, sc_rem, bi_rem) = (w_next, s_next, b_next);
            let b_off = row_start.saturating_mul(layout.row_byte_stride);
            let b_len = rows.saturating_mul(layout.row_byte_stride);
            let Some(slice) = bytes.get(b_off..b_off + b_len) else {
                handles.push(
                    scope.spawn(|| {
                        Err(Error::Tensor("float tensor chunk out of bounds".to_owned()))
                    }),
                );
                break;
            };
            handles.push(scope.spawn(move || {
                let mut chunk = QuantChunkSlices {
                    bytes: slice,
                    rows,
                    w_q: w_part,
                    scales: s_part,
                    biases: b_part,
                };
                quantize_chunk(layout, &mut chunk)
            }));
            row_start = row_start.saturating_add(rows);
        }
        handles
            .into_iter()
            .map(|handle| match handle.join() {
                Ok(res) => res,
                Err(panic_payload) => {
                    tracing::error!(error = ?panic_payload, "{ERR_WORKER_PANIC}");
                    Err(Error::Tensor(ERR_WORKER_PANIC.to_owned()))
                }
            })
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(())
}

/// Quantizes an unquantized `BF16`/`F16`/`F32` `SafeTensors` matrix directly into
/// `RepackedTiles::Affine8`, returning `Ok(None)` when its dtype/shape should stay on `Affine4`.
///
/// # Errors
/// Returns [`Error`] on missing tensors, unsupported dtypes, length mismatches, or quantization errors.
pub(super) fn try_quantize_float_tensor_to_affine8(
    st: &SafeTensors,
    w_name: &str,
    in_features: usize,
    out_features: usize,
    preferred_group_size: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<Option<QuantLinear>> {
    if in_features == 0 || out_features == 0 {
        return Ok(None);
    }
    let Some(group_size) = resolve_affine8_group_size(in_features, preferred_group_size) else {
        return Ok(None);
    };
    let desc = st
        .desc(w_name)
        .ok_or_else(|| Error::Tensor(format!("Tensor '{w_name}' not found in safetensors")))?;
    if desc.dtype.is_fp8() {
        return Ok(None);
    }
    let elem_bytes = match desc.dtype {
        DType::F16 | DType::BF16 => HALF_ELEM_BYTES,
        DType::F32 => F32_ELEM_BYTES,
        other => {
            return Err(Error::Tensor(format!(
                "{ERR_UNSUPPORTED_FLOAT_DTYPE} {other:?} for float tensor '{w_name}'"
            )));
        }
    };
    let bytes = st.tensor_bytes(w_name)?;
    let expected_elems = out_features.saturating_mul(in_features);
    let actual_elems = bytes.len().div_euclid(elem_bytes);
    if actual_elems != expected_elems {
        return Err(Error::Tensor(format!(
            "Float tensor length mismatch for {w_name}: expected {expected_elems}, got {actual_elems}"
        )));
    }
    let words_per_row = flm_quant::packed_affine8_row_words(in_features);
    let groups_per_row =
        flm_quant::num_groups(in_features, group_size).map_err(|e| Error::Quant(e.to_string()))?;
    let mut w_q = vec![0_u32; out_features.saturating_mul(words_per_row)];
    let mut scales = vec![0.0_f32; out_features.saturating_mul(groups_per_row)];
    let mut biases = vec![0.0_f32; out_features.saturating_mul(groups_per_row)];
    let layout = QuantMatrixLayout {
        dtype: desc.dtype,
        in_features,
        row_byte_stride: in_features.saturating_mul(elem_bytes),
        group_size,
        words_per_row,
        groups_per_row,
    };
    let num_threads = worker_count(expected_elems, out_features);
    if num_threads <= 1 {
        let mut chunk = QuantChunkSlices {
            bytes: &bytes,
            rows: out_features,
            w_q: &mut w_q,
            scales: &mut scales,
            biases: &mut biases,
        };
        quantize_chunk(layout, &mut chunk)?;
    } else {
        quantize_rows_parallel(
            layout,
            &bytes,
            out_features,
            num_threads,
            &mut w_q,
            &mut scales,
            &mut biases,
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
        out_features,
        in_features,
        group_size,
    };
    QuantLinear::from_repacked_tiles_with_upload_mode(
        RepackedTiles::Affine8(mat),
        context,
        GgufGpuUploadMode::DeferToGraphWeights,
    )
    .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_quant_scope_restores_previous_precision() {
        assert_eq!(active_precision(), FloatOnLoadPrecision::Affine4);
        {
            let outer = FloatQuantScope::enter(FloatOnLoadPrecision::Affine8);
            assert_eq!(active_precision(), FloatOnLoadPrecision::Affine8);
            {
                let inner = FloatQuantScope::enter(FloatOnLoadPrecision::Affine4);
                assert_eq!(active_precision(), FloatOnLoadPrecision::Affine4);
                assert_eq!(inner.prev, FloatOnLoadPrecision::Affine8);
            }
            assert_eq!(active_precision(), FloatOnLoadPrecision::Affine8);
            assert_eq!(outer.prev, FloatOnLoadPrecision::Affine4);
        }
        assert_eq!(active_precision(), FloatOnLoadPrecision::Affine4);
    }

    #[test]
    fn budget_selects_affine8_only_for_plain_models_that_fit() -> Result<()> {
        let mut spec =
            crate::ModelConfig::from_json_str(include_str!("flm_tiny_config.json"))?.to_spec();
        spec.quant = QuantScheme::Plain { dtype: DType::BF16 };
        let (tight, required) = select_precision_for_budget(&spec, 64, required_under(&spec));
        assert_eq!(tight, FloatOnLoadPrecision::Affine4);
        assert!(required > AFFINE8_FIT_HEADROOM_BYTES);

        let (fits, _) = select_precision_for_budget(&spec, 64, required);
        assert_eq!(fits, FloatOnLoadPrecision::Affine8);

        spec.quant = QuantScheme::Affine4Bit { group_size: 64 };
        let (already_q4, q4_req) = select_precision_for_budget(&spec, 64, u64::MAX);
        assert_eq!(already_q4, FloatOnLoadPrecision::Affine4);
        assert_eq!(q4_req, 0);
        Ok(())
    }

    fn required_under(spec: &ModelSpec) -> u64 {
        estimate_affine8_weight_bytes(spec, 64)
            .saturating_add(AFFINE8_FIT_HEADROOM_BYTES)
            .saturating_sub(1)
    }
}
