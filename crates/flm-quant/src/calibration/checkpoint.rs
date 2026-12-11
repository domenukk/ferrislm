//! Calibrated checkpoint quantization and KL divergence evaluation (`L74.B.3`).

use std::{collections::BTreeMap, path::Path};

use flm_common::{DType, Shape};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors, WriterProvenance};

use crate::{
    calibration::{
        CalibrationTapTable, DEFAULT_GPTQ_DAMPING, META_CALIBRATION_DIGEST,
        META_CALIBRATION_METHOD, TapKind, TapPoint, quantize_awq4, quantize_gptq4,
        row_calibration_output_sq_err,
    },
    convert::f32_to_bf16_bits,
    dequant::dequant_affine_row,
    error::QuantError,
    format::{GROUP_SIZE, packed_row_words},
    pipeline::{
        META_TENSOR_SCHEME_PREFIX, MatrixDims, TinyCheckpointModel, declare_grouped_affine_tensors,
        decode_row_block_to_f32, element_count_f64, strip_weight_suffix,
        write_grouped_affine_tensors,
    },
    policy::WeightScheme,
    quantize::{Estimator, quantize_affine4},
};

/// Embedding matrix of the tiny checkpoint; quantized with plain `Affine4` RTN instead of the
/// calibrated scheme because no tap point feeds it.
const EMBED_TOKENS_NAME: &str = "model.embed_tokens.weight";

/// `__metadata__` scheme label recorded for rank-<2 tensors (norm vectors).
const PLAIN_SCHEME_LABEL: &str = "Plain";

/// Count the number of `model.layers.{l}.*` transformer layers present in `st` (`L168.A.9`).
#[must_use]
pub fn count_checkpoint_layers(st: &SafeTensors) -> usize {
    let mut count = 0usize;
    while st
        .header()
        .tensors
        .contains_key(&format!("model.layers.{count}.input_layernorm.weight"))
    {
        count = count.saturating_add(1);
    }
    count.max(1)
}

/// Ordered tensor names for a checkpoint with `num_layers` transformer blocks (`L168.A.9`).
#[must_use]
pub fn checkpoint_tensor_order_for_layers(num_layers: usize) -> Vec<String> {
    let layers = num_layers.max(1);
    let mut order = Vec::with_capacity(3 + layers * 6);
    order.push(EMBED_TOKENS_NAME.to_owned());
    for l in 0..layers {
        order.push(format!("model.layers.{l}.input_layernorm.weight"));
        order.push(format!("model.layers.{l}.self_attn.q_proj.weight"));
        order.push(format!("model.layers.{l}.post_attention_layernorm.weight"));
        order.push(format!("model.layers.{l}.mlp.gate_proj.weight"));
        order.push(format!("model.layers.{l}.mlp.up_proj.weight"));
        order.push(format!("model.layers.{l}.mlp.down_proj.weight"));
    }
    order.push("model.norm.weight".to_owned());
    order.push("lm_head.weight".to_owned());
    order
}

/// Receipt returned by [`calibrate_and_quantize_tiny_checkpoint`] (`L74.B.3`).
#[derive(Debug, Clone)]
pub struct CalibrationJobReceipt {
    /// Target [`WeightScheme`] (`WeightScheme::Gptq4` or `WeightScheme::Awq4`).
    pub scheme: WeightScheme,
    /// SHA-256 hex digest of the calibration corpus recorded in `__metadata__`.
    pub calibration_digest: String,
    /// Number of tap dispatches executed during the calibration prefill pass.
    pub calibration_tap_dispatches: usize,
    /// Per-tensor calibration reconstruction MSE recorded in `__metadata__`.
    pub per_tensor_mse: BTreeMap<String, f64>,
}

/// Run a calibration prefill pass with [`TapPoint`]s over `calibration_tokens` and quantize a
/// [`TinyCheckpointModel`] safetensors checkpoint (`L74.B.3`).
///
/// `scheme` must be `WeightScheme::Gptq4` or `WeightScheme::Awq4`. Writes the output checkpoint
/// via [`AtomicFileSafeTensorsWriter`] with `flm.calibration_digest` in `__metadata__`.
///
/// # Errors
/// Returns [`QuantError`] if reading, calibrating, quantizing, or writing the checkpoint fails.
pub fn calibrate_and_quantize_tiny_checkpoint(
    src_path: &Path,
    dst_path: &Path,
    scheme: WeightScheme,
    act_order: bool,
    calibration_tokens: &[u32],
) -> Result<CalibrationJobReceipt, QuantError> {
    if !matches!(
        scheme,
        WeightScheme::Gptq4 { .. } | WeightScheme::Awq4 { .. }
    ) {
        return Err(QuantError::UnsupportedDType(format!(
            "calibrate_and_quantize_tiny_checkpoint requires Gptq4 or Awq4, got {scheme:?}"
        )));
    }
    let st = SafeTensors::open(src_path).map_err(|e| QuantError::Io(e.to_string()))?;
    let num_layers = count_checkpoint_layers(&st);
    let tensor_order = checkpoint_tensor_order_for_layers(num_layers);
    let model = TinyCheckpointModel::load_from_safetensors(src_path)?;
    let tap_table = run_calibration_prefill(&model, &st, num_layers, scheme, calibration_tokens)?;

    let mut custom_meta = BTreeMap::new();
    custom_meta.insert(
        META_CALIBRATION_DIGEST.to_owned(),
        tap_table.calibration_digest.clone(),
    );
    custom_meta.insert(META_CALIBRATION_METHOD.to_owned(), format!("{scheme:?}"));
    let declared =
        declare_calibrated_tensors(&st, &tensor_order, scheme, act_order, &mut custom_meta)?;

    let mut meta = calibration_provenance(&tap_table, scheme)?.to_metadata_map();
    meta.extend(custom_meta);
    let mut writer = AtomicFileSafeTensorsWriter::create(dst_path, declared, meta)
        .map_err(|e| QuantError::Io(e.to_string()))?;

    let mut per_tensor_mse = BTreeMap::new();
    for name in &tensor_order {
        let job = CalibratedTensorJob {
            st: &st,
            tap_table: &tap_table,
            name,
            scheme,
            act_order,
        };
        if let Some(mse) = job.quantize_and_write(&mut writer)? {
            per_tensor_mse.insert(name.clone(), mse);
        }
    }
    writer.finish().map_err(|e| QuantError::Io(e.to_string()))?;

    Ok(CalibrationJobReceipt {
        scheme,
        calibration_digest: tap_table.calibration_digest,
        calibration_tap_dispatches: tap_table.tap_dispatch_count,
        per_tensor_mse,
    })
}

fn install_layer_taps(
    tap_table: &mut CalibrationTapTable,
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    tap_kind: TapKind,
) {
    for l in 0..num_layers.max(1) {
        let (in_stage, post_stage, mlp_stage) = if l == 0 {
            (
                "input_norm".to_owned(),
                "post_attn_norm".to_owned(),
                "mlp_swiglu".to_owned(),
            )
        } else {
            (
                format!("input_norm_{l}"),
                format!("post_attn_norm_{l}"),
                format!("mlp_swiglu_{l}"),
            )
        };
        tap_table.install_tap(TapPoint::new(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            in_stage,
            hidden_size,
            tap_kind,
        ));
        tap_table.install_tap(TapPoint::new(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            post_stage.clone(),
            hidden_size,
            tap_kind,
        ));
        tap_table.install_tap(TapPoint::new(
            format!("model.layers.{l}.mlp.up_proj.weight"),
            post_stage,
            hidden_size,
            tap_kind,
        ));
        tap_table.install_tap(TapPoint::new(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            mlp_stage,
            intermediate_size,
            tap_kind,
        ));
    }
    tap_table.install_tap(TapPoint::new(
        "lm_head.weight",
        "final_norm",
        hidden_size,
        tap_kind,
    ));
}

fn decode_plain_tensor_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>, QuantError> {
    let desc = st
        .header()
        .tensors
        .get(name)
        .ok_or_else(|| QuantError::MissingPart(name.to_owned()))?;
    let raw = st
        .tensor_bytes(name)
        .map_err(|e| QuantError::Io(e.to_string()))?;
    let numel = desc
        .shape
        .numel()
        .map_err(|e| QuantError::Io(e.to_string()))?;
    decode_row_block_to_f32(&raw, desc.dtype, 0, 1, numel)
}

fn matvec_f32(weights: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    for (r, row) in weights.chunks_exact(cols).take(rows).enumerate() {
        let mut acc = 0.0_f32;
        for (&w, &v) in row.iter().zip(x.iter()) {
            acc = w.mul_add(v, acc);
        }
        if let Some(slot) = out.get_mut(r) {
            *slot = acc;
        }
    }
    out
}

fn rmsnorm_f32(x: &[f32], weight: &[f32]) -> Vec<f32> {
    let n = f32::from(u16::try_from(x.len().max(1)).unwrap_or(1));
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / n;
    let inv_rms = (mean_sq + 1e-5_f32).sqrt().recip();
    x.iter()
        .zip(weight.iter())
        .map(|(&v, &w)| v * inv_rms * w)
        .collect()
}

fn execute_extra_layers_calibration(
    st: &SafeTensors,
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    calibration_tokens: &[u32],
    tap_table: &mut CalibrationTapTable,
) -> Result<(), QuantError> {
    if num_layers <= 1 {
        return Ok(());
    }
    let embed = decode_plain_tensor_f32(st, EMBED_TOKENS_NAME)?;
    let vocab_size = embed
        .len()
        .checked_div(hidden_size.max(1))
        .unwrap_or(1)
        .max(1);
    for l in 1..num_layers {
        let in_norm =
            decode_plain_tensor_f32(st, &format!("model.layers.{l}.input_layernorm.weight"))?;
        let q_proj =
            decode_plain_tensor_f32(st, &format!("model.layers.{l}.self_attn.q_proj.weight"))?;
        let post_norm = decode_plain_tensor_f32(
            st,
            &format!("model.layers.{l}.post_attention_layernorm.weight"),
        )?;
        let gate_proj =
            decode_plain_tensor_f32(st, &format!("model.layers.{l}.mlp.gate_proj.weight"))?;
        let up_proj = decode_plain_tensor_f32(st, &format!("model.layers.{l}.mlp.up_proj.weight"))?;
        let in_stage = format!("input_norm_{l}");
        let post_stage = format!("post_attn_norm_{l}");
        let mlp_stage = format!("mlp_swiglu_{l}");
        for &tok in calibration_tokens {
            let row_idx = (tok as usize) % vocab_size;
            let x = embed
                .get(row_idx * hidden_size..(row_idx + 1) * hidden_size)
                .unwrap_or(&[]);
            let x_n1 = rmsnorm_f32(x, &in_norm);
            let _d1 = tap_table.record_stage_activation(&in_stage, &x_n1)?;
            let attn = matvec_f32(&q_proj, hidden_size, hidden_size, &x_n1);
            let h_mid: Vec<f32> = x.iter().zip(attn.iter()).map(|(&a, &b)| a + b).collect();
            let x_n2 = rmsnorm_f32(&h_mid, &post_norm);
            let _d2 = tap_table.record_stage_activation(&post_stage, &x_n2)?;
            let gate = matvec_f32(&gate_proj, intermediate_size, hidden_size, &x_n2);
            let up = matvec_f32(&up_proj, intermediate_size, hidden_size, &x_n2);
            let swiglu: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let _d3 = tap_table.record_stage_activation(&mlp_stage, &swiglu)?;
        }
    }
    Ok(())
}

/// Install one [`TapPoint`] per calibrated projection and run the prefill pass over
/// `calibration_tokens`, returning the filled [`CalibrationTapTable`].
fn run_calibration_prefill(
    model: &TinyCheckpointModel,
    st: &SafeTensors,
    num_layers: usize,
    scheme: WeightScheme,
    calibration_tokens: &[u32],
) -> Result<CalibrationTapTable, QuantError> {
    let tap_kind = if matches!(scheme, WeightScheme::Gptq4 { .. }) {
        TapKind::GptqHessian
    } else {
        TapKind::AwqChannelAbsMean
    };
    let mut tap_table = CalibrationTapTable::new_for_corpus(calibration_tokens);
    install_layer_taps(
        &mut tap_table,
        num_layers,
        model.hidden_size,
        model.intermediate_size,
        tap_kind,
    );

    let mut logits_scratch = vec![0.0_f32; model.vocab_size];
    for &tok in calibration_tokens {
        model.forward_token_with_taps(tok, Some(&mut tap_table), &mut logits_scratch)?;
    }
    execute_extra_layers_calibration(
        st,
        num_layers,
        model.hidden_size,
        model.intermediate_size,
        calibration_tokens,
        &mut tap_table,
    )?;
    Ok(tap_table)
}

/// Declare the output tensors of every checkpoint tensor and record each tensor's scheme under
/// [`META_TENSOR_SCHEME_PREFIX`] in `custom_meta`.
fn declare_calibrated_tensors(
    st: &SafeTensors,
    tensor_order: &[String],
    scheme: WeightScheme,
    act_order: bool,
    custom_meta: &mut BTreeMap<String, String>,
) -> Result<Vec<DeclaredTensor>, QuantError> {
    let mut declared = Vec::new();
    for name in tensor_order {
        let desc = st
            .header()
            .tensors
            .get(name.as_str())
            .ok_or_else(|| QuantError::MissingPart(name.clone()))?;
        let dims = desc.shape.as_slice();
        let meta_key = format!("{META_TENSOR_SCHEME_PREFIX}{name}");
        if dims.len() < 2 {
            custom_meta.insert(meta_key, PLAIN_SCHEME_LABEL.to_owned());
            declared.push(
                DeclaredTensor::new(name.clone(), DType::F32, desc.shape)
                    .map_err(|e| QuantError::Io(e.to_string()))?,
            );
            continue;
        }
        let matrix = MatrixDims::from_shape(name, dims)?;
        let tensor_scheme = if name == EMBED_TOKENS_NAME {
            WeightScheme::affine4_default()
        } else {
            scheme
        };
        custom_meta.insert(meta_key, format!("{tensor_scheme:?}"));
        declare_grouped_affine_tensors(
            &mut declared,
            name,
            matrix,
            packed_row_words(matrix.in_f),
            DType::BF16,
        )?;
        if matches!(tensor_scheme, WeightScheme::Gptq4 { .. }) && act_order {
            let stem = strip_weight_suffix(name);
            declared.push(
                DeclaredTensor::new(
                    format!("{stem}.g_idx"),
                    DType::I32,
                    Shape::from([matrix.in_f]),
                )
                .map_err(|e| QuantError::Io(e.to_string()))?,
            );
        }
    }
    Ok(declared)
}

/// Writer provenance recorded in `__metadata__` for a calibrated checkpoint.
fn calibration_provenance(
    tap_table: &CalibrationTapTable,
    scheme: WeightScheme,
) -> Result<WriterProvenance, QuantError> {
    let group_size = u32::try_from(GROUP_SIZE).map_err(|err| {
        QuantError::CastError(format!("GROUP_SIZE {GROUP_SIZE} does not fit u32: {err}"))
    })?;
    Ok(WriterProvenance {
        source_digests: vec![tap_table.calibration_digest.clone()],
        source_scheme: "Plain(BF16)".to_owned(),
        target_scheme: format!("{scheme:?}"),
        group_size,
        estimator: format!("{scheme:?}"),
        calibration_digest: Some(tap_table.calibration_digest.clone()),
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: format!("flm quantize --method {scheme:?}"),
    })
}

/// Borrowed packed words and `f32` group parameters of one calibrated 4-bit matrix.
struct Affine4Parts<'a> {
    w_q: &'a [u32],
    scales: &'a [f32],
    biases: &'a [f32],
}

/// Calibration reconstruction MSE of a quantized matrix: the squared calibration-output error
/// of every row (see [`row_calibration_output_sq_err`]) averaged over all `out_f * in_f` weights.
fn calibrated_matrix_mse(
    vals: &[f32],
    parts: &Affine4Parts<'_>,
    dims: MatrixDims,
    samples: &[f32],
) -> Result<f64, QuantError> {
    let element_count = dims.out_f.checked_mul(dims.in_f).ok_or_else(|| {
        QuantError::CastError(format!(
            "matrix element count {}x{} overflows usize",
            dims.out_f, dims.in_f
        ))
    })?;
    if element_count == 0 {
        return Err(QuantError::DimensionMismatch(format!(
            "cannot compute calibration MSE of an empty {}x{} matrix",
            dims.out_f, dims.in_f
        )));
    }
    let words_per_row = packed_row_words(dims.in_f);
    let groups_per_row = dims.groups_per_row()?;
    let mut deq = vec![0.0_f32; dims.in_f];
    let mut sq_err = 0.0_f64;
    let rows = vals
        .chunks_exact(dims.in_f)
        .zip(parts.w_q.chunks_exact(words_per_row))
        .zip(
            parts
                .scales
                .chunks_exact(groups_per_row)
                .zip(parts.biases.chunks_exact(groups_per_row)),
        );
    for ((orig_row, packed_row), (scale_row, bias_row)) in rows {
        dequant_affine_row(
            packed_row, scale_row, bias_row, dims.in_f, GROUP_SIZE, &mut deq,
        );
        sq_err += row_calibration_output_sq_err(orig_row, &deq, samples, dims.in_f);
    }
    Ok(sq_err / element_count_f64(element_count)?)
}

/// One checkpoint tensor to quantize and write into the calibrated output file.
struct CalibratedTensorJob<'a> {
    st: &'a SafeTensors,
    tap_table: &'a CalibrationTapTable,
    name: &'a str,
    scheme: WeightScheme,
    act_order: bool,
}

impl CalibratedTensorJob<'_> {
    /// Quantize the tensor with its scheme and write every output part.
    ///
    /// Returns the calibration MSE for calibrated projections, `Some(0.0)` for plain tensors,
    /// and `None` for the RTN-quantized embedding matrix, which records no MSE.
    fn quantize_and_write(
        &self,
        writer: &mut AtomicFileSafeTensorsWriter,
    ) -> Result<Option<f64>, QuantError> {
        let name = self.name;
        let desc = self
            .st
            .header()
            .tensors
            .get(name)
            .ok_or_else(|| QuantError::MissingPart(name.to_owned()))?;
        let raw_bytes = self
            .st
            .tensor_bytes(name)
            .map_err(|e| QuantError::Io(e.to_string()))?;
        let dims = desc.shape.as_slice();
        if dims.len() < 2 {
            let numel = desc
                .shape
                .numel()
                .map_err(|e| QuantError::Io(e.to_string()))?;
            let vals = decode_row_block_to_f32(&raw_bytes, desc.dtype, 0, 1, numel)?;
            writer
                .write_tensor(name, bytemuck::cast_slice(&vals))
                .map_err(|e| QuantError::Io(e.to_string()))?;
            return Ok(Some(0.0));
        }
        let matrix = MatrixDims::from_shape(name, dims)?;
        let vals = decode_row_block_to_f32(&raw_bytes, desc.dtype, 0, matrix.out_f, matrix.in_f)?;
        if name == EMBED_TOKENS_NAME {
            let q = quantize_affine4(
                &vals,
                matrix.out_f,
                matrix.in_f,
                GROUP_SIZE,
                Estimator::RoundToNearest,
            )?;
            let scales_bf16: Vec<u16> = q.scales.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            let biases_bf16: Vec<u16> = q.biases.iter().map(|&v| f32_to_bf16_bits(v)).collect();
            write_grouped_affine_tensors(writer, name, &q.w_q, &scales_bf16, &biases_bf16)?;
            return Ok(None);
        }
        let mse = if matches!(self.scheme, WeightScheme::Gptq4 { .. }) {
            self.write_gptq4(writer, &vals, matrix)?
        } else {
            self.write_awq4(writer, &vals, matrix)?
        };
        Ok(Some(mse))
    }

    /// GPTQ-quantize the matrix, write its parts (plus `.g_idx` under `act_order`), and return
    /// its calibration MSE.
    fn write_gptq4(
        &self,
        writer: &mut AtomicFileSafeTensorsWriter,
        vals: &[f32],
        matrix: MatrixDims,
    ) -> Result<f64, QuantError> {
        let name = self.name;
        let acc = self
            .tap_table
            .gptq_accumulator(name)
            .ok_or_else(|| QuantError::MissingPart(format!("missing GPTQ tap for {name}")))?;
        let q = quantize_gptq4(
            vals,
            matrix.out_f,
            matrix.in_f,
            GROUP_SIZE,
            self.act_order,
            acc,
            DEFAULT_GPTQ_DAMPING,
        )?;
        let parts = Affine4Parts {
            w_q: &q.w_q,
            scales: &q.scales,
            biases: &q.biases,
        };
        let mse = calibrated_matrix_mse(vals, &parts, matrix, &acc.samples)?;
        write_grouped_affine_tensors(writer, name, &q.w_q, &q.scales_bf16, &q.biases_bf16)?;
        if self.act_order {
            let stem = strip_weight_suffix(name);
            writer
                .write_tensor(&format!("{stem}.g_idx"), bytemuck::cast_slice(&q.g_idx))
                .map_err(|e| QuantError::Io(e.to_string()))?;
        }
        Ok(mse)
    }

    /// AWQ-quantize the matrix, write its parts, and return its calibration MSE.
    fn write_awq4(
        &self,
        writer: &mut AtomicFileSafeTensorsWriter,
        vals: &[f32],
        matrix: MatrixDims,
    ) -> Result<f64, QuantError> {
        let name = self.name;
        let acc = self
            .tap_table
            .awq_accumulator(name)
            .ok_or_else(|| QuantError::MissingPart(format!("missing AWQ tap for {name}")))?;
        let q = quantize_awq4(vals, matrix.out_f, matrix.in_f, GROUP_SIZE, acc)?;
        let parts = Affine4Parts {
            w_q: &q.w_q,
            scales: &q.scales,
            biases: &q.biases,
        };
        let mse = calibrated_matrix_mse(vals, &parts, matrix, &acc.samples)?;
        write_grouped_affine_tensors(writer, name, &q.w_q, &q.scales_bf16, &q.biases_bf16)?;
        Ok(mse)
    }
}

/// Compute the mean position-wise KL divergence between a reference and a candidate model.
///
/// For every position `t` of `eval_tokens` this evaluates `KL(P_ref(. | x_t) || P_cand(. | x_t))`
/// between the reference [`TinyCheckpointModel`] and the quantized candidate and returns the mean
/// over positions (`docs/design/training_and_quant.md` §3.5–3.6).
///
/// # Errors
/// Returns [`QuantError`] if forward evaluation fails or `eval_tokens` is empty.
pub fn evaluate_checkpoint_kl_divergence(
    reference: &TinyCheckpointModel,
    candidate: &TinyCheckpointModel,
    eval_tokens: &[u32],
) -> Result<f64, QuantError> {
    if eval_tokens.is_empty() {
        return Err(QuantError::DimensionMismatch(
            "eval_tokens must not be empty".to_owned(),
        ));
    }
    let vocab = reference.vocab_size;
    let mut ref_logits = vec![0.0_f32; vocab];
    let mut cand_logits = vec![0.0_f32; vocab];
    let mut kl_sum = 0.0_f64;

    for &tok in eval_tokens {
        reference.forward_token_logits(tok, &mut ref_logits)?;
        candidate.forward_token_logits(tok, &mut cand_logits)?;
        kl_sum += position_kl_divergence(&ref_logits, &cand_logits);
    }

    Ok((kl_sum / element_count_f64(eval_tokens.len())?).max(0.0))
}

/// `KL(P || Q)` of the softmax distributions of two logit vectors, evaluated in `f64` with
/// max-subtracted log-sum-exp normalization.
fn position_kl_divergence(ref_logits: &[f32], cand_logits: &[f32]) -> f64 {
    let max_ref = ref_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max_cand = cand_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let sum_ref: f64 = ref_logits
        .iter()
        .map(|&l| f64::from(l - max_ref).exp())
        .sum();
    let sum_cand: f64 = cand_logits
        .iter()
        .map(|&l| f64::from(l - max_cand).exp())
        .sum();
    let log_z_ref = sum_ref.ln();
    let log_z_cand = sum_cand.ln();

    let mut kl = 0.0_f64;
    for (&ref_logit, &cand_logit) in ref_logits.iter().zip(cand_logits.iter()) {
        let log_p = f64::from(ref_logit - max_ref) - log_z_ref;
        let log_q = f64::from(cand_logit - max_cand) - log_z_cand;
        let p = log_p.exp();
        if p > 0.0 {
            kl += p * (log_p - log_q);
        }
    }
    kl
}

/// Collect a diagonal second-moment [`flm_safetensors::gguf::ImportanceMatrix`] from a checkpoint (`L137.B.2`, `L168.A.9`).
///
/// Accumulates `I_i = sum_t x_{t,i}^2` across `calibration_tokens` for every layer in `src_path`.
///
/// # Errors
/// Returns [`QuantError`] if loading the checkpoint or running the calibration prefill fails.
pub fn collect_imatrix_from_tiny_checkpoint(
    src_path: &Path,
    calibration_tokens: &[u32],
) -> Result<flm_safetensors::gguf::ImportanceMatrix, QuantError> {
    let st = SafeTensors::open(src_path).map_err(|e| QuantError::Io(e.to_string()))?;
    let num_layers = count_checkpoint_layers(&st);
    let model = TinyCheckpointModel::load_from_safetensors(src_path)?;
    let mut tap_table = CalibrationTapTable::new_for_corpus(calibration_tokens);
    install_layer_taps(
        &mut tap_table,
        num_layers,
        model.hidden_size,
        model.intermediate_size,
        TapKind::ImatrixSecondMoment,
    );
    let mut logits_scratch = vec![0.0_f32; model.vocab_size];
    for &tok in calibration_tokens {
        model.forward_token_with_taps(tok, Some(&mut tap_table), &mut logits_scratch)?;
    }
    execute_extra_layers_calibration(
        &st,
        num_layers,
        model.hidden_size,
        model.intermediate_size,
        calibration_tokens,
        &mut tap_table,
    )?;
    let chunk_size = u32::try_from(calibration_tokens.len().max(1))
        .map_err(|e| QuantError::CastError(format!("chunk_size overflow: {e}")))?;
    tap_table.to_importance_matrix(vec![src_path.display().to_string()], chunk_size)
}

/// Quantize a checkpoint into `Affine4` using a pre-computed [`flm_safetensors::gguf::ImportanceMatrix`] (`L137.B.2`, `L168.A.9`).
///
/// # Errors
/// Returns [`QuantError`] if reading, quantizing, or writing the checkpoint fails.
pub fn quantize_tiny_checkpoint_with_imatrix(
    src_path: &Path,
    dst_path: &Path,
    imatrix: &flm_safetensors::gguf::ImportanceMatrix,
) -> Result<BTreeMap<String, f64>, QuantError> {
    let st = SafeTensors::open(src_path).map_err(|e| QuantError::Io(e.to_string()))?;
    let num_layers = count_checkpoint_layers(&st);
    let tensor_order = checkpoint_tensor_order_for_layers(num_layers);
    let mut custom_meta = BTreeMap::new();
    custom_meta.insert(META_CALIBRATION_METHOD.to_owned(), "imatrix".to_owned());
    let declared = declare_calibrated_tensors(
        &st,
        &tensor_order,
        WeightScheme::affine4_default(),
        false,
        &mut custom_meta,
    )?;
    let prov = WriterProvenance {
        source_digests: vec![],
        source_scheme: "Plain(BF16)".to_owned(),
        target_scheme: format!("{:?}", WeightScheme::affine4_default()),
        group_size: u32::try_from(GROUP_SIZE).map_err(|e| QuantError::CastError(e.to_string()))?,
        estimator: "ImatrixWeighted".to_owned(),
        calibration_digest: None,
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: "flm quantize --imatrix".to_owned(),
    };
    let mut meta = prov.to_metadata_map();
    meta.extend(custom_meta);
    let mut writer = AtomicFileSafeTensorsWriter::create(dst_path, declared, meta)
        .map_err(|e| QuantError::Io(e.to_string()))?;

    let mut per_tensor_mse = BTreeMap::new();
    for name in &tensor_order {
        let desc = st
            .header()
            .tensors
            .get(name.as_str())
            .ok_or_else(|| QuantError::MissingPart(name.clone()))?;
        let raw_bytes = st
            .tensor_bytes(name)
            .map_err(|e| QuantError::Io(e.to_string()))?;
        let dims = desc.shape.as_slice();
        if dims.len() < 2 {
            let numel = desc
                .shape
                .numel()
                .map_err(|e| QuantError::Io(e.to_string()))?;
            let vals = decode_row_block_to_f32(&raw_bytes, desc.dtype, 0, 1, numel)?;
            writer
                .write_tensor(name, bytemuck::cast_slice(&vals))
                .map_err(|e| QuantError::Io(e.to_string()))?;
            continue;
        }
        let matrix = MatrixDims::from_shape(name, dims)?;
        let vals = decode_row_block_to_f32(&raw_bytes, desc.dtype, 0, matrix.out_f, matrix.in_f)?;
        let imp_row = imatrix.row_for_tensor(name);
        let q = quantize_imatrix_matrix_tensor(&vals, matrix, imp_row)?;
        write_grouped_affine_tensors(&mut writer, name, &q.w_q, &q.scales_bf16, &q.biases_bf16)?;
        per_tensor_mse.insert(name.clone(), q.weighted_err);
    }
    writer.finish().map_err(|e| QuantError::Io(e.to_string()))?;
    Ok(per_tensor_mse)
}

struct QuantizedMatrixTensor {
    w_q: Vec<u32>,
    scales_bf16: Vec<u16>,
    biases_bf16: Vec<u16>,
    weighted_err: f64,
}

fn quantize_imatrix_matrix_tensor(
    vals: &[f32],
    matrix: MatrixDims,
    imp_row: Option<&flm_safetensors::gguf::ImportanceRow>,
) -> Result<QuantizedMatrixTensor, QuantError> {
    let mut awq_acc = crate::calibration::AwqScaleAccumulator::new(matrix.in_f);
    if let Some(ir) = imp_row
        && ir.values.len() == matrix.in_f
    {
        let sqrt_row: Vec<f32> = ir.values.iter().map(|&v| v.max(1e-8).sqrt()).collect();
        awq_acc.accumulate_row(&sqrt_row)?;
    }
    if awq_acc.sample_count > 0 {
        let q = quantize_awq4(vals, matrix.out_f, matrix.in_f, GROUP_SIZE, &awq_acc)?;
        let words_per_row = packed_row_words(matrix.in_f);
        let groups_per_row = matrix.groups_per_row()?;
        let mut deq = vec![0.0_f32; matrix.in_f];
        let mut sq_err = 0.0_f64;
        for ((orig_row, packed_row), (scale_row, bias_row)) in vals
            .chunks_exact(matrix.in_f)
            .zip(q.w_q.chunks_exact(words_per_row))
            .zip(
                q.scales
                    .chunks_exact(groups_per_row)
                    .zip(q.biases.chunks_exact(groups_per_row)),
            )
        {
            dequant_affine_row(
                packed_row,
                scale_row,
                bias_row,
                matrix.in_f,
                GROUP_SIZE,
                &mut deq,
            );
            sq_err += crate::calibration::weighted_reconstruction_sq_err(
                orig_row,
                &deq,
                &q.channel_scales,
            );
        }
        Ok(QuantizedMatrixTensor {
            w_q: q.w_q,
            scales_bf16: q.scales_bf16,
            biases_bf16: q.biases_bf16,
            weighted_err: sq_err,
        })
    } else {
        let q = quantize_affine4(
            vals,
            matrix.out_f,
            matrix.in_f,
            GROUP_SIZE,
            Estimator::RoundToNearest,
        )?;
        let s_bf16: Vec<u16> = q.scales.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let b_bf16: Vec<u16> = q.biases.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        Ok(QuantizedMatrixTensor {
            w_q: q.w_q,
            scales_bf16: s_bf16,
            biases_bf16: b_bf16,
            weighted_err: 0.0,
        })
    }
}

/// Evaluate weighted reconstruction error across K-quant, I-quant, and ternary formats (`L137.B.2`).
///
/// # Errors
/// Returns [`QuantError`] if `row.len()` is zero or not a multiple of `256`.
pub fn evaluate_kquant_and_iquant_imatrix_suite(
    row: &[f32],
    importance: Option<&[f32]>,
) -> Result<BTreeMap<&'static str, f64>, QuantError> {
    let qk = crate::k_quants::QK_K;
    if row.is_empty() || !row.len().is_multiple_of(qk) {
        return Err(QuantError::DimensionMismatch(format!(
            "evaluate_kquant_and_iquant_imatrix_suite: row length {} must be a positive multiple of {qk}",
            row.len()
        )));
    }
    let default_weights = vec![1.0_f32; row.len()];
    let weights = importance.unwrap_or(&default_weights);
    let imp_row = match importance {
        Some(imp) => Some(
            flm_safetensors::gguf::ImportanceRow::new(imp.to_vec(), 1)
                .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?,
        ),
        None => None,
    };
    let n_sb = row.len().div_euclid(qk);
    let n_b32 = row.len().div_euclid(32);
    let mut deq = vec![0.0_f32; row.len()];
    let mut out = BTreeMap::new();
    evaluate_kquant_imatrix_formats(row, imp_row.as_ref(), weights, n_sb, &mut deq, &mut out)?;
    evaluate_iquant_tq_imatrix_formats(
        row,
        imp_row.as_ref(),
        weights,
        n_sb,
        n_b32,
        &mut deq,
        &mut out,
    )?;
    Ok(out)
}

fn evaluate_kquant_imatrix_formats(
    row: &[f32],
    imp_row: Option<&flm_safetensors::gguf::ImportanceRow>,
    weights: &[f32],
    n_sb: usize,
    deq: &mut [f32],
    out: &mut BTreeMap<&'static str, f64>,
) -> Result<(), QuantError> {
    let mut y = [0.0_f32; 1];
    let mut b_q2 = vec![crate::k_quants::BlockQ2_K::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::k_quants::quantize_row_q2_k_with_imatrix(row, imp_row, &mut b_q2);
    } else {
        crate::k_quants::quantize_row_q2_k(row, &mut b_q2);
    }
    crate::k_quants::dequantize_row_q2_k(&b_q2, deq);
    crate::k_quants::qmv_q2_k(&b_q2, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "Q2_K",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    let mut b_q3 = vec![crate::k_quants::BlockQ3_K::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::k_quants::quantize_row_q3_k_with_imatrix(row, imp_row, &mut b_q3);
    } else {
        crate::k_quants::quantize_row_q3_k(row, &mut b_q3);
    }
    crate::k_quants::dequantize_row_q3_k(&b_q3, deq);
    crate::k_quants::qmv_q3_k(&b_q3, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "Q3_K",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    let mut b_q4 = vec![crate::k_quants::BlockQ4_K::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::k_quants::quantize_row_q4_k_with_imatrix(row, imp_row, &mut b_q4);
    } else {
        crate::k_quants::quantize_row_q4_k(row, &mut b_q4);
    }
    crate::k_quants::dequantize_row_q4_k(&b_q4, deq);
    crate::k_quants::qmv_q4_k(&b_q4, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "Q4_K",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    let mut b_q5 = vec![crate::k_quants::BlockQ5_K::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::k_quants::quantize_row_q5_k_with_imatrix(row, imp_row, &mut b_q5);
    } else {
        crate::k_quants::quantize_row_q5_k(row, &mut b_q5);
    }
    crate::k_quants::dequantize_row_q5_k(&b_q5, deq);
    crate::k_quants::qmv_q5_k(&b_q5, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "Q5_K",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    let mut b_q6 = vec![crate::k_quants::BlockQ6_K::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::k_quants::quantize_row_q6_k_with_imatrix(row, imp_row, &mut b_q6);
    } else {
        crate::k_quants::quantize_row_q6_k(row, &mut b_q6);
    }
    crate::k_quants::dequantize_row_q6_k(&b_q6, deq);
    crate::k_quants::qmv_q6_k(&b_q6, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "Q6_K",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );
    Ok(())
}

fn evaluate_iquant_tq_imatrix_formats(
    row: &[f32],
    imp_row: Option<&flm_safetensors::gguf::ImportanceRow>,
    weights: &[f32],
    n_sb: usize,
    n_b32: usize,
    deq: &mut [f32],
    out: &mut BTreeMap<&'static str, f64>,
) -> Result<(), QuantError> {
    let mut y = [0.0_f32; 1];
    let mut b_iq4nl = vec![crate::iq4_nl::BlockIQ4_NL::zeroed(); n_b32];
    if imp_row.is_some() {
        crate::iq4_nl::quantize_row_iq4_nl_with_imatrix(row, imp_row, &mut b_iq4nl);
    } else {
        crate::iq4_nl::quantize_row_iq4_nl(row, &mut b_iq4nl);
    }
    crate::iq4_nl::dequantize_row_iq4_nl(&b_iq4nl, deq);
    crate::iq4_nl::qmv_iq4_nl(&b_iq4nl, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "IQ4_NL",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    let mut b_iq4xs = vec![crate::iq4_nl::BlockIQ4_XS::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::iq4_nl::quantize_row_iq4_xs_with_imatrix(row, imp_row, &mut b_iq4xs);
    } else {
        crate::iq4_nl::quantize_row_iq4_xs(row, &mut b_iq4xs);
    }
    crate::iq4_nl::dequantize_row_iq4_xs(&b_iq4xs, deq);
    crate::iq4_nl::qmv_iq4_xs(&b_iq4xs, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "IQ4_XS",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    let mut blocks_tq1 = vec![crate::iq4_nl::BlockTQ1_0::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::iq4_nl::quantize_row_tq1_0_with_imatrix(row, imp_row, &mut blocks_tq1);
    } else {
        crate::iq4_nl::quantize_row_tq1_0(row, &mut blocks_tq1);
    }
    crate::iq4_nl::dequantize_row_tq1_0(&blocks_tq1, deq);
    crate::iq4_nl::qmv_tq1_0(&blocks_tq1, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "TQ1_0",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    let mut blocks_tq2 = vec![crate::iq4_nl::BlockTQ2_0::zeroed(); n_sb];
    if imp_row.is_some() {
        crate::iq4_nl::quantize_row_tq2_0_with_imatrix(row, imp_row, &mut blocks_tq2);
    } else {
        crate::iq4_nl::quantize_row_tq2_0(row, &mut blocks_tq2);
    }
    crate::iq4_nl::dequantize_row_tq2_0(&blocks_tq2, deq);
    crate::iq4_nl::qmv_tq2_0(&blocks_tq2, 1, row.len(), row, &mut y)
        .map_err(|e| QuantError::DimensionMismatch(e.to_string()))?;
    out.insert(
        "TQ2_0",
        crate::calibration::weighted_reconstruction_sq_err(row, deq, weights),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_multi_layer_bf16_fixture(
        path: &Path,
        num_layers: usize,
        vocab_size: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) {
        let order = checkpoint_tensor_order_for_layers(num_layers);
        let mut declared = Vec::with_capacity(order.len());
        let mut shapes = Vec::with_capacity(order.len());
        for name in &order {
            let shape = if name == EMBED_TOKENS_NAME || name == "lm_head.weight" {
                vec![vocab_size, hidden_size]
            } else if name.ends_with("layernorm.weight") || name == "model.norm.weight" {
                vec![hidden_size]
            } else if name.ends_with("q_proj.weight") {
                vec![hidden_size, hidden_size]
            } else if name.ends_with("gate_proj.weight") || name.ends_with("up_proj.weight") {
                vec![intermediate_size, hidden_size]
            } else {
                vec![hidden_size, intermediate_size]
            };
            let s = Shape::new(&shape).expect("valid shape");
            declared.push(
                DeclaredTensor::new(name.clone(), DType::BF16, s).expect("valid DeclaredTensor"),
            );
            shapes.push((name.clone(), shape));
        }
        let prov = WriterProvenance {
            source_digests: vec!["multi_layer_fixture".to_owned()],
            source_scheme: "Plain(BF16)".to_owned(),
            target_scheme: "Plain(BF16)".to_owned(),
            group_size: 64,
            estimator: "RoundToNearest".to_owned(),
            calibration_digest: None,
            writer_version: env!("CARGO_PKG_VERSION").to_owned(),
            command_line: "write_multi_layer_bf16_fixture".to_owned(),
        };
        let mut writer =
            AtomicFileSafeTensorsWriter::create(path, declared, prov.to_metadata_map())
                .expect("writer create");
        for (t_idx, (name, shape)) in shapes.iter().enumerate() {
            let numel: usize = shape.iter().product();
            let words: Vec<u16> = (0..numel)
                .map(|i| {
                    let v = if shape.len() == 1 {
                        1.0_f32
                    } else {
                        let phase = u16::try_from((t_idx * 13 + i) % 29).expect("fits u16");
                        (f32::from(phase) - 14.0_f32) * 0.02_f32
                    };
                    f32_to_bf16_bits(v).to_le()
                })
                .collect();
            writer
                .write_tensor(name, bytemuck::cast_slice(&words))
                .expect("write_tensor");
        }
        writer.finish().expect("writer finish");
    }

    #[test]
    fn test_calibrate_and_quantize_supports_arbitrary_num_layers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src_path = dir.path().join("src_3layer.safetensors");
        let dst_gptq = dir.path().join("dst_gptq_3layer.safetensors");
        let dst_imatrix = dir.path().join("dst_imatrix_3layer.safetensors");

        write_multi_layer_bf16_fixture(&src_path, 3, 16, 64, 128);
        let st = SafeTensors::open(&src_path).expect("open src");
        assert_eq!(count_checkpoint_layers(&st), 3);

        let corpus = [1_u32, 3, 5, 7];
        let receipt = calibrate_and_quantize_tiny_checkpoint(
            &src_path,
            &dst_gptq,
            WeightScheme::Gptq4 {
                group: GROUP_SIZE,
                act_order: false,
            },
            false,
            &corpus,
        )
        .expect("3-layer GPTQ calibration must succeed");
        assert!(
            receipt
                .per_tensor_mse
                .contains_key("model.layers.2.self_attn.q_proj.weight")
        );
        assert!(
            receipt
                .per_tensor_mse
                .contains_key("model.layers.2.mlp.down_proj.weight")
        );

        let imatrix = collect_imatrix_from_tiny_checkpoint(&src_path, &corpus)
            .expect("3-layer collect_imatrix must succeed");
        assert!(
            imatrix
                .row_for_tensor("model.layers.2.self_attn.q_proj.weight")
                .is_some()
        );
        let mse_map = quantize_tiny_checkpoint_with_imatrix(&src_path, &dst_imatrix, &imatrix)
            .expect("3-layer quantize_with_imatrix must succeed");
        assert!(mse_map.contains_key("model.layers.2.mlp.gate_proj.weight"));
    }
}
