//! Frequency-stratified mixed-precision MoE expert quantization helpers (`L97.C.2`).

use super::{
    ExpertBitWidth, GROUP_SIZE, LayerExpertActivationHistogram, MixedPrecisionExpertBundle, Result,
    dequant_mixed_affine, quantize_mixed_affine,
};

/// Quantize a single MoE expert bundle (`gate`, `up`, `down`) at the assigned [`ExpertBitWidth`] (`L97.C.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Quant`] if tensor dimensions do not match `hidden_size` and `intermediate_size`.
pub fn quantize_expert_bundle_mixed(
    (layer_idx, expert_id): (usize, usize),
    bit_width: ExpertBitWidth,
    hidden_size: usize,
    intermediate_size: usize,
    gate_f32: &[f32],
    up_f32: &[f32],
    down_f32: &[f32],
) -> Result<MixedPrecisionExpertBundle> {
    Ok(MixedPrecisionExpertBundle {
        layer_idx,
        expert_id,
        bit_width,
        hidden_size,
        intermediate_size,
        gate: quantize_mixed_affine(
            gate_f32,
            intermediate_size,
            hidden_size,
            GROUP_SIZE,
            bit_width,
        )?,
        up: quantize_mixed_affine(
            up_f32,
            intermediate_size,
            hidden_size,
            GROUP_SIZE,
            bit_width,
        )?,
        down: quantize_mixed_affine(
            down_f32,
            hidden_size,
            intermediate_size,
            GROUP_SIZE,
            bit_width,
        )?,
    })
}

/// Dequantize a [`MixedPrecisionExpertBundle`] back into `(gate_f32, up_f32, down_f32)` (`L97.C.2`).
#[must_use]
pub fn dequant_expert_bundle_mixed(
    bundle: &MixedPrecisionExpertBundle,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        dequant_mixed_affine(&bundle.gate),
        dequant_mixed_affine(&bundle.up),
        dequant_mixed_affine(&bundle.down),
    )
}

/// Evaluation summary comparing frequency-stratified mixed-precision expert quantization against uniform `4-bit` (`L97.C.2`).
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyStratifiedEvalSummary {
    /// Per-expert assigned bit width (`0..num_experts`).
    pub assigned_bit_widths: Vec<ExpertBitWidth>,
    /// Total byte size when all experts use uniform 4-bit quantization.
    pub uniform_4bit_total_bytes: usize,
    /// Total byte size under frequency-stratified mixed-precision quantization.
    pub stratified_total_bytes: usize,
    /// Slot capacity gain ratio (`uniform_4bit_total_bytes / stratified_total_bytes`).
    pub slot_capacity_gain_ratio: f64,
    /// Activation-frequency-weighted reconstruction MSE under uniform 4-bit quantization.
    pub weighted_mse_uniform_4bit: f64,
    /// Activation-frequency-weighted reconstruction MSE under frequency-stratified quantization.
    pub weighted_mse_stratified: f64,
    /// Activation-frequency-weighted reconstruction MSE under uniform cold quantization.
    pub weighted_mse_uniform_cold: f64,
}

/// Evaluate frequency-stratified mixed-precision quantization on a layer's experts (`L97.C.2`).
///
/// # Errors
/// Returns [`flm_common::Error::Quant`] if any expert weight slice fails quantization.
// NOLINT: Activation counts, element counts, and byte totals fit in f64
#[expect(
    clippy::cast_precision_loss,
    reason = "Activation counts, element counts, and byte totals fit in f64"
)]
pub fn evaluate_frequency_stratified_layer_quant(
    histogram: &LayerExpertActivationHistogram,
    hot_fraction: f32,
    cold_bit_width: ExpertBitWidth,
    hidden_size: usize,
    intermediate_size: usize,
    expert_weights: &[(Vec<f32>, Vec<f32>, Vec<f32>)],
) -> Result<FrequencyStratifiedEvalSummary> {
    let assigned_bit_widths = histogram.assign_stratified_bit_widths(hot_fraction, cold_bit_width);
    let total_activations: f64 = histogram
        .activation_counts
        .iter()
        .map(|&c| c as f64)
        .sum::<f64>()
        .max(1.0);
    let (mut uniform_4bit_total_bytes, mut stratified_total_bytes) = (0usize, 0usize);
    let (mut weighted_mse_uniform_4bit, mut weighted_mse_stratified, mut weighted_mse_uniform_cold) =
        (0.0_f64, 0.0_f64, 0.0_f64);

    for (expert_id, ((gate, up, down), &bw)) in expert_weights
        .iter()
        .zip(assigned_bit_widths.iter())
        .enumerate()
    {
        let count_f64 = match histogram.activation_counts.get(expert_id) {
            Some(&c) => c as f64,
            None => 0.0,
        };
        let weight = count_f64 / total_activations;
        let b_4 = quantize_expert_bundle_mixed(
            (histogram.layer_idx, expert_id),
            ExpertBitWidth::FourBit,
            hidden_size,
            intermediate_size,
            gate,
            up,
            down,
        )?;
        let b_cold = quantize_expert_bundle_mixed(
            (histogram.layer_idx, expert_id),
            cold_bit_width,
            hidden_size,
            intermediate_size,
            gate,
            up,
            down,
        )?;
        let b_strat = if bw == ExpertBitWidth::FourBit {
            &b_4
        } else {
            &b_cold
        };
        uniform_4bit_total_bytes += b_4.total_bundle_bytes();
        stratified_total_bytes += b_strat.total_bundle_bytes();

        let mse_of = |b: &MixedPrecisionExpertBundle| -> f64 {
            let (dg, du, dd) = dequant_expert_bundle_mixed(b);
            let sq: f64 = gate
                .iter()
                .zip(&dg)
                .chain(up.iter().zip(&du))
                .chain(down.iter().zip(&dd))
                .map(|(&a, &r)| {
                    let d = f64::from(a) - f64::from(r);
                    d * d
                })
                .sum();
            sq / ((gate.len() + up.len() + down.len()).max(1) as f64)
        };
        let mse_4 = mse_of(&b_4);
        let mse_c = mse_of(&b_cold);
        weighted_mse_uniform_4bit += weight * mse_4;
        weighted_mse_uniform_cold += weight * mse_c;
        weighted_mse_stratified += weight
            * if bw == ExpertBitWidth::FourBit {
                mse_4
            } else {
                mse_c
            };
    }
    let slot_capacity_gain_ratio =
        (uniform_4bit_total_bytes as f64) / (stratified_total_bytes.max(1) as f64);
    Ok(FrequencyStratifiedEvalSummary {
        assigned_bit_widths,
        uniform_4bit_total_bytes,
        stratified_total_bytes,
        slot_capacity_gain_ratio,
        weighted_mse_uniform_4bit,
        weighted_mse_stratified,
        weighted_mse_uniform_cold,
    })
}
