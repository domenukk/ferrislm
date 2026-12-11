// verification-level: V5
//! Integration test for Track `L97.C.2`: Frequency-stratified mixed-precision expert quantization
//! (`4-bit` hot head experts / `2-bit`–`3-bit` cold tail experts).
#![cfg(test)]

use flm_quant::{
    DEFAULT_HOT_EXPERT_FRACTION, ExpertBitWidth, GROUP_SIZE, LayerExpertActivationHistogram,
    dequant_expert_bundle_mixed, evaluate_frequency_stratified_layer_quant,
    expert_bundle_bytes_for_bit_width, quantize_expert_bundle_mixed,
};

const LAYER_IDX: usize = 3;
const NUM_EXPERTS: usize = 20;
const HOT_EXPERT_IDS: [usize; 4] = [2, 7, 11, 16];
const HOT_ACTIVATION_BASE: u64 = 500;
const COLD_ACTIVATION_BASE: u64 = 8;
const HIDDEN_SIZE: usize = 64;
const INTERMEDIATE_SIZE: usize = 128;
const MIN_CAPACITY_GAIN_2BIT_TAIL: f64 = 1.40;
const MIN_CAPACITY_GAIN_3BIT_TAIL: f64 = 1.20;

fn build_power_law_histogram() -> LayerExpertActivationHistogram {
    let mut hist = LayerExpertActivationHistogram::new(LAYER_IDX, NUM_EXPERTS);
    for (rank, &hot_id) in HOT_EXPERT_IDS.iter().enumerate() {
        let count = HOT_ACTIVATION_BASE - (rank as u64) * 35;
        for _ in 0..count {
            hist.record_routed_expert(hot_id);
        }
    }
    for expert_id in 0..NUM_EXPERTS {
        if !HOT_EXPERT_IDS.contains(&expert_id) {
            let count = COLD_ACTIVATION_BASE + (expert_id as u64 % 5);
            for _ in 0..count {
                hist.record_routed_expert(expert_id);
            }
        }
    }
    hist
}

fn synthetic_expert_projections(
    expert_id: usize,
    hidden_size: usize,
    intermediate_size: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let gate_up_len = intermediate_size * hidden_size;
    let down_len = hidden_size * intermediate_size;
    let phase = f32::from(match u16::try_from(expert_id).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    }) * 0.17_f32;
    let gate: Vec<f32> = (0..gate_up_len)
        .map(|i| {
            (f32::from(match u16::try_from(i % 10_000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.031_f32
                + phase)
                .sin()
                * 1.25_f32
        })
        .collect();
    let up: Vec<f32> = (0..gate_up_len)
        .map(|i| {
            (f32::from(match u16::try_from(i % 10_000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.023_f32
                - phase)
                .cos()
                * 0.95_f32
        })
        .collect();
    let down: Vec<f32> = (0..down_len)
        .map(|i| {
            (f32::from(match u16::try_from(i % 10_000).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.019_f32
                + phase * 0.5_f32)
                .sin()
                * 0.80_f32
        })
        .collect();
    (gate, up, down)
}

#[test]
fn test_per_expert_bit_width_assignment_from_power_law_histogram() {
    let hist = build_power_law_histogram();
    let assigned_2bit_tail =
        hist.assign_stratified_bit_widths(DEFAULT_HOT_EXPERT_FRACTION, ExpertBitWidth::TwoBit);
    assert_eq!(assigned_2bit_tail.len(), NUM_EXPERTS);

    let hot_4bit_count = assigned_2bit_tail
        .iter()
        .filter(|&&bw| bw == ExpertBitWidth::FourBit)
        .count();
    let cold_2bit_count = assigned_2bit_tail
        .iter()
        .filter(|&&bw| bw == ExpertBitWidth::TwoBit)
        .count();
    assert_eq!(
        hot_4bit_count,
        HOT_EXPERT_IDS.len(),
        "Top 20% head experts must receive 4-bit quantization"
    );
    assert_eq!(
        cold_2bit_count,
        NUM_EXPERTS - HOT_EXPERT_IDS.len(),
        "Remaining 80% tail experts must receive 2-bit quantization"
    );

    for &hot_id in &HOT_EXPERT_IDS {
        assert_eq!(
            assigned_2bit_tail[hot_id],
            ExpertBitWidth::FourBit,
            "Hot head expert {hot_id} must be assigned FourBit"
        );
    }

    let assigned_3bit_tail =
        hist.assign_stratified_bit_widths(DEFAULT_HOT_EXPERT_FRACTION, ExpertBitWidth::ThreeBit);
    for (expert_id, &bw) in assigned_3bit_tail.iter().enumerate() {
        if HOT_EXPERT_IDS.contains(&expert_id) {
            assert_eq!(bw, ExpertBitWidth::FourBit);
        } else {
            assert_eq!(bw, ExpertBitWidth::ThreeBit);
        }
    }
}

#[test]
// NOLINT: Test tensor element counts fit in f64
#[expect(
    clippy::cast_precision_loss,
    reason = "Test tensor element counts fit in f64"
)]
fn test_mixed_bit_width_expert_bundle_round_trip_and_capacity_gain() {
    assert_eq!(HIDDEN_SIZE % GROUP_SIZE, 0);
    let (gate, up, down) = synthetic_expert_projections(0, HIDDEN_SIZE, INTERMEDIATE_SIZE);

    let bundle_2 = quantize_expert_bundle_mixed(
        (LAYER_IDX, 0),
        ExpertBitWidth::TwoBit,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
        &gate,
        &up,
        &down,
    )
    .expect("2-bit expert bundle quantization must succeed");
    let bundle_3 = quantize_expert_bundle_mixed(
        (LAYER_IDX, 0),
        ExpertBitWidth::ThreeBit,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
        &gate,
        &up,
        &down,
    )
    .expect("3-bit expert bundle quantization must succeed");
    let bundle_4 = quantize_expert_bundle_mixed(
        (LAYER_IDX, 0),
        ExpertBitWidth::FourBit,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
        &gate,
        &up,
        &down,
    )
    .expect("4-bit expert bundle quantization must succeed");

    assert_eq!(
        bundle_2.total_bundle_bytes(),
        expert_bundle_bytes_for_bit_width(HIDDEN_SIZE, INTERMEDIATE_SIZE, ExpertBitWidth::TwoBit)
    );
    assert_eq!(
        bundle_3.total_bundle_bytes(),
        expert_bundle_bytes_for_bit_width(HIDDEN_SIZE, INTERMEDIATE_SIZE, ExpertBitWidth::ThreeBit)
    );
    assert_eq!(
        bundle_4.total_bundle_bytes(),
        expert_bundle_bytes_for_bit_width(HIDDEN_SIZE, INTERMEDIATE_SIZE, ExpertBitWidth::FourBit)
    );
    assert!(bundle_2.total_bundle_bytes() < bundle_3.total_bundle_bytes());
    assert!(bundle_3.total_bundle_bytes() < bundle_4.total_bundle_bytes());

    let mse_for = |b: &flm_quant::MixedPrecisionExpertBundle| -> f64 {
        let (dg, du, dd) = dequant_expert_bundle_mixed(b);
        assert_eq!(dg.len(), gate.len());
        assert_eq!(du.len(), up.len());
        assert_eq!(dd.len(), down.len());
        let sq: f64 = gate
            .iter()
            .zip(&dg)
            .chain(up.iter().zip(&du))
            .chain(down.iter().zip(&dd))
            .map(|(&orig, &recon)| {
                let diff = f64::from(orig) - f64::from(recon);
                diff * diff
            })
            .sum();
        sq / ((gate.len() + up.len() + down.len()) as f64)
    };

    let mse_2 = mse_for(&bundle_2);
    let mse_3 = mse_for(&bundle_3);
    let mse_4 = mse_for(&bundle_4);
    assert!(
        mse_4 < mse_3 && mse_3 < mse_2,
        "Expected strict reconstruction accuracy ordering: mse_4 ({mse_4:.6}) < mse_3 ({mse_3:.6}) < mse_2 ({mse_2:.6})"
    );

    let hist = build_power_law_histogram();
    let expert_weights: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..NUM_EXPERTS)
        .map(|expert_id| synthetic_expert_projections(expert_id, HIDDEN_SIZE, INTERMEDIATE_SIZE))
        .collect();

    let summary_2bit = evaluate_frequency_stratified_layer_quant(
        &hist,
        DEFAULT_HOT_EXPERT_FRACTION,
        ExpertBitWidth::TwoBit,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
        &expert_weights,
    )
    .expect("Frequency-stratified 4/2-bit evaluation must succeed");

    let summary_3bit = evaluate_frequency_stratified_layer_quant(
        &hist,
        DEFAULT_HOT_EXPERT_FRACTION,
        ExpertBitWidth::ThreeBit,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
        &expert_weights,
    )
    .expect("Frequency-stratified 4/3-bit evaluation must succeed");

    assert!(
        summary_2bit.slot_capacity_gain_ratio >= MIN_CAPACITY_GAIN_2BIT_TAIL,
        "Expected >= 1.40x resident slot capacity gain with 2-bit tail, got {:.3}x",
        summary_2bit.slot_capacity_gain_ratio
    );
    assert!(
        summary_3bit.slot_capacity_gain_ratio >= MIN_CAPACITY_GAIN_3BIT_TAIL,
        "Expected >= 1.20x resident slot capacity gain with 3-bit tail, got {:.3}x",
        summary_3bit.slot_capacity_gain_ratio
    );
    assert!(
        summary_2bit.weighted_mse_stratified < summary_2bit.weighted_mse_uniform_cold * 0.25,
        "Protecting top 20% hot experts at 4-bit must cut token-weighted MSE by >4x vs uniform 2-bit ({:.6} vs {:.6})",
        summary_2bit.weighted_mse_stratified,
        summary_2bit.weighted_mse_uniform_cold
    );
}
