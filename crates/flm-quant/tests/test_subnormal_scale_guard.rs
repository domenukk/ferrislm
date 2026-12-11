// verification-level: V2
//! Acceptance tests for Track L82.A: `f16` Subnormal Scale Guard in the Quantizer,
//! with Per-Tensor `bf16` Escalation (`docs/design/training_and_quant.md` §8.1).
#![cfg(test)]

use std::collections::BTreeMap;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{
    DType, DeviceProfile, Shape,
    policy::{
        ComputeProfile, DeviceLimits, MemoryArchitecture, MemoryPressure, MemoryProfile,
        StorageProfile, ThermalProfile,
    },
};
use flm_quant::{
    Estimator, GROUP_SIZE, META_TENSOR_SCALE_DTYPE_PREFIX, QuantizeJobRequest,
    SCALE_DTYPE_STR_BF16, SCALE_DTYPE_STR_F16, is_f16_subnormal, quantize_affine4,
    quantize_checkpoint,
};
use flm_safetensors::{AtomicFileSafeTensorsWriter, DeclaredTensor, SafeTensors};

/// Number of output rows for test fixtures.
const TEST_ROWS: usize = 2;
/// Number of input columns for test fixtures (one group per row).
const TEST_COLS: usize = GROUP_SIZE;
/// Total elements in test fixtures.
const TEST_NUMEL: usize = TEST_ROWS * TEST_COLS;
/// Deterministic RNG seed for `fast_rands`.
const ADVERSARIAL_SEED: u64 = 0x82A0_CAFE_F00D_1337;

/// Maximum absolute weight magnitude for the tiny-magnitude adversarial fixture.
/// Weights in `[-TINY_WEIGHT_BOUND, TINY_WEIGHT_BOUND]` produce group scales
/// $s \approx 8 \times 10^{-4} / 15 \approx 5.33 \times 10^{-5} < 2^{-14} \approx 6.10 \times 10^{-5}$,
/// which are subnormal in IEEE-754 `f16`.
const TINY_WEIGHT_BOUND: f32 = 4.0e-4_f32;

/// Maximum absolute weight magnitude for the normal-magnitude fixture.
const NORMAL_WEIGHT_BOUND: f32 = 1.0_f32;

/// Maximum allowed reconstruction error for round-trip dequantization under `bf16` escalation.
/// For tiny weights with group range $8 \times 10^{-4}$, step size is $s \approx 5.33 \times 10^{-5}$.
/// Maximum round-trip error is $0.5 \times s + \text{precision\_loss} \approx 3.5 \times 10^{-5}$.
const TINY_ROUNDTRIP_MAX_TOLERANCE: f32 = 3.5e-5_f32;

/// Minimum error threshold expected under simulated Flush-To-Zero (FTZ) collapse.
/// When subnormal scales collapse to zero, elements near `+TINY_WEIGHT_BOUND` have
/// error $|x - \text{bias}| \approx 2 \times \text{TINY\_WEIGHT\_BOUND} = 8.0 \times 10^{-4}$.
const FTZ_COLLAPSE_MIN_ERROR: f32 = 7.0e-4_f32;

/// Memory budget for synthetic device profile.
const TEST_MEM_BUDGET: u64 = 16 * 1024 * 1024 * 1024;
/// Scratch disk space for quantization tests.
const TEST_SCRATCH_DISK_BYTES: u64 = 1024 * 1024 * 1024;

fn test_device_profile() -> DeviceProfile {
    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: TEST_MEM_BUDGET,
            available_budget_bytes: TEST_MEM_BUDGET,
            device_local_budget_bytes: 0,
            pressure: MemoryPressure::Normal,
            architecture: MemoryArchitecture::Unified,
            reclaimable_breakdown: None,
        },
        storage: StorageProfile::default(),
        compute: ComputeProfile::default(),
        limits: DeviceLimits::default(),
        thermal: ThermalProfile::default(),
    }
}

fn sample_signed_f32(rng: &mut RomuDuoJrRand, amplitude: f32) -> f32 {
    let raw = match u16::try_from(rng.next() & 0xFFFF).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let unit = (f32::from(raw) / 32767.5_f32) - 1.0_f32;
    unit * amplitude
}

/// Build an adversarial fixture of deliberately tiny-magnitude weights (`[-TINY_WEIGHT_BOUND, TINY_WEIGHT_BOUND]`)
/// using `fast_rands::RomuDuoJrRand` anchored at the group extremes so every group spans `[-TINY_WEIGHT_BOUND, +TINY_WEIGHT_BOUND]`.
fn build_tiny_magnitude_fixture() -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(ADVERSARIAL_SEED);
    let mut weights = Vec::with_capacity(TEST_NUMEL);
    for _r in 0..TEST_ROWS {
        weights.push(-TINY_WEIGHT_BOUND);
        weights.push(TINY_WEIGHT_BOUND);
        for _c in 2..TEST_COLS {
            weights.push(sample_signed_f32(&mut rng, TINY_WEIGHT_BOUND));
        }
    }
    weights
}

/// Build a fixture of standard normal-magnitude weights (`[-NORMAL_WEIGHT_BOUND, NORMAL_WEIGHT_BOUND]`)
/// using `fast_rands::RomuDuoJrRand`.
fn build_normal_magnitude_fixture() -> Vec<f32> {
    let mut rng = RomuDuoJrRand::with_seed(ADVERSARIAL_SEED ^ 0x5555_AAAA);
    let mut weights = Vec::with_capacity(TEST_NUMEL);
    for _r in 0..TEST_ROWS {
        weights.push(-NORMAL_WEIGHT_BOUND);
        weights.push(NORMAL_WEIGHT_BOUND);
        for _c in 2..TEST_COLS {
            weights.push(sample_signed_f32(&mut rng, NORMAL_WEIGHT_BOUND));
        }
    }
    weights
}

#[test]
fn test_subnormal_scale_detection_and_bf16_escalation() {
    let tiny_weights = build_tiny_magnitude_fixture();
    let q_tiny = quantize_affine4(
        &tiny_weights,
        TEST_ROWS,
        TEST_COLS,
        GROUP_SIZE,
        Estimator::RoundToNearest,
    )
    .expect("quantize_affine4 on tiny weights");

    // 1. Verify subnormal scale detection on the tiny-magnitude fixture
    assert!(
        q_tiny.scales.iter().copied().any(is_f16_subnormal),
        "At least one group scale must be subnormal in f16 for tiny-magnitude weights"
    );
    assert_eq!(
        q_tiny.scale_dtype,
        DType::BF16,
        "Tiny-magnitude tensor must escalate scale_dtype to BF16"
    );

    // 2. Verify clean round-trip recovery under bf16 escalation
    let recovered_bf16 = q_tiny
        .dequant_f16()
        .expect("dequant_f16 should dispatch to dequant_row_bf16 under BF16 escalation");
    for (idx, (&orig, &rec)) in tiny_weights.iter().zip(recovered_bf16.iter()).enumerate() {
        let err = (orig - rec).abs();
        assert!(
            err <= TINY_ROUNDTRIP_MAX_TOLERANCE,
            "idx {idx}: round-trip error {err} exceeds tolerance {TINY_ROUNDTRIP_MAX_TOLERANCE} (orig={orig}, rec={rec})"
        );
    }

    // 3. Verify normal-magnitude tensor still emits f16
    let normal_weights = build_normal_magnitude_fixture();
    let q_normal = quantize_affine4(
        &normal_weights,
        TEST_ROWS,
        TEST_COLS,
        GROUP_SIZE,
        Estimator::RoundToNearest,
    )
    .expect("quantize_affine4 on normal weights");

    assert!(
        !q_normal.scales.iter().copied().any(is_f16_subnormal),
        "Normal-magnitude tensor must have no subnormal f16 scales"
    );
    assert_eq!(
        q_normal.scale_dtype,
        DType::F16,
        "Normal-magnitude tensor must retain scale_dtype = F16"
    );
}

#[test]
fn test_flush_to_zero_simulation_causes_collapse_vs_clean_bf16_recovery() {
    let tiny_weights = build_tiny_magnitude_fixture();
    let q_tiny = quantize_affine4(
        &tiny_weights,
        TEST_ROWS,
        TEST_COLS,
        GROUP_SIZE,
        Estimator::RoundToNearest,
    )
    .expect("quantize_affine4 on tiny weights");

    // Simulate device flush-to-zero (FTZ) on the subnormal f16 path:
    let ftz_out = q_tiny
        .dequant_unescalated_f16_ftz()
        .expect("dequant_unescalated_f16_ftz on tiny weights");

    // Observe distortion/collapse under FTZ:
    // With scale=0, all elements collapse to bias, producing large errors for non-bias elements.
    let max_ftz_err = tiny_weights
        .iter()
        .zip(ftz_out.iter())
        .map(|(&orig, &rec)| (orig - rec).abs())
        .fold(0.0_f32, f32::max);

    assert!(
        max_ftz_err >= FTZ_COLLAPSE_MIN_ERROR,
        "FTZ simulation must cause severe reconstruction error (>= {FTZ_COLLAPSE_MIN_ERROR}), got {max_ftz_err}"
    );

    // In contrast, dequantization under bf16 escalation avoids subnormals and recovers cleanly
    let recovered_bf16 = q_tiny
        .dequant_f16()
        .expect("dequant_f16 under BF16 escalation");
    let max_bf16_err = tiny_weights
        .iter()
        .zip(recovered_bf16.iter())
        .map(|(&orig, &rec)| (orig - rec).abs())
        .fold(0.0_f32, f32::max);

    assert!(
        max_bf16_err <= TINY_ROUNDTRIP_MAX_TOLERANCE,
        "BF16 escalation must recover cleanly without FTZ collapse, got error {max_bf16_err}"
    );
}

#[test]
fn test_pipeline_records_metadata_and_declares_resolved_scale_dtype() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let src_path = temp_dir.path().join("source_model.safetensors");
    let dst_path = temp_dir.path().join("quantized_model.safetensors");

    let tiny_weights = build_tiny_magnitude_fixture();
    let normal_weights = build_normal_magnitude_fixture();

    let tiny_name = "model.layers.0.mlp.down_proj.weight".to_owned();
    let normal_name = "model.layers.0.mlp.gate_proj.weight".to_owned();

    let declared = vec![
        DeclaredTensor::new(
            tiny_name.clone(),
            DType::F32,
            Shape::from([TEST_ROWS, TEST_COLS]),
        )
        .expect("declare tiny"),
        DeclaredTensor::new(
            normal_name.clone(),
            DType::F32,
            Shape::from([TEST_ROWS, TEST_COLS]),
        )
        .expect("declare normal"),
    ];

    let mut writer = AtomicFileSafeTensorsWriter::create(&src_path, declared, BTreeMap::new())
        .expect("create source safetensors");
    writer
        .write_tensor(&tiny_name, bytemuck::cast_slice(&tiny_weights))
        .expect("write tiny tensor");
    writer
        .write_tensor(&normal_name, bytemuck::cast_slice(&normal_weights))
        .expect("write normal tensor");
    writer.finish().expect("finish writer");

    let req = QuantizeJobRequest {
        src_path,
        dst_path: dst_path.clone(),
        policy: flm_quant::QuantizationPolicyTable::default(),
        tie_word_embeddings: false,
        row_block_rows: 64,
        plan_only: false,
        command_line: "flm quantize --scheme affine4".to_owned(),
        device_profile: test_device_profile(),
        available_scratch_disk_bytes: TEST_SCRATCH_DISK_BYTES,
    };

    let receipt = quantize_checkpoint(&req).expect("quantize_checkpoint");
    assert_eq!(receipt.verified_tensor_count, 6); // 2 * (weight + scales + biases)

    // Verify metadata and declared dtypes
    let dst_st = SafeTensors::open(&dst_path).expect("open quantized safetensors");

    let tiny_scale_meta_key = format!("{META_TENSOR_SCALE_DTYPE_PREFIX}{tiny_name}");
    let normal_scale_meta_key = format!("{META_TENSOR_SCALE_DTYPE_PREFIX}{normal_name}");

    assert_eq!(
        dst_st
            .header()
            .metadata
            .get(&tiny_scale_meta_key)
            .map(String::as_str),
        Some(SCALE_DTYPE_STR_BF16),
        "Tiny-magnitude tensor must have scale dtype metadata = bf16"
    );
    assert_eq!(
        dst_st
            .header()
            .metadata
            .get(&normal_scale_meta_key)
            .map(String::as_str),
        Some(SCALE_DTYPE_STR_F16),
        "Normal-magnitude tensor must have scale dtype metadata = f16"
    );

    // Verify declared dtypes in header
    let tiny_scales_desc = dst_st
        .header()
        .tensors
        .get("model.layers.0.mlp.down_proj.scales")
        .expect("tiny scales tensor exists");
    assert_eq!(
        tiny_scales_desc.dtype,
        DType::BF16,
        "Tiny scales tensor must be declared as BF16"
    );

    let tiny_biases_desc = dst_st
        .header()
        .tensors
        .get("model.layers.0.mlp.down_proj.biases")
        .expect("tiny biases tensor exists");
    assert_eq!(
        tiny_biases_desc.dtype,
        DType::BF16,
        "Tiny biases tensor must be declared as BF16"
    );

    let normal_scales_desc = dst_st
        .header()
        .tensors
        .get("model.layers.0.mlp.gate_proj.scales")
        .expect("normal scales tensor exists");
    assert_eq!(
        normal_scales_desc.dtype,
        DType::F16,
        "Normal scales tensor must be declared as F16"
    );

    let normal_biases_desc = dst_st
        .header()
        .tensors
        .get("model.layers.0.mlp.gate_proj.biases")
        .expect("normal biases tensor exists");
    assert_eq!(
        normal_biases_desc.dtype,
        DType::F16,
        "Normal biases tensor must be declared as F16"
    );
}

#[test]
fn test_flush_f16_subnormal_to_zero_unit() {
    use flm_quant::flush_f16_subnormal_to_zero;

    // Zero is preserved
    assert_eq!(flush_f16_subnormal_to_zero(0x0000), 0x0000);
    assert_eq!(flush_f16_subnormal_to_zero(0x8000), 0x8000);

    // Subnormal (exponent 0, non-zero mantissa) is flushed to signed zero
    assert_eq!(flush_f16_subnormal_to_zero(0x0001), 0x0000);
    assert_eq!(flush_f16_subnormal_to_zero(0x03FF), 0x0000);
    assert_eq!(flush_f16_subnormal_to_zero(0x8001), 0x8000);
    assert_eq!(flush_f16_subnormal_to_zero(0x83FF), 0x8000);

    // Normal values (exponent != 0) are untouched
    assert_eq!(flush_f16_subnormal_to_zero(0x0400), 0x0400); // 2^-14
    assert_eq!(flush_f16_subnormal_to_zero(0x3C00), 0x3C00); // 1.0
    assert_eq!(flush_f16_subnormal_to_zero(0xBC00), 0xBC00); // -1.0
}
