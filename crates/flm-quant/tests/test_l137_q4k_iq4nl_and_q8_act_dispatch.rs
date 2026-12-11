// verification-level: V5
#![forbid(unsafe_code)]
//! Verification suite for `L137.B.1`: `Q4_K` & `IQ4_NL` weight schemes and CPU `Q8_1` activation
//! quantization dispatch (`docs/design/llama_cpp_parity.md` §3.2, §3.6, §8.5).
#![cfg(test)]

use flm_common::{
    policy::{DeviceProfile, WeightScaleLayout, WeightScheme as CoreWeightScheme},
    resource_plan::DEFAULT_QUANTIZE_ROW_BLOCK,
};
use flm_quant::{
    BlockIQ4_NL, BlockQ4_K, BlockQ8_1, BlockQ8_K, CpuQuantWeights, Estimator, GROUP_SIZE,
    LoadedMatrix, PolicyRule, PolicyWeightScheme, Q8_ACT_MIN_K, QuantizationPolicyTable,
    QuantizeJobRequest, QuantizedMatrix, QuantizedShape, TinyCheckpointModel, cpu_has_int8_dot_isa,
    decode_iq4_nl_blocks_from_bytes, decode_q4_k_blocks_from_bytes, dequantize_row_iq4_nl,
    dequantize_row_q4_k, encode_iq4_nl_blocks_to_bytes, encode_q4_k_blocks_to_bytes,
    q8_act_dot_invocations, qgemm, qgemm_q8_1, qgemm_q8_1_parallel, qmm, qmv, qmv_cpu,
    quantize_affine4, quantize_checkpoint, quantize_row_iq4_nl, quantize_row_q4_k,
    quantize_row_q8_1, quantize_row_q8_k, reset_matmul_telemetry, reset_q8_act_telemetry,
    set_force_scalar_float_matmul, should_dispatch_q8_act, vec_dot_iq4_nl_q8_1, vec_dot_q4_k_q8_k,
};

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[test]
fn test_cpu_decode_uses_integer_dot() {
    reset_matmul_telemetry();
    assert!(
        cpu_has_int8_dot_isa(),
        "CPU int8 dot ISA must be active by default"
    );

    let out_features = 128usize;
    let in_features = Q8_ACT_MIN_K; // 256
    let shape = QuantizedShape::new(out_features, in_features, GROUP_SIZE);
    assert!(should_dispatch_q8_act(shape));
    assert!(!should_dispatch_q8_act(QuantizedShape::new(
        out_features,
        64,
        GROUP_SIZE
    )));

    let weights_f32: Vec<f32> = (0..out_features * in_features)
        .map(|i| {
            let phase = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.0713;
            (phase.sin() * 0.85) - (phase.cos() * 0.45)
        })
        .collect();
    let q = quantize_affine4(
        &weights_f32,
        out_features,
        in_features,
        GROUP_SIZE,
        Estimator::RoundToNearest,
    )
    .expect("quantize_affine4");
    let mat = QuantizedMatrix {
        w_q: &q.w_q,
        scales: &q.scales,
        biases: &q.biases,
        shape,
    };

    let num_tokens = 4usize;
    let x_batch: Vec<f32> = (0..num_tokens * in_features)
        .map(|i| {
            (f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.053)
                .cos()
                * 0.9
                - 0.1
        })
        .collect();

    reset_q8_act_telemetry();
    assert_eq!(q8_act_dot_invocations(), 0);

    let mut y_qmv = vec![0.0_f32; out_features];
    qmv(&x_batch[..in_features], &mat, &mut y_qmv).expect("qmv with Q8_1 dispatch");
    let after_qmv = q8_act_dot_invocations();
    assert!(
        after_qmv > 0,
        "qmv with K={in_features} must dispatch through Q8_1 integer dot product"
    );

    let mut y_qgemm = vec![0.0_f32; num_tokens * out_features];
    qgemm(&x_batch, &mat, num_tokens, &mut y_qgemm).expect("qgemm with Q8_1 dispatch");
    assert!(q8_act_dot_invocations() > after_qmv);

    let mut y_batched_qmm = vec![0.0_f32; num_tokens * out_features];
    qmm(&x_batch, &mat, num_tokens, &mut y_batched_qmm).expect("qmm with Q8_1 dispatch");
    assert_eq!(y_qgemm, y_batched_qmm);

    let mut y_q8_single = vec![0.0_f32; num_tokens * out_features];
    qgemm_q8_1(&mat, &x_batch, num_tokens, &mut y_q8_single).expect("qgemm_q8_1");
    let mut staged = vec![0.0_f32; num_tokens * (out_features + 16)];
    let mut y_q8_par = vec![0.0_f32; num_tokens * out_features];
    qgemm_q8_1_parallel(&mat, &x_batch, num_tokens, 2, &mut staged, &mut y_q8_par)
        .expect("qgemm_q8_1_parallel");
    for (a, b) in y_q8_single.iter().zip(&y_q8_par) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "single-thread and parallel Q8_1 GEMM must be bit-identical"
        );
    }
    for (a, b) in y_qmv.iter().zip(&y_qgemm[..out_features]) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "qmv and qgemm token 0 must be bit-identical"
        );
    }

    // Compare against scalar float reference path.
    set_force_scalar_float_matmul(true);
    let mut y_float_ref = vec![0.0_f32; out_features];
    qmv(&x_batch[..in_features], &mat, &mut y_float_ref).expect("qmv scalar float reference");
    set_force_scalar_float_matmul(false);

    let cos = cosine_similarity(&y_qmv, &y_float_ref);
    assert!(
        cos >= 0.9999,
        "Q8_1 integer SIMD dot cosine similarity ({cos}) < 0.9999 vs float reference"
    );
}

#[test]
fn test_q4_k_and_iq4_nl_weight_schemes_and_qmv_cpu_parity() {
    assert_eq!(CoreWeightScheme::Q4K.block_elems(), 256);
    assert_eq!(CoreWeightScheme::Q4K.bytes_per_block(), 144);
    assert_eq!(
        CoreWeightScheme::Q4K.scale_layout(),
        WeightScaleLayout::HierarchicalSuperBlock256
    );
    assert_eq!(CoreWeightScheme::Q4K.required_kernel_id(), "qmv_q4_k");

    assert_eq!(CoreWeightScheme::Iq4Nl.block_elems(), 32);
    assert_eq!(CoreWeightScheme::Iq4Nl.bytes_per_block(), 18);
    assert_eq!(
        CoreWeightScheme::Iq4Nl.scale_layout(),
        WeightScaleLayout::CodebookScaleF16
    );
    assert_eq!(CoreWeightScheme::Iq4Nl.required_kernel_id(), "qmv_iq4_nl");

    assert_eq!(PolicyWeightScheme::Q4K.block_elems(), 256);
    assert_eq!(PolicyWeightScheme::Q4K.bytes_per_block(), 144);
    assert_eq!(
        PolicyWeightScheme::Q4K.scale_layout(),
        WeightScaleLayout::HierarchicalSuperBlock256
    );
    assert_eq!(PolicyWeightScheme::Iq4Nl.block_elems(), 32);
    assert_eq!(PolicyWeightScheme::Iq4Nl.bytes_per_block(), 18);
    assert_eq!(
        PolicyWeightScheme::Iq4Nl.scale_layout(),
        WeightScaleLayout::CodebookScaleF16
    );

    let rule_q4k = PolicyRule::q4_k(
        "*.q_proj*",
        flm_quant::TensorClass::AttentionOrMlpProjection,
        Estimator::RoundToNearest,
    );
    assert_eq!(rule_q4k.scheme, PolicyWeightScheme::Q4K);
    assert_eq!(rule_q4k.group_size, 256);
    let rule_iq4 = PolicyRule::iq4_nl(
        "*.k_proj*",
        flm_quant::TensorClass::AttentionOrMlpProjection,
        Estimator::RoundToNearest,
    );
    assert_eq!(rule_iq4.scheme, PolicyWeightScheme::Iq4Nl);
    assert_eq!(rule_iq4.group_size, 32);

    let out_f = 4usize;
    let in_f = 512usize;
    let w_f32: Vec<f32> = (0..out_f * in_f)
        .map(|i| {
            let fi = f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            });
            (fi * 0.113).sin() * 1.4 - (fi * 0.047).cos() * 0.6
        })
        .collect();
    let x_f32: Vec<f32> = (0..in_f)
        .map(|i| {
            (f32::from(match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.089)
                .cos()
                * 0.75
                + 0.05
        })
        .collect();

    let mut q4k_blocks = vec![BlockQ4_K::default(); out_f * in_f.div_euclid(256)];
    quantize_row_q4_k(&w_f32, &mut q4k_blocks);
    let q4k_bytes = encode_q4_k_blocks_to_bytes(&q4k_blocks);
    let q4k_decoded = decode_q4_k_blocks_from_bytes(&q4k_bytes).expect("decode_q4_k_blocks");
    assert_eq!(q4k_blocks, q4k_decoded);

    let mut iq4_blocks = vec![BlockIQ4_NL::default(); out_f * in_f.div_euclid(32)];
    quantize_row_iq4_nl(&w_f32, &mut iq4_blocks);
    let iq4_bytes = encode_iq4_nl_blocks_to_bytes(&iq4_blocks);
    let iq4_decoded = decode_iq4_nl_blocks_from_bytes(&iq4_bytes).expect("decode_iq4_nl_blocks");
    assert_eq!(iq4_blocks, iq4_decoded);

    reset_q8_act_telemetry();
    let mut y_q4k = vec![0.0_f32; out_f];
    qmv_cpu(
        &CpuQuantWeights::Q4K {
            blocks: &q4k_decoded,
            out_features: out_f,
            in_features: in_f,
        },
        &x_f32,
        &mut y_q4k,
    )
    .expect("qmv_cpu Q4K");

    let mut y_iq4 = vec![0.0_f32; out_f];
    qmv_cpu(
        &CpuQuantWeights::Iq4Nl {
            blocks: &iq4_decoded,
            out_features: out_f,
            in_features: in_f,
        },
        &x_f32,
        &mut y_iq4,
    )
    .expect("qmv_cpu Iq4Nl");

    let mut x_q8k = vec![BlockQ8_K::default(); in_f.div_euclid(256)];
    quantize_row_q8_k(&x_f32, &mut x_q8k);
    let row0_q4k = vec_dot_q4_k_q8_k(&q4k_decoded[..in_f.div_euclid(256)], &x_q8k);
    assert_eq!(y_q4k[0].to_bits(), row0_q4k.to_bits());

    let mut x_q8_1 = vec![BlockQ8_1::default(); in_f.div_euclid(32)];
    quantize_row_q8_1(&x_f32, &mut x_q8_1);
    let row0_iq4 = vec_dot_iq4_nl_q8_1(&iq4_decoded[..in_f.div_euclid(32)], &x_q8_1);
    assert_eq!(y_iq4[0].to_bits(), row0_iq4.to_bits());

    let mut deq_q4k = vec![0.0_f32; out_f * in_f];
    dequantize_row_q4_k(&q4k_decoded, &mut deq_q4k);
    let mut deq_iq4 = vec![0.0_f32; out_f * in_f];
    dequantize_row_iq4_nl(&iq4_decoded, &mut deq_iq4);
    assert!(cosine_similarity(&w_f32, &deq_q4k) > 0.99);
    assert!(cosine_similarity(&w_f32, &deq_iq4) > 0.99);
}

#[test]
fn test_flm_quantize_pipeline_q4_k_and_iq4_nl_checkpoint_roundtrip() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let src_path = tmp.path().join("src_bf16.safetensors");
    TinyCheckpointModel::write_tiny_bf16_fixture(&src_path, 32, 256, 512, 42)
        .expect("write_tiny_bf16_fixture");
    let ref_model = TinyCheckpointModel::load_from_safetensors(&src_path).expect("load ref_model");
    let mut ref_logits = vec![0.0_f32; ref_model.vocab_size];
    ref_model
        .forward_token_logits(3, &mut ref_logits)
        .expect("ref forward");

    for (scheme, filename) in [
        (PolicyWeightScheme::Q4K, "quant_q4k.safetensors"),
        (PolicyWeightScheme::Iq4Nl, "quant_iq4nl.safetensors"),
    ] {
        let dst_path = tmp.path().join(filename);
        let policy = QuantizationPolicyTable::default_v1(
            scheme,
            scheme.block_elems(),
            Estimator::RoundToNearest,
        );
        let mut device_profile = DeviceProfile::default();
        device_profile.memory.total_ram_bytes = 4 * 1024 * 1024 * 1024;
        device_profile.memory.available_budget_bytes = 4 * 1024 * 1024 * 1024;
        device_profile.memory.device_local_budget_bytes = 4 * 1024 * 1024 * 1024;
        let req = QuantizeJobRequest {
            src_path: src_path.clone(),
            dst_path: dst_path.clone(),
            policy,
            tie_word_embeddings: false,
            row_block_rows: DEFAULT_QUANTIZE_ROW_BLOCK,
            plan_only: false,
            command_line: format!("flm quantize --scheme {scheme:?}"),
            device_profile,
            available_scratch_disk_bytes: 64 * 1024 * 1024,
        };
        let receipt = quantize_checkpoint(&req).expect("quantize_checkpoint");
        assert!(receipt.verified_4096_aligned);
        assert_eq!(receipt.plan_outcome.tensor_payload_bytes_read, 0);

        let q_model =
            TinyCheckpointModel::load_from_safetensors(&dst_path).expect("load quantized model");
        match (&scheme, &q_model.attn_proj) {
            (PolicyWeightScheme::Q4K, LoadedMatrix::Q4K { .. })
            | (PolicyWeightScheme::Iq4Nl, LoadedMatrix::Iq4Nl { .. }) => {}
            other => panic!("unexpected LoadedMatrix variant: {other:?}"),
        }
        let deq = q_model
            .attn_proj
            .dequantize_to_f32_vec()
            .expect("dequantize attn_proj");
        assert_eq!(deq.len(), 256 * 256);

        let mut q_logits = vec![0.0_f32; q_model.vocab_size];
        q_model
            .forward_token_logits(3, &mut q_logits)
            .expect("quantized forward");
        let cos = cosine_similarity(&ref_logits, &q_logits);
        assert!(
            cos > 0.98,
            "{scheme:?} checkpoint logits cosine similarity ({cos}) <= 0.98"
        );
    }
}
