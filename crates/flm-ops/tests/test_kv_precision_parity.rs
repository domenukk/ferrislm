// verification-level: V5
//! CPU vs GPU parity and `KvPrecision::F32` reference comparison tests for `KvPrecision::Bf16`
//! and `KvPrecision::Fp8E4m3` cache variants of `mla_decode_absorbed` and `attention_gqa` (`L74.B.5`).
#![cfg(test)]

use std::sync::Arc;

use flm_common::{KvPrecision, Shape};
use flm_ops::{
    GpuTensor, KernelRegistry,
    kernels::{
        attention_gqa::GqaParams,
        kv_precision::{
            MlaKvGeom, gqa_decode_kv_cpu, gqa_decode_kv_gpu, mla_decode_absorbed_kv_cpu,
            mla_decode_absorbed_kv_gpu, pack_kv_bf16_words, pack_kv_fp8_e4m3_words,
        },
    },
};
use gpu_compute::{device::ComputeDevice, vulkan::Context};

const TINY_NUM_Q_HEADS: usize = 4;
const TINY_NUM_KV_HEADS: usize = 2;
const TINY_HEAD_DIM: usize = 16;
const TINY_KV_LORA_RANK: usize = 16;
const TINY_QK_NOPE_DIM: usize = 8;
const TINY_QK_ROPE_DIM: usize = 8;
const TINY_V_HEAD_DIM: usize = 8;
const TINY_SEQ_LEN: usize = 12;

const GPU_VS_CPU_ATOL: f32 = 1e-5;
const BF16_VS_F32_ATOL: f32 = 1.5e-2;
const FP8_E4M3_VS_F32_ATOL: f32 = 8.5e-2;

fn synthetic_vec(len: usize, seed_offset: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let phase = f32::from(match u16::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        }) * 0.173
            + seed_offset;
        out.push(phase.sin() * 0.65 + (phase * 0.43).cos() * 0.35);
    }
    out
}

#[test]
fn test_kv_precision_default_remains_f32() {
    assert_eq!(KvPrecision::default(), KvPrecision::F32);
}

#[test]
fn test_mla_decode_absorbed_bf16_and_fp8_e4m3_parity() {
    let _guard = flm_testkit::gpu::serial_guard();
    let geom = MlaKvGeom {
        num_heads: TINY_NUM_Q_HEADS,
        kv_lora_rank: TINY_KV_LORA_RANK,
        qk_nope_dim: TINY_QK_NOPE_DIM,
        qk_rope_dim: TINY_QK_ROPE_DIM,
        v_head_dim: TINY_V_HEAD_DIM,
    };

    let q_len = geom.num_heads * geom.qk_head_dim();
    let kv_cache_len = TINY_SEQ_LEN * geom.latent_cache_dim();
    let kv_b_proj_len = geom.num_heads * (geom.qk_nope_dim + geom.v_head_dim) * geom.kv_lora_rank;
    let out_len = geom.num_heads * geom.v_head_dim;

    let q = synthetic_vec(q_len, 0.1);
    let kv_cache = synthetic_vec(kv_cache_len, 0.4);
    let kv_b_proj = synthetic_vec(kv_b_proj_len, 0.7);

    let mut f32_ref = vec![0.0f32; out_len];
    mla_decode_absorbed_kv_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        TINY_SEQ_LEN,
        geom,
        KvPrecision::F32,
        &mut f32_ref,
    );

    let mut bf16_cpu = vec![0.0f32; out_len];
    mla_decode_absorbed_kv_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        TINY_SEQ_LEN,
        geom,
        KvPrecision::Bf16,
        &mut bf16_cpu,
    );

    let mut fp8_cpu = vec![0.0f32; out_len];
    mla_decode_absorbed_kv_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        TINY_SEQ_LEN,
        geom,
        KvPrecision::Fp8E4m3,
        &mut fp8_cpu,
    );

    for (idx, (&ref_v, &bf16_v)) in f32_ref.iter().zip(bf16_cpu.iter()).enumerate() {
        let diff = (ref_v - bf16_v).abs();
        assert!(
            diff <= BF16_VS_F32_ATOL,
            "MLA Bf16 vs F32 mismatch at {idx}: f32={ref_v}, bf16={bf16_v}, diff={diff}"
        );
    }

    for (idx, (&ref_v, &fp8_v)) in f32_ref.iter().zip(fp8_cpu.iter()).enumerate() {
        let diff = (ref_v - fp8_v).abs();
        assert!(
            diff <= FP8_E4M3_VS_F32_ATOL,
            "MLA Fp8E4m3 vs F32 mismatch at {idx}: f32={ref_v}, fp8={fp8_v}, diff={diff}"
        );
    }

    let Ok(vk_ctx) = Context::new() else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let registry = KernelRegistry::new(Arc::clone(&dev)).expect("KernelRegistry::new must succeed");

    let d_q = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([q.len()]), &q).expect("upload q");
    let d_kv_b_proj =
        GpuTensor::from_f32(Arc::clone(&dev), Shape::from([kv_b_proj.len()]), &kv_b_proj)
            .expect("upload kv_b_proj");
    let d_out =
        GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_len])).expect("alloc d_out");

    let bf16_words = pack_kv_bf16_words(&kv_cache);
    let d_bf16_cache = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::from([bf16_words.len()]),
        &bf16_words,
    )
    .expect("upload bf16_words");

    mla_decode_absorbed_kv_gpu(
        registry.mla_decode_absorbed_bf16.as_ref(),
        &d_q,
        &d_bf16_cache,
        &d_kv_b_proj,
        &d_out,
        (TINY_SEQ_LEN, geom, 1.0),
    )
    .expect("mla_decode_absorbed_kv_gpu Bf16 must succeed");
    let bf16_device_output = d_out.read_f32().expect("readback d_out bf16");

    for (idx, (&cpu_v, &gpu_v)) in bf16_cpu.iter().zip(bf16_device_output.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= GPU_VS_CPU_ATOL,
            "MLA Bf16 GPU vs CPU mismatch at {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }

    let (fp8_words, kv_scale) = pack_kv_fp8_e4m3_words(&kv_cache);
    let d_fp8_cache =
        GpuTensor::from_u32(Arc::clone(&dev), Shape::from([fp8_words.len()]), &fp8_words)
            .expect("upload fp8_words");

    mla_decode_absorbed_kv_gpu(
        registry.mla_decode_absorbed_fp8_e4m3.as_ref(),
        &d_q,
        &d_fp8_cache,
        &d_kv_b_proj,
        &d_out,
        (TINY_SEQ_LEN, geom, kv_scale),
    )
    .expect("mla_decode_absorbed_kv_gpu Fp8E4m3 must succeed");
    let fp8_device_output = d_out.read_f32().expect("readback d_out fp8");

    for (idx, (&cpu_v, &gpu_v)) in fp8_cpu.iter().zip(fp8_device_output.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= GPU_VS_CPU_ATOL,
            "MLA Fp8E4m3 GPU vs CPU mismatch at {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }
}

#[test]
fn test_attention_gqa_bf16_and_fp8_e4m3_parity() {
    let _guard = flm_testkit::gpu::serial_guard();
    let scale = 1.0
        / f32::from(match u16::try_from(TINY_HEAD_DIM).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        })
        .sqrt();
    let params = GqaParams {
        seq_len: u32::try_from(TINY_SEQ_LEN).expect("seq_len fits in u32"),
        num_heads: u32::try_from(TINY_NUM_Q_HEADS).expect("num_heads fits in u32"),
        num_kv_heads: u32::try_from(TINY_NUM_KV_HEADS).expect("num_kv_heads fits in u32"),
        head_dim: u32::try_from(TINY_HEAD_DIM).expect("head_dim fits in u32"),
        scale,
        softcap: 0.0,
        sliding_window: 0,
    };

    let out_len = TINY_NUM_Q_HEADS * TINY_HEAD_DIM;
    let q = synthetic_vec(out_len, 0.2);
    let k_cache = synthetic_vec(TINY_SEQ_LEN * TINY_NUM_KV_HEADS * TINY_HEAD_DIM, 0.5);
    let v_cache = synthetic_vec(TINY_SEQ_LEN * TINY_NUM_KV_HEADS * TINY_HEAD_DIM, 0.9);

    let mut f32_ref = vec![0.0f32; out_len];
    gqa_decode_kv_cpu(
        &q,
        &k_cache,
        &v_cache,
        &params,
        KvPrecision::F32,
        &mut f32_ref,
    )
    .expect("gqa_decode_kv_cpu F32 must succeed");

    let mut bf16_cpu = vec![0.0f32; out_len];
    gqa_decode_kv_cpu(
        &q,
        &k_cache,
        &v_cache,
        &params,
        KvPrecision::Bf16,
        &mut bf16_cpu,
    )
    .expect("gqa_decode_kv_cpu Bf16 must succeed");

    let mut fp8_cpu = vec![0.0f32; out_len];
    gqa_decode_kv_cpu(
        &q,
        &k_cache,
        &v_cache,
        &params,
        KvPrecision::Fp8E4m3,
        &mut fp8_cpu,
    )
    .expect("gqa_decode_kv_cpu Fp8E4m3 must succeed");

    for (idx, (&ref_v, &bf16_v)) in f32_ref.iter().zip(bf16_cpu.iter()).enumerate() {
        let diff = (ref_v - bf16_v).abs();
        assert!(
            diff <= BF16_VS_F32_ATOL,
            "GQA Bf16 vs F32 mismatch at {idx}: f32={ref_v}, bf16={bf16_v}, diff={diff}"
        );
    }

    for (idx, (&ref_v, &fp8_v)) in f32_ref.iter().zip(fp8_cpu.iter()).enumerate() {
        let diff = (ref_v - fp8_v).abs();
        assert!(
            diff <= FP8_E4M3_VS_F32_ATOL,
            "GQA Fp8E4m3 vs F32 mismatch at {idx}: f32={ref_v}, fp8={fp8_v}, diff={diff}"
        );
    }

    let Ok(vk_ctx) = Context::new() else {
        flm_testkit::warn_no_gpu();
        return;
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let registry = KernelRegistry::new(Arc::clone(&dev)).expect("KernelRegistry::new must succeed");

    let d_q = GpuTensor::from_f32(Arc::clone(&dev), Shape::from([q.len()]), &q).expect("upload q");
    let d_out =
        GpuTensor::alloc_f32(Arc::clone(&dev), Shape::from([out_len])).expect("alloc d_out");

    let k_bf16_words = pack_kv_bf16_words(&k_cache);
    let v_bf16_words = pack_kv_bf16_words(&v_cache);
    let d_key_tensor_bf16 = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::from([k_bf16_words.len()]),
        &k_bf16_words,
    )
    .expect("upload k_bf16_words");
    let d_val_tensor_bf16 = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::from([v_bf16_words.len()]),
        &v_bf16_words,
    )
    .expect("upload v_bf16_words");

    gqa_decode_kv_gpu(
        registry.gqa_decode_bf16.as_ref(),
        &d_q,
        &d_key_tensor_bf16,
        &d_val_tensor_bf16,
        &d_out,
        params,
        (1.0, 1.0),
    )
    .expect("gqa_decode_kv_gpu Bf16 must succeed");
    let bf16_res_gpu = d_out.read_f32().expect("readback d_out bf16");

    for (idx, (&cpu_v, &gpu_v)) in bf16_cpu.iter().zip(bf16_res_gpu.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= GPU_VS_CPU_ATOL,
            "GQA Bf16 GPU vs CPU mismatch at {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }

    let (k_fp8_words, k_scale) = pack_kv_fp8_e4m3_words(&k_cache);
    let (v_fp8_words, v_scale) = pack_kv_fp8_e4m3_words(&v_cache);
    let d_key_tensor_fp8 = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::from([k_fp8_words.len()]),
        &k_fp8_words,
    )
    .expect("upload k_fp8_words");
    let d_val_tensor_fp8 = GpuTensor::from_u32(
        Arc::clone(&dev),
        Shape::from([v_fp8_words.len()]),
        &v_fp8_words,
    )
    .expect("upload v_fp8_words");

    gqa_decode_kv_gpu(
        registry.gqa_decode_fp8_e4m3.as_ref(),
        &d_q,
        &d_key_tensor_fp8,
        &d_val_tensor_fp8,
        &d_out,
        params,
        (k_scale, v_scale),
    )
    .expect("gqa_decode_kv_gpu Fp8E4m3 must succeed");
    let fp8_res_gpu = d_out.read_f32().expect("readback d_out fp8");

    for (idx, (&cpu_v, &gpu_v)) in fp8_cpu.iter().zip(fp8_res_gpu.iter()).enumerate() {
        let diff = (cpu_v - gpu_v).abs();
        assert!(
            diff <= GPU_VS_CPU_ATOL,
            "GQA Fp8E4m3 GPU vs CPU mismatch at {idx}: cpu={cpu_v}, gpu={gpu_v}, diff={diff}"
        );
    }
}
