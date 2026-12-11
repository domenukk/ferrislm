// verification-level: V5
//! Head-Cooperative Split-K Absorbed MLA Decode parity and throughput tests (`L75.H.4`).
#![cfg(test)]

use flm_ops::{
    CpuDevice,
    kernels::mla::{
        MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_V_HEAD_DIM,
        compile_mla_decode_splitk_kernels, mla_decode_cpu, mla_decode_splitk_cpu,
        mla_decode_splitk_preprojected_cpu, mla_splitk_num_splits, preproject_mla_q_absorbed_cpu,
    },
};
use flm_testkit::tolerance::{TOL_MLA_FORM_EQUIVALENCE, TOL_MLA_SPLITK_GPU, rel_l2};

const SEQ_LENS: [usize; 4] = [64, 512, 4096, 16384];
const BENCH_SEQ_LEN: usize = 4096;

fn idx_to_f32(idx: usize) -> f32 {
    let hi = match u16::try_from(idx.div_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(idx.rem_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 1024.0 + f32::from(lo)
}

#[test]
fn test_mla_decode_splitk_parity_across_sequence_lengths() {
    assert_eq!(mla_splitk_num_splits(64), 1);
    assert_eq!(mla_splitk_num_splits(512), 2);
    assert_eq!(mla_splitk_num_splits(4096), 16);
    assert_eq!(mla_splitk_num_splits(16384), 64);

    // Deterministic query [16, 192] and kv_b_proj [4096, 512]
    let q: Vec<f32> = (0..MLA_NUM_HEADS * MLA_QK_HEAD_DIM)
        .map(|i| (idx_to_f32(i) * 0.017).sin() * 0.25)
        .collect();
    let kv_b_proj: Vec<f32> = (0..4096 * MLA_KV_LORA_RANK)
        .map(|i| (idx_to_f32(i) * 0.0031).cos() * 0.05)
        .collect();

    let max_seq_len = 16384;
    let full_kv_cache: Vec<f32> = (0..max_seq_len * MLA_LATENT_CACHE_DIM)
        .map(|i| (idx_to_f32(i) * 0.0073).sin() * 0.2)
        .collect();

    for &seq_len in &SEQ_LENS {
        let kv_slice = &full_kv_cache[..seq_len * MLA_LATENT_CACHE_DIM];
        let mut ref_out = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        let mut splitk_out = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];

        mla_decode_cpu(&q, kv_slice, &kv_b_proj, seq_len, &mut ref_out);
        mla_decode_splitk_cpu(&q, kv_slice, &kv_b_proj, seq_len, &mut splitk_out);

        let l2 = rel_l2(&splitk_out, &ref_out);
        assert!(
            l2 <= TOL_MLA_FORM_EQUIVALENCE,
            "L={seq_len}: Split-K rel_l2 {l2:.6e} exceeds TOL_MLA_FORM_EQUIVALENCE ({TOL_MLA_FORM_EQUIVALENCE:.6e})"
        );
    }
}

#[test]
fn test_mla_decode_splitk_shader_compilation_and_vulkan_parity() {
    use std::sync::Arc;

    use flm_ops::{
        GpuTensor,
        kernels::mla::{compile_mla_decode_kernel, mla_decode_gpu},
    };
    use gpu_compute::{ComputeDevice, vulkan::Context};

    let cpu_device = CpuDevice::new();
    let (splitk_cpu_k, reduce_cpu_k) = compile_mla_decode_splitk_kernels(&cpu_device)
        .expect("mla_decode_splitk and mla_decode_reduce must compile on CpuDevice");
    assert_eq!(splitk_cpu_k.id().as_str(), "mla_decode_splitk");
    assert_eq!(reduce_cpu_k.id().as_str(), "mla_decode_reduce");

    // Seeded non-zero inputs at L = 4096
    let q: Vec<f32> = (0..MLA_NUM_HEADS * MLA_QK_HEAD_DIM)
        .map(|i| ((idx_to_f32(i) + 1.0) * 0.011).sin() * 0.3 + 0.05)
        .collect();
    let kv_b_proj: Vec<f32> = (0..4096 * MLA_KV_LORA_RANK)
        .map(|i| ((idx_to_f32(i) + 3.0) * 0.002).cos() * 0.04 + 0.01)
        .collect();
    let kv_cache: Vec<f32> = (0..BENCH_SEQ_LEN * MLA_LATENT_CACHE_DIM)
        .map(|i| ((idx_to_f32(i) + 7.0) * 0.005).sin() * 0.15 + 0.02)
        .collect();

    let mut q_absorbed = vec![0.0f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
    preproject_mla_q_absorbed_cpu(&q, &kv_b_proj, &mut q_absorbed);

    let mut host_naive_ref = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_decode_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        BENCH_SEQ_LEN,
        &mut host_naive_ref,
    );

    let mut host_splitk_ref = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_decode_splitk_preprojected_cpu(
        &q_absorbed,
        &kv_cache,
        &kv_b_proj,
        BENCH_SEQ_LEN,
        &mut host_splitk_ref,
    );
    let cpu_l2 = rel_l2(&host_splitk_ref, &host_naive_ref);
    assert!(
        cpu_l2 <= TOL_MLA_FORM_EQUIVALENCE,
        "CPU Split-K vs naive rel_l2 {cpu_l2:.6e} exceeds TOL_MLA_FORM_EQUIVALENCE"
    );

    let device: Arc<dyn ComputeDevice> = match Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            eprintln!(
                "_environment_: Vulkan device unavailable in test environment ({err}); CPU parity verified"
            );
            return;
        }
    };

    let naive_kernel =
        compile_mla_decode_kernel(device.as_ref()).expect("mla_decode must compile on Vulkan");
    let (splitk_kernel, reduce_kernel) = compile_mla_decode_splitk_kernels(device.as_ref())
        .expect("mla_decode_splitk + mla_decode_reduce must compile on Vulkan");

    let q_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[MLA_NUM_HEADS, MLA_QK_HEAD_DIM]).expect("shape"),
        &q,
    )
    .expect("upload q");
    let q_absorbed_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[MLA_NUM_HEADS, MLA_LATENT_CACHE_DIM]).expect("shape"),
        &q_absorbed,
    )
    .expect("upload q_absorbed");
    let kv_cache_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[BENCH_SEQ_LEN, MLA_LATENT_CACHE_DIM]).expect("shape"),
        &kv_cache,
    )
    .expect("upload kv_cache");
    let kv_b_proj_gpu = GpuTensor::from_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[4096, MLA_KV_LORA_RANK]).expect("shape"),
        &kv_b_proj,
    )
    .expect("upload kv_b_proj");
    let device_naive_out = GpuTensor::alloc_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[MLA_NUM_HEADS, MLA_V_HEAD_DIM]).expect("shape"),
    )
    .expect("alloc device_naive_out");
    let device_splitk_out = GpuTensor::alloc_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[MLA_NUM_HEADS, MLA_V_HEAD_DIM]).expect("shape"),
    )
    .expect("alloc device_splitk_out");

    // Run both sides strictly once on the GPU
    mla_decode_gpu(
        naive_kernel.as_ref(),
        &q_gpu,
        &kv_cache_gpu,
        &kv_b_proj_gpu,
        &device_naive_out,
        BENCH_SEQ_LEN,
    )
    .expect("mla_decode_gpu must succeed");

    let num_splits = mla_splitk_num_splits(BENCH_SEQ_LEN);
    let partial_lse = GpuTensor::alloc_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[num_splits, MLA_NUM_HEADS, 2]).expect("shape"),
    )
    .expect("alloc partial_lse");
    let partial_latent = GpuTensor::alloc_f32(
        Arc::clone(&device),
        flm_common::Shape::new(&[num_splits, MLA_NUM_HEADS, MLA_KV_LORA_RANK]).expect("shape"),
    )
    .expect("alloc partial_latent");

    let mut cmd = gpu_compute::CommandStream::recording(Arc::clone(&device))
        .expect("CommandStream::recording");
    flm_ops::kernels::mla::record_mla_decode_splitk(
        &mut cmd,
        (splitk_kernel.as_ref(), reduce_kernel.as_ref()),
        &q_absorbed_gpu,
        &kv_cache_gpu,
        (&partial_lse, &partial_latent),
        (&kv_b_proj_gpu, &device_splitk_out),
        BENCH_SEQ_LEN,
    )
    .expect("record_mla_decode_splitk");
    cmd.submit_and_wait().expect("submit_and_wait");

    let naive_vec = device_naive_out
        .read_f32()
        .expect("readback device_naive_out");
    let splitk_vec = device_splitk_out
        .read_f32()
        .expect("readback device_splitk_out");

    assert!(splitk_vec.iter().any(|&v| v.abs() > 1e-4));
    let device_vs_device_err = rel_l2(&splitk_vec, &naive_vec);
    let device_vs_host_err = rel_l2(&splitk_vec, &host_naive_ref);
    let gpu_naive_vs_cpu_naive_l2 = rel_l2(&naive_vec, &host_naive_ref);

    assert!(
        gpu_naive_vs_cpu_naive_l2 <= TOL_MLA_FORM_EQUIVALENCE,
        "GPU naive vs CPU naive rel_l2 {gpu_naive_vs_cpu_naive_l2:.6e} exceeds TOL_MLA_FORM_EQUIVALENCE"
    );
    assert!(
        device_vs_device_err <= TOL_MLA_SPLITK_GPU,
        "GPU Split-K vs GPU naive rel_l2 {device_vs_device_err:.6e} exceeds TOL_MLA_SPLITK_GPU"
    );
    assert!(
        device_vs_host_err <= TOL_MLA_SPLITK_GPU,
        "GPU Split-K vs CPU naive rel_l2 {device_vs_host_err:.6e} exceeds TOL_MLA_SPLITK_GPU"
    );
}
