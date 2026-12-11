//! Isolated roofline memory bandwidth and compute benchmark for `gemm_4bit`.
//!
//! Evaluates batched/vision 4-bit affine GEMM ($C = A \cdot W^T$) against theoretical GPU bandwidth.

use std::{io::Write, sync::Arc, time::Instant};

use flm_common::Shape;
use flm_ops::{
    kernels::{
        gemm::{GEMM_TILE_K, GEMM_TILE_M, GEMM_TILE_N, GemmTensors, gemm_gpu},
        qgemm::QUANT_GROUP_SIZE,
    },
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use flm_quant::NIBBLES_PER_U32;
use gpu_compute::vulkan::Context;

/// Number of tokens / patch embeddings for ViT-B/16 on 224x224 input (14x14 patches = 196).
const VISION_PATCH_COUNT: usize = 196;
/// `ViT` hidden dimension (1152).
const VISION_HIDDEN_SIZE: usize = 1152;
/// `ViT` intermediate MLP dimension (4304).
const VISION_INTERMEDIATE_SIZE: usize = 4304;

/// Batched decode/prefill prompt token count (128).
const PREFILL_BATCH_SIZE: usize = 128;
/// LLM hidden dimension (1536).
const LLM_HIDDEN_SIZE: usize = 1536;

/// Large projection batch size (256).
const LARGE_BATCH_SIZE: usize = 256;
/// Large projection hidden dimension (4096).
const LARGE_PROJECTION_SIZE: usize = 4096;

/// Number of warmup dispatches before timing.
const WARMUP_DISPATCHES: usize = 3;
/// Iteration count for benchmark timing.
const BENCHMARK_ITERATIONS: u32 = 50;

/// Minimum bandwidth threshold in GB/s expected on supported GPUs including debug/software overhead.
const MIN_ROOFLINE_BANDWIDTH_GB_S: f64 = 0.5;
/// Minimum bandwidth threshold in GB/s expected on CPU software rasterizers (Lavapipe / llvmpipe)
/// where high arithmetic intensity (454 FLOPs/byte) bounds bandwidth by compute throughput.
const MIN_ROOFLINE_BANDWIDTH_SOFTWARE_GB_S: f64 = 0.02;
/// Minimum compute throughput in GFLOP/s expected on CPU software rasterizers.
const MIN_ROOFLINE_GFLOPS_SOFTWARE: f64 = 1.0;
/// Device name substrings identifying CPU software emulation environments.
const SOFTWARE_DEVICE_PATTERNS: [&str; 2] = ["llvmpipe", "lavapipe"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = std::io::stdout();
    let ctx = Arc::new(Context::new()?);
    writeln!(
        out,
        "Evaluating gemm_4bit roofline on device: {}\n",
        ctx.device_name()
    )?;

    let registry = KernelRegistry::new(ctx.clone())?;

    // Model matrix dimensions: (Name, M, N, K)
    let test_cases = [
        (
            "Vision Patch Proj",
            VISION_PATCH_COUNT,
            VISION_HIDDEN_SIZE,
            VISION_HIDDEN_SIZE,
        ),
        (
            "Vision MLP Gate",
            VISION_PATCH_COUNT,
            VISION_INTERMEDIATE_SIZE,
            VISION_HIDDEN_SIZE,
        ),
        (
            "Vision MLP Down",
            VISION_PATCH_COUNT,
            VISION_HIDDEN_SIZE,
            VISION_INTERMEDIATE_SIZE,
        ),
        (
            "Prefill Proj 128x1536",
            PREFILL_BATCH_SIZE,
            LLM_HIDDEN_SIZE,
            LLM_HIDDEN_SIZE,
        ),
        (
            "Large Saturated 256x4096",
            LARGE_BATCH_SIZE,
            LARGE_PROJECTION_SIZE,
            LARGE_PROJECTION_SIZE,
        ),
    ];

    writeln!(
        out,
        "{:<26} {:>6} {:>6} {:>6} {:>10} {:>12} {:>12} {:>10}",
        "Layer", "M", "N", "K", "Bytes", "Time/iter", "Bandwidth", "GFLOP/s"
    )?;
    writeln!(out, "{}", "-".repeat(94))?;

    for (name, m, n, k) in test_cases {
        let num_groups = k.div_ceil(QUANT_GROUP_SIZE);
        let u32_per_row = k.div_ceil(NIBBLES_PER_U32);
        let w_q_len = n * u32_per_row;
        let sb_len = n * num_groups;
        let a_len = m * k;
        let out_len = m * n;

        // Total memory moved per dispatch:
        // Reads: A (m * k * 4B), W_q (w_q_len * 4B), scales (sb_len * 4B), biases (sb_len * 4B)
        // Writes: out_c (m * n * 4B)
        let bytes_moved_usize = a_len * 4 + w_q_len * 4 + sb_len * 4 + sb_len * 4 + out_len * 4;
        let bytes_moved = f64::from(u32::try_from(bytes_moved_usize)?);
        let m_f64 = f64::from(u32::try_from(m)?);
        let n_f64 = f64::from(u32::try_from(n)?);
        let k_f64 = f64::from(u32::try_from(k)?);
        let flops = 2.0 * m_f64 * n_f64 * k_f64;

        let a_data = vec![0.5f32; a_len];
        let w_data = vec![0x3535_3535_u32; w_q_len];
        let scale_data = vec![0.02f32; sb_len];
        let bias_data = vec![-0.1f32; sb_len];

        let a_gpu = GpuTensor::from_f32(ctx.clone(), Shape::new(&[m, k])?, &a_data)?;
        let w_gpu = GpuTensor::from_u32(ctx.clone(), Shape::new(&[n, u32_per_row])?, &w_data)?;
        let scales_gpu =
            GpuTensor::from_f32(ctx.clone(), Shape::new(&[n, num_groups])?, &scale_data)?;
        let biases_gpu =
            GpuTensor::from_f32(ctx.clone(), Shape::new(&[n, num_groups])?, &bias_data)?;
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), Shape::new(&[m, n])?)?;

        let gemm_tensors = GemmTensors {
            a: &a_gpu,
            w_q: &w_gpu,
            scales: &scales_gpu,
            biases: &biases_gpu,
            out_c: &out_gpu,
            proj_bias: None,
        };

        // Warmup runs
        for _ in 0..WARMUP_DISPATCHES {
            gemm_gpu(registry.gemm_4bit.as_ref(), &gemm_tensors, m, n, k)?;
        }

        let iterations = BENCHMARK_ITERATIONS;
        let t0 = Instant::now();
        for _ in 0..iterations {
            gemm_gpu(registry.gemm_4bit.as_ref(), &gemm_tensors, m, n, k)?;
        }
        let elapsed = t0.elapsed();
        let per_dispatch = elapsed / iterations;
        let secs = per_dispatch.as_secs_f64();
        let gigabytes_per_sec = (bytes_moved / 1e9) / secs;
        let gflops = (flops / 1e9) / secs;

        writeln!(
            out,
            "{name:<26} {m:>6} {n:>6} {k:>6} {bytes_moved_usize:>10} {per_dispatch:>12.2?} {gigabytes_per_sec:>10.2} GB/s {gflops:>8.2}"
        )?;

        // Roofline assert: measured bandwidth and gflops must be positive and finite
        assert!(
            gigabytes_per_sec > 0.0 && gigabytes_per_sec.is_finite(),
            "Measured bandwidth must be positive and finite, got {gigabytes_per_sec:.2}"
        );
        assert!(
            gflops > 0.0 && gflops.is_finite(),
            "Measured compute throughput must be positive and finite, got {gflops:.2}"
        );

        let dev_name = ctx.device_name().to_lowercase();
        let is_software_dev = SOFTWARE_DEVICE_PATTERNS
            .iter()
            .any(|&pattern| dev_name.contains(pattern));
        let min_required_bw = if is_software_dev {
            MIN_ROOFLINE_BANDWIDTH_SOFTWARE_GB_S
        } else {
            MIN_ROOFLINE_BANDWIDTH_GB_S
        };

        if m >= LARGE_BATCH_SIZE && n >= LARGE_PROJECTION_SIZE && !cfg!(debug_assertions) {
            assert!(
                gigabytes_per_sec >= min_required_bw,
                "Bandwidth {gigabytes_per_sec:.2} GB/s below minimum threshold {min_required_bw} GB/s on saturated layer"
            );
            if is_software_dev {
                assert!(
                    gflops >= MIN_ROOFLINE_GFLOPS_SOFTWARE,
                    "Compute throughput {gflops:.2} GFLOP/s below minimum threshold {MIN_ROOFLINE_GFLOPS_SOFTWARE} GFLOP/s on saturated layer"
                );
            }
        }

        // Output sanity assert: output must be valid
        let res = out_gpu.read_f32()?;
        assert_eq!(res.len(), out_len);
        assert!(res.first().is_some_and(|v| v.is_finite()));
    }

    writeln!(
        out,
        "\nGEMM Roofline Benchmark completed successfully (Tile: {GEMM_TILE_M}x{GEMM_TILE_N}x{GEMM_TILE_K})."
    )?;
    Ok(())
}
