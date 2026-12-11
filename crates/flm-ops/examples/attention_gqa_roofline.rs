//! Isolated roofline memory bandwidth benchmark for Grouped-Query Attention decode (`attention_gqa`, L12.34).
//!
//! Evaluates single-token GQA decode throughput across sequence lengths (512 to 8192)
//! against theoretical GPU memory bandwidth.

use std::{io::Write, sync::Arc, time::Instant};

use flm_common::Shape;
use flm_ops::{
    kernels::attention_gqa::{GqaParams, gqa_decode_gpu},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use gpu_compute::vulkan::Context;

/// Benchmark configuration for a specific model architecture and sequence length.
#[derive(Debug, Clone, Copy)]
struct BenchmarkConfig {
    name: &'static str,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
}

/// Minimum bandwidth threshold in GB/s expected on supported GPUs including debug/MoltenVK dispatch overhead.
const MIN_ROOFLINE_BANDWIDTH_GB_S: f64 = 1.0;
/// Minimum bandwidth threshold in GB/s expected on CPU software rasterizers (Lavapipe / llvmpipe).
const MIN_ROOFLINE_BANDWIDTH_SOFTWARE_GB_S: f64 = 0.25;
/// Device name substrings identifying CPU software emulation environments.
const SOFTWARE_DEVICE_PATTERNS: [&str; 2] = ["llvmpipe", "lavapipe"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = std::io::stdout();
    let ctx = Arc::new(Context::new()?);
    writeln!(
        out,
        "Evaluating attention_gqa decode roofline on device: {}\n",
        ctx.device_name()
    )?;

    let registry = KernelRegistry::new(ctx.clone())?;

    let configs = [
        // Llama-3 8B style (32 Q heads, 8 KV heads, head_dim 128)
        BenchmarkConfig {
            name: "Llama-3 8B (512)",
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            seq_len: 512,
        },
        BenchmarkConfig {
            name: "Llama-3 8B (1024)",
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            seq_len: 1024,
        },
        BenchmarkConfig {
            name: "Llama-3 8B (2048)",
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            seq_len: 2048,
        },
        BenchmarkConfig {
            name: "Llama-3 8B (4096)",
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            seq_len: 4096,
        },
        BenchmarkConfig {
            name: "Llama-3 8B (8192)",
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            seq_len: 8192,
        },
        // Gemma style (16 Q heads, 8 KV heads, head_dim 256)
        BenchmarkConfig {
            name: "Gemma-2/3 (2048)",
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 256,
            seq_len: 2048,
        },
        BenchmarkConfig {
            name: "Gemma-2/3 (4096)",
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 256,
            seq_len: 4096,
        },
        // Multi-Query Attention (32 Q heads, 1 KV head, head_dim 128)
        BenchmarkConfig {
            name: "MQA (4096)",
            num_heads: 32,
            num_kv_heads: 1,
            head_dim: 128,
            seq_len: 4096,
        },
    ];

    writeln!(
        out,
        "{:<24} {:>8} {:>10} {:>8} {:>12} {:>14}",
        "Configuration", "SeqLen", "Bytes", "Iters", "Time / iter", "Bandwidth"
    )?;
    writeln!(out, "{}", "-".repeat(82))?;

    for config in configs {
        run_benchmark_case(&ctx, &registry, config)?;
    }

    writeln!(
        out,
        "\nAttention GQA Roofline Benchmark completed successfully."
    )?;
    Ok(())
}

fn run_benchmark_case(
    ctx: &Arc<Context>,
    registry: &KernelRegistry,
    cfg: BenchmarkConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = std::io::stdout();
    let q_len = cfg.num_heads * cfg.head_dim;
    let kv_len = cfg.seq_len * cfg.num_kv_heads * cfg.head_dim;
    let out_len = cfg.num_heads * cfg.head_dim;

    // Bytes moved: Read Q + Read K + Read V + Write Out
    let bytes_moved_usize = (q_len + 2 * kv_len + out_len) * 4;
    let bytes_moved = f64::from(u32::try_from(bytes_moved_usize)?);

    let q_data = vec![0.1f32; q_len];
    let k_data = vec![0.05f32; kv_len];
    let v_data = vec![0.02f32; kv_len];

    let q_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[cfg.num_heads, cfg.head_dim])?,
        &q_data,
    )?;
    let k_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[cfg.seq_len, cfg.num_kv_heads, cfg.head_dim])?,
        &k_data,
    )?;
    let v_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[cfg.seq_len, cfg.num_kv_heads, cfg.head_dim])?,
        &v_data,
    )?;
    let out_gpu = GpuTensor::alloc_f32(ctx.clone(), Shape::new(&[cfg.num_heads, cfg.head_dim])?)?;

    let head_dim_f32 = f32::from(u16::try_from(cfg.head_dim)?);
    let scale = 1.0 / head_dim_f32.sqrt();
    let params = GqaParams {
        seq_len: u32::try_from(cfg.seq_len)?,
        num_heads: u32::try_from(cfg.num_heads)?,
        num_kv_heads: u32::try_from(cfg.num_kv_heads)?,
        head_dim: u32::try_from(cfg.head_dim)?,
        scale,
        softcap: 0.0,
        sliding_window: 0,
    };

    // Warmup
    for _ in 0..5 {
        gqa_decode_gpu(
            registry.gqa_decode.as_ref(),
            &q_gpu,
            &k_gpu,
            &v_gpu,
            &out_gpu,
            params,
        )?;
    }

    let iterations = if cfg.seq_len >= 4096 { 200 } else { 500 };
    let t0 = Instant::now();
    for _ in 0..iterations {
        gqa_decode_gpu(
            registry.gqa_decode.as_ref(),
            &q_gpu,
            &k_gpu,
            &v_gpu,
            &out_gpu,
            params,
        )?;
    }
    let elapsed = t0.elapsed();
    let per_dispatch = elapsed / iterations;
    let secs = per_dispatch.as_secs_f64();
    let gigabytes_per_sec = (bytes_moved / 1e9) / secs;

    writeln!(
        out,
        "{:<24} {:>8} {:>10} {:>8} {:>12.2?} {:>12.2} GB/s",
        cfg.name, cfg.seq_len, bytes_moved_usize, iterations, per_dispatch, gigabytes_per_sec
    )?;

    assert!(
        gigabytes_per_sec > 0.0 && gigabytes_per_sec.is_finite(),
        "Measured bandwidth must be positive and finite, got {gigabytes_per_sec:.2}"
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

    if cfg.seq_len >= 4096 && !cfg!(debug_assertions) {
        assert!(
            gigabytes_per_sec >= min_required_bw,
            "Bandwidth {gigabytes_per_sec:.2} GB/s below minimum threshold {min_required_bw} GB/s"
        );
    }

    let res = out_gpu.read_f32()?;
    assert_eq!(res.len(), out_len);
    assert!(res.first().is_some_and(|v| v.is_finite()));

    Ok(())
}
