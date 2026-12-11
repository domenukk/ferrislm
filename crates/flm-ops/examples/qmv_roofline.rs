//! Isolated roofline memory bandwidth benchmark for `qmv_4bit`.
//!
//! Evaluates single-token 4-bit affine matrix-vector multiplication (`y = x @ W^T`)
//! against theoretical GPU memory bandwidth.

use std::{
    io::Write,
    sync::Arc,
    time::{Duration, Instant},
};

use flm_common::Shape;
use flm_ops::{
    kernels::qgemm::{QUANT_GROUP_SIZE, QmvTensors, qmv_gpu},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
use flm_quant::NIBBLES_PER_U32;
use gpu_compute::vulkan::Context;

/// Model hidden dimension (1536).
const HIDDEN_SIZE: usize = 1536;
/// Dense layer-0 intermediate dimension (4608).
const DENSE_INTERMEDIATE_SIZE: usize = 4608;
/// Expert intermediate dimension (512).
const MOE_INTERMEDIATE_SIZE: usize = 512;
/// Large projection dimension for roofline saturation test (4096).
const PROJECTION_SIZE: usize = 4096;

/// Timed rounds per shape; the fastest round is reported.
///
/// The benchmark is routinely run on a shared, heavily loaded host, where a single
/// timed round varies by more than the kernel-level effects it exists to measure.
/// Taking the minimum reports the least-contended observation rather than an average
/// of unrelated background load.
const ROOFLINE_ROUNDS: u32 = 3;

/// Timed dispatches per round.
const ROOFLINE_ITERATIONS: u32 = 1000;

/// Untimed dispatches used to warm pipeline caches and first-touch page faults.
const ROOFLINE_WARMUP_ITERATIONS: u32 = 10;

/// Minimum bandwidth threshold in GB/s expected on supported GPUs including debug/MoltenVK dispatch overhead on small shapes.
const MIN_ROOFLINE_BANDWIDTH_GB_S: f64 = 1.0;
/// Minimum bandwidth threshold in GB/s expected on CPU software rasterizers (Lavapipe / llvmpipe).
const MIN_ROOFLINE_BANDWIDTH_SOFTWARE_GB_S: f64 = 0.25;
/// Device name substrings identifying CPU software emulation environments.
const SOFTWARE_DEVICE_PATTERNS: [&str; 2] = ["llvmpipe", "lavapipe"];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = std::io::stdout();
    let ctx = Arc::new(Context::new()?);
    let subgroup = ctx.caps().subgroup;
    writeln!(
        out,
        "Evaluating qmv_4bit roofline on device: {}",
        ctx.device_name()
    )?;
    // The reduction strategy `qmv` compiles to is selected from these three values, so
    // they are the first thing needed to interpret a bandwidth number (AGENTS.md Golden
    // Rule 19(c): the subgroup branch is chosen from queried capabilities, never a target).
    writeln!(
        out,
        "Device subgroup: size={} basic={} arithmetic={}\n",
        subgroup.subgroup_size, subgroup.supports_basic, subgroup.supports_arithmetic
    )?;

    let registry = KernelRegistry::new(ctx.clone())?;

    // Model matrix dimensions for single-token decode:
    let test_cases = [
        ("Layer-0 MLP Gate", DENSE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ("Layer-0 MLP Down", HIDDEN_SIZE, DENSE_INTERMEDIATE_SIZE),
        ("Expert MLP", MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE),
        ("Large Projection", PROJECTION_SIZE, PROJECTION_SIZE),
    ];

    writeln!(
        out,
        "{:<32} {:>10} {:>10} {:>12} {:>14}",
        "Matrix Layer", "Bytes", "Iters", "Time / iter", "Bandwidth"
    )?;
    writeln!(out, "{}", "-".repeat(84))?;

    for (name, out_feat, in_feat) in test_cases {
        let num_groups = in_feat.div_ceil(QUANT_GROUP_SIZE);
        let u32_per_row = in_feat.div_ceil(NIBBLES_PER_U32);
        let w_q_len = out_feat * u32_per_row;
        let sb_len = out_feat * num_groups;

        // Total memory moved per dispatch:
        // Reads: x (in_feat * 4B), w_q (w_q_len * 4B), scales (sb_len * 4B), biases (sb_len * 4B)
        // Writes: out (out_feat * 4B)
        let bytes_moved_usize = in_feat * 4 + w_q_len * 4 + sb_len * 4 + sb_len * 4 + out_feat * 4;
        let bytes_moved = f64::from(u32::try_from(bytes_moved_usize)?);

        let x_data = vec![0.5f32; in_feat];
        let w_data = vec![0x3535_3535_u32; w_q_len];
        let scale_data = vec![0.02f32; sb_len];
        let bias_data = vec![-0.1f32; sb_len];

        let x_gpu = GpuTensor::from_f32(ctx.clone(), Shape::new(&[in_feat])?, &x_data)?;
        let w_gpu =
            GpuTensor::from_u32(ctx.clone(), Shape::new(&[out_feat, u32_per_row])?, &w_data)?;
        let scales_gpu = GpuTensor::from_f32(
            ctx.clone(),
            Shape::new(&[out_feat, num_groups])?,
            &scale_data,
        )?;
        let biases_gpu = GpuTensor::from_f32(
            ctx.clone(),
            Shape::new(&[out_feat, num_groups])?,
            &bias_data,
        )?;
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), Shape::new(&[out_feat])?)?;
        let qmv_tensors = QmvTensors {
            x: &x_gpu,
            w_q: &w_gpu,
            scales: &scales_gpu,
            biases: &biases_gpu,
            out: &out_gpu,
        };

        // Warmup runs
        for _ in 0..ROOFLINE_WARMUP_ITERATIONS {
            qmv_gpu(registry.qmv_4bit.as_ref(), &qmv_tensors, out_feat, in_feat)?;
        }

        let mut per_dispatch = Duration::MAX;
        for _ in 0..ROOFLINE_ROUNDS {
            let t0 = Instant::now();
            for _ in 0..ROOFLINE_ITERATIONS {
                qmv_gpu(registry.qmv_4bit.as_ref(), &qmv_tensors, out_feat, in_feat)?;
            }
            per_dispatch = per_dispatch.min(t0.elapsed() / ROOFLINE_ITERATIONS);
        }
        let secs = per_dispatch.as_secs_f64();
        let gigabytes_per_sec = (bytes_moved / 1e9) / secs;

        writeln!(
            out,
            "{name:<32} {bytes_moved_usize:>10} {ROOFLINE_ITERATIONS:>10} {per_dispatch:>12.2?} {gigabytes_per_sec:>12.2} GB/s"
        )?;

        // Roofline assert: measured bandwidth must be positive and non-trivial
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

        if out_feat >= 4096 && in_feat >= 4096 && !cfg!(debug_assertions) {
            assert!(
                gigabytes_per_sec >= min_required_bw,
                "Bandwidth {gigabytes_per_sec:.2} GB/s below minimum threshold {min_required_bw} GB/s on saturated layer"
            );
        }

        // Sanity assert: output must be valid
        let res = out_gpu.read_f32()?;
        assert_eq!(res.len(), out_feat);
        assert!(res.first().is_some_and(|v| v.is_finite()));
    }

    writeln!(out, "\nRoofline Benchmark completed successfully.")?;
    Ok(())
}
