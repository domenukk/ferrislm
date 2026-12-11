// verification-level: V5
//! Tests for dynamic `hidden_clip` quirk reading, CPU/GPU clamping parity,
//! and GPU atomic T1 fire counter behavior.
#![cfg(test)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Simple deterministic linear congruential generator for reproducible test inputs.
use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{ArchId, ArchQuirks, DEFAULT_HIDDEN_CLIP, Shape};
use flm_model::model::Model;
use flm_ops::{
    kernels::elementwise::clip_nan_guard_gpu, registry::KernelRegistry, tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, rel_l2};
use gpu_compute::vulkan::Context;
struct TestRand(pub RomuDuoJrRand);
type FastRng = TestRand;
impl TestRand {
    fn new(seed: u64) -> Self {
        Self(RomuDuoJrRand::with_seed(seed))
    }
    fn next_f32(&mut self) -> f32 {
        f32::from((self.0.next() >> 48) as u16) / 65536.0
    }
    fn next_f32_range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

fn try_context() -> Option<(Arc<dyn gpu_compute::ComputeDevice>, KernelRegistry)> {
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            tracing::trace!("No GPU context available: {err}");
            return None;
        }
    };
    let registry = match KernelRegistry::new(ctx.clone()) {
        Ok(r) => r,
        Err(err) => {
            tracing::trace!("Failed to build KernelRegistry: {err}");
            return None;
        }
    };
    Some((ctx, registry))
}

#[test]
fn test_arch_quirks_hidden_clip_defaults() {
    // Architectures that prone fp16 residual overflows must default to Some(1000.0)
    let qwen_bailing_archs = [
        ArchId::BAILING,
        ArchId::QWEN35_MOE,
        ArchId::QWEN36_35B,
        ArchId::QWEN3_MOE,
        ArchId::QWEN2,
        ArchId::QWEN3,
    ];
    for arch in qwen_bailing_archs {
        let quirks = ArchQuirks::for_arch(arch);
        assert_eq!(
            quirks.hidden_clip,
            Some(DEFAULT_HIDDEN_CLIP),
            "Arch {arch:?} must default to hidden_clip Some(1000.0)"
        );
    }

    // Architectures without fp16 overflow quirks must default to None
    let standard_archs = [
        ArchId::LLAMA,
        ArchId::GEMMA,
        ArchId::GEMMA2,
        ArchId::MIXTRAL,
        ArchId::DEEPSEEK_V3,
        ArchId::PHI,
    ];
    for arch in standard_archs {
        let quirks = ArchQuirks::for_arch(arch);
        assert_eq!(
            quirks.hidden_clip, None,
            "Arch {arch:?} must default to hidden_clip None"
        );
    }

    // Default quirks struct has None
    let default_quirks = ArchQuirks::default();
    assert_eq!(default_quirks.hidden_clip, None);
}

#[test]
fn test_custom_hidden_clip_cpu_clamping() {
    let custom_alpha = 5.0f32;
    let mut rng = FastRng::new(20_260_915);

    let n = 256;
    let mut h = Vec::with_capacity(n);
    for _ in 0..n {
        h.push(rng.next_f32_range(-10.0, 10.0));
    }
    // Inject deterministic boundary and NaN values
    h[0] = -15.0;
    h[1] = 15.0;
    h[2] = f32::NAN;
    h[3] = -custom_alpha;
    h[4] = custom_alpha;
    h[5] = 0.0;
    h[6] = -f32::NAN;

    let counter = AtomicUsize::new(0);
    let mut expected_fires = 0usize;
    for &val in &h {
        if val.is_nan() || val > custom_alpha || val < -custom_alpha {
            expected_fires += 1;
        }
    }

    let fired = Model::apply_t1_guard_bound(&mut h, &counter, Some(custom_alpha));
    assert_eq!(fired, expected_fires);
    assert_eq!(counter.load(Ordering::Relaxed), expected_fires);

    for &val in &h {
        assert!(!val.is_nan(), "NaN must be scrubbed");
        assert!(
            val >= -custom_alpha - f32::EPSILON && val <= custom_alpha + f32::EPSILON,
            "Value {val} exceeds custom bounds [-{custom_alpha}, {custom_alpha}]"
        );
    }

    // Verify when hidden_clip is None, no clamping occurs
    let mut untouched = vec![-100.0, 100.0, f32::NAN];
    let counter_none = AtomicUsize::new(0);
    let fired_none = Model::apply_t1_guard_bound(&mut untouched, &counter_none, None);
    assert_eq!(fired_none, 0);
    assert_eq!(counter_none.load(Ordering::Relaxed), 0);
    assert!(untouched[2].is_nan());
}

#[test]
fn test_custom_hidden_clip_gpu_parity_and_fire_counter() {
    let Some((ctx, registry)) = try_context() else {
        return;
    };

    for (seed_offset, alpha) in [(0u64, 0.5f32), (1u64, 5.0f32), (2u64, 1000.0f32)] {
        let seed = 9999u64.saturating_add(seed_offset);
        let mut rng = FastRng::new(seed);
        let n = 512;
        let mut input = Vec::with_capacity(n);
        for _ in 0..n {
            input.push(rng.next_f32_range(-alpha * 2.0, alpha * 2.0));
        }
        // Deterministic outliers and NaNs
        input[10] = f32::NAN;
        input[20] = -f32::NAN;
        input[30] = alpha * 3.0;
        input[40] = -alpha * 3.0;

        let mut cpu_out = input.clone();
        let cpu_counter = AtomicUsize::new(0);
        let cpu_fires = Model::apply_t1_guard_bound(&mut cpu_out, &cpu_counter, Some(alpha));

        let shape = Shape::from([n]);
        let in_gpu =
            GpuTensor::from_f32(Arc::clone(&ctx), shape, &input).expect("in_gpu allocation");
        let out_gpu = GpuTensor::alloc_f32(Arc::clone(&ctx), shape).expect("out_gpu allocation");
        let counter_gpu = GpuTensor::from_u32(Arc::clone(&ctx), Shape::from([1]), &[0u32])
            .expect("counter_gpu allocation");

        clip_nan_guard_gpu(
            &registry.clip_nan_guard,
            &in_gpu,
            &out_gpu,
            &counter_gpu,
            alpha,
        )
        .expect("clip_nan_guard_gpu dispatch");

        let gpu_res = out_gpu.read_f32().expect("read out_gpu");
        let gpu_counter_res = counter_gpu.read_u32().expect("read counter_gpu");

        assert_eq!(
            usize::try_from(gpu_counter_res[0]).unwrap_or(0),
            cpu_fires,
            "GPU atomic counter must match CPU fired count for alpha={alpha}"
        );

        let diff = rel_l2(&gpu_res, &cpu_out);
        assert!(
            diff < TOL_CPU_GPU_F32,
            "GPU and CPU output rel_l2 mismatch {diff} for alpha={alpha}"
        );

        for (i, (&g, &c)) in gpu_res.iter().zip(cpu_out.iter()).enumerate() {
            assert!(
                !g.is_nan(),
                "GPU element at index {i} is NaN for alpha={alpha}"
            );
            assert!(
                (g - c).abs() <= 1e-4,
                "GPU ({g}) vs CPU ({c}) mismatch at index {i} for alpha={alpha}"
            );
        }
    }
}
