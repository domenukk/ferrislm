// Shared test fixtures and utilities for parity tests.

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::Shape;
use flm_ops::registry::KernelRegistry;
use gpu_compute::vulkan::Context;

const U32_BIT_MASK: u64 = 0xFFFF_FFFF;
const F32_MODULO_DENOM: u64 = 65_535;
const F32_SCALE_DENOM: f32 = 65_535.0;

/// Creates a 1-dimensional `Shape` with `n` elements.
#[must_use]
pub(crate) fn shape1(n: usize) -> Shape {
    Shape::from([n])
}

/// Simple deterministic `RomuDuoJr` pseudo-random number generator for reproducible test inputs.
pub(crate) struct TestRand(pub RomuDuoJrRand);
pub(crate) type FastRng = TestRand;

impl TestRand {
    pub(crate) fn new(seed: u64) -> Self {
        Self(RomuDuoJrRand::with_seed(seed))
    }
    pub(crate) fn next_u32(&mut self) -> u32 {
        u32::try_from(self.0.next() & U32_BIT_MASK).expect("masked to u32")
    }

    pub(crate) fn next_f32(&mut self) -> f32 {
        f32::from(
            u16::try_from(self.0.next() % F32_MODULO_DENOM).expect("modulo 65535 fits in u16"),
        ) / F32_SCALE_DENOM
    }
    pub(crate) fn next_f32_range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * self.next_f32()
    }
}

/// Initializes the Vulkan context and kernel registry for GPU parity tests.
///
/// # Panics
///
/// Panics if `FLM_REQUIRE_GPU` is set and Vulkan context creation fails, or if the
/// `KernelRegistry` fails to compile WGSL shaders on an available GPU context.
#[must_use]
pub(crate) fn setup_env() -> Option<(Arc<Context>, KernelRegistry)> {
    let ctx = match Context::new() {
        Ok(c) => Arc::new(c),
        Err(err) => {
            assert!(
                !flm_testkit::gpu::require_gpu_env(),
                "FLM_REQUIRE_GPU is set, but Vulkan context initialization failed: {err}"
            );
            flm_testkit::gpu::warn_no_gpu();
            return None;
        }
    };
    let registry =
        KernelRegistry::new(ctx.clone()).expect("Kernel registry compilation must succeed");
    Some((ctx, registry))
}
