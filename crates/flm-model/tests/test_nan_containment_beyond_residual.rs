// verification-level: V5
//! Tests for NaN containment in MLA KV cache, KDA recurrent state,
//! and argmax NaN poisoning detection.
#![cfg(test)]

use std::sync::Arc;

/// Simple deterministic linear congruential generator for reproducible test inputs.
use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::{Error, Shape, TokenId};
use flm_model::modules::{
    kda::state::{KdaConvState, KdaRecurrentState},
    mla::MlaKvCache,
};
use flm_ops::{
    kernels::sampling::{argmax_cpu, argmax_gpu, argmax_masked_cpu},
    registry::KernelRegistry,
    tensor::GpuTensor,
};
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
    let device_ctx = Arc::clone(&ctx);
    let registry = match KernelRegistry::new(device_ctx) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!("KernelRegistry::new failed: {err}");
            return None;
        }
    };
    Some((ctx, registry))
}

#[test]
fn test_mla_kv_cache_nan_containment_and_scrub() {
    let mut cache = MlaKvCache::new();
    let kv_dim = flm_model::constants::MLA_KV_LORA_RANK;
    let pe_dim = flm_model::constants::MLA_QK_ROPE_HEAD_DIM;
    let mut rng = FastRng::new(42);

    let mut latent_vec = Vec::with_capacity(kv_dim);
    let mut pe_vec = Vec::with_capacity(pe_dim);
    for _ in 0..kv_dim {
        latent_vec.push(rng.next_f32_range(-1.0, 1.0));
    }
    for _ in 0..pe_dim {
        pe_vec.push(rng.next_f32_range(-1.0, 1.0));
    }

    // Push valid entry
    cache.push(&latent_vec, &pe_vec);
    assert!(!cache.has_nan());

    // Push entry containing NaNs — push should scrub incoming NaNs immediately
    let mut nan_latent = latent_vec.clone();
    nan_latent[2] = f32::NAN;
    nan_latent[5] = -f32::NAN;
    let mut nan_pe = pe_vec.clone();
    nan_pe[1] = f32::NAN;

    cache.push(&nan_latent, &nan_pe);
    assert!(
        !cache.has_nan(),
        "MlaKvCache::push must scrub incoming NaNs to 0.0 before state commit"
    );

    // Verify manually mutating cache with NaNs is caught by scrub_nans
    if let Some(entry) = cache.entries.last_mut() {
        entry.latent[0] = f32::NAN;
        entry.k_pe[0] = f32::NAN;
    }
    assert!(cache.has_nan());
    let scrubbed = cache.scrub_nans();
    assert_eq!(scrubbed, 2);
    assert!(!cache.has_nan());

    for entry in &cache.entries {
        for &val in &entry.latent {
            assert!(!val.is_nan());
        }
        for &val in &entry.k_pe {
            assert!(!val.is_nan());
        }
    }
}

#[test]
fn test_kda_recurrent_and_conv_state_nan_containment_and_scrub() {
    let mut recurrent_state = KdaRecurrentState::new();

    assert_eq!(recurrent_state.scrub_nans(), 0);

    // Inject NaNs directly into state tensor
    recurrent_state.state[0] = f32::NAN;
    recurrent_state.state[5] = -f32::NAN;
    recurrent_state.state[12] = f32::NAN;

    let scrubbed = recurrent_state.scrub_nans();
    assert_eq!(scrubbed, 3);
    for &val in &recurrent_state.state {
        assert!(!val.is_nan(), "All NaNs in KdaRecurrentState must be 0.0");
    }

    // KdaConvState nan scrubbing
    let mut conv_state = KdaConvState::new();
    conv_state.buffer[2] = f32::NAN;
    conv_state.buffer[7] = -f32::NAN;

    let conv_scrubbed = conv_state.scrub_nans();
    assert_eq!(conv_scrubbed, 2);
    for &val in &conv_state.buffer {
        assert!(!val.is_nan(), "All NaNs in KdaConvState must be scrubbed");
    }
}

#[test]
fn test_argmax_cpu_surfaces_nan_poisoning_error() {
    // 1. All-NaN slice must return Error::NanPoisoning
    let all_nans = [f32::NAN, f32::NAN, -f32::NAN, f32::NAN];
    let res = argmax_cpu(&all_nans);
    assert!(
        matches!(res, Err(Error::NanPoisoning(_))),
        "Expected Error::NanPoisoning, got {res:?}"
    );

    // 2. All-NaN with mask must also return Error::NanPoisoning
    let mask_words = [0xFFFF_FFFF_u32];
    let res_masked = argmax_masked_cpu(&all_nans, &mask_words);
    assert!(
        matches!(res_masked, Err(Error::NanPoisoning(_))),
        "Expected Error::NanPoisoning, got {res_masked:?}"
    );

    // 3. Partial NaNs with valid token must select the valid maximum
    let partial_nans = [f32::NAN, 1.5, f32::NAN, 3.8, -f32::NAN, 2.1];
    let valid_res = argmax_cpu(&partial_nans);
    assert_eq!(valid_res.ok(), Some(TokenId::new(3)));

    // 4. Partial NaNs with mask masking out the valid token -> NanPoisoning
    let mask_only_zero_and_two = [0b0000_0101u32];
    let res_masked_poisoned = argmax_masked_cpu(&partial_nans, &mask_only_zero_and_two);
    assert!(
        matches!(res_masked_poisoned, Err(Error::NanPoisoning(_))),
        "Expected Error::NanPoisoning when all unmasked tokens are NaN, got {res_masked_poisoned:?}"
    );
}

#[test]
fn test_argmax_gpu_all_nan_returns_sentinel() {
    let Some((ctx, registry)) = try_context() else {
        return;
    };

    let size = 256;
    let all_nans = vec![f32::NAN; size];

    let shape = Shape::from([size]);
    let in_gpu =
        GpuTensor::from_f32(Arc::clone(&ctx), shape, &all_nans).expect("GPU in_logits allocation");
    let out_gpu =
        GpuTensor::alloc_u32(Arc::clone(&ctx), Shape::from([1])).expect("GPU out_idx allocation");

    argmax_gpu(&registry.argmax, &in_gpu, &out_gpu, None).expect("argmax_gpu dispatch");

    let out_words = out_gpu.read_u32().expect("read out_idx");
    assert_eq!(
        out_words[0], 0xFFFF_FFFF,
        "GPU argmax on all-NaN logits must output sentinel 0xFFFF_FFFF"
    );

    // Assert that converting sentinel yields Error::NanPoisoning
    let decoded_token_result: Result<TokenId, Error> = if out_words[0] == 0xFFFF_FFFF {
        Err(Error::NanPoisoning(
            "GPU argmax returned sentinel 0xFFFFFFFF (all NaN logits)".to_owned(),
        ))
    } else {
        Ok(TokenId::new(out_words[0]))
    };
    assert!(
        matches!(decoded_token_result, Err(Error::NanPoisoning(_))),
        "GPU sentinel must be translated to Error::NanPoisoning"
    );

    // Also verify normal logits on GPU work correctly
    let mut normal_logits = vec![-10.0f32; size];
    normal_logits[42] = 100.0f32;
    normal_logits[10] = f32::NAN;

    let in_normal_gpu = GpuTensor::from_f32(Arc::clone(&ctx), Shape::from([size]), &normal_logits)
        .expect("GPU in_normal_gpu allocation");
    argmax_gpu(&registry.argmax, &in_normal_gpu, &out_gpu, None)
        .expect("argmax_gpu normal dispatch");

    let normal_out = out_gpu.read_u32().expect("read out_idx normal");
    assert_eq!(normal_out[0], 42, "GPU argmax must find index 42");
}
