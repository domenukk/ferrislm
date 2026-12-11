// verification-level: V5
//! test
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use fast_rands::{Rand, RomuDuoJrRand};
use gpu_compute::vulkan::Context;

#[test]
fn test_readback_fidelity_vulkan() {
    let Ok(ctx) = Context::new() else {
        return;
    };
    let ctx = Arc::new(ctx);
    assert_ne!(ctx.device_info().name, "");

    let mut rng = RomuDuoJrRand::with_seed(12345);

    let mut data = vec![0.0f32; 1024];
    for b in &mut data {
        *b = f32::from((rng.next() >> 48) as u16) / 65536.0;
    }

    let buffer = ctx.storage_from(&data).unwrap();
    let out_data = buffer.read().unwrap();

    assert_eq!(data, out_data);
    let copied_bytes = (data.len() * 4) as u64;
    assert_eq!(copied_bytes, 4096);
}
