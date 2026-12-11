// verification-level: V5
//! test
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use gpu_compute::vulkan::Context;

#[test]
fn test_gpu_offset_vulkan() {
    let Ok(ctx) = Context::new() else {
        return;
    };
    let ctx = Arc::new(ctx);

    let buffer = ctx.storage::<f32>(1024).unwrap();
    let slice1 = buffer.try_slice(0..512).unwrap();
    let slice2 = buffer.try_slice(512..1024).unwrap();

    let offset1 = slice1.offset_bytes();
    let offset2 = slice2.offset_bytes();

    assert_ne!(offset1, offset2);
    assert!(offset1 + (512 * 4) <= offset2 || offset2 + (512 * 4) <= offset1);
}
