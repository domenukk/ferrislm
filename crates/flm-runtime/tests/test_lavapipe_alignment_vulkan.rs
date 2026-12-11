// verification-level: V5
//! test
#![forbid(unsafe_code)]
#![cfg(test)]

use std::sync::Arc;

use flm_common::constants::MLA_PAGE_BYTES;
use gpu_compute::vulkan::Context;

#[test]
fn test_lavapipe_alignment() {
    let Ok(ctx) = Context::new() else {
        return;
    };
    let ctx = Arc::new(ctx);
    let alignment = ctx.device_info().min_storage_buffer_offset_alignment;

    assert!(
        (MLA_PAGE_BYTES as u64).is_multiple_of(alignment),
        "MLA page size must be aligned"
    );

    let src = ctx.storage::<f32>(1024).unwrap();
    let dst = ctx.storage::<f32>(1024).unwrap();

    let unaligned = if !alignment.is_multiple_of(4) || alignment <= 4 {
        1
    } else {
        alignment - 1
    };
    let mut cmd = ctx.command_list().unwrap();
    cmd.begin().unwrap();

    let res = cmd.copy_buffer_offsets(&src, 0, &dst, unaligned, 256);
    assert!(
        res.is_err(),
        "Must trigger validation error on unaligned offset"
    );
}
