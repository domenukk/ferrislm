// verification-level: V5
//! Layout verification integration tests for `gpu-compute`.
#![cfg(test)]

use gpu_compute::layout::*;

#[test]
fn scalars_report_correct_sizes_and_desc() {
    let cases = [
        (f32::LAYOUT, 4, "f32"),
        (u32::LAYOUT, 4, "u32"),
        (i32::LAYOUT, 4, "i32"),
        (u8::LAYOUT, 1, "u8"),
    ];
    for (layout, size, desc) in cases {
        assert_eq!(layout.size(), Some(size));
        assert_eq!(layout.describe(), desc);
    }
}

#[test]
fn array_layout_preserves_count_and_stride() {
    let layout = <[f32; 4]>::LAYOUT;
    assert_eq!(layout.size(), Some(16));
    assert_eq!(layout.describe(), "array<f32, 4>");
}
