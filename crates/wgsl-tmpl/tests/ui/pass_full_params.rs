use std::borrow::Cow;

// Generated shader bindings (`tests/ui/generated.rs`).
mod generated;
use self::generated::generated::demo;

fn main() {
    let params = demo::Params::builder()
        .scalar(demo::Scalar::F16)
        .workgroup_size(64)
        .optional(true)
        .build();
    let wgsl = params.expand().expect("a fully bound demo must expand");
    assert!(wgsl.contains("alias Scalar = f16;"), "{wgsl}");
    assert!(wgsl.contains("const WORKGROUP_SIZE: u32 = 64u;"), "{wgsl}");
    assert!(wgsl.contains("const OPTIONAL: bool = true;"), "{wgsl}");
    assert!(wgsl.contains("enable f16;"), "{wgsl}");

    // Verify zero-allocation Cow::Borrowed fast-path for TEST_MATRIX points:
    let matrix_point = demo::TEST_MATRIX[0];
    let pre = matrix_point
        .precompiled_for(wgsl_tmpl::TargetDialect::Vulkan)
        .expect("TEST_MATRIX[0] must hit precompiled_for");
    assert!(matches!(pre.source, Cow::Borrowed(_)));
    assert!(std::ptr::eq(
        pre.as_str().as_ptr(),
        demo::PRECOMPILED_POINTS[0].vulkan_source.as_ptr()
    ));

    let expanded_matrix = matrix_point
        .expand_for(wgsl_tmpl::TargetDialect::WebGpu)
        .expect("TEST_MATRIX[0] expand_for must succeed");
    assert!(matches!(expanded_matrix.source, Cow::Borrowed(_)));
    assert!(std::ptr::eq(
        expanded_matrix.as_str().as_ptr(),
        demo::PRECOMPILED_POINTS[0].webgpu_source.as_ptr()
    ));

    // MSL has no pre-expanded WGSL source; precompiled_for(Msl) must return None so expand_for(Msl) lowers MSL!
    assert!(
        matrix_point
            .precompiled_for(wgsl_tmpl::TargetDialect::Msl)
            .is_none(),
        "precompiled_for(TargetDialect::Msl) must return None instead of WGSL vulkan_source"
    );

    // Non-matrix point falls back cleanly to runtime expansion (`Cow::Owned`):
    assert!(
        params
            .precompiled_for(wgsl_tmpl::TargetDialect::Vulkan)
            .is_none()
    );
    let expanded_dynamic = params
        .expand_for(wgsl_tmpl::TargetDialect::Vulkan)
        .expect("dynamic point must expand");
    assert!(matches!(expanded_dynamic.source, Cow::Owned(_)));
}
