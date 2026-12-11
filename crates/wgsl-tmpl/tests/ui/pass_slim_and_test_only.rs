use std::borrow::Cow;

// Generated shader bindings across all three PrecompiledPointsMode variants:
mod generated;
mod generated_slim;
mod generated_test_only;

use self::{
    generated::generated::demo as always_demo, generated_slim::generated_slim::demo as slim_demo,
    generated_test_only::generated_test_only::demo as test_only_demo,
};

fn main() {
    // 1. Slim Lazy mode (default): PRECOMPILED_POINTS is empty, precompiled_for returns None,
    //    and runtime expansion produces byte-identical WGSL to Always mode.
    assert!(slim_demo::PRECOMPILED_POINTS.is_empty());
    let slim_pt = slim_demo::TEST_MATRIX[0];
    assert!(
        slim_pt
            .precompiled_for(wgsl_tmpl::TargetDialect::Vulkan)
            .is_none()
    );
    assert!(
        slim_pt
            .precompiled_for(wgsl_tmpl::TargetDialect::WebGpu)
            .is_none()
    );

    let slim_vk = slim_pt
        .expand_for(wgsl_tmpl::TargetDialect::Vulkan)
        .expect("slim Vulkan expand must succeed");
    assert!(matches!(slim_vk.source, Cow::Owned(_)));

    let always_vk = always_demo::TEST_MATRIX[0]
        .expand_for(wgsl_tmpl::TargetDialect::Vulkan)
        .expect("always Vulkan expand must succeed");
    assert_eq!(slim_vk.as_str(), always_vk.as_str());

    let slim_wgpu = slim_pt
        .expand_for(wgsl_tmpl::TargetDialect::WebGpu)
        .expect("slim WebGpu expand must succeed");
    let always_wgpu = always_demo::TEST_MATRIX[0]
        .expand_for(wgsl_tmpl::TargetDialect::WebGpu)
        .expect("always WebGpu expand must succeed");
    assert_eq!(slim_wgpu.as_str(), always_wgpu.as_str());

    let slim_rendered =
        slim_demo::render_test_point(0).expect("slim render_test_point(0) must succeed");
    let always_rendered =
        always_demo::render_test_point(0).expect("always render_test_point(0) must succeed");
    assert_eq!(slim_rendered, always_rendered);

    // 2. TestOnly mode (compiled as non-test binary by trybuild): PRECOMPILED_POINTS is empty
    //    under #[cfg(not(test))] while runtime expansion matches Always bit-for-bit.
    assert!(test_only_demo::PRECOMPILED_POINTS.is_empty());
    let test_only_pt = test_only_demo::TEST_MATRIX[0];
    assert!(
        test_only_pt
            .precompiled_for(wgsl_tmpl::TargetDialect::Vulkan)
            .is_none()
    );
    let test_only_vk = test_only_pt
        .expand_for(wgsl_tmpl::TargetDialect::Vulkan)
        .expect("test_only Vulkan expand must succeed");
    assert_eq!(test_only_vk.as_str(), always_vk.as_str());
    let test_only_rendered =
        test_only_demo::render_test_point(0).expect("test_only render_test_point must succeed");
    assert_eq!(test_only_rendered, always_rendered);
}
