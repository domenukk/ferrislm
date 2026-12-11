// verification-level: V5
//! UI tests for wgsl-tmpl verifying that the typed builder rejects bad params at compile time.
#![cfg(test)]

use std::path::Path;

use wgsl_tmpl::build_support::{EmbedConfig, PrecompiledPointsMode};

#[test]
fn ui_tests() {
    let out_dir = Path::new("tests/ui");
    wgsl_tmpl::build_support::embed_shader_dir_to_with_config(
        "tests/ui_shaders",
        "generated",
        out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::Always),
    )
    .unwrap();
    wgsl_tmpl::build_support::embed_shader_dir_to("tests/ui_shaders", "generated_slim", out_dir)
        .unwrap();
    wgsl_tmpl::build_support::embed_shader_dir_to_with_config(
        "tests/ui_shaders",
        "generated_test_only",
        out_dir,
        EmbedConfig::with_precompiled_points(PrecompiledPointsMode::TestOnly),
    )
    .unwrap();

    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass_*.rs");
    t.compile_fail("tests/ui/fail_*.rs");
}
