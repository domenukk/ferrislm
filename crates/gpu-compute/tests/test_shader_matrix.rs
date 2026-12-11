// verification-level: V2
//! Host-only test matrix validator for `gpu-compute` WGSL templates (`L75.A.2`).
#![cfg(test)]

use std::{fs, io::Write as _, path::Path};

use gpu_compute::{MAX_PUSH_CONSTANT_BYTES, PRODUCTION_CAPABILITIES, shader, validate_wgsl_host};
use wgsl_tmpl::TMPL_WGSL_EXTENSION;

include!(concat!(env!("OUT_DIR"), "/test_shader.rs"));

const SHADERS_DIR: &str = "shaders";
const TEST_SHADERS_DIR: &str = "tests/shaders";
const INVALID_SYNTAX_STEM: &str = "invalid_syntax";

fn count_top_level_templates(dir: &Path) -> std::io::Result<usize> {
    let entries = fs::read_dir(dir)?;
    let mut count = 0usize;
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| name.ends_with(TMPL_WGSL_EXTENSION))
        {
            count += 1;
        }
    }
    Ok(count)
}

#[test]
fn test_shader_matrix() -> Result<(), Box<dyn std::error::Error>> {
    assert!(
        PRODUCTION_CAPABILITIES.contains(naga::valid::Capabilities::SHADER_FLOAT16),
        "PRODUCTION_CAPABILITIES must include SHADER_FLOAT16"
    );
    assert!(
        !PRODUCTION_CAPABILITIES.contains(naga::valid::Capabilities::FLOAT64),
        "PRODUCTION_CAPABILITIES must not be Capabilities::all()"
    );

    let on_disk_shaders = count_top_level_templates(Path::new(SHADERS_DIR))?;
    assert_eq!(
        shader::ALL_KERNELS.len(),
        on_disk_shaders,
        "shader::ALL_KERNELS.len() must equal on-disk .tmpl.wgsl count in shaders/"
    );

    let on_disk_test_shaders = count_top_level_templates(Path::new(TEST_SHADERS_DIR))?;
    assert_eq!(
        test_shader::ALL_KERNELS.len(),
        on_disk_test_shaders,
        "test_shader::ALL_KERNELS.len() must equal on-disk .tmpl.wgsl count in tests/shaders/"
    );

    let mut total_kernels = 0usize;
    let mut total_points = 0usize;

    for kernel in shader::ALL_KERNELS {
        assert!(
            kernel.point_count > 0,
            "kernel `{}` has empty TEST_MATRIX",
            kernel.name
        );
        assert_eq!(
            kernel.bindings, kernel.point_bindings[0],
            "kernel `{}` BINDINGS must match POINT_BINDINGS[0]",
            kernel.name
        );
        assert_eq!(
            kernel.push_constant_bytes, kernel.point_push_constant_bytes[0],
            "kernel `{}` PUSH_CONSTANT_BYTES must match POINT_PUSH_CONSTANT_BYTES[0]",
            kernel.name
        );
        total_kernels += 1;
        for idx in 0..kernel.point_count {
            let wgsl = (kernel.render_point)(idx).unwrap_or_else(|err| {
                panic!("failed to expand `{}` point {idx}: {err}", kernel.name)
            });
            let reflection = validate_wgsl_host(&wgsl).unwrap_or_else(|err| {
                panic!(
                    "failed to validate `{}` point {idx} under PRODUCTION_CAPABILITIES: {err}",
                    kernel.name
                )
            });
            assert_eq!(
                reflection.bindings.as_slice(),
                kernel.point_bindings[idx],
                "kernel `{}` point {idx} reflected bindings must match generated BINDINGS",
                kernel.name
            );
            assert_eq!(
                reflection.binding_count,
                kernel.point_bindings[idx].len(),
                "kernel `{}` point {idx} binding_count must match BINDINGS.len()",
                kernel.name
            );
            let expected_push = (kernel.point_push_constant_bytes[idx] > 0)
                .then_some(kernel.point_push_constant_bytes[idx]);
            assert_eq!(
                reflection.push_constant_size, expected_push,
                "kernel `{}` point {idx} reflected push_constant_size must match generated PUSH_CONSTANT_BYTES",
                kernel.name
            );
            if let Some(push_bytes) = reflection.push_constant_size {
                assert!(
                    push_bytes > 0 && push_bytes <= MAX_PUSH_CONSTANT_BYTES && push_bytes % 4 == 0,
                    "kernel `{}` point {idx} push_constant_size {push_bytes} violates Vulkan alignment/size limits",
                    kernel.name
                );
            }
            total_points += 1;
        }
    }

    for kernel in test_shader::ALL_KERNELS {
        assert!(
            kernel.point_count > 0,
            "test kernel `{}` has empty TEST_MATRIX",
            kernel.name
        );
        total_kernels += 1;
        for idx in 0..kernel.point_count {
            let wgsl = (kernel.render_point)(idx).unwrap_or_else(|err| {
                panic!(
                    "failed to expand test kernel `{}` point {idx}: {err}",
                    kernel.name
                )
            });
            let result = validate_wgsl_host(&wgsl);
            if kernel.name == INVALID_SYNTAX_STEM {
                assert!(
                    result.is_err(),
                    "deliberate negative fixture `{INVALID_SYNTAX_STEM}` must fail host validation"
                );
            } else {
                let reflection = result.unwrap_or_else(|err| {
                    panic!(
                        "failed to validate test kernel `{}` point {idx} under PRODUCTION_CAPABILITIES: {err}",
                        kernel.name
                    )
                });
                assert_eq!(
                    reflection.bindings.as_slice(),
                    kernel.point_bindings[idx],
                    "test kernel `{}` point {idx} reflected bindings must match generated BINDINGS",
                    kernel.name
                );
                let expected_push = (kernel.point_push_constant_bytes[idx] > 0)
                    .then_some(kernel.point_push_constant_bytes[idx]);
                assert_eq!(
                    reflection.push_constant_size, expected_push,
                    "test kernel `{}` point {idx} reflected push_constant_size must match generated PUSH_CONSTANT_BYTES",
                    kernel.name
                );
                if let Some(push_bytes) = reflection.push_constant_size {
                    assert!(
                        push_bytes > 0
                            && push_bytes <= MAX_PUSH_CONSTANT_BYTES
                            && push_bytes % 4 == 0,
                        "test kernel `{}` point {idx} push_constant_size {push_bytes} violates limits",
                        kernel.name
                    );
                }
            }
            total_points += 1;
        }
    }

    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "validated {total_kernels} kernels x {total_points} points"
    )?;
    Ok(())
}
