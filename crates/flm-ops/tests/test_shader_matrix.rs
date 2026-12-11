// verification-level: V2
//! Host-only test matrix validator for `flm-ops` WGSL templates (`L75.A.2`).
#![cfg(test)]

use std::{fs, io::Write as _, path::Path};

use flm_ops::shader;
use gpu_compute::{MAX_PUSH_CONSTANT_BYTES, PRODUCTION_CAPABILITIES, validate_wgsl_host};
use wgsl_tmpl::{SourceName, classify_source_name};

const SHADERS_DIR: &str = "shaders";

fn count_top_level_templates(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut count = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| matches!(classify_source_name(name), SourceName::Template(_)))
        {
            count += 1;
        }
    }
    count
}

#[test]
fn test_shader_matrix() {
    assert!(
        PRODUCTION_CAPABILITIES.contains(naga::valid::Capabilities::SHADER_FLOAT16),
        "PRODUCTION_CAPABILITIES must include SHADER_FLOAT16"
    );
    assert!(
        !PRODUCTION_CAPABILITIES.contains(naga::valid::Capabilities::FLOAT64),
        "PRODUCTION_CAPABILITIES must not be Capabilities::all()"
    );

    let on_disk_shaders = count_top_level_templates(Path::new(SHADERS_DIR));
    assert_eq!(
        shader::ALL_KERNELS.len(),
        on_disk_shaders,
        "shader::ALL_KERNELS.len() must equal on-disk .tmpl.wgsl count in shaders/"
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
        let is_wgsl = Path::new(SHADERS_DIR)
            .join(format!("{}.tmpl.wgsl", kernel.name))
            .is_file();
        total_kernels += 1;
        for idx in 0..kernel.point_count {
            let source = (kernel.render_point)(idx).unwrap_or_else(|err| {
                panic!("failed to expand `{}` point {idx}: {err}", kernel.name)
            });
            if !is_wgsl {
                assert!(
                    !source.is_empty(),
                    "non-WGSL template `{}` point {idx} rendered empty",
                    kernel.name
                );
                total_points += 1;
                continue;
            }
            let reflection = validate_wgsl_host(&source).unwrap_or_else(|err| {
                panic!(
                    "failed to validate `{}` point {idx} under PRODUCTION_CAPABILITIES: {err}",
                    kernel.name
                )
            });
            assert!(
                !reflection.entry_points.is_empty(),
                "kernel `{}` point {idx} must declare at least one compute entry point",
                kernel.name
            );
            assert!(
                reflection.binding_count > 0,
                "kernel `{}` point {idx} must declare at least one resource binding",
                kernel.name
            );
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
            let reflected_push_bytes = match reflection.push_constant_size.as_ref() {
                Some(&val) => val,
                None => 0,
            };
            assert_eq!(
                reflected_push_bytes, kernel.point_push_constant_bytes[idx],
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

    let mut out = std::io::stdout().lock();
    assert!(
        writeln!(
            out,
            "validated {total_kernels} kernels x {total_points} points"
        )
        .is_ok()
    );
}
