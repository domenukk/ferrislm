// verification-level: V2
//! Positive and negative tests for the `L188.L` cross-validator W3C WGSL, SPIR-V, uniformity,
//! §14.4.4 uniform layout, and static-quality conformance auditor.

#![cfg(all(
    test,
    feature = "wgsl",
    feature = "spirv-compile",
    not(target_arch = "wasm32")
))]
#![forbid(unsafe_code)]

use std::{fs, path::Path};

use gpu_compute::wgsl_conformance::{
    STANDARD_STORAGE_BINDINGS_LIMIT, STRICT_WEBGPU_CAPABILITIES, WgslConformanceConfig,
    audit_directories, audit_directory, audit_webgpu_wgsl_source,
};
use naga::valid::Capabilities;
use tempfile::TempDir;

const L188L_FIXTURES_WGSL: &str = include_str!("fixtures/l188l_cases.txt");
const CASE_HEADER_PREFIX: &str = "// === CASE: ";
const CASE_HEADER_SUFFIX: &str = " ===";

fn fixture(name: &str) -> &'static str {
    let marker = format!("{CASE_HEADER_PREFIX}{name}{CASE_HEADER_SUFFIX}");
    let Some(start_line) = L188L_FIXTURES_WGSL.find(&marker) else {
        assert_eq!(name, "", "missing WGSL fixture case `{name}`");
        return "";
    };
    let after_marker = L188L_FIXTURES_WGSL.get(start_line..).unwrap_or("");
    let body_start = after_marker
        .find('\n')
        .map_or(L188L_FIXTURES_WGSL.len(), |n| start_line + n + 1);
    let rest = L188L_FIXTURES_WGSL.get(body_start..).unwrap_or("");
    let body_end = rest.find(CASE_HEADER_PREFIX).unwrap_or(rest.len());
    rest.get(..body_end).unwrap_or("").trim()
}

#[test]
fn strict_webgpu_capabilities_strip_immediates() {
    assert!(
        !STRICT_WEBGPU_CAPABILITIES.contains(Capabilities::IMMEDIATES),
        "WebGPU strict validation must strip Capabilities::IMMEDIATES"
    );
    assert!(
        STRICT_WEBGPU_CAPABILITIES.contains(Capabilities::SHADER_FLOAT16),
        "WebGPU strict validation should retain W3C shader-f16"
    );
    assert!(
        STRICT_WEBGPU_CAPABILITIES.contains(Capabilities::SUBGROUP),
        "WebGPU strict validation should retain W3C subgroups"
    );
}

#[test]
fn valid_webgpu_shader_passes_all_conformance_checks() {
    let res = audit_webgpu_wgsl_source(
        "valid_webgpu",
        fixture("valid_webgpu"),
        STANDARD_STORAGE_BINDINGS_LIMIT,
    );
    assert!(res.is_ok(), "expected valid shader to pass, got: {res:?}");
}

#[test]
fn rejects_push_constant_or_immediate_leak_in_webgpu() {
    let leaked = fixture("leaked_pc");
    let errs = audit_webgpu_wgsl_source("leaked_pc", leaked, STANDARD_STORAGE_BINDINGS_LIMIT)
        .expect_err("var<push_constant> must be rejected in WebGpu output");
    assert!(
        errs.iter().any(|m| m.contains("var<push_constant>")),
        "unexpected errors: {errs:?}"
    );

    let immediate = leaked.replace("var<push_constant>", "var<immediate>");
    let errs_imm =
        audit_webgpu_wgsl_source("leaked_imm", &immediate, STANDARD_STORAGE_BINDINGS_LIMIT)
            .expect_err("var<immediate> must be rejected in WebGpu output");
    assert!(
        errs_imm.iter().any(|m| m.contains("var<immediate>")),
        "unexpected errors: {errs_imm:?}"
    );
}

#[test]
fn rejects_non_uniform_workgroup_barrier_and_subgroup_op() {
    let errs = audit_webgpu_wgsl_source(
        "bad_barrier",
        fixture("bad_barrier"),
        STANDARD_STORAGE_BINDINGS_LIMIT,
    )
    .expect_err("non-uniform workgroupBarrier must fail W3C §14.7 audit");
    assert!(
        errs.iter().any(|m| m.contains("§14.7")),
        "expected §14.7 diagnostic, got: {errs:?}"
    );

    let errs_sg =
        audit_webgpu_wgsl_source("bad_sg", fixture("bad_sg"), STANDARD_STORAGE_BINDINGS_LIMIT)
            .expect_err("subgroupAdd after non-uniform early return must fail W3C §14.7 audit");
    assert!(
        errs_sg.iter().any(|m| m.contains("§14.7")),
        "expected §14.7 diagnostic, got: {errs_sg:?}"
    );
}

#[test]
fn rejects_interprocedural_non_uniform_barrier_via_helper_argument() {
    let errs = audit_webgpu_wgsl_source(
        "helper_bad",
        fixture("helper_bad"),
        STANDARD_STORAGE_BINDINGS_LIMIT,
    )
    .expect_err("interprocedural non-uniform barrier in helper must fail W3C §14.7 audit");
    assert!(
        errs.iter()
            .any(|m| m.contains("helper_sync") && m.contains("§14.7")),
        "expected helper §14.7 diagnostic, got: {errs:?}"
    );
}

#[test]
fn rejects_uniform_array_without_16_byte_stride_and_oversized_workgroup() {
    let errs_u = audit_webgpu_wgsl_source(
        "bad_uniform",
        fixture("bad_uniform"),
        STANDARD_STORAGE_BINDINGS_LIMIT,
    )
    .expect_err("uniform array<f32, 4> must fail W3C §14.4.4 16-byte stride check");
    assert!(
        errs_u
            .iter()
            .any(|m| m.contains("16") || m.contains("stride") || m.contains("Uniform")),
        "expected §14.4.4 uniform layout diagnostic, got: {errs_u:?}"
    );

    let errs_wg =
        audit_webgpu_wgsl_source("bad_wg", fixture("bad_wg"), STANDARD_STORAGE_BINDINGS_LIMIT)
            .expect_err("workgroup size 512 must exceed WebGPU default 256 limit");
    assert!(
        errs_wg.iter().any(|m| m.contains("256")),
        "expected 256-invocation limit diagnostic, got: {errs_wg:?}"
    );
}

#[test]
fn rejects_workgroup_shared_memory_read_write_without_barrier() {
    let errs = audit_webgpu_wgsl_source(
        "missing_barrier",
        fixture("missing_barrier"),
        STANDARD_STORAGE_BINDINGS_LIMIT,
    )
    .expect_err("workgroup-address-space read+write without workgroupBarrier must fail");
    assert!(
        errs.iter().any(|m| m.contains("workgroupBarrier")),
        "expected missing workgroupBarrier diagnostic, got: {errs:?}"
    );
}

#[test]
fn rejects_parameterized_template_missing_test_matrix_and_raw_i32_min()
-> Result<(), Box<dyn std::error::Error>> {
    let tmp = TempDir::new()?;
    let tmpl_path = tmp.path().join("no_matrix.tmpl.wgsl");
    fs::write(&tmpl_path, fixture("no_matrix"))?;
    let report = audit_directory(tmp.path(), &WgslConformanceConfig::default())?;
    assert!(
        !report.is_clean(),
        "parameterized template without test-matrix must fail conformance"
    );
    assert!(
        report.failures.iter().any(|m| m.contains("test-matrix:")),
        "expected test-matrix diagnostic, got: {:?}",
        report.failures
    );

    let errs_min = audit_webgpu_wgsl_source(
        "raw_min",
        fixture("raw_min"),
        STANDARD_STORAGE_BINDINGS_LIMIT,
    )
    .expect_err("raw -2147483648i must be rejected per W3C §6.1.3");
    assert!(
        errs_min.iter().any(|m| m.contains("-2147483648i")),
        "expected §6.1.3 diagnostic, got: {errs_min:?}"
    );
    Ok(())
}

#[test]
fn gpu_compute_builtin_and_test_shaders_pass_full_l188l_conformance()
-> Result<(), Box<dyn std::error::Error>> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dirs = vec![manifest.join("shaders"), manifest.join("tests/shaders")];
    let mut cfg = WgslConformanceConfig::default();
    cfg.expect_invalid_stems.insert("invalid_syntax".to_owned());

    let report = audit_directories(&dirs, &cfg)?;
    assert!(
        report.is_clean(),
        "gpu-compute shaders failed L188.L conformance: {:?}",
        report.failures
    );
    assert!(
        report.kernels >= 10,
        "expected at least 10 kernels across shaders + tests/shaders, saw {}",
        report.kernels
    );
    assert_eq!(
        report.webgpu_naga_strict_ok, report.spirv_emitted_ok,
        "every valid point must pass both strict WebGPU and SPIR-V emission"
    );
    assert_eq!(
        report.spirv_layout_audited_ok, report.spirv_emitted_ok,
        "every emitted SPIR-V module must pass VUID-StandaloneSpirv-None-10684 layout audit"
    );
    assert_eq!(
        report.uniformity_audited, report.webgpu_naga_strict_ok,
        "every valid point must complete §14.7 uniformity audit"
    );
    Ok(())
}

#[test]
fn rejects_nested_non_uniform_early_return_before_workgroup_barrier() {
    let case_names = [
        "nested_exit",
        "reversed_if_exit",
        "scoped_block_exit",
        "loop_break_before_barrier",
        "loop_return_before_post_barrier",
        "control_flow_local_and_atomic_taint",
        "subgroup_id_workgroup_barrier",
    ];
    for name in case_names {
        let errs = audit_webgpu_wgsl_source(name, fixture(name), STANDARD_STORAGE_BINDINGS_LIMIT)
            .expect_err("non-uniform barrier must fail §14.7");
        assert!(
            errs.iter().any(|m| m.contains("§14.7")),
            "{name}: expected §14.7 diagnostic, got: {errs:?}"
        );
    }
}
