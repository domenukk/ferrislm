//! Validates every WGSL template in the crate and generates the typed modules that embed them.
//!
//! Two directories, two generated modules:
//!
//! - `shaders/` holds the crate's own kernels, used by the examples. Reachable as
//!   `shader::saxpy::Params`.
//! - `tests/shaders/` holds fixtures that exist to probe runtime behaviour — layout
//!   rules, entry point selection, subgroup support. Reachable in integration tests via
//!   `include!(concat!(env!("OUT_DIR"), "/test_shader.rs"))`.
//!
//! Both are parsed with the same engine that expands them at runtime, so a malformed
//! directive fails `cargo build` rather than waiting for someone to run a GPU test.

/// The crate's own shaders, used by examples and doc tests.
const SHADER_DIR: &str = "shaders";
/// Module generated for [`SHADER_DIR`].
const SHADER_MODULE: &str = "shader";

/// Fixtures that exist only to exercise the runtime.
const TEST_SHADER_DIR: &str = "tests/shaders";
/// Module generated for [`TEST_SHADER_DIR`].
const TEST_SHADER_MODULE: &str = "test_shader";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    wgsl_tmpl::build_support::embed_shader_dir(SHADER_DIR, SHADER_MODULE)?;
    wgsl_tmpl::build_support::embed_shader_dir(TEST_SHADER_DIR, TEST_SHADER_MODULE)?;
    Ok(())
}
