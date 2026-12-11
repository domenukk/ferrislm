//! Build script validating and embedding `flm-audio`'s `.tmpl.wgsl` compute shaders into
//! `$OUT_DIR/shader.rs` (included by `src/lib.rs` only when feature `gpu` is enabled).

const SHADER_DIR: &str = "shaders";
const SHADER_MODULE: &str = "shader";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    wgsl_tmpl::build_support::embed_shader_dir(SHADER_DIR, SHADER_MODULE)?;
    Ok(())
}
