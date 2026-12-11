//! Build script for `flm-web` (`L67.5.3`: WGSL compute shaders live in `gpu-compute` and `flm-ops`).

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
}
