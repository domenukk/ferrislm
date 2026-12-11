# Changelog

All notable changes to `gpu-compute-derive` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-01

### Added

- `#[derive(ShaderType)]` procedural macro generating `gpu_compute::layout::ShaderType` for `#[repr(C)]` structs with named fields, querying field offsets via `core::mem::offset_of!`, struct size via `core::mem::size_of`, and alignment via `core::mem::align_of`.
- `#[shader_type(crate = ...)]` attribute to override the default `::gpu_compute` crate path when re-exported.
- Compile-time non-zero-size assertion rejecting zero-sized structs (such as `[f32; 0]` array fields).
- `#[automatically_derived]` on generated `impl ShaderType` blocks.
- Dedicated `LICENSE-MIT` and `LICENSE-APACHE` files inside the crate package.

### Changed

- Narrowed `syn` dependency from `features = ["full"]` to default features.
- Marked the `README.md` example `rust,ignore` and removed unused `gpu-compute` and `bytemuck` `[dev-dependencies]` so standalone unpacked crate verification avoids cyclic dependencies.
