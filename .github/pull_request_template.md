## Description

<!-- Provide a brief description of the changes introduced in this PR. -->

## Checklist

Please verify the following before requesting review:

- [ ] **Tests added / updated**: Unit and integration tests cover new functionality or bug fixes.
- [ ] **Documentation updated**: Rustdoc comments and architecture docs (`DESIGN.md`) updated if relevant.
- [ ] **No unjustified `unsafe`**: `#![forbid(unsafe_code)]` preserved in all GPU-free crates and high-level crates; any new `unsafe` in `gpu-compute`, `flm-ops`, or `flm-cpu-kernels` has a detailed `// SAFETY:` invariant comment.
- [ ] **Dependency hygiene**: Dependency scanner run if `Cargo.toml` changed; no unvetted dependencies added.
- [ ] **Send/Sync safety**: Explicit justification provided for any raw pointer wrapping or cross-thread data transfer.
- [ ] **Layering intact**: The no-GPU rule is respected (`just check-layering` passes; GPU-free crates never depend on `gpu-compute` Vulkan backends).
- [ ] **CI verified locally**: `just lint` and `just test` pass cleanly with 0 warnings.
