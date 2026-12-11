# Contributing to ferrisLM

Thanks for contributing to `ferrisLM` (`flm`). Read [`AGENTS.md`](./AGENTS.md) for the repository's engineering rules, [`DESIGN.md`](./DESIGN.md) for architecture specifications, and [`docs/ci.md`](./docs/ci.md) for details on every CI gate.

## Prerequisites

- **Rust `1.100.0+`** (pinned via [`rust-toolchain.toml`](./rust-toolchain.toml), with `rustfmt`, `clippy`, `rust-src`, `aarch64-linux-android`, and `wasm32-unknown-unknown`).
- **[`just`](https://github.com/casey/just)** command runner and **Python `3.12+`** for build and verification gates in [`scripts/`](./scripts).
- **Flutter `stable`** (`flutter: '>=3.24.0'`, Dart `sdk: '>=3.5.0 <4.0.0'` per [`app/pubspec.yaml`](./app/pubspec.yaml); current `Flutter stable` recommended for Android Gradle `8.14.4` and AGP `8.11.1`) when working on [`app/`](./app) or [`crates/flm-ffi`](./crates/flm-ffi) (`flutter_rust_bridge` pinned to `2.13.0`).
- **`wasm-pack`** and headless **Chrome / Chromium** when running browser WebAssembly + OPFS integration tests ([`crates/flm-web`](./crates/flm-web)).
- **Vulkan ICD**: On Linux hosts without a physical GPU, install Mesa Lavapipe (`mesa-vulkan-drivers`, `libvulkan1`) so Vulkan shader and parity tests execute against `lvp_icd`.

## Common Commands

```bash
# Format Rust, Dart, TOML, JSON, Kotlin, Markdown, and justfile
just fmt

# Run all static checks (clippy -D warnings, rustdoc, flutter analyze, WGSL, layering, hygiene)
just lint

# Run Rust workspace tests (cap concurrency on shared hosts: cargo test -j 4 -- --test-threads=4)
just test

# Run Rust workspace tests against Vulkan / Mesa Lavapipe
FLM_REQUIRE_GPU=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json cargo test --workspace -j 4 -- --test-threads=2

# Run Flutter widget, unit, and golden tests
just app-test

# Run headless Chrome WebAssembly + WebGPU + OPFS integration tests
just test-web

# Verify crates.io topological dependency waves and unpacked .crate builds (offline, no publish)
just release-plan
just release-check
```

Platform build verification:

```bash
cargo build --release -p flm-cli --bin flm   # CLI & server binary
just build-desktop                           # Native Linux / macOS / Windows desktop bundle
just android-debug-apk                       # Android arm64 debug APK (16 KiB ELF page-aligned)
just ios-sim-build                           # Unsigned iOS Simulator bundle (macOS + Xcode)
just pack-web                                # Static landing page + Flutter WebGPU bundle (dist/web/)
```

> [!NOTE]
> Android release builds (`just android-apk`, `just android-aab`) leave the output unsigned unless `key.properties` in [`app/android/`](./app/android) or `FLM_ANDROID_KEYSTORE_*` environment variables are configured. Pass `-PflmAllowDebugSigning=true` only when testing local release builds on a development device.

## Coding & Pull Request Standards

Every pull request must satisfy the repository gates enforced by `just lint` and [`.github/workflows/ci.yml`](./.github/workflows/ci.yml) (see [`AGENTS.md`](./AGENTS.md) for the full list):

1. **Zero lint suppressions**: `#[allow(...)]`, `Cargo.toml` lint overrides, and baseline allowlists are banned. Fix compiler, Clippy, Dart, and Kotlin diagnostics at the source (`python3 scripts/check_no_allows.py`, `python3 scripts/lint_hygiene.py`).
2. **Strong typing & explicit error handling**: Never use `unwrap`, `expect`, `panic!`, `todo!`, or `unimplemented!` in library crates. Never discard results or errors (`let _ =`, `Err(_)`, `.ok()`, `.unwrap_or_default()`, `catch (_)`), and never construct production JSON payloads with `serde_json::json!` (`#[derive(Serialize, Deserialize)]` and `#[llm_tool]` / `ToolSpec::from_schema` only).
3. **File and function modularity**: Every source and documentation file must stay strictly below `1200` lines (`python3 scripts/check_file_lengths.py`; keep edits `<= 1190` lines before running `just fmt`). Split complex functions instead of suppressing complexity lints.
4. **Externalized shaders & prompts**: WGSL shaders live in `shaders/*.tmpl.wgsl` (`wgsl-tmpl`) and prompts live in `prompts/*.tmpl.md` (`md-tmpl`), never inline in `.rs` files. Every GPU kernel ships with a CPU reference implementation and parity test.
5. **Real-target tests & hardware honesty**: Every behavior change ships with a test that fails before the fix and passes after it on the target surface. Never commit machine-specific paths (`python3 scripts/check_no_abs_paths.py`), placeholder digests, or unmeasured hardware benchmark figures (`python3 scripts/check_fabrication.py`).
6. **Documentation & citation integrity**: Relative Markdown links, inline repository paths, and `DESIGN.md` / `docs/*.md` section citations are mechanically checked by `python3 scripts/check_docs.py` and `python3 scripts/check_citations.py`.

## License

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in `ferrisLM` shall be dual-licensed under the [Apache License, Version 2.0](./LICENSE-APACHE) and the [MIT License](./LICENSE-MIT), without any additional terms or conditions.
