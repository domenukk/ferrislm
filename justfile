# Justfile for ferrisLM
#
# `just lint` mirrors the CI "fast-fail" job (.github/workflows/ci.yml) so that a
# green local run means a green CI lint stage.

set windows-shell := ["bash.exe", "-c"]

# Resolve default Python and Flutter executable names portably across POSIX and Windows

python := if os_family() == "windows" { "python" } else { "python3" }
flutter := if os_family() == "windows" { "flutter.bat" } else { "flutter" }

default: lint

# Build workspace binaries and libraries (e.g. `just build`, `just build --release`, `just build -p flm-cli`).
build *args="--workspace":
    cargo build {{ args }}

# Build all workspace binaries and libraries with --release optimization.
build-release *args="--workspace":
    cargo build --release {{ args }}

# Fast optimized desktop build without LTO (`--profile release-fast`, avoids single-worker thin-LTO link bottleneck).
build-release-fast *args="-p flm-cli":
    cargo build --profile release-fast {{ args }}

# Run every lint gate CI enforces: formatting, clippy, docs, layering, suppressions, WGSL, descriptors, workgroups, file lengths, absolute paths, doc integrity, generated sources, UI coverage, hygiene, FRB, Flutter, Kotlin, TOML, JSON, Markdown, design coverage, citations, fabrication, and goldens.
lint: check-no-source-includes check-entrypoint-wiring check-dependencies fmt-check check-naming flutter-fmt-check flutter-lint lint-kotlin clippy doc shellcheck check-layering check-wasm check-no-allows check-no-manual-tool-schemas check-wgsl-conformance check-no-inline-wgsl check-no-inline-prompts check-shader-duplication check-descriptors check-workgroup-size check-workgroup-limits check-file-lengths check-no-abs-paths check-docs check-generated check-ui-coverage check-hygiene check-frb lint-toml lint-json lint-md check-design-coverage check-citations check-fabrication check-goldens check-gguf-type-coverage check-verification-levels check-op-matrix-coverage
    @echo "=== All lint gates passed ==="

fmt-check: fmt-toml-check fmt-json-check fmt-md-check fmt-justfile-check
    {{ python }} scripts/cargo_fmt.py -- --check

# Run clippy with strict warnings across the workspace.
clippy:
    cargo clippy --workspace --all-targets --all-features -j 4 -- -D warnings

# Type-check the workspace without building artifacts, enforcing golden/fixture integrity.
check *args="--workspace": check-goldens
    cargo check -j 4 {{ args }}

# Build docs with warnings denied (catches broken intra-doc links).
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps -j 4

# Enforce the no-GPU rule: GPU-free crates must not enable gpu-compute's vulkan feature.
check-layering:
    {{ python }} scripts/check_layering.py

# Cross-compile gate for WebAssembly (wasm32-unknown-unknown) with WebGPU backend (L67.0.8).
# `docs/design/browser_e2e.md` §3.3 pairs the cross-compile with the layering assertions, so a
# green `just check-wasm` means both "it builds for the browser" and "it stayed portable".

# Uses target/wasm-build (shared with build-web/test-web) so it never blocks host cargo runs.
# Requires: `rustup target add wasm32-unknown-unknown` (Android cross-builds require `rustup target add aarch64-linux-android`).
check-wasm: check-layering
    CARGO_TARGET_DIR=target/wasm-build cargo check -j 4 --target wasm32-unknown-unknown -p gpu-compute -p flm-common -p flm-quant -p flm-safetensors -p flm-tokenizer -p flm-ops -p flm-stream -p flm-model -p flm-engine -p flm-train -p flm-get -p flm-agent -p flm-chat -p flm-web --no-default-features --features wgpu

# Cross-compile gate for Windows using the GNU ABI (mingw-w64), runnable from Linux.
# CI additionally compiles the MSVC ABI natively on a windows-latest runner; this recipe is the

# fast local pre-flight. Requires: rustup target add x86_64-pc-windows-gnu, and mingw-w64.
check-windows:
    CARGO_TARGET_DIR=target/windows-build cargo check --workspace --target x86_64-pc-windows-gnu

# Enforce AGENTS.md §5: no `allow` at any scope; `#[expect]` must be item-scoped and carry a reason.
check-no-allows:
    {{ python }} scripts/check_no_allows.py

# Validate that WGSL files adhere to template syntax rules (wgsl_tmpl::validate_source).
check-wgsl:
    cargo run -q -p wgsl-tmpl --example lint_shaders -- crates/flm-ops/shaders crates/gpu-compute/shaders crates/gpu-compute/tests/shaders

# Cross-validator W3C WGSL, SPIR-V, uniformity, §14.4.4 layout, and MSL spec-conformance audit (L188.L).
check-wgsl-conformance *args="":
    {{ python }} scripts/check_wgsl_conformance.py {{ args }}

# Enforce AGENTS.md §9: no WGSL inside .rs files — every shader is a file in a shaders/ directory.
check-no-inline-wgsl args="":
    {{ python }} scripts/check_no_inline_wgsl.py

# Enforce AGENTS.md §0 Rule 19: shared WGSL is a //!include fragment, not a copy-paste. Ratchets downward.
check-shader-duplication:
    {{ python }} scripts/check_shader_duplication.py

# Validate that no kernel binds more than 8 descriptors (MoltenVK slot limit).
check-descriptors:
    {{ python }} scripts/check_descriptor_count.py

# Validate that no kernel declares more than 256 invocations per workgroup (WebGPU limit).
check-workgroup-size:
    {{ python }} scripts/check_workgroup_size.py

# Validate WORKGROUP_SIZE_KEY limits in Rust sources.
check-workgroup-limits:
    {{ python }} scripts/check_workgroup_limits.py

# Enforce AGENTS.md §0 Rule 14: no source file exceeds 1200 lines.
check-file-lengths:
    {{ python }} scripts/check_file_lengths.py

# Enforce AGENTS.md §4: ban absolute and machine-specific paths across code, scripts, configs, CI, and docs.
check-no-abs-paths:
    {{ python }} scripts/check_no_abs_paths.py

# Enforce AGENTS.md documentation integrity: relative links, crate parity, script/gate parity.
check-docs:
    {{ python }} scripts/check_docs.py

# Audit inline stringly-typed literals across production sources.
check-inline-strings *args="--summary":
    {{ python }} scripts/check_inline_strings.py {{ args }}

# Verify generated Dart and compiled landing TypeScript sources match their generators.
check-generated:
    {{ python }} scripts/check_generated.py

# Supply-chain / license audit. Requires cargo-deny (`cargo install cargo-deny`).
deny:
    cargo deny check

# Print the 12-wave topological crates.io publish order and audit all 32 publishable crate manifests.
release-plan:
    {{ python }} scripts/release_crates.py --plan

# Package all 32 publishable workspace crates and compile the unpacked .crate tarballs in an isolated staging workspace.
release-check:
    {{ python }} scripts/release_crates.py --check-unpacked

# Run cargo publish --dry-run across all 12 topological waves.
release-dry-run:
    {{ python }} scripts/release_crates.py --dry-run

# Publish workspace crates to crates.io step by step in topological wave order, cleaning staging artifacts between crates to avoid running out of disk space (e.g. `just publish`, `just publish --dry-run`, `just publish --wave 0`, `just publish --from-wave 3`, `just publish --crate flm-common`, `just publish --no-verify`).
publish *args="":
    {{ python }} scripts/publish_crates.py {{ args }}

# Clean repo-local Gradle daemons and Android build artifacts (never deletes global ~/.gradle/caches).
clean-gradle:
    {{ python }} scripts/dev_tasks.py clean-gradle

# Clean build artifacts across Rust, Dart/Flutter, Android, iOS, macOS, Windows, Linux, and Web (including Gradle cache).
clean: clean-gradle
    {{ python }} scripts/dev_tasks.py clean

# Format all Rust code, Dart code, TOML, JSON, and Markdown files in the workspace.
fmt: flutter-fmt fmt-toml fmt-json fmt-md fmt-kotlin fmt-justfile
    {{ python }} scripts/cargo_fmt.py

# Format the Justfile itself using just's built-in formatter.
fmt-justfile:
    {{ python }} scripts/dev_tasks.py fmt-justfile

# Check Justfile formatting without rewriting files.
fmt-justfile-check:
    {{ python }} scripts/dev_tasks.py fmt-justfile --check

# Format all TOML files in the repository.
fmt-toml:
    {{ python }} scripts/dev_tasks.py fmt-toml

# Check TOML formatting without rewriting files.
fmt-toml-check:
    {{ python }} scripts/dev_tasks.py fmt-toml --check

# Validate TOML document syntax without network access.
lint-toml:
    {{ python }} scripts/dev_tasks.py lint-toml

# Format all JSON files in the repository.
fmt-json:
    {{ python }} scripts/dev_tasks.py fmt-json

# Check JSON formatting without rewriting files.
fmt-json-check:
    {{ python }} scripts/dev_tasks.py fmt-json --check

# Validate JSON files across the repository.
lint-json: fmt-json-check
    {{ python }} scripts/dev_tasks.py lint-json

# Format all Markdown files in the repository.
fmt-md:
    {{ python }} scripts/dev_tasks.py fmt-md

# Check Markdown formatting without rewriting files.
fmt-md-check:
    {{ python }} scripts/dev_tasks.py fmt-md --check

# Lint Markdown files for syntax and structure.
lint-md:
    {{ python }} scripts/dev_tasks.py lint-md

# Run the test suite across the workspace (or pass specific targets/packages).
test *args="--workspace":
    cargo test {{ args }}

# Run test suite with cargo-nextest (per-process isolation for GPU tests).
nextest *args="--workspace":
    cargo nextest run {{ args }}

# Run GPU-gated tests with FLM_REQUIRE_GPU=1 across the workspace.
test-gpu *args="--workspace":
    FLM_REQUIRE_GPU=1 cargo test {{ args }}

# Build the flm-web WASM Dedicated Worker bundle into app/web/pkg/ (L67.7.1).
build-web:
    {{ python }} scripts/build_web_worker.py

# Build both the flm-web WASM Worker bundle and the Flutter Web application (L67.7.1).
build-web-app *args="":
    {{ python }} scripts/dev_tasks.py build-web-app -- {{ args }}

# Alias for `just build-web-app`: build the WASM Worker bundle and Flutter Web application.
web-build *args="": (build-web-app args)

# Mirror landing/ into app/web/landing/ so `flutter build web` ships the landing page next to the web app.
sync-landing:
    {{ python }} scripts/dev_tasks.py sync-landing

# Build and package a self-contained static GitHub Pages bundle (frontpage at dist/web/index.html + Flutter WebGPU app at dist/web/app/ + dist/web/.nojekyll + dist/ferrislm-web-bundle.zip).
pack-web *args="":
    {{ python }} scripts/dev_tasks.py pack-web -- {{ args }}

# Alias for `just pack-web`: build the GitHub Pages site + downloadable bundle into dist/web/.
pages *args="": (pack-web args)

# Serve the packaged static web bundle (dist/web/) locally on port 8080 (or `just serve-packed-web 9000`).
serve-packed-web port="8080":
    {{ python }} -m http.server {{ port }} --directory dist/web

# Serve the built Flutter Web application and HuggingFace ranged test endpoints on port 8085 (L67.7.1).
serve-web:
    {{ python }} scripts/ranged_test_server.py 8085

# Run browser WebAssembly integration tests in headless Chrome with real OPFS (L21.30, L21.31).
test-web:
    {{ python }} scripts/test_web.py

# Run deterministic tiny-fixture browser WebAssembly tests with per-target .wasm pruning (mirrors CI).
test-web-ci:
    {{ python }} scripts/test_web.py --ci

# Run disk-bounded Cargo tests crate-by-crate, pruning linked test binaries after each batch (mirrors CI).
test-ci *args="--workspace --targets lib-bins":
    {{ python }} scripts/run_ci_cargo_tests.py {{ args }}

# Run Playwright end-to-end browser tests against Flutter Web UI.
test-web-e2e *args="":
    cd tests/web_e2e && npx playwright test {{ args }}

# Run full-surface L40 acceptance test matrix across CLI, Class-S Perf, UI, Android 16K, Browser Wasm, Hub Downloads, Remote APIs, Agentic Security, and Offline mode (TODO L40.1).
acceptance *args="":
    {{ python }} scripts/run_acceptance_matrix.py {{ args }}

# Run Criterion microbenchmarks across workspace (L10.12).
bench *args="--workspace":
    cargo bench {{ args }}

# Run the CLI benchmark harness / baseline diff.
bench-cli *args="":
    cargo run -p flm-cli -- bench {{ args }}

# Run the layer-by-layer parity verification harness against a reference golden trace.
verify *args="":
    cargo run -p flm-cli -- verify {{ args }}

# Run AST & regex lint hygiene checks (no silent error discards, no long files, etc.).
check-hygiene:
    {{ python }} ./scripts/lint_hygiene.py

# Enforce Flutter Rust Bridge generated code and version parity.
check-frb:
    {{ python }} scripts/check_frb_generated.py

# Enforce L18 UI feature scenario verification coverage (L19.18).
check-ui-coverage:
    {{ python }} scripts/check_ui_coverage.py

# Ensure native libflm_ffi for the host is up to date; rebuilds if missing, older than Rust/WGSL sources, or FLM_FORCE_RUST_BUILD=1.
ensure-host-ffi:
    {{ python }} scripts/build_native_ffi.py --profile release --platform host --ensure

# Run Flutter desktop app locally (L19.9).
app-run *args="": ensure-host-ffi
    {{ python }} scripts/dev_tasks.py app-run -- {{ args }}

# Build native Flutter desktop application for the current host OS (Windows, macOS, or Linux).
build-desktop *args="": ensure-host-ffi
    {{ python }} scripts/dev_tasks.py build-desktop -- {{ args }}

# Build native libflm_ffi.so for Linux desktop (staged to app/build/native/libflm_ffi.so).
linux-ffi:
    {{ python }} scripts/build_native_ffi.py --profile release --platform linux

# Build the Linux desktop Flutter application bundle (app/build/linux/x64/release/bundle/).
linux-build *args="": linux-ffi
    cd app && {{ flutter }} build linux --release {{ args }}

# Locate or auto-download the official universal macOS libMoltenVK.dylib into ~/.cache/flm/moltenvk/ and app/build/native/.
macos-moltenvk:
    {{ python }} scripts/build_native_ffi.py --platform macos --fetch-moltenvk

# Build native libflm_ffi.dylib (and stage libMoltenVK.dylib) for macOS desktop (staged to app/build/native/).
macos-ffi:
    {{ python }} scripts/build_native_ffi.py --profile release --platform macos

# Build the macOS desktop Flutter application bundle (app/build/macos/Build/Products/Release/).
macos-build *args="": macos-ffi
    cd app && FLM_SKIP_XCODE_RUST_BUILD=1 {{ flutter }} build macos --release {{ args }}

# Build or cross-compile flm_ffi.dll for Windows desktop (default on Linux/macOS: x86_64-pc-windows-gnu).
windows-ffi target="":
    {{ python }} scripts/build_native_ffi.py --profile release --platform windows {{ if target != "" { "--target " + target } else { "" } }}

# Build the Windows desktop Flutter application bundle (app/build/windows/x64/runner/Release/).
windows-build *args="": windows-ffi
    cd app && {{ flutter }} build windows --release {{ args }}

# Run Flutter web app locally in Chrome (L19.9).
app-web *args="":
    cd app && {{ flutter }} run -d chrome {{ args }}

# Regenerate Flutter Rust Bridge bindings and freezed data classes (L19.9).
app-gen:
    {{ python }} scripts/check_frb_generated.py

# Run the Flutter test suite including golden tests (L19.9).
app-test *args="":
    cd app && {{ flutter }} test --concurrency=4 {{ args }}

# Run Dart analysis and formatting checks for the app (L19.9).
app-lint:
    {{ python }} scripts/dev_tasks.py app-lint

# Run Dart analysis for the Flutter app.
flutter-lint:
    {{ python }} scripts/dev_tasks.py flutter-lint

# Check Dart formatting without rewriting files.
flutter-fmt-check:
    {{ python }} scripts/dev_tasks.py flutter-fmt --check

# Format all Dart code in the Flutter app.
flutter-fmt:
    {{ python }} scripts/dev_tasks.py flutter-fmt

# Auto-resolve a JDK 21 or 17 home directory across macOS and Linux (Gradle 8 compatibility).
[private]
resolve-java-home:
    @{{ python }} scripts/build_native_ffi.py --print-java-home

# Cross-compile a Rust package (default: flm-ffi) for Android using auto-discovered NDK and 16 KiB ELF alignment.
android-build pkg="flm-ffi" target="aarch64-linux-android":
    {{ python }} scripts/build_native_ffi.py --profile release --package "{{ pkg }}" --target "{{ target }}"

# Cross-compile flm-cli (aarch64-linux-android) for on-device Android CLI/benchmarks.
android-cli: (android-build "flm-cli")

# Cross-compile libflm_ffi.so into app/android/app/src/main/jniLibs/<abi>/ (default: arm64-v8a).
android-ffi target="aarch64-linux-android":
    {{ python }} scripts/build_native_ffi.py --profile release --package flm-ffi --target "{{ target }}"

# Ensure libflm_ffi.so exists in app/android/app/src/main/jniLibs/<abi>/ (default: arm64-v8a); rebuilds if missing, older than Rust/WGSL sources, or FLM_FORCE_RUST_BUILD=1.
ensure-android-ffi target="aarch64-linux-android":
    {{ python }} scripts/build_native_ffi.py --profile release --package flm-ffi --target "{{ target }}" --ensure

# Build the release Android APK (with 16 KiB alignment and FFI bundling).
android-apk *args="": (ensure-android-ffi "aarch64-linux-android")
    {{ python }} scripts/dev_tasks.py android-build-pkg apk-release -- {{ args }}

# Build the debug Android APK for fast local development iteration.
android-debug-apk *args="": (ensure-android-ffi "aarch64-linux-android")
    {{ python }} scripts/dev_tasks.py android-build-pkg apk-debug -- {{ args }}

# Build the release Android App Bundle (.aab) for Google Play distribution.
android-aab *args="": (ensure-android-ffi "aarch64-linux-android")
    {{ python }} scripts/dev_tasks.py android-build-pkg aab-release -- {{ args }}

# Run the Flutter app on an attached Android phone (with hot-reload, fast FFI bundling, and logs).
android-run *args="": (ensure-android-ffi "aarch64-linux-android")
    {{ python }} scripts/dev_tasks.py android-run -- {{ args }}

# Build and install the APK onto an attached Android phone via ADB.
android-install *args="":
    {{ python }} scripts/dev_tasks.py android-install -- {{ args }}

# Launch the installed FerrisLM app on an attached Android phone.
android-launch:
    {{ python }} scripts/dev_tasks.py android-launch

# Stream live logcat logs filtered to Flutter and Rust FFI output.
android-logs *args="":
    {{ python }} scripts/dev_tasks.py android-logs -- {{ args }}

# Cross-compile libflm_ffi.a for iOS physical device (aarch64-apple-ios) or simulator (aarch64-apple-ios-sim).
ios-ffi arch="aarch64-apple-ios":
    {{ python }} scripts/build_native_ffi.py --profile release --package flm-ffi --target "{{ arch }}"

# Ensure libflm_ffi.a exists in target/<arch>/release/libflm_ffi.a; rebuilds if missing, older than Rust/WGSL sources, or FLM_FORCE_RUST_BUILD=1.
ensure-ios-ffi arch="aarch64-apple-ios":
    {{ python }} scripts/build_native_ffi.py --profile release --package flm-ffi --target "{{ arch }}" --ensure

# Build the Flutter iOS application bundle for a physical device (release).
ios-build *args="": (ensure-ios-ffi "aarch64-apple-ios")
    cd app && FLM_SKIP_XCODE_RUST_BUILD=1 {{ flutter }} build ios --release {{ args }}

# Build the Flutter iOS application bundle for the iOS Simulator.
ios-sim-build *args="": (ensure-ios-ffi "aarch64-apple-ios-sim")
    cd app && FLM_SKIP_XCODE_RUST_BUILD=1 {{ flutter }} build ios --simulator --no-codesign {{ args }}

# Build an iOS Archive / IPA bundle (--no-codesign by default for unsigned archive export).
ios-ipa *args="": (ensure-ios-ffi "aarch64-apple-ios")
    cd app && FLM_SKIP_XCODE_RUST_BUILD=1 {{ flutter }} build ipa --release {{ args }}

# Build and install the iOS application bundle onto an attached physical iPhone or simulator.
ios-install *args="":
    {{ python }} scripts/dev_tasks.py ios-install -- {{ args }}

# Launch the installed FerrisLM app on an attached iPhone or booted simulator.
ios-launch:
    {{ python }} scripts/dev_tasks.py ios-launch

# Stream live system/debug logs from an attached iPhone or simulator.
ios-logs *args="":
    {{ python }} scripts/dev_tasks.py ios-logs -- {{ args }}

# Capture a screenshot from an attached iPhone or booted simulator.
ios-screenshot destination="screenshot.png":
    {{ python }} scripts/dev_tasks.py ios-screenshot "{{ destination }}"

# Run the Flutter app on an attached iPhone or iOS simulator.
ios-run *args="":
    {{ python }} scripts/dev_tasks.py ios-run -- {{ args }}

# Run the Flutter app specifically in the iOS simulator.
ios-sim-run *args="": (ensure-ios-ffi "aarch64-apple-ios-sim")
    {{ python }} scripts/dev_tasks.py ios-sim-run -- {{ args }}

# Run an on-device iOS integration test on the attached iPhone. The test entrypoint is built under
# the production bundle id (so it reads the models already on the phone), its `<lNNN>_results.log`

# is pulled into app/build/ios_e2e/, and the production app is always reinstalled afterwards.
[private]
ios-test-e2e test_target *args="":
    {{ python }} scripts/dev_tasks.py ios-test-e2e "{{ test_target }}" -- {{ args }}

# Run the L172 on-device capability E2E on the attached iPhone, then restore the production app.
ios-test-l172 *args="": (ios-test-e2e "integration_test/l172_device_capabilities_e2e_test.dart" args)

# Run the L173 on-device agentic workstreams E2E on the attached iPhone, then restore the production app.
ios-test-l173 *args="": (ios-test-e2e "integration_test/l173_agentic_workstreams_e2e_test.dart" args)

# List all attached physical and virtual mobile devices across Android and iOS.
phone-devices:
    {{ python }} scripts/dev_tasks.py phone-devices

# Build the application package for an attached phone (Android APK or iOS).
phone-build *args="":
    {{ python }} scripts/dev_tasks.py phone-build -- {{ args }}

# Build and run the app directly on an attached phone (Android via ADB or iOS).
phone-run *args="":
    {{ python }} scripts/dev_tasks.py phone-run -- {{ args }}

# Install the built application onto an attached phone (Android via ADB or iOS via devicectl/simctl).
phone-install *args="":
    {{ python }} scripts/dev_tasks.py phone-install -- {{ args }}

# Launch the FerrisLM application on an attached phone (Android via ADB or iOS).
phone-launch:
    {{ python }} scripts/dev_tasks.py phone-launch

# Stream live filtered logs from the connected phone (Android logcat or iOS log stream).
phone-logs *args="":
    {{ python }} scripts/dev_tasks.py phone-logs -- {{ args }}

# Capture a screenshot from an attached phone (Android via ADB or iOS via devicectl/simctl).
phone-screenshot destination="screenshot.png":
    {{ python }} scripts/dev_tasks.py phone-screenshot "{{ destination }}"

# Freshly uninstall and re-install the application on the attached phone.
phone-reinstall *args="":
    {{ python }} scripts/dev_tasks.py phone-reinstall -- {{ args }}

# Enforce shellcheck + 0-complexity shell scripts + justfile hygiene + landing TS->JS sync + 0 dart:html imports.
shellcheck:
    {{ python }} scripts/check_shell_and_ts_sync.py

check-design-coverage:
    {{ python }} scripts/check_design_coverage.py

check-no-inline-prompts args="":
    {{ python }} scripts/check_no_inline_prompts.py

check-naming:
    {{ python }} scripts/check_naming.py

# Enforce that no manual tool schemas are used.
check-no-manual-tool-schemas:
    {{ python }} scripts/check_no_manual_tool_schemas.py

check-no-source-includes:
    {{ python }} scripts/check_no_source_includes.py

check-entrypoint-wiring:
    {{ python }} scripts/check_entrypoint_wiring.py

check-dependencies:
    {{ python }} scripts/check_dependencies.py

# Enforce DESIGN.md and modular docs/design/*.md citation integrity (L38.I2).
check-citations:
    {{ python }} scripts/check_citations.py

# Enforce Gate F (Fabricated Constants), Gate H (Hardware Honesty), and L114.E.1 measurement fabrication rules.
check-fabrication:
    {{ python }} scripts/tests/test_check_fabrication.py
    {{ python }} scripts/check_fabrication.py

# Enforce golden provenance and non-degenerate fixtures/goldens (L87.3, L87.6).
check-goldens:
    {{ python }} scripts/check_goldens.py

# Enforce GGUF block type coverage across host and GPU (L144.A.2).
check-gguf-type-coverage:
    {{ python }} scripts/check_gguf_type_coverage.py

# Enforce verification levels and V5/V6 closure evidence for L140-L145 (L146.E.1).
check-verification-levels:
    {{ python }} scripts/check_verification_levels.py --self-test
    {{ python }} scripts/check_verification_levels.py

# Enforce op matrix coverage for all registered flm-ops kernel variants (L142.D.1).
check-op-matrix-coverage:
    {{ python }} scripts/check_op_matrix_coverage.py --self-test
    {{ python }} scripts/check_op_matrix_coverage.py

# Lint Android Kotlin files (PascalCase naming, package matching, no wildcard imports, 4-space indentation, ktlint).
lint-kotlin:
    {{ python }} scripts/check_kotlin.py

# Format Android Kotlin files (ktlint -F if installed, plus check_kotlin --fix).
fmt-kotlin:
    {{ python }} scripts/check_kotlin.py --fix

# Run counting-allocator zero-alloc decode gate and GPU idle % per token profile (L75.H.1, L75.H.3).
profile-decode:
    cargo test -p flm-engine --test test_decode_zero_alloc -- --test-threads=1
