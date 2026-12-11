# Continuous Integration & Testing Matrix (`docs/ci.md`)

This document defines the continuous integration architecture, the **actual** local gate set, and the
developer workflows for **ferrisLM** (docs/design/engineering_standards.md §13.6–§13.8, TODO L19).

There are two gate sets in this repository and **they are not the same set**: the `justfile` `lint` target
runs 39 recipes (`justfile:26`); the GitHub Actions `fast` job runs 37 named steps, one of which is a tool
install (`Install cargo-deny`), so 36 of them are gates. §4 tabulates the difference, because a PR that is
green locally and red in CI — or, worse, green in CI and broken locally — is almost always that gap.

---

## 1. CI jobs ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))

Triggers are `push` to `main`, every `pull_request`, a nightly `schedule` at `0 3 * * *`, and
`workflow_dispatch`. The toolchain is pinned to `1.100.0` on every job that compiles Rust.

| Job                     | Runner           | Triggers                          | Scope                                                                                                                                                                                                       | Definition          |
| ----------------------- | ---------------- | --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| `fast`                  | `ubuntu-latest`  | PR, push, schedule                | Fast-fail: `cargo fmt --check`, clippy, rustdoc, WGSL lint, 31 Python hygiene/architecture/release/unit gates (`release_crates.py --plan`, web worker/pack tests), and `cargo deny check`                   | `ci.yml:15`–`:113`  |
| `test-no-gpu`           | `ubuntu-latest`  | PR, push, schedule                | `cargo test` across all 22 GPU-free crates (including `flm-common`, `flm-agent`, `flm-agy-bridge`, `flm-chat`, `flm-serve`, `flm-vcs`, `flm-box`, `flm-cpu-kernels`, and `flm-ffi`)                         | `ci.yml:115`–`:131` |
| `test-lavapipe`         | `ubuntu-latest`  | PR, push, schedule                | `cargo test --workspace` under Mesa Lavapipe with `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json` and `FLM_REQUIRE_GPU=1`, then `cargo test --doc --workspace`                               | `ci.yml:133`–`:152` |
| `test-macos`            | `macos-14`       | PR, push, schedule                | `cargo test --workspace` with `FLM_REQUIRE_GPU=1` on Apple GPU via MoltenVK                                                                                                                                 | `ci.yml:154`–`:168` |
| `check-windows`         | `windows-latest` | PR, push, schedule                | `cargo check --workspace --exclude flm-ffi --all-targets`, `cargo build -p flm-cli --bin flm`, `cargo test --workspace --exclude flm-ffi --lib --bins --tests`, and `scripts/lint_hygiene.py`               | `ci.yml:170`–`:189` |
| `test-model`            | `macos-14`       | `workflow_dispatch` or `schedule` | `cargo test --workspace -- --ignored` with `FLM_TEST_REAL_WEIGHTS=1`; real checkpoints, performance and memory budgets                                                                                      | `ci.yml:191`–`:205` |
| `frb-codegen-check`     | `ubuntu-latest`  | PR, push, schedule                | Installs `flutter_rust_bridge_codegen` pinned to `2.13.0`, then `scripts/check_frb_generated.py`                                                                                                            | `ci.yml:207`–`:223` |
| `flutter-analyze-test`  | `ubuntu-latest`  | PR, push, schedule                | `dart format --set-exit-if-changed`, `flutter analyze`, `flutter test` in `app/`                                                                                                                            | `ci.yml:225`–`:241` |
| `web-e2e`               | `ubuntu-latest`  | PR, push, schedule                | `scripts/test_web.py` (headless Chrome + real OPFS + ranged HTTP server), `build_web_worker.py` (`wasm-opt`), `flutter test integration_test/web_e2e_test.dart -d chrome`, `test_*web*.py`, and Playwright  | `ci.yml:243`–`:282` |
| `app-desktop-e2e`       | `macos-14`       | PR, push, schedule                | `flutter test integration_test/desktop_e2e_test.dart -d macos`                                                                                                                                              | `ci.yml:284`–`:300` |
| `build-linux-desktop`   | `ubuntu-latest`  | PR, push, schedule                | `scripts/build_native_ffi.py --profile release --platform linux` (`libflm_ffi.so`), then `flutter build linux --release` and bundle artifact verification                                                   | `ci.yml:302`–`:329` |
| `build-windows-desktop` | `windows-latest` | PR, push, schedule                | `scripts/build_native_ffi.py --profile release --platform windows` (`flm_ffi.dll`), `cargo test -p flm-ffi --lib`, then `flutter build windows --release` (`shell: bash`)                                   | `ci.yml:331`–`:357` |
| `build-ios-app`         | `macos-14`       | PR, push, schedule                | `scripts/build_native_ffi.py --profile release --package flm-ffi --target aarch64-apple-ios` (`libflm_ffi.a` + `lipo` arm64 check), then `flutter build ios --release --no-codesign`                        | `ci.yml:359`–`:382` |
| `api-conformance`       | `ubuntu-latest`  | PR, push, schedule                | `cargo test -p flm-serve --test test_api_conformance` with `FLM_CONFORMANCE_OPT_IN=1`, against the OpenAI Python SDK                                                                                        | `ci.yml:384`–`:400` |
| `build-android-app`     | `ubuntu-latest`  | PR, push, schedule                | `scripts/build_native_ffi.py --profile release --package flm-ffi --target aarch64-linux-android`, `validate_android_harness.py --elf` (16 KiB `PT_LOAD` alignment), and debug + unsigned release APK builds | `ci.yml:402`–`:434` |
| `audit`                 | `ubuntu-latest`  | `schedule` or `workflow_dispatch` | `cargo audit`                                                                                                                                                                                               | `ci.yml:436`–`:445` |
| `hygiene`               | `ubuntu-latest`  | PR, push, schedule                | `python3 scripts/check_no_abs_paths.py` and `python3 scripts/lint_hygiene.py`                                                                                                                               | `ci.yml:447`–`:458` |

> [!WARNING]
> **`test-lavapipe` sets `FLM_REQUIRE_GPU=1` on a software rasteriser** (`ci.yml:150`). That is correct for
> its purpose — the flag stops the suite from passing vacuously when no Vulkan device is present — but it
> means a green `test-lavapipe` proves a _second independent implementation_ agrees with us, **not** that
> anything ran on a GPU. No timing produced by this job is a GPU measurement. See
> [`docs/hardware.md`](hardware.md) §2.3 and
> [`docs/design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.15.

---

## 2. The gate set, gate by gate

Everything below is a recipe in [`justfile`](../justfile). Run the whole set with `just lint`
(`justfile:26`). Each entry states what it enforces, what a failure looks like, and the fix.

### 2.1 Formatting and syntax

| Gate             | Recipe / command                                                    | Enforces                                                       |
| ---------------- | ------------------------------------------------------------------- | -------------------------------------------------------------- |
| `fmt-check`      | `scripts/cargo_fmt.py -- --check` (`justfile:29-30`)                | `rustfmt.toml`: `max_width = 100`, `StdExternalCrate` grouping |
| `fmt-toml-check` | `taplo fmt --check` (`justfile:164`)                                | TOML formatting                                                |
| `lint-toml`      | `taplo lint --no-schema` (`justfile:168`)                           | TOML syntax, offline                                           |
| `fmt-json-check` | `npx prettier --check "**/*.json" --ignore-path .prettierignore`    | JSON formatting                                                |
| `lint-json`      | `fmt-json-check` + a `json.load` of every tracked `.json`           | JSON validity                                                  |
| `fmt-md-check`   | `npx prettier --check "**/*.md" --ignore-path .prettierignore`      | Markdown formatting, `proseWrap: preserve`, `printWidth: 100`  |
| `lint-md`        | `npx markdownlint-cli "**/*.md" --ignore-path .prettierignore`      | `.markdownlint.json`: default rules, `MD013` and `MD041` off   |
| `shellcheck`     | `shellcheck .githooks/*` plus every tracked `*.sh` (`justfile:775`) | Shell correctness in hooks and scripts                         |

**Failure looks like** a unified diff from `cargo fmt`, or `[warn] path/to/file.md` from prettier with no
further detail. **Fix**: `just fmt` (`justfile:148`), which formats Dart, TOML, JSON, Markdown, Kotlin,
Justfile, and Rust in that order. Read §3 first — `just fmt` is not a no-op on files that are already correct.

> [!IMPORTANT]
> `just fmt-check` (`justfile:29-30`, via `scripts/cargo_fmt.py`) uses **`cargo +nightly fmt`** when nightly
> is installed, whereas the CI `fast` job runs plain **`cargo fmt --check`** on the pinned `1.100.0` stable
> toolchain (`ci.yml:27`). Several `rustfmt.toml` options are nightly-gated. A file formatted by the nightly
> recipe can therefore differ from what stable checks, in either direction. If local and CI formatting
> disagree, that mismatch is the first thing to check, and it is a real bug in the gate set — see `FLM-CI-1`.

### 2.2 Clippy

```bash
cargo clippy --workspace --all-targets --all-features -j 4 -- -D warnings   # justfile:33-34
```

Denies `clippy::all` and `clippy::pedantic` plus the `restriction` subset listed in docs/design/engineering_standards.md §13.3, with the
lint tables living in `Cargo.toml` `[workspace.lints]`.

**Failure looks like** `error: … -D clippy::<lint>` with a `--> path:line:col` span.

**Fix**: change the code. `#[allow(...)]` is banned at every scope and a separate gate (§2.3) enforces that.
The only escape hatch is an item-scoped `#[expect(lint, reason = "…")]`.

> [!CAUTION]
> **Flag order matters and the error message does not say so.** `--keep-going` is a **cargo** flag, so it
> must appear _before_ the `--` separator. Everything after `--` is handed to `rustc`, which does not know
> the flag.
>
> ```bash
> $ cargo clippy -p flm-common -- -D warnings --keep-going
> error: Unrecognized option: 'keep-going'
>
> $ cargo clippy --keep-going -p flm-common
>     Finished `dev` profile [unoptimized + debuginfo] target(s) in 1m 01s
> ```
>
> Both commands were run on this host on 2026-09-17; the outputs above are verbatim. The correct form for a
> full sweep that reports every crate's errors instead of stopping at the first is:
>
> ```bash
> cargo clippy -j 8 --keep-going --workspace --all-targets -- -D warnings
> ```

### 2.3 Python gates

Each is a standalone script under [`scripts/`](../scripts), exits `0` on success and `1` on violation, and
needs no `cargo` build. Run one directly when iterating; run `just lint` before pushing.

| Gate                           | Script                                          | Enforces                                                                                                                                                                                                                                  | Failure output                                                       |
| ------------------------------ | ----------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `check-no-allows`              | `scripts/check_no_allows.py`                    | AGENTS.md §5: no `allow` at any scope; every `#[expect]` is item-scoped and carries a `reason`                                                                                                                                            | The offending file, line and attribute text                          |
| `check-hygiene`                | `scripts/lint_hygiene.py`                       | 27 suppression and silent-discard patterns — see §2.4                                                                                                                                                                                     | `path:line: <check name>` plus the remedy sentence                   |
| `check-file-lengths`           | `scripts/check_file_lengths.py`                 | AGENTS.md §0 Rule 11: no `.rs` or `.dart` file over **1200** lines; also applies to `TODO.md`                                                                                                                                             | `ERROR: <path> is <n> lines long (maximum allowed is 1200)`          |
| `check-layering`               | `scripts/check_layering.py`                     | The no-GPU rule: 13 named GPU-free crates must not reach `gpu-compute` via `cargo tree --edges normal,build` (plus 4 `wasm32` bridge crates and `wasm32` source/dependency isolation)                                                     | The crate and the offending dependency path                          |
| `check-docs`                   | `scripts/check_docs.py`                         | Every relative link in `*.md` and `docs/**` resolves and stays inside the repo; crate tables in AGENTS.md and DESIGN.md match `crates/`; every `scripts/*.py` is mentioned in AGENTS.md; every `just lint` gate name appears in AGENTS.md | `FAIL: Broken link in ./<path>: <link> (does not exist: <resolved>)` |
| `check-no-abs-paths`           | `scripts/check_no_abs_paths.py`                 | AGENTS.md §4: no user home paths, file URLs, or temp directories in any tracked `.rs .sh .py .toml .yml .yaml .md .wgsl`                                                                                                                  | `FAIL: Absolute path found in <path>:` then `<line>:<text>`          |
| `check-wgsl`                   | `cargo run -p wgsl-tmpl --example lint_shaders` | WGSL template syntax rules, via `wgsl_tmpl::validate_source` — the same check `build.rs` runs, reporting every shader at once                                                                                                             | The shader file and the violated rule                                |
| `check-no-inline-wgsl`         | `scripts/check_no_inline_wgsl.py`               | AGENTS.md §9: no WGSL inside a `.rs` file; shaders live in a `shaders/` directory                                                                                                                                                         | The `.rs` file and the embedded shader span                          |
| `check-shader-duplication`     | `scripts/check_shader_duplication.py`           | AGENTS.md §0 Rule 23: shared WGSL is a `//!include` fragment, not copy-paste. Ratchets downward                                                                                                                                           | The duplicated block and the current vs. allowed count               |
| `check-descriptors`            | `scripts/check_descriptor_count.py`             | No kernel binds more than 8 descriptors (MoltenVK slot limit)                                                                                                                                                                             | The kernel and its descriptor count                                  |
| `check-workgroup-size`         | `scripts/check_workgroup_size.py`               | No kernel declares more than 256 invocations per workgroup (WebGPU limit)                                                                                                                                                                 | The shader and the declared size                                     |
| `check-workgroup-limits`       | `scripts/check_workgroup_limits.py`             | `WORKGROUP_SIZE_KEY` limits in Rust sources                                                                                                                                                                                               | The constant and its value                                           |
| `check-no-inline-prompts`      | `scripts/check_no_inline_prompts.py`            | docs/design/engineering_standards.md §13.9: no prompt text in a `.rs` file; prompts live in `crates/flm-agent/prompts/**/*.tmpl.md` and `prompts/hooks/*.tmpl.md`                                                                         | The `.rs` file and the string literal                                |
| `check-no-manual-tool-schemas` | `scripts/check_no_manual_tool_schemas.py`       | Tool schemas are derived, never hand-written                                                                                                                                                                                              | The manual schema literal                                            |
| `check-no-source-includes`     | `scripts/check_no_source_includes.py`           | No `include!` of source files                                                                                                                                                                                                             | The offending macro call                                             |
| `check-entrypoint-wiring`      | `scripts/check_entrypoint_wiring.py`            | Declared entrypoints are reachable from a real caller                                                                                                                                                                                     | The unwired entrypoint                                               |
| `check-dependencies`           | `scripts/check_dependencies.py`                 | Banned crates (e.g. `minijinja`) are absent from every manifest section **and** from `Cargo.lock`                                                                                                                                         | The manifest and the banned crate                                    |
| `check-naming`                 | `scripts/check_naming.py`                       | Naming conventions across crates and modules                                                                                                                                                                                              | The identifier and the expected form                                 |
| `check-ui-coverage`            | `scripts/check_ui_coverage.py`                  | L19.18: every L18 UI feature scenario has a verification                                                                                                                                                                                  | The uncovered scenario id                                            |
| `check-frb`                    | `scripts/check_frb_generated.py`                | `flutter_rust_bridge` output is regenerated and byte-identical; pinned FRB versions match                                                                                                                                                 | The diff between generated and committed bindings                    |
| `check-design-coverage`        | `scripts/check_design_coverage.py`              | DESIGN sections have corresponding implementation or tracking                                                                                                                                                                             | The uncovered DESIGN section                                         |

### 2.4 `scripts/lint_hygiene.py` in detail

This is the broadest gate and the one most often misread as noise. It runs **27 checks**
(`grep -c 'name="' scripts/lint_hygiene.py` → 27) over `crates/` and `tests/`, grouped as:

- **Suppression**: `#[allow(...)]`, `#[expect(...)]`, `@ts-ignore`, `@ts-nocheck`, `eslint-disable`.
- **Never-suppressible structural checks** (`no_nolint = True`): `too_many_lines`, `type_complexity` and
  `cognitive_complexity` suppressions. Split the function, add a type alias, extract sub-functions. There
  is no escape hatch for these three by design.
- **Silently discarded values**: `let _ =`, `if let Ok(`, `.unwrap_or_default()`, `.ok()`, `.is_ok()`,
  `.is_err()`, `|_|`, `Err(_)`, `.unwrap_or(0)`, `.unwrap_or(T::MAX)`.
- **Placeholders**: `todo!()`, `unimplemented!()`.
- **Test integrity**: `.ok()?` skip-guards, `else { return; }` skip-guards, and inline re-implementations of
  a trap the test is supposed to exercise. These exist because a test that silently skips is worse than no
  test — it reports green.
- **TypeScript**: `as any`, non-null `!`, `.catch(() => null)`, `console.log`.
- **Structural**: `MAX_FILE_LINES = 1200`, mirroring §2.3.

**Escape hatch**: a `// NOLINT: <reason>` comment on the line **above** the flagged pattern. The reason is
mandatory — a bare `// NOLINT` is itself a violation, and a **stale** NOLINT (one whose following line no
longer triggers any check) is also a violation. That last rule is what stops suppressions from accumulating
after the code beneath them is fixed.

### 2.5 Tests

```bash
just test                                  # cargo test --workspace            (justfile:196)
just nextest                               # cargo nextest run --workspace     (justfile:200)
just test-gpu                              # FLM_REQUIRE_GPU=1 cargo test      (justfile:204)
just test-web                              # python3 scripts/test_web.py       (justfile:240)
```

`just test-web` is the **only** valid evidence for a wasm/browser feature (LOOP.md §5.6). It starts
`scripts/ranged_test_server.py` on `FLM_TEST_PORT` (default `8765`), then drives real OPFS in headless
Chrome via `wasm-pack`. It fails with
`ERROR: wasm-pack is required for running browser WebAssembly tests` when `wasm-pack` is not on `PATH`; a
native `#[test]` behind `cfg(not(target_arch = "wasm32"))` is not a substitute.

Two hard budgets, both from AGENTS.md §10 (`AGENTS.md:34`, `AGENTS.md:712`, `AGENTS.md:719`):

1. **Peak RSS for `cargo test --workspace` stays under 1 GB.** The GPU-free unit suites are expected to stay
   under 200 MB. A test that needs more is not permitted to run in the default suite.
2. **Standard unit/GPU suites use bounded multi-core concurrency (`-- --test-threads=2`); multi-GB real-checkpoint runs stay opt-in and isolated.** Never run with unbounded host core count (`64`–`128` threads). Default and `FLM_REQUIRE_GPU=1` test suites run with `-- --test-threads=2` (or `cargo nextest run` for per-process isolation), while multi-gigabyte `FLM_TEST_REAL_WEIGHTS=1` checkpoint benchmarks execute one model at a time while monitoring `free -g` and RSS:

   ```bash
   CARGO_BUILD_JOBS=4 FLM_REQUIRE_GPU=1 cargo test -p flm-model --lib -- --test-threads=2
   CARGO_BUILD_JOBS=4 FLM_TEST_REAL_WEIGHTS=1 cargo test -p flm-engine --test test_real_models_english_inference -- --test-threads=2
   ```

> [!TIP]
> Bounded `--test-threads=2` exercises real thread-safety across CPU and Vulkan tests while keeping RSS under
> 1 GB; reserve single-process serial execution strictly for multi-GB checkpoint throughput benchmarks so
> parallel checkpoint loads never contend for VRAM, GTT, or host memory bandwidth.

### 2.6 Supply chain

```bash
just deny                                  # cargo deny check                  (justfile:108)
```

`deny.toml` allows `Apache-2.0` (and `Apache-2.0 WITH LLVM-exception`), `MIT`, `BSD-2-Clause`, `BSD-3-Clause`,
`BSL-1.0`, `CC0-1.0`, `CDLA-Permissive-2.0`, `ISC`, `MPL-2.0`, `Unicode-3.0`, `Unicode-DFS-2016`, and `Zlib`,
denies unmaintained and `unknown` licences plus unknown registries and git sources across all six release/mobile/web
target triples, and warns on duplicate versions. `cargo audit` runs separately in the nightly `audit`
job. Note that `just lint` does **not** include `deny`; the CI `fast` job does (`ci.yml:113`).

---

## 3. Two traps that cost the most time

### 3.1 `just fmt` re-expands files, so a file trimmed to exactly 1200 lines grows back

`just fmt` (`justfile:148`) is not idempotent with respect to line count. `cargo +nightly fmt` re-wraps
expressions and re-expands attributes and doc comments, and `npx prettier --write` reflows Markdown tables.
A file edited down to **exactly** 1200 lines to satisfy `check-file-lengths` will frequently come back from
the formatter at 1201–1205 lines, and the next `just lint` fails on a file you already fixed.

**Rule: trim to ≤ 1190 lines, not 1200.** The 10-line margin absorbs formatter expansion. The order that
works is:

```bash
# 1. Split or trim the file to <= 1190 lines.
# 2. Format first.
just fmt
# 3. Then check. If this now fails, the formatter expanded past the limit — trim further.
python3 scripts/check_file_lengths.py
```

Formatting _after_ checking is the mistake: it produces a green check for a file that is over the limit by
the time it is committed.

### 3.2 `--keep-going` before the `--`

Covered in §2.2 with the verbatim error. Restated here because it is the other one: `--keep-going` is a
cargo flag, `-D warnings` is a rustc flag, and the separator decides which is which.

---

## 4. `just lint` vs the CI `fast` job

`just lint` (`justfile:26`) and the CI `fast` job (`ci.yml:15`) enforce the same core Rust, WGSL, and Python static gates, while `just lint` additionally runs local Node/TOML/shell/Flutter/wasm32 checks in one command:

| Gate                           | `just lint`  | CI `fast`         |
| ------------------------------ | ------------ | ----------------- |
| `cargo fmt --check`            | ✅ (nightly) | ✅ (stable)       |
| `cargo clippy -D warnings`     | ✅           | ✅                |
| `cargo doc` with `-D warnings` | ✅           | ✅                |
| `check-no-allows`              | ✅           | ✅                |
| `check-layering`               | ✅           | ✅                |
| `check-wasm`                   | ✅           | ❌ (`web-e2e`)    |
| `check-no-inline-wgsl`         | ✅           | ✅                |
| `check-wgsl`                   | ✅           | ✅                |
| `check-descriptors`            | ✅           | ✅                |
| `check-workgroup-size`         | ✅           | ✅                |
| `check-workgroup-limits`       | ✅           | ✅                |
| `check-file-lengths`           | ✅           | ✅                |
| `check-no-abs-paths`           | ✅           | ✅                |
| `check-docs`                   | ✅           | ✅                |
| `check-generated`              | ✅           | ✅                |
| `check-ui-coverage`            | ✅           | ✅                |
| `check-hygiene`                | ✅           | ✅                |
| `check-no-source-includes`     | ✅           | ✅                |
| `check-entrypoint-wiring`      | ✅           | ✅                |
| `check-dependencies`           | ✅           | ✅                |
| `release_crates.py --plan`     | ❌           | ✅                |
| `check-naming`                 | ✅           | ✅                |
| `check-no-manual-tool-schemas` | ✅           | ✅                |
| `check-shader-duplication`     | ✅           | ✅                |
| `check-no-inline-prompts`      | ✅           | ✅                |
| `check-design-coverage`        | ✅           | ✅                |
| `check-citations`              | ✅           | ✅                |
| `check-fabrication`            | ✅           | ✅                |
| `check-goldens`                | ✅           | ✅                |
| `check-gguf-type-coverage`     | ✅           | ✅                |
| `check-verification-levels`    | ✅           | ✅                |
| `check-op-matrix-coverage`     | ✅           | ✅                |
| `lint-kotlin`                  | ✅           | ✅                |
| `cargo deny check`             | ❌           | ✅                |
| `check-frb`                    | ✅           | ❌ (separate job) |
| `shellcheck`                   | ✅           | ❌                |
| `lint-toml` / `fmt-toml-check` | ✅           | ❌                |
| `lint-json` / `fmt-json-check` | ✅           | ❌                |
| `lint-md` / `fmt-md-check`     | ✅           | ❌                |
| `flutter-fmt-check`            | ✅           | ❌ (separate job) |
| `flutter-lint`                 | ✅           | ❌ (separate job) |

Always **run `just lint` locally before pushing** so formatting (`prettier`, `taplo`, `dart format`) and `wasm32` checks are verified alongside the CI `fast` gates.

---

## 5. Quality and resource invariants

1. **RAM budget.** Peak RSS `< 1 GB` for `cargo test --workspace`; `< 200 MB` for the GPU-free unit suites.
   High-RAM tests are opt-in, serial (`-- --test-threads=1`) and monitored (AGENTS.md §10).
2. **GPU-free default.** The default suite runs with no physical GPU. Network tests bind to `127.0.0.1:0`
   and storage tests use `tempfile::TempDir`.
3. **Task lifecycle.** Every spawned background task and listener thread is joined or aborted on handle drop.
4. **Zero allows.** `#[allow(...)]` is banned at every scope; `#[expect(...)]` must be item-scoped and carry
   a reason.
5. **No fabricated measurements.** No throughput, latency, memory or energy figure may be published without
   a complete Measurement Provenance Record, and no figure may be attributed to hardware this host does not
   have. The rule and its mechanical enforcement are specified in
   [`docs/design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.11 and [`docs/design/benchmarks_results.md`](design/benchmarks_results.md) §9.16,
   and enforced by [`scripts/check_fabrication.py`](../scripts/check_fabrication.py) in both `just lint` and CI.

---

## 6. Local developer commands

```bash
just lint          # all 39 gates, in the order CI fast-fails on
just fmt           # format Dart, TOML, JSON, Markdown, Rust — see §3.1 before using
just test          # cargo test --workspace
just nextest       # cargo nextest run --workspace (per-process isolation)
just test-gpu      # FLM_REQUIRE_GPU=1 cargo test --workspace
just test-web      # headless Chrome + real OPFS wasm suite
just deny          # cargo deny check (not part of just lint)
just release-plan  # audit all 31 publishable crate manifests & print 12-wave publish order
just release-check # package all 31 .crate archives & check unpacked tarballs
just bench         # cargo bench --workspace
just bench-cli     # cargo run -p flm-cli -- bench
just verify        # cargo run -p flm-cli -- verify
```

App-specific recipes:

```bash
just app-lint    # dart analyze + dart format --set-exit-if-changed
just app-test    # flutter test, including goldens
just app-gen     # regenerate FRB bindings and verify zero diff
just app-run     # launch the desktop app
just app-web     # launch the web app in Chrome
```

[`python3 scripts/pre-commit.py`](../scripts/pre-commit.py) is an optional hook that runs a subset locally.
