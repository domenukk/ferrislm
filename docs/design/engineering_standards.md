# Engineering standards

> [!IMPORTANT]
> **This document states the _decisions and their rationale_. The _authority_ is the code.** It was split
> out of [`conformance_and_benchmarks.md`](conformance_and_benchmarks.md) §13 on 2026-09-21 to keep that
> file under the 1200-line limit; the section numbering (`13.1`–`13.9`) is preserved unchanged so existing
> citations need only swap the filename. When this document and a config file disagree, **the config file
> wins and this document is the bug**.

## 13. Engineering standards

> [!IMPORTANT]
> **This section states the _decisions and their rationale_. The _authority_ is the code:**
> [`Cargo.toml`](../../Cargo.toml) `[workspace.lints]` for lints, [`clippy.toml`](../../clippy.toml) for lint
> configuration, [`rustfmt.toml`](../../rustfmt.toml) for formatting, [`deny.toml`](../../deny.toml) for
> supply chain, [`rust-toolchain.toml`](../../rust-toolchain.toml) for the toolchain, and
> [`AGENTS.md`](../../AGENTS.md) for the enforceable day-to-day rules. Reproducing those tables here would
> create a second source of truth that silently drifts — which is exactly what §4 forbids. When this
> section and a config file disagree, **the config file wins and this section is the bug**.

### 13.1 Toolchain

Pinned in `rust-toolchain.toml`: channel **1.100.0**, components `rustfmt`, `clippy`, `rust-src`;
`[workspace.package] rust-version = "1.100.0"` is the workspace MSRV while the three standalone GPU
foundation crates (`wgsl-tmpl`, `gpu-compute`, `gpu-compute-derive`) preserve `rust-version = "1.88.0"`,
with `edition = "2024"` throughout. Pinning rather than tracking `stable` is deliberate: lint behaviour
changes between releases, and a workspace that denies `clippy::pedantic` would otherwise fail CI on a
toolchain bump nobody chose. Bumping is a PR, not a surprise.

### 13.2 Formatting

`rustfmt.toml` (`max_width = 100`, `StdExternalCrate` import grouping, Unix newlines, doc-comment and macro
formatting). Several options are nightly-gated and print warnings on stable — expected and harmless.
`.editorconfig` covers the non-Rust files: UTF-8, LF, final newline, trimmed trailing whitespace, 4-space
Rust / 2-space TOML+YAML. `cargo fmt --check` runs in CI; no `#[rustfmt::skip]` without a comment.

### 13.3 Lints

The workspace tables in `Cargo.toml` are the single source of truth and every crate opts in with
`[lints] workspace = true`. The shape of the policy:

- **rustc:** correctness and hygiene denied (`missing_docs`, `unused_*`, `trivial_casts`, `unreachable_pub`,
  `unsafe_op_in_unsafe_fn`, the `future_incompatible` / `rust_2024_compatibility` / `let_underscore` groups).
- **clippy:** `all` + `pedantic` denied; `nursery` and `cargo` warn.
- **selected `restriction` lints**, the ones that prevent real bugs here: `unwrap_used`, `expect_used`,
  `panic`, `todo`, `unimplemented`, `unreachable`, `indexing_slicing`, `integer_division`,
  `float_cmp_const`, `lossy_float_literal`, `mem_forget`, `exit`, `dbg_macro`, `print_stdout`,
  `print_stderr`, `undocumented_unsafe_blocks`, `multiple_unsafe_ops_per_block`, `rc_buffer`,
  `str_to_string`, `string_to_string`, `verbose_file_reads`.

> [!CAUTION]
> **`#[allow(...)]` is banned at every scope** — see `AGENTS.md` §5, enforced by
> [`python3 scripts/check_no_allows.py`](../../scripts/check_no_allows.py) in `just lint`. Earlier revisions of this section
> suggested module-level `allow` for the cast lints and `#![cfg_attr(test, allow(...))]` for tests. **Both
> are withdrawn.** The only escape hatch is an item-scoped `#[expect(lint, reason = "…")]`, and test
> relaxations are `clippy.toml` keys — configured once, impossible to widen by accident.

**Workspace-level exceptions** live in `[workspace.lints.clippy]`, are reviewed once, and are a closed list:
`module_name_repetitions` (fights the `pub use` re-export style of §3.3), `cargo_common_metadata`,
`multiple_crate_versions`, `suboptimal_flops`, `option_if_let_else`, `branches_sharing_code`. Extending it
needs a PR argument. `missing_docs` and `too_many_lines` have **no** exception at any scope.

Where a lint fires on genuinely correct numeric code — `cast_precision_loss` in a kernel, `similar_names` on
`q`/`k`/`v`, `too_many_arguments` on a `gather_qmm` — the fix is the code (a `params` struct, a
`try_from`, an item-scoped `#[expect]` carrying a `// SAFETY-OF-CAST:` bound), never a suppression that also
covers the next person's code. `AGENTS.md` §5 tabulates the mechanical fix for each.

**Not adopted, deliberately:** `clippy::arithmetic_side_effects`, `float_arithmetic`, `as_conversions`,
`shadow_unrelated`, `std_instead_of_core`. In a numeric GPU engine these fire thousands of times on correct
code, and a lint that is always suppressed teaches people to suppress lints.

`#![forbid(unsafe_code)]` in every crate except `gpu-compute` and `flm-ops`; `flm-safetensors` (`mmap`)
and `flm-cli` (`getrusage`) use `#![deny(unsafe_code)]` plus one item-scoped `#[expect]`.

### 13.4 Clean-coding rules

Errors, `unsafe`, API design, documentation and comments are specified in `AGENTS.md` §6 and §7 and are not
restated here. The two rules that exist because of _this_ codebase specifically:

- **Never ignore or swallow errors (`Result` combinators, `|_|` closures, or `Err(_)` match arms):** Every `Result` or exception across the stack must either propagate (`?` / `rethrow` / `raise`) with context or bind and log the concrete error (`error = %err`). Combinators and patterns that discard the `Err` payload — such as `.is_ok_and(...)`, `.is_ok()`, `.is_err_and(...)`, `.is_err()`, `.ok()`, `.unwrap_or(...)`, `.unwrap_or_default()`, `.unwrap_or_else(|_| ...)`, `.map_or(...)`, `.map_or_else(|_| ..., ...)`, `.map_err(|_| ...)`, `.or_else(|_| ...)`, `|_|` closures, `Err(_) => ...` / `_ => ...` match arms on `Result`, or `if let Ok(...) = ...` without an `else` — are strictly banned (**this list is illustrative, not exhaustive: any construct that drops or masks an error is forbidden**; see `AGENTS.md` §0 Rule 3 & §6).
- Errors carry context — `ShapeMismatch { tensor, expected, got }`, never `InvalidShape`. Debugging a
  1196-tensor checkpoint with contextless errors is miserable.
- Non-obvious constants (`1e-20`, `1e-6`, `-5`, `2.5`, `1000`) cite their source in this document or the
  reference implementation, because every one of them came from a trap in §2.9.
- Strictly typed serialization — no `json!` or dynamic untyped DOMs in library code. All serialized models,
  event streams, tool specifications, execution outputs, and REST wire protocols must be modeled as
  strongly-typed Rust structs or enums deriving Serde `Serialize, Deserialize`. Ad-hoc `serde_json::json!({...})`
  macro invocations and raw `Value` indexing (`val["field"]`) are banned in library code (AGENTS §7).

### 13.5 Testing environment

The taxonomy, the `< 1 GB` RSS budget, the GPU-gating pattern, the `FLM_*` variables and the naming
conventions are in `AGENTS.md` §10. Specific to the CI environment:

- **Software fallback.** Linux CI installs `mesa-vulkan-drivers` and sets
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json`. Lavapipe is slow, but it is a
  _second independent implementation_, which makes it a genuine correctness cross-check rather than a
  convenience. It is **not** a performance surface: see §9.15 and [`docs/hardware.md`](../hardware.md) §2.3.
- **Fuzz** targets (`fuzz/fuzz_targets/*`, no GPU, on demand) sit alongside the taxonomy in `AGENTS.md` §10
  and cover the safetensors header parser (§9.9).
- `FLM_REQUIRE_GPU=1` is set on the macOS job so a silently GPU-less runner cannot make the suite pass
  vacuously.

### 13.6 Tooling

| Tool                                                    | Purpose                                                         | CI               |
| ------------------------------------------------------- | --------------------------------------------------------------- | ---------------- |
| `cargo fmt --check`                                     | formatting                                                      | ✅ every PR      |
| `cargo clippy --all-targets --all-features -D warnings` | lints                                                           | ✅               |
| `cargo nextest run`                                     | tests                                                           | ✅               |
| `cargo deny check`                                      | licences, advisories, duplicate/banned deps (`deny.toml`)       | ✅               |
| `cargo audit`                                           | RustSec advisories                                              | ✅ nightly cron  |
| `cargo machete`                                         | unused dependencies                                             | ✅               |
| `cargo doc --no-deps -D warnings`                       | doc build + broken intra-doc links                              | ✅               |
| `typos`                                                 | typo checking in code and docs                                  | ✅               |
| `cargo llvm-cov`                                        | coverage on the no-GPU crates                                   | 🟡 informational |
| `cargo fuzz`                                            | safetensors header                                              | 🟡 on demand     |
| `cargo miri`                                            | UB detection on the no-GPU crates only (Miri cannot run Vulkan) | 🟡 on demand     |
| `criterion`                                             | benchmarks                                                      | 🟡 on demand     |

`deny.toml` allows only `Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `Unicode-*`, `Zlib`; denies unmaintained and
`unknown` licences; warns on duplicate versions. This matters — the project is Apache-2.0 and ships model
weights with their own NOTICE.

The table above is the _intent_. The gates that actually run, with their real recipe names and their
failure modes, are documented in [`docs/ci.md`](../ci.md); where the two disagree, `docs/ci.md` was written
against the `justfile` and `.github/workflows/ci.yml` and wins.

### 13.7 CI matrix

The single definition of the CI jobs; §20.2 refers here rather than repeating them.

| Job                                                     | Runner               | Runs                                                                                            |
| ------------------------------------------------------- | -------------------- | ----------------------------------------------------------------------------------------------- |
| `fmt` + `clippy` + `deny` + `machete` + `typos` + `doc` | ubuntu               | every PR, fast fail                                                                             |
| `test-no-gpu`                                           | ubuntu               | the GPU-free crates, full suite + coverage                                                      |
| `test-lavapipe`                                         | ubuntu + mesa        | kernel parity + tiny-model e2e                                                                  |
| `test-macos`                                            | macos-14 (Apple GPU) | full suite incl. GPU, `FLM_REQUIRE_GPU=1`                                                       |
| `build-android`                                         | ubuntu               | `cargo-ndk` build for `aarch64-linux-android`, keeping the mobile target green                  |
| `test-model`                                            | self-hosted / manual | `#[ignore]` real-checkpoint tests, perf + memory budget                                         |
| `python-reference`                                      | macos-14             | the pytest + MLX job, kept for golden-vector generation                                         |
| `layering`                                              | ubuntu               | the §3.1 dependency-direction check                                                             |
| `frb-codegen-check`                                     | ubuntu               | regenerate the `flutter_rust_bridge` output, fail on any diff; assert pinned FRB versions match |
| `flutter-analyze-test`                                  | ubuntu               | `dart format --set-exit-if-changed`, `flutter analyze`, `flutter test` (incl. goldens)          |
| `web-e2e`                                               | ubuntu               | Flutter web + `chromedriver` against `flm-serve`/`MockBackend`                                  |
| `app-desktop-e2e`                                       | macos-14             | `integration_test` with `LocalBackend` + the tiny model                                         |
| `api-conformance`                                       | ubuntu               | the OpenAI Python SDK and the `ollama` CLI against `MockBackend`                                |
| `build-android-app`                                     | ubuntu               | `cargo-ndk` + `flutter build apk --debug` (a compile gate, not a test)                          |

The last six are the §15–§19 application track and land with it.

### 13.8 Developer workflow

[`justfile`](../../justfile): `just lint` runs the gates CI fast-fails on, so a green local run means a
green lint stage; `just fmt`, `just test`, `just nextest`, `just deny` cover the rest.
[`python3 scripts/pre-commit.py`](../../scripts/pre-commit.py) is the optional hook. A PR checklist mirrors `AGENTS.md` §12.
The full gate list, with what each one enforces and how to fix a failure, is
[`docs/ci.md`](../ci.md) — including the two flag-order and file-length traps that cost the most time.

---

### 13.9 Prompt text is data, not code

> [!IMPORTANT]
> **No prompt text may appear in a `.rs` file.** Every system prompt, persona, tool description, summariser
> instruction, title-generator prompt, skill body and slash-command template lives in `prompts/` as a
> `.tmpl.md` file, loaded through [`md-tmpl`](https://crates.io/crates/md-tmpl) with typed frontmatter and
> compile-time validation. A `const SYSTEM_PROMPT: &str` is a rejected pattern, exactly like WGSL inside a
> `.rs` file (§9) and for the same reason.

The rationale is not tidiness:

- **Prompts are the highest-churn, lowest-typed part of an agent.** Editing one should not recompile a crate
  or require a Rust reviewer, and a prompt diff should be readable as prose in review.
- **They must be diffable, testable and swappable per model.** A prompt that works on `edge0-8b` may not work
  on a remote frontier model; `prompts/<family>/…` overrides are a file lookup, not a `match` arm.
- **Scattered literals are how two front-ends drift.** `flm-cli` already renders its own system prompt
  (`render_default_system_prompt`) instead of the one in `flm-agent/src/prompts/mod.rs` — two prompts, one
  product, no test that compares them.
- **Localisation and user overrides** become possible without touching code.

The layout, with `prompts/` at the workspace root:

```text
prompts/
  system/            agent.tmpl.md, tool_syntax_native.tmpl.md, tool_syntax_prompted.tmpl.md
  personas/          everyday.tmpl.md, engineer.tmpl.md, socratic.tmpl.md, …
  tasks/             title.tmpl.md, summarise.tmpl.md, review_feedback.tmpl.md
  commands/          goal.tmpl.md, plan.tmpl.md, compact.tmpl.md, …   (§15, user-extensible)
  tools/             <tool_name>.tmpl.md                              (llm-tool `description_file`)
```

Rules: one concern per file; frontmatter declares every variable with a type so a missing substitution fails
at build time rather than emitting `{{model_name}}` to a user; no string concatenation of two templates in
Rust — compose in the template; benchmark and fixture prompt text is _also_ not inline, but belongs under
`tests/fixtures/`, not `prompts/`. A CI gate enforces it (TODO L30.6); until that lands the rule is
reviewer-enforced, and every existing inline prompt is an open item in that track.

---

### 13.10 Citing code from a document

> [!IMPORTANT]
> **Cite the symbol, not the offset.** A `pub fn` / `struct` / `const` definition line survives edits inside
> the body; a line number in the middle of a body does not. Where a body line genuinely is the point (a
> specific `break`, a specific guard), cite the enclosing symbol's definition line **as well**, so the reader
> can re-find it after the body moves.

The numbers decay faster than anyone can re-sweep them. During a nineteen-minute citation sweep on
2026-09-21 the tree moved three times: `crates/flm-engine/src/oracle.rs` grew ~75 lines in forty minutes and
invalidated all six rows of an API table that had been corrected forty minutes earlier, and two
`oracle.reset()` call sites moved `:233`/`:295` to `:270`/`:332` to `:271`/`:338` inside one minute. Periodic
re-sweeps cost more than they save; anchoring on definitions is what holds.

Three rules follow.

1. **A dense citation table carries its own re-anchor command.** When a table cites many symbols in one file,
   include the `rg` one-liner that regenerates the line numbers, so the next reader repairs the whole table
   with one command instead of re-deriving every row by hand. The worked example is
   [`docs/prerouter.md`](../prerouter.md) §5.1, whose table is preceded by a dated warning ending
   `rg -n 'pub fn <name>' crates/flm-engine/src/oracle.rs`.
2. **A citation to a path is a claim that the path exists.** A file split silently invalidates every citation
   to the old path: a flat `moe.rs` under `crates/flm-model/src/modules/` became `modules/moe/{mod,record,scratch}.rs`, and
   ten citations were left pointing at a file that is not there. Where a module is likely to be split, prefer
   citing the directory plus the symbol (`modules/moe/`, `select_experts`) over a flat path.
3. **`file.rs:NNN` accuracy is an author responsibility, not a gated one.**
   [`scripts/check_citations.py`](../../scripts/check_citations.py) validates `§X.Y` anchors into `DESIGN.md`
   and `docs/**/*.md` — nothing else. It cannot see a stale line number and it cannot see a deleted path. A
   green citation gate says the document cross-links resolve; it says nothing about the code citations.

A path-exists check over `file.rs` citations would be cheap to mechanise; asserting that a named symbol is
still _on_ the cited line would not. The same "cheap mechanical invariant over prose" shape appears in
[`agentic_loop_optimality.md`](agentic_loop_optimality.md) §6.8 (MA-8), whose detection rule is a `grep -c`
over dated status bullets.

---

### 13.11 WGSL shader single source of truth (`crates/flm-ops/shaders/`)

> [!IMPORTANT]
> **A production shader exists exactly once, as `crates/flm-ops/shaders/<name>.tmpl.wgsl` with `wgsl-tmpl`
> frontmatter.** `flm-ops`'s `build.rs` turns it into `flm_ops::shader::<name>::{NAME, SOURCE, Params, TEST_MATRIX}`;
> a downstream crate reaches the kernel through `flm_ops::kernels::<domain>::compile_<name>_kernel(device)` (or
> `KernelRegistry`), never through a string.

Rules:

1. **No second copy, no cross-crate `include_str!`.** A downstream crate (`flm-model`, `flm-quant`, `flm-engine`,
   their tests included) neither ships a `shaders/` directory nor `include_str!`s a `.wgsl` file that resolves
   outside its own crate directory. A frontmatter-stripped copy under another crate is the failure mode this
   section exists for: on 2026-09-23 five such copies pushed
   [`scripts/check_shader_duplication.py`](../../scripts/check_shader_duplication.py) from its baseline of 14
   duplicated blocks to 302 (`TODO.md` `L111.A.1`). A test that needs the template text uses
   `flm_ops::shader::<name>::SOURCE`.
2. **A shader is implemented when it compiles and is dispatched, not when it is included.** Definition of done:
   (a) a `compile_<name>_kernel` function under `crates/flm-ops/src/kernels/`, (b) a test that compiles it on a real
   `ComputeDevice` (`gpu_compute::wgpu::WgpuDevice::new()` runs on Mesa Lavapipe on the CPU-only dev host), and
   (c) a production `record_*` path that dispatches it. `assert!(SOURCE.contains("fn <name>_main"))` proves the
   file was read; it is not a test and does not close a `TODO.md` item.
3. **Location gate.** [`scripts/check_no_inline_wgsl.py`](../../scripts/check_no_inline_wgsl.py) enforces the
   allowed shader roots — `crates/flm-ops/shaders/` (production), `crates/gpu-compute/shaders/` and
   `crates/gpu-compute/tests/shaders/` (backend examples and tests), `crates/flm-markdown/shaders/` (highlighter
   fixtures), `crates/wgsl-tmpl/tests/` (template-engine UI tests) — and rejects any `include_str!` of a `.wgsl`
   path that resolves outside the including crate.
4. **Params travel as `var<push_constant>`.** A shader declares its parameter block as
   `var<push_constant> params: <Struct>;`, never as a numbered `@group(0) @binding(N) var<uniform>`. The wgpu
   backend ([`crates/gpu-compute/src/wgpu/kernel.rs`](../../crates/gpu-compute/src/wgpu/kernel.rs)) builds every
   group-0 binding as a storage buffer and emulates push constants through its uniform ring, so a uniform binding
   compiles under Vulkan and fails pipeline-layout validation on every `WgpuDevice` (browser, iOS). The five `L103`
   templates shipped that way on 2026-09-23 and were caught by
   [`crates/flm-ops/tests/test_l103_gpu_kernels_compile.rs`](../../crates/flm-ops/tests/test_l103_gpu_kernels_compile.rs)
   — the compile-on-a-real-device test of rule 2 exists for exactly this class of defect.
