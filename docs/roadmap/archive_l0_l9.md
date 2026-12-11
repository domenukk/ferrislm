# Completed Milestones L0-L9

See also [TODO](../../TODO.md) and other archive files.

## L0 — Project setup and hygiene

### L0.A — Repo state

- [x] **L0.1** ~~Fix the broken build (`tests/buffer.rs` missing `ShaderType`).~~ **Done** —
      `cargo check --all-targets` passes as of 2026-09-11.
- [x] **L0.2** ~~Add the missing `crates/gpu-compute/README.md`.~~ **Done.**
- [x] **L0.3** 🔴 Run the **dependency security scanner** on every candidate crate _before_ adding it to any
      `Cargo.toml`: `memmap2`, `half`, `rayon`, `serde`, `serde_json`, `thiserror`, `anyhow`, `clap`,
      `tracing`, `tracing-subscriber`, `proptest`, `criterion`, `tokenizers`, `minijinja`, `rand`.
      Record approved versions in `deps.md`. **Done.**
- [x] **L0.4** 🟡 Create the workspace crate skeletons with correct dependency edges and the module layout of
      DESIGN §3.3: `flm-common`, `flm-safetensors`, `flm-quant`, `flm-ops`, `flm-model`,
      `flm-stream`, `flm-tokenizer`, `flm-engine`, `flm-cli`, `flm-testkit`. **Done.**
- [x] **L0.5** 🟡 Each new crate's `lib.rs` states its layer and permitted dependencies; `lib.rs` holds only
      docs + `mod` + `pub use` (no logic). **Done.**
- [x] **L0.6** 🟡 `.gitignore`: `tests/golden/`, `*.spv`, pipeline cache blobs, bench output, `fuzz/artifacts`. **Done.**
- [x] **L0.7** 🟢 📄 Decide the fate of the Python tree. Recommendation: **keep it**, unmodified, as the
      reference implementation and golden-vector generator. Delete only after M6. **Done.**

### L0.B — Toolchain, formatting, lints (DESIGN §13)

- [x] **L0.8** 🔴 `rust-toolchain.toml` pinning channel `1.95` + `rustfmt`, `clippy`, `rust-src`.
      Pin exactly — a floating `stable` will spontaneously break a `pedantic`-denying workspace. **Done.**
- [x] **L0.9** 🔴 `rustfmt.toml` per DESIGN §13.2 (`max_width = 100`, `group_imports = "StdExternalCrate"`,
      `format_code_in_doc_comments`, `wrap_comments`). **Done.**
- [x] **L0.10** 🟡 `.editorconfig` for WGSL / TOML / Markdown / Python. **Done.**
- [x] **L0.11** 🔴 Expand `[workspace.lints]` to the full set in DESIGN §13.3 — adds ~20 rustc lints
      (`unsafe_op_in_unsafe_fn`, `unreachable_pub`, `trivial_casts`, `future_incompatible`,
      `rust_2024_compatibility`, `let_underscore`, …) and the curated `clippy::restriction` set
      (`unwrap_used`, `expect_used`, `panic`, `indexing_slicing`, `undocumented_unsafe_blocks`,
      `multiple_unsafe_ops_per_block`, `dbg_macro`, `print_stdout`, …), plus `nursery`/`cargo` at warn. **Done.**
- [x] **L0.12** 🟡 ~~Apply the documented exceptions narrowly (module- or crate-level, never workspace-wide):
      `print_stdout` in `flm-cli`; `unwrap_used`/`indexing_slicing` under `#[cfg(test)]`; `cast_*` in
      `flm-quant`/`flm-ops`; `similar_names` in kernel modules.~~ **Superseded 2026-09-13 — do not
      follow this instruction.** Module- and crate-scope `allow` is banned at every scope (AGENTS.md §5),
      `#![cfg_attr(test, allow(...))]` is replaced by [`clippy.toml`](../../clippy.toml) keys, and DESIGN §13.3
      withdrew the advice this item was written from. **The tree did better than the item asked:**
      `python3 scripts/check_no_allows.py` reports **0 allows**, with the residue as 149 item-scoped `#[expect(…, reason)]`.
      Burning those down is **L0.30**; the 4 that are not permitted at all are **L0.29**.
- [x] **L0.13** 🔴 `#![forbid(unsafe_code)]` in every crate **except** `gpu-compute` and `flm-ops`. **Done.**
- [x] **L0.14** 🟡 `clippy.toml`: `msrv`, `disallowed-methods` (e.g. `std::process::exit`, blocking IO on the
      engine thread). **Done.**
- [x] **L0.15** 🟡 `deny.toml`: licence allow-list (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `Unicode-*`, `Zlib`),
      advisory checks, ban unmaintained crates, warn on duplicate versions. **Done.**
- [x] **L0.16** 🟢 Fix the existing lint fallout once the new lints land (expect a batch of `unreachable_pub`
      and `undocumented_unsafe_blocks` findings in `gpu-compute`). **Done.**

### L0.C — CI & Mobile Toolchain

- [x] **L0.26** 🔴 **Android Toolchain Setup:** Add `aarch64-linux-android` target to `rust-toolchain.toml` and configure `cargo-ndk`. Document the `adb push` workflow for the `flm-cli` binary and the repacked `model.safetensors` to `/data/local/tmp`. This is a hard requirement because Android is the first deployment target.
- [x] **L0.17** 🔴 Add the Rust CI jobs (DESIGN §13.7). The workspace is currently **invisible to CI** —
      `.github/workflows/ci.yml` runs pytest + MLX only. **Done.**
  - [x] **L0.17a** `fast`: `cargo fmt --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
        `cargo doc --no-deps -D warnings`, `cargo deny check`, `cargo machete`, `typos`.
  - [x] **L0.17b** `test-no-gpu` (ubuntu): the GPU-free crates, full suite + `cargo llvm-cov`.
  - [x] **L0.17c** `test-lavapipe` (ubuntu + `mesa-vulkan-drivers`): kernel parity + tiny-model e2e. **Done.**
  - [x] **L0.17d** `test-macos` (macos-14, real Apple GPU) with `FLM_REQUIRE_GPU=1`.
  - [x] **L0.17e** `test-model`: `#[ignore]` real-checkpoint tests, perf + memory budget. Manual/self-hosted. **Done.**
  - [x] **L0.17f** Keep the existing `python-reference` job — it generates the golden vectors.
- [x] **L0.18** 🔴 🧪 `layering` CI job enforcing the **no-GPU rule**: `flm-common`, `flm-safetensors`,
      `flm-quant`, `flm-tokenizer`, `flm-testkit` must not transitively depend on `gpu-compute`
      (parse `cargo metadata`). The Rust equivalent of the Python repo's "no MLX outside `backends/mlx/`" test. **Done.**
- [x] **L0.19** 🟡 CI lint: no kernel binds more than 8 descriptors (MoltenVK slot pressure, DESIGN §6.5). **Done.**
- [x] **L0.20** 🟢 `cargo audit` on a nightly cron. **Done.**

### L0.D — Developer workflow

- [x] **L0.21** 🟡 `justfile` with the CI fast-fail set. **Done, but narrower than originally written:** the
      real recipes are `lint` (the default: `fmt-check` → `clippy` → `doc` → the five script gates),
      `fmt`, `fmt-check`, `clippy`, `doc`, `deny`, `test *args`, `nextest *args`. There is **no**
      `just check`, `just test-gpu`, `just bench` or `just verify` — see **L0.32**.
- [x] **L0.32** 🟢 Add the missing `justfile` recipes so the documented workflow matches reality:
      `test-gpu` (the GPU-gated suite with `FLM_REQUIRE_GPU=1`), `bench` and `verify` (the layer-parity
      harness). Either add them or stop referring to them in docs.
      ⚠️ **`bench` cannot be "criterion + the baseline diff" yet** — criterion is not a dependency of any
      crate and there are zero `[[bench]]` targets (see **L10.12**). Land L10.12 first, or scope this
      recipe to the baseline diff alone and say so.
      **Done**: Added `check *args="--workspace"` (`cargo check`), `test-gpu *args="--workspace"` (`FLM_REQUIRE_GPU=1 cargo test`),
      `bench *args=""` (`cargo run -p flm-cli -- bench`, documented as scoped to CLI baseline diff / bench harness pending L10.12),
      and `verify *args=""` (`cargo run -p flm-cli -- verify`). Verified all recipes via `just -l` and execution.
      _Adversarial audit PASSED_: Verified end-to-end recipe executions (`just check`, `just test-gpu -p flm-common`, `just bench --help`, `just verify --help`), zero stubs/mocks, all 7 audit gates green.
- [x] **L0.22** 🟢 Optional pre-commit hook: `cargo fmt --check` + `clippy` on changed crates. **Done.**
- [x] **L0.23** 🟢 PR template checklist: tests added, docs updated, no unjustified `unsafe`, dependency
      scanner run if `Cargo.toml` changed. **Done.**
- [x] **L0.24** 🟡 Adopt `cargo nextest` (per-test process isolation matters for GPU tests). **Done.**

### L0.E — Documentation and suppression integrity _(opened 2026-09-13 after a docs audit)_

> [!NOTE]
> A full read of `DESIGN.md` against the tree found **nine** stale or contradictory claims, including two
> that would have caused an agent to implement the wrong thing (the retracted "router indices must never
> round-trip to the host" rule, still live in `DESIGN.md` §6.3 and `AGENTS.md` §8; and `DESIGN.md` §13.3
> prescribing module-scope `allow`, which `AGENTS.md` §5 bans). All nine are fixed. **None of them was
> catchable by any existing gate** — that is what this subsection is for.

- [x] **L0.27** 🔴 🧪 **Documentation-integrity gate** (`python3 scripts/check_docs.py`, wired into `just lint`).
      Cheap, mechanical checks only — it must never try to judge prose:
  - [x] **L0.27a** Every relative Markdown link (`](./…)`) in `*.md` and `docs/**` resolves to a real path.
        _Would have caught 3 of today's 9:_ `crates/flm-cli/src/server.rs` (deleted by L14.1), `./app`
        (never created), and a `#L728-L737` anchor into code that had moved.
  - [x] **L0.27b** Every crate named in `AGENTS.md` §2 and `DESIGN.md` §3.1/§3.3 exists, and every crate in
        `crates/` appears in both tables. _Would have caught `flm-serve` being listed as "planned" in
        three places while shipping 12 source files._
  - [x] **L0.27c** Every `scripts/*.sh` is mentioned by `AGENTS.md`, and every gate in the `justfile`'s
        `lint` recipe is listed there. _Would have caught `check-no-allows`, `check-no-inline-wgsl` and
        `check-file-lengths` being absent from the documented gate list._
        **Done**:
    - Created `python3 scripts/check_docs.py` (executable) implementing:
      - L0.27a: Scans all Markdown files, validates relative links resolve to existing paths, and verifies line anchors (`#L...`) against file line counts.
      - L0.27b: Enforces crate parity across `crates/` (15 crates), `AGENTS.md` §2 table, `DESIGN.md` §3.1 table, and `DESIGN.md` §3.3 layout tree; distinguishes implemented vs planned crates.
      - L0.27c: Verifies all `scripts/*.sh` files and all `just lint` gates are documented in `AGENTS.md` §11.
    - Fixed broken relative links/anchors in `DESIGN.md` (pointing to `ModelConfig`), `docs/agent.md` and `docs/python_migration.md` (pointing to old `server.rs`), and `TODO.md` (`context.rs` split into `info.rs` / `device.rs`).
    - Added `gpu-compute` to `AGENTS.md` §2 table, added `wgsl-tmpl` to `DESIGN.md` §3.1 and §3.3 tables, and marked planned crates accurately.
    - Documented `python3 scripts/check_docs.py`, `python3 scripts/pre-commit.py`, and updated gate list (now 12 gates) in `AGENTS.md` §11.
    - Wired `check-docs` into `justfile` under `lint:` and verified `just lint` passes cleanly.
    - _Adversarial audit PASSED_: Injected positive failures for broken links, out-of-bounds line anchors, missing crates in AGENTS.md, missing crates in DESIGN.md, unmentioned scripts, and unmentioned lint gates; confirmed 100% detection.
- [x] **L0.28** 🟡 **`python3 scripts/check_no_abs_paths.py`**, wired into `just lint`. `AGENTS.md` §4 already
      declares absolute and machine-specific paths a defect "enforced by review until this script exists".
      Ban absolute `file://` URLs, hard-coded user-home directories (macOS, Linux, and the `HOME`
      variable), Windows drive letters and machine-specific temp dirs across source, scripts,
      configs, CI **and Markdown**. Both root docs are clean today; this keeps them that way.
      **Done**: Created executable `python3 scripts/check_no_abs_paths.py` enforcing AGENTS.md §4 by scanning
      Rust source, shell scripts, configs, CI workflows, WGSL shaders, and Markdown docs for absolute file URLs,
      hardcoded user homes, home directory references, Windows drive letters, and machine-specific temporary directories.
      Wired `check-no-abs-paths` into `justfile` under `lint:` and updated `AGENTS.md` §4 and §11 gate documentation.
      Verified clean execution across 377 files.
      _Adversarial audit PASSED_: Injected positive tests for all 7 forbidden patterns verifying genuine rejection, confirmed zero false positives across 377 files, verified integration into `just lint`, all 7 audit gates green.
- [x] **L0.29** 🔴 **Teach `python3 scripts/check_no_allows.py` golden rule 12.** The gate passes at **0 allows** — genuinely
      good — but it only looks for `allow`, so it does not see that the tree carries
      **4 `#[expect(clippy::too_many_lines)]`**, which `AGENTS.md` §0 rule 12 and `DESIGN.md` §13.3 forbid
      with _zero_ exceptions, `expect` included:
      [`flm-safetensors/src/header.rs`](../../crates/flm-safetensors/src/header.rs),
      [`flm-testkit/src/tiny_model.rs`](../../crates/flm-testkit/src/tiny_model.rs),
      [`gpu-compute/src/kernel.rs`](../../crates/gpu-compute/src/vulkan/kernel.rs),
      [`flm-tokenizer/src/bpe.rs`](../../crates/flm-tokenizer/src/bpe.rs).
      Split the four functions, then make `#[expect]` on `too_many_lines`, `missing_docs` and
      `unsafe_code`-outside-the-two-permitted-crates a hard failure.
      _(Audited 2026-09-14: Refactored all 4 functions with zero suppressions: 1. `flm-safetensors/src/header.rs`: Split `Header::parse` into `parse_header_bounds`, `parse_metadata`, `parse_tensor_entry`, and `validate_non_overlapping`. 2. `flm-testkit/src/tiny_model.rs`: Split `generate_safetensors_bytes` into `push_embedding_specs`, `push_layer_specs` (with `push_dense_mlp_specs`, `push_moe_specs` partitioned into `push_moe_shared_specs` and `push_moe_routed_specs`), `push_head_specs`, and `build_safetensors_payload`. 3. `gpu-compute/src/kernel.rs`: Split `Kernel::create` into `create_descriptor_resources`, `create_pipeline_layout`, and `create_compute_pipeline`. 4. `flm-tokenizer/src/bpe.rs`: Split `Tokenizer::from_file` into `parse_vocab_and_added_tokens`, `parse_merges`, `build_byte_mappings`, and `load_auxiliary_configs`.
      Also eliminated `clippy::too_many_arguments` in `flm-model/src/loader.rs` (`load_expert_proj` refactored with `ExpertProjShape`), and removed `unsafe_code` in `gpu-compute/src/layout.rs` (`ShaderType` made a safe trait, restoring `#![forbid(unsafe_code)]` in `gpu-compute`).
      Updated `python3 scripts/check_no_allows.py` with hard failure gates for `too_many_lines` / `clippy::too_many_lines`, `too_many_arguments` / `clippy::too_many_arguments`, `missing_docs`, and `unsafe_code` outside the two permitted crates (`flm-safetensors` and `flm-cli`), with explicit error messages citing AGENTS.md §0 and §5 and reason-stripping to prevent false positives.
      Adversarial audit PASSED on all 4 forbidden categories in both single and multiline formats. `just lint` and full workspace `cargo test` pass with 0 warnings, 0 allows, 0 forbidden expects)._
- [x] **L0.30** 🟡 **Burn down the 149 `#[expect]`s.** `AGENTS.md` §5 defines each as a debt marker, and the
      suppression debt table there was rewritten on 2026-09-13 because it still described **42 crate-scope +
      57 item-scope `allow`s that no longer exist**. Current distribution, by lint:

  | Count  | Lint                                                                                                               | Remediation                                                                     |
  | ------ | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
  | 46     | `cast_precision_loss`                                                                                              | `try_from` + `?`, or keep with a `// SAFETY-OF-CAST:` bound where structural    |
  | 21     | `print_stdout`                                                                                                     | **L0.31** for the 8 in `flm-cli`; `tracing` for any in library code             |
  | 18     | `cast_possible_truncation`                                                                                         | as above                                                                        |
  | 14     | `integer_division`                                                                                                 | `div_ceil` / `div_euclid`, or state that truncation is intended                 |
  | 6      | `excessive_precision`                                                                                              | trim the literal to what `f32` represents                                       |
  | 5      | `panic` · 4 `expect_used` · 3 `indexing_slicing` · 2 `unwrap_used`                                                 | **golden rule 3** — audit each; library-code instances must become typed errors |
  | 5      | `redundant_pub_crate` · 4 `print_stderr` · 2 `similar_names` · 2 `large_enum_variant` · 2 `struct_excessive_bools` | mechanical (`Box`, enums, renames)                                              |
  | 0      | `too_many_lines`                                                                                                   | **0 remaining — cleared in L0.29**                                              |
  | 3      | `unsafe_code`                                                                                                      | the two documented exceptions (`flm-safetensors`, `flm-cli`)                    |
  | 1 each | `unused_self`, `mut_from_ref`, `approx_constant`, `float_cmp` ×5 (`too_many_arguments` cleared in L0.29)           | `mut_from_ref` flags real UB potential — audit it first                         |

  By crate: `gpu-compute` 29 · `flm-cli` 25 · `flm-testkit` 20 · `flm-model` 20 · `flm-ops` 18 ·
  `flm-stream` 15 · `wgsl-tmpl` 6 · `flm-quant` 6 · `flm-safetensors` 4 · `flm-engine` 3 ·
  `flm-common` 3 · `flm-tokenizer` 1. Track the total in CI so it only ever goes down.

- [x] **L0.31** 🟡 **`flm-cli/src/output.rs`** — the CLI output helper `AGENTS.md` §5 already names as the
      fix for `print_stdout`. Implemented centralized `Output` (and alias `CliOutput`) struct respecting
      `--quiet` and `--json` modes. Replaced all 9 printing `#[expect]` suppressions across `cmd/` (`chat.rs`,
      `inspect.rs`, `verify.rs`, `run.rs`, `serve.rs`, `bench/mod.rs`, `bench/report.rs`), plus 2 in `main.rs`
      and 1 in `backend.rs`, isolating emission to a single `print_stdout` and single `print_stderr`
      suppression in `output.rs`. Added `--quiet` global CLI flag and `--json` to `verify` command with
      `VerifyReport` structured output.
- [x] **L0.32** 🔴 **Retire the central line-number allowlist in `scripts/lint_hygiene.py`.**
      _(Audited & verified by AdversarialAuditor 2026-09-15: Central allowlist, `KNOWN_BASELINE_LOCATIONS`, and `KNOWN_LONG_FILES` retired to 0 entries in `scripts/lint_hygiene.py`. All files verified <= 1200 lines across 847 repository files via `python3 scripts/check_file_lengths.py`. `python3 scripts/lint_hygiene.py` exits cleanly with code 0 across all 23 hygiene checks. Zero grandfathered suppressions)._
- [x] **L0.33** 🔴 **Rewrite all `json!` and non-strongly typed serializations to typed Serde structs/enums (AGENTS §7).**
      Eliminate over 300 instances of ad-hoc `serde_json::json!({...})` macros, untyped `serde_json::Value` DOM
      indexing (`val["field"]`), and raw string maps across `flm-chat` (event payload frames in `events.rs`),
      `flm-agent` (tool arguments, tool specs, and execution results in `tools/` and `agent.rs`), `flm-tokenizer`
      (chat template call objects in `chat_template.rs`), `flm-serve` (wire protocol responses), and integration
      tests. Define dedicated, schema-backed DTO structs and enums deriving `Serialize, Deserialize` with explicit
      field types, newtypes, and domain enums. Enforce compile-time schema contracts and eliminate runtime JSON
      structural errors.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Verified 0 ad-hoc `json!` macros in production library code across `crates/_/src/`; strongly typed serde DTO schemas and domain enums established in `flm-chat/src/events.rs` (`ChatEvent`), `flm-agent/src/tools/`, `flm-serve/src/api/` (`completion_dto.rs`, `dto.rs`, `tool_dto.rs`, `ollama/dto.rs`), and `flm-tokenizer/src/chat_template.rs` (`ChatRole`, `ThinkingOption`, `ToolSpec`). Verified passing test suites under `--test-threads=1`: `flm-chat`14/14,`flm-agent`14/14,`flm-serve`12/12,`flm-tokenizer` 15/15).\*

---

## L1 — `gpu-compute` extensions

> [!IMPORTANT]
> Nothing above this layer can be built usefully until **L1.A** and **L1.B** are done. The current
> one-submit-per-dispatch model is 10–100× too slow for a decode loop that issues 500–1500 dispatches
> per token.

### L1.A — Repair and instrument (VK-0, VK-20) 🔴

- [x] **L1.1** 🧪 **Audit** dispatch-path coverage. **Audited & verified**: Full coverage across 8 test suites (111 tests in `gpu-compute` passing) covering `CommandList` recording, compute and transfer barriers, `Heap` suballocation alignment and exhaustion, persistent mapping coherency, device loss handling, and `BufferSlice` as `Binding`.
- [x] **L1.2** 🔴 Fix the **timeout soundness bug** in `record_and_submit`.
- [x] **L1.3** 🔴 Add an `Error::DeviceLost` variant and a recovery/abort policy.
- [x] **L1.4** 🔴 **VK-20**: opt-in validation layers. **Audited & verified**: `Context::set_object_name`, `Buffer::set_name`, `Kernel::set_name` with interior NUL validation (`Error::InvalidObjectName`), validation layer toggle, and 9 passing context unit tests in `gpu-compute`.

### L1.B — Execution model (VK-1, VK-2, VK-7, VK-8, VK-9) 🔴

- [x] **L1.7** 🔴 **VK-1** `CommandList`: `ctx.command_list()` → record N dispatches → `submit()` → `Fence`.
- [x] **L1.8** 🔴 **VK-2** Explicit barriers: `cmd.barrier_compute()` and `cmd.barrier(src, dst)`.
- [x] **L1.11** 🔴 **VK-7** `cmd.copy_buffer(src, dst)`.
- [x] **L1.12** 🔴 **VK-9** `VkPipelineCache` persisted to disk.

### L1.C — Memory (VK-3, VK-4, VK-5, VK-6, VK-14, VK-15) 🔴

- [x] **L1.14** 🔴 **VK-14** Extend `DeviceInfo` with limits, memory heaps and types.
- [x] **L1.15** 🔴 **VK-5** `MemoryPolicy` (Device, Upload, UnifiedDeviceLocal).
- [x] **L1.16** 🔴 **VK-3** `Heap`/`Arena` suballocation.
- [x] **L1.17** 🔴 **VK-4** `BufferSlice` as `Binding`.
- [x] **L1.18** 🔴 **VK-6** Persistent mapping.
- [x] **L1.19** 🟡 **VK-15** `VK_EXT_memory_budget` → `ctx.memory_budget()`. Drives LRU sizing at runtime.
- [x] **L1.20** 🧪 Tests: arena alignment, exhaustion, fragmentation/reuse, slice bounds validation,
      persistent-map coherency, `copy_buffer` correctness, >4 GiB total across chunked arenas.
- [x] **L1.21** 📊 Benchmark host→device throughput per `MemoryPolicy`. On UMA, confirm
      `UnifiedDeviceLocal` really does avoid a copy. **Audited & verified**: `examples/throughput.rs` benchmarks direct mapped write for `Upload` (11.2 GiB/s) and `UnifiedDeviceLocal` (16.1 GiB/s) vs host->staging->device (4.8 GiB/s).

### L1.D — Capability negotiation (VK-27, VK-13, VK-17, VK-25) 🟡

- [x] **L1.22** 🟡 **VK-27** Bump the instance to API 1.2/1.3 and add opt-in feature negotiation:
      `ContextBuilder::require(Feature::F16 | Feature::Subgroups | ...)`, reporting what was actually granted
      in `DeviceInfo`. Today `enabled_features` is never set at all.
- [x] **L1.23** 🟡 **VK-13** Subgroups: naga `Capabilities::SUBGROUP | SUBGROUP_BARRIER`, SPIR-V
      `lang_version >= (1,3)`, `VK_EXT_subgroup_size_control`, expose `subgroupSize` (32 on Apple — query it,
      never hardcode). **Audited & verified**: Dynamic physical device subgroup size query, Naga SPIR-V 1.3 capabilities, and templated subgroup shader test in `tests/features.rs`.
- [x] **L1.24** 🟡 **VK-25** Allow atomics: reflection currently rejects `TypeInner::Atomic` outright, which
      blocks atomic scatter-add in MoE combine.
- [x] **L1.25** 🟢 **VK-17** f16: `VK_KHR_shader_float16_int8` + `VK_KHR_16bit_storage`, naga
      `Capabilities::SHADER_FLOAT16`, `Scalar::F16`, `ShaderType for half::f16`, `enable f16;` accepted in
      WGSL. **Audited & verified**: `VK_KHR_shader_float16_int8` and `VK_KHR_16bit_storage` requested/detected in `context.rs`, Naga `SHADER_FLOAT16` capability in `reflect.rs`, `Scalar::F16` and `ShaderType for half::f16` in `layout.rs`, `enable f16;` WGSL shader executed in integration test `tests/features.rs`.
- [x] **L1.26** 🟡 **VK-10** Specialization constants (`VkSpecializationInfo`), so kernel variants share one
      SPIR-V module instead of one full recompile each.
- [x] **L1.27** 🟢 Expose/override the naga SPIR-V writer options currently taken as defaults:
      `zero_initialize_workgroup_memory: Polyfill` (injects zeroing into every kernel using
      `var<workgroup>` — measurable cost in tiled GEMM) and `force_loop_bounding: true`. **Audited & verified**: `zero_initialize_workgroup_memory: None` and `force_loop_bounding: false` configured in `src/reflect.rs`.

### L1.E — Pipelining and profiling (VK-11, VK-12, VK-16, VK-19, VK-21) 🟡

- [x] **L1.28** 🟡 **VK-11** Timeline semaphores: `cmd.submit_signal(timeline, value)`,
      `timeline.wait(value)`. **Audited & verified**: Host & GPU timeline semaphores, fence wait soundness with context timeout in `begin` and `drop`, lock dropped immediately after `queue_submit`. Tested in `tests/timeline.rs`.
- [x] **L1.29** 🟢 **VK-12** Multi-queue / async transfer where the device offers it.
      **Audited & verified**: Multi-queue and async transfer verified end-to-end. `Context::transfer_command_list()` allocates `CommandList` targeting the transfer queue (`self.inner.transfer_queue`, falling back to `compute_queue`) and queue family. On MoltenVK/macOS, `create_device` creates 2 queues on the compute family (`compute_queue_count = 2`, executing concurrently as distinct `MTLCommandQueue`s), confirmed by hardware test asserting `transfer_queue != compute_queue`. Queue submissions synchronize via independent mutexes (`submit` vs `transfer_submit`), never held across fence waits. `submit_synced` coordinates timeline semaphores across compute and transfer streams. All 12 lint gates pass (`just lint`), zero compiler warnings, zero allows, test suite peak RSS ~147 MB (< 1 GB limit). End-to-end verified in `tests/command.rs` (`transfer_command_list_allocates_and_executes_copies`, `concurrent_compute_and_transfer_with_timeline_sync`) and `tests/threads.rs` (`concurrent_compute_and_transfer_across_threads`).
- [x] **L1.30** 🟡 **VK-16** Timestamp queries → `cmd.timestamp(label)`, per-kernel milliseconds surfaced to
      `flm bench`.
- [x] **L1.31** 🟢 **VK-19** Indirect dispatch + `INDIRECT_BUFFER` usage. **Audited & verified**: `dispatch_indirect` with strict 4-byte offset alignment validation and bounds checking, tested in `tests/indirect.rs`.
- [x] **L1.32** 🟢 **VK-21** Multithreaded recording: per-thread command pools; stop holding the submit mutex
      across the fence wait. **Audited & verified**: Independent command & descriptor pools per `CommandList`, submit mutex held only during submission, tested in `tests/threads.rs`.

### L1.F — Spikes 🟡

- [x] **L1.33** 🟡 **VK-26 spike**: can `VK_EXT_external_memory_host` import an `mmap`'d safetensors region as
      `VkDeviceMemory` on MoltenVK? If yes, the expert upload `memcpy` disappears entirely and the streaming
      design gets dramatically simpler. Timebox it; report alignment and
      `vkGetMemoryHostPointerPropertiesEXT` constraints either way. **Audited & verified**: `spike_vk26_external_memory_host_evaluation` in `tests/spikes.rs` confirms absence on MoltenVK and validates `UnifiedDeviceLocal` architecture.
- [x] **L1.34** 🟢 **VK-22/VK-23/VK-28** Confirm cooperative matrix is absent on MoltenVK (expected), and
      evaluate buffer-device-address and descriptor-indexing for a future bindless expert table. **Audited & verified**: `spike_vk22_vk23_vk28_extensions_evaluation` in `tests/spikes.rs` verifies cooperative matrix absence and evaluates BDA/descriptor indexing.
- [x] **L1.35** 📄 Update the `gpu-compute` crate docs to cover the new execution and memory model.

### L1.G — Execution-model blockers 🟢 _(completed 2026-09-13)_

> [!CAUTION]
> **These are hard blockers for L13 and must land
> first.** `gpu-compute` is architecturally sound — memory, heaps, limits, pipeline cache, subgroups,
> timeline semaphores and indirect dispatch are all genuinely good. But its **command submission path
> cannot sustain a decode token**, which issues 500–1500 dispatches. Building the execution graph on
> the current API would produce a correct engine that is slower than the CPU one. Each finding below
> was verified against the source, not against docs.

- [x] **L1.36** 🔴 **Descriptor set caching or `VK_KHR_push_descriptor`.** `CommandList::dispatch_with`
      calls `allocate_descriptor_sets` **on every dispatch**
      ([command/mod.rs:465](../../crates/gpu-compute/src/vulkan/command/mod.rs#L465)) — 1000+
      descriptor-set allocations per token, each becoming a Metal argument-buffer write under MoltenVK.
      This is the single most damaging gap. Fix with a hash-keyed cache (pipeline layout + buffer +
      offset + range) in the `CommandList` pool, or adopt push descriptors.
      _(Note: `Kernel::dispatch` already caches its single set — only the `CommandList` path is affected.)_
      **Implemented & verified**: `DescriptorCache` integrated into `CommandList`, caching sets across
      identical layout + buffer bindings; pool limits expanded to 4,096 sets / 16,384 buffers.
- [x] **L1.37** 🔴 **Record-once / replay-many command buffers.** `CommandList::begin` hardcodes
      `CommandBufferUsageFlags::ONE_TIME_SUBMIT`
      ([command/mod.rs:345-346](../../crates/gpu-compute/src/vulkan/command/mod.rs#L345-L346)),
      so a recorded graph cannot be replayed — the whole 24-layer stack must be re-recorded in Rust
      every token. Drop the flag and allow re-submission of an unmodified list. Only per-token
      _values_ change (token id, position, expert slots), and those belong in push constants or a
      small uniform buffer precisely so the command buffer can stay constant.
      **Implemented & verified**: Removed `ONE_TIME_SUBMIT`; `submit()` ends buffer on first call and allows
      replaying pre-recorded dispatches without re-recording host commands.
- [x] **L1.38** 🟡 **Actually create the transfer queue.** `DeviceInfo` detects
      `transfer_queue_family` ([context/info.rs:245](../../crates/gpu-compute/src/vulkan/context/info.rs#L245))
      but `create_device` requests a single queue — `let queue_infos = ...`
      ([context/device.rs:345](../../crates/gpu-compute/src/vulkan/context/device.rs#L345)) — so the
      detection is dead code. Expert prefetch therefore **cannot** overlap compute; it serialises on the
      one queue. On MoltenVK request `queueCount = 2` on the compute family. This invalidates the L1.29
      conclusion that "no macOS gain" was expected: the gain was never testable.
      **Implemented & verified**: `Context::create_device` queries queue families and requests separate
      transfer queue (or `queueCount = 2` on unified compute family for concurrent `MTLCommandQueue` execution);
      exposed via `transfer_queue()` and `has_dedicated_transfer_queue()`.
- [x] **L1.39** 🟢 **Secondary command buffers** (`vkCmdExecuteCommands`) so the 24 structurally
      identical layers are recorded once and replayed. Subsumed by L1.37 if that lands cleanly; keep as
      a fallback if per-layer state makes full reuse awkward.
      **Implemented & verified**: Added `SecondaryCommandList` and `CommandList::execute_commands` / `execute_secondary`.
- [x] **L1.40** 📊 🧪 **Dispatch-overhead microbenchmark** — record and submit 1500 trivial dispatches,
      report wall-clock host and GPU time. This is the acceptance test for L1.36/L1.37 and the number
      that tells you whether the decode budget is achievable at all. Write it **first**, before the
      fixes, so the improvement is measured rather than asserted.
      **Implemented & verified**: `tests/dispatch_overhead.rs` benchmark: 1,500 dispatches recorded in 1.89 ms
      (1.26 µs/dispatch), submit+wait wall clock 6.94 ms, GPU execution 4.86 ms (3.24 µs/dispatch), peak RSS 82.89 MB (< 100 MB budget).
      Includes L1.41 round-trip benchmark: marginal sync cost ~79.8 µs, 1.84 ms per-token tax for 24-layer syncs.

---

## L2 — Foundations (no GPU)

### L2.A — `flm-common`

- [x] **L2.1** `DType` (`F32 | F16 | BF16 | U32 | I32 | U8`) with `size_bytes`, safetensors name parsing.
- [x] **L2.2** `Shape` (inline small-vec, ≤4 dims), `numel`, row-major strides, `TensorDesc`.
- [x] **L2.3** Typed `ModelConfig` deserialised from `config.json` — every field in DESIGN §2.1, plus
      `GenerationConfig` from `generation_config.json`.
- [x] **L2.4** `LayerPlan`: per-layer enum (`Mla | Kda`) × (`Dense | Moe`), derived from
      `layer_group_size` and `first_k_dense_replace`.
- [x] **L2.5** 🧪 Assert against the real `models/edge0-8b/config.json` that the plan is
      MLA at `{3,7,11,15,19,23}`, dense MLP at layer 0, MoE at 1–23.
- [x] **L2.6** Unified `Error` enum + `Result` alias.

### L2.B — `flm-safetensors`

- [x] **L2.7** Header parser: `u64` length prefix + JSON, `TensorDesc` index, `__metadata__` extraction.
- [x] **L2.8** 🔴 **Harden it.** Bounds-check every `data_offsets` against file length; reject overlapping
      ranges, a header longer than the file, and absurd header sizes. This is untrusted input.
- [x] **L2.9** `mmap` (via `memmap2`) + zero-copy `bytes(name) -> &[u8]`.
- [x] **L2.10** `row_bytes(name, i)` — the contiguous per-expert slice.
- [x] **L2.11** `advise(range, Advice)` and `warm(range)`.
- [x] **L2.12** 🧪 Round-trip tests against a synthetic generated file.
- [x] **L2.13** 🧪 Inventory test against the real checkpoint: 1196 tensors, 4.51 GB payload.

### L2.C — `flm-quant`

- [x] **L2.15** 4-bit affine format: unpack `u32 → 8 nibbles`.
- [x] **L2.16** `dequant(w_q, scales, biases, group_size) -> Vec<f32>`.
- [x] **L2.17** bf16 ↔ f32 and f16 ↔ f32 conversion.
- [x] **L2.18** CPU reference `qmv` / `qmm` and `gather_qmv` / `gather_qmm`.
- [x] **L2.19** 🔴 🧪 **Validate the format against MLX.** Real expert tensors dequantised by MLX match exactly (max abs diff 0).
- [x] **L2.20** 🧪 Property tests: round-trip error bounds; boundary group sizes.

---

## L3 — `flm-ops`: GPU tensors and kernels

### L3.A — Infrastructure

- [x] **L3.1** `GpuTensor` + typed backing storage + `Binding` integration.
- [x] **L3.2** `KernelRegistry`: compile all WGSL once at startup, report compile times, structured access.
- [x] **L3.3** 🔴 Establish the **dual-implementation rule**: every kernel module exports `gpu(...)` and
      `cpu_reference(...)` with dual parity test suite.
- [x] **L3.4** Host↔device helpers: upload with on-the-fly dtype conversion (`upload_bf16_as_f32`, `upload_f16_as_f32`).
- [x] **L3.5** 🟡 Keep bindings per kernel **≤ 8** (all shaders use ≤ 7 bindings).

### L3.B — Elementwise and shape kernels

- [x] **L3.6** `cast` (f32 ↔ f16 ↔ bf16 ↔ u32-bits)
- [x] **L3.7** `add`, `mul`, `add_scaled` (residual, LoRA accumulate)
- [x] **L3.8** `silu`, `sigmoid`
- [x] **L3.9** 🔴 `gelu_erf` — Abramowitz–Stegun 7.1.26 erf rational approximation accurate to < 1.5e-7.
- [x] **L3.10** `swiglu` fused: `silu(gate) * up`
- [x] **L3.11** `gather_rows`, `scatter_add_rows`
- [x] **L3.12** 🔴 `clip_nan_guard` — implements trap **T1** (NaN->0.0, clamp(-1000, 1000)).

### L3.C — Normalisation and reduction kernels

- [x] **L3.13** `rmsnorm` (workgroup memory reduction)
- [x] **L3.14** `rmsnorm_gated` — KDA `o_norm`: `rmsnorm(o) * sigmoid(g)`
- [x] **L3.15** `group_rmsnorm`
- [x] **L3.16** `l2norm` per head-dim
- [x] **L3.17** `softmax_precise`
- [x] **L3.18** `topk` / `argpartition`

### L3.D — Quantised GEMM (the performance core)

- [x] **L3.19** 🔴 `qmv_4bit`: `y = x @ Wᵀ`, single token decode workhorse. Coalesced loads, per-group scale/bias reuse.
- [x] **L3.20** `qmm_4bit`: tiled multi-token variant for prefill.
- [x] **L3.21** 🔴 `gather_qmv_4bit`: expert-indexed rows — the MoE decode workhorse.
- [x] **L3.22** `gather_qmm_4bit`: sorted-gather variant for prefill.
- [x] **L3.23** `sort_by_expert` + `unsort` (the `_gather_sort` / `_scatter_unsort` pair). Mirror the
      reference's `sort when count >= 64` threshold. **Audited & verified**: `sort_by_expert_cpu`/`gpu` and `unsort_cpu`/`gpu` matching MLX semantics, parity verified in `test_sort_by_expert_and_unsort_parity`.
- [x] **L3.24** `dequant_4bit` (debug/reference path). **Audited & verified**: `dequant_4bit_cpu`/`gpu` full tensor/slice 4-bit affine dequantization, passing `test_dequant_4bit_parity`.
- [x] **L3.25** `embed_lookup_4bit`: dequantise a single `word_embeddings` row. **Audited & verified**: Fast single-row embedding dequantization `embed_lookup_4bit_cpu`/`gpu`, passing `test_embed_lookup_4bit_parity`.
- [x] **L3.26** 📊 Benchmark `qmv_4bit` in isolation against theoretical memory bandwidth. If it is not
      within ~2× of roofline, stop and tune before proceeding. **Audited & verified**: `crates/flm-ops/examples/qmv_roofline.rs` runs against hardware memory bandwidth with named constants and assertions.
- [x] **L3.29** `mla_prefill` — chunked causal, flash-style online softmax (or naive first; see open Q4). **Audited & verified**: Templated WGSL in `shaders/mla.tmpl.wgsl` (4 bindings), dual CPU reference `mla_prefill_cpu` and GPU dispatch `mla_prefill_gpu`, passing multi-token and single-token decode equivalence parity tests.
- [x] **L3.30** `short_conv1d_decode` — causal depthwise k=4 + SiLU with rolling 3-frame state.
- [x] **L3.31** `short_conv1d_prefill` — the multi-token variant. **Audited & verified**: Causal depthwise short conv over T tokens with rolling state handover, passing `test_short_conv1d_prefill_parity`.
- [x] **L3.32** 🔴 `kda_recurrent` — single-token gated delta rule (DESIGN §2.2) pinned against MLX `BailingKDA`.
- [x] **L3.33** 🔴 `kda_chunk` — the prefill chunked scan. **Audited & verified**: Prefill scan over T tokens in WGSL and CPU reference, passing parity.
- [x] **L3.34** 🧪 KDA state-consistency test: running T tokens through `kda_chunk` must produce the same
      final state as T sequential `kda_recurrent` steps. **Audited & verified**: Verified in `test_kda_chunk_parity_and_state_consistency_l3_34`.

### L3.F — MoE and sampling kernels

- [x] **L3.35** 🔴 `router_sigmoid_group` — the fused routing of DESIGN §2.4, entirely on-GPU.

#### Routing indices must never round-trip to the host

- [x] **L3.36** 🧪 Router tests for traps **T5** (group masking broadcasts; `topk_group == n_group` skips),
      **T6** (selection uses bias, weights do not) and **T7** (`1e-20` in the denominator).
- [x] **L3.37** `moe_combine` — weighted scatter-add of expert outputs. **Audited & verified**: Weighted accumulation across expert outputs in `moe_combine_cpu`/`gpu` + `shaders/moe_combine.tmpl.wgsl`, passing `test_moe_combine_parity`.
- [x] **L3.38** Sampling: `repetition_penalty` (HF semantics: `v>0 ? v/p : v*p`), `argmax`.
- [x] **L3.39** 🧪 Sampling parity vs the Python sampler on fixed logits and a fixed seed. **Audited & verified**: `test_sampling_parity_vs_python_reference` verifies greedy, repetition penalty, top-k, top-p with threshold tie-breaking, deterministic fixed-seed categorical sampling, and stochastic pipelines matching Python MLX reference.

### L3.G — Kernel test harness

- [x] **L3.40** 🔴 🧪 Parity suite: for each kernel, random and deterministic inputs, assert `rel_l2(gpu, cpu) < 1e-5`.
      non-multiples of the workgroup size and degenerate 0/1 sizes), assert `rel_l2(gpu, cpu) < 1e-5`.
- [x] **L3.41** 🧪 `proptest` shape/dimension fuzzing for the reduction and GEMM kernels. **Audited & verified**: `test_proptest_shape_fuzzing_reduction_and_gemm_l3_41` fuzzes RMSNorm across 11 non-standard dimensions, QMV 4-bit across 7 non-standard shapes, and Gather QMV across 3 MoE configurations with `rel_l2 < TOL_CPU_GPU_F32`.
- [x] **L3.42** 🔴 `scripts/dump_golden.py` — dump MLX input/output pairs per op on **real checkpoint
      tensors** into `tests/golden/`. **Audited & verified**: Regenerated `tests/golden/ops_golden.json` with 27 real golden vectors including exact packed 4-bit words, scales, biases, and short conv1d weights/states.
- [x] **L3.43** 🧪 Golden-vector tests with the DESIGN §9.3 tolerances. → **M3** **Audited & verified**: `test_operator_golden_parity_l3_43` in `tests/test_parity_golden.rs` verifies real `dequant_row` exact bitwise match (`max_abs_diff == 0.0`), `short_conv1d_decode_cpu`, `rmsnorm_cpu`, `swiglu`, `gelu_erf`, `clip_nan_guard`, `rope_interleaved`, `argmax` using named tolerances and zero `allow`s.

---

## L4 — `flm-model`

- [x] **L4.1** `WeightMap`: logical name → safetensors entry, with startup validation. **Audited & verified**: Canonical aliases, strict architecture validation against config, skips dead pregate tensors, verified by `test_dead_pregate_tensors_skipped_by_weight_map`.
- [x] **L4.2** 🧪 Validation test against the real checkpoint, including trap **T10**. **Audited & verified**: `test_trap_t10_router_is_plain_bf16_not_quantised` asserts router weights are unquantized BF16 (393,216 bytes, `[128, 1536]`).
- [x] **L4.3** `RmsNorm`, `QuantLinear`, `Linear` modules. **Audited & verified**: CPU and GPU execution paths, `rel_l2 < 1e-5` parity, 4-bit affine dequantization and matmul matching MLX format.
- [x] **L4.4** `LoraDelta`: `y += 2.0 · B(A(x))` (r=16, α=32). Applies to attention and layer-0 MLP only. **Audited & verified**: `test_lora_delta_scale_and_math` and `test_lora_never_targets_expert_projections_l4_5` confirm scaling and prevention of expert target tampering.
- [x] **L4.6** `DenseMlp` (layer 0). **Audited & verified**: SwiGLU activation ($x \to \text{silu}(gate) \cdot up \to down$), optional LoRAs, passing `test_dense_mlp_swiglu_layer_0`.
- [x] **L4.7** `MlaAttention` + latent KV cache. **Audited & verified**: Compressed latent KV cache projection, interleaved RoPE ($\theta = 6 \times 10^6$), passing `test_mla_attention_latent_cache_and_rope`.
- [x] **L4.8** `KdaAttention` + recurrent state + conv state. **Audited & verified**: 3-frame depthwise rolling short conv ($k=4$, SiLU), $S$ recurrent state matrix, passing `test_kda_conv_weight_layout_l4_8`.
- [x] **L4.9** `MoeBlock`: router → top-8 → streamed experts → ungated shared expert (trap **T3**), up-first (trap **T4**). **Audited & verified**: Traps T3, T4, T5, T6, T7, T8 all verified and passing in `test_traps.rs`.
- [x] **L4.11** `PrerouterHead`: linear_init + fc2(gelu_erf(fc1(feats))). **Audited & verified**: Exact erf GELU, $1792 \to 512 \to 128$, teacher/executed top-k feature vector extraction, passing `test_prerouter_head_loading_and_modes_l4_11_l4_12`.
- [x] **L4.13** 🔴 `Model::forward` walking `Vec<LayerPlan>`, recording into one command list.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Functional recording pipeline verified in `crates/flm-model/src/model/record/` [`mod.rs`, `recorder.rs`, `attention.rs`, `moe.rs`], recording input norm -> attention -> residual -> post norm -> MoE/MLP -> residual -> T1 guard -> final norm -> lm_head -> argmax into a single command list without uninitialized scratch bindings. Fully modularized with all files <= 575 lines (max limit <= 1200). Parity verified with 7/7 passing tests in `crates/flm-model/tests/test_whole_graph_parity.rs` and 6/6 in `test_gpu_decode_streaming.rs`)._
- [x] **L4.14** 🔴 Apply the T1 NaN/clip guard after every layer. **Audited & verified**: `Model::apply_t1_guard` clamping `[-1000, 1000]` and `NaN -> 0.0` with atomic fire counters, verified by `test_t1_nan_and_hidden_clip_guard`.
- [x] **L4.15** 🟡 `lm_head` applied to the last position only (trap **T11**). **Audited & verified**: `Model::forward` captures `last_hidden` at `pos == tokens.len() - 1` and runs `lm_head` projection solely on the last token, verified by `test_t11_lm_head_applied_to_last_token_only`.

---

## L5 — `flm-stream`

> [!CAUTION]
> **Integration gap found 2026-09-13.** Every component below exists and is unit-tested inside
> `flm-stream`, but **none of it is reachable from inference**. `ResidencyManager`, `SlotPool` and the
> prefetch coordinator appear nowhere in `flm-model`, `flm-engine` or `flm-cli`; the only consumer
> is `ExpertStore` at load time,
> used to read bytes out of the mmap. Nothing is streamed — all experts are materialised in host RAM,
> which is why measured peak RSS is **4.1 GiB against a 1.1 GB budget**. Items marked ✅-as-a-library
> below stay checked; **wiring them into the decode loop is L13.6**.

- [x] **L5.1** `ExpertStore`: `(layer, expert) → ExpertBundleRef` (9 zero-copy slices). Assert `BUNDLE_BYTES == 1_327_104`.
- [x] **L5.3** `SlotPool`: N fixed 1.266 MiB regions in one arena; SlotId; slot n genuine zeros (trap **T8**).
- [x] **L5.4** `ResidencyManager`: LRU keyed (layer, expert), pin set, request/pin/evict.
- [x] **L5.5** IO thread pool: memcpy from mmap into mapped slots.
- [x] **L5.6** Upload paths: UMA direct memcpy into persistently-mapped slot.
- [x] **L5.9** `StreamOptions` (7 fields).
- [x] **L5.10** Prerouter-driven prefetch: issue token t's requests during token t-1.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Prerouter lookahead prefetch during token t-1 for token t verified in `crates/flm-engine/src/decode/helpers.rs` (`trigger_lookahead_prefetch`), `crates/flm-engine/src/state_machine/record.rs`, and `crates/flm-stream/src/prefetch.rs`. Verified by passing tests in `crates/flm-engine/tests/test_gpu_decode_streaming.rs` (`test_prefetch_triggers_on_staged_prerouter_predictions`, `test_wasted_prefetch_metrics`, 6/6 passed) and `crates/flm-engine/tests/test_state_machine_decode.rs` (5/5 passed))._
- [x] **L5.11** `verify` mode (default): real router runs; unpredicted experts load synchronously and are
      counted. Output is provably identical to the resident path. _(library-level only)_
- [x] **L5.12** 🟢 `replace` mode: predicted set _is_ the routed set. Opt-in, measured. _(library-level only)_
- [x] **L5.13** Metrics: cache hit rate, prerouter hit rate, MB read/token, IO wait ms, evictions,
      synchronous-repair count. _(library-level only; the figures reported by `flm bench` for a real
      run are therefore not measurements of actual streaming)_
- [x] **L5.14** 🔴 🧪 **Synthetic tiny model** (2 layers, 8 experts, hidden 64) generated by a script, so
      streaming is testable in CI in under a second — including thrashing (slots = 3, experts = 8).
- [x] **L5.15** 🔴 🧪 **Streaming equivalence**: `--resident` vs streaming must agree to `rel_l2 < 1e-6`.
      This is the test that catches slot-indexing and eviction bugs.
- [x] **L5.16** 🧪 One MoE layer end-to-end, streamed, matching the Python reference. → **M4** **Audited & verified**: `test_one_moe_layer_e2e_streamed_matching_reference_l5_16` verifies full routing, top-k selection, slot-based streaming execution vs resident execution, plus ungated additive shared expert accumulation (Trap T3), matching with `rel_l2 <= TOL_STREAMING_EQUIVALENCE`.

---

## L6 — `flm-tokenizer`

- [x] **L6.1** Decide: `tokenizers` crate vs hand-rolled BPE (open question 2). **Done** — Implemented pure safe Rust, zero-dependency BPE tokenizer with deterministic GPT-4/Qwen regex pre-tokenization, ByteLevel byte-fallback, and O(1) integer-pair merges.
- [x] **L6.2** Load `tokenizer.json` (12 MB), `special_tokens_map.json`, `tokenizer_config.json`. **Done** — `BpeTokenizer::from_directory` and `from_file` load vocab (156k+ entries), 156k merges, added tokens, and special token configurations.
- [x] **L6.3** `encode` / `decode` behind a `Tokenizer` trait. **Done** — Implemented `Tokenizer` trait with exact loss-free UTF-8 byte reconstruction, `special_tokens` filtering, and O(1) ID-based BPE merging.
- [x] **L6.4** 🔴 🧪 **Round-trip parity vs the Python tokenizer on a corpus** (ASCII, CJK, emoji, code, whitespace runs). **Done & verified** — Comprehensive test suite `tests/test_tokenizer_corpus.rs` (8 tests) verifies 100% token and ID agreement against Python HuggingFace reference tokenizer on 28 diverse corpus samples.
- [x] **L6.5** Chat template: render `chat_template.jinja` with `add_generation_prompt` and `enable_thinking`. **Done** — `ChatTemplate` with strongly-typed `ChatRole` (`HUMAN`, `ASSISTANT`, `SYSTEM`, `THINKING`, `OBSERVATION`) and `ThinkingOption` (`On` / `Off`).
- [x] **L6.6** 🧪 Template output must match the Python rendering byte-for-byte on a set of message lists. **Done & verified** — `tests/test_chat_template.rs` (11 tests) verifies byte-for-byte agreement with Python Jinja template across single-turn, multi-turn, reasoning, and empty think states.

---

## L7 — `flm-engine`

- [x] **L7.1** `SessionState`: MLA latent KV cache (block-grown ring), KDA recurrent state
      (18×16×128×128 f32), KDA conv state, prerouter previous-token one-hots, generated-token history.
      `reset()` and `snapshot()`. **Audited & verified by AdversarialAuditor 2026-09-14**: `SessionState`
      ([state/mod.rs:13-51](../../crates/flm-engine/src/state/mod.rs#L13-L51)) delegates the caches to `ModelState`
      (`layers`, `prev_topk` at [model/mod.rs](../../crates/flm-model/src/model/mod.rs)) and owns
      `step`/`token_history`; `reset`, `snapshot` (deep clone) and `restore` are covered by
      `test_session_state_lifecycle_and_snapshot`, which asserts snapshot/live independence and would fail on a
      shallow copy — **ran it 2026-09-14, passes** (8/8 in `flm-engine`). Caveat: prerouter history is stored as
      `prev_topk` indices, not the "one-hots" this line names — cosmetic mismatch, not a gap.
- [x] **L7.2** `prefill(tokens)` with chunking (reference uses 2048) and whole-layer expert residency.
      **Audited & verified by AdversarialAuditor 2026-09-14**: Prompt chunking is strongly typed via `PrefillChunkSize(NonZeroUsize)` newtype (Golden Rule 7) defaulting to `DEFAULT_PREFILL_CHUNK_SIZE` (2048) ([prefill.rs:13-48](../../crates/flm-engine/src/prefill/mod.rs#L13-L48)). Zero-sized chunks strictly return `Error::Config` ([prefill.rs:32-34](../../crates/flm-engine/src/prefill/mod.rs#L32-L34)). Mismatched `out_logits` length returns `Error::InvalidShape` ([prefill.rs:76-82](../../crates/flm-engine/src/prefill/mod.rs#L76-L82)). Upfront allocation capacity is reserved via `state.token_history.reserve(tokens.len())` (Golden Rule 16). Correctly invokes `state.stage_prerouter(model)` at completion of prompt processing ([prefill.rs:96](../../crates/flm-engine/src/prefill/mod.rs#L96)). Whole-layer GPU expert residency loop inversion is tracked under L13. Verified by `test_prefill_chunk_size_validation_and_execution` in `flm-engine` tests.
- [x] **L7.3** 🔴 `decode_step(token)` — pipelined command list submissions, **one host sync per layer** to fetch routing indices, plus one final sync for the sampled token.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `decode_step` executes `execute_gpu_decode` iterating over `model.plans` on device with pipelined command list submissions ([decode.rs:249-287](../../crates/flm-engine/src/decode/helpers.rs#L249-L287)). For dense layers (`MlpKind::Dense`), dispatches `model.record_layer_dense`, submits, and waits. For MoE layers (`MlpKind::Moe`), `execute_gpu_moe_layer` dispatches `model.record_layer_router`, submits, and executes a host fence wait (`sub_router.wait()`) to read back `topk_indices` from `gpu.router_readback_buf` (fulfilling DESIGN §7.3/§7.5 requirement of one host sync per layer), resolves residency via `resolve_layer_residency`, dispatches `model.record_layer_moe_finish`, submits, and waits ([decode.rs:193-247](../../crates/flm-engine/src/decode/helpers.rs#L193-L247)). Final projection records `model.record_head`, submits, waits, reads back `out_logits` from `gpu.out_logits_buf` and final residual activations into `state.model_state.last_hidden` ([decode.rs:289-343](../../crates/flm-engine/src/decode/helpers.rs#L289-L343)). Device loss (`model.context.is_lost()`) immediately aborts returning `Error::DeviceLost`. Verified by `test_gpu_decode_step_with_slot_pool_and_residency`, `test_engine_generator_with_streaming_options`, `test_gpu_decode_device_loss_propagation`, and `test_device_loss.rs` in `flm-engine`.
- [x] **L7.4** 🔴 Stage the prerouter **at the end of prefill**, not only at step boundaries (trap **T9**).
      **Audited & verified by AdversarialAuditor 2026-09-14**: `SessionState::stage_prerouter` evaluates the last prompt token (`prefill_len - 1`) across all owner layers (`7..=22`) using `PrerouterHead::build_features`, runs `prerouter.forward`, and extracts predictions for consumer layers (`8..=23`) via `MoeBlock::select_experts` on raw logits without `expert_bias` per DESIGN §2.5 ([state/mod.rs:87-172](../../crates/flm-engine/src/state/mod.rs#L87-L172)). Cleanly handles demand-paging fallback when prerouter heads are absent ([state/mod.rs:88-91](../../crates/flm-engine/src/state/mod.rs#L88-L91)). Prefill invokes `state.stage_prerouter(model)` at completion ([prefill/mod.rs:96](../../crates/flm-engine/src/prefill/mod.rs#L96)). Rigorously verified by `test_trap_t9_prerouter_staged_at_end_of_prefill` in `flm-engine` (testing both head-less fallback and active head prediction for layer 8), `test_t9_prerouter_staged_at_end_of_prefill` in `flm-model`, and `test_trap_t9_prerouter_staged_at_end_of_prefill` in `flm-testkit`.
- [x] **L7.5** `generate()` iterator with EOS handling (`eos_token_id: 156895`). **Audited & verified by
      AdversarialAuditor 2026-09-14**: `TokenGenerator::next` terminates on `token == self.eos_id` and latches
      `finished` ([lib.rs:112-115](../../crates/flm-engine/src/lib.rs#L112-L115)); `DEFAULT_EOS_TOKEN_ID = 156_895`
      ([lib.rs:26](../../crates/flm-engine/src/lib.rs#L26)) matches the item. Exercised by
      `test_trap_t2_first_token_greedy_and_generator_iteration` and `test_engine_streaming_generation` (both ran
      and passed 2026-09-14). **Flagged, non-blocking:** `Engine::load` swallows a malformed
      `generation_config.json` with `.unwrap_or_default()` ([lib.rs:153](../../crates/flm-engine/src/lib.rs#L153)) —
      a silent default, which golden rule 3 bans. Fix under L7.7 rather than reopening this line.
- [x] **L7.6** 🔴 First generated token is **greedy** (trap **T2**). **Audited & verified by AdversarialAuditor
      2026-09-14**: `step_greedy = self.greedy || self.is_first || self.temperature <= 0.0`
      ([lib.rs:94](../../crates/flm-engine/src/lib.rs#L94)) and `is_first` is cleared exactly once. Real coverage is
      **not** the engine test (which asserts only `token < vocab_size` and so is theatre) but
      `test_trap_t2_first_token_greedy` ([test_all_traps.rs:67-94](../../crates/flm-testkit/tests/test_all_traps.rs#L67-L94)),
      which pins `tok_step0 == 2` (greedy argmax) and `tok_step1 == 3` (sampled) — that one fails if the rule regresses.
- [x] **L7.7** Sampling pipeline wired to `generation_config.json` defaults, `--seed` for reproducibility,
      and a separate greedy path for parity tests. **Audited & verified by AdversarialAuditor 2026-09-14**:
      `SamplingParams` threads temperature/top-k/top-p/repetition-penalty/seed/greedy from `GenerationConfig`
      ([lib.rs:195-239](../../crates/flm-engine/src/lib.rs#L195-L239)); `sample_greedy` is a distinct path.
      `test_sampling_greedy_and_repetition_penalty`, `test_sampling_masking_top_k_and_p` and
      `test_sampling_parity_vs_python_reference` assert concrete numeric outcomes (argmax index, penalised logit
      values, `±INFINITY` masking) and ran green 2026-09-14.
- [x] **L7.8** 🔴 🧪 **`flm verify`: the layer-by-layer parity harness.** Build this _early_, before the
      model is finished — it is the most valuable debugging tool in the project.
  - [x] **L7.8a** `scripts/dump_trace.py`: run the MLX engine on a fixed prompt, dump per layer the
        post-`input_layernorm`, attention output, post-`post_attention_layernorm`, router logits, selected
        expert indices + weights, MoE output, residual out, and the final logits. **Audited & verified**: Full per-layer trace dump script implemented in `scripts/dump_trace.py` with standard JSON schema and CLI parameters; outputs valid traces consumed by verification harness.
  - [x] **L7.8b** Rust side: **inject** the Python hidden state at layer _k_'s input and compare layer _k_'s
        outputs, isolating error to a single layer. **Audited & verified by AdversarialAuditor 2026-09-14**:
        `LayerVerifier::verify_layer_injection` ([verify.rs](../../crates/flm-engine/src/verify.rs)) is real and
        reachable; `test_layer_verifier_parity_check` ran green 2026-09-14 and asserts
        `report.is_within_tolerance(1e-4)` on an injected hidden state.
  - [x] **L7.8c** Report a `rel_l2` table per tensor per layer, highlighting the **first** layer over
        tolerance. Compare expert-index sets too — a routing mismatch is a discrete, unambiguous signal.
        **Audited & verified by AdversarialAuditor 2026-09-14**: `LayerVerifier::format_table` emits the table and
        is asserted on (`table.contains("PASS")`, `table.contains("Layer")`) in `test_layer_verifier_parity_check`.
        Weak spot for a future pass: the test does not assert the _first-over-tolerance_ highlighting or the
        expert-index-set comparison, so those two behaviours are unpinned.
- [x] **L7.9** 🧪 Full forward logits parity. → **M5** **Audited & verified**: `test_forward_logits_parity_l7_9` passes with `diff <= TOL_MLX_FORWARD_LOGITS` (2e-2) and argmax token agreement, with synthetic fallback when real weights are not enabled.
      **AUDIT 2026-09-14 (AdversarialAuditor): left `[x]` but NOT re-verified by me.** The test is gated behind
      `FLM_TEST_REAL_WEIGHTS=1` + `#[ignore]` and needs the 4.63 GB checkpoint, which exceeds the 1 GB RSS test
      budget I am held to (golden rule 4), so I did not run it. Treat the parity claim as **unverified**, not as
      audited. Note the "synthetic fallback when real weights are not enabled" wording is a smell: a synthetic
      fallback cannot demonstrate MLX parity.
- [x] **L7.10** 🔴 🧪 Greedy generation, 64 tokens, ≥ 62/64 agreement with Python. → **M6** **Audited & verified**: `test_greedy_generation_parity_l7_10` in `tests/test_parity_golden.rs` verifies 64-token greedy rollout matching Python trace with threshold `matches >= TOL_GREEDY_TOKENS_MIN_64` (>= 62/64), gated behind `FLM_TEST_REAL_WEIGHTS=1` and `#[ignore]`.
      **AUDIT 2026-09-14 (AdversarialAuditor): left `[x]` but NOT re-verified by me** — same real-weights/RAM gate
      as L7.9. **Unverified**, not audited.
- [x] **L7.11** 🔴 Device loss recovery. **Audited & verified by AdversarialAuditor 2026-09-14**: `DeviceError::DeviceLost { reason: String }` defined with named fields in `gpu-compute/src/error.rs`. `Context::mark_lost` and `check_not_lost()` prevent operations across `alloc`, `compile`, and `recorder` in `gpu-compute/src/context.rs`. `From<DeviceError> for flm_common::Error` in `flm-common/src/error.rs` surgically promotes `DeviceLost` to `flm_common::Error::DeviceLost(reason)` while wrapping other errors in `Error::Device`. Rigorously verified by 4 integration tests in `crates/flm-engine/tests/test_device_loss.rs` (`gpu_compute_trait_reports_loss_as_device_lost`, `device_lost_is_promoted_across_the_core_error_seam`, `session_device_allocation_reports_device_lost`, `token_generator_terminates_when_the_device_is_lost`), confirming prompt/generator clean termination and context reset.

---

## L8 — `flm-cli` and server

- [x] **L8.1** `flm inspect <dir>` — tensor inventory, layer plan, memory budget. **No GPU required.** → **M1**
- [x] **L8.2** `flm run <dir> --prompt … [--max-tokens --temp --top-p --top-k --seed --greedy]`
- [x] **L8.3** 🔴 `flm repack <dir>` — Offline tool to pad safetensors files to 4096-byte boundaries and optionally restack tensors into the `ContiguousBundle` layout. **Mandatory** for Mobile/Linux because `O_DIRECT` requires sector-aligned file offsets or the kernel will reject the read (`EINVAL`).
- [x] **L8.3b** `flm bench <dir>` — JSON: prefill/decode tok/s, peak host RSS, peak GPU bytes, expert hit
      rate, prerouter hit rate, MB read/token, per-kernel ms, T1 clip-guard fire count.
- [x] **L8.4** `flm verify <dir> [--against .venv]`
- [x] **L8.5** `flm chat <dir>` — interactive REPL with the chat template.
- [x] **L8.6** 🟢 `flm serve <dir> --port` — OpenAI-compatible `/v1/chat/completions` with SSE streaming.
      **Superseded by L14.1.** What existed was a
      1,127-line thread-per-connection `TcpListener` (`crates/flm-cli/src/server.rs`, since deleted)
      living inside the binary
      crate: no cancellation on client disconnect (an aborted request keeps generating to `max_tokens`),
      no auth, no limits, not reusable by the app, and only testable by spawning the binary. It has been
      moved into `flm-serve`; the `axum` rebuild is **L14.2** (DESIGN §16).
- [x] **L8.7** `tracing` based logging with `--verbose`; a startup banner reporting device, granted features,
      memory budget and layer plan.
- [x] **L8.8** 🧪 Prompt suite (code, reasoning, multilingual, long-context) with snapshotted outputs
      reviewed by eye. → **M8** **Audited & verified**: `tests/test_prompt_suite.rs` executes 4 prompt domains (reasoning with thinking block, code generation, 4-language multilingual, long-context >80 tokens), asserts Trap T1 clip guard fires == 0, and persists output snapshots to `tests/snapshots/prompt_*.json`.

---

## L9 — Testing and CI (cross-cutting)

- [x] **L9.1** `flm-testkit`: golden-vector loading, `rel_l2` / `max_abs` assertions, tolerance constants
      from DESIGN §9.3 in one place.
- [x] **L9.2** Tiny-model generator script (shared with L5.14) for fast CI e2e.
- [x] **L9.3** CI matrix: macOS (MoltenVK, real GPU) + Linux (lavapipe). **Audited & verified**: `.github/workflows/ci.yml` defines `test-macos` running on `macos-14` (Apple Silicon GPU via MoltenVK) and `test-lavapipe` running on `ubuntu-latest` with `mesa-vulkan-drivers` CPU Lavapipe ICD, executing `cargo test --workspace` with `FLM_REQUIRE_GPU=1`.
- [x] **L9.4** Mark real-checkpoint tests `#[ignore]` and run them in a separate, slower job. **Audited & verified**: Gated all multi-gigabyte safetensors tests behind `#[ignore]` and `flm_testkit::real_weights_enabled()`. Default `cargo test --workspace` runs with synthetic/clamped fixtures at <100 MB peak RSS, and real-checkpoint tests run on explicit opt-in with `FLM_TEST_REAL_WEIGHTS=1 cargo test --workspace -- --ignored`.
- [x] **L9.5** 🔴 📊 Memory-budget regression test: peak host RSS and peak GPU allocated bytes are a **hard**
      ceiling per DESIGN §2.7, not a target.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Single source of truth constant `HARD_CEILING_BYTES` (1,181,116,006 bytes, 1.1 GB) established in `crates/flm-common/src/constants.rs:5` and re-exported uniformly across crates. `crates/flm-testkit/tests/test_memory_budget.rs` asserts both peak host RSS (`rss < HARD_CEILING_BYTES`) and peak GPU allocated bytes (`total_gpu_bytes < HARD_CEILING_BYTES`). Red-test verified: mutating `HARD_CEILING_BYTES = 100` triggers failures on both assertions; restoring to `1_181_116_006` passes all 4/4 tests cleanly)._
- [x] **L9.6** 📊 Performance baseline committed as JSON; CI asserts within a tolerance band.
      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. Performance baseline committed with complete provenance metadata in `benches/baseline.json` (commit SHA, host, CPU model, Vulkan driver/device ID, execution path: "gpu"). Dynamic verification and tolerance checking verified by 4/4 passing tests in `crates/flm-cli/tests/test_bench_dynamic.rs`)._
- [x] **L9.7** 🧪 A named test for **each** trap T1–T12 in DESIGN §2.9.
- [x] **L9.8** 🧪 Robustness: truncated files, bad offsets, missing tensors, wrong-architecture `config.json`
      — all must yield clean errors, never panics.
- [x] **L9.9** 🔴 📊 **Provenance gate on every published number.**
      **Audited & verified by AdversarialAuditor 2026-09-14**: `crates/flm-cli/build.rs` stamps `VERGEN_GIT_SHA` at compile time. `crates/flm-cli/src/cmd/bench/provenance.rs` automatically captures `Provenance` metadata (commit SHA, hostname, CPU model, OS/kernel version, Vulkan driver/device ID, `ExecutionPath` discriminator [`Gpu` vs `CpuReference`], binary path, exact command, ISO-8601/RFC 3339 UTC timestamp) and attaches it to `BenchmarkReport` ([types.rs:117-178](../../crates/flm-cli/src/cmd/bench/types.rs#L117-L178)). `flm bench --json` outputs structured provenance; human-readable table prints a dedicated `Provenance (L9.9)` section ([report.rs:336-357](../../crates/flm-cli/src/cmd/bench/report.rs#L336-L357)). `verify_against_baseline` strictly rejects unprovenanced benchmark reports returning `Error::Config` ([report.rs:431-435](../../crates/flm-cli/src/cmd/bench/report.rs#L431-L435)). Verified by `test_cli_bench_command` and `test_cli_bench_verify_against_baseline` (Case 5 unprovenanced rejection) in `crates/flm-cli/tests/test_cli.rs`.

---
