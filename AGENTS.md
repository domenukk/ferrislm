# AGENTS.md — ferrisLM

Operating manual for any agent or human writing Rust in this repository.

> [!IMPORTANT]
> [`DESIGN.md`](./DESIGN.md) is the **single source of truth** for architecture, model semantics, kernel
> inventory and engineering standards; this file is its _enforceable summary_. When they disagree,
> `DESIGN.md` wins — and you fix this file in the same PR. [`TODO.md`](./TODO.md) is the work queue.
>
> **Keep relevant design docs in mind & updated with new findings**: Always keep relevant design documents
> ([`DESIGN.md`](./DESIGN.md), modular design specs in [`docs/design/`](./docs/design), and subsystem
> specs in [`docs/`](./docs)) in mind when planning or implementing changes. When new findings, architectural
> insights, numerical quirks, or performance characteristics emerge during implementation or benchmarking,
> update the relevant design documents in the same PR so they stay accurate, living sources of truth.

---

## 0. Golden rules

Non-negotiable. Each is enforced by a lint, script, test or CI job.

1. **No `allow`, at any scope, NO `lint_hygiene` allowlists, and THINK TWICE before adding a `NOLINT` comment — by default NEVER add `NOLINT`, always fix the lint!** Crate, module, item, statement, or linter script allowlists/baselines are strictly forbidden (`KNOWN_BASELINE_LOCATIONS` and `KNOWN_LONG_FILES` are banned). **By default, we must NEVER add `// NOLINT:` comments — we must address and fix the underlying lint properly.** Never use `// NOLINT:` to paper over error-handling hygiene checks (`if let Ok`, `.unwrap_or_default()`, `.ok()`, `.unwrap_or(...)`, `Err(_)`, `let _ =`, `|_|`), silent fallbacks, or avoidable casts. Think twice (and then a third time) before ever writing `// NOLINT:`; item-scoped `#[expect(…, reason = "…")]` preceded by a specific, non-boilerplate `// NOLINT: <reason>` comment on the line above is an extreme last-resort escape hatch when a lint is genuinely unavoidable at an FFI/hardware boundary, and every single `NOLINT` is audited technical debt. (§5)
2. **No hardcoded or inline values, magic numbers, sentinels, or model/architectural assumptions — numbers, strings, paths, or topologies.**
   **WE MUST NOT HAVE HARDCODED VALUES ANYWHERE ACROSS THE ENTIRE STACK (Rust, Dart/Flutter, Swift, Kotlin, TypeScript, Shell, CLI, or UI).** Dimensions, epsilons, tolerances, limits, seeds, sentinel values (e.g., `FAST_ARGMAX_SELECTED_LOGIT = 1.0`, `FAST_ARGMAX_UNSELECTED_LOGIT = 0.0`), tensor names, tensor name substrings, metadata keys, JSON keys, env-var names, shader keys: **all must be named `const`s or config fields — NEVER inline numeric or string literals in library or application code** (`*slot = 1.0;`, `.map_or(0, ...)`, `name.contains("experts")`, `metadata.get("K")`, `k == "__metadata__"`, or `std::env::var("...")` with inline string literals are strictly banned). Strictly forbidden: fake/synthetic mock statistics (e.g. `tokensUsed: 320`, `wallClockMs: 140`), heuristic fallback calculations (e.g. `charactersPerToken = 3.8`, `m.content.length / 3.8`), arbitrary multipliers (e.g. `removedMessages * 50`), hardcoded sample logs (`sampleMcpLogs`), or inline token estimates. If a metric or record is not measured or provided by the real backend/engine, leave it `null`/`None`/`Option::None` or surface an honest unmeasured state—**NEVER invent, estimate, or hardcode values anywhere**. Never hardcode a specific model tier's topology, dimensions, layer counts, layer ranges, feature widths, or expert counts (e.g. assuming the 8B tier's `24` layers, `7..=22` prerouter owner range, `1792` feature dim, `128` experts, or single-shard `model.safetensors` filenames) in library, loader, oracle, or CLI code. Always derive dimensions, layer ranges, tensor shapes, and routing parameters dynamically from the loaded `ModelSpec`, `ModelConfig`, or safetensors header metadata (`TensorDesc::shape`), and support both single-file (`model.safetensors`) and sharded (`model.safetensors.index.json`) checkpoints everywhere. No inline string literals in library code. No absolute/machine-specific paths anywhere, Markdown links included. (§4)
3. **No `unwrap`/`expect`/`panic!`/`todo!` in library code, NEVER ignore returns or errors in ANY language, and ALWAYS report unexpected or missing data.** Never discard return
   values (`.map(|_| ())`, `let _ = ...`, `let _val = ...`, `drop(...)`), and never swallow or mask errors (e.g., `.is_ok_and(...)`, `.is_ok()`, `.is_err_and(...)`, `.is_err()`, `.ok()`, `.unwrap_or(...)`, `.unwrap_or_default()`, `.unwrap_or_else(|_| ...)`, `.map_or(...)`, `.map_or_else(|_| ..., ...)`, `.map_err(|_| ...)`, `.or_else(|_| ...)`, `|_|` or `|_e|` in error-handling closures, `Err(_) => ...` or `Err(_e) => ...` or wildcard `_ => ...` match arms on `Result`, `if let Ok(_) = ...` without an `else` handling the `Err`, `while let Ok(_) = ...`, silent defaults, or `catch (_) {}` / `except Exception: pass` / comment-only `catch` blocks in Rust, Dart/Flutter, Kotlin, Swift, Python, TypeScript, or Shell — **this list is illustrative, not exhaustive: ANY combinator, closure, match arm, or control-flow branch that discards, masks, or fails to propagate/log the concrete error is strictly forbidden**). **Never silently ignore unexpected, missing, or out-of-bounds data** (e.g., `if let Some(slot) = slice.get_mut(idx) { *slot = ... }` without an `else` returning `Err(...)`, or `.get(idx).map_or(0, ...)` silently substituting zero when an index is out of bounds, or silently skipping an expected invariant check like `if !state.is_prerouter_staged()`). Always propagate (`?` / `rethrow` / `raise`) a typed error (`Error::InvalidShape`, `Error::Tensor`, etc.) or log
   (`tracing::error!`/`warn!` in Rust; `debugPrint` / `developer.log` with `error` and `stackTrace` in Dart/Flutter; structured logger/stderr in scripts and native code) the concrete error and handle it properly. Typed errors carrying context. Discarding return values in tests
   (`let _ = set.insert(...)`) is equally banned: write explicit assertions (`assert!(set.insert(...))`) to verify
   invariants instead of silencing compiler warnings. (§6)
4. **Tests never use excessive RAM or saturate host CPU/sockets; monitor disk space and run `cargo clean` periodically.**
   - **RAM budget:** `< 1 GB` peak RSS for the default suite, strictly NO high-RAM tests (or if strictly necessary, only when clearly and actively monitoring RAM). NEVER run high-RAM tests in parallel. Agents **MUST NOT** run tests with high RAM usage under ordinary circumstances. If running a high-RAM or real-checkpoint test is strictly necessary, it MUST be run in isolation (serially, `--test-threads=1`), gated behind explicit opt-in env vars (`FLM_TEST_REAL_WEIGHTS=1`), and executed ONLY while clearly and actively monitoring host RAM usage. (§10)
   - **Check host load before heavy tasks; CPU & socket limits:** Always inspect system load (`uptime`, `cat /proc/loadavg`) before running builds, tests, or spawning subagents. Other agents and background compilation or analysis services may be running concurrently on shared development hosts. If load average is elevated (e.g. > 16 on 64 cores), throttle down compiler and test concurrency (`cargo build -j 4` or `-j 2`, `--test-threads=2` or serial `--test-threads=1`) or pause briefly for spikes to clear. Always cap cargo compiler jobs (`cargo build -j 8` or `-j 4`) and test execution threads (`cargo test -j 4 -- --test-threads=4`). Never run unconstrained test runners across all host cores simultaneously. Tests spinning up subprocesses, IPC channels, mock servers, or Vulkan/Lavapipe pipelines must clean them up deterministically on drop to prevent socket and file-descriptor leaks. (§10)
   - **Disk space & periodic cleanup:** Host disk space is constrained; `target/` can grow beyond 24+ GB across build/test cycles. Agents and supervisors must actively observe available disk space (`df -h .`, check `target/` size) and run `cargo clean` between milestone steps or whenever available space drops below ~25 GB to avoid disk exhaustion. (§10)
5. **Every GPU kernel ships a CPU reference and a parity test** in the same module. (§3)
6. **GPU-free crates stay GPU-free** — they must never depend on `gpu-compute` (or only on its GPU-free traits when compiled without `vulkan`/`wgpu` backend features). (§3)
7. **Strongly typed — prefer enums, newtypes, and typed Serde schemas over primitives, bare maps, empty-slice sentinels, and ad-hoc JSON across the ENTIRE stack (Rust, FFI, and Dart/Flutter).**
   - **In Rust:** Enums over booleans (no boolean traps or multi-bool state flags), enums over stringly-typed categories/roles/states, newtypes over bare integers, `Result` over sentinels, and typed `struct`/`enum` Serde schemas over `serde_json::json!` or dynamic `Value` trees. **Never overload empty slices (`&mut []`) or sentinel values as implicit mode flags** (e.g., passing `&mut []` to suppress LM head or logits readback); use an explicit enum (`StepOutput::Logits(&mut [f32])` vs `StepOutput::PrefillIntermediate`). **Never use `serde_json::to_value(schemars::schema_for!(...))` or fallible schema conversions with silent `Value::Null` fallbacks** — always use strongly-typed schema constructors (`ToolSpec::from_schema::<Args>(name, desc)`, `ToolSpec::from_rust_tool(&tool)`, or `#[llm_tool]` / `llm_tool::RustTool` with `T::Params: DeserializeOwned + JsonSchema`) and strongly-typed recursive value enums (e.g., `MemoryValue`) instead of `serde_json::Value` or `serde_json::json!` in library or protocol code. Make illegal states and malformed wire payloads unrepresentable. (§7)
   - **In Dart / Flutter:** Enhanced enums with constructor properties and typed fields (`wireName`, `displayName`, `icon`, `tooltip`, etc.), sealed class hierarchies, and exhaustive pattern matching (`switch (mode) { ... }`). Never use stringly-typed domain categories, raw string switching, loose maps, or bare primitives where a domain type belongs. No magic numbers or inline string literals; use `ThemeConstants`, `LayoutConstants`, and `StringConstants`. (§7)
8. **Measure before and after.** An optimisation claim without a number is rejected. (§8)
9. **No raw or inline shaders, and no `//!include` inside a function or `{ ... }` block.** Every `.wgsl` is a file in a `shaders/` dir and is templated — never a WGSL
   string in a `.rs` file, tests and examples included. `//!include` is strictly a module-level import (brace depth `0`, enforced by `wgsl-tmpl`): shared fragments must define top-level `struct`s, `const`s, and `fn`s with explicit parameter and return types, never statement blocks spliced into the middle of a function that capture or inject ambient local variables. (§9)
10. **`just fmt` and `just lint` must pass** — zero warnings — before you claim a task is done. (§11)
11. **No source file over 1200 lines**; split into cohesive modules. (`python3 scripts/check_file_lengths.py`)
12. **Never allow or expect `clippy::too_many_lines` or `clippy::too_many_arguments`.** Zero exceptions —
    split functions into small, cohesive helpers, and introduce domain types, newtypes, or parameter structs
    (`QuantizedMatrix`, `StackedQuantizedWeights`, etc.). (§5, §7)
13. **No stubs, mocks or disconnected code — and "no `todo!()`" is not the same as "no stubs".** No
    `todo!()`/`unimplemented!()`, no silently dropped arguments, no `const fn` that ignores its input, no
    enum variant or config field that nothing ever constructs or reads, and **no silent fallback where a
    missing input or unexpected state should be a typed error or explicit diagnostic**. A feature is done only when wired into the real execution
    graph and reachable from a real entry point. **Rationale, learned the hard way:** this tree has shipped
    an empty `const fn stage_prerouter` that dropped its argument, a `record_forward` that dispatched over
    uninitialised scratch because a `None` weight silently fell back instead of erroring, a
    `DownloadProgress::Repacking` variant nothing can emit, a `WebGpuCapabilityStatus::ModelMissing` nothing
    constructs, and an `ArchQuirks.hidden_clip` nothing reads — every one of them with zero `todo!()` in
    the file. Grep for constructors and readers, not for `todo!()`. (§12, §13)
14. **Be brutally honest, and carry the receipts.** Never mark something complete or "verified" unless
    the end-to-end path is real and **you ran it in this session**. Never pass off stubs, scalar CPU
    fallbacks, microbenchmarks or projected figures as working GPU decode/streaming. If weights sit in host
    RAM, or streaming is not wired to the decode loop, say so plainly. Fabricated numbers are an instant
    failure — and a _plausible-looking placeholder_ is a fabricated number: `bytes_per_s: 50.0 * 1024.0 *
1024.0 // baseline estimate`, `prerouter_hit_rate: 0.85`, `eval_ms = total_ms * 0.25` and
    `expert_cache_hit_rate: 0.9375` all shipped here as "telemetry". **Every reported metric must be read
    from a counter that the measured run incremented.** If you cannot measure it, omit the field or make it
    `Option::None` — never invent a value to fill it. "Not measured" is always an acceptable answer;
    a number you did not measure never is. (§13)
    **Reporting duty.** If you find that an item marked `[x]` is not actually done, you **must** say so and
    revert it to `[ ]` with the concrete evidence — quietly building on a false `[x]` is the single most
    expensive failure mode this project has had. Conversely, never mark an item `[x]` that you did not
    personally verify end to end; "a previous session says so" is not verification.
15. **Async stays above the engine.** `tokio` is the only executor, confined to the application layers
    (`flm-runtime`'s boundary, `-agent`, `-chat`, `-serve`, `-ffi`). The prefill/decode loop is a plain
    synchronous thread — **no `.await` inside it, ever**. Cross-boundary channels are bounded.
    (DESIGN §15.4)
16. **Zero needless allocations & zero-overhead formatting.** Strictly NO heap allocations in hot inference,
    decode, dequant, or kernel execution loops. Use borrows, slices, and zero-copy views (`&[T]`, domain structs
    like `QuantizedMatrix`) over owned clones (`.to_vec()`, `.clone()`). Preallocate scratch buffers, reuse
    workspace buffers across iterations (e.g. hoisting scratch buffers outside multi-token loops), stack-allocate
    small working arrays with bounded sizes (`MAX_STACK_GROUPS`), and reserve collection capacity
    (`Vec::with_capacity`) upfront. For string emission and `fmt::Display`, never invoke formatting macros
    (`write!(f, "{CONST}")`, `write!(f, "{}", s)`) for compile-time constants or static slices; write them directly
    with `f.write_str(...)` and expose `as_str(self) -> &'static str`. (§8)
17. **Never destroy work you did not create, and NEVER abort or reset merges/rebases.**
    - **UNDER NO CIRCUMSTANCE is an agent allowed to run `git merge --abort`, `git rebase --abort`, `git reset`, `git checkout -- <path>`, `git restore`, or `git clean`.**
    - **Assume other people and other sessions are doing the right thing! NEVER lose progress!**
    - Strictly forbidden without an explicit, in-the-moment instruction from the user naming the exact command: `git merge --abort`, `git rebase --abort`, `git reset` (any mode, including `--soft`/`--mixed`/`--hard`/`HEAD~n`), `git checkout -- <path>`, `git checkout <rev> -- <path>`, `git restore`, `git clean`, `git stash drop`, `git branch -D`, force-push, and `rm` of any tracked or untracked file you did not create this session.
    - **Rationale, learned the hard way (2026-09-14 & 2026-09-15):** An agent ran `git reset HEAD~1` + `git checkout --` + `git clean` destroying work from other agents, and another agent attempted `git merge --abort` on an ongoing merge. A lint or build failure in a file is never a reason to revert that file or abort a merge — fix the code. If a state looks confusing, you are missing context: stop, preserve all progress, and ask.
      Corollary: `DESIGN.md`, `TODO.md` and `AGENTS.md` are owned by the supervising agent or the user; an
      implementer never edits, reverts or checks them out. One-off fix/patch, test, verification, or
      tooling scripts live in `/tmp/flm-scratch/`, **never** in the repository, and **MUST always be written in
      TypeScript (`.ts`), NEVER raw JavaScript (`.js`)** (run via `npx -y tsx <script>.ts`).
18. **Assume you are not the only agent in this tree.** Before starting a work item, confirm nobody else is
    already on it: `git log --oneline -20` and `git status` cost nothing. Before claiming an item is
    unimplemented because you cannot find it, search history as well as the tree —
    `git log --all --oneline -- <path>` and `git tag -l` — because the code may exist on a branch, a tag, or an
    orphaned commit rather than at `HEAD`.
    **Rationale, learned the hard way (2026-09-14):** two supervisor sessions were started from an identical
    goal prompt and unknowingly drove separate subagent swarms against this same checkout. The result: both
    implemented **L7.11** independently, producing two divergent commit lines from one base; each swarm silently
    reverted files the other was mid-edit (a completed, compile-verified `unsafe_code` removal in
    `gpu-compute` was lost this way); scratch scripts appeared and vanished within seconds; and the duplicated
    parallel builds filled the disk to 100%, which deleted `target/` and halted all work.
    Consequences for you: (a) if a file changes underneath you, or a symbol you just wrote disappears, **stop and
    report — do not re-apply and do not revert**, you are almost certainly racing another agent; (b) never
    `git commit` unless the supervisor explicitly asked, since sweeping another agent's half-finished edits into
    your commit is how the two lines above became unmergeable; (c) preserve recovery refs — a tag such as
    `recovery/orphan-<sha>` may be the only thing keeping an orphaned commit from garbage collection, so never
    delete one.
19. **Evidence, not adjectives.** Any claim of completion — in `TODO.md`, a commit message or a report —
    names the **exact command that was run and what it printed** (test names and counts, the measured
    number, the file and line). "Audited & verified", "all tests pass" and "works correctly" with nothing
    behind them are treated as _unverified_ and will be reverted. Evidence must be reproducible by the next
    agent from the text alone.
20. **A test that cannot fail is not a test.** Before claiming a test verifies something, **make it go
    red**: reintroduce the defect (delete the barrier, unwire the guard, restore the constant) and confirm
    the test fails, then restore and confirm it passes. A test that passes on both the fixed and the broken
    code is worse than no test, because it manufactures confidence. Banned by construction: skip-guards that
    swallow real failures, all-zero fixtures, tests that re-implement the production code they claim to
    check, assertions on values the test itself just wrote, and suites that compile but execute zero tests.
    (§10.1)
21. **Every behaviour ships with a test on the real target, in the same PR.** Not "a test will follow" —
    the same PR. The test must exercise the **production entry point** on the **platform the feature ships
    to**: a wasm feature is not tested by a native `#[test]` against a `#[cfg(not(target_arch = "wasm32"))]`
    mock, and a GPU path is not tested by its CPU reference alone. If the real target cannot run in CI, say
    so explicitly in the item, keep the manual procedure written down, and **do not mark it verified**.
    (§10)
22. **Language Hierarchy (`Rust > All others`, `Swift > Objective-C`, `Kotlin > Java`, `TypeScript > JavaScript`), One Shared Rust Core Across Every Surface (`CLI/TUI`, `Headless Agents`, `Server`, `Web`, `Mobile`, `Desktop`), Latest Dependency Versions (`Swift Package Manager`, never CocoaPods), & Never Edit Autogenerated Files.**
    - **One Shared Rust Core Across All Surfaces & Platforms**: All domain logic, inference scheduling, trajectory/token accounting (`TrajectoryMessage`, `TrajectoryPage`, `TurnStats`), swarm supervision & telemetry aggregation (`SwarmActivitySummary`, `RunRegistry`), tool execution, session state, and capability descriptors MUST live in the shared Rust crates (`flm-chat`, `flm-agent`, `flm-runtime`, `flm-serve`) so the terminal TUI/CLI (`flm-cli`), headless agents (`flm-agent`), HTTP/WebSocket inference server (`flm-serve`), browser WebGPU studio (`flm-web`), and native Flutter workstation (`flm-ffi` on Android, iOS, Linux, macOS, and Windows) execute the **exact same Rust implementation**. Host shells (Dart/Flutter, Swift, Kotlin, TypeScript, CLI) are strictly thin presentation/lifecycle adapters that never duplicate domain calculations, state machines, or token/telemetry math; when OS-specific functionality is required (e.g., iOS `BGTaskScheduler`, Android Foreground Service, browser IndexedDB/OPFS, native file pickers), Rust invokes upward host callbacks (`HostLifecycleHooks`, `HostCallbackConversationStore`, `MobileDeviceBridge`) while retaining full state ownership in Rust.
    - **Always use the latest versions of all dependencies**: Across `Cargo.toml`, `app/pubspec.yaml`, `package.json`, and Swift Package Manager (`FlutterGeneratedPluginSwiftPackage`), always depend on the latest upstream versions of all packages (e.g., `file_picker` `>=13.x` with `file_picker_darwin` SPM support, `url_launcher`, `web`, `flutter_lints`, `ffigen`). Never pin outdated packages that lack modern build system support.
    - **Swift Package Manager on Apple platforms (`iOS`, `macOS`, `visionOS`) — NEVER CocoaPods or Objective-C stub headers**: All Flutter/native dependencies on Apple targets must resolve through Swift Package Manager (`FlutterGeneratedPluginSwiftPackage`). Never commit `Podfile`, `Podfile.lock`, or manual Objective-C stub headers (such as `FilePickerPlugin.h`).
    - **Rust first across all 6 target platforms (`Android`, `iOS`, `Linux`, `macOS`, `Windows`, and `the Web`)**: Implement all core logic, telemetry, OS/kernel probes (`#[cfg(target_vendor = "apple")]`), engines, and protocols in Rust so every feature runs natively across Android, iOS, Linux, macOS, Windows, and the Web (`wasm32` + `WebGPU`).
    - **Platform glue**: When platform-native host code is required, always write **Swift** instead of Objective-C on Apple platforms (`iOS`, `macOS`, `visionOS`) and **Kotlin** instead of Java on Android, unless a file is strictly autogenerated by framework tooling (e.g., Flutter's `GeneratedPluginRegistrant`). Never manually edit autogenerated files.
    - **Scripts & web**: Any helper, verification, test, scratch, or automation script that runs in Node or headless browser environments MUST be authored in **TypeScript** (`.ts` / `.tsx`) and executed using `npx -y tsx <script>.ts` (or compiled via `tsc`). Raw JavaScript (`.js`) files are strictly prohibited.
23. **One implementation per idea — share code relentlessly; escape hatches are for true platform specifics
    only.** Before writing a function, a shader block or a type, find the existing one. Shared WGSL is a
    `//!include` fragment; shared Rust is a module in the lowest crate that both callers can see; shared
    constants are injected into WGSL via `{{…}}` (§4, §9). Two kernels that differ only in a prologue or an
    epilogue are **one kernel with a shared core**, not two files.
    **Rationale, measured (2026-09-14):** `qmv`, `rmsnorm_qmv`, `gather_qmv` and `swiglu_down_proj` each
    contain a verbatim copy of the same eight-nibble unpack and the same row reduction, and none of the four
    carries a `//!include`. They were then optimised to four different degrees, and they now run at
    **154, 112, 78 and 30 GB/s** — a 5× spread on one kernel forked four ways. Duplication did not merely
    cost tidiness; it cost throughput, and it is why two extra items exist on the optimisation ladder.
    The **only** sanctioned duplication is a GPU kernel and its CPU reference (§3), which exist to
    cross-check each other.
    An escape hatch — a vendor path, a native-API block, a platform `cfg` — is admissible only when **all
    four** hold: (a) the portable implementation exists, is correct, and remains the default; (b) the gap is
    a named, verified platform limitation, not an inconvenience; (c) the override is selected from **queried
    capabilities**, never from `cfg!(target_os)`; (d) it passes the _same_ parity test as the portable path.
    Anything else is a fork with extra steps.

24. **Zero-Allocation Hot Path, GPU/TPU Offload & SIMD/Wide Execution**: 0 steady-state heap allocations on token decode/sampling, GPU/TPU `gpu-compute` offload first, 4/8-way SIMD unrolled `chunks_exact` loops for CPU fallbacks.

25. **Canonical Generics, Reuse & Bespoke Tooling Stack — `md-tmpl`, `wgsl-tmpl`, `fast_rands`, `libafl`, `llm_tool`**:
    - **Generic & Reusable Code**: Always write generic, reusable abstractions where possible (e.g., parameterized WGSL shaders in `.tmpl.wgsl` files with `{{DTYPE}}` and `//! ---` typed frontmatter headers via `wgsl-tmpl`, generic Rust traits and functions). Always reuse existing codebase abstractions rather than duplicating logic, and continuously maximize code cleanliness, strong typing, formatting, and test coverage.
    - **Templating (`md-tmpl` & `wgsl-tmpl` ONLY)**: Use `md-tmpl` (with strongly-typed frontmatter, enums, and structs in `.tmpl.md` files) for all prompt, chat, and markdown templating, and `wgsl-tmpl` (with `.tmpl.wgsl` files, `//! ---` typed frontmatter headers, `{{DTYPE}}` / `{{HEAD_DIM}}` parameters, and `with` parameter forwarding on includes) for all WGSL compute shader templating/specialization. External templating engines (`minijinja`, `handlebars`, `tera`, `askama`) or ad-hoc string `.replace()` shader/prompt hacks are strictly forbidden.
    - **Randomness & Fuzzing (`fast_rands` & `libafl` ONLY — NEVER `proptest` / `quickcheck`)**: Use `fast_rands` (`0.16.1`, e.g., `RomuDuoJrRand`, `Xoshiro256StarStarRand`) for all non-cryptographic RNGs (LLM token sampling, fuzzing, ID generation) and `libafl` (`crates/flm-fuzz` or in-process `libafl` coverage-guided state-machine harnesses seeded by `fast_rands`) for all fuzzing and randomized state-machine/invariant verification. `proptest`, `quickcheck`, hand-rolled LCG/xorshift structs, and heavyweight CSPRNGs (`StdRng`, `thread_rng`) in non-cryptographic paths are strictly forbidden.
    - **Agent Tool Definitions (`llm_tool` & `ToolSpec::from_schema` ONLY)**: Define every agent tool with `#[llm_tool]` / `llm_tool::RustTool` (`ToolSpec::from_rust_tool`) or `ToolSpec::from_schema::<ArgsType>(name, description)` where `ArgsType: DeserializeOwned + schemars::JsonSchema`, and dispatch through `ToolRegistry`. Hand-rolled JSON Schema builders (`ParametersSchema`, `PropertySchema`, manual `json!`) and ad-hoc `serde_json::to_value(schemars::schema_for!(...))` conversions with `Value::Null` fallbacks are strictly forbidden.

26. **Overlapped Compute/IO, Two-Tier Expert Residency, Lock-Free Hot Path & DRY Modularity**:
    - **Two-Phase I/O-Before-GPU Overlap (`begin_layer_repairs` $\rightarrow$ GPU Shared Expert $\rightarrow$ `complete_layer_repairs`)**: Never leave either `IoPool` workers or the GPU idle when routed experts are missing. In `remap_routing_slice` (`crates/flm-engine/src/state_machine/record/mod.rs`), always call `begin_layer_residency_repairs` (`PrefetchCoordinator::begin_layer_repairs`) **first** at $t = 0$ so `Priority::High` repair tickets are immediately pushed onto `IoPool`'s lock-free `high_queue` _before_ the CPU locks `cmd_primary` or records GPU commands. Next, while `IoPool` workers are already streaming the missing expert bundles in parallel, record and submit independent GPU work (`record_layer_shared_expert` $\rightarrow$ `mlp_out` via `cmd.submit_async()`, plus `trigger_lookahead_prefetch(l + 1)`), then call `complete_layer_residency_repairs` (`PrefetchCoordinator::complete_layer_repairs`) and finish the layer with `record_layer_routed_moe_finish`.
    - **Two-Tier Dynamic Expert Residency & $O(1)$ LFU-LRU Retention (Zero Target Hardcoding)**:
      1. **Tier 1 (GPU `SlotPool` `dmabuf` / VRAM + $O(1)$ Topology LUTs + LFU-LRU Hybrid)**: Sized dynamically up to `min(max_storage_buffer_binding_size, 50% of available memory)` from runtime `HostCapabilities` and `/proc/meminfo` (`sys_info`). Always initialize `ResidencyManager::new_with_topology` (`set_layer_topology` in `stream_init.rs` and `decode/helpers.rs`) to populate 2D direct lookup tables (`layer_slot_luts`, `layer_expert_hits`, `layer_expert_pinned`). Hot-path `lookup()`, `peek()`, `touch_slot()`, `pin_layer_experts()`, `unpin_layer_experts()`, and `evict()` must use $O(1)$ slice indexing (zero `HashMap`/`HashSet` hashing on steady-state decode). Retain frequently reused experts in memory via Frequency-Weighted LRU (`LFU-LRU` hybrid, `FREQUENCY_TICK_BONUS = 16` ticks per historical hit) so repeatedly needed experts survive transient one-off misses, and use `evict_cold_experts` for smart cold-first demotion under memory pressure.
      2. **Tier 2 (Disjoint Host `RssFile` Page Cache)**: Release Tier-1-preloaded expert byte ranges from `RssFile` (`Advice::DontNeed`) so Tier 1 and Tier 2 are strictly disjoint, and warm non-resident disjoint experts (`layer >= fully_covered_layers`) in layer-balanced waves across `host_cores` threads by touching 4 KiB pages (`warm_disjoint_page_cache`), bounded by proportional `MemAvailable` (`3/16` of `MemTotal`) and `MemFree` (`1/16` of `MemTotal`) floors so `SlotPool` misses become sub-millisecond `mmap` `memcpy`s without triggering `kswapd` or `zram` swap thrashing.
    - **Lock-Free, Zero-Allocation Hot Loops, GPU-First + `flm-simd`, and DRY `wgsl-tmpl` / `md-tmpl` Sharing**:
      - **Zero Hot-Path Allocations**: Hot decode, routing readback, slot remapping, prefetching, and residency resolution must allocate **0 bytes on the heap**. Use stack-bounded handles (`PendingLayerRepair`, `PendingUnpinStack`, `MAX_STACK_LAYER_EXPERTS`, `MAX_STACK_ROUTER_READBACK`, `MAX_STACK_PREFETCH_TARGETS`), single-ticket APIs (`ResidencyManager::request_single`, `PrefetchCoordinator::resolve_layer_experts_into`), and preallocated `ScratchArena` / `SamplingWorkspace` buffers.
      - **Lock-Free Concurrency**: Use lock-free work-stealing queues (`crossbeam_deque::Injector` + per-worker `Worker`/`Stealer` in `IoPool`) with strict priority ordering (`high_queue` synchronous repairs drained ahead of `normal_queue` lookahead prefetches) and atomic completion bitmasks (`AtomicU64` + `Parker`/`Unparker`) instead of coarse mutexes.
      - **GPU-First + `flm-simd` & DRY Templates**: Offload all possible compute (QMV, gather-QMV, router top-$k$, SwiGLU, RMSNorm, attention, argmax/sampling) to `gpu-compute` shaders, and use `flm-simd` (`aarch64` NEON, `x86_64` AVX2/FMA & AVX-512) for any CPU fallback or host-side work. Share all common WGSL shader logic via `wgsl-tmpl` (`//!include` fragments and `{{DTYPE}}` specialization) and all prompts/reports via `md-tmpl`.

27. **Single Source of Truth in Rust & Battle-Tested `no_std`/WASM-Ready Off-the-Shelf Crates (NEVER Hand-Roll Codecs, Containers, Archives, or Crypto)**:
    - **Single Source of Truth (SSOT) in Rust Across All Languages**:
      - **Zero Duplicated Metadata, Config, or Business Logic in UI Shells**: All enum descriptors (`wireName`, `displayName`, `subtitle`, `badgeLabel`, `opensshKeyType`, `keyBits`, `isRecommended`), default constants (`DEFAULT_SSH_ALLOWED_HOST`, `DEFAULT_SSH_KEYGEN_LABEL`, `DEFAULT_SSH_PORT`, `SSH_HOST_WILDCARD`), URL/CLI argument parsers (`flm-box::ssh_cli`), cryptographic key generation/import (`flm-vcs::SshKeyVault`), VCS operations, and state machines MUST live exclusively in Rust (`flm-common`, `flm-config`, `flm-box`, `flm-vcs`, `flm-chat`) and be queried by Dart/Flutter, Swift, Kotlin, and TypeScript via `flm-ffi` / Connect-RPC (`ssh_vault_dispatch_json`).
      - **Strictly Forbidden in Dart/Kotlin/Swift/TS**: Never copy, hardcode, or stub Rust enum labels, port numbers, hostnames, curve math, or protocol logic in Dart/Flutter (`app/lib/`), Kotlin, Swift, or TypeScript.
    - **Use Battle-Tested `no_std`/WASM-Compatible Crates — NEVER Hand-Roll Codecs, Demuxers, Archives, Checksums, or Crypto**:
      - **Images (`crates/flm-ops/src/image/`)**: Always use `image` (`default-features = false`, features `["png", "jpeg", "webp", "gif", "bmp", "pnm"]`), `zune-jpeg` (`default-features = false`), `png`, `gif`, and `image-webp` for image probing and decoding. Hand-rolled JPEG Huffman/IDCT decoders, VP8/VP8L decoders, LZW decoders, or DEFLATE image parsers are strictly forbidden.
      - **Video Containers (`crates/flm-ops/src/image/`)**: Always use `y4m`, `mp4`, and `matroska-demuxer` for YUV4MPEG2, ISO-BMFF (`MP4`/`MOV`), and EBML (`WebM`/`MKV`) container demuxing.
      - **Audio & Spectral Processing (`crates/flm-tokenizer/src/audio.rs`)**: Always use `hound` and `symphonia` (`pcm`, `wav`, `mp3`, `flac`, `ogg`, `vorbis`, `isomp4`, `aac`, `alac`, `adpcm`) for audio container/codec decoding and `rustfft` ($O(N \log N)$ FFT) for Mel-spectrogram STFT computation.
      - **Archives, Checksums & Digests (`crates/flm-box/`, `crates/flm-chat/`)**: Always use `tar` (POSIX USTAR `.tar`), `zip` (`default-features = false, features = ["deflate"]`), `crc32fast`, `md-5` (`Md5`), `sha1_smol` (`Sha1`), `sha2` (`Sha256`), `blake3`, and `hex`. Never invent custom archive formats (e.g. `FLMTAR1`) or hand-rolled CRC32/MD5 tables, and always verify applet parity against host `/usr/bin/*` utilities (`test_host_applet_parity`, `test_host_tool_parity`).

---

## 1. What ferrisLM is

A modular MoE inference engine in pure Rust on unified GPU/NPU compute (`gpu-compute` over Vulkan 1.2+ / MoltenVK and `wgpu` over Metal / DirectX 12 / WebGPU, plus hardware coprocessors via `graph-device`), with first-class support across **Android, iOS, Linux, macOS, Windows, and the Web (`wasm32` + `WebGPU` + `OPFS`)**, targeting an 8B streaming-expert model in **~1.1 GB** at 4k context. Two forces shape every decision:

- **Decode is memory-bound.** The hot path is 4-bit matrix-_vector_. Bytes moved is the metric; FLOPs are free.
- **Experts are streamed.** Only a small LRU-resident subset of the 128 experts per layer is GPU-resident, so
  IO scheduling and residency policy are first-class.

---

## 2. Repository map

```text
app/ (Flutter) ─▶ flm-ffi ─┐
flm-cli ─▶ flm-serve ────┼─▶ flm-chat ─▶ flm-agent ─┐ (defines InferenceBackend)
                             │                              │
                             └─▶ flm-runtime ─────────────┘ (implements it, owns the GPU thread)
                                      │
flm-cli ──▶ flm-engine ──▶ flm-model ──▶ flm-ops ──▶ gpu-compute ──▶ ash/MoltenVK / wgpu
                   │                │              │             │
                   ├─▶ flm-stream ┘              │             └─▶ wgsl-tmpl
                   └─▶ flm-tokenizer             ├─▶ flm-quant ──▶ flm-common
                                                   └─▶ flm-safetensors ──▶ flm-common
```

`flm-ops` and `gpu-compute` also take `wgsl-tmpl` as a **build**-dependency: their build scripts
validate every shader with the engine that expands it at runtime.

| Path                                                 | Responsibility                                                                                                                                                   | GPU?     |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------- |
| [`gpu-compute/`](./crates/gpu-compute)               | Unified GPU compute abstractions (`ComputeDevice`, `TypedBuffer`, `CommandStream`) + `vulkan` & `wgpu` backends                                                  | yes      |
| [`gpu-compute-derive/`](./crates/gpu-compute-derive) | `#[derive(ShaderType)]`                                                                                                                                          | **no**   |
| [`wgsl-tmpl/`](./crates/wgsl-tmpl)                   | WGSL template engine (`{{…}}`, `//!include`, `//!if`) + `build_support` shader embedding/validation                                                              | **no**   |
| [`flm-common/`](./crates/flm-common)                 | `DType`, `Shape`, `TensorDesc`, config structs, `LayerPlan`, `Error`                                                                                             | **no**   |
| [`flm-safetensors/`](./crates/flm-safetensors)       | Hardened header parse, `mmap`, zero-copy ranges, `madvise`                                                                                                       | **no**   |
| [`flm-simd/`](./crates/flm-simd)                     | Runtime-dispatched CPU SIMD kernels (NEON, AVX2/FMA, AVX-512): 4-bit affine dequant/qmv/qmm, bf16 conversion, tokenizer byte scanning                            | **no**   |
| [`flm-cpu-kernels/`](./crates/flm-cpu-kernels)       | Runtime CPU feature detection, kernel tier selection, and SIMD dispatch table                                                                                    | **no**   |
| [`flm-quant/`](./crates/flm-quant)                   | 4-bit affine layout, CPU dequant/qmv/qmm reference, bf16/f16 conversion                                                                                          | **no**   |
| [`flm-box/`](./crates/flm-box)                       | Pure-Rust POSIX applet engine and virtual-filesystem seam (`BoxVfs`, `BoxEnv`, `CommandSafetyPolicy`) for the sandboxed shell                                    | **no**   |
| [`flm-ops/`](./crates/flm-ops)                       | `GpuTensor`, kernel registry, **all WGSL**, a CPU reference per kernel                                                                                           | yes      |
| [`flm-model/`](./crates/flm-model)                   | Weight map, MLA/KDA/MoE/LoRA/prerouter modules, `Model::forward`                                                                                                 | yes      |
| [`flm-train/`](./crates/flm-train)                   | Autograd `Tape`, closed `Op` enum, `SavedTensors` (`TrainingRetainedArena`), layer recompute segments, QLoRA/CPU trainer                                         | yes      |
| [`flm-stream/`](./crates/flm-stream)                 | `ExpertStore`, `SlotPool`, `ResidencyManager`, IO threads, metrics                                                                                               | yes      |
| [`flm-tokenizer/`](./crates/flm-tokenizer)           | BPE + chat template                                                                                                                                              | **no**   |
| [`flm-audio/`](./crates/flm-audio)                   | Pure-Rust cross-platform PocketTTS neural speech synthesis, RVQ audio vocoder, and polyphase sinc resampler                                                      | optional |
| [`flm-engine/`](./crates/flm-engine)                 | Prefill/decode loop, KV & recurrent state, sampling, verify harness                                                                                              | yes      |
| [`flm-cli/`](./crates/flm-cli)                       | `run`/`chat`/`bench`/`verify`/`inspect`/`serve`/`repack`/`agent`/`download`                                                                                      | yes      |
| [`flm-get/`](./crates/flm-get)                       | Hugging Face & compatible model acquisition client: resumable HTTP Range, LFS SHA-256 verification, catalogue markers                                            | **no**   |
| [`flm-serve/`](./crates/flm-serve)                   | OpenAI HTTP/SSE surface; **defines `InferenceBackend` + `MockBackend`** (DESIGN §16)                                                                             | **no**   |
| [`flm-testkit/`](./crates/flm-testkit)               | GPU gating, tolerances, golden vectors, tiny models, memory budget                                                                                               | **no**   |
| [`flm-runtime/`](./crates/flm-runtime)               | Multi-session scheduler: queue, sessions, prefix cache, cancellation, stats; owns the single GPU worker thread                                                   | yes      |
| [`flm-config/`](./crates/flm-config)                 | Shared `agent.toml` schema, precedence chain and provenance for CLI, app and server; no behaviour                                                                | **no**   |
| [`flm-agent/`](./crates/flm-agent)                   | Agent loop, tool registry + sandboxing, constrained decoding, durable tasks                                                                                      | **no**   |
| [`flm-agy-bridge/`](./crates/flm-agy-bridge)         | `agy-bridge` `Runtime` backend (`FlmRuntime`) powered by `flm-agent`                                                                                             | **no**   |
| [`flm-chat/`](./crates/flm-chat)                     | Chat state engine, tree branching, event logs, persistence                                                                                                       | **no**   |
| [`flm-markdown/`](./crates/flm-markdown)             | Shared Rust Markdown AST parser (`pulldown-cmark`) & syntax highlighting (`syntect`) SSOT for CLI, TUI & FFI                                                     | **no**   |
| [`agent-vcs-core/`](./crates/agent-vcs-core)         | Shared cross-platform agentic VCS primitives (`BloatGuard`, `IgnoreMatcher`, Histogram diff, 3-way merge, provenance, deleted-path DAG recovery)                 | **no**   |
| [`jj-tree-sync/`](./crates/jj-tree-sync)             | Pure-Rust colocated `.jj`+`.git` object/ref/reflog sync, atomic `fdatasync` persistence, crash-truncation self-healing, and two-tier advisory `flock`            | **no**   |
| [`flm-vcs/`](./crates/flm-vcs)                       | In-process Jujutsu workspace VCS, snapshot sandwich, sandbox, algebraic N-way tree merging                                                                       | **no**   |
| [`graph-device/`](./crates/graph-device)             | Coprocessor seam: `GraphDevice` / `PreparedGraph` / `Ticket` (`AsyncQueueGraph`, `InlineGraph`, `CpuGraph`, and planned Tier-1 CoreML/LiteRT NPU providers; §22) | **no**   |
| [`flm-fuzz/`](./crates/flm-fuzz)                     | Fuzzing harness and fuzz targets for critical code paths                                                                                                         | **no**   |
| [`flm-ffi/`](./crates/flm-ffi)                       | `flutter_rust_bridge` surface — type translation only, no logic                                                                                                  | **no**   |
| [`flm-web/`](./crates/flm-web)                       | wasm32: `OpfsSource`, download/quota manager, Worker entry, `WebLocalBackend`                                                                                    | yes      |
| [`app/`](./app)                                      | Flutter (Dart) app; not a Cargo crate, depends only on `flm-ffi` (§19.8)                                                                                         | —        |

---

## 3. Layering and modularity

**Dependency direction is one-way, downward.** No cycles, no back-references.

- GPU-free crates must build and test with **no Vulkan device present** — that is what keeps the server,
  agent and app testable on a GPU-less runner and makes a web build possible (DESIGN §15.1). Enforced by
  [`python3 scripts/check_layering.py`](./scripts/check_layering.py) over `normal` + `build` edges. Dev-dependencies are
  exempt: a GPU-free crate may dev-depend on `gpu-compute` for a cleanly-skipping GPU test. The set is
  `flm-common`, `-safetensors`, `-quant`, `-tokenizer`, `-serve`, `-testkit`, and later `-agent`, `-chat`
  and `-ffi`. Only `flm-runtime` bridges to the GPU.
- **Dual-implementation rule.** Every GPU kernel has a scalar CPU reference in the same module plus a test
  asserting agreement on seeded random inputs — the only tractable way to debug 24 layers with no GPU
  debugger, and the basis of the layer-by-layer parity harness.
- **CPU scope: small tests only.** The scalar path exists for single-op parity, `flm verify` layer
  debugging and tiny synthetic models. **Never run multi-token rollouts or 8B checkpoints on it** — full
  inference and benchmarks belong on the GPU.
- **Module hygiene.** `lib.rs` holds crate docs, `mod` declarations and a curated `pub use` — no logic.
  Modules are `pub(crate)` by default; `pub` means documented, tested and public API.
- **A module over ~500 lines is a smell.** One concept per module. Kernel modules are named after the
  operation (`qgemm.rs`), never the caller (`moe_layer_kernels.rs`).
- **Never inline a new execution path.** There are exactly **two** (prefill, decode). A fourth
  `if streaming && prefill` branch recreates the 1396-line Python `layer.py` this project replaces.

---

## 4. Single source of truth, DRY, no hardcoding

> [!CAUTION]
> A bare magic number **or string literal** is a bug waiting to be "cleaned up" by someone who does not know
> where it came from.

#### Living Design Documents & New Findings

- **Keep relevant design docs in mind and update them with new findings**: Design documents are living specifications. Always consult the relevant design documents ([`DESIGN.md`](./DESIGN.md), modular design specs in [`docs/design/`](./docs/design), and subsystem specs under [`docs/`](./docs)) before and during implementation. When discovering new findings, performance nuances, hardware quirks, or edge-case constraints during development, update the corresponding design documents alongside the code so the architecture remains truthfully documented.

#### Constants & Dynamic Topologies

- Architectural baseline constants (for tests, synthetic fixtures, and default fallbacks):
  [`flm-model/src/constants.rs`](./crates/flm-model/src/constants.rs) (`HIDDEN_SIZE`, `NUM_EXPERTS`,
  `QUANT_GROUP_SIZE`, …). Memory budgets: [`flm-testkit/src/budget.rs`](./crates/flm-testkit/src/budget.rs).
  Add to these; never re-derive locally.
- **Never hardcode tier-specific topology assumptions in production code.** Loaders, modules, oracles, and
  CLI commands must inspect `ModelSpec`, `ModelConfig`, and `SafeTensors` tensor descriptors at runtime to
  determine hidden size, number of experts, feature dimensions, active layer ranges (e.g. prerouter owner
  layers `6..=38` vs `7..=22`), routing modes (`SoftmaxTopK` vs `SigmoidGroupTopK`), and checkpoint sharding
  (`model.safetensors` vs `model.safetensors.index.json`).
- Every non-obvious constant (`1e-6`, `2.5`, `6e6`, …) carries a doc comment citing `DESIGN.md` or the
  reference implementation.
- Tolerances come from `flm_testkit::tolerance` — **never** an inline literal in a test.

#### Prompts

- **No prompt text in `.rs` files.** System prompts, personas, tool descriptions, summariser and title
  prompts, skills and slash-command bodies live in [`crates/flm-agent/prompts/`](./crates/flm-agent/prompts) as `.tmpl.md` files loaded via
  `md-tmpl` with typed frontmatter (DESIGN §13.9). `const SYSTEM_PROMPT: &str = "You are …"` is rejected on
  sight; the CI gate added by TODO L30.6 fails the build on any new occurrence.
- Compose prompts inside templates, never by `format!`-ing two templates together in Rust.

#### Reachability

- **A subsystem is not done until it is reachable from a product.** "Built and unit-tested" is not the
  definition of done; "built, unit-tested, **and exercised through a product entry point**" is. The entry
  points are `ChatApp`, the CLI, the FFI surface and the server. A test that constructs the type directly
  proves the type compiles, not that anything calls it.
- Every public constructor in `flm-agent`, `flm-chat` and `flm-config` has a caller outside its own crate and
  outside `#[cfg(test)]`, or it is deleted.
  [`python3 scripts/check_entrypoint_wiring.py`](./scripts/check_entrypoint_wiring.py) enforces this.
- This rule exists because the audit found the opposite pattern three times — `session_id: None`, an unwired
  `YieldHandler`, and a tool registry nothing registered into — each shipped behind a ticked checkbox.

#### Modules

- **`include!` is not a module system.** Hand-written Rust is split across files with `mod`, `pub(crate)` and
  `use` — never by textually pasting one source file into another. `include!` erases the module boundary it
  pretends to create: privacy no longer means anything, `rust-analyzer` navigation and `cargo fmt` see one
  giant file, a file included twice silently duplicates its items, and compiler errors point at the wrong
  line of the wrong file.
- **The one legitimate use is build-script output**: `include!(concat!(env!("OUT_DIR"), "/shader.rs"))`, for
  code generated at build time that by definition cannot live in the module tree. Nineteen of this repo's
  twenty occurrences are exactly that. Any `include!` with a **source-relative** path is a defect, and
  [`python3 scripts/check_no_source_includes.py`](./scripts/check_no_source_includes.py) fails the build on one.
- **Integration tests are not an exception.** Use `#[path = "…"] mod …;` — as
  [`flm-ops/tests/parity.rs`](./crates/flm-ops/tests/parity.rs) already does for its nine kernel-family
  modules — and reach shared helpers through `use crate::common::*;`.
- `include_str!` and `include_bytes!` embed **data**, not code, and remain the correct way to bake in
  prompts, shaders, golden vectors and fixtures.

#### Strings vs. Enums

- **Categorical domains MUST be enums:** Any closed set of variants (roles, finish reasons, token handling modes,
  combine modes, execution phases, quantization schemes, memory policies) belongs in a strongly typed `enum` (§7),
  never a string constant or loose `&str`. Parse wire strings (`serde`, CLI arguments) into enums immediately at the ingress boundary.
- **Open identifiers are documented constants:** For truly open identifiers that cross crate boundaries without a closed
  variant set (tensor names, env-var names, shader/kernel registry keys, file/dir names), every string is a documented
  `const &str` or newtype. No inline string literals in library code. A typo'd literal fails two hours into a checkpoint
  load; a typo'd `const` fails to compile.

| Kind                          | Home (declared once, never at a call site)                                     |
| ----------------------------- | ------------------------------------------------------------------------------ |
| Tensor names / templates      | `flm-model` weight-map module                                                  |
| Env-var names                 | the crate that reads them (`flm-testkit` for test vars), re-exported if shared |
| Shader / kernel registry keys | the registering kernel module in `flm-ops`                                     |
| File and directory names      | the module that opens them (`flm-safetensors`, `flm-cli`)                      |
| Special token string patterns | `flm-tokenizer`                                                                |

- Formatted names come from a pattern constant or a typed helper preserving `LayerIdx`/`ExpertId`:
  `const BLK_ATTN_Q_PROJ: &str = "model.layers.{}.self_attn.q_proj.weight";` — never a `format!` with an
  inline literal sprinkled across modules.
- **Exempt:** error/log message prose (keep it inline in `thiserror`/`tracing`), and test assertion text and
  fixture prose. Any _identifier_ interpolated into a message still comes from a constant, and a test
  referencing a real tensor name, env var or shader key uses the same constant the library does.
- WGSL values that also exist in Rust are injected via `{{…}}` (§9), never retyped.

#### Config over constants

- Runtime shapes come from `ModelConfig` / `GenerationConfig` / `StreamOptions`. Constants describe _the
  reference model_; config describes _this run_. Reading `NUM_EXPERTS` where `config.num_experts` belongs
  breaks every tiny model and every future checkpoint.
- Device properties (subgroup size, `maxStorageBufferRange`, descriptor and workgroup limits) are
  **queried**, never assumed. Apple GPUs are subgroup-32 _today_; hardcoding that is a portability bug.

#### Paths — never absolute, never machine-specific

> [!CAUTION]
> An absolute path is a hardcoded value with a worse failure mode: correct on one machine, and it survives
> review because it _looks_ like a working link. This applies to source, scripts, configs, CI **and docs** —
> a Markdown link is a path.

- Everything is relative to the workspace root or derived from one documented anchor:
  `env!("CARGO_MANIFEST_DIR")` in Rust, `$(git rev-parse --show-toplevel)` in scripts,
  `${{ github.workspace }}` in CI. Never `<HOME>`, a user name, or a machine-specific temp dir.
- Markdown links are repository-relative (`[DESIGN.md](DESIGN.md)`, `[DESIGN.md](../DESIGN.md)` from
  `docs/`, `#L12-L34` anchors as usual). A committed absolute `file://\/…` URL is a defect.
- **One anchor per kind.** Model dirs, cache locations, store roots and fixtures come from a config struct
  or one resolution helper; the _names_ are `const &str`, the _root_ is injected.
- Externally supplied paths (platform, CLI, FFI) are canonicalised and re-checked against their permitted
  root before use.
- Test paths are `tempdir`s or `CARGO_MANIFEST_DIR`-relative fixtures. Writing outside your tempdir is a
  defect even if the test passes.

_Enforcement:_ [`python3 scripts/check_no_abs_paths.py`](./scripts/check_no_abs_paths.py) in `just lint`. Absolute links
still present in `README.md`, `DESIGN.md`, `TODO.md` and `docs/` are **debt to sweep, not precedent**.

**DRY — one implementation per idea** (Golden Rule 23)

- `[workspace.dependencies]` and `[workspace.lints]` in [`Cargo.toml`](./Cargo.toml) are the single source of
  truth: every crate uses `dep.workspace = true` and `[lints] workspace = true`. No per-crate pins or lint
  tables.
- **The only sanctioned duplication is a GPU kernel and its CPU reference** (§3) — they exist to cross-check
  each other. Duplication anywhere else is a defect.

_Where shared code lives._ Before writing anything, find the existing one:

| Kind                                                      | Home                                                                                                      |
| --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Shared WGSL (unpack, reductions, addressing, activations) | a fragment in [`flm-ops/shaders/`](./crates/flm-ops/shaders) behind `//!include` — never copy-pasted (§9) |
| Values that exist in both Rust and WGSL                   | injected via `{{…}}` (§9), never retyped                                                                  |
| Quantised matrix views, dequant, scalar cores             | `flm-quant` — used by every CPU reference, the loader and `repack`                                        |
| Layer walk, plans, config, policy decisions               | `flm-common` — GPU-free, so it is testable without a device                                               |
| Anything two crates need                                  | the **lowest** crate both can see; never a copy in each                                                   |

_The decomposition rule._ Two kernels or functions that differ only in how their input is produced or their
output consumed are **one implementation with a shared core**, not two files. State the prologue, the shared
core and the epilogue explicitly; if the core is identical, it is `//!include`d or called, not retyped.

_Enforcement:_ [`python3 scripts/check_shader_duplication.py`](./scripts/check_shader_duplication.py) flags repeated
normalised token sequences across `.wgsl` files;
[`python3 scripts/check_no_inline_wgsl.py`](./scripts/check_no_inline_wgsl.py) and
[`cargo run -p wgsl-tmpl --example lint_shaders`](./crates/wgsl-tmpl/examples/lint_shaders.rs) keep shaders in files and valid. Adding a fifth
quantised matrix kernel that does not include the shared core is rejected in review.

---

## 5. Lints — no allows, at any scope, and think twice before adding `NOLINT`

> [!CAUTION]
> **`#[allow(...)]` is banned at every scope, and `// NOLINT:` is NOT a routine suppression tool.** Think twice before adding a `NOLINT` comment! By default we must **never** add `NOLINT`, but instead address and fix the lint directly. Generic rubber-stamp suppressions like `// NOLINT: verified safe fallback`, `// NOLINT: default value is intentional`, or `// NOLINT: non-critical fallible probe` are strictly forbidden. A lint that fires is telling you something true; change the code.

1. **By default, NEVER add `NOLINT` — fix the code.** Every lint and `lint_hygiene.py` check has a clean, mechanical fix: handle the `Result`/`Option` explicitly, log or propagate the error, use checked/try conversions or domain types, and refactor instead of suppressing.
2. **Zero `lint_hygiene` allowlists and zero `NOLINT` on error-swallowing patterns.** The `scripts/lint_hygiene.py` linter MUST NOT contain baseline location allowlists (`KNOWN_BASELINE_LOCATIONS`), file exemptions (`KNOWN_LONG_FILES`), or grandfathered lists. Never place `// NOLINT:` above `if let Ok(...)`, `.unwrap_or_default()`, `.ok()`, `.is_ok()`/`.is_err()`, `|_|`, `Err(_)`, `let _ =`, `.unwrap_or(0)`, `.unwrap_or(T::MAX)`, or `catch (_)` — fix the error handling or value conversion properly.
3. **Think twice before adding any `NOLINT` comment.** If—and only if—you have verified that a compiler lint cannot be resolved by refactoring the code (for example, an `unsafe` FFI/libc signature or an IEEE-754 float literal in a mathematical constant), use **`#[expect(lint, reason = "…")]` on the smallest item**, preceded by a mandatory, specific **`// NOLINT: <exact structural invariant>`** comment on the line immediately above. `expect` fails the build once it becomes unnecessary, so it cannot rot. **`#[expect]` at crate or module scope is an `allow` with manners and is equally banned.**
4. **Every `NOLINT` / `#[expect]` is a high-visibility debt marker:** justified in the PR, audited continuously, and rejectable by a reviewer. Writing the same one three times means the code wants refactoring.
5. Workspace-wide exceptions are a `Cargo.toml` decision, reviewed once, listed in `DESIGN.md` §13.3. Current closed list: `module_name_repetitions`, `cargo_common_metadata`, `multiple_crate_versions`, `suboptimal_flops`, `option_if_let_else`, `branches_sharing_code`. Extending it needs a PR argument.
6. **`missing_docs`, `unsafe_code`, `too_many_lines` and `too_many_arguments` have no exception whatsoever.**

#### How to fix the lints this tree actually hits

| Lint                                               | The fix — not an `allow`                                                                                                                                                            |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `indexing_slicing`                                 | `.get(i).ok_or(Error::…)?`, `chunks_exact`, iterators, slice patterns. In hot loops hoist one bounds-checked slice — _faster_, not slower                                           |
| `cast_possible_truncation` / `cast_precision_loss` | `u32::try_from(x)?`, or `debug_assert!` + `// SAFETY-OF-CAST:` under `#[expect]` where the bound is structural                                                                      |
| `too_many_arguments`                               | **Never suppress.** Introduce domain types, newtypes, or parameter structs (e.g. `QuantizedMatrix`, `StackedQuantizedWeights`) — better ergonomics, cache behaviour, and call sites |
| `too_many_lines`                                   | **Never suppress.** Split into small, well-named helpers                                                                                                                            |
| `struct_excessive_bools`                           | Enums (§7). Three bools is eight states, most illegal                                                                                                                               |
| `large_enum_variant`                               | `Box` the fat variant                                                                                                                                                               |
| `float_cmp`                                        | Compare against `flm_testkit::tolerance`, never `==`                                                                                                                                |
| `dead_code`                                        | Delete it, or `#[cfg(test)]` it if genuinely test-only                                                                                                                              |
| `non_upper_case_globals`                           | Rename the constant, or generate conforming names from a macro                                                                                                                      |
| `mut_from_ref`                                     | Rework the borrow — this one flags real UB potential                                                                                                                                |
| `missing_errors_doc` / `missing_panics_doc`        | Write the doc section. Twenty seconds                                                                                                                                               |
| `integer_division`                                 | `div_ceil`, `div_euclid`, or `#[expect]` stating truncation is intended                                                                                                             |
| `print_stdout` / `print_stderr`                    | `tracing` in libraries; the CLI's output helper in `flm-cli`                                                                                                                        |

**Test relaxations are configuration, not attributes.** Panicking _is_ the failure mode in tests, so it
belongs in [`clippy.toml`](./clippy.toml) — configured once, applied uniformly, impossible to widen by
accident:

```toml
allow-unwrap-in-tests = true
allow-expect-in-tests = true
allow-panic-in-tests = true
allow-indexing-slicing-in-tests = true
allow-print-in-tests = true
allow-useless-vec-in-tests = true
allow-dbg-in-tests = false   # left-over scaffolding even in a test
```

`#![cfg_attr(test, allow(...))]` is **not** an acceptable substitute. Integration tests in `tests/` add no
attributes either.

#### `unsafe`

- Permitted only in `gpu-compute` and `flm-ops`; every other crate keeps `#![forbid(unsafe_code)]`. Two
  need a narrow exception and use `#![deny(unsafe_code)]` + one item-scoped `#[expect(unsafe_code, …)]`:
  `flm-safetensors` (`mmap`) and `flm-cli` (`getrusage` shim in `rusage.rs`). No third without a PR
  argument; never widen to crate-scope `allow`.
- Every `unsafe {}` carries a `// SAFETY:` comment. `undocumented_unsafe_blocks`,
  `multiple_unsafe_ops_per_block` and `unsafe_op_in_unsafe_fn` are denied.
- A new `unsafe impl Send`/`Sync` requires a written PR argument.

**Current debt.** `python3 scripts/check_no_allows.py` reports **0 allows** — that battle is won, do not reopen it. The
residue is **413 item-scoped `#[expect(…, reason)]`** (gate count, 2026-09-22; it was 149 on 2026-09-13), each a debt
marker. **Touching a file that carries one means removing the suppression for the code you touched.** Never convert
one back to an `allow`, and never add an `#[expect]` for a lint in the "not permitted" row. The original burn-down
(**L0.30**) is archived; the 11 residual `scripts/lint_hygiene.py` hits are TODO **L97.A.3**. Per-lint counts below are
from a multi-line-aware census of `#[expect(` attributes (407 attributes, several naming two lints), 2026-09-22.

| Count    | Lint                                                                                                    | Remediation                                                                                                  |
| -------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 153      | `cast_precision_loss`                                                                                   | `try_from` + `?`; keep only with a `// SAFETY-OF-CAST:` bound that is structural                             |
| 97       | `cast_possible_truncation`                                                                              | as above                                                                                                     |
| 48       | `indexing_slicing`                                                                                      | **Golden rule 3.** `get(..)` + `?` or a typed error; in library code a slice panic is a bug                  |
| 37       | `cast_sign_loss`                                                                                        | `try_from` + `?`, or carry a `usize` from the source                                                         |
| 31       | `integer_division`                                                                                      | `div_ceil` / `div_euclid`, or state that truncation is intended                                              |
| 21       | `print_stdout`                                                                                          | The CLI output helper (archived TODO L0.31); `tracing` in library code                                       |
| 18       | `expect_used` ×10 · `panic` ×5 · `unwrap_used` ×3                                                       | **Golden rule 3.** In library code these are bugs — typed errors instead                                     |
| 15       | `struct_excessive_bools`                                                                                | One enum (or a bitflags newtype) per cluster of booleans                                                     |
| 13       | `future_not_send`                                                                                       | No `Rc`/`RefCell`/`MutexGuard` held across an `.await`; `Arc` + scoped guards                                |
| 7        | `excessive_precision`                                                                                   | Trim the literal to what `f32` represents                                                                    |
| 5        | `unsafe_code`                                                                                           | Only `flm-safetensors` (`mmap`) and `flm-cli` (`getrusage`) are permitted                                    |
| 3        | `float_cmp`                                                                                             | Compare against `flm_testkit::tolerance`                                                                     |
| **0**    | **`too_many_lines`**                                                                                    | **Not permitted at any scope, `expect` included (rule 12).** Was 4 on 2026-09-13; keep it at 0               |
| ≤ 8 each | `unused_self` 8 · `similar_names` 6 · `needless_pass_by_value` 6 · `print_stderr` 5 · 30 lints ≤ 4 each | Mechanical: renames, borrows, `Box`, `tracing`; run `scripts/lint_hygiene.py` for the residue (TODO L97.A.3) |

By crate: `flm-train` 61 · `flm-ops` 52 · `flm-cli` 39 · `flm-stream` 38 · `flm-engine` 27 · `flm-web` 25 ·
`flm-model` 23 · `flm-testkit` 22 · `gpu-compute` 19 · `flm-agent` 18 · `flm-quant` 14 · `flm-runtime` 14 ·
`flm-ffi` 12 · `flm-common` 10 · `flm-chat` 8 · `flm-serve` 6 · `flm-safetensors` 6 · `flm-get` 5 · `flm-tokenizer` 4 ·
`flm-config` 4.

---

## 6. Errors, docs, comments

- **NEVER ignore returns or swallow errors in ANY language:**
  - **Never discard return values:** Avoid `.map(|_| ())`, `let _ = ...`, `let _val = ...`, or `drop(...)` to throw away
    meaningful computation results, status codes, or `Result`s. If a function returns useful data (e.g. generated text,
    processed counts, or handles), preserve and thread it through the call graph. Discarding return values in tests
    (`let _ = set.insert(...)`) is equally banned: write explicit assertions (`assert!(set.insert(...))`) to verify
    invariants instead of silencing compiler warnings.
  - **Never swallow errors in any language (Rust, Dart/Flutter, Kotlin, Swift, Python, TypeScript, Shell):** Never use `.is_ok_and(...)`, `.is_ok()`, `.is_err_and(...)`, `.is_err()`, `.ok()`, `.unwrap_or(...)`, `.unwrap_or_default()`, `.unwrap_or_else(|_| ...)`, `.map_or(...)`, `.map_or_else(|_| ..., ...)`, `.map_err(|_| ...)`, `.or_else(|_| ...)`, `|_|` or `|_e|` in error closures, `Err(_) => ...` / `Err(_e) => ...` / wildcard `_ => ...` match arms on `Result`, `if let Ok(_) = ...` without an `else` handling the `Err`, `while let Ok(_) = ...`, `catch (_) {}`, comment-only `catch` blocks (`catch (e) { /* fall through */ }`), `except Exception: pass`, or any other construct that discards the concrete error `e`. **This list is illustrative, not exhaustive: ANY combinator, closure, match arm, or control-flow branch that ignores, masks, or drops an error without propagating or logging it is strictly forbidden.** When an error happens, you must either propagate it (`?`, `rethrow`, `raise`) or explicitly bind and log the concrete error (`err`) and stack trace (`tracing::error!(error = %err, ...)` / `tracing::warn!(error = %err, ...)` in Rust; `debugPrint('...: $err\n$stackTrace')` in Dart/Flutter).
  - **No silent defaults on error:** Falling back to a default value on error (`.unwrap_or_default()`, `.unwrap_or(...)`, `.unwrap_or_else(|_| ...)`, `.ok()`, `.is_ok_and(...)`, `Err(_) => default`, silent `catch` returning a dummy object) without logging the failure hides silent bugs and corruption. Log the concrete error with full context before falling back if a fallback is strictly required by specification.
- One `#[non_exhaustive]` `thiserror` enum per library crate. Never `anyhow` in a library; `flm-cli` may
  use it for top-level context.
- Errors carry context: not `InvalidShape` but
  `ShapeMismatch { tensor: String, expected: Shape, got: Shape }`. Debugging a 1196-tensor checkpoint with
  contextless errors is miserable.
- Constructors return `Result` — no partially-initialised objects. RAII everywhere; no forgettable
  `destroy()`/`close()`.
- An invariant that "cannot fail" gets an `INVARIANT:` comment and a `debug_assert!`, not an `.unwrap()`.
- `missing_docs` is denied. Each `lib.rs` states **which layer it is and what it may depend on**. Kernel
  modules document the exact formula and link the reference implementation.
- Comments explain _why_, not _what_. The `gpu-compute` comments are house style — they justify decisions
  ("macOS `madvise` only warms roughly half the file, so…") rather than narrating code.

---

## 7. Strong typing

- **Enums over booleans (eliminate the "boolean trap"):**
  - **No bare boolean arguments in signatures:** Never pass bare `bool` flags to functions (`add_special: bool`,
    `add_to_output: bool`, `skip_special: bool`). Even a single boolean parameter produces opaque, unreadable
    call sites (`record_combine(..., true)` vs `record_combine(..., CombineMode::Accumulate)`). Use dedicated
    two-variant domain enums (`CombineMode::{Accumulate, Overwrite}`, `SpecialTokens::{Include, Omit}`).
  - **No multi-bool state flags:** Multiple booleans on a struct (`is_recording`, `is_submitted`, `is_ended` or
    `is_first`, `finished`) represent $2^N$ states where almost all are illegal or nonsensical. Replace multi-boolean
    state flags with an explicit state machine enum (`CommandBufferState::{Recording, Ended, Submitted, Ready}`,
    `GeneratorPhase::{Prefill, Decoding, Finished(FinishReason)}`).
- **Enums over stringly-typed fields and constants:**
  - Any closed domain must be an enum, never a `String` or raw `&str`: roles (`Role::{System, User, Assistant, Tool}`),
    completion finish reasons (`FinishReason::{Stop, Length, ContentFilter, ToolCalls}`), router kinds, attention kinds,
    residency policies, and memory policies.
  - At system and wire boundaries (REST DTOs, HuggingFace `config.json`, CLI inputs), parse string inputs into
    strongly-typed enums immediately upon ingress (`#[serde(rename_all = "...")]`). Internal engine and model layers
    must never pass around unvalidated string tags.
- **Enums for mutually exclusive configurations:**
  - When struct fields are valid only in certain modes (e.g. `greedy: bool` alongside `temperature`, `top_k`, `top_p`),
    decompose the struct into an enum of variants (`SamplingStrategy::Greedy` vs `SamplingStrategy::Stochastic { ... }`).
    This structurally prevents invalid configurations (such as setting a sampling temperature when greedy sampling is active).
- **Newtypes for identifiers:** `SlotId`, `LayerIdx`, `ExpertId`, `TokenId` — a bare `u32` for all of them is
  how you index experts with a layer number. Derive `Copy, Eq, Hash, Debug`; expose `.get()`, not the field.
- **Domain types and newtypes over loose primitives and bare slice arrays:**
  - Never pass loose tuples of 8+ buffers and dimensions, and never return or accept anonymous fixed-size slice arrays (`[&[u8]; 9]`) or positional tuples (`(&[u8], &[u8], &[u8])`) in high-level domain APIs.
  - Use zero-cost slice newtypes (`WeightSlice<'a>`, `ScaleSlice<'a>`, `BiasSlice<'a>`) implementing `Deref<Target = [u8]>` so that weights, scales, and biases cannot be transposed at high-level call sites, while low-level byte/SIMD utilities accept `&[u8]` via deref coercion without ceremony.
  - Group projection components into named domain structs (`ProjectionBundleRef<'a>`, `LayerBlockRef<'a>`, `ExpertBundleRef<'a>`, `QuantizedMatrix`, `StackedQuantizedWeights`) or scheme-aware dynamic views (`BundleView<'a>`). Never hardcode a fixed part count across quantization schemes (e.g. assuming 9 slices for affine 4-bit with bias when BF16 has 3 and bias-free models have 6). Newtypes and domain models make bounds and invariants structurally enforced, make functions testable in isolation, and eliminate argument-explosion lints at source.
- **Units in the type or the name:** `size_bytes`, `_ms`, `_elems`.
- **Make illegal states unrepresentable:** A `GpuTensor` that cannot exist without a live allocation, a
  residency ticket unusable after eviction. Typestate/RAII guards over runtime checks.
- **Strictly typed serialization — no `json!` or dynamic `Value` manipulation in library/protocol code:**
  - **Ban `serde_json::json!({...})` in library code:** The `json!` macro bypasses compile-time type checking,
    invites silent key typos, and obscures schema contracts. Never construct wire payloads, event frames,
    tool definitions, tool arguments, tool responses, or REST DTOs using ad-hoc `json!` macros or loose string
    maps (`HashMap<String, Value>`).
  - **Dedicated, schema-backed DTO structs/enums:** Every serializable domain concept must have a dedicated Rust
    `struct` or `enum` deriving `#[derive(Serialize, Deserialize)]`. Use strongly-typed fields, newtypes
    (`SessionId`, `MessageId`), domain enums (`Role`, `ToolCallType`, `FinishReason`), and explicit Serde attributes
    (`#[serde(rename_all = "snake_case")]`, `#[serde(skip_serializing_if = "Option::is_none")]`).
  - **Typed Serde pipelines over dynamic DOM navigation:** Serialize via `serde_json::to_string(&dto)` /
    `serde_json::to_vec(&dto)` and deserialize directly into typed structs via `serde_json::from_str::<Dto>(&wire)`
    or `serde_json::from_slice::<Dto>(&bytes)`. Never parse into untyped `serde_json::Value` to manually index
    with `.get("field")` or `val["field"]`. If dynamic JSON is strictly unavoidable at an external, untyped plugin
    boundary, validate and convert it into a strongly-typed domain struct immediately at the ingress seam.
- **Builders** beyond four optional parameters. `#[must_use]` wherever dropping the result is a bug
  (`unused_must_use` is denied).
- Zero-cost is the standard: generics and `#[inline]` in hot paths; `dyn` only at registry/config boundaries
  hit once per model load.

#### Dart & Flutter strong typing

- **Enhanced enums over string switching and loose constants:** Categorical domains (themes, execution paths, tool statuses, roles, presets, message statuses) must be Dart enhanced enums with `const` constructors holding strongly-typed metadata (e.g. `wireName`, `displayName`, `icon`, `tooltip`, `materialThemeMode`, `effectiveThemeData`).
- **Exhaustive pattern matching:** Use Dart switch expressions (`switch (this) { ... }`) for state transitions, event handling, and theme/status mapping to leverage compiler-enforced exhaustiveness. Never match on raw string literals (`if (mode == 'light')`) at internal or UI layers; parse into enums immediately at ingress boundaries.
- **Sealed classes for polymorphic states and event streams:** Complex hierarchical payloads (such as `TurnEvent`, `InferenceStats`, `Attachment`) must use `sealed class` hierarchies with strongly typed subclasses, enabling safe destructuring and exhaustive handling without dynamic casting.
- **Strict constant discipline:** UI dimensions, paddings, durations, opacities, query parameter keys, wire names, and display strings must be centralized in `LayoutConstants`, `ThemeConstants`, and `StringConstants`. Never author inline magic numbers or string literals in widgets.

---

## 8. Performance: gpu-compute first, SIMD second, measurement always

1. **If it touches model-sized data, it runs on the GPU:** GEMV/GEMM, norms, softmax, RoPE, attention,
   routing, MoE combine, sampling. **Routing is computed on-device**; only the 32 B of `topk_indices`
   crosses to the host, once per MoE layer, to service LRU residency. That sync is mandatory — layers 1..7
   are unpredicted, and a compute shader cannot issue an NVMe read (DESIGN §6.7.7). Budget: one residency
   sync per MoE layer plus one sampling sync per token. Nothing else crosses.
2. **Everything else loop-heavy uses SIMD:** CPU reference kernels, quant/dequant, bf16↔f32, tokenizer inner
   loops, IO staging. **No SIMD exists in the tree yet** — open work. Prefer `std::simd`, else
   `#[cfg(target_arch)]`-gated `std::arch` behind a scalar fallback tested for equivalence. Runtime-detect
   (`is_aarch64_feature_detected!`); never assume NEON/AVX2.
3. **Nothing is optimised on vibes.** No `unsafe`, intrinsic or unrolled loop lands without a before/after number.

**GPU checklist** (MoltenVK-shaped, DESIGN §6.5)

- Bytes moved is the metric: coalesce reads, keep 4-bit weights packed until the last moment, fuse
  elementwise chains (`swiglu` is one kernel, not three).
- **No cooperative matrix on MoltenVK** — hand-tiled GEMM only.
- **≤ 8 descriptor bindings per kernel** ([`python3 scripts/check_descriptor_count.py`](./scripts/check_descriptor_count.py));
  prefer an arena + push-constant offsets. Push constants ≈ 4 KB: scalars only, never data.
- Query subgroup size; chunk arenas against `maxStorageBufferRange`.
- Reuse pipelines and descriptor sets (`KernelRegistry` compiles once at startup and reports timing);
  allocate from pools (persistent / scratch bump / expert slot), never per dispatch.
- Overlap IO with compute: expert prefetch is in flight while the previous layer computes.

#### Zero-allocation and memory efficiency in execution paths

- **Zero heap allocations in hot loops:** The per-token decode loop, GEMV/GEMM, attention, dequantization, routing,
  and layer passes must be zero-allocation on the steady state.
- **Views and borrows over owned copies:** Never clone or `.to_vec()` tensor slices, weights, scales, or biases.
  Domain abstractions (`QuantizedMatrix`, `StackedQuantizedWeights`) wrap borrowed slices (`&'a [u32]`, `&'a [half::bf16]`).
- **Workspace and scratch buffer reuse:** Functions requiring intermediate working memory (such as `qmv_scratch`, `qmm`,
  `gather_qmm`) must accept caller-provided scratch buffers (`scratch: Option<&mut [f32]>`) or hoist workspace
  allocation outside iteration loops.
- **Stack buffers with heap fallback:** When scratch is not provided, use fixed-size stack arrays (e.g.
  `[0.0f32; MAX_STACK_GROUPS]`) for standard dimension sizes, falling back to a single heap allocation only when sizes
  exceed stack limits.
- **Preallocate with capacity:** When constructing collections outside hot loops, always use `Vec::with_capacity` or
  exact sizing; never reallocate incrementally.
- **Direct string writing over formatting macros:** In `fmt::Display` and string generation routines, never use
  `write!(f, "{CONST}")` or `write!(f, "{}", static_str)` to emit compile-time constants, enum tag strings, or
  static string slices. Use `f.write_str(CONST)` (or `self.as_str()`) directly to avoid `format_args!` machinery,
  runtime format string parsing, and unnecessary overhead.

#### Profiling

- GPU: `gpu-compute` timestamp/timeline queries per kernel. `FLM_VALIDATION=1` is for correctness runs only,
  never measurements.
- CPU: `cargo flamegraph` / `samply` / Instruments; criterion for microbenchmarks.
- Track regressions against [`benches/baseline.json`](./benches/baseline.json) and `flm-testkit::budget`.
- Report what matters: **decode tok/s, prefill tok/s, peak RSS, expert cache hit rate**.
- `[profile.release]` sets `lto = "thin"`, `codegen-units = 16`, and `strip = "symbols"` (parallel ThinLTO
  codegen while keeping default `panic = "unwind"` for worker `catch_unwind` isolation). Benchmark with
  `--release`; never quote a debug build.

---

## 9. Shaders

> [!CAUTION]
> **Never write WGSL inside a `.rs` file** — no `const SHADER: &str = r"…"`, no `format!`/`concat!`-assembled
> source, no per-test heredoc. Embedded shaders are invisible to build-time validation, the descriptor-count
> check, highlighting and `grep`, and silently drift from their Rust constants. Enforced by
> [`python3 scripts/check_no_inline_wgsl.py`](./scripts/check_no_inline_wgsl.py).

| Directory                                                          | Contents                                                                              |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------- |
| [`flm-ops/shaders/`](./crates/flm-ops/shaders)                     | All production kernels — one file per kernel family, plus `include/` shared fragments |
| [`gpu-compute/shaders/`](./crates/gpu-compute/shaders)             | The crate's own kernels, used by `examples/` and doc examples                         |
| [`gpu-compute/tests/shaders/`](./crates/gpu-compute/tests/shaders) | Fixtures probing runtime behaviour: layout rules, entry-point selection, subgroups    |
| `<crate>/benches/shaders/`                                         | Benchmark-only shaders                                                                |

- Anything used outside tests belongs in the crate's **top-level** `shaders/`. If an example, bench or
  library needs it, it is not a test fixture.
- Applies equally to examples, benches, unit/integration tests and doc examples: a "tiny throwaway shader"
  still gets a file.
- `snake_case` names matching the owning kernel module or example (`qgemm.wgsl`, `saxpy.wgsl`); test shaders
  are named for the property they exercise, never `test1.wgsl`.
- A shader needed by two callers moves to the lowest common `shaders/` dir or becomes a `//!include`
  fragment in `shaders/include/` — never copy-pasted (Golden Rule 23).

**Loading** — the only sanctioned path. Registering the directory is what buys build-time validation and
`rerun-if-changed`; a bare `include_str!` bypasses the gate.

```rust
// build.rs
wgsl_tmpl::build_support::embed_shader_dir(SHADER_DIR, SHADER_MACRO)?;

// src/lib.rs, before the modules that use it
include!(concat!(env!("OUT_DIR"), "/shader.rs"));
const NORM_WGSL: &str = shader!("norm");
```

**Templating** via [`wgsl-tmpl`](./crates/wgsl-tmpl), re-exported as `gpu_compute::Template`:

| Directive                                               | Meaning                                                                |
| ------------------------------------------------------- | ---------------------------------------------------------------------- |
| `{{NAME}}`                                              | Scalar substitution — tile sizes, head dim, workgroup size, group size |
| `//!include "name"`                                     | Textual include of `name.wgsl`                                         |
| `//!if FLAG` / `//!ifnot FLAG` / `//!else` / `//!endif` | Conditional compilation                                                |

- **Any value that also exists in Rust is injected, not duplicated** (`HEAD_DIM`, `GROUP_SIZE`,
  `WORKGROUP_SIZE`, `NIBBLES_PER_U32`, tile shapes). A literal `64` meaning "quant group size" is a bug.
- Workgroup size and tile shape are template parameters chosen against **queried** device limits — one
  shader, tuned per device, no second file.
- Shared math (`erf`, `silu`, dequant addressing, f32 reductions) lives in a `//!include` fragment.
- **`//!include` is strictly module-level (brace depth `0`) — NEVER inside a `fn` or `struct` body.**
  Shared fragments in `shaders/include/` must define top-level `struct`s, `const`s, and `fn`s with explicit
  parameters and return types. Never splice statement blocks into the middle of a function body that read or
  inject ambient local variables, and remember that `wgsl-tmpl` deduplicates `//!include`s per `(stem, scope)`
  module-wide (`ErrorKind::IncludeInsideBlock`).
- `embed_shader_dir` parses every registered shader at build time, so an unknown directive, unbalanced
  `//!if`, unresolvable or mid-block `//!include` or malformed `{{…}}` fails `cargo build`. Placeholder _values_ come from
  queried limits and are resolved by `Template::expand`.

#### Status (measured 2026-09-14): substitution is done; fragment reuse is not

| Capability             | Adoption in `flm-ops/shaders/`                                                               |
| ---------------------- | -------------------------------------------------------------------------------------------- |
| `{{…}}` substitution   | **22 / 22 shaders**, 22 distinct placeholders — no constant is retyped between Rust and WGSL |
| `//!if` conditionals   | **22 / 22 shaders**                                                                          |
| `//!include` fragments | **11 / 22** — and **none** of the four hot quantised GEMV kernels                            |

> [!CAUTION]
> **The remaining shader debt is duplication, not templating** (Golden Rule 23).
> [`python3 scripts/check_shader_duplication.py`](./scripts/check_shader_duplication.py) reports **61 duplicated 6-line
> blocks**: the eight-nibble unpack appears verbatim in `qmv`, `gather_qmv`, `rmsnorm_qmv` and
> `swiglu_down_proj`; `norm` and `norm_gated` share 24 blocks. Those four GEMV kernels now run at
> **154 / 112 / 78 / 30 GB/s** — the spread is the drift between copies.
>
> When you meaningfully touch one of these shaders, extract the shared body into
> `flm-ops/shaders/include/` and `//!include` it — do not add a fifth copy. The script is a **ratchet**:
> lower its `BASELINE_BLOCKS` when you reduce duplication; never raise it.

**A shader is done when it has:** a CPU reference in the matching Rust module; a GPU-vs-CPU parity test on
seeded random inputs using `flm_testkit::tolerance`; a golden-vector check against the MLX reference where
one exists; edge cases (empty, non-multiple-of-workgroup, single element, maximum size); ≤ 8 descriptors and
a passing template check.

---

## 10. Testing

| Kind                          | Location                               | GPU | Runtime   |
| ----------------------------- | -------------------------------------- | --- | --------- |
| Unit / CPU reference          | `#[cfg(test)]` in-module               | no  | ms        |
| Property                      | `tests/prop_*.rs` (`fast_rands`)       | no  | s         |
| GPU parity                    | `tests/kernel_*.rs`, `tests/parity.rs` | yes | s         |
| Integration (tiny model)      | `tests/tiny_*.rs`                      | yes | s         |
| Integration (real checkpoint) | `tests/model_*.rs`, `#[ignore]`        | yes | minutes   |
| Bench                         | `benches/*` (criterion)                | yes | on demand |

#### RAM budget — the hardest rule in this file

> [!CAUTION]
> **CRITICAL: WE MUST NOT RUN TESTS WITH HIGH RAM USAGE (OR IF STRICTLY NECESSARY, ONLY WHEN CLEARLY AND ACTIVELY MONITORING RAM). NEVER RUN HIGH-RAM TESTS IN PARALLEL.**
> Tests must **never** OOM or exhaust host memory. `cargo test --workspace` stays under **1 GB peak RSS**.
> Parallel test runners (`cargo test`, `cargo nextest`) spawn multi-threaded or multi-process test runners
> by default; running memory-intensive tests concurrently compounds RAM consumption and will freeze or crash
> the machine. An agent that causes swapping or OOM has failed the task regardless of whether the tests passed.

- **Agents MUST NOT run high-RAM tests by default:** Standard test runs must never load multi-gigabyte models,
  checkpoints, or large synthetic allocations. Standard test suites must run comfortably within conservative
  memory limits (< 1 GB peak RSS).
- **If strictly necessary, run ONLY with clear, active RAM monitoring:** If running a test with high or
  uncertain memory demands is genuinely unavoidable (e.g. verifying real-weight parity or hard memory budget
  ceilings), the agent **MUST clearly and actively monitor host RAM usage** throughout the entire execution
  (checking RSS frequently via process/system tools). If memory spikes unexpectedly or approaches limits,
  terminate the test immediately.
- **Strictly NO high-RAM tests in parallel:** Heavy or memory-intensive tests must **NEVER** be run concurrently.
  When permitted, they must execute strictly in isolation and serially (e.g. `cargo test <test_name> -- --test-threads=1`).
- **Double-check every test before running:** Agents **must** inspect test definitions, fixtures, tensor shapes,
  and model configurations before triggering test commands. Verify allocations and batch sizes upfront;
  never execute tests blindly.
- The ~4.63 GB `models/edge0-8b/model.safetensors` is **never** loaded unconditionally: gate it behind
  `FLM_TEST_REAL_WEIGHTS=1` **and** `#[ignore]`.
- Default runs use compact synthetic models (`make_dummy_model` / `Model::zeros` / `tiny_model`) sized from
  `ModelConfig` (`num_experts = 8`, `intermediate_size = 512`, …), never from the 8B constants.
- Share expensive fixtures across parallel threads with `OnceLock<Arc<…>>`; never build a `Model` or `Engine`
  per test.
- **No full-8B multi-token rollouts on the CPU reference** (§3). Real-checkpoint generation is GPU-only.
- Assert the budget with `flm_testkit::budget` rather than eyeballing.
- **Check Host Load & Strict CPU/Thread Capping:** Parallel test runners (`cargo test`, `cargo nextest`) and compiler workers spawn across all host cores by default. On shared development machines, **other agents and heavy background compilation or analysis workloads may run concurrently.** Always inspect system load (`uptime`, `cat /proc/loadavg`) before initiating expensive builds or test suites. If the load average is elevated (> 16-20 on this 64-core machine), throttle compiler concurrency down to `-j 4` (or `-j 2`) and test execution to `--test-threads=2` (or serial `--test-threads=1`), or wait for load spikes to settle. Always cap cargo build jobs (`cargo build -j 8` max) and test execution parallelism (`cargo test -j 4 -- --test-threads=4`). Standard workspace suites MUST NOT run with unconstrained thread counts.
- **Process & Socket Leak Prevention:** Kill every spawned child process, mock server, IPC pipe, and IO thread on drop (`Drop` guard with SIGTERM -> kill fallback). Tests creating network sockets, TCP listeners, or Unix domain sockets must close them deterministically; leaking open sockets or connections rapidly causes host-wide ephemeral port exhaustion (`EADDRNOTAVAIL`), breaking network access and system health daemons. Leaked prefetch threads holding mapped memory are equally banned.
- **Disk space monitoring & periodic `cargo clean`:** Build and test artifacts rapidly accumulate (exceeding
  20+ GB in `target/`). The supervisor and worker agents must periodically check available host disk space
  (`df -h .`) and run `cargo clean` between milestone steps and after heavy build/test cycles whenever `target/`
  swells or available host disk space drops below ~25 GB to prevent disk exhaustion.

### 10.1 A test that cannot fail is not a test

> [!CAUTION]
> Every pathology below has already shipped in this repository as green "evidence", and each one caused
> downstream items to be marked `[x]` on top of code that did not work. Treat any `[x]` backed by one of
> these as **unverified**.

**The mandatory red check.** Before you claim a test verifies a behaviour, break the behaviour and watch
the test fail: delete the barrier, unwire the guard, restore the constant, remove the clamp. Then restore
the code and watch it pass. Record both outcomes in the PR/TODO note. A test never observed failing is an
assertion about your intentions, not about the code.

| Pathology                                | What it looks like                                                                                                                  | Why it passes on broken code                                                                                                                   |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **Skip-guard swallowing a real failure** | `KernelRegistry::new(ctx).ok()?`, `let Some(x) = setup() else { return };` where `setup` can fail for reasons _other_ than "no GPU" | A broken shader makes the test **skip**, and a skip is reported as success — on exactly the failure the test exists to catch                   |
| **All-zero fixture**                     | `Model::zeros` with all-zero weights **and** all-zero input                                                                         | `0 * anything == 0`: wrong tile indexing, mis-applied scales and transposed weights are all invisible. Seeded random, always (§10 conventions) |
| **Inline re-implementation**             | The test recomputes the clamp/rounding/selection instead of calling the production symbol                                           | Stays green after the production code is deleted. **Call the entry point you are testing**                                                     |
| **Recording without submitting**         | Builds a command list, drops it, asserts nothing                                                                                    | Validation layers fire at submit time; nothing is ever checked                                                                                 |
| **Mocked-target test**                   | A wasm feature tested by a native `#[test]` against `#[cfg(not(target_arch = "wasm32"))]` mock arms                                 | The real API (OPFS, `navigator.gpu`, the Worker) is never touched. Cross-check with rule 21                                                    |
| **Zero-test binary**                     | A suite that compiles and runs **0** tests, reported as passing                                                                     | CI shows green. Assert a non-zero executed-test count                                                                                          |
| **Tautology**                            | Asserting on a value the test itself just wrote, or on a hardcoded constant that the code also hardcodes                            | Both sides move together; the assertion has no independent content                                                                             |
| **Fixed-value metric assertion**         | `assert_eq!(report.hit_rate, 0.85)`                                                                                                 | Locks in the fabricated constant. Assert the number **moves** with the workload instead                                                        |
| **Phantom symbol**                       | A report claims a new type/function (`SamplingWorkspace`) that `grep -rn` cannot find anywhere                                      | Nothing was built, but the prose describes behaviour convincingly enough to pass review. **One grep disproves it** — make it mandatory         |
| **Fabricated identity constant**         | A digest/URL/id that is a well-known constant: SHA-256 of `""` (`e3b0c442…`), of `"a"` (`ca978112…`), of `"Hello"` (`185f8db3…`)    | A verifier _accepts_ it, so the happy path is green while the artefact is meaningless. Any value that cannot yet be real must be `None`        |
| **Mock-default telemetry**               | A report struct built with `default()` that renders as `"Mock Compute Device"`, or a field hardcoded `cached_tokens: Some(0)`       | The endpoint returns 200 with a well-formed body; only the content is fiction                                                                  |
| **Stale-finding reuse (auditors)**       | An auditor re-reports a historical defect as current without re-checking the tree                                                   | Wastes a remediation cycle and, worse, discredits the real findings beside it. Auditors must paste their own grep — see `LOOP.md` §5.7         |

**Coverage obligations.** Every behavioural trap in `DESIGN.md` §2.9 has a test named after it. Every bug
fixed gets a regression test that fails on the pre-fix code. Every upstream parity fix ported under §11.1
gets a test, or an explicit written `NOT_APPLICABLE` justification naming the structural reason the bug
cannot occur here — never silence.

**GPU gating** — skip, don't fail:

```rust
#[test]
fn rmsnorm_matches_cpu_reference() {
    let Some(ctx) = flm_testkit::gpu::try_context() else { return };
    // …
}
```

`FLM_REQUIRE_GPU=1` turns skips into failures; it is set on macOS CI so a GPU-less runner cannot pass
vacuously. **The skip is permitted for exactly one condition — no device present.** Widening it to swallow
any other error (a registry build, a shader compile, a pipeline creation) converts a hard failure into a
silent pass and is banned by rule 20; those must propagate as failures even when a GPU is absent from the
runner. Linux CI cross-checks numerics on Lavapipe, an independent implementation.

| Env var                  | Purpose                                                                                 |
| ------------------------ | --------------------------------------------------------------------------------------- |
| `FLM_MODEL_DIR`          | Checkpoint location for `#[ignore]` tests                                               |
| `FLM_TEST_REAL_WEIGHTS`  | `1` opts into the real 4.63 GB checkpoint; default is synthetic                         |
| `FLM_REQUIRE_GPU`        | Fail instead of skip when no device is present                                          |
| `FLM_E2E_REQUIRE_MODELS` | `1` runs every local checkpoint in the `test_e2e_*` suites and fails when none is found |
| `FLM_E2E_MODELS_DIR`     | Checkpoint root for the `test_e2e_*` suites (default `models/`)                         |
| `FLM_E2E_MODELS`         | Comma-separated checkpoint names the `test_e2e_*` suites run                            |
| `FLM_GOLDEN_DIR`         | Golden-vector fixtures (default `tests/fixtures`)                                       |
| `FLM_VALIDATION`         | Enable Vulkan validation layers                                                         |
| `FLM_DEVICE_INDEX`       | Select a specific GPU                                                                   |
| `VK_ICD_FILENAMES`       | Standard Vulkan loader override (Lavapipe)                                              |

**Conventions.** Test names state the property (`rmsnorm_matches_cpu_reference`, not `test_rmsnorm`). Every
behavioural trap in `DESIGN.md` §2.9 has a test named after it (`t4_bundle_order_is_up_first`). All
randomness is seeded and the seed is printed on failure. Large fixtures are script-generated and gitignored;
only small golden vectors are committed. Use `cargo nextest` (`.config/nextest.toml`) for the per-process
isolation GPU tests need.

---

## 11. Workflow

```sh
just              # == just lint
just lint         # every gate listed below (mirrors the CI fast-fail job)
just fmt          # cargo fmt --all
just check        # cargo check --workspace
just test         # cargo test --workspace
just nextest      # cargo nextest run --workspace  (preferred for GPU tests)
just test-gpu     # FLM_REQUIRE_GPU=1 cargo test --workspace
just bench        # cargo run -p flm-cli -- bench
just verify       # cargo run -p flm-cli -- verify
just deny         # cargo deny check (licences, advisories, banned deps)
```

Individual gates — `just fmt-check` ([`python3 scripts/cargo_fmt.py`](./scripts/cargo_fmt.py)), `just clippy`, `just doc`, and the script gates:
`shellcheck` (runs shellcheck on `.githooks/*` and any repository `.sh` files outside `app/`),
`check-layering` ([`python3 scripts/check_layering.py`](./scripts/check_layering.py)),
`check-wasm` (`cargo check --target wasm32-unknown-unknown ...`),
`check-no-allows` ([`python3 scripts/check_no_allows.py`](./scripts/check_no_allows.py)),
`check-no-manual-tool-schemas` ([`python3 scripts/check_no_manual_tool_schemas.py`](./scripts/check_no_manual_tool_schemas.py)),
`check-wgsl` ([`cargo run -p wgsl-tmpl --example lint_shaders`](./crates/wgsl-tmpl/examples/lint_shaders.rs)),
`check-wgsl-conformance` ([`python3 scripts/check_wgsl_conformance.py`](./scripts/check_wgsl_conformance.py)),
`check-no-inline-prompts` ([`python3 scripts/check_no_inline_prompts.py`](./scripts/check_no_inline_prompts.py)),
`check-no-inline-wgsl` ([`python3 scripts/check_no_inline_wgsl.py`](./scripts/check_no_inline_wgsl.py)),
`check-shader-duplication` ([`python3 scripts/check_shader_duplication.py`](./scripts/check_shader_duplication.py)),
`check-descriptors` ([`python3 scripts/check_descriptor_count.py`](./scripts/check_descriptor_count.py)),
`check-workgroup-size` ([`python3 scripts/check_workgroup_size.py`](./scripts/check_workgroup_size.py)),
`check-workgroup-limits` ([`python3 scripts/check_workgroup_limits.py`](./scripts/check_workgroup_limits.py)),
`check-file-lengths` ([`python3 scripts/check_file_lengths.py`](./scripts/check_file_lengths.py)),
`check-citations` ([`python3 scripts/check_citations.py`](./scripts/check_citations.py)),
`check-fabrication` ([`python3 scripts/check_fabrication.py`](./scripts/check_fabrication.py)),
`check-gguf-type-coverage` ([`python3 scripts/check_gguf_type_coverage.py`](./scripts/check_gguf_type_coverage.py)),
`check-goldens` ([`python3 scripts/check_goldens.py`](./scripts/check_goldens.py)),
`check-verification-levels` ([`python3 scripts/check_verification_levels.py`](./scripts/check_verification_levels.py)),
`check-naming` ([`python3 scripts/check_naming.py`](./scripts/check_naming.py) — excludes golden/parity test fixtures like `crates/**/tests/**/*.json` because they represent measured legacy output),
`check-docs` ([`python3 scripts/check_docs.py`](./scripts/check_docs.py)),
`check-no-abs-paths` ([`python3 scripts/check_no_abs_paths.py`](./scripts/check_no_abs_paths.py)),
`check-ui-coverage` ([`python3 scripts/check_ui_coverage.py`](./scripts/check_ui_coverage.py)),
`check-no-source-includes` ([`python3 scripts/check_no_source_includes.py`](./scripts/check_no_source_includes.py)),
`check-op-matrix-coverage` ([`python3 scripts/check_op_matrix_coverage.py`](./scripts/check_op_matrix_coverage.py)),
`check-entrypoint-wiring` ([`python3 scripts/check_entrypoint_wiring.py`](./scripts/check_entrypoint_wiring.py)),
`check-dependencies` ([`python3 scripts/check_dependencies.py`](./scripts/check_dependencies.py) — no crate enters a
`Cargo.toml` before the supply-chain scan),
`check-hygiene` ([`lint_hygiene.py`](./scripts/lint_hygiene.py)),
`check-frb` ([`python3 scripts/check_frb_generated.py`](./scripts/check_frb_generated.py)),
`check-generated` ([`python3 scripts/check_generated.py`](./scripts/check_generated.py)),
`lint-kotlin` ([`python3 scripts/check_kotlin.py`](./scripts/check_kotlin.py)),
`lint-toml`, `lint-json`, `lint-md`, and
`check-design-coverage` ([`python3 scripts/check_design_coverage.py`](./scripts/check_design_coverage.py)). Browser and WebAssembly tests run via [`python3 scripts/test_web.py`](./scripts/test_web.py), full-surface acceptance runs via `just acceptance` ([`python3 scripts/run_acceptance_matrix.py`](./scripts/run_acceptance_matrix.py)), and CPU profiling via [`python3 scripts/profile_cpu.py`](./scripts/profile_cpu.py).

Other utility scripts include [`_repo_files.py`](./scripts/_repo_files.py), [`bench_vs_llama.py`](./scripts/bench_vs_llama.py), [`build_native_ffi.py`](./scripts/build_native_ffi.py), [`build_web_worker.py`](./scripts/build_web_worker.py), [`check_op_matrix_coverage.py`](./scripts/check_op_matrix_coverage.py), [`check_verification_levels.py`](./scripts/check_verification_levels.py), [`dump_tokenizer_golden.py`](./scripts/dump_tokenizer_golden.py), [`dump_trace.py`](./scripts/dump_trace.py), [`fetch_models.py`](./scripts/fetch_models.py), [`gen_known_hub_aliases.py`](./scripts/gen_known_hub_aliases.py), [`gen_slash_commands.py`](./scripts/gen_slash_commands.py), [`gen_tiny_hf_fixture.py`](./scripts/gen_tiny_hf_fixture.py), [`gen_worker_protocol.py`](./scripts/gen_worker_protocol.py), [`gen_worker_protocol_markdown.py`](./scripts/gen_worker_protocol_markdown.py), [`pack_web.py`](./scripts/pack_web.py), [`ranged_test_server.py`](./scripts/ranged_test_server.py), [`release_crates.py`](./scripts/release_crates.py), [`run_acceptance_matrix.py`](./scripts/run_acceptance_matrix.py), [`strip_vision_weights.py`](./scripts/strip_vision_weights.py), [`test_api_conformance_sdk.py`](./scripts/test_api_conformance_sdk.py), [`test_lint_hygiene.py`](./scripts/test_lint_hygiene.py), [`upload_hf.py`](./scripts/upload_hf.py), and [`validate_android_harness.py`](./scripts/validate_android_harness.py).

Local git pre-commit hook is provided at [`python3 scripts/pre-commit.py`](./scripts/pre-commit.py)
(runs formatting, clippy on changed crates, layering, and shader validation).

Toolchain is pinned to Rust **1.100.0**, edition **2024** ([`rust-toolchain.toml`](./rust-toolchain.toml)); do
not bump it as a side effect. Formatting is `rustfmt.toml` — several options are nightly-gated and warn on
stable, which is expected. No `#[rustfmt::skip]` without a comment.

CI mirrors this: fast-fail lint, GPU-free unit tests, Lavapipe parity, macOS full suite with
`FLM_REQUIRE_GPU=1`, manual real-checkpoint + perf job, `cargo audit`, and the Python/MLX golden-vector job.

### 11.1 Upstream Parity Review Routine

To ensure algorithmic and architectural divergence is systematically caught, parity review against the upstream Python reference repository is a periodic routine:

1. Fetch and review upstream commits since the last audited head:

   ```sh
   git fetch python main && git log --no-merges ba4597b..python/main
   ```

1. **Last reviewed upstream HEAD**: `ba4597b` (audited for L23 parity track).
1. Evaluate every upstream fix against ferrisLM's architecture: identify potential failure modes (bounds checking, NaN-propagation, clamping, prerouter synchronization) and ensure Rust invariants enforce resilience.

---

## 12. Definition of done

- [ ] `just lint` passes — zero warnings, **zero new `allow`s of any kind**; any `#[expect]` is item-scoped,
      has a `reason`, and is argued in the PR.
- [ ] `just nextest` passes safely without excessive memory: double-checked test footprints before execution,
      no high-RAM tests run (or if strictly necessary, run serially while clearly and actively monitoring RAM),
      and peak RSS stayed under budget (< 1 GB).
- [ ] New GPU kernel has a CPU reference, a parity test, and golden vectors where available.
- [ ] New shader is a templated file in a `shaders/` dir, ≤ 8 bindings, passing both WGSL scripts; no WGSL
      string in any `.rs` file you touched.
- [ ] No new magic numbers, inline string literals or absolute paths; every name is a `const &str` in its
      domain's module.
- [ ] Public items documented; crate-level layering doc still accurate.
- [ ] Any new `unsafe` has a `SAFETY:` comment and a PR justification.
- [ ] Performance claims backed by a measurement; regressions against `benches/baseline.json` explained.
- [ ] Relevant design docs ([`DESIGN.md`](./DESIGN.md), [`docs/design/`](./docs/design), [`docs/`](./docs)) and [`TODO.md`](./TODO.md) kept in mind and updated with new findings, behaviour changes, or scope adjustments.
- [ ] **Fully wired** into the real execution graph — no stubs, mocks or discarded arguments. built, unit-tested, and reachable from a shipped entry point (ChatApp, CLI, FFI, or Server)
- [ ] **A test exists in this PR** that exercises the production entry point on the target the feature
      ships to, and it was **observed failing** against the unfixed code (rules 20, 21). State both runs.
- [ ] **No new enum variant, config field or public fn is left unconstructed, unread or uncalled** by
      production code — grep for a real caller, not for `todo!()` (rule 13).
- [ ] **Every reported metric is read from a counter the run incremented.** No placeholder, no estimate,
      no derived fraction presented as measured (rule 14).
- [ ] **The completion note names the command and its output** — test names and counts, the measured
      figure, the file and line. "Audited & verified" alone does not close an item (rule 19).
- [ ] Anything you could not verify is written down as _unverified_ in the item, not omitted.

---

## 13. Anti-patterns — instant rejection

- `#[allow(...)]` at any scope, `#![cfg_attr(test, allow(...))]` instead of a `clippy.toml` key, or
  `#[expect]` without a `reason` / at crate or module scope.
- `.unwrap()` in a library crate "because it can't fail".
- WGSL inside a `.rs` file, or shader source built with `format!`/`concat!` instead of `{{…}}`.
- Copy-pasting a kernel to make a variant instead of adding a template parameter.
- A magic number in a shader that also exists as a Rust constant.
- A bare string literal naming a tensor, env var, file or kernel; an absolute path anywhere, docs included.
- **`include!("some/source.rs")` to split hand-written code across files** instead of `mod` — the only
  permitted `include!` target is build-script output under `OUT_DIR` (§4).
- **Prompt text inside a `.rs` file** — a system prompt, persona, tool description or task instruction as a
  string literal instead of a `prompts/**/*.tmpl.md` template (§4, DESIGN §13.9).
- Loading the real checkpoint in a default test run, or a "tiny" model that allocates 8B-sized tensors.
- Running high-RAM tests (except when strictly necessary, executed serially in isolation, and while clearly and actively monitoring RAM); running memory-heavy tests in parallel; or launching test runs without double-checking memory footprints beforehand.
- Adding a host↔GPU sync beyond the budgeted two (§8.1), or reading back anything larger than `topk_indices`
  inside the decode loop.
- A third execution path in the layer forward.
- An "optimisation" with no before/after number.
- **Stubs and unwired code:** stubbed functions, mocked components, or operations never dispatched.
- **Dishonesty:** marking a task `[x]` or "audited & verified" when it is a stub, records no real dispatches
  or is unwired; fabricating or projecting benchmark tables, throughput or memory figures; hiding that
  weights live in host RAM or that decode runs on the scalar CPU path; passing off synthetic
  microbenchmarks as end-to-end token generation.
- **A placeholder metric**: any literal assigned to a telemetry field — `bytes_per_s: 50.0 * 1024.0 * 1024.0`,
  `eta_secs: Some(0)`, `prerouter_hit_rate: 0.85`, `eval_ms = total_ms * 0.25`. Measure it or omit the field.
- **A test that has never been seen to fail**, or any of the §10.1 pathologies: skip-guards that swallow
  real errors, all-zero fixtures, tests re-implementing the code under test, recording a command list
  without submitting it, a suite that executes zero tests, or a wasm/GPU feature "verified" only against a
  native mock arm.
- **Declared-but-unreachable surface**: an enum variant, config field or error type that production code
  never constructs, and a config field (`ArchQuirks.hidden_clip`) that production code never reads.
- **A silent fallback where the input was missing** — resolving to scratch, to a default, or to `None`
  instead of returning a typed error naming what was absent.
- **A completion claim with no command in it.** "All tests pass" without the invocation and the counts.
- **Landing a behaviour with the test deferred to a follow-up.** Same PR, or it is not done.
- **Leaving a known-false `[x]` in place** because fixing the bookkeeping is someone else's job.
