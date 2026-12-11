# ferrisLM Autonomous Implementation & Optimization Loop Directive (`LOOP.md`)

## Directive

```text
/goal implement TODO.md fully. Keep DESIGN.md and AGENTS.md in mind at all times. DO NOT do the work yourself! Spawn subagents, you are just the overseer.

Do as follows:
0) On startup or resume, run the `[/]` Liveness & Stall Safeguard: inspect all items currently marked `[/]` in `TODO.md` against `manage_subagents list` and active subagent transcript timestamps. If an owning subagent is actively running (< 5 min since last step), leave its `[/]` item untouched. If the subagent is dead, errored, throttled, or stalled, inspect disk state: if its code is complete on disk, route directly to an adversarial auditor (`todo_verifier`); otherwise kill the dead subagent husk (`manage_subagents kill`), revert or re-claim the `[/]` item, and assign it to a fresh worker (`todo_worker`).
1) Spawn subagents or resume existing ones in strict batches (2–3 max), and assign `[ ]` TODO entries to them. Immediately upon claiming or starting an item, the worker (or supervisor) MUST mark the item `[/]` in `TODO.md` (with worker role/ID and exclusive file ownership) so no two subagents or concurrent sessions ever fight over the same item or file. Workers must write clean, DRY, strongly typed, and fully optimized code (everything on the GPU where possible using `gpu-compute`, anything else SIMD or optimized where possible).
2) After the subagents consider themselves done, spawn adversarial subagents (`todo_verifier`) that rigorously audit the code. The adversarial audit MUST enforce brutal honesty: reject any fabricated data, unmeasured claims, stubbed/hardcoded functions, duplications, missing types, ignored returns, and suboptimal formatting or allocations. Only adversarial subagents can mark `[x]` done. If any check fails, revert to `[ ]` and document concrete blockers.
3) After a phase or wave of `[x]` items is completed, spawn a Re-Verification & Condensation auditor (`todo_condenser` / `todo_verifier`) that double-checks every `[x]` item yet again (verifying symbol existence via `grep -rn`, production call-site wiring, and passing tests). If any `[x]` item lacks tests, fails a gate, or regressed, immediately de-`[x]` it back to `[ ]` with concrete blockers! Once verified 100% green and tested, condense the completed `[x]` items in `TODO.md` into a concise, high-signal summary block citing the verified modules, symbols, and test targets.
4) When all tracked items reach `[x]` (or at major milestone boundaries), spawn critical-review subagents (`todo_explorer` / `todo_verifier`) to inspect the codebase against `DESIGN.md` and spot: (a) missing pieces or untracked design gaps, (b) stale/dead/orphaned code, (c) unimplemented or unwired functions, (d) missing realistic tests, or (e) `[x]` todos that were not actually done properly. Uncheck any faulty `[x]` back to `[ ]`, append newly discovered actionable `[ ]` items to `TODO.md` (strictly within the project's existing scope), and continue the loop (Steps 0 – 4) until the critical sweep finds zero remaining issues!

Finally, test everything.

CRITICAL RESOURCE DIRECTIVES:
- HOST LOAD: Always check system load (`uptime`, `cat /proc/loadavg`, `nproc`) before running builds, tests, or spawning subagents. Other agents and heavy background compilation or analysis workloads may run concurrently on shared development hosts. If load is elevated (> 16 on 64 cores), throttle compiler/test concurrency (`cargo build -j 4`, `cargo test -j 2 -- --test-threads=2` or serial `--test-threads=1`) or pause briefly for load spikes to subside.
- MEMORY: Never write or run tests that use excessive RAM (>1 GB peak RSS is NEVER allowed for standard test suites!). Before running any tests, all subagents must clarify memory footprints in code. Heavy tests must run serially (--test-threads=1) only when actively monitoring host RAM.
- DISK SPACE: Monitor available host disk space (df -h .) and target/ directory size. Run `cargo clean` periodically between milestone steps and after heavy build/test cycles whenever target/ swells or host free space drops below ~25 GB.
- SUBAGENT BATCHING: Strictly batch subagent spawns to 2–3 at a time. Spawning unbatched armies of subagents exhausts ephemeral ports and crashes the VM.
```

---

## Protocol & Rules

### 1. Role Division

- **Supervisor (Overseer)**: Coordinates workstreams, runs the `[/]` Liveness & Stall Safeguard on resume, assigns exclusive file ownership, enforces repository rules, monitors host resources (RAM and disk space), runs `cargo clean` between milestones, and schedules adversarial verification and `TODO.md` condensation. Never implements code directly.
- **Worker Subagents (`todo_worker`)**: Claim assigned `[ ]` items from `TODO.md` by marking them `[/]` immediately (`- [/] **Item** <!-- claimed: <role> -->`) so no other worker fights over them. Keep modules small (target <= 300 lines, strictly <= 1200 lines), strictly zero `#[allow(...)]`, zero inline string literals, zero unhandled errors/panics, and real GPU/SIMD execution paths (no stubs or mocks).
- **Adversarial Auditors (`todo_verifier`)**: Audits worker implementations with brutal honesty (Golden Rule 14). Operates from the premise that the worker took shortcuts until proven otherwise. Inspects actual function bodies, ensures no discarded parameters, tests GPU execution paths, enforces layering and lint gates (`just lint`). Systematically audits and rejects:
  - **Fabricated data & unmeasured claims**: any numbers or benchmark stats not generated by real hardware execution.
  - **Stubs, mocks, and hardcoded returns**: fake test passes, empty functions, or mocked execution paths.
  - **Duplication (DRY violations)**: copy-pasted logic, algorithms, math, or fixtures.
  - **Missing types**: loose primitives (`u32`, `usize`) or bare booleans instead of domain newtypes and enums.
  - **Discarded returns & swallowed errors**: `let _ = ...`, `.map(|_| ())`, `.ok()`, or silent fallbacks in production OR tests.
  - **Suboptimal code**: formatting macros (`write!`) on static strings instead of `f.write_str`, and hot-loop heap allocations.
    Only the adversarial auditor can promote an item to `[x]`, or revert it to `[ ]` with concrete remediation notes.
- **Re-Verification & Condensation Auditors (`todo_condenser`)**: Re-audits `[x]` items after waves complete to ensure no concurrent edit or refactor broke or disconnected them and that every `[x]` item has a passing test. If any check fails, de-`[x]`s the item back to `[ ]`. Once confirmed 100% green, condenses verbose `[x]` sub-bullets into compact, single-line verified records (`- [x] **Feature (`path/to/mod.rs`)**: Verified symbols `A`, `B`via`test_name` (exit 0)`).

---

### 1.1 `[/]` Claiming, Resume Safeguard & `[x]` Condensation Protocol

1. **Atomic `[/]` Claiming (No Subagent Contention)**:
   - Before any `todo_worker` edits source files, its assigned `[ ]` entries in `TODO.md` MUST be transitioned to `[/]` with an ownership marker (`<!-- claimed: worker-id, files: src/foo.rs -->`).
   - Two active subagents in the same wave must NEVER share ownership of the same source file.
2. **Resume & Stall Safeguard (`[/]` Health Check)**:
   - Whenever the Supervisor starts or resumes a turn, it MUST inspect every `[/]` entry in `TODO.md`:
     1. Run `manage_subagents` (`Action: "list"`) to check active subagent states (`running`, `idle`, `errored`, `canceling`).
     2. Check the last step timestamp in `<transcript_uri>` for any subagent holding a `[/]` lock.
     3. **Active (`running`, mtime < 5 min)**: Keep `[/]` locked and wait for notification.
     4. **Stalled / Errored / Dead (429 throttle, prefill queue preemption, or server restart)**:
        - Immediately run `manage_subagents` (`Action: "kill"`) on the dead/errored subagent ID to free model quota slots.
        - Inspect the owned files on disk (`wc -l`, `git/hg status --porcelain`): if the worker finished writing the implementation before dying, hand the `[/]` item directly to `todo_verifier`. If the implementation is incomplete, re-issue the full brief to a replacement `todo_worker` (or revert `[/]` to `[ ]`).
3. **Double-Check & Condense Done `[x]` Items (Or De-`[x]` on Failure)**:
   - A `[x]` checkbox in a shared tree is never trusted blindly. Before condensing a completed section of `TODO.md`:
     1. Re-run `grep -rn` on every claimed symbol and its production call site.
     2. Re-run the test target covering each `[x]` item.
     3. **De-`[x]` Rule**: If any symbol is missing, disconnected from production, contains `#[allow(...)]`/`.ok()`, or lacks a passing test, **immediately demote `[x]` -> `[ ]`** and append a `REGRESSION BLOCKER:` note.
     4. **Condensation Rule**: If all checks pass, collapse verbose multi-line sub-checklists and intermediate audit prose into a single crisp `[x]` line per deliverable (`- [x] **<Feature>** (\`<file>\`): Verified \`<symbols>\` & \`<test_target>\` (0 warnings, RSS < 1 GB)`).

---

### 2. Mandatory Rules (from `AGENTS.md`)

1. **Zero `#[allow(...)]`**: At any scope. Item-scoped `#[expect(..., reason = "...")]` only when mechanically unavoidable.
2. **Zero inline strings or magic numbers**: Single source of truth. All identifiers, tolerances, and dimensions are named constants or config fields.
3. **Zero unwraps/panics in library code & NEVER ignore returns**: Strongly typed `thiserror` context. Never use `let _ = ...`, `.map(|_| ())`, or `.ok()` to discard return values or errors. In tests, assert on return values (e.g. `assert!(set.insert(p))` — never `let _ = set.insert(p)`).
4. **Strong typing & domain models**: Newtypes for identifiers (`LayerIdx`, `ExpertId`, `SlotId`, `CfgIdx`, `TokenId`), enums over booleans, domain structs (`QuantizedMatrix`, `StackedQuantizedWeights`) over loose parameter tuples. `#[must_use]` on all non-mutating methods.
5. **Zero duplication (DRY)**: Reusable algorithms, math, and constants live in shared modules or helpers — never duplicated across modules or tests.
6. **Zero needless allocations & zero-overhead formatting**: No heap allocations in hot inference/decode loops. Use borrows (`&[T]`) and scratch workspaces. In `Display` and string routines, never invoke `write!(f, "{CONST}")` or `write!(f, "{}", s)` for static strings; use `f.write_str(...)` and `.as_str()`.
7. **Host load, RAM & Disk limits**: Always inspect system load (`uptime`, load average) before starting expensive tasks. Other agents and services run concurrently on this machine; if load > 16, throttle to `-j 4` / `--test-threads=2`. < 1 GB peak RSS for tests. No parallel high-RAM tests. Batch subagents (strictly max 2–3 concurrent). Actively monitor disk space (`df -h .`) and run `cargo clean` periodically.
8. **GPU-free crates stay GPU-free**: Layering checks enforced.
9. **No files over 1200 lines**: Split into cohesive modules (target <= 300 lines).
10. **`just fmt` and `just lint` must pass**: 0 warnings.
11. **Be brutally honest — ZERO FABRICATED DATA**: Never mark completed unless end-to-end verified on real execution graphs. Strictly zero fabricated, hallucinated, or projected metrics (tok/s, latency, RSS, FLOPs), zero fake golden data or dummy hardcoded test passes, and zero simulated GPU runs passed off as real compute.

---

### 3. Adversarial Audit Gate (Mandatory Checklist Before Promoting to `[x]`)

Before any TODO item is marked `[x]`, the adversarial auditor MUST review the diff and verify every gate:

1. **Gate 1: Brutal Honesty & Zero Fabricated Data**
   - **Are any metrics or benchmark claims unverified?** Reject any projected, estimated, or invented throughput, latency, FLOPs, or RSS figures. All numbers must be accompanied by the exact command that measured them and the raw terminal output.
   - **Are test fixtures or assertions asserting on hardcoded fake data?** Reject tests that mock outputs or assert on pre-cooked literals (`measured.decode_tok_per_sec = 28.60`) instead of running the actual pipeline.
   - **Are capability claims completely accurate?** Reject claims of "GPU decode" when kernels are not dispatched, or claims of "SIMD" when operations are scalar.
2. **Gate 2: No Stubs, Mocks, or Disconnected Code**
   - **Is any function a stub or mock?** Reject `todo!()`, `unimplemented!()`, dummy return values, or functions with unused/discarded parameters (`_param`).
   - **Is the code wired into the real execution graph?** Verify that call sites actually reach the new implementation in prefill/decode loops. For GPU kernels, verify that command buffers record dispatches and submit to the Vulkan queue.
   - **Does every GPU kernel ship a scalar CPU reference and bit-exact parity test in the same module?**
3. **Gate 3: Duplication & DRY Audit**
   - **Is there duplicate logic or math?** Verify that math formulas, algorithms, constants, and test fixtures are not copy-pasted across modules. Extract shared logic into common helpers.
4. **Gate 4: Typing & Domain Modeling Audit**
   - **Are identifiers strongly typed?** Reject bare primitives (`u32`, `usize`, `u64`) where newtypes (`LayerIdx`, `ExpertId`, `SlotId`, `CfgIdx`, `TokenId`) belong.
   - **Are booleans replaced by enums?** Reject boolean parameters in function signatures when representing architectural variants or phases (e.g. `Phase::{Prefill, Decode}`, `AttentionKind::{Mla, Kda}`).
   - **Are parameter lists cohesive?** Reject 6+ loose arguments; enforce dedicated parameter structs (`QuantizedMatrix`, `StackedQuantizedWeights`).
   - **Are query methods annotated?** Enforce `#[must_use]` on constructors, getters, and pure transforms.
5. **Gate 5: Return Value & Error Audit**
   - **Are there any discarded return values?** Reject any `let _ = ...`, `let _val = ...`, `.map(|_| ())`, `.ok()`, or silent `Err(_)` handlers.
   - **Are test return values properly validated?** Reject `let _ = set.insert(...)` or unasserted channel sends in tests; enforce explicit assertions (`assert!(set.insert(...))`).
6. **Gate 6: Optimization & Zero-Overhead Formatting Audit**
   - **Is string formatting optimal?** Reject `write!(f, "{CONST}")` or `write!(f, "{}", static_str)` in `Display` and string serialization. Enforce `f.write_str(CONST)` and `.as_str()`.
   - **Is the hot path zero-allocation?** Reject `.to_vec()`, `.clone()`, or `Vec::new()` inside token decode, attention, or kernel loops. Enforce preallocated scratch buffers or bounded stack arrays.
7. **Gate 7: Resource, Toolchain & Lint Gates**
   - **Does `just lint` pass with 0 warnings?**
   - **Do all tests pass within the < 1 GB peak RSS budget?**
   - **Are host disk space and `target/` within safe boundaries?**
   - **Was the scalar CPU path measured at real scale?** Reject it. Per `AGENTS.md` §3 the CPU reference is for single-op parity, `flm verify` and tiny synthetic models only — **never** multi-token rollouts or the 8B checkpoint.

### 4. Promotion, Reversion & Condensation Protocol

- **Promoting to `[x]`**: Permitted ONLY by an Adversarial Auditor subagent (`todo_verifier`). The promotion comment in `TODO.md` MUST cite the exact commit/diff, the test commands executed, and explicitly confirm that all 7 audit gates passed without stubs or fabricated data.
- **Reverting to `[ ]` (De-`[x]`)**: If ANY gate fails during initial audit OR during the post-wave condensation re-audit, the auditor MUST immediately unmark the item (`[ ]`), append an explicit audit failure note detailing the exact file names, line numbers, and anti-patterns encountered, and assign remediation to the next worker.

---

## 5. The Evidence Protocol (added 2026-09-16 after a clean audit shipped fabrications)

> [!CAUTION]
> Sections 1–4 are written as questions an auditor answers. That is how every defect below shipped
> **with a passing adversarial audit**: the auditor read the gate, believed the worker, and wrote
> "audited & verified". A gate phrased as a question tests the auditor's diligence. A gate phrased as
> **a command whose output must be pasted** tests the code. From here on, all gates are the latter.

### 5.1 Inadmissible without evidence

A claim is **inadmissible** — treated as false, item stays `[ ]` — unless the report contains the
literal command line and its raw output. This applies to _every_ assertion of the form "I added X",
"X is faster", "X is covered", "X passes".

| Claim shape                      | Mandatory evidence                                                                  |
| -------------------------------- | ----------------------------------------------------------------------------------- |
| "I added type/function `X`"      | `grep -rn "X" crates/ --include=*.rs` showing the definition **and** its call sites |
| "X is wired into the real path"  | grep showing a production (non-test) caller, with the file:line                     |
| "X is faster / uses less memory" | before **and** after numbers, same host, same command, both pasted                  |
| "the test covers X"              | the test observed **failing** first (§5.3), then passing                            |
| "all checks pass"                | each command and its exit code, individually                                        |
| "this digest/URL/metric is real" | its provenance — where the value came from                                          |

### 5.2 Gate P — Phantom Symbol (one command, catches the worst class)

**Every symbol a worker claims to have created must be proven to exist.**

```bash
grep -rn "<ClaimedSymbol>" crates/ --include=*.rs
```

Empty output ⇒ the claim is fabricated ⇒ revert to `[ ]` immediately and record it.

### 5.3 Gate R — Red Before Green (a test never seen failing is not evidence)

For any new or modified test, the worker MUST:

1. Break the production code the test claims to protect (revert the fix, perturb a constant, return a
   wrong value).
2. Run the test and **paste the failure**.
3. Restore the code, re-run, and paste the pass.

No red output ⇒ the test is inadmissible as evidence.

### 5.4 Gate F — Fabricated Constants (mechanical)

Reject any value that is a **known constant masquerading as a measurement or identity**:

- Digests of well-known inputs. SHA-256 of `""` is `e3b0c442…`, of `"a"` is `ca978112…`, of `"Hello"`
  is `185f8db3…`. Any of these appearing as a model/shard digest is fabrication, full stop.
- Placeholder hosts and paths: `example.com`, `TODO`, `PLACEHOLDER`, `CHANGEME`, unresolved template
  markers.
- Suspiciously exact literals assigned to fields of `*Report` / `*Metrics` / `*Telemetry` structs.
- **Cross-check every field of every report struct** against whether it is computed or assigned.

A metric that cannot yet be measured must be `Option::None` or a typed `Unavailable { reason }` —
**never** a plausible-looking number.

### 5.5 Gate H — Hardware Honesty

This host is a **CPU-only Linux x86_64 VM** with Mesa Lavapipe software Vulkan. There is **no physical
GPU** and **no Apple Silicon**. Therefore:

- Any concrete figure attributed to a discrete GPU or Apple Silicon/MLX is fabricated **by
  construction**, regardless of how it was produced.
- Such cells are written `[Pending Physical GPU Target]` or `N/A (requires Apple Silicon)`.
- Lavapipe numbers are real measurements **of Lavapipe** and must be labelled as such — never
  presented as GPU performance.

### 5.6 Gate S — Surface Validity (the test must run on the real target)

Evidence must come from the surface the feature ships on.

| Feature surface | Valid evidence                                               | **Not** valid                                                      |
| --------------- | ------------------------------------------------------------ | ------------------------------------------------------------------ |
| wasm / browser  | `#[wasm_bindgen_test]` via `just test-web` (headless Chrome) | a native `#[test]` against a `cfg(not(target_arch="wasm32"))` mock |
| GPU kernel      | a dispatch actually recorded and submitted                   | a CPU reference implementation of the same math                    |
| Flutter UI      | widget/golden/integration test in `app/`                     | a Rust test of the FFI boundary                                    |
| Android         | on-device or emulator run                                    | a desktop-host test                                                |
| Security        | an exploit test showing the attack **failing**               | a unit test of the helper the fix touched                          |

### 5.7 Gate A — Auditor Independence (auditors fabricate too)

Auditors are subject to the same evidence rules as workers.

- An auditor given a list of _historical_ findings MUST re-verify each against the current tree and
  paste its own grep. Reporting a stale finding as current is itself an audit failure.
- An auditor's verdict must cite file:line it actually opened.

### 5.8 Gate W — Prose Register (a reliable fabrication tell)

Reports padded with **"flawlessly", "perfectly", "cleanly", "seamlessly", "natively", "explicitly"**
have consistently accompanied unverified claims in this repository. Reports state commands, outputs
and exit codes. If three revision rounds do not fix an agent's register, replace the agent rather than
iterating with it.

### 5.9 `TODO.md` bookkeeping is not truth

`grep -c '\[ \]' TODO.md == 0` means **"nothing is currently tracked as open"**. It does not mean the
design is realised. Before declaring a milestone complete, audit **DESIGN.md against the tree**, not `TODO.md` against itself. Closing the last checkbox is the moment to start looking, not to stop.
