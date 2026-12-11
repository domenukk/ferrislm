# Agentic Loop & Tool Runtime Optimality Architecture (`Track L81`)

## 1. Executive Summary & 15-Dimension Optimality Audit Scorecard

An exhaustive architectural audit of `ferrisLM` (`flm-agent` and `flm-chat`) evaluated the end-to-end agentic runtime across fifteen dimensions:

| #      | Dimension                               | Status Prior to L81                                                                | Remediation in Track L81                                                       |
| :----- | :-------------------------------------- | :--------------------------------------------------------------------------------- | :----------------------------------------------------------------------------- |
| **1**  | **Agentic Loop Optimality**             | Split-brain: headless loop hardened, chat loop raw/unbounded                       | Unified tool dispatch pipeline through `execute_single_hardened`               |
| **2**  | **Tool Implementation & Bounding**      | Tools $>64\text{ KiB}$ crashed with `ToolError::TooLarge`; no injection quarantine | Output truncated to 64 KiB with head/tail markers; prompt injection quarantine |
| **3**  | **Async & Sync Tool Execution**         | `"run_async": true` rejected by JSON schema; 2.5s promotion dead in chat           | `strip_optional_run_async_arg` + `AsyncToolRuntime::execute_or_promote` wired  |
| **4**  | **Multi-Model Tool & Thinking Support** | Gemini `v1beta` `name` corrupted; reasoning stripped mid-turn                      | Function name resolved from `call_id`; active-turn reasoning preserved         |
| **5**  | **Stop Hooks & Goals**                  | `/goal` stop-hook dummy closure; continuation prompt logged and dropped            | Live background count passed; `ContinueNextTurn` queued into `app.queues`      |
| **6**  | **Context & Token Efficiency**          | 2x tool schema duplication in `messages[0]`; bookmarks dropped on compaction       | `ToolCallingStyle::None` for native tool calling; bookmark store wired         |
| **7**  | **System & Tool Prompts**               | Repetitive schema descriptions in system prompt wasting 4k-8k tokens               | Clean system prompt without duplicate JSON schema; ultra-concise specs         |
| **8**  | **Anti-Stall & Watchdogs**              | Remote SSE stream hang blocked turn execution indefinitely                         | `DEFAULT_STREAM_IDLE_TIMEOUT = 360s` per-chunk timeout watchdog                |
| **9**  | **Live Reporting & Telemetry**          | Streamed tool chunks dropped or unhandled in Dart                                  | Structured `ChatEvent::ToolStream` chunks with sequence tracking               |
| **10** | **Introspection & Control**             | Steer/cancel missing from UI; background tasks opaque                              | Live `PendingAsync` task handles and inbox batch notifications                 |
| **11** | **Pause, Stop, Resume**                 | Crash-resume receiver dropped in FFI; cancellation token races                     | Parent/child `CancellationToken` tree with cooperative interrupt               |
| **12** | **Serialization & Spawning**            | Turn trees serializable, but pending tool states lacked snapshots                  | `RadixKvSnapshotId` + durable `ParkedTurn` checkpoints                         |
| **13** | **Configurability**                     | Hardcoded timeouts and limits scattered across modules                             | Centralized constants (`TOOL_RESULT_MAX_BYTES`, timeouts, budgets)             |
| **14** | **Test Coverage**                       | Headless loop tested, interactive chat tool execution untested                     | Dedicated integration test suite `test_agentic_loop_optimality`                |
| **15** | **Blind Spots (Backpressure, Skew)**    | OOM risk during unbounded tool streaming; FFI event type skew                      | Cooperative backpressure and FFI event parity test contract                    |

---

## 2. Architecture & Dual-Loop Unification

Prior to Track L81, `flm-agent` provided an industrial-grade hardened loop (`crates/flm-agent/src/security/hardening/mod.rs`), but `flm-chat` (`crates/flm-chat/src/turn/turn_exec/mod.rs` and `ownership.rs`) bypassed this hardening layer and called `ToolRegistry::dispatch_authorized` directly:

```
[Prior Architecture (Split-Brain)]
AgentLoop (flm-agent) ──> execute_batch_hardened ──> strip_optional_run_async_arg
                                                ──> execute_or_promote (2.5s bg)
                                                ──> format_tool_result_value (64 KiB cap)
                                                ──> quarantine_untrusted_tool_output
ChatApp (flm-chat)   ──> dispatch_tool_with_token ──> dispatch_authorized (RAW DIRECT EXECUTION!)
```

In Track L81, `dispatch_tool_with_token` delegates to `flm_agent::execute_single_hardened` inside the scoped `ToolCtx`:

```
[Unified Architecture (Track L81)]
ChatApp / CLI / FFI
       │
       ▼
dispatch_tool_with_token ──> with_tool_ctx(tool_ctx, ...)
       │
       ▼
execute_single_hardened
       ├── 1. strip_optional_run_async_arg (strips "run_async" before schema check)
       ├── 2. prevalidate_tool_args (validates args against JSON Schema)
       ├── 3. check ExecutionAffinity (Sync vs Backgroundable vs AlwaysBackground)
       │      ├─ If Backgroundable/AlwaysBackground or run_async == true:
       │      │     └── AsyncToolRuntime::execute_or_promote(2.5s timeout)
       │      │           ├─ Completes in < 2.5s  ──> returns Completed { output, ... }
       │      │           └─ Exceeds 2.5s deadline ──> promotes to PendingAsync { task_id, ... }
       │      └─ Else (Pure synchronous tool):
       │            └── execute_tool_with_timeout(DEFAULT_TOOL_TIMEOUT = 120s)
       ├── 4. format_tool_result_value(TOOL_RESULT_MAX_BYTES = 64 KiB)
       │      └── injects "[... N bytes truncated ...]" marker on overflow
       └── 5. quarantine_untrusted_tool_output
              └── wraps output in <untrusted_tool_output> if injection markers or untrusted provenance
```

---

## 3. Detailed Component Invariants

### 3.1 Hardened Tool Dispatch & Per-Step Inbox Draining (`L81.A`)

- **Schema Protection**: Tools declaring `additionalProperties: false` reject unrecognized keys. When the LLM adds `"run_async": true`, `strip_optional_run_async_arg` extracts the boolean flag and removes the key if not explicitly declared in the tool's properties schema.
- **Background Promotion**: If `run_async: true` is passed or the tool is `AlwaysBackground`, it immediately returns a `PendingAsync` task handle. If `Backgroundable`, it runs with a 2.5-second timeout. If execution takes longer than 2.5s, the task continues executing in a spawned background `OwnedTask` and returns `PendingAsync` to unblock the LLM turn.
- **Lossless Output Bounding via `ObservationStore` Spill & `SpillDisposition` (`read_observation`)**:
  - Middle-out truncation at `TOOL_RESULT_MAX_BYTES` (`64 KiB`) is lossy for non-idempotent tools (`shell`, `http_request` POST, consumed streams). Before eliding bytes, `hardening::record_recallable_observation` spills the full payload to `ObservationStore` scoped to the active `conversation_id` (`AgentLoop::with_conversation_id` binding `ObservationStore::with_scope(conv_id)`) and embeds a `SpillRef` in the truncation marker so the model can inspect any byte range via `read_observation` (included in `CapabilitySet::READ_ONLY` for `/plan` mode).
  - `SpillDisposition::{NotConfigured, Spilled, Failed}` enforces **visible degradation** (never `panic!` inside `TruncationPolicy::truncate()` when a bounded LRU store reaches capacity; `Failed` appends an explicit notice to the marker, and tiered fallback markers always sacrifice content before the marker).
  - **Anti-Laundering Provenance Replay**: `ObservationStore` stores `(bytes, Provenance)` together and replays the original `Provenance` (`Network`, `UntrustedMcp`, `Local`) on every `read_observation` call, preventing a `web_fetch -> truncate -> read_observation` sequence from laundering network taint into `Provenance::Local`.
- **Two-Layer Prompt Injection Defense (Idempotent Quarantine + Token-Channel Isolation)**:
  - Layer 1 (`quarantine_tool_output` / `is_quarantined_output`): Verifies both outer `<tool_output_quarantine>` / `<untrusted_tool_output>` XML framing and the complete absence of un-neutralized `DELIMITER_RULES` (`<|im_start|>`, `<|im_end|>`, `<tool_call>`, `<tool_response>`, `<think>`, `[INST]`, `<<SYS>>`) inside the body, ensuring idempotent wrapping without nested double-escaping or pre-framed tag bypass.
  - Layer 2 (Special-Token-Disabled BPE & Durable `TurnTaint` Semilattice): Because `ChatRole::Tool` renders on the user/tool token channel, untrusted tool spans are tokenized with `encode(span, special: false)` so injected special-token literals can never synthesize control token IDs. `TurnTaint` follows a 5-tier monotonic join-semilattice (`Trusted -> DerivedTrusted -> UntrustedLocal -> UntrustedMcp -> UntrustedNetwork`), persists across durable checkpoints (`ParkedTurn` / `SessionState`), and enforces **headless capability reduction** (removing `Permission::{Dangerous, Network, ConfigWrite}` from the effective `ToolRegistry` when `TurnTaint > Trusted`, since `Decision::AskUser` alone would auto-approve under headless `AutoApprover`).
- **Inbox Draining**: At every step in `run_turn_generator`, `app.execution_context.inbox.drain_messages_bounded(MAX_TURN_INBOX_BATCH_BYTES)` extracts completed background tool results, subagent reports, and peer messages, inserting them into `state.tree` before the next model generation step.

### 3.2 Context Economics & Zero-Duplication Tool Calling (`L81.B`)

- **Token Tax Root Cause**: When native tool calling is supported, the tokenizer or remote provider receives the full JSON schema of every tool in `GenerateRequest.tools`. Rendering the tool schemas into `messages[0]` (`Role::System`) duplicated up to 8,000 tokens of schema text per turn.
- **Zero-Duplication Invariant**: When `!tool_specs.is_empty()`, `render_agent_prompt` is invoked with `ToolCallingStyle::None`. The system prompt contains only the behavioral instructions, while tools are passed exclusively through `GenerateRequest.tools`.
- **Bookmark-Aware Compaction**: Compaction calls `planner.plan_and_compact_with_bookmarks(&messages, &tool_specs, tools.bookmark_store())`. When historical tool outputs are elided, a persistent bookmark handle (`[Context Bookmark #bm_123]`) is retained so the model can inspect or rehydrate the artifact if needed.

### 3.3 Multi-Model Wire Compatibility & Intra-Turn Thinking Retention (`L81.C`)

- **Gemini v1beta `functionResponse.name` Requirement**: The Google Gemini native REST protocol requires `functionResponse.name` to match the declared tool name (e.g. `"file_read"`), not the synthetic call ID (e.g. `"call_0"`). `build_gemini_native_body` indexes preceding `ContentPart::ToolCall` parts by `id` and maps each `ToolResult.id` back to its canonical tool name.
- **Intra-Turn Thinking Retention**: Reasoning models (DeepSeek-R1, Qwen 3, Gemini 2.5/3) generate `<think>` tokens prior to emitting tool calls. In a multi-step turn (`User -> Asst(Think_0 + Call_0) -> Tool(Res_0) -> Asst(Step_1)`), stripping thinking on `Asst_0` degrades `Step_1` generation. Reasoning is stripped only for historical turns (`idx < last_user_idx`), preserving active-turn reasoning as `{"thought": true, "text": ...}` in Gemini and `"reasoning_content"` in OpenAI-compatible payloads.

### 3.4 Autonomous Goal Supervision (`L81.D`)

- **Stop-Hook Evaluation**: At turn completion in `finalize_and_save_turn`, `evaluate_session_goal_for_app_turn` checks whether the active session goal is satisfied.
- **Live Background Task Accounting**: The stop-hook evaluates `app.execution_context.runtime.active_count()`, preventing premature goal completion while background tasks are still executing.
- **Automated Continuation**: When `GoalTurnEndAction::ContinueNextTurn { feedback_prompt, .. }` is returned, `QueuedMessageItem::next_turn(feedback_prompt, Vec::new())` is enqueued into `app.queues`, resuming the autonomous agent loop without human intervention.

### 3.5 Anti-Stall Stream Watchdog (`L81.E`)

- **Per-Chunk Idle Watchdog**: Half-open TCP connections or stalled remote inference sockets could cause `handle.next_event()` to hang forever. Wrapping each chunk await in `tokio::time::timeout(DEFAULT_STREAM_IDLE_TIMEOUT = 360s, ...)` guarantees bounded latency.
- **Failure Recovery**: On timeout, a warning event is emitted, the streaming loop terminates gracefully, and partial assistant tokens generated so far are preserved in the trajectory.

---

## 4. Sequence Diagram: Unified Hardened Tool Execution

```mermaid
sequenceDiagram
    autonumber
    participant LLM as Model / Remote Provider
    participant TE as TurnExec (flm-chat)
    participant OT as Ownership / Dispatch
    participant HR as Hardening (flm-agent)
    participant AR as AsyncToolRuntime
    participant TR as Tool Implementation

    LLM->>TE: ToolCall { id: "call_0", name: "bash", args: {"command": "sleep 5", "run_async": true} }
    TE->>OT: dispatch_tool_with_token(&registry, &name, &args, &call_id, &stream_tx, &cancel_token)
    OT->>HR: execute_single_hardened(registry, call, Decision::Approve, None)
    HR->>HR: strip_optional_run_async_arg (extracts run_async: true)
    HR->>HR: prevalidate_tool_args (validates args against JSON Schema)
    HR->>AR: execute_or_promote(AsyncToolLaunchSpec, async { TR::execute(...) })
    alt run_async == true or runtime > 2.5s
        AR-->>HR: ToolCallOutcome::PendingAsync { task_id: "task_1", tool_name: "bash" }
        HR-->>OT: HardenedToolOutput::success(json!({"status": "PendingAsync", "task_id": "task_1"}))
        OT-->>TE: ToolOutcome::Succeeded(json)
    else execution completes < 2.5s
        TR-->>AR: Ok(Value)
        AR-->>HR: ToolCallOutcome::Completed { output, is_error: false }
        HR->>HR: format_tool_result_value(output, 64 KiB)
        HR->>HR: quarantine_untrusted_tool_output (if injection delimiters present)
        HR-->>OT: HardenedToolOutput::success(formatted)
        OT-->>TE: ToolOutcome::Succeeded(formatted)
    end
    TE->>TE: append ToolResult to tree
    Note over TE,AR: Step boundary: drain_messages_bounded drains completed background tasks
    TE->>LLM: prepare_turn_request (next step with tool result and drained inbox)
```

---

## 5. Verification Matrix

| Track       | Test Target                                             | Verification Command                                                      | Status       |
| :---------- | :------------------------------------------------------ | :------------------------------------------------------------------------ | :----------- |
| **`L81.A`** | `crates/flm-chat/tests/test_agentic_loop_optimality.rs` | `cargo test -p flm-chat --test test_agentic_loop_optimality -- test_l81a` | Verified     |
| **`L81.B`** | `crates/flm-chat/src/turn/turn_prompt/mod.rs`           | Unit & snapshot tests for prompt rendering and context compaction         | Verified     |
| **`L81.C`** | `crates/flm-chat/tests/test_agentic_loop_optimality.rs` | `cargo test -p flm-chat --test test_agentic_loop_optimality -- test_l81c` | Verified     |
| **`L81.D`** | `crates/flm-chat/src/turn/goal_loop.rs`                 | Integration test for goal evaluation and automated continuation           | Verified     |
| **`L81.E`** | `crates/flm-chat/src/turn/turn_exec/mod.rs`             | Unit test for 45s idle watchdog timeout                                   | Verified     |
| **Hygiene** | All touched files                                       | `python3 scripts/lint_hygiene.py ...`                                     | 0 violations |

### 3.6 Advanced Controls & Token Governors (L81.K–L81.M)

- **`L81.K` (Tool Prompt Token Minimization)**: Enforces caveman-style prompt descriptions across all tools, capping descriptions at 150 tokens.
- **`L81.L` (Interactive Pause, Step, & Argument Mutation)**: Provides operator hooks for freezing turns between tool generation and dispatch.
- **`L81.M` (Dynamic Thinking Budget Governor)**: Dynamically sizes reasoning token budgets to guarantee sufficient headroom for tool arguments.

---

## 6. Measurement discipline — the anti-pattern register (`L81.N`)

> [!IMPORTANT]
> This register is normative and binds **every** performance, dispatch-count, allocation-count and
> "optimality" assertion in the workspace, not only the agentic loop. It is the companion to
> [`conformance_and_benchmarks.md`](conformance_and_benchmarks.md) §9.11 (Measurement Provenance Record) and
> §9.16 (the anti-fabrication gate): §9.11 governs numbers that are **published**, this register governs
> numbers that a **test asserts on**. A green test is evidence only if the thing it measured is real.

Each anti-pattern below has a **rule** (what may not land), a **detection** (one `rg` or one `cargo test`),
and a **verdict** re-derived by reading the tree on **2026-09-21**. Status lines are dated because a stale
"verified" line is a falsehood, not an omission.

### 6.1 MA-1 — An estimator may not be its own witness

**Rule.** A performance or cost assertion may not compare a `const fn`, a closed-form formula, or any pure
function of the same inputs against itself or against a second call to the same estimator. The two sides of
a comparison must originate from **independent measurement**: two distinct recorded counters, two distinct
timed regions, or a counter against a literal committed baseline.

**Detection.** `rg -n 'assert.*estimate_|estimate_.*assert' crates/ -g '*.rs'` must return no hit where both
operands of the comparison are calls to the same `estimate_*` function.

**Status 2026-09-21.**

- `crates/flm-ops/tests/test_qmv_lora_epilogue_parity.rs` — **repaired since the audit.**
  `estimate_decode_dispatches_with_lora` no longer exists anywhere
  (`rg -rn 'estimate_decode_dispatches_with_lora' crates/` → 0 hits); the test now reads
  `CommandStream::dispatch_count()` on two independently recorded streams (`:303`, `:311`) and asserts
  `unfused_dispatches > 800` against `fused_dispatches <= MAX_ALLOWED_LORA_DISPATCHES` (`:23` = 290).
  This is the shape the rule requires and is the reference example.
- `crates/flm-engine/tests/test_batched_prefill.rs:94-99` — **repaired (2026-09-21, Track L83.E.1).** Previously both operands called
  `ChunkedPrefill::estimate_weight_bytes_read(&model, 4, _)`; replaced in `test_batched_prefill.rs` (`test_chunked_prefill_amortizes_weight_reads_over_single_token`)
  with independent `CountingWeightIo` measured read bytes comparing `4 × single_token` against `chunked(M=4)`.
- `crates/flm-engine/tests/test_batched_prefill_parity.rs` (and the retired `test_gpu_fused_decode_and_prefill_parity` suite) — **repaired (2026-09-21, Track L83.E.1).**
  `DispatchReductionReport::compute(TEST_LAYERS)` was removed from test callers; the GPU parity tests record real unfused and fused
  `CommandStream` instances on the GPU and pass their `CommandStream::dispatch_count()` values to `DispatchReductionReport::from_counters`.

### 6.2 MA-2 — Type-name introspection is not a behavioural assertion

**Rule.** `format!("{x:?}").contains("SomeType")` asserts that a constructor returned the type its own
signature declares. It may not stand in for an assertion that the pipeline **ran**.

**Detection.** `rg -n 'format!\("\{[a-z_]+:\?\}"\)\.contains' crates/ -g '*.rs'` — every hit must be a
**negated** assertion. `assert!(!format!("{tok:?}").contains(SECRET))` is the legitimate form (proving a
`Debug` impl redacts a credential) and is explicitly permitted; the un-negated form is banned.

**Status 2026-09-21.** Repaired (`L83.E.1`).
`crates/flm-get/src/types.rs:679` is the permitted negated secret-redaction case.
The retired `test_gpu_fused_decode_and_prefill_parity` harness (succeeded by `crates/flm-engine/tests/test_batched_prefill_parity.rs`) previously asserted
`contains("FusedDecodePipeline")` and `contains("BatchedPrefillPipeline")` un-negated; **repaired (2026-09-21, Track L83.E.1)**
by replacing string debug introspection with behavioural `CommandStream::dispatch_count()` and numerical output parity assertions.

### 6.3 MA-3 — A GPU test may not disable the GPU

**Rule.** A test whose name or acceptance criterion refers to GPU behaviour may not set
`state.force_cpu = true`, and may not assert a device-path counter it has just routed around. Pairing
`force_cpu = true` with an assertion on `per_layer_waits`, dispatch counts, or device residency is
self-refuting: the assertion holds trivially because the code under test never ran.

**Detection.** For every test file containing `force_cpu = true`, `rg` that same file for
`per_layer_waits|dispatch_count|layer_miss_mask|ensure_gpu_state` — a file matching both needs review.

**Status 2026-09-21.**

- `crates/flm-engine/tests/test_decode_zero_alloc.rs:109` — **repaired since the audit**, now
  `state.force_cpu = false;`, so the zero-allocation and `per_layer_waits == 0` assertions (`:136`, `:142`)
  are made against the GPU state machine. MA-5 below still applies to its fixture.
- `crates/flm-engine/tests/test_batched_prefill.rs:106,120` — **repaired (2026-09-21, Track L83.E.1).** The `M ∈ [2,4,8,16,64]`
  parity cases now execute on the GPU (`force_cpu = false`) over non-zero seeded weights (`build_seeded_test_model`)
  and assert numerical parity against sequential GPU prefill (`rel_l2 < 1e-4`).

### 6.4 MA-4 — An absent device is a third outcome, not a pass

**Rule.** When the required device, driver or fixture is unavailable, a test reports **`environment`** — a
distinct outcome from pass and fail. A bare `return;` on `Context::new()` failure is forbidden, because the
suite then reports green on precisely the configurations the test exists to cover. Until the harness carries
a first-class third state, the minimum is: print a line prefixed `_environment_:` naming the missing
capability, and have CI's environment gate assert that a run of the GPU suite on a Vulkan-capable host emits
**zero** `_environment_:` lines.

**Detection.** `rg -n '_environment_:' crates/ -g '*.rs'` enumerates every skip; every `return` or
`else { return }` guarding a `Context::new()`/`KernelRegistry::new` failure must appear in that list.
A `.ok()?` that swallows a **shader compilation** error is always a defect, never an environment skip — a
broken shader is a failure on a working device.

**Status 2026-09-21.** Repaired (`L83.E.1`).
`crates/flm-engine/tests/test_decode_zero_alloc.rs:62` and `crates/flm-ops/tests/test_mla_decode_splitk_parity.rs:100-104`
now emit the standardized `_environment_: Vulkan device unavailable ({err}); skipping test` diagnostic prefix whenever
`Context::new()` is unavailable, and fail unconditionally on shader compilation errors.

### 6.5 MA-5 — Fixtures carry signal

**Rule.** `Model::zeros` (and any all-zero or all-equal weight fixture) may not back an assertion about
numerics, routing, or parity. Zero weights times zero input is zero on every code path, so the fixture
cannot distinguish correct tile indexing from transposed weights or mis-applied scales. Fixtures are
**seeded-random**, and every parity test carries a **signal assertion** — proof that the reference side is
not degenerate (e.g. `rel_l2(out, zeros) > SIGNAL_FLOOR`, or the argmax is not index 0) — evaluated _before_
the comparison. The same rule bans degenerate goldens: a pinned token sequence of all-identical ids encodes
no measured output.

**Detection.** `rg -ln 'Model::zeros' crates/*/tests/ -g '*.rs'` — every hit must either assert no numerics
(structural/allocation tests only) or carry a signal assertion in the same function.

**Status 2026-09-21.** Repaired (`L83.E.1`).
`crates/flm-engine/tests/test_decode_zero_alloc.rs:76` is **admissible** — it asserts allocation counts and
wait counts, never a logit value, and carries an explicit `[MA-5 exemption]` comment.
`crates/flm-engine/tests/test_batched_prefill.rs:40` was **repaired (2026-09-21, Track L83.E.1)**: replaced `Model::zeros`
with `build_seeded_test_model(seed)` and added an explicit `assert!(signal_l2 > 1e-3)` check before the `max_abs_diff`/`rel_l2` parity comparison.

### 6.6 MA-6 — A speedup claim is a controlled experiment

**Rule.** A ratio assertion is admissible only when both sides:

1. run the **same number of times** (`N` iterations each, `N > 1`, with the same warm-up);
2. have **identical setup inside the timed region** — no hoisting a preprojection, a compile, an upload or
   an allocation out of one side only;
3. execute on the **same device**; a CPU function timed against a GPU submission loop measures the
   dispatch-submission path, not the optimisation under test;
4. compare the **intended** variables. `M = 1` sequential GPU submissions against an `M = 512` host-CPU
   chunk is a submission-overhead measurement wearing a batching label;
5. report the measured ratio in the failure message **and** into an MPR (§9.11) if the number leaves the
   test binary.

**Detection.** `rg -n 'Instant::now' crates/*/tests/ -g '*.rs'` — every timed region must be reviewed
against clauses 1–4; the `.elapsed()` ratio must not be the only assertion in the test.

**Status 2026-09-21.**

- `crates/flm-ops/tests/test_mla_decode_splitk_parity.rs` — **repaired since the audit.** The file has no
  `Instant::now`, no `elapsed`, and no `>= 4.0x` assertion left (`rg -c 'Instant|elapsed|speedup'` → 0); it
  is now parity-only across sequence lengths, which is the honest claim for two CPU reference functions.
  `preproject_mla_q_absorbed_cpu` at `:81` is no longer inside or outside a timer because there is no timer.
- `crates/flm-engine/tests/test_batched_prefill.rs:162-195` — **repaired (2026-09-21, Track L83.E.1).** Removed the brittle
  single-sample `MIN_512_SPEEDUP_RATIO = 6.0` wall-clock assertion under Lavapipe and replaced it with deterministic
  `CommandStream::dispatch_count()` and `CountingWeightIo` byte-traffic reduction assertions.

### 6.7 MA-7 — Counters, not formulas; and no benchmark generators in library code

**Rule.** Dispatch counts come from `gpu_compute::CommandStream::dispatch_count()`; allocation counts come
from a counting global allocator; byte counts come from an instrumented I/O source. A closed-form
expression of the same quantity is a _model_, and a model may be **compared against** a counter but never
substituted for one. Separately: **library code may not contain a benchmark generator.** Synthetic weights,
synthetic token streams and derived "speedup" fields belong in `benches/`, `examples/` or `tests/`, never
behind a `pub fn` that a product entry point could call.

**Detection.** `rg -n 'speedup|_factor' crates/*/src/ -g '*.rs'` must not match a field that a library
function computes from synthetic inputs.

**Status 2026-09-22.** Repaired (`L83.E.1`), then removed outright (`L83.D.6`):
`ContinuousBatchScheduler::flush_coalesced_batch` (formerly in `crates/flm-runtime/src/scheduler.rs`) was stripped of the
synthetic `(expert_id * 19 + d * 7) % 31` weight generator and synthetic `throughput_speedup_factor` formula in `L83.E.1`
(`rg -n '\* 19 \+ .* \* 7' crates/` → 0 hits). Per §7.3, `ContinuousBatchScheduler` and `BatchCoalescingWindow` were then
deleted in full under `L83.D.6`: `rg -n 'ContinuousBatchScheduler|BatchCoalescingWindow' crates/` returns
0 hits repo-wide (re-verified 2026-09-22). They survive only as a browser-runtime design target in
[`web_engine.md`](web_engine.md) §10.2.

### 6.8 MA-8 — A repaired pathology stays in the register

**Rule.** When an entry in MA-1…MA-7 is fixed, its entry is **not deleted**. It is re-labelled
**repaired**, carries the **date of repair**, and cites the **line that now holds the correct shape**. A
register that silently drops repaired entries destroys exactly the evidence that makes its rules legible:
the next author sees a rule with no example, cannot tell a live prohibition from a historical one, and has
no worked model of the correct form to copy. Deletion is permitted only when the _subsystem_ is deleted, and
then the entry is re-labelled **obsolete** with the commit that removed it.

This rule exists because it was learned the hard way: **three of the six pathologies in the original audit
were repaired between the audit being written and this register being written**, within roughly twenty
minutes on 2026-09-21. Had those three simply vanished, MA-1, MA-3 and MA-6 would each have shipped as an
abstract prohibition with its only concrete example being a file that no longer demonstrates it.

**The repaired entries are the most valuable rows in the register**, because a repaired entry states both
halves of the rule: what was wrong, and what right looks like in this codebase. §6.1's treatment of
`crates/flm-ops/tests/test_qmv_lora_epilogue_parity.rs:303,311` is the model — it names the deleted
estimator, the two independently recorded `CommandStream`s that replaced it, and the assertion shape, so a
future author fixing a different MA-1 violation has a target to copy rather than a prohibition to interpret.

**Detection.** A diff that removes a `**repaired since the audit**` or `**repaired**` bullet from §6 without
removing the corresponding subsystem is a review stop. Equivalently: the count of status bullets in §6 is
monotonically non-decreasing over the life of this document.

**Repaired entries as of 2026-09-21** (all three repaired by the concurrent session between the audit at
~12:45 and this register at ~13:05):

| Anti-pattern | Was                                                                      | Repaired form, and where the correct shape now lives                                                            |
| :----------- | :----------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| MA-1         | `estimate_decode_dispatches_with_lora` compared with itself              | fn deleted repo-wide (`rg` → 0 hits); two recorded streams at `test_qmv_lora_epilogue_parity.rs:303,311`        |
| MA-3         | `state.force_cpu = true` inside the GPU zero-allocation test             | `crates/flm-engine/tests/test_decode_zero_alloc.rs:109` now `force_cpu = false`                                 |
| MA-6         | 8 naive calls vs 2 split-K calls, preprojection hoisted out of the timer | whole timing block removed; `crates/flm-ops/tests/test_mla_decode_splitk_parity.rs` is parity-only, 0 `Instant` |

### 6.9 Acceptance criteria summary

| ID   | Acceptance criterion (one command)                                                                                 | Kind         |
| :--- | :----------------------------------------------------------------------------------------------------------------- | :----------- |
| MA-1 | `rg -rn 'estimate_decode_dispatches_with_lora' crates/` is empty; no test asserts two calls of one `estimate_*` fn | grep         |
| MA-1 | `rg -n 'DispatchReductionReport::compute' crates/*/tests/` is empty                                                | grep         |
| MA-2 | `rg -n 'format!\("\{[a-z_]+:\?\}"\)\.contains' crates/` is empty                                                   | grep         |
| MA-3 | No file matches both `force_cpu = true` and `per_layer_waits\|dispatch_count\|ensure_gpu_state`                    | grep         |
| MA-4 | Every `Context::new()` failure arm prints `_environment_:`; a Vulkan-capable CI run emits zero such lines          | grep + _env_ |
| MA-5 | Every `Model::zeros` hit under `crates/*/tests/` either asserts no numerics or carries a signal assertion          | grep         |
| MA-6 | `cargo test -p flm-engine --test test_batched_prefill` passes with both sides on one device and `N > 1` samples    | test + _env_ |
| MA-7 | `rg -n '% 31' crates/flm-runtime/src/scheduler.rs` is empty                                                        | grep         |

_env_ marks criteria whose outcome depends on the host's Vulkan device; under Lavapipe they report
**environment**, not pass.

---

## 7. Multi-agent optimality — what ferrisLM targets, and what is actually wired (`L81.O`)

> [!IMPORTANT]
> **A subsystem no product entry point can reach is not "done".** Existence of a type, a passing unit test
> on that type, and a `pub use` in `lib.rs` are jointly insufficient. The acceptance criterion for every
> rung below is a **non-test caller**, reachable from `flm-serve`, `flm-chat`, `flm-cli` or `flm-ffi`.

### 7.1 The targeted rung, stated normatively

The concurrency ladder is specified in [`serve.md`](serve.md) §16.4.8 (rungs 0–5). As of **2026-09-21**:

- **ferrisLM targets rung 0 (`Exclusive`) plus time-sliced round-robin today.** That is the honest
  description of `dispatch_generation_turn` (`crates/flm-runtime/src/worker/slice/mod.rs:304-354`), which chooses
  between `dispatch_sliced_turn` and `dispatch_exclusive_turn` on `QuantumPolicy::is_time_sliced()`.
- **The first wired step is rung 1, tool-gap fill**, and nothing above it may be scheduled until rung 1 has
  a non-test caller that actually _fills_ the gap. Rungs 2–5 remain as specified in §16.4.8.
- Claims of "parallel agents" elsewhere in the tree must be read against this sentence. Concurrency that
  exists at the `ChatApp`/`AgentRun` layer (several turns in flight, several subagents registered) is
  **orchestration** concurrency; it does not imply that two agents' tokens interleave on the device.

### 7.2 The prefill granularity bound (serial outside the interleave window)

`dispatch_generation_turn` reaches `prepare_session_state`
(`crates/flm-runtime/src/worker/prepare/mod.rs:922`) with a turn's **entire prefill** ahead of it. Immediately
before that, `prefill_interleaved_chunks_if_applicable` (`crates/flm-runtime/src/worker/mod.rs:361`, invoked
at `:457`) splits the prompt into `ChunkedPrefillPolicy` chunks — but only when `round_robin_queue` is
non-empty, only when `allows_interleaving(tier)` holds (refused outright on `Tier3Streaming`), and only when
the plan yields more than one chunk. Outside that window the scheduling quantum is still "one full prefill +
one slice", not "one slice", and a long prompt from agent A head-of-line-blocks agent B for the whole of A's
prefill even under `Scheduling::RoundRobin`.

**Normative rule.** Any claim that ferrisLM interleaves agents at slice granularity holds only where prefill
is chunked _inside_ the dispatch loop. `ChunkedPrefillPolicy` (`crates/flm-runtime/src/scheduler.rs:159`) is
the type that does this, and as of **2026-09-22** it is read from two places under
`crates/flm-runtime/src/worker/`: `mod.rs:369` and the `chunk_ranges` loop at `slice.rs:402-412`, which calls
`prune_cancelled_prefill_queue_raw` — and therefore `command_rx.try_recv()` (`slice.rs:145`) — once per
chunk. Streaming-`MoE` (`Tier3Streaming`) deployments stay serial by construction.

**Acceptance criterion (met 2026-09-22).** `rg -rn 'ChunkedPrefillPolicy' crates/flm-runtime/src/worker/` is
non-empty, and the poll of `command_rx` occurs at least once per
`ChunkedPrefillPolicy::prefill_chunk_tokens` during prefill.

### 7.3 Authoritative components, and components to delete

| Component                                                                  | Verdict 2026-09-22      | Evidence                                                                                            |
| :------------------------------------------------------------------------- | :---------------------- | :-------------------------------------------------------------------------------------------------- |
| `dispatch_generation_turn` / `QuantumPolicy` / `ResidencyGate` (`worker/`) | **Authoritative**       | the only scheduler on the production path                                                           |
| `SessionRegistry` yield state (`is_yielding`, `yield_until`)               | **Authoritative**       | read by `SessionEntry::is_protected` (`session/entry.rs:114-129`)                                   |
| `ToolGapTracker`                                                           | **Deleted** (`L83.D.6`) | `rg -n 'ToolGapTracker' crates/` → 0 hits; `SessionRegistry` is the single source of yield truth    |
| `ContinuousBatchScheduler` + `BatchCoalescingWindow`                       | **Deleted** (`L83.D.6`) | 0 hits repo-wide; retained only as a browser design target ([`web_engine.md`](web_engine.md) §10.2) |
| `ChunkedPrefillPolicy` (`crates/flm-runtime/src/scheduler.rs:159`)         | **Wired** (see §7.2)    | `worker/mod.rs:369` (`prefill_interleaved_chunks_if_applicable`) and `worker/slice/mod.rs:402`      |

Deleting `ToolGapTracker` was not a downgrade: its `record_yield`/`is_yielding`/`clear_yield` trio was a
duplicate, in the wrong crate layer, of state the `SessionRegistry` already owns and the worker already
maintains. Two sources of truth for "is this session yielding" is the §4 single-source-of-truth violation,
and the unread one had to go. `crates/flm-runtime/README.md:14` now describes tool-gap yielding as owned by
`SessionRegistry`.

### 7.4 Tool-gap scheduling: signalled, protective, not yet filling

The yield signal **is** wired end to end, contrary to an earlier "write-only" reading:

`flm-chat/src/turn/turn_exec/turn_exec_tail.rs:392` calls `backend.create_yield_handler(session_id)` and invokes
`on_yield(Yielded { expected_idle })` → `flm-runtime/src/backend/mod.rs:793` builds a `YieldRequest` →
`runtime.rs:238` sends `WorkerCommand::YieldSlot` → `worker/mod.rs:116,151` calls
`SessionRegistry::register_yield`, which sets `is_yielding` and `yield_until`
(`session/registry/mod.rs:356-360`). Those two fields are genuinely read: `SessionEntry::is_protected`
(`session/entry.rs:114-129`) keeps a yielding session safe from LRU/TTL eviction for the expected idle
window, and `worker/prepare/mod.rs:307,416` clears the flag on resume.

**What the gap does not yet do is get filled.** No component reacts to `YieldSlot` by running the next
queued session, prefetching the yielder back to warm, or rematerialising a cold session — the four actions
`serve.md` §16.4.3 enumerates. The signal buys eviction protection only.

**Normative rules.**

1. Rung 1 is complete only when handling `WorkerCommand::YieldSlot` _schedules other work_, not merely
   records state. Documentation may describe rung 1 as "signalled" until then, never as "shipped".
2. Every agent that can dispatch a tool must attach a yield handler.
   `SubagentSupervisor::spawn_subagent` (`crates/flm-agent/src/subagents/subagent/mod.rs:379-395`) does not, and
   `AgentLoop::with_yield_handler` (`crates/flm-agent/src/agent_loop/mod.rs:217`) has exactly one caller and
   it is a test (`crates/flm-agent/tests/test_agent_loop.rs:533`). A subagent that yields invisibly is
   indistinguishable from one that is computing, and the gap it opens cannot be filled.

**Acceptance criteria.**

- `rg -n 'YieldSlot' crates/flm-runtime/src/worker/mod.rs` shows the arm doing more than `register_yield`
  plus a `tracing::debug!`.
- `rg -rn '\.with_yield_handler\(' crates/ -g '!*/tests/*'` is non-empty. (The unanchored form
  `rg -rn 'with_yield_handler' crates/ -g '!*/tests/*'` returns 1 hit today — the definition at
  `agent_loop/mod.rs:217` — and therefore discriminates nothing.)
- `cargo test -p flm-runtime --test test_pressure_policy` continues to pass (it already covers the
  eviction-protection half at `:235,263`).

### 7.5 `/simplify` and `/batch` are bookkeeping, and must say so

Both commands are **deliberately inference-free orchestration harnesses**. Stating this explicitly is the
point of this subsection: the names imply parallel agent inference, and the code performs none.

- **`/simplify`** (`crates/flm-chat/src/commands/simplify.rs:221-324`). It does spawn four subagents through
  `SubagentSupervisor::spawn_subagent_with_spec` under `ContextForkMode::ForkParentPrefixSnapshot` (`:245`,
  `:256`), which exercises prefix-fork accounting (`shared_prefix_tokens`,
  `parent_prefix_tokens_reprefilled`, `:295-296`). But the audit findings it "collects" are the
  `per_role_hunks: &HashMap<SimplifyAuditorRole, Vec<SimplifyHunk>>` the **caller supplied** (`:258`), which
  it serialises straight back through `record_report_to_parent` (`:262`) and drains from the inbox (`:304`).
  No `GenerateRequest` is issued. The value delivered is the fork/inbox/dedup plumbing
  (`deduplicate_simplify_hunks`, `apply_simplify_hunks_in_memory`, `:313-314`), and that is a real
  deliverable — it is simply not inference.
- **`/batch`** (`crates/flm-chat/src/commands/batch_cmd.rs:175-275`). The "parallel" prep tasks bound by
  `Semaphore(MAX_CONCURRENT_BATCH_SUBAGENTS = 4)` do exactly one thing inside the permit:
  `tokio::task::yield_now().await` (`:205`). This measures the semaphore and the `peak_active` high-water
  counter, nothing else.

**Normative rules.**

1. Neither command's telemetry may be cited as evidence of multi-agent inference throughput, and neither
   may feed a `speedup`-shaped number anywhere (MA-7).
2. A doc-comment on each public entry point must state "no inference is performed; hunks/units are supplied
   by the caller", so the next reader does not have to re-derive it.
3. When inference is added, the first assertion added with it must be that the model was invoked — a
   generation counter or a recorded `GenerateRequest`, not a token count that a stub could also produce.

**Acceptance criterion.**
`rg -n 'generate|GenerateRequest' crates/flm-chat/src/commands/simplify.rs crates/flm-chat/src/commands/batch_cmd.rs` is
empty ⇒ the doc-comments required by rule 2 must be present; non-empty ⇒ rule 3 applies.

---

## 8. Split-Brain AgentLoop Elimination, Observation Store Binding, & Python VM Sandboxing

### 8.1 Split-Brain `AgentLoop` vs `flm-chat::turn_exec` Elimination

Prior to Track L85, two parallel agent execution loops coexisted in the codebase:

1. `flm-chat::turn_exec.rs`: The interactive agent loop driving the chat UI, CLI, and desktop apps. It received active hardening improvements including `DEFAULT_STREAM_IDLE_TIMEOUT` (`45s`), dynamic thinking budget clamping (`compute_clamped_thinking_budget`), provider JSON schema sanitization (`sanitize_schema_for_provider`), parallel read-only tool waves, and cooperative inbox message draining (`inbox.drain_messages_bounded`).
2. `flm-agent::AgentLoop` ([`crates/flm-agent/src/agent_loop/mod.rs`](../../crates/flm-agent/src/agent_loop/mod.rs)): The headless agent loop driving subagents and autonomous background tasks. It grew to 1,304 lines, exceeding the 1,200-line ceiling, while missing the streaming watchdog, schema sanitization, and parallel read-only dispatch optimizations present in `turn_exec.rs`.

**Architectural Decision ([`TODO.md`](../../TODO.md) Track L85.C.5 & L85.E.1):**

- Unify the execution pipeline: `AgentLoop` imports and shares the hardened tool dispatch, thinking budget clamping, and streaming watchdog infrastructure with `turn_exec.rs`.
- Split [`crates/flm-agent/src/agent_loop/mod.rs`](../../crates/flm-agent/src/agent_loop/mod.rs) (1,304 lines) into focused submodules (`runner.rs`, `dispatch.rs`, `lifecycle.rs`), bringing every constituent file comfortably under 950 lines and satisfying the `scripts/check_file_lengths.py` gate.

#### 8.1.1 4-Engine `TerminalEngineKind` Execution Subsystem (`L92.A.1`)

To unify terminal and tool execution across agentic and interactive surfaces, `TerminalKind` is expanded into `TerminalEngineKind` (`FlmBox`, `MontyRepl`, `SandboxedShell`, `PtyHost`):

- `TerminalEngine` trait ([`crates/flm-agent/src/terminal/mod.rs`](../../crates/flm-agent/src/terminal/mod.rs)): defines `init()`, `exec()`, `stream_output()`, `send_input()`, `kill()`, and `drain_events()`.
- Four backends:
  1. `FlmBoxEngine`: In-process POSIX pipelines over `BoxVfs` with persistent `BoxEnv` and cwd tracking (`crates/flm-agent/src/terminal/flm_box/mod.rs`).
  2. `MontyReplEngine`: Stateful Python bytecode VM maintaining global bindings across incremental snippets (`crates/flm-agent/src/terminal/monty_repl/mod.rs`).
  3. `SandboxedShellEngine`: OS shell process with cwd tracking and containment (`crates/flm-agent/src/terminal/sandboxed_shell.rs`).
  4. `PtyHostEngine`: Host system shell and PTY execution engine (`crates/flm-agent/src/terminal/pty_host/mod.rs`).

### 8.2 Observation Store Scope Binding & `/plan` Mode Allowlist

The `ObservationStore` provides lossless storage for oversized tool outputs that exceed `TOOL_RESULT_MAX_BYTES` (`64 KiB`).
When a tool output overflows, `hardening::record_recallable_observation` stores the full byte sequence, emitting a `SpillRef` marker so the model can inspect arbitrary slices via `read_observation`.

**Verified Defects & Remediations ([`TODO.md`](../../TODO.md) Track L85.C.5):**

1. **Scope ID Defaulting Misses**: `record_recallable_observation` keys stored observations by the active session's `conversation_id`. However, when `ReadObservationTool` is invoked, it delegates to `ObservationStore::load_in_scope(&self.scope, ...)`. If `AgentLoop::with_conversation_id` fails to bind `ObservationStore::with_scope(conversation_id)`, queries default to `DEFAULT_OBSERVATION_SCOPE_ID`, causing subsequent recall attempts to fail with `None`.
   _Fix_: Explicitly initialize `ObservationStore::with_scope(conversation_id)` whenever `AgentLoop` or `turn_exec` binds to a conversation ID.
2. **`/plan` Mode Read-Only Allowlist**: In planning mode (`/plan`), the agent is restricted to read-only capabilities defined by `CapabilitySet::READ_ONLY` ([`crates/flm-chat/src/commands/plan_mode.rs:15-32`](../../crates/flm-chat/src/commands/plan_mode.rs#L15-L32)). `read_observation` was omitted from this set, preventing planning agents from reading back spilled tool outputs from previous execution turns.
   _Fix_: Include `read_observation` in `CapabilitySet::READ_ONLY` alongside file and observation reading tools.

#### 8.2.1 Structured `TerminalCommandBlock` Framing & Diagnostic Slicing (`L92.A.2`)

Every execution across terminal engines is structured as a discrete `TerminalCommandBlock` ([`crates/flm-agent/src/terminal/block.rs`](../../crates/flm-agent/src/terminal/block.rs)):

- **Provenance Tracking**: `TerminalExecutionOrigin::{UserInteractive, AgentShell, AgentPython, Subagent}` records exactly who initiated each command block.
- **Complete Framing**: Captures `id: CommandBlockId`, `engine: TerminalEngineKind`, `command: String`, `origin: TerminalExecutionOrigin`, `started_at`, `duration_ms`, `exit_code: Option<i32>`, `stdout_bytes`, `stderr_bytes`, and parsed `diagnostics`.
- **Diagnostic Slicing**: [`TerminalTracebackSlicer`](../../crates/flm-agent/src/terminal/slicer.rs) extracts Rust compiler errors (`error[E...]`, `--> file:line:col`), Python tracebacks (`Traceback (most recent call last)`, `File "...", line N`), and GCC/Clang diagnostics (`file:line:col: error:`) into structured `DiagnosticSlice` records.

### 8.3 `monty` Python VM Sandboxing, AST Rewriting & Task Lifecycle

The `monty` in-process Python VM executes sandboxed Python scripts for data analysis and subagent orchestration. An audit of [`python_bridge`](../../crates/flm-agent/src/tools/python_bridge/mod.rs), [`wait_for.rs`](../../crates/flm-agent/src/tools/schedule/wait_for.rs), and [`spawn_subagent.rs`](../../crates/flm-agent/src/tools/spawn_subagent.rs) revealed three failure modes:

1. **Tool Namespace AST Rewriting Collision ([`python_bridge/mod.rs:57-108`](../../crates/flm-agent/src/tools/python_bridge/mod.rs#L57-L108))**:
   - `rewrite_tools_namespace_calls` used a naive substring/byte check (`b == b't' || b == b'o'`) to replace `tools.<name>(...)` calls with host bridge invocations.
   - This corrupts Python code containing local variables with matching substrings or standard library imports such as `from os import getcwd, chdir`.
   - _Fix ([`TODO.md`](../../TODO.md) Track L85.C.6)_: Use lexer-aware word-boundary tokenization matching `tools\.[a-zA-Z_][a-zA-Z0-9_]*` to restrict rewrites strictly to tool invocations.
2. **`manage_tasks(wait_for)` Idle-Awaiting Leak ([`wait_for.rs:294`](../../crates/flm-agent/src/tools/schedule/wait_for.rs#L294))**:
   - When a Python script invokes `manage_tasks(action="wait_for", ...)`, `wait_for.rs` sets `idle_awaiting` on the agent's `owner_run_id` in `AgentInbox`.
   - If the task settled or timed out inside the Python script, `clear_idle_awaiting` was never called on the return path, leaving the parent agent permanently flagged as `idle_awaiting` and stalling subsequent turn scheduling.
   - _Fix ([`TODO.md`](../../TODO.md) Track L85.C.6)_: Enforce `inbox.clear_idle_awaiting(owner_run_id)` via a RAII drop guard or in a `finally` block on task completion and timeout.
3. **`SpawnSubagentTool` In-Script Task Leaks & Inline Awaiting ([`spawn_subagent.rs`](../../crates/flm-agent/src/tools/spawn_subagent.rs))**:
   - `SpawnSubagentTool` launched subagents asynchronously without providing an inline wait option. In sequential Python scripts requiring child agent results, scripts had to perform brittle polling loops or leaked background task IDs.
   - _Fix ([`TODO.md`](../../TODO.md) Track L85.C.6)_: Added `wait: Option<bool>` and `timeout_ms: Option<u64>` to `SpawnSubagentArgs`, allowing Python scripts to invoke `tools.spawn_subagent(..., wait=True, timeout_ms=50)` and synchronously await child completion, capturing structured status and outputs directly.
4. **Dynamic Tool Registration Auto-Sync & MCP Bridging ([`registry.rs`](../../crates/flm-agent/src/registry.rs))**:
   - When tools (or dynamic MCP server tools) were registered before `PythonTool`, or registered after `PythonTool`, registration ordering previously prevented bidirectional synchronization.
   - _Fix_: `ToolRegistry::register_arc` and `register_or_replace` automatically call `self.sync_python_tool()` whenever `has_python_tool()` is true, ensuring all dynamic tools and MCP endpoints are exposed under `tools.<name>(...)` inside Python scripts regardless of registration sequence.
5. **Intra-Script Network Taint & Provenance Replay ([`python.rs`](../../crates/flm-agent/src/tools/python/mod.rs), [`hardening.rs`](../../crates/flm-agent/src/security/hardening/mod.rs))**:
   - Calling an external tool with `Permission::Network` inside a Python script flags `network_tainted: true` in the script's execution state and attaches `Provenance::Network` to `PythonTool::replayed_provenance`.
   - `execute_single_hardened` detects replayed network provenance and wraps the script output in `<untrusted_tool_output>` quarantine framing, feeding `TurnTaint::record_network_access` to prevent prompt injection and unauthorized privilege escalation across turns.
6. **Parent-Child Task Lifecycle & Cascaded Cancellation Hygiene ([`inbox_sources.rs`](../../crates/flm-agent/src/inbox/inbox_sources.rs))**:
   - When a parent Python script spawns child subagents, its completion is deferred via `finish_parent_script_or_defer` until all active children terminate, keeping the parent record in `Running` to enable clean tree-wide cancellation.
   - Cancelling the parent task cascades cancellation to all linked child subagents, purges any pending deferred completion markers from `active_nested_tools`, and strictly verifies that the parent is still `Running` before completing, preventing task record state corruptions or leaked running handles.

---

## 9. Subagent Artifact Handshake, Turn Termination, Mid-Turn Steering & Subprocess Lifetime Guarantees (`Track L90`)

### 9.1 Mandatory Subagent Artifact Notification Invariant & Prompt Optimality Contract

Supervising autonomous implementer subagents without concrete deliverables is a catastrophic source of hallucinated passes, unverified claims, and wasted compute.

1. **The Mandatory Artifact Termination Invariant**:
   - A subagent **cannot conclude without notifying the parent with at least one concrete artifact** (diff patch, verification report, test receipt, golden snapshot, or generated file).
   - In [`crates/flm-agent/src/subagents/subagent_fork.rs`](../../crates/flm-agent/src/subagents/subagent_fork.rs), `ReportToParentTool::execute` enforces:
     ```rust
     if parsed_args.artifacts.is_empty()
         || parsed_args.artifacts.iter().all(|a| a.trim().is_empty())
     {
         return Err(ToolError::InvalidArgs {
             name: self.name().clone(),
             reason: "subagent cannot conclude without notifying parent with at least one artifact (diff, report, verification receipt, or output asset)".to_owned(),
         });
     }
     ```
   - An attempt to end a subagent turn loop via plain conversational text or without `report_to_parent` is rejected by the supervisor, injecting a corrective instruction rather than silently completing.

2. **Optimal Subagent Identity Prompt Contract (`prompts/system/subagent_identity.tmpl.md`)**:
   - Strictly conforms to ultra-concise "caveman style" (< 150 tokens, zero conversational filler, zero internal Rust type jargon).
   - Defines: (a) subagent ID, role, `worker_model` (the resolved model identifier, rendered verbatim — never mapped onto a closed tier enum), and parent run ID; (b) strict scratch file location (`/tmp/flm-scratch/`); (c) permanent ban on destructive git commands (`reset`, `clean`, `restore`, `checkout --`, `merge/rebase --abort`, `commit`, `push`); (d) prohibition against editing supervisor planning docs; and (e) mandatory artifact delivery before conclusion.

3. **Optimal `report_to_parent` Tool Contract (`prompts/tools/report_to_parent.tmpl.md`)**:
   - `status` (`"completed"`, `"failed"`, or `"cancelled_by_user"`), `summary` (string), and `artifacts` (non-empty list of string paths/identifiers) are required parameters.
   - `key_findings` and `modified_files` are optional typed string lists.
   - Declared as the final, non-repeatable handoff action of the subagent loop.

4. **Structured Parent Notification Event (`AgentInbox` / `prompt_zones.rs`)**:
   - When delivered into `AgentInboxMessage::SubagentReported`, `prompt_zones.rs` serializes the full typed result contract into structured XML:
     ```xml
     <event id="msg_01" kind="subagent_reported" handle="sub_01" role="verifier" status="completed">
     <summary>Verified all 42 GPU kernels against reference vectors.</summary>
     <artifacts>
       <artifact>bench_receipt.json</artifact>
     </artifacts>
     <findings>
       <finding>Bit-exact parity observed across all workgroup dimensions</finding>
     </findings>
     <modified_files>
       <file>crates/flm-agent/src/subagents/subagent/mod.rs</file>
     </modified_files>
     </event>
     ```
   - This provides the parent agent complete, token-efficient visibility into child outputs without splicing raw transcripts into the parent's context window.

### 9.2 Turn Termination, Stop Hooks, & Queued Message Scheduling

1. **Turn Termination Semantics**:
   - An agent turn terminates when: (a) generation produces a natural stop token (`FinishReason::Stop`) without pending tool calls; (b) the model invokes a terminal tool (e.g. `report_to_parent` for subagents); or (c) all spawned tool waves have executed and their results are appended.
   - **Stop Hooks (`HookEvent::TurnEnd`)**: Before transitioning the session from `Busy` to `Idle`, the loop fires registered stop hooks (e.g. `/goal` evaluation hook, telemetry snapshot hook). A stop hook can return a continuation verdict, re-arming the loop with a synthetic prompt without yielding the thread to the user.
   - **Queued Message Scheduling**: If user follow-up messages or external event triggers were enqueued while the turn was executing, the agent drains the next message from `AgentInbox` and initiates the next turn immediately rather than parking.

### 9.3 Fast Mid-Turn / Pre-Tool Steering Injection (`SteerMode`)

Waiting for a multi-step, 20-tool autonomous turn to complete before processing user corrections causes massive compute waste and tool-call damage.

1. **Three Steering Modes (`crates/flm-chat/src/turn/turn_control.rs`)**:
   - `SteerMode::AfterCurrentTool`: The running tool completes execution, but subsequent planned tool calls in the wave are aborted. The user steering message is injected into `Zone 2` as a priority `<user_steer>` envelope, and the model re-plans immediately.
   - `SteerMode::Interrupt`: In-flight cancellable tasks (e.g. shell commands, long-running Python scripts) are immediately aborted via their `CancellationToken`, partial outputs are flushed, and the steering turn begins immediately.
   - `SteerMode::NextTurn`: Nothing in the running turn is cancelled; the text is appended to `TABLE_TURN_QUEUE` and drained as the next turn (see [`docs/design/user_control_plane.md`](user_control_plane.md) §4 and §7).
2. **Zone 2 Envelope Fidelity (`L113.E.1`)**:
   - `prompts/hooks/user_steer_envelope.tmpl.md` declares `SteerMode = enum(Interrupt, AfterCurrentTool, NextTurn)`, and `flm_agent::prompts::render_user_steer_envelope` accepts `flm_agent::prompts::SteerMode` directly across the `flm-chat` → `flm-agent` boundary with an exhaustive `match`, rendering distinct `[mode=interrupt]`, `[mode=aftercurrenttool]`, and `[mode=nextturn]` envelopes.
3. **Step-Boundary Inbox Draining**:
   - Between every step of the agent loop, `inbox.drain_messages_bounded` checks for high-priority steering envelopes (`InboxPriorityTier::P0_UserInterrupt`), allowing real-time intervention without breaking turn-level atomicity.

### 9.4 Hierarchical Subprocess Lifetime Guarantees

Spawning child processes from tools (e.g. bash, cargo, python) without POSIX process group containment leaves orphaned background daemons that exhaust host PIDs, file descriptors, and memory.

1. **`ProcessGroupGuard` Invariant**:
   - Every spawned child process is launched in its own process group (`setpgid(0, 0)`).
   - The process group is wrapped in an RAII `ProcessGroupGuard`. On timeout, cancellation, or drop, the guard executes `killpg(pgid, SIGTERM)`, sleeps for a grace period (200 ms), and follows with `killpg(pgid, SIGKILL)` if any descendant PIDs survive.
2. **`TaskOwnershipTree` Cascade**:
   - All async tasks and spawned subagents register an explicit parent node in `TaskOwnershipTree`.
   - When a parent task or subagent is cancelled or terminates, cancellation tokens cascade downward through all child nodes. No child process or subagent can outlive its parent scope unless explicitly detached via `/detach`.
3. **Hard Wall-Clock Kill Timeouts**:
   - Every background command enforces a bounded execution deadline (`max_wall_clock_ms`). If a subprocess fails to exit within the deadline, `TerminalDeliveryGuard` delivers a terminal `Cancelled` event to `AgentInbox` and forcibly tears down the process tree.

---

## 10. File Editing: Complete Tool Specification (`Track L98`)

> **Status of this section (2026-09-22).** Three items shipped while this spec was being written, two of them built to an _earlier draft_ of it that is now rejected. This section is therefore normative over the **current** code, and §10.2/§10.3 describe migrations, not greenfield work.
>
> **Landed since:** §10.3's `expected_count` migration and enumerated match sites (`L98.A.1`, `L98.A.2`); §10.5's mode preservation and parent-directory fsync for `edit_file` (`L98.B.2`); and a defect found while verifying them — `compute_unified_diff` mis-resynchronised after a divergence, inflating `lines_added`/`lines_removed` in **every** edit receipt (`L98.B.4`, §10.7).

### 10.1 Surface, and what is actually true of it

| Capability                      | Code                                                              | State                                                                      |
| ------------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------------- |
| Read with line slicing          | `fs/read.rs:27-33` (`start_line`, `end_line`, `numbered`)         | **Correct, shipped**                                                       |
| Exact-substring edit            | `fs/edit.rs` (`old_str`/`new_str`, line window, `expected_count`) | **Correct, shipped** — `allow_multiple`/`match_index` migrated out (§10.3) |
| Patch application               | `fs/patch/mod.rs` (`ApplyPatchTool`, `MAX_FUZZY_LINE_DRIFT = 3`)  | Shipped; numeric hunk header is **required**, must become advisory (§10.2) |
| Whole-file write                | `fs.rs:531-541` (`{ path, content, append }`)                     | No overwrite guard, no precondition (§10.4)                                |
| Delete / rename / copy          | —                                                                 | **Absent.** Agents fall back to `shell rm`/`mv` (§10.6)                    |
| Python file I/O                 | `monty` has no `open()`                                           | **Absent** (§10.8)                                                         |
| Mode bits, directory durability | `perform_atomic_write` (`fs/edit.rs:80-163`)                      | **Both lost / unflushed** (§10.5)                                          |
| Receipt                         | `EditFileResult`, `FileWriteResult`, `ApplyPatchResult`           | Three near-identical structs, unbounded diff (§10.7)                       |

Two invariants hold across every tool below and are not restated each time: paths resolve through `FsSandbox` with canonicalisation and symlink rejection, and `.ferrislm/*` is writable only via `config_set`.

### 10.2 Patch format: the numeric hunk header is a hint, never a requirement

`ApplyPatchTool` currently _requires_ `@@ -l,s +l,s @@` (`patch.rs:326-332` returns `InvalidArgs` when `parse_hunk_header_old_start` yields `None`), anchors the search at `old_start - 1`, and gives up beyond `MAX_FUZZY_LINE_DRIFT = 3` (`patch.rs:450-493`). A model that estimates a line number — which is what models do, because they cannot count reliably — fails hard at an error of four lines.

The shipped target is `models/edge0-8b`. An edit format gated on the model's arithmetic fails on exactly the models this project runs. Corrected contract:

1. **Location is decided by content, not coordinates.** A hunk is located by matching its leading context lines plus its `-` lines against the file. That match is authoritative.
2. **A numeric header, when present and parseable, is a _hint_:** it orders candidate match sites by proximity, so the nearest one wins when the context block appears more than once. It never gates acceptance.
3. **A missing, malformed, or badly wrong header is not an error.** Accept `@@` alone, `@@ <enclosing item>` (a _semantic_ anchor — function or impl name), or no header at all. Fall back to whole-file context search.
4. **Drift is unbounded for _matching_, bounded only for _silence_.** Applying at a distance is fine; applying quietly at a distance is not. Drift `> MAX_FUZZY_LINE_DRIFT` still applies but is reported in the receipt as a warning the model and UI can see.
5. **Ambiguity is an error, not a coin flip.** If the context block matches at several sites and no hint disambiguates, fail listing the candidate line numbers — the same enumerate-the-sites discipline as §10.3.
6. **Content mismatch stays a hard failure.** Misquoted context means the model edited a file it had not read. That must fail loudly.

Net effect: existing unified diffs keep working unchanged, and a patch whose headers are fiction still applies.

**File lifecycle verbs.** `apply_patch` accepts `*** Add File: <path>`, `*** Delete File: <path>`, and `*** Move File: <from> -> <to>` alongside update hunks, so a refactor that creates, renames and edits is one atomic transaction rather than a patch plus shell commands (§10.6).

### 10.3 `edit_file`: self-verifying counts, enumerated sites, no unbounded or ordinal selectors

> **Landed (`L98.A.1`, `L98.A.2`).** `EditFileArgs` now carries `expected_count: Option<usize>` and neither rejected selector remains. The rationale below is retained because it is the reason the surface looks the way it does.

`EditFileArgs` formerly carried `allow_multiple: bool` and `match_index: Option<usize>`. Both were rejected and have been migrated out:

- **`allow_multiple` is unverifiable at the call site.** The model cannot know how many sites it will hit, so over-replacement is silent — the mechanism by which a rename sweep rewrites a golden fixture's strings while leaving its recorded ids stale.
- **`match_index` is the least stable anchor available.** Any edit above the target renumbers it, so an ordinal is wrong the moment the file moves under it.

**Replacement: `expected_count: Option<usize>`.** `None` keeps must-be-unique. `Some(n)` replaces exactly `n` occurrences in the file or line window, and otherwise fails naming the actual count. The model declares intent, the tool verifies it, and a wrong belief becomes a loud error instead of a silent multi-site edit. Migration is mechanical: `allow_multiple: true` ⇒ `expected_count: Some(actual)`; `match_index` ⇒ more context in `old_str`, or the existing `start_line`/`end_line` window.

**Enumerate the match sites on any count mismatch.** Today's message gives a count and nothing else (`edit.rs:326-335`), so the model must spend a `file_read` to find out where. Required shape:

```text
old_str occurs 3 times in 'src/lib.rs' (expected 1):
  L42:  return Ok(());
  L118: return Ok(());
  L204: return Ok(());
Disambiguate with more context, start_line/end_line, or expected_count=3.
```

Cap at the first 10 sites then `... and N more`. This is a message change with a larger success-rate effect than any other item in the track, because it converts a dead end into a next-call success with no extra round trip.

**Whitespace fallback is asymmetric.** If exact matching fails, retry allowing _trailing_ whitespace differences only. Indentation is semantic in Python, YAML and Rust formatting, and must never be relaxed.

### 10.4 Write preconditions, overwrite guard, no-op rejection

`FileWriteArgs` is `{ path, content, append }`, and `expected_hash|content_hash|last_read|if_match|checksum` occur **zero** times across `crates/flm-agent/src`. One `file_write` silently destroys a concurrent writer's work and reports success.

1. **`expected_sha256: Option<String>` on `file_write`, `edit_file`, `apply_patch`.** When supplied, hash current content first and abort with `Conflict` naming the drift. This is also what makes a retry after an ambiguous timeout idempotent: the second attempt sees the new hash and declines instead of double-applying.
2. **Read-before-write for existing files.** The sandbox records the last content hash observed per `(run_id, path)` from `file_read`/`search_files`. Writing to an existing file this run has never read is refused, naming the required read. Creating a new file is unrestricted.
3. **`overwrite: bool` (default `false`) on `FileWriteArgs`.** Truncating existing content must be stated. The default becomes create-or-append, never silent truncation.
4. **No-op rejection.** A call whose result is byte-identical to current content — including `new_str == old_str` and an already-applied patch — returns an error. Success with an empty diff is indistinguishable from work not done, and is the shape every fabricated progress report takes.

### 10.5 Metadata and durability fidelity

`perform_atomic_write` (`fs/edit.rs:80-163`) creates a temp file with `create_new(true).write(true)` plus `O_NOFOLLOW`, writes, `sync_data()`, and renames over the target. Three fidelity defects follow from that sequence:

1. **Mode bits are destroyed.** The temp file is born at default mode (`0666 & !umask`), so renaming it over a `0755` file silently makes it non-executable. Every agent edit to `scripts/*.py`, `*.sh`, or any hook breaks the file's executability with no diagnostic. Fix: stat the target first and `set_permissions` on the temp file before the rename; preserve ownership where permitted, and preserve extended attributes where the platform supports it.
2. **The rename is not durable.** `sync_data()` flushes the temp file's contents but nothing fsyncs the _parent directory_, so a crash can leave the directory entry pointing at neither version. Fix: open the parent and `sync_all()` after the rename.
3. **Encoding and line endings must round-trip.** Detect the dominant line ending on read and re-emit it; represent a missing trailing newline explicitly (`\ No newline at end of file`) rather than adding one; preserve a UTF-8 BOM if present; and reject binary or non-UTF-8 files with a clear typed error instead of a generic read failure. A silent CRLF→LF normalisation rewrites every line of the file in the next diff, which destroys review signal.

Rename-over-file also breaks hardlinks; that is accepted, and stated here so it is not rediscovered as a bug.

### 10.6 Destructive operations need a tool, not a shell

There is no delete, rename, or copy tool. An agent that must remove or move a file reaches for `shell rm`/`mv`, which bypasses `FsSandbox` resolution, the `begin_tool_step` VCS checkpoint, post-write verification, and the diff receipt — and is unavailable at all when `shell` is denied, which is the default on mobile and in untrusted runners.

`fs_delete` and `fs_move` close this. Both resolve through the sandbox, both are checkpointed, and both carry the §10.4 precondition. Deletion requires `expected_sha256` or an explicit `confirm: true`, refuses directories unless `recursive: true`, and is classified `Permission::Dangerous` so it routes through the approval broker. `apply_patch`'s `*** Delete File:` / `*** Move File:` verbs share this implementation rather than duplicating it.

### 10.7 One receipt type, bounded

`EditFileResult`, `FileWriteResult` and `ApplyPatchResult` each carry their own near-identical `path`/`bytes_written`/`status`/`unified_diff`/`lines_added`/`lines_removed`/`visualization`. Three structs describing one concept is a DRY violation that guarantees they drift; collapse them into a single `EditReceipt` that every editing tool returns, with tool-specific detail in one typed sub-field.

**The diff in that receipt is bounded.** `unified_diff` is currently an unbounded `String` handed straight back to the model: a thousand-line edit returns a thousand-line diff into the context window, which is how a single successful edit evicts the plan that motivated it. Truncate to a line budget, keep the head and tail hunks, and state what was elided (`… 412 lines elided; 3 of 19 hunks shown`). Full text stays reachable through the observation store, and the `DiffViewerCard` UI renders it in full because the UI is not the context window.

### 10.8 Python `open()` routes through the suspension path

The `monty` bridge's security model is that every effect suspends the VM (`RunProgress::FunctionCall`) and re-enters through `ToolRegistry` → `Policy::decide_with_taint` → `PermissionBroker`. That is what makes intra-script taint work: a script that calls `http_fetch` flips `network_tainted`, and every later write is re-adjudicated.

A virtual `open()` talking straight to `FsSandbox` would sit outside that path — no policy decision, no approval prompt, no taint propagation — letting a script fetch a URL and write the response with no `Dangerous` check. That is privilege escalation, not convenience.

- `NameLookup("open")` resolves to a host function; calling it suspends the VM exactly like any tool call.
- Reads adjudicate as `file_read` (`ReadLocal`); buffered write-on-close adjudicates as `file_write`/`edit_file` (`WriteLocal`) at `__exit__`/`flush`, inheriting live taint and honouring `ApprovalGrantScope::AbortScript`.
- It reuses `perform_atomic_write`, so there is exactly one write implementation and §10.5's fidelity rules apply automatically.
- Every `open` write appears in `PythonToolResult.tool_calls`, so an agent cannot mutate the tree invisibly from inside a script.
- Policy failure raises a Python exception. There is no degrade to a direct filesystem call.
- `replace_file_content(path, target, replacement, count=None)` is provided on the same path, sharing §10.3's `expected_count` semantics, so multi-megabyte edits never marshal whole files through the 64 KiB `TOOL_RESULT_MAX_BYTES` boundary.

### 10.9 Tool economy: the selection rule is part of the design

The surface is now `file_read`, `search_files`, `list_dir`, `edit_file`, `apply_patch`, `file_write`, `fs_delete`, `fs_move`, `python`, and `shell`. Overlapping capability makes models dither and costs context in every system prompt, so each description states when it is right **and names its alternative**:

| Situation                                            | Tool                             |
| ---------------------------------------------------- | -------------------------------- |
| One substring, known unique                          | `edit_file`                      |
| Several sites in a file, or coordinated across files | `apply_patch`                    |
| New file, or full regeneration of a small file       | `file_write` (`overwrite: true`) |
| Remove or rename                                     | `fs_delete` / `fs_move`          |
| Edit requires computation (parse, regex sweep, AST)  | `python`                         |
| Editing files                                        | never `shell`                    |

The canonical loop is `search_files` (gives paths and line numbers) → `file_read` with `start_line`/`end_line`/`numbered` (gives verified coordinates and content) → `edit_file` or `apply_patch` (consumes them). The tools are designed to compose in that order.

`sed` is excluded on merit: GNU and BSD `-i` are incompatible, multi-line replacement needs hold-space constructs models reliably mangle, and it bypasses `verify_post_write`, the VCS checkpoint, and the receipt.

### 10.10 Ordering and concurrency within a turn

`ToolExecutor::partition_waves` parallelises consecutive `Pure`/`ReadOnly` calls. Editing tools are `WriteLocal` and are therefore never placed in a parallel wave — but the rule must be explicit rather than incidental, because two edits to one file in a single wave would race and the later would silently win:

1. Write-classified tools execute sequentially, in model-emitted order.
2. A write to path `P` flushes any in-flight reads of `P`, and a subsequent read observes the write.
3. Two writes to the same path in one turn are serialised, and the second evaluates its §10.4 precondition against the first's result — so a stale `expected_sha256` in the second call fails, as it should.

### 10.11 Every edit is a checkpoint

`FsSandbox` already opens a VCS step per edit (`begin_tool_step`). Made normative: every mutating call — including each `apply_patch` transaction as **one** checkpoint spanning all its files, and every Python `open()` write — produces a revert handle surfaced to the user as `/undo`. A rejected patch produces no checkpoint, because it produced no change. This is the backstop that makes the rest of the section recoverable rather than merely careful.

### 10.12 Verification

- **Grammar fuzzing.** The patch parser is a hand-written parser for an adversarial text format fed directly from model output — the canonical LibAFL target. Drive it with a Nautilus context-free grammar over the format: malformed and truncated hunks, absent and absurd headers, overlapping and duplicate hunks, mixed CRLF/LF, non-UTF-8 bytes, `../` escapes, and Add/Delete/Move verbs. Assert zero panics, zero sandbox escapes, and **zero partial application** on any rejected patch.
- **Differential round-trip.** For a corpus of real file pairs, generate a unified diff, apply it through `apply_patch`, and assert byte equality with the target — including mode bits, line endings and final-newline state. Then re-run with every numeric hunk header corrupted, and assert the same byte-identical result, which is the executable statement of §10.2.
- **Property: no silent success.** For every editing tool, a call that changes nothing must error, and a call that errors must leave the tree byte-identical (`git status --porcelain <path>` empty). These two properties together are what make an agent's edit reports trustworthy.

---

## 11. Closed-Loop Post-Edit Formatter + LSP Diagnostics, Fuzzy Edit Cascade, & Doom-Loop Guard (`Track L130`)

Full specification in [`opencode_parity_and_ux_optimality.md`](opencode_parity_and_ux_optimality.md) §2:

1. **In-Tool Post-Edit Formatter & LSP Diagnostics (`crates/flm-agent/src/hooks.rs`)**:
   - `EditFileTool` (`crates/flm-agent/src/tools/fs/edit.rs`), `WriteFileTool` (`crates/flm-agent/src/tools/fs/write.rs`), and `ApplyPatchTool` (`crates/flm-agent/src/tools/fs/patch/mod.rs`) invoke `PostEditPipeline` before returning `ToolOutput`.
   - When a language formatter reformats the file on disk, `FileAccessLedger` (`crates/flm-agent/src/tools/fs/ledger/mod.rs`) updates the recorded SHA-256 so subsequent edits in the same turn never trip a false stale-read error.
   - Any compiler or linter errors returned by `LspDiagnosticsTool` (`crates/flm-agent/src/tools/introspection.rs`) are appended to the tool output inside `<diagnostics file="...">...</diagnostics>` tags so the model repairs errors immediately in the next step.
2. **9-Strategy Fuzzy Replacement Cascade & `multiedit` (`crates/flm-agent/src/tools/fs/edit.rs` & `crates/flm-agent/src/tools/fs/patch/fuzzy.rs`)**:
   - `edit_file` evaluates 9 ordered replacement strategies (exact, line-trimmed, block-anchor + Levenshtein, whitespace-normalized, indentation-flexible, escape-normalized, trimmed-boundary, context-aware, and multi-occurrence) and records which strategy matched in `EditReceipt`.
   - `multiedit` applies an ordered slice of `{ old_string, new_string, replace_all }` edits to a single file atomically in memory before writing once and running post-edit formatting and diagnostics once.
3. **Doom-Loop Detection (`crates/flm-agent/src/agent_loop/loop_detector.rs` & `crates/flm-agent/src/security/hardening/mod.rs`)**:
   - Tracks the last `DOOM_LOOP_THRESHOLD = 3` tool calls by `(tool_name, canonical_args_sha256)`. On three consecutive identical calls, the loop halts automatic execution and requests explicit user confirmation (`Decision::AskUser`) with a steering prompt.
