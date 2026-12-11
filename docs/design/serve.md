# Server Backend

## 16. `flm-serve` — the desktop / server backend

### 16.0 Ownership, register and reading order

**This document is normative design.** It says what `flm-serve` must do. It is not a description of what
the binary does today. Where the two differ, the difference is marked in place.

| Document                               | Answers                                                                                                                              |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| **this file**                          | Why the serve layer is shaped this way; the rules an implementation must satisfy                                                     |
| `docs/serving.md`                      | What a client actually gets today: per-endpoint schemas, which request fields are honoured and which are ignored, exact error bodies |
| `docs/security_model.md`               | Threat model, trust boundaries, open security findings (SEC-F1…F4), exploit-test register                                            |
| `docs/runtime.md`                      | `flm-runtime` session lifecycle, admission, cancellation, fairness                                                                   |
| `docs/design/prefix_cache.md`          | Prefix-cache on-disk format and scoping                                                                                              |
| `docs/design/engineering_standards.md` | Toolchain, lints, clean-coding rules, testing environment, CI matrix and the prompt-text-is-data rule (§13.1–§13.9)                  |

**Marker vocabulary used throughout this file:**

| Marker | Meaning                                                                           |
| ------ | --------------------------------------------------------------------------------- |
| ✅     | Implemented, with a named test                                                    |
| ⚠️     | Implemented, but diverges from the rule stated here — divergence described inline |
| ⏳     | **[Specified]** — designed here, not implemented                                  |
| ❌     | Deliberately refused; the refusal itself is the contract                          |

> [!IMPORTANT]
> Two structural defects in the current implementation are described normatively in this file and are
> tracked as open findings in `docs/security_model.md`:
> **SEC-F1** (§16.7.1) — the rate limiter keys on a client-controlled value and can be bypassed;
> **SEC-F2** (§16.7.2) — the auth exemption decision re-parses the URI instead of using the matched
> route. Do not implement anything in §16.7 without reading those two subsections first.

### 16.1 Goals

1. **Drop-in compatibility.** Open WebUI, LM Studio clients, Continue, Zed, Aider, `ollama run`, the OpenAI
   Python/JS SDKs and plain `curl` must all work against `flm serve` with no ferrisLM-specific code.
2. **One process, many sessions**, with honest admission control instead of silent queue growth.
3. **Cancellation is a first-class path**, not a leak. A disconnected client frees its slot within one token
   boundary.
4. **Secure by default on a laptop** (§16.7), and _safe to expose deliberately_ behind an explicit flag.
5. **Reusable as a client** (`RemoteBackend`, §15.2), so the app and the server share one protocol.

### 16.2 Surface

`/v1` — **OpenAI**:

| Endpoint                                                   | Support  | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ---------------------------------------------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /v1/models`, `GET /v1/models/{id}`                    | ✅       | One entry per loaded model directory; `owned_by: "flm"`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `POST /v1/chat/completions`                                | ✅       | Streaming and non-streaming both work. Honoured: `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, `seed`, `temperature`, `top_p`, `top_k`, `max_tokens`, `stop`, `stream_options` (`include_usage`), `frequency_penalty`, `presence_penalty`, `repeat_penalty`, `repeat_last_n`, `min_p`, `typical_p`, `top_n_sigma`, `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers`, `xtc_probability`, `xtc_threshold`, `mirostat`, `mirostat_tau`, `mirostat_eta`, `samplers`, `n_probs`. See §16.2.1 and `docs/serving.md` §5 for the exact per-field table. |
| `POST /v1/completions`                                     | ✅       | Legacy text completion; no chat template applied. `model` **is** validated here (404 on unknown, `crates/flm-serve/src/api/completion_validate.rs:53-59`). Honours the full sampler chain (`temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `top_n_sigma`, `dry_*`, `xtc_*`, `mirostat*`, `samplers`, `n_probs`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`) and rejects out-of-range values with `400 Bad Request` naming the invalid field (§16.2.1).                                                                                                        |
| `POST /v1/embeddings`                                      | ✅       | Mean-pooled normalized hidden-state embeddings (`dimensions` optional; defaults to model hidden size)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `POST /v1/responses`                                       | ✅       | OpenAI Responses API (`crates/flm-serve/src/router.rs`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `n > 1`, `best_of`, `logit_bias` over the full 157 k vocab | ❌ `400` | `n>1` multiplies KV _and_ expert residency; refuse rather than degrade silently. Implemented for `n>1` (`crates/flm-serve/src/api/prep.rs:122`) and non-empty `logit_bias` (`prep.rs:125`); `best_of` is not a field on the DTO and is therefore ignored, not refused — see §16.2.1                                                                                                                                                                                                                                                                                                                                  |

#### 16.2.1 Unknown and unsupported fields — the normative rule

The three failure modes a client can suffer are _refused_, _honoured_ and _silently dropped_. Only the
third is unacceptable, because the client cannot detect it: it asked for `stop: ["\n\n"]`, got a 200, and
has no way to learn the sequence was never applied.

**Rule.** Every request DTO in `crates/flm-serve/src/api/` must fall into exactly one of:

1. **Honoured** — the field is declared, parsed, and reaches the sampler or the prompt.
2. **Refused** — the field is declared and rejected with `400` and an error message naming the field.
3. **Declared-and-ignored** — the field is declared, accepted, and the response carries a warning the
   client can read. For OpenAI compatibility the warning goes in a `flm_warnings: ["..."]` extension
   member on the response object, which OpenAI SDKs ignore and diagnostic clients can surface.

There is no fourth option. In particular, **omitting the field from the DTO is not a way to support it**:
`serde` silently discards unknown members unless `#[serde(deny_unknown_fields)]` set, and it is not set
on `ChatCompletionRequest` (`crates/flm-serve/src/api/dto.rs:75-127`). That is the mechanism by which
`stop` is currently dropped.

**Why not `deny_unknown_fields` everywhere?** Because OpenAI clients legitimately send members ferrisLM
has no opinion about, and rejecting them breaks drop-in compatibility (§16.1 goal 1). The rule above
keeps compatibility while making the drop visible.

**Acceptance test [Specified]:** `test_unsupported_fields_are_declared_not_dropped` — for each of `stop`,
`logprobs`, `stream_options`, `frequency_penalty`, `presence_penalty`, `echo`, `best_of`, `user`, post a
chat completion carrying that field and assert the response either honours it, returns `400` naming it,
or contains a `flm_warnings` entry naming it. Assert that no field produces a `200` with neither effect
nor warning.

**Extended Sampler Chain Field Table (`L140.C.4`):** Every HTTP completion/chat surface (`POST /completion`, `POST /v1/completions`, `POST /v1/chat/completions`, `POST /api/generate`, `POST /api/chat`) parses the full sampler chain into `flm_common::sampling::SamplingParams` via `apply_extended_sampler_fields` (`crates/flm-serve/src/api/completion_validate.rs`) and threads it into `RuntimeBackend` (`crates/flm-serve/src/inference/sampler_exec.rs`), rejecting out-of-range values with `400 Bad Request` naming the invalid field:

| Wire Field (`OpenAI` / `llama.cpp` / `Ollama options.*`) | `SamplingParams` Target (`flm_common::sampling`) | Valid Domain (`400 Bad Request` on violation)                                                                                                                                                |
| :------------------------------------------------------- | :----------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `min_p`                                                  | `min_p: Option<f32>`                             | Finite `f32` in `[0.0, 1.0]` (`> 0.0` active)                                                                                                                                                |
| `typical_p`                                              | `typical_p: Option<f32>`                         | Finite `f32` in `(0.0, 1.0]` (`< 1.0` active)                                                                                                                                                |
| `top_n_sigma`                                            | `top_n_sigma: Option<f32>`                       | Finite `f32 > 0.0` (or `<= 0.0` disabled when `top_n_sigma` is omitted)                                                                                                                      |
| `dry_multiplier`                                         | `dry.as_mut().multiplier`                        | Finite `f32 >= 0.0`                                                                                                                                                                          |
| `dry_base`                                               | `dry.as_mut().base`                              | Finite `f32 >= 1.0`                                                                                                                                                                          |
| `dry_allowed_length`                                     | `dry.as_mut().allowed_length`                    | Integer `>= 1`                                                                                                                                                                               |
| `dry_penalty_last_n`                                     | `dry.as_mut().penalty_last_n`                    | Integer `>= -1` (`-1` = full context window)                                                                                                                                                 |
| `dry_sequence_breakers`                                  | `dry.as_mut().sequence_breaker_tokens`           | Array of token IDs (`u32`) or non-empty strings encoded via backend tokenizer                                                                                                                |
| `xtc_probability`                                        | `xtc.as_mut().probability`                       | Finite `f32` in `[0.0, 1.0]`                                                                                                                                                                 |
| `xtc_threshold`                                          | `xtc.as_mut().threshold`                         | Finite `f32` in `(0.0, 0.5]`                                                                                                                                                                 |
| `mirostat`                                               | `mirostat_v2: Option<MirostatV2Params>`          | `0` (disabled) or `2` (Mirostat v2); `1` or other values refused with `400`                                                                                                                  |
| `mirostat_tau`                                           | `mirostat_v2.as_mut().tau`                       | Finite `f32 > 0.0`                                                                                                                                                                           |
| `mirostat_eta`                                           | `mirostat_v2.as_mut().eta`                       | Finite `f32 > 0.0`                                                                                                                                                                           |
| `samplers`                                               | `sampler_chain: Vec<SamplerStage>`               | Non-empty list of stage names (`penalties`, `dry`, `top_n_sigma`, `top_k`, `typical_p`/`typical`, `top_p`, `min_p`, `xtc`, `temperature`/`temp`, `mirostat_v2`/`mirostat`, `dist`/`softmax`) |
| `n_probs`                                                | `n_probs: usize`                                 | Integer in `0..=1024` (populates top-`K` post-chain `SampleOutput::top_probs` / `completion_probabilities`)                                                                                  |
| `repeat_penalty`                                         | `repetition_penalty: f32`                        | Finite `f32 > 0.0`                                                                                                                                                                           |
| `repeat_last_n`                                          | `penalty_last_n: usize`                          | Integer `>= -1` (`-1` maps to full context `usize::MAX`, `0` disables repetition window)                                                                                                     |
| `presence_penalty` / `frequency_penalty`                 | `presence_penalty` / `frequency_penalty`         | Finite `f32` in `[-2.0, 2.0]`                                                                                                                                                                |

`/api` — **Ollama-compatible** (NDJSON streaming, not SSE): `GET /api/tags` · `POST /api/show` ·
`POST /api/chat` · `POST /api/generate` · `GET /api/version`. `POST /api/pull` is **stubbed to an error**:
ferrisLM models come from `flm fetch` / `flm repack`, and downloading 4.6 GB because a client asked is not
acceptable behaviour.

`/` — **`llama.cpp`-server subset**: `GET /health` · `GET /props` · `POST /tokenize` · `POST /detokenize` ·
`POST /completion` · `GET /slots`. This is what buys the long tail of existing tooling nearly free.

**ferrisLM-native**:

| Endpoint                      | Purpose                                                                                                                                                                                                                                                                                                                    |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /ws/v1/chat` (WebSocket) | The full `ChatEvent` protocol (§18.3): tool-approval round-trips, the reasoning channel, stats frames, mid-turn steering. What the Flutter app uses when remote. ⚠️ The current implementation does not render the client's `input` into the prompt and does not honour its sampling parameters — see `docs/serving.md` §9 |
| `GET /v1/flm/stats` (SSE)     | `StatsFrame` stream for the nerd panel (§19.7). ✅ Streams live `StatsFrame` telemetry counters (`crates/flm-serve/src/api/flm.rs`)                                                                                                                                                                                        |
| `GET /metrics`                | Prometheus text format. The authoritative metric names are the constants in `crates/flm-serve/src/names/metrics.rs`                                                                                                                                                                                                        |
| `GET /healthz`, `GET /readyz` | Liveness vs "model loaded and a slot is free"                                                                                                                                                                                                                                                                              |
| `GET /v1/flm/capabilities`    | `BackendCaps` plus the device/feature report — the same data as the startup banner                                                                                                                                                                                                                                         |

> **Operational parity.** Prompt-cache chunk reuse, context checkpoints, `llama-server`-compatible metrics and `timings`, Ollama busy semantics and `keep_alive`, and the `OLLAMA_*` environment import are specified in [`llama_cpp_parity_ecosystem.md`](llama_cpp_parity_ecosystem.md) §7 (`Track L145`).

### 16.3 Transport and streaming

- **`axum` + `tokio` + `tower-http`**, replacing the hand-rolled server. The justification is not taste: we
  need SSE with keep-alive, HTTP/1.1 chunked framing, cancellation-on-disconnect, body-size and timeout
  layers, CORS and graceful shutdown. Each of those is a known-subtle thing to write by hand, and three of
  them are security controls.
- **SSE framing**: `data: {chunk}\n\n`, a keepalive comment every `DEFAULT_SSE_KEEPALIVE_SECS` = **15 s**
  (`crates/flm-serve/src/config/defaults.rs:62`) so proxies do not time the stream out, and a terminal
  `data: [DONE]\n\n`. ✅ **Usage-only final SSE chunk implemented (`L80.I.2`).** When `stream_options.include_usage == true`, `stream_chat_completion` emits the OpenAI-conformant final usage chunk (`choices: []`, populated `usage`) immediately before `data: [DONE]\n\n`, verified by `test_sse_emits_usage_chunk_when_include_usage_requested`.
- **Disconnect & Timeout → Immediate Full-Lifecycle Cancellation**:
  1. _Request Future Drop_: When a client disconnects (browser tab closed, curl aborted, network drop) or
     an HTTP idle/read timeout triggers, the Axum/Hyper stream future is dropped.
  2. _Immediate Prefill Queue Pruning_: A `CancelOnDrop` guard fires the request's atomic cancellation flag.
     If the request is waiting in the prefill admission queue, it is **immediately pruned / dequeued**
     (`Runtime::cancel_queued_request`), ensuring it never acquires a GPU prefill slot or allocates session state.
  3. _In-Flight Prefill Abort_: During chunked prefill, the engine observes cancellation at chunk boundaries
     ($\le 256$ tokens) and aborts immediately, releasing reserved KV blocks and rolling back state.
  4. _In-Flight Decode Abort_: The decode callback observes cancellation at the next token boundary
     ($\le 1$ token, `chat_stream.rs:229-237`), releasing the session lease, slot pins, and temporary buffers.
  5. _Zero Leaks_: In-flight counters (`in_flight.fetch_sub(1)`) decrement cleanly; no orphaned `SessionId`
     or KDA recurrent states remain pinned. Verified by `test_disconnect_cancels_chat_stream_within_one_token`,
     `test_disconnect_cancels_completions_stream`, and `test_disconnect_prunes_prefill_queue_immediately`.
- **Continuous, Transparent User Feedback at All Stages**:
  The client and user are never left in an uncommunicative state. The streaming pipeline emits structured events:
  - _Queue Wait_: Upon admission, `TokenEvent::Accepted { queue_pos, estimated_wait_ms }` is emitted. For SSE,
    an initial `event: queue_status` or keepalive comment with queue position is sent so UIs show live progress
    (e.g., `Waiting in prefill queue (position 2 of 4)...`).
  - _Prefill Progress_: When prefill begins, `TokenEvent::PrefillStarted { total_tokens }` is sent. During long
    agentic prompts (tool schemas, large context), chunked prefill emits `TokenEvent::PrefillProgress { prefilled_tokens, total_tokens, pct }`.
    When prefill finishes, `TokenEvent::Prefilled { prompt_tokens, ttft_ms }` delivers TTFT telemetry.
  - _Decode & Reasoning_: Real-time `TokenEvent::Delta` / `TokenEvent::Reasoning` (<think> blocks), with periodic
    10 Hz `TokenEvent::Stats(StatsFrame)` containing live tok/s and memory usage.
  - _Completion_: `TokenEvent::Done { finish_reason, usage }` or explicit `FinishReason::Cancelled` on disconnect.
- **UTF-8 safety**: BPE tokens split multi-byte codepoints. The detokeniser keeps a partial-byte buffer and
  emits only complete codepoints, so a `Delta` is never invalid UTF-8. Shared with §19.4.

### 16.4 Scheduling: `flm-runtime`

```rust
pub struct Runtime { /* queue, sessions, worker JoinHandle, metrics */ }
pub struct RuntimeOptions {
    pub max_sessions: Option<usize>,// optional cap; None = arbitrary/infinite sessions via tiering
    pub max_active_prefill_slots: usize, // concurrent prefill execution slots (default 1-2)
    pub max_queue_depth: usize,     // admission queue capacity (default 128); beyond this: 429 + Retry-After
    pub scheduling: Scheduling,     // Exclusive | RoundRobin { quantum_tokens: u32 }
    pub session_idle_ttl: Duration,
    pub stats_hz: u32,
    pub prefix_cache: PrefixCacheOptions,   // reuse policy, scope and anchors — §16.4.7
}
```

- **Arbitrary / "Infinite" sessions with Gated Admission**: Sessions are logically unbounded. The runtime
  supports an arbitrary number of sessions without arbitrary failures. Physical execution limits are enforced
  at the **execution boundaries**: active sessions occupy a **prefill slot** and a **decode time-slice**, while
  idle or waiting sessions reside in tiered storage (Hot → Warm `bf16` RAM → Cold disk). If all prefill slots
  are occupied, incoming sessions **queue for an available prefill slot** rather than being rejected.
- **v1 is `Scheduling::Exclusive`**: one generation at a time, the rest queue with a position reported in
  `TokenEvent::Accepted { queue_pos }` and live SSE status updates. This is not laziness — see the warning.
- **v2 is `RoundRobin`**: time-slicing at a quantum of N tokens per session. Each session owns its
  KV/recurrent state; only the weights are shared.
- **Continuous batching remains out of scope** (§1.3). Decode here is memory-bound and expert-streamed; the
  batch dimension buys FLOP efficiency we do not need at a residency cost we cannot afford. That exclusion is
  about the _general_ mechanism: §16.4.8 defines the concurrency ladder that gets multi-agent throughput from
  scheduling instead, and names the one narrow batched-decode exception together with the preconditions that
  gate it.

> [!WARNING]
> **Concurrent sessions fight over expert residency.** Two chats on different topics select different top-8
> experts per layer. With a slot pool sized for one stream, round-robin turns a ~70 % LRU hit rate into
> thrash and _both_ sessions end up slower than running them back to back. `RoundRobin` therefore ships
> only with (a) a residency-aware admission rule — refuse to interleave when
> `slots_free < layers × topk × safety` — and (b) an L10 benchmark showing aggregate throughput actually
> improves. Until then, `Exclusive` is the honest default.

- **Prefix caching**: sessions are keyed by a rolling hash of the prompt token prefix, so a follow-up turn
  re-uses the KV/recurrent state instead of re-prefilling. This is the largest TTFT win available, and it is
  at zero numerical risk **only when the new prompt extends the cached history exactly** — a partial match
  that stops _inside_ the cached history silently corrupts the KDA recurrence. §16.4.7 states the invariant,
  the scoping rules and the anchor mechanism; it is a correctness specification, not an optimisation note.
  Clients may pin a session with the `x-flm-session` header; the OpenAI path infers it from the prefix hash
  **within the caller's scope**. Reuse only ever fires if session identity is actually plumbed from the chat
  and agent layers down to the runtime — an unpinned request that falls back to a per-turn session ID makes
  the whole mechanism dead code. Eviction from the hot tier is LRU under available memory, and the **KDA recurrent state**
  (18 × 16 × 128 × 128 f32, fixed per §8.3) dominates the per-session cost — demoted to warm `bf16` host RAM (9 MB)
  or cold disk storage rather than discarded.

#### 16.4.1 The agentic workload is not the chat workload

Everything above is tuned for chat: one user, one long answer, optimise tok/s. An agent loop (§17.3) has a
different shape, and scheduling for the wrong one leaves most of the throughput on the floor.

| Property            | Chat                    | Agentic                                                                                            |
| ------------------- | ----------------------- | -------------------------------------------------------------------------------------------------- |
| Generation length   | one long answer         | many short bursts — tool-call arguments are tens of tokens                                         |
| Duty cycle          | model busy continuously | **model idle during `Execute`** — filesystem, HTTP, sandbox: milliseconds to seconds               |
| Prompt prefix       | varies per user         | **near-identical across every step and every session** — same system block, same `tools[]` schemas |
| Concurrency         | 1–2 sessions            | many shallow sessions plus durable background tasks (§17.5)                                        |
| What the user feels | TTFT, then tok/s        | **wall clock of the whole loop** — a 200 ms stall per step, times `max_steps` (8)                  |

The consequence is that the headline metric for this track is **loop steps per second**, not decode tok/s.
A scheduler that optimises tok/s in isolation can make the agent slower, by refusing to use the idle time
that dominates the loop.

#### 16.4.2 Residency-affinity scheduling

A dense engine schedules for FLOPs and KV pressure. Here the scarce resource is the **64-slot × 1.266 MiB
expert pool** (§2.8) and the ~2 GB/s path feeding it, so the scheduler's job is different:

> **Co-schedule requests whose expert working sets overlap. Serialise the ones that do not.**

- Each session carries a rolling **residency signature**: a per-layer bitset of the experts it touched in
  the last _W_ tokens. That is 23 layers × 128 bits = **368 B per session** — nothing beside the 18 MiB of
  recurrent state it rides along with.
- Admission and queue ordering then maximise overlap — Jaccard `|A ∩ B| / |A ∪ B|` against the sessions
  already resident — subject to the existing `slots_free` rule from the §16.4 warning.
- **Agentic workloads are unusually favourable here.** Sessions that share a system block and tool schemas
  share their early-layer routing almost exactly; the divergence is concentrated in the later layers and in
  the task-specific tail. This is the same property that makes `n > 1` cheaper than general batching.
- The degenerate case — all signatures disjoint — reduces to `Exclusive`, i.e. today's behaviour. With a
  conservative `min_jaccard` this policy cannot be _worse_ than v1, which is what makes it safe to ship
  behind a threshold.

> [!WARNING]
> **The overlap distribution on real agent traces is unknown.** Everything above is a hypothesis with a
> plausible mechanism, not a measured result. The expert hit-rate figure it builds on (~70 %) is itself
> simulated, not measured (TODO L10.6). No affinity policy ships before L13.6 and L10.6 produce real traces,
> and the default stays `Exclusive` until a benchmark shows aggregate improvement.

#### 16.4.3 The tool gap is free scheduling time

During `Execute` in §17.3 the model does nothing at all. For a filesystem tool that is milliseconds; for an
HTTP tool or a sandboxed command, seconds. Under `Exclusive` the GPU idles through all of it — and in an
8-step loop, that idle time can exceed the time spent generating.

The runtime therefore learns about the gap instead of inferring it: the agent signals a yield across the
seam (`Yielded { expected_idle: Option<Duration> }`) when it dispatches a tool. During the gap the runtime
may:

1. **Run the next queued session** — real concurrency with no batching and no residency conflict, because
   the yielding session is not competing for slots while it waits.
2. **Prefetch the yielding session back to warm** using the prerouter's predicted expert set (§6.7), so
   resumption does not pay a cold-start penalty.
3. **Rematerialise a spilled session** (§16.4.4) at zero user-visible cost.
4. **Idle down** on battery, rather than spin — see §16.4.5.

This is the largest agentic throughput win available to this architecture, and unlike batching it requires
no change to the kernels, no batch dimension, and no additional expert residency.

**Status 2026-09-21 — signalled and protective, not yet filling.** The signal reaches the worker; none of
the four actions above happen. The wired path is:

```text
flm-chat/src/turn/turn_exec/turn_exec_tail.rs:392  backend.create_yield_handler(session_id) → on_yield(Yielded { expected_idle })
flm-runtime/src/backend/mod.rs:793                 YieldRequest::new(session_id, expected_idle)
flm-runtime/src/runtime.rs:238                     WorkerCommand::YieldSlot { req }
flm-runtime/src/worker/mod.rs:116,151              SessionRegistry::register_yield(&session_id, expected_idle)
flm-runtime/src/session/registry/mod.rs:356-360    entry.is_yielding = true; entry.yield_until = now + idle
```

Those two fields **are** read — `SessionEntry::is_protected` (`session/entry.rs:114-129`) shields a yielding
session from LRU/TTL eviction for the idle window, and `worker/prepare/mod.rs:307,416` clears the flag on
resume. That is action 0, not actions 1–4: nothing dequeues the next session, nothing triggers a prerouter
prefetch, nothing rematerialises a cold session. `ToolGapTracker`, the type this subsection once read as if
it were the mechanism, had **zero readers** and was **deleted on 2026-09-22** under `L83.D.6`
(`rg -rn 'ToolGapTracker' crates/` → 0 hits).

**Normative rules.**

1. Rung 1 (§16.4.8) is "shipped" only when the `YieldSlot` arm **schedules other work**. Until then the
   ladder row must read _signalled_, and no throughput claim may be attributed to the tool gap.
2. There is exactly one source of truth for "is this session yielding", and it is the `SessionRegistry`.
   `ToolGapTracker` duplicated it in the wrong layer and was deleted on 2026-09-22 — see
   [`agentic_loop_optimality.md`](agentic_loop_optimality.md) §7.3. Any reintroduction of a second yield
   owner is a §4 single-source-of-truth violation.
3. Every agent that can dispatch a tool attaches a yield handler. `SubagentSupervisor::spawn_subagent`
   (`crates/flm-agent/src/subagents/subagent/mod.rs:379-395`) does not, and `AgentLoop::with_yield_handler`
   (`crates/flm-agent/src/agent_loop/mod.rs:217`) has one caller and it is a test
   (`crates/flm-agent/tests/test_agent_loop.rs:533`). A gap nobody signals cannot be filled.

**Acceptance criteria.** `rg -rn 'ToolGapTracker' crates/` is empty (met 2026-09-22);
`rg -rn '\.with_yield_handler\(' crates/ -g '!*/tests/*'` is non-empty (anchored on the call, not
the definition at `agent_loop/mod.rs:217`, which is the only non-test hit today); the
`WorkerCommand::YieldSlot` arm in `worker/mod.rs` contains a scheduling call, not only `register_yield` and
a `tracing::debug!`.

#### 16.4.4 Tiered session state — so `max_sessions` is not 3

18 MiB of KDA recurrent state per session, against a ~1.0 GiB target on a 6 GB phone, caps concurrent
sessions in the single digits. Agentic use — several tasks, some of them durable and long-lived (§17.5) —
needs more sessions than that, but not more sessions _resident at once_.

| Tier        | Residence                          | Cost to resume | Notes                                          |
| ----------- | ---------------------------------- | -------------- | ---------------------------------------------- |
| **Hot**     | device/host resident               | none           | bounded by `max_sessions` as today             |
| **Warm**    | host RAM, `bf16` recurrent state   | one copy       | halves 18 MiB → 9 MiB                          |
| **Cold**    | spilled to disk, content-addressed | one read       | what makes durable background tasks affordable |
| **Evicted** | dropped; prefix hash retained      | re-prefill     | always correct, merely slow                    |

Two honest caveats. **Warm demotion is a numerical change**: storing the recurrent state as `bf16` needs a
parity test against the f32 path before it is allowed anywhere near a session that will resume — KDA is a
recurrence, so error compounds across tokens rather than staying local. And **re-prefill is the fallback for
every tier**, which is why the prefix cache (§16.4.7) is load-bearing for this design rather than an
optimisation — and why the anchor checkpoints defined there are what keep an evicted session from costing a
full cold prefill.

#### 16.4.5 Pressure and thermal policy

Mobile is where this track either works or embarrasses itself, and the failure modes are not throughput
failures — they are kills and lies.

- **Memory pressure** (Android `onTrimMemory`, iOS memory warnings): demote tiers hot → warm → cold →
  evicted in LRU order and report the demotion in `StatsFrame`. **Never** let the OS OOM-kill the process
  when a demotion would have saved it.
- **Thermal throttling**: reduce concurrency toward 1 _before_ touching anything user-visible. Sampling
  parameters, context length and tool budgets are the user's settings — silently changing them to hit a
  latency target is the §0 rule 11 failure in a new costume.
- **Foreground/background**: per §17.5 — Android keeps working under a foreground service; iOS cannot submit
  GPU work in the background, so the honest behaviour is to finish the in-flight token, checkpoint to a cold
  tier and resume on foreground.

#### 16.4.6 Configuration

```rust
pub enum Scheduling {
    /// v1 default: one generation at a time.
    Exclusive,
    /// v2, gated: time-slice at a fixed token quantum.
    RoundRobin { quantum_tokens: u32 },
    /// v3, gated: interleave only sessions whose expert working sets overlap.
    ResidencyAffinity {
        quantum_tokens: u32,
        /// Minimum Jaccard overlap of residency signatures before interleaving is allowed.
        min_jaccard: f32,
        max_concurrent: usize,
    },
}

pub struct AgenticOptions {
    /// Use the tool-execution gap to run queued work (§16.4.3).
    pub schedule_in_tool_gap: bool,
    /// Warm/cold demotion thresholds for session state (§16.4.4).
    pub state_tiering: StateTiering,
    /// Pressure and thermal response (§16.4.5).
    pub pressure_policy: PressurePolicy,
}

pub struct PrefixCacheOptions {
    /// Reuse cached session state for extending prompts at all (§16.4.7).
    pub reuse: PrefixReuse,
    /// How a session may be selected: pinned only, or inferred from the prefix hash within a scope.
    pub lookup: PrefixLookup,
    /// Recurrent-state checkpoints per session, taken at message boundaries. `0` disables anchoring.
    pub max_anchors_per_session: usize,
    /// Smallest reuse worth taking — below this, the bookkeeping outweighs the skipped prefill.
    pub min_reused_tokens: TokenCount,
}
```

Ordering is deliberate: **§16.4.3 first** — it is the biggest win, needs no new numerics and no batching —
then §16.4.4, then §16.4.2 last, because affinity scheduling is the only one of the three whose benefit is
still a hypothesis.

#### 16.4.7 Prefix caching: the soundness rules

> [!CAUTION]
> Prefix caching is the only optimisation in this document whose failure mode is a **wrong answer rather than
> a slow one**, and the wrong answer is fluent, plausible and silent. Everything below is a correctness
> requirement with a test attached, not a tuning knob.

**The recurrence cannot be sliced.** The MLA latent KV cache is per-token addressable, so truncating it to
`n` tokens is a length assignment. The **KDA recurrent state is not**: it is an autoregressive accumulator in
which token `t` is folded irreversibly into the hidden state (§8.3), and no operation removes the tail of a
recurrence. Hence:

> **Extension-only invariant.** A cached `SessionState` with token history `H` may serve a prompt `P` **only**
> when `H` is a prefix of `P` — that is, `matched == H.len() && H.len() <= P.len()`. The engine then prefills
> exactly `P[H.len()..]`. Any `matched < H.len()` is a **divergence**, and the only correct responses are a
> cold prefill or a resume from an anchor.

The divergent case is dangerous precisely because it looks like a hit: a longest-common-prefix scan happily
reports a match that stops inside `H`, and reusing it leaves `H[matched..]` baked into the recurrence while
the new tokens are appended to a history they never followed. Nothing asserts, nothing produces a `NaN`, and
the output distribution is quietly wrong. **The reuse decision therefore belongs in the type system** — a
lookup returns _extension_, _divergent_ or _miss_ as distinct variants, so a caller cannot consume a
divergent match by accident (§0 rule 7).

**Anchors generalise reuse past divergence.** Divergence is not an edge case: editing a message, regenerating
a turn, branching a conversation (§18.2) and agent context compaction (§17.6) all rewrite the middle of the
prompt. The principled recovery is a _checkpoint_, not a rollback — the runtime snapshots the recurrent state
at message boundaries, and a divergent prompt resumes from the newest anchor that is still a prefix of it.
Anchors do not bend the invariant; they give it more places to land.

| Property    | Value                                                 | Rationale                                                   |
| ----------- | ----------------------------------------------------- | ----------------------------------------------------------- |
| Granularity | message boundary, never per-token                     | a per-token anchor is 18 MiB per token — absurd             |
| Footprint   | one `SessionState` snapshot per anchor                | rides the §16.4.4 tiers: hot f32, warm `bf16`, cold spilled |
| Count       | bounded by config, LRU within a session               | counts against the same budget that sets `max_sessions`     |
| Lifetime    | dropped with the session; the prefix hash outlives it | an evicted session still knows what it _would_ have matched |

⚠️ Anchors inherit §16.4.4's caveat in full: a `bf16` warm anchor is a **numerical change to a recurrence**
and ships only behind a multi-token resume parity test against the f32 path.

**The hash is an index, never a proof.** `PrefixHash` is FNV-1a/64 — fast dispersal, no collision resistance,
no secret. Its only job is turning an O(sessions × tokens) scan into a lookup. Every hash hit **must** be
confirmed by a token-by-token comparison before state is reused. A design in which a collision returns
another conversation's KV cache is a data-disclosure bug, not a rare glitch.

#### Reuse is scoped, and the scope is part of the key

| Key component              | Why it is in the key                                                                                     |
| -------------------------- | -------------------------------------------------------------------------------------------------------- |
| Token prefix               | the thing being matched                                                                                  |
| Model + config fingerprint | weights, `ModelConfig`, LoRA adapter, quantisation, context length — different numerics, different state |
| Principal scope            | API key, or the single-user loopback scope; **never global**                                             |

> [!CAUTION]
> **An unscoped prefix cache is a cross-tenant leak with a timing oracle attached.** Global longest-prefix
> matching lets one client discover another's prompt by bisecting on TTFT, and a collision-trusting lookup can
> hand over the state itself. Scope by principal, confirm by tokens, and treat `x-flm-session` as a hint
> within a scope rather than as authority to cross one (§16.7).

**Prefix stability is a property of the prompt renderer, not of the cache.** A cache that never sees the same
bytes twice has a 0 % hit rate no matter how good its lookup is, and the agent path — the one §16.4.1 calls
"near-identical across every step and every session" — is where this is easiest to lose:

- Tool schemas render in a **documented deterministic order** with deterministic JSON. Iterating a `HashMap`
  yields a different prompt on every process start, which also makes the agent prompt irreproducible.
- The system block contains **nothing volatile** — no wall-clock timestamp, no run ID, no reordered
  capability list. The clock is a tool (§17.2), not a prefix.
- **Compaction invalidates by construction** (§17.6) and must be treated as divergence, not papered over.

**Observability, because "cached" is a claim.** Reuse is reported or it is not claimed: `cached_tokens` in
the usage object (the OpenAI `prompt_tokens_details` shape), `prefix_reused_tokens` and `prefix_hit_ratio` in
`StatsFrame`, and the resolved session echoed in the `x-flm-session` response header. Per §19.7 none of
this may add a host↔GPU sync — every counter is host-side bookkeeping already on the path.

#### Deferred, deliberately

| Not in v1                                           | Why                                                                                                                                                                    |
| --------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Cross-process / on-disk prefix cache                | the §16.4.4 cold tier already spills sessions; a second persistence path brings its own invalidation rules and its own leak surface, and needs a measured reason first |
| Radix-tree / block-level KV sharing across sessions | it shares _KV blocks_, which the KDA recurrence cannot participate in — it would cover the MLA half of the state only                                                  |
| Trusting a client-supplied hash or token count      | a client may pin a session it owns; it may never assert what the cached content is                                                                                     |

#### 16.4.8 Many agents, one model — the concurrency ladder

> [!NOTE]
> Full specification: [`docs/agent_core.md`](../../docs/agent_core.md) §6–§7 (Track L28). This subsection is the
> normative summary; where the two disagree, `DESIGN.md` wins and `agent_core.md` is fixed in the same PR.

The app, the CLI and the server all run **agent runs**, not bare generations. A run is one agent loop, keyed
by `RunId`, bound to a `(ConversationId, BranchId)` pair and a `ModelRef`. Several runs may be live at once:
two visible conversations, a background task, an orchestrator with sub-agent children.

**Session identity is the load-bearing rule.** `SessionId` is derived from
`(ConversationId, BranchId, ConfigFingerprint)` — never per turn, never per run. §16.4.7's extension-only
invariant makes a branch the only unit whose token history is append-only, so:

- two runs on the **same** branch serialise (one recurrent state);
- two runs on **different** branches are genuinely concurrent;
- `edit_and_branch`, `regenerate` and any model switch allocate a **new** `SessionId`, seeded from the
  parent's nearest anchor at or before the fork point, or cold-prefilled.

A request that reaches the runtime with `session_id: None` opts out of the entire mechanism — registry,
prefix cache and tiering alike — and is a defect, not a default.

##### Session continuity over HTTP — the normative contract

> [!WARNING]
> **Status 2026-09-21: `flm-serve` violates this contract on every turn.** The header is parsed
> (`crates/flm-serve/src/api/chat.rs:37-48`), threaded into `PreparedChat.session_id`
> (`crates/flm-serve/src/api/prep.rs:315,367`) and echoed back
> (`crates/flm-serve/src/api/chat_non_stream.rs:248-262`) — but it is never handed to generation.
> `InferenceBackend::generate_stream` (`crates/flm-serve/src/backend.rs:49-57`) has **no `session_id`
> parameter at all**, and both call sites pass only `(prompt, cfg, max_tokens, seed, greedy, callback)`
> (`crates/flm-serve/src/api/chat_stream/mod.rs:114`, `crates/flm-serve/src/api/chat_non_stream.rs:55`). Every
> HTTP turn is therefore a **cold prefill** while the response advertises a live session, and
> `last_cached_prefix_tokens(prep.session_id)` (`chat_non_stream.rs:256`) reports on a session generation
> never used — so `cached_tokens` and the `prefix_hit_ratio` derived from it are attributable to nothing.

The contract, which the fix must satisfy:

1. **The header reaches generation or it is not honoured.** A parsed `x-flm-session` must arrive at the
   runtime inside the generation request. Adding `session_id: Option<&SessionId>` to
   `InferenceBackend::generate_stream` is the minimal change; a side-channel (thread-local, backend field
   mutated before the call) is forbidden — it re-creates the ambiguity this section exists to remove.
2. **Absent header ⇒ an explicit cold prefill, reported as such.** No synthesised session, no fallback to
   the completion id, no inference of a session from the prompt hash. The response omits `x-flm-session`,
   `prompt_tokens_details.cached_tokens` is absent (not `0`), and the miss is counted.
3. **Echoing a session the engine did not use is forbidden.** The `x-flm-session` response header states
   the session the tokens were _actually generated against_. `resolved_session = prep.session_id.unwrap_or(completion_id)`
   (`chat_non_stream.rs:248-251`) is exactly the forbidden shape: it emits a session-shaped value for a
   stateless turn.
4. **`cached_tokens` is a measurement, not an intention.** It is read from the same session handle the
   engine used, on the same turn. A counter keyed by a session id that never entered generation is a
   fabricated metric under [`agentic_loop_optimality.md`](agentic_loop_optimality.md) §6.7.
5. **Scope still binds** (§16.4.7, §16.7): the header is a hint _within_ a principal + model-fingerprint
   scope, never authority to cross one, and a hash hit is confirmed token-by-token before reuse. Honouring
   the header must not weaken that.

**Acceptance criteria.** `rg -n 'fn generate_stream' -A 8 crates/flm-serve/src/backend.rs` shows a
`session_id` parameter; `rg -n 'unwrap_or\(prep\.completion_id' crates/flm-serve/src/api/` is empty; and a
test asserts that two successive requests carrying the same `x-flm-session` report
`prompt_tokens_details.cached_tokens > 0` on the second, while two requests without the header report the
header absent and `cached_tokens` absent on both.

| Rung | Mechanism                                                                              | Status                                           | Win                                                                                                    |
| ---- | -------------------------------------------------------------------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------ |
| 0    | `Exclusive`                                                                            | shipped, default                                 | baseline                                                                                               |
| 1    | Tool-gap fill (§16.4.3)                                                                | built, unwired                                   | near-linear for N agents at zero residency cost and zero kernel change                                 |
| 2    | Deficit round-robin over token credits, `RunPriority::{Interactive, Background, Bulk}` | `RoundRobin` exists; credits and priority do not | a _testable_ fairness bound instead of a feeling                                                       |
| 3    | Shared prefix, split by state type                                                     | needs page sharing + anchor clone                | MLA latent KV pages are shareable copy-on-write; the KDA recurrent state is **not** and must be cloned |
| 4    | Batched decode with expert-union coalescing (`B = 2..8`)                               | hypothesis, gated                                | amortises dense weight reads and deduplicates overlapping expert selections                            |
| 5    | `ResidencyAffinity` (§16.4.2)                                                          | exists, off                                      | co-schedules streams with overlapping working sets                                                     |

Rung 4 is the §1.3 exception. It may not be scheduled until it is named in §1.3 (done), L13 has produced a
working residency path (expert streaming is at a 0.00 % hit rate today), the `qmv → qgemm`/MLA/KDA-recurrence
kernel work is costed as a programme rather than a module, and L10.6/L13.6 traces show the expert union is
materially smaller than `B × top_k`. The same traces gate rung 5.

Admission is derived, never configured blind:
`max_concurrent_runs = min(config, pressure_derived, thermal_derived, backend_declared)`. Over the limit a
run **queues rather than fails**, and the queue position reported in `TokenEvent::Accepted` must reach the
user instead of being dropped at the agent boundary.

### 16.5 Tool calling and structured output over the wire

- Request `tools[]` (JSON Schema) → `flm-agent`'s `ToolSpec` → rendered into the prompt by the chat
  template (§17.3). The response streams `tool_calls` deltas with a stable `index` per call, and finishes
  with `finish_reason: "tool_calls"`. `parallel_tool_calls: false` forces at most one.
- **In OpenAI mode the server never executes a tool.** The client executes and posts the result back as a
  `role: "tool"` message — that is the protocol. Server-side execution happens only over the WebSocket
  protocol, where there is an approval round-trip and a permission model (§17.2).
- `response_format: {type: "json_schema", strict: true}` → constrained decoding (§17.4). If the backend
  reports `BackendCaps::constrained_decoding == false`, the request is **rejected with 400** rather than
  answered on a best-effort basis. Silent best-effort is how "strict" loses its meaning.

### 16.6 Module layout

```text
crates/flm-serve/src/
├── lib.rs            crate docs and the pub use surface only
├── config.rs         ServeConfig, ServeOptions (every limit and default, no literals elsewhere)
├── names.rs          every route path, header name, SSE field and object tag as a `const &str` (§4)
├── state.rs          AppState { Arc<ChatApp>, Arc<dyn InferenceBackend>, metrics }
├── error.rs          ApiError -> the OpenAI error envelope / problem+json
├── auth.rs           bearer token (constant-time), CORS policy, the loopback rule
├── limits.rs         body/header caps, timeouts, rate limiting, admission -> 429
├── sse.rs            SSE framing + keepalive + [DONE]
├── api/
│   ├── openai/       models.rs, chat.rs, completions.rs, dto.rs
│   ├── ollama.rs     the NDJSON surface
│   ├── llamacpp.rs   /completion, /props, /tokenize, /detokenize, /slots
│   ├── ws.rs         the ChatEvent WebSocket protocol
│   └── flm.rs      stats, capabilities
├── metrics.rs        Prometheus registry + metric-name constants
└── client/           RemoteBackend (feature = "client"), reusing api::*::dto
```

No file exceeds ~300 lines by construction; the DTO modules are the only large ones and they are pure
declarations.

### 16.7 Security posture

> [!CAUTION]
> This is the first component in the repository that accepts input from the network. Every row below is a
> requirement with a test, not advice.

| Control                    | Rule                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Bind address**           | Default `127.0.0.1`. Binding a non-loopback address **without** `--api-key` is a hard startup error unless `--insecure-no-auth` is passed, and it is then logged as a warning                                                                                                                                                                                                                                                                                                                                                                          |
| **Authentication**         | `Authorization: Bearer <key>`, compared in constant time; the key comes from `--api-key-file` or `FLM_API_KEY`, never from an argv that lands in shell history and `ps`                                                                                                                                                                                                                                                                                                                                                                                |
| **CORS**                   | An explicit origin allowlist from `[server] cors_origins` in `agent.toml` (there is no `--cors-origin` CLI flag). An **empty** list means loopback origins only (`http://127.0.0.1`, `http://localhost`, `http://[::1]`) — never `*`. `*` is permitted **only** when it is listed explicitly **and** no API key is configured, and never together with credentials; a listed `*` is ignored with a warning once a key is set (`crates/flm-serve/src/middleware/cors.rs`, `test_cors_default_loopback`). The Flutter web build needs exactly one origin |
| **Body / header limits**   | `MAX_BODY_BYTES` (1 MiB default — prompts are text), max header bytes, max messages per request, max prompt tokens; all rejected with `413`/`400` **before** tokenisation                                                                                                                                                                                                                                                                                                                                                                              |
| **Timeouts**               | Read/write/idle timeouts on every connection (slowloris), plus a wall-clock cap per generation                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| **Rate limiting**          | A token bucket per API key, falling back to per-IP; `429` with `Retry-After`, alongside the queue-depth `429` from §16.4                                                                                                                                                                                                                                                                                                                                                                                                                               |
| **Path handling**          | Model directories are resolved and canonicalised **at startup**, from CLI arguments only. No request field ever names a filesystem path, and `/api/pull` cannot write to disk                                                                                                                                                                                                                                                                                                                                                                          |
| **Log hygiene**            | Prompts and completions are **never** logged above `trace`, and `trace` prints a redaction notice first. API keys are never logged at any level. Request IDs, not content, correlate logs                                                                                                                                                                                                                                                                                                                                                              |
| **TLS**                    | Terminate at a reverse proxy (documented), or `--tls-cert/--tls-key` for direct use. `RemoteBackend` **refuses plain `http://` to a non-loopback host** unless `--allow-insecure-transport`                                                                                                                                                                                                                                                                                                                                                            |
| **Resource safety**        | One pre-allocated arena; no request can trigger an unbounded allocation. `max_tokens` is clamped server-side by `--max-tokens-cap`                                                                                                                                                                                                                                                                                                                                                                                                                     |
| **Prefix cache isolation** | A cached prefix is keyed by **principal + model/config fingerprint + tokens**, and a hash hit is confirmed token-by-token before any state is reused (§16.4.7). A global longest-prefix match is forbidden: it leaks another tenant's prompt content through TTFT bisection and, on a 64-bit collision, hands over the cached state itself. `x-flm-session` is a hint _within_ a scope, never authority to cross one                                                                                                                                   |
| **Dependency review**      | `axum`, `tokio`, `tower-http`, `hyper` and every transitive addition go through the dependency scanner (L0.4) and `cargo deny` **before** they enter any `Cargo.toml`                                                                                                                                                                                                                                                                                                                                                                                  |

### 16.8 Testing (all GPU-free)

| Test                                                    | What it pins                                                                                                                                            |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_openai_wire_snapshot`                             | The byte-level JSON shape of every response, against committed fixtures                                                                                 |
| `test_sse_stream_shape`                                 | Chunk ordering, keepalive, `[DONE]`, usage-when-requested                                                                                               |
| `test_disconnect_cancels_within_one_token`              | The cancellation path actually frees the slot                                                                                                           |
| `test_admission_429` / `test_ratelimit_429`             | Queue-depth and bucket behaviour, including `Retry-After`                                                                                               |
| `test_auth_matrix`                                      | loopback/no-key, remote/no-key (must refuse to start), bad key, good key, CORS preflight                                                                |
| `test_limits_reject_before_work`                        | An oversized body or prompt is rejected without tokenising                                                                                              |
| `test_tool_call_streaming`                              | `tool_calls` deltas, indices, `finish_reason`                                                                                                           |
| `test_ollama_conformance` / `test_llamacpp_conformance` | NDJSON and `/props` shapes                                                                                                                              |
| `conformance/openai_sdk.py` (opt-in job)                | The real `openai` Python SDK, streaming + tools, against `MockBackend`                                                                                  |
| `test_tool_gap_schedules_queued_work`                   | A yielded session lets the next queued one progress (§16.4.3), against `MockBackend` with a scripted tool latency                                       |
| `test_state_tier_resume_is_identical`                   | Resume from warm/cold/evicted yields the same greedy tokens as a never-demoted session (§16.4.4)                                                        |
| `test_pressure_demotes_before_dropping`                 | The `onTrimMemory` ladder demotes in LRU order and drops no session silently (§16.4.5)                                                                  |
| `test_affinity_degenerates_to_exclusive`                | With disjoint residency signatures, `ResidencyAffinity` never interleaves (§16.4.2) — the property that makes it safe to enable                         |
| `test_prefix_reuse_matches_cold_prefill`                | Greedy tokens after an extension-only reuse are identical to a cold prefill of the same prompt (§16.4.7) — the test that makes prefix caching claimable |
| `test_divergent_prefix_never_reuses_state`              | A prompt diverging _inside_ the cached history cold-prefills or resumes from an anchor, and never extends a recurrence it did not follow                |
| `test_prefix_cache_is_scoped_by_principal`              | Two API keys sending an identical prompt never share a session, and a hash hit is confirmed token-by-token before reuse                                 |
| `test_rendered_prefix_is_byte_stable`                   | Identical messages + tools render to identical bytes across processes and registry insertion orders — the precondition for any hit rate at all          |

### 16.9 Multi-tenant serving on a small server

> [!NOTE]
> **Scope: a handful of users on one modest box, not a datacentre.** Continuous batching stays out of scope
> (§1.3). What is in scope is that a second user must not be able to corrupt, starve, or observe the first —
> and on a streaming MoE two of those three are _engine_ problems, not HTTP problems.

#### 16.9.1 Tenancy is a type, not a convention

```rust
/// The security principal. Derived from the API key, never from a client-supplied field.
pub struct TenantId(Uuid);

/// Everything scoped to a tenant. There is no global variant of any of these.
pub struct TenantScope {
    pub sessions:     SessionRegistry,   // ownership: a session belongs to exactly one tenant
    pub prefix_cache: PrefixCacheScope,  // §16.4.7 — keyed by principal, never global
    pub quota:        Quota,             // §16.9.4
    pub stats:        TenantStats,       // a tenant sees only its own numbers
}
```

Cross-tenant access is unrepresentable rather than merely forbidden: a `SessionId` is resolved _through_ a
`TenantScope`, so there is no call that takes a bare `SessionId` and returns another tenant's state.
`x-flm-session` is a hint **within** a scope and never authority to cross one (§16.7).

#### 16.9.2 Chunked prefill — the fix for head-of-line blocking

With `Scheduling::Exclusive`, one user submitting a 2,000-token prompt freezes every other user's token
stream for the whole prefill. The fix is to split prefill into chunks and interleave decode steps between
them, so inter-token latency stays bounded:

| Knob                      | Meaning                                                                    |
| ------------------------- | -------------------------------------------------------------------------- |
| `prefill_chunk_tokens`    | Tokens per chunk. Smaller = smoother interleaving, more per-chunk overhead |
| `max_time_between_tokens` | The SLO the chunk size is chosen to satisfy                                |

> [!CAUTION]
> **Chunked prefill conflicts with the streaming loop order, and the conflict must be resolved explicitly.**
> §7.4 requires prefill to run **layers outer, chunks inner** — otherwise each chunk re-streams the layer's
> ~162 MiB expert block and a 4k prompt reads the model twice. Interleaving a _decode_ step in the middle of
> that loop evicts the very layer block the next chunk needs.
>
> The resolution is a policy, not a branch: **interleaving is admitted only when the interleaved work does
> not disturb residency.** Concretely — permitted on Tier 1/2 (§2.11.3), where the experts are resident and
> a decode step touches no SSD; refused on Tier 3, where prefill holds the layer block and the honest
> behaviour is to finish the chunk sequence. A phone therefore never pays for a server feature, and a server
> never silently thrashes its disk.

#### 16.9.3 Infinite Sessions via Prefill Slot Admission & Tiered State

Per-session state is dominated by the recurrent term:

| Component                       |                                                Per session (8B) | Pageable?                           |
| ------------------------------- | --------------------------------------------------------------: | ----------------------------------- |
| KDA recurrent state (18 layers) |                                                         19.0 MB | **No** — fixed accumulator (§7.7.2) |
| KDA conv state                  |                                                          1.3 MB | No                                  |
| MLA latent cache                | up to 57 MB at 4k, **proportional to actual context** with §7.7 | Yes                                 |
| Activation arena                |                                                         < 1 MiB | Yes                                 |

In previous iterations, `max_sessions` acted as a hard ceiling, rejecting incoming requests once a small count
was reached. **That design is obsolete.** In real workloads (agent swarms, multi-turn chats, long-lived tasks),
the system must support **arbitrary ("infinite") sessions**:

1. **The Prefill Slot Admission Model**: The engine defines a bounded execution concurrency — specifically
   **prefill execution slots** (`max_active_prefill_slots`, default 1–2 on single GPU/NPU) and **decode streams**.
   Incoming sessions beyond the execution slots do **not** fail; they enter an **Admission Queue** and wait
   for an available prefill slot. Worst-case latency is bounded by prefill chunk duration and quantum size.
2. **Tiered State Offload**: A session is only "Hot" (consuming GPU/device execution memory) while actively
   prefilling or decoding. Idle or parked sessions (e.g. during an agent tool-call gap or human think time)
   are demoted to **Warm** (`bf16` in host RAM, halving recurrent state to ~9.4 MB) or spilled to **Cold**
   (content-addressed disk storage via `BlobStore`). Thus, thousands of sessions can exist simultaneously without
   exhausting host RAM.
3. **Optional Operator Cap**: `max_sessions: Option<usize>` remains available as an optional hard ceiling for
   strictly resource-constrained environments (e.g., embedded headless micro-runtimes). When `None`, sessions
   scale dynamically with available system memory.

#### 16.9.4 Multi-Tenant & Per-Key Quotas (Server Mode Isolation)

While sessions are logically unbounded, a multi-tenant HTTP server (`flm-serve`) must prevent a single client
or runaway agent from monopolizing prefill slots or filling host memory. Quotas are enforced strictly per
`NamedApiKey` / `TenantId` via `TenantScope`:

| Quota Dimension                  | Default | Behavior on Exceeding                                                         |
| -------------------------------- | ------- | ----------------------------------------------------------------------------- |
| `max_concurrent_active_sessions` | `2`     | Excess requests wait in tenant's prefill admission queue (up to queued limit) |
| `max_queued_sessions`            | `16`    | Immediate `429 Too Many Requests` with `Retry-After: <estimated_wait_secs>`   |
| `max_retained_sessions`          | `64`    | Oldest idle sessions for this tenant are evicted or spilled to cold disk      |
| `rate_limit_requests_per_minute` | `120`   | Leaky token bucket; returns `429`                                             |
| `rate_limit_tokens_per_minute`   | `50000` | Leaky token bucket; returns `429`                                             |
| `max_expert_bytes_per_minute`    | Dynamic | Throttles asymmetric expert-thrash DoS attacks (see warning below)            |

> [!WARNING]
> **The expert-thrash attack.** Decode cost here is dominated by _which experts are resident_, not by token
> count. A prompt engineered to route to a maximally diverse expert set on every layer forces a cold SSD read
> per expert per token — hammering the disk, evicting every other tenant's working set, and collapsing
> aggregate throughput far out of proportion to the tokens billed. It is cheap to send and expensive to
> serve, which is the definition of an asymmetric DoS. It is also indistinguishable from an unusual-but-
> legitimate prompt, so it cannot be blocked by inspection.
>
> The mitigation is to **meter the resource actually being consumed**: `ExpertBytesRead` is tracked per
> request and per tenant, budgeted like tokens, and exceeding it throttles that tenant — never the others.
> This requires no new measurement, because §7 already counts bytes read and LRU hit rate for `flm bench`.

#### 16.9.5 Prompt Cancellation & Socket Drop Cleanup

When a client closes an HTTP connection (browser tab closed, process killed, mobile network timeout):

1. **Hyper Drops Request Future**: Axum detects client disconnect and immediately drops the response stream.
2. **Immediate Prefill Queue Deletion**: If the request is still queued waiting for a prefill slot,
   the `CancelOnDrop` guard calls `runtime.cancel_queued(request_id)`. The request is dropped from the queue
   instantly, preventing any wasted prefill dispatches or state allocations.
3. **In-Flight Chunked Prefill Cancellation**: The prefill worker checks the request's atomic cancel flag
   between chunks ($\le 256$ tokens). On cancellation, it releases any reserved KV blocks and rolls back state.
4. **In-Flight Decode Cancellation**: The decode loop checks the atomic flag at each token boundary ($\le 1$ token),
   releasing the session lease and freeing the execution slot for the next queued session.

| Additional test                                       | What it pins                                                                                 |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `test_tenant_cannot_resolve_foreign_session`          | A valid `SessionId` from tenant A is a 404, not a 403, for tenant B                          |
| `test_infinite_sessions_queue_for_prefill_slot`       | N > prefill_slots sessions all succeed sequentially via admission queueing                   |
| `test_per_key_quota_limits_active_and_queued`         | Key exceeding `max_queued_sessions` receives 429 while other keys succeed                    |
| `test_client_disconnect_prunes_prefill_queue`         | Disconnecting while queued removes request before prefill begins (0 prefill tokens executed) |
| `test_client_disconnect_cancels_chunked_prefill`      | Disconnecting during prefill halts execution at chunk boundary and frees memory              |
| `test_continuous_feedback_queue_and_prefill_progress` | SSE stream delivers `queue_status`, `prefill_progress`, and token deltas to client           |
| `test_chunked_prefill_bounds_time_between_tokens`     | Interleaving keeps TBT under the SLO on Tier 1/2                                             |
| `test_chunked_prefill_refused_when_streaming`         | On Tier 3 the layers-outer order is preserved and no interleaving occurs                     |
| `test_expert_bytes_quota_throttles_only_offender`     | A thrashing tenant is throttled; a well-behaved concurrent tenant's throughput is unaffected |

### 16.10 On-Device Compute Sharing (Mobile, Desktop, and Web)

The embedded FerrisLM app (`flm-ffi` / `app/`) and CLI (`flm serve`) share a unified on-device compute-sharing layer (`flm_serve::endpoint`, `flm_serve::auth_keys`, `flm_serve::Server`, and `flm_serve::client::RemoteBackend`) so a single in-memory `LocalBackend` model can serve other applications on the same device or LAN without loading a duplicate 4.6 GB checkpoint:

| Platform          | Primary Cross-App Transport                                                                           | Same-User / App-Group IPC                                                                                                                                               | Browser / Web Client Support                                 |
| ----------------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| **Android**       | Loopback TCP (`http://127.0.0.1:<port>`) with `NamedApiKey` (`termux`, `obsidian`, local tools)       | Unix Domain Socket (`unix:///data/user/0/.../flm.sock`, `0600`) for same-UID / shared-userId processes                                                                  | CORS allowlist + `Authorization: Bearer <secret>`            |
| **iOS**           | Loopback TCP (`http://127.0.0.1:<port>`) while foregrounded or in background audio/processing session | Shared App Group Unix Domain Socket (`resolve_safe_unix_socket_path` auto-falling back to `/tmp/flm-<hash>.sock` when container path exceeds 103-byte `sun_path` limit) | Safari / WKWebView / PWA via CORS + `NamedApiKey`            |
| **Windows**       | Loopback TCP (`http://127.0.0.1:<port>`) + optional LAN (`0.0.0.0:<port>`)                            | Loopback TCP (`127.0.0.1:<port>`) with `NamedApiKey`                                                                                                                    | Local web apps & IDE extensions (`vscode`, `cursor`, `zed`)  |
| **macOS & Linux** | Dual-listener `Server`: concurrent Unix Domain Socket (`0600` owner-only) **and** Loopback/LAN TCP    | `unix:///path/to/flm.sock` (`unix_socket_trust_local_user` or `NamedApiKey`)                                                                                            | Local web apps & browser extensions                          |
| **Web (WASM)**    | `ListenEndpoint::WebMessageChannel` (`BroadcastChannel` / `MessagePort`)                              | Same-origin tab/worker channel                                                                                                                                          | Connects outward to native device server via `RemoteBackend` |

#### Multi-User Named API Keys (`NamedApiKey` & `ApiKeyRing`)

- Each external client or user is issued an independent `NamedApiKey` (`"<client_name>:flm_sk_<32-hex>"`, fingerprint `"flm_fp_<12-hex>"`).
- `ApiKeyRing::authenticate` evaluates every key in the ring in **constant time** without early return to prevent timing side-channels across both key count and secret length.
- `AuthenticatedClient` attaches the verified `client_name` and `fingerprint` (never the raw secret) to request extensions, and `RateLimiter` isolates token buckets per named identity (`key:user:<name>:<fingerprint>`) so a runaway script (`termux`) cannot exhaust the quota of an interactive IDE (`zed`).

---

## 17. Universal API Backend & Peer MCP Mesh Architecture (`RemoteProviderKind` & `UniversalPeerNode`)

Every ferrisLM execution surface (`flm-agent`, `flm-chat`, `flm-serve`, `flm-cli`, and the Flutter App) implements a symmetric **Everything-Into-Everything Mesh**:

1. **Strongly-Typed Cloud & Peer Provider Classification (`flm_config::RemoteProviderKind`)**:
   - `RemoteProviderKind` (`Auto`, `Gemini`, `GeminiOpenAi`, `OpenAi`, `OpenRouter`, `Groq`, `DeepSeek`, `Anthropic`, `FlmServe`, `Custom`) governs endpoint defaults and credential resolution, while requiring an explicit model identifier (`default_model` / `models` in `agent.toml` or `--remote-model <model-id>` on the CLI; zero built-in cloud model defaults).
   - **Gitignored Secret Resolution (`.env` & `agent.local.toml` / `secrets.toml`)**:
     - API keys are never hardcoded in source files or committed to version control.
     - `SecretRef::resolve()` and `RemoteBackendConfig::resolve_api_key()` resolve secrets in deterministic order:
       1. Process environment (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`)
       2. Gitignored `.env` files walking upward from `current_dir()` / project root
       3. Gitignored `agent.local.toml` / `secrets.toml` / `.ferrislm/agent.local.toml` (`[secrets]` table)
       4. Platform Keychain (`keychain:...`)
   - **Dual-Wire SSE Protocol Translation (`flm_chat::remote_providers`)**:
     - `ApiProviderProtocol::GeminiNative`: Speaks native Google Gemini `/v1beta/models/{model}:streamGenerateContent?alt=sse` with `x-goog-api-key` (`AQ....` and `AIza...` keys), `systemInstruction`, `tools: [{ "functionDeclarations": [...] }]`, `thought: true` reasoning chunks, and `functionCall` / `functionResponse` parts translated into canonical `<tool_call>` blocks for `AgentLoop`.
     - `ApiProviderProtocol::OpenAiCompatible`: Speaks `/v1/chat/completions` with `Authorization: Bearer`, `tools`, `delta.reasoning_content`, and streamed `delta.tool_calls` fragment accumulation.

2. **Universal Peer Node & MCP Self-Injection (`flm_chat::universal_mesh::UniversalPeerNode`)**:
   - Any `ChatApp` instance (inside Flutter App A, Flutter App B, `flm-cli`, or `flm-serve`) can be wrapped in a `UniversalPeerNode` and exposed simultaneously as:
     - **OpenAI SSE Server** (`POST /v1/chat/completions`, `GET /v1/models`)
     - **Gemini Native SSE Server** (`POST /v1beta/models/{model}:streamGenerateContent`)
     - **MCP JSON-RPC 2.0 Server** (`POST /mcp`: `initialize`, `tools/list`, `tools/call`) exposing strongly-typed `ToolSpec::from_schema` tools (`app_node_status`, `app_list_conversations`, `app_execute_slash_command`).
   - **Self-Injection & Peer Federation**:
     - `ChatApp::inject_self_as_mcp_server("flutter_self")` registers the host app's own MCP server into its own `ToolRegistry` (`mcp__flutter_self__app_node_status`, `mcp__flutter_self__app_list_conversations`, `mcp__flutter_self__app_execute_slash_command`), allowing an agent (including an upstream remote agent) to inspect and control its own host app via MCP.
     - `ChatApp::connect_peer_mcp_server("flutter_b", peer_node)` federates multiple Flutter apps and CLI instances so Flutter App A can use Flutter App B simultaneously as its HTTP/SSE inference backend and as a remote MCP tool provider.

### 16.11 Client-Side Remote Model Resilience: Bounded Exponential Backoff, Quota Classification, Connection State & Bad Mobile Internet (`Track L104.A`–`L104.C`)

> **Audit Status at HEAD (2026-09-23):** `RemoteHttpBackend::generate` (`crates/flm-chat/src/remote_transport/mod.rs:490-540`) and `RemoteBackend::post_json_text` (`crates/flm-serve/src/client/backend.rs:143-152`) currently issue a single raw HTTP request with **zero retries**, **zero `Retry-After` or quota header parsing**, **zero connection state telemetry**, and **full-response `VecDeque` buffering** (`remote_transport/live_stream.rs`, which delays TTFT until the entire completion finishes and discards all `k` already-generated tokens if a mobile connection drops at token `k`). The rules below are normative for both client implementations.

#### 16.11.1 Bounded Decorrelated-Jitter Exponential Backoff with Hard Wall-Clock Deadline (`RetryPolicy`)

Every outgoing request and SSE stream connection executes under a unified `RetryPolicy` (`crates/flm-chat/src/remote_transport/resilience.rs` & `crates/flm-serve/src/client/config.rs`):

$$\Delta t_k = \min\left(\Delta t_{\text{cap}},\; \text{Uniform}\big(\Delta t_{\text{base}},\; \max(\Delta t_{\text{base}},\, 3 \cdot \Delta t_{k-1})\big),\; T_{\text{deadline}} - t_{\text{elapsed}}\right)$$

| Parameter                      | Default     | Invariant                                                                                                                                                  |
| ------------------------------ | ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `base_delay_ms`                | `250 ms`    | Initial backoff floor before jitter                                                                                                                        |
| `max_single_delay_ms`          | `8,000 ms`  | Per-attempt sleep ceiling (`\Delta t_{\text{cap}}`)                                                                                                        |
| `max_retry_duration_ms`        | `45,000 ms` | **Hard wall-clock budget (`T_{\text{deadline}}`) across all attempts.** No retry may ever be scheduled if `t_elapsed + next_delay > max_retry_duration_ms` |
| `max_attempts`                 | `6`         | Maximum total transport attempts (`1` initial + `5` retries)                                                                                               |
| `stream_chunk_idle_timeout_ms` | `12,000 ms` | **Mobile zombie-socket watchdog**: aborts half-open TCP streams if neither an SSE `data:` frame nor a `: keepalive` comment arrives within `12 s`          |

- **Server `Retry-After` Honouring & Deadline Fast-Fail**:
  - When an `HTTP 429` or `503` carries `Retry-After` (delta-seconds or RFC 9110 HTTP-date) or `retry-after-ms` / `x-ratelimit-reset-requests`, the effective delay is $\Delta t = \max(\text{ServerRetryAfter},\; \Delta t_k)$.
  - **Fast-Fail Rule**: If $\text{ServerRetryAfter} > T_{\text{deadline}} - t_{\text{elapsed}}$ (e.g. `Retry-After: 3600` on an exhausted 24h budget), the client **refuses to sleep** and fails immediately (`0 ms` wasted wait) with `RemoteClientError::RetryAfterExceedsDeadline`.

#### 16.11.2 Quota & Error Taxonomy: Transient Rate Limits vs Hard Quota Exhaustion (`RemoteQuotaSnapshot`)

The client parses both `flm-serve` headers (`x-flm-quota-used-tokens`, `x-flm-quota-remaining-tokens`) and standard cloud provider headers (`x-ratelimit-limit-requests`, `x-ratelimit-remaining-requests`, `x-ratelimit-reset-requests`, `x-ratelimit-limit-tokens`, `x-ratelimit-remaining-tokens`, `x-ratelimit-reset-tokens`, `retry-after`, `retry-after-ms`) on **every** HTTP response (`200` and `4xx/5xx`) into `RemoteQuotaSnapshot`:

| Error Class                 | Trigger Conditions                                                                                                                                                                     | Client Action                                                                                                                                              |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`TransientNetworkOr5xx`** | DNS/TCP connect failure, TLS handshake reset, mobile interface handoff (`ENETUNREACH` / `ECONNRESET`), `stream_chunk_idle_timeout_ms`, `HTTP 408`, `502`, `503`, `504`, `529`          | Transition to `Reconnecting`, sleep $\Delta t_k$ under `RetryPolicy`, and retry (or resume SSE stream from `last_seq`)                                     |
| **`ShortHorizonRateLimit`** | `HTTP 429` with `code` in `{"rate_limit_exceeded", "token_rpm_exceeded", "token_tpm_exceeded", "token_concurrency_exceeded"}` **and** `Retry-After <= RemainingDeadline`               | Transition to `RateLimited { retry_after_ms, quota }`, emit live countdown via `ChatEvent`, sleep `Retry-After`, and retry                                 |
| **`HardQuotaExhausted`**    | `HTTP 402 Payment Required`, or `HTTP 429` with `code` in `{"insufficient_quota", "daily_token_budget_exceeded", "total_token_budget_exceeded"}`, or `Retry-After > RemainingDeadline` | **Zero retries.** Immediately transition to `QuotaExhausted { kind, used, limit, reset_after_secs }` and offer one-click fallback to local on-device model |
| **`FatalAuthOrRequest`**    | `HTTP 400`, `401`, `403`, `404`, `413`, `422`                                                                                                                                          | **Zero retries.** Fail immediately with typed `RemoteClientError`                                                                                          |

#### 16.11.3 Live `RemoteConnectionState` Machine & True Incremental Mobile Stream Resumption

1. **Observable Connection State (`RemoteConnectionState` in `ChatEvent` & `WireTurnEvent`)**:
   - Exposed live to the Flutter UI (`ConnectionStatusPill` in chat header & `SettingsScreen`) and CLI:
     - `Connected { endpoint, rtt_ms, quota: Option<RemoteQuotaSnapshot> }`
     - `Connecting { attempt }`
     - `Reconnecting { attempt, max_attempts, next_retry_in_ms, elapsed_ms, max_retry_duration_ms, reason }`
     - `RateLimited { retry_after_ms, quota: RemoteQuotaSnapshot }`
     - `QuotaExhausted { kind: QuotaExhaustionKind, used_tokens: Option<u64>, limit_tokens: Option<u64>, reset_after_secs: Option<u64> }`
     - `DegradedMobileLink { rtt_ms, mid_stream_recoveries: u32 }`
     - `Offline { last_error: String }`
2. **Zero-Buffering Incremental SSE Delivery & Two-Tier Mid-Stream Resumption**:
   - `RemoteHttpBackend::generate` MUST stream `TokenEvent::Content` and `TokenEvent::Reasoning` over an `mpsc::Receiver` **immediately as each SSE line is parsed**, never accumulating the full response in a `VecDeque` before returning `GenerationHandle`.
   - When a mobile link drops mid-stream after `k` tokens (`partial_text`) have already been emitted to the caller:
     - **Tier 1 (`flm-serve` / Stateful SSE with `id: <completion_id>:<seq>`)**: Reconnects with HTTP header `Last-Event-ID: <completion_id>:<k>` (and `x-flm-session`). The server replays only tokens `> k` from `StreamReplayHub` (`0` duplicate tokens, `0` re-prefill).
     - **Tier 2 (Stateless External Cloud APIs — OpenAI / Gemini / Anthropic / OpenRouter)**:
       - If `k > 0` `Content` tokens (`partial_text`) were emitted and no incomplete `tool_calls` fragment is open, re-submits with `partial_text` appended as a trailing `Role::Assistant` prefix message and `max_tokens = original_max_tokens - k`.
       - **Tool-Call & Reasoning Boundary Guard**: Because stateless cloud APIs reject `role: "assistant"` messages containing unclosed `tool_calls` without matching `role: "tool"` results, if a mid-stream drop occurs while accumulating an un-emitted `delta.tool_calls` JSON fragment (or before the first `Content` token), `ProviderStreamAccumulator` discards only the uncommitted `tool_calls` buffer and replays from the last committed `Content` boundary (`0` duplicate or malformed tool calls ever emitted to `AgentLoop`).
3. **Optional Local-Model Failover (`FailoverPolicy::FallbackToLocalOnQuotaOrOffline` in `BackendRouter`, `L104.A.2`)**:
   - When a hybrid session has a loaded on-device model alongside a remote provider and encounters `HardQuotaExhausted` or `Offline` (deadline expired), `BackendRouter` (`crates/flm-chat/src/backend/mod.rs`) can transparently route the turn to the local backend while emitting `RemoteConnectionState::FellBackToLocal { reason }`.

---

### 16.12 Multi-Client Server Resilience: Mobile Reconnect Replay (`StreamReplayHub`), Upfront Quota Reservations & `Class S` Interleaved Fairness (`Track L104.D`–`L104.E`)

When `flm-serve` hosts a local GPU model for multiple concurrent mobile, web, and desktop clients:

1. **Mobile Reconnect Grace Window & `StreamReplayHub` (`Last-Event-ID` Resumption)**:
   - Every SSE chunk emitted by `crates/flm-serve/src/api/chat_stream/worker.rs` carries a monotonic `id: <completion_id>:<seq>` (`0, 1, 2, ...`).
   - **Two-Mode Disconnect Handling**:
     - **Explicit User Stop (`DELETE /v1/chat/completions/{id}` or WS `CancelTurn`)**: Sets `cancel_token = true` immediately, freeing the GPU slot within `<= 1` token boundary (§16.3).
     - **Unexpected Socket Drop (`tx.closed()` on a session-pinned or `x-request-id` stream)**: Instead of destroying an in-flight generation on a 2-second mobile cellular handoff, `StreamWorker` detaches into `StreamReplayHub` (`max 512 chunks / 64 KiB` ring buffer per stream, `max 16` detached streams) for `reconnect_grace_period` (default `15 s`). If the client reconnects with `Last-Event-ID: <completion_id>:<last_seq>` within `15 s`, `StreamReplayHub` flushes chunks `last_seq + 1 .. current` and re-attaches the live sender (`0` lost tokens, `0` re-prefill); if `15 s` expires without reconnection, `cancel_token` fires and frees all resources.
2. **Dual-Standard Rate-Limit Headers (`X-RateLimit-*` + `x-flm-quota-*`) & Upfront Token Reservation Leases**:
   - Every `200` and `429` response from `flm-serve` includes both `x-flm-quota-{used,remaining}-tokens` AND standard `x-ratelimit-limit-requests`, `x-ratelimit-remaining-requests`, `x-ratelimit-reset-requests`, `x-ratelimit-limit-tokens`, `x-ratelimit-remaining-tokens`, `x-ratelimit-reset-tokens`, `Retry-After`, and `retry-after-ms`.
   - `TokenQuotaTracker::acquire_reservation` (`crates/flm-serve/src/quota.rs`) reserves `prompt_tokens + min(max_tokens, 256)` against `tpm`, `daily_token_budget`, and `total_token_budget` **at admission** via an RAII `TokenBudgetReservation` that reconciles `actual_tokens - reserved_tokens` on drop, preventing concurrent requests from overdrawing a nearly exhausted quota.
3. **Multi-Client Decode Starvation Protection Under `Class S` Streaming (`InterleavedMicroPrefill`)**:
   - When Client A is actively decoding in `Class S` and Client B submits a large prompt prefill, `flm-runtime` interleaves a `quantum_tokens = 4` decode slice for active decoding sessions between every `M = 64..128` prefill chunk of Client B (while `2Q` super-expert pins protect Client A's active decode slots in `SlotPool`), bounding Client A's inter-token stall and emitting 2 Hz `event: queue_status` (`queue_pos`, `estimated_wait_ms`, `active_clients`) frames to queued clients.

---

### 16.13 Bidirectional MCP Resilience: Serving (`POST /mcp`, `GET /mcp`, `DELETE /mcp`) & Receiving (`HttpMcpTransport` / `StdioMcpTransport`) (`Track L104.D`)

Because `ferrisLM` acts simultaneously as an **MCP Client** (`crates/flm-chat/src/app/mcp_http_transport.rs`, `crates/flm-agent/src/mcp/`) and an **MCP Server** (`crates/flm-chat/src/universal_mesh/mod.rs`, `crates/flm-serve`), both directions must survive spotty networks, server restarts, and off-the-shelf SDK quirks:

1. **MCP Client (`HttpMcpTransport` & `StdioMcpTransport` — Receiving Tools from External Servers)**:
   - **Automatic Session Re-Handshake on `HTTP 404` / Expired `Mcp-Session-Id`**:
     Per the MCP Streamable HTTP specification (`2025-03-26`), when a stateful MCP server restarts or evicts an idle session, it returns `HTTP 404 Not Found` (or JSON-RPC `-32001 SessionExpired`) to a request carrying a stale `Mcp-Session-Id`. `HttpMcpTransport` (`mcp_http_transport.rs:230-265`) MUST intercept `HTTP 404`, atomically clear `self.session_id` and `self.handshake`, transparently re-execute the `initialize` + `notifications/initialized` handshake, and replay `tools/list` or idempotent `tools/call` once before surfacing an error.
   - **Bounded Exponential Backoff & `Retry-After` on MCP RPCs**:
     `HttpMcpTransport::post_rpc` shares `RetryPolicy` (§16.11.1): transient `502`/`503`/`504`, `HTTP 429` (`Retry-After`), and TCP resets during `initialize` or `tools/list` are retried with decorrelated jitter up to `max_retry_duration_ms`, while SSE `text/event-stream` responses enforce `stream_chunk_idle_timeout_ms = 12_000` and filter interleaved `notifications/progress` and `notifications/message` frames without dropping the trailing `JsonRpcResponse`.
   - **Stdio Child Supervisor & Crash Recovery (`StdioMcpTransport`)**:
     If a local stdio MCP child process exits unexpectedly (`EPIPE` / EOF on stdout), `StdioMcpTransport` restarts the child with exponential backoff (up to 3 times per 60 s), re-runs `initialize`, and refreshes the cached tool schema list.
2. **MCP Server (`flm-serve` & `UniversalPeerNode` — Serving Tools to Off-the-Shelf MCP Consumers: Claude Code, Cursor, Zed, `@modelcontextprotocol/sdk`, `rmcp`, Python `mcp`)**:
   - **Fixes for Current `UniversalPeerNode` Handshake & Method Defects (`universal_mesh.rs:211-284`)**:
     - **JSON-RPC Notification & `ping` Handling**: Off-the-shelf MCP clients send `notifications/initialized`, `notifications/cancelled`, and `ping` immediately after `initialize`. `handle_mcp_jsonrpc` MUST return `202 Accepted` (empty body) for all `notifications/*` frames (when `id` is absent) and `{"jsonrpc": "2.0", "id": req.id, "result": {}}` for `ping`—never `-32601 Unsupported MCP method`, which causes `@modelcontextprotocol/sdk` and `rmcp` to abort the connection.
     - **Dynamic `protocolVersion` Negotiation & Main `flm-serve` Route Wiring**: Negotiates both `"2024-11-05"` and `"2025-03-26"` based on `req.params.protocolVersion`, mounts `/mcp` (`POST`/`GET`/`DELETE`) and `/v1beta/models/{model}:streamGenerateContent` directly on `flm_serve::router::build_router` (not only on `UniversalPeerNode`), and exposes the host's full `ToolRegistry` (gated by `TokenQuotaPolicy::allow_mcp`) in addition to node status tools.
   - **Schema Normalization When Consuming Off-the-Shelf MCP Servers (`@modelcontextprotocol/server-*`, `FastMCP`, `rmcp`)**:
     - External MCP servers emit Pydantic/Zod `inputSchema` drafts containing `$defs`, `anyOf`, `additionalProperties`, or empty root schemas (`{}`). `flm-chat` passes every discovered MCP `McpToolSpec.input_schema` through `sanitize_schema_for_provider` before forwarding to Gemini `v1beta` or OpenAI `strict: true` so external MCP tools never trigger `HTTP 400 Invalid Schema` on cloud AI providers.

---

### 16.14 `flm-get` & `StreamingBundleIngestor` Spotty Mobile Download Resilience (`Track L104.E`)

Downloading `4.63 GB` (`edge0-8b`) or `21 GB` (`edge0-35b`) over cellular / train Wi-Fi fails if the downloader confuses total transfer time with socket liveness or loses its transpose cursor:

1. **Sliding-Window Per-Chunk Stall Timeout (`chunk_idle_timeout_ms = 10_000`) Instead of Total-Request Timeout**:
   - Setting `reqwest::ClientBuilder::timeout(total_dur)` (`crates/flm-get/src/transport.rs:42`) kills legitimate multi-gigabyte downloads on slow links (`5 MB/s`), while omitting it causes `stream.next().await` (`crates/flm-get/src/client/file_download.rs:410`) to hang forever on a half-open mobile zombie socket.
   - `file_download.rs` and `ReqwestHubTransport` MUST wrap every `stream.next()` in `tokio::time::timeout(chunk_idle_timeout)` (`10 s`) plus a `low_speed_limit` (`< 16 KiB/s` over any `15 s` window), resetting the timer on every received chunk and triggering a ranged retry when exceeded.
2. **Mandatory `If-Range: <ETag>` & `.part.meta` Sidecar Persistence**:
   - `file_download.rs:331` MUST persist `{ etag, expected_size, committed_bytes, rolling_sha256_state }` in `<file>.part.meta` and send both `Range: bytes=<start>-` and `If-Range: <etag>` on every resume attempt.
   - If the CDN returns `200 OK` (range ignored or `ETag` changed), `file_download` truncates `.part` to `0` and resets the `Sha256` verifier before writing, preventing silent append-corruption (`ChecksumMismatch` after 4.6 GB).
   - If the CDN returns `429 Too Many Requests` or `503`, `download_file_with_retries` honours `Retry-After` (bounded by `max_retry_duration_ms`); if `416 Range Not Satisfiable` arrives when `logical_part_len == entry.size`, it proceeds directly to `promote_complete_part`.
3. **Crash- & Drop-Safe `StreamingBundleIngestor` Cursor (`.repack.cursor`) for `1.00×` Disk Transpose**:
   - When `StreamingBundleIngestor` (`docs/moe.md` §5 Mode 1) pre-allocates the `1.00×` `EXPERT_BUNDLE_PACKED` destination file (`fallocate`), file length (`st_size`) is immediately `4.63 GB` and cannot be used as the HTTP `Range` resume offset.
   - Instead, `StreamingBundleIngestor` writes an atomic 64-byte `.repack.cursor` (`{ magic, committed_network_offset, etag_hash, sha256_state }`) after `fsync`ing each `16 MiB` strip window. On any network drop or process restart, it resumes with `Range: bytes=<committed_network_offset>-` + `If-Range: <etag>` (`0` re-downloaded strips, `1.00×` disk space preserved).

---

### 16.15 Four-Quadrant Ecosystem Interoperability & Chaos Testing Matrix (`Track L104.F`)

To ensure `ferrisLM` works out-of-the-box with **external tools that consume OpenAI/Gemini/Ollama backends**, **external tools that consume MCP**, **off-the-shelf MCP servers**, and **off-the-shelf AI providers** (even over spotty mobile connections), verification covers four real-world interoperability directions against the actual `flm-serve`, `flm-chat`, `flm-agent`, and `flm-get` binaries/crates:

| Direction                                                                                                      | What We Are Testing                                                                        | Real Off-the-Shelf Counterpart & Protocol Contract                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Spotty-Connection / Chaos Faults Injected (`ChaosTcpProxy`)                                                                                                                                                                                                                                                                                          |
| :------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Off-the-Shelf AI Consumers $\to$ Our `flm-serve` (`/v1/chat/completions`, `/v1beta`, `/api/chat`)**       | External apps/SDKs using `flm-serve` as their model backend                                | • **`async-openai`** (Rust SDK), **`openai`** (Python/TS SDKs), **`@google/genai`**, **`ollama-rs`**<br>• **Coding Agents & UIs (`Claude Code`, `Cursor`, `Zed`, `Continue`, `Aider`, `Open WebUI`)**: requires `role: "developer"` alias (`-> Role::System`), array `content` parts on `user`/`assistant`/`tool` messages, streaming `delta.tool_calls` with stable indices, `stream_options.include_usage`, and standard `x-ratelimit-*` + `Retry-After` headers                                     | Mid-stream TCP drop + `Last-Event-ID` resume (`StreamReplayHub`), `HTTP 429` (`Retry-After` honoured automatically by `async-openai` / `openai` SDK retry loop), and concurrent prefill/decode interleaving                                                                                                                                          |
| **2. Our `RemoteHttpBackend` / `RemoteBackend` $\to$ Off-the-Shelf AI Providers**                              | `flm-chat` / `flm-agent` consuming external cloud & local LLM servers                      | • **Google Gemini `v1beta`** (`:streamGenerateContent?alt=sse`, `x-goog-api-key`, `thought: true`, `functionCall`)<br>• **OpenAI / OpenRouter / Groq / DeepSeek / vLLM / `LiteLLM`** (`/v1/chat/completions`)<br>• **Anthropic `/v1/messages`** (`ApiProviderProtocol::AnthropicMessages`: `x-api-key`, `anthropic-version: 2023-06-01`, `content_block_delta` `text_delta` / `thinking_delta` / `input_json_delta`)<br>• Detecting mid-stream SSE `{"error": ...}` payloads inside `HTTP 200` streams | `429` (`Retry-After` int & HTTP-date vs `insufficient_quota` fast-fail), Cloudflare HTML `502` bodies, `12 s` zombie socket stalls, & mid-stream drop at token `k` resumed via `Role::Assistant` prefix continuation                                                                                                                                 |
| **3. Off-the-Shelf MCP Consumers $\to$ Our `flm-serve` / `UniversalPeerNode` (`/mcp` & `stdio`)**              | External MCP hosts calling tools served by `ferrisLM`                                      | • **`rmcp`** (`modelcontextprotocol/rust-sdk` `StreamableHttpClientTransport` & `TokioChildProcess`), **`@modelcontextprotocol/sdk`**, Python **`mcp`**, **Claude Code / Cursor / Zed MCP client** connecting to `flm-serve` `POST/GET/DELETE /mcp`<br>• Requires `202 Accepted` on `notifications/initialized`, `ping -> {}`, `Mcp-Session-Id` header lifecycle, and `2024-11-05` / `2025-03-26` negotiation                                                                                          | `Mcp-Session-Id` validation, `DELETE /mcp` cancellation (`<= 100 ms`), `429` (`-32005 RateLimitExceeded` + `Retry-After`), & `GET /mcp` SSE `Last-Event-ID` replay                                                                                                                                                                                   |
| **4. Our `HttpMcpTransport` / `StdioMcpTransport` $\to$ Off-the-Shelf MCP Servers & `flm-get` $\to$ Hub CDNs** | `flm-agent` consuming external MCP servers & `flm-get` pulling from HF Hub / S3 / Xet CDNs | • **`rmcp` `StreamableHttpService`**, **`@modelcontextprotocol/server-filesystem` / `server-everything`**, & **`FastMCP`** (with `$defs`/`anyOf` `inputSchema` sanitization before LLM tool binding)<br>• **`flm-get::HubClient`** against RFC 9110 `tower_http::services::ServeFile` & Hugging Face LFS (`302` redirect + `206 Partial Content` + `ETag`)                                                                                                                                             | • MCP: Server restart returning `HTTP 404` on stale `Mcp-Session-Id` $\to$ automatic re-`initialize` + replay; `notifications/progress` interleaved across 5-byte chunks; stdio `SIGKILL` respawn<br>• `flm-get`: TCP `RST` every `128 KiB`, `10 s` per-chunk stall watchdog, `If-Range: <ETag>` rotation detection, & `.repack.cursor` strip resume |

---

### 16.16 Streaming `<think>` FSM, Grammar-After-Thinking Delay, Multi-Family Tool/Harmony Parsers, Anthropic `/v1/messages`, OpenAI `/v1/responses`, & Native `/api/*` Parity (`Track L106.A`–`L106.C`)

#### 16.16.1 Prefilled `<think>` Initialization & 5-State Whitespace-Holdback FSM (`StreamingToolParser`)

1. **Prefilled `<think>` Synchronization on Streaming Paths (`crates/flm-serve/src/api/chat_stream/worker.rs:84`)**:
   - Chat templates for `BailingMoeV3` (`edge0-8b`), `Qwen3`/`Qwen3.5`, and `DeepSeek-R1` append `<think>\n` at the end of the rendered prompt when thinking is active (`crates/flm-tokenizer/src/chat_template.rs:277, 391`), meaning the first generated token is already inside the thinking block and only the closing `</think>` delimiter appears in the output stream.
   - `StreamWorker::new` (`crates/flm-serve/src/api/chat_stream/worker.rs:84`) and `run_ollama_chat_stream_tokens` (`crates/flm-serve/src/api/ollama/chat_stream.rs:72`) MUST initialize `StreamingToolParser::new().with_initial_thinking(infer_thinking_from_prompt(&prep.prompt))` identically to `chat_non_stream.rs:228-236`.
2. **5-State Whitespace-Eating & Trailing-Holdback FSM (`crates/flm-agent/src/tools/fs/patch/parser.rs`)**:
   - To guarantee byte-identical `reasoning` and `content` payloads between streaming (`StreamEvent::Reasoning` / `StreamEvent::Content`) and non-streaming (`extract_thinking_tags` `.trim()`), `StreamingToolParser` transitions through five explicit thinking states:
     1. `LookingForOpening`: buffers partial suffix-prefix overlaps (`<`, `<t`, `<th`, `<|th`, etc.) against all registered opening delimiters. Any non-whitespace character prior to an opening delimiter transitions directly to `ThinkingDone`.
     2. `ThinkingStartedEatingWhitespace`: consumes all leading Unicode whitespace (`char::is_whitespace`) immediately following the opening `<think>` delimiter (or at token 0 when `initial_thinking == true`) before emitting the first `StreamEvent::Reasoning` delta.
     3. `Thinking`: emits reasoning text while holding back `hold_len = closing_tag_prefix_overlap_len + trailing_whitespace_len(buf[..buf.len() - overlap_len])`. If the subsequent bytes complete the closing `</think>` tag, the held trailing whitespace is discarded; if they do not complete `</think>`, the held whitespace is flushed as `StreamEvent::Reasoning` ahead of the new reasoning characters.
     4. `ThinkingDoneEatingWhitespace`: consumes all leading whitespace immediately following `</think>` before transitioning to `ThinkingDone`.
     5. `ThinkingDone`: emits normal `StreamEvent::Content` and parses `StreamEvent::ToolCall` blocks.
3. **Delayed Grammar Activation Until After `ThinkingClose()` (`crates/flm-engine` & `crates/flm-serve`)**:
   - When a request enables both reasoning (`think: true` / `reasoning_effort != "none"`) and structured output (`response_format: { type: "json_object" | "json_schema" }` or Ollama `format: "json" | <schema>`), applying the JSON grammar bitmask at decode step 0 blocks `<think>` tokens or forces invalid JSON inside the thought trace.
   - The active parser exposes `thinking_close_delimiter() -> Option<&'static str>` (e.g., `"</think>"`, `"<thought|>"`, `"[/THINK]"`, `"<|channel|>final<|message|>"`). The decode sampler keeps the JSON grammar DFA in `GrammarGateState::WaitingForThinkingClose` (unconstrained vocabulary sampling) until the emitted token stream matches `thinking_close_delimiter()` + trailing whitespace, and activates `GrammarGateState::Active` on the very first content token after the closing tag.

#### 16.16.2 Multi-Family Streaming Tool & Thinking Parsers (`Gemma4`, `Qwen3-Coder`, `DeepSeek3`, `Ministral`, & OpenAI `Harmony`)

`StreamingToolParser` and `ChatTemplate` pair each `ChatTemplateStyle` with its native thinking and tool-call wire grammar:

| Family / Style                     | Thinking Delimiters                                                  | Tool Call Wire Format & Streaming Parser Rules                                                                                                                                                                                                                                                                                                                                                                 |
| :--------------------------------- | :------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`ChatMl` / `Qwen3` / `Bailing`** | `<think>...</think>` or `<\|think\|>...<\|/think\|>`                 | `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` or GLM `<arg_key>k</arg_key><arg_value>v</arg_value>`                                                                                                                                                                                                                                                                                             |
| **`Qwen3Coder`**                   | `<think>...</think>`                                                 | `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` with JSON Schema type coercion (`number`/`boolean`/`object`/`array` vs `string`)                                                                                                                                                                                                                                                 |
| **`Gemma4`**                       | `<\|thought>...<thought\|>`                                          | `<\|tool_call>call:name{k1:v1,k2:"""multiline"""}<tool_call\|>` (and `<\|tool>...<tool\|>` tool declarations in system prompt)                                                                                                                                                                                                                                                                                 |
| **`DeepSeek3`**                    | `<｜begin▁of▁thought｜>...<｜end▁of▁thought｜>`                      | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>name\n```json\n{...}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>`                                                                                                                                                                                                                                                                            |
| **`Ministral`**                    | `[THINK]...[/THINK]`                                                 | `[TOOL_CALLS][{"name": "...", "arguments": {...}}]`                                                                                                                                                                                                                                                                                                                                                            |
| **`Harmony` (`gpt-oss`)**          | `<\|start\|>assistant<\|channel\|>analysis<\|message\|>...<\|end\|>` | Header FSM (`LookingForMessageStart -> ParsingHeader -> ParsingContent`): routes `channel == "analysis"` (without `to=`) to `Reasoning`; routes `recipient == "functions.<name>"` (`to=functions.<name>`) to `ToolCall`; routes `channel == "final"` to `Content`; preserves control tokens (`<\|start\|>`, `<\|channel\|>`, `<\|message\|>`, `<\|end\|>`, `<\|call\|>`, `<\|return\|>`) during detokenization |

#### 16.16.3 Anthropic `/v1/messages`, OpenAI `/v1/responses` (`+ /compact`), & Native Ollama `/api/*` Completeness

1. **`POST /v1/messages` (Anthropic Messages API on `flm-serve`, `crates/flm-serve/src/api/anthropic/mod.rs`)**:
   - Accepts `system` (string or `[{"type": "text", "text": "..."}]`), polymorphic `messages[].content` (`text`, `image` base64/URL, `thinking` + `signature`, `tool_use`, `tool_result`), `tools`, `tool_choice` (`auto`, `any`, `none`, `{"type": "tool", "name": "..."}`), `thinking: {"type": "enabled" | "disabled" | "adaptive", "budget_tokens": N}`, and `output_config: {"effort": "low" | "medium" | "high" | "max"}`.
   - Emits Anthropic SSE events: `message_start` $\to$ `content_block_start` (`thinking` / `text` / `tool_use`) $\to$ `content_block_delta` (`thinking_delta` / `text_delta` / `input_json_delta`) $\to$ `content_block_stop` $\to$ `message_delta` (`stop_reason: "end_turn" | "max_tokens" | "tool_use" | "stop_sequence"`, `usage`) $\to$ `message_stop`.
2. **`POST /v1/responses` & `POST /v1/responses/compact` (OpenAI Responses API on `flm-serve`, `crates/flm-serve/src/api/chat.rs`)**:
   - Accepts `input` (string or array of `message`, `function_call`, `function_call_output`, `reasoning` items), `instructions`, `tools` (including `namespace` tool flattening `namespace__name`), `reasoning: {"effort": ...}`, `text.format` (`json_schema`), and supports `Content-Encoding: zstd` request body decompression.
   - Streams monotonic `sequence_number` SSE events (`response.created`, `response.in_progress`, `response.output_item.added`, `response.reasoning_summary_text.delta`, `response.output_text.delta`, `response.function_call_arguments.delta`, `response.output_item.done`, `response.completed`).
   - On `/v1/chat/completions`, accepts both `reasoning_effort` (`"none"|"minimal"|"low"|"medium"|"high"`) and `reasoning: {"effort": ...}`, accepts `#[serde(alias = "reasoning")]` on input messages, and splits SSE chunks so `reasoning_content`/`reasoning` and `content`/`tool_calls` never share a single delta frame.
3. **Native Ollama `/api/*` Wire Parity (`crates/flm-serve/src/api/ollama/`)**:
   - `POST /api/chat` & `POST /api/generate`: support `think` (`bool` or `"low"|"medium"|"high"`), `tools`, `message.thinking`, `message.tool_calls`, `images`, and empty-message lifecycle sentinels (`messages: []` with default `keep_alive` preloads model and returns `done: true, done_reason: "load"`; `messages: [], keep_alive: 0` parks/unloads the model and returns `done: true, done_reason: "unload"`).
   - `POST /api/show`: populates `capabilities: ["completion", "tools", "thinking", "vision"]` derived from `ModelCard`.
   - `GET /api/ps` & `POST /api/embed`: `GET /api/ps` returns running/parked models (`size`, `size_vram`, `context_length`, `expires_at`, plus `expert_cache_hit_rate` and `active_slots`); `POST /api/embed` accepts `input: string | Vec<String>`, `truncate`, and `dimensions`; and all `/api/*` error responses serialize flat `{"error": "<message>"}` JSON.

#### 16.16.4 Verification & Adversarial Stream-Boundary Testing Matrix (`Track L106.A`–`L106.C`)

Every streaming parser and protocol adapter in §16.16 MUST be verified under exhaustive chunk-boundary splitting (`1..7`-byte splits across multi-byte UTF-8 runes, opening/closing tags, and trailing whitespace) and end-to-end HTTP router integration (`axum::Router` / `Server`):

| ID          | Verification Invariant                                                                                                                                                                                                                                                                                                            | Test Method & Red-Before-Green (`Gate R`) Proof                                                                                                                                                                                                                                                                                                   |
| :---------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `AC-SRV-01` | **Prefilled `<think>` Streaming Parity**: When `prep.prompt` ends with `<think>\n`, streaming `/v1/chat/completions` and `/api/chat` emit reasoning tokens as `reasoning_content` / `message.thinking` and strip `</think>` (`0` occurrences of `</think>` in `content`).                                                         | Feed `"plan step 1\n</think>\n\nFinal answer"` with `initial_thinking = true` across all byte chunk sizes `1..=8`; assert `concat(reasoning) == "plan step 1"` and `concat(content) == "Final answer"`. **Gate R**: Reverting `.with_initial_thinking(initial_thinking)` in `chat_stream.rs:98` fails immediately with `"</think>"` in `content`. |
| `AC-SRV-02` | **Whitespace Holdback Byte-Identity**: Streaming `StreamEvent::Reasoning` + `StreamEvent::Content` concatenation equals non-streaming `extract_thinking_tags(&full_text)` byte-for-byte (`0` leading/trailing `\n` leakage).                                                                                                      | Exhaustive partition test splitting `"<think>\n\n  deep thought  \n\n</think>\n\n  hello"` at every cut index $k \in [1, L)$; assert false alarm `"<think>wait \n\n </think_not_yet> more\n</think>\nanswer"` preserves interior `\n\n` while stripping boundary `\n\n`.                                                                          |
| `AC-SRV-03` | **Grammar Delay Until `ThinkingClose()`**: Structured JSON grammar bitmask stays inactive (`GrammarGateState::WaitingForThinkingClose`) while inside `<think>...</think>` and activates on the first token after `</think>` + whitespace.                                                                                         | Run `Engine::decode_step` with `response_format: json_schema` and `think: true`; assert unconstrained prose tokens (`"Let"`, `" us"`, `" compute"`) are permitted before `</think>`, and non-JSON tokens are masked (`logit == -inf`) immediately after `</think>\n`.                                                                             |
| `AC-SRV-04` | **Multi-Family Tool & Harmony Exhaustive Chunking**: `Gemma4` (`<\|thought>`, `<\|tool_call>call:`), `Qwen3Coder` (`<function=><parameter=>`), `DeepSeek3` (`<｜tool▁calls▁begin｜>`), `Ministral` (`[TOOL_CALLS]`), and `Harmony` (`<\|start\|>...<\|channel\|>`) parse identically under 1-byte, 3-byte, and whole-token feeds. | Differential test feeding each family's canonical trace in `1`-byte slices vs full string; assert identical `Vec<StreamEvent>` (`Reasoning`, `Content`, `ToolCall { name, arguments_json }`).                                                                                                                                                     |
| `AC-SRV-05` | **Anthropic `/v1/messages` & OpenAI `/v1/responses` Wire Conformance**: Full SSE lifecycle (`message_start -> content_block_start -> content_block_delta -> content_block_stop -> message_delta -> message_stop` and `response.created -> ... -> response.completed` + `zstd` `/v1/responses/compact`).                           | Drive `flm_serve::router::build_router` with recorded Claude Code (`/v1/messages`) and Codex (`/v1/responses`) requests; verify exact event sequence numbers, block indices, `stop_reason: "tool_use"`, and `/api/*` flat `{"error": "..."}` JSON.                                                                                                |

---

### 16.17 Unified Multi-Machine Cluster Routing (`PAIR` Mode) & Transparent Peer Pool (`Track L162`)

`ferrisLM` unifies **NVIDIA Personal AI Router (PAIR)**-style data-parallel request routing (**Tier 1: Scale-Out**) and **Exo/Prima**-style pipeline-parallel layer-range sharding (**Tier 2: Scale-Up**) behind a **single pairing workflow (`flm pair`)** and a **single local endpoint (`http://127.0.0.1:8080/v1`)** so external clients (`Claude Code`, `Cursor`, `Continue`, `OpenAI SDK`, or `flm-agent` subagent swarms) never manage multiple node URLs:

```
External App / Agent Swarm ──► http://127.0.0.1:8080/v1  (Local flm serve Head / Router)
                                  │
                                  ├─► Model fits on 1 node (Tier 1: Data-Parallel PAIR Mode)
                                  │     ├─► Route by: (1) Model availability, (2) Prefix-Cache Affinity
                                  │     │   (`x-flm-prefix-group` / system+tool hash), (3) Least-Loaded
                                  │     │   (`active_requests + queue_depth`)
                                  │     ├─► Execute in-process OR stream-forward SSE/JSON to Peer (`x-flm-hop: 1`)
                                  │     └─► Stamp `x-flm-routed-node: <node_slug>` on HTTP response
                                  │
                                  └─► Model exceeds single-node VRAM (Tier 2: Layer-Range Pipeline Mode)
                                        └─► `LayerRangePipelineBackend` (`crates/flm-serve/src/api/layer_range_pipeline.rs`)
                                            streams activations across `[0..k)` -> `[k..L)` (`POST /v1/flm/layer-range/forward`)
```

#### 16.17.1 Unified 1-Step Pairing (`flm pair` & `ClusterPeerConfig` in `crates/flm-config/src/placement.rs` & `crates/flm-chat/src/universal_mesh/universal_mesh_tail.rs`)

1. **One `flm-node://pair` URI for All Three Cluster Roles**:
   - `MeshPairingUri` (`crates/flm-chat/src/universal_mesh/universal_mesh_tail.rs`) and `PlacementConfig` (`crates/flm-config/src/placement.rs`) define `ClusterPeerConfig { name, url, token_ref, tls_cert_fp, roles: ClusterPeerRoles }` where `ClusterPeerRoles` (`request_routing: bool`, `layer_range_worker: bool`, `mcp_tools: bool`, all defaulting to `true`) registers a paired machine simultaneously as:
     - a **Tier 1 Request-Routing Peer** (`PAIR` mode in `flm-serve`),
     - a **Tier 2 Layer-Range Pipeline Worker** (`POST /v1/flm/layer-range/forward`), and
     - a **Peripheral MCP Tool Peer** (`POST /mcp` in `McpConfig.servers`).
   - CLI ergonomics: `flm serve --pair-listen` prints a copy-pasteable `flm-node://pair?endpoint=...&token=...&name=...` URI and QR banner; `flm pair <uri>` validates and persists the peer into `agent.toml`; `flm cluster status` queries `GET /v1/flm/cluster/peers` and displays per-node health, models, active requests, queue depth, and VRAM.

#### 16.17.2 Tier 1: Live Peer Pool, Model Union & Prefix-Affinity Request Router (`crates/flm-serve/src/state/mod.rs`, `crates/flm-serve/src/api/models.rs`, `crates/flm-serve/src/api/chat.rs`, `crates/flm-serve/src/api/completions.rs`)

1. **`ClusterPeerPool` & Model Catalog Union (`GET /v1/models` & `GET /v1/flm/cluster/peers`)**:
   - `AppState` (`crates/flm-serve/src/state/mod.rs`) holds an `Arc<ClusterPeerPool>` (`cluster_pool.rs`) that tracks each paired peer's health (`Healthy`, `Degraded`, `Unreachable`), hosted models (`/v1/models`), hardware capabilities (`/v1/flm/capabilities`), and live load (`active_requests`, `queue_depth`, `kv_utilization` from `/v1/flm/stats?stream=false`).
   - `GET /v1/models` (`crates/flm-serve/src/api/models.rs`) returns the deduplicated union of the local model and all healthy remote peers' models, annotating each `ModelObject` with `flm_cluster_nodes: Vec<String>` so any OpenAI-compatible client discovers the entire cluster's models from one endpoint.
   - `GET /v1/flm/cluster/peers` returns a strongly-typed `ClusterPeersResponse` listing every configured peer, its live status, latency, active/queued load, VRAM budget, hosted models, and active routing mode (`DataParallelPair` vs `LayerRangePipeline`).
2. **Queue-Aware + Prefix-Affinity Routing & 1-Hop Loop Prevention (`POST /v1/chat/completions`, `POST /v1/completions`)**:
   - When a request arrives without `x-flm-hop` (`cluster_router.rs`), the router evaluates candidate nodes (local + healthy peers serving the requested `model` or `*`):
     1. **Model Availability**: If the requested model is not hosted locally but is hosted on a healthy peer, route to the best matching peer (instead of returning `404 model_not_found`).
     2. **Prefix-Cache Affinity**: Compute a deterministic 64-bit FNV-1a prefix hash from `x-flm-prefix-group` (if provided) or the leading `system`/`developer` prompt + tool declarations. If a candidate node is recorded in the bounded `PrefixAffinityMap` for that prefix hash and is idle (`active_requests == 0`), route to that warm node to reuse its hot `RadixKvCache`.
     3. **Least-Loaded Spillover**: When the local node is busy (`active_requests >= max_local_concurrency` or `active_requests > 0` while a peer hosting the same model has smaller `active_requests + queue_depth`), forward the request to the least-loaded peer.
   - **Zero-Copy Forwarding & Headers**: Forwarded requests attach `x-flm-hop: 1` (preventing multi-hop routing loops; any request arriving with `x-flm-hop` executes strictly locally), propagate `Authorization: Bearer <peer_token>`, stream SSE `text/event-stream` chunks or JSON responses directly back to the caller, and set `x-flm-routed-node: <node_slug>` (`"local"` when executed in-process, or the peer's slug when forwarded).
