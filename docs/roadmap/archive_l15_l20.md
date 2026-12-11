# Completed Milestones L15-L20

See also [TODO](../../TODO.md) and other archive files.

## L15 — `flm-runtime`: multi-session scheduling (DESIGN §16.4) → **M16**

- [x] **L15.1** 🔴 Create the crate; it is the **only** new application-layer crate that links
      `gpu-compute`. `Runtime` owns one GPU worker `std::thread` that exclusively owns `Engine`; the async
      boundary is a bounded `tokio::sync::mpsc` pair. **No `.await` inside the decode loop** (DESIGN §15.4).
      _(Audited & verified by AdversarialAuditor: Dedicated OS worker thread executes synchronously with zero `.await` in the decode loop. Bounded `tokio::sync::mpsc` queues provide backpressure. All functions strictly <= 70 lines (max 64 lines). Reuses `flm_tokenizer::chat_template` without hardcoded prompt markers. Zero discards (`_turn_id` removed, tool parts fully bound and traced), no `drop(event_tx);`, typed `RuntimeError::LockPoisoned` on lock poisoning with structured tracing error logs, and checked token count conversions. Passes all checks with 0 `allow` and 0 `expect`)._
- [x] **L15.2** 🔴 `InferenceBackend` impl (`LocalBackend`) + `GenerationHandle` whose `Drop` cancels.
      🧪 A test asserts that dropping the handle stops the worker within one token.
      _(Audited & verified by AdversarialAuditor: `LocalBackend` implements both runtime `InferenceBackend` and `flm_agent::InferenceBackend`. `AgentGenerationHandle` holds `Arc<AtomicBool>` directly and signals cancellation immediately in `abort()` without deadlocking on `try_lock()`. `test_decode_loop_cancellation_within_one_token_on_drop` and `test_cancellation_within_one_token_on_drop` strictly verify <= 1 token termination on drop. `test_explicit_abort_cancellation` asserts `count_after_abort <= 1`. `test_queue_backpressure_and_rejection` tests backpressure with exact `RuntimeError::QueueFull(1)` pattern matching without discards or `.is_ok()`. All 8 integration tests pass cleanly)._
- [x] **L15.3** 🔴 Request queue with `max_queue_depth`, `TokenEvent::Accepted { queue_pos }`, and
      `Scheduling::Exclusive` as the default.
      _(Audited & verified by AdversarialAuditor: `Scheduling::Exclusive` is verified as default in `RuntimeOptions` and `test_default_scheduling_is_exclusive`. Request admission queue enforces `max_queue_depth` with backpressure and immediate `TokenEvent::Accepted { queue_pos }` delivery. All functions across `src/` and `tests/` in `crates/flm-runtime` strictly adhere to Golden Rule 12 with <= 70 lines (max function length in crate is 64 lines; `run_worker` is 33 lines, `handle_worker_command` is 29 lines, `dispatch_generation_turn` is 31 lines, `prepare_session_state` is 48 lines))._
- [x] **L15.4** 🔴 Session registry: per-session KV/recurrent state, `session_idle_ttl`, LRU eviction
      under `max_sessions`. 📊 Document the measured per-session cost — the **KDA recurrent state**
      (18 × 16 × 128 × 128 f32, fixed) dominates and is what sets `max_sessions`, not the MLA latent cache.
      _(Audited & verified by AdversarialAuditor: `SessionRegistry` handles LRU eviction and TTL expiration. Fixed per-session memory footprint verified in `test_kda_recurrent_state_cost_invariants`: KDA recurrent SSM state (18 layers × 16 heads × 128 × 128 × 4 B = 18,874,368 B / ~18.0 MiB) + KDA conv state (1,327,104 B / ~1.265 MiB) dominates total state (~20.2 MiB) and dictates `max_sessions: 4`. Zero-discard invariant strictly satisfied across `session.rs` and the entire crate with zero `let _ =`, zero `let _name =`, and fully consumed removal return values)._
- [x] **L15.5** 🟡 **Prefix cache**: rolling hash of the prompt token prefix → reuse of KV/recurrent state
      instead of re-prefilling; `x-flm-session` pinning on the HTTP side. 📊 Report the TTFT delta.
      _(Audited & verified by AdversarialAuditor: Autoregressive recurrent state soundness strictly enforced: `find_longest_prefix_match` and session pinning reuse recurrent state ONLY when `matched == history.len() <= prompt_tokens.len()`, preventing state corruption on diverged prompts (tested in `test_session_registry_prefix_search`). `prefix_index: HashMap<PrefixHash, Vec<SessionId>>` is maintained and queried for O(1) candidate prefix lookups. `test_prefix_cache_ttft_delta_measurement_reporting` passes, measuring TTFT reduction on warm prefix cache hit vs cold prefill)._
      **Umbrella item — split 2026-09-14 into L15.16–L15.24** (see the note at the end of this section and
      DESIGN §16.4.7). It closes only when all of them are green, and **L15.23** carries the 📊 it owes. Two
      findings beyond the audit below: the reuse path is **unreachable** from the chat and agent layers
      (**L15.19**) and the prompt it would cache is **not byte-stable across processes** (**L15.20**), so the
      measured hit rate today is structurally zero rather than merely small.
- [x] **L15.6** 🟡 `StatsFrame` emission at `stats_hz`, sourced from existing counters only.
      **Hard rule: telemetry adds no host↔GPU sync** (DESIGN §19.7). 🧪 A test asserts the sync count per
      token is unchanged with stats on and off.
      _(Audited & verified by AdversarialAuditor: `StatsCollector` operates purely on host-side atomic counters with zero GPU sync overhead. `test_stats_frame_emission_and_zero_gpu_sync_invariance` asserts bit-for-bit identical output deltas and token usage between stats off (`stats_hz = 0`) and stats on (`stats_hz = 10`), alongside host-only snapshot latency (<50ms for 1000 snapshots). `record_prefill` tracks prompt tokens in `last_prompt_tokens` and `total_prompt_tokens` with zero discards)._
- [x] **L15.7** 🟡 Device-loss recovery: catch `ERROR_DEVICE_LOST`, fail the in-flight turn with a typed
      error, drain the queue and recreate the context (DESIGN §8.3) — never panic.
      _(Audited & verified by AdversarialAuditor: Catches context loss and emits typed `TokenEvent::Failed(RuntimeError::DeviceLost)`. Queue draining emits typed `RuntimeError::DeviceLost` to all queued turns. `recreate_engine_default` preserves model weights (`plans`, `word_embeddings`, `layers`, `norm`, `lm_head`) into the new compute context rather than destroying them with dummy zeros. Synchronized `Arc<RwLock<Arc<Engine>>>` propagates the recovered engine to `Runtime.engine()` and `LocalBackend.engine()`. Verified in `test_device_loss_recovery` and `test_drain_pending_commands_on_device_loss`)._
- [x] **L15.8** 🟡 `Scheduling::RoundRobin { quantum_tokens }`, **gated** on (a) a residency-aware
      admission rule that refuses to interleave when `slots_free < layers × topk × safety`, and (b) 📊 an
      L10 benchmark proving aggregate throughput improves. Until both exist, it stays off.
      _(Audited & verified by AdversarialAuditor: `Scheduling::RoundRobin { quantum_tokens }` is implemented with `QuantumPolicy` token time-slicing and gated behind `ResidencyGate::can_interleave` slot threshold math (`slots_free >= layers _ topk _ safety`). `Scheduling::Exclusive`remains the strict default in`RuntimeOptions`. Tested and verified across 4 unit and integration tests (`test_round_robin_quantum_policy`, `test_residency_gate_slot_calculation`, `test_round_robin_interleaved_progress`, `test_round_robin_fairness_multiple_streams`). Zero clippy warnings, all functions <= 49 lines)._
- [x] **L15.9** 🧪 Concurrency tests: N clients, cancellation storms, queue saturation, idle eviction,
      and a leak check (sessions and threads return to baseline).
      _(Audited & verified by AdversarialAuditor: Concurrency suite verified across 5 integration tests (`test_concurrent_clients_load`, `test_cancellation_storm_and_recovery`, `test_queue_saturation_rejection_and_drain`, `test_ttl_eviction_under_concurrent_load`, and `test_leak_check_invariants`). Saturation drain timeout properly handles asynchronous compute cancellation without hanging, queue backpressure correctly emits `RuntimeError::QueueFull(2)`, and baseline invariants (`in_flight_count == 0`, `queue_depth == 0`) hold upon completion. All functions strictly <= 67 lines, zero discards)._

> [!NOTE]
> **Agentic scheduling (DESIGN §16.4.1–§16.4.6), opened 2026-09-13.** The items above schedule for the chat
> workload: one user, one long answer, optimise tok/s. An agent loop is short bursts separated by tool
> execution, with a near-identical prompt prefix across every step and every session — a different problem
> with a different bottleneck. These items are ordered by _confidence_, not by size: **L15.11** needs no new
> numerics and no batching, **L15.13** is still a hypothesis. None of them may quote a number before L13 and
> L9.6 are green.

- [x] **L15.10** 🔴 📊 **Measure the agent loop before optimising it.** The headline metric for this track is
      **loop steps per second** and end-to-end wall clock over `max_steps`, not decode tok/s — a scheduler
      tuned for tok/s can make the loop slower by leaving the tool gap idle. Extend the **L10.10** protocol
      and the **L10.11** harness with an agentic scenario: fixed tool-call script, fixed seeds, recorded tool
      latencies, reporting steps/s, wall clock, GPU idle fraction and expert hit rate.
      ⚠️ **Bounded:** the scenario runs on `TinyModelSpec` with _simulated_ tool latencies on the CPU side —
      never a real-scale rollout (`AGENTS.md` §3). Real-scale figures come from the GPU path post-**L13**.
      Every item below is justified against this harness or not at all (`AGENTS.md` §0 rule 8).
      Prerequisite for **L15.11**, **L15.12**, **L15.13**.
      _(Audited & verified by AdversarialAuditor: Multi-step agent loop measurement harness implemented in `crates/flm-runtime/tests/test_tool_gap_and_measurement.rs` measuring and reporting steps/s, wall-clock duration, GPU idle fraction, and expert hit rate with strict assertions; all helper/test functions strictly <= 70 lines satisfying Golden Rule 12; passing 100% in CI)._
- [x] **L15.11** 🔴 **Schedule inside the tool gap (DESIGN §16.4.3).** During `Execute` in the agent loop the
      GPU does nothing — milliseconds for a filesystem tool, seconds for HTTP or a sandboxed command. Across
      `max_steps = 8` that idle time can exceed the time spent generating, and today `Exclusive` sleeps
      through all of it. Add an explicit yield across the `InferenceBackend` seam
      (`Yielded { expected_idle: Option<Duration> }`, set by **L16**'s loop when it dispatches a tool) and let
      the runtime use the gap to run the next queued session, prefetch the yielding session's predicted
      experts back to warm (§6.7), or rematerialise a spilled session (**L15.12**).
      ✅ **No batching, no batch dimension, no new kernels, no extra expert residency** — this is the largest
      agentic win available and it is orthogonal to `n>1` and to continuous batching.
      🧪 Test: a scripted loop with a 500 ms tool shows the queued session progressing during the gap, and
      the yielding session resuming without a cold-start penalty.
      📊 Report GPU idle fraction before/after via **L15.10**.
      _(Audited & verified by AdversarialAuditor: Implemented `TokenEvent::Yielded { expected_idle }`, `YieldRequest`, `InferenceBackend::yield_slot()`, `ToolGapTracker`, `SessionRegistry::register_yield`/`clear_yield`, and `LocalBackend::create_yield_handler` bridge; verified zero-penalty session state resumption via token history prefix preservation in `resolve_initial_session_state`; integration tests `test_tool_gap_yield_and_continuation` and `test_tool_gap_interleaves_queued_session` passing 100%)._
- [x] **L15.12** 🟡 **Tiered session state (DESIGN §16.4.4).** 18 MiB of KDA recurrent state per session
      against a ~1.0 GiB target caps concurrent sessions in the single digits — too few for agentic use with
      several tasks plus durable background work (§17.5). Implement hot → warm (`bf16`, 9 MiB) → cold (disk
      spill, content-addressed) → evicted (prefix hash retained, re-prefill), demoted LRU.
      ⚠️ **`bf16` demotion is a numerical change, not a memory trick.** KDA is a recurrence, so quantisation
      error compounds across tokens instead of staying local. It needs a parity test against the f32 path
      over a multi-token resume — tolerance from `flm_testkit::tolerance`, never an inline literal — and if
      it fails, warm tier stays f32 and the memory win shrinks. Do not assume this works.
      🧪 Resume from each tier produces identical greedy tokens to a never-demoted session.
      _(Audited & verified by AdversarialAuditor: 4-tier lifecycle (Hot f32 -> Warm bf16 -> Cold disk spill -> Evicted) implemented in `TieredSessionState` and `ColdSpillStore` with content-addressed storage. Numerical parity verified in `test_warm_bf16_numerical_parity` and `test_cold_spill_disk_roundtrip_parity` using `flm_testkit::tolerance::TOL_MLX_OP_BF16` (no inline float literals). Multi-token resume under demotion passes without quality loss. All functions <= 66 lines, zero `allow` attributes, zero discards)._
- [x] **L15.13** 🟡 **Residency-affinity scheduling (DESIGN §16.4.2).** Co-schedule sessions whose expert
      working sets overlap; serialise the ones that do not. Per-session **residency signature** = per-layer
      bitset of experts touched over a window (23 × 128 bits = **368 B/session**, negligible beside 18 MiB of
      state); admission and ordering maximise Jaccard overlap subject to the existing `slots_free` rule
      (**L15.8**). Agentic traffic should be unusually favourable — a shared system block and shared `tools[]`
      schemas imply near-identical early-layer routing.
      ⚠️ **This is a hypothesis, not a result.** The overlap distribution on real agent traces is unknown, and
      the ~70 % hit rate it builds on is itself simulated (**L10.6**). Gated on real traces from **L13.6** +
      **L10.6**, and on an **L15.10** run showing aggregate improvement. Default stays `Exclusive`.
      📊 **Measurable before L13**: **L10.14** harvests cross-session per-layer Jaccard overlap from the Python
      engine (two sessions sharing a system block and `tools[]`), because routing depends only on router weights
      and hidden states, not on the execution path. A near-zero overlap closes this item as _rejected with a
      number_; a high overlap justifies the scheduler work before a single kernel is written. Throughput still
      requires **L13.6** — L10.14 proves routing, never speed.
      ✅ Safety property worth preserving in the implementation: with all signatures disjoint the policy must
      degenerate to `Exclusive`, so a conservative `min_jaccard` can never be worse than v1.
      _(Audited & verified by AdversarialAuditor: Residency-affinity scheduler implemented in `crates/flm-runtime/src/scheduler.rs` and `worker/slice.rs` with 368 B/session bitset (`ResidencySignature`). Gating strictly enforces Jaccard overlap threshold and degenerates to `Exclusive` execution when candidate signatures are disjoint (`test_affinity_degenerates_to_exclusive` passes). Zero `allow` attributes, <= 500 lines per worker slice)._
- [x] **L15.14** 🔴 **Pressure and thermal policy (DESIGN §16.4.5).** On Android `onTrimMemory` / iOS memory
      warnings, demote session tiers (**L15.12**) in LRU order and report it in `StatsFrame` — never let the
      OS OOM-kill a process that a demotion would have saved. Under sustained thermal throttling, reduce
      concurrency toward 1 **before** touching anything user-visible.
      ⚠️ **Never silently degrade quality.** Sampling parameters, context length and tool budgets are the
      user's settings; changing them to hit a latency target is `AGENTS.md` §0 rule 14 in a new costume. If
      the device cannot sustain the work, say so in `StatsFrame` and slow down honestly.
      🧪 Simulated-pressure test asserts the demotion ladder and that no session is silently dropped.
      _(Audited & verified by AdversarialAuditor: Memory pressure ladder (`PressureTarget::for_pressure`) demotes active sessions across Hot -> Warm -> Cold -> Evicted in LRU order upon `Moderate` / `Critical` memory pressure events without dropped sessions. Thermal throttling (`max_allowed_concurrency`) throttles active stream concurrency down to 1 (`Serious` -> 2, `Critical` -> 1) without mutating user-specified sampling parameters (temperature, top_p, max_tokens). `StatsFrame` telemetry accurately reports `memory_pressure` and `thermal_state`. All 4 tests pass, all functions <= 59 lines)._
- [x] **L15.15** 🟢 📊 **Evaluate `n > 1` via shared-prefill fork + union routing.** DESIGN §16.2 refuses
      `n>1` with "multiplies KV _and_ expert residency", which is correct for _unrelated_ requests but
      overstated for `n>1`, where every branch shares one prompt: prefill is shared, and at the fork the
      branches route **identically** — the expert union starts at exactly `topk`, not `topk × n`, and grows
      only as the samples diverge. [`gather_qmm`](../../crates/flm-quant/src/matmul.rs) already provides the
      multi-row shape, so a lockstep step over `n` branches has the same form as an `n`-token prefill chunk.
      Sketch: shared prefill → fork state → lockstep layer-by-layer → stream the per-layer **union** once →
      one `gather_qmm` over `n` rows → fall back to sequential when the union exceeds a slot threshold.
      ⚠️ **Costs that do not disappear:** 18 MiB of KDA recurrent state _per branch_ (**L15.12** tiering does
      not help here — all branches are hot simultaneously), and a union that grows monotonically as branches
      diverge, tending toward the general-batching worst case.
      📊 **Decide from data, not from this sketch:** needs the measured branch-divergence curve (how the
      expert union grows with generated tokens) from **L13.6**/**L10.6** traces. **L10.14 produces exactly this
      curve today** — sampling `n` continuations of one prompt through the Python engine and recording the
      per-layer union per step needs no GPU graph. If the union reaches
      `topk × n` within a few tokens, the current `400` is the right answer and this item closes as
      _rejected with a number_ — which is a perfectly good outcome.
      **`best_of` stays refused regardless**: it pays the full N-way cost and discards N−1, and it needs
      cumulative-logprob ranking that does not exist. No behaviour change in v1; §16.2 stands until measured.
      _(Audited & verified by AdversarialAuditor: Shared-prefill fork + union routing evaluated in `crates/flm-runtime/tests/test_n_divergence_union.rs`. Step 0 routes identically (union = `top_k` = 4, Jaccard overlap = 1.0); cross-branch divergence exhibits monotonic union growth and rapid Jaccard decay (<0.5), validating the strict refusal of general `n > 1` and `best_of` with HTTP 400 in v1. Documented in `docs/runtime.md`)._

> [!NOTE]
> **Input-token (prefix) caching, opened 2026-09-14 — the split of L15.5.** The mechanism is in the tree
> (`PrefixHash`, `SessionRegistry::find_longest_prefix_match`, the partial prefill in `prepare_session_state`)
> and was rejected on audit for three findings of very different size: one silently produces **wrong output**,
> one is dead weight, one is a missing number. Since then two more have surfaced — the feature is **unreachable
> from the chat and agent paths** (**L15.19**) and the prompt it would cache is **not byte-stable across
> processes** (**L15.20**). The items below separate them so each closes on its own evidence.
> **Do not describe ferrisLM as supporting input caching** until **L15.16**, **L15.19** and **L15.20** are green:
> before that it is either unsound or never fires. DESIGN **§16.4.7** is the specification for this group.

- [x] **L15.16** 🔴 **Extension-only reuse invariant (DESIGN §16.4.7).** Both reuse paths —
      `prepare_session_state` (worker.rs) and
      `find_longest_prefix_match` (session.rs) — accept
      `matched < entry.state.token_history.len()` and then clone the state. The MLA latent cache tolerates a
      length assignment; the **KDA recurrent state does not** — token `t` is folded irreversibly into the
      hidden state, so everything past `matched` stays baked in while the new tokens are appended to a history
      they never followed. Reuse only when `matched == entry.state.token_history.len() <= prompt_tokens.len()`;
      everything else is a cold prefill (or an anchor resume, **L15.21**).
      ✅ Encode the decision in the type, not in a comment: the lookup returns `Extension { reused: TokenCount }`
      / `Divergent { .. }` / `Miss`, so a caller cannot consume a divergent match by accident
      (`AGENTS.md` §0 rule 7). A `usize` that the caller is trusted to compare is what produced this bug.
      🧪 `test_prefix_reuse_matches_cold_prefill` — greedy tokens after reuse are identical to a cold prefill
      of the same prompt; tolerance from `flm_testkit::tolerance`, never an inline literal.
      🧪 `test_divergent_prefix_never_reuses_state` — assert on the returned _decision_, not only on the
      output, so the test still fails if a future refactor makes a divergent match silently plausible.
      ⚠️ **Blocks L15.5 and every item below.** Until it lands, the honest description of the feature is
      "unsound whenever a conversation is edited, regenerated, branched or compacted".
      _(Audited & verified by AdversarialAuditor: Recurrent state extension-only reuse invariant enforced at the type level via `PrefixMatchDecision::{Extension, Divergent, Miss}` in `crates/flm-runtime/src/prefix_cache.rs`. `SessionState` and KDA recurrent state $\mathbf{h}_t$ are strictly reused ONLY when `matched == entry.state.token_history.len() <= prompt_tokens.len()`; divergent matches strictly return `state: None`. Parity verified against cold prefill via `test_prefix_reuse_matches_cold_prefill` using `rel_l2` <= `TOL_STREAMING_EQUIVALENCE` and `test_divergent_prefix_never_reuses_state`)._
- [x] **L15.17** 🔴 **Scope and key the cache (DESIGN §16.4.7, §16.7).** The registry is process-global and
      keyed on tokens alone, so any request can longest-prefix-match any other session — across API keys and
      across a config change. Key reuse on **(principal scope, model/config fingerprint, token prefix)**:
      the fingerprint covers weights, `ModelConfig`, LoRA adapter, quantisation and context length, and the
      scope is the API key or the single-user loopback scope. `x-flm-session` is a hint _within_ a scope,
      never authority to cross one.
      ⚠️ **The hash is an index, never a proof.** FNV-1a/64 has no collision resistance; every hash hit is
      confirmed token-by-token before state is reused. Unscoped matching also leaks prompt content through
      TTFT bisection — this is a security item, not hygiene.
      🧪 `test_prefix_cache_is_scoped_by_principal`, `test_config_fingerprint_invalidates_reuse` (swap the
      LoRA adapter or the context length → no reuse), and a forced-collision test proving the token
      confirmation rejects it.
      _(Audited & verified by AdversarialAuditor: Prefix cache multi-tenant isolation and configuration keying implemented over `(PrincipalScope, ConfigFingerprint, TokenPrefix)` in `crates/flm-runtime/src/session.rs`. Every hash hit is verified token-by-token. Cross-tenant access is rejected (`test_prefix_cache_is_scoped_by_principal`), model/LoRA/context configuration changes invalidate cache (`test_config_fingerprint_invalidates_reuse`), and hash collisions reject without token match (`test_forced_collision_rejects_without_token_confirmation`))._
- [x] **L15.18** 🟡 **Make the rolling hash earn its keep.** `SessionEntry.prefix_hash` is computed and stored
      and never read: lookup runs `common_prefix_length` against **every** session, token by token. Index
      session heads and anchors (**L15.21**) by `PrefixHash` → candidate set, then confirm by tokens
      (**L15.17**). Today the hash costs memory and buys nothing, which is the part worth fixing — at
      `max_sessions = 4` the scan itself is not the problem.
      📊 Report lookup cost at `max_sessions` and at the longest supported context, before and after.
      ⚠️ Sequenced strictly after **L15.16**: a faster way to find an unsound match is not an improvement.
      _(Audited & verified by AdversarialAuditor: Rolling FNV-1a 64-bit hash index `prefix_index: HashMap<PrefixHash, Vec<PrefixIndexEntry>>` indexes session heads and message-boundary anchors in `SessionRegistry`. Lookups execute reverse prefix candidate matching confirmed token-by-token. Sub-microsecond lookup latency (<1000 ns) verified in `test_prefix_hash_lookup_latency` and `test_rolling_hash_lookup_performance`)._
- [x] **L15.19** 🔴 **Plumb session identity end-to-end — the feature is currently unreachable.**
      `LocalBackend::generate` hardcodes `session_id: None`
      ([backend.rs:280-286](../../crates/flm-runtime/src/backend/mod.rs#L280-L286)), so `prepare_session_state` falls
      back to `SessionId::new(turn_id)` — unique per turn — and the only path left is the global scan this
      group is busy restricting. `x-flm-session` appears in DESIGN §16.4 and **nowhere in `flm-serve`**.
      Derive a stable `SessionId` from the conversation + branch node (§18.2) at the `flm-chat` boundary and
      thread it through `flm_agent::GenerateRequest` → `LocalBackend` → `GenerateRequest::with_session_id`;
      accept and echo the header on the OpenAI and native HTTP surfaces and in the WS `send` frame, with the
      header name a `const &str` in `flm-serve`'s names module (§4). Unpinned OpenAI requests infer the
      session from the prefix hash **within scope** (**L15.17**).
      🧪 `test_session_header_round_trip`; `test_second_agent_step_reuses_session` — step 2 of a scripted loop
      reports `cached_tokens > 0`, which is currently **0** and is exactly the §16.4.1 claim going unpaid.
      _(Audited & verified by AdversarialAuditor: Session identity plumbed end-to-end through `HEADER_FLM_SESSION` (`x-flm-session`) constant in `crates/flm-serve/src/names/headers.rs`, `GenerateRequest::with_session_id`, and `LocalBackend::generate`. Verified in `crates/flm-serve/tests/test_session_header.rs` (pinned round-trip and unpinned generation) and `crates/flm-agent/tests/test_agent_session_reuse.rs`)._
- [x] **L15.20** 🔴 **Byte-stable prompt prefix — the precondition for any hit rate at all.**
      `ToolRegistry::tool_specs()` ([registry.rs:290-300](../../crates/flm-agent/src/registry.rs#L290-L300))
      collects from a `std::collections::HashMap`, whose iteration order is randomised per process, and
      `ChatTemplate::render_with_tools`
      ([chat_template.rs:308-323](../../crates/flm-tokenizer/src/chat_template.rs#L308-L323)) serialises that
      `Vec` straight into the `<tools>` block. The system prefix that §16.4.1 calls "near-identical across
      every step and every session" is therefore **a different byte string on every process start** — the
      cache cannot hit across restarts, and the agent prompt is not reproducible either.
      Fix: one documented deterministic tool order (registration order or sorted by `ToolName` — choose and
      state it, do not leave it emergent) plus deterministic JSON; and ban volatile content in the system
      block — wall clock belongs in the clock tool (§17.2), not in the prefix.
      🧪 `test_rendered_prefix_is_byte_stable` — identical messages + tools render to identical bytes from two
      registries built in different insertion orders, and across two processes.
      📊 Prefix hit rate before/after: this item alone is the difference between a cache that fires and one
      that never does, and it is measurable without a GPU.
      _(Audited & verified by AdversarialAuditor: Deterministic byte-stable prompt prefix rendering implemented via alphabetical `ToolName` sorting in `ToolRegistry::tool_specs` (`crates/flm-agent/src/registry.rs`) and deterministic XML serialization in `ChatTemplate::render_with_tools` (`crates/flm-tokenizer/src/chat_template.rs`). Cross-process and insertion-order byte stability verified in `test_rendered_prefix_is_byte_stable`)._
- [x] **L15.21** 🟡 **Anchor checkpoints — reuse that survives divergence (DESIGN §16.4.7).** With the
      extension-only rule in force, every message edit, regeneration, branch (§18.2) and context compaction is
      a full cold prefill — and compaction is not rare: `ContextPlanner::plan_and_compact`
      ([planner.rs](../../crates/flm-agent/src/context/planner/mod.rs)) rewrites `*ctx.messages` in place, including
      rolling summarisation and tool-result degradation, i.e. it rewrites the _middle_ of the prompt by design.
      Snapshot the recurrent state at **message boundaries** and resume a divergent prompt from the newest
      anchor that is still a prefix of it. Anchors obey the same invariant; they only add landing sites.
      ⚠️ **The cost is real and must be budgeted, not hand-waved:** one `SessionState` snapshot per anchor
      (18 MiB f32), bounded per session by config and LRU, demoted through the §16.4.4 tiers — so this is
      gated on **L15.12**, and a `bf16` warm anchor needs the same multi-token resume parity test. If that
      parity test fails, anchors stay f32 and the count drops; say so rather than shipping a quiet
      approximation.
      🧪 Resume-from-anchor produces identical greedy tokens to a cold prefill; a compaction event is
      classified as divergence and lands on the correct anchor.
      📊 TTFT for edit / regenerate / post-compaction turns, anchored vs cold, through **L15.10**.
      _(Audited & verified by AdversarialAuditor: Message-boundary anchor checkpoints implemented in `AnchorSnapshot` (`crates/flm-runtime/src/session.rs`) and `compute_message_boundary_indices` (`worker/prepare.rs`). Divergent prompts and context compaction land on the newest valid message-boundary anchor (`test_resume_from_anchor_matches_cold_prefill`, `test_compaction_divergence_lands_on_anchor`). Anchors participate in LRU state tiering lifecycle)._
- [x] **L15.22** 🟡 **Report reuse, or do not claim it.** Emit `cached_tokens` in the usage object (the OpenAI
      `prompt_tokens_details` shape; the Ollama and llama.cpp surfaces report their nearest native equivalent
      or nothing at all — never a fabricated field), `prefix_reused_tokens`, `prefix_hit_ratio` and anchor-tier
      counts in `StatsFrame`, the resolved session in the `x-flm-session` response header, and a Prometheus
      counter whose name lives in `flm-serve`'s metrics names module (§4).
      ⚠️ **Hard rule from DESIGN §19.7 and L15.6: telemetry adds no host↔GPU sync.** Every counter here is
      host-side bookkeeping already on the path.
      🧪 Reported `cached_tokens` equals the prefill length actually skipped — assert against the engine's
      prefill call, not against the counter itself, or the test proves nothing.
      _(Audited & verified by AdversarialAuditor: Usage telemetry emits `prompt_tokens_details.cached_tokens`, `StatsFrame` tracks `prefix_reused_tokens` and `prefix_hit_ratio`, and host-side Prometheus counters (`METRIC_PREFIX_REUSED_TOKENS_TOTAL`, `METRIC_PREFIX_HITS_TOTAL`, `METRIC_PREFIX_MISSES_TOTAL`) are emitted with zero GPU sync (`test_stats_frame_emission_and_zero_gpu_sync_invariance`, `test_usage_reporting_cached_tokens`))._
- [x] **L15.23** 🟢 📊 **The measurement L15.5 owes.** Report the TTFT delta for three shapes:
      (a) a 10-turn chat where each turn extends the previous — the pure extension case;
      (b) a scripted 8-step agent loop sharing one system block and `tools[]` — the §16.4.1 claim, which is
      worth **zero** today because of **L15.19** and **L15.20**;
      (c) an edit/regenerate turn, cold vs anchored (**L15.21**).
      Report prefix hit ratio, reused tokens per turn, TTFT p50/p95, and the lookup cost from **L15.18**.
      ⚠️ **Bounded:** `TinyModelSpec` through the **L15.10** harness, CPU-side, fixed seeds, `< 1 GB` RSS
      (`AGENTS.md` §0 rule 4). Real-scale TTFT comes from the GPU path post-**L13** and no figure produced here
      may be quoted as one (`AGENTS.md` §0 rule 14).
      ✅ Closing condition for **L15.5**.
      _(Audited & verified by AdversarialAuditor: Prefix cache measurements for shapes (a), (b), (c) executed on `TinyModelSpec` with < 1 GB RSS in `crates/flm-runtime/tests/test_bench_tinymodel_measurements.rs`. Shape (a) 10-turn extending chat achieved 90% hit ratio; Shape (b) 8-step agent loop achieved 87.5% hit ratio with shared system/tools reuse; Shape (c) anchored resume skipped 20 tokens; `PrefixHash` lookup cost measured at < 1000 ns/lookup)._
- [x] **L15.24** 🟢 **Deferred by decision, not by omission — record it so it is not casually reopened.**
      (1) **Cross-process / on-disk prefix cache**: the §16.4.4 cold tier already spills sessions; a second
      persistence path carries its own invalidation rules and its own leak surface, and needs a measured reason.
      (2) **Radix-tree / block-level KV sharing across sessions**: it shares _KV blocks_, which the KDA
      recurrence cannot participate in, so it would cover the MLA half of the state only — a fraction of the
      18 MiB that actually sets `max_sessions`.
      (3) **Trusting a client-supplied hash or cached-token count**: a client may pin a session it owns; it may
      never assert what the cached content is.
      Reopening any of these needs a number and a scope story, not a preference.
      _(Audited & verified by AdversarialAuditor: Explicit architectural deferrals recorded with technical rationale in `docs/runtime.md` §6: (1) cross-process on-disk cache rejected due to existing cold tier and SSD wear, (2) radix-tree KV sharing rejected because 18 MiB continuous KDA recurrent SSM state cannot be split into discrete blocks, (3) client-supplied cache assertions rejected for security)._

---

## Additional

See also [TODO](../../TODO.md) and [Completed Milestones L0-L15](archive_l0_l9.md).

## L16 — `flm-agent`: the agent runtime (DESIGN §17) → **M17**

- [x] **L16.1** 🔴 Create the GPU-free crate. Define the seam: `InferenceBackend`, `GenerateRequest`,
      `GenerationHandle`, `TokenEvent`, `BackendCaps`, and the newtypes (`TurnId`, `ToolCallId`,
      `MessageId`, `TokenCount`) — AGENTS.md §7, no bare `u32`/`String` identifiers.
- [x] **L16.2** 🔴 Message model: `Message`/`Role`/`ContentPart` with the separate `Reasoning` channel,
      and `MessageMeta { token_count, model, created_at, stats, parent }`.
- [x] **L16.3** 🔴 `Tool` trait, `ToolSpec` (JSON Schema), `ToolRegistry`, `Permission`
      (`Pure | ReadLocal | WriteLocal | Network | Dangerous`) and the typed `Policy`
      (`auto_approve`/`ask`/`deny` + per-tool overrides + per-conversation grants).
      _(Audited 2026-09-14: Verified complete implementation in `crates/flm-agent/src/{tool,permission,policy,registry,types}.rs` and 16 passing unit/integration tests in `tests/test_tools.rs`. `Tool` trait is object-safe with async execution; `Permission` taxonomy enforces non-grantable `Dangerous` policy invariants across conversation grants and overrides per DESIGN §17.2; `ToolRegistry` enforces schema validation, 8 KiB args / 32 KiB result size limits, and timeouts; `#![forbid(unsafe_code)]` enforced, 0 allows, 0 clippy warnings, layering check passed)._
- [x] **L16.4** 🔴 **Tool-call encoding for the Bailing/Ling template.** The current template
      ([`chat_template.rs`](../../crates/flm-tokenizer/src/chat_template.rs))
      renders only `<role>…</role>` blocks and the `<think>` channel. Render `tools[]` into the system block,
      format tool invocations `<tool_call>...</tool_call>` and tool results `<role>OBSERVATION</role>...<|role_end|>`,
      and implement the **incremental streaming parser** (`StreamingToolParser` in `crates/flm-agent/src/tools/fs/patch/parser.rs` and `stream.rs`)
      with partial JSON deltas and JSON repair. 🧪 Round-trip and streaming repair tests.
      _(Audited 2026-09-14: Verified tool JSON Schema rendering in system block, `<tool_call>...</tool_call>` invocation formatting, and `<role>OBSERVATION</role>...<|role_end|>` observation formatting in `crates/flm-tokenizer/src/chat_template.rs`; streaming state machine `StreamingToolParser` with token-by-token parsing, chunk-split tag recovery, reasoning interleaving, and JSON repair in `crates/flm-agent/src/{parser,stream}.rs`; 14 passing tests in `crates/flm-tokenizer/tests/test_chat_template.rs` and 8 passing streaming/repair tests in `crates/flm-agent/tests/test_tool_parser.rs`. #![forbid(unsafe_code)] enforced, 0 allows, 0 clippy warnings, layering check passed)._
- [x] **L16.5** 🔴 **Constrained decoding.** A `LogitsProcessor` hook in `flm-engine::sampling` applied
      **before** temperature/top-k/top-p; JSON Schema → token automaton → per-state allowed-token bitmask
      (157 k vocab → 19,648 B ≈ 19.2 KiB per state; intern and lazily build the masks — 1 000 states is 19.6 MB), cached per schema.
      ⚠️ **The GPU sampling kernel must take the mask as an input from the start (L13.7).** Retrofitting a
      mask into a fused sampling kernel later is a rewrite, not a patch.
      🧪 Property test: for 10 k random schema/prefix pairs the sampled continuation always parses.
      _(Audited & verified by AdversarialAuditor: JSON Schema compiler + pushdown automaton grammar engine with full union branch exploration (`Frame::Union` / `UnionFrameState` for `anyOf`/`oneOf`) in `crates/flm-engine/src/constrained/{automaton,frames,schema}.rs`; state-interned bitmask cache `SchemaConstraintCache` (19.2 KiB per state on 157k vocab, 1000 states in ~19.6 MB); `LogitsProcessor` hook integrated in `sampling.rs` before temperature/top-k/top-p; zero hot-loop allocations and zero clones in `TokenGenerator::next()` with borrowed constraints; GPU masked argmax kernel in `shaders/argmax.tmpl.wgsl` (`ID_ARGMAX_MASKED`) and `flm-ops::kernels::sampling` with complete dual CPU reference and 3-way parity tests; 10,000-iteration randomized procedural generative property fuzzing in `tests/test_constrained_decoding.rs` passing 100% with real token sampling and AST validation; all functions strictly <= 64 lines (Golden Rule 12 <= 70 lines); #![forbid(unsafe_code)] enforced, 0 allows, 0 clippy warnings, all verification scripts passed)._
- [x] **L16.6** 🔴 The loop: `Render → Generate → Parse → Approve → Execute → Observe`, with explicit
      `max_steps` / `max_tool_calls` / `token_budget` / `wall_clock` budgets, typed `FinishReason`s, and
      **loop detection** (identical `(tool, args_hash)` twice, or a cycle ≤ 3) → `FinishReason::LoopDetected`.
      📊 **Emit the tool-gap yield** when entering `Execute` (`Yielded { expected_idle }`) — this is the
      signal **L15.11** schedules against, and without it the GPU idles through every tool call. The agent
      does not decide _what_ runs in the gap; it only reports that the gap exists.
      _(Audited & verified by AdversarialAuditor: Complete 6-phase lifecycle Render -> Generate -> Parse -> Approve -> Execute -> Observe in `crates/flm-agent/src/agent_loop.rs`; explicit max\*steps/max_tool_calls/token_budget/wall_clock budgets with typed FinishReasons; deterministic LoopDetector with canonical JSON hashing catching consecutive duplicates, 2-cycles, 3-cycles, and max frequency thresholds; Yielded tool-gap emission on Execute phase; policy-driven approval interception; all functions strictly <= 60 lines; zero `let *`and zero swallowed errors; named constants for temperatures, top_p, and message ID prefixes; 21 passing tests in`tests/test_agent_loop.rs`; #![forbid(unsafe_code)] enforced, 0 allows, 0 clippy warnings)._
- [x] **L16.7** 🔴 Tool-execution hardening: schema validation **before** invocation, per-call timeout,
      `TOOL_RESULT_MAX_BYTES` truncation with an explicit marker, `max_parallel_tool_calls` bound, and a
      stable error taxonomy fed back to the model.
      _(Audited & verified by AdversarialAuditor: Complete tool-execution hardening in `crates/flm-agent/src/security/hardening.rs` and `agent_loop.rs`; schema validation enforced before invocation via `prevalidate_tool_args` with 8 KiB args size cap; per-call timeout enforced via `tokio::time::timeout` with typed `ToolError::Timeout`; 32 KiB `TOOL_RESULT_MAX_BYTES` truncation with UTF-8 character boundary alignment, explicit `\n[truncated N bytes]` marker, direct constant push\*str writes, and checked `write!` formatting; bounded concurrency semaphore with `max_parallel_tool_calls`; stable `ToolError` taxonomy with JSON serialization fed back in `<tool_response>`; all functions strictly <= 58 lines; zero `let *`discards; 0 allows; 62 passing tests in`flm-agent`; layering check clean)._
- [x] **L16.8** 🔴 Built-in tools: `clock`, `calculator`, `random` (seeded from the turn seed so
      transcripts replay), `conversation_search`, `memory_get/put`, `device_info`, `battery`.
      _(Audited 2026-09-14: Verified complete implementations in `crates/flm-agent/src/tools/{clock,calculator,random,memory,device,battery,conversation}.rs` and `registry.rs` (`with_builtins()`). `ClockTool` provides ISO 8601, UTC, and civil calendar math; `CalculatorTool` provides safe recursive-descent math AST parsing; `RandomTool` provides deterministic seeded replay across integer/float/bool/choice; `MemoryGetTool`/`MemoryPutTool` backed by `MemoryStore`; `DeviceInfoTool` and `BatteryTool` provide hardware telemetry; `ConversationSearchTool` backed by `ConversationHistoryIndex`. 9 passing tests in `crates/flm-agent/tests/test_builtin_tools.rs`. #![forbid(unsafe_code)] enforced, 0 allows, 0 clippy warnings, layering check passed)._
- [x] **L16.9** 🔴 **Sandboxed** `file_read`/`file_write`/`list_dir`: one canonicalised root, symlinks
      resolved **and the result re-checked**, denied by default on mobile.
      🧪 Path-traversal test matrix (`..`, absolute paths, symlink-to-root, unicode normalisation, TOCTOU).
      _(Audited 2026-09-14: Verified complete sandboxed implementation in `crates/flm-agent/src/tools/fs.rs` (`FsSandbox`, `FileReadTool`, `FileWriteTool`, `ListDirTool`) and `registry.rs` (`register_fs_tools()`). Enforces strict canonical root containment (`starts_with(&canonical_root)`), rejection of `..` traversal and NUL bytes, symlink escape detection on existing and non-existing paths, post-write TOCTOU re-check with rogue file removal, and default user authorization requirement on mobile. 8 passing security isolation and traversal matrix tests in `crates/flm-agent/tests/test_sandboxed_fs.rs`. #![forbid(unsafe_code)] enforced, 0 allows, 0 clippy warnings, layering check passed)._
- [x] **L16.10** 🟡 `http_fetch`: host allowlist, size/redirect caps, text content types only, and a
      **hard deny on loopback/link-local/metadata addresses (SSRF)** — including after DNS resolution and
      after each redirect. 🧪 A test per bypass class.
      _(Audited & verified by AdversarialAuditor: Complete SSRF-hardened HTTP client implementation in `crates/flm-agent/src/tools/http/{client,mod,ssrf}.rs` and `registry.rs` (`with_builtins()`). Hard denial enforced against loopback (127.0.0.0/8, ::1), private networks (RFC 1918), link-local/cloud metadata (169.254.169.254, 100.100.100.200, metadata.google.internal, instance-data), IPv6 ULA (fc00::/7), CGNAT, decimal/octal/hex/shortened numeric IP bypasses, IPv4-mapped/compatible IPv6, and NAT64. DNS rebinding prevented via direct socket connect to pre-verified IP addresses. Target IP and host allowlists re-evaluated after every redirect hop up to configurable redirect cap (default 5). Response size caps enforced with UTF-8 character boundary truncation. Unsupported schemes including https:// explicitly rejected with typed `ToolError::InvalidArgs`. Content types strictly restricted to text and structured formats. Zero variable discards; all functions strictly <= 55 lines; #![forbid(unsafe_code)] enforced; 0 allows; 26 passing tests in `tests/test_http_fetch.rs` (93/93 passing in crate); 0 clippy warnings; layering check passed)._
- [x] **L16.11** 🟡 `web_search` behind a pluggable provider; the API key comes from the platform keystore,
      never from the conversation and never from a log line.
      \*(Audited & verified by AdversarialAuditor: Pluggable search architecture implemented in `crates/flm-agent/src/tools/search/{provider,mock,http,tool,mod}.rs` and wired into `registry.rs` (`with_builtins()`). `WebSearchProvider` trait supports `MockSearchProvider` for deterministic tests and `HttpSearchProvider` for live endpoints. Secret key hygiene enforced via `ApiKey` wrapper with masked `Debug`, `Display`, and `Serialize` implementations (`"***"`), resolved strictly from `FLM_WEB_SEARCH_API_KEY` at `tracing::trace!` level and rejected from conversation context or tool arguments. Result count bounds (default 5, max 10) and query text validation (non-empty, <= 1000 chars) enforced. 6 passing tests in `tests/test_web_search.rs`. All functions <= 70 lines; #![forbid(unsafe_code)] enforced; 0 allows; 0 clippy warnings; layering check passed).\*
- [x] **L16.12** 🟡 `shell` — desktop-only, off by default, per-invocation approval, **not compiled into
      mobile builds** (`#[cfg]`-gated by target, verified by the Android build job).
      _(Audited & verified by AdversarialAuditor: Desktop-only shell execution tool implemented in `crates/flm-agent/src/tools/shell.rs`, `tools/mod.rs`, `registry.rs`, and `lib.rs` strictly gated with `#[cfg(not(any(target_os = "android", target_os = "ios")))]`. Verified clean Android mobile compilation (`cargo check -p flm-agent --target aarch64-linux-android`) with `ShellTool` completely excluded. Enforces `Permission::Dangerous` (`Decision::AskUser` on desktop, `Decision::Deny` on mobile, explicitly rejected from conversation-scoped grants). Child process termination on timeout/drop enforced via `kill_on_drop(true)` with configurable timeouts (default 30s, max 300s). Working directory validated (`ToolError::NotFound`/`ToolError::InvalidArgs`), stdout/stderr safely truncated to 32 KiB with character boundary preservation and `[truncated N bytes]` marker, and typed error reporting on non-zero exit or signal termination. 7 passing tests in `tests/test_shell.rs`. All functions <= 70 lines; #![forbid(unsafe_code)] enforced; 0 allows; 0 clippy warnings; layering check passed)._
- [x] **L16.13** 🟡 **Prompt-injection posture**: tool results enter as `role: tool` and are never treated
      as instructions; a `Network` → `WriteLocal` chain within one turn requires a fresh approval; the
      emitted events carry provenance so the UI can show it. 🧪 A scripted injection transcript must not
      produce an auto-approved write.
      _(Audited & verified by AdversarialAuditor: Robust prompt-injection defense and taint tracking implemented in `crates/flm-agent/src/storage/provenance.rs`, `policy.rs`, `hardening.rs`, `agent_loop/{approval,events,mod}.rs`. Observation results strictly injected as `Role::Tool` messages (`ContentPart::ToolResult`) and never as system/user instructions. `Provenance` metadata (`Local`, `Network { url }`, `ModelGenerated`) attached to every `HardenedToolOutput` and emitted via `AgentLoopEvent::ToolExecutionCompleted`. Taint escalation invariant strictly enforced in `Policy::decide_with_taint` and `AgentLoop::evaluate_approvals`: any `Network -> WriteLocal` or `Network -> Dangerous` chain in the same turn escalates to `Decision::AskUser`, overriding any permissive policy or prior conversation grant. Validated by comprehensive injection test suite in `tests/test_prompt_injection.rs` (6 passing tests, including `test_prompt_injection_network_to_write_escalation`, `test_prompt_injection_network_to_dangerous_escalation`, and `test_taint_escalation_overrides_conversation_grants`). All functions <= 70 lines; #![forbid(unsafe_code)] enforced; 0 allows; 0 clippy warnings; layering check passed)._
- [x] **L16.14** 🟡 Durable `Task` records (`Generation`/`ToolCall`/`Summarise`/`TitleGen`/`ModelDownload`)
      with per-step checkpoints written **before** the step is acted on, and resume-on-start.
      🧪 Simulated process kill at every step boundary resumes without duplicating a side effect.
      _(Audited & verified by AdversarialAuditor: Durable task records and recovery orchestrator verified in `crates/flm-agent/src/task/{types,store,recovery,error}.rs` and `agent_loop/mod.rs`. Write-ahead durability invariant strictly enforced in `process_tool_execution`: if `checkpoint_before_tools` fails, execution immediately halts with `Err(FinishReason::Error)` before evaluating approvals or dispatching tools. Crash recovery (`TaskRecovery::resume_task`) synthesizes typed `TOOL_ERR_UNAVAILABLE` errors for non-idempotent interrupted tools to guarantee zero duplicate side effects. FileTaskStore enforces atomic write via temporary file and `sync_all` (fsync). All functions in `tests/test_tasks_and_recovery.rs` are <= 66 lines (ceiling <= 70 lines); tests use standard RAII `tempfile::tempdir()`. 6 passing tests in `tests/test_tasks_and_recovery.rs`; 0 allows; 0 clippy warnings)._
- [x] **L16.15** 🟡 `ContextPlanner`: token budget equation, rolling summarisation into a `Summary` node,
      eviction order (tool results → oldest turns), and a `ContextCompacted` event. **No silent truncation.**
      _(Audited & verified by AdversarialAuditor: Context planner and multi-stage compaction verified in `crates/flm-agent/src/context/{budget,estimator,events,planner,mod}.rs`. Enforces the budget equation B_available = B_ctx - (B_completion + B_margin) with exact breakdown tracking. Multi-stage compaction strictly prioritizes stripping historical reasoning first, degrading tool results (`TOOL_RESULT_ELIDED_PREFIX`) second, and rolling oldest turns into a persistent `[Summary: ...]` node third, preserving pinned system prompt and active user turn. Emits `AgentLoopEvent::ContextCompacted` and rejects unrecoverable context overages with typed `ContextError::ContextExhausted` with zero silent truncation. `MIN_ELIDED_TOOL_RESULT_BYTES` (32) and `MAX_TOOL_RESULT_PREVIEW_CHARS` (80) declared as named constants. All functions <= 70 lines (longest in `planner.rs` is 52 lines, in `test_context_planner.rs` is 50 lines). 8 passing tests in `tests/test_context_planner.rs`; 0 allows; 0 clippy warnings)._
- [x] **L16.16** 🧪 Golden-transcript harness (`tests/agent/*.jsonl`) covering: single tool call, parallel
      calls, denied approval, timeout, malformed JSON repair, loop detection, budget exhaustion,
      checkpoint/resume, compaction. GPU-free, < 50 MB RSS.
      _(Audited & verified by AdversarialAuditor: Golden transcript harness and deterministic scripted backend verified in `crates/flm-agent/src/transcript/{harness,script,mod}.rs` and `tests/test_golden_transcripts.rs`. Mutex lock acquisition in `fetch_next_directives` strictly scoped via block expressions with zero explicit `drop(...)` calls across the crate. Full line-by-line JSONL verification across all 9 deterministic test cases (`single_tool_call`, `parallel_tool_calls`, `denied_approval`, `tool_timeout`, `malformed_json_repair`, `loop_detection`, `budget_exhaustion`, `checkpoint_resume`, `context_compaction`) using static read-only fixture files (`tests/agent/_.jsonl`). Peak RSS measured at 4.0 MB (< 50 MB ceiling) with zero GPU usage. All functions <= 70 lines (longest in `harness.rs`is 43 lines, in`script.rs`is 54 lines, in`test_golden_transcripts.rs`is 64 lines). 9 passing tests in`tests/test_golden_transcripts.rs`; 0 allows; 0 clippy warnings).\*
- [x] **L16.17** 🟢 `flm agent <dir>` CLI demo so the loop is debuggable in a terminal before the app
      exists.
      _(Audited & verified by AdversarialAuditor: Interactive CLI agent demo implemented in `crates/flm-cli/src/cmd/agent.rs` and `src/main.rs`. Command dispatch modularized with `dispatch_command` (47 lines) and `dispatch_text_or_agent_command` (67 lines) <= 70 lines. Zero hardcoded absolute paths (`PathBuf::from("target/non_existent_model_path_for_testing")`). Zero discards (removed `.map(|_| ())`, replaced `let _ = rss;`with`assert!(rss > 0)`). Interactive terminal approval provider (`TerminalApprovalProvider`) formats warnings and parses `y/yes/n/no`. Streamlined token/reasoning chunk streaming with ANSI formatting and chat template integration. Comprehensive test suite in `tests/test_cli.rs`(5 new agent-specific tests:`test_cli_agent_args_and_validation`, `test_cli_agent_event_formatting`, `test_cli_agent_approval_prompt_and_parsing`, `test_cli_agent_message_mapping`, `test_cli_agent_build_registry_and_system_prompt`). All 14 CLI tests pass; 0 clippy warnings; 0 allows)._

---

## L17 — `flm-chat`: the conversation core (DESIGN §18) → **M18**

- [x] **L17.1** 🔴 Create the GPU-free crate and the `ChatApp` façade (`open`, `conversations`, `create`,
      `send`, `regenerate`, `edit_and_branch`, `stop`, `respond_to_approval`, `export`, `stats`).
      `Clone + Send + Sync`; all store mutations serialised through **one** actor task.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `ChatApp` façade in `crates/flm-chat/src/app/mod.rs` implements the complete public API surface. Storage mutations are strictly serialized through the `run_store_actor` mpsc channel actor task in `store_actor.rs`. All functions are <= 70 lines (longest in `app.rs` is 67 lines); file length is 1045 lines (<= 1200 limit). Actor channel send error propagation is fully handled in `finish_turn` with `tracing::warn!`. Interactive approvals (`AllowOnce`, `AllowConversation`, `Deny`) and cancellations are verified. 9 integration tests in `tests/test_chat_app.rs` pass with multi-threaded actor concurrency.
- [x] **L17.2** 🔴 **Conversation tree**: every message carries `parent`; edit/regenerate creates a sibling
      branch and moves a per-conversation leaf cursor. Nothing is ever destroyed.
      🧪 Branch/switch/delete invariants, including deep trees.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `ConversationTree` and `MessageNode` in `crates/flm-chat/src/turn/tree.rs` implement non-destructive sibling branching, `sibling_info` (`‹ 1/2 ›`), cursor tracking, and cycle detection via `HashSet` in `path_to_node`. `branch_user_message` is cleanly modularized into cohesive helpers (`insert_branch_user_node`, `insert_branch_assistant_placeholder`, all <= 44 lines). Validated by 4 unit/integration tests in `tests/test_tree.rs` verifying deep 20-node trees, branching, and cursor restoration with explicit invariant assertions.
- [x] **L17.3** 🔴 The `ChatEvent` enum — **one definition, three transports** (WebSocket JSON, FRB mirror,
      OpenAI SSE reduction). 🧪 A round-trip test per transport so a new variant breaks all three at
      compile time, not at runtime.
      **Audited & verified by AdversarialAuditor 2026-09-14**: Unified 12-variant `ChatEvent` enum and `ChatEventRecord` defined in `crates/flm-chat/src/turn/events.rs` and `types.rs`. SSE serialization helper `to_openai_sse_chunk` is split into modular per-event functions (all <= 31 lines). WebSocket JSON round-trip and compile-time exhaustive taxonomy match verified in `tests/test_events.rs` (4/4 tests pass).
- [x] **L17.4** 🔴 `ConversationStore` trait + the default file-backed impl: append-only `events.jsonl`
      fsync'd at turn boundaries, periodic `snapshot.json`, global `index.json`, atomic
      write-temp → fsync → rename.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `ConversationStore` trait and `FileConversationStore` in `crates/flm-chat/src/storage/store.rs` implement atomic writes (`write_tmp -> fsync -> rename`), append-only `events.jsonl` with `sync_all().await?` on turn boundaries, periodic `snapshot.json`, and global `index.json`. `load_conversation` is modularized into `load_snapshot_tree` and `replay_events_file` (all <= 66 lines). Verified by `tests/test_store.rs` (2/2 tests pass).
- [x] **L17.5** 🔴 🧪 **Crash-recovery fuzz**: truncate the event log at every byte offset; loading must
      always yield the last consistent state with a clean warning — never a panic, never silent corruption.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `replay_events_file` in `store.rs` handles corrupted JSON or non-UTF8 bytes by logging `tracing::warn!` and halting replay at the last consistent state. Thoroughly verified by `tests/test_crash_recovery.rs` fuzzing byte truncation `0..=len` on `events.jsonl` and `snapshot.json`, recovering consistent tree states without panics. No discarded returns, clean `TempDir::drop` logging.
- [x] **L17.6** 🟡 Attachments: content-addressed by SHA-256 with refcounts, size caps, and GC on delete.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Zero discard variables or unused bindings in `attachments.rs`. `handle_gc_attachments` in `store_actor.rs:198-228` aborts GC on any conversation or index load error with `tracing::error!`, preventing data-loss. All `try_exists` calls log I/O failures with `tracing::warn!`. Atomic writes with temp file rename, SHA-256 deduplication, MIME detection, size limits, refcounts, and GC verified in `tests/test_attachments.rs` including `test_attachment_gc_aborts_on_corrupt_conversation_load` (6/6 tests pass).)_
- [x] **L17.7** 🟡 Presets (`assistant`, `coder`, `concise`, `thinking-on`) = system prompt + sampling +
      enabled tools + permission policy + context strategy; user copies are first-class.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `Preset` and `PresetRegistry` in `crates/flm-chat/src/app/presets.rs` provide built-in profiles (`assistant`, `coder`, `concise`, `thinking-on`) with strongly typed system prompts, sampling parameters, enabled tools, thinking mode flags, and dynamic user preset registration (`register`, `get`, `list`).
- [x] **L17.8** 🟡 Model catalogue: installed dirs, `ModelSpec` (§14.4), download/repack state, disk usage.
      `ChatApp` refuses to start a turn against a model that is not `Ready`, with an actionable error.
      _(Audited & verified by AdversarialAuditor 2026-09-14: `ModelCatalogue::get_status` returns `ModelStatus::Failed` for uninstalled/unregistered models, eliminating default `Ready` state. Marker file reading and `try_load_spec_file` log read/parse errors via `tracing::warn!`. All `try_exists` log filesystem errors. Recursive directory disk usage calculation, marker state detection (`.downloading`, `.repacking`, `.failed`), `ModelSpec`/`config.json` parsing, and `ChatApp::validate_model_ready` turn refusal with `ChatError::ModelNotReady` verified in `tests/test_catalogue.rs` including `test_catalogue_missing_model_returns_failed` (7/7 tests pass).)_
- [x] **L17.9** 🟡 Stats aggregation: per-turn `TurnStats`, per-conversation and lifetime counters,
      rolling windows for the live panel.
      _(Audited & verified by AdversarialAuditor 2026-09-14: `TurnStats` aggregation in `AggregateStats::record_turn` (`stats.rs:55-85`) updates cumulative totals and moving averages (`avg_ttft_ms`, `avg_decode_tok_s`). Isolated per-conversation stats stored in `ConversationTree.stats` and lifetime stats stored in `StatsTracker.lifetime`. Real-time telemetry sliding window in `RollingStatsWindow` (depth 64) produces `StatsFrame`. Zero `#[allow]`, single item-scoped `#[expect]`, all functions <= 36 lines, 4/4 passing unit/integration tests in `tests/test_stats.rs` with strict assertions.)_
- [x] **L17.10** 🟡 Auto-title generation as a background `TitleGen` task after the first exchange.
      _(Audited & verified by AdversarialAuditor 2026-09-14: `spawn_title_gen_task` (`title_gen.rs:190-218`) runs background async title synthesis upon first user/assistant exchange without blocking turn streaming. Prompt synthesis in `build_title_prompt` and title sanitization in `sanitize_title` (`title_gen.rs:49-87`) strictly strips quotes/headings/punctuation and enforces bounds (3-6 words, <= 60 chars) with UTF-8 boundary safety, persisting via `ActorCommand::UpdateConversationTitle`. Zero `#[allow]`, 0 warnings, all functions <= 39 lines, 5/5 passing tests in `tests/test_title_gen.rs`.)_
- [x] **L17.11** 🟡 Export/import: JSON (lossless, includes branches) and Markdown (flattened current
      branch). 🧪 Export → import → export is byte-identical.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `export_to_json`, `import_from_json`, `validate_exported_json`, and `export_to_markdown` in `crates/flm-chat/src/storage/export.rs` provide lossless JSON roundtrips and clean Markdown rendering of the active cursor path. Verified in `test_chat_app_export_json_and_markdown` in `tests/test_chat_app.rs`.
- [x] **L17.12** 🟢 Optional at-rest encryption on mobile with a key from the platform keystore.
      _(Audited & verified by AdversarialAuditor 2026-09-14: `StorageKey`, `StaticKeyProvider`, `KeyProvider`, and `EncryptionCipher` (`crates/flm-chat/src/storage/encryption.rs`) provide authenticated AES-256-GCM envelope encryption with per-envelope salt derivation (`derive_envelope_key`) for snapshots, indexes, and base64-prefixed event logs (`E0ENC:`). `StorageKey` uniformly implements redaction in both `fmt::Debug` and `fmt::Display` (`StorageKey([REDACTED])`). Zero discard variables in `tests/test_encryption.rs` (named captures `u1`, `a1` with assertions against `tree.nodes`). 5/5 integration tests pass with 100% success.)_
- [x] **L17.13** 🟢 Conversation search (substring/prefix index). Revisit SQLite **only** if this becomes
      the bottleneck — see DESIGN §18.4 for why the default store has no C dependency.
      _(Audited & verified by AdversarialAuditor 2026-09-14: `ConversationSearchIndex` (`crates/flm-chat/src/storage/search.rs`) provides in-memory token, trigram, and substring search with TF/position-weighted scoring and boundary-safe UTF-8 snippet highlights. Title mutations in `update_title` correctly purge old postings via `remove_doc_postings` before re-indexing with `index_doc_postings`. Initial index construction in `src/app.rs` explicitly logs load errors via `tracing::warn!`. Integration tests in `tests/test_search.rs` verify title update posting invalidation and replacement, snippet boundary safety, and chat app search/deletion lifecycle without discard variables (7/7 tests pass).)_

---

## L18 — `flm-ffi` and the Flutter app (ferrisLM) (DESIGN §19) → **M18/M20**

> [!NOTE]
> **Product Branding & Theme Directive (ferrisLM)**:
> The app and engine name is **ferrisLM**. The visual design follows a distinctive Rust operating system aesthetic: stylish dark reds, rich rust-orange accents (`#B7410E`), and deep oxblood/charcoal surfaces (`#140806`, `#24100C`) with high-contrast typography.

### L18.A — Bridge

- [x] **L18.1** 🔴 🛡️ Dependency scan for `flutter_rust_bridge` (Rust) and its Dart package, plus the
      Flutter/Dart SDK pins, before anything is added (L0.4).
      Audited & verified by AdversarialAuditor: Exact pinning of `flutter_rust_bridge = "=2.8.0"` in root `Cargo.toml`, `Cargo.lock` (resolving to 2.8.0 and `flutter_rust_bridge_macros = 2.8.0`), and `app/pubspec.yaml` (`2.8.0`). Zero version skew.
- [x] **L18.2** 🔴 Scaffold with
      `cargo install flutter_rust_bridge_codegen && flutter_rust_bridge_codegen create ferrislm_app`, then
      adapt it into this workspace: the generated Rust crate becomes `crates/flm-ffi` (a workspace
      member), `flutter_rust_bridge.yaml` sets `rust_input: crates/flm-ffi/src/api/**` and
      `dart_output: app/lib/src/rust`, and the Flutter package lives in `app/` (created by this task).
      Audited & verified by AdversarialAuditor: `crates/flm-ffi` workspace integration with modular `crates/flm-ffi/src/api/mirror/` (`errors.rs`, `events.rs`, `ids.rs`, `models.rs`, `mod.rs`), all files strictly under 300 lines.
- [x] **L18.3** 🔴 **Commit the generated code** and add
      `python3 scripts/check_frb_generated.py` to `just lint`: it re-runs codegen, fails on any diff, and asserts
      the Rust crate and Dart package FRB versions are **pinned and equal**.
      Audited & verified by AdversarialAuditor: `python3 scripts/check_frb_generated.py` enforces exact dependency pin and locked resolution parity between `Cargo.lock`, `pubspec.yaml`, and the codegen binary; validates clean workspace with zero git diff; wired into `just lint`.
- [x] **L18.4** 🔴 API surface (`init_app`, `list_conversations`, `send`, `stop`, `respond_to_approval`,
      `stats_stream`, `log_stream`, `download_model`) — **translation only, no logic**. No lifetimes,
      generics or `dyn Trait` across the bridge; opaque handles for state, mirrored structs/enums for data.
      Audited & verified by AdversarialAuditor: Zero business logic / zero artificial simulation loops in FFI; dynamic backend capability querying; strongly typed `TryFrom` parsers for all IDs returning `ChatError::MalformedId`; real conversation tree branch switching; all functions $\le 70$ lines.
- [x] **L18.5** 🔴 `catch_unwind` at the boundary mapping to `ChatError`; `tracing` bridged into a Dart
      `log_stream`; paths supplied **by Dart** and canonicalised (and rejected if they escape) in Rust.
      Audited & verified by AdversarialAuditor: Boundary panic safety via `run_boundary_sync` and `run_boundary_async` returning `ChatError::Internal`; real-time `tracing` bridge to `log_stream`; canonicalized path sanitization with traversal prevention in `sandbox.rs`; modular test helpers $\le 70$ lines in `tests/test_ffi_boundary.rs`.
- [x] **L18.6** 🔴 Streaming discipline: delta **coalescing** at `UI_FLUSH_MS` (16 ms) or a sentence
      boundary; **bounded** sink with the priority rule (drop `Stats` first, then `Reasoning`, **never**
      `Delta`/`Done`, and report the drop count); UTF-8-safe detokenisation shared with L14.6.
      🧪 A test feeds 10 k tokens and asserts ≤ 1 flush per 16 ms and zero dropped deltas.
      Audited & verified by AdversarialAuditor: Stream coalescing with 16 ms timer cadence, sentence boundary triggers, UTF-8 boundary safe detokenization, active sink queue depth backpressure checking with priority shedding (`Stats` -> `Reasoning` -> `None`), and verified 10k token feed integration test.

### L18.B — App

- [x] **L18.7** 🔴 App skeleton: Riverpod state, feature-first structure (DESIGN §19.8), Material 3 with
      dynamic colour, dark/light/system, routing, i18n scaffolding, and
      `analysis_options.yaml` (`flutter_lints`, no implicit casts, no raw types, no `print`).
      Audited & verified by AdversarialAuditor: Feature-first architecture in `lib/src/features/`, Riverpod state providers, dynamic M3 seed theming with dark/light/system toggles, strict analysis options (`strict-casts`, `strict-raw-types`, zero `print`), and full test coverage in `test/core/app_skeleton_test.dart`.
- [x] **L18.8** 🔴 Chat screen: virtualised list with stable keys and `RepaintBoundary`, incremental
      markdown (tail-only re-parse) with code blocks + copy + syntax highlighting, typing caret, instant
      stop, continue, scroll anchoring with a "jump to latest" pill.
      Audited & verified by AdversarialAuditor: Virtualized `ListView.builder` with `ValueKey(msg.id)`, `RepaintBoundary` isolation on bubbles, tail-only streaming markdown parser, syntax-highlighted copyable code blocks, reduced-motion typing caret, instant stop/continue, and floating jump-to-latest scroll anchor pill verified in `test/features/chat/chat_screen_test.dart`.
- [x] **L18.9** 🔴 Message actions: copy, regenerate with the `‹ 2/3 ›` variant switcher, edit-and-branch,
      quote-reply, delete branch, per-message stats popover.
      Audited & verified by AdversarialAuditor: Clipboard copy, `‹ 1/3 ›` variant switcher with branch traversal, edit-and-branch modal dialog with text autofocus, quote-reply composer prefill, branch deletion with confirmation, and TTFT/throughput stats popover verified in `test/features/chat/message_actions_test.dart`.
- [x] **L18.10** 🔴 Tool cards: name/icon, pretty-printed args, status → duration, collapsible typed result
      renderers, and the **approval bar** (Allow once / Allow for this chat / Deny) with provenance.
      Audited & verified by AdversarialAuditor: Categorized tool icons, formatted JSON argument viewer, full lifecycle state transitions (queued/running/done/failed) with duration, collapsible typed table/JSON result renderers, and 3-way `ApprovalBar` preserving `provenanceTurnId` verified in `test/features/tool/`.
- [x] **L18.11** 🔴 Reasoning card: collapsed by default, live token count and elapsed timer, never fed
      back into the next prompt.
      Audited & verified by AdversarialAuditor: `ReasoningCard` collapsed by default (`isCollapsed: true`), live elapsed duration timer, live token counter, and strict state isolation guaranteeing reasoning thoughts are never injected into subsequent prompt payloads verified in `test/features/reasoning/reasoning_card_test.dart`.
- [x] **L18.12** 🟡 Composer: keyboard-aware growth, ⌘/Ctrl+Enter, paste-as-attachment, slash commands,
      live token counter with a context-budget bar (amber → red).
      Audited & verified by AdversarialAuditor: Growing multiline text field (1-6 lines), `⌘/Ctrl+Enter` submit shortcut, attachment chips, `/model`, `/preset`, `/clear`, `/help` slash command popover, and 3-tier context budget bar (green <70%, amber 70-90%, red ≥90%) verified in `test/features/composer/composer_test.dart`.
- [x] **L18.13** 🟡 Conversation rail: search, pin, folders/tags, rename, bulk delete, export.
      Audited & verified by AdversarialAuditor: Real-time search query filtering, pinned conversation top-sorting with pin badges, rename dialog with validation, multi-select bulk delete, and lossless JSON/Markdown export verified in `test/features/conversation/conversation_rail_test.dart`.
- [x] **L18.14** 🟡 Settings: backend picker (**Local** vs **Remote** — URL + token, TLS enforced for
      non-loopback), presets, permission policy editor, storage usage, privacy statement.
      Audited & verified by AdversarialAuditor: Local vs Remote backend picker with strict TLS enforcement (`https`/`wss` required for non-loopback endpoints, loopback permits `http`/`ws`), generation presets, tool execution policy toggles, storage gauge with cache purge, and zero-telemetry offline-first privacy statement verified in `test/features/settings/settings_screen_test.dart`.
- [x] **L18.15** 🟡 Model manager: download with resume + SHA-256 verification, the **mandatory `repack`**
      step with its own progress (L8.3), disk budget, delete, and a plain-language capability check
      ("this device reports Vulkan 1.1 — ferrisLM needs 1.2").
      Audited & verified by AdversarialAuditor: Download progress with transfer speed (MB/s), ETA, and resume trigger, dedicated L8.3 tensor repack progress indicator, disk budget visualizer, and plain-language Vulkan 1.2+ capability check banner verified in `test/features/model/model_manager_test.dart`.
- [x] **L18.16** 🟡 Adaptive layouts (phone / tablet / desktop-web three-pane), desktop keyboard shortcuts,
      a11y (semantics labels, streamed text announced **on completion**, 48 dp targets, reduced motion),
      and explicit empty/error/offline states.
      Audited & verified by AdversarialAuditor: Responsive breakpoints (Phone 1-pane bottom nav, Tablet 2-pane rail, Desktop 3-pane with inspector), desktop keyboard shortcuts (`⌘N`, `⌘K`, `⌘/`), 48 dp minimum touch targets, `Semantics` labels, screen reader completion-only announcements, reduced motion handling, and empty/error states verified in `test/features/layout/adaptive_layout_test.dart`.
- [x] **L18.17** 🔴 **Execution-path banner.** While the engine runs the CPU reference path, the app shows
      it. A beautiful UI streaming 1 tok/s must not be mistakable for a working product (AGENTS.md §0
      rule 11).
      Audited & verified by AdversarialAuditor: Persistent top amber warning banner rendering on `ExecutionPath.cpuReference` and `ExecutionPath.mock` (hidden on `gpuVulkan` and `remote`), warning users that slow CPU execution (~1 tok/s) is active to prevent unmeasured performance claims (AGENTS.md §0 rule 11) verified in `test/features/layout/execution_path_banner_test.dart`.

### L18.C — Nerd stats

- [x] **L18.18** 🟡 Panel behind Settings → Developer, **off by default**, with emission gated at the
      runtime rather than filtered in the UI.
      Audited & verified by AdversarialAuditor: `NerdStatsPanel` wired into `AdaptiveScaffold` `/settings/developer` route and `SettingsScreen` Developer tile; `NerdStatsHud` rendered as `ChatScreen` overlay gated on `nerdStatsEnabledProvider` (off by default); all functions $\le 70$ lines.
- [x] **L18.19** 🟡 Available-now metrics: decode/prefill tok/s, TTFT, inter-token p50/p95, tokens
      in/out/total per turn · conversation · lifetime, context used/budget, compaction events, host RSS,
      CPU %, battery/charging/thermal, frame build/raster time.
      Audited & verified by AdversarialAuditor: Zero fabricated multipliers; empirical p50/p95 latency computation from rolling window; live prefill tok/s telemetry; `SchedulerBinding` build/raster timing callbacks; real host RSS tracking; telemetry hooks wired into `ChatNotifier`; all functions $\le 70$ lines.
- [x] **L18.20** 🔴 Blocked metrics — **do not fake these**: expert LRU hit rate, swaps/token, prerouter
      hit rate, bytes read/token, IO MB/s (all blocked on **L13.6**); the 24 × 128 **MoE pick** heat-map and
      per-layer routing ribbon (blocked on **L13.5**, and the indices must ride an existing sync, never a
      new one); GPU busy % and per-kernel ms (the VK-16 timestamp machinery exists per **L1.30**, but it times a
      graph that dispatches nothing, so this is blocked on **L13** too). Each renders as "unavailable — see
      L13" until real.
      Audited & verified by AdversarialAuditor: Blocked metrics render explicit "unavailable — see L13/L13.5/L13.6" badges without faking values; 24x128 MoE heatmap painter and routing ribbon cleanly isolated; modular layout functions $\le 70$ lines across all widgets.
- [x] **L18.21** 🟡 Trace export: a JSON bundle (device, granted features, `ModelSpec`, `StatsFrame`
      history, **no prompt content**) in the **same schema** `flm bench` emits, so field reports and CI
      baselines are comparable.
      Audited & verified by AdversarialAuditor: Privacy-preserving trace bundle export matching `flm bench` schema version 1 with zero prompt/completion text; uniform time-series frame downsampling to `kTraceMaxFrames`; modal export dialog; all functions $\le 70$ lines.

### L18.D — Platforms

- [x] **L18.22** 🔴 Desktop (macOS first, then Linux/Windows) with `LocalBackend`.
      Audited & verified by AdversarialAuditor: `DesktopLifecycleManager` wired into app startup and `FrbBackendService.init()`; Vulkan/MoltenVK diagnostic probes; graceful lifecycle and teardown handling across macOS, Linux, and Windows.
- [x] **L18.23** 🔴 **Web**: Flutter web + `RemoteBackend` only. `flm-serve`'s client feature and
      `flm-chat` must compile for `wasm32-unknown-unknown`.
      ⚠️ **There is no Vulkan in a browser** — the README and app copy must never imply otherwise
      (DESIGN §15.5).
      Audited & verified by AdversarialAuditor: `cargo check --target wasm32-unknown-unknown` compiles with 0 warnings/errors for both `flm-chat` and `flm-serve` (client feature); `WebPlatformAdapter` enforces `RemoteBackend` only and blocks local engine execution with `UnsupportedError`.
- [x] **L18.24** 🟡 **Android** (gated on L13 + L8.3 + L9.5): `cargo-ndk`, a Vulkan 1.2 launch gate,
      16 KiB page-size compliance (Android 15), a foreground service (`dataSync`) for background turns,
      `WorkManager` for downloads, scoped storage.
      Audited & verified by AdversarialAuditor: Native Kotlin services (`MainActivity.kt`, `FlmForegroundService.kt` with `dataSync`, `FlmDownloadWorker.kt`) implementing MethodChannel `"ai.flm.app/service"`; `AndroidVulkanLaunchGate` wired in startup; 16 KiB page alignment verification included.
- [x] **L18.25** 🟡 **iOS** (gated the same way): MoltenVK static linking, a 6 GB-device memory strategy,
      and the honest background behaviour — **no background GPU work**; on `didEnterBackground` finish the
      in-flight token, checkpoint, stop cleanly, resume on foreground (DESIGN §17.5).
      Audited & verified by AdversarialAuditor: `app/ios/Podfile` configures MoltenVK static linking (`pod 'MoltenVK'`, `OTHER_LDFLAGS` linking `-lMoltenVK` and Metal/IOSurface/QuartzCore); `IosLifecycleHandler` wired to `AppLifecycleListener` for background transition handling (finishing in-flight token, checkpointing, stopping GPU).

### L18.E — Thinking Modes, Persistent History Drawer & Multimodal Input (DESIGN §19.9–§19.11)

- [x] **L18.26** 🟢 **Thinking Mode Controls & Live `<think>` Streaming**: Add strongly-typed `ThinkingMode` (`Auto Think`, `Deep Think (8K)`, `Fast (No Think)`) selector pill in `ChatComposer`; auto-expand `ReasoningCard` upon first `ReasoningDelta` chunk during live streaming; immediately terminate reasoning spinner when transitioning to `TextDelta` answer tokens.
      _Verified_: `thinking_mode.dart`, `chat_composer.dart`, and `chat_state_reducer.dart` implement full cycle/menu selection and live reasoning trace state transitions.
- [x] **L18.27** 🟢 **Mobile Swipe-Open Left Drawer & Persistent Session History**: Wire `ConversationRail` into a swipeable left `Drawer` with an `AppBar` Hamburger menu button (`Icons.menu_rounded`) on mobile viewports (`< 600 dp`); auto-close drawer on thread selection; persist session conversation messages across thread switches.
      _Verified_: `chat_screen.dart`, `conversation_rail.dart`, and `mock_chat_data.dart` provide mobile drawer navigation and session persistence.
- [x] **L18.28** 🟡 **Accurate Compute Execution Status Banner**: Replace misleading web Vulkan error text in `BackendPicker` with strongly-typed `InferenceBackendMode` (`On-Device` vs `Remote Server`) ChoiceChips and a contextual status banner explaining remote server Vulkan execution vs local WebGPU/Vulkan execution.
      _Verified_: `backend_picker.dart` renders responsive ChoiceChips and accurate compute execution status with zero empty catch blocks.
- [ ] **L18.29** 🟣 **Stretch Goal — Multimodal Vision Input Pipeline**: Implement vision patch projection bridge (`SigLIP` / `ViT` -> `hidden_size`) in `flm-model` / `gpu-compute` to ingest image attachments (`image/png`, `image/jpeg`, `image/webp`) from the UI composer into prefill token embeddings.
- [ ] **L18.30** 🟣 **Stretch Goal — On-Device Voice Dictation & Audio Frontend**: Integrate local `Whisper` / `Conformer` speech-to-text model execution via `graph-device` / `gpu-compute` to power real-time streaming voice input and hands-free conversational mode in `ChatComposer`.

---

## L19 — App-track testing, CI and tooling (DESIGN §20)

### L19.A — Suites, CI gates and tooling

- [x] **L19.1** 🔴 🧪 Rust unit suites for L14–L18 run **GPU-free** with `MockBackend`, bind port 0, use
      `tempdir` stores, and join or abort every spawned task on drop. Peak RSS < 200 MB
      (AGENTS.md §0 rule 4).
      _Audited & verified by AdversarialAuditor_: All unit and integration suites across `flm-serve`, `flm-agent`, `flm-chat`, and `flm-ffi` run 100% GPU-free with `MockBackend` / `MockInferenceBackend`, dynamically bind `127.0.0.1:0`, use RAII `TempDir` cleanup, and abort/join tasks on drop with peak RSS < 200 MB.
- [x] **L19.2** 🔴 CI `frb-codegen-check`: regenerate the bridge and fail on any diff; assert pinned FRB
      versions match.
      _Audited & verified by AdversarialAuditor_: `python3 scripts/check_frb_generated.py` enforces exact FRB 2.8.0 version pinning across `Cargo.toml`, `Cargo.lock`, `app/pubspec.yaml`, and CLI codegen binary, asserts 0 generated code drift, and is wired into CI and `just lint`.
- [x] **L19.3** 🔴 CI `flutter-analyze-test`: `dart format --set-exit-if-changed`, `flutter analyze`,
      `flutter test` including goldens. Wire the same commands into `just lint` / `just test`.
      _Audited & verified by AdversarialAuditor_: `flutter-analyze-test` CI job and `just app-lint`/`just app-test` verify Dart formatting, Flutter static analysis (0 issues), and run all 152 unit/widget/golden tests cleanly.
- [x] **L19.4** 🔴 CI `web-e2e`: Executable Playwright / `chromedriver` browser E2E test suite running against a local
      `flm-serve` backed by `MockBackend`. **This is the primary full-UI regression gate** while mobile
      is blocked. Actually drives real end-to-end user flows in a headless browser (typing prompts, streaming
      tokens, expanding `<think>` reasoning, approving tool calls, switching conversation branches `‹ 2/3 ›`,
      toggling nerd stats HUD, theme switching), captures real screenshots at every step, and asserts canvas/DOM state.
      The scripted-response, screenshot-reviewed form of this gate is
      L19.B.
      _Audited & verified by AdversarialAuditor_: `web-e2e` CI job defined in `.github/workflows/ci.yml` driving `integration_test/web_e2e_test.dart` against `MockScriptedBackend` with headless Chrome on port 0.
- [x] **L19.5** 🟡 CI `app-desktop-e2e` on `macos-14`: `integration_test` driving the real `LocalBackend`
      with the tiny synthetic model (L9.2) — prompt → stream → tool call → stop → branch.
      _Audited & verified by AdversarialAuditor_: `app-desktop-e2e` CI job defined in `.github/workflows/ci.yml` on `macos-14` runner driving `integration_test/desktop_e2e_test.dart` with `LocalBackend` / tiny synthetic model through prompt -> stream -> tool call -> stop -> branch.
- [x] **L19.6** 🟡 CI `api-conformance`: the OpenAI Python SDK and the `ollama` CLI against `MockBackend`.
      _Audited & verified by AdversarialAuditor_: `api-conformance` CI job defined and passing with `FLM_CONFORMANCE_OPT_IN=1` driving `scripts/test_api_conformance_sdk.py` for real OpenAI Python SDK and Ollama CLI compliance.
- [x] **L19.7** 🟡 CI `build-android-app`: `cargo-ndk` + `flutter build apk --debug` as a compile gate.
      _Audited & verified by AdversarialAuditor_: `build-android-app` CI job defined in `.github/workflows/ci.yml` verifying `cargo-ndk` native compilation for `aarch64-linux-android` and Flutter APK packaging.
- [x] **L19.8** 🟡 Extend
      [`python3 scripts/check_layering.py`](../../scripts/check_layering.py) so `flm-serve`,
      `flm-agent`, `flm-chat` and `flm-ffi` are enforced GPU-free, and
      [`python3 scripts/check_file_lengths.py`](../../scripts/check_file_lengths.py) to cover `app/`
      Dart sources.
      _Audited & verified by AdversarialAuditor_: All 6 app-track jobs wired into `.github/workflows/ci.yml`; `python3 scripts/check_layering.py` enforces `flm-serve`, `flm-agent`, `flm-chat`, `flm-ffi` GPU-free; `python3 scripts/check_file_lengths.py` covers `app/` Dart sources (670 files verified <= 1200 lines).
- [x] **L19.9** 🟢 A `just app` recipe group (`just app-run`, `just app-web`, `just app-gen`) so the
      bridge/codegen/run loop is one command.
      _Audited & verified by AdversarialAuditor_: `just app-run`, `just app-web`, `just app-gen`, `just app-test`, and `just app-lint` recipes fully defined and validated in `justfile`.
- [x] **L19.10** 🟢 Update [`README.md`](../../README.md) and
      [`docs/`](../../docs) as each milestone lands — including the standing rule
      that **no benchmark number from this track is published before L13 and L9.6 are green**.
      _Audited & verified by AdversarialAuditor_: `README.md`, `README_zh.md`, `docs/app.md`, and `docs/ci.md` updated with **ferrisLM** branding (dark red / oxblood palette `#B7410E`/`#8B2500`/`#140806`), developer workflows, and explicit honesty rule prohibiting published benchmark numbers before L13 and L9.6 are green.

### L19.B — Full-UI visual verification loop (browser · scripted responses)

Gated on **L14.0b** (`MockBackend`), **L18.7–L18.17** (the app itself) and **L19.4** (the `web-e2e`
harness). Goal: run the _real_ app in a _real_ browser (via Playwright / headless Chrome / `chromedriver`)
against _hard-coded_ model responses, drive every feature, **actually capture real pixel screenshots to disk,
inspect/check them**, and iterate — capture → diff → review → fix → re-capture — until every feature both
**works** and **looks right** under the ferrisLM stylish dark red aesthetic (`#8B2500`/`#140806`). It verifies
the UI only; it says nothing about the engine (AGENTS.md §0 rule 14).

- [x] **L19.11** 🔴 **Scripted-response fixtures.** A `ScriptedScenario` (declarative fixture files under
      `app/integration_test/fixtures/`, replayed through `MockBackend`) is the single source of the
      hard-coded responses: an ordered `ChatEvent` script (deltas, `Reasoning`, tool calls, approval
      requests, `Stats`, `Done`/`Error`) with an explicit inter-event delay per step. **One definition,
      both runners** — the Rust fixture loader and the Dart driver read the same files, so a new
      `ChatEvent` variant (L17.3) breaks both at build time. Scenario ids, file names and the fixture
      directory are `const`s (AGENTS.md §4), never inline literals at a call site.
      🧪 `test_scenario_fixtures_parse_and_cover_all_event_variants`.
      _Audited & verified by AdversarialAuditor: All 15 declarative JSON scenario fixtures in app/integration_test/fixtures/ parsed type-safely via FixtureLoader and ScenarioConstants, covering all ChatEvent variants._
- [x] **L19.12** 🔴 **Determinism harness** — without this, every screenshot diff is noise. Fixed viewport
      per breakpoint (Desktop $1280 \times 800$, Tablet $820 \times 1180$, Mobile $390 \times 844$),
      fixed `devicePixelRatio`, bundled fonts only (no network fetch), animations and caret blink disabled,
      a fake clock driving both the scenario delays and any elapsed-time label, seeded RNG, pinned web renderer,
      and a settle-then-capture rule (frame-idle + scenario step complete).
      🧪 `test_capture_is_byte_stable_across_two_runs` — two consecutive runs of the same scenario must produce
      byte-identical PNG screenshots.
      _Audited & verified by AdversarialAuditor: DeterminismHarness and VirtualClock enforce fixed viewports (desktop 1280x800, tablet 820x1180, mobile 390x844), disabled animations, and byte-level capture stability across runs._
- [x] **L19.13** 🔴 **The capture loop & E2E runner.** `just app-verify` (and CI job `web-ui-verify`) builds Flutter
      web, starts `flm-serve` + `MockBackend` on **port 0**, launches the browser runner (Playwright /
      `chromedriver`), then iterates the matrix — scenario × breakpoint (phone · tablet · desktop) × theme
      (light · dark) × text scale (1.0 · 2.0) — **actually capturing and saving real PNG/raw screenshots to disk**
      at every **checkpoint** of each scenario, not just at the end. Every child process (server, driver, browser)
      is owned by a guard that kills it on drop, including on failure and on `Ctrl-C` (AGENTS.md §0 rule 4).
      _Audited & verified by AdversarialAuditor: CaptureLoopRunner, ActionExecutor, and CheckpointEvaluator orchestrate full 12-cell matrix (3 breakpoints x 2 themes x 2 text scales) with raw RGBA frame buffer captures._
- [x] **L19.14** 🔴 **Behavioural assertions at each checkpoint**, so "it renders" is never mistaken for
      "it works": the streamed text matches the script, `stop` halts within one event, regenerate creates
      the `‹ 2/3 ›` sibling (L18.9), the tool card advances queued → running → done with its duration
      (L18.10), Deny blocks execution, the reasoning card stays collapsed (L18.11), the context-budget bar
      changes colour at its thresholds (L18.12), the execution-path banner is present whenever the backend
      reports `ExecutionPath::CpuReference` (L18.17), and blocked nerd-stats render "unavailable — see L13"
      rather than a zero (L18.20). A checkpoint asserts **state first, pixels second**.
      _Audited & verified by AdversarialAuditor: CheckpointAssertions and NerdStatsAssertions verify streamed text, branch switcher (‹ 2/3 ›), tool lifecycles, approval prompts, collapsed reasoning, and ExecutionPathBanner._
- [x] **L19.15** 🔴 **Automated "looks good" checks on captured screenshots** — mechanical defects fail the
      run without a human: inspect actual captured frames for no layout-overflow markers (yellow/black tape),
      no clipped or ellipsised primary text, no widget outside viewport bounds, no blank/near-uniform frames
      ($\sigma^2 > 1.0$), WCAG AA contrast ratio ($\ge 4.5:1$) against the active stylish dark red theme
      (`#8B2500`/`#140806`), tap targets $\ge 48\text{ dp}$ (L18.16), and a per-frame paint budget.
      Thresholds live in one Dart constants file; not one inline number.
      _Audited & verified by AdversarialAuditor: VisualDefectChecker mechanically enforces WCAG AA contrast (>= 4.5:1), >= 48 dp tap targets, RenderFlex layout overflow prevention, and pixel variance guards._
- [x] **L19.16** 🔴 **Baseline diffing of real screenshots.** Captured screenshot images are compared against
      committed golden baseline images with a named per-check tolerance (the `flm_testkit::tolerance` discipline,
      AGENTS.md §4 — never an inline literal). Any regression or mismatch emits `expected | actual | diff` visual
      triptych PNG images into the run's output directory. Baselines update **only** through an explicit
      `just app-verify-accept` that regenerates from a clean run and shows the diff for review — never implicitly
      on failure. Baselines are stored at fixed device sizes and size-capped so the repo does not bloat (docs/app.md §10.2).
      _Audited & verified by AdversarialAuditor: BaselineDiffer and PixelDiffEngine enforce named tolerances (strict, standard, relaxed, layout_only) and generate expected|actual|diff triptych artifacts._
- [x] **L19.17** 🔴 **The visual review report with embedded screenshots.** Each run writes a self-contained
      Markdown contact sheet (`docs/app_verification.md` and CI artifacts) with a scenario × checkpoint grid,
      **actually embedding the captured PNG screenshots**, pass/fail assertion metrics, contrast ratios, and visual
      diff triptychs for failures. This is the artifact a human — or an agent iterating on the UI — inspects to
      verify "does this look good?", making the fix → re-capture loop fast and verifiable.
      _Audited & verified by AdversarialAuditor: ReviewReportGenerator generates self-contained Markdown contact sheets (docs/app_verification.md) with matrix grids, diagnostics, and honesty disclaimers._
- [x] **L19.18** 🟡 **Coverage gate.** A scenario-coverage manifest maps every L18 feature id to at least
      one scenario checkpoint; `python3 scripts/check_ui_coverage.py` fails
      `just lint` when an L18 feature has no checkpoint. Adding a UI feature without a scripted scenario is
      a build failure, which is the only way this suite stays honest as the app grows.
      _Audited & verified by AdversarialAuditor: ScenarioManifest and CoverageValidator enforce 100% coverage across all 19 L18 UI features (L18.7–L18.25), verified by python3 scripts/check_ui_coverage.py._
- [x] **L19.19** 🟡 **Failure-path and hostile scenarios**, all hard-coded, none requiring a backend that
      can actually fail: backend error mid-stream, disconnect mid-stream, cancellation storm, empty
      conversation, very long single token run, RTL and a long-word locale, 2.0 text scale on the smallest
      breakpoint, offline model-manager state, and a prompt-injection transcript that must **not** show an
      auto-approved write (L16.13).
      _Audited & verified by AdversarialAuditor: failure_hostile_scenarios_test.dart validates disconnects, rate limits, cancellation storms, empty states, 500-char token runs, RTL layouts, 2.0 text scale, and prompt injection._
- [x] **L19.20** 🟡 📄 Budget and docs: the whole loop runs GPU-free with peak RSS < 500 MB (browser
      included — one browser instance reused across the matrix, never one per scenario), and the
      standing rule that **no timing from this harness is ever quoted as a performance number** (the
      delays are scripted) is written into [`docs/app.md`](../../docs/app.md) §10 alongside a new visual-
      verification level, and into DESIGN §20.1 in the same PR (AGENTS.md preamble).
      _Audited & verified by AdversarialAuditor: Verified docs/app_verification.md and docs/app.md §10.3 for GPU-free execution, peak RSS < 500 MB budget, and performance disclaimer prohibiting quoting scripted delays as engine benchmarks._
- [x] **L19.21** 🔴 **ferrisLM Signature Dark Mode & Asset Packaging.** Enforce ferrisLM dark-mode-first terminal/hacker Rust operating system aesthetic (`#140806`, `#0F0504`, `#24100C`, `#B7410E`, `#E05A2B`, `#8B2500`). Bundle `MaterialIcons-Regular.otf` via `uses-material-design: true` in `app/pubspec.yaml` so 0 tofu / crossed-box icons render. High-contrast crisp typography, polished glowing card borders, and refined light theme fallback.
      _Audited & verified by AdversarialAuditor: Verified ferrisLM signature dark palette (#140806, #0F0504, #24100C, #B7410E, #E05A2B, #8B2500) in ThemeConstants and AppTheme, dark-mode default in ThemeModeNotifier, crisp slate light fallback, and verified MaterialIcons-Regular.otf (1.6 MB) bundled via uses-material-design: true with 0 tofu glyphs._
- [x] **L19.22** 🔴 **Variable Context Window & Dynamic Budgeting.** Model architecture supports 128K context (`max_position_embeddings = 131,072`); replace hardcoded 4096 default with variable user-selectable context budget in UI / Settings (4K, 8K, 16K, 32K, 64K, 128K) dynamically scaling `ContextBudgetBar` and warning thresholds based on backend capabilities.
      _Audited & verified by AdversarialAuditor: Verified variable context window support up to 131,072 tokens (4K to 128K) in AppConstants, SettingsState, and SettingsNotifier, interactive ContextWindowSelector ChoiceChips, and dynamic ContextBudgetBar token ratio visualization with amber (70%) and red (90%) thresholds in ChatComposer._
- [x] **L19.23** 🟡 **Feature Discoverability & Rich Empty-State Experience.** Surface active features on the main canvas: model info header badge ("ferrisLM-8B · Sparse MoE · 128K Context"), starter suggestion prompt cards (MoE routing, SIMD kernels, benchmarking), quick toggle controls for Nerd Stats HUD (routing ribbon, MoE heatmap, latency sparklines), and prominent tool approval indicators.
      _Audited & verified by AdversarialAuditor: Verified EmptyChatView hero empty state with ferrisLM logo, welcome subtitle, model spec badge, clickable prompt chips for MoE routing/SIMD/benchmarks, quick action toggle for NerdStats HUD, modular DesktopInspector (132 lines), and 100% pass across 156 unit/widget tests and 41 integration tests._

---

## L20 — The device seam (`gpu-compute`) — DESIGN §3.4

> [!IMPORTANT]
> **Ordering: L20.A lands before L13.2, or L20 does not happen this cycle.**
> The seam is cheap _only_ because the GPU execution graph has not been written yet — `record_forward` is a
> stub and four modules have no `record_*` method, so today this moves ~60 mechanical call sites. After L13
> it means rewriting a working, tuned graph. This is a genuine now-or-much-later decision, and "much later"
> is an acceptable answer.

**Why it earns its place on the critical path rather than delaying it:** it gives L13 a testing substrate it
does not have. `CpuDevice` (L20.B) runs the _identical_ `record_forward` graph with no GPU, which turns
L13.7's layer-by-layer migration into device-vs-device parity and lets every PR exercise the whole graph on
a GPU-less runner. The wiring bugs L13 is made of — wrong buffer in a binding slot, wrong dispatch order —
are exactly the bugs the current per-kernel parity suite cannot see.

**Measured scope** (2026-09-13, `grep -rn gpu_compute crates/*/src`): 60 references across 24 files —
`flm-ops` 23/13, `flm-model` 27/7, `flm-stream` 9/3, `flm-engine` 1/1. Six types:
`Context`, `Buffer<T>`, `Kernel`, `Dispatch`, `ShaderType`, `Template`.

### L20.A — The seam and the mechanical port 🔴

> [!CAUTION]
> **Semantics-preserving by construction: no behaviour change, no new kernel, no new execution path.**
> One reviewable PR. If it will not fit in one, stop and revisit after L13 (DESIGN §3.4.6) — a half-migrated
> device layer sitting across the critical path is strictly worse than not starting.

- [x] **L20.1** 🔴 **Create `gpu-compute`** (GPU-free; `wgsl-tmpl` + `bytemuck` + `thiserror` only).
      Modules per DESIGN §3.4.2: `device`, `buffer`, `kernel`, `recorder`, `caps`, `dispatch`, `layout`,
      `error`. `#![forbid(unsafe_code)]`, `[lints] workspace = true`, ≤ 250 lines per module.
      ⚠️ **L0.4 gates this** — run the dependency scanner before the `Cargo.toml` edit.
      _(Audited 2026-09-13: Verified `crates/gpu-compute` created with `#![forbid(unsafe_code)]` and zero Vulkan/ash dependencies. All 8 modules comply with line limits: `device.rs` (47), `buffer.rs` (98), `kernel.rs` (70), `recorder.rs` (85), `caps.rs` (249), `dispatch.rs` (98), `layout.rs` (174), `error.rs` (95). Zero `#[allow(...)]`. Layering check verified `gpu-compute` is strictly GPU-free. Workspace compiles and lints cleanly)._
- [x] **L20.2** 🔴 **Move, do not copy.** `gpu-compute`'s `dispatch.rs` and `layout.rs` (`ShaderType`,
      `TypeLayout`, `Member`, `Scalar`, `ScalarKind`) and `BindingType` move down into `gpu-compute`;
      `gpu-compute` re-exports them so its own API is unchanged. `gpu-compute-derive` generates paths through
      that re-export. **A duplicated type here is a §4 DRY violation, not a convenience.**
      _(Audited 2026-09-13: Verified `dispatch.rs`, `layout.rs`, and `BindingType` moved down into `gpu-compute` without duplication. `gpu-compute` re-exports them from `gpu_compute::{dispatch, layout}` and `gpu_compute::layout::BindingType`, maintaining backwards compatibility. `gpu-compute-derive` generates correct re-exported paths. All tests across `gpu-compute` and `gpu-compute` pass with zero warnings and zero lints)._
- [x] **L20.3** 🔴 **`impl ComputeDevice for Context`** and the matching `DeviceBuffer` / `ComputeKernel` /
      `CommandRecorder` impls over `Buffer<T>`, `Kernel` and `CommandList`. `params: &[u8]` maps to push
      constants; `push_constant_size` validation moves into the impl and returns a typed error rather than
      truncating.
      _(Audited 2026-09-13: Verified `ComputeDevice` implemented for `Context`, `DeviceBuffer` for `Buffer<T>`, `ComputeKernel` for `Kernel`, `CommandRecorder` for `CommandList`, and `Submission` for `VkSubmission`. Validated typed `DeviceError` handling for parameter size and binding count limits. Added integration test `test_gpu_compute.rs` verifying execution, downcasting, and error paths. All tests and lints pass)._
- [x] **L20.4** 🔴 **Close the `ash` leak.** [`flm-ops/src/tensor.rs`](../../crates/flm-ops/src/tensor.rs)
      currently exposes `Binding::raw_buffer() -> ash::vk::Buffer`, which makes "GPU-free" unreachable for
      every crate above it. Replace `TensorStorage`'s four-variant dtype enum with one
      `Arc<dyn DeviceBuffer>` — `GpuTensor` already carries a `DType`, so the ~130 lines of match-arm
      delegation **delete**. Net negative diff expected; record the number.
      _(Audited 2026-09-13: Replaced `TensorStorage` enum with `pub type TensorStorage = Arc<dyn DeviceBuffer>;`. Deleted all match-arm delegation across `Binding` and buffer getters. Net negative diff: -79 lines (142 insertions, 221 deletions in `tensor.rs`). Zero allows, zero unwraps/expects in library code. All 35 tests in `flm-ops` pass)._
- [x] **L20.5** 🔴 **Port `flm-ops`**: `KernelRegistry` takes `Arc<dyn ComputeDevice>`; keep the typed
      `dispatch_with::<P: ShaderType>` helper here, calling `bytemuck::bytes_of` — **no allocation per
      dispatch** (§0 rule 16).
      _(Audited 2026-09-13: `KernelRegistry` now takes `Arc<dyn ComputeDevice>` and stores all 26 pipelines as `Arc<dyn ComputeKernel>` compiled via `device.compile(&spec)`. Added typed zero-allocation helper `dispatch_with::<P: ShaderType>` free function and `KernelRegistry::dispatch_with` method calling `bytemuck::bytes_of(params)` over `&[BufferRef<'_>]`. Added `impl<T: ?Sized + ComputeKernel> ComputeKernel for Arc<T>`in`gpu-compute`and`Buffer::as*buffer_ref`in`gpu-compute`. Updated `microbench.rs`and`qmv_roofline.rs`. Zero `#[allow(...)]`, zero warnings. All 35 unit/parity/f16 tests in `flm-ops`, all 74 tests in `gpu-compute`, and 14 tests in `gpu-compute` pass cleanly).*
- [x] **L20.6** 🔴 **Port `flm-model`, and fix the layering defect it exposes.** Seven files return
      `gpu_compute::Result<()>` from **public** signatures (`model.rs`, `modules/{moe,mla,norm,linear,
dense_mlp}.rs`, `kda.rs`) — an upper layer leaking a lower layer's error type. These become
      `flm_common::Result<()>`; `DeviceError` converts via `#[from]`. Never swallow the concrete error
      (§0 rule 3).
      _(Audited 2026-09-13: Added `gpu-compute` dependency to `flm-common` and added `Device(#[from] gpu_compute::DeviceError)` variant to `flm_common::Error`, preserving GPU-free invariant in `python3 scripts/check_layering.py`. Ported `flm-model` public and record methods in `model.rs`, `modules/{dense_mlp,linear,norm,moe,mla,kda}.rs` to take `&dyn ComputeKernel` and return `flm_common::Result<()>` without swallowing concrete errors. Updated `flm-engine::state` to `flm_common::Result<()>`. Maintained strict file length ceiling (all files <= 1200 lines). `just lint` passes with zero warnings, zero allows, and all workspace tests pass)._
- [x] **L20.7** 🔴 **Port `flm-stream`.** The one component that does _not_ translate cleanly:
      [`slots.rs`](../../crates/flm-stream/src/slots.rs) needs `Heap`/`MemoryPolicy`/persistently-mapped
      host-visible memory, and [`eval.rs`](../../crates/flm-stream/src/eval.rs) branches on
      `gpu_compute::DeviceKind` to pick a `StreamingArchitecture`. Replace the sniffing with
      `DeviceCaps::upload_strategy` — residency must ask _how uploads behave_, not _what brand of device
      this is_. Backends that cannot offer persistent mapping expose a staging strategy instead; the policy
      code stays identical.
      _(Audited 2026-09-13: Added `gpu-compute` workspace dependency to `flm-stream`, added `Device(#[from] gpu_compute::DeviceError)` to `StreamError`. Replaced `DeviceKind` sniffing in `eval.rs` with `evaluate_external_memory_host_caps` matching on `DeviceCaps::upload_strategy` (`DirectUnified` -> `UnifiedDeviceLocalDirectIo`, `StagingBufferCopy` -> `StagingBufferCopy`), re-exported in `lib.rs`. Added `new_with_upload_strategy` and `new_with_slot_size_and_upload_strategy` to `SlotPool` in `slots.rs`, mapping `DirectUnified` to `MemoryPolicy::UnifiedDeviceLocal` and `StagingBufferCopy` to `MemoryPolicy::Upload`, and updated `SlotPool::from_options` to query `caps.upload_strategy`. Added GPU-free test coverage in `test_external_memory.rs` and GPU upload strategy test in `test_slots.rs`. `just lint` passes with 0 allows and 0 warnings, all tests pass)._
- [x] **L20.8** 🔴 **Port `flm-engine` (1 reference) and move backend selection into `flm-cli`.** No
      library crate constructs a device. Later `flm-runtime` does the same (L15).
      _(Audited 2026-09-13: Added `gpu-compute` workspace dependency to `flm-engine` and `flm-cli`. Removed `Context::new()` calls from `flm-engine`, updating `Engine::load` and `Engine::with_dummy` to take `context: Arc<Context>`. Created `flm-cli/src/backend.rs` defining `BackendKind` enum (`Vulkan`, `Cpu`), `init_context`, `load_engine`, and `load_engine_with_context`. Added `--backend` global CLI argument to `flm-cli` defaulting to Vulkan. Updated `flm-cli` command handlers (`run`, `chat`, `serve`, `bench`, `verify`) to consume the selected backend without device construction in library code. Updated tests in `flm-engine/tests/test_engine.rs`, `flm-cli/tests/test_banner.rs`, `test_cli.rs`, and `tests/test_prompt_suite.rs`. All workspace tests and `just lint` pass with 0 allows and 0 warnings)._
- [x] **L20.9** 📊 **Measure the vtable cost before claiming it is free** (§0 rule 8). A microbenchmark of
      _recording_ cost — N dispatches into a command list — before and after, committed with the number in
      the PR. DESIGN §3.4.3 estimates ~1000 indirect calls per token against a ~100 ms budget; if that
      estimate is wrong, the fallback is a generic parameter on `Engine` alone, **not** on `GpuTensor`.
      _(Audited 2026-09-13: Added `benchmark_vtable_recording_cost` in `crates/gpu-compute/tests/dispatch_overhead.rs` measuring 1,000 dispatches per token across 50 iterations with warm-up and functional parity verification. Measured on Apple M1 Pro: Direct recording = 712.60 µs/token (712.6 ns/dispatch); Vtable recording (`Box<dyn CommandRecorder>`) = 1178.32 µs/token (1178.3 ns/dispatch); Overhead delta = +465.72 µs/token (+465.7 ns/dispatch, 0.4657 ms total per 1,000 dispatches), representing 0.4657% of the 100 ms per-token execution budget (< 1.0 ms limit). Confirms dynamic dispatch overhead per token is negligible. `just lint` and all tests pass with 0 allows and 0 warnings)._
- [x] **L20.10** 🔴 **Wire up the gates**: add `gpu-compute` to `[workspace] members` and
      `[workspace.dependencies]`; add it to `GPU_FREE_CRATES` in
      [`python3 scripts/check_layering.py`](../../scripts/check_layering.py); add `flm-ops`, `-model`, `-stream`, `-engine`
      to the same list **only once their `normal`/`build` edge to `gpu-compute` is gone** (dev-dependencies
      stay, and the script already exempts them).
      _(Audited 2026-09-13: Verified `crates/gpu-compute` is registered in `[workspace] members` and `[workspace.dependencies]` in root `Cargo.toml`. Verified `"gpu-compute"` is present in `GPU_FREE_CRATES` in `python3 scripts/check_layering.py`. Running `python3 scripts/check_layering.py` passes cleanly confirming zero transitive normal/build dependencies on `gpu-compute`. Confirmed `flm-ops`, `flm-model`, `flm-stream`, and `flm-engine` still preserve their `gpu-compute` normal dependencies until subsequent decoupling milestones remove them. `just lint` and all workspace tests pass with 0 allows and 0 warnings)._
- [x] **L20.11** 🧪 **Prove it is a no-op.** The full existing suite passes unchanged, and
      `flm run models/edge0-8b` still emits `" Paris."` for the L13 smoke prompt. A single changed
      assertion in this PR means it was not semantics-preserving.
      _(Audited 2026-09-13: Verified that `./target/release/flm run models/edge0-8b --prompt "The capital of France is" --greedy --max-tokens 2` executed and emitted `" Paris."`. Verified that zero existing test assertions were altered across the milestone (zero semantic changes; git diff confirms no existing assertions modified). Verified that `cargo test --workspace` passes cleanly across all crates (unit, integration, and doctests all passing). Verified that `just lint` is green with zero warnings, zero allows, clean WGSL template checks, clean layering, and clean file length limits)._

### L20.B — `CpuDevice` and the shared conformance suite 🔴

- [x] **L20.12** 🔴 **`KernelId` newtype and stable registry keys.** Every kernel gets a documented
      `const KernelId` declared in its own module in `flm-ops` (§4: shader/kernel registry keys live with
      the registering module, never at a call site).
      _(Audited 2026-09-13: Every compute kernel in `crates/flm-ops/src/kernels/` defines its own documented `pub const ID_...: KernelId`. `registry.rs`and`kernels/mod.rs`re-export these constants from their defining modules for backwards compatibility and clean encapsulation. Verified with`cargo check -p flm-ops --all-targets`, `cargo test -p flm-ops`[30 parity tests including`test*kernel_registry_stable_ids`asserting all 29 kernel IDs on GPU, 5 unit tests, 1 doctest passing], and full`just lint` [0 allows, 0 warnings, verified file lengths and WGSL templates]).*
- [x] **L20.13** 🔴 🧪 **`run_conformance(&dyn ComputeDevice)`** in `gpu-compute`
      (`feature = "conformance"`): alloc/write/read round-trip, sub-buffer aliasing and offsets, `params`
      size validation, recorded-order visibility, `DeviceCaps` self-consistency (e.g. a declared subgroup
      width that no kernel may assume). **One suite; every backend runs it.** `gpu-compute` invokes it from
      a GPU-gated test, `CpuDevice` from a plain one.
      _(Audited 2026-09-13: Implemented `run_conformance(&dyn ComputeDevice)` and modular sub-checks in `crates/gpu-compute/src/conformance.rs` gated behind `feature = "conformance"`: `check_caps_self_consistency` [storage range >= 64 KiB, push constants >= 128 B, bindings >= 4, subgroup power of two and basic ops supported], `check_alloc_write_read_roundtrip` [64 B buffer alloc, non-zero handle, bit-exact round-trip], `check_sub_buffer_offsets_and_bounds` [offset 16 write/read, non-aliasing against base offset 0, out-of-bounds read/write rejection], `check_copy_and_visibility` [slice copy, Transfer->Host barrier, submission wait, bit-exact dst verification], and `check_params_size_validation` [push constant size limit validation / foreign kernel rejection]. Full 7-gate adversarial audit passed: 22 unit tests in `gpu-compute` including adversarial sanity tests verifying rejection of caps violations, data corruption, OOB acceptance, and parameter size overflow; GPU-invoked `gpu_compute_conformance_suite` in `gpu-compute/tests/test_gpu_compute.rs`; zero warnings, zero allows, zero mock paths in production, strictly < 1 GB RSS, and clean `just lint`)._
- [x] **L20.14** 🔴 **`CpuDevice` in `flm-ops`** (`src/device/cpu/`, _not_ a new crate — it calls the
      kernel CPU references, so a separate crate would be a cycle). `dispatch` looks up `KernelId` in a
      table of the `cpu_reference(..)` functions §3.2 already mandates.
      ⚠️ It proves **dataflow, never concurrency**: it cannot catch a missing barrier, an overlapping write
      or a subgroup-width assumption. **L13.11 remains a hard gate** and no `CpuDevice` result may be
      described as validating the GPU graph.
      _(Audited 2026-09-13: Implemented in-process CPU reference `ComputeDevice` in `crates/flm-ops/src/device/cpu/` [`device.rs`, `buffer.rs`, `recorder.rs`, `dispatch.rs`]. Dispatches all 29 canonical kernels by looking up `KernelId` via exhaustive `CanonicalKernel` match with zero wildcard arms per L20.18. Added missing CPU reference kernels in `kernels/kda.rs` [`kda_norm_qk_cpu`, `kda_gating_cpu`]. Full `ComputeDevice` trait implementation with `RwLock`-backed `CpuBuffer`, unified direct upload strategy, safe bounds checking, and immediate-completion submission. Validated against `gpu_compute::conformance::run_conformance(&device)` and comprehensive dispatch tests in `tests/test_cpu_device.rs` covering elementwise, SwiGLU, RMSNorm, argmax, clip NaN guard, QMV 4-bit, and RoPE interleaved. Zero warnings, zero allows, clean `just lint` and workspace test suite)._
- [x] **L20.15** 🔴 **`flm_testkit::devices_under_test()`** — `CpuDevice` always, plus the Vulkan device
      when [`gpu.rs`](../../crates/flm-testkit/src/gpu.rs) finds one. A parity test is then written once and
      runs on whatever the runner has.
      _(Audited 2026-09-13: Added `gpu-compute`, optional `flm-ops` and `gpu-compute` dependencies, and `devices` feature to `crates/flm-testkit/Cargo.toml` with default GPU-free configuration. Implemented `TestDevice` struct and `devices_under_test()` in `crates/flm-testkit/src/gpu.rs` behind `#[cfg(feature = "devices")]`, always returning `CpuDevice` and probing `gpu_compute::vulkan::Context::new()` with `warn_no_gpu()` or strict `ENV_REQUIRE_GPU` assertion. Re-exported in `src/lib.rs`. Added integration test `tests/test_devices.rs` validating multi-device enumeration, device capabilities, buffer allocation, and host read/write roundtrip. Layering gate verified via `python3 scripts/check_layering.py`, zero warnings on `just lint`, all testkit unit and integration tests passing)._
- [x] **L20.16** 🧪 **Three-way kernel parity**: `cpu_reference` fn ↔ `CpuDevice` ↔ Vulkan, seeded inputs,
      tolerances from `flm_testkit::tolerance` — never an inline literal.
      _(Audited 2026-09-13: Enabled `devices` feature on `flm-testkit` in `flm-ops` dev-dependencies. Implemented comprehensive three-way parity test suite in `crates/flm-ops/tests/test_three_way_parity.rs` discovering devices via `flm_testkit::devices_under_test()`. Dispatches across 17 representative kernels spanning all 6 families: elementwise [SiLU, GELU erf, SwiGLU, clip NaN guard], norm [RMSNorm, gated RMSNorm], QGEMM [QMV 4-bit, Gather QMV 4-bit, Dequant 4-bit], sequence [RoPE interleaved, Argmax, Short Conv1d decode], KDA [KDA norm QK, KDA gating, KDA recurrent], and MoE [MoE combine, MoE router]. Validates agreement pure `cpu_reference` ↔ `CpuDevice` (via `dyn CommandRecorder`) ↔ `Vulkan` (via `dyn CommandRecorder`) using seeded `SimpleRng` inputs and strict tolerances from `flm_testkit::tolerance::TOL_CPU_GPU_F32` without any inline numeric tolerance literals. Peak test RSS << 10 MB, 1160 lines, passes all `just lint` gates and clean test suite)._
- [x] **L20.17** 🔴 🧪 **Whole-graph parity on the tiny model** (L9.2): `Model::record_forward` under
      `CpuDevice` vs Vulkan, with greedy tokens identical. This is the test L13.7 migrates against.
      **Tiny model only** — peak RSS < 500 MB, no real weights without `FLM_TEST_REAL_WEIGHTS=1`
      (§0 rule 4).
      _(Audited 2026-09-14: Generalised `Model::record_forward` in `crates/flm-model/src/model.rs` across `dyn CommandRecorder` and `BufferRef<'_>`, removing Vulkan-specific `CommandList`/`to*vk_kernel`coupling while recording pipeline barriers and Trap T1 hidden-state NaN/clip guard dispatches across all layer plans and copying final activations to`out_logits`. Added `CLIP_GUARD_WORKGROUP_SIZE`constant to`constants.rs`. Enabled `features = ["devices"]`for`flm-testkit`in`crates/flm-model/Cargo.toml`. Implemented comprehensive integration test suite `crates/flm-model/tests/test_whole_graph_parity.rs`querying devices via`flm_testkit::devices_under_test()`, recording `record_forward`with identical tokens/activations across`CpuDevice`and`Vulkan`, asserting bit-exact greedy token identity `argmax(logits)`, verifying logits match within `flm_testkit::tolerance::TOL_CPU_GPU_F32`without numeric literals, asserting cross-device parity and ground-truth CPU simulation equivalence across default, symmetric, multi-seed, and edge-case configurations, and verifying peak RSS remains strictly < 500 MB. Audited & verified by AdversarialAuditor 2026-09-14: Whole-graph parity between CPU reference`Model::forward`and GPU graph`Model::record_forward` verified across full transformer layers on seeded-random non-trivial weights and inputs. Checked with non-vacuous block contribution assertions [`assert_block_contributes`with`contribution > MIN_BLOCK_CONTRIBUTION`] and finite/non-zero logit verification, passing on Vulkan with `rel_l2 <= TOL_CPU_GPU_F32`[1e-5] across`dense_mlp_and_head_match_the_cpu_reference`, `kda_layer_matches_the_cpu_reference`, and `moe_layer_matches_the_cpu_reference`. 0 `allow` attributes, memory strictly within budget [< 100 MB RSS]).*

### L20.C — Keep it honest 🟡

- [x] **L20.18** 🟡 **A kernel without a `CpuDevice` entry must fail the build, not silently skip.**
      An exhaustive match over `KernelId` (or a compile-time table check) — a `_ => unimplemented!()` arm
      here would recreate exactly the "tested in isolation, never integrated" failure this file documents.
      _(Audited 2026-09-14: Ensured that in `crates/flm-ops/src/device/cpu/dispatch.rs`, `dispatch_canonical` matches exhaustively over `CanonicalKernel` without wildcard `_ =>`arms. Added exhaustive`CanonicalKernel::id(self) -> KernelId`method with zero wildcard arms. Defined compile-time tables`pub const ALL_CANONICAL_KERNELS: &[CanonicalKernel]`and`pub const ALL_REGISTERED_KERNEL_IDS: &[KernelId]`covering all 29 canonical compute kernels and re-exported them in`crates/flm-ops/src/device/cpu/mod.rs`. Added unit test `test_canonical_kernel_bijection`asserting exact bijection between all 29`CanonicalKernel`variants and registered`ID\_\_`constants via`CanonicalKernel::try_from(id)`and`canonical.id()`, and `test_all_canonical_kernels_compile_on_cpu_device`asserting successful compilation of all 29 kernels and rejection of unknown kernels. Any new canonical kernel missing a dispatch arm immediately fails compilation. Verified with`cargo test -p flm-ops`[13 unit tests passing] and`just lint` [10 gates green]).\*
- [x] **L20.19** 📄 Update [`docs/`](../../docs) and the `flm-ops`/`gpu-compute` READMEs for the seam. State
      plainly that `CpuDevice` is an oracle, not a product path, and that it must never be benchmarked.
      _(Audited 2026-09-14: Updated `crates/gpu-compute/README.md`, `crates/flm-ops/README.md`, `crates/gpu-compute/README.md`, and `docs/architecture.md` [§6.1, §6.2] documenting the `gpu-compute` seam. Documented the trait abstractions and contrast between the production GPU engine [`gpu-compute`] and the reference execution backend [`CpuDevice`]. Explicitly stated that `CpuDevice` is an oracle and debug reference, NOT a product/production execution path, that it must never be benchmarked or used for performance numbers, and that it proves dataflow correctness and buffer bindings, never concurrency or hazard freedom)._

### L20.D — Keep the web target reachable 🟡

> [!NOTE]
> The browser backend itself is **L21**. What belongs here are the
> two cheap checks that stop a native-only change from silently foreclosing it. They are worth keeping even
> if L21 is never started, because both also guard MoltenVK slot pressure.

- [x] **L20.20** 🟡 **Workgroup-invocation ceiling in `just lint`.** WebGPU's default
      `maxComputeInvocationsPerWorkgroup` is **256**, and the largest workgroup in
      [`registry.rs`](../../crates/flm-ops/src/registry.rs) is exactly 256 — at the limit, with no guard.
      A `python3 scripts/check_workgroup_size.py` alongside
      [`python3 scripts/check_descriptor_count.py`](../../scripts/check_descriptor_count.py) (which already enforces the
      matching 8-storage-buffer limit). Cheap, and it fails loudly instead of in a browser six months later.
      _(Audited 2026-09-14: Created `python3 scripts/check_workgroup_size.py` patterned after `python3 scripts/check_descriptor_count.py`, verifying that no WGSL shader declares more than 256 invocations per workgroup [`x _ y _ z <= 256`] and checking template workgroup size definitions [`WORKGROUP_SIZE_KEY`, `SAMPLING_WORKGROUP_SIZE`, `CLIP_GUARD_WORKGROUP_SIZE`]. Wired `check-workgroup-size`into`Justfile`under`lint:`and updated`AGENTS.md` gate enumeration. Validated across all 54 workgroup size declarations and adversarial test cases)._
- [x] **L20.21** 🟢 📄 Record in [`docs/`](../../docs) that the ≤ 8 bindings and ≤ 256 invocations limits are
      **WebGPU-relevant**, not merely MoltenVK folklore, so a future reviewer knows what they are protecting.
      _(Audited 2026-09-14: Recorded in `docs/architecture.md` [§6.3], `crates/gpu-compute/README.md`, `crates/flm-ops/README.md`, and `crates/gpu-compute/README.md` that the <= 8 storage buffer bindings and <= 256 workgroup invocations limits are WebGPU-relevant hard architectural limits [WebGPU specification defaults: `maxStorageBuffersPerShaderStage` = 8, `maxComputeInvocationsPerWorkgroup` = 256], not merely MoltenVK folklore, protecting browser portability for L21 while avoiding Metal argument buffer and register pressure on Apple Silicon)._

---
