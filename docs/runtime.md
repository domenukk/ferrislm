# ferrisLM Runtime Architecture & Scheduling Specification

`flm-runtime` owns multi-session scheduling, the request queue, cancellation, session state tiering,
input-token prefix caching, recurrent-state reuse invariants, and the `InferenceBackend` seam between the
agent layer and the GPU execution graph.

This document is the normative specification for that crate, per docs/design/serve.md §16.4.1–§16.4.8, §16.7, §16.9
and `TODO.md` Tracks L15 and L33.

---

## 0. Ownership boundary — what this document covers

| Document                                                | Owns                                                                                                     |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| **`docs/runtime.md`** (this file)                       | `crates/flm-runtime`: session lifecycle, queue admission, cancellation, fairness, `SlotPool` interaction |
| [`docs/design/serve.md`](design/serve.md)               | Normative design of the HTTP/WS surface (docs/design/serve.md §16 mirror)                                |
| [`docs/serving.md`](serving.md)                         | Operator- and client-facing manual for `crates/flm-serve`: routes, schemas, error mapping                |
| [`docs/design/prefix_cache.md`](design/prefix_cache.md) | On-disk prefix cache container format, I/O backends, CoW forking (Track L33)                             |
| [`docs/agent_core.md`](agent_core.md)                   | Agent run model, the concurrency ladder, and the rung-4 preconditions (§7.5)                             |

`flm-serve` links `flm-runtime` directly (`crates/flm-serve/Cargo.toml`), so the multi-session scheduler, bounded command queue, cancellation, and prefix caching below serve CLI, app (`flm-ffi`), and HTTP/WebSocket (`flm-serve`) workloads alike.

---

## 1. Implementation status

Status is per symbol, verified by reading the file cited. "Implemented" means the code exists and a test
names it; "Specified" means the design is fixed here but no code implements it.

| Capability                                       | Status                                                                                      | Evidence                                                                                                                                                                                                                                                                              |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dedicated worker OS thread                       | Implemented                                                                                 | `crates/flm-runtime/src/runtime.rs:66-77`, thread name `flm-runtime-worker` (`runtime.rs:25`)                                                                                                                                                                                         |
| Bounded command queue + `QueueFull`              | Implemented                                                                                 | `runtime.rs:57`, `runtime.rs:273-287`; test `test_queue_backpressure_and_rejection`                                                                                                                                                                                                   |
| `GenerationHandle` cancel-on-drop                | Implemented                                                                                 | `crates/flm-runtime/src/handle.rs:69-76`; test `test_cancellation_within_one_token_on_drop`                                                                                                                                                                                           |
| `Scheduling::Exclusive` (default)                | Implemented                                                                                 | `crates/flm-runtime/src/config.rs:109-112`; test `test_default_scheduling_is_exclusive`                                                                                                                                                                                               |
| `Scheduling::RoundRobin`                         | Implemented, non-default                                                                    | `config.rs:113-117`, `crates/flm-runtime/src/worker/slice_queue.rs:164-224`; test `test_round_robin_fairness_multiple_streams`                                                                                                                                                        |
| `Scheduling::ResidencyAffinity`                  | Implemented, non-default, ungated by measurement                                            | `config.rs:118-126`, `crates/flm-runtime/src/scheduler.rs:75-94`                                                                                                                                                                                                                      |
| Residency admission gate                         | Implemented                                                                                 | `scheduler.rs:24-68`; test `test_residency_gate_slot_calculation`                                                                                                                                                                                                                     |
| Tool-gap yield                                   | Implemented                                                                                 | `runtime.rs:155-157`, `crates/flm-runtime/src/worker/mod.rs:128-133`; test `test_tool_gap_interleaves_queued_session`                                                                                                                                                                 |
| Session tiering Hot/Warm/Cold/Evicted            | Implemented                                                                                 | `crates/flm-runtime/src/session/entry.rs:210-272`; test `test_tiered_state_demotion_ladder`                                                                                                                                                                                           |
| Prefix match classification                      | Implemented                                                                                 | `crates/flm-runtime/src/prefix_cache/mod.rs:16-53`, `:224`; test `test_classify_prefix_match_decision`                                                                                                                                                                                |
| Tenant scoping and quotas                        | Implemented                                                                                 | `crates/flm-runtime/src/tenant.rs:134-345`; test `test_tenant_cannot_resolve_foreign_session`                                                                                                                                                                                         |
| Device-loss recovery                             | Implemented                                                                                 | `crates/flm-runtime/src/recovery.rs`; test `test_device_loss_recovery`                                                                                                                                                                                                                |
| Chunked prefill interleaving policy              | Implemented as policy object; **not wired into the prefill path**                           | `scheduler.rs:181-233`; `plan_chunks` has no caller in `worker/`                                                                                                                                                                                                                      |
| Deficit round-robin credits                      | Implemented (credit arithmetic)                                                             | `worker/slice/mod.rs:232-246`; tests `test_deficit_round_robin_credit_weight_arithmetic`, `test_deficit_round_robin_fairness_bound`                                                                                                                                                   |
| Cancellation of an in-flight GPU dispatch        | **Not implemented** (token-boundary only, §5.3)                                             | `crates/flm-runtime/src/worker/decode/mod.rs:185-206`                                                                                                                                                                                                                                 |
| Serving-layer use of the scheduler               | Implemented                                                                                 | `crates/flm-serve/Cargo.toml` links `flm-runtime.workspace = true`                                                                                                                                                                                                                    |
| `RadixKvCache` on the lookup path                | Implemented, but a **second state owner** (§12 item 2, `docs/design/prefix_cache.md` §10.2) | written by `register_radix_entry` (`registry.rs:480-499`), read at `registry.rs:797`, `:859-867` [verified 2026-09-21]                                                                                                                                                                |
| Own-session continuation without a clone         | **Not implemented** on the pinned path                                                      | `check_pinned_session_match` calls `tiered_state.fork_snapshot` (`registry.rs:934`) → `(**state).clone()` + `detach_device_state()` (`tiered_state.rs:774-799`); the non-cloning `take_hot_state` (`:818`) is reached only from `acquire_hot_session` (`worker/slice/mod.rs:526-551`) |
| Warm-tier CoW survives promotion                 | **Not implemented**                                                                         | `WarmMlaLayer.pages: Vec<Arc<[f32]>>` (`tiered_state.rs:113`) is copied per token by `reconstruct_mla_layer` (`:385-418`)                                                                                                                                                             |
| Cold spill in the aligned `.flmprefix` container | **Not implemented**                                                                         | `ColdSpillStore` uses `serde_json` into `spill_<id>_<hash>.json` (`tiered_state.rs:447-492`); the `.flmprefix` path (`prefix_cache/io.rs:364,448,622,705`) is reachable only from `prefix_cache/cache.rs`, which has no caller outside its own module                                 |
| Adapter-scoped prefix separation                 | **Not exercised in production**                                                             | `config_fingerprint: None` (`backend.rs:470`) → `from_config(…, None, None, …)` (`worker/prepare/mod.rs:459-466`) → digest fabricated from 8 fingerprint bytes (`registry.rs:469-478`)                                                                                                |
| Incremental per-turn tokenisation                | **Not implemented** — $O(M^2)$ per turn                                                     | `compute_message_boundary_indices` renders + BPE-encodes every message prefix (`worker/prepare/mod.rs:492-537`); `resolve_prompt_tokens` re-encodes from token 0 (`:206-231`)                                                                                                         |
| Tool schemas in the rendered prompt              | **Not implemented** — dropped                                                               | `LocalBackend::generate` carries no `tools` field (`backend.rs:464-486`); `rg -n "tools" crates/flm-runtime/src/worker/prepare/mod.rs` → 0 hits. See `docs/design/prefix_cache.md` §14                                                                                                |

For measured hardware throughput and latency results, see [`docs/roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md) and [`docs/design/benchmarks_results.md`](design/benchmarks_results.md).

---

## 2. Object model

```rust
// crates/flm-runtime/src/runtime.rs:40-47
pub struct Runtime {
    command_tx:    Mutex<Option<mpsc::Sender<WorkerCommand>>>,
    worker_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
    options:       RuntimeOptions,
    engine:        Arc<RwLock<Arc<Engine>>>,   // swapped on device-loss recovery
    stats:         Arc<StatsCollector>,
    in_flight:     Arc<AtomicUsize>,
}
```

Public entry points (`runtime.rs`): `new`, `from_engine`, `submit`, `yield_slot`,
`set_memory_pressure`, `set_thermal_state`, `snapshot_anchor`, `stats`, `in_flight_count`, `shutdown`.
`Drop for Runtime` calls `shutdown` (`runtime.rs:354-358`), so a dropped runtime always joins its worker.

`WorkerCommand` (`crates/flm-runtime/src/worker/types.rs`) is the only thing that crosses the thread
boundary: `Generate`, `YieldSlot`, `SetMemoryPressure`, `SetThermalState`, `SnapshotAnchor`, `Shutdown`
(`worker/mod.rs:80-125`).

`TokenEvent` (`crates/flm-runtime/src/types.rs:539-586`) is the only thing that comes back:
`Accepted { queue_pos }`, `Queued { .. }`, `Prefilled { .. }`, `Delta { text, token, logprob }`,
`Reasoning { .. }`, `Yielded { .. }`, `Stats(StatsFrame)`, `Done { reason, usage }`,
`Failed(RuntimeError)`.

`FinishReason` (`types.rs:343-353`): `Stop`, `Length`, `ToolCalls`, `Cancelled`, `Error`.

---

## 3. Session lifecycle state machine

A session is a `SessionEntry` (`crates/flm-runtime/src/session/entry.rs:17`) held in a `SessionRegistry`
(`crates/flm-runtime/src/session/registry/mod.rs`) owned by the worker thread — never shared, never locked
from the async side.

```mermaid
stateDiagram-v2
    [*] --> Absent
    Absent --> Hot: insert_or_update_scoped() after first turn
    Hot --> Hot: touch() on reuse (extension-only match)
    Hot --> Warm: demote_to_warm() — f32 SSM, CoW MLA pages, bf16 logits only
    Warm --> Hot: ensure_hot() — one copy per MLA token (§3.1)
    Warm --> Cold: demote_to_cold() — spill to BlobStore
    Cold --> Hot: ensure_hot() — one disk read
    Hot --> Evicted: evict_lru() / evict_expired()
    Warm --> Evicted: pressure ladder
    Cold --> Evicted: retention limit
    Evicted --> Absent: prefix hash dropped from index
    Evicted --> Hot: cold prefill (always correct, merely slow)
```

| Transition        | Trigger                                                                       | Code                                                                                                                       |
| ----------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `Absent → Hot`    | End of a turn that was not `SessionExecutionMode::Anonymous`                  | `worker/slice/mod.rs:248-259`                                                                                              |
| `Hot → Warm/Cold` | `MemoryPressure::{Moderate,Critical}` or tier count over `StateTieringConfig` | `registry.rs:447-502`, `entry.rs:210-271`                                                                                  |
| `* → Evicted`     | LRU over `max_sessions`, or `session_idle_ttl` expiry                         | `registry.rs:526-616`                                                                                                      |
| `Warm/Cold → Hot` | Next turn on that `SessionId`                                                 | `entry.rs:272`                                                                                                             |
| Never evicted     | Entry is leased, yielding in a tool gap, or within its protection window      | `registry.rs:175-194`, `entry.rs:93-118`; test `test_active_leased_and_yielding_sessions_protected_from_pressure_eviction` |

**Leases are the concurrency rule.** `acquire_lease` / `release_lease` / `is_leased`
(`registry.rs:175-194`) mark a session as in use by a live turn. A leased session is not evictable and
not demotable. Two runs on the same `SessionId` therefore serialise; two runs on different `SessionId`s
do not (`docs/agent_core.md` §6, docs/design/serve.md §16.4.8).

**`SessionId` derivation.** `SessionId::scoped(conversation_id, branch, fingerprint)` is computed in
`crates/flm-chat/src/turn/turn_exec/mod.rs:211` and passed down as `GenerateRequest::session_id`
(`types.rs:410`). A request arriving with `session_id: None` and
`PrefixLookup::PinnedOnly` is given a throwaway id derived from the turn id
(`crates/flm-runtime/src/worker/prepare/mod.rs:187-199`) — that request opts out of reuse entirely, which
docs/design/serve.md §16.4.8 classifies as a defect rather than a default.

**Anonymous mode.** `SessionExecutionMode::Anonymous` turns are executed but never inserted into the
registry (`worker/slice/mod.rs:250`) and never serialised to disk
(`docs/design/prefix_cache.md` §5); test `test_anonymous_mode_rejects_checkpoints`.

### 3.1 Per-session memory law

`max_sessions` is a memory budget, not a thread count. From `models/edge0-8b/config.json`
(`num_hidden_layers: 24`, `layer_group_size: 4`, `num_attention_heads: 16`, `head_dim: 128`,
`short_conv_kernel_size: 4`, `kv_lora_rank: 512`, `qk_rope_head_dim: 64`) [Measured: `cat`] and the
formula in `crates/flm-common/src/spec/sizing.rs:116-160`:

| Component                 | Derivation                                            | Bytes/session         | Pageable?                     |
| ------------------------- | ----------------------------------------------------- | --------------------- | ----------------------------- |
| KDA recurrent state (f32) | 18 layers × 16 heads × 128 × 128 × 4 B                | 18,874,368 (18 MiB)   | No — irreversible accumulator |
| KDA conv state (f32)      | 18 layers × 3 projections × 2048 × **3 frames** × 4 B | 1,327,104 (1.265 MiB) | No                            |
| MLA latent KV (bf16)      | 6 MLA layers × (512+64) × 2 B **per token**           | 6,912 per token       | Yes — proportional to context |

Fixed per-session total: **20,201,472 B = 19.265 MiB**, independent of context length.

> [!WARNING]
> **Correction (2026-09-21) — `FLM-RT-2` was pointed at the wrong file, and this table was wrong too.**
> An earlier revision of this section stated that the conv state is `18 × 3 × (16×128) × 4 taps × 4 B
= 1,769,472 B`, and accused `crates/flm-runtime/src/config.rs:99` of under-counting by 442,368 B
> because it uses a kernel width of 3. That is backwards.
>
> A causal depthwise convolution retains `kernel_size - 1` history frames, not `kernel_size`, and the
> allocator agrees: `KdaConvState::with_dim` allocates
> `vec![0.0f32; KDA_CONV_STATE_FRAMES * proj_dim]` (`crates/flm-model/src/modules/kda/state.rs:41-47`)
> with `KDA_CONV_STATE_FRAMES = KDA_CONV_KERNEL_SIZE - 1 = 3`
> (`crates/flm-model/src/constants.rs:70,73`), and the struct's own doc reads "`(kernel_size - 1) = 3`
> frames of 2048 channels" (`state.rs:21`).
>
> - `config.rs:99` (`KDA_CONV_STATE_BYTES = 18 * 3 * 2048 * 3 * 4 = 1,327,104`) — **correct**, matches
>   the allocation. `ESTIMATED_SESSION_STATE_BYTES` (`config.rs:102`) therefore does **not** inherit an
>   error, and `max_sessions` derived from it does **not** under-count.
> - `SpecV1::recurrent_state_bytes` (`crates/flm-common/src/spec/sizing.rs:157-160`) multiplies
>   `3 * conv_dim * kda.conv_kernel_size * 4` — it uses the **kernel size** where it needs the frame
>   count, and **over-counts by 442,368 B per session**. This is the real `FLM-RT-2`.
>
> Consequence of the inversion: any capacity planning that used `recurrent_state_bytes` reserved 0.42
> MiB per session more than the engine allocates — conservative, not dangerous, but wrong.
> [`docs/design/prefix_cache.md`](design/prefix_cache.md) §1.1 carries the reciprocal correction and
> the same figures. `models/edge0-8b/config.json` declaring `"short_conv_kernel_size": 4` is not in
> conflict with any of this; 4 is the kernel width, 3 is the state depth.

### 3.2 Anchor checkpoint snapshots (§16.4.7, L15.21)

When conversations diverge (a user edits a previous turn, a branch is explored, or `ContextPlanner`
compacts), extension-only reuse against the session head would force a full cold prefill.

- **Anchor snapshots**: `SessionState` recurrent checkpoints captured at discrete **message boundaries**,
  bounded per session by `PrefixCacheOptions::max_anchors_per_session`
  (`crates/flm-runtime/src/types.rs:109`, default `4` at `config.rs:54`).
- **Compaction landing**: a compacted or edited prompt matches the longest valid message-boundary anchor
  snapshot (`registry.rs:398`, `registry.rs:618`).
- **Anchor lifecycle**: anchors ride the same 4-tier lifecycle (Hot f32 → Warm f32 SSM with CoW MLA
  pages → Cold spilled →
  Evicted) as active session states.
- **Snapshot on demand**: `Runtime::snapshot_anchor` round-trips a `SnapshotAnchor` command to the worker
  and back over a `sync_channel(1)` (`runtime.rs:194-216`).
- **Single-Pass $O(M)$ Message Boundary Tokenization (`L80.E.4`)**: `compute_message_boundary_indices` records cumulative message boundary token indices during a single linear pass of `ChatTemplate::render_into_with_tokenizer` + `BpeTokenizer::encode_into_sink`, never re-rendering or re-encoding prefix slices `chat_messages[..i]` ($O(M^2)$) per turn.
- **Lazy Stride & Branch Anchor Capture**: Anchor snapshots are captured lazily at configured stride boundaries (`[session].checkpoint_stride`) or immediately prior to branch/compaction points, avoiding redundant GPU-to-host readbacks (`sync_from_device`) at every intermediate message boundary.

---

## 4. Queue and admission policy

```text
caller ── submit(GenerateRequest) ─▶ mpsc::Sender<WorkerCommand>  (capacity = max_queue_depth)
                                          │ try_send
             QueueFull(max_queue_depth) ◀─┤ Full            (runtime.rs:273-287)
             WorkerChannelClosed        ◀─┤ Closed          (runtime.rs:288-302)
                                          ▼
                              worker thread: blocking_recv loop  (worker/mod.rs:63-70)
```

| Rule                       | Value / behaviour                                                                                                                                                                                      | Code                                                                     |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| Session capacity model     | `RuntimeOptions::max_sessions: Option<usize>` — **optional cap**. Default `None` permits **arbitrary ("infinite") sessions** backed by tiered storage (Hot → Warm f32 SSM / CoW MLA → Cold disk; §3.1) | `config.rs:18`, `runtime.rs:60`                                          |
| Execution slots            | Prefill is gated by `max_active_prefill_slots` (default **1** on mobile/desktop, **2** on multi-queue compute). Sessions wait for a free prefill slot rather than failing                              | `worker/mod.rs:140-165`                                                  |
| Queue capacity             | `RuntimeOptions::max_queue_depth`, default **128** (beyond this: typed `RuntimeError::QueueFull` or HTTP `429 Too Many Requests`)                                                                      | `config.rs:15`, `runtime.rs:57`                                          |
| Over capacity              | `RuntimeError::QueueFull(depth)` — a typed rejection, never an unbounded buffer                                                                                                                        | `runtime.rs:286`                                                         |
| Admission is non-blocking  | `try_send`; `submit` never awaits                                                                                                                                                                      | `runtime.rs:257`                                                         |
| Continuous feedback: Queue | `queue_pos = in_flight` value **before** the increment; `TokenEvent::Accepted { queue_pos }` is emitted immediately when `queue_pos > 0`, otherwise by the worker with `queue_pos: 0`                  | `runtime.rs:235-268`, `worker/mod.rs:152-160`                            |
| Feedback: Prefill progress | `TokenEvent::PrefillStarted { total_tokens }`, followed by `TokenEvent::PrefillProgress { prefilled_tokens, total_tokens, pct }` per chunk, and `TokenEvent::Prefilled` with TTFT ms                   | `worker/decode/mod.rs:85-110`                                            |
| Feedback: Streaming tokens | Real-time `TokenEvent::Delta` / `TokenEvent::Reasoning` (<think> deltas) plus periodic 10 Hz `TokenEvent::Stats(StatsFrame)`                                                                           | `worker/decode/mod.rs:120-135`                                           |
| In-flight accounting       | `AtomicUsize`, decremented with `saturating_sub` on every failure path                                                                                                                                 | `runtime.rs:273-302`; test `test_in_flight_counter_underflow_prevention` |
| Event channel capacity     | `max(max_queue_depth, MIN_EVENT_QUEUE_CAPACITY = 32)`                                                                                                                                                  | `runtime.rs:31`, `runtime.rs:231`                                        |
| Client backpressure        | Bounded send with a `DEFAULT_CLIENT_SEND_TIMEOUT` of **500 ms**; on timeout the turn ends with `FinishReason::Cancelled` rather than stalling the worker                                               | `config.rs:63`, `worker/decode/mod.rs:119-147`                           |
| Telemetry drop priority    | `TokenEvent::Stats` is dropped when the channel is full; `Delta` and `Done` are never dropped                                                                                                          | `worker/decode/mod.rs:221-231`                                           |
| Concurrency ceiling        | `max_allowed_concurrency(thermal_state, configured)`                                                                                                                                                   | `crates/flm-runtime/src/pressure.rs`; `scheduler.rs:40-49`               |

**Admission is derived, not configured blind** (docs/design/serve.md §16.4.8):
`max_concurrent = min(configured, thermal_derived, residency_derived)`. The residency term is §6.

**Per-tenant admission** is a second, independent gate in server mode: `TenantScope::check_session_admission`
(`crates/flm-runtime/src/tenant.rs:310`) and `check_expert_bytes_quota`
(`tenant.rs:258`) enforce `max_concurrent_active_sessions`, `max_queued_sessions`, and expert-thrash quotas
before any work begins. Tests: `test_max_sessions_derives_from_memory_budget`, `test_expert_bytes_quota_throttles_only_offender`,
`test_infinite_sessions_queue_for_prefill_slot`.
`test_max_sessions_derives_from_memory_budget`, `test_expert_bytes_quota_throttles_only_offender`.

---

## 5. Cancellation

### 5.1 The signal

Cancellation is one `Arc<AtomicBool>` created in `submit` (`runtime.rs:230`), cloned into the
`WorkerCommand::Generate` and into the `GenerationHandle`. There is no second path and no channel-based
cancel message, so cancellation cannot queue behind other commands.

```mermaid
sequenceDiagram
    participant C as Client / caller
    participant H as GenerationHandle
    participant W as Worker thread
    participant R as SessionRegistry
    C--xH: drop (disconnect, timeout, explicit abort)
    H->>H: cancel_token.store(true, Release)   %% handle.rs:72
    H->>W: events.close()                      %% handle.rs:74
    W->>W: next prefill chunk / decode step observes the flag
    W->>R: release lease, persist or discard session state
    W-->>C: Done { reason: Cancelled } (dropped if the receiver is gone)
```

### 5.2 Where the flag is observed

| Point                                  | Granularity                         | Code                           |
| -------------------------------------- | ----------------------------------- | ------------------------------ |
| In prefill admission queue             | Immediate pruning prior to dispatch | `worker/slice/mod.rs:150-160`  |
| Before a turn is prepared              | Immediately                         | `worker/slice/mod.rs:161-165`  |
| During chunked GPU prefill             | Per chunk ($\le 256$ tokens)        | `prefill/chunked/mod.rs:88-94` |
| During scalar prefill                  | Every **2 prompt tokens**           | `worker/decode/mod.rs:78-81`   |
| Before each emitted delta              | Every token                         | `worker/decode/mod.rs:128-130` |
| While blocked on a full client channel | Every ~100 µs poll                  | `worker/decode/mod.rs:136-144` |
| Receiver / client socket closed        | Treated as cancellation             | `worker/decode/mod.rs:133-135` |

**Immediate Prefill Queue Pruning:** If a client disconnects or times out while its request is waiting
in the admission queue for a prefill slot, `GenerationHandle` drop fires `cancel_token.store(true, Release)`.
When the worker pops the command, it immediately checks `cancel_token`, skips prefill entirely, releases
any pending reservations, and decrements `in_flight`.

**Server Socket Death & Timeout Propagation:** In `flm-serve`, HTTP client disconnection (browser tab closed,
aborted curl, network partition) causes Hyper to drop the response stream future. The wrapping `CancelOnDrop`
guard drops the `GenerationHandle`, triggering immediate cancellation across the queue, prefill, and decode loops.
Zero KDA recurrent state or GPU slot leases leak.

`GenerationHandle::abort` (`handle.rs:63-66`) does the same thing explicitly; test
`test_explicit_abort_cancellation`. `#[must_use = "dropping the handle cancels the generation"]`
(`handle.rs:18`) is what stops a caller from binding the handle to `_`.

### 5.3 What cancellation does **not** do — in-flight GPU dispatch

`execute_model_decode_step` calls `flm_engine::decode_step` (`worker/decode/mod.rs:192`), which submits and
waits for the device. It takes no cancellation token. Therefore:

> **Invariant (implemented).** Cancellation is observed at the next token boundary. The worst-case
> latency between `cancel` and the worker becoming free is **one decode step plus one command-buffer
> completion**, not zero.
>
> **Specified, not implemented.** Aborting a dispatch that is already recorded requires a
> `gpu-compute`-level cancellation token, a per-submission fence timeout, and a decision about what the
> KDA recurrent state contains after a partially-applied layer sweep. Since the recurrence is applied in
> place, a mid-sweep abort leaves the session state undefined; the honest design is therefore
> **checkpoint-at-token-boundary and never abort mid-sweep**, with the session marked
> `SessionTier::Evicted` if the device is lost. Device loss, unlike cancellation, is already handled:
> `perform_device_loss_recovery` (`crates/flm-runtime/src/recovery.rs`, called from `worker/slice/mod.rs:110-123`)
> rebuilds the engine, drains pending commands and clears the registry; test `test_device_loss_recovery`
> and `test_drain_pending_commands_on_device_loss`.

Acceptance tests already present: `test_cancellation_within_one_token_on_drop`,
`test_decode_loop_cancellation_within_one_token_on_drop`, `test_cancellation_storm_and_recovery`,
`test_agent_backend_abort_cancellation`.

---

## 6. Fairness across sessions

### 6.1 Policies

```rust
// crates/flm-runtime/src/config.rs:109-127
pub enum Scheduling {
    Exclusive,                                             // default
    RoundRobin { quantum_tokens: usize },                  // default quantum 16 (config.rs:24)
    ResidencyAffinity { quantum_tokens, min_jaccard, max_concurrent },
}
```

`QuantumPolicy::from_scheduling` (`scheduler.rs:148-155`) maps `Exclusive` to `usize::MAX` tokens per
slice, i.e. "run the turn to completion", and everything else to `max(quantum_tokens, 1)`.

### 6.2 The fairness bound

Round-robin is **deficit**-based, not naive: the slice size for a turn is
`priority.weight() * quantum_tokens` (`worker/slice/mod.rs:214`), and leftover credit
`initial_slice_tokens - generated_count` is carried (`worker/slice/mod.rs:232-246`). The resulting property
is testable and is tested: `test_deficit_round_robin_fairness_bound` and
`test_round_robin_fairness_multiple_streams`.

> **Fairness invariant (implemented).** Over any window in which two admitted sessions of equal
> `RunPriority` both have work, neither may generate more than
> `quantum_tokens × (1 + priority_weight_ratio)` tokens more than the other. `RunPriority`
> (`crates/flm-agent`) weights the quantum; `Interactive` outranks `Background` outranks `Bulk`.

### 6.3 Why `Exclusive` is still the default

Two chats on different topics select different experts per layer. With a slot pool sized for one stream,
interleaving converts LRU hits into evictions and both sessions finish later than if they had run back to
back. docs/design/serve.md §16.4.2 states the hypothesis; the hit-rate figure it rests on is **not measured**
(`DESIGN.md` §1.6.2 marks $h$ as the single most important unmeasured number, TODO L39.1). Default stays
`Exclusive` (`config.rs:111-112`, test `test_default_scheduling_is_exclusive`) until L10.6/L13.6 traces
exist.

---

## 7. The interesting case: two sessions, two different expert sets

This is where scheduling meets `DESIGN.md` §1.6 execution classes.

### 7.1 What the pool is

`SlotPool` (`crates/flm-stream/src/slots.rs:31`) is `num_slots` fixed, identically sized slots carved out
of one suballocated heap, **plus one genuine zero slot at index `num_slots`** for the Trap-T8 overflow
case (`slots.rs:27-29`, `slots.rs:118-120`). A session does not own slots: `SessionState` holds an
`Arc<SlotPool>` handed to it at construction (`worker/prepare/mod.rs:113-120`), so **all sessions share one
pool**. There is no per-session partition, and adding one would trade thrash for permanent
under-utilisation.

> **Singleton Residency & I/O Co-Ownership Invariant (`L80.D.9`).** Because `SlotPool` is an engine-wide
> singleton, both `ResidencyManager` (`Arc<RwLock<ResidencyManager>>`) and `IoPool` (`Arc<IoPool>`) MUST
> also be engine-wide singletons shared across all sessions—never `.clone()`d by value per `SessionState`
> and never spawning a duplicate per-session `IoPool` in `ensure_streaming_resources`. Each session pins
> its active layer experts under its own `SessionId` inside the shared `ResidencyManager` so concurrent
> or time-sliced sessions cannot evict or overwrite another session's pinned GPU slots, and all
> `TicketSlab` tickets draw from a single engine-global monotonic `AtomicU64` counter.

### 7.2 The rule

> **Residency admission rule (implemented).** Interleaving is permitted only when
> `slot_pool.num_slots() >= num_hidden_layers × max(num_experts_per_tok, 8) × safety_margin`.
> Otherwise the scheduler refuses to interleave and the second session queues.
> `ResidencyGate::required_slots` (`scheduler.rs:24-30`), `can_interleave` (`scheduler.rs:34-68`),
> `safety_margin` default **2** (`config.rs:36`).

For `edge0-8b` the arithmetic is `24 × 8 × 2 = 384` required slots
[`models/edge0-8b/config.json` `num_hidden_layers: 24`, `num_experts_per_tok: 8`]. A pool that size does
not exist on a T0/T1 host, so on those hosts **`can_interleave` returns `false` and the runtime
degenerates to `Exclusive` by construction**, which is the intended conservative outcome rather than an
accident.

### 7.3 When the sets overlap

`ResidencyAffinity` adds a second gate on top: `allows_affinity` (`scheduler.rs:75-94`) computes the
maximum Jaccard overlap between the candidate session's `ResidencySignature` and every active signature,
and refuses below `min_jaccard` (default **0.5**, `config.rs:39`).

- The signature is a per-layer bitset of experts touched in the recent window,
  `ResidencySignature::record_expert` / `update_from_model_state` / `jaccard_overlap`
  (`types.rs:134-211`).
- **Degeneration invariant (implemented).** With disjoint signatures the maximum overlap is `0.0`,
  which is below any positive `min_jaccard`, so the policy degenerates to `Exclusive`. Empty active set
  ⇒ admit (`scheduler.rs:84-86`). This is the property that makes the policy safe to enable: it cannot be
  worse than v1.

### 7.4 Execution class interaction (`DESIGN.md` §1.6)

| Class                | What "two sessions want different experts" costs                                                               | Scheduler behaviour                                                                                               |
| -------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| **S — Streamed MoE** | Each miss is an SSD/OPFS read of one expert bundle; the union of two disjoint working sets can exceed the pool | Refuse to interleave (§7.2); serialise. Tier 3 also refuses chunked-prefill interleaving (`scheduler.rs:214-219`) |
| **R — Resident MoE** | Nothing streams; the pool holds every expert and the LRU never evicts                                          | `num_slots` ≥ required, so interleaving is admitted                                                               |
| **D — Dense**        | No routing; residency is irrelevant                                                                            | Gate is vacuous; fairness is pure round-robin                                                                     |

### 7.5 The gated exception — expert-union coalescing

`docs/agent_core.md` §7.5 defines rung 4: batched decode with expert-union coalescing (`B = 2..8`), in
which several streams' expert selections are fetched once and run through a batched `qgemm`. It is the
**only** sanctioned departure from the `DESIGN.md` §1.3 no-continuous-batching rule, and `DESIGN.md`
§1.3 already names it.

It may not be scheduled until every precondition in `agent_core.md` §7.5 holds. Restated here so the
runtime side cannot drift: (1) `DESIGN.md` §1.3 amended explicitly — done; (2) L13 residency working —
expert streaming hit rate is **0.00 %** today per that section; (3) costed as a kernel programme across
`qmv → qgemm`, MLA attention and the KDA recurrence; (4) L10.6/L13.6 traces show the union is materially
smaller than `B × top_k` — worst case `B=4, top_k=8` is 32 of 64 slots per layer; (5) memory scales with
`B` — each stream costs its own recurrent state (§3.1).

**Evidence already collected here:** `test_fork_divergence_identically_routed_at_step_zero` and
`test_expert_union_monotonic_growth_curve` (`crates/flm-runtime/tests/test_n_divergence_union.rs`) show
the union at step 0 equals `top_k` for forked branches and grows monotonically as branches diverge. That
is the same mechanism that makes unconstrained `n > 1` and `best_of` refusable with HTTP 400 in v1
(§10), and it is a necessary-but-not-sufficient input to precondition (4) — it is a synthetic fork curve,
not a real agent trace.

---

## 8. Recurrent state extension invariant (§16.4.7, L15.16)

In linear attention / hybrid SSM architectures (the KDA recurrent layers in ferrisLM / Bailing V3),
recurrent state is folded token-by-token irreversibly:

$$\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{B}_t \mathbf{x}_t$$

Unlike pure transformer Key-Value caches — where tokens $t > k$ can be dropped by truncating KV sequence
lengths — **KDA recurrent state cannot be rolled back or truncated**. Reusing a recurrent state whose
prompt diverges after token $k$ when history contains $N > k$ tokens corrupts all future hidden states.

### 8.1 Strongly-typed match decisions (`PrefixMatchDecision`)

Prefix cache lookups enforce extension-only semantics at the type level
(`crates/flm-runtime/src/prefix_cache/mod.rs:16-53`, classifier at `:224`):

- `PrefixMatchDecision::Extension { reused: TokenCount }`: reused **only** when
  `matched == entry.state.token_history.len() <= prompt_tokens.len()`.
- `PrefixMatchDecision::Divergent { matched, total }`: the prompt diverges inside the existing session
  history. Invariant: `PrefixMatchOutcome::state` is `None` — partial recurrent history is never reused
  (`prefix_cache/mod.rs:55-78`).
- `PrefixMatchDecision::Miss`: no prefix match found.

Tests: `test_classify_prefix_match_decision`, `test_divergent_prefix_discarded`,
`test_exact_prefix_extension_caching`, `test_find_prefix_match_exact_and_partial`.

---

## 9. Multi-tenant scoping and hash confirmation (§16.4.7, §16.7, L15.17, L15.18)

Prefix caching is scoped to prevent cross-tenant state pollution, prompt theft, and TTFT bisection
side-channels:

1. **Composite key**: `(PrincipalScope, ConfigFingerprint, TokenPrefix)`.
   - `PrincipalScope` (`types.rs:52-59`) distinguishes `Loopback`, `ApiKey(String)` and `Tenant(String)`;
     `PrincipalScope::from_api_key` (`types.rs:65`) is the only constructor used on the request path.
   - `ConfigFingerprint::from_config` (`prefix_cache/mod.rs:106`) hashes model weights, `ModelConfig`,
     LoRA adapter ids, quantization configuration and max context length. Any change in LoRA adapter or
     context limit invalidates reuse; test `test_prefix_compat_single_field_mismatch`.
2. **Hash confirmation invariant**:
   - `PrefixHash` (FNV-1a 64-bit rolling hash, `prefix_cache/mod.rs:139-189`, constants at
     `config.rs:66-69`) is an $O(1)$ candidate filter index.
   - **The hash is an index, never a proof.** Every candidate hit undergoes exact token-by-token
     confirmation (`common_prefix_length`, `prefix_cache/mod.rs:205`) before state reuse; tests
     `test_prefix_hash_equality_on_collision_avoidance`, `test_determinism_prefix_hash`.
3. **Tenancy is a type**: a `SessionId` is resolved through a `TenantScope`
   (`tenant.rs:134-345`), so there is no call that takes a bare `SessionId` and returns another tenant's
   state; test `test_tenant_cannot_resolve_foreign_session`.

---

## 10. Residency-affinity scheduling (§16.4.2, L15.13, L15.15)

- **Residency signature**: a per-session bitset tracking expert working sets over execution windows
  (`types.rs:134-211`). Its layer and expert dimensions MUST derive dynamically from `ModelSpec`
  (`num_hidden_layers × num_experts`, accommodating both `edge0-8b`'s $24 \times 128$ and `edge0-35b`'s
  $40 \times 256$ geometry without silent truncation), and `prev_topk` / `ResidencySignature` MUST be
  updated on both fast-path (`miss_mask == 0`) and slow-path MoE steps.
- **Jaccard overlap gating**: co-schedules concurrent streams when pairwise Jaccard overlap
  $\ge \text{min\_jaccard}$ (`scheduler.rs:83-92`).
- **Degeneration invariant**: when signatures are disjoint (Jaccard $= 0.0$) the policy degenerates to
  `Exclusive`, preventing cache thrashing (§7.3).
- **$n > 1$ fork divergence**: a shared-prefill fork starts at identical routing (union = `top_k` at step
  0). As branches diverge the expert union grows monotonically
  (`test_expert_union_monotonic_growth_curve`), which is why unconstrained `n > 1` and `best_of` are
  refused with HTTP 400 in v1 (`crates/flm-serve/src/api/prep.rs:122-124`,
  `crates/flm-serve/src/api/completion_validate.rs:44-50`).

---

## 11. End-to-end session identity & telemetry (§16.4.1, L15.19, L15.22)

- **Session identity header**: `x-flm-session` (`HEADER_FLM_SESSION`,
  `crates/flm-serve/src/names/headers.rs:35`) is read on the OpenAI chat path
  (`crates/flm-serve/src/api/chat.rs:36`) and echoed on the response
  (`crates/flm-serve/src/api/chat_non_stream.rs:283-287`). See `docs/serving.md` §6 for the honest scope
  of that support — the header is currently transported, not yet used for reuse, because `flm-serve` does
  not link this crate.
- **Agent loop session stability**: `flm-chat` derives stable session ids from
  `SessionId::scoped(&tree.conversation_id, &tree.active_branch(), &fingerprint)`
  (`crates/flm-chat/src/turn/turn_exec/mod.rs:211`), so agent loops reuse prefix KV/SSM state across tool
  executions; test `crates/flm-chat/tests/test_session_id.rs:161`.
- **Deterministic tool schema prefix**: tool schemas are sorted by `name` in `ToolRegistry` and
  `ChatTemplate`, giving byte-stable prompt prefixes across process restarts; test
  `test_rendered_prefix_is_byte_stable` (`crates/flm-agent/tests/test_agent_session_reuse.rs`).
- **Telemetry**: `Usage::cached_tokens` (`types.rs:337`) feeds the OpenAI `prompt_tokens_details` shape;
  `StatsFrame` reports `prefix_reused_tokens` and `prefix_hit_ratio` (`types.rs:395-398`); the Prometheus
  counter `flm_prefix_cache_reused_tokens_total`
  (`crates/flm-serve/src/names/metrics.rs:22`) is host-side bookkeeping with no GPU synchronisation;
  tests `test_stats_collector_pure_host_side_atomic_metrics`,
  `test_stats_frame_emission_and_zero_gpu_sync_invariance`.

---

## 12. Deferred architectural decisions (L15.24) and the L33 supersession

The following alternatives were **deferred by decision, not by omission** during L15 layout. Two of the
three still stand; the first was **superseded** by Track L33 and the supersession is recorded in both
documents.

> [!IMPORTANT]
> **Supersession notice (L15.12 / L15.24 item 1 → L33).** The L15 audit rejected a cross-process,
> on-disk prefix cache. Track L33 (`TODO.md` line 45, `- [x] **L33** Zero-Copy Disk-Backed Prefix
Cache`) reopened and implemented it. The rejection is therefore **superseded, not silently reversed**.
> The mirror of this note lives at the top of
> [`docs/design/prefix_cache.md`](design/prefix_cache.md) §0.1. If the two ever disagree again, that is
> the defect — not either conclusion on its own.

<!-- markdownlint-disable MD049 -->

1. **Cross-process / on-disk prefix cache** — _superseded by L33_.
   - _Original rationale_: the §16.4.4 Cold tier already provides content-addressed on-disk session
     spilling. A separate cross-process prefix cache would introduce secondary invalidation hazards,
     cache-poisoning surfaces across tenants, and unbounded SSD wear without proven TTFT benefit on
     on-device single-user endpoints.
   - _What L33 answers_: the SSD-wear objection is answered by the write-back policy — anchors commit to
     disk only on fork reuse or when history exceeds 1024 tokens, not per token
     (`docs/design/prefix_cache.md` §3.3). Payloads are tens of MiB, not GiB. Invalidation is answered by
     `PrefixCompatibilityKey` and the hash-confirmation invariant (§9). Cross-tenant poisoning is
     answered by principal scoping (§9) and by the Anonymous-mode prohibition
     (`docs/design/prefix_cache.md` §5).
   - _What remains open_: the TTFT benefit itself is still unmeasured on real hardware
     `[Pending Physical GPU Target]`; the measurement harness exists
     (`crates/flm-runtime/tests/test_prefix_benchmarks.rs`, `test_prefix_cache_ttft_delta_measurement_reporting`).
2. **Radix-tree / block-level KV sharing across sessions** — _still rejected; L33 does not violate it_.
   - _Rationale_: radix trees (vLLM / SGLang-style prefix caching) share discrete _KV cache blocks_. In
     ferrisLM's hybrid architecture the MLA cache is a fraction of session memory; the dominant footprint
     is the continuous KDA recurrent SSM state per session (§3.1). Radix-tree splitting cannot split SSM
     states.
   - _L33 reaffirmation_: L33 never splits the sequential KDA state; it clones whole anchors via `memcpy`
     and shares only the append-only MLA pages by copy-on-write
     (`docs/design/prefix_cache.md` §1, test `test_cow_pointer_equality`, `test_kda_fork_isolation`).
   - _Status note (2026-09-21) — a type named `RadixKvCache` is now on the production lookup path, and
     this item is **not** thereby reversed._ `SessionRegistry` holds a `RadixKvCache`, writes to it on
     every session insert (`register_radix_entry`, `registry.rs:480-499`, called from
     `insert_or_update_scoped` at `:447`/`:454`) and reads it on both match paths
     (`check_candidate_match` at `registry.rs:859-867`, and the session-less fallback scan in
     `find_prefix_match` at `:793-813`). What this item rejects is **splitting the KDA recurrent state
     across shared blocks**, and that is still not done: `RadixKvCache` keys whole
     `(SessionState, Vec<f32>)` snapshots by `(PrefixHash, AdapterSetDigest)` and hands out a whole
     one, and its `KvPageBlock` records carry synthetic floats used only for reuse accounting
     (`prefix_cache/radix/mod.rs:60-87`) — they are never read back as KV. The name is misleading and the
     duplicate ownership is a real problem; both are addressed as a **narrowing of `RadixKvCache` to an
     index** in [`docs/design/prefix_cache.md`](design/prefix_cache.md) §10.2, which is the normative
     decision. If a future change makes the radix blocks load-bearing for KV, **this item is what it
     has to supersede first**, in writing, in both documents.
3. **Trusting client-supplied hashes or cached-token counts** — _still rejected_.
   - _Rationale_: clients may supply session affinity hints (`x-flm-session`), but server-side validation
     verifies tenant scoping, model fingerprints, and exact token prefixes. Client assertions about
     cached contents are untrusted and rejected.
   - _L33 reaffirmation_: unaffected. L33 always derives the `PrefixCompatibilityKey` locally and relies
     on local verification.

_Reopening any of these requires empirical trace measurements from real workloads and an audit-approved
security and memory model — which is exactly the procedure L33 followed for item 1._

<!-- markdownlint-enable MD049 -->

---

## 13. Test inventory

All of the following exist in `crates/flm-runtime/tests/` and were enumerated with
`grep -rhn "fn test_" --include=*.rs crates/flm-runtime/tests/` [Measured].

| Area                | Tests                                                                                                                                                                                                                                                                                                                                                                      |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Queue / admission   | `test_queue_backpressure_and_rejection`, `test_queue_positions_and_admissions`, `test_queue_drains_and_admits_new_requests`, `test_queue_saturation_rejection_and_drain`, `test_in_flight_counter_underflow_prevention`                                                                                                                                                    |
| Cancellation        | `test_cancellation_within_one_token_on_drop`, `test_decode_loop_cancellation_within_one_token_on_drop`, `test_explicit_abort_cancellation`, `test_cancellation_storm_and_recovery`, `test_agent_backend_abort_cancellation`                                                                                                                                                |
| Scheduling          | `test_default_scheduling_is_exclusive`, `test_round_robin_quantum_policy`, `test_round_robin_interleaved_progress`, `test_round_robin_fairness_multiple_streams`, `test_deficit_round_robin_fairness_bound`, `test_deficit_round_robin_credit_weight_arithmetic`                                                                                                           |
| Residency / experts | `test_residency_gate_slot_calculation`, `test_n_divergence_degenerates_to_exclusive`, `test_fork_divergence_identically_routed_at_step_zero`, `test_expert_union_monotonic_growth_curve`                                                                                                                                                                                   |
| Tool gap            | `test_tool_gap_yield_and_continuation`, `test_tool_gap_interleaves_queued_session`, `test_agent_loop_harness_measurement`                                                                                                                                                                                                                                                  |
| Sessions / tiers    | `test_session_registry_lru_eviction`, `test_session_registry_ttl_expiration`, `test_session_registry_tier_promotions_and_demotions`, `test_tiered_state_demotion_ladder`, `test_multi_token_resume_parity_under_demotion`, `test_warm_bf16_numerical_parity`, `test_active_leased_and_yielding_sessions_protected_from_pressure_eviction`                                  |
| Prefix cache        | `test_classify_prefix_match_decision`, `test_exact_prefix_extension_caching`, `test_divergent_prefix_discarded`, `test_session_pinning_and_reuse`, `test_prefix_hash_calculation_and_rolling`, `test_prefix_compat_single_field_mismatch`, `test_negative_caching_and_repeated_miss`, `test_cold_spill_disk_roundtrip_parity`, `test_multiprocess_atomic_rename_collision` |
| Tenancy             | `test_tenant_cannot_resolve_foreign_session`, `test_expert_bytes_quota_throttles_only_offender`, `test_max_sessions_derives_from_memory_budget`, `test_chunked_prefill_bounds_time_between_tokens`, `test_chunked_prefill_refused_when_streaming`                                                                                                                          |
| Memory hygiene      | `test_pages_are_zeroed_on_allocation`, `test_session_reset_clears_recurrent_state`, `test_expert_bundle_hash_mismatch_is_error`, `test_leak_check_invariants`                                                                                                                                                                                                              |
| Pressure / thermal  | `test_memory_pressure_registry_demotion_ladder`, `test_pressure_target_calculation`, `test_thermal_concurrency_throttling_calculation`, `test_thermal_and_memory_pressure_runtime_controls`                                                                                                                                                                                |
| Recovery            | `test_device_loss_recovery`, `test_drain_pending_commands_on_device_loss`                                                                                                                                                                                                                                                                                                  |

**Named in docs/design/serve.md §16.8 but absent from the tree** (verified by
`grep -rln "fn <name>" --include=*.rs crates/ tests/` returning nothing) [Measured]:
`test_tool_gap_schedules_queued_work` (the property is covered by `test_tool_gap_interleaves_queued_session`),
`test_state_tier_resume_is_identical` (covered by `test_multi_token_resume_parity_under_demotion`),
`test_pressure_demotes_before_dropping` (covered by `test_memory_pressure_registry_demotion_ladder`),
`test_affinity_degenerates_to_exclusive` (covered by `test_n_divergence_degenerates_to_exclusive`). The
properties are tested; the names in `DESIGN.md` are stale. Renaming is cheaper than re-litigating, and is
proposed as `FLM-RT-3`.

---

## 14. Known gaps

| Gap                                                                                                | Consequence                                                                                                                                                                                          | Proposed item  |
| -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| `flm-serve` does not link `flm-runtime`                                                            | HTTP clients get no queueing, no prefix reuse, no fairness, `queue_depth` always 0                                                                                                                   | `FLM-SERVE-1`  |
| `SpecV1::recurrent_state_bytes` uses `conv_kernel_size` where the allocator uses `kernel_size - 1` | Capacity planning over-counts by 442,368 B per session. `config.rs:99` is correct; this row was stated backwards before 2026-09-21 (§3.1)                                                            | `FLM-RT-2`     |
| `RadixKvCache` is a second owner of `SessionState`, and both `fork_snapshot` consumers deep-copy   | Demotion to Warm/Cold frees nothing while the radix snapshot pins a Hot `Arc`; the advertised $O(1)$ fork is a full copy (Rule CoW-1, [`docs/design/prefix_cache.md`](design/prefix_cache.md) §10.4) | `FLM-RT-6`     |
| `reconstruct_mla_layer` copies every `Arc<[f32]>` MLA page on Warm→Hot                             | Warm-tier CoW is discarded exactly when it would pay off — same defect shape as `FLM-RT-6` (Rule CoW-1, [`docs/design/prefix_cache.md`](design/prefix_cache.md) §10.4)                               | `FLM-RT-7`     |
| `ColdSpillStore` serialises f32 state as JSON                                                      | No 16 KiB alignment, no bulk transfer, and no bit-exactness guarantee on reload                                                                                                                      | `FLM-RT-8`     |
| `config_fingerprint` is always `None` on the local backend                                         | `AdapterIdentity` domain separation is never exercised; a LoRA swap would reuse state                                                                                                                | `FLM-RT-9`     |
| `tools`/`tool_choice` are dropped between `flm-agent` and `flm-runtime`                            | The model is asked to call tools whose schemas it was never shown (correctness), and the largest static prefix span is missing (cache)                                                               | `FLM-RT-10`    |
| `ChunkedPrefillPolicy::plan_chunks` has no caller in `worker/`                                     | Head-of-line blocking on long prompts is unmitigated in the real prefill path                                                                                                                        | `FLM-RT-4`     |
| Cancellation cannot abort a recorded dispatch                                                      | Worst case one decode step of wasted device time per cancellation                                                                                                                                    | `FLM-RT-5`     |
| Expert cache hit rate $h$ unmeasured (`DESIGN.md` §1.6.2)                                          | Every residency-derived scheduling decision rests on a hypothesis                                                                                                                                    | existing L39.1 |
| `ResidencyManager` cloned per session (`prepare.rs:254`, `lib.rs:771`)                             | Concurrent streaming sessions can overwrite shared `SlotPool` slots & `TicketSlab`                                                                                                                   | `L80.D.9`      |
| `compute_message_boundary_indices` re-tokenizes `chat_messages[..i]` ($O(M^2)$)                    | $O(M^2)$ BPE re-encoding and redundant `session.snapshot()` clones per turn                                                                                                                          | `L80.E.4`      |
| `check_pinned_session_match` calls `fork_snapshot` instead of `take_hot_state`                     | Detaches `gpu_state` and deep-clones `SessionState` on single-session continuation                                                                                                                   | `L80.E.2`      |

---

## 15. Reuse ownership and the no-clone rule (normative, 2026-09-21)

Full container, CoW fork, and entry-point specification: [`docs/design/prefix_cache.md`](design/prefix_cache.md) §10–§15.

### 15.1 One owner of reusable session state

`SessionEntry.tiered_state` (`TieredSessionState` in `crates/flm-runtime/src/tiered_state/mod.rs`) is the sole owner of reusable session state across the `Hot` / `Warm` / `Cold` ladder; `RadixKvCache` (`crates/flm-runtime/src/prefix_cache/radix/mod.rs`) is the radix index and releases `Hot` references on tier demotion (`release_hot_snapshots_for_session`).

### 15.2 Continuing your own pinned session

When a session extends its own head (`check_pinned_session_match_take`), `take_hot_state` moves the `Hot` `SessionState` in $O(1)$ without deep-cloning its `19.265 MiB` KDA state or MLA pages.

### 15.3 What is shared and what is copied across a fork

Across a prefix fork (`fork_snapshot_cow`, **Rule CoW-1** in [`docs/design/prefix_cache.md`](design/prefix_cache.md) §10.4):

- **Append-only MLA latent KV pages (`Arc<MlaKvPage>`)**: Shared via `Arc` with `0 B` deep copy.
- **KDA recurrent state (`KdaRecurrentState`, `18.00 MiB` `f32` / `9.00 MiB` `Bf16WithF32Accum`) & `KdaConvState` (`1.265 MiB`, `3` frames)**: Cloned per branch because the recurrent accumulator updates in-place.

### 15.4 The key, and who computes it

`PrefixCompatibilityKey` hashes `(model_digest, quant_format, adapter_identity, chat_template_version)` so incompatible adapters or checkpoints never alias in `RadixKvCache` ([`docs/design/prefix_cache.md`](design/prefix_cache.md) §11).

## 16. Prefix stability at the entry points (normative)

Entry points (`flm-chat`, `flm-serve`, `flm-cli`) must preserve token-0 prefix stability (`Rule CoW-Role-Suffix` for subagents/ensemble overrides and zone-ordered system/tool prompts) so `RadixKvCache` achieves maximum prefix hit rates ([`docs/design/prefix_cache.md`](design/prefix_cache.md) §13–§14).

### 16.1 Tokenisation is incremental, and the runtime does not recover boundaries

`BpeTokenizer::encode_into_sink` and `ChatTemplate::render_into_with_tokenizer` compute message token boundaries in a single $O(M)$ pass without quadratic re-encoding ([`docs/design/memory_budget_and_hot_path.md`](design/memory_budget_and_hot_path.md) §3.2).

## 17. Acceptance criteria for §15 and §16

Pinned by `crates/flm-runtime/tests/test_extract_hot_copy_cow.rs` (`test_cow_pointer_equality`, `test_kda_fork_isolation`) and the acceptance matrix in [`docs/design/prefix_cache.md`](design/prefix_cache.md) §10–§15.
