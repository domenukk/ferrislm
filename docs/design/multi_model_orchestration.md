# Multi-Model Orchestration — Waves, Park/Resume, Per-Message Model Bindings & the Model Roster

> Owning crates: `crates/flm-runtime` (scheduling, residency), `crates/flm-engine` (park/resume),
> `crates/flm-chat` (catalogue, conversation bindings), `crates/flm-agent` (fork/join, roster prompt).
> Mirror docs: [`docs/agent_core.md`](../agent_core.md) §5, §12, §14 (agent contract) and
> [`docs/runtime.md`](../runtime.md) (session registry and tiering). A claim contradicted between this
> document and either mirror is the defect.

## 0. What this document decides

One orchestrator agent delegating to several worker agents is worth building. Doing it by letting two
local models decode at the same time, or by swapping weights between tool calls, is not. This document
fixes the one design that is defensible on a phone and still optimal on a 64-core desktop:

1. **The wave is the unit of scheduling** — a fork/join phase, not a turn and not a token.
2. **One model owns the accelerator at a time**; a second model may be _parked_ (weights `mmap`-resident,
   device allocations released, sessions snapshotted), never concurrently decoding.
3. **Model switches happen only at wave boundaries**, and only when a measured cost model says the wave
   pays for the swap. Otherwise the wave runs on the already-active model, visibly and with a reason.
4. **Every message carries the binding it was produced under** — model, backend, fingerprint, reason.
   Bindings are immutable history, not a mutable per-conversation setting.
5. **The catalogue is a typed roster of measured facts**, and the supervisor agent sees exactly the
   subset of it that changes a delegation decision — residency included.

## 1. The physics the design is shaped by

### 1.1 Decode is memory-bandwidth bound

`DESIGN.md` §1.3 already scopes continuous batching as a non-goal because decode is bandwidth bound, not
FLOP bound. The same fact kills concurrent multi-model decode: two models sharing one memory system split
the same bandwidth, so aggregate throughput does not improve while KV, scratch and residency all double.

Per-token weight traffic at 4-bit, and what it implies:

| Model         | Shape                       | Weight bytes read per decode token | Resident working set             | Character                                                     |
| ------------- | --------------------------- | ---------------------------------- | -------------------------------- | ------------------------------------------------------------- |
| `edge0-8b`    | 8B-A1B MoE, top-8 of 128    | ~0.7 GB                            | ~1 GB hot + expert slot pool     | Cheapest worker per token; cost moves to expert streaming I/O |
| `edge0-35b`   | 35B-A3B MoE, top-8 of 256   | ~1.7 GB + expert misses            | ~3 GB hot + expert slot pool     | Local flagship; tail latency dominated by miss repair I/O     |
| `gemma-4-e4b` | dense 4B + per-layer embeds | ~2.3 GB + sparse PLE row gathers   | ~2.3 GB + 1.4 GB sparse PLE mmap | Deterministic latency, no expert streaming, tiny KV           |

> [!IMPORTANT]
> The honest surprise: **a dense 4B is not automatically the fast worker.** Against an A1B MoE it reads
> more bytes per token, so "spawn small workers to go faster" is false for `gemma-4-e4b` workers under an
> `edge0-8b` orchestrator. Its real advantages are deterministic latency (no expert misses), a very small
> KV footprint, and quality per resident byte. Any routing rule that assumes _smaller ⇒ faster_ is wrong
> on this hardware; §5.3 replaces the assumption with a measured inequality.

### 1.2 Where the throughput actually comes from

The only structural win available on one memory system is **many sessions over one set of weights**:
$N$ workers sharing a single model amortise the same weight read across $N$ token streams (the concurrency
ladder rungs 1 and 4 in [`docs/agent_core.md`](../agent_core.md) §7), and share their system-prompt and
tool-schema prefix through the radix cache. That is why §2 invariant **I3** forces one worker model per
wave: a wave of mixed models forfeits the batching win _and_ multiplies swaps.

### 1.3 What a swap actually costs

A swap is not one number and must never be hardcoded ([`docs/design/conformance_and_benchmarks.md`](conformance_and_benchmarks.md)
Gate F forbids fabricated constants). It decomposes into:

| Phase            | Work                                                                  | Scales with                       |
| ---------------- | --------------------------------------------------------------------- | --------------------------------- |
| `park.snapshot`  | Sessions → `TieredSessionState` Warm / `KvSnapshotStore`              | live sessions × context length    |
| `park.release`   | Device buffers, slot pool, descriptor sets freed                      | allocation count                  |
| `resume.fault`   | Weight pages faulted back (free when the page cache still holds them) | resident bytes, storage bandwidth |
| `resume.upload`  | Host → device re-upload of resident weights and scratch               | resident bytes, bus bandwidth     |
| `resume.restore` | Snapshot → live KV, _no prompt re-prefill_                            | context length                    |

`ModelSwitchCost` is therefore **measured per device** as an EWMA over observed swaps, starts in an
`Unmeasured` state, and a scheduler with no measurement takes the conservative branch (do not switch).

## 2. Invariants

| Id     | Invariant                                                                                                                                          |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| **I1** | Exactly one model owns the accelerator at any instant. Two local models never decode concurrently.                                                 |
| **I2** | Residency is `active` plus at most one `parked` model, and only if the memory budget admits both.                                                  |
| **I3** | Every worker spawned inside one wave resolves to one identical `ModelId`.                                                                          |
| **I4** | Model switches occur only at wave boundaries (fork or join), never mid-turn, never between tool calls of one turn.                                 |
| **I5** | A switch that the cost model rejects is _downgraded to the active model with a logged reason_, never silently honoured and never silently dropped. |
| **I6** | Resuming a parked model restores snapshots; it must not re-prefill conversation history. A resume that re-prefills is a bug, not a slow path.      |
| **I7** | Every message records the binding it was produced under, and bindings of past messages are immutable.                                              |
| **I8** | Workers may not spawn workers. The run tree is depth-1 per wave; nesting is an explicit, separately budgeted feature and is off by default.        |

Invariant **I1** supersedes the older "at most one local model is resident" wording in
[`docs/agent_core.md`](../agent_core.md) §5.5: residency is relaxed to _active + parked_; **ownership** is what stays exclusive.

## 3. The wave: the unit of scheduling

```mermaid
stateDiagram-v2
    [*] --> OrchestratorDecoding
    OrchestratorDecoding --> WavePlanned: spawn_subagent(tasks[..])
    WavePlanned --> OrchestratorParked: orchestrator enters IdleAwaitingInbox
    OrchestratorParked --> WorkerModelActive: switch admitted (cost model + budget)
    WavePlanned --> WorkersOnActiveModel: switch rejected -> RoutingReason::SwapNotWorthIt
    WorkerModelActive --> WorkersRunning: prefill shared prefix once, CoW fork per worker
    WorkersOnActiveModel --> WorkersRunning
    WorkersRunning --> WaveJoined: all workers report_to_parent / cancelled / timed out
    WaveJoined --> OrchestratorDecoding: resume from snapshot, prefill only the reports
    OrchestratorDecoding --> [*]
```

A wave has five properties that make it the right switch boundary:

1. **The orchestrator provably needs zero accelerator time while it is open** — it is parked in
   `IdleAwaitingInbox`, so parking it costs no throughput.
2. **It is declared up front** as a set of tasks, so expected work is estimable before the switch.
3. **It is uniform** (**I3**), so the worker model is loaded once for the whole wave.
4. **It has a join**, so the reverse switch is equally well defined — at most two swaps per wave.
5. **Its result is a bounded set of reports**, so the orchestrator resumes with a short prefill delta
   (the reports) on top of a restored snapshot, never a history re-prefill.

The prompt architecture (§8) exists largely to make the model emit **one wave of $N$ tasks** rather than
$N$ sequential spawns; prompt shape directly determines swap count.

## 4. `ModelSlot`: park and resume

```rust
pub enum ModelResidency {
    Unloaded,
    Parked(ParkedModel),   // weights mmap-resident, device allocations released
    Active(Arc<Model>),    // owns the accelerator
}

pub struct ModelSlot {
    pub active: ModelId,
    pub parked: Option<ModelId>,
    pub budget: MemoryBudget,
}
```

`Engine::park()` and `Engine::resume()` generalise the existing memory-pressure path
(`crates/flm-runtime/src/memory_pressure.rs`, `crates/flm-runtime/src/tiered_state/mod.rs`) from "one session
under pressure" to "one whole model at a phase boundary":

**`park()`** — snapshot every live session of the model into the tier ladder
(`crates/flm-runtime/src/session/registry/mod.rs`), release device buffers, slot pool and descriptors, keep the
weight mapping alive so the OS page cache can serve a later resume for free, and record
`ModelResidency::Parked`. Park is _cancellable_ and _observable_: it emits a progress operation, exactly
like a download, because a multi-second stall the user cannot see is the failure mode this design exists to
prevent.

**`resume()`** — re-acquire device allocations, re-upload resident weights, and restore each session from
its snapshot. Correctness rests on `SessionId = (ConversationId, BranchId, ConfigFingerprint)`: the
fingerprint already encodes the model, so a snapshot can only ever be restored into the model that produced
it. Restoring must not call prefill; `test_resume_restores_without_prefill` (§10) asserts the prefilled
token count for a resumed orchestrator equals the token count of the newly appended reports.

> [!WARNING]
> Park/resume inherits the known CoW hazard documented in [`docs/design/prefix_cache.md`](prefix_cache.md)
> §10.4: MLA latent KV pages are `Arc`-shareable, the KDA recurrent state is an irreversible accumulator
> and must be cloned. A park path that shares a recurrent state between parent and worker sessions produces
> plausible tokens and silent quality loss — the hardest class of bug in this repo to detect.

## 5. `ModelAffinityScheduler`

### 5.1 Structure

The scheduler (`crates/flm-runtime/src/scheduler.rs`) gains a run queue partitioned by `ModelId`, and one
policy object:

```rust
pub struct SwitchPolicy {
    pub only_at_wave_boundaries: bool,      // always true; present so the test can assert it
    pub min_active_quantum: Duration,       // hysteresis floor: no switch before the active model has held the device this long
    pub max_swaps_per_turn: NonZeroU8,      // hard ceiling; exceeding it downgrades to the active model
}
```

Eligibility to switch requires **all** of: the active model's queue holds no runnable run (every run parked
or finished), the wave is declared and uniform, `min_active_quantum` has elapsed, the swap budget for the
turn is not exhausted, and the cost model (§5.3) or an explicit capability need (§5.4) justifies it.

### 5.2 Admission: the memory budget

A second model is admitted as `parked` only if

$$\text{available} \;\ge\; \text{resident}(\text{active}) + \text{resident}(\text{parked}) + \text{KV}(\text{live sessions}) + \text{slot pool} + \text{headroom}$$

with `headroom` reserved for the OS (on Android the low-memory killer, not the allocator, is the thing that
punishes an optimistic budget). If admission fails, the design degrades to _serial_ park→load→run→unload,
which is still correct and still bounded at two swaps per wave; it only loses the free resume.

### 5.3 The switch inequality — measured, never assumed

Let $N$ be the expected worker decode tokens for the wave, $w_a$ and $w_w$ the measured bytes read per
decode token for the active and worker models, $B$ the measured achievable bandwidth, and $C_{\text{swap}}$
the measured cost of one park+resume pair. Delegate the wave to the worker model iff

$$N \cdot \frac{w_a - w_w}{B} \;>\; 2\,C_{\text{swap}} + \varepsilon$$

Three consequences, all intended:

- When $w_w \ge w_a$ — the `gemma-4-e4b`-worker-under-`edge0-8b` case from §1.1 — the left side is
  non-positive and the wave **never** switches for speed. The correct way to get that pairing is a
  capability reason (§5.4) or a different orchestrator.
- Short waves never switch. A single 200-token summarisation is answered by the active model.
- Every term is measured on the device. Until `ModelSwitchCost` and per-token traffic are measured, the
  predicate is false and the system runs homogeneous — the conservative default, and the one that cannot
  regress a user's first session.

### 5.4 Capability routing bypasses the inequality, visibly

Speed is not the only reason to change model. A wave may _need_ native tool-calling, a longer context, a
vision encoder, or a reasoning channel the active model lacks. `RoutingReason` makes the distinction
first-class and loggable:

```rust
pub enum RoutingReason {
    UserPinned,             // an explicit per-message or per-conversation pin
    AgentRequested,         // the supervisor asked for this model/tier
    CapabilityRequired(CapabilityGap),
    CostModelFavourable,    // the §5.3 inequality passed
    SwapNotWorthIt,         // requested elsewhere, downgraded to the active model
    BudgetRefused,          // admission failed
    ModelUnavailable,
}
```

`CapabilityRequired` bypasses §5.3 (a wave that cannot run correctly on the active model is not a
performance question). Everything else obeys it. In all cases the reason travels back to the agent inside
the tool result and to the user in the UI — this is the "capability gaps are explicit, never silent" rule
of [`docs/agent_core.md`](../agent_core.md) §5.3 applied to routing.

### 5.5 Worked traces

| Scenario                                                                   | Swaps | Why                                                                              |
| -------------------------------------------------------------------------- | ----- | -------------------------------------------------------------------------------- |
| Remote flagship orchestrator + local `edge0-8b` workers                    | 0     | Nothing contends: the orchestrator holds no local accelerator time               |
| `gemma-4-e4b` orchestrator + `gemma-4-e4b` workers (homogeneous default)   | 0     | Same `ModelId`; workers CoW-fork the shared prefix and interleave in tool gaps   |
| `edge0-35b` orchestrator + 4 × `edge0-8b` workers, 16 GB device, long wave | 2     | Inequality passes ($w_a > w_w$, large $N$); parked orchestrator resumes for free |
| `edge0-8b` orchestrator + `gemma-4-e4b` workers requested for speed        | 0     | $w_w > w_a$ → `SwapNotWorthIt`, wave runs on `edge0-8b`, reason reported         |
| Any orchestrator, one 150-token worker task                                | 0     | $N$ too small to amortise                                                        |

## 6. Per-message model bindings

### 6.1 The model is a property of a message, not of a conversation

A conversation is not "on a model"; each message was _produced by_ one. Making that the storage model is
what allows pinning, regeneration, differential replay and honest cost accounting to be one feature instead
of four:

```rust
pub struct ModelBinding {
    pub model: ModelRef,                 // catalogue id + revision + quantisation
    pub backend: BackendId,
    pub fingerprint: ConfigFingerprint,  // the same value that keys SessionId
    pub reason: RoutingReason,
    pub resolved_at: Timestamp,
}
```

Rules:

- **Assistant messages** record the binding that produced them. **User messages** record the binding they
  _requested_ (`None` = inherit the branch default).
- **Tool results inherit the binding of the assistant message that called the tool**, so a trajectory is
  attributable end to end.
- **Bindings are immutable.** Switching models affects subsequent messages only. Re-running an earlier
  message is a _branch fork_ (a new `BranchId`), never an in-place rewrite — which is also what keeps
  `SessionId` stable for the untouched branch and its KV reusable.
- The conversation-level model is derived state: the binding of the most recent assistant message, or the
  configured default for an empty branch.

### 6.2 What history does and does not carry

Canonical history is model-agnostic: roles, content, tool calls, tool results. Rendering is per model, via
that model's chat template. A binding therefore changes _how the same history is rendered and which KV it
lands in_, never the history itself. This is what makes `switch_conversation_model`
([`docs/agent_core.md`](../agent_core.md) §14.1) safe: re-render under the new template, probe that model's
own radix cache for the longest prefix, prefill only the uncached suffix.

### 6.3 Addressing a model for one message

Three surfaces, one resolution path, all recording `RoutingReason::UserPinned`:

1. **Composer addressing** — `@gemma-4-e4b summarise this file` pins _this turn only_, then reverts.
2. **Regenerate with…** — forks a sibling branch bound to the chosen model, leaving the original message
   and its binding intact for side-by-side comparison.
3. **Per-conversation default** — the sticky setting, still expressed as a binding on each new message.

A pin to a non-resident local model is an admission request like any other: it queues behind a _visible,
cancellable_ swap (§4), it is never a hidden stall, and if the budget refuses, the message is rejected with
`BudgetRefused` rather than quietly answered by another model.

### 6.4 What bindings unlock downstream

Per-message bindings are the join key for features that otherwise need bespoke plumbing: cost and token
accounting per model, the model badge in the transcript, `flm replay --mode differential`
([`docs/agent_core.md`](../agent_core.md) §15) re-running a recorded trajectory under a different
checkpoint, and post-hoc analysis of which model produced the tool call that broke a build.

## 7. The model manager: typed tags over measured facts

### 7.1 `ModelCard`

`ModelEntry` (`crates/flm-chat/src/catalogue.rs`) carries id, path, status, disk usage and an optional
`ModelSpec`. That is enough to _install_ a model and not enough to _route_ to one. `ModelCard` extends it
with four groups, and the separation between them is the point:

```rust
pub struct ModelCard {
    pub id: ModelId,
    pub source: Option<HubRepo>,
    pub geometry: ModelGeometry,          // derived from config.json — always known
    pub capabilities: ModelCapabilities,  // declared by the backend, asserted by conformance tests
    pub measurements: ModelMeasurements,  // measured on THIS device, or Unmeasured
    pub residency: ModelResidency,        // live scheduler state
}

pub struct ModelGeometry {
    pub params_total: ParamCount,
    pub params_active: ParamCount,        // == params_total for dense models
    pub layers: usize,
    pub max_context: TokenCount,
    pub quantisation: QuantFormat,
    pub residency_class: ResidencyClass,  // Resident | Hybrid | Streaming (expert store required)
}

pub enum ModelMeasurements {
    Unmeasured,
    Measured {
        resident_weight_bytes: u64,
        bytes_per_decode_token: u64,
        kv_bytes_per_1k_tokens: u64,
        decode_tokens_per_s: f32,
        prefill_tokens_per_s: f32,
        measured_on: DeviceFingerprint,
    },
}
```

> [!CAUTION]
> `ModelMeasurements::Unmeasured` is a first-class state, not a zero. A card that reports a plausible
> default throughput it never measured is exactly the fabricated-metric pathology Gate F exists to catch,
> and it would silently corrupt every §5.3 routing decision. Unmeasured ⇒ conservative branch.

### 7.2 Size class is derived, and it is not a proxy for speed

```rust
pub enum ModelSizeClass { Nano, Compact, Standard, Large, Flagship }
```

Derived from `params_total` (`Nano` < 2B, `Compact` 2–5B, `Standard` 5–12B, `Large` 12–40B, `Flagship`

> 40B) purely as a _human-legible_ label for UI grouping and hub filtering. Routing must read
> `measurements` and `params_active`, never the size class — §1.1 is the counter-example that proves size
> class and speed are different axes on MoE hardware.

### 7.3 Role fitness is derived, not hand-tagged

```rust
pub struct RoleFitness {
    pub orchestrator: Fitness,  // needs: tool calling, long context, planning quality
    pub worker: Fitness,        // needs: tool calling, cheap tokens, short context is fine
    pub summariser: Fitness,    // needs: cheap tokens; tool calling irrelevant
    pub titler: Fitness,        // needs: cheapest available; quality floor low
}
pub enum Fitness { Unsuitable(&'static str), Usable, Preferred }
```

Derivation is a pure function of `(capabilities, geometry, measurements)` so a newly downloaded model is
routable immediately with no curation step, and `Unsuitable` always carries the reason that disqualified it
(`"no tool calling"`, `"context 4096 < branch 9200"`). A hand-maintained tag table would rot the moment a
user downloads an arbitrary `owner/repo` from the hub — which `crates/flm-chat/src/app/models/mod.rs` explicitly
supports.

### 7.4 Residency is part of the card

`residency` (`Unloaded | Parked | Active`) belongs on the card because it is the single field that most
changes a delegation decision: choosing the `Active` model costs zero swaps, and a supervisor that cannot
see residency cannot make that trade. It is live scheduler state, so it is projected at read time, never
persisted.

## 8. Exposing models to supervisor agents, and the prompts that do it

### 8.1 Two surfaces, one rule: only decision-relevant fields

- **`list_models` tool** (read-only, `Permission::Pure`): the full roster on demand, for the rare case
  where the agent wants detail. Rendered from the same `ModelCard` values as the zone.
- **`<model_roster>` prompt zone** (a new Zone in `crates/flm-agent/src/prompts/prompt_zones.rs`): injected _only_
  when the run holds `spawn_subagent` **and** at least two models are usable. Otherwise it is zero tokens —
  the same progressive-disclosure discipline already used for the skills catalogue.

The zone renders one line per model, capped at the top eight by worker fitness, and carries exactly six
decision-relevant facts: id, size class, residency, measured decode speed (or `unmeasured`), context,
worker fitness. Cost per token appears only for paid remote backends.

### 8.2 A new roster template under `prompts/system/`

Rendered by a `model_roster` template, in the caveman register the rest of `prompts/` uses (verb + target +
key args, no prose):

```text
<model_roster>
Active model runs with zero swap cost. Parked/unloaded models cost one swap per wave.
| id | class | state | tok/s | ctx | worker |
| edge0-8b | standard | active | 34 | 128k | preferred |
| gemma-4-e4b | compact | parked | 21 | 128k | usable |
| edge0-35b | large | unloaded | unmeasured | 262k | usable |
Pick `worker_model` only when the active model cannot do the task. Same model for all tasks in one call.
</model_roster>
```

Three deliberate choices: state before speed (the swap is the dominant cost, so it is read first);
`unmeasured` printed verbatim rather than a guessed number; and the closing line stating the _policy_, so a
rejected request is unsurprising rather than a contradiction the model tries to work around.

### 8.3 The `spawn_subagent` contract must make waves the easy path

`prompts/tools/spawn_subagent.tmpl.md` currently declares the tool unwired and instructs the model to do
the work itself — correct today, and it must stay truthful until the backend is wired (Track L100). Its
target text takes a **task list**, not a single task, because $N$ sequential spawns are $N$ waves and up to
$2N$ swaps, while one call is one wave:

```text
Delegate independent tasks to child agents. Required: `tasks` (list; each `role` + `task_description`).
Batch every independent task into ONE call — one call is one scheduling wave.
Optional: `worker_model` (one model for ALL tasks in the call), `requested_capabilities`, `allowed_tools`.
Children cannot spawn children. Each child returns one report via `report_to_parent`.
Router may downgrade `worker_model` to the active model; the result states the reason.
```

### 8.4 The worker prompt states its own budget

The subagent identity header (`prompts/system/subagent_identity.tmpl.md`) already fixes the termination
invariant (`report_to_parent` with at least one artifact). Two additions make it optimal under this design:
tell the worker **which model it is and what its context is** (so it can size its own reading strategy),
and **bound the report** (the report is what the orchestrator pays prefill for on resume — an unbounded
report converts a cheap join into an expensive one).

Workers are not shown the roster and do not hold `spawn_subagent` (**I8**): it would be dead tokens and a
recursion hazard.

### 8.5 Prompt token budget

| Zone                                    | Cost when active | Cost when not applicable |
| --------------------------------------- | ---------------- | ------------------------ |
| `<model_roster>` (≤ 8 rows)             | ~120–180 tokens  | 0                        |
| `spawn_subagent` tool schema + contract | ~90 tokens       | 0 (tool not registered)  |
| `<subagent_identity>` header per worker | ~110 tokens      | n/a                      |

The roster is the only always-on addition, and it is gated on the run actually being able to delegate.

## 9. Anti-patterns this design forbids

| Anti-pattern                                            | Why it is forbidden                                                                                                      |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| Two local models decoding concurrently                  | Splits the bandwidth that bounds decode; doubles KV and residency for no throughput (§1.1)                               |
| Swapping between tool calls inside one turn             | Unbounded swaps per turn; the orchestrator is not idle, so the park has a real cost                                      |
| Heterogeneous worker models inside one wave             | Forfeits prefix sharing and batching, multiplies swaps (**I3**)                                                          |
| Silent downgrade when a requested model is refused      | Violates the visible-routing rule; the agent cannot adapt to a decision it never sees (**I5**)                           |
| Hardcoded swap cost or throughput constants             | Gate F fabrication; also device-dependent by construction (§1.3)                                                         |
| Re-prefilling history on resume                         | Turns a cheap join into a full prefill and hides a broken snapshot path (**I6**)                                         |
| Sharing a KDA recurrent state between parent and worker | Irreversible accumulator; produces plausible tokens and silent quality loss ([`prefix_cache.md`](prefix_cache.md) §10.4) |
| Workers spawning workers by default                     | Unbounded run trees and unbounded swap counts on a memory-budgeted device (**I8**)                                       |
| Deriving routing from `ModelSizeClass`                  | Size is not speed on MoE hardware (§1.1, §7.2)                                                                           |

## 10. Acceptance

Each item states the observable that proves it, in the repo's usual form (name the command, not "verified"):

| Property                     | Test                                                                                                               |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| One accelerator owner        | `test_model_slot_exclusive_ownership` — concurrent runs on two local models never overlap in device-held time      |
| Two swaps per wave, maximum  | `test_wave_swap_count` — a 4-task wave under a different worker model records exactly 2 park/resume pairs          |
| Resume does not re-prefill   | `test_resume_restores_without_prefill` — prefilled tokens on resume == tokens of the appended reports              |
| Cost model rejects bad swaps | `test_switch_inequality_rejects_slower_worker` — `gemma-4-e4b` workers under `edge0-8b` yield `SwapNotWorthIt`     |
| Unmeasured is conservative   | `test_unmeasured_never_switches` — a card with `Unmeasured` measurements never satisfies the predicate             |
| Budget refusal is visible    | `test_budget_refusal_reported` — admission failure surfaces `BudgetRefused` in the tool result and the UI event    |
| Uniform wave                 | `test_wave_model_uniformity` — a wave requesting mixed models is rejected before any swap occurs                   |
| Binding immutability         | `test_message_bindings_immutable` — a model switch leaves every prior message's binding byte-identical             |
| Fork on regenerate           | `test_regenerate_forks_branch` — regenerating under another model creates a sibling branch, original KV still hits |
| Roster is gated and bounded  | `test_model_roster_zone_budget` — zero tokens without `spawn_subagent` or with one model; ≤ 8 rows otherwise       |
| Roster never fabricates      | `test_roster_renders_unmeasured` — an unmeasured card renders `unmeasured`, never a number                         |
| Workers cannot spawn         | `test_worker_registry_excludes_spawn` — a spawned worker's registry contains no `spawn_subagent`                   |

## 11. Rollout order

1. **Wire real subagent dispatch** (`crates/flm-agent/src/subagents/subagent/mod.rs`,
   `crates/flm-agent/src/tools/spawn_subagent.rs`): remove the echo fallback, give children a real backend
   and a real narrowed registry, and make `tasks` a list. Nothing else in this document is measurable until
   a wave can actually run. Update `prompts/tools/spawn_subagent.tmpl.md` in the same change so the prompt
   stops declaring the tool unwired.
2. **`ModelCard` + measurements + roster** (`crates/flm-chat/src/catalogue.rs`,
   `crates/flm-agent/src/prompts/prompt_zones.rs`): typed card, derived fitness, `Unmeasured` state, gated zone, and
   `list_models`. Homogeneous waves already benefit; no scheduler change yet.
3. **Per-message bindings** (`crates/flm-chat/src/types/mod.rs` and the persistence layer): record, render the
   badge, fork on regenerate. Independent of the scheduler and immediately useful.
4. **`Engine::park()` / `Engine::resume()`** (`crates/flm-engine/src/state/mod.rs`,
   `crates/flm-runtime/src/tiered_state/mod.rs`) with the no-re-prefill test as the gate.
5. **`ModelAffinityScheduler` + `SwitchPolicy` + admission** (`crates/flm-runtime/src/scheduler.rs`), with
   `ModelSwitchCost` measured and the §5.3 predicate behind it.
6. **Measure on Cuttlefish before tuning** any quantum: park/resume cost, per-token traffic, and resume
   restore latency are the three numbers the whole policy rests on, and none of them may be guessed.

## 12. Unified Model Tiers, Cloud Catalogue Endpoints, Pre-Agent Triage, and Optimal Prefill Coalescing (`Track L116`)

### 12.1 Eliminating the Global "Local vs. Remote Executor Mode" Split

Remote/cloud API endpoints (`Google Gemini`, `Anthropic Claude`, `OpenAI`, `Mistral AI`, `OpenRouter`, `Groq`, `DeepSeek`, `flm-serve`, and `Custom`) are **first-class entries (`RemoteModelEntryConfig`) in the unified Model Catalogue** (`crates/flm-config/src/model_tiers/mod.rs`, `crates/flm-chat/src/app/models/mod.rs`), not a mutually exclusive global backend mode:

1. **Pre-filled Provider Templates & Fallback Display Naming**:
   - Users add a remote model directly in the model catalogue by picking a `CloudProviderPreset` (`Google`, `Anthropic`, `OpenAi`, `Mistral`, `OpenRouter`, `Groq`, `DeepSeek`, `FlmServe`, `Custom`), supplying an explicit `remote_model_id` (required — zero built-in cloud model defaults exist), supplying their API key (`env:VAR`, `keychain:KEY`, or direct token), and optionally entering a friendly `display_name`.
   - When `display_name` is omitted, `CloudProviderPreset::fallback_display_name(endpoint_url, remote_model_id)` formats the entry as `"{host}/{remote_model_id}"` (or `"{remote_model_id}"` without a leading `/` when no host URL is available).
2. **Capability & Context Window Auto-Discovery (`probe_remote_model_capabilities`)**:
   - **Live API Introspection (`probe_remote_model_capabilities` in `crates/flm-ffi/src/api/catalogue.rs` and `crates/flm-chat/src/remote_providers/model_probe.rs`)**: Queries the provider's `/models` metadata route (`GET /v1beta/models/{id}` on Google Gemini reading `inputTokenLimit` and `thinking`; `GET /v1/models` on Mistral reading `max_context_length` and `capabilities.{vision,function_calling}`; `GET /api/v1/models` on OpenRouter reading `context_length` and `architecture.input_modalities`) with a `5,000 ms` timeout, failing loudly when unreachable rather than fabricating vendor magic context windows.
   - **Explicit User Overrides**: Allows explicit per-model user overrides for `context_window`, `supports_vision`, `supports_audio`, `supports_video`, `supports_tools`, and `supports_thinking` in `[[model_tiers.remote_models]]`.

### 12.2 Use-Case Tagging & Active Model Tier Slots (`ModelTierSlot`)

1. **Special Use-Case Tags (`ModelUseCaseTag`, `crates/flm-config/src/tiers/mod.rs`)**:
   - Every local or remote model carries a `BTreeSet<ModelUseCaseTag>` (`GeneralChat`, `Coding`, `ToolUse`, `VisionUnderstanding`, `VoiceRecognition`, `SpeechSynthesis`, `ImageGeneration`, `Embedding`), auto-populated from architecture/modality metadata and editable by the user for catalogue filtering and dedicated pipeline routing.
2. **Candidate Tier Tags vs. Single Active Model Invariant (`ActiveTierRoster`)**:
   - Multiple models in the catalogue may carry `candidate_tiers: BTreeSet<ModelTierSlot>` for filtering, but **`ActiveTierRoster` enforces that at most ONE model ID is `active` per [`ModelTierSlot`]**:
     - `Tiny` (`tiny`): Local `0.5B–2B` ultra-fast pre-agent router and trivial responder.
     - `Small` (`small`): Local `3B–9B` workhorse (`edge0-8b`, `qwen3-4b`, `gemma-4-e4b`).
     - `Large` (`large`): Local `14B–35B+` flagship (`edge0-35b`).
     - `SmallCloud` (`small_cloud`): Unassigned (`None`) by default (zero built-in cloud defaults); populated only when the user explicitly registers a fast/cost-efficient remote endpoint and model ID.
     - `LargeCloud` (`large_cloud`): Unassigned (`None`) by default (zero built-in cloud defaults); populated only when the user explicitly registers a frontier remote endpoint and model ID.
   - `ActiveTierRoster::set_active` enforces strict locality: `Tiny`, `Small`, and `Large` accept only local checkpoints (`is_remote == false`), whereas `SmallCloud` and `LargeCloud` accept only remote endpoints (`is_remote == true`).

### 12.3 Smart Lightweight Pre-Agent Scheduler (`SmartTierScheduler`)

```mermaid
flowchart TD
    A["Incoming User Request + TurnRoutingDirective"] --> B{"Manual PinModel / PinTier?"}
    B -- "Yes" --> P["Skip Pre-Agent -> Run Pinned Model/Tier Directly"]
    B -- "No (SmartSchedule)" --> C{"Another Local Agent In Flight? (in_flight > 0)"}
    C -- "No (Idle: in_flight == 0)" --> D["Select Lowest Active Tier: Tiny -> Small -> Large -> SmallCloud -> LargeCloud"]
    C -- "Yes (Active Model M_active on GPU)" --> E["Coalesce Into M_active Prefill Batch (0 ms weight swap)"]
    D --> F{"Higher Permitted Tiers Available Above T_0?"}
    E --> F
    F -- "No" --> P
    F -- "Yes" --> G["Run Structured Pre-Agent Triage Prompt (tier_router_triage_system/user.tmpl.md) on T_0"]
    G --> H{"TriageDecision (with <= 2 JSON Repair Retries)"}
    H -- "(a) DirectReply" --> I["Return Immediate Response (1 Pass Total, 0 Extra Calls)"]
    H -- "(b) ContinueWithTools" --> J["Target = T_0 + RecommendedThinkingMode"]
    H -- "(c) RouteToTier(target_tier)" --> K["Target = target_tier + RecommendedThinkingMode"]
    J --> L{"Larger Local Model Already Active on GPU with Free Prefill Space?"}
    K --> L
    L -- "Yes" --> M["Dynamic Free-Prefill Upgrade to Active Larger Local Model (0 ms swap)"]
    L -- "No" --> N["Execute Agent Loop on Target Model + Record TurnScheduleTrace"]
    M --> N
```

1. **Idle Admission (`in_flight_agent_count == 0`)**:
   - Selects the first populated tier in `ModelTierSlot::initial_fallback_sequence(cloud_policy, is_offline)`:
     - `TurnCloudPolicy::Auto`: `Tiny -> Small -> Large -> SmallCloud -> LargeCloud` (with cloud tiers automatically masked out when `is_offline == true`).
     - `TurnCloudPolicy::DisableCloud`: `Tiny -> Small -> Large` (strictly local for this turn).
     - `TurnCloudPolicy::ForceCloudWithPreAgent`: `Tiny -> SmallCloud -> LargeCloud` (runs the local `Tiny` pre-agent first to answer trivial `(a)` / `(b)` queries on-device for free, while **ignoring `Small` and `Large` local models** so any complex escalation `(c)` goes directly to `SmallCloud` or `LargeCloud`).
2. **In-Flight Prefill Coalescing (`in_flight_agent_count > 0`)**:
   - When another agent is already executing on local model $M_{\text{active}}$ (e.g. `Small` or `Large`), loading `Tiny` would violate Invariant **I1** or incur `2 × C_swap` (`park + resume`). Instead, `SmartTierScheduler` **batches the incoming request onto $M\_{\text{active}}$'s prefill window** (`coalesced_into_active_prefill = true`), sharing the `M_total` batched `QMM` prefill pass with `0 ms` swap overhead.
3. **Structured Pre-Agent Decision (`TriageDecision` & `RecommendedThinkingMode`)**:
   - Whenever at least one higher tier is available above the initial tier $T_0$, $T_0$ executes `crates/flm-agent/prompts/tasks/tier_router_triage_system.tmpl.md` and `crates/flm-agent/prompts/tasks/tier_router_triage_user.tmpl.md` and emits a structured `TriageDecision`:
     - **(a) `DirectReply { complexity, reason, response }`**: For trivial requests requiring no tools, $T_0$ includes the complete user response inside the JSON payload, completing the turn in a single pass.
     - **(b) `ContinueWithTools { complexity, thinking_mode, reason }`**: Resumes the full tool-calling agent loop on $T_0$ with `thinking_mode` (`Off` = `0`, `Light` = `1024`, `Normal` = `2048`, `Deep` = `8192`, `Max` = `16384` tokens).
     - **(c) `RouteToTier { complexity, target_tier, thinking_mode, reason }`**: Routes the turn to `target_tier` (`Small`, `Large`, `SmallCloud`, or `LargeCloud`) and configures `thinking_mode` according to problem difficulty.
   - If a small model (`0.5B–2B`) outputs malformed JSON or an unavailable `target_tier`, `execute_pre_agent_triage_with_retries` (`tier_router.rs`, planned in `crates/flm-chat/src/`) feeds `build_triage_retry_repair_prompt` back at `temperature = 0.0` for up to `max_triage_retries = 2` attempts before safely falling back to `ContinueWithTools`.
4. **Dynamic Free-Prefill Upgrade**:
   - Before launching the main agent loop on a local target tier $T_{\text{target}} \in \{\text{Tiny}, \text{Small}\}$, if a strictly larger local model $T_{\text{active}} \succ T_{\text{target}}$ (e.g. `Large`) is **already `Active` on the GPU with free prefill capacity** (`remaining_prefill_tokens >= prompt_tokens`), `SmartTierScheduler::finalize_execution_plan` dynamically upgrades the turn to $T_{\text{active}}$ (`dynamically_upgraded_from_tier = Some(T_target)`), achieving superior model quality with zero weight-swap latency.
5. **Skipped Triage Keeps the Mounted Model**:
   - When the triage model is not resident and mounting it would evict the active local model, `SmartTierScheduler::serves_untriaged_turn_on_active_model` keeps the turn on that active model if it is one of the `available_higher_tiers` and not a heavy `Large` / `XLarge` model (even when partially loaded): no weight swap, a warm KV prefix, and no lost escalation. Otherwise the triage model is mounted as usual, so an untriaged turn is never silently pinned to `Tiny`.

### 12.4 Optimal Multi-Request Prefill & Same-Server Batch Coalescing

1. **Local Multi-Request `LCP` Deduplication & Packed Super-Sequence Prefill (`SmartTierScheduler::plan_optimal_multi_request_prefill`)**:
   - Across $K$ concurrent requests (`PrefillBatchInput`) targeting the same local model:
     - Extracts the **Longest Common Prefix (`shared_prefix_tokens = [0..L_common]`)** (system prompt, tool schemas, and shared conversation prefix), evaluating `shared_prefix_tokens` **strictly once (`1x` compute)** and CoW-forking the resulting `RadixKvCache` node (`0 B` duplicated MLA latent KV pages).
     - Packs the remaining uncached suffixes `tokens[L_i..]` into contiguous **`PackedPrefillSuperChunk`s** ($\sum \Delta_i \le 2048$ tokens) where each `PackedPrefillSegment` carries its own `(request_id, offset_in_chunk, token_count, rope_pos_offset)`, executing all linear and MoE projections (`QKV`, `DenseMlp`, `gather_qmm`) in **one batched matrix-matrix dispatch per layer** with block-diagonal causal attention isolation.
2. **Remote & Cloud Server Batch Coalescer (`plan_server_batch_coalescing` in `server_batch.rs`, planned in `crates/flm-chat/src/`)**:
   - Groups concurrent outbound remote requests by `ServerEndpointGroupKey { endpoint_origin, remote_model_id }`.
   - Computes the shared message prefix (`shared_prefix_messages`, 64-bit FNV-1a `shared_prefix_hash`), elects request `0` as `ServerPrefillRole::PrefixWarmingLeader` (placing an explicit prompt-cache breakpoint `cache_breakpoint_message_index = Some(shared_prefix_messages - 1)` for Anthropic `cache_control: {"type": "ephemeral"}` and `flm-serve` `RadixKvCache`), and tags followers with `x-flm-prefix-group`, `x-flm-prefix-role: follower`, and `x-flm-coalesced-batch-size` so the remote server evaluates the shared prefix **once (`1x` server prefill)** across all concurrent agents.

### 12.5 Unified 3-Way Model Runtime Algebra (`ModelRuntimeFamily::{OsSystem, LocalWeights, CloudApi}`)

Rather than treating OS-provided foundation models (`iOS/macOS 26+ FoundationModels.framework` `SystemLanguageModel.default`, `Android 14+ Google AICore Gemini Nano`, and `Web Built-In Prompt API`) as an ad-hoc special case, `flm-config`, `flm-chat`, `flm-ffi`, `flm-cli`, and `flm-train` unify every model entry under a single orthogonal 3-way runtime algebra (`crates/flm-config/src/os_models.rs`, `crates/flm-chat/src/os_system_backend.rs`):

| Runtime Family (`ModelRuntimeFamily`) | Canonical IDs                                                               | Execution Substrate                                       | App RAM Overhead                           | Disk Footprint                | Weight-Swap Cost (`C_swap`)                           |
| :------------------------------------ | :-------------------------------------------------------------------------- | :-------------------------------------------------------- | :----------------------------------------- | :---------------------------- | :---------------------------------------------------- |
| **`OsSystem`** (`os_system`)          | `os/apple-foundation-models`, `os/android-gemini-nano`, `os/web-prompt-api` | OS system daemon on dedicated ANE / AICore NPU            | **`0 B`** (OS-managed shared daemon pages) | **`0 B`** (provisioned by OS) | **`0 ms`** (concurrent with `flm-engine` GPU weights) |
| **`LocalWeights`** (`local_weights`)  | `qwen3-4b`, `edge0-8b`, `edge0-35b`, `gemma-4-e4b`, …                       | `flm-engine` (`Vulkan` / `Metal` / `WebGPU` / `CPU`)      | Resident weight + KV budget                | `0.4 GB – 20+ GB` SafeTensors | Measured EWMA `park + resume`                         |
| **`CloudApi`** (`cloud_api`)          | User-configured `<provider>/<model-id>` endpoints (`None` by default)       | Outbound HTTPS / SSE / HTTP/2 via `RemoteProviderBackend` | **`0 B`**                                  | **`0 B`**                     | **`0 ms`** (network RTT bound)                        |

1. **First-Class Catalogue & Optional Per-Model Toggles (`OsSystemModelEntryConfig`)**:
   - `ChatApp::list_catalogue()` emits `CatalogueModelListing` rows with a strongly-typed `ModelRuntimeDescriptor::{OsSystem, LocalWeights, CloudApi}`.
   - Each `OsSystemModelEntryConfig` is an optional first-class model (`enabled: true` by default) that users can toggle via `ChatApp::set_os_system_catalogue_model_enabled`, CLI (`flm models set-os --id os/apple-foundation-models --enabled true --tier tiny`), or the Flutter Model Manager (`os_system_model_toggle_*` pills and `ModelPickerPill`).
2. **Zero-RAM Pre-Agent Triage & Automatic `Tiny` Tier Promotion**:
   - Because `ModelRuntimeFamily::OsSystem` executes in the OS daemon's dedicated ANE/NPU address space (`0 B` app RAM, `0 ms` GPU weight swap), assigning `os/apple-foundation-models` or `os/android-gemini-nano` to `ModelTierSlot::Tiny` allows `SmartTierScheduler` to run the structured triage prompts (`tier_router_triage_system.tmpl.md` / `tier_router_triage_user.tmpl.md`) without evicting or unparking a resident `LocalWeights` workhorse (`qwen3-4b` / `edge0-8b` / `edge0-35b`) on the GPU.
   - When `roster.tiny` is unset or its local checkpoint is not yet downloaded, `ChatApp::capture_scheduler_runtime_snapshot` automatically promotes a `Ready` enabled `OsSystem` model into `roster.tiny` so `SmartTierScheduler` has an instant zero-overhead on-device router out of the box.
3. **Black-Box OS NPU Teacher → Rust Student Distillation (`OsSystemTeacherDistillationTrainer`)**:
   - Even when OS foundation model APIs (`LanguageModelSession.respond(to:)` on iOS/macOS, `GenerativeModel` on Android AICore) expose only sampled text/JSON responses rather than raw vocabulary logit vectors, `crates/flm-train/src/{os_system_teacher,os_system_teacher_trainer}.rs` (`OsSystemTeacherProvider` + `OsSystemTeacherDistillationTrainer`) harvests structured `(prompt, teacher_chosen_response, student_rejected_response, rubric_score)` JSONL trajectories on-device and trains `flm-train` student LoRA / ORPO / DPO adapters entirely in Rust.
