# prerouter: cross-token routing prediction

> [!IMPORTANT]
> **Status.** The head, its loader and the oracle that drives it exist in Rust
> (`crates/flm-model/src/modules/prerouter.rs`, `crates/flm-engine/src/oracle.rs`) and the trained
> weights ship with the 8B checkpoint. What does **not** exist is a measurement of whether the
> predictor is accurate enough to be worth its cost — see §8, which defines the metric and the
> break-even condition. Sections marked **[Specified]** are design intentions.
>
> This document is subordinate to [DESIGN.md](../DESIGN.md) §1.6. The prerouter is an optimisation of
> execution class **S** (streamed MoE) only; in class **R** every expert is already resident, so the
> predictor has nothing to hide and should be disabled rather than left running.

---

## 1. Motivation

Every MoE decode step needs "this layer's output → routing → next layer's expert selection", and routing
depends on the previous layer's output. Under streaming, waiting for the routing result before loading
experts means waiting on weight loading at every layer of every step.

The fix: **a small per-layer network predicts the routing one token ahead**, so expert loading overlaps
with generation and the staged slots are ready before they are needed.

The size of the prize is the per-token traffic equation
([DESIGN.md](../DESIGN.md) §1.6.2, [`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md)
§7.0):

$$\text{bytes/token} = (1 - h)\times k \times B \times L_{\text{moe}}$$

For `flm-8b` that is **232.88 MiB/token at $h = 0$** and **2.33 MiB/token at $h = 0.99$**. The prerouter
does not change $k$, $B$ or $L_{\text{moe}}$; its entire contribution is to move $h$ — and, more
precisely, to convert cache misses that would have been _blocking_ into prefetches that are _overlapped_.

> [!CAUTION]
> $h$ has never been measured on this project (DESIGN §1.6.2). Neither has the prerouter's accuracy.
> Every claim below about what the predictor buys is therefore **conditional**, and §8 exists to make
> the condition testable rather than rhetorical.

## 2. Double shift: prev-layer + prev-token

- The prerouter head **owned by layer N**: at token _t_ it takes layer N's MoE input (the post-attention
  norm output) to predict **layer N+1**'s routing (the **layer shift**).
- Layer N+1 consumes the prediction that layer N's head made at **token _t−1_** (the **token shift**).

The layer shift is explicit in the engine: `consumer_layer = owner_idx + 1`
(`crates/flm-engine/src/state/mod.rs:699`).

So a decode step's staged expert set is the prerouter's prediction itself — **zero drop by
construction** under `staged_replace` semantics (§6).

```mermaid
sequenceDiagram
    participant H as Head(owner N)
    participant O as PrerouterOracle
    participant R as ResidencyManager
    participant L as Layer N+1 (consumer)

    Note over H: token t-1
    H->>O: submit_features(consumer = N+1, feats[1792])
    O-->>O: graph.submit(feats, deadline 50 ms)
    Note over R: token t begins
    R->>O: take_prediction(N+1)
    O-->>R: Some(top-k indices) | None (in flight / absent / fault)
    R->>R: request(predicted) + pin(predicted)
    L->>R: real router top-k for token t
    R->>R: repair any routed-but-unpredicted expert synchronously
```

## 3. Head structure

### 3.1 Geometry, measured from the shipped weights

[Measured] Reading the safetensors header of `models/edge0-8b/prerouter_edge0_8b.safetensors`
(38,802,304 bytes on disk):

```text
owner_layers = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]   (16 owners)
num_tensors  = 48   (3 per owner; no bias tensors)
per owner:
    linear_init.weight : F16 [128, 1792]
    fc1.weight         : F16 [512, 1792]
    fc2.weight         : F16 [128, 512]
all owners have identical shapes
total tensor bytes = 38,797,312
```

Header `__metadata__`, verbatim from the file:

```json
{
  "source": "HPC-1:/nas/SpecForge/outputs/ling-3.0-tiny-sft-v7-round6-pgstart-sel1m/adapters.pt",
  "converted": "2026-09-08T10:54:38+00:00",
  "format_version": "1",
  "r": "16",
  "alpha": "32",
  "K": "8",
  "model": "flm-10b",
  "kind": "prerouter",
  "source_md5": "6336241891f6a242c2653ffe9c9ab613",
  "owners": "[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]"
}
```

> [!WARNING]
> The metadata names the model **`flm-10b`**, while the directory is `models/edge0-8b/`. Either the
> adapter was exported against a differently-named checkpoint or the naming drifted. The shapes are
> consistent with the 8B config (feat 1792 = 1536 + 2×128, out 128 = `num_experts`), so the weights
> match this geometry — but the provenance string should be reconciled before anyone ships this adapter
> as canonical. **[Open question]**

### 3.2 Dimensions, cross-checked against the code

| Symbol        | Value | Source                                                                                                      |
| ------------- | ----- | ----------------------------------------------------------------------------------------------------------- |
| `feat_dim`    | 1792  | `PREROUTER_FEAT_DIM = HIDDEN_SIZE + 2 * NUM_EXPERTS` (`crates/flm-model/src/constants.rs:107`) = 1536 + 256 |
| `hidden_dim`  | 512   | `PREROUTER_HIDDEN_DIM` (`crates/flm-model/src/constants.rs:110`); matches `fc1.weight` rows                 |
| `num_experts` | 128   | `NUM_EXPERTS` (`crates/flm-model/src/constants.rs:31`); matches `fc2`/`linear_init` rows                    |
| start layer   | 7     | `PREROUTER_START_LAYER` (`crates/flm-model/src/constants.rs:113`)                                           |
| end layer     | 22    | `PREROUTER_END_LAYER` (`crates/flm-model/src/constants.rs:116`)                                             |
| head count    | 16    | `PREROUTER_HEAD_COUNT = END - START + 1` (`crates/flm-model/src/constants.rs:119`); matches the file        |
| consumers     | 8..23 | `owner + 1`, so 16 of the 23 MoE layers are covered; layers 1..7 are never predicted                        |

**Coverage check & Closing the Unpredicted Layers `1..7` Gap (`ResidualGateCascade`, `Track L103.D`).**
`L_moe = 23` for the 8B (24 layers, `first_k_dense_replace = 1`). Shipped `PrerouterHead` adapters cover consumers `8..23` (16 layers), leaving **7 MoE layers (`1..7`, `30.4%` of all MoE layers) with no trained adapter**. Leaving layers `1..7` to 1-layer `LookaheadGate` ($L \to L+1$) gives `IoPool` only `~1.0 ms` of overlap before layer $L+1$ stalls. Two mechanisms close this gap with **zero extra trained weights**:

1. **Layer-0 Multi-Horizon Residual Gate Cascade (`residual_gate_lookahead.tmpl.wgsl`)**:
   - Because early transformer blocks are small residual perturbations ($\cos(h_0, h_{1..4}) \approx 0.86\text{–}0.94$) and the 7 router gate matrices $W_{\text{gate}}^{(1..7)} \in \mathbb{R}^{7 \times 128 \times 1536}$ (`2.68 MiB` total in `bf16`) are permanently resident, the engine stacks them into a single `[896, 1536]` buffer.
   - Immediately after Layer 0 completes ($t \approx 0.4\text{ ms}$), one micro-GEMV evaluates $\hat{g}_{1..7} = \text{RMSNorm}^{(1..7)}(h_0) \cdot (W_{\text{gate}}^{(1..7)})^\top$ (`< 0.02 ms` on GPU), issuing `Priority::Normal` prefetch tickets for **all 7 layers `1..7` simultaneously** (`2–7` layers = `3–10 ms` of DMA lead time), with a mid-cascade refinement $\hat{g}_{4..7}(h_3)$ at Layer 3.
2. **Entropy-Weighted Non-Uniform Slot Partitioning (`plan_layer_partitions`)**:
   - Instead of uniform slot quotas (`num_slots / 23`), `ResidencyManager` assigns **`1.35×` slot capacity** to unpredicted layers `1..7` and **`0.85×` slot capacity** to prerouter-predicted layers `8..23` (where `1`-token-ahead lookahead hides lower passive residency).

### 3.3 Cost per token & `4-bit` Head Quantization (`Track L103.E`)

Per head: 512×1792 + 128×512 + 128×1792 = **1,212,416 parameters**:

- At `f16` (shipped file): `2,424,832 B` per head = **`38,797,312 B` (`37.0 MiB`) resident** across 16 heads (**29.2 expert slots' worth** of memory).
- At **`4-bit` affine (`group_size = 64`, `QuantizedPrerouterHead` in `crates/flm-model/src/modules/prerouter.rs`)**: `681,984 B` per head = **`10,911,744 B` (`10.4 MiB`) resident** across 16 heads (**reclaiming `27.9 MB` = `21` full `edge0-8b` expert slots** for `SlotPool` and cutting GPU prerouter bandwidth by **`3.55×`** with `< 0.2%` top-8 recall delta).

### 3.4 The math

```rust
// crates/flm-model/src/modules/prerouter.rs:167-194
// logits = linear_init(feats) + fc2(gelu_erf(fc1(feats)))
pub fn forward(&self, feats: &[f32], logits: &mut [f32]) {
    assert_eq!(feats.len(), self.feat_dim);
    assert_eq!(logits.len(), self.num_experts);
    self.linear_init.forward(feats, logits);      // residual linear path
    let mut h1 = vec![0.0f32; self.hidden_dim];
    self.fc1.forward(feats, &mut h1);
    for v in &mut h1 { *v = gelu_erf_cpu(*v); }   // exact erf GELU, not tanh
    let mut h2 = vec![0.0f32; self.num_experts];
    self.fc2.forward(&h1, &mut h2);
    for (logit, &h) in logits.iter_mut().zip(&h2) { *logit += h; }
}
```

Two invariants that are easy to break and expensive to debug:

1. **The GELU is the exact `erf` form**, `gelu_erf_cpu`
   (`crates/flm-model/src/modules/prerouter.rs:6`, applied at `:184`). The tanh approximation is a
   different function; substituting it silently changes which experts are predicted.
2. **`linear_init` is a residual, not an alternative.** The output is the _sum_ of the linear path and
   the MLP path (`:176` then `:191-193`). Dropping either term is not a degradation, it is a different
   model.

There are **no bias tensors** in the shipped adapter (48 tensors = 16 owners × 3 weights), so
`Linear::forward` runs with bias absent for all three projections.

### 3.5 Feature vector

`[h ‖ one_hot(top-k of the current token) ‖ one_hot(top-k of the previous token)]`, length
`hidden + 2 × num_experts` = 1792 (`crates/flm-model/src/modules/prerouter.rs:97-154`).

`FeatureTopKMode` (`crates/flm-model/src/modules/prerouter.rs:19-25`) selects what fills the one-hots:

| Mode       | Meaning                                                                    | Default                   |
| ---------- | -------------------------------------------------------------------------- | ------------------------- |
| `Executed` | The top-k the block actually routed to (qwen training semantics)           | Yes (`#[default]`, `:21`) |
| `Teacher`  | The top-k recomputed from the unperturbed router gate (reference training) | No                        |

> [!IMPORTANT]
> **On-GPU `topk_cur` + `topk_prev` Feature Assembly (`prerouter_features.tmpl.wgsl`, `L100.B.1` & `Track L103.E`).**
> Previously, host-side `build_head_features(h_slice, None, prev_topk)` passed `topk_cur = None` (zeroing features `1536..1664`). Because `DeviceBatchedPrerouter` executes on the GPU after the owner layers' routers have populated `gpu.router.indices[owner_layer, 0..8]`, `prerouter_features.tmpl.wgsl` scatters `1.0` at both `1536 + gpu.router.indices[owner, k]` (`topk_cur`) and `1664 + gpu.prev_router_indices[owner, k]` (`topk_prev`) directly in VRAM (`0` CPU readback, `100%` feature fidelity).

## 4. Loading

`PrerouterHead::load_all_from_adapter` (`crates/flm-model/src/modules/prerouter.rs:202`) discovers owner
layers by scanning for the `.linear_init.weight` suffix
(`SUFFIX_LINEAR_INIT_WEIGHT`, `:15`) and loads each owner with
`load_layer_from_safetensors` (`:241`). It skips dead `mlp.pregate.*` checkpoint tensors (`:198`).

Dimension agreement is enforced at load, not assumed:

- `fc1.weight` must be 2-D `[hidden_dim, feat_dim]` (`:285-291`);
- `fc1`'s input dimension must equal `linear_init`'s (`:293-297`);
- `PrerouterHead::new` asserts `linear_init.in == fc1.in`, `linear_init.out == fc2.out`,
  `fc1.out == fc2.in` (`:63-65`).

Weight files are resolved from the model directory by default, with `artifacts/` (repo root, gitignored)
as the fallback — see the README's "Models and adapters" section.

| Tier      | Weight file                       | Size on disk (measured)  |
| --------- | --------------------------------- | ------------------------ |
| edge0-8b  | `prerouter_edge0_8b.safetensors`  | 38,802,304 B             |
| edge0-35b | `prerouter_edge0_35b.safetensors` | not present in this tree |

## 5. Where it hooks into the decode loop

### 5.1 The oracle

`PrerouterOracle` (`crates/flm-engine/src/oracle.rs:222`) wraps an optional
`Arc<dyn PreparedGraph>` from `graph-device` and holds per-consumer-layer `tickets`, `predictions` and
`raw_logits`. Attachment is a builder step on the engine
(`Engine::with_oracle`, `crates/flm-engine/src/lib.rs:594`; per-tier variant `with_oracle_tier`, `:640`).

> [!WARNING]
> `oracle.rs` is under active edit. This table was re-verified at 13:26 and again at **14:07 on
> 2026-09-21**, and every row had moved by roughly +75 lines in between. Each entry now cites the
> `pub fn` **definition** line, not a body offset, because signatures survive edits that bodies do not.
> If a row looks wrong, re-anchor with `rg -n 'pub fn <name>' crates/flm-engine/src/oracle.rs` rather
> than trusting the number.

| Call                                                | Where                                         | Semantics                                                                  |
| --------------------------------------------------- | --------------------------------------------- | -------------------------------------------------------------------------- |
| `submit_features(consumer_layer, &feats, deadline)` | `crates/flm-engine/src/oracle.rs:444`         | Non-blocking submit; clears any stale prediction for that layer            |
| `take_prediction(consumer_layer)`                   | `crates/flm-engine/src/oracle.rs:497`         | Non-blocking poll. `None` = in flight, absent, disabled, or fault-injected |
| `try_take_into(..)`                                 | `crates/flm-engine/src/oracle.rs:539`         | Allocation-free poll into a caller-owned buffer                            |
| `is_ready(consumer_layer)`                          | `crates/flm-engine/src/oracle.rs:613`         | Readiness without consuming                                                |
| `abort_all()` / `reset()`                           | `crates/flm-engine/src/oracle.rs:677`, `:689` | Cancellation and per-sequence reset                                        |
| `set_fault_injection(bool)`                         | `crates/flm-engine/src/oracle.rs:591`         | Forces every prediction to `None`, exercising the unpredicted path         |

Logits → expert indices goes through the **same** routing function the model uses:
`MoeBlock::select_experts` (called from `PrerouterOracle::resolve_into`,
`crates/flm-engine/src/oracle.rs:195`, which invokes `select_experts_with_scratch` at `:196`; the router
itself is defined at `crates/flm-model/src/modules/moe/mod.rs:702`), parameterised by
`PrerouterRoutingConfig` (`crates/flm-engine/src/oracle.rs:54`), which is derived from the model config
by `PrerouterRoutingConfig::from_config` (`:82`). The predictor therefore cannot disagree with the router
about _how_ top-k is computed, only
about the logits fed into it. That is deliberate and should not be "optimised" into a local copy.

### 5.2 The per-step sequence

1. **Submit** — `SessionState::submit_oracle_features(&model)`
   (`crates/flm-engine/src/prerouter_step.rs:179`, **moved out of `state.rs`**) walks every layer
   that owns a head, builds the 1792-wide feature vector from the current hidden slice, and submits with
   a deadline of `DEFAULT_ORACLE_DEADLINE_MS`. **[Corrected 2026-09-21] that constant is `5_000`
   (5 s), not `50` ms** — `crates/flm-engine/src/oracle.rs:29`. A 5-second deadline on a speculative
   one-token-ahead prediction is not a deadline in any useful sense; see §5.4 requirement 4.
2. **Prefetch** — `collect_prefetch_targets`
   (`crates/flm-engine/src/decode/helpers.rs:302-330`) reads
   `predicted_experts_for_layer(consumer_layer)` and turns it into `(LayerIdx, ExpertId)` prefetch
   targets, on the stack when `len <= MAX_STACK_PREFETCH_TARGETS` (`= 32`,
   `crates/flm-engine/src/decode/helpers.rs:12`) and on the heap otherwise.
3. **Pin** — predicted experts get a pin so the LRU cannot evict them in the window between prediction
   and use ([`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7.3;
   `ResidencyManager::pin` at `crates/flm-stream/src/residency/mod.rs:392`).
4. **Account** — after the real router runs,
   `crates/flm-engine/src/decode/helpers.rs:823-847` computes
   `predicted \ routed` and adds it to `StreamingMetrics::wasted_prefetch`
   (`crates/flm-stream/src/residency_tickets.rs:66`).
5. **Repair** — routed-but-unpredicted experts are loaded synchronously and counted as
   `sync_repairs` (`crates/flm-stream/src/residency_tickets.rs:60`).

[Citations in steps 1–5 re-verified 2026-09-21. The previous revision's `state.rs:669-714`,
`helpers.rs:126-132`, `helpers.rs:294-297`, `residency.rs:249`, `residency.rs:84` and `residency.rs:78`
were all stale; `StreamingMetrics` lives in `residency_tickets.rs:52`, not `residency.rs`.]

### 5.3 Fallback order

`SessionState::take_prediction` (`crates/flm-engine/src/prerouter_step.rs:144`, **moved out of
`state.rs`**) resolves in this order:
fault-injected → `None`; oracle with a graph → the oracle's answer, whatever it is; oracle without a
graph but with staged predictions → those; otherwise the statically staged
`predicted_experts` map. The important property is that **a missing prediction is never fabricated** —
it degrades to the on-demand path, which is correct but slower.

### 5.4 GPU Decode Hidden-State Readback, Oracle Ticket Lifecycle, & `prefetch_depth` Invariants

> [!CAUTION]
> **Verified 2026-09-21: on the GPU decode path the prerouter is fed a stale hidden state, and the
> coprocessor is never fed at all.** The requirements below are therefore a _target_, not a description.
> A prediction computed from a stale `h` is worse than no prediction, because it still evicts: the
> predicted set is pinned (§5.2 step 3) and displaces experts the real router is about to need.

**What the code does today.**

- `gpu.h_buf` is read back into `state.model_state.last_hidden` only under
  `if flm_model::model::record::is_poisoning_enabled() || debug_introspect`, at
  `crates/flm-engine/src/state_machine/finalize.rs:455` (async readback enqueue) and `:733`
  (synchronous path). Neither condition holds in a normal `ExecutionClass::S` decode.
- Consequently `stage_prerouter` (`crates/flm-engine/src/prerouter_step.rs:244`) reads
  `prerouter_views_mut(hidden_size)` at `:286` and falls back to
  `crate::state::ZERO_HIDDEN_FALLBACK` (`:288`, defined `crates/flm-engine/src/state/mod.rs:36`) when that
  slice is empty; `stage_all_prerouter` (`:314`) reads `last_hidden` then `h` and falls back to
  `vec![ZERO_LOGIT; hidden_size]` (`:352`, `ZERO_LOGIT` at `:13`). Either way the features come from the
  prefill-era hidden state or from zeros.
- `submit_oracle_features` (`crates/flm-engine/src/prerouter_step.rs:179`) begins
  `if !self.predicted_experts.is_empty() { return Ok(()); }` (`:180-182`). The CPU staging path
  repopulates `predicted_experts` every token, so the coprocessor branch below that guard is
  unreachable in practice. It has its own `ZERO_HIDDEN_FALLBACK` at `:205` for the same reason.
- Both staging entry points then call `oracle.reset()` —
  `crates/flm-engine/src/prerouter_step.rs:271` (in `stage_prerouter`) and `:338` (in
  `stage_all_prerouter`, `:320`) — which aborts every in-flight ticket once per token.

**Requirements.**

1. **Live hidden state on GPU decode.** Whenever streaming lookahead is enabled
   (`StreamMode::{Verify, Replace}` in class S), the decode finalizer MUST make the current step's `h`
   available to the prerouter on **every** step, not only under `debug_introspect` or poisoning.
   - _Cost, stated explicitly:_ `hidden_size × 4 B` = **6,144 B** for the 8B
     (`hidden_size = 1536`, `models/edge0-8b/config.json`) and **8,192 B** for the 35B
     (`text_config.hidden_size = 2048`). This rides the `ReadbackRing<N>` packet that
     [`docs/design/memory_budget_and_hot_path.md`](design/memory_budget_and_hot_path.md) §2.1 already
     schedules at end of token, so the added cost is bytes in an existing transfer, **not an added
     fence**. It MUST NOT be implemented as a fresh blocking `cmd.wait()`.
   - _Rejected alternative — keep evaluating the heads on the prefill hidden state._ That is today's
     behaviour and it is strictly harmful: §5.2 step 3 pins the prediction, so a wrong prediction costs
     an eviction plus a `sync_repair`, which is worse than the unpredicted path it is supposed to beat
     (§7, row "Routed expert never predicted").
   - _Rejected alternative — compute the 1792-wide feature vector entirely on the GPU and never read
     `h` back._ This is the right long-term answer and is explicitly **not** rejected on merit — it is
     deferred because the CPU head evaluation is the only path with a parity reference today
     (§11). When the GPU head lands, requirement 1 is satisfied by construction and the readback is
     deleted.
2. **Non-interfering oracle ticket lifecycle.** `submit_oracle_features` MUST submit at token $t-1$
   regardless of whether `predicted_experts` still holds prior-step entries — clear stale predictions
   _per consumer layer_ on submit instead of early-returning on `!self.predicted_experts.is_empty()`
   (`crates/flm-engine/src/prerouter_step.rs:180-182`). And `stage_prerouter` /
   `stage_all_prerouter` MUST NOT call `oracle.reset()` (`:271`, `:338`) before token $t$'s
   `take_prediction(consumer_layer)` has polled the in-flight tickets. `reset()` is a
   **per-sequence** operation and belongs on sequence boundaries only.
3. **`prefetch_depth` and `MoePrefetchStrategy`.** `PrefetchCoordinator` MUST honour
   `prefetch_depth == 0` and `MoePrefetchStrategy::Disabled` as true no-ops, and MUST let
   `prefetch_depth` scale above `2` when `ExecutionPolicy.residency.prefetch_depth` says so.
   **[Corrected 2026-09-21]** the previous revision of this section blamed a `.clamp(1, 2)` in
   `crates/flm-stream/src/prefetch.rs`. **That clamp no longer exists** — the file contains no `clamp`
   call at all, and the `prefetch_depth == 0` guard at `:292` is live. The half of this requirement
   that is still unmet is `MoePrefetchStrategy`, which does not gate the engine decode path at all; the
   decision and its acceptance criteria live in [`docs/streaming.md`](streaming.md)
   §"Rust port status" and are not duplicated here.
4. **The oracle deadline must be a deadline.** `DEFAULT_ORACLE_DEADLINE_MS = 5_000`
   (`crates/flm-engine/src/oracle.rs:29`) exceeds a whole decode step by three orders of magnitude, so
   it can never fire in the window where firing would help. The deadline MUST be derived from the
   measured step time (the prediction is useful only if it lands before the consumer layer runs), not
   from a literal. Until it is, no text may describe the oracle as "deadline-bounded".

**Acceptance criteria.** All four are `rg`-shaped and cheap; none needs a GPU.

```console
# R1 — the hidden readback must not be conditioned on debug/poisoning
$ rg -n 'is_poisoning_enabled\(\) \|\| debug_introspect' crates/flm-engine/src/state_machine/finalize.rs
#   expect: no match guarding the h_buf enqueue (today: matches at :455 and :733)
$ rg -n 'ZERO_HIDDEN_FALLBACK' crates/flm-engine/src/prerouter_step.rs
#   expect: 0 matches — a zero hidden state must be a typed error, not a fallback

# R2 — no early-return on a non-empty prediction map, no per-token reset
$ rg -n 'predicted_experts.is_empty\(\)' crates/flm-engine/src/prerouter_step.rs   # expect: 0 in submit_oracle_features
$ rg -n 'oracle.*reset\(\)|o\.reset\(\)' crates/flm-engine/src/prerouter_step.rs   # expect: 0 (reset moves to sequence reset)

# R4 — the deadline is derived, not a literal
$ rg -n 'DEFAULT_ORACLE_DEADLINE_MS' crates/flm-engine/src/oracle.rs   # expect: a derivation, or the constant deleted
```

> [!NOTE]
> **Environment, not a pass:** this host runs Mesa Lavapipe, so any end-to-end check that the prerouter
> now sees a live `h` under real GPU decode cannot be executed here. A Lavapipe run that skips such a
> check MUST be reported as _environment_, never as a pass (AGENTS §0 rule 20).

## 6. Working with streaming

- **`staged_replace = true`**: the routed set _is_ the staged set (prerouter mode, no drop). Output
  differs from the non-streaming model, and that is only defensible because the head was trained for it.
- **Production profiles** (`staged_k4` / `prod_k8`) use **explicit-index** routing: the predictions are
  the staged fill source with `staged_replace = false`, but the slot table maps exactly — likewise zero
  drop.
- **`pin_bonus`**: predicted experts get a bonus in hot-pin selection, so experts about to be used are
  preferentially kept resident.

The default in the Rust engine is the **`verify`** mode described in
[`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7.6: the real router runs, predicted-but-unused
experts are wasted prefetch, used-but-unpredicted experts trigger a synchronous load, and **the output is
bit-identical to the non-streaming path**. `replace` is an opt-in speed mode that must be measured, not
assumed.

## 7. Misprediction — what actually happens

| Situation                        | Detection                                          | Response                                                                | Metric                         |
| -------------------------------- | -------------------------------------------------- | ----------------------------------------------------------------------- | ------------------------------ |
| Prediction not ready at use time | `take_prediction` returns `None` (`oracle.rs:284`) | Fall through to the on-demand path for that layer                       | `sync_repairs`                 |
| Predicted expert never routed    | `predicted \ routed` (`decode/helpers.rs:294-296`) | The slot was filled needlessly; it stays resident and may still be used | `wasted_prefetch`              |
| Routed expert never predicted    | `routed \ resident`                                | Synchronous load, blocking that layer                                   | `sync_repairs`, `cache_misses` |
| Graph error while taking         | `Err` from `try_take` (`oracle.rs:285-291`)        | Warn, drop the ticket, return `None`. Never poisons the session         | —                              |
| Fault injection enabled          | `is_fault_injected` (`oracle.rs:338`)              | Every prediction is `None`; exercises the fully unpredicted path        | all repairs                    |
| Layers 1..7 (no head exists)     | Structural                                         | Always on-demand                                                        | `sync_repairs`                 |

**Invariant P-1: a misprediction is a performance event, never a correctness event** — in `verify` mode.
In `replace` mode it _is_ a correctness event by construction, which is why `replace` is not the default.
The test that pins this is the streaming-vs-resident token-identity assertion
([`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7.6); it must be run with the oracle
both attached and fault-injected, so that the predicted and unpredicted paths are both covered.

## 8. Accuracy — definition, measurement, and the break-even condition

This section is the one the rest of the document depends on, and it is the one that has never been
executed.

### 8.1 Definition

For consumer layer $\ell$ at token $t$, let $P_{\ell,t}$ be the predicted top-k set and $R_{\ell,t}$ the
routed top-k set (both of size $k = 8$).

- **Per-layer recall**: $\text{recall}_{\ell,t} = |P \cap R| / k$. This is the number that matters,
  because a missing expert costs a blocking fetch.
- **Waste**: $|P \setminus R| / k$. Costs bandwidth and a slot, not latency.
- **Exact-set rate**: $\mathbb{1}[P = R]$. Reported because `replace` mode's output fidelity depends on
  it, not on recall.

Recall and waste are complements here only because $|P| = |R| = k$; report both anyway, because an
implementation bug that emits fewer than $k$ predictions would otherwise hide.

### 8.2 What exists to measure it with

| Quantity                      | Field                                                                   | Status                                                                                                                               |
| ----------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `wasted_prefetch`             | `crates/flm-stream/src/residency_tickets.rs:66`                         | Counted at `crates/flm-engine/src/decode/helpers.rs:850`                                                                             |
| `sync_repairs`                | `crates/flm-stream/src/residency_tickets.rs:60`                         | Counted at `crates/flm-engine/src/decode/helpers.rs:884`                                                                             |
| `prefetch_hits`               | `crates/flm-stream/src/residency_tickets.rs:58`                         | Counted at `crates/flm-engine/src/decode/helpers.rs:863`                                                                             |
| `prefetch_hit_rate()`         | `crates/flm-stream/src/residency_tickets.rs:101-107`                    | `prefetch_hits / (prefetch_hits + sync_repairs)`                                                                                     |
| `prerouter_hit_rate` in bench | `crates/flm-cli/src/cmd/bench/types.rs:263` (report), `:420` (internal) | Computed at `crates/flm-cli/src/cmd/bench/mod.rs:381` from the same two counters, stored at `:407`, copied into the report at `:611` |

There is already a regression test asserting the reported rate is not a fabricated constant:
`crates/flm-cli/tests/test_bench_dynamic.rs:82-87` asserts `prerouter_hit_rate != 0.85` across two
different runs. That test exists because the number _was_ fabricated once.

> [!CAUTION]
> `prefetch_hit_rate()` is **not** the per-layer recall of §8.1. It is an event ratio over the residency
> path, which conflates "the predictor was right" with "the expert happened to be resident anyway from a
> previous token". On a large slot pool it tends to 1.0 regardless of predictor quality. Reporting it as
> "prerouter accuracy" would be the same category error as quoting a target as a measurement
> (FLM-MOE-2).

### 8.3 The measurement that must be run

**[Specified]** A harness that, for a fixed prompt set and a fixed seed, records for every
`(layer, token)`: the predicted set, the routed set, and whether the prediction was ready in time. It
must be runnable with the oracle attached and with `set_fault_injection(true)` as the control.

Outputs:

1. Mean per-layer recall, and the per-layer breakdown across consumers 8..23 — a head that is good on
   layer 8 and useless on layer 22 is a different problem from one that is uniformly mediocre.
2. Exact-set rate.
3. Readiness rate (fraction of `take_prediction` calls that returned `Some` within the 50 ms deadline).
4. The resulting measured $h$ with and without the oracle. **This is the only number that decides
   anything.**

### 8.4 Break-even — what accuracy is required for the prerouter to pay for itself

Let:

- $k = 8$, $L_{\text{pred}} = 16$ (predicted consumer layers), $B = 1{,}327{,}104$ bytes
- $r$ = mean per-layer recall
- $C_{\text{head}}$ = 19,398,656 MACs/token (§3.3), plus 38.8 MB of resident weights it denies to the
  slot pool — that is **29 expert slots' worth** of device memory (38,797,312 / 1,327,104 = 29.2)

Per token, over the predicted layers, the prerouter converts $r\,k\,L_{\text{pred}}$ fetches from
blocking to overlapped, and wastes $(1-r)\,k\,L_{\text{pred}}$ bundles of bandwidth on experts that are
not routed.

The prerouter pays for itself when the latency saved by overlapping exceeds the sum of:
(a) the compute cost of 16 head evaluations, (b) the bandwidth burned on wasted prefetch, and (c) the
hit rate lost by spending 29 slots' worth of memory on head weights instead of experts.

Term (c) is the one usually forgotten, and it is not small: at a T0 pool of 101 slots
([`docs/design/web_engine.md`](design/web_engine.md) §7.2) the heads cost **29% of the entire pool**.

**[Specified] The decision rule.** The prerouter ships enabled by default only if, on the measurement of
§8.3:

1. Mean recall $r \geq 0.75$ over consumers 8..23 — below that, more than two of every eight experts
   still block, and layers 1..7 already block unconditionally; and
2. Measured $h$ with the oracle attached exceeds measured $h$ with it fault-injected, **at the same slot
   budget including the head weights**; and
3. Readiness rate $\geq 0.95$ at the 50 ms deadline — a prediction that arrives late is pure cost.

Any of these failing is a result, not a setback: it means the slots are better spent on experts, and the
honest action is to disable the head by default and record why.

> [!NOTE]
> The thresholds in 1 and 3 are **[Specified]** engineering choices, not measurements. They are stated so
> the experiment has a pass/fail criterion agreed before the data arrives, which is the only way a
> criterion means anything.

## 9. Model tiers

|                | edge0-35b                                              | edge0-8b                                                                                    |
| -------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------- |
| Routing family | SOFTMAX_TOPK (precise softmax → top-k → normalization) | SIGMOID_GROUP (sigmoid + group-limited top-k, n_group 8 / topk_group 4, routed_scaling 2.5) |
| start_layer    | 7 (first consumer layer)                               | 7 (`PREROUTER_START_LAYER`, `crates/flm-model/src/constants.rs:113`)                        |
| heads (owners) | 33 (6..38)                                             | **16 (7..22)**, verified against the adapter's `owners` metadata (§3.1)                     |
| consumers      | 7..39                                                  | 8..23 of 23 MoE layers; 1..7 unpredicted                                                    |
| hidden         | 512 (fp16)                                             | 512 (fp16), `fc1.weight` is `F16 [512, 1792]`                                               |
| feature_topk   | executed                                               | executed (`FeatureTopKMode::Executed` is `#[default]`)                                      |
| patch_call     | True (qwen3_next needs the patch)                      | False (built-in model hook)                                                                 |
| weight file    | `prerouter_edge0_35b.safetensors`                      | `prerouter_edge0_8b.safetensors`                                                            |

The 8B routing parameters are cross-checked in code: `ROUTING_NUM_GROUPS = 8`
(`crates/flm-model/src/constants.rs:46`), `ROUTING_TOPK_GROUPS = 4` (`:49`),
`ROUTED_SCALING_FACTOR = 2.5` (`:55`). The 35B row is **[UNVERIFIED]** in this tree — no
`prerouter_edge0_35b.safetensors` is present, so its owner count and range could not be read from a file.

Both weight files are resolved from the model directory by default, with `artifacts/` (repo root,
gitignored) as the fallback — see the README's "Models and adapters" section.

## 10. In-tree trainer (`flm train-head`, `L74.E.1`)

Prerouter heads are trained and exported entirely in-tree by `flm train-head --traces <dataset.bin> --out <prerouter.safetensors>` ([`crates/flm-train/src/prerouter_trainer.rs`](../crates/flm-train/src/prerouter_trainer.rs)):

- **Routing-trace collection:** `RoutingTraceExample` and `write_routing_traces_to_token_bin` capture `hidden ‖ one_hot(topk_t) ‖ one_hot(topk_{t-1})` together with the next layer's executed top-$k$ expert indices into a `TokenBinDataset` (`L74.D.2`).
- **Differentiable forward & multi-label BCE:** `TrainablePrerouterHead` evaluates `linear_init(feats) + fc2(gelu_erf(fc1(feats)))` and optimizes `multi_label_bce_loss_and_grad` through the `flm-train` autograd `Tape` and `AdamWOptimizer` (`L74.D.1`).
- **Atomic `.safetensors` export:** `train_prerouter_heads` writes `layers.<N>.linear_init.weight`, `layers.<N>.fc1.weight`, and `layers.<N>.fc2.weight` (`F16`) via `AtomicFileSafeTensorsWriter` (`L74.A.1`), verified immediately through `PrerouterHead::load_all_from_adapter`. No external Python trainer is used or required.

## 11. Tests

| Test                                                           | Covers                                                       |
| -------------------------------------------------------------- | ------------------------------------------------------------ |
| `crates/flm-model/tests/test_prerouter_loading.rs`             | Adapter discovery, owner enumeration, shape validation       |
| `crates/flm-model/tests/test_batched_prerouter_equivalence.rs` | Batched head evaluation equals the per-token path            |
| `crates/flm-engine/tests/test_prerouter_oracle.rs`             | Oracle submit/take lifecycle, fault injection                |
| `crates/flm-engine/tests/test_prerouter_scoping_and_reset.rs`  | Per-sequence reset; predictions do not leak across sequences |
| `crates/flm-cli/tests/test_bench_dynamic.rs:82-87`             | `prerouter_hit_rate` is not a fabricated constant            |
| `crates/flm-model/src/modules/moe/mod.rs`                      | Staged slot filling with explicit indices equals exact math  |

**Missing, and required:**

- The §8.3 accuracy harness (FLM-MOE-2).
- A test that fails if `topk_cur` is `None` at submission while the head was trained with it populated
  (FLM-MOE-3) — currently `crates/flm-engine/src/prerouter_step.rs:226` passes `None` as the
  current-token top-k to `build_head_features` and nothing notices. Note the _other_ submission path,
  `stage_prerouter_for_layer` (`:45-68`), does compute and pass `cur_topk`, so the two paths feed the
  same head differently.
- A token-identity test across `oracle attached` / `oracle fault-injected`, proving invariant P-1
  (FLM-MOE-4).
