# 25. Context Ledger, Sampling Policy & Chat-Template Resolution

> Normative companion to [Application Surface](application_surface.md) §15.2 (the backend seam), §17.6 (context
> management) and §24.3 (unidirectional Rust-owned configuration). Split into its own file so
> `application_surface.md` stays under the `1200`-line limit enforced by
> [`scripts/check_file_lengths.py`](../../scripts/check_file_lengths.py).
>
> Work queue: [`TODO.md`](../../TODO.md) Track `L114`.

**The invariant this section exists to enforce:** _every number the user sees was produced by a counter that
the measured run incremented._ Context occupancy, per-zone token counts, attachment token costs and token
IDs are all **measurements**, not estimates. A host shell (Flutter, CLI, browser, server) may format and
lay out a measurement; it may never compute, estimate, default, clamp or reconcile one.

---

## 25.1 Why this section exists (measured provenance)

This section was written against a reproduced, on-device failure rather than in the abstract. On a physical
Android device (`Google Pixel 11 Pro`, `com.ferrislm.app`) the context HUD reported
`2180 / 8192 tokens (27%)` on a **brand-new, empty conversation**, and later `8324 / 8192 (100%)` in red.
Neither number came from a tokenizer:

- `2180` is the sum of four literal constants declared in Dart (`520 + 1280 + 260 + 120` in
  `app/lib/src/features/composer/models/context_budget.dart`), rendered to the user as if it were measured
  context accounting. Those constants were invented on the Dart side because `ChatApp::inspect_context`
  (`crates/flm-chat/src/commands/slash_btw_side.rs:361`) and `ContextInspectorReport`
  (`crates/flm-agent/src/context/budget.rs:394`) already existed in Rust for `/context` in `flm-cli`, **but were
  never bridged across `flm-ffi` to Flutter**.
- Even inside Rust, `ChatApp::inspect_context` (`slash_btw_side.rs:403`), `turn_prompt.rs:511` and
  `flm-cli/src/cmd/agent/mod.rs` passed `CharTokenEstimator` (`text.len().div_ceil(4)` plus magic `+4`/`+8`
  envelope constants in `crates/flm-agent/src/context/estimator.rs:47,56,83`) because
  `flm_runtime::InferenceBackend` (`crates/flm-runtime/src/backend/mod.rs:48`) had `fn count_tokens`, **while
  `flm_agent::InferenceBackend` (`crates/flm-agent/src/backend.rs:245`) did not**.
- `8192` (`DEFAULT_CONTEXT_BUDGET_TOKENS` in `crates/flm-chat/src/turn/stats.rs:13`) is one of **five** disagreeing
  hardcoded context-window constants across the Rust crates (`8192` in `flm-chat`, `4096` in
  `flm-agent/src/names.rs:266`, `4_096` in `flm-runtime/src/tenant.rs:46`, `32_768` in
  `flm-cli/src/cmd/agent/mod.rs:48`, and `4096` in `flm-ffi/src/api/stats.rs:254`). Its only mutator
  (`StatsTracker::set_context_budget`) had **one caller in the entire repository, and that caller is a test**.
- `8324 / 8192` is therefore not an overflow. It is **two unrelated numbers printed as a fraction**: a
  fabricated numerator over a dead denominator, while the real capacity
  (`ModelConfig.max_position_embeddings`) sat unused in `BackendCaps.max_context_length`.

Four structural rules follow, and the rest of this section specifies them:

1. A capacity that is not known must be **unrepresentable as a number** (§25.2).
2. There is **one** context-accounting report type across the workspace — the existing
   `ContextInspectorReport` (`flm-agent`), upgraded to carry `ContextCapacity` and bridged to every surface —
   never a parallel struct in `flm-common` or Dart (§25.3, Golden Rule 23).
3. Token counts are produced **once** by the active checkpoint's tokenizer over the chat-template-rendered spans
   (epoch-cached at `t = 0`, and read directly from `PromptPlan` KV-span offsets at `t >= 1` so there is zero
   double-tokenization and zero BPE boundary drift relative to the physical KV cache) (§25.3).
4. There is **one** sampling configuration struct (`flm_common::sampling::SamplerConfig`) and **one** override
   struct (`SamplingOverrides`), resolved in one place (`SamplingPolicy::resolve`) (§25.4).

---

## 25.2 `ContextCapacity` — a tri-state, never a number plus a sentinel

Capacity is a sum type in `flm-common`, not a `u32` with a magic "not loaded yet" value (`0`, `1`, `4096`, `8192`,
`32768`, or `u32::MAX`):

```rust
pub enum ContextCapacity {
    /// Derived from the loaded checkpoint's `ModelConfig.max_position_embeddings`
    /// (and optionally narrowed by hardware KV-cache VRAM budget via `with_hardware_kv_cap`).
    Known {
        model_max_tokens: TokenCount,
        effective_max_tokens: TokenCount,
        reserved_completion_tokens: TokenCount,
        safety_margin_tokens: TokenCount,
    },
    /// No model is attached, or the checkpoint did not declare a usable window.
    Unavailable { reason: ContextCapacityUnavailable },
}
```

This promotes the sealed Dart tri-state already used by `contextBudgetProvider`
(`ContextBudgetKnown | ContextBudgetUnavailable | ContextBudgetLoading`) **down** into `flm-common` so all six
surfaces inherit it instead of each re-deriving it ([`AGENTS.md`](../../AGENTS.md) §0 Golden Rules 7 and 22).

Binding consequences:

- **Zero default-window constants.** `DEFAULT_CONTEXT_BUDGET_TOKENS` (`8192`), `DEFAULT_MAX_CONTEXT_TOKENS`
  (`4096` in `flm-agent`, `4_096` in `flm-runtime`, `32_768` in `flm-cli`), and the `.get().max(1)` sentinel
  in `turn_prompt.rs:500` / `slash_btw_side.rs:391` are all deleted. When no model is loaded, capacity is
  `ContextCapacity::Unavailable`, and `Unavailable` has no numeric rendering (§25.7).
- **No sentinel comparison.** A consumer must never decide which source to trust by comparing a value against
  an initial/default instance (`stats.contextBudget == NerdStatsData.initial().contextBudget`). Pattern-match
  `ContextCapacity`.
- **Conversion is fallible.** Narrowing the checkpoint's `usize` window to `TokenCount` must propagate a typed
  error (`ContextCapacityUnavailable::WindowOverflowsU32`), never saturate via
  `u32::try_from(v).map_or(u32::MAX, |v| v)` (`crates/flm-runtime/src/backend/mod.rs:30`).

---

## 25.3 Unified `ContextInspectorReport` SSOT — Exact `PromptPlan` KV-Spans & Epoch-Cached `Zone 0`

Per Golden Rule 23 (_"one implementation per idea — before writing a function, a shader block or a type, find
the existing one"_), ferrisLM does **not** introduce a second `ContextLedger` struct alongside
`flm_agent::ContextInspectorReport` (`crates/flm-agent/src/context/budget.rs:394`). Instead,
`ContextInspectorReport` (together with `ContextBudgetBreakdown`) is the **single cross-surface context ledger**
for `flm-agent`, `flm-chat`, `flm-cli`, `flm-ffi` (Flutter), `flm-web`, and `flm-serve`.

### Why naive `sum(tokenizer.encode(zone_text))` is suboptimal — and how we make it exact and $O(1)$

Tokenizing raw `Message` or `ToolSpec` strings in isolation (`counter.count_tokens(&tool.name) + 8`) has two
defects:

1. **BPE & chat-template boundary drift:** The KV cache does not store raw message text; it stores the output
   of `ChatTemplate::render_into_with_tokenizer` (`crates/flm-tokenizer/src/chat_template.rs`), which wraps
   zones in role headers (`<|im_start|>system\n`, `<|im_end|>\n`), XML/JSON tool envelopes, and `<think>` blocks.
   Summing isolated raw-string token counts drifts from the true KV-cache length (`PromptPlan.token_ids.len()`),
   and adding hardcoded `+4`/`+8` envelope guesses (`crates/flm-agent/src/context/estimator.rs:47,56,83`) is a
   Golden Rule 2 violation.
2. **Redundant $O(N)$ re-tokenization:** `crates/flm-runtime/src/worker/prepare/mod.rs` (`L287`, `L349`, `L762–L806`)
   **already** renders the prompt through `ChatTemplate`, tokenizes it into `PromptPlan`, and locates the exact
   turn-close marker boundary separating `Zone 0` (static prefix pinned in `RadixKvCache`) from `Zone 1`/`Zone 2`
   (dynamic suffix). Tokenizing the same strings a second time in `flm-chat` wastes CPU on every turn.

We therefore enforce a **two-tier exact measurement pipeline**:

1. **Tokenizer seam on `flm_agent::InferenceBackend`:**
   - Add `fn count_tokens(&self, text: &str) -> Option<TokenCount>` to `flm_agent::InferenceBackend`
     (`crates/flm-agent/src/backend.rs:245`), forwarding directly to `flm_runtime::InferenceBackend::count_tokens`
     (`crates/flm-runtime/src/backend/mod.rs:48`).
   - Delete `CharTokenEstimator` (`text.len().div_ceil(4)`) and the `+4`/`+8` magic constants in
     `crates/flm-agent/src/context/estimator.rs` from all production call sites (`turn_prompt.rs:511`,
     `slash_btw_side.rs:403`, `flm-cli/src/cmd/agent/mod.rs`, `ContextPlanner::default()`). If a remote
     backend cannot tokenize locally, `count_tokens` returns `None` and the report marks token counts
     `Unavailable` (§25.7) — never `bytes / 4`.
2. **Tier 1 — Idle / `t = 0` Inspection via `Zone0TokenCache` ($O(1)$ after first measurement):**
   - When a conversation is created or inspected before turn submission (`ChatApp::inspect_context`), Rust
     renders `Zone 0a` (system persona), `Zone 0b` (tool declarations), `Zone 0c` (skill catalog), and `Zone 1a`
     (workspace/memories) using the active checkpoint's `ChatTemplate` and measures each span once with
     `backend.count_tokens`.
   - The measured `Zone 0` breakdown (`system_instructions_tokens`, `tools_tokens`, `skills_tokens`,
     `per_tool_usage`, `per_skill_usage`) is memoized in a `Zone0TokenCache` keyed by
     `(model_id, preset_digest, tool_registry_epoch, skill_catalog_epoch)`. Subsequent HUD refreshes read the
     cached measurement in $O(1)$ with zero allocations (Golden Rule 16).
   - At `t = 0` with zero user/assistant messages, `dialogue_tokens == 0`, and `baseline_tokens` is the exact
     tokenized length of the active `Zone 0 + Zone 1a` prefix — never `520 + 1280 + 260 + 120 = 2180`.
3. **Tier 2 — Active Turn (`t >= 1`) Exact `PromptPlan` KV-Span Attribution (zero double-tokenization):**
   - During turn preparation (`crates/flm-runtime/src/worker/prepare/mod.rs`), `ChatTemplate` + `PromptPlan`
     emit a `PromptSpanLedger` recording the **exact token-index boundaries** produced during prompt encoding:
     - `zone0_prefix_tokens` (exact token count up to the `RadixKvCache` Zone 0 split point at `prepare.rs:762`),
     - `zone1_summary_tokens` (rolling `<conversation_summary>` span),
     - `zone2_dialogue_tokens` (broken down into `user_prompts`, `assistant_responses`, `reasoning`,
       `tool_calls`, `tool_results`),
     - `attachment_tokens` (exact multimodal placeholder-token span per image/audio/video attachment from
       `PromptPlan`, replacing `wireAttachmentImageTokens = 256` / `Audio = 128` / `Video = 512`),
     - `total_used_tokens = PromptPlan.token_ids.len() + generated_tokens`.
   - Because `total_used_tokens` is read from `PromptPlan.token_ids.len() + generated_tokens`, the HUD numerator
     is **guaranteed to equal the exact sequence length (`seq_len`) resident in the GPU KV cache** (`PagedArena`
     / `MlaKvCache`), with zero `min(used, budget)` clamping (`crates/flm-chat/src/turn/stats.rs:363,378`).

### Unidirectional ownership (mirrors §24.3)

```
ChatTemplate + Tokenizer / PromptPlan.token_ids.len()   ← the ONLY producer of token counts
      ↓
ContextInspectorReport { capacity: ContextCapacity, … } ← assembled in Rust (ChatApp::inspect_context + prepare.rs)
      ↓
StatsFrame.context  +  inspect_conversation_context FFI ← one report carried on both paths, never two numbers
      ↓
Flutter (ContextBudget) · CLI (/context) · Web · Serve  ← pure formatting & layout, ZERO arithmetic
```

---

## 25.4 Consolidated `SamplerConfig` & `SamplingPolicy::resolve`

Currently four separate structs carry sampling parameters across the workspace:

1. `flm_common::sampling::SamplerConfig` (`crates/flm-common/src/sampling.rs:45`),
2. `flm_engine::sampling::SamplingParams` (`crates/flm-engine/src/sampling/mod.rs:811` — duplicating `temperature`,
   `top_k`, `top_p`, `repetition_penalty`, `seed`, and adding a `pub greedy: bool` boolean trap),
3. `flm_runtime::GenerateRequest` (`crates/flm-runtime/src/types.rs:603`), and
4. `flm_agent::GenerateRequest` (`crates/flm-agent/src/backend.rs:97` — missing `top_k`, `min_p`,
   `repetition_penalty`, `frequency_penalty`, `presence_penalty`).

Per Golden Rules 7 and 23, we consolidate onto **one** configuration struct and **one** override struct in
`flm-common::sampling`:

```rust
/// Per-request or per-preset optional sampling overrides (`None` = inherit lower precedence layer).
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<u64>,
}
```

Binding rules:

- **Embed, never re-list.** Both `flm_agent::GenerateRequest` and `flm_runtime::GenerateRequest` embed
  `pub sampling: SamplingOverrides` instead of listing a subset of loose fields. `flm_engine::sampling::SamplingParams`
  embeds `pub config: SamplerConfig` and deletes its duplicate fields, duplicate `with_*` builders, and the
  `greedy: bool` boolean flag (`SamplerConfig.strategy: SamplingStrategy` is the single enum).
- **One resolver (`SamplingPolicy::resolve` in `flm-common::sampling`):**

  | Precedence | Source                                                    | Notes                                                           |
  | :--------- | :-------------------------------------------------------- | :-------------------------------------------------------------- |
  | 1 (wins)   | Per-request override (`GenerateRequest.sampling`)         | Set by the user for this turn only                              |
  | 2          | Persona / preset (`Preset` / `agent.toml`, via §24.3)     | Persisted user intent                                           |
  | 3          | Checkpoint defaults (`generation_config.json`)            | Shipped with the weights; the authority when the user is silent |
  | 4          | Architecture-family baseline (`ModelSpec` in `flm-model`) | Explicit table when a checkpoint omits `generation_config.json` |

- **An absent configuration is never silently greedy.** Collapsing a missing `GenerationConfig` to
  `temperature = 0.0` via `config.map_or(0.0, …)` (`crates/flm-serve/src/embedded/adapter.rs`) is both
  a banned silent-default combinator (Golden Rule 3) and the canonical recipe for verbatim prompt looping when
  combined with `repetition_penalty: None`. Absence leaves `SamplingOverrides` fields as `None` so
  `SamplingPolicy::resolve` inherits the checkpoint's `generation_config.json`.
- **No test-only builder state.** `LocalBackend::default_repetition_penalty`, `with_repetition_penalty`, and
  `with_top_k` (`crates/flm-runtime/src/backend/mod.rs:117,148,168`) are replaced by `SamplingPolicy::resolve`
  seeded from the loaded checkpoint's `generation_config.json`.

---

## 25.5 `ChatTemplateStyle::resolve` — deterministic, checkpoint-derived, fallible

A wrong chat template produces the _same_ user-visible symptom as bad sampling (the model never sees a valid
assistant-turn boundary and continues the document), so template selection must be provably correct:

1. **The on-disk template wins.** If the checkpoint ships `chat_template.jinja` (or `tokenizer_config.json`'s
   `chat_template` string), that artefact is authoritative.
2. **Otherwise an explicit table.** A `model_type → ChatTemplateStyle` mapping keyed by named architecture
   constants. Substring matching (`lower.contains("qwen")`, `crates/flm-tokenizer/src/chat_template.rs:524–546`)
   is banned by Golden Rule 2.
3. **Otherwise a typed error.** `Result<ChatTemplateStyle, UnknownChatTemplate>`, carrying the offending
   `model_type`. Falling through to `Self::new()` (`ChatTemplateStyle::Bailing` at `chat_template.rs:518,544`)
   is banned by Golden Rule 13.
4. **One resolver.** `for_model_type` and `for_model_dir` are unified into `ChatTemplateStyle::resolve` so two
   call sites can never resolve different styles for the same checkpoint (Golden Rule 23).
5. **Verified against the tokenizer at load.** The resolved style's turn-close marker must exist in the
   tokenizer's special-token vocabulary before the first decode step.
6. **Executed, not imitated.** Rule 1 needs a template engine; until one is present, only checkpoints
   whose template matches a hand-written style can honour it.
   [`llama_cpp_parity_ecosystem.md`](llama_cpp_parity_ecosystem.md) §2–§3 specifies `minijinja` rendering
   with capability probing, tool parsers generated from the template, GBNF grammars and lazy grammar
   triggers (`Track L143`).

---

## 25.6 Cross-surface projection contract

One producer, six consumers, zero re-derivation ([`AGENTS.md`](../../AGENTS.md) §0 Golden Rule 22):

| Surface          | Consumes                                                          | Permitted to compute             |
| :--------------- | :---------------------------------------------------------------- | :------------------------------- |
| `flm-cli` TUI    | `ContextInspectorReport` (`build_visualization`), `SamplerConfig` | Layout, colour, ASCII bars       |
| `flm-ffi` → app  | Mirrored `ContextInspectorReport` + `StatsFrame`                  | Layout, colour, animation        |
| `flm-web` (wasm) | Same types, same crate, `wasm32` build                            | Layout, colour                   |
| `flm-serve`      | `PromptSpanLedger` → `usage` fields on the wire                   | Serialisation only               |
| `flm-agent`      | `ContextInspectorReport` for `ContextPlanner` compaction          | Planning (reads, never recounts) |
| `flm-chat`       | `PromptSpanLedger` → `StatsFrame` + `ChatApp::inspect_context`    | Aggregation over measured values |

---

## 25.7 Honest-unmeasured rendering

When a quantity is not measured, every surface renders the absence, never a stand-in:

- `ContextCapacity::Unavailable` renders as an explicit state (`context: model not attached`) and **never**
  renders a percentage, progress bar fill, or denominator.
- Token IDs surfaced across `flm-ffi` (`crates/flm-ffi/src/api/embedded_server/mod.rs`, `crates/flm-serve/src/embedded/adapter.rs`) are the vocabulary
  IDs selected by the sampler (`flm_agent::TokenEvent` carries `token_id: Option<u32>`), never
  `text.bytes().next().map_or(next_token_id, u32::from)`.
- Omitted `max_tokens` resolves against `ContextCapacity::available_tokens()` via `SamplingPolicy::resolve`,
  never `DEFAULT_ADAPTER_MAX_TOKENS = 128` (`embedded_server.rs:74,577,635`).
- Embedded-server connection snippets use a sum type (`ConnectionSnippet::Ready` vs
  `ConnectionSnippet::NeedsApiKey`), never `map_or("flm_sk_token", …)` (`embedded_server.rs:1026`).

---

## 25.8 Testing contract

| Rule                         | Test shape                                                                                        | Red-before-green mutation                                   |
| :--------------------------- | :------------------------------------------------------------------------------------------------ | :---------------------------------------------------------- |
| §25.2 capacity tri-state     | Fixture checkpoints with `4096` and `32768` windows yield those exact capacities in `StatsFrame`  | Hardcode `8192` → the `32768` fixture fails                 |
| §25.3 `PromptPlan` parity    | `ContextInspectorReport.total_used_tokens == PromptPlan.token_ids.len()` on a multi-turn fixture  | Substitute `CharTokenEstimator` → equality fails            |
| §25.3 empty conversation     | Fresh conversation on-device reports `dialogue_tokens == 0` and `baseline_tokens` = tokenized sys | Re-add the `+2180` Dart baseline → assertion fails          |
| §25.3 multimodal spans       | Two fixture images of different resolutions yield different measured `attachment_tokens`          | Return `256` constant → "resolutions differ" fails          |
| §25.4 sampling precedence    | Absent user config resolves to `generation_config.json`, not `0.0`                                | Restore `map_or(0.0, …)` → assertion fails                  |
| §25.4 degeneracy             | 40-token decode over a persona-string prompt repeats no 3-gram more than twice                    | Force `repetition_penalty: None` → the loop returns         |
| §25.5 template resolution    | Unknown `model_type` with no `chat_template.jinja` returns `Err(UnknownChatTemplate)`             | Restore `else { Self::new() }` → returns `Ok(Bailing)`      |
| §25.7 real streamed token ID | Every streamed `token_id` decodes via `tokenizer.decode(&[id])` to the emitted chunk text         | Restore `text.bytes().next()` → ASCII byte fails round-trip |

---

## 25.9 Production Conformance Receipt (`L114.E.3`)

Audited against the workspace tree (`L114.E.3`); every type specified in §25 has active production constructors and production readers outside of tests:

| §25 Type              | Production Constructor(s) (`file:line`)                                                                                                                                         | Production Reader(s) (`file:line`)                                                                                                                                        |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `ContextCapacity`     | `crates/flm-agent/src/backend.rs:103`, `crates/flm-chat/src/turn/stats.rs:248`, `crates/flm-common/src/context_ledger.rs:212`                                                   | `crates/flm-serve/src/embedded/diagnostics.rs:147`, `crates/flm-common/src/context_ledger.rs:155`                                                                         |
| `ContextLedger`       | `crates/flm-serve/src/embedded/diagnostics.rs:133`, `crates/flm-common/src/context_ledger.rs:344`                                                                               | `crates/flm-serve/src/embedded/diagnostics.rs:144`, `crates/flm-common/src/context_ledger.rs:377`                                                                         |
| `ContextZone`         | `crates/flm-serve/src/embedded/diagnostics.rs:126` (`SystemPrompt`..`Conversation`), `crates/flm-common/src/context_ledger.rs:361` (`Attachments`)                              | `crates/flm-common/src/context_ledger.rs:379`, `crates/flm-common/src/context_ledger.rs:393`                                                                              |
| `SamplingPolicy`      | `crates/flm-common/src/sampling.rs:386` (`SamplingPolicy`), `crates/flm-common/src/sampling.rs:392` (`resolve`), `crates/flm-common/src/sampling.rs:444` (`resolve_max_tokens`) | `crates/flm-serve/src/embedded/adapter.rs:422` (`SamplingPolicy::resolve`), `crates/flm-serve/src/embedded/adapter.rs:423` (`resolve_max_tokens`)                         |
| `UnknownChatTemplate` | `crates/flm-serve/src/embedded/diagnostics.rs:40` (`UnknownChatTemplate::new`), `crates/flm-serve/src/embedded/diagnostics.rs:83`                                               | `crates/flm-serve/src/embedded/adapter.rs:81` (`validate_known_chat_template_model_type` + `unknown_tpl.model_type()`), `crates/flm-serve/src/embedded/diagnostics.rs:55` |
