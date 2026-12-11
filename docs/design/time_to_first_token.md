# Time to First Token: Prefill Latency, Prefix Reuse and Warm Start

Design for cutting the wait between "send" and the first streamed token in the app, CLI and server.

> Tracked by TODO Track **L153**. Companions: [`prefix_cache.md`](prefix_cache.md) (disk prefix cache,
> CoW sharing), [`memory_budget_and_hot_path.md`](memory_budget_and_hot_path.md) (budgets, residency),
> [`gpu_and_streaming.md`](gpu_and_streaming.md) (slot pool, streaming tiers),
> [`llama_cpp_parity.md`](llama_cpp_parity.md) (Track L142 dispatch overhead and zero post-warm-up compiles).
> All code references are verified at commit `d2e54ead`. Line numbers drift; symbol names are the anchor.

---

## 1. Problem

After a message is sent, the app shows "Prefilling context & KV cache..."
(`app/lib/src/features/chat/presentation/inference_waiting_indicator.dart:20`) for a long time, even on a
large unified-memory laptop where the whole model fits in RAM. The wait grows with the conversation and
with every tool step.

The label covers four different things. The indicator maps `mountingWeights`, `tokenizingPrompt`,
`prefillingKvCache` and `compactingContext` to the same title (`inference_waiting_indicator.dart:188-205`),
so users (and we) cannot tell which one is slow.

### 1.1 Goals

1. Turn 2 and later re-process only the new suffix of the conversation, not the whole history.
2. A tool step re-processes only the tool call and the tool result.
3. No shader or pipeline compilation after warm-up, and a warm pipeline cache on every launch after the first.
4. Prefill cost per chunk is set by math, not by host round-trips: at most one host sync per chunk.
5. Every phase before the first token is visible in the UI and measured in telemetry.

### 1.2 Non-goals

- Decode throughput. It matters, but it is owned by Track L142 and the decode hot-path docs.
- Changing model quality trade-offs silently. Any prompt-format change that can affect output (§4.1) ships
  behind a quality evaluation (§10.3), never as a drive-by.
- The cross-process disk prefix cache. It is owned by [`prefix_cache.md`](prefix_cache.md); this design only
  makes sure the in-memory path actually hits.

---

## 2. Model of the wait

Time to first token (TTFT) for one request decomposes into:

$$
T_{\text{TTFT}} = T_{\text{mount}} + T_{\text{prepare}} + T_{\text{lookup}} + T_{\text{restore}}
+ T_{\text{compile}} + \sum_{c=1}^{\lceil N_{\text{new}}/m \rceil} T_{\text{chunk}}(m) + T_{\text{sample}}
$$

| Term                  | What it is                                  | Paid when                                         |
| --------------------- | ------------------------------------------- | ------------------------------------------------- |
| $T_{\text{mount}}$    | load weights, upload experts, build kernels | first send after launch or model switch           |
| $T_{\text{prepare}}$  | render chat template, tokenize              | every request                                     |
| $T_{\text{lookup}}$   | find the longest reusable prefix            | every request                                     |
| $T_{\text{restore}}$  | fork or restore the reused state            | on a hit                                          |
| $T_{\text{compile}}$  | shader and pipeline creation                | first use, and today on every prefill call (§3.4) |
| $T_{\text{chunk}}(m)$ | one prefill chunk of $m$ tokens             | $\lceil N_{\text{new}}/m \rceil$ times            |
| $T_{\text{sample}}$   | final logits, readback, first sample        | every request                                     |

with $N_{\text{new}} = N_{\text{prompt}} - N_{\text{reused}}$.

The two big levers are $N_{\text{reused}}$ (make the prefix hit) and $T_{\text{chunk}}$ (make a chunk cheap).
For a chunk, the cost that matters on a fast GPU is the number of host round-trips $S$ (submit, fence wait,
readback) and the number of dispatches $D$, not the FLOPs:

$$
T_{\text{chunk}}(m) \approx S(m)\,t_{\text{sync}} + D(m)\,t_{\text{dispatch}} + \frac{\text{FLOPs}(m)}{\text{peak}}
$$

Today both $S$ and $D$ grow linearly with $m$ (§3.2, §3.3). The target is $S = O(1)$ and $D$ independent of $m$.

---

## 3. Current state (verified at `d2e54ead`)

### 3.1 Prefix reuse misses on most turns

Reuse requires the whole stored history (prompt plus generated tokens, which are pushed into
`token_history`) to be an exact prefix of the new prompt: `classify_prefix_match`
(`crates/flm-runtime/src/prefix_cache/mod.rs:748-777`) returns `Divergent` otherwise.

On `Divergent`:

- the checkpoint restore only runs when `ctx_checkpoints > 0` (`crates/flm-runtime/src/worker/prepare/mod.rs:625`),
  and the default is `0` (`crates/flm-runtime/src/config.rs:54`);
- the pinned session is evicted (`prepare.rs:637-643`);
- GPU sessions get `max_anchors = 0` (`prepare.rs:1019-1024`), so there are no message-boundary anchors to
  fall back to;
- the whole conversation is prefilled again from token 0.

The chat layer causes the divergence itself:

| Source                                                                                                   | Where                                                               | Position in prompt                  | Frequency                                                                                                                                                                |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `detailed thinking on/off` written into the system block                                                 | `crates/flm-tokenizer/src/chat_template_dialects/mod.rs:53,68,75`   | first ~20 tokens                    | whenever `ThinkingMode::Auto` flips (`should_auto_think_locally`, `crates/flm-chat/src/turn/turn_prompt/mod.rs:656`, `crates/flm-chat/src/turn/turn_prompt/tail.rs:118`) |
| previous reasoning stripped and re-rendered as `<think></think>`                                         | `turn_prompt.rs:494-506`                                            | start of the last assistant message | every turn after a thinking turn                                                                                                                                         |
| assistant tool calls re-rendered as JSON `<tool_call>` while the model emits XML `arg_key`               | `crates/flm-runtime/src/worker/prepare/mod.rs:31-37`                | start of the last assistant message | every tool step                                                                                                                                                          |
| keyword-selected tool subset (max 2 tools) changes the system prompt and adds/removes the tool directory | `select_relevant_local_tools`, `turn_prompt.rs:127-216`             | system block                        | whenever the last user message matches different keywords                                                                                                                |
| tool subset hashed into `ConfigFingerprint`                                                              | `stage_request_tools_and_compute_fingerprint`, `prepare.rs:185-227` | n/a (whole-session key)             | same as above; a fingerprint miss skips token matching entirely                                                                                                          |

The miss itself is expensive before prefill starts: `find_prefix_match`
(`crates/flm-runtime/src/session/matching/mod.rs:65-88`) with the radix fallback
(`crates/flm-runtime/src/prefix_cache/radix/mod.rs:475-520`) tries every prefix length $N, N-1, \dots, 1$ and walks
the whole slice for each, which is $O(N^2)$ hash lookups.

Committing a turn deep-copies session state (`crates/flm-runtime/src/session/registry/lifecycle.rs`,
`crates/flm-engine/src/state/fork.rs:27-29`), including a GPU readback of KV and recurrent state. That delays the next tool step.

### 3.2 GPU "batched" prefill records attention per token

`run_gpu_batched_impl` batches only the MLP gate/up path. Attention runs in a per-token loop:
`for t in 0..m_len` → `record_layer_attention_and_post_norm`
(`crates/flm-engine/src/prefill/gpu_batched/mod.rs:567-600`), with a copy and two barriers per token, and the matmul
plan is resolved at M=1 (`crates/flm-model/src/model/record/attention.rs:29-34`).

The batched kernels already exist and are not called on this path: `ID_MLA_PREFILL`
(`crates/flm-ops/src/kernels/mla/mod.rs`), `ID_GQA_PREFILL`, `ID_KDA_CHUNKWISE_WY`
(`crates/flm-ops/src/kernels/kda.rs:406`) and `ID_SHORT_CONV1D_PREFILL`.

The MLP runs in `SMALL_M_MAX_BATCH = 8` token tiles (`crates/flm-engine/src/prefill/chunked/mod.rs:20`); down and
combine run per token.

Per chunk of $m$ tokens and $L$ layers this is on the order of $2Lm$ barriers.

### 3.3 Fully resident MoE takes the slowest path

When every expert fits, the planner picks `ResidencyPolicy::Resident` and the static path uploads all
experts at mount (`crates/flm-engine/src/stream_init.rs:939-961`). But the fast-path predicate
`is_layer_fully_resident` requires `is_streaming_moe` (`gpu_batched.rs:537-548`), so on exactly the machines
with the most memory it is `false`, and:

- `needs_host_router_readback` is true: one `submit_async` / `wait` / `reset` per MoE layer per chunk
  (`gpu_batched.rs:626-631`);
- `execute_non_streaming_moe_tiles` (`crates/flm-engine/src/prefill/gpu_batched_mlp.rs:247-405`) does a
  per-token mapped `read_into` and one `submit_wait_reset` per 8-token tile (`:403`).

The fence-free `execute_fully_resident_moe_tokens` (`gpu_batched_mlp.rs:455-784`) is only reachable on the
Class S streaming path with all experts resident.

For $L_{\text{moe}}$ MoE layers that is $S \approx L_{\text{moe}}\,(1 + \lceil m/8 \rceil)$ host syncs per chunk.

Chunks are small, which multiplies the fixed cost: the runtime slices prefill at
`min(prefill_chunk_size, MAX_CANCELLATION_CHUNK_TOKENS = 256)`, or `MAX_STREAMING_PREFILL_CHUNK_TOKENS = 64` on a
streaming pool (`crates/flm-runtime/src/worker/slice/prefill_exec.rs:141,193`). Intermediate chunks already skip
`lm_head` and the host sync through `prefill_intermediate_chunk` (`crates/flm-runtime/src/worker/slice/mod.rs:397-412`,
`crates/flm-engine/src/prefill/mod.rs:325-345`); only the final chunk computes logits.

### 3.4 Shaders compile repeatedly

- `compile_gather_qmm_small_m_slot_pool_kernel` is called on every `run_gpu_batched*` call
  (`crates/flm-engine/src/prefill/gpu_batched_tail.rs:381-386`). Vulkan `compile` has no memoization
  (`crates/gpu-compute/src/vulkan/context/compute_device.rs:81-104`): template expansion, naga to SPIR-V and
  pipeline creation run again for every sub-chunk, i.e. every 256 tokens. On MoltenVK each pipeline also
  goes through SPIR-V → MSL → Metal library compilation.
- The `VkPipelineCache` is never saved in the app. It is written only in `Drop for Inner`
  (`crates/gpu-compute/src/vulkan/context/mod.rs`) or by `sync_pipeline_cache` (`context.rs:799`), which has no
  non-test caller. The FFI keeps the context in a static `OnceLock` (`crates/flm-ffi/src/mount/mod.rs:116-150`) that
  is never dropped, so every launch compiles cold.
- `shader_bundle_blake3()` (`crates/flm-ops/src/lib.rs:37`) is only passed to the cache in tests, so the cache
  key is all zeros and could not detect a stale cache even if it were saved.
- `LAZY_NAMED_PIPELINE_COUNT = 35` pipelines (`crates/flm-ops/src/registry/lazy.rs:55`) plus small-M variants
  compile inside the first prefill.

### 3.5 Mount and first-use are shown as "Prefilling"

- `send` awaits `ensure_target_model_mounted` before `app.send` (`crates/flm-ffi/src/api/chat.rs:109`).
- `LiveInferencePhase::MountingWeights` exists (`crates/flm-chat/src/turn/nerd_stats.rs:18`) but is never
  constructed on the mount path.
- The static mount copies every expert from the mmap into host-visible buffers and converts scales bf16 → f32
  on the CPU, one expert at a time (`crates/flm-model/src/model/graph_weights/quant/mod.rs`). There is no
  host-pointer import.
- The first request then pays `ensure_gpu_capacity` (`crates/flm-engine/src/state/gpu_capacity/mod.rs`): kernels,
  device buffers and `GpuDecodeState`. Nothing warms this up after mount.

### 3.6 Smaller per-request costs

- The prompt is rendered four times and tokenized twice per request (`prepare.rs:427,438,1049`).
- Chat template sources are re-read from disk on every render (`crates/flm-tokenizer/src/chat_template_source.rs:344-534`).
- `GpuPrefillScratch` allocates one buffer per token per role (`gpu_batched.rs:379-391`), about 14k buffers at
  chunk 2048.
- Each fresh or detached session re-uploads the prerouter heads and residual gate cascade in
  `GpuDecodeState` construction.

### 3.7 Verified not to be causes

- The macOS app uses a GPU: MoltenVK first, then wgpu (`NATIVE_BACKEND_ORDER_TABLE` in
  `crates/flm-ffi/src/mount/mod.rs`). `crates/gpu-compute/src/metal/mod.rs` is memory interop, not a backend. There is no
  host CPU execution on Apple except the Gemma4/PLE layers.
- The first prompt is small: about 40 tokens without tools, about 650 with a tool keyword hit.
  SOUL/MEMORY/skills/date blocks are not injected on the local path.
- No compaction or triage model pass runs before the turn by default.
- Reusing the own pinned session no longer clones state.
- There is no cold expert cache under `Resident`: all experts are uploaded at mount.

---

## 4. Workstream A — Append-only prompts

**Invariant A (append-only transcript).** For a conversation without user edits, the token sequence of turn
$k+1$'s prompt extends the session's `token_history` after turn $k$, except for the tail after the last
pre-generation anchor (§5.1). Anything that rewrites earlier tokens is a bug unless it is an explicit,
user-visible context operation (compaction, edit, branch).

### 4.1 Thinking control must not live at the top of the prompt

Today the per-message auto decision rewrites the system block. Options:

| Option                                                                                                   | Prefix stable | Quality risk | Notes                                             |
| -------------------------------------------------------------------------------------------------------- | ------------- | ------------ | ------------------------------------------------- |
| (a) Sticky per conversation: decide once on turn 1, store it in conversation metadata                    | yes           | low          | loses per-message adaptivity                      |
| (b) Fixed system line, per-turn control in the generation prefix (pre-fill `<think></think>` to disable) | yes           | needs eval   | keeps adaptivity; control sits at the prompt tail |
| (c) Keep as is, rely on anchors                                                                          | no            | none         | anchors cannot help: divergence is at token ~20   |

**Decision:** ship (a) first. It is safe, and a conversation's thinking mode rarely needs to flip. Evaluate (b)
behind the quality gate (§10.3) and switch the default only if it passes. The resolved thinking mode becomes
a typed, persisted field of the conversation (`ThinkingResolution { mode, decided_at_turn }`), not a value
recomputed per message.

### 4.2 Stable tool set per conversation

The keyword selector (`select_relevant_local_tools`) runs on every request. Replace it with a
`ConversationToolSet` resolved once per conversation (from the agent profile and turn 1) and persisted. It
grows only through an explicit, logged event (for example the user enabling a tool, or a slash command).
Growth appends a tool block at a message boundary rather than rewriting the system prompt, so the cost is
one suffix re-prefill, not a full one.

### 4.3 Render tool calls the way the model wrote them

Assistant tool calls must be rendered in the exact wire format the model emitted (the XML `arg_key` format
the model is prompted with), not re-serialized to JSON (`prepare.rs:31-37`). This removes a divergence and is
also a correctness fix: the model should see one format.

Mechanism: store the raw generated text of each assistant message (`AssistantRaw { text, token_count }`)
alongside the parsed tool calls, and render history from the raw text. Parsed calls remain the source of
truth for execution; the raw text is the source of truth for rendering.

### 4.4 Fingerprint only what changes the KV state

`ConfigFingerprint` should hash inputs that change the KV state for identical tokens: adapter identity, KV
precision, RoPE scaling, model weights digest. Tool declarations already reach the KV state as tokens, so
token matching covers them. Split the staged-tools map key from the prefix-compatibility fingerprint so a
tool change does not skip token matching (and cross-conversation system-prefix sharing) altogether.

### 4.5 Render once, tokenize once

Render the prompt once per request into a `RenderedPrompt { text, tokens, message_boundaries }` and pass it
through prefix lookup, boundary computation and the multimodal plan (`prepare.rs:427,438,1049`). Load chat
template sources once per model mount and keep them in the tokenizer, not on disk per render.

### 4.6 Divergence diagnostics

On every `Divergent` classification, record the first differing token index, the index of the message that
contains it, and the message role, and emit `prefix_divergence_total{role}`. At `debug`, log the decoded
±16-token window on both sides. This makes any future regression of Invariant A visible in one log line.

---

## 5. Workstream B — Cheap recovery when the prefix does diverge

Some divergence is legitimate: reasoning is stripped from history on purpose to save context, users edit
messages, compaction rewrites history. Recovery must cost the tokens after the last good boundary, not the
whole conversation.

### 5.1 Pre-generation anchor

The most valuable anchor is the state **at the end of the prompt prefill, just before generation**. On the
next turn the prompt is `prompt_k + rendered(assistant_k) + user_{k+1}`. Restoring the pre-generation anchor
and prefilling `rendered(assistant_k) + user_{k+1}` is correct regardless of how `assistant_k` is rendered
(reasoning stripped, tool call re-rendered), and the delta is usually short.

This single anchor makes stripped reasoning (§3.1 row 2) and tool-call re-rendering (row 3) cheap even
before §4.3 lands.

### 5.2 Device-resident anchors for GPU sessions

Anchors are disabled for GPU sessions today because `AnchorSnapshot::new_hot(session.snapshot_mut(), ..)`
(`crates/flm-runtime/src/checkpoint/prefill.rs:242-267`) copies state to the host. For hybrid models the state splits
cleanly:

| State                     | Growth                  | Anchor representation                            | Restore                  |
| ------------------------- | ----------------------- | ------------------------------------------------ | ------------------------ |
| MLA latent / GQA KV       | append-only             | a position (`kv_len`)                            | truncate to the position |
| KDA recurrent, short-conv | fixed size, overwritten | device-to-device copy into an anchor ring buffer | copy back                |
| sampler / logits          | small                   | host copy of the last logits row                 | copy                     |

Design:

- `DeviceAnchorRing` owned by `GpuDecodeState`, with `capacity` slots of `recurrent_state_bytes` each, allocated
  from the memory budget (`MemoryBudget` gains an `anchor_ring` line item; no hidden allocation).
- Capture is one `vkCmdCopyBuffer` per recurrent buffer, recorded into the last prefill command buffer:
  no extra submit and no host readback.
- Default capacity is 2: the pre-generation anchor of the current and previous turn. Message-boundary anchors
  inside a long prompt are opt-in (`prefix_cache.max_anchors_per_session`), because they cost one slot each.
- Streaming pools (`slot_pool.is_some()`) keep the boundary truncation in `prepare.rs:1036-1044` until the
  ring is accounted in the Class S budget.

### 5.3 Pure-attention models truncate, no anchor needed

For models without recurrent state (GQA or MLA only), any common prefix is directly reusable: truncate KV to
`common_prefix_length` and prefill the rest. `classify_prefix_match` gains a
`Truncatable { common: NonZeroU32 }` outcome, selected when the model spec has no recurrent layers.

### 5.4 Linear-time prefix lookup

Replace the $N \to 1$ retry loop with a single pass:

1. compute rolling prefix hashes of the prompt once (`compute_rolling_prefix_hashes` already exists);
2. walk the radix index from the root following the prompt, remembering the deepest node with a usable
   state (anchor, or truncatable KV);
3. fork once, at that node.

That is $O(N)$ with one fork instead of up to $N$ forks. Anchor positions per session are sorted, so the
pinned-session path uses a binary search over anchor positions below the divergence index.

### 5.5 Commit without deep copies

When a turn ends, the session moves back into the registry by value: device state stays attached, no
readback. A snapshot is taken only when a _different_ session forks from it (copy-on-write, following the
CoW rules in [`prefix_cache.md`](prefix_cache.md)).

---

## 6. Workstream C — Real batched prefill

### 6.1 Batched attention

Record attention once per chunk per layer with the existing prefill kernels, with the plan resolved at
M = chunk length:

| Layer kind | Kernel                      | Notes                                                    |
| ---------- | --------------------------- | -------------------------------------------------------- |
| GQA        | `ID_GQA_PREFILL`            | causal mask inside the chunk, full attention to prior KV |
| MLA        | `ID_MLA_PREFILL` (absorbed) | writes latent KV for all chunk positions                 |
| KDA        | `ID_KDA_CHUNKWISE_WY`       | carries recurrent state across chunks                    |
| short conv | `ID_SHORT_CONV1D_PREFILL`   | carries conv tail across chunks                          |

The per-token loop stays only as the reference path for parity tests, behind a typed
`PrefillAttentionMode::{Batched, PerTokenReference}`. The mode is chosen by capability, never by catching a
failure, and `PerTokenReference` is not reachable from production callers.

### 6.2 Resident MoE without host round-trips

- Fix the predicate: a layer is fully resident when its residency is `Static`, or when it is streaming and
  every routed expert is in the slot pool. Static layers must not require `is_streaming_moe`.
- Route resident layers on the GPU (the `DeviceResidencyLut` path already used by decode) and dispatch
  experts through `execute_fully_resident_moe_tokens`, or a grouped GEMM over the chunk's CSR buckets
  (`CsrExpertBuckets`), with no host readback.
- Target: zero host syncs inside a chunk for resident MoE layers; one submit per chunk.

### 6.3 Wider matmul tiles

For $m > 8$, use the large-M matmul plans (`MatmulPlan::IntegerMmq`, `CoopMat16`, `SimdgroupMatrix8` from
Track L137) instead of 8-token `qmm_small_m` tiles, and batch the down projection and expert combine.

### 6.4 Decouple cancellation from chunk size

The 256-token cap exists for cancellation latency (`MAX_CANCELLATION_CHUNK_TOKENS`). Check cancellation
between command buffers instead (at layer-group granularity, driven by `ActivePrefillCancelGuard`), so a
non-streaming GPU can use the budget-derived `prefill_chunk_size` (`DEFAULT_PREFILL_CHUNK = 2048`,
`crates/flm-common/src/memory_budget/mod.rs:157`). Cancellation latency stays bounded by one layer group of one chunk.
The streaming pool keeps its own bound until the windowed CSR loader is shown to keep up at larger chunks.

### 6.5 One scratch arena per role

Replace per-token scratch buffers with one buffer per role sized `max_chunk_m × dim`, addressed by offset.
This removes thousands of allocations and descriptor updates per scratch build.

### 6.6 Implementation status (`L170.B.2`, 2026-11-02)

GPU prefill records KDA, GQA, MLA, dense-MLP and `MoE` layers once per block of tokens (KDA / GQA / dense
block scratch is sized `min(128, max_chunk_m)` rows); layers outside the table below keep the per-token loop.

| Layer / stage        | Batched path                                                                                                                                                                                                             | Falls back to per-token when                                                                           |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------ |
| KDA (incl. Qwen GDN) | `prefill/gpu_batched_kda.rs` + `KdaAttention::record_batch`: GEMM projections, `short_conv1d_prefill`, `kda_gating` over `(head, token)`, `kda_chunk_rows` (state in registers, rows spread over workgroups), gated norm | `LoRA`, non-64 quant groups, head dim > 128, state not device-resident                                 |
| GQA                  | `prefill/gpu_batched_gqa.rs` + `GqaAttention::record_batch`: GEMM projections (output-gate rows bound in place), block Q/K norms and `RoPE`, one KV write, `gqa_prefill_chunk*` (tiled online softmax, 32 keys per step) | `LoRA`, Q/K/V bias, value norm, `Q8_0`/`Q4_0`/`IQ4_NL` caches, a ring that would wrap, CPU device      |
| Dense MLP            | `prefill/gpu_batched_mlp/dense_batched.rs`: gate/up/down GEMMs, one activation, residual add and clip guard per block                                                                                                    | `LoRA`, per-token scratch, Gate R small-M runs                                                         |
| GEMM                 | `gemm_4bit_tiled` (32 × 64 output tiles, 4 × 4 register blocks per thread)                                                                                                                                               | CPU reference device (registry `gemm_4bit`)                                                            |
| MLA                  | `prefill/gpu_batched_mla/mod.rs`: input norm, `q_a` / `kv_a` / `q_b` / gate / dense GEMMs, batched latent norms and `RoPE`, one compressed-KV append, one absorbed causal MLA dispatch over every `(head, row)` pair     | CPU kernels, non-`f32` activations, DSA indexer, GEMM-incompatible shapes, `LoRA` above the batch rank |
| `MoE` experts        | resident: `gpu_batched_mlp/resident_moe_tile.rs` (small-M tiles, no blits); streamed: `gpu_batched_mlp/routed_wave_batch.rs` (one slot upload and three coarse phases per wave of up to 64 tokens)                       | single-token chunks                                                                                    |

`ID_KDA_CHUNKWISE_WY` is not used: it is compiled for at most 16 heads and clamps larger head counts.
Decode attention dispatches one workgroup per query head when the head group does not fit the grouped
kernel's register layout (head dim > 128 or more than 8 query heads per KV head); the grouped kernel would
otherwise attend the group's heads one after another in a single workgroup.

Parity: `crates/flm-engine/tests/test_batched_prefill_parity.rs` (batched vs per-token logits and the
following decode step for KDA, Qwen GDN, KDA + `MoE`, Llama-style GQA and a Qwen3.5-style hybrid, with
`f32`, `Bf16` and `Fp8E4m3` KV caches) and `crates/flm-ops/tests/test_l170_batched_prefill_kernels.rs`
(each new kernel against a CPU or exact `f64` reference at model sizes).

Measured on an M1 Pro (MoltenVK) with `Qwen3.5-0.8B-MLX-4bit`:

| Workload                                                          | Before                              | After              |
| ----------------------------------------------------------------- | ----------------------------------- | ------------------ |
| `flm bench tiers --pp 512 --tg 16 --backend wgpu`: prefill / TTFT | 24 tok/s / 20.4 s                   | 600 tok/s / 0.85 s |
| same: decode                                                      | 23 tok/s                            | 39 tok/s           |
| `flm run`, 1064-token prompt, `Bf16` KV: prefill                  | 14.7 s (KDA and dense batched only) | 2.1 s              |

Remaining prefill time is dominated by the 4-bit GEMMs (about 60 %), the KDA scan and GQA attention.

---

## 7. Workstream D — Shader and pipeline warm start

### 7.1 Memoize compiled kernels

Add a compile cache in the Vulkan `ComputeDevice` keyed by a `KernelCacheKey` (template id, expanded-source
hash, specialization constants, workgroup size), returning the existing `Arc<dyn ComputeKernel>`. The slot-pool
gather kernel is compiled once per engine and kept in `GpuPrefillScratch`.

### 7.2 Persist the pipeline cache

- Pass `shader_bundle_blake3()` to the `ContextBuilder` in every production constructor (FFI mount, CLI,
  server), so a new shader bundle invalidates the cache.
- Call `sync_pipeline_cache()` after warm-up (§7.3), after the first successful prefill, and when the app goes
  to the background (new FFI call `flush_gpu_caches()` from a Flutter `AppLifecycleListener`). Writes are
  atomic (temp file + rename), and a failed write is logged at `warn`, never ignored.

### 7.3 Warm-up after mount

Owned by Track L142 (`L142.A.2`, zero pipeline compiles after warm-up). L153 extends its scope to the
prefill path: after mount, a background warm-up creates every pipeline the model's prefill and decode plans
need and calls `ensure_gpu_capacity` for the default context. It reports progress as its own phase (§8.1).
A request that arrives during warm-up waits on it rather than racing it.

---

## 8. Workstream E — Mount, first use and honest phases

### 8.1 Show the phase that is actually running

Emit `LiveInferencePhase::MountingWeights { model_id, stage, done_units, total_units }` from the mount path
(upload units = experts or tensors), a `WarmingUp` phase for §7.3, `TokenizingPrompt`, `RestoringPrefix`
(with reused tokens) and `PrefillingKvCache { done, total }`. The Dart indicator gets one title per phase
via an exhaustive `switch` over a sealed phase type, not a fall-through.

### 8.2 Mount early

Start mounting when the model is selected or the app starts with a remembered model, not on the first send.
Send only waits if the mount is still running, and then shows `MountingWeights` progress.

### 8.3 Faster static upload

- Upload experts in parallel across the existing I/O pool instead of one at a time.
- Convert bf16 scales on the GPU (or keep them bf16 and widen in the shader) instead of on the CPU.
- Later (§11): import the mmap'd weight pages directly as GPU memory on unified-memory devices
  (`VK_EXT_external_memory_host`, where the driver supports it), removing the copy. It must degrade loudly to
  the copy path with a logged reason when the extension is missing, never silently.

### 8.4 Host-streamed trunk memory accounting (`L170.B.2`)

When the non-expert trunk cannot fit the live budget on iOS, the loader streams it from storage on the CPU
and makes projections resident while memory allows (`crates/flm-model/src/loader/host_resident.rs`). The mount
fit plan probes live memory right after the load, so every resident byte must be planned:

- Resident projections are repacked straight from storage into the CPU tile layout
  (`flm_quant::repack_q4_tile_4x8_rows`), and tile buffers are allocated once in their final `Arc` storage.
  Building a `Vec` and converting it with `Arc::from` copies it, and Darwin's allocator keeps freed large blocks
  in the process footprint, which had tripled the cost of each pinned projection.
- Projections whose head-replicated or de-interleaved layout cannot stream (Qwen linear-attention `q` / `k` /
  `v` / forget gate, gated full-attention queries) are always resident; their bytes are estimated up front and
  reserved before optional pins, then released from the reservation as they load.
- Each pin re-probes live memory and keeps the plan's live headroom, the streamed-trunk working set, the
  4096-token session state, the minimum expert working set and 384 MiB of slack (UI, adapters, staging) free.

---

## 9. Workstream F — Observability

### 9.1 `TtftBreakdown`

A typed record emitted once per request (new `TokenEvent::TtftBreakdown`), shown in nerd stats and
`flm bench`, and written to the MPR records used by the benchmark gates:

```rust
pub struct TtftBreakdown {
    pub mount: Duration,
    pub warm_up_wait: Duration,
    pub prepare: Duration,
    pub prefix_lookup: Duration,
    pub restore: Duration,
    pub prefill: Duration,
    pub first_sample: Duration,
    pub prompt_tokens: u32,
    pub reused_tokens: u32,
    pub reuse_outcome: ReuseOutcome,
    pub pipeline_compiles: u32,
    pub host_syncs: u32,
    pub prefill_chunks: u32,
}

pub enum ReuseOutcome {
    Extension,
    AnchorRestore { anchor_position: u32 },
    Truncated { common: u32 },
    CrossSessionFork,
    Miss { divergence_index: u32, divergence_role: Role },
    Cold,
}
```

### 9.2 Counters

- `flm_pipeline_compiles_total` (shared with `L142.A.2`).
- `flm_prefill_host_syncs_total`, counted at every `submit_wait_reset`, fence wait and mapped readback on the
  prefill path.
- `prefix_divergence_total{role}` (§4.6).
- `prefix_reuse_ratio` = reused / prompt tokens, per request.

---

## 10. Performance tests and budgets

### 10.1 Deterministic tests (CI, Lavapipe)

These count events, not time, so they run on the software ICD and are stable:

| Test                 | Asserts                                                                                |
| -------------------- | -------------------------------------------------------------------------------------- |
| multi-turn reuse     | turn $k \ge 2$ of a plain chat reuses $\ge$ all tokens up to the pre-generation anchor |
| tool loop reuse      | each tool step prefills only tool call + tool result tokens                            |
| thinking flip        | an auto thinking change does not produce a `Miss`                                      |
| compile count        | zero compiles on the second prefill and on every request after warm-up                 |
| host syncs per chunk | resident MoE: host syncs per chunk ≤ 1, independent of chunk length                    |
| dispatch count       | dispatches per chunk are independent of chunk length                                   |
| lookup complexity    | lookup work on a 32k-token miss grows linearly (counted hash probes)                   |
| cache persistence    | a second `Context` loads a non-empty pipeline cache with a matching bundle key         |

### 10.2 Wall-clock benchmarks (real hardware, MPR-backed)

`flm bench ttft` (new) drives the real chat path (`ChatApp`, not `flm_engine::prefill` directly) with a fixed
scripted conversation: cold launch, turn 1, turn 5, a 10-step tool loop, a 16k-token paste. It reports the
`TtftBreakdown` per request and writes an MPR record. Numbers go into
[`benchmarks_results.md`](benchmarks_results.md) only from MPR records, following the anti-fabrication gate.

Targets are ratios, so they hold across machines, and are to be confirmed on real hardware:

- turn $k \ge 2$ TTFT within 1.5× of turn 1 TTFT for the same new-suffix length;
- warm-launch first-request TTFT with $T_{\text{compile}} = 0$;
- prefill throughput (tokens/s) at chunk 2048 at least 4× the chunk-256 throughput on resident models.

### 10.3 Quality gate for prompt-format changes

§4.1 option (b) and §4.3 change what the model sees. Before switching a default: run the task eval suite
(Track L146) on the affected models with old and new rendering, and require no regression beyond the
suite's noise band. The result is recorded next to the change.

---

## 11. Later optimizations

Not needed for the goals above; each is a measured follow-up once §10.2 exists:

- Host-pointer import of mmap'd weights on unified memory (§8.3).
- Build-time SPIR-V: emit SPIR-V from `flm-ops/build.rs` for the default specializations, so launch skips
  WGSL expansion and naga.
- Metal binary archives on Apple (via MoltenVK's pipeline cache, or a native backend if one is added).
- Speculative prefill: start prefilling the stable prefix while the user is still typing.
- Persist the pre-generation anchor to the disk prefix cache so an app restart resumes a conversation
  without re-prefill ([`prefix_cache.md`](prefix_cache.md) owns the format).
- Prefill/decode overlap across sessions on the same device.
- Adaptive chunk size from measured per-chunk latency instead of a fixed constant.
- Prefill command-buffer replay for repeated chunk shapes (shares machinery with `L142.A.1`).

---

## 12. Rollout order

```mermaid
flowchart LR
  F["F: TtftBreakdown and counters"] --> A["A: append-only prompts"]
  F --> D["D: compile memo and cache persistence"]
  A --> B["B: device anchors and linear lookup"]
  D --> E["E: phases, early mount, warm-up"]
  B --> C["C: batched attention and resident MoE"]
  E --> C
```

1. **F** first, so every later change is measured.
2. **A** and **D**: small changes with the largest expected effect (reuse hits; no per-chunk compiles).
3. **B**: makes the remaining legitimate divergence cheap.
4. **E**: honest UI and early mount.
5. **C**: the biggest engineering change; it needs parity tests per layer kind.

---

## 13. Risks

- **Anchor memory.** The ring costs `capacity × recurrent_state_bytes` of device memory. It must be a budget
  line item and shrink under pressure like any other tier.
- **Parity.** Batched attention changes the summation order. Tolerances follow
  [`numerics_and_quant.md`](numerics_and_quant.md); tests compare against the per-token reference.
- **Thinking stickiness.** Option (a) can keep thinking on for a conversation that no longer needs it.
  Acceptable until (b) passes the quality gate.
- **Stale pipeline cache.** Mitigated by the bundle hash key. A corrupt cache file is discarded with a `warn`
  log and rebuilt.

---

## 14. Open questions

1. Should `ConversationToolSet` be user-visible (a chip in the composer), or stay internal?
2. Does option (b) in §4.1 hold up on every supported model family, or only on the edge0-8b/edge0-35b family?
3. What is the right default anchor ring capacity for streaming (Class S) pools, where device memory is
   the scarce resource?
