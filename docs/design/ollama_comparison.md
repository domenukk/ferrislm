# Deep-Dive Architecture & Implementation Comparison: Ollama vs. `ferrisLM`

> **Status:** Normative comparative architecture and implementation specification for [`TODO.md`](../../TODO.md) **`Track L106` (`L106.A`–`L106.H`)**.
> Cross-references: [`docs/design/serve.md`](serve.md) (§16.16), [`docs/design/prefix_cache.md`](prefix_cache.md) (§15), [`docs/design/memory_budget_and_hot_path.md`](memory_budget_and_hot_path.md) (§3.12), and [`docs/hardware.md`](../hardware.md) (§11).

---

## 1. Executive Summary: Where `ferrisLM` Leads vs. What `Track L106` Adopts

### 1.1 Architectural Capabilities Where `ferrisLM` Already Leads Ollama

Before detailing what `ferrisLM` adopts from Ollama in `Track L106`, it is essential to preserve the core architectural advantages where `ferrisLM` is ahead by design:

| Architectural Pillar                             | `ferrisLM` Architecture                                                                                                                                                                                                                                                                            | Ollama Architecture                                                                                                                                                              |
| :----------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Out-of-Core SSD MoE Streaming (`Class S`)**    | **Native (`crates/flm-stream`)**: Pre-allocated Vulkan/WebGPU `SlotPool` ring buffer + `DirectIoReader` (`F_NOCACHE` on macOS, `O_DIRECT` on Linux) DMAing cold 4-bit experts directly into `UnifiedDeviceLocal` slots inside a strict `~1.1 GB` active memory budget without OS page-cache bloat. | **None**: Relies on whole-layer GPU/CPU placement (`mlock`/`mmap`). If a MoE checkpoint exceeds combined VRAM + RAM, OS swap thrashing degrades decode by $10\times$–$50\times$. |
| **Cross-Token Routing Prediction (`Prerouter`)** | **Native (`crates/flm-model`, `crates/flm-engine`)**: Trained `Prerouter` head predicts token $t+1$'s expert routes during token $t$, resolved on-GPU via `DeviceResidencyLut` (`router_resolve_slots.tmpl.wgsl`) + `ReadbackRing<N>` with `0` per-layer CPU stalls when `miss_mask == 0`.         | **None**: Reactive routing only; expert selection is unknown until each MoE layer's router gate executes at token $t+1$.                                                         |
| **Compressed Latent KV Cache (`MLA`)**           | **Native (`ScratchRegion::MlaKvLatent`)**: Caches the `576`-float compressed `kv_a` + `k_pe` latent representation rather than the expanded per-head K/V (`5,120` floats), achieving an **`8.9x` KV cache footprint reduction**.                                                                   | **Partial**: Standard GQA/MHA per-head KV caches (`FP16`/`FP8`/`Q8_0`/`Q4_0`) across most runners.                                                                               |
| **Unified 6-Platform Single Rust Core**          | **Native**: One shared Rust engine (`flm-common`, `flm-model`, `flm-engine`, `flm-runtime`, `flm-chat`, `flm-agent`, `flm-serve`, `flm-ffi`, `flm-web`) running over `gpu-compute` (`Vulkan` + `WebGPU`) across **Android, iOS, Linux, macOS, Windows, and Web (`wasm32`)**.                       | **Split Stack**: Go orchestration layer wrapping C++/CUDA/ROCm `llama.cpp` subprocesses (`llamarunner`) plus a separate Apple-only Go/C++ MLX runner (`mlxrunner`).              |
| **Agentic Runtime, Durable VCS, & Sandboxing**   | **Native (`crates/flm-agent`, `crates/flm-vcs`, `crates/flm-box`)**: In-process `DurableOrchestrator`, Jujutsu (`jj-lib`) workspace VCS, `BoxVfs` kernel sandboxing, MCP server/client hub, and `flm-train`/`flm-quant` QLoRA training.                                                            | **Stateless Server Only**: No in-process agentic loop, no durable task orchestration, no workspace VCS, and no training/adapter recovery pipeline.                               |

### 1.2 Production Mechanics Where Ollama Excels (`Track L106` Adoption Roadmap)

A source-level audit of Ollama (`server/`, `runner/ollamarunner/`, `mlxrunner/`, `model/parsers/`, `openai/`, `anthropic/`, `discover/`, `kvcache/`) identified **12 high-leverage engineering mechanics** where Ollama is currently ahead or handles real-world edge cases more cleanly than `ferrisLM`:

1. **Streaming Prefilled `<think>` Initialization & 5-State Whitespace-Holdback FSM (`L106.A.1`)**: Fixing `ferrisLM`'s streaming `<think>` bug in `crates/flm-serve/src/api/chat_stream/worker.rs` and eliminating leading/trailing newline leakage across chunk splits.
2. **Delayed Structured JSON Grammar Activation After `ThinkingClose()` (`L106.A.2`)**: Allowing `<think>...</think>` reasoning before activating the JSON schema bitmask.
3. **Multi-Family Native Streaming Tool & Thinking Parsers (`L106.B.1`)**: Supporting `Gemma4`, `Qwen3Coder`, `DeepSeek3`, `Ministral`, and OpenAI `Harmony` (`gpt-oss`) with longest-prefix tool-name ambiguity holdback.
4. **Anthropic `POST /v1/messages` & OpenAI `POST /v1/responses` (`+ /compact` with `zstd`) (`L106.C.1`)**: Drop-in compatibility for Claude Code, OpenAI Codex, and modern SDKs.
5. **Complete Native Ollama `/api/*` Wire Parity (`L106.C.2`)**: Supporting `think`, `tools`, empty-message `keep_alive: 0` unload/preload sentinels, `/api/show` `capabilities`, `GET /api/ps`, and `POST /api/embed`.
6. **Hybrid `KDA` Recurrent + `MLA`/`GQA` Trie Split Points & Zero-Allocation Observer CoW (`L106.D.1`)**: `pre_thinking` (`prompt_len - 4`) interior snapshots, `PendingBranchSnapshot` scheduled branch captures, seed-token clamp, and `LazyMlaSnapshot`.
7. **Multimodal Content-Hash Trie Key Folding & Atomic Media Span Guards (`L106.D.2`)**: `SHA-256` media key mixing (`effective_key_tokens`) and `inside_atomic_media_item` non-causal vision/audio boundary back-off.
8. **Online Expected-Value (`EV(N)`) `SpeculativeDepthController` (`L106.E.1`)**: Dynamic draft depth $N \in \{0..N_{\max}\}$ with same-depth gate ($M == N$), `cost_clamp_fraction = 0.25`, auto-parking at $N = 0$, and exponential-backoff frontier probing.
9. **`MtpDrafter`, Block-Diffusion `DFlashDrafter`, & Pre-Prefill Overlapped Grammar Compilation (`L106.E.2`)**: Sub-module MTP heads, single-forward-pass block diffusion, and zero-stall background DFA compilation during prompt prefill.
10. **In-Process OS/Metal Memory Discovery, Linux `cgroup v2` Clamping, & AMD APU `GTT` Promotion (`L106.F.1`)**: Zero-subprocess C/FFI memory probes, container ceiling awareness, and AMD Strix Halo / Ryzen AI unified memory promotion.
11. **Post-Unload VRAM Recovery Polling (`wait_for_vram_recovery`), `ParkedModel` Keep-Alive TTL, & 3-Stage OOM Step-Down (`L106.G.1`)**: Preventing back-to-back GPU model-swap OOM races.
12. **16-Part Stall-Aware HTTP `Range` Downloader (`flm-get`) & Terminal Drag-and-Drop / DEC Mode 2026 (`flm-cli`) (`L106.H.1`–`L106.H.2`)**: Free stall retries (`try--`) on slow CDN sockets and flicker-free terminal rendering.

---

## 2. Streaming Thinking & Tool-Call State Machines (`Track L106.A` & `L106.B`)

### 2.1 The Streaming Prefilled `<think>` Bug in `crates/flm-serve/src/api/chat_stream/worker.rs`

In `ferrisLM`, when `PreparedChatRequest` (`crates/flm-serve/src/api/chat_non_stream.rs`) formats a prompt for a reasoning model (`Qwen3`, `DeepSeek-R1`, `Bailing-MoE`), the prompt template appends `<think>\n` at the very end of `prep.prompt` so the model starts generating directly inside the reasoning block without emitting the opening `<think>` token itself:

- **Non-streaming path (`crates/flm-serve/src/api/chat_non_stream.rs:228-236`)**: Explicitly checks `infer_thinking_from_prompt(&prep.prompt)` (`prep.prompt.trim_end().ends_with("<think>")`) and prepends `"<think>"` before calling `extract_thinking_tags(&raw_for_extract)`, which properly extracts the reasoning text and strips `</think>`.
- **Streaming path (`crates/flm-serve/src/api/chat_stream/worker.rs:84`)**: `StreamWorker::new` constructs `StreamingToolParser::new()` with `in_thinking: false` and never checks `prep.prompt.trim_end().ends_with("<think>")`. Consequently:
  1. Every generated reasoning token is misrouted as `StreamEvent::Content` instead of `StreamEvent::Reasoning`.
  2. When the model emits `</think>`, `StreamingToolParser` does not match it because `in_thinking` is `false`, leaking the literal string `"</think>"` directly into the user's visible chat response.

#### Exact Fix (`L106.A.1`)

1. Add `pub const fn with_initial_thinking(mut self, initial_thinking: bool) -> Self` to `StreamingToolParser` in `crates/flm-agent/src/tools/fs/patch/parser.rs`.
2. When `initial_thinking == true`, initialize `thinking_state = ThinkingState::ThinkingEatingLeadingWhitespace`.
3. In `crates/flm-serve/src/api/chat_stream/worker.rs` (`StreamWorker::new`) and `crates/flm-serve/src/api/ollama/` (`chat.rs` / `generate.rs`), compute:
   ```rust
   let initial_thinking = prep.prompt.trim_end().ends_with(THINK_OPEN_TAG);
   let parser = StreamingToolParser::new().with_initial_thinking(initial_thinking);
   ```

### 2.2 The 5-State Whitespace-Holdback FSM (`ThinkingState`)

A naive 2-state (`in_thinking: bool`) parser leaks leading `\n\n` after `<think>`, trailing `\n\n` before `</think>`, and leading `\n\n` after `</think>` whenever whitespace tokens arrive in separate decode steps from the tag tokens. Worse, if a parser eagerly drops whitespace inside `<think>`, a false alarm (such as `<think>step 1\n\n</think_not_yet> step 2</think>`) permanently corrupts interior paragraph breaks.

`StreamingToolParser` (`crates/flm-agent/src/tools/fs/patch/parser.rs`) MUST implement the following 5-state machine with a dedicated `whitespace_holdback: String` buffer:

```mermaid
stateDiagram-v2
    [*] --> LookingForOpening : initial_thinking == false
    [*] --> ThinkingEatingLeadingWhitespace : initial_thinking == true
    LookingForOpening --> ThinkingEatingLeadingWhitespace : match "<think>" (or family open tag)
    LookingForOpening --> Content : non-whitespace text without prefix match
    ThinkingEatingLeadingWhitespace --> ThinkingEatingLeadingWhitespace : consume whitespace (\n, \r, \t, ' ')
    ThinkingEatingLeadingWhitespace --> ThinkingContent : first non-whitespace rune
    ThinkingEatingLeadingWhitespace --> PostThinkingEatingLeadingWhitespace : immediate "</think>" (empty thought)
    ThinkingContent --> ThinkingContent : buffer trailing whitespace in whitespace_holdback;\nflush whitespace_holdback + text on non-tag rune
    ThinkingContent --> PostThinkingEatingLeadingWhitespace : match "</think>" -> discard whitespace_holdback,\nemit StreamEvent::ThinkingClosed
    PostThinkingEatingLeadingWhitespace --> PostThinkingEatingLeadingWhitespace : consume whitespace (\n, \r, \t, ' ')
    PostThinkingEatingLeadingWhitespace --> Content : first non-whitespace rune (or tool tag)
```

- **Holdback Invariant**: While in `ThinkingContent`, any contiguous run of ASCII/Unicode whitespace (`char::is_whitespace`) at the tail of `buffer` is moved into `whitespace_holdback` instead of being emitted immediately:
  - If the next non-whitespace bytes match `THINK_CLOSE_TAG` (`</think>`), `whitespace_holdback.clear()` discards the trailing whitespace before `StreamEvent::ThinkingClosed` fires.
  - If the next non-whitespace bytes do **not** match `THINK_CLOSE_TAG`, `whitespace_holdback` is prepended to the next `StreamEvent::Reasoning` delta before the new text is emitted, preserving 100% of interior whitespace.

### 2.3 Delayed Grammar Activation (`GrammarGateState::WaitingForThinkingClose`) (`L106.A.2`)

When a request combines structured outputs (`response_format: { type: "json_schema" }` or `format: "json"`) with reasoning (`think: true` or prefilled `<think>`), applying the JSON grammar bitmask at token `0` forces the first token inside `<think>` to be `{`, destroying chain-of-thought reasoning.

In `crates/flm-runtime/src/worker/` (`grammar.rs` and `decode.rs`):

1. Define:
   ```rust
   pub enum GrammarGateState {
       Inactive,
       WaitingForThinkingClose,
       Active,
   }
   ```
2. When `request.grammar.is_some()` and `initial_thinking || request.think_enabled`: initialize `grammar_gate = GrammarGateState::WaitingForThinkingClose`.
3. During each decode step, feed the sampled token's UTF-8 piece into the slot's `StreamingToolParser` before computing next-step grammar masks.
4. While `grammar_gate == GrammarGateState::WaitingForThinkingClose`, skip `grammar.apply_logit_mask(&mut logits)`.
5. The instant `StreamingToolParser` emits `StreamEvent::ThinkingClosed` and exits `PostThinkingEatingLeadingWhitespace` (or consumes the `\n\n` separator after `</think>`), transition `grammar_gate = GrammarGateState::Active` so the very first content token is constrained by the JSON schema DFA.

### 2.4 Multi-Family Streaming Tool & Thinking Grammars (`L106.B.1`)

Different model families trained with native RL tool-use emit family-specific control tokens rather than Qwen's `<tool_call>{...}</tool_call>`. `ToolParserFormat` in `crates/flm-agent/src/tools/fs/patch/parser.rs` dispatches across 6 deterministic state machines derived from `ModelSpec::arch`:

| `ToolParserFormat`                                | Thinking Delimiters                                                  | Tool Call Wire Syntax                                                                                                                        | Key Parsing Mechanics & Edge Cases                                                                                                                                                                                                                                                                                                                                                                                                  |
| :------------------------------------------------ | :------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`QwenXmlJson`** (`Qwen2.5`, `Qwen3`, `Bailing`) | `<think>...</think>`                                                 | `<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>`                                                                             | 5-state whitespace holdback + JSON recovery for trailing commas/unquoted keys.                                                                                                                                                                                                                                                                                                                                                      |
| **`Qwen3CoderXml`** (`Qwen3-Coder`)               | `<think>...</think>`                                                 | `<tool_call><function=fn_name><parameter=p1>val1</parameter></function></tool_call>`                                                         | Parameter values are raw unquoted text between `<parameter=k>` and `</parameter>`. Must look up `p1`'s JSON Schema type in `tools[fn_name].parameters.properties[p1].type`: if `"integer"`, `"number"`, `"boolean"`, `"array"`, or `"object"`, parse via `serde_json::from_str(val.trim())` before falling back to `Value::String`. Strip single leading `\n` after `<parameter=k>` and single trailing `\n` before `</parameter>`. |
| **`Gemma4Tag`** (`Gemma3`, `Gemma4`)              | `<\|thought>\n...\n<thought\|>`                                      | `<\|tool_call>call:fn_name{k1:"v1",k2:42}<tool_call\|>`                                                                                      | Object keys inside `{...}` are bare identifiers (`k1:"v1"`, not `"k1":"v1"`), and strings may use `<\|"\|>` delimiters. State machine (`TagStart -> ToolBlock -> CallPrefix ->FuncName -> Args -> Quote`) converts bare keys `([a-zA-Z0-9_]+):` into valid JSON `"$1":`.                                                                                                                                                            |
| **`DeepSeekV3Unicode`** (`DeepSeek-V3`, `R1`)     | `<｜begin▁of▁thought｜>...\n<｜end▁of▁thought｜>`                    | `<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>fn_name\n\`\`\`json\n{...}\n\`\`\`<｜tool▁call▁end｜><｜tool▁calls▁end｜>` | Uses full-width Unicode vertical bars `｜` (`U+FF5C`, 3 UTF-8 bytes `\xef\xbd\x9c`) and lower one-eighth block `▁` (`U+2581`, 3 UTF-8 bytes `\xe2\x96\x81`). Suffix-prefix overlap detector must operate on byte slices without splitting inside a 3-byte UTF-8 sequence.                                                                                                                                                           |
| **`MinistralBracket`** (`Mistral`, `Devstral`)    | `[THINK]...[/THINK]`                                                 | `[TOOL_CALLS][{"name": "fn_name", "arguments": {...}}]`                                                                                      | Tracks balanced JSON array bracket depth `[` ... `]` after `[TOOL_CALLS]` so multiple parallel tool calls in one JSON array emit sequential `StreamEvent::ToolCall` items, and any text after the closing `]` resumes `StreamEvent::Content`.                                                                                                                                                                                       |
| **`HarmonyGptOss`** (`gpt-oss`)                   | `<\|start\|>assistant<\|channel\|>analysis<\|message\|>...<\|end\|>` | `<\|start\|>assistant<\|channel\|>commentary to=functions.fn_name<\|constrain\|>json<\|message\|>{...}<\|call\|>`                            | Message-header state machine (`LookingForMessageStart -> ParsingHeader -> ParsingContent`): parses `role`, `channel` (`analysis`, `commentary`, `final`), and `recipient` (`to=functions.<name>` or `role == "tool"`). Preserves special tokens during detokenization so `<\|start\|>`, `<\|channel\|>`, `<\|message\|>`, `<\|end\|>`, `<\|call\|>`, and `<\|return\|>` are visible to the FSM.                                     |

#### Longest-Prefix Tool-Name Ambiguity Buffering

When tool-call arguments or names stream incrementally and a user defines prefix-overlapping tool names (e.g., `get_user` and `get_user_profile`), emitting `ToolCall` as soon as `get_user` matches corrupts `get_user_profile`. The parser checks `declared_tools.iter().any(|t| t.name != candidate && t.name.starts_with(candidate))`: if `true`, it holds `candidate` in the accumulator until either a delimiter (`{`, `<`, `\n`, ` `) arrives or no longer tool name matches.

---

## 3. Protocol Surfaces: Anthropic `/v1/messages`, OpenAI `/v1/responses`, & Ollama `/api/*` (`Track L106.C`)

### 3.1 Anthropic Messages API (`POST /v1/messages`) (`L106.C.1`)

Mounted at `POST /v1/messages` in `crates/flm-serve/src/router.rs` (handler in `crates/flm-serve/src/api/` `anthropic.rs`), enabling **Claude Code (`claude`)** and Anthropic SDKs to run directly against `flm-serve`:

- **Request Normalization (`AnthropicMessagesRequest`)**:
  - `system`: polymorphic `String` or `Vec<AnthropicSystemBlock>` (`type: "text"`, optional `cache_control`) $\to$ converted to leading `Role::System` message.
  - `messages`: array of `{ role: "user" | "assistant", content: String | Vec<AnthropicContentBlock> }` where blocks are:
    - `{"type": "text", "text": "..."}`
    - `{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}}`
    - `{"type": "thinking", "thinking": "...", "signature": "..."}`
    - `{"type": "tool_use", "id": "toolu_...", "name": "...", "input": {...}}`
    - `{"type": "tool_result", "tool_use_id": "toolu_...", "content": "...", "is_error": false}`
  - `thinking`: `{"type": "enabled" | "disabled" | "adaptive", "budget_tokens": Option<u32>}` plus `output_config: {"effort": "low" | "medium" | "high" | "max"}`.
- **Streaming SSE State Machine (`text/event-stream`)**:
  1. `event: message_start` (`data: {"type": "message_start", "message": {"id": "msg_...", "role": "assistant", "content": [], "model": "...", "usage": {"input_tokens": N, "output_tokens": 0}}}`).
  2. When reasoning begins (`index = 0`):
     - `event: content_block_start` (`{"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}`)
     - `event: content_block_delta` (`{"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "..."}}`)
     - `event: content_block_delta` (`{"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": ""}}`)
     - `event: content_block_stop` (`{"type": "content_block_stop", "index": 0}`)
  3. When assistant text begins (`index = next_block_idx`):
     - `event: content_block_start` (`{"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}`)
     - `event: content_block_delta` (`{"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": "..."}}`)
     - `event: content_block_stop`
  4. When a tool call is parsed (`index = next_block_idx`):
     - `event: content_block_start` (`{"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": "toolu_...", "name": "...", "input": {}}}`)
     - `event: content_block_delta` (`{"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": "{...}"}}`)
     - `event: content_block_stop`
  5. Termination:
     - `event: message_delta` (`{"type": "message_delta", "delta": {"stop_reason": "end_turn" | "tool_use" | "max_tokens" | "stop_sequence"}, "usage": {"output_tokens": M}}`)
     - `event: message_stop` (`{"type": "message_stop"}`)

### 3.2 OpenAI Responses API (`POST /v1/responses` & `POST /v1/responses/compact`) (`L106.C.1`)

Mounted at `POST /v1/responses` and `POST /v1/responses/compact` in `crates/flm-serve/src/router.rs`:

- **Zstd Request Middleware**: When `Content-Encoding: zstd` is present on `/v1/responses` or `/v1/responses/compact` (used by OpenAI Codex CLI), decompress the request body stream with `zstd` (bounded by `max_body_bytes`).
- **Tool Namespace Flattening**: Tools declared as `{"type": "namespace", "name": "fs", "tools": [{"name": "read_file", ...}]}` are flattened into `fs__read_file` before model injection and restored to `namespace: "fs", name: "read_file"` when emitting `function_call` output items.
- **Monotonic `sequence_number` SSE Lifecycle**:
  - `response.created` (`seq: 0`) $\to$ `response.in_progress` (`seq: 1`)
  - For reasoning items: `response.output_item.added` (`type: "reasoning"`) $\to$ `response.reasoning_summary_part.added` $\to$ `response.reasoning_summary_text.delta` $\to$ `response.reasoning_summary_text.done` $\to$ `response.output_item.done`
  - For message text items: `response.output_item.added` (`type: "message"`) $\to$ `response.content_part.added` $\to$ `response.output_text.delta` $\to$ `response.output_text.done` $\to$ `response.output_item.done`
  - For tool call items: `response.output_item.added` (`type: "function_call"`) $\to$ `response.function_call_arguments.delta` $\to$ `response.function_call_arguments.done` $\to$ `response.output_item.done`
  - `response.completed` (`usage: { input_tokens, input_tokens_details: { cached_tokens }, output_tokens, output_tokens_details: { reasoning_tokens } }`).

### 3.3 Native Ollama `/api/*` Wire Parity (`L106.C.2`)

In `crates/flm-serve/src/api/ollama/`:

- **`POST /api/chat` & `POST /api/generate`**:
  - Accept `think: Option<OllamaThinkMode>` (`#[serde(untagged)] enum OllamaThinkMode { Bool(bool), Effort(ReasoningEffort) }`).
  - Accept `tools: Option<Vec<OllamaToolSpec>>` and emit `message.thinking: Option<String>` and `message.tool_calls: Option<Vec<OllamaToolCall>>`.
  - **Lifecycle Sentinels**:
    - `messages: []` (or `prompt: ""`) with `keep_alive == Some(0)` (`"0"`, `"0s"`, `0`): immediately unloads/parks the model via `Runtime::unload_model` and returns `{"model": "...", "created_at": "...", "done": true, "done_reason": "unload"}`.
    - `messages: []` (or `prompt: ""`) with non-zero `keep_alive`: preloads/warms the model into GPU memory and returns `{"model": "...", "created_at": "...", "done": true, "done_reason": "load"}`.
- **`POST /api/show`**:
  - Returns `capabilities: Vec<&'static str>` derived from `ModelCard` (`"completion"`, `"tools"`, `"thinking"`, `"vision"`, `"embedding"`), plus `model_info` architectural metadata (`general.architecture`, `<arch>.context_length`, `<arch>.embedding_length`).
- **`GET /api/ps` & `POST /api/embed`**:
  - `GET /api/ps` lists active and parked models with `name`, `model`, `size`, `size_vram`, `digest`, `details`, `expires_at`, `context_length`, plus `ferrisLM` extensions (`expert_cache_hit_rate`, `active_slots`).
  - `POST /api/embed` accepts `input: String | Vec<String>`, `truncate: Option<bool>`, `dimensions: Option<usize>` (applying Matryoshka slice truncation + $L_2$ re-normalization when `dimensions < d_model`).

---

## 4. Hybrid `KDA` Recurrent + `MLA`/`GQA` Prefix Cache & Multimodal Safety (`Track L106.D`)

### 4.1 Why Hybrid Recurrent + Attention Models Break Standard Prefix Caches

In pure attention models (`MLA` / `GQA`), the KV cache at position $t$ is a simple slice `kv[0..t]`: branching at any historical token $b < t$ requires zero extra storage because `kv[0..b]` is directly addressable in $O(1)$.

In **hybrid recurrent + attention architectures** (`Edge0-8B` with `KDA` linear attention + `MLA`, `Qwen3.5` / `Qwen3-Next` with `GatedDeltaNet` + `GQA`), the recurrent state $S_t \in \mathbb{R}^{H \times d_k \times d_v}$ is updated **in-place** ($S_t = \alpha_t S_{t-1} + k_t v_t^\top$). You **cannot** slice $S_t$ backward to recover $S_b$ ($b < t$). If snapshots of $S$ are only saved at fixed coarse intervals (`64` tokens) and at the leaf tip $T$, two ubiquitous workloads suffer heavy re-prefill penalties:

1. **Multi-Turn Reasoning Stripping (`<think>...</think>` removal)**:
   - Turn 1 ends with `...<|im_start|>assistant\n<think>\n` (`L` tokens), generates reasoning + answer, and finishes.
   - On Turn 2, the chat template strips Turn 1's `<think>...</think>` block from history, so Turn 2's prompt matches Turn 1's prompt up to `L - 4` (right before `<think>\n`), where Turn 1's assistant answer now begins!
   - Without a recurrent snapshot at `L - 4`, `RadixKvCache` must roll back to the nearest 64-token multiple (e.g., token `64` instead of token `124`), re-evaluating up to `60` tokens through every KDA and MoE layer.
2. **Repeated Tree/Sub-Agent Branching at Non-Aligned Offsets**:
   - When an agent forks 4 sub-agents from Turn $k$ (say at token `92`), the first sub-agent rolls back to `64` and re-prefills `64..92`. Without recording a snapshot at `92` during that recovery pass, sub-agents 2, 3, and 4 **all** repeat the `64..92` re-prefill!

### 4.2 The 4 Hybrid Prefix-Cache Algorithms (`L106.D.1` & `L106.D.2`)

Implemented in `crates/flm-runtime/src/prefix_cache/`:

1. **`pre_thinking` Interior Recurrent Snapshot (`prompt_len - 4`)**:
   - Define `pub const PRE_THINKING_SPLIT_BACKOFF_TOKENS: usize = 4;`.
   - For every prefill of length $L > \text{PRE\_THINKING\_SPLIT\_BACKOFF\_TOKENS}$, automatically insert $L_{\text{pre}} = L - 4$ into `scheduled_splits: BTreeSet<usize>` alongside the regular 64-token boundary checkpoints and leaf tip $L$.
   - During prefill chunk execution, whenever the token cursor reaches an offset $s \in \text{scheduled\_splits}$, clone `KdaRecurrentState` into the radix node at offset $s$.
2. **Scheduled Branch-Point Capture (`PendingBranchSnapshot`)**:
   - When `match_prefix(prompt)` finds an attention (`MLA`/`GQA`) match of length $M_{\text{attn}}$ (`e.g. 92`) but the nearest ancestor with a saved `KdaRecurrentState` is at $M_{\text{rec}} < M_{\text{attn}}$ (`e.g. 64`):
     - Restore `KdaRecurrentState` from $M_{\text{rec}}$ (`64`) and reuse `MLA` KV latent pages `[0..92)`.
     - Add $M_{\text{attn}}$ (`92`) to `scheduled_splits` for the recovery prefill of `[64..92)` + suffix `[92..L)`.
     - As the prefill crosses offset `92`, `RadixKvCache` captures and attaches `KdaRecurrentState` to the radix node at `92`, making all subsequent branches from `92` instant $O(1)$ hits (`0` recovery tokens).
3. **Seed-Token Clamp (`prompt.len() - 1`)**:
   - If `match_len == prompt.len()` (`100%` cache hit), clamp `restored_offset = prompt.len().saturating_sub(1)` so the engine always executes a 1-token forward step for `prompt[prompt.len() - 1]` to produce fresh sampling logits and `Prerouter` lookahead routes.
4. **Zero-Allocation `LazyMlaSnapshot` Observer Slices**:
   - Instead of eagerly copying `ScratchRegion::MlaKvLatent` into a heap/device `Vec` on every `snapshot()` or `Hot -> Warm` transition, `LazyMlaSnapshot` stores `(arena_id, start_token, end_token)` with an observer registration on the live slot's `MlaKvArena`.
   - Only when `MlaKvArena::rewind(new_len)` or slot eviction is about to overwrite `new_len < end_token` does the arena invoke `observer.copy_out_range(new_len..end_token)` before mutating the buffer.
5. **Multimodal Content-Hash Key Folding (`effective_key_tokens`) & Atomic Span Guard (`inside_atomic_media_item`)**:
   - At every media placeholder position $p \in [\text{start}, \text{end})$ of an image/audio span with content hash $H = \text{SHA256}(\text{bytes})$, replace the placeholder token ID in the trie lookup key with:
     $$\text{eff\_key}[p] = \text{splitmix64}\bigl(H_{0..8} \oplus ((p - \text{start}) \text{ as u64})\bigr)$$
   - If `match_prefix` diverges at a position $m$ where $\text{start} < m < \text{end}$ (`inside_atomic_media_item(m) == true`), clamp $m \leftarrow \text{start}$ because vision/audio tokens use bidirectional (non-causal) attention within $[\text{start}, \text{end})$.

---

## 5. Online `EV(N)` Speculative Decoding, `MtpDrafter`, & `DFlashDrafter` (`Track L106.E`)

### 5.1 Online Expected-Value (`EV(N)`) Depth Controller (`L106.E.1`)

Fixed speculative draft depths ($N = 4$) degrade throughput whenever draft acceptance drops (high-entropy creative writing or domain shifts) or when draft cost exceeds verification speedup. `SpeculativeDepthController` (`crates/flm-runtime/src/worker/` `speculative.rs`) optimizes $N \in \{0, 1, \dots, N_{\max}\}$ online using zero-allocation stack arrays (`N_MAX = 8`):

1. **Linear Cost Model (`CostModel`) with Same-Depth Gate & Clamp**:
   - Tracks 16-sample rolling medians of draft step latency $T_{\text{draft}}(N)$ and target verify latency $T_{\text{verify}}(M)$ where $M$ is the number of tokens verified in the target pass.
   - **Same-Depth Gate ($M == N$)**: Only update the slope estimate when $M == N$ (a clean step without residual queue backlog) so prefill/scheduling spikes never corrupt marginal token costs.
   - **Marginal Cost Clamp**:
     $$c_{\text{draft}, 1} = \text{clamp}\!\left(\hat{c}_{\text{draft}, 1},\; 0,\; 0.25 \cdot c_{\text{draft}, 0}\right), \quad c_{\text{verify}, 1} = \text{clamp}\!\left(\hat{c}_{\text{verify}, 1},\; 0,\; 0.25 \cdot c_{\text{verify}, 0}\right)$$
2. **Positional Acceptance Model (`AcceptanceModel`)**:
   - Maintains an `N_MAX`-wide circular buffer (`W = 32` steps) of binary acceptance masks $A_{t, k} \in \{0, 1\}$ for draft positions $k \in \{1..N\}$.
   - Computes empirical conditional acceptance $\alpha_k = \frac{\sum_{t} A_{t, k}}{\sum_{t} A_{t, k-1}}$ (with conservative prior $\alpha_{\text{default}} = 0.65$ for unobserved depths) and cumulative survival probability:
     $$P(k) = \prod_{i=1}^{k} \alpha_i, \quad \mathbb{E}[\text{tokens}(N)] = 1 + \sum_{k=1}^{N} P(k)$$
3. **Expected Throughput Objective (`EV(N)`)**:
   $$\text{EV}(N) = \frac{1 + \sum_{k=1}^{N} P(k)}{\bigl(c_{\text{draft}, 0} + N \cdot c_{\text{draft}, 1}\bigr) + \bigl(c_{\text{verify}, 0} + N \cdot c_{\text{verify}, 1}\bigr)}, \quad \text{EV}(0) = \frac{1}{c_{\text{verify}, 0}}$$
   - Selects $N^* = \arg\max_{N \in \{0..N_{\max}\}} \text{EV}(N)$.
   - **Auto-Park & Exponential-Backoff Frontier Probing**:
     - If $N^* == 0$ (or $\text{EV}(N^*) \le \text{EV}(0)$) for `8` consecutive steps, transitions to `Parked { probe_countdown: 32, backoff_steps: 32 }`, running pure 1-token target decode (`0` draft overhead).
     - When `probe_countdown` reaches `0`, executes a single probe step at $N = 1$: if accepted, unparks and resumes `EV(N)` optimization; if rejected, doubles `backoff_steps = (backoff_steps * 2).min(512)` and re-parks.

### 5.2 Native `MtpDrafter`, Block-Diffusion `DFlashDrafter`, & Pre-Prefill Grammar Overlap (`L106.E.2`)

1. **`MtpDrafter` (Multi-Token Prediction Head)**:
   - Consumes the target model's final pre-LM-head hidden state $h_t \in \mathbb{R}^{d_{\text{model}}}$ concatenated with the embedding $e(y_t)$ through a lightweight 1-layer projection (`eh_proj: Linear(2 * d_model -> d_model)` + RMSNorm + single attention/recurrent block) sharing the target model's `embed_tokens` and `lm_head`.
   - On partial rejection at draft position $r < N$, rewinds both the target KV cache (`MlaKvArena::rewind`) and the MTP draft state to $t + r + 1$ before re-forwarding the bonus token.
2. **`DFlashDrafter` (Block-Diffusion Single-Forward-Pass Drafter)**:
   - Conditions a small diffusion draft module on multi-layer target hidden features (`extract_context_features` across designated target layer indices) and predicts an entire block of $K$ draft tokens in **one parallel forward pass** (`1` GPU submit instead of $K$ serial autoregressive draft submits), verified losslessly by a single target batch-verify step.
3. **Pre-Prefill Overlapped Grammar Compilation**:
   - When a request specifies `response_format: { type: "json_schema" }` or tools requiring a constrained DFA, `Engine::submit_request` spawns `tokio::task::spawn_blocking(move || compile_json_schema_dfa(&schema, &vocab))` **before** launching GPU prompt prefill (`Engine::prefill`). Because GPU prefill takes `20–500 ms` and DFA compilation takes `5–40 ms` on a CPU worker thread, the compiled `JsonGrammarConstraint` is ready before token `1` is sampled (`0 ms` TTFT penalty).

---

## 6. Hardware Discovery, Scheduler Resilience, & OOM Step-Down (`Track L106.F` & `L106.G`)

### 6.1 In-Process OS/Metal Memory Probing, `cgroup v2`, & AMD APU `GTT` (`L106.F.1`)

- **Zero Subprocess Spawns (`crates/flm-common/src/sys_mem.rs` & `crates/gpu-compute/src/caps.rs`)**:
  - **macOS / iOS**: Uses `sysctlbyname("hw.memsize")`, Mach `host_statistics64(mach_host_self(), HOST_VM_INFO64, ...)` (`free_count + inactive_count + speculative_count`), and `MTLDevice.recommendedMaxWorkingSetSize` (`crates/gpu-compute/src/metal/mod.rs`), respecting `iogpu.wired_limit_mb` when configured.
  - **Linux**: Parses `/proc/meminfo` (`MemTotal`, `MemAvailable`) and clamps against `/sys/fs/cgroup/memory.max` minus `/sys/fs/cgroup/memory.current` (and `cgroup v1` `/sys/fs/cgroup/memory/memory.limit_in_bytes`) so containerized deployments never over-allocate host RAM and trigger the Linux kernel `OOMKiller` (`SIGKILL`).
  - **Windows**: Calls `GlobalMemoryStatusEx` (`ullTotalPhys`, `ullAvailPhys`).
  - **AMD Unified Memory APUs (`Strix Halo` / `Ryzen AI Max+ 395`)**: In `crates/gpu-compute/src/vulkan/`, when `VkPhysicalDeviceProperties::deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU` and `vendorID == 0x1002` (AMD) where the `DEVICE_LOCAL` carveout is `< 4 GiB` while the `HOST_VISIBLE | DEVICE_LOCAL` (`GTT`) heap is $\ge 16\text{ GiB}$, promotes the `GTT` heap capacity into `MemoryArchitecture::Unified` so large models use the full unified memory pool.

### 6.2 Post-Unload VRAM Stabilization (`wait_for_vram_recovery`) & 3-Stage OOM Step-Down (`L106.G.1`)

When switching models or parking a heavy checkpoint on discrete GPUs (Vulkan/Metal/DX12), kernel GPU drivers release physical VRAM pages **asynchronously** (`50–400 ms` after `VkBuffer` / `MTLBuffer` destruction). Allocating the next model immediately sees stale low free-VRAM readings and fails with `OutOfMemory`.

In `crates/flm-runtime/src/scheduler.rs`:

1. **`wait_for_vram_recovery(baseline_free_bytes, expected_freed_bytes)`**:
   - Polls `device.query_free_vram_bytes()` every `50 ms` up to `2500 ms` (`50` polls max).
   - Returns early as soon as `current_free >= baseline_free + (expected_freed * 3 / 4)` **or** `current_free` stabilizes (delta `< 2 MiB`) across `3` consecutive polls.
2. **`ParkedModel` Keep-Alive TTL**:
   - Idle models transition `Active -> ParkedModel { parked_at, keep_alive_ttl }` (default `5m`, configurable per request via `keep_alive`).
   - A background timer demotes `ParkedModel` (`Warm -> Cold` / evicted) when `Instant::now() >= parked_at + keep_alive_ttl` or immediately when a new model load needs the memory.
3. **3-Stage Allocation OOM Step-Down**:
   - **Stage 1**: Evict all `ParkedModel` instances and run `wait_for_vram_recovery`.
   - **Stage 2**: Step down `context_length` (`max_seq_len / 2` down to `min_context_length = 2048`) and `max_concurrent_slots` (`slots / 2` down to `1`).
   - **Stage 3**: Step down KV cache precision (`FP16 -> FP8 -> Q4_0`) and shrink `SlotPool` capacity toward `active_experts_per_tok * num_moe_layers`.

---

## 7. Registry Downloader & Terminal UX (`Track L106.H`)

1. **16-Part Stall-Aware HTTP `Range` Downloader (`crates/flm-get/src/transport.rs`) (`L106.H.1`)**:
   - Splits blobs $\ge 16\text{ MiB}$ into up to `16` concurrent byte-range chunks (`Range: bytes=start-end`, min `4 MiB`, max `64 MiB` per chunk) written via `seek_write` / `pwrite` into `<sha256>.partial` alongside a compact JSON `.state` bitmap.
   - **Per-Part Stall Watchdog & Free Retry (`try--`)**: Each part tracks a 1-second sliding throughput window. If throughput falls below `MIN_PART_SPEED_BYTES_PER_SEC` (`65_536` B/s = `64 KiB/s`) for `5` consecutive seconds while total download speed is below `1 MiB/s`, the part aborts its socket, reconnects with `Range: bytes=current_offset-end`, and **does not decrement** `remaining_retries` (up to `MAX_FREE_STALL_RETRIES = 6`), preventing congested CDN edges from killing multi-gigabyte pulls.
2. **Terminal Drag-and-Drop Path Extraction & DEC Mode 2026 (`crates/flm-cli/src/repl_editor/mod.rs`) (`L106.H.2`)**:
   - Extracts dragged-and-dropped single-quoted (`'/path/to/img.png'`), double-quoted (`"/path/with spaces/img.webp"`), and backslash-escaped (`/path/with\ spaces/photo.jpg`) media paths (`.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.wav`, `.mp3`) from the prompt line while never misclassifying `/help`, `/model`, or `/clear` slash commands at index `0` unless the token resolves to an existing file on disk with a registered media extension.
   - Wraps every streaming TUI frame update in `crates/flm-cli/src/repl_editor/raw_terminal_io/mod.rs` with **DEC Private Mode 2026** synchronized output (`\x1b[?2026h` before cursor movement/clear and `\x1b[?2026l` after flush) so modern terminals (`Ghostty`, `Kitty`, `WezTerm`, `iTerm2`, `Alacritty`, `foot`) composite each token + thinking spinner frame atomically with zero tearing.

---

## 8. Master End-to-End Verification & `Gate R` Mutation Matrix (`Track L106`)

Every item in `Track L106` MUST ship with both a real-entry-point integration test (`< 1 GB` peak RSS, zero real-weight downloads required) and a verified **Red-Before-Green (`Gate R`)** mutation proof:

| Track ID       | Target Crate & Test Suite                                                                          | Core Verification Scenario                                                                                                                                                                                         | `Gate R` Red-Before-Green Mutation Proof                                                                                                                                  |
| :------------- | :------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **`L106.A.1`** | `crates/flm-agent/src/tools/fs/patch/parser.rs` & `crates/flm-serve/src/api/chat_stream/worker.rs` | Stream `"plan\n</think>\n\nAnswer"` with `initial_thinking = true` across every byte cut $k \in [1..8]$; verify `0` `"</think>"` in `content` and exact byte parity with `extract_thinking_tags`.                  | Pass `initial_thinking = false` in `crates/flm-serve/src/api/chat_stream/worker.rs:84` $\to$ test fails immediately with `"</think>"` leaked into `StreamEvent::Content`. |
| **`L106.A.2`** | `crates/flm-runtime/src/worker/` (`test_thinking_grammar_delay.rs`)                                | Run decode with `response_format: json_schema` + `think: true`; verify unconstrained tokens (`"Let"`, `" us"`) succeed inside `<think>` and non-JSON tokens are masked (`-inf`) immediately after `</think>\n`.    | Force `GrammarGateState::Active` at token `0` $\to$ test fails on step `0` because `"Let"` is masked to `-inf` by the JSON `{` opener rule.                               |
| **`L106.B.1`** | `crates/flm-chat/tests/` (`test_multifamily_streaming_parsers.rs`)                                 | Feed `Gemma4`, `Qwen3Coder`, `DeepSeek3`, `Ministral`, and `Harmony` tool/thinking traces in `1`-byte, `3`-byte, and full-string chunks; assert identical `Vec<StreamEvent>` and `i64`/`bool` schema coercion.     | Disable `Qwen3Coder` schema lookup $\to$ `"42"` remains `Value::String("42")` instead of `Value::Number(42)`, failing the schema assertion.                               |
| **`L106.C.1`** | `crates/flm-serve/tests/` (`test_anthropic_and_responses_api.rs`)                                  | Drive `POST /v1/messages` (Claude Code SSE) and `POST /v1/responses` + `zstd` `/v1/responses/compact` (Codex SSE); assert monotonic `sequence_number` and block indices.                                           | Omit `content_block_stop` before `tool_use` block $\to$ Anthropic SSE state validator fails.                                                                              |
| **`L106.C.2`** | `crates/flm-serve/tests/` (`test_ollama_wire_parity.rs`)                                           | Send `POST /api/chat` with `messages: [], keep_alive: 0`; assert `done_reason == "unload"` and `GET /api/ps` shows `0` active VRAM bytes.                                                                          | Ignore empty `messages` sentinel $\to$ returns `400 Bad Request` instead of `done_reason: "unload"`.                                                                      |
| **`L106.D.1`** | `crates/flm-runtime/tests/` (`test_hybrid_prefix_branch_snapshots.rs`)                             | Turn 1 (`think: true`, 90 tokens) $\to$ Turn 2 (`think: false`, diverging at token 87); assert `prefix_reused_tokens == 86` (`re_prefilled_tokens == 4`) and `LazyMlaSnapshot` copies `0` bytes before `rewind()`. | Remove `prompt_len - 4` from `scheduled_splits` $\to$ `prefix_reused_tokens` drops to `64` (`re_prefilled_tokens == 26`), failing the test.                               |
| **`L106.D.2`** | `crates/flm-runtime/tests/` (`test_multimodal_prefix_cache_safety.rs`)                             | Two prompts with identical `<\|image_pad\|>` token IDs (`[16..80)`) but distinct image SHA-256 hashes; assert prefix match stops at `16`, and divergence at `30` rewinds to `16`.                                  | Use raw `token_id` instead of `effective_key_tokens` $\to$ false cache hit across distinct images (`restored_offset == 80`), failing the test.                            |
| **`L106.E.1`** | `crates/flm-runtime/tests/` (`test_speculative_ev_controller.rs`)                                  | Simulate acceptance regimes $\alpha = 0.85 \to 0.05 \to 0.85$; assert `SpeculativeDepthController` converges to $N^* \ge 3$, auto-parks to $N = 0$ within 8 steps at $\alpha = 0.05$, and recovers on probe.       | Disable `Parked` transition $\to$ controller keeps drafting $N \ge 1$ at $\alpha = 0.05$, failing the zero-draft-cost assertion.                                          |
| **`L106.E.2`** | `crates/flm-runtime/tests/` (`test_mtp_and_dflash_drafters.rs`)                                    | Run `MtpDrafter` and `DFlashDrafter` greedy decode vs target-only decode; assert bit-identical token IDs and `0 ms` post-prefill grammar wait.                                                                     | Omit `MtpDrafter` KV rewind on partial rejection $\to$ step $t+2$ draft logits diverge from reference.                                                                    |
| **`L106.F.1`** | `crates/flm-common/src/sys_mem.rs` (`test_in_process_mem_and_cgroup_discovery.rs`)                 | Parse synthetic `cgroup v2` (`memory.max = 4 GiB` on `64 GiB` host) and AMD APU (`vram = 2 GiB, gtt = 64 GiB`); assert `available <= 4 GiB` and `Unified` `64 GiB` promotion.                                      | Bypass `cgroup v2` clamp $\to$ reports `64 GiB` available RAM and fails the `<= 4 GiB` assertion.                                                                         |
| **`L106.G.1`** | `crates/flm-runtime/tests/` (`test_vram_recovery_and_oom_stepdown.rs`)                             | Mock GPU driver returning freed VRAM after `3` polls (`150 ms`) + initial `OutOfMemory` at `32768` context; assert `wait_for_vram_recovery` polls `3` times and 3-stage step-down succeeds at `8192`.              | Set `wait_for_vram_recovery` timeout to `0 ms` $\to$ back-to-back model load fails with `OutOfMemory`.                                                                    |
| **`L106.H.1`** | `crates/flm-get/src/transport.rs` (`test_multipart_stall_retry.rs`)                                | Local HTTP `Range` test server throttling Part 7 to `1 KiB/s` after 50%; assert stall watchdog reconnects within `5 s` with `retry_budget_consumed == 0`.                                                          | Charge stall reconnects against `max_retries` $\to$ `retry_budget_consumed > 0`, failing the assertion.                                                                   |
| **`L106.H.2`** | `crates/flm-cli/src/repl_editor/mod.rs` (`test_cli_drag_drop_and_sync_output.rs`)                  | Parse `"Compare '/tmp/a b/1.png' and /tmp/c\\ d/2.webp"` vs `"/help"`; assert 2 attachments extracted, `/help` untouched, and `\x1b[?2026h`...`\x1b[?2026l` frame wrapping.                                        | Strip quotes before path tokenization $\to$ `/tmp/a b/1.png` splits on space and fails extraction.                                                                        |

---

## 9. Co-Design & Consistency with `ferrisLM` SSD MoE Streaming (`8B` & `35B` in `1–2.5 GB` Peak Memory)

Every mechanism adopted in `Track L106` is explicitly co-designed with `ferrisLM`'s core SSD MoE streaming architecture (`edge0-8b` and `edge0-35b` running on-device in **`1–2.5 GB` of peak memory** via SSD expert offload, 1-step-ahead `Prerouter` routing prediction, Hot-expert `SlotPool` LRU, `E3b` whole-layer prefill, and parallel unmerged runtime LoRA):

### 9.1 Speculative Decoding (`L106.E`) Under `Class S` SSD MoE Streaming & `Prerouter`

In Ollama (`Class R`, all weights resident in RAM/VRAM), batch-verifying $1 + N$ draft tokens touches weights that are already in GPU memory. In `ferrisLM` **`Class S` (`ExecutionClass::StreamedMoE`)**, verifying $1 + N$ tokens at MoE layer $\ell$ activates the **expert union**:
$$U_\ell(N) = \left|\bigcup_{j=0}^{N} \text{TopK}\bigl(x_{t+j}^{(\ell)}\bigr)\right| \in \bigl[K,\; \min(E,\; K(1 + N))\bigr]$$
Without `Class S` awareness, speculative verification would (a) overflow `SlotPool` transient capacity, (b) pollute the Hot-expert LRU with experts from rejected draft tokens, (c) mis-estimate `EV(N)` by clamping SSD miss latency, and (d) leave `Prerouter` staged routes pointing at the rejected tail token $N$ instead of the accepted prefix $a$.

To guarantee zero conflict with `Class S` MoE streaming, `L106.E.1` and `L106.E.2` enforce **5 mandatory invariants**:

1. **`SlotPool` Transient Capacity Cap on $N\_{\max}$**:
   - In `Class S`, maximum draft depth $N_{\max}$ is dynamically bounded by the `SlotPool` transient headroom:
     $$N_{\max}^{\text{ClassS}} = \min\!\left(N_{\max},\; \left\lfloor \frac{\text{slot\_pool.free\_transient\_slots}()}{K_{\text{top\_k}}} \right\rfloor - 1\right)$$
   - Guarantees that even under worst-case disjoint routing across all $1 + N$ tokens, $U_\ell(N) \le K(1 + N)$ fits inside transient `SlotPool` slots without evicting a single pinned Hot-expert LRU entry.
2. **Speculative Transient Slot Quarantine (`SlotPinClass::SpeculativeTransient`)**:
   - Cold experts streamed from SSD for draft positions $j \in \{1..N\}$ are tagged `SlotPinClass::SpeculativeTransient`.
   - Once target verification produces `accepted_len` $a \in \{0..N\}$, only experts routed by accepted positions $j \le a$ update frequency counters and graduate into the Hot-expert LRU; experts routed solely by rejected positions $j > a$ are immediately marked reclaimable (`lru_generation = 0`), preventing rejected draft branches from polluting the `SlotPool`.
3. **Un-Clamped SSD Miss Cost Term in `CostModel` (`c_ssd_miss`)**:
   - In `Class S`, target verification latency decomposes into GPU compute plus cold SSD `DirectIoReader` transfers:
     $$C_{\text{verify}}^{\text{ClassS}}(N) = c_{\text{verify}, 0} + N \cdot c_{\text{verify}, 1}^{\text{compute}} + \mathbb{E}\bigl[\text{cold\_misses}(N)\bigr] \cdot c_{\text{ssd\_read}}$$
   - The `cost_clamp_fraction = 0.25` bound (`c_verify_1 <= 0.25 * c_verify_0`) applies **strictly** to $c_{\text{verify}, 1}^{\text{compute}}$ (and `Class R`), **never** clamping measured `DirectIoReader` SSD miss cost. When cold expert misses grow faster than acceptance gain, $\text{EV}(N)$ immediately selects $N^* = 0$ (falling back to `Prerouter`-pipelined 1-token streaming decode).
4. **Multi-Step `Prerouter` Union Prefetch (`MtpDrafter` & `DFlashDrafter`)**:
   - During draft generation, `MtpDrafter` / `DFlashDrafter` runs the lightweight `Prerouter` linear head on the drafted hidden states $\hat{h}_{t+1}, \dots, \hat{h}_{t+N}$ to predict the union $\widehat{U}_\ell(N)$ ahead of verification, issuing coalesced `DirectIoReader` prefetches (`SlotPool::prefetch_union`) before the target verify pass starts.
5. **`Prerouter` Lookahead Rewind on Partial Draft Rejection**:
   - During the target verify forward pass over $[y_0, y_1, \dots, y_N]$, `stage_prerouter` captures per-position route predictions $\hat{R}_{0}, \hat{R}_{1}, \dots, \hat{R}_{N}$.
   - When draft verification accepts $a < N$ tokens and samples bonus/corrected token $\tilde{y}_a$, the active `Prerouter` state for the next decode step is restored from $\hat{R}_a$ (or recomputed for $\tilde{y}_a$), discarding $\hat{R}_{a+1..N}$.

### 9.2 Hybrid Prefix Cache (`L106.D`) vs. `E3b` Whole-Layer Prefill, `Prerouter` Seed State, & Parallel Unmerged LoRA

1. **`E3b` Whole-Layer vs. Active-Set `SlotPool` Crossover on `pre_thinking` (`prompt_len - 4`) Recovery**:
   - `ferrisLM` uses `E3b` whole-layer prefill (streaming all $E = 128$ experts per layer once) for long prompts, and on-demand `SlotPool` active-set streaming for single-token decode.
   - Because `L106.D.1`'s `pre_thinking` (`prompt_len - 4`) snapshot reduces multi-turn `<think>`-stripped recovery prefill to $\Delta \le 4$ tokens, executing `E3b` whole-layer prefill for $\Delta = 4$ tokens would wastefully read all $128$ experts per layer from SSD!
   - **Mandatory Crossover Rule**: Recovery prefill of length $\Delta = L - M_{\text{rec}}$ MUST select `PrefillStreamingMode::ActiveSetSlotPool` whenever:
     $$\Delta \cdot K_{\text{top\_k}} < E_{\text{cold\_per\_layer}} \quad \left(\text{e.g., } \Delta < \left\lceil \frac{E}{K_{\text{top\_k}}} \right\rceil = 16\text{ tokens on } 8\text{B/35B}\right)$$
     streaming only the $\le 4 \times 8 = 32$ routed experts through `SlotPool` (most of which are already hot in the LRU).
2. **`CachedPrerouterRoutes` Snapshot Attachment**:
   - Each `RadixKvCache` node at `pre_thinking` (`prompt_len - 4`), `PendingBranchSnapshot`, and leaf tip $L$ stores `cached_prerouter_routes: Option<Arc<PrerouterRouteTable>>` (`~384 bytes` for 24 MoE layers $\times$ 8 `u16` expert IDs) alongside `KdaRecurrentState`. On a prefix cache hit, `SlotPool` immediately begins asynchronous SSD prefetch for the first recovery token's experts before GPU dispatch starts.
3. **Parallel Unmerged LoRA Isolation (`PrefixCompatibilityKey`)**:
   - Because `ferrisLM` applies parallel LoRA deltas at runtime without merging into base SSD weights (`DESIGN.md` §1.1), every `KdaRecurrentState`, `LazyMlaSnapshot`, and `PendingBranchSnapshot` is keyed by `PrefixCompatibilityKey { model_id, quant_policy, lora_adapter_set_hash }`. Two concurrent sessions using different LoRA adapters (`lora_A` vs. `lora_B`) share `100%` of the read-only base MoE weights and `SlotPool` expert cache while keeping their KDA recurrent snapshots and MLA latent caches strictly isolated.

### 9.3 Mobile/Edge `1–2.5 GB` Peak Memory Budget (`L106.F` & `L106.G`) on iPhone, iPad, & Android

To preserve `ferrisLM`'s signature capability — **running `edge0-35b` and `edge0-8b` on an iPhone/iPad/Android device in `1–2.5 GB` peak memory** — `L106.F.1`, `L106.G.1`, and `L106.C.2` enforce:

1. **iOS `os_proc_available_memory()` Jetsam Ceiling (`crates/flm-common/src/sys_mem.rs`)**:
   - On `target_os = "ios"` / `visionos`, `probe_host_memory()` calls `os_proc_available_memory()` (`<os/proc.h>`) in addition to `MTLDevice.recommendedMaxWorkingSetSize`, clamping `available_bytes = min(os_proc_available_memory(), recommended_max_working_set_size) - safety_margin` so `plan_with_config` sizes `SlotPool` and `MlaKvArena` strictly beneath the iOS Jetsam hard kill limit (`1.0–2.5 GB`).
2. **`Class S` Admission Uses Active Resident Footprint, Never Full Disk Checkpoint Size**:
   - Unlike Ollama (which compares `19.4 GB` total checkpoint size against RAM/VRAM), `ferrisLM`'s scheduler (`crates/flm-runtime/src/scheduler.rs`) admits `Class S` checkpoints against `B_resident = B_trunk + B_slot_pool + B_mla_kv + B_kda_state + B_scratch` (`~1.1 GB` for `8B`, `~1.8–2.4 GB` for `35B`).
   - During `L106.G.1`'s **3-Stage OOM Step-Down** in `Class S`, Stage 3 dynamically shrinks `SlotPool` hot-expert ring capacity (`target_slots -> min_slots = 2 * top_k_per_token`) and `prefill_chunk_size` (`512 -> 64`) before ever failing a load, while retaining a lightweight `HotExpertLruManifest` (`Vec<(u16, u16)>`, `< 4 KiB`) across `ParkedModel` transitions so re-warming a parked MoE model pre-populates its top hot experts in a single sequential SSD sweep.
3. **Honest `Class S` Telemetry in `GET /api/ps` (`L106.C.2`) & `flm ps` (`L106.H.2`)**:
   - Reports both `size` (total checkpoint size on SSD, e.g. `19.4 GB` for `edge0-35b`) and `size_vram` / `resident_bytes` (actual active memory in RAM/VRAM, e.g. `1.42 GB`), plus `streaming_moe: { execution_class, disk_expert_bytes, slot_pool_bytes, peak_rss_bytes, expert_cache_hit_rate, prerouter_hit_rate, active_lora_adapters }`.

### 9.4 Opt-In Android & Mobile Embedded Serving to Other On-Device Apps & Remote LAN/Tailscale Peers (`Track L106.I`)

Unlike Ollama (which has no native Android/iOS inference engine or embedded mobile server), `ferrisLM` embeds `flm-serve::Server` directly inside `flm-ffi` (`crates/flm-ffi/src/api/embedded_server/mod.rs`) and exposes an **opt-in, configurable toggle** in `app/lib/src/features/settings/presentation/widgets/embedded_server_card.dart`:

1. **Zero-Duplicate-Memory Shared Engine**:
   - When enabled, `start_embedded_server` wraps the app's live `Arc<dyn flm_agent::InferenceBackend>` (`AppServeBackendAdapter`) and `TrajectoryStoreAttachment::Attached`. In-app chat, other Android apps on `127.0.0.1:<port>` (e.g. Termux running `claude`, `codex`, or `ollama`, browser tabs, Obsidian), and remote LAN/Tailscale laptops on `0.0.0.0:<port>` **all share the single resident `SlotPool` (`1–2.5 GB` peak RAM) and `RadixKvCache`**.
2. **Full Reasoning (`<think>`), Tool-Call, & Real Tokenizer Fidelity (`L106.I.1`)**:
   - `AppServeBackendAdapter` delegates `encode`/`decode` to the mounted checkpoint's real `flm_tokenizer::Tokenizer` and forwards `TokenEvent::Reasoning`, `TokenEvent::ToolCall`, and `TokenEvent::Content` (plus `tools` and `tool_choice`) so external clients hitting `/v1/messages`, `/v1/responses`, `/v1/chat/completions`, or `/api/chat` on the phone receive full streaming chain-of-thought and tool calls.
3. **Android Background Survival (`FerrislmForegroundService`), `WifiLock`, & Thermal Guardrails (`L106.I.2`)**:
   - Starting the embedded server on Android promotes `FerrislmForegroundService` (`app/android/app/src/main/kotlin/com/ferrislm/app/service/FerrislmForegroundService.kt`) with a persistent notification and 1-tap `"Stop Server"` action, holds a `PARTIAL_WAKE_LOCK` + low-latency `WifiManager.WifiLock(WIFI_MODE_FULL_LOW_LATENCY)` during active SSE streams so backgrounding `ferrisLM` to use another app (or locking the phone) never freezes generation, and automatically clamps speculative depth to `N = 0` or rejects new remote loads with `503 Service Unavailable` under `THERMAL_STATUS_SEVERE`/`CRITICAL` or low unplugged battery (`< 15%`).

### 9.5 Agent Scripts (`ScheduledPayload::{PythonScript, WorkspaceScript}`), Scheduled Agent Wakeups (`AgentWakeupPrompt`), & `llm.*` / `agent.*` Bindings (`Track L106.J`)

`ferrisLM` distinguishes between **Scheduled Agent Wakeups** (`ScheduledPayload::AgentWakeupPrompt`, which wake an autonomous `AgentSession` turn via `AgentInboxMessage::TimerFired`) and **Agent Scripts** (`ScheduledPayload::PythonScript` and `ScheduledPayload::WorkspaceScript`), executed by three script runners (`ScriptRunner::EmbeddedPython` powered by the sandboxed in-process `monty` interpreter on all 6 platforms, plus desktop `ScriptRunner::SystemPython` and `ScriptRunner::SystemShell` in `crates/flm-chat/src/scripts/runner/mod.rs`) coordinated by `ScriptScheduler` (`crates/flm-chat/src/scripts/scheduler/mod.rs`), Android `FerrislmScheduledScriptWorker` (`WorkManager`), and iOS `ScheduledScriptBackgroundTask` (`BGTaskScheduler`):

1. **Singleton-Safe Headless Wakeups & `LazyBackgroundBackend` (`L106.J.1`)**:
   - In `crates/flm-ffi/src/api/scripts_wakeups.rs`, `init_app_headless` checks `if get_app().is_ok() { return Ok(()); }` so an OS timer wakeup firing while the main UI or `EmbeddedServer` (`FerrislmForegroundService`) is already alive reuses the live `ChatApp` and warm `Class S` `SlotPool` instead of overwriting `set_app` with a noop backend.
   - When waking in a cold headless process (`0` UI), `LazyBackgroundBackend` (`crates/flm-chat/src/app/background_service_budget/mod.rs`) maps **`0` model weight bytes (`<= 4 MiB` overhead)** for pure Python/tool Agent Scripts (`BackgroundWorkloadClass::ZeroWeightPythonOnly`). Only if an Agent Script or `AgentWakeupPrompt` invokes an **Agent / Subagent** (`agent.run(...)`, `agents.spawn(...)`, `tools.spawn_subagent`) or direct **LLM call** (`llm.chat(...)`, `llm.generate(...)`, `llm.embed(...)`) does it either proxy over `flm.sock` / `RemoteBackend` (`0` weight bytes) or lazily mount a compact `Class S` `SlotPool` (`2 * top_k_per_token` slots) within `background_service_ram_limit_mb` and immediately unmap `SlotPool` upon script completion.
2. **Distinct `llm.*` (Model Inference) & `agent.*` / `agents.*` (Autonomous Subagent) Bindings in `monty` Agent Scripts (`L106.J.2`)**:
   - `crates/flm-agent/src/tools/python_bridge/mod.rs` exposes two distinct namespaces inside `monty` Agent Scripts across Android, iOS, Web, and Desktop:
     - **`llm.*` (`llm.chat(...)`, `llm.generate(...)`, `llm.embed(...)`, `llm.models()`)**: Direct in-process model inference (`InferenceBackend::generate`) without spinning up a tool-calling agent loop.
     - **`agent.*` / `agents.*` (`agent.run(...)`, `agents.spawn(...)` -> `SpawnSubagentTool` / `TOOL_NAME_SPAWN_SUBAGENT = "spawn_subagent"`, `agents.consult_advisor(...)` -> `TOOL_NAME_CONSULT_ADVISOR = "consult_advisor"`, `agents.status()` -> `TOOL_NAME_RUNTIME_STATUS = "runtime_status"`)**: Spawns supervised `AsyncTaskKind::Subagent` runs under `SubagentSupervisor` linked to the script's `parent_task_id` and `RamBudgetClass`, alongside `mobile.*` bridges (`mobile.calendar_query`, `mobile.contacts_search`, `mobile.device_location`, `mobile.android_intent`).
   - All `llm.*` calls inside an Agent Script run share `session_id = SessionId("script_<run_id>")` (and `agent.run` / `agents.spawn` children CoW-fork that prefix via `SubagentFork`), preserving `RadixKvCache` (`pre_thinking` KDA recurrent states + `LazyMlaSnapshot`) and `SlotPool` hot experts across multi-step Python `for`/`while` loops.
3. **Ephemeral Scoped `FLM_API_KEY` & Auto-Configured Endpoints for `SystemPython` / `SystemShell` (`L106.J.2`)**:
   - When `ScriptRunner::SystemPython` or `ScriptRunner::SystemShell` spawns a child process (`crates/flm-chat/src/scripts/runner/mod.rs`), `ActiveScriptRunGuard` mints a run-scoped `NamedApiKey` (`flm_sk_script_<run_id>`, revoked on `Drop`) and injects `PATH`, `FLM_SOCKET_PATH`, `FLM_API_KEY`, `OLLAMA_HOST`, `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `ANTHROPIC_BASE_URL`, and `ANTHROPIC_API_KEY` so standard Python SDK scripts (`import ollama`, `import openai`, `import anthropic`, `import requests`) execute seamlessly against the local engine.

### 9.6 Second-Pass Audit at `HEAD`: Ollama (`9db4bdba` `llama_server.go` + `mlxrunner`) & `llama.cpp` Full Parity Closure (`Track L110.I`–`L110.N`)

A second-pass code-level audit of `ollama` (both `9db4bdba~1` `ollamarunner`/`kvcache`/`ml/backend/ggml` and `HEAD` `llm/llama_server.go` + `mlxrunner/`) and `llama.cpp` (`ggml-vulkan`, `ggml-opencl`, `ggml-hexagon`, `ggml-cpu/kleidiai`, `llama.cpp:src/llama-kv-cache.cpp`, `llama.cpp:src/llama-grammar.cpp`, `llama.cpp:src/models/qwen3next.cpp`) identified **6 remaining architectural and systems deltas (`L110.I`–`L110.N`)** required to achieve **100% full parity (and strict superset capability)** when `TODO.md` is completed:

1. **`L110.I` — True Packed `Bf16` / `Fp8E4m3` / `Q8_0` / `Q4_0` `GqaKvCache`, `gqa_ratio` Head-Group KV Sharing, GQA Split-K Decode, & MMQ `dot4I8Packed` FlashAttention (`crates/flm-model/src/modules/gqa/`, `crates/flm-ops/shaders/`)**:
   - Eliminates `Vec<f32>` expansion in `GqaKvCache` (`crates/flm-model/src/modules/gqa/cache.rs:96-148`), wires `gqa_decode_bf16_kernel` / `gqa_decode_fp8_e4m3_kernel` + native `Q8_0` / `Q4_0` block-quantized KV (`PermutedV: false`) into `GqaAttention::record_decode` & `record_prefill`, shares each KV block across all `gqa_ratio` query heads (`8×` lower DRAM reads), and adds Split-K GQA decode + `dot4I8Packed` MMQ FlashAttention.
2. **`L110.J` — Real Neural `MtpDrafter` (`nextn.eh_proj`, `enorm`, `hnorm`, 1-Layer Decoder Block, `shared_head_norm`) Replacing the History/Hash Stub (`crates/flm-engine/src/speculative/drafters.rs`, `crates/flm-model/src/modules/` `mtp/`)**:
   - Replaces the history/hash stub in `crates/flm-engine/src/speculative/drafters.rs:225-254` (`MtpDrafter::draft`) with real checkpoint weight loading and execution for `blk.<N>.nextn.*` / `mtp.*` (`eh_proj`, `enorm`, `hnorm`, 1-layer decoder block, `shared_head_norm`, and shared `lm_head`, matching `llama.cpp:src/models/qwen3next.cpp:628-725`).
3. **`L110.K` — Sampler Chain Reordering (`top_k -> temp -> top_p -> min_p -> grammar`), Speculative Grammar `Rollback(n)`, & Aho-Corasick `thinkingGrammar` (`crates/flm-engine/src/sampling/mod.rs`, `crates/flm-engine/src/constrained/`)**:
   - Reorders `SamplingWorkspace::sample_token_step` (`crates/flm-engine/src/sampling/mod.rs:621-642`) so `penalties -> top_k -> temp -> top_p -> min_p` run **before** grammar filtering (`~4,000×` fewer DFA checks than `157,184` full-vocab masking, with automatic full-vocab fallback if all `top_k` candidates are rejected), adds `ConstraintState::rollback(n)` (`ollama:mlxrunner/xgrammar/xgrammar.go:237-250`), and adds Aho-Corasick `thinkingGrammar` (`ollama:llm/gbnf.go:15-105`) + `grammar_lazy` regex triggers (`llama.cpp:src/llama-grammar.cpp:1403-1443`).
4. **`L110.L` — Zero-Re-Prefill Context Shifting (`build_rope_shift` In-Place GPU RoPE Delta Rotation), Multimodal-Atomic `SameBatch` Guard, Two-Horizon SWA (`swaWindowSize` vs `swaMemorySize`), & Ring-Ordered Decode Mask Permutation (`gatherRingCols`) (`crates/flm-model/src/modules/gqa/cache.rs`, `crates/flm-model/src/modules/mla/cache.rs`, `crates/flm-ops/shaders/` `rope_shift_inplace.wgsl`)**:
   - Rotates surviving cached keys (`64`-dim `k_pe` in `MlaKvCache`) in-place by $R(\theta, -\Delta)$ (`0` transformer forward passes), guards `SameBatch` multimodal vision spans during discard, and adds Two-Horizon SWA + `gatherRingCols` ring-ordered decode mask permutation (`ollama:mlxrunner/cache/rotating.go:106-153, 509-521`).
5. **`L110.M` — Interleaved 4D M-RoPE (`IMROPE` `sector % 3`), YaRN `mscale` + Ramp, Qwen3-VL `DeepStack` Visual Injection, & 3-Phase `Fit -> Alloc -> Commit` Worst-Case Graph / `mmproj` Reservation (`crates/flm-ops/shaders/rope.tmpl.wgsl`, `crates/flm-model/src/arch/qwen/`, `crates/flm-runtime/src/scheduler.rs`)**:
   - Extends `rope.tmpl.wgsl` with 4-section M-RoPE (`[t, h, w, e]`), `IMROPE` modulo-3 interleaving (`sector % 3`), and YaRN `mscale`; injects `deepstack_visual_embeds[layer_idx]` into early decoder layers; and reserves worst-case vision/prefill/decode graphs + `mmproj_bytes + 1 GiB` fit headroom.
6. **`L110.N` — Mobile SoC Hardware Accelerators (Adreno Vulkan `uniform_texel_buffer` L1 Texture Cache, Qualcomm Hexagon HTP `HVX`/`HMX`/VTCM Coprocessor, Arm `SMIDR_EL1` SMCU Thread Cap) & `qwen4_exp` Engram (`PLE` + `HCCount` + `QSA`) (`crates/gpu-compute/`, `crates/graph-device/`, `crates/flm-simd/`, `crates/flm-model/`)**:
   - Binds Adreno 4-bit weights as `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` (`TP/L1` cache), implements Hexagon HTP FastRPC DMA-BUF coprocessor offload (`45–60%` lower power), caps `SME2` worker threads via `detect_num_smcus()` (`SMIDR_EL1`), and implements `qwen4_exp` Engram (`PLE` + `HCCount` + `QSA`).

---

## 10. Unified Speculative Decoding (`DFlash` / `DSpark`, `MTP`, & `PromptLookup`), `Class S` MoE Union Streaming, & Self-Hosted Kernel Optimizations (`Track L120`)

To maximize end-to-end token generation speed across both **resident smaller tiers (`Class R`: `qwen3-4b`, `qwen3-8b`, `gemma-4-e4b`)** and **SSD-streamed frontier MoE tiers (`Class S`: `edge0-8b`, `edge0-35b`)**, `Track L120` unifies a 3-tier speculative drafting hierarchy with `Class S` batched expert-union verification and self-hosted compute/memory optimizations.

### 10.1 Three-Tier Speculative Drafting Hierarchy (`PromptLookup` $\to$ `MTP` $\to$ `DFlash` / `DSpark`)

| Drafter Tier                                                                      | Extra Weight RAM                                                                       | Forward Passes per $B$-Token Draft                             | Target Regime & Pretrained Ecosystem                                                                                                                                                                                                                 |
| :-------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------- | :------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tier 0: Draftless `PromptLookupDrafter` & `NgramSessionCache` (`ngram-mod`)**   | **`0 MB`**                                                                             | **`0` GPU dispatches** ($O(1)$ suffix-automaton / hash lookup) | Universal zero-memory baseline for `Class S` tight-RAM devices (`1–2.5 GB` budget), code editing, JSON schema generation, tool calls, and RAG ($1.8\times-3.0\times$ speedup when prompt/history n-grams match).                                     |
| **Tier 1: Checkpoint-Native `MtpDrafter` (`blk.<N>.nextn.*` / `mtp.*`)**          | **`~150–250 MB`** (4-bit 1-layer decoder sharing target `embed_tokens` & `lm_head`)    | **$D \in \{1, 2\}$ small 1-layer steps**                       | Self-hosted `edge0-35b`, `edge0-8b`, and `qwen3` / `deepseek` checkpoints: minimal VRAM footprint preserves `SlotPool` capacity while delivering `70–85%` acceptance at depth $D = 1$.                                                               |
| **Tier 2: Block-Diffusion `DFlash` & `DSpark` (`draft-dflash` / `draft-dspark`)** | **`~180–350 MB`** (4-to-6 layer transformer sharing target `embed_tokens` & `lm_head`) | **`1` single parallel $M = B$ forward pass** ($B \in [4, 15]$) | Default `Small` / `Standard` resident models (`z-lab/Qwen3-4B-DFlash`, `deepseek-ai/dspark_qwen3_4b_block7` for `qwen3-4b`, `z-lab/Qwen3-8B-DFlash` for `qwen3-8b`, `RedHatAI/gemma-4-31B-it-speculator.dspark`) and scaled-up `16–32 GB` MoE hosts. |

### 10.2 Neural `DFlash` & `DSpark` Architecture (`crates/flm-engine/src/speculative/drafters.rs`, `crates/flm-model/src/modules/mtp/mod.rs`)

1. **Zero-Duplicate-Memory Target Buffer Sharing (`embed_tokens` & `lm_head`)**:
   - A `DFlash` / `DSpark` sidecar never duplicates the vocabulary embedding table or output projection. It binds directly to the target model's already-resident GPU `embed_tokens` and `lm_head` buffers (mirroring `llama.cpp:src/models/dflash.cpp`), keeping a 4-layer Q4/Q8 sidecar under `~250 MB`.
2. **Multi-Layer Target Hidden-State Extraction (`target_layers`) & Feature Fusion Encoder (`fc` + `output_norm_enc`)**:
   - During each target verification pass, the engine captures intermediate activations $[h^{(\ell_1)}, \dots, h^{(\ell_m)}]$ at the layer indices declared in `dflash.target_layers` (`[m * d_model]`), projects them through `inp_g = RMSNorm(fc(concat(h_layers)))`, and injects `Kcur = RoPE(k_norm(wk(inp_g)))` and `Vcur = wv(inp_g)` into the draft KV cache (supporting both dense KV and interleaved sliding-window `iSWA` ring caches, plus degenerate M-RoPE `[n_rot/2, 0, 0, 0]` temporal sections).
3. **Single-Pass Noise-Block Diffusion (`[anchor_token, MASK x (B - 1)]`) & `DFlash2` Dynamic Depthwise Convolutions**:
   - Rather than running $B$ sequential $M = 1$ decode steps (which reads draft weights $B$ times from DRAM), `DFlashDrafter` constructs `[current_token, mask_token_id x (B - 1)]` and executes **one batched $M = B$ forward pass** (`qmm_small_m`), including optional `DFlash2` dynamic grouped depthwise convolutions (`dflash_attn_conv_base/proj`, `dflash_ffn_conv_base/proj`).
4. **DSpark Low-Rank Bilinear Markov Lattice Selector (`dflash_selector_*`) & Confidence Gate (`dflash.conf_min`)**:
   - Pure block diffusion predicts all $B$ mask positions conditionally independently, risking left-to-right token incoherence. `DSpark` resolves this in-graph via a low-rank bilinear transition scorer (`dflash_selector_prev` $\times$ `dflash_selector_next` gated by `dflash_selector_hidden`) over the top-$k$ candidates at each block position $[0..B)$.
   - **Pre-Verification Confidence Truncation (`conf_min`)**: Before dispatching the target model verification pass, `DSpark`'s confidence head evaluates per-position acceptance probability $\hat{p}_j$ and **truncates the drafted block at the first index $j$ where $\hat{p}_j < \tau_{\text{conf}}$**. On high-certainty spans (code, JSON, tool calls), all $B = 7\text{–}15$ tokens are verified in one batch; on high-entropy pivots, the block truncates to $1\text{–}2$ tokens _before_ the target MoE routes them.

### 10.3 Synergy Between Speculative Verification and `Class S` SSD MoE Streaming (`edge0-35b` & `edge0-8b`)

1. **Batched Expert-Union Verification ($|\mathcal{U}\_\ell(N)| \ll K(1 + N)$ Single-Pass SSD Amortization)**:
   - In standard $M = 1$ decode, generating $a$ tokens requires $a$ sequential 40-layer passes and $a$ rounds of cold SSD expert DMA.
   - Under speculative verification of $N$ confidence-gated draft tokens, the target model executes **one batched $M = 1 + N$ forward pass**. Because adjacent tokens in natural language and code share high topical/syntactic locality, the activated expert union $\mathcal{U}_\ell(N) = \bigcup_{j=0}^N \text{TopK}(x_{t+j}^{(\ell)})$ overlaps heavily ($|\mathcal{U}_\ell(N)| \ll K(1 + N)$). Every unique expert in $\mathcal{U}_\ell(N)$ is streamed from SSD **once** and applied across all matching tokens in the batch via `gather_qmm_swiglu.tmpl.wgsl`, cutting SSD I/O volume and layer barriers per accepted token by $2.2\times-3.2\times$.
2. **Draft-Guided Asynchronous `IoPool` Expert Prefetch**:
   - Immediately upon drafting candidate tokens $\hat{y}_{1..N}$, the engine evaluates the lightweight `Prerouter` / `ResidualGateCascade` over the drafted embeddings/hidden states to compute the predicted expert union $\widehat{\mathcal{U}}_\ell(N)$ across upcoming MoE layers and issues coalesced `IoPool` DMA read tickets _while_ earlier layers are still executing.
3. **Confidence-Weighted `StreamMode::SoftMiss` & Shared-Expert Compensation**:
   - For deeper speculative candidate positions $j \ge 2$, any non-resident expert whose routing weight falls below a confidence-scaled threshold $w_{j,m} < \epsilon_{\text{spec}} / \hat{p}_j$ is skipped rather than blocking on SSD repair I/O; its residual routing mass is absorbed by the always-resident shared expert $E_{\text{shared}}(x) \cdot (1 + \alpha_\ell \sum_{m \notin \text{hit}} w_m)$ with variance-preserving scaling $\beta_{\text{hit}}$.
   - All cold slots populated exclusively for speculative positions $j \ge 1$ remain quarantined under `SlotPinClass::SpeculativeTransient` (`crates/flm-engine/src/speculative/ev_controller.rs`) until verification commits $a$ tokens, ensuring rejected tail tokens ($j > a$) never evict hot target experts.
4. **Dual-State Speculative Rollback (`GqaKvCache` / `MlaKvCache` + `KdaRecurrentState` Device Ring)**:
   - On partial acceptance ($a < N$), `GqaKvCache` (`edge0-35b`) and `MlaKvCache` (`edge0-8b`) truncate in $O(1)$ by resetting `seq_len = t + a + 1`. For hybrid linear-attention models (`edge0-8b`, `qwen3.5-9b`), the engine snapshots the `9.0 MiB` `Bf16WithF32Accum` `KdaRecurrentState` before verification and restores the state corresponding to accepted position $a$ via a single device-to-device buffer copy.

### 10.4 In-Tree `DSpark` / `MTP` Sidecar Distillation (`flm train-head --mode dspark|mtp`)

To unlock `DSpark` and `MTP` speculative decoding on `edge0-35b` and `edge0-8b` without waiting for third-party community checkpoints, `crates/flm-train/src/prerouter_trainer.rs` (`flm train-head`) supports on-device and workstation sidecar distillation:

- Extracts multi-layer target hidden states (`target_layers`) and target top-$K$ logit distributions over a local conversation/code corpus,
- Trains a compact 1-layer `MTP` (`~180 MB`) or 2-to-4 layer `DSpark` (`~250 MB`, block size $B = 7$) head with joint forward-KL logit distillation, bilinear Markov transition loss, and binary cross-entropy acceptance confidence loss, exporting a ready-to-mount `.flm` / `.safetensors` sidecar.

### 10.5 Complementary Self-Hosted Inference Optimizations

1. **Packed `Fp8E4m3` / `Q8_0` / `Q4_0` KV Cache & `gqa_ratio` Shared-Memory Broadcast**: Cuts KV cache memory by $50\%\text{–}75\%$ for 32k–128k context windows and broadcasts each KV head across all `gqa_ratio` query heads inside workgroup shared memory (`1×` DRAM read per KV head instead of `8×`).
2. **Fused `Gate + Up + SwiGLU` (`gather_qmm_swiglu.tmpl.wgsl`) & `W4A8` Integer Dot Products (`dot4I8Packed` / `SDOT`)**: Eliminates intermediate MLP activation buffers and accelerates `M = 1..16` decode/verify matmuls using hardware integer dot-product instructions.
3. **Pre-Grammar Sampler Ordering (`penalties -> top_k -> temp -> top_p -> min_p -> grammar`) & `ConstraintState::rollback(n)`**: Masks only the surviving $\le 40$ candidate tokens against structured output grammars and rolls back grammar pushdown automata in $O(1)$ when speculative draft tokens are rejected.

---

## 11. 2026 Frontier Model Architectures, Parallel `flm-get` Discovery, & `SmartTierScheduler` Pre-Agent Triage

### 11.1 2026 Trending HuggingFace Architecture Support (`crates/flm-model`)

A live audit of trending 2026 HuggingFace checkpoints (`deepseek-ai/DeepSeek-V4-Flash`, `deepseek-ai/DeepSeek-V4.1-Flash`, `deepseek-ai/DeepSeek-V3.2`, `zai-org/GLM-5.3`, `zai-org/GLM-5.3-Flash`, `XiaomiMiMo/MiMo-V2.6-Flash-RL`, `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, `google/gemma-4-E2B`, `openbmb/MiniCPM5-2B`) alongside `llama.cpp` and `ollama` established full config and adapter coverage across four architectural patterns:

1. **Nested `text_config` MLA + Dynamic Sparse Attention (`DSA`) + Engram (`DeepSeek-V4` / `V4.1-Flash`, `DeepSeek-V3.2`, `GLM-5.3` / `GLM-5.3-Flash`)**:
   - `DeepSeekArch` (`crates/flm-model/src/arch/deepseek/adapter.rs`) detects `DeepseekV32ForCausalLM`, `DeepseekV4ForCausalLM`, `DeepseekV41ForCausalLM`, `DeepseekOCRForCausalLM`, `GlmMoeDsaForCausalLM` (`glm_moe_dsa`), and `Glm5NextForConditionalGeneration` (`glm5_next`), unwrapping nested `text_config` blocks automatically when composite VLM/omni wrappers are present and preserving DSA indexer fields (`index_n_heads`, `index_head_dim`, `index_topk`) and Engram n-gram metadata.
2. **Hybrid Sliding-Window + Full Attention MoE (`XiaomiMiMo/MiMo-V2.6-Flash-RL` & `Prism-Hadamard-Qwen3.5`)**:
   - `Qwen35MoeArch` and `Qwen3Arch` (`crates/flm-model/src/arch/qwen/adapter.rs`) recognize `MiMoV2ForCausalLM` (`mimo_v2`), `prism_hadamard_qwen35`, and `qwen2_5_vl`, supporting `layernorm_epsilon` fallbacks and hybrid SWA layer patterns (`hybrid_layer_pattern`, `swa_num_attention_heads`, `swa_num_key_value_heads`, `swa_head_dim`, `swa_rope_theta`, `swa_qk_Nope_head_dim`).
3. **Per-Layer Embeddings (`PLE`) & Dual-RoPE (`google/gemma-4-31B-it`, `gemma-4-E4B`, `gemma-4-E2B`)**:
   - `Gemma4Arch` (`crates/flm-model/src/lib.rs`) supports both dense (`31B`) and mobile edge (`E2B` / `E4B`) checkpoints with per-layer input projections (`hidden_size_per_layer_input`) and interleaved sliding/full attention layers.

### 11.2 Worst-Case `flm-get` Latency Elimination & End-to-End Surface Wiring (`crates/flm-get`, `flm-serve`, `flm-ffi`, `flm-cli`, `app`)

1. **Concurrent `MultimodalAny` Hub Fan-Out (`crates/flm-get/src/client/mod.rs`)**:
   - Previously, `HubModalityFilter::MultimodalAny` queried `image-text-to-text`, `audio-text-to-text`, `video-text-to-text`, and `any-to-any` sequentially (`4x` worst-case timeout accumulation). `HubClient::search_models` now dispatches all 4 pipeline queries concurrently via `futures::future::join_all` with bounded per-pipeline fetch limits (`query.limit.clamp(10, 25)`) and partial-failure resilience (succeeding as long as at least one pipeline responds).
2. **Packed 4-Bit `U32` Safetensors Parameter Count Correction & Non-LLM Pipeline Filtering (`crates/flm-get/src/search.rs`)**:
   - Community 4-bit AWQ/GPTQ/compressed-tensors checkpoints store 8 INT4 weights per `U32` word, causing HuggingFace `safetensors.total` to under-report parameter count by `8x`. `extract_parameter_count` cross-checks `safetensors.total` against `extract_param_count_from_name(model_id)` and prefers the model-name scale whenever `safetensors.total < named_p / 2`.
   - Non-generative pipelines (`text-classification`, `token-classification`, `sentence-similarity`, `feature-extraction`, `text-to-image`, `automatic-speech-recognition`, `object-detection`) and `*ForSequenceClassification` / `*DiffusionPipeline` architectures are immediately classified as `FlmCompatibilityVerdict::Unsupported`.
3. **Unified `flm-get` Wiring Across All Frontends**:
   - **CLI (`crates/flm-cli`)**: `flm search`, `flm models search`, and `flm pull` (`flm download-hub` alias).
   - **HTTP Server (`crates/flm-serve`)**: `GET /v1/flm/hub/search` (`handle_hub_search`) exposing live Hub search with offline `PinnedModelCatalog::official_models()` fallback.
   - **Flutter UI (`app/`) & FFI (`crates/flm-ffi`)**: `FrbBackendService` bridges `searchHuggingfaceHub` directly to `flm_get::HubClient`, while `RemoteBackendService` queries `GET /v1/flm/hub/search` and parses results via `BackendServiceHubSearch.parseHubSearchJson`.

### 11.3 Small-Model Pre-Agent Triage (`SmartTierScheduler`) & LCP Batch Prefill Coalescing (`crates/flm-chat`)

Rather than blindly waking a `35B` `Class S` MoE model (`~1.8 GB` active `SlotPool` working set) or paying cloud API latency for every greeting or single-step tool check, `SmartTierScheduler` (`crates/flm-chat/src/app/mod.rs`) implements a 5-tier hierarchy (`Tiny -> Small -> Large -> SmallCloud -> LargeCloud`):

- **Pre-Agent Triage by `Tier::Tiny`**: A resident `0.5B–2B` model (`qwen3.5-0.8b`, `gemma-4-e2b`) evaluates incoming requests in `< 50 ms` and emits a structured `TriageDecision`:
  - `DirectReply { response }`: answers trivial turns directly (`0` heavy model wakeups).
  - `ContinueWithTools { tool_names, plan }`: executes deterministic read-only tool calls on `Tiny`/`Small`.
  - `RouteToTier { target_tier, complexity, reason }`: escalates complex coding, math, or multi-file reasoning to `Large` or `LargeCloud`, with automatic repair retry (`build_triage_retry_repair_prompt`) if the tiny model emits malformed JSON.
- **Active-Prefill Coalescing & Longest Common Prefix (`LCP`) Ordering**: When `in_flight_agent_count > 0` already holds `Small` or `Large` hot in `SlotPool`, `SmartTierScheduler` coalesces incoming turns onto the active tier (`coalesced_with_in_flight = true`) and sorts batched prefill requests by shared token prefix (`plan_coalesced_prefill_order`) so `RadixKvCache` (`pre_thinking` KDA + `LazyMlaSnapshot`) maximizes prefix reuse across concurrent subagents.
