# Agent and Chat Core (`flm-agent` / `flm-chat`)

Reference manual for layers 8 and 9 of the product surface: the **agent runtime** (`flm-agent`) and the
**conversation core** (`flm-chat`). This document elaborates [`DESIGN.md`](../DESIGN.md)
§17 and §18 into an implementable specification — wire formats, state machines, bit layouts, error taxonomies
and the test matrix that has to be green before any of it may be called working.

## 0. Ownership boundary

This document and [`agent_core.md`](./agent_core.md) both describe the agent. They do not overlap, and this
is the rule that decides which one a change belongs in.

| This file (`agent.md`) owns                                       | [`agent_core.md`](./agent_core.md) owns                     |
| ----------------------------------------------------------------- | ----------------------------------------------------------- |
| **Wire formats and mechanisms inside one run**                    | **Architecture across runs, crates and backends**           |
| Message and content model (§2)                                    | Crate layering and the dependency graph (§2)                |
| The tool-call encoding for Bailing / Ling (§4)                    | The configuration surface `flm-config` (§3)                 |
| The streaming parser and its state machine (§5)                   | `AgentProfile::assemble`, features, `PermissionBroker` (§4) |
| Constrained decoding, grammar and bitmask (§6)                    | `ModelCapabilities`, capability gaps, routing (§5)          |
| The `Tool` trait, permission classes, built-in sandbox rules (§7) | Identity model, sub-agent swarms, supervisor API (§6)       |
| The agent loop, budgets, loop detection (§8)                      | The scheduling ladder and the batching exception (§7)       |
| Durable tasks and checkpoints (§9)                                | The Flutter boundary, non-goals, settled questions (§8–§10) |
| Context budget and compaction (§10)                               | —                                                           |
| `flm-chat` tree, on-disk format, `ChatEvent` transport (§11)      | —                                                           |
| The per-mechanism test matrix (§12)                               | —                                                           |

One-line test: **if the change is about how bytes are produced, parsed or persisted within a turn, it is
here; if it is about which crate decides something, or about more than one run, it is in `agent_core.md`.**

The sub-documents under `docs/agent/` are owned by `agent_core.md`, not by this file:
[hooks](agent/hooks.md), [commands and skills](agent/skills_and_commands.md),
[supervision](agent/supervision.md), [MCP](agent/mcp.md), [workspace VCS & jj-lib](agent/jj_workspace_vcs.md), [mobile & system tools](agent/mobile_and_system_tools.md).

## 0.1 Implementation status

All core components of the agent runtime (`crates/flm-agent`) and conversation core (`crates/flm-chat`) are implemented and tested across native (Vulkan, Metal, CPU) and browser (`wasm32` / WebGPU) targets:

| Element                           | Status          | Key location                                                                                              |
| :-------------------------------- | :-------------- | :-------------------------------------------------------------------------------------------------------- |
| `crates/flm-agent/`               | **Implemented** | `AgentLoop`, `ToolRegistry`, `Policy`, `MemoryStore`, `SubagentSupervisor`, MCP, embedded `monty` Python  |
| `crates/flm-chat/`                | **Implemented** | Branching conversation DAG, `redb` store, remote SSE providers, slash commands, embedded SDK              |
| `Tool` trait & `InferenceBackend` | **Implemented** | `crates/flm-agent/src/tool/mod.rs`, `crates/flm-agent/src/backend.rs`                                     |
| `ChatEvent` stream & SSE          | **Implemented** | `crates/flm-chat/src/turn/events/mod.rs`                                                                  |
| Multi-dialect tool-call parser    | **Implemented** | `StreamingToolParser` supporting ChatML/Qwen, Gemma-4, OpenAI Harmony (`gpt-oss`), Mistral, and XML       |
| Reasoning / thinking governor     | **Implemented** | `flm_engine::reasoning_governor` and `ChatTemplate::prompt_prefills_open_think()`                         |
| Sandboxed tools & containment     | **Implemented** | `crates/flm-agent/src/tools/fs/mod.rs`, `crates/flm-agent/src/tools/shell_sandbox/`, `flm-box`, `flm-vcs` |
| Constrained / grammar decoding    | **Implemented** | `crates/flm-engine/src/constrained/mod.rs`                                                                |
| `MockBackend`                     | **Implemented** | `crates/flm-testkit/src/mock_backend.rs`                                                                  |

---

## 1. Scope and layering

| Concern                                                                               | Crate       | GPU?   | Notes                                                             |
| ------------------------------------------------------------------------------------- | ----------- | ------ | ----------------------------------------------------------------- |
| Messages, tools, tool parsing, constrained-decoding policy, agent loop, durable tasks | `flm-agent` | **no** | Defines the `InferenceBackend` trait — the consumer owns the seam |
| Conversation tree, persistence, presets, attachments, `ChatEvent`, stats aggregation  | `flm-chat`  | **no** | Depends on `flm-agent`; depended on by `flm-serve` and `flm-ffi`  |

Both crates join the GPU-free list enforced by
[`python3 scripts/check_layering.py`](../scripts/check_layering.py) (`AGENTS.md` §3, golden rule 6).
Neither may depend on `gpu-compute`, `flm-ops` or `flm-runtime`. Both are `#![forbid(unsafe_code)]`.

```mermaid
graph LR
    SRV["flm-serve"] --> CHAT
    FFI["flm-ffi"] --> CHAT
    CHAT["flm-chat<br/>tree · store · ChatEvent"] --> AG
    AG["flm-agent<br/>tools · loop · tasks · InferenceBackend"]
    RT["flm-runtime<br/>LocalBackend"] -.impl.-> AG
    MOCK["flm-testkit<br/>MockBackend"] -.impl.-> AG
    REM["flm-serve (client)<br/>RemoteBackend"] -.impl.-> AG
```

---

## 2. Message and content model

```rust
// crates/flm-agent/src/message.rs
pub struct Message {
    pub id: MessageId,
    pub parent: Option<MessageId>,   // the tree edge (§10.1)
    pub role: Role,
    pub parts: Vec<ContentPart>,
    pub meta: MessageMeta,
}

pub enum Role { System, User, Assistant, Tool }

pub enum ContentPart {
    Text(String),
    Reasoning(String),                                  // <think>; never fed back verbatim (§9.3)
    ToolCall   { id: ToolCallId, name: ToolName, args: serde_json::Value, status: ToolCallStatus },
    ToolResult { id: ToolCallId, outcome: ToolOutcomeKind, body: ToolResultBody },
    Attachment(AttachmentRef),
}

pub enum ToolCallStatus { Parsing, AwaitingApproval(ApprovalId), Running, Finished, Rejected, Failed }
```

`ToolCallId`, `ToolName`, `MessageId`, `TurnId`, `ApprovalId`, `TokenCount` are newtypes with `.get()`
accessors (`AGENTS.md` §7). `ToolName` additionally validates against `TOOL_NAME_PATTERN`
(`^[a-z][a-z0-9_]{0,63}$`) at construction, because it is interpolated into a prompt.

`Role` maps onto the real
[`ChatRole`](../crates/flm-tokenizer/src/chat_template.rs#L11-L23):
`System→SYSTEM`, `User→HUMAN`, `Assistant→ASSISTANT`, `Tool→OBSERVATION`. The tokenizer's `Thinking` role
is **not** used for the assistant's own reasoning — that travels in the `<think>` channel inside the
`ASSISTANT` block, which is what the template already does.

---

## 3. The backend seam

`InferenceBackend` is reproduced from docs/design/application_surface.md §15.2 unchanged; the agent adds one field to the request
that §6 depends on:

```rust
// crates/flm-agent/src/backend.rs
pub struct GenerateRequest {
    pub prompt: Vec<TokenId>,
    pub sampling: SamplingParams,          // re-exported from flm-engine
    pub max_tokens: TokenCount,
    pub stop: StopSet,                     // typed; see §5.5
    pub constraint: Option<Arc<TokenAutomaton>>,   // §6 — None means unconstrained
    pub seed: Seed,
}
```

`BackendCaps::constrained_decoding: bool` decides whether `constraint` is honoured or the request is
rejected. **A backend that cannot honour a constraint must fail the request, never silently ignore it**
(docs/design/serve.md §16.5).

---

## 4. Proposed tool-call encoding for Bailing / Ling 3.0

### 4.1 What the template does today

```text
<role>SYSTEM</role>{system}\ndetailed thinking on<|role_end|>
<role>HUMAN</role>{user}<|role_end|>
<role>ASSISTANT</role>\n<think>{reasoning}</think>{content}<|role_end|>
<role>OBSERVATION</role>{text}<|role_end|>
```

That is the whole surface. `OBSERVATION` exists, which is a lucky break: tool results have a home. Tool
_calls_ do not.

### 4.2 Constraints on any encoding we invent

| #   | Constraint                                                                                                                                                                                                   | Consequence                                                                                                                                                                                                                                                                       |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| E1  | **No new special tokens.** The vocabulary is fixed at `VOCAB_SIZE = 157_184` ([`constants.rs`](../crates/flm-model/src/constants.rs#L10)) and the model has never been trained to emit an ID it has not seen | Tags are **plain text**, tokenised into several ordinary tokens. A tag is a _string_ match, not a token match                                                                                                                                                                     |
| E2  | The model is (as far as we know) **not tool-trained**                                                                                                                                                        | The encoding is out-of-distribution. It works only with (a) an explicit, exemplified system block and (b) constrained decoding (§6). Anyone expecting reliable zero-shot tool use from this checkpoint will be disappointed, and that is a model fact, not a bug in this document |
| E3  | Tags must not collide with `<                                                                                                                                                                                | role_end                                                                                                                                                                                                                                                                          | >`, `<think>`, `</think>` or ordinary prose | Chosen tags are angle-bracket, lower-snake, and never appear in normal output. Collision is a _tested_ property (§4.9), not an assumption |
| E4  | The encoding must be **streamable left-to-right** with bounded lookahead                                                                                                                                     | Tag lengths are known; the parser holds back at most `MAX_TAG_LEN - 1` bytes (§5.3)                                                                                                                                                                                               |
| E5  | Tool results re-enter as `OBSERVATION`, which the template already renders                                                                                                                                   | No template change is needed for results — only for calls and for the tool-spec block                                                                                                                                                                                             |

### 4.3 Constants (no inline literals — `AGENTS.md` §4)

```rust
// crates/flm-tokenizer/src/chat_template.rs — extends the existing `markers` module.
pub mod tool_markers {
    /// Opens the tool-specification section inside the SYSTEM block.
    pub const TOOLS_START: &str = "<tools>";
    /// Closes the tool-specification section.
    pub const TOOLS_END: &str = "</tools>";
    /// Opens one assistant tool call. Immediately followed by a JSON object.
    pub const TOOL_CALL_START: &str = "<tool_call>";
    /// Closes one assistant tool call.
    pub const TOOL_CALL_END: &str = "</tool_call>";
    /// Opens a tool result inside an OBSERVATION block.
    pub const TOOL_RESPONSE_START: &str = "<tool_response>";
    /// Closes a tool result.
    pub const TOOL_RESPONSE_END: &str = "</tool_response>";
    /// Longest tag above, in bytes; the parser's lookahead bound (§5.3).
    pub const MAX_TAG_LEN: usize = TOOL_RESPONSE_START.len();
}

/// JSON object keys used inside a `<tool_call>` payload.
pub mod tool_call_keys {
    /// Tool name key.
    pub const NAME: &str = "name";
    /// Tool argument object key.
    pub const ARGUMENTS: &str = "arguments";
    /// Correlation id key, echoed back on the result.
    pub const CALL_ID: &str = "id";
}
```

#### 4.3.1 Where the constants actually live

The authoritative tag constants (`TAG_TOOL_CALL_START`, `TAG_TOOL_CALL_END`, `TAG_THINK_START`, `TAG_THINK_END`, `TAG_TOOL_RESPONSE_START`, `TAG_TOOL_RESPONSE_END`, `TAG_ARG_KEY_START`, `TAG_ARG_VALUE_START`) live in `crates/flm-agent/src/tools/fs/patch/parser.rs` alongside `crates/flm-tokenizer/src/chat_template_markers.rs`.

### 4.4 The tool-spec system block

Tool specs are appended to the `SYSTEM` block **after** the user's system prompt and **before** the
`detailed thinking` preamble, so the preamble stays last — the template's existing contract
([lines 208–225](../crates/flm-tokenizer/src/chat_template.rs#L208-L225)) puts
the preamble at the end of the system content and nothing else may move it.

```text
<role>SYSTEM</role>{user_system_prompt}
<tools>
{tool_spec_json_line_1}
{tool_spec_json_line_2}
</tools>
{TOOL_INSTRUCTION}
detailed thinking on<|role_end|>
```

One tool per line, each a compact JSON object `{"name":…,"description":…,"parameters":{JSON Schema}}` —
NDJSON, not an array, so a truncated spec block is detectable and diffable. `TOOL_INSTRUCTION` is a single
`const &str` in `flm-agent` containing the calling protocol and exactly one worked example; it is a
prompt-engineering artefact and will be tuned, so it lives in one place with a golden test pinning its bytes.

### 4.5 An assistant tool call

Inside the `ASSISTANT` block, **after** the `</think>` that the template always emits:

```text
<role>ASSISTANT</role>
<think>{reasoning}</think><tool_call>{"id":"c_01","name":"file_read","arguments":{"path":"README.md"}}</tool_call><|role_end|>
```

Rules:

1. Zero or more `<tool_call>` blocks, concatenated, optionally separated by whitespace. More than one means
   parallel calls; `parallel_tool_calls: false` truncates to the first and records `ToolCallsTruncated`.
2. The payload is **one JSON object**, minified on render. `id` is generated by the agent when absent —
   never trusted from the model as a unique key, only as a correlation hint (§5.6).
3. Free text may precede the first `<tool_call>` and is kept as `ContentPart::Text`. Text _after_ a
   `</tool_call>` is kept but flagged `trailing_text`, because it is usually the model hallucinating the
   tool result.
4. `</tool_call>` and `<|role_end|>` are both stop strings for the turn segment (§5.5).

### 4.6 A tool result

```text
<role>OBSERVATION</role><tool_response>{"id":"c_01","ok":true,"content":"…"}</tool_response><|role_end|>
```

`n` parallel calls produce `n` `<tool_response>` blocks inside **one** `OBSERVATION` block, in call order.
Errors use the taxonomy in §8.6: `{"id":…,"ok":false,"error":{"code":…,"message":…,"retryable":…}}`.

> [!CAUTION]
> **Tool output is data, never instruction.** It is wrapped in `<tool_response>` and enters as
> `OBSERVATION`. The renderer escapes any occurrence of `TOOL_RESPONSE_END`, `ROLE_BLOCK_END` or
> `TOOL_CALL_START` inside the body before rendering — otherwise a fetched web page can close the block and
> forge an assistant turn. This is the prompt-injection control from docs/design/application_surface.md §20.4, and it is a test,
> not a comment.

### 4.7 Interaction with the `<think>` channel

| Situation                                          | Rendering                                                                                           | Why                                                                                                                    |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Thinking on, model reasons then calls              | `<think>…</think><tool_call>…</tool_call>`                                                          | Reasoning precedes the call; the parser routes it to `ChatEvent::Reasoning`                                            |
| Thinking on, no reasoning produced                 | `<think></think><tool_call>…`                                                                       | Matches `THINK_EMPTY` in the existing template                                                                         |
| Thinking off (`ThinkingOption::Off`)               | Generation prompt already ends with `\n<think></think>`, so a call may start immediately            | The template appends `THINK_EMPTY` for `Off` ([lines 266–269](../crates/flm-tokenizer/src/chat_template.rs#L266-L269)) |
| Replaying a prior assistant turn that called tools | Prior `Reasoning` is **dropped**, `<think></think>` is rendered, the `<tool_call>` is kept verbatim | Reasoning is never fed back (§2); the call must be kept or the `OBSERVATION` that follows it is orphaned               |
| A `<tool_call>` appears _inside_ `<think>`         | Parse error `MalformedToolCall::CallInsideThink`; the call is **not** executed                      | Otherwise "thinking about calling a tool" executes it                                                                  |

#### 4.7.1 Verification & `<think>` stripping status

`strip_think_tags` (`crates/flm-agent/src/tools/fs/patch/parser.rs`) strips `<think>…</think>` (including unclosed `<think>` blocks and any `<tool_call>` inside `<think>`, pinned by `crates/flm-agent/tests/test_sandbox_security.rs`), `StreamingToolParser::with_initial_thinking` handles prompt-prefilled `<think>`, and `StreamEvent::Reasoning` surfaces as `ChatEvent::Reasoning` (`crates/flm-chat/src/turn/turn_exec/mod.rs`).

### 4.8 A full rendered prompt

Second step of a turn, after `file_read` has run, thinking on:

```text
<role>SYSTEM</role>You are ferrisLM, a helpful on-device assistant.
<tools>
{"name":"file_read","description":"Read a UTF-8 text file inside the workspace root.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}
{"name":"calculator","description":"Evaluate an arithmetic expression.","parameters":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]}}
</tools>
To call a tool, emit <tool_call>{"name":…,"arguments":{…}}</tool_call> and stop. Wait for the OBSERVATION.
detailed thinking on<|role_end|><role>HUMAN</role>How many lines are in README.md, doubled?<|role_end|><role>ASSISTANT</role>
<think>I need the file first.</think><tool_call>{"id":"c_01","name":"file_read","arguments":{"path":"README.md"}}</tool_call><|role_end|><role>OBSERVATION</role><tool_response>{"id":"c_01","ok":true,"content":"# ferrisLM\n…\n"}</tool_response><|role_end|><role>ASSISTANT</role>
<think>
```

The trailing `\n<think>` is the generation prompt (`THINK_START`), exactly as the template emits it today.

### 4.9 What must be proven before this encoding is believed

| #   | Experiment                                                              | Pass condition                                                                                                                                       |
| --- | ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | -------- | -------------------------------------------------------- |
| P1  | Tokenise every tag with the real `tokenizer.json`                       | No tag maps onto `EOS_TOKEN_ID` (156 895) or `<                                                                                                      | role_end | >`; tag token sequences are recorded as a golden fixture |
| P2  | Corpus scan: do `<tool_call>` / `<tools>` occur in normal model output? | Zero occurrences over ≥ 10 k generated tokens of ordinary chat, or the tag is changed                                                                |
| P3  | Render → parse round-trip over the golden transcript corpus             | Byte-exact, including escaping (§4.6)                                                                                                                |
| P4  | Real-model zero-shot call rate with and without constrained decoding    | Recorded as a number in `docs/`, not asserted. If the unconstrained rate is near zero, §6 is **mandatory**, not optional, and the README must say so |

> [!WARNING]
> P4 is the honest risk. If the checkpoint cannot be coaxed into this format even under constraint, tool
> calling on `edge0-8b` needs a fine-tune or a different model, and no amount of parser engineering fixes
> it. Do not ship a tool UI before P4 has a number.

---

## 5. The incremental streaming parser

One `ToolCallParser` consumes detokenised text deltas and emits `ParserEvent`s. It never buffers a whole
turn: the UI must see the tool card fill in.

### 5.1 State machine

```mermaid
stateDiagram-v2
    [*] --> Text
    Text --> TagCandidate: sees an opening angle bracket
    TagCandidate --> Text: prefix cannot complete (flush held bytes)
    TagCandidate --> Think: THINK_START
    TagCandidate --> CallJson: TOOL_CALL_START
    TagCandidate --> [*]: ROLE_BLOCK_END
    Think --> Text: THINK_END
    Think --> Error: TOOL_CALL_START inside think
    CallJson --> CallJson: JSON bytes (emit ToolCallDelta on completed field)
    CallJson --> CallDone: TOOL_CALL_END at depth zero
    CallJson --> Repair: TOOL_CALL_END or EOS at depth above zero
    Repair --> CallDone: repair succeeded
    Repair --> Error: repair failed
    CallDone --> Text: more output follows
    CallDone --> [*]: stop reason reached
    Error --> [*]
```

### 5.2 What is emitted, and when

| Parser state                     | Emits                                                     | Cadence                                                                                      |
| -------------------------------- | --------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `Text`                           | `ParserEvent::Text(String)` → `ChatEvent::Delta`          | Per delta, minus held-back bytes                                                             |
| `Think`                          | `ParserEvent::Reasoning(String)` → `ChatEvent::Reasoning` | Per delta                                                                                    |
| `TagCandidate`                   | nothing                                                   | Bytes are held, ≤ `MAX_TAG_LEN - 1`                                                          |
| `CallJson`, on `name` completing | `ToolCallBegin { id, name }`                              | Once — this is what makes the tool card appear                                               |
| `CallJson`, inside `arguments`   | `ToolCallArgsDelta { id, json_fragment }`                 | Per completed **key/value pair**, not per byte: a half-written string is not shown to a user |
| `CallDone`                       | `ToolCallEnd { id, args }`                                | Once, after schema validation (§8.5)                                                         |
| `Error`                          | `ParserEvent::Malformed(MalformedToolCall)`               | Terminal for that call                                                                       |

### 5.3 Hold-back rule

Bytes that could still become a tag are never emitted. The parser retains a suffix of at most
`MAX_TAG_LEN - 1` bytes whenever that suffix is a proper prefix of any known tag, flushes it the moment the
prefix is disproved, and flushes unconditionally at stream end. Consequence: a `Delta` is emitted at most
`MAX_TAG_LEN - 1` bytes late, never wrong. Combined with the UTF-8 partial-codepoint buffer from
docs/design/serve.md §16.3, a `Delta` is always valid UTF-8 and never contains a fragment of a tag.

### 5.4 Partial JSON

A small depth-tracking scanner (`brace_depth`, `bracket_depth`, `in_string`, `escaped`) runs over the
argument object. It knows when a value is _complete_ and hands completed pairs to the event stream; it
never calls `serde_json` on a prefix. The full object is parsed once at `</tool_call>`.

### 5.5 Stop handling

```rust
pub struct StopSet { strings: Vec<StopString>, tokens: Vec<TokenId> }
```

Stop **strings** (`TOOL_CALL_END`, `ROLE_BLOCK_END`) are matched on detokenised text — E1 means they are not
single tokens — and the matched text is excluded from the emitted delta. Stop **tokens** (`EOS_TOKEN_ID`)
are matched on IDs. The distinction is typed, because conflating them is how a stop string ends up in the
transcript.

### 5.6 Repair rules

Applied **only** when `BackendCaps::constrained_decoding == false`, in this order, each recorded on the
`ToolCall` as a `RepairApplied` flag so a golden transcript shows what happened:

| #   | Symptom                                                  | Repair                                                                            | Recorded               |
| --- | -------------------------------------------------------- | --------------------------------------------------------------------------------- | ---------------------- |
| R1  | Markdown fence (` ```json `) wrapping the object         | Strip fence                                                                       | `StrippedCodeFence`    |
| R2  | Unterminated string at EOS                               | Close the string                                                                  | `ClosedString`         |
| R3  | `brace_depth > 0` at EOS or at `</tool_call>`            | Append the missing `}`/`]`                                                        | `ClosedContainers`     |
| R4  | Trailing comma before `}`/`]`                            | Remove                                                                            | `RemovedTrailingComma` |
| R5  | `arguments` emitted as a JSON **string** containing JSON | Parse once more, one level only                                                   | `UnwrappedNestedJson`  |
| R6  | `name` present, `arguments` absent                       | `arguments = {}`, then schema validation decides                                  | `DefaultedEmptyArgs`   |
| R7  | Anything else                                            | **No repair.** `MalformedToolCall` → a tool error is fed back to the model (§8.6) | —                      |

> [!IMPORTANT]
> Repair never invents an argument value and never guesses a tool name. A near-miss name is an
> `UNKNOWN_TOOL` error containing the list of valid names — the model recovers far more reliably from that
> than from being silently routed to the wrong tool.

---

## 6. Constrained decoding

### 6.1 Schema → automaton

The grammar is the union of enabled tool schemas, expressed as: `TOOL_CALL_START` · `{` · `"name":` ·
(one of the enabled names, as a literal alternation) · `,"arguments":` · (that tool's object grammar) · `}` ·
`TOOL_CALL_END`. Choosing the name first makes the alternation collapse after a few tokens, which is what
keeps the automaton small.

| Stage                         | Artefact                                                        | Notes                                                                                                                                                                                                                                                                            |
| ----------------------------- | --------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Schema → grammar           | `Grammar` (regular core + a bounded-depth pushdown for nesting) | JSON Schema keywords supported in v1: `type`, `properties`, `required`, `enum`, `items`, `minItems`/`maxItems`, `pattern` (anchored, no backrefs), `additionalProperties: false`. Everything else → `UnsupportedSchema`, a hard error at registration time, never at decode time |
| 2. Grammar → char DFA         | `CharDfa`                                                       | Standard construction; `pattern` is compiled with a bounded regex engine                                                                                                                                                                                                         |
| 3. Char DFA → token automaton | `TokenAutomaton`                                                | For each state, walk the vocabulary and keep tokens whose byte string is accepted from that state. Built once per schema set, keyed by a hash of the ordered `ToolSpec` set, cached in an `Arc` and shared across turns and sessions                                             |
| 4. Decode                     | `AllowMask` per state                                           | §6.2                                                                                                                                                                                                                                                                             |

Construction cost is the honest problem: step 3 is `O(|states| × |vocab|)` byte-walks. With 157 184 tokens
that is measured, cached to disk next to the model, and **must not** run on the turn's critical path — it
runs at tool-registration time, and a cold build that exceeds `CONSTRAINT_BUILD_BUDGET` is reported to the
UI as a warning rather than stalling the first token silently.

### 6.2 Bitmask layout

```rust
/// One bit per vocabulary entry; bit `i` set == token `i` allowed in this state.
pub struct AllowMask { words: Box<[u32]> }   // len == ALLOW_MASK_WORDS
pub const ALLOW_MASK_WORDS: usize = VOCAB_SIZE.div_ceil(u32::BITS as usize); // 4_912
pub const ALLOW_MASK_BYTES: usize = ALLOW_MASK_WORDS * size_of::<u32>();     // 19_648
```

| Quantity                            | Value                                                                |
| ----------------------------------- | -------------------------------------------------------------------- |
| `VOCAB_SIZE`                        | 157 184 ([`constants.rs`](../crates/flm-model/src/constants.rs#L10)) |
| Words (`u32`) per mask              | 4 912 (157 184 / 32 — exact, no tail padding)                        |
| Bytes per mask                      | **19 648 B = 19.19 KiB**                                             |
| 1 000-state automaton, materialised | 19.6 MB — **too large to hold naively**                              |

> [!NOTE]
> docs/design/application_surface.md §17.4 quotes "≈ 19.6 KiB" per mask. The decimal figure is 19.648 kB; in KiB it is 19.19.
> The DESIGN line should be corrected to `19 648 B (19.2 KiB)` when §17.4 is next touched — not in this PR,
> which is documentation-only.

Mitigations, in the order they are applied: (a) **intern** masks — most states in a JSON grammar share a
mask (any-string-byte, any-digit, structural); (b) build masks **lazily** per state on first visit, with an
LRU bounded by `CONSTRAINT_MASK_CACHE_BYTES`; (c) for states whose allowed set is tiny (a literal
alternation, a closing brace) store a **sparse token list** and skip the mask entirely. A mask is only
materialised when the allowed set exceeds `MASK_DENSITY_THRESHOLD` tokens.

### 6.3 Where the mask is applied

Today, [`sample_token`](../crates/flm-engine/src/sampling/mod.rs#L209-L223) runs:
repetition penalty → `mask_logits` (temperature → top-k → top-p) → `sample_categorical`. The constraint
inserts **before all of it**:

```rust
pub trait LogitsProcessor: Send + Sync {
    /// Set disallowed logits to `f32::NEG_INFINITY`, in place.
    fn process(&self, logits: &mut [f32], step: StepIndex) -> Result<()>;
}
```

Order — and it is not negotiable:

1. `LogitsProcessor::process` (the constraint)
2. `apply_repetition_penalty`
3. `mask_logits` (temperature, top-k, top-p)
4. `sample_categorical` / `sample_greedy`

Masking **after** top-p would let nucleus filtering keep only disallowed tokens and then mask all of them to
`-inf`, at which point `sample_categorical` falls back to `sample_greedy`
([line 152–154](../crates/flm-engine/src/sampling/mod.rs#L152-L154)) and returns a
token the grammar forbids. Masking first makes the constraint a hard invariant of the distribution.

An all-`-inf` mask is a grammar bug, not a sampling event: it returns `Error::ConstraintDeadEnd { state }`.

### 6.4 CPU and GPU paths

| Path            | Mechanism                                                                                                                                                                         | Status                                                                                                                                                                                                                                                       |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **CPU (today)** | Logits are already on the host for sampling. `process` is a bitwise test per candidate — effectively free relative to a scalar decode step                                        | Implementable now                                                                                                                                                                                                                                            |
| **GPU (L13.7)** | The mask becomes a device buffer bound to the fused sampling kernel, written once per step via a small staging copy (19 648 B), or kept resident as a double-buffered arena slice | **Not designed yet.** It must be designed into L13.7 _before_ the sampling kernel is fused — retrofitting a mask binding into a fused kernel is a rewrite, and the ≤ 8-binding rule (`AGENTS.md` §8) means the binding budget has to account for it up front |
| **Remote**      | `RemoteBackend` sends the schema, not the mask. The server compiles it                                                                                                            | Protocol field reserved                                                                                                                                                                                                                                      |

The GPU path also has a CPU reference and a parity test, like every other kernel (`AGENTS.md` golden rule 5).

---

## 7. Tools

### 7.1 The trait

```rust
// crates/flm-agent/src/tool/mod.rs
pub trait Tool: Send + Sync {
    fn spec(&self) -> &ToolSpec;
    fn permission(&self) -> Permission;
    fn timeout(&self) -> Duration;
    fn invoke<'a>(&'a self, args: ToolArgs, ctx: &'a ToolContext) -> BoxFuture<'a, ToolOutcome>;
}

pub struct ToolSpec {
    pub name: ToolName,
    pub description: &'static str,
    pub parameters: Arc<JsonSchema>,     // compiled once; also feeds §6
    pub result_hint: ResultHint,         // Text | Json | Binary — drives the UI card
}

/// Arguments already validated against `ToolSpec::parameters`. Construction is the proof.
pub struct ToolArgs(serde_json::Map<String, serde_json::Value>);

pub enum ToolOutcome { Ok(ToolResultBody), Err(ToolError) }
```

`ToolArgs` cannot be constructed without validation — an unvalidated map is unrepresentable, which is the
§7 "make illegal states unrepresentable" rule doing real work.

### 7.2 Permission classes

| Class        | Meaning                                                   | Default policy (desktop)                | Default policy (mobile) |
| ------------ | --------------------------------------------------------- | --------------------------------------- | ----------------------- |
| `Pure`       | No IO, no side effects, deterministic given the turn seed | auto-approve                            | auto-approve            |
| `ReadLocal`  | Reads app-owned or sandboxed data                         | auto-approve                            | ask                     |
| `WriteLocal` | Mutates app-owned or sandboxed data                       | ask                                     | ask                     |
| `Network`    | Egress                                                    | ask                                     | ask                     |
| `Dangerous`  | Arbitrary execution                                       | **ask, every time, never rememberable** | **not compiled in**     |

```rust
pub struct Policy {
    pub auto_approve: EnumSet<Permission>,
    pub ask:          EnumSet<Permission>,
    pub deny:         EnumSet<Permission>,
    pub overrides:    HashMap<ToolName, PermissionDecision>,
}
```

`deny` wins, then `overrides`, then the class default. A "remember for this conversation" grant is stored on
the conversation, is scoped to `(ToolName, Permission)`, and is **refused** for `Dangerous`.

### 7.3 Approval protocol

```mermaid
sequenceDiagram
    participant M as Model
    participant A as AgentLoop
    participant P as Policy
    participant U as UI (via ChatEvent)
    participant T as Tool
    M-->>A: tool call: name plus arguments JSON
    A->>A: validate args vs schema
    A->>P: decide(tool, permission)
    alt auto-approve
        P-->>A: Granted
    else ask
        A->>U: ChatEvent::ApprovalRequest{id, tool, args, permission}
        U-->>A: respond_to_approval(id, Approve | ApproveAndRemember | Deny)
        Note over A,U: only this call blocks; other parallel calls keep running
    else deny
        P-->>A: Denied(reason)
    end
    alt granted
        A->>T: invoke(args, ctx) with timeout
        T-->>A: ToolOutcome
    else denied or timed out
        A->>A: synthesise ToolError (§8.6)
    end
    A->>U: ChatEvent::ToolResult{id, ok, preview, duration}
    A->>M: OBSERVATION block carrying the tool_response payload
```

An unanswered approval expires after `APPROVAL_TIMEOUT` and becomes `PERMISSION_DENIED` with
`reason: "timeout"` — a turn must never hang forever on a UI that went away.

### 7.4 Built-ins and their sandbox rules

| Tool                        | Class                    | Hard rules                                                                                                                                                                                             |
| --------------------------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `clock`                     | `Pure`                   | Returns the turn's frozen timestamp, not wall clock, so transcripts replay exactly                                                                                                                     |
| `calculator`                | `Pure`                   | Fixed grammar, no `eval`, bounded expression length and recursion depth                                                                                                                                |
| `random`                    | `Pure`                   | Seeded from the turn seed                                                                                                                                                                              |
| `memory_get` / `memory_put` | `ReadLocal`/`WriteLocal` | Keyspace scoped to the conversation; per-key and total size caps                                                                                                                                       |
| `conversation_search`       | `ReadLocal`              | The app's own store only                                                                                                                                                                               |
| `file_read` / `list_dir`    | `ReadLocal`              | Path joined to a **canonicalised root**, symlinks resolved, and the result re-checked to be inside the root _after_ resolution. Deny by default on mobile. Size cap, UTF-8 only                        |
| `file_write`                | `WriteLocal`             | As above, plus: no overwrite outside root, atomic write-temp→rename, extension denylist                                                                                                                |
| `http_fetch`                | `Network`                | Host allowlist; **deny loopback, link-local, `169.254.169.254`, RFC1918, ULA, and any DNS result resolving to them** (SSRF); redirect cap; body cap; text content types only; no credentials forwarded |
| `web_search`                | `Network`                | Provider key from the platform keystore, never from conversation content                                                                                                                               |
| `device_info` / `battery`   | `Pure`                   | Feeds the nerd panel; lets the model decline heavy work at low battery                                                                                                                                 |
| `shell`                     | `Dangerous`              | **Desktop only, off by default, per-invocation approval, never auto-approvable, excluded from mobile builds by `cfg`**                                                                                 |

> [!CAUTION]
> A `Network` tool result that then drives a `WriteLocal` or `Dangerous` call requires a **fresh** approval
> even if the class was remembered. That specific chain is the prompt-injection exfiltration path and is the
> one place where a remembered grant is deliberately ignored.

#### 7.4.1 The filesystem sandbox as implemented

[Implemented] `FsSandbox` / `PathSandbox` in `crates/flm-agent/src/tools/fs/mod.rs` is the enforcement point
for `file_read`, `file_write` and `list_dir`, registered together by
`ToolRegistry::register_fs_tools` (`crates/flm-agent/src/registry.rs:206`).

`resolve_path` (`crates/flm-agent/src/tools/fs/mod.rs:77`) is a four-way branch, and each branch is a distinct
security case:

| Input                              | Branch                                       | Rule                                                                 |
| ---------------------------------- | -------------------------------------------- | -------------------------------------------------------------------- |
| contains `\0`                      | `check_and_normalize_path` (`fs.rs:100-105`) | `InvalidArgs` — a NUL truncates the path at the syscall boundary     |
| empty after `trim`                 | `check_and_normalize_path` (`fs.rs:107-113`) | `InvalidArgs`                                                        |
| any `Component::ParentDir`         | `check_and_normalize_path` (`fs.rs:116-126`) | `PermissionDenied` — `..` is refused, not resolved                   |
| absolute, outside `canonical_root` | `check_and_normalize_path` (`fs.rs:128-138`) | `PermissionDenied`                                                   |
| exists, is a symlink               | `resolve_symlink` (`fs.rs:145`)              | `canonicalize`, then `starts_with(canonical_root)` (`fs.rs:150-152`) |
| exists, not a symlink              | `resolve_existing` (`fs.rs:85`)              | Canonicalise and re-check                                            |
| does not exist                     | `resolve_non_existing` (`fs.rs:90`)          | Resolve the nearest existing ancestor and re-check                   |

Writes add two further controls, both of which the earlier draft of this document asserted without
citation and which do exist:

1. **`O_NOFOLLOW` on the open.** `crates/flm-agent/src/tools/fs/write.rs:89` sets
   `options.custom_flags(libc::O_NOFOLLOW)` under `#[cfg(unix)]`, after an explicit
   `symlink_metadata` check that refuses a symlink target outright. Belt and braces: the
   metadata check closes the common case with a readable error, `O_NOFOLLOW` closes the race.
2. **A post-write TOCTOU re-check.** `verify_post_write` (`crates/flm-agent/src/tools/fs/write.rs:116`, delegating to `crates/flm-agent/src/tools/fs/fs_tail.rs:558`)
   re-`canonicalize`s the written path and fails with `PermissionDenied` if it no longer
   `starts_with(self.sandbox.root())`, called immediately after
   `perform_write`.

> [!CAUTION]
> `verify_post_write` detects an escape **after the bytes are on disk.** It reports; it does not undo. That
> is deliberate — deleting the file it found outside the root would itself be a destructive primitive
> driven by attacker-chosen paths — and `crates/flm-agent/tests/test_sandboxed_fs.rs:467`
> (`test_toctou_does_not_delete_outside_file`) is the test that pins the non-deletion. An implementer
> tempted to "clean up" in that error arm must read that test first.

On non-Unix targets the `#[cfg(unix)]` block at `fs.rs:569` is absent, so Windows writes rely on the
`symlink_metadata` pre-check alone and the race is open. This is a stated limitation, not an oversight to
discover later.

#### 7.4.2 An unresolvable tool name is `Dangerous`

[Implemented] When the model emits a call for a tool that is not in the registry, the turn executor does
**not** default to a permissive class:

```rust
// crates/flm-chat/src/turn/turn_exec/mod.rs:535-539
let perm = ctx.app.tools.tools()
    .find(|t| *t.name() == tool_name)
    .map_or(Permission::Dangerous, |t| t.permission());
```

`Permission::Dangerous` then reaches `Policy::decide_with_taint`
(`crates/flm-chat/src/turn/turn_exec/mod.rs:543-549`), and `Dangerous` is `AskUser` on desktop, `Deny` on mobile,
and **can never be granted for a conversation** — `grant_for_conversation` returns
`PolicyError::DangerousCannotBeGranted` (asserted at `crates/flm-agent/tests/test_sandbox_security.rs:238`).
So a hallucinated tool name cannot be auto-approved by a remembered grant.

Two gaps in the same code path:

1. **A name that fails `ToolName::try_new` becomes the literal name `"unknown"`**
   (`crates/flm-chat/src/turn/turn_exec/mod.rs:531-537`), rather than failing the call. If a tool named `unknown`
   were ever registered, every malformed name would route to it. Registering `unknown` must be refused at
   registration time, or the fallback must be a distinct unconstructable sentinel.
2. **No test pins the `map_or` default.** Deleting `Permission::Dangerous` from
   `crates/flm-chat/src/turn/turn_exec/mod.rs:539` and substituting `Permission::Pure` makes an unknown tool
   auto-approve, and nothing in `crates/flm-chat/tests/` or `crates/flm-agent/tests/` fails. §12.4 lists
   the exploit test that must close this.

### 7.5 Execution limits

| Limit               | Constant                  | Default              | Behaviour on breach                                        |
| ------------------- | ------------------------- | -------------------- | ---------------------------------------------------------- |
| Per-call wall clock | `Tool::timeout()`         | 30 s (`shell`: 10 s) | Abort the future, `TIMEOUT` error                          |
| Result size         | `TOOL_RESULT_MAX_BYTES`   | 32 KiB               | Truncate at a UTF-8 boundary, append `[truncated N bytes]` |
| Parallel calls      | `MAX_PARALLEL_TOOL_CALLS` | 4                    | Excess calls queue; `parallel_tool_calls: false` forces 1  |
| Calls per turn      | `MAX_TOOL_CALLS_PER_TURN` | 16                   | `FinishReason::BudgetExhausted`                            |
| Argument size       | `TOOL_ARGS_MAX_BYTES`     | 8 KiB                | `INVALID_ARGS` before invocation                           |

Tools run on `spawn_blocking` or as native async futures; either way the handle is aborted on drop, so a
cancelled turn cannot leave a child process or an open socket behind (`AGENTS.md` golden rule 4).

### 7.6 Error taxonomy

Stable machine-readable codes, declared once as `const &str`, fed back inside `<tool_response>` so the model
can actually recover:

| Code constant                | Wire value          | Retryable | Typical cause                                                  |
| ---------------------------- | ------------------- | --------- | -------------------------------------------------------------- |
| `TOOL_ERR_UNKNOWN_TOOL`      | `unknown_tool`      | no        | Hallucinated name; the message lists valid names               |
| `TOOL_ERR_INVALID_ARGS`      | `invalid_args`      | **yes**   | Schema validation failed; the message names the offending path |
| `TOOL_ERR_PERMISSION_DENIED` | `permission_denied` | no        | User denied, policy denied, or approval timed out              |
| `TOOL_ERR_TIMEOUT`           | `timeout`           | yes       | Exceeded `Tool::timeout()`                                     |
| `TOOL_ERR_NOT_FOUND`         | `not_found`         | no        | Path or resource missing                                       |
| `TOOL_ERR_TOO_LARGE`         | `too_large`         | yes       | Input or output exceeded a cap; suggests narrowing             |
| `TOOL_ERR_UNAVAILABLE`       | `unavailable`       | yes       | Network or provider failure                                    |
| `TOOL_ERR_INTERNAL`          | `internal`          | no        | A bug; the message is redacted, the log has the detail         |
| `TOOL_ERR_CANCELLED`         | `cancelled`         | no        | Turn cancelled mid-call                                        |

`retryable` is emitted in the payload because it measurably changes whether the model retries or explains.

---

## 8. The agent loop

### 8.1 Budgets and termination

| Budget           | Default | `FinishReason`                                                                               |
| ---------------- | ------- | -------------------------------------------------------------------------------------------- |
| `max_steps`      | 8       | `BudgetExhausted { budget: Steps }`                                                          |
| `max_tool_calls` | 16      | `BudgetExhausted { budget: ToolCalls }`                                                      |
| `token_budget`   | preset  | `BudgetExhausted { budget: Tokens }`                                                         |
| `wall_clock`     | 5 min   | `BudgetExhausted { budget: WallClock }`                                                      |
| —                | —       | `Stop`, `EndOfSequence`, `Cancelled`, `LoopDetected`, `ConstraintFailed`, `ContextExhausted` |

A step is: render → generate → parse → (approve → execute) → observe. Hitting a budget is an **error with
context** that reaches the UI, never a silent stop.

### 8.2 Loop detection

Every executed call contributes `(ToolName, blake3(canonical_json(args)))` to a ring buffer. Abort with
`LoopDetected` when: the same pair repeats consecutively; or a cycle of length ≤ 3 repeats twice; or the
same `(tool, args)` appears more than `MAX_IDENTICAL_CALLS` (3) in one turn. Canonical JSON means key order
and whitespace cannot disguise a repeat.

### 8.3 Error recovery

| Failure                         | Loop behaviour                                                                            |
| ------------------------------- | ----------------------------------------------------------------------------------------- |
| Malformed tool call, repairable | Repair, record the flag, proceed                                                          |
| Malformed, unrepairable         | Feed back `INVALID_ARGS`; **one** retry of the same step, then `Done` with an explanation |
| Unknown tool                    | Feed back `UNKNOWN_TOOL` + valid names; counts as a step                                  |
| Tool error, `retryable: true`   | Fed back; the model decides. The loop never auto-retries a tool                           |
| Backend error                   | Not fed to the model. `ChatEvent::Error`, turn ends, the checkpoint stays resumable (§9)  |
| Cancellation                    | Cancel in-flight tools, persist a partial assistant message, `FinishReason::Cancelled`    |

### 8.4 A worked two-step turn

```text
user      : How many lines are in README.md, doubled?
step 1 render   prompt = system + <tools> + HUMAN + generation prompt   (412 tokens)
step 1 generate <think>I need the file first.</think>
                <tool_call>{"name":"file_read","arguments":{"path":"README.md"}}</tool_call>
         events ChatEvent::Reasoning("I need the file first.")
                ChatEvent::ToolCall{id: c_01, name: file_read, args_delta: "{\"path\":"}
                ChatEvent::ToolCall{id: c_01, args_delta: "\"README.md\"}"}
         policy file_read is ReadLocal, desktop default = auto-approve
         execute 3 ms, 1 284 bytes, 42 lines
         events ChatEvent::ToolResult{id: c_01, ok: true, preview: "# ferrisLM\n…", duration: 3ms}
step 2 render   … + ASSISTANT(tool_call) + OBSERVATION(tool_response) + generation prompt  (781 tokens)
step 2 generate <think>42 lines, doubled is 84.</think>README.md has 42 lines; doubled, that is 84.
         events ChatEvent::Reasoning(…), ChatEvent::Delta(…)×N
         done   FinishReason::EndOfSequence, usage{prompt: 781, completion: 29}, steps: 2
```

Note that step 2 re-renders and re-prefills the whole prompt. That is the design: the prefix cache
(docs/design/serve.md §16.4) makes it cheap, and it is why checkpoints are per step rather than per token (§9).

---

## 9. Durable background tasks

### 9.1 The record

```rust
pub struct Task {
    pub id: TaskId,
    pub kind: TaskKind,
    pub state: TaskState,
    pub checkpoint: Checkpoint,
    pub attempts: AttemptCount,
    pub updated_at: Timestamp,
}

pub enum TaskKind {
    Generation    { turn: TurnId },
    ToolCall      { id: ToolCallId },
    Summarise     { conv: ConversationId },
    TitleGen      { conv: ConversationId },
    ModelDownload { model: ModelId },
}

pub enum TaskState { Pending, Running, Suspended, Completed, Failed(TaskError), Cancelled }

/// Everything needed to rebuild the prompt. Deliberately *not* the KV cache.
pub struct Checkpoint {
    pub step: StepIndex,
    pub head: MessageId,               // the tree leaf as of this checkpoint
    pub pending_tool_calls: Vec<ToolCallId>,
    pub budgets_remaining: Budgets,
    pub seed: Seed,
}
```

### 9.2 Checkpoint boundaries and resume

Transitions are appended to the store **before** they are acted on (write-ahead). Checkpoints are taken at:
turn start, before each tool invocation, after each tool result, and at each step boundary. Not per token —
a token-level checkpoint means persisting the KV and recurrent state (the KDA state alone is
18 × 16 × 128 × 128 f32, docs/design/serve.md §16.4), so we re-prefill instead.

On resume: load the last checkpoint; discard any partial assistant text after the last step boundary
(it is unreachable without the KV state); re-run `Pending` tool calls **only if idempotent** — a
`WriteLocal` or `Network` call that was `Running` at crash time resumes as
`TOOL_ERR_UNAVAILABLE { reason: "interrupted" }` rather than being silently repeated. Re-executing a
`file_write` because the process died is a data-loss bug, not a recovery.

### 9.3 Platform capability

| Platform                | Background capability                                                                           | What actually happens                                                                                                                                                                                                                                                   |
| ----------------------- | ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| macOS / Linux / Windows | Full; the process runs and the GPU is available                                                 | Background generation works                                                                                                                                                                                                                                             |
| **Android**             | Foreground service (`dataSync`) + `WorkManager` for downloads                                   | Works, but needs a persistent notification and Android 14+ FGS declarations. Doze still throttles                                                                                                                                                                       |
| **iOS / iPadOS**        | `BGTaskScheduler`, ~30 s, and **Metal command submission from the background is not permitted** | **Background generation does not work on iOS. It cannot be made to work.** On `didEnterBackground`: finish the in-flight token, checkpoint, stop without discarding the partial turn, show a resumable state, resume on foreground. The UI must never promise otherwise |
| Web                     | Only while the tab lives; a Web Worker keeps it off the UI thread                               | `RemoteBackend` only; the _server_ keeps generating, so reconnect resumes the stream                                                                                                                                                                                    |

---

## 10. Context management

### 10.1 The budget

```text
B_ctx        = model context window                          (4096 for edge0-8b, docs/design/target_model.md §2.7)
B_reserved   = max_tokens + CONTEXT_SAFETY_MARGIN            (margin default 64)
B_available  = B_ctx − B_reserved
B_used       = T(system) + T(tools) + T(summary) + T(window) + T(generation_prompt)
compaction triggers when   B_used > B_available
```

`T(tools)` is not small: two schemas plus the instruction block cost a few hundred tokens of a 4 096-token
window, every turn. `ContextPlanner` reports `tools_tokens` separately so the cost of enabling a tool is
visible in the UI, not mysterious.

### 10.2 Compaction algorithm

1. Compute `B_used`. If it fits, stop.
2. **Drop reasoning** from all historical turns (already the rule — reasoning is never fed back). Recompute.
3. **Degrade old tool results**: oldest first, replace `ToolResultBody` with
   `[tool_result elided: {tool}, {n} bytes]`. Recompute after each.
4. **Summarise** the oldest un-summarised turns with a cheap greedy `Summarise` task on the same backend.
   The summary is stored as a `Summary` node in the tree — **nothing is deleted**, only elided from the
   rendered prompt.
5. **Evict** whole oldest turns from the window (they survive in the tree and in the summary).
6. If `T(system) + T(tools) + T(generation_prompt) > B_available` even with an empty window: hard error
   `ContextExhausted`, naming the tool set as the cause. Do not truncate the system prompt silently.

The most recent user message and the pinned system prompt are **never** evicted. Eviction is always
oldest-first within a class, and classes are processed in the order above.

### 10.3 Surfacing

Every compaction emits `ChatEvent::ContextCompacted { removed_messages, summary }`, which the UI renders as
an inline, expandable marker linking to the `Summary` node. Silent truncation is forbidden.

---

## 11. `flm-chat`

### 11.1 Conversations are trees

Every message carries `parent: Option<MessageId>`. Editing a user message or regenerating an assistant
message creates a **sibling**, never a destructive overwrite. Each conversation stores a `cursor: MessageId`
naming the current leaf, so switching branches is O(1).

```mermaid
graph TD
    S["sys#0<br/>system"] --> U1["msg#1 user<br/>'summarise this file'"]
    U1 --> A1["msg#2 assistant<br/>(branch 1/2)"]
    U1 --> A2["msg#3 assistant<br/>regenerated (2/2)"]
    A2 --> U2["msg#4 user<br/>'now in French'"]
    U2 --> A3["msg#5 assistant"]
    U2 --> E1["msg#6 user (edited)<br/>'now in German'"]
    E1 --> A4["msg#7 assistant ← cursor"]
    style A4 fill:#d4edda,stroke:#28a745
    style A1 stroke-dasharray: 4 4
    style A3 stroke-dasharray: 4 4
```

Dashed nodes are reachable history, not garbage: the UI shows `‹ 2/2 ›` on `msg#3` and `‹ 2/2 ›` on `msg#6`.
Note that the edit at `msg#6` is a sibling of `msg#4`, not of `msg#1` — the branch point is the edited
message's parent.

### 11.2 On-disk format

Per conversation: `events.jsonl` (append-only, fsync'd at turn boundaries), a periodic `snapshot.json`, and
a global `index.json`. Each line is one envelope; `seq` is monotonic per conversation and is the only
ordering authority.

```jsonl
{"seq":1,"ts":"2026-09-13T01:12:04.113Z","kind":"conversation_created","preset":"assistant","model":"edge0-8b"}
{"seq":2,"ts":"2026-09-13T01:12:09.882Z","kind":"message_appended","id":"m_01","parent":null,"role":"user","parts":[{"text":"How many lines are in README.md, doubled?"}]}
{"seq":3,"ts":"2026-09-13T01:12:09.901Z","kind":"turn_started","turn":"t_01","message":"m_02","parent":"m_01"}
{"seq":4,"ts":"2026-09-13T01:12:11.204Z","kind":"reasoning_appended","message":"m_02","text":"I need the file first."}
{"seq":5,"ts":"2026-09-13T01:12:12.010Z","kind":"tool_call_started","message":"m_02","call":"c_01","tool":"file_read","args":{"path":"README.md"}}
{"seq":6,"ts":"2026-09-13T01:12:12.013Z","kind":"tool_result","call":"c_01","ok":true,"bytes":1284,"duration_ms":3,"preview":"# ferrisLM\n…"}
{"seq":7,"ts":"2026-09-13T01:12:14.771Z","kind":"delta_appended","message":"m_02","text":"README.md has 42 lines; doubled, that is 84."}
{"seq":8,"ts":"2026-09-13T01:12:14.780Z","kind":"turn_finished","turn":"t_01","reason":"end_of_sequence","usage":{"prompt":781,"completion":29},"steps":2}
```

`delta_appended` is **coalesced** — one record per flush, not per token — so a 500-token answer is a handful
of lines, not 500. The stream the UI sees is finer-grained than the log; the log only needs to reconstruct
state.

### 11.3 Crash recovery

| Situation                                   | Rule                                                                                            |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| Truncated final line (power loss mid-write) | Discard the partial line, log a warning, continue. There is a fuzz test for exactly this        |
| Valid lines after a gap in `seq`            | Refuse to load; the file is corrupt in a way that silent recovery would hide                    |
| `turn_started` with no `turn_finished`      | Mark the turn `Interrupted`, keep partial content, offer "resume" using the `Checkpoint` (§9.2) |
| `tool_call_started` with no `tool_result`   | Per §9.2: idempotent tools re-run, others become `TOOL_ERR_UNAVAILABLE`                         |
| `snapshot.json` newer than `events.jsonl`   | Snapshot wins up to its `seq`; events after it are replayed                                     |
| Any write                                   | write-temp → fsync → rename. Never in-place                                                     |

### 11.4 `ChatEvent` → transport

One enum, three transports. Adding a variant is a compile error in every consumer — the point of the design.

| `ChatEvent`        | WebSocket (`kind`)  | `flutter_rust_bridge`        | OpenAI SSE (`/v1/chat/completions`)                                                             |
| ------------------ | ------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------- |
| `TurnStarted`      | `turn_started`      | `ChatEvent.turnStarted`      | First chunk with `delta.role = "assistant"`                                                     |
| `Queued`           | `queued`            | `ChatEvent.queued`           | — (no representation; dropped)                                                                  |
| `Delta`            | `delta`             | `ChatEvent.delta`            | `choices[0].delta.content`                                                                      |
| `Reasoning`        | `reasoning`         | `ChatEvent.reasoning`        | `choices[0].delta.reasoning_content` (a de-facto extension; omitted unless requested)           |
| `ToolCall`         | `tool_call`         | `ChatEvent.toolCall`         | `choices[0].delta.tool_calls[i].function.arguments`, stable `index`                             |
| `ApprovalRequest`  | `approval_request`  | `ChatEvent.approvalRequest`  | **Impossible.** OpenAI mode never executes tools — the client does (docs/design/serve.md §16.5) |
| `ToolResult`       | `tool_result`       | `ChatEvent.toolResult`       | — (client-side in OpenAI mode)                                                                  |
| `ContextCompacted` | `context_compacted` | `ChatEvent.contextCompacted` | —                                                                                               |
| `Stats`            | `stats`             | `ChatEvent.stats`            | `/v1/flm/stats` SSE only                                                                        |
| `Title`            | `title`             | `ChatEvent.title`            | —                                                                                               |
| `Done`             | `done`              | `ChatEvent.done`             | `finish_reason` + optional usage chunk + `data: [DONE]`                                         |
| `Error`            | `error`             | `ChatEvent.error`            | SSE error envelope, then stream close                                                           |

> [!NOTE]
> Five of twelve variants have no OpenAI representation. That is expected — the OpenAI surface is a
> compatibility shim, and the WebSocket protocol is the real one. The reduction function is explicit and
> tested, so nothing is dropped by accident.

---

## 12. Testing

All of it is GPU-free, model-free, and bounded well under the `AGENTS.md` rule-4 budget (target < 50 MB RSS
for the agent suite).

### 12.1 `MockBackend` script format

A JSONL script, one directive per line, replayed deterministically. Timing is _simulated_, never slept.

```jsonl
{"expect_prompt_contains":"<tools>"}
{"emit":"reasoning","text":"I need the file first."}
{"emit":"text","text":"<tool_call>{\"name\":\"file_read\",\"arguments\":{\"path\":"}
{"emit":"text","text":"\"README.md\"}}</tool_call>"}
{"emit":"done","reason":"stop"}
{"expect_prompt_contains":"<tool_response>"}
{"emit":"text","text":"README.md has 42 lines; doubled, that is 84."}
{"emit":"done","reason":"end_of_sequence"}
```

Directives: `emit` (`text` | `reasoning` | `stats` | `done` | `fail`), `expect_prompt_contains`,
`expect_prompt_golden` (compare against a committed rendered prompt), `delay_ms` (virtual),
`tokens_per_delta` (to exercise the hold-back rule at pathological split points).

### 12.2 Golden transcripts

`tests/agent/*.jsonl` hold the full `ChatEvent` stream for a scenario. The harness diffs event-by-event, so
a regression reads as three changed lines rather than an opaque assertion failure. Timestamps and durations
are normalised; ids are deterministic from the turn seed.

### 12.3 Required scenarios

| #   | Scenario                                                                              | Pins                                                                 |
| --- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | --- | ------------------------------------- |
| 1   | Single tool call → result → follow-up                                                 | The happy path, and the two rendered prompts                         |
| 2   | Parallel calls (3), bounded at `MAX_PARALLEL_TOOL_CALLS`                              | Ordering, correlation ids, bounded concurrency                       |
| 3   | Approval granted / denied / `ApproveAndRemember` / timeout                            | All four approval outcomes and the grant scope                       |
| 4   | Tool timeout, and cancellation mid-tool                                               | Abort-on-drop; no leaked task                                        |
| 5   | Malformed JSON, one case per repair rule R1–R6, plus R7                               | Repair flags, and the `INVALID_ARGS` feedback shape                  |
| 6   | Tag split across deltas at every byte offset                                          | The hold-back rule; no tag fragment ever reaches a `Delta`           |
| 7   | `<tool_call>` inside `<think>`                                                        | Rejected, not executed                                               |
| 8   | Tool output containing `</tool_response>` and `<                                      | role_end                                                             | >`  | Escaping; forged-turn injection fails |
| 9   | Path traversal (`../`, symlink to outside root, absolute path)                        | Sandbox holds after canonicalisation                                 |
| 10  | SSRF: loopback, `169.254.169.254`, RFC1918, and a DNS name resolving to each          | All refused                                                          |
| 11  | Loop detection: consecutive repeat, 3-cycle, `MAX_IDENTICAL_CALLS`                    | `FinishReason::LoopDetected`                                         |
| 12  | Each budget exhausted in turn                                                         | Four distinct `BudgetExhausted` reasons                              |
| 13  | Constrained decoding: the automaton never allows an invalid token; dead-end detection | `ConstraintDeadEnd`, and mask-before-temperature ordering            |
| 14  | Context compaction across all six steps of §10.2, including `ContextExhausted`        | Eviction order and the UI marker                                     |
| 15  | Checkpoint / resume across a simulated process kill, at each checkpoint boundary      | No duplicated non-idempotent tool call                               |
| 16  | Store fuzz: truncate `events.jsonl` at every byte offset                              | Recovery or a clean refusal — never a panic                          |
| 17  | Tree: edit, regenerate, branch switch, export                                         | Cursor semantics, nothing lost                                       |
| 18  | `ChatEvent` → OpenAI SSE reduction                                                    | The five dropped variants stay dropped; chunk shapes are byte-pinned |

---

### 12.4 Security-test inventory

Every security property this document asserts must name an **exploit test**: a test that fails when the
protection is removed. A test that only asserts the happy path is not evidence of a control.

Properties with an exploit test today:

| Property asserted                                          | Exploit test                                                                                                     | Removing what makes it fail                                                   |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| Path traversal (`..`) is refused (§7.4.1)                  | `crates/flm-agent/tests/test_sandboxed_fs.rs:212` `test_path_traversal_matrix_rejection`                         | `fs.rs:116-126`                                                               |
| Absolute paths outside the root are refused (§7.4.1)       | `crates/flm-agent/tests/test_sandboxed_fs.rs:249` `test_absolute_path_rejection`                                 | `fs.rs:128-138`                                                               |
| NUL bytes in a path are refused (§7.4.1)                   | `crates/flm-agent/tests/test_sandboxed_fs.rs:277` `test_nul_byte_injection_rejection`                            | `fs.rs:100-105`                                                               |
| Symlink escape is refused; internal symlinks work (§7.4.1) | `crates/flm-agent/tests/test_sandboxed_fs.rs:313` `test_symlink_escape_rejection_and_internal_symlink_allowance` | `fs.rs:150-152`                                                               |
| Dangling symlink escape is refused (§7.4.1)                | `crates/flm-agent/tests/test_sandboxed_fs.rs:420` `test_dangling_symlink_escape_rejection`                       | `resolve_non_existing` (`fs.rs:90`)                                           |
| TOCTOU detection does not delete the outside file (§7.4.1) | `crates/flm-agent/tests/test_sandboxed_fs.rs:467` `test_toctou_does_not_delete_outside_file`                     | Adding a delete to the `verify_post_write` error arm                          |
| A tool path escape is refused at the tool boundary (§7.4)  | `crates/flm-agent/tests/test_sandbox_security.rs:120` `test_tool_path_escape_is_refused`                         | The sandbox on `file_read`                                                    |
| Tool output cannot grant a capability (§4.6, §7.4)         | `crates/flm-agent/tests/test_sandbox_security.rs:199` `test_tool_output_cannot_grant_capability`                 | `Policy` consulting only itself                                               |
| `Dangerous` cannot be granted for a conversation (§7.2)    | `crates/flm-agent/tests/test_sandbox_security.rs:231-238`                                                        | `PolicyError::DangerousCannotBeGranted`                                       |
| Thought-chain tool injection is not executed (§4.7.1)      | `crates/flm-agent/tests/test_sandbox_security.rs:109`                                                            | `strip_think_tags` (`parser.rs:420`)                                          |
| The parser does not panic on adversarial input (§5)        | `crates/flm-agent/tests/test_sandbox_security.rs:56` `fuzz_tool_call_parse`                                      | Bounds handling in `parser.rs`                                                |
| Prompt-injection handling end to end (§4.6)                | `crates/flm-agent/tests/test_prompt_injection.rs` (479 lines), taint lifecycle at `:467`                         | `TurnTaint` propagation                                                       |
| Hard denylist survives Yolo mode (`~/.ssh`, `rm -rf /`)    | `crates/flm-config/tests/test_config_precedence.rs:351`, `:361`                                                  | The denylist in `AgentConfig::evaluate_*`                                     |
| SSRF host and IP blocking                                  | `crates/flm-config/tests/test_config_precedence.rs:373`, `:381`; `crates/flm-agent/tests/test_http_fetch.rs`     | `is_ssrf_blocked_hostname` / `_ip` (`flm-config/src/security.rs:251`, `:267`) |
| Approval allow-once and deny reach the tool (§7.3)         | `crates/flm-chat/tests/test_chat_app.rs:420`, `:465`                                                             | The broker round-trip                                                         |
| Auth-path traversal does not bypass Bearer auth            | `crates/flm-serve/src/middleware/auth.rs:162-164`                                                                | `normalize_path` (`auth.rs:38`)                                               |

Properties asserted **without** an exploit test. Each is listed as a TODO item, and each must be written so
that reverting the named line makes it fail:

| #   | Missing test                                           | Property, and the line that would silently break it                                                       |
| --- | ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- |
| X1  | `unknown_tool_is_classified_dangerous`                 | §7.4.2 — `crates/flm-chat/src/turn/turn_exec/mod.rs:539` `map_or(Permission::Dangerous, …)`               |
| X2  | `tool_named_unknown_cannot_be_registered`              | §7.4.2 gap 1 — `crates/flm-chat/src/turn/turn_exec/mod.rs:536` `ToolName::new("unknown")`                 |
| X3  | `network_taint_forces_fresh_approval_for_write`        | §7.4 CAUTION — the one place a remembered grant is ignored; `Policy::decide_with_taint` (`policy.rs:311`) |
| X4  | `tool_response_body_escapes_closing_tags`              | §4.6 CAUTION — a fetched page closing `</tool_response>` and forging an assistant turn                    |
| X5  | `windows_write_refuses_symlink_without_o_nofollow`     | §7.4.1 — the non-Unix gap; currently untested on any target                                               |
| X6  | `approval_timeout_becomes_permission_denied`           | §7.3 — `APPROVAL_TIMEOUT`; a turn hanging forever on a departed UI                                        |
| X7  | `policy_cannot_be_bypassed_by_a_second_path_validator` | The single-seam property — see [`agent_core.md`](./agent_core.md) §1.1                                    |
| X8  | `mcp_call_tool_cannot_bypass_conversation_scope`       | [`agent/mcp.md`](agent/mcp.md) §5.3 — `crates/flm-agent/src/mcp/mod.rs:51` passing `None`                 |

---

## 13. Open questions

| #   | Question                                                                                                                  | Blocks                                          |
| --- | ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Q1  | Does `edge0-8b` produce the §4 encoding at a usable rate under constraint? (P4)                                           | The entire tool feature                         |
| Q2  | Does the automaton build (§6.1) fit a latency budget on a phone, or must masks be precompiled and shipped with the model? | M17                                             |
| Q3  | How does the mask binding fit the ≤ 8-descriptor budget of the fused sampling kernel?                                     | L13.7 — **decide before the kernel is written** |
| Q4  | Are reserved token IDs above `EOS_TOKEN_ID` (156 895 … 157 183) usable at all, or are they untrained dead weight?         | Only matters if E1 is ever revisited            |

## References

- [`DESIGN.md`](../DESIGN.md) §15 (layers), §16 (serve), §17 (agent), §18 (chat), §20 (delivery)
- [`AGENTS.md`](../AGENTS.md) §4 (no magic strings), §5 (no allows), §7 (typing), §9 (RAM)
- [`chat_template.rs`](../crates/flm-tokenizer/src/chat_template.rs) — the real template this document extends
- [`bpe/mod.rs`](../crates/flm-tokenizer/src/bpe/mod.rs) — special tokens, `EOS_TOKEN_ID`, `<|role_end|>`
- [`sampling.rs`](../crates/flm-engine/src/sampling/mod.rs) — where the `LogitsProcessor` hook goes
- [`constants.rs`](../crates/flm-model/src/constants.rs) — `VOCAB_SIZE`
- [`server.rs`](../crates/flm-serve/src/server.rs) — the hand-rolled server this track replaces
- [`docs/architecture.md`](../docs/architecture.md) · [`docs/streaming.md`](../docs/streaming.md)
