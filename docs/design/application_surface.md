# Application Surface

## 15. Application layers — the product surface

> [!NOTE]
> §1–§14 describe an **inference engine**. §15–§20 describe the three things people actually run: a
> **server** (§16), an **agent** (§17) wrapped in a **chat core** (§18), and a **Flutter app** (§19) on
> mobile, desktop and web. All of these crates (`flm-serve`, `flm-runtime`, `flm-agent`, `flm-chat`,
> `flm-ffi`, `flm-web`, and `app/`) are now shipped in the workspace.

> [!NOTE]
> **Historical note (2026-09-13).** When §15–§20 were drafted, the decode loop ran only on the CPU
> reference path (`L13`), which motivated the `MockBackend` seam in §15.2. GPU prefill/decode (`Vulkan`,
> `Metal`, and `WebGPU` via `flm-web`) have since landed; hardware throughput claims remain gated on
> physical GPU measurements rather than software Lavapipe runs.

### 15.1 What gets built, and why each is its own crate

| Crate         | Layer | Responsibility                                                                                                                                                                    | GPU?    | Async?        |
| ------------- | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- | ------------- |
| `flm-runtime` | 7     | Multi-session **inference actor**: request queue, admission control, session/KV registry, cancellation, `StatsFrame` emission. Owns the single GPU worker thread.                 | **yes** | boundary only |
| `flm-agent`   | 8     | Agent loop: messages, tool registry + execution, tool-call parsing, constrained-decoding policy, step budgets, durable background tasks. **Defines the `InferenceBackend` seam.** | **no**  | yes           |
| `flm-chat`    | 9     | Conversation core: conversation tree, persistence, presets, attachments, stats aggregation, the `ChatEvent` protocol. The single façade both front-ends drive.                    | **no**  | yes           |
| `flm-serve`   | 10    | HTTP/WebSocket: OpenAI-compatible + "traditional" (Ollama, `llama.cpp`-server) APIs, SSE, auth, metrics. Also ships the **client** (`RemoteBackend`) behind a feature flag.       | **no**  | yes           |
| `flm-ffi`     | 10    | `flutter_rust_bridge` API surface mirroring `flm-chat`. No logic — translation only.                                                                                              | **no**  | yes           |
| `app/` (Dart) | 11    | The Flutter application: chat UX, tool cards, model manager, nerd stats.                                                                                                          | —       | —             |

> [!IMPORTANT]
> **`flm-serve`, `flm-agent`, `flm-chat` and `flm-ffi` are GPU-free** and join the §3.1 no-GPU list
> enforced by [`python3 scripts/check_layering.py`](../../scripts/check_layering.py). Only
> `flm-runtime` (and the binaries that choose it) links `gpu-compute`. This is not purity for its own
> sake: it is what lets the entire product surface be tested on a CI box with no Vulkan device, and it is
> what makes the **web** build possible at all (§19.6).

**Why not fold these into `flm-cli` / `flm-engine`?** This was tried. The server began as a 1,127-line
hand-rolled `TcpListener` inside the binary crate, and it demonstrated every failure mode of that choice: it
was 94 % of the way to the 1,200-line file limit, it could not be reused by the app, it had no cancellation
(an aborted client kept the GPU busy to `max_tokens`), and it could only be tested by spawning the whole
binary. L14.1 extracted it: [`flm-serve`](../../crates/flm-serve) now owns the protocol and
[`cmd/serve/mod.rs`](../../crates/flm-cli/src/cmd/serve/mod.rs) is a 115-line front-end.

### 15.2 The seam: one trait, three backends

```rust
// Defined by the consumer, implemented by the layer below.
// Today: crates/flm-serve/src/backend.rs. It moves to crates/flm-agent/src/backend.rs
// when flm-agent lands (M17) — flm-serve then depends on the trait instead of owning it.
pub trait InferenceBackend: Send + Sync + fmt::Debug {
    fn model_info(&self) -> ModelInfo;
    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<TokenId>>;
    fn count_tokens(&self, text: &str) -> Result<TokenCount>;
    /// Enqueue a generation. Returns immediately with a handle; the work happens elsewhere.
    fn submit(&self, req: GenerateRequest) -> Result<GenerationHandle>;
    fn capabilities(&self) -> BackendCaps; // tools, constrained decoding, logprobs, stats cadence
}

#[must_use = "dropping the handle cancels the generation"]
pub struct GenerationHandle {
    turn: TurnId,
    events: mpsc::Receiver<TokenEvent>,
    cancel: CancelToken, // also fired by Drop — a disconnected client must not cost GPU time
}

pub enum TokenEvent {
    Accepted  { queue_pos: u32 },
    Prefilled { prompt_tokens: TokenCount, ttft: Duration },
    Delta     { text: String, token: TokenId, logprob: Option<f32> },
    Reasoning { text: String },          // <think> channel, kept separate from content
    Stats(StatsFrame),                   // §19.7, cadence from BackendCaps
    Done      { reason: FinishReason, usage: Usage },
    Failed(BackendError),
}
```

**Four** implementations, one API — and the fourth is the reason the seam was worth defining:

| Impl                    | Crate                          | Platforms                                      | Purpose                                                                                                                                                                                     |
| ----------------------- | ------------------------------ | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LocalBackend`          | `flm-runtime`                  | macOS · Linux · Windows · Android (Vulkan 1.2) | On-device inference. The product.                                                                                                                                                           |
| `RemoteBackend`         | `flm-serve` (feature `client`) | **everything, incl. web/wasm**                 | Thin client over the OpenAI + ferrisLM WebSocket protocol. Makes the app usable on the web, and on phones too weak to run 8B.                                                               |
| `WebLocalBackend` (§21) | `flm-web`                      | Desktop & mobile WebGPU browsers (`wasm32`)    | On-device inference **in a browser**, over WebGPU with the checkpoint in OPFS inside a Dedicated Web Worker. Falls back to `RemoteBackend` whenever the WebGPU/OPFS capability probe fails. |
| `MockBackend`           | `flm-serve`                    | everything                                     | Scripted, deterministic, byte-exact token streams. **Every test in L14–L19 uses this by default.**                                                                                          |

> [!TIP]
> `RemoteBackend` reusing `flm-serve`'s own serde types is deliberate: the wire format then has exactly
> one definition, so a server-side rename becomes a client-side compile error. That is §4's
> single-source-of-truth rule applied to a protocol.

### 15.3 Dependency graph

```mermaid
graph TD
    APP["app/ (Flutter, Dart)<br/>chat UX · tool cards · nerd stats"] --> FFI
    FFI["flm-ffi<br/>flutter_rust_bridge surface"] --> CHAT
    FFI --> RT
    FFI -. web / thin client .-> SRVC
    CLI["flm-cli<br/>run · chat · bench · verify · inspect · serve · agent"] --> SRV
    CLI --> RT
    SRV["flm-serve<br/>OpenAI · Ollama · llama.cpp · WS · metrics"] --> CHAT
    SRVC["flm-serve (feature client)<br/>RemoteBackend"] --> AG
    CHAT["flm-chat<br/>conversation tree · store · ChatEvent · stats"] --> AG
    AG["flm-agent<br/>tools · agent loop · tasks · InferenceBackend trait"]
    RT["flm-runtime<br/>scheduler · sessions · KV registry · GPU worker"] --> AG
    RT --> ENG["flm-engine<br/>prefill / decode / sampling"]
    MOCK["flm-testkit<br/>MockBackend"] --> AG
    ENG --> MODEL["flm-model · flm-stream · flm-ops · gpu-compute"]

    style AG fill:#d4edda,stroke:#28a745
    style CHAT fill:#d4edda,stroke:#28a745
    style SRV fill:#d4edda,stroke:#28a745
    style FFI fill:#d4edda,stroke:#28a745
    style MOCK fill:#d4edda,stroke:#28a745
    style RT fill:#f8d7da,stroke:#dc3545
    style ENG fill:#f8d7da,stroke:#dc3545
```

Green = GPU-free (builds and tests with no Vulkan device). Red = requires a device.

### 15.4 Async policy — one runtime, and it never touches the hot loop

> [!IMPORTANT]
> **`tokio` is the only executor in this repository, it is confined to layers 7–10, and the _native_ decode
> loop stays a plain synchronous OS thread.** Two executors in one process is how you get a deadlock that
> only reproduces under load; an async decode loop is how you get `.await` points inside a 24-layer dispatch
> sequence that is holding a Vulkan command buffer.
>
> **One scoped exception, and only one: the browser** (§21.3). WebGPU readback is `mapAsync` and cannot be
> blocked on, while §7.4/L13.5 require the host to read routing indices _per layer_ in order to decide which
> experts to stream. The web decode loop is therefore an async task on a dedicated Worker, where `.await` is
> permitted **only** at the two `DecodeStep` suspension points. It is the same loop body and the same
> recorded graph — only the waiting differs. `tokio` is still absent on web; the Worker's event loop is the
> executor.

| Concern                                  | Decision                                                                                                                                        | Why                                                                                                               |
| ---------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Executor                                 | `tokio` (multi-thread on desktop/server, current-thread on mobile)                                                                              | `flutter_rust_bridge` v2 supports it; `axum`/`hyper` require it; the `sync` + `time` features are wasm-compatible |
| GPU worker                               | A dedicated `std::thread` with raised priority that owns `Engine` exclusively                                                                   | No `Send` gymnastics around Vulkan handles, and no executor starvation of the latency-critical loop               |
| Channels                                 | `tokio::sync::mpsc`, **bounded** in both directions                                                                                             | Bounded is the entire point: a slow client must apply backpressure, not grow a queue until OOM (§0 rule 4)        |
| Blocking work                            | `spawn_blocking` for store IO and tool execution; never on the cooperative threads                                                              | Tool calls run arbitrary user-configured work                                                                     |
| Web/wasm — thin client                   | `tokio` with `features = ["sync", "macros"]` only; `RemoteBackend` over `fetch`                                                                 | There is no raw socket in a browser (§19.6)                                                                       |
| Web/wasm — local engine _(planned, §21)_ | No `tokio`. A dedicated Worker owns the `Engine`; the decode loop is an async task suspending only at `DecodeStep::AwaitRouting` / `AwaitToken` | WebGPU readback cannot block (§21.3). OPFS reads _are_ synchronous, so expert IO keeps its native shape           |

#### Rule 15 — Platform-scoped decode loop rule

The decode loop is written once as an explicit state machine (`DecodeStep::{Record, AwaitRouting, AwaitToken, Done}`)
with platform-scoped execution drivers:

1. **Native decode is synchronous**: On native platforms, decode runs on a dedicated OS thread without async runtime
   overhead or `.await` points, blocking synchronously on Vulkan fences and timeline semaphores.
2. **Web decode suspends exclusively at two named points**: On web targets (`wasm32-unknown-unknown`), WebGPU readback
   cannot block and requires `mapAsync`. The web decode driver may `.await` **only** at the two explicit `DecodeStep`
   suspension points:
   - `DecodeStep::AwaitRouting(layer_idx)`: Awaiting layer routing index readback for dynamic MoE expert prefetching.
   - `DecodeStep::AwaitToken`: Awaiting final logits / token argmax readback.
3. **No `tokio` on web**: `tokio` remains completely absent from web builds; the browser Worker's JavaScript event loop
   serves as the sole executor.
4. **Execution graph and sequence parity**: Both drivers share the identical state machine transitions, recorded GPU
   dispatch sequences, memory barriers, and residency policies, guaranteeing bit-identical logits and identical token sequences (L21.10).

### 15.5 What "web" actually means here

> [!NOTE]
> The Flutter web build supports two runtime modes selected by `CapabilityProbe`: `RemoteBackend`
> (thin client over HTTPS/WSS to an `flm-serve` host or cloud provider) and `WebLocalBackend`
> (`crates/flm-web` running inside a Dedicated Web Worker over `WebGPU` + `OPFS`, §21).
>
> Testing on desktop and web together exercises `LocalBackend`, `WebLocalBackend`, and `RemoteBackend`
> against the same `ChatApp`, protocol, and UI code.

**There is no Vulkan in a browser** — that part never changes, and `gpu-compute` will never compile to wasm.
What _has_ changed is the conclusion drawn from it. Earlier revisions of this section said `flm-runtime`
could not be compiled to wasm "now or later" and called an in-browser engine an unscheduled track. That
conflated _Vulkan_ with _the engine_: once the device seam (§3.4) exists, the engine is written against
`dyn ComputeDevice`, and a WebGPU implementation is an ordinary backend rather than a fork.

**The in-browser backend is therefore designed in §21 and
scheduled as L21**, behind the seam and one throughput measurement (§21.9). Two consequences for this
section, both binding until that gate passes:

1. `RemoteBackend` remains **the** web path. `WebLocalBackend` is opt-in, capability-probed, and falls back
   silently.
2. Nothing about §21 may be presented as a current capability — see §21.8.

`flm-runtime` itself stays native regardless: web v1 is single-session and drives `flm-engine` directly
from a Worker (§21.5). Retiring an incorrect "never" is not a reason to port a multi-session scheduler that
a browser tab has no use for.

---

## 16. `flm-serve`

Moved to [Serve](serve.md).

## 17. `flm-agent` — the agent runtime

> [!IMPORTANT]
> **There is exactly one agent assembly.** `AgentProfile::assemble(&FlmConfig, HostCapabilities,
&ModelCapabilities) -> AssembledAgent` builds the tool registry, policy, system prompt and budgets, and
> every frontend — `flm-cli`, `flm-chat`, `flm-serve` — calls it rather than wiring its own. A tool is
> reachable only if its cargo feature is compiled in, the host permits it, config allows it and the bound
> model can invoke it; effective capability is the intersection of all four. Approvals go through the
> `PermissionBroker` seam (terminal prompt on the CLI, modal card in the app, auto-deny on the server): the
> broker _asks_, `Policy` _decides_. Heterogeneous models are described by `ModelCapabilities`, and any gap
> between what a run needs and what the bound model offers is surfaced, never silently degraded. See
> [`docs/agent_core.md`](../../docs/agent_core.md) §4–§5.

### 17.1 Message and content model

```rust
pub struct Message { pub id: MessageId, pub role: Role, pub parts: Vec<ContentPart>, pub meta: MessageMeta }
pub enum Role { System, User, Assistant, Tool }
pub enum ContentPart {
    Text(String),
    Reasoning(String),                     // the <think> channel; never fed back verbatim
    ToolCall   { id: ToolCallId, name: ToolName, args: serde_json::Value, status: ToolCallStatus },
    ToolResult { id: ToolCallId, ok: bool, body: ToolResultBody },
    Attachment(AttachmentRef),             // text/file today; image parts are reserved and rejected
}
```

`MessageMeta` carries `token_count`, `model`, `created_at`, `stats: Option<TurnStats>` and
`parent: Option<MessageId>` — the parent link is what makes a conversation a **tree** (§18.2), not a list.

### 17.2 Tools

```rust
pub trait Tool: Send + Sync {
    fn spec(&self) -> &ToolSpec;                 // name, description, JSON Schema for the arguments
    fn permission(&self) -> Permission;          // Pure | ReadLocal | WriteLocal | Network | Dangerous
    fn timeout(&self) -> Duration;
    fn invoke<'a>(&'a self, args: ToolArgs, ctx: &'a ToolContext) -> BoxFuture<'a, ToolOutcome>;
}
```

| Built-in                                | Permission               | Notes                                                                                                                  |
| --------------------------------------- | ------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| `clock`, `calculator`, `random`         | `Pure`                   | Seeded from the turn seed, so transcripts replay exactly                                                               |
| `conversation_search`, `memory_get/put` | `ReadLocal`/`WriteLocal` | Scoped to the app's own store                                                                                          |
| `file_read`, `file_write`, `list_dir`   | `ReadLocal`/`WriteLocal` | **Sandboxed to one canonicalised root**, with symlinks resolved and the result re-checked; denied by default on mobile |
| `http_fetch`                            | `Network`                | Host allowlist, size cap, redirect cap, no loopback/link-local/metadata addresses (SSRF), text content types only      |
| `web_search`                            | `Network`                | Pluggable provider; the API key comes from the platform keystore, never from the conversation                          |
| `device_info`, `battery`                | `Pure`                   | Feeds the nerd panel, and lets the model decline heavy work at 5 % battery                                             |
| `shell`                                 | `Dangerous`              | **Desktop only, off by default, per-invocation approval, never auto-approvable.** Not compiled into mobile builds      |

**Permission policy** is a typed decision, not a bool:
`Policy { auto_approve: EnumSet<Permission>, ask: EnumSet<Permission>, deny: EnumSet<Permission> }`, with
per-tool overrides and an optional "remember for this conversation" grant. Approvals round-trip to the UI as
`ChatEvent::ApprovalRequest` and block only that tool call, not the whole turn.

**Execution hardening**: a per-call timeout; output truncated at `TOOL_RESULT_MAX_BYTES` with an explicit
`[truncated N bytes]` marker; bounded parallelism (`max_parallel_tool_calls`, default 4); arguments
validated against the schema **before** invocation (a schema-invalid call is fed back as a tool error, not
executed); and a stable error taxonomy so the model can actually recover.

### 17.3 The loop

```mermaid
stateDiagram-v2
    [*] --> Render: build the prompt from the tree + tool specs
    Render --> Generate
    Generate --> Parse: stream deltas out, buffer tool-call syntax
    Parse --> Done: no tool calls
    Parse --> Approve: tool calls found
    Approve --> Execute: granted
    Approve --> Observe: denied (synthesised error result)
    Execute --> Observe
    Observe --> Render: budget remains
    Observe --> Done: step / token / wall-clock budget exhausted
    Done --> [*]
```

Budgets are explicit, and hitting one is an error with context, never a silent stop: `max_steps`
(default 8), `max_tool_calls`, `token_budget`, `wall_clock`. **Loop detection**: an identical
`(tool, args_hash)` twice in a row, or a cycle of length ≤ 3, aborts with `FinishReason::LoopDetected` —
the failure mode of every agent loop ever written.

> [!IMPORTANT]
> **The Bailing chat template has no tool-call syntax today.**
> [`chat_template.rs`](../../crates/flm-tokenizer/src/chat_template.rs) renders
> `<role>…</role>` blocks and the `<think>` channel, and nothing else. Tool support therefore needs (a) a
> documented tool-call encoding for this model family, (b) template rendering of `tools[]` into the system
> block, and (c) an incremental parser. That is real work (L15.4), and it is precisely why §17.4 exists:
> **we do not rely on the model emitting well-formed JSON.**

### 17.4 Constrained decoding — how tool calls are guaranteed to parse

| Stage            | Mechanism                                                                                                                                                                                  |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Grammar source   | The union of the enabled `ToolSpec` JSON Schemas, or `response_format.json_schema`                                                                                                         |
| Compilation      | Schema → a token-level automaton; a per-state allowed-token bitmask over the 157 k vocab (19,648 B ≈ 19.2 KiB), cached per schema and shared across turns                                  |
| Application      | A `LogitsProcessor` hook in `flm-engine::sampling`, applied **before** temperature/top-k/top-p                                                                                             |
| CPU path (today) | Logits already come to the host for sampling, so the mask is a bitwise AND — free                                                                                                          |
| GPU path (L13)   | The mask becomes a device buffer bound to the sampling kernel. **This must be designed into L13.7 now**, because retrofitting a mask input into a fused sampling kernel later is a rewrite |
| Fallback         | If `BackendCaps::constrained_decoding` is false: parse-and-repair with the incremental JSON parser, and a hard error if repair fails. Never silently emit malformed `tool_calls`           |

Streaming stays correct: the incremental parser emits `ToolCallDelta`s as fields complete, so the UI shows
the tool card filling in rather than waiting for a closing brace.

### 17.5 Background and asynchronous tasks — with the platform truth

```rust
pub struct Task { pub id: TaskId, pub kind: TaskKind, pub state: TaskState, pub checkpoint: Checkpoint }
pub enum TaskKind {
    Generation    { turn: TurnId },
    ToolCall      { id: ToolCallId },
    Summarise     { conv: ConversationId },
    TitleGen      { conv: ConversationId },
    ModelDownload { model: ModelId },
}
```

Tasks are **durable**: every state transition is appended to the store _before_ it is acted on, so a process
death resumes at the last checkpoint instead of losing the turn. Checkpoints are per agent step, not per
token — a token-level checkpoint would mean persisting the KV cache, so we re-prefill instead, which the
prefix cache (§16.4) makes cheap.

| Platform                | Background capability                                                                                           | Honest consequence                                                                                                                                                                                                                     |
| ----------------------- | --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| macOS / Linux / Windows | Full: the process runs, the GPU is available                                                                    | Background generation works, period                                                                                                                                                                                                    |
| **Android**             | Foreground service (`dataSync` type) + `WorkManager` for downloads; GPU work is allowed while the service lives | Works, but requires a persistent notification and Android 14+ FGS type declarations. Doze can still throttle the thread                                                                                                                |
| **iOS / iPadOS**        | `BGTaskScheduler`, ~30 s of execution, **and Metal command submission from the background is not permitted**    | **Background generation does not work on iOS.** What we do instead: on `didEnterBackground`, finish the in-flight token, checkpoint, stop cleanly, show a resumable state, and resume on foreground. Anything else is a crash or a lie |
| Web                     | Only while the tab lives; a Web Worker keeps it off the UI thread                                               | `RemoteBackend` only — but the _server_ keeps generating, so a reconnect resumes the stream                                                                                                                                            |

### 17.6 Context management

A 4k context (§2.7) is small enough that this is a core feature, not a nicety. `ContextPlanner` computes a
budget for every turn: pinned system prompt + tool specs + the rolling summary + a sliding window of recent
messages + the reservation for `max_tokens`. When the window is exceeded it runs a `Summarise` task (same
backend, cheap greedy pass, stored as a `Summary` node in the tree, so nothing is destroyed), then evicts
oldest tool results first and oldest turns second. Every eviction surfaces in the UI as a
`ContextCompacted` marker — silent truncation is how a chat app loses its users' trust.

The planner's _input_ — what currently occupies the window, and how large the window actually is — is
specified separately in [Context Ledger, Sampling Policy & Chat-Template Resolution](context_and_sampling.md)
§25.2–§25.3. `ContextPlanner` **reads** the `ContextLedger`; it never maintains a second accounting of the
same bytes, and no host shell recomputes one.

> [!IMPORTANT]
> **Compaction is a prefix-cache divergence, by construction.** Summarising or evicting an earlier turn
> rewrites the _middle_ of the prompt, not its tail, so the cached session state is no longer a prefix of the
> next prompt and the extension-only rule of §16.4.7 forbids reusing it. Compaction is therefore the main
> consumer of **anchors**: without them every compaction event costs a full cold prefill, and with them it
> costs a resume from the newest message boundary that survived. A planner that compacts more eagerly than
> the budget requires is spending TTFT, not saving memory.

### 17.7 Testing

Scripted `MockBackend` transcripts drive the whole loop deterministically: tool call → result → follow-up,
parallel calls, denied approval, tool timeout, malformed-JSON repair, loop detection, budget exhaustion,
checkpoint/resume across a simulated process kill, and context compaction. A golden-transcript harness
(`tests/agent/*.jsonl`) keeps regressions diff-readable. No GPU, no model, < 50 MB RSS.

---

## 18. `flm-chat` — the conversation core

The intermediate layer both front-ends drive. It holds **everything that is neither transport nor UI**, so
that the server, the desktop app, the mobile app and the web app cannot drift apart.

### 18.1 The façade

```rust
pub struct ChatApp { /* Arc inner: store actor, agent, backend, presets, stats */ }

impl ChatApp {
    pub async fn open(cfg: ChatConfig, backend: Arc<dyn InferenceBackend>) -> Result<Self>;
    pub async fn conversations(&self, page: Page) -> Result<Vec<ConversationSummary>>;
    pub async fn create(&self, preset: PresetId) -> Result<ConversationId>;
    pub async fn send(&self, conv: ConversationId, input: UserInput) -> Result<TurnStream>;
    pub async fn regenerate(&self, conv: ConversationId, msg: MessageId) -> Result<TurnStream>;
    pub async fn edit_and_branch(&self, conv: ConversationId, msg: MessageId, text: String) -> Result<TurnStream>;
    pub async fn stop(&self, turn: TurnId) -> Result<()>;
    pub async fn respond_to_approval(&self, req: ApprovalId, decision: ApprovalDecision) -> Result<()>;
    pub async fn export(&self, conv: ConversationId, fmt: ExportFormat) -> Result<Vec<u8>>;
    pub fn stats(&self) -> StatsHandle;   // subscribe to StatsFrame
}
```

`TurnStream` is a bounded stream of `ChatEvent`. `ChatApp` is `Clone + Send + Sync`; all store mutations are
serialised through a single actor task, so ordering is total and the on-disk log is always replayable.

> [!NOTE]
> **`ChatApp` is also the multi-agent supervisor.** It already holds `active_turns`; under Track L28 that
> becomes a registry of `AgentRun`s (`start_run` / `stop_run` / `runs` / `set_foreground`), with sub-agents as
> child runs that inherit a strictly narrowed capability set. `stop` keeps its sub-50 ms partial-preserving
> semantics and simply re-keys from `TurnId` to `RunId`. Scheduling stays in `flm-runtime` (§16.4.8);
> `flm-chat` decides _what_ may run, not _when_ it gets the GPU. See
> [`docs/agent_core.md`](../../docs/agent_core.md) §6.

### 18.2 Conversations are trees

Every message has a `parent`. Editing a user message or regenerating an assistant message creates a
**sibling branch** instead of destroying history; the UI exposes the familiar `‹ 2/3 ›` switcher. The
"current" leaf per conversation is a cursor, so switching branches is O(1) and nothing is ever lost. One
field, and it buys the most-requested chat feature there is.

### 18.3 The `ChatEvent` protocol — defined once

```rust
pub enum ChatEvent {
    TurnStarted { turn: TurnId, message: MessageId },
    Queued { position: u32 },
    Delta { text: String },
    Reasoning { text: String },
    ToolCall { id: ToolCallId, name: ToolName, args_delta: String },
    ApprovalRequest { id: ApprovalId, tool: ToolName, args: serde_json::Value, permission: Permission },
    ToolResult { id: ToolCallId, ok: bool, preview: String, duration: Duration },
    ContextCompacted { removed_messages: u32, summary: MessageId },
    Stats(StatsFrame),
    Title { text: String },
    Done { reason: FinishReason, usage: Usage, stats: TurnStats },
    Error(ChatError),
}
```

Serialised as JSON for the WebSocket, mirrored by `flutter_rust_bridge` for the app, and reduced into the
OpenAI SSE shape for `/v1/chat/completions`. **One enum, three transports** — adding an event type is a
compile error in every consumer, which is exactly what we want.

### 18.4 Persistence

- **Event-sourced, file-backed, no C dependency.** Per conversation: `events.jsonl` (append-only, fsync'd at
  turn boundaries) + a periodic `snapshot.json` + a global `index.json`. Writes are atomic
  (write-temp → fsync → rename). A tail truncated by a power loss is detected and discarded on load — there
  is a fuzz test for exactly that.
- **Why not SQLite?** A `ConversationStore` trait keeps the door open, but the default implementation avoids
  a bundled C library on Android/iOS/wasm, is trivially inspectable, and makes export a file copy. Revisit
  when full-text search across thousands of conversations is a real requirement, not before.
- **At rest**: plaintext on desktop by default; on mobile, optional encryption with a key from the platform
  keystore (Keychain / Android Keystore). Attachments are content-addressed by SHA-256 with refcounts.
- **Budgets**: per-conversation and global size caps, oldest-first vacuuming with explicit user consent, and
  a hard cap on attachment size.

### 18.5 Presets, profiles, model catalogue

A `Preset` is a system prompt + sampling parameters + enabled tools + permission policy + context strategy,
with built-ins (`assistant`, `coder`, `concise`, `thinking-on`) and user copies. The **model catalogue**
tracks installed model directories, their `ModelSpec` (§14.4), download/repack state and disk usage;
`ChatApp` refuses to start a turn against a model that is not `Ready`, with an actionable error rather than
a stall.

---

## 19. `flm-ffi` and the Flutter application (ferrisLM)

> [!NOTE]
> **Product Branding & Theme (ferrisLM)**:
> The official application and engine product name is **ferrisLM**.
> The Flutter application visual design adheres to a **Rust operating system aesthetic**: rich stylish dark reds (`#8B2500`, `#A03010`), rust orange-red accents (`#B7410E`), and deep oxblood/charcoal surfaces (`#140806`, `#24100C`) with high-contrast Material 3 components.
> For the **shared agent core** — the layer contract that keeps the app free of policy, `flm-config`, multi-model capability negotiation, the multi-agent run model and the local scheduling ladder — see **[`docs/agent_core.md`](../../docs/agent_core.md)** (§16.4.8, Track L28).
> For detailed FFI & UI architecture see **[`docs/app.md`](../../docs/app.md)**, and for the **Everyday Assistant UX, Mobile-First Adaptive Studio (`StudioWorkbench` / `AdaptiveStudioSheet`), Dual-Mode Message Queueing, General-Purpose Rich Artifacts, WebView JS Sandbox with Live Behavior Observer, Project File Browser, and `wget` Reader Mode**, see **[`docs/app_studio.md`](../../docs/app_studio.md)**.

### 19.1 Bridge setup

```bash
cargo install flutter_rust_bridge_codegen
flutter_rust_bridge_codegen create ferrislm_app     # scaffolds app/ + rust/ + the codegen config
cd ferrislm_app && flutter run
```

We keep the scaffold's shape but point it at this workspace: the generated `rust/` crate becomes
`crates/flm-ffi` (a workspace member), and `flutter_rust_bridge.yaml` sets
`rust_input: crates/flm-ffi/src/api/**` and `dart_output: app/lib/src/rust`.

| Rule                                                                                                                                                                | Reason                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| **Generated code is committed**, and CI re-runs codegen and fails on any diff (`python3 scripts/check_frb_generated.py`)                                            | Generated-code drift is a class of bug that only appears on someone else's machine |
| The `flutter_rust_bridge` Rust crate (`=2.13.0`), Dart package (`2.13.0`), and codegen CLI (`2.13.0`) versions are **pinned and equal**, checked by the same script | Version skew produces link-time errors that read like memory corruption            |
| `flm-ffi` contains **no logic** — only type translation and `ChatApp` calls                                                                                         | Anything else is untestable from Rust and invisible to the lint gates              |
| No lifetimes, generics or `dyn Trait` cross the bridge: opaque handles for stateful objects, mirrored plain structs/enums for data                                  | FRB's mirroring rules, and it keeps the Dart API idiomatic                         |
| Panics are impossible by policy (§0 rule 3) and are _caught anyway_ at the FFI boundary and mapped to `ChatError`                                                   | A panic unwinding across an FFI boundary is UB                                     |

### 19.2 API surface

```rust
// crates/flm-ffi/src/api/mod.rs
pub async fn init_app(cfg: AppConfig) -> Result<()>;            // paths come from Dart; logging is bridged here
pub async fn list_conversations(page: Page) -> Result<Vec<ConversationSummary>>;
pub async fn send(conv: String, input: UserInput, sink: StreamSink<ChatEvent>) -> Result<()>;
pub async fn stop(turn: String) -> Result<()>;
pub async fn respond_to_approval(id: String, decision: ApprovalDecision) -> Result<()>;
pub fn stats_stream(sink: StreamSink<StatsFrame>);              // opt-in: the nerd panel only
pub fn log_stream(sink: StreamSink<LogRecord>);                 // `tracing` -> Dart
pub async fn download_model(id: String, sink: StreamSink<DownloadProgress>) -> Result<()>;
```

Initialisation takes its paths **from Dart** (`getApplicationDocumentsDirectory`,
`getApplicationSupportDirectory`), because only the platform knows them; the Rust side canonicalises them
and refuses anything that escapes them.

### 19.3 Threading

Dart isolate (UI) ⇄ FRB worker pool (async, `tokio` current-thread) ⇄ `ChatApp` actor ⇄ `flm-runtime`
GPU thread. **The UI isolate never blocks**: every bridge call is `async`, and the only synchronous calls
are pure getters over already-loaded state.

### 19.4 Streaming without jank

> [!TIP]
> A token every 12 ms and a `setState` per token is a guaranteed dropped-frame machine. Three mitigations,
> all on the Rust side where they are cheap and testable:

1. **Coalescing** — deltas are merged and flushed at most every `UI_FLUSH_MS` (16 ms), or at a sentence
   boundary, whichever comes first. One rebuild per frame, maximum.
2. **Backpressure with a priority rule** — the sink channel is bounded; when it fills, `Stats` frames are
   dropped first, then `Reasoning`. `Delta` and `Done` are **never** dropped, and the dropped-frame count is
   itself reported.
3. **UTF-8-safe incremental detokenisation** — shared with §16.3: the app never receives a partial
   codepoint, and BPE byte-fallback sequences are reassembled before crossing the bridge.

On the Dart side: `ListView.builder` with stable keys, a `RepaintBoundary` per message, an incremental
markdown parser that only re-parses the tail block being streamed, and `const` widgets wherever the linter
can prove it.

### 19.5 The chat experience

**Layout** — adaptive: one pane (phone), two panes (tablet/foldable), three panes with a persistent
conversation rail and an optional inspector (desktop/web). Material 3, dynamic colour, dark/light/system,
full text scaling.

| Area                | What "good" means here                                                                                                                                                                                                                                                                                      |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Composer**        | Multiline with keyboard-aware growth, ⌘/Ctrl+Enter to send, Shift+Enter for a newline, paste-as-attachment, slash commands for presets and tools, and a live token counter with a context-budget bar that goes amber then red                                                                               |
| **Streaming**       | A typing caret, a stop button that is _instant_ (cancels the runtime, keeps the partial text), "continue" to extend a truncated reply, and scroll anchoring with a "jump to latest" pill that appears only once the user has scrolled away                                                                  |
| **Reasoning**       | `<think>` content in a collapsed card with a live token count and elapsed timer; expandable; never fed back into the next prompt                                                                                                                                                                            |
| **Tool calls**      | One card per call: tool name and icon, pretty-printed arguments (validated against the schema), a status spinner that becomes a duration, a collapsible result with a renderer per type (JSON viewer, text, table), and an **approval bar** (Allow once / Allow for this chat / Deny) for gated permissions |
| **Message actions** | Copy (message or code block), regenerate with a variant switcher `‹ 2/3 ›`, edit-and-branch, quote-reply, delete branch, share/export, and a per-message stats popover                                                                                                                                      |
| **Errors**          | Typed, actionable and retryable in place — "model not loaded", "context full (compact now?)", "tool denied", "server unreachable" — never a raw `Debug` string                                                                                                                                              |
| **Conversations**   | Search, pin, folder/tag, rename (auto-titled after the first exchange), bulk delete, export to JSON/Markdown                                                                                                                                                                                                |
| **Model manager**   | Install/download with resumable progress, SHA-256 verification, the mandatory `repack` step with its own progress (§5.2), disk-usage display, delete, and a plain-language capability check ("this device reports Vulkan 1.1 — ferrisLM needs 1.2")                                                         |
| **Onboarding**      | Three screens: local or remote, pick/download a model, privacy statement. No account, no telemetry                                                                                                                                                                                                          |
| **A11y**            | Semantics labels on every control; streamed text announced **on completion**, not per token (screen readers stutter otherwise); 48 dp targets; reduced-motion honoured                                                                                                                                      |
| **Offline-first**   | Local mode makes zero network requests, ever. Remote mode shows an explicit connection-state chip                                                                                                                                                                                                           |

### 19.6 Platform matrix

| Target                          | Backend                                                                    | Status / constraints                                                                                                                                                                                                                                                                                            |
| ------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| macOS (Apple Silicon)           | `LocalBackend` (MoltenVK)                                                  | Primary development target                                                                                                                                                                                                                                                                                      |
| Linux / Windows desktop         | `LocalBackend`                                                             | Vulkan 1.2 required                                                                                                                                                                                                                                                                                             |
| **Web (Flutter web)**           | `RemoteBackend` **today**; `WebLocalBackend` planned and probe-gated (§21) | No Vulkan in a browser, but WebGPU via `gpu_compute::wgpu` once §3.4 and §21.9 land. The web build is the CI-friendly full-UI test target either way                                                                                                                                                            |
| Android 10+ (Android 17 tested) | `LocalBackend`                                                             | Vulkan 1.2+ gate (Vulkan 1.4 on Pixel 9 Pro), `cargo-ndk`, 16 KiB page-size compliance (Android 15+), `android:largeHeap="true"`, R8 Full Mode, `onTrimMemory` FFI bridge, and `MADV_DONTNEED` page-cache eviction for Android 17 `MemoryLimiter:AnonSwap` compliance ([`docs/android.md`](../android.md) §1.3) |
| iOS / iPadOS                    | `LocalBackend` (`WgpuDevice`/Metal first, MoltenVK fallback; `L111.A.2`)   | **No background GPU work** (§17.5). `NATIVE_BACKEND_ORDER_TABLE` (`mount.rs`: `[Wgpu, Vulkan]`). Memory ceiling is a real risk on 6 GB devices                                                                                                                                                                  |

#### 19.6.1 Android 17 `MemoryLimiter:AnonSwap` Architecture & Lifecycle Defense

Empirical analysis on physical Android 17 silicon (**Google Pixel 9 Pro**, `caiman`, SDK 37 — see [`docs/android.md`](../android.md) §1.3) establishes that Android 17 enforces strict cgroup v2 anonymous memory + swap ceilings (`anon + swap` in `memory.stat` / `memory.swap.current` per `/system/etc/memory-limiter-config.xml`), terminating processes with `ApplicationExitInfo` description `"MemoryLimiter:AnonSwap"`:

1. **No Manifest Override Exists for Native `AnonSwap`:** Bytecode verification of `services.jar` (`MemoryLimiter$Limits.asBudget`) proves that `<memory-budget>` in `AndroidManifest.xml` can only _lower_ `memHigh` for self-throttling and cannot raise `anonSwap` above the system's hardware tier ceiling (`10 GiB` visible / `5 GiB` non-visible on 16 GB devices; `5 GiB` visible / `3 GiB` non-visible on 8 GB devices). `android:largeHeap="true"` is still mandatory to double the ART managed heap (`256 MB` → `512 MB`), and **R8 Full Mode** (`minifyEnabled true`, `shrinkResources true`) is required to minimize DEX/ART baseline footprint.
2. **Zero-`AnonSwap` Weight & Compute Placement:** Model weights mapped read-only via `MmapSource` sit in `RssFile` (`file`), and Vulkan UMA heaps (`UnifiedDeviceLocal`) sit in `/dev/dma_heap/system` (`dmabuf`) — neither bills to `anon`. Streaming via either `O_DIRECT` or `mmap` writes directly into persistently-mapped `dmabuf` `SlotPool` pointers (`0` bytes of ART heap or `AnonSwap`).
3. **Two-Tier RAM Residency & Watermarked `MADV_DONTNEED`:** To keep as many weights/experts in RAM as possible while preventing Linux `kswapd` from compressing anonymous pages into `zram` (`memory.swap.current`), `ferrisLM` pairs a large GPU-resident `SlotPool` (`dmabuf`) with an OS page-cache tier (`RssFile` via `mmap`) governed by a `/proc/meminfo` `MemAvailable` watermark. `IoPool` retains warm `RssFile` pages (`~15–25 GB/s` memcpy) while `MemAvailable` stays above the safety floor (e.g., `3.0 GiB` on 16 GB devices) and issues `madvise(..., MADV_DONTNEED)` on cold expert ranges only when `MemAvailable` drops below the floor or `onTrimMemory` fires.
4. **Defeating the 50 % Visibility Cliff (`onTrimMemory` Bridge):** Transitioning from foreground Activity (`memVisible`) to background or foreground service (`memNotVisible`) cuts the `AnonSwap` ceiling by 40–50 %. `MainActivity` and `FerrislmForegroundService` must forward `onTrimMemory(level)` over FFI so `flm-runtime` flushes host prefix/scratch caches, evicts mapped page cache, and clamps `SlotPool` residency before `MemoryLimiter` triggers.

### 19.7 Nerd stats

Opt-in (Settings → Developer), off by default, and genuinely zero-cost when off: `StatsFrame` emission is
gated at the runtime, not filtered at the UI.

| Metric                                                                                               | Source                            | Status                                                                                                                                                 |
| ---------------------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Decode tok/s, prefill tok/s, TTFT, inter-token p50/p95                                               | runtime timers                    | ✅ measurable today (of a CPU path)                                                                                                                    |
| Tokens in / out / total, per turn · per conversation · lifetime                                      | `Usage`                           | ✅                                                                                                                                                     |
| Context used / budget, compaction events                                                             | `ContextPlanner`                  | ✅                                                                                                                                                     |
| Host RSS, GPU arena bytes, arena fragmentation                                                       | `rusage` + the `gpu-compute` heap | ⚠️ partly; the GPU arena needs L13.2                                                                                                                   |
| **Expert LRU hit rate, swaps/token, prerouter hit rate**                                             | `flm-stream::metrics`             | 🔴 blocked: streaming is not wired into decode (L13.6)                                                                                                 |
| Bytes read/token, IO MB/s, queue depth                                                               | `ExpertStore`                     | 🔴 same blocker                                                                                                                                        |
| **MoE picks**: a live 24 × 128 expert heat-map, a per-layer top-k ribbon, a per-expert hit histogram | router indices                    | 🔴 blocked on L13.5. The indices must reach the host **without adding a sync** — piggyback the residency sync the loop already performs, or do without |
| GPU busy %, per-kernel ms breakdown                                                                  | timestamp queries (VK-16 / L1.30) | 🔴 blocked on **L13**. The query machinery is implemented; it currently times a graph that dispatches nothing                                          |
| CPU %, battery, charging state, thermal state                                                        | platform plugins                  | ✅ (Dart side)                                                                                                                                         |
| Frame build / raster time                                                                            | Flutter `SchedulerBinding`        | ✅                                                                                                                                                     |

> [!WARNING]
> **Telemetry must never change the numbers it reports.** Two hard rules: (1) stats collection adds **no
> host↔GPU sync** — it piggybacks a sync the decode loop already performs, or it does not exist; and (2) the
> panel's own rendering cost is excluded from the frame-time metric it displays. A nerd panel that costs
> 8 % throughput teaches its users something false.

"Export trace" writes a JSON bundle (device, granted features, `ModelSpec`, `StatsFrame` history, **no
prompt content**) in the same schema `flm bench` emits — one schema, so field reports and CI baselines are
directly comparable.

### 19.8 App structure and the Dart quality bar

```text
app/
├── lib/
│   ├── main.dart
│   └── src/
│       ├── rust/                 # generated by flutter_rust_bridge (committed)
│       ├── core/                 # theming, routing, i18n, the logging bridge
│       ├── features/
│       │   ├── chat/             # composer, message list, tool cards, reasoning card
│       │   ├── conversations/    # rail, search, folders
│       │   ├── models/           # catalogue, download, repack progress
│       │   ├── settings/         # presets, permissions, backend (local/remote)
│       │   └── devstats/         # nerd panel, heat-map, sparklines, trace export
│       └── state/                # Riverpod providers; ChatEvent -> immutable state reducers
├── integration_test/
└── test/                         # widget + golden tests
```

Dart gets the same treatment as Rust: `analysis_options.yaml` with `flutter_lints` plus strict
`implicit-casts: false` / `strict-raw-types`; `dart format --set-exit-if-changed` and `flutter analyze`
wired into `just lint`; no `print`; no `dynamic` in public APIs; one widget per file.

### 19.9 Thinking Modes & Live `<think>` Reasoning Trace UX

Models in the ferrisLM family emit structured chain-of-thought traces bracketed by `<think>…</think>` before
their final response. The application surfaces first-class controls and live visual feedback for these traces:

- **Strongly-Typed Thinking Selector (`ThinkingMode`)**:
  - `Auto Think` (`budgetTokens: 2048`): Adaptive reasoning depth scaled to prompt complexity.
  - `Deep Think` (`budgetTokens: 8192`): Extended multi-step reasoning trace for complex math, code, and architecture tasks.
  - `Fast (No Think)` (`budgetTokens: 0`): Bypasses `<think>` generation (`enable_thinking: false`) for low-latency direct answers.
- **Live Streaming Trace Behavior**:
  - When the first `ReasoningDelta` chunk arrives, the `ReasoningCard` automatically opens (`isCollapsed: false`) so the user can inspect the model's live chain-of-thought token-by-token.
  - The card header displays a live elapsed timer and token counter (`"Reasoning Process · 0.4s · 28 tokens"`).
  - As soon as the first answer token (`TextDelta`) arrives, `reasoning.isGenerating` immediately transitions to `false`, terminating the thinking spinner and seamlessly streaming the final Markdown response below.

### 19.10 Persistent Conversation History & Responsive Drawer Navigation

The application adapts its navigation topology across three viewport classes while guaranteeing full access to persistent conversation history at every breakpoint:

- **Mobile (`< 600 dp`, 1-Pane + Left Drawer)**:
  - Provides a leading Hamburger menu button (`Icons.menu_rounded`) in the `ChatScreen` `AppBar` AND supports horizontal edge-swipe gestures to open the `ConversationRail` inside a modal `Drawer`.
  - Selecting a thread or creating a `+ New Chat` loads the target conversation and automatically dismisses the drawer.
- **Tablet (`600–1024 dp`, 2-Pane)** & **Desktop (`>= 1024 dp`, 3-Pane)**:
  - Pins `ConversationRail` alongside the primary chat viewport (plus `DesktopInspector` on desktop).
- **Session Persistence**:
  - Active threads and newly generated turns are retained in the session store across conversation switches so users never lose in-progress threads when navigating between conversations.

### 19.11 Multimodal Input Pipeline: Vision & Voice Stretch Goals

While Edge0-8B is primarily text-in/text-out, the composer and protocol schemas are architected for multimodal expansion:

1. **Vision / Image Attachments (`ComposerAttachmentKind.imageVision`)**:
   - Supports attaching PNG/JPEG/WebP images with preview chips and MIME-type validation in the composer bar.
   - **Stretch Goal Architecture**: A lightweight vision patch encoder (e.g. SigLIP / Qwen2-VL ViT) executed via `gpu-compute` or `graph-device` projects image patches into the LLM embedding space (`[N_patches, hidden_size]`) prior to prefill. Models lacking vision projection adapters display a capability badge warning in the UI.
2. **On-Device Voice Input & Speech-to-Text (`isRecordingVoice`)**:
   - Provides a microphone dictation toggle in the composer with live recording state feedback and speech-to-text transcription directly into the prompt draft.
   - **Stretch Goal Architecture**: An on-device audio frontend (`Whisper-tiny` / `Conformer` int8/fp16 on Vulkan/WebGPU or platform NPU via `graph-device`) streams 16 kHz PCM audio frames into text tokens with `< 150 ms` end-of-speech latency.

---

## 20. Delivering §15–§21

### 20.1 Testing strategy (desktop and web first, per the product decision)

| Level                          | Runs                                                                                                    | Where                          |
| ------------------------------ | ------------------------------------------------------------------------------------------------------- | ------------------------------ |
| **A. Rust unit**               | agent loop, tool sandboxing, JSON repair, store crash-recovery fuzz, context planner, event reduction   | every PR, no GPU, < 200 MB RSS |
| **B. Wire conformance**        | the §16.8 table: `flm-serve` + `MockBackend`                                                            | every PR, no GPU               |
| **C. FFI contract**            | Rust-side `flm-ffi` tests + Dart-side unit tests against a `MockBackend`-backed library                 | every PR                       |
| **D. Flutter widget + golden** | message list, streaming coalescing, tool cards, approval flow, nerd panel                               | every PR (`flutter test`)      |
| **E. Integration — desktop**   | `integration_test` driving the real `LocalBackend` with the **tiny synthetic model** (L9.2), end to end | PR, macOS runner               |
| **F. Integration — web**       | Flutter web + `chromedriver` against a local `flm-serve` with `MockBackend`                             | every PR                       |
| **G. Mobile smoke**            | an Android emulator build, launch, and one mocked turn                                                  | nightly                        |
| **H. Real model**              | opt-in, `FLM_TEST_REAL_WEIGHTS=1`, manual/scheduled                                                     | the `test-model` job           |

> [!CAUTION]
> **§0 rule 4 applies unchanged to this track.** No default test loads real weights, creates a real GPU
> context where a mock suffices, or leaves a server or child process running. `flm-serve` tests bind
> port 0, `ChatApp` tests use a `tempdir` store, and every spawned task is joined or aborted on drop.

### 20.2 CI additions

Six jobs — `frb-codegen-check`, `flutter-analyze-test`, `web-e2e`, `app-desktop-e2e`, `api-conformance`,
`build-android-app` — are defined once in the §13.7 matrix. They are listed there rather than here so the CI
matrix has exactly one definition.

### 20.3 Milestones

| #               | Milestone                                                                                                                       | Proves                                                            |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| **M15**         | `flm-serve` extracted from the CLI, axum-based, OpenAI + SSE + cancellation + auth, green against `MockBackend`                 | The server is a real component, testable without a GPU or a model |
| **M16**         | `flm-runtime`: queue, sessions, prefix cache, `Exclusive` scheduling, `StatsFrame`                                              | Multi-session inference without a leak                            |
| **M17**         | `flm-agent`: tools, approval, constrained decoding, durable tasks; an `flm agent` CLI demo                                      | An agent loop that cannot emit a malformed tool call              |
| **M18**         | `flm-chat` + `flm-ffi` + the Flutter app on **desktop and web**: streaming, branching, tool cards                               | The product exists, and is fully testable per the §20.1 decision  |
| **M19**         | The nerd-stats panel with every metric not blocked on L13, plus trace export                                                    | Observability that does not lie                                   |
| **M20**         | An Android build: on-device model download + repack, foreground-service background work, documented thermal/battery behaviour   | Mobile, honestly                                                  |
| **M21** _(§21)_ | `gpu_compute::wgpu` + `flm-web`: the 8B checkpoint in OPFS, streamed experts, GPU decode in a Worker, **measured in a browser** | ferrisLM runs in a browser — or, honestly, that it should not     |

**Ordering against the engine track**: M15–M18 are **not** gated on L13 — they are built against
`MockBackend` and the tiny model, which is exactly why the seam exists. M19 is _partially_ gated (see the
§19.7 status column), and **M20 is hard-gated on L13 + L8.3 (`repack`) + L9.5 (the memory budget)**:
shipping an Android app on a 4.2 GB-RSS CPU path is not something we will do.

**M21 is hard-gated on three things, in order**: the §3.4 device seam (L20), a working native GPU path
(L13 — porting a stub to a second backend would be absurd), and the §21.9 entry measurement. It is the one
milestone that may be **cancelled by its own gate**, and that is the intended outcome if the number is bad.

### 20.4 Risks

| Risk                                                                                  | Impact                                                                                                                             | Mitigation                                                                                                                                                                                                      |
| ------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **The app makes the engine look better than it is**                                   | A beautiful UI streaming 1 tok/s invites "it works" conclusions — a §0 rule 11 violation by implication                            | The dev banner shows the execution path (`CPU-reference` vs `GPU`) whenever it is not the GPU path, and the README's app section links the L13 status                                                           |
| **iOS background GPU**                                                                | An entire feature category does not exist on iOS                                                                                   | Designed for in §17.5: checkpoint and resume, with no background generation promised anywhere in the UI                                                                                                         |
| **Android Vulkan fragmentation** (1.1-only devices, driver bugs, 16 KiB pages)        | Crashes on hardware we cannot enumerate                                                                                            | A hard capability gate at launch with a readable message; the `build-android-app` CI job; a device report in the trace export                                                                                   |
| **FRB codegen drift**                                                                 | "Works on my machine" link errors                                                                                                  | `frb-codegen-check`, plus pinned equal versions, both enforced                                                                                                                                                  |
| **Concurrent sessions thrash expert residency**                                       | Round-robin ends up slower than serial                                                                                             | §16.4: `Exclusive` by default; `RoundRobin` requires a benchmark before it can be enabled                                                                                                                       |
| **Tool sandbox escape** (path traversal, SSRF, `shell`)                               | Local file or network compromise driven by a model completion                                                                      | Permission classes; canonicalised roots re-checked after symlink resolution; a network allowlist with no loopback/link-local/metadata addresses; `shell` excluded from mobile builds and never auto-approvable  |
| **Prompt-injection-driven tool use**                                                  | A fetched web page instructs the agent to exfiltrate files                                                                         | Tool results enter as `role: tool` and are never treated as instructions; a `Network` → `WriteLocal` chain requires a fresh approval; the UI shows provenance on every tool card                                |
| **A new dependency surface** (`tokio`, `axum`, `tower-http`, `hyper`, `reqwest`, FRB) | Supply chain, and binary size on mobile                                                                                            | The L0.4 scanner and `cargo deny` before any `Cargo.toml` edit; feature-minimal dependencies; mobile builds exclude the server                                                                                  |
| **Scope creep into "an AI IDE"**                                                      | Never ships                                                                                                                        | The §15.1 crate table _is_ the scope. A new surface needs a PR argument, exactly like §14.2's admission policy                                                                                                  |
| **The §3.4 device-seam refactor stalls L13**                                          | The only milestone that matters slips behind a refactor that produces no user-visible change                                       | L20.A is semantics-preserving and must land as **one** reviewable PR before L13.2; if it cannot, it is abandoned until after L13 (§3.4.6)                                                                       |
| **`CpuDevice` parity is mistaken for a working GPU graph**                            | A green GPU-free suite invites the same "built, tested in isolation, never integrated" failure this file already records           | §3.4.4 states the limit in the design; L13.11 (validation layers) stays a hard gate, and no release note may cite a `CpuDevice` result as GPU evidence                                                          |
| **A kernel change silently forecloses the web target**                                | A ninth binding or a 512-thread workgroup breaks WebGPU while the native build stays green — discovered months later, in a browser | `python3 scripts/check_descriptor_count.py` already guards bindings; L21.1 adds the workgroup-invocation ceiling and a native `wgpu` run under **forced WebGPU downlevel limits** to `just lint` (§21.2, §21.7) |
| **"It runs in the browser" becomes the headline before it is measured**               | Exactly the §0 rule 14 failure the README already had to be corrected for, with a far larger audience                              | §21.8: no projected throughput, no native-`wgpu` extrapolation, the dev banner names the active backend, and §21.9's gate can **cancel** M21 outright                                                           |

---

## 21. Cross-Platform Trajectory Database, Onboarding Wizard, Live Telemetry HUD, & Rich Tool Visualizations

### 21.1 Cross-Platform Persistent Trajectory & Media Database (`ConversationStore` + `AttachmentStore` + `TrajectoryRepository`)

Because browser WebAssembly (`wasm32-unknown-unknown`) runs inside an isolated sandbox without POSIX file I/O, agent trajectories, conversation trees, tool executions, diffs, bookmarks, and multimodal attachments (photos/images and voice recordings) cannot be persisted via `std::fs`. Conversely, native CLI and Desktop/Mobile targets require high-throughput, crash-safe local storage on disk.

**Extending Existing `crates/flm-chat` Persistence (`store.rs` & `attachments.rs`) Without Duplication**:
`crates/flm-chat/src/storage/store/mod.rs` already defines `pub trait ConversationStore: Send + Sync` (`load_index`, `save_index`, `load_conversation`, `save_snapshot`, `append_events`, `load_events`, `delete_conversation`) and `crates/flm-chat/src/storage/attachments/mod.rs` defines content-addressed SHA-256 `AttachmentStore` (`compute_sha256`, `detect_mime`, `store`, `load`, `gc`). Rather than introducing a conflicting store layer, `TrajectoryRepository` extends `ConversationStore` + `AttachmentStoreBackend` across all targets:

```rust
pub trait TrajectoryRepository: ConversationStore + Send + Sync {
    fn update_subagent_state<'a>(&'a self, subagent_id: RunId, state: &'a SubagentStateSnapshot) -> StoreFuture<'a, ()>;
    fn save_bookmark<'a>(&'a self, conv_id: &'a ConversationId, bookmark: &'a BookmarkEntry) -> StoreFuture<'a, ()>;
    fn store_attachment_blob<'a>(&'a self, name: &'a str, data: &'a [u8], explicit_mime: Option<&'a str>) -> StoreFuture<'a, AttachmentRef>;
    fn load_attachment_blob<'a>(&'a self, id: &'a AttachmentId) -> StoreFuture<'a, Vec<u8>>;
}
```

**Division of Responsibility: Rust $\leftrightarrow$ Flutter `DartFnFuture` Callbacks vs. TypeScript Worker Glue**:

| Boundary                                                           | Mechanism                                                                                                                                                                                                                                                         | What Crosses It                                                                                                                                                                                                                                                                                                         | Why                                                                                                                                                                                                                                    |
| :----------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Rust Control Plane $\leftrightarrow$ Flutter UI & Host DB**      | `flutter_rust_bridge` `DartFnFuture` callbacks & `StreamSink<ChatEvent>` (`HostCallbackBridge`)                                                                                                                                                                   | Trajectory DB commits (`HostCallbackConversationStore`), content-addressed media blobs (`AttachmentStoreService`), `ask_question` prompts (`UserQuestionBroker`), safety approvals (`PermissionBroker`), `flutter_tts` speech synthesis (`HostTtsCallback`), and optional host-proxied remote SSE (`FlutterHttpBridge`) | Allows the sandboxed Wasm/Native Rust agent (`flm-chat` + `flm-agent`) to persist trajectories/media to Flutter's IndexedDB/SQLite and trigger UI modals with 100% type safety                                                         |
| **Rust Engine $\leftrightarrow$ Browser WebGPU Worker Data Plane** | Dedicated Worker TypeScript entrypoint `app/web/flm_worker.ts` (compiled to `app/web/flm_worker.js`) bootstrapping the Rust `BrowserWorkerRuntime` (`crates/flm-web/src/wasm_worker_entry.rs`) with `OpfsHandleMultiplexer` (`crates/flm-web/src/storage/mod.rs`) | `UploadTransferItem` 64-bit `(file_offset, dst_chunk_idx, dst_byte_offset, byte_len)` plans (`MappedGpuStagingRing` + `OpfsSource`), `BackgroundFetchManager` OPFS writes, and `GPUBuffer.mapAsync` readbacks                                                                                                           | Keeps multi-gigabyte MoE expert DMA transfers (`OPFS/Blob` $\to$ `MappedGpuStagingRing` $\to$ `GPUBuffer`) strictly inside the Worker thread at 60+ tok/s without blocking on the main UI thread or entering 32-bit Wasm linear memory |

**Two Concrete Storage Implementations**:

1. **Native Targets (`SqliteTrajectoryStore` / Atomic WAL + Content-Addressed `attachments/` Store)**:
   - On Linux, macOS, Windows, Android, and iOS, `TrajectoryRepository` persists metadata, turns, tool steps, FTS5 search indices, subagent snapshots, and bookmarks into an embedded SQLite database (`trajectories.db` with `PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;`), while binary media blobs (images, voice audio clips, file snapshots) are stored content-addressed by `SHA-256` (`<base_dir>/attachments/<sha256>.blob`) so SQLite rows stay compact and fast.
2. **Browser & Flutter Host Bridge (`HostCallbackConversationStore` -> IndexedDB + OPFS `ferrislm_media_db`)**:
   - In the browser (`wasm32`) and Flutter Web targets, Rust invokes registered `DartFnFuture` callbacks (`HostStorageProvider`) which transactionally commit conversation trees, events, diffs, and bookmarks to **IndexedDB** (or `wa-sqlite` over OPFS), while storing binary photo and voice audio attachments in `AttachmentStoreService` (`opfs://ferrislm_media_db/<sha256>` / `localStorage` + memory cache) with 1-click **Download** and **Share** support.

### 21.2 Four-Pathway Onboarding Flow, Hardware-Fitted Model Selection, & Zero-Model Guardrail (`EmptyChatView`, `OnboardingWizardModal`, & `flm init` — `Track L147.B`)

When launching ferrisLM for the first time (with zero models installed and no remote/cloud backend configured) or opening the Model Manager, the UI presents a single, calm onboarding flow (`EmptyChatView` + `OnboardingWizardModal` + `PermissionsOnboardingSheet`, with dead `WelcomeOnboardingScreen` / `FirstRunHeroCard` surfaces removed) supported identically on Web, Desktop, Android/iOS, and CLI:

1. **Pathway 1: One-Click Official & Hardware-Fitted Local Models (`KNOWN_HUB_ALIASES` + `probeHardware`)**:
   - Probes device hardware capabilities (`WebGpuCapabilityProbe` / Vulkan physical device limits / available OPFS quota / host RAM via `probeHardware`).
   - Resolves the recommended default 1-click download model from `KNOWN_HUB_ALIASES` (`crates/flm-chat/src/app/models/mod.rs`) by hardware tier rather than alphabetical order (`edge0-35b`):
     - `< 6 GB` RAM or constrained browser OPFS quota $\to$ `qwen3-0.6b` (`0.40 GB`),
     - `6–12 GB` RAM $\to$ `qwen3.5-4b` (`2.50 GB`),
     - `>= 12 GB` RAM $\to$ `edge0-8b` (`4.63 GB`) or `qwen3.5-4b` (`2.50 GB`), with `edge0-35b` (`19.25 GB`) offered as an explicit workstation/high-tier choice in `OnboardingWizardModal`.
   - Displays a clear compatibility badge (e.g., _"Recommended for your device — 2.50 GB download"_), streams shards into persistent storage (`OPFS` on Web via `navigator.storage.persist()`, local disk on Native), renders real-time download progress (MB/s throughput, ETA, shard progress, live SHA-256 verification, and Pause/Resume controls), and persists `onboardingCompleted = true` (`ExtKey("ui.onboarding_completed")`) once a model is ready or a remote server is connected.
2. **Pathway 2: Custom HuggingFace / URL Model Download**:
   - Allows the user to enter any HuggingFace repository ID (`organization/model-safetensors`) or manifest URL.
   - `flm-get` fetches `config.json` and `model.safetensors.index.json`, validates architecture support (`BailingMoeV3`, `Qwen3_5Moe`, etc.) and quantization scheme (`4-bit affine`), and streams the checkpoint.
3. **Pathway 3: Local Disk Drag-and-Drop / File Picker (`Direct Local Model`)**:
   - Users can drag-and-drop an existing `.safetensors` file or model folder directly into the browser window or native app (or select via file picker).
   - On Web, utilizes `BlobSliceSource` (`docs/design/web_engine.md` §8.2) to read 64-bit byte ranges directly from the OS file handle via `FileReaderSync.readAsArrayBuffer(blob.slice(start, end))` into the WebGPU Direct-to-VRAM bridge **without copying 20 GB into browser storage first**, allowing instant zero-delay startup. Includes an optional _"Pin to Browser Storage (OPFS)"_ button.
4. **Pathway 4: Connect Remote Server / API (`flm-serve`, OpenAI, Ollama, Anthropic, Gemini)**:
   - Allows entering a remote base URL and API key reference (`keychain:...` or browser encrypted storage).
   - Provides a _"Test Connection & Discover Models"_ button that verifies latency and capabilities (`ToolCalling`, `Reasoning`, `MaxContext`) and enables immediate zero-VRAM cloud/LAN inference.
5. **Zero-Model Composer & Turn-Submission Guardrail (`hasReadyInferenceModel`)**:
   - When no local model is ready (`!modelState.hasActiveModel`) and no cloud/remote model is configured (`tierState.cloudCatalogueModels.isEmpty` and `settings.backendMode != InferenceBackendMode.remoteServer`), `ChatComposer` and `ChatNotifier.sendMessage` block raw turn submission (surfacing a clear `"Download or connect a model to start chatting"` status prompt and opening `OnboardingWizardModal`) instead of dispatching a turn to `UnconfiguredBackend::generate`.

### 21.3 Live Inference Speed & Hardware Telemetry HUD (`InferenceTelemetryEvent`)

Users must have continuous, transparent visibility into engine performance and resource consumption. During prefill, decode, and expert streaming, the engine emits `ChatEvent::InferenceTelemetry(InferenceTelemetryEvent)` at 10 Hz (and on every token boundary):

- **Prefill Metrics**: `prefill_tokens_per_sec` (`tok/s`), `prompt_tokens`, `time_to_first_token_ms` (`TTFT`).
- **Decode Metrics**: instantaneous and rolling EMA `decode_tokens_per_sec` (`tok/s`), `ms_per_token` (`TPOT`).
- **Memory & Streaming Metrics**:
  - Active VRAM allocated (`MB`) vs. hardware ceiling.
  - Host / Wasm Linear Memory RSS (`MB`).
  - MoE Expert Slot Pool Cache Hit Rate (`%`, measured live from `ResidencyManager::metrics()`).
  - Speculative Prerouter Hit Rate (`%`) and bytes streamed per token (`MB/tok`).
  - Active Execution Backend badge (`Vulkan GPU`, `WebGPU Direct-VRAM`, `CPU AVX2+SIMD`, or `Remote API`).
- Rendered as a sleek, non-intrusive **Live Speed Pill** in the chat header (`⚡ 42.8 tok/s | TTFT 180ms | Cache 96.4% | WebGPU`) that expands into the full Nerd Stats HUD on click.

### 21.4 Rich Interactive Tool Visualizations & Subagent UI (`ToolVisualizationPayload`)

Every agent tool execution and subagent event emits a strongly-typed `ToolVisualizationPayload` rendered natively in both Flutter (`app/`) and CLI (`flm chat` / `flm agent`):

1. **Browsed / Read File (`FileViewPayload` -> `CodeFilePreviewCard`)**:
   - Triggered by `view_file`, `read_file`, or `list_dir`.
   - Displays a collapsible card with the file path badge, line range (`L120–L185`), detected language icon, syntax-highlighted code snippet with line numbers, and a one-tap **"Open in Studio Workbench"** button.
2. **Edited / Created File (`FileDiffPayload` -> `DiffViewerCard`)**:
   - Triggered by `edit_file`, `replace_file_content`, or `write_to_file`.
   - Computes exact unified diff hunks (`before_content` vs `after_content`, `+added` / `-removed` line counters).
   - Renders an interactive **Unified / Side-by-Side Diff Viewer Card** with green/red line highlighting, line numbers, expand-context controls, and a one-click **"Revert Change"** button that restores the pre-edit snapshot.
3. **Interactive User Question (`QuestionRequestPayload` -> `ComposerActionDeck`)**:
   - Triggered when an agent or subagent invokes `ask_question(question, options, allow_multiple)`.
   - Renders an interactive card with selectable options (radio buttons or checkboxes), a custom write-in input box, and `Submit` / `Skip` buttons that resume the suspended Rust agent turn upon submission (`docs/agent_core.md` §12.2).
4. **Live Subagent Swarm Tree (`SubagentTreePayload` -> `SubagentTreeCard`)**:
   - Displays every spawned subagent in a live hierarchical tree showing:
     - Subagent `Role` badge and `RunId`.
     - Live status indicator (`Thinking`, `Executing Tool: edit_file`, `Awaiting User Question`, `Completed`, `Cancelled`).
     - Live token generation speed (`tok/s`), elapsed time, and collapsible live step log.
     - Individual **`[⏹ Stop Subagent]`** button per subagent (triggering `stop_run(subagent_id)` to cleanly cancel only that subagent and report `CancelledByUser` to the caller agent) alongside a global **`[⏹ Stop All]`** button.

### 21.5 Capability-Aware Multimodal Attachments, Trajectory Media Disk/DB Storage, Speech-to-Text `<SYSTEM>` Provenance Tagging, & Spoken Responses

To ensure multimodal input (photos/images and voice/audio) adapts intelligently to the active model's architecture (`flm-get` / `ModelModalityCapabilities` in `crates/flm-get/src/types.rs` and `UserInput::validate_modalities` in `crates/flm-chat/src/types/mod.rs`):

1. **Model Modality Discovery (`ModelModalityCapabilities` in `crates/flm-get/src/types.rs` & `ModelItem`)**:
   - Every model manifest and `HubSource` resolves `ModelModalityCapabilities { supports_vision, supports_audio, supports_thinking, supports_tools }`.
   - Multimodal checkpoints (e.g., `edge0-35b` / `Qwen3.6-35B-A3B` Vision+Audio) advertise `supports_vision: true, supports_audio: true`; text-only checkpoints (e.g., `edge0-8b` / `BailingMoeV3`) advertise `supports_vision: false, supports_audio: false`.
2. **2×2 Modality Routing Matrix (Vision vs. Voice/Audio)**:
   - **Photos & Images (`supports_vision`)**:
     - **`supports_vision == true`**: The composer `+` attachment sheet surfaces **Add Photo / Image** (`attach_photo_image_tile`). Attached images are persisted into the content-addressed disk/DB store (`AttachmentStore` in `crates/flm-chat/src/storage/attachments/mod.rs` and `AttachmentStoreService` in `app/lib/src/core/services/attachment_store_service.dart`), rendered inline inside the conversation trajectory (`MessageBubble` `Image.memory` preview), and include 1-click **Download (`downloadAttachment`)** and **Share (`shareAttachment`)** buttons so any trajectory image can be re-downloaded or shared at any time.
     - **`supports_vision == false`**: Photo / Image upload controls are **automatically hidden** in the UI (and rejected with `ChatError::UnsupportedModality` if passed via API) so the user cannot attach unsupported visual media to a text-only model, accompanied by a 1-click **Enable 35B Vision** switcher chip.
   - **Voice Recording & Audio Files (`supports_audio`)**:
     - **`supports_audio == true` (Native Audio Multimodal Model)**: Live voice recordings and attached `.wav` / `.mp3` / `.ogg` / `.flac` audio files are persisted in the trajectory DB (`AttachmentStore` / `AttachmentStoreService`), rendered as an inline audio player card in `MessageBubble` (with 1-click **Download** and **Share**), and passed natively to the model's audio encoder (`InputProvenance::NativeMultimodalAudio`).
     - **`supports_audio == false` (Text-Only or Vision-Only Model — Speech-to-Text Fallback via `VoiceDictationService`)**: Even when the active model does not accept native audio tensors, **both live microphone voice input AND `.wav`/`.mp3`/`.ogg`/`.flac` audio file attachments remain 100% supported**:
       - The original voice recording or audio file is **still stored in the trajectory DB (`AttachmentStore` / `AttachmentStoreService`)** and displayed as an interactive audio player in `MessageBubble` (playable, re-downloadable, and shareable).
       - A **Speech-to-Text engine** transcribes the speech into text (`InputProvenance::SpeechToText` in `crates/flm-chat/src/types/mod.rs`; voice settings schema in `crates/flm-config/src/voice.rs`). **Status, measured against the tree:**
         - **Implemented:** the platform seam `VoiceDictationService` (`app/lib/src/core/services/voice_dictation_service.dart`) with a Web implementation on the browser `SpeechRecognition` + `MediaRecorder` APIs (`voice_dictation_web.dart`); the `io` implementation (`voice_dictation_io.dart`) surfaces `Voice dictation is unavailable in this build` because no on-device engine is wired.
         - **Status: not implemented:** a first-party Rust speech-to-text crate (there is no such crate in `crates/`; quantized Whisper-tiny / Moonshine / SenseVoice over `gpu-compute` shaders and `symphonia` decoding are design intent only), offline `.wav`/`.mp3`/`.ogg`/`.flac` file transcription, `flm chat --voice` CLI dictation (no such flag in `crates/flm-cli/src/main.rs`), and the Flutter `speech_to_text` host plugin (not a dependency in `app/pubspec.yaml`). The Whisper-style encoder in `crates/flm-model/src/vision/audio.rs` serves the **native** audio path (`supports_audio == true`), not this fallback.
3. **Automatic `<SYSTEM>` Speech-to-Text Phonetic & Homophone Provenance Tag (`SPEECH_TO_TEXT_SYSTEM_TAG` / `ComposerState.speechToTextSystemTag`)**:
   - Whenever a prompt originates from Speech-to-Text (`InputProvenance::SpeechToText` in `crates/flm-chat/src/types/mod.rs` or `isFromSpeechToText == true` in `ComposerState`), `UserInput::effective_prompt_text()` and `ComposerState.buildSubmissionPrompt()` automatically prepend:

     ```xml
     <SYSTEM> The following text is from speech to text and may be misheard, assume it might be a similar sounding word, homophone, or codebase identifier. </SYSTEM>
     ```

   - Giving the LLM the explicit instruction to **"assume it might be a similar sounding word, homophone, or codebase identifier"** enables the agent to fuzzy-match phonetic near-misses (e.g., `"crate film stream"` $\rightarrow$ `crates/flm-stream`, `"whistle kernel"` $\rightarrow$ `WGSL kernel`) instead of failing on literal spelling, while the UI message bubble strips the raw XML tag and displays a clean **`Speech-to-Text (<SYSTEM> notice sent to agent)`** provenance badge.

4. **Optional Spoken Responses via `flutter_tts` (`TtsService` & `MessageActionsBar`)**:
   - `TtsService` (`app/lib/src/core/services/tts_service.dart`; on Web `window.speechSynthesis` in `tts_service_web.dart`; on `io` platforms `tts_service_io.dart` invokes a `flutter_tts`-named `MethodChannel` and falls back to the OS `say` (macOS) / `spd-say` (Linux) binaries — the `flutter_tts` plugin itself is **Status: not implemented** as a dependency, `app/pubspec.yaml` does not declare it, so Android/iOS/Windows have no speaking path today) strips markdown formatting, code fences, and `<think>` blocks before reading responses aloud.
   - Includes a 1-click **Auto-Speak (`composer_tts_auto_speak_toggle`)** toggle in `ChatComposer` (automatically speaking assistant replies when the user converses by voice) and an on-demand **Read Response Aloud (TTS) / Stop Speaking** action button on every assistant message in `MessageActionsBar`.

### 21.6 Desktop Workstation UI (`>= 1024 dp` — 6-Tab Right Workbench, Status Bar, & `⌘K` Command Palette)

On Desktop and wide Web viewports (`>= 1024 dp`), `AdaptiveScaffold` upgrades into a full keyboard-first **Desktop Workstation**:

1. **6-Tab Right Workbench (`DesktopInspector` & `DesktopWorkbenchTab`)**:
   - Unifies `Studio` (`⌘1` — interactive WebView & artifacts), `Files` (`⌘2` — `WorkspaceBrowser` with diff/change badges), `Diffs` (`⌘3` — `RecentChangesView` + `DiffView` with 1-click revert), `Timeline` (`⌘4` — `BranchGraphView` + `@turn:N` handles), `Agents` (`⌘5` — live `RunTreeSheet` subagent supervisor with individual stop buttons), and `Telemetry` (`⌘6` — `NerdStatsPanel` + `McpTrafficInspectorSheet`).
2. **28 dp Bottom `DesktopStatusBar`**:
   - Persistent IDE-grade footer surfacing Sidebar toggle (`⌘B`), Execution Path & Active Model badge, Thinking Mode quick-cycle (`Auto 2K` / `Deep 8K` / `Fast 0K`), Security Policy badge (`Standard` / `Anonymous` / `Yolo`), live `tok/s` & `TTFT`, Context window budget meter, `⌘K Palette` trigger, and 1-click Workbench tab switches (`⌘J` / `⌘\` Focus Mode).
3. **Unified `⌘K` Command Palette (`DesktopCommandPaletteDialog`)**:
   - Fuzzy-searchable command modal providing instant keyboard access to all workbench tabs, thinking modes, model switches, context compaction, and layout toggles.

---

## 22. Multi-Frontend Live Session Attachment, Mid-Trajectory Model Switcher, & Safety Approval Cards

### 22.1 Interactive Command & Path Safety Approval (`CommandApprovalCard`)

When an agent attempts an operation in the `AskUserApproval` tier (`docs/agent_core.md` §13.2—such as executing a mutation script, applying a destructive patch, or accessing network resources), execution suspends on `UserApprovalBroker` and renders a dedicated **`CommandApprovalCard`** inline in the chat stream and active turn header:

- Displays the parsed command/action AST, exact canonicalized target directory/paths, and a color-coded risk badge (`Low: Workspace File Edit`, `Medium: External Network / Package Install`, `High: Shell Script Mutation`).
- Provides one-click interactive governance buttons:
  - **`[✓ Allow Once]`**: Approves this specific invocation and resumes the suspended agent future immediately.
  - **`[✓ Allow Similar for Session]`**: Adds the normalized command/path pattern to the session's `SessionAllowlist` so subsequent identical tool calls proceed automatically.
  - **`[✕ Deny & Instruct]`**: Rejects execution and opens an optional inline reason box (`"Use git apply instead of sed -i"`) returned directly to the agent as a structured `ToolResult::DeniedByUser(reason)`.

### 22.2 Mid-Trajectory Model Switcher Pill & Unified 5-Tier `ActiveTierRoster` Badges

- **Live Model & Tier Switcher Pill**: The composer header displays the active `ActiveTierRoster` (`Tiny`, `Small`, `Large`, `SmallCloud`, `LargeCloud`) and `SmartTierScheduler` routing mode ([`docs/design/multi_model_orchestration.md`](multi_model_orchestration.md) §12). Selecting a specific local or remote/cloud model entry invokes `switch_conversation_model(new_model_id)` (`docs/agent_core.md` §14.1) mid-conversation.
- **Turn Lineage & Subagent Tier Badges**: Assistant bubbles and `SubagentTreeCard` nodes render the exact resolved model/tier pill (`[⚡ Small: edge0-8b · 68.4 tok/s]`, `[🧠 Large: edge0-35b · 21.2 tok/s]`, or `[☁️ LargeCloud: gemini-2.5-pro]`).

### 22.3 Multi-Frontend Live Session Attachment (`MultiFrontendSessionHub`)

Active conversations broadcast live updates over `EngineEventBus` so multiple browser tabs (coordinated via `navigator.locks` + `BroadcastChannel` leader-follower forwarding in `app/web/flm_worker.ts`), auxiliary panes, and `flm attach <conversation_id>` terminals render synchronized 10Hz token streaming, subagent tree status, and interactive `ComposerActionDeck` / `CommandApprovalCard` prompts concurrently.

---

## 23. Interactive WebView Micro-Apps, Dual-Mode DOM/Visual Inspector (`WebviewAutomationBridge`), & Mobile Superpowers

Full UX specification: [`docs/app_studio.md`](../app_studio.md) and [`docs/agent/mobile_and_system_tools.md`](../agent/mobile_and_system_tools.md).

### 23.1 Interactive HTML+JS+CSS Micro-App Studio & Autonomous DOM Automation (`WebviewAutomationBridge`)

Agents launch workspace HTML+JS+CSS apps inside the sandboxed Studio WebView (`flm-sandbox://` / Blob URL) injected with `__flm_inspector.js`:

1. **`webview_inspect_dom`**: Returns an Accessibility & Computed Box-Model Tree (`[ref=14] <button> rect=(x,y,w,h)`) with automated layout diagnostics (viewport overflow, element overlap, zero-size interactive elements) so text-only and VLM agents alike can inspect and fix CSS/layout bugs.
2. **`webview_get_logs`, `webview_act`, `webview_screenshot`**: Captures JS console/network errors, executes `click`/`type`/`eval_js`/`set_viewport`, and captures PNG screenshots for VLMs.

### 23.2 Pragmatic Mobile & Cross-Platform Capabilities (`MobileDeviceBridge`)

1. **`export_single_file_html`**: Inlines local `<link>` CSS, `<script>` modules, and SVG/canvas assets into a standalone `.html` file for AirDrop/Share Sheet export.
2. **Opt-In `ThermalThrottlePolicy`**: Defaults to `Off`; when enabled in `agent.toml`, downshifts tiers under high thermal/low battery (`<15%`).
3. **Standard W3C Sensor/Haptic Polyfills**: Polyfills `DeviceOrientationEvent`, `DeviceMotionEvent`, and `navigator.vibrate()` in sandboxed WebViews.
4. **Mobile OS Background Execution (`FerrislmForegroundService` vs. iOS `0xdead10cc` Defense)**:
   - **Android 14–17**: Headless Vulkan 1.2+ compute runs inside `FerrislmForegroundService` (`PARTIAL_WAKE_LOCK`); background transitions flush `HybridPrefixNode` state, issue `MADV_DONTNEED` on cold pages, and clamp `SlotPool` (`docs/android.md` §6.8).
   - **iOS 17–18**: `gpu_background_gate.block_submissions()` immediately awaits the single in-flight token (`<30 ms`) on `applicationWillResignActive`, checkpoints local-GPU turns to SQLite (`RunLifecycleState::SuspendedByOsBackground`), and forbids background Metal/Vulkan submissions.

### 23.3 Universal Crash-Safe & Cold-Start Resumption ("Resume All Stalled Chats" — `StalledRunRecoveryCoordinator`)

`TrajectoryRepository` journals `RunLifecycleState` (`ActiveGenerating`, `ActiveExecutingTool`, `AwaitingUserInput`, `PausedBackgroundLowRam`) before every step. On startup or foreground return, `StalledRunRecoveryCoordinator::scan_stalled_runs()` surfaces `StalledRunsBannerCard` (`flm resume --all`), restoring `HybridPrefixNode` KV/KDA snapshots in `<15 ms`, re-running idempotent tools, or verifying/reverting `pre_edit_snapshot_id` for non-idempotent tools.

### 23.4 Integrated Project File Explorer (`WorkspaceExplorerPane`) & One-Tap `.zip` Archive Share/Import (`BoxArchiveEngine`)

`WorkspaceExplorerPane` renders the live workspace tree with `[+]`/`[M]`/`[!]` badges and `CodeFilePreviewCard` / `DiffViewerCard`. `BoxArchiveEngine` (`crates/flm-box`) streams `.gitignore`-aware `.zip` archives (`export_workspace_zip` / `import_workspace_zip`) for one-tap iOS/Android Share Sheet and Web download/import.

### 23.5 Agent Web Browsing, Context-Budgeted DOM Distiller, JS Injection, & User Show/Hide WebView Window (`BrowserWorkbenchController`)

Governed by `BrowserAccessPolicy` (`LocalSandboxOnly` default vs opt-in `AllowWebBrowsing` with SSRF guards), `__flm_browser_distiller.js` prunes DOM snapshots to `<= 1,500 tokens` across `browser_open`, `browser_get_dom`, `browser_get_source`, `browser_eval_js`, and `browser_interact`, paired with the persistent Show/Hide WebView dock (`LiveWebViewDock`).

### 23.7 Modular App UI & CLI Tasks/Timers Inspector (`AsyncTasksAndTimersSheet` & `flm tasks`)

The header badge (`[⚡ N Tasks · ⏰ M Timers]`) opens `AsyncTasksAndTimersSheet` (and `flm tasks list|logs|cancel` in CLI), displaying the 64 KiB live `stdout`/`stderr` tail for background tools, active subagent steering inputs, scheduled timer countdowns, and `DurableOrchestrator::recover_system_state` cold-start banners.

---

## 24. Capability-Aware Multimodal Input, 3-Mode Spoken Response Policy (`TtsResponseMode`), & Unidirectional Rust `FlmConfig` Persistence

### 24.1 Capability-Aware Multimodal Composer, Trajectory DB Media Storage, & `<SYSTEM>` STT Homophone Notice

1. **Modality Inspection & Shared Rust Audio/Vision Core (`ModelModalityCapabilities`, `Track L115.C.4`)**:
   - `ChatComposer` gates image/video attachments on `supports_vision` (`AnyRes` `VisionEncoder` / 3D tubelets) and routes voice/audio across native `AudioEncoder` (`supports_audio == true`) or shared Rust STT transcription (`ChatApp::transcribe_audio` + `RustVadEngine` in `flm-ops` + `flm-chat`, [`docs/design/multimodal_tokenizer.md`](multimodal_tokenizer.md) §11.3).
2. **Content-Addressed `AttachmentStore` & `SPEECH_TO_TEXT_SYSTEM_TAG`**:
   - Media attachments are SHA-256 content-addressed in `AttachmentStore` with one-tap Re-Download/Share, and STT turns prepend `SPEECH_TO_TEXT_SYSTEM_TAG` (`<SYSTEM> The following text is from speech to text... </SYSTEM>`) in `UserInput::effective_prompt_text()`.

### 24.2 Three-State Spoken Response Policy (`[voice].tts_response_mode` — `TtsResponseMode`)

Configured in `crates/flm-config/src/voice.rs` (`TtsResponseMode::{WhenInputWasStt, AlwaysEnabled, AlwaysDisabled}`), driving `ChatApp::synthesize_speech_stream` (`AudioSpeechDecoder`) and `flutter_tts`.

### 24.3 Unidirectional Rust-Owned Configuration & Live Config Overview (`UI` $\to$ `Rust FlmConfig` $\to$ `Persisted agent.toml` $\to$ `UI Config Overview`)

All UI settings and security-policy mutations emit a typed `ConfigPatch` (`crates/flm-config/src/patch/mod.rs`) to `ConfigService::apply` (`crates/flm-chat/src/app/config_service.rs`), which validates (`#[serde(deny_unknown_fields)]`), persists `agent.toml` with layer-preserving `toml_edit`, re-evaluates 5-layer provenance (`ProvenanceTracker`), hot-reloads both `ToolRegistry` and `Policy` in `ChatApp`, and broadcasts `ConfigOverviewSnapshot` / `ConfigOverviewDto` (`docs/design/persistence_and_resume.md` §8.4).

---

### 24.4 Shrunken Trajectory File Pills, Interactive Syntax-Highlighted Diff Viewer (`InteractiveFileDiffModal`), & Tap-Any-Line Review Comments (`LineCommentAnchor`)

To eliminate visual clutter from routine agent file reads (`read_file`, `view_file`, `fs_read`, `cat`, `grep`, `search_files`, `list_dir`) and file mutations (`edit_file`, `write_file`, `fs_write`, `patch`) while maximizing code review ergonomics:

1. **Shrunken 1-Line File Tool Pills (`CompactFileToolPill` in `app/lib/src/features/tool/presentation/tool_card.dart`)**:
   - Whenever `FileToolInspectionMetadata.isFileOrSearchTool(tool.name)` is true, `ToolCard` collapses the tool execution into a sleek single-line pill (`Key('compact_file_pill_${tool.id}')`) displaying:
     - Action verb + filename basename (`Read slots.rs` or `Edited slots.rs`),
     - Line range badge (`L1–15`),
     - Diff line count badges (`+2` emerald additions and `-1` crimson deletions) for file edits,
     - `🔍 Diff & Comment` inspect pill and one-tap `@ref` button.
2. **Tappable Syntax-Highlighted File & Agent Diff Modal (`InteractiveFileDiffModal` in `app/lib/src/features/tool/presentation/interactive_file_diff_modal.dart`)**:
   - Tapping any compact file pill opens `InteractiveFileDiffModal` (`Key('interactive_file_diff_modal')`), which renders the full file or unified patch with:
     - **Multi-language syntax highlighting** (keywords, Rust/Dart/TS types, strings, numeric literals, comments),
     - **Agent diff highlighting**: `+` green background/left-border for lines added by the agent and `-` red background/left-border for lines removed by the agent,
     - **Interactive filter chips**: `All (File + Diff)`, `Agent Diff Only (+ / -)`, and `Clean File`.
3. **Tap-Any-Line Review Commenting Linked to Next Reply (`LineReviewComment` & `flm_chat::types::LineCommentAnchor`)**:
   - Tapping any line `L` (`Key('file_line_row_$L')`) inside `InteractiveFileDiffModal` expands an inline comment editor (`Key('inline_line_comment_input_$L')` + `Key('submit_line_comment_button_$L')`).
   - Submitting a comment attaches a strongly-typed `LineReviewComment` (`filePath`, `lineNumber`, `lineContent`, `comment`) to `ComposerState.lineComments` (`app/lib/src/features/composer/providers/composer_provider.dart`) and renders a removable context chip (`Key('composer_line_comment_${comment.id}')`) in `ChatComposer`.

   - When the user sends their next reply, `ComposerState.buildSubmissionPrompt()` and Rust `UserInput::effective_prompt_text()` (`crates/flm-chat/src/types/mod.rs`) inject a structured `<code_review_comments>` block:

     ```xml
     <code_review_comments>
     - file: `crates/flm-stream/src/slots.rs`, line: 3
       code: `+     max_slots: AtomicUsize,`
       comment: Ensure active_slots is atomic or guarded by Mutex
     </code_review_comments>
     ```

   - In `MessageBubble` (`app/lib/src/features/chat/presentation/message_bubble.dart`), the raw `<code_review_comments>` XML is stripped from the displayed prose and rendered as interactive `[💬 slots.rs:3 — "comment"]` badges (`Key('sent_line_comment_${path}_${line}')`) that reopen the syntax-highlighted diff viewer at that exact line when tapped.

---

### 24.5 Canonical Models, Zero-Overhead `TurnNerdStats` MoE Heatmap, Per-Message Model Override & Settings Allowlist, and Android Native Bridge

1. **Canonical Models & Zero-Hardcoded Telemetry (`flm_common::telemetry`)**:
   - All frontends (`flm-cli` and Flutter `app/`) share canonical model IDs (`edge0-8b`, `edge0-35b`, `edge0-9b`) and live OS telemetry (`HostSystemTelemetry::probe()` reading `/proc/meminfo`, `/proc/self/status` `VmRSS`/`VmHWM`, and `statvfs` disk free bytes) without any hardcoded mock strings.
   - `InferenceWaitingIndicator` streams live `LiveInferencePhase` events (`PrefillingPrompt`, `RoutingMoE`, `ExecutingTool`, `SynthesizingTokens`) directly from the Rust engine.
2. **Zero-Overhead Turn Nerd Stats & 2D Active MoE Experts Heatmap (`TurnNerdStats` & `TurnNerdStatsModal`)**:
   - Every completed assistant turn records `TurnNerdStats` (`crates/flm-chat/src/turn/nerd_stats.rs`) in $O(1)$ host memory with zero GPU compute or shader overhead:
     - **Model & Quantization**: exact model ID (`edge0-8b`) and weight format (`Q4_K_M affine group=64`),
     - **2D Active MoE Experts Heatmap (`expert_heatmap: Vec<Vec<u32>>`)**: `num_layers × num_experts` matrix accumulated during CPU/host top-$k$ router dispatch,
     - **Per-Layer Execution Latency Breakdown (`layer_timings: Vec<LayerTimingBreakdown>`)**: per-layer microsecond splits (`attention_us`, `moe_routing_us`, `moe_dispatch_us`, `repair_io_us`),
     - **Memory & Disk Streaming**: `experts_loaded_from_disk_count`, `bytes_streamed_from_disk`, `peak_rss_bytes` (`VmHWM`), and `peak_vram_bytes`.
   - In the UI, `StatsPopover` renders top-level cards plus a **`[🔬 Deep Introspection: 2D MoE Heatmap & Layer Timings]`** button that opens `TurnNerdStatsModal` (`app/lib/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart`) with an interactive tappable 2D layer × expert matrix and stacked layer latency bar chart. `flm-cli` renders an ASCII 2D heatmap and timing table via `TurnNerdStats::format_cli_report()`.
3. **Per-Message Model Picker & User-Gated Settings Allowlist (`[routing].allowed_models`)**:
   - Users can select a per-message model override (`UserInput.model_override`) in `ChatComposer` via the model picker pill (`Key('composer_model_picker_pill')`), choosing between `Auto (Complexity Router)` or any model permitted by `[routing].allowed_models`.
   - Both user-submitted turns and inter-agent messages (`AgentMailboxHub::send_message_with_model(..., target_model_override)`) are strictly validated against `RoutingSection::is_model_allowed(id)` (`crates/flm-config/src/schema/mod.rs`). Disallowed models return `MailboxError::ModelNotAllowedBySettings`.
   - `SettingsScreen` (`app/lib/src/features/settings/presentation/settings_screen.dart`) provides live toggles (`Key('allowed_model_toggle_<id>')`) that persist directly to `FlmConfig`.
4. **Android Native `MainActivity.kt` Architecture & Kotlin Hygiene (`scripts/check_kotlin.py`)**:
   - `MainActivity.kt` (`app/android/app/src/main/kotlin/com/ferrislm/app/MainActivity.kt`) is required on Android for two native OS bridges that Dart/Rust cannot register alone:
     - **`ai.ferrislm.app/service` (`FerrislmForegroundService`)**: Promotes active LLM inference turns and subagent runs to an Android Foreground Service with a persistent notification so Android `lmkd` does not kill the process when the user switches apps.
     - **`com.ferrislm.app/memory_limiter` (`ComponentCallbacks2.onTrimMemory`)**: Forwards kernel memory pressure signals (`TRIM_MEMORY_RUNNING_CRITICAL`) directly to the Rust engine to immediately evict cold MoE expert pages before an OS OOM kill.
   - `scripts/check_kotlin.py` enforces package/directory parity, PascalCase class naming, zero wildcard imports, and 4-space indentation, wired into `just lint-kotlin` and `just fmt-kotlin`.

### 24.6 Storage & Space Analyzer Workbench (`flm-chat::storage_analyzer` & File Manager Sub-Tab)

- **Rust Engine (`crates/flm-chat/src/storage/storage_analyzer/mod.rs`)**:
  - `ChatApp::inspect_storage_breakdown(&StorageQueryFilter)` computes an itemized `StorageBreakdownReport` across five `StorageResourceCategory` buckets:
    1. `WorkspaceFile`: Recursive walk of all mounted `WorkspaceRootAccess::NativeFs` project directories with byte sizes and modification ages.
    2. `Trajectory`: Per-conversation `redb` footprint across `TABLE_SNAPSHOTS` (distinguishing `FLMZ` LZ4-compressed snapshots vs raw JSON), `TABLE_EVENTS`, `TABLE_CHECKPOINTS`, and `TABLE_BOOKMARKS`, estimating ~65% compression savings for uncompressed snapshots.
    3. `MediaAttachment`: `AttachmentStore` blob enumeration cross-referenced against active conversation message references (`ref_count`, `is_orphaned`).
    4. `Database`: Physical `.redb` files (`trajectories.redb`, `file_access_ledger.redb`, etc.) vs logical payload bytes to expose B-Tree page slack reclaimable via `redb::Database::compact()`.
    5. `ModelCache`: Local model weights (`models_dir`) with per-file size and age.
  - `ChatApp::clean_storage_items(StorageCleanupRequest)` executes targeted item deletion (`file:...`, `traj:...`, `blob:...`, `model:...`), lossless `FLMZ` trajectory compression (`compress_trajectories_instead_of_delete`), bulk age/size pruning (`bulk_older_than_days`, `bulk_min_size_bytes`), orphaned attachment GC (`prune_orphaned_blobs`), and `redb` B-Tree compaction (`compact_databases`).
  - Exposed across FFI via `inspect_app_storage_json` and `clean_app_storage_json` (`crates/flm-ffi/src/api/workspace/mod.rs`).
- **Flutter File Manager & Settings Integration (`app/lib/src/features/project/presentation/storage_analyzer_workbench.dart`)**:
  - Reuses the File Manager (`FilesAndScriptsScreen` -> `FilesWorkspaceSubTab.storage`, `WorkspaceBrowser` header action button, and Settings `StorageGauge` `"Inspect & Clean Space"` modal launcher).
  - Surfaces a proportional category usage bar, category filter chips, quick age/size filter presets (`> 1 MiB`, `> 10 MiB`, `Older than 7d`, `Older than 30d`, `Reclaimable / Orphans`), sort controls (`Largest First`, `Most Reclaimable`, `Oldest First`, `Newest First`, `Name A-Z`), and one-click `Smart Clean (>30d & Orphans)` and `Compress Trajectories (FLMZ)` actions.

### 24.7 Ferris Game Suite & Reef Foundry Calm Persistent Sandbox (`Track L156.G.3`)

- **Calm Persistent Sandbox Default (`app/lib/src/features/ferris_game/presentation/ferris_reef_foundry_view.dart`)**:
  - `FerrisReefFoundryView` defaults to `enableTideRunTimer = false` so the persistent `game.gridTiles` Ocean Reef sandbox never auto-starts a background `_tideRunState` station-overflow timer in `initState()` or unexpectedly overlays `ReefTideDraftModal` / `ReefTideRunEndCard` during sandbox building. Timed Tide Runs remain explicitly opt-in (`enableTideRunTimer: true`).
- **Idle Yield Header Telemetry (`app/lib/src/features/ferris_game/presentation/{reef_foundry_header_bar,reef_foundry_status_pills}.dart`)**:
  - When `tideRunState == null`, `ReefFoundryHeaderBar` and `ReefTideRunHeaderPill` surface analytical passive yield (`+$shellsPerMin Shells/m · +$sparksPerMin Sparks/m` on wide viewports and `+${shellsPerMin}sh · +${sparksPerMin}sp/m` on compact viewports, avoiding `/min` collision with the primary `+X/min` step badge).
- **Focus-Before-Rotate Station Tap Ergonomics (`app/lib/src/features/ferris_game/providers/ferris_game_grid_extension.dart`)**:
  - First tap on an unfocused occupied station calls `inspectOccupiedTile(index)`, focusing and inspecting the station without mutating its stream direction. A second tap on the already-focused station, tapping the header `Rotate` pill (`FerrisGameConstants.rotateNodeButtonKey`), or pressing `R` invokes `rotateGridTile(index)` to rotate 90° clockwise.

---

## 25. Context Ledger, Sampling Policy & Chat-Template Resolution

Split into [Context Ledger, Sampling Policy & Chat-Template Resolution](context_and_sampling.md) to keep this
file under the `1200`-line limit. It specifies the `ContextCapacity` tri-state, the tokenizer-measured
`ContextLedger`, the `SamplingPolicy::resolve` precedence chain, fallible `ChatTemplateStyle::resolve`, the
six-surface projection contract, and the honest-unmeasured rendering rule (`Track L114`).
