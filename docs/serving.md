# Serving ferrisLM — `flm-serve` and `flm-runtime`

Reference manual for the HTTP / WebSocket serving layer specified in
DESIGN.md §15–docs/design/serve.md §16 and delivered per
docs/design/application_surface.md §20. `DESIGN.md` is the source of
truth; this page is the operator- and client-facing elaboration of it.

---

## 0. Overview & Status

`crates/flm-serve` is an `axum` + `tokio` HTTP, SSE, and WebSocket server backed by `crates/flm-runtime`, `crates/flm-chat`, and `crates/flm-agent`. It exposes multiple wire protocols on a single port with constant-time SHA-256 bearer-token authentication, per-key rate and token-budget quotas, CIDR-aware `X-Forwarded-For` attribution, CORS and WebSocket `Origin` validation, `ReplayStreamSlot` reconnect buffering, optional `rustls` TLS, and graceful shutdown.

| Component                                      | State           | Details                                                                                                                                                                        |
| :--------------------------------------------- | :-------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `flm-serve` (`axum`)                           | **Implemented** | Single-port HTTP/SSE/WebSocket server (`crates/flm-serve`)                                                                                                                     |
| `flm-runtime` scheduler & sessions             | **Implemented** | Multi-session worker, queue admission, cancellation, and prefix caching (`crates/flm-runtime`)                                                                                 |
| OpenAI, Anthropic, Gemini, Ollama, `llama.cpp` | **Implemented** | `/v1/chat/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`, `/v1/messages`, `/api/chat`, `/api/generate`, `/v1beta/...`, `/completion`, `/tokenize`, `/v1/rerank` |
| WebSocket `ChatEvent` stream & MCP             | **Implemented** | `/ws/v1/chat` and `POST /mcp`                                                                                                                                                  |
| `MockBackend` (`flm-testkit`)                  | **Implemented** | Hermetic unit/integration test backend                                                                                                                                         |

---

## 1. Layering

`flm-serve` is **layer 10** and is **GPU-free**. It joins the no-GPU list enforced by
[`python3 scripts/check_layering.py`](../scripts/check_layering.py). Only
`flm-runtime` (layer 7) links `gpu-compute`.

```mermaid
graph LR
    C["client\ncurl · SDK · Open WebUI · app"] -->|HTTP/WS| S
    S["flm-serve\nroutes · DTO · SSE · auth · metrics"] --> CH
    CH["flm-chat\nChatApp · ChatEvent"] --> AG
    AG["flm-agent\nInferenceBackend trait"] --> RT
    AG -.-> MK["MockBackend\n(flm-testkit)"]
    RT["flm-runtime\nqueue · sessions · GPU worker"] --> EN["flm-engine"]
    style S fill:#d4edda,stroke:#28a745
    style CH fill:#d4edda,stroke:#28a745
    style AG fill:#d4edda,stroke:#28a745
    style MK fill:#d4edda,stroke:#28a745
    style RT fill:#f8d7da,stroke:#dc3545
    style EN fill:#f8d7da,stroke:#dc3545
```

Green = builds and tests with no Vulkan device. Red = needs a device. Every test in §17
runs against `MockBackend`, which is why the whole surface is testable before L13.

---

## 2. Quick start

### 2.1 Flags

`flm serve` accepts `model_dir` alongside CLI overrides that merge on top of `[server]` and `[[server.tokens]]` loaded from `agent.toml` / `agent.local.toml` (`crates/flm-cli/src/cmd/serve/mod.rs`):

| Flag                     | Default       | Meaning                                                                                                                      |
| ------------------------ | ------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `--host <addr>`          | `127.0.0.1`   | Bind address. Non-loopback requires auth — §12                                                                               |
| `--port <u16>`           | `8080`        | Listen port. `0` binds an ephemeral port (used by tests)                                                                     |
| `--slots <n>`            | auto-detected | Override number of GPU expert LRU cache slots (`SlotSizingDecision::HonourRequested`)                                        |
| `--api-key <spec>`       | none          | Bearer token or named quota spec (`name:secret:rpm=60;tpm=100000;daily=500000;budget=1000000;max_tokens=2048;concurrency=2`) |
| `--rate-limit-rpm <u32>` | `None`        | Per-client / global fallback rate limit in requests per minute                                                               |
| `--arch <id>`            | auto-detected | Explicit model architecture identifier override                                                                              |

### 2.2 Environment variables

Env-var **names** are `const &str` in the crate that reads them (AGENTS.md §4).

| Variable                | Read by                     | Purpose                                                                        |
| ----------------------- | --------------------------- | ------------------------------------------------------------------------------ |
| `FLM_API_KEY`           | `flm-config::server_config` | Default bearer key when `[server].api_key` is absent                           |
| `FLM_TOKEN_<NAME>`      | `flm-config::server_config` | Secret resolution for `[[server.tokens]]` entry `<name>` (`env:VAR` or `.env`) |
| `RUST_LOG`              | `flm-cli`                   | `tracing` filter; see the log-hygiene rule in §12                              |
| `FLM_TEST_REAL_WEIGHTS` | `flm-testkit`               | Opt-in for real checkpoints; never set in CI defaults                          |

> [!IMPORTANT]
> Prefer storing tokens in `agent.local.toml` (`[secrets]`) or `.env` via `token = "env:FLM_TOKEN_PEER"` rather than passing raw secrets on `argv`, as `argv` lands in shell history and `ps` output (docs/design/serve.md §16.7).

### 2.3 Config file (`agent.toml` / `agent.local.toml`)

`flm serve` automatically loads `FlmConfig` via `ConfigLoader` (`crates/flm-config/src/server_config.rs`) and converts `[server]` and `[[server.tokens]]` into `ServeConfig::from_flm_config` (`crates/flm-serve/src/config.rs`):

```toml
# agent.local.toml — [server] and per-token [[server.tokens]] quotas
[secrets]
FLM_TOKEN_PEER = "flm_sk_peer_9f8e7d6c5b4a3210"

[server]
host = "127.0.0.1"
port = 8080
require_auth = true
rate_limit_rpm = 120
rate_limit_burst = 20
default_max_tokens = 2048
max_tokens_cap = 8192
cors_origins = ["http://localhost:5173"]

[[server.tokens]]
name = "peer-client"
token = "env:FLM_TOKEN_PEER"
rpm = 60
tpm = 120000
daily_token_budget = 1000000
total_token_budget = 5000000
max_tokens_per_request = 4096
max_concurrent_requests = 2
allowed_models = ["edge0-8b"]
allow_mcp = true
```

### 2.4 Worked examples

Non-streaming chat completion:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer $FLM_API_KEY' \
  -d '{
    "model": "edge0-8b",
    "messages": [{"role": "user", "content": "Capital of France?"}],
    "max_tokens": 32,
    "temperature": 0.0
  }'
```

Streaming, with a usage chunk and a pinned session:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-flm-session: conv-7f3a' \
  -d '{
    "model": "edge0-8b",
    "messages": [{"role": "user", "content": "Write a haiku."}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

Tools (the client executes; the server never does — §8):

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -d '{
  "model": "edge0-8b",
  "messages": [{"role": "user", "content": "Weather in Oslo?"}],
  "tools": [{"type": "function", "function": {
    "name": "get_weather",
    "parameters": {"type": "object",
      "properties": {"city": {"type": "string"}},
      "required": ["city"]}}}],
  "tool_choice": "auto",
  "parallel_tool_calls": false
}'
```

Structured output — rejected with `400` if the backend reports
`BackendCaps::constrained_decoding == false`, never answered best-effort:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -d '{
  "model": "edge0-8b",
  "messages": [{"role": "user", "content": "Parse: Ada, 36, Oslo"}],
  "response_format": {"type": "json_schema", "strict": true,
    "json_schema": {"name": "person", "schema": {"type": "object",
      "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
      "required": ["name", "age"], "additionalProperties": false}}}
}'
```

Ollama-compatible (NDJSON, **not** SSE) and `llama.cpp`-server subset:

```bash
curl -N http://127.0.0.1:8080/api/chat -d '{
  "model": "edge0-8b",
  "messages": [{"role": "user", "content": "hi"}],
  "stream": true
}'

curl -s http://127.0.0.1:8080/completion \
  -d '{"prompt": "def fib(n):", "n_predict": 64, "stream": false}'
```

---

## 3. Endpoint surface

`/v1` — OpenAI (docs/design/serve.md §16.2):

| Endpoint                                | Support  | Notes                                                 |
| --------------------------------------- | -------- | ----------------------------------------------------- |
| `GET /v1/models`, `GET /v1/models/{id}` | ✅       | One entry per loaded model dir; `owned_by: "flm"`     |
| `POST /v1/chat/completions`             | ✅       | Streaming + non-streaming; see §5                     |
| `POST /v1/completions`                  | ✅       | No chat template applied                              |
| `POST /v1/embeddings`                   | ❌ `501` | No embedding head. A clear error beats a wrong vector |
| `POST /v1/responses`                    | ⏳       | Superset of the WS protocol; after M17                |

`/api` — Ollama (NDJSON): `GET /api/tags` · `POST /api/show` · `POST /api/chat` ·
`POST /api/generate` · `GET /api/version`. **`POST /api/pull` is a deliberate error**:
models come from `flm fetch` / `flm repack`, and downloading 4.6 GB because a client
asked is not acceptable behaviour.

`/` — `llama.cpp`-server subset: `GET /health` · `GET /props` · `POST /tokenize` ·
`POST /detokenize` · `POST /completion` · `GET /slots`.

ferrisLM-native, Google Gemini `v1beta`, & MCP (`UniversalPeerNode`):

| Endpoint                                            | Purpose                                                                                               |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `GET /ws/v1/chat`                                   | The full `ChatEvent` protocol (§9) — what the Flutter app uses remotely                               |
| `GET /v1/flm/quotas`                                | Per-token quota policies and live usage (`rpm`, `tpm`, 24h & lifetime token budgets, active leases)   |
| `GET /v1/flm/stats`                                 | SSE `StatsFrame` stream for the nerd panel (docs/design/application_surface.md §19.7)                 |
| `GET /metrics`                                      | Prometheus text format (§13.1)                                                                        |
| `GET /healthz` / `GET /readyz`                      | Liveness vs "model loaded and a slot is free"                                                         |
| `GET /v1/flm/capabilities`                          | `BackendCaps` + device/feature report                                                                 |
| `POST /v1beta/models/{model}:streamGenerateContent` | Google Gemini `v1beta` Native SSE (`UniversalPeerNode`, authenticated via `x-goog-api-key` or Bearer) |
| `POST /mcp`                                         | JSON-RPC 2.0 Model Context Protocol (`initialize`, `tools/list`, `tools/call`; gated by `allow_mcp`)  |

---

## 4. Error model

One envelope, OpenAI-shaped, produced by `flm-serve::error::ApiError`:

```json
{
  "error": {
    "message": "n>1 is not supported: it multiplies KV and expert residency",
    "type": "invalid_request_error",
    "param": "n",
    "code": "unsupported_parameter"
  }
}
```

| HTTP   | `type`                  | When                                                                  |
| ------ | ----------------------- | --------------------------------------------------------------------- |
| `400`  | `invalid_request_error` | Malformed JSON, unsupported field, prompt over budget                 |
| `401`  | `authentication_error`  | Missing or wrong bearer token                                         |
| `403`  | `permission_error`      | Origin not in the CORS allowlist; disabled route                      |
| `404`  | `invalid_request_error` | Unknown model id or unknown route                                     |
| `413`  | `invalid_request_error` | Body over `MAX_BODY_BYTES`, rejected before tokenisation              |
| `429`  | `rate_limit_error`      | Queue depth exceeded, or the token bucket is empty; `Retry-After` set |
| `499`¹ | —                       | Client disconnected; logged, not sent (§11)                           |
| `500`  | `internal_error`        | Engine or store failure. Never leaks a `Debug` string                 |
| `501`  | `invalid_request_error` | `/v1/embeddings` and other structurally unsupported routes            |
| `503`  | `internal_error`        | `/readyz` negative: model not loaded, or shutting down                |

¹ Non-standard, log-only, following nginx convention. Nothing is written to a socket
that is already gone.

> [!IMPORTANT]
> **Unsupported means refused.** A field ferrisLM cannot honour is a `400` naming the field
> in `param`, never a silent default. This mirrors conformance gate **C2** in DESIGN
> §14.12 and is the same rule that governs checkpoint config parsing.

---

## 5. `POST /v1/chat/completions` — request schema

| Field                                   | Type             | Default                 | Clamp / rule                                                   | Unsupported →                           |
| --------------------------------------- | ---------------- | ----------------------- | -------------------------------------------------------------- | --------------------------------------- |
| `model`                                 | string           | the single loaded model | Must match a `/v1/models` id                                   | `404` `model_not_found`                 |
| `messages`                              | array            | required                | ≤ `MAX_MESSAGES`; roles `system`/`user`/`assistant`/`tool`     | `400`                                   |
| `messages[].content`                    | string \| parts  | required                | Text parts only; image parts reserved                          | `400` `unsupported_content_part`        |
| `stream`                                | bool             | `false`                 | —                                                              | —                                       |
| `stream_options.include_usage`          | bool             | `false`                 | Emits the final usage chunk (§7)                               | —                                       |
| `max_tokens`                            | int              | `DEFAULT_MAX_TOKENS`    | `min(value, --max-tokens-cap)`, silently clamped **down** only | —                                       |
| `max_completion_tokens`                 | int              | —                       | Alias for `max_tokens`; both set ⇒ `400`                       | `400`                                   |
| `temperature`                           | f32              | `DEFAULT_TEMPERATURE`   | `[0.0, 2.0]`; out of range ⇒ `400`                             | —                                       |
| `top_p`                                 | f32              | `1.0`                   | `(0.0, 1.0]`                                                   | —                                       |
| `top_k`                                 | int              | backend default         | `≥ 1`                                                          | —                                       |
| `seed`                                  | u64              | random                  | Deterministic only on the CPU reference path today             | —                                       |
| `stop`                                  | string \| array  | none                    | ≤ 4 sequences, matched on decoded text                         | `400` if > 4                            |
| `logprobs` / `top_logprobs`             | bool / int       | `false` / —             | `top_logprobs ≤ 5`                                             | `400` above 5                           |
| `tools`                                 | array            | none                    | JSON Schema per tool; §8                                       | `400` if schema invalid                 |
| `tool_choice`                           | string \| object | `"auto"`                | `none` \| `auto` \| `required` \| named                        | `400`                                   |
| `parallel_tool_calls`                   | bool             | `true`                  | `false` forces at most one call                                | —                                       |
| `response_format`                       | object           | `{"type":"text"}`       | `text` \| `json_object` \| `json_schema`                       | `400` if caps lack constrained decoding |
| `user`                                  | string           | none                    | Ignored, accepted for SDK compatibility                        | —                                       |
| `n`                                     | int              | `1`                     | **Only `1`**                                                   | `400` `unsupported_parameter`           |
| `best_of`                               | int              | —                       | Unsupported                                                    | `400`                                   |
| `logit_bias`                            | map              | —                       | Unsupported over the 157 k vocab                               | `400`                                   |
| `frequency_penalty`, `presence_penalty` | f32              | `0.0`                   | Accepted only at `0.0` until implemented                       | `400` if non-zero                       |

`n > 1` multiplies both the KV cache _and_ expert residency. Refusing is cheaper than
degrading a streaming-expert engine silently (docs/design/serve.md §16.2).

Request headers:

| Header                                     | Required        | Meaning                                                    |
| ------------------------------------------ | --------------- | ---------------------------------------------------------- |
| `Authorization: Bearer <key>`              | when configured | Constant-time comparison against `ApiKeyRing` (§12)        |
| `x-goog-api-key: <key>` / `x-api-key: <k>` | alternative     | Accepted alongside `Authorization: Bearer` for Gemini/SDKs |
| `Content-Type: application/json`           | yes             | Anything else ⇒ `415`                                      |
| `x-flm-session: <id>`                      | no              | Pins a session for prefix reuse (§10.2)                    |
| `x-request-id: <id>`                       | no              | Echoed back; correlates logs (§13.3)                       |

Response headers: `x-request-id`, `x-flm-session` (the id actually used),
`x-flm-client-name` (authenticated token name), `x-flm-quota-used-tokens` (cumulative tokens consumed by this token),
`x-flm-quota-remaining-tokens` (remaining daily or lifetime token budget),
`x-flm-queue-position` on an accepted-but-queued request, `Retry-After` on `429`.

### 5.1 Non-streaming response

```json
{
  "id": "chatcmpl-0000000001",
  "object": "chat.completion",
  "created": 1757728000,
  "model": "edge0-8b",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": " Paris." },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10 }
}
```

`finish_reason` ∈ `stop` · `length` · `tool_calls` · `content_filter` (never emitted) ·
`cancelled` (ferrisLM extension, disconnect or `stop`) · `loop_detected` (agent budget,
docs/design/application_surface.md §17.3). The two extensions are only reachable on the WS and agent paths; the
OpenAI path maps them to `stop` with the true reason carried in the final `Done` event.

---

## 6. Sampling clamps

| Parameter     | Source of the clamp                                                                             | Behaviour at the boundary                                                                                |
| ------------- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `max_tokens`  | `--max-tokens-cap`                                                                              | Clamped down, reported as `finish_reason: "length"`                                                      |
| Prompt length | `ModelConfig` context (4k, docs/design/target_model.md §2.7) minus the `max_tokens` reservation | `400` before tokenisation where the byte estimate already exceeds it; `400` after tokenisation otherwise |
| Wall clock    | `--request-timeout`                                                                             | Stream ends with `finish_reason: "length"` and a logged timeout                                          |
| Body size     | `MAX_BODY_BYTES` (1 MiB)                                                                        | `413`, before any parsing work                                                                           |

> [!NOTE]
> **T2 still applies over the wire.** The first generated token after prefill is greedy
> (DESIGN trap T2, [architecture.md §5](../docs/architecture.md)),
> regardless of `temperature`. This is engine behaviour, not a server knob, and it means
> a `temperature: 2.0` request is still deterministic in its first token.

---

## 7. SSE wire format

Response headers for `stream: true`:

```text
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Connection: keep-alive
X-Accel-Buffering: no
```

`X-Accel-Buffering: no` is not optional behind nginx — without it the proxy buffers the
whole stream and the client sees one burst at the end (§14.2).

Framing is `data: {json}\n\n`. A `: keepalive\n\n` comment is emitted every
`SSE_KEEPALIVE_SECS` (**15**) of silence so intermediaries do not time the connection
out. The stream ends with `data: [DONE]\n\n`.

Chunk sequence for a turn that calls one tool:

```text
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1757728000,
       "model":"edge0-8b","choices":[{"index":0,
       "delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,
       "id":"call_a1","type":"function",
       "function":{"name":"get_weather","arguments":""}}]},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,
       "function":{"arguments":"{\"city\":"}}]},"finish_reason":null}]}

data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,
       "function":{"arguments":"\"Oslo\"}"}}]},"finish_reason":null}]}

: keepalive

data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}

data: {...,"choices":[],"usage":{"prompt_tokens":41,"completion_tokens":18,
       "total_tokens":59}}

data: [DONE]
```

Rules pinned by `test_sse_stream_shape` and `test_tool_call_streaming`:

1. The **first** chunk carries `delta.role` and an empty `delta.content`.
2. `tool_calls[].index` is **stable** for the lifetime of a call; `id`, `type` and
   `function.name` appear once, on the first delta for that index; `arguments` is a
   string built by concatenating deltas, and is **not** valid JSON mid-stream.
3. `finish_reason` is non-null exactly once, on the penultimate content chunk.
4. The usage chunk exists **only** when `stream_options.include_usage` is true, has an
   empty `choices` array, and comes after the `finish_reason` chunk.
5. `[DONE]` is always last, and is a literal, not JSON.
6. A `Delta` is **never** invalid UTF-8: the detokeniser buffers partial codepoints and
   BPE byte-fallback sequences before they cross the wire (docs/design/serve.md §16.3, docs/design/application_surface.md §19.4).
7. Reasoning (`<think>`) content goes to `delta.reasoning_content`, never to
   `delta.content`, and is never fed back into the next prompt.

The Ollama surface uses the same event ordering but **NDJSON**: one JSON object per
line, no `data:` prefix, no `[DONE]`, terminated by an object with `"done": true`.

---

## 8. Tools and structured output

| Rule                                                                                      | Consequence                                                                                                                                                                |
| ----------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Request `tools[]` → `flm-agent::ToolSpec` → rendered into the prompt by the chat template | Needs L15.4: the Bailing template has no tool syntax today ([`chat_template.rs`](../crates/flm-tokenizer/src/chat_template.rs) renders `<role>` blocks and `<think>` only) |
| **In OpenAI mode the server never executes a tool**                                       | The client executes and posts back a `role: "tool"` message. That is the protocol                                                                                          |
| Server-side execution exists **only** over the WebSocket                                  | Because only there is there an approval round-trip and a permission model (docs/design/application_surface.md §17.2)                                                       |
| `parallel_tool_calls: false`                                                              | At most one call per turn                                                                                                                                                  |
| `json_schema` + `strict: true`                                                            | Constrained decoding (docs/design/application_surface.md §17.4). If unavailable ⇒ `400`, never best-effort                                                                 |
| Arguments are validated against the schema before invocation                              | A schema-invalid call is fed back as a tool error, not executed                                                                                                            |

---

## 9. The WebSocket `ChatEvent` protocol

`GET /ws/v1/chat`, subprotocol negotiated, JSON text frames (one message per frame, no
fragmentation of a logical message). The event enum is defined **once**, in
`flm-chat` (docs/design/application_surface.md §18.3), and serialised for three transports — adding a variant is a
compile error in every consumer.

### 9.1 Client → server

| `type`     | Payload                                              | Meaning                                            |
| ---------- | ---------------------------------------------------- | -------------------------------------------------- |
| `hello`    | `{protocol_version, client, resume: Option<TurnId>}` | First frame; mismatched version ⇒ close `1002`     |
| `send`     | `{conversation, input, preset}`                      | Start a turn; server replies `turn_started`        |
| `stop`     | `{turn}`                                             | Cancel; partial text is kept (§11)                 |
| `approval` | `{id, decision}`                                     | `allow_once` \| `allow_conversation` \| `deny`     |
| `ping`     | `{}`                                                 | Application-level; independent of WS control pings |

### 9.2 Server → client

Frames are the `ChatEvent` variants, tagged by `type`:
`turn_started` · `queued` · `delta` · `reasoning` · `tool_call` · `approval_request` ·
`tool_result` · `context_compacted` · `stats` · `title` · `done` · `error`.

```json
{"type":"tool_call","id":"call_a1","name":"get_weather","args_delta":"{\"city\":"}
{"type":"approval_request","id":"apr_9","tool":"file_write",
 "args":{"path":"notes.md"},"permission":"WriteLocal"}
{"type":"done","reason":"stop",
 "usage":{"prompt_tokens":41,"completion_tokens":18,"total_tokens":59},
 "stats":{"ttft_ms":812,"decode_tok_s":1.0}}
```

### 9.3 Backpressure, reconnect, resume

| Concern       | Rule                                                                                                                                                                                                                     |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Channel       | Bounded in both directions. A slow client applies backpressure; it never grows a queue until OOM (AGENTS.md rule 4)                                                                                                      |
| Drop priority | `Stats` dropped first, then `Reasoning`. `Delta` and `Done` are **never** dropped, and the dropped count is itself reported (docs/design/application_surface.md §19.4)                                                   |
| Approval      | Blocks only that tool call, not the whole turn                                                                                                                                                                           |
| Disconnect    | Treated as `stop` **unless** the turn is durable (docs/design/application_surface.md §17.5); durable turns keep generating server-side                                                                                   |
| Resume        | `hello.resume = <turn>` replays buffered events from the last acknowledged sequence number, then continues live. Buffer depth is bounded; an overrun is reported as `context_compacted`-style truncation, never silently |
| Close codes   | `1000` normal · `1002` protocol/version · `1008` auth · `1011` internal · `1013` overloaded (queue full)                                                                                                                 |

---

## 10. Scheduling and sessions (`flm-runtime`)

```rust
pub struct RuntimeOptions {
    pub max_sessions: usize,      // a KV/recurrent-state budget, not a thread count
    pub max_queue_depth: usize,   // beyond this: 429 + Retry-After
    pub scheduling: Scheduling,   // Exclusive | RoundRobin { quantum_tokens: u32 }
    pub session_idle_ttl: Duration,
    pub stats_hz: u32,
}
```

### 10.1 Admission

1. Auth → CORS → body limit → parse → validate. Rejections here cost no tokenisation.
2. Admission: if `queue_depth >= max_queue_depth` ⇒ `429` with `Retry-After`, and the
   envelope `type: "rate_limit_error"`. The rate-limit bucket (§12) produces the same
   status from a different cause; the `code` field distinguishes them.
3. Accepted requests emit `TokenEvent::Accepted { queue_pos }`, surfaced as
   `x-flm-queue-position` (HTTP) or a `queued` event (WS).

> [!WARNING]
> **`Scheduling::Exclusive` is the v1 default, and that is a measurement decision, not
> laziness.** Two chats on different topics select different top-8 experts per layer.
> With a slot pool sized for one stream, round-robin turns a ~70 % LRU hit rate into
> thrash and _both_ sessions finish later than if they had run back to back.
> `RoundRobin` ships only with (a) a residency-aware admission rule that refuses to
> interleave when `slots_free < layers × topk × safety`, and (b) a benchmark showing
> aggregate throughput actually improves. Continuous batching stays out of scope
> (DESIGN §1.3): the batch dimension buys FLOP efficiency this engine does not need, at
> a residency cost it cannot afford.

### 10.2 Sessions and prefix caching

- Sessions are keyed by a rolling hash of the prompt token prefix, so a follow-up turn
  reuses KV / recurrent state instead of re-prefilling. This is the largest TTFT win
  available at **zero numerical risk**.
- Clients may pin a session with `x-flm-session`; the OpenAI path infers it from the
  prefix hash when the header is absent.
- Eviction is LRU under `max_sessions`, plus `session_idle_ttl`.
- **The KDA recurrent state sets `max_sessions`, not the MLA cache**: 18 KDA layers ×
  16 heads × 128 × 128 f32 is fixed per session and independent of sequence length
  (DESIGN §8.3, [architecture.md §2.2](../docs/architecture.md)).
  Size `max_sessions` against that number.
- A pinned session id that no longer exists is **not** an error: it is a cache miss and
  a full prefill, reported in the stats frame.

---

## 11. Cancellation lifecycle

Dropping a `GenerationHandle` cancels the generation — the type is `#[must_use]` for
exactly this reason. A disconnected client must not cost GPU time.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as axum handler
    participant H as GenerationHandle
    participant R as Runtime queue
    participant W as GPU worker thread
    participant S as SlotPool / sessions

    C->>A: POST /v1/chat/completions (stream)
    A->>R: submit(GenerateRequest)
    R-->>A: GenerationHandle { turn, events, cancel }
    R->>W: dispatch turn
    W-->>A: TokenEvent::Delta ×N
    A-->>C: data: {chunk}

    C--xA: TCP close / WS close / stop
    Note over A: the response future is dropped
    A->>H: Drop
    H->>R: CancelToken.fire(turn)
    R->>W: observed at the next token boundary
    W->>S: release session slot, unpin experts
    W-->>R: Done { reason: Cancelled, usage }
    Note over R: queue advances; the next request leaves the queue
```

| Guarantee                                              | Pinned by                                   |
| ------------------------------------------------------ | ------------------------------------------- |
| Cancellation is observed within **one token boundary** | `test_disconnect_cancels_within_one_token`  |
| The slot is released, not merely marked                | the same test asserts `slots_free` recovers |
| Partial text is preserved on the WS path               | the `stop` handler keeps the assistant node |
| Nothing is written to a closed socket                  | `499` is log-only (§4)                      |

This failure mode is **invisible from the client side** — an aborted `curl` looks
identical whether or not the server keeps burning tokens to `max_tokens`. That is why it
gets a dedicated test rather than a code review.

---

## 12. Security hardening checklist

> [!CAUTION]
> `flm-serve` is the first component in this repository that accepts input from the
> network. Every row is a requirement with a test (docs/design/serve.md §16.7, §16.8).

| #   | Control                 | Default / exact rule                                                                                                                                                                                                                                                                                                                                                                    | Test                                                              |
| --- | ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| 1   | Bind address            | `127.0.0.1`. Non-loopback **without** `--api-key` is a hard startup error unless `--insecure-no-auth`, which logs a warning                                                                                                                                                                                                                                                             | `test_auth_matrix`                                                |
| 2   | Authentication          | `Authorization: Bearer <key>`, **constant-time** compare; key from `--api-key-file` or `FLM_API_KEY`, never argv                                                                                                                                                                                                                                                                        | `test_auth_matrix`                                                |
| 3   | CORS                    | Explicit allowlist via `[server] cors_origins` in `agent.toml` (`ServerConfig::cors_origins`; no `--cors-origin` CLI flag exists). Empty list = loopback origins only (`http://127.0.0.1`, `http://localhost`, `http://[::1]`), never `*`. `*` permitted **only** when listed explicitly and no API key is configured, never with credentials; ignored with a warning once a key is set | `test_cors_default_loopback`, `test_auth_matrix` (preflight case) |
| 4   | Body limit              | `MAX_BODY_BYTES` = **1 MiB**; `413` **before** tokenisation                                                                                                                                                                                                                                                                                                                             | `test_limits_reject_before_work`                                  |
| 5   | Header / message limits | Max header bytes, max messages per request, max prompt tokens; `400` before work                                                                                                                                                                                                                                                                                                        | `test_limits_reject_before_work`                                  |
| 6   | Timeouts                | Read, write and idle timeouts per connection (slowloris), plus a wall-clock cap per generation                                                                                                                                                                                                                                                                                          | `test_limits_reject_before_work`                                  |
| 7   | Rate limiting           | Token bucket per API key, falling back to per-IP; `429` + `Retry-After`                                                                                                                                                                                                                                                                                                                 | `test_ratelimit_429`                                              |
| 8   | Admission               | Queue depth ⇒ `429` + `Retry-After`, distinct `code` from row 7                                                                                                                                                                                                                                                                                                                         | `test_admission_429`                                              |
| 9   | Path handling           | Model directories resolved and canonicalised **at startup**, from CLI args only. **No request field ever names a filesystem path**, and `/api/pull` cannot write to disk                                                                                                                                                                                                                | route-level test with `/api/pull`                                 |
| 10  | Log hygiene             | Prompts and completions never logged above `trace`; `trace` prints a redaction notice first; API keys never logged at any level; request IDs correlate logs, not content                                                                                                                                                                                                                | log-capture assertion                                             |
| 11  | TLS                     | Terminate at a reverse proxy (§14.2) or `--tls-cert`/`--tls-key`. `RemoteBackend` **refuses plain `http://` to a non-loopback host** unless `--allow-insecure-transport`                                                                                                                                                                                                                | client-side unit test                                             |
| 12  | Resource safety         | One pre-allocated arena; no request triggers an unbounded allocation; `max_tokens` clamped by `--max-tokens-cap`                                                                                                                                                                                                                                                                        | `test_limits_reject_before_work`                                  |
| 13  | Dependency review       | `axum`, `tokio`, `tower-http`, `hyper` and every transitive addition pass the dependency scanner (L0.4) and `cargo deny` **before** entering any `Cargo.toml`                                                                                                                                                                                                                           | CI job                                                            |

> [!NOTE]
> `flm-serve` (M15) addresses the security gaps of the legacy prototype:
> configurable CORS allowlists (`ServeConfig::cors_allowed_origins`),
> constant-time Bearer token verification (`ServeConfig::api_key`),
> request ID propagation (`x-request-id`), and strict body size enforcement (`MAX_BODY_BYTES` = 1 MiB).

---

## 13. Observability

### 13.1 Prometheus (`GET /metrics`)

Metric names are `const &str` in `flm-serve::metrics` (AGENTS.md §4) and follow the
`flm_` prefix convention. Types are given; buckets are configured once, in the
registry.

| Metric                              | Type      | Labels                                              |
| ----------------------------------- | --------- | --------------------------------------------------- |
| `flm_http_requests_total`           | counter   | `route`, `method`, `status`                         |
| `flm_http_request_duration_seconds` | histogram | `route`                                             |
| `flm_http_rejected_total`           | counter   | `reason` (`auth`, `body`, `ratelimit`, `admission`) |
| `flm_generations_total`             | counter   | `finish_reason`                                     |
| `flm_generation_ttft_seconds`       | histogram | —                                                   |
| `flm_generation_tokens_total`       | counter   | `kind` (`prompt`, `completion`)                     |
| `flm_decode_tokens_per_second`      | gauge     | —                                                   |
| `flm_queue_depth`                   | gauge     | —                                                   |
| `flm_sessions_active`               | gauge     | —                                                   |
| `flm_session_prefix_hits_total`     | counter   | `outcome` (`hit`, `miss`)                           |
| `flm_cancellations_total`           | counter   | `cause` (`disconnect`, `stop`, `timeout`)           |
| `flm_ws_connections_active`         | gauge     | —                                                   |
| `flm_ws_events_dropped_total`       | counter   | `event` (`stats`, `reasoning`)                      |
| `flm_expert_lru_hit_ratio`          | gauge     | `layer`                                             |
| `flm_expert_bytes_read_total`       | counter   | —                                                   |

> [!CAUTION]
> The last two are **blocked**, not merely unimplemented: `flm-stream` is not wired
> into the decode loop (TODO **L13.6**), so there is no residency traffic to measure.
> They must be absent from `/metrics` until L13.6 lands rather than exported as zeros —
> a zeroed gauge reads as "no misses", which is the opposite of the truth.

### 13.2 Health

| Endpoint       | `200` when                                       | Otherwise                            |
| -------------- | ------------------------------------------------ | ------------------------------------ |
| `GET /healthz` | The process is up and the accept loop is running | connection refused                   |
| `GET /readyz`  | Model loaded **and** a session slot is free      | `503` with a machine-readable reason |
| `GET /health`  | `llama.cpp` compatibility alias for `/healthz`   | —                                    |

`/readyz` is what a load balancer polls; `/healthz` is what a supervisor polls. Merging
them means a busy server gets restarted.

### 13.3 Tracing

One `tracing` span per request, named after the route constant, carrying
`request_id`, `session_id`, `turn_id`, `model`, `stream` — and **no content**. The
`request_id` comes from `x-request-id` when supplied and is echoed in the response, so a
client-side log line and a server-side span join on one key.

---

## 14. Deployment recipes

### 14.1 Localhost development

```bash
flm serve ./models/edge0-8b --port 8080
```

Loopback, no key, `*` CORS is permitted because no key is configured (§12 row 3). This
is the only configuration that is safe without further thought.

### 14.2 Reverse proxy with TLS

nginx — the buffering directives are load-bearing for SSE:

```nginx
location / {
    proxy_pass         http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header   Connection        "";
    proxy_set_header   Upgrade           $http_upgrade;   # /ws/v1/chat
    proxy_set_header   X-Request-Id      $request_id;
    proxy_buffering    off;                               # SSE must not be buffered
    proxy_cache        off;
    proxy_read_timeout 3600s;                             # long generations
}
```

Caddy:

```caddyfile
chat.example.com {
    reverse_proxy 127.0.0.1:8080 {
        flush_interval -1          # disable response buffering, required for SSE
        transport http { read_timeout 3600s }
    }
}
```

Behind either proxy, start the server with `--api-key-file` and a real origin allowlist in
`[server] cors_origins` of `agent.toml` (`flm serve` has no `--cors-origin` flag; `Serve` in
`crates/flm-cli/src/main.rs`); do not rely on the proxy for authentication.

### 14.3 systemd unit (no container)

```ini
[Unit]
Description=ferrisLM inference server
After=network-online.target

[Service]
Type=simple
User=flm
ExecStart=/usr/local/bin/flm serve /var/lib/flm/models/edge0-8b \
          --host 127.0.0.1 --port 8080 \
          --api-key-file /etc/flm/api.key
# CORS allowlist: `cors_origins = ["https://chat.example.com"]` under `[server]` in agent.toml
Environment=RUST_LOG=info
Restart=on-failure
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=/var/lib/flm
MemoryMax=8G

[Install]
WantedBy=multi-user.target
```

`MemoryMax` is a backstop, not a plan. The real budget is DESIGN §9's 1.1 GB target,
which is governed at runtime by the unified `MemoryBudget` planner (`L13.1` zero-copy `mmap` and `L71.A` `DirectIoReader` eliminated the historical 2026-09-13 `4,203 MB` host `Vec` copy).

### 14.4 CORS for the Flutter web app

The web build is a **thin client** — there is no Vulkan in a browser (docs/design/application_surface.md §15.5), so
`app/` on web talks to `flm-serve` over HTTPS/WSS via `RemoteBackend`. It needs
exactly one origin:

```bash
# agent.toml:  [server]  cors_origins = ["https://chat.example.com"]
flm serve ./models/edge0-8b \
  --host 0.0.0.0 --api-key-file /etc/flm/api.key
```

Preflight (`OPTIONS`) must allow `authorization`, `content-type`, `x-flm-session` and
`x-request-id`, and must **not** set `Access-Control-Allow-Credentials` together with a
wildcard origin. WebSocket connections are not subject to CORS but **are** subject to an
`Origin` check against the same allowlist — otherwise the allowlist is decorative.

---

## 15. Client compatibility matrix

| Client                        | Endpoints it needs                                                       | Notes                                                        |
| ----------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------ |
| `curl`                        | `/v1/chat/completions`                                                   | The baseline; SSE with `-N`                                  |
| OpenAI Python / JS SDK        | `/v1/models`, `/v1/chat/completions`                                     | Tools and streaming exercised by `conformance/openai_sdk.py` |
| Open WebUI                    | `/v1/models`, `/v1/chat/completions`, `/api/tags`                        | Probes both surfaces at startup                              |
| LM Studio clients             | `/v1/models`, `/v1/chat/completions`                                     | Expects `object: "list"` exactly                             |
| Continue / Zed / Aider        | `/v1/chat/completions` (+ `/v1/completions` for FIM-style use)           | Tool use varies by version                                   |
| `ollama` CLI (`ollama run`)   | `/api/tags`, `/api/show`, `/api/chat`, `/api/version`                    | NDJSON; `/api/pull` deliberately errors                      |
| `llama.cpp` tooling           | `/health`, `/props`, `/completion`, `/tokenize`, `/detokenize`, `/slots` | Buys the long tail nearly free                               |
| ferrisLM Flutter app (remote) | `/ws/v1/chat`, `/v1/flm/capabilities`, `/v1/flm/stats`                   | Full `ChatEvent` protocol                                    |
| Prometheus                    | `/metrics`                                                               | Scrape the loopback port, not the public one                 |

Drop-in compatibility is goal #1 in docs/design/serve.md §16.1: **no client should need
ferrisLM-specific code.** Anything that does is a bug in this surface.

---

## 16. Migration from the current server

| Aspect               | Legacy prototype (`server.rs`)                                                                                           | `flm-serve` (M15 completed)                                                     |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| Transport            | Blocking `TcpListener`, a hand-parsed request line and header map, one `std::thread` per connection, a 15 ms accept poll | `axum` + `tokio` + `tower-http`, one async task per connection                  |
| Routes               | 4: `/v1/models` (+`/models`), `/v1/chat/completions` (+`/chat/completions`), `/health` (+`/`), `OPTIONS`                 | §3 in full (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`) |
| Request fields       | `model`, `messages`, `temperature`, `top_p`, `top_k`, `max_tokens`, `max_completion_tokens`, `stream`, `seed`, `greedy`  | §5 in full, with typed rejection of unsupported options                         |
| `messages[].content` | `String` only                                                                                                            | String or text parts                                                            |
| Concurrency          | A global `Mutex<()>` around inference; every other request blocks in a thread                                            | Async task dispatch over shared backend                                         |
| Cancellation         | **None.** An aborted client keeps generating to `max_tokens`                                                             | `CancelToken` on `Drop`, within one token boundary (§11)                        |
| Auth                 | **None.** Headers are parsed into a map that is explicitly unused                                                        | Bearer, constant-time                                                           |
| CORS                 | `Access-Control-Allow-Origin: *` hardcoded on every response                                                             | Explicit configurable allowlist                                                 |
| Body cap             | 10 MB                                                                                                                    | `MAX_BODY_BYTES` = 1 MiB                                                        |
| Timeouts             | 30 s read timeout only                                                                                                   | Graceful shutdown & async timeouts                                              |
| Usage accounting     | Present, but no `stream_options.include_usage` chunk                                                                     | Full usage accounting in stream chunks & final completion                       |
| Testability          | Spawn the whole binary                                                                                                   | `MockBackend`, port `0`, no GPU needed                                          |
| File length          | 1,127 lines — 94 % of the 1,200-line limit (AGENTS.md rule 11)                                                           | Modular crate in `crates/flm-serve`, no file over ~300 lines                    |

Migration is **complete**: `server.rs` in `crates/flm-cli/src/` has been removed, and
`crates/flm-cli/src/cmd/serve/mod.rs` now runs `flm_serve::Server::serve` backed by
the `EngineBackend` adapter. Testing is supported by `MockBackend` in `flm-testkit`.

---

## 17. Testing

All of it is GPU-free and runs on every PR (docs/design/serve.md §16.8, docs/design/application_surface.md §20.1). Tests bind port `0`,
use a `tempdir` store, and join or abort every spawned task on drop — AGENTS.md rule 4
applies unchanged: **< 1 GB peak RSS for the default suite, no real weights.**

```bash
# Unit + wire conformance for the serving layer
cargo test -p flm-serve

# Just the SSE and cancellation contracts
cargo test -p flm-serve -- sse cancel

# The whole gate, as CI runs it
just lint && just test
```

| Test                                                    | What it pins                                                                             |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `test_openai_wire_snapshot`                             | Byte-level JSON shape of every response, against committed fixtures                      |
| `test_sse_stream_shape`                                 | Chunk ordering, keepalive, `[DONE]`, usage-when-requested (§7)                           |
| `test_disconnect_cancels_within_one_token`              | The cancellation path actually frees the slot (§11)                                      |
| `test_admission_429` / `test_ratelimit_429`             | Queue depth and bucket behaviour, including `Retry-After`                                |
| `test_auth_matrix`                                      | loopback/no-key, remote/no-key (must refuse to start), bad key, good key, CORS preflight |
| `test_limits_reject_before_work`                        | An oversized body or prompt is rejected without tokenising                               |
| `test_tool_call_streaming`                              | `tool_calls` deltas, stable indices, `finish_reason`                                     |
| `test_ollama_conformance` / `test_llamacpp_conformance` | NDJSON and `/props` shapes                                                               |
| `conformance/openai_sdk.py` (opt-in job)                | The real `openai` Python SDK, streaming + tools, against `MockBackend`                   |

`MockBackend` (docs/design/application_surface.md §15.2, to live in
[`flm-testkit`](../crates/flm-testkit)) emits scripted,
deterministic, byte-exact token streams — including a scripted tool call, a scripted
mid-stream cancellation and a scripted failure. It is what makes the entire serving
surface testable while the GPU path (L13) is still missing, and it is the reason M15–M18
are **not** gated on L13.

---

## 18. Open questions

| Question                                                                   | Why it is still open                                                                                                                                     |
| -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Which crate owns `MockBackend` long-term                                   | It lives in `flm-testkit` (L14.0b), but a `dev-dependency` cycle appears if `flm-testkit` ever needs `flm-agent` types for anything other than the trait |
| Exact numeric defaults for `max_sessions` / `max_queue_depth` / `stats_hz` | They follow from the KDA recurrent-state size and the measured slot budget; picking them before L13.6 would be a guess                                   |
| `POST /v1/responses`                                                       | Deferred past M17 (docs/design/serve.md §16.2)                                                                                                           |
| Round-robin scheduling                                                     | Gated on a benchmark that cannot be run until the GPU path exists (§10.1)                                                                                |
| `frequency_penalty` / `presence_penalty`                                   | Accepted only at `0.0` until the sampler supports them; the alternative is silently ignoring them, which §4 forbids                                      |

---

## 19. Remote Client Resilience (`RemoteHttpBackend` & `RemoteBackend` — docs/design/serve.md §16.11)

Both `flm_chat::remote_transport::RemoteHttpBackend` and `flm_serve::client::RemoteBackend` enforce the §16.11 resilience contract when connecting to remote `flm-serve` instances or external cloud APIs (`GeminiNative`, `OpenAI`, `OpenRouter`, `Groq`, `DeepSeek`, `Anthropic`):

| Mechanism                             | Configuration / Wire Header                                                                                                           | Behaviour                                                                                                                                             |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Decorrelated-Jitter Backoff**       | `base_delay_ms = 250`, `max_single_delay_ms = 8000`, `max_retry_duration_ms = 45000`, `max_attempts = 6`                              | Retries transient network drops (`ECONNRESET`, `ETIMEDOUT`), `HTTP 408/502/503/504/529`, and short-horizon `HTTP 429` within the 45 s hard deadline   |
| **Server `Retry-After` Respect**      | `Retry-After` (seconds/date), `retry-after-ms`, `x-ratelimit-reset-requests`                                                          | Waits `max(ServerRetryAfter, backoff_delay)`; fails immediately (`0 ms` wait) if `ServerRetryAfter > RemainingDeadline`                               |
| **Hard Quota vs Rate-Limit Split**    | `HTTP 402` or `HTTP 429` (`insufficient_quota`, `daily_token_budget_exceeded`, `total_token_budget_exceeded`)                         | Never retries hard billing/budget exhaustion; surfaces `RemoteConnectionState::QuotaExhausted` with one-tap local-model fallback                      |
| **Live Connection State Stream**      | `RemoteConnectionState` (`Connected`, `Connecting`, `Reconnecting`, `RateLimited`, `QuotaExhausted`, `DegradedMobileLink`, `Offline`) | Emitted over `ChatEvent` / `WireTurnEvent` with live attempt counter, countdown timer (`next_retry_in_ms`), RTT (`rtt_ms`), and `RemoteQuotaSnapshot` |
| **Mobile Zombie-Socket Watchdog**     | `stream_chunk_idle_timeout_ms = 12000`                                                                                                | Detects half-open TCP sockets during Wi-Fi $\leftrightarrow$ 5G handoffs when no SSE chunk or `: keepalive` arrives within 12 s                       |
| **Mid-Stream Resumption (Zero Loss)** | `Last-Event-ID: <completion_id>:<seq>` (`flm-serve`) or trailing `Role::Assistant` prefix continuation (stateless cloud APIs)         | Resumes interrupted streams from exact token `k + 1` without discarding already-rendered tokens                                                       |

---

## 20. Multi-Client Server Isolation, `StreamReplayHub` & Standard Quota Headers (docs/design/serve.md §16.12)

When `flm serve` serves multiple concurrent clients over LAN, tailnet, or mobile networks:

1. **Standardized Rate-Limit & Quota Response Headers**:
   Every `200 OK` and `429 Too Many Requests` response includes:
   - `x-ratelimit-limit-requests`, `x-ratelimit-remaining-requests`, `x-ratelimit-reset-requests`
   - `x-ratelimit-limit-tokens`, `x-ratelimit-remaining-tokens`, `x-ratelimit-reset-tokens`
   - `x-flm-quota-used-tokens`, `x-flm-quota-remaining-tokens`, `x-flm-client-name`
   - `Retry-After` (seconds) and `retry-after-ms` (milliseconds) on `429`
2. **Upfront Token Budget Reservation (`TokenBudgetReservation`)**:
   At request admission, `TokenQuotaTracker` reserves `prompt_tokens + min(max_tokens, 256)` against the client's `tpm`, `daily_token_budget`, and `total_token_budget`, reconciling the exact completion token count when the stream finishes or aborts.
3. **`StreamReplayHub` (`15 s` Mobile Reconnect Grace Window)**:
   Each SSE frame carries `id: <completion_id>:<seq>`. If a client socket drops without an explicit `DELETE /v1/chat/completions/{id}`, generation continues into a `64 KiB` (`512`-chunk) replay ring for `15 s` so a reconnecting mobile client sending `Last-Event-ID: <completion_id>:<last_seq>` catches up instantaneously.
