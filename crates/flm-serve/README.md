# `flm-serve`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

GPU-free multi-protocol HTTP, SSE, `WebSocket`, MCP, and cluster-routing inference server (`flm serve`) and `RemoteBackend` client for `ferrisLM`, built on `axum`, `tokio`, `tower-http`, and `rustls`.

## Overview

`flm-serve` programs against `flm_agent::InferenceBackend` so all wire protocols can be tested without GPU drivers:

- **`OpenAI` endpoints**: `POST /v1/chat/completions` (JSON & SSE, tool calls, `<think>` extraction, per-request `LoRA`), `POST /v1/completions`, `POST /v1/responses` (plus `/v1/responses/compact`), `POST /v1/embeddings`, `POST /v1/rerank`, `POST /v1/audio/{transcriptions,speech}`, and `GET /v1/models`.
- **Anthropic, Gemini, Ollama & `llama.cpp` endpoints**: `POST /v1/messages` and `/v1/messages/count_tokens`; `POST /v1beta/models/{model}:streamGenerateContent`; `POST /api/chat`, `POST /api/generate`, `GET /api/tags`, `GET /api/ps`, and SSRF-pinned policy-gated web tools (`[server.tools]`); `POST /completion`, `POST /tokenize`, `GET /health`, `GET /healthz`, and `GET /props`.
- **`WebSocket`, MCP, Embedded App & Prometheus**: Concurrent pinned-session bidirectional `ChatEvent` streaming on `GET /ws/v1/chat` (with mid-turn stop and tool approvals), `POST /mcp` JSON-RPC tools, PAIR cluster routing, shared embedded app router (`embedded/`), and `GET /metrics`.
- **Multi-`LoRA`, Incremental Checkpoints & Stream Replay**: Per-request `LoRA` selection (`AdapterCacheKey`), incremental $O(\Delta T)$ rolling session checkpoints, `ReplayStreamSlot` SSE reconnect buffering (`Last-Event-ID`), and incremental UTF-8 token decoding (`Utf8ByteDecoder`).
- **Security & Admission Middleware**: Constant-time SHA-256 bearer authentication, bearer-hash tenant isolation, `TokenQuotaPolicy` rate/budget enforcement (RPM, TPM, daily/total token budgets, concurrency caps), CIDR-aware right-to-left `X-Forwarded-For` attribution (`TrustedCidr`), origin-checked CORS/`WebSocket` guards, SSRF-pinned fetch, body limits, and optional TLS / private `0700` UDS listeners.

## Getting Started

```rust
use flm_serve::ServeConfig;

let cfg = ServeConfig::default();
assert!(cfg.port > 0);
```

GPU-free network serving layer. Depends on `flm-common`, `flm-agent`, and `flm-chat`; never depends on `gpu-compute`.

## Contributing

- Run `just fmt` and `just lint` before submitting changes.
- Follow the engineering standards in [`AGENTS.md`](../../AGENTS.md) and [`DESIGN.md`](../../DESIGN.md).

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
