# Getting Started with ferrisLM

This guide gets you running `ferrisLM` (`flm`) locally in a few minutes — via the CLI and coding agent, the HTTP/MCP server, the desktop/mobile Flutter app, or the browser WebGPU app.

## Prerequisites

- **Rust `1.100+`** (pinned by [`rust-toolchain.toml`](../rust-toolchain.toml)).
- **GPU (optional)**: Vulkan 1.2+ on Linux, Windows, and Android; Metal (via MoltenVK) on macOS and iOS; WebGPU in modern browsers. CPU SIMD (`x86-64-v3` or `ARM NEON`) works without a GPU.
- **For the Flutter app & WebGPU bundle**: [`just`](https://github.com/casey/just), **Python `3.12+`**, **Flutter `>= 3.24`**, and **`wasm-pack`** (web only).

## 1. CLI & Coding Agent (Local Models)

Build the `flm` binary in release mode:

```bash
git clone https://github.com/ferrisLM-AI/ferrisLM.git
cd ferrisLM

cargo build --release --bin flm
export PATH="$PWD/target/release:$PATH"
```

Verify available hardware and backends:

```bash
flm doctor
```

Search Hugging Face Hub and download a model (by short alias such as `edge0-8b` / `edge0-35b`, any `owner/repo` on Hugging Face, or `ollama://<model>`):

```bash
# Browse trending or filtered models on Hugging Face
flm search "gemma-4" --limit 5

# Download a checkpoint (resumable HTTP Range + SHA-256 verification)
flm download edge0-8b
```

Run a single prompt, interactive chat, TUI, or the workspace-sandboxed coding agent:

```bash
# Inspect layer plan and memory budget without generating
flm inspect models/edge0-8b --plan

# Single-shot generation
flm run models/edge0-8b --prompt "Summarize Rust ownership in 3 bullets."

# Interactive multi-turn chat and terminal UI
flm chat models/edge0-8b --resume
flm tui

# Sandboxed coding agent with built-in edit history and rollback
flm agent models/edge0-8b --workdir ./my-project
flm changes
flm diff <turn_id>
flm revert <turn_id>
```

For large Mixture-of-Experts checkpoints on limited VRAM, pass `--slots <N>` to stream routed experts from disk on demand (see [`docs/models/edge0-8b.md`](./models/edge0-8b.md) and [`docs/models/edge0-35b.md`](./models/edge0-35b.md)).

## 2. Multi-Protocol HTTP & MCP Server (`flm serve`)

`flm serve` exposes OpenAI, Anthropic, Gemini `v1beta`, Ollama, `llama.cpp`, WebSocket, and MCP endpoints on a single port:

```bash
flm serve models/edge0-8b --host 127.0.0.1 --port 8080
```

To enforce bearer-token authentication with per-key rate and token quotas:

```bash
flm serve models/edge0-8b --host 127.0.0.1 --port 8080 \
  --api-key "client:flm_sk_secret:rpm=30;tpm=50000;concurrency=2"
```

Example request (OpenAI Chat Completions, SSE streaming):

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-8b",
    "messages": [{"role": "user", "content": "Count from one to five."}],
    "stream": true
  }'
```

Example request (Anthropic Messages API):

```bash
curl -s http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-8b",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "State one property of sparse MoE models."}]
  }'
```

See [`docs/serving.md`](./serving.md) for the full endpoint table and deployment options.

## 3. Cloud, Ollama & Remote Endpoints

You can run `flm agent` and `flm chat` against external APIs or a remote `flm-serve` peer without downloading local weights. Pass an explicit model ID via `--remote-model` (there are no hardcoded commercial defaults):

```bash
# Gemini
export GEMINI_API_KEY="..."
flm agent --provider gemini --remote-model <model-id> --workdir .

# OpenAI
export OPENAI_API_KEY="..."
flm agent --provider openai --remote-model <model-id> --workdir .

# Anthropic
export ANTHROPIC_API_KEY="..."
flm agent --provider anthropic --remote-model <model-id> --workdir .

# Local Ollama or remote flm-serve peer
flm agent --provider custom --remote-url http://127.0.0.1:11434/v1/chat/completions --remote-model <model-id>
```

## 4. Desktop, Mobile & Browser WebGPU Apps

From the repository root:

```bash
# Desktop (builds native libflm_ffi and launches Flutter)
just app-run
just build-desktop

# Browser WebGPU + OPFS worker (builds WASM + Flutter Web into app/build/web/)
just build-web-app
just serve-web

# Android (16 KiB page-aligned arm64-v8a)
just android-debug-apk
just android-apk

# iOS (macOS + Xcode)
just ios-sim-build
just ios-build
```

> [!IMPORTANT]
> **Browser secure-context requirement:** WebGPU and OPFS model downloads only work in a secure browser context (`http://127.0.0.1`, `http://localhost`, or `https://`). Over plain HTTP on a remote hostname, downloads are disabled.

See [`app/README.md`](../app/README.md), [`docs/app.md`](./app.md), [`docs/web.md`](./web.md), and [`docs/android.md`](./android.md) for platform details.

## 5. Configuration (`agent.toml`)

Runtime defaults, sampling, Hub mirrors, tool permissions, and custom agent profiles are configured via `agent.toml` and local overrides in `agent.local.toml` (schema in [`crates/flm-config`](../crates/flm-config)).

Minimal example (`agent.local.toml`):

```toml
[hub]
endpoint = "https://huggingface.co"

[sampling]
temperature = 0.7
top_p = 0.95
max_tokens = 4096

[agents.reviewer]
display_name = "Code Reviewer"
max_tokens = 8192
```

For gated or private Hugging Face repositories, set `HF_TOKEN` in your environment or enter your token in the app under **Settings -> Models & Backend**.

## 6. Integrating in Your Own App

If you are embedding `ferrisLM` into a Rust service, desktop/mobile app, or web client, start with the corresponding crate README:

- **Embedded Rust SDK & `agy-bridge`**: [`docs/sdk/embedding_and_agy_bridge.md`](./sdk/embedding_and_agy_bridge.md) and [`crates/flm-agy-bridge/README.md`](../crates/flm-agy-bridge/README.md)
- **Agent runtime & tools**: [`crates/flm-agent/README.md`](../crates/flm-agent/README.md)
- **Conversation core & persistence**: [`crates/flm-chat/README.md`](../crates/flm-chat/README.md)
- **HTTP / SSE / WebSocket / MCP server**: [`crates/flm-serve/README.md`](../crates/flm-serve/README.md)
- **Native mobile & desktop FFI**: [`crates/flm-ffi/README.md`](../crates/flm-ffi/README.md)
- **Browser WASM / WebGPU worker**: [`crates/flm-web/README.md`](../crates/flm-web/README.md)
- **All 34 workspace crates**: [`crates/README.md`](../crates/README.md)

## 7. Troubleshooting

- **Check GPU detection and memory fit**: run `flm doctor` and `flm inspect <model-dir> --plan`.
- **Headless Linux without a physical GPU**: install Mesa Lavapipe (`mesa-vulkan-drivers`, `libvulkan1`) or pass `--backend cpu`.
- **Browser downloads disabled**: confirm you opened the app over `http://127.0.0.1`, `http://localhost`, or `https://`.
- **Gated or slow Hugging Face downloads**: set `HF_TOKEN` for gated repos, or configure a mirror endpoint under `[hub]` in `agent.local.toml`.
- **Next steps**: see [`docs/README.md`](./README.md) for the full documentation index and [`CONTRIBUTING.md`](../CONTRIBUTING.md) for development workflows.
