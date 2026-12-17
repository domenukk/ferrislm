<div align="center">

<img src="assets/ferrislm-logo.svg" alt="ferrisLM — Local AI assistant, coding agent, and model server in Rust" width="780">

[![crates.io](https://img.shields.io/crates/v/flm-cli?style=for-the-badge&logo=rust)](https://crates.io/crates/flm-cli)
[![Web App](https://img.shields.io/badge/Web%20App-dmnk.co%2Fferrislm-f74c00?style=for-the-badge)](https://dmnk.co/ferrislm/app/)
[![Rust](https://img.shields.io/badge/rustc-1.100+-orange?style=for-the-badge&logo=rust)](./rust-toolchain.toml)
[![Platforms](https://img.shields.io/badge/platforms-Android%20%7C%20iOS%20%7C%20Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Web-success?style=for-the-badge)](#applications)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue?style=for-the-badge)](./LICENSE-MIT)

[Website](https://dmnk.co/ferrislm/) · [Web App](https://dmnk.co/ferrislm/app/) · [Quickstart](#quickstart) · [Getting Started](./docs/getting-started.md) · [CLI & Server](#cli--server) · [Cloud & Remote](#cloud--remote) · [App & Web](#app--web) · [Docs](#documentation) · [中文](./README_zh.md)

</div>

Runs quantized SafeTensors and GGUF models locally on Vulkan, Metal (MoltenVK), CPU SIMD, and browser WebGPU, or connects to Gemini, OpenAI, Anthropic, OpenRouter, Ollama, and remote `flm-serve` endpoints under one tool sandbox.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/chat_workbench.png" alt="Chat and workspace workbench" width="100%"/><br/>
      <sub><b>Chat &amp; Workbench</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/model_setup.png" alt="Model manager and storage" width="100%"/><br/>
      <sub><b>Model Manager</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/settings.png" alt="Settings and backend configuration" width="100%"/><br/>
      <sub><b>Tools, Agents &amp; Server</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/permissions.png" alt="Security, privacy and sandbox settings" width="100%"/><br/>
      <sub><b>Security &amp; Sandbox</b></sub>
    </td>
  </tr>
</table>

## Applications

| Target                   | Path                                                   | What it is                                                                                                |
| :----------------------- | :----------------------------------------------------- | :-------------------------------------------------------------------------------------------------------- |
| **CLI & Server (`flm`)** | [`crates/flm-cli`](./crates/flm-cli)                   | Chat, coding agent, TUI, downloader, benchmarks, and multi-protocol HTTP/MCP server.                      |
| **Desktop & Mobile App** | [`app/`](./app) + [`crates/flm-ffi`](./crates/flm-ffi) | Flutter client for Android, iOS, Linux, macOS, and Windows over `flutter_rust_bridge`.                    |
| **Browser Web App**      | [`app/`](./app) + [`crates/flm-web`](./crates/flm-web) | Flutter Web + WASM/WebGPU worker streaming weights from OPFS ([live app](https://dmnk.co/ferrislm/app/)). |

## Quickstart

Try it directly in a WebGPU browser at **[dmnk.co/ferrislm/app](https://dmnk.co/ferrislm/app/)**, or install the `flm` CLI (requires **Rust 1.100+**, [`rust-toolchain.toml`](./rust-toolchain.toml)):

```bash
# Install from crates.io
cargo install flm-cli

# Or build from source
git clone https://github.com/domenukk/ferrislm.git
cd ferrislm
cargo build --release --bin flm
export PATH="$PWD/target/release:$PATH"
```

Verify your backend, download a model, and start chatting:

```bash
flm doctor                        # Check GPU / backend availability
flm search "gemma-4" --limit 5    # Browse Hugging Face Hub models
flm download edge0-8b             # Or any hf://owner/repo / ollama://<model>
flm chat models/edge0-8b
```

See **[`docs/getting-started.md`](./docs/getting-started.md)** for full setup instructions, configuration (`agent.toml`), and troubleshooting.

## CLI & Server

```bash
# Chat, TUI, and single-prompt generation
flm chat <model-dir> --resume
flm tui
flm run <model-dir> --prompt "Summarize Rust ownership in 3 bullets."

# Sandboxed coding agent and edit history
flm agent <model-dir> --workdir ./my-project
flm changes
flm diff <turn_id>
flm revert <turn_id>

# Export / import portable state
flm state export backup.flmstate
flm state import backup.flmstate

# Serve OpenAI, Anthropic, Gemini, Ollama, WebSocket, and MCP on one port
flm serve <model-dir> --host 127.0.0.1 --port 8080 \
  --api-key "client:flm_sk_secret:rpm=30;tpm=50000;concurrency=2"
```

## Cloud & Remote

Pass an explicit model ID via `--remote-model` or `agent.local.toml` (no hardcoded cloud defaults):

```bash
export GEMINI_API_KEY="..."
flm agent --provider gemini --remote-model <model-id> --workdir .

export OPENAI_API_KEY="..."
flm agent --provider openai --remote-model <model-id> --workdir .

# Ollama or remote flm-serve peer
flm agent --provider custom --remote-url http://127.0.0.1:11434/v1/chat/completions --remote-model <model-id>
```

## App & Web

```bash
just app-run         # Desktop dev run (builds native FFI)
just build-desktop   # Desktop release bundle
just android-apk     # Android release APK (16 KiB page-aligned arm64-v8a)
just ios-build       # iOS release bundle (macOS + Xcode)
just build-web-app   # WASM worker + Flutter Web bundle (app/build/web/)
just serve-web       # Serve locally on http://127.0.0.1:8085
```

> [!NOTE]
> Browser WebGPU and OPFS model downloads require a secure context (`http://127.0.0.1`, `http://localhost`, or `https://`).

The hosted landing page ([`landing/`](./landing)) and browser app live at **[dmnk.co/ferrislm](https://dmnk.co/ferrislm/)** (deployed on pushes to `main` via [`.github/workflows/pages.yml`](./.github/workflows/pages.yml)). To package the same static bundle for self-hosting (with `.nojekyll` and path-adaptive `_site/app/`):

```bash
python3 scripts/pack_web.py --out-dir _site --no-zip
```

## Development

```bash
just fmt       # Format Rust, Dart, TOML, JSON, and Markdown
just lint      # Clippy (-D warnings), flutter analyze, WGSL & hygiene checks
just test      # Rust workspace tests
just app-test  # Flutter tests
```

## Documentation

**Start here**

- [`docs/getting-started.md`](./docs/getting-started.md) — Step-by-step setup, configuration, and troubleshooting
- [`docs/serving.md`](./docs/serving.md) — HTTP, WebSocket, and MCP server (`flm serve`)
- [`docs/agent.md`](./docs/agent.md) — Agent runtime, tools, permissions, and sandbox
- [`docs/adding-a-model.md`](./docs/adding-a-model.md) — Running checkpoints and adding model architectures in Rust

**Integrate & embed (for developers)**

- [`docs/sdk/embedding_and_agy_bridge.md`](./docs/sdk/embedding_and_agy_bridge.md) — Embedded Rust SDK & `agy-bridge` integration guide
- [`crates/flm-agent/README.md`](./crates/flm-agent/README.md) · [`crates/flm-chat/README.md`](./crates/flm-chat/README.md) · [`crates/flm-agy-bridge/README.md`](./crates/flm-agy-bridge/README.md) — Agent loop, conversation DAG, and `agy-bridge` adapter
- [`crates/flm-serve/README.md`](./crates/flm-serve/README.md) · [`crates/flm-ffi/README.md`](./crates/flm-ffi/README.md) · [`crates/flm-web/README.md`](./crates/flm-web/README.md) — HTTP/MCP server, native FFI bridge, and browser WASM/WebGPU worker

**Apps & reference**

- [`docs/app.md`](./docs/app.md) · [`docs/web.md`](./docs/web.md) · [`docs/android.md`](./docs/android.md) — Flutter app, browser WebGPU/OPFS, and Android builds
- [`docs/architecture.md`](./docs/architecture.md) — Engine architecture, tensor schemas, and quantization
- [`crates/README.md`](./crates/README.md) · [`docs/README.md`](./docs/README.md) — Workspace crate directory and full documentation index

## Acknowledgments

- [`gpu-compute`](https://crates.io/crates/gpu-compute) (`automataIA/onnx-vulkan-rs`) — upstream lineage for Vulkan compute abstractions in [`crates/gpu-compute`](./crates/gpu-compute).
- [`armybox`](https://github.com/PegasusHeavyIndustries/armybox) (`quinnjr/armybox`) — upstream POSIX applet lineage adapted onto `BoxVfs` in [`crates/flm-box`](./crates/flm-box).

## License

Dual-licensed under [Apache-2.0](./LICENSE-APACHE) or [MIT](./LICENSE-MIT).
