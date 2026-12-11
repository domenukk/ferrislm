# ferrisLM App (`app`)

<img align="right" src="assets/brand/ferrislm-icon.svg" alt="ferrisLM logo" width="120" height="120">

Cross-platform Flutter client for Android, iOS, Linux, macOS, Windows, and Web.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="../assets/screenshots/chat_workbench.png" alt="Chat and workbench" width="100%"/><br/>
      <sub><b>Chat &amp; Workbench</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="../assets/screenshots/model_setup.png" alt="Model manager" width="100%"/><br/>
      <sub><b>Model Manager</b></sub>
    </td>
  </tr>
</table>

## Overview

- **Backends**: `flm-ffi` (`flutter_rust_bridge`) on desktop and mobile, `flm-web` (WebGPU + OPFS worker) in the browser, and `flm-serve` or cloud APIs over HTTP/SSE/WebSocket for remote endpoints.
- **Adaptive UI**: Phone (`< 600 dp`), tablet (`600–1024 dp`), and 3-pane desktop workbench (`>= 1024 dp`).
- **Features**: Branching chats, reasoning cards, multimodal attachments, `flm-box` shell and `MontyRepl` Python workbench, Hugging Face Hub browser, local model manager, storage analyzer, embedded inference/MCP server, and scheduled tasks.

## Prerequisites

- **Rust `1.100+`** (pinned in [`../rust-toolchain.toml`](../rust-toolchain.toml))
- **Flutter `>= 3.24`** (`stable` channel, Dart `>= 3.5`)
- **`just`** and **Python `3.12+`** (for repository build recipes)
- **`wasm-pack`** (for browser WebGPU builds)

## Quickstart

Run from the repository root:

```bash
# Desktop (builds native libflm_ffi and launches the app)
just app-run
just build-desktop

# Browser WebGPU + OPFS worker
just build-web-app
just serve-web

# Android (16 KiB page-aligned arm64-v8a)
just android-debug-apk
just android-apk

# iOS (macOS + Xcode)
just ios-sim-build
just ios-build
```

> [!NOTE]
> Browser WebGPU and OPFS model downloads require a secure context (`http://127.0.0.1`, `http://localhost`, or `https://`).

## Testing & Linting

Run inside `app/`:

```bash
flutter analyze --no-pub
flutter test --no-pub
```

See [`../docs/getting-started.md`](../docs/getting-started.md), [`../docs/app.md`](../docs/app.md), [`../docs/web.md`](../docs/web.md), and [`../docs/android.md`](../docs/android.md) for platform-specific details.
