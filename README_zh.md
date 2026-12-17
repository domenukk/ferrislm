<div align="center">

<img src="assets/ferrislm-logo.svg" alt="ferrisLM — 基于 Rust 构建的本地 AI 助手、编程智能体与模型服务器" width="780">

[![crates.io](https://img.shields.io/crates/v/flm-cli?style=for-the-badge&logo=rust)](https://crates.io/crates/flm-cli)
[![Web App](https://img.shields.io/badge/Web%20App-dmnk.co%2Fferrislm-f74c00?style=for-the-badge)](https://dmnk.co/ferrislm/app/)
[![Rust](https://img.shields.io/badge/rustc-1.100+-orange?style=for-the-badge&logo=rust)](./rust-toolchain.toml)
[![Platforms](https://img.shields.io/badge/platforms-Android%20%7C%20iOS%20%7C%20Linux%20%7C%20macOS%20%7C%20Windows%20%7C%20Web-success?style=for-the-badge)](#组件概览)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue?style=for-the-badge)](./LICENSE-MIT)

[English](./README.md) · 中文 · [官网](https://dmnk.co/ferrislm/) · [在线网页版](https://dmnk.co/ferrislm/app/) · [快速开始](#快速开始) · [入门指南](./docs/getting-started.md) · [CLI 与服务器](#cli-与服务器) · [云端与远程](#云端与远程) · [客户端与网页版](#客户端与网页版) · [文档](#文档)

</div>

在 Vulkan、Metal（MoltenVK）、CPU SIMD 与浏览器 WebGPU 上本地运行量化 SafeTensors 和 GGUF 模型，并在同一工具沙箱下接入 Gemini、OpenAI、Anthropic、OpenRouter、Ollama 及远程 `flm-serve` 节点。

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/chat_workbench.png" alt="对话与工作区" width="100%"/><br/>
      <sub><b>对话与工作区</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/model_setup.png" alt="模型管理与存储" width="100%"/><br/>
      <sub><b>模型管理</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/settings.png" alt="工具、智能体与内嵌服务" width="100%"/><br/>
      <sub><b>工具、智能体与服务</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/permissions.png" alt="安全、隐私与沙箱设置" width="100%"/><br/>
      <sub><b>安全与沙箱</b></sub>
    </td>
  </tr>
</table>

## 组件概览

| 目标                     | 路径                                                   | 说明                                                                                                    |
| :----------------------- | :----------------------------------------------------- | :------------------------------------------------------------------------------------------------------ |
| **CLI 与服务器 (`flm`)** | [`crates/flm-cli`](./crates/flm-cli)                   | 对话、编程智能体、TUI、模型下载、基准测试及多协议 HTTP/MCP 服务。                                       |
| **桌面与移动端应用**     | [`app/`](./app) + [`crates/flm-ffi`](./crates/flm-ffi) | 基于 `flutter_rust_bridge` 的 Android、iOS、Linux、macOS、Windows 客户端。                              |
| **浏览器网页版**         | [`app/`](./app) + [`crates/flm-web`](./crates/flm-web) | Flutter Web + WASM/WebGPU Worker，通过 OPFS 流式读取权重（[在线体验](https://dmnk.co/ferrislm/app/)）。 |

## 快速开始

可直接在支持 WebGPU 的浏览器中打开 **[dmnk.co/ferrislm/app](https://dmnk.co/ferrislm/app/)**，或安装 `flm` CLI（需要 **Rust 1.100+**，[`rust-toolchain.toml`](./rust-toolchain.toml)）：

```bash
# 从 crates.io 安装
cargo install flm-cli

# 或从源码构建
git clone https://github.com/domenukk/ferrislm.git
cd ferrislm
cargo build --release --bin flm
export PATH="$PWD/target/release:$PATH"
```

检查后端、下载模型并开始对话：

```bash
flm doctor                        # 检查 GPU / 后端可用性
flm search "gemma-4" --limit 5    # 浏览 Hugging Face Hub 模型
flm download edge0-8b             # 或任意 hf://owner/repo / ollama://<model>
flm chat models/edge0-8b
```

完整环境配置、`agent.toml` 说明及常见问题请参阅 **[`docs/getting-started.md`](./docs/getting-started.md)**。

## CLI 与服务器

```bash
# 交互对话、TUI 与单次推理
flm chat <model-dir> --resume
flm tui
flm run <model-dir> --prompt "用三点总结 Rust 所有权机制。"

# 沙箱编程智能体与修改记录
flm agent <model-dir> --workdir ./my-project
flm changes
flm diff <turn_id>
flm revert <turn_id>

# 导出 / 导入便携状态
flm state export backup.flmstate
flm state import backup.flmstate

# 单端口提供 OpenAI、Anthropic、Gemini、Ollama、WebSocket 与 MCP 接口
flm serve <model-dir> --host 127.0.0.1 --port 8080 \
  --api-key "client:flm_sk_secret:rpm=30;tpm=50000;concurrency=2"
```

## 云端与远程

无内置硬编码云端默认模型，请通过 `--remote-model` 或 `agent.local.toml` 指定模型 ID：

```bash
export GEMINI_API_KEY="..."
flm agent --provider gemini --remote-model <model-id> --workdir .

export OPENAI_API_KEY="..."
flm agent --provider openai --remote-model <model-id> --workdir .

# 本地 Ollama 或远程 flm-serve 节点
flm agent --provider custom --remote-url http://127.0.0.1:11434/v1/chat/completions --remote-model <model-id>
```

## 客户端与网页版

```bash
just app-run         # 启动桌面开发版（自动构建原生 FFI）
just build-desktop   # 构建桌面发布包
just android-apk     # 构建 Android 发布 APK（16 KiB 页对齐 arm64-v8a）
just ios-build       # 构建 iOS 发布包（macOS + Xcode）
just build-web-app   # 构建 WASM Worker 与 Flutter Web（app/build/web/）
just serve-web       # 本地预览 http://127.0.0.1:8085
```

> [!NOTE]
> 浏览器 WebGPU 与 OPFS 模型下载需要安全上下文（`http://127.0.0.1`、`http://localhost` 或 `https://`）。

静态落地页（[`landing/`](./landing)）与在线网页版托管于 **[dmnk.co/ferrislm](https://dmnk.co/ferrislm/)**（推送到 `main` 时由 [`.github/workflows/pages.yml`](./.github/workflows/pages.yml) 自动部署）。如需自行托管，可在本地打包静态站点（自动包含 `.nojekyll` 与自适应子路径的 `_site/app/`）：

```bash
python3 scripts/pack_web.py --out-dir _site --no-zip
```

## 开发命令

```bash
just fmt       # 格式化 Rust、Dart、TOML、JSON 与 Markdown
just lint      # Clippy (-D warnings)、flutter analyze、WGSL 与规范检查
just test      # Rust workspace 测试
just app-test  # Flutter 测试
```

## 文档

**从这里开始**

- [`docs/getting-started.md`](./docs/getting-started.md) — 分步安装、配置与排查指南
- [`docs/serving.md`](./docs/serving.md) — HTTP、WebSocket 与 MCP 服务（`flm serve`）
- [`docs/agent.md`](./docs/agent.md) — 智能体运行时、工具、权限与沙箱
- [`docs/adding-a-model.md`](./docs/adding-a-model.md) — 运行新权重与在 Rust 中添加模型架构

**集成与嵌入（面向开发者）**

- [`docs/sdk/embedding_and_agy_bridge.md`](./docs/sdk/embedding_and_agy_bridge.md) — 嵌入式 Rust SDK 与 `agy-bridge` 集成指南
- [`crates/flm-agent/README.md`](./crates/flm-agent/README.md) · [`crates/flm-chat/README.md`](./crates/flm-chat/README.md) · [`crates/flm-agy-bridge/README.md`](./crates/flm-agy-bridge/README.md) — 智能体循环、对话 DAG 与 `agy-bridge` 适配器
- [`crates/flm-serve/README.md`](./crates/flm-serve/README.md) · [`crates/flm-ffi/README.md`](./crates/flm-ffi/README.md) · [`crates/flm-web/README.md`](./crates/flm-web/README.md) — HTTP/MCP 服务器、原生 FFI 桥接与浏览器 WASM/WebGPU Worker

**客户端与参考**

- [`docs/app.md`](./docs/app.md) · [`docs/web.md`](./docs/web.md) · [`docs/android.md`](./docs/android.md) — Flutter 客户端、浏览器 WebGPU/OPFS 与 Android 构建
- [`docs/architecture.md`](./docs/architecture.md) — 引擎架构、张量格式与量化
- [`crates/README.md`](./crates/README.md) · [`docs/README.md`](./docs/README.md) — Workspace crate 目录与完整文档索引

## 致谢

- [`gpu-compute`](https://crates.io/crates/gpu-compute)（`automataIA/onnx-vulkan-rs`）— [`crates/gpu-compute`](./crates/gpu-compute) 中 Vulkan 计算抽象的上游来源。
- [`armybox`](https://github.com/PegasusHeavyIndustries/armybox)（`quinnjr/armybox`）— 适配至 [`crates/flm-box`](./crates/flm-box) `BoxVfs` 的 POSIX 工具上游来源。

## 许可证

采用 [Apache-2.0](./LICENSE-APACHE) 或 [MIT](./LICENSE-MIT) 双重许可。
