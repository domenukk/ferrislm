# `flm-cli`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="120" height="120">

Main command-line binary (`flm`) for `ferrisLM`: chat, coding agent, TUI, model downloader, benchmarks, and multi-protocol HTTP/MCP server.

## Build

```sh
cargo build --release --bin flm
```

## Commands

```sh
# Download and inspect
flm download <repo-or-alias>
flm inspect <model-dir>

# Run, chat, TUI, and sandboxed agent
flm run <model-dir> --prompt "Summarize Rust ownership." --max-tokens 128
flm chat <model-dir>
flm tui
flm agent <model-dir> --workdir . --prompt "Run cargo test and report failures."

# Serve OpenAI, Anthropic, Gemini, Ollama, WebSocket, and MCP
flm serve <model-dir> --host 127.0.0.1 --port 8080

# Benchmark, verify, and manage workspace/state
flm bench <model-dir> --backend vulkan --tokens 64 --warmup-tokens 8
flm changes
flm state export --output backup.flmstate
```

## License

Dual-licensed under [Apache-2.0](../../LICENSE-APACHE) or [MIT](../../LICENSE-MIT).
