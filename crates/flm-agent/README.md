# `flm-agent`

Agent loop, tool registry, security policy, and embedded Rust SDK for `ferrisLM`.

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

`flm-agent` runs the multi-step reasoning and tool-calling loop (`AgentLoop`), manages built-in and custom tools (`ToolRegistry`), enforces workspace and permission policies (`Policy`), and provides a drop-in compatible SDK (`flm_agent::sdk`) for `agy-bridge`.

## Quick Start: Embed an Agent in Code

```rust
use flm_agent::prelude::*;
use serde::Serialize;

#[derive(Debug, Serialize)]
struct SymbolLocation {
    symbol: String,
    address: &'static str,
}

/// Look up a symbol in the project index.
#[llm_tool(effect = "read_only", sanitize)]
async fn lookup_symbol(
    /// Symbol name to search for.
    symbol: String,
) -> Result<SymbolLocation, ToolError> {
    Ok(SymbolLocation {
        symbol,
        address: "0x00401000",
    })
}

# async fn example(backend: std::sync::Arc<dyn flm_agent::InferenceBackend>) -> Result<(), flm_agent::sdk::Error> {
let agent = Agent::builder()
    .backend(backend)
    .system_instructions("Concise code assistant.")
    .capabilities(CapabilitiesConfig::custom_tools_only())
    .tool(LookupSymbol)
    .await?;

let reply = agent.chat_text("Where is main?").await?;
agent.shutdown().await?;
# Ok(())
# }
```

## Defining Models in Code

Use [`ModelSpec`](src/sdk/models/mod.rs) to configure local weights, Hugging Face Hub repositories, or remote SSE endpoints directly in Rust:

```rust
use flm_agent::prelude::*;

// 1. Local model directory or .gguf file on disk (use with `flm_chat::sdk::install_default_model_loader()`)
let local = ModelSpec::local_path("/models/edge0-8b")
    .with_device(ComputeDevicePreference::Vulkan)
    .with_context_length(32_768);

// 2. Hugging Face Hub repository or alias (auto-downloaded into cache_dir when missing)
let hub = ModelSpec::hub("qwen3.5-4b")
    .with_cache_dir("/models/cache");

// 3. Remote OpenAI-compatible, Gemini, or Anthropic endpoints
let openai = ModelSpec::openai_compatible("http://127.0.0.1:8080/v1", "qwen3-coder-30b")
    .with_api_key("sk-...");
let gemini = ModelSpec::gemini("gemini-2.5-pro")
    .with_thinking_level(ThinkingLevel::High);
let claude = ModelSpec::anthropic("claude-sonnet-4-5");

assert_eq!(local.model_id(), "edge0-8b");
assert_eq!(hub.model_id(), "qwen3.5-4b");
assert_eq!(openai.model_id(), "qwen3-coder-30b");
assert_eq!(gemini.model_id(), "gemini-2.5-pro");
assert_eq!(claude.model_id(), "claude-sonnet-4-5");
```

## `agy-bridge` Compatibility

Existing crates using `agy-bridge` can either alias `flm_agent::sdk as agy_bridge` (or `flm_chat::sdk as agy_bridge` when loading local GPU/CPU weights) or plug [`flm-agy-bridge`](../flm-agy-bridge) (`FlmRuntime`) into `agy_bridge::AgyBridge`:

```rust
use flm_agent::sdk as agy_bridge;
use agy_bridge::{config::AgentConfig, prelude::*, tools::ToolRegistry, AgyBridge};

let bridge = AgyBridge::builder().build().unwrap();
let mut registry = ToolRegistry::new();
let config = AgentConfig::builder()
    .model("gemini-2.5-flash")
    .capabilities(CapabilitiesConfig::custom_tools_only())
    .policies([PolicyRule::AllowAll])
    .build();
assert_eq!(config.model, "gemini-2.5-flash");
assert!(registry.is_empty());
let _ = bridge;
```

## Runnable Example

```bash
cargo run -p flm-agent --example embedded_agent
```

See [`docs/sdk/embedding_and_agy_bridge.md`](../../docs/sdk/embedding_and_agy_bridge.md) for full details.

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
