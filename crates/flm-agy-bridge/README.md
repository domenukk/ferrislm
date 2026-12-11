# `flm-agy-bridge`

`agy-bridge` [`Runtime`](https://docs.rs/agy-bridge/latest/agy_bridge/agent/trait.Runtime.html) backend powered by [`flm-agent`](../flm-agent).

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

`flm-agy-bridge` implements `agy_bridge::agent::Runtime` on [`FlmRuntime`], allowing existing applications written against `agy_bridge::AgyBridge<R>` to execute turns, tools, hooks, and policies on the standalone `flm-agent` loop without modifying their `agy-bridge` imports.

## Quick Start

```rust
use agy_bridge::{AgentConfig, CapabilitiesConfig, PolicyRule, ToolError, ToolRegistry, llm_tool};
use flm_agent::ModelSpec;
use flm_agy_bridge::{FlmRuntime, flm_bridge, flm_bridge_with_model_spec};
use serde::Serialize;

#[derive(Debug, Serialize)]
struct SymbolLocation {
    symbol: String,
    address: &'static str,
}

/// Look up a symbol in the binary symbol table.
#[llm_tool(effect = "read_only", sanitize)]
async fn lookup_symbol(
    /// Symbol name to resolve.
    symbol: String,
) -> Result<SymbolLocation, ToolError> {
    Ok(SymbolLocation {
        symbol,
        address: "0x00401000",
    })
}

// 1. Default bridge resolving per-agent models from `AgentConfig`:
let bridge = flm_bridge();
assert_eq!(bridge.runtime().active_agent_count(), 0);

// 2. Bridge pre-configured with an explicit `flm_agent::ModelSpec`:
let spec = ModelSpec::openai_compatible("http://127.0.0.1:8080/v1", "qwen3-coder-30b");
let spec_bridge = flm_bridge_with_model_spec(spec);
assert_eq!(spec_bridge.runtime().active_agent_count(), 0);

// 3. Register strongly-typed `#[llm_tool]` tools and build an `AgentConfig`:
let mut tools = ToolRegistry::new();
tools.register(LookupSymbol);
assert_eq!(tools.len(), 1);

let config = AgentConfig::builder()
    .model("gemini-2.5-flash")
    .system_instructions("Concise code assistant.")
    .capabilities(CapabilitiesConfig::custom_tools_only())
    .policies([PolicyRule::AllowAll])
    .build();
assert_eq!(config.model, "gemini-2.5-flash");
assert_eq!(FlmRuntime::new().active_agent_count(), 0);
```

## Choosing Between `flm-agy-bridge` and `flm-agent::sdk`

| Integration Mode                                                       | Crate                          | When to Use                                                                                                                                                             |
| :--------------------------------------------------------------------- | :----------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pluggable `agy_bridge::agent::Runtime`**                             | `flm-agy-bridge`               | Your crate already depends on `agy-bridge` and accepts `AgyBridge<R>` (for example via `AgyBridge::with_runtime(FlmRuntime::new())` or `flm_agy_bridge::flm_bridge()`). |
| **Source-level `agy-bridge` alias or standalone SDK**                  | `flm-agent` (`flm_agent::sdk`) | You want zero dependency on `agy-bridge` (`use flm_agent::sdk as agy_bridge;` or `flm_agent::Agent::builder()`).                                                        |
| **Local GPU/CPU weights (`ModelSpec::local_path` / `ModelSpec::hub`)** | `flm-chat` (`flm_chat::sdk`)   | Call `flm_chat::sdk::install_default_model_loader()` before spawning agents on `FlmRuntime` or `flm_agent::Agent`.                                                      |

## Runnable Example

```bash
cargo run -p flm-agy-bridge --example flm_runtime_bridge
```

See [`docs/sdk/embedding_and_agy_bridge.md`](../../docs/sdk/embedding_and_agy_bridge.md) for full documentation.

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
