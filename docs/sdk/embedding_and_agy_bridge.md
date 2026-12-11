# Embedding the Agent & `agy-bridge` Drop-In Guide

`flm-agent` (`flm_agent` / `flm_agent::sdk`), `flm-chat` (`flm_chat::sdk`), and `flm-agy-bridge` (`FlmRuntime`) provide a Rust SDK for embedding the autonomous agent loop, registering strongly-typed custom tools, attaching middleware hooks, and defining local, Hugging Face Hub, or remote models directly in code.

---

## 1. Which Crate to Depend On

| Use Case                                                                                                                             | Dependency in `Cargo.toml`                                                         | What You Get                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Remote models (`OpenAI`, `Gemini`, `Anthropic`, `vLLM`, `Ollama`, `flm-serve`) or custom `InferenceBackend`**                      | `flm-agent = "0.2"` (or `agy-bridge = { package = "flm-agent", version = "0.2" }`) | Fast-compiling, GPU-free agent loop, `#[llm_tool]`, `ToolRegistry`, `Hooks`, `PolicyRule`, built-in HTTP/TLS SSE client (`SdkRemoteBackend`), and `FailoverBackend`, exported at `flm_agent`. |
| **Pluggable `agy_bridge::agent::Runtime` backend for existing `agy-bridge` callers**                                                 | `flm-agy-bridge = "0.2"`                                                           | [`FlmRuntime`](../../crates/flm-agy-bridge/src/runtime.rs) implementing `agy_bridge::agent::Runtime` (`flm_bridge()`, `flm_bridge_with_backend()`, `flm_bridge_with_model_spec()`).           |
| **Local GPU/CPU weights (`ModelSpec::local_path`), Hugging Face Hub auto-download (`ModelSpec::hub`), or full persistent `ChatApp`** | `flm-chat = "0.2"`                                                                 | Everything in `flm-agent` (`flm_chat::sdk`) plus `ChatModelBackendLoader` (`flm-engine` + `flm-runtime` + `flm-get`), `flm_chat::sdk::agent_builder()`, and `ChatApp::from_model_spec`.       |

---

## 2. Standalone Builder (`Agent::builder()`) & Custom Tools

You can register tools in three ways:

1. **`#[llm_tool]` functions/structs** via `.tool(MyTool)` or `ToolRegistry::register(MyTool)`.
2. **Inline typed async closures** via `.tool_fn(name, description, |args: MyArgs| async move { ... })` (JSON Schema is derived automatically from `MyArgs: Deserialize + JsonSchema`).
3. **`ToolRegistry`** (`flm_agent::sdk::tools::ToolRegistry` or `flm_agent::ToolRegistry`) via `.tools(registry)`.

```rust
use flm_agent::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
struct SymbolLocation {
    symbol: String,
    address: &'static str,
}

/// Read a symbol from the binary symbol table.
#[llm_tool(effect = "read_only", sanitize)]
async fn lookup_symbol(
    /// Symbol name.
    symbol: String,
) -> Result<SymbolLocation, ToolError> {
    Ok(SymbolLocation {
        symbol,
        address: "0x004011a0",
    })
}

#[derive(Deserialize, JsonSchema)]
struct HashArgs {
    input: String,
}

#[derive(Debug, Serialize)]
struct HashSummary {
    byte_len: usize,
}

async fn run_audit() -> Result<(), Error> {
    let agent = Agent::builder()
        .openai_compatible("http://127.0.0.1:8080/v1", "qwen3-coder")
        .system_instructions("You are a binary security auditor.")
        .capabilities(CapabilitiesConfig::custom_tools_only())
        .tool(LookupSymbol)
        .tool_fn("hash_input", "Compute length tag", |args: HashArgs| async move {
            Ok(HashSummary {
                byte_len: args.input.len(),
            })
        })
        .await?;

    // Single-call text response (runs all tool steps automatically):
    let text = agent.chat_text("Audit main").await?;
    println!("{text}");

    // Or stream chunks in real time:
    let mut stream = agent.chat("Hash 'hello'").await?;
    while let Some(chunk) = stream.next_chunk().await {
        match chunk? {
            StreamChunk::Thought(t) => eprint!("{t}"),
            StreamChunk::ToolCall { name, arguments, .. } => eprintln!("[tool] {name}({arguments})"),
            StreamChunk::Text(delta) => print!("{delta}"),
            _ => {}
        }
    }

    agent.shutdown().await?;
    Ok(())
}
```

---

## 3. Defining Models in Code (`ModelSpec`)

### 3.1 Local Weights on Disk (`ModelSpec::local_path` / `.local_model_path(...)`)

Load a directory containing `config.json` + `.safetensors` shards or a `.gguf` file directly in code via `flm_chat::sdk::agent_builder()` (which automatically installs `ChatModelBackendLoader`):

```rust
use flm_chat::sdk::{agent_builder, ComputeDevicePreference, Error, ModelSpec};

async fn run_local() -> Result<(), Error> {
    let agent = agent_builder()
        .model_spec(
            ModelSpec::local_path("/opt/models/edge0-8b")
                .with_device(ComputeDevicePreference::Auto) // Vulkan -> Wgpu/Metal -> Cpu
                .with_context_length(32_768)
                .with_temperature(0.2),
        )
        .await?;

    let reply = agent.chat_text("Summarize src/lib.rs").await?;
    agent.shutdown().await?;
    Ok(())
}
```

### 3.2 Hugging Face Hub Repository or Alias (`ModelSpec::hub`)

Specify any Hugging Face Hub repository (`"owner/repo"`) or short alias (`"qwen3.5-4b"`, `"edge0-8b"`). If the weights are not yet present in `cache_dir`, `flm-get` downloads and verifies them automatically:

```rust
use flm_chat::sdk::{install_default_model_loader, Agent, ModelSpec};

async fn run_hub() -> Result<(), flm_chat::sdk::Error> {
    install_default_model_loader();

    let agent = Agent::builder()
        .model_spec(
            ModelSpec::hub("qwen3.5-4b")
                .with_cache_dir("/var/cache/flm/models"),
        )
        .await?;

    let _ = agent.chat_text("Hello").await?;
    agent.shutdown().await?;
    Ok(())
}
```

### 3.3 Remote Models & Multi-Model Failover (`ModelSpec::remote`, `openai`, `openai_compatible`, `gemini`, `anthropic`)

```rust
use flm_agent::prelude::*;

async fn run_remote_with_failover() -> Result<(), Error> {
    let agent = Agent::builder()
        .model_spec(
            ModelSpec::gemini("gemini-2.5-pro")
                .with_api_key_env("GEMINI_API_KEY")
                .with_thinking_level(ThinkingLevel::High),
        )
        .fallback_models([
            ModelSpec::gemini("gemini-2.5-flash").with_api_key_env("GEMINI_API_KEY"),
            ModelSpec::openai_compatible("http://127.0.0.1:11434/v1", "qwen3:8b"),
            ModelSpec::anthropic("claude-sonnet-4-5").with_api_key_env("ANTHROPIC_API_KEY"),
        ])
        .compaction_model(ModelSpec::gemini("gemini-2.5-flash"))
        .await?;

    // Switch models dynamically mid-conversation:
    agent
        .switch_model(ModelSpec::openai_compatible("http://127.0.0.1:8080/v1", "edge0-35b"))
        .await?;

    agent.shutdown().await?;
    Ok(())
}
```

---

## 4. Persistent `ToolContext` (`SharedState`, Typed Extensions, & Structured Metadata)

Every `AgentHandle` and `ToolRegistry` owns a persistent `llm_tool::ToolContext` shared across all tool invocations in the session:

- **Key-Value `SharedState`**: `.with_state(key, val)`, `ctx.get_state(key, default)`, `ctx.set_state(key, val)`, and `agent.get_state(key, default)` / `agent.set_state(key, val)`.
- **Typed Extensions (`AnyMap`)**: `.with_ext(MyContext { ... })`, `ctx.get_ext::<MyContext>()`, `agent.get_ext::<MyContext>()`, plus automatic `ctx.get_ext::<Arc<ToolRegistry>>()`.
- **Conversation ID**: `ctx.conversation_id()` returns the active conversation ID.
- **Structured `ToolOutput` & `ToolError` Metadata**: Tools returning `ToolOutput::with_metadata(text, json)` or `ToolError::not_found(target, candidates)` automatically surface their JSON metadata on `PostToolCallContext.metadata` and `OnToolErrorContext.metadata` (`ctx.is_not_found()`).

---

## 5. Lifecycle Middleware `Hooks`, `PolicySet`, `McpServer`, & `TriggerSet`

`Hooks` supports all 11 lifecycle callback points (`HookCallback::*` with `Box::new(...)` or fluent `.with_*` / `.on_*` builders):

- `PreTurn` / `PostTurn`
- `TransformToolInput` (rewrite tool JSON arguments before execution)
- `PreToolCallDecide` (`HookResult::allow()` / `HookResult::deny(reason)`)
- `PostToolCall` (inspect `ctx.result` and `ctx.metadata`)
- `OnToolError` (inspect `ctx.error`, `ctx.metadata`, `ctx.is_not_found()`, and optionally return `Some(replacement)` to recover)
- `OnCompaction`, `OnSessionStart`, `OnSessionEnd`, `OnInteraction`
- `Stop` (`StopHookResult::allow()` or `StopHookResult::continue_with("follow-up prompt")` to automatically continue multi-step autonomous runs)

---

## 6. Drop-In Migration from `agy-bridge`

You can integrate `ferrisLM` with `agy-bridge` in two ways:

1. **Pluggable `Runtime` via [`crates/flm-agy-bridge`](../../crates/flm-agy-bridge)** — keep `use agy_bridge::*;` unchanged and pass `FlmRuntime` to `AgyBridge`:

```rust
use agy_bridge::{AgentConfig, AgyBridge, CapabilitiesConfig, PolicyRule};
use flm_agy_bridge::FlmRuntime;

let bridge = AgyBridge::with_runtime(FlmRuntime::new());
let config = AgentConfig::builder()
    .model("gemini-2.5-flash")
    .capabilities(CapabilitiesConfig::custom_tools_only())
    .policies([PolicyRule::AllowAll])
    .build();
```

2. **Source-level module alias via `flm_agent::sdk` (or `flm_chat::sdk`)** — `flm_agent::sdk` mirrors the `agy-bridge` module hierarchy and types directly without depending on the `agy-bridge` crate:

- `AgyBridge::builder().build()?` / `flm_chat::sdk::bridge_builder()`
- `bridge.agent(config).tools(registry).hooks(hooks).with_ext(state).await?`
- `AgentConfig::builder()` and struct literals `AgentConfig { ..Default::default() }`
- `CapabilitiesConfig::custom_tools_only()`, `CapabilitiesConfig::read_only()`, `CapabilitiesConfig::full()`
- `GeminiConfig`, `ModelConfig`, `ModelEntry`, `GenerationConfig`, `ThinkingLevel`
- `Hooks::new()`, `HookCallback::PreToolCallDecide(Box::new(...))`, `HookResult { allow, message }`, `StopHookResult`
- `PolicyRule` (`Allow`, `Deny`, `AllowAll`, `DenyAll`, `AskUser`, `WorkspaceOnly`, `AllowTool`, `DenyTool`, `AskUserForTool`), `PolicySet`, `safe_defaults()`, `confirm_run_command()`, `ask_user(...)`
- `McpServer` (`stdio`, `sse`, `streamable_http`) and `TriggerSet` (`on_subagent_complete`, `every_secs`, `cron`)
- `#[llm_tool]`, `ToolRegistry`, `ToolError`, `ToolOutput`, `ToolContext`, `SharedState`

```rust
use flm_agent::sdk as agy_bridge;
// or, when using local GPU/CPU weights:
// use flm_chat::sdk as agy_bridge;
```
