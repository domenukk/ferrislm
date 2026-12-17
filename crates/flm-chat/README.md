# `flm-chat`

Conversation state engine, `redb 5.0` trajectory store, remote SSE providers, and full-stack embedded SDK for `ferrisLM`.

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

`flm-chat` owns `ChatApp`, non-destructive DAG conversation branching (`ConversationTree`), `redb 5.0` persistence (`RedbTrajectoryStore`), trigram search (`ConversationSearchIndex`), fast-lane step scheduling (`LocalStepScheduler`), local tool-schema compaction (`compact_tool_specs_for_local`), remote cloud protocols (`OpenAiCompatible`, `GeminiNative`, `AnthropicMessages` with `SecretVault` credential resolution), and the full-stack SDK (`flm_chat::sdk`).

## Defining Local, Hub, and Remote Models in Code

`flm_chat::sdk` connects `flm_agent::sdk` to the local GPU/CPU inference engine (`flm-engine` + `flm-runtime`) and Hugging Face Hub downloader (`flm-get`):

```rust
use flm_chat::sdk::{
    install_default_model_loader, Agent, CapabilitiesConfig, ComputeDevicePreference, ModelSpec,
};

install_default_model_loader();

let local_spec = ModelSpec::local_path("/models/edge0-8b")
    .with_device(ComputeDevicePreference::Auto)
    .with_context_length(32_768);

let hub_spec = ModelSpec::hub("qwen3.5-0.8b")
    .with_cache_dir("/models/cache");

let remote_spec = ModelSpec::openai_compatible("http://127.0.0.1:8080/v1", "edge0-35b");

assert_eq!(local_spec.model_id(), "edge0-8b");
assert_eq!(hub_spec.model_id(), "qwen3.5-0.8b");
assert_eq!(remote_spec.model_id(), "edge0-35b");
let _ = (Agent::builder(), CapabilitiesConfig::custom_tools_only());
```

You can also open a full `ChatApp` directly from any `ModelSpec` via `ChatApp::from_model_spec(chat_config, model_spec).await`.

## Feature Flags

- `local-inference` _(enabled by default)_: Links `flm-engine`, `flm-runtime`, `flm-quant`, and `flm-train` for on-device weight loading, quantization, local tier routing, and speculative prefill.
- **Pure-agent mode (`default-features = false`)**: Drops all local-inference, GPU, shader, and media-codec dependencies (`flm-engine`, `flm-model`, `flm-ops`, `flm-runtime`, `flm-train`, `flm-quant`, `wgpu`, `ash`, `naga`, `image`, `symphonia`, `hound`). Keeps `ChatApp`, `redb` persistence, `AgentLoop`, sandboxed tools, MCP, and remote/custom `InferenceBackend`s (`ModelSpec::Remote` / `ModelSpec::Backend`); `ModelSpec::LocalPath` and `ModelSpec::Hub` fail fast with an actionable error.

```toml
[dependencies]
flm-chat = { version = "0.2.3", default-features = false }
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
