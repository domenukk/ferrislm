# Documentation

<img align="right" src="../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="180" height="180">

Start with **[`getting-started.md`](getting-started.md)** to install, download a model, and run the CLI, server, desktop/mobile app, or browser WebGPU app.

Repository-wide references: [`README.md`](../README.md) · [`CONTRIBUTING.md`](../CONTRIBUTING.md) · [`crates/README.md`](../crates/README.md) · [`DESIGN.md`](../DESIGN.md) · [`AGENTS.md`](../AGENTS.md) · [`TODO.md`](../TODO.md).

## Start Here (User & Operator Guides)

| Guide                                                                | What it covers                                                                                                       |
| :------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------- |
| [`getting-started.md`](getting-started.md)                           | Prerequisites, 60-second CLI/agent/server quickstart, apps, `agent.toml`, and troubleshooting.                       |
| [`serving.md`](serving.md)                                           | Running `flm serve`: OpenAI, Anthropic, Gemini, Ollama, `llama.cpp`, WebSocket, and MCP endpoints, auth, and quotas. |
| [`app.md`](app.md)                                                   | Cross-platform Flutter app (`app/`) and `flm-ffi` (`flutter_rust_bridge`) bridge.                                    |
| [`web.md`](web.md)                                                   | Browser WebAssembly + WebGPU + OPFS target (`flm-web`) and multi-tab worker runtime.                                 |
| [`android.md`](android.md)                                           | Android NDK cross-compilation, 16 KiB ELF page alignment, and device/emulator testing.                               |
| [`adding-a-model.md`](adding-a-model.md)                             | Running new checkpoints and adding new model architectures in Rust (`crates/flm-model/src/arch/`).                   |
| [`sdk/embedding_and_agy_bridge.md`](sdk/embedding_and_agy_bridge.md) | Embedding `flm-agent` / `flm-chat` in Rust and using the `agy-bridge` adapter.                                       |

## Integrate & Embed (Developer READMEs)

| Crate / Guide                                                              | What it covers                                                                         |
| :------------------------------------------------------------------------- | :------------------------------------------------------------------------------------- |
| [`sdk/embedding_and_agy_bridge.md`](sdk/embedding_and_agy_bridge.md)       | Embedded Rust SDK (`flm-agent`, `flm-chat`) and `agy-bridge` integration guide.        |
| [`../crates/flm-agent/README.md`](../crates/flm-agent/README.md)           | Agent runtime (`AgentLoop`, `ToolRegistry`, `Policy`, Monty Python, MCP, subagents).   |
| [`../crates/flm-chat/README.md`](../crates/flm-chat/README.md)             | Branching conversation DAG, `redb` store, remote SSE providers, and slash commands.    |
| [`../crates/flm-agy-bridge/README.md`](../crates/flm-agy-bridge/README.md) | `agy-bridge` `Runtime` adapter backed by `flm-agent`.                                  |
| [`../crates/flm-serve/README.md`](../crates/flm-serve/README.md)           | Single-port OpenAI, Anthropic, Gemini, Ollama, `llama.cpp`, WebSocket, and MCP server. |
| [`../crates/flm-ffi/README.md`](../crates/flm-ffi/README.md)               | Native `flutter_rust_bridge` boundary for Android, iOS, Linux, macOS, and Windows.     |
| [`../crates/flm-web/README.md`](../crates/flm-web/README.md)               | Browser `wasm32` Dedicated Web Worker (WebGPU + OPFS + `OpfsChatStore`).               |
| [`../crates/README.md`](../crates/README.md)                               | Full directory of all 34 workspace crates.                                             |

## Agent, Tools & Security

| Document                                                                                                   | What it covers                                                                                                   |
| :--------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| [`agent.md`](agent.md)                                                                                     | Agent runtime (`flm-agent`) and conversation core (`flm-chat`): tool calls, streaming parser, loop, persistence. |
| [`agent_core.md`](agent_core.md)                                                                           | Cross-run agent architecture: `flm-config`, profiles, permissions, multi-agent scheduling.                       |
| [`security_model.md`](security_model.md)                                                                   | Trust boundaries, threat mitigations, explicit non-guarantees, and exploit tests.                                |
| [`agent/mcp.md`](agent/mcp.md)                                                                             | Model Context Protocol server, client, namespacing, and approval flow.                                           |
| [`agent/hooks.md`](agent/hooks.md)                                                                         | Lifecycle hooks (`PreToolUse`, `TurnEnd`, `PreCompact`, goal hook).                                              |
| [`agent/skills_and_commands.md`](agent/skills_and_commands.md)                                             | Slash commands, `.agents/skills/` loader, and consent gates.                                                     |
| [`agent/supervision.md`](agent/supervision.md)                                                             | Sub-agent supervision: lifecycle, `RunBudget`, attach, and steer.                                                |
| [`agent/jj_workspace_vcs.md`](agent/jj_workspace_vcs.md)                                                   | In-process Jujutsu (`jj-lib`) workspace VCS, `BoxVfs`, and kernel sandbox.                                       |
| [`agent/mobile_and_system_tools.md`](agent/mobile_and_system_tools.md)                                     | Native mobile and host system tools (`HostDeviceBridge`).                                                        |
| [`agent/handoff_mobile_intents_and_python_runtime.md`](agent/handoff_mobile_intents_and_python_runtime.md) | Subagent handoff, mobile OS intents, and embedded `monty` Python runtime.                                        |
| [`agent/mailbox_and_introspection.md`](agent/mailbox_and_introspection.md)                                 | Inter-agent queues (`AgentMailboxHub`) and trajectory introspection.                                             |
| [`agent/usability_and_compaction.md`](agent/usability_and_compaction.md)                                   | Context salience compaction, bookmarking, and headless execution.                                                |
| [`agent/durable_orchestration.md`](agent/durable_orchestration.md)                                         | Durable execution across restarts (`DurableOrchestrator`).                                                       |

## Engine, Models & Hardware

| Document                                       | What it covers                                                                                    |
| :--------------------------------------------- | :------------------------------------------------------------------------------------------------ |
| [`architecture.md`](architecture.md)           | Tensor formats (`SafeTensors`, `GGUF`, `Strata`), quantization, adapters, and execution policies. |
| [`runtime.md`](runtime.md)                     | Multi-session scheduling (`flm-runtime`), cancellation, session tiering, and prefix caching.      |
| [`moe.md`](moe.md)                             | MoE routing and specification (`MoESpec`, group top-k, residency).                                |
| [`prerouter.md`](prerouter.md)                 | Cross-token expert-routing prediction for streaming prefetch.                                     |
| [`attention.md`](attention.md)                 | `AttentionSpec` taxonomy (`GQA`, `MLA`, `KDA`).                                                   |
| [`streaming.md`](streaming.md)                 | SSD and OPFS expert-layer streaming (`flm-stream`).                                               |
| [`coprocessor.md`](coprocessor.md)             | Optional NPU/coprocessor seam (`graph-device`).                                                   |
| [`hardware.md`](hardware.md)                   | Supported hardware tiers and memory architecture.                                                 |
| [`cpu_profiling.md`](cpu_profiling.md)         | Single-token and single-op CPU profiling guide.                                                   |
| [`models/edge0-8b.md`](models/edge0-8b.md)     | Model card, benchmarks, and CLI/API usage for `edge0-8b`.                                         |
| [`models/edge0-35b.md`](models/edge0-35b.md)   | Model card, benchmarks, and CLI/API usage for `edge0-35b`.                                        |
| [`models/edge0-145b.md`](models/edge0-145b.md) | Model card, Strata pack spec, and usage for `edge0-145b` / `edge0-120b`.                          |

## App UX, CI & Design Specifications

| Document                                                                                                 | What it covers                                                                   |
| :------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------- |
| [`ci.md`](ci.md)                                                                                         | CI jobs, local `just lint` gates, and testing matrix.                            |
| [`app_studio.md`](app_studio.md)                                                                         | Adaptive Studio UX spec: workbench, artifacts, WebView sandbox, file browser.    |
| [`app_verification.md`](app_verification.md)                                                             | App acceptance and verification ladder (`A0`–`A9`).                              |
| [`design/engineering_standards.md`](design/engineering_standards.md)                                     | Citation rules, file-size caps, and evidence requirements.                       |
| [`design/gpu_and_streaming.md`](design/gpu_and_streaming.md)                                             | GPU compute (`gpu-compute`, Vulkan/WebGPU) and expert streaming design.          |
| [`design/memory_budget_and_hot_path.md`](design/memory_budget_and_hot_path.md)                           | Memory budget solver and zero-allocation decode hot path.                        |
| [`design/time_to_first_token.md`](design/time_to_first_token.md)                                         | TTFT optimizations: prefix caching, batched prefill, pipeline cache persistence. |
| [`design/prefix_cache.md`](design/prefix_cache.md)                                                       | Multi-agent copy-on-write prefix sharing and radix cache.                        |
| [`design/model_architecture.md`](design/model_architecture.md)                                           | `flm-model` graph lowering and kernel selection.                                 |
| [`design/multi_arch.md`](design/multi_arch.md)                                                           | Multi-architecture `Architecture` trait and per-family adapter rules.            |
| [`design/multi_model_orchestration.md`](design/multi_model_orchestration.md)                             | Multi-model wave scheduling, tier routing, and park/resume residency.            |
| [`design/target_model.md`](design/target_model.md)                                                       | Reference tensor inventory and routing math for `edge0-8b`.                      |
| [`design/multimodal_tokenizer.md`](design/multimodal_tokenizer.md)                                       | Multimodal tokenizer and media pipeline (`PromptPlan`).                          |
| [`design/numerics_and_quant.md`](design/numerics_and_quant.md)                                           | Quantization formats, parity tolerances, and `wgsl-tmpl` shaders.                |
| [`design/shader_template_safety.md`](design/shader_template_safety.md)                                   | Compile-time shader template validation.                                         |
| [`design/training_and_quant.md`](design/training_and_quant.md)                                           | On-device fine-tuning (`flm-train`) and quantization (`flm-quant`).              |
| [`design/serve.md`](design/serve.md)                                                                     | Normative server architecture for `flm-serve`.                                   |
| [`design/web_engine.md`](design/web_engine.md)                                                           | In-browser engine internals: async readback, layering, and OPFS loader.          |
| [`design/web_sandbox_and_browser.md`](design/web_sandbox_and_browser.md)                                 | Cross-platform Web Sandbox (`WebSandboxBackend`) and browser driver.             |
| [`design/browser_e2e.md`](design/browser_e2e.md)                                                         | End-to-end browser testing and worker protocol generation.                       |
| [`design/application_surface.md`](design/application_surface.md)                                         | Application surface: FFI boundary, trajectory DB, onboarding, telemetry.         |
| [`design/user_control_plane.md`](design/user_control_plane.md)                                           | Canonical stop/steer/see control channels and attachments.                       |
| [`design/context_and_sampling.md`](design/context_and_sampling.md)                                       | Rust-owned `ContextLedger` and sampling policy precedence.                       |
| [`design/persistence_and_resume.md`](design/persistence_and_resume.md)                                   | Rust-owned persistence, session resume, and config editing.                      |
| [`design/async_task_lifecycle.md`](design/async_task_lifecycle.md)                                       | Async task ownership, parking, timers, and shutdown semantics.                   |
| [`design/agent_command_capabilities.md`](design/agent_command_capabilities.md)                           | Agent command surface: prefix queries, advisor, rewind, verify.                  |
| [`design/agentic_loop_optimality.md`](design/agentic_loop_optimality.md)                                 | Agent loop and tool runtime hardening design.                                    |
| [`design/auto_linking_and_resource_references.md`](design/auto_linking_and_resource_references.md)       | Pure-Rust auto-linking and typed AST resource references.                        |
| [`design/conversation_overview_and_notifications.md`](design/conversation_overview_and_notifications.md) | Conversation overview sorting, badges, `ask_question`, and notifications.        |
| [`design/terminal_emulator_and_agent_console.md`](design/terminal_emulator_and_agent_console.md)         | Dual-engine terminal (`flm-box` + System PTY + `monty` REPL).                    |
| [`design/ensemble_parallel_turns.md`](design/ensemble_parallel_turns.md)                                 | Ensemble and parallel split turns with shared prefill and CoW branches.          |
| [`design/personal_assistant_and_channels.md`](design/personal_assistant_and_channels.md)                 | Markdown memory vault, heartbeats, mesh nodes, and chat channels.                |
| [`design/elimination_of_cross_platform_stubs.md`](design/elimination_of_cross_platform_stubs.md)         | Cross-platform stub and silent-fallback elimination.                             |
| [`design/llama_cpp_parity.md`](design/llama_cpp_parity.md)                                               | `llama.cpp` and Ollama kernel, sampler, and server parity.                       |
| [`design/llama_cpp_parity_ecosystem.md`](design/llama_cpp_parity_ecosystem.md)                           | GGUF import, registry pulls, Jinja templates, GBNF, and eval parity.             |
| [`design/ollama_comparison.md`](design/ollama_comparison.md)                                             | Architectural comparison of Ollama vs. `ferrisLM`.                               |
| [`design/opencode_parity_and_ux_optimality.md`](design/opencode_parity_and_ux_optimality.md)             | CLI and ecosystem integration (`acp`, `attach`, `pr`) and progressive UX.        |
| [`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md)                           | Conformance strategy, Lavapipe CI, and benchmark provenance.                     |
| [`design/benchmarks_results.md`](design/benchmarks_results.md)                                           | Recorded benchmark results and anti-fabrication gate.                            |
| [`design/benchmarks_mac_and_android_analysis.md`](design/benchmarks_mac_and_android_analysis.md)         | Apple Silicon UMA and Android memory/streaming benchmark analysis.               |

## Historical Migration & Roadmap Archives

| File                                                                     | What it is                                                                      |
| :----------------------------------------------------------------------- | :------------------------------------------------------------------------------ |
| [`python_migration.md`](python_migration.md)                             | Historical mapping from the retired Python/MLX prototype to the Rust workspace. |
| [`roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md)               | Benchmark verification tracks and hardware measurement matrix.                  |
| [`roadmap/archive_l0_l9.md`](roadmap/archive_l0_l9.md)                   | Archived milestones L0–L9.                                                      |
| [`roadmap/archive_l10_l14.md`](roadmap/archive_l10_l14.md)               | Archived milestones L10–L14.                                                    |
| [`roadmap/archive_l15_l20.md`](roadmap/archive_l15_l20.md)               | Archived milestones L15–L20.                                                    |
| [`roadmap/archive_l21_l26.md`](roadmap/archive_l21_l26.md)               | Archived milestones L21–L26.                                                    |
| [`roadmap/TODO_archive_l34_l54.md`](roadmap/TODO_archive_l34_l54.md)     | Archived completed tracks L34–L54.                                              |
| [`roadmap/TODO_archive_l57_l68.md`](roadmap/TODO_archive_l57_l68.md)     | Archived completed tracks L57–L68.                                              |
| [`roadmap/TODO_archive_l69_l77.md`](roadmap/TODO_archive_l69_l77.md)     | Archived completed tracks L69–L77.                                              |
| [`roadmap/TODO_archive_l78_l81.md`](roadmap/TODO_archive_l78_l81.md)     | Archived completed tracks L78–L81.                                              |
| [`roadmap/TODO_archive_l82_l91.md`](roadmap/TODO_archive_l82_l91.md)     | Archived completed tracks L82–L91.                                              |
| [`roadmap/TODO_archive_l103_l139.md`](roadmap/TODO_archive_l103_l139.md) | Archived completed tracks L103, L110–L139.                                      |
| [`roadmap/TODO_archive_l104_l109.md`](roadmap/TODO_archive_l104_l109.md) | Archived completed tracks L104–L109.                                            |
| [`roadmap/TODO_archive_l140_l145.md`](roadmap/TODO_archive_l140_l145.md) | Archived completed tracks L140–L145.                                            |

## License

Dual-licensed under [Apache-2.0](../LICENSE-APACHE) or [MIT](../LICENSE-MIT).
