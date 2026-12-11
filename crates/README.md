# ferrisLM Crates

<img align="right" src="../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="120" height="120">

All **34** Cargo workspace crates in `ferrisLM`. Layering is enforced by `scripts/check_layering.py` so core, config, serving, VCS, and agent crates build without Vulkan.

## Core & Engine

| Crate                                  | Purpose                                                                                    |
| :------------------------------------- | :----------------------------------------------------------------------------------------- |
| [`flm-common`](./flm-common)           | Domain types, `DType`/`Shape`, `ModelSpec`, `ExecutionPlan`/`FitPlan`, memory probes.      |
| [`flm-safetensors`](./flm-safetensors) | `SafeTensors` and GGUF v2/v3 parsers, 64-bit `ByteSource`, zero-copy `mmap`/OPFS readers.  |
| [`flm-quant`](./flm-quant)             | Affine 4/8-bit, FP8/MXFP4, and GGUF K/I-quant formats, repackers, CPU dequant/matmul.      |
| [`flm-simd`](./flm-simd)               | Runtime-dispatched SIMD primitives (`AVX2`, `AVX-512`, `NEON`, `wasm32 simd128`).          |
| [`flm-cpu-kernels`](./flm-cpu-kernels) | Multi-threaded CPU GEMV/GEMM, norm, RoPE, activation, and attention kernels.               |
| [`flm-ops`](./flm-ops)                 | `GpuTensor`, templated WGSL shaders (`KernelRegistry`), and `CpuDevice` reference ops.     |
| [`flm-model`](./flm-model)             | Architecture registry, `SafeTensors`/GGUF loaders, forward graph lowering, LoRA overlay.   |
| [`flm-train`](./flm-train)             | Autograd tape, GPU `QLoRA`, pretraining, distillation, and disk-streamed LOMO.             |
| [`flm-stream`](./flm-stream)           | SSD and OPFS expert streaming, direct I/O, slot pools, and LFU-LRU residency.              |
| [`flm-tokenizer`](./flm-tokenizer)     | `BPE`/`Unigram`/`WordPiece`/`RWKV` tokenizers, chat templates, multimodal `PromptPlan`.    |
| [`flm-engine`](./flm-engine)           | Chunked prefill, decode orchestration, speculative verification, and constrained sampling. |
| [`flm-audio`](./flm-audio)             | Pure-Rust speech synthesis and audio codecs across native and `wasm32`.                    |

## Compute & Shaders

| Crate                                        | Purpose                                                                              |
| :------------------------------------------- | :----------------------------------------------------------------------------------- |
| [`gpu-compute`](./gpu-compute)               | Backend-neutral GPU compute seam with `vulkan` (incl. MoltenVK) and `wgpu` backends. |
| [`gpu-compute-derive`](./gpu-compute-derive) | `#[derive(ShaderType)]` layout verification against WGSL alignment rules.            |
| [`wgsl-tmpl`](./wgsl-tmpl)                   | Build-time and runtime typed preprocessor for `.tmpl.wgsl`/`.wesl`/`.metal`/`.glsl`. |

## Runtime, Serving & Clients

| Crate                            | Purpose                                                                                  |
| :------------------------------- | :--------------------------------------------------------------------------------------- |
| [`flm-runtime`](./flm-runtime)   | Multi-session scheduler, `RadixKvCache`, CoW forks, LoRA cache, and `LocalBackend`.      |
| [`flm-serve`](./flm-serve)       | OpenAI, Anthropic, Gemini, Ollama, `llama.cpp`, WebSocket, and MCP HTTP server.          |
| [`flm-get`](./flm-get)           | Hugging Face / `ollama://` discovery and resumable SHA-256 Range downloader.             |
| [`flm-cli`](./flm-cli)           | `flm` CLI binary (`run`, `chat`, `tui`, `agent`, `serve`, `download`, `bench`, `state`). |
| [`flm-ffi`](./flm-ffi)           | `flutter_rust_bridge` native boundary for Android, iOS, Linux, macOS, and Windows.       |
| [`flm-web`](./flm-web)           | Browser `wasm32` Dedicated Web Worker (`WebGPU` + OPFS + `OpfsChatStore`).               |
| [`flm-markdown`](./flm-markdown) | Shared Markdown AST, syntax highlighting (`syntect`), and ANSI renderer.                 |

## Agent, Sandbox & VCS

| Crate                                | Purpose                                                                                   |
| :----------------------------------- | :---------------------------------------------------------------------------------------- |
| [`flm-config`](./flm-config)         | `agent.toml` schema, layer precedence, `SecretVault`, and path/SSRF validators.           |
| [`flm-agent`](./flm-agent)           | `AgentLoop`, `ToolRegistry` (`#[llm_tool]`), `Policy`, Monty Python, MCP, subagents, SDK. |
| [`flm-agy-bridge`](./flm-agy-bridge) | `agy-bridge` `Runtime` adapter backed by `flm-agent`.                                     |
| [`flm-chat`](./flm-chat)             | Branching conversation DAG, `redb` store, remote SSE providers, slash commands.           |
| [`flm-box`](./flm-box)               | `#![forbid(unsafe_code)]` POSIX shell and applet engine over `BoxVfs`.                    |
| [`agent-vcs-core`](./agent-vcs-core) | `#![forbid(unsafe_code)]` ignore matching, manifests, diff, and 3-way merge primitives.   |
| [`jj-tree-sync`](./jj-tree-sync)     | Pure-Rust colocated `.jj` and `.git` object, tree, commit, and ref writer.                |
| [`flm-vcs`](./flm-vcs)               | In-process Jujutsu/Git workspace VCS with pure-Rust SSHv2 and Smart-HTTP sync.            |

## Coprocessors & Testing

| Crate                                           | Purpose                                                                        |
| :---------------------------------------------- | :----------------------------------------------------------------------------- |
| [`graph-device`](./graph-device)                | GPU-free trait seam for non-blocking speculative coprocessor execution.        |
| [`flm-testkit`](./flm-testkit)                  | Shared tolerance assertions, memory checks, golden loaders, and `MockBackend`. |
| [`flm-fuzz`](./flm-fuzz)                        | `#![forbid(unsafe_code)]` LibAFL, Autarkie, and Nautilus fuzzing harnesses.    |
| [`autarkie-derive`](./flm-fuzz/autarkie-derive) | `#[derive(Autarkie)]` tape encode/decode proc macro for `flm-fuzz`.            |

## License

Dual-licensed under [Apache-2.0](../LICENSE-APACHE) or [MIT](../LICENSE-MIT).
