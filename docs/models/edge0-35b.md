# `edge0-35b` (`Qwen3.5-MoE` / `Qwen3.6-35B-A3B`)

`edge0-35b` is a 35B-parameter sparse Mixture-of-Experts tier built on `Qwen3_5MoeForConditionalGeneration` (Qwen3.5 / Qwen3.6 35B-A3B hybrid MoE, ~3B active parameters per token). Implemented in pure Rust via the Qwen MoE adapter in [`crates/flm-model/src/arch/qwen/adapter.rs`](../../crates/flm-model/src/arch/qwen/adapter.rs), combining 4-shard Direct I/O (`O_DIRECT` / `F_NOCACHE`) expert streaming or two-phase spine-first VRAM + GTT residency (`flm-stream`), `ModelGpuRuntimeCache` shared lookahead weights (`flm-engine`), 33 trained prerouter lookahead heads, unmerged hot-swappable Recover-LoRA (`GraphWeights::upload_lora_overlay`), and browser WebGPU streaming (`OpfsSource` + `PreadBundleCache`).

## Model Profile

Values below reflect the on-disk `Qwen3_5MoeForConditionalGeneration` (`qwen3_5_moe`) and `Qwen3_6_35B` (`qwen3_6_35b`) adapter specifications in `crates/flm-model/src/arch/qwen/adapter.rs`:

Verified against `models/edge0-35b/config.json`, `model-00001-of-00004.safetensors`..`model-00004-of-00004.safetensors`, `lora_edge0_35b.safetensors`, and `prerouter_edge0_35b.safetensors`:

| Item                                         | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Architecture                                 | `Qwen3_5MoeForConditionalGeneration` / `Qwen3_6_35B` (`model_type = "qwen3_5_moe"`, `qwen3_5_moe_text`)                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Parameter scale                              | 35B total / ~3.0B active per token (`4` shards, `19.51 GB` / `18.17 GiB` base weights on disk)                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Decoder layers                               | `40` (all sparse MoE) + `1` MTP layer + optional `27`-layer `VisionTower` (`DeferredCheckpointTowers`, `hidden_size = 1152 -> 2048`, `patch_size = 16`)                                                                                                                                                                                                                                                                                                                                                                                                    |
| Hidden size / vocab / context                | `D = 2048`, `vocab_size = 248,320` (untied `lm_head`), `max_position_embeddings = 262,144` (fitted at load by `FitPlan::solve`)                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Hybrid attention (`3:1`)                     | `30` Gated DeltaNet linear-attention layers (`16` key heads × `128`, `32` value heads × `128`, conv1d `k = 4`, `FP32` state) + `10` gated GQA layers (`3, 7, ..., 39`: `16` Q / `2` KV heads, `head_dim = 256`, 3D M-RoPE `[11, 11, 10]`, `partial_rotary_factor = 0.25`, `rope_theta = 10^7`; uniform `Gqa` when `layer_types` is omitted)                                                                                                                                                                                                                    |
| Routed & shared experts                      | `256` routed experts/layer (`10,240` total, `moe_intermediate_size = 512`) + `1` gated shared expert (`512`)                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Routing                                      | `RoutingSpec::SoftmaxTopK` (`norm_topk_prob = true`, `num_experts_per_tok = 8` in `config.json`; `K = 4` adapter training profile)                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Quantization                                 | 4-bit affine (`group_size = 64`, single-source `bf16x2` `packed_sb` on GPU); 8-bit affine routers & shared-expert gates                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Expert bundle layout                         | `language_model.model.layers.N.mlp.switch_mlp` (`1,769,472 B` / `1.6875 MiB` per expert, `16.875 GiB` routed total)                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Prerouter (`prerouter_edge0_35b.safetensors`) | `33` heads (`owners = 6..=38` predicting `7..=39`), `D_feat = 2560`, hidden `512`, `F16` (`138.4 MB`), plus `ResidualGateCascade` (`SharedPrerouterWeights` / `SharedResidualGateCascadeWeights` cached in `ModelGpuRuntimeCache`)                                                                                                                                                                                                                                                                                                                         |
| Recover-LoRA (`lora_edge0_35b.safetensors`)  | `r = 16`, `alpha = 32.0` (`scale = 2.0`), `620` `F16` tensors (`42.4 MB`) on `linear_attn`, `self_attn`, & `shared_expert`                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| Active streaming working set                 | ~`2.9 GiB` spine + configurable `SlotPool` (`Class S`), or two-phase VRAM + GTT resident (`Class R`)                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Measured throughput (`2026-11-23`)           | Linux x86_64 workstation (`AMD Radeon Pro W6400` 4 GiB GDDR6 + 125 GiB GTT, Mesa 26.1.6 RADV Vulkan 1.4.354): **`13.70 tok/s`** decode / `15.23 tok/s` prefill (`p50 = 72.23 ms`, `p90 = 74.34 ms`, `gpu = 71.81 ms/tok`, `20,084.0 MB` GPU, `2,398.8 MB` RSS, up from `12.62 tok/s`); bounded `Class S` (`640`/`896` slots): `2.31`/`2.48 tok/s` (`h = 61.50%`/`66.92%`, `3,107.3`/`3,560.2 MB` GPU, `1,746.4`/`1,782.8 MB` RSS); `Threadripper PRO 7985WX` 64C CPU: **`12.09 tok/s`** decode / `31.71 tok/s` prefill (`p50 = 82.04 ms`, `10,333.3 MB` RSS). See [`docs/roadmap/TODO_benchmarks.md`](../roadmap/TODO_benchmarks.md) §N |

## Execution Modes (`Class S` Streaming & Two-Phase `Class R` VRAM + GTT)

`ExecutionPlan::derive` (`crates/flm-common/src/plan/execution.rs`) and `FitPlan::solve` (`crates/flm-common/src/memory_budget/memory_budget_fit/mod.rs`) select the operating point automatically from measured VRAM, `GTT`, and host RAM headroom:

- **Multi-shard `Class S` (`StreamedMoe`) streaming (`--slots N`)**: Routed experts (`10,240` across 4 safetensors shards) stream on demand through sector-aligned multi-shard `DirectIoReader` + `BouncePagePool` (`crates/flm-stream/src/direct_io/mod.rs`, `crates/flm-stream/src/direct_io/shards.rs`; `fcntl(F_NOCACHE)` / `BulkLoadPageCacheBypass` on macOS/iOS; `OpfsHandleMultiplexer` + bounded Tier-2 `PreadBundleCache` `min(avail / 3, 1.5 GiB)` on browser `wasm32`) and `UploadTimelineGate` into a fixed `SlotPool` (`VulkanSlotPool` or `MultiChunkSlotPool`, tagged `MemoryPriority::Low` while spine/KV buffers use `MemoryPriority::High`), driven by `PrefetchCoordinator` and the 33 prerouter lookahead heads.
- **Two-phase spine-first `Class R` (`ResidentMoe`) VRAM + GTT residency**: On discrete GPUs with sufficient host GTT (such as a 4 GiB GDDR6 + 125 GiB GTT RADV workstation), Phase 1 places the 100%-active spine (norms, hybrid attention, routers, shared experts, embeddings, `lm_head`, and LoRA overlays) in on-card `DEVICE_LOCAL` VRAM (reserving `128 MiB` of pure VRAM for KV/KDA/scratch) and Phase 2 spills expert tables into host-coherent GTT (`crates/flm-model/src/model/graph_weights/mod.rs`), enabling zero-fence single-submit `DecodeReplayCache` execution.
- **Hot-swap LoRA & adapter-scoped caching**: Co-located `lora_edge0_35b.safetensors` and per-request adapters bind via `GraphWeights::upload_lora_overlay` with embedded `qmv_packed_lora` SPIR-V and adapter-scoped `ConfigFingerprint` / `ShardedRadixKvCache` isolation.

## CLI Usage (`flm`)

### Single-prompt run, plan inspection, interactive chat, and coding agent

```bash
# Inspect load-time ExecutionPlan and FitPlan without generating
flm inspect models/edge0-35b --plan
flm run models/edge0-35b --fit-print

# Single-prompt generation (Vulkan GPU default; pass --backend cpu for host SIMD)
flm run models/edge0-35b --prompt "Explain Mixture-of-Experts routing in three sentences." --max-tokens 128

# Bounded Class S streaming with an explicit expert slot pool or prerouter toggle
flm run models/edge0-35b --slots 256 --prompt "Summarize hybrid linear and full attention."
flm --no-prerouter run models/edge0-35b --slots 256 --prompt "Compare LRU and lookahead prefetch."

# Interactive multi-turn chat and sandboxed coding agent
flm chat models/edge0-35b --thinking
flm agent models/edge0-35b --workdir ./my-project
```

### Benchmarking

```bash
# End-to-end prefill and decode throughput (Vulkan + GTT, Class S streaming, and CPU)
flm bench models/edge0-35b --backend vulkan --tokens 32 --warmup-tokens 4
flm bench models/edge0-35b --backend vulkan --slots 256 --tokens 32 --warmup-tokens 4
flm bench models/edge0-35b --backend cpu --tokens 32 --warmup-tokens 4

# Class S memory-budget sweep and speculative prefetch A/B
flm bench stream-moe --model models/edge0-35b --slot-budgets-mb 512,1024,2048,4096
flm bench moe-prefetch --model models/edge0-35b --backend vulkan
```

### Multi-protocol HTTP / SSE / WebSocket server (`flm serve`)

`flm serve` runs on `axum` + `tokio` (`crates/flm-serve`) backed by the multi-session `flm-runtime` worker (`RoundRobin` quantum interleaving, `ShardedRadixKvCache` prefix reuse, per-request LoRA, optional token-quota API keys, and coalesced multi-session decode batching; see [`docs/serving.md`](../serving.md)):

```bash
flm serve models/edge0-35b --host 127.0.0.1 --port 8085
```

## HTTP, WebSocket & MCP API

Key endpoints exposed on a single port:

| Method | Path                                                 | Protocol / Description                                                          |
| ------ | ---------------------------------------------------- | ------------------------------------------------------------------------------- |
| `GET`  | `/health`, `/healthz`                                | Readiness & health probes                                                       |
| `GET`  | `/v1/models`                                         | Loaded model & adapter discovery                                                |
| `POST` | `/v1/chat/completions`                               | OpenAI Chat Completions (JSON & streaming SSE, tool calls, `<think>` reasoning) |
| `POST` | `/v1/completions`, `/v1/embeddings`                  | OpenAI text completions (JSON & streaming SSE) and embeddings                   |
| `POST` | `/v1/responses`, `/v1/responses/compact`             | OpenAI Responses API (streaming SSE & compaction)                               |
| `POST` | `/v1/messages`, `/v1/messages/count_tokens`          | Anthropic Messages API (JSON, streaming SSE & token counting)                   |
| `POST` | `/api/chat`, `/api/generate`, `GET /api/tags`        | Ollama NDJSON streaming chat, generation, and model tags                        |
| `POST` | `/v1beta/models/{model}:streamGenerateContent`       | Gemini `v1beta` streaming endpoint                                              |
| `POST` | `/completion`, `/tokenize`                           | `llama.cpp` server compatibility (`GBNF` grammars, extended samplers)           |
| `GET`  | `/ws/v1/chat`                                        | Bidirectional `ChatEvent` WebSocket stream                                      |
| `POST` | `/mcp`                                               | Model Context Protocol JSON-RPC endpoint                                        |

### Non-streaming and SSE streaming requests

```bash
# Non-streaming OpenAI Chat Completions
curl -s http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-35b",
    "messages": [{"role": "user", "content": "Introduce yourself in two sentences."}],
    "temperature": 0.6,
    "max_tokens": 128
  }'

# Native SSE token streaming
curl -N http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-35b",
    "messages": [{"role": "user", "content": "Count from one to five."}],
    "temperature": 0.6,
    "max_tokens": 128,
    "stream": true
  }'

# Anthropic Messages API
curl -s http://127.0.0.1:8085/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-35b",
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "State one property of sparse MoE models."}]
  }'
```

## Embedded Rust SDK Usage (`flm-chat` / `flm-agent`)

The retired Python `AutoEngine` wrapper was replaced by the pure-Rust embedded SDK (`crates/flm-chat/src/sdk/mod.rs`, `crates/flm-agent/src/sdk/mod.rs`; see [`docs/sdk/embedding_and_agy_bridge.md`](../sdk/embedding_and_agy_bridge.md)):

```rust
use flm_chat::sdk::{
    Agent, CapabilitiesConfig, ComputeDevicePreference, ModelSpec, install_default_model_loader,
};

install_default_model_loader();

let spec = ModelSpec::local_path("models/edge0-35b")
    .with_device(ComputeDevicePreference::Auto)
    .with_context_length(32_768);
```

## Configuration Overrides

Runtime memory, context, CPU threading, sampling, and adapter settings are configured through canonical `agent.toml` / `agent.local.toml` keys ([`crates/flm-config`](../../crates/flm-config)) or CLI flags (`--backend`, `--slots`, `--prerouter` / `--no-prerouter`, `--temp`, `--top-p`, `--top-k`, `--max-tokens`, `--seed`, `--fit-print`). Architecture detection resolves automatically from `config.json` via `ArchRegistry` in [`crates/flm-model/src/arch/registry/mod.rs`](../../crates/flm-model/src/arch/registry/mod.rs).
