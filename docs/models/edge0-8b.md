# edge0-8b

8B-class sparse Mixture-of-Experts checkpoint built on the Ling 3.0 Bailing hybrid architecture (`BailingMoeV3ForCausalLM`, ~8.2B total / ~1.4B active parameters per token). Implemented in pure Rust via the Bailing adapter in [`crates/flm-model/src/arch/bailing/`](../../crates/flm-model/src/arch/bailing/mod.rs), supporting bounded `Class S` Direct I/O (`O_DIRECT` / `F_NOCACHE` / browser OPFS) expert streaming and full/GTT-spilled `Class R` residency with 16 trained prerouter lookahead heads and unmerged Recover-LoRA (`GraphWeights::upload_lora_overlay`).

## Model profile

Verified against `models/edge0-8b/config.json`, `model.safetensors`, `lora_edge0_8b.safetensors`, and `prerouter_edge0_8b.safetensors`:

| Item | Value |
| --- | --- |
| Architecture | `BailingMoeV3ForCausalLM` (`crates/flm-model/src/arch/bailing/`) |
| Parameter scale | ~8.2B total / ~1.4B active per token (`4,508,697,328 B` / `4.20 GiB` base checkpoint on disk) |
| Decoder layers | `24` (`layer 0` dense MLP `d_mlp = 4608`; `layers 1..=23` sparse MoE) |
| Hidden size / vocab / context | `D = 1536`, `vocab_size = 157,184` (untied `lm_head`), `max_position_embeddings = 131,072` |
| Hybrid attention (`layer_group_size = 4`) | `18` KDA linear-attention layers (`FP32` `16 × 128 × 128` recurrent state, conv1d `k = 4`) + `6` MLA layers (`3, 7, 11, 15, 19, 23`: `kv_lora_rank = 512`, `q_lora_rank = 256`, `qk_rope_head_dim = 64`, `rope_theta = 6 × 10^6`) |
| Routed & shared experts | `128` routed experts/layer (`2,944` total, `moe_intermediate_size = 512`) + `1` ungated shared expert (`512`) |
| Routing | Sigmoid group-constrained top-8 (`n_group = 8`, `topk_group = 4`, `routed_scaling_factor = 2.5`, `norm_topk_prob = true`) |
| Quantization | 4-bit affine (`group_size = 64`, single-source `bf16x2` `packed_sb` on GPU, lazy/coalesced MLA `kv_b_dense`) |
| Expert bundle layout | `model.layers.N.mlp.experts` (`1,327,104 B` / `1.266 MiB` per expert, `3.639 GiB` routed total) |
| Prerouter (`prerouter_edge0_8b.safetensors`) | `16` heads (`owners = 7..=22` predicting `8..=23`), `D_feat = 1792`, hidden `512`, `F16` (`38.8 MB`) |
| Recover-LoRA (`lora_edge0_8b.safetensors`) | `r = 16`, `alpha = 32.0` (`scale = 2.0`), `306` `F16` tensors (`16.4 MB`) on KDA/MLA attention & layer-0 dense MLP |
| Active working set | ~`0.5–1.0 GiB` streaming (`Class S`) / ~`4.33 GB` static GPU residency (`packed_sb`, `L180.A`) |
| Measured throughput (`2026-11-23`) | Discrete `AMD Radeon Pro W6400` (4 GiB GDDR6 + 125 GiB GTT, RADV): **`40.76 tok/s`** decode (`tg64 = 42.11`, `pp512 = 49.93`, `p50 = 24.46 ms`, `gpu = 23.62 ms/tok`, `4,538.2 MB` GPU, `1,054.7 MB` RSS, up from `26.41 tok/s`); `Class S` (`368`/`512`/`1,024` slots): `10.66`/`11.08`/`12.71 tok/s` (`h = 59.36%`/`67.73%`/`86.49%`, `1.13–2.00 GB` GPU); WebGPU `SoftMiss` (`368` slots): **`32.22 tok/s`** (`p50 = 29.04 ms`, `1,121.2 MB` GPU); `Threadripper PRO 7985WX` CPU: **`22.17 tok/s`** decode / `72.26 tok/s` prefill; Pixel 9 Pro `Mali-G715` `Class S` (`512` slots): `6.35 tok/s` (`1.32 GB` GPU). See [`docs/roadmap/TODO_benchmarks.md`](../roadmap/TODO_benchmarks.md) §N |

## Execution modes

- **`Class S` streaming (`--slots N`)**: Routed experts stream from `model.safetensors` over `DirectIoReader` (`O_DIRECT` / `F_NOCACHE`), `mmap`, or browser `OpfsSource` into a fixed `SlotPool` / `MultiChunkSlotPool`, with `PrefetchCoordinator` consuming the 16 prerouter lookahead heads.
- **`Class R` resident / VRAM + GTT spillover**: Keeps all 2,944 routed experts in GPU memory using single-source `bf16x2` `packed_sb` (saving ~`496 MiB` vs widened `f32` scales/biases) and two-phase spine-first VRAM + GTT upload on 4 GiB discrete cards.

## Usage

```bash
# Single-prompt run, interactive chat, and coding agent
flm run models/edge0-8b --prompt "Summarize Rust ownership in three bullet points." --max-tokens 128
flm run models/edge0-8b --slots 128 --prompt "Explain Multi-Head Latent Attention."
flm run models/edge0-8b --fit-print
flm chat models/edge0-8b
flm agent models/edge0-8b --workdir ./my-project

# Benchmarks (Vulkan static/GTT, Class S streaming, prefetch sweep, and CPU)
flm bench models/edge0-8b --backend vulkan --tokens 64 --warmup-tokens 8
flm bench models/edge0-8b --backend vulkan --slots 128 --tokens 64 --warmup-tokens 8
flm bench models/edge0-8b --backend cpu --tokens 64 --warmup-tokens 8
flm bench moe-prefetch --model models/edge0-8b --backend vulkan

# Serve OpenAI, Anthropic, Ollama, Gemini v1beta, WebSocket (/ws/v1/chat), and MCP (POST /mcp)
flm serve models/edge0-8b --host 127.0.0.1 --port 8083
```

## HTTP, WebSocket & MCP API

```bash
# Non-streaming OpenAI Chat Completions
curl -s http://127.0.0.1:8083/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-8b",
    "messages": [{"role": "user", "content": "Introduce yourself in two sentences."}],
    "temperature": 0.7,
    "max_tokens": 128
  }'

# Native SSE streaming
curl -N http://127.0.0.1:8083/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-8b",
    "messages": [{"role": "user", "content": "Count from one to five."}],
    "stream": true
  }'
```

See [`edge0-35b.md`](edge0-35b.md) and [`docs/serving.md`](../serving.md) for the full route table (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`, `/v1beta/...`, `/ws/v1/chat`, `POST /mcp`) and `agent.toml` configuration keys.
