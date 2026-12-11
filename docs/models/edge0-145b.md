# `edge0-145b` (`qwen4exp` / Strata Latent Sparse MoE)

`edge0-145b` is a 145B-parameter Latent Sparse Mixture-of-Experts tier built on the `qwen4exp` (`Qwen3.8-Flash-Next`) architecture (~6.6B active parameters per token), packaged in the multi-file **Strata** pack format (`Edge0/Edge0-145B-q3k`, `Edge0/Edge0-145B-NVFP4`, and sibling `Edge0/Edge0-120B-q3k` with 120B total / ~6.1B active parameters and `ELL = 1280`). The pure-Rust loader, block codecs, GPU kernels, two-mode residency solver, and runtime live in [`crates/flm-model/src/strata/mod.rs`](../../crates/flm-model/src/strata/mod.rs), [`crates/flm-quant/src/strata/mod.rs`](../../crates/flm-quant/src/strata/mod.rs), [`crates/flm-ops/src/kernels/strata/mod.rs`](../../crates/flm-ops/src/kernels/strata/mod.rs), [`crates/flm-common/src/memory_budget/strata_fit/mod.rs`](../../crates/flm-common/src/memory_budget/strata_fit/mod.rs), and [`crates/flm-engine/src/strata_exec/mod.rs`](../../crates/flm-engine/src/strata_exec/mod.rs), unified across CLI (`crates/flm-cli/src/cmd/strata_cmd/mod.rs`), server (`crates/flm-serve/src/strata_backend.rs`), native FFI (`crates/flm-ffi/src/mount/lifecycle.rs`), and browser OPFS/WebGPU (`crates/flm-web/src/backend/strata_web.rs`).

## Model Profile

Values below reflect the validated `qwen4exp` geometry parsed from `model-skeleton.gguf`, `model.json`, `index.txt`, `native_experts.txt`, and `ple-fp8.gguf` in [`crates/flm-model/src/strata/config.rs`](../../crates/flm-model/src/strata/config.rs) and [`crates/flm-model/src/strata/layout.rs`](../../crates/flm-model/src/strata/layout.rs):

| Item                                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Architecture                          | `qwen4exp` (`Qwen3.8-Flash-Next` Latent Sparse MoE + 4-stream Hyper-Connections + 3-gram Per-Layer Embeddings)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Variants & parameter scale            | `Edge0/Edge0-145B-q3k`: `145B` total / `~6.6B` active (`ELL = 1792`, `Q3_K` gate/up + `IQ4_NL` down + `scales/l*.f32`); `Edge0/Edge0-145B-NVFP4`: `145B` total / `~6.6B` active (`ELL = 1792`, `NVFP4` gate/up/down + 16-byte per-expert tail); sibling `Edge0/Edge0-120B-q3k`: `120B` total / `~6.1B` active (`ELL = 1280`, sharing identical `model-skeleton.gguf`, `ple-fp8.gguf`, `dense.bin`, and `labels.bin`)                                                                                                                                                                                                                                                                                |
| Decoder layers                        | `48` transformer layers (`36` Gated DeltaNet recurrent + `12` full QSA indexed GQA at interval `4`: layers `3, 7, ..., 47`), plus `blk.1` PLE residual block and optional `mtp/` draft & `mmproj-BF16.gguf` vision projector                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Hidden size / vocab / context         | `H = 2560`, `vocab_size = 248,320` (untied `Q8_0` `token_embd.weight` & `output.weight`, `~675 MiB` each), `RMSNorm` `eps = 1e-6`, `trained_context_len = 262,144` (fitted per host by `StrataFitPlan::solve`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Hyper-Connections (`HC`)              | `4` residual streams (`hc = 4`, flattened width `10,240`), bottleneck `low_rank = 320` (`hc_attn_*`, `hc_ffn_*`, and `output_hc_*`: `F32` norm, `BF16` `down`/`up`/`inject`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Hybrid attention (`3:1`)              | `36` Gated DeltaNet (`GDN`) layers (`16` key heads × `128`, `48` value heads × `128`, `V = 6144`, causal depthwise conv1d `d_conv = 4`, `C = 10,240`, `FP32` state) + `12` full QSA GQA layers (`24` Q / `2` KV heads, `head_dim = 256`, sigmoid query gating, partial `NeoX` M-RoPE `n_rot = 64`, `mrope_sections = [11, 11, 10, 0]`, `rope_freq_base = 10^7`, `compress_ratios = 4` block-mean key pooling, 4-head DSA Lightning Indexer `idx_key_dim = 128`, `top_k = 2048`)                                                                                                                                                                                                                     |
| Latent Sparse MoE & shared expert     | `512` routed experts/layer (`24,576` total, `top_k = 10`), `G = 8` routing groups (`labels.bin`), group-pruned down/up projections `D: [2560 -> 1792]` (`1280` on 120B) and `U: [1792 -> 2560]` (`latent_dense_{q8,q4}.bin`), latent SwiGLU `A: [1792 -> 640 -> 1792]` (`experts.bin`), plus `1` sigmoid-gated shared SwiGLU expert (`n_ff_shared = 640`)                                                                                                                                                                                                                                                                                                                                           |
| Per-Layer Embeddings (`ple-fp8.gguf`) | `16` hash heads (`ngram_size = 3`, `heads_per_ngram = 8`, `head_dim = 160`, `16 × 160 = 2560`) in `f8_e4m3` (`160 B/row`, `2,560 B/tok`, `51.20 GB` / `47.68 GiB` archive — never `mmap`'d; always streamed via `pread` / 64-bit `ByteSource` with a bounded 4-way LRU cache) and dilated causal depthwise conv1d (`conv_kernel = 4`, `hist_rows = 9`)                                                                                                                                                                                                                                                                                                                                              |
| Tokenizer & chat template             | Qwen3.8 split BPE (`tokenizer/`), `<\|im_start\|>` / `<\|im_end\|>` (`eos_token_id = 248046`), `<\|endoftext\|>` (`248044`), native `<think>...</think>` reasoning channel and `<tool_call>` parsing                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Measured throughput (`2026-11-26`)    | Desktop (`AMD Radeon PRO W6400` + `Threadripper PRO 7985WX`, `32`T CPU `ResidentFast` `Q8_0` D/U): `pp128 = 40.72`, `pp512 = 44.50`, `tg = 8.76–9.85 tok/s` (`VmRSS = 46.70 GiB`, `RssAnon = 267.5 MiB`, `VmSwap = 0`); Desktop `LowRamStream`: `3.72 pp / 0.24 tg tok/s` (`2.39 GiB` `VmRSS`). Physical Android (`Google Pixel Fold`, `12 GB` RAM, `6`T CPU `LowRamStream` `Q4_0` D/U): `flm run` `0.351 pp / 0.064 tg tok/s` (`2.27 GiB` `VmRSS`, `484.4 MiB` `RssAnon`, `0` swap, `0` `lmkd` kills); benchmark suite `0.127–0.134 pp / 0.033–0.034 tg tok/s` (`2,361.1 MiB` `VmRSS`, `508.3 MiB` `RssAnon`, `0` swap). See [`docs/roadmap/TODO_benchmarks.md`](../roadmap/TODO_benchmarks.md) §P |

## Strata Pack Format (Pack Index v3 & Native Experts v6)

A Strata pack directory stores the non-expert trunk, latent `D`/`U` projections, routed latent experts, and 3-gram PLE table in separate archives so each component uses its optimal storage access pattern (`crates/flm-get/src/strata_pack/mod.rs`, `crates/flm-model/src/strata/storage/mod.rs`):

| File / Directory                     | `Edge0-145B-q3k` Size                        | Role & Format                                                                                                                                                                                                                                                              |
| ------------------------------------ | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model-skeleton.gguf`                | `5.58 GiB` (`5,991,569,248 B`)               | GGUF v3 trunk weights (`general.architecture = "qwen4exp"`): `token_embd`, `output.weight`, `HC`, `GDN`, `QSA` + Lightning Indexer, `PLE` block, routers, and shared experts. Parsed header-only without whole-file `mmap` (`crates/flm-model/src/strata/gguf_header.rs`). |
| `index.txt` + `dense.bin`            | `115 KiB` + `1.43 GiB` (`1,538,625,024 B`)   | `# strata pack index v3` (`align 64`, `1,367` tensors) dense auxiliary pool. Omitted under `StrataDownloadProfile::MobileLowRam`.                                                                                                                                          |
| `native_experts.txt` + `experts.bin` | `1.5 KiB` + `37.32 GiB` (`40,076,574,720 B`) | `# strata native experts v6` (`1,630,720 B` per expert blob on 145B-q3k): `Q3_K` (`11`) gate/up + `IQ4_NL` (`20`) down with `scales/l*.f32`, or `NVFP4` (`40`) gate/up/down with a 16-byte `[s_gate, s_up, s_down, 0]` per-expert tail (`no scales/`).                     |
| `latent_dense_q8.bin`                | `3.49 GiB` (`3,743,416,320 B`)               | `Q8_0` (`34 B / 32` elems) `[L][D: G*ELL x H, U: G*H x ELL]` group projections (`G = 8`), default for `ResidentFast`.                                                                                                                                                      |
| `latent_dense_q4.bin`                | `1.85 GiB` (`1,981,808,640 B`)               | `Q4_0` (`18 B / 32` elems) `[L][D, U]` group projections, default for `LowRamStream`.                                                                                                                                                                                      |
| `labels.bin`                         | `96 KiB` (`98,304 B`)                        | `[L, E]` expert-to-group routing label map (`48 × 512`).                                                                                                                                                                                                                   |
| `scales/l*.f32`                      | `48` files (`Q3_K` only)                     | Per-layer shared column-scale inverse factors applied to `Q3_K` latent expert inputs.                                                                                                                                                                                      |
| `ple-fp8.gguf`                       | `47.68 GiB` (`51,200,246,112 B`)             | `per_layer_token_embd.weight` 16-head 3-gram `f8_e4m3` table (`160 B/row`, `2,560 B/tok`), streamed exclusively via `pread` / 64-bit `ByteSource::read_exact_at_u64` (`crates/flm-model/src/strata/ple.rs`).                                                               |
| `model.json` & `tokenizer/`          | metadata + split BPE                         | Pack manifest and Qwen3.8 tokenizer assets; optional `mtp/`, `mmproj-BF16.gguf` (`866 MiB`), and `profile.bin`.                                                                                                                                                            |

Structural classification (`CheckpointPackKind::StrataPack` in [`crates/flm-get/src/strata_pack/mod.rs`](../../crates/flm-get/src/strata_pack/mod.rs)) inspects remote repository trees and local directories with zero hardcoded model-name allowlists. On hosts with `<= 24 GiB` RAM (or `wasm32`), `StrataDownloadProfile::Auto` selects `MobileLowRam`, omitting `latent_dense_q8.bin`, `dense.bin`, `mtp/`, `mmproj`, and `profile.bin`. When pulling sibling packs (`Edge0-145B` and `Edge0-120B`), `flm-get` deduplicates matching LFS SHA-256 blobs (`ple-fp8.gguf`, `model-skeleton.gguf`, `dense.bin`, `labels.bin`) via local hardlinks or copies without re-downloading.

## Two-Mode Residency (`StrataFitPlan`)

[`StrataFitPlan::solve`](../../crates/flm-common/src/memory_budget/strata_fit/mod.rs) (`crates/flm-common/src/memory_budget/strata_fit/mod.rs`) derives residency, `D`/`U` precision, PLE cache budget, and context length from probed host RAM and GPU device caps:

- **`ResidentFast` (Desktop / High-RAM Workstation)**: Selected automatically when `skeleton + D/U + experts + session_state + 64 MiB PLE cache + 64 MiB workspace + 8 GiB headroom` fits inside available RAM. Uses `latent_dense_q8.bin` (`Q8_0`), memory-maps the trunk, `D`/`U`, and `experts.bin` (`~47 GiB` clean file-backed `mmap`, `~250–268 MiB` `RssAnon`), streams `ple-fp8.gguf` through a `64 MiB` 4-way LRU row cache, defaults to `context_len = 8,192`, and optionally accelerates linear projections (`qmv_kquant`, `strata_bf16_gemv`, `strata_nvfp4_gemv`) via [`StrataGpuAccel`](../../crates/flm-model/src/strata/gpu_accel/mod.rs) when beneficial within VRAM budget.
- **`LowRamStream` (Mobile / Constrained Host)**: Selected automatically whenever full residency exceeds host headroom (targeting peak `VmRSS <= 3.5 GiB` and `RssAnon <= 1.2 GiB`, with an adaptive `4.10 GiB` ceiling on 12+ GB mobile devices when `MemAvailable >= 5.20 GiB` and effective budget `>= 3.40 GiB`). Selects `latent_dense_q4.bin` (`Q4_0`), defaults to `context_len = 4,096`, sizes the PLE cache to `16 MiB`, and streams `output.weight` in `32 MiB` chunks. Each trunk layer's tensors are coalesced into compact file extents (`max_packed_layer_bytes = 154.5 MiB` / `161,982,336 B`) read through a 2-slot double buffer (`DoubleBufferLayerStream`) with `Advice::DontNeed` page-cache release. On 12 GB mobile hosts `latent_dense_q4.bin` is pinned as a clean read-only `mmap` (`RssFile`); on tighter 8 GB hosts or explicit tight caps, active `D`/`U` groups stream directly from `File` via `pread`, alongside the active top-10 routed expert blobs per layer. Across live mobile/low-RAM runs, working memory stays at `~2.27–2.39 GiB` peak `VmRSS` and `~484–531 MiB` `RssAnon` with `0` swap and `0` `lmkd` kills.

## CLI, Server & FFI Usage

### Model Acquisition & Plan Inspection

`pull` is a CLI alias for `flm download` (`crates/flm-cli/src/cli_commands.rs`). Short names discovered via Hub search or full Hugging Face repo IDs both resolve structurally through `flm-get`:

```bash
# Pull Edge0-145B (Q3_K default or NVFP4) or sibling Edge0-120B
flm pull edge0-145b
flm pull Edge0/Edge0-145B-q3k --folder edge0-145b
flm pull Edge0/Edge0-145B-NVFP4 --folder edge0-145b-nvfp4
flm pull Edge0/Edge0-120B-q3k --folder edge0-120b

# Header-only zero-mmap inspection and closed-form StrataFitPlan output
flm inspect models/edge0-145b --plan
flm inspect models/edge0-145b --plan --json
```

### Single-Prompt Run, Benchmarking, Chat & Agent

Sampling controls use `--temp`, `--top-p`, `--top-k`, `--max-tokens`, and `--greedy`. `flm run`, `flm bench`, `flm chat`, and `flm agent` detect Strata pack directories automatically via [`crates/flm-cli/src/cmd/strata_cmd/mod.rs`](../../crates/flm-cli/src/cmd/strata_cmd/mod.rs):

```bash
# Single-prompt generation (non-thinking greedy and reasoning --thinking)
flm run models/edge0-145b --no-thinking --greedy --max-tokens 128 \
  --prompt "Write a concise binary search in Rust."
flm run models/edge0-145b --thinking --temp 0.6 --top-p 0.95 --top-k 20 --max-tokens 256 \
  --prompt "Explain the memory tradeoff between Gated DeltaNet and full GQA."

# End-to-end prefill/decode throughput and /proc memory benchmark
flm bench models/edge0-145b --tokens 32
flm bench models/edge0-145b --backend cpu --tokens 32 --json

# Interactive multi-turn chat and sandboxed coding agent
flm chat models/edge0-145b --thinking
flm agent models/edge0-145b --workdir ./my-project
```

### HTTP / SSE / WebSocket Server (`flm serve`), `flm-ffi`, & Browser OPFS

- **`flm serve`**: Launches [`StrataBackend`](../../crates/flm-serve/src/strata_backend.rs) (`crates/flm-serve/src/strata_backend.rs`) implementing both `flm_serve::InferenceBackend` and `flm_agent::InferenceBackend`, serving the full multi-protocol endpoint table (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/api/chat`, `/api/generate`, `/v1beta/...`, `/ws/v1/chat`, `/mcp`; see [`docs/serving.md`](../serving.md) and [`edge0-35b.md`](edge0-35b.md)):

```bash
flm serve models/edge0-145b --host 127.0.0.1 --port 8085

# Streaming OpenAI Chat Completions request against StrataBackend
curl -N http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "edge0-145b-q3k",
    "messages": [{"role": "user", "content": "Summarize how latent MoE D/U group pruning works."}],
    "temperature": 0.6,
    "max_tokens": 128,
    "stream": true
  }'
```

- **`flm-ffi` Auto-Discovery**: Native Flutter desktop and mobile builds automatically detect Strata pack directories via `is_strata_pack_directory` in [`crates/flm-ffi/src/mount/selectors.rs`](../../crates/flm-ffi/src/mount/selectors.rs) and mount `StrataBackend` via `StrataEngine::is_strata_pack_dir` in [`crates/flm-ffi/src/mount/lifecycle.rs`](../../crates/flm-ffi/src/mount/lifecycle.rs), reusing the mounted `Arc<StrataBackend>` across rebinds and releasing memory cleanly on Android `trim_memory` callbacks.
- **Browser `wasm32` (`flm-web`)**: Multi-file Strata packs mount over 64-bit `OpfsByteSource` handles via [`crates/flm-web/src/backend/strata_web.rs`](../../crates/flm-web/src/backend/strata_web.rs) without hitting the 4 GiB `wasm32` linear-memory ceiling.

## Sibling Variants (`Edge0-145B-NVFP4` & `Edge0-120B`)

- **`Edge0/Edge0-145B-NVFP4`**: Retains the identical `qwen4exp` trunk (`H = 2560`, `ELL = 1792`, `48` layers, `ple-fp8.gguf`) and replaces `Q3_K` / `IQ4_NL` + `scales/l*.f32` in `experts.bin` with uniform `NVFP4` (type `40`) gate/up/down blocks plus a 16-byte `[s_gate, s_up, s_down, 0]` per-expert scale tail (`crates/flm-quant/src/strata/fp8_nvfp4.rs`, `crates/flm-ops/shaders/strata_nvfp4_gemv.tmpl.wgsl`).
- **`Edge0/Edge0-120B-q3k`**: Shares the exact same `model-skeleton.gguf` (`5.58 GiB`), `ple-fp8.gguf` (`47.68 GiB`), `dense.bin` (`1.43 GiB`), and `labels.bin` (`96 KiB`) — deduplicated automatically via LFS SHA-256 hardlinks when both packs coexist under `models/` — while narrowing latent width from `ELL = 1792` to `ELL = 1280` (`~6.1B` active parameters, `experts.bin` `26.66 GiB` / `28,626,124,800 B`, `latent_dense_q8.bin` `2.49 GiB`, `latent_dense_q4.bin` `1.32 GiB`).

## Measured Benchmarks (`Edge0-145B-q3k`)

All numbers below are live hardware measurements recorded on `2026-11-26` and archived in [`docs/roadmap/TODO_benchmarks.md`](../roadmap/TODO_benchmarks.md) §P:

| Host & Residency Mode                                                                            | Prefill (`pp`)                             | Decode (`tg`)       | Peak `/proc` `VmRSS` / `RssAnon` / `VmSwap` | Notes                                                   |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------ | ------------------- | ------------------------------------------- | ------------------------------------------------------- |
| Desktop (`AMD Radeon PRO W6400` + `Threadripper PRO 7985WX`, `32`T `ResidentFast`, `Q8_0` D/U)   | `pp128: 40.72 tok/s`, `pp512: 44.50 tok/s` | `8.76–9.85 tok/s`   | `46.70 GiB` / `267.5 MiB` / `0 kB`          | Full file-backed mmap, coherent Rust & factual output   |
| Desktop (`Threadripper PRO 7985WX`, `LowRamStream`, `Q4_0` D/U)                                  | `3.72 tok/s`                               | `0.24 tok/s`        | `2.39 GiB` `VmRSS` / `0 kB` swap            | Bounded mobile-mode streaming check on workstation      |
| Physical Android (`Google Pixel Fold`, `12 GB` RAM, `6`T `LowRamStream`, `Q4_0` D/U, `flm run`)  | `0.351 tok/s`                              | `0.064 tok/s`       | `2.27 GiB` / `484.4 MiB` / `0 kB`           | `0` `lmkd` kills, `exit_code = 0`, accurate completions |
| Physical Android (`Google Pixel Fold`, `12 GB` RAM, `6`T `LowRamStream`, `Q4_0` D/U, §P.2 suite) | `0.127–0.134 tok/s`                        | `0.033–0.034 tok/s` | `2,361.1 MiB` / `508.3 MiB` / `0 kB`        | `0` `lmkd` kills, verbatim factual & math completions   |

Across mobile and low-RAM configurations, observed working memory remains `~2.27–2.39 GiB` peak `VmRSS` and `~484–531 MiB` `RssAnon` with `0` swap and `0` `lmkd` kills.

## Embedded Rust Usage & Module Map

Embed `StrataEngine` directly via [`flm_engine::strata_exec`](../../crates/flm-engine/src/strata_exec/mod.rs) (or wrap it as an `InferenceBackend` with `flm_serve::StrataBackend`):

```rust
use flm_common::memory_budget::{StrataDuChoice, StrataResidencyMode};
use flm_engine::strata_exec::{
    StrataEngine, StrataGenerateRequest, StrataLoadOptions, StrataSamplingParams,
};
use flm_model::strata::{StrataChatMessage, StrataReasoningEffort};

let engine = StrataEngine::load(
    "models/edge0-145b",
    StrataLoadOptions {
        residency_mode: StrataResidencyMode::Auto,
        du_choice: StrataDuChoice::Auto,
        ..StrataLoadOptions::default()
    },
)?;
let mut session = engine.new_session()?;
let msgs = vec![StrataChatMessage::user("Explain 4-stream Hyper-Connections.")];
let req = StrataGenerateRequest {
    max_new_tokens: 128,
    sampling: StrataSamplingParams::greedy(),
    starts_in_thinking: false,
    collect_stage_profile: false,
};
let out = session.generate_chat(&msgs, false, StrataReasoningEffort::Medium, req, |_, _| true)?;
```

| Crate Module                                                                                               | Responsibility                                                                                                                                      |
| ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`crates/flm-common/src/memory_budget/strata_fit/mod.rs`](../../crates/flm-common/src/memory_budget/strata_fit/mod.rs) | Closed-form `StrataFitPlan::solve` (`ResidentFast` vs `LowRamStream`, `Q8_0`/`Q4_0` D/U, PLE LRU budget, context step-down)                         |
| [`crates/flm-quant/src/strata/mod.rs`](../../crates/flm-quant/src/strata/mod.rs)                           | `Q3_K`, `IQ4_NL`, `NVFP4`, `F8_E4M3`, `Q8_0`, `Q4_0`, and `BF16` codecs + tiled SIMD dot/GEMV/GEMM kernels                                          |
| [`crates/flm-ops/src/kernels/strata/mod.rs`](../../crates/flm-ops/src/kernels/strata/mod.rs)               | Portable Vulkan / WebGPU shaders (`strata_bf16_gemv.tmpl.wgsl`, `strata_nvfp4_gemv.tmpl.wgsl`) complementing `qmv_kquant`                           |
| [`crates/flm-model/src/strata/mod.rs`](../../crates/flm-model/src/strata/mod.rs)                           | Zero-mmap GGUF v3 header parser, `TrunkLayout`, `GDN`/`QSA`/`HC`/`PLE`/Latent-MoE ops, `DoubleBufferLayerStream`, `ByteSource`, & `StrataTokenizer` |
| [`crates/flm-engine/src/strata_exec/mod.rs`](../../crates/flm-engine/src/strata_exec/mod.rs)               | High-level `StrataEngine`, `StrataSession`, and `StrataByteSources` re-exports                                                                      |
| [`crates/flm-get/src/strata_pack/mod.rs`](../../crates/flm-get/src/strata_pack/mod.rs)                     | Structural `CheckpointPackKind::StrataPack` detection, `StrataDownloadProfile::Auto`, local pack inspection, & LFS SHA-256 deduplication            |
| [`crates/flm-serve/src/strata_backend.rs`](../../crates/flm-serve/src/strata_backend.rs)                   | Thread-safe `StrataBackend` implementing `flm_serve::InferenceBackend` and `flm_agent::InferenceBackend`                                            |
| [`crates/flm-cli/src/cmd/strata_cmd/mod.rs`](../../crates/flm-cli/src/cmd/strata_cmd/mod.rs)                       | CLI dispatch for `flm inspect --plan`, `flm run`, `flm bench`, `flm chat`, `flm agent`, and `flm serve`                                             |
| [`crates/flm-ffi/src/mount/lifecycle.rs`](../../crates/flm-ffi/src/mount/lifecycle.rs)                     | Native Flutter FFI auto-discovery (`selectors.rs`), `StrataBackend` mounting, rebinding, and Android `trim_memory` reclamation                      |
| [`crates/flm-web/src/backend/strata_web.rs`](../../crates/flm-web/src/backend/strata_web.rs)               | Browser `wasm32` + WebGPU + 64-bit `OpfsByteSource` runtime (`StrataWebRuntime`)                                                                    |
