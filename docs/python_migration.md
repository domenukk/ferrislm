# Migrating from Python / MLX to ferrisLM

This guide assists users and developers transitioning from the original Python / MLX implementation of ferrisLM to **ferrisLM**, the native Rust + Vulkan compute engine.

---

## 1. Executive Summary & Rationale

The original ferrisLM implementation proved that combining **SSD expert streaming**, **speculative prerouter prefetching**, and **unmerged Recover-LoRA** allows large Mixture-of-Experts models to run inside modest unified-memory footprints. However, the Python/MLX stack suffered from fundamental limitations:

| Limitation in Python / MLX                                                                                                            | Resolution in ferrisLM (Rust + gpu-compute)                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| **Apple Silicon Lock-in**: MLX only runs on macOS Apple Silicon.                                                                      | **Cross-Platform Vulkan 1.2+**: Runs on macOS (MoltenVK), Linux (NVIDIA/AMD/Intel), Windows, and Android.                               |
| **Python GIL & GC Jitter**: Garbage collection cycles and GIL contention cause unpredictable decode latency spikes (15–50 ms jitter). | **Zero Heap Allocations in Decode**: Scratch buffers and KV/recurrent state are preallocated; zero GC pauses and deterministic latency. |
| **Coarse Memory Management**: Python cannot control GPU memory placement, virtual address allocation, or page coherency.              | **Explicit Vulkan Memory**: Fine-grained suballocation via dedicated device heaps, fixed-size GPU slot pools, and staging ring buffers. |
| **Heavy Runtime Overhead**: Requires Python 3.10+, pip dependencies, virtualenv setup, and CPython interpreter overhead.              | **Single Static Binary**: Self-contained native binary (`target/release/flm`) with no runtime dependencies.                             |

---

## 2. Legacy Python Codebase Removal & Artifact Provenance

> [!IMPORTANT]
> **The legacy Python / MLX codebase is retired and is not present in this repository.**
> The empty directory skeleton of the retired `edge0` Python package (formerly under `src/`) has been deleted (`git ls-files src/` is empty; [Measured] `ls -d src` → `No such file or directory`). All runtime execution, quantization, adapter conversion, and head training are governed by the native Rust workspace and Track L74 ([`docs/design/training_and_quant.md`](./design/training_and_quant.md)).

### Provenance of Shipped Artifacts

1. **Shipped Int4 Base Checkpoints (`model.safetensors` / sharded `model-*-of-*.safetensors`)**:
   Produced out-of-tree by the historical Python / MLX conversion pipeline using group-64 affine 4-bit quantization (`GROUP_SIZE = 64`, `WORDS_PER_GROUP = 8` per [`crates/flm-quant/src/format.rs`](../crates/flm-quant/src/format.rs)). That historical converter is not in this repository; in-tree streaming quantization (`flm quantize`, Track L74.B.1) and 4096-byte-aligned safetensors emission ([`crates/flm-safetensors/src/writer.rs`](../crates/flm-safetensors/src/writer.rs), Track L74.A.1) replace it per [`docs/design/training_and_quant.md`](./design/training_and_quant.md) §3.
2. **Unmerged Recover-LoRA Adapters (`lora_{tier}.safetensors`)**:
   Rank 16, $\alpha = 32$ ($\text{scale} = 2.0$) low-rank recovery adapters distilled out-of-tree from the full-precision teacher against the frozen 4-bit base per [`docs/architecture.md`](./architecture.md) §4.1. In-tree QLoRA / Recover-LoRA training (`flm finetune`, Track L74.D.4) and PEFT-compatible adapter conversion (`flm adapter convert` in [`crates/flm-train/src/adapter.rs`](../crates/flm-train/src/adapter.rs), Track L74.D.3) replace the retired legacy converter script (`convert_adapters_legacy.py`, removed from `scripts/`) per [`docs/design/training_and_quant.md`](./design/training_and_quant.md) §4.
3. **Speculative Prerouter Heads (`prerouter_{tier}.safetensors`)**:
   Sixteen two-layer lookahead MLP heads (`fc1 -> gelu -> fc2`, $1792 \to 128$) originally trained out-of-tree on routing traces per [`docs/prerouter.md`](./prerouter.md). In-tree routing-trace capture and head training (`flm train-head`, Track L74.E.1) replace the external trainer per [`docs/design/training_and_quant.md`](./design/training_and_quant.md) §5.1.

- Existing checkpoints and adapter files (`lora_*.safetensors`, `prerouter_*.safetensors`) remain **100% byte-compatible** with the Rust loader in [`crates/flm-safetensors`](../crates/flm-safetensors) and [`crates/flm-model`](../crates/flm-model).

---

## 3. Command-Line Interface (CLI) Migration

The Rust CLI ([`crates/flm-cli`](../crates/flm-cli)) replaces the retired Python entrypoints:

### 3.1 Command Mapping Reference

| Task                     | Retired Python Invocation               | ferrisLM Command (`crates/flm-cli`)     | Implementation / Provenance Reference                                                                                                                                    |
| ------------------------ | --------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Single Generation**    | `python -m flm demo <model_dir>`        | `flm run <model_dir> --prompt "..."`    | [`crates/flm-cli/src/cmd/run/mod.rs`](../crates/flm-cli/src/cmd/run/mod.rs)                                                                                              |
| **Interactive Chat**     | `python -m flm chat <model_dir>`        | `flm chat <model_dir>`                  | [`crates/flm-cli/src/cmd/chat/mod.rs`](../crates/flm-cli/src/cmd/chat/mod.rs)                                                                                            |
| **HTTP Server**          | `python -m flm serve <model_dir>`       | `flm serve <model_dir> --port 8080`     | [`crates/flm-serve/src/lib.rs`](../crates/flm-serve/src/lib.rs)                                                                                                          |
| **Benchmark**            | `python -m flm.bench <model_dir>`       | `flm bench <model_dir>`                 | [`crates/flm-cli/src/cmd/bench/`](../crates/flm-cli/src/cmd/bench/mod.rs)                                                                                                |
| **Parity Verification**  | `python -m flm.verify <model_dir>`      | `flm verify <model_dir> --trace <file>` | [`crates/flm-cli/src/cmd/verify.rs`](../crates/flm-cli/src/cmd/verify.rs)                                                                                                |
| **Architecture Inspect** | _N/A (required custom Python script)_   | `flm inspect <model_dir>`               | [`crates/flm-cli/src/cmd/inspect.rs`](../crates/flm-cli/src/cmd/inspect.rs)                                                                                              |
| **Checkpoint Repack**    | _N/A (out-of-tree packer)_              | `flm repack <model_dir>`                | [`crates/flm-cli/src/cmd/repack.rs`](../crates/flm-cli/src/cmd/repack.rs) & [`writer.rs`](../crates/flm-safetensors/src/writer.rs)                                       |
| **Quantization**         | `python -m flm.quantize` (retired)      | `flm quantize` (Track L74.B.1)          | [`docs/design/training_and_quant.md`](./design/training_and_quant.md) §3.4 & [`crates/flm-quant`](../crates/flm-quant)                                                   |
| **Adapter Conversion**   | `python -m flm.adapters.lora` (retired) | `flm adapter convert` (Track L74.D.3)   | [`docs/design/training_and_quant.md`](./design/training_and_quant.md) §4.7 & [`crates/flm-train/src/adapter.rs`](../crates/flm-train/src/adapter.rs)                     |
| **Prerouter Training**   | `python -m flm.prerouter` (retired)     | `flm train-head` (Track L74.E.1)        | [`docs/design/training_and_quant.md`](./design/training_and_quant.md) §5.1 & [`crates/flm-model/src/modules/prerouter.rs`](../crates/flm-model/src/modules/prerouter.rs) |

---

### 3.2 Command Detailed Equivalents

#### Running a Prompt

```bash
# Legacy Python (retired)
python -m flm chat <model_dir> --prompt "Hello, world!" --max-new 64

# ferrisLM
flm run <model_dir> --prompt "Hello, world!" --max-tokens 64 --temp 0.7
```

#### Serving the OpenAI-Compatible API

The ferrisLM server implements `/v1/chat/completions` with streaming Server-Sent Events (SSE):

```bash
# Legacy Python (retired)
python -m flm serve <model_dir>

# ferrisLM (runs high-performance native server on port 8080)
flm serve <model_dir> --host 127.0.0.1 --port 8080
```

Curl request syntax remains completely identical:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "edge0-8b",
    "messages": [{"role": "user", "content": "Explain SSD streaming in one sentence."}],
    "temperature": 0.7,
    "max_tokens": 64,
    "stream": true
  }'
```

#### Benchmarking

```bash
# Legacy Python (retired)
python -m flm.bench <model_dir>

# ferrisLM (human-readable or JSON)
flm bench <model_dir> --tokens 128
flm bench <model_dir> --tokens 128 --json
```

---

## 4. Programmatic API & SDK Migration

For developers integrating ferrisLM directly into applications, the Rust API replaces the historical Python `AutoEngine` interface with strongly typed, thread-safe primitives.

### 4.1 Python API (Historical Reference)

```python
from flm import AutoEngine
from flm.server.chat import ChatMessage, ChatRequest, ChatSession

# Initialize engine
engine = AutoEngine.from_pretrained("<model_dir>")

# Run inference
req = ChatRequest(
    model=engine.name,
    messages=[ChatMessage(role="user", content="Hello!")],
    max_tokens=64,
    temperature=0.7,
)
tokens, meta = ChatSession(engine, req).run()
print(engine._tok.decode(tokens))

# Close session
engine.close()
```

### 4.2 Rust API (ferrisLM)

```rust
use std::path::Path;
use std::sync::Arc;
use flm_engine::{Engine, TokenGenerator};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Initialize compute device and load model from directory
    let context = Arc::new(gpu_compute::vulkan::Context::new()?);
    let engine = Engine::load(context, Path::new("<model_dir>"))?;

    // 2. Prepare prompt
    let prompt = "Explain the advantages of Vulkan compute.";
    let prompt_tokens = engine.tokenizer.encode(prompt, true)?;

    // 3. Create a streaming token generator
    let mut generator = engine.generator(&prompt_tokens, 128, 0.7, false)?;

    // 4. Stream tokens as they are decoded
    print!("{prompt}");
    for token_res in &mut generator {
        let token_id = token_res?;
        let piece = engine.tokenizer.decode(&[token_id], false)?;
        print!("{piece}");
    }
    println!();

    Ok(())
}
```

---

## 5. Architectural & Crate Mapping

Developers exploring the Rust codebase will find the legacy Python concepts structured into modular crates:

| Legacy Python Concept           | ferrisLM Crate / Module                                                         | Responsibilities                                                                                          |
| ------------------------------- | ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `flm.backends.mlx`              | [`gpu-compute`](../crates/gpu-compute) & [`flm-ops`](../crates/flm-ops)         | Vulkan runtime, device memory heaps, WGSL compute shaders, and CPU reference kernels.                     |
| `flm.streaming.mmap`            | [`flm-safetensors`](../crates/flm-safetensors)                                  | Zero-copy `memmap2` slice extraction, bounds-checked parser, and 4096-byte aligned streaming writer.      |
| `flm.streaming.cache` & `layer` | [`flm-stream`](../crates/flm-stream)                                            | Cross-layer 64-slot LRU, GPU fixed slot pool, asynchronous NVMe prefetch pool.                            |
| `flm.moe.routing`               | [`flm-model::modules::moe`](../crates/flm-model/src/modules/moe/mod.rs)         | Sigmoid group top-k selection with bias-in-selection / no-bias-in-weights contract.                       |
| `flm.prerouter`                 | [`flm-model::modules::prerouter`](../crates/flm-model/src/modules/prerouter.rs) | 16 speculative lookahead prediction heads ($1792 \to 128$) with exact erf GELU (`flm train-head`).        |
| `flm.adapters.lora`             | [`flm-model::modules::lora`](../crates/flm-model/src/modules/lora/mod.rs)       | Unmerged Recover-LoRA deltas ($\text{scale} = 2.0$) applied to non-expert layers (`flm adapter convert`). |
| `flm.engine.base`               | [`flm-engine`](../crates/flm-engine)                                            | Prefill and decode execution loop, state management, and vectorized sampling.                             |
| `flm.server`                    | [`flm-serve`](../crates/flm-serve)                                              | Native HTTP server with Server-Sent Events (SSE) streaming.                                               |

---

## 6. Verification and Parity Checklist

When verifying a checkpoint or environment in-tree:

1. **Inspect Without GPU**:

   ```bash
   flm inspect <model_dir>
   ```

   Ensures `config.json` and tensor counts match expected topology without needing a GPU.

2. **Generate Synthetic Tiny Fixture for In-Tree Testing**:

   ```bash
   python3 scripts/gen_tiny_hf_fixture.py --out-dir /tmp/tiny_fixture
   ```

3. **Verify Rust Parity Against a Golden Trace**:

   ```bash
   flm verify <model_dir> --trace <trace_json>
   ```

   Asserts that layer hidden states and logits agree with the recorded reference trace within numerical floating-point tolerances ($L_2 < 10^{-3}$).
