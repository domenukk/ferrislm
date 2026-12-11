# Adding a Model

This guide explains both how to **run a new checkpoint** on an already-supported architecture (no code changes needed) and how to **add a new model architecture** in Rust.

## 1. Running Checkpoints on Supported Architectures

`ferrisLM` detects model families automatically from `config.json` (`model_type`) or GGUF metadata across `SafeTensors`, `GGUF` v2/v3, and `Strata` checkpoints.

Built-in architecture adapters live under [`crates/flm-model/src/arch/`](../crates/flm-model/src/arch/), including:

- `bailing/` (Ling / `edge0-8b` hybrid KDA + MLA MoE)
- `qwen/` (`Qwen2`, `Qwen3`, `Qwen3.5`, `Qwen3.6` / `edge0-35b` dense & MoE)
- `gemma/` (`Gemma 2`, `Gemma 3`, `Gemma 4`)
- `llama/` (`Llama`, `Mistral`, and compatible GQA families)
- `deepseek/` (`DeepSeek V2/V3` MLA MoE)
- `mixtral/`, `minicpm5/`, `gpt_oss/`, `gigachat4/`, `inkling/`, `lfm3/`, `ergo/`, `bitnet.rs`, `encoder.rs`

To pull and run any supported checkpoint:

```bash
# Search Hugging Face Hub
flm search "<query>" --limit 5

# Download a checkpoint (SafeTensors, GGUF, or Strata)
flm download hf://<owner>/<repo>

# Inspect resolved ModelSpec, memory plan, and tensor inventory
flm inspect <model-dir-or-gguf> --plan

# Run inference
flm run <model-dir-or-gguf> --prompt "Hello" --max-tokens 64
```

Short CLI/Hub aliases (like `edge0-8b` and `edge0-35b`) are registered in [`crates/flm-get/src/alias.rs`](../crates/flm-get/src/alias.rs).

## 2. Adding a New Architecture in Rust

If a checkpoint introduces a new `model_type`, tensor layout, or attention/routing rule, add an adapter in [`crates/flm-model/src/arch/`](../crates/flm-model/src/arch/).

### Step 1: Create the adapter module

Add a new module under `crates/flm-model/src/arch/<family>/` (or a single file for small dense families) and export it from [`crates/flm-model/src/arch/mod.rs`](../crates/flm-model/src/arch/mod.rs).

Implement the `Architecture` trait to:

1. Match the checkpoint's `model_type` strings.
2. Parse `config.json` / GGUF metadata into `ModelSpec` (hidden size, layer count, vocabulary size, RoPE config, normalization, `AttentionSpec`, and optional `MoESpec`).
3. Map checkpoint tensor names to the shared weight graph (using helpers in [`crates/flm-model/src/arch/helpers.rs`](../crates/flm-model/src/arch/helpers.rs) and [`crates/flm-model/src/arch/namer.rs`](../crates/flm-model/src/arch/namer.rs)).

Use existing adapters such as [`crates/flm-model/src/arch/qwen/adapter.rs`](../crates/flm-model/src/arch/qwen/adapter.rs) or [`crates/flm-model/src/arch/bailing/mod.rs`](../crates/flm-model/src/arch/bailing/mod.rs) as templates.

### Step 2: Register in `ArchRegistry`

Register the new adapter in `ArchRegistry::builtin()` in [`crates/flm-model/src/arch/registry/mod.rs`](../crates/flm-model/src/arch/registry/mod.rs) and add its family metadata in [`crates/flm-model/src/arch/families_catalog.rs`](../crates/flm-model/src/arch/families_catalog.rs).

### Step 3: Wire chat template & tool parser (if needed)

If the model family uses a custom chat template, thinking-channel markers, or tool-call syntax:

- Add template resolution and stop/thinking tokens in [`crates/flm-tokenizer/src/chat_template.rs`](../crates/flm-tokenizer/src/chat_template.rs).
- Add any new reasoning-block delimiter pair to `flm_engine::reasoning_governor` and any new tool-call dialect to `flm-agent` / `flm-chat`.

### Step 4: Verify

1. Add unit tests for config parsing and tensor-name mapping under `crates/flm-model/`.
2. Verify CPU-vs-GPU numerical parity and `flm inspect <model> --plan`.
3. Run `flm verify` against a reference golden trace when introducing new kernel or attention math.
4. Run `just lint` and check [`docs/design/multi_arch.md`](./design/multi_arch.md) for the full adapter admission rules.
