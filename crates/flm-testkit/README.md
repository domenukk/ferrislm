# `flm-testkit`: Numerical Tolerance & Memory Budget Test Harness

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

The `flm-testkit` crate provides shared testing utilities, numerical tolerance assertions, memory budget verifiers, and compact synthetic model fixtures for `ferrisLM`.

It enforces strict numerical parity against golden traces, guards against memory regressions, and ensures that unit and integration tests run fast within conservative RAM limits (< 1 GB peak RSS) without loading multi-gigabyte checkpoints unconditionally.

## Modules

### 1. `tolerance`

Standardized numerical tolerances for floating-point comparisons across CPU reference implementations and GPU compute kernels:

- `assert_rel_l2(actual, expected, tol)`: Asserts relative L2 error $\frac{\|x - y\|_2}{\|y\|_2} \le \text{tol}$.
- `assert_max_abs(actual, expected, tol)`: Asserts maximum absolute error $\|x - y\|_\infty \le \text{tol}$.
- Defined constants: `TOL_CPU_GPU_F32` ($10^{-4}$), `TOL_DEQUANT_REAL_EXPERT_MAX_ABS` ($10^{-3}$), `TOL_STREAMING_EQUIVALENCE`, etc.

### 2. `budget`

Formulas and invariants tracking `ferrisLM`'s memory envelope:

- `MemoryBudget`: Evaluates memory consumption across resident weights, KV cache, recurrent states, activations scratchpad, and expert slot pools.
- Verifies that peak memory remains under the target ceiling (`HARD_CEILING_BYTES` $\approx$ 1.1 GB).

### 3. `golden`

- `GoldenFixture` and `GoldenVector`: Serializes and verifies intermediate layer activations against reference traces exported from Python (MLX / `PyTorch`).

### 4. `gpu`

- Manages GPU test gating and environment variables:
  - `FLM_REQUIRE_GPU=1`: Fails GPU-dependent tests if a suitable Vulkan device is absent.
  - `FLM_TEST_REAL_WEIGHTS=1`: Explicit opt-in flag required before tests may load full multi-gigabyte model checkpoints from disk.

### 5. `tiny_model`

- `TinyModelSpec`: Generates compact synthetic model configurations and deterministic weights for fast unit tests running under 100 MB RSS.

### 6. `e2e_models`

- `E2eMatrix` and `E2eModel`: Discover every local checkpoint (`config.json` plus `.safetensors`) and check that each answers a fixed question on every backend, with no leaked template, role, tool or think tags and no raw tokenizer pieces. Used by the `test_e2e_*` suites in `flm-cli`, `flm-serve` and `flm-ffi`.
  - `FLM_E2E_REQUIRE_MODELS=1`: Runs every checkpoint and fails, rather than skips, when none is found.
  - `FLM_E2E_MODELS_DIR`: Checkpoint root replacing the workspace `models/` directory.
  - `FLM_E2E_MODELS`: Comma-separated checkpoint directory names to run.

## Example

```rust
use flm_testkit::tolerance::{assert_max_abs, assert_rel_l2, TOL_CPU_GPU_F32};

let actual = [1.00001f32, 2.00002, 3.00001];
let expected = [1.0f32, 2.0, 3.0];

// Compare actual output against golden reference within standardized tolerance
assert_rel_l2(&actual, &expected, TOL_CPU_GPU_F32);
assert_max_abs(&actual, &expected, 1e-4);
```

## Layering

GPU-free testing harness. Compiles and runs independently of `gpu-compute`.

## Contributing

- Run `just fmt` and `just lint` before submitting changes.
- Follow the engineering standards in [`AGENTS.md`](../../AGENTS.md) and [`DESIGN.md`](../../DESIGN.md).

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
