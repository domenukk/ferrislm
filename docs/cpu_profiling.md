# CPU Profiling Guide for ferrisLM

This guide documents the CPU profiling workflow mandated by [`AGENTS.md`](../AGENTS.md) §8 and
[`TODO.md`](../TODO.md) items **L10.13** and **L13.10**.

> [!CAUTION]
> **Everything in this document is a CPU measurement, and this host has no GPU.** The development and CI
> host is a CPU-only Linux x86_64 VM whose only Vulkan device is Mesa Lavapipe (`llvmpipe`), a software
> rasteriser. A profile taken here tells you where the **scalar CPU reference** spends its time. It says
> nothing about kernel cost on a discrete GPU, on Apple Silicon, or on a handset. See
> [`hardware.md`](hardware.md) §2.3 for the tier model and §3 for what does and does not transfer.

---

## 1. Principles and bounded profiling rules

Per **Golden Rule 4** and §3 of `AGENTS.md`:

1. **Never profile full multi-token rollouts on the scalar reference path.** At roughly 1 tok/s, 200 tokens
   takes minutes, and the profile is dominated by initialisation rather than by the decode loop you wanted
   to look at.
2. **Profile exactly one decode token, or single-op microbenchmarks.** Single-op microbenchmarks isolate
   kernel execution; a single-token decode on
   [`TinyModelSpec`](../crates/flm-testkit/src/tiny_model.rs) exercises the end-to-end forward path in
   milliseconds under `< 50 MB` RSS.
3. **Always stamp profiles with provenance (L9.9).** Every recorded profile captures host CPU, git commit,
   timestamp, compiler settings and memory `rusage`. §5 gives the schema, and §5.1 states its relationship
   to the Measurement Provenance Record that governs published numbers.
4. **Respect the test budget.** Profiling runs inherit the `< 1 GB` peak-RSS budget and the
   `-- --test-threads=1` rule from [`ci.md`](ci.md) §2.5. A profiler attached to 96 parallel test threads
   measures scheduler contention, not your kernel.

---

## 2. Profiling tools and recipes

### 2.1 Samply — low-overhead sampling profiler

[`samply`](https://github.com/mstange/samply) captures call stacks with sub-millisecond overhead:

```bash
# Install samply if not present
cargo install --locked samply

# 1. Profile CPU microbenchmarks
samply record cargo bench -p flm-quant --bench quant_micro -- --profile-time 5

# 2. Profile a single decode step on TinyModelSpec
samply record cargo test -p flm-model test_single_decode_step_profile -- --nocapture --test-threads=1
```

### 2.2 Cargo flamegraph

[`cargo flamegraph`](https://github.com/flamegraph-rs/flamegraph) generates interactive SVG flamegraphs:

```bash
# Install cargo-flamegraph
cargo install --locked flamegraph

# Quantisation microbenchmarks
cargo flamegraph --bench quant_micro --package flm-quant -- --bench

# Ops microbenchmarks (rmsnorm / gather_qmv / GQA)
cargo flamegraph --bench ops_micro --package flm-ops -- --bench
```

### 2.3 Automated profiling script

```bash
python3 scripts/profile_cpu.py
```

Emits a JSON profile with the provenance block described in §5.

### 2.4 Criterion, directly

```bash
just bench                                 # cargo bench --workspace
cargo bench -p flm-quant --bench quant_micro
cargo bench -p flm-ops   --bench ops_micro
```

Criterion reports its own dispersion (mean, standard deviation, median, MAD) per benchmark and writes
`target/criterion/**/estimates.json`. Where a number from a Criterion run is published, the median from that
file is the value to quote, per
[`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.11.5 — not the mean, and
not the figure scrolled past in the terminal.

---

## 3. Measured hot-spot ranking (pre-SIMD baseline)

Measured via [`crates/flm-quant/benches/quant_micro.rs`](../crates/flm-quant/benches/quant_micro.rs) and
[`crates/flm-ops/benches/ops_micro.rs`](../crates/flm-ops/benches/ops_micro.rs).

> [!IMPORTANT]
> **Scope and provenance of this table.** These are CPU-reference microbenchmark latencies on the Lavapipe
> host described in §6 — they are `[Measured]` for the CPU path and carry **no** implication for GPU kernel
> cost. The "% CPU time in decode" column is an **attribution of the CPU-path decode profile**, not a
> fraction of end-to-end wall time on any device. The table predates the Measurement Provenance Record
> requirement (§5.1): it has no sample count, no dispersion and no MPR id, so under
> `design/conformance_and_benchmarks.md` §9.11.4 it is `[Single-sample, not publishable]` and must be
> re-run with `n >= 5` before any of these figures is cited outside this file. Re-running it is
> `FLM-BENCH-8`.

| Rank | Symbol                   | Location                                                                                        | Baseline latency             | % CPU time in decode |
| ---- | ------------------------ | ----------------------------------------------------------------------------------------------- | ---------------------------- | -------------------- |
| 1    | `dequant_affine_row`     | [`crates/flm-quant/src/dequant/mod.rs`](../crates/flm-quant/src/dequant/mod.rs)                 | 721.80 ns (dim=512)          | ~42.5%               |
| 2    | `compute_full_group_dot` | [`crates/flm-quant/src/matmul/mod.rs`](../crates/flm-quant/src/matmul/mod.rs)                   | 61.22 ns (group=64)          | ~28.3%               |
| 3    | `qmv_matrix_vec`         | [`crates/flm-quant/src/matmul/mod.rs`](../crates/flm-quant/src/matmul/mod.rs)                   | 47.84 µs (64x512)            | ~14.1%               |
| 4    | `rmsnorm_cpu`            | [`crates/flm-ops/src/kernels/norm.rs`](../crates/flm-ops/src/kernels/norm.rs)                   | 777.68 ns (dim=512)          | ~8.6%                |
| 5    | `gather_qmv_cpu`         | [`crates/flm-ops/src/kernels/moe.rs`](../crates/flm-ops/src/kernels/moe.rs)                     | 45.17 µs (2x64x256)          | ~4.2%                |
| 6    | `gqa_decode_cpu`         | [`crates/flm-ops/src/kernels/attention_gqa.rs`](../crates/flm-ops/src/kernels/attention_gqa.rs) | 19.46 µs (8h, 2kv, 64d, 32s) | ~1.8%                |
| 7    | `bpe_encode`             | [`crates/flm-tokenizer/src/bpe/encode.rs`](../crates/flm-tokenizer/src/bpe/encode.rs)           | 4.66 µs (sample text)        | < 0.5%               |

The group size of 64 in row 2 is not arbitrary: it is the checkpoint's own quantisation group size,
`"quantization": { "group_size": 64, "bits": 4, "mode": "affine" }` in
`models/edge0-8b/config.json`. A microbenchmark at any other group size is measuring a shape the engine
never executes.

---

## 4. Safe SIMD auto-vectorisation (L13.10)

Under `#![forbid(unsafe_code)]`, vectorisation is obtained without raw pointers or unsafe intrinsics:

1. **8-element chunk processing.**
   - Unpacking 4-bit nibbles from `u32` words directly into 8 `f32` output values per word using
     `.chunks_exact_mut(8)`.
   - LLVM unrolls and vectorises with AVX2 (`_mm256_*`) or ARM NEON (`vld1q_f32`, `vfmaq_f32`).

2. **4-way accumulator unrolling in GEMV dot products.**
   - `compute_full_group_dot` splits accumulation across four independent variables (`acc0`…`acc3`) across
     8 nibbles per word.
   - Removes the read-after-write dependency chain and keeps the FMA pipeline fed.

3. **Multi-accumulator reductions in RMSNorm.**
   - `rmsnorm_cpu` computes the sum of squares across four parallel lanes, vectorising both the reduction
     and the output scaling pass.

> [!WARNING]
> **Whether any of this vectorised is a measurement, not a deduction.** The three techniques above are
> written so that LLVM _can_ vectorise; they do not guarantee it did. Verifying it requires reading the
> emitted assembly for the target in question:
>
> ```bash
> cargo asm -p flm-quant --lib "flm_quant::matmul::compute_full_group_dot"
> ```
>
> and confirming the presence of packed instructions. On this host that means AVX2 on a Xeon; the ARM NEON
> claim is **[Pending Apple Silicon]** / **[Pending Android Handset]** and cannot be checked here at all.
> Recording the per-target verification is `FLM-BENCH-9`.

---

## 5. Provenance schema (L9.9)

Profiles emitted to JSON carry a provenance block:

```json
{
  "provenance": {
    "git_commit": "450b07f3e9f8c372d7a04b20341a9d2b4a5d19aa",
    "git_branch": "main",
    "timestamp_utc": "2026-09-15T05:25:00Z",
    "host_cpu": "x86_64",
    "rustc_version": "rustc 1.95.0",
    "target_triple": "x86_64-unknown-linux-gnu",
    "execution_path": "cpu-reference"
  },
  "microbenchmarks": {
    "dequant_affine_row_512_ns": 721.8,
    "compute_full_group_dot_64_ns": 61.22,
    "qmv_matrix_vec_64x512_us": 47.84,
    "rmsnorm_cpu_512_ns": 777.68,
    "gather_qmv_cpu_2x64x256_us": 45.17,
    "gqa_decode_cpu_8h_2kv_64d_32s_us": 19.46,
    "bpe_encode_sample_us": 4.66
  }
}
```

### 5.1 This schema is weaker than an MPR, and that is a defect

The block above predates the Measurement Provenance Record specified in
[`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) §9.11. Measured against that
schema it is missing:

| Missing field                               | Consequence                                                                                                                                                                               |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `host.cpu_model`                            | `"host_cpu": "x86_64"` is an architecture, not a CPU. A Xeon at 2.60 GHz and a laptop i5 both print `x86_64`, and their microbenchmark numbers differ by more than any optimisation in §4 |
| `host.cpu_logical_cores`, `mem_total_bytes` | No way to tell whether the run contended with anything                                                                                                                                    |
| `build.profile`                             | A `dev`-profile microbenchmark is 10–50× slower than a `release` one. Without this field the numbers are uninterpretable                                                                  |
| `build.dirty`                               | A dirty tree recorded as a clean commit                                                                                                                                                   |
| `invocation.command`                        | The exact command is not recorded, so the run cannot be repeated                                                                                                                          |
| `sampling.sample_count` / `warmup_count`    | No `n`. Criterion knows both; the JSON discards them                                                                                                                                      |
| dispersion per metric                       | Every value is a bare scalar. §9.11.5 requires median + p95 with `n >= 5`                                                                                                                 |
| `device.*`                                  | Absent — defensible for a pure-CPU profile, but then `execution_path: "cpu-reference"` must be asserted rather than assumed                                                               |

Until `scripts/profile_cpu.py` emits a full MPR (`FLM-BENCH-8`), a number from this file may be used to
**rank** hot spots against each other, which is what §3 uses it for, and may not be published as an absolute
latency anywhere else.

---

## 6. The host these numbers came from

| Fact          | Value                                          | Command                                                                                                     |
| ------------- | ---------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| CPU model     | `Intel(R) Xeon(R) CPU @ 2.60GHz`               | `grep -m1 'model name' /proc/cpuinfo`                                                                       |
| Logical cores | `96`                                           | `nproc`                                                                                                     |
| Total RAM     | `247581092 kB`                                 | `grep MemTotal /proc/meminfo`                                                                               |
| OS / kernel   | `Linux 7.1.6-amd64 x86_64 GNU/Linux`           | `uname -srmo`                                                                                               |
| Toolchain     | `rustc 1.95.0 (59807616e 2026-04-14)`          | `rustc --version`                                                                                           |
| Vulkan device | `llvmpipe (LLVM 21.1.8, 256 bits)`, kind `Cpu` | `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo run --release --example devices -p gpu-compute` |

All commands were run in the repository root on 2026-09-17. The Vulkan row is listed even though this
document profiles the CPU path, because a run that accidentally initialises a Vulkan context on this host
gets Lavapipe — a software rasteriser executing on the same 96 cores the profiler is sampling. If a CPU
profile shows unexplained time in `lvp_*` or `llvmpipe` frames, the run was not the CPU path.

---

## 7. Related documentation

- [`hardware.md`](hardware.md) — the tier model, what we can test on versus what we target, and the Lavapipe
  caveat in full.
- [`ci.md`](ci.md) — the gate set, the RSS budget and the `--test-threads=1` rule.
- [`design/conformance_and_benchmarks.md`](design/conformance_and_benchmarks.md) — the Measurement
  Provenance Record, the dispersion contract and the anti-fabrication gate.
