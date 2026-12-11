# Numerics and Quantization

## 5. Layer 1 — `flm-common`, `flm-safetensors`, `flm-quant`

### 5.1 `flm-common`

`DType` (`F32 | F16 | BF16 | U32 | I32 | U8`), `Shape` (small-vec, ≤4 dims), `TensorDesc`
(name, dtype, shape, byte range), strongly-typed model config mirroring `config.json`, and a single `Error`
enum. Zero dependencies beyond `thiserror` + `serde`.

### 5.2 `flm-safetensors`

Hardened safetensors archive parser supporting dual access modes: zero-copy `mmap` for header/metadata and
small resident weights, alongside **Direct I/O** for high-throughput SSD expert streaming.

```rust
pub struct SafeTensors { /* mmap/DirectFile + index */ }
impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self>;
    pub fn metadata(&self) -> &BTreeMap<String, String>;
    pub fn desc(&self, name: &str) -> Option<&TensorDesc>;
    pub fn bytes(&self, name: &str) -> Result<&[u8]>;            // zero-copy (mmap/slice)
    pub fn row_bytes(&self, name: &str, i: usize) -> Result<&[u8]>; // expert slice
    pub fn read_row_into(&self, name: &str, i: usize, dst: &mut [u8]) -> Result<usize>; // Direct I/O DMA
    pub fn advise(&self, range: Range<usize>, a: Advice);        // WILLNEED / RANDOM / SEQUENTIAL
    pub fn warm(&self, range: Range<usize>);                     // forced sequential touch
}
```

#### Why `mmap` on SSD is suboptimal — measured

Apple Silicon internal NVMe, `models/edge0-8b/model.safetensors` (4.63 GB), 64-expert batch / 81.0 MB:

| I/O strategy                       | Cold bandwidth   | Latency / expert | 64-expert total | Major faults | RSS growth |
| ---------------------------------- | ---------------- | ---------------- | --------------- | ------------ | ---------- |
| `mmap + MADV_RANDOM` (1 thread)    | 70.9 MB/s        | 17.85 ms         | 1,142 ms        | 5,193        | +81 MB     |
| `mmap + MADV_RANDOM` (4 threads)   | 201.4 MB/s       | 6.28 ms          | 402 ms          | 5,192        | +3 MB      |
| `mmap + MADV_NORMAL` (4 threads)   | 199.2 MB/s       | 6.36 ms          | 406 ms          | 5,185        | +2 MB      |
| `pread` (buffered UBC, 4 threads)  | 978.6 MB/s       | 1.29 ms          | 82 ms           | 0            | 0 MB       |
| **`pread + F_NOCACHE`, 4 threads** | **2,016.1 MB/s** | **0.63 ms**      | **40.2 ms**     | **0**        | **0 MB**   |
| **`pread + F_NOCACHE`, 8 threads** | **3,306.1 MB/s** | **0.38 ms**      | **38.0 ms**     | **0**        | **0 MB**   |

Four failure modes of `mmap` for weight streaming, all visible above:

1. **Major page-fault storms.** A 1.266 MiB bundle is ~324 4 KB pages; 64 cold experts cost 5,193 hardware
   faults, with the context switches and VM-map lock contention (`mmap_lock` / XNU `vm_map`) that implies —
   70–200 MB/s, a 1.14 s stall per token.
2. **Page-cache bloat**, which violates the §2.7 budget: `mmap` routes everything through the unified buffer
   cache, which swells toward the full 4.63 GB and then triggers compression and pageout thrashing.
3. **Double buffering**: NVMe DMA into the page cache, then a CPU `memcpy` into the GPU slot.
4. **Crash safety**: an I/O error or device unplug delivers an uncatchable `SIGBUS`.

Direct I/O (`F_NOCACHE` on macOS, `O_DIRECT` on Linux/Android) bypasses the page cache entirely: the NVMe
controller DMAs flash blocks straight into the persistently mapped `UnifiedDeviceLocal` slot — zero major
faults, zero RSS growth, and the bandwidth in the last two rows, comfortably inside the 50 ms decode budget.
`SafeTensors` keeps `mmap` only for header parsing and small resident weights (layer-0 MLP, norms,
embeddings).

> [!CAUTION]
> **The `O_DIRECT` / 16 KiB Alignment & 9-Slice SoA Fragmentation Trap (`Track L103.A`):**
> Standard HuggingFace `.safetensors` files store experts in Structure-of-Arrays (`9` separate `[E, ...]` tensors per layer) with 8-byte header alignment. Fetching 1 expert requires **9 non-contiguous random reads**, and `24,576 B` scale/bias rows are not multiples of Android's `16,384 B` (16 KiB) page size (`O_DIRECT` `EINVAL`). However, on phones and browsers we **cannot** afford `3×` disk space (`download` + `unpack` + `repack` = `13.8 GB` for 8B).
> `flm-safetensors` and `flm-get` solve this with **zero duplicate disk copies (`1.00×`–`1.003×` space)** via three modes ([`docs/moe.md`](../moe.md) §5):
>
> 1. **Download-Time Layer-Window Stream Transpose (`StreamingBundleIngestor`, `1.00×` disk)**: Fetches the `256 KiB` JSON header via HTTP `Range`, pre-allocates the 16 KiB-aligned `EXPERT_BUNDLE_PACKED` (`[E, BUNDLE_BYTES]`) file once, and scatters incoming network chunks directly into their final per-expert offsets (`1` contiguous `1,327,104 B` = `81 × 16 KiB` block per expert).
> 2. **Crash-Safe In-Place Cycle Permutation (`flm repack --in-place`, `1.003×` disk)**: Permutes existing on-disk files one `162 MiB` layer at a time in-place using a `16 MiB` `.repack.wal` recovery journal (`0` full-file copy).
> 3. **Vectorized 3-Slice `preadv` + Resident Scale/Bias Table (`1.00×` read-only fallback)**: Pins the `144 KiB/expert` scales/biases in RAM so the remaining 3 `393,216 B` (`24 × 16 KiB`) weight slices are 100% 16 KiB-aligned and read via a single 3-iovec `preadv` / `io_uring` call.

Notes carried over from the Python implementation:

- An expert is a **contiguous byte slice** of a stacked `[128, …]` tensor — `row_bytes` is pointer math; `read_row_into` is a direct `pread`.
- macOS `madvise(MADV_WILLNEED)` only warms roughly half a file; a forced sequential read is the reliable warmup.
- Header parse must be **hardened**: bounds-check every `data_offsets` against file length, reject overlaps,
  reject a header length exceeding the file, cap header size. This file is untrusted input.

### 5.3 `flm-quant`

The MLX 4-bit affine format, specified precisely:

- Weight `[out, in]` → packed `u32[out, in/8]`, **8 nibbles per word, value _j_ at bits `[4j, 4j+4)`**, LSB-first.
- `scales`, `biases`: `[out, in/64]`, **bf16**.
- Dequant: `w[o][i] = scales[o][i/64] * q[o][i] + biases[o][i/64]`.
- Matmul convention `transpose = true`: `y = x @ Wᵀ`, i.e. `y[o] = Σ_i x[i] · w[o][i]`.

Deliverables: CPU dequant, CPU `qmm`, CPU `gather_qmm`, bf16↔f32, f16↔f32 — all `no_std`-friendly and
**exhaustively unit-tested against tensors dequantised by MLX** so we can prove the format reading is right
_before_ any GPU work happens.

---

## 6. Layer 2 — `flm-ops`: tensors and kernels

### 6.1 Tensors

```rust
pub struct GpuTensor {         // typed view into an arena
    buf: BufferSlice, dtype: DType, shape: Shape, offset: u64,
}
```

Allocation goes through pools: a **persistent pool** (weights, state), a **scratch pool**
(per-forward activations, reset each layer via a bump allocator), and the **expert slot pool** (§7).

### 6.2 Precision policy (v1)

> [!IMPORTANT]
> **v1 uses f32 for all activations and all accumulation.** Hidden state is 1536 floats = 6 KB — the memory
> cost is irrelevant, and it removes any dependency on shader-f16 (VK-17) for correctness. bf16 weights
> (scales/biases/norms/router) are converted to f32 **at load time**. f16 adapters (LoRA, prerouter) likewise.
>
> Consequence: we will _not_ be bit-identical to MLX (which uses bf16 internally). Expected agreement is
> **better** than MLX-vs-fp32, so tolerances are set against an fp32 reference, not against MLX bf16. See §9.3.

f16 storage/compute is a **phase-3 optimisation** behind a feature flag, validated by the same parity harness.

### 6.3 Kernel inventory

Every entry = one WGSL shader + one CPU reference + one parity test.

#### Elementwise / shape

| Kernel                            | Notes                                                                                                                            |
| --------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `cast`                            | f32↔f16↔bf16↔u32-bits                                                                                                         |
| `add`, `mul`, `add_scaled`        | residual, LoRA accumulate                                                                                                        |
| `silu`, `sigmoid`, `gelu_erf`     | `gelu_erf` needs an accurate `erf` — WGSL has none, port Abramowitz–Stegun 7.1.26 or a rational minimax and unit-test it to 1e-7 |
| `swiglu`                          | fused `silu(gate) * up`                                                                                                          |
| `gather_rows`, `scatter_add_rows` |                                                                                                                                  |

#### Normalisation / reduction

| Kernel                  | Notes                                                         |
| ----------------------- | ------------------------------------------------------------- |
| `rmsnorm`               | f32 accumulate; subgroup reduction when VK-13 lands           |
| `rmsnorm_gated`         | KDA `o_norm`: `rmsnorm(o) * sigmoid(g)`                       |
| `group_rmsnorm`         | `group_norm_size = 1` here, but the model class supports >1   |
| `l2norm`                | per-head-dim, for KDA q/k                                     |
| `softmax_precise`       | max-subtract, f32                                             |
| `topk` / `argpartition` | 128→8 with group masking; small enough for a single workgroup |

#### Quantised GEMM — the performance core

| Kernel            | Notes                                                                                                         |
| ----------------- | ------------------------------------------------------------------------------------------------------------- |
| `qmv_4bit`        | `y = x @ Wᵀ`, one token. Decode is _entirely_ memory-bound matrix-vector. This is **the** kernel to optimise. |
| `qmm_4bit`        | tiled, multi-token, for prefill                                                                               |
| `gather_qmv_4bit` | expert-indexed rows; the MoE decode workhorse                                                                 |
| `gather_qmm_4bit` | sorted-gather variant for prefill                                                                             |
| `dequant_4bit`    | debug/reference path                                                                                          |
| `qmv_embed`       | dequantise a single `word_embeddings` row                                                                     |

#### Attention

| Kernel                | Notes                                                                                                                                                                                                                                          |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rope_interleaved`    | partial rotary 0.5, θ=6e6                                                                                                                                                                                                                      |
| `mla_decode_absorbed` | **The normative decode path (§6.9).** 1 query token against the _latent_ cache, with `kv_b_proj` reassociated into the q/o projections — the expanded `[16, L, 192]` keys are never materialised. Replaces `mla_decode` as the shipped kernel. |
| `mla_decode`          | Naive expand-then-attend. Retained as the **CPU-side reference and parity anchor** for `mla_decode_absorbed` (§3 dual-implementation rule), not as a decode path.                                                                              |
| `mla_prefill`         | chunked causal, online-softmax (flash-style). Also serves speculative verification at `M = K` (§6.10) — there is no separate speculation kernel.                                                                                               |
| `kda_recurrent`       | 1 token, state `[16,128,128]`                                                                                                                                                                                                                  |
| `kda_chunk`           | prefill; chunked scan. Also performs the **deferred state commit** for accepted speculative tokens (§6.10) — the recurrent state is advanced once over the accepted prefix rather than snapshotted and rolled back.                            |
| `short_conv1d`        | causal depthwise k=4 + SiLU; separate decode (state-shift) and prefill paths                                                                                                                                                                   |

**Addressing** — shared by the paged expert arena and the paged MLA KV cache (§7.7)

| Kernel               | Notes                                                                                                                                                                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `block_table_gather` | Translate a logical page index to a physical arena offset. A `//!include` fragment, not a standalone dispatch: `gather_qmv_4bit` and `mla_decode_absorbed` both include it so there is **one** translation implementation (Golden Rule 19). |

#### MoE

| Kernel                 | Notes                                                                                                                                            |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `router_sigmoid_group` | fused §2.4 routing, selection entirely on-GPU. Only the 32 B `topk_indices` returns to the host, once per MoE layer, to drive residency (§6.7.7) |
| `moe_combine`          | weighted scatter-add of expert outputs                                                                                                           |
| `sort_by_expert`       | prefill sorted-gather path                                                                                                                       |

#### Sampling

| Kernel                  | Notes                                  |
| ----------------------- | -------------------------------------- |
| `repetition_penalty`    | vectorised over history                |
| `temperature_topk_topp` |                                        |
| `categorical`           | one host sync per token, by design     |
| `argmax`                | greedy path used by the parity harness |

### 6.4 Code reuse — one implementation per idea, in WGSL and in Rust

Shaders live in `crates/flm-ops/shaders/` as `*.tmpl.wgsl`, compiled through the `Template` mechanism
(`crates/wgsl-tmpl/src/template.rs`) for `{{TILE}}`/`{{HEAD_DIM}}`-style substitution, `//!include` and
`//!if`, then cached as SPIR-V by VK-9. A `KernelRegistry` compiles everything once at startup and reports
timing.

**The templating engine is fully adopted and is not the problem.** All 22 shaders use `{{…}}` substitution
and `//!if` conditionals, across 22 distinct placeholders (`{{DTYPE}}`, `{{QUANT_GROUP_SIZE}}`,
`{{WORDS_PER_GROUP}}`, `{{HEAD_DIM}}`, `{{WORKGROUP_SIZE}}`, …), so no constant is retyped between Rust and
WGSL. What is missing is the _other_ half of reuse: **shared fragments behind `//!include`**, which only 11
of 22 shaders use — and not the ones that matter.

#### 6.4.1 The measured duplication, and what it cost

`common.wgsl` is 48 lines of activation helpers. The four kernels that move **90% of decode bandwidth**
include nothing at all:

| Shader                  | Lines | `//!include` | Measured bandwidth (§6.8, M1 Pro) |
| ----------------------- | ----: | :----------: | --------------------------------: |
| `qmv.wgsl`              |   100 |    **0**     |        154.2 GB/s — 75.3% of peak |
| `rmsnorm_qmv.wgsl`      |   132 |    **0**     |                112.4 GB/s — 54.9% |
| `gather_qmv.wgsl`       |   143 |    **0**     |                 78.3 GB/s — 38.2% |
| `swiglu_down_proj.wgsl` |   107 |    **0**     |                 30.3 GB/s — 14.8% |

All four contain the **identical eight-nibble unpack**, copy-pasted verbatim:

```wgsl
let q0 = {{DTYPE}}(packed & 0xFu);
let q1 = {{DTYPE}}((packed >> 4u) & 0xFu);
…                                          // ×8, in four files
```

**Measured, not asserted.** [`python3 scripts/check_shader_duplication.py`](../../scripts/check_shader_duplication.py) finds
**61 duplicated 6-line blocks** across 49 shader files. The offending sets:

| Shared blocks | Files                                                        | What is duplicated                              |
| ------------: | ------------------------------------------------------------ | ----------------------------------------------- |
|            24 | `norm.wgsl` ↔ `norm_gated.wgsl`                             | the entire RMS accumulate + reduce + scale body |
|            15 | `qmv.wgsl` ↔ `gather_qmv.wgsl`                              | row addressing, unpack, accumulate              |
|             4 | `qmv` ↔ `gather_qmv` ↔ `rmsnorm_qmv` ↔ `swiglu_down_proj` | **the eight-nibble unpack, in all four**        |
|             4 | `norm` ↔ `norm_gated` ↔ `rmsnorm_qmv`                      | RMS reduction                                   |
|             4 | `kda_norm_qk.wgsl` ↔ `mla.wgsl`                             | L2 normalise + scale                            |
|             2 | `kda.wgsl` ↔ `kda_gating.wgsl`                              | gate computation                                |

> [!CAUTION]
> **The 5× performance spread across the four GEMV kernels _is_ the duplication.** They are one kernel forked
> four ways and then optimised to four different degrees: the same group-scale addressing, the same row
> reduction and the same accumulation loop, maintained independently. Every rung of §6.8.4's ladder has to be
> applied four times, and rungs 1b and 2b exist **only** because two of the copies drifted. This is not a
> tidiness complaint — it is the single clearest instance in the tree of Golden Rule 4 (DRY) having a direct,
> measurable performance cost. The `norm`/`norm_gated` pair is the same defect caught before it cost anything.

#### 6.4.2 The decomposition: prologue, shared core, epilogue

The four kernels differ **only** in how the input vector is produced and how the output row is consumed. The
middle — which is all the bandwidth — is one function:

| Kernel             | Prologue (produces `x`) | Shared core           | Epilogue (consumes the row dot) |
| ------------------ | ----------------------- | --------------------- | ------------------------------- |
| `qmv`              | read `x`                | **quantised row dot** | write `y[row]`                  |
| `rmsnorm_qmv`      | RMS-normalise `x`       | **quantised row dot** | write `y[row]`                  |
| `gather_qmv`       | read `x`, resolve slot  | **quantised row dot** | write `y[expert][row]`          |
| `swiglu_down_proj` | read `silu(gate)·up`    | **quantised row dot** | write `y[row]`                  |

`shaders/` therefore gains a fragment library, and every quantised matrix kernel becomes a thin `main` over
it:

```text
crates/flm-ops/shaders/
├── include/
│   ├── quant.wgsl       unpack_nibbles(), group_scale_bias(), quant_row_dot() — ONE copy
│   ├── reduce.wgsl      row_reduce_add(): subgroupAdd, with the shared-memory tree fallback (§6.8.7)
│   ├── addressing.wgsl  row bases, group index, slot indirection / BlockTable (§7.7)
│   ├── activation.wgsl  silu, gelu, sigmoid, is_nan  (today's common.wgsl)
│   └── norm.wgsl        RMS accumulate + scale
└── *.wgsl               per-kernel prologue/epilogue and `main` only
```

Three consequences worth stating, because each is a bug class that disappears:

1. **`ROWS_PER_WG` and the subgroup fallback are written once.** §6.8.7 requires _every_ kernel to derive
   geometry from queried caps and to degrade to a tree reduction where `VK_KHR_shader_subgroup_arithmetic` is
   absent. Four copies means four chances to hardcode 32. One `row_reduce_add()` means the portability
   contract is a single reviewed function.
2. **A new quantisation scheme is one file.** §6.11's `Mxfp4` and `Fp8E4m3` change `unpack_nibbles()` and
   `group_scale_bias()` — nothing else. With four copies it is a twelve-site change with four chances to
   diverge.
3. **The slot indirection lands in one place.** §7.7 unifies expert slots and paged KV behind `BlockTable`;
   `addressing.wgsl` is where both kernels read it.

#### 6.4.3 The same rule in Rust

The CPU references mirror the shaders and must decompose the same way, or the dual-implementation rule (§3.2)
doubles the duplication instead of catching it.

| Shared unit                                         | Home                 | Used by                                        |
| --------------------------------------------------- | -------------------- | ---------------------------------------------- |
| `QuantizedMatrix` / `StackedQuantizedWeights` views | `flm-quant`          | every CPU reference, the loader, `repack`      |
| Nibble unpack + group dequant                       | `flm-quant::dequant` | `qmv`, `qmm`, `gather_*` references            |
| `quant_row_dot` scalar core                         | `flm-quant::matmul`  | all four references — mirroring §6.4.2         |
| `LayerPlan` walk                                    | `flm-common::plan`   | prefill, decode, `verify`, `CpuDevice`         |
| Kernel family registration                          | `flm-ops::registry`  | one descriptor per family, not one per variant |

> [!IMPORTANT]
> **Prefill and decode are two _shapes_ of one kernel family, not two kernel sets.** `qmv` is `qmm` at
> `M = 1`; §6.10's speculative verify is the same family at `M = K`. Where the tiling genuinely differs the
> kernels stay separate files, but they **share the fragment library**, so a fix to the unpack benefits GEMV
> and GEMM together. A change that improves one and not the other is a review flag.

#### 6.4.4 Enforcement

DRY is unenforceable by good intentions at 22 shaders and four crates of references, so it is checked:

- **`python3 scripts/check_shader_duplication.py`** — flags any normalised token sequence above a threshold length
  appearing in two `.wgsl` files. The eight-nibble unpack above is the seed case; it must fail today and pass
  after the refactor.
- **Existing gates keep their teeth**: `python3 scripts/check_no_inline_wgsl.py` (no WGSL in `.rs`),
  `cargo run -p wgsl-tmpl --example lint_shaders`, `python3 scripts/check_workgroup_size.py` and `python3 scripts/check_descriptor_count.py`.
- **Review rule**: a PR adding a fifth quantised matrix kernel that does not `//!include "quant.wgsl"` is
  rejected on sight.

### 6.5 MoltenVK constraints to design around

- **No cooperative matrix.** Hand-tiled GEMM only.
- **Tight descriptor limits** — keep bindings per kernel ≤ 8; prefer arena + push-constant offsets over many
  bindings.
- **Push constants ≈ 4 KB.** Fine for scalars, never for data.
- `maxStorageBufferRange` can be smaller than a 512 MB arena → arenas must be chunked, or bind slices.
- Subgroup size on Apple GPUs is 32; do not hardcode — query it (VK-13/VK-14).

### 6.6 CPU Reference SIMD Strategy

While the CPU path is strictly an oracle and not the production inference runner, its speed is critical for fast parity testing and CI validation (`flm verify`). A purely scalar CPU reference evaluating an 8B model will run at ~1 tok/s, severely bottlenecking the development loop.

- **Implementation:** The CPU reference kernels must use `std::simd` (portable SIMD) behind a feature flag, or explicit `std::arch` intrinsics for NEON/AVX2 with runtime feature detection.
- **Target kernels:** `dequant_row` and `qmv_4bit` are the highest priority for SIMD.
- **Fallback:** Every SIMD implementation must be backed by a purely scalar fallback to ensure it can compile on any tier-1 Rust target without `unsafe` hardware intrinsics.

---

### 6.7 The GPU execution graph (decode)

> [!IMPORTANT]
> **Partly implemented.** `Model::record_forward` records the real graph and decode runs end-to-end on the
> GPU (measured 10.44 tok/s on M1 Pro, 2026-09-14) — the earlier note that it was a stub issuing zero
> dispatches is obsolete. What remains aspirational here is the **residency behaviour**: expert weights are
> fully resident rather than streamed (L13.46), and the per-layer sync of §6.7.3/§6.7.7 is currently a
> single sync per token (L13.42). For decode _performance_ — which is a separate problem from graph
> correctness — see **§6.8**.

#### 6.7.1 Why this section exists

Everything needed to run on the GPU exists _except the graph that calls it_: the WGSL kernels are
written and parity-tested, `gpu-compute` has heaps, timeline semaphores and indirect dispatch. What was
never written down is the boring, load-bearing part — which buffer holds what, which dispatch reads it,
and where the barriers go. Without that, porting 24 layers becomes 24 improvisations.

#### 6.7.2 Activation arena

**Decode activations are small.** At `hidden_size = 1536`, `moe_intermediate_size = 512`,
`num_experts_per_tok = 8`, one token's working set is:

| Buffer                                  | Elements    | Bytes (f32)  | Lifetime       |
| --------------------------------------- | ----------- | ------------ | -------------- |
| `h` — residual stream                   | 1536        | 6 KiB        | whole token    |
| `h_norm`, `h_attn`, `m_in`, `h_mlp`     | 1536 each   | 24 KiB total | within a layer |
| router logits                           | 128         | 512 B        | within a layer |
| `topk_indices` (u32), `topk_weights`    | 8 + 8       | 64 B         | within a layer |
| expert `gate`/`up`/`swiglu` (8 experts) | 8 × 512 × 3 | 48 KiB       | within a layer |
| expert `down` outputs (8 experts)       | 8 × 1536    | 48 KiB       | within a layer |
| dense layer-0 `gate`/`up`/`swiglu`      | 4608 × 3    | 54 KiB       | layer 0 only   |
| `logits`                                | 157 184     | **614 KiB**  | end of token   |

**Total < 1 MiB.** This is the single most useful fact for the design: activations are _not_ a budget
concern — weights, expert slots and the KV cache are. Therefore:

- **One persistent scratch arena, allocated once**, sized to the worst-case layer. Never per-dispatch,
  never per-token. `Heap::alloc` at session init; bind the whole arena and address sub-regions with
  **push-constant byte offsets** (§6.5 — this is how we stay inside the ≤ 8 binding budget).
- **`h` is double-buffered** (`h_a`/`h_b`) so a layer reads one and writes the other, removing a
  read-after-write hazard on the residual stream and one barrier per layer. Swap by flipping a
  push-constant offset, not by rebinding.
- Intermediates are **reused across layers** — the arena is laid out once for the worst case (layer 0
  dense, `intermediate_size = 4608`) and every subsequent layer aliases into it.

#### 6.7.3 Per-token dispatch sequence

Because unpredicted layers (**1..7**, §2.5) and mispredictions require on-demand SSD fetches, the token CANNOT be a single monolithic submit. It is a loop over `LayerPlan`, with a fast host sync after every router.
`B` = compute barrier.

```text
embed_lookup_4bit          h_a ← W_emb[token]
for layer in 0..24:
    rmsnorm_qmv            h_norm ← rmsnorm(h_a)·W_q       (fused, 6 bindings)   B
    if MLA:  mla           h_attn ← attn(h_norm, kv_cache[l])                    B
    if KDA:  conv1d; kda   h_attn ← kda(h_norm, conv[l], ssm[l])                 B
    add                    h_b ← h_a + h_attn                                    B
    rmsnorm_qmv            m_in  ← rmsnorm(h_b)·W_mlp                            B
    if layer == 0:                       # dense — the ONLY non-MoE layer
        swiglu_down_proj   h_mlp ← down(silu(gate)*up)                           B
    else:
        moe (FUSED_ROUTER) idx, wts ← sigmoid_group_topk(m_in)   [5 bindings]

        ---> HOST SYNC (vkWaitForFences) <---
        Host reads `idx`, checks SlotPool LRU.
        If miss: Direct I/O blocks host until resident.

        gather_qmv_4bit    gate, up ← experts[idx]                               B
        swiglu_down_proj   expert_out ← down(silu(gate)*up)                      B
        moe_combine        h_mlp ← Σ wts[e]·expert_out[e] + shared               B
    add                    h_a ← h_b + h_mlp                                     B
    clip_nan_guard         h_a (Trap T1)                                         B
rmsnorm                    final ← rmsnorm(h_a)                                  B
qmv_4bit                   logits ← final·W_lm_head        (last position, T11)  B
sample / argmax            token_out
```

≈ 260 dispatches per token — the low end of the 500–1500 estimate, and a direct argument for L1.36/L1.37: at a descriptor-set allocation per dispatch this is 260 allocations per token.

#### 6.7.4 Barrier rule

One `barrier_compute()` between any two dispatches where the second reads a buffer the first wrote.
Stated as an invariant so it can be checked mechanically rather than remembered:

> **Every arena sub-region written by dispatch _N_ and read by dispatch _N+k_ has a compute barrier
> somewhere in `(N, N+k)`.** The residual double-buffer is the one deliberate exemption: `h_a` and
> `h_b` are never read-then-written within the same layer.

TODO **L13.11** validates this under `VK_LAYER_KHRONOS_validation` rather than trusting timing.

#### 6.7.5 Descriptor budget

Measured today (`python3 scripts/check_descriptor_count.py`, 46 shaders, all ≤ 8):

| Kernel                                          | Bindings |
| ----------------------------------------------- | -------- |
| `moe.wgsl` (FUSED_ROUTER / plain)               | 5 / 4    |
| `rmsnorm_qmv`, `swiglu_down_proj`, `gather_qmv` | 6        |
| `qmv`                                           | 5        |
| `mla`, `norm_gated`, `conv`                     | 4        |
| `kda`                                           | 7        |

Headroom is adequate **provided** weights come from arenas addressed by push-constant offset rather
than one descriptor per tensor. `kda` at 7 is the tightest; adding a binding there needs review.

#### 6.7.6 On-device state

`MlaKvCache` and `KdaRecurrentState` are host `Vec<f32>` today. Both must move into GPU arenas and be
updated **in place by the kernels** — a host round-trip per layer makes the one-sync-per-token invariant
unreachable. Sizes are in §2.7: MLA latent 57 MB at 4k, KDA recurrent 19 MB, KDA conv 1.3 MB.

#### 6.7.7 Router Indices MUST reach the host

The previous spec mandated "zero host round-trips for routing." This is a mathematically impossible constraint for streaming. If unpredicted layers 1..7 miss the LRU, the GPU cannot fetch them. We **must** sync the 32 bytes of `topk_indices` to the host after the router kernel in every layer, verify residency, and issue Direct I/O if a miss occurs. Because the host sync requires reading from a mapped buffer, `MemoryPolicy::Readback` with `HOST_CACHED_BIT` (VK-5) is mission-critical to avoid stalling on UMA hardware.

#### 6.7.8 Prefill differences

Prefill is the _second_ execution path (§7.4) and differs in exactly three ways — no others, or we are
back to the four-path tangle this rewrite exists to remove:

1. `qmm`/`gather_qmm` tiled variants instead of the GEMV forms.
2. `sort_by_expert` → `gather_qmm_4bit` → `unsort` when a layer's token count ≥ 64.
3. Whole-layer expert residency: load → use → drop.

> [!WARNING]
> **Loop order is load-bearing.** Prefill must iterate **layers outer, chunks inner**. The reverse
> re-streams every layer's ~162 MiB expert block once per chunk — a 4k prompt at 2048-token chunks
> would read the model twice.

#### 6.7.9 Build order

Blocked on **L1.36** (descriptor caching) and **L1.37** (command-buffer reuse); see L1.G. Then migrate
**one layer at a time** under `flm verify` (L13.7), which already reports per-layer `rel_l2` against
the CPU oracle. Do not port 24 layers and then debug final logits.

---

### 6.8 Decode kernel performance design

> [!IMPORTANT]
> **Decode is memory-bound matrix-vector. The governing metric is bytes moved per token measured against
> the device's achievable bandwidth — never FLOPs, never tok/s in isolation.** Every optimisation in this
> section states the bytes it removes or the bandwidth fraction it recovers, and is rejected without a
> before/after number (Golden Rule 8).

#### 6.8.1 The roofline, and the measured gap

Decode traffic is fully determined by the weight layout, so it can be computed exactly rather than guessed.
For a quantised matrix `[out, in]` at 4 bits with `group_size = 64`, per-token bytes are
`out·in/2` (packed nibbles) plus `out·(in/64)·2·sizeof(scale)` (scales + biases).

At the reference config (`hidden_size = 1536`, `moe_intermediate_size = 512`, `num_experts_per_tok = 8`,
23 MoE layers, `vocab_size = 157184`):

| Component                             | Bytes / token | Share |
| ------------------------------------- | ------------: | ----: |
| Routed experts (8 of 128, ×23 layers) |     258.8 MiB | 46.6% |
| `lm_head` (1536 × 157184)             |     143.9 MiB | 25.9% |
| Attention (MLA/KDA projections, ×24)  |     104.5 MiB | 18.8% |
| Shared expert (×23)                   |      32.3 MiB |  5.8% |
| Dense layer 0                         |      12.7 MiB |  2.3% |
| Router (×23)                          |       2.7 MiB |  0.5% |
| **Total**                             | **554.9 MiB** |       |

Measured on Apple M1 Pro (MoltenVK), 8B checkpoint, greedy decode:

| Quantity                 |       Measured | Source                                |
| ------------------------ | -------------: | ------------------------------------- |
| Decode throughput        |    10.44 tok/s | `flm bench`                           |
| GPU decode latency       |  89.9 ms/token | `decode_latency_ms` ÷ tokens          |
| Effective bandwidth      | **6.02 GiB/s** | 554.9 MiB ÷ 89.9 ms                   |
| Peak device bandwidth    |      ~200 GB/s | M1 Pro specification                  |
| **Fraction of roofline** |     **≈ 3.1%** |                                       |
| Peak GPU allocation      |     4904.68 MB | `Context::peak_device_memory_bytes()` |

> [!CAUTION]
> **We are ~31× away from the memory roofline.** At even 50% of peak bandwidth this model decodes at
> ~170 tok/s. This is the single most important fact about the current engine: **decode is not yet
> bandwidth-limited, so no amount of reducing bytes moved will fix it.** Streaming, quantisation and
> residency policy are memory-_capacity_ features (§7); they are not the latency fix. The latency fix is
> kernel efficiency.

#### 6.8.2 Leading hypothesis — lane starvation in `qmv_4bit` / `gather_qmv_4bit`

> [!WARNING]
> **This is a hypothesis derived from reading the shaders, not a measurement.** No real per-kernel profile
> of the decode graph exists yet — see §6.8.6. It must be confirmed by **L13.40** before the rewrite is
> credited with any win.

Both quantised GEMV kernels dispatch **one workgroup of 64 threads per output row**, and each thread walks
a strided subset of the row's 64-element quantisation groups:

```wgsl
var g = tid;                       // thread t takes groups t, t+64, t+128, …
while (g < num_groups) { … }       // num_groups = in_features / 64
```

Three structural costs follow.

**(a) Lane starvation.** `num_groups` is the _only_ source of parallelism inside a row, and at decode
shapes it is far smaller than the 64-thread workgroup:

| Projection                                        | `in_features` | `num_groups` | Active lanes of 64 |
| ------------------------------------------------- | ------------: | -----------: | -----------------: |
| `q_b_proj`                                        |           256 |            4 |          **6.25%** |
| `kv_b_proj`, expert `down_proj`                   |           512 |            8 |          **12.5%** |
| `lm_head`, `q_a_proj`, expert `gate`/`up`, router |          1536 |           24 |          **37.5%** |
| `o_proj`                                          |          2048 |           32 |                50% |

On a 32-wide subgroup the upper half of every workgroup is entirely idle at `in_features ≤ 1536`, yet
still participates in the `workgroupBarrier()`.

**(b) Non-coalesced global loads.** Thread `t` reads words `t·8 … t·8+7`, so adjacent lanes are **32 bytes
apart**. A subgroup-wide load instruction touches a 1 KiB span to use 128 bytes, and correctness of the
access pattern depends entirely on L1 recovering the waste.

**(c) Per-row reduction overhead.** Every row pays a `workgroupBarrier()`, a shared-memory round-trip and a
serial loop over subgroup partials executed by thread 0 alone. `lm_head` pays this **157,184 times per
token**.

#### 6.8.3 The replacement: one subgroup per row, lane-contiguous

Assign **one subgroup per output row** and have lanes sweep the row's `u32` words contiguously. The quant
group index is _derived_ from the word index instead of driving the loop:

```wgsl
// workgroup = SUBGROUP_SIZE × ROWS_PER_WG threads; one subgroup owns one row.
let row = wid.x * {{ROWS_PER_WG}}u + lid.x / sg_size;
if (row >= params.out_features) { return; }

let u32_per_row = params.in_features / {{NIBBLES_PER_WORD}}u;
let num_groups  = params.in_features / {{QUANT_GROUP_SIZE}}u;
let w_base      = row * u32_per_row;
let sb_base     = row * num_groups;

var acc = {{DTYPE}}(0.0);
for (var w = lane_id; w < u32_per_row; w = w + sg_size) {   // lane-contiguous
    let packed = w_q[w_base + w];
    let g      = w / {{WORDS_PER_GROUP}}u;                  // derived, not the loop var
    let scale  = scales[sb_base + g];
    let bias   = biases[sb_base + g];
    // … unpack 8 nibbles, accumulate q·x and Σx …
    acc += scale * group_q_dot + bias * group_x_sum;
}
let total = subgroupAdd(acc);                               // no barrier, no shared memory
if (lane_id == 0u) { out_y[row] = total; }
```

Why this is the right shape for _this_ model:

| Projection                      | `in_features` | `u32_per_row` | Words per lane (sg = 32) | Active lanes |
| ------------------------------- | ------------: | ------------: | -----------------------: | -----------: |
| `q_b_proj`                      |           256 |            32 |                        1 |     **100%** |
| `kv_b_proj`, expert `down_proj` |           512 |            64 |                        2 |     **100%** |
| `lm_head`, expert `gate`/`up`   |          1536 |           192 |                        6 |     **100%** |
| `o_proj`                        |          2048 |           256 |                        8 |     **100%** |
| dense layer 0                   |          4608 |           576 |                       18 |     **100%** |

- **Full occupancy at every shape in the model** — the narrowest projection lands exactly on one word per
  lane. The `in_features ≥ subgroup_size · 8` condition is a property of the config and must be asserted at
  kernel-selection time, with the existing kernel retained as the fallback for narrower matrices.
- **Perfectly coalesced**: adjacent lanes read adjacent `u32`s.
- **No `workgroupBarrier`, no shared memory** — a single `subgroupAdd` per row.
- **8× fewer workgroups** at `ROWS_PER_WG = 8` (`lm_head`: 157,184 → 19,648).
- Scales/biases are read by 8 consecutive lanes at a time (`WORDS_PER_GROUP = 8`), which is a broadcast, not
  8 distinct transactions.

`gather_qmv_4bit` takes the identical treatment, keeping its `wid.y = k` expert axis and adding the slot
indirection from §7.

#### 6.8.4 Optimisation ladder

Ordered by expected value per unit of risk. Each rung is independently verifiable and independently
revertible; none of them increases resident memory, and none of them removes expert streaming.

| #   | Change                                           | Targets                                     | Expected effect                                                         |
| --- | ------------------------------------------------ | ------------------------------------------- | ----------------------------------------------------------------------- |
| 0   | **Real per-kernel profiler** (§6.8.6)            | attribution                                 | none — prerequisite for every claim below                               |
| 1   | **Subgroup-per-row `qmv`/`gather_qmv`** (§6.8.3) | 90% of decode traffic                       | occupancy 6–37% → 100%, coalesced, barrier-free                         |
| 1b  | **Unbranch and precompute in `gather_qmv`**      | inner loop reduction                        | branch hoisted out of loop, eliminates mod/div per lane; 78 → 130+ GB/s |
| 2   | **bf16 scales/biases on device** (§6.8.5)        | 55.5 MiB/token, 414 MiB VRAM                | −10% traffic, −414 MiB resident                                         |
| 2b  | **Decouple SwiGLU down-projection activation**   | 144.7M `exp()` evaluations                  | eliminates 1,536× redundant transcendental ALU; 30 → 150+ GB/s          |
| 3   | **Fuse expert `gate`+`up`**                      | 1 dispatch, 1 `x` re-read per layer         | −23 dispatches/token                                                    |
| 4   | **Fuse `lm_head` + argmax/top-k**                | 629 KiB readback + 157k host scan per token | removes a device→host round-trip from the critical path                 |
| 5   | **Bind `SlotPool` to `gather_qmv`** (§7)         | 4.04 GiB → bounded arena                    | **memory & portability, not latency**                                   |
| 6   | **Adaptive Auto-Slots for 12–16 GB hardware**    | zero SSD IO, 100% hit rate                  | auto-scale up to 2,944 slots on available RAM                           |
| 7   | **Dispatch-count reduction**                     | ~260 dispatches/token (§6.7.3)              | only if rung 0 shows submission overhead is material                    |

> [!NOTE]
> **Rung 5 is mandatory for Android and is not a performance item.** Listing it here is deliberate: it is
> the fix for resident memory (§6.8.7), for `maxStorageBufferRange` (§6.8.7), and for the "fancy concept"
> being real rather than bookkeeping — but it will not move tok/s, and must never be reported as if it did.

#### 6.8.5 Precision of scales and biases

§6.2 keeps **activations and accumulation in f32** — that is unchanged and not negotiable for v1 parity.
What §6.2 did not distinguish is _stored weight metadata_. Scales and biases are currently widened bf16→f32
at load time, which costs:

- **+55.5 MiB per token** of decode bandwidth (554.9 vs 499.4 MiB, +11%), and
- **+414 MiB of resident device memory**, permanently.

Storing them at their native 16-bit width and widening **in-register inside the kernel** removes both at
zero accuracy cost, because accumulation stays f32. This requires `shaderFloat16` / `VK_KHR_16bit_storage`,
so it is feature-gated on the queried device capability with the current f32 path as the fallback — the
`{{DTYPE}}` template mechanism already expresses exactly this choice.

#### 6.8.6 Profiling is part of the design, not an afterthought

> [!CAUTION]
> `bench --json`'s `per_kernel_ms` is **not a profile of decode.** `record_decode_step_profile` allocates
> synthetic square `hidden_size × hidden_size` buffers and dispatches against them with
> `num_experts = top_k`; it never touches a model weight. Its output has been mistaken for a real
> breakdown. The modelled `0.45 / 0.35 / 0.12 / 0.08` fallback beneath it is a fabricated metric and
> violates Golden Rule 14 outright.

The profiler must timestamp **the real recorded graph**:

- Timestamp ranges are written by the recorder around each named phase (attention, router, expert gather,
  shared expert, combine, head), so the breakdown is a by-product of the graph the engine actually runs.
- The sum of phases is reported alongside wall-clock decode latency, and **the residual is reported as an
  explicit `unattributed_ms` line**. A breakdown that does not reconcile with measured latency is a bug in
  the profiler, not a rounding error — the present 23.4 ms-of-89.9 ms discrepancy is precisely how the
  synthetic profiler escaped notice.
- When the device lacks `Feature::TIMESTAMPS`, the profiler returns `None`. It never models.

#### 6.8.7 Portability contract

The design above must hold on Adreno, Mali and (later) WebGPU, not only on Apple. These are binding
constraints on every kernel in §6.8, not aspirations.

| Concern                     | Rule                                                                                                                                                                                                        |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Subgroup size**           | Always the queried `DeviceInfo.subgroup_size` and the `@builtin(subgroup_size)` value. Apple 32, Mali 16, Adreno 64/128 are all in scope. **Never hardcode 32.**                                            |
| **`ROWS_PER_WG`**           | Derived at registry build time as `clamp(target_wg ÷ subgroup_size, 1, max_invocations ÷ subgroup_size)`, never a literal.                                                                                  |
| **Workgroup invocations**   | `subgroup_size × ROWS_PER_WG` must respect the queried `maxComputeWorkGroupInvocations` (guaranteed minimum 128).                                                                                           |
| **Subgroup arithmetic**     | `subgroupAdd` requires `VK_KHR_shader_subgroup_arithmetic`. Gate on the queried feature; retain a shared-memory tree reduction as the portable fallback, covered by the same parity test.                   |
| **`maxStorageBufferRange`** | Guaranteed minimum is 128 MiB. The current **144 MiB per-layer stacked expert buffer already exceeds it** — a hard failure on conformant Android devices, and an independent reason for rung 5.             |
| **16-bit storage**          | bf16/f16 scales are feature-gated on `shaderFloat16` / `VK_KHR_16bit_storage`, with the f32 widening path retained.                                                                                         |
| **Upload path**             | All slot uploads go through `MemoryPolicy` (`DirectUnified` vs `StagingBufferCopy`). Host-visible device memory must never be assumed — it is the common case on UMA and the exception on discrete/Android. |
| **Resident memory**         | 4.9 GB does not fit a 6–12 GB Android device. The bounded `SlotPool` arena, not the full 128-expert upload, is the only shipping configuration.                                                             |

#### 6.8.8 Recorded null result

Collapsing the 24 per-layer command-list submissions into a single per-token submission **did not measurably
improve decode** (10.44 tok/s vs a 9.68–10.32 tok/s baseline — within run-to-run noise). This was
predictable from the measurement already in `TODO.md`: marginal sync cost is ~79.8 µs, so 24 syncs are
~1.84 ms of an ~90 ms token, under 2%.

The change is retained because it removes a duplicate execution path and speeds the test suite, **not**
because it is a performance win. It does, however, move the engine to _one host sync per token_, which
contradicts the per-layer-sync mandate in §6.7.3/§6.7.7 and is only safe while all experts are resident.
**L13.42** restores the invariant by batching the prerouter-predicted layers (8..23) into one submission and
syncing only around the unpredicted layers (1..7), which is the hybrid the streaming design requires.

---

### 6.9 Absorbed MLA decode — removing the `O(context)` re-expansion

> [!CAUTION]
> **§2.2 specifies a KV cache format, not an attention algorithm, and the distinction was missed.** Caching
> the 576-float latent instead of the 5,120-float expanded K/V is correct and is 8.9× smaller. But
> "re-expanding through `kv_b_proj` at use time" — the literal wording of §2.2 — describes an algorithm whose
> cost grows with **context length × cache size**, and at 4k context it is larger than the entire weight
> traffic of the model. The cache format stays. The algorithm changes.

#### 6.9.1 The identity

`kv_b_proj` is `[4096, 512]` and splits per head into `W_UK[h] : [128, 512]` (the nope-K half) and
`W_UV[h] : [128, 512]` (the V half). Naive decode expands every cached latent `c_t` into per-head keys and
values before attending. Matrix associativity removes the expansion entirely:

```text
score:   qᵀ·k_t  =  q_nope[h]ᵀ · (W_UK[h] · c_t)  =  (W_UK[h]ᵀ · q_nope[h])ᵀ · c_t
                                                      └──────── once per token ────────┘

output:  Σ_t p_t·v_t  =  Σ_t p_t · (W_UV[h] · c_t)  =  W_UV[h] · (Σ_t p_t · c_t)
                                                       └── once per token, after the latent-space sum ──┘
```

The query is lifted **into** the 512-dim latent space once, and the attention output is lowered **out of** it
once. Both are `O(1)` in context length. The rope half (`k_pe`, 64 dims) is not projected by `kv_b_proj` and
is scored directly, exactly as before — the concatenated score is over `512 + 64 = 576` dims.

#### 6.9.2 What it costs and what it saves

Per MLA layer, per decode step, at context length `L`, 16 heads (computed from §2.1's shapes — **not
measured**; L24.4 is the measurement gate):

| Quantity                                  |  Naive re-expansion |               Absorbed |    Ratio |
| ----------------------------------------- | ------------------: | ---------------------: | -------: |
| MACs                                      |       `L × 2.097 M` | `2.097 M + L × 18.4 k` |        — |
| MACs at `L = 4096`                        |          **8.59 G** |             **77.6 M** | **111×** |
| Cache bytes touched (f32)                 |          `L × 2304` |             `L × 2304` |       1× |
| Expanded-K/V traffic (write + read back)  |        `L × 32,768` |                  **0** |        ∞ |
| Expanded traffic at `L = 4096`, ×6 layers | **768 MiB / token** |                  **0** |        — |
| Extra resident memory                     |                   0 |                  **0** |        — |

> [!IMPORTANT]
> **768 MiB per token of expansion traffic against 554.9 MiB per token of weight traffic (§6.8.1).** At 4k
> context the naive form makes attention the _majority_ of decode bandwidth on a model whose entire design
> premise is that weights dominate. The absorbed form reduces it to reading the latent cache once — 54 MiB
> per token at 4k across all 6 MLA layers, which is the information-theoretic floor.

The alternative to materialising the expansion is fusing it into the attention kernel, recomputing
`W_UK[h]·c_t` in registers per cached token. That trades the 768 MiB of traffic for the full 8.59 GMAC of
recompute, so it is not an escape: it is the same mistake denominated in ALU. **Absorption avoids both, and
costs nothing** — no precomputed matrix, no extra resident byte, no requantisation.

> [!WARNING]
> **Do not precompute a fused absorbed matrix.** Folding `W_UK` into `q_b_proj` and `W_UV` into `o_proj`
> offline is the form most papers describe, and it is wrong for this engine twice over: the products are
> ~3× larger than their factors (~150 MB resident across 6 layers in bf16), and multiplying two 4-bit affine
> matrices and requantising the result **changes the numerics**, taking MLA outside the bit-exact parity
> harness (§9.4) for no benefit. Absorption here is a _reassociation at runtime_, and it stays that way.

#### 6.9.3 When each form is selected

Absorption converts a cost that scales with the cache into one that scales with the number of queries, so the
choice is a function of the query count `M` in the dispatch. Equating the two costs at 16 heads gives a
crossover at **`M ≈ 170`** queries:

| Path                       |  `M` | Form         | Why                                                                                                                                          |
| -------------------------- | ---: | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Decode                     |    1 | **Absorbed** | 111× fewer MACs, zero expansion traffic                                                                                                      |
| Speculative verify (§6.10) |  ≤ 8 | **Absorbed** | far below crossover                                                                                                                          |
| Prefill chunk              | 2048 | **Standard** | one expansion amortises over 2048 queries; the 576-dim score is 3× wider than the 192-dim standard score, and above crossover that dominates |

`MlaForm` is therefore a value in `ExecutionPolicy` (§2.11.2) selected from `M`, **not** a device property and
not a user flag. Both forms carry the same CPU reference and the same parity test (Golden Rule 5), and a
dedicated test asserts they agree to `tolerance::MLA_FORM_EQUIVALENCE` on the same cache — they are two
evaluation orders of one expression, so any disagreement beyond float reassociation is a bug.

> [!NOTE]
> **This matters _most_ on the phone.** A device with 50 GB/s of bandwidth and a 1.1 GB budget cannot absorb
> 768 MiB/token of avoidable traffic, and it is the platform least able to spend 8.59 GMAC on recompute. The
> absorbed form is the only one that makes long context viable on mobile, which is why it is not filed under
> "large-machine scaling" in §2.11.4.

#### 6.9.4 Head-Cooperative Split-$K$ parallelization (`mla_decode_splitk.tmpl.wgsl`)

At `M = 1` (single-token decode) or `M ≤ 8` (speculative verify), `edge0-8b` has only `16` query heads (`16 × M` queries). A naive dispatch of one workgroup per query head launches only 16 workgroups—starving GPU compute units across Apple Silicon, Desktop discrete GPUs, and flagship mobile GPUs while causing all 16 workgroups to independently stream the shared MQA compressed latent `c_t[0..L, 576]` (`16×` L2 read amplification once `L` exceeds cache).

Because all 16 absorbed query heads (`q_absorbed[16, 576]`) attend to the **exact same single compressed latent vector `c_t[576]`** (`512` latent + `64` RoPE), `mla_decode_splitk.tmpl.wgsl` assigns **all 16 query heads to every workgroup** and partitions work along the sequence length `L` into `S = clamp(ceil(L / 256), 1, 64)` sequence splits (`4` `BlockTable` pages of 64 tokens per split):

- Every `c_t[576]` vector in split `s` is streamed from global VRAM (`PagedArena`) **strictly once** and broadcast across all 16 query heads in registers (`16×` arithmetic intensity per byte read, zero cross-head L2 re-reads).
- When `S > 1`, each split writes partial `(m_{s,h}, l_{s,h}, O_{s,h}[512])` into the persistent scratch arena (`2.01 MiB` max across 64 splits × 16 heads), and a 16-workgroup `mla_decode_reduce.tmpl.wgsl` combines the splits via exact online log-sum-exp rescaling and fuses the `W_UV[h]` (`[128, 512]`) output lowering (`memory_budget_and_hot_path.md` §2.4).

---

### 6.10 Speculative decoding — the prefill path with a commit step

> [!IMPORTANT]
> **This does not add a third execution path.** Verifying `K` draft tokens is a `M = K` forward pass, which is
> _exactly_ what prefill already does (§7.4). Speculation is the prefill path, run on `K` candidate tokens,
> followed by a commit of the accepted prefix. §7.4's two-path invariant is preserved, and any implementation
> that introduces a `speculative.rs` decode loop is rejected.

#### 6.10.1 Why it is worth more here than on a normal engine

Decode moves 554.9 MiB of weights to produce **one** token (§6.8.1). Verifying `K` drafts moves the
non-expert weights **once** for all `K`. That is not a FLOP argument — it is a bytes argument, and bytes are
the metric this engine is judged on.

Splitting §6.8.1's table: **296.1 MiB/token is context-independent and perfectly amortised** (`lm_head` 143.9,
attention 104.5, shared expert 32.3, dense layer 0 12.7, router 2.7). The remaining **258.8 MiB is routed
experts**, and it amortises only to the extent that the `K` drafts route to the _same_ experts. Writing `r`
for the measured union ratio (distinct experts per layer ÷ `num_experts_per_tok`) and `A` for accepted tokens
per round, bytes per accepted token are `(296.1 + 258.8·r) / A`:

| `K` | `A` | `r` | MiB / accepted token |          vs 554.9 serial |
| --: | --: | --: | -------------------: | -----------------------: |
|   4 | 2.5 | 1.5 |                273.7 |                **2.03×** |
|   4 | 2.5 | 2.0 |                325.5 |                **1.70×** |
|   4 | 2.5 | 3.0 |                429.0 |                    1.29× |
|   8 | 4.0 | 2.5 |                235.8 |                **2.35×** |
|   4 | 1.2 | 3.5 |              1,001.6 | **0.55× — a regression** |

> [!CAUTION]
> **`r` is unmeasured, and the last row is why speculation is gated rather than defaulted.** On a Tier-3
> streaming phone, `r > 1` means _more SSD reads per round_, so a low acceptance rate makes speculation
> strictly worse — it burns the one resource the device is short of. `r` and `A` are first-class metrics in
> `flm bench` (L24.7), and `SpeculationPolicy` admission is a measured rule, never an assumption.

#### 6.10.2 Draft sources, cheapest first

| Source                                    | Extra weights | Fit                                                                                                                                                                                                                                                                                                                                      |
| ----------------------------------------- | ------------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Prompt lookup / n-gram**                |   **0 bytes** | The default candidate. Matches the last `n` tokens against the prompt and emits the continuation. Near-useless for open chat, excellent for iterative coding and UI refinement workloads — generating and _iteratively refining_ code, 3D scenes and web frontends is highly repetitive, and an edit-a-file turn is mostly verbatim echo |
| **Self-speculation (early exit)**         |       0 bytes | Run the first `n` layers and an existing head as the drafter. No new tensors, but needs a calibration pass                                                                                                                                                                                                                               |
| **Trained draft head (EAGLE/Medusa/MTP)** |    small, new | Highest acceptance, but requires training and a new artifact — post-v1, and it slots into the same `Drafter` trait                                                                                                                                                                                                                       |

A `Drafter` returns candidate tokens and nothing else, so the engine is indifferent to which is installed and
`Off` remains a first-class variant that compiles to no work.

#### 6.10.3 The trap: KDA state cannot be rolled back

> [!CAUTION]
> **This is the hazard that makes naive speculative decoding silently wrong on this architecture, and it is
> the same hazard as §16.4.7.** Rejecting a draft requires un-applying it. The MLA latent cache is
> per-token addressable, so rejection is a length assignment. **The KDA recurrent state is not**: `S_t` folds
> token `t` in irreversibly, across 18 of 24 layers. An engine that speculates and then "rewinds" by
> decrementing a counter leaves rejected tokens baked into the recurrence of three quarters of the model.
> Nothing asserts, nothing NaNs, and the output is fluently wrong.

Two mechanisms were considered; the design takes the second:

1. **Snapshot and restore** — copy 19 MB of recurrent state plus 1.3 MB of conv state before each round and
   restore on rejection. Correct, ~20 MB of copies per round, and it scales badly with session count.
2. **Deferred commit (chosen)** — the KDA _chunked_ kernel already computes the outputs of `K` tokens from
   `S_{t-1}` without committing, because that is what prefill requires. Speculative verify runs that kernel,
   and a **separate commit dispatch advances the state over the accepted prefix only**. Zero copies, zero new
   kernels, and rejection is simply "do not commit".

Mechanism 2 is only available because speculation reuses the prefill path — which is the structural argument
for §6.10's framing, not merely an aesthetic one.

#### 6.10.4 Correctness contract

1. **Greedy speculative decoding is bit-identical to greedy serial decoding.** Not "close" — identical. This
   is a test over a fixed corpus (L24.8), and it is the gate on the feature shipping at all.
2. **Sampled speculative decoding preserves the target distribution** via standard rejection sampling with the
   residual-distribution correction. A seeded run is reproducible.
3. **`SpeculationPolicy::Off` is the default** until rules 1–2 pass and §6.10.1's `r`/`A` are measured on real
   hardware for a named workload.

---

### 6.11 The quantisation seam — weights and KV cache

§6.2 fixes **activations and accumulation at f32** for v1 parity, and that does not change. What has been
implicit, and is now explicit, is that the _storage_ scheme is a pluggable value rather than a property of
the engine:

```rust
pub enum WeightScheme {
    /// MLX 4-bit affine, group 64, bf16 scale + bias. 4.5 bpw (`1,327,104 B` per 8B bundle).
    Affine4 { group: GroupSize },
    /// Bit-Plane Split (`Track L103.F`): 2-bit MSB base (`737,280 B` with scales/biases, resident/RssFile)
    /// + scale-free 2-bit LSB refinement delta (`589,824 B` = `576 KiB`, streamed only for top-weight slots).
    Affine4BitPlaneSplit { group: GroupSize, delta_weight_floor: f32 },
    /// Microscaling FP4, group 32, shared E8M0 exponent. 4.25 bpw.
    Mxfp4,
    /// Block FP8 E4M3 — router and attention tensors.
    Fp8E4m3 { block: BlockSize },
}

pub enum KvPrecision {
    F32,
    Bf16,
    Fp8E4m3,
    /// Split MLA Latent (`Track L103.G`): `fp8_e4m3` + `f16` scale for `c_kv[512]` + `bf16` for phase-sensitive
    /// `k_rope[64]` = `644 B/layer/tok` (`3,864 B/tok` across 6 MLA layers; `120.7 MiB` at 32k context).
    MlaLatentFp8RopeBf16,
}

pub enum KdaStatePrecision {
    /// Legacy 32-bit state (`18.00 MiB`/session on 8B, `36.0 MiB/tok` global VRAM read+write traffic).
    F32,
    /// Normative Hot GPU state (`Track L103.G`): `bf16` storage (`9.00 MiB`/session, `-50%` `AnonSwap` & `-18 MiB/tok` traffic)
    /// with `f32` in-register rank-1 recurrence accumulation in `kda.tmpl.wgsl`.
    Bf16WithF32Accum,
    /// Normative Warm/Radix anchor checkpoint (`4.50 MiB`/snapshot, per-head `fp8_e4m3` + `f32` scale, `4×` cheaper CoW forks).
    Fp8E4m3Anchor,
}
```

Two observations justify the seam now rather than later:

- **`Affine4` is not the smallest 4-bit format.** It costs 4 bits per weight plus a bf16 scale and bias per 64
  weights = **4.5 bpw**. MXFP4 carries one E8M0 exponent per 32 weights = **4.25 bpw**, a 5.6% reduction in
  _all_ weight traffic — which, on a memory-bound decode, is a 5.6% throughput ceiling increase for free. It
  is also where the hardware is going.
- **KV precision is the long-context lever on phones.** §6.9 reduces attention to reading the latent cache
  once, at which point the cache's own precision _is_ the cost: `L × 576 × 6 layers`. At 4k that is 54 MiB per
  token in f32, **27 MiB in bf16**, 13.5 MiB in fp8. For a 32k-context future the f32 choice alone would cost
  432 MiB/token. `KvPrecision::Bf16` should become the default the moment a parity test permits it.

A new scheme is **a new kernel plus a new CPU reference registered under a new key** (Golden Rule 5), and
touches no engine code. Changing schemes is a `repack` operation, not a load-time conversion — the loader
stays zero-copy (§5.2).

---

### 6.12 Rotated Gaussian KV Compression (`WHT-KV4`) & `WHT-2bit` Page-Sketch Sparse Paging (`Track L197`)

Unrotated 4-bit block formats (`Q4_0`, `Iq4Nl`) suffer severe quantization error on heavy-tailed attention Key channels (`kurtosis > 30`) and waste dynamic range on persistent per-head DC biases. `Track L197` introduces orthogonal Walsh-Hadamard rotated Gaussian KV compression (`WHT-KV4`) paired with training-free `WHT-2bit` page-sketch Top-$K$ sparse paging across `GQA` and `MLA` layers on Desktop (`Vulkan` / `wgpu` / SIMD), Android (`Mali` `SG16` / `NEON`), and Browser (`wasm32` `WebGPU` + `OPFS`):

1. **Orthogonal Rotation & Zero-Per-Token-WHT Inner Loop (`R = B^{-1/2} H_B D_s`):**
   - For block width $B \in \{128, 64, 32, 16\}$ (selecting $B = 128$ whenever `dim % 128 == 0`, e.g., `head_dim = 128, 256` and `kv_lora_rank = 256, 512`, and $B = 64$ for `64`-wide heads/RoPE) and deterministic SplitMix64 Rademacher sign diagonal $D_s \in \{\pm 1\}^B$, $R^\top R = I$.
   - **Key write (once per token):** Subtract frozen per-head / per-latent channel DC mean $\mu$, rotate $\tilde{k}_t = R(k_t - \mu)$, and quantize each 32-element sub-block to the 16-level standard-normal $\mathcal{N}(0, 1)$ Lloyd-Max codebook with 1-step least-squares scale refinement $\sigma^* = \langle \tilde{k}, c_q \rangle / \|c_q\|_2^2$. Pack two `bf16` scales + 64 4-bit codes into `9` `u32` words (`36 B` per `64` elements = `0.5625 B/elem`: `3.56×` smaller than `Bf16`, `7.11×` smaller than `F32`).
   - **Query & Value rotation invariance:** At decode/query time, pre-rotate $\tilde{q} = R q$ once per head and evaluate scalar DC term $b = q \cdot \mu$ once (folded as $+b$ on key logits or equivalently $-b$ on explicit attention-sink logits). Accumulate softmax-weighted values directly in rotated space $\tilde{o} = \sum_t \alpha_t \widehat{\tilde{v}}_t$ and apply a **single** inverse transform $o = R^\top \tilde{o}$ per output head (`+ \mu_c` for shared MLA latent $c_{kv}$ before $U_V$ projection). Zero per-token WHT executes during scoring or value accumulation.
   - **Split-Precision Rotated MLA (`edge0-8b`):** `c_kv[512]` stores `72` words (`288 B`) in `WHT-KV4` and `k_rope[64]` stores `32` words (`128 B`) in `Bf16` (`416 B/tok/layer` = `2,496 B/tok` across 6 layers: `2.77×` smaller than `Bf16`, `5.54×` smaller than `F32`, `1.54×` smaller than `Fp8E4m3`).

2. **Training-Free `WHT-2bit` Page-Sketch Top-$K$ Sparse Paging:**
   - Unlocks the $O(N / P)$ sparse decode path of `DSA` (`crates/flm-model/src/modules/mla/dsa.rs`) on checkpoints **without** trained Lightning Indexer heads.
   - Sealed pages of $P = 64$ tokens ($N \le 262{,}144$) or $P = 128$ tokens ($N > 262{,}144$) emit a compact `WHT-2bit` sketch directly from the already-rotated $\tilde{k}_t$ (`0` extra WHT, 4-level $\mathcal{N}(0, 1)$ Lloyd-Max `±0.4528, ±1.5104`, `9` `u32` words per `128` elements = `0.28125 B/elem`) plus optional `Bf16` rotated centroids $(\bar{k}_p, \bar{v}_p)$.
   - Each decode step attends over three regions: (a) pinned prefix anchors (`[0..A)`, preserving system/tool instructions), (b) recent local window (`[N - W..N)`, full detail), and (c) `Top-K` highest-scoring far pages (`max_{t \in p} \tilde{q} \cdot \hat{s}_t`), optionally folding unselected far-page centroids weighted by $+\ln(L_p)$ into online softmax (`SparseCentroidMode`). When `num_far_pages <= top_k_pages`, sparse selection is bypassed with zero dispatch overhead.
   - On `Mali` `SG16` (`Valhall`), both 4-bit and 2-bit symmetric Gaussian decodes use sign-magnitude branchless `select` trees (`< 32` VGPRs/thread, zero indexable array spills, `<= 4 KiB` `var<workgroup>`).

---
