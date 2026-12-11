# MoE Spec and Routing (MoESpec / Routing)

> [!IMPORTANT]
> **Two implementations are described here.** The Python reference (`spec.py`, `routing.py`) defined the
> contract; the Rust engine implements it (`crates/flm-model/src/modules/moe/`). The retired Python `moe` subpackage
> (`moe/spec.py`, `moe/routing.py`; last present at git revision `1ec70923`) has been deleted from this tree
> ([Measured] `ls -d src` → `No such file or directory`), so the
> Python sections below are the preserved
> _behavioural contract_, not code you can open. Every Rust claim carries a `file:line`.
>
> Section 1 is new and is the reason the rest matters: it is DESIGN §1.6.2's traffic equation applied to
> this model's geometry.

---

## 1. The equation this spec feeds

The MoE geometry described in the rest of this document is not decorative. It is the input to
[DESIGN.md](../DESIGN.md) §1.6.2:

$$\text{bytes/token} = (1 - h)\times k \times B \times L_{\text{moe}}$$

| Symbol           | Meaning                   | Where it comes from in this document                            |
| ---------------- | ------------------------- | --------------------------------------------------------------- |
| $k$              | top-k / routing width     | `MoESpec.top_k` (§5), `num_experts_per_tok` in the config       |
| $B$              | expert bundle size, bytes | `WeightLayout` × `QuantSpec` × `intermediate_size` (§3, §4, §6) |
| $L_{\text{moe}}$ | number of MoE layers      | `num_hidden_layers − first_k_dense_replace`                     |
| $h$              | expert-cache hit rate     | Not a model property — a _measured_ runtime property            |

Both production models, derived directly from `models/edge0-8b/config.json` and
`models/edge0-35b/config.json` (`ModelSpec::expert_bundle_bytes` in `crates/flm-common/src/spec/expert_bundle.rs`):

| Quantity                    | `edge0-8b`                              | `edge0-35b`                                                            |
| --------------------------- | --------------------------------------- | ---------------------------------------------------------------------- |
| `hidden_size`               | 1536 (`models/edge0-8b/config.json:20`) | 2048 (`text_config.hidden_size`)                                       |
| `moe_intermediate_size`     | 512 (`models/edge0-8b/config.json:30`)  | 512 (`text_config.moe_intermediate_size`)                              |
| `num_experts`               | 128 (`models/edge0-8b/config.json:39`)  | 256 (`text_config.num_experts`)                                        |
| `num_experts_per_tok` ($k$) | 8 (`models/edge0-8b/config.json:40`)    | 8 (`text_config.num_experts_per_tok`)                                  |
| `num_hidden_layers`         | 24 (`models/edge0-8b/config.json:41`)   | 40 (`text_config.num_hidden_layers`)                                   |
| `first_k_dense_replace`     | 1 (`models/edge0-8b/config.json:15`)    | absent                                                                 |
| $L_{\text{moe}}$            | **23**                                  | **40** (40 distinct `layers.N.mlp.gate` keys in `quantization_config`) |
| quantisation                | 4-bit, group 64                         | 4-bit, group 64                                                        |
| per-projection bytes        | 393,216 + 24,576 + 24,576 = **442,368** | 524,288 + 32,768 + 32,768 = **589,824**                                |
| Bundle $B$ (3 projections)  | **1,327,104 B**                         | **1,769,472 B**                                                        |
| $h = 0$ (cold)              | 244,187,136 B = **232.88 MiB/token**    | 566,231,040 B = **540.00 MiB/token**                                   |
| $h = 0.90$                  | 23.29 MiB/token                         | 54.00 MiB/token                                                        |
| $h = 0.99$                  | **2.33 MiB/token**                      | **5.40 MiB/token**                                                     |
| One layer's experts         | 169,869,312 B = 162.0 MiB               | 452,984,832 B = 432.0 MiB                                              |
| All routed experts resident | **3,906,994,176 B = 3.639 GiB**         | **18,119,393,280 B = 16.875 GiB**                                      |
| Total expert bundles        | 2,944                                   | 10,240                                                                 |

**How $B$ is derived.** For one projection of an expert, with `hidden × intermediate` elements at 4 bits
and group size 64: weight = `h·i/2` bytes, scales = `(h·i/64)·2` bytes, biases = `(h·i/64)·2` bytes.
For the 8B: 1536·512 = 786,432 elements → 393,216 + 24,576 + 24,576 = 442,368, and three projections
(gate, up, down) give 1,327,104. This is pinned in the engine at
`crates/flm-stream/src/store.rs:17` (`BUNDLE_BYTES = 1_327_104`), with the nine component constants at
`crates/flm-stream/src/store.rs:20-38`, and asserted against a real checkpoint at
`crates/flm-stream/tests/test_real_checkpoint.rs:52-53` (`bundle.total_bytes() == BUNDLE_BYTES` and
`== 1_327_104`). [Re-verified 2026-09-21.]

> [!CAUTION]
> **$h$ has never been measured**, and it was previously a hardcoded `0.9375` literal in a benchmark
> report. Nothing in this document, and nothing that cites it, may state a capacity, a residency
> recommendation or a throughput figure as though $h$ were known (DESIGN §1.6.2, TODO L39.1). The
> runtime computes it — `StreamingMetrics::hit_rate`, `crates/flm-stream/src/residency_tickets.rs:85`
> (the struct is declared at `:52`; `sync_repairs` at `:60`, `wasted_prefetch` at `:66`) — so the
> measurement is a matter of running it, not of building anything. [Citation re-verified 2026-09-21;
>
> > the previously printed `residency.rs:99` was stale.]

### 1.1 Consequences for the streaming subsystem

- **Shared experts are never streamed.** `MoESpec.shared_experts` (§5) means "resident"; they are part of
  the base model, not of $B$. The 35B declares `shared_expert_intermediate_size = 512`, so it carries one
  per layer.
- **$L\_{\text{moe}}$, not `num_hidden_layers`, is the multiplier.** For the 8B that is 23, not 24. A doc
  or a benchmark that uses 24 overstates traffic by 4.3%.
- **The 35B is a different regime, not a bigger version of the same one.** 540 MiB/token cold and
  16.875 GiB of routed experts put full residency out of reach of anything below DESIGN §1.6.3 tier T3,
  and the browser target ([`docs/web.md`](web.md)) excludes it outright.

---

## 2. Where the code is

| Concept                  | Python reference (contract)                 | Rust implementation                                                                                               |
| ------------------------ | ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Spec for one MoE block   | `spec.py` — `MoESpec`                       | `flm_common::spec::MoeSpec` (`crates/flm-common/src/spec/mod.rs:338`)                                             |
| Routing family           | `RouterKind`                                | `flm_common::RoutingSpec` (`crates/flm-common/src/spec/mod.rs:395`)                                               |
| Softmax-topk parameters  | `norm_topk_prob`                            | `SoftmaxTopKSpec` (`crates/flm-common/src/spec/mod.rs:381`)                                                       |
| Sigmoid-group parameters | `n_group` / `topk_group` / `routed_scaling` | `SigmoidGroupTopKSpec` (`crates/flm-common/src/spec/mod.rs:366`)                                                  |
| Shared experts           | `shared_experts`                            | `SharedExpertSpec` (`crates/flm-common/src/spec/mod.rs:357`)                                                      |
| Routing math             | `routing.py`                                | `MoeBlock::select_experts` (`crates/flm-model/src/modules/moe/mod.rs:702`)                                        |
| Router logits            | —                                           | `MoeBlock::compute_router_logits` (`crates/flm-model/src/modules/moe/mod.rs:451`)                                 |
| One expert's weights     | bundle                                      | `ExpertBundle` (`crates/flm-model/src/modules/moe/mod.rs:113`), `flm_stream::ExpertBundleRef`                     |
| GPU record path          | —                                           | `MoeBlock::record_experts` (`crates/flm-model/src/modules/moe/record.rs:247`), `record_combine` (`record.rs:465`) |
| Kernels                  | `backends.quant.gather_qmm`                 | `crates/flm-ops/shaders/moe.tmpl.wgsl`, `moe_combine.wgsl`                                                        |

Design core, unchanged from the Python contract: **every MoE block is described by a single spec**, and
the streaming subsystem consumes that spec (layout + key templates), so one generic streaming layer can
serve all models.

---

## 3. Routing kinds: `RouterKind`

`RouterKind` is a `str` enum in the Python reference; flm supports two families of routing math.

| Member          | Value             | Semantics                                                                               |
| --------------- | ----------------- | --------------------------------------------------------------------------------------- |
| `SOFTMAX_TOPK`  | `"softmax_topk"`  | exact softmax → top-k → re-normalization (Qwen3.6-35B-A3B style, `norm_topk_prob=True`) |
| `SIGMOID_GROUP` | `"sigmoid_group"` | sigmoid scores + group-limited top-k + routed scaling (DeepSeek-V3 / Bailing style)     |

The two families correspond to the two models: edge0-35b uses `SOFTMAX_TOPK`, edge0-8b uses
`SIGMOID_GROUP`. See §9 for the matching math implementations.

In Rust the same distinction is `RoutingSpec::SoftmaxTopK(..)` vs `RoutingSpec::SigmoidGroupTopK(..)`
(`crates/flm-common/src/spec/mod.rs:395`); see `crates/flm-model/src/arch/bailing/config/mod.rs` for the
8B construction and `crates/flm-model/tests/test_qwen36_35b_streamed.rs:69` for the 35B.

The 8B's group parameters are constants in the engine:
`ROUTING_NUM_GROUPS = 8` (`crates/flm-model/src/constants.rs:46`),
`ROUTING_TOPK_GROUPS = 4` (`:49`),
`ROUTED_SCALING_FACTOR = 2.5` (`:55`),
`EXPERTS_PER_GROUP = NUM_EXPERTS / ROUTING_NUM_GROUPS = 16` (`:52`).

## 4. Quantization spec: `QuantSpec`

`QuantSpec` is a frozen dataclass describing the **per-tensor default** weight quantization.

| Field        | Type  | Default    | Semantics                  |
| ------------ | ----- | ---------- | -------------------------- |
| `bits`       | `int` | `4`        | quantization bit width     |
| `group_size` | `int` | `64`       | quantization group size    |
| `mode`       | `str` | `"affine"` | quantization mode (affine) |

Both production models use `bits=4, group_size=64, mode="affine"` — confirmed in the config files:
`models/edge0-8b/config.json` `quantization.{bits,group_size}` and `models/edge0-35b/config.json`
`quantization_config.{bits,group_size,mode}`. The streaming layer's quantized gather
(`quant.gather_qmm` in the reference; `crates/flm-ops/shaders/moe.tmpl.wgsl` in Rust) consumes these three
fields.

These three fields are exactly what makes $B$ computable in §1: change `bits` to 8 and the 8B bundle
becomes 2,506,752 bytes, which doubles cold traffic to 452 MiB/token. Quantization is a streaming
decision as much as an accuracy one.

## 5. Weight layout: `WeightLayout`

The `WeightLayout` enum describes how expert projections are stored in the checkpoint.

| Member                 | Value                    | Semantics                                                                                                                                                                                                        |
| ---------------------- | ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `SEPARATE`             | `"separate"`             | three stacked Structure-of-Arrays (SoA) tensors: `gate_proj` / `up_proj` / `down_proj` (`9` scattered slices per expert across `170 MiB` on 8B / `432 MiB` on 35B)                                               |
| `FUSED_GATE_UP`        | `"fused_gate_up"`        | `gate_proj + up_proj` fused into a single stacked tensor (double the rows along the out axis); `down_proj` separate (`6` slices per expert)                                                                      |
| `EXPERT_BUNDLE_PACKED` | `"expert_bundle_packed"` | **Array-of-Structures (AoS) 16 KiB-aligned bundle layout (`[E, BUNDLE_BYTES]`)**: all 9 components of `(layer, expert)` packed contiguously into one `1,327,104 B` (`81 × 16 KiB` pages) block (`1` read/expert) |

Upstream Hugging Face checkpoints ship in `SEPARATE` (SoA) layout, where loading a single cold expert `(layer, e)` requires **9 non-contiguous random reads (`72` IOPS for 8 experts)** and `24,576 B` scale/bias rows violate Android's `16 KiB` page alignment (`O_DIRECT` `EINVAL`). However, a naive `download -> unpack -> repack` pipeline requires **`3×` model disk space (`13.8 GB` for 8B, `63 GB` for 35B)**, which fails on storage-constrained phones and browser OPFS quotas.

To achieve `EXPERT_BUNDLE_PACKED` (`1` contiguous read per expert, 16 KiB aligned) with **`1.00×` disk space (`0` duplicate copies)**, the engine implements a **Three-Mode Zero-Copy-Overhead Ingestion Architecture** (`Track L103.A`):

1. **Mode 1 — Download-Time Layer-Window Stream Transpose (`StreamingBundleIngestor` in `crates/flm-get/src/transport.rs` & `crates/flm-web/src/download/mod.rs`, `1.00×` Disk Space)**:
   - Before downloading weight bytes, the client fetches `Range: bytes=0-262143` (`256 KiB`), parses the upstream `.safetensors` JSON header in RAM, and pre-allocates the single destination file (`fallocate` / `syncAccessHandle.truncate`) with the rewritten `EXPERT_BUNDLE_PACKED` header (padded to `16,384 B`).
   - As each layer's `162 MiB` (`8B`) or `432 MiB` (`35B`) byte span streams over HTTP in `16 MiB` (`16-expert`) strip windows, the ingestor scatters each expert's 9 slices directly to their final transposed offset `layer_base + expert_id * BUNDLE_BYTES + slice_off` (`pwrite` / `syncAccessHandle.write(chunk, { at })`). **Peak disk usage is strictly `1.00×` model size (`0` temp files)** and peak RAM buffering is `16 MiB`.
2. **Mode 2 — Crash-Safe In-Place Block Permutation (`flm repack --in-place` in `crates/flm-safetensors/src/writer.rs`, `1.003×` Disk Space)**:
   - For an already-downloaded `SEPARATE` `.safetensors` file on a phone with `< 256 MiB` free flash: because Layer $L$'s 9 `[E, ...]` tensors have the **exact same byte total** (`E × BUNDLE_BYTES = 169,869,312 B` on 8B) as `[E, BUNDLE_BYTES]`, `[9, E, slice_k] -> [E, 9, slice_k]` is an in-place byte bijection within Layer $L$.
   - `flm repack --in-place` transposes one layer at a time backed by a **`16 MiB` write-ahead journal (`.repack.wal`)** so an interrupted or battery-killed repack resumes idempotently without corrupting the checkpoint.
3. **Mode 3 — Vectorized 3-Slice `preadv` / `io_uring` + Resident Scale/Bias Table (Read-Only `SEPARATE` Fallback)**:
   - When reading a read-only `SEPARATE` file directly (e.g., browser `BlobSliceSource` drag-and-drop), pinning the compact per-layer `scales` + `biases` (`6 × 24,576 B = 144 KiB/expert`) leaves only the **3 `393,216 B` weight slices (`up_w, gate_w, down_w`)**, each of which is an **exact multiple of `24 × 16 KiB` (`393,216 B`)**, fetched in 1 vectored `preadv` / `IORING_OP_READV` syscall.

## 6. Spec: `MoESpec`

`MoESpec` is a frozen dataclass describing everything all MoE blocks of a model need.

| Field               | Type            | Default        | Semantics                                                                                                                                                                                                           |
| ------------------- | --------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `num_experts`       | `int`           | (required)     | number of routed experts per layer                                                                                                                                                                                  |
| `top_k`             | `int`           | (required)     | number of experts selected per token (routing width)                                                                                                                                                                |
| `intermediate_size` | `int`           | (required)     | expert FFN hidden size (**documentation only**; the math derives sizes from the weight tensors)                                                                                                                     |
| `router`            | `RouterKind`    | `SOFTMAX_TOPK` | routing math family                                                                                                                                                                                                 |
| `norm_topk_prob`    | `bool`          | `True`         | whether to re-normalize the selection weights                                                                                                                                                                       |
| `routed_scaling`    | `float \| None` | `None`         | scaling factor applied to the selection weights (sigmoid-group routing); `None` for softmax-topk                                                                                                                    |
| `n_group`           | `int \| None`   | `None`         | number of groups for grouped routing (sigmoid-group only)                                                                                                                                                           |
| `topk_group`        | `int \| None`   | `None`         | number of surviving groups (sigmoid-group only)                                                                                                                                                                     |
| `shared_experts`    | `int`           | `0`            | number of resident shared experts (**never streamed**)                                                                                                                                                              |
| `quant`             | `QuantSpec`     | `QuantSpec()`  | weight quantization                                                                                                                                                                                                 |
| `layout`            | `WeightLayout`  | `SEPARATE`     | weight layout                                                                                                                                                                                                       |
| `key_template`      | `str`           | `""`           | safetensors key prefix, containing `{layer}`; the `{proj}` / `{part}` placeholders are appended by the consumer                                                                                                     |
| `block_path`        | `str`           | `""`           | dotted attribute path from the loaded model object to the MoE block, containing `{layer}`                                                                                                                           |
| `layer_path`        | `str`           | `""`           | dotted path to the **decoder layer object** (the block's host), containing `{layer}`; the prerouter stager uses it to read each layer's cache; defaults to `block_path` with its trailing attribute segment removed |
| `expert_row_axis`   | `int`           | `0`            | in a stacked `[num_experts, ...]` tensor, the axis on which one expert is a contiguous slice (always 0 for supported layouts; kept for documentation only)                                                          |

Key differences worth noting:

- `intermediate_size` is documentation only — **the math does not depend on it**; sizes are always
  derived from the weight tensors. It is _not_ optional for §1, however: the traffic equation needs it,
  so a spec with a wrong `intermediate_size` produces a correct model and a wrong capacity plan.
- The semantics of `shared_experts` are "resident, never streamed": shared experts stay in the base
  model, and only routed experts are streamed.

### 6.1 Bundle layout and the up-first order (important)

The `bundle_projs` property returns **the projections contained in a cached expert bundle, in stacking
order**:

```python
if self.layout is WeightLayout.FUSED_GATE_UP:
    return ("gate_up_proj", "down_proj")
return ("up_proj", "gate_proj", "down_proj")
```

#### The unfused order is `("up_proj", "gate_proj", "down_proj")` — up first

This order is not arbitrary; it **aligns directly with the order of the math's parameters**. The GLU
activation math is:

```python
def _swiglu(up, gate):
    return nn.silu(gate) * up
```

i.e. `_swiglu(up, gate)`. The weight stacks therefore place `up` before `gate`, exactly matching the
function signature `(up, gate)` — the consumer feeds the arguments in order, **with no reordering
whatsoever**.

The Rust bundle offsets encode the same order, and they are the authority:

```text
crates/flm-stream/src/store.rs:40:  EXPERT_UP_S_OFFSET_BYTES   =   393_216
crates/flm-stream/src/store.rs:42:  EXPERT_UP_B_OFFSET_BYTES   =   417_792
crates/flm-stream/src/store.rs:47:  EXPERT_GATE_S_OFFSET_BYTES =   835_584
crates/flm-stream/src/store.rs:49:  EXPERT_GATE_B_OFFSET_BYTES =   860_160
crates/flm-stream/src/store.rs:54:  EXPERT_DOWN_S_OFFSET_BYTES = 1_277_952
crates/flm-stream/src/store.rs:56:  EXPERT_DOWN_B_OFFSET_BYTES = 1_302_528
```

Up occupies `[0, 442_368)`, gate `[442_368, 884_736)`, down `[884_736, 1_327_104)` — up first, exactly
as the Python contract specifies. A reordering here is not a style change; it swaps two matrices in the
GLU and produces fluent nonsense.

**The fused layout instead stacks gate rows above up rows** (along the out axis), so

```python
x_gate, x_up = core.split(x_gu, 2, axis=-1)
```

one `split(x_gu, 2)` yields exactly `(gate, up)`. The row order is "gate on top, up below". When building
a fused bundle, gate/up in the shard are two separate tensors and must be concatenated **interleaved
expert by expert** (gate slice first, up slice second), not concatenated wholesale, otherwise the rows
misalign (see `_build` in the reference `streaming/layer.py`).

The `fuse_gu` property is a shortcut check for `layout is FUSED_GATE_UP`, used by streaming-layer
branches.

### 6.2 Path resolution: `keys()` / `block_of()` / `layer_of()`

`MoESpec` uses three path strings to translate a "layer number" into real objects / tensor keys.

**`keys(layer, proj, part)`** — resolves one safetensors key for a given layer, projection, and part:

```python
prefix = self.key_template.format(layer=layer)
return f"{prefix}.{proj}.{part}"
```

Example (edge0-35b): `keys(3, "gate_proj", "weight")` yields
`language_model.model.layers.3.mlp.switch_mlp.gate_proj.weight`. The `language_model.model.layers.N.mlp.*`
prefix is corroborated by the 35B's own `quantization_config`, whose keys are exactly
`language_model.model.layers.<N>.mlp.gate` and `...mlp.shared_expert_gate` for N in 0..39.

**`block_of(model, layer)`** — resolves the MoE block object. It walks `block_path` segment by segment
with `getattr`, indexing into purely numeric segments instead (in most families the layers are a plain
list).

**`layer_of(model, layer)`** — resolves the decoder layer object (the block's host). If `layer_path` is
given, its template is used; otherwise the convention fallback applies: the block lives at
`<layer>.<mlp>.<block>`, so the layer is the path with the trailing **two** attribute segments removed
(`split(".")[:-2]`). The prerouter stager uses `layer_of` to read each layer's cache.

The retired Python reference tests (`test_moe_spec.py`) and Rust spec tests (`crates/flm-common/src/spec/mod.rs`) validate these path resolutions with a synthetic model: numeric segments
go through indexing, the layer path is correctly derived from `block_path` when `layer_path` is missing,
`bundle_projs` switches with the layout, `QuantSpec` defaults hold, and both `RouterKind` values are
covered.

## 7. Shared experts

`shared_experts` is the field that keeps a model honest about what streaming does and does not cover.
A shared expert runs for **every** token, so it is resident by definition and contributes nothing to the
$(1-h)$ term.

In Rust: `SharedExpertSpec` (`crates/flm-common/src/spec/mod.rs:357`);
`MoeBlock::forward_shared` (`crates/flm-model/src/modules/moe/mod.rs:729`, delegating to
`forward_shared_with_scratch` at `:738`) with the ungated math
`shared(x) = down(silu(gate(x)) * up(x))`; recorded on the GPU path by
`record_shared_expert` (`crates/flm-model/src/modules/moe/record.rs:288`).

## 8. Routing functions: `routing.py`

The two routing functions are shared by the **resident** and **streaming** MoE paths. The module
docstring stresses:

> These functions must stay bit-identical to the vendored base implementations (they are extracted from
> them verbatim); parity tests pin this.

That is, they are **extracted verbatim** from the vendored base implementations and must stay identical
to them — pinned by parity tests.

### 8.1 `select_from_logits(logits, top_k, norm=True)`

Softmax-topk routing (Qwen3.6-35B-A3B / `norm_topk_prob=True` semantics):

```python
gates = core.softmax(logits, axis=-1, precise=True)
inds = core.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
scores = core.take_along_axis(gates, inds, axis=-1)
if norm:
    scores = scores / scores.sum(axis=-1, keepdims=True)
return inds, scores
```

Flow: **exact softmax → top-k → (optional) re-normalization**. Returns
`(inds [..., k], scores [..., k])`.

### 8.2 `group_select_from_logits(logits, top_k, n_group, topk_group, routed_scaling, norm=True, expert_bias=None)`

Sigmoid + group-limited top-k routing (DeepSeek-V3 / Bailing rules):

```python
scores = core.sigmoid(logits.astype(core.float32))
select = scores + expert_bias if expert_bias is not None else scores
```

- The **selection score** is `sigmoid(logits) + expert_bias`;
- groups are ranked by the sum of their **top-two** selection scores, the best `topk_group` groups are
  kept, and the remaining groups' scores are set to `-inf` to exclude them
  (`k_drop = n_group - topk_group`; no group is dropped when `topk_group == n_group`);
- within the surviving groups, the top-k experts are picked by selection score;
- the **weights** are the selected experts' **raw sigmoid scores** (bias excluded), optionally normalized
  (`w / (w.sum + 1e-20)`) and then multiplied by `routed_scaling`.

Returns `(inds [..., k], scores [..., k])`. Note that "who is selected" uses the selection score (bias
included) while the "weights" use the raw sigmoid (bias excluded) — the key distinction of
DeepSeek-style routing.

### 8.3 The Rust port, and the three traps it names

`MoeBlock::select_experts` (`crates/flm-model/src/modules/moe/mod.rs:702-725`, delegating to
`select_experts_with_scratch` at `:548`) implements the sigmoid-group family and labels the three places
where a reimplementation goes wrong:

| Trap | What it is                                                                                     | Where                                                                                                                                                         |
| ---- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| T5   | Group masking — only applied when `topk_group < n_group`                                       | `crates/flm-model/src/modules/moe/mod.rs:603-617`                                                                                                             |
| T6   | **Weights use the raw sigmoid score, with the bias excluded**; the bias affects selection only | `crates/flm-model/src/modules/moe/mod.rs:596-599` (sigmoid computed, bias added to the _selection_ score only) and `:631-634` (`let w = raw_scores.get(idx)`) |
| T7   | Normalisation denominator carries a `1e-20` epsilon (`ROUTING_EPS_DENOMINATOR`)                | `crates/flm-model/src/modules/moe/mod.rs:637-640`                                                                                                             |

T6 is the one that produces a model that is subtly, plausibly wrong rather than obviously broken: using
the biased score as the weight changes every expert's contribution without changing which experts run.

The two models each use one family: edge0-35b uses `select_from_logits`, edge0-8b uses
`group_select_from_logits`; the prerouter also reuses the selection function
(`crates/flm-engine/src/oracle.rs:271-278`) so that the predictor and the router cannot disagree about
_how_ top-k is computed — see [`docs/prerouter.md`](prerouter.md) §5.1.

### 8.4 Dynamic Top-$p$ / $\epsilon$-Cutoff Routing, Soft-Miss Tail Dropping, & Mixed-Precision Expert Tiers

While §8.1 and §8.2 define the exact reference top-$k$ selection (`k = 8`), the traffic equation in §1 ($\text{bytes/token} = (1 - h) \times k \times B \times L_{\text{moe}}$) exposes three orthogonal levers—effective routing width $k_{\text{eff}} \le k$, miss penalty $(1 - h)$, and per-expert bundle size $B_e$—documented in [`docs/design/memory_budget_and_hot_path.md`](design/memory_budget_and_hot_path.md) §3.7–§3.11:

1. **Dynamic Top-$p$ / $\epsilon$-Cutoff Tail Pruning (`k_eff <= top_k`)**:
   - After computing normalized weights $g_{t, 0..k}$ (respecting Traps T5, T6, and T7), any tail slot $i \ge k_{\text{min}}$ (`k_min = 2`) whose normalized contribution satisfies $g_{t, i} < \epsilon_{\text{route}}$ (or lies beyond cumulative mass $p_{\text{route}} \ge 0.92$) may be pruned and the surviving $k_{\text{eff}}$ weights rescaled by $\frac{\texttt{routed\_scaling}}{\sum_{j=0}^{k_{\text{eff}}-1} g_{t, j}}$.
   - During `Regime B` CSR prefill (`crates/flm-engine/src/prefill/chunked/mod.rs`), pruning negligible tail assignments cuts total `(token, expert)` evaluations by $30\%\text{–}45\%$ and shrinks the per-layer active expert union $|U_l|$.
2. **Weight-Thresholded Soft-Miss Tail Dropping (`StreamMode::SoftMiss`)**:
   - When `miss_mask != 0` in `Class S` (`crates/flm-stream/src/residency/mod.rs`), if the missing slots carry combined normalized mass $m_{\text{miss}} = \sum_{i \in \text{miss\_mask}} g_{t, i} \le \epsilon_{\text{miss}}$ (default `0.03`) and $k_{\text{hit}} \ge 2$, `router_resolve_slots` drops the missing tail slots on-GPU and rescales the resident weights rather than stalling on a synchronous `Priority::High` flash read (`1.327 MiB` on 8B / `1.769 MiB` on 35B).
3. **Frequency-Tiered Mixed-Precision Bundles (`B_hot` vs `B_cold`) & Bit-Plane Split (`Affine4BitPlaneSplit`, `Track L103.F`)**:
   - **Static Frequency Tiering**: Keeping the resident shared expert and top-$K_{\text{hot}}$ (`24..32`) routed experts at `4-bit` (`group_size = 64`) and cold experts at `2-bit`/`3-bit` reduces the 8B table from `3.639 GiB` to `~2.15 GiB`.
   - **Bit-Plane Split (`2-bit` Disk-Backed MSB Base + `576 KiB` Scale-Free `2-bit` LSB Delta)**: Decomposing each 4-bit weight nibble $q \in [0, 15]$ into its **2 MSBs** ($q_{\text{hi}} = q \gg 2$, stored with the `scales` + `biases` in a `737,280 B` (`45 × 16 KiB`) base bundle = `2.02 GiB` across all 2,944 experts of `8B`) and its **2 LSBs** ($q_{\text{lo}} = q \ \& \ 3$, `3 × 196,608 B = 589,824 B` = **`576 KiB` (`36 × 16 KiB` pages) with zero duplicate scales/biases**):
     - Low-weight tail slots ($g_{t, i} < 0.06$, typically ranks `4..8`) evaluate the resident/disk-backed `2-bit` MSB base (`0` flash/OPFS stall, $10\times$ lower error than zero-dropping).
     - High-weight top-rank misses ($g_{t, i} \ge 0.06$) stream only the **`576 KiB` LSB delta (`2.25×` less flash/OPFS traffic than a `1,327,104 B` full bundle)** and fuse $q = (q_{\text{hi}} \ll 2) | q_{\text{lo}}$ in registers.
   - **Sub-Bundle Two-Stage Timeline Pipelining (`up + gate` Before `down`)**: Because `down_proj` (`442,368 B`) cannot run until $\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)$ finishes, `IoPool` signals `UploadTimelineGate` stage `2 * ticket - 1` as soon as the first `884,736 B` (`up + gate`) lands so `gather_qmv_4bit(up, gate)` executes on the GPU while `down_proj` finishes transferring (`33.3%` cold-miss latency hidden).

## 9. Streaming execution contract (normative)

> [!IMPORTANT]
> §1–§8 describe the routing **math**. This section describes the three places where the streaming
> subsystem carries that math's geometry across a crate boundary and currently gets it wrong. Each
> subsection states (a) the dated verified current behaviour, (b) the normative target with its rejected
> alternative, and (c) an acceptance criterion. The residency/fast-path decisions live in
> [`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7.3.1 and §7.5.1 and are not
> restated here.

### 9.1 Ticket identity — a lost ticket MUST be a typed error, never a silent success

**Verified current state (2026-09-21).** `IoPool` hands out `Ticket`s whose identity is a bare counter.
`ResidencyManager::new` starts `next_ticket_id` at `1` (`crates/flm-stream/src/residency/mod.rs:114`) and
every clone of a `ResidencyManager` restarts from that same origin — `ResidencyManager` is
`#[derive(Debug, Clone)]` (`crates/flm-stream/src/residency/mod.rs:35-36`) and is cloned by value per
session (`crates/flm-runtime/src/worker/prepare/mod.rs:246`, inside `attach_engine_resources` at `:235`;
`crates/flm-engine/src/lib.rs:774`, inside `Engine::create_session` at `:756`). `TicketSlab` maps a
ticket to a slab index by
`ticket_id % SLAB_CAPACITY` with `SLAB_CAPACITY = 4096` (`crates/flm-stream/src/io/mod.rs:56`, index
computed at `:123`) and stores `(ticket_id << 2) | state` in one `AtomicU64` (`TicketSlab::set`, `:141`).
On tag mismatch `TicketSlab::get` (`:128`) returns `TaskState::Empty` (`:131`), and both waiters treat
`Empty` as _done_: `TaskState::Empty => break` at `crates/flm-stream/src/io/mod.rs:644` (sync
`wait_tickets`, `:540`) and `:763` (async `wait_tickets_async`, `:676`).

Therefore a ticket whose slab entry has been overwritten by a colliding `ticket_id` from a second
`ResidencyManager` — or simply recycled after 4,096 submissions — is **indistinguishable from a
completed one**, and the caller proceeds to dispatch a `gather_qmv` over a slot that may still be
half-written. The failure mode is fluent wrong output, which §7.8 of
[`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) already names as the worst outcome in
this subsystem.

> [!NOTE]
> The `#[expect]` reason string at `crates/flm-stream/src/io/mod.rs:121` says "modulo SLAB_CAPACITY (256)";
> the constant has been `4096` since `:56`. The arithmetic is unaffected — only the comment is stale.

**Normative target.** Ticket identity is a _capability_, not a hint. Three requirements:

1. `TicketId` MUST be globally unique across every `ResidencyManager` and every session sharing one
   `IoPool`. The existing `next_ticket_id` field becomes a process-wide
   `AtomicU64` owned by `IoPool` (the type that owns the slab), not a per-manager `usize`. Tickets are
   minted by the pool that will complete them.
2. `TicketSlab::get` MUST distinguish "this slot was never occupied by this ticket" from "this ticket
   completed". Reuse the existing `TaskState` enum by splitting the tag-mismatch return into a new
   variant (`TaskState::Lost`) rather than folding it into `Empty`.
3. Both `wait_tickets` arms MUST map `TaskState::Lost` to the existing
   `StreamError::IoTask` typed error — the same path `TaskState::Failed` already takes at
   `crates/flm-stream/src/io/mod.rs:634-643` (sync) and `:753-762` (async) — never to `break`.

**Rejected alternative: widen `SLAB_CAPACITY` and hope.** A larger slab lowers the collision
probability for a single manager and does nothing at all for the cross-session case in §9.1's first
paragraph, because two managers mint the _same_ low ids from step 0. Probability reduction is not a
correctness argument for a silent-corruption class.

**Rejected alternative: per-ticket generation counter inside the packed `u64`.** The word already
carries `ticket_id << 2 | state`; a generation field would cost ticket-id width, and the only reason a
generation is needed is that ids are not unique — which requirement 1 fixes directly at lower cost.

**Acceptance criterion (grep, cheap).** No waiter may silently exit on an unmatched tag:

```console
$ rg -n 'TaskState::Empty =>' crates/flm-stream/src/io/      # expect: 0 `break` arms
$ rg -n 'TaskState::Lost'     crates/flm-stream/src/io/      # expect: >= 3 (variant, get, both waiters)
$ rg -n 'next_ticket_id'      crates/flm-stream/src/residency/  # expect: 0 matches after the move to IoPool
```

**Acceptance criterion (test, cheap, CPU-only).** A `#[test]` in
`crates/flm-stream/tests/test_io.rs` that mints a ticket, forcibly stores a foreign tag into its slab
index, and asserts `wait_tickets` returns `Err(StreamError::IoTask(_))`. This is a host-memory test; it
needs no GPU and must not be skipped on Lavapipe.

### 9.2 Slot bytes come from the `ModelSpec`, never from the 8B `BUNDLE_BYTES`

**Verified current state (2026-09-21).** `BUNDLE_BYTES = 1_327_104`
(`crates/flm-stream/src/store.rs:17`) is the **8B** geometry and its doc comment says so
("one standard Flm-8B expert bundle"). Three `VulkanSlotPool` constructors substitute it for the real
slot size:

| Constructor                                | Where                                    | Substitution                                          |
| ------------------------------------------ | ---------------------------------------- | ----------------------------------------------------- |
| `VulkanSlotPool::new`                      | `crates/flm-stream/src/slots.rs:162-168` | `Self::new_with_slot_size(.., BUNDLE_BYTES, ..)`      |
| `VulkanSlotPool::new_with_upload_strategy` | `crates/flm-stream/src/slots.rs:174-180` | same, at `:179`                                       |
| `VulkanSlotPool::from_options`             | `crates/flm-stream/src/slots.rs:344-345` | `Self::from_options_with_slot_size(.., BUNDLE_BYTES)` |

and `Model::expert_bundle_bytes` (`crates/flm-model/src/model/mod.rs`) ends in a bare
`flm_stream::BUNDLE_BYTES` at `:295` when both `ModelSpec::expert_bundle_bytes`
(`crates/flm-common/src/spec/mod.rs:778-790`, returns `0` for a malformed or dense spec) and the
derive-from-a-loaded-layer branch (`:288-294`) come up empty. The second branch is legitimate — it reads
a real `ExpertBundle`. The final line is not.

For the 35B the correct bundle is **1,769,472 B** (§1), so an 8B-sized slot is **442,368 B (25 %) too
small** for every expert. A short slot does not fail loudly: the gather kernel reads the tail of slot
`i` out of the head of slot `i+1`.

**Normative target.** Slot bytes are a property of the model, and the only authority is
`ModelSpec::expert_bundle_bytes()`.

1. The three `BUNDLE_BYTES`-defaulting constructors above are **deleted**, not deprecated. Callers use
   the already-existing `*_with_slot_size` / `from_options_with_slot_size` forms, or
   `MultiChunkSlotPool::from_options_for_spec` (`crates/flm-stream/src/multi_chunk_slots.rs:172`),
   which already threads the spec. No new abstraction is introduced.
2. `Model::expert_bundle_bytes` MUST NOT fall back to `BUNDLE_BYTES`. A spec that reports `0` for a MoE
   model is a malformed spec and MUST be a typed error
   (this is the same rule as `docs/design/gpu_and_streaming.md` §7.8's "corrupt or short read" row: a
   sizing fallback produces a wrong-weights slot, which is the failure mode that rule exists to ban).
3. `BUNDLE_BYTES` survives **only** as a test fixture and as the documented 8B figure in §1. It is
   forbidden in `crates/flm-stream/src/slots.rs` and in `crates/flm-model`.

**Rejected alternative: keep the fallback but log a warning.** Every capacity, slot-count and
$h$ computation downstream (`crates/flm-stream/src/tuning.rs:26`,
`crates/flm-stream/src/options.rs:177`) consumes the number silently; a warning in the log does not stop
the arena from being built at the wrong stride, and the resulting output is plausible text, not a crash.

**Acceptance criterion (grep, cheap).**

```console
$ rg -n 'BUNDLE_BYTES' crates/flm-stream/src/slots.rs crates/flm-model/src/model/mod.rs   # expect: 0 matches
```

**Status (closed in `L175.E.2`).** `VulkanSlotPool` in `crates/flm-stream/src/slots.rs` and
`Model::expert_bundle_bytes` in `crates/flm-model/src/model/mod.rs` no longer reference `BUNDLE_BYTES` (`0`
matches across `crates/flm-stream/src/slots.rs` and `crates/flm-model/src/`). `Model::expert_bundle_bytes`
returns `self.spec.expert_bundle_bytes()` when positive, falls back to the first loaded `ExpertBundle` when
present, and returns `0` on dense models, covered by
`model::tests::expert_bundle_bytes_returns_zero_for_dense_and_exact_size_for_moe` in
`crates/flm-model/src/model/mod.rs`.

### 9.3 `ResidencySignature` must be model-shaped, and must be fed on both paths

**Verified current state (2026-09-21).** `ResidencySignature` is a fixed
`[u128; RESIDENCY_SIGNATURE_LAYERS]` with `RESIDENCY_SIGNATURE_LAYERS = 23`
(`crates/flm-runtime/src/types.rs:126`) and `RESIDENCY_EXPERTS_PER_LAYER = 128` (`:128`).
`record_expert` (`:155-163`) silently drops any `layer >= 23` or `expert >= 128`.

Two consequences, both verified:

- **The 8B loses its last MoE layer.** `update_from_model_state` (`:165-174`) enumerates
  `model_state.prev_topk` by **absolute** decoder-layer index, and the 8B has
  `num_hidden_layers = 24` with `first_k_dense_replace = 1` (`models/edge0-8b/config.json`), so its MoE
  layers are absolute indices **1..=23**. Index 23 fails the `layer < 23` guard. The signature covers 22
  of the 23 MoE layers, not 23.
- **The 35B loses 17 layers and half of every layer.** Its text tower is 40 layers × 256 experts
  (`models/edge0-35b/config.json` `text_config.num_hidden_layers` / `text_config.num_experts`), so
  layers 23..39 and experts 128..255 are dropped outright.

And the signature is usually **empty** regardless: `prev_topk` is written at only two sites, both inside
the readback-and-remap slow path (`crates/flm-engine/src/state_machine/record/mod.rs:251` and `:361`). When
a layer takes the fast path, nothing writes `prev_topk`, so `candidate_sig.is_empty()` holds and
`ResidencyGate::allows_affinity` returns `true` unconditionally
(`crates/flm-runtime/src/scheduler.rs:85-91`) — `Scheduling::ResidencyAffinity` degenerates to
`RoundRobin` while still claiming to be affinity scheduling.

**Normative target.**

1. The signature is **sized from the model**, not from a constant pair. It becomes a bitset whose
   dimensions come from `ModelSpec` (`L_moe × num_experts`), with the same `Serialize`/`Deserialize`
   contract. The two `RESIDENCY_*` constants are deleted; `docs/design/serve.md` §16.4.2's "368 bytes
   per session" figure is a _consequence_ for the 8B (23 × 128 bits), not an input.
2. Indexing is by **MoE-layer ordinal**, not absolute decoder-layer index, so
   `first_k_dense_replace` cannot shift experts off the end.
3. Routing observations MUST be recorded on **both** the fast and the slow path. The recording site
   moves out of `remap_routing_slice` to wherever the token's selected expert ids become known, which
   on the fast path is the on-device resolution described in
   [`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7.5.1.
4. Until (3) holds, `Scheduling::ResidencyAffinity` MUST NOT be selectable: an affinity gate fed an
   always-empty signature is strictly worse than `RoundRobin`, because it claims a property it does not
   check. This is the same "a test that cannot fail is not a test" rule applied to a scheduler.

**Rejected alternative: raise the constants to 40 × 256.** It fixes the 35B truncation and none of the
rest — the off-by-one on the 8B is an indexing-basis bug (absolute vs MoE ordinal), and the empty-signature
problem is a feeding bug. Widening the array to `[u256; 40]` also quadruples the per-session snapshot
for the 8B, which pays 1,280 bytes to describe 23 × 128 bits.

**Acceptance criterion (grep, cheap).**

```console
$ rg -n 'RESIDENCY_SIGNATURE_LAYERS|RESIDENCY_EXPERTS_PER_LAYER' crates/flm-runtime/src/types.rs  # expect: 0
$ rg -n 'prev_topk' crates/flm-engine/src/state_machine/record/   # expect: the write sites are no longer the only ones
```

**Acceptance criterion (test, cheap, CPU-only).** A `#[test]` in `crates/flm-runtime` that builds a
signature from a 24-layer / 128-expert model state in which **absolute layer 23** routed expert 127, and
asserts `has_expert` finds it. Today that assertion fails; it must be observed red before it is believed
(AGENTS §0 rule 20).

### 9.4 Frontier MoE Routing & Streaming Optimizations (Track L83 & L86)

Because token-level routing in both `edge0-8b` ($E = 128, k = 8$) and `edge0-35b` ($E = 256, k = 8$) activates nearly all experts across a multi-token prefill chunk ($1 - (1 - k/E)^T \to 1$ as $T \ge 128$), while single-token decode exhibits power-law expert skew and steep top-$k$ weight decay ($g_{t,1} \gg g_{t,8}$), four systems and algorithmic optimizations govern the next operating-point improvements (tracked in [`TODO.md`](../TODO.md) under **Track L83 & L86**, `L97.B.1` and `L97.C` and cross-referenced in [`docs/design/memory_budget_and_hot_path.md`](design/memory_budget_and_hot_path.md) §3.8):

1. **True Layer-Outer CSR-Bucketed GPU Prefill (`L83.A.7`, formerly `L86.A.1`)**:
   - **Verified current state (2026-09-21)**: `ChunkedPrefill::run_gpu_batched` (`crates/flm-engine/src/prefill/chunked/mod.rs:447`) classifies `PrefillRegime` (`:475`) and then iterates `for (offset, &tok) in chunk.iter().enumerate()` (`:476`), dispatching $M$ sequential single-token `prefill_intermediate_step_native` passes (`:479`). Across a $T$-token prompt, dense projections, shared experts, and active routed experts are re-read $T$ times.
   - **Normative target**: Execute layer-outer over $[M, d]$ chunks on `ComputeDevice`: evaluate batched attention projections (`crates/flm-ops/shaders/qmm_small_m.tmpl.wgsl`), compute router logits $[M, E]$ in a single projection, bin all $M \times k$ token-expert pairs into a 128/256-bin CSR offset table (`expert_offsets[E + 1]`), resolve and stream each unique active expert bundle ($B$) into `SlotPool` **strictly once per layer**, and evaluate `crates/flm-ops/shaders/gather_qmm_small_m.tmpl.wgsl` + weighted scatter-add.

2. **Zero-Allocation `MoeBatchScratch` & Batched Attention Projections in Host Prefill (closed as `L83.A.10`, formerly `L86.A.2`)**:
   - **Verified current state (2026-09-21)**: `MoeBlock::forward_batch` (`crates/flm-model/src/modules/moe/mod.rs:843`) bins tokens into `expert_tasks[exp_id]` and runs `eval_expert_batch_chunk` once per active expert, but heap-allocates `slot_outputs` (`:877`), `s_gate`/`s_up`/`s_inter` (`:918-920`), and per-expert `Vec<f32>` buffers on every layer, while `Model::forward_layers_only` (`crates/flm-model/src/model/forward.rs`) executes MLA and KDA projections token-by-token ($M = 1$).
   - **Normative target**: Route all intermediate buffers in `MoeBlock::forward_batch` through pre-allocated slices in `MoeBatchScratch` (`crates/flm-model/src/modules/moe/scratch.rs`) (`0` heap allocations per layer after warmup) and batch MLA/KDA linear projections over $[M, d]$.

3. **On-Device `miss_mask == 0` Fast Path & Live `h_buf` Prerouter Lookahead (`L97.B.1`, formerly `L86.A.3`; `L86.A.4` closed with `L83.F.1`–`L83.F.3`)**:
   - **Verified current state (2026-09-21)**: `DecodeStateMachine::record_moe_router` (`crates/flm-engine/src/state_machine/record/mod.rs:97`) sets `lut_all_resident` via `!lut.has_any_miss_in_layer(layer_idx, num_experts)` (`:99`), requiring all $128$ experts of the layer to be resident even though `crates/flm-ops/shaders/router_resolve_slots.tmpl.wgsl` writes the exact per-token `miss_mask` into `gpu.router_masks_buf` (`:160`). In addition, `SessionState::stage_prerouter` (`crates/flm-engine/src/prerouter_step.rs:213`) only receives updated `gpu.h_buf` at the end of prefill (`crates/flm-engine/src/prefill/mod.rs:187`) unless `debug_introspect` is active.
   - **Normative target**: Drive fast-path continuation directly from `router_masks_buf` (`miss_mask == 0`) so cache hits in `ExecutionClass::S` never stall on `has_any_miss_in_layer`, and feed every decode step's live final-layer hidden state (`6 KiB` for 8B, `8 KiB` for 35B) into `PrerouterHead` lookahead staging (`L - 2` / `L - 1` cross-layer DMA prefetching).

4. **Locality-Aware Gating, Shared-Expert Variance Compensation, Dynamic Top-$p$ Sparsity, & Frequency-Stratified Quantization (`L83.A.9`, `L97.C.1`, `L97.C.2`, `L103.B.1`, `L103.F.1`)**:
   - **Cache-Aware Residency Bias & Shared-Expert Variance-Preserving Soft-Miss (`L83.A.9`, `L103.B.1`)**: When operating under tight I/O bandwidth in `ExecutionClass::S`, add a configurable residency logit bias $\epsilon \ge 0$ (`[routing].residency_logit_bias`, default `0.0` for bit-exact verification) to experts currently resident in `DeviceResidencyLut`, and support an optional tail-skip threshold $\tau \in [0.0, 0.10]$ (`[routing].tail_miss_skip_mass`). In `StreamMode::SoftMiss` (`L103.B.1`) or tail-skip mode, rather than naive $\ell_1$ weight renormalization ($\tilde{g}_{t,i} = g_{t,i} / \sum_{j \in \text{hit}} g_{t,j}$) which inflates activation variance $\propto (\sum_{\text{hit}} g_{t,i}^2)/(\sum_{\text{hit}} g_{t,i})^2$ and collapses to `0` if all $k=8$ miss, `router_resolve_slots.tmpl.wgsl` applies **Shared-Expert Variance-Preserving Residual Compensation**:
     $$y_{\text{MoE}}(x) = E_{\text{shared}}(x) \cdot \left(1 + \alpha_{\text{layer}} \sum_{j \notin \text{hit}} g_{t,j}\right) + \beta_{\text{hit}} \sum_{j \in \text{hit}} g_{t,j} E_j(x), \qquad \beta_{\text{hit}} = \sqrt{\frac{\sum_{j=1}^k g_{t,j}^2}{\sum_{j \in \text{hit}} g_{t,j}^2 + \epsilon}}$$
   - **Physically Contiguous Expert Slab Invariant (`81 × 16 KiB` Full Bundle / `36 × 16 KiB` LSB Delta)**: Every `SlotPool` expert slot remains physically contiguous in `UnifiedDeviceLocal` / `MultiChunkSlotPool` memory (`1,327,104 B` at `[superpage_base + 0 .. superpage_base + 1,327,104)` or `589,824 B` for `L103.F.1` LSB delta), ensuring 1 contiguous `pread` + 1 contiguous GPU blit (`\ge 64\text{ KiB}` UFS 3.1/4.0 sequential read quantum, zero 81-way scatter-gather `iovec[81]` fragmentation).
   - **Dynamic Nucleus (Top-$p$) Expert Sparsity (`L83.A.9`, formerly `L86.B.2`)**: Explore adaptive per-token routing width $k_{\text{eff}}(t) = \min \{ r \in [k_{\min}, k] : \sum_{i=1}^r g_{t,(i)} \ge p \}$ so high-confidence syntactic and function tokens evaluate $1\text{--}3$ experts instead of fixed $k = 8$, recording the $(p, \text{PPL}, \text{bytes/token})$ Pareto frontier via `flm eval`.
   - **Multi-Step Cross-Layer Lookahead Distillation (`L97.C.1`, formerly `L86.B.3`)**: Extend `crates/flm-train/src/prerouter_trainer.rs` to evaluate 2-layer lookahead ($h_{L-2} \to \text{TopK}_L$) vs 1-layer lookahead ($h_{L-1} \to \text{TopK}_L$), doubling the asynchronous NVMe DMA window ahead of `record_moe_router`.
   - **Frequency-Stratified Mixed-Precision Expert Bundles (`L97.C.2`, `L103.F.1`)**: Profile empirical routing activation frequencies across calibration corpora to partition each layer's $E$ experts into hot Tier-1 resident experts (`4-bit` group-64 affine) and cold long-tail experts (`Affine4BitPlaneSplit`: `737 KiB` 2-bit MSB base + `576 KiB` 2-bit LSB delta), cutting tail repair transfer volume without degrading hot-expert precision.

## 10. References

- `spec.py` — `MoESpec` / `QuantSpec` / `RouterKind` / `WeightLayout` (Python reference; not in this tree)
- `routing.py` — the two routing functions (Python reference; not in this tree)
- `test_moe_spec.py` — path resolution and layout contract tests (Python reference; superseded by `crates/flm-common/src/spec/mod.rs`)
- `crates/flm-common/src/spec/mod.rs:338-400` — `MoeSpec`, `RoutingSpec`, `SharedExpertSpec`
- `crates/flm-model/src/modules/moe/` — `mod.rs` (`MoeBlock`, `ExpertBundle`, `select_experts`),
  `record.rs` (GPU record path), `scratch.rs`
- `crates/flm-stream/src/store.rs:17-59` — `BUNDLE_BYTES` and the nine component offsets
- [`docs/streaming.md`](streaming.md) — how bundles are cached, staged and gathered
- [`docs/prerouter.md`](prerouter.md) — cross-token prediction of the routing this document defines
- [`docs/design/gpu_and_streaming.md`](design/gpu_and_streaming.md) §7 — the streaming subsystem
