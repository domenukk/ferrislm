# The Target Model

## 2. The target model — measured, not assumed

Everything below was read directly out of `models/edge0-8b/` (`config.json` + safetensors headers).

### These numbers are the contract for the implementation

### 2.1 Topology

| Property          | Value                                                                                                                        |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Architecture      | `BailingMoeV3ForCausalLM` (Ling 3.0 "bailing" hybrid)                                                                        |
| Layers            | 24                                                                                                                           |
| Hidden size       | 1536                                                                                                                         |
| Vocab             | 157 184 (untied `lm_head`)                                                                                                   |
| RMS norm eps      | 1e-6                                                                                                                         |
| Layer 0           | **dense MLP** (`first_k_dense_replace = 1`), intermediate 4608                                                               |
| Layers 1–23       | **MoE**: 128 routed experts, top-8, `moe_intermediate_size` 512, **1 shared expert** (512)                                   |
| Attention pattern | `layer_group_size = 4` → layers **3, 7, 11, 15, 19, 23** = MLA (6 layers); all others = **KDA** linear attention (18 layers) |
| Quantization      | 4-bit **affine**, `group_size = 64` (MLX format)                                                                             |
| Total checkpoint  | 1196 tensors, 4.63 GB (4.31 GiB)                                                                                             |

### 2.2 Attention — two families

**MLA (Multi-head Latent Attention), 6 layers.** Softmax attention with a compressed KV cache.

| Tensor               | Shape         | Note                                                                       |
| -------------------- | ------------- | -------------------------------------------------------------------------- |
| `q_a_proj`           | 256 × 1536    | q LoRA rank 256                                                            |
| `q_a_layernorm`      | 256           | RMSNorm                                                                    |
| `q_b_proj`           | 3072 × 256    | 16 heads × `qk_head_dim` 192                                               |
| `kv_a_proj_with_mqa` | 576 × 1536    | 512 latent + 64 rope                                                       |
| `kv_a_layernorm`     | 512           | RMSNorm over the latent                                                    |
| `kv_b_proj`          | 4096 × 512    | 16 × (`qk_nope_head_dim` 128 + `v_head_dim` 128)                           |
| `g_proj`             | **16** × 1536 | head-wise output gate (`gated_attention_proj_granularity_type: head_wise`) |
| `dense`              | 1536 × 2048   | output projection                                                          |

RoPE: `rope_theta = 6e6`, `rope_interleave = true`, `partial_rotary_factor = 0.5`, `rotary_dim = 64`,
`use_qk_norm = true`, `use_mla_nope = false`. The MLX reference hand-rolls an interleaved RoPE
(`freqs = 1/θ^(arange(0,D,2)/D)`, interleave via `reshape(…,D/2,2).transpose(-1,-2)`) because `mx.fast.rope`'s
`offset` is a single absolute position; we implement the same formula directly.

Attention core: `scale = 192^-0.5` over `qk_head_dim = 192`, causal mask, then a **head-wise output gate**
`out = out · sigmoid(g_proj(x))` before `dense`.

> [!TIP]
> **Design improvement over the MLX reference.** The vendored MLX implementation caches the _expanded_
> per-head keys `[16, L, 192]` and values `[16, L, 128]` — 5120 floats per token per layer. Caching the
> **compressed latent** instead (`kv_latent` 512 + `k_pe` 64 = 576 floats) and re-expanding through `kv_b_proj`
> at use time is **8.9× smaller** and is the entire point of MLA. We do the latter. The memory table in §2.7
> assumes the latent cache.
>
> **Decode goes one step further — see §6.9.** "Re-expanding at use time" describes the _prefill_ path. At
> decode (`M = 1`) we never materialise the expanded keys or values at all: `kv_b_proj` is reassociated into
> the query and output projections, so the latent is consumed in place. §6.9 is the normative decode
> algorithm; this paragraph describes only the cache _layout_, which both paths share.

**KDA (Kimi Delta Attention), 18 layers.** Gated-delta _linear_ attention — **no KV cache**, a fixed-size
recurrent state instead.

| Tensor                             | Shape         | Note                                                |
| ---------------------------------- | ------------- | --------------------------------------------------- |
| `q_proj`, `k_proj`, `v_proj`       | 2048 × 1536   | 16 heads × 128                                      |
| `q_conv1d`, `k_conv1d`, `v_conv1d` | 2048 × 1 × 4  | causal depthwise short conv, **SiLU** activation    |
| `f_proj`                           | 2048 × 1536   | forget/decay gate (`no_kda_lora = true`)            |
| `b_proj`                           | **16** × 1536 | per-head β (delta-rule write strength), `sigmoid`   |
| `A_log`                            | 16            | per-head log decay rate (fp32 semantics)            |
| `dt_bias`                          | 2048          | per-channel Δt bias                                 |
| `g_proj`                           | 2048 × 1536   | output gate                                         |
| `o_norm`                           | 128           | `FusedRMSNormGated(head_dim, activation='sigmoid')` |
| `o_proj`                           | 1536 × 2048   | output projection                                   |

**KDA gating — exact formulas** (`kda_safe_gate = true` branch):

```text
q, k     = conv1d_silu(q_proj(x)), conv1d_silu(k_proj(x))       # depthwise causal, k=4
v        = conv1d_silu(v_proj(x))
q        = 128^-0.5 · q / (‖q‖₂ + 1e-6)                          # f32, per head_dim
k        =            k / (‖k‖₂ + 1e-6)                          # f32, per head_dim
f        = f_proj(x)                        → [B,T,16,128]
g_log    = lower_bound · sigmoid( exp(A_log) · (f + dt_bias) )   # safe gate, lower_bound = -5
           # non-safe branch would be:  -exp(A_log) · softplus(f + dt_bias)
beta     = sigmoid( f32(b_proj(x)) )        → [B,T,16]
out, S   = gated_delta_rule(q, k, v, exp(g_log), beta, S)
out      = rmsnorm(out) · sigmoid(g_proj(x))                     # o_norm, over head_dim
y        = o_proj(out)
```

Recurrent state `S` is `[B, H, D_v, D_k] = [1, 16, 128, 128]` **f32**. The short-conv state is the last
`kernel_size − 1 = 3` frames. The checkpoint stores conv weights as `[C, 1, 4]` and the MLX loader transposes
them to `[C, 4, 1]` — our loader must pick one convention and test it.

References:
[`BailingMoeV3KimiDeltaAttention`](../../models/edge0-8b/modeling_bailing_moe_v3.py#L1432-L1638)
(HF/PyTorch, delegates to external `fla` Triton kernels) and the ported Rust implementation
[`KdaAttention`](../../crates/flm-model/src/modules/kda/mod.rs) (`forward`, scalar CPU reference; the GPU
recording path is `crates/flm-model/src/modules/kda/record/mod.rs`). The self-contained MLX reference `BailingKDA`
lived in the retired Python package (`backends/mlx/_impl/bailing_hybrid.py`, git revision `1ec70923`) and is no
longer in this tree.

> [!IMPORTANT]
> KDA remains the largest reimplementation risk: it is the only block with a genuinely novel recurrence, and
> the delta-rule update itself (`gated_delta_ops`) still has to be transcribed carefully. The mitigation is
> unchanged — scalar CPU reference first, pinned against the MLX implementation on real weights, _then_ WGSL.

### 2.3 MoE block

```text
router logits = gate.weight @ x                    # [128, 1536] bf16, fp32 router math
inds, w       = sigmoid_group_topk(logits, ...)    # see §2.4
y             = Σ_i w_i · expert_{inds_i}(x) + shared_expert(x)
expert(x)     = down( silu(gate(x)) * up(x) )
```

Per-layer expert tensors (stacked over the expert axis):

| Tensor                                 | dtype | Shape           | Bytes / layer        |
| -------------------------------------- | ----- | --------------- | -------------------- |
| `experts.gate_proj.weight`             | U32   | [128, 512, 192] | 50.3 MB              |
| `experts.gate_proj.scales` / `.biases` | BF16  | [128, 512, 24]  | 3.15 MB each         |
| `experts.up_proj.*`                    |       | same as gate    | 56.6 MB              |
| `experts.down_proj.weight`             | U32   | [128, 1536, 64] | 50.3 MB              |
| `experts.down_proj.scales` / `.biases` | BF16  | [128, 1536, 8]  | 3.15 MB each         |
| **total**                              |       |                 | **≈ 170 MB / layer** |

**One expert bundle = 9 byte-ranges = 1 327 104 B ≈ 1.266 MiB.** This is the atomic unit of streaming.

Routed expert weights across all 23 MoE layers: **≈ 3.9 GB of the 4.63 GB checkpoint.**
Everything else — embeddings, `lm_head`, attention, shared experts, norms, layer 0 — is **≈ 0.6 GB** and stays resident.

### 2.4 Routing — `sigmoid_group` (DeepSeek-V3 / Bailing law)

`score_function: sigmoid`, `topk_method: noaux_tc`, `n_group = 8`, `topk_group = 4`,
`routed_scaling_factor = 2.5`, `norm_topk_prob = true`, `moe_router_enable_expert_bias = true`.

```text
scores  = sigmoid(f32(logits))                     # [128]
select  = scores + gate.expert_bias                # bias affects SELECTION only
groups  = reshape(select, [8, 16])
gscore  = sum(top2(groups, axis=-1))               # group score = sum of its top-2
keep    = top-4 groups by gscore; others → -inf
inds    = top-8 of select
w       = take(scores, inds)                       # WEIGHTS use raw sigmoid, NO bias
w       = w / (sum(w) + 1e-20)                     # norm_topk_prob
w       = w * 2.5                                  # routed_scaling_factor
```

Implemented by [`MoeBlock::select_experts`](../../crates/flm-model/src/modules/moe/mod.rs) (`route_topk_into` in the same
file); the retired Python reference was `group_select_from_logits` in `moe/routing.py` (git revision `1ec70923`).
The bias-in-selection / no-bias-in-weights split is the classic bug source — it gets its own unit test.

### 2.5 Prerouter (`prerouter_edge0_8b.safetensors`)

16 heads, owners **layers 7…22**, fp16, 38.8 MB.

| Tensor                          | Shape          |
| ------------------------------- | -------------- |
| `layers.{N}.fc1.weight`         | 512 × **1792** |
| `layers.{N}.fc2.weight`         | 128 × 512      |
| `layers.{N}.linear_init.weight` | 128 × **1792** |

`1792 = hidden 1536 + 2 × 128 experts`. Feature vector and head math
([`PrerouterHead::build_features` / `forward`](../../crates/flm-model/src/modules/prerouter.rs); the retired Python
reference was `prerouter/heads.py`, git revision `1ec70923`):

```text
feats  = concat[ h , onehot(topk_this_token) , onehot(topk_prev_token) ]   # [1792]
logits = linear_init(feats) + fc2( gelu_erf( fc1(feats) ) )                # [128]
```

`gelu_erf(x) = 0.5·x·(1 + erf(x/√2))` — the _exact_ erf GELU, not the tanh approximation.

**Double shift:** head owned by layer _N_, evaluated at token _t_ on layer _N_'s MoE input, predicts
**layer _N+1_'s** routing, and is consumed at token **_t+1_**. That two-step lead is what buys the
prefetch window. Owners **7…22** ⇒ consumers **8…23**.

**What the head hands over.** The stager does _not_ pass expert indices to the consumer — it stores the
**raw predicted logits**, and the consuming MoE block re-runs `sigmoid_group` selection on them
**without `expert_bias`** (the bias is only applied by the _true_ router). The predicted index set is
extracted separately, on the host, purely to drive prefetch. Both consumers of the same logits must agree,
so this is one function called twice, not two code paths.

Per step, all 16 heads are evaluated in **one batched call** (`stack → select → one eval → one `tolist``),
giving one host sync for the **prerouter-predicted** layers rather than one per layer. This does not remove
the per-layer sync for the unpredicted layers 1..7, which have no prediction to batch and must still drive
on-demand residency from their own router output — see §6.7.7 and §6.8.8.

> [!TIP]
> **Why exact prediction rather than read amplification?** A common prefetch strategy is to fetch a
> wider "plausible" set (say top-16 instead of top-8) so a cache hit is guaranteed and you never stall.
> Two reasons not to here, in order of force:
>
> 1. **Memory, not bandwidth, is the binding constraint.** A wider predicted set must be _resident
>    simultaneously_, so it scales the slot pool directly: 64 slots × 1.266 MiB = 81 MB becomes ~162 MB
>    for 2× amplification. Against a 1.1 GB total budget (§2.7) that is a large fraction spent to avoid
>    an occasional stall the repair path (§7.6) already handles.
> 2. **Cold-path bandwidth on mobile is genuinely tight.** Per §2.8 a cold, no-cache token reads
>    23 × 8 × 1.266 MiB = 233 MiB; at ~2 GB/s that is 117 ms ⇒ **8.5 tok/s**. Doubling the fetched set
>    doubles that to ~466 MiB and halves the cold ceiling. Mobile storage does not rescue this: iPhone
>    NVMe sustains roughly 2–3 GB/s and UFS 4.0 roughly 4.2 GB/s.
>
> Note both figures describe the **cold** path. In steady state the cross-layer LRU absorbs most
> re-reads (§2.8, point 2), so actual bytes/token are far lower — which is precisely why amplification
> buys little: it spends permanent memory to avoid a rare event.

> [!NOTE]
> **Resolved:** the base checkpoint also ships `mlp.pregate.*` heads (layers 1–22, `fc1` 1024×1792 for layers
> 1–4 and 512×1792 for 5–22, ≈96 MB). These are **dead weight** — the module is named `prerouter`, not
> `pregate`, so with `strict=False` loading they never bind, and the installer overwrites the head weights
> from the adapter file regardless. `config.json` confirms with `pregate_inference: false`.
> **Use the adapter file. Skip the baked tensors entirely** (and save the 96 MB).

> [!WARNING]
> **`feature_topk` conflict, unresolved.** `PrerouterSpec` declares `"executed"` for the 8b tier, but the
> vendored ling block reads it from the `PREROUTER_FEATURE_TOPK` environment variable whose default is
> `"teacher"` — and the env default wins. "executed" = the top-k the block actually routed to; "teacher" = the
> top-k recomputed from the original gate. This changes the one-hot half of the feature vector and therefore
> the predictions. Must be settled empirically against the reference (TODO.md).

### 2.6 LoRA (`lora_edge0_8b.safetensors`)

r = 16, α = 32 → **scale 2.0**, fp16, 306 tensors, 16.4 MB.

- `lora_A`: [16, in], `lora_B`: [out, 16] → `Δy = (B @ (A @ x)) · 2.0`
- Applied to **attention projections and the layer-0 dense MLP only** — _never_ to routed experts.
  That is what makes streaming and LoRA compose: the streamed 3.9 GB is untouched, read-only, shareable.
- Covered projections: `q/k/v/o/f/b/g_proj` (KDA), `q_b/kv_b/dense` (MLA), `gate/up/down_proj` (layer 0).

### 2.7 Memory budget target (edge0-8b, 4k context)

| Item                                                                | Size                    |
| ------------------------------------------------------------------- | ----------------------- |
| Resident non-expert weights (dequant-on-load where needed)          | ~600 MB                 |
| Embeddings + `lm_head` (kept 4-bit, dequantised per-row on the fly) | included above (241 MB) |
| Expert LRU, 64 slots × 1.266 MiB                                    | 81 MB                   |
| KDA recurrent state: 18 × 16 × 128 × 128 × f32                      | 19 MB                   |
| KDA conv state: 18 × 3 × 2048 × 3 × f32                             | 1.3 MB                  |
| MLA KV latent cache: 6 × 4096 × 576 × f32                           | 57 MB                   |
| Activations, staging ring, scratch                                  | ~100 MB                 |
| **Peak**                                                            | **≈ 0.86 GB**           |

Matches the Python engine's ~1.0 GB reference budget. **Historical note (`L13.1` & `L71.A` closed):** on 2026-09-13 peak RSS reached `4,203 MB` because `QuantLinear` copied checkpoint weights into owned host `Vec`s. That copy was eliminated in `L13.1` via zero-copy `mmap` (`ByteSource`) and in `L71.A` via `DirectIoReader` (`F_NOCACHE`/`O_DIRECT` into `SlotPool` with `rss_file_delta_bytes <= 64 KiB`), governed at runtime by the unified `MemoryBudget` planner (`docs/design/memory_budget_and_hot_path.md` §1.2).

### 2.7.1 Three-Tier Adaptive Memory Architecture (Mobile vs 12–16 GB Devices)

While the reference 1.1 GB memory budget serves as a strict hard ceiling for CI test suites and low-RAM devices,
production inference devices (such as Apple Silicon Macs and modern mobile flagships) carry 12–16+ GB of unified memory.
ferrisLM implements an **adaptive residency model** that auto-sizes the GPU slot pool based on available RAM:

- **Tier 1: Full Unified Residency (12–16+ GB RAM)**
  - Auto-allocates `num_slots = TOTAL_EXPERTS` (2,944 on 8B, ~3.73 GB). Total resident footprint: ~4.5 GB.
  - **Zero SSD/host IO (0 MB/s)**, **100% cache hit rate**, zero prefetch stalls.
  - Decode throughput operates purely at the hardware memory bus roofline.
- **Tier 2: High-Residency Dynamic Streaming (6–8 GB RAM)**
  - Auto-allocates 1,024–2,048 slots (~1.3–2.6 GB). Total resident footprint: ~2.1–3.4 GB.
  - Cache hit rate > 98%, cutting cold IO traffic by over 90%.
- **Tier 3: Strictly Bounded Mobile/Test Tier (< 2 GB Available / CI Tests)**
  - Defaults to 256 slots (~324 MB) or 64 slots, strictly bounded under the 1.1 GB ceiling.
  - Driven by the speculative lookahead prerouter prefetching into the LRU pool on background IO threads.
- **Explicit Override:** Supplying `--slots <N>` on the CLI or via API overrides auto-detection.

### 2.8 The streaming arithmetic that motivates everything

Cold decode, no cache: 23 MoE layers × 8 experts × 1.266 MiB = **233 MiB of reads per token**.
At 2 GB/s that is 117 ms/token ⇒ 8.5 tok/s, and that is _only if reads are perfectly overlapped_.

Therefore the engine must, in order of impact:

1. **Overlap** reads with compute (prerouter gives a full token of lead time).
2. **Cache** — routing is heavy-tailed; a 64–256 entry cross-layer LRU removes most re-reads.
3. **Rely on the OS page cache** — the 3.9 GB expert region is read-mostly; on a 16 GB machine most of it
   becomes resident after a warmup pass, turning "SSD read" into "memcpy".

### 2.9 Behavioural traps — hard-won knowledge from the reference

Each of these is a real bug the Python implementation hit. None is discoverable from the config; all produce
_plausible-looking but wrong_ output. **Every one gets a named test.**

| #       | Trap                                                                                                                                                                                                                                                | Requirement                                                                                                                                  |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **T1**  | **Hidden-state clipping.** The 8b engine forces `LING_HIDDEN_CLIP = 1000` and applies `h = where(isnan(h), 0, clamp(h, -1000, 1000))` **after every layer**. Without it a NaN appears and the model collapses into an endless `'!'` (token 0) loop. | Implement as a mandatory post-layer guard, with a counter so we know when it fires. A guard that fires constantly means a real bug upstream. |
| **T2**  | **First generated token must be greedy.** `first_token_greedy = true`. Sampling the first token after the think-opener derails generation.                                                                                                          | Separate code path; on by default.                                                                                                           |
| **T3**  | **The shared expert is _ungated_ in the ling family** — `out = routed·w + shared(x)`, no sigmoid gate (Qwen gates it).                                                                                                                              | Do not copy a gate in from the other tier.                                                                                                   |
| **T4**  | **Bundle order is up-first**: `(up_proj, gate_proj, down_proj)`, matching `swiglu(up, gate) = silu(gate)·up`. A gate/up swap moves relative-L2 from ≈0.2 % to ≈100 %.                                                                               | Assert order in a test with the exact rel-L2 signature.                                                                                      |
| **T5**  | **Group masking broadcasts.** Dropping a group writes `-inf` once with a trailing size-1 index dim, masking the _entire_ group by broadcast. And `topk_group == n_group` ⇒ skip the drop entirely (a `kth = -1` partition would fault).             | Both branches tested.                                                                                                                        |
| **T6**  | **Routing weights use raw sigmoid, selection uses sigmoid + bias.**                                                                                                                                                                                 | Its own unit test.                                                                                                                           |
| **T7**  | **The `1e-20` epsilon** in weight normalisation goes in the _denominator_, not added to the weights.                                                                                                                                                |                                                                                                                                              |
| **T8**  | **Overflow slot must be a real allocated zero row.** The Python hot path indexes one past the end of the stack and relies on GPU index clamping, then repairs it with a scatter-add. Do not replicate; allocate slot `n` as genuine zeros.          |                                                                                                                                              |
| **T9**  | **Prerouter must be staged at the end of prefill, not just at step boundaries.** Omitting it shifts the whole prediction chain by one token (observed: `[23982, 2862, …]` instead of `[23982, 4264, …]`).                                           |                                                                                                                                              |
| **T10** | **The router `mlp.gate.weight` is plain BF16**, not quantised, despite everything around it being 4-bit.                                                                                                                                            | Loader must not assume.                                                                                                                      |
| **T11** | **`lm_head` is applied to the last position only** (`h[0, -1]`), not the whole sequence. A 157 184-wide projection over every prefill token is pure waste.                                                                                          |                                                                                                                                              |
| **T12** | **`config.json` says `use_cache: false`** — ignore it, it is a training artefact.                                                                                                                                                                   |                                                                                                                                              |

### 2.10 Reference defaults that disagree with each other

`generation_config.json` says `temperature 1.0, top_p 0.95, top_k 20`; the Python `GenerationConfig` defaults
to `temperature 0.7, top_p 0.95, top_k 64, repetition_penalty 1.0, max_new_tokens 512`. We follow
`generation_config.json` as the model-declared default and let the CLI override, but the discrepancy is worth
knowing when comparing outputs. Prefill chunk size in the reference is 2048.

### 2.11 The scaling contract — one engine, from a 4 GB phone to a 64 GB workstation

> [!IMPORTANT]
> **This section is the load-bearing constraint on every other section.** ferrisLM's reason to exist is running
> a large MoE on a device that cannot hold it (_the full model
> lives in storage; only the weights needed for each step are in active memory_). Scaling **up** to large
> machines is welcome, but it is only allowed **if it costs the phone nothing** — not a branch in the decode
> loop, not a resident byte, not a second code path to maintain.

### 2.11.1 The three rules

1. **Capability is queried, never assumed, and never a `cfg!`.** Every scaling decision reads a value that was
   measured or queried on the device at startup. There is no `#[cfg(target_os = "ios")]` in the engine.
2. **Policy changes residency and latency; it never changes logits.** Running with 64 slots on a phone and
   2,944 slots on a Mac must produce **the same tokens**. The only exceptions are the explicitly-declared,
   opt-in speed modes (`replace` routing in §7.6), which are off by default and named in the output banner.
3. **Scaling adds policy _values_, never execution _paths_.** §7.4 reduced four paths to two, and the count
   does not go up. A new device class is a new row in a table, and a reviewer rejects any change that makes it
   an `if`.

### 2.11.2 `DeviceProfile` → `ExecutionPolicy` is a pure function

The entire scaling story is one total, side-effect-free function. That is what makes it testable without
hardware, and it is why the phone and the workstation cannot drift apart:

```rust
/// Everything the engine is allowed to know about the machine. Queried once at startup.
pub struct DeviceProfile {
    pub memory:    MemoryProfile,   // VK_EXT_memory_budget + host physical RAM + OS pressure signal
    pub storage:   StorageProfile,  // measured sequential MB/s and random-read latency (§7.1)
    pub compute:   ComputeProfile,  // subgroup size, subgroup arithmetic, f16 storage, coop-matrix
    pub limits:    DeviceLimits,    // maxStorageBufferRange, maxComputeWorkGroupInvocations, …
    pub thermal:   ThermalProfile,  // sustained vs burst power envelope (§7.8)
}

/// Every knob the engine may turn. Derived only from `DeviceProfile` + `ModelSpec` + `SessionShape`.
pub struct ExecutionPolicy {
    pub residency:   ResidencyPolicy,   // §14.8 — Resident | StreamedExperts(StreamOptions)
    pub slots:       SlotCapacity,      // §7.2 — auto-detected, or Explicit(n)
    pub kv_pages:    PageBudget,        // §7.7 — paged KV, sized from context and session count
    pub attention:   MlaForm,           // §6.9 — Absorbed | Standard, chosen by query count
    pub speculation: SpeculationPolicy, // §6.10 — Off | Draft { max_k, admission }
    pub quant:       QuantPolicy,       // §6.11 — weight scheme + KV cache precision
    pub scheduling:  Scheduling,        // §16.4 — Exclusive | RoundRobin
}

pub fn plan(profile: &DeviceProfile, model: &ModelSpec, shape: &SessionShape) -> ExecutionPolicy;
```

> [!NOTE]
> **`plan` is GPU-free and lives in `flm-common`.** It takes plain data and returns plain data, so the policy
> matrix is a table-driven unit test on a runner with no Vulkan device (§3.1). The test asserts the _shape_ of
> the decision; a separate GPU test (§9.6) asserts rule 2 — that the decisions all produce identical tokens.

### 2.11.3 The feasibility law

Whether a model runs at all on a device is arithmetic, not a guess. Peak resident bytes are:

```text
peak = non_expert_resident
     + slots × BUNDLE_BYTES              // §7.2, the only term the engine controls
     + kv_pages × PAGE_BYTES             // §7.7, grows with actual context, not max context
     + recurrent_state                   // §2.7, fixed per session — cannot be paged (§7.7)
     + activation_arena                  // §6.7.2, < 1 MiB per session
     + io_staging                        // §7.3, io_threads × BUNDLE_BYTES
```

Only **one** term is unbounded in the model's size — `non_expert_resident` — and it is the term that decides
the floor. The minimum viable configuration sets `slots` to its own floor: enough to hold the entire model's
active MoE working set plus one prefetch generation, i.e. `MIN_SLOTS = active_experts_per_token() × 2`
(`moe_layers × num_experts_per_tok × 2`), preventing cross-layer partition collapse during streaming decode.

| Device class           | Available |     `slots` | Peak (8B, 4k ctx) | Verdict                                         |
| ---------------------- | --------: | ----------: | ----------------: | ----------------------------------------------- |
| **Phone, constrained** |    1.5 GB | 368 (floor) |          ~0.95 GB | Runs; IO-bound, prerouter streaming active      |
| **Phone, typical**     |      3 GB |   512–1,024 |        1.3–1.9 GB | Runs comfortably; high cache hit rate           |
| **Tablet / laptop**    |      8 GB | 1,024–2,048 |        2.1–3.4 GB | >98% hit rate, streaming mostly disappears      |
| **Workstation**        |    16 GB+ | 2,944 (all) |           ~4.5 GB | Zero SSD IO, pure memory-bound decode (Class R) |

> [!CAUTION]
> **The floor is `non_expert_resident`, and for `edge0-35b` it is the whole question.** The 8B checkpoint's
> non-expert weights are ~600 MB (§2.7), which fits everywhere. Whether a 35B tier fits a 3 GB phone depends
> entirely on _its_ non-expert size, which is **not yet measured**. `flm inspect` must report this number
> and refuse to load with a clear error when the floor exceeds the budget — never OOM, never thrash. The claim
> "35B on a phone" is from the initial launch announcement, not this document's, until L24.2 measures it.

### 2.11.4 What scaling _up_ is allowed to add

Scaling up is admitted only where it reuses a path the phone already needs:

| Large-machine capability          | Reuses                                          | Costs the phone                                         |
| --------------------------------- | ----------------------------------------------- | ------------------------------------------------------- |
| Speculative decoding (§6.10)      | the **prefill** path, with a commit step        | nothing — `SpeculationPolicy::Off`                      |
| Paged KV + prefix sharing (§7.7)  | the slot allocator the expert pool already uses | nothing — it _reduces_ the phone's floor                |
| Multi-session round-robin (§16.4) | per-session state that already exists           | nothing — `Scheduling::Exclusive`                       |
| Cooperative-matrix `qmm` (§6.8.7) | the prefill GEMM kernel, feature-gated          | nothing — absent on MoltenVK, falls back                |
| Absorbed MLA (§6.9)               | the decode attention kernel                     | **negative cost** — it is strictly better on phones too |

Anything that does not fit this table is out of scope, and continuous batching (§1.3) remains the standing
example: it buys FLOP efficiency the phone does not need, at a residency cost the phone cannot pay.

---
