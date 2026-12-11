# Multi-Architecture Support

## 14. Multi-architecture support

> [!NOTE]
> Everything in §1–§13 describes an engine for **one** checkpoint. This section describes how it becomes an
> engine for one **class** of checkpoints without becoming a second `llama.cpp` and without reintroducing the
> 1396-line `layer.py` this project exists to replace.
>
> **Status, 2026-09-13.** The _type layer_ of §14.4 has landed early, ahead of its milestone, in
> [`flm-common/src/spec/`](../../crates/flm-common/src/spec) (`ModelSpec`, `AttentionSpec`, `MlpSpec`,
> `RoutingSpec`, `RopeSpec`, `NormSpec`, `QuantScheme`, `ArchQuirks`, plus the `raw` JSON reader) —
> TODO L12.1–L12.6. Nothing _consumes_ it yet: `LayerPlan` still reads the flat `ModelConfig`, and no
> adapter is registered. The remaining work — the `LayerPlan` rework, retiring `ModelConfig` into a
> Bailing-specific config, the adapter registry and any second architecture — stays gated on **M6**
> (greedy generation matches the reference) being green.

### 14.1 The question

ferrisLM's value proposition is _sparsity exploitation_: only ~1.4 B of 8.2 B parameters are touched per token,
so the other 85 % can live on SSD and be streamed. That proposition is a property of **MoE models**, not of
ferrisLM. The engine currently hardcodes one MoE model's opinions — Bailing's two attention families, its
routing law, its tensor names, its quantisation format and its twelve behavioural traps — in a way that makes
the second model as much work as the first.

Two distinct motivations for fixing that, and they want different things:

| Motivation                                                             | Wants                                                                                        | Memory win?               |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | ------------------------- |
| **More MoE models** — Qwen3-MoE, Mixtral, DeepSeek-V2/V3-Lite, GPT-OSS | A second and third _streaming_ model, which is the only way to prove the abstraction is real | **Yes** — the whole point |
| **Dense models** — Llama-3.x, Qwen2.5, Mistral, Gemma, Phi             | A credible, honest baseline to benchmark against, and a much larger catalogue                | **No** — see §14.2        |

### 14.2 Admission policy — what ferrisLM will and will not run

> [!CAUTION]
> **Streaming a dense model is pointless and must not be silently permitted.** 100 % of a dense model's
> weights are active on every token. A 4-bit dense 8 B is ~4.5 GB of reads per token; at 2 GB/s that is
> **0.44 tok/s**, ~50× slower than holding it resident. A user who passes `--stream` to a dense checkpoint has
> made a mistake and must get an error, not a mysteriously slow engine.

An architecture is admitted to the tree only if it satisfies one of:

1. **It is sparse.** Routed-MoE, so `StreamedExperts` residency applies and ferrisLM does something no other
   local engine does.
2. **It is a baseline.** A dense family we need for honest head-to-head measurement, running `Resident`.
   This list is **closed at four families** (Llama, Qwen2.5, Mistral, Gemma) and extending it needs a PR
   argument.

Explicitly **not** admitted: vision/multimodal towers, encoder-decoder, SSM-only architectures unrelated to
KDA, and anything requiring training-time ops. Chasing the whole HF zoo is how this project dies.

Every checkpoint therefore declares its regime, and `flm inspect` prints it before anything else:

```text
$ flm inspect models/Meta-Llama-3.1-8B-Instruct-4bit
architecture   llama            (claimed by LlamaArch, confidence: exact via architectures[0])
regime         dense            → residency: Resident, streaming not applicable
predicted RSS  4.62 GB          (no streaming win: 100 % of weights active per token)
```

### 14.3 The three seams

```mermaid
graph LR
    RAW["config.json<br/>tokenizer.json<br/>*.safetensors"] --> DESC
    DESC["<b>1. Describe</b><br/>flm-common<br/>RawConfig → ModelSpec"] --> ADAPT
    ADAPT["<b>2. Adapt</b><br/>flm-model/arch/<br/>Architecture registry<br/>+ TensorNamer"] --> EXEC
    EXEC["<b>3. Execute</b><br/>flm-ops · flm-model · flm-stream<br/>one forward over Vec&lt;LayerPlan&gt;"]
```

1. **Describe.** `flm-common` grows a canonical, architecture-neutral `ModelSpec` (§14.4). It knows about
   _capabilities_ — "GQA with 8 KV heads and NeoX RoPE" — never about _vendors_.
2. **Adapt.** `flm-model/src/arch/` grows one module per family implementing an `Architecture` trait
   (§14.5): claim a `config.json`, translate it into a `ModelSpec`, and supply a `TensorNamer` (§14.6).
   Exactly one `dyn` dispatch per model load; none in the hot path.
3. **Execute.** The runtime gains the _primitives_ it is missing (§14.7) and two new _policies_ (§14.8). It
   gains **no new execution paths** — §7.4's prefill/decode pair is invariant.

> [!IMPORTANT]
> The test of whether this abstraction is correct is not "does Llama run". It is **"does Bailing still produce
> bit-identical golden vectors after being re-expressed through it"**. That is milestone M10, and it ships
> with no new model at all.

### 14.4 `ModelSpec` — the canonical description

[`ModelConfig`](../../crates/flm-model/src/arch/bailing/config/mod.rs) is a flat struct of
~60 fields, most of them Bailing-specific (`kda_safe_gate`, `q_lora_rank`, `layer_group_size`,
`topk_method`, …). Adding Llama, Mixtral and DeepSeek fields to it would produce a 200-field union in which
no combination is checked and every consumer guesses. It does not generalise; it is replaced.

_Landed:_ every type below exists in [`flm-common/src/spec/`](../../crates/flm-common/src/spec) with serde
round-trip coverage ([`test_spec.rs`](../../crates/flm-common/tests/test_spec.rs)).
_Not landed:_ the engine still runs off `ModelConfig` — `LayerPlan` is built by
[`ModelConfig::layer_plan`](../../crates/flm-model/src/arch/bailing/config/mod.rs), and outside tests and
[`flm-testkit`](../../crates/flm-testkit/src/tiny_model.rs) nothing reads a `ModelSpec`. The migration is
TODO L12.7–L12.9.

#### The split

| Type            | Home                          | Role                                                                                                                         |
| --------------- | ----------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `RawConfig`     | `flm-common`                  | The parsed `config.json` as a `serde_json` map plus the ~12 genuinely universal fields. Adapters read it; nothing else does. |
| `BailingConfig` | `flm-model/src/arch/bailing/` | Today's `ModelConfig`, moved verbatim. Owned by its adapter, where its quirks belong.                                        |
| `ModelSpec`     | `flm-common`                  | The canonical output. **The only thing the runtime sees.**                                                                   |

```rust
/// Everything the runtime needs to execute a checkpoint, with every trace of
/// vendor identity already resolved. Produced once by an `Architecture`
/// adapter at load time; immutable thereafter.
pub struct ModelSpec {
    pub arch: ArchId,
    pub dims: Dims,                     // hidden, vocab, n_layers, tied embeddings
    pub layers: Vec<LayerPlan>,
    pub attn_cfgs: Vec<AttentionSpec>,  // deduplicated; usually 1–2 entries
    pub mlp_cfgs: Vec<MlpSpec>,         // deduplicated; usually 2 entries
    pub rope: RopeSpec,
    pub norm: NormSpec,
    pub quant: QuantScheme,
    pub residency: ResidencyPolicy,
    pub quirks: ArchQuirks,
}
```

> [!TIP]
> **`LayerPlan` stays `Copy + Hash`.** Rather than inlining the specs into the per-layer plan, a plan holds a
> discriminant plus a `CfgIdx` into the deduplicated `attn_cfgs` / `mlp_cfgs` tables. Real models have one or
> two distinct attention configurations across 24–80 layers, so the tables are tiny, the plan array stays
> cache-resident, and **every existing `LayerPlan` derive and test keeps compiling**.

```rust
pub struct LayerPlan {
    pub layer_idx: LayerIdx,
    pub attention: AttentionKind,  // Gqa | Mla | Kda
    pub attn_cfg: CfgIdx,
    pub mlp: MlpKind,              // Dense | Moe
    pub mlp_cfg: CfgIdx,
}

pub enum AttentionSpec {
    /// Grouped-query attention. MHA (`kv_heads == q_heads`) and MQA (`kv_heads == 1`)
    /// are degenerate cases, not separate variants — one kernel, one CPU reference.
    Gqa(GqaSpec),
    Mla(MlaSpec),
    Kda(KdaSpec),
}

pub struct GqaSpec {
    pub q_heads: HeadCount,
    pub kv_heads: HeadCount,
    pub head_dim: usize,
    pub qkv_bias: bool,                       // Qwen2/2.5
    pub qk_norm: Option<NormKind>,            // Qwen3, Gemma3
    pub sliding_window: Option<WindowSize>,   // Mistral, Gemma2/3
    pub logit_softcap: Option<f32>,           // Gemma2
}

pub struct MoeSpec {
    pub n_routed: ExpertCount,
    pub top_k: ExpertCount,
    pub shared: Option<SharedExpertSpec>,     // `gated` lives here — Trap T3
    pub intermediate: usize,
    pub act: ActKind,
    pub routing: RoutingSpec,
    pub layout: ExpertLayout,
}

pub enum RoutingSpec {
    /// DeepSeek-V3 / Bailing law (§2.4).
    SigmoidGroupTopK { n_group: usize, topk_group: usize, expert_bias: bool,
                       scaling: f32, norm_topk: bool },
    /// Mixtral, Qwen3-MoE.
    SoftmaxTopK { norm_topk: bool },
    SigmoidTopK { norm_topk: bool },
}
```

`RopeSpec` deserves a note because it looks like it needs kernels and does not:

```rust
pub struct RopeSpec {
    pub theta: f64,
    pub style: RopeStyle,              // Interleaved (Bailing) | Neox (everyone else)
    pub partial_rotary_factor: f64,
    pub scaling: RopeScaling,          // None | Linear | Dynamic | Yarn | Llama3
}
```

> [!TIP]
> **RoPE scaling costs zero kernels.** Linear, dynamic, YaRN and Llama-3 scaling all reduce to _a different
> inverse-frequency table_. Compute the table on the host at load time, upload it once, and the existing
> `rope.wgsl` reads it. Only the `Interleaved` vs `Neox` element pairing is a genuine shader variant.

### 14.5 The `Architecture` adapter and its registry

```rust
pub trait Architecture: Send + Sync {
    fn id(&self) -> ArchId;

    /// Claim a checkpoint. `architectures[0]` first, structural heuristics second.
    fn detect(&self, raw: &RawConfig) -> Detection;

    /// Translate to the canonical spec, or explain precisely what is unsupported.
    ///
    /// # Errors
    /// `ArchError::UnsupportedFeature { arch, feature, value }` — never a panic, never a
    /// silent default. A config field we do not understand is a hard load failure.
    fn spec(&self, raw: &RawConfig) -> Result<ModelSpec, ArchError>;

    fn namer(&self) -> &dyn TensorNamer;
}

pub enum Detection {
    /// This adapter owns the checkpoint, with a stated basis.
    Claim(Confidence),
    /// It does not, and here is the reason — surfaced by `inspect --explain-arch`.
    Reject(RejectReason),
}
```

- `ArchRegistry::builtin()` returns `&'static [&'static dyn Architecture]`. Loading resolves exactly one
  adapter; **two claims at `Confidence::Exact` is a hard error**, not a first-match-wins race.
- One `dyn` call per model load. §7 of [AGENTS.md](../../AGENTS.md) permits `dyn` at
  the registry/config boundary for exactly this.
- `--arch <id>` on every CLI subcommand forces an adapter, for checkpoints with a wrong or missing
  `architectures` field.
- **Unknown is unknown.** No "generic transformer" fallback adapter. Guessing produces plausible garbage,
  which is the single most expensive failure mode this codebase has (§2.9).

### 14.6 Tensor naming

`WeightMap` currently builds ~1196 Bailing names from
[`constants.rs`](../../crates/flm-model/src/constants.rs). Naming becomes a
per-adapter table addressed by a canonical role:

```rust
pub enum TensorRole {
    TokenEmbedding,
    LmHead,
    FinalNorm,
    Layer  { idx: LayerIdx, part: LayerPart },
    Expert { idx: LayerIdx, expert: ExpertId, part: ExpertPart },
}

pub trait TensorNamer {
    fn name(&self, role: TensorRole, part: WeightPart) -> Option<TensorName>;
}
```

- Every adapter's patterns are `const &str` with doc comments, in one table per family — §4's no-inline-string
  rule, and the reason a renamed tensor becomes a compile error rather than a two-hour load failure.
- `TensorName` is a newtype, not a bare `String` (§7).
- `WeightMap::expected_tensors()` becomes **spec-driven**: it walks `ModelSpec`, not `NUM_EXPERTS`. This is
  what finally makes §4's "constants describe the reference model; config describes this run" true — today
  [`weights.rs`](../../crates/flm-model/src/weights.rs) imports thirteen 8B
  constants and is therefore incapable of validating any other checkpoint.

### 14.7 Kernel gap analysis

What the runtime is actually missing. Every new kernel obeys §3.2: **CPU reference in the same module, parity
test on seeded random inputs, before any WGSL.**

| Primitive                                 | Needed by                 | Today                          | Work                                                                                                             |
| ----------------------------------------- | ------------------------- | ------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| **GQA/MHA/MQA attention + KV cache**      | every non-Bailing family  | ❌ only MLA + KDA exist        | `attention_gqa.rs` + `attention_gqa.wgsl`; decode GEMV path and prefill tiled path. **The single largest item.** |
| **NeoX (half-split) RoPE**                | everything except Bailing | ❌ interleaved only            | variant in [`rope.wgsl`](../../crates/flm-ops/shaders/rope.tmpl.wgsl)                                            |
| RoPE scaling (linear/dynamic/YaRN/Llama3) | Llama-3.1+, long-ctx Qwen | ❌                             | host-side frequency table — **no new kernel** (§14.4)                                                            |
| `softmax_topk` routing                    | Mixtral, Qwen3-MoE        | ❌ `sigmoid_group_topk` only   | sibling kernel in `moe.wgsl`                                                                                     |
| QKV projection bias                       | Qwen2/2.5                 | ❌                             | optional binding + spec flag                                                                                     |
| Per-head QK-norm                          | Qwen3, Gemma3             | ⚠️ MLA-specific                | generalise to `GqaSpec.qk_norm`                                                                                  |
| GELU-tanh                                 | Gemma, Phi                | ❌ (`gelu_erf` exists)         | `elementwise.wgsl`                                                                                               |
| LayerNorm (mean + bias)                   | Phi-2, GPT-OSS            | ❌ RMSNorm only                | `norm.wgsl` variant                                                                                              |
| Gemma `(1 + w)` RMSNorm                   | Gemma2/3                  | ❌                             | **spec flag, same kernel**                                                                                       |
| Attention logit softcapping               | Gemma2                    | ❌                             | push-constant flag on the attention kernel                                                                       |
| Sliding-window attention                  | Mistral, Gemma2/3         | ❌                             | mask variant + ring KV buffer                                                                                    |
| Tied embeddings                           | Gemma, small Qwen         | ⚠️ config field exists, unused | loader only                                                                                                      |
| Per-expert tensor layout                  | Mixtral, DeepSeek         | ❌ stacked assumed             | §14.8                                                                                                            |

> [!NOTE]
> **GQA is strictly easier than what already exists.** KDA's gated-delta recurrence and MLA's latent
> re-expansion are both harder than standard softmax attention with a contiguous KV cache. The cost here is
> the paged KV cache and the prefill tiling, not the mathematics.

### 14.8 Streaming generalisation

Two abstractions, zero new branches in the decode loop.

#### `ResidencyPolicy` — how weights get to the GPU

```rust
pub enum ResidencyPolicy {
    /// Everything pinned at load. Dense models, and MoE small enough to fit.
    Resident,
    /// Routed experts stream through the LRU; everything else pinned. The ferrisLM case.
    StreamedExperts(StreamOptions),
}
```

> [!IMPORTANT]
> **`Resident` is not a second execution path.** A `ResidencyManager` whose LRU capacity equals `n_routed`
> never evicts, so `Resident` is the _same code_ with a different capacity and a warm-all at load. §7.4's
> "four paths reduced to two" survives intact — this is a **policy value**, and the moment it becomes an
> `if resident { … }` in the decode loop, the review rejects it.

#### `ExpertLayout` — how expert bytes are arranged on disk

```rust
pub enum ExpertLayout {
    /// One tensor per (layer, projection), stacked on the expert axis: `[n_experts, out, in]`.
    /// Bailing, Qwen3-MoE. A bundle requires 9 strided row slices across the file.
    /// Measured Direct I/O throughput: 1,082 MB/s (1.17 ms/expert).
    Stacked,
    /// One tensor per (layer, expert, projection). Mixtral, DeepSeek-V2.
    /// A bundle is N whole tensors: fine for mmap, worse for sequential locality,
    /// and it multiplies the safetensors header by `n_experts`.
    PerExpert,
    /// Repackaged contiguous layout: all projections and parts of an expert bundle stored
    /// sequentially in execution order (up, gate, down). Requires only 1 contiguous NVMe DMA
    /// transaction per expert.
    /// Measured Direct I/O throughput: 1,884 MB/s (0.67 ms/expert) — 1.75x faster than Stacked.
    ContiguousBundle,
}
```

Consequences for [`ExpertStore`](../../crates/flm-stream/src/store.rs):

- `layer_block() -> LayerBlockRef<'a>` returns strongly-typed [`ProjectionBundleRef`](../../crates/flm-common/src/spec/bundle.rs) fields (`gate`, `up`, `down`) with `WeightSlice<'a>`, `ScaleSlice<'a>`, and `BiasSlice<'a>` newtypes, and `layer_block_view() -> BundleView<'a> { parts, layout, scheme }` yields a dynamic slice view. The part count is a function of the **quant scheme**, not a constant: 3 for plain bf16 (gate/up/down), 6 for bias-free 4-bit, 9 for affine-4bit with biases (×{weight, scales, biases}), 12 for GPTQ (+ `g_idx`).
- `EXPERT_BUNDLE_BYTES = 1_327_104` is deleted. Bundle size is computed from the spec — Mixtral's experts are
  ~90× larger than Bailing's, which changes slot-pool sizing, LRU capacity and prefetch depth from constants
  into functions of `ctx.memory_budget()`.
- `warm_all()` matching on the literal `".mlp.experts."` moves behind the `TensorNamer`.

### 14.9 Quantisation plurality

`QuantScheme` is an **enum**, not a trait. It is a field of `ModelSpec`, which derives
`Serialize`/`Deserialize`/`Eq`/`Hash`; a `Box<dyn QuantScheme>` satisfies none of those, and the set of
formats is closed enough that adding a variant is a one-line change plus exhaustive-match errors pointing at
every site that must handle it — which is exactly the review signal wanted.

```rust
// crates/flm-common/src/spec/mod.rs — shipped
pub enum QuantScheme {
    Affine4Bit { group_size: usize },
    Plain { dtype: DType },
    Gptq4 { group_size: usize, act_order: bool },
    Awq4 { group_size: usize },
}
```

Behaviour hangs off the enum rather than a trait, split by layer so `flm-common` stays dependency-free:

| Method                                         | Home                   | Role                                                             |
| ---------------------------------------------- | ---------------------- | ---------------------------------------------------------------- |
| `parts() -> &'static [WeightPart]`             | `flm-common`, inherent | Which tensors a bundle contains — pure function of the variant   |
| `row_bytes(in_features) -> usize`              | `flm-common`, inherent | Bundle sizing for `SlotPool` and prefetch depth                  |
| `dequant_row(BundleView<'_>, row, &mut [f32])` | `flm-quant`            | The CPU reference; the GPU path is a kernel selected per variant |

_Status:_ the enum and its four variants exist. `parts`, `row_bytes` and the per-variant `dequant_row`
dispatch do **not** — `flm-quant` still only implements affine-4-bit, unconditionally (TODO L12.44).

| Scheme                            | Source                                                                            | Priority |
| --------------------------------- | --------------------------------------------------------------------------------- | -------- |
| `Affine4Bit { group_size }`       | MLX — what `flm-quant` implements today                                           | shipped  |
| `Plain { dtype }`                 | bf16/f16/f32 passthrough; needed for tiny test models and unquantised checkpoints | M10      |
| `Gptq4 { group_size, act_order }` | the dominant HF 4-bit format                                                      | M14      |
| `Awq4 { group_size }`             | the other dominant HF 4-bit format                                                | M14      |

> [!WARNING]
> **GGUF is a separate track and is not part of this plan.** It is a different _container_ (not safetensors),
> with ~30 block quantisation types, its own metadata model and its own fuzzing surface. If it is ever wanted
> it gets its own GPU-free crate `flm-safetensors` and its own milestone, and — because ~30 block types do **not**
> belong as ~30 `QuantScheme` variants — a single `Gguf { block_type }` variant delegating into that crate.
> Folding it in here would double the scope and delay every other architecture.

### 14.10 Tokenizer generalisation

[`flm-tokenizer`](../../crates/flm-tokenizer) is already `tokenizer.json`-driven and
therefore the cheapest crate to generalise:

- Add Unigram / SentencePiece model types alongside BPE, plus byte-fallback and `added_tokens` handling.
- Read the chat template from `tokenizer_config.json` rather than a single bundled `chat_template.jinja`.
- Special tokens (`bos`, `eos` — possibly a _list_, `pad`) come from the tokenizer config per §4's
  special-token rule, not from per-architecture constants.
- Round-trip conformance against the HF reference on a fixed corpus, **per architecture** (§14.12).
- The ideal form of this crate (typed loader, precompiled `.flmtok`, added-token DFA, SIMD
  boundary scan, trie Unigram, arena decoder) and the multimodal `PromptPlan` contract are specified in
  [`multimodal_tokenizer.md`](multimodal_tokenizer.md) (Track L68).

### 14.11 Where the twelve traps go

§2.9's traps are Bailing's hard-won knowledge, and several are currently applied unconditionally to every
checkpoint. They become per-architecture data:

| Trap                                      | Today                             | After                                                                                                                                                                                               |
| ----------------------------------------- | --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **T1** hidden clip ±1000                  | unconditional in `Model::forward` | `quirks.hidden_clip: Option<f32>` — required for Bailing and Qwen3.5/3.6-MoE (`Some(1000.0)` to prevent linear-attn prefill overflow NaN-poisoning), `None` for standard architectures (e.g. Llama) |
| **T2** first token greedy                 | engine default                    | `quirks.first_token_greedy: bool`                                                                                                                                                                   |
| **T3** ungated shared expert              | assumed                           | `MoeSpec.shared.gated` — Qwen _does_ gate it, so this one is load-bearing                                                                                                                           |
| **T4** bundle order up-first              | assumed                           | part order comes from the `TensorNamer`, asserted by the rel-L2 signature test                                                                                                                      |
| **T9** prerouter staged at end of prefill | unconditional                     | only meaningful where a prerouter adapter exists                                                                                                                                                    |
| **T10** router gate is plain BF16         | hard validation error             | `MoeSpec.router_dtype` — other families quantise it                                                                                                                                                 |
| **T11** `lm_head` on last position only   | unconditional                     | **stays unconditional** — it is correct for every causal LM, not a quirk                                                                                                                            |

> [!CAUTION]
> Applying T1's clamp to a Llama checkpoint would silently distort activations. Applying T3's ungated shared
> expert to Qwen3.6-35B-A3B produces plausible, wrong output. **Every trap that is not universal must become
> `ArchQuirks` data in M10, before the second architecture lands** — otherwise the first non-Bailing model
> inherits Bailing's bugs and nobody will know why the output is subtly bad.

### 14.12 The conformance suite

One test suite, parameterised over every registered adapter. Each must pass on a **tiny synthetic
checkpoint** — a few MB, generated in `flm-testkit::tiny`, honouring the < 1 GB RSS rule (§9, and the
`AGENTS.md` golden rule 4). Real checkpoints stay `#[ignore]` in the `test-model` job.

| #   | Gate                                                                                 | Fails when                                   |
| --- | ------------------------------------------------------------------------------------ | -------------------------------------------- |
| C1  | `detect` claims it; **no other adapter claims it at the same confidence**            | two families share an `architectures` string |
| C2  | `spec()` round-trips; unsupported fields raise `UnsupportedFeature`, never a default | a config knob is silently ignored            |
| C3  | every `expected_tensors()` entry resolves in the tiny checkpoint                     | a naming pattern is wrong                    |
| C4  | kernel parity (GPU vs CPU reference) for every primitive the spec selects            | a shader variant is wrong                    |
| C5  | layer-by-layer parity vs an fp32 reference, via `flm verify --against hf`            | the module graph is wrong                    |
| C6  | 16-token greedy match against the reference                                          | anything else is wrong                       |
| C7  | peak RSS within the declared `ResidencyPolicy` budget                                | residency sizing is wrong                    |

C5 requires extending the verify harness (§9.4) beyond MLX to a **HF/PyTorch CPU fp32** reference, since the
Python tree only speaks MLX and only for Bailing. That is a prerequisite for M11, not an optional extra:
without a reference implementation, a new architecture cannot be debugged at all.

### 14.13 Target matrix

| Family                              | Regime   | Routing             | Attention           | Why                                                       | Milestone |
| ----------------------------------- | -------- | ------------------- | ------------------- | --------------------------------------------------------- | --------- |
| **Bailing / Ling 3.0** (`edge0-8b`) | streamed | sigmoid-group top-8 | MLA + KDA           | the reference; must stay bit-identical                    | M10       |
| **Qwen3-MoE** (`edge0-35b`)         | streamed | softmax top-4       | GQA                 | second streaming model, already a stated goal (§1.3)      | M11       |
| **Llama-3.x / Qwen2.5 / Mistral**   | resident | —                   | GQA (+SWA)          | dense baseline; the honest comparison against `llama.cpp` | M12       |
| **Mixtral 8x7B**                    | streamed | softmax top-2       | GQA                 | `PerExpert` layout, ~90× larger bundles                   | M13       |
| **DeepSeek-V2-Lite**                | streamed | sigmoid-group       | MLA                 | validates MLA against a _second_ vendor's conventions     | M13       |
| **Gemma 2/3**                       | resident | —                   | GQA + SWA + softcap | only if the baseline set proves valuable                  | deferred  |
| **GPT-OSS / Granite-MoE**           | streamed | softmax             | GQA                 | candidates once the pattern is routine                    | deferred  |

### 14.14 Milestones

| #       | Milestone                                                                                                                                                                                                                                                             | Proves                                                                                                           |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **M10** | **Abstraction, zero behaviour change.** `ModelSpec` + `Architecture` registry + `TensorNamer` land; Bailing is re-expressed through them; traps become `ArchQuirks`; `ExpertLayout`/`ResidencyPolicy` introduced. **No new model.** All golden vectors bit-identical. | The seams are in the right place — the only milestone that can prove this, because it changes nothing observable |
| **M11** | **Qwen3-MoE (`edge0-35b`)** end-to-end, streamed. GQA attention, `softmax_topk`, NeoX RoPE, HF verify harness.                                                                                                                                                        | A second _streaming_ architecture is adapter work, not engine work                                               |
| **M12** | **Dense GQA** (Llama-3.x / Qwen2.5 / Mistral) under `ResidencyPolicy::Resident`, with a published head-to-head against `llama.cpp` on the same machine.                                                                                                               | The non-streaming regime works, and we can finally quote an honest number                                        |
| **M13** | **Mixtral + DeepSeek-V2-Lite.** `ExpertLayout::PerExpert`, large bundles, budget-derived slot sizing.                                                                                                                                                                 | Layout and scale are parameters, not assumptions                                                                 |
| **M14** | **Quant plurality**: GPTQ + AWQ behind `QuantScheme`.                                                                                                                                                                                                                 | The 4-bit format is a parameter too                                                                              |

Each milestone ends at something runnable, per §11's rule. M10 is the one that will feel like no progress and
is the one that determines whether M11–M14 take weeks or months.

### 14.15 Risks

| Risk                                                                         | Impact                                                                                                       | Mitigation                                                                                                                                                                                                                              |
| ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **The `ModelConfig` → `ModelSpec` refactor touches every crate**             | A long red-build period with no visible progress; the classic abandoned refactor                             | M10 ships with **no new model** and golden vectors as the safety net. Land it adapter-first: `BailingArch` returns a `ModelSpec` while the old path still runs, then delete the old path in one commit                                  |
| **Silently inheriting Bailing's traps** (T1 clamp, T3 ungated shared expert) | Plausible, subtly wrong output on the first foreign model — the most expensive failure mode in this codebase | Traps become `ArchQuirks` **in M10, before M11 starts**. C5/C6 conformance gates catch the rest                                                                                                                                         |
| **Scope creep into a general HF runtime**                                    | Never ships; becomes a worse `llama.cpp`                                                                     | §14.2's admission policy is closed and written down. New families need a PR argument                                                                                                                                                    |
| **Dense models make the streaming claim look bad** in benchmarks             | Reputational: "ferrisLM is slower than Ollama" on a model where streaming cannot help                        | `flm inspect` states the regime up front; `--stream` on a dense checkpoint is a hard error; the README quotes dense and sparse numbers separately                                                                                       |
| **Combinatorial test explosion** (families × quant schemes × residency)      | CI time and RAM blow past budget                                                                             | Tiny synthetic checkpoints only in default CI; real checkpoints `#[ignore]`d into `test-model`; the conformance suite is one parameterised harness, not N copies                                                                        |
| **No reference implementation for new architectures**                        | A wrong layer cannot be localised; debugging by staring at logits                                            | `flm verify --against hf` (C5) is a **prerequisite for M11**, not a follow-up                                                                                                                                                           |
| **`PerExpert` layout wrecks read locality**                                  | Mixtral streams far below the `Stacked` rate                                                                 | **Solved by Mobile requirements:** Since `flm repack` is already mandatory for `O_DIRECT` alignment, it will automatically restack `PerExpert` checkpoints into the `ContiguousBundle` layout, permanently fixing the locality deficit. |

---
