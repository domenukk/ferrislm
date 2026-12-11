# Training, Fine-Tuning & Quantization Seam (`flm-quant` writer path, `flm-train`)

> **Status:** specification, opened 2026-09-20. Governs `TODO.md` Track L74. It narrows the
> "Training, fine-tuning, LoRA merging" non-goal in [`DESIGN.md`](../../DESIGN.md) §1.3 to the scoped subset
> below; everything outside that subset stays a non-goal (§1.3 of this document).
>
> **Discipline:** every kernel in this document follows the dual-implementation rule
> ([`DESIGN.md`](../../DESIGN.md) §3.2): one WGSL template, one CPU reference, one parity test — and for
> every backward kernel additionally one finite-difference gradient check. No number in this document is a
> performance claim; a number only appears once it has been recorded from a run with its command.
>
> **The one rule that outranks all others in this track:** no job in this track may ever drive the host,
> the phone, or the browser tab into the OS memory killer. Every job has a closed-form pre-flight memory plan,
> is admitted or refused before it allocates a byte, runs under a hard byte cap with a watchdog, and streams
> instead of materialising. §2 is normative and gates every other section.

## 0. Reachability audit (verified 2026-09-20)

Each row names the command that re-verifies it, so the next reader does not have to trust the date.

| Claim                                                             | Check                                                                                                                   | Result on 2026-09-20                                                                                                                                                         |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| There is no quantizer, only dequantisation and quantised matmul   | `grep -rn "fn quantize" crates/ --include=*.rs`                                                                         | no hits; [`flm-quant`](../../crates/flm-quant/src/lib.rs) exports `pack_nibbles` but nothing computes a group scale/bias from floats                                         |
| The only kernel-backed weight scheme is `Affine4`                 | `grep -rn "Mxfp4\|Fp8E4m3\|KvPrecision" crates/ --include=*.rs -l`                                                      | hits only in `crates/flm-common/` ([`policy.rs`](../../crates/flm-common/src/policy/mod.rs)); the enum variants have no kernel, no CPU reference, no loader path             |
| GPTQ / AWQ checkpoints can be loaded but never produced           | `grep -rn "Gptq4\|Awq4" crates/flm-model/src/arch/helpers.rs`                                                           | scheme detection at [`helpers.rs`](../../crates/flm-model/src/arch/helpers.rs); no producer anywhere                                                                         |
| There is no safetensors writer                                    | `grep -rn "pub fn write\|pub fn serialize" crates/flm-safetensors/src/`                                                 | no hits; [`flm repack`](../../crates/flm-cli/src/cmd/repack.rs) patches header bytes by hand                                                                                 |
| There are no backward kernels, no autograd, no optimizer, no loss | `grep -rln "backward\|gradient" crates/ --include=*.rs --include=*.wgsl`                                                | only unrelated hits (REPL editor, config schema, session-hook golden); all 33 templates under `crates/flm-ops/shaders/` are forward-only                                     |
| The GEMM kernel is an int4-dequant GEMM, not a general float GEMM | header of [`gemm.tmpl.wgsl`](../../crates/flm-ops/shaders/gemm.tmpl.wgsl)                                               | bindings are `in_a`, `w_q`, `scales`, `biases`; no `NT` / `TN` float variant, which every backward pass needs                                                                |
| Prefill returns only the final-position logits                    | [`prefill.rs`](../../crates/flm-engine/src/prefill/mod.rs) `prefill()`                                                  | `out_logits.len()` must equal `vocab_size`; a training loss needs one distribution per position                                                                              |
| Weights are immutable, mmap-backed                                | [`linear/mod.rs`](../../crates/flm-model/src/modules/linear/mod.rs) `QuantLinear`                                       | `w_q` / `scales` / `biases` are `QuantBuffer`s over the archive mapping; nothing can hold an f32 master copy or a gradient                                                   |
| LoRA is inference-only, with a compile-time scale                 | [`lora/mod.rs`](../../crates/flm-model/src/modules/lora/mod.rs), `crates/flm-model/src/constants.rs`                    | `LORA_SCALE = LORA_ALPHA / LORA_RANK` was a `const`; PEFT `alpha / r` and `flm adapter convert` are now in [`adapter.rs`](../../crates/flm-train/src/adapter.rs) (`L74.D.3`) |
| The prerouter head is trained out of tree                         | [`docs/prerouter.md`](../prerouter.md)                                                                                  | the head's `fc1 -> gelu -> fc2` is reproduced bit-identically for inference; its trainer is an external Python module                                                        |
| `flm-quant` documentation disagrees with its code                 | [`crates/flm-quant/README.md`](../../crates/flm-quant/README.md) vs [`format.rs`](../../crates/flm-quant/src/format.rs) | README states a group of 32 and 16 bytes per group; `GROUP_SIZE` is `64` with `WORDS_PER_GROUP = 8`                                                                          |

Conclusion: the three requested capabilities are not "unwired" — the foundations they stand on (a quantizer, a
writer, a differentiable forward, mutable parameters) do not exist. The plan below builds those foundations in
the order that yields a usable feature at every step.

## 1. Goals, honest scope, non-goals

### 1.1 Goals, ordered by reachability

1. **Quantise in-tree.** Convert any `QuantScheme::Plain { bf16 | f16 | f32 }` checkpoint the loader already
   understands into `Affine4` (and later `Affine8`, `Mxfp4`, `Fp8E4m3`) on the device the user owns, streaming
   tensor by tensor, and prove the result with a perplexity / KL gate — not with "it still produces text".
2. **Fine-tune in-tree, QLoRA-style.** Train low-rank adapters against a frozen 4-bit base, on-device where the
   host tier allows it, producing PEFT-compatible adapter files that the existing `LoraDelta` path loads
   unchanged. The first concrete use is the _Recover-LoRA_ of [`docs/architecture.md`](../architecture.md)
   §4.1, so that "quantise" and "recover the quantisation loss" become one pipeline instead of an external
   dependency.
3. **Train small models in-tree.** First the prerouter head (tiny, data comes from the engine's own routing
   traces, an existing forward kernel), then distillation of a small dense student from a streamed teacher,
   then from-scratch training of a small dense model — the last only on hosts whose tier admits it.

### 1.2 What each host class may honestly do

The engine derives what a host can run from geometry and capacity, never from hope
([`DESIGN.md`](../../DESIGN.md) §1.6). The same rule applies here. The admission test is the byte plan of §2.1,
not this table; the table states the design intent so that nobody promises a phone a pretraining run.

| Host class                                          | Quantise                                                          | QLoRA fine-tune                                                              | Prerouter head     | Distil / train student                |
| --------------------------------------------------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------------- | ------------------ | ------------------------------------- |
| Desktop / laptop with a discrete or large-UMA GPU   | all schemes, all tiers                                            | attention + dense-MLP adapters, long contexts                                | yes                | yes, dense students that fit resident |
| Laptop / mini-PC UMA with the inference budget only | all schemes, streaming                                            | short contexts, small rank, per-layer recompute                              | yes                | distil only, teacher streamed         |
| Phone / tablet, foreground                          | small tensors and per-tensor scheme changes only                  | refused unless the plan fits the foreground budget minus the inference floor | yes, bounded steps | refused                               |
| Phone / tablet, background service (Track L73.C)    | refused                                                           | refused                                                                      | refused            | refused                               |
| Browser tab (`wasm32`)                              | per-tensor, OPFS-streamed, only when the plan fits the tab budget | refused in v1                                                                | refused in v1      | refused                               |

"Refused" is a typed error at plan time with the byte shortfall, never a crash at allocation time.

### 1.3 Still non-goals

- Unconstrained all-layer resident full-parameter AdamW on the streamed MoE tiers (where all $L$ layers' FP32
  master weights and $(m, v)$ moments are held in RAM at once). Fine-tuning of streamed MoE tiers is instead
  performed via **Resident-Backbone + Router QLoRA**, **Sparse Active-Expert Paged LoRA**, or **Layer-Streamed
  Fused-Optimizer (`LOMO` / `GaLore`) Copy-on-Write `.flm` overlays** (§9.2), where peak memory is bounded by
  $O(1\text{ layer})$ under the §2.1 `ResourcePlan`.
- Multi-GPU and multi-node cluster training.
- GGUF as an output container. The decision in [`docs/architecture.md`](../architecture.md) §8.2 stands.
- Any training or quantisation step that depends on a Python interpreter in the shipped product. Offline
  golden dumps for verification (§7) are development-time inputs, exactly like the tokenizer goldens.

## 2. Resource envelope — the normative part

### 2.1 Admission before allocation

Every job (`quantize`, `finetune`, `train-head`, `distil`) first produces a **plan**: a closed-form byte estimate
for host RAM, device memory, and scratch disk, computed from the checkpoint header, the job parameters, and the
device profile, before the job allocates anything larger than the header itself.

```rust
pub struct ResourcePlan {
    pub host_bytes_peak: u64,
    pub device_bytes_peak: u64,
    pub scratch_disk_bytes: u64,
    pub inference_floor_bytes: u64,   // what the resident inference session must keep
    pub breakdown: PlanBreakdown,     // per-component terms, so a refusal explains itself
}

pub enum Admission {
    Admitted(ResourcePlan),
    Refused { plan: ResourcePlan, shortfall: ByteShortfall, reason: RefusalReason },
}
```

The plan is compared against the same `DeviceProfile` / `FeasibilityFloor` machinery inference uses
([`policy.rs`](../../crates/flm-common/src/policy/mod.rs)), minus a named headroom constant, minus the inference floor
when a session is resident. A refused plan is returned to the CLI, the FFI, and the Flutter surface with its
breakdown; the user can then lower `max_seq_len`, rank, or batch and re-plan. There is no "try it and catch the
allocation failure" path anywhere in this track: on Android the killer is `lmkd`, on iOS it is jetsam, in a
browser it is the tab, and none of them throw a catchable error.

### 2.2 Hard caps and a watchdog while running

An admitted job runs under `JobResourceLimits { max_host_bytes, max_device_bytes, max_scratch_bytes }` derived
from its plan plus a named slack constant. The existing `ExecutionControlHandle`
([`execution_control.rs`](../../crates/flm-agent/src/subagents/execution_control.rs)) already provides pause / resume /
stop and an RSS watchdog for tool processes; this track reuses it for training and quantisation jobs rather
than inventing a second control plane. If observed RSS or device usage crosses the cap the job is paused,
checkpointed (§4.9), and terminated with `JobError::ResourceCapExceeded { observed, cap }` — while there is
still headroom below the OS killer, which is the entire point of stopping early.

### 2.3 Streaming by construction

- **Quantisation** reads one tensor (or one row block of a large tensor) from the archive mapping, quantises
  it, and appends it to the output file. Peak host memory is one row block plus the writer's buffer, independent
  of model size. The model is never materialised. Embeddings and `lm_head` are the largest single tensors and are
  processed in row blocks for that reason.
- **Fine-tuning** keeps the base 4-bit and frozen, exactly as inference holds it, so the resident set is the
  inference resident set plus adapter parameters, their two optimizer moments, and the activation working set.
  The activation set is bounded by per-layer recompute (gradient checkpointing): the forward saves one hidden
  state per layer boundary and recomputes the intra-layer activations during the backward pass. The plan
  computes the working set from `max_seq_len × hidden × layers` and the largest per-layer temporaries, and
  `max_seq_len` is an admission input, not a hope.
- **Per-position logits are never materialised for a whole sequence.** `seq × vocab × 4` bytes is the single
  largest tensor a training step could create. The loss is computed in position chunks: the chunk's logits are
  produced, the cross-entropy and its gradient are reduced inside the chunk, and only the `seq × hidden`
  gradient is kept. The chunk length is derived from the plan.
- **Distillation** never holds the teacher and student activations at once. The teacher runs as an inference
  session (streamed experts, its normal budget) and writes its per-position top-k logits to a scratch dataset on
  disk; the student then trains from that dataset. The two phases are separate jobs with separate plans.

### 2.4 Job classes, mobile, and the background service

Training and quantisation jobs are first-class `AsyncTaskKind` tasks ([`async_task_lifecycle.md`](./async_task_lifecycle.md)
§3) with a `RamBudgetClass`. They are **foreground-only on mobile**: the background service class of Track L73.C
exists to run small Python automations under a service RAM ceiling, and a training job would exhaust that
ceiling by construction. A job also consults `DeviceStatusPolicy` at every step boundary and pauses on a
`serious` / `critical` thermal state, on a low battery without charger, or on a memory-pressure callback, then
resumes from its last checkpoint. Pausing is cheap because the step boundary is where the checkpoint is written.

### 2.5 Rules for developing this track on a shared host

These rules exist because the implementation work itself can take the host down, and they are acceptance
criteria for every item in Track L74, not advice.

1. **Tests run on tiny fixtures only.** `flm-testkit`'s `TinyModelSpec` (`crates/flm-testkit/src/tiny_model.rs`)
   and [`gen_tiny_hf_fixture.py`](../../scripts/gen_tiny_hf_fixture.py) produce models measured in kilobytes.
   No unit or integration test in this track opens a real checkpoint. Kernel parity and gradient checks use
   shapes bounded by named constants (`MAX_TEST_ROWS`, `MAX_TEST_COLS`, `MAX_TEST_BUFFER_BYTES`), and a test
   that needs more than the constant allows is a design smell to fix, not a constant to raise.
2. **Every test allocation goes through the plan.** A test that asks for a `ResourcePlan` and asserts the
   admission decision is preferred over one that allocates and hopes; the memory guard in
   `crates/flm-testkit/src/mem_guard.rs` bounds what a test may allocate in total.
3. **Build hygiene.** `CARGO_TARGET_DIR` must point at persistent disk, never at `/tmp` on a host where `/tmp`
   is a RAM-backed filesystem; compiler parallelism and `--test-threads` are throttled against the host load
   average before every run; benchmarks are never run on a host that other sessions share without checking
   load first. Real-checkpoint experiments (§7.3) are manual, one at a time, with the plan printed first.
4. **No real-model numbers in this document or in tests.** Anything recorded from a run goes into
   [`benchmarks_results.md`](./benchmarks_results.md) with the command, the host, and the date.

## 3. Quantisation

### 3.1 Quantizer kernels

A **quantizer** is the inverse of the existing dequantiser and lives next to it in `flm-quant`, with a WGSL
template in `flm-ops` for the device path.

- `quantize_affine4`: per group of `GROUP_SIZE` consecutive input elements, choose `scale` and `bias` so that
  `value ≈ nibble × scale + bias`. Two estimators are provided behind a closed enum: `RoundToNearest`
  (`min`/`max` of the group) and `MseSearch` (a bounded grid over shrink factors of the range, choosing the
  factor that minimises the group's squared reconstruction error). The estimator, group size, and scale dtype
  (`bf16` today, `f16` as an option) are recorded in the output metadata (§3.3).
- `quantize_affine8`: the same with 8-bit codes, for tensors where 4 bits measurably hurt (embeddings, `lm_head`,
  the router gate) — the per-tensor policy table of §3.4 decides which.
- The CPU reference is the canonical definition and is written first; the WGSL kernel must match it bit-for-bit
  on the packed codes and within one ULP of the reference on scales and biases. Both are deterministic: no
  data-dependent thread ordering may change a rounding decision.
- **Which path may produce a shipped artifact.** `MseSearch` reduces over a grid on each group, and a device
  reduction is not bit-reproducible across vendors even when every individual operation is correct. The CPU
  reference path is therefore the default producer for any artifact that will be published or gated; the device
  path is an opt-in accelerator (`--device`) whose output must equal the reference bit-for-bit on the packed
  codes, and a mismatch fails the job rather than being recorded as a tolerance. The path actually used is
  written into the output metadata (§3.3), so an eval result names the producer it audited.
- Round-trip law, tested as a property with `fast_rands`-seeded inputs: `dequant(quantize(x))` reconstruction
  error is bounded by half a step per element for `RoundToNearest`, and `MseSearch` never has a larger group
  MSE than `RoundToNearest` on the same group.

### 3.2 Schemes behind the existing seam

[`numerics_and_quant.md`](./numerics_and_quant.md) §6.11 already declares the seam: a new scheme is a new
kernel plus a new CPU reference under a new key and touches no engine code. This track fills the seam in this
order, each step a separate item with its own parity test:

| Scheme                          | Storage                                               | Why it is in the list                                                                                                                        |
| ------------------------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `Affine4`                       | existing                                              | the only scheme with kernels today; the quantizer's first target                                                                             |
| `Affine8`                       | new `WeightScheme` variant, `QuantScheme::Affine8Bit` | quality floor for embeddings / `lm_head` / router; also the intermediate for merging adapters (§4.7)                                         |
| `Mxfp4`                         | enum variant present, no kernels                      | shared `E8M0` exponent per 32 elements; less weight traffic than `Affine4`, which is a direct decode-throughput lever on a memory-bound path |
| `Fp8E4m3`                       | enum variant present, no kernels                      | router and attention tensors where 4 bits distort routing decisions                                                                          |
| `KvPrecision::Bf16` / `Fp8E4m3` | enum present, no kernels                              | the long-context lever; needs paired `mla_decode_absorbed` / `attention_gqa` variants that read a narrower cache                             |

Loading a scheme the engine cannot execute on the current device must fail at load time with a typed error that
names the missing kernel, not at the first dispatch.

### 3.3 The safetensors writer

`flm-safetensors` gains a writer because nothing else in this track can exist without one, and every later
producer (adapters, training checkpoints, merged weights, teacher logit datasets) reuses it.

- Streaming, append-only: the caller declares tensors up front (`name`, `dtype`, `shape`), the writer computes
  data offsets so that **every tensor payload starts on a 4096-byte boundary**, writes the header once, and then
  accepts tensor payloads in declaration order without buffering more than one payload. Output from this writer
  therefore never needs [`flm repack`](../../crates/flm-cli/src/cmd/repack.rs).
- Sharding: a `max_shard_bytes` limit splits output into `model-0000N-of-0000M.safetensors` plus
  `model.safetensors.index.json`, in the layout `ShardedSource` and `flm-get` already read.
- Provenance in `__metadata__`: source file digests, source scheme, target scheme, group size, estimator,
  calibration corpus digest when one was used, the writer version, and the exact command line. Every downstream
  eval result (§3.6) cites this block.
- Atomic: temp file, `fsync`, rename — the same pattern `FsConfigStore` uses, so an interrupted quantisation
  never leaves a half-written file under the final name.
- Never `unsafe`; header JSON is emitted through `serde`, not by string concatenation.

### 3.4 The `flm quantize` pipeline

```text
plan  ->  admit  ->  for each tensor (row-blocked): read (mmap) -> quantize -> write
      ->  verify pass: dequant(output) vs source, per-tensor error statistics into the metadata
      ->  optional eval gate (§3.6)  ->  final rename
```

A **per-tensor policy table**, typed and versioned, decides the scheme for each tensor class: norms and biases
stay `Plain`; embeddings, `lm_head`, and router gates default to `Affine8`; attention and MLP projections default
to `Affine4`; routed-expert bundles follow the streaming layout rules of [`docs/moe.md`](../moe.md) so the
output is a valid streaming checkpoint. The table is data, not `match` arms scattered through the loader, and
`flm quantize --policy <file>` overrides it.

Three couplings the resolver must respect, because each is a silent-corruption path rather than a quality
question:

- **Tied `lm_head`.** When `config.json` ties `lm_head` to the input embedding the two names are one tensor;
  assigning them different schemes silently unties them and changes the model. The resolver detects tying from
  the loader's own view of the checkpoint and either assigns both the same scheme or refuses the policy with a
  typed error naming the tie.
- **Re-quantisation invalidates the prerouter head.** The head predicts the _next_ layer's executed top-k from
  the current routing trace (§5.1). Re-quantising the base — or attaching a Recover-LoRA — perturbs the
  activations feeding the router and therefore the distribution the head was fitted to, so a head carried across
  a re-quantisation is stale by construction, and a stale head degrades silently: it prefetches the wrong
  experts and costs latency without ever being wrong in a way a test would catch. `flm quantize` records the
  base digest the co-located `prerouter_{tier}.safetensors` was trained against and, on mismatch, marks the head
  stale in the output metadata so the loader falls back to non-speculative routing. Retraining it is
  `flm train-head` (§5.1).
- **Destination capacity.** The plan of §2.1 covers host RAM, device memory, and scratch; the output file is a
  fourth term. The pre-flight queries free space on the destination filesystem and refuses with the same
  `ByteShortfall` shape used elsewhere, reusing the `statvfs` check `flm-get` already performs before a download
  rather than adding a second one.

**Verification before the final rename** is an integrity check of the artifact just written, not a quality
measurement: the output is re-opened through the normal loader, every tensor's scheme, shape, group count and
4096-byte payload alignment is checked against what was declared, and the per-tensor reconstruction-error
statistics gathered during the pass are written into the metadata. Quality is the separate, opt-in eval gate of
§3.6 — a tiny-fixture parity harness says nothing about a real checkpoint and is not run here.

### 3.5 Calibration-based quantisation (GPTQ / AWQ)

Round-to-nearest is the baseline; calibration-based methods are what make 4-bit routers and attention
acceptable on small models. Both need one new engine facility: **activation taps**. A `TapPoint` on the graph
recorder captures the input activations of a named projection during a calibration prefill over a fixed corpus
and accumulates either second-moment statistics (`Xᵀ X`, for GPTQ) or per-channel absolute means (for AWQ)
into a device buffer. Taps are inert unless a calibration job installed them; the decode path pays nothing.

- **GPTQ** needs a float GEMM for the accumulation and a Cholesky decomposition of the damped Hessian. The
  decomposition runs on the CPU reference path (it is small: `in_features²`) and the column-wise update loop
  runs on the device; output is the existing `QuantScheme::Gptq4 { group_size, act_order }` layout the loader
  already accepts.
- **AWQ** searches a per-channel scale from the activation statistics, folds it into the weight before
  `quantize_affine4`, and emits `QuantScheme::Awq4`.
- The calibration corpus is a tokenised file with a recorded digest; the same digest is written into the
  output metadata so an eval can be reproduced.

### 3.6 The quality gate: `flm eval`

`flm verify` compares one checkpoint against a reference _of the same checkpoint_. A quantisation changes the
model, so it needs a different instrument: `flm eval --corpus <tokens> --metric ppl,kl --against <reference>`
computes perplexity on a fixed corpus and the mean KL divergence of the quantised model's next-token
distribution against the source model's, position by position, streaming both. Thresholds are per model and
per scheme and are recorded together with their runs in [`benchmarks_results.md`](./benchmarks_results.md);
this document sets none. A quantisation that fails its gate is reported, not silently kept.

### 3.7 Surfaces

- CLI: `flm quantize <src> <dst> --scheme affine4|affine8|mxfp4|fp8 --group N --estimator rtn|mse [--calib
<corpus> --method gptq|awq] [--policy <file>] [--plan-only]`. `--plan-only` prints the §2.1 plan and exits.
- `ChatApp::quantize_model(request)` runs the job as a durable async task with progress, cancel, and resume;
  the Flutter Model Manager offers "Convert / Quantise" on any resident `Plain` checkpoint and shows the plan
  before the user confirms; the CLI and app share the job code, as everywhere else.
- Web: the same pipeline over OPFS with the tab budget as the plan ceiling; large models are refused at plan
  time with the shortfall.

## 4. Fine-tuning: QLoRA and Recover-LoRA

### 4.1 Why low-rank adapters first

The base stays 4-bit, mmap-backed, and immutable — exactly the invariant inference depends on — and the
routed experts stay untouchable, which keeps streaming valid. What trains is a small set of f32 matrices whose
inference path already works (`LoraDelta`, `gemv_lora`). The training resident set is therefore the inference
resident set plus adapter parameters, their optimizer moments, and a bounded activation working set (§2.3).
This is the only form of fine-tuning that fits the memory budgets the engine was built for, and it is precisely
what the Recover-LoRA of [`docs/architecture.md`](../architecture.md) §4.1 is: a rank-16 adapter that
compensates 4-bit loss on attention and the dense MLP.

### 4.2 The `flm-train` crate

A new crate, GPU-optional like `flm-model`, sitting above `flm-ops` / `flm-quant` / `flm-model` and below
`flm-engine`'s decode loop, which it never touches. Its core is a **tape**:

```rust
pub struct Tape { nodes: Vec<Node>, saved: SavedTensors }

pub enum Op {                       // closed; every variant has a forward and a backward entry
    Linear4Bit { lora: Option<LoraRef> },
    LoraDelta,
    RmsNorm, RmsNormGated, L2Norm,
    Rope, MRope,
    SwiGlu, Silu, Gelu, GqaQGate, FusedKdaGate,
    AttentionGqa, AttentionMla, KdaRecurrentChunk, ShortConv1d,
    RouterTopK, MoeGatherCombine,
    Embedding, ResidualAdd, Cast,
    ChunkedCrossEntropy, KlToTeacher,
}
```

- Forward kernels are the existing ones: the tape records which op ran with which saved tensors; it does not
  fork the forward implementation (one implementation per idea, [`numerics_and_quant.md`](./numerics_and_quant.md)
  §6.4).
- Backward kernels are new and each is one WGSL template plus one CPU reference plus a parity test plus a
  finite-difference gradient check on tiny shapes.
- Recompute is a property of a tape segment: a layer boundary marks a checkpoint, and the backward pass replays
  the segment's forward before applying its backward. This is what bounds activation memory (§2.3).
- **The backward pass stops at the earliest adapter-bearing layer.** In QLoRA every parameter below the lowest
  adapter is frozen, so propagating `dx` further produces nothing any step can consume. The tape records the
  index of the lowest trainable layer and truncates there. This is not a micro-optimisation: with adapters on
  the upper half of the stack it removes half the backward work _and_ half the retained activations, so the
  truncation point is an input to the §2.1 plan and appears in its breakdown — a user who targets only the last
  layers must see the smaller number and be admitted on hosts that the full-depth plan would refuse.
- The CPU reference path is a complete trainer on its own for tiny models; it is how gradient checks run in CI
  without a GPU.

### 4.3 Backward kernel inventory

| Kernel                                                          | Produces                                                                        | Notes                                                                                                                                                                  |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gemm_f32` (`NN`, `NT`, `TN`)                                   | the workhorse for every `dA`, `dB`, `dx`                                        | does not exist today; `gemm.tmpl.wgsl` is int4-dequant only. Subgroup / cooperative-matrix variants are an optimisation behind the same interface, not a prerequisite  |
| `lora_backward`                                                 | `dA = s·Bᵀ·dy·xᵀ`, `dB = s·dy·(Ax)ᵀ`, `dx += s·Aᵀ·Bᵀ·dy`                        | the only parameter gradients in QLoRA                                                                                                                                  |
| `qmv_transposed_4bit`, `qmm_transposed_4bit`                    | `dx = Wᵀ·dy` through a frozen 4-bit projection                                  | propagates through frozen layers to earlier adapters and through `gather_qmv` for frozen experts; the packed layout makes the access pattern the hard part — see below |
| `rmsnorm_backward`, `rmsnorm_gated_backward`, `l2norm_backward` | `dx`, and `dweight` only when the norm weight is trainable (it is not in QLoRA) |                                                                                                                                                                        |
| `rope_backward`, `mrope_backward`                               | rotation transposed (incl. partial `rotary_dim` NeoX M-RoPE)                    |                                                                                                                                                                        |
| `swiglu_backward`, `silu_backward`, `gelu_backward`             | elementwise                                                                     |                                                                                                                                                                        |
| `gqa_q_gate_backward`, `fused_kda_gate_backward`                | `d(q_proj_and_gate)` sigmoid gate backward; KDA $\alpha_t, \beta_t$ gates       | required for `edge0-9b` and `edge0-35b` Hybrid KDA+GQA layers                                                                                                          |
| `attention_gqa_backward`, `attention_mla_backward`              | `dq`, `dk`, `dv` with the online-softmax recomputation                          | the hardest kernels in the inventory; the MLA variant works in the latent space so that the expanded keys are never materialised, matching the forward                 |
| `kda_chunk_backward`, `short_conv1d_backward`                   | the hybrid layers' gradients (recurrent $S_t$ + gated-delta chunk backward)     |                                                                                                                                                                        |
| `router_topk_backward`                                          | straight-through gradient to the gate logits for the selected experts           | experts stay frozen; this only carries `dx`                                                                                                                            |
| `embedding_backward`                                            | `dE` for trainable embeddings (§5 only)                                         | WGSL has no float atomics: implemented as sort-by-token-id followed by a segmented reduction, never as a racy accumulate                                               |
| `chunked_cross_entropy`                                         | loss and `dlogits` per position chunk, fused with the softmax backward          | never materialises the full `seq × vocab` tensor (§2.3)                                                                                                                |
| `kl_to_teacher`                                                 | KL against sparse top-k teacher logits with a renormalised tail                 | distillation loss (§5.2)                                                                                                                                               |
| `adamw_step`, `global_norm`                                     | fused optimizer update; the norm for clipping                                   | one dispatch per parameter tensor                                                                                                                                      |

**The transposed 4-bit matmul is the load-bearing kernel of this track, and its access pattern is a design
decision, not an implementation detail.** `Affine4` packs eight nibbles per `u32` along the input dimension with
one `scale` / `bias` per `GROUP_SIZE = 64` consecutive _input_ elements
([`format.rs`](../../crates/flm-quant/src/format.rs)). The forward `qmv` walks a row and is perfectly coalesced.
The backward needs `dx = Wᵀ·dy`, which walks a _column_: consecutive threads would touch nibbles one packed row
apart, each landing in a different group and re-reading a different `scale` / `bias` per element — the worst
pattern the layout admits, on the kernel that every frozen layer invokes once per step. The kernel therefore
dequantises a tile into workgroup shared memory and transposes it there, so global reads stay row-major and each
group's scale is read once per tile instead of once per element. A materialised transposed copy of the weights
is explicitly rejected: it would double resident weight bytes and break the mmap-immutable invariant the whole
track depends on. The tile shape is a named constant, and the parity test must cover the ragged cases
(`in_features` / `out_features` not a multiple of the tile), because that is where a transpose kernel fails.

### 4.4 Training-mode forward

- Per-position logits exist only chunk by chunk (§2.3); the engine exposes a `forward_hidden_states` that
  returns the final hidden state for every position and leaves the `lm_head` projection to the loss kernel.
- Causal masking, right-padding, and sequence packing with per-sequence position resets share the prompt-plan
  machinery the multimodal tokenizer introduced rather than a second batching layer.
- The forward runs at the inference precision policy ([`numerics_and_quant.md`](./numerics_and_quant.md) §6.2):
  f32 activations and accumulation. Mixed precision is an optimisation to be enabled by a parity test, not a
  default.

### 4.5 Loss, optimizer, schedule

- `ChunkedCrossEntropy` with `ignore_index` for prompt tokens and optional label smoothing; `KlToTeacher` for
  distillation; both reduce to a scalar loss plus the hidden-state gradient inside the chunk.
- `AdamW` with f32 master parameters and two f32 moments per adapter parameter; `DecoupledWeightDecay`; the
  schedule is a closed enum (`Constant`, `LinearWarmupCosine { warmup_steps }`, `LinearWarmupLinearDecay`).
- Gradient clipping by global norm; gradient accumulation across micro-batches so that the effective batch is
  a schedule choice while the memory plan is fixed by the micro-batch.
- Every random decision (shuffle order, dropout if ever enabled, initialisation) is drawn from a `fast_rands`
  generator seeded from the job record, so a run is reproducible from its checkpoint.

### 4.6 The data pipeline

A Rust-only dataset layer: `JsonlSftDataset` reads chat-formatted examples, renders them through the same
`ChatTemplate` the inference path uses (so training and serving formats cannot drift), tokenises with
`flm-tokenizer`, masks prompt tokens with `ignore_index`, packs to `max_seq_len`, and shuffles with a
`fast_rands` permutation. It streams from disk in bounded windows; it never loads the corpus into memory.
A `TokenBinDataset` (pre-tokenised `u32` file plus an index) serves distillation and head training.

### 4.7 Adapter I/O and merging

- **Format:** PEFT-compatible — `lora_A.weight` / `lora_B.weight` per target under the HF module path, plus an
  `adapter_config.json` with `r`, `lora_alpha`, `target_modules`, and the base model digest. The existing
  loader gains the ability to read `alpha / r` from that file; the compile-time `LORA_SCALE` becomes the
  default for adapters that carry no config, and is reported as such.
- **Compatibility with the existing adapter files** (`lora_{tier}.safetensors`) is kept: the loader accepts
  both layouts, and a one-shot `flm adapter convert` ([`adapter.rs`](../../crates/flm-train/src/adapter.rs)) rewrites the legacy layout through the §3.3 writer, retiring
  the former `convert_adapters_legacy.py` converter (removed from `scripts/`; last present at `182454f4`).
- **Merging** is `W' = dequant(W) + s · B · A` followed by re-quantisation with the §3.1 quantizer, tensor by
  tensor, into a new checkpoint through the writer. Merging is a `quantize`-class job with the same plan and
  the same eval gate; the unmerged adapter remains the default at runtime because it keeps base weights
  shareable across sessions ([`docs/architecture.md`](../architecture.md) §4).

### 4.8 Execution class and admission

`ExecutionClass` gains a `TrainLora` member whose feasibility floor is the inference floor plus adapter
parameters, moments, and the activation working set from §2.3, with `max_seq_len`, `rank`, `micro_batch`, and
the set of target modules as plan inputs. Host tiers that cannot admit the smallest useful configuration report
that at plan time. Thermal and battery gating follow §2.4.

### 4.9 Surfaces and durability

- CLI: `flm finetune --base <ckpt> --data <jsonl> --out <adapter_dir> --rank 16 --alpha 32 --targets attn,dense
--max-seq-len N --micro-batch B --steps S [--plan-only] [--resume <job>]`.
- `ChatApp::finetune(request)` runs as a durable async task: progress (step, loss, throughput once recorded,
  memory in use vs cap), cancel, pause, and **resume after process death** from the last step checkpoint, which
  is written through the §3.3 writer into the job's directory and referenced from the durable ledger of
  [`async_task_lifecycle.md`](./async_task_lifecycle.md) §8. The Flutter "Adapters" screen lists adapters,
  starts jobs from a form that shows the plan, and activates an adapter for a conversation; the CLI exposes the
  same through `flm adapter list|activate|deactivate|convert|merge`.
- An agent tool for launching training is deliberately out of scope for this track: it would be a
  `Permission::Dangerous` operation with a long-running cost the user must consent to per job, and the human
  surfaces above cover the use case.

### 4.10 Verification

1. **Gradient checks** for every backward kernel: central finite differences on the CPU reference at tiny
   shapes, relative error bounded by a named constant, run in CI without a GPU; the device kernel is then held
   to parity with the reference.
2. **Loss-decrease test** on a `TinyModelSpec` model: a fixed dataset, a fixed seed, a fixed number of steps,
   asserting the final loss is below the initial loss by a margin recorded from the first green run.
3. **Merge parity**: outputs of `(base + unmerged adapter)` and `(merged and re-quantised base)` agree within
   the tolerance the eval gate allows, on the tiny fixture.
4. **Offline reference**: one development-time golden produced by a PEFT run on the same tiny fixture and
   dataset (dumped like the tokenizer goldens, with its command and library versions in the fixture metadata);
   the in-tree trainer must match its loss curve within a named tolerance. The golden is an input file, never a
   runtime dependency.
5. **Resource proof**: an integration test with a deliberately small `JobResourceLimits` asserts the job pauses,
   checkpoints, and terminates with `ResourceCapExceeded` before the guard in `mem_guard.rs` trips.

### 4.11 Adapter identity is part of the cache key

An active adapter changes every hidden state it touches, so KV entries produced under one adapter are not
reusable under another, nor under none. The `RadixKvCache` and the durable prefix cache therefore include the
**active adapter digest** (or an explicit `none`) in their key, alongside the model identity already there.

This is a correctness requirement rather than a tuning choice, and it is the one failure in this track that
would never surface as an error: without it, activating an adapter mid-session serves attention over states
computed by a different model and produces fluent, plausible, quietly wrong tokens. No test that only checks for
crashes or for well-formed output will catch it, which is why it is normative here and not left to §8.

The same digest gates warm-start, so switching adapters invalidates the affected prefix and is therefore a
deliberate, costly act — a further reason the unmerged adapter remains the runtime default only while it is
stable for the conversation (§4.7). Whether the active adapter is scoped per conversation or per session (§8)
decides _where_ the digest is read from, never _whether_ it enters the key.

## 5. Training smaller models

### 5.1 Milestone 1 — the prerouter head, in-tree

The prerouter head is the ideal first trainer: it is a two-layer MLP with an existing forward kernel, its
inputs are the engine's own routing traces (`hidden state ‖ one_hot(topk_t) ‖ one_hot(topk_{t-1})`, see
[`docs/architecture.md`](../architecture.md) §4.2), its label is the next layer's executed top-k, and its loss is a
multi-label binary cross-entropy. `flm train-head --traces <dir> --out prerouter.safetensors` runs entirely on
device within a budget a phone admits, and it replaces the external trainer named in
[`docs/prerouter.md`](../prerouter.md). The trace recorder is a `TapPoint` (§3.5) on the routing decision, writing
a `TokenBinDataset`. Acceptance is the existing oracle conformance harness plus a hit-rate comparison against the
shipped head on a held-out trace set, recorded with its command.

### 5.2 Milestone 2 — distillation from a streamed teacher

- **Teacher pass:** an inference session over a corpus writes, per position, the top-k logits and their indices
  (`k` is a plan input; the tail mass is stored once per position so the KL can renormalise) to a
  `TeacherLogitDataset` through the §3.3 writer. This is an inference job with the inference plan; the teacher
  is never resident together with the student.
- **Student pass:** a dense student (`Class D` in the engine's own vocabulary) trains with `KlToTeacher +
ChunkedCrossEntropy`; every parameter is trainable, so this milestone introduces `TrainableLinear` (f32 master,
  device-resident, with a gradient buffer) alongside `QuantLinear`, and `embedding_backward`.
- The student is written as a `Plain { bf16 }` checkpoint with an HF-compatible `config.json`, so it loads in
  the engine unchanged and can be quantised with §3.

### 5.3 Milestone 3 — a small student from scratch

Random initialisation from a `ModelSpec` (a closed enum of init schemes, seeded), the full backward through every
op in §4.3 including embeddings and the untied or tied `lm_head`, and a run-level checkpoint / resume. Dense
only; MoE student training remains out of scope on every target host (§1.3). Admission decides where this may
run; on the host classes of §1.2 that is desktop-class hardware.

### 5.4 Throughput primitives that training needs and inference does not

Genuine optimisations, each behind an interface that already has a correct reference implementation, so none
blocks correctness and each is adopted only once its parity test and its recorded run say so: subgroup or
cooperative-matrix acceleration for the float GEMM where the device offers it, a fused attention backward, and a
fused optimizer step.

**Activation memory is not in that list, and filing it there would be wrong.** The existing
[`ActivationArena`](../../crates/flm-model/src/arena.rs) is sized for exactly one decode step: it enforces a hard
`MAX_ARENA_BYTES_BUDGET` of 1 MiB with `ERR_ARENA_TOO_LARGE`, double-buffers the residual stream, and
_deliberately aliases_ the intra-layer regions so that every layer reuses the same bytes. A training forward
needs a hidden state per position and a retained `SavedTensors` set per recompute segment, which an aliased
arena cannot express at any size — at 24 layers, `HIDDEN_SIZE = 1536`, 2048 positions and f32 activations the
retained set is roughly three orders of magnitude over that budget. A training-mode allocation path is therefore
a **prerequisite** of §4.4, not a later refinement: [`ArenaPolicy`](../../crates/flm-model/src/arena.rs)
(`ArenaPolicy::DecodeAliased` vs. `ArenaPolicy::TrainingRetained`) and [`TrainingRetainedArena`](../../crates/flm-model/src/arena.rs)
are selected at graph construction, with the 1 MiB ceiling (`MAX_ARENA_BYTES_BUDGET`) kept as an asserted
invariant of `DecodeAliased` alone — it must never be raised to buy training headroom, because that ceiling is
what keeps the decode path's memory behaviour honest — and the training allocation sized from the §2.1
`ResourcePlan` so that it is refused at admission rather than discovered as `ERR_ARENA_TOO_LARGE` mid-step
(verified by `crates/flm-model/tests/test_arena_policy.rs`, `L74.G.1`).

## 6. Milestone order

```mermaid
flowchart TD
    W["3.3 safetensors writer"] --> Q["3.1 quantizer kernels + 3.4 flm quantize"]
    P["2.1 ResourcePlan + 2.2 caps + watchdog"] --> Q
    Q --> E["3.6 flm eval gate"]
    Q --> S["3.2 Affine8 / Mxfp4 / Fp8 / KV precision"]
    E --> C["3.5 calibration taps, GPTQ / AWQ"]
    P --> T["4.2 flm-train tape + 4.3 backward kernels"]
    T --> L["4.5 – 4.9 QLoRA finetune, adapter I/O, merge"]
    Q --> L
    T --> H["5.1 prerouter head trainer"]
    L --> D["5.2 distillation"]
    D --> F["5.3 student from scratch"]
```

The order is chosen so that every step ships something usable: the writer alone retires `flm repack` for
in-tree output; the quantizer alone converts bf16 checkpoints on-device; the eval gate alone makes the shipped
quantisations auditable; the tape plus the head trainer alone removes the last external Python trainer.

## 7. Acceptance discipline

### 7.1 Per-kernel trio, plus one

Every kernel item in Track L74 is accepted only with: the WGSL template, the CPU reference, the parity test at
bounded shapes, and — for a backward kernel — the finite-difference gradient check. A parity test must be shown
red against a deliberately broken kernel once before it counts (the same red-before-green rule the browser track
uses).

### 7.2 Grep-shaped acceptance where possible

Because the shared tree is intermittently red from concurrent edits, every item carries at least one acceptance
clause that is answerable without a build: a symbol that must exist, a file that must exist, a `grep` that must be
empty. The build-dependent clauses are additional, never the only ones.

### 7.3 Real-checkpoint runs are manual and planned

Runs against real checkpoints happen one at a time, with `--plan-only` output pasted into the result record
first, on a host whose load average was checked, with the job's caps set below the host's free memory. Their
numbers go into [`benchmarks_results.md`](./benchmarks_results.md) with command, host, and date; nothing else
in the tree may cite them.

## 8. Resolved decisions

All four questions previously open here are decided below. Each records the reasoning and the observation that
would reopen it, so a later reader can overturn a decision on evidence rather than on taste. Follow-up work is
`TODO.md` Track L81.

### 8.1 Scale dtype: `f16`, with a mandatory subnormal guard

**Decision: `f16` scales and biases by default, escalating a tensor to `bf16` when any of its groups would be
subnormal in `f16`, recorded per tensor in the output metadata.**

The original framing implied a size/precision trade-off that does not exist: `f16` and `bf16` are both two
bytes, so storage cannot break the tie. Precision can. Every dequantised weight is `nibble × scale + bias`, so
the scale's relative error applies to all `GROUP_SIZE` weights in its group: `f16` carries 10 mantissa bits
(relative precision $2^{-11}$) against `bf16`'s 7 ($2^{-8}$), roughly eight times finer, against a 4-bit
quantisation step of $1/15$. `f16` is strictly better where it matters and costs nothing.

The real asymmetry is **range**. `f16`'s smallest normal is $2^{-14} \approx 6.10 \times 10^{-5}$; `bf16`'s is
$\approx 1.18 \times 10^{-38}$. A group whose weights all lie within roughly $\pm 5 \times 10^{-4}$ yields a
scale that is subnormal in `f16`, and WGSL permits an implementation to flush `f16` subnormals to zero — which
collapses all sixteen levels of that group onto its bias, silently and only on some devices.
[`quantize.rs`](../../crates/flm-quant/src/quantize/mod.rs) is `f16`-only today with no such guard, so this is a
live silent-corruption path rather than a hypothetical one. The quantizer knows every scale before it writes a
byte, so the guard is a deterministic pre-write check with no runtime cost, and it needs no new format:
[`dequant/mod.rs`](../../crates/flm-quant/src/dequant/mod.rs) already exposes both `dequant_row_f16` and
`dequant_row_bf16`.

The existing parity test cannot catch this: `fast_rands`-uniform inputs at bounded shapes essentially never
produce a subnormal group scale, so the guard requires its own adversarial fixture built from deliberately
tiny-magnitude groups. _Reopen if_ a recorded eval shows `bf16` scales matching `f16` within the gate on a real
checkpoint, which would make the guard's per-tensor escalation unnecessary complexity.

### 8.2 The browser tape: admitted by the plan, gated on async readback rather than on threads

**Decision: one target-agnostic tape; browser admission is the existing `ResourcePlan` against the tab budget,
with no separate browser policy. Fine-tuning stays refused in v1 because the plan refuses it, not because a
policy names it.**

"The `wasm32` worker cannot spawn threads" is not the binding constraint, because the tape never wanted threads:
`crates/flm-train/Cargo.toml` depends on no `rayon`, no `tokio`, and no threading crate, and takes `flm-ops`,
`flm-model`, and `gpu-compute` with `default-features = false` — already the wasm-viable configuration.

The binding constraint is **readback**. `WgpuBuffer::read_bytes` deliberately hard-errors on `wasm32`, and the
async seam (`ComputeDevice::enqueue_read` / `poll_read`) exists but is unwired. A training step reads back its
loss and its global gradient norm, so on `wasm32` the step loop must drive the async seam exactly as the decode
loop must. Two further browser facts are therefore normative, not optional: the tape runs in the dedicated
worker and never on the main thread, and every step boundary checkpoints to OPFS, because a tab may be frozen
or bfcached mid-step with no warning. Finally, `flm-train` joins the `wasm32` check matrix so that "the tape is
portable" is compiled rather than asserted. _Reopen if_ the async seam proves unable to sustain a step loop at
a usable rate in a real tab.

### 8.3 Adapter activation is a conversation property, seeded by a config default

**Decision: the active adapter is persisted on the conversation record; `[session].default_adapter` seeds new
conversations. It is not a session-global switch.**

Three independent arguments agree. **Cache locality:** the adapter digest is already part of the prefix-cache
key (§4.11), so a session-scoped adapter would invalidate every conversation's prefix on every switch, while a
conversation-scoped one invalidates only its own. **Trajectory faithfulness:** a conversation records what a
specific model produced, so resuming or replaying one under a session adapter chosen later would silently
reproduce it under a different model — the same reasoning that already makes model overrides per-conversation.
**Precedent:** the codebase already uses exactly this shape for execution mode, where a config default seeds a
per-scope value, and matching it avoids inventing a second pattern.

Today `AdapterIdentity` exists only in [`flm-runtime`](../../crates/flm-runtime/src/prefix_cache/cache.rs) and
is reachable through `flm-ffi`'s session API, with no field on `SessionState` — de facto session-scoped. The
decision is therefore a concrete, small piece of persistence work, not a refactor. _Reopen if_ users turn out to
want one adapter applied across every conversation at once, which would argue for a session override layered
above the per-conversation value rather than replacing it.

### 8.4 Teacher top-$k$: default 128, but the binding rule is recorded coverage

**Decision: `top_k` defaults to 128, is written into the dataset header, and the teacher pass records the
coverage it actually achieved; a run whose coverage falls below the configured floor fails and names the $k$
that would meet it.**

A fixed guess is the wrong shape of answer because the right $k$ is a property of the teacher and the corpus,
not of the design. What the design can fix is that the choice be **measured and auditable on the first real
run** instead of argued.

The storage term is exact and follows from the existing layout in
[`distil.rs`](../../crates/flm-train/src/distil.rs) — `topk_indices` as `U32`, `topk_logits` as `BF16`, one
`f32` tail mass per position — giving $6k + 4$ bytes per position: 388 B at $k = 64$, 772 B at $k = 128$, and
1540 B at $k = 256$. The default of 128 is chosen on that storage fact alone, keeping a corpus of one million
positions under a gibibyte of scratch; it is explicitly **not** a quality claim, and none is made here until a
run records one. The teacher pass writes the mean and low quantile of retained mass $(1 - \texttt{tail\_mass})$
into the dataset metadata, which turns the default into a measurement the first time it is used. `top_k` already
exists in the dataset header, and a student run must refuse to mix datasets whose $k$ differs. The plan's
`scratch_disk_bytes` term is $\text{positions} \times (6k + 4)$, so $k$ is visible at admission rather than
discovered when the disk fills.

## 9. Unified On-Device Training, Post-Training & Teacher-Student Studio

### 9.1 Synthesis with `llama.cpp` (`ggml-opt` & `llama_opt_init`) and Where `flm-train` Advances Beyond It

`llama.cpp` (`ggml/src/ggml-opt.cpp`, `src/llama-context.cpp::opt_init`, `llama.cpp/examples/training/finetune.cpp`)
establishes three clean structural ideas that `flm-train` adopts directly:

1. **Unified `ParamFilter` Predicate (`ParamFilterMode`)**: Instead of separate engines for LoRA vs. selective
   layer tuning vs. full-parameter pre-training, a single parameter-selection predicate marks which tensors in
   the model graph require gradients (`Tape::register_param`):
   - `ParamFilterMode::AttentionAndRouterLora` — marks `LoraDelta` pairs $(A, B)$ on resident attention
     projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), shared experts, and MoE router gates (`gate.weight`).
   - `ParamFilterMode::SparseActiveExpertLora` — adds paged per-expert LoRA adapters $(A_e, B_e)$ loaded only for
     experts routed in the current micro-batch.
   - `ParamFilterMode::LayerStreamedFullParam` — marks layer weights one layer at a time during reverse-order
     layer traversal for fused backward-optimizer updates (`LOMO` / `GaLore`).
   - `ParamFilterMode::AllParameters` — marks all weights (including `tok_embd` and `lm_head`) for from-scratch
     pre-training (`run_pretrain_job` / `plan_student_from_scratch` in `crates/flm-train/src/pretrain/mod.rs` and `crates/flm-train/src/student/scratch.rs`, replacing the retired `train_student_from_scratch` helper) or resident compact-model full fine-tuning.
2. **Three-Stage Step Execution (`ForwardGraph` $\to$ `BackwardGradAccum` $\to$ `OptimizerStep`)**:
   Micro-batches of size `n_ubatch` accumulate gradients over `opt_period = n_batch / n_ubatch` micro-steps
   before applying the optimizer step (`AdamW`, `GaLoreAdamW`, or `LomoSgd`), decoupling effective batch size
   from peak activation memory.
3. **Sliding-Window Sharded `OptDataset`**: Raw text, code repositories, or serialized chat trajectories are
   tokenized into overlapping windows of `seq_len` with configurable stride (`seq_len / 2`), deterministic
   PRNG shard permutation, and an automatic validation split (`val_split`).

Where `llama.cpp` hits a hard wall on consumer hardware — requiring `LLAMA_LOAD_MODE_NONE` (disabling `mmap` so
all weights reside in writable FP32/FP16 memory, needing ~24 GB just for a 1B dense model), disabling
FlashAttention backward, and materializing full `[batch, seq_len, vocab]` logits — `flm-train` advances the
architecture with four bounded-memory invariants:

| Bottleneck in `llama.cpp` (`finetune.cpp`)                         | `flm-train` Bounded-Memory Solution                                                                                                       |
| :----------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| `LLAMA_LOAD_MODE_NONE` loads entire model into writable RAM        | Base `.flm` remains **4-bit `mmap` / `O_DIRECT` streamed**; updates go to `LoraDelta` or a Copy-on-Write `.flm.delta` page overlay        |
| Full `[seq, vocab, f32]` logits materialized ($\sim 1\text{ GiB}$) | **`chunked_cross_entropy_loss`** (§2.3) reduces loss & $\nabla_{\text{hidden}}$ in position chunks without ever allocating full logits    |
| `FLASH_ATTN_EXT` disabled during training ($O(T^2)$ memory)        | Tiled online-softmax attention backward recomputes block scores from saved `(Q, K, V, L_m)` tiles in $O(T)$ working memory                |
| All $L$ layers' gradients & Adam moments held simultaneously       | **Per-layer checkpointing (`TrainingRetainedArena`) + `LOMO`/`GaLore` layer-streamed step** bounds backward memory to $O(1\text{ layer})$ |

### 9.2 Four On-Device Training & Post-Training Workflows

1. **Post-Training from Recent Conversations (`flm finetune --from-conversations`)**:
   - Curates high-signal turns directly from the local `trajectories.redb` store without exporting data off-device:
     - **SFT Trajectory Harvesting**: Selects assistant turns where tool calls succeeded (`exit_code == 0`),
       verification gates passed, or the user accepted code diffs / starred the turn, applying loss masks so
       gradients are computed strictly on assistant completion and tool-call tokens (`label_mask = 1`), never
       on user prompts or raw tool stdout (`label_mask = 0`).
     - **Ensemble & Regenerate Preference Tuning (`DPO` / `ORPO`)**: When the user runs an Ensemble Split Turn
       (`MultiBranchDecodeGroup`) and selects a winning branch—or edits/regenerates an assistant reply—the
       winner and rejected branch form a natural `(prompt, y_win, y_lose)` preference pair trained via
       reference-free Odds-Ratio Preference Optimization (`ORPO`) or anchored `DPO` (where the frozen 4-bit
       base model _is_ the zero-extra-memory reference policy $\pi_{\text{ref}}$!).
2. **On-Device Teacher $\to$ Student Playground (`flm distil`)**:
   - Enables interactive experimentation with teacher models on-device:
     - **Phase 1 (Teacher Harvest)**: A large streamed MoE (`Large` tier, e.g. 30B-A3B) or configured cloud
       teacher (`LargeCloud`) runs inference over selected conversations or workspace files and writes sparse
       top-$K$ (`K = 128`, `772 B/position`) distributions to `.distil.bin`.
     - **Phase 2 (Student Alignment)**: A fast resident model (`Tiny` 0.5B–1.5B or `Small` 8B) trains against
       the harvested `.distil.bin` using `alpha * sparse_kl_loss + (1 - alpha) * chunked_ce_loss`, turning a
       small instant-response model into a domain specialist calibrated by the larger teacher.
3. **Streamed MoE & Dense Fine-Tuning (`flm finetune`)**:
   - Supports `ParamFilterMode::AttentionAndRouterLora`, `ParamFilterMode::SparseActiveExpertLora`, and
     `ParamFilterMode::LayerStreamedFullParam` (`LOMO` / `GaLore`).
4. **From-Scratch Pre-Training (`flm pretrain` / `flm-train::student`)**:
   - Initializes a fresh dense or micro-MoE checkpoint from an `ArchitectureSpec` (`ScaledNormal` with
     $1/\sqrt{2L}$ residual projection scaling) and streams `OptDataset` token shards (`TokenBinDataset` or
     live-tokenized workspace folders) with live tokens/s telemetry, validation perplexity, and sample generation.

### 9.3 CLI Surface (`flm`)

```text
# 1. Post-train an adapter from recent high-signal conversations (SFT or ORPO/DPO)
flm finetune --model <checkpoint.flm> --from-conversations --min-rating starred_or_accepted \
  --mode <sft|orpo|dpo> --param-filter <attn-router-lora|sparse-expert-lora|lomo-full> \
  --out <adapter_or_overlay.safetensors> [--plan-only]

# 2. On-device Teacher -> Student distillation playground
flm distil --teacher <large_moe.flm> --student <small_dense.flm> \
  --prompts <conversations_or_jsonl> --top-k 128 --kl-alpha 0.7 \
  --out <distilled_student.flm> [--plan-only]

# 3. Pre-train a compact dense or micro-MoE model from scratch on a local corpus
flm pretrain --arch <nano-15m|micro-moe-120m|compact-350m|spec.json> \
  --corpus <dir_or_token_bin> --seq-len 1024 --steps 5000 \
  --out <pretrained.flm> [--plan-only]
```

### 9.4 Anti-Clutter UI Architecture: Model List (`ModelManagerScreen`) & Settings Studio

To keep the main Chat and Composer surfaces completely uncluttered while making post-training, teacher-student
distillation, fine-tuning, and pre-training effortless to discover and use, the UI follows a **two-anchor
progressive disclosure pattern**:

1. **Primary Anchor — Per-Model `Tune / Distil` Action in the Model List (`ModelManagerScreen`)**:
   - Every installed model card in the Model List (`ModelManagerScreen`) exposes a compact **`Tune / Distil`**
     button (`model_card_tune_button_<id>`) alongside a top bar **`Training & Distillation Studio`** action
     (`model_manager_open_training_studio_button`).
   - Tapping `Tune / Distil` on any model opens the **`ModelTrainingStudioModal`** pre-bound to that checkpoint
     as the target Student / Base model.
2. **Secondary Anchor — Settings $\to$ Models & Backends (`AdaptersScreen`)**:
   - The LoRA & Adapters section in Settings links to the same `ModelTrainingStudioModal` and lists all trained
     personal adapters, conversation-post-trained checkpoints, and distilled students with one-click activation
     or KL-gated checkpoint merge.
3. **Four Focused Studio Tabs inside `ModelTrainingStudioModal`**:
   - **`Post-Train from Chats`**: Curates recent conversations (`Succeeded Tool Trajectories`, `Accepted Diffs`,
     `Ensemble Split-Turn Winners for DPO/ORPO`), shows the exact conversation/turn count and token budget, and
     trains a personalized session adapter.
   - **`Teacher → Student Lab`**: Side-by-side Teacher picker (`ActiveTierRoster`) and Student picker, top-$K$
     coverage preview (`128 top-k`), and two-phase rollout + KL distillation progress.
   - **`Fine-Tune (`QLoRA`/`MoE`/`LOMO`)`**: Selects `ParamFilterMode` (`Attention + Router QLoRA`,
     `Sparse Active-Expert MoE LoRA`, or `Layer-Streamed Full-Param LOMO`), rank $r$, and workspace corpus.
   - **`Pre-Train from Scratch`**: Architecture preset picker (`Nano-15M Dense`, `Micro-MoE-120M`,
     `Compact-350M`), live parameter/memory estimator, and real-time loss curve + sample generation preview.
   - **Always-Visible Pre-Flight `ResourcePlan` Bar**: Every tab displays the live closed-form `ResourcePlan`
     (`Host RAM Peak`, `Device VRAM Peak`, `Scratch Disk`, and `Admitted / Refused` badge) before the user clicks
     **Start Training Job**.

### 9.5 Testing, Parity & Verification Matrix

Every capability in §9 is gated by six deterministic verification tiers:

| Tier                                                                 | Scope                                                                                                                             | Verification & Acceptance Invariant                                                                                                                                                                                                                                                                                                                   |
| :------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **T1 — Finite-Difference & `ParamFilterMode` Gate**                  | `crates/flm-train/src/finetune/mod.rs`                                                                                            | Verifies analytical gradients $\nabla_\theta \mathcal{L}$ against central finite differences $[\mathcal{L}(\theta + \epsilon e_i) - \mathcal{L}(\theta - \epsilon e_i)]/(2\epsilon)$ (`rel_err < 1e-3`) across all 4 `ParamFilterMode` variants; verifies frozen tensors receive exact `0.0` gradient.                                                |
| **T2 — WGSL GPU vs. Host Reference Parity**                          | `crates/flm-train/src/backward/mod.rs`, `crates/flm-train/src/moe_lomo_trainer/mod.rs`                                            | Verifies bit-reproducible/bounded parity (`max_abs_diff < 1e-4`) between WGSL backward shaders and host reference kernels for `qmm_transposed_4bit`, `rmsnorm_backward`, `rope_backward`, `swiglu_backward`, `chunked_cross_entropy_backward`, and layer-streamed `StreamedMoeTrainer::step_micro_batch` (`ParamFilterMode::LayerStreamedFullParam`). |
| **T3 — Trajectory SFT Loss-Mask & ORPO/DPO Monotonicity**            | `crates/flm-train/src/dataset.rs`                                                                                                 | Asserts `label_mask == 0` on user prompts and tool stdout (`0.0` gradient leakage), and proves strict 8-step loss decrease + log-odds margin increase on `MultiBranchDecodeGroup` preference pairs.                                                                                                                                                   |
| **T4 — Streamed MoE Sparse-Expert LoRA & `LOMO` Memory Cap**         | `crates/flm-train/src/adapter.rs`, `crates/flm-train/src/moe_lomo_trainer/mod.rs`                                                 | Asserts peak RSS and device allocation stay strictly below `ResourcePlan::host_bytes_peak` ($O(1\text{ layer})$ working set), and verifies that only routed top-$k$ expert adapters $(A_e, B_e)$ mutate per micro-batch.                                                                                                                              |
| **T5 — Teacher $\to$ Student Distillation & From-Scratch Pre-Train** | `crates/flm-train/src/distil.rs`, `crates/flm-train/src/pretrain/mod.rs`, `crates/flm-train/src/student/mod.rs`                   | Verifies `.distil.bin` header records retained top-$K$ probability mass $(1 - \text{tail\_mass})$ at $K=128$ (`772 B/pos`), and proves monotonic validation perplexity & KL reduction for both `run_two_phase_teacher_student_distil` and `run_pretrain_job` (`Nano-15M`, `Micro-MoE-120M`).                                                          |
| **T6 — Flutter Studio & Storage Analyzer Widget Suite**              | `app/test/features/model/model_training_studio_sheet_test.dart`, `app/test/features/project/storage_analyzer_workbench_test.dart` | Verifies `Tune / Distil` entry points in `ModelManagerScreen` and `AdaptersScreen`, live `ResourcePlan` admission/CLI preview across all 4 Studio tabs, and `.jj` + live model cache GC in `StorageAnalyzerWorkbench`.                                                                                                                                |
