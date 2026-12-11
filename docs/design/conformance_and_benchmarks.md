# Conformance and Benchmarks

## 9. Testing strategy

Testing is not a phase at the end; each layer's tests are part of that layer's definition of done.

### 9.1 Level 0 — `gpu-compute` (no model)

Unit tests per feature from §4.3, plus the lavapipe CI path (VK-24) and a micro-benchmark suite whose
numbers feed back into engine constants.

### 9.2 Level 1 — kernel parity vs the in-Rust CPU reference

For every kernel: random inputs (several shapes, including non-multiples of the workgroup size and
degenerate sizes 0/1), assert `rel_l2(gpu, cpu) < 1e-5` for f32.
`proptest` for shape/dimension fuzzing. **No GPU required for the CPU reference's own tests** — the CPU
reference is itself tested against closed-form results (e.g. `erf` against a table).

### 9.3 Level 2 — kernel parity vs MLX golden vectors

`scripts/dump_tokenizer_golden.py` and the retired Python MLX golden generator (`dump_golden.py`) dump input/output pairs for each op on **real
checkpoint tensors** into `crates/flm-testkit/src/golden.rs`, committed as small fixtures (or generated on demand
and gitignored).

Tolerances, chosen deliberately:

| Comparison                                   | Metric           | Tolerance | Rationale                                              |
| -------------------------------------------- | ---------------- | --------- | ------------------------------------------------------ |
| Rust CPU f32 ↔ Rust GPU f32                 | rel-L2           | `1e-5`    | same math, different order of accumulation             |
| Rust f32 ↔ MLX bf16 (single op)             | rel-L2           | `5e-3`    | bf16 has ~8 bits of mantissa                           |
| Rust f32 ↔ MLX bf16 (full 24-layer forward) | rel-L2 on logits | `2e-2`    | errors compound over 24 layers                         |
| Greedy token sequence, 64 tokens             | exact match      | ≥ 62/64   | divergence after a near-tie is expected and acceptable |
| Dequant of a real expert tensor              | max abs          | `0`       | the format must be read _exactly_ right                |

> [!NOTE]
> We deliberately do **not** chase bit-identity with MLX. The Python design doc treats bit-identity as the
> contract because it re-uses MLX's own kernels. We are writing new kernels in a different precision, so the
> honest contract is _distributional agreement_ plus _exact agreement on the quantisation format_.

Every tolerance above is a named constant in
[`crates/flm-testkit/src/tolerance.rs`](../../crates/flm-testkit/src/tolerance.rs) — see §9.14.1 for the
constant-to-row mapping. The table and the code are checked against each other by eye today; §9.14.1 lists
the test that must make that mechanical.

### 9.4 Level 3 — the layer-by-layer parity harness (`flm verify`)

#### This is the most valuable test in the project and should be built early — before the model is finished

1. The retired Python side-car (`dump_trace.py`) ran the MLX engine on a fixed prompt and dumped, per layer:
   post-`input_layernorm`, attention output, post-`post_attention_layernorm`, router logits, selected expert
   indices + weights, MoE output, residual out. Plus final logits.
2. `flm verify` runs the Rust engine on the same prompt, **injecting the Python hidden state at the input of
   layer _k_** and comparing layer _k_'s outputs. This isolates the error to a single layer instead of
   watching garbage accumulate.
3. Report: a table of `rel_l2` per tensor per layer, with the **first** layer exceeding tolerance highlighted.

Also compares expert-index sets per layer — a routing mismatch is a discrete, unambiguous signal.

> [!IMPORTANT]
> **The CPU-only scope note that stood here has been superseded, and the replacement is narrower.** As of
> the revision audited on 2026-09-17 the harness carries a **`gpu_rel_l2: Option<f64>`** column
> ([`crates/flm-engine/src/verify.rs:55`](../../crates/flm-engine/src/verify.rs)), populated from
> `LayerVerifier::verify_layer_gpu` when the backend is Vulkan
> ([`crates/flm-cli/src/cmd/verify.rs:167`](../../crates/flm-cli/src/cmd/verify.rs)). So I3 in §9.10 is
> **partially** built. What remains true and dangerous: `gpu_rel_l2` is `None` whenever the GPU harness
> fails to initialise (`try_init` returns `Ok(None)` for `BackendKind::Cpu`,
> `crates/flm-cli/src/cmd/verify.rs:75`) or a dispatch errors (the error is logged with `tracing::warn!`
> and swallowed into `None`, `crates/flm-cli/src/cmd/verify.rs:129`), and
> `LayerParityReport::is_within_tolerance` treats `None` as a pass via `is_none_or`
> ([`crates/flm-engine/src/verify.rs:69`](../../crates/flm-engine/src/verify.rs)). **A report where every
> `gpu_rel_l2` is `None` is indistinguishable from a green GPU run in the pass/fail verdict.** The
> acceptance criterion in §9.14.4 therefore requires a non-`None` count, not a verdict.

### 9.5 Level 4 — GPU graph structural validation

While Level 3 verifies numeric correctness, the GPU execution graph requires its own structural validation to
prevent data races and hazards. The pipeline must be exercised under `VK_LAYER_KHRONOS_validation` with
`VK_EXT_debug_utils` — and, specifically, with **synchronisation validation** enabled — to verify that
compute-to-compute barriers are correctly placed. A graph might output the right numbers out of sheer timing
luck while harbouring read-after-write hazards; the validation layer test makes this deterministic.

#### 9.5.1 Determinism is a correctness property, not a nicety

> [!CAUTION]
> **A wrong kernel is wrong the same way every time. An answer that changes between runs is never a maths
> bug** — it is a read of memory nothing wrote, a missing barrier, an aliased scratch region, or a descriptor
> resolved to the wrong offset. The two classes need completely different tools, so classifying the failure
> is the _first_ diagnostic step, before any hypothesis about a kernel.

**Learned the hard way (2026-09-15).** Greedy decode of a single token produced seven different top tokens
across seven runs of an unchanged binary — 12783, 101461, 366, 5404, 198, 220, 614 — against a CPU reference
that returned the correct token every time at `rel_l2 = 2.25e-3`. One of those seven runs was correct. Had
the parity suite been run once and believed, a memory-aliasing bug would have been recorded as a fix.

Two consequences, both binding:

1. **Greedy decode is bit-deterministic.** Identical inputs, weights and device state must produce identical
   logits — within a process and across processes. Reductions may reassociate between _different_ devices or
   subgroup widths (§9.3 tolerances cover that), but never between two runs of the same build on the same
   device. This is asserted by a test, not assumed.
2. **A single green parity run is not evidence.** Any parity result on the GPU path is reported as _N_
   consecutive identical runs, or it is not reported. This follows directly from Golden Rule 14: one green
   run out of seven is a 1-in-7 coin flip described as a verification.

The generalisation for the reader who arrives later: when the GPU disagrees with the CPU, **measure the
variance before debugging the mean**.

This is also why §9.11.5 requires a dispersion statistic rather than a mean: the same discipline that catches
a nondeterministic kernel catches a benchmark quoted from one lucky run.

### 9.6 Level 5 — streaming equivalence

With `--resident` (load all 3.9 GB of experts into GPU memory — needs a big machine, or a truncated
3-layer model) vs streaming: **`rel_l2 < 1e-6`**, since it is the same weights through the same kernels.
Any difference is a slot-indexing or eviction bug. This is the test that catches the "gate/up swapped" and
"row misalignment" class of bug that bit the Python version.

A **synthetic tiny model** (2 layers, 8 experts, hidden 64) generated by a script makes this runnable in CI
in under a second, and makes eviction pressure testable (slots = 3, experts = 8 forces thrashing).

> [!WARNING]
> **An unpopulated slot pool is silently equivalent to zeroed weights.** When residency is `Streaming`, absent
> experts resolve to the overflow slot (§7.2, Trap T8), which reads zeros by design. A graph recorded before
> its experts are resident therefore executes every MoE layer against zero weights and still completes without
> error, producing plausible-looking garbage rather than a failure. The equivalence test above is what
> distinguishes the two, and it is why the residency state a graph was recorded under must be asserted, never
> inferred from whether a pool object happens to exist.

In §1.6 terms this is the **class R vs class S** equivalence test, and it is the only test that proves the
"one code path, two operating points" claim. §9.12 requires both runs to record their class so a pair of
numbers can never be compared across operating points by accident.

### 9.7 Level 6 — the ultimate test

```text
flm run models/edge0-8b --prompt "<fixed prompt>" --greedy --max-tokens 128
```

vs the same through the Python pipeline. Success = coherent text and ≥ 62/64 greedy-token agreement.
Plus a small prompt suite (code, reasoning, multilingual, long-context) reviewed by eye and snapshotted.

### 9.8 Level 7 — performance and memory regression

`flm bench` emits JSON: tok/s (prefill and decode), peak host RSS, peak GPU allocated bytes, expert cache
hit rate, prerouter hit rate, MB read from disk per token, per-kernel milliseconds.
CI asserts against a committed baseline with a tolerance band. The §2.7 memory budget becomes a **hard**
ceiling once L9.5 asserts it against the real model — today nothing does, so §2.7 is still a target (§2.7).

The emitted schema is [`BenchmarkReport`](../../crates/flm-cli/src/cmd/bench/types.rs) and the committed
baseline is [`benches/baseline.json`](../../benches/baseline.json). §9.11 specifies the provenance header
that must accompany it before any of those numbers may be published, and §9.15 records what that file
actually contains today.

> [!IMPORTANT]
> §9.11/§9.16 govern numbers that are **published**. Numbers that a **test asserts on** are governed by the
> anti-pattern register in
> [`agentic_loop_optimality.md`](agentic_loop_optimality.md) §6 (MA-1…MA-7, re-derived 2026-09-21): an
> estimator may not be its own witness, a GPU test may not set `force_cpu = true`, an absent device is an
> _environment_ outcome rather than a pass, fixtures carry signal instead of being `Model::zeros`, both
> sides of a speedup run the same number of times on the same device with identical setup inside the timed
> region, counts come from real counters, and library code contains no benchmark generator. A regression
> test that violates MA-1…MA-7 is not a weaker gate than §9.8 — it is a fabricated one.

### 9.9 Robustness

Fuzz the safetensors header parser (`cargo-fuzz`). Assert clean errors — never panics, never UB — for
truncated files, absurd offsets, missing tensors, wrong shapes, and a wrong-architecture `config.json`.

### 9.10 Introspection — reading the machine while it runs

§9.2–§9.4 all share one blind spot: they observe **kernels in isolation** and **logits at the end**, and
nothing in between on a real checkpoint. `flm verify` (§9.4) was a _CPU_ harness for most of its life — it
proves the reference math is right and, in the `BackendKind::Cpu` configuration, cannot read a single device
buffer. So when every kernel passes its parity test and the 24-layer graph still emits garbage, the defect is
by construction in the one region no tool observes.

Closing that gap is a design requirement, not tooling polish. The following five facilities are ordered by
value per unit of effort; each is independently useful and none requires the others.

|        | Facility                                                                                                                                                       | Answers                                                                                                                 | Home                        |
| ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- | --------------------------- |
| **I1** | **Scratch arena poisoning** — fill the arena with a signalling NaN pattern between layers in debug builds, and record every `(region, offset, len)` allocation | Read-before-write, and two recorders disagreeing on a region's offset                                                   | `flm-model` scratch arena   |
| **I2** | **Tensor tap** — a named-stage registry on `ForwardParams`; a tapped stage gets a copy-to-host-visible inserted after it and its contents written out          | _Which stage first diverges_, on the real model                                                                         | `flm-model` recorder        |
| **I3** | **GPU↔CPU layer ladder** — extend `flm verify` to run both paths per layer and add a `gpu_rel_l2` column to the existing table                                | Turns "the logits are wrong" into "layer 7 attention is wrong" in one run                                               | `flm-engine` verify harness |
| **I4** | **Dispatch trace** — one structured record per dispatch: kernel key, grid, push constants, and each binding's `(buffer, offset, size)`                         | Diff two runs; under §9.5.1 any difference **is** the bug                                                               | `gpu-compute`               |
| **I5** | **Barrier audit** — from I4's binding records, assert every read-after-write pair between dispatches is separated by a barrier                                 | Structural proof rather than inspection; complements §9.5's sync validation with something that runs without the layers | `gpu-compute`, debug builds |

**I3 status, re-derived 2026-09-17:** the `gpu_rel_l2` column exists
(`crates/flm-engine/src/verify.rs:55`, populated at `crates/flm-cli/src/cmd/verify.rs:170`). It compares the
GPU layer output against the **CPU residual output** (`LayerGpuVerificationPair { h_in, cpu_residual_out }`,
`crates/flm-cli/src/cmd/verify.rs:123`), not against the Python reference directly. The remaining work is the
`None`-is-a-pass hole described in §9.4 and covered by the acceptance criterion in §9.14.4.

Design constraints on all of the above:

- **Zero cost when off.** These sit in the decode loop, which Golden Rule 16 forbids allocating in. Taps and
  traces compile out or short-circuit on a branch that is never taken in a release run; I1 and I5 are
  debug-only. A facility that costs throughput when disabled will be disabled permanently and then rot.
- **Selection is by name, never by editing code.** Stage names are declared `const` in the module that
  records them (§4) so that a tap, a log line and a test all refer to the same identifier and a typo fails to
  compile. Env-var names follow the same rule.
- **Output is machine-diffable.** I2 and I4 exist to be compared — between two runs (§9.5.1), or against the
  §9.4 Python trace. Human-readable-only output would mean re-deriving the comparison by eye each time,
  which is the failure mode §9.4 was built to eliminate.
- **The CLI is the product surface.** `flm inspect --trace` exposes I2/I3 so future debugging needs no
  recompile and no test harness. Debugging affordances that live only in `#[cfg(test)]` are unavailable at
  precisely the moment a user reports that generation is incoherent.

> [!TIP]
> The ordering is deliberate. **I1 alone converts an entire class of defect** — scratch aliasing and offset
> disagreement, which is exactly the 2026-09-15 bug — **from non-deterministic garbage into an immediate NaN
> at the offending region.** Prevention at the arena is cheaper than detection at the logits.

---

### 9.11 The Measurement Provenance Record (MPR)

> [!IMPORTANT]
> **A number without a complete MPR may not be published.** Not in a README, not in a doc, not in a commit
> message, not in a TODO sign-off, not in a chat report. This is the rule that the fabricated comparison
> table in §9.15.3 violated, and the rule whose mechanical enforcement is specified in §9.16.

An MPR answers six questions about a number: **on what hardware**, **against what driver**, **from what
build**, **by what command**, **at what operating point**, and **over how many samples with what spread**.
Any one of them missing makes the number unattributable, and an unattributable number is indistinguishable
from an invented one.

#### 9.11.1 What exists today, and the delta

**Re-verified 2026-09-21 — the MPR type landed.** `MeasurementProvenanceRecord` now exists at
`crates/flm-cli/src/cmd/bench/mpr.rs:189`, is carried on the report as `BenchmarkReport::mpr`
(`crates/flm-cli/src/cmd/bench/types.rs:208`) alongside `operating_point` (`:211`), `measured_h` (`:214`) and
`io_identity` (`:217`), is populated by `collect_measurement_provenance`
(`crates/flm-cli/src/cmd/bench/provenance.rs:358-456`), and is covered by
`crates/flm-cli/tests/test_bench_measurement_provenance.rs`:

```text
$ rg -l '\bMeasurementProvenanceRecord\b' crates/ -g '*.rs'
crates/flm-cli/src/cmd/bench/provenance.rs
crates/flm-cli/tests/test_bench_measurement_provenance.rs
crates/flm-cli/src/cmd/bench/mpr.rs
crates/flm-cli/src/cmd/bench/types.rs
```

The delta table below was written against the **older** [`Provenance`](../../crates/flm-cli/src/cmd/bench/types.rs)
sub-record (`crates/flm-cli/src/cmd/bench/types.rs:132`, collected by `collect_provenance` at
`crates/flm-cli/src/cmd/bench/provenance.rs:149`), which still exists and still has eleven fields. Read the
table as _the gaps the MPR was built to close_, and confirm each row against `mpr.rs` before quoting it —
rows marked **No** that `mpr.rs` now covers are a documentation bug, not a code gap.

| Requirement                     | Present today?                                                                                                         | Evidence                                                                |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Host CPU model                  | Yes — `cpu_model`, read from `/proc/cpuinfo`                                                                           | `bench/provenance.rs:67`                                                |
| OS / kernel                     | Yes — `os_kernel_version`, read from `/proc/sys/kernel/osrelease`                                                      | `bench/provenance.rs:92`                                                |
| GPU device name                 | Yes — `vulkan_driver_name`, from `DeviceInfo::name`                                                                    | `bench/provenance.rs:156`                                               |
| GPU vendor/device ID            | Yes — `vulkan_device_id`                                                                                               | `bench/provenance.rs:157`                                               |
| **Driver version**              | **No.** `DeviceInfo::driver_version: u32` exists and is never copied into the record                                   | `crates/gpu-compute/src/vulkan/context/info.rs:49`, populated at `:313` |
| **ICD identity**                | **No.** `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` are not captured                                                        | absent from `bench/provenance.rs`                                       |
| **Device kind**                 | **No.** `DeviceInfo::kind` (`Cpu` for Lavapipe) is not copied                                                          | `crates/gpu-compute/src/vulkan/context/info.rs:21`                      |
| Git commit                      | Yes — `commit_sha` from `VERGEN_GIT_SHA`                                                                               | `bench/provenance.rs:11`                                                |
| **Working-tree dirty flag**     | **No.** A dirty tree is recorded as if it were the commit                                                              | absent                                                                  |
| **Build profile**               | **No.** `release` vs `dev` is not recorded                                                                             | absent                                                                  |
| Exact command line              | Yes — `command`, from `std::env::args()`                                                                               | `bench/provenance.rs:167`                                               |
| **Sample count**                | **No.** `BenchmarkReport` has no `n`                                                                                   | `bench/types.rs:186`                                                    |
| **Warmup count**                | **No** in the report. `BenchmarkProtocolSpec::warmup_tokens` exists but is not embedded                                | `bench/protocol.rs:99`                                                  |
| **Dispersion statistic**        | **No.** Every metric is a bare `f64` from a single run                                                                 | `bench/types.rs:191`–`:207`                                             |
| **Execution class / host tier** | **Yes, since 2026-09.** `ExecutionClass`/`HostTier`/`ExecutionPlan` are in `flm-common`, surfaced via `OperatingPoint` | `crates/flm-common/src/plan/mod.rs`, `:213`, `:564`, `:986`; see §9.12  |
| **Slot-pool size**              | **No.** `BenchOptions::slots` is consumed and discarded                                                                | `bench/types.rs:328`                                                    |

`Provenance::is_populated` (`bench/types.rs:172`) checks eight of the eleven fields and **does not check
`command`**, so a record with no command line passes the completeness predicate today.

#### 9.11.2 The MPR contract — what must be recorded, and why

> [!IMPORTANT]
> **The field list lives in the code, not here.** The authority is
> [`MeasurementProvenanceRecord`](../../crates/flm-cli/src/cmd/bench/mpr.rs) at
> `crates/flm-cli/src/cmd/bench/mpr.rs:189`, with `MPR_SCHEMA_VERSION`, `Measured<T>`, `HostIdentity`,
> `DeviceIdentity`, `BuildIdentity`, `Invocation`, `SamplingPlan`, `Statistic` and `Dispersion` beside it in
> the same module. This section previously carried a ~190-line verbatim copy of those structs; it was
> removed on 2026-09-21 because `mpr.rs` now ships them, and two copies of one schema is the §4
> single-source-of-truth violation that this whole chapter exists to prevent. **The code is authoritative
> and this document must not restate the field list.** What follows is the _contract_ the schema serves —
> design, which belongs here.

An MPR is a tree of small sub-records so each can be produced by the subsystem that owns the facts, and so
`missing_fields()` can name the dotted path of anything absent. Four things must be recorded, each because
omitting it has already produced a wrong number in this repository:

1. **Source identity: commit SHA _and_ a dirty flag.** A SHA alone is a lie whenever the working tree had
   uncommitted edits, which in this repo is the normal state. `build.dirty` exists so a record taken on a
   modified tree cannot be replayed as if it described the commit.
2. **Device and driver fingerprint, including the ICD.** Device name is not identity: the same name is
   produced by a discrete GPU and by a software rasteriser under a different loader. The record must pin
   `device_kind`, the decoded `driver_version`, and which of `VK_DRIVER_FILES` / `VK_ICD_FILENAMES` supplied
   the ICD — on this host every "GPU" number is Lavapipe unless that field says otherwise.
3. **Thermal and pressure state before and after the run.** A throughput figure from a cold device and one
   from a thermally-limited device are both correct and differ by more than any optimisation in this
   repository. Without the pre/post pair a regression is indistinguishable from a warm chassis.
4. **`sampling.sample_count`, the sampling unit, and the headline statistic.** A number whose `n` is unknown
   cannot be compared with anything; see §9.11.5 for which statistic and §9.11.4 for the gate.

Two typing rules are load-bearing and must survive any refactor of `mpr.rs`:

- **An unobtainable value is a variant, never a number.** `Measured<T>` is
  `Value(T) | Unavailable { reason } | PendingHardware { target: HardwareTarget }`. Writing `0` for a device
  property the code never read is the plausible-looking placeholder LOOP.md §5.4 forbids, and it is
  indistinguishable from a real zero.
- **`missing_fields()` is the publishing predicate.** It returns the dotted path of every required field
  that is empty, absent or a placeholder; an empty return is the _only_ condition under which the
  accompanying numbers may be published (§9.11.4). It must reject a surviving `null`, so a run that cannot
  read its own device identity cannot publish a number.

#### 9.11.3 The MPR on disk

One record per measurement session, written to `benches/mpr/<id>.json`, where `<id>` is
`<yyyymmdd>-<hhmmss>-<commit-sha-short>-<device-slug>`. Result tables reference that `id` and duplicate
nothing from it. **The `<id>` grammar and the one-record-per-session rule are normative here; the JSON body
is `serde` output of the shipped type and is not specified in this document.** Excerpt only:

```json
{
  "schema_version": 1,
  "id": "20260917-002400-6ea370da-llvmpipe",
  "device": { "device_name": "llvmpipe (LLVM 21.1.8, 256 bits)", "device_kind": "Cpu",
              "driver_version_raw": null, "icd_source": "VK_DRIVER_FILES", … },
  "build": { "commit_sha": "6ea370da…", "dirty": true, "profile": "release", … },
  "sampling": { "warmup_count": 0, "sample_count": 1, "sample_unit": "full-round", … }
}
```

> [!WARNING]
> The `sampling` block above is what `flm bench` produces **today**: `warmup_count: 0`, `sample_count: 1`.
> Under §9.11.5 that is not enough samples to publish a dispersion, and therefore not enough to publish a
> headline number. The record is still written — an honest record of an inadequate measurement is the point
> — and the publishing gate (§9.16, detection D4) rejects any table that cites it.
>
> `null` marks a field no command run on this host has produced a value for; `driver_version_raw` and
> `subgroup_size` are `null` because `collect_provenance` never reads them even though `DeviceInfo` exposes
> both (`crates/gpu-compute/src/vulkan/context/info.rs:49`, `:59`). They are **not** zeros. A literal
> `model_config_digest` is never written into an example: it is computed at run time from the checkpoint the
> run actually opened, and a pasted digest would be a fabricated identity.

#### 9.11.4 The publishing gate

```text
publishable(number) :=
      mpr.is_complete()
  AND mpr.sampling.sample_count >= 5
  AND number.dispersion.n == mpr.sampling.sample_count
  AND number.hardware_claim is consistent with mpr.device   (§9.16 detection D5)
```

A number failing any clause is written as one of:

- `[Pending Physical GPU Target]` / `[Pending Apple Silicon]` / `[Pending Android Handset]` — the hardware
  does not exist here.
- `[Unmeasured]` — the hardware exists, the measurement has not been run.
- `[Single-sample, not publishable — MPR: <id>]` — a real observation with `n < 5`, kept for the record and
  explicitly barred from any comparison, speedup, or capacity claim.

There is deliberately no fourth option.

#### 9.11.5 Which dispersion statistic, and why

**Report median + p95, alongside `n`, `min`, `max` and the IQR. Do not report a bare mean, and do not report
mean ± stddev.**

The justification is specific to what is being measured here, not a general preference:

1. **The distributions are right-skewed and bounded below.** A decode step has a floor set by the work it
   must do and no ceiling: a page-cache miss on an expert bundle, a compositor preemption, or an eviction
   storm adds tens of milliseconds to one sample. The mean tracks those tail events; the median tracks the
   behaviour of a typical token. Reporting both the median and the p95 reports both facts without letting
   either hide the other.
2. **Mean ± stddev implies a symmetric distribution that does not exist here.** `mean − stddev` on a skewed
   latency sample routinely lands below the physical floor, which tells the reader the summary is wrong but
   only if the reader checks. A p05/p95 pair cannot produce an impossible value because both are order
   statistics of real samples.
3. **The tail is the product requirement.** For an interactive decode loop the number a user experiences is
   the slow token, not the average token. p95 is the number that decides whether streaming feels smooth;
   §1.6's whole streaming design exists to control it.
4. **Exception for additive totals.** Bytes read per token, joules per token and expert-cache hit rate are
   ratios of accumulated counters over a whole run, not samples of a repeated event. For these, `Statistic::Mean`
   over the run is the correct headline — but the run must still be repeated `n >= 5` times and the
   across-run dispersion reported, because a counter ratio from one run says nothing about its stability.
5. **Exception for peaks.** Peak host RSS and peak device bytes are maxima by definition. `Statistic::Peak`
   is the headline; the dispersion across runs is still reported, because a peak that varies by 2× between
   runs is a defect report, not a measurement.

Minimum `n` is **5** for any published dispersion and **20** for any claim of the form "A is faster than B".
Below `n = 5` the p95 is an alias for the maximum and states nothing about the distribution.

### 9.12 Operating-point attribution (DESIGN §1.6)

> [!IMPORTANT]
> **A number without its operating point is unattributable, and therefore worthless.** `flm-8b` at
> `h = 0` moves 233 MiB/token; at `h = 0.99` it moves 2.3 MiB/token (DESIGN §1.6.2). Two decode-throughput
> figures a hundredfold apart can both be correct. Without the class, the tier and the pool size, there is
> no way to tell which one you are reading.

#### 9.12.1 The required fields

Every benchmark record carries an `OperatingPoint`:

```rust
/// The DESIGN §1.6 operating point a measurement was taken at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OperatingPoint {
    /// `S` streamed MoE, `R` resident MoE, or `D` dense (DESIGN §1.6.1).
    pub execution_class: ExecutionClass,
    /// `T0`–`T3`, derived from measured device memory, never from a marketing name (DESIGN §1.6.3).
    pub host_tier: HostTier,
    /// The measured byte count the tier was derived from, so the derivation can be re-checked.
    pub tier_basis_bytes: u64,
    /// Slot-pool capacity in expert bundles, as resolved (not as requested).
    pub slot_pool_size: u32,
    /// Prerouter prefetch depth in layers; `None` when the prerouter is disabled.
    pub prefetch_depth: Option<u32>,
    /// KV cache budget in tokens.
    pub kv_budget_tokens: u32,
    /// Measured expert-cache hit rate over the run, as a distribution (§9.13).
    pub measured_h: Dispersion,
}
```

| Field              | Source it must be read from                                                               | Failure mode if omitted                                                         |
| ------------------ | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `execution_class`  | The resolved plan, not the CLI flag — `R` is `S` with a pool that never evicts            | A resident run published as a streaming result; the I/O path is invisible in it |
| `host_tier`        | Derived from measured device memory at load                                               | A T3 workstation number read as a T0 phone capability                           |
| `tier_basis_bytes` | The byte count the derivation used                                                        | The tier cannot be re-checked, so a mis-derivation is permanent                 |
| `slot_pool_size`   | `ResidencyManager::num_slots()` (`crates/flm-stream/src/residency/mod.rs:317`) after load | `h` is uninterpretable; pool size is its dominant input                         |
| `prefetch_depth`   | The prerouter configuration actually in force                                             | Prefetch-off and prefetch-on runs get averaged together                         |
| `kv_budget_tokens` | The allocated KV budget                                                                   | Long-context and short-context numbers get compared                             |
| `measured_h`       | `StreamingMetrics::hit_rate()` sampled per token (§9.13)                                  | Every derived capacity claim becomes fiction — this is the 2026 `0.9375` defect |

#### 9.12.2 Current state — the plan type and the attribution both landed; reachability is the open gap

Re-verified **2026-09-21**. The earlier text of this subsection ("`OperatingPoint` does not exist") is
**false as of this date and has been replaced**. All four types exist:

```text
$ rg -n "(struct|enum) (ExecutionPlan|HostTier|ExecutionClass|OperatingPoint)\b" crates/ -g '*.rs'
crates/flm-common/src/plan/mod.rs:pub enum ExecutionClass {
crates/flm-common/src/plan/mod.rs:pub enum HostTier {
crates/flm-common/src/plan/mod.rs:pub struct ExecutionPlan {
crates/flm-common/src/plan/mod.rs:pub struct OperatingPoint {

$ rg -c "\bOperatingPoint\b" crates/ -g '*.rs' | wc -l
5
```

DESIGN §1.6.4's typed `ExecutionPlan` is **implemented**, and the attribution is now carried:
`ExecutionPlan::to_operating_point` (`crates/flm-common/src/plan/mod.rs`) populates an `OperatingPoint`
from the resolved plan plus `ResidencyManager::num_slots()`; `BenchmarkReport::operating_point`
(`crates/flm-cli/src/cmd/bench/types.rs:211`) carries it onto every record, built by
`crates/flm-cli/src/cmd/bench/provenance.rs:327-356`; `crates/flm-cli/tests/test_bench_operating_point.rs`
covers it. What remains open:

- **Reachability, not existence.** Attribution read from a plan production does not use would be worse than
  none. `policy::plan_with_config` **does** have non-test `src/` callers as of 2026-09-21
  (`crates/flm-engine/src/stream_init.rs`, `crates/flm-engine/src/memory_pressure.rs`), so `TODO.md`
  `L80.C.1`'s "no non-test caller" wording is stale; what it correctly flags is that CLI, engine-init and
  `flm inspect --plan` each re-derive slot sizing. Until one resolved plan is the single source, an
  `OperatingPoint` attests to a plan the run may not have executed.
- The defaults still contradict each other: the CLI doc comment says 256
  (`crates/flm-cli/src/main.rs`, and `crates/flm-stream/src/options.rs:19`), the benchmark protocol constant
  is `DEFAULT_BENCH_SLOTS: usize = 64` (`crates/flm-cli/src/cmd/bench/protocol.rs:57`), and the one
  committed baseline was produced with 8. Three pool sizes across the documentation, the protocol and the
  artefact.
- `benches/baseline.json` predates the field and still records `--slots 8` only inside its `command` string.
  A committed artefact without a populated `operating_point` is **not** retroactively attributed by the type
  existing; it must be re-measured or marked provisional.

**Acceptance criterion (one command).**
`rg -n 'operating_point' benches/baseline.json` is non-empty **and** `rg -rn 'plan_with_config' crates/ -g '!*/tests/*' -g '!*/benches/*'`
is non-empty. Both must hold before any number from `benches/` may be published under §9.11. Automating the
second is `FLM-BENCH-2`, tracked as **`L79.C.3`** (blocked on `L80.C.1`) in [`TODO.md`](../../TODO.md).

### 9.13 Measuring `h`, the expert-cache hit rate

`h` is the single most important number in this project (DESIGN §1.6.2). It was once a hardcoded `0.9375`
literal in the benchmark report, which made every capacity claim derived from it fiction. This section
specifies how it is measured so that never recurs.

#### 9.13.1 Definition and instrumentation point

`h` is defined by the code, not by prose:

```rust
// crates/flm-stream/src/residency_tickets.rs:264
pub fn hit_rate(&self) -> f64 {
    let total = self.cache_hits + self.cache_misses;
    if total == 0 { 0.0 } else { self.cache_hits as f64 / total as f64 }
}
```

Both counters are incremented in exactly one place, `ResidencyManager::lookup`
(`crates/flm-stream/src/residency/mod.rs:385`): a resident key increments `cache_hits`, an absent key
increments `cache_misses`, and a key that is **currently loading** increments **neither**. That third branch
matters and must be reported: under an active prerouter, an expert whose prefetch is in flight at lookup time
is counted in neither the numerator nor the denominator, so `h` measured with the prerouter on and `h`
measured with it off do not have the same denominator. `ResidencyManager::peek`
(`crates/flm-stream/src/residency/mod.rs:403`) deliberately does not touch the counters; anything that inspects
residency for logging must use `peek`, or it corrupts the measurement it is reporting on.

The denominator of a whole-run `h` is therefore the number of `lookup` calls, which for a streamed class-S
run should equal `k × L_moe × tokens` plus prefill lookups. **Assert that identity** — if the observed
denominator is not `8 × 23 × tokens + prefill`, either a layer is not consulting the cache or something is
looking up twice, and the hit rate is measuring the wrong population.

#### 9.13.2 Workloads

`h` is not one number. It is at least four, and reporting a single scalar is itself a defect.

| Workload            | Prompt                                                            | Tokens                                        | What it isolates                                           |
| ------------------- | ----------------------------------------------------------------- | --------------------------------------------- | ---------------------------------------------------------- |
| **W1 cold start**   | `PROMPT_EDGE0_8B` (`crates/flm-cli/src/cmd/bench/protocol.rs:18`) | first 32 decode tokens, pool empty at t=0     | The worst case a user sees on the first token of a session |
| **W2 steady state** | same prompt                                                       | tokens 33–232 after a 32-token untimed warmup | The number that governs sustained throughput               |
| **W3 long context** | `build_long_context_prompt()` (`protocol.rs:64`, ~3k tokens)      | 200 decode tokens                             | Whether a long prefill leaves a usefully warm pool         |
| **W4 multi-turn**   | 8 turns of the W1 prompt with growing history                     | 200 decode tokens per turn                    | Whether `h` degrades, improves or oscillates across turns  |

Each workload is run `n >= 5` times (§9.11.5). W1 requires a genuinely cold pool: construct a fresh
`ResidencyManager`, and drop the OS page cache for the checkpoint between repetitions, or the second
repetition of W1 is really W2 with extra steps.

#### 9.13.3 Reporting a distribution, not a point estimate

Sample `h` **per token**, not once at the end:

1. Snapshot `(cache_hits, cache_misses)` after every decode token.
2. `h_t = Δhits / (Δhits + Δmisses)` for token `t`. With `k = 8` and `L_moe = 23` the per-token denominator
   is 184 lookups, so `h_t` has a resolution of `1/184 ≈ 0.0054` — fine enough to be meaningful per token.
3. Publish `Dispersion { n, median, p05, p95, min, max, iqr }` over `{h_t}`, plus:
   - the **cumulative** `h` for the run (the counter ratio, which is what `hit_rate()` returns);
   - a **20-bucket histogram** of `h_t` over `[0, 1]`, so bimodality is visible;
   - the **token index at which the cumulative `h` first exceeds 90 % of its final value** — the warm-up
     length, which is the number that decides whether W1 or W2 describes a user's experience.

A single scalar `h` may appear in a summary line only when it is the cumulative counter ratio and is printed
beside its `n`.

#### 9.13.4 Validating the identity against the I/O counter

DESIGN §1.6.2 asserts `bytes/token = (1 − h) · k · B · L_moe`. That identity is a **prediction**, and the
measurement is only trustworthy once the prediction has been checked against an independent counter.

Geometry for `flm-8b`, derived from [`models/edge0-8b/config.json`](../../models/edge0-8b/config.json):

| Quantity                | Value                  | Source                                                                                                                            |
| ----------------------- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `hidden_size`           | 1536                   | `config.json` `"hidden_size": 1536`                                                                                               |
| `moe_intermediate_size` | 512                    | `config.json` `"moe_intermediate_size": 512`                                                                                      |
| `num_hidden_layers`     | 24                     | `config.json` `"num_hidden_layers": 24`                                                                                           |
| `first_k_dense_replace` | 1                      | `config.json` `"first_k_dense_replace": 1`                                                                                        |
| `L_moe`                 | 23                     | `24 − 1`; layer counts sum to `num_hidden_layers`                                                                                 |
| `k`                     | 8                      | `config.json` `"num_experts_per_tok": 8`                                                                                          |
| quant                   | 4-bit affine, group 64 | `config.json` `"quantization": { "group_size": 64, "bits": 4, "mode": "affine" }`                                                 |
| `B`                     | 1,327,104 B            | `3 × 1536 × 512 = 2,359,296` weights → `1,179,648` B at 4 bits, plus `36,864` groups × 4 B (bf16 scale + bf16 bias) = `147,456` B |

`B` matches the `1,327,104` quoted in DESIGN.md §1.6.2 exactly, which is the cross-check that the derivation
is the same one the design used.

The validation procedure, all three counters recorded in the same run:

1. **Software counter.** `StreamingMetrics::bytes_loaded` (`crates/flm-stream/src/residency_tickets.rs:237`),
   incremented at the four slot-load sites in `crates/flm-stream/src/prefetch.rs:174, 203, 232, 249` and the
   two in `crates/flm-engine/src/decode/helpers.rs:224, 330`. Reported per token by
   `crates/flm-cli/src/cmd/bench/mod.rs:90`, which divides by the **decode** token count only.
2. **Predicted value.** `(1 − h) × 8 × 1,327,104 × 23` bytes/token, using the cumulative `h` from §9.13.3.
3. **OS counter.** `read_bytes` from `/proc/self/io` on Linux, sampled before and after the timed window.
   This counts bytes actually fetched from the block device, so it excludes page-cache hits — which is the
   point: it is the only counter that can distinguish "we read it from disk" from "we read it from RAM
   someone else warmed". On macOS the equivalent is `rusage_info_v4.ri_diskio_bytesread` via
   `proc_pid_rusage`; where neither exists the field is `Measured::Unavailable { reason }`, never omitted.

Report all three and their two ratios. The acceptance criterion is **not** that they agree — it is that the
disagreement is explained:

- `bytes_loaded / predicted` should be `1.00` for a pure class-S routed-expert run. Deviations must be
  attributed before the number is published. Known candidate causes, each of which must be confirmed or
  excluded by instrumentation rather than argued: shared-expert bundles counted in `bytes_loaded`
  (`config.json` `"num_shared_experts": 1`), prefill-phase loads amortised over a decode-only denominator
  (`bench/mod.rs:90`), and slot-granularity rounding at the load sites.
- `os_read_bytes / bytes_loaded` should be `≈ 1.00` on a cold page cache and `≈ 0.00` on a warm one.
  A cold-cache run where the OS counter is near zero means the "streaming" path is not touching the disk at
  all, and any I/O conclusion drawn from that run is void.

§9.15.2 records what these three numbers look like for the one committed artefact, including a ratio that
does **not** currently reconcile.

#### 9.13.5 Tests that must exist

| Test                                                           | Asserts                                                                             | Status                                                    |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `test_residency_metrics_calculation_is_strictly_dynamic`       | `hit_rate()` is computed from counters, not a literal                               | Exists — `crates/flm-cli/tests/test_bench_dynamic.rs:103` |
| `test_bench_metrics_are_dynamic_across_different_token_counts` | The reported metrics move when the token count changes                              | Exists — `crates/flm-cli/tests/test_bench_dynamic.rs:47`  |
| `test_hit_rate_moves_with_slot_pool_size`                      | `h` at `slots = 8` is strictly less than `h` at `slots = 128` on the same workload  | **Missing** — proposed as `FLM-BENCH-3`                   |
| `test_lookup_denominator_matches_k_times_l_moe`                | Per-token `lookup` calls equal `k × L_moe`                                          | **Missing** — proposed as `FLM-BENCH-3`                   |
| `test_bytes_loaded_matches_identity_within_tolerance`          | `bytes_loaded` reconciles with `(1 − h)·k·B·L_moe` or fails with the residual named | **Missing** — proposed as `FLM-BENCH-4`                   |

Per LOOP.md §5.4, none of these may assert a fixed expected value. They assert that the number **moves** in
the direction the model predicts when the workload changes.

### 9.14 The conformance suite

The conformance suite is the numerical-parity contract against the Python/MLX reference. §9.3 gives the
tolerance philosophy; this section gives the operational specification an implementer builds from.

#### 9.14.1 Comparison points

The reference trace is produced by the retired Python `dump_trace.py` generator and consumed by
`flm verify` ([`crates/flm-cli/src/cmd/verify.rs`](../../crates/flm-cli/src/cmd/verify.rs)). Both sides agree on six per-layer tensors and two whole-model outputs:

| #   | Tensor           | Dumped at           | Compared as                                         | Why this boundary                                                 |
| --- | ---------------- | ------------------- | --------------------------------------------------- | ----------------------------------------------------------------- |
| 1   | `input`          | `dump_trace.py:112` | injected, not compared                              | The injection point that isolates layer `k` from its predecessors |
| 2   | `input_norm`     | `dump_trace.py:116` | `input_norm_rel_l2` (`flm-engine/src/verify.rs:45`) | Isolates RMSNorm and its epsilon from everything downstream       |
| 3   | `attn_out`       | `dump_trace.py:120` | `attention_rel_l2` (`verify.rs:47`)                 | Isolates MLA, RoPE and the KV cache layout                        |
| 4   | `post_norm`      | `dump_trace.py:127` | `post_attn_norm_rel_l2` (`verify.rs:49`)            | Separates a residual-add defect from a norm defect                |
| 5   | `mlp_out`        | `dump_trace.py:151` | `mlp_rel_l2` (`verify.rs:51`)                       | Isolates routing, gather and the expert GEMV from attention       |
| 6   | `residual_out`   | `dump_trace.py:158` | `residual_out_rel_l2` (`verify.rs:53`)              | The layer's contract with the next layer                          |
| 7   | `expert_indices` | `dump_trace.py:143` | `expert_indices_matched: bool` (`verify.rs:57`)     | Routing is discrete: this is a yes/no signal, never a tolerance   |
| 8   | `logits`         | `dump_trace.py:181` | rel-L2 on the full vocab vector                     | The end-to-end numeric result                                     |
| 9   | `greedy_tokens`  | `dump_trace.py:188` | exact token-sequence agreement                      | The end-to-end product-visible result                             |

`router_logits` and `expert_weights` are dumped (`dump_trace.py:144`–`:145`) and are **not** consumed by the
Rust side — `LayerTraceData` (`crates/flm-cli/src/cmd/verify.rs:34`) has no field for either. A router-weight
defect that leaves the top-k set unchanged is therefore invisible to the current harness. Closing that is
`FLM-BENCH-5`.

#### 9.14.2 Tolerances, per dtype, with the rationale for each

Every value below is a named constant; the doc does not get to disagree with the code.

| Comparison                                 | Constant                             | Value  | Defined at        | Rationale                                                                                                                                                                                         |
| ------------------------------------------ | ------------------------------------ | ------ | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rust CPU f32 ↔ Rust GPU f32               | `TOL_CPU_GPU_F32`                    | `1e-5` | `tolerance.rs:4`  | Identical arithmetic, different reduction order. f32 has 24 mantissa bits (~`6e-8` ulp); `1e-5` allows ~170 ulp of accumulated reassociation over a 1536-wide reduction and nothing more          |
| Rust CPU f16 ↔ Rust GPU f16               | `TOL_CPU_GPU_F16`                    | `1e-3` | `tolerance.rs:7`  | f16 has 11 mantissa bits (~`5e-4` ulp); one ulp of disagreement per element is expected, an order of magnitude more is a defect                                                                   |
| Rust f32 ↔ MLX bf16, single op            | `TOL_MLX_OP_BF16`                    | `5e-3` | `tolerance.rs:10` | bf16 has 8 mantissa bits (~`4e-3` ulp). The tolerance is a single ulp of the _reference's own_ precision — tighter would be testing bf16's rounding, not our kernel                               |
| Rust f32 ↔ MLX bf16, 24-layer forward     | `TOL_MLX_FORWARD_LOGITS`             | `2e-2` | `tolerance.rs:14` | Per-layer bf16 error compounds. `5e-3 × √24 ≈ 2.4e-2` under a random-walk assumption; `2e-2` is that bound, and error growing _faster_ than `√depth` means a systematic bias rather than rounding |
| Greedy token agreement, 64 tokens          | `TOL_GREEDY_TOKENS_MIN_64`           | `62`   | `tolerance.rs:17` | ≥ 62/64. Two divergences are the expected consequence of near-ties in the logit vector; three is a routing or numeric defect (see §9.14.3)                                                        |
| Dequant of a real expert tensor            | `TOL_DEQUANT_REAL_EXPERT_MAX_ABS`    | `0.0`  | `tolerance.rs:20` | Max-abs, exactly zero. The quantisation format is a bit-level contract: any nonzero difference means we are reading the file wrong, and a tolerance would hide it                                 |
| Streaming ↔ resident (class S ↔ class R) | `TOL_STREAMING_EQUIVALENCE`          | `1e-6` | `tolerance.rs:23` | Same weights, same kernels, different slot indices. Nothing in the data path may change, so the tolerance is f32 noise only                                                                       |
| Absorbed MLA ↔ expanded MLA               | `TOL_MLA_FORM_EQUIVALENCE`           | `1e-4` | `tolerance.rs:26` | Algebraically equivalent, different contraction order over a 512-wide latent                                                                                                                      |
| Tier-1 coprocessor top-8 set agreement     | `TOL_COPROCESSOR_TOP8_AGREEMENT_MIN` | `0.95` | `tolerance.rs:29` | Jaccard index over the selected expert set; a requantised predictor is allowed to disagree on the eighth expert                                                                                   |

The metric for all rel-L2 rows is `rel_l2(a, b) = ‖a − b‖₂ / (‖b‖₂ + 1e-12)` (`tolerance.rs:39`) — relative
to the **reference** norm, so the tolerance means the same thing regardless of activation scale.

> [!CAUTION]
> `flm verify` does **not** use any of these constants. It applies a single
> `DEFAULT_VERIFY_TOLERANCE: f64 = 1e-4` (`crates/flm-cli/src/cmd/verify.rs:20`) uniformly to every tensor in
> `LayerParityReport::is_within_tolerance`. That is tighter than `TOL_MLX_OP_BF16` for bf16 comparisons and
> looser than `TOL_CPU_GPU_F32` for f32 ones — wrong in both directions, for different reasons. Wiring the
> per-comparison constants into the harness is `FLM-BENCH-6`.

#### 9.14.3 The greedy-token agreement criterion

Stated precisely, because "≥ 62/64" alone is ambiguous:

1. Both engines decode **greedily** (temperature 0, no top-k, no top-p, no repetition penalty) from the same
   prompt with the same tokenizer output. If the two tokenisations of the prompt differ, the run is void —
   report the tokenizer difference and stop; a token-agreement number computed over different prompts means
   nothing.
2. Agreement is counted over the first **64** generated tokens, position by position, **without**
   re-synchronisation: once the sequences diverge the subsequent contexts differ, so positions after the
   first divergence are counted as they fall and are not excused.
3. Pass is `matches >= TOL_GREEDY_TOKENS_MIN_64` (62).
4. Every divergence is reported with the **logit margin** at that position — `logit[ours] − logit[theirs]`
   from our own logit vector. A divergence at a margin below `1e-3` is a near-tie and is the expected cause
   of the two permitted mismatches. A divergence at a margin above `1e-1` is a numeric defect wearing a
   near-tie's clothing, and fails the run **even if the total is ≥ 62**. This second clause is the one that
   stops a real bug from hiding inside the tolerance.

#### 9.14.4 What a failure report looks like

`flm verify --json` emits one object per run. The human-readable form is the same data as a table.

```json
{
  "mpr": "20260917-002400-6ea370da-llvmpipe",
  "reference": { "source": "mlx", "trace_path": "models/edge0-8b/golden_trace.json" },
  "verdict": "fail",
  "first_failing_layer": 7,
  "gpu_columns_populated": 24,
  "gpu_columns_total": 24,
  "layers": [
    {
      "layer": 7,
      "input_norm_rel_l2": 3.1e-6,
      "attention_rel_l2": 4.7e-2,
      "post_attn_norm_rel_l2": 4.8e-2,
      "mlp_rel_l2": 5.1e-2,
      "residual_out_rel_l2": 5.0e-2,
      "gpu_rel_l2": 5.0e-2,
      "expert_indices_matched": true,
      "tolerance_applied": { "attention_rel_l2": 5e-3 },
      "first_exceeded": "attention_rel_l2"
    }
  ],
  "greedy": {
    "matched": 58,
    "of": 64,
    "divergences": [{ "position": 12, "ours": 366, "theirs": 198, "logit_margin": 0.42 }]
  }
}
```

Four rules the report must obey:

1. **The first failing layer is named at the top level.** A 24-row table where the reader has to find the
   first red cell is how a layer-7 defect gets diagnosed as a layer-23 defect.
2. **The first exceeded tensor within that layer is named.** Downstream tensors in the same layer inherit the
   error and their values are consequences, not evidence.
3. **`gpu_columns_populated` is reported next to `gpu_columns_total`.** Because
   `is_within_tolerance` treats `gpu_rel_l2: None` as a pass (`crates/flm-engine/src/verify.rs:69`), a run
   where the GPU harness silently failed to initialise produces a green verdict with zero GPU evidence.
   `gpu_columns_populated == 0` with a `"verdict": "pass"` is a **failed** run for acceptance purposes.
4. **`expert_indices_matched: false` outranks every rel-L2 figure.** Routing is discrete; if the expert sets
   differ, the activation differences below it are explained and the tolerances are noise.

Per §9.5.1, any GPU-path parity result is reported as _N_ consecutive identical runs. The report therefore
carries the MPR id, and `N` comes from `mpr.sampling.sample_count`.

### 9.15–9.16 Results and the anti-fabrication gate — see `benchmarks_results.md`

The honest current-results section and the `scripts/check_fabrication.py` specification live in
[`benchmarks_results.md`](benchmarks_results.md), split out of this file to keep both below the 1200-line
limit. They are not optional reading:

- **§9.15 — What has actually been measured on this host.** The measured host identity with the command for
  every fact; the single committed end-to-end artefact and the two internal-consistency checks it fails; the
  literal fabricated comparison table that was removed from this document and why each cell was
  inadmissible; and the status table separating measured from `[Pending Physical GPU Target]`,
  `[Pending Apple Silicon]` and `[Pending Android Handset]`.
- **§9.16 — The anti-fabrication gate.** The full specification of `scripts/check_fabrication.py`
  (TODO L39.4): eight detections, the round-number rule, the hardware-contradiction rule, the exit-code
  contract and the acceptance set it must flag.

### 9.17 Verification Levels V0–V8 (`Track L146.E.1`)

Parity work in `Tracks L140`–`L146` labels every test with one of nine verification levels: V0 unit,
V1 property and fuzz, V2 kernel parity, V3 model parity, V4 differential oracle, V5 entry-point
end-to-end, V6 protocol replay, V7 quality and V8 performance. An item closes only with a V5 or V6 test;
V4, V7 and V8 results carry an MPR (§9.11); V8 numbers live only in `docs/roadmap/TODO_benchmarks.md`.
The level table, harnesses and binding rules are in
[`llama_cpp_parity_ecosystem.md`](llama_cpp_parity_ecosystem.md) §9.

---

---

## 12. Open questions

**Resolved during design** (recorded so nobody re-litigates them):

| Question                                                | Answer                                                                                                                                                          |
| ------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Adapter prerouter heads vs in-checkpoint `mlp.pregate`? | **Adapter file.** The baked tensors never bind (module is named `prerouter`, loaded with `strict=False`) and `pregate_inference: false`. Skip them, save 96 MB. |
| Prerouter owner → consumer mapping?                     | Owners **7…22**, consumers **8…23**. `start_layer = 7` names the first _owner_, not the first consumer.                                                         |
| What does the stager hand to the consumer?              | **Raw logits**, re-selected downstream with `sigmoid_group` and **no `expert_bias`**. Indices are extracted separately, host-side, only to drive prefetch.      |
| MLA KV cache format?                                    | The MLX reference caches expanded per-head K/V; **we cache the compressed latent** (8.9× smaller) — and at decode we never expand it at all (§6.9).             |

### Decided, and the measurement that could overturn it

> [!CAUTION]
> **A second decision table appeared in `DESIGN.md` on 2026-09-15 asserting that questions 1–11 were already
> settled empirically** — including "4-bit saved 360 MB, top-1 accuracy unaffected", "hand-rolled BPE passed
> byte-exact streaming boundary fuzz tests" and "pure Rust matched minijinja output 100 % on golden trace".
> No artefact backs those numbers: `benches/` holds only `baseline.json`, `comparison.md` and
> `llamacpp_dense_baseline.json`, and the sole occurrence of "360 MB" in the repository was that table. The
> table has been removed and the claims are recorded here as **claims**. L32 either produces the artefact or
> the claim is withdrawn — this repository has already published one fabricated benchmark table (L0.25), and
> a second would not be an accident.
>
> Two of those assertions also contradict decisions on this page: templating is **`md-tmpl`**, not a
> hand-written pure-Rust renderer, and prompt-lookup speculation is **off pending measurement**, not
> "declined after empirical evaluation on 8b". The "matched minijinja 100 %" claim was, however, true and
> reproducible — it was verified on 2026-09-16 (18 tests, 7 differential cases) and then **captured as golden
> fixtures so the dependency could be deleted**.

Nothing below is genuinely undecided. Each row states **the decision that holds today**, the measurement
that is allowed to change it, and the TODO item that runs that measurement. A question with a default is a
question a newcomer can implement against; a question without one stalls the build.

Every measurement named in the right-hand column is subject to §9.11: it produces an MPR or it does not
count as having been run.

| #   | Question                                                                                                                                                  | Decision today                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | Measurement that could overturn it                                                                                                                                                                                                            |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | `feature_topk` source: `"executed"` (per `PrerouterSpec`) or `"teacher"` (the `PREROUTER_FEATURE_TOPK` env default that currently wins in the ling path)? | **`"executed"`, and the disagreement itself is a bug**: when the spec and the environment disagree the loader **fails loudly** instead of letting an env var silently decide numerics (§3 config rule)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | L32.1 — prefetch hit rate and expert-selection agreement against the MLX reference on the golden prompt set; higher hit rate at equal agreement wins                                                                                          |
| 2   | Tokenizer: depend on the `tokenizers` crate, or keep the bespoke BPE?                                                                                     | **Bespoke `flm-tokenizer`.** `tokenizers` drags a large tree, is awkward on `wasm32`/`no_std`, and streaming detokenisation needs exact control we would otherwise be borrowing. `tokenizers` stays a **dev-dependency** as a differential oracle                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | L32.2 — differential agreement on the conformance corpus; a divergence we cannot fix cheaply reopens the dependency question                                                                                                                  |
| 3   | Chat template: `minijinja`, or hand-write the renderer?                                                                                                   | **Neither — [`md-tmpl`](https://crates.io/crates/md-tmpl), and `minijinja` is removed outright.** The same engine that renders every prompt (§13.9), and the same family as `wgsl-tmpl` for shaders: we template with our own typed engines. A checkpoint's HF Jinja template is converted **offline, at repack time**, into a typed `.tmpl.md`, and an unsupported construct fails the repack loudly rather than mis-rendering a conversation on a phone. **No Jinja engine ships, and none builds** — not even as a test oracle, because a dev-dependency is how a banned crate comes back. The differential was retired in favour of committed golden renders under `crates/flm-tokenizer/tests/fixtures/chat_template/`, captured at the moment the differential last passed on all seven cases; `scripts/check_dependencies.py` rejects `minijinja` in every manifest section and in `Cargo.lock` | L32.3 — re-derive the goldens independently with `transformers` offline (L32.11), closing the one circularity: they were captured from our own renderer while it agreed with a Jinja engine                                                   |
| 4   | MLA prefill: where is the absorption crossover?                                                                                                           | **`M ≈ 170`, computed from the §2.1 layout** — absorb below it, expand-and-reuse above it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | L32.4 — sweep `M` on Apple and desktop backends. If chunked prefill (§16.9) keeps typical chunks below the measured crossover, prefill and decode collapse onto the same absorbed kernel and `mla_prefill` becomes a reference implementation |
| 5   | Keep `lm_head` 4-bit on GPU (120 MB) or dequantise?                                                                                                       | **Keep 4-bit** with a fast GEMV                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | L32.5 — accuracy delta on the conformance corpus plus decode latency and resident bytes; dequantise only if accuracy moves measurably                                                                                                         |
| 6   | Does `VK_EXT_external_memory_host` (VK-26) work for streaming on MoltenVK?                                                                                | **Assume not.** The shipped path stays the explicit upload `memcpy`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | L32.6 — a time-boxed spike importing mmap'd page-cache memory as `VkDeviceMemory`. High payoff, unknown feasibility; **declining is a valid outcome**                                                                                         |
| 7   | Does the T1 hidden-state clip ever fire?                                                                                                                  | **Ship the guard**, with a counter behind it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | L32.7 — conformance-run telemetry. Never fires ⇒ free insurance, keep it. Fires constantly ⇒ our numerics diverge and it is a bug report, not a guard                                                                                         |
| 8   | Is prompt-lookup speculation worth it on _our_ traffic?                                                                                                   | **Off by default**; §6.10 spans 2.35× to 0.55×, so an unmeasured default would be a coin flip                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | L32.8 — acceptance rate on the two iterative coding/UI workloads; **declining is a valid outcome** (L24.9)                                                                                                                                    |
| 9   | Does the `VK_EXT_metal_objects` interop path work in-tree?                                                                                                | **Assume not**; seam B (§3.5) stands without it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        | L25.3 spike (already gated). If it fails we simply have no Metal escape hatch                                                                                                                                                                 |
| 10  | Is `Affine4` worth keeping once MXFP4 exists?                                                                                                             | **Keep `Affine4`.** 4.5 bpw vs 4.25 bpw buys 5.6 % resident memory against requantising every checkpoint and losing bit-exact MLX parity                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | L32.9 — measure both on a 1.5 GB device after MXFP4 lands; MXFP4 must win on resident bytes _and_ hold accuracy to displace it                                                                                                                |
| 11  | When does the `ModelSpec` refactor land?                                                                                                                  | **Immediately after M6**, while the golden vectors are freshest and the call sites are fewest                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | none — this is a sequencing decision, not an empirical one                                                                                                                                                                                    |
| 12  | Is a dense-model baseline worth the permanent maintenance cost?                                                                                           | **No.** The §14.2 admission list stays closed at four families                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         | L32.10 — revisit only if the catalogue, not the engine, is measurably the bottleneck                                                                                                                                                          |
| 13  | GGUF: ever?                                                                                                                                               | **No**, deferred per §14.9                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | the same trigger as #12: evidence that catalogue breadth, not engine capability, limits adoption                                                                                                                                              |
| 14  | What is the fp32 reference for non-Bailing architectures?                                                                                                 | **Committed golden vectors, generated offline**, as the CI default — conformance gate C5 must not put PyTorch on the critical path                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | L32.11 — an opt-in `transformers`-on-CPU job for debugging divergences, run out of band                                                                                                                                                       |

> [!CAUTION]
> Every third-party crate (`memmap2`, `half`, `rayon`, `tokenizers`, `clap`, `serde`, `tracing`,
> `proptest`, …) must go through the dependency security scanner **before** being added to any `Cargo.toml`.
> This is tracked as an explicit task in TODO.md.

---

### 12.6 Real-Weight Multi-Backend Numerical Conformance & Zero-Finding Hygiene Gate (`Track L117.D`)

#### 12.6.1 Non-Dummy Quantized Checkpoint Parity Gate (`CPU` $\leftrightarrow$ `Vulkan` $\leftrightarrow$ `WebGPU`, `L117.D.1`)

- **Identified Gap**: Unit tests built on `make_dummy_model` (`crates/flm-model/src/loader/dummy.rs`) initialize weights to zero with uniform `1.0` biases, which cannot detect sign-extension defects in `Q4_K` / `IQ4_NL` sub-block scales, `FP16`/`BF16` accumulator drift across multi-layer `MLA` + `KDA` + `MoE` blocks, or high-frequency rotary phase wrap at long context (`seq_len > 8,192`).
- **Required Gate**:
  - Construct a deterministic, non-uniform quantized reference checkpoint fixture (`Q4_0`, `Q4_K`, `IQ4_NL`, `Bf16` with mixed positive/negative/subnormal scales and active `MLA` + `KDA` + `MoE` layers) in `crates/flm-engine/tests/`.
  - Assert logit cosine similarity $\ge 0.9995$, `max_abs_diff < 5e-3`, and bit-exact greedy token trajectories across CPU, Vulkan, and WebGPU (`wgpu`) for both prefill (`M = 32`) and multi-step decode.

#### 12.6.2 Zero-Finding `scripts/lint_hygiene.py` Enforcement & Git Conflict-Marker Gate (`L117.D.2`)

- **Identified Gap**: `python3 scripts/lint_hygiene.py` currently reports unsuppressed `.unwrap_or_default()`, `.ok()`, `if let Ok(...)`, and `Err(_)` findings across `crates/flm-chat`, `crates/flm-config`, `crates/flm-engine`, `crates/flm-model`, and `crates/flm-ops`, and neither `scripts/lint_hygiene.py` nor `scripts/check_docs.py` rejects raw Git merge conflict markers (`^<<<<<<< `, `^=======$`, `^>>>>>>> `).
- **Required Gate**:
  - Replace all remaining unsuppressed error-discarding patterns across `crates/` with explicit match arms and structured `tracing::warn!` / `tracing::debug!` diagnostics so `python3 scripts/lint_hygiene.py` exits `0`.
  - Add a repo-wide Git conflict-marker check (`^<<<<<<< `, `^=======$`, `^>>>>>>> `) to both `scripts/lint_hygiene.py` and `scripts/check_docs.py`.

---

## 13. Engineering standards

Moved to [`engineering_standards.md`](engineering_standards.md) on 2026-09-21, to keep this file under the
1200-line limit. The subsection numbering is unchanged: cite
`docs/design/engineering_standards.md §13.1`–`§13.9` for the toolchain, formatting, lints, clean-coding
rules, testing environment, tooling, CI matrix, developer workflow, and the "prompt text is data, not code"
rule respectively. The authority for all of them remains the config files
([`Cargo.toml`](../../Cargo.toml) `[workspace.lints]`, [`clippy.toml`](../../clippy.toml),
[`rustfmt.toml`](../../rustfmt.toml), [`deny.toml`](../../deny.toml),
[`rust-toolchain.toml`](../../rust-toolchain.toml)) and [`AGENTS.md`](../../AGENTS.md), not either document.

### 13.1 Toolchain & Edition (`engineering_standards.md` §13.1)

### 13.2 Formatting & Style (`engineering_standards.md` §13.2)

### 13.3 Lints & Static Analysis (`engineering_standards.md` §13.3)

### 13.4 Clean-Coding Invariants (`engineering_standards.md` §13.4)

### 13.5 Testing Environment (`engineering_standards.md` §13.5)

### 13.6 Tooling & Verification Scripts (`engineering_standards.md` §13.6)

### 13.7 CI & Hardware Matrix (`engineering_standards.md` §13.7)

### 13.8 Developer Workflow (`engineering_standards.md` §13.8)

### 13.9 Prompt Text Is Data, Not Code (`engineering_standards.md` §13.9)
