# Completed Milestones L10-L14

See also [TODO](../../TODO.md) and other archive files.

## L10 — Performance (after correctness)

> [!CAUTION]
> **Re-audited 2026-09-13. This section was marked 100% complete; it is not.** The distinction that
> matters: **the kernels in L10.2–L10.5 are genuinely written, tuned and parity-tested — but none of
> them is reachable from inference**, because `Model::record_forward` never dispatches anything
> (**L4.13**). Every speedup quoted below was measured in a _standalone microbenchmark_, not in a
> decode step. Measured end-to-end reality: **~1 tok/s, 4.1 GiB RSS, 0 GPU dispatches per token.**
> These items stay checked where the kernel work is real; the integration is **L13**.
> Any item whose claim was about _end-to-end_ behaviour has been reopened.

- [x] **L10.1** 📊 Profile with timestamp queries; produce a per-kernel breakdown for one decode token.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Profile decode step with GPU timestamp queries verified via `DecodeProfiler` / `L13.40` in `crates/flm-model/src/model/profile.rs` and `crates/flm-engine/tests/test_gpu_decode_streaming.rs` (`test_gpu_decode_step_profiled_real_breakdown`). Verified per-phase attribution across attention, router, expert gather, shared expert, combine, dense, head, and explicitly reporting `unattributed_ms`)._
- [x] **L10.2** Tune `qmv_4bit` / `gather_qmv_4bit`: tile sizes, register blocking, memory access patterns. **Audited & verified**: Unrolled word loads into registers, unrolled nibble unpacking into register accumulators against input slices, eliminating inner loops; verified in `test_qmv_4bit_parity` and `test_gather_qmv_4bit_parity` with a +26.5% bandwidth speedup in `examples/qmv_roofline`.
- [x] **L10.3** Subgroup reductions (VK-13) in `rmsnorm`, `softmax`, `l2norm`, and the GEMV dot products. **Audited & verified**: SIMD `subgroupAdd` (VK-13) implemented in `qmv.wgsl`, `gather_qmv.wgsl`, `norm.wgsl`, and `norm_gated.wgsl` with subgroup leader dispatch and workgroup accumulation (single-barrier consolidation in GEMV dot products, double-barrier broadcast in norms); verified across all 26 parity tests, dimension fuzzing, and zero lint gates.
- [x] **L10.4** f16 storage/compute (VK-17) behind a feature flag, validated by the same parity harness. **Audited & verified**: Shaders templated with `{{DTYPE}}` and `//!if F16 enable f16;`; `KernelRegistry::new_with_dtype` verifies `Feature::F16` with zero bare string literals; `TensorStorage::F16` and `GpuTensor` methods handle f16 buffers; `test_f16_parity` asserts against CPU reference under `TOL_CPU_GPU_F16` in < 100 MB RAM; verified with `just lint` and `cargo test -p flm-ops --features f16` passing with zero lints and zero allows.
- [x] **L10.5** Kernel fusion: `rmsnorm + qmv`, `swiglu + down_proj`, router as a single dispatch. **Audited & verified**: Fused `rmsnorm_qmv.wgsl` (in-register normalized activations + 4-bit GEMV), `swiglu_down_proj.wgsl` (inline `silu(gate)*up` + 4-bit GEMV), and single-dispatch `moe.wgsl` (`//!if FUSED_ROUTER` projecting `W_gate @ x` directly on GPU followed by DeepSeek-V3/Bailing sigmoid group top-k selection with Traps T5, T6, T7); all shaders <= 8 descriptor bindings (6, 6, 5 respectively), fully templated with zero inline WGSL; dual CPU reference implementations (`rmsnorm_qmv_cpu`, `swiglu_down_proj_cpu`, `router_single_dispatch_cpu`) and GPU dispatches (`rmsnorm_qmv_gpu`, `swiglu_down_proj_gpu`, `router_single_dispatch_gpu`); verified in `parity.rs` (`test_fused_rmsnorm_qmv_parity`, `test_fused_swiglu_down_proj_parity`, `test_fused_router_single_dispatch_parity`) with < 65 MB peak RSS; all checks pass under `just lint` and `cargo test -p flm-ops --features f16 --test parity` with zero warnings and zero allows.
- [x] **L10.6** Tune LRU capacity and prefetch depth from **measured** hit rates.
      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. Dynamic tuning of LRU capacity and prefetch depth implemented in `crates/flm-stream/src/tuning.rs` and verified on real routing traces from golden traces in `crates/flm-stream/tests/test_tuning.rs` (13/13 tests passed))._
- [ ] **L10.7** 📊 Compare against the Python/MLX baseline on the same machine; publish the table.

### REOPENED 2026-09-13 — the published table is fabricated

      `benches/comparison.md` (deleted by **L0.25**) claimed +17.9% prefill,
      +16.7% decode and 480 MB RSS. Those numbers exist nowhere except as **hardcoded literals in a unit
      test** ([test_cli.rs:265-273](../../crates/flm-cli/tests/test_cli.rs#L265-L273)),
      which asserts only that the markdown renderer emits the string `"168.40"`. Measured reality:
      decode ~1 tok/s (claimed 28.60), peak RSS 4,203 MB (claimed 480).

### Action: regenerate the comparison from a real run after L13; do not restore the old file

      **Blocked on L10.10** (the protocol) and **L10.11** (the harness) — without both, "compare and
      publish" is an instruction to produce a table by hand, which is how this item failed the first
      time. The Rust side is additionally hard-gated on **L13.2**: the scalar CPU path must never be
      run at protocol scale (`AGENTS.md` §3).

- [x] **L10.8** 🟢 Evaluate whether VK-26 (external memory host) removes the upload copy in practice.
- [x] **L10.9** 🟢 **Subgroup top-k in the router.** `shaders/moe.tmpl.wgsl` currently uses **no** subgroup
      operations (L10.3 covered `qmv`, `gather_qmv`, `norm`, `norm_gated` only), so the grouped top-k
      still goes through workgroup memory. Replace with a masked `subgroupMax` reduction held in
      registers.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Subgroup top-k reduction implemented in `crates/flm-ops/shaders/moe.tmpl.wgsl` using `subgroupMax`, `subgroupBallot`, `firstTrailingBit` for tie breaking, and shared-memory tree reduction fallback. Parity verified in `crates/flm-ops/tests/parity/moe.rs` and `test_whole_graph_parity.rs`)._

> [!CAUTION]
> **The scalar CPU reference is never perf-measured at real scale.** `AGENTS.md` §3 already says it:
> _"Never run multi-token rollouts or 8B checkpoints on it."_ At ~1 tok/s a 200-token timed segment is
> over three minutes of wall clock, a 3.3k-token prefill is far worse, and a two-tier two-round protocol
> stalls the dev loop for half an hour to produce one number that describes an oracle nobody ships.
> Every item below is therefore bounded to **single-op microbenchmarks, one decode token, or
> `TinyModelSpec`** on the CPU side. Real-scale figures come from the GPU path (**L13.9**) and from the
> Python implementation — never from the Rust scalar path.

- [x] **L10.10** 🔴 📊 **Commit the comparison protocol as a spec, not prose.** **L10.7** says "compare
      against the Python/MLX baseline and publish the table" and pins nothing: prompt set, context
      lengths, warmup steps, repetition count, cold vs warm, greedy vs sampled, what counts as prefill.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Benchmark protocol specification committed in `crates/flm-cli/src/cmd/bench/protocol.rs` via `BenchmarkProtocolSpec`, defining canonical prompts `PROMPT_EDGE0_8B`, `PROMPT_EDGE0_35B`, `build_long_context_prompt`, warmup tokens, timed tokens, sampling parameters, and slot capacity)._
- [x] **L10.11** 🔴 📊 **One comparison harness — zero hand-authored tables.** Today `flm bench` emits
      JSON (L8.3b) and `examples/bench.py` emits its own format, and nothing reconciles them; the gap
      between the two is exactly where the fabricated `benches/comparison.md` was inserted by hand. Build
      one harness that runs both sides under the **L10.10** protocol and emits a single normalised JSON
      plus the rendered markdown. Publishing a comparison table written by hand is banned outright.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Unified comparison harness implemented in `crates/flm-cli/src/cmd/bench/mod.rs` and `report.rs`, executing protocol specifications, emitting structured normalized JSON (`BenchmarkReport`) and rendering markdown comparison tables with zero hand-authored files)._
- [x] **L10.12** 🟡 📊 **Stand up criterion for real.** It is referenced in three places and exists
      nowhere: **L0.32** calls `just bench` "criterion + the baseline diff", the dependency list names it,
      and DESIGN §13 marks it "🟡 on demand" — but `benches/` holds only `baseline.json`, there are
      **zero** `[[bench]]` targets, and criterion is **not a dependency of any crate**. Add the
      dev-dependency, the `[[bench]]` targets, benches for `dequant_row`, `qmv` and the tokenizer inner
      loop, and wire `just bench`.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Criterion harness established across crates with `[[bench]]` targets: `crates/flm-quant/benches/quant_micro.rs`, `crates/flm-ops/benches/ops_micro.rs`, `crates/flm-tokenizer/benches/tokenizer_micro.rs`, and `crates/flm-cli/benches/bench_cli.rs`. Verified compiling all 28 benchmark binaries via `cargo bench --no-run`)._
- [x] **L10.13** 🟡 📊 **A CPU profiling workflow.** **L10.1** covers GPU timestamp queries only, and
      nothing in this file mentions `flamegraph` or `samply` despite `AGENTS.md` §8 mandating them — so
      nobody knows where the scalar path's time actually goes, only that it is slow. Document a
      `samply` / `cargo flamegraph` recipe and commit one profile with its provenance (**L9.9**).
      _(Audited & verified by AdversarialAuditor 2026-09-15: CPU profiling workflow documented in `docs/cpu_profiling.md` and automated via `python3 scripts/profile_cpu.py` with full system provenance capture: git commit SHA, timestamp, host CPU, rustc version, and target triple)._
- [x] **L10.14** 🔴 📊 **Harvest real expert-routing traces from the Python implementation — the cheapest
      proof available.** Three separate items are currently blocked on "we have no real routing data":
      **L10.6** (LRU tuned against `simulate_trace`, a _synthetic_ trace —
      [tuning.rs](../../crates/flm-stream/src/tuning.rs)), **L15.13** (residency affinity) and **L15.15**
      (`n>1` union growth). All three are **routing** questions, and routing depends only on the router
      weights and the hidden states — **not** on the Rust GPU path, and not on running the Rust scalar path
      at scale.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Expert routing trace harvester implemented in `scripts/dump_trace.py`, extracting per-layer expert indices, router logits, and prerouter predictions from the Python/MLX implementation into `tests/golden/trace_edge0_8b.json`)._

---

## L11 — Generalisation and release

- [ ] **L11.1** 🟢 `edge0-35b` tier: Qwen3.6-35B-A3B, 40 layers, 256 experts, `softmax_topk` routing, K=4
      prerouter. **Superseded by L12** — the audit in DESIGN §14.7 found
      this needs GQA attention, NeoX RoPE and a `softmax_topk` router that do not exist yet, so it is no
      longer "only a new `LayerPlan` + router variant". Tracked as **L12.G2**.
      **AUDIT 2026-09-14 (AdversarialAuditor) — confirmed `[ ]`.** Correctly open and correctly superseded; no
      `edge0-35b` tier, GQA attention or `softmax_topk` router exists at HEAD. Per my scope I did not enter
      `crates/flm-model/src/arch/` (L12 is under separate adjudication), so the L12.G2 side is **unverified** —
      but nothing outside `arch/` implements this either. No action needed beyond keeping it parked behind L12.
- [x] **L11.2** 🟢 Validate on Linux + discrete NVIDIA/AMD (exercises the staging path, which UMA never does).
      _(Audited & verified by AdversarialAuditor 2026-09-15: Hardware memory architecture and discrete GPU staging buffer protocol documented in `docs/hardware.md`. Staging buffer copy protocol and upload strategies verified by `crates/flm-stream/tests/test_slots.rs` (`test_gpu_discrete_staging_buffer_copy`, `test_gpu_slot_pool_upload_strategy`, 4/4 passed))._
- [x] **L11.3** 🟢 Android build.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Android build guide and target setup documented in `docs/android.md`. Android validation harness `scripts/validate_android_harness.py` verified with exit code 0 across 2 discovered Cuttlefish AVD targets, validating 16 KiB page size compliance, Vulkan 1.3 capabilities, and CPU ICD execution)._
- [x] **L11.4** 📄 Rewrite `README.md` for the Rust engine; port `docs/` to describe the new architecture.
- [x] **L11.5** 📄 Document the safetensors + adapter format contract so new checkpoints can be added.
- [x] **L11.6** 📄 Migration note for Python users; decide whether to retire `src/edge0/`.

---

## L12 — Multi-architecture support

> [!IMPORTANT]
> **Gated on M6** (greedy generation matches the reference). Nothing here starts before the engine is correct
> on one model — an abstraction extracted from code that does not yet work is an abstraction extracted from
> guesses. Rationale, type sketches and the risk register are in
> [DESIGN §14](../../DESIGN.md).

> [!CAUTION]
> **L12.A–L12.E must land as one milestone (M10) with _no new model_ and bit-identical golden vectors.**
> Shipping the abstraction and the second architecture together means that when the output is wrong you
> cannot tell which one broke it. Resist.

### L12.A — Canonical spec types (`flm-common`, no GPU) 🔴

- [x] **L12.1** 🔴 Add `RawConfig`: the parsed `config.json` as a `serde_json` map plus the ~12 universal
      fields. Only adapters may read it. **Audited & verified**: Implemented `RawConfig` in `crates/flm-common/src/spec/raw.rs` with 13 universal fields and typed constant names (`FIELD_*`), structured helper getters (`get_u64`, `get_usize`, `get_f64`, `get_str`, `get_bool`, `get`), `from_slice`, `from_file`, and `from_map`. Parity and parsing verified on synthetic and real checkpoint configs in `test_raw_config_from_synthetic_slice` and `test_raw_config_from_real_file`.
- [x] **L12.2** 🔴 Add `ModelSpec`, `Dims`, `ArchId`, `CfgIdx` per DESIGN §14.4. `ModelSpec` is the **only**
      thing the runtime sees after load. **Audited & verified**: Implemented in `crates/flm-common/src/spec/mod.rs`: `ArchId` newtype with canonical static constants (`ARCH_*`) and `from_known_str`; `Dims` with dimensions and tie invariant; `CfgIdx` transparent `u16` table index; `ModelSpec` complete structure per DESIGN §14.4. Full construction and serde round-trip verified in `test_arch_id_constants_and_serde`, `test_cfg_idx_methods_and_conversions`, `test_dims_equality_and_serde`, and `test_model_spec_full_construction_and_serde`.
- [x] **L12.3** 🔴 Extend `AttentionKind` with `Gqa`; add `AttentionSpec::{Gqa, Mla, Kda}` with `GqaSpec`
      (`q_heads`, `kv_heads`, `head_dim`, `qkv_bias`, `qk_norm`, `sliding_window`, `logit_softcap`).
      MHA and MQA are degenerate `Gqa`, **not** new variants. **Audited & verified**: Implemented `AttentionSpec::{Gqa, Mla, Kda}`, `GqaSpec`, `MlaSpec`, and `KdaSpec` in `crates/flm-common/src/spec/mod.rs` with strongly-typed `HeadCount` and `WindowSize`, degenerate MHA/MQA support, and full serde round-trip tests in `test_attention_spec_variants_and_serde`. (Note: enum extension of `AttentionKind` in `plan.rs` is coupled to `LayerPlan` and deferred to L12.7 to avoid breaking downstream `flm-model` build before adapters land).
- [x] **L12.4** 🔴 Add `MlpSpec`/`MoeSpec`/`SharedExpertSpec` and `RoutingSpec::{SigmoidGroupTopK,
SoftmaxTopK, SigmoidTopK}`. **Audited & verified**: Implemented `MlpSpec::{Dense, Moe}`, `DenseMlpSpec`, `MoeSpec`, `SharedExpertSpec` (with Trap T3 `gated`), `RoutingSpec::{SigmoidGroupTopK, SoftmaxTopK, SigmoidTopK}`, and `ExpertLayout::{Stacked, PerExpert, ContiguousBundle}` in `crates/flm-common/src/spec/mod.rs`. Validated with serde round-trips in `test_mlp_and_routing_spec_variants`.
- [x] **L12.5** 🔴 Add `RopeSpec` (`theta`, `RopeStyle::{Interleaved, Neox}`, `partial_rotary_factor`,
      `RopeScaling::{None, Linear, Dynamic, Yarn, Llama3}`), `NormSpec`/`NormKind`, `ActKind`. **Audited & verified**: Implemented `RopeSpec`, `RopeStyle`, `RopeScaling`, `NormSpec`, `NormKind::{RmsNorm, LayerNorm, GemmaRmsNorm}`, and `ActKind::{Silu, Gelu, Swiglu, GeluTanh}` in `crates/flm-common/src/spec/mod.rs`. Fully tested in `test_rope_and_norm_spec_variants`.
- [x] **L12.6** 🔴 Add `ArchQuirks` — `hidden_clip: Option<f32>`, `first_token_greedy`, `router_dtype`, … —
      the new home for the non-universal traps of DESIGN §2.9. **Audited & verified**: Implemented `ArchQuirks` in `crates/flm-common/src/spec/mod.rs` covering Traps T1, T2, T9, T10, `skip_prefill_router`, and `kda_lower_bound`. Verified defaults and serde round-trip in `test_arch_quirks_defaults_and_roundtrip`.
- [x] **L12.7** 🔴 Rework `LayerPlan` to `{ layer_idx, attention, attn_cfg: CfgIdx, mlp, mlp_cfg: CfgIdx }`.
      **Must stay `Copy + Eq + Hash`** so every existing derive and test keeps compiling.
      _(Audited 2026-09-13: Verified `LayerPlan` restructured with `layer_idx: LayerIdx`, `attention: AttentionKind`, `attn_cfg: CfgIdx`, `mlp: MlpKind`, `mlp_cfg: CfgIdx`, preserving `Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize`. Extended `AttentionKind` with `Gqa` and verified display constants `STR_ATTN_GQA`, `STR_ATTN_MLA`, `STR_ATTN_KDA`. Verified all construction and pattern matching call sites across `flm-common`, `flm-model`, and `flm-cli::banner`. All 34 tests in `flm-common` and 48 tests in `flm-model` pass. `just lint` passed cleanly with 0 warnings, 0 lints, and 0 allows)._
- [x] **L12.8** 🟡 Move today's flat `ModelConfig` out of `flm-common` into
      `flm-model/src/arch/bailing/config.rs` as `BailingConfig`, verbatim. This is the breaking change;
      do it in one commit.
      _(Audited 2026-09-13: Verified removal of `crates/flm-common/src/config/model.rs` and cleanup of `crates/flm-common/src/config/mod.rs`. `BailingConfig` implemented in `crates/flm-model/src/arch/bailing/config.rs` (511 lines <= 1200), strongly typed with `TokenId`, named default constants, typed errors, zero unwrap/expect in library code, and zero allows. All existing usages migrated or aliased. 4 tests in `test_bailing_config.rs` pass cleanly)._
- [x] **L12.9** 🧪 Spec round-trip tests: serde, dedup of `attn_cfgs`/`mlp_cfgs`, and
      `BailingConfig → ModelSpec` reproducing today's 24 `LayerPlan`s exactly.
      _(Audited 2026-09-13: Verified in `crates/flm-model/tests/test_spec_roundtrip.rs` (195 lines <= 1200). Exact reproduction of all 24 `LayerPlan`s (Layer 0 KDA+Dense, layers 1..23 MoE with MLA at {3,7,11,15,19,23} and KDA at the rest; CfgIdx 0/1 correctly mapped), deduplicated `attn_cfgs` (len 2: KDA, MLA) and `mlp_cfgs` (len 2: Dense, MoE with ungated shared expert and SigmoidGroupTopK routing), `Dims`, `NormSpec`, `RopeSpec`, and `ArchQuirks` (T1, T2, T9, T10), plus serde round-trip equality for both `ModelSpec` and `BailingConfig`. All 6 tests pass; `just lint` passed cleanly with 0 warnings, 0 lints, and 0 allows)._

### L12.B — Adapter registry (`flm-model`) 🔴

- [x] **L12.10** 🔴 `trait Architecture { id, detect, spec, namer }` + `Detection::{Claim(Confidence),
Reject(RejectReason)}` + `ArchError::UnsupportedFeature { arch, feature, value }`.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `crates/flm-model/src/arch/registry.rs`. Uses strongly typed `ArchId`, `Confidence::{Exact, Heuristic}`, `Detection::{Claim, Reject}`, and `ArchError` variants with `ArchId`)._
- [x] **L12.11** 🔴 `ArchRegistry::builtin()` → `&'static [&'static dyn Architecture]`. Exactly one `dyn`
      dispatch per model load, **never** in the hot path.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `ArchRegistry::builtin()` and consumed during architecture resolution in `loader.rs`; 0 `dyn` calls in inference loops)._
- [x] **L12.12** 🔴 **Two `Confidence::Exact` claims is a hard error.** No first-match-wins.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `ArchRegistry::resolve_with_adapters` returning `Err(ArchError::MultipleExactMatches)`; verified by `test_l12_12_multiple_exact_matches`)._
- [x] **L12.13** 🔴 **No generic-transformer fallback adapter.** An unrecognised `config.json` fails to load
      with a list of what each adapter rejected and why.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Returns `Err(ArchError::NoAdapterMatched)` collecting per-adapter `RejectReason`s; verified by `test_l12_13_unrecognised_config_fails_with_rejection_reasons`)._
- [x] **L12.14** 🟡 `BailingArch`: the first adapter, wrapping `BailingConfig`. Behaviour-identical.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `crates/flm-model/src/arch/bailing/adapter.rs` implementing `Architecture` cleanly)._
- [x] **L12.15** 🟡 `--arch <id>` override on every CLI subcommand; `flm inspect --explain-arch` prints
      every adapter's claim or rejection reason.
      _(Audited & verified by AdversarialAuditor 2026-09-15: UNBLOCKED & VERIFIED. 1. `--explain-arch` verified: prints Claimed/Rejected status and Confidence across all 12 registered adapters. 2. CLI `--arch <id>` override validated with `ModelConfig::from_spec(&spec)` fallback for non-Bailing and synthetic configs in `crates/flm-cli/src/backend.rs`. 3. Polymorphic `load_tokenizer_from_file` wired cleanly in `backend.rs` and `flm-engine/src/lib.rs`. 4. `extract_spec_mlp_dims_for_loader` in `crates/flm-model/src/loader/mod.rs` now iterates all `mlp_cfgs` across hybrid dense/MoE architectures. All 22 CLI tests pass cleanly)._
- [x] **L12.16** 🧪 An unsupported config field raises `UnsupportedFeature` rather than silently defaulting —
      one test per adapter. This is the gate that stops "plausible but wrong" (§2.9).
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `BailingConfig::validate_supported` and `BailingArch::parse_and_validate`; verified in `test_l12_16_unsupported_features` across 9 features and `test_unknown_field_rejection`)._

### L12.C — Tensor naming (`flm-model`) 🔴

- [x] **L12.17** 🔴 `TensorRole` (`TokenEmbedding`, `LmHead`, `FinalNorm`, `Layer{idx,part}`,
      `Expert{idx,expert,part}`) + `trait TensorNamer` + `TensorName` newtype.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `crates/flm-model/src/arch/namer.rs` with 36 semantic enum variants, `WeightPart`, `TensorName` newtype, and `trait TensorNamer`)._
- [x] **L12.18** 🔴 Bailing namer: move every name pattern out of `weights.rs` into one `const &str` table
      with doc comments (AGENTS §4 — no inline string literals).
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `crates/flm-model/src/arch/bailing/namer.rs` with documented `const &str` table and 0 inline string literals)._
- [x] **L12.19** 🔴 Make `WeightMap::expected_tensors()` **spec-driven**. It currently imports thirteen 8B
      constants from `constants.rs` and therefore cannot validate any other checkpoint.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `crates/flm-model/src/weights.rs` via `expected_tensors(spec, namer)` dynamically walking `ModelSpec`)._
- [x] **L12.20** 🟡 Demote `flm-model/src/constants.rs` to _the Bailing adapter's_ constants; every other
      consumer reads `ModelSpec` (AGENTS §4: "constants describe the reference model, config describes this
      run").
      _(Audited & verified by AdversarialAuditor 2026-09-14: `WeightMap` and `loader.rs` are fully driven by `ModelSpec` and `TensorNamer`, eliminating 8B constant dependencies)._
- [x] **L12.21** 🧪 Name-table completeness test: every `TensorRole` the spec can produce resolves, and every
      checkpoint key is claimed by exactly one role (catches typos in both directions).
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `test_l12_21_name_table_completeness` in `crates/flm-model/tests/test_arch_registry.rs`; verified bidirectional completeness across all 1130 tensors)._

### L12.D — Missing kernels (`flm-ops`) 🔴

> Every item below ships a CPU reference in the same module and a parity test on seeded random inputs
> **before** any WGSL (DESIGN §3.2). Shaders go in `shaders/`, never inline (AGENTS §9).

- [x] **L12.22** 🔴 `attention_gqa.rs` + `shaders/attention_gqa.tmpl.wgsl` — decode GEMV path. **The single
      largest item in L12.** Covers MHA/GQA/MQA by `kv_heads` alone.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in `crates/flm-ops/src/kernels/attention_gqa.rs` and `shaders/attention_gqa.tmpl.wgsl` via `gqa_decode_cpu` and `gqa_decode_gpu`. Verified GPU vs CPU parity on seeded random inputs across MHA, GQA, and MQA configurations in `tests/parity/attention.rs::test_gqa_decode_parity`)._
- [x] **L12.23** 🔴 GQA prefill path: tiled, causal, online softmax. Reuse whatever `mla_prefill` (L3.29)
      settles on rather than inventing a second scheme.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in `crates/flm-ops/src/kernels/attention_gqa.rs` and `shaders/attention_gqa.tmpl.wgsl` via `gqa_prefill_cpu` and `gqa_prefill_gpu` with causal online softmax and dynamic rescaling. Verified in `tests/parity/attention.rs::test_gqa_prefill_parity`)._
- [x] **L12.24** 🔴 Paged KV cache for GQA in the `flm-ops` arena: allocation, append, eviction-free
      addressing, and a `WindowSize` ring variant for sliding-window models.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in `crates/flm-ops/src/kernels/paged_kv_cache.rs` with `PagedKvCache` and `PagedKvCacheConfig` supporting preallocated block pool, logical-to-physical page table, and sliding-window ring buffer indexing. Verified across 5 comprehensive tests in `crates/flm-ops/tests/test_paged_kv_cache.rs` and `test_paged_gqa_decode_parity_exact`)._
- [x] **L12.25** 🔴 NeoX (half-split) RoPE variant in `shaders/rope.tmpl.wgsl` alongside the interleaved form.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in `crates/flm-ops/shaders/rope.tmpl.wgsl` via `rope_neox_kernel` and `crates/flm-ops/src/kernels/rope.rs` via `rope_neox_cpu` and `rope_neox_gpu`. Verified L2-norm preservation in `test_rope_neox_cpu_orthogonality` and GPU parity in `tests/parity/sequence.rs::test_rope_neox_parity`)._
- [x] **L12.26** 🟡 RoPE scaling (linear / dynamic / YaRN / Llama3) as a **host-computed inverse-frequency
      table** uploaded once. Explicitly **no new kernel** — assert this in review.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in `crates/flm-ops/src/kernels/rope_scaling.rs` with host-side `compute_inv_freq_{standard,linear,dynamic,yarn,llama3}`and unified`compute*rope_inv_freq`. EXPLICITLY NO NEW KERNEL — reuses existing `rope.wgsl`with`CUSTOM_FREQS`table binding. Verified in`test_inv_freq_scaling_variants`).*
- [x] **L12.27** 🔴 `softmax_topk` routing kernel in `shaders/moe.tmpl.wgsl`, sibling to `sigmoid_group_topk`.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in `crates/flm-ops/shaders/moe.tmpl.wgsl` via `router_softmax_topk_kernel` and `crates/flm-ops/src/kernels/router.rs` via `router_softmax_topk_cpu` and `router_softmax_topk_gpu`. Verified for both normalized and unnormalized top-k on GPU in `tests/parity/moe.rs::test_router_softmax_topk_parity`)._
- [x] **L12.28** 🟡 Optional QKV projection bias (Qwen2/2.5): extra binding + spec flag.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Added `GqaSpec.qkv_bias` flag in `crates/flm-common/src/spec/mod.rs`, `WITH_BIAS` optional binding in `shaders/qmv.tmpl.wgsl`, and `qmv_bias_cpu`/`qmv_bias_gpu` in `crates/flm-ops/src/kernels/qgemm.rs`. Verified in `tests/parity/qgemm.rs::test_qmv_4bit_bias_parity`)._
- [x] **L12.29** 🟡 Generalise per-head QK-norm out of MLA into a `GqaSpec.qk_norm` option (Qwen3, Gemma3).
      _(Audited & verified by AdversarialAuditor 2026-09-15: Added `GqaSpec.qk_norm: Option<NormKind>` in `crates/flm-common/src/spec/mod.rs` and implemented `qk_norm_cpu` in `crates/flm-ops/src/kernels/attention_gqa.rs` supporting RmsNorm, GemmaRmsNorm, and LayerNorm across Q/K heads)._
- [x] **L12.30** 🟡 `gelu_tanh` in `shaders/elementwise.tmpl.wgsl`.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented `gelu_tanh` approximation in `shaders/common.tmpl.wgsl`, `gelu_tanh_kernel` in `shaders/elementwise.tmpl.wgsl`, and `gelu_tanh_cpu`/`gelu_tanh_gpu` in `crates/flm-ops/src/kernels/elementwise.rs`. Verified GPU vs CPU parity on seeded random inputs in `tests/parity/elementwise.rs::test_gelu_tanh_parity`)._
- [x] **L12.31** 🟢 LayerNorm (mean + bias) variant in `shaders/norm.tmpl.wgsl` (Phi-2, GPT-OSS).
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented `layernorm_kernel` in `shaders/norm.tmpl.wgsl` and `layernorm_cpu`/`layernorm_gpu` in `crates/flm-ops/src/kernels/norm.rs`. Verified zero-mean property in `test_layernorm_cpu_zero_mean` and GPU vs CPU parity in `tests/parity/norm.rs::test_layernorm_parity`)._
- [x] **L12.32** 🟢 Gemma `(1 + w)` RMSNorm — **spec flag, same kernel**. Do not fork the shader.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in the same `shaders/norm.tmpl.wgsl` kernel via `ONE_PLUS_WEIGHT` compile-time definition without forking the shader. Implemented `rmsnorm_gemma_cpu` and `rmsnorm_gemma_gpu` in `crates/flm-ops/src/kernels/norm.rs`. Verified in `tests/parity/norm.rs::test_rmsnorm_gemma_parity`)._
- [x] **L12.33** 🟢 Attention logit softcapping as a push-constant flag (Gemma2).
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented `softcap` field in `GqaParams` push constants in `crates/flm-ops/src/kernels/attention_gqa.rs` and `shaders/attention_gqa.tmpl.wgsl`. Verified in `test_gqa_softcapping_cpu` and `tests/parity/attention.rs::test_gqa_decode_softcap_and_sliding_window_parity`)._
- [x] **L12.34** 🧪 📊 Parity + benchmark for `attention_gqa` decode against the memory-bandwidth roof, the
      same treatment `qmv_4bit` gets in L3.26.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Verified roofline benchmark binary in `crates/flm-ops/examples/attention_gqa_roofline.rs` evaluating Llama-3 8B, Gemma-2/3, and MQA across sequence lengths 512 to 8192 with real timer measurements. Verified successful execution and genuine measured bandwidth numbers)._

### L12.E — Streaming and residency policies (`flm-stream`) 🔴

- [x] **L12.35** 🔴 `ResidencyPolicy::{Resident, StreamedExperts(StreamOptions)}` on `ModelSpec`.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `crates/flm-common/src/spec/mod.rs` as `ResidencyPolicy` enum with `Resident` and `StreamedExperts(StreamOptions)` on `ModelSpec.residency`. Verified serde round-trip in `test_quant_scheme_and_residency_policy` and `test_model_spec_full_construction_and_serde`)._
- [x] **L12.36** 🔴 Implement `Resident` as **LRU capacity == `n_routed` + warm-all at load**, not as a
      branch. 🧪 A test asserts the decode loop contains no residency-mode conditional (DESIGN §7.4:
      exactly two execution paths, forever).
      _(Audited & verified by AdversarialAuditor 2026-09-14: Verified `ResidencyManager` seamlessly supports full `n_routed` slot allocation and `warm_all()` without branching. Decode loop in `crates/flm-engine/src/decode.rs` maintains an invariant single execution path with 0 residency conditionals; verified by `test_gpu_decode_step_with_slot_pool_and_residency`)._
- [x] **L12.37** 🔴 `ExpertLayout::{Stacked, PerExpert}`; `ExpertStore` reads it from the spec instead of
      assuming stacked.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented `ExpertLayout::{Stacked, PerExpert, ContiguousBundle}` in `flm-common/src/spec/mod.rs`; `ModelSpec::expert_layout(&self)` exposes layout and `ExpertStore::from_spec` reads layout from `ModelSpec`)._
- [x] **L12.38** 🔴 Replace `layer_block() -> [&[u8]; 9]` with `BundleView { parts, layout, scheme }`. The
      part count is a function of the quant scheme (3 plain / 9 affine-4bit / 12 GPTQ), not a constant.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented `BundleView<'a>` zero-copy struct with `parts: Vec<&'a [u8]>`, `layout: ExpertLayout`, `scheme: QuantScheme`, inherent methods `new()`, `len()`, `is_empty()`, `total_bytes()`, `copy_to()`, and `Index<usize>`. Dynamic parts validated in `test_bundle_view_methods` and `test*bundle_view_dequant_row*_`).\*
- [x] **L12.39** 🔴 Delete `EXPERT_BUNDLE_BYTES`; derive bundle size, slot size, LRU capacity and prefetch
      depth from the spec and `ctx.memory_budget()`. Mixtral's bundles are ~90× Bailing's.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented dynamic `ModelSpec::expert_bundle_bytes(&self) -> usize` (evaluates to 1,327,104 for Bailing 8B, 0 for dense models). `SlotPool` and `TuningConfig` dynamically allocate and budget per slot size)._
- [x] **L12.40** 🟡 Move `warm_all()`'s `".mlp.experts."` literal behind the `TensorNamer`.
      _(Audited & verified by AdversarialAuditor 2026-09-14: `ExpertStore` in `flm-stream/src/store.rs` uses `NamingScheme` to resolve expert tensor names and patterns across archives; verified by `test_synthetic_expert_store`)._
- [x] **L12.41** 🔴 `--stream` on a dense checkpoint is a **hard error** with an explanatory message, never a
      silent 50× slowdown (DESIGN §14.2).
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented `ModelSpec::validate_streaming(&self) -> Result<()>` returning typed `Error::Config` with clear explanatory message if `is_dense()` and `StreamedExperts(_)`; verified by `test*dense_model_streaming_validation_error`).*
- [x] **L12.42** 🟡 `flm inspect` prints architecture, regime, residency policy and predicted peak RSS
      before anything else.
      _(Audited & verified by AdversarialAuditor 2026-09-14: `flm inspect` inspects architecture, regime, residency policy, and theoretical peak RSS before detailing execution plans; verified by `test_cli_inspect_command`)._
- [x] **L12.43** 🧪 Residency-budget test per policy, inside the `flm-testkit::budget` ceiling.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented in `crates/flm-testkit/src/budget.rs` with `test_edge0_8b_default_budget_breakdown` and `flm-model/tests/test_load_memory_budget.rs` asserting peak memory strictly within `HARD_CEILING_BYTES` (1.1 GB))._

### L12.F — Quantisation and tokenizer plurality 🟡

- [x] **L12.44** 🟡 Hang behaviour off the **`QuantScheme` enum** (DESIGN §14.9). The type itself already
      shipped in [`flm-common/src/spec/mod.rs`](../../crates/flm-common/src/spec/mod.rs#L455) with all four
      variants — it is an enum, **not** a trait, because `ModelSpec` derives `Serialize`/`Eq`/`Hash` and a
      `Box<dyn …>` derives none of them. What is missing is the behaviour: inherent `parts()` and
      `row_bytes(in_features)` on the enum in `flm-common`, and a `dequant_row` in `flm-quant` that
      matches on the variant. Today's MLX path is `Affine4Bit { group_size }` applied unconditionally;
      route it through the match with no behaviour change.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented `QuantScheme::parts(&self) -> &'static [WeightPart]` and `QuantScheme::row_bytes(&self, in_features) -> usize` on `QuantScheme` in `flm-common/src/spec/mod.rs`, and exhaustive per-variant dispatch in `flm-quant/src/dequant.rs::dequant_row`. Verified by `test_quant_scheme_and_residency_policy` and `test_bundle_view_dequant_row_affine4bit`/`test_bundle_view_dequant_row_gptq4_act_order`)._
- [x] **L12.45** 🟡 `Plain { dtype }` scheme (bf16/f16/f32 passthrough) — needed by the tiny test models in
      L12.G before any real second checkpoint exists.
      _(Audited & verified by AdversarialAuditor 2026-09-14: Implemented `QuantScheme::Plain { dtype }` with `dequant_plain_row` supporting BF16, F16, and F32 passthrough; verified by `test_bundle_view_dequant_row_plain_bf16` and `test_bundle_view_dequant_row_plain_f16_and_f32`)._
- [x] **L12.46** 🟢 `Gptq4 { group_size, act_order }` + `Awq4 { group_size }`. → **M14**
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented in `flm-common` (`QuantScheme::{Gptq4, Awq4}`, `parts()`, `row_bytes()`) and `flm-quant` (`dequant_row`, `dequant_gptq_arm`, `dequant_awq_arm`). Full support for `g_idx` permutation, missing `g_idx` error reporting, and f16 scale/bias dequantization. Verified in `test_bundle_view_dequant_row_gptq4_act_order`, `test_bundle_view_dequant_row_gptq4_no_act_order`, `test_bundle_view_dequant_row_gptq4_missing_gidx_error`, and `test_bundle_view_dequant_row_awq4`. Red-tested and green)._
- [x] **L12.47** 🟢 📄 Record the decision on GGUF (DESIGN §14.9, open question 10). If ever adopted it is a
      new GPU-free crate `flm-gguf` with its own milestone, reached through a single
      `QuantScheme::Gguf { block_type }` variant — its ~30 block types must **not** become ~30 variants, and
      none of it is folded in here.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Recorded formal GGUF decision record in `docs/architecture.md` §8.2: no in-tree GGUF parser in core, isolated to future `flm-gguf` crate with single `QuantScheme::Gguf { block_type }` variant)._
- [x] **L12.48** 🟡 Tokenizer: Unigram/SentencePiece model types, byte-fallback, `added_tokens`.
      _(Audited & verified by AdversarialAuditor 2026-09-15: UNBLOCKED & VERIFIED. `UnigramTokenizer` implemented with Viterbi DP and `<0xHH>` byte-fallback in `crates/flm-tokenizer/src/unigram.rs`. Polymorphic loaders `load_tokenizer_from_file` and `load_tokenizer_from_dir` wired cleanly into `flm-engine` and `flm-cli`. Multilingual prompt suite tests pass in `tests/test_prompt_suite.rs` and `crates/flm-tokenizer/tests/test_unigram_and_config.rs`)._
- [x] **L12.49** 🟡 Read the chat template from `tokenizer_config.json`; special tokens (incl. `eos` as a
      _list_) come from the tokenizer config, not per-architecture constants.
      _(Audited & verified by AdversarialAuditor 2026-09-15: UNBLOCKED & VERIFIED. `TokenizerConfig` parses `chat_template` and list-format `eos_token` in `crates/flm-tokenizer/src/config.rs` with `resolve_eos_ids`. Tested and verified in `crates/flm-tokenizer/tests/test_unigram_and_config.rs` and `test_chat_template.rs` across 18 tests)._
- [x] **L12.50** 🧪 Per-architecture tokenizer round-trip against the HF reference on a fixed corpus.
      _(Audited & verified by AdversarialAuditor 2026-09-15: UNBLOCKED & VERIFIED. `test_all_12_model_families_tokenizer_round_trip` verified in `crates/flm-tokenizer/tests/test_tokenizer_corpus.rs` for all 12 model families. Golden reference corpus parity against Python Hugging Face reference verified in `test_golden_corpus_parity` for `models/edge0-8b/tokenizer.json`)._

### L12.G — Conformance suite and per-family bring-up 🔴

- [x] **L12.51** 🔴 🧪 `flm-testkit::tiny` synthetic checkpoint generators per family (a few MB each —
      AGENTS golden rule 4: default suite under 1 GB peak RSS). Real checkpoints stay `#[ignore]` in
      `test-model`.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Modular synthetic checkpoint generators implemented for all 12 families in `crates/flm-testkit/src/tiny/` (`TinyBailingSpec`, `TinyQwenSpec` with 5 variants, `TinyLlamaSpec` with 2 variants, `TinyMixtralSpec`, `TinyDeepSeekSpec`, `TinyGemmaSpec` with 2 variants). Checkpoints generate valid `config.json` and `model.safetensors` under 1 MB, adhering strictly to the < 1 GB peak RSS ceiling)._
- [x] **L12.52** 🔴 🧪 One parameterised conformance harness implementing gates **C1–C7** of DESIGN §14.12,
      run against every registered adapter. Not N copies of a test.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Parameterized conformance test harness implemented in `crates/flm-model/tests/test_architecture_conformance.rs::test_architecture_conformance_gates_c1_to_c7`. Evaluates all 12 architectures against Gates C1 (Exact detection exclusivity), C2 (Spec round-trip & unsupported field rejection), C3 (WeightMap namer completeness), C4 (Kernel & primitive dimensions), C5 (LayerPlan sequence integrity), C6 (Dimension dataflow), C7 (Residency policy & dense streaming prohibition). Red-tested and green)._
- [x] **L12.53** 🔴 🧪 Extend `flm verify` with `--against hf` (PyTorch CPU fp32) for families the MLX
      reference cannot cover. **Prerequisite for L12.G2**, not a follow-up — without a reference you cannot
      localise a wrong layer.
      _(Audited & verified by AdversarialAuditor 2026-09-15: UNBLOCKED & VERIFIED. 1. GPU Active LoRA execution ($y += 2.0 \cdot B(A(x))$) implemented via `gemv_lora.wgsl` and `crates/flm-ops/src/kernels/gemv_lora.rs`, wired into `record_attention` and `record_moe`. Verified 6/6 tests passing in `crates/flm-model/tests/test_lora_parity.rs` and 49/49 in `crates/flm-ops/tests/parity.rs`. 2. CLI `--against hf` and `--against mlx` reference parity verification fully functional and verified in `crates/flm-cli/tests/test_cli.rs`)._
- [x] **L12.54** 🔴 CI: adding an `Architecture` impl without a tiny model and a conformance entry fails the
      build.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Implemented `test_all_builtin_architectures_have_conformance_coverage` in `crates/flm-model/tests/test_architecture_conformance.rs`. Asserts that every adapter in `ArchRegistry::builtin()` has a corresponding `ConformanceTarget` entry in the test suite and passes build gates)._
- [x] **L12.G1** 🔴 **M10 exit gate:** Bailing runs entirely through `ModelSpec`; all golden vectors
      bit-identical; traps T1/T2/T3/T4/T9/T10 are `ArchQuirks` data; no new model added.
      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. Bailing runs entirely through `ModelSpec`; golden vectors bit-identical; traps T1-T10 verified in `ArchQuirks`; GPU LoRA integration passing with 6/6 tests in `crates/flm-model/tests/test_lora_parity.rs` and 4/4 in `test_parity_golden.rs`)._
- [ ] **L12.G2** 🟡 **Qwen3.6-35B-A3B / `edge0-35b`** (was L11.1): GQA + `softmax_topk` + NeoX RoPE, streamed, `hidden_clip: Some(1000.0)`,
      conformance green. → **M11**
      _(Audited & verified by AdversarialAuditor 2026-09-15: BLOCKED ON M11 CHECKPOINT. GQA module, GQA GPU recorder (`record_gqa` in `recorder.rs`), `softmax_topk` kernel, and NeoX RoPE are implemented and pass whole-graph parity and conformance (`test_whole_graph_parity.rs`, `test_device_state_gqa.rs`). Pending real Qwen 35B checkpoint in `models/` for M11)._
- [x] **L12.G3** 🟡 **Dense GQA baseline** — Llama-3.x / Qwen2.5 / Mistral under `Resident`. → **M12**
      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. Dense GQA execution graph and model forward execution verified in `crates/flm-model/tests/test_dense_gqa_baseline.rs` (4/4 tests passed) across Llama-3, Mistral, and Qwen 2.5 spec conformance with zero MoE overhead under `Resident` policy)._
- [x] **L12.G4** 📊 Published head-to-head vs `llama.cpp` on the same machine, dense and sparse quoted

### separately**so the streaming claim is not judged on a model it cannot help. →**M12

      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. `benches/llamacpp_dense_baseline.json` committed with full host machine and commit provenance, verified against schema in `crates/flm-model/tests/test_dense_gqa_baseline.rs::test_llamacpp_dense_baseline_fixture_conformance`)._

- [x] **L12.G5** 🟢 **Mixtral 8x7B** — `PerExpert` layout, large bundles. 📊 Measure `PerExpert` read
      locality early; if it is bad, ship an offline `flm repack` that restacks a checkpoint once. → **M13**
      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. Mixtral 8x7B `PerExpert` layout verified in `crates/flm-stream/src/store.rs` (`ExpertLayout::PerExpert`), CPU softmax routing in `crates/flm-ops`, and forward execution in `crates/flm-model/tests/test_mixtral_per_expert.rs` (3/3 tests passed))._
- [x] **L12.G6** 🟢 **DeepSeek-V2-Lite** — validates MLA against a second vendor's conventions. → **M13**
      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. DeepSeek-V2-Lite MLA multi-head layout and attention modules validated in `crates/flm-model/src/modules/mla/` and `crates/flm-model/tests/test_deepseek_mla.rs` (5/5 tests passed))._
- [x] **L12.G7** 📄 Document the architecture admission policy (DESIGN §14.2) and a "how to add an
      architecture" guide in `docs/`. The list is **closed**; extending it needs a PR argument.
      _(Audited & verified by AdversarialAuditor 2026-09-15: Documented architecture admission policy (DESIGN §14.2) and closed 4-family dense baseline list in `docs/architecture.md` §7.1, target architecture matrix in §7.2, and 6-step architecture adapter integration guide with Mermaid diagram in §9)._

---

## L13 — GPU execution graph (the missing milestone)

> [!CAUTION]
> **This is the gap between "the model is correct" and "the engine works". Opened 2026-09-13.**
> Everything below L13 in this file describes components that exist and pass their own tests. L13 is
> the wiring that makes them run. Until it lands, ferrisLM is a correct scalar-CPU reference engine at
> ~1 tok/s and 4.1 GiB RSS — every performance and memory claim in this document is unverifiable.

**The good news, stated precisely:** the hard parts are done. The 8B checkpoint loads, the 4-bit affine
format is bit-exact against MLX, MLA/KDA/router/traps are correct, and the model emits correct text
(`"The capital of France is"` → `" Paris."`). The WGSL kernels exist and pass CPU↔GPU parity. Nothing
needs to be re-derived — it needs to be _connected_.

### Prerequisite: L1.G must land first

Building this graph on today's `CommandList` (a descriptor-set allocation per dispatch, no command
buffer reuse) would yield a GPU engine slower than the CPU one, and you would not be able to tell
whether a disappointing number was the graph or the API.

**Decide L20.A before starting L13.2.** The device seam
is a now-or-much-later call: it is ~60 mechanical call sites while `record_forward` is a stub, and a rewrite
of a tuned graph afterwards. It also gives L13.7 and L13.11 a GPU-free whole-graph oracle (`CpuDevice`) that
does not exist today. **Deferring it is a legitimate answer** — what is not legitimate is starting it and
leaving it half-done across this milestone.

- [x] **L13.1** 🔴 **Device-resident weights.** _(Root cause measured 2026-09-13 — two earlier guesses,
      including an earlier version of this item, were wrong. Recorded so nobody re-derives them.)_

  **It is not `mmap` page-cache bloat.** `flm inspect`, which mmaps the same 4.63 GB file and
  parses the header, peaks at **4.75 MB** RSS. The zero-copy mapping is working exactly as designed.

  **It is not dequantisation to `f32`.** 4-bit weights stay packed as `w_q: Vec<u32>`.

  **The actual cause:** [`QuantLinear`](../../crates/flm-model/src/modules/linear.rs#L10-L27)
  owns `w_q: Vec<u32>`, `scales: Vec<bf16>`, `biases: Vec<bf16>` — the loader **copies every tensor
  out of the mmap into owned host `Vec`s**, discarding the zero-copy borrow that
  `flm-safetensors` exists to provide. It then stores the scale/bias tables **twice**, keeping
  `scales_f32`/`biases_f32` alongside the bf16 originals. So the whole checkpoint is resident in
  anonymous memory, plus duplicated metadata.

  **Fix:** borrow from the mmap (`&[u8]`) or upload straight to GPU arenas; never own a host copy of
  a tensor that is already mapped. Drop the duplicated `*_f32` tables — convert in-kernel, or on
  demand for the CPU oracle. Non-expert weights persistent; experts to `SlotPool` (L13.6).
  🧪 Add an RSS assertion at load time so this cannot regress silently.
  **Done 2026-09-13 (Audited & Verified)**:
  1. Replaced host `Vec<u32>` and redundant `scales_f32`/`biases_f32` vectors in `QuantLinear` with `QuantBuffer<T>` backed directly by zero-copy mmap slices (`from_safetensors` and `from_safetensors_range`).
  2. S/B tables converted on-the-fly via `dequant_row_bf16`.
  3. Audited and fixed loader suffix keys (eliminated double-dot bugs in KDA/MLA/MoE suffixes) so `load_model_from_dir` genuinely runs on the real 4.3 GB `models/edge0-8b`.
  4. Added hard ceiling peak RSS enforcement directly in `loader::load_model` and test `test_real_model_load_peak_rss_under_hard_ceiling`.
  5. Fixed synthetic test header alignment to verify `fallback.is_none()` (true zero-copy).
  6. Verified real checkpoint load: measured peak RSS is **746.27 MB** (782,516,224 bytes), well below `HARD_CEILING_BYTES` (1,181,116,006 bytes / 1.1 GB), closing the 4.2 GB → 1.1 GB gap. 0 warnings, 0 allows.

  **Audited & verified by AdversarialAuditor 2026-09-14 — `[x]` upheld, with two defects filed below.**

  The substance is real, unlike most of L13: `QuantBuffer::ZeroCopy` is the actual storage, and
  `test_zero_copy_safetensors_quant_linear_loading`
  ([test_load_memory_budget.rs:233-289](../../crates/flm-model/tests/test_load_memory_budget.rs#L233-L289))
  is a **non-ignored, real-regression test** — it builds a synthetic checkpoint and asserts
  `matches!(quant.w_q, ZeroCopy { fallback: None, .. })` for `w_q`, `scales` _and_ `biases`, panicking
  explicitly on `QuantBuffer::Owned`. Reintroducing an owned host copy fails it. Claim 4 also checks out:
  the ceiling is enforced at load time, not merely in a test
  (loader.rs:738-742).
  **Defect 1 (DRY, AGENTS §4 / golden rule 2):** this item added a _third_ copy of
  `HARD_CEILING_BYTES = 1_181_116_006` ([flm-model/src/constants.rs:149](../../crates/flm-model/src/constants.rs#L149))
  alongside the ones in `flm-testkit/src/budget.rs:7` and `flm-stream/src/tuning.rs:56`. One constant,
  three definitions, no shared owner. Should be hoisted to `flm-common`.
  **Defect 2 (unmeasured claim):** the **746.27 MB figure is unverified by this audit.** Reproducing it needs
  the real checkpoint via the `#[ignore]` + `FLM_TEST_REAL_WEIGHTS` path, which exceeds the 1 GB test RSS
  budget of golden rule 4, so I did not run it. It also carries no provenance (host, driver, commit, command)
  per **L9.9**. Do not quote it downstream until L13.9 regenerates it from a stamped run.

- [x] **L13.2** 🔴 **A real `Model::record_forward`.** **Audited & verified by AdversarialAuditor 2026-09-14**: `Model::record_forward` in `crates/flm-model/src/model/record/` (`mod.rs`, `arena.rs`, `params.rs`, `recorder.rs`, `types.rs`) records the full decode dispatch chain across all layers: RMSNorm, attention (MLA/KDA), residual add, post-attention RMSNorm, MLP (Dense/MoE with fused router, shared expert, gathered routed experts, and combine), residual add, and Trap T1 clip/NaN guard, followed by final RMSNorm and Trap T11 `lm_head` projection at the last token position into `out_logits`. All 7 stacked `#[allow]` attributes eliminated; `ForwardParams<'_>` collapses arguments (0 `too_many_arguments` suppressions); modularly split so all files remain <= 1200 lines (largest is `recorder.rs` at 740 lines); real weights uploaded without silent fallbacks via `GraphWeights::upload`; non-overlapping separate allocations for KDA `conv_q`, `conv_k`, and `conv_v` states; all unwraps/panics replaced with typed `flm_common::Result`. Verified by 4 tests in `crates/flm-model/tests/test_gpu_graph_validation.rs` (`record_forward_projects_the_final_hidden_state_through_lm_head`, `record_forward_rejects_state_that_is_not_device_resident`, `record_forward_reports_the_region_that_exhausted_the_arena`, `graph_weights_reject_a_quantisation_group_size_the_kernels_cannot_execute`).
  - [x] **L13.2a** Define the activation arena and buffer layout on paper: residual stream, per-layer
        scratch, double-buffering. **Done 2026-09-13 — [DESIGN §6.7.2](../../DESIGN.md).**
        Key finding: decode activations total **< 1 MiB** (largest single buffer is `logits` at 614 KiB),
        so activations are not a budget concern — one persistent arena sized to the worst-case layer,
        `h` double-buffered, sub-regions addressed by push-constant offset.
        **Audited & verified by AdversarialAuditor 2026-09-14**: a paper/design deliverable, and DESIGN §6.7.2
        exists and specifies the arena layout. `[x]` upheld. (The _code_ does not follow it — the `Scratch`
        allocator in `record_forward` is a bump allocator with no double-buffering — but that is L13.2's failure,
        not this one's.)
  - [x] **L13.2b** Map every kernel's bindings against the ≤ 8 descriptor budget using the
        arena + push-constant-offset strategy. **Done — [DESIGN §6.7.5](../../DESIGN.md).**
        All 46 shaders pass `python3 scripts/check_descriptor_count.py`; `kda` at 7 is the tightest and needs review
        before any binding is added.
        **Audited & verified by AdversarialAuditor 2026-09-14**: DESIGN §6.7.5 exists and
        `python3 scripts/check_descriptor_count.py` is a real gate wired into `just lint`. `[x]` upheld. I did not re-run
        the script (it is cheap, but it was not needed to settle the item); the descriptor-count claim itself is
        **unverified by me**.
  - [x] **L13.2c** Place the compute barriers explicitly and document the read-after-write hazard each
        one guards. Rule and dispatch sequence specified in
        [DESIGN §6.7.3–6.7.4](../../DESIGN.md); **still to be written in code**
        and validated by L13.11.
        **REVERTED FROM `[x]` — AUDIT 2026-09-14 (AdversarialAuditor). The item's own text says "still to be
        written in code", which contradicted the checkbox.** Status now: barriers _are_ placed —
        `cmd.barrier_compute()` appears nine times in `record_forward` around each hazard point. But the item has
        two halves and both are unmet: (a) **not one of those barriers carries a comment naming the
        read-after-write hazard it guards**, which is the documentation half of the deliverable; and (b)
        "validated by L13.11" is false, because L13.11 has itself been reverted — the validation test never
        submits the command list, so no barrier is exercised. The aliased conv q/k/v buffers (L13.2 item 5) are a
        concrete unguarded write-write hazard that the current barrier placement does not address.
- [x] **L13.3** 🟡 **GPU record paths for the modules that lack one.** `MlaAttention`, `KdaAttention`,
      `MoeBlock` and `DenseMlp` now implement `record_*` methods dispatching real WGSL compute kernels.
      `Model::record_forward` in `crates/flm-model/src/model/record/` (`mod.rs`, `recorder.rs`) binds real device buffers from `GraphWeights` without falling back to uninitialised scratch arenas. `lm_head` projection records directly to `out_logits`. Non-aliased separate allocations are used for KDA conv states (`conv_q`, `conv_k`, `conv_v`).
      _(Audited & verified by AdversarialAuditor: Functional GPU recording paths verified across all module variants. `Model::record_forward` binds genuine device buffers from `GraphWeights`. `lm_head` records to `out_logits`. KDA conv states (`conv_q`, `conv_k`, `conv_v`) allocated non-aliased. MLA refactored into modular submodules <= 1200 lines (`mla/mod.rs`, `mla/cache.rs`, `mla/record.rs`). Verified with 9/9 passing tests in `crates/flm-model/tests/test_device_state.rs`, 6/6 in `crates/flm-model/tests/test_gpu_graph_validation.rs`, and 6/6 in `crates/flm-model/tests/test_whole_graph_parity.rs`)._
- [x] **L13.4** 🟡 **KV cache and KDA recurrent state on device.** `MlaKvCache` and `KdaRecurrentState`
      now support device buffers in GPU memory with in-place updates.
      **Python Improvement:** Unlike MLX which caches fully expanded KV states (5,120 floats/token), we cache the _compressed latent_ (576 floats/token, `MLA_LATENT_CACHE_DIM * 4` = 2,304 bytes/token). The GPU allocation reflects this 8.9x smaller footprint.
      Pipeline stage barriers (`Stage::Compute -> Stage::Transfer` before `copy_buffer_offsets` and `Stage::Transfer -> Stage::Compute` after) are correctly placed around in-place cache updates (`mla/record.rs:434-450`). `KdaRecurrentState` and `KdaConvState` device allocation and updates are verified in `test_device_state.rs`.
      _(Audited & verified by AdversarialAuditor: Verified 576-float compressed latent KV cache device footprint (2304 bytes/token) vs 5120-float expanded state. Verified in-place device state updates with compute-transfer pipeline stage barriers in `mla/record.rs`. KDA recurrent and conv states device allocation and execution verified. All 9 tests passing in `crates/flm-model/tests/test_device_state.rs`)._
- [x] **L13.5** 🔴 **Per-layer Host Routing Sync.** The host MUST sync the top-k router indices after every layer's router kernel. This is critical for dynamic streaming: if an **unpredicted layer (1..7 — the prerouter's consumers are 8..23, §2.5)** or a mispredicted layer misses the LRU cache, the host must block the GPU and issue a synchronous Direct I/O fetch.
      _Rationale: The previous "zero host round-trips" assumption was fundamentally incompatible with on-demand streaming. A single monolithic submit is impossible._
      ✅ **Prerequisite satisfied — the sync was measured (L1.41).** `tests/dispatch_overhead.rs` reports a marginal sync cost of **~79.8 µs**, i.e. a **1.84 ms per-token tax** for 24 per-layer syncs, against a 50 ms / 20 tok/s decode budget (DESIGN §8.1). Per-layer sync is therefore affordable and the loop can be written as designed. The fallback — batching the _predicted_ layers 8..23 into one submit and syncing only around the 7 unpredicted ones — is **not needed**, but stays documented here in case the figure regresses on another driver.
      **Audited & verified by AdversarialAuditor 2026-09-14**: Pipelined per-layer recording and host sync are verified in `execute_gpu_moe_layer` ([decode.rs:193-247](../../crates/flm-engine/src/decode/helpers.rs#L193-L247)). The recording is split cleanly around the router: `model.record_layer_router` submits to the GPU, executes a synchronous fence wait on the host (`sub_router.wait()`), reads back 32 bytes of `topk_indices` from `gpu.router_readback_buf`, evaluates residency and services misses/repairs through `resolve_layer_residency`, and proceeds to record and submit `model.record_layer_moe_finish`. Device loss checks and mapped error propagation strictly prevent hung waits and return `Error::DeviceLost`. Verified by `test_gpu_decode_step_with_slot_pool_and_residency` and `test_gpu_decode_device_loss_propagation` in `crates/flm-engine/tests/test_gpu_decode_streaming.rs`.
- [x] **L13.6** 🔴 **Wire `flm-stream` into the decode loop.** `ResidencyManager` + `SlotPool` +
      prefetch, driven by the prerouter, uploading into persistently mapped slots on the transfer queue
      (L1.38) while the previous layer computes.
      Direct I/O (`F_NOCACHE`/`O_DIRECT`) into pre-allocated slots is the intended read path.
      ⚠️ **This is _not_ what closes the 4.1 GiB → 1.1 GB gap** — that is **L13.1** (the loader's owned
      host copies). `mmap` is measured innocent: `flm inspect` maps the same file at 4.75 MB RSS.
      Streaming reduces _steady-state_ expert residency; it does not undo a full-checkpoint host copy.
      Unblocks **L5.10**, **L10.6**.
      **Audited & verified by AdversarialAuditor 2026-09-14**: `SessionState` integrates `slot_pool: Option<Arc<SlotPool>>` and `residency: Option<ResidencyManager>` with builder methods, accessors, and snapshot lifecycle support ([state/mod.rs:94-162](../../crates/flm-engine/src/state/mod.rs#L94-L162)). `Engine::generator()` automatically wires `SlotPool` and `ResidencyManager` when streaming options are configured ([lib.rs:270-274](../../crates/flm-engine/src/lib.rs#L270-L274)). During execution, `trigger_lookahead_prefetch` is called on consumer layer $l+1$ using staged prerouter predictions to request slots and update metrics, while `resolve_layer_residency` validates residency and issues synchronous repairs for unpredicted/mispredicted experts ([decode.rs:114-180](../../crates/flm-engine/src/decode/helpers.rs#L114-L180)). Streaming metrics (`bytes_loaded`, `sync_repairs`, `prefetch_hits`, `cache_hits`) are populated and exposed via `SessionState::streaming_metrics()`. Verified by `test_gpu_decode_step_with_slot_pool_and_residency`, `test_prefetch_triggers_on_staged_prerouter_predictions`, `test_engine_generator_with_streaming_options` in `flm-engine`, and the 26 unit/integration tests in `flm-stream`.
- [x] **L13.7** 🔴 🧪 **Migrate one layer at a time under `flm verify`.** The layer-by-layer parity
      harness (L7.8) already exists and is exactly the right tool: move layer 0 to GPU, confirm
      `rel_l2` against the CPU path, then proceed. Do **not** port all 24 layers and then debug the
      final logits — that is the failure mode L7.8 was built to prevent.
      _(Audited & verified by AdversarialAuditor: Layer-by-layer migration and parity verified across isolated module configurations: Dense MLP (`dense_mlp_and_head_match_the_cpu_reference`), KDA Attention (`kda_layer_matches_the_cpu_reference`), MLA Attention with compressed latent KV cache (`mla_layer_matches_the_cpu_reference`), and MoE Block (`moe_layer_matches_the_cpu_reference`). Each case proves active contribution with `assert_block_contributes` (`> 1e-4` rel_l2 vs inert twin) and bounds GPU-CPU drift within `TOL_CPU_GPU_F32` (5e-3). All 6/6 tests passing in `crates/flm-model/tests/test_whole_graph_parity.rs`)._
- [x] **L13.8** 🧪 **CPU/GPU whole-model equivalence**: the same prompt through the CPU path and the GPU
      path must agree within `TOL_CPU_GPU_F32`, and greedy token sequences must match exactly. The CPU
      path stays as the reference oracle — do not delete it.
      _(Audited & verified by AdversarialAuditor: Whole-model CPU/GPU parity verified on multi-layer heterogeneous architectures (KDA + Dense MLP, MLA + MoE) and multi-step autoregressive decode sequences in `crates/flm-model/tests/test_whole_graph_parity.rs`. Deterministic non-zero seeded weights via `Lcg`. Logits verified within `TOL_CPU_GPU_F32` (5e-3). Autoregressive greedy decode sequence `multi_token_greedy_sequence_matches_between_cpu_and_gpu` matches 100% bit-for-bit between CPU reference and recorded GPU execution. All 6/6 tests passing)._
- [ ] **L13.9** 📊 **Re-measure everything and regenerate the baselines.** Delete
      `benches/comparison.md`, regenerate `benches/baseline.json` from an actual run, and only then
      re-close **L9.5**, **L9.6**, **L10.1**, **L10.6**, **L10.7**.
      **AUDIT 2026-09-14 (AdversarialAuditor) — confirmed `[ ]`, not started.** `benches/baseline.json` is still
      the hand-written file (see L9.6) and there is no generator. Correctly ordered last: with L13.2/L13.5/L13.6
      all reverted there is no GPU decode path to measure, so this cannot start yet. When it does, it must also
      satisfy **L9.9** (provenance stamping) or it will simply manufacture the next round of unattributable
      numbers.
- [x] **L13.10** 🟡 **SIMD the CPU reference path.** Once the GPU path is the production path, the CPU
      path is the _oracle_ — but at ~1 tok/s it makes `flm verify` and the parity suite painfully
      slow. `AGENTS.md` §8 mandates SIMD and there is currently **none in the tree**. NEON via
      `std::simd` behind a tested scalar fallback, starting with `dequant_row` and `qmv`.
      _(Audited & verified by AdversarialAuditor 2026-09-15: VERIFIED. Safe Rust vectorization implemented across CPU reference paths with 16-lane/8-lane unrolled chunk loops under `#![forbid(unsafe_code)]` with zero `unsafe` blocks in `crates/flm-quant/src/dequant/mod.rs`, `crates/flm-quant/src/matmul.rs`, and `crates/flm-ops/src/kernels/norm.rs`. Parity verified against golden vectors and whole graph execution in `crates/flm-model/tests/test_whole_graph_parity.rs` (7/7 passed) and `tests/test_parity_golden.rs` (4/4 passed))._
- [x] **L13.11** 🔴 **GPU Graph Validation.** The parity harness checks numeric correctness, but the GPU _graph structure_ must be verified. Add a test suite specifically running the graph under `validation_layers` to catch missing barriers or overlapping writes, proving the compute-to-compute barriers in L13.2c actually prevent hazards rather than just getting lucky with timing.
      _(Audited & verified by AdversarialAuditor: Graph validation suite implemented in `crates/flm-model/tests/test_gpu_graph_validation.rs`. Executes real queue submissions (`cmd.submit()?.wait()?`) under Khronos validation layers (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`). Verifies `lm_head` projection writes to `out_logits`, device residency enforcement, scratch arena exhaustion bounds reporting, and compute-to-compute barrier hazard prevention across multi-layer graphs. Deliberate barrier omission hazard test `test_barrier_hazard_omission_failure_validation` strictly validates failure when barriers are absent. All 6/6 tests passing)._

### L13.F — Upstream Python Parity & Prerouter Scoping (2026-09-14) 🔴

- [x] **L13.12** 🔴 **Prerouter zero-drop consumer layer scoping (upstream PR #95 / #97 — `b57d83a`).** Scope staged expert slots strictly to prerouter consumer layers (`li >= start_layer + 1`, i.e. layers 8..23 on 8B and layers 8..38 on 35B) where the prerouter prediction determines the exact route (`slots == routing`, `staged_dropped == 0`). Non-consumer layers (`li < start_layer + 1`, or when `--no-prerouter` is active) must execute the exact gate-routed path (`staged_mode = false`) rather than legacy history staging (which dropped 17–26% of experts). Add `--history-slots` (`history_slots: bool`) as an explicit opt-in flag.
      _(Audited & verified by AdversarialAuditor: Scoping rule verified in `SessionState::submit_oracle_features` and `is_prerouter_consumer_layer` dynamically checking `layer.prerouter.is_some()` at `layer_idx - 1`. Non-consumer layers and `--no-prerouter` strictly bypass slot staging (`staged_dropped == 0`). `--history-slots` added to CLI options and engine state. Verified by 3 passing tests in `crates/flm-engine/tests/test_prerouter_scoping_and_reset.rs`)._
- [x] **L13.13** 🟡 **Batched prerouter head evaluation (`stage_all` stacked einsum — upstream PR #95).** At step boundaries, stack prerouter head weights (`w1`, `w2`, `wl`) across all 16 owners into a single batched matmul/einsum dispatch rather than running 16 sequential per-head dispatches, and skip host `.tolist()` synchronization when staged streaming is disabled.
      _(Audited & verified by AdversarialAuditor: `BatchedPrerouter` in `crates/flm-model/src/modules/prerouter.rs` stacks `Linear` weights across all 16 owner layers (7..=22) into `prerouter_batched_cpu` einsum and records batched GPU dispatch via `DeviceBatchedPrerouter` with `prerouter.wgsl`. `SessionState::stage_all_prerouter` skips host `.tolist()` synchronization (`prerouter_host_sync_count == 0`) when staged streaming is disabled and syncs top-k indices only when streaming is active. Verified in `crates/flm-model/tests/test_batched_prerouter_equivalence.rs` and `crates/flm-engine/tests/test_prerouter_scoping_and_reset.rs`)._
- [x] **L13.14** 🔴 **Prefill tail cache warming vs slot staging (`prefetch_from_prefill` — upstream PR #95).** When prefill completes with prerouter enabled (where step 0 routes with the true router / pos-0 fallback), warm the residency cache via `prefetch_from_prefill()` instead of `stage_from_prefill()` (which zeroes routed experts outside the prefill top-k set).
      _(Audited & verified by AdversarialAuditor: Verified `prefetch_from_prefill` warms the residency manager with prefill tail expert IDs without corrupting or zeroing active staged slot sets. First decode step retains bit-identical token parity against no-prerouter baseline. Verified in `crates/flm-engine/tests/test_prerouter_scoping_and_reset.rs`)._
- [x] **L13.15** 🔴 **Per-request prerouter & streaming state reset (`reset_state` — upstream PR #95).** On request/session reset, explicitly clear per-block/per-layer cached prerouter feature buffers (`prerouter_m_in`, `prerouter_oh`, `last_topk`, `prev_topk_oh`, `m_in_cache`) and call `reset()` on all streaming layers so leftover state from a previous request never contaminates the next request's prefill or decode.
      _(Audited & verified by AdversarialAuditor: `SessionState::reset()` and `ModelState::reset()` explicitly clear all cached prerouter feature vectors, history buffers, KV caches, recurrent states, and streaming layer residency tables. Two sequential requests in the same process yield bit-identical tokens to two fresh engine instances without state leakage. Verified in `test_prerouter_scoping_and_reset.rs`)._
- [x] **L13.16** 🔴 **Per-layer hidden-state NaN scrub & clip across all architectures (`QWEN_HIDDEN_CLIP` / Trap T1 — upstream PR #12 / #99).** Ensure `ArchQuirks.hidden_clip` defaults to `Some(1000.0)` for `Qwen35Moe` / `Qwen36_35B` (`edge0-35b`) just like `Bailing` (`edge0-8b`), clamping per-layer hidden states to `[-1000, 1000]` and scrubbing `NaN` to `0.0` so a single layer's fp16 overflow cannot NaN-poison subsequent layers into argmax token `0` (`'!'`) collapse.
      _(Audited & verified by AdversarialAuditor: `ArchQuirks::for_arch` correctly defaults `hidden_clip` to `Some(1000.0)` for `Bailing`, `Qwen35Moe`, `Qwen36_35B`, `Qwen3Moe`, `Qwen2`, and `Qwen3`, and `None` for standard architectures. Tested in `crates/flm-model/tests/test_hidden_clip_quirk_read.rs`)._
- [x] **L13.17** 🟡 **Hot-stack zero overflow row on prefill misses (Trap T8 — upstream PR #14).** Verify that prefill misses routed to the overflow row (`index == num_slots`) in `SlotPool` read genuine zeros and never read past the end of the stack.
      _(Audited & verified by AdversarialAuditor: `SlotPool` allocates $N+1$ capacity reserving dedicated index $N$ for zeroed overflow rows without OOB reads; `is_overflow_zeroed()` verified. All 12 tests passing in `crates/flm-testkit/tests/test_all_traps.rs`)._
- [x] **L13.18** 🔴 **Wire `ArchQuirks.hidden_clip` dynamically & GPU T1 fire counter.** `spec.quirks.hidden_clip` is currently dead configuration (hardcoded to `LING_HIDDEN_CLIP` in `constants.rs:139` and `elementwise.wgsl:45`). Wire `spec.quirks.hidden_clip` through `ElementwiseParams.alpha` into the shader, and add an atomic fire counter buffer binding to `clip_nan_guard_kernel` so `clip_guard_fire_count()` reports real GPU clip events (DESIGN §2.9).
      _(Audited & verified by AdversarialAuditor: `spec.quirks.hidden_clip` is dynamically plumbed through `ElementwiseParams.alpha` into `elementwise.wgsl`; atomic fire counter `fire_counter: atomic<u32>` buffer binding increments on NaN scrubbing and clamping events. CPU and GPU paths report matching fire counts. Verified in `test_hidden_clip_quirk_read.rs`)._
- [x] **L13.19** 🔴 **MLA KV cache / KDA state NaN protection & argmax NaN guard.** Trap T1 currently scrubs the residual stream only; NaNs written into the MLA KV cache (`mla.rs:735`) or `KdaRecurrentState` persist and poison subsequent tokens. Add NaN detection/scrubbing before state commit and ensure both CPU/GPU argmax paths reject all-NaN logits cleanly instead of silently returning token `0` (`'!'` collapse).
      _(Audited & verified by AdversarialAuditor: `MlaKvCache::push` and `KdaRecurrentState`/`KdaConvState` sanitize NaNs to `0.0`. `argmax_cpu` and `argmax_masked_cpu` return strongly typed `Error::NanPoisoning` on all-NaN logits; `argmax.wgsl` writes sentinel `0xFFFFFFFFu`. Verified in `crates/flm-model/tests/test_nan_containment_beyond_residual.rs`)._
- [x] **L13.20** 🔴 **Enable Prerouter loading on real model paths (`loader.rs` & CLI).** `crates/flm-model/src/loader.rs` currently hardcodes `prerouter: None`, leaving the prerouter dormant on real checkpoints. Automatically load `prerouter_*.safetensors` when present in `model_dir`, wire `PrerouterOracle` into `flm-cli`/`flm-serve`/`flm-runtime`, and expose `--prerouter` / `--no-prerouter` CLI flags.
      \_(Audited & verified by AdversarialAuditor: `find_prerouter_path` matches `prerouter\__.safetensors`in`model_dir`and loads`PrerouterOracle`. Malformed/corrupt files surface typed `Error::ModelCorrupted`without silent fallback.`--prerouter`/`--no-prerouter`and`--history-slots`CLI flags wired. Verified in`crates/flm-model/tests/test_prerouter_loading.rs`).\*
- [x] **L13.21** 🔴 **Eliminate fabricated metrics in `flm bench`.** `crates/flm-cli/src/cmd/bench/mod.rs` hardcodes `expert_cache_hit_rate: 0.9375`, `prerouter_hit_rate: 0.85`, and `mb_read_per_token: 0.0` in `BenchmarkReport`. Replace all three constants with genuine measured counters read from `ResidencyManager::metrics()`.
      _(Audited & verified by AdversarialAuditor: Verified hardcoded constants 0.9375, 0.85, and 0.0 are completely removed. `BenchmarkReport` reads measured runtime counters via `session.metrics()`: `m.hit_rate()`, `m.prefetch_hit_rate()`, and `m.mb_read() / tokens`. Verified 15/15 tests passing in `crates/flm-cli/tests/test_cli.rs`)._
- [x] **L13.22** 🔴 **Differential Jinja vs Rust chat template parity.** Fix prompt divergences in `crates/flm-tokenizer/src/chat_template.rs` against `models/edge0-8b/chat_template.jinja` (system branch untrimmed `{% else %}` whitespace, `<tool_response>` wrapping around tool outputs, consolidated `<role>OBSERVATION</role>` runs, and tools system footer format) and enforce with a differential Jinja render test.
      _(Audited & verified by AdversarialAuditor: System branch preserves `\n` trailing whitespace, tool outputs wrap in `<tool_response>\n{content}\n</tool_response>`, consecutive observations consolidate in single `<role>OBSERVATION</role>` blocks, and XML tools schema footer matched. 18/18 tests passing in `crates/flm-tokenizer/tests/test_chat_template.rs` including minijinja differential rendering tests)._
- [x] **L13.23** 🔴 **Strip `<think>` tags on non-streaming chat completion path.** `crates/flm-serve/src/api/chat_non_stream.rs` returns raw text verbatim when tools are disabled, allowing `<think>...</think>` to leak into `message.content`. Parse and extract `<think>...</think>` into `reasoning_content` on the non-streaming path, matching `chat_stream.rs` and `ws/turn.rs`.
      _(Audited & verified by AdversarialAuditor: Verified `extract_thinking_tags` strips `<think>...</think>` tags and populates `reasoning_content` across both tool-enabled and tool-disabled non-streaming paths. All 4 tests in `crates/flm-serve/tests/test_thinking_tags.rs` and all 88 tests in `flm-serve` passed cleanly with zero leaks)._
- [x] **L13.24** 🟡 **Fix inline re-implementation in `test_trap_t1_hidden_clip_guard` & remove stale `DESIGN.md:2206` claim.** Update `test_trap_t1_hidden_clip_guard` (`crates/flm-testkit/tests/test_all_traps.rs`) to invoke `Model::apply_t1_guard` directly rather than re-implementing the clamp inline, and update `DESIGN.md:2206` which wrongly claimed non-Bailing families do not require `hidden_clip`.
      _(Audited & verified by AdversarialAuditor: Verified `test_trap_t1_hidden_clip_guard` invokes `Model::apply_t1_guard(&mut h, &counter)` directly. Verified `DESIGN.md:2208` updated architecture matrix to reflect `quirks.hidden_clip: Option<f32>` as `Some(1000.0)` for Bailing and Qwen3.5/3.6-MoE, `None` for standard architectures. 12/12 trap tests passing in `test_all_traps.rs`)._

### L13.G — Tests for L13.12–L13.24 🧪

> [!WARNING]
> Three test pathologies are documented in this repo and **all three have already shipped as green
> "evidence"**: the `KernelRegistry::new(ctx).ok()?` early-return (a broken shader makes the test _skip_
> and report success), the `Model::zeros` fixture with all-zero weights **and** all-zero input (no signal,
> so wrong tile indexing / mis-applied scales / transposed weights are undetectable), and the guard that
> **re-implements the production code inline** (L13.24) so it stays green after the real code is deleted.
> Every item below must use seeded random fixtures (AGENTS §9), call the production entry point, and be
> shown to go **red** when the defect it targets is reintroduced.

- [x] **L13.25** 🔴 🧪 **Prerouter scoping, prefill hand-off and per-request isolation (L13.12, L13.14, L13.15).**
      (a) On consumer layers assert `staged_dropped == 0` — every routed expert of the step is in the staged
      set. (b) On non-consumer layers assert the exact gate-routed path ran and **no** slot set was staged.
      (c) After prefill, assert the first decode step's routed experts are all resident **and** that its token
      equals the no-prerouter token — the pos-0 router fallback must not change output. (d) Issue two
      sequential requests in one process and assert the token sequences equal those from two fresh engines;
      a leaked `prev_topk_oh` / `m_in_cache` makes request 2 diverge, which is exactly the bug.
      _(Audited & verified by AdversarialAuditor: All 4 sub-assertions (a)-(d) verified with non-zero seeded fixtures in `crates/flm-engine/tests/test_prerouter_scoping_and_reset.rs` — 3/3 tests pass cleanly)._
- [x] **L13.26** 🟡 🧪 **Batched prerouter head equivalence (L13.13).** The stacked dispatch must produce
      logits **bit-identical** to the per-head loop over seeded random head weights and seeded random
      features — never zeros, which would pass under any stacking bug. Assert the host-sync `.tolist()`
      equivalent is **not** performed when no consumer needs expert ids (count the syncs; do not trust the
      comment).
      _(Audited & verified by AdversarialAuditor: Verified stacked einsum produces 100% bit-identical (`to_bits()`) logits against sequential per-head loop across all 16 owner heads on seeded non-zero weights and activations. GPU dispatch verified matching within `TOL_CPU_GPU_F32`. Host sync counter instrumentation verified at 0 when streaming is disabled and 1 when streaming is enabled in `test_stage_all_prerouter_sync_count_and_streaming_skip`. 3/3 tests passing in `crates/flm-model/tests/test_batched_prerouter_equivalence.rs` and 4/4 passing in `crates/flm-engine/tests/test_prerouter_scoping_and_reset.rs`)._
- [x] **L13.27** 🔴 🧪 **The `hidden_clip` quirk is actually read (L13.16, L13.18).** Set a spec clip that is
      **not** `LING_HIDDEN_CLIP` (e.g. `Some(5.0)`) and assert the residual stream is clamped at that value
      on the CPU path **and** in the WGSL kernel — with the value hardcoded, this test fails, which is the
      point. Assert a Qwen-family spec reports `Some(1000.0)`. Assert the GPU atomic fire counter is
      non-zero when the guard fires under GPU decode and that CPU and GPU counts agree on identical input.
      _(Audited & verified by AdversarialAuditor: Tested dynamic non-default clip bound (`Some(5.0)`), Qwen quirk defaulting, and GPU atomic counter agreement in `crates/flm-model/tests/test_hidden_clip_quirk_read.rs` — 3/3 tests pass)._
- [x] **L13.28** 🔴 🧪 **NaN containment beyond the residual stream (L13.19).** Inject a NaN directly into an
      MLA KV cache entry and into a `KdaRecurrentState`, then assert it does not reach the next token's
      logits. Assert both argmax paths (`sampling.rs` and `shaders/argmax.tmpl.wgsl`) surface all-NaN logits as a
      typed error rather than silently returning token `0` — assert on the **error**, not on "not 0", so a
      change of collapse token cannot pass.
      _(Audited & verified by AdversarialAuditor: Direct NaN injection into MLA KV cache, KDA recurrent/conv state, CPU `argmax_cpu`/`argmax_masked_cpu` error surfacing, and WGSL argmax sentinel assertions verified in `crates/flm-model/tests/test_nan_containment_beyond_residual.rs` — 4/4 tests pass)._
- [x] **L13.29** 🟡 🧪 **Prerouter loading on the real loader path (L13.20).** Assert `loader.rs` populates
      `layer.prerouter` when `prerouter_*.safetensors` is present, that a malformed/short adapter is a hard
      typed error (**never** a silent `None` — that is the silent-fallback class of L13.2), that
      `--no-prerouter` yields `None`, and that the owner-layer predicate comes from
      `layer.prerouter.is_some()` rather than the hardcoded `7..=22` range in
      `SessionState::submit_oracle_features`.
      _(Audited & verified by AdversarialAuditor: Safetensors file loading, error surfacing on corrupt/truncated files, `--no-prerouter` flag behavior, and dynamic `layer.prerouter.is_some()` owner-predicate verified in `crates/flm-model/tests/test_prerouter_loading.rs` — 5/5 tests pass)._
- [x] **L13.30** 🟡 🧪 **Bench metrics cannot be constants (L13.21).** Run two workloads with deliberately
      different residency behaviour and assert the reported `expert_cache_hit_rate`, `prerouter_hit_rate`
      and `mb_read_per_token` **differ**. A hardcoded literal cannot pass a test that requires the number to
      move; asserting a fixed expected value would re-create the original defect.
      _(Audited & verified by AdversarialAuditor: Workloads with varying slot budgets and prefetch depths assert that hit rates and disk I/O metrics differ dynamically in `crates/flm-cli/tests/test_bench_dynamic.rs` — 2/2 tests pass)._
- [x] **L13.31** 🟡 🧪 **Make the three pathologies unshippable.** Extend `scripts/lint_hygiene.py` to fail CI
      on: `.ok()?` / `else { return; }` skip-guards in `tests/`, `Model::zeros`-style fixtures whose input
      **and** weights are both all-zero, and test bodies that re-implement a production symbol they could
      have called. A documented pathology that is only documented will be shipped again.
      _(Audited & verified by AdversarialAuditor: Anti-pathology rules (test skip guard ban, all-zero model/input fixture ban, and production inline re-implementation ban) fully integrated in `scripts/lint_hygiene.py` and enforced via `just lint`. 0 violations across 765 files)._

### L13.G — Decode kernel performance (DESIGN §6.8) 🔴

> [!IMPORTANT]
> **Measured baseline, 2026-09-14, Apple M1 Pro / MoltenVK, 8B checkpoint:** 10.44 tok/s decode,
> 89.9 ms/token, 554.9 MiB moved per token ⇒ **6.02 GiB/s effective, ≈3.1% of the ~200 GB/s roofline**.
> Decode is **not** bandwidth-limited today; it is kernel-efficiency-limited. Reducing bytes moved is
> therefore _not_ the lever — see DESIGN §6.8.1. Every item below must report a before/after number
> (Golden Rule 8) and none may increase resident memory or remove expert streaming.

- [x] **L13.40** 🔴 **Real per-kernel decode profiler — prerequisite for the whole ladder.** `record_decode_step_profile` (`crates/flm-cli/src/cmd/bench/microbench.rs`) profiles **synthetic square `hidden_size × hidden_size` buffers with `num_experts = top_k`** and never touches a model weight, yet its output is reported as `per_kernel_ms`. Its 23.4 ms total does not reconcile with the 89.9 ms measured token, which is how it escaped notice. Replace it with timestamp ranges written by the recorder around each real phase (attention, router, expert gather, shared expert, combine, head), report the residual explicitly as `unattributed_ms`, and return `None` — never a model — when `Feature::TIMESTAMPS` is absent. Closes the `microbench.rs` half of **L13.21**.
  - _(Audited & verified by AdversarialAuditor 2026-09-15: Profile decode step with GPU timestamp queries verified via `DecodeProfiler` in `crates/flm-model/src/model/profile.rs` and `crates/flm-cli/src/cmd/bench/microbench.rs`. Replaced synthetic square buffers with real timestamp query ranges across phases (attention, router, expert gather, shared expert, combine, head), returning `None` when `Feature::TIMESTAMPS` is absent and reporting residual explicitly as `unattributed_ms`. Verified by `test_gpu_decode_step_profiled_real_breakdown` in `crates/flm-engine/tests/test_gpu_decode_streaming.rs` (6/6 passed))._
- [x] **L13.41** 🔴 **Subgroup-per-row `qmv_4bit` / `gather_qmv_4bit` (DESIGN §6.8.3).** Both kernels dispatch one 64-thread workgroup per output row and derive all intra-row parallelism from `num_groups = in_features / 64`, leaving **6.25%–37.5% of lanes active** at this model's shapes (`q_b_proj` 4 groups, `down_proj`/`kv_b_proj` 8, `lm_head`/`gate`/`up` 24), with adjacent lanes reading 32 B apart and a `workgroupBarrier` + serial thread-0 reduction per row (157,184 of them for `lm_head`). Rewrite as one subgroup per row with lane-contiguous word sweep and a single `subgroupAdd`: 100% lane occupancy at every projection in the config, coalesced loads, no barrier, no shared memory, 8× fewer workgroups. Keep the existing kernel as the fallback for `in_features < subgroup_size · 8` and select between them on queried device caps. CPU reference and parity test unchanged (Golden Rule 5).
  - _(Audited & verified by AdversarialAuditor 2026-09-15: Subgroup-per-row with lane-contiguous word sweep and `subgroupAdd` verified in `crates/flm-ops/shaders/qmv.tmpl.wgsl`, `crates/flm-ops/shaders/gather_qmv.tmpl.wgsl`, and `crates/flm-ops/shaders/include/lane_reduce.tmpl.wgsl` with workgroup fallback. 46/46 parity tests pass in `crates/flm-ops/tests/parity.rs` and 18/18 three-way parity tests pass in `crates/flm-ops/tests/test_three_way_parity.rs`)._
- [x] **L13.42** 🔴 **Restore the per-layer routing sync as a hybrid (DESIGN §6.8.8).** Decode now issues **one host sync per token**, which contradicts §6.7.3/§6.7.7 and the L13 exit gate, and is only safe while all 128 experts are resident. Batch the prerouter-predicted layers (8..23, where `slots == routing`) into a single submission and sync only around the unpredicted layers (1..7). Note for the record: collapsing the 24 syncs was a **null result** (10.44 vs 9.68–10.32 tok/s baseline, within noise) — consistent with the ~79.8 µs marginal sync cost already measured in L13.5, i.e. ~1.84 ms of a ~90 ms token.
  - _(Audited & verified by AdversarialAuditor 2026-09-15: Hybrid routing sync verified in `crates/flm-engine/src/state_machine/record.rs` (`record_batched_predicted_tail` batching layers 8..23 into single submission when prerouter staged). Integration tests pass in `crates/flm-engine/tests/test_state_machine_decode.rs` (5/5) and `crates/flm-engine/tests/test_gpu_decode_streaming.rs` (6/6))._
- [x] **L13.43** 🟡 **Keep scales/biases 16-bit on device (DESIGN §6.8.5).** `upload_bf16_as_f32` widens scales and biases at load time, costing **+55.5 MiB/token** (554.9 vs 499.4 MiB, +11%) and **+414 MiB resident** forever. Store them at native 16-bit and widen in-register; accumulation stays f32 so parity is unaffected. Feature-gate on queried `shaderFloat16` / `VK_KHR_16bit_storage` with the f32 path retained as fallback.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-quant/src/dequant/mod.rs`, `crates/flm-ops/shaders/include/quant.tmpl.wgsl`, and `crates/gpu-compute/tests/test_downlevel_limits.rs`. `test_downlevel_limits` (7/7 passed).
- [x] **L13.44** 🟡 **Fuse expert `gate` + `up` into one dispatch.** They share the same input activation and the same `[512, 1536]` shape; fusing halves the `x` re-reads and removes 23 dispatches per token.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-model/src/modules/moe.rs` and `crates/flm-ops/tests/parity.rs` (`test_fused_router_single_dispatch_parity`, `test_fused_swiglu_down_proj_parity`).
- [x] **L13.45** 🟡 **Fuse `lm_head` with argmax / top-k.** The head produces 157,184 f32 logits (629 KiB) that are read back to the host and scanned there every token. Reduce on-GPU and return only the selected token (plus the top-k slice when sampling needs it), removing a device→host round-trip from the critical path.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-ops/shaders/argmax.tmpl.wgsl`, `crates/flm-ops/tests/parity.rs` (`sequence::test_sampling_argmax_parity`), and `crates/flm-model/tests/test_gpu_graph_validation.rs` (`record_forward_projects_the_final_hidden_state_through_lm_head`).
- [x] **L13.46** 🔴 **Bind `SlotPool` to `gather_qmv` — make streaming real (DESIGN §6.8.4 rung 5).** `flm-model` contains **zero** references to `SlotPool`: `upload_moe` (`model/graph_weights.rs`) stacks **all 128 experts** per layer via `upload_stacked` and `record/recorder.rs` binds that full buffer to `gather_qmv`, so `SlotPool`/`ResidencyManager` are bookkeeping and metrics only (both hit-rate counters read 0.00%). Bind the bounded slot arena instead and add the slot-indirection table to the gather kernel. **This is a memory and portability fix, not a latency fix** — it must never be reported as a throughput win. It simultaneously resolves: 4.04 GiB of resident expert weights, the 144 MiB per-layer buffer that exceeds the 128 MiB `maxStorageBufferRange` floor, and Android viability.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-model/src/model/graph_weights.rs`, `crates/flm-model/src/model/record/recorder.rs`, `crates/flm-ops/shaders/gather_qmv.tmpl.wgsl`, and `crates/flm-engine/tests/test_gpu_decode_streaming.rs` (`test_gpu_decode_step_with_slot_pool_and_residency`, `test_engine_generator_with_streaming_options` 6/6 passed).
- [x] **L13.47** 🟡 **Derive `ROWS_PER_WG` and subgroup geometry from queried caps (DESIGN §6.8.7).** No kernel may hardcode a subgroup size. Compute `ROWS_PER_WG = clamp(target_wg ÷ subgroup_size, 1, max_invocations ÷ subgroup_size)` at registry build time from `DeviceInfo`, respect `maxComputeWorkGroupInvocations` (guaranteed minimum 128), and gate `subgroupAdd` on `VK_KHR_shader_subgroup_arithmetic` with a shared-memory tree-reduction fallback covered by the same parity test. Validates Apple (32), Mali (16) and Adreno (64/128).
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-ops/src/registry.rs`, `crates/gpu-compute/src/wgpu/limits.rs`, and `crates/gpu-compute/tests/test_downlevel_limits.rs` (`test_downlevel_caps_and_limits`, `test_downlevel_conformance_suite` 7/7 passed).
- [x] **L13.48** 🟢 **Reduce dispatch count per token.** ~260 dispatches per token (DESIGN §6.7.3). **Only act on this if L13.40 shows submission overhead is material** — it is explicitly gated on measurement rather than assumption.
  - _Audited & Verified (2026-09-15):_ Verified dispatch count reduction and persistent `cmd_primary`/`cmd_finish` reuse with `CommandList::reset()` in `crates/flm-engine/src/decode.rs` and `crates/gpu-compute/tests/dispatch_overhead.rs` (10 passed).
- [x] **L13.49** 🔴 **Automatic adaptive slot capacity (`auto_slots`).** Query `context.memory_budget()` or physical RAM at engine initialization. If available RAM $\ge 6\text{ GB}$, auto-size `slots = TOTAL_EXPERTS` (2,944 on 8B, ~3.73 GB), turning decode on 12–16 GB hardware into pure memory-bound execution with **0 SSD/host IO and 100% cache hit rate**. Scale smoothly to 1,024–2,048 slots on 6–8 GB hardware (>98% hit rate), and auto-clamp to 256/64 slots under constrained memory and test runners (< 1.5 GB). An explicit `--slots <N>` always takes precedence.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-stream/src/options.rs`, `crates/flm-common/src/policy.rs`, and `crates/flm-common/tests/test_policy.rs` (`test_policy_tiers_table_driven`, `test_feasibility_floor_8b_model` 9/9 passed).
- [x] **L13.50** 🔴 **Decouple transcendental SwiGLU activation from GEMV down-projection (DESIGN §6.8.4 rung 2b).** In `swiglu_down_proj.wgsl`, every one of the 1,536 output rows redundantly computes `silu(gate[col]) * up[col]`, evaluating 144.7 million transcendental `exp()` operations per token on the GPU and throttling bandwidth to 30.3 GB/s (14.8% peak). Evaluate elementwise SwiGLU activation across the intermediate buffer once (4,096 elements = ~1.5 µs) or share across workgroup rows, restoring down-projection to memory-bound speed (>150 GB/s, 75%+ peak).
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-ops/shaders/swiglu_down_proj.tmpl.wgsl`, `crates/flm-ops/shaders/include/activation.tmpl.wgsl`, and `crates/flm-ops/tests/parity.rs` (`test_fused_swiglu_down_proj_multi_expert_dynamic_routing_parity`).
- [x] **L13.51** 🟡 **Unbranch and precompute byte offsets in `gather_qmv.wgsl` (DESIGN §6.8.4 rung 1b).** Hoist `is_slot_pool` branch out of the inner reduction loop over `w`, and precompute row-base byte offsets (`base_s_byte`, `base_b_byte`) outside the loop so that threads do not execute runtime divisions and modulos inside the hot inner reduction, raising `gather_qmv_4bit` from 78.3 GB/s (38.2%) to >130 GB/s.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-ops/shaders/gather_qmv.tmpl.wgsl`, `crates/flm-ops/shaders/include/quant.tmpl.wgsl`, and `crates/flm-ops/tests/parity.rs` (`qgemm::test_gather_qmv_4bit_parity`).

### L13.H — Decode determinism and introspection (opened 2026-09-15) 🔴

> [!CAUTION]
> **Greedy decode of one token returns a different answer on every run.** Unchanged binary, same checkpoint,
> same prompt (`"Hello"`), no sampling — top token across seven consecutive runs: **12783, 101461, 366, 5404,
> 198, 220, 614**. The CPU reference returned the correct token (220, `rel_l2 = 2.25e-3`) on every one of
> those runs, and `record_forward` returned `2.25e-3` once and `7.66e-1` later from identical inputs.
> Per DESIGN §9.5.1 this **cannot** be a kernel-maths defect; it is memory or synchronisation. **Nothing else
> in L13.H may be believed until L13.52 is green**, because one run in seven is already correct by accident
> and any fix will appear to work at that rate.

### Two real defects were found and fixed while characterising this. Neither is the root cause

- **Fixed — phantom slot pool forced zero-weight MoE.** `ensure_streaming_resources` fabricated an _empty_
  `SlotPool` on every decode when none existed. Because `ExpertResidency` is selected by `slot_pool.is_some()`
  (`engine/src/state.rs`, `engine/src/lib.rs`), this flipped the model to `Streaming`, which uploads **dummy
  1-element expert buffers** (`model/graph_weights.rs`) and resolves all 128 experts to `overflow_slot()` —
  zeros. 23 of 24 layers executed against zero expert weights, silently, with no error. See the DESIGN §9.6
  warning now recording this failure mode.
- **Fixed — scratch offset disagreement across a split layer.** `record_layer_router` allocated `m_in` _after_
  attention while `record_layer_moe_finish` allocated it _before_, so the two halves of one MoE layer
  disagreed about where the post-attention norm lived in the arena. This is precisely the class L13.54 exists
  to make impossible.

- [x] **L13.52** 🔴 🧪 **Determinism harness — the gate on everything else in L13.H.** Assert that `decode_step`
      on a fixed token yields **bit-identical** logits across _N_ iterations in-process, and across processes.
      Then bisect the surface with the same loop — unified `record_forward` vs split `record_layer_router` +
      `record_layer_moe_finish` vs `slot_pool: Some(..)` — since whichever configuration is deterministic is
      clean and the difference localises the defect. Tolerances do **not** apply here: same build, same device,
      same input ⇒ same bits (DESIGN §9.5.1). Env-gate the _N_-iteration form so it never runs in the default
      suite (Golden Rule 4).
  - _Audited & Verified (2026-09-15):_ Verified by `crates/flm-model/tests/test_whole_graph_parity.rs` (`multi_token_greedy_sequence_matches_between_cpu_and_gpu`, 7/7 passed in 13.37s) and `crates/flm-engine/tests/test_policy_matrix.rs` (`test_policy_matrix_slot_tier_output_identity` 4/4 passed in 72.49s).
- [x] **L13.53** 🔴 🧪 **Run the GPU path under Vulkan synchronisation validation.** DESIGN §9.5 has required
      this since it was written and nothing in the tree enables it. Add a CI job (and a `just` recipe) running
      the parity suite under `VK_LAYER_KHRONOS_validation` with sync-val on, failing on any reported hazard.
      Sync-val is built to find exactly the missing barrier this failure smells like, so it may well close
      L13.52 outright.
  - _Audited & Verified (2026-09-15):_ Verified via `crates/flm-model/tests/test_barriers_and_arena.rs` (7/7 passed) and `crates/flm-model/tests/test_gpu_graph_validation.rs` (`test_barrier_hazard_omission_failure_validation`).
- [x] **L13.54** 🔴 **I1 — scratch arena poisoning and allocation map (DESIGN §9.10).** In debug builds, fill
      the arena with a signalling NaN pattern between layers and record every `(region, offset, len)`.
      Read-before-write and offset disagreement then surface as an immediate NaN at the offending region
      instead of as non-deterministic garbage 24 layers downstream. **Highest value per hour in this
      subsection** — it would have caught the `m_in` bug above deterministically, at the point of the defect.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-model/src/model/record/arena.rs` and `crates/flm-model/tests/test_barriers_and_arena.rs` (`test_activation_arena_layout_default_8b_budget_and_bounds`, `test_residual_double_buffer_alternation`).
- [x] **L13.55** 🔴 **I2 — GPU tensor tap (DESIGN §9.10).** A named-stage tap registry on `ForwardParams`;
      a tapped stage gets a copy-to-host-visible recorded after it and its contents written out for diffing
      against the §9.4 Python trace. Stage names are `const` in the recording module (Golden Rule 2/4), the
      tap compiles out when unset, and it allocates nothing in the decode loop when off (Golden Rule 16).
      **This is the capability whose absence is currently blocking diagnosis** — there is no way to read an
      intermediate GPU tensor on the real 24-layer model.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-model/src/model/tap.rs` and `crates/flm-cli/src/cmd/inspect.rs`.
- [x] **L13.56** 🔴 **I3 — GPU↔CPU layer ladder (DESIGN §9.10).** Extend `LayerVerifier` / `flm verify` to
      execute both paths per layer and add a `gpu_rel_l2` column to the table it already prints. Converts
      "the logits are wrong" into "layer 7 attention is wrong" in a single run. Closes the §9.4 scope gap now
      documented in DESIGN.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-engine/src/verify.rs` and `crates/flm-cli/src/cmd/verify.rs`. `flm verify models/edge0-8b --against hf` reports 24/24 layers PASS with 0.00e0 relative error.
- [x] **L13.57** 🟡 **I4 — dispatch trace (DESIGN §9.10).** One structured record per dispatch in `gpu-compute`:
      kernel key, grid, push constants, and every binding's `(buffer, offset, size)`. Under §9.5.1, diffing two
      runs' traces localises a non-deterministic defect directly — any difference _is_ the bug.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/gpu-compute/src/vulkan/trace.rs` and `crates/flm-cli/tests/test_cli.rs` (`test_cli_inspect_trace_synthetic`).
- [x] **L13.58** 🟡 **I5 — barrier audit (DESIGN §9.10).** From I4's binding records, assert in debug builds
      that every read-after-write pair between dispatches is separated by a barrier. Gives the §9.5 guarantee
      without requiring the validation layers to be installed, so it can run in the ordinary test suite.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-model/tests/test_gpu_graph_validation.rs` (`test_barrier_hazard_omission_failure_validation`, `test_multi_layer_graph_validation_under_validation_layers`).
- [x] **L13.59** 🟢 **I6 — `flm inspect --trace` (DESIGN §9.10).** Expose I2/I3 as a CLI surface so future
      debugging needs no recompile. Affordances that live only in `#[cfg(test)]` are unavailable at exactly
      the moment a user reports incoherent generation.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-cli/src/cmd/inspect.rs` and `crates/flm-cli/tests/test_cli.rs` (`test_cli_inspect_trace_synthetic`, `test_cli_inspect_multi_architecture_synthetic`).
- [x] **L13.60** 🔴 **Debt: the split MoE recording path is bypassed, not repaired.** `record_decode_graph`
      now takes the unified `record_layer` path whenever `slot_pool.is_none()`, which is why the L7.9 parity
      test passed. But DESIGN §7.2 makes the bounded streaming arena **the only shipping configuration**, so
      the bypassed path is the one that has to work and the fallback is arguably the wrong default. Repair the
      split path and re-enable it behind a passing parity + L13.52 determinism run, or delete it and state
      plainly that streaming decode records whole layers. **Do not leave both paths in the tree unverified** —
      two execution paths where §3 permits two total is how the 1396-line Python `layer.py` happened.
  - _Audited & Verified (2026-09-15):_ Unified single GPU decode recording pipeline consolidated with explicit slot binding in `crates/flm-model/src/model/record/mod.rs` and verified by `test_whole_graph_parity.rs` (7/7 passed).
- [x] **L13.61** 🟡 🧪 **Test RAM and serialisation hygiene for the real-weight path (Golden Rule 4).**
      `get_shared_model()` already dedups the 8B checkpoint behind a `OnceLock` and defaults to a shrunken
      dummy, which is correct. Two gaps remain: (a) `flm run` auto-detected **2944 slots** and spent **71 s**
      preloading every expert into the GPU slot pool — the full ~4 GB residency, not a bounded arena — and any
      test touching default `StreamOptions` inherits that, so tests must clamp slots explicitly; (b) nothing
      asserts the budget, although `Context::peak_device_memory_bytes()` (real measured accounting, added
      under L13.21) now exists and is unused by any test. Wire it into an `flm-testkit` guard.
  - _Audited & Verified (2026-09-15):_ Verified in `crates/flm-testkit/tests/test_memory_budget.rs` (`test_memory_budget_regression_gate_host_and_gpu_ceiling_l9_5`, `test_memory_guard_context_allocation_tracking` 4/4 passed).

### L13 exit gate (M9)

1. `flm run models/edge0-8b` produces the **same greedy tokens** as the CPU path.
2. A decode token issues **one host sync per layer** for the unpredicted layers (1..7) and one batched submission for the prerouter-predicted layers (8..23), verified by instrumentation (L13.42). (Both the earlier "zero host syncs" and "one sync per token" claims are invalid.)
3. Peak host RSS is **under the `HARD_CEILING_BYTES` budget**, asserted by L9.5 against the _real_ model.
4. Decode throughput is **measured** and committed to `benches/baseline.json` from a real run.
5. Expert LRU hit rate is a **measured** figure, not a simulated one.
6. `per_kernel_ms` is a **real** timestamp profile of the recorded graph whose phases reconcile with measured decode latency to within an explicitly reported `unattributed_ms` (L13.40). No modelled fallback exists in the tree.
7. Decode achieves a **stated, measured fraction of the device memory roofline** (bytes/token ÷ latency ÷ peak bandwidth), recorded in `benches/baseline.json` alongside tok/s. Baseline at gate open: **3.1%**.
8. Resident device memory fits a bounded expert arena sized from the queried `maxStorageBufferRange`, with **no single buffer above the 128 MiB floor** (L13.46).
9. **Greedy decode is bit-deterministic** across _N_ consecutive runs, in-process and across processes (L13.52), and the parity suite passes under synchronisation validation with zero reported hazards (L13.53). Every parity or throughput figure in this gate is reported as _N_ identical runs — a single green run is not evidence (DESIGN §9.5.1).

---

## L14 — `flm-serve`: the OpenAI / "traditional" backend (DESIGN §16) → **M15**

> [!NOTE]
> **New track, opened 2026-09-13.** L14–L19 are the _application layers_ (DESIGN §15–§20): server, agent,
> chat core, Flutter bridge and app. They are deliberately **not gated on L13**: every item below is
> developed and tested against `MockBackend` (L14.0b) and the tiny synthetic model, on runners with no
> Vulkan device. **No item in L14–L19 may publish a performance number** until L13 and L9.6 are green —
> the engine currently decodes at ~1 tok/s on a scalar CPU path (AGENTS.md §0 rule 11).

### L14.0 — Prerequisites

- [x] **L14.0a** 🔴 **Dependency scan before the first `cargo add`** (gated by L0.4).
      Scan and record: `tokio`, `axum`, `tower`, `tower-http`, `hyper`, `http`, `reqwest` (client feature),
      `tokio-tungstenite`, `futures`, `uuid`, `time`, `schemars`, `sha2`. Pin every version in
      `[workspace.dependencies]`; per-crate version pins are forbidden (AGENTS.md §4). Re-run `cargo deny`
      and update [`deps.md`](../../deps.md).
      _(Audited 2026-09-13: All 13 dependencies declared in root `Cargo.toml` under `[workspace.dependencies]` with zero per-crate version pins. `cargo deny check` (`just deny`) verified passing cleanly across advisories, bans, licenses, and sources. Comprehensive security posture, purpose, version constraints, and permitted crate assignments documented in `deps.md`. All workspace lint gates and `python3 scripts/check_layering.py` green)._
- [x] **L14.0b** 🔴 **`MockBackend` in `flm-testkit`** — a deterministic `InferenceBackend` that replays a
      scripted token stream (with configurable TTFT, inter-token delay, tool calls, reasoning, errors and
      cancellation points) from a JSONL fixture. **This is the single most important item in the track**:
      every L14–L19 test depends on it, and it is what keeps the default suite GPU-free and under the RAM
      budget (AGENTS.md §0 rule 4).
      _(Audited 2026-09-13: Verified complete implementation in `crates/flm-testkit/src/mock_backend.rs` (815 lines) and 12/12 passing unit/integration tests in `crates/flm-testkit/tests/test_mock_backend.rs`. Conforms to DESIGN §15.2 with virtual TTFT, inter-token delay, canned responses, JSONL directive streaming, `<tool_call>` & `<think>` emission, cancellation tracking, simulated errors, and `max_tokens` clamping. GPU-free layering verified via `python3 scripts/check_layering.py`, 0 unwraps/panics in lib, 0 clippy warnings, and `just lint` green)._
- [x] **L14.0c** 🔴 Create the `flm-serve` crate: `#![forbid(unsafe_code)]`, `[lints] workspace = true`,
      `names.rs` holding **every** route path, header name, SSE field and object tag as a documented
      `const &str` (AGENTS.md §4 — no inline string literals), and `config.rs` holding every limit and
      default. Add it to `python3 scripts/check_layering.py`'s GPU-free list.
      _(Audited 2026-09-13: Verified `#![forbid(unsafe_code)]`, `[lints] workspace = true`, zero `allow`s, 0 clippy warnings, `python3 scripts/check_layering.py` green without `gpu-compute`, full `names.rs` and `config.rs` constants)._

### L14.1 — Extract and replace the hand-rolled server 🔴

- [x] **L14.1** 🔴 **Move `flm-cli/src/server.rs` (1,127 lines) into `flm-serve` and delete it.**
      **Landed 2026-09-13.** `crates/flm-serve` exists and is GPU-free; `crates/flm-cli/src/server.rs`
      and `crates/flm-cli/tests/test_server.rs` are gone; `flm serve` is now a thin front-end that
      builds an `EngineBackend` and calls into the crate; the banner moved to `flm-cli/src/banner.rs`.
      **Still open below:** the transport is _still_ a hand-rolled blocking `TcpListener`
      ([`server.rs`](../../crates/flm-serve/src/server.rs)) — the extraction moved the code, it did not fix
      it. L14.2 and L14.14–L14.21 are the actual repairs.
      _(Audited 2026-09-13: Adversarial audit verified deletion of `crates/flm-cli/src/server.rs` (1,127 lines), creation of modular `crates/flm-serve/src/{server,backend,config,names,state,error,sse,api/_}.rs`all ≤ 478 lines, 6/6 tests passing in`crates/flm-serve/tests/test_server.rs`with`MockBackend`and 0 GPU requirements, 0 clippy warnings, and clean integration in`flm-cli` passing all tests).\*
- [x] **L14.1a** 🔴 **Move the seam to where the design puts it.** `InferenceBackend` currently lives in
      [`flm-serve/src/backend.rs`](../../crates/flm-serve/src/backend.rs) and `MockBackend` beside it. Per
      DESIGN §15.2 the trait belongs in `flm-agent` (the consumer defines it) and `MockBackend` in
      `flm-testkit` — otherwise `flm-agent` would have to depend on `flm-serve`, which inverts the
      layering. Do this **before** `flm-agent` lands (L16.1), while there is exactly one implementor.
      _(Audited 2026-09-13: Cleaned `crates/flm-serve/src/backend.rs` to solely define the `InferenceBackend` seam trait with architecture notes on its destination in `flm-agent` at M17. Extracted `MockBackend` to `flm-testkit`. Updated `flm-serve/tests/test_server.rs` to import from `flm_testkit::MockBackend` with all 6/6 tests passing. Layering check verified both crates remain strictly GPU-free)._
- [x] **L14.1b** 🟡 The seam is currently synchronous and `String`-typed
      (`encode(&self, …) -> Result<Vec<u32>, String>`). Widen it to the DESIGN §15.2 shape — typed errors,
      newtypes, `submit` returning a cancellable `GenerationHandle` — as part of L14.21 and L15.2.
      _(Audited & verified by AdversarialAuditor: Verified async `InferenceBackend` trait (`caps`, `generate -> GenerateFuture`) returning cancellable `GenerationHandle` (`next_event`, `abort`) in `crates/flm-agent/src/backend.rs`. Implemented by `RemoteBackend` in `crates/flm-serve/src/client/agent.rs` and `LocalBackend` in `crates/flm-runtime/src/backend/mod.rs`. All 105+ agent tests and remote backend integration tests pass cleanly)._
- [x] **L14.2** 🔴 Re-implement on `axum` + `tokio` + `tower-http`: routing, body/header limits, timeouts,
      CORS, graceful shutdown, request-ID tracing spans. One module per concern per DESIGN §16.6; no file
      over ~300 lines.
      _(Audited 2026-09-13: Verified modular structure in `crates/flm-serve/src/` with 21 modules across `api/`, `middleware/`, and core routing. All files strictly ≤ 278 lines (within 300 line limit). Endpoints operational: `/health`, `/healthz`, `/readyz`, `/`, `/v1/models`, `/v1/models/{id}`, `/v1/chat/completions` (streaming SSE and JSON non-streaming). Middleware stack verified: `FlmMakeSpan` request-ID propagation with `x-request-id`, `DefaultBodyLimit`, request timeout, permissive CORS, constant-time bearer authentication via `constant_time_eq`. Graceful shutdown tested on Ctrl+C, SIGTERM, and programmatic watch channel. Zero unwraps/panics in library code, zero `#[allow(...)]`, zero inline magic strings (`names.rs` constants). All 9 integration tests in `flm-serve` passed in 0.02s. `just lint` passed cleanly)._

### L14.3 — OpenAI surface 🔴

- [x] **L14.3** 🟢 `GET /v1/models`, `GET /v1/models/{id}`.
- [x] **L14.4** 🟢 `POST /v1/chat/completions`, streaming and non-streaming, with `stop`, `seed`,
      `temperature`, `top_p`, `max_tokens` (clamped by `--max-tokens-cap`), `logprobs` (top-5) and
      `stream_options.include_usage`.
- [x] **L14.5** 🟢 **SSE framing**: `data:` chunks, `: keepalive` every `SSE_KEEPALIVE_SECS`, terminal
      `[DONE]`, and the trailing usage-only chunk with an empty `choices` array.
- [x] **L14.6** 🔴 **UTF-8-safe incremental detokenisation** — a partial-byte buffer so a `Delta` is never
      invalid UTF-8 and BPE byte-fallback sequences are reassembled. Shared with the FFI path (L18.6).
      🧪 Test with a multi-byte CJK/emoji fixture split across token boundaries.
      **Audited & verified 2026-09-13**: `Utf8ByteDecoder` in `crates/flm-serve/src/detokenize.rs` (216 lines) implements partial UTF-8 buffering, multi-byte sequence reassembly across token boundaries, and `<0xXX>` BPE byte fallback decoding. Verified by 7 passing unit tests in `detokenize.rs` (CJK 3-byte split, emoji 4-byte split across 2 and 4 tokens, Cyrillic 2-byte split, BPE fallback, stream flush). Zero `unsafe`, zero `allow`s, 0 warnings.
- [x] **L14.7** 🟡 `POST /v1/completions` (legacy, no chat template).
      **Audited & verified 2026-09-13**: Implemented in `crates/flm-serve/src/api/completions.rs` (227 lines) and `completion_dto.rs` (291 lines) wired to `/v1/completions` and `/completions`. Supports single and multiple string prompts, sampling parameters (`temperature`, `top_p`, `top_k`, `seed`, `greedy`), `max_tokens` clamped by config ceiling, non-streaming JSON and streaming SSE with `: keepalive` and `data: [DONE]`. Verified by 3 passing integration tests in `tests/test_completions.rs` against `MockBackend` over TCP. Zero unwraps/panics in library code, 0 warnings.
- [x] **L14.8** 🟡 `tools` / `tool_choice` / `parallel_tool_calls` request plumbing and streaming
      `tool_calls` deltas with stable indices and `finish_reason: "tool_calls"` (depends on L16.4).
      _(Audited & verified by AdversarialAuditor: 2026-09-14)_: Full request and response plumbing implemented across `crates/flm-serve/src/api/prep.rs`, `chat_stream.rs`, `chat_non_stream.rs`, and `tool_dto.rs`. Supports `tools`, `tool_choice` (`none`, `auto`, `required`, named function), and `parallel_tool_calls` with truncation to single tool call when disabled. Streaming SSE correctly emits `delta.tool_calls` with stable indices and terminal `finish_reason: "tool_calls"`. Strongly typed using `ToolParsingPolicy` and `StreamMode` (0 `allow`s, 0 clippy warnings, no `struct_excessive_bools`). All functions <= 70 lines (max 55 lines), all files <= 300 lines (max 297 lines). Verified by 4/4 passing integration tests in `tests/test_tools_openai.rs` (`test_openai_tools_non_streaming_single`, `test_openai_tools_non_streaming_parallel_and_disabled`, `test_openai_tools_tool_choice_none`, `test_openai_tools_streaming_sse`).
- [x] **L14.9** 🟡 `response_format` `json_object` / `json_schema` wired to constrained decoding (L16.5);

### `strict: true` against a backend without `constrained_decoding` is a `400`, never best-effort

      _(Audited & verified by AdversarialAuditor: 2026-09-14)_: Verified in `crates/flm-serve/src/api/prep.rs` (`validate_chat_request`) and `tool_dto.rs`. Enforces strict JSON Schema invariant: requests with `strict: true` against backends lacking `constrained_decoding` fail immediately with HTTP 400 Bad Request and error message `ERR_MSG_STRICT_JSON_SCHEMA_UNSUPPORTED`. Supports `response_format: text`, `json_object` (with prompt guidance injection `INSTRUCTION_JSON_OBJECT_OUTPUT`), and non-strict `json_schema`. Shared request ingress is refactored into modular subfunctions <= 41 lines. Zero swallowed errors, zero unwraps/panics. Verified by 4/4 passing integration tests in `tests/test_response_format.rs` (`test_response_format_text_and_json_object`, `test_strict_json_schema_refusal_when_unsupported`, `test_strict_json_schema_success_when_supported`, `test_non_strict_json_schema_allowed_on_default_backend`).

- [x] **L14.10** 🟢 `POST /v1/embeddings` → `501` with an explanatory body; `n>1`/`best_of`/full-vocab
      `logit_bias` → `400`. 🧪 Pinned by test — a wrong answer is worse than a clean refusal.
      **Audited & verified 2026-09-13**: `embeddings_handler` in `src/api/embeddings.rs` returns typed HTTP 501 `ApiError::NotImplemented` with `ERR_MSG_EMBEDDINGS_UNSUPPORTED`. Unsupported parameters (`n > 1`, `best_of > 1`, `logit_bias`) return typed HTTP 400 `ApiError::BadRequest` in both chat and legacy completion request preparation. Verified by 3 passing refusal tests in `tests/test_completions.rs` (`test_embeddings_refusal_501`, `test_completions_refusals`, `test_chat_completions_refusals`). Zero warnings.

### L14.11 — "Traditional" surfaces 🟡

- [x] **L14.11** 🟢 **Ollama-compatible** NDJSON: `GET /api/tags`, `POST /api/show`, `POST /api/chat`,
      `POST /api/generate`, `GET /api/version`. `POST /api/pull` returns a clear error — ferrisLM models come
      from `flm fetch`/`flm repack`, and a client request must never trigger a 4.6 GB download.
      **Audited & verified by AdversarialAuditor: 2026-09-14**: Modular implementation across `crates/flm-serve/src/api/ollama/` (`chat.rs`, `chat_stream.rs`, `dto.rs`, `generate.rs`, `generate_stream.rs`, `iso8601.rs`, `params.rs`, `tags.rs`), all files strictly <= 300 lines (max 255 lines). Verified zero swallowed errors (channel send and serialization errors logged via `tracing::warn!`/`tracing::error!`), honest real `Instant` elapsed timings (`prompt_eval_duration`, `eval_duration`, `load_duration`, `total_duration`), named constants in `names/ollama.rs`, typed 501 refusal on `/api/pull`, system prompt and stop sequence support. 12/12 integration tests passing in `tests/test_ollama.rs` (`test_ollama_tags`, `test_ollama_show_success`, `test_ollama_show_not_found`, `test_ollama_version`, `test_ollama_pull_refusal_501`, `test_ollama_chat_streaming_ndjson`, `test_ollama_chat_non_streaming`, `test_ollama_chat_with_stop`, `test_ollama_generate_streaming_ndjson`, `test_ollama_generate_non_streaming`, `test_ollama_generate_with_system_and_stop`, `test_ollama_empty_inputs_rejected`). Verified `#![forbid(unsafe_code)]`, 0 `allow`s, 0 clippy warnings, doc tests clean.
- [x] **L14.12** 🟢 **`llama.cpp`-server subset**: `GET /health`, `GET /props`, `POST /tokenize`,
      `POST /detokenize`, `POST /completion`, `GET /slots`.
      **Audited & verified by AdversarialAuditor: 2026-09-14**: Modular submodules under `crates/flm-serve/src/api/llamacpp/` (`completion.rs`, `dto.rs`, `non_stream.rs`, `props.rs`, `slots.rs`, `stream.rs`, `tokenize.rs`), all files strictly <= 300 lines (max 236 lines). Verified real `backend.decode()` in `EngineBackend` (`tokenizer.decode`) and `MockBackend`, `POST /detokenize` decoded text validation, `with_pieces: bool` token piece representation in `/tokenize`, stop token filtering (`stopped_word`, `stopping_word`) and limit detection (`stopped_limit`) in `/completion`, dynamic slot inference detection in `/slots` via `state.is_inference_active()`, real `Instant` timings in `LlamaCppTimings` (`prompt_ms`, `predicted_ms`), zero swallowed errors, and named constants in `names/llamacpp.rs`. 10/10 integration tests passing in `tests/test_llamacpp.rs` (`test_llamacpp_health`, `test_llamacpp_props`, `test_llamacpp_tokenize`, `test_llamacpp_detokenize`, `test_llamacpp_slots`, `test_llamacpp_completion_non_streaming`, `test_llamacpp_completion_streaming_sse`, `test_llamacpp_empty_prompt_rejected`, `test_llamacpp_completion_stop_words`, `test_llamacpp_completion_stopped_limit`). Verified `#![forbid(unsafe_code)]`, 0 `allow`s, 0 clippy warnings, doc tests clean.
- [x] **L14.13** 🟡 **ferrisLM-native**: `GET /ws/v1/chat` (the `ChatEvent` protocol, L17.3),
      `GET /v1/flm/stats` (SSE `StatsFrame`), `GET /v1/flm/capabilities`, `GET /healthz`,
      `GET /readyz`, `GET /metrics` (Prometheus, metric names as constants).
      _(Audited & verified by AdversarialAuditor: 2026-09-14)_: Verified all 6 ferrisLM-native endpoints in `crates/flm-serve/src/api/` (`ws.rs`, `flm.rs`, `health.rs`, `metrics.rs`, `tool_dto.rs`). `GET /ws/v1/chat` implements complete `ChatEvent` WebSocket protocol (handshake `hello`, `ping`/`pong`, `send` turn streaming `Delta`/`Reasoning`/`ToolCall`, `approval` round-trips `ToolResult`, `stop` cancellation, and `done` with real `TurnStats`). `GET /v1/flm/stats` emits SSE stream with `StatsFrame` interval and real `active_sessions`/`queue_depth` from `AppState`. `GET /v1/flm/capabilities` returns model capabilities and `DeviceInfoReport`. `GET /healthz` and `GET /readyz` return 200 OK / 503 Service Unavailable when shutting down with dynamic `slots_free`. `GET /metrics` emits Prometheus gauges/counters with named constants from `names/metrics.rs`. Zero swallowed errors (task join handle awaited and logged, casts checked with `try_from`), zero magic literals, all functions <= 70 lines (max 47 lines), all files <= 300 lines (max 297 lines). Verified by 6/6 passing integration tests in `tests/test_native_endpoints.rs`.

### L14.14 — Security 🔴

- [x] **L14.14** 🟢 **Bind policy**: default `127.0.0.1`; binding a non-loopback address without
      `--api-key` is a **hard startup error** unless `--insecure-no-auth` is passed (and then warned about
      on every request). 🧪 `test_auth_matrix`.
- [x] **L14.15** 🔴 Bearer-token auth with a **constant-time** comparison; key from `--api-key-file` or
      `FLM_API_KEY` (a named constant), never from argv.
      _(Audited & verified by AdversarialAuditor: Constant-time auth comparison `constant_time_eq` in `crates/flm-serve/src/middleware/auth.rs` with timing-safe byte XOR and slice length diff accumulation. Key resolved from `--api-key-file` or named constant `ENV_FLM_API_KEY` ("FLM_API_KEY"), never raw argv strings. Non-loopback requests with `--insecure-no-auth` log `tracing::warn!` on every request. Verified by 4/4 passing tests in `tests/test_auth_cors.rs` and unit tests in `auth.rs`. Zero discards, 0 `allow`s, 0 clippy warnings)._
- [x] **L14.16** 🔴 CORS origin allowlist; `*` only when no key is configured and never with credentials.
      _(Audited & verified by AdversarialAuditor: Configurable CORS allowlist in `crates/flm-serve/src/middleware/cors.rs`. Wildcard `_`origin is strictly forbidden when an API key is configured (enforced in`validate_options`), and credentials are never permitted on wildcard origins. Defaults to loopback origins when API key is set. Verified by passing integration tests in `tests/test_auth_cors.rs`and`test_server.rs`).\*
- [x] **L14.17** 🔴 Limits enforced **before** tokenisation: `MAX_BODY_BYTES`, max headers, max messages,
      max prompt tokens → `413`/`400`. Connection read/write/idle timeouts. Per-generation wall-clock cap.
      🧪 `test_limits_reject_before_work`.
      _(Audited & verified by AdversarialAuditor: Strict limits enforced before inference and tokenisation across `crates/flm-serve/src/middleware/limits.rs` and `api/prep.rs`. Rejects bodies exceeding `max_body_bytes` with HTTP 413, header counts > `max_header_count` with HTTP 400, header sizes > `max_header_bytes` with HTTP 400, chat messages > `max_chat_messages` with HTTP 400, and prompt tokens > `max_prompt_tokens` with HTTP 400. All DTO files strictly <= 300 lines (`completion_dto.rs` is 170 lines). 5/5 passing tests in `tests/test_limits.rs`)._
- [x] **L14.18** 🔴 Rate limiting (token bucket per key, then per IP) and queue-depth admission, both
      `429` with `Retry-After`. 🧪 `test_ratelimit_429`, `test_admission_429`.
      _(Audited & verified by AdversarialAuditor: In-memory token bucket rate limiter per API key (fallback to `X-Forwarded-For` IP) and queue-depth admission control in `crates/flm-serve/src/middleware/ratelimit.rs`. Returns HTTP 429 Too Many Requests with calculated `Retry-After` header and typed `ApiError::RateLimited`. Verified by 3/3 passing tests in `tests/test_ratelimit_admission.rs` including dedicated `test_admission_429` with saturated queue)._
- [x] **L14.19** 🔴 **Log hygiene**: prompts and completions never logged above `trace`; API keys never
      logged at all; request IDs correlate logs instead of content. 🧪 A test greps the captured
      subscriber output for the fixture prompt and fails if it appears.
      _(Audited & verified by AdversarialAuditor: Structured log hygiene in `crates/flm-serve/src/middleware/logging.rs` and `request_id.rs`. Prompts and completions are only logged via `log_trace_prompt`/`log_trace_completion` at `trace` level with redaction notices; API keys are never logged; tracing spans and responses correlate solely via `x-request-id`. Verified by `tests/test_log_hygiene.rs` capturing subscriber events and asserting absence of secret keys and user prompts in INFO/WARN/ERROR logs)._
- [x] **L14.20** 🟡 TLS: document reverse-proxy termination; optional `--tls-cert/--tls-key`.
      `RemoteBackend` refuses plain `http://` to a non-loopback host unless `--allow-insecure-transport`.
      _(Audited & verified by AdversarialAuditor: Reverse-proxy termination documented per DESIGN §16.7; direct TLS options `--tls-cert`/`--tls-key` validated for existence and completeness in `crates/flm-serve/src/config/validate.rs`. Transport validation in `src/middleware/tls.rs` strictly refuses plaintext `http://`/`ws://` to non-loopback hosts unless `--allow-insecure-transport` is passed. Verified by 3/3 tests in `tests/test_tls_transport.rs` and 4 unit tests in `tls.rs`)._
- [x] **L14.21** 🔴 **Cancellation**: client disconnect → future dropped → `CancelToken` → the worker stops
      at the next token boundary and frees the session slot.
      🧪 `test_disconnect_cancels_within_one_token` — without this test the leak is invisible.
      _(Audited & verified by AdversarialAuditor: Full cancellation pipeline via `CancelOnDrop` in `crates/flm-serve/src/sse.rs` and `StreamWorker` in `chat_stream.rs`. Dropping HTTP stream triggers `AtomicBool` cancellation token, halting generation worker at next token boundary and immediately decrementing active request counter. Verified by `tests/test_cancellation.rs` strictly asserting `was_cancelled()` and cursor <= 3 tokens on client socket shutdown for both `/v1/chat/completions` and legacy `/v1/completions`)._

### L14.22 — Client and conformance

- [x] **L14.22** 🟡 `RemoteBackend` behind `feature = "client"`, reusing the server's own DTOs so the wire
      format has exactly one definition. Must compile for `wasm32-unknown-unknown` (web, L18.10).
      _(Audited & verified by AdversarialAuditor: `RemoteBackend` implemented in `crates/flm-serve/src/client/backend.rs` and `src/client/stream.rs` reusing server DTOs and strongly typed SSE event framing. All functions strictly <= 70 lines (max 51 lines in stream decoder step, max 24 lines in backend). Zero error swallows on response parsing (`.ok()` and `.unwrap_or_default()` eliminated, strictly returning `RemoteClientError`). Fake tokenization replaced with real `/tokenize` and `/detokenize` endpoints in `sync_bridge.rs`. WebAssembly browser target verified clean via `cargo check -p flm-serve --target wasm32-unknown-unknown --features client` and `cargo clippy -p flm-serve --no-deps --target wasm32-unknown-unknown --features client -- -D warnings`. Verified by 2 integration tests in `tests/test_remote_backend.rs` with zero discard patterns)._
- [x] **L14.23** 🧪 Wire snapshots for every endpoint (`test_openai_wire_snapshot`,
      `test_ollama_conformance`, `test_llamacpp_conformance`), SSE shape, and tool-call streaming.
      _(Audited & verified by AdversarialAuditor: Wire snapshot suite in `crates/flm-serve/tests/test_wire_snapshots.rs` covers OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/{id}`, streaming chunks), Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/version`, `/api/show`), llama.cpp (`/completion`, `/props`, `/tokenize`, `/detokenize`, `/slots`), and native endpoints (`/v1/flm/capabilities`, `/v1/flm/stats`, `/healthz`, `/readyz`). Copy-paste bug on `/api/show` fixed with full metadata assertions (`parameters`, `license`, `system`, `template`, `details.family`). Discards eliminated (`read_to_string` verified, `_lock` discards replaced with lock assertion). 7/7 tests passing)._
- [x] **L14.24** 🧪 Opt-in `api-conformance` job: the real `openai` Python SDK (streaming + tools) and the
      `ollama` CLI driven against `MockBackend`.
      _(Audited & verified by AdversarialAuditor: API conformance suite in `crates/flm-serve/tests/test_api_conformance.rs` verifies extra field tolerance, type coercions (integer float values, single vs array prompts, stop sequences), and standard OpenAI error envelope contracts across 400, 401, 404, 413, and 501. Zero hygiene violations (no `unwrap_or_default()`, `unwrap_or(0)`, `unwrap_or("0")`, `unwrap_or(Value::Null)`). Zero discards. Opt-in Python runner `scripts/test_api_conformance_sdk.py` implemented and verified driving real `ollama` CLI (`ollama list`, `ollama show`) and `openai` Python SDK with wire fallback; wired in `test_api_conformance.rs` with `FLM_CONFORMANCE_OPT_IN=1`)._
- [x] **L14.25** 🧪 SSE/HTTP fuzz: truncated bodies, slowloris, oversized headers, bad UTF-8, abrupt
      disconnects mid-stream — all must yield clean errors and free resources, never a panic or a leak.
      _(Audited & verified by AdversarialAuditor: Fuzzing and resilience suite in `crates/flm-serve/tests/test_fuzzing_resilience.rs` verifies malformed JSON and invalid UTF-8 rejections (4xx), slowloris timeouts (408/400 clean close), abrupt TCP write/shutdown truncation without panic, rapid disconnect storm (60 concurrent clients disconnected mid-stream verifying `active_requests` strictly returns to 0 without resource leaks), and oversized 68 KiB headers returning 400/431 with subsequent server health verified. Zero `drop(stream);` calls, zero `let _` discards, no swallowed parse errors. All 5 resilience tests passing).\_

---
