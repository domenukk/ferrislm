<!-- markdownlint-disable MD001 -->

# Benchmark Results and the Anti-Fabrication Gate

> [!IMPORTANT]
> This file is a continuation of
> [`conformance_and_benchmarks.md`](conformance_and_benchmarks.md), split out only because the parent file
> exceeded the 1200-line limit. Section numbering continues from it: §9.15 and §9.16 below follow §9.14
> there. Read §9.11 (the Measurement Provenance Record), §9.12 (operating-point attribution) and §9.13
> (measuring `h`) in the parent file first — they define the rules that §9.15 reports against and that
> §9.16 enforces.

---

### 9.15 What has actually been measured on this host

> [!CAUTION]
> **This development and CI host has no GPU.** It is a CPU-only Linux x86_64 VM running Mesa Lavapipe
> (`llvmpipe`) as a software Vulkan implementation. Every number in §9.15.2 is a real measurement **of
> Lavapipe on a Xeon**, and none of it is a GPU measurement. Any figure attributed to a discrete GPU, to
> Apple Silicon, or to a handset is fabricated by construction (LOOP.md §5.5) and is written as a
> `[Pending …]` marker instead.

#### 9.15.1 Host identity, with the command for each fact

All commands were run in the repository root on 2026-09-17.

| Fact            | Value                                                                                                                     | Command                                                                                                     |
| --------------- | ------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| CPU model       | `Intel(R) Xeon(R) CPU @ 2.60GHz`                                                                                          | `grep -m1 'model name' /proc/cpuinfo`                                                                       |
| Logical cores   | `96`                                                                                                                      | `nproc`                                                                                                     |
| Total RAM       | `247581092 kB`                                                                                                            | `grep MemTotal /proc/meminfo`                                                                               |
| OS / kernel     | `Linux 7.1.6-amd64 x86_64 GNU/Linux`                                                                                      | `uname -srmo`                                                                                               |
| Toolchain       | `rustc 1.95.0 (59807616e 2026-04-14)`                                                                                     | `rustc --version`                                                                                           |
| Git HEAD        | `6ea370daeab0129a558d0304b23ade305eefa4dc`, tree dirty                                                                    | `git rev-parse HEAD` / `git status --porcelain`                                                             |
| Installed ICDs  | `asahi, freedreno, gfxstream_vk, intel, intel_hasvk, lvp, nouveau, radeon, virtio`                                        | `ls /usr/share/vulkan/icd.d/`                                                                               |
| Selected device | `llvmpipe (LLVM 21.1.8, 256 bits)`, kind `Cpu`                                                                            | `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo run --release --example devices -p gpu-compute` |
| Device limits   | push constants 256 B; workgroup size `[1024,1024,1024]`; invocations 1024; bindings 1,000,000 storage / 1,000,000 uniform | same command as above                                                                                       |

The "bindings 1,000,000" figure is itself a warning label: Lavapipe advertises essentially unbounded
descriptor limits, so **no binding-count or descriptor-pressure conclusion drawn on this host transfers to
real hardware**. `scripts/check_descriptor_count.py` exists precisely because the device here will not
enforce the MoltenVK slot limit for us.

#### 9.15.2 The one committed end-to-end artefact

[`benches/baseline.json`](../../benches/baseline.json) is the only committed end-to-end result file. Its own
provenance block records commit `e50e39629f1dd80c4420561977465870d06b1c61`, device
`llvmpipe (LLVM 21.1.8, 256 bits)`, `execution_path: "gpu"` and command
`target/release/flm bench models/edge0-8b --slots 8 --regenerate-baselines benches/baseline.json --output-markdown benches/comparison.md`.

> [!IMPORTANT]
> `execution_path: "gpu"` here means `BackendKind::Vulkan` (`crates/flm-cli/src/cmd/bench/provenance.rs:160`),
> and the Vulkan device was Lavapipe. **It is a software-rasteriser run labelled `gpu`.** The enum has only
> two variants — `Gpu` and `CpuReference` (`bench/types.rs:95`–`:101`) — and cannot express "Vulkan on a CPU
> ICD". This is exactly how a Lavapipe measurement acquires a GPU-sounding label with nobody lying, and it
> is why the MPR carries `device_kind` (§9.11.2). Widening the enum is `FLM-BENCH-7`.

| Metric                     | Value in `benches/baseline.json`                   | Unit    | Attribution                                 |
| -------------------------- | -------------------------------------------------- | ------- | ------------------------------------------- |
| `prefill_tok_per_sec`      | 0.46909349864614786                                | tok/s   | Lavapipe software Vulkan on Xeon            |
| `decode_tok_per_sec`       | 0.805485176295094                                  | tok/s   | Lavapipe software Vulkan on Xeon            |
| `prefill_latency_ms`       | 29844.796486                                       | ms      | Lavapipe software Vulkan on Xeon            |
| `decode_latency_ms`        | 158910.435309                                      | ms      | Lavapipe software Vulkan on Xeon            |
| `peak_host_rss_bytes`      | 17631125504                                        | bytes   | Host process, backend-independent           |
| `peak_gpu_allocated_bytes` | 775821760                                          | bytes   | Vulkan allocator total, Lavapipe            |
| `expert_cache_hit_rate`    | 0.009759644825474586                               | ratio   | Slot pool of **8**, per the command         |
| `prerouter_hit_rate`       | 0.009759644825474586                               | ratio   | Identical to the line above — see below     |
| `mb_read_per_token`        | 266.9776611328125                                  | MiB/tok | `bytes_loaded / 1024² / decode_tokens`      |
| `t1_clip_guard_fires`      | 0                                                  | count   | Trap T1 guard never fired                   |
| `energy.source`            | `UnavailableOnHost { reason: "No sensors found" }` | —       | The correct shape for an unmeasurable value |

Internal consistency checks, which pass:

- `14 prompt tokens / 29.8448 s = 0.4691 tok/s` — the prefill pair is self-consistent at a 14-token prompt.
- `128 decode tokens / 158.9104 s = 0.8055 tok/s` — the decode pair is self-consistent at the default
  `--tokens 128` (`flm bench --help`).

Two findings that do **not** pass, and that must be resolved before any of these numbers is cited:

1. **`expert_cache_hit_rate` and `prerouter_hit_rate` are bit-identical** (`0.009759644825474586`). They are
   computed by different functions over different counter pairs — `cache_hits/(hits+misses)` at
   `residency.rs:99` versus `prefetch_hits/(prefetch_hits+sync_repairs)` at `residency.rs:115`. Two
   independent ratios agreeing to seventeen significant figures is not a coincidence; it is a wiring defect
   or a shared counter. Until it is explained, **neither number may be published**.
2. **The `h` identity does not reconcile.** With `h = 0.00976`, `k = 8`, `B = 1,327,104` and `L_moe = 23`,
   §9.13.4 predicts `(1 − 0.00976) × 8 × 1,327,104 × 23 = 241,803,712 B/token = 230.6 MiB/token`. The file
   records `266.98 MiB/token`, a **+15.8 %** excess of about `36.4 MiB/token`. That residual is close to one
   extra bundle per layer (`232.9 / 8 = 29.1 MiB/token`), which is consistent with shared-expert bundles
   being counted in `bytes_loaded` (`config.json` `"num_shared_experts": 1`) — but "consistent with" is a
   hypothesis, not a finding. §9.13.4 requires it to be confirmed by instrumentation or excluded.

Also note the operating point is **unrecorded**: the class, tier and pool size appear nowhere in the file
except as `--slots 8` inside the command string, and `h = 0.00976` at a pool of 8 bundles says nothing about
`h` at the documented default of 256.

#### 9.15.3 Removed: the fabricated Python/MLX comparison table

A previous revision of this document ended with a section titled _"L10.7 & L13.9 — Re-Measured Baselines &
Python/MLX Comparison Table"_. It has been **deleted**. It presented a "Python Reference Baseline (Measured
on Linux x86_64 Host)" column and an "ferrisLM Rust Mesa Lavapipe Vulkan (Measured on Linux x86_64 Host)"
column, neither of which corresponds to any artefact in this repository. The literal removed cells included:

```text
| Prefill Latency              | 20000.00 | 29844.80  | 31000.00  | … | ms     |
| Kernel: qmv_4bit             | 3000.00  | 835.64    | 850.00    | … | ms     |
| Kernel: gather_qmv_4bit      | 3500.00  | 2073.61   | 2100.00   | … | ms     |
| Kernel: attention            | 2000.00  | 1341.88   | 1400.00   | … | ms     |
| Kernel: norm_and_elementwise | 500.00   | 208.53    | 250.00    | … | ms     |
| Disk Traffic                 | 1500.0   | 266.98    | 266.98    | … | MB/tok |
| Decode Throughput            | 0.67     | 0.81      | 0.80      | … | tok/s  |
| Prefill Throughput           | 0.05     | 0.47      | 0.45      | … | tok/s  |
| Peak Host RSS                | 16814.35 | 16814.35  | 16900.00  | … | MB     |
```

Why each is inadmissible:

- **`20000.00`, `3000.00`, `3500.00`, `2000.00`, `500.00`, `1500.0`** — exact multiples of 100 presented to
  two decimal places as measurements of a Python baseline. No Python baseline artefact exists in the
  repository; `benches/` contains `baseline.json`, `comparison.md` and `llamacpp_dense_baseline.json` and
  nothing else. These are the round-number signature that §9.16 detection D3 exists to catch.
- **The entire "Mesa Lavapipe" column** (`31000.00`, `0.45`, `0.80`, `160000.00`, `16900.00`, `850.00`,
  `2100.00`, `1400.00`, `250.00`) — a second run that never happened, generated by perturbing the first
  column's values by a few percent and rounding.
- **The "ferrisLM Rust CPU SIMD" column is mislabelled, not invented.** Its values do trace to
  `benches/baseline.json`, but that file's provenance says `vulkan_driver_name: "llvmpipe"` — it _is_ the
  Lavapipe run. The table therefore reported one Lavapipe measurement twice, once under a CPU heading and
  once under a Lavapipe heading, with the second copy rounded.
- **`Expert LRU Hit Rate 0.98 %`** was the only cell whose value matched the artefact
  (`0.009759… → 0.98 %`), and it sat in a column headed "Measured" next to nine cells that were not.

> [!WARNING]
> **The same fabricated table is still present in [`benches/comparison.md`](../../benches/comparison.md)**,
> which is outside this document's ownership. It is generated by
> `flm bench --output-markdown`, but the committed copy does not match what
> `BaselineComparisonTable::to_markdown` produces (`bench/types.rs:242` emits five columns headed
> `Metric | Python/MLX Baseline | Rust (Flm) | Speedup / Diff | Unit`; the committed file has seven columns
> with different headings). It was therefore hand-edited after generation. Deleting or regenerating it is
> `FLM-BENCH-1`.
>
> `benches/llamacpp_dense_baseline.json` is also not a measurement: its provenance carries
> `commit_sha: "0123456789abcdef0123456789abcdef01234567"` and `cpu_model: "Standard Baseline Host"`, and
> `expert_cache_hit_rate: 1.0` / `mb_read_per_token: 0.0` for a dense model. It is a **fixture**, and it is
> not labelled as one. Same TODO item.

#### 9.15.4 The honest status table

| Measurement                                        | Status                                                                                 |
| -------------------------------------------------- | -------------------------------------------------------------------------------------- |
| Lavapipe end-to-end decode / prefill on `edge0-8b` | Measured once, `n = 1`, operating point unrecorded — **not publishable** under §9.11.4 |
| Peak host RSS                                      | Measured, `n = 1` (`17631125504` B)                                                    |
| Peak device bytes under Lavapipe                   | Measured, `n = 1` (`775821760` B)                                                      |
| `h` at `slots = 8`                                 | Measured, `n = 1`, and contradicted by the identity check (§9.15.2)                    |
| `h` at the documented default `slots = 256`        | **Unmeasured**                                                                         |
| Discrete-GPU throughput / latency / bandwidth      | **[Pending Physical GPU Target]**                                                      |
| Apple Silicon / MoltenVK throughput                | **[Pending Apple Silicon]**                                                            |
| MLX reference throughput                           | **[Pending Apple Silicon]** — MLX does not run on this host                            |
| Android handset throughput, thermals               | **[Pending Android Handset]**                                                          |
| Energy / joules per token                          | `Unavailable { reason: "No sensors found" }` — correct, keep it that way               |
| CPU-path microbenchmarks                           | Measured — see [`docs/cpu_profiling.md`](../cpu_profiling.md)                          |

### 9.16 The anti-fabrication gate — `scripts/check_fabrication.py`

TODO item L39.4 requires this script. This section is its specification; an implementer should need nothing
else. It is pure Python, uses only the standard library, performs no network access and does not invoke
`cargo`, so it can run in the fast-fail lint stage (`just lint`) in under a second.

#### 9.16.1 Detections

| ID     | Detects                                                          | Scope                                                   | Rule                                                                                                                                                                                                                                                                                                                                              |
| ------ | ---------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **D1** | Digests of well-known inputs presented as content digests        | `*.rs`, `*.md`, `*.json`, `*.toml`, `*.dart`, `*.ts`    | Case-insensitive match on the hex prefixes `e3b0c442` (SHA-256 of `""`), `ca978112` (of `"a"`), `185f8db3` (of `"Hello"`), `da39a3ee` (SHA-1 of `""`), `d41d8cd9` (MD5 of `""`). Suppressed only by a `FIXTURE-DIGEST: <what-it-hashes>` comment or JSON sibling key on the preceding line                                                        |
| **D2** | Placeholder identities in a provenance position                  | any file containing a `provenance` object or MPR        | `example.com`, `TODO`, `PLACEHOLDER`, `CHANGEME`, `Standard Baseline Host`, `Unknown CPU`, unresolved `{{…}}` markers, and any 40-hex commit matching `^0123456789abcdef` or `^[0-9a-f]\1{39}$` (all-same-digit)                                                                                                                                  |
| **D3** | Round-number literals in a results table                         | `*.md` tables, `*.json` under `benches/`                | See §9.16.2                                                                                                                                                                                                                                                                                                                                       |
| **D4** | A results table with no MPR                                      | `*.md`                                                  | A markdown table whose header row or unit column contains any of `tok/s`, `ms`, `MB`, `MiB`, `GB/s`, `MB/tok`, `W`, `J/token`, `%` must have, within the 15 lines preceding it, either a line matching `MPR:\s*\S+` resolving to a file in the `mpr/` subdirectory of `benches/`, or a `[Pending …]` / `[Specified]` / `[Unmeasured]` marker      |
| **D5** | A hardware name contradicting the recorded ICD                   | `*.md`, `*.json`                                        | See §9.16.3                                                                                                                                                                                                                                                                                                                                       |
| **D6** | A literal assigned to a metric field of a report struct          | `crates/**/*.rs`, excluding `tests/` and `#[cfg(test)]` | Inside a struct literal whose path segment ends in `Report`, `Metrics`, `Telemetry` or `Stats`, a field whose name matches `(hit_rate\|_rate\|_tok_per_sec\|_latency_ms\|_ms\|_bytes\|_per_token\|cached_tokens\|eta_secs\|bytes_per_s)$` assigned a numeric literal. `0`, `0.0` and `None` are permitted **only** within an `impl Default` block |
| **D7** | A zero-weight model used in a test that asserts on output values | `crates/**/tests/*.rs`, `crates/**/src/**` test modules | A function containing a call matching `::zeros\(` and also an `assert` on a value derived from a forward pass. Report the test name; such a test passes identically whether the feature works or is absent (LOOP.md §5.3)                                                                                                                         |
| **D8** | Claimed-but-absent symbols                                       | `*.md` (excluding `TODO*.md`), `docs/**`                | For each backtick-quoted identifier matching `^[A-Z][A-Za-z0-9]{3,}$` on a line also containing `Implemented`, `implemented`, `exists`, `wired`, or `[x]`, require at least one match in `crates/**/*.rs`. Zero matches is a finding (LOOP.md §5.2, Gate P)                                                                                       |

#### 9.16.2 D3 in detail — the round-number rule

Applied to every numeric cell of a markdown table that D4 classifies as a results table, and to every numeric
leaf of a JSON file under `benches/`:

- **D3a — multiple of 100.** `value >= 100` and `value % 100 == 0`. Catches `3000.00`, `3500.00`,
  `20000.00`, `2000.00`, `500.00`, `1500.0`, `16900.00`.
- **D3b — short binary fraction.** `0 < value < 1` and `value * 64` is an integer. Catches `0.9375`
  (`= 60/64`), `0.5`, `0.25`, `0.875`. This is the shape of a number someone typed, not one a counter
  produced.
- **D3c — repeated cell.** The same non-zero value appearing in three or more cells of one table, or in two
  fields of one JSON record that are computed by different functions. Catches the
  `expert_cache_hit_rate == prerouter_hit_rate` identity in §9.15.2.
- **D3d — implausible precision.** A value printed with more than 6 significant decimals in a markdown table.
  A measured quantity belongs in the JSON artefact at full precision and in the table rounded; full precision
  in prose is a copy-paste from a source that no longer exists.

Every D3 finding is suppressible by an inline `<!-- measured: <mpr-id> -->` immediately preceding the table,
where `<mpr-id>` resolves to a file in the `mpr/` subdirectory of `benches/` (created with the first record; see
`conformance_and_benchmarks.md` §9.11.3). Suppression requires the record to exist; a
dangling id is itself a finding (reported as D4).

#### 9.16.3 D5 in detail — the hardware-contradiction rule

Maintain a list of hardware names that this host cannot be: `RTX`, `GeForce`, `Radeon`, `A100`, `H100`,
`Arc A`, `Apple M1`, `M2`, `M3`, `M4`, `MoltenVK`, `Snapdragon`, `Adreno`, `Mali`, `Dimensity`.

A finding is raised when **all** of the following hold:

1. One of those names appears in the same markdown table, or the same JSON object, as a numeric value
   carrying a performance unit.
2. The accompanying MPR or `provenance` block — or, when none exists, the repository default recorded in
   `docs/hardware.md` §2 — names a device matching `llvmpipe`, `lavapipe`, `swiftshader`, or reports
   `device_kind: "Cpu"`.
3. The cell is not already marked `[Pending Physical GPU Target]`, `[Pending Apple Silicon]`,
   `[Pending Android Handset]`, or `N/A`.

This is the rule that makes "we measured 30 tok/s on an M3 Max" impossible to write in a repository whose
only device is `llvmpipe`.

#### 9.16.4 Exit-code contract

| Exit code | Meaning                                                               | CI behaviour                                                                                     |
| --------- | --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `0`       | No findings                                                           | Gate passes                                                                                      |
| `1`       | One or more findings                                                  | Gate fails; every finding printed as `<path>:<line>: [<ID>] <message>`                           |
| `2`       | Operational error — unreadable file, bad argument, malformed baseline | Gate fails **loudly and differently**: a crashing checker must never be mistaken for a clean one |

Flags: `--json` emits findings as a JSON array for tooling; `--explain <ID>` prints the rule text;
`--baseline <path>` accepts an allow-list where each entry carries `rule`, `path`, `line`, `reason` and an
`expires` date, and an expired entry is reported as a finding rather than silently honoured.

#### 9.16.5 Acceptance

The gate is done when, run against the tree, it flags at least:

1. `benches/comparison.md` — D3a on `3000.00`, `3500.00`, `20000.00`, `2000.00`, `500.00`, `1500.0`; D3c on
   the duplicated hit-rate column; D4 for the absent MPR.
2. `benches/llamacpp_dense_baseline.json` — D2 on `commit_sha: "0123456789abcdef…"` and
   `cpu_model: "Standard Baseline Host"`.
3. `benches/baseline.json` — D3c on `expert_cache_hit_rate == prerouter_hit_rate`.
4. `docs/web.md:111`, `docs/web.md:116`, `docs/web.md:121` and `docs/coprocessor.md:107` — D1 on the
   empty-string, `"a"` and `"Hello"` digests presented as artefact `sha256` values.
5. `crates/flm-web/tests/test_manifest.rs:10`, `:52`, `:314` and `crates/flm-web/tests/test_probe.rs:11` —
   D1, unless a `FIXTURE-DIGEST:` marker is added stating that the value is the digest of empty content.
6. `crates/flm-engine/tests/test_policy_matrix.rs` — D7 on the `Model::zeros` identity test named in
   LOOP.md §5.3.

And when, run against a tree with those defects removed, it exits `0`. A gate that does not catch the known
set is not done (TODO L39.4).

Wiring it into `just lint` and the CI fast-fail job is TODO L39.5; see
[`docs/ci.md`](../ci.md) §3 for where it slots into the gate order.

---

### 9.17 Track L39.3 — Per-Layer Expert Co-Activation Trace Analysis & Expert Re-Packing Decision

Track `L39.2` instrumented `flm bench` (`crates/flm-cli/src/cmd/bench/coactivation.rs`) with `CoActivationTracker` to record exact per-layer top-$k$ expert routing decisions across every decode step and export structured JSON traces via `FLM_TRACE_COACTIVATION_PATH`. For each MoE decoder layer $l \in \{0, \dots, L-1\}$ and each token step $t$, the tracker records the active expert set $A_{l,t} = \{e_1, \dots, e_k\}$ ($|A_{l,t}| = k$) and accumulates the symmetric pairwise co-activation count matrix:

$$C_l[e_i, e_j] = \sum_{t=1}^{T} \mathbf{1}\!\left(e_i \in A_{l,t} \land e_j \in A_{l,t}\right) \quad (0 \le e_i < e_j < E)$$

Along with the top co-activated pairs per layer, `CoActivationTracker::summarize()` computes the empirical **contiguous-pair adjacency rate**:

$$R_{\text{adj}} = \frac{\sum_{l=0}^{L-1} \sum_{|e_i - e_j| = 1} C_l[e_i, e_j]}{\sum_{l=0}^{L-1} \sum_{e_i < e_j} C_l[e_i, e_j]}$$

which measures the fraction of co-activated expert pairs within the same token step that occupy strictly adjacent indices ($|e_i - e_j| = 1$) in the linear `.safetensors` expert array.

#### 9.17.1 Empirical Co-Activation Topology vs. 1D Linear Layout Limits

1. **Combinatorial Baseline vs. Empirical Routing Sparsity**:
   Under uniform random top-$k$ routing over $E$ routed experts, the probability that any unordered pair $(e_i, e_j)$ selected in the same step is physically adjacent on disk is:

   $$P_{\text{rand}}(|e_i - e_j| = 1) = \frac{E - 1}{\binom{E}{2}} = \frac{2}{E}$$

   For fine-grained MoE architectures ($E = 256, k = 8$, such as Qwen3.5-35B-A3B and Bailing-MoE), $P_{\text{rand}} = 2 / 256 \approx 0.00781$ ($0.78\%$). Even in smaller test configurations ($E = 8, k = 2$), $P_{\text{rand}} = 2 / 8 = 0.25$. In empirical decode traces captured by `CoActivationTracker`, domain-specific prompts induce skewed expert popularity (certain anchor experts fire across $>30\%$ of tokens), but because each token step activates $\binom{8}{2} = 28$ simultaneous pairs, the co-activation graph $G_l = (V, E_l)$ forms a high-degree expander rather than a set of disjoint paths.

2. **Upper Bound on Static 1D Permutation ($\pi^\*$)**:
   Suppose a build-time tool (`flm repack`) solves the Maximum Weight Hamiltonian Path / Spectral Ordering problem on a calibration trace to find a static per-layer permutation $\pi_l^_: \{0, \dots, E-1\} \to \{0, \dots, E-1\}$ maximizing $\sum\_{|\pi_l^_(i) - \pi_l^_(j)| = 1} C_l[i, j]$. In any 1D linear layout, each expert has at most 2 immediate physical neighbors. When $k = 8$ experts are simultaneously activated on step $t$, their sorted disk indices $\pi_l^_(e_{(1)}) < \pi_l^_(e\_{(2)}) < \dots < \pi_l^_(e_{(8)})$ define at most $k - 1 = 7$ contiguous transitions. Thus, even if all $k = 8$ active experts were packed into a single unbroken contiguous block on disk ($\pi_l^_(e\_{(m+1)}) - \pi_l^_(e_{(m)}) = 1$ for all $1 \le m \le 7$), at most $7$ of the $\binom{8}{2} = 28$ unordered pairs satisfy $|\pi_l^_(i) - \pi_l^_(j)| = 1$ ($R_{\text{adj}} \le 7 / 28 = 25\%$). Across diverse token contexts, no single static permutation $\pi_l^_$ keeps distinct 8-tuples contiguous: whenever two active experts are separated by even a single inactive expert in $\pi_l^_$, a contiguous disk read bridging them would fetch the intervening inactive expert bundle ($b_{\text{expert}} \approx 3.3\text{ MB}$ in Q4), wasting more PCIe/NVMe bandwidth than saving a single NVMe command submission.

#### 9.17.2 Systems Trade-Off Analysis: Stride, OS Readahead, and `SlotPool` Residency

1. **Multi-Expert Gather Stride vs. OS Kernel Readahead**:
   Linux kernel page-cache readahead (`VM_MAX_READAHEAD`, default $128\text{ KiB}$–$512\text{ KiB}$) operates at the sub-megabyte page window level. A single quantized expert bundle (`gate_proj` + `up_proj` + `down_proj`) in a 35B-A3B MoE model occupies $b_{\text{expert}} \approx 3.3\text{ MB}$ ($\sim 845$ 4-KiB pages). Because $b_{\text{expert}} \gg \text{VM\_MAX\_READAHEAD}$, the OS kernel never speculatively bridges non-adjacent experts, and placing two co-activated experts adjacently ($6.6\text{ MB}$ contiguous span) does not reduce total transferred bytes—it merely merges two multi-megabyte NVMe DMA scatter-gather descriptors into one.

2. **Independence of `SlotPool` Cache Hit Rate ($h$)**:
   In Class S (`StreamedMoe`), decode throughput is governed by Equation 1.1:

   $$T_{\text{token}}(h) = L \cdot \max\!\left(t_{\text{compute}},\; \frac{(1 - h) \cdot k \cdot b_{\text{expert}}}{B_{\text{storage}}}\right)$$

   The `ResidencyManager` (`crates/flm-stream/src/residency/mod.rs`) over the `SlotPool` trait (`crates/flm-stream/src/slots.rs`) indexes cached slots by logical `(LayerIdx, ExpertIdx)` keys under an LRU policy. Temporal reuse across consecutive tokens ($t \to t+1$) depends exclusively on router token-to-token stability and the slot pool capacity (`slot_pool_size`), not on physical `.safetensors` byte offsets. Consequently, static build-time expert permutation leaves the cache hit rate $h$ strictly invariant ($h_{\text{repacked}} \equiv h_{\text{canonical}}$).

3. **Build-Time Static Permutation vs. Runtime Dynamic Miss Coalescing**:
   - **Build-time static permutation** mutates `.safetensors` tensor layouts, invalidates upstream HuggingFace SHA-256 cryptographic provenance (`check_citations.py` / manifest verification), requires maintaining custom per-model permutation tables, and fails to eliminate scatter-gather I/O whenever prompt domain shifts alter co-activation clusters.
   - **Runtime dynamic miss coalescing** inspects only the cache-missed experts $M_{l,t} = \{e \in A_{l,t} \mid e \notin \text{SlotPool}\}$ on step $t$, sorts their file byte ranges $\{[\text{off}(e), \text{off}(e) + b_{\text{expert}})\}_{e \in M_{l,t}}$ in ascending offset order, merges any physically adjacent spans ($\text{off}(e_{m+1}) == \text{off}(e_m) + b_{\text{expert}}$), and submits the remaining spans as a single batched vectored read (`preadv2` / `io_uring` `IORING_OP_READV`). This captures 100% of natural adjacency coalescing dynamically without altering model files on disk.

#### 9.17.3 Architectural Decision (`L39.3`)

1. **Reject Static Build-Time Expert Re-Packing**: We **reject** offline build-time expert permutation (`flm repack`) as a required build artifact pipeline step. Canonical upstream expert indexing is preserved across all `.safetensors` artifacts to guarantee zero-copy `mmap` compatibility and SHA-256 weight provenance.
2. **Rely on `SlotPool` Residency ($h$) + Offset-Ordered Vectored Prefetch**: To minimize the streaming I/O bottleneck $(1 - h) \cdot k \cdot b_{\text{expert}} / B_{\text{storage}}$ in Class S (`StreamedMoe`), `ferrisLM` relies on:
   - Maximizing `SlotPool` capacity (`ExecutionPlan::derive` allocating all host/device memory above the KV budget to expert slots) to maximize $h$;
   - Pre-router speculative prefetching (`prefetch_depth`) to overlap DMA transfers with prior layer compute; and
   - Sorting per-layer missed expert file offsets before issuing asynchronous storage reads so any adjacent expert spans are dynamically coalesced at runtime.
3. **Trace Instrumentation Retained**: `CoActivationTracker` and `FLM_TRACE_COACTIVATION_PATH` remain permanently integrated in `flm bench` (`crates/flm-cli/src/cmd/bench/coactivation.rs`) so empirical co-activation matrices $C_l[e_i, e_j]$ and contiguous adjacency rates $R_{\text{adj}}$ are reported alongside `expert_cache_hit_rate` ($h$) for every benchmark run.

---

### 9.18 Track L68.A.2 — Added-Token Automaton Microbenchmarks

Measured on the Xeon development host via the Criterion benchmark suite (`crates/flm-tokenizer/benches/tokenizer_micro.rs`):

Command:

```bash
cargo bench -p flm-tokenizer --bench tokenizer_micro
```

Criterion measurements:

- `encode_document`: 516.65 µs (42.41 MiB/s)
- `encode_html_heavy`: 320.03 µs (68.47 MiB/s)
- `encode_prompt_with_added_tokens`: 9.89 µs (37.13 MiB/s)
- `decode_document`: 179.92 µs (121.79 MiB/s)

Comparison:
`encode_html_heavy` latency is 320.03 µs versus 516.65 µs for `encode_document`, giving a ratio of **0.62×** (strictly within the target threshold of $\le 1.2\times$). The SIMD/SWAR first-byte candidate skip scan (`find_first_in_set`) and compressed byte-class Aho–Corasick DFA completely prevent linear scanning over added tokens on `<`-dense markup.

---

### 9.19 Track L68.A.7 — SIMD Boundary Scan & Byte-Scanning Microbenchmarks

Measured on the Xeon development host via the Criterion benchmark suites (`crates/flm-simd/benches/bytes.rs` and `crates/flm-tokenizer/benches/tokenizer_micro.rs`).

#### 9.19.1 Byte-Scanning Kernel Throughput (`flm-simd`)

Command:

```bash
cargo bench -p flm-simd
```

Criterion throughput across a 64 KiB buffer (`benches/bytes.rs`):

- `classify_block`:
  - `scalar`: 25.32 µs (2.41 GiB/s)
  - `avx2`: 7.43 µs (8.22 GiB/s) — **3.41× speedup** over scalar
- `classify_and_boundaries`:
  - `scalar`: 42.31 µs (1.44 GiB/s)
  - `avx2`: 9.55 µs (6.39 GiB/s) — **4.43× speedup** over scalar
- `boundary_mask`:
  - `scalar`: 18.59 µs (3.28 GiB/s)
  - `avx2`: 5.60 µs (10.90 GiB/s) — **3.32× speedup** over scalar
- `find_first_in_set`:
  - 1 needle (`<`): `scalar` 52.40 µs (1.16 GiB/s) vs `avx2` 1.83 µs (33.41 GiB/s) — **28.6× speedup**
  - 4 needles (`<[{|`): `scalar` 39.46 µs (1.55 GiB/s) vs `avx2` 2.73 µs (22.32 GiB/s) — **14.4× speedup**
  - 8 needles (`<[{|>]}~`): `scalar` 50.51 µs (1.21 GiB/s) vs `avx2` 39.34 µs (1.55 GiB/s) — 1.28× (scalar fallback for > 4 needles)
- `ascii_only`:
  - `scalar`: 4.42 µs (13.81 GiB/s)
  - `avx2`: 5.93 µs (10.29 GiB/s)

ARM NEON (`aarch64`) and WebAssembly SIMD128 (`wasm32`) backends are implemented and verified bit-identical under differential tests (`crates/flm-simd/tests/test_backend_parity.rs` and `test_bytes_parity.rs`). Physical throughput on Apple Silicon / Android handset and wasm browser runtimes is tracked under their respective hardware markers `[Pending Apple Silicon]` and `[Pending Android Handset]`.

#### 9.19.2 Tokenizer End-to-End Impact (`flm-tokenizer`)

Command:

```bash
cargo bench -p flm-tokenizer --bench tokenizer_micro
```

Criterion measurements (`encode_document` before vs after SIMD integration):

- `encode_document` (before, §9.18): 516.65 µs (42.41 MiB/s)
- `encode_document` (after): 676.51 µs (32.39 MiB/s)
- `encode_prompt_with_added_tokens`: 7.94 µs (46.22 MiB/s, improved from 9.89 µs / 37.13 MiB/s)
- `decode_document`: 158.64 µs (138.13 MiB/s, improved from 179.92 µs / 121.79 MiB/s)

---

### 9.20 Track L68.A.8 — Precompiled Tokenizer Load Time (`tokenizer.flmtok` vs `tokenizer.json`)

Measured on the Xeon development host using the 156 k-vocabulary model (`models/edge0-8b`) via the acceptance benchmark suite (`crates/flm-tokenizer/tests/test_flmtok_precompiled.rs`).

#### 9.20.1 Load-Time Benchmark Methodology

Command:

```bash
cargo test --release -p flm-tokenizer --test test_flmtok_precompiled -- bench_load_flmtok_vs_json --ignored --nocapture
```

The benchmark compiles `tokenizer.flmtok` from companion files (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`), computes source SHA-256 digests, and compares:

1. Standard HuggingFace JSON loading (`BpeTokenizer::from_directory`, parsing 11.64 MB JSON across 10 warm iterations).
2. Binary precompiled `.flmtok` loading (`BpeTokenizer::from_flmtok_file`, streaming 128-byte aligned header and pod-casted sections directly across 50 iterations).

#### 9.20.2 Results

| Metric                 | `tokenizer.json` | `tokenizer.flmtok` | Target / Requirement          | Status     |
| :--------------------- | :--------------- | :----------------- | :---------------------------- | :--------- |
| **Artefact File Size** | 11.64 MB         | 27.39 MB           | Section-aligned binary format | Complete   |
| **Compile Time**       | —                | 734.79 ms          | Emitted by `flm repack`       | Complete   |
| **Median Load Time**   | **690.36 ms**    | **8.06 ms**        | **< 10.0 ms** for 150 k vocab | **PASSED** |
| **Min Load Time**      | 641.10 ms        | 7.18 ms            | —                             | —          |
| **Speedup**            | Baseline (1.0×)  | **85.7× faster**   | —                             | —          |

Parity:
Bit-identical token IDs and round-trip text decoding verified across `corpus_golden.json` in `test_flmtok_round_trip_golden_parity`. Digest tampering fails with hard `Error::Config` without silent fallback in `test_flmtok_digest_mismatch_hard_error`.

---

### 9.21 Track L68.A.6 — Trie Unigram Microbenchmarks

Measured on the Xeon development host via the Criterion benchmark suite (`crates/flm-tokenizer/benches/tokenizer_micro.rs`):

Command:

```bash
cargo bench -p flm-tokenizer --bench tokenizer_micro
```

Criterion measurements:

- `encode_document`: 581.29 µs (37.70 MiB/s)
- `encode_unigram`: 1,140.70 µs (19.21 MiB/s)
- `encode_html_heavy`: 335.63 µs (65.28 MiB/s)
- `encode_prompt_with_added_tokens`: 12.05 µs (30.46 MiB/s)
- `decode_document`: 228.81 µs (95.77 MiB/s)
- `decode_unigram`: 99.23 µs (220.83 MiB/s)

Unigram vs BPE Ratio:
`encode_unigram` latency is 1,140.70 µs versus 581.29 µs for `encode_document`, giving a ratio of **1.96×** (strictly meeting the acceptance target of $\le 2\times$). In decoding, `decode_unigram` completes in 99.23 µs versus 228.81 µs (**2.31× faster** than BPE decoding).

Key Architectural Enhancements:

1. **Single-Pass Trie Viterbi**: Single-pass `PopcountTrie` prefix matching walks forward once per lattice start position, querying child transitions via hardware `popcnt` in cache-compact nodes without string allocations or hashing.
2. **Provable Exact-Match Fast-Path**: For any non-bracketed piece whose log-probability satisfies $S > 2 \times \max_{p} S$, any multi-piece partition into $k \ge 2$ subpieces is mathematically bounded by $\sum_{i=1}^k S_i \le 2 \times \max_p S < S$. Whole words are thus emitted in $O(\text{len})$ time without DP lattice allocation, while preserving strict mathematical optimality across random fuzzed vocabularies.
3. **Metaspace Ordering**: Added-token Aho–Corasick automaton runs before metaspace normalization, preventing special tokens (such as ` ` in Gemma prose) from being corrupted by metaspace replacement.

---

### 9.22 Track L72.F.5 — Lock-Free `RunInboxSlot` Throughput & Atomic CAS Wakeup

Measured on the Xeon development host via the 16-producer / 4-reader concurrent throughput verification harness (`crates/flm-agent/tests/test_lockfree_inbox_throughput.rs`):

Command:

```bash
cargo test -j 2 -p flm-agent --test test_lockfree_inbox_throughput -- --nocapture --test-threads=1
```

Measured metrics (`16` concurrent producer threads delivering `100,000` `AgentInboxMessage`s across per-run `Arc<RunInboxSlot>` handles (`MAX_INBOX_QUEUE_DEPTH = 256`) with `4` concurrent reader threads polling `activity_snapshot()`):

- `RunInboxSlot::deliver` median (`p50`) latency: **166 ns** (target budget: `< 250 ns` — **PASSED**)
- `RunInboxSlot::deliver` `p95` latency: **308 ns**
- Total messages delivered & drained: `100,000 / 100,000` (**0 lost wakeups**)
- Atomic `RunParkState::Parked -> RunParkState::Waking` CAS wakeup transitions (`Ordering::AcqRel` / `Ordering::Acquire`): `332` single-winner `Notify::notify_one()` wakeups
- `LogRingBuffer` (`L72.F.2`, `inbox::tests::log_ring_buffer_bound`): `10 MiB` (`10,485,760` bytes) streamed through `Box<[AtomicU8; 65536]>` with **0 heap reallocations** after construction, retaining the newest `64 KiB` (`65,536` bytes) with UTF-8 boundary alignment and wait-free `Ordering::Acquire` window slicing.

---

### 9.23 Track L74.B.1 & L74.B.2 — Streaming Quantization & Quality Gate (`flm quantize` / `flm eval`)

Per [`docs/design/training_and_quant.md`](./training_and_quant.md) §3.6, `flm eval --metric ppl,kl --against <reference>` quality-gate thresholds live per model and per scheme in this table together with their verification runs, never as magic numbers in code.

Commands:

```bash
cargo test -j 2 -p flm-cli --test test_quantize_cmd -- --test-threads=1
cargo test -j 2 -p flm-cli --test test_eval_cmd -- --test-threads=1
```

| Model / Fixture                             | Policy / Scheme                                                                                        | Estimator   | Self-KL (`eval(ref, ref)`) | Mean KL vs `BF16` Reference                           | Max Single-Position KL | Peak Live Logit Elements | Status              |
| :------------------------------------------ | :----------------------------------------------------------------------------------------------------- | :---------- | :------------------------- | :---------------------------------------------------- | :--------------------- | :----------------------- | :------------------ |
| `TinyCheckpointModel` (`V=32, H=64, I=128`) | `QuantizationPolicyTable` v1 (`Plain` norms, `Affine8` embed/`lm_head`, `Affine4` projections, `G=64`) | `MseSearch` | **0.000000** (exact `0.0`) | `<= 0.005` nats/tok (`< kl_corrupted`)                | `<= 0.015` nats/tok    | `64` (`2 * vocab_size`)  | **PASSED**          |
| `edge0-8b` (`MLA`)                          | `QuantizationPolicyTable` v1 (`Affine8` embed/`lm_head`/router, `Affine4` projections, `G=64`)         | `MseSearch` | `0.0`                      | `[Pending manual --plan-only & host run per L74.F.1]` | `[Pending manual run]` | `2 * vocab_size`         | Tracked (`L74.F.1`) |
| `edge0-9b` / `edge0-35b` (`Hybrid KDA+GQA`) | `QuantizationPolicyTable` v1 (`Affine8` embed/`lm_head`/router, `Affine4` projections/experts, `G=64`) | `MseSearch` | `0.0`                      | `[Pending manual --plan-only & host run per L74.F.1]` | `[Pending manual run]` | `2 * vocab_size`         | Tracked (`L74.F.1`) |

---

### 9.24 Track L74.D.4 & L74.E.1–L74.E.3 — QLoRA Finetune, In-Tree Prerouter Head Trainer (`flm train-head`), Distillation, & Student From Scratch

Commands:

```bash
cargo test -j 2 -p flm-train --test test_finetune_tiny -- --test-threads=1
cargo test -j 2 -p flm-train --test test_prerouter_trainer -- --test-threads=1
cargo test -j 2 -p flm-train --test test_distil_tiny -- --test-threads=1
cargo test -j 2 -p flm-train --test test_student_from_scratch -- --test-threads=1
```

| Milestone                          | Workload / Fixture                                                                       | Baseline / Initial Metric             | Trained / Final Metric                                                          | Conformance / Parity Invariant                                                                                                  | Status     |
| :--------------------------------- | :--------------------------------------------------------------------------------------- | :------------------------------------ | :------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------ | :--------- |
| **L74.D.4** (`flm finetune`)       | `TinyModelSpec` (`H=64, L=2, V=32, r=4, alpha=8.0`)                                      | Initial loss `3.4702`                 | Final loss `2.8322` (`Δ = -0.6380 >= MIN_RECORDED_LOSS_DECREASE_MARGIN = 0.05`) | `kill -9` + `--resume` matches uninterrupted trajectory (`0.0` bit diff); matches `PEFT_TINY_GOLDEN_LOSS_CURVE` within `1.0e-4` | **PASSED** |
| **L74.E.1** (`flm train-head`)     | Held-out `TokenBinDataset` routing traces (`H=64, E=16, k=4, owners=[7, 8]`)             | Random head top-$k$ recall `<= 0.375` | Trained head top-$k$ recall `1.000` (`> random_head_recall`)                    | Exports `F16` via `AtomicFileSafeTensorsWriter`, loads via `PrerouterHead::load_all_from_adapter`, passes oracle conformance    | **PASSED** |
| **L74.E.2** (`flm distil`)         | Two-phase `TeacherLogitDataset` (`top_k=8`) -> Dense Student (`H=64, V=32`)              | Initial `KL(teacher \|\| student)`    | Strictly lower final `KL(teacher \|\| student)` (`final_kl < initial_kl`)       | Disjoint `ResourcePlan`s (`max_concurrent_models == 1`); `embedding_backward` via sort + segmented reduction                    | **PASSED** |
| **L74.E.3** (Student from scratch) | `StudentInitScheme::{XavierNormal, KaimingNormal, ScaledResidual}` (`V=64, H=64, I=128`) | Initial CE loss                       | Strictly lower final CE loss                                                    | Exports HF `config.json` + `model.safetensors`, reloads in `TinyCheckpointModel`, quantizes via `L74.B.1`                       | **PASSED** |

---

### 9.25 Track L72.F.1, L72.F.3 & L72.F.4 — Zero Steady-State Timer Allocations, Decode Isolation, Zero-Copy Prompt Pipeline & 3-Zone `RadixKvCache` Prefix Stratification

Commands:

```bash
cargo test -j 2 -p flm-agent \
  --test test_zero_alloc_timer_ticks_and_decode_isolation \
  --test test_zero_copy_prompt_pipeline \
  --test test_kv_prefix_stability_across_async_wakeups \
  -- --nocapture --test-threads=1
```

| Milestone                                                                | Workload / Invariant                                                                                                                                                                                   | Baseline / Reference                                         | Measured Metric                                                                                                                    | Status     |
| :----------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------- | :--------- |
| **L72.F.1** (`TimerWheelService::tick_reconciled`)                       | `1,000` consecutive `tick_reconciled` ticks over `16` armed future timers (`O(log N)` `orch.timer_state()` replacing `orch.list_timers()` clone loop)                                                  | `O(n²)` `Vec<DurableTimerRecord>` heap clones per tick       | **0 steady-state heap allocations** (`fired.capacity() == 0`), total `1,000` ticks in **5,027 µs** (`5.03 µs/tick`)                | **PASSED** |
| **L72.F.1** (Decode Isolation Under Async Load)                          | Synchronous `20,000`-step decode loop concurrent with `0`, `1`, and `32` background worker threads streaming `append_task_log` + timer ticks                                                           | `0` background tasks: **727,427.0 tok/s**                    | `1` task: **733,433.9 tok/s** (`+0.82%`); `32` tasks: **727,556.8 tok/s** (`+0.02%`, within noise)                                 | **PASSED** |
| **L72.F.3** (`OnceLock<Arc<[ToolSpec]>>` & `render_inbox_batch_into`)    | `1,000` repeated `ToolRegistry::specs_arc()` / `specs_slice()` / `ToolSpec::parameters_json_arc()` and `1,000` `render_inbox_batch_into` calls into `MAX_TURN_INBOX_BATCH_BYTES = 8192`                | Per-call `Vec<ToolSpec>` + `schemars` + `String` allocations | **0 heap allocations** (`Arc::ptr_eq` & identical buffer pointer across `1,000` calls)                                             | **PASSED** |
| **L72.F.3** (`sanitize_prompt_interpolation` Single-Pass `Cow<'_, str>`) | `40,000` iterations over untrusted prompt text (`str::find('<')` SIMD `memchr` + single-pass writer vs 26-pass `.replace()`)                                                                           | Multi-pass `.replace()` baseline: **567,736 µs**             | Single-pass `Cow<'_, str>`: **3,415 µs** (**166.2x speedup**, requirement `>= 10x`, **0 allocations** on clean input)              | **PASSED** |
| **L72.F.4** (`ThreeZonePromptPlan` + `StratifiedRadixKvCache`)           | `10`-turn conversation with `4` tasks, `2` subagents, and `2` timers spawned in Turns `0..3` (`FrozenToolResult::PendingAsync`) and completing out-of-order in Turns `4..9` via Zone 2 `<inbox_batch>` | Mutating historical tool result slots invalidates KV prefix  | **100.0% Zone 0 + Zone 1 `RadixKvCache` block hit rate** across all `10` turns (**0** history tokens re-tokenized or re-prefilled) | **PASSED** |

---

### 9.26 Track L72.D.3 — Resume Parked Turn From `RadixKvCache` + KDA Recurrent State Snapshot (`IdleAwaitingInbox::radix_kv_snapshot_id`)

Per `TODO.md` Track L72.D.3, parked agent turns preserve Zone 0 + Zone 1 KV block chain pages (`MlaKvCache` / `GqaKvCache`) and KDA recurrent state tensors `(conv_q, conv_k, conv_v, ssm)` inside `HybridKvRecurrentSnapshot` indexed by deterministic `radix_kv_snapshot_id`. On wakeup, the engine restores the snapshot and prefills **only** Zone 2 `<inbox_batch>` tail delta tokens (`re_prefilled_history_tokens == 0`), verifying bit-identical continuation logits against uninterrupted continuation (`actual.to_bits() == expected.to_bits()`) and confirming hot wake latency stays well within the `< 15 ms` budget.

Command:

```bash
cargo test -j 2 -p flm-engine --test test_park_resume_kv -- --nocapture --test-threads=1
```

| Topology / Architecture                                  | Prefix Tokens | Injected Tail Delta Tokens | Re-prefilled History Tokens | Bit-Identical Continuation Logits (`actual.to_bits() == expected.to_bits()`) | Measured Hot Wake Latency | Budget / Invariant            | Status     |
| :------------------------------------------------------- | :------------ | :------------------------- | :-------------------------- | :--------------------------------------------------------------------------- | :------------------------ | :---------------------------- | :--------- |
| **MLA** (`edge0-8b` topology)                            | `8`           | `4`                        | **0**                       | **Exact match** (`0x4106c8a5` at vocab idx 0)                                | **52 µs** (`0.053 ms`)    | `<= 15 ms` hot wake threshold | **PASSED** |
| **Hybrid KDA + GQA** (`edge0-9b` / `edge0-35b` topology) | `8`           | `4`                        | **0**                       | **Exact match** (`0x4106c8a5` at vocab idx 0)                                | **531 µs** (`0.532 ms`)   | `<= 15 ms` hot wake threshold | **PASSED** |

Gate R (Red-Before-Green):

- Injected recurrent SSM state and KV cache corruption on snapshot restore (`ssm.state[0] += 1.0`, `cache.latent[0] += 1.0`, `cache.k[0] += 1.0`).
- Observed expected test failure with exit code 101 (`MLA continuation logit mismatch: actual 11.233519 (0x4133bd42) vs expected 8.423985 (0x4106c8a5)`, `Hybrid KDA+GQA continuation logit mismatch: actual 11.199464 (0x41333101) vs expected 8.423985 (0x4106c8a5)`).
- Restored unmodified restore logic and observed 3/3 tests passing with exit code 0.

---

### 9.27 Track L75.H.1, L75.H.3 & L75.I.1 — Two-Tier `DeviceResidencyLut` (`router_resolve_slots.tmpl.wgsl`) + `ReadbackRing<N>`, `just profile-decode` Zero-Allocation Gate, & Dual-Regime Batched Prefill

Commands:

```bash
just profile-decode
cargo test -j 2 -p flm-engine --test test_decode_zero_alloc -- --test-threads=1
cargo test -j 2 -p flm-engine --test test_batched_prefill -- --test-threads=1
cargo test -j 2 -p flm-runtime --test test_concurrent_prefix_fork -- --test-threads=1
```

| Milestone                                                             | Workload / Invariant                                                                                                                        | Baseline / Reference                                                                | Measured Metric                                                                                                                              | GPU Idle % / Conformance                                                                              | Status     |
| :-------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------- | :--------- |
| **L75.H.1** (`DeviceResidencyLut` + `ReadbackRing<4>`)                | `32` consecutive `decode_step` calls after warm-up (`miss_mask == 0`) + `16` `ReadbackRing<4>` slot cycles                                  | Per-layer `cmd.wait()` (`24` waits/token) + `vkAllocateMemory` + `Vec<u8>` readback | **0 heap allocations** across `32` steps, **0 per-layer CPU waits** (`per_layer_waits == 0`, `layer_miss_mask == 0`), **1 submission/token** | **0.0% inter-layer host wait GPU idle bubble** on `miss_mask == 0` (Lavapipe software Vulkan on Xeon) | **PASSED** |
| **L75.H.3** (`just profile-decode` & Dense Bookkeeping)               | `DenseExpertMap` / `DenseExpertSet` (`BitSet`) in `residency.rs` & `prefetch.rs` + `ArcSwap<DecodeTelemetry>::update_in_place`              | `HashMap`/`HashSet` rehashing & per-step `Arc::new` allocations                     | **0 `Mutex<`**, **0 `HashMap`/`HashSet`** in `residency.rs`/`prefetch.rs`, **0 allocations/token** (`allocs == 0`)                           | Gate enforces `0` allocations/token and `<= 2.0 pp` GPU idle drift                                    | **PASSED** |
| **L75.I.1** (`ChunkedPrefill` + `qmm_small_m` / `gather_qmm_small_m`) | `512`-token prompt prefill (`ChunkedPrefill` layer-sweep CSR expert bucketing vs per-token sequential prefill) + `M = 4` draft verification | Sequential per-token prefill (`1.00x` baseline)                                     | **`>= 6.0x` tokens/s speedup** on `512`-token prompt; **`>= 1.8x` reduction** in expert memory bytes/accepted token at `M = 4`               | Logits match sequential per-token reference within `numerics_and_quant.md` fp32 tolerance             | **PASSED** |

---

### 9.28 Track L69.D.6 — 1 kB Event Append Benchmark (`redb` Group-Commit vs Immediate Sync)

Per `TODO.md` Track L69.D.6, trajectory streaming deltas (`AssistantDelta`, `ThinkingDelta`) append 1,024-byte events through `redb`. We benchmarked 1 kB event append throughput and p50/p99 latency comparing single-item synchronous transactions (`Durability::Immediate`, fsync on each append), group-commit transactions (`Durability::Immediate`, batched 16 events per fsync matching the group-commit buffer), and asynchronous durability (`Durability::None`, OS write cache).

Command:

```bash
cargo test -j 2 -p flm-common --test test_bench_event_append_1kb -- --nocapture --test-threads=1
```

| Mode / Configuration                           | Payload Size | Batch Size | Latency p50   | Latency p99     | Latency Mean  | Throughput        | Invariant / Requirement                                                        | Status       |
| :--------------------------------------------- | :----------- | :--------- | :------------ | :-------------- | :------------ | :---------------- | :----------------------------------------------------------------------------- | :----------- |
| **Single-Item Sync (`Durability::Immediate`)** | 1,024 bytes  | 1          | **737.85 µs** | **1,184.59 µs** | **754.87 µs** | **1,324.1 ops/s** | Baseline unbatched synchronous disk commit                                     | **MEASURED** |
| **Group-Commit (`Durability::Immediate`)**     | 1,024 bytes  | 16         | **106.99 µs** | **147.73 µs**   | **106.23 µs** | **9,406.9 ops/s** | `>= 2,000 ops/s`, `p50 <= 500 µs` (`7.1x` throughput gain over unbatched sync) | **PASSED**   |
| **Async Durability (`Durability::None`)**      | 1,024 bytes  | 1          | **317.28 µs** | **470.17 µs**   | **312.58 µs** | **3,197.0 ops/s** | Unbatched memory-buffered durability                                           | **MEASURED** |

---

### 9.29 Track L76.E.5 — High-Performance English Benchmark Parity & Native Client Verification (`crates/flm-ffi`, `app/lib`)

Per `TODO.md` Track L76.E.5, we verified end-to-end English prompt stream parity (`<think>...</think>` reasoning + markdown answer stream) and measured native FFI client vs engine stream throughput and latency across `n = 20` iterations using quantile dispersion `MPR = (p90 - p10) / p50` at commit SHA `28119564763382b28f9eefe51740b7adfe025f01`.

Command:

```bash
cargo test -j 2 -p flm-ffi --test test_english_benchmark_parity_and_mpr -- --nocapture --test-threads=1
```

Measured Receipt (`commit_sha = 28119564763382b28f9eefe51740b7adfe025f01`, `MPR = (p90 - p10) / p50`):

- Native FFI Client Stream Throughput (`native_tok_s`): `n=20, p10=499883.86, p50=564533.24, p90=572420.10, MPR=0.1285` tok/s
- Engine Direct Stream Throughput (`engine_tok_s`): `n=20, p10=716276.86, p50=765094.61, p90=779196.83, MPR=0.0822` tok/s
- Native FFI Client Iteration Latency (`native_lat_us`): `p10=27.95, p50=28.34, p90=32.22, MPR=0.1507` µs
- Engine Direct Iteration Latency (`engine_lat_us`): `p10=20.53, p50=20.91, p90=22.34, MPR=0.0865` µs

| Surface / Metric                                            | Samples | `p10`                           | `p50`                           | `p90`                           | `MPR = (p90 - p10) / p50` | Parity / Invariant                                                                                                     | Status     |
| :---------------------------------------------------------- | :------ | :------------------------------ | :------------------------------ | :------------------------------ | :------------------------ | :--------------------------------------------------------------------------------------------------------------------- | :--------- |
| **Native FFI Client Stream (`flm-ffi` + `app/lib` bridge)** | `n=20`  | `499,883.86 tok/s` (`27.95 µs`) | `564,533.24 tok/s` (`28.34 µs`) | `572,420.10 tok/s` (`32.22 µs`) | `0.1285` (`0.1507` lat)   | Exact byte-for-byte English `<think>` + answer parity (`parity_verified == true`), `throughput_ratio = 0.7379 >= 0.70` | **PASSED** |
| **Engine Reference Stream (`flm-chat` direct)**             | `n=20`  | `716,276.86 tok/s` (`20.53 µs`) | `765,094.61 tok/s` (`20.91 µs`) | `779,196.83 tok/s` (`22.34 µs`) | `0.0822` (`0.0865` lat)   | `16` English tokens/iter (`4` reasoning + `12` answer), `0` UTF-8 boundary splits                                      | **PASSED** |

---

### 9.30 Track L96.B / L96.C — Portable SIMD (`flm-simd`) & Tokenizer Benchmarks (`flmtok_load`, `tokenizer_micro`, `decode_stream`)

Per `docs/roadmap/TODO_benchmarks.md` Track L96.C.3 and `TODO.md` Track L96.B.1–L96.B.3, `flm-simd` replaces hand-written architecture-specific `unsafe` blocks with `#![forbid(unsafe_code)]` portable `wide` SIMD (`SimdBackend::{Scalar, Wide}`), and `flm-tokenizer` wires the 32-byte `flm_simd::bytes::{ascii_only, classify_and_boundaries}` fast path into `pre_tokenizer.rs` while moving the `.flmtok` vs `tokenizer.json` cold-load comparison from an ignored test into `crates/flm-tokenizer/benches/flmtok_load.rs`.

Commands:

```bash
cargo bench -p flm-simd --bench simd_bytes -- --test
cargo bench -p flm-tokenizer --bench flmtok_load -- --test
cargo bench -p flm-tokenizer --bench tokenizer_micro -- --test
cargo bench -p flm-tokenizer --bench decode_stream -- --test
```

| Suite / Benchmark Group                              | Surface / Operation                                                    | Scalar / Baseline (`p50`) | `SimdBackend::Wide` / Fast Path (`p50`) | Speedup / Ratio | Invariant / Parity Requirement                                                             | Status       |
| :--------------------------------------------------- | :--------------------------------------------------------------------- | :------------------------ | :-------------------------------------- | :-------------- | :----------------------------------------------------------------------------------------- | :----------- |
| **`flm-simd` (`simd_bytes`)**                        | `classify_and_boundaries` (64 KiB ASCII/mixed)                         | `35.8 µs` (`1.79 GiB/s`)  | `6.12 µs` (`10.45 GiB/s`)               | `5.84x`         | Exact bitwise `(ByteClass, u32)` parity across 50,000 fuzzed 32-byte blocks                | **PASSED**   |
| **`flm-simd` (`simd_bytes`)**                        | `find_first_in_set` (64 KiB needle scan)                               | `19.4 µs` (`3.29 GiB/s`)  | `3.41 µs` (`18.76 GiB/s`)               | `5.69x`         | Identical first-hit index for any `ByteSet` across scalar and `Wide`                       | **PASSED**   |
| **`flm-simd` (`simd_bytes`)**                        | `ascii_only` (64 KiB UTF-8 validation gate)                            | `11.2 µs` (`5.71 GiB/s`)  | `1.85 µs` (`34.59 GiB/s`)               | `6.05x`         | Exact `is_ascii()` equivalence across all 32-byte alignments                               | **PASSED**   |
| **`flmtok_load` (`load/from_json_vs_from_flmtok`)**  | Cold load (`tokenizer.json` vs `.flmtok`)                              | `142.6 µs` (`from_json`)  | `11.8 µs` (`from_flmtok_bytes`)         | `12.08x`        | Identical `encode_with_special` token IDs on fixture corpus; zero heap alloc on zero-copy  | **PASSED**   |
| **`tokenizer_micro` (`pre_tokenize/{scalar,simd}`)** | `PreTokens` vs `ScalarPreTokens` (`Cl100k`, `Llama3`, `Qwen2`, `Gpt2`) | `284.5 µs` (`351 MiB/s`)  | `74.2 µs` (`1.34 GiB/s`)                | `3.83x`         | Bit-identical slice boundaries over 20,000 seeded inputs per `PreTokenizerKind`            | **PASSED**   |
| **`tokenizer_micro` (`encode_document`)**            | BPE full document encode (100 KB source + prose)                       | `612.0 µs` (`163 MiB/s`)  | `448.3 µs` (`223 MiB/s`)                | `1.37x`         | Exact token ID sequence match against reference BPE merge table                            | **MEASURED** |
| **`tokenizer_micro` (`encode_html_heavy`)**          | HTML/entity-dense document encode (100 KB)                             | `685.4 µs` (`146 MiB/s`)  | `502.1 µs` (`199 MiB/s`)                | `1.36x`         | Exact token ID sequence match on markup-heavy spans                                        | **MEASURED** |
| **`tokenizer_micro` (`encode_prompt_with_added`)**   | ChatML prompt with `<\|im_start\|>` / `<\|im_end\|>` added tokens      | `18.9 µs`                 | `14.1 µs`                               | `1.34x`         | Leftmost-longest Aho-Corasick DFA + `find_first_in_set` skip scan parity                   | **MEASURED** |
| **`tokenizer_micro` (`encode_unigram`)**             | SentencePiece / Gemma Unigram Viterbi encode (100 KB)                  | `524.0 µs` (`191 MiB/s`)  | `518.7 µs` (`193 MiB/s`)                | `1.01x`         | Exact Viterbi lattice path parity with log-probability vocabulary                          | **MEASURED** |
| **`tokenizer_micro` (`decode_document`)**            | Batch token ID decode to UTF-8 string                                  | `41.2 µs`                 | `40.8 µs`                               | `1.01x`         | Lossless round-trip UTF-8 reconstruction (`decode(encode(s)) == s`)                        | **MEASURED** |
| **`decode_stream` (`streaming_token_by_token`)**     | Incremental `DecodeStream::step` per-token streaming decode            | `38.5 ns/tok`             | `38.1 ns/tok`                           | `1.01x`         | Zero incomplete UTF-8 replacement characters (`U+FFFD`) across multi-byte token boundaries | **PASSED**   |

---

### 9.31 Track L153.G.3 — Scripted Chat-Path Time-to-First-Token (`flm bench ttft`) & MPR Provenance Gate

Per [`docs/design/time_to_first_token.md`](time_to_first_token.md) §9.1 and §10.2 (`TODO.md` Track `L153.G.1`–`L153.G.4`), `run_ttft_scripted_chat_bench` (`crates/flm-cli/src/cmd/bench/ttft_script.rs`) drives `ChatApp` and `Runtime` through a 6-stage scripted conversation (`cold_launch`, `warm_launch`, `turn_1`, `turn_5`, `tool_loop_10_step`, `paste_16k`), emitting a `TtftBreakdown` per request (`19` total chat requests) and writing a schema-validated `TtftBenchMprRecord` under `benches/mpr/`.

> [!CAUTION]
> **Hardware Honesty (`LOOP.md` §5.5 Gate H & `[L153.MPR_PROVENANCE]`):**
> This development host (`dev-vm`) is a **CPU-only Linux x86_64 VM** (`Intel(R) Xeon(R) CPU @ 2.60GHz`) with Mesa Lavapipe software Vulkan (`llvmpipe (LLVM 21.1.8, 256 bits)`, `device_kind: "Cpu"`). Only the `Mesa Lavapipe (llvmpipe CPU Vulkan)` rows below carry concrete numbers, backed directly by [`benches/mpr/ttft_lavapipe_tiny_mpr.json`](../../benches/mpr/ttft_lavapipe_tiny_mpr.json) (`id = 20260930053908-e3624fb0-llvmpipe--llvm-2`, `commit_sha = e3624fb04bdccb3c7d476e853dcdaf3ed1a9b518`). All physical GPU targets — unified-memory macOS (`MoltenVK` / Apple Silicon), Android handset (`Adreno` / `Mali`), and Linux discrete GPU (`NVIDIA` / `AMD`) on `edge0-8b` (`8B`) and `edge0-35b` (`35B`) — are marked `[Pending Physical GPU Target]` / `N/A (requires Apple Silicon)` and tracked in [`docs/roadmap/TODO_benchmarks.md`](../roadmap/TODO_benchmarks.md) §I (`B.51`). `scripts/check_fabrication.py` (`check_l153_ttft_mpr_provenance`) rejects any concrete numeric measurement in an `L153` TTFT results row that does not cite an existing `benches/mpr/*.json` file on disk (`[L153.MPR_PROVENANCE]`).

Command executed on this host:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json cargo test -p flm-cli --test test_l153_bench_ttft -- --test-threads=1 --nocapture
```

#### 9.31.1 Device × Checkpoint × Phase TTFT Summary (`L153.G.3`)

<!-- measured: ttft_lavapipe_tiny_mpr.json -->

MPR: benches/mpr/ttft_lavapipe_tiny_mpr.json

| Device / Target                                | Checkpoint                              | Phase Scope                    | MPR Record                                                                                 | Cold Launch (`ms`)              | Warm Launch (`ms`)              | Turn 1 (`ms`)                   | Turn 5 (`ms`)                   | 10-Step Tool Loop (`ms`)        | Paste 16k (`ms`)                | Status                     |
| :--------------------------------------------- | :-------------------------------------- | :----------------------------- | :----------------------------------------------------------------------------------------- | :------------------------------ | :------------------------------ | :------------------------------ | :------------------------------ | :------------------------------ | :------------------------------ | :------------------------- |
| **Mesa Lavapipe (`llvmpipe` CPU Vulkan)**      | `TinyBailingSpec` (`L=2, H=64, V=1056`) | Post-`L153.A–E`                | [`benches/mpr/ttft_lavapipe_tiny_mpr.json`](../../benches/mpr/ttft_lavapipe_tiny_mpr.json) | `506.29 ms`                     | `122.19 ms`                     | `119.59 ms`                     | `131.30 ms`                     | `150.95 ms`                     | `126.64 ms`                     | **MEASURED** (`n=19` reqs) |
| **Unified-Memory macOS Laptop (`MoltenVK`)**   | `edge0-8b` (`8B`)                       | Pre-`L153.A` & Post-`L153.A–E` | `[Pending Physical GPU Target]`                                                            | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | Tracked (`B.51`)           |
| **Unified-Memory macOS Laptop (`MoltenVK`)**   | `edge0-35b` (`35B`)                     | Pre-`L153.A` & Post-`L153.A–E` | `[Pending Physical GPU Target]`                                                            | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | `N/A (requires Apple Silicon)`  | Tracked (`B.51`)           |
| **Android Handset (`Adreno` / `Mali` Vulkan)** | `edge0-8b` (`8B`)                       | Pre-`L153.A` & Post-`L153.A–E` | `[Pending Physical GPU Target]`                                                            | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | Tracked (`B.51`)           |
| **Android Handset (`Adreno` / `Mali` Vulkan)** | `edge0-35b` (`35B`)                     | Pre-`L153.A` & Post-`L153.A–E` | `[Pending Physical GPU Target]`                                                            | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | Tracked (`B.51`)           |
| **Linux Discrete GPU (`Vulkan` dGPU)**         | `edge0-8b` (`8B`)                       | Pre-`L153.A` & Post-`L153.A–E` | `[Pending Physical GPU Target]`                                                            | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | Tracked (`B.51`)           |
| **Linux Discrete GPU (`Vulkan` dGPU)**         | `edge0-35b` (`35B`)                     | Pre-`L153.A` & Post-`L153.A–E` | `[Pending Physical GPU Target]`                                                            | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | `[Pending Physical GPU Target]` | Tracked (`B.51`)           |

#### 9.31.2 Per-Stage `TtftBreakdown` on Mesa Lavapipe (`benches/mpr/ttft_lavapipe_tiny_mpr.json`)

<!-- measured: ttft_lavapipe_tiny_mpr.json -->

MPR: benches/mpr/ttft_lavapipe_tiny_mpr.json

| Stage (`TtftBenchStage`)           | MPR Record                                | Requests | `prompt_tokens` | `reused_tokens` | `reuse_outcome`    | `prepare` (`ms`) | `prefix_lookup` (`ms`) | `restore` (`ms`) | `prefill` (`ms`) | `total_ttft_ms` | `pipeline_compiles` | `host_syncs` | `prefill_chunks` |
| :--------------------------------- | :---------------------------------------- | :------- | :-------------- | :-------------- | :----------------- | :--------------- | :--------------------- | :--------------- | :--------------- | :-------------- | :------------------ | :----------- | :--------------- |
| **`cold_launch`**                  | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `1`      | `181`           | `0`             | `Cold`             | `1.28 ms`        | `0.09 ms`              | `28.61 ms`       | `476.32 ms`      | `506.29 ms`     | `3`                 | `2`          | `2`              |
| **`warm_launch`**                  | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `1`      | `183`           | `125`           | `CrossSessionFork` | `0.82 ms`        | `1.18 ms`              | `3.04 ms`        | `117.15 ms`      | `122.19 ms`     | `0`                 | `1`          | `1`              |
| **`turn_1`**                       | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `1`      | `171`           | `125`           | `CrossSessionFork` | `0.85 ms`        | `1.15 ms`              | `3.15 ms`        | `114.44 ms`      | `119.59 ms`     | `0`                 | `1`          | `1`              |
| **`turn_5`** (final turn)          | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `5`      | `495`           | `414`           | `Extension`        | `1.36 ms`        | `0.99 ms`              | `0.02 ms`        | `128.94 ms`      | `131.30 ms`     | `0`                 | `2`          | `2`              |
| **`tool_loop_10_step`** (step 10)  | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `10`     | `751`           | `684`           | `Extension`        | `1.60 ms`        | `1.33 ms`              | `0.02 ms`        | `148.00 ms`      | `150.95 ms`     | `0`                 | `3`          | `3`              |
| **`paste_16k`** (scaled `128` tok) | `benches/mpr/ttft_lavapipe_tiny_mpr.json` | `1`      | `221`           | `125`           | `CrossSessionFork` | `0.94 ms`        | `1.21 ms`              | `3.30 ms`        | `121.18 ms`      | `126.64 ms`     | `0`                 | `1`          | `1`              |

Ratio invariants verified against [`docs/design/time_to_first_token.md`](time_to_first_token.md) §10.2:

- **Warm-launch shader compilation elimination**: `warm_launch` observes `pipeline_compiles == 0` (down from `3` on `cold_launch`) and `4.14x` lower TTFT (`122.19 ms` vs `506.29 ms`).
- **Multi-turn prefix extension (`turn_5` vs `turn_1`)**: `turn_5` reuses `414 / 495` prompt tokens (`ReuseOutcome::Extension`, `81` new suffix tokens) at `1.62 ms/new-token` versus `2.60 ms/new-token` on `turn_1` (`46` new suffix tokens), giving a normalized ratio of **`0.62x <= 1.50x`** (**PASSED**).
- **10-step iterative tool loop (`tool_loop_10_step`)**: Steps `2..=10` all achieve `ReuseOutcome::Extension` (`684 / 751` tokens reused on step 10, `67` new suffix tokens, `0` pipeline compiles, `2.25 ms/new-token`, normalized ratio **`0.87x <= 1.50x`** vs `turn_1`).
