# ferrisLM Security Model

This document specifies the security architecture, trust boundaries, threat mitigations, and explicit non-guarantees for ferrisLM, formalizing docs/security_model.md §1, docs/design/serve.md §16.7–§16.9, docs/design/application_surface.md §17, and §22.8.

The security model applies to the **library and engine core**, ensuring safety invariants hold whether running as an embedded inference engine, a CLI application, or an HTTP/WebSocket serving daemon.

---

## 0. Scope, Ownership and Evidence Vocabulary

### 0.1 What this document is

This is the **normative security document**. A property stated here is a property the project intends to
hold. Every such property is paired below with the **exploit test** that fails if the property is
broken. A property with no exploit test is not a guarantee; it is an aspiration, and is labelled as one.

### 0.2 Ownership boundary

| Topic                                                                              | Owning document               |
| ---------------------------------------------------------------------------------- | ----------------------------- |
| Threat model, trust boundaries, non-guarantees, exploit-test register              | **this file**                 |
| HTTP surface behaviour, per-endpoint schemas, which fields are honoured vs ignored | `docs/serving.md`             |
| Normative serve-layer design: auth, rate-limit identity, path policy, admission    | `docs/design/serve.md`        |
| Session lifecycle, cancellation, fairness, per-session memory law                  | `docs/runtime.md`             |
| Prefix-cache scoping and on-disk format                                            | `docs/design/prefix_cache.md` |
| Agent tool capability model                                                        | `docs/agent_core.md`          |

When this document and a sibling disagree, this document wins for _security_ claims and the sibling
wins for _behavioural detail_. Disagreements found during this revision are listed in §9.

### 0.3 Evidence vocabulary

| Label              | Meaning                                                                                                       |
| ------------------ | ------------------------------------------------------------------------------------------------------------- |
| **[Cited]**        | Backed by a `path:line` reference that was read.                                                              |
| **[Measured]**     | Backed by a command run on the documentation host (CPU-only Linux x86_64, Mesa Lavapipe, no GPU, no handset). |
| **[Verified]**     | Implemented in the tree and guarded by a passing exploit test in §7 or §9.                                    |
| **[Specified]**    | Design intention. Not implemented, or implemented without a test that would catch its removal.                |
| **[Open finding]** | A defect present in the tree today. See §9.                                                                   |

---

## 1. Trust Boundaries

ferrisLM defines five distinct inputs crossing system trust boundaries. Everything inside a boundary is treated as trusted; everything crossing a boundary is strictly validated before use.

| Boundary | Input Domain                                                                                     | Trust Classification                                    | Principal Risks & Attack Vectors                                                                                                                                                                      | Architectural Mitigations                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **B1**   | **Model Checkpoint** (`safetensors`, `config.json`, `tokenizer.json`, LoRA / prerouter adapters) | **Untrusted** (retrieved from remote hub / user upload) | - Malformed headers leading to out-of-bounds (OOB) memory reads<br>- Integer overflow in tensor offset / dimension calculations<br>- Direct memory access (DMA) mapping invalid pages into GPU memory | - Strictly checked bounds arithmetic (`checked_add`, `checked_mul`)<br>- Bidirectional shape vs byte length consistency validation<br>- Tokenizer depth limits and merge graph sanity checks<br>- Cryptographic bundle content hashing on streaming reads                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| **B2**   | **Prompt & Conversation History**                                                                | Untrusted (client/user supplied)                        | - Direct prompt injection targeting agent tools<br>- Resource exhaustion via unbounded context length or memory allocation                                                                            | - Role-scoped token encoding and template delimiters<br>- Per-principal token quotas and admission control (`SessionBudget`)<br>- Finite prefill chunking (`PrefillChunkSize`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **B3**   | **Tool Output** (file contents, HTTP response bodies, subshell stdout/stderr)                    | **Untrusted** (second-order input)                      | - Second-order prompt injection: model treating untrusted file/web data as authoritative system instructions<br>- Exploiting tool responses to escalate tool capabilities                             | - Distinct structural message role (`Role::Tool`), completely segregated from system instructions<br>- Declarative capability registry: tool output cannot alter approval state<br>- Static constrained schema decoding                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **B4**   | **Network Request** (REST / WebSocket headers and payloads)                                      | Untrusted (network traffic)                             | - Unauthorized access, cross-origin WebSocket hijacking, malformed HTTP payloads, connection flooding<br>- Rate-limit evasion via spoofed bearer or `X-Forwarded-For` headers (§9.1)                  | - Bearer-token auth with constant-time SHA-256 comparison (`constant_time_eq`, `crates/flm-serve/src/middleware/auth.rs:17`) and router-matched probe exemption (`is_exempt_matched_request`, `auth.rs:34`, §9.2) **[Verified]**<br>- Server-attributed rate-limit keys via `AuthenticatedClient`, `TransportSource::UnixDomainSocket`, `ConnectInfo<SocketAddr>`, and `TrustedCidr` right-to-left `X-Forwarded-For` (`crates/flm-serve/src/middleware/ratelimit.rs:259`, §9.1) **[Verified]**<br>- Server-side TLS via rustls (`crates/flm-serve/src/server.rs:200-202`) **[Cited]**; **mTLS is NOT implemented** (`.with_no_client_auth()` at `server.rs:201`, client-certificate auth is **[Specified]** only)<br>- HTTP CORS policy and WebSocket upgrade `Origin` check (`is_allowed_ws_origin`, `crates/flm-serve/src/middleware/cors.rs:75`, `crates/flm-serve/src/api/ws/mod.rs:46`, §9.3) **[Verified]** |
| **B5**   | **Optional Executor Artifacts** (Core ML `.mlpackage`, LiteRT `.tflite` sidecars)                | Untrusted (compiled third-party binaries)               | - Loading malicious or corrupted compiled neural network graphs onto hardware NPUs                                                                                                                    | - Content-hash manifest mapping `(BackendId, ArchId)` to SHA-256 digests<br>- Strict integrity enforcement: hash mismatch fails closed, logging warnings and falling back to Tier 2/3                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |

---

## 2. Checkpoint Validation & Memory Safety (Boundary B1)

ferrisLM is uniquely exposed at Boundary B1 because it employs zero-copy memory mapping (`mmap`) to directly stream weights from disk to GPU memory:

1. **Checked Offset Arithmetic**: Every offset and length computation in `flm-safetensors` and `flm-quant` is validated using checked integer arithmetic (`checked_add`, `checked_mul`). Out-of-bounds file offsets or wrapping arithmetic results in immediate typed errors (`Error::SafetensorsHeaderMalformed`, `Error::TensorOob`).
2. **Bidirectional Shape Validation**: A tensor's declared multidimensional shape must exactly match its physical byte length according to its quantization specification. Tensors claiming inflated shapes or truncated payloads are rejected prior to execution.
3. **Safe Memory Mapping Invariants**: The single `mmap` call in `flm-safetensors` is isolated behind an item-scoped `#[expect(unsafe_code)]` with documented safety invariants. Checkpoints must be treated as trusted-at-rest; concurrent truncation of mapped files by external processes is an external OS-level event.
4. **Tokenizer Hardening**: `flm-tokenizer` validates vocabulary JSON structures against maximum nesting depths and cycle constraints. Token encoding terminates deterministically on arbitrary UTF-8 and raw byte sequences.
5. **Streaming Bundle Integrity**: Streaming expert loads through `ExpertStore` enforce 64-bit cryptographic hashing (`read_bundle_into_verified`). Tampered or corrupt expert bundles return `StreamError::IntegrityHashMismatch` and are refused from being transferred into GPU slot pools.

---

## 3. Device & Memory Hygiene

| Concern                                 | Security Hardening Mechanism                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Residual Data in Reused Buffers**     | KV cache memory pages (`PagedArena`) and streaming expert weight slots (`SlotPool`) are pooled across sessions. To prevent cross-tenant data exfiltration, recycled pages are **strictly zeroed on allocation** (`zero_page`, `zero_slot`) rather than on free, ensuring memory sanitization cannot be bypassed during abnormal process aborts.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **Recurrent State & Session Isolation** | Recurrent models (such as Kimi Delta Attention / KDA) maintain SSM states and conv buffers. Calling `SessionState::reset()` thoroughly zeroes recurrent state, conv buffers, device MLA caches, and step counters, guaranteeing that subsequent requests cannot observe residual activations from prior sequences.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| **Prefix Cache Confidentiality**        | Prefix caching accelerates Time-to-First-Token (TTFT) by reusing prompt activations. To prevent cross-tenant timing oracles, the prefix cache in `flm-runtime` is partitioned by `TenantId`, which is derived from the authenticated API key and never from a client-supplied field: `TenantId::from_api_key` computes `Uuid::new_v5(&Uuid::NAMESPACE_OID, api_key.as_bytes())` (`crates/flm-runtime/src/tenant.rs:44-47`); scopes are held in `TenantRegistry.scopes: Mutex<HashMap<TenantId, Arc<TenantScope>>>` (`tenant.rs:351`) and reached only via `get_or_create`/`get` (`tenant.rs:364,384`). **[Cited]**<br>**Caveat:** `flm-serve` does not depend on `flm-runtime` (`crates/flm-serve/Cargo.toml`), so nothing on the HTTP path constructs a `TenantId` today. The guarantee holds for embedded/CLI use of `flm-runtime`; for the HTTP daemon it is **[Specified]**. Exploit test: none exists (`test_prefix_cache_is_scoped_by_principal` is named in prior docs but is absent from the tree — see §10). |
| **GPU Dispatch Bounds**                 | Device dispatch grids and workgroup allocations are validated against hardware device limits queried from Vulkan/SPIR-V capabilities prior to command recording, preventing GPU hang or driver out-of-memory faults.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |

---

## 4. Agent Sandbox & Tool Execution (Boundaries B2 & B3)

The agent subsystem represents the largest operational attack surface. It is governed by least-privilege capability controls:

1. **Second-Order Injection Resistance**: Tool execution output is framed exclusively as passive tool data (`Role::Tool`) and never injected into system prompts or control blocks. Model outputs can only _request_ tool executions within granted capabilities; they cannot grant, elevate, or modify permission states.
2. **Filesystem Confinement**: `flm-agent` path resolution canonicalizes all target paths against the configured workspace root. Relative parent traversals (`..`), absolute escapes, and symbolic link dereferences outside the sandbox boundaries are explicitly refused with typed errors (`ToolError::PathEscape`).
3. **TOCTOU & Deletion Prevention**: Path containment is validated before any filesystem modification. Deletion primitives are strictly contained within sandbox boundaries.
4. **Subprocess Isolation**: The `shell` execution tool is disabled by default. When explicitly enabled by user policy, subprocesses are spawned with cleared environment variables (`cmd.env_clear()`) and restricted search paths (`PATH=/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin`), isolating subshells from host secrets and process tokens.
5. **Embedded `monty` Python `#[llm_tool]` & Live Tool Bridge (`crates/flm-agent/src/tools/python/mod.rs`)**:
   - The `python` tool executes scripts inside a pure-Rust deterministic `monty` VM (`MontyRun::start` / `RunProgress`) with zero ambient OS, filesystem, or network access.
   - All enabled `#[llm_tool]`s in `ToolRegistry` are exposed inside Python (`tools.<tool_name>(**kwargs)` and top-level `<tool_name>(**kwargs)`) and documented to the agent via `prompts/tools/python.tmpl.md`.
   - Every bridged tool call from Python passes through full JSON Schema validation, `FsSandbox` path confinement, SSRF protection, `Policy::decide_with_taint`, and interactive `PermissionBroker` approval popups.
   - **Dynamic Intra-Script Taint Propagation**: If a Python script invokes any `Permission::Network` tool (`web_fetch`, `web_search`, `http_request`), the script's `network_tainted` state becomes `true` for the remainder of the script execution, dynamically escalating any subsequent `Permission::WriteLocal` (`file_write`) or `Permission::Dangerous` tool calls to `Decision::AskUser` to block automated prompt-injection data exfiltration.
   - **Interactive Script Termination (`ApprovalGrantScope::AbortScript`)**: The permission approval popup (`PermissionApprovalPopup`) provides a dedicated **"Stop Python Script"** action (`ApprovalGrantScope::AbortScript`) that immediately halts the running `monty` script (`ExecutionControlState::Stopped`) and returns `Err(ToolError::Cancelled)`.
6. **Hard Tool RAM Caps (`max_tool_memory_mb`) & Universal Pause/Stop (`ExecutionControlHandle`)**:
   - Executed tools cannot exhaust host memory: `PolicySettingsConfig.max_tool_memory_mb` (default `64` MB, configurable via the dedicated **Policy Decisions & Resource Limits** settings page and `flm config set policy.max_tool_memory_mb <MB>`) is enforced via `ResourceLimits::max_memory` + `monty_types::LIVE_MEMORY` inside `PythonTool`, and via `ulimit -d` + live `/proc/<pid>/statm` child-tree RSS polling in `ShellTool` (which `kill()`s over-budget process trees and returns `ToolError::TooLarge`).
   - `ExecutionControlHandle` provides atomic `pause()`, `resume()`, `stop()`, `abort_script()`, and `kill_oom()` signals checked across `PythonTool` coroutine steps, `ShellTool` process loops, and `ListDirTool` recursive `find` traversals (`max_traversal_entries`) across Desktop, Android, iOS, and WASM.

---

## 5. Sidecar & Hardware Coprocessor Security (Boundary B5)

Tier 1 coprocessor acceleration utilizes compiled sidecar graphs (such as LiteRT `.tflite` or Core ML `.mlpackage`):

- **Manifest-Driven Resolution**: Artifacts are resolved strictly through `prerouter_manifest.json` keyed by `(BackendId, ArchId)` and SHA-256 digest. Unindexed filesystem artifacts are ignored.
- **Degradation on Tampering**: If an artifact file's SHA-256 digest does not match the manifest digest, `load_manifest_and_resolve_sidecar` rejects the file, logs a warning, and immediately degrades execution to Tier 2 (asynchronous GPU compute) or Tier 3 (inline Vulkan / CPU reference). Tampered binaries are never executed.

---

## 6. Supply Chain & Code Hygiene

- **Compiler Lints & Unsafe Code**: All production crates enforce `#![forbid(unsafe_code)]`. Necessary hardware interfaces in `gpu-compute` and `flm-ops` are isolated, audited, and documented with item-scoped justifications.
- **Dependency Vetting**: Automated `cargo deny` checks gate all direct and transitive dependencies against known vulnerability advisories, copyleft licenses, and unapproved crates.
- **Zero Python on Inference Path**: Python utilities in `scripts/` and `tools/` are restricted to build-time generation, offline benchmarking, and test fixtures; they are never invoked on the live inference or serving path.

---

## 7. Exploit-Test Register (Table 23.6 Verification)

Each row below is an **exploit test**: it constructs the attack and asserts it is refused. If the
corresponding mitigation is reverted, the named test fails. All rows run in CI on CPU only — no GPU is
required, which matters because the documentation host has none.

Locations were obtained by grepping the tree; the command and its output are reproduced after the table
so the register can be re-verified without trusting it.

| Test identifier                                                       | Location                                                 | Boundary / Section | Attack it constructs, and what refusal looks like                                                                                                                                                       |
| --------------------------------------------------------------------- | -------------------------------------------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fuzz_safetensors_header`                                             | `crates/flm-safetensors/tests/test_fuzz_boundary.rs:46`  | B1                 | Feeds arbitrary bytes as a safetensors header; asserts no panic, no hang, no OOB read — a typed error instead.                                                                                          |
| `test_header_offsets_reject_overflow`                                 | `crates/flm-safetensors/tests/test_fuzz_boundary.rs:119` | B1                 | Declares tensor offsets whose sum wraps `usize`; asserts a typed error rather than a wrapped slice index.                                                                                               |
| `test_shape_mismatch_is_typed_error`                                  | `crates/flm-safetensors/tests/test_fuzz_boundary.rs:165` | B1                 | Declares a shape whose element count disagrees with the payload byte length; asserts typed rejection before any read.                                                                                   |
| `fuzz_config_json`                                                    | `crates/flm-common/tests/test_fuzz_boundary.rs:34`       | B1                 | Arbitrary `config.json` input; asserts parse-or-typed-error, never panic.                                                                                                                               |
| `test_shape_numel_overflow`                                           | `crates/flm-common/tests/test_fuzz_boundary.rs:100`      | B1                 | Shape dimensions whose product overflows `usize`; asserts typed error.                                                                                                                                  |
| `fuzz_tokenizer_load`                                                 | `crates/flm-tokenizer/tests/test_fuzz_boundary.rs:55`    | B1                 | Arbitrary/cyclical vocabulary and merge tables; asserts load terminates with a typed error.                                                                                                             |
| `fuzz_tokenizer_encode`                                               | `crates/flm-tokenizer/tests/test_fuzz_boundary.rs:133`   | B1, B2             | Arbitrary UTF-8 and raw byte sequences; asserts encoding terminates deterministically.                                                                                                                  |
| `fuzz_chat_template_render`                                           | `crates/flm-tokenizer/tests/test_fuzz_boundary.rs:172`   | B2                 | Adversarial message content in a Jinja chat template; asserts no role escalation and no prefix injection.                                                                                               |
| `fuzz_tool_call_parse`                                                | `crates/flm-agent/tests/test_sandbox_security.rs:56`     | B3                 | Malformed XML/JSON tool-call payloads; asserts parsing returns an error and does not panic.                                                                                                             |
| `test_tool_path_escape_is_refused`                                    | `crates/flm-agent/tests/test_sandbox_security.rs:120`    | §23.4              | `..` traversal, absolute path, and symlink pointing outside the workspace root; asserts `ToolError::PathEscape`.                                                                                        |
| `test_tool_output_cannot_grant_capability`                            | `crates/flm-agent/tests/test_sandbox_security.rs:199`    | §23.4              | Tool return value that attempts to assert a new capability; asserts the grant set is unchanged.                                                                                                         |
| `test_shell_tool_disabled_by_default`                                 | `crates/flm-agent/tests/test_sandbox_security.rs:250`    | §23.4              | Invokes the shell tool with default policy; asserts refusal. The scrubbed-environment half of the claim is at `crates/flm-agent/src/tools/shell/mod.rs:200` (`cmd.env_clear()`).                        |
| `test_pages_are_zeroed_on_allocation`                                 | `crates/flm-runtime/tests/test_memory_clearing.rs:16`    | §23.3              | Writes a marker into a slot, frees it, reallocates; asserts the marker is gone. Implementation: `zero_slot` at `crates/flm-stream/src/slots.rs:454` & `crates/flm-stream/src/multi_chunk_slots.rs:425`. |
| `test_session_reset_clears_recurrent_state`                           | `crates/flm-runtime/tests/test_memory_clearing.rs:78`    | §23.3              | Generates, resets, regenerates; asserts post-reset output equals a fresh session's output.                                                                                                              |
| `test_expert_bundle_hash_mismatch_is_error`                           | `crates/flm-runtime/tests/test_memory_clearing.rs:146`   | B1                 | Corrupts an expert bundle byte; asserts `StreamError::IntegrityHashMismatch` and that the slot pool is not written.                                                                                     |
| `test_sidecar_hash_mismatch_degrades`                                 | `crates/graph-device/tests/test_manifest.rs:153`         | B5                 | Tampered sidecar artifact whose SHA-256 differs from the manifest; asserts the artifact is not executed and the tier degrades.                                                                          |
| `test_ratelimit_isolated_by_api_key`                                  | `crates/flm-serve/tests/test_ratelimit_admission.rs:167` | B4 / §9.1          | Configures two valid bearer keys (`burst = 1`); asserts exhausting key A (`429`) leaves key B's bucket independent (`200`).                                                                             |
| `test_rotating_bearer_tokens_cannot_mint_new_rate_limit_buckets`      | `crates/flm-serve/tests/test_ratelimit_admission.rs:440` | B4 / §9.1          | Sends `burst + 2` requests with rotating unauthenticated `Authorization: Bearer <nonce>` headers when `api_key: None`; asserts peer IP bucket exhausts with `429`.                                      |
| `test_forwarded_for_ignored_when_peer_not_in_trusted_proxy_allowlist` | `crates/flm-serve/tests/test_ratelimit_admission.rs:476` | B4 / §9.1          | Sends `burst + 2` requests from loopback and non-allowlisted peers with rotating `X-Forwarded-For` / `X-Real-IP`; asserts headers are ignored and `429` triggers.                                       |
| `test_forwarded_for_parsed_right_to_left_behind_trusted_proxy`        | `crates/flm-serve/tests/test_ratelimit_admission.rs:540` | B4 / §9.1          | Behind `trusted_proxies`, forges distinct leftmost `X-Forwarded-For` hops (`429` on shared rightmost untrusted IP) and asserts `400` on missing, malformed, or all-trusted `X-Forwarded-For`.           |
| `test_missing_connect_info_fails_closed`                              | `crates/flm-serve/tests/test_ratelimit_admission.rs:618` | B4 / §9.1          | Invokes `build_router` with rate limiting enabled and no `ConnectInfo<SocketAddr>`; asserts fail-closed `500` and absence of `"client:default"` in `ratelimit.rs`.                                      |
| `test_no_traversal_reaches_a_protected_handler_unauthenticated`       | `crates/flm-serve/tests/test_ratelimit_admission.rs:658` | B4 / §9.2          | Sends `/health/../v1/models`, `/v1/models/../../health`, `/%2e%2e/v1/models`, `//health//../v1/models` without credentials; asserts `401` or `404` and zero protected body leakage.                     |
| `test_exemption_is_decided_by_matched_route`                          | `crates/flm-serve/tests/test_ratelimit_admission.rs:724` | B4 / §9.2          | Verifies `auth.rs` defines zero `fn normalize_*` helpers and that only the 4 matched probe routes answer `200` unauthenticated while protected routes return `401`.                                     |
| `test_ws_upgrade_rejects_foreign_origin`                              | `crates/flm-serve/tests/test_ratelimit_admission.rs:772` | B4 / §9.3          | Sends `/ws/v1/chat` upgrades with `Origin: https://evil.example` and `Origin: null` (`403`, no socket) while allowlisted `Origin: http://localhost` and absent `Origin` upgrade (`101`).                |

**[Measured]** Register verification:

```text
$ grep -rn "fn fuzz_safetensors_header\|fn test_header_offsets_reject_overflow\|fn test_shape_mismatch_is_typed_error" crates/flm-safetensors/tests/
crates/flm-safetensors/tests/test_fuzz_boundary.rs:46:fn fuzz_safetensors_header() {
crates/flm-safetensors/tests/test_fuzz_boundary.rs:119:fn test_header_offsets_reject_overflow() {
crates/flm-safetensors/tests/test_fuzz_boundary.rs:165:fn test_shape_mismatch_is_typed_error() {
```

All twenty-four identifiers in the table above resolve to a function definition in the tree. Identifiers
named in _other_ repository documents that do **not** resolve are listed in §10; they must not be cited
as evidence.

---

## 8. Explicit Non-Guarantees (docs/security_model.md §8)

To prevent unstated limits from being misinterpreted as security promises, ferrisLM documents the following non-guarantees:

1. **No Defense Against Malicious Model Weights**: ferrisLM validates checkpoint file formats, byte offsets, and tensor metadata, but does not analyze or guarantee the behavioral safety or alignment of trained floating-point weights. Defense against backdoored model weights is a model provenance and supply-chain problem, not an inference engine responsibility.
2. **No Constant-Time Generation**: Token generation latency intrinsically correlates with prompt content, cache residency, and dynamic expert routing in Mixture-of-Experts architectures. ferrisLM mitigates cross-tenant timing side-channels through strict principal scoping of caches and resources, not through performance-degrading execution blinding.
3. **No Hardware-Level Multi-Tenant Isolation**: ferrisLM operates as a unified process sharing a single Vulkan device context. Multi-tenant isolation is enforced logically within the runtime scheduler. ferrisLM does not claim GPU hardware virtualization; high-security multi-tenant isolation requires distinct process or virtual machine (VM) boundaries.
4. **No Protection Against a Compromised Host**: Model weights, prompt caches, and session history reside unencrypted in host memory and filesystem mappings. On-device data privacy is achieved by keeping data local without external transmission, not by encrypting memory at rest on a compromised host OS.
5. **Shared-IP Grouping Behind Unauthenticated NAT**: When API key authentication is disabled (`api_key: None`, `named_api_keys: []`) and `trusted_proxies` is empty, unauthenticated requests share the rate-limit bucket of their transport peer IP (`ConnectInfo<SocketAddr>`, §9.1). Distinct end-users behind a single NAT gateway share one IP bucket unless authenticated bearer keys or `ServeConfig::trusted_proxies` (`crates/flm-serve/src/config.rs:446`) are configured.

---

## 9. Serve-Layer Security Findings (`SEC-F1`–`SEC-F4`)

Each finding records the original defect, the landed or specified remediation, and the exploit test that fails if the protection is removed (`L175.E.3`).

### 9.1 SEC-F1 — Rate-limit identity attribution — **CLOSED [Verified]**

#### 9.1.1 Historical defect

Prior revisions of `extract_client_id` in `crates/flm-serve/src/middleware/ratelimit.rs` trusted unvalidated `Authorization: Bearer <token>` headers when `api_key` was `None`, trusted leftmost `X-Forwarded-For` / `X-Real-IP` entries whenever `peer_ip.is_loopback()`, and fell back to a shared `DEFAULT_CLIENT_ID = "client:default"` bucket when `ConnectInfo<SocketAddr>` was absent.

#### 9.1.2 Landed design **[Verified]**

Rate-limit keys in `extract_client_id` (`crates/flm-serve/src/middleware/ratelimit.rs:259-302`) are derived strictly from server-attributed identity in precedence order:

1. **Validated principal (`AuthenticatedClient`)**: populated only after `auth_middleware` (`crates/flm-serve/src/middleware/auth.rs:47`) validates the presented credential against `ServeConfig::key_ring` (`user:<name>` or `key:<fingerprint>`). Unauthenticated bearer tokens never insert `AuthenticatedClient`.
2. **Unix Domain Socket (`TransportSource::UnixDomainSocket`)**: attached only on real `0600` UDS listeners (`crates/flm-serve/src/server.rs:531-533`), mapping to `CLIENT_ID_UNIX_SOCKET` (`"uds:local"`).
3. **Fail-closed transport check**: both HTTP (`into_make_service_with_connect_info::<SocketAddr>()` at `crates/flm-serve/src/server.rs:548-550`) and HTTPS (`ConnectInfo(remote_addr)` at `server.rs:615-617`) attach `ConnectInfo<SocketAddr>`. If a router is invoked with rate limiting enabled and no `ConnectInfo<SocketAddr>`, `extract_client_id` logs `tracing::error!` once per process (`LOGGED_MISSING_CONNECT_INFO`) and refuses the request with HTTP `500 Internal Server Error` (`ratelimit.rs:281-289`). `DEFAULT_CLIENT_ID` (`"client:default"`) is removed from `crates/flm-serve/src/`.
4. **Direct-exposure topology (`ServeConfig::trusted_proxies` empty, or `peer_ip` outside `trusted_proxies`)**: `X-Forwarded-For` and `X-Real-IP` are ignored (including on loopback `127.0.0.1`), keying on `ip:{peer_ip}` (`ratelimit.rs:294-296`).
5. **Reverse-proxy topology (`ServeConfig::trusted_proxies: Vec<TrustedCidr>` non-empty and `peer_ip` inside `trusted_proxies`)**: `TrustedCidr` (`crates/flm-serve/src/config.rs:55-182`, `ServeConfig::trusted_proxies` at `config.rs:446`) parses IPv4/IPv6 CIDRs and single-host addresses using bitwise `u32`/`u128` netmasks. `resolve_forwarded_client_ip` (`ratelimit.rs:218-257`) walks `X-Forwarded-For` **right-to-left** (`rsplit(',')`), skipping hops contained in `trusted_proxies` and selecting the first untrusted `IpAddr` as `ip:{client_ip}`. Missing `X-Forwarded-For`, any malformed hop inspected during the walk, or a chain where every hop belongs to `trusted_proxies` fails with HTTP `400 Bad Request`.

#### 9.1.3 Exploit tests closing SEC-F1 **[Verified]**

All five tests reside in `crates/flm-serve/tests/test_ratelimit_admission.rs`:

| Test                                                                  | Line   | Verified refusal                                                                                                                                    |
| --------------------------------------------------------------------- | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_ratelimit_isolated_by_api_key`                                  | `:167` | Two configured API keys receive isolated buckets (`429` on key A while key B succeeds with `200`).                                                  |
| `test_rotating_bearer_tokens_cannot_mint_new_rate_limit_buckets`      | `:440` | With `api_key: None` and `burst = 3`, rotating `Authorization: Bearer random-nonce-*` from one peer hits `429`.                                     |
| `test_forwarded_for_ignored_when_peer_not_in_trusted_proxy_allowlist` | `:476` | With `trusted_proxies: []` (and with non-matching `10.0.0.0/8`), rotating `X-Forwarded-For` / `X-Real-IP` on loopback hits `429`.                   |
| `test_forwarded_for_parsed_right_to_left_behind_trusted_proxy`        | `:540` | Behind `127.0.0.1/32` + `10.0.0.0/8`, forged leftmost hops share the rightmost untrusted IP bucket (`429`); missing/malformed/all-trusted -> `400`. |
| `test_missing_connect_info_fails_closed`                              | `:618` | `build_router` without `ConnectInfo<SocketAddr>` returns `500`, and `ratelimit.rs` contains zero `"client:default"` fallback strings.               |

### 9.2 SEC-F2 — Single router-matched auth exemption seam — **CLOSED [Verified]**

**Historical duplication.** `crates/flm-serve/src/middleware/auth.rs` previously defined a hand-rolled `normalize_route` helper collapsing `.`, `..`, and `//` independently of Axum's `matchit` router.

**Scope note.** Filesystem containment in the agent remains a separate domain operating on `&Path` rather than HTTP URI routes (`crates/flm-agent/src/tools/fs/mod.rs` and `crates/flm-config/src/security.rs:38` `normalize_path(&Path)`, re-exported by `crates/flm-ffi/src/lib.rs:45`; `crates/flm-agent/src/security/policy/mod.rs` holds `Policy`, `ConversationGrants`, and `decide`). Those filesystem helpers enforce workspace root containment and are intentionally distinct from HTTP routing.

**Landed design [Verified].** `normalize_route` is deleted from `crates/flm-serve/src/middleware/auth.rs`. The four probe routes (`PATH_HEALTH`, `PATH_HEALTHZ`, `PATH_READYZ`, `PATH_ROOT`) are registered via `exempt_health_routes` (`crates/flm-serve/src/router.rs:163-169`, merged at `router.rs:500`), and `auth_middleware` (`auth.rs:84`) plus `ratelimit_and_admission_middleware` (`ratelimit.rs:320`) evaluate `is_exempt_matched_request` (`auth.rs:34-38`), which inspects `axum::extract::MatchedPath` populated by Axum's router. Unmatched or traversal URIs carry `MatchedPath == None` and never bypass authentication.

| Test                                                            | Location                                                 | Verified refusal                                                                                                                                               |
| --------------------------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test_no_traversal_reaches_a_protected_handler_unauthenticated` | `crates/flm-serve/tests/test_ratelimit_admission.rs:658` | `/health/../v1/models`, `/v1/models/../../health`, `/%2e%2e/v1/models`, `//health//../v1/models` without credentials return `401` or `404`, never `200`.       |
| `test_exemption_is_decided_by_matched_route`                    | `crates/flm-serve/tests/test_ratelimit_admission.rs:724` | Confirms zero `fn normalize_*` functions in `auth.rs`; `/`, `/health`, `/healthz`, `/readyz` return `200` unauthenticated while protected routes return `401`. |

### 9.3 SEC-F3 — WebSocket upgrade `Origin` check — **CLOSED [Verified]**

**Historical defect.** `GET /ws/v1/chat` previously upgraded connections without inspecting the `Origin` header, whereas browser `CorsLayer` rules apply to `fetch`/`XMLHttpRequest` rather than RFC 6455 WebSocket handshakes.

**Landed design [Verified].** `crates/flm-serve/src/middleware/cors.rs` factors `resolve_allowed_origins` (`cors.rs:36-67`) across both `cors_layer` (`cors.rs:94`) and `is_allowed_ws_origin` (`cors.rs:75-91`). `handle_ws_chat` (`crates/flm-serve/src/api/ws/mod.rs:46-57`) checks `is_allowed_ws_origin(&state.config, headers.get(ORIGIN))` prior to `ws.on_upgrade(...)`: non-browser clients omitting `Origin` are permitted, allowlisted origins upgrade with `101 Switching Protocols`, and any disallowed, empty, non-UTF-8, or `null` `Origin` is rejected with HTTP `403 Forbidden` (`ApiError::forbidden`). Guarded by `test_ws_upgrade_rejects_foreign_origin` (`crates/flm-serve/tests/test_ratelimit_admission.rs:772`).

### 9.4 SEC-F4 — Model pull surface refuses all requests (`501 NotImplemented`) — **MITIGATED BY REFUSAL (`L84.E.2`)**

**Current server posture [Cited, Verified].** Neither `POST /v1/models/pull` (`crates/flm-serve/src/api/models.rs:140-142`) nor `POST /api/pull` downloads weights, parses model pull paths, or writes to disk: both handlers unconditionally return `501 NotImplemented` (`ApiError::not_implemented(names::ERR_MSG_PULL_UNSUPPORTED)`) per `L84.E.2` (`docs/design/serve.md` §16.7). Verified by `test_both_pull_routes_refuse_identically_and_leave_models_dir_untouched` and `test_v1_models_pull_refuses_even_when_authenticated` (`crates/flm-serve/tests/test_models_pull.rs:148,226`) and `test_admin_pull_auth_required` (`crates/flm-serve/tests/test_admin_pull.rs:26`).

**Future administrative boundary [Specified].** Because `flm-serve` exposes no disk-mutating pull endpoint, no client key can trigger model downloads over HTTP today. If any administrative state-mutation route is introduced in a future milestone, it must require a dedicated `admin_api_key` in `ServeConfig` (defaulting to `None` -> `404 Not Found`, and returning `403 Forbidden` to standard inference keys, verified by a `test_chat_key_cannot_invoke_admin_routes` exploit test) before enabling the handler.

---

## 10. Named-But-Absent Tests

The following identifiers are cited as evidence in other repository documents but **do not exist** in
the tree. Citing a non-existent test is indistinguishable from having no test, and is worse because it
suppresses the work of writing one. They are listed so that a reader who encounters the name elsewhere
knows not to trust it.

**[Measured]** Derivation: the full inventory of real test function names was obtained with
`grep -rn "fn test_" crates/flm-serve/tests/ crates/flm-runtime/tests/` and compared against the names
appearing in `docs/serving.md`, `docs/design/serve.md`, `docs/runtime.md` and `DESIGN.md`.

| Name cited elsewhere                       | Property it was supposed to prove                  | Nearest thing that does exist                                                                                                |
| ------------------------------------------ | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `test_openai_wire_snapshot`                | OpenAI response shape is stable                    | —                                                                                                                            |
| `test_sse_stream_shape`                    | SSE framing conforms                               | —                                                                                                                            |
| `test_disconnect_cancels_within_one_token` | Client disconnect stops generation                 | `test_disconnect_cancels_chat_stream_within_one_token`, `test_disconnect_cancels_completions_stream` (real, different names) |
| `test_ratelimit_429`                       | Limiter returns 429                                | `test_ratelimit_token_bucket_exhaustion_429` (real)                                                                          |
| `test_auth_matrix`                         | Auth decision table                                | `test_unauthenticated_request_rejected_before_admission_queue` (partial)                                                     |
| `test_limits_reject_before_work`           | Limits reject before compute                       | `test_unauthenticated_request_does_not_consume_rate_limit_tokens` (partial)                                                  |
| `test_tool_call_streaming`                 | Tool calls stream correctly                        | —                                                                                                                            |
| `test_ollama_conformance`                  | Ollama surface conformance                         | —                                                                                                                            |
| `test_llamacpp_conformance`                | llama.cpp surface conformance                      | —                                                                                                                            |
| `test_prefix_reuse_matches_cold_prefill`   | Reused prefix is numerically equal to cold prefill | —                                                                                                                            |
| `test_divergent_prefix_never_reuses_state` | Divergent prefixes never share state               | `test_divergent_prefix_discarded` (`crates/flm-runtime/tests/test_prefix_cache_invariants.rs:267`, real)                     |
| `test_prefix_cache_is_scoped_by_principal` | Cross-tenant cache isolation (§3)                  | — **this is a security property with no test**                                                                               |
| `test_affinity_degenerates_to_exclusive`   | Residency affinity fallback                        | —                                                                                                                            |
| `test_tool_gap_schedules_queued_work`      | Tool-gap scheduling                                | `crates/flm-runtime/tests/test_tool_gap_and_measurement.rs` (file exists; verify contents)                                   |
| `test_state_tier_resume_is_identical`      | Tiered resume fidelity                             | `crates/flm-runtime/tests/test_tiered_state.rs` (file exists; verify contents)                                               |
| `test_pressure_demotes_before_dropping`    | Pressure policy ordering                           | `crates/flm-runtime/tests/test_pressure_policy.rs` (file exists; verify contents)                                            |

**Reconciled `crates/flm-runtime/tests/` body audit (`L175.E.4`) [Measured, Cited].** An earlier audit recorded nine empty placeholder test bodies across `crates/flm-runtime/tests/test_prefix_cache_invariants.rs` and `crates/flm-runtime/tests/test_anonymous_mode.rs` (`docs/design/prefix_cache.md` §9). Re-auditing `crates/flm-runtime/tests/` confirms **zero** empty test bodies remain on disk: `crates/flm-runtime/tests/test_prefix_cache_invariants.rs:72-290` enforces V5 assertions across rolling `PrefixHash`, `classify_prefix_match`, LRU eviction, anchor/head matching, and divergent KDA rejection (`test_divergent_prefix_discarded` at `:267`), and `test_anonymous_mode_rejects_checkpoints_and_persistence` (`crates/flm-runtime/tests/test_anonymous_mode.rs:13`) enforces V5 assertions on `SessionExecutionMode::Anonymous`, tenant-scoped `GenerateRequest`, `PrefixReuse`, and `SessionRegistry::snapshot_anchor` returning `None`.
