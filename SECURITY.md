# Security Policy

This document describes how to report security vulnerabilities in `ferrisLM` (`flm`), which versions receive security fixes, and what the project's threat model covers. For the full normative architecture, trust-boundary specification, and exploit-test register, see [`docs/security_model.md`](./docs/security_model.md).

## Supported Versions

| Version   | Supported |
| :-------- | :-------- |
| `0.2.x`   | Yes       |
| `< 0.2.0` | No        |

## Reporting a Vulnerability

**Do not open a public GitHub issue or pull request for suspected security vulnerabilities.**

Report vulnerabilities privately through [GitHub Security Advisories](https://github.com/ferrisLM-AI/ferrisLM/security/advisories/new). Include:

1. **Affected component and surface** (for example `crates/flm-serve`, `crates/flm-agent`, `crates/flm-safetensors`, `crates/flm-web`, or `app/`).
2. **Exact version or commit SHA** tested and target OS/architecture.
3. **Trust boundary crossed** (`B1`–`B5` below) and concrete security impact (such as sandbox path escape, authentication or rate-limit bypass, out-of-bounds memory read, or cross-session state leakage).
4. **Minimal reproduction steps** or a self-contained proof-of-concept input.

Maintainers acknowledge reports via the advisory thread, coordinate remediation in private, and land a regression exploit test alongside the fix before public disclosure ([`docs/security_model.md`](./docs/security_model.md)).

## Threat Model Summary

`ferrisLM` validates inputs across five explicit trust boundaries defined in [`docs/security_model.md`](./docs/security_model.md):

| Boundary | Untrusted Input                                                    | Core Mitigations                                                                                                                                                                   |
| :------- | :----------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **B1**   | Model checkpoints (`safetensors`, `config.json`, `tokenizer.json`) | Checked offset/shape arithmetic (`checked_add`, `checked_mul`), bidirectional byte-length validation, tokenizer depth/cycle limits, and 64-bit expert bundle integrity hashes.     |
| **B2**   | Prompts and conversation history                                   | Role-delimited chat templates, finite prefill chunking, and per-principal token/admission budgets.                                                                                 |
| **B3**   | Tool outputs (files, HTTP responses, subprocess output)            | Segregated `Role::Tool` framing, workspace-confined path canonicalization (`ToolError::PathEscape`), disabled-by-default `shell` with scrubbed environment, and `monty` VM limits. |
| **B4**   | HTTP, SSE, WebSocket, and MCP network traffic (`flm serve`)        | Constant-time SHA-256 bearer authentication, router-matched probe exemptions, CIDR-validated `X-Forwarded-For` parsing, WebSocket `Origin` checks, and `rustls` server TLS.        |
| **B5**   | Optional NPU coprocessor sidecars (`.mlpackage`, `.tflite`)        | SHA-256 manifest verification (`prerouter_manifest.json`) that refuses mismatched artifacts and degrades cleanly to GPU/CPU execution.                                             |

Additional defense-in-depth invariants:

- **Embedded Python Taint Escalation**: Scripts executed by the `python` tool run inside the pure-Rust `monty` VM with no ambient OS, filesystem, or network access. Any network tool invocation marks the script `network_tainted` for the remainder of execution, escalating subsequent write or dangerous tool calls to interactive user approval.
- **Memory Sanitization**: Pooled KV-cache pages (`PagedArena`) and streamed expert weight slots (`SlotPool`) are zeroed on allocation, and `SessionState::reset()` zeroes recurrent SSM/conv/MLA buffers between sessions.
- **Unsafe Code Confinement**: Application and protocol crates forbid `unsafe_code`; low-level Vulkan, `mmap`, and SIMD boundaries isolate `unsafe` blocks behind audited safety invariants.

## Explicit Out-of-Scope & Non-Guarantees

As detailed in [`docs/security_model.md`](./docs/security_model.md), the following properties are outside the engine's security boundary:

- **Backdoored or misaligned model weights**: Format and bounds checks prevent memory corruption from malformed checkpoints, not undesirable text or tool requests emitted by untrusted model weights.
- **Constant-time token generation**: Decode latency depends on prompt content, cache hits, and dynamic MoE routing.
- **Hardware GPU virtualization**: A single `flm serve` process shares one GPU context across logical sessions; untrusted multi-tenant isolation requires separate OS/VM sandboxes.
- **Compromised host OS or root user**: Local weights, caches, and process memory are not defended against a privileged attacker who already controls the host machine.
- **Client-certificate mTLS**: `flm serve` implements server-side `rustls` TLS and bearer-token authentication; mutual TLS client-certificate verification is not currently implemented.
