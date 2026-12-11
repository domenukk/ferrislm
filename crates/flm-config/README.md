# `flm-config`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Unified `agent.toml` configuration schema, precedence resolution, `SecretVault`, and setting provenance for `ferrisLM`.

## Overview

`flm-config` is GPU-free and provides schema validation, multi-layer TOML merging, and credential protection across the CLI, server, agent runtime, and desktop/mobile/web app:

- **Typed schema & canonical fit settings (`FlmConfig`, `CanonicalFitSettings`)**: Models `[cpu]`, `[engine]`, `[speculative]`, `[sampling]`, `[memory]`, `[scheduling]`, `[adapters]`, `[placement]`, `[server]`, `model_tiers` (`ModelTierSlot`), `SandboxConfig`, and subagent role options (`subagent_roles.tmpl.md`).
- **Deterministic precedence & structured patching (`ConfigLoader`, `ProvenanceTracker`, `patch`)**: Merges built-in defaults, `/etc/ferrislm/agent.toml`, `~/.config/ferrislm/agent.toml`, `.ferrislm/agent.toml`, `agent.local.toml`, `FLM_*` environment variables, and `CliOverrides` while recording per-field `ConfigLayer` provenance and sharing typed TOML/JSON patch round-tripping across native FFI and browser `OpfsConfigStore`.
- **Encrypted credential vault (`secrets.rs`)**: Stores per-provider and per-model API keys inside `0600` `E0ENC` `AES-256-GCM` envelopes (`SecretVault`, zero plaintext keys in `agent.toml`) with canonical HTTPS host matching.
- **Security & SSRF helpers (`security.rs`, `ssrf.rs`)**: Workspace path containment (`sanitize_path`, `normalize_path`), non-global IPv4/IPv6 SSRF guards (`is_non_global_ip`, `is_non_global_ipv6`), and command glob matching.

## Getting Started

```rust
use flm_config::security::sanitize_path;

let tmp = std::env::temp_dir();
let clean = sanitize_path(&tmp, "models/edge0-8b").unwrap();
assert!(clean.ends_with("edge0-8b"));
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
