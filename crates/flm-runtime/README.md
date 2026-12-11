# `flm-runtime`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Multi-session inference scheduler, dedicated GPU worker thread, adapter-scoped `ShardedRadixKvCache`, and `LocalBackend` implementation for `ferrisLM`.

All native GPU/CPU engine steps execute on a dedicated synchronous worker thread communicating with `tokio` callers (`flm-chat`, `flm-serve`, `flm-ffi`, `flm-cli`) over bounded channels, keeping zero `.await` points inside the decode loop.

## Components

- **Worker & Time-Sliced Scheduler (`worker/`, `scheduler/`, `session/`)**: Drives `flm_engine::Engine` on a dedicated OS thread with configurable `RoundRobin` token quanta (`with_local_interactive_interleave`), coalesced multi-session decode batching (`try_execute_coalesced_decode_batch_quantum`), tool-gap session parking, `max_hot_sessions` enforcement, and `GenerationHandle` cancellation.
- **Adapter-Scoped `RadixKvCache`, `ShardedRadixKvCache` & `CoW` Forks (`prefix_cache/`)**: 16-shard lock-free radix prefix cache keying directed edges by `RadixEdgeKey` `(PrefixHash, TokenId, AdapterSetDigest)`, `PageDigest::from_chained_block`, and `ConfigFingerprint::from_config_with_adapter`, sharing Copy-on-Write paged `MLA` and `GQA` (`GqaKvCache::fork_cow`) KV blocks and isolated `KDA` state clones across matching prefixes while isolating distinct `LoRA` stacks.
- **Hot-Swap Multi-`LoRA` & `aLoRA` (`lora/`)**: Caches and binds per-request and stacked adapter subsets through weak-referenced `ModelLoraCache` (`AdapterSubsetScope`) without duplicating base model weights and with zero steady-state heap allocations per decode step.
- **Tiered Session State, `.flmprefix` Anchors & Recovery (`tiered_state/`, `checkpoint/`, `handle.rs`, `recovery.rs`)**: Transitions inactive sessions across **Hot** (GPU VRAM), **Warm** (SIMD `bf16` host RAM), **Cold** (16 KiB-aligned zero-copy memory-mapped `.flmprefix` `ColdSpillStore` disk containers surviving restarts), and **Evicted** tiers, rolling back partial `KDA` state via `DeviceAnchorRing` on cancellation, polling post-unload VRAM recovery, and recovering cleanly from `VK_ERROR_DEVICE_LOST`.

## Getting Started

```rust
use flm_runtime::config::{DEFAULT_MAX_SESSIONS, DEFAULT_QUANTUM_TOKENS};

assert_eq!(DEFAULT_MAX_SESSIONS, 4);
assert_eq!(DEFAULT_QUANTUM_TOKENS, 16);
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
