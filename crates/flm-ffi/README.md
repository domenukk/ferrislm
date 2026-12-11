# `flm-ffi`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Thin `flutter_rust_bridge` and C-ABI Foreign Function Interface boundary crate for the `ferrisLM` desktop and mobile Flutter application (`Android`, `iOS`, `Linux`, `macOS`, and `Windows`).

## Overview

`flm-ffi` connects the shared Rust core (`flm-chat`, `flm-agent`, `flm-runtime`, `flm-markdown`, `flm-get`, `flm-config`, `flm-train`, `flm-serve`) to the native Flutter application (`app/`). Domain logic for training inspection/execution (`flm-train::studio`), embedded server routing (`flm-serve::embedded`), and structured config patching (`flm-config::patch`) lives in shared crates rather than FFI glue; Flutter Web talks directly to [`flm-web`](../flm-web) inside a Dedicated Web Worker over typed JSON RPC instead of linking `flm-ffi`.

- **Typed FRB & domain entrypoints (`api/`, `domain_ffi.rs`)**: Exposes async and sync bindings for conversations, streaming generation, slash commands, model downloads, `ExecutionPlan`/`FitPlan` mounting, structured `FlmConfig` patches, training studio jobs, terminal sessions, benchmarks, `SecretVault`, storage analysis, and embedded loopback serving.
- **Frame-aligned stream coalescing (`StreamCoalescer` & `Utf8Detokenizer`)**: Batches high-frequency token deltas and `<think>` reasoning updates at multi-byte UTF-8 code-point boundaries without dropping characters.
- **Android 16 KiB ELF & Bionic safety (`state.rs`)**: Uses `ThreadId`-keyed `PerThreadBufferStore` (`0` `thread_local!` TLS destructors) and links uncompressed 16 KiB-aligned `PT_LOAD` segments (`arm64-v8a` and `x86_64`).
- **Panic & store containment**: Wraps boundary calls (`run_boundary_async`, `run_boundary_sync`) with `catch_unwind` error translation and validates application storage roots (`validate_store_dir`).

## Getting Started

```rust
use flm_ffi::Utf8Detokenizer;

let detok = Utf8Detokenizer::default();
assert!(format!("{detok:?}").contains("Utf8Detokenizer"));
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
