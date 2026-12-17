# ferrisLM Approved Dependencies

All third-party crates declared in `[workspace.dependencies]` in [`Cargo.toml`](./Cargo.toml), along with their version, role, and layering boundaries.

## Core Runtime, Numerics & Serialization

| Crate        | Version              | Purpose                                                  | Primary Consumers                                                   | Notes                                            |
| :----------- | :------------------- | :------------------------------------------------------- | :------------------------------------------------------------------ | :----------------------------------------------- |
| `thiserror`  | `2.0.21`             | Strongly-typed error derivation                          | Workspace                                                           | `#![no_std]` and `wasm32` compatible             |
| `serde`      | `1.0.229` (`derive`) | Configuration, wire DTO, and metadata serialization      | Workspace                                                           | Shared schema serialization                      |
| `serde_json` | `1.0.154`            | JSON parsing (`config.json`, `tokenizer.json`, RPC wire) | Workspace                                                           | Strict typed struct deserialization              |
| `toml`       | `1.2.2`              | `agent.toml` configuration parsing                       | `flm-config`, `flm-agent`, `flm-cli`                                | Paired with `toml_edit` (`0.25.17`) for patching |
| `memmap2`    | `0.9.12`             | Zero-copy memory mapping for SafeTensors and GGUF        | `flm-safetensors`, `flm-stream` (native only)                       | Excluded from `wasm32` builds                    |
| `half`       | `2.7.1`              | IEEE 754 `f16` and `bf16` conversions                    | `flm-common`, `flm-quant`, `flm-ops`, `gpu-compute`, `graph-device` | Bit-exact POD casts                              |
| `bytemuck`   | `1.25.2` (`derive`)  | Safe plain-old-data (`Pod`/`Zeroable`) byte casting      | `flm-quant`, `flm-ops`, `gpu-compute`, `flm-simd`                   | Zero-copy GPU buffer views                       |
| `wide`       | `1.7.1`              | Portable SIMD vector lanes                               | `flm-simd`, `flm-cpu-kernels`, `flm-model`                          | Portable vector math                             |
| `fast_rands` | `0.16.1`             | Non-cryptographic RNG for token sampling and IDs         | `flm-engine`, `flm-agent`, `flm-testkit`                            | Deterministic seeded sampling                    |
| `redb`       | `5.0.0`              | Embedded ACID key-value store for conversations/sessions | `flm-chat`, `flm-runtime`                                           | Pure Rust, zero C dependencies                   |

## GPU Compute Stack (`crates/gpu-compute`)

| Crate  | Version  | Purpose                                                   | Permitted In  | Notes                                                        |
| :----- | :------- | :-------------------------------------------------------- | :------------ | :----------------------------------------------------------- |
| `ash`  | `0.38.0` | Vulkan 1.1–1.3 bindings (`MoltenVK` on macOS/iOS)         | `gpu-compute` | Confined behind `feature = "vulkan"` on non-`wasm32` targets |
| `wgpu` | `30.0.2` | Portable WebGPU / Metal / DX12 / Vulkan / Browser backend | `gpu-compute` | Powers `wasm32` WebGPU Worker and cross-platform `wgpu` path |
| `naga` | `30.0.2` | WGSL validation and SPIR-V / MSL / HLSL shader lowering   | `gpu-compute` | Build-time and runtime shader verification                   |

## Agent Runtime, Templates, VCS & Cryptography

| Crate                        | Version            | Purpose                                                                                     | Primary Consumers                                 | Notes                                                                |
| :--------------------------- | :----------------- | :------------------------------------------------------------------------------------------ | :------------------------------------------------ | :------------------------------------------------------------------- |
| `md-tmpl`                    | `0.10.9`           | Strongly-typed `.tmpl.md` prompt and chat template engine (`md-tmpl-core` `0.10.9`)         | `flm-tokenizer`, `flm-agent`, `flm-config`        | Replaces Jinja (`minijinja` is banned)                               |
| `llm-tool`                   | `0.10.8`           | `#[llm_tool]` typed tool schemas (`llm-tool-macros` `0.10.8`, `schemars` `1.2.3`)           | `flm-agent`, `flm-chat`, `flm-cli`                | Compile-time tool parameter schemas                                  |
| `agy-bridge`                 | `0.16.9`           | Agent runtime protocol seam (`md-tmpl` feature)                                             | `flm-agy-bridge`                                  | `default-features = false`                                           |
| `monty`                      | `1.6.0`            | Sandboxed pure-Rust Python interpreter (`monty-types` `1.6.0`)                              | `flm-agent`                                       | In-sandbox script evaluation over `BoxVfs`                           |
| `oxc_*` / `grass`            | `0.159` / `0.13`   | Unified TypeScript/JSX & SCSS compilation (`tower-livereload` `0.10` + `notify` `8` native) | `flm-agent` (`tool-webview`)                      | Same pure-Rust transpiler across desktop, Android, iOS, and `wasm32` |
| `vt100`                      | `0.18.1`           | Pure-Rust VT100/xterm terminal grid, alternate screen, DEC modes & SGR parser (`vte`)       | `flm-agent`                                       | MIT, zero C deps, `wasm32` & cross-platform SSOT                     |
| `ring`                       | `0.17.14`          | X25519 ECDH and Ed25519 signatures for pure-Rust `SSHv2`                                    | `flm-vcs` (non-`wasm32`)                          | Paired with `aes-gcm` (`0.11.1`) for SSH AEAD                        |
| `rustls`                     | `0.23.48`          | Pure-Rust TLS 1.2/1.3 via `aws-lc-rs` (`tokio-rustls` `0.26.6`, `webpki-roots` `1.0.12`)    | `flm-vcs`, `flm-get`, `flm-agent`, `flm-serve`    | Zero OpenSSL dependency                                              |
| `sha2` / `blake3`            | `0.11.1` / `1.8.7` | SHA-256 blobs, `sha1_smol` (`1.0.1`), `md-5` (`0.11.0`), `xxhash-rust` (`0.8.21`)           | `agent-vcs-core`, `flm-vcs`, `flm-box`, `flm-get` | Pure Rust digests                                                    |
| `miniz_oxide` / `flate2`     | `0.9.1` / `1.1.11` | Pure-Rust DEFLATE/zlib for Git `PACKv2`, loose objects, and archives (`crc32fast`)          | `flm-vcs`, `jj-tree-sync`, `flm-box`              | Paired with `tar` (`0.4.46`) and `ruzstd` (`0.9.1`)                  |
| `fs4` / `rustix` / `nix`     | `1.1.0` / `1.1.6`  | Cross-platform advisory locks, `mlock` (`rustix`), and POSIX process groups (`nix`)         | `jj-tree-sync`, `flm-safetensors`, `flm-agent`    | Paired with `core_affinity` & `thread-priority`                      |
| `pulldown-cmark` / `syntect` | `0.13.6` / `5.3.0` | Markdown AST parsing, highlighting (`regex-fancy`), and display widths (`unicode-width`)    | `flm-markdown`                                    | No `onig` C dependency; `wasm32` ready                               |

## Server, CLI, FFI, Media & Fuzzing

| Crate                 | Version             | Purpose                                                                                                                                      | Primary Consumers                               | Notes                                             |
| :-------------------- | :------------------ | :------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------- | :------------------------------------------------ |
| `tokio`               | `1.54.1`            | Async runtime for HTTP/WS server, agent I/O, and CLI                                                                                         | `flm-serve`, `flm-agent`, `flm-chat`, `flm-cli` | Never touches synchronous GPU decode hot loops    |
| `axum` / `tower-http` | `0.8.9` / `0.7.1`   | HTTP, SSE, and WebSocket (`tokio-tungstenite` `0.30.0`) routing                                                                              | `flm-serve`, `flm-chat`, `flm-ffi`              | Backed by `hyper` (`1.12.0`) and `http` (`1.5.0`) |
| `reqwest`             | `0.13.5`            | HTTP client for remote model providers and Hub Range fetches                                                                                 | `flm-get`, `flm-serve`, `flm-agent`             | `default-features = false`                        |
| `clap`                | `4.6.9`             | Strongly-typed CLI argument parsing (`derive`)                                                                                               | `flm-cli`                                       | Subcommand and flag validation                    |
| `flutter_rust_bridge` | `=2.13.0`           | Rust-to-Dart FFI codegen and stream transport                                                                                                | `flm-ffi`                                       | Pinned to match `app/pubspec.yaml`                |
| `image` / `symphonia` | `0.25.10` / `0.6.1` | Pure-Rust image (`png`, `zune-jpeg`, `gif`, `image-webp`), video (`mp4`, `matroska-demuxer`, `y4m`), and audio (`hound`, `rustfft`) decoding | `flm-ops`, `flm-model`, `flm-serve`             | Zero native FFmpeg/C codec dependencies           |
| `libafl`              | `0.16.1`            | Coverage-guided structure-aware (`autarkie`) & grammar fuzzing                                                                               | `flm-fuzz`                                      | Paired with `libafl_bolts` (`0.16.1`)             |
| ~~`minijinja`~~       | —                   | **Retired and banned.** Replaced by typed `md-tmpl` templates                                                                                | None                                            | Enforced by `scripts/check_dependencies.py`       |

## Safety & Licensing Invariants

- Permissive licenses only (`Apache-2.0`, `MIT`, `BlueOak-1.0.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`), enforced via [`deny.toml`](./deny.toml) (`just deny`).
- `#![forbid(unsafe_code)]` is enforced across workspace application, protocol, and model crates outside low-level hardware FFI, `mmap`, and SIMD seams (`gpu-compute`, `flm-cpu-kernels`, `flm-safetensors`, `flm-ffi`, and POSIX process/lock calls).
- GPU-free crates (`flm-common`, `flm-safetensors`, `flm-quant`, `flm-cpu-kernels`, `flm-tokenizer`, `wgsl-tmpl`, `gpu-compute-derive`, `graph-device`, `flm-agent`, `flm-agy-bridge`, `flm-config`, `flm-get`, `flm-web`, `flm-markdown`, `flm-box`, `agent-vcs-core`, `jj-tree-sync`, `flm-vcs`, plus `flm-chat`, `flm-ffi`, `flm-serve`, and `flm-testkit` on `wasm32`) are verified free of `gpu-compute` Vulkan features via [`scripts/check_layering.py`](./scripts/check_layering.py).
- All dependency versions are pinned centrally in `[workspace.dependencies]` in [`Cargo.toml`](./Cargo.toml); per-crate version pins are forbidden.
