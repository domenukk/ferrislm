# `flm-web`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="120" height="120">

Browser WebAssembly (`wasm32-unknown-unknown`), WebGPU, and OPFS worker runtime for `ferrisLM`.

## Overview

Runs inside a Dedicated Web Worker ([`app/web/flm_worker.ts`](../../app/web/flm_worker.ts)) as the browser counterpart to `flm-runtime`.

- **Storage**: 64-bit OPFS streaming (`OpfsSource`, `OpfsHandleMultiplexer`) and atomic persistence for chats and config (`OpfsChatStore`, `OpfsConfigStore`).
- **Downloads**: Direct-to-OPFS HTTP `Range` downloads with rolling SHA-256 verification and `.part` resume (`DownloadManager`, `HfHubBrowserClient`).
- **Execution**: `WebLocalBackend` (`flm_agent::InferenceBackend`) on `gpu_compute::wgpu` with capability/quota checks, out-of-band pause/resume/abort (`flm_worker_control_signal_json`), idle timer ticking (`flm_tick_shared_terminal_timers`), and multi-tab leader failover.

See [`docs/web.md`](../../docs/web.md) for details.

## Feature Flags

- `wgpu` _(enabled by default)_: Browser WebGPU backend via `flm-engine/wgpu` and `gpu-compute/wgpu`.
- `media` _(enabled by default)_: Image, video, and audio container decoders (`flm-engine/media`, `flm-model/media`, `flm-ops/media`, `flm-tokenizer/media`). `scripts/build_web_worker.py` builds with `--features wgpu,media`.

## Build & Test

```sh
python3 scripts/build_web_worker.py
python3 scripts/test_web.py
```

## License

Dual-licensed under [Apache-2.0](../../LICENSE-APACHE) or [MIT](../../LICENSE-MIT).
