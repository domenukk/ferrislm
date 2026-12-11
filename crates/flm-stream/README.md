# `flm-stream`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Two-tier SSD/OPFS expert streaming, GPU slot pools, and LFU-LRU residency management for `ferrisLM`.

## Overview

`flm-stream` keeps active memory bounded to the routed expert working set rather than the full sparse Mixture-of-Experts checkpoint, staging 4-bit expert bundles on demand from local storage or browser OPFS into GPU `SlotPool` buffers over `gpu-compute`.

- **`ExpertStore` & locality (`store/`)**: Pre-indexed $O(1)$ 64-bit byte-range reader supporting single-file, sharded `.safetensors`, and 16 KiB-aligned `EXPERT_BUNDLE_PACKED` layouts with coalesced page-safe `madvise` locality management.
- **`SlotPool` (`VulkanSlotPool` & `MultiChunkSlotPool`)**: Fixed-capacity GPU slot arenas (`Arc<dyn SlotPool>`) with a dedicated zeroed overflow slot (Trap T8), zero-copy `UnifiedDeviceLocal` writes on UMA/`ReBAR` (with explicit `vkFlushMappedMemoryRanges` flushes on non-coherent UMA heaps) or `MemoryPriority::Low` staged DMA on discrete GPUs, and multi-chunk binding windows for WebGPU `maxStorageBufferBindingSize` limits.
- **`ResidencyManager` & `DeviceResidencyLut` (`residency/`, `residency_capacity.rs`)**: $O(1)$ slice-indexed LFU-LRU cache (`FREQUENCY_TICK_BONUS = 16`), per-session pin scopes, pressure-driven `shrink_to`, counter-backed `StreamingMetrics`, and on-GPU expert-to-slot lookup tables.
- **`DirectIoReader`, `BouncePagePool` & `PreadBundleCache`**: Coalesced 4096-byte `O_DIRECT` (Linux/Android), `fcntl(F_NOCACHE)` (macOS/iOS), and `FILE_FLAG_NO_BUFFERING` (Windows) transfers using a lock-free `ArrayQueue<AlignedPageBuffer>` pool, plus a lazily allocated Tier-2 `Wasm`/host RAM LRU cache (`PreadBundleCache`, `PreadBundleCacheStats`, capped at `min(avail / 3, 1.5 GiB)` via `WASM32_MAX_BUNDLE_CACHE_BYTES` on `wasm32`) with in-place slot reuse.
- **`IoPool`, `PrefetchCoordinator` & `UploadTimelineGate`**: Lock-free priority I/O workers (`Priority::High` demand repairs ahead of `Priority::Normal` lookahead prefetches), speculative lookahead gated by `MoePrefetchStrategy` (`Disabled`, `LookaheadGate`, `AsyncEarlyGate`) with adaptive prefetch depth, timeline-semaphore-gated GPU execution, and four `StreamMode` operating regimes (`Verify`, `SoftMiss`, `Replace`, `Resident`).

## Getting Started

```rust
use flm_stream::{Priority, ResidencyManager, StreamOptions};
use flm_common::{ExpertId, LayerIdx};

let options = StreamOptions::default();
let mut manager = ResidencyManager::new(options.slots);

let keys = [
    (LayerIdx::new(1), ExpertId::new(0)),
    (LayerIdx::new(1), ExpertId::new(1)),
];
let tickets = manager.request(&keys, Priority::Normal).unwrap();
assert_eq!(tickets.len(), 2);
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
