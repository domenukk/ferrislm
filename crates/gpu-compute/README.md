# gpu-compute

Backend-neutral GPU compute traits and Vulkan / WebGPU runtimes in Rust.

`gpu-compute` provides typed buffer views, WGSL layout reflection, sub-buffer hazard tracking, persistent pipeline and SPIR-V caches, and batched command recording over two backends:

- `gpu_compute::vulkan` (`feature = "vulkan"`, non-`wasm32` targets): Vulkan 1.1–1.4 compute backend built on `ash` and `naga`, with `Heap` suballocation, `VK_EXT_memory_priority` hints (`MemoryPriority` / `MemoryPriorityScope`), UMA and discrete `VRAM` + `GTT` spillover (`gtt_available_bytes`, `set_pure_vram_reserve_bytes`), internal double-buffered staging transfers (telemetry via `Context::staging_pool_telemetry` / `gpu_compute::vulkan::StagingPoolTelemetry`), unified-memory and external host-pointer import support (`HostWeightOwner`), timeline semaphores, persistent descriptor-set caching (`PersistentDescriptorCache`), secondary command buffers, and subgroup operations.
- `gpu_compute::wgpu` (`feature = "wgpu"`, native and `wasm32-unknown-unknown` targets): WebGPU compute backend built on `wgpu`, with dynamic-stride uniform-buffer push-constant emulation (`UniformBufferRing`), queue-callback epoch retirement, bounded bind-group caching (`BindGroupCache`), aliased-write shadow staging (`ShadowBufferCache`), persistent `wgpu::PipelineCache`, async submission completion (`WgpuSubmission::wait_async` / `wait_with_queue_async`), and readback polling (`enqueue_read` / `poll_read`).

## Core types

- `ComputeDevice`: Device capability inspection (`DeviceCaps`, `GpuArchitecture`, `KernelTuning`), buffer allocation (`BufferDesc`), kernel compilation (`KernelSpec`, `KernelSpec::key()`, `compile_template`, `compile_batch`), and recorder creation (`CommandRecorder`).
- `PerDevice<T>` and `LazyComputeKernel`: Weak-keyed per-device memoization (`get`, `get_or_try_init`, `purge_stale`, `clear`) and mutex-serialized lazy pipeline compilation that binds a compiled kernel to its owning device without pinning dropped devices.
- `TypedBuffer<T>`, `TypedSlice<'a, T>`, and `read_many_bytes`: Type-checked views over `Arc<dyn DeviceBuffer>` enforcing `ShaderType + Pod` bounds, non-overlapping host borrow tracking for mapped buffers, write-only initialization (`write_with` / `with_mut_slice`), sub-slice alignment, and batched multi-buffer readbacks.
- `CommandStream`: Reusable record / submit / wait stream that tracks per-binding byte-range hazards (`HazardTracker`) and emits barriers only on RAW, WAR, or WAW overlaps.
- `ShaderType` and `#[derive(ShaderType)]`: Compile-time struct layout descriptors (`core::mem::offset_of!`) verified against `naga` WGSL reflection.
- `wgsl_tmpl::TemplateKey` / `KernelSpec::key()`: Content-addressed deduplication keys (`TemplateKey` lives in `wgsl-tmpl`; `KernelSpecKey` covers shader source / template defines, binding layouts, specialization constants, and entry point).

```rust
use gpu_compute::layout::ShaderType;

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, ShaderType)]
pub struct SaxpyParams {
    pub alpha: f32,
    pub beta: f32,
    pub _pad0: u32,
    pub _pad1: u32,
}

assert_eq!(SaxpyParams::LAYOUT.size(), Some(16));
```

## Persistent caching & prebaked SPIR-V

Two on-disk cache layers reduce shader startup cost across runs:

1. **Driver pipeline cache** (Vulkan `vk_pipeline_cache_<vendor>_<device>.bin`, native `wgpu` `wgpu_pipeline_cache_<vendor>_<device>_<driver>.bin` wrapped in a BLAKE3-verified envelope). Per-device filenames keep caches isolated on multi-GPU hosts.
2. **SPIR-V & layout caches** (`<cache_dir>/spirv/` and reflected layout entries), keyed by entry point, target dialect, and source content digest.

Default directory resolution checks, in order:

1. Explicit per-device override (`Context::builder().cache_dir(dir)` or `WgpuDeviceOptions::default().cache_dir(dir)`).
2. Process-wide override installed via `gpu_compute::set_cache_dir(Some(dir))` (also exposed at `gpu_compute::vulkan::pipeline_cache::set_pipeline_cache_dir`).
3. `GPU_COMPUTE_CACHE_DIR` environment variable (empty values ignored; used directly without appending `/gpu-compute`).
4. Legacy `FLM_PIPELINE_CACHE_DIR` environment variable fallback (deprecated; empty values ignored, logs a one-time `tracing::warn!`, used directly without appending `/gpu-compute`).
5. `XDG_CACHE_HOME/gpu-compute` on Unix/desktop environments.
6. `<HOME>/.cache/gpu-compute`, falling back to `<temp_dir>/.cache/gpu-compute` (or `/data/local/tmp/.cache/gpu-compute` if `temp_dir` returns `/`).

Applications that ship ahead-of-time compiled SPIR-V modules can bypass runtime `naga` translation via sorted `PrebakedSpirvEntry` lookup tables:

- Register a process-wide static table with `vulkan::spirv_cache::register_prebaked_spirv(table)`, or
- Attach a context-local table via `Context::builder().prebaked_spirv(table)`.

Lookups compute `prebaked_spirv_digest(source, entry_point)` and perform zero-allocation `O(log N)` binary search before consulting the on-disk cache or compiling WGSL.

## Feature flags

| Feature         |   Default    | Description                                                                                                     |
| :-------------- | :----------: | :-------------------------------------------------------------------------------------------------------------- |
| `vulkan`        |     Yes      | Enables `gpu_compute::vulkan` (`ash`, `libc`, `wgsl`, and `spirv-compile` on non-`wasm32` targets).             |
| `wgpu`          |     Yes      | Enables `gpu_compute::wgpu` on native and `wasm32-unknown-unknown` targets (`naga/wgsl-in`, without `spv-out`). |
| `half`          |     Yes      | Implements `ShaderType` for `half::f16`.                                                                        |
| `wgsl`          |     Yes      | Enables WGSL template expansion and `naga` layout reflection (`naga/wgsl-in`).                                  |
| `spirv-compile` | Via `vulkan` | Enables `naga/spv-out` WGSL-to-SPIR-V translation (`reflect::compile_wgsl_to_spirv`).                           |
| `conformance`   |      No      | Exposes the backend conformance test suite (`gpu_compute::conformance::run_conformance`).                       |

Crates that only need traits, error types, or layout metadata can depend on `gpu-compute` with `default-features = false` (optionally adding `features = ["half"]`) without pulling in GPU driver dependencies or `naga`. Pure WebGPU/browser builds can use `default-features = false, features = ["wgpu"]` to omit `naga/spv-out`.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.
