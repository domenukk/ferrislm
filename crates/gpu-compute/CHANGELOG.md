# Changelog

All notable changes to `gpu-compute` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this crate adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-01

### Added

- Standalone `LICENSE-MIT` and `LICENSE-APACHE` files packaged with the crate.
- Crate-level cache directory helpers (`set_cache_dir`, `cache_dir_override`, `default_cache_dir`) backing Vulkan pipeline caches, SPIR-V caches, reflected layout caches, and native `wgpu` pipeline caches via `GPU_COMPUTE_CACHE_DIR`.
- `ContextBuilder::cache_dir` and `WgpuDeviceOptions::cache_dir` per-device cache directory overrides.
- `vulkan::pipeline_cache::pipeline_cache_path_in` producing per-device `vk_pipeline_cache_<vendor>_<device>.bin` paths to isolate caches on multi-GPU hosts.
- Prebaked SPIR-V lookup registry (`PrebakedSpirvEntry`, `prebaked_spirv_digest`, `is_prebaked_table_sorted`, `lookup_prebaked_spirv_in`, `register_prebaked_spirv`, `clear_prebaked_spirv_registry`, `lookup_prebaked_spirv`, `lookup_prebaked_spirv_with_tables`, `compile_cached_with_prebaked`, and `ContextBuilder::prebaked_spirv`).
- `spirv-compile` feature separating `naga/spv-out` from WGSL reflection (`wgsl` / `wgpu`).
- `PerDevice::purge_stale` and `PerDevice::clear` maintenance methods.
- Safe `HostWeightOwner` trait and `import_host_weight_owner` API for zero-copy `VK_EXT_external_memory_host` weight imports with tied backing-memory lifetimes.
- `TypedBuffer::write_with` alias for explicit write-only initialization.
- `CommandStream::is_submitted`, `CommandStream::set_histogram_enabled`, and `CommandStream::is_histogram_enabled`.
- BLAKE3-verified integrity envelope around persisted `wgpu::PipelineCache` files on native targets.
- `compile_error!` guard rejecting `SendSyncWgpu` on `wasm32` builds compiled with `target_feature = "atomics"`.

### Changed

- Default Vulkan pipeline cache filename changed from `vk_pipeline_cache.bin` to `vk_pipeline_cache_<vendor:04x>_<device:04x>.bin`.
- Standardized environment variable precedence to `GPU_COMPUTE_CACHE_DIR` (with legacy `FLM_PIPELINE_CACHE_DIR` fallback logging a one-time warning) and `GPU_COMPUTE_MOLTENVK_PATH` (with legacy fallback).
- Guarded Apple framework `#[link]` directives so `--no-default-features` skips linking `Metal`, `Foundation`, and `objc`.
- Bounded the in-memory WGSL reflected layout cache at 2,048 entries with length-prefixed BLAKE3 cache keys (format version `2`); bumped SPIR-V disk cache format version to `3`.
- Switched `atomic_write_file` across cache modules to use `pid` plus monotonic `AtomicU64` sequence numbers for collision-free concurrent writes.
- Removed upward clamping of `max_workgroup_invocations` to `128` when device limits report lower values.
- Replaced `std::backtrace::Backtrace::capture()` in WGSL parse failure handling and emitted diagnostics against the sanitized shader source.
- Modularized `vulkan::context`, `vulkan::buffer`, `vulkan::heap`, `vulkan::external_host_mem`, `vulkan::command::descriptor_cache`, `wgpu::device`, `typed`, `device`, `metal`, and `conformance` into smaller submodules.

### Fixed

- **Vulkan descriptor cache (`PersistentDescriptorCache`)**: Removed unsound `Clone` derive (prevented double `vkDestroyDescriptorPool`), evicted destroyed `ImageView`, `Sampler`, and `DescriptorSetLayout` handles in addition to buffers, replaced XOR key mixing with typed key fields, and deferred retired descriptor set updates/frees until command buffer reset.
- **Vulkan device extension checks**: Compared C-string extension names by byte content via `CStr::from_ptr` instead of raw pointer identity.
- **Vulkan logical feature checks**: Checked enabled logical device features (`enabled_features`) rather than raw physical features for `supports_metal_objects`, `supports_f16`, `supports_timestamps`, `supports_cooperative_matrix`, and `has_integer_dot_product`.
- **Vulkan query pool resets**: Checked `hostQueryReset` support before issuing host `vkResetQueryPool`, falling back to `vkCmdResetQueryPool` on Vulkan 1.1 or imported devices.
- **Vulkan `CommandRecorder::copy` overlap check**: Included `suballocation_offset_bytes()` using `checked_add` so copies between disjoint `Heap` suballocations on the same `VkBuffer` succeed.
- **Vulkan `image_barrier` & `barrier_sub_buffer_ranges`**: Preserved pending buffer hazard flag inside `image_barrier()`, cleared `dirty_transfer_since_barrier` in `barrier_sub_buffer_ranges()`, and capped `recorded_sub_buffer_barriers` at `4,096` entries per recording.
- **Vulkan non-coherent flush/invalidate**: Used `vk::WHOLE_SIZE` when aligned ranges reach or exceed `device_allocation_bytes`.
- **Vulkan external host memory import**: Rejected null pointers, zero sizes, missing `EXTERNAL_MEMORY_HOST` extension, and oversized `mem_reqs.size`; refused host writes (`write_bytes`) and writable `host_ptr` on read-only zero-copy imports.
- **Vulkan buffer/typed mapping soundness**: Eliminated unaligned pointer casts in `Buffer` host I/O, guarded mapped borrows via `MappedBorrowGuard` to prevent aliased `&mut [T]`, rejected inverted `fill_range` bounds, avoided stack overflow on large element types, and fixed `storage_with_chunks` for non-divisor element sizes.
- **Vulkan `texel_buffer`**: Used `PRODUCTION_CAPABILITIES` and RAII cleanup guards on early returns.
- **`wgpu` command recorder & buffer**: Preserved `lost` state on allocation failure, rejected unaligned interior `write_bytes` slices (preserving tail padding at logical end), rejected unexpected push-constant payloads when `!kernel.has_push_constants()`, checked dispatch grid limits against `max_compute_workgroups_per_dimension`, and checked alignment/size integer arithmetic against overflow.
- **`wgpu` uniform ring**: Tracked exact in-flight submission epochs in a `BTreeSet` so out-of-order concurrent queue completions cannot advance the slab-recycling watermark past an earlier pending submission; drained the queue before shrinking transient caches in `WgpuDevice::reset_transient_caches`.
- **`PerDevice<T>`**: Dropped evicted/stale values outside the internal mutex guard to prevent re-entrant `Drop` deadlocks.
- **`LazyComputeKernel`**: Serialized concurrent first-access compilation and verified owning-device identity across backend devices to reject cross-device pipeline reuse.
- **`CommandStream`**: Preserved `Recording` / `Submitted` state on invalid transition errors.
- **`PipelineTrackingDevice`**: Recorded compiled kernel ID only after `compile()` succeeds using lock-free `&'static str`.
- Checked integer arithmetic across buffer sizing, slice offsets, `Heap` allocation, and vectored staging writes.
