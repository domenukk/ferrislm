# Archived Completed Tracks (`L103` — `L139`)

> Archived from [`TODO.md`](../../TODO.md) after full 10-Gate Audit verification.

---

## Track L103 — State-of-the-Art Low-RAM MoE Streaming & Hot-Path Optimality (`L103.A` — `L103.I`)

> **Normative References:** [`docs/moe.md`](../moe.md) §5, §8.4, §9.4; [`docs/prerouter.md`](../prerouter.md) §3.2, §3.3, §3.5; [`docs/android.md`](../android.md) §1.3.5; [`docs/design/web_engine.md`](../design/web_engine.md) §5.3, §8.1–§8.3, §9.1, §10.2; [`docs/design/numerics_and_quant.md`](../design/numerics_and_quant.md) §5.2, §6.11; [`docs/design/gpu_and_streaming.md`](../design/gpu_and_streaming.md) §7.5.1, §7.7; [`docs/design/memory_budget_and_hot_path.md`](../design/memory_budget_and_hot_path.md) §1.2, §1.6, §2.6–§2.7, §3.11.6.

### Completed in Track L103 (Condensed)

- [x] **L103.A.1**: Wired `PackedBundleDirectReader` (`1` `pread` of `1,327,104 B`), `ResidentScaleVectoredReader` (`3`-`iovec` `preadv` with RAM-pinned scales/biases), `repack_safetensors_in_place` (`<= 1.003x` disk via `.repack.wal`), and `StreamingBundleIngestor` (`1.00x` disk) into `crates/flm-stream/src/store.rs` and `crates/flm-cli/src/cmd/download.rs` (`test_zero_overhead_bundle_repack` 2/2 pass).
- [x] **L103.C.1**: Implemented `probe_vulkan_anon_billing()`, `UmaAllocationAccounting` (`GraphicsOrDmaBuf`, `BilledToRssAnon`, `XnuPhysFootprint`), and strict inclusive-disjoint ($\mathcal{T}_1 \cap \mathcal{T}_2 = \emptyset$) `MADV_DONTNEED`-on-promote / `MADV_WILLNEED`-on-evict Tier-2 `RssFile` cache management in `crates/flm-stream/src/adaptive.rs`, `crates/flm-common/src/policy.rs`, and `crates/flm-stream/src/residency_partition.rs` (`test_uma_anon_billing_and_disjoint_cache` 1/1 pass).
- [x] **L103.H.1**: Wired elastic `2 MiB` superpage donation (`donate_superpage` / `reclaim_superpage`) between `SlotPool` and `PagedArena` while enforcing the physically contiguous `81-page` (`1,327,104 B`) expert slab invariant in `crates/flm-stream/src/paged.rs`, `crates/flm-stream/src/slots.rs`, `crates/flm-stream/src/multi_chunk_slots.rs`, and `crates/flm-stream/src/residency.rs` (`test_superpage_contiguous_donation` 2/2 pass).
- [x] **L103.H.2**: Eliminated hot-path `CommandStreamSlot` mutex locking via per-session `cmd_primary_owned` / `cmd_secondary_owned` on `&mut SessionState` (`0` lock acquisitions per decode step), deleted `cmd_finish` (`0` matches in `crates/flm-engine/`), and fused GPU sampling into `cmd_primary` (`test_lock_free_command_stream_hot_path` 1/1 pass).
- [x] **L103.H.3**: Wired `RuntimeOptions::moe_prefetch_strategy` (`--moe-prefetch` & `--slot-budget-mb` in `crates/flm-cli/src/cmd/bench/moe_prefetch.rs`) and multi-session `CoalescedDecodeBatch` (`\bigcup_{m=1}^M \text{Top8}(x_m)`) into `crates/flm-runtime/src/worker/coalesced_batch.rs` and `crates/flm-runtime/src/worker/slice.rs` (`test_coalesced_multi_session_moe_routing` 3/3 pass).
- [x] **L103.H.4**: Implemented single-worker exclusive `FileSystemSyncAccessHandle` priority multiplexer (`OpfsHandleMultiplexer`: `P0` decode repair reads preempting `P1` `256 KiB` `StreamingBundleIngestor` write quanta) in `crates/flm-web/src/storage/mod.rs` and `crates/flm-web/src/streamer.rs` (`test_opfs_priority_handle_multiplexer` 2/2 pass).
- [x] **L103.I.1**: Wired two-slot rolling `.flmprefix.slot{0,1}` disk/OPFS KV+KDA checkpoint ring (`RollingPrefixRing`) into `ChunkedPrefill` (`crates/flm-engine/src/prefill/chunked.rs`), `GroupCommitBuffer` (`crates/flm-chat/src/turn/durable_deltas.rs`), `RadixKvCache::resume_from_rolling_prefix_ring` (`crates/flm-runtime/src/prefix_cache/radix.rs`), and `crates/flm-chat/src/turn/turn_exec_tail.rs` (`test_zero_re_prefill_sigkill_resume` 2/2 pass).
- [x] **L103.B.1**: Wired `StreamMode::SoftMiss` (`harvest_soft_miss_routing_summary_and_promote` + `832 B` `TokenRoutingSummary`) and adaptive 3-window speculative `StreamMode::Verify` (`VERIFY_SPECULATIVE_WINDOWS` + `evaluate_verify_window_miss_mask`) into `crates/flm-engine/src/state_machine/record.rs` and `sync.rs` (`test_webgpu_single_submit_class_s` 2/2 pass).
- [x] **L103.D.1**: Wired fused `ResidualGateCascade` (`compile_residual_gate_lookahead_kernel`) and entropy-weighted layer slot quotas (`1.35x` vs `0.85x`) into `crates/flm-engine/src/prerouter_device.rs` and `crates/flm-engine/src/state_machine/record.rs` (`test_layer0_residual_gate_cascade` pass).
- [x] **L103.E.1**: Wired `4-bit` `QuantizedPrerouterHead` (`upload_q4`, `38.8 MB -> 10.9 MB`) and live `topk_cur` / `topk_prev` GPU feature scatter into `crates/flm-engine/src/prerouter_device.rs` (`test_quantized_prerouter_head_parity` pass).
- [x] **L103.F.1**: Wired `WeightScheme::Affine4BitPlaneSplit` (`has_lsb_delta_mask`) and two-stage sub-bundle `UploadTimelineGate` (`2 * ticket - 1` after `up+gate`, `2 * ticket` after `down`) into `crates/flm-stream/src/io/worker.rs` and `crates/flm-engine/src/state_machine/record.rs` (`test_bitplane_split_and_subbundle_timeline` pass).
- [x] **L103.G.1**: Wired `KdaStatePrecision::Bf16WithF32Accum` (`9.00 MiB` Hot) + `Fp8E4m3Anchor` (`4.50 MiB` Warm) and `KvPrecision::MlaLatentFp8RopeBf16` (`3,864 B/tok`) into `crates/flm-model/src/modules/{kda,mla}/record.rs` and `crates/flm-runtime/src/tiered_state.rs` (`test_compressed_kda_and_split_mla_kv_parity` pass).

---

## Track L105 — Zero-Theater Agentic Completion: Rust Skills SSOT, Live Slash Commands, Real Checkpoint Multimodal Towers, & Full Subagent Tooling

- [x] **L105.A.1**: Populated 5 canonical built-in Rust skills (`code_review`, `security_audit`, `refactor_simplify`, `test_generation`, `debug_root_cause`) in `crates/flm-agent/src/prompts/skills.rs`, registered `ReadSkillTool` (`crates/flm-agent/src/tools/skill_tool.rs`) in `crates/flm-agent/src/registry_builtins.rs` and `crates/flm-chat/src/app/agent_subsystems.rs`, and wired CLI tab-completion (`crates/flm-cli/src/repl_editor.rs`) (`test_rust_skills_ssot_and_cli_parity` 1/1 pass).
- [x] **L105.B.1**: Wired `/ps`, `/stop`, `/cancel`, `/security-review`, `/simplify`, `/verify`, `/approve`, `/permissions`, `/fewer-permission-prompts`, and `/doctor --deep` in `crates/flm-chat/src/commands/slash_commands.rs` and `crates/flm-chat/src/commands/slash_commands_ext.rs` to live `ChatAppInner` state, and wired real `AttachmentStore` byte loading in `crates/flm-chat/src/turn/tree.rs` (`test_live_slash_commands_and_attachments` 3/3 pass).
- [x] **L105.C.1**: Deleted `dequantize_embedding_slice` weight fabrication (`0` matches repo-wide), loaded real `vision_tower`/`embed_vision` & `audio_tower`/`embed_audio` tensors in `crates/flm-model/src/loader/layers.rs` and `crates/flm-model/src/model/multimodal.rs`, and enforced loud `Error::Config` errors on text-only models (`test_real_multimodal_tower_weights_and_discrimination` 3/3 pass).
- [x] **L105.D.1**: Wired the full workspace tool suite (`WriteLocal`, `ShellExec`, `Python`, `ReadSkill`, `ReportToParentTool`) into `SubagentSupervisor::build_child_subagent_loop` (`crates/flm-agent/src/subagents/subagent.rs`) and replaced the 50ms echo fallback with `TerminalOutcome::Failed` (`test_subagent_full_tools_and_no_echo_fallback` 3/3 pass).

---

## Track L106 & L108 — Engine, Protocol, Configuration, & UX Optimizations (`L106.A` — `L106.J`, `L108.A` — `L108.C`)

- [x] **L106.A.1**: Wired `infer_thinking_from_prompt` (`with_initial_thinking`) in `crates/flm-serve/src/api/chat_stream.rs` and `crates/flm-serve/src/api/ollama/chat_stream.rs` and implemented the 5-state whitespace-eating holdback FSM in `crates/flm-agent/src/parsing/parser.rs` (`test_streaming_think_fsm_and_holdback` 3/3 pass).
- [x] **L106.A.2**: Implemented `GrammarGateState::WaitingForThinkingClose` in `crates/flm-engine/src/speculative.rs` and `crates/flm-serve/src/api/prep.rs` so structured JSON grammar activation delays until after `</think>` (`test_grammar_delayed_until_thinking_close` 2/2 pass).
- [x] **L106.B.1**: Implemented family-specific streaming tool & thinking parsers (`Gemma4`, `Qwen3Coder`, `DeepSeek3`, `Ministral`, OpenAI `Harmony`) paired with `ChatTemplateStyle` in `crates/flm-agent/src/parsing/parser_dialects.rs`, `crates/flm-agent/src/parsing/parser_harmony.rs`, and `crates/flm-tokenizer/src/chat_template_dialects.rs` (`test_multifamily_tool_and_harmony_parsers` 4/4 pass).
- [x] **L106.C.1**: Mounted Anthropic `POST /v1/messages` (`crates/flm-serve/src/api/anthropic.rs`) and OpenAI `POST /v1/responses` + `zstd`-capable `/v1/responses/compact` (`crates/flm-serve/src/api/responses.rs`) on `crates/flm-serve/src/router.rs` (`test_anthropic_messages_and_openai_responses` 2/2 pass).
- [x] **L106.C.2**: Completed native Ollama `/api/*` wire compatibility (`think`, `tools`, `keep_alive: 0` unload sentinel, `/api/show` `capabilities`, `/api/ps` `streaming_moe`, `/api/embed`, and flat error JSON) in `crates/flm-serve/src/api/ollama/` (`test_ollama_native_wire_parity` 1/1 pass).
- [x] **L106.D.1**: Implemented `pre_thinking` (`prompt_len - 4`) interior KDA recurrent split, `PendingBranchSnapshot`, `ActiveSetSlotPool` crossover, and `LazyMlaSnapshot` in `crates/flm-runtime/src/prefix_cache/radix.rs`, `crates/flm-runtime/src/prefix_cache/radix_splits.rs`, and `crates/flm-runtime/src/tiered_state.rs` (`test_hybrid_prefix_branch_snapshots` 3/3 pass).
- [x] **L106.D.2**: Implemented media content-hash trie key folding (`effective_key_tokens`) and atomic non-causal media boundary guard (`inside_atomic_media_item`) in `crates/flm-runtime/src/prefix_cache/radix_splits.rs` (`test_prefix_cache_media_folding_and_atomic_guard` 2/2 pass).
- [x] **L106.E.1**: Implemented online Expected-Value (`EV(N)`) `SpeculativeDepthController` (`AcceptanceModel`, outlier-clamped `CostModel`, `SlotPinClass::SpeculativeTransient` quarantine, and auto-parking to `N = 0`) in `crates/flm-engine/src/speculative/ev_controller.rs` (`test_ev_speculative_depth_controller` 4/4 pass).
- [x] **L106.E.2**: Added `MtpDrafter`, `DFlashDrafter`, `Prerouter` verification rewind, and pre-prefill asynchronous grammar compilation in `crates/flm-engine/src/speculative/drafters.rs` and `crates/flm-engine/src/prefill/mod.rs` (`test_mtp_dflash_and_async_grammar_overlap` 3/3 pass).
- [x] **L106.F.1**: Replaced all `sysctl`/`vm_stat`/`wmic`/`systeminfo` subprocesses with in-process OS calls (`sysctlbyname`, `host_statistics64`, `os_proc_available_memory`, `GlobalMemoryStatusEx`), added Apple Silicon `recommendedMaxWorkingSetSize` + wired limit, Linux `cgroup v2` clamping, and AMD APU `GTT` promotion across `crates/flm-common/src/sys_mem.rs` and `crates/gpu-compute/src/vulkan/limits.rs` (`test_in_process_mem_and_cgroup_discovery` 3/3 pass).
- [x] **L106.G.1**: Implemented `wait_for_vram_recovery`, `ParkedModel` `keep_alive_ttl` + `hot_expert_lru_manifest`, dynamic `prefill_chunk` scaling, and 3-stage OOM step-down in `crates/flm-runtime/src/model_affinity.rs` and `crates/flm-common/src/memory_budget.rs` (`test_vram_recovery_and_oom_stepdown` 3/3 pass).
- [x] **L106.H.1**: Implemented 16-part concurrent `Range` downloader (`MAX_MULTIPART_PARTS = 16`) with `SlidingStallWatchdog` (`10 s`) and free stall retry in `crates/flm-get/src/client/file_download.rs` and `crates/flm-get/src/client/multipart_range.rs` (`test_multipart_range_download_and_stall_retry` 3/3 pass).
- [x] **L106.H.2**: Added terminal drag-and-drop image/audio path extraction with `/` slash-command disambiguation, `flm ps` / `flm stop`, and DEC Mode 2026 (`\x1b[?2026h`...`\x1b[?2026l`) synchronized output in `crates/flm-cli/src/cmd/chat.rs`, `crates/flm-cli/src/raw_terminal_io.rs`, and `crates/flm-cli/src/main.rs` (`test_cli_drag_drop_media_and_ps_sync` 3/3 pass).
- [x] **L106.I.1**: Wired real BPE `Tokenizer`, `TokenEvent::Reasoning` / `TokenEvent::ToolCall` forwarding, and `advertised_urls` LAN/Tailscale connection snippets in `crates/flm-ffi/src/api/embedded_server.rs` and `app/lib/src/features/settings/presentation/widgets/embedded_server_card.dart` (`test_embedded_server_reasoning_and_tools` pass).
- [x] **L106.I.2**: Wired `FerrislmForegroundService` (`PARTIAL_WAKE_LOCK`, `WIFI_MODE_FULL_LOW_LATENCY` `WifiLock`, `NsdManager` mDNS `_flm._tcp.`/`_ollama._tcp.`, `ACTION_STOP_SERVER`) in `app/android/app/src/main/kotlin/com/ferrislm/app/service/FerrislmForegroundService.kt` and `EmbeddedServerMobilePolicyDto` thermal/battery guardrails in `crates/flm-ffi/src/api/embedded_server.rs`.
- [x] **L108.A.1**: Moved `broadcast::Sender<ConfigOverviewSnapshot>` into `HotReloadConfigEngine` (`crates/flm-config/src/hot_reload.rs`) and moved `ConfigPatch::from_key_value`, `FlmConfig::get_key_value`, and `ConfigPatch::Batch` into `crates/flm-config/src/patch.rs` (`test_hot_reload_broadcast_and_key_value` 2/2 pass).
- [x] **L108.A.2**: Wired live runtime config propagation (`ToolRegistry::apply_live_config` & `ShellTool::update_live_config`) in `crates/flm-agent/src/tools/shell.rs`, `crates/flm-agent/src/registry.rs`, and `crates/flm-chat/src/app/mod.rs` (`test_live_config_tool_propagation` 1/1 pass).
- [x] **L108.B.1**: Extended `ConfigOverviewDto` (`crates/flm-ffi/src/api/config.rs`) with `ConfigShellSectionDto`, `ConfigTrajectoryMaintenanceDto`, and `ConfigPythonSandboxDto`, and replaced `patchRawToml` in `app/lib/src/features/settings/data/settings_config_gateway.dart` with `ConfigPatch::Batch` (`test_wire_config_roundtrip` 3/3 & `settings_provider_config_test.dart` 9/9 pass).
- [x] **L108.C.1**: Mounted `OpfsConfigStore` + `HotReloadConfigEngine` inside `crates/flm-web/src/worker.rs` (`WorkerRequest::ConfigSnapshot` / `ConfigApplyKeyValues`) and bridged `BrowserSettingsConfigGateway` to `opfs://config/agent.toml` (`test_opfs_reload_survival` 2/2 pass).
- [x] **L106.J.1**: Added `if get_app().is_ok() { return Ok(()); }` live-singleton protection in `crates/flm-ffi/src/api/scripts_wakeups.rs` and routed `LazyHeadlessServiceBackend::generate` via `select_background_subagent_route` (`test_headless_worker_lazy_backend_and_singleton_guard` pass).
- [x] **L106.J.2**: Replaced `parse_write_goal` and `common_bytes.div_euclid(4)` stubs (`0` matches in `crates/flm-agent/src/`) with real `SubagentSupervisor` and `InferenceBackend` dispatch in `crates/flm-agent/src/tools/python_llm_bridge.rs` (`test_python_llm_and_agent_bridge` pass).

---

## Track L110 & L111 — `llama.cpp` Hardware Parity, Ollama Memory Architecture, Android `lmkd` / `VmPin` / PSI Co-Design, & Review Follow-Ups (`L110.A` — `L110.O`, `L111.A`)

- [x] **L110.A.1**: Implemented `BlockQ8_1` (`#[repr(C, align(32))]`), SIMD `quantize_row_q8_1`, and `group_dot_q4_q8_x4` (`NEON SDOT` `vdotq_s32`, `I8MM` `vusmmla_s32`, `AVX-VNNI` `vpdpbusd`, portable `wide::i8x16`) in `crates/flm-simd/src/int8_dot.rs`, `crates/flm-quant/src/q8_act.rs`, and `crates/flm-quant/src/matmul.rs` (`test_q8_1_int8_dot_parity` 3/3 pass).
- [x] **L110.B.1**: Implemented GPU absorbed multi-token MLA prefill kernel (`1 < T < 170`, skipping `kv_b_proj`) in `crates/flm-ops/shaders/mla_prefill_absorbed.tmpl.wgsl`, `crates/flm-ops/src/kernels/mla.rs`, and `crates/flm-model/src/modules/mla/record.rs` (`test_mla_gpu_absorbed_prefill` 2/2 pass).
- [x] **L110.B.2**: Implemented GPU MoE token-bucket expert deduplication (`moe_build_expert_buckets_kernel`) and fused `Gate+Up+SwiGLU` (`crates/flm-ops/shaders/gather_qmm_swiglu.tmpl.wgsl`) wired into `crates/flm-model/src/modules/moe/record.rs` (`test_moe_dedup_fused_swiglu` 1/1 pass).
- [x] **L110.C.1**: Implemented chunkwise parallel WY / UT transform (`chunk_size ∈ {32, 64}`) for KDA prefill in `crates/flm-ops/shaders/kda_chunkwise_wy.tmpl.wgsl`, `crates/flm-ops/src/kernels/kda.rs`, and `crates/flm-model/src/modules/kda/{mod,record}.rs` (`test_kda_chunkwise_wy_parity` 1/1 pass).
- [x] **L110.D.1**: Implemented `HybridMoeExecutionPolicy` (`op_offload_min_batch_size = 32`) executing cold MoE expert misses on CPU over unpinned `MAP_SHARED` + `MADV_RANDOM` `.flm` `mmap` (`8 KiB` output upload vs `1.33 MiB` bundle upload, `VmPin = 0 B`) in `crates/flm-stream/src/hybrid_moe.rs`, `crates/flm-model/src/modules/moe/mod.rs`, and `crates/flm-engine/src/pressure.rs` (`test_hybrid_cpu_gpu_cold_moe` 1/1 pass).
- [x] **L110.D.2**: Implemented `VK_EXT_external_memory_host` zero-copy host-pointer import on desktop/Linux with strict Android `MAX_ANDROID_VM_PIN_BYTES = 16 MiB` `/proc/self/status` `VmPin:` guard in `crates/gpu-compute/src/vulkan/external_host_mem.rs` and `crates/gpu-compute/src/vulkan/device.rs` (`test_vulkan_external_host_mem_guard` 1/1 pass).
- [x] **L110.E.1**: Implemented zero-RAM draftless speculative decoding (`PromptLookupDrafter`, `NgramSessionCache`, and `verify_speculative_draft_batch` with KV/KDA rollback) in `crates/flm-engine/src/speculative.rs` and `crates/flm-engine/src/generate.rs` (`test_speculative_prompt_lookup` 1/1 pass).
- [x] **L110.H.1**: Implemented cross-platform `PressureSource` (`LinuxPsi` `/proc/pressure/memory` + `/proc/self/status` `RssAnon + VmSwap + VmPin`, `DarwinMemoryPressure`, `WindowsResourceNotification`, `BrowserNone`), `EnginePressureFastPath::poll_and_reconcile_decode_step`, and `probe_fit_slot_pool_capacity` in `crates/flm-common/src/psi_monitor.rs` and `crates/flm-engine/src/pressure.rs` (`test_psi_monitor_and_anon_swap` 2/2 pass).
- [x] **L110.I.1**: Eliminated `Vec<f32>` expansion in `GqaKvCache` (`crates/flm-model/src/modules/gqa/cache.rs`), wired packed `Bf16`/`Fp8E4m3`/`Q8_0`/`Q4_0` buffers, `gqa_ratio` head-group KV sharing (`workgroups_x == num_kv_heads`), Split-K GQA decode, and MMQ `dot4I8Packed` FlashAttention in `crates/flm-model/src/modules/gqa/record.rs` (`test_gqa_packed_kv_and_splitk` 2/2 pass).
- [x] **L110.J.1**: Implemented checkpoint-native `MtpModule` (`eh_proj`, `enorm`, `hnorm`, 1-layer decoder block, `shared_head_norm`) in `crates/flm-model/src/modules/mtp/mod.rs` and wired `MtpDrafter::draft` + `rollback` in `crates/flm-engine/src/speculative/drafters.rs` with `0` `wrapping_mul(31)` stubs (`test_neural_mtp_drafter` 2/2 pass).
- [x] **L110.K.1**: Reordered `SamplingWorkspace::sample_token_step` (`crates/flm-engine/src/sampling.rs`) so `top_k`/`top_p` execute before grammar masking (`<= 40` DFA checks vs `157,184`), added `ConstraintState::rollback(n)` (`crates/flm-engine/src/constrained/constraint.rs`), and implemented Aho-Corasick `ThinkingDfa` (`crates/flm-engine/src/constrained/thinking_dfa.rs`) (`test_top_k_first_grammar_and_rollback` 3/3 pass).
- [x] **L110.M.1**: Added interleaved 4D M-RoPE (`IMROPE` `sector % 3`) and YaRN `mscale` + ramp to `crates/flm-ops/shaders/rope.tmpl.wgsl`, Qwen3-VL `DeepStack` visual residual injection (`crates/flm-ops/src/kernels/multimodal_fit.rs`), and 3-phase `Fit -> Alloc -> Commit` `reserve_worst_case_graph` (`crates/flm-runtime/src/scheduler.rs`) (`test_imrope_yarn_and_deepstack` 3/3 pass).
- [x] **L110.N.1**: Implemented Qualcomm Adreno `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` (`R32G32B32A32_UINT`) weight fetch (`crates/gpu-compute/src/vulkan/texel_buffer.rs`), Arm `SMIDR_EL1` `detect_num_smcus()` SMCU thread cap (`crates/flm-simd/src/smcu.rs`), and `qwen4_exp` `Engram` + `HyperConnection` + `QuerySelectiveAttention` (`crates/flm-model/src/modules/engram.rs`) (`test_smcu_cap_and_qwen4_engram` 3/3 pass).
- [x] **L110.O.3**: Implemented deterministic 256-step Android `lmkd` / `VmPin` / Linux PSI 4-shockwave chaos simulator (`MockAndroidKernelEnv` + `ChaosGpuAllocator`) in `crates/flm-common/tests/test_android_psi_vmpin_lmkd_chaos.rs` (`1/1` pass).
- [x] **L111.A.1**: Deleted the 5 duplicate `crates/flm-model/src/shaders/` copies, added `compile_{kda_compressed_state,mla_decode_splitk_fp8_bf16,moe_gemv_4bit_plane_split,prerouter_topk_pack,residual_gate_lookahead}_kernel` in `crates/flm-ops/src/kernels/`, and enforced §13.11 shader roots in `scripts/check_no_inline_wgsl.py` (`test_l103_gpu_kernels_compile` 2/2 pass).
- [x] **L111.A.2**: Reconciled iOS backend order (`[Wgpu, Vulkan]` in `NATIVE_BACKEND_ORDER_TABLE`) in `crates/flm-ffi/src/mount.rs` and docs (`test_ios_backend_order` 1/1 pass).
- [x] **L111.A.3**: Implemented Windows `FILE_FLAG_NO_BUFFERING` sector-aligned direct reads (`crates/flm-stream/src/direct_io.rs`), `PrefetchVirtualMemory` / `DiscardVirtualMemory` (`crates/flm-safetensors/src/advise.rs`), and `WindowsResourceNotification` (`crates/flm-stream/src/adaptive.rs`).
- [x] **L111.A.4**: Implemented `PplReport` and `evaluate_perplexity` in `crates/flm-engine/src/eval/perplexity.rs` plus `flm eval --ppl` CLI (`crates/flm-cli/src/cmd/eval.rs`) over `tests/fixtures/eval/tiny_corpus.txt` (`test_perplexity_golden` 1/1 pass).
- [x] **L110.A.2**: Wired GPU activation quantization (`record_quantize_q8_1`) and `dot4I8Packed` into `crates/flm-model/src/modules/bindings.rs` and `crates/flm-model/src/modules/moe/record.rs` (`test_qgemv_q8_1_parity` 4/4 pass).
- [x] **L110.A.3**: Wired interleaved 4/8-row tile weight repacking (`repack_q4_tile_4x8` & `compute_qmv_repacked_4x8`) into `crates/flm-quant/src/matmul.rs` and `crates/flm-model/src/loader/layers.rs` (`test_repack_tile_4x8` 2/2 pass).
- [x] **L110.F.1**: Added GPU WGSL `Q4_K` (`4.50 bpw`) 6-bit sub-block scale unpack and `IQ4_NL` (`K_IQ4_NL`) lookup to `crates/flm-ops/shaders/include/qgemv_core.tmpl.wgsl` and `gather_qmm.tmpl.wgsl` (`test_q4_k_and_iq4_nl` 3/3 pass).
- [x] **L110.G.1**: Wired `fused_add_rms_norm` into `crates/flm-model/src/model/record/recorder.rs` and deduplicated WGSL reduction blocks (`check_shader_duplication.py` `8 <= 10` pass).
- [x] **L110.L.1**: Wired automatic `shift_session_context_window` fallback on context overflow in `crates/flm-engine/src/decode/mod.rs` and deduplicated rotary WGSL blocks (`test_rope_context_shift_and_swa_ring` 3/3 pass).
- [x] **L110.O.1**: Fixed tautological `kv_b_proj` counter & per-step GPU decode heap allocations in `crates/flm-engine/tests/test_l110_llama_cpp_ollama_parity_matrix.rs` and `crates/flm-engine/src/state_machine/` (`2/2` pass).
- [x] **L110.O.2**: Replaced local `autarkie.rs` / `nautilus.rs` shims with real `autarkie_derive::Autarkie` proc-macro & `NautilusRandomMutator` / `NautilusRecursionMutator` / `NautilusSpliceMutator` (`crates/flm-fuzz/src/autarkie.rs`, `crates/flm-fuzz/src/nautilus.rs`).

---

## Track L112 — Ensemble & Parallel Split Turns (`L112.A` — `L112.D`)

- [x] **L112.B.1**: Implemented on-disk Jujutsu store branching ($C_0 \to C_A, C_B$), `.jj/scratch/branches/<branch_id>/` spill isolation (`0 B` anonymous RAM), and 3-way algebraic synthesizer (`merge_commit_trees` + `AlgebraicConflictHunk`) in `crates/flm-chat/src/turn/ensemble.rs` and `crates/flm-vcs/src/merge.rs` (`test_ensemble_vcs_isolation_and_3way_synthesis` 4/4 pass).
- [x] **L112.B.2**: Implemented `BranchOverlayVfs` (`Scratch -> C_0` read routing), branch-partitioned `FileAccessLedger` (`(Option<BranchId>, PathBuf)` `expected_sha256`), and hardlink/reflink sub-process verification worktrees in `crates/flm-agent/src/tools/fs/ledger.rs` and `crates/flm-box/src/vfs.rs` (`test_ensemble_branch_overlay_and_ledger` 3/3 pass).
- [x] **L112.C.1**: Implemented single-slot `EnsembleTurnGroup` in `crates/flm-chat/src/turn/tree.rs`, `ChatEvent::Ensemble*` in `crates/flm-chat/src/turn/events.rs`, and parallel branch compare/synthesize/fork actions in `app/lib/src/features/chat/presentation/message_actions_bar.dart` (`test_ensemble_chat_tree_and_events` 4/4 & `message_actions_test.dart` 9/9 pass).
- [x] **L112.D.1**: Implemented `inspect_sibling_branch` `#[llm_tool]` (`summary_and_diff` and `read_file` modes) in `crates/flm-agent/src/tools/ensemble.rs`, `/ensemble` & `/split` commands in `crates/flm-chat/src/commands/slash_commands_ext.rs`, and send-button long-press preset popover in `app/lib/src/features/chat/presentation/chat_composer.dart` (`test_ensemble_sibling_inspect_and_slash` 3/3 pass).
- [x] **L112.A.1**: Wired `MultiBranchDecodeGroup` ($M=K$ lockstep micro-batching & single-prefill shared prefix) into `crates/flm-runtime/src/worker/slice.rs` and `crates/flm-chat/src/turn/ensemble.rs` (`test_ensemble_shared_prefill_and_lockstep_decode` pass).
- [x] **L112.A.2**: Wired suffix-only role injection (`format_ensemble_role_directive_suffix`) into `crates/flm-chat/src/turn/turn_prompt.rs` and heterogeneous-position rejoin into `crates/flm-engine/src/decode/mod.rs` (`test_ensemble_asymmetric_tool_rejoin` pass).

---

## Track L113 — Crate & Module Hierarchy Restructuring, SSOT Consolidation, and Storage Analyzer (`L113.A` — `L113.E`)

- [x] **L113.A.1**: Implemented itemized Rust storage & space analyzer (`ChatApp::inspect_storage_breakdown` & `clean_storage_items`), lossless `FLMZ` (`LZ4`) trajectory compression, orphan blob pruning (`crates/flm-chat/src/storage/storage_analyzer.rs`), and `StorageAnalyzerWorkbench` / `StorageGauge` UI (`app/lib/src/features/project/presentation/storage_analyzer_workbench.dart`) (`test_storage_analyzer_and_cleanup` & `storage_analyzer_workbench_test.dart` 2/2 pass).
- [x] **L113.C.1**: Consolidated `PrefixCompatibilityKey` into `crates/flm-common/src/cache.rs` (`1` single definition across `crates/`) and wired `release_hot_snapshots_for_session` into `TieredSessionState::demote_to_warm` (`crates/flm-runtime/src/tiered_state.rs`) (`test_extract_hot_copy_cow` 6/6 pass).
- [x] **L113.D.1**: Bounded `apply_patch` tool result payloads to a compact hunk-only `EditReceipt` (`<= 4 KiB` JSON) while spilling full before/after file snapshots to `global_workspace_checkpoint_store` in `crates/flm-agent/src/tools/fs/patch.rs` (`test_apply_patch_compact_receipt` 1/1 pass).
- [x] **L113.E.1**: Replaced all 5 hand-rolled `eq_ignore_ascii_case` coercion ladders in `crates/flm-agent/src/prompts/prompts.rs` and `crates/flm-agent/src/prompts/tool_prompts.rs` with `md-tmpl`-generated `FromStr` and unified `SteerMode { Interrupt, AfterCurrentTool, NextTurn }` (`test_introspection_tools` 9/9 pass).
- [x] **L113.E.2**: Introduced `ResolvedModelId` newtype across `crates/flm-agent/src/subagents/subagent.rs`, `crates/flm-agent/src/tools/spawn_subagent.rs`, and `crates/flm-agent/src/tools/introspection.rs`, preserving both requested `SubagentModelTier` and `ResolvedModelId` (`test_introspection_tools` 9/9 pass).
- [x] **L113.E.3**: Enforced zero hand-written `struct Params` / `struct ParamsBuilder` mirrors over `md-tmpl` modules in `scripts/check_naming.py` and `crates/flm-agent/tests/test_tool_prompt_conciseness.rs` (`5/5` pass).
- [x] **L113.E.4**: Restored the hard `<= 1,200`-line ceiling across all repository source and doc files (`python3 scripts/check_file_lengths.py` exits `0`).
- [x] **L113.B.1**: Finished `flm-agent` `<= 950`-line submodule split (`crates/flm-agent/src/tools/python_bridge/mod.rs`, `crates/flm-agent/src/subagents/subagent.rs`, `crates/flm-agent/src/prompts/tool_prompts.rs`).
- [x] **L113.B.2**: Finished `flm-chat` `<= 950`-line submodule split (`crates/flm-chat/src/commands/slash_commands_ext.rs`, `crates/flm-chat/src/turn/turn_exec.rs`).
- [x] **L113.D.2**: Consolidated `NUM_PREROUTER_HEADS_EDGE0_8B` in `crates/flm-model/src/constants.rs`.
- [x] **L113.D.3**: Remote (`flm-serve` / `RemoteBackendService`) & Web Worker (`flm-web` / `app/web/flm_worker.js`) parity for workspace filesystem, script execution, trajectory paging, & `flm-markdown`.

---

## Track L114 — Rust-Owned Context Ledger & Sampling Policy Single-Source-of-Truth (`L114.A` — `L114.E`)

- [x] **L114.A.1**: Deleted fabricated Dart baseline token constants from `app/lib/src/features/composer/models/context_budget.dart` and `app/lib/src/features/nerd_stats/widgets/nerd_stats_panel.dart`, replacing them with tokenizer-measured `ContextLedger` / `ContextCapacity` in `crates/flm-common/src/context_ledger.rs` (`test_context_ledger` 2/2 pass).
- [x] **L114.A.2**: Deleted `DEFAULT_CONTEXT_BUDGET_TOKENS = 8192` and `StatsTracker::set_context_budget` from `crates/flm-chat/src/turn/stats.rs`, feeding `StatsFrame` from `BackendCaps::max_context_length` (`test_context_budget_is_model_derived` 1/1 pass).
- [x] **L114.A.3**: Replaced fabricated per-attachment multimodal token literals in `app/lib/src/core/constants/app_constants.dart` and `app/lib/src/features/chat/widgets/attachment_tray.dart` with `measure_attachment_tokens` in `crates/flm-ffi/src/api/workspace.rs` and `ContextZone::Attachments` (`test_attachment_tokens_are_measured` 1/1 pass).
- [x] **L114.A.4**: Made `resolve_max_context_length` in `crates/flm-runtime/src/backend/mod.rs` fallible (`ContextCapacity::Unavailable` instead of saturating to `u32::MAX`) (`test_context_capacity_conversion` 1/1 pass).
- [x] **L114.B.1**: Added `RenderedPromptDiagnostic` (`crates/flm-runtime/src/worker/prepare.rs`) and `SubmittedSamplingDiagnostic` (`crates/flm-runtime/src/backend/mod.rs`) bridged via `crates/flm-ffi/src/api/diagnostics.rs`.
- [x] **L114.B.2**: Consolidated duplicate sampling structs onto `flm_common::sampling::{SamplerConfig, SamplingOverrides}` and `SamplingPolicy::resolve` in `crates/flm-common/src/sampling.rs` (`test_sampling_policy_resolution` 2/2 pass).
- [x] **L114.B.3**: Carried real sampler `token_id: Option<u32>` on `TokenEvent::Content` / `Reasoning` in `crates/flm-ffi/src/api/embedded_server.rs` (`test_stream_token_ids_are_real` 1/1 pass).
- [x] **L114.C.1**: Converted `ChatTemplate::for_model_type` substring matching into fallible checkpoint-derived `ChatTemplateStyle::resolve` in `crates/flm-tokenizer/src/chat_template.rs` (`test_chat_template_resolution` 3/3 pass).
- [x] **L114.D.1**: Added `app/integration_test/context_and_decode_integrity_test.dart` and `app/test/features/composer/context_and_decode_integrity_widget_test.dart` (`2/2` pass).
- [x] **L114.E.1**: Extended `scripts/check_fabrication.py` with unit tests in `scripts/tests/test_check_fabrication.py` (`4/4` pass, `0` findings).
- [x] **L114.E.2**: Replaced the `"flm_sk_token"` placeholder in `crates/flm-ffi/src/api/embedded_server.rs` with `ConnectionSnippet::Ready` vs `ConnectionSnippet::NeedsApiKey` (`test_connection_snippets_are_honest` 3/3 pass).
- [x] **L114.E.3**: Audited `docs/design/context_and_sampling.md` §25 against the workspace tree.
- [x] **L114.E.4**: Resolved all `check_file_lengths.py` and `check_fabrication.py` failures.
- [x] **L114.A.5**: Added `fn count_tokens` to `flm_agent::InferenceBackend`, eliminated `CharTokenEstimator`, and bridged `ChatApp::inspect_context` over `flm-ffi` (`test_context_inspector_ssot` pass).
- [x] **L114.A.6**: Deleted all remaining `DEFAULT_MAX_CONTEXT_TOKENS` constants across `crates/` and deduplicated `ContextBudgetConfig::from_backend_caps`.

---

## Track L115 — SOTA Gap Closure: Rust-Owned HuggingFace Hub Discovery, True GPU Multimodal Architecture, Shared Rust Voice VAD, Multi-Model Matrix, & Reclaimable-Ceiling RAM Budgeting (`L115.A` — `L115.E`)

- [x] **L115.A.1**: Added `HubSortOrder::CreatedAt` + `BreakoutVelocity` (`compute_breakout_velocity`), `HubSortOrder::Likes`, `HubModalityFilter`, and `DeviceFitSummary` (`ClassADenseResident`, `ClassSStreamedMoe`, `ExceedsBudget`) in `crates/flm-get/src/search.rs` and `crates/flm-get/src/modality.rs` (`test_hub_sort_novelty_stars_and_multimodal_filter` 3/3 pass).
- [x] **L115.A.2**: Exposed HuggingFace Hub discovery across `crates/flm-cli/src/main.rs` (`flm search`), `crates/flm-cli/src/cmd/download.rs`, `app/lib/src/features/model/presentation/hf_browser_download_card.dart`, and `app/lib/src/features/model/providers/hf_browser_download_notifier.dart`.
- [x] **L115.B.1**: Wired GPU embedding assembly (`assemble_prompt_plan_embeddings_gpu`), 4D `IMROPE` positions, and device KV/KDA state synchronization in `crates/flm-engine/src/prefill/mod.rs` (`test_gpu_multimodal_prefill_and_decode_sync` 1/1 pass).
- [x] **L115.B.2**: Implemented full multi-layer `VisionEncoder` (`Qwen2Vl`/`Qwen3Vl` `Conv3d` + windowed ViT + `2×2` `PatchMerger` + `DeepStack`, `SigLip`/`Gemma3`/`Gemma4v`, `SmolVLM2`/`Idefics3`, `Pixtral`, `smart_resize`) in `crates/flm-model/src/modules/vision/mod.rs` (`test_full_vit_siglip_qwen_vl_encoder` 2/2 pass).
- [x] **L115.B.3**: Upgraded `crates/flm-model/src/modules/audio.rs` and `crates/flm-model/src/model/multimodal.rs` with WAV header parsing, `resample_sinc_to_16khz`, `AudioTransformerLayer`, and `AudioSpeechDecoder` (`test_conformer_whisper_audio_and_resampler` 1/1 pass).
- [x] **L115.B.4**: Replaced black-frame video stub with pure-Rust `decode_video_frames_rgb8` (`crates/flm-ops/src/image/decode.rs`), perceptual deduplication, and 3D tubelet packing (`test_video_frame_extraction_and_tubelet_mrope` 2/2 pass).
- [x] **L115.C.1**: Wired GPU `Gemma-4` / `Gemma-3n` Per-Layer Embeddings (`PLE`) + cross-layer `kv_shared_from` and registered `Llama-4`, `Nemotron-H`, `LFM2-MoE`, and `GLM-4.5-MoE` in `crates/flm-model/src/arch/llama/adapter.rs` and `crates/flm-model/src/model/record/recorder.rs` (`test_gemma4_gpu_ple_and_sota_archs` 2/2 pass).
- [x] **L115.C.2**: Implemented zero-copy GGUF v3 checkpoint reader (`GgufMappedStore`) and `ModelfileSpec` in `crates/flm-safetensors/src/gguf.rs`, `crates/flm-cli/src/cmd/create.rs`, and `crates/flm-serve/src/router.rs` (`test_gguf_zero_copy_and_modelfile` 1/1 pass).
- [x] **L115.C.3**: Implemented `CoopMatKernelProvider` in `crates/flm-ops/src/coop_matrix_qmm.rs` (`test_coopmat_prefill_parity` 1/1 pass).
- [x] **L115.C.4**: Mounted shared Rust `POST /v1/audio/transcriptions` and `POST /v1/audio/speech` in `crates/flm-serve/src/router.rs` (`test_audio_transcriptions_and_speech_api` 1/1 pass).
- [x] **L115.D.1**: Implemented deterministic 8-family trending small HuggingFace model conformance & multimodal parity matrix in `crates/flm-engine/tests/test_trending_small_hf_models_multimodal_matrix.rs` (`8/8` pass).
- [x] **L115.D.2**: Implemented live HuggingFace Hub trending small models discovery and stream-transpose smoke harness in `crates/flm-get/tests/test_live_hf_trending_small_autopull_e2e.rs` (`2/2` pass).
- [x] **L115.E.1**: Implemented `ReclaimableMemoryBreakdown` and `MemoryCoexistenceMode` (`MaxPerformance`, `BalancedAuto`, `CoexistFriendly`) in `crates/flm-config/src/memory.rs`, `crates/flm-common/src/sys_mem.rs`, and `crates/flm-common/src/memory_budget.rs` (`test_reclaimable_ceiling_and_coexistence_budget` 2/2 pass).
- [x] **L115.E.2**: Updated `load_memory_config_from_dir` (`crates/flm-engine/src/stream_init.rs`), `mount_local_engine` (`crates/flm-ffi/src/mount.rs`), `ResidencyManager::resize_pool_to_slots` (`crates/flm-stream/src/residency.rs`), `ConfigMemorySectionDto` (`crates/flm-ffi/src/api/config.rs`), and `app/lib/src/features/settings/presentation/memory_budget_card.dart`.

---

## Track L116 — Interactive `flm-box` Shell & IPython-Grade `MontyRepl` Workbench (`L116.A` — `L116.D`)

- [x] **L116.A.1**: Upgraded `MontyReplEngine` (`crates/flm-agent/src/terminal/monty_repl.rs`) and `completion.rs` (`crates/flm-agent/src/terminal/completion.rs`) with IPython introspection (`obj?`, `obj??`, `help(obj)`, `dir()`, `%whos`, `%timeit`, `%history`, `%reset`) (`test_interactive_shell_and_ipython_repl` pass).
- [x] **L116.B.1**: Added structured built-in `man_pages.rs` (`crates/flm-box/src/man_pages.rs`) and stateful POSIX job control `jobs.rs` (`crates/flm-box/src/jobs.rs`: `ShellJobTable`, `fg`, `bg`, `kill`, `jobs`) (`test_interactive_shell_and_ipython_repl` pass).
- [x] **L116.C.1**: Implemented shared Rust context-aware `Tab` completion (`complete_terminal_input`) and semantic syntax highlighting (`highlight_terminal_input` in `crates/flm-agent/src/terminal/completion.rs`) (`test_interactive_shell_and_ipython_repl` 3/3 pass).
- [x] **L116.D.1**: Upgraded `UserTerminalPane` (`app/lib/src/features/terminal/terminal_pane.dart`) and `TerminalCommandBlockCard` (`app/lib/src/features/terminal/widgets/terminal_command_block_card.dart`).

---

## Track L117 — Runtime Seam Closure, Zero-`RssAnon` `.flmprefix` Cold Tiering, $O(M)$ Message Tokenization, GPU Multi-Token Prefill, & Single-Submit Sampling (`L117.A` — `L117.D`)

- [x] **L117.A.0**: Wired `ExecutionAffinity::Backgroundable` across `ShellTool`, `PythonTool`, `HttpRequestTool`, and `WebFetchTool`, connected task-local `with_active_task_log_ring` / `append_to_active_task_log_ring` (`crates/flm-agent/src/inbox/log_ring.rs`), and bounded periodic progress alarms (`crates/flm-agent/tests/test_script_progress_alarm.rs` 3/3 pass).
- [x] **L117.A.1**: Wired `Stdio::piped()` and task-local `stdin` forwarding for `manage_tasks(action="send_input")` in `crates/flm-agent/src/tools/shell.rs` and `crates/flm-agent/src/inbox/inbox_sources.rs`.
- [x] **L117.A.2**: Introduced `pub trait WebViewDriver: Send + Sync` in `crates/flm-agent/src/tools/webview.rs` and wired `WebViewInspectTool`.
- [x] **L117.B.1**: Routed `ColdSpillStore` (`crates/flm-runtime/src/tiered_state/cold_spill.rs`) through 16 KiB-aligned `.flmprefix` `PrefixCache` containers (`test_pressure_end_to_end` pass).
- [x] **L117.B.2**: Wired single-pass $O(M)$ `ChatTemplate::render_into_with_tokenizer` into `compute_message_boundary_indices` (`crates/flm-runtime/src/worker/prepare.rs`).
- [x] **L117.B.3**: Switched `/btw` ephemeral side-question injection (`crates/flm-chat/src/commands/slash_btw_side.rs`) to append `BTW_SYSTEM_DIRECTIVE` after the shared conversation prefix.
- [x] **L117.C.1**: Routed `M > 1` GPU multi-token prefill through `run_gpu_batched_impl` (`crates/flm-engine/src/prefill/gpu_batched/mod.rs`).
- [x] **L117.C.2**: Fused stochastic GPU sampling (`record_inline_gpu_sampling`) into `cmd_primary` and enabled `Class S` single-submit decode (`crates/flm-engine/src/state_machine/record.rs`).
- [x] **L117.D.1**: Added non-dummy multi-layer quantized checkpoint parity gate (`BlockQ4_K`, `BlockIQ4_NL`) in `crates/flm-engine/tests/test_non_dummy_quantized_checkpoint_parity.rs` (`1/1` pass).
- [x] **L117.D.2**: Resolved all unsuppressed `scripts/lint_hygiene.py` findings and added `check_git_conflict_markers` to `scripts/check_docs.py`.

---

## Track L118 — Fail-Loud GPU Prefill Capacity, Universal `StreamMode::SoftMiss` Class S Default, & Engine-Backed Deterministic `flm replay` (`L118.A` — `L118.E`)

- [x] **L118.A.1**: Eliminated silent CPU prefill fallback when `state.ensure_gpu_capacity(model, tokens.len())?` fails on a GPU device (`crates/flm-engine/src/prefill/mod.rs`), wired `execute_gemma4_ple_layer_loop` in `run_gpu_batched_impl` (`crates/flm-engine/src/prefill/gpu_batched/mod.rs`), and derived default `PrefillChunkSize` via `derive_effective_prefill_chunk_size`.
- [x] **L118.B.1**: Unified `StreamOptions::from_execution_policy` and `StreamOptions::from_core_options` (`crates/flm-stream/src/options.rs`) so `ResidencyPolicy::StreamedExperts(_)` defaults to single-submit `StreamMode::SoftMiss` across all targets.
- [x] **L118.C.1**: Replaced synthetic PRNG token XOR/perturbation in `evaluate_turn` (`crates/flm-cli/src/cmd/replay.rs`) with real deterministic `flm_engine` forward execution (`execute_deterministic_model_turn`).
- [x] **L118.D.1**: Implemented the iOS App Store Review Guideline 2.5.2 compliance split (`IosUiVisibilityProfile`, `ScriptRunnerCaps`, `ToolRegistry::is_tool_enabled`, `IgnoredWithSyslog`) in `crates/flm-agent/src/ios_appstore_policy.rs` and `crates/flm-chat/src/scripts/runner.rs`.
- [x] **L118.E.1**: Added §9.3 iOS kernel, XNU Seatbelt, `Jetsam` dirty-page budget, `IosBackgroundSuspensionState`, and `rebase_ios_container_path` in `crates/flm-agent/src/ios_appstore_policy.rs` (`test_ios_appstore_guideline_2_5_2_and_feature_gate` 3/3 pass).

---

## Track L119 — Unified On-Device Fine-Tuning (`ParamFilterMode`), Streamed MoE Sparse-Expert QLoRA & Layer-Streamed `LOMO`, Trajectory Post-Training, & Teacher-Student Distillation (`L119.A` — `L119.B`)

- [x] **L119.A.1**: Extended `DESIGN.md` §1.3 and `docs/design/training_and_quant.md` §1.3 & §9.1–§9.5 with the unified `ParamFilterMode` synthesis.
- [x] **L119.A.2**: Upgraded `StorageAnalyzerWorkbench` (`app/lib/src/features/project/presentation/storage_analyzer_workbench.dart`) with `StorageAnalyzerCategory.jjRepository` and live `modelManagerProvider` model checkpoints.
- [x] **L119.A.3**: Implemented `ModelTrainingStudioSheet` (`app/lib/src/features/model/presentation/model_training_studio_sheet.dart`) and wired `Tune / Distil` into `ModelManagerScreen` and `AdaptersScreen`.
- [x] **L119.B.1**: Implemented unified `ParamFilterMode { AttentionAndRouterLora, SparseActiveExpertLora, LayerStreamedFullParam, AllParameters }` (`crates/flm-train/src/finetune.rs`) and `LoraDelta` / `PagedExpertLoraBank` / `SparseMoeLoraGrads` (`crates/flm-model/src/modules/lora.rs`) (`test_streamed_moe_lora_and_lomo_budget` 3/3 pass).
- [x] **L119.B.2**: Implemented reverse layer-by-layer activation recomputation (`TrainingRetainedArena`, `LomoLayerStreamTrainer`, `SingleLayerWorkingSet`) and `.flm.delta` Copy-on-Write overlay (`crates/flm-train/src/lomo.rs`, `crates/flm-safetensors/src/delta_overlay.rs`) (`test_param_filter_and_finite_diff` 3/3 pass).
- [x] **L119.B.3**: Implemented `TrajectoryDatasetCurator` (`crates/flm-train/src/trajectory_curator.rs`) over `trajectories.redb` extracting loss-masked `SFT` examples and `ORPO`/`DPO` preference pairs (`test_trajectory_post_train_sft_orpo` 3/3 pass).
- [x] **L119.B.4**: Wired `flm distil` (`TeacherTopKPreset`, `run_two_phase_teacher_student_distil`), `flm pretrain` (`PretrainArchPreset`, `run_pretrain_job`), and `plan_training_studio_job` / `start_training_studio_job` across `crates/flm-train/src/student.rs`, `crates/flm-cli/src/cmd/quantize_eval.rs`, and `crates/flm-ffi/src/api/training.rs` (`test_teacher_student_distil_and_pretrain` 2/2 pass).

---

## Track L120 — Unified 3-Tier Speculative Decoding (`PromptLookup`, `MTP`, & `DFlash`/`DSpark`), Co-Designed `Class S` MoE Union Streaming, & Sidecar Distillation (`L120.A` — `L120.G`)

- [x] **L120.A.1**: Implemented neural `DFlash` & `DSpark` block-diffusion sidecar engine (`DFlashArchitecture`, `DFlashConfig`, `DFlashSidecarModule`, `DFlash2DepthwiseConv`, `SharedTargetVocabView`) in `crates/flm-model/src/modules/dflash.rs` and `crates/flm-engine/src/speculative/drafters.rs` (`test_l120_dflash_dspark_mtp_cascade` 7/7 pass).
- [x] **L120.B.1**: Implemented `DSparkMarkovSelector` low-rank bilinear Viterbi selector and `truncate_block_by_confidence` in `crates/flm-model/src/modules/dflash.rs` and `crates/flm-engine/src/speculative/drafters.rs`.
- [x] **L120.C.1**: Wired checkpoint-native `MtpDrafter` and 3-tier `SpeculativeCascade` into `crates/flm-engine/src/speculative/cascade.rs` and `crates/flm-engine/src/speculative/drafters.rs`.
- [x] **L120.D.1**: Implemented batched $M = 1 + N$ MoE expert-union verification (`compute_moe_speculative_union`, `MoeUnionKernelStrategy`, `SpeculativeSlotQuarantine`), `plan_draft_guided_prerouter_prefetch`, `evaluate_confidence_weighted_soft_miss`, `SpeculativeDepthController::adapt_depth_from_streaming_health`, and `rollback_to_accepted_prefix` (`test_l120_class_s_moe_union_and_kda_rollback` 5/5 pass).
- [x] **L120.E.1**: Implemented in-tree `flm train-head --mode dspark|mtp` sidecar distillation (`TrainHeadMode`, `TrainHeadConfig`, `distil_sidecar_head`, `export_sidecar_safetensors`, `discover_companion_sidecars`) across `crates/flm-train/src/dspark_distil.rs`, `crates/flm-cli/src/cmd/quantize_eval.rs`, and `crates/flm-get/src/companion_sidecars.rs` (`test_l120_train_head_dspark_mtp` 3/3 pass).
- [x] **L120.F.1**: Implemented the self-hosted throughput & memory kernel suite (`KvCacheQuantFormat`, `quantize_kv_cache_tile`, `gqa_broadcast_attention_decode`, `gather_qmm_swiglu_fused`, `w4a8_gemv_dot4_packed`, `filter_logits_pre_grammar`, `SpeculativeConstraintFsmState::rollback`) in `crates/flm-ops/src/kernels/self_hosted_suite.rs` and `crates/flm-engine/src/speculative/sampler_grammar_rollback.rs` (`test_l120_self_hosted_kernel_suite` 6/6 pass).
- [x] **L120.G.1–L120.G.3**: Wired `DFlashSidecarModule::from_safetensors`, `verify_speculative_draft_batch_with_class_s_moe_union`, `compile_gather_qmm_swiglu_kernel`, `SamplingWorkspace::sample_token_step_with_pre_grammar`, and `discover_companion_sidecars_for_model`.

---

## Track L124 — Unified Cross-Platform Web Sandbox (`WebSandboxBackend`) (`L124.A` — `L124.B`)

- [x] **L124.A.1**: Implemented `WebSandboxBackend` (`WebSandboxBackendKind`, `WebSandboxSecurityPolicy`, `PlaywrightBrowserBackend`, `EmbeddedDomSandboxBackend`, `LocalWorkspaceWebServer`, `read_workspace_html`) in `crates/flm-agent/src/tools/webview_backend.rs` and wired `WebViewInspectTool` (`crates/flm-agent/src/tools/webview.rs`) (`test_web_sandbox_backend` pass).
- [x] **L124.B.1**: Migrated Flutter Web sandbox bridge (`app/lib/src/features/studio/presentation/webview_iframe_web.dart`, `app/lib/src/features/studio/presentation/webview_sandbox_bridge.dart`) to `package:web` + `dart:js_interop` and wired live `.html`/`.htm` preview in `FilePreviewWorkbench` (`app/lib/src/features/project/presentation/file_preview_workbench.dart`).

---

## Track L125 — Domain 1 Remediation: Flutter Cross-Platform UI, Native MethodChannels, & FFI/Web Worker Bridges (`L125.A` — `L125.E`)

- [x] **L125.A.1**: Wired `FrbBackendService.runModelBenchmark` to `crates/flm-ffi/src/api/benchmark.rs::run_model_benchmark_stream`, implemented `SlashCapableBackendService` and `HubSearchCapableBackendService`, populated OPFS persistence in `WebGpuWorkerBackendService`, enabled `BackendWorkspaceService` on `RemoteBackendService`, and bound `RustMarkdownBridge` (`l125_backend_services_and_trajectory_test.dart` 3/3 pass).
- [x] **L125.B.1**: Connected `UserTerminalPane` to `crates/flm-ffi/src/api/terminal.rs` (`terminal_open`, `terminal_write`, `terminal_resize`, `terminal_poll_events`) and exposed synchronous `#[frb(sync)]` `flm_markdown` FFI bindings (`l125_terminal_ssh_and_keystore_test.dart` 5/5 pass).
- [x] **L125.C.1**: Replaced SHA-256 pseudo-Ed25519 key generation in `SshKeyVaultService` (`app/lib/src/core/services/ssh_key_vault_service.dart`) with RFC 8032 Curve25519 scalar multiplication + OpenSSH PEM encoding, and implemented encrypted `0600` OS vault persistence in `KeystoreSecureTokenStorage` (`app/lib/src/core/services/secure_token_storage.dart`) (`l125_terminal_ssh_and_keystore_test.dart` 6/6 pass).
- [x] **L125.D.1**: Wired `DefaultPlatformDetector` and `FrbChatEventFfi.probeHardware` to `probe_hardware_capabilities` (`crates/flm-ffi/src/api/hardware_probe.rs` & `crates/flm-web/src/probe.rs`), bound `IosLifecycleHandler` GPU drain/checkpoint callbacks, flushed FFI state in `DesktopLifecycleManager.shutdown()`, gated `isDemoMode` behind `kDebugMode`, and implemented `com.ferrislm.app/clipboard` (`l125_d_e_and_l127_c_platform_vad_test.dart` 5/5 pass).
- [x] **L125.E.1**: Removed hardcoded Zurich coordinates, static health metrics, fake UTF-8 file-read OCR, and hardcoded macOS battery literals from `HostDeviceBridgePlugin` across Android, iOS, macOS, Linux, and Windows.

---

## Track L126 — Domain 2 Remediation: Agent Tools, MCP, Terminal Stdin, Subagents, & Python/Box Bridges (`L126.A` — `L126.E`)

- [x] **L126.A.1**: Attached default `HttpTransport` (`DefaultHttpTransport::send`) inside `HttpRequestTool::new()`, replaced `WebSearchTool::with_mock()` with `WebSearchTool::with_default_provider()`, wired `PlaywrightBrowserBackend::navigate` and `WikipediaTool::fetch_json`, and wired `InferenceBackend::{embed, available_models, tokenize}` in `crates/flm-agent/src/tools/python_llm_bridge.rs` (`test_l126_http_search_and_llm_bridge` 3/3 pass).
- [x] **L126.B.1**: Connected `ShellTool`, `TerminalSendInputTool`, and `ManageTasksRequest::SendInput` to a shared live `ChildStdin` pipe (`deliver_stdin_to_active_shell`), fixed `spawn_reactive_inbox_wakeup_watcher`, wired `LazyHeadlessServiceBackend`, inherited parent `ToolRegistry` in `SubagentSupervisor`, and wired `/init`, `/schedule`, and `/verify` in `flm-chat`.
- [x] **L126.C.1**: Removed hardcoded coordinates, raw-image-byte OCR, and zeroed `HealthSummaryDto` from `SystemHostDeviceBridge` (`crates/flm-agent/src/tools/device_host_bridge.rs`) and `MobileIntentRuntimeHandle` (`test_l126_device_bridge_and_intents` 5/5 pass).
- [x] **L126.D.1**: Implemented `CancellationScope` and `CancellationReason` handling in `ManageTasksRequest::Cancel`, bound `KdaLayerRecurrentState` & `HybridKvRecurrentSnapshot` (`crates/flm-agent/src/subagents/subagent_fork.rs`), and wired `IosSecurityScopedVfs` and `applets_agent_sys.rs` (`test_l126_vfs_and_sys_applets` 2/2 pass).
- [x] **L126.E.1**: Connected `/simplify`, `/batch`, `/copy`, `/review`, `/ensemble`, and `/split` to real `SubagentSupervisor` / `InferenceBackend` execution and initialized `McpClientManager` inside `flm-chat::ChatApp` (`test_l126_slash_commands_and_mcp` 2/2 pass).

---

## Track L127 — Domain 3 Remediation: Audio, Voice, Vision, Media, Camera, & Multimodal Pipelines (`L127.A` — `L127.C`)

- [x] **L127.A.1**: Replaced stub `decode_jpeg_into` with full pure-Rust Baseline JPEG, PNG, WebP, GIF, and BMP decoders (`crates/flm-ops/src/image/decode.rs`), implemented `.mp3`/`.ogg`/`.flac`/`.wav` audio and `.mp4`/`.webm`/`.mov` video demuxing/decoding, and loaded full multi-layer `VisionTower` and `AudioTower` weights (`test_l127_image_and_video_decoders` 3/3 pass).
- [x] **L127.B.1**: Replaced sine-wave generator in `POST /v1/audio/speech` with `synthesize_formant_speech_pcm16`, wired `POST /v1/audio/transcriptions` to decode uploaded audio into `PromptPlan` `MediaSlot`s, added `extract_pdf_text_streams`, and wired `TtsReadAloudController` (`test_l127_stt_tts_and_pdf_attachments` 3/3 pass).
- [x] **L127.C.1**: Implemented real-time acoustic RMS/spectral Voice Activity Detection (`AcousticVadDetector`), automatic silence endpointing, and hands-free barge-in (`l125_d_e_and_l127_c_platform_vad_test.dart` 5/5 pass).

---

## Track L128 — Domain 4 Remediation: Inference Engine, Server Endpoints, Hub Downloads, VCS/SSH, & Training Backends (`L128.A` — `L128.C`)

- [x] **L128.A.1**: Wired real model hidden-state pooling (`embed_model_tokens`) in `POST /v1/embeddings` and `POST /api/embed`, enforced canonical workspace path containment (`resolve_contained_workspace_path`) in `/v1/flm/workspace/*`, and implemented incremental per-token SSE streaming and base64 image `MediaSlot` decoding in `/v1/responses` and `/v1/messages` (`test_l128_embeddings_workspace_and_multimodal_serve` 3/3 pass).
- [x] **L128.B.1**: Implemented Git Smart-HTTP packfile negotiation (`HttpsSmartGitFallback`), SSHv2 host-key signature verification (`verify_ssh_host_key_signature`), and `git_fetch`/`git_pull`/`git_push` in `crates/flm-vcs`, ran real per-branch `decode_step` in `HeterogeneousLockstepBatchState`, and streamed `HubClient` downloads directly to storage (`test_l128_vcs_smart_http_ssh_and_stream` 2/2 pass).
- [x] **L128.C.1**: Replaced 256-byte substring truncation in `POST /v1/responses/compact` with `summarize_responses_context_ledger`, and replaced cloned bigram matrices in `crates/flm-train/src/student_playground.rs` with distinct per-projection gradient updates (`test_student_playground_distinct_projections_and_causal_context` pass).

---

## Track L129 — MCP Server & Client Ergonomics, Embedded Python Stdlib, Mobile Serving Config, & `jj` Lineage UI (`L129.A`)

- [x] **L129.A.1**: Added `McpConfig::expose_builtin_tools_as_server`, `McpConfig::upsert_server`/`remove_server`, `ConfigPatch::McpExposeBuiltinToolsAsServer`, `McpServerAdapter` `ConversationId` scope, `flm mcp add`/`remove`, `datetime`/`os.path.relpath`/`os.path.expanduser` in `python_stdlib.rs`, `McpServersConfigCard`, and `jj` lineage badges in `FileHistoryAndInfoPanel`.

---

## Track L130 — Agent Core & Tooling Optimality: Post-Edit Auto-Formatter + LSP Loop, 9-Strategy Fuzzy `edit_file`, `multiedit`, `codesearch`, `plan_enter`/`plan_exit`, `todowrite`/`todoread`, `batch`, Doom-Loop Guard, & `/undo` + `/redo` (`L130.A` — `L130.D`)

- [x] **L130.A.1**: Wired `PostEditPipeline` (`crates/flm-agent/src/post_edit_hook/mod.rs`) into `EditFileTool::execute`, `WriteFileTool::execute`, and `ApplyPatchTool::execute` (`test_post_edit_formatter_and_lsp_diagnostics` pass).
- [x] **L130.B.1**: Implemented the 9-tier fuzzy replacement cascade in `crates/flm-agent/src/tools/fs/edit_file.rs`, `MultiEditTool`, `CodeSearchTool`, and `DoomLoopDetector` (`test_fuzzy_edit_multiedit_and_doom_loop` pass).
- [x] **L130.C.1**: Wired bidirectional `/undo` and `/redo` with `TurnVcsGuard` + `RedoStack` + `TurnDiffSummary` in `crates/flm-chat/src/rewind.rs`, and implemented custom Markdown slash command templates (`crates/flm-chat/src/commands/custom_markdown_commands.rs`) (`test_vcs_undo_redo_and_custom_commands` 2/2 pass).
- [x] **L130.D.1**: Enforced `SessionExecutionMode::PlanReadOnly` (`is_plan_artifact_path`), implemented `plan_enter` / `plan_exit` (`crates/flm-agent/src/tools/plan_mode.rs`), `todowrite` / `todoread` (`crates/flm-agent/src/tools/todo_tool.rs`), and `BatchTool` (`crates/flm-agent/src/tools/batch_tool.rs`) (`test_plan_mode_todo_and_batch_tools` 4/4 pass).

---

## Track L131 — Optimal CLI Interface & Ecosystem Interoperability: Zero-Arg `flm`, `flm attach`, Interactive `flm tui`, `flm acp`, IDE Bridge, `flm pr`/`flm github`, & MCP OAuth PKCE (`L131.A` — `L131.D`)

- [x] **L131.A.1**: Updated `crates/flm-cli/src/main.rs` and `crates/flm-cli/src/cmd/chat.rs` for zero-arg TTY launch, piped `stdin`, `ChatSessionTransport` (`InProcessChatTransport` + `RemoteHttpSseChatTransport`), and `flm attach <url>` (`test_zero_arg_pipe_and_remote_attach` pass).
- [x] **L131.B.1**: Implemented `flm acp` (`crates/flm-cli/src/cmd/acp.rs`), `POST /v1/flm/ide/context` (`crates/flm-serve/src/api/ide_context.rs`), and `flm pr` + `flm github` (`crates/flm-cli/src/cmd/pr_github.rs`) (`test_acp_stdio_ide_and_github_flow` pass).
- [x] **L131.C.1**: Implemented MCP OAuth 2.0 PKCE loopback authentication (`crates/flm-agent/src/mcp/oauth_pkce/mod.rs`), `@mcp:<server>:<uri>` resource resolution, and `/mcp:<server>:<prompt>` expansion (`test_mcp_oauth_pkce_resources_and_prompts` pass).
- [x] **L131.D.1**: Upgraded `execute_tui_dashboard` (`crates/flm-cli/src/cmd/tui_dashboard.rs`), connected `flm workspace diff`/`revert`, `/copy` OSC 52, `flm export`/`flm stats`, and `flm chat --worktree` (`test_tui_loop_workspace_copy_and_stats` 5/5 pass).

---

## Track L132 — Configuration Hierarchy, Provenance, Declarative Agent Profiles, & Pattern-Matched Permission Matrix (`L132.A` — `L132.B`)

- [x] **L132.A.1**: Extended `crates/flm-config/src/loader.rs`, `crates/flm-config/src/schema.rs`, and `crates/flm-cli/src/cmd/config.rs` with `.flm/`, `.claude/`, `.opencode/`, `.cursor/rules/`, `.github/copilot-instructions.md` discovery, `flm config show --provenance`, and `flm config schema` (`test_ecosystem_compat_and_schema` 3/3 pass).
- [x] **L132.B.1**: Added declarative `[agents.<name>]` profiles, pattern-matched `[permissions.<tool>]` glob rules, and `[lsp]` / `[formatters]` sections (`test_agent_profiles_and_glob_permissions` 3/3 pass).

---

## Track L133 — Raw-Mode Terminal Keyboard Engine, Full Shortcut Matrix, & Composer Input UX (`L133.A` — `L133.C`)

- [x] **L133.A.1**: Extended `KeyAction` (`crates/flm-config/src/keybindings_actions.rs`) and `InteractionEngine` (`crates/flm-chat/src/interaction/mod.rs`) with `Ctrl+X` leader chords (`test_key_action_dispatcher` 6/6 pass).
- [x] **L133.B.1**: Connected `InteractiveCliPromptSession` (`crates/flm-cli/src/raw_terminal_io.rs`) to `CrosstermTerminalIo` with bracketed paste, Kitty keyboard disambiguation, `/` and `@` popups, `$EDITOR`, clipboard image paste, and `!shell` (`test_live_terminal_chords_and_popups` pass).
- [x] **L133.C.1**: Upgraded Flutter `ChatComposer` (`app/lib/src/features/composer/presentation/chat_composer.dart`) and `ComposerNotifier` with keyboard navigation, `@` autocomplete popover, `!` shell mode, and `Shift+Tab` mode cycling (`composer_keyboard_and_popups_test.dart` pass).

---

## Track L134 — Three-Tier Progressive Disclosure UX & Mounted Workbench Views (`L134.A` — `L134.B`)

- [x] **L134.A.1**: Implemented the Three-Tier Progressive Disclosure renderer in `crates/flm-chat/src/turn/trajectory_view.rs`, `crates/flm-cli/src/tui_views.rs`, and `crates/flm-cli/src/cmd/tool_stream_renderer.rs` (`test_progressive_disclosure_rendering` pass).
- [x] **L134.B.1**: Mounted `DiffView`, `RecentChangesView`, `ChildFocusView`, `RunTreeSheet`, `CollapsibleSwarmTranscriptCard`, `HistoryAndTimelineScreen`, and `RewindConfirmDialog` into `ChatScreen` (`workbench_progressive_disclosure_test.dart` pass).

---

## Track L135 — Ultimate End-to-End Verification Suite: CLI Shortcuts, Progressive Rendering, OS Integrations, MCP OAuth/Taint, & Flutter Desktop App (`L135.A` — `L135.C`)

- [x] **L135.A.1**: Implemented VT100/ANSI virtual screen-buffer (`crates/flm-testkit/src/vt100_screen_buffer.rs`) and PTY binary suite (`crates/flm-cli/tests/test_vt100_pty_screen_buffer_harness.rs`).
- [x] **L135.B.1**: Implemented OS & MCP integration test suites (`crates/flm-agent/tests/test_os_clipboard_editor_job_and_vcs_flows.rs` and `crates/flm-agent/tests/test_mcp_oauth_pkce_resources_and_prompts.rs`).
- [x] **L135.C.1**: Implemented Flutter progressive-disclosure & desktop FFI integration suite (`app/test/features/chat/flutter_desktop_ffi_and_progressive_disclosure_e2e_test.dart`).

---

## Track L136 — Configurable Cross-Platform Web Sandbox Backends & Custom JS Host API Hooks (`L136.A` — `L136.B`)

- [x] **L136.A.1**: Added `WebSandboxBackendPreference` and `WebSandboxConfig` in `crates/flm-agent/src/tools/webview_js_hooks.rs` & `webview_backend.rs` (`test_web_sandbox_config_and_js_hooks` 3/3 pass).
- [x] **L136.B.1**: Implemented `WebSandboxJsHookSpec`, `WebSandboxHostApiHandler`, `WebSandboxJsHookRegistry`, and `window.flmHost.invoke(apiName, args)` across all 4 backends (`web_sandbox_js_hooks_and_config_test.dart` 3/3 pass).

---

## Track L137 — `llama.cpp` & Ollama Full Source-Level Parity (`L137.A` — `L137.H`)

- [x] **L137.A.1**: Implemented unified `MatmulPlan` & `KernelRegistry::{default_providers, new_for_device, matmul_plan, dispatch_matmul_plan}` (`crates/flm-ops/src/registry.rs`), `CoopMatrixQmmProvider`, `MetalSimdgroupGemmProvider`, and `mmq.tmpl.wgsl` (`test_coop_matrix_qmm` 5/5 pass).
- [x] **L137.A.2**: Added CoopMat FlashAttention (`attention_gqa_coopmat.tmpl.wgsl`), `fused_add_rms_norm`, `GluKind`, `moe_topk_radix_select_cpu`, and `DevicePlacementPlan` (`test_l137_flash_attn_fusions_and_radix_topk` 5/5 pass).
- [x] **L137.B.1**: Wired end-to-end `Q4_K` and `IQ4_NL` support (`WeightScheme::{Q4K, Iq4Nl}`, `GgufQuantProjection`, `qmv_q8_1_tls`, `qgemm_q8_1_parallel`, `vec_dot_q4_k_q8_k`, `vec_dot_iq4_nl_q8_1`) (`test_l137_q4k_iq4nl_and_q8_act_dispatch` 3/3 pass).
- [x] **L137.B.2**: Completed `BlockQ2_K`, `BlockQ3_K`, `BlockQ5_K`, `BlockQ6_K`, `BlockIQ4_XS`, `BlockTQ1_0`, `BlockTQ2_0`, `ImportanceMatrix`, `discover_split_gguf_shards`, and `FitPlan::solve` (`test_l137_kquants_imatrix_and_fit_plan` 4/4 pass).
- [x] **L137.C.1**: Implemented Interleaved Sliding-Window KV Cache (`KvLayout::{Linear, Ring}`, `KvPolicy::SwaFull`, `TwoHorizonSwaCache`) and `GqaKvPrecision::Iq4Nl` (`test_l137_iswa_ring_and_kv_precision` 3/3 pass).
- [x] **L137.C.2**: Implemented DeepSeek-V3.2 / V4 Dynamic Sparse Attention (`DsaSpec`, `IndexerKvCache`, `DsaLightningIndexer`, `dsa_index_score`, `dsa_topk_select`) and `BatchCoalescingWindow` (`test_l137_dsa_lightning_indexer` 3/3 pass).
- [x] **L137.D.1**: Implemented `ExternalModelDrafter`, `StaticNgramCache`, `NgramCascadeDrafter`, `SpeculativeCascadeDrafter`, and `ReasoningBudgetState` (`test_l137_speculative_draft_ngram_and_reasoning_budget` 4/4 pass).
- [x] **L137.E.1**: Unified `SamplingOptions` and `flm_common::SamplingParams` with the 15-stage `SamplerStage` chain, GPU epilogue modes, and `build_chat_and_ollama_logprobs` (`test_l137_sampler_chain_and_logprobs` 6/6 pass).
- [x] **L137.F.1**: Implemented `/v1/rerank`, FIM `/infill`, `/apply-template`, `POST /slots/{id}`, and `GET`/`POST /lora-adapters` (`test_l137_llama_server_routes` 5/5 pass).
- [x] **L137.F.2**: Implemented `/models/{load,unload,sse}`, `/v1/streams/lookup`, `/v1/chat/completions/control`, Ollama `/api/{ps,create,copy,delete}`, and `InferenceRequestLogger` (`test_l137_ollama_and_router_lifecycle` 5/5 pass).
- [x] **L137.G.1**: Expanded `crates/flm-model/src/arch/` with 11 bidirectional Encoder & Reranker adapters (`BidirectionalEncoderModel`), 23 dense/MoE & BitNet adapters (`BitNetArch`), and `RecurrentLayerState` (`KdaRecurrentState`, `Mamba2SsdState`, `Rwkv7State`) (`test_l137_encoders_recurrent_and_arch_families` 5/5 pass).
- [x] **L137.H.1**: Implemented `crates/flm-testkit/src/llama_cpp_oracle.rs` and 7 LibAFL fuzz harnesses in `crates/flm-fuzz/src/l137_llama_cpp_parity_fuzz.rs` (`test_l137_llama_cpp_oracle_and_coherence` 4/4 pass).

---

## Track L138 — Personal Assistant Capabilities: Markdown Memory Vault, Two-Stage `HEARTBEAT.md` & Webhooks, Peripheral Mesh Node Pairing, Persistent CDP Browser, `flm skills`, & Messaging Bot Gateways (`L138.A` — `L138.H`)

- [x] **L138.A.1**: Implemented `SOUL.md`/`USER.md`/`MEMORY.md` + `.flm/memory/*.md` discovery and hybrid Okapi BM25 + dense embedding recall (`test_l138_markdown_memory_and_hybrid_search` 4/4 pass).
- [x] **L138.B.1**: Added `[heartbeat]`, `[webhooks.<id>]`, and `[channels]` schemas, two-stage `HEARTBEAT.md` runner, and `POST /v1/flm/webhooks/{hook_id}` (`test_l138_two_stage_heartbeat` 2/2 pass & `test_l138_inbound_webhooks_and_taint` 3/3 pass).
- [x] **L138.C.1**: Implemented `flm-node://pair` URI generation + `flm node {list, pair, remove}` and Reverse MCP Tunnel (`test_l138_mesh_node_pairing_and_reverse_tunnel` 3/3 pass).
- [x] **L138.D.1**: Upgraded `PlaywrightBrowserBackend` with WebSocket CDP attachment, persistent `--user-data-dir` profiles, and `[e1]`..`[eN]` accessibility refs (`test_l138_persistent_cdp_and_aria_refs` 3/3 pass).
- [x] **L138.E.1**: Extended `SkillMetadata` with `SkillRequirements`, `/skill-doctor`, and `flm skills {list, install, remove, doctor}` (`test_l138_skill_requires_and_vcs_install` 3/3 pass).
- [x] **L138.F.1**: Implemented `TelegramPollingAdapter`, `SlackSocketModeAdapter`, `DiscordGatewayAdapter`, `GenericWebhookChannelAdapter`, `ChannelRouter`, `DebouncedChannelStreamEditor`, and `ChannelApprovalBridge` (`test_l138_channel_adapters_and_approval_buttons` 3/3 pass).
- [x] **L138.G.1–L138.H.3**: Wired `ChannelGatewayRuntime`, `RuntimePersistenceState`, `flm mcp tunnel-connect`, `WebSandboxTomlConfig`, `flm memory`/`flm node`/`flm heartbeat`/`flm channels`, and Settings UI cards (`MemoryVaultCard`, `HeartbeatConfigCard`, `SkillsConfigCard`, `WebSandboxConfigCard`, `ChannelsAndWebhooksCard`).

---

## Track L139 — Comprehensive UI, CLI, FFI, & Backend Stub/Fallback Elimination (`L139.A` — `L139.F`)

- [x] **L139.A.1–L139.A.5**: Wired `FrbBackendFfiBindings`, `ModelTrainingStudioSheet`, `AdaptersScreen`, `RustMarkdownFrbBindings`, `TerminalFrbBindings`, `EmbeddedServerCard`, `StorageAnalyzerWorkbench`, `FlutterHostDeviceBridge.syncNativeTelemetry`, and `TurnControlAndHandoffFfiBridge`.
- [x] **L139.B.1–L139.B.2**: Made `flm inspect`, `flm verify`, and `flm pretrain` fail loudly on missing weights/corpus, and wired `flm serve` and `RuntimeBackend` to the multi-session `flm_runtime::Runtime` scheduler (`test_l139_runtime_backend_multi_session` 1/1 pass).
- [x] **L139.C.1–L139.C.2**: Removed toy dimension caps in `run_finetune_job_controlled`, required real teacher forward hidden states in `train_speculative_head`, tokenized `PretrainCorpus` via BPE, and updated `MultiBranchDecodeGroup::step_lockstep` and `run_model_benchmark` (`test_l139_real_tokenizer_and_checkpoint_training` 3/3 pass).
- [x] **L139.D.1–L139.F.1**: Hardened `McpToolAccessMode::infer_access_mode_with_annotations`, replaced panics in `KernelRegistry` variant compilation with `Result` propagation, modularized 9 near-limit Rust/Dart files below 1,200 lines, and wired the remaining 16 `flm-ffi` endpoints (`remaining_ffi_surface_wiring_test.dart` 5/5 pass).
