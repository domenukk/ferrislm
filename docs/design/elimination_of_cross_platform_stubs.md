# Cross-Platform Stub, Simulator, & Silent-Fallback Elimination Architecture (`Track L125`–`Track L128`)

> **Status:** Normative Specification (`Track L125`–`Track L128`)
> **Related Documents:** [`web_sandbox_and_browser.md`](web_sandbox_and_browser.md), [`engineering_standards.md`](engineering_standards.md), [`terminal_emulator_and_agent_console.md`](terminal_emulator_and_agent_console.md), [`multimodal_tokenizer.md`](multimodal_tokenizer.md), [`serve.md`](serve.md), [`training_and_quant.md`](training_and_quant.md).

---

## 1. Executive Summary & Architectural Invariants

Following the completion of **Track L124** ([`web_sandbox_and_browser.md`](web_sandbox_and_browser.md)), a 4-domain parallel codebase audit across `app/`, `crates/flm-agent/`, `crates/flm-box/`, `crates/flm-chat/`, `crates/flm-cli/`, `crates/flm-ffi/`, `crates/flm-web/`, `crates/flm-model/`, `crates/flm-ops/`, `crates/flm-serve/`, `crates/flm-vcs/`, `crates/flm-get/`, `crates/flm-train/`, `crates/flm-engine/`, and `crates/flm-runtime/` uncovered **59 stubbed, simulated, or platform-incomplete subsystems**.

### 1.1 Core Architectural Invariants

1. **Zero In-Production Simulators or Canned Outputs:** Production code (`FrbBackendService`, `WebGpuWorkerBackendService`, `RemoteBackendService`, `ToolRegistry::with_builtins`, `AgentProfile::assemble`, `flm-serve`, `flm-train`, `flm-ops`, `flm-vcs`, `HostDeviceBridgePlugin`) MUST NEVER return hardcoded demo strings, 440 Hz sine-wave audio, SplitMix64 hash embeddings, SHA-256 pseudo-Ed25519 keys, Zurich coordinates (`47.3769, 8.5417`), or regex-faked DOM/OCR telemetry.
2. **Rust Shared Crates as Single Source of Truth (SSOT):** All heavy lifting — image/audio/video/PDF decoding, STT/TTS/VAD, markdown parsing and syntax highlighting, VCS packfile/SSHv2 transport, model benchmarking, Hugging Face Hub search and device-fit math, slash-command execution, and fine-tuning/distillation — MUST execute in shared Rust crates (`flm-ops`, `flm-model`, `flm-chat`, `flm-vcs`, `flm-train`, `flm-runtime`, `flm-markdown`, `flm-get`) exposed via thin FFI (`flm-ffi`) and Web Worker (`flm-web`) shells.
3. **Fail-Loud Capability & Configuration Errors:** When a hardware peripheral (camera, microphone, GPS, HealthKit/HealthConnect, OS Keychain) or network provider (`WebSearchTool` API key, MCP transport) is unavailable or unconfigured, the subsystem MUST return a strongly-typed `Err` (`ToolError`, `DeviceBridgeError::Unavailable`, `BackendError`, `SshTransportError`, `ImageDecodeError`) and surface an actionable UI state — never silently degrade to volatile XOR memory, unverified SSH host keys, or synthetic fallback data.

```mermaid
flowchart TD
    subgraph Frontends["Thin Frontend Shells (Flutter Desktop/Mobile/Web & CLI)"]
        UI_Native["Flutter Native (Linux / macOS / Windows / Android / iOS)"]
        UI_Web["Flutter Web (dart2js / dart2wasm)"]
        CLI["flm-cli / flm-serve HTTP"]
    end

    subgraph Bridges["Strongly-Typed Bridge Layer"]
        FFI["crates/flm-ffi (Flutter Rust Bridge + Sync C-ABI)"]
        WASM["crates/flm-web (WebGPU Worker + OPFS + Fetch/WebAudio)"]
        NativeCh["Platform Channels (Keychain / CameraX / AVFoundation / Health / Location)"]
    end

    subgraph RustCore["Shared Rust Core Crates (Single Source of Truth)"]
        Chat["flm-chat (ChatApp, Slash Commands, Reactive Inbox, Headless Budget)"]
        Agent["flm-agent (HttpTransport, HttpSearch, PTY/Stdin, SubagentFork, MCP)"]
        BoxVfs["flm-box (OsBoxVfs, BrowserLocalDirVfs, IosSecurityScopedVfs, Applets)"]
        Media["flm-ops + flm-model (JPEG Huffman+IDCT, WebP/GIF/BMP, MP4/WebM, FLAC/MP3/WAV, ViT/AudioTower)"]
        Vcs["flm-vcs (Smart-HTTP git-upload-pack, Verified SSHv2 Ed25519, fetch/pull/push)"]
        Engine["flm-engine + flm-runtime + flm-train (Pooled Embeddings, MultiBranchDecode, QLoRA/LOMO/Distil)"]
    end

    UI_Native --> FFI
    UI_Native --> NativeCh
    UI_Web --> WASM
    CLI --> Chat
    CLI --> Engine
    FFI --> Chat
    FFI --> Agent
    FFI --> Media
    FFI --> Vcs
    FFI --> Engine
    WASM --> Chat
    WASM --> Agent
    WASM --> BoxVfs
    WASM --> Media
    NativeCh --> FFI
```

---

## 2. Domain 1 Architecture: Flutter Cross-Platform UI, Native Plugins, & FFI/Web Worker Bridges (`Track L125`)

### 2.1 Cross-Platform Capability Matrix (Domain 1)

| Subsystem                                  | Desktop (`Linux`/`macOS`/`Windows`)           | Mobile (`Android`/`iOS`)                      | Web (`wasm32`)                        | Target Rust / Native SSOT                           |
| ------------------------------------------ | --------------------------------------------- | --------------------------------------------- | ------------------------------------- | --------------------------------------------------- |
| `runModelBenchmark` (`D1.1`)               | `frb_benchmark.runModelBenchmarkStream`       | `frb_benchmark.runModelBenchmarkStream`       | `WebGpuWorker` kernel benchmark       | `crates/flm-ffi/src/api/benchmark.rs`               |
| `SlashCapableBackendService` (`D1.2`)      | `frb_chat.executeSlashCommand` + runtime JSON | `frb_chat.executeSlashCommand` + runtime JSON | Worker slash + runtime JSON           | `crates/flm-ffi/src/api/chat.rs`                    |
| `HubSearchCapableBackendService` (`D1.13`) | `frb_catalogue.searchHuggingfaceHub`          | `frb_catalogue.searchHuggingfaceHub`          | Worker `HubClient` fetch              | `crates/flm-ffi/src/api/catalogue.rs`               |
| `RustMarkdownBridge` (`D1.12`)             | Sync FFI `flm_parse_markdown_json`            | Sync FFI `flm_parse_markdown_json`            | WASM `flm_parse_markdown_json`        | `crates/flm-ffi/src/api/markdown.rs`                |
| `UserTerminalPane` (`D1.6`)                | `flm-ffi` `terminal_open` / `PtyHostEngine`   | `flm-ffi` `terminal_open` (`flm-box` on iOS)  | `flm-web` `flm-box` WASM shell        | `crates/flm-ffi/src/api/terminal/mod.rs`            |
| `SshKeyVaultService` (`D1.5`)              | `flm-vcs` RFC 8032 Ed25519 + Smart-HTTP/SSHv2 | `flm-vcs` RFC 8032 Ed25519 + Smart-HTTP/SSHv2 | `flm-vcs` Smart-HTTP + WebCrypto      | `crates/flm-vcs/src/ssh_transport/mod.rs`           |
| `KeystoreSecureTokenStorage` (`D1.4`)      | `libsecret` / `SecItem` / `DPAPI`             | `AndroidKeyStore` / iOS `SecItem`             | WebCrypto non-extractable `CryptoKey` | Native Keystore channel + `flm-ffi`                 |
| `WebViewSandboxBridgeWidget` (`D1.14`)     | `WebKitGTK` / `WKWebView` / `WebView2`        | Android `WebView` / iOS `WKWebView`           | `<iframe sandbox srcdoc>`             | `crates/flm-agent/src/tools/webview_backend/mod.rs` |

### 2.2 `FrbBackendService`, `WebGpuWorkerBackendService`, `RemoteBackendService`, & `WorkspaceService` (`L125.A`)

1. **Real FFI Model Benchmark Streaming (`D1.1`, `app/lib/src/core/services/frb_backend_service.dart:267-405`):**
   - Delete the pure-Dart benchmark simulator (`BenchmarkProgress_Warmup(elapsedMs: 1.2)`, `measuredDecodeTps = 88.5`, `prefillTps = measuredDecodeTps * 4.5`, `' tok_$i'`, hardcoded `gpuSaturationPct: 93.5`, and hardcoded `BenchmarkResidencyReceipt`).
   - Delegate `FrbBackendService.runModelBenchmark` directly to `frb_benchmark.runModelBenchmarkStream(modelId: modelId, preset: preset, customPrompt: customPrompt)`. When `!_isInitialized`, throw `StateError('FrbBackendService is not initialized')` instead of returning fabricated metrics.
2. **Universal `SlashCapableBackendService`, `respondToQuestion`, & Runtime Catalogs (`D1.2`, `backend_service.dart:521-712`, `frb_backend_service.dart:259-264`):**
   - Implement `SlashCapableBackendService` on `FrbBackendService`, `RemoteBackendService`, and `WebGpuWorkerBackendService`:
     - `executeSlashCommandOnBackend(convId, cmd)` calls `frb_chat.executeSlashCommand(convId: convId, commandLine: cmd)` on Native, `POST /v1/flm/slash` on Remote, and the WASM slash dispatcher on Web.
     - `listRuntimeToolsJsonOnBackend()`, `listRuntimeSkillsJsonOnBackend()`, `listMcpServersHealthJsonOnBackend()`, `listSubagentPresetsJsonOnBackend()`, and `listContextHooksJsonOnBackend()` query the live Rust `ToolRegistry`, `SkillRegistry`, `McpClientManager`, `SubagentSupervisor`, and `ContextHookRegistry` via `flm-ffi` / `/v1/flm/runtime/*`.
   - Wire `FrbBackendService.respondToQuestion(questionId, answer)` to `frb_chat.respondToUserQuestion(questionId: questionId, answer: answer)` so pending `ask_user_question` tool calls in `flm_chat::ChatApp` unblock immediately.
3. **Universal `HubSearchCapableBackendService` (`D1.13`, `backend_service.dart:725-748`):**
   - Implement `HubSearchCapableBackendService` on `FrbBackendService` (delegating to `frb_catalogue.searchHuggingfaceHub`), `RemoteBackendService` (`GET /v1/flm/hub/search`), and `WebGpuWorkerBackendService` (WASM `HubClient::search`), and remove the silent fallback to `MockBackendService.filterCuratedHubCatalog(request)`.
4. **Web Worker Trajectory Tree, OPFS Persistence, & Script/Markdown/Approval Bridges (`D1.3`, `webgpu_worker_backend_service.dart:837-1179`):**
   - Synchronize `_trajectoryByConversation[conv]` on every `createConversation`, `sendMessage`, `editMessage`, `regenerateMessage`, and branch operation so `loadMessagesPage(conv, beforeIndex: ..., limit: ...)` and `loadMessageFullPayload(conv, nodeId)` return the complete `MessageNodeDto` chain.
   - Persist `_conversations`, `_trajectoryByConversation`, and `_sessionState` to OPFS (`flm_web::opfs`) so browser tab reloads preserve conversation history.
   - Route `runScript(code)` to the WASM Monty Python/Box runner, `renderMarkdownAst(md)` to `RustMarkdownBridge.parse(md)`, `respondToApproval(id, decision)` to the active approval gate channel, and `setForeground(conv)` to the worker scheduler.
5. **Workspace Service Unification (`D1.17`, `workspace_service.dart:271-392, 411-637`, `workspace_service_web.dart:16-68`):**
   - In `resolveWorkspaceService(BackendService backend)`, route `RemoteBackendService` to `BackendWorkspaceService(backend)` (which calls `/v1/flm/workspace/{roots,list_dir,read_file,write_file}`).
   - On Web, back `WorkspaceService` with real OPFS (`navigator.storage.getDirectory()`) + File System Access API (`window.showDirectoryPicker()`) instead of 5 MB `window.localStorage` seeded with 5 fake demo files (`roofline_plot.svg`, `eval_pipeline.py`, etc.).

### 2.3 Native `RustMarkdownBridge` & `UserTerminalPane` FFI Wiring (`L125.B`)

1. **Synchronous FFI `RustMarkdownBridge` on Native Platforms (`D1.12`, `rust_markdown_bridge.dart:5-6, 45-116`, `rust_markdown_bridge_stub.dart:2-8`):**
   - Expose `#[frb(sync)] pub fn parse_markdown_ast_json(markdown: String) -> String`, `#[frb(sync)] pub fn highlight_source_file_json(filename_or_lang: String, code: String) -> String`, and `#[frb(sync)] pub fn extract_reader_markdown_json(url: String, raw_body: String) -> String` in `crates/flm-ffi/src/api/markdown.rs`.
   - Replace `rust_markdown_bridge_stub.dart` on `dart.library.io` with `rust_markdown_bridge_io.dart` calling these synchronous FFI functions, retiring the 740-line Dart regex parser (`_fallbackParseMarkdown` / `_fallbackHighlightFile`).
2. **Real PTY & `flm-box` Terminal Execution in `UserTerminalPane` (`D1.6`, `terminal_pane.dart:214-256`, `terminal_workspace_command_runner.dart:189-457`):**
   - Wire `UserTerminalPane._submitLine` and `TerminalWorkspaceCommandRunner` to `crates/flm-ffi/src/api/terminal/mod.rs` (`terminal_open`, `terminal_write`, `terminal_resize`, `terminal_poll_events`, `terminal_signal_interrupt`), executing commands in the live `PtyHostEngine` (Desktop/Android) or `flm-box` virtual shell (iOS/Web) and retiring all hardcoded string switches (`@ qpvuntsm dev@example.com`, `Exit 0 (18ms)`).

### 2.4 Cryptographic `SshKeyVaultService` & Native OS Keystore (`L125.C`)

1. **Real RFC 8032 Ed25519 Keygen & FFI `JjWorkspaceEngine::clone` (`D1.5`, `ssh_key_vault_service.dart:493-643, 706-713`):**
   - Replace the SHA-256 hash pseudo-keygen in `SshKeyVaultService.generateEd25519Keypair` with an FFI call to `flm_vcs::ssh::generate_ed25519_keypair(label)` (using `ed25519_dalek::SigningKey` Curve25519 scalar multiplication `pub = [s]B` and RFC 4253 / OpenSSH `openssh-key-v1` formatting).
   - Replace the 6-file in-memory simulator in `SshKeyVaultService.executeInAppGitOrJjClone` with an FFI call to `flm_vcs::JjWorkspaceEngine::clone` (performing real SSHv2 / Smart-HTTP Git packfile transport into the target workspace directory) and persist private keys in `KeystoreSecureTokenStorage` instead of XORing with `'flm-vault-mask:$keyId'`.
2. **Native OS Keychain / Keystore Channel (`D1.4`, `secure_token_storage.dart:118-249`, `app/pubspec.yaml:10-21`):**
   - Register the keystore `MethodChannel` natively on Android (`AndroidKeyStore` AES-256-GCM + `SharedPreferences`), iOS and macOS (`Security.framework` `SecItemAdd` / `SecItemCopyMatching` / `SecItemDelete` with `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`), Linux (`libsecret-1` / AES-256-GCM machine-key sealed file), and Windows (`CryptProtectData` DPAPI), and set `allowTestMemoryFallback = false` in production builds.

### 2.5 Hardware Probe, iOS/Desktop Lifecycle, File Picker, Share Sheet, Clipboard, & Native WebView (`L125.D`)

1. **Real Hardware Probe & Lifecycle Callbacks (`D1.11`, `D1.16`, `D1.20`, `D1.23`, `D1.24`):**
   - Wire `DefaultPlatformDetector.checkVulkanSupport()`, `getDeviceMemoryBytes()`, and `getDeviceInfo()` (`platform_detector.dart:137-187`) and `FrbChatEventFfi.probeHardware()` (`frb_chat_event_ffi_io.dart:160-186`) to `crates/flm-ffi/src/api/hardware_probe.rs::probe_hardware` (and `crates/flm-web/src/probe.rs` on Web) so `IosLifecycleHandler.assessMemory()` measures real physical RAM against the 6 GB iOS ceiling instead of hardcoded `17179869184` (16 GB).
   - In `app/lib/main.dart:291-296`, bind `iosHandler.attachLifecycleListener` to real FFI callbacks (`onFinishToken`, `onCheckpoint`, `onStopGpu`, `onResumeGpu`) that halt in-flight GPU submissions and checkpoint the session before iOS suspends the process; in `DesktopLifecycleManager.shutdown()` (`desktop_lifecycle.dart:135-145`), flush active FFI sessions and stop the embedded server instead of `Future.delayed(10ms)`.
   - Gate `isDemoMode` (`main.dart:298-300`, `settings_provider.dart:102`) behind `kDebugMode` so production builds never fall back to `MockBackendService`.
2. **Native File Picker, Content-Provider Share Sheet, Clipboard Image, & Native WebView (`D1.14`, `D1.15`, `D1.21`, `D1.22`):**
   - Delegate `_IoFilePickerService.pickFiles` (`file_picker_io.dart:4-12`) to `FilePicker.platform.pickFiles(allowMultiple: true, withData: true)`.
   - In `forward_to_editor_panel.dart:237-250`, replace the clipboard copy stub in `_shareViaContentProvider` with a native share-sheet / `FileProvider` `ACTION_SEND` invocation (`com.ferrislm.app/host_device_bridge` `share_file`).
   - Implement `com.ferrislm.app/clipboard` `getClipboardImage` across macOS (`NSPasteboard`), Linux (`GtkClipboard` / `wl-paste` / `xclip`), Windows (`GetClipboardData`), Android (`ClipboardManager`), iOS (`UIPasteboard.general.image`), and Web (`navigator.clipboard.read()`).
   - In `WebViewSandboxBridgeWidget` (`webview_sandbox_bridge.dart:614-755`), remove the regex-faked `RuntimeErrorObservationEvent` (`sourceLine: 12`) and hardcoded button bounding boxes (`x: 16.0, y: idx * 56.0 + 32.0`), emitting only real events from `kObserverShimJs` / `WebSandboxBackend`.

### 2.6 Native `HostDeviceBridgePlugin` Overhaul on Android, iOS, macOS, Linux, & Windows (`L125.E`)

1. **Android (`D1.7`, `app/android/app/src/main/kotlin/com/ferrislm/app/bridge/HostDeviceBridgePlugin.kt:251-330, 534-566, 637-681`):**
   - Remove the `?: 47.3769` / `?: 8.5417` Zurich fallback and hardcoded `"Zurich"` / `"Switzerland"` strings in `handleDeviceLocation`; use Android `Geocoder` when a real `Location` fix is present and return `result.error("LOCATION_UNAVAILABLE", ...)` when no fix is available; query `AudioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)` for `headphones_connected`.
   - Replace `f.readText(Charsets.UTF_8)` in `handleMediaOcr` with real image decoding + text extraction, query real step/workout sensor state or return `"HEALTH_CONNECT_UNAVAILABLE"` in `handleHealthSummary` instead of hardcoded `8200` steps / `7.8`h sleep / `60` bpm, and use `CameraX` / `MediaRecorder` in `handleDeviceCaptureMedia` instead of capturing `window.decorView`.
2. **iOS (`D1.8`, `app/ios/Runner/HostDeviceBridgePlugin.swift:29-34, 167-177, 290-308, 366-376, 419-451, 480-495`):**
   - Call `locationManager.requestWhenInUseAuthorization()` + `locationManager.requestLocation()` and `CLGeocoder().reverseGeocodeLocation`, returning a `FlutterError(code: "LOCATION_UNAVAILABLE", ...)` when `lastKnownLocation` is `nil` instead of `CLLocation(latitude: 47.3769, longitude: 8.5417)` / `"Zurich"`.
   - Execute real `HKStatisticsQuery` on `healthStore` in `handleHealthSummary` (or return `FlutterError(code: "HEALTHKIT_UNAVAILABLE", ...)` instead of hardcoded `7500` steps / `7.5`h sleep / `64` bpm), query `MetricKit` `MXMetricManager` in `getHistoricalExitReasons`, and use `AVCaptureSession` / `AVAudioRecorder` in `handleDeviceCaptureMedia`.
3. **macOS, Linux, & Windows (`D1.9`, `D1.10`, `app/macos/Runner/HostDeviceBridgePlugin.swift`, `app/linux/runner/my_application.cc`, `app/windows/runner/flutter_window.cpp`):**
   - Query `IOPSCopyPowerSourcesInfo()` for real macOS battery percentage and charging state (instead of hardcoded `100%` / `true`), return `FlutterError(code: "LOCATION_UNAVAILABLE", ...)` when `CLLocationManager` has no fix (instead of Zurich), and register desktop `MethodChannel` handlers on Linux (`my_application.cc`) and Windows (`flutter_window.cpp`).

---

## 3. Domain 2 Architecture: Agent Tools, MCP, Terminal/PTY, Subagents, & Python/Box Bridges (`Track L126`)

### 3.1 Network Tools (`HttpRequestTool`, `WebSearchTool`, `WikipediaTool`, `PlaywrightBrowserBackend`) & Python `llm.*` Bridge (`L126.A` — Completed)

1. **`DefaultHttpTransport` in `HttpRequestTool::new()` (`D2.1`, `crates/flm-agent/src/tools/http/request/mod.rs`, `crates/flm-agent/src/tools/http/request/transport.rs`):**
   - `HttpRequestTool::new()` attaches `DefaultHttpTransport::send`, executing real HTTP/1.1 TCP/TLS requests with pre-connect DNS + SSRF private-IP validation, real `serde_json::from_str::<MemoryValue>` parsing for `ResponseFormat::Json` (failing loudly on invalid JSON instead of returning `{"ok": true}`), `ReaderModeExtractor` HTML-to-Markdown conversion for `ResponseFormat::MarkdownReader`, and path-contained disk writes for `ResponseFormat::SaveToFile`.
   - `WebViewInspectTool` (`webview_tail.rs:49-61`) reads `text_body`, and `PlaywrightBrowserBackend::navigate` (`webview_backend.rs:825-850`) invokes `Self::dump_headless_dom` for external HTTP/HTTPS URLs.
2. **`WebSearchTool::with_default_provider()` & `WikipediaTool` (`D2.2`, `D2.10`, `registry_builtins.rs:445-453`, `prompts/profile.rs:496-497`, `wikipedia.rs:370-448`):**
   - Registered `WebSearchTool::with_default_provider()` (`HttpSearchProvider` backed by `FLM_WEB_SEARCH_ENDPOINT` + MediaWiki Action API v2 JSON fallback) in `ToolRegistry::with_builtins` and `AgentProfile::assemble`.
3. **`InferenceBackend::embed`, `available_models`, & `tokenize` in `python_llm_bridge.rs` (`D2.3`, `backend.rs:436-495`, `python_llm_bridge.rs:114-407`):**
   - Wired `llm.embed()`, `llm.models()`, and `compute_session_prefix_reused_tokens` to `InferenceBackend::{embed, available_models, tokenize}` with zero `BpeTokenizer::dummy()` calls.

### 3.2 Interactive PTY/ChildStdin, Reactive Wakeup Watcher, & Headless Background Worker (`L126.B` — Completed)

1. **Shared Live `ChildStdin` Pipe (`D2.4`, `shell.rs:19-61, 590, 868-969`, `terminal/sink.rs:257-260, 857-860`, `schedule/tool/mod.rs:341-410`):**
   - `ShellTool` spawns child processes with `Stdio::piped()` stdin and registers an `mpsc::unbounded_channel<String>()` forwarder in `ActiveShellStdinRegistry` + `AsyncToolRuntime::register_stdin_sender` so both `ManageTasksRequest::SendInput` and `TerminalSendInputTool` write directly to the live child `ChildStdin`.
2. **Reactive `AgentInbox` Wakeup Single-Dispatch Fix (`D2.6`, `crates/flm-chat/src/app/app_queue.rs:16-87`):**
   - Extended `spawn_reactive_inbox_wakeup_watcher` to poll while `app.has_active_background_tasks(&conv_id)` is active (`180_000` ticks = 1 hour) and fixed the double-send bug so `app.queue_message` is called strictly when `app.is_turn_active(&conv_id).await` is `true`, and `app.send` strictly when idle.
3. **`LazyHeadlessServiceBackend` Engine Delegation (`D2.5`, `background_service_budget.rs:627-687`, `background_service_budget_tail.rs:207-240`):**
   - Wired `HeadlessBackgroundWorker::open_with_backend` to a live `Arc<dyn InferenceBackend>` delegate and recorded generated `AgentWakeupPrompt` stream completions into the conversation queue and `AgentInbox`.

### 3.3 Device Host Bridge, `SubagentFork` KV/KDA Buffers, `ManageTasksTool` Cascade, `flm-box` VFS, Slash Subagents, & `McpClientManager` (`L126.C`–`L126.E`)

1. **`SystemHostDeviceBridge` & `MobileIntentRuntimeHandle` Cleanup (`D2.8`, `crates/flm-agent/src/tools/device_host_bridge.rs:188-548`, `device_intents_tail.rs:8-25, 452-622`):**
   - Remove the hardcoded Zurich fallback (`47.3769, 8.5417`) in `SystemHostDeviceBridge::query_location_and_motion` (`device_host_bridge.rs:413-425`), returning `Err(DeviceBridgeError::Unavailable("location provider not attached"))` when `guard.location` is `None`.
   - Replace `String::from_utf8_lossy(&bytes)` in `extract_ocr_text` (`:440-467`) with real image decoding (`flm_ops::image::decode_image_rgb8_into`) + glyph/text region extraction or `DeviceBridgeError::Unavailable`.
   - Wire `launch_external_intent` on Linux/macOS/Windows to spawn `xdg-open` / `open` / `cmd /C start` when external intent execution is permitted, and remove the hardcoded `com.google.android.apps.maps` and `com.termux` packages from `MobileIntentRuntimeHandle::new` (`device_intents_tail.rs:8-22`).
2. **`ManageTasksTool` Cascading Cancellation & `"await_tasks"` (`D2.9`, `crates/flm-agent/src/tools/schedule/tool/mod.rs:409-424`, `schedule/manage.rs:314-322`):**
   - Add `"await_tasks"` to `ManageTasksRequest::ACTION_NAMES` (`schedule/manage.rs:314-322`), pass `cascade` (`CancellationScope`) and `reason` (`CancellationReason`) into `AsyncToolRuntime::cancel_task_with_scope`, and push matching `InboxEntry` wakeups when registered `EventSubscriptionSpec` triggers fire.
3. **`SubagentFork` Real KV/KDA State Snapshot (`D2.11`, `crates/flm-agent/src/subagents/subagent_fork.rs:119-163`):**
   - Bind `KdaLayerRecurrentState` and `HybridKvRecurrentSnapshot` to real quantized Q4 KDA recurrent state tensors and `RadixKvCache` block hashes from the parent session instead of synthetic `*q = (*q * 0.995) + drive * layer_scale * (idx_f32 + 1.0)` decay arithmetic.
4. **`flm-box` VFS (`BrowserLocalDirVfs`, `IosSecurityScopedVfs`) & System Applets (`D2.12`, `crates/flm-box/src/vfs_backends.rs:477-801`, `applets_agent_sys.rs:37-235`):**
   - Wire `IosSecurityScopedVfs` to `std::fs` rooted at the resolved bookmark directory when the path exists on disk, and wire `applet_free`, `applet_uptime`, `applet_df`, and `applet_lsof` in `applets_agent_sys.rs` to read real `/proc/meminfo`, `/proc/uptime`, and filesystem stat metrics on Linux/macOS before falling back to VFS accounting on `wasm32`.
5. **`flm-chat` Multi-Subagent Slash Commands (`/simplify`, `/batch`, `/review`, `/ensemble`, `/split`, `/copy`) & `McpClientManager` (`D2.13`, `D2.14`, `slash_commands_ext.rs`, `slash_commands_tail.rs`, `slash_commands_ext_tail.rs`, `mcp/manager.rs`, `mcp/server.rs`):**
   - Wire `/simplify` (`slash_commands_ext.rs:467-499`), `/batch` (`:15-40`), `/review` (`slash_commands_tail.rs:6-28`), and `/ensemble` + `/split` (`slash_commands_ext_tail.rs:343-377`) to read real workspace files, invoke the active `InferenceBackend` / `SubagentSupervisor` across the role/branch prompts, and record real branch outputs; wire `/copy` (`:73-102`) to write to the system clipboard helper (`wl-copy`/`xclip`/`pbcopy`/`clip`) in addition to returning the copied payload.
   - Initialize `McpClientManager` inside `flm-chat::ChatApp` (`mcp/manager.rs`), add a configurable per-call `tokio::time::timeout` in `McpServerConnection::call_tool` (`mcp/server.rs:195-217`), and add an HTTP POST/SSE JSON-RPC MCP transport for `wasm32` / remote MCP servers.

---

## 4. Domain 3 Architecture: Audio, Voice, Vision, Media, Camera, & Multimodal Pipelines (`Track L127`)

### 4.1 Pure-Rust Image, Video, Audio, & Multimodal Tower Pipeline (`L127.A` — Completed)

1. **Image Decoders (`D3.4`, `D3.5`, `crates/flm-ops/src/image/decode.rs`):**
   - Full-resolution Baseline JPEG decoder (`DHT` canonical Huffman LUT, `DQT` 8x8 dequantization, `SOF0` arbitrary dimensions, `SOS` bit-unstuffing, zigzag reordering, separable 2D 8x8 `IDCT`, and BT.601 YCbCr-to-RGB), plus `BMP`, `GIF` (LZW), and `WebP` (`VP8L`/`VP8`) decoders, with `decode_raw_rgb8_into` removed from `decode_image_rgb8_into` so corrupt/unknown formats return `Err(Error::Header(...))`.
2. **Video Container Demuxing (`D3.6`, `crates/flm-ops/src/image/decode.rs:560-941`):**
   - ISO-BMFF (`MP4`/`MOV` `ftyp`/`moov`/`mdat`/`stbl`) and Matroska/EBML (`WebM`/`MKV` `Segment` $\to$ `Cluster` $\to$ `SimpleBlock`) demuxers extracting and decoding video keyframes.
3. **Compressed Audio Decoding & Full `VisionTower`/`AudioTower` Weight Loading (`D3.7`, `D3.8`, `D3.9`, `crates/flm-model/src/modules/audio/mod.rs`, `loader/multimodal_loader/mod.rs:72-639`):**
   - Pure-Rust `WAV` (8/16/24/32-bit PCM & 32/64-bit IEEE float), `FLAC` (Constant/Verbatim/Fixed/LPC subframes + Rice residuals), `OGG`, and `MP3` decoding to 16 kHz mono `f32`, plus multi-layer `VisionTower::forward_cpu` and `AudioTower::forward_cpu` loaded with full checkpoint dimensions.

### 4.2 Neural STT/TTS Server & Local Pipelines, PDF Extraction, Acoustic VAD, & Native Voice/Camera (`L127.B` & `L127.C`)

1. **Server TTS `POST /v1/audio/speech` & STT `POST /v1/audio/transcriptions` (`D3.2`, `D3.3`, `crates/flm-serve/src/router.rs:304-351, 383-439`):**
   - Replace the 440 Hz sine-wave generator in `POST /v1/audio/speech` with multi-formant phoneme-prosody synthesis (`synthesize_formant_speech_pcm16(input, voice, speed)` synthesizing distinct `(F1, F2, F3)` vowel/consonant formant trajectories, pitch contours, and voiced/unvoiced excitation per grapheme).
   - Replace the prompt-echo stub in `POST /v1/audio/transcriptions` with real audio decoding (`flm_model::modules::audio::decode_audio_to_16khz_mono_f32` over JSON or `multipart/form-data` audio bytes), acoustic feature extraction, and `state.backend.generate_stream_with_plan` (`MediaSlot` audio) transcription.
2. **Pure-Rust PDF Text Extraction & `.mp4`/`.webm` Video MIME Classification (`D3.6`, `D3.13`, `crates/flm-chat/src/storage/attachments/mod.rs:209-210`, `attachments_tail.rs:213-241`):**
   - Classify `.mp4` as `video/mp4` and `.webm` as `video/webm` in `attachments.rs:209-210`.
   - Implement `extract_pdf_text_streams(bytes: &[u8])` in `attachments_tail.rs:213-241` parsing PDF `BT ... ET` text blocks (`(...) Tj`, `[...] TJ`, octal/hex escapes, and `/FlateDecode` zlib-compressed content streams) so `application/pdf` attachments never fall through to raw `String::from_utf8_lossy` binary garbage.
3. **Cross-Platform Voice Dictation, Acoustic VAD & Hands-Free Barge-In, `TtsReadAloudController`, & Native `camera_capture` (`D3.10`, `D3.11`, `D3.12`, `D3.14`):**
   - Remove the 44-byte empty WAV fallback in `composer_provider.dart:552-565` and the hardcoded `"User dictated text"` in `audio_service.dart:18-23`.
   - Implement an acoustic energy/zero-crossing Voice Activity Detector (`AcousticVadDetector` in `voice_dictation_io.dart` / `chat_composer.dart`) that computes per-frame RMS dBFS and triggers automatic speech-end endpointing after configurable silence (`endpointSilenceMs: 900`) as well as hands-free barge-in (automatically calling `ttsController.stop()` and `cancelActiveTurn()` when voice energy exceeds the speech threshold during assistant playback).
   - Wire `TtsReadAloudController` (`tts_player_bar.dart:16-52`) to invoke `com.ferrislm.app/flutter_tts` (`speak`/`stop`/`pause`) and Web `window.speechSynthesis`.
   - Register `com.ferrislm.app/voice_dictation` and `com.ferrislm.app/camera_capture` in iOS `AppDelegate.swift` and Android `MainActivity.kt`, and add a configurable duration + live `<video>` preview in `attachment_file_picker_web.dart`.

---

## 5. Domain 4 Architecture: Inference Engine, Server Endpoints, Hub Downloads, VCS/SSH, & Training Backends (`Track L128`)

### 5.1 `flm-serve` Hidden-State Embeddings, Workspace Containment, Multimodal `PromptPlan`, & Incremental SSE (`L128.A` — Completed)

1. **Model Hidden-State Embeddings (`D4.1`, `D4.2`, `crates/flm-serve/src/backend.rs:135-256`, `api/embeddings.rs:124-137`, `api/ollama/tags.rs:424-456`):**
   - `InferenceBackend::embed` (`embed_model_tokens`) dequantizes token embeddings (`model.word_embeddings.dequant_row`), applies `model.norm.forward_inplace` (`RmsNorm`), mean-pools across tokens, and L2-normalizes (`||v||_2 = 1.0`).
2. **Canonical Workspace Path Containment & Non-Truncating Writes (`D4.3`, `crates/flm-serve/src/api/flm.rs:136-331`):**
   - `resolve_contained_workspace_path` blocks `..` (`Component::ParentDir`), external absolute paths, and escaping symlinks with `403 Forbidden`/`400 Bad Request`, and `handle_workspace_write_file` rejects `content: None` with `400 Bad Request`.
3. **Multimodal `PromptPlan` Preservation & Incremental SSE Streaming (`D4.8`, `D4.9`, `crates/flm-cli/src/cmd/serve/mod.rs`, `api/anthropic.rs:548-946`, `api/responses.rs:625-998`):**
   - `EngineBackend::generate_stream_with_plan` forwards `PromptPlan` (`MediaSlot`s) to `engine.generator_with_plan`, Anthropic base64 images decode into `MediaSlot`s, and `/v1/responses` + `/v1/messages` stream per-token SSE frames over `mpsc::channel`.

### 5.2 `flm-vcs` Smart-HTTP & Host-Key-Verified SSHv2 Transport, Engine Lockstep/Gemma-4 Decode, Streaming Hub Client, & Checkpoint-Backed Training (`L128.B`–`L128.E`)

1. **Git Smart-HTTP Packfile Negotiation, SSHv2 `_host_sig` Verification, & `fetch`/`pull`/`push` (`D4.10`, `crates/flm-vcs/src/git_compat.rs:825-867`, `ssh.rs:752-770`, `ssh_transport/mod.rs`):**
   - In `ssh_transport.rs`, parse the server's `ssh-ed25519` public key from `_k_s` and the `ssh-ed25519` signature blob from `_host_sig`, and verify the Ed25519 signature over the SHA-256 exchange hash `H` (`verify_ed25519_host_signature(&_k_s, &exchange_hash_h, &_host_sig)?`) before sending userauth credentials.
   - In `HttpsSmartGitFallback` (`ssh.rs:752-770`) and `git_compat.rs:825-885`, implement Git Smart-HTTP `GET <url>/info/refs?service=git-upload-pack` pkt-line ref advertisement parsing and `POST <url>/git-upload-pack` (`want`/`done` + `PACK` stream ingestion), implement `fetch`, `pull`, and `push` (`git-receive-pack`) on `JjWorkspaceEngine`, and remove all fallback paths that write a synthetic `README.md` on network/protocol failure.
2. **`MultiBranchDecodeGroup`, `decode_step_heterogeneous_lockstep`, `gemma4_ext` GPU Decode, & `run_model_benchmark` (`D4.11`, `D4.12`, `crates/flm-runtime/src/worker/branch_group.rs:154-200`, `crates/flm-engine/src/decode/mod.rs:166-265`, `crates/flm-engine/src/state_machine/machine.rs:235-237`, `crates/flm-runtime/src/benchmark.rs:631-712`):**
   - Preserve prefilled KDA recurrent state in `MultiBranchDecodeGroup` (`branch_group.rs:154-200`) and step each branch with real `flm_engine::decode_step`.
   - Remove the `(pos * freq).sin() * 1e-3` logit perturbation and `(layer_idx*13 + token*7 + pos*3)` hash routing in `decode_step_heterogeneous_lockstep` (`decode/mod.rs:166-265`).
   - Enable GPU decode for `model.gemma4_ext.is_some()` in `DecodeStepStateMachine::begin` (`machine.rs:235-237`).
   - Propagate `backend.generate_stream` errors in `run_model_benchmark` (`benchmark.rs:631-712`), deleting the 64-iteration `f64::mul_add` fallback loop.
3. **Incremental OPFS/Disk Chunk Streaming in `HubClient` (`D4.13`, `crates/flm-get/src/client/mod.rs:600-645`):**
   - Stream HTTP response chunks directly to `storage.append_chunk` + incremental `Sha256` state in `HubClient::download_repo_to_storage` without accumulating whole-file `buffered_chunks: Vec<Vec<u8>>` in RAM.
4. **Checkpoint-Backed `flm finetune`, `flm train-head`, & `flm distil` (`D4.5`, `D4.6`, `D4.7`, `crates/flm-train/src/finetune/finetune_tail/mod.rs:66-128`, `dspark_distil.rs:324-397`, `distil.rs:603-630, 991-1126`, `student_playground.rs:270-348`):**
   - In `finetune/finetune_tail/mod.rs:66-128`, load real base model dimensions/tensors from the checkpoint directory and parse/tokenize training examples from `dataset_jsonl_path` (retiring the hardcoded `[1, 2, 3, 4] -> [5, 6, 7, 8]` `TinyCpuTrainer` loop).
   - In `dspark_distil.rs:324-397` (`build_cached_blocks_and_frozen_vocab`), load real `embed_tokens` / `lm_head` weights and target layer activations from `target_model_dir` when present on disk.
   - In `distil.rs:603-630, 991-1126` and `student_playground.rs:270-348`, evaluate sequence-context teacher logits across the full token prefix (`forward_sequence_logits(&prefix_tokens)`) and train distinct `attn_proj`, `gate_proj`, `up_proj`, and `down_proj` student parameters per layer instead of cloning a single bigram matrix 4 times.

---

## 6. Verification Matrix & Anti-Fallback CI Gates

| Track                 | Primary Verification Test Suite                                                                                                                    | Key Invariants Asserted                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **L125** (`Domain 1`) | `app/test/services/l125_backend_services_and_trajectory_test.dart`                                                                                 | `WebGpuWorkerBackendService.loadMessagesPage` returns real trajectory nodes; `RemoteBackendService` resolves `BackendWorkspaceService`; `FrbBackendService` implements `SlashCapableBackendService` & `HubSearchCapableBackendService`; `SshKeyVaultService` generates valid RFC 8032 Ed25519 keys; `UserTerminalPane` routes to FFI terminal; `HostDeviceBridgePlugin` has zero hardcoded Zurich/health constants.                                             |
| **L126** (`Domain 2`) | `crates/flm-agent/tests/test_l126_http_search_and_llm_bridge.rs`, `crates/flm-chat/tests/test_l126_wakeup_stdin_and_slash_commands.rs`             | `HttpRequestTool::new()` executes real TCP HTTP requests (`Text`, `Json`, `MarkdownReader`, `SaveToFile`); `WebSearchTool` uses `HttpSearchProvider`; `python_llm_bridge` has zero `BpeTokenizer::dummy()` calls; `ShellTool` + `ManageTasksTool::SendInput` pipes live stdin to child processes; `spawn_reactive_inbox_wakeup_watcher` dispatches idle wakeups once; `applet_timeout` enforces deadlines (`124`).                                              |
| **L127** (`Domain 3`) | `crates/flm-ops/tests/test_l127_image_and_video_decoders.rs`, `crates/flm-serve/src/router.rs`                                                     | Baseline JPEG Huffman + 8x8 IDCT decodes `> 64x64` images accurately; BMP/GIF/WebP decode and unknown bytes return `Err`; MP4/WebM demux keyframes; FLAC/WAV/OGG/MP3 decode to 16 kHz mono; `VisionTower`/`AudioTower` run multi-layer forward passes; `/v1/audio/speech` synthesizes multi-formant speech; `/v1/audio/transcriptions` decodes uploaded audio; `extract_pdf_text_streams` extracts PDF text.                                                    |
| **L128** (`Domain 4`) | `crates/flm-serve/tests/test_l128_embeddings_workspace_and_multimodal_serve.rs`, `crates/flm-vcs/tests/test_l128_vcs_smart_http_ssh_and_stream.rs` | `/v1/embeddings` & `/api/embed` return `Backend::embed` hidden-state vectors; `/v1/flm/workspace/*` rejects `..` traversal and `content: None`; `EngineBackend::generate_stream_with_plan` preserves `MediaSlot`s; `ssh_transport.rs` verifies Ed25519 `_host_sig` over exchange hash `H`; `HttpsSmartGitFallback` negotiates `git-upload-pack` without fake `README.md` creation; `flm finetune`/`train-head`/`distil` consume real dataset/checkpoint inputs. |
