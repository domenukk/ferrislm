# The ferrisLM Application — Flutter + `flutter_rust_bridge`

This page is the foundational implementation guide for the two layers above `flm-chat`: the Rust FFI crate
`flm-ffi` and the **ferrisLM** Dart/Flutter application in `app/`. It expands
DESIGN.md §15, docs/design/application_surface.md §19 and §20 into something you can execute
against. For the **Everyday Assistant UX, Mobile-First Adaptive Studio (`StudioWorkbench` / `AdaptiveStudioSheet`), Dual-Mode Message Queueing, General-Purpose Rich Artifacts, WebView JS Sandbox with Live Behavior Observer, Project File Browser, and `wget` Reader Mode**, see **[`docs/app_studio.md`](app_studio.md)**.
For the Rust-side **shared agent core** — the layer contract that keeps this app free of policy, the shared
`agent.toml`, multi-model capability negotiation, multi-agent runs and local scheduling — see
**[`docs/agent_core.md`](agent_core.md)**.
`DESIGN.md` remains the source of truth; where this page and `DESIGN.md` disagree, `DESIGN.md`
wins and this page is fixed in the same PR
([AGENTS.md](../AGENTS.md)).

## Ownership boundary between the four app documents

Read this before editing any of them. Overlap is the reason these documents drifted apart.

| Document                                          | Owns                                                                                                                                                                                                          | Does **not** own                                                     |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| **`docs/app.md`** (this file)                     | The chassis: the `flm-ffi` seam, bridge mechanics and codegen, threading/isolates, streaming and the frame budget, the core chat screen set, nerd stats, model management, platform integration, privacy.     | Studio surfaces; the acceptance procedure; Android toolchain detail. |
| [`docs/app_studio.md`](app_studio.md)             | Everything layered **above** the chat chassis: Studio workbench, artifacts, WebView sandbox, projects and file browser, message queueing, reader mode, time travel, change review, run tree, command palette. | The FFI seam; threading; the frame budget; model download plumbing.  |
| [`docs/app_verification.md`](app_verification.md) | The executable acceptance ladder `A0…A9`, the visual/behavioural harness spec, the test inventory, and the tests that must still be written.                                                                  | Feature specification. It verifies; it does not design.              |
| [`docs/android.md`](android.md)                   | Android toolchain, cross-compilation, 16 KiB page alignment, the device/emulator harness, and the emulator acceptance procedure.                                                                              | Anything cross-platform. §8.1 below is a summary that defers to it.  |

Where this file and `app_studio.md` describe the same widget, **this file wins for anything below the
`ChatScreen` boundary and `app_studio.md` wins for anything above it.**

---

## 0. Status & Quickstart

The Flutter application (`app/`) and Rust bridge (`crates/flm-ffi`, `flutter_rust_bridge =2.13.0`) are implemented across **Android, iOS, Linux, macOS, Windows, and Web**:

- **Desktop & Mobile**: connects to `flm-chat` / `flm-agent` / `flm-runtime` through `crates/flm-ffi` (`libflm_ffi.so` / `libflm_ffi.a` / `flm_ffi.dll`).
- **Browser Web**: runs `crates/flm-web` inside a dedicated Web Worker with WebGPU inference, resumable OPFS model downloads, and sharded `OpfsChatStore` persistence (see [`docs/web.md`](web.md)).
- **Remote & Cloud**: connects to `flm-serve` or external providers (OpenAI, Anthropic, Gemini, Ollama) via `RemoteBackendService`.

Common commands (from the repository root):

```bash
just app-run         # Build native FFI and launch desktop app
just build-desktop   # Build release desktop bundle
just build-web-app   # Build WASM worker + Flutter Web bundle
just android-apk     # Build Android arm64 release APK (16 KiB page-aligned)
just ios-build       # Build iOS release bundle (macOS + Xcode)
just app-test        # Run Flutter unit, widget, and golden tests
```

For performance measurements, refer to recorded hardware runs in [`docs/roadmap/TODO_benchmarks.md`](roadmap/TODO_benchmarks.md) and [`docs/design/benchmarks_results.md`](design/benchmarks_results.md).

**Therefore the app carries a mandatory execution-path banner.** This is a hard requirement from
docs/design/application_surface.md §20.4 and golden rule 14 (brutal honesty, carry the receipts), not a debug nicety:

| Rule                                    | Specification                                                                                                                                                                                                                                                                                                                                                                                                                     |
| --------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Always visible when not on the GPU path | A persistent, non-dismissible banner reading `CPU-reference path — ~1 tok/s, not representative`                                                                                                                                                                                                                                                                                                                                  |
| Source of truth                         | `BackendCaps::execution_path`, reported by the backend, never inferred in Dart                                                                                                                                                                                                                                                                                                                                                    |
| Values                                  | `ExecutionPath::{ GpuVulkan, WebGpu, CpuReference, Remote, Mock }` — **five** variants, an enum, not a bool (§7 of `AGENTS.md`). [Cited] `crates/flm-ffi/src/api/dto.rs:47-58`, mirrored from `flm_chat::ExecutionPath` at `dto.rs:61-70`                                                                                                                                                                                         |
| Release builds                          | The banner ships in **release** builds too. It disappears only when the backend reports `GpuVulkan`                                                                                                                                                                                                                                                                                                                               |
| Screenshots and demos                   | Any screenshot or recording published from a non-`GpuVulkan` path must include the banner in frame                                                                                                                                                                                                                                                                                                                                |
| **Software Vulkan ICDs**                | **Gap.** Mesa Lavapipe (desktop CI) and Pastel/SwiftShader (Android Cuttlefish) both present as ordinary Vulkan devices, so `execution_path` reports `GpuVulkan` and the banner **disappears** while the path is still not representative. `BackendCaps` needs a `driver_is_software: bool` (or a `driver_name: String`) so the banner can say `Software Vulkan (lavapipe) — not representative`. `[Specified]`, TODO `FLM-APP-3` |

---

## 1. Where this layer sits

```mermaid
graph TD
    UI["app/ (Dart)<br/>widgets · Riverpod state"] --> BRIDGE
    BRIDGE["app/lib/src/rust/ (generated)<br/>RustLib, Dart mirrors"] --> FFI
    FFI["crates/flm-ffi<br/>translation only, no logic"] --> CHAT
    CHAT["flm-chat<br/>ChatApp facade · ChatEvent"] --> AG["flm-agent<br/>InferenceBackend trait"]
    AG --> LOCAL["LocalBackend (flm-runtime)<br/>GPU thread"]
    AG --> REMOTE["RemoteBackend (flm-serve, feature client)"]
    AG --> MOCK["MockBackend (flm-testkit)"]

    style FFI fill:#d4edda,stroke:#28a745
    style CHAT fill:#d4edda,stroke:#28a745
    style MOCK fill:#d4edda,stroke:#28a745
    style LOCAL fill:#f8d7da,stroke:#dc3545
```

Green is GPU-free. `flm-ffi` joins the no-GPU list enforced by
[`python3 scripts/check_layering.py`](../scripts/check_layering.py) — it must never gain a
`gpu-compute` edge, because that is what makes the web build and the GPU-less CI runners possible.

---

## 2. Bootstrapping the bridge

### 2.1 The scaffold commands

> [!NOTE]
> These commands are **`flutter_rust_bridge` v2** commands and the CLI surface has changed across v2
> minors. Treat the exact flag names as version-dependent: verify them against
> `flutter_rust_bridge_codegen --help` for the pinned version before copying them into CI. The three
> quoted in docs/design/application_surface.md §19.1 are the stable ones.

```bash
# 1. The codegen binary. Pin it — see §2.4
cargo install flutter_rust_bridge_codegen --version <PINNED> --locked

# 2. Scaffold a throwaway project to read the generated wiring, once
flutter_rust_bridge_codegen create ferrislm_app
cd ferrislm_app && flutter run

# 3. In this repository, from then on, only ever regenerate
flutter_rust_bridge_codegen generate            # reads flutter_rust_bridge.yaml at the repo root
flutter_rust_bridge_codegen generate --watch    # during development
```

`create` is run **once, outside the repository**, to see what the scaffold produces. We do not keep the
scaffold's layout: we keep its _shape_ and graft it onto this workspace.

### 2.2 How the scaffold is adapted

The **Present?** column was checked against the working tree on 2026-09-17, not against intent.

| Scaffold artefact           | Where it lands here                   | Present?                                                                      | Notes                                                                                                                                                           |
| --------------------------- | ------------------------------------- | ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rust/` crate               | `crates/flm-ffi`                      | ✅ [Measured]                                                                 | Added to `[workspace] members` in [`Cargo.toml`](../Cargo.toml); uses `dep.workspace = true` and `[lints] workspace = true` like every other crate              |
| `rust/src/api/`             | `crates/flm-ffi/src/api/`             | ✅ [Measured] 10 modules, 1,081 lines                                         | The only directory codegen reads. One module per feature area: `app`, `caps`, `chat`, `conversation`, `dto`, `export`, `log`, `mirror`, `mod`, `model`, `stats` |
| `rust/src/frb_generated.rs` | `crates/flm-ffi/src/frb_generated.rs` | ✅                                                                            | Generated, **committed**, declared as `mod frb_generated;` from `lib.rs`                                                                                        |
| `lib/src/rust/`             | `app/lib/src/rust/`                   | ✅ [Measured]                                                                 | Generated Dart — `frb_generated.dart` (3,849 lines), `frb_generated.io.dart` (993), `frb_generated.web.dart` (981), plus API mirrors — **committed**            |
| `rust_builder/`             | `rust_builder/` under `app/` (absent) | ❌ **MISSING** [Measured] `ls app/rust_builder` → `No such file or directory` | The Flutter plugin package (cargokit) that makes `flutter run` build Rust. **Its absence is why the app has no native library** (§0). TODO `FLM-APP-1`          |
| `[lib] crate-type`          | `crates/flm-ffi/Cargo.toml`           | ✅ [Measured] `crate-type = ["cdylib", "staticlib", "rlib"]`                  | Declared in `crates/flm-ffi/Cargo.toml:12-13`                                                                                                                   |
| `flutter_rust_bridge.yaml`  | repository root                       | ✅                                                                            | See §2.3                                                                                                                                                        |

### 2.3 `flutter_rust_bridge.yaml`

[Cited] The file at the repository root is six lines and reads **exactly**:

```yaml
# flutter_rust_bridge.yaml — repository root
rust_input: "crate::api"
rust_root: "crates/flm-ffi/"
dart_output: "app/lib/src/rust"
dart_entrypoint_class_name: "RustLib"
full_dep: false
```

> [!IMPORTANT]
> A previous revision of this page printed a **different** file here — `rust_input: crates/flm-ffi/src/api/**`
> and `full_dep: true`. Both were wrong. The repository uses the **module-path form** of `rust_input`
> (`crate::api`) with `rust_root` supplying the crate directory, and `full_dep` is `false`. If you change
> the real file, change this block in the same commit; a doc that prints a config file it has not read is
> worse than one that omits it.

> [!WARNING]
> `rust_input` accepts **two mutually exclusive forms** in v2: a glob over paths
> (`crates/flm-ffi/src/api/**`) and a Rust module path (`crate::api`). Which one is idiomatic, and
> whether `rust_root` is required alongside it, is version-dependent. docs/design/application_surface.md §19.1 specifies the
> **glob** form; the repository actually uses the **module-path** form. That is a live contradiction, and
> because `DESIGN.md` wins by rule, the correct resolution is to **change docs/design/application_surface.md §19.1 to the
> module-path form** to match the working config — not to change the config. This page cannot make that
> edit (`DESIGN.md` is owned by the supervisor); it is reported as TODO `FLM-APP-23`.

[Measured] The pinned Dart package version is `flutter_rust_bridge: 2.13.0`
([Cited] `app/pubspec.yaml:13`). The Rust crate version comes from the workspace
(`flutter_rust_bridge.workspace = true`, [Cited] `crates/flm-ffi/Cargo.toml`), and equality between the
two plus the codegen binary is what `scripts/check_frb_generated.py` enforces (§2.4).

Dart initialises the bridge exactly once, before any other bridge call:

```dart
await RustLib.init();            // loads the dylib / wasm, starts the FRB worker pool
await initApp(cfg: appConfig);   // our own init — see §3
```

> [!CAUTION]
> [Cited] `app/lib/main.dart:31-37` does **not** do this. It is:
>
> ```dart
> if (!detector.isWeb) {
>   try {
>     await RustLib.init();
>   } catch (_) {
>     // Graceful fallback for mock testing environments
>   }
> }
> ```
>
> and `initApp` is never called from `main`. A bare `catch (_)` around bridge initialisation converts the
> §0 blocker — no native library exists — into a silent downgrade to the mock backend. The required
> behaviour is: catch, **classify**, and surface a typed startup failure card naming the missing library,
> with the mock backend reachable only behind an explicit debug flag. TODO `FLM-APP-24`.

### 2.4 Version pinning and the drift check

| Rule                                                                                                                                     | Enforcement                                                                                                                        |
| ---------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| The `flutter_rust_bridge` **Rust crate** version and the `flutter_rust_bridge` **Dart package** version are pinned and **exactly equal** | `python3 scripts/check_frb_generated.py` parses `crates/flm-ffi/Cargo.toml` and `app/pubspec.lock` and compares                    |
| The `flutter_rust_bridge_codegen` **binary** version equals both of the above                                                            | The same script runs `flutter_rust_bridge_codegen --version`                                                                       |
| Generated code is committed                                                                                                              | `.gitignore` must **not** cover `app/lib/src/rust/` or `frb_generated.rs`                                                          |
| CI regenerates and fails on any diff                                                                                                     | Job `frb-codegen-check` (docs/design/application_surface.md §20.2): `flutter_rust_bridge_codegen generate && git diff --exit-code` |
| Bumping FRB is its own PR                                                                                                                | Regeneration diffs are large; mixing them with logic changes makes review impossible                                               |

> [!IMPORTANT]
> Version skew between the codegen binary, the Rust crate and the Dart package produces link-time and
> ABI failures that read like memory corruption — a null pointer deref deep inside generated glue, with
> no line of hand-written code in the stack. The equality check exists because the symptom never points
> at the cause.

`python3 scripts/check_frb_generated.py` is wired into
[`justfile`](../justfile)'s `lint` recipe alongside the existing gates
(`check-layering`, `check-no-allows`, `check-file-lengths`, …), so it runs locally too.

---

## 3. The FFI API surface

### 3.1 Functions

Everything lives under `crates/flm-ffi/src/api/`. The Dart column shows the generated signature; FRB
maps `Result<T, E>` to a Dart method that **throws** on the error arm, and `StreamSink<T>` parameters
disappear from the Dart signature, which returns `Stream<T>` instead.

[Measured] `grep -n 'pub async fn\|pub fn' crates/flm-ffi/src/api/*.rs` — the surface is **32 functions
across ten modules**, listed in full below. Line numbers are as of 2026-09-17.

#### 3.1.1 Lifecycle and backend (`api/app.rs`, 121 lines)

| Rust                                                                            | Line | Dart (generated)                                                    | Status                                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------------------------------------------------------- | ---- | ------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `async fn init_app(cfg: AppConfig) -> Result<(), ChatError>`                    | 20   | `Future<void> initApp({required AppConfig cfg})`                    | Implemented. Paths come **from Dart**; Rust canonicalises via `validate_store_dir` / `sanitize_path` and rejects escapes                                                                                                                                                                                                                                  |
| `async fn configure_backend(config: FfiBackendConfig) -> Result<(), ChatError>` | 78   | `Future<void> configureBackend({required FfiBackendConfig config})` | **`Local` arm implemented** (builds `gpu_compute::vulkan::Context` → `flm_engine::Engine::load` → `flm_runtime::LocalBackend` → `BackendTarget::Local`, lines 82-100). **`Remote` arm is a stub**: lines 110-114 return `Err(ChatError::Internal { details: "Remote backend not yet implemented" })`. **`wasm32` `Local` arm is a stub** (lines 101-108). |

> [!CAUTION]
> [Measured] `grep -rn 'configureBackend' app/lib --include='*.dart'` returns **zero matches**. Dart never
> calls `configure_backend`, so neither the local-model hot mount (`DESIGN.md` §3.6.4 step 3) nor the
> split-execution topology (`DESIGN.md` §3.6.3) is reachable from the UI. TODO `FLM-APP-4`.

#### 3.1.2 Turn execution (`api/chat.rs`, 365 lines)

| Rust                                                                                            | Line | Notes                                                                                                                |
| ----------------------------------------------------------------------------------------------- | ---- | -------------------------------------------------------------------------------------------------------------------- |
| `async fn send(conv, input, sink: StreamSink<ChatEvent>) -> Result<(), ChatError>`              | 57   | The turn stream. Completes on `Done` or `Error`                                                                      |
| `async fn regenerate(conv, msg, sink) -> Result<(), ChatError>`                                 | 75   | Creates a sibling branch (docs/design/application_surface.md §18.2)                                                  |
| `async fn edit_and_branch(conv, msg, text, sink) -> Result<(), ChatError>`                      | 94   |                                                                                                                      |
| `async fn stop(turn: String) -> Result<(), ChatError>`                                          | 114  | Cancellation, §3.4                                                                                                   |
| `async fn respond_to_approval(id: String, decision: ApprovalDecision) -> Result<(), ChatError>` | 127  | Keyed by **approval id**, not turn id — that is what makes per-call approval isolation structurally possible (§10.1) |

#### 3.1.3 Turn queue (`api/chat.rs`) — backs [`app_studio.md`](app_studio.md) §3.2

| Rust                                                                     | Line |
| ------------------------------------------------------------------------ | ---- |
| `async fn queue_message(conv, item: QueuedMessageItem) -> Result<usize>` | 140  |
| `async fn get_queue(conv) -> Result<TurnQueueController>`                | 153  |
| `async fn remove_queued_message(…)`                                      | 166  |
| `async fn reorder_queue(…)`                                              | 182  |
| `async fn edit_queued_message(…)`                                        | 199  |
| `async fn pause_queue(conv, on_error: bool)`                             | 219  |
| `async fn resume_queue(conv)`                                            | 233  |
| `async fn clear_queue(conv)`                                             | 247  |
| `async fn interrupt_and_send_now(…)`                                     | 261  |

#### 3.1.4 Agent runs (`api/chat.rs`) — backs [`app_studio.md`](app_studio.md) §14

| Rust                                                          | Line |
| ------------------------------------------------------------- | ---- |
| `async fn start_run(…)`                                       | 286  |
| `async fn stop_run(run: String)`                              | 303  |
| `async fn get_runs() -> Result<Vec<RunSnapshot>>`             | 316  |
| `async fn get_run(run) -> Result<Option<RunSnapshot>>`        | 328  |
| `async fn get_child_runs(parent) -> Result<Vec<RunSnapshot>>` | 341  |
| `async fn set_foreground(conv: Option<String>)`               | 354  |

#### 3.1.5 Conversations, models, capabilities, telemetry, export

| Rust                                                                                                 | File:line                | Dart (generated)                                               | Notes                                                                                                                                                                     |
| ---------------------------------------------------------------------------------------------------- | ------------------------ | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `async fn list_conversations(page: Page) -> Result<Vec<ConversationSummary>>`                        | `conversation.rs:15`     | `Future<List<ConversationSummary>> listConversations(…)`       | Paged; never returns the whole store                                                                                                                                      |
| `async fn create_conversation(preset: String) -> Result<String>`                                     | `conversation.rs:27`     | `Future<String> createConversation({required String preset})`  | IDs cross as `String` — see §3.3                                                                                                                                          |
| `async fn get_conversation(id) -> Result<ConversationSummary>`                                       | `conversation.rs:45`     |                                                                |                                                                                                                                                                           |
| `async fn delete_conversation(id) -> Result<()>`                                                     | `conversation.rs:59`     |                                                                |                                                                                                                                                                           |
| `async fn set_branch(conv, branch) -> Result<()>`                                                    | `conversation.rs:72`     |                                                                | The `‹ 2/3 ›` switcher                                                                                                                                                    |
| `async fn search_conversations(…)`                                                                   | `conversation.rs:86`     |                                                                | Backs the `Cmd+K` search sheet                                                                                                                                            |
| `async fn download_model(id: String, sink: StreamSink<DownloadProgress>) -> Result<()>`              | `model.rs:17`            | `Stream<DownloadProgress> downloadModel({required String id})` | §9. **Early-return bug:** lines 33-49 emit `Ready { path: format!("models/{id}") }` — a **synthesised** path string, not the catalogue's real directory. TODO `FLM-APP-7` |
| `async fn delete_model(id: String) -> Result<()>`                                                    | `model.rs:80`            | `Future<void> deleteModel({required String id})`               |                                                                                                                                                                           |
| `async fn capabilities() -> Result<BackendCaps>`                                                     | `caps.rs:15`             | `Future<BackendCaps> capabilities()`                           | Drives the execution-path banner and feature gating                                                                                                                       |
| `fn stats_stream(sink: StreamSink<StatsFrame>)`                                                      | `stats.rs:11`            | `Stream<StatsFrame> statsStream()`                             | **Opt-in.** Subscribing is what enables emission at the runtime (§7)                                                                                                      |
| `fn log_stream(sink: StreamSink<LogRecord>)`                                                         | `log.rs:7`               | `Stream<LogRecord> logStream()`                                | `tracing` subscriber → Dart                                                                                                                                               |
| `async fn export(conv, fmt: ExportFormat) -> Result<Vec<u8>>`                                        | `export.rs:12`           | `Future<Uint8List> export(…)`                                  | `Vec<u8>` maps to `Uint8List` without a copy per element                                                                                                                  |
| `async fn start_embedded_server(config: EmbeddedServerConfigDto) -> Result<EmbeddedServerStatusDto>` | `embedded_server.rs:298` | `Future<EmbeddedServerStatusDto> startEmbeddedServer(…)`       | Starts/restarts the on-device OpenAI/Gemini/Ollama/UDS server with per-token quotas; surfaced in `EmbeddedServerCard` (`ToolsSettingsPage`)                               |
| `async fn stop_embedded_server() -> Result<EmbeddedServerStatusDto>`                                 | `embedded_server.rs:448` | `Future<EmbeddedServerStatusDto> stopEmbeddedServer()`         | Gracefully stops the embedded compute-sharing server                                                                                                                      |
| `async fn get_embedded_server_status() -> Result<EmbeddedServerStatusDto>`                           | `embedded_server.rs:459` | `Future<EmbeddedServerStatusDto> getEmbeddedServerStatus()`    | Queries active TCP/Unix-socket URLs, model ID, and authorized key fingerprints                                                                                            |
| `async fn generate_named_api_key(client_name, seed) -> Result<NamedApiKeyDto>`                       | `embedded_server.rs:284` | `Future<NamedApiKeyDto> generateNamedApiKey(…)`                | Mints deterministic `flm_sk_<32-hex>` keys (`name:secret[:rpm=...;budget=...]`) for external agents                                                                       |

#### 3.1.6 Progress and capability DTOs (`api/dto.rs`, 236 lines)

[Cited] `dto.rs` defines `FfiBackendConfig { Local { model_dir }, Remote { url, auth_token } }`,
`AppConfig` (9 fields), `ExecutionPath` (5 variants), `BackendCaps { supports_reasoning, supports_tools,
max_context_length, execution_path }`, `LogRecord`, and
`DownloadProgress { Downloading { done_bytes, total_bytes, bytes_per_s, eta_secs }, Verifying
{ bytes_done, bytes_total }, Repacking { … }, Ready { path, bytes_on_disk }, Failed { error } }`.

> [!WARNING]
> `BackendCaps` has **four** fields. It carries no model id, no context-window provenance, no driver name
> and no software-driver flag, so the UI cannot distinguish "Vulkan on an Adreno 750" from "Vulkan on
> Lavapipe" (§0 banner table). Extending it is TODO `FLM-APP-3`.

There is **no synchronous variant of anything that touches the store or the backend.** `#[frb(sync)]` is
permitted only for pure getters over already-materialised state (for example a version string), because a
sync call runs on the calling Dart isolate's thread and therefore blocks the frame.

### 3.2 Rules for the boundary

| Rule                                                          | Why                                                                                                                                                                                                  |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **No lifetimes** cross the bridge                             | FRB's lifetime support is experimental and version-gated; an owned type is always a valid alternative here                                                                                           |
| **No generics** cross the bridge                              | Codegen must monomorphise into Dart; there is no Dart equivalent to instantiate                                                                                                                      |
| **No `dyn Trait`** crosses the bridge                         | `Arc<dyn InferenceBackend>` stays entirely inside Rust. The Dart side never chooses an implementation by type — it chooses by `AppConfig`                                                            |
| Stateful objects are **opaque handles**                       | `#[frb(opaque)]` / `RustOpaque<T>`; Dart holds a token, Rust holds the object                                                                                                                        |
| Data is **mirrored plain structs and enums**                  | `#[frb(mirror(ChatEvent))]` in `flm-ffi` for the types owned by `flm-chat`, so there is one definition (§4 of `AGENTS.md`) and a field rename in `flm-chat` is a codegen diff, not a silent mismatch |
| Enums with payloads are fine, **enums with generics are not** | `ChatEvent` is deliberately payload-carrying but concrete                                                                                                                                            |
| Every identifier-like string is a `const &str`                | Preset names, model IDs, config keys, `tracing` target names. No inline literals in `flm-ffi`                                                                                                        |
| `flm-ffi` contains **no logic**                               | Translation plus a `ChatApp` call. If a function needs a branch on business state, that branch belongs in `flm-chat`, where Rust tests can reach it                                                  |

### 3.3 Mirrored types and the ID problem

`DESIGN.md` §7 requires newtypes (`TurnId`, `ConversationId`, `MessageId`, `ToolCallId`). Those newtypes
**do not survive the bridge** — Dart has no zero-cost newtype, and FRB would mirror
`struct TurnId(Uuid)` as a wrapper class with a public field, which is worse than a `String`.

The resolution is explicit and one-directional:

| Side                                | Representation                                                                                                                                                                                                           | Conversion point                                                              |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| Rust core (`flm-chat`, `flm-agent`) | `TurnId`, `ConversationId`, … newtypes                                                                                                                                                                                   | —                                                                             |
| `flm-ffi` boundary                  | `String`                                                                                                                                                                                                                 | `TryFrom<String>` in `flm-ffi`, returning `ChatError::MalformedId` on failure |
| Dart                                | `ConversationId` mirror class generated by `flutter_rust_bridge` in `app/lib/src/rust/api/mirror/ids.dart` (target: a hand-written Dart 3 `extension type ConversationId(String)` zero-cost wrapper, not yet introduced) | Constructed immediately from the bridge result                                |

So the stringly-typed window is exactly one function call wide on each side, and both ends are typed.
A bare `String` ID must never be stored in a Dart state class.

### 3.4 `StreamSink`, cancellation and drop

```rust
// crates/flm-ffi/src/api/chat.rs — shape only; not implemented.
pub async fn send(conv: String, input: UserInput, sink: StreamSink<ChatEvent>) -> Result<()> {
    let app = app_handle()?;                       // initialised by init_app
    let conv = ConversationId::try_from(conv)?;
    let mut stream = app.send(conv, input).await?; // TurnStream, bounded
    while let Some(ev) = stream.next().await {
        // A closed sink means the Dart subscription was cancelled.
        if sink.add(ev).is_err() {
            break;                                  // dropping `stream` fires the CancelToken
        }
    }
    Ok(())                                          // sink closes on drop -> Dart stream closes
}
```

| Concern                         | Behaviour                                                                                                                                                          |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Dart cancels the subscription   | `sink.add` starts failing → the loop breaks → `TurnStream` drops → `GenerationHandle::Drop` fires the `CancelToken` → the runtime stops at the next token boundary |
| User taps **Stop**              | Dart calls `stop(turn)` explicitly. This is the low-latency path; it does not wait for a sink error                                                                |
| App backgrounded on iOS         | Dart calls `stop` on `didEnterBackground`; the partial turn is checkpointed (§8.2)                                                                                 |
| Isolate killed / app force-quit | No graceful path exists. Durability comes from the event-sourced store (docs/design/application_surface.md §18.4), which replays to the last checkpoint            |
| Stream completion               | Exactly one terminal event — `ChatEvent::Done` or `ChatEvent::Error` — is always emitted before the sink closes. Dart code may rely on this                        |

> [!WARNING]
> `sink.add` returning an error is the _only_ signal that the Dart side went away. Ignoring its return
> value turns a cancelled turn into a generation that runs to `max_tokens` with nobody listening — the
> exact leak docs/design/serve.md §16.1 calls out for the server. There is a test for it (§10, `C` level).

### 3.5 Error mapping

One error type crosses the bridge: `ChatError`, mirrored from `flm-chat`, mapped by FRB to a generated
Dart exception class. Dart switches on the variant; it never parses a message.

| `ChatError` variant               | Dart-side handling                                                      |
| --------------------------------- | ----------------------------------------------------------------------- |
| `ModelNotReady { model, state }`  | Inline card with a "Open model manager" action                          |
| `ContextFull { used, budget }`    | Inline card with "Compact now" (runs a `Summarise` task)                |
| `ToolDenied { tool }`             | Rendered on the tool card itself                                        |
| `BackendUnreachable { endpoint }` | Connection chip turns red; retry with backoff                           |
| `Cancelled`                       | **Not an error in the UI.** Partial text is kept, "Continue" is offered |
| `MalformedId(String)`             | A bug. Logged at `error`, surfaced as a generic failure                 |
| `Internal { .. }`                 | Generic failure card plus a "copy diagnostics" affordance               |

**Panics.** Panicking in library code is banned by golden rule 3, and it is caught anyway: every `api`
function body is wrapped in `catch_unwind` and any payload is converted to `ChatError::Internal` with the
panic message attached. FRB itself converts an escaping panic into a Dart `PanicException`, but relying on
that gives Dart an untyped error it cannot act on — so we map first and let FRB's net be the second layer.

---

## 4. Threading and isolates

```mermaid
sequenceDiagram
    participant UI as Dart UI isolate<br/>(must never block)
    participant FRB as FRB worker pool<br/>(native threads)
    participant TOK as tokio (current-thread on mobile)
    participant ACT as ChatApp store actor<br/>(single task, total order)
    participant RT as flm-runtime queue
    participant GPU as GPU worker<br/>(plain std::thread)

    UI->>FRB: send(conv, input) [async, non-blocking]
    FRB->>TOK: spawn the future
    TOK->>ACT: append user message (awaits the actor)
    ACT->>RT: submit(GenerateRequest)
    RT->>GPU: enqueue; worker owns Engine exclusively
    GPU-->>RT: TokenEvent::Delta (bounded mpsc)
    RT-->>TOK: ChatEvent::Delta
    TOK-->>FRB: sink.add(ev) [coalesced, §5]
    FRB-->>UI: Stream<ChatEvent> event on the platform channel
    UI->>UI: reducer -> setState, one rebuild per frame
```

| Thread / isolate           | Owns                                        | Must never                                                                                                                               |
| -------------------------- | ------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Dart UI isolate            | Widgets, Riverpod state, frame scheduling   | Call a `#[frb(sync)]` function that touches IO; parse a whole conversation's markdown in one frame; `await` a bridge call inside `build` |
| FRB worker pool            | Bridge glue, `catch_unwind`, serialisation  | Hold a lock across an `.await` that the actor also needs                                                                                 |
| `tokio` runtime            | `flm-chat`, `flm-agent`, `flm-serve` client | Run on more than one runtime — **one executor in the process**, current-thread on mobile (docs/design/application_surface.md §15.4)      |
| `ChatApp` store actor      | All store mutations, in a total order       | Do blocking file IO inline; it uses `spawn_blocking`                                                                                     |
| GPU worker (`std::thread`) | `Engine`, all Vulkan handles                | Be `async`, ever. No `.await` inside a 24-layer dispatch sequence holding a command buffer                                               |

**Dart isolates.** The app uses exactly one Dart isolate. FRB's worker pool already moves the work off
the UI thread, so a second Dart isolate would add a copy and a hop for nothing. The one exception is
markdown parsing of _very_ long finished messages, which may be moved to `compute()` if profiling shows
it (§5.4).

---

## 5. Streaming without dropped frames

### 5.1 The three Rust-side mitigations

A token every ~12 ms with a `setState` per token is a dropped-frame machine. All three fixes live in
Rust, where they are cheap and unit-testable (docs/design/application_surface.md §19.4):

| #   | Mechanism                     | Constant           | Detail                                                                                                                                                                                                                                                                      |
| --- | ----------------------------- | ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Delta coalescing**          | `UI_FLUSH_MS = 16` | Deltas accumulate into a buffer and flush on whichever comes first: 16 ms elapsed, a sentence boundary (`. ! ? \n`), or a terminal event. At most one `Delta` per frame reaches Dart                                                                                        |
| 2   | **Backpressure priority**     | `SINK_CAPACITY`    | The sink channel is bounded. When full: drop `Stats` first, then `Reasoning`. **`Delta`, `ToolCall`, `ApprovalRequest`, `ToolResult`, `Error` and `Done` are never dropped** — the producer awaits instead. Dropped counts are themselves reported in the next `StatsFrame` |
| 3   | **UTF-8-safe detokenisation** | —                  | BPE tokens split multi-byte codepoints; byte-fallback sequences span tokens. The detokeniser holds a partial-byte buffer and emits only complete codepoints, so a `Delta.text` is always valid UTF-8. Shared with the SSE path (docs/design/serve.md §16.3)                 |

> [!IMPORTANT]
> Coalescing is **not** "flush every 16 ms on a timer". A timer that fires between the vsync and the
> build phase still causes a rebuild in the same frame as the raster work. The flush is triggered by the
> _arrival_ of a delta after the 16 ms window has elapsed, which self-synchronises with the token rate
> and degrades to "one flush per token" when tokens are slower than 16 ms — which, on the current CPU
> path at ~1 tok/s, is every single token.

### 5.2 The 16.6 ms frame budget

At 60 Hz a frame is 16.6 ms; on ProMotion and most modern Android panels it is **8.3 ms** and everything
below halves. The budget assumes a conversation of 200 messages with one actively streaming.

| Stage                             | Budget (60 Hz) | What must happen                                                                                                                     |
| --------------------------------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Bridge delivery + deserialise     | ≤ 0.3 ms       | One coalesced `ChatEvent` per frame, not N                                                                                           |
| Reducer (event → immutable state) | ≤ 0.5 ms       | Append to the tail message only; no list copy of all 200 messages — use a persistent list or mutate-in-place under a version counter |
| Incremental markdown parse        | ≤ 2.0 ms       | Re-parse **only the tail block** being streamed (§5.4)                                                                               |
| Widget build                      | ≤ 3.0 ms       | `ListView.builder` builds ~10 visible items; only the tail item is dirty                                                             |
| Layout + text shaping             | ≤ 4.0 ms       | Text shaping dominates. Reuse `TextPainter` for unchanged blocks; avoid `IntrinsicHeight` anywhere in the message list               |
| Raster                            | ≤ 6.0 ms       | `RepaintBoundary` per message so the 199 unchanged messages are not repainted                                                        |
| Headroom                          | ≥ 0.8 ms       |                                                                                                                                      |

| Dart-side rule                                                     | Rationale                                                                                    |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `ListView.builder` with **stable keys** (`ValueKey(MessageId)`)    | Without stable keys the element tree is rebuilt on every insertion and scroll position jumps |
| One `RepaintBoundary` per message                                  | Confines the streaming message's raster cost to itself                                       |
| `const` constructors wherever the analyzer can prove it            | `prefer_const_constructors` is an error, not a warning, in `analysis_options.yaml`           |
| Incremental markdown: only the last block re-parses                | §5.4                                                                                         |
| No `AnimatedList` for the message list                             | Its insertion animation forces a full-extent layout pass                                     |
| No opacity/blur animation over the streaming message               | Compositing a blurred layer per frame is the single most expensive thing available           |
| Scroll anchoring pinned to the bottom **only while at the bottom** | Once the user scrolls away, the list must not move; show a "jump to latest" pill instead     |

### 5.3 Measuring it

`SchedulerBinding.instance.addTimingsCallback` records build and raster time per frame. The dev-stats
panel displays `p50` and `p95` of both, and the widget test at level **D** (§10) asserts that a scripted
`MockBackend` stream of 500 deltas produces **≤ 1 rebuild of the message list per 16 ms of stream time**.
That test is the actual enforcement of §5.1; the constant alone is not.

### 5.4 Incremental markdown

Markdown is parsed into a list of **blocks** (paragraph, fenced code, list, table, heading). Only the
final block can change while streaming, so:

1. Keep the parse state after the last _closed_ block.
2. On each flush, re-parse from that checkpoint to the end of the buffer.
3. An unterminated fence (` ``` `) renders as a code block with a "streaming" affordance rather than as
   literal backticks — the alternative flickers between prose and code at every flush.
4. When the turn completes, do one full re-parse and diff; if it differs from the incremental result,
   that is a bug and a debug-build assertion.

---

## 6. UI/UX specification

### 6.1 Wireframes

**Phone — one pane** (< 600 dp):

```text
┌──────────────────────────────┐
│ ☰  Conversation title     ⋮  │  app bar: drawer, title, overflow
├──────────────────────────────┤
│ ⚠ CPU-reference path ~1 tok/s│  execution-path banner (§0), non-dismissible
├──────────────────────────────┤
│                              │
│            ┌───────────────┐ │
│            │ user message  │ │  right-aligned, tonal surface
│            └───────────────┘ │
│  ┌─────────────────────────┐ │
│  │ ▸ Reasoning  12 tok 0.4s│ │  collapsed reasoning card
│  ├─────────────────────────┤ │
│  │ assistant text ▍        │ │  streaming caret
│  │ ┌─────────────────────┐ │ │
│  │ │ 🔧 http_fetch  ⏳    │ │ │  tool card, running
│  │ └─────────────────────┘ │ │
│  │ ⧉  ⟳ ‹2/3›  ✎  ⋯       │ │  message actions (on hover/long-press)
│  └─────────────────────────┘ │
│                     ( ↓ new )│  jump-to-latest pill
├──────────────────────────────┤
│ 📎 │ type a message…    │ ⏹ │  composer; ⏹ replaces ➤ while streaming
│ ▓▓▓▓▓▓▓░░░░░ 1,204 / 4,096   │  context budget bar: green→amber→red
└──────────────────────────────┘
```

**Tablet / foldable — two panes** (600–1000 dp):

```text
┌───────────────┬──────────────────────────────────────────┐
│ 🔍 search     │ Conversation title                    ⋮  │
│───────────────├──────────────────────────────────────────┤
│ ▸ Pinned      │ ⚠ CPU-reference path ~1 tok/s            │
│   • Rust MoE  ├──────────────────────────────────────────┤
│ ▸ Today       │                     ┌──────────────────┐ │
│   • Vulkan Q  │                     │ user message     │ │
│   • Draft     │                     └──────────────────┘ │
│ ▸ Yesterday   │  ┌────────────────────────────────────┐  │
│   • …         │  │ assistant text ▍                   │  │
│               │  └────────────────────────────────────┘  │
│               ├──────────────────────────────────────────┤
│ + New chat    │ 📎 │ type a message…              │ ➤   │
└───────────────┴──────────────────────────────────────────┘
```

**Desktop / web — three panes** (> 1000 dp):

```text
┌──────────┬───────────────────────────────────┬──────────────────┐
│ 🔍       │ Conversation title             ⋮  │ INSPECTOR    ✕   │
│──────────├───────────────────────────────────┤──────────────────┤
│ ▸ Pinned │ ⚠ CPU-reference path ~1 tok/s     │ tok/s   1.04     │
│  • MoE   ├───────────────────────────────────┤ TTFT    3,812 ms │
│ ▸ Today  │            ┌────────────────────┐ │ ctx  1204/4096   │
│  • Vulkan│            │ user message       │ │ RSS   1,058 MB   │
│  • Draft │            └────────────────────┘ │ ──────────────── │
│ ▸ Older  │ ┌───────────────────────────────┐ │ experts 24×128   │
│  • …     │ │ ▸ Reasoning 12 tok            │ │ ░▒▓█▓▒░▒▓█░▒▓█░  │
│          │ │ assistant text ▍              │ │ ░░▒▓█░▒▒▓█▓▒░░▒  │
│          │ │ ┌───────────────────────────┐ │ │  (blocked: L13)  │
│          │ │ │ 🔧 file_read   ✔ 12 ms    │ │ │ ──────────────── │
│          │ │ │   Allow once │ Deny       │ │ │ frame  4.1/6.8ms │
│          │ │ └───────────────────────────┘ │ │ [ export trace ] │
│          │ └───────────────────────────────┘ │                  │
│ + New    ├───────────────────────────────────┤                  │
│          │ 📎 │ message…                │ ➤ │                  │
└──────────┴───────────────────────────────────┴──────────────────┘
```

### 6.2 Screens

| Screen                | Contents                                                                                                                                               | Notes                                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| **Onboarding**        | Inline `EmptyChatView` + `OnboardingWizardModal` (4 pathways: 1-click hardware-fitted model, HuggingFace Hub, local file/folder, or remote server)     | No account, no telemetry, no email field; dead `WelcomeOnboardingScreen` / `FirstRunHeroCard` removed (`Track L147.B`) |
| **Conversation list** | Search, pinned section, date grouping, folders/tags, multi-select, bulk delete, export                                                                 | Auto-titled after the first exchange via a `TitleGen` task                                                             |
| **Chat**              | Message list, composer, streaming, branch switcher, context budget bar                                                                                 | The only screen with a hot path; §5 applies here and nowhere else                                                      |
| **Message actions**   | Copy message · copy code block · regenerate · edit-and-branch · delete branch · share/export · stats popover                                           | Hover on pointer devices, long-press on touch, context menu on right-click                                             |
| **Tool cards**        | Name + icon, provenance, pretty-printed args validated against the schema, status, duration, collapsible result with a per-type renderer, approval bar | §6.3                                                                                                                   |
| **Reasoning card**    | Collapsed by default, live token count and elapsed timer, expandable, visually distinct (lower emphasis surface)                                       | Never fed back into the next prompt — the card says so                                                                 |
| **Settings**          | Presets, sampling parameters, tool permissions, backend (local/remote + endpoint + key), appearance, storage, developer                                | Developer section is where nerd stats is enabled                                                                       |
| **Model manager**     | Installed models with disk usage, download with resumable progress, SHA-256 verification, `repack` progress, delete, capability check                  | §9                                                                                                                     |
| **Dev stats**         | Inspector pane on desktop, full screen on phone                                                                                                        | §7                                                                                                                     |

### 6.3 Interaction states

| Component                     | States                                                                                                                                                                                                                |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Send button                   | `no-model` (disabled or opens `OnboardingWizardModal` when no local or remote/cloud model is ready) → `idle` (disabled, empty input) → `ready` (➤) → `streaming` (⏹ stop) → `stopping` (spinner ≤ 1 token) → `ready` |
| Message                       | `pending` (optimistic, dimmed) → `streaming` (caret) → `complete` → optionally `failed` (retry inline) / `cancelled` (partial text + "Continue")                                                                      |
| Tool card                     | `proposed` (args filling in as the parser completes fields) → `awaiting approval` (bar shown) → `running` (spinner + elapsed) → `ok` (✔ + duration) / `error` (✖ + taxonomy) / `denied` / `timeout`                 |
| Approval bar                  | `Allow once` · `Allow for this chat` · `Deny`. Never "always allow" from inside a chat — that lives in Settings only                                                                                                  |
| Branch switcher               | `‹ 2/3 ›`, appears only when siblings exist; switching is O(1) (cursor move)                                                                                                                                          |
| Context bar                   | green < 70 % · amber 70–90 % · red > 90 %; at 100 % offers "Compact now"; a `ContextCompacted` marker is inserted in the transcript                                                                                   |
| Connection chip (remote only) | `connected` · `connecting` · `reconnecting (n)` · `offline`. Absent entirely in local mode                                                                                                                            |

### 6.4 Keyboard shortcuts

| Shortcut         | Action                                                         |
| ---------------- | -------------------------------------------------------------- |
| `⌘/Ctrl + Enter` | Send                                                           |
| `Shift + Enter`  | Newline                                                        |
| `Esc`            | Stop generation; if not generating, clear focus                |
| `⌘/Ctrl + N`     | New conversation                                               |
| `⌘/Ctrl + K`     | Command palette / conversation search                          |
| `⌘/Ctrl + /`     | Slash-command help                                             |
| `⌘/Ctrl + ⇧ + C` | Copy last assistant message                                    |
| `⌘/Ctrl + ↑ / ↓` | Previous / next conversation                                   |
| `⌘/Ctrl + R`     | Regenerate last turn                                           |
| `⌥/Alt + ← / →`  | Previous / next sibling branch                                 |
| `⌘/Ctrl + ⇧ + D` | Toggle the dev-stats inspector (only when enabled in Settings) |

All shortcuts are declared in one `Shortcuts`/`Actions` map in `app/lib/src/core/`, never inline in a
widget, so the help sheet is generated from the same source.

### 6.5 Accessibility

| Rule                                         | Detail                                                                                                    |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Semantics on every control                   | Icon-only buttons carry a `tooltip` **and** a semantics label                                             |
| Streamed text is announced **on completion** | Per-token `liveRegion` updates make screen readers stutter unusably. Announce once, with the full message |
| Minimum target size                          | 48 dp, enforced by a widget test over the action rows                                                     |
| Reduced motion                               | `MediaQuery.disableAnimations` honoured: the typing caret becomes static, list insertions do not animate  |
| Text scaling                                 | Layouts survive `textScaleFactor` up to 2.0 without clipping; golden tests cover 1.0 and 2.0              |
| Contrast                                     | WCAG AA for body text against every theme surface, including the reasoning card's lower-emphasis surface  |
| Focus order                                  | Composer → send → message list → rail; a visible focus ring on every focusable                            |
| No colour-only meaning                       | The context bar pairs colour with a numeric label; tool status pairs colour with an icon                  |

### 6.6 Theming, i18n and empty states

- **Material 3 with Stylish Dark Red Palette**: **ferrisLM** features a bespoke Rust-inspired color scheme defined in `ThemeConstants`:
  - Primary seed: `#B7410E` (Rust orange-red)
  - Secondary accent: `#8B2500` (Deep rust oxblood)
  - Tertiary accent: `#A03010` (Burnt sienna / terracotta)
  - Dark surface: `#140806` (Charcoal rust)
  - Dark container / card: `#24100C` (Deep wine/rust)
  - Colors are derived cleanly from `ColorScheme`; no hex literals in widget code (the Dart mirror of `AGENTS.md` §4).
- **i18n** via ARB files and `flutter_localizations`. English is the source locale; every user-visible
  string is a generated accessor, never a literal. Model names, tensor names and tool names are
  identifiers and are **not** translated.
- **RTL** is supported by construction: no `EdgeInsets.only(left:)`, only `…Directional`.

| State   | Screen             | Treatment                                                                                                                                                                                        |
| ------- | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Empty   | Conversation list  | Illustration + "Start a conversation" + the preset picker                                                                                                                                        |
| Empty   | Chat               | Hardware-fitted 1-click download CTA (`qwen3.5-4b` / `edge0-8b` / `qwen3-0.6b` via `KNOWN_HUB_ALIASES` + `probeHardware`) when no model is ready; active model + execution path badge when ready |
| Empty   | Model manager      | "No models installed" + the capability report for this device                                                                                                                                    |
| Error   | Any bridge failure | Typed card per §3.5 with a primary action; never a raw `Debug` string                                                                                                                            |
| Offline | Remote mode        | Connection chip + a banner offering retry; queued input is preserved, never silently dropped                                                                                                     |
| Offline | Local mode         | **No network state exists.** Local mode makes zero network requests, so there is nothing to show                                                                                                 |
| Loading | Conversation open  | Skeleton list, not a spinner — the store read is fast enough that a spinner flashes                                                                                                              |

---

## 7. The nerd-stats panel

Opt-in (Settings → Developer), **off by default**, and genuinely zero-cost when off: `StatsFrame`
emission is gated at the runtime by whether `stats_stream` has a subscriber, not filtered at the UI.

### 7.1 Metrics

Status column: ✅ available · ⚠️ partial · 🔴 blocked. Blockers are
[TODO.md](../TODO.md) item **L13** and its sub-items, and **VK-16** (L1.30).

| Metric                                                                     | Source                                   | Status                                                                                                               |
| -------------------------------------------------------------------------- | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Decode tok/s, prefill tok/s                                                | runtime timers                           | ✅ — but it is ~1 tok/s of a CPU path                                                                                |
| TTFT, inter-token p50/p95                                                  | runtime timers                           | ✅                                                                                                                   |
| Tokens in / out / total (turn · conversation · lifetime)                   | `Usage`                                  | ✅                                                                                                                   |
| Context used / budget, compaction events                                   | `ContextPlanner`                         | ✅                                                                                                                   |
| Host RSS                                                                   | `getrusage` (the `flm-cli` shim pattern) | ✅                                                                                                                   |
| GPU arena bytes, arena fragmentation                                       | `gpu-compute` heap                       | ⚠️ the heap reports it; there is nothing meaningful in it until **L13.2**                                            |
| Expert LRU hit rate, swaps/token                                           | `flm-stream::metrics`                    | 🔴 **blocked on L13.6** — streaming is not wired into decode                                                         |
| Prerouter hit rate                                                         | `flm-stream::metrics`                    | 🔴 **blocked on L13.6**                                                                                              |
| Bytes read/token, IO MB/s, IO queue depth                                  | `ExpertStore`                            | 🔴 **blocked on L13.6**                                                                                              |
| MoE picks: 24 × 128 heat-map, per-layer top-k ribbon, per-expert histogram | router indices                           | 🔴 **blocked on L13.5** — and see the sync rule below                                                                |
| GPU busy %, per-kernel ms breakdown                                        | timestamp queries (**VK-16**)            | 🔴 the query API exists (L1.30 is done) but **records nothing**, because `record_forward` dispatches nothing (L13.2) |
| CPU %, battery level, charging, thermal state                              | platform plugins (Dart)                  | ✅                                                                                                                   |
| Frame build / raster p50 · p95                                             | Flutter `SchedulerBinding`               | ✅                                                                                                                   |
| Dropped `Stats` / `Reasoning` events                                       | the §5.1 backpressure counter            | ✅ (once the sink exists)                                                                                            |

### 7.2 Visualisations

| Visualisation                | Form                                                                                                                  | Notes                                                                                                                                                             |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Expert heat-map**          | 24 rows × 128 columns, one cell per `(layer, expert)`, colour = selection frequency over a sliding window of N tokens | Drawn with a single `CustomPainter` writing into one `ui.Image` via `decodeImageFromPixels`, **not** 3,072 widgets. Updated at most 4 Hz regardless of token rate |
| **Sparklines**               | tok/s, inter-token latency, IO MB/s, RSS — a ring buffer of 120 samples each                                          | One `CustomPainter` per sparkline, `RepaintBoundary` around each                                                                                                  |
| **Per-layer routing ribbon** | 24 horizontal bands; within each, the top-8 chosen experts marked on a 128-wide axis for the current token            | The "what did this token actually do" view; only meaningful once L13.5 lands                                                                                      |
| **Kernel breakdown**         | Horizontal stacked bar of per-kernel ms                                                                               | Blocked with the VK-16 row above                                                                                                                                  |

### 7.3 Two hard rules

> [!WARNING]
> **(1) Telemetry adds no host↔GPU synchronisation.** Router indices and timestamps piggyback a sync the
> decode loop already performs — per docs/design/application*surface.md §19.7 and TODO L13.5, the loop already syncs top-k router
> indices per layer, so the heat-map rides along for free. If a metric would require a \_new* sync, that
> metric **does not exist**. There is no debug flag that turns it on, because it would then be used.
>
> **(2) The panel excludes its own cost.** Frame-time metrics are recorded from the message-list
> `RepaintBoundary`, not from the whole frame, and the panel's own build and raster are subtracted. A nerd
> panel that costs 8 % throughput and reports the degraded number teaches its users something false.

A third, quieter rule: the panel is **read-only**. No control in it changes runtime behaviour; anything
that does belongs in Settings, where it is visible to someone who is not looking at a graph.

### 7.4 Trace export

"Export trace" writes a JSON bundle in **the same schema `flm bench` emits** (L8.3b), so a field report
and a CI baseline are directly comparable and diffable.

```jsonc
{
  "schema_version": 1,
  "generated_at": "2026-09-13T01:49:34Z",
  "source": "app", // "app" | "bench" | "serve"
  "device": {
    "platform": "android", // macos | linux | windows | android | ios | web
    "os_version": "15",
    "cpu": "Snapdragon 8 Gen 3",
    "total_ram_bytes": 12884901888,
    "gpu": { "name": "Adreno 750", "vulkan_api_version": "1.3.274", "driver": "…" },
    "granted_features": ["subgroup_basic", "shader_int8", "timestamp_query"],
    "subgroup_size": 64,
    "max_storage_buffer_range": 4294967295,
  },
  "execution_path": "cpu_reference", // gpu_vulkan | cpu_reference | remote | mock
  "model": {
    "id": "edge0-8b",
    "spec": { "architecture": "BailingMoeV3ForCausalLM", "layers": 24, "experts": 128, "top_k": 8 },
    "quant": "4bit-affine-g64",
    "repacked": true,
  },
  "run": {
    "prompt_tokens": 312,
    "generated_tokens": 128,
    "duration_ms": 123456,
    "finish_reason": "stop",
  },
  "summary": {
    "decode_tok_s": 1.04,
    "prefill_tok_s": 18.2,
    "ttft_ms": 3812,
    "inter_token_ms_p50": 961.0,
    "inter_token_ms_p95": 1204.0,
    "peak_host_rss_bytes": 4407721984,
    "peak_gpu_bytes": 0,
    "expert_hit_rate": null,
    "bytes_read_per_token": null,
  },
  "frames": [
    {
      "t_ms": 0,
      "tok_s": 0.0,
      "rss_bytes": 1203400704,
      "gpu_bytes": 0,
      "expert_hit_rate": null,
      "io_mb_s": null,
      "frame_build_ms": 3.9,
      "frame_raster_ms": 6.1,
    },
  ],
  "blocked_metrics": [
    "expert_hit_rate",
    "bytes_read_per_token",
    "gpu_busy_pct",
    "kernel_breakdown",
  ],
  "notes": "expert/IO/GPU metrics unavailable: TODO L13.5/L13.6 and VK-16 wiring",
}
```

| Field                       | Rule                                                                                                                                                                                      |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `blocked_metrics`           | **Mandatory.** A metric that cannot be measured is `null` _and_ named here. It is never zero, and never omitted — a missing key reads as "we measured zero" to anyone diffing two bundles |
| Prompt / completion content | **Never included.** Not truncated, not hashed — absent. The schema has no field for it                                                                                                    |
| `execution_path`            | Mandatory. A bundle from the CPU path must be self-evidently from the CPU path                                                                                                            |
| Size                        | Frame history is capped; export writes at most `TRACE_MAX_FRAMES` samples, downsampled uniformly                                                                                          |

---

## 8. Platform integration

### 8.1 Android

| Concern              | Requirement                                                                                                                                                                                                                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Build                | `cargo-ndk` via the `rust_builder` plugin package; ABI `arm64-v8a` only (there is no 32-bit story for a 4 GB working set)                                                                                                                                                                                 |
| Min SDK              | API 29 (Android 10) per docs/design/application_surface.md §19.6                                                                                                                                                                                                                                          |
| **Vulkan gate**      | Vulkan **1.2** required. Query at launch; on 1.1-only devices show a plain-language screen ("this device reports Vulkan 1.1 — ferrisLM needs 1.2") and offer remote mode. **Never** attempt to run and crash                                                                                              |
| **16 KiB page size** | Android 15 devices may use 16 KiB pages. Every `.so` must be linked with `-Wl,-z,max-page-size=16384` (NDK r27+ does this by default; older NDKs do not). This interacts with `O_DIRECT` alignment in `flm-stream` — verify with `scripts/validate_android_harness.py` logic extended to the packaged APK |
| Background work      | Foreground service of type `dataSync` (Android 14+ requires the type declaration) with a persistent notification, plus `WorkManager` for downloads. Doze can still throttle the thread — the UI must never promise completion                                                                             |
| Storage              | Models live in app-specific external storage. **`O_DIRECT` requires a `repack`ed, 4096-byte-aligned file** ([TODO L8.3](../TODO.md)) or the kernel returns `EINVAL`                                                                                                                                       |
| Model acquisition    | Download → SHA-256 verify → **repack on device** (§9). Repack rewrites ~4.6 GB, so it needs a charging/disk check and is cancellable                                                                                                                                                                      |
| CI                   | `build-android-app`: `cargo-ndk` + `flutter build apk --debug`. A **compile gate**, not a test                                                                                                                                                                                                            |

> [!CAUTION]
> Android ships today only as a compile gate. docs/design/application_surface.md §20.3 hard-gates the actual Android milestone
> (M20) on L13 + L8.3 + L9.5: shipping an app with a 4.2 GB RSS CPU path onto a phone is not something we
> will do.

### 8.2 iOS / iPadOS

| Concern            | Requirement                                                                                                                                                                                                                                                                      |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU backend        | `WgpuDevice` (Metal through `wgpu`) is tried first on iOS by `crates/flm-ffi/src/mount/mod.rs`; MoltenVK is a fallback that is not linked today. If `L111.A.2` ever adopts it, it must be **statically linked** — dynamic framework loading is the desktop pattern               |
| Build              | `rust_builder` produces a static library; the Xcode project links `Metal`/`IOSurface`/`QuartzCore` (MoltenVK only if the `L111.A.2` fallback is adopted)                                                                                                                         |
| **Background GPU** | **Metal command submission from the background is not permitted.** Background generation _does not exist on iOS._ On `didEnterBackground`: finish the in-flight token, checkpoint, stop cleanly, show a resumable state, resume on foreground. Anything else is a crash or a lie |
| Memory ceiling     | The jetsam limit on a 6 GB device is well under the current 4.2 GB RSS plus the OS's own use. Until L9.5 passes, iOS `LocalBackend` is **not viable** and the app must default to remote mode there                                                                              |
| `BGTaskScheduler`  | Usable for downloads only (~30 s slices), never for generation                                                                                                                                                                                                                   |

### 8.3 Desktop (macOS · Linux · Windows)

| Concern        | Requirement                                                                                                                                                   |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Backend        | `LocalBackend`; Vulkan 1.2 (MoltenVK on macOS)                                                                                                                |
| Primary target | macOS on Apple Silicon — it is the development platform and the `integration_test` runner                                                                     |
| Packaging      | The Vulkan loader is a runtime dependency on Linux; the capability screen must distinguish "no loader" from "no device"                                       |
| Windows        | Untested. Listed as supported by docs/design/application_surface.md §19.6 on the strength of Vulkan portability; treat as unverified until a CI runner exists |

### 8.4 Web (`Mode A` Remote Client + `Mode B` In-Browser WebGPU Engine)

> [!IMPORTANT]
> **Dual-mode web architecture ([`docs/design/web_engine.md`](design/web_engine.md)).** The browser build supports two explicit modes selected by capability probe (`WebGpuCapabilityStatus`): **Mode A (Remote Client)** connecting over Fetch SSE / WSS to `flm-serve` or cloud tiers, and **Mode B (In-Browser Engine)** executing `flm-engine` locally on a Dedicated Worker via `gpu_compute::wgpu` + `flm-web` (`WebLocalBackend` + `OpfsSource` + `OpfsHandleMultiplexer`).

| Concern                  | Requirement                                                                                                                                                      |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What is compiled to wasm | `flm-ffi` + `flm-chat` + `flm-agent` + `flm-serve` (feature `client`) only. `tokio` with `features = ["sync", "macros"]`                                         |
| Build                    | FRB v2's web support (`flutter_rust_bridge_codegen build-web`, version-dependent) emits the wasm the Flutter web build loads                                     |
| **CORS**                 | `flm-serve` needs `--cors-origin https://<the app origin>` — exactly one origin. `*` is only permitted when no API key is configured, and never with credentials |
| Transport                | WSS for the `ChatEvent` protocol; plain `ws://`/`http://` to a non-loopback host is refused unless explicitly allowed                                            |
| Why it matters           | Web is the CI-friendly **full-UI** test target (§10, level F): same widgets, same `ChatApp`, same protocol, no GPU runner required                               |

---

## 9. Model management (`flm-get`)

```mermaid
sequenceDiagram
    participant U as User (App UI / CLI)
    participant D as Dart (model manager)
    participant F as flm-ffi
    participant M as ChatApp / ModelCatalogue
    participant H as flm-get::HubClient
    participant N as Network (HF / Mirror)
    participant FS as Disk

    U->>D: Install "Edge0/Edge0-35B-A3B-preview" (19.7 GB, 4 shards)
    D->>F: downloadModel(id) -> Stream<DownloadProgress>
    F->>M: app.download_model(id, callback)
    M->>H: HubClient::download_repo(source, target_dir)
    H->>FS: check .flm_verified.json & existing file size + SHA-256
    H->>FS: create .downloading marker
    loop per file in repo tree (config, tokenizer, model-00001..00004.safetensors)
        H->>N: GET / Range: bytes=<resumed_offset>-
        loop every chunk
            N-->>H: bytes
            H->>H: streaming SHA-256 update & append to <file>.part
            H-->>M: HubProgress { phase: Downloading, done_bytes, total_bytes, bytes_per_s }
            M-->>D: DownloadProgress::Downloading { ... }
        end
        H->>H: verify final SHA-256 digest against LFS oid
        alt checksum mismatch
            H->>FS: unlink <file>.part, write .failed marker
            H-->>D: DownloadProgress::Failed(ChecksumMismatch { expected, got })
        end
        H->>FS: atomic rename <file>.part -> <file>
        H->>FS: record file size + SHA-256 in .flm_verified.json
    end
    H->>FS: remove .downloading marker
    M-->>D: DownloadProgress::Ready { path, bytes_on_disk }
    D-->>U: model becomes selectable
    U->>D: Delete model
    D->>F: deleteModel(id)
    F->>M: refcount attachments/none; unlink directory
    M-->>D: removed, N bytes freed
```

| Rule                       | Detail                                                                                                                                                                                                                                                              |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Provider-agnostic URLs** | `flm-get::HubSource::parse` resolves full Hugging Face tree URLs (`https://huggingface.co/owner/repo/tree/rev`), shorthand IDs (`owner/repo@rev`), custom mirrors (`https://...`), and curated short aliases (`edge0-8b`, `edge0-35b`)                              |
| **Sharded Safetensors**    | Multi-shard repositories (`model.safetensors.index.json` + `model-00001-of-00004.safetensors`) are downloaded shard-by-shard and opened via `flm-safetensors::ShardedSource`, which mmaps each shard read-only rather than concatenating or duplicating them in RAM |
| **Resumable HTTP Range**   | Partial downloads live in `<filename>.part`. Resuming queries `.part` size, hashes the existing prefix on disk, and sends `Range: bytes=<offset>-` (`206 Partial Content`). Killing the app/CLI mid-download never restarts from zero                               |
| **Streaming LFS Checksum** | SHA-256 is computed on the fly while streaming chunks to disk (without re-reading multi-GB files). A mismatch deletes `<filename>.part` and sets `.failed`. Verified files are cached in `.flm_verified.json`                                                       |
| **L34 wiring status**      | No longer "future". Every L34 item is checked off in `TODO.md`; the per-item verdict, including where the checkbox overstates what landed, is in §9.1 below                                                                                                         |
| **Deletion**               | Refuses while a turn is in flight against that model; frees the directory and reports the byte count                                                                                                                                                                |
| **No `/api/pull`**         | The server's Ollama-compatible pull endpoint is deliberately stubbed to an error unless explicit admin pull auth is configured. Models come from the app or from `flm download`                                                                                     |

### 9.1 L34 & L103/L104 Acquisition Status

All `L34` acquisition capabilities (`ShardedSource`, `HubClient::download_repo`, `statvfs` pre-flight check, `StreamingBundleIngestor` `1.00x` disk-space `16,384-byte` `EXPERT_BUNDLE_PACKED` alignment, and `.repack.cursor` sliding-timeout resumption `L103.A.1` / `L104.E.1`) are implemented in `crates/flm-get` and `crates/flm-safetensors`.

### 9.2 Dynamic Hugging Face Hub Discovery & Parameter-Size Filtering (`flm-get`, Track `L99`)

Beyond curated/pinned aliases (`edge0-8b`, `edge0-35b`), `crates/flm-get` provides a strongly-typed
discovery engine over the Hugging Face Hub OpenAPI (`GET /api/models` and `GET /api/models/{owner}/{repo}`)
so both `flm-cli` and Flutter (`ModelManagerScreen` & `OnboardingWizardModal`) can search, filter, and install
live Hub checkpoints without hardcoded Dart/CLI model lists:

1. **Query & Sort Domain Model (`crates/flm-get/src/search.rs`, `crates/flm-get/src/types.rs`, `crates/flm-get/src/client/mod.rs`)**:
   - `HubSearchQuery`: structured query builder emitting `GET /api/models` with `search`, `author`, `filter` tags (`safetensors`, `mlx`, `gguf`, `text-generation`, `image-text-to-text`), `sort` (`HubSortOrder::{Trending, Downloads, Likes, LastModified}` mapping to `trendingScore`, `downloads`, `likes`, `lastModified`), `direction=-1`, `limit`, and `expand[]=safetensors&expand[]=likes&expand[]=downloads&expand[]=trendingScore&expand[]=siblings&expand[]=tags&expand[]=pipeline_tag&expand[]=config`.
   - `ModelSizeBucket`: strongly-typed parameter-count filter buckets with exact `[min_params, max_params]` bounds in billions of parameters:
     - `All` (`0..=u64::MAX`), `Sub1B` (`< 1.2B`), `B1To3` (`1.2B..=3.2B`), `B3To5` (`3.2B..=5.5B` — canonical **"4B"** bucket for trending 4B models), `B7To10` (`6.5B..=10.5B` — **"8B"** bucket), `B10To20` (`10.5B..=20.5B`), `Over20B` (`> 20.5B`), and `Custom { min_params, max_params }`.
2. **Parameter Count & Compatibility Extraction (`HubModelSummary`)**:
   - Extracts exact parameter count from `safetensors.total` (or sum of `safetensors.parameters` map values), falling back to repository parameter-size tags (`4B`, `8B`, `3B`) or repo name regex when `safetensors` metadata is omitted by a mirror.
   - Evaluates `FlmCompatibilityVerdict` (`Supported { arch }`, `SupportedQuantized { arch, bits }`, `InspectRequired`, `Unsupported { reason }`) from `config.model_type` / `architectures` and sibling filenames (`*.safetensors`).
3. **Single Source of Truth Across CLI, FFI & Flutter**:
   - `flm-cli`: `flm download --search <query> --size <bucket> --sort <trending|downloads|likes|recent> [--limit N]` lists matching Hugging Face models with parameter count, downloads, trending score, compatibility badge, and interactive/direct pull.
   - `flm-ffi` & Flutter (`HubExplorerPanel`): exposes `search_hub_models(HubSearchRequestDto)` and `list_model_size_buckets()` over FRB so `ModelManagerScreen` and `OnboardingWizardModal` (`OnboardingPathway.huggingFace`) render dynamic `ModelSizeBucket` filter chips (e.g. `All`, `<1B`, `1B–3B`, `4B`, `8B`, `10B–20B`, `20B+`), sort pills (`Trending`, `Downloads`, `Likes`, `Recent`), search bar, and one-click download/cancel with zero hardcoded repository strings in Dart.

---

## 10. Testing

Levels mirror docs/design/application_surface.md §20.1. Everything except E and H runs without a GPU and without real weights.

This table describes the **intended** ladder. The end-to-end acceptance procedure that must actually be
executed before the app can be called working is the `A0…A9` ladder in
[`docs/app_verification.md`](app_verification.md) §2–§12; the Android leg is
[`docs/android.md`](android.md) §6. Where the two disagree, `app_verification.md` is the measured one.

| Level                      | Scope                                                                                                                                                                       | Command                                                              | Runner       | Status (measured 2026-09-17)                                                                                                                                  |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **C. FFI contract**        | Rust-side `flm-ffi` tests (mirroring, error mapping, sink-drop cancellation) + Dart unit tests against a `MockBackend`-backed library                                       | `cargo test -p flm-ffi`, `flutter test`                              | every PR     | Partial. `flutter test` in `app/` reports `+338: All tests passed!`. None of the nine §10.1 tests exist                                                       |
| **D. Widget + golden**     | Message list, coalescing (§5.3), tool cards, approval flow, branch switcher, nerd panel, text scale 1.0/2.0, light/dark                                                     | `flutter test`                                                       | every PR     | Partial. Widget tests exist (e.g. `app/test/features/model/model_manager_test.dart` asserts all 5 `ExecutionPath` banners). Only 4 `.raw` baselines exist     |
| **F. Web e2e**             | Flutter web + `chromedriver` against a local `flm-serve` with `MockBackend`                                                                                                 | `flutter drive --driver=… --target=integration_test/… -d web-server` | every PR     | `app/integration_test/web_e2e_test.dart` exists. No `chromedriver` run has been performed on this host                                                        |
| **E. Desktop integration** | **[Specified.]** `integration_test` driving the real `LocalBackend` with the **tiny synthetic model** ([`gen_tiny_hf_fixture.py`](../scripts/gen_tiny_hf_fixture.py), L9.2) | `flutter test integration_test`                                      | macos-14     | **Not what the code does.** `app/integration_test/desktop_e2e_test.dart:24` constructs `MockScriptedBackend()`. No `LocalBackend` is reachable from Dart (§0) |
| **G. Mobile smoke**        | Android emulator: build, launch, one mocked turn                                                                                                                            | nightly                                                              |              | Blocked. See [`docs/android.md`](android.md) §2.4 (two build blockers) and §6 (the procedure to run once unblocked)                                           |
| **H. Real model**          | Opt-in only, `FLM_TEST_REAL_WEIGHTS=1`                                                                                                                                      | manual / scheduled                                                   | `test-model` | Not run on this host. `models/edge0-8b/` contains no `model-*.safetensors` shards; `models/edge0-35b/` has 4 shards                                           |

> [!CAUTION]
> Level E is the load-bearing level in this ladder — it is the only one that would prove Dart can drive
> real inference. It currently proves nothing about the engine, because the backend it drives is a Dart
> mock. Closing `FLM-APP-1` (native library) and `FLM-APP-4` (Dart → `configureBackend`) is a precondition
> for Level E meaning what this table says it means.

### 10.1 Tests that must exist

> [!IMPORTANT]
> **None of the nine tests below exist yet.** Measured:
> `grep -rlE 'test_(sink_drop_cancels_turn|terminal_event_always_emitted|delta_coalescing_one_rebuild_per_frame|backpressure_drops_stats_first|utf8_never_split|execution_path_banner_visible|approval_blocks_one_call_only|panic_maps_to_chat_error|blocked_metrics_are_null_and_named)' app crates`
> returns no files. This is a specification of required coverage, not an inventory. `FLM-APP-5`,
> `FLM-APP-14`, `FLM-APP-16` and `FLM-APP-19` cover the subset that is independently actionable today.

| Test                                          | Pins                                                                                                     |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `test_sink_drop_cancels_turn`                 | Dropping the Dart subscription fires the `CancelToken` within one token boundary (§3.4)                  |
| `test_terminal_event_always_emitted`          | Every path — success, error, cancel, panic — ends with exactly one `Done` or `Error`                     |
| `test_delta_coalescing_one_rebuild_per_frame` | 500 scripted deltas → ≤ 1 message-list rebuild per 16 ms of stream time                                  |
| `test_backpressure_drops_stats_first`         | Under a full sink, `Stats` then `Reasoning` are dropped; `Delta`/`Done` never are                        |
| `test_utf8_never_split`                       | A scripted stream of byte-fallback tokens never produces invalid UTF-8 on the Dart side                  |
| `test_execution_path_banner_visible`          | Golden test: with `ExecutionPath::CpuReference`, the banner is present in a **release-mode** widget tree |
| `test_approval_blocks_one_call_only`          | A pending approval does not stall other tool calls in the same turn                                      |
| `test_panic_maps_to_chat_error`               | A deliberately panicking test-only api function surfaces as a typed `ChatError`, not a `PanicException`  |
| `test_blocked_metrics_are_null_and_named`     | Trace export never reports `0` for an unmeasurable metric (§7.4)                                         |

### 10.2 Keeping tests inside the RAM budget

Golden rule 4 — **< 1 GB peak RSS for the default suite, no OOM, ever** — applies unchanged here, and this
track has three new ways to violate it:

| Risk                                                             | Mitigation                                                                                                              |
| ---------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| A test loading real weights                                      | `MockBackend` is the **default** everywhere. Real weights only behind `FLM_TEST_REAL_WEIGHTS=1` in the `test-model` job |
| Level E loading the 8B model                                     | Level E uses the **tiny synthetic model** (a few MB) exclusively                                                        |
| A leaked `flm-serve` or `chromedriver` child process             | Every spawned process is owned by a guard that kills it on drop, including on test failure. Servers bind **port 0**     |
| A leaked `tokio` runtime per test                                | One shared runtime fixture (`OnceLock`), not one per test                                                               |
| A `ChatApp` store filling the test machine                       | `tempdir` per test, removed on drop; the store has size caps in test config                                             |
| Flutter golden images bloating the repo                          | Goldens are generated at a fixed device size; no full-page screenshots of long conversations                            |
| The heat-map allocating 3,072 widgets per frame in a widget test | The painter is unit-tested against a pixel buffer, not through the widget tree                                          |

### 10.3 Full-UI Visual & Behavioural Verification Harness (L19.11–L19.20)

See [`docs/app_verification.md`](app_verification.md) for full architectural specifications, fixture schemas, and baseline diffing workflows.

| Component                     | Implementation                                                    | Invariants                                                                                                                                                                                                                 |
| ----------------------------- | ----------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Scenario Fixtures**         | `app/integration_test/fixtures/*.json`                            | **22 files measured** (`ls app/integration_test/fixtures/*.json \| wc -l` → `22`): 15 base scenarios + 7 `e2e_*` scenarios, covering streaming, branching, tool execution, approvals, reasoning blocks, and hostile inputs |
| **Verification Matrix**       | 12 cells (3 breakpoints $\times$ 2 themes $\times$ 2 text scales) | Evaluates desktop ($1280\times 800$), tablet ($820\times 1180$), and mobile ($390\times 844$) under Light/Dark and $1.0\times$/$2.0\times$ scaling                                                                         |
| **Automated "Looks Good"**    | `app/integration_test/checks/`                                    | Automated WCAG AA contrast ratio checks, minimum $48\text{ dp}$ tap targets, and RenderFlex layout overflow prevention                                                                                                     |
| **Pixel Diffing & Baselines** | `app/integration_test/diffing/`                                   | Pixel diff engine generating 3-panel triptychs (`baseline \| actual \| diff`) on mismatch against tolerance specs. **4 `.raw` baselines exist**, all for `empty_state` — see the caution below                             |
| **Review Reports**            | `app/integration_test/reporting/`                                 | Emits self-contained Markdown contact sheet (`ui_verification_report.md`) with matrix tables and honesty disclaimer                                                                                                        |
| **Coverage Gate**             | `python3 scripts/check_ui_coverage.py`                            | Enforces 100% scenario coverage across all L18 UI feature specifications (L18.7–L18.25)                                                                                                                                    |
| **Memory Budget**             | Memory ceiling $< 500\text{ MB}$ peak RSS                         | **[Specified — uninstrumented.]** The suite is CPU/mock-backed and runs headless with no GPU requirement, but no test asserts the 500 MB ceiling; `FLM-APP-22`                                                             |

> [!CAUTION]
> The harness machinery exists; the **baseline corpus does not**. Measured:
> `ls app/integration_test/baselines/` lists exactly four files —
> `empty_state_empty_state_rendered.raw`, `…_desktop_light_1.0.raw`, `…_mobile_light_2.0.raw`,
> `…_tablet_dark_1.0.raw`. A pixel-diff gate with four baselines for one scenario cannot detect a visual
> regression in any other scenario. Populating it is `FLM-APP-18`.

---

## 11. Privacy and security

| Control                            | Rule                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Local-only by default**          | In local mode the app makes **zero** network requests. Not an analytics ping, not a font fetch, not an update check. This is testable: level D asserts the HTTP client is never constructed in local mode                                                                                                                                                                                                                           |
| **No telemetry**                   | There is no analytics SDK, no crash reporter that phones home, no unique install ID. Diagnostics leave the device only when the user exports a trace and chooses where it goes                                                                                                                                                                                                                                                      |
| **Trace exports carry no content** | Per §7.4 the schema has no field for prompts or completions                                                                                                                                                                                                                                                                                                                                                                         |
| **Tool permissions**               | `Pure` / `ReadLocal` / `WriteLocal` / `Network` / `Dangerous`. Approval is per-call by default; "allow for this chat" is scoped to the conversation; blanket grants exist only in Settings. `shell` is **not compiled into mobile builds** and is never auto-approvable                                                                                                                                                             |
| **Filesystem sandbox**             | Tools resolve paths against one canonicalised root, re-checked **after** symlink resolution. Paths come from Dart at `init_app` and the Rust side refuses anything that escapes them                                                                                                                                                                                                                                                |
| **Network tools**                  | Host allowlist; no loopback, link-local or cloud-metadata addresses (SSRF); size cap; redirect cap; text content types only                                                                                                                                                                                                                                                                                                         |
| **Prompt injection**               | Tool results enter as `role: tool` and are never treated as instructions. A `Network` → `WriteLocal` chain requires a **fresh** approval. Every tool card shows provenance                                                                                                                                                                                                                                                          |
| **Keystore**                       | **[Specified — not implemented.]** Remote API keys and search-provider keys must live in the platform keystore (Keychain / Android Keystore / libsecret), never in the conversation store, never in `SharedPreferences`, never in a log. `flutter_secure_storage` is **not** a dependency: `app/pubspec.yaml` lists only `flutter`, `flutter_rust_bridge`, `flutter_riverpod`, `freezed_annotation`, `web`. Tracked by `FLM-APP-10` |
| **At rest**                        | Plaintext on desktop by default; optional encryption on mobile with a keystore-held key. Attachments are content-addressed by SHA-256 with refcounts                                                                                                                                                                                                                                                                                |
| **Remote transport**               | `RemoteBackend` **refuses plain `http://`/`ws://` to a non-loopback host** unless the user passes an explicit insecure-transport override, which the UI labels as insecure and does not remember silently                                                                                                                                                                                                                           |
| **Log hygiene**                    | Prompts and completions are never logged above `trace`; `trace` prints a redaction notice first. API keys are never logged at any level. `log_stream` inherits the same filter — bridging `tracing` to Dart must not become a content leak                                                                                                                                                                                          |
| **Dependencies**                   | FRB, `tokio`, `reqwest` and every transitive addition go through the dependency scanner and `cargo deny` **before** they enter any `Cargo.toml` or `pubspec.yaml`                                                                                                                                                                                                                                                                   |

---

## 12. What is version-dependent, and what is simply unknown

Stated plainly, per golden rule 14 (brutal honesty, carry the receipts):

| Claim                                                                                                                     | Confidence                                                                                                                       |
| ------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `cargo install flutter_rust_bridge_codegen`, `… create <app>`, `flutter run`                                              | High — these are the commands in docs/design/application_surface.md §19.1 and have been stable across FRB v2                     |
| `flutter_rust_bridge.yaml` key names (`rust_input`, `rust_root`, `dart_output`, `dart_entrypoint_class_name`, `full_dep`) | Medium — correct for FRB v2.x, but the accepted _forms_ of `rust_input` changed within v2. **Verify against the pinned version** |
| `StreamSink<T>` → Dart `Stream<T>`, sink closes on drop, `add` fails after cancellation                                   | Medium-high — the v2 model. The exact return type of `add` has changed across v2 minors                                          |
| `#[frb(mirror(T))]`, `#[frb(opaque)]`, `#[frb(sync)]` semantics                                                           | Medium-high                                                                                                                      |
| Web support via a `build-web` codegen step                                                                                | Medium — exists in FRB v2; the invocation is version-dependent                                                                   |
| Every performance number attributed to the current engine                                                                 | **No figure is quoted in this document.** No engine benchmark has been executed on this host; see §12.2                          |
| Every performance number attributed to the _app_                                                                          | **None are quoted, deliberately.** The frame budget in §5.2 is a design target, not a measurement                                |

### 12.1 Implemented / specified / stub matrix

An earlier revision of this table claimed "Everything about `flm-ffi` and `app/` behaviour — **Zero — none
of it exists.**" That is no longer true and contradicted §0 and §3.1 of this same document. The verified
state, component by component:

| Component                               | State           | Evidence                                                                                                                                                                                          |
| --------------------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `flm-ffi` API functions                 | **Implemented** | 32 `#[frb]`-exported functions inventoried in §3.1 with `file:line` for each                                                                                                                      |
| `flm-ffi` DTO mirroring                 | **Implemented** | `crates/flm-ffi/src/api/dto.rs` (236 lines); `ExecutionPath` 5 variants at `dto.rs:47`                                                                                                            |
| `flm-ffi` as a loadable native library  | **Missing**     | `crates/flm-ffi/Cargo.toml` declares no `[lib] crate-type`, so cargo emits only an `.rlib`; see §0 and `FLM-APP-1`                                                                                |
| `configure_backend` `Local` arm         | **Implemented** | `crates/flm-ffi/src/api/app/mod.rs:78-109` builds `gpu_compute::vulkan::Context` → `flm_engine::Engine::load` → `flm_runtime::LocalBackend::from_engine`                                          |
| `configure_backend` `Remote` arm        | **Stub**        | `crates/flm-ffi/src/api/app/mod.rs:110-114` returns `ChatError::Internal { "Remote backend not yet implemented" }`                                                                                |
| `configure_backend` wasm32 `Local` arm  | **Stub**        | `crates/flm-ffi/src/api/app/mod.rs:101-108`                                                                                                                                                       |
| Any Dart call into `configure_backend`  | **Absent**      | `grep -rn 'configureBackend' app/lib --include='*.dart'` → 0 matches                                                                                                                              |
| Flutter widget layer                    | **Implemented** | 338 tests pass; see §0                                                                                                                                                                            |
| Flutter ↔ real Rust engine path        | **Never run**   | `app/lib/main.dart:31-37` swallows `RustLib.init()` failure in `catch (_)` and never calls `initApp`                                                                                              |
| `MockBackendService` path               | **Implemented** | selected at `app/lib/src/core/services/backend_service_provider.dart:17-26`                                                                                                                       |
| `RemoteBackendService` path             | **Implemented** | selected at `app/lib/src/core/services/backend_service_provider.dart:28-33`; 565 lines of direct HTTP, bypassing `BackendRouter`                                                                  |
| Responsive 2-column compact left panels | **Implemented** | `ConversationRail` (`isCompact` 36dp single-row header) and `SettingsScreen` (`200.0 dp` compact category pane in `600..1024 dp`); tested in `app/test/features/layout/adaptive_layout_test.dart` |
| Everything under §6 (UI/UX spec)        | **Specified**   | Per-screen wireframes are design intent; only the screens named in §0 have widget tests                                                                                                           |
| Everything under §10.1                  | **Specified**   | None of the nine named tests exist in `app/` today; see §10.1                                                                                                                                     |

### 12.2 Numbers deliberately not stated

This host is a CPU-only Linux x86_64 VM with the Mesa Lavapipe software ICD
(`/usr/share/vulkan/icd.d/lvp_icd.json`) and no discrete GPU, no Apple Silicon and no physical handset.
Therefore this document quotes **no** tok/s, ttft, watt or GB/s figure for any target. Where a number would
otherwise belong, the placeholder is written explicitly:

| Target                         | Placeholder                     |
| ------------------------------ | ------------------------------- |
| Discrete/integrated mobile GPU | `[Pending Physical GPU Target]` |
| macOS / iOS on Apple Silicon   | `[Pending Apple Silicon]`       |
| Android phone                  | `[Pending Android Handset]`     |

The JSONC sample in §7.4 is a **schema illustration**; its numeric values are placeholders that show field
types, not measurements (§7.4 states this inline).

**Before writing any code in this track**, re-read the `DESIGN.md` §15 honesty gate and confirm the FRB
commands against `flutter_rust_bridge_codegen --help` for the version you are about to pin. Then update
this section with what you actually found.
