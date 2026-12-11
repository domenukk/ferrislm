# ferrisLM Application Acceptance & Verification Plan

This document is **the executable acceptance procedure for the ferrisLM application**. It has two halves:

- **Part I — The Acceptance Ladder (§3–§12).** An ordered sequence of gates `A0 … A9`. Each gate names the
  literal command to run, the observable outcome that constitutes a pass, and the file that must change if
  it fails. A reviewer who runs `A0` through `A9` and sees every gate green has proof the app works; nothing
  weaker counts.
- **Part II — The Visual & Behavioural Harness (§13–§20).** The specification of the deterministic
  screenshot/assertion harness in `app/integration_test/` that gate `A2` drives.

## 0. Ownership boundary and evidence rules

| Document                              | Owns                                                                                                                                   |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `docs/app_verification.md`            | **This file.** The acceptance ladder, the harness architecture, the test inventory, and the list of tests that do not yet exist.       |
| [`docs/app.md`](app.md)               | The FFI seam (`crates/flm-ffi`), bridge mechanics, threading, streaming, the core chat screens, nerd stats, model management, privacy. |
| [`docs/app_studio.md`](app_studio.md) | Studio surfaces above the chat chassis: artifacts, WebView sandbox, projects, queueing, reader mode, time travel, change review.       |
| [`docs/android.md`](android.md)       | Android toolchain, cross-compilation, 16 KiB page alignment, emulator/AVD procedure. Gate `A9` defers to it.                           |

Every claim below carries one of these tags:

- **[Measured]** — a command was run on this host; the command line and its output are quoted.
- **[Cited]** — traceable to a `path:line` that was read.
- **[Specified]** — a design intention that is **not implemented**.
- **[Pending Android Handset]** / **[Pending Physical GPU Target]** / **[Pending Apple Silicon]** — a number
  that cannot be obtained on this host and must not be invented.

---

## 1. The host this plan was written on

[Measured] `uname -m` / toolchain probe, 2026-09-17:

| Property                            | Value                                                                                         |
| ----------------------------------- | --------------------------------------------------------------------------------------------- |
| OS / arch                           | Linux x86_64                                                                                  |
| GPU                                 | **None.** Mesa Lavapipe software Vulkan only (`/usr/share/vulkan/icd.d/lvp_icd.json` present) |
| `flutter`                           | 3.24.5 stable, Dart 3.5.4                                                                     |
| `dart`                              | 3.5.4                                                                                         |
| `adb`                               | `/usr/bin/adb`                                                                                |
| `cargo-ndk`                         | `~/.cargo/bin/cargo-ndk`                                                                      |
| `emulator`                          | **MISSING**                                                                                   |
| `avdmanager`                        | **MISSING**                                                                                   |
| `sdkmanager`                        | **MISSING**                                                                                   |
| `vulkaninfo`                        | **MISSING** (`bash: vulkaninfo: command not found`)                                           |
| `ANDROID_HOME` / `ANDROID_NDK_HOME` | both unset                                                                                    |
| `~/Android/Sdk`                     | contains only `system-images/`; `ndk/` and `cmdline-tools/` are empty                         |
| Android devices                     | **Two Cuttlefish AVDs are attached over adb** — see below                                     |

[Measured] `adb devices -l`:

```text
127.0.0.1:6520  device product:cf_x86_64_phone model:Cuttlefish_GMS_x86_64 device:vsoc_x86_64 transport_id:1
127.0.0.1:6521  device product:cf_x86_64_phone model:Cuttlefish_GMS_x86_64 device:vsoc_x86_64 transport_id:21934
```

[Measured] Probed via `adb -s 127.0.0.1:6520 shell`: `x86_64` native ABI, API level 37,
`MemTotal: 3962228 kB` (≈ 3.78 GiB) with `MemAvailable: 1989332 kB` (≈ 1.90 GiB), 4 cores, `/data` 3.9 G
with 2.6 G free, Vulkan 1.3.0 compute available through the **Pastel CPU ICD** (no hardware GPU). Full
probe transcript and the tier mapping are in [`docs/android.md`](android.md) §4.2–§4.3.

> [!CAUTION]
> **No physical Android handset was used, no APK was built or installed, no iOS device or Apple Silicon
> machine was available, and no discrete GPU was present.** The two Cuttlefish AVDs above are
> software-rendered x86_64 virtual devices: they can prove that code links, loads and launches, and nothing
> about how fast it runs. Gate `A9` below is therefore written as a procedure, not as a result. Any tok/s,
> TTFT, watt or thermal figure for Android, iOS or a discrete GPU in this repository is a placeholder by
> construction.

---

## 2. Current blocking defect: the Rust native library is never built

This is the single fact that decides how much of the ladder can pass today, so it is stated before the
gates rather than buried inside one.

| Evidence                                                                                                                                                                                                            | Consequence                                                                                                              |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| [Cited] `crates/flm-ffi/Cargo.toml` has **no `[lib] crate-type`** section (the file is 39 lines; `[package]`, `[dependencies]`, target-gated deps, `[dev-dependencies]`, `[lints]`).                                | `cargo build -p flm-ffi` emits an **rlib only**. No `cdylib`, no `staticlib`.                                            |
| [Measured] `find target -maxdepth 3 -name 'libflm_ffi*'` → only `.rlib` and `.rmeta` files under `target/debug/deps/`. `ls target/debug/*flm_ffi*` → `No such file or directory`.                                   | There is no `libflm_ffi.so` anywhere in the tree.                                                                        |
| [Measured] `ls app/rust_builder` → `No such file or directory`.                                                                                                                                                     | The `flutter_rust_bridge` cargokit plugin package that normally drives the per-platform native build **does not exist**. |
| [Cited] `app/android/app/build.gradle` (60 lines) declares `compileSdk 35`, `ndkVersion "27.0.12077973"`, `minSdk 29`, `abiFilters 'arm64-v8a'` — but contains **no `cargo ndk` invocation and no `jniLibs` task**. | An APK built today ships no Rust code.                                                                                   |
| [Cited] `app/linux/CMakeLists.txt` contains no reference to `flm_ffi`, `cargo`, or `rust`.                                                                                                                          | A Linux desktop bundle built today ships no Rust code.                                                                   |
| [Cited] `app/lib/main.dart:31-37` wraps `await RustLib.init()` in `try { … } catch (_) { /* Graceful fallback for mock testing environments */ }`.                                                                  | The load failure is **swallowed silently**. The app starts and looks fine.                                               |
| [Cited] `app/lib/src/core/services/backend_service_provider.dart:28-35` falls through to `RemoteBackendService` on web/remote and `FrbBackendService` otherwise.                                                    | On Linux desktop the app selects `FrbBackendService`, whose every call reaches a bridge that was never initialised.      |

**Therefore: the Flutter app has never executed a single line of `flm-chat` on this host.** Everything that
currently passes runs against `MockBackendService` or `MockScriptedBackend`. Gates `A3`, `A4b`, `A5`, `A6`,
`A7`, `A8` are all downstream of fixing this; see `FLM-APP-1`.

---

## 3. Gate A0 — Preflight: prove the toolchain exists

```bash
rustup show active-toolchain
cargo --version
flutter --version
dart --version
adb version
command -v cargo-ndk emulator avdmanager || echo "MISSING ANDROID TOOLING"
```

**Pass:** `flutter --version` reports ≥ 3.24.0 (the floor declared in `app/pubspec.yaml:8`,
`flutter: '>=3.24.0'`) and `dart --version` reports ≥ 3.5.0 (`app/pubspec.yaml:7`).

[Measured] On this host: `Flutter 3.24.5 • channel stable`, `Tools • Dart 3.5.4`. **A0 passes.**

**Fail action:** install the SDK; do not proceed. Every later gate produces meaningless output without it.

---

## 4. Gate A1 — Rust workspace gates

```bash
just lint        # the full CI-parity gate chain; see the justfile recipe list below
just test        # cargo test --workspace
just check-frb   # python3 scripts/check_frb_generated.py — FRB version equality
```

[Cited] `justfile:13` composes `lint` from exactly these recipes:
`check-no-source-includes check-entrypoint-wiring check-dependencies fmt-check check-naming flutter-fmt-check flutter-lint clippy doc shellcheck check-layering check-no-allows check-no-manual-tool-schemas check-wgsl check-no-inline-wgsl check-no-inline-prompts check-shader-duplication check-descriptors check-workgroup-size check-workgroup-limits check-file-lengths check-no-abs-paths check-docs check-ui-coverage check-hygiene check-frb lint-toml lint-json lint-md check-design-coverage`.

The app-relevant subset, with the real recipe names and bodies:

| Recipe              | Body ([Cited] `justfile`)                                                                    | What it proves                                                      |
| ------------------- | -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `app-test`          | `cd app && {{flutter}} test` (`justfile:173-174`)                                            | The Dart unit/widget/golden suite                                   |
| `app-lint`          | `cd app && {{dart}} analyze && {{dart}} format --set-exit-if-changed .` (`justfile:177-178`) | Zero analyzer diagnostics, canonical formatting                     |
| `flutter-lint`      | `cd app && {{flutter}} analyze` (`justfile:181-182`)                                         | Same, via the Flutter wrapper; part of `just lint`                  |
| `flutter-fmt-check` | `cd app && {{dart}} format --output=none --set-exit-if-changed .` (`justfile:185-186`)       | Formatting only                                                     |
| `app-run`           | `cd app && flutter run` (`justfile:161-162`)                                                 | Launches on the default device                                      |
| `app-web`           | `cd app && flutter run -d chrome` (`justfile:165-166`)                                       | Launches the web build                                              |
| `app-gen`           | `python3 scripts/check_frb_generated.py` (`justfile:169-170`)                                | **Misnamed** — it checks, it does not generate. See `FLM-APP-9`     |
| `check-ui-coverage` | `python3 scripts/check_ui_coverage.py` (`justfile:157-158`)                                  | Every `L18.7 … L18.25` feature has a registered scenario checkpoint |
| `check-frb`         | `python3 scripts/check_frb_generated.py` (`justfile:153-154`)                                | FRB codegen/crate/package version equality                          |

> [!IMPORTANT]
> There is **no `justfile` recipe that builds the app for any platform.** No `app-build-linux`, no
> `app-build-apk`, no `app-integration`, no `app-emulator`. [Measured] `grep -n '^[a-z0-9-]*[ :]' justfile`
> lists 40 recipes and none of them invoke `flutter build`. Creating them is `FLM-APP-2`.

---

## 5. Gate A2 — Flutter static analysis and the widget/unit suite

```bash
just app-lint            # dart analyze + dart format --set-exit-if-changed
just app-test            # flutter test
python3 scripts/check_ui_coverage.py
```

**Pass:** `flutter test` prints `All tests passed!` and `dart analyze` prints `No issues found`.

[Measured] Run twice on this host from `app/`:

```text
$ flutter test
00:45 +338: All tests passed!
```

Both runs reported `+338`. **A2 passes with 338 tests.**

> [!WARNING]
> [`docs/app.md`](app.md) §0 claimed **159** tests. That number was stale by 179 tests. Test counts are
> measurements with a shelf life; quote them with the date they were taken or do not quote them.

---

## 6. Gate A3 — Build the Rust FFI bundle (currently RED)

### 6.1 Linux desktop

```bash
# 1. Regenerate the bridge and prove it is already committed and in sync
flutter_rust_bridge_codegen generate       # reads ./flutter_rust_bridge.yaml
git diff --exit-code app/lib/src/rust crates/flm-ffi/src/frb_generated.rs

# 2. Build the native library
cargo build --release -p flm-ffi

# 3. Prove a loadable object exists
ls -l target/release/libflm_ffi.so
```

[Cited] `flutter_rust_bridge.yaml` (repository root, 6 lines) is:

```yaml
rust_input: "crate::api"
rust_root: "crates/flm-ffi/"
dart_output: "app/lib/src/rust"
dart_entrypoint_class_name: "RustLib"
full_dep: false
```

**Expected observable outcome:** step 3 prints a file. **Actual [Measured] outcome:** step 3 fails —
`crates/flm-ffi/Cargo.toml` declares no `crate-type`, so only `target/debug/deps/libflm_ffi-*.rlib` exists.
**A3 is RED.** Closing it is `FLM-APP-1`.

The fix, for the implementer, is two edits and one plugin package:

1. Add to `crates/flm-ffi/Cargo.toml`:

   ```toml
   [lib]
   crate-type = ["cdylib", "staticlib", "rlib"]
   ```

   `rlib` must stay so `cargo test -p flm-ffi` and workspace-internal `dev-dependencies` keep working.

2. Add a `rust_builder/` package under `app/` — the cargokit plugin package that `flutter_rust_bridge_codegen create`
   scaffolds — and register it in `app/pubspec.yaml` under `dependencies:` as a path dependency, so
   `flutter build` drives `cargo build` per platform.
3. Wire `app/linux/CMakeLists.txt` to copy the produced `.so` into the bundle's `lib/` directory
   (Flutter's `BUNDLED_LIBRARIES` set).

### 6.2 Android emulator (`x86_64`) and device (`arm64-v8a`)

```bash
export ANDROID_NDK_HOME=<ndk-root>
cargo ndk -t arm64-v8a  -P 35 -o app/android/app/src/main/jniLibs build --release -p flm-ffi
cargo ndk -t x86_64     -P 35 -o app/android/app/src/main/jniLibs build --release -p flm-ffi
readelf -lW app/android/app/src/main/jniLibs/arm64-v8a/libflm_ffi.so | grep LOAD
```

**Pass:** every `LOAD` segment shows `Align` ≥ `0x4000`. See [`docs/android.md`](android.md) §3 for why and
for the automated check.

[Cited] `app/android/app/build.gradle:37-39` restricts `abiFilters` to `'arm64-v8a'` only. **An x86_64
emulator cannot run this APK.** Adding `'x86_64'` behind a debug-only flavour is `FLM-ANDROID-1`.

[Measured] `ls ~/Android/Sdk/ndk` → empty. **A3.2 cannot be attempted on this host.**

---

## 7. Gate A4 — Launch the app

### 7.1 A4a — Mock backend, Linux desktop (passes today)

```bash
flutter run -d linux --dart-define=FLM_DEMO=1
```

**Pass:** the window opens on `ChatScreen`; the composer accepts text; a send produces a streamed mock
reply; the execution-path banner reads the `Mock` variant.

[Cited] The mock is selected by `app/lib/src/core/services/backend_service_provider.dart:17-26`, which
returns `MockBackendService(activeExecutionPath: ExecutionPath.mock, …)` when `settings.demoMode` is set.

### 7.2 A4b — Real FFI backend, Linux desktop (blocked on A3)

```bash
flutter run -d linux
```

**Pass:** `capabilities()` returns a `BackendCaps` whose `execution_path` is **not** `Mock`, and the banner
text changes accordingly.

[Cited] `crates/flm-ffi/src/api/caps.rs:15-29` implements `capabilities()` by reading
`app.capabilities()` and mapping `inner_caps.execution_path.into()`.
[Cited] `crates/flm-ffi/src/api/dto.rs:47-58` defines five variants: `GpuVulkan`, `WebGpu`,
`CpuReference`, `Remote`, `Mock`.

On this Lavapipe-only host the honest expected value is `GpuVulkan` **backed by a software ICD** —
Lavapipe presents as a real Vulkan device. The banner must therefore not be read as "hardware GPU". See
`FLM-APP-3`: the capability report needs a `driver_is_software: bool` field so the UI can say so.

---

## 8. Gate A5 — Drive a real local checkpoint end to end

### 8.1 What is on disk

[Measured] `ls -la models/edge0-35b`:

| File                               | Bytes         |
| ---------------------------------- | ------------- |
| `model-00001-of-00004.safetensors` | 4,395,019,264 |
| `model-00002-of-00004.safetensors` | 5,368,472,749 |
| `model-00003-of-00004.safetensors` | 5,368,324,139 |
| `model-00004-of-00004.safetensors` | 4,377,211,365 |
| `model.safetensors.index.json`     | 180,182       |
| `tokenizer.json`                   | 19,989,343    |
| `.flm_verified.json`               | 2,217         |

[Measured] `ls -la models/edge0-8b` contains `config.json`, `chat_template.jinja`,
`golden_trace.json`, `lora_edge0_8b.safetensors`, the reference Python modelling files — but **no
`model-*.safetensors` shards**. The 8B checkpoint on this host is incomplete; `A5` must use `edge0-35b`
or re-download 8B via `A6`.

[Measured] Geometry read from `models/edge0-8b/config.json` (do not assume these — `cat` the file):

| Key                       | Value   |
| ------------------------- | ------- |
| `num_hidden_layers`       | 24      |
| `first_k_dense_replace`   | 1       |
| `num_experts`             | 128     |
| `num_experts_per_tok`     | 8       |
| `hidden_size`             | 1536    |
| `moe_intermediate_size`   | 512     |
| `num_shared_experts`      | 1       |
| `vocab_size`              | 157,184 |
| `max_position_embeddings` | 131,072 |

Internal consistency check: `24 - 1 = 23` MoE layers, which is the `L_moe = 23` used in
[`DESIGN.md`](../DESIGN.md) §1.6.2. The counts sum.

### 8.2 The CLI path (available today)

```bash
cargo run --release -p flm-cli -- inspect --model models/edge0-35b
cargo run --release -p flm-cli -- run --model models/edge0-35b --prompt "hello" --max-tokens 16
cargo run --release -p flm-cli -- chat --model models/edge0-35b
```

[Cited] `crates/flm-cli/src/main.rs` declares these subcommands in `enum Commands`: `Download` (line 65),
`Repack` (79), `Inspect` (84), `Run` (98), `Chat` (136), `Bench` (171), `Verify` (207), `Serve` (221),
`Agent` (238), `Runs` (269), `Attach` (270), `Steer` (273), `Cancel` (277), `Grant` (280), `Changes` (286),
`Diff` (288), `Revert` (292), `Review` (298).

**Pass:** `inspect` prints a layer plan whose MoE layer count is 23 for an 8B-geometry checkpoint; `run`
emits a first token and then a token stream; `chat` accepts a second turn without reloading weights.

**Throughput on this host:** [Pending Physical GPU Target]. Lavapipe is a software rasteriser; any tok/s
measured here describes Mesa, not the design. Record it in the bench bundle with
`execution_path` set, never in prose as a product characteristic.

### 8.3 The app path (blocked on A3 and on model→backend mounting)

**Pass criterion:** with a checkpoint present in `models_dir`, selecting it in the Model Manager causes
`capabilities().execution_path` to flip from `Mock` to `GpuVulkan`/`CpuReference`, and the next turn streams
tokens produced by that checkpoint.

**Actual state:** [Measured] `grep -rn 'configureBackend\|configure_backend' app/lib --include='*.dart'`
returns **zero matches**, and `grep -rn 'selectModel\|switchBackend' app/lib --include='*.dart'` (excluding
`src/rust/`) also returns **zero matches**.

So although the Rust plumbing exists —
[Cited] `crates/flm-ffi/src/api/app/mod.rs:78-121` `configure_backend(FfiBackendConfig)`,
[Cited] `crates/flm-chat/src/backend/mod.rs:31-68` `BackendRouter` / `BackendTarget`,
[Cited] `crates/flm-chat/src/app/chat_app/mod.rs:431` `ChatApp::switch_backend` —
**Dart never calls any of it.** [DESIGN.md](../DESIGN.md) §3.6.4 step 3 ("Hot Swap: upon emitting
`DownloadProgress::Ready`, `BackendRouter` initializes `LocalBackend`") is [Specified], not implemented.
Closing it is `FLM-APP-4`.

### 8.4 How the user knows it is local and not remote

Three independent signals, all sourced from Rust, none inferred in Dart:

| Signal                       | Source                                                                                                                         | Status                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------- |
| Execution-path banner        | [Cited] `crates/flm-ffi/src/api/dto.rs:47-58` `ExecutionPath`, surfaced by `capabilities()`                                    | Implemented                                        |
| Absence of a connection chip | Local mode has no endpoint to report; the chip is not rendered                                                                 | [Specified]                                        |
| Zero sockets opened          | An acceptance assertion, not a UI element: `ss -tnp` during a local turn must show no new outbound connection from the app PID | [Specified] — test does not exist, see `FLM-APP-5` |

---

## 9. Gate A6 — Acquire a model from Hugging Face, in the app

### 9.1 The chain, verified symbol by symbol

```mermaid
sequenceDiagram
    participant UI as ModelManagerScreen (Dart)
    participant P as ModelManagerNotifier
    participant S as BackendService
    participant F as flm-ffi api::model
    participant C as flm-chat ChatApp
    participant H as flm-get HubClient
    participant N as huggingface.co
    participant FS as models_dir

    UI->>P: downloadModel(id)
    P->>S: backend.downloadModel(id).listen(...)
    S->>F: frb_model.downloadModel(id: id)
    F->>C: app.download_model(&id, callback)
    C->>H: HubClient::download_repo(source, base_dir, folder_override, on_progress)
    H->>N: GET tree API, then GET file with Range: bytes=<offset>-
    N-->>H: 200 / 206 Partial Content
    H->>FS: append to <file>.part, streaming SHA-256
    H-->>F: HubDownloadProgress::Downloading / Verifying
    F-->>P: DownloadProgress::Downloading / Verifying
    H->>FS: atomic rename <file>.part -> <file>
    H->>FS: record in .flm_verified.json
    H-->>F: HubDownloadProgress::Ready { path, bytes_on_disk }
    F-->>P: DownloadProgress::Ready { path, bytes_on_disk }
    P-->>UI: ModelStatus.ready
```

Every hop above was grepped:

| Hop                             | Evidence                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dart UI → provider              | [Cited] `app/lib/src/features/model/providers/model_manager_provider.dart:100-104` `void downloadModel(String modelId)` → `_activeDownloads[modelId] = _backend.downloadModel(modelId).listen(…)`                                                                                                                                           |
| Cancellation                    | [Cited] same file, lines 67-68 `Map<String, StreamSubscription<DownloadProgress>> _activeDownloads`, line 77 `sub.cancel()`, line 103 `_activeDownloads[modelId]?.cancel()`                                                                                                                                                                 |
| Provider → bridge               | [Cited] `app/lib/src/core/services/frb_backend_service.dart:81-82` `Stream<DownloadProgress> downloadModel(String id) => frb_model.downloadModel(id: id);`                                                                                                                                                                                  |
| Bridge → Rust                   | [Cited] `crates/flm-ffi/src/api/model/manage.rs:17-76` `pub async fn download_model(id: String, sink: StreamSink<DownloadProgress>) -> Result<(), ChatError>`                                                                                                                                                                               |
| Rust progress mapping           | [Cited] `crates/flm-ffi/src/api/model/manage.rs:93-128` `fn map_hub_progress(flm_get::HubDownloadProgress) -> Option<DownloadProgress>` — note `FetchingManifest` maps to `None` and is **dropped**, so the UI shows nothing during tree resolution (see `FLM-APP-6`)                                                                       |
| Progress enum                   | [Cited] `crates/flm-ffi/src/api/dto.rs` `enum DownloadProgress { Downloading { done_bytes, total_bytes, bytes_per_s, eta_secs }, Verifying { bytes_done, bytes_total }, Repacking { … }, Ready { path, bytes_on_disk }, Failed { error } }`                                                                                                 |
| Already-installed short circuit | [Cited] `crates/flm-ffi/src/api/model/manage.rs:33-49` — if `app.model_status(&id).await.is_ready()` the function emits `Ready { path: format!("models/{id}"), … }` and returns. **That path string is synthesised, not the real on-disk path** (see `FLM-APP-7`)                                                                           |
| Rust → catalogue                | [Cited] `crates/flm-chat/src/app/models/mod.rs:107-121` `ChatApp::download_model` → `catalogue::download_model_to_dir`                                                                                                                                                                                                                      |
| Catalogue → hub                 | [Cited] `crates/flm-chat/src/catalogue.rs:468-492` `download_model_to_dir` → `HubSource::parse`, `HubClient::new()`, `client.download_repo(&source, base_dir, folder_override, on_progress)`                                                                                                                                                |
| Source parsing                  | [Cited] `crates/flm-get/src/types.rs:231` `HubSource::parse`, handling full URLs (`parse_url`, line 278), `owner/repo@rev`, and the aliases at lines 245/256                                                                                                                                                                                |
| Aliases                         | [Cited] `crates/flm-get/src/constants.rs`: `ALIAS_REPO_8B = "Edge0/Edge0-8B-A1B-preview"`, `ALIAS_REPO_35B = "Edge0/Edge0-35B-A3B-preview"`, `SHORT_ALIAS_8B = "edge0-8b"`, `SHORT_ALIAS_35B = "edge0-35b"`                                                                                                                                 |
| Range resume                    | [Cited] `crates/flm-get/src/client/file_download.rs:227` adopts an existing partial destination as the `.part` file so the download resumes via HTTP Range; line 309 logs `"Download stream interrupted; retrying with HTTP Range resume"`; lines 430 and 501 handle the exact-size `.part` / `416 Range Not Satisfiable` cases             |
| `.part` suffix                  | [Cited] `crates/flm-get/src/constants.rs` `PART_SUFFIX: &str = ".part"`                                                                                                                                                                                                                                                                     |
| Streaming SHA-256 vs LFS OID    | [Cited] `crates/flm-get/src/client/file_download.rs:369`, `399`, `592`, `778`, `820` and `crates/flm-get/src/client/repo_download.rs:287` (streaming digest checked against the LFS OID when `verify_lfs_sha256`); the flag defaults `true` at `crates/flm-get/src/config.rs:115`                                                           |
| Verified manifest               | [Cited] `crates/flm-get/src/constants.rs` `FILE_VERIFIED_MANIFEST: &str = ".flm_verified.json"`; written at `client.rs:1096-1111`                                                                                                                                                                                                           |
| Markers                         | [Cited] `crates/flm-get/src/constants.rs` `FILE_DOWNLOADING_MARKER = ".downloading"`, `FILE_FAILED_MARKER = ".failed"`                                                                                                                                                                                                                      |
| On-the-fly 4096 alignment       | [Cited] `crates/flm-get/src/client/file_download.rs:871-882` — `let rem = target_len % SAFETENSORS_HEADER_ALIGNMENT;` (4096) … `padded_header.extend(std::iter::repeat_n(SAFETENSORS_PAD_BYTE, extra_needed));` … `file.write_all(&padded_header)`. The `O_DIRECT` header padding described in `DESIGN.md` §3.6.4 step 2 **is implemented** |
| Disk pre-flight                 | [Cited] `crates/flm-get/src/client/mod.rs:676` `pub fn check_disk_budget(&self, target_dir: &Path, required_bytes: u64) -> Result<()>`                                                                                                                                                                                                      |

### 9.2 The UI that must exist

[Measured] `wc -l app/lib/src/features/model/**`:

```text
  85 app/lib/src/features/model/presentation/capability_check_banner.dart
  72 app/lib/src/features/model/presentation/disk_budget_widget.dart
  83 app/lib/src/features/model/presentation/download_progress_card.dart
 140 app/lib/src/features/model/presentation/model_manager_screen.dart
 107 app/lib/src/features/model/presentation/onboarding_wizard_modal.dart
  79 app/lib/src/features/model/presentation/repack_progress_card.dart
 178 app/lib/src/features/model/providers/model_manager_provider.dart
```

So the screens exist. What they must show, precisely, so an implementer needs no further conversation:

| Element                   | Requirement                                                                                                                                                                                                                                                                                                                                                                   | Bound to                                 |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| Repository input          | Accepts all four `HubSource::parse` forms: full tree URL, `owner/repo`, `owner/repo@rev`, short alias. Invalid input shows the `HubError` text inline, not a toast.                                                                                                                                                                                                           | `crates/flm-get/src/types.rs:231`        |
| Curated tier cards        | Two cards: `Edge0-8B` (`edge0-8b`) and `Edge0-35B-A3B-preview` (`edge0-35b`), each showing the repo ID it will resolve to.                                                                                                                                                                                                                                                    | `crates/flm-get/src/constants.rs`        |
| Overall progress bar      | `done_bytes / total_bytes` from `DownloadProgress::Downloading`. Determinate.                                                                                                                                                                                                                                                                                                 | `dto.rs` `DownloadProgress::Downloading` |
| Speed and ETA             | `bytes_per_s` rendered as MB/s to one decimal; `eta_secs` as `mm:ss`. `eta_secs` is `Option<u64>` — render `—`, never `0`, when absent.                                                                                                                                                                                                                                       | same                                     |
| Phase chip                | Three visually distinct states: `Downloading`, `Verifying`, `Repacking`. `Verifying` is a second determinate bar over `bytes_done / bytes_total`, because verifying 19.5 GB is not instant and an indeterminate spinner there reads as a hang.                                                                                                                                | same                                     |
| Per-file rows             | One row per repo-tree entry with its own bar. **Not yet possible:** `HubDownloadProgress` is aggregate; adding a `file_path` field is `FLM-APP-8`.                                                                                                                                                                                                                            | `crates/flm-get/src/types.rs:455`        |
| Cancel button             | Calls `_activeDownloads[id]!.cancel()`, which drops the Dart subscription, which closes the `StreamSink`, which makes `sink.add` fail in `download_model`. Half-written `.part` files are **kept** so the next attempt resumes.                                                                                                                                               | `model_manager_provider.dart:77,103`     |
| Disk budget gauge         | Free space vs. required. Must be shown **before** the download starts, since `check_disk_budget` can only fail late otherwise.                                                                                                                                                                                                                                                | `client.rs:281`                          |
| First-run onboarding      | When `models_dir` scan yields zero ready models, `OnboardingSelectorSheet` is presented instead of an empty Model Manager. Skippable into remote mode.                                                                                                                                                                                                                        | `onboarding_selector_sheet.dart`         |
| Mirror and token settings | `HF_ENDPOINT` override and a bearer token. **Secrets must not be stored in `SharedPreferences`.** `app/pubspec.yaml` has **no `flutter_secure_storage` dependency** [Measured: the only `dependencies:` are `flutter`, `flutter_rust_bridge: 2.13.0`, `flutter_riverpod`, `freezed_annotation`, `web`] — so this is currently unimplementable as specified. See `FLM-APP-10`. | `FLM-APP-10`                             |
| Hot mount on `Ready`      | Call `configureBackend(FfiBackendConfig.local(modelDir: path))`. **Currently never called** (§8.3).                                                                                                                                                                                                                                                                           | `FLM-APP-4`                              |

### 9.3 The acceptance run

```bash
# Network-free variant, using the local ranged test server already in the repo
python3 scripts/ranged_test_server.py &            # serves a fixture repo with Range support
HF_ENDPOINT=http://127.0.0.1:<port> cargo run -p flm-cli -- download edge0-8b --models-dir /tmp/ferrislm/models

# Interrupt mid-transfer, then re-run the identical command
# Pass: the second run resumes; <file>.part is not deleted; total bytes transferred < 2x file size

# Then assert the sidecar
python3 -c "import json;d=json.load(open('/tmp/ferrislm/models/edge0-8b/.flm_verified.json'));print(len(d['files']))"
```

**Pass:** resumption transfers strictly less than the full file on the second attempt; every entry in
`.flm_verified.json` carries a `size` and a `sha256`; a deliberately corrupted `.part` causes the file
to be deleted and re-fetched rather than accepted.

[Cited] `scripts/ranged_test_server.py` exists. [Specified] — this exact scripted procedure has not been
run on this host; wiring it into CI is `FLM-APP-11`.

---

## 10. Gate A7 — Remote host mode against `flm-serve`

```bash
# Terminal 1
cargo run --release -p flm-cli -- serve --model models/edge0-35b --port 8080

# Terminal 2 — probe the capability endpoint the app uses
curl -s http://127.0.0.1:8080/v1/flm/capabilities | python3 -m json.tool

# Terminal 3
flutter run -d linux     # Settings -> Backend -> Remote -> http://127.0.0.1:8080
```

| Concern                    | Reality                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Capability probe           | [Cited] `app/lib/src/core/services/remote_backend_service.dart:66-67` — `getCapabilities()` GETs `'$_normalizedBaseUrl/v1/flm/capabilities'`. Server side: [Cited] `crates/flm-serve/src/names/routes.rs:40` `PATH_V1_FLM_CAPABILITIES: &str = "/v1/flm/capabilities"`, handled in `crates/flm-serve/src/api/flm.rs:21`.                                                                                                                                                        |
| Streaming                  | [Cited] `remote_backend_service.dart:186` POSTs `'$_normalizedBaseUrl/v1/chat/completions'` (OpenAI-compatible SSE, per the file header comment at line 16).                                                                                                                                                                                                                                                                                                                    |
| Mode display               | [Cited] `backend_service_provider.dart:39-51` `backendCapsProvider` — **on any exception it silently returns a fabricated `BackendCaps(supportsReasoning: true, supportsTools: true, maxContextLength: 4096, executionPath: ExecutionPath.remote)`.** This is silent degradation: an unreachable host renders as a healthy remote session. `DESIGN.md` §1.6.4 invariant 1 forbids exactly this. See `FLM-APP-12`.                                                               |
| **Architecture violation** | Dart speaks HTTP directly. [DESIGN.md](../DESIGN.md) §3.6.3 requires all remote traffic to route Dart → `flm-ffi` → Rust `ChatApp` → `RemoteBackend`, so that local tools work against a remote model. [Cited] `crates/flm-ffi/src/api/app/mod.rs:110-114` — the `FfiBackendConfig::Remote` arm returns `Err(ChatError::Internal { details: "Remote backend not yet implemented" })`. TODO L36.B.1 is checked `[x]` but the Rust arm it depends on is a stub. See `FLM-APP-13`. |

### 10.1 Host disappears mid-stream

**Required behaviour, in order:**

1. The in-flight turn terminates with exactly one terminal event, `ChatEvent::Error`, carrying
   `ChatError::BackendUnreachable { endpoint }` — never a silent close and never a `Done`.
2. Partial assistant text already streamed is **kept** and the message is badged, not discarded.
3. The connection chip transitions `connected → reconnecting (n) → offline`.
4. Retry uses bounded exponential backoff; the user-visible retry control is explicit.
5. Queued composer input is preserved.

**Acceptance:** `SIGKILL` the `flm-serve` process during token 5 of a 200-token generation. Assert the
above five points. [Specified] — there is no test for this today. Writing
`remote_host_drop_test.dart` (planned, under `app/test/features/chat/`) is `FLM-APP-14`.

---

## 11. Gate A8 — Agentic features in the UI

### 11.1 The `<think>` / reasoning channel — what is actually true

A prior report claimed "a strip is implemented at ~line 450". **Verified, and the claim is imprecise.**

| Claim                                                 | Verdict                                                                              | Evidence                                                                                                                                                                                                                           |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `strip_think_tags` exists                             | **True**                                                                             | [Cited] `crates/flm-agent/src/tools/fs/patch/parser.rs:418-442`. Handles unclosed trailing `<think>` by discarding the remainder (line 432-436).                                                                                   |
| It is applied at ~line 450                            | **True, but that is the batch path only**                                            | [Cited] `parser.rs:448-450` — `pub fn parse_tool_calls(text: &str)` calls `let stripped = strip_think_tags(text);`. This is the _non-streaming_ extractor.                                                                         |
| The streaming path strips as well                     | **False — and it must not.** The streaming parser does not strip; it **classifies**. | [Cited] `parser.rs:106-112` `enum ParserState { Text, Thinking, ToolCall }`; `parser.rs:274-312` `process_thinking_chunk` emits `StreamEvent::Reasoning(..)` while in `Thinking` and flips to `Text` on `</think>` (line 293-295). |
| Prompt-prefilled `<think>` is handled (TODO L35.A.1)  | **True**                                                                             | [Cited] `parser.rs:149-157` `with_initial_thinking(bool)`; [Cited] `crates/flm-chat/src/turn/turn_exec/mod.rs:278` `let mut parser = StreamingToolParser::new().with_initial_thinking(enable_thinking);`                           |
| Per-turn `enable_thinking` is honoured (TODO L35.A.2) | **True**                                                                             | [Cited] `turn_exec.rs:160` `let enable_thinking = req.enable_thinking == Some(true);` and `turn_exec.rs:251` `let enable_thinking = enable_thinking_override.or({ … });`                                                           |

**Remaining correctness risks, stated honestly:**

- `process_thinking_chunk` advances **one byte at a time** (`parser.rs:300-304`) whenever it meets a `<`
  that is not a `</think>` prefix. Each byte becomes its own `StreamEvent::Reasoning`. A reasoning block
  containing `<` characters (very common: code, comparisons, generics) therefore produces one event per
  character. Correctness is preserved; the event rate is not. Test + fix is `FLM-APP-15`.
- `is_prefix_of(candidate, TAG_THINK_END)` buffers into `pending_prefix` (`parser.rs:296-298`). If the
  stream ends there, `finish()` (`parser.rs:185-200`) flushes the partial `</thin` as
  `StreamEvent::Reasoning`, leaking tag fragments into the reasoning card.
- Dart has **no independent `<think>` parser**, which is correct: [Measured]
  `grep -rn '<think>' app/lib` matches only doc comments in
  `app/lib/src/features/reasoning/models/reasoning_state.dart:1` and
  `app/lib/src/features/reasoning/presentation/reasoning_card.dart:12`. Dart consumes
  `ReasoningDelta` ([Cited] `app/lib/src/core/services/turn_event.dart:38-43`). Do not add a Dart-side
  parser.

**Acceptance for the reasoning card:** collapsed by default; header shows live token count and elapsed
time ([Cited] `reasoning_card.dart:220,249`); expanding does not re-request; the card states that reasoning
is not fed into the next prompt. Existing coverage: `app/test/features/reasoning/reasoning_card_test.dart`
(106 lines).

### 11.2 Tool cards and the approval model

| Surface          | File                                                                                | Lifecycle states that must render                                                    |
| ---------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Tool card        | `app/lib/src/features/tool/presentation/tool_card.dart` (217 lines)                 | `proposed` → `awaiting approval` → `running` → `ok` / `error` / `denied` / `timeout` |
| Approval bar     | `app/lib/src/features/tool/presentation/approval_bar.dart` (via test)               | `Allow once` · `Allow for this chat` · `Deny`. **No "always allow"** in-chat         |
| Permission popup | `app/lib/src/features/tool/presentation/permission_approval_popup.dart` (281 lines) | Granular scopes; see [`docs/app_studio.md`](app_studio.md) §9.2                      |

**Approval is per-call, not per-turn.** The acceptance assertion is that a pending approval on tool call #1
does not stall tool call #2 in the same turn. [Cited] the FFI verb is
`crates/flm-ffi/src/api/chat.rs:127` `respond_to_approval(id: String, decision: ApprovalDecision)` — it
takes an approval id, not a turn id, which is the structural reason the property can hold. No test asserts
it; `test_approval_blocks_one_call_only` is listed in [`docs/app.md`](app.md) §10.1 as required and does
not exist. `FLM-APP-16`.

Existing coverage: `app/test/features/tool/tool_card_test.dart`,
`app/test/features/tool/approval_bar_test.dart`,
`app/test/features/tool/permission_approval_popup_test.dart`.

---

## 12. Gate A9 — Android emulator smoke

The full procedure — `sdkmanager` package list, `avdmanager create avd` invocation, `emulator` flags, ABI
choice, checkpoint transfer, Vulkan ICD probing inside the guest, and the fallback when the guest has no
working ICD — lives in [`docs/android.md`](android.md) §5 and §6, because it is Android-specific and
belongs with the toolchain it depends on.

The **gate** here is the pass criterion:

1. `flutter build apk --debug` completes and the APK contains `lib/<abi>/libflm_ffi.so`
   (`unzip -l <apk> | grep libflm_ffi`).
2. `adb install` succeeds; the app launches without hitting the Vulkan launch gate
   ([Cited] `app/lib/main.dart:16-19` `AndroidVulkanLaunchGate().verifyOrExit(detector)`).
3. One mocked turn streams to completion.
4. `adb logcat` contains no `dlopen` failure and no `segment alignment` error.

[Measured] **Not attempted, for two specific and separable reasons:**

1. Step 1 cannot produce a `libflm_ffi.so` at all — see §6 gate `A3` and
   [`docs/android.md`](android.md) §2.4. `~/Android/Sdk/ndk` is empty and `ANDROID_NDK_HOME` is unset, and
   even with an NDK present `crates/flm-ffi` builds as an rlib.
2. [Measured] `flutter devices` lists only `Linux (desktop)` and `Chrome (web)` — the two adb-attached
   Cuttlefish devices are invisible to Flutter because `ANDROID_HOME` is unset and
   `flutter config --android-sdk` has never been run. Fixing this is step 0 of
   [`docs/android.md`](android.md) §6.1 and is independent of reason 1.

[Measured] The target hardware for this gate **does exist here** (two Cuttlefish x86_64 AVDs, §1), but
[Cited] `app/android/app/build.gradle:37-39` restricts `abiFilters` to `'arm64-v8a'`, which on an x86_64
guest means binary translation. Add `'x86_64'` behind a debug flavour first (`FLM-ANDROID-1`).

Any Android tok/s, TTFT, RSS or battery figure remains **[Pending Android Handset]**, and a Pastel CPU-ICD
Cuttlefish result would not change that even once gates 1–4 above are green.

---

## Part II — The Visual & Behavioural Harness

## 13. Harness architecture

The harness drives the Flutter application deterministically against declarative JSON scenario fixtures
across a matrix of device breakpoints, colour themes and accessibility text scaling factors, without
requiring a GPU.

```mermaid
graph TD
    SCENARIO["Declarative JSON Fixtures<br/>(app/integration_test/fixtures/)"] --> RUNNER["CaptureLoopRunner<br/>(app/integration_test/runner/)"]
    HARNESS["DeterminismHarness<br/>(VirtualClock, Viewport, TextScale)"] --> RUNNER
    BACKEND["MockScriptedBackend<br/>(Event Stream Replay)"] --> RUNNER
    RUNNER --> APP["FlmApp Widget Tree<br/>(RepaintBoundary)"]
    APP --> EVAL["CheckpointEvaluator & Assertions<br/>(Behavioural Validation)"]
    APP --> DEFECT["VisualDefectChecker<br/>(WCAG AA, 48dp Tap Targets, Overflows)"]
    APP --> DIFF["BaselineDiffer & PixelDiffEngine<br/>(Triptych Diff Generator)"]
    EVAL --> REPORT["ReviewReportGenerator<br/>(Markdown Contact Sheet Report)"]
    DEFECT --> REPORT
    DIFF --> REPORT
```

### 13.1 Core harness subsystems

[Measured] `ls -R app/integration_test` — every directory below exists; the **Files** column lists what is
actually in it.

| Subsystem                  | Location                           | Files                                                                                                                                | Responsibility                                                                                                                                        |
| -------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Scenario Fixtures**      | `app/integration_test/fixtures/`   | 16 `.json` + `fixture_loader.dart`                                                                                                   | Declarative scenario definitions, initial conversations, event streams, and checkpoint assertions.                                                    |
| **Determinism Engine**     | `app/integration_test/harness/`    | `determinism_harness.dart`, `mock_scripted_backend.dart`, `virtual_clock.dart`                                                       | Virtual clock control, fixed viewports, disabled animations, deterministic text scale factors.                                                        |
| **Execution Runner**       | `app/integration_test/runner/`     | `capture_loop_runner.dart`, `action_executor.dart`, `checkpoint_evaluator.dart`, `matrix_config.dart`, `screenshot_capture.dart`     | Matrix orchestration, UI action dispatching (`send_message`, `stop_turn`, `regenerate`, `deny_tool`), screenshot frame buffer capture.                |
| **Behavioural Assertions** | `app/integration_test/assertions/` | `checkpoint_assertions.dart`, `nerd_stats_assertions.dart`                                                                           | Stream text assertions, tool lifecycle state verification, sibling branch counts, reasoning card state, execution path banners.                       |
| **Visual Defect Checks**   | `app/integration_test/checks/`     | `contrast_checker.dart`, `tap_target_checker.dart`, `visual_defect_checker.dart`                                                     | WCAG AA contrast ratio computation, minimum 48 dp tap target validation, RenderFlex layout overflow detection, blank/monochrome frame variance guard. |
| **Baseline Differ**        | `app/integration_test/diffing/`    | `baseline_differ.dart`, `pixel_diff_engine.dart`, `tolerance_spec.dart`                                                              | Pixel diff engine with configurable tolerance specs (`strict`, `standard`, `relaxed`, `layout_only`) and triptych diff image generator.               |
| **Review Reporter**        | `app/integration_test/reporting/`  | `report_formatter.dart`, `review_report_generator.dart`                                                                              | Markdown contact sheet generator with permutation matrices, diff links, failure diagnostics, and honesty disclaimers.                                 |
| **Coverage Manifest**      | `app/integration_test/manifest/`   | `coverage_validator.dart`, `feature_id.dart`, `scenario_manifest.dart`                                                               | Feature coverage validator, gated by `python3 scripts/check_ui_coverage.py`.                                                                          |
| **Models**                 | `app/integration_test/models/`     | `checkpoint_model.dart`, `scenario_event.dart`, `scripted_scenario.dart`, `verification_result.dart`                                 | Typed fixture/result schema.                                                                                                                          |
| **Constants**              | `app/integration_test/constants/`  | `diff_constants.dart`, `report_constants.dart`, `scenario_constants.dart`, `viewport_constants.dart`, `visual_defect_constants.dart` | Named constants; no inline literals.                                                                                                                  |

---

## 14. Declarative scenario schema

Scenarios are defined in declarative JSON files under `app/integration_test/fixtures/`.

### 14.1 Schema structure

```json
{
  "id": "basic_chat",
  "title": "Basic Streaming Chat",
  "description": "Simple conversational turn demonstrating streaming delta tokens and done completion",
  "execution_path": "mock",
  "initial_conversations": [
    {
      "id": "conv_basic",
      "title": "General Conversation",
      "preset": "default"
    }
  ],
  "turns": [
    {
      "prompt_text": "What is ferrisLM?",
      "step_delay_ms": 10,
      "events": [
        { "type": "delta", "text": "ferrisLM is a modular " },
        { "type": "delta", "text": "MoE inference engine." },
        { "type": "done", "finish_reason": "stop" }
      ]
    }
  ],
  "checkpoints": [
    {
      "name": "initial_view",
      "description": "Empty conversation before generation",
      "target_action": "none",
      "feature_id": "L18.7"
    },
    {
      "name": "stream_completed",
      "description": "Assistant stream completes",
      "target_action": "send_message",
      "action_parameter": "What is ferrisLM?",
      "expected_text": "ferrisLM is a modular MoE inference engine.",
      "feature_id": "L18.8"
    }
  ]
}
```

### 14.2 Supported event types

| Event Type         | Properties                                                                           | Description                                                                                                                                     |
| ------------------ | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `delta`            | `text: string`                                                                       | Text token streamed into the active assistant message bubble.                                                                                   |
| `reasoning`        | `text: string`                                                                       | Chunk appended to the collapsible reasoning block (`<think>`).                                                                                  |
| `tool_call`        | `tool_id: string`, `tool_name: string`, `parameters: object`                         | Initiates tool execution card in `running` state.                                                                                               |
| `tool_result`      | `tool_id: string`, `tool_name: string`, `result_preview: string`, `duration_ms: int` | Completes tool card with output preview and execution latency.                                                                                  |
| `approval_request` | `tool_id: string`, `tool_name: string`, `parameters: object`                         | Suspends turn and triggers interactive approval prompt banner.                                                                                  |
| `stats`            | `tokens_per_second: float`, `ttft_ms: float`, `inter_token_latency_ms: float`        | Emits scripted inference performance metrics. **Scripted, not measured** — these values are fixture inputs and must never be quoted as results. |
| `done`             | `finish_reason: "stop" \| "length" \| "tool_calls" \| "cancelled" \| "error"`        | Finalizes generation turn.                                                                                                                      |
| `error`            | `error_message: string`, `error_code: int`                                           | Surfaces typed error banner in UI.                                                                                                              |

### 14.3 Checkpoint assertion properties

| Checkpoint Field                | Type      | Assertion Triggered                                                                                               |
| ------------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------- |
| `target_action`                 | `string`  | User interaction: `send_message`, `stop_turn`, `regenerate`, `deny_tool`, `open_models`, `open_settings`, `none`. |
| `expected_text`                 | `string?` | Substring match inside the streamed assistant message content.                                                    |
| `expected_tool_state`           | `string?` | Lifecycle state on tool card (`running`, `success`, `error`, `denied`).                                           |
| `expected_sibling_count`        | `int?`    | Sibling branch indicator format (`‹ 2/3 ›`).                                                                      |
| `expected_active_sibling_index` | `int?`    | Active branch index in switcher.                                                                                  |
| `expect_reasoning_expanded`     | `bool?`   | Validates that the reasoning block shows the full trace by default.                                               |
| `expect_execution_banner`       | `string?` | Asserts presence of `ExecutionPathBanner` matching backend execution mode.                                        |
| `expect_approval_prompt`        | `bool?`   | Asserts interactive approval bar is rendered.                                                                     |
| `expect_error_message`          | `string?` | Asserts typed error banner text rendered.                                                                         |
| `tolerance_spec`                | `string?` | Tolerance spec for visual diffing (`strict`, `standard`, `relaxed`, `layout_only`).                               |

### 14.4 Fixtures present today

[Measured] `ls app/integration_test/fixtures` — 16 JSON fixtures:
`basic_chat`, `branching_tree`, `cancellation_storm`, `e2e_change_review_comments_and_revert`,
`e2e_command_palette_and_skills`, `e2e_multi_agent_runs_and_fairness`, `e2e_rewind_restore_and_branch`,
`e2e_share_intake_and_clipboard`, `e2e_subagent_swarm_attach_and_steer`,
`e2e_webview_sandbox_observer_loop`, `empty_state`, `error_bad_request`, `error_connection_drop`,
`error_rate_limit`, `long_token_run`, `malformed_sse`.

Fixtures named in [`docs/app_studio.md`](app_studio.md) §10.1 that **do not exist**:
`e2e_turn_stop_and_next_queue.json`, `e2e_multistep_task_queue_pause.json`,
`e2e_artifacts_mobile_sheet_and_diff.json`, `e2e_workspace_files_and_wget_reader.json`,
`e2e_branch_switching_and_search.json`, `e2e_security_anonymous_yolo_and_allowlists.json`.
Writing them is `FLM-APP-17`.

---

## 15. Determinism rules

To make screenshot captures reproducible across runs:

1. **Virtual Clock**: all time-based operations advance through `VirtualClock`
   (`app/integration_test/harness/virtual_clock.dart`) rather than wall time.
2. **Fixed viewport dimensions**:
   - **Desktop**: 1280 × 800 dp
   - **Tablet**: 820 × 1180 dp
   - **Mobile**: 390 × 844 dp
3. **Disabled animations**: `MediaQueryData.disableAnimations = true` disables transition curves and the
   blinking caret.
4. **Software rendering**: `--enable-software-rendering`, `--skia-deterministic-rendering`.
5. **No GPU requirement**: CPU and mock-backend only; no Vulkan loader or device is needed. This is what
   makes the harness runnable on the GPU-less host described in §1.

> [!WARNING]
> Determinism across _machines_ is a stronger property than determinism across _runs_, and the harness only
> guarantees the latter. Font rasterisation differs between hosts and between Flutter engine revisions.
> Baselines are therefore captured on one pinned Flutter version — [Measured] 3.24.5 here — and the
> `relaxed` tolerance spec exists precisely for anti-aliasing drift. Do not treat a `strict` pass on one
> machine as transferable.

---

## 16. Verification matrix

Every scenario is verified across a 12-cell matrix:

$$\text{Matrix Cells} = 3\text{ Breakpoints} \times 2\text{ Themes} \times 2\text{ Text Scales} = 12\text{ Permutations}$$

| Parameter              | Options                                                                         |
| ---------------------- | ------------------------------------------------------------------------------- |
| **Breakpoints**        | Desktop ($1280\times 800$), Tablet ($820\times 1180$), Mobile ($390\times 844$) |
| **Themes**             | Light Mode, Dark Mode                                                           |
| **Text Scale Factors** | $1.0\times$ (Standard), $2.0\times$ (Accessibility / High-DPI Large Text)       |

---

## 17. Automated visual defect checks

Mechanical validation at every captured frame:

1. **WCAG AA contrast ratios**:
   - Standard body text $\ge 4.5:1$ against its container background.
   - Large text ($\ge 18$ pt, or bold $\ge 14$ pt) $\ge 3.0:1$.
2. **Minimum tap target dimensions**: interactive widgets (`IconButton`, `TextButton`, `ElevatedButton`,
   `FloatingActionButton`) must satisfy $\ge 48\times 48$ dp per Material 3.
3. **Layout overflow detection**: traps unhandled `FlutterError` exceptions and flags `RenderFlex`
   instances with dirty layout or overflow bands.
4. **Out-of-bounds positioning**: the root scaffold and content containers must remain within the viewport.
5. **Monochrome / blank frame guard**: rejects frames whose pixel variance $\sigma^2 \le 1.0$, which catches
   an un-rendered or all-black capture that would otherwise diff clean against an equally broken baseline.

---

## 18. Baseline diffing and triptychs

`BaselineDiffer` (`app/integration_test/diffing/baseline_differ.dart`) computes the discrepant-pixel fraction against reference captures from `ScreenshotCapture` (`app/integration_test/runner/screenshot_capture.dart`).

### 18.1 Tolerance specifications

| Spec Name     | Max Discrepancy ($\Delta$) | Use Case                                                 |
| ------------- | -------------------------- | -------------------------------------------------------- |
| `strict`      | $0.00\%$ ($0$ pixels)      | Static icons, fixed badges, execution banners            |
| `standard`    | $1.00\%$ of pixels         | Standard chat turns, composer UI, message bubbles        |
| `relaxed`     | $5.00\%$ of pixels         | Anti-aliased font rendering across operating systems     |
| `layout_only` | $10.00\%$ of pixels        | Structural responsiveness without strict pixel alignment |

### 18.2 Failure triptych image format

When a diff exceeds tolerance, a 3-panel image is emitted to `build/verification_reports/diffs/`:

$$\text{Triptych} = [\;\text{Expected Baseline}\;] \;\Vert\; [\;\text{Actual Capture}\;] \;\Vert\; [\;\text{Highlighted Discrepancy}\;]$$

### 18.3 Baseline coverage is currently 4 files, not 264

> [!CAUTION]
> [`docs/app_studio.md`](app_studio.md) §10.2 states "22 total checkpoints across 7 E2E scenario fixtures
> … **264 total visual baselines**". [Measured] `ls app/integration_test/baselines` returns **four** files:
>
> ```text
> empty_state_empty_state_rendered.raw
> empty_state_empty_state_rendered_desktop_light_1.0.raw
> empty_state_empty_state_rendered_mobile_light_2.0.raw
> empty_state_empty_state_rendered_tablet_dark_1.0.raw
> ```
>
> One scenario (`empty_state`), one checkpoint, three of twelve cells plus one unsuffixed file. The
> regression net described above is specified, not populated. Populating it is `FLM-APP-18`.

---

## 19. Developer workflow and commands

```bash
# 1. Run the visual & behavioural harness unit tests
flutter test test/integration/

# 2. Check feature coverage gate (L18.7 .. L18.25)
python3 scripts/check_ui_coverage.py

# 3. Analyze harness code for zero warnings
dart analyze integration_test/ test/integration/

# 4. Accept baseline updates when the UI intentionally changes
dart run integration_test/runner/capture_loop_runner.dart --accept

# 5. Run the on-device/desktop integration tests (needs a real device or `-d linux`)
flutter test integration_test/
```

---

## 20. Test inventory and rubber-stamp audit

[Measured] `find app -name '*_test.dart'` → 63 files. `flutter test` → 338 passing tests.

### 20.1 What exists, by area

| Area                      | Files                                                                                                                                                                                                                                         | Assessment                                                                                                                                                           |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Harness self-tests        | `test/integration/{baseline_differ,behavioural_assertions,capture_loop_runner,coverage_manifest,determinism_harness,failure_hostile_scenarios,review_report_generator,scenario_fixtures,visual_defect_checker}_test.dart` (1,381 lines total) | Substantive. They test the harness, **not the app.**                                                                                                                 |
| Model manager             | `test/features/model/model_manager_test.dart` (235 lines)                                                                                                                                                                                     | **Good.** Asserts all five `ExecutionPath` variants render distinct banner text and icons, and that `checkCapabilities` populates `executionPath` for every variant. |
| Reasoning                 | `test/features/reasoning/reasoning_card_test.dart` (106 lines)                                                                                                                                                                                | Adequate for the widget; does not exercise the Rust parser.                                                                                                          |
| Tools / approvals         | `test/features/tool/{tool_card,approval_bar,permission_approval_popup}_test.dart`                                                                                                                                                             | Widget-level. No per-call-isolation test (§11.2).                                                                                                                    |
| Layout / a11y             | `test/features/layout/{adaptive_layout,adaptive_workbench_ui,execution_path_banner,mobile_responsive_e2e,resize_handle_ui}_test.dart`                                                                                                         | Real breakpoint and overflow assertions.                                                                                                                             |
| Chat                      | `app/test/features/chat/*_test.dart`                                                                                                                                                                                                          | Mock-backed.                                                                                                                                                         |
| Studio                    | `test/studio/{artifact_models_diff,rich_artifacts_renderers,studio_surfaces_navigation,webview}_test.dart`                                                                                                                                    | Tests the **simulated** WebView (§20.3).                                                                                                                             |
| Desktop / web integration | `integration_test/desktop_e2e_test.dart` (77 lines), `integration_test/web_e2e_test.dart`                                                                                                                                                     | **Rubber stamps.** See §20.2.                                                                                                                                        |

### 20.2 Rubber stamps, named

| Test                                               | Why it is a rubber stamp                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `integration_test/desktop_e2e_test.dart`           | [Cited] lines 52-58: `if (sendButton.evaluate().isNotEmpty) { tap } else { receiveAction }` — the test passes whether or not the send button exists. [Cited] lines 66-70: the Stop tap is likewise wrapped in `if (...isNotEmpty)`, so a missing stop button is a pass. [Cited] line 73: the final assertion is `expect(find.byType(ChatScreen), findsOneWidget)` — it asserts the screen still exists, not that anything streamed. The only real assertion is line 60-63, that `createConversation` was recorded. |
| `integration_test/desktop_e2e_test.dart` (backend) | [Cited] line 24: `final backend = MockScriptedBackend();`. [`docs/app.md`](app.md) §10 describes level **E** as "`integration_test` driving the real `LocalBackend` with the tiny synthetic model". It does not. There is no `LocalBackend` integration test anywhere in `app/`.                                                                                                                                                                                                                                   |
| `app/test/studio/webview_test.dart`                | Exercises a widget that only _simulates_ a WebView (§20.3), so a green result says nothing about real JS execution.                                                                                                                                                                                                                                                                                                                                                                                                |

**Conditional assertions (`if (finder.evaluate().isNotEmpty)`) are banned in acceptance tests.** A test
that cannot fail is a comment. `FLM-APP-19`.

### 20.3 The WebView sandbox is a simulator, not a sandbox

[Measured] The Dart packages actually imported anywhere under `app/lib` are exactly:
`ferrislm_app`, `flutter`, `flutter_riverpod`, `flutter_rust_bridge`, `freezed_annotation`, `web`.
There is **no `webview_flutter`**, no `file_picker`, no `flutter_secure_storage`, no `desktop_drop`, no
`http`.

[Cited] `app/lib/src/features/studio/presentation/webview_sandbox_bridge.dart:355-379`
(`_evaluateAndReportTelemetry`): the widget **string-matches the HTML source** for `'TypeError'`,
`'Cannot read properties of null'`, `'throw new Error'` or `'null.addEventListener'`, and on a match
fabricates a `RuntimeErrorObservationEvent` with a hardcoded message
(`'Uncaught TypeError: Cannot read properties of null'`), a hardcoded `sourceLine: 12`, and a hardcoded
stack trace. Otherwise it emits a hardcoded
`'Interactive app sandbox initialized cleanly (0 errors)'`.

No JavaScript is executed. No `window.__flm_observer` is installed in any engine. The self-heal loop in
[`docs/app_studio.md`](app_studio.md) §5.2 is therefore [Specified], and the
`e2e_webview_sandbox_observer_loop.json` fixture validates the simulator against itself. `FLM-APP-20`.

Similarly, [Cited] `app/lib/src/core/services/file_picker_io.dart:5-11` — `pickFiles` returns
`<AttachmentItem>[]` (an empty list) unless `FilePickerService.debugOverrideFiles` is set. The "Real File
Ingestion (No Mocks)" claim in [`docs/app_studio.md`](app_studio.md) §6.2 is false. `FLM-APP-21`.

### 20.4 Tests that must be written

None of these files exists yet; the directory column names where each one goes.

| Planned test file                  | Directory                  | Gate | Pins                                                                                               |
| ---------------------------------- | -------------------------- | ---- | -------------------------------------------------------------------------------------------------- |
| `native_artifact_test.rs`          | `crates/flm-ffi/tests/`    | A3   | Asserts a `cdylib` is produced for the host target                                                 |
| `local_backend_e2e_test.dart`      | `app/integration_test/`    | A5   | Drives the real `LocalBackend` against the tiny synthetic model (`scripts/gen_tiny_hf_fixture.py`) |
| `download_resume_test.dart`        | `app/test/features/model/` | A6   | Interrupt → resume; asserts `.part` survives and byte count is sub-linear                          |
| `remote_host_drop_test.dart`       | `app/test/features/chat/`  | A7   | Host killed mid-stream → exactly one `Error` terminal event, partial text preserved                |
| `local_mode_no_sockets_test.dart`  | `app/test/features/chat/`  | A5   | Local mode opens zero sockets                                                                      |
| `think_stream_granularity_test.rs` | `crates/flm-agent/tests/`  | A8   | A reasoning block containing `a < b` yields O(1) events, not one per byte                          |
| `approval_isolation_test.dart`     | `app/test/features/tool/`  | A8   | A pending approval on call #1 does not stall call #2                                               |
| `android_smoke_test.dart`          | `app/integration_test/`    | A9   | Launch, one mocked turn, no `dlopen` error in logcat                                               |

---

## 21. Memory budget and CI safety

- **Peak RSS budget**: the harness must stay below **500 MB RSS**. This is a budget, not a measurement —
  it has not been instrumented; see `FLM-APP-22`.
- **CI execution**: headless, no Vulkan hardware dependency (§15 rule 5).
- **Leak prevention**: every subscription, virtual timer and controller is closed per turn. The
  `model_manager_provider` pattern ([Cited] `model_manager_provider.dart:77` `sub.cancel()` in `dispose`)
  is the reference implementation.
- **No real weights in the default suite**: `MockBackend` is the default everywhere; real weights only
  behind `FLM_TEST_REAL_WEIGHTS=1`.
