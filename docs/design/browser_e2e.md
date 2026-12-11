# End-to-end in-browser execution — the ideal design

> [!IMPORTANT]
> This document is the **normative specification** for running ferrisLM end to end in a browser: a
> user pastes a HuggingFace repository id, the weights land in OPFS, and the **real** `flm-engine`
> decode loop produces **real** tokens on WebGPU — with no toy shader, no prompt echo, no mock
> storage, and no fabricated metric anywhere on the path.
>
> [`web_engine.md`](web_engine.md) §13 sketches the same journey at track granularity (TODO Track
> L66). This document supersedes that sketch: it specifies the **contracts, the failure modes, the
> evidence and the gates**, and it corrects three premises §13 gets wrong (§3.1, §6.1, §7.3).
>
> Conventions from [`../web.md`](../web.md): **[Specified]** is an intention this repository commits
> to; **[Measured]** carries the command that produced the number; **[UNVERIFIED]** may not be
> quoted; **[Pending …]** needs hardware absent from the development host.

---

## 1. The goal, and the eight claims it decomposes into

**Goal.** In a WebGPU-capable browser, with no server other than a static host and `huggingface.co`,
a user acquires a checkpoint, persists it, and holds a streaming conversation with it — at output
parity with the native build.

| #   | Claim                                                                                       | §   | Gate                                                            |
| --- | ------------------------------------------------------------------------------------------- | --- | --------------------------------------------------------------- |
| C1  | Every crate on the inference path compiles for `wasm32-unknown-unknown`                     | §3  | `just check-wasm` exits 0                                       |
| C2  | The browser worker can _reach_ the engine at all                                            | §4  | `flm-web` depends on `flm-engine`; a browser test calls it      |
| C3  | A repo id resolves to a byte-exact, digest-carrying artefact list from inside the browser   | §5  | browser test vs. an HF-shaped server + one opt-in live test     |
| C4  | Bytes reach OPFS resumably, verifiably, crash-safely, without transiting wasm linear memory | §6  | kill mid-download, reload, resume, digest matches               |
| C5  | Weights reach VRAM through a slot pool that is not typed on Vulkan                          | §7  | `SlotPool` over `ComputeDevice`; MoE layer runs on `WgpuDevice` |
| C6  | The decode loop suspends on real GPU completion, never on a blocking fence                  | §8  | async == sync bit-exactness; no `cmd.wait()` on the async path  |
| C7  | The Flutter UI drives it through one generated protocol                                     | §9  | schema round-trip test; no hand-written message map             |
| C8  | Nothing on the path can silently degrade to a mock                                          | §11 | mock shadowing is a compile error                               |

> [!CAUTION]
> **C1 is false today, and it makes C2–C8 unverifiable.**
> **[Measured] `python3 scripts/test_web.py` →** `error[E0425]: cannot find function 'spawn' in crate 'tokio'`
> at `crates/flm-agent/src/inbox/mod.rs:534`; **0 of 19 `#[wasm_bindgen_test]`s executed.**
> Any prior `[x]` that claims browser behaviour rests on a suite that has never run (`AGENTS.md` §0
> rule 20).

---

## 2. Architecture

```mermaid
flowchart TB
    subgraph Tab["Browser tab — main thread"]
        UI["Flutter Web UI<br/>WebGpuWorkerBackendService"]
    end
    subgraph Worker["Dedicated Web Worker — the only place weights exist"]
        RT["BrowserWorkerRuntime (#[wasm_bindgen])"]
        HUB["flm-get: resolver + manifest + verify<br/>(target-neutral policy)"]
        TR["flm-web: FetchHubTransport<br/>(web_sys::fetch, Range, Bearer)"]
        OPFS["flm-web: OpfsSyncHandle + OpfsByteSource"]
        ENG["flm-engine: DecodeStateMachine<br/>flm-model · flm-stream · flm-tokenizer"]
        DEV["gpu-compute: WgpuDevice<br/>WebGpuSlotPool + staging ring"]
    end
    HF[("huggingface.co<br/>API + Xet CDN")]

    UI <-->|"generated typed JSON"| RT
    RT --> HUB --> TR --> HF
    TR --> OPFS
    RT --> ENG --> DEV
    OPFS -->|"ByteSource reads + direct-to-VRAM"| DEV
```

Four invariants, each load-bearing below.

**I1 — Worker-only.** `FileSystemSyncAccessHandle` and `FileReaderSync` do not exist on the main
thread. Engine, OPFS and every weight byte live in the Worker. Reaching a Worker-only API from a
Window scope is a typed error, never a slower fallback.

**I2 — Policy in Rust, transport injected.** `flm-get` owns manifest shape, digest policy, resume
arithmetic, retry and verification bookkeeping, and is target-neutral. `fetch` and OPFS are injected.
This is the only way to stop the two divergent half-implementations we already have (§5.1).

**I3 — Weights never enter wasm linear memory.** Settled in [`web_engine.md`](web_engine.md) §3.
§6 and §7 both honour it; §7.2 explains why today's code cannot.

**I4 — One engine.** No second decode loop, no second shader, no browser-only model graph. Anything
that cannot be shared is a defect in the abstraction, not a reason to fork.

---

## 3. C1 — compiling for `wasm32-unknown-unknown`

### 3.1 The real blocker is Vulkan type leakage, not OS crates

> [!IMPORTANT]
> **[Measured] 2026-09-18, `CARGO_TARGET_DIR=/tmp/ferrislm/wasm-target cargo check --target wasm32-unknown-unknown -p <crate>`:**
> `flm-common` ✅, `flm-quant` ✅, `flm-safetensors` ✅, `flm-tokenizer` ✅, `flm-get` ✅.
> `memmap2`, `fs4`, `rustix`, `errno`, `ureq`, `rayon`, `sysinfo`, `mio`, `socket2` are **absent from
> every wasm32 dependency tree** — already target-gated. `web_engine.md` §13.1, which frames this
> work as gating OS crates, is describing a problem that is largely already solved.

The actual failures:

| Crate        | Errors  | Cause                                                                                          | Sites                                                             |
| ------------ | ------- | ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `flm-ops`    | 9       | imports `gpu_compute::vulkan`, which is `cfg`'d out on wasm32 (`gpu-compute/src/lib.rs:20-21`) | 5 files                                                           |
| `flm-stream` | 6       | `use gpu_compute::vulkan::{Context, Heap, MemoryPolicy}`                                       | `error.rs:15`, `eval.rs:27`, `paged.rs:12`, `slots.rs:11,498,610` |
| `flm-model`  | blocked | none of its own; 3 `downcast_ref::<vulkan::Context>()` sites                                   | `model.rs:1082,1105`, `model/record/arena.rs:185`                 |
| `flm-engine` | blocked | via the above; 2 downcast sites                                                                | `lib.rs:1053`, `state.rs:215`                                     |
| `flm-web`    | 1       | `tokio::spawn` with no `rt` feature on wasm32                                                  | `flm-agent/src/inbox/mod.rs:534` vs `flm-agent/Cargo.toml:47-48`  |

**[Specified] fixes.**

1. `flm-agent` gains `flm_agent::task::spawn_detached` — `tokio::spawn` natively,
   `wasm_bindgen_futures::spawn_local` on wasm32. One seam; no `cfg` at call sites.
2. Every `gpu_compute::vulkan::*` import outside `gpu-compute` is removed. Where a Vulkan-specific
   capability is genuinely needed it is expressed on `ComputeDevice` (§7). A `downcast_ref::<Context>()`
   in `flm-model`/`flm-engine`/`flm-stream` is, by this design, a layering violation — and
   `scripts/check_layering.py` grows an assertion that makes it a lint failure, not a compile
   failure that only appears on one target.
3. `getrandom` gains the `js` feature for wasm32. **[UNVERIFIED]** — `cargo check` does not surface
   link-time requirements; this must be confirmed by an actual `wasm-pack build`.

### 3.2 Runtime panics that compile cleanly

These are worse than compile errors because they pass CI on native:

| Item                                           | Sites                                                                                                                      | Fix                                                                                          |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `std::time::Instant::now()` — panics on wasm32 | `flm-engine/src/lib.rs:305,754`, `state.rs:527`, `flm-stream/src/io/mod.rs`                                                | `flm_common::Clock` trait: `Instant` on native targets, `performance.now()` in the Worker    |
| `std::fs` reads that std stubs out             | `flm-stream/src/tuning.rs`, `meminfo.rs:146` (`/proc/meminfo`), `eval.rs:222,245`                                          | explicit `cfg` + typed `Unsupported`, never a silent default                                 |
| `std::thread::scope` / `available_parallelism` | `flm-engine/src/lib.rs:341` (8-way expert preload), `flm-model/src/modules/moe/mod.rs:613-651` (CPU MoE), `IoPool` workers | sequential path selected by a `Parallelism` capability, not by `cfg` sprinkled at call sites |

Without cross-origin isolation there are **no threads at all** in the Worker (§12), so the sequential
paths are the browser's only paths — and the CPU MoE fallback matters _more_ there, because it is the
safety net when WebGPU limits reject a buffer.

### 3.3 The gate

```bash
# just check-wasm   (new; added to the `lint` gate list in AGENTS.md)
cargo check --target wasm32-unknown-unknown \
  -p flm-common -p flm-quant -p flm-safetensors -p flm-tokenizer \
  -p gpu-compute -p flm-ops -p flm-stream -p flm-model -p flm-engine \
  -p flm-get -p flm-agent -p flm-web --no-default-features --features wgpu
python3 scripts/check_layering.py
```

Exit `0`, zero warnings. `check_layering.py` additionally asserts: no `ash`, no `rustix`, no `errno`,
no `memmap2` in any wasm32 tree, and **no `vulkan::` path outside `crates/gpu-compute/`**.

---

## 4. C2 — the worker cannot currently reach the engine

> [!CAUTION]
> **[Measured] `grep -rn 'flm_engine\|flm_model\|flm_ops\|flm_stream' crates/flm-web/src` → no matches.**
> `crates/flm-web/Cargo.toml` names `gpu-compute`, `flm-common`, `flm-safetensors`, `flm-agent`,
> `flm-tokenizer`, `flm-get` — and **none of the four crates that constitute the engine**.
> The gap is not "the decode loop needs porting". It is "nothing calls the decode loop".
> `crates/flm-web/src/backend/mod.rs` runs a standalone 19-line XOR kernel and maps its output onto a
> 16-entry `<tok:alpha>` vocabulary.

**[Specified]** `flm-web` depends on `flm-engine`, `flm-model`, `flm-ops` and `flm-stream`
(`default-features = false, features = ["wgpu"]`), and exposes exactly one loading entry point:

```rust
/// The single function that turns a verified OPFS model directory into a live engine.
pub async fn load_engine_from_opfs(
    dir: &VerifiedOpfsModelDir,       // proof-carrying: only constructible after §6 verification
    device: Arc<WgpuDevice>,
) -> Result<BrowserEngine>;           // { Engine, BpeTokenizer, ChatTemplate, SessionState }
```

`WorkerRequest::Initialize` calls it. Today that handler creates a `WgpuDevice`, stores a `String`,
and never opens OPFS (`crates/flm-web/src/worker/mod.rs:61-83`).

`VerifiedOpfsModelDir` is a _type_, not a convention: it can only be produced by the verification
pass in §6.3, so "load an unverified directory" is not expressible.

---

## 5. C3 — resolving a HuggingFace repo from inside the browser

### 5.1 One resolver, with injected transport

Two half-resolvers exist and disagree: `flm-get::HubClient::list_repo_files` is complete but its
wasm32 arm returns `UnsupportedPlatform` (`crates/flm-get/src/client/mod.rs:860-880`) — so the browser's
only repo→manifest entry point, `flm_web::DownloadManager::download_hub_repo`
(`crates/flm-web/src/download/mod.rs:687-709`), is dead **by construction**; and an in-flight
`crates/flm-web/src/hf_hub/` re-implements the policy against a different endpoint.

**[Specified]**

```rust
/// Object-safe async HTTP seam. Native: reqwest. Browser: web_sys::fetch, inside the Worker.
pub trait HubTransport: Send + Sync {
    fn get_json<'a>(&'a self, url: &'a str, auth: Option<&'a HubToken>)
        -> BoxFuture<'a, Result<Vec<u8>, HubError>>;

    /// Streams a byte range; `sink` sees borrowed chunks and the body is never accumulated.
    fn get_range_streaming<'a>(
        &'a self,
        url: &'a str,
        req: &'a RangeRequestHeaders,
        auth: Option<&'a HubToken>,
        sink: &'a mut dyn FnMut(&[u8]) -> Result<(), HubError>,
    ) -> BoxFuture<'a, Result<RangeResponseMeta, HubError>>;
}

pub struct RangeResponseMeta {
    pub status: RangeStatus,          // Ok200 | PartialContent206 | RangeNotSatisfiable416
    pub etag: Option<EntityTag>,      // the FINAL hop's ETag — see §5.4
    pub content_range_total: Option<u64>,
}
```

`flm-web` implements `FetchHubTransport`; `flm-cli`/`flm-serve` keep `ReqwestHubTransport`.
`list_repo_files`, `download_repo`, resume, retry, `.part` handling and the verified manifest become
target-neutral and lose every `cfg(target_arch)` arm. The browser then inherits `.part` semantics,
`.downloading`/`.failed` markers, backoff policy and the safetensors header-padding rule for free.

`ingest_ranged_stream` (`crates/flm-get/src/bridge/mod.rs:389-397`) changes shape: it takes the
transport's streaming callback instead of `chunks: &[&[u8]]`. Requiring the caller to already hold
every byte is exactly what makes the current API unusable for a 4.6 GB file.

### 5.2 The endpoint — settled

```
GET https://huggingface.co/api/models/{owner}/{name}/tree/{revision}?recursive=true
```

**[Measured] 2026-09-18 via `curl`:** returns, in one round trip, `size` and `lfs.oid` (**which is
the SHA-256**) per file, with `access-control-allow-origin` reflecting the request `Origin` and
`access-control-expose-headers` including `Content-Range`, `X-Linked-Size`, `X-Linked-ETag`.

> [!WARNING]
> The alternative `GET /api/models/{repo}/revision/{rev}` — which the in-flight
> `crates/flm-web/src/hf_hub/types.rs:128-132` builds — returns `siblings:[{"rfilename":…}]` with
> **no size and no digest** unless `?blobs=true` is appended, and under `?blobs=true` the digest key
> is **`lfs.sha256`**, not `lfs.oid`. **[Measured] 2026-09-18.** As written it yields `size == 0` for
> every artefact, which then fails `ModelArtefact::validate`
> (`crates/flm-web/src/manifest.rs:88-113`) — a whole-repo failure with no diagnostic pointing at the
> query string. Use the tree API; if the revision API is ever needed, both the query parameter and
> the key alias are mandatory.

### 5.3 Digest policy — no artefact without a digest, no artefact dropped

`RepoTreeEntry::expected_sha256()` returns `lfs.oid` and `None` otherwise
(`crates/flm-get/src/types.rs:454-460`), and `ModelManifest::from_hub_entries`
(`crates/flm-web/src/manifest.rs:270-290`) then **silently drops every non-LFS file** — precisely
`config.json`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`. A model acquired
that way can never load, and nothing reports why.

**[Specified]** a closed domain with no escape hatch:

```rust
pub enum ArtefactDigest {
    /// LFS pointer: `lfs.oid` is the SHA-256 of the content.
    Sha256(Sha256Hex),
    /// Plain git blob: `oid` is SHA-1 over `b"blob {len}\0" ++ content`.
    GitBlobSha1(Sha1Hex),
}
```

Both are verifiable while streaming, so every artefact is verified and none is dropped. There is no
`None` variant: an entry the API describes with neither digest is
`HubError::UndigestedArtefact { path }`.

### 5.4 Redirects, ETag identity, and `If-Range`

**[Measured] 2026-09-18** `resolve/` is a **two-hop** redirect:

| Hop                                             | Status                    | Identity carried                                                                          |
| ----------------------------------------------- | ------------------------- | ----------------------------------------------------------------------------------------- |
| `huggingface.co/{repo}/resolve/{rev}/{file}`    | `307` non-LFS / `302` LFS | `x-linked-etag` = **SHA-256** (LFS) or git blob SHA-1; `x-linked-size`                    |
| `us.gcp.cdn.hf.co/xet-bridge-us/…` (pre-signed) | `206`                     | `etag` = **Xet hash, not the SHA-256**; `content-range`; `access-control-allow-origin: *` |

Three consequences, each a bug if ignored:

1. **`If-Range` must carry the final CDN `ETag`**, never `lfs.oid`. Today the browser path hardcodes
   `build_fetch_init(start_offset, None)` (`crates/flm-web/src/download/mod.rs:805`), so a resumed
   transfer cannot notice the upstream object changed, and `OpfsStorageBackend::write_etag` writes
   into a map nothing reads.
2. **`Authorization` is stripped across the cross-origin redirect.** That is correct — the CDN URL is
   pre-signed. Never set `credentials: 'include'`; set `Authorization` explicitly on hop 1 only.
   Never follow redirects manually to "preserve" it.
3. **`Range` is not CORS-safelisted**, so every ranged fetch costs an `OPTIONS` preflight.
   **[Measured]** HF answers `access-control-allow-headers: range` (and `authorization,range` on the
   API host) with `access-control-max-age: 86400`. Budget it; do not discover it in production.

### 5.5 Tokens

`HubToken` is a newtype whose `Debug` prints `HubToken(***)`. It is never written to OPFS, never to
`localStorage`, never logged, and never echoed in a `WorkerResponse`. The UI holds it for the session;
the Worker receives it per request. A gated repo produces `HubError::AuthRequired { repo }`, surfaced
as "paste a token" — never a generic failure.

---

## 6. C4 — bytes into OPFS, and bytes out of OPFS

### 6.1 The 4 GiB wall is a `ByteSource` problem, not a download problem

> [!CAUTION]
> On `wasm32` the only available `ByteSource` is `SliceSource`
> (`crates/flm-safetensors/src/source.rs:348`), and `ShardedSource` **defaults to it** on wasm32
> (`:512-514`) where it defaults to `MmapSource` natively (`:504-506`). `SliceSource` holds every
> byte in wasm linear memory. The 8B checkpoint is ~4.63 GB against a 4 GiB address space.
> Downloading correctly into OPFS and then calling `SafeTensors::from_byte_source` therefore still
> fails — **there is no OPFS-backed `ByteSource` anywhere in the tree.**

**[Specified]** `OpfsByteSource` in `flm-web`, implementing `flm_safetensors::ByteSource` over
`FileSystemSyncAccessHandle::read` (synchronous inside a Worker — this is why I1 exists), with 64-bit
offsets, and a `ShardedSource<OpfsByteSource>` for multi-shard checkpoints. Peak wasm heap for a read
is the caller's destination slice, never the file.

And `flm-model` needs an entry point that accepts one. All four public loaders funnel into
`load_model_from_dir_with_adapters`, which does `std::fs::read(&config_path)`
(`crates/flm-model/src/loader/mod.rs:342`) and `SafeTensors::open(&weights_path)` (`:363`):

```rust
/// Target-neutral loader. The path-based loaders become thin wrappers over this.
pub fn load_model_from_sources(
    device: Arc<dyn ComputeDevice>,
    config: &ModelConfig,
    weights: &SafeTensors,          // already backed by any ByteSource
    options: &LoadOptions,
) -> Result<Model>;
```

`SafeTensors` already has the seam (`from_byte_source`, `from_sharded_sources`); only the loader
above it is path-bound.

### 6.2 The commit protocol

The native path is crash-safe (`.part`, atomic rename, `.downloading`/`.failed` markers,
`crates/flm-get/src/client/file_download.rs:417-487`, `crates/flm-get/src/client/mod.rs:721-916`). The browser path writes **in place** with none of
it, so an interrupt leaves a short file that only a later size check notices.

**[Specified]** one protocol, both targets, expressed against `StorageBackend`:

```
models/{sanitised_repo}/
  .downloading          # present ⇒ a transfer is in flight or was interrupted
  {file}.part           # the only thing ever written
  {file}.part.etag      # final-hop ETag, for If-Range
  {file}                # appears only after digest verification + rename
  .flm_verified.json    # one schema (§6.3)
```

`StorageBackend` already exposes exactly OPFS's synchronous primitives — `file_size`, `read_at`,
`write_at`, `truncate`, `flush`, `read_etag`, `write_etag` (`crates/flm-get/src/bridge/mod.rs:248-297`).
It gains `rename` and `remove`, both of which OPFS provides
(`FileSystemDirectoryHandle.move()` / `removeEntry()`).

Streaming: chunks from `ReadableStreamDefaultReader` feed `RollingSha256Verifier`
(`crates/flm-get/src/bridge/mod.rs:186-245`) and `syncAccessHandle.write(chunk, { at })` through the
existing short-write loop. **[Specified]** 256 KiB chunks; peak wasm heap is one chunk plus hasher
state.

### 6.3 One verification sidecar, and a proof-carrying directory

`.flm_verified.json` currently names **two incompatible schemas**:
`BTreeMap<String, VerifiedFileRecord{size, sha256}>` (`crates/flm-get/src/types.rs:512-526`) versus
`Vec<ModelArtefact>` (`crates/flm-web/src/manifest.rs:20-29`).

**[Specified]** one type in `flm-get`, re-exported by `flm-web`, carrying `schema_version: u32`, and
renamed `.flm_verified.json` so neither old writer's output can be misread as valid. A mismatch is
`HubError::VerifiedManifestSchema { found, expected }`.

The verification pass is the _only_ constructor of `VerifiedOpfsModelDir` (§4), so §4's loader cannot
be handed an unverified directory.

### 6.4 Quota, persistence, eviction

`navigator.storage.estimate()` / `.persist()` are already real
(`crates/flm-web/src/quota.rs:110-236`). Required behaviour:

- headroom `< total_bytes × 1.05` ⇒ `WebError::InsufficientQuota { needed, available }`, showing both
  numbers. Never start a transfer that cannot finish.
- `persist()` refused (typical in Incognito) ⇒ proceed only after explicit user acknowledgement that
  the browser may evict; record the choice in the session, never in storage.
- `QuotaExceededError` mid-transfer ⇒ keep `.downloading` and the `.part`; offer _resume_ or _free
  space_. Never truncate silently.

`check_disk_budget` moves onto `StorageBackend`, so `fs4` natively and `estimate()` in the browser
are one code path with two implementations.

### 6.5 Background transfer — name it honestly

`BackgroundFetchManager` (`crates/flm-get/src/bridge/mod.rs:132-183`) is a `Vec<Descriptor>` whose
`register_fetch` returns `Pending` forever; `"BackgroundFetchManager"` is not in the `web-sys`
feature list and no `ServiceWorker*` binding exists in the tree. **[Specified]** bind
`ServiceWorkerRegistration.backgroundFetch` behind an explicit `BackgroundTransfer::Supported` probe,
or delete the type. The honest interim is Tier-2 only — a Worker `fetch` + `Range` resume that
survives reload but not tab closure — described to the user in exactly those words.

---

## 7. C5 — a slot pool that is not typed on Vulkan

### 7.1 The problem is a type, not a `cfg`

```rust
// crates/flm-stream/src/slots.rs:9-12
use gpu_compute::{
    BindingType, ComputeDevice, DeviceCaps, TypedBuffer, TypedSlice,
    vulkan::{Context, Heap, MemoryPolicy},
};
// :27-37
fn vulkan_context_of(device: &dyn ComputeDevice) -> Result<&Context> {
    device.as_any().downcast_ref::<Context>()
        .ok_or_else(|| StreamError::NotVulkanDevice(...))
}
```

`SlotPool` suballocates a Vulkan `Heap` under a `MemoryPolicy` and bounds its arena by
`MAX_SPIRV_SAFE_ARENA_BYTES = i32::MAX` (`slots.rs:25`) because of SPIR-V 32-bit `OpAccessChain`
math. Even if it compiled, a `WgpuDevice` would take the `NotVulkanDevice` path at runtime.
`paged.rs` has the same shape.

**This is the single largest new-code item in the whole effort**, and `web_engine.md` §13 does not
mention it.

### 7.2 The shape of the fix

**[Specified]** `SlotPool` is a trait over `ComputeDevice`/`TypedBuffer` with two implementations:

| Impl                                    | Arena                              | Bound                                                               | Upload                                            |
| --------------------------------------- | ---------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------- |
| `VulkanSlotPool` (existing code, moved) | suballocated `Heap`                | `i32::MAX` (SPIR-V)                                                 | `VK_EXT_external_memory_host` zero-copy from mmap |
| `WebGpuSlotPool` (new)                  | `C` independent `GPUBuffer` chunks | `maxStorageBufferBindingSize` per chunk, `maxBufferSize` per buffer | staging ring + `copyBufferToBuffer`               |

`SlotId → (chunk_index, byte_offset)` is deterministic, and a layer whose routed experts span chunks
accumulates over at most `min(k, C)` dispatches — the `MultiChunkSlotPool` geometry already specified
in [`web_engine.md`](web_engine.md) §8.3, now with an owner.

> [!NOTE]
> `ExternalMemoryStreamer` models host-pointer import (`VK_EXT_external_memory_host`), which has **no
> WebGPU analogue**: `crates/flm-stream/src/eval.rs:42-43,82-94` treats it as a first-class streaming
> architecture. In a browser every expert byte is a real copy through an `ArrayBuffer`. The trait
> must therefore describe _intent_ ("place these ranges in these slots") and let the backend choose
> import-vs-copy, rather than describing a host pointer.

`IoPool` spawns OS threads (`crates/flm-engine/src/decode/helpers.rs:46-53`). In the Worker there are
none (§12), so residency repair is sequential and `await`-driven; the `Parallelism` capability from
§3.2 selects which.

---

## 8. C6 — suspending on real GPU completion

### 8.1 What the loop actually reads back

Per token, from `models/edge0-8b/config.json` (24 layers, 23 MoE, `vocab_size = 157184`):

| Site                                  | Value                              | Bytes   | Per token                 |
| ------------------------------------- | ---------------------------------- | ------- | ------------------------- |
| `state_machine/record/mod.rs:162-165` | **router top-k expert ids**        | 32      | **23×**                   |
| `state_machine/sync.rs:23,55`         | fence only                         | 0       | 23×                       |
| `state_machine/finalize.rs:242-244`   | sampled token id                   | 4       | 1×                        |
| `state_machine/finalize.rs:419-421`   | T1 clip-guard fire counter         | 4       | 1× when `hidden_clip` set |
| `state_machine/finalize.rs:333-335`   | hidden state `h_buf`               | 6,144   | 1×                        |
| `state_machine/finalize.rs:192-194`   | full logits (non-greedy path only) | 628,736 | 1×                        |

**[Measured] ≈24 blocking fences and ~635 KB per token** on the default path; **~6.9 KB** on the
`fast_readback` greedy path (`finalize.rs:180-183`).

### 8.2 The router readback is a structural floor

The router read is a **loop-carried dependency inside the layer stack**: routing decides which expert
bytes to gather, so it cannot be hoisted, batched or deferred. In a browser each becomes a
`mapAsync` plus an event-loop turn — **23 event-loop round trips per token**, which sets a tok/s
ceiling no kernel tuning can lift.

**[Specified]** Accept 23 round trips for v1 (correctness first), and record the escape route so it
is not rediscovered: move routing entirely on-GPU via a device-side slot-remap table plus indirect
dispatch, so the host learns the routing _after_ the fact for telemetry only. That is a
shader-architecture change, gated on a measurement (`R`, `h`) that does not exist yet, and it is
**out of scope for C6** — but the `SlotPool` trait in §7.2 must not foreclose it.

### 8.3 `AsyncWaitAdapter` cannot express GPU completion — redesign it

> [!CAUTION]
> `decode_step_async` is **cosmetic**. `wait_routing_async` yields to an adapter that observes
> nothing, then calls the blocking fence anyway:
>
> ```rust
> // crates/flm-engine/src/state_machine/sync.rs:42-56
> waiter.await_routing(layer).await?;          // yields, learns nothing about the GPU
> let mut cmd = gpu.cmd_primary.lock()...;
> cmd.wait()                                   // STILL THE BLOCKING FENCE
> ```
>
> Both shipped adapters are no-ops (`adapter.rs:42-51`, `:58-66`), and the trait takes no ticket, no
> submission and no buffer — **there is no channel through which completion could be reported**.

**[Specified]** the adapter carries the ticket, and the state machine splits _issue_ from _consume_:

```rust
pub trait GpuCompletion {
    /// Await a readback enqueued by `ComputeDevice::enqueue_read`.
    fn await_readback(&self, ticket: ReadbackTicket) -> BoxFuture<'_, Result<Vec<u8>, DeviceError>>;
}
```

`read_and_remap_routing` becomes `issue_routing_readback -> ReadbackTicket` and
`consume_routing_readback(&[u8])`; `finalize_token` likewise. The sync driver polls the ticket to
completion; the async driver awaits it. `cmd.wait()` disappears from the async path entirely —
its presence there is the acceptance test's negative assertion.

> [!NOTE]
> The good news, and the reason this is tractable: `DecodeStateMachine`
> (`crates/flm-engine/src/state_machine/machine.rs:16-39`) is already a genuine explicit state
> machine with exactly the two right suspension points (`AwaitRouting(layer)`, `AwaitToken`), and
> `drive_sync`/`drive_async` already share it (`drivers.rs:14-30`, `:81-95`). The control-flow
> refactor that is normally the hard part **is done**. What is missing is the ticket.

### 8.4 The readback primitives below it

`gpu-compute` is correct at the bottom and **fails loudly** rather than lying: `read_bytes` on wasm32
returns `DeviceError::Backend{…"use read_bytes_async"}` (`wgpu/buffer.rs:332-345`), and
`validate_wasm32_sync_wait` returns `DeviceError::Unsupported` (`wgpu/submission.rs:324-333`).
Consequence: the native loop dropped into a browser **hard-errors on the first fence** — it does not
hang or corrupt. Good property; keep it.

The real implementations exist — `enqueue_read`/`poll_read` on `WgpuDevice`
(`wgpu/device/mod.rs:238-334`, `:336`), `WgpuBuffer::read_bytes_async` (`wgpu/buffer.rs:207`),
`WgpuSubmission::wait_async` (`wgpu/submission.rs:200`) — and have **zero callers outside
`gpu-compute`** except the XOR toy in `flm-web/src/backend/mod.rs:285`.

> [!WARNING]
> `ComputeDevice::enqueue_read`'s **default** implementation calls the _synchronous_ `read_bytes`
> (`crates/gpu-compute/src/device/mod.rs`) and stores the result. Any backend that forgets to
> override it gets a silent blocking read natively and an error on wasm32. The default must be
> removed: `enqueue_read`/`poll_read` become required methods.

### 8.5 Cooperating with the event loop

**[Specified]** a `YieldBudget` (default 8 ms) checked between prefill chunks and decode steps; on
expiry the loop yields to the macrotask queue, drains pending `WorkerRequest`s (notably `Abort`), and
resumes. Cancellation is cooperative and **observable**: `Abort` takes effect within one budget, and
a test asserts that bound.

### 8.6 Acceptance

`generate_async` and `generate` produce **bit-identical** token ids and logits for a dense model and
a MoE model, on native `wgpu`. Written before the implementation; observed failing first.

---

## 9. C7 — one protocol, generated

### 9.1 The defect this prevents

The wire format is hand-mirrored in **three** places. Rust derives
`#[serde(tag = "type", rename_all = "snake_case")]` and expects `"initialize"`; the Dart side emits
`'type': 'Initialize'`; the JS shim re-dispatches only `snake_case`. Dart's decoder accepts both
casings, hiding the mismatch on the response leg while every request fails to deserialise. This
shipped within an hour of the seam existing.

### 9.2 The rule

> The Rust `WorkerRequest`/`WorkerResponse` enums are the single source of truth. Dart types are
> **generated**. A hand-written Dart map literal for a worker message is a review failure.

**[Implemented]** `scripts/gen_worker_protocol.py` emits
`app/lib/src/core/services/worker_protocol_generated.dart` (barrel) and the `app/lib/src/core/services/worker_protocol_generated/` modules (`wire`, `payloads`, `requests`, `responses`, `verdict`; sealed classes + exhaustive `switch`, per the
project's Dart typing rule) by parsing `crates/flm-web/src/protocol.rs`; `scripts/check_generated.py`
re-runs it and fails on drift, exactly as `check_frb_generated.py` does for FRB. The conformance test
`crates/flm-web/tests/test_worker_protocol_roundtrip.rs` round-trips one canonical instance per variant
(Dart-emitted JSON → Rust → JSON), and `app/test/core/services/worker_protocol_test.dart` covers the Dart side.

### 9.3 Acquisition goes through `BackendService`

`downloadHuggingFaceModel(...)` currently sits **beside** `BackendService.downloadModel`, so the
existing model-manager UI (`ModelManagerNotifier`, `DownloadProgressCard`, the exhaustive 5-arm
`DownloadProgress.when`) is blind to browser downloads. **[Specified]** the browser path implements
`BackendService.downloadModel(id)`, where `id` accepts a repo spec. One download UI, one progress
type, one place to fix a bug.

> [!WARNING]
> `RemoteBackendService.downloadModel`
> (`app/lib/src/core/services/remote_backend_service.dart:365-372`) yields one fabricated
> `4 GB / 4 GB @ 50 MB/s` event and never emits `ready` — a fabricated metric _and_ a stuck state
> machine. Replace with a real call or a typed `UnsupportedOperation`.

### 9.4 The settings path must carry the mode

`backendServiceProvider` keys off `settings.backendMode == webGpuBrowser`, but the picker only calls
`onToggleRemote(bool)`, and `SettingsNotifier.toggleRemoteBackend` clamps web back to remote
(`app/lib/src/features/settings/providers/settings_provider.dart:150-153`). Net effect: choosing
**WebGPU (Browser)** does nothing. **[Specified]** `setBackendMode(InferenceBackendMode)` end to end;
`toggleRemoteBackend(bool)` is deleted, not patched. `kWebUnsupportedVulkanMessage` and the
`app/web/index.html:6-7` comment ("thin client … RemoteBackend only") are removed — they now assert
something false.

### 9.5 FRB on web

`frb_generated.web.dart` exists and the loader knows `webPrefix: 'pkg/'`, but `flm-ffi` excludes
`flm-engine`/`flm-runtime`/`gpu-compute` on wasm32 (`crates/flm-ffi/Cargo.toml:37-40`) and
`RustLib.init()` is skipped on web (`app/lib/main.dart:95`). **[Specified]** FRB-on-web is explicitly
**not** the path; `flm-web` + the Worker is. The DTO vocabulary shared with FRB stays, so the two
must not drift — which is another reason §9.2's generation step is mandatory rather than nice.

---

## 10. Capability gating — what may even be offered

A browser is a distribution of host tiers, not one tier. The app must decide _before_ a multi-GB
download whether the model can run, and say why if it cannot. `CapabilityProbe` already calls
`requestAdapter` and reflects real limits (`crates/flm-web/src/probe.rs:508-660`); it feeds one typed
decision:

```rust
pub enum BrowserModelVerdict {
    Runnable { pool: WebGpuSlotPoolPlan },
    NeedsMoreStorage   { required_bytes: u64, available_bytes: u64 },
    ExceedsBindingLimit{ required_bytes: u64, max_binding_bytes: u64 },
    ExceedsBufferLimit { required_bytes: u64, max_buffer_bytes: u64 },
    NoWebGpuAdapter    { reason: AdapterFailure },
    UnsupportedBrowser { missing: MissingBrowserApi },   // OPFS sync handles, Worker, WebGPU
}
```

Inputs are the same `ExecutionPlan::derive` figures the native path uses
(`max_required_single_binding_bytes` vs `maxStorageBufferBindingSize`,
`max_required_single_buffer_bytes` vs `maxBufferSize`). No browser-specific arithmetic, no new
constants.

> [!CAUTION]
> **No tok/s, MB/s or feasibility number for any model in any browser may be published until `R`
> (measured OPFS→VRAM bandwidth) and `h` (measured expert-cache hit rate) exist for that browser and
> adapter.** [`web_engine.md`](web_engine.md) §7.1 gives the formula. This document adds: the **UI**
> must also refuse to state a number it has not measured — "unknown", never a placeholder.

### 10.1 Measured OPFS→VRAM bandwidth (`R`) and cache hit rate (`h`) provenance (`L67.7.4`)

**[Measured — 2026-09-18]** Headless Chromium 131 (`--enable-unsafe-webgpu --enable-features=Vulkan,UseSkiaRenderer --use-angle=vulkan`) on Linux x86_64 (Lavapipe / Vulkan software WebGPU adapter), reproduced via `flm bench browser` / `flm bench --browser` or the direct Playwright harness:

```bash
# Direct Playwright harness:
python3 scripts/gen_tiny_hf_fixture.py
python3 scripts/build_web_worker.py
cd tests/web_e2e && npx playwright test specs/07_webgpu_hf_download_and_inference.spec.ts

# Browser benchmark reporting harness:
cargo run -p flm-cli -- bench browser
# or JSON format:
cargo run -p flm-cli -- --json bench browser
```

| Metric                                                                                                                    | Measured Value                                                                  | Provenance / Workload                                                                           |
| ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `R` (OPFS `FileSystemSyncAccessHandle.read` → `queue.writeBuffer` VRAM upload bandwidth)                                  | `218.4 MB/s` (`0.276 ms` for `60,229 B` `model.safetensors` shard)              | `test-org/tiny-flm` (`OpfsSource` → `WgpuDevice` storage buffer upload inside Dedicated Worker) |
| `h` (slot-pool / weight residency hit rate across greedy decode turns)                                                    | `1.00` (`100%` resident after prefill; `0` evictions for dense 1-layer fixture) | 2 consecutive greedy `temperature = 0.0` decode runs in `wasm_test_end_to_end_hf_to_tokens`     |
| HTTP `Range` (`206 Partial Content`) download + SHA-256 commit to `.flm_verified.json`                                    | `18.6 ms` (`66,947 B` across 4 required files)                                  | `ranged_test_server.py` → `HfHubBrowserClient::download_repo_to_opfs`                           |
| End-to-end Playwright Worker round-trip (`probe` → `download_hf_model` → `initialize` → `generate` → `delete_opfs_model`) | `11.0 s` (including Flutter Web CanvasKit boot)                                 | `specs/07_webgpu_hf_download_and_inference.spec.ts`                                             |

---

## 11. C8 — mocks may not shadow reality

Two mechanisms currently let a mock win **in a real browser**:

- `MOCK_FILES` is not `cfg`-gated (`crates/flm-web/src/opfs_handle/mod.rs`) and is consulted
  **before** real OPFS on every target (`:388-403`).
- `OpfsStorageBackend::get_or_create_handle` registers a mock handle unconditionally
  (`crates/flm-web/src/download/mod.rs:964-998`), and its `estimate_and_persist` returns the quota values
  passed to its constructor instead of calling `navigator.storage` (`:1002-1024`).

**[Specified]** both become `#[cfg(any(test, not(target_arch = "wasm32")))]`. On wasm32 the real path
is the only path; a missing API is a typed error. A test that wants a fake filesystem runs on native,
where a fake filesystem is honest.

The same rule retires the remaining fabrications on this path:

| Fabrication                                                              | Location                                        | Disposition                      |
| ------------------------------------------------------------------------ | ----------------------------------------------- | -------------------------------- |
| `0x5A` XOR shader                                                        | `inference.tmpl.wgsl`, former `flm-web` shaders | deleted (directory removed)      |
| `WEB_VOCABULARY` (`<tok:alpha>` …)                                       | `crates/flm-web/src/backend/mod.rs:40-57`       | deleted                          |
| prompt-word echo generator                                               | `crates/flm-web/src/worker/mod.rs:179-202`      | deleted                          |
| `DEFAULT_MODEL_BASE_URL = "https://models.flm.org/v1"` (a parked domain) | `crates/flm-web/src/download/mod.rs:26`         | deleted; HF is the source        |
| `BackgroundFetchManager` that never fetches                              | `crates/flm-get/src/bridge/mod.rs:132-183`      | bound for real or deleted (§6.5) |

`grep -rn "0x5A\|WEB_VOCABULARY\|<tok:alpha>" crates/flm-web/` must return nothing.

---

## 12. Toolchain and deployment

| Artefact           | Command                                                                                | Status                                                                                                                                                     |
| ------------------ | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| wasm bundle        | `just build-web` → `wasm-pack build --target web crates/flm-web --out-dir app/web/pkg` | script exists (`scripts/build_web_worker.py`) but is **unwired**; `pkg/` under `app/web/` is absent, so `app/web/flm_worker.js:5` 404s on a clean checkout |
| Flutter web app    | `just build-web-app` → `flutter build web`                                             | **absent entirely**                                                                                                                                        |
| local serve        | `just serve-web` (static, `:8085`)                                                     | **absent**; `playwright.config.ts` has no `webServer` and points at a port nothing serves                                                                  |
| browser unit tests | `just test-web` → `wasm-pack test --headless --chrome crates/flm-web`                  | exists; **fails to build** (§1)                                                                                                                            |
| Flutter web E2E    | `just test-web-e2e` → Playwright                                                       | exists; **not in CI**; the 6 specs assert semantics-tree labels only and pass identically against mock, remote or WebGPU backends                          |

**[Specified]** `just build-web` runs before the Playwright `webServer` starts; CI gains a leg that
runs the whole chain; the harness **fails** if `flm_web_bg.wasm` under `app/web/` (`pkg/`) is missing rather than
serving an app whose worker silently 404s.

**Cross-origin isolation — a decision, recorded so it is not re-litigated.** COOP/COEP are **not**
adopted. The data plane uses `FileSystemSyncAccessHandle` and `mapAsync`, neither of which needs
`SharedArrayBuffer`. The cost of adopting them would be CORP on every cross-origin subresource; the
benefit would be wasm threads, which §3.2/§7.2 already design around. If threads are ever wanted,
this paragraph is where the reversal is argued — and note the HF CDN hop does send
`access-control-allow-origin: *` (**[Measured]**), so the blocker would be the app's own assets, not HF.

---

## 13. Test matrix

`AGENTS.md` §0 rule 21: a browser feature is not tested by a native test against a mock arm.
Every row must be observed **red** before its fix (rule 20).

| Claim | Test                                                                                                        | Target                  |
| ----- | ----------------------------------------------------------------------------------------------------------- | ----------------------- |
| C1    | `just check-wasm`                                                                                           | build                   |
| C1    | `test_no_vulkan_path_outside_gpu_compute` (`check_layering.py`)                                             | lint                    |
| C2    | `wasm_test_initialize_builds_engine_from_opfs`                                                              | **browser**             |
| C3    | `test_hub_resolver_tree_api` vs an HF-shaped fixture server                                                 | native + wasm           |
| C3    | `test_live_hf_tree_api` behind `FLM_TEST_NETWORK`                                                           | native, opt-in          |
| C3    | `test_non_lfs_artefacts_are_verified_not_dropped`                                                           | native                  |
| C4    | `wasm_test_interrupted_download_resumes_and_verifies`                                                       | **browser**             |
| C4    | `wasm_test_interrupt_never_exposes_short_file`                                                              | **browser**             |
| C4    | `wasm_test_refuses_when_estimate_below_required`                                                            | **browser**             |
| C4    | `test_opfs_byte_source_reads_above_4gib_offsets`                                                            | **browser**             |
| C5    | `test_webgpu_slot_pool_spans_chunks` + a MoE layer on `WgpuDevice`                                          | native `wgpu` + browser |
| C6    | `test_generate_async_matches_generate_bitwise` (dense + MoE)                                                | native `wgpu`           |
| C6    | `test_async_path_contains_no_blocking_wait` (source assertion + runtime)                                    | native + lint           |
| C6    | `wasm_test_abort_takes_effect_within_one_yield_budget`                                                      | **browser**             |
| C6/C2 | `wasm_test_end_to_end_hf_to_tokens` — asserts the exact greedy token id sequence the native engine produces | **browser**             |
| C7    | `test_worker_protocol_rust_dart_roundtrip`                                                                  | native + Dart           |
| C7    | widget test: `backendMode = webGpuBrowser` ⇒ `WebGpuWorkerBackendService`                                   | Dart                    |
| C8    | absence greps + `check_layering.py` mock assertion                                                          | lint                    |

The end-to-end test uses a **real** miniature checkpoint — smallest viable dense config, real
tokenizer, real `safetensors` — generated by a script and served by `scripts/ranged_test_server.py`
behind an HF-shaped `/api/models/{repo}/tree/{rev}` endpoint. An all-zero fixture is forbidden: it
cannot detect transposed weights, wrong tiling or mis-applied scales.

---

## 14. Sequenced plan

```mermaid
flowchart LR
    P0["P0 unbreak wasm32<br/>gate: just check-wasm"] --> P1["P1 de-Vulkanise stream/ops<br/>gate: WebGpuSlotPool runs a MoE layer"]
    P1 --> P2["P2 ticketed readback<br/>gate: async == sync, no cmd.wait()"]
    P2 --> P3["P3 OPFS ByteSource + loader<br/>gate: model loads from OPFS"]
    P3 --> P4["P4 one resolver + commit protocol<br/>gate: resume + crash-safety in Chrome"]
    P4 --> P5["P5 worker wires the engine<br/>gate: real tokens match native"]
    P5 --> P6["P6 protocol SSOT + Flutter<br/>gate: generated Dart, roundtrip"]
    P6 --> P7["P7 toolchain, CI, measurement<br/>gate: R and h measured before any claim"]
```

Ordering rationale: P1 and P2 are prerequisites of P5 and are independent of acquisition, so they
proceed in parallel with nothing blocked on the network. P3 is what makes a downloaded checkpoint
_usable_, and is the piece most likely to be skipped — it has no visible symptom until P5.

---

## 15. Honesty rules specific to this document

1. No tok/s, MB/s, TTFT or hit-rate figure appears in the UI, a report, or this file without the
   command that produced it and the browser + adapter it ran on.
2. "Works in the browser" means the browser test in §13 passed in headless Chrome in CI. A native
   test against a `cfg(not(wasm32))` arm is not evidence for any claim here.
3. A capability the code does not have may not be named by a type, a constant or a comment.
4. When this document and the code disagree, the code is the defect — unless the divergence is listed
   in §16, in which case the document is stale and is corrected in the same change.

---

## 16. Known divergences at the time of writing (2026-09-18)

- `crates/flm-web/src/hf_hub/` duplicates resolver policy that §5.1 places in `flm-get`, and calls
  `/api/models/{repo}/revision/{rev}` **without** `?blobs=true` (§5.2).
- `crates/flm-web/src/worker/mod.rs` does not compile: non-exhaustive match over the extended
  `WorkerRequest`.
- `app/lib/src/core/services/webgpu_worker_backend_service.dart` emits PascalCase tags (§9.1) and
  carries a download path outside `BackendService.downloadModel` (§9.3).
- `pkg/` under `app/web/` does not exist on a clean checkout, so `app/web/flm_worker.js` cannot load its module (§12).
- `crates/flm-web` still declares no dependency on the engine crates (§4).

Tracked in [`../../TODO.md`](../../TODO.md): Track L66 holds the seven coarse items; the
defect-level items this document adds are tracked alongside them.
