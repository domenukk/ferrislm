# Rust-Owned Persistence, Session Resume & Agent Config Editing

> Status: **implemented & verified 2026-09-20** in **Track L69** (archived in [`docs/roadmap/TODO_archive_l69_l77.md`](../roadmap/TODO_archive_l69_l77.md)); 4-way `/rewind` (`CodeAndConversation`, `ConversationOnly`, `CodeOnly`, `SummarizeRange`) and pre-mutation workspace checkpoints are tracked in **Track L78.C** ([`TODO.md`](../../TODO.md)).
> Extends `flm-config` ([`precedence.rs`](../../crates/flm-config/src/precedence.rs)), `flm-chat`
> ([`store.rs`](../../crates/flm-chat/src/storage/store/mod.rs)), `flm-agent` ([`durable.rs`](../../crates/flm-agent/src/storage/durable/mod.rs))
> and the `flm-ffi` surface ([`api/`](../../crates/flm-ffi/src/api/)). Companion to
> [`prefix_cache.md`](./prefix_cache.md) (KV snapshots) and [`../agent/hooks.md`](../agent/hooks.md) (`SessionStart`).

> [!IMPORTANT]
> Directives this design implements (user, 2026-09-18): **every** user-visible setting is persisted in the
> Rust-owned config; any layer may add custom key/value entries to the TOML but parsing, validation and
> persistence are done by Rust and propagated to the platform storage backend; trajectories get a very fast
> Rust store and the app **continues where it stopped** after reload/quit/crash — continuing the in-flight
> assistant output when the model state allows it, otherwise resuming from the last prompt; autoresume is
> itself configurable; the agent edits config only through a dedicated `llm_tool` that asks the user first
> unless the session is in YOLO mode.

---

## 0. Current State at HEAD (verified 2026-09-21; Tracks L69/L75.J/L80.F closed)

| Capability                                                        | Verified State (`HEAD`)                                                                                                                                                                                                                                                                                     | Reference                                           |
| :---------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------- |
| **Config Parse, `toml_edit` Patch, & Provenance (`§2`)**          | **Live (`L80.F.4`–`F.5`):** `ConfigLoader::apply_patches` preserves comments and env-layer precedence (`test_config_patch_preserves_layers`); `flm config show --effective` prints per-key provenance.                                                                                                      | `crates/flm-config/src/precedence.rs`               |
| **Persist-Before-Generate & Crash Resume (`§3–§4`)**              | **Live (`L80.F.1` / `L80.F.6` / `L80.H.3`):** `persist_before_turn_generation` commits user prompts and `in_flight` state before engine dispatch; `resume_in_flight_turns` streams resumed deltas over CLI and FFI (`test_crash_resume_real_process`, `test_crash_loop`, `test_boot_resume_not_cancelled`). | `crates/flm-chat/src/turn/{resume,crash_resume}.rs` |
| **Versioned `redb` Schema & `#[derive(PersistedSchema)]` (`§4`)** | **Live (`L80.F.2`):** All 16 `redb` `TableDefinition`s enforce `#[serde(default)]` schema migration against `trajectories_v0.redb` (`test_store_schema_migration`).                                                                                                                                         | `crates/flm-chat/src/storage/redb_store/mod.rs`     |
| **Debounced `AppStateSnapshot` & Composer Draft (`§5–§6`)**       | **Live (`L80.F.3` / `L80.H.5`):** `composer_set_draft` debounces via `[session].session_state_debounce_ms` and flushes on `AppLifecycleState.{paused,detached}`.                                                                                                                                            | `crates/flm-chat/src/app/app_snapshot.rs`           |

### 0.1 Track L69 / L75.J closure summary

All L69/L75.J reachability items (`GroupCommitBuffer::new_with_checkpoints`, `SessionState.in_flight`, durable `PendingApprovalRecord`, and `toml_edit` layer preservation) are wired and verified in [`docs/roadmap/TODO_archive_l78_l81.md`](../roadmap/TODO_archive_l78_l81.md) (`L80.F.1`–`L80.F.6`).

### 0.2 Track L80.F verification summary

Verified via `test_crash_resume_real_process`, `test_crash_loop`, `test_store_schema_migration`, and `test_config_patch_preserves_layers`.

## 1. Principles

1. **Rust owns state; every UI is a projection.** No Dart/JS store of record. `SharedPreferencesStore`,
   `PreferenceStorageKey`, `formatCanonicalRustToml` and the Dart provenance simulation are deleted (§6).
2. **One write path per kind of state.** Config: `ConfigService::apply(ConfigPatch)`. Trajectory:
   `TrajectoryRepository::append_events`. Session view: `SessionStateStore::put`. Everything else derives.
3. **Typed at both ends.** Extension keys are declared once in Rust (`ExtKey<T>` consts) and mirrored into
   Dart by `flutter_rust_bridge`; Dart never spells a raw key string.
4. **Fail loud.** Unknown key, wrong type, invalid value or unwritable backend is an error surfaced to the
   caller (UI toast / CLI exit / tool error) — never a silent default.
5. **Crash-consistent by construction.** Every durable write is atomic (temp + rename or transactional KV) and
   the on-disk format is replayable; startup never needs a "repair" step.

---

## 2. Configuration

### 2.1 Schema: the `[ext]` table

```toml
[ext]
"ui.theme_mode" = "lights_out"
"ui.onboarding_completed" = true
"ui.settings.last_category" = "security_and_privacy"
"ui.workbench.left_rail_width" = 280
```

- `FlmConfig.ext: ExtTable` (`BTreeMap<ExtKeyName, toml::Value>`), the **only** table exempt from
  `deny_unknown_fields`. Keys match `^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$` (namespace required); values are
  scalars or arrays of scalars; hard caps `MAX_EXT_KEYS = 256`, `MAX_EXT_VALUE_BYTES = 4 KiB`.
- Rust side declares typed keys once:
  `pub const UI_THEME_MODE: ExtKey<ThemeModeWire> = ExtKey::new("ui.theme_mode");`
  `ExtKey<T: ExtValue>` gives `get(&FlmConfig) -> Result<Option<T>>` / `set(&mut FlmConfig, T)`; the
  declared-key registry (`ext_registry.rs`) is what the FFI mirrors to Dart as an enum, and what `flm config ext list`
  prints. Undeclared keys are still allowed (that is the point of the table) but only through the string API,
  and provenance marks them `ext:undeclared`.
- Reserved namespaces: `ui.*` (frontends), `cli.*`, `agent.*` (agent-authored, see §5). Reserved _forbidden_
  prefixes mirror first-class sections (`execution.*`, `security.*`, …) so nobody shadows a typed setting.

### 2.2 `ConfigStore`: the platform seam

```rust
pub trait ConfigStore: Send + Sync {
    fn read(&self, layer: ConfigLayer) -> Result<Option<String>, ConfigError>;
    fn write_atomic(&self, layer: ConfigLayer, toml_text: &str) -> Result<(), ConfigError>;
    fn describe(&self) -> ConfigStoreDescription; // path/URI + kind, for provenance & Settings › Developer
}
```

| Platform                 | Implementation                 | Location                                                                                            |
| ------------------------ | ------------------------------ | --------------------------------------------------------------------------------------------------- |
| Linux / macOS / Windows  | `FsConfigStore`                | `$XDG_CONFIG_HOME/flm/agent.toml` (existing), temp+rename+fsync, `agent.toml.bak.{1..3}`            |
| Android / iOS            | `FsConfigStore`                | App files dir injected via `init_app(store_dir)` (already passed today)                             |
| Web                      | `OpfsConfigStore` in `flm-web` | OPFS virtual entry `opfs://config/agent.toml`, `localStorage` shim only for the `?theme=` bootstrap |
| Flutter fallback / tests | `MemoryConfigStore`            | In-memory only (explicit, never default in release builds)                                          |

`ConfigLoader` takes `Arc<dyn ConfigStore>` instead of a `PathBuf`; precedence order is unchanged.

**Status (2026-09-18, L69.A.4 landed):** `crates/flm-config/src/store.rs` ships `ConfigStore`, `FsConfigStore`,
`LayerPaths` and `ConfigLoader::{with_store, from_layer_paths, user_config_location}`; the old
`with_{system,user,workspace}_path` builders are gone. `read()` returns a `LayerDocument { text, source }` so
provenance no longer assumes a filesystem path. Legacy-location detection (`/etc/edge0`, `~/.config/edge0`,
`/etc/flm`, `~/.config/flm`) moved into `FsConfigStore::read` and still fails loudly with `LegacyPathFound`.
The primary locations now follow the schema constants (`/etc/ferrislm/agent.toml`,
`$XDG_CONFIG_HOME/ferrislm/agent.toml`, else `~/.config/ferrislm/agent.toml`) — the previous loader mixed
`~/.config/flm` and `~/.config/edge0` paths and its legacy check compared a path against itself. `MemoryConfigStore` is deferred
until the first non-filesystem consumer (L69.C.1) so no unreachable constructor is shipped.

### 2.3 `ConfigService` and the FFI surface

`ChatApp` owns a `ConfigService { loader, hot_reload: HotReloadConfigEngine, watchers }` — today it owns no
config at all. `UiConfigPatch` is generalised into a closed enum so every setting has exactly one variant:

```rust
pub enum ConfigPatch {
    TtsResponseMode(TtsResponseMode), DefaultSessionMode(SessionExecutionMode),
    DefaultBackend(String), RemoteEndpoint(String), AllowedModels(Vec<String>),
    ToolEnabled { tool: String, enabled: bool }, McpServerEnabled { name: String, enabled: bool },
    ImportMcpJson(String), Autoresume(AutoresumePolicy), Ext { key: ExtKeyName, value: toml::Value },
    ExtRemove(ExtKeyName), RawTomlOverride(String),
}
```

FFI (`api/config.rs`): `config_snapshot() -> ConfigOverviewSnapshot`, `config_apply(patch) -> ConfigOverviewSnapshot`,
`config_stream() -> Stream<ConfigChanged>` (fires for UI, CLI, agent and external-file edits alike; the
existing `HotReloadConfigEngine` supplies the validate/rollback semantics). CLI gains `flm config ext get|set|rm|list`.

### 2.4 Flutter as a projection

`SettingsNotifier` becomes `ConfigProjectionNotifier`: state = last `ConfigOverviewSnapshot` (+ its typed DTO);
every setter is `await api.configApply(patch)` and adopts the returned snapshot; `configStream` keeps
multiple frontends (`MultiFrontendSessionHub`, CLI `flm attach`) in sync. `ThemeModeNotifier` and
`AgentConfigNotifier.setDefaultExecutionMode` write `ConfigPatch::Ext(UI_THEME_MODE)` / `DefaultSessionMode`.
Secrets stay in `SecureTokenStorage` (keystore) and are referenced from TOML by name via `secrets.rs`, as today.

---

## 3. Trajectories

### 3.1 Store of record

`TrajectoryRepository` stays the trait. The native implementation moves from JSON-per-conversation files and
the pseudo-SQLite WAL to **`redb`** (pure Rust, single file, ACID, MVCC, crash-safe, no C toolchain — runs on
Linux/macOS/Windows/Android/iOS). Tables: `conversations`, `events(conv_id, seq) → bytes`, `session_state`,
`checkpoints`. Web keeps `HostCallbackConversationStore` over OPFS/IndexedDB. Attachments stay content-addressed
blobs. `SqliteTrajectoryStore` and its hand-rolled WAL are deleted. _Decision to overturn by measurement:_
`fjall` (LSM) replaces `redb` only if the L69.D.6 bench shows `redb` p99 append > 1 ms on a mid-range Android device.

### 3.2 Event-sourced turns, durable while streaming

The turn is a log: `UserPrompt`, `AssistantDelta { turn_id, seq, token_ids, text }`, `ThinkingDelta`,
`ToolCall`, `ToolResult`, `TurnCommitted`. Deltas are appended through a group-commit buffer flushed every
`≤ 50 ms` or 16 tokens (whichever first), so a crash loses at most that window. Readers materialise the
message from the log; `TurnCommitted` collapses the deltas into the final message record (compaction).

### 3.3 Session state

`SessionState { active_conversation_id, scroll_anchor, composer_draft, backlog, model_override,
session_mode_override, workbench_layout, in_flight: Option<InFlightTurnRef> }` is written debounced (`250 ms`)
on every change and read once at `init_app`. This alone delivers "reopen where I left off" on every platform.

### 3.4 Scalable trajectory compression, artifact cleanup & retention pruning (`crates/flm-chat/src/maintenance.rs`)

To scale to 100,000+ conversations and multi-megabyte trajectories without unbounded disk growth or memory spikes:

1. **Transparent `FLMZ` Binary Snapshot Envelope**: `ValueCodec` (`RedbTrajectoryStore`) and `FileConversationStore` support a 4-byte `FLMZ` magic header (`[b"FLMZ", u32_le_uncompressed_len, zlib_stream...]`) applied before optional AES-GCM encryption. Existing uncompressed JSON records (`{...}`) and compressed `FLMZ` records are decoded transparently by `load_conversation`, `load_messages_page`, and `load_message_full_payload`.
2. **Older Conversation Compression (`TrajectoryCompressionMode`)**:
   - `compact_deltas_and_zlib` (default after `compress_after_days = 7`): materializes any unapplied `TABLE_EVENTS` / `events.jsonl` delta records into `ConversationTree`, prunes intermediate `ArtifactVersion` history down to `max_artifact_versions` (keeping `current_version` and latest versions), deletes the redundant delta event rows, and seals the snapshot in an `FLMZ` envelope.
   - `aggressive`: additionally prunes dead-end inactive sibling branches from `ConversationTree.nodes` (preserving the active cursor lineage, named branches, and bookmarked message lineages) and truncates historical `ToolResult` / `Reasoning` payloads exceeding `4 KiB` outside the most recent `6` turns.
3. **Complete Removal of Old Conversations & Artifacts (`retention_days`, `max_retained_conversations`, `ArtifactCleanupPolicy`)**:
   - Conversations older than `retention_days` (`> 0`) or exceeding `max_retained_conversations` (`> 0`, oldest `updated_at` evicted first) are completely removed along with their snapshots, events, checkpoints, and unreferenced attachments, while protecting active/in-flight turns and (when `preserve_bookmarked_conversations = true`) bookmarked conversations.
   - `artifact_cleanup_policy = "remove_old_artifacts"` removes all rich `<flm-artifact>` records from conversations older than `artifact_retention_days` (or `compress_after_days`).
4. **High-Scale Execution Invariants**:
   - **Zero $O(N)$ Tree Loading during Planning**: `build_maintenance_plan` partitions conversations in $O(N \log N)$ over lightweight `ConversationSummary` headers and `TABLE_BOOKMARKS` keys without decoding a single `ConversationTree`.
   - **Idempotent $O(1)$ Fast-Path Skip**: `is_raw_flmz_compressed` inspects the raw snapshot prefix in `TABLE_SNAPSHOTS` / `snapshot.json` so already-compressed conversations with zero pending events are skipped in $O(1)$ without JSON/zlib deserialization.
   - **Upper-Bounded B-Tree Range Deletions**: `remove_events_of` (`(id, 0)..=(id, u64::MAX)`), `remove_bookmarks_of`, and `remove_checkpoints_of` bound both endpoints of the `redb` key range so deleting a conversation's records is $O(M_{\text{conv}} \log N)$ rather than scanning to the end of the table.
   - **Bounded Batch Transactions & Streaming $O(1)$-Memory Attachment GC**: Removals, compactions, and `AttachmentStore` reference counting execute in chunks of `maintenance_batch_size` (default `64`) holding at most one `ConversationTree` in RAM at a time.

---

## 4. Resume

### 4.1 Policy (configurable, `[session]`)

```toml
[session]
autoresume = "continue_output"                 # off | restore_view | resume_prompt | continue_output
resume_max_age_secs = 86400                    # older in-flight turns are marked interrupted, not resumed
compress_after_days = 7                        # 0 = disabled; compress conversations older than N days
compression_mode = "compact_deltas_and_zlib"   # off | compact_deltas_and_zlib | aggressive
retention_days = 0                             # > 0 completely removes conversations older than N days
max_retained_conversations = 0                 # > 0 evicts oldest conversations beyond cap
artifact_cleanup_policy = "prune_old_versions" # keep_all | prune_old_versions | remove_old_artifacts
artifact_retention_days = 0                    # > 0 removes all artifacts older than N days
max_artifact_versions = 3                      # versions retained per artifact after compaction
prune_unreferenced_attachments = true          # streaming GC of orphaned content-addressed blobs
preserve_bookmarked_conversations = true       # exempt bookmarked conversations from deletion
maintenance_batch_size = 64                    # bounded conversations per batch transaction
```

Defaults: `continue_output` on desktop; `resume_prompt` on mobile and web (KV snapshot I/O cost, see
[`prefix_cache.md`](./prefix_cache.md)). Exposed in Settings › Assistant and `flm config`.

### 4.2 Continuing the in-flight output — when it is sound

Decoding is autoregressive over **token ids**, so continuation is exact iff we resume from the committed token
sequence, not from text. `DurableGenerationCheckpoint` therefore gains `partial_token_ids: Vec<u32>` and is
written every `checkpoint_stride` tokens (aligned to the 16-token `RadixKvCache` block) with the
`KvSnapshotStore` id. On startup, for each `in_flight` turn:

| Condition                                                                   | Action                                                                                                                                                                              |
| --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Same `model_id` **and** matching `PrefixCompatibilityKey`, snapshot present | Restore KV from snapshot, continue decoding from `committed_token_count`, append to the _same_ assistant message; UI shows a "Resumed" badge.                                       |
| Same model, snapshot missing                                                | Re-prefill `prompt ++ partial_token_ids` (cost = one prefill), then continue. Greedy is bit-exact; sampled runs restore `rng_seed_state` (`fast_rands`) for bit-exact continuation. |
| Interrupted inside a tool call                                              | Idempotent tool (`ToolSpec.idempotent`) → re-issue; otherwise degrade to `resume_prompt` and say so in the turn.                                                                    |
| Model changed / key mismatch / policy `resume_prompt`                       | Regenerate from the last user prompt (`regenerate`), partial output kept as a collapsed "interrupted draft".                                                                        |
| Policy `restore_view`                                                       | Only §3.3; the turn is marked `Interrupted`.                                                                                                                                        |
| Policy `off`                                                                | Nothing restored; the turn is marked `Interrupted`.                                                                                                                                 |

`SessionStart` hooks receive `resumed: bool` and the chosen action. Continuation never re-runs side effects
that were already committed to the event log.

### 4.3 Durable Decision & Overview State + Copy-Paste Cross-Instance Continuation (`Flutter <-> CLI`, planned Track `L95.F`)

In addition to `DurableGenerationCheckpoint` (`table = "in_flight"`), `RedbTrajectoryStore` (`crates/flm-chat/src/storage/redb_store/mod.rs` and `crates/flm-chat/src/turn/durable_control.rs`) persists:

1. **Pending Decision Records (`TABLE_PENDING_DECISIONS`, planned Track `L95.F.1`)**:
   - `PendingDecisionRecord` (`PendingQuestionRecord`, `PendingApprovalRecord`, `PendingEscalationRecord`, `PendingPlanApprovalRecord`) is flushed with `Durability::Immediate` the instant `AskQuestionTool` or a HITL approval gate parks a turn (`StepControl::Park`).
   - On `ChatApp::init`, any pending decision record re-hydrates `UserQuestionBroker` / `ApprovalBroker`, restores `ConversationSummary { live_state: ConversationLiveState::AwaitingDecision { .. }, unread_badge: UnreadBadgeKind::ActionRequired }`, and emits `ChatEvent::AttentionAlert(AttentionAlert::DecisionRequired { .. })` so the user can immediately answer a question or approve a tool call after an app or CLI restart.
2. **Durable Overview Index (`TABLE_META`, planned Track `L95.F.1`)**:
   - `ConversationSummary` (`is_pinned`, `last_activity_at_ms`, `last_read_at_ms`, `unread_turn_count`, `unread_badge`, `live_state`) is durably indexed so bubble-to-top ordering and unread badges survive restarts without scanning full transcripts.
3. **Copy-Paste `flm-handoff://v1/<base64url>` Capsule & `Flutter <-> CLI` Continuation (`ConversationHandoffCapsule` in `crates/flm-chat/src/storage/state_bundle/mod.rs`, planned Track `L95.F.2`)**:
   - `ChatApp::export_conversation_handoff(conv_id, include_workspace_diff)` serializes a single conversation's `ConversationTree` DAG, `ConversationSummary`, `DurableGenerationCheckpoint` (`partial_token_ids`, `rng_seed_state`), `PendingDecisionRecord`s, `QueuedTurnRecord`s, `ObservationStore` blobs, `ExportedTerminalSession` (`TerminalCommandBlock`s, `cwd`, `BoxEnv`, `MontyRepl` state), and optional `jj`/`BoxVfs` workspace diff into a zstd-compressed, SHA-256 checksummed `flm-handoff://v1/<base64url>` clipboard string.
   - Pasting a `flm-handoff://v1/...` token into **any** `flm` CLI (`flm --continue "flm-handoff://v1/..."` or `/paste`) or **any** Flutter GUI (`Cmd/Ctrl+V` or `Import / Handoff`) invokes `ChatApp::import_conversation_handoff(payload, ImportConflictPolicy::MergeKeepNewer)`, performing a CRDT DAG union of `ConversationTree` nodes (`parent_id` links + `created_at_ms`) and resuming the exact pending question, approval, or token checkpoint. When Flutter and CLI run on the same host sharing `trajectories.redb`, both surfaces observe live updates automatically via `RedbTrajectoryStore` MVCC and `store_generation: u64`. See [`docs/design/conversation_overview_and_notifications.md` §6](conversation_overview_and_notifications.md) for the complete wire specification.

---

## 5. Agent-authored config changes

- New tools (`#[llm_tool]`): `config_get { key }` and `config_set { key, value, reason }` operating on the same
  `ConfigPatch` enum (typed variants for first-class settings, `Ext` for `agent.*`/`ui.*` keys).
- New permission class `Permission::ConfigWrite`. `Policy::decide` → `Decision::AskUser` in Standard and
  Anonymous mode; `Decision::Approve` only when the session is in YOLO mode **and** `[tools].allow_agent_config_edit`
  is true. Both conditions are required; `allow_agent_config_edit = false` is a hard deny in every mode.
- Immutable-by-agent key set (`AGENT_LOCKED_KEYS`), denied even in YOLO: `execution.*`, `tools.allow_agent_config_edit`,
  `filesystem.denylist.*`, `shell.deny_patterns`, `network.blocked_domains`, `security.*`, `session.autoresume`.
- The approval prompt is the existing approval event with a `ConfigChangePreview { key, before, after, reason,
provenance }` payload rendered as a diff card; `respond_to_approval` applies it through
  `HotReloadConfigEngine` (validate → hot-reload → rollback on failure with the diagnostic returned to the agent).
- The virtual `.ferrislm/agent.toml` / `.ferrislm/mcp.json` **write** path in `FsSandbox` is removed (one home);
  reads stay for `file_read` transparency.

---

## 6. Deletions (definition of done includes these)

`app/lib/src/core/services/secure_token_storage.dart` → `SharedPreferencesStore`, `InMemorySharedPreferencesStore`,
`PreferenceStorageKey`, `sharedPreferencesStoreProvider`; `SettingsState.formatCanonicalRustToml` and the Dart
provenance map; the former `trajectory_store.rs` in `crates/flm-chat/src/` (`SqliteTrajectoryStore` — file and type already gone;
`TrajectoryDbState` and `SQLITE_WAL_PRAGMA_HEADER` still live in `crates/flm-chat/src/storage/host_callback_store.rs` and stay on this list); `UiConfigPatch` (replaced by `ConfigPatch`); the `.ferrislm/*` virtual write path.

## 7. Acceptance (per track item, see `TODO.md` L69)

- Kill `-9` during streaming on desktop → relaunch continues the same assistant message; diff of the final text
  against an uninterrupted greedy run is empty (`crates/flm-chat/tests/test_resume_continue_output.rs`).
- Toggle theme in Flutter → `agent.toml` on disk contains `"ui.theme_mode"`; relaunch restores it; `flm config ext get ui.theme_mode` agrees.
- `config_set execution.default_mode` from the agent is denied in YOLO; `config_set agent.notes_style` asks in Standard and is auto-approved in YOLO with `allow_agent_config_edit = true`.
- `scripts/check_entrypoint_wiring.py` shows zero unreferenced public constructors in the touched crates.

---

## 8. Unified Configuration Projection, Reactive Hot-Reload Propagation, & Browser OPFS Worker Bridge (Track `L108`)

### 8.1 Motivation & Audit of Residual Gaps

An end-to-end audit across `flm-config`, `flm-agent`, `flm-chat`, `flm-ffi`, `flm-cli`, `flm-web`, and `app/` identified four structural gaps that prevented the configuration architecture from acting as a true single source of truth across every runtime surface:

1. **Broadcast Bypass on Agent & File Mutations (`HotReloadConfigEngine` vs `ConfigService`)**:
   - `tokio::sync::broadcast::Sender<ConfigOverviewSnapshot>` lived on `flm_chat::ConfigService` (`crates/flm-chat/src/app/config_service.rs`) while `ConfigSetTool` (`config_set`) and `FsSandbox` (`agent.toml` / `mcp.json` hot-reload) held `Arc<HotReloadConfigEngine>` directly (`crates/flm-chat/src/app/chat_app/mod.rs`).
   - Consequently, agent-initiated `config_set` mutations updated `HotReloadConfigEngine.active_snapshot` in memory and on disk, **without emitting on `ConfigService::broadcast_tx`**—leaving Flutter's `config_stream()` stale until a manual reload.
2. **Static Startup Clones in `ToolRegistry` & `ShellTool`**:
   - `ToolRegistry::with_builtins_and_config` cloned `ShellConfig` (`use_internal_shell`, `timeout_secs`, `allowed_commands`, `denied_commands`, `max_output_bytes`) and `ToolsConfig` (`enabled_tools`, `python_enabled_tools`) once at initialization. Runtime mutations to `shell.use_internal_shell` or tool toggles via `ConfigService::apply` did not live-update existing `ShellTool` or `PythonTool` instances in `ChatApp`.
3. **Partial `ConfigOverviewDto` Projection & Client-Side `patchRawToml` Layer Collapse**:
   - `ConfigOverviewDto` (`crates/flm-ffi/src/api/config/mod.rs`) projected only 20 scalar fields out of ~60 settings across `FlmConfig`'s 16 sections (omitting `[shell]`, `[sandbox]`, `[security]`, `[memory]`, `[server]`, `[hub]`, `[notifications]`, and `[session]` maintenance fields).
   - To edit `[session]` trajectory maintenance or `[tools]` Python sandbox settings, `FrbSettingsConfigGateway.apply` (`app/lib/src/features/settings/data/frb_settings_config_gateway.dart`) used regex string splicing (`config.applyToTomlText(current.tomlText)`) and dispatched `patchRawToml(updatedToml)`. Because `current.tomlText` is the _merged effective_ TOML across all precedence layers (`default` + `user` + `workspace` + `env`), writing it back via `patchRawToml` **collapsed all precedence layers into the user's `agent.toml`**.
4. **Web Persistent Storage Split-Brain (`BrowserSettingsConfigGateway` `localStorage` JSON vs `flm-web` `OpfsConfigStore` TOML)**:
   - While `crates/flm-web/src/config_store.rs` implemented a crash-safe, atomic `OpfsConfigStore` (`opfs://config/agent.toml` over `FileSystemSyncAccessHandle`), `WorkerHost` (`crates/flm-web/src/worker/mod.rs`) never mounted it, and Flutter Web's `BrowserSettingsConfigGateway` wrote a separate custom JSON schema (`flm_browser_config_v1`) to `window.localStorage` with a hardcoded 15-tool list (`_defaultBuiltinTools`) and broken `allowed_models` TOML string concatenation.

### 8.2 End-to-End Target Architecture

```mermaid
flowchart LR
  subgraph Stores["1. Platform ConfigStores (flm-config / flm-web)"]
    FS["FsConfigStore (~/.config/ferrislm/agent.toml)"]
    OPFS["OpfsConfigStore (opfs://config/agent.toml)"]
  end

  subgraph Core["2. Canonical Rust Engine (crates/flm-config)"]
    LOADER["ConfigLoader (5-Layer Precedence + Layer-Preserving toml_edit)"]
    ENGINE["HotReloadConfigEngine (active_snapshot + broadcast::Sender<ConfigOverviewSnapshot>)"]
    PATCH["ConfigPatch & ConfigPatch::Batch (from_key_value + get_key_value)"]
    FS --> LOADER
    OPFS --> LOADER
    LOADER --> ENGINE
    PATCH --> ENGINE
  end

  subgraph Consumers["3. Live Runtime & UI Surfaces"]
    TOOLS["ChatApp Live Sync (ShellTool / PythonTool / ToolRegistry)"]
    FFI["flm-ffi (ConfigOverviewDto + config_stream + config_apply)"]
    WEB["flm-web WorkerHost (WorkerRequest::ConfigApply <-> WorkerEvent::ConfigUpdated)"]
    CLI["flm-cli (flm config show|get|set|apply-toml)"]
    AGENT["flm-agent (config_get / config_set #[llm_tool])"]
  end

  ENGINE ==>|"subscribe() broadcast"| TOOLS
  ENGINE ==>|"subscribe() broadcast"| FFI
  ENGINE ==>|"subscribe() broadcast"| WEB
  CLI -->|"ConfigPatch::from_key_value"| ENGINE
  AGENT -->|"ConfigHandle::apply_patch"| ENGINE
  FFI <-->|"Typed Section DTOs + ConfigPatch::Batch"| FLUTTER["Flutter Settings UI (Desktop / Mobile / Web)"]
  WEB <-->|"OPFS Worker Bridge + localStorage Boot Cache"| FLUTTER
```

### 8.3 Architectural Invariants

1. **Broadcast Ownership Inside `HotReloadConfigEngine` (`crates/flm-config/src/hot_reload.rs`)**:
   - `HotReloadConfigEngine` directly owns `broadcast_tx: broadcast::Sender<ConfigOverviewSnapshot>` and exposes `pub fn subscribe(&self) -> broadcast::Receiver<ConfigOverviewSnapshot>`.
   - Every mutation method on `HotReloadConfigEngine` (`apply_patch`, `apply_patches`, `apply_agent_toml_edit`, `apply_agent_mcp_json_edit`, and `reload_from_disk_if_changed`) sends the newly validated `ConfigOverviewSnapshot` onto `broadcast_tx` immediately after updating `active_snapshot`.
   - `ConfigService` (`crates/flm-chat/src/app/config_service.rs`) delegates `subscribe()` and `apply()` directly to `self.hot_reload`, guaranteeing 100% broadcast parity whether a setting is changed by the Flutter UI, `config_set` tool, `FsSandbox` hot-reload, or external file reload.
2. **Live Subsystem Propagation (`ChatApp` $\to$ `ShellTool`, `PythonTool`, `ToolRegistry`)**:
   - `ShellTool` reads its active `ShellConfig` (`use_internal_shell`, `timeout_secs`, `allowed_commands`, `denied_commands`, `max_output_bytes`) from a shared live handle updated whenever `HotReloadConfigEngine` broadcasts a new snapshot (or directly via `ConfigHandle`).
   - `ChatApp` spawns a lightweight listener on `config_service.subscribe()` that calls `tools_reg.apply_live_config(&snapshot.config)` to synchronize `ShellTool`, `ToolsConfig` (`enabled_tools`, `python_enabled_tools`), and `PythonTool` (`sync_python_tool`) without requiring an app restart.
3. **Self-Contained `ConfigPatch::from_key_value` & `ConfigPatch::Batch` in `flm-config`**:
   - `ConfigPatch::from_key_value(key: &str, value: serde_json::Value) -> Result<ConfigPatch, ConfigError>`, `FlmConfig::get_key_value(&self, key: &str) -> Result<Option<serde_json::Value>, ConfigError>`, and `ConfigPatch::Batch(Vec<ConfigPatch>)` live in `crates/flm-config/src/patch/mod.rs`.
   - `flm-cli`, `flm-ffi`, `flm-web`, and `flm-agent` all call `flm_config` directly—zero duplicate key-path match tables.
4. **Full Section-Structured `ConfigOverviewDto` & Zero `patchRawToml` in Flutter Settings**:
   - `ConfigOverviewDto` (`crates/flm-ffi/src/api/config/mod.rs`) exposes typed nested section DTOs for `[shell]` (`use_internal_shell`, `compiled_with_internal_shell`, `timeout_secs`, `max_output_bytes`), `[session]` trajectory maintenance (`ConfigTrajectoryMaintenanceDto`), `[tools]` Python sandbox (`ConfigPythonSandboxDto`), `[sandbox]`, `[security]`, `[memory]`, `[server]`, `[hub]`, and `[notifications]`.
   - `TrajectoryMaintenancePatch` and `PythonToolsSandboxPatch` in `FrbSettingsConfigGateway` use `ConfigPatch::Batch` (`patch_trajectory_maintenance` / `patch_python_tools_sandbox`) rather than `applyToTomlText` + `patchRawToml`, preserving all `default`/`workspace`/`env` precedence layers in `agent.toml`.
5. **Unified Browser OPFS Worker Config Bridge (`OpfsConfigStore` $\leftrightarrow$ `WorkerHost` $\leftrightarrow$ `BrowserSettingsConfigGateway`)**:
   - `WorkerHost` (`crates/flm-web/src/worker/mod.rs`) initializes `OpfsConfigStore::open()` (`opfs://config/agent.toml`) wrapped in `HotReloadConfigEngine` and handles `WorkerRequest::ConfigSnapshot` and `WorkerRequest::ConfigApply { patches }`, emitting `WorkerEvent::ConfigUpdated { dto }`.
   - On Flutter Web, `BrowserSettingsConfigGateway` delegates `snapshot()`, `apply()`, and `updates()` to the `flm-web` Worker `OpfsConfigStore` when the worker is connected (migrating any one-time `flm_browser_config_v1` `localStorage` state into `opfs://config/agent.toml` and retaining `localStorage` only as a read-through boot cache for initial frame theme/layout).

### 8.4 Full `FlmConfig` Hydration, Live `Policy` Hot-Reload, Schema Deduplication, & Zero Split-Brain Dart `AgentConfig` (`Track L147.A`)

To eliminate residual configuration drift across `flm-config`, `flm-agent`, `flm-chat`, `flm-ffi`, and Flutter (`app/`):

1. **Full `FlmConfig` Startup Hydration & Live `Policy` Hot-Reload in `ChatApp` (`crates/flm-chat/src/app/mod.rs`)**:
   - In `ChatApp::open`, `cfg.agent_config` is hydrated from the full `ConfigOverviewSnapshot` via `AgentConfig::from_flm_config(&snap.config)` (preserving explicit caller `workdir`, `store_dir`, and `sandbox_policy` overrides) rather than copying only `mcp` and `shell`.
   - In the `config_service.subscribe()` background listener, every config update refreshes both `tools_bg.apply_live_config(&snap.config)` (including `WebViewInspectTool`'s `WebSandboxConfig`) and `self.inner.policy` (`Policy::from_flm_config(&snap.config)` while preserving runtime session grants and mounted workspace roots).
2. **Schema Deduplication Across `flm-config`, `flm-agent`, and `flm-chat`**:
   - **Single `WebSandboxConfig` (`[web_sandbox]`)**: `crates/flm-config/src/schema/web_sandbox.rs` owns the single canonical `WebSandboxConfig` and `WebSandboxBackendPreference` (`Auto`, `PlaywrightHeadless`, `NativePlatformWebView`, `WebIframeSrcDoc`, `EmbeddedDomEngine`, with serde aliases for `cdp_chrome`, `native_webview`, and `pure_rust_html_dom`), re-exported by `crates/flm-agent/src/tools/webview_runtime.rs` and wired into `ToolRegistry` (`WebViewInspectTool`).
   - **Single Conversation Retention Setting (`[session].retention_days`)**: `[session].retention_days` (`crates/flm-config/src/session.rs`) is the sole canonical conversation retention setting; the duplicate `StorageConfig::retention_days` (`[storage].retention_days`) is removed (with a one-way serde fallback alias into `[session].retention_days` when `[session].retention_days == 0`).
   - **Deterministic `[policy]` + `[permissions]` Precedence**: `Policy::from_flm_config(&FlmConfig)` merges `[policy]` (`class_decisions`, `tool_overrides`, `allowlist_files`, `allowlist_directories`) and `[permissions.<tool>]` (`allow`/`ask`/`deny` rule globs) under strict `Deny > AskUser > Approve` precedence.
3. **Elimination of Split-Brain Dart `AgentConfig` (`app/lib/src/features/settings/models/agent_config.dart` & `agent_config_provider.dart`)**:
   - `ConfigOverviewDto` (`crates/flm-ffi/src/api/config/mod.rs`) and `ConfigPatch` (`crates/flm-config/src/patch/mod.rs`) expose typed `[policy]` (`class_decisions`, `tool_overrides`, `allowlist_files`, `allowlist_directories`) and `[sandbox]` (`allow_lan`, `max_tool_memory_mb`, `max_python_suspensions`, `max_traversal_entries`) fields.
   - `AgentConfigNotifier` hydrates all fields from `ConfigOverviewDto` and persists every mutation via typed `ConfigPatch` variants (`PolicyClassDecision`, `PolicyToolOverride`, `PolicyAllowlistFiles`, `PolicyAllowlistDirectories`, `SandboxAllowLan`, `SandboxLimits`), deleting `AgentConfig.toToml()`, regex `[policy]` splicing in `saveConfig()`, and legacy tool names (`file_read`/`file_write`/`http_fetch` $\rightarrow$ canonical `read_file`/`write_file`/`web_fetch`).
