# Agent Handoff: Strongly-Typed Introspection, Tool Security & Mobile/OS Asynchronous Intent Runtime

This document provides a complete technical handoff from the current session (`f32a1d44-725c-463a-8e65-6a1954253b5e`) to the next engineering agent working on `FerrisLM`.

---

## 1. Completed & Verified in This Session (Baseline State)

All of the following subsystems are **implemented, strongly typed, and 100% passing** across unit and integration tests:

### 1.1 Per-Scope Tool Governance (`[tools]`), Monty Python Stdlib (`fs`, `requests`, `mcp`, `tools`), & Anti-Self-Escalation

- **Scoped Tool Visibility (`crates/flm-config/src/mcp/mod.rs` & `crates/flm-agent/src/registry.rs`)**:
  - `ToolExecutionScope` (`MainAgent`, `Subagent`, `Python`) and `ToolsConfig` (`enabled_tools`, `allowed_tools`, `denied_tools`, `subagent_allowed_tools`, `subagent_denied_tools`, `python_enabled_tools`, `python_allowed_tools`, `python_denied_tools`) allow configuring independent sets of tools for the LLM agent vs. the embedded Monty Python VM.
  - Flutter Settings UI (`app/lib/src/features/settings/presentation/settings_screen.dart`) exposes per-scope FilterChips (`Agent` vs. `Python` + MCP server/tool toggles).
- **Monty Python First-Class Helpers (`crates/flm-agent/src/tools/python/mod.rs`)**:
  - Embedded Python scripts have built-in `fs.*` (`read_text`, `write_text`, `exists`, `listdir`), `requests.*` (`get`, `post`, `put`, `delete`, `request` backed by SSRF-guarded `HttpRequestTool`), `mcp.*` (`servers()`, `tools(server=...)`, `call(server, tool, **kwargs)`), and `tools.*` (`list()`, `help(name)`, plus direct `tools.<tool_name>(**kwargs)` dispatch).
- **Four-Layer Anti-Self-Escalation (`crates/flm-config/src/mcp/mod.rs`, `crates/flm-agent/src/tools/fs/mod.rs`, `crates/flm-agent/src/tools/shell_sandbox/mod.rs`)**:
  - Agents can add new MCP servers in `.ferrislm/mcp.json` or `agent.toml` **only with `enabled = false`** (`verify_agent_edit_allowed`).
  - Agents are strictly blocked from editing `[tools]`, `[sandbox]`, `[policy]`, `[security]`, or flipping `enabled: false -> true` on any MCP server via `config_set`, `write_file`, `edit_file`, `apply_patch`, Python `fs.*`, or `shell` (`ProtectedConfigSnapshot` SHA-256 verification and automatic rollback after every `shell` execution + Linux Landlock / macOS Seatbelt read-only bind mounts + mobile compile-time omission of `ShellTool`).
- **Linux Landlock `/dev/null` Fix (`crates/flm-agent/src/tools/shell_sandbox/mod.rs:238-246`)**:
  - Fixed `DEV_NULL_FILE_ACCESS` (`READ_FILE | WRITE_FILE | TRUNCATE` without directory-only `READ_DIR`) so `landlock_add_rule` on `/dev/null` never returns `EINVAL` on Linux 5.13+.

### 1.2 Strongly-Typed Runtime & Trajectory Introspection (`runtime_status` & `trajectory_search`)

- **Files**:
  - [`crates/flm-agent/src/tools/conversation.rs`](../../crates/flm-agent/src/tools/conversation.rs) (609 lines)
  - [`crates/flm-agent/src/tools/introspection.rs`](../../crates/flm-agent/src/tools/introspection.rs) (758 lines)
  - [`crates/flm-agent/src/registry_builtins/mod.rs`](../../crates/flm-agent/src/registry_builtins/mod.rs#L81-L95) (535 lines)
  - [`crates/flm-agent/tests/test_introspection_tools.rs`](../../crates/flm-agent/tests/test_introspection_tools.rs) (689 lines)
- **Strong Types Implemented**:
  - `TrajectoryId` (`#[serde(transparent)]` newtype with `TrajectoryId::self_trajectory()`, `is_self()`, `as_str()`)
  - `TurnSpeakerRole` (`System`, `User`, `Assistant`, `Tool`, `SubagentReport`)
  - `SearchResultLimit` (`1..=100`, default `10`)
  - `InferenceBackendKind` (`VkCompute` (`"vk-compute"`), `RemoteApi`, `Cpu`, `Mock`)
  - `SubagentLifecycleStatus` (`Running`, `Completed`, `Failed`, `CancelledByUser`)
  - `TrajectorySearchScope` (`SelfTrajectory` (`"self"`), `CompactedOnly` (`"compacted"`), `Subagents` (`"subagents"`), `All` (`"all"`))
  - `RuntimeStatusTool` (`runtime_status`) & `TrajectorySearchTool` (`trajectory_search`), wired to `SubagentSupervisor`, `AsyncToolRuntime`, and `AgentMailboxHub`, with automatic `FLM_MASTER_KEY` secret redaction (`redact_master_key_in_turn_content`) and lossless pre-compaction turn recovery (`mark_turns_compacted_up_to`).

### 1.3 Verified Test Suites

Run with `flock /tmp/flm-build.lock cargo test -j 4 -p flm-agent ... -- --test-threads 2`:

- `test_introspection_tools`: **7/7 passed**
- `test_builtin_tools`: **11/11 passed**
- `test_shell`, `test_shell_env`, `test_shell_kernel_landlock`, `test_sandbox_security`: **49/49 passed**
- `test_agent_config_tools`, `test_python_mcp_catalog_requests`: **12/12 passed**
- `flm-agent --lib`: **48/48 passed**

---

## 2. Next Track Blueprint: Target-Specific Mobile/OS Tools, Async Intent Capture (`int_*` / `evt_*`), Bidirectional AI Intents & Python `mobile.*`

The architectural design is documented in [`docs/agent/mobile_and_system_tools.md`](mobile_and_system_tools.md#L112-L272). Below is the step-by-step implementation guide for the next agent.

### Step 1: Add `TargetPlatformMask` to `CapabilitySet` (`crates/flm-agent/src/security/host_capabilities.rs`)

Currently, `CapabilitySet` has boolean capability flags (`needs_native_subprocess`, `needs_host_device_bridge`, etc.), and `HostCapabilities` has `target_family: TargetFamily` (`NativeDesktop`, `Android`, `Ios`, `WebWasm`).

1. Define a strongly-typed bitmask newtype `TargetPlatformMask(u8)` in `crates/flm-agent/src/security/host_capabilities.rs`:
   - `pub const ANDROID: Self = Self(1 << 0);`
   - `pub const IOS: Self = Self(1 << 1);`
   - `pub const MACOS: Self = Self(1 << 2);`
   - `pub const LINUX: Self = Self(1 << 3);`
   - `pub const WINDOWS: Self = Self(1 << 4);`
   - `pub const WASM: Self = Self(1 << 5);`
   - `pub const ALL_NATIVE: Self = Self(Self::ANDROID.0 | Self::IOS.0 | Self::MACOS.0 | Self::LINUX.0 | Self::WINDOWS.0);`
   - `pub const ANY: Self = Self(0x3F);`
2. Add `pub allowed_platforms: TargetPlatformMask` (defaulting to `TargetPlatformMask::ANY`) to `CapabilitySet` and check `self.allowed_platforms.contains(host.platform_mask())` inside `CapabilitySet::is_supported_by(&self, host: &HostCapabilities) -> bool`.
3. **Why this matters**: `ToolRegistry::build_sorted_specs` (`crates/flm-agent/src/registry/registry_tail/policy_ops.rs:172`) already filters tools via `t.required_capabilities().is_supported_by(&self.host_capabilities)`. Adding `allowed_platforms` automatically hides `android_*` tools on iOS/Desktop and `ios_*` tools on Android/Linux/Windows with zero extra registry branching!

### Step 2: Implement Strongly-Typed OS & Mobile Intent Tools (`crates/flm-agent/src/tools/device_intents/mod.rs`)

Keep `crates/flm-agent/src/tools/device/mod.rs` (currently 845 lines) well below the 1,200-line ceiling by creating a sibling module `crates/flm-agent/src/tools/device_intents/mod.rs`:

1. **Strongly-Typed Extra & Outcome Models**:
   - `IntentExtraValue` enum (`#[serde(untagged)]` or `#[serde(tag = "type", content = "value")]`): `String(String)`, `Int64(i64)`, `Float64(f64)`, `Bool(bool)`, `StringList(Vec<String>)`.
   - `AndroidDeliveryMode` enum (`#[serde(rename_all = "snake_case")]`):
     - `StartActivity`
     - `StartActivityForResult` (allocates an `IntentId` (`int_0001`) in `AgentInbox`)
     - `SendBroadcast`
     - `QueryHandlers` (`PackageManager.queryIntentActivities` / `queryBroadcastReceivers`)
   - `IntentDispatchOutcome` enum (`#[serde(tag = "status", rename_all = "snake_case")]`):
     - `Completed { intent_id: IntentId, result_code: i32, data_uri: Option<String>, extras: BTreeMap<String, IntentExtraValue>, tainted: bool }`
     - `PendingAsync { intent_id: IntentId, resolved_handler: String }`
     - `Dispatched { resolved_handler: String }`
     - `HandlersDiscovered { handlers: Vec<ResolvedIntentHandlerDto> }`

2. **Dual-Phase Short-Wait + Reactive `AgentInbox` Promotion (`int_0001` & `evt_0001`)**:
   - Leverage `AgentInbox::deliver_intent_result` (`crates/flm-agent/src/inbox/inbox_sources.rs:60-80`) and `AgentInbox::deliver_event_subscription_trigger` (`crates/flm-agent/src/inbox/inbox_sources.rs:84-103`).
   - When `AndroidDeliveryMode::StartActivityForResult` or `IosShortcutArgs { wait_for_output: true, .. }` runs:
     - Register `AsyncHandle::Intent(intent_id)` in `AgentInbox` and subscribe a `tokio::sync::oneshot::Receiver<IntentResultPayload>` on `HostDeviceBridge`.
     - `tokio::time::timeout(Duration::from_millis(await_timeout_ms), rx).await`:
       - If `Ok(payload)` within `await_timeout_ms` (default `2_500 ms`), remove the pending handle and return `IntentDispatchOutcome::Completed { ... }` inline!
       - If `Err(_elapsed)`, leave `AsyncHandle::Intent(intent_id)` active in `AgentInbox` and return `IntentDispatchOutcome::PendingAsync { intent_id, resolved_handler }`. When the native bridge finishes later, calling `inbox.deliver_intent_result(...)` wakes the parked agent turn automatically!

3. **Tools to Register in `ToolRegistry::with_builtins` & `ALL_BUILTIN_TOOL_NAMES`**:
   - `android_intent` (`AndroidIntentTool` — `CapabilitySet::android_only()`)
   - `android_broadcast_subscribe` (`AndroidBroadcastSubscribeTool` — `CapabilitySet::android_only()`, returns `SubscriptionId` `evt_0001`)
   - `ios_shortcut` (`IosShortcutTool` — `CapabilitySet::ios_or_macos()`, supports `x-callback-url` async output capture via `int_0001`)
   - `ios_live_activity` (`IosLiveActivityTool` — `CapabilitySet::ios_only()`, updates Dynamic Island / Lock Screen `ActivityKit` progress)
   - `ai_intent_reply` (`AiIntentReplyTool` — `CapabilitySet::host_device_bridge()`, completes inbound `AiIntentEnvelope` requests such as Android `ACTION_PROCESS_TEXT` or iOS `AppIntents`)

### Step 3: Bidirectional AI Intents (`AiIntentEnvelope` & `AiIntentReplyTool`)

1. Define `AiIntentKind` (`ProcessSelectedText`, `ShareSheetPayload`, `AssistInvocation`, `AutomationTrigger`, `NotificationAction`) and `AiIntentEnvelope` in `crates/flm-agent/src/tools/device_intents/mod.rs`.
2. Add `submit_ai_intent(&self, envelope: AiIntentEnvelope)` and `reply_ai_intent(&self, intent_id: IntentId, reply: AiIntentReplyPayload)` to `HostDeviceBridge`.
3. Every `AiIntentEnvelope` originating from an external package/bundle **must set `tainted: true`** so dynamic taint tracking (`crates/flm-agent/src/storage/provenance.rs`) prevents untrusted selected text or shared content from invoking privileged tools without `PermissionBroker` user approval.

### Step 4: Expose `mobile.*` in the Monty Python VM (`crates/flm-agent/src/tools/python/mod.rs`)

Extend the Monty Python preamble and host-call dispatcher in `crates/flm-agent/src/tools/python/mod.rs` (backed by `crates/flm-agent/src/tools/device_intents/mod.rs` to keep `python.rs` `< 1,200` lines!) with a `mobile` namespace object:

- `mobile.device_status()` $\rightarrow$ dispatches `device_status`
- `mobile.android_intent(mode=..., action=..., package=..., data_uri=..., extras=..., await_timeout_ms=2500)` $\rightarrow$ dispatches `android_intent`
- `mobile.subscribe_broadcast(actions=[...], min_interval_ms=1000)` $\rightarrow$ dispatches `android_broadcast_subscribe`
- `mobile.ios_shortcut(name=..., input=..., wait_for_output=True)` $\rightarrow$ dispatches `ios_shortcut`
- `mobile.ios_live_activity(activity_id=..., title=..., progress=...)` $\rightarrow$ dispatches `ios_live_activity`
- `mobile.active_ai_intent()` / `mobile.reply_ai_intent(intent_id=..., replacement_text=..., result_extras=...)` $\rightarrow$ reads and replies to inbound `AiIntentEnvelope`s.
- Ensure every `mobile.*` function checks `registry.is_tool_enabled_for_scope(tool_name, ToolExecutionScope::Python)` so `[tools.python_enabled_tools]` and `python_denied_tools` govern `mobile.*` identically to `tools.*`!

---

## 3. Critical Invariants & Guardrails for the Next Agent

1. **1,200-Line Hard Ceiling**:
   - Every file in the repository must remain strictly `< 1,200` lines (`crates/flm-agent/src/tools/device/mod.rs` is 845 lines; put new intent/broadcast/AI-intent tools in `crates/flm-agent/src/tools/device_intents/mod.rs`).
2. **100% Strong Typing**:
   - Never use `serde_json::Value` bags or stringly-typed status/mode fields in tool structs. Use enums with `#[derive(Serialize, Deserialize, schemars::JsonSchema)]` and `#[serde(rename_all = "snake_case")]`.
   - **Gotcha**: When `ToolSpec::validate_args` validates an enum against `schemars::JsonSchema`, `schemars` emits the primary `#[serde(rename = "...")]` variant name (not `#[serde(alias = "...")]`). Always set `#[serde(rename = "...")]` to the canonical wire string.
3. **Build & Test Serialization on `dev-vm`**:
   - Always serialize `cargo test` invocations behind `flock /tmp/flm-build.lock cargo test -j 4 ... -- --test-threads 2` (do not wrap in `systemd-run` because `cgroup_run` already places commands in `heavy.slice`).
4. **Never Commit or Push Unprompted**:
   - Do not run `git commit` or `git push` unless explicitly instructed by the user.
