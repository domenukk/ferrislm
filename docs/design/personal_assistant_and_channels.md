# Personal Assistant Capabilities: Markdown Memory Vault, Two-Stage Heartbeats, Mesh Peripheral Nodes, Persistent CDP Browser, & Messaging Channels (`Track L138`)

> **Status:** `[Specified]` — Normative architecture for `Track L138` (`L138.A`–`L138.F`) in [`TODO.md`](../../TODO.md).
> Companions: [`docs/agent_core.md`](../agent_core.md), [`docs/agent/skills_and_commands.md`](../agent/skills_and_commands.md), [`docs/agent/mcp.md`](../agent/mcp.md), [`docs/agent/mobile_and_system_tools.md`](../agent/mobile_and_system_tools.md), [`docs/design/web_sandbox_and_browser.md`](web_sandbox_and_browser.md), [`docs/design/serve.md`](serve.md).

---

## 1. Architectural Goals & Security Invariants

OpenClaw popularized running a self-hosted personal AI assistant reachable from messaging apps with file-backed Markdown memory (`SOUL.md`, `USER.md`, `MEMORY.md`), periodic `HEARTBEAT.md` check-ins, stateful browser automation, and paired mobile/desktop peripheral nodes. However, OpenClaw's architecture suffers from four structural drawbacks:

1. **Token-burning idle heartbeats** that wake a full frontier LLM every 30 minutes just to reply `HEARTBEAT_OK`.
2. **Prompt-injection exposure** when untrusted webhooks, emails, or group-chat messages share the same execution authority as the local owner.
3. **Bespoke duplicate protocols** (`node.invoke` WebSockets alongside MCP) and brittle Node.js consumer-chat scraping (`Baileys` WhatsApp Web).
4. **UnboundedZone-0 context growth** as `MEMORY.md` and installed skills accumulate.

`ferrisLM` solves all four by mapping personal-assistant workflows directly onto its existing Rust Single Source of Truth (`flm-agent`, `flm-config`, `flm-chat`, `flm-runtime`, `flm-serve`, `flm-vcs`):

### 1.1 Core Design Invariants

1. **Zero-Token Idle Guarantee & 16-Token `RadixKvCache` Alignment**:
   - When `SOUL.md`, `USER.md`, or `MEMORY.md` are absent, or when a discovered skill's environment requirements are unmet, they contribute **0 tokens** to `Zone0StaticPrefix` (`crates/flm-agent/src/prompts/prompt_zones.rs`).
   - When present, static persona and pinned memory blocks are canonically ordered in `Zone0StaticPrefix` and padded to 16-token block boundaries so `RadixKvCache` (`crates/flm-runtime/src/prefix_cache/radix/mod.rs`) and `PrefixCompatibilityKey` (`crates/flm-common/src/cache.rs`) retain 100% prefix reuse across turns and subagents.
2. **Two-Stage Zero-LLM-Burn Heartbeat Triage**:
   - Periodic check-ins never wake the primary `Standard`/`Thinking` model unconditionally.
   - Stage 0 executes either a deterministic `Monty` Python gatekeeper (`.flm/heartbeat.py`, `< 2 MiB` RAM, `0` model tokens) via `ScriptScheduler` (`crates/flm-chat/src/scripts/scheduler/mod.rs`) or a `ModelTierSlot::Tiny` (`OsSystemInferenceBackend` / `0 B` extra GPU VRAM) checklist pass via `SmartTierScheduler` (`crates/flm-runtime/src/tier_scheduler/mod.rs`).
   - Stage 1 wakes `AgentInbox` (`crates/flm-agent/src/inbox/mod.rs`) **only** when Stage 0 emits an explicit escalation reason.
3. **Mandatory `TurnTaint` Quarantine & `ProtectedConfigSnapshot` Immutability**:
   - Every inbound HTTP webhook (`POST /v1/flm/webhooks/{hook_id}`) and external messaging channel payload carries `Provenance::Network` and is wrapped via `llm_tool::quarantine_tool_output` (`crates/flm-agent/src/security/quarantine.rs`), activating `TurnTaint` (`crates/flm-agent/src/security/taint.rs`) so `Permission::Dangerous` (`shell`), `ConfigWrite`, and unapproved network exfiltration are blocked unless approved out-of-band by the owner.
   - Channel sender allowlists (`allowed_sender_ids`), webhook HMAC secrets, and mesh node credentials are protected by `ProtectedConfigSnapshot` (`crates/flm-agent/src/security/hardening/mod.rs`) and cannot be modified by agent file/config tools.
4. **iOS App Store Review Guideline 2.5.2 Compliance**:
   - On iOS builds without `feature = "ios-restricted-features"` (`crates/flm-agent/src/ios_appstore_policy.rs`), remote Git skill installation (`flm skills install`) and persistent background daemon heartbeats respect `HostCapabilities` (`crates/flm-agent/src/security/sandbox.rs`) and degrade silently with `flm_ios_syslog`.

---

## 2. File-Backed Markdown Memory Hierarchy & Hybrid BM25 + Vector Recall (`Track L138.A`)

### 2.1 Persona & Core Memory Discovery (`SOUL.md`, `USER.md`, `MEMORY.md`)

`ferrisLM` extends `DiscoveredEcosystemAssets` in `crates/flm-config/src/loader/mod.rs` to discover a two-level human-editable Markdown hierarchy:

| Scope                                   | Persona & Tone | User Profile | Pinned Core Memory | Topic Memory Vault |
| :-------------------------------------- | :------------- | :----------- | :----------------- | :----------------- |
| **Global User (`~/.config/flm/`)**      | `SOUL.md`      | `USER.md`    | `MEMORY.md`        | `memory/<slug>.md` |
| **Workspace (`.flm/` or `.ferrislm/`)** | `SOUL.md`      | `USER.md`    | `MEMORY.md`        | `memory/<slug>.md` |

1. **Sanitization & Quarantine**:
   - Every discovered Markdown file is passed through `sanitize_project_instructions` (`crates/flm-agent/src/security/hardening/mod.rs`) to strip NUL bytes, escape closing prompt tags (`</soul_context>`, `</user_context>`, `</memory_context>`), and defang `<tool_call>`, `<tool_response>`, `<|im_start|>`, and `<|im_end|>`.
2. **Zone 0 Placement & Progressive Disclosure**:
   - `SOUL.md` and `USER.md` are rendered into `Zone0StaticPrefix` (`crates/flm-agent/src/prompts/prompt_zones.rs`) ahead of `ProjectContext`.
   - `MEMORY.md` is capped at `MAX_PINNED_MEMORY_TOKENS = 1024`; topic files in `.flm/memory/<slug>.md` are **never** injected in full into Zone 0. Instead, only their YAML frontmatter `{ slug, relative_path, description, updated_at }` is listed in a compact `<memory_catalog>` block ($\le 1\%$ context budget), and full contents are retrieved on demand via `memory_get` or `memory_search`.

### 2.2 Bidirectional Markdown Vault & Hybrid RRF Search (`MemoryStore`)

`MemoryStore` (`crates/flm-agent/src/tools/memory.rs`) is upgraded from a flat key-value map to a file-backed Markdown vault with hybrid lexical + semantic search:

```rust
// [Specified] Target schema in crates/flm-agent/src/tools/memory.rs
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryTopicFrontmatter {
    pub description: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemorySearchHit {
    pub key: String,
    pub relative_path: Option<String>,
    pub description: String,
    pub snippet: String,
    pub bm25_score: f32,
    pub cosine_score: Option<f32>,
    pub rrf_score: f32,
}
```

1. **File-Backed Persistence**:
   - Calling `memory_put` with `key = "topics/rust-style"` and `description = "..."` writes `.flm/memory/topics/rust-style.md` with YAML frontmatter and updates the in-RAM cache plus the `redb` index in `trajectories.redb` (`crates/flm-chat/src/storage/`).
   - Direct user edits to `.flm/memory/*.md` are detected via SHA-256 content digest comparison and re-indexed lazily before search.
2. **Hybrid Reciprocal Rank Fusion (`RRF`, $k = 60$)**:
   - `MemorySearchTool` (`memory_search` in `crates/flm-agent/src/tools/memory.rs`, registered in `crates/flm-agent/src/registry_builtins/mod.rs`) ranks both `.flm/memory/*.md` topic files and archived conversation summaries using:
     $$\text{Score}_{\text{RRF}}(d) = \frac{1}{60 + \text{rank}_{\text{BM25}}(d)} + \frac{1}{60 + \text{rank}_{\text{cosine}}(d)}$$
   - **BM25 Lexical Ranker**: Exact Okapi BM25 ($k_1 = 1.2, b = 0.75$) over tokenized slugs, tags, frontmatter descriptions, and paragraph chunks.
   - **Optional Dense Embedding Ranker**: When an embedding-capable model is active on `InferenceBackend::embed` (`crates/flm-serve/src/api/embeddings.rs`), paragraph chunks are embedded into L2-normalized `f16` vectors stored in `trajectories.redb`; when no embedding model is resident, `memory_search` executes pure BM25 with zero model-load latency.

---

## 3. Two-Stage `HEARTBEAT.md` Proactive Loop & Taint-Quarantined Webhooks (`Track L138.B`)

### 3.1 Two-Stage Heartbeat Architecture (`Monty` / `Tiny` Gatekeeper $\to$ `AgentInbox`)

To enable proactive periodic check-ins without burning GPU/cloud tokens on idle ticks, `ferrisLM` introduces a two-stage heartbeat pipeline in `crates/flm-chat/src/scripts/scheduler/mod.rs` and `crates/flm-config/src/schema/mod.rs`:

```toml
[heartbeat]
enabled = false
interval_secs = 1800
checklist_path = ".flm/HEARTBEAT.md"
gatekeeper_script = ".flm/heartbeat.py"
quiet_hours_utc = "22:00-07:00"
target_conversation_id = "default"
```

1. **Stage 0A — `Monty` Python Gatekeeper (`< 2 MiB` RAM, `0` LLM Tokens)**:
   - When `gatekeeper_script` (`.flm/heartbeat.py`) exists, `ScriptScheduler` executes it inside the embedded `Monty` sandbox (`crates/flm-agent/src/tools/python/mod.rs`) on each interval tick outside `quiet_hours_utc`.
   - If the script returns `{"status": "ok"}` (or exits cleanly with empty stdout), the tick completes in $< 5\text{ ms}$ with **zero** LLM prefill or decode.
2. **Stage 0B — `ModelTierSlot::Tiny` Checklist Triage (`0 B` GPU VRAM on OS NPU)**:
   - When `.flm/HEARTBEAT.md` is configured without a Python gatekeeper (or when Stage 0A requests semantic triage), `SmartTierScheduler` (`crates/flm-runtime/src/tier_scheduler/mod.rs`) routes the checklist + lightweight status snapshot to `ModelTierSlot::Tiny` (`os/apple-foundation-models`, `os/android-gemini-nano`, or the smallest resident local model) constrained to `{"action": "ok" | "wake", "reason": "..."}`.
3. **Stage 1 — Main Agent Escalation via `AgentInbox`**:
   - Only when Stage 0 returns `action == "wake"` does `ScriptScheduler` push a high-priority `InboxItem` into `AgentInbox` (`crates/flm-agent/src/inbox/mod.rs`), waking the target conversation via `Zone2WakeupTail` and emitting an OS/UI notification via `HostDeviceBridge`.

### 3.2 Inbound HTTP Webhooks (`POST /v1/flm/webhooks/{hook_id}`)

`crates/flm-serve/src/router.rs` mounts `POST /v1/flm/webhooks/{hook_id}` (`crates/flm-serve/src/names/routes.rs`) so external systems (GitHub, CI alerts, Home Assistant, IFTTT, Shortcut automations, email forwarders) can trigger `ferrisLM` safely:

1. **Per-Hook Cryptographic Authentication**:
   - Configured under `[webhooks.<hook_id>]` in `agent.toml` (`secret_key_name`, `signature_header = "x-hub-signature-256" | "x-flm-signature-256" | "authorization"`, `target_conversation_id`, `allowed_tools_override`).
   - Requests are verified in constant time using HMAC-SHA256 over the raw body bytes (or Bearer token comparison against `SecretStore`, `crates/flm-config/src/secrets.rs`). Unauthenticated requests fail immediately with `401 Unauthorized`.
2. **Automatic `Provenance::Network` Taint & Tool Narrowing**:
   - The webhook body is wrapped in `<untrusted_tool_output source="webhook:{hook_id}">...</untrusted_tool_output>` via `quarantine_tool_output` (`crates/flm-agent/src/security/quarantine.rs`).
   - Before the triggered turn starts, `TurnTaint` (`crates/flm-agent/src/security/taint.rs`) is pre-tainted with `Provenance::Network`, and the turn's effective tool policy is intersected with `allowed_tools_override` (defaulting to read-only + notification tools when omitted).

---

## 4. Peripheral Mesh Nodes via `UniversalPeerNode` (`/mcp` Pairing & Reverse Tunnel) (`Track L138.C`)

OpenClaw defines a custom `node.invoke` protocol so a server brain can invoke a paired phone's camera, location, or notifications. In `ferrisLM`, **every mobile and desktop instance already runs an MCP server** (`UniversalPeerNode` in `crates/flm-chat/src/universal_mesh/mod.rs` and `EmbeddedServer` in `crates/flm-ffi/src/api/embedded_server/routes.rs`) that exposes local `HostDeviceBridge` tools (`device_location`, `calendar_query`, `media_ocr`, `device_status`, `notification_schedule`, `android_intent`, `ios_shortcut`) over `POST /mcp` (`Track L129.A.1`).

### 4.1 mDNS `_flm._tcp.` Discovery & 1-Click Node Pairing (`flm node`)

1. **Pairing Payload (`flm-node://pair`)**:
   - `EmbeddedServer` (`crates/flm-ffi/src/api/embedded_server/mod.rs`) and `flm serve` generate a compact pairing URI:
     `flm-node://pair?name=<node_slug>&url=<http_or_tailscale_url>&token=<mcp_bearer_token>&caps=<comma_separated_tools>`
   - Rendered as a copyable pairing link and QR matrix in `EmbeddedServerCard` (`app/lib/src/features/settings/presentation/widgets/embedded_server_card.dart`).
2. **CLI & UI Registration (`flm node pair` / `flm node list` / `flm node remove` & `flm pair`)**:
   - `flm node pair <uri>` (in `crates/flm-cli/src/cmd/mcp/client/mod.rs`) and top-level `flm pair <uri>` probe `POST /mcp` (`initialize` + `"tools/list"`) and `/v1/flm/capabilities`, verify the bearer token, and register the peer in both `McpConfig` (`crates/flm-config/src/mcp/mod.rs`) under `mcp__<node_slug>__<tool_name>` and `PlacementConfig::peers` (`ClusterPeerConfig` in `crates/flm-config/src/placement.rs`, see [`serve.md`](serve.md) §16.17).
   - `McpServerAdapter` (`crates/flm-agent/src/mcp/server.rs`) continues to enforce its hard invariant: `Permission::Dangerous` (`shell`) is never exposed over remote `/mcp` unless explicitly scoped and approved on the host device.

### 4.2 Outbound NAT-Traversing Reverse MCP Tunnel (`POST /v1/flm/mesh/tunnel`)

When a phone is on cellular data or roaming behind NAT, the home server cannot open an inbound TCP connection to the phone's `POST /mcp` port. `ferrisLM` solves this with an outbound **Reverse MCP Tunnel**:

1. **Outbound Registration (`POST /v1/flm/mesh/register` + `GET /v1/flm/mesh/tunnel`)**:
   - The mobile/laptop node dials out over HTTPS/SSE (or WebSocket) to the home `flm-serve` instance (`crates/flm-serve/src/router.rs`), authenticating with a scoped node bearer token.
2. **Bidirectional JSON-RPC Multiplexing**:
   - `flm-serve` holds the open stream in a `MeshReverseTunnelRegistry` and registers a virtual `McpTransport` inside `McpClientManager` (`crates/flm-agent/src/mcp/manager.rs`).
   - When the server agent invokes `mcp__pixel9__device_location`, `McpClientManager` writes the JSON-RPC 2.0 request down the SSE/WS stream; the phone executes `McpServerAdapter::handle_request` against its local `HostDeviceBridge` and POSTs the JSON-RPC response to `POST /v1/flm/mesh/respond`.

---

## 5. Persistent CDP Browser Sessions & Compact `[eN]` Accessibility Refs (`Track L138.D`)

### 5.1 Persistent CDP Session & User Profile (`PlaywrightBrowserBackend`)

In `crates/flm-agent/src/tools/webview_backend/mod.rs`, `PlaywrightBrowserBackend` and `WebSandboxConfig` (§6.1 of [`docs/design/web_sandbox_and_browser.md`](web_sandbox_and_browser.md)) are upgraded from stateless one-shot `--dump-dom` invocations to stateful multi-step sessions:

1. **Direct CDP Endpoint Attachment (`cdp_endpoint`)**:
   - When `WebSandboxConfig::cdp_endpoint` (`ws://127.0.0.1:9222/...` or `http://127.0.0.1:9222`) is configured, `PlaywrightBrowserBackend` connects to the live browser target (`Target.getTargets`, `Page.navigate`, `Runtime.evaluate`, `Page.captureScreenshot`, `Input.dispatchMouseEvent`, `Input.dispatchKeyEvent`) so the agent can interact with authenticated sessions in a user-managed browser profile.
2. **Persistent Managed Profile (`user_data_dir`)**:
   - When spawning a managed headless/headed Chromium instance, `WebSandboxConfig` supports an optional `user_data_dir: Option<PathBuf>` (defaulting to an isolated ephemeral profile when `None`, or `~/.local/share/flm/browser_profile` when persistent sessions are enabled) so cookies, `localStorage`, and multi-step form wizards persist across consecutive `webview_inspect` calls within a conversation.

### 5.2 Deterministic `[e1]`..`[eN]` Aria-Refs & Extended `WebViewAction`s

To avoid brittle CSS selectors and bloated DOM dumps on complex web apps:

1. **Compact `[eN]` Ref Assignment in `OBSERVER_SHIM_JS`**:
   - `OBSERVER_SHIM_JS` (`crates/flm-agent/src/tools/webview_backend/mod.rs`) assigns a deterministic `data-flm-ref="e1"`, `"e2"`, ... attribute to every visible interactive or landmark element (`a`, `button`, `input`, `select`, `textarea`, `[role=button]`, `[role=link]`, `[role=tab]`, `[contenteditable]`) and populates `ref_id: String` on `DomElementSnapshot`.
   - `WebViewInspectTool` (`crates/flm-agent/src/tools/webview/mod.rs`) emits a compact accessibility-tree summary (`[e1] button "Continue" (120,340)`, `[e2] input[type=email] "" placeholder="Email"`) and accepts `"@e1"` or `"e1"` as the `selector` in `click`, `input`, `select`, and `hover`.
2. **Full Browser Action Vocabulary (`WebViewAction`)**:
   - Extend `WebViewAction` (`crates/flm-agent/src/tools/webview/mod.rs`) with:
     - `Select` (`selector`, `value` — selects an `<option>` in a `<select>` element and dispatches `input` + `change`),
     - `Scroll` (`selector: Option<String>`, `delta_x`, `delta_y` — scrolls the window or target scrollable container),
     - `PressKey` (`key: String`, `selector: Option<String>` — dispatches `keydown`/`keyup` such as `"Enter"`, `"Escape"`, `"Tab"`, `"ArrowDown"`),
     - `Hover` (`selector: String` — dispatches `mouseenter`/`mouseover` and updates `:hover` state),
     - `ListTabs` & `SwitchTab` (`tab_id: String` — enumerates and switches active CDP/sandbox pages).

---

## 6. Git-Backed `flm skills install` & Declarative `SKILL.md` Environment Gating (`Track L138.E`)

### 6.1 Declarative `requires` Frontmatter Gating (`SkillRequirements`)

`SkillMetadata` (`crates/flm-agent/src/prompts/skills/mod.rs` and `crates/flm-agent/src/prompts/skills/skills_tail.rs`) is extended with an optional `requires` frontmatter block:

```markdown
---
name: home-assistant
description: Query and control Home Assistant entities over the local REST API.
allowed-tools:
  - http_request
  - python
requires:
  bins: []
  env:
    - HASS_URL
    - HASS_TOKEN
  os:
    - linux
    - macos
    - windows
    - android
---
```

1. **Zero-Token Filtering of Unmet Skills**:
   - During `SkillLoader::discover` (`crates/flm-agent/src/prompts/skills/mod.rs`), each skill's `SkillRequirements` (`bins` checked on `PATH`, `env` checked for non-empty environment variables or `SecretStore` keys, `os` checked against `std::env::consts::OS` and `HostCapabilities`) is evaluated.
   - Skills with unmet requirements are marked `SkillEligibility::Unmet(Vec<UnmetRequirement>)` and **omitted** from `render_zone_0c_catalog`, consuming `0` tokens in the system prompt.
2. **Actionable Diagnostics in `/skill-doctor` & `/skills`**:
   - `/skill-doctor` (`crates/flm-chat/src/commands/slash_commands_ext.rs`) reports both eligible skills (with token footprint) and gated skills with exact unmet requirements (`missing env: HASS_TOKEN`, `missing bin: gh`, `unsupported os: ios`).

### 6.2 Pure-Rust `flm skills install` via `flm-vcs`

`crates/flm-cli/src/main.rs` adds `flm skills {list, install, remove, doctor}`:

1. **Git Repository & Subpath Installation**:
   - `flm skills install <git_url_or_github_shorthand> [--path <subpath>] [--global]` uses `flm-vcs` (`crates/flm-vcs/src/git_compat.rs`) to clone/extract the target skill directory into `.flm/skills/<skill_name>` (or `~/.config/flm/skills/<skill_name>`).
2. **Upfront Security Audit & Byte-Bound `ConsentRecord`**:
   - Before activating an installed skill, `flm skills install` parses `SKILL.md`, runs `sanitize_project_instructions` diagnostics, prints the requested `allowed-tools`, `requires`, and the list of any bundled `.py`/`.sh` scripts, and records the SHA-256 `ConsentRecord` (`crates/flm-agent/src/prompts/skills/mod.rs`) only after explicit user confirmation.
   - On iOS (`!HostCapabilities::for_current_platform().allows_jit_or_child_exec`), any skill containing executable scripts is blocked by `IosAppStorePolicy`.

---

## 7. Opt-In Messaging-App Bot Gateways & Interactive Permission Buttons (`Track L138.F`)

### 7.1 Official Bot Protocol Adapters (`ChannelAdapter`)

To let users message their `ferrisLM` instance from their phone or desktop chat client without running brittle reverse-engineered consumer-chat scrapers (`Baileys` WhatsApp Web or `imsg` SQLite scraping), `flm-serve` provides an opt-in `ChannelAdapter` subsystem (`channels` module under `crates/flm-serve/src/`) supporting four clean HTTPS/WebSocket protocols:

| Adapter            | Transport                                                               | NAT Traversal                                    | Interactive Buttons (`PermissionBroker` / `ask_question`)       |
| :----------------- | :---------------------------------------------------------------------- | :----------------------------------------------- | :-------------------------------------------------------------- |
| **`telegram`**     | HTTPS `getUpdates` long-polling or webhook + `sendMessage`              | Works behind NAT (`getUpdates` outbound polling) | Inline Keyboard (`callback_query` `approve:<id>` / `deny:<id>`) |
| **`slack`**        | Slack Socket Mode (outbound WebSocket) or Events API                    | Works behind NAT (Socket Mode)                   | Block Kit `actions` buttons                                     |
| **`discord`**      | Discord Gateway WebSocket + REST `/interactions`                        | Works behind NAT (Gateway WS)                    | Message Component buttons (`type: 2`)                           |
| **`webhook_chat`** | Generic inbound/outbound JSON webhook (Matrix, Mattermost, Google Chat) | Standard HTTPS webhook                           | Signed action URLs or `/approve <id>` command reply             |

### 7.2 Mandatory Sender Allowlist & Interactive Approval Flow

```toml
[channels.telegram]
enabled = false
bot_token_secret = "TELEGRAM_BOT_TOKEN"
allowed_sender_ids = ["123456789"]
default_execution_mode = "standard"
```

1. **Fail-Loud Non-Empty `allowed_sender_ids` Guard**:
   - A `ChannelAdapter` refuses to start if `allowed_sender_ids` is empty (`Error::Config("channels.<name>.allowed_sender_ids must list at least one authorized sender ID")`).
   - Messages from any sender ID not in `allowed_sender_ids` are dropped at the transport boundary before touching `ChatApp` or the model.
   - The entire `[channels]` configuration table is included in `ProtectedConfigSnapshot` (`crates/flm-agent/src/security/hardening/mod.rs`) so an agent turn cannot add new sender IDs.
2. **Deterministic Conversation Mapping & Streaming Edits**:
   - Each `(channel_kind, external_chat_id, external_thread_id)` maps deterministically to a persistent `ConversationId` in `ChatApp` (`crates/flm-chat/src/app/mod.rs`).
   - Token streams are coalesced into rate-limit-safe debounced message edits (`<= 1` edit per `1,000 ms`) followed by the final formatted Markdown response.
3. **Interactive `PermissionBroker` & `AskQuestionTool` Callbacks**:
   - When a turn triggered from Telegram, Slack, or Discord hits a `Decision::AskUser` gate in `PermissionBroker` (`crates/flm-agent/src/security/policy/mod.rs`) or invokes `AskQuestionTool` (`crates/flm-agent/src/tools/ask_question.rs`), the adapter renders an inline button card (`[Approve Once] [Deny]` or question option buttons) in the chat thread and resolves the pending oneshot channel when an authorized `sender_id` clicks a button.

---

## 8. Curated Ecosystem Presets (Keeping Third-Party SaaS Out of Rust Core)

To keep the Rust workspace fast to compile and free of fragile third-party SaaS SDKs, domain-specific integrations use existing primitives:

1. **1-Click MCP OAuth 2.0 PKCE Presets (`McpServersConfigCard`)**:
   - Gmail, Google Calendar, GitHub, Linear, Notion, and Slack workspace integrations are exposed as 1-click server templates in `McpServersConfigCard` (`app/lib/src/features/settings/presentation/mcp_and_tools_config_card.dart`) backed by `flm mcp auth <server>` (`crates/flm-agent/src/mcp/oauth_pkce/mod.rs`, `Track L131.C.1`).
2. **Environment-Gated `SKILL.md` + `Monty` Recipes**:
   - Smart-home and productivity workflows (Home Assistant REST API, Obsidian vault search via `FsSandbox`, IMAP/SMTP summary scripts) ship as declarative `SKILL.md` bundles gated by `requires: { env: [...] }` (§6.1) so they consume `0` tokens unless the user configures them.

---

## 9. Unified CLI & Calm Settings UI Wiring (`Track L138.H`)

All personal-assistant subsystems share a single Rust implementation (`flm-config`, `flm-agent`, `flm-chat`, `flm-serve`) exposed symmetrically across `flm-cli`, `flm-ffi`, and the Flutter Settings UI:

### 9.1 CLI Subcommand Surface (`crates/flm-cli/src/main.rs` & `crates/flm-cli/src/cmd/` `assistant_cmd.rs`)

| Command                                                | Purpose                                                                                                                                                                                                |
| :----------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `flm memory {list, get, put, delete, search, persona}` | Inspect and edit `.flm/memory/<slug>.md` topics, run hybrid Okapi BM25 + dense $\text{RRF}_{k=60}$ search, and view/update `SOUL.md`, `USER.md`, and `MEMORY.md` with `sanitize_project_instructions`. |
| `flm skills {list, install, remove, doctor}`           | List discovered skills, install from Git/path via `flm-vcs`, remove installed skills, and audit `requires: { bins, env, os }` readiness (`/skill-doctor`).                                             |
| `flm node {list, pair, remove, uri}`                   | Mint `flm-node://pair` URIs, pair peripheral mesh nodes into `McpConfig` (`node_<slug>`), and list or remove paired nodes (`flm mcp tunnel-connect` for outbound NAT traversal).                       |
| `flm tasks heartbeat` / `flm heartbeat {status, tick}` | Inspect `[heartbeat]` configuration or run an immediate two-stage `Monty` / `ModelTierSlot::Tiny` / deterministic `HEARTBEAT.md` check-in tick.                                                        |
| `flm channels {status, webhook-add, webhook-remove}`   | Inspect `[channels.{telegram,slack,discord,webhook_chat}]` sender allowlists and manage `[webhooks.<hook_id>]` endpoints in `agent.toml`.                                                              |

### 9.2 Calm Settings UI Placement (`AssistantSettingsPage` & `ToolsSettingsPage`)

Following the calm, flat divider-list visual language (`SettingsCardHeader`, `ListTile` / `SwitchListTile` separated by `const Divider(height: 1)`, quiet inline typography, zero nested boxes or loud badges):

1. **`Settings › Assistant` (`app/lib/src/features/settings/presentation/pages/assistant_settings_page.dart`)**:
   - **`MemoryVaultCard` (`memory_vault_card.dart`)**: Placed directly below `PresetManager`. Provides a `SegmentedButton<PersonaFileKind>` to inspect/edit `SOUL.md`, `USER.md`, `MEMORY.md`, and `.flm/memory/*.md` topic entries, plus an inline hybrid BM25 + RRF search bar and topic creation sheet backed by `crates/flm-ffi/src/api/` (`personal_assistant.rs`).
   - **`HeartbeatConfigCard` (`heartbeat_config_card.dart`)**: Placed directly below `AutoresumePolicyCard`. Controls `[heartbeat].enabled`, `interval_secs` (`15m`, `30m`, `1h`, `2h`), `quiet_hours_utc`, `.flm/HEARTBEAT.md` / `.flm/heartbeat.py` paths, and an on-demand `Run Check-In` action button showing the latest two-stage tick receipt.
2. **`Settings › Tools & Agents` (`app/lib/src/features/settings/presentation/pages/tools_settings_page.dart`)**:
   - **`SkillsConfigCard` (`skills_config_card.dart`)**: Placed right below `settings_mcp_diagnostics_card`. Displays discovered skills with `/skill-doctor` readiness (`Ready` vs unmet `bins`/`env`/`os` requirements), token footprint, and a 1-line Git/path skill installer backed by `flm-vcs`.
   - **`WebSandboxConfigCard` (`web_sandbox_config_card.dart`)**: Placed right below `Shell & Execution Engine`. Selects `[web_sandbox].backend_mode` (`pure_rust_html_dom`, `cdp_chrome`, `native_webview`), configures `cdp_endpoint` (`ws://127.0.0.1:9222/...`) and persistent `user_data_dir`, and toggles `allow_js_eval` and `allow_external_navigation`.
   - **`ChannelsAndWebhooksCard` (`channels_and_webhooks_card.dart`)**: Placed right below `EmbeddedServerCard`. Configures opt-in `[channels.{telegram,slack,discord}]` gateways (enforcing non-empty `allowed_sender_ids` before enabling) and `[webhooks.<hook_id>]` (`POST /v1/flm/webhooks/<hook_id>`).
   - **`SettingsSearchEntry` (`settings_search_entry.dart`)**: Indexes all five cards in both static and dynamic catalogs so searching for `"memory"`, `"soul"`, `"heartbeat"`, `"skills"`, `"cdp"`, `"playwright"`, `"telegram"`, `"slack"`, `"discord"`, or `"webhook"` navigates directly to the owning page.
