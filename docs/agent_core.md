# Agent Core — Modularity, Multi-Model Backends, Multi-Agent Execution and Local Scheduling

> Companion to [`DESIGN.md`](../DESIGN.md) §3 (layering), §16.4 (scheduling), §17 (agent), §19 (app), and to
> [`docs/app_studio.md`](./app_studio.md) (the ferrisLM app surface) and [`docs/agent.md`](./agent.md).
> Tracked in [`TODO.md`](../TODO.md) as **Track L28**.

This document answers three questions:

1. **What is the agent and where does it live?** `flm-agent` is the agent. `flm-chat` supervises many of
   them. `flm-runtime` schedules their inference. `app/` (Flutter) draws the result and owns nothing else.
2. **How do many agents run at once against one local model?** By scheduling, not by naive batching — a
   ladder of six rungs, of which the first is now wired (§7.8).
3. **How do we stay modular across many models and heterogeneous API backends?** By replacing the
   four-boolean `BackendCaps` with a negotiated capability set, binding every conversation to an explicit
   `(BackendId, ModelRef)` pair, and making every capability gap visible instead of silently degraded.

## 0. Ownership boundary

This document and [`agent.md`](./agent.md) both describe the agent. They do not overlap.

| This file (`agent_core.md`) owns                                  | [`agent.md`](./agent.md) owns                                         |
| ----------------------------------------------------------------- | --------------------------------------------------------------------- |
| **Architecture across runs, crates and backends**                 | **Wire formats and mechanisms inside one run**                        |
| The wiring audit and the single policy seam (§1)                  | Message and content model (§2)                                        |
| Crate layering and the dependency graph (§2)                      | The tool-call encoding and its tags (§4)                              |
| The configuration surface `flm-config` (§3)                       | The streaming parser state machine (§5)                               |
| `AgentProfile::assemble`, cargo features, `PermissionBroker` (§4) | Constrained decoding, grammar, bitmask (§6)                           |
| `ModelCapabilities`, capability gaps, routing (§5)                | The `Tool` trait, permission classes, sandbox rules (§7)              |
| Identity model, sub-agent swarms, supervisor API (§6)             | The agent loop, budgets, loop detection (§8)                          |
| The scheduling ladder and the batching exception (§7)             | Durable tasks, context compaction (§9, §10)                           |
| The Flutter boundary, non-goals, settled questions (§8–§10)       | `flm-chat` tree, on-disk format, `ChatEvent` (§11); test matrix (§12) |

One-line test: **if the change is about how bytes are produced, parsed or persisted within a turn, it is in
`agent.md`; if it is about which crate decides something, or about more than one run, it is here.**

This file additionally owns the four sub-documents under `docs/agent/`:
[hooks](agent/hooks.md) (§4.6), [commands and skills](agent/skills_and_commands.md) (§4.5),
[supervision](agent/supervision.md) (§6.5, §6.6), [MCP](agent/mcp.md) (§4.7).

## 1. Starting position — the wiring audit

> [!IMPORTANT]
> **This section was re-derived from the tree, not inherited.** Every row below was re-checked with its own
> grep before being marked. Six of the seven original defects have changed status since they were filed;
> the original claim is retained in each row so that a reader can see what changed and why, because a
> defect table that silently rewrites itself is not an audit.

| #      | Original defect                                          | Status now               | Re-verification                                                                                                                                                                                                                                                                                                            |
| ------ | -------------------------------------------------------- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **F1** | Every `GenerateRequest` is built with `session_id: None` | **Closed**               | `session_id` is derived from `(conv, branch, fingerprint)` at `crates/flm-chat/src/turn/turn_exec/mod.rs:501-505` and passed at `:264`. `grep -n "session_id: None" crates/flm-chat/src/` returns nothing. Covered by `crates/flm-chat/tests/test_chat_app.rs:652` `test_chat_app_session_id_multi_turn_reuse`             |
| **F2** | `YieldHandler` is wired only in a test                   | **Closed** — see §7.8    | The chain is `crates/flm-chat/src/turn/turn_exec/mod.rs:507` → `crates/flm-chat/src/backend/mod.rs:85` → `crates/flm-runtime/src/backend/mod.rs:429` → `:247`. **This is live code. Do not re-file it as dead.**                                                                                                           |
| **F3** | `flm-cli` is a parallel universe                         | **Partly closed**        | `crates/flm-cli/Cargo.toml:40-42` now depends on `flm-agent`, `flm-chat` **and** `flm-runtime`. But two turn loops remain: `flm-agent`'s `AgentLoop` and `crates/flm-chat/src/turn/turn_exec/mod.rs`, and only the former runs hooks ([`agent/hooks.md`](agent/hooks.md) status section)                                   |
| **F4** | A second policy implementation sits at the FFI boundary  | **Changed shape** — §1.1 | `sandbox.rs` in `crates/flm-ffi/src/` **no longer exists**. `crates/flm-ffi/src/lib.rs:45` re-exports `flm_config::security::{normalize_path, sanitize_path, validate_store_dir}`. The duplication moved rather than disappearing — see §1.1                                                                               |
| **F5** | The security engine is dead code                         | **Closed**               | `crates/flm-agent/src/config.rs` is now 7 lines (`pub use flm_config::*;`); the engine lives at `crates/flm-config/src/schema/mod.rs:770`, `:808`, `:834`. It has a caller: `ChatConfig.agent_config` at `crates/flm-chat/src/app/mod.rs:55`, and `ShellTool` consults it at `crates/flm-agent/src/tools/shell/mod.rs:253` |
| **F6** | The default tool bundle is inverted                      | **Closed**               | `register_fs_tools` is called unconditionally from `register_network_and_fs_tools` (`crates/flm-agent/src/registry.rs:179`), and `ShellTool::new(config.clone())` is gated behind `#[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]` (`registry.rs:196-201`) and now receives the config                   |
| **F7** | `web_search` silently serves fake results                | **Closed**               | `WebSearchTool::with_mock` (`crates/flm-agent/src/tools/search/tool.rs:86`) is no longer called from `register_network_and_fs_tools`. Pinned by `crates/flm-agent/tests/test_f5_f7_security.rs:94` `test_f7_web_search_mock_omitted_from_builtins`                                                                         |

Defects filed since, with the same evidence standard:

| #       | Defect                                                   | Evidence                                                                                                                                                                                                                                                                                                                                                                                             | Consequence                                                                                 |
| ------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| **F8**  | Three implementations of path/policy validation          | §1.1                                                                                                                                                                                                                                                                                                                                                                                                 | A bypass only has to defeat the weakest of three                                            |
| **F9**  | Hooks do not run on the `ChatApp` path                   | `grep -rn "HookEngine\|hook_engine" crates/flm-chat/src` returns nothing; only `crates/flm-agent/src/agent_loop/mod.rs:81` holds one                                                                                                                                                                                                                                                                 | `/goal`, `PreToolUse` blocking and `PreCompact` are unreachable from the app and the server |
| **F10** | `flm_agent::supervision` has no caller but its test      | [`agent/supervision.md`](agent/supervision.md) §1                                                                                                                                                                                                                                                                                                                                                    | Budgets, steering and result contracts are not enforced on the live run path                |
| **F11** | `SlashCommand::parse` has no caller                      | **Partly closed (`L83.H`)** — `ChatApp::execute_slash_command` (`crates/flm-chat/src/commands/slash_commands/mod.rs`) routes all 34 built-in commands through `SlashCommand::parse` plus runtime `/<skill_name>` via `SkillLoader` (`agent_subsystems.rs`); remaining 15 variants & typed FFI DTO tracked in **L83.H.1–L83.H.3** ([`agent/skills_and_commands.md`](agent/skills_and_commands.md) §1) | Single Dual-Tier SSOT command & capability registry across Rust, CLI, FFI, and Flutter      |
| **F12** | `McpClientManager::discover_tools` fabricates its result | **Closed (`L38.A6`)** — `crates/flm-agent/src/mcp/mod.rs:191-200` queries live `McpServerTransport::list_tools()` or returns `Err(McpError::ServerNotConnected)`                                                                                                                                                                                                                                     | Dummy tool fabrication eliminated                                                           |

What already exists and must be **used rather than rebuilt**: `Scheduling::{Exclusive, RoundRobin,
ResidencyAffinity}`, `QuantumPolicy`, `ResidencyGate`, `ChunkedPrefillPolicy` (`ToolGapTracker` was deleted
under `L83.D.6`; `SessionRegistry` is the single source of yield truth), the
time-sliced worker in `flm-runtime/src/worker/slice/mod.rs`, `TenantRegistry`/`Quota`/`PrincipalScope`,
`ModelCatalogue`/`ModelEntry`/`ModelSpec` in `flm-chat/src/catalogue.rs`, and the run registry at
`crates/flm-chat/src/turn/run/mod.rs:290` (which generalised `ChatApp`'s former
`active_turns: HashMap<TurnId, oneshot::Sender<()>>`).

### 1.1 One policy seam — collapsing F8

Security logic in three places is how bypasses happen: an attacker only has to defeat the weakest
implementation, and a reviewer has to know all three exist to know that. There are three today.

#### 1.1.1 The three implementations

| #   | Implementation                                                                                                                                                 | Domain                            | Error type                                   | Callers                                                                                                              |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| A   | `PathSandbox::{resolve_path, check_and_normalize_path, resolve_symlink, resolve_existing, resolve_non_existing}` — `crates/flm-agent/src/tools/fs/mod.rs:77-…` | Filesystem, tool calls            | `ToolError::{InvalidArgs, PermissionDenied}` | `file_read`, `file_write`, `list_dir` (`crates/flm-agent/src/registry.rs:206`)                                       |
| B   | `flm_config::security::{normalize_path, sanitize_path}` — `crates/flm-config/src/security.rs:428`, `:768`                                                      | Filesystem, config and store dirs | `ConfigError::UnresolvableAllowlistEntry`    | `crates/flm-ffi/src/lib.rs:45`, `crates/flm-ffi/src/api/app/mod.rs:22,29`, `crates/flm-config/src/schema/mod.rs:819` |
| C   | `flm_serve::middleware::auth::normalize_path` — `crates/flm-serve/src/middleware/auth.rs:38`                                                                   | **URL route strings**             | none — returns `String`                      | `is_exempt_path` (`auth.rs:73`), used by `auth.rs:100` and `ratelimit.rs:219`                                        |

**A and B implement the identical 6-step filesystem sandbox algorithm** (reject `\0`, reject empty after `trim`, reject `Component::ParentDir`, require absolute paths under canonical root or join relative paths, then canonicalize and re-verify `starts_with`). **C is a distinct domain** (HTTP URL route normalization stopping `/health/../v1/models` from inheriting `/health` auth exemption) and must be renamed (`normalize_route` / `is_exempt_route`), never merged into the filesystem sandbox.

#### 1.1.2 The intended single seam

[Specified] One module owns filesystem path resolution: **`flm-agent/src/security/policy/mod.rs`**, which today owns
permission-class decisions (`Policy::decide`, `:296`; `decide_with_taint`, `:311`; `ConversationGrants`,
`:39`) but not paths. It grows a submodule.

```rust
// crates/flm-agent/src/security/policy/mod.rs — absorbs A and B via `flm_config::security`
/// A directory that has been canonicalised once, at construction. Construction is the proof.
pub struct SandboxRoot(PathBuf);

impl SandboxRoot {
    pub fn new(root: &Path) -> Result<Self, PathPolicyError>;
    pub fn as_path(&self) -> &Path;
}

/// A path that has been proven to resolve inside a `SandboxRoot`. Unrepresentable otherwise.
pub struct ResolvedPath { root: SandboxRoot, path: PathBuf }

impl ResolvedPath {
    pub fn as_path(&self) -> &Path;
    /// Re-canonicalise and re-check. The TOCTOU control of `agent.md` §7.4.1.
    pub fn reverify(&self) -> Result<(), PathPolicyError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathPolicyError {
    NulByte,
    Empty,
    ParentTraversal  { input: String },
    OutsideRoot      { input: String, root: PathBuf },
    SymlinkEscape    { input: String, resolved: PathBuf, root: PathBuf },
    Unresolvable     { input: String, reason: String },
    EscapedAfterWrite{ resolved: PathBuf, root: PathBuf },
}

/// The only function that turns untrusted text into a filesystem path in this workspace.
pub fn resolve(root: &SandboxRoot, untrusted: &str) -> Result<ResolvedPath, PathPolicyError>;
```

`ResolvedPath` is the load-bearing type: an unproven path is **unrepresentable**, so a future tool cannot
accidentally take a `&str` and open it. That is the same construction-is-the-proof rule `ToolArgs` already
uses ([`agent.md`](./agent.md) §7.1).

#### 1.1.3 What moves, and what each crate calls instead

| Crate        | Deletes                                                                                                                     | Calls instead                                                                                                                                   |
| ------------ | --------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `flm-agent`  | `PathSandbox::check_and_normalize_path`, `resolve_symlink`, `resolve_existing`, `resolve_non_existing` (`tools/fs.rs:95-…`) | `policy::path::resolve`; `FsSandbox` keeps a `SandboxRoot` and becomes a thin wrapper that maps `PathPolicyError` → `ToolError`                 |
| `flm-config` | `security::sanitize_path` (`security.rs:67`), `security::resolve_canonical_within` (`:116`)                                 | `flm_agent::policy::path::resolve`, mapping `PathPolicyError` → `ConfigError::UnresolvableAllowlistEntry`                                       |
| `flm-ffi`    | the re-export at `lib.rs:45`                                                                                                | `flm_chat`'s already-validated types; `flm-ffi` contains no logic (§2)                                                                          |
| `flm-serve`  | **nothing**                                                                                                                 | Renames `normalize_path` → `normalize_route` and `is_exempt_path` → `is_exempt_route`, so the name no longer collides with a filesystem concept |

> [!CAUTION]
> **Dependency direction:** Because `flm-agent` depends on `flm-config`, the canonical implementation of `SandboxRoot` / `ResolvedPath` / `resolve` compiles inside `flm-config::security` (alongside `evaluate_fs_access` and SSRF checks) and is re-exported at `flm_agent::policy::path::resolve`.

#### 1.1.4 Tests that must keep passing, unchanged

The collapse is a refactor. If any of these needs editing, the refactor changed behaviour and must be
re-reviewed:

| Test                                                                                                             | Guards                                                               |
| ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| `crates/flm-agent/tests/test_sandboxed_fs.rs:212` `test_path_traversal_matrix_rejection`                         | `..` rejection                                                       |
| `crates/flm-agent/tests/test_sandboxed_fs.rs:249` `test_absolute_path_rejection`                                 | absolute-outside-root                                                |
| `crates/flm-agent/tests/test_sandboxed_fs.rs:277` `test_nul_byte_injection_rejection`                            | NUL rejection                                                        |
| `crates/flm-agent/tests/test_sandboxed_fs.rs:313` `test_symlink_escape_rejection_and_internal_symlink_allowance` | symlink escape, and that internal symlinks still work                |
| `crates/flm-agent/tests/test_sandboxed_fs.rs:420` `test_dangling_symlink_escape_rejection`                       | non-existent-target case                                             |
| `crates/flm-agent/tests/test_sandboxed_fs.rs:467` `test_toctou_does_not_delete_outside_file`                     | the post-write re-check reports and does not delete                  |
| `crates/flm-agent/tests/test_sandbox_security.rs:120` `test_tool_path_escape_is_refused`                         | the tool-level boundary                                              |
| `crates/flm-ffi/tests/test_ffi_boundary.rs:55`, `:95`                                                            | the FFI store-dir path, via whichever entry point survives           |
| `crates/flm-serve/src/middleware/auth.rs:152` `test_is_exempt_path_exact_and_normalization`                      | route normalisation — must pass **unmodified except for the rename** |
| `crates/flm-config/tests/test_config_precedence.rs:351`                                                          | the hard denylist under Yolo mode                                    |

And one test that must be **added**, because it is the only thing that prevents F8 recurring:
`no_second_path_validator_exists` — a repository check, in the style of
`scripts/check_no_manual_tool_schemas.py`, that fails the build if `Component::ParentDir` is matched
anywhere outside `policy::path` and the `flm-serve` route normaliser. Without a mechanical check, a fourth
copy appears the next time someone needs a path validated and does not know where the seam is.

## 2. The layer contract

| Layer         | Owns                                                                                                                                                                                                    | Must **not** contain                                                                                                                                            |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `app/` (Dart) | Widgets, routing, animation, platform channels (pickers, share targets, `WKURLSchemeHandler`, notifications, keystore), rendering of `ChatEvent`                                                        | Any policy decision, path canonicalisation, prompt text, tool schema, retry/queue policy, token accounting, model-selection logic, direct HTTP inference client |
| `flm-ffi`     | Thin native `flutter_rust_bridge` boundary: type translation, opaque handles, panic boundary, event coalescing, native backend assembly (`LocalBackend` + `RemoteBackend`; never linked on Flutter Web) | Agent policy, tool registries, prompt rendering, training/server business logic (`L181.A`), or direct Web linkage                                               |
| `flm-chat`    | Multi-agent supervision: runs, conversations, branches, persistence, approvals, search, attachments, VFS, stats, `BackendRouter` (hot-swapping `LocalBackend` / `RemoteBackend` / `WebLocalBackend`)    | Model internals, scheduling policy                                                                                                                              |
| `flm-agent`   | The agent: loop, parser, tools, registry, policy, budgets, context, profile assembly, `PermissionBroker`                                                                                                | Storage, UI, transport                                                                                                                                          |
| `flm-config`  | The `agent.toml` schema and its precedence chain                                                                                                                                                        | Any behaviour                                                                                                                                                   |
| `flm-runtime` | Session registry, scheduling, tiering, prefix cache, `LocalBackend` (Vulkan 1.2: Hardware GPU, MoltenVK, or Mesa Lavapipe)                                                                              | Agent semantics, conversation semantics                                                                                                                         |
| `flm-serve`   | HTTP/WS transport, `RemoteBackend`, third-party API adapters                                                                                                                                            | Agent semantics                                                                                                                                                 |
| `flm-cli`     | Argument parsing and terminal rendering **only**                                                                                                                                                        | Tool registries, prompts, loops                                                                                                                                 |

> **The one-line test for the Flutter layer:** if deleting a Dart file would change _what the agent is allowed
> to do_, or if Dart makes HTTP calls to an LLM endpoint behind Rust's back, the logic is in the wrong place.

### 2.1 Dependency graph after Track L28 & L36

```mermaid
flowchart LR
  cfg[flm-config] --> agent[flm-agent]
  cfg --> chat[flm-chat]
  cfg --> rt[flm-runtime]
  cfg --> serve[flm-serve]
  agent --> chat
  rt --> chat
  agent --> rt
  agent --> serve
  chat --> ffi[flm-ffi]
  chat --> cli[flm-cli]
  chat --> serve
  rt --> cli
  rt -. "cfg(not(wasm32))" .-> ffi
  ffi --> app["app/ (Flutter)"]
```

The edges carrying most of the architectural leverage are:

1. **`chat -> cli` and `chat -> ffi`:** Both the CLI and the Flutter app are thin shells over `ChatApp`.
2. **`rt -> cli` and `rt -.-> ffi` (`cfg(not(wasm32))`):** Native builds of both `flm-cli` and `flm-ffi` wire directly to `LocalBackend` in `flm-runtime` (hardware Vulkan / MoltenVK, Mesa **Lavapipe** in headless CI, or host SIMD `flm-cpu-kernels`) plus `RemoteBackend`. On Flutter Web, `flm-ffi` is not linked; `app/` communicates directly with `flm-web` (`WebLocalBackend`, `OpfsHandleMultiplexer`, `OpfsChatStore`, `OpfsConfigStore`) in a Dedicated Web Worker over single-pass `WorkerRpcRequest` JSON RPC ([`docs/web.md`](web.md) §1, §4).

> [!NOTE]
> `AgentConfig` could technically live in `flm-agent` (`flm-runtime` already depends on it). A separate
> crate is chosen so that parsing a TOML file does not drag in the tool registry and the 933-line tool-call
> parser — which matters for `flm-runtime`, for wasm builds, and for config-only unit tests.

## 3. `flm-config` — one configuration surface

Configuration is currently scattered across five mutually unaware places: `ChatConfig` (`flm-chat`),
`RuntimeOptions` (`flm-runtime`), `Policy::default_desktop()` (`flm-agent`), clap flags (`flm-cli`),
and `AgentConfig` in `flm-agent/src/config.rs`.

> [!IMPORTANT]
> **This is an extraction, not a greenfield design.** `AgentConfig` already exists and is good: 666 lines
> covering `SessionExecutionMode`, `ApprovalGrantScope`, filesystem allow/denylists, shell command patterns,
> SSRF-aware network rules, `from_toml`/`to_toml`, `apply_grant_scope`, and a hard denylist that survives
> YOLO mode — with unit tests in `flm-agent/tests/test_agent_config.rs`. What it lacks is (a) a home that
> `flm-runtime` can depend on without pulling in the tool registry, (b) the precedence chain and
> provenance below, and (c) **any caller at all** (F5). L28.B moves it, wraps it in `FlmConfig`, and wires
> it; it does not re-litigate the schema.

```rust
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]          // fail loudly; never silently ignore a key
pub struct FlmConfig {
    pub execution:  ExecutionConfig,   // Standard | Anonymous | Yolo
    pub backends:   BackendsConfig,    // §5 — local + API backends, credentials by reference
    pub routing:    RoutingConfig,     // §5.6 — which backend serves which run
    pub scheduling: SchedulingConfig,  // §7 — the ladder
    pub filesystem: FilesystemConfig,  // allowlist / denylist / grant scopes
    pub shell:      ShellConfig,       // desktop only; command-prefix allowlist
    pub network:    NetworkConfig,     // web_fetch / SSRF rules
    pub sandbox:    SandboxConfig,     // webview origins, project roots
    pub storage:    StorageConfig,     // store dir, encryption, retention
    pub server:     ServerConfig,      // [server] + [[server.tokens]] per-token quotas (server_config.rs)
    pub secrets:    BTreeMap<String, String>, // [secrets] merged from .env & agent.local.toml
}
```

**Precedence chain** — later wins, every step logged at `debug` with its provenance:

```text
built-in defaults
  -> /etc/flm/agent.toml              (system, desktop only)
  -> $XDG_CONFIG_HOME/flm/agent.toml  (user)
  -> ./agent.toml                       (workspace / project)
  -> ./agent.local.toml + ./.env        (gitignored local overrides & secrets)
  -> FLM_* environment variables
  -> CLI flags (--provider, --api-key, --remote-url, --remote-model)
  -> per-conversation override from the app UI   (narrowing only)
```

Three rules make this safe:

1. **Narrowing-only overrides.** A per-conversation override may only _remove_ capability. `Standard ->
Anonymous` is allowed; `Standard -> Yolo` is not, absent an explicit confirmed user action. Enforced by an
   ordering on `CapabilitySet`, not by convention.
2. **Fail loud.** Missing model, malformed TOML, an unknown key, or an allowlist entry that does not resolve
   is a hard startup error naming the file and the key. There is no silent fallback path.
3. **Provenance is user-visible.** Settings shows, per setting, _where the value came from_. A user who
   cannot see that `.ferrislm/agent.toml` widened their shell allowlist has no security model at all.

**Secrets are never values.** API keys are stored by _reference_ (`api_key_ref = "keychain:anthropic"` or
`env:ANTHROPIC_API_KEY`), resolved at use through the platform keystore. `agent.toml` stays diffable,
shareable and safe to commit.

## 4. The shared agent

### 4.1 `AgentProfile::assemble` — one wiring function, three frontends

Replaces `flm-cli::cmd::agent::build_agent_registry` and every equivalent assembled elsewhere.

```rust
// flm-agent/src/prompts/profile.rs + flm-agent/src/security/host_capabilities.rs
pub struct HostCapabilities {            // what the platform physically permits
    pub shell: ShellAvailability,        // Available | UnavailableSandboxedOs
    pub host_filesystem: FsAvailability, // FullPaths | AppScopedOnly
    pub network: NetworkAvailability,
    pub webview: WebViewAvailability,
}

pub struct AssembledAgent {
    pub registry: ToolRegistry,
    pub policy: Policy,
    pub system_prompt: SystemPrompt,     // typed and rendered once, not a literal
    pub budgets: Budgets,
}

impl AgentProfile {
    pub fn assemble(cfg: &FlmConfig, host: HostCapabilities, caps: &ModelCapabilities)
        -> Result<AssembledAgent, ProfileError>;
    //            ^ user allows        ^ OS allows            ^ model can do
    // Effective capability is the intersection. Always.
}
```

A tool is reachable only if **(a)** its cargo feature is compiled in, **(b)** the host permits it, **(c)**
config allows it, and **(d)** the bound model can invoke it. `flm-cli`, `flm-chat` and `flm-serve`
call `assemble` and nothing else.

### 4.2 Cargo features, not `cfg(target_os)`

Shell registration today is `#[cfg(not(any(target_os = "android", target_os = "ios")))]`
(`flm-cli/src/cmd/agent/mod.rs`) — untestable on a desktop CI box, because you can never build the mobile
tool-set and assert `shell` is absent. L28 replaces it with features: `tool-shell`,
`tool-http`, `tool-webview`, bundled as `mobile-tools` / `desktop-tools` (file tools are in every
bundle, so they need no feature). Then
`mobile_bundle_has_no_shell_tool()` is a test that can actually fail, which is the bar set by AGENTS.md
golden rule 20.

### 4.3 `PermissionBroker` & Dedicated Policy Settings Page (`PolicySettingsScreen` & `flm config` / `flm permissions`)

```rust
pub trait PermissionBroker: Send + Sync {
    fn request_approval(&self, req: ApprovalRequest) -> ApprovalFuture; // -> ApprovalGrantScope
}
```

Terminal prompt in `flm-cli`, modal `PermissionApprovalPopup` card in Flutter, auto-deny in `flm-serve`, scripted in tests. The _decision_ stays in `Policy` (`Policy::from_flm_config`, `Policy::compute_base_decision`, `Policy::decide_with_taint`); the broker only asks. Persistent grant scopes (`AllowFileAlways`, `AllowFolderAlways`, `AllowCommandPrefixAlways`, `NeverAllow*`) and `PolicySettingsConfig` (`pure`, `read_local`, `write_local`, `network`, `dangerous`, `tool_overrides`, `max_tool_memory_mb`, `max_python_suspensions`, `max_python_duration_secs`, `max_python_recursion_depth`, `max_traversal_entries`) are managed on a dedicated **Policy Decisions & Resource Limits** settings page (`PolicySettingsScreen` in `app/lib/src/features/settings/presentation/policy_settings_screen.dart`) and via `flm config {show, get, set, tool-toggle, always-allow}` and `flm permissions {list, grant, revoke, clear}` in the CLI.

### 4.4 Tool definitions come from `llm-tool`

Tool _plumbing_ — JSON Schema generation, argument deserialisation, dispatch by name, MCP exposure — is solved by [`llm-tool`](https://crates.io/crates/llm-tool) (`0.10.7`, Apache-2.0 OR MIT, `rust-version = "1.88"`, `no_std` compatible) with `llm-tool-macros` and `llm-tool-mcp`.

```rust
/// Reads a UTF-8 file from the sandboxed workspace.          // doc comment -> tool description
#[llm_tool]
async fn file_read(
    /// Workspace-relative path.                              // doc comment -> parameter description
    path: String,
    ctx: &ToolContext,                                        // hidden from the schema
) -> Result<String, ToolError> { … }
```

**What we delete:** hand-built `ParametersSchema` / `PropertySchema` trees, manual `serde_json` extraction, and bespoke "missing argument" errors.
**What we keep:** `Permission` classification, `Policy`/`PermissionBroker` approval, taint propagation, per-call timeouts, output truncation, `Provenance`, and the `ToolName` newtype.

| Concern                                                                     | Owner                           |
| --------------------------------------------------------------------------- | ------------------------------- |
| Schema, deserialisation, dispatch, MCP                                      | `llm-tool`                      |
| Permission class, approval, taint, provenance, timeout, truncation, budgets | `flm-agent`                     |
| Which tools exist in this run                                               | `AgentProfile::assemble` (§4.1) |

#### 4.4.1 Every tool, without exception

Every tool the model can call is declared with `#[llm_tool]` and dispatched through one `ToolRegistry` — the fifteen built-ins (`clock`, `calculator`, `random`, `device_info`, `battery`, `memory_*`, `conversation_search`, `http_fetch`, `web_search`, `shell`, `fs`, `wget`, `webview`, `spawn_subagent`, `python`), tools bridged in from MCP servers (§4.7), tools contributed by the application over FFI, and any tool a skill introduces. `python3 scripts/check_no_manual_tool_schemas.py` fails the build on any hand-written tool schema.

#### 4.4.2 Sandboxed `monty` Python `#[llm_tool]`, Live Tool Bridge, Hard RAM Caps & Universal Pause/Stop

- **Embedded `monty` Python (`crates/flm-agent/src/tools/python/mod.rs`)**: Registered as `python` (`TOOL_NAME_PYTHON`), executing Python scripts inside the pure-Rust `monty` (`1.6.0`) coroutine VM (`MontyRun::start` / `RunProgress`) with deterministic suspension budgets (`max_python_suspensions: 64`), recursion limits (`max_python_recursion_depth: 128`), duration bounds (`max_python_duration_secs: 10`), and hard RAM limits (`max_tool_memory_mb: 64` via `ResourceLimits::max_memory` + `monty_types::LIVE_MEMORY`).
- **Live `llm_tool` Bridge & Intra-Script Taint Tracking**: All enabled tools in `ToolRegistry` are injected into Python as both `tools.<tool_name>(**kwargs)` (`MontyObject::NamedTuple`) and top-level `<tool_name>(**kwargs)` (`RunProgress::NameLookup`), and advertised to the agent via `prompts/tools/python.tmpl.md` and `prompts/system/agent.tmpl.md`. Every bridged call enforces JSON Schema validation, `FsSandbox`, SSRF guards, and `Policy::decide_with_taint` (setting `network_tainted = true` after any `Permission::Network` call so subsequent `Permission::WriteLocal` / `Permission::Dangerous` calls escalate to `Decision::AskUser`).
- **Stop Script from Popup (`ApprovalGrantScope::AbortScript`) & Universal `ExecutionControlHandle`**: Selecting **"Stop Python Script"** (`ApprovalGrantScope::AbortScript`) in `PermissionApprovalPopup` or invoking `ExecutionControlHandle::{pause, resume, stop}` immediately suspends or terminates `PythonTool`, `ShellTool` (alongside its `/proc/<pid>/statm` child-tree RSS OOM watchdog), and `ListDirTool` recursive `find` traversals (`recursive: bool`, `pattern: Option<String>`, `max_traversal_entries`) across Desktop, Android, iOS, and WASM.

### 4.5 Commands and skills

Specified in full in [`agent/skills_and_commands.md`](agent/skills_and_commands.md). In one paragraph: a
command is a typed value with a core handler, not a prompt macro, because the useful half of the command
vocabulary needs control over history, checkpoints, policy, run state or the scheduler. User-defined
commands and skills share one `.tmpl.md` format with typed frontmatter; `allowed_tools` may only **narrow**
the session policy; skills are loaded by description until invoked; a third-party skill is untrusted content
whose bundled scripts need recorded, hash-bound consent.

Status: `SlashCommand` exists at `crates/flm-agent/src/parsing/commands/mod.rs:6` with **no caller**, while
`ChatApp::execute_slash_command` (`crates/flm-chat/src/commands/slash_commands/mod.rs:89`) re-parses raw strings and
supports a **different set of commands**. That is F11. `SkillLoader`
(`crates/flm-agent/src/prompts/skills/mod.rs:30`) is implemented and tested but likewise uncalled.

### 4.6 Lifecycle hooks

Specified in full in [`agent/hooks.md`](agent/hooks.md). In one paragraph: a closed `HookEvent` enum names
every point at which the orchestrator pauses to ask a question — session start, prompt submit, pre/post tool,
pre/post model, sub-agent start/stop, turn end, pre-compact, notification, session end — and a `HookOutcome`
enum bounds the answer: `Continue`, `Block`, `Modify`, `Ask`, `Inject` or `StopRun`. **There is no `Allow`
variant**, so a hook can never widen a permission the policy layer denied. Hooks come in three kinds
(built-in Rust, prompt templates under `prompts/hooks/`, and consent-gated external commands) and share one
ordering, timeout and fail-loud contract. `/goal` is a built-in `TurnEnd` hook, which is what makes its stop
condition inspectable and its budget enforceable by something other than the model's sense of thrift.

Status: implemented at `crates/flm-agent/src/hooks.rs` (588 lines) and dispatched from
`crates/flm-agent/src/agent_loop/mod.rs:226`, `:235`, `:305`, `:491` — but **not** from
`crates/flm-chat/src/turn/turn_exec/mod.rs`, so hooks do not run on the app or server path. That is F9.

### 4.7 Bidirectional MCP

Specified in full in [`agent/mcp.md`](agent/mcp.md). In one paragraph: the **server** direction exposes this
process's `ToolRegistry` over JSON-RPC 2.0 and is in scope for v1; the **client** direction bridges
third-party MCP tools into the _same_ registry under a `<server_id>__<tool>` namespace, so every bridged
tool inherits `Permission`, approval, taint, timeout and truncation from the one `dispatch` seam (§4.4.1). A
bridged tool's permission is assigned by us — never self-declared by the remote — and defaults to
`Network`; `Dangerous` is not assignable to a bridged tool and `shell` is never served.

Status: `McpServerAdapter::{list_tools, call_tool}` exists (`crates/flm-agent/src/mcp/mod.rs:27`, `:45`) with no
JSON-RPC transport, a stub `PermissionBroker` (`:5-7`), and a `call_tool` that passes `None` for the
conversation scope (`:51`). `McpClientManager::discover_tools` (`:62-64`) **fabricates** its result. That is
F12.

## 5. Many models, many backends

> Local weights are one backend among several. A remote API may have native tool-calling, no reasoning
> channel, a 1 M context and a per-token price; a local model has a reasoning channel, 128 k context, free
> tokens and a hard residency limit. The architecture must express that difference rather than average it.

### 5.1 A conversation is bound to `(BackendId, ModelRef)`

```rust
pub struct ModelRef { pub backend: BackendId, pub model: ModelId }
```

`ModelCatalogue`/`ModelEntry`/`ModelSpec` in `flm-chat/src/catalogue.rs` already enumerate local models;
`BackendsConfig` adds the remote ones. Every branch records the `ModelRef` that produced it, so transcripts
stay attributable and exports stay honest.

> [!CAUTION]
> **Switching model mid-conversation forks a branch.** Recurrent state, KV layout and tokenizer are
> model-specific, so a session cannot transfer. `flm-runtime`'s `GenerateRequest` already carries a
> `config_fingerprint` and `prefix_cache::ConfigFingerprint` exists for exactly this reason: **`SessionId` is
> scoped by `(ConversationId, BranchId, ConfigFingerprint)`**, and a fingerprint change invalidates reuse
> rather than silently reusing foreign state.

### 5.2 `ModelCapabilities` replaces the four booleans

`BackendCaps` today is `{supports_reasoning, supports_tools, max_context_length, execution_path}`. That
cannot express "native tool-calling in OpenAI format", "no logprobs", "vision but not audio", or "no
prefix-cache reuse". Proposed:

```rust
pub struct ModelCapabilities {
    pub tool_calling: ToolCallingSupport,   // Native(ToolWireFormat) | PromptedParser | None
    pub reasoning: ReasoningSupport,        // SeparateChannel | InlineTagged | None
    pub modalities: ModalitySet,            // text, image_in, audio_in, image_out, ...
    pub max_context: TokenCount,
    pub max_output: TokenCount,
    pub constrained_decoding: GrammarSupport,
    pub session_reuse: SessionReuseSupport, // PrefixCache | None (all stateless HTTP APIs)
    pub max_concurrent_runs: NonZeroUsize,
    pub cost: CostModel,                    // Free | PerToken { input, output, currency }
}
```

Capabilities are _declared_ by each backend and _asserted_ by a shared conformance suite in
`flm-testkit`, so "the adapter says it supports grammars" is a claim with a test attached.

### 5.3 Capability gaps are explicit, never silent

When a run needs something the bound model lacks, `AgentProfile::assemble` returns a `CapabilityGap` and the
supervisor takes one of exactly three visible actions:

| Gap                                | Action                                                                                         | Surface                              |
| ---------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------ |
| No native tool-calling             | Fall back to the prompted parser (`flm-agent/src/parsing/parser/mod.rs` already implements it) | Badge: _"tools via prompt"_          |
| No reasoning channel               | Suppress the `ReasoningCard`; do not fabricate one                                             | No card, no placeholder              |
| Context smaller than the branch    | Refuse and offer compaction or a model switch                                                  | Blocking dialog with the token count |
| No image input, attachment present | Refuse before the request is sent                                                              | Inline error on the attachment       |

No gap is papered over. This is the "no silent fallback" rule applied to model heterogeneity.

### 5.4 One template site

`ChatTemplate::render_with_tools` currently has call sites in `flm-serve/src/api/prep.rs` and the runtime
worker, plus tests. Prompt construction becomes the sole responsibility of `flm-agent`, which renders once
per request and hands the backend either rendered text or structured messages, depending on
`ToolCallingSupport`. Byte-stable rendering is already asserted by
`flm-agent/tests/test_agent_session_reuse.rs`, and that test becomes load-bearing: a prompt that is not
byte-stable silently destroys prefix reuse.

### 5.5 Local residency versus remote concurrency

- **Exactly one local model owns the accelerator.** Two local models never decode concurrently — decode is
  memory-bandwidth bound, so concurrency buys no throughput while doubling KV and residency.
- **Residency is `active` plus at most one `parked` model**, and the second is admitted only when the
  memory budget covers both plus live KV and the slot pool. A parked model keeps its weights mapped,
  releases its device allocations, and holds its sessions as snapshots, so resuming it restores state
  instead of re-prefilling. Swaps are visible, cancellable operations — never hidden stalls — and happen
  only at fork/join boundaries. See [`docs/design/multi_model_orchestration.md`](design/multi_model_orchestration.md).
- **Remote backends are limited by their own admission**, expressed as `max_concurrent_runs` plus the
  existing `TenantRegistry`/`Quota` for spend and rate limits. `flm-serve` already has rate limiting and
  admission (`state.rs`, `router.rs`) to mirror.
- Consequence: _mixed_ concurrency is the interesting case — one local run plus several API runs is
  frictionless, while two local models are strictly serial.

### 5.6 Routing is declared, logged, and never silent

```toml
[routing]
default = "local"
title_generation = "local"            # cheap, Bulk priority
long_context_threshold_tokens = 96000 # above this, ask before routing to an API backend
on_local_unavailable = "ask"          # ask | queue | fail — never a silent remote fallback
```

A run's backend is resolved **once, before the turn starts**, recorded on the branch, and shown in the UI.
Automatic mid-turn failover is forbidden: a turn that started locally and quietly finished on a paid API is
both a billing surprise and a privacy incident.

### 5.7 Prompts live in `prompts/`, never in `.rs`

docs/design/engineering_standards.md §13.9 states the rule; this is the mechanism. Every prompt is a `.tmpl.md` file rendered by
[`md-tmpl`](https://crates.io/crates/md-tmpl) (`0.10`, "template engine for `.tmpl.md` prompt files with
typed frontmatter") — the same engine `llm-tool` uses for `description_file`, so tool descriptions and system
prompts share one format, one validator and one test harness.

```markdown
---
name: system.agent
description: Default agent system prompt.
vars:
  model_name: string
  tool_syntax: string
  workspace_root: string
---

You are ferrisLM, running {{model_name}} on this device.
…
```

- **Typed frontmatter, validated at build time.** A missing or mistyped variable is a compile error, never a
  literal `{{model_name}}` shown to a user — the fail-loud rule applied to prompts.
- **Per-model overrides are a path, not a branch**: `prompts/system/agent.tmpl.md` with
  `prompts/system/<family>/agent.tmpl.md` shadowing it, resolved once in `AgentProfile::assemble`.
- **Rendered prompts are hashed into `ConfigFingerprint`** (§6.1). Editing a prompt changes the fingerprint,
  which invalidates cached sessions — without this, a prompt edit would silently reuse a prefix built from
  the old text, violating §16.4.7.
- **Transcript tests assert against template names, not prose**, so wording changes do not break tests while
  structural changes still do.

## 6. Multi-agent and multi-conversation

> **Ensemble & Parallel Split Turns:** For dispatching a single prompt to $K \ge 2$ parallel agents simultaneously with $1\times$ shared prefill, lockstep $M=K$ micro-batch decode, on-disk Jujutsu virtual workspaces (`.jj/scratch/branches/`), 3-way algebraic synthesis (`merge_commit_trees`), and hard-split conversation forking, see [`docs/design/ensemble_parallel_turns.md`](design/ensemble_parallel_turns.md) (`Track L112`).

### 6.1 Identity model

| Entity                | Key              | Lifetime                       | Cardinality                          |
| --------------------- | ---------------- | ------------------------------ | ------------------------------------ |
| Conversation          | `ConversationId` | durable                        | 1..N                                 |
| Branch                | `BranchId`       | durable                        | 1..N per conversation                |
| **Agent run**         | `RunId`          | one agent loop                 | 0..N per branch                      |
| Turn                  | `TurnId`         | one user-to-assistant exchange | 1 per run, or N for multi-step tasks |
| **Inference session** | `SessionId`      | recurrent-state lifetime       | 1 per `(branch, config fingerprint)` |

> [!CAUTION]
> **`SessionId` is derived from `(ConversationId, BranchId, ConfigFingerprint)` — never per turn and never
> per run.** Forced by the extension-only invariant of docs/design/serve.md §16.4.7: the KDA recurrent state is an
> irreversible accumulator, so a session may only ever be _extended_, and a branch is exactly the unit whose
> token history is append-only. Violating this produces a fluent, plausible, silent wrong answer.

Consequences that follow for free:

- `edit_and_branch` and `regenerate` allocate a **new** `SessionId`, seeded from the parent's nearest anchor
  at or before the branch point; if no anchor qualifies, cold prefill. The parent session is never reused.
- Two runs on the **same** branch serialise — they share one recurrent state. Two runs on **different**
  branches are genuinely concurrent. That is the single invariant the scheduler needs, enforced in one place.

### 6.2 Sub-agent swarms

`AgentRun` carries `parent: Option<RunId>`, giving a run tree, exposed to the model as a `spawn_subagent`
tool. A sub-agent gets its own ephemeral branch and therefore its own `SessionId`, inherits a **strictly
narrowed** capability set (a researcher may hold `ReadLocal` + `web_fetch` and can never acquire
`WriteLocal`), and is admitted at a lower priority class. `flm-agent/src/task/` and
`TaskStoreCheckpointSink` are the checkpoint substrate; no new persistence concept is introduced.

Both CLI and app render a swarm as one collapsible card with per-child status and token stream; the header
carries a combined activity pill (`3 agents · 24.8 tok/s`) fed by `StatsFrame`.

### 6.3 Supervisor API

`ChatApp` keeps its name — renaming churns the entire generated FRB surface for no behavioural gain — and
grows a run registry. `active_turns` generalises to `active_runs: HashMap<RunId, RunHandle>`; the existing
sub-50 ms stop path is re-keyed from `TurnId` to `RunId`; its logic is unchanged.

```rust
pub struct RunSpec {
    pub conversation: ConversationId,
    pub branch: BranchId,
    pub model: ModelRef,
    pub priority: RunPriority,
    pub mode: SessionExecutionMode,   // Standard | Anonymous | Yolo
    pub parent: Option<RunId>,
}

impl ChatApp {
    pub async fn start_run(&self, spec: RunSpec, input: UserInput) -> Result<(RunId, TurnStream)>;
    pub async fn stop_run(&self, run: RunId) -> Result<()>;   // <50 ms, partial output preserved
    pub async fn runs(&self) -> Vec<RunSnapshot>;
    pub async fn set_foreground(&self, conversation: Option<ConversationId>);
}
```

### 6.4 The sandbox VFS is Rust, the bridge is not

`flm-chat::vfs::serve_asset()` resolves `flm-sandbox://project-<id>/<path>` against
`<app_data_dir>/workspaces/<project_id>/`, or against volatile RAM buffers in Anonymous mode. Flutter
registers a ~15-line `WKURLSchemeHandler` (iOS/macOS) or `WebViewAssetLoader` (Android) that calls straight
into it. Multi-file HTML/CSS/ES-module apps then work offline on all platforms with no localhost TCP port
and no `file://` null-origin CORS breakage — and the path resolution, which is a security decision, stays in
Rust. See [`docs/app_studio.md`](./app_studio.md) §5.

### 6.5 Sub-agent lifecycle

Specified in full in [`agent/supervision.md`](agent/supervision.md) §2. In one paragraph: spawning is the
easy half. Budgets are enforced by the supervisor and never by the prompt; a child that exhausts one is
`Suspended`, asked about, and never silently killed. The parent receives a typed `ResultContract`, not the
child's transcript. Capability narrowing is monotone and depth is budgeted, because recursive spawning is
how a swarm becomes a fork bomb. A child's approvals route to the parent's `PermissionBroker` carrying
provenance. Children do not outlive their parent unless explicitly detached.

Status: `SpawnSubagentTool` is registered by `AgentProfile::assemble`
(`crates/flm-agent/src/prompts/profile.rs:242`, `:429`) and parentage is tracked by `RunRegistry::children_of`
(`crates/flm-chat/src/turn/run/mod.rs:359`), so spawning and the run tree work. The budget, steering and result
machinery in `crates/flm-agent/src/subagents/supervision.rs` has **no caller outside its own test**. That is F10.

### 6.6 Attach — one API, three renderers

Specified in full in [`agent/supervision.md`](agent/supervision.md) §4. In one paragraph: inspecting a
running agent is a core API that three front-ends render, not a UI feature. `RunView` is the projection;
`attach` / `steer` / `pause` / `cancel` / `grant` are the verbs; `AttachMode::Replay { tail }` exists
because attaching to silence is indistinguishable from a hang. **No front-end may compute run state.**
Steering lands at the next tool boundary, not mid-token, and is recorded in the transcript so the run stays
replayable.

Status: the types exist (`crates/flm-agent/src/subagents/supervision.rs:64`, `:76`, `:116-167`); `RunView` lacks `id`
and `parent`, so it cannot currently identify the run it describes. The CLI subcommands are TODO L35.D.2.

## 7. Smart batching — the concurrency ladder

### 7.1 The constraint, stated honestly

DESIGN.md §1.3, §12 and docs/design/serve.md §16.4 record the standing decision:

> _Continuous batching remains out of scope. Decode here is memory-bound and expert-streamed; the batch
> dimension buys FLOP efficiency we do not need at a residency cost we cannot afford._

That decision is about **general** continuous batching. It does not by itself refute the narrower claim that
batching `B` streams amortises the _dense_ weight read across `B` tokens, nor that concurrent agents sharing
a project prompt select **overlapping expert sets**, so the union `U` of their selections can be materially
smaller than `B * top_k`. Both are plausible, both are measurable, and neither is currently measured.

The ladder therefore separates _what is already built and free_ from _what is a hypothesis with a kernel
bill attached_.

### 7.2 The ladder

| Rung  | Mechanism                                                    | Status                                        | Where the win comes from                                                                                                                                                                                                                             |
| ----- | ------------------------------------------------------------ | --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0** | `Exclusive`                                                  | shipped, current default                      | Baseline: one generation at a time                                                                                                                                                                                                                   |
| **1** | **Tool-gap fill** (§16.4.3)                                  | **wired — see §7.8** (was F2)                 | An 8-step loop with 2 s tools idles the GPU ~16 s. Filling it is near-linear throughput for N agents at **zero** extra residency and **zero** kernel change.                                                                                         |
| **2** | **Deficit round-robin with priority classes**                | `RoundRobin` exists; needs credits + priority | Fairness and perceived latency when two chats genuinely stream at once. Costs expert thrash, bounded by `ResidencyGate`.                                                                                                                             |
| **3** | **Shared prefix, split by state type**                       | needs anchor clone + page sharing             | Sub-agents share system prompt, tool schemas and pinned project files (3–8 k tokens). See §7.4 — the two state types behave differently and conflating them is a correctness bug.                                                                    |
| **4** | **Batched decode with expert-union coalescing** (`B = 2..8`) | **hypothesis; large kernel bill; gated**      | Dense weights read once per layer instead of `B` times; experts selected by several streams fetched once and run through a batched `qgemm` instead of `B` separate `qmv` dispatches; prerouter prefetches the union. See §7.5 for the preconditions. |
| **5** | `ResidencyAffinity`                                          | exists, gated                                 | Co-schedule streams whose expert working sets overlap. A hypothesis until L10.6/L13.6 traces exist; default stays off per docs/design/serve.md §16.4.2.                                                                                              |

**Rung 1 is the whole ballgame for multi-agent today**, and it is now connected end to end (§7.8). What it
still lacks is a throughput measurement proving the win, which is also precondition P8 for rung 4 (§7.5.1).

### 7.3 Priority classes

```rust
pub enum RunPriority { Interactive, Background, Bulk }
```

`Interactive` is the conversation on screen (`set_foreground`); `Background` is other chats and user-started
tasks; `Bulk` is title generation, summarisation, sub-agent fan-out and indexing.

Scheduling is **deficit round-robin over token credits**: each run accrues `credits += weight *
quantum_tokens` per epoch and decodes while `credits > 0`. This yields a testable fairness statement — _a
foreground run receives at least `W/(W+n)` of decode tokens under `n` background runs_ — rather than "it
feels responsive", and it is unit-testable with a mock clock.

> [!IMPORTANT]
> `title_gen` today issues a full generation on every new conversation with `session_id: None`. Under
> multi-agent that is an unclassified run competing with the user's live stream. It must be `Bulk`-classed,
> session-scoped, and routable to a cheap model.

### 7.4 Prefix sharing must respect the state type

| State                   | Structure                                | Sharable across runs?                                                                          |
| ----------------------- | ---------------------------------------- | ---------------------------------------------------------------------------------------------- |
| **MLA latent KV**       | per-token addressable pages              | **Yes** — read-only page sharing with copy-on-write for divergent tails                        |
| **KDA recurrent state** | a single irreversible accumulator (§8.3) | **No** — it cannot be sliced or shared. Fork means cloning the 18 MiB anchor, or re-prefilling |

A "radix prefix cache shared copy-on-write across all agents" is correct for the first row and a silent
correctness bug for the second. The fan-out primitive is therefore: **prefill the shared prefix once, share
the KV pages, clone the recurrent anchor per run.** 18 MiB per sibling is the price, and it is still far
cheaper than re-prefilling 8 k tokens each.

### 7.5 Preconditions for rung 4 (read before starting it)

> [!IMPORTANT]
> [`DESIGN.md`](../DESIGN.md) §1.3 names this subsection as the **only** exception to the standing
> exclusion of continuous batching, and says the exception "may only be scheduled once every precondition
> listed there is met". This list is therefore a gate, not advice. Each item below is phrased so that it can
> be answered **yes** or **no** with an artefact, and rung 4 may not be scheduled while any answer is **no**
> or **unknown**.

Rung 4 is attractive and is **not** cheap.

#### 7.5.1 The gate checklist

| #   | Precondition                                                                                                                                                                                                        | Satisfied when the artefact exists                                                                                                                                                                            | Status today                                                                                                                              |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| P1  | **`DESIGN.md` §1.3 has been amended in a reviewed change** that scopes the exclusion to _general_ continuous batching and links the measurement below.                                                              | A merged diff to `DESIGN.md` §1.3. It must not be smuggled in as a side effect of a kernel change.                                                                                                            | **Met in text** — §1.3 already carries the scoping sentence and defers here; the measurement link is still absent                         |
| P2  | **The expert-cache hit rate $h$ has been measured** on the target host, not assumed.                                                                                                                                | A committed benchmark report naming host, model and $h$. `DESIGN.md` §1.6.2 calls $h$ "the single most important number in this project" and forbids design decisions taken on an unmeasured $h$ (TODO L39.1) | **Not met**                                                                                                                               |
| P3  | **Peak RSS is under the declared ceiling** for the target tier, with the measurement attached.                                                                                                                      | The same report, quoting peak RSS and the ceiling it was measured against                                                                                                                                     | **Not met**                                                                                                                               |
| P4  | **Expert-overlap traces exist** (L10.6 / L13.6) showing the union `U` of `B` streams' expert selections is materially smaller than `B × top_k` on real workloads.                                                   | A trace artefact with a distribution of `U`, not a single figure                                                                                                                                              | **Not met** — this is the same unmeasured overlap hypothesis as docs/design/serve.md §16.4.2, so **L10.6/L13.6 gate rungs 4 and 5 alike** |
| P5  | **Worst-case residency fits.** With `B = 4`, `top_k = 8` the union is at most 32 of 64 slots per layer; the plan must state the slot-pool size it assumes and show 32 fits it.                                      | A number in the `ExecutionPlan` (DESIGN §1.6.4) for the target tier                                                                                                                                           | **Not met**                                                                                                                               |
| P6  | **The kernel programme is costed as a programme, not a file.** A batch dimension must cross `qmv → qgemm`, MLA attention **and** the KDA recurrence — the last is a per-sequence scan and the hardest of the three. | A written breakdown per kernel with a CPU reference and a parity test for each (`AGENTS.md` golden rule 5)                                                                                                    | **Not met**                                                                                                                               |
| P7  | **Per-stream memory growth is bounded and stated.** Each extra stream costs its recurrent state plus its KV. On a 6 GB phone that is the binding constraint, not FLOPs.                                             | A formula for bytes-per-stream, and the `B` it implies per host tier (DESIGN §1.6.3)                                                                                                                          | **Not met**                                                                                                                               |
| P8  | **Rungs 1–3 are measured first.** Rung 4's benefit is only meaningful relative to what scheduling already recovered; see §7.8 for rung 1, which is now wired.                                                       | Throughput figures for rungs 0–3 on the same host, same workload                                                                                                                                              | **Not met**                                                                                                                               |

**Rung 4 is not schedulable today: P2–P8 are all unmet.** Nothing in v1 depends on it
([`DESIGN.md`](../DESIGN.md) §1.3).

#### 7.5.2 On the figures previously quoted here

This subsection used to assert, without a citation: expert streaming has a _0.00 % hit rate_, peak RSS is
_4 203 MB against a 1 126 MB ceiling_, and decode is _~10.4 tok/s_.

- The 0.00 % hit-rate claim also appears at `docs/runtime.md:374` and `docs/design/serve.md:356`, likewise
  without a source. It is consistent across three documents, which makes it repeated, not verified.
- **`4 203 MB`, `1 126 MB` and `10.4 tok/s` appear nowhere else in this repository and carry no
  citation.** `[UNVERIFIED — remove or measure]`. They must be replaced by a figure from a committed
  benchmark report naming the host, or deleted. They are exactly the inputs P2 and P3 demand, so leaving
  them uncited defeats the purpose of the gate.
- No throughput figure may be attributed to a discrete GPU, Apple Silicon or an Android handset from a
  documentation change: those are `[Pending Physical GPU Target]`, `[Pending Apple Silicon]` and
  `[Pending Android Handset]` respectively.

### 7.6 Admission, backpressure and honesty

- `max_concurrent_runs = min(config, pressure_derived, thermal_derived, backend_declared)`.
  `pressure::max_allowed_concurrency` already exists. Mobile default is **2** (one foreground, one
  background) until the §16.4.4 `bf16` tiering parity test lands.
- Over the limit a run is **queued, not rejected**. `queue_pos` already rides on `TokenEvent::Accepted` but
  is dropped at `flm-runtime/src/backend/mod.rs:340`; a `TokenEvent::Queued { pos }` variant lets the UI say
  _"Waiting — 2 ahead"_ instead of showing a dead spinner.
- Returning tool observations are prefilled in interleaved micro-chunks via the existing
  `ChunkedPrefillPolicy`, so a long observation cannot stall other streams.
- Memory pressure demotes Hot -> Warm -> Cold **before** it kills a run, and reports the demotion (§16.4.5).
- iOS background is not a special case: `RunPriority` drops to zero admission, the in-flight token finishes,
  state checkpoints cold, and the run resumes on foreground.

### 7.7 Anonymous mode does not warm the cache

An `Anonymous` run skips history persistence **and** the prefix cache: it neither seeds from nor writes
anchors into `SessionRegistry`. A session that leaves recurrent state keyed to anonymous content behind is
not anonymous. The price is a cold prefill per anonymous turn, and that price is correct.

### 7.8 Tool-gap scheduling is wired — do not re-file it as dead code

> [!IMPORTANT]
> **Two separate audits have reported the `YieldHandler` path as unwired dead code. Both were wrong.** The
> chain below was re-verified by grep for this document. Before filing a defect against it, run the grep at
> the end of this subsection and paste the output into the report.

docs/design/serve.md §16.4.3 calls tool-gap fill "the largest agentic throughput win available to this architecture":
while a tool call is running, the GPU has nothing to do, and a scheduler that knows the gap is coming can
give the slot to another run. The mechanism is a yield notification issued at the moment the turn loop hands
control to a tool.

#### 7.8.1 The chain, hop by hop

| Hop | Location                                        | What it is                                                                                                                                                                     |
| --- | ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | `crates/flm-chat/src/turn/turn_exec/mod.rs:506` | `flm_agent::estimate_expected_idle(&ctx.app.tools, &completed_tool_calls)` (`crates/flm-agent/src/security/hardening/mod.rs:371`)                                              |
| 2   | `crates/flm-chat/src/turn/turn_exec/mod.rs:507` | `ctx.app.backend.create_yield_handler(&session_id)` → `BackendRouter` (`crates/flm-chat/src/backend/mod.rs:85`) → `LocalBackend` (`crates/flm-runtime/src/backend/mod.rs:247`) |
| 3   | `crates/flm-chat/src/turn/turn_exec/mod.rs:508` | `yield_handler.on_yield(flm_agent::Yielded { expected_idle })` + `RunRegistry::update_status(r_id, RunStatus::Yielded { expected_idle_ms })`                                   |

`InferenceBackend::create_yield_handler` defaults to `None` (`crates/flm-agent/src/backend.rs:190`), which `MockBackend` and `RemoteBackend` return because they own no local GPU slot to yield.

#### 7.8.2 How to check it yourself

Verify with `grep -n "create_yield_handler\|estimate_expected_idle" crates/flm-chat/src/turn/turn_exec/mod.rs crates/flm-chat/src/turn/turn_exec/turn_exec_tail.rs crates/flm-chat/src/backend/mod.rs crates/flm-runtime/src/backend/mod.rs`.

#### 7.8.3 What is still missing

Being wired is not being proven. Three gaps, none of which justify re-filing the chain as dead:

1. **No end-to-end test asserts that a second run decodes during the first run's tool gap.**
   `crates/flm-agent/tests/test_agent_loop.rs` exercises the handler in isolation. The integration test is
   `two_runs_interleave_across_a_tool_gap`, and it does not exist.
2. **No throughput measurement.** The win is asserted, not measured — see §7.5.1 P8. Any figure must name
   the host; this documentation change quotes none.
3. **`estimate_expected_idle` returns `Option<Duration>` and `None` is silent.** A tool with no estimate
   yields with no duration hint, and the scheduler cannot distinguish "no gap" from "unknown gap". The
   estimator should return a typed `IdleEstimate { Known(Duration), Unknown }` so the scheduler can choose
   a conservative policy rather than inferring one from `None`.

## 8. The Flutter boundary

Dart **may** contain widget trees, Riverpod providers mirroring Rust state, platform-channel adapters,
formatting and localisation, animation.

Dart **may not** contain allowlist evaluation, path canonicalisation, prompt text, tool schemas,
retry/queue policy, token accounting, or model-selection logic.

Audit items for L28:

1. `_mockPickAttachment` becomes a real platform picker handing **bytes plus declared MIME** to Rust; Rust
   decides acceptance.
2. Approval dialogs _ask_, never _decide_ — every decision round-trips through `PermissionBroker` to
   `Policy`.
3. The web `MockBackendService` follows `flm-testkit` semantics rather than being a hand-written Dart fake
   that drifts from the Rust mock.
4. `ExecutionPath`, `SessionExecutionMode`, `RunPriority` and `ModelRef` are FRB-mirrored types, never
   Dart-side strings.
5. **Dual-Tier SSOT Capability & Command Descriptors (`crates/flm-agent/src/parsing/commands/mod.rs`, `crates/flm-ffi/src/api/caps.rs`)**:
   All slash commands, thinking modes, compaction strategies, session execution modes, and built-in tool descriptors are defined once in Rust (`define_slash_commands!` -> `ALL_*_DESCRIPTORS`), projected into Dart at build time via `scripts/gen_slash_commands.py` (`scripts/check_generated.py` CI gate), and augmented at runtime with `RuntimeSlashCommandDescriptor` (`SlashCommandSource::{Builtin, Skill, McpServer, Provider}`) via `get_slash_command_descriptors_json()` (`L83.H.1–L83.H.3`).

## 9. Non-goals

- **General continuous batching** — DESIGN §1.3 stands. Rung 4 is a narrow, gated, measured exception and
  requires an explicit amendment before it is scheduled.
- **Automatic mid-turn backend failover.** A turn finishes where it started, or it fails visibly.
- **Two resident local models.** One at a time; the swap is explicit.
- **Multi-process agents or an IPC daemon.** One process, N runs. Revisit only if iOS memory limits force it.
- **A separate `flm-session` crate.** `flm-runtime` already is the session layer.
- **Rewriting `ChatApp`.** It grows a run registry; it is not replaced and not renamed.

## 10. Settled questions

| Question                                | Decision                                   | Rationale                                                                                                                  |
| --------------------------------------- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| Does the CLI persist conversations?     | **Yes by default**, `--ephemeral` opts out | Shared history between CLI and app is the point of removing F3; `--ephemeral` maps onto `SessionExecutionMode::Anonymous`. |
| Rename `ChatApp` to `AgentHost`?        | **No**                                     | Churns the whole generated FRB surface for zero behavioural gain.                                                          |
| Sub-agent capability inheritance        | **Strictly narrowing**                     | Costs some flexibility, buys a security argument that fits in one sentence.                                                |
| Anonymous mode and the prefix cache     | **Bypasses it** (§7.7)                     | A warm state keyed to anonymous content is not anonymous.                                                                  |
| Default `max_concurrent_runs` on mobile | **2**                                      | One foreground, one background, until §16.4.4 tiering parity is proven.                                                    |
| Where do API keys live?                 | **By reference only** (§3)                 | `agent.toml` stays diffable and shareable; secrets stay in the platform keystore.                                          |
| Model switch mid-conversation           | **Forks a branch** (§5.1)                  | Session state is model-specific; the fingerprint change invalidates reuse rather than corrupting it.                       |

## 11. Shared Usability, Bookmarking, Salience Compaction & Headless Execution

All interactive and autonomous usability state machines live in the Rust core (`flm-agent` and `flm-chat`) so that Flutter (`app/`), CLI (`flm chat` / `flm agent`), and headless CI runners share 100% of their business logic:

- **Draft-Preserving Prompt History (`PromptHistoryState`)**: Arrow-Up (`↑`) recalls previous prompts while saving the unsubmitted draft; Arrow-Down (`↓`) traverses forward and restores the exact draft when returning to the live input slot.
- **Agent Bookmarking (`BookmarkStore` & `#[llm_tool]` tools)**: Built-in `bookmark_add`, `bookmark_remove`, and `bookmark_list` tools (plus `/bookmark` command) allow the agent and user to pin critical file ranges, root-cause findings, constraints, and tool outputs.
- **Salience-Preserving Context Compaction (`ContextPlanner`)**: Both automatic budget compaction and explicit `/compact` preserve active bookmarks (`<preserved_bookmarks>`), initial/important user prompts (`<preserved_user_prompts>`), and the last $K$ conversational turns, emitting rich `ContextCompactedEvent` payloads displayed in both UI (`CompactionCard`) and CLI banners.
- **Human Prompt Anchoring & Long Trajectory Grouping (`trajectory_view`)**: `ConversationTree` indexes human prompt anchors (`↑ Last Prompt` quick-jump pill & visual badges) and aggregates long sequences of tool executions ($> 3$ steps) into collapsible `TrajectoryStepGroup` summaries while surfacing failed or bookmarked steps.
- **Headless Autonomous Execution (`flm agent --prompt`)**: Runs multi-turn agent loops non-interactively with `--jsonl` streaming, automatic bookmark-preserving compaction, and deterministic exit codes.

Full specification: [`docs/agent/usability_and_compaction.md`](agent/usability_and_compaction.md).

## 12. Subagent Orchestration, Interactive `ask_question` Broker, & Cross-Platform Remote Transport

Full specification: [`docs/agent/supervision.md`](agent/supervision.md) and [`docs/agent/handoff_mobile_intents_and_python_runtime.md`](agent/handoff_mobile_intents_and_python_runtime.md).

### 12.1 First-Class Subagent Identity, Prompting, and `report_to_parent`

When a parent invokes `spawn_subagent`, `SubagentSupervisor` injects `prompts/system/subagent_identity.tmpl.md` (`subagent_id`, `role`, `parent_run_id`, narrowed permissions), requires completion via `#[llm_tool] report_to_parent(status, summary, key_findings, modified_files, artifacts)`, and enforces hierarchical `CancellationToken` (`stop_run(subagent_id)` cancels only the child; `stop_run(parent_id)` cascades in $O(1)$).

### 12.2 Interactive User Question Broker (`#[llm_tool] ask_question`)

`ask_question(question, options, allow_multiple, context_why)` suspends the turn on a `oneshot::Receiver<UserQuestionAnswer>` in `UserQuestionBroker` and emits `ChatEvent::UserQuestionRequested` (rendered as `ComposerActionDeck` in Flutter and an interactive selector in CLI), waking the future on `ChatApp::submit_question_answer`.

### 12.3 Cross-Platform Remote & Hybrid Model Transport (`HttpClientTransport`)

`RemoteHttpBackend` abstracts HTTP/SSE streaming across `ReqwestTransport` (native TLS + HTTP/2) and `BrowserFetchTransport` (`wasm32` `fetch()` + `ReadableStreamDefaultReader`), allowing local and remote/cloud tiers (`ActiveTierRoster`, [`docs/design/multi_model_orchestration.md`](design/multi_model_orchestration.md) §12) to interoperate within the same conversation tree.

## 13. Cross-Platform Workspace Access, First-Party `crates/flm-box` POSIX Engine, & Safety Guardrails

### 13.1 First-Party `crates/flm-box` (`BoxVfs` + `BoxEnv`)

Upstream `armybox` v0.5.0 fails to compile on Darwin, iOS, and `wasm32` due to Linux-only `libc` syscalls (`__errno_location`, `SYS_getdents64`) and direct OS file-descriptor calls. **`crates/flm-box`** provides 22 pure-Rust POSIX applets (`grep`, `sed`, `awk`, `find`, `patch`, `diff`, `sh`, etc.) over the virtual `BoxVfs` seam (`OsBoxVfs` on Desktop/Android SAF, `IosSecurityScopedVfs` on iOS with zero `fork()`, and `BrowserLocalDirVfs` on Web over `FileSystemDirectoryHandle` + OPFS), paired with `crates/flm-vcs` ([`docs/agent/jj_workspace_vcs.md`](agent/jj_workspace_vcs.md)) and `HostDeviceBridge` ([`docs/agent/mobile_and_system_tools.md`](agent/mobile_and_system_tools.md)).

### 13.2 Multi-Tier Command Safety Policy (`CommandSafetyPolicy`) & Interactive Approval Cards

Every command and path mutation passes through `CommandSafetyPolicy`: (1) canonical path sandboxing inside `AllowedWorkspaceRoots`, and (2) 3-tier governance (`AutoAllow` for read-only inspection, `AskUserApproval` via `CommandApprovalCard` for workspace mutations/network, and `HardDeny` for destructive patterns).

## 14. Mid-Trajectory Model Switching, Heterogeneous Subagent Tiering, & Strongly-Typed `md-tmpl` Prompting

### 14.1 Mid-Trajectory Dynamic Model Switching (`switch_conversation_model`)

Every `TrajectoryStep` records `(model_id, backend_id)`. Calling `switch_conversation_model(new_model_id)` formats history through `new_model_id`'s `ChatTemplate`, probes `RadixKvCache` for the longest cached prefix, and prefills only the uncached suffix delta.

### 14.2 Heterogeneous Subagent Model Tiering (`SubagentModelTier`)

`#[llm_tool] spawn_subagent` accepts `model_tier: SubagentModelTier` (`Default`, `Compact`, `Reasoning`, `LocalHeavy`, `Remote`, `Custom(String)` in `crates/flm-agent/src/tools/spawn_subagent.rs`), resolved via `SubagentModelTier::route_for_ram_budget` -> `ResolvedModelId` under the wave-homogeneity and fork/join rules of [`docs/design/multi_model_orchestration.md`](design/multi_model_orchestration.md) (`L113.E.2`).

### 14.3 100% Strongly-Typed `md-tmpl` Prompt Architecture

All prompts under `crates/flm-agent/prompts/` compile via `md_tmpl::include_template!` in `crates/flm-agent/src/prompts/mod.rs` and `crates/flm-agent/src/prompts/tool_prompts/mod.rs`. Generated modules are re-exported verbatim (`pub use raw_templates::{..}`); hand-written `Params` wrapper structs and redundant `types:` struct aliases are forbidden (`L113.E.3`, enforced by `crates/flm-agent/tests/test_tool_prompt_conciseness.rs`).

## 15. Ideal Deterministic Trajectory Replay & Differential Regression Suite (`flm replay`)

`flm replay <trajectory> --backend <cpu|vulkan|wgpu> --mode <deterministic|differential|ab-benchmark>` replays recorded `fast_rands` seeds and mock tool outputs for bit-exact CI regression testing (`deterministic`) or cross-model/prompt evaluation (`differential`).

## 16. First-Class MediaWiki Action API Tool (`#[llm_tool] wikipedia`), Command-Line & Agent `wget`, & Root `./prompts/` Architecture

### 16.1 First-Class Wikipedia Tool (`#[llm_tool] wikipedia` — Native & Browser JavaScript CORS Compliant)

Queries `https://{lang}.wikipedia.org/w/api.php` (`format=json&formatversion=2&origin=*` for zero-proxy browser CORS compliance) with context-budgeted operations (`search`, `summary`, `outline`, `section` in `prompts/tools/wikipedia.tmpl.md`).

### 16.2 First-Class RESTful HTTP Tool (`#[llm_tool] http_request`) & Shell `wget`/`curl` Applets

`#[llm_tool] http_request` (`prompts/tools/http_request.tmpl.md`) and `flm-box` `wget`/`curl` applets share `HttpClientTransport` and `CommandSafetyPolicy` SSRF guards across native and browser targets.

### 16.3 Canonical `./prompts/` Directory Invariant (`scripts/check_no_inline_prompts.py`)

Per `docs/design/engineering_standards.md` §13.9, zero prompt or tool description strings may be hardcoded in `crates/**/*.rs`; all `.tmpl.md` files live under `./prompts/` (enforced by `scripts/check_no_inline_prompts.py --strict`).

## 17. Asynchronous Tool Execution (`PendingAsync`), Auto-Backgrounding, & Reactive Agent Inbox (`AgentInbox`)

Full specification: [`docs/design/async_task_lifecycle.md`](design/async_task_lifecycle.md).

### 17.1 Dual-Mode Tool Outcome (`ToolCallOutcome`) & Auto-Backgrounding Promotion

Tools return `ToolCallOutcome::{Completed, PendingAsync}` via explicit `run_async: true` or automatic timeout promotion (`async_upgrade_threshold_ms = 2,500 ms`), allowing the turn to continue or park (`StepControl::Park`) without blocking GPU threads.

### 17.2 Event-Driven Reactive Wakeup (`AgentInbox` & `AgentInboxMessage`)

Completion events (`AsyncToolCompleted`, `TimerFired`, `SubagentReported`, `UserFollowUpMessage`) push into the crash-safe `AgentInbox` (`crates/flm-agent/src/inbox/mod.rs`) and wake parked runs immediately without polling; controlled via `#[llm_tool] manage_tasks`.

## 18. Deferred Scheduling (`#[llm_tool] schedule`), Native OS Reminders, & Optimal Tool Naming Taxonomy

### 18.1 Timer & Cron Scheduling (`TimerWheelService` & `prompts/tools/schedule.tmpl.md`)

`#[llm_tool] schedule` supports `OneShot` and `Recurring` (5-field POSIX cron) timers with `TimerCancelCondition` (`Never`, `OnAnyInboxMessage`, `OnTaskCompleted`), SQLite/IndexedDB persistence, and native OS notification bridges.

### 18.2 Canonical Tool Naming Taxonomy for On-Device 8B/35B Models

Tools in `crates/flm-agent/prompts/tools/*.tmpl.md` use orthogonal names: `run_command`, `read_file`, `write_file`, `edit_file`, `list_dir`, `search_files`, `http_request`, `wikipedia`, `browser`, `schedule`, `manage_tasks`, `spawn_subagent`, `send_message`, `report_to_parent`, `introspect_*`, and `ask_question`.

### 18.3 Inter-Agent Message Queues (`AgentMailboxHub`), Cross-Trajectory Introspection, & Universal `#[llm_tool]` Output Budget Guard (`ToolOutputBudgetGuard`)

Specified in [`docs/agent/mailbox_and_introspection.md`](./agent/mailbox_and_introspection.md) (`crates/flm-agent/src/inbox/mailbox/mod.rs`): `AgentMailboxHub` inter-agent routing, `introspect_*` tools, and `ToolOutputBudgetGuard` (`DEFAULT_TOOL_OUTPUT_CAP_BYTES = 12 KiB`).

## 19. Zero-Data-Loss Durable Execution (`DurableOrchestrator`) & Cross-Platform Crate Modularization

Specified in [`docs/agent/durable_orchestration.md`](./agent/durable_orchestration.md) (`crates/flm-agent/src/storage/durable/mod.rs`): two-phase commit inbox/outbox, idempotency-classified task recovery, 16-token generation checkpoints, durable timers, and cross-platform storage seams.
