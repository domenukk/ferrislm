# Model Context Protocol (MCP) — server, client, namespacing and approval

> Part of the [agent core](../agent_core.md) specification (§4.7). Companions:
> [lifecycle hooks](hooks.md), [commands and skills](skills_and_commands.md),
> [sub-agent supervision](supervision.md).

This file was three lines (`# Bidirectional MCP Server, Client, Security & Studio UI` / `See AGENT_CORE.`)
and `agent_core.md` §4.7 pointed back at it, so MCP had no specification anywhere. It does now.

---

## 1. Status, stated before anything else

Each row is what a grep of the tree returns today (re-verified **2026-09-21**), not an intention.

| Part                       | Status                        | Evidence                                                                                                                                                                                                                                                                                         |
| -------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `McpServerAdapter` type    | **Implemented**               | `crates/flm-agent/src/mcp/server.rs` — holds a `ToolRegistry`; `authorize` consults `ToolRegistry::check_permission`                                                                                                                                                                             |
| Server `tools/list`        | **Implemented**               | `McpServerAdapter::list_tool_specs` / `list_tools` map `ToolRegistry` definitions to `inputSchema`                                                                                                                                                                                               |
| Server `tools/call`        | **Implemented, policy-gated** | `McpServerAdapter::call_tool` → `authorize` (`Decision::Deny` / `AskUser` → `ToolError::PermissionDenied`) → `registry.dispatch(&tool_name, &arguments, None)` (`mcp/server.rs`); conversation scope is still `None` (§5.3)                                                                      |
| JSON-RPC 2.0 client engine | **Implemented**               | `mcp/transport/jsonrpc.rs` (typed frames, `MCP_PROTOCOL_VERSION`), `mcp/transport/framing.rs` (`JsonRpcClient`: NDJSON, id demux, timeouts, server `ping`) — `crates/flm-agent/tests/test_mcp_jsonrpc_framing.rs`                                                                                |
| Stdio transport            | **Implemented**               | `mcp/transport/stdio.rs` `StdioMcpTransport` (spawn, `restart`, `McpError::ServerExited`) — `crates/flm-agent/tests/test_mcp_stdio_e2e.rs`, `crates/flm-cli/tests/test_mcp_client_e2e.rs` (dogfoods `flm mcp serve`)                                                                             |
| Streamable HTTP transport  | **Implemented**               | `crates/flm-chat/src/app/mcp_http_transport.rs` `HttpMcpTransport` (POST, JSON or SSE reply, `mcp-session-id`, bearer `auth_token`, https or loopback only); token resolved via `SecretRef` in `build_mcp_transport` (`agent_subsystems.rs`) — `crates/flm-chat/tests/test_mcp_bridged_tools.rs` |
| `McpClientManager`         | **Implemented**               | `mcp/manager.rs`: `connect_transport`, `server_statuses` (`McpServerState`), `register_into_tool_registry` (`mcp__{server}__{tool}`), `shutdown_all`; `discover_tools` → `McpError::ServerNotConnected` on miss                                                                                  |
| `PermissionBroker` (MCP)   | **Removed**                   | No unit-struct broker remains; the gate is `ToolRegistry::check_permission` in `mcp/server.rs` and `Policy` in `ToolRegistry::dispatch` for bridged tools                                                                                                                                        |
| Consent (SHA-256, §5.2)    | **Implemented**               | `mcp/consent.rs` (`ConsentStore`, `compute_mcp_tool_sha256`, `verify_consent`); enforced for write-capable tools in `mcp/tool.rs` `McpRegisteredTool::execute` against the live `tools/list` schema                                                                                              |
| Production call sites      | **Wired**                     | `ChatApp::open` → `connect_configured_mcp_servers` (`crates/flm-chat/src/app/agent_subsystems.rs`, `app.rs`); `flm mcp servers\|tools\|call\|doctor` (`crates/flm-cli/src/cmd/mcp/client/mod.rs`); `AgentProfile::assemble` (`crates/flm-agent/src/prompts/profile.rs`)                          |

> [!NOTE]
> **Resolved 2026-09-21 (`L84.B.1`–`L84.B.3`):** `McpClientManager` is now wired end-to-end across
> `ChatApp::open` (`connect_configured_mcp_servers` in `crates/flm-chat/src/app/agent_subsystems.rs`),
> headless `flm agent` (`crates/flm-cli/src/cmd/agent/mod.rs` opens a `ChatApp` and calls `reload_mcp_servers`;
> `AgentProfile::assemble` in `crates/flm-agent/src/prompts/profile.rs` builds the manager from `[mcp]`), and
> `flm mcp servers|tools|call|doctor` (`crates/flm-cli/src/cmd/mcp/client/mod.rs`). Enabled servers connect
> over `StdioMcpTransport` (`mcp/transport/stdio.rs`) or `HttpMcpTransport` (`mcp_http_transport.rs`),
> discover tools via JSON-RPC 2.0 `tools/list`, and register bridged `mcp__{server}__{tool}` entries
> into the `ToolRegistry` under `Policy` and SHA-256 `ConsentStore` checks.

> [!NOTE]
> **Resolved 2026-09-21:** `McpClientManager::discover_tools` previously fabricated a synthetic
> `"<server_id>__dummy_tool"` result. It now returns `Err(McpError::ServerNotConnected)` for an unregistered
> server and parses real JSON-RPC 2.0 `tools/list` payloads, with a unit test in `mcp/mod.rs` asserting that no
> discovered tool name ever contains `dummy_tool`.

> [!CAUTION]
> **`McpServerAdapter::call_tool` passes `None` as the conversation scope** (`crates/flm-agent/src/mcp/server.rs`, `registry.dispatch(&tool_name, &arguments, None)`).
> `ToolRegistry::dispatch`'s third argument is the conversation the call is attributed to; `None` means
> conversation-scoped grants and taint cannot be evaluated for an MCP-originated call. §5.3 specifies the
> fix and §7 names the exploit test that must fail without it. Still open; tracked in **L79.A.1**.

**Scope decision for v1:** the **server** direction (exposing ferrisLM's own tools to an external MCP
client) is in scope for v1 and is the smaller job, because the registry already produces the schema.
The **client** direction (consuming third-party MCP servers) is specified here in full but is **gated
behind the client-side approval model of §5** and is not required for the v1 definition of done in
`DESIGN.md` §1.4. Nothing else in this repository depends on the client direction.

---

## 2. Terminology, fixed once

| Term             | Meaning here                                                                       |
| ---------------- | ---------------------------------------------------------------------------------- |
| **MCP server**   | A process exposing tools. ferrisLM acts as one via `McpServerAdapter`.             |
| **MCP client**   | A process consuming tools. ferrisLM acts as one via `McpClientManager`.            |
| **Native tool**  | A tool declared in `crates/flm-agent/src/tools/` and registered in `ToolRegistry`. |
| **Bridged tool** | A third-party MCP tool projected into the same `ToolRegistry` (§4.3).              |

Both directions are in one crate because they share one type: the `ToolDefinition` that
`ToolRegistry::llm_definitions()` already produces (`crates/flm-agent/src/mcp/mod.rs:29`).

---

## 3. Server direction — ferrisLM as an MCP server

### 3.1 Transport

[Specified] Two transports, one framing:

| Transport      | Selector                                                      | Use                                                                                 |
| -------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| **stdio**      | `flm mcp serve --stdio`                                       | Editors and desktop clients that spawn a child                                      |
| **HTTP + SSE** | `flm mcp serve --listen <addr>` or `POST /mcp` on `flm serve` | Remote and local HTTP clients; mounted directly on `crates/flm-serve/src/router.rs` |

Framing is JSON-RPC 2.0 in both cases. The HTTP transport is mounted by `flm-serve` (`POST /mcp` on `crates/flm-serve/src/router.rs`, already rate-limited under `is_mcp_route` in `crates/flm-serve/src/middleware/ratelimit.rs`), not by `flm-agent`: `flm-agent` must not contain transport (the layer contract, [`agent_core.md`](../agent_core.md) §2). `McpServerAdapter` (`crates/flm-agent/src/mcp/server.rs`) exposes method dispatch over parsed JSON-RPC 2.0 frames (`initialize`, `"tools/list"`, `"tools/call"`, `ping`), while `flm-serve` enforces:

1. **`McpServerExposureScope` (`[mcp].server_exposure_scope` in `crates/flm-config/src/mcp/mod.rs`)**: Rejects requests with `403 Forbidden` when scope is `Disabled`, requires a Unix domain socket peer when `UnixSocketOnly`, requires a loopback socket address (`127.0.0.1` / `::1`) when `LoopbackOnly`, and permits LAN/remote interfaces only when `General`.
2. **Bearer Token Authentication (`[mcp].server_auth_token`)**: Requires constant-time `Authorization: Bearer <token>` verification whenever `server_auth_token` is configured (and unconditionally when `server_exposure_scope == General`).
3. **Explicit Conversation Scope (`mcp-session-id` $\to$ `Some(conv_id)`)**: Maps the client's `mcp-session-id` header (or allocates an isolated `mcp_session_<id>` scope) and passes `Some(&session_conv_id)` into `McpServerAdapter::call_tool` $\to$ `ToolRegistry::dispatch` so conversation-scoped taint and grants are enforced per MCP session.

### 3.2 Method surface

[Specified] v1 implements exactly four methods. An unknown method returns JSON-RPC error `-32601`; it is
never ignored.

| Method       | Maps to                                                                                 |
| ------------ | --------------------------------------------------------------------------------------- |
| `initialize` | Capability handshake: protocol version, server name, `tools: { listChanged: true }`     |
| `tools/list` | `McpServerAdapter::list_tools` (`crates/flm-agent/src/mcp/mod.rs:27`) — already correct |
| `tools/call` | `McpServerAdapter::call_tool` (`crates/flm-agent/src/mcp/mod.rs:45`) — see §3.3         |
| `ping`       | Liveness; no agent state is touched                                                     |

Resources, prompts and sampling are **rejected** in v1 (`-32601`), because each would be a second path
into the agent that bypasses `ToolRegistry::dispatch`, and a second dispatch path is a second place a
permission check can be forgotten ([`agent_core.md`](../agent_core.md) §4.4.1).

### 3.3 The server is not a permission bypass

[Specified] An external MCP client is an **untrusted caller**, exactly like the model. Four rules:

1. **Every `tools/call` goes through `ToolRegistry::dispatch`.** That is already true
   (`crates/flm-agent/src/mcp/mod.rs:51`) and must stay true; it is what keeps `Permission`, timeouts and
   output truncation in the path.
2. **The adapter is constructed with an explicit `Policy`, never a default.** A `Policy` that
   auto-approves `WriteLocal` because it was assembled for the interactive desktop app is the wrong policy
   for a socket. `McpServerAdapter::new` takes the registry and a broker today
   (`crates/flm-agent/src/mcp/mod.rs:21`); it must take an `McpServePolicy` that is a **narrowing** of the
   session policy.
3. **`Permission::Dangerous` is never reachable over MCP.** `shell` is excluded from the served tool set
   regardless of configuration. There is no approval UI on the far end of a socket, and a remembered
   grant from the interactive session must not leak into it.
4. **The conversation scope is explicit.** §5.3.

### 3.4 `tools/list` is a stable contract

[Specified] The emitted shape is `{"name", "description", "inputSchema"}`
(`crates/flm-agent/src/mcp/mod.rs:32-36`). `description` is a rendered prompt template, not a literal
([`agent_core.md`](../agent_core.md) §5.7), so the served description changes when the template changes.
A golden test pins the emitted JSON for one representative tool, mirroring the `llm-tool` conformance test
already required by [`agent_core.md`](../agent_core.md) §4.4.

---

## 4. Client direction — consuming third-party MCP servers

### 4.1 Server lifecycle

[Specified] A configured server is a typed entry, not a command string parsed at use:

```rust
// crates/flm-config/src/schema/mod.rs — new section, deny_unknown_fields like the rest
pub struct McpServerConfig {
    pub id: McpServerId,              // newtype, validated: ^[a-z][a-z0-9_]{0,31}$
    pub transport: McpTransport,      // Stdio { command, args, env_refs } | Http { url, auth_ref }
    pub enabled: bool,                // default false — a configured server is not an enabled server
    pub startup_timeout: Duration,    // default 10 s
    pub call_timeout: Duration,       // default 30 s, capped by the tool timeout budget
    pub trust: McpTrust,              // Untrusted (default) | ProjectApproved { consent_sha256 }
}
```

State machine, owned by `McpClientManager`:

```mermaid
stateDiagram-v2
    [*] --> Configured
    Configured --> Starting: enabled and consent recorded
    Configured --> Refused: enabled without consent
    Starting --> Handshaking: process or socket up
    Starting --> Failed: startup_timeout or spawn error
    Handshaking --> Ready: initialize succeeded
    Handshaking --> Failed: protocol mismatch
    Ready --> Degraded: a call timed out
    Degraded --> Ready: a later call succeeded
    Degraded --> Failed: consecutive_failures > MCP_MAX_CONSECUTIVE_FAILURES
    Failed --> [*]
    Ready --> [*]: shutdown
```

`Failed` is **visible**: the run surfaces "MCP server `<id>` is unavailable — N tools withdrawn" and the
bridged tools leave the registry. Silently serving a stale tool list from a dead server is the failure this
state machine exists to prevent.

### 4.2 Discovery

[Specified] On `Ready`, the client calls `tools/list` and converts each entry into the same
`ToolDefinition` shape the macro produces for native tools. Conversion **can fail**, and failure is per
tool, not per server:

| Condition                                             | Result                                                          |
| ----------------------------------------------------- | --------------------------------------------------------------- |
| `inputSchema` uses a keyword outside the §6.1 set     | That tool is skipped; the reason is logged and shown in `/mcp`  |
| Name fails `^[a-z][a-z0-9_]{0,63}$` after namespacing | Skipped — `ToolName` validates at construction                  |
| Duplicate name after namespacing                      | Server rejected entirely; a namespace collision is a config bug |

The supported JSON Schema keyword set is the same one constrained decoding supports
([`agent.md`](../agent.md) §6.1). A bridged tool whose schema cannot be compiled into a grammar cannot be
constrained, and an unconstrainable tool on a model with `ToolCallingSupport::PromptedParser` is a tool the
model cannot reliably call.

### 4.3 Namespacing

[Specified] A bridged tool's registry name is `<server_id>__<remote_name>` — double underscore, because
single underscore is legal inside both halves and would be ambiguous. The existing stub already uses this
form (`crates/flm-agent/src/mcp/mod.rs:63`), which is the one correct thing about it.

Three consequences:

- The combined name must still satisfy `TOOL_NAME_PATTERN`, so `server_id` is capped at 31 characters and
  the remote name at 30.
- A bridged tool **may not shadow a native tool.** `ToolRegistry::register_or_replace` currently replaces
  (`crates/flm-agent/src/registry.rs:142`); the bridge must use a non-replacing `register_new` and treat a
  collision as a startup error.
- The namespace is visible to the model. The tool-spec block ([`agent.md`](../agent.md) §4.4) shows
  `github__create_issue`, so the model — and the transcript reader — can see where a tool came from.

### 4.4 Failure and timeout semantics

[Specified] Mapped onto the existing error taxonomy ([`agent.md`](../agent.md) §7.6), so an MCP failure is
indistinguishable to the model from any other tool failure and it recovers the same way:

| MCP condition                          | `ToolError`                                               | `retryable` |
| -------------------------------------- | --------------------------------------------------------- | ----------- |
| Server not `Ready`                     | `TOOL_ERR_UNAVAILABLE`                                    | yes         |
| `call_timeout` exceeded                | `TOOL_ERR_TIMEOUT`                                        | yes         |
| JSON-RPC error `-32602` invalid params | `TOOL_ERR_INVALID_ARGS`                                   | yes         |
| JSON-RPC error `-32601` unknown method | `TOOL_ERR_UNKNOWN_TOOL`                                   | no          |
| Result exceeds `TOOL_RESULT_MAX_BYTES` | `TOOL_ERR_TOO_LARGE` after truncation at a UTF-8 boundary | yes         |
| Transport closed mid-call              | `TOOL_ERR_UNAVAILABLE`                                    | yes         |

The call timeout is enforced **by us**, not by the server, and the future is aborted on drop, so a
cancelled turn cannot leave an MCP call outstanding (`AGENTS.md` golden rule 4).

---

## 5. The approval model for MCP-provided tools

### 5.1 A bridged tool has no trustworthy self-declared permission

[Specified] A native tool's `Permission` is a compile-time fact
(`fn permission(&self) -> Permission`, [`agent.md`](../agent.md) §7.1). A remote server's declaration is
untrusted input. Therefore:

**A bridged tool's permission is assigned by us, from configuration, and defaults to the most restrictive
class that still permits execution.** In the absence of an explicit `[mcp.servers.<id>.permissions]`
mapping, every bridged tool is `Permission::Network` — it crosses a process boundary by construction —
and `Permission::Dangerous` is **not assignable** to a bridged tool at all.

This mirrors the decision already made for unknown tools in the native path, where an unresolvable name is
classified `Permission::Dangerous` at `crates/flm-chat/src/turn/turn_exec/mod.rs:539`.

### 5.2 Consent is per server, recorded, and hashed

[Specified] Enabling a server is a consent event with the same shape the skill loader already uses
(`crates/flm-agent/src/prompts/skills/mod.rs:10-17`, `ConsentRecord`): the user is shown the server id, the transport,
the resolved command line or URL, and the tool list; approval records a SHA-256 of
`(command, args, tool name set)`. If any of those change, consent is **revoked** and re-requested. A
server that silently grows a `delete_repository` tool after approval is the attack this closes.

Anonymous mode (`SessionExecutionMode::Anonymous`) disables MCP clients entirely, matching the rule that
keeps checkpoints, skill state and prefix-cache anchors off disk
([`agent_core.md`](../agent_core.md) §7.7).

### 5.3 Taint and conversation scope

[Specified] Two required changes, both currently absent:

1. **`call_tool` must carry the conversation.** The signature becomes
   `call_tool(&self, name: &str, arguments: Value, conversation: Option<&ConversationId>)` and forwards
   it to `dispatch`, replacing the hard-coded `None` at `crates/flm-agent/src/mcp/mod.rs:51`. Without it,
   `Policy::decide_with_taint` (`crates/flm-agent/src/security/policy/security_policy/policy_tail.rs:383`) cannot consult conversation grants.
2. **MCP output is tainted.** A bridged tool's result is third-party content and carries
   `Provenance::External`, exactly like a fetched web page. The existing rule applies unchanged: a
   `Network`-tainted turn requires a **fresh** approval before a `WriteLocal` or `Dangerous` call, even if
   the class was remembered ([`agent.md`](../agent.md) §7.4). `crates/flm-agent/tests/test_l30_security.rs:50`
   (`test_external_mcp_taint`) is the existing test for the taint tag; the escalation half is not yet
   covered (§7).

### 5.4 Implemented Server & Client Ergonomics (`L129.A.1`)

- **Exposure Scope & Optional Auth Token (`[mcp].server_exposure_scope`, `[mcp].server_auth_token`)**:
  - `McpServerExposureScope` (`disabled`, `unix_socket_only`, `loopback_only` [default], `general`) differentiates where FerrisLM's built-in tools are served via MCP:
    - `disabled`: Disables `POST /mcp` and `flm mcp serve`.
    - `unix_socket_only`: Allows only local stdio (`flm mcp serve`) and Unix Domain Socket (`TransportSource::UnixDomainSocket`) connections; rejects TCP HTTP requests with JSON-RPC `-32003`.
    - `loopback_only`: Allows stdio, Unix Domain Sockets, and loopback TCP (`127.0.0.1` / `::1`); rejects LAN/remote TCP IPs with JSON-RPC `-32003`.
    - `general`: Allows LAN / external HTTP clients when the embedded server binds to `0.0.0.0`.
  - `McpConfig::server_auth_token` (`Option<String>`) configures an optional dedicated MCP token verified in constant time (`McpConfig::verify_server_auth_token`) via `Authorization: Bearer <token>`, `X-Mcp-Token: <token>`, or JSON-RPC `_meta.authToken` (rejects missing/invalid tokens with `-32001`).
  - Hot-reloadable via `ConfigPatch::McpServerExposureScope` (`mcp_server_exposure_scope`), `ConfigPatch::McpServerAuthToken` (`mcp_server_auth_token`), and `flm mcp exposure --scope <...> [--auth-token <...>]`.
- **Built-in Tool Exposure (`McpServerAdapter`)**: `McpServerAdapter` carries an explicit `ConversationId` (`with_conversation_id`), filters out `Permission::Dangerous` (`shell`) in `list_tool_specs()`, and denies `Permission::Dangerous` in `authorize()`. Exposed across `flm mcp serve` (stdio), `UniversalPeerNode` (`POST /mcp`), and the Flutter app's `EmbeddedServer` (`POST /mcp`).
- **CLI & Flutter UI Server Management, Connection Probing & Tool Inspector**:
  - Users can add or remove MCP servers (including optional `auth_token` and per-tool `tool_overrides`) via `flm mcp add`, `flm mcp remove`, `+ Add MCP Server`, or `Paste mcp.json`.
  - Users can probe live connectivity (`initialize` + `tools/list` RTT and protocol version) and expand any server's discovered tools (`mcp__<server>__<tool>`) in `McpServersConfigCard` (`Check` / `Check All Connections`, per-tool enable/disable switches, and the `Schema & Test` modal inspector that views full `inputSchema` JSON and executes test `tools/call` requests).

---

## 6. MCP tools live in the same registry as native tools

[Specified] There is exactly one `ToolRegistry` in the process
([`agent_core.md`](../agent_core.md) §4.4.1). A bridged tool is registered into it as an
`Arc<dyn Tool>` whose `invoke` performs the JSON-RPC round-trip. Consequences, all of which fall out for
free and none of which may be re-implemented in the bridge:

- `Policy` / `PermissionBroker` approval applies (§5.1).
- Per-call timeout, output truncation and `TOOL_RESULT_MAX_BYTES` apply.
- Loop detection ([`agent.md`](../agent.md) §8.2) counts bridged calls.
- `MAX_TOOL_CALLS_PER_TURN` and `MAX_PARALLEL_TOOL_CALLS` bound them.
- The `/tools` and `/mcp` slash commands read one list
  ([`skills_and_commands.md`](skills_and_commands.md) §3).
- `check_no_manual_tool_schemas.py` still passes, because the bridge produces a `ToolDefinition`, not a
  hand-written schema.

The one thing the bridge adds is a **withdrawal path**: when a server leaves `Ready`, its tools are
removed from the registry and the tool-spec block is re-rendered. Because the rendered prompt is hashed
into `ConfigFingerprint` ([`agent_core.md`](../agent_core.md) §5.7), withdrawal invalidates the cached
prefix rather than silently reusing a prefix that advertised tools that no longer exist.

---

## 7. What must be tested

Tests that exist today:

| Test                                                                       | Proves                                    |
| -------------------------------------------------------------------------- | ----------------------------------------- |
| `crates/flm-agent/tests/test_l30_security.rs:50` `test_external_mcp_taint` | MCP-sourced content is tagged as external |

Tests that do not exist and must, each written so that it **fails when the protection is removed**:

| #   | Test                                                     | Removing what makes it fail                                     |
| --- | -------------------------------------------------------- | --------------------------------------------------------------- |
| 1   | `mcp_served_tools_exclude_dangerous`                     | §3.3 rule 3 — `shell` appears in `tools/list`                   |
| 2   | `mcp_call_tool_carries_conversation_scope`               | §5.3 rule 1 — reverting to `None` at `mcp.rs:51`                |
| 3   | `mcp_bridged_tool_cannot_shadow_native_tool`             | §4.3 — swapping `register_new` back to `register_or_replace`    |
| 4   | `mcp_bridged_result_taint_blocks_remembered_write`       | §5.3 rule 2 — the fresh-approval rule for a tainted turn        |
| 5   | `mcp_consent_revoked_on_tool_set_change`                 | §5.2 — the SHA-256 consent binding                              |
| 6   | `mcp_dead_server_withdraws_tools_and_invalidates_prefix` | §6 — withdrawal, and the fingerprint change                     |
| 7   | `mcp_unknown_method_returns_32601`                       | §3.2 — an ignored method silently succeeding                    |
| 8   | `mcp_anonymous_mode_disables_clients`                    | §5.2 — anonymous-mode bypass                                    |
| 9   | `mcp_client_discover_tools_is_not_fabricated`            | The §1 stub — asserts `discover_tools` against a fixture server |

Test 9 is the one that closes the `__dummy_tool` defect: it cannot pass while the function returns a
constant.

---

## 8. Open questions

| #   | Question                                                                                                                            | Blocks                                                |
| --- | ----------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| M1  | Does `llm-tool-mcp` ([`agent_core.md`](../agent_core.md) §4.4) already provide §3.1–§3.2, making the hand-rolled adapter deletable? | Whether §3 is written or adopted                      |
| M2  | Is stdio MCP reachable on mobile at all, given process-spawn restrictions?                                                          | Whether §4.1 `Stdio` is `cfg`-gated like `tool-shell` |
| M3  | Do we serve MCP from the same listener as the OpenAI shim, or a separate port with separate auth?                                   | `flm-serve` routing and the §3.3 rule-2 policy        |
