# Sub-agent supervision — lifecycle, `RunBudget`, attach and steer

> Part of the [agent core](../agent_core.md) specification (§6.5, §6.6). Companions:
> [lifecycle hooks](hooks.md), [commands and skills](skills_and_commands.md), [MCP](mcp.md).

---

## 1. Status, stated before anything else

There are **two** supervision implementations in the tree and they do not know about each other. Any
implementer must read this table before writing a line. Re-verified **2026-09-21**.

| Concern                  | `flm-agent` implementation                                                          | `flm-chat` implementation                                        |
| ------------------------ | ----------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Handle type              | `RunHandle` at `crates/flm-agent/src/subagents/supervision.rs:94`                   | `RunHandle` at `crates/flm-chat/src/turn/run/mod.rs:240`         |
| State enum               | `RunState` at `crates/flm-agent/src/subagents/supervision.rs:49`                    | `RunStatus` at `crates/flm-chat/src/turn/run/mod.rs:94`          |
| Registry                 | none                                                                                | `RunRegistry` at `crates/flm-chat/src/turn/run/mod.rs:290`       |
| Async?                   | no — every method is synchronous and mutates in place                               | yes — `tokio::sync::RwLock`, `async fn register/get_snapshot`    |
| Cancellation             | `cancel(&mut self)` sets a field (`supervision.rs:137`)                             | `cancel(&mut self)` fires a `oneshot::Sender` (`run.rs:279`)     |
| Budget                   | `RunBudget { max_tokens, max_tool_calls, max_wall_clock_ms }` (`supervision.rs:18`) | none on the handle                                               |
| Steering                 | `steer` / `check_notes_and_isolation` (`supervision.rs:125`, `:163`)                | none                                                             |
| Reached from a real loop | **no** — budget/steer/attach types have no non-test caller (2026-09-21)             | **yes** — `crates/flm-chat/src/turn/turn_exec/mod.rs` updates it |

> [!IMPORTANT]
> **The enforcement half of `flm_agent::supervision` is still not wired.** `SubagentSpec` and
> `ResultContract` gained their first non-test consumer when `crates/flm-chat/src/commands/simplify.rs` landed
> (Track `L78.E.2`), but `simplify` is itself unreachable from `ChatApp::execute_slash_command`, and the
> types that actually _bound_ a run remain unused outside tests:
>
> ```text
> $ rg -n "RunBudget|SuspendReason|grant_budget|AttachMode|RunState" crates/ -g '!**/tests/**' -l
> crates/flm-agent/src/lib.rs          # re-export only
> crates/flm-agent/src/subagents/supervision.rs  # the definitions
> ```
>
> So no real run — parent or subagent — is bounded by `RunBudget`, can enter
> `RunState::Suspended(SuspendReason::BudgetExhausted)`, or can be resumed with `grant_budget`. This is the
> same shape of defect as F1/F2/F5 in [`agent_core.md`](../agent_core.md) §1: built, tested in isolation,
> never connected. It is not dead code to delete — it is the budget and steering model `flm-chat` lacks.
> §3 specifies the merge; the work is **L79.B.2** in [`TODO.md`](../../TODO.md).

What **is** connected: `SpawnSubagentTool` (`crates/flm-agent/src/tools/spawn_subagent.rs:55`), registered
by `AgentProfile::assemble` at `crates/flm-agent/src/prompts/profile.rs:242` via `try_register_spawn_subagent`
(`:429`), and `RunRegistry` with `children_of` (`crates/flm-chat/src/turn/run/mod.rs:359`) giving a real run tree.
So spawning works and parentage is tracked; **budgets, steering, attach and result contracts are not on
that path.**

---

## 2. Spawning is the easy half

A `spawn_subagent` tool is twenty lines. Everything that makes swarms usable is supervision, and it belongs
in the core so that the CLI, the app and the server behave identically.

[Specified] The target shape, reconciling the two implementations of §1:

```rust
// crates/flm-agent/src/subagents/supervision.rs
pub struct SubagentSpec {
    pub role: AgentRole,
    pub task: String,
    pub capabilities: CapabilitySet,
    pub budget: RunBudget,
    pub inputs: Vec<ArtifactRef>,
    pub result: ResultContract,
}
pub struct RunBudget { pub tokens: u32, pub wall_clock: Duration, pub tool_calls: u32, pub depth: u8 }
pub enum RunState { Pending, Running, AwaitingApproval, Suspended(SuspendCause), Done, Failed(RunError),
                    Cancelled }
```

Today's `SubagentSpec` is `{ name: String, instructions: String, capabilities: Vec<String> }`
(`crates/flm-agent/src/subagents/supervision.rs:7-14`) — three strings where the target has four typed fields. The
`Vec<String>` capability list in particular cannot express the narrowing invariant of rule 3 below,
because a string set has no ordering; `CapabilitySet` must be a type with a `⊆` relation.

Today's `RunBudget` (`crates/flm-agent/src/subagents/supervision.rs:18-25`) has `max_tokens`, `max_tool_calls` and
`max_wall_clock_ms` but **no `depth`**, which is the field rule 3 needs to bound recursion.

### 2.1 Five rules, each because its absence is a known failure mode

1. **Budgets are enforced by the supervisor, never by the prompt.** "Please be brief" is not a budget. On
   exhaustion the child enters `Suspended(BudgetExhausted)` and asks the user for more — it is never killed
   silently, and its partial work is never discarded. [Implemented in isolation]
   `RunHandle::exhaust_budget` (`crates/flm-agent/src/subagents/supervision.rs:158`) and `grant_budget` (`:142`),
   which resumes a `Suspended(BudgetExhausted)` run on top-up (`:152-154`). Not called by any loop.
2. **The parent receives a typed result, not a transcript, with a mandatory artifact handoff.** `ResultContract`
   (`crates/flm-agent/src/subagents/supervision.rs:29-36`: `summary`, `citations`, `artifacts`) yields a summary,
   non-empty artifact references, and a cost record; the child's raw messages stay in the child's branch. Splicing a
   child's full transcript into the parent is the fastest known way to destroy a context window.
   - **Mandatory Subagent Artifact Termination Invariant:** A subagent **cannot conclude without notifying the parent with at least one concrete artifact** (e.g. diff patch, verification report, test receipt, golden snapshot, or created asset). An attempt to conclude without calling `report_to_parent` or with an empty `artifacts` list is rejected by `ReportToParentTool` (`ToolError::InvalidArgs`) and bounced back to the subagent loop.
   - **Optimal Subagent Identity Prompt Contract (`prompts/system/subagent_identity.tmpl.md`):** Must be ultra-concise (< 150 tokens, caveman style, zero conversational filler, zero Rust type jargon), stating subagent ID, role, `worker_model` (the resolved model identifier, rendered verbatim), parent run ID, forbidden destructive git commands (`reset`, `clean`, `restore`, `checkout --`, `merge/rebase --abort`, `commit`, `push`), scratch file discipline (`/tmp/flm-scratch/`), and the mandatory artifact termination requirement.
   - **Optimal `report_to_parent` Tool Contract (`prompts/tools/report_to_parent.tmpl.md`):** `status` (`completed`, `failed`, `cancelled_by_user`), `summary`, and `artifacts` (non-empty list) are strictly required; `key_findings` and `modified_files` are typed lists. Called exactly once as the final action.
   - **Structured Parent Notification Event:** Formatted by `AgentInbox` / `prompt_zones.rs` into structured XML containing `<summary>`, `<artifacts>`, `<findings>`, and `<modified_files>` tags, guaranteeing the parent agent receives full visibility of generated artifacts without context bloating.
3. **Capability narrowing is monotone.** A child's `CapabilitySet` is a subset of its parent's, enforced at
   `AgentProfile::assemble`, so a researcher cannot spawn a writer. Depth and fan-out are budgeted
   (`depth`, plus the admission limits of [`agent_core.md`](../agent_core.md) §7.6) because recursive
   spawning is how a swarm becomes a fork bomb. [Partially implemented]
   `SpawnSubagentTool::new` takes the parent policy and permissions
   (`crates/flm-agent/src/tools/spawn_subagent.rs:73`); `depth` does not exist as a budget field.
4. **Approvals from a child route to the parent's `PermissionBroker`, carrying provenance.** The prompt
   says _"`researcher · sub-agent 2` wants to read `~/notes`"_. A permission dialog that cannot say who is
   asking is not a security control. [Specified]
5. **Children do not outlive their parent** unless explicitly _detached_ into a background run — which is a
   deliberate user action with its own entry in the run list. On process restart, `TaskStore` checkpoints
   let a detached run resume; anything else is reaped, loudly, with a note in the conversation.
   [Specified] — `crates/flm-agent/src/task/` is the checkpoint substrate
   ([`agent_core.md`](../agent_core.md) §6.2); no reaper exists.

---

## 3. The merge: one supervision model

[Specified] This is the work an implementer must do. It is a contract change, not a rewrite.

### 3.1 What moves where

| Type                         | From                                        | To                         | Why                                                                     |
| ---------------------------- | ------------------------------------------- | -------------------------- | ----------------------------------------------------------------------- |
| `RunBudget`, `SuspendReason` | `flm-agent/src/subagents/supervision.rs`    | stays                      | Budget is agent semantics, not chat semantics                           |
| `ResultContract`, `UserNote` | `flm-agent/src/subagents/supervision.rs`    | stays                      | Same                                                                    |
| `AttachMode`, `RunView`      | `flm-agent/src/subagents/supervision.rs`    | stays                      | Same                                                                    |
| `RunState`                   | `flm-agent/src/subagents/supervision.rs:49` | **deleted**                | `flm_chat::RunStatus` (`run.rs:94`) is the one already driven by a loop |
| `RunHandle` (agent)          | `flm-agent/src/subagents/supervision.rs:94` | **deleted**                | Its fields move onto `flm_chat::run::RunHandle`                         |
| `budget`, `notes` fields     | agent `RunHandle`                           | `flm_chat::run::RunHandle` | The chat handle already owns the cancel channel and the registry entry  |

`flm_chat::RunStatus` must gain the two variants the agent enum has and it lacks —
`Suspended(SuspendReason)` and `Completed(ResultContract)` — so the merge loses nothing. It already has
`Yielded { expected_idle_ms }` (`crates/flm-chat/src/turn/turn_exec/mod.rs:521`), which the agent enum lacks.

### 3.2 The API other crates call

[Specified] After the merge, `flm-cli`, `flm-ffi` and `flm-serve` call **only** these, on `ChatApp`:

```rust
impl ChatApp {
    pub async fn runs(&self) -> RunTree;                                   // whole forest, one RunView per node
    pub async fn attach(&self, run: RunId, mode: AttachMode)
        -> Result<impl Stream<Item = RunEvent>, ChatError>;                // Replay { tail } then Live
    pub async fn steer(&self, run: RunId, note: UserNote) -> Result<(), ChatError>;
    pub async fn pause(&self, run: RunId)  -> Result<(), ChatError>;
    pub async fn cancel(&self, run: RunId) -> Result<(), ChatError>;       // this child only
    pub async fn grant(&self, run: RunId, extra: RunBudget) -> Result<(), ChatError>;
}
```

`RunRegistry::list_snapshots` (`crates/flm-chat/src/turn/run/mod.rs:328`) and `children_of` (`:359`) already supply
the tree; `runs()` is a projection over them. **No front-end may compute run state**; it renders `RunView`
and calls the methods above.

### 3.3 Enforcement points

[Specified] Budgets are checked at **tool boundaries**, not per token, because that is where the loop
already stops:

| Budget       | Checked at                                              | On breach                                                 |
| ------------ | ------------------------------------------------------- | --------------------------------------------------------- |
| `tokens`     | each `TokenEvent` accounted into `RunSnapshot` metrics  | `Suspended(BudgetExhausted)` at the next boundary         |
| `tool_calls` | before dispatch in the turn loop                        | `Suspended(BudgetExhausted)`; the pending call is not run |
| `wall_clock` | the same boundary, against the run's start timestamp    | `Suspended(BudgetExhausted)`                              |
| `depth`      | inside `SpawnSubagentTool::execute`, before registering | `ToolError::PermissionDenied`, naming the depth cap       |

`RunRegistry::update_metrics` (`crates/flm-chat/src/turn/run/mod.rs:421`) is the existing accounting seam.

---

## 4. Attach — one API, three renderers

Inspecting a running agent is not a UI feature; it is a core API that three front-ends render.

```rust
pub struct RunView { pub id: RunId, pub parent: Option<RunId>, pub role: AgentRole, pub state: RunState,
                     pub current_tool: Option<ToolName>, pub spent: RunSpend, pub budget: RunBudget,
                     pub changes: FileChangeSummary, pub last_event_at: Timestamp }
```

Today's `RunView` is `{ state, budget_remaining, queued_notes }`
(`crates/flm-agent/src/subagents/supervision.rs:76-83`) — it cannot identify which run it describes, which is why it
is unusable from a front-end. Adding `id` and `parent` is the minimum to make it renderable.

`AttachMode::Replay { tail }` (`crates/flm-agent/src/subagents/supervision.rs:66-69`) exists so that attaching to a
run in progress shows the last _n_ events immediately and then streams — attaching to silence is
indistinguishable from a hang. `AttachMode::LiveOnly` (`:71`) is the other variant.

- **Flutter** renders the tree as collapsible run cards and a live child view
  ([`app_studio.md`](../app_studio.md) §14). [Specified]
- **CLI/TUI** gets `flm runs`, `flm attach <run>`, `flm steer <run> -m …`, `flm cancel <run>`,
  `flm grant <run> --tokens N`. Attach is a full-screen follow view with a status line, `Tab` to cycle
  children, `Ctrl+R` for the raw transcript, and `Ctrl+D` to detach without stopping the run — detaching a
  terminal must never kill the agent. [Specified — the subcommands are TODO L35.D.2]
- **Server** exposes the same stream over SSE for remote inspection, subject to the docs/design/serve.md §16.9 tenant
  scoping. [Specified]

Steering is delivered at the next tool boundary, not mid-token, and is recorded in the child's transcript
as a `UserNote` part so the run remains replayable.
`RunHandle::check_notes_and_isolation` (`crates/flm-agent/src/subagents/supervision.rs:163`) is the drain point; it
is currently called by nothing but its test.

---

## 5. What the user sees

[Specified] Parity across surfaces is a test, not an aspiration
(`crates/flm-chat/tests/test_cli_app_parity.rs` is the existing harness).

| Event                        | CLI                                                          | Flutter                                  |
| ---------------------------- | ------------------------------------------------------------ | ---------------------------------------- |
| Child spawned                | one line: `↳ researcher · sub-agent 2 · started`             | a new collapsed run card                 |
| Child budget exhausted       | a prompt: `grant 2000 more tokens? [y/N]`                    | a modal with the spend breakdown         |
| Child asks for approval      | the parent's approval prompt, prefixed with the child's role | the Security Approval Card, same prefix  |
| Child finished               | the `ResultContract` summary, not the transcript             | the card collapses to its summary        |
| Child failed                 | the `RunError`, and the partial work is retained             | an error chip with a "view partial" link |
| Parent exits with live child | `2 runs still active — detach or cancel? [d/C]`              | a blocking sheet with the same choice    |

The swarm header carries a combined activity pill (`3 agents · N tok/s`) fed by `StatsFrame`
([`agent_core.md`](../agent_core.md) §6.2). **The tok/s figure is whatever the runtime measures on the
host**; no figure for it is quoted in this repository's docs, because this host has no GPU and any number
would be invented.

---

## 6. What must be tested

Tests that exist today:

| Test                                                                               | Proves                                                           |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `crates/flm-agent/tests/test_subagent_supervision.rs`                              | Handle-level pause/cancel/grant/finish transitions, in isolation |
| `crates/flm-agent/tests/test_agent_spawn_anchor.rs:6` `test_spawn_subagent_anchor` | A spawned child gets its own session anchor                      |
| `crates/flm-chat/tests/test_chat_app.rs:380` `test_chat_app_stop_cancellation`     | The cancel path preserves partial output                         |

Tests that do not exist and must:

| #   | Test                                              | Removing what makes it fail                                               |
| --- | ------------------------------------------------- | ------------------------------------------------------------------------- |
| S1  | `child_capability_set_is_subset_of_parent`        | §2.1 rule 3 — a child acquiring `WriteLocal` from a `ReadLocal` parent    |
| S2  | `spawn_depth_cap_refuses_recursive_fanout`        | The `depth` budget — a fork bomb completes instead of erroring            |
| S3  | `child_approval_carries_parent_provenance`        | §2.1 rule 4 — the dialog cannot name the asker                            |
| S4  | `child_result_is_contract_not_transcript`         | §2.1 rule 2 — the child's messages appear in the parent's rendered prompt |
| S5  | `budget_exhaustion_suspends_and_preserves_work`   | §2.1 rule 1 — the child is killed and partial work lost                   |
| S6  | `steer_note_lands_at_tool_boundary_not_mid_token` | §4 — a note spliced mid-generation                                        |
| S7  | `detached_child_survives_parent_exit`             | §2.1 rule 5 — detach silently reaping the child                           |
| S8  | `orphan_child_is_reaped_loudly_on_restart`        | §2.1 rule 5 — a silent orphan                                             |
| S9  | `cli_and_app_render_the_same_run_tree`            | §5 parity — one surface computing state locally                           |
