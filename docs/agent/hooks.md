# Lifecycle hooks

> Part of the [agent core](../agent_core.md) specification (§4.6). Companions:
> [commands and skills](skills_and_commands.md), [sub-agent supervision](supervision.md), [MCP](mcp.md).

## Status, stated before anything else

`crates/flm-agent/src/hooks.rs` is 631 lines and most of this document is implemented. Re-verified
**2026-09-21**. Three divergences matter to an implementer.

| Element                        | Status              | Evidence                                                                                         |
| ------------------------------ | ------------------- | ------------------------------------------------------------------------------------------------ |
| `HookEvent` (12 variants)      | **Implemented**     | `crates/flm-agent/src/hooks.rs:9-34` — all twelve of §2 are present                              |
| `HookOutcome`                  | **Implemented, +1** | `crates/flm-agent/src/hooks.rs:59-90` — has an extra `Error { message }` variant                 |
| `HookHandler` trait            | **Implemented**     | `crates/flm-agent/src/hooks.rs:108`                                                              |
| `PromptHookEvaluator`          | **Implemented**     | `crates/flm-agent/src/hooks.rs:130`; `PromptHook` at `:314`                                      |
| `CommandHookSpec`              | **Implemented**     | `crates/flm-agent/src/hooks.rs:351`, `impl HookHandler` at `:366`                                |
| `HookEngine` ordering          | **Implemented**     | `crates/flm-agent/src/hooks.rs:174-177`; `HookSource` ordering enum at `:96`                     |
| `GoalSpec` / `GoalTurnEndHook` | **Implemented**     | `crates/flm-agent/src/hooks.rs:478`, `:499`; `GoalCriterion` at `:469`                           |
| `on_error` policy              | **Implemented**     | `HookErrorPolicy` imported from `flm_config::hooks` (`crates/flm-agent/src/hooks.rs:5`)          |
| Reachable from `AgentLoop`     | **Yes**             | `crates/flm-agent/src/agent_loop/mod.rs` — `SessionStart` at `:288`, `:423`; `TurnEnd` at `:681` |
| Reachable from `ChatApp`       | **No**              | `rg -n "HookRegistry\|HookEvent" crates/flm-chat/src` returns nothing (2026-09-21)               |

> [!IMPORTANT]
> **Hooks do not run in the app or server path.** `flm-chat` executes turns in
> `crates/flm-chat/src/turn/turn_exec/mod.rs`, which never constructs a `HookEngine`; only `flm-agent`'s own
> `AgentLoop` does. So `/goal`, `PreToolUse` blocking and `PreCompact` are available to the `flm-agent`
> loop and to nothing the user can reach through `ChatApp`. This is the two-loops defect recorded as F3 in
> [`agent_core.md`](../agent_core.md) §1, in its second form: not two tool registries, but two turn loops.
>
> Concretely, `crates/flm-chat/src/turn/turn_exec/mod.rs` and `crates/flm-chat/src/turn/turn_tool_dispatch/mod.rs` — the turn
> loop behind `ChatApp`, `flm chat`, `flm agent` and the Flutter app — never call `HookRegistry::dispatch`,
> so `PreToolUse` cannot block or rewrite a tool call there and `PostToolUse` / `TurnEnd` never fire.
> Remediation is tracked as **L79.B.1** in [`TODO.md`](../../TODO.md).

Two contract divergences to fix before relying on §3:

1. **`HookOutcome::Error { message }`** (`crates/flm-agent/src/hooks.rs:87-90`) is not in this document's
   closed set. It is reachable and it is not obviously distinct from `Block` plus an `on_error` policy. It
   must either be documented as a seventh outcome with a stated ordering rank (§4) or removed in favour of
   returning `Result<HookOutcome, HookError>`, which is what "failure is loud" (§4) actually means.
2. **`Modify { updated_payload: String }`** (`crates/flm-agent/src/hooks.rs:71-75`) carries a `String`, not
   a typed `HookPayload`. §3 claims `Modify`
   is "type-preserving and re-validated"; a `String` payload cannot be type-preserving, and nothing in the
   module re-runs argument validation on it. Until that is a typed enum, the guarantee in §3 is
   **[Specified], not implemented**, and the exploit test in §9 will fail.

Likewise, `HookEvent`'s variants are **payload-free** in the implementation
(`crates/flm-agent/src/hooks.rs:10-33`: `SessionStart`, `UserPromptSubmit`, … with no fields), whereas the
table in §2 gives each a payload. The payloads are the design intent; read §2's bracketed fields as
[Specified] until the enum carries them.

## 1. Why hooks exist

`/goal` is the motivating case. "Keep working until the goal is achieved" is not a prompt — a prompt asks the
model to please keep going, and the model stops when it feels finished. What `/goal` needs is a **decision
point the orchestrator owns**: when a turn ends, something outside the model evaluates whether the goal is
met and either lets the run finish or starts another turn with a reason.

That decision point is a hook. Once it exists, a family of features that would each otherwise grow a bespoke
callback collapse onto one seam: formatting after an edit, blocking a dangerous command, injecting project
context at session start, compacting before the window fills, notifying the user when a long run needs
attention, and every user-supplied `PostToolUse` script that comparable agents expose.

## 2. `HookEvent` — a closed set of decision points

The set is an enum, not a registry of string names (`AGENTS.md` §7): an open set of event names is how hook
systems become undebuggable.

| Variant                                                      | Fires                                          | Typical use                                       |
| ------------------------------------------------------------ | ---------------------------------------------- | ------------------------------------------------- |
| `SessionStart { session: SessionId, source: SessionSource }` | a conversation or branch begins                | inject project context, select a persona          |
| `UserPromptSubmit { text: TaintedText }`                     | before the user's text enters the transcript   | expand macros, attach files, reject an empty goal |
| `PreModelRequest { request: &ModelRequest }`                 | assembled request, before the engine sees it   | last-chance budget checks                         |
| `PostModelResponse { response: &ModelResponse }`             | after a response, before tool dispatch         | detect refusal or repeat loops                    |
| `PreToolUse { call: &ToolCall, permission: Permission }`     | after the policy check, before execution       | block, rewrite an argument, force an approval     |
| `PostToolUse { call: &ToolCall, result: &ToolResult }`       | after execution, before the result is recorded | run a formatter, truncate noise, tag provenance   |
| `SubagentStart { spec: &SubagentSpec }`                      | a child run is about to start                  | tighten the child budget, deny a capability       |
| `SubagentStop { id: RunId, outcome: RunOutcome }`            | a child finished                               | summarise into the parent, decide on a respawn    |
| `TurnEnd { turn: TurnSummary }`                              | a final answer with no tool calls outstanding  | **`/goal` lives here**: continue or stop          |
| `PreCompact { pressure: ContextPressure }`                   | the window is about to be compacted            | pin the goal statement, choose survivors          |
| `Notification { kind: NotificationKind }`                    | the run wants attention                        | desktop notification, phone push                  |
| `SessionEnd { reason: SessionEndReason }`                    | run finished, cancelled or failed              | flush artefacts, write a summary                  |

`RunId`, `SessionId`, `Permission`, `TaintedText`, `SubagentSpec` and `RunOutcome` are the agent core's
existing types. Hooks introduce no parallel vocabulary.

## 3. `HookOutcome` — what a hook may do

```rust
pub enum HookOutcome {
    /// Nothing to say; the next hook runs, then the pipeline continues.
    Continue,
    /// Refuse the pending action. The reason reaches both the user and the model.
    Block { reason: BlockReason },
    /// Replace the pending payload with an edited one — same type, validated again.
    Modify { replacement: HookPayload },
    /// Escalate to the user, with the richer approval outcomes of the command spec.
    Ask { prompt: ApprovalPrompt },
    /// Append content to the next model request, charged to the run budget.
    Inject { content: TaintedText, placement: InjectionPoint },
    /// End the run. `/goal` returns this when criteria are met or the budget is spent.
    StopRun { reason: StopReason },
}
```

Three properties are deliberate:

- **A hook cannot widen anything.** There is no `Allow` variant. A hook may refuse, edit, ask or stop, but it
  can never turn a denied tool call into a permitted one — otherwise a user-authored hook, which is untrusted
  content, becomes a privilege-escalation primitive.
- **`Modify` is type-preserving and re-validated.** A modified call goes back through argument validation and
  the permission broker, so an edit cannot smuggle in a different tool.
- **`Inject` is taint-preserving and budgeted.** Injected content carries the hook's provenance and spends
  tokens from the same `RunBudget` as everything else, so a chatty hook shortens the run it means to help
  instead of silently inflating its cost.

## 4. Ordering, composition and failure

Hooks on one event run in a **deterministic order** — `(priority, source, id)`, with first-party before
project before user. Determinism is not a nicety: replaying a transcript must reproduce the same decisions,
or the transcript is not evidence.

- The **first `Block` or `StopRun` wins** and short-circuits the remaining hooks for that event.
- **`Modify` composes in order**, each hook seeing the previous output; the result is validated once more.
- **`Ask` outranks `Inject`**: if any hook wants the user, the user is asked before anything is injected.
- All-`Continue` is the common case and must cost nothing measurable.

**Failure is loud, and the policy is per hook.** `on_error` is typed: `FailTurn` (the default for first-party
hooks), `Ask`, or `Skip` — and `Skip` requires an explicit opt-in, because a silently skipped safety hook is
indistinguishable from a working one. Timeouts are per hook with a total per-event budget; exceeding either
is an error, never a silent skip. A hook that repeatedly times out is disabled for the session **and the user
is told** — the configuration layer's fail-loud rule (§3), applied to control flow.

## 5. Three kinds of hook, one seam

| Kind         | Declared as                                                        | Trust                                  | Use                                                   |
| ------------ | ------------------------------------------------------------------ | -------------------------------------- | ----------------------------------------------------- |
| **Built-in** | `impl Hook` in `flm-agent`                                         | trusted                                | `/goal`, compaction, approval escalation              |
| **Prompt**   | `prompts/hooks/<name>.tmpl.md`, rendered and sent to a cheap model | trusted template, **untrusted output** | "has the goal been met?", "is this diff destructive?" |
| **Command**  | an external program named in configuration                         | untrusted, opt-in, consent-gated       | formatters, linters, project policy                   |

Prompt hooks are why `prompts/hooks/` exists in the prompt tree (docs/design/engineering_standards.md §13.9): a hook that asks a model a
question is still a prompt, and prompt text never lives in a `.rs` file.

Command hooks inherit the skill-execution rules verbatim: explicit consent before the first run, recorded
with a hash of the command; execution in the same sandbox and under the same `Policy` as tools; no network
unless granted; output captured, truncated and **tainted**; a per-hook timeout. Anonymous mode disables
command hooks entirely, matching the rule that keeps checkpoints and skill state off disk.

## 6. Configuration

Typed entries in `agent.toml`, resolved per scope (global → project → session). A later scope may add hooks
and disable its own, but may never loosen a first-party hook's `on_error`:

```toml
[[hooks]]
event    = "PostToolUse"
matcher  = { tool = "fs_write", path_glob = "**/*.rs" }
kind     = { command = "just fmt-file {path}" }
timeout  = "10s"
on_error = "Ask"
```

`matcher` is typed per event — tool name, path glob, permission level, sub-agent role — not a regex over a
rendered string. Every field is validated at load: an unknown event, an unparsable matcher or a missing
command **fails the load loudly** instead of quietly registering nothing, which is the single most common way
hook systems become impossible to debug.

Because hook configuration changes behaviour, the resolved hook set is hashed into `ConfigFingerprint`
(§16.4.7) alongside prompts; otherwise a hook edit silently reuses a prefix computed without it.

## 7. `/goal`, done properly

`/goal` is a built-in `TurnEnd` hook plus a typed spec:

```rust
pub struct GoalSpec {
    pub statement: TaintedText,        // what the user asked for, verbatim
    pub criteria: Vec<GoalCriterion>,  // command exit code, file predicate, or model judgement
    pub budget: RunBudget,             // turns, tokens, wall clock, spend
    pub verification: Option<Command>, // the run's own definition of "done"
}
```

At each `TurnEnd` the hook evaluates criteria in order, cheap deterministic ones first (does the test command
exit zero?) and model judgement last, rendered from `prompts/hooks/goal_judge.tmpl.md`
(`build_goal_judge_prompt` in `crates/flm-chat/src/turn/goal_loop.rs`). It returns
`StopRun` when the criteria are met, when the budget is exhausted, or when the same failure repeats past a
threshold; otherwise `Inject { content: <why we are continuing>, placement: NextUserTurn }`.

What makes this different from asking the model to persist:

- **The stop condition is inspectable** — the UI shows criteria, budget consumed and the last evaluation, so
  a user can see _why_ the agent is still going.
- **The budget is enforced by the orchestrator**, not by the model's sense of thrift.
- **Every evaluation is in the transcript**, with the template name and the criterion that fired, so a goal
  run can be replayed and argued with afterwards.

## 8. Hooks are visible in the product

A hook that blocks a tool, asks a question or stops a run is a user-visible event, not a log line. The run
detail view (app design §14.3) lists hook decisions inline with the steps — which hook, which event, what it
returned, how long it took — and a blocked tool call names the hook that blocked it. The CLI prints the same
information; parity is a test, not an aspiration.

## 9. What must be tested

Tests that exist today, in `crates/flm-agent/tests/test_hooks.rs`:

| Property                                            | Test                                                   |
| --------------------------------------------------- | ------------------------------------------------------ |
| **Ordering**, and the first `Block` short-circuits  | `test_ordering_and_short_circuit` (`test_hooks.rs:40`) |
| **`Modify` composes in order**                      | `test_sequential_modify_chaining` (`test_hooks.rs:70`) |
| **No widening** — no `Allow` variant is expressible | `test_no_widening_invariant` (`test_hooks.rs:115`)     |
| **`/goal`** terminates                              | `test_goal_termination` (`test_hooks.rs:121`)          |
| **Timeout** disables a hook for the session         | `test_timeout_auto_disable` (`test_hooks.rs:176`)      |
| **Command hooks**                                   | `test_command_hook_spec` (`test_hooks.rs:230`)         |
| **Configuration resolution**                        | `test_resolve_hooks` (`test_hooks.rs:270`)             |

Tests that do not exist and must, each written so that it **fails when the protection is removed**:

| #   | Test                                                | Removing what makes it fail                                                          |
| --- | --------------------------------------------------- | ------------------------------------------------------------------------------------ |
| H1  | `modify_cannot_change_the_tool_name`                | §3's re-validation claim — currently unenforceable while `Modify` carries a `String` |
| H2  | `hook_output_is_tainted`                            | Taint: a tainted value reaching a privileged argument unapproved                     |
| H3  | `on_error_skip_requires_explicit_opt_in`            | `Skip` defaulting on, so a skipped safety hook looks like a working one              |
| H4  | `on_error_skip_is_surfaced_to_the_run`              | The user not being told a hook was skipped                                           |
| H5  | `hook_config_edit_changes_config_fingerprint`       | §6 — a hook edit silently reusing a prefix computed without it                       |
| H6  | `goal_budget_exhaustion_terminates`                 | §7 — the budget check, leaving only the model's sense of thrift                      |
| H7  | `goal_repeated_identical_failure_terminates`        | §7 — the repeat threshold                                                            |
| H8  | `anonymous_mode_disables_command_hooks_and_says_so` | §5 — command hooks running in Anonymous mode                                         |
| H9  | `chat_app_turn_runs_the_hook_engine`                | The status-section defect: hooks not running on the `ChatApp` path at all            |

H9 is the one that closes the two-loops gap. It cannot pass while `crates/flm-chat/src/turn/turn_exec/mod.rs` has no
`HookEngine`.
