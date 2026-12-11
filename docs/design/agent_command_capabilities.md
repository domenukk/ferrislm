# Agent Command Surface, Ephemeral Prefix Queries, Dual-Model Advisor, 4-Way Rewind, & Autonomous Verification

> **Companion specifications:** [`docs/agent/skills_and_commands.md`](../agent/skills_and_commands.md), [`docs/agent/supervision.md`](../agent/supervision.md), [`docs/agent/usability_and_compaction.md`](../agent/usability_and_compaction.md), [`docs/design/user_control_plane.md`](./user_control_plane.md), [`docs/design/persistence_and_resume.md`](./persistence_and_resume.md).
> **Tracked in:** `TODO.md` **Track L78** (`L78.A` – `L78.F`).

---

## 0. Verified current state (2026-09-21)

Every row was verified against the working tree, not against `TODO.md` checkboxes. **Module** means the
command's logic exists and compiles; **Dispatched** means a user can actually invoke it through
`ChatApp::execute_slash_command` (`crates/flm-chat/src/commands/slash_commands/mod.rs`), which is the repository's
definition of done (`AGENTS.md`, Reachability).

| Command / capability                                         | Module                                                                   | Dispatched                            | Test                                  |
| ------------------------------------------------------------ | ------------------------------------------------------------------------ | ------------------------------------- | ------------------------------------- |
| `SlashCommand` typed parser                                  | `flm-agent/src/parsing/commands/mod.rs` (49 variants)                    | **no**                                | —                                     |
| `/btw`, `/side`, `/branch`, `/fork`                          | `flm-chat/src/commands/slash_btw_side.rs`                                | **no**                                | —                                     |
| `/advisor`, `consult_advisor`                                | `flm-chat/src/commands/advisor_cmd.rs`, `flm-agent/src/tools/advisor.rs` | **no**                                | —                                     |
| `/rewind`, `/checkpoint`                                     | `flm-chat/src/commands/rewind_modes.rs`                                  | **no**                                | `test_checkpoint_rewind.rs`           |
| pre-mutation checkpoint hook                                 | `rewind::ensure_pre_mutation_checkpoint`                                 | **yes** — `turn_tool_dispatch.rs:361` | `test_checkpoint_rewind.rs`           |
| `/goal` stop-hook loop                                       | `flm-chat/src/turn/goal_loop.rs`                                         | **no**                                | —                                     |
| `/plan` read-only gate                                       | `plan_mode::enforce_plan_mode_gate`                                      | **yes** — `turn_tool_dispatch.rs:333` | —                                     |
| `/plan`, `/plan approve` command                             | `flm-chat/src/commands/plan_mode.rs`                                     | **no**                                | —                                     |
| `/review`, `/security-review`                                | `flm-chat/src/commands/review/mod.rs`                                    | `/review` only                        | `test_review_and_security_review.rs`  |
| `/simplify`                                                  | `flm-chat/src/commands/simplify.rs`                                      | **no**                                | `test_simplify_four_subagents.rs`     |
| `/verify`, `/batch`                                          | `flm-chat/src/commands/verify_cmd.rs`, `batch_cmd.rs`                    | **no**                                | `test_verify_and_batch_worktrees.rs`  |
| `/permissions`, `/approve`, `/ps`, `/stop`, `/doctor --deep` | `flm-chat/src/commands/permissions_doctor.rs`                            | **no**                                | `test_permissions_and_deep_doctor.rs` |
| `/skills`, `/skill-doctor`, `/reload-skills`                 | —                                                                        | **no**                                | —                                     |
| `/compact --focus`                                           | —                                                                        | `/compact` only                       | —                                     |

> [!IMPORTANT]
> **The bottleneck is one function, not twelve features.** `ChatApp::execute_slash_command` still dispatches
> only its original 23 commands and still re-parses raw `&str` tokens instead of calling
> `SlashCommand::parse`. Twenty-six typed variants therefore have no dispatch arm, and nine implemented
> modules (`slash_btw_side`, `advisor_cmd`, `goal_loop`, `plan_mode`, `simplify`, `verify_cmd`, `batch_cmd`,
> `permissions_doctor`, and the command half of `rewind`) are unreachable by any user. **`L78.A.1` is
> therefore a hard prerequisite for every other item in this track** — landing more modules before the
> dispatcher is wired only grows the unreachable surface.

> [!NOTE]
> Two capabilities specified here already run in production, but as **policy gates inside the tool
> dispatcher** rather than as commands: `plan_mode::enforce_plan_mode_gate` rejects mutating tools in
> `PlanReadOnly` mode, and `rewind::ensure_pre_mutation_checkpoint` captures a `CheckpointId` before the
> first mutating tool call of a turn (both in `crates/flm-chat/src/turn/turn_tool_dispatch/mod.rs`). Their §4 and
> §5.2 behaviour is real; only the user-facing `/rewind` and `/plan` commands are missing.

---

## 1. Architectural Invariants & Non-Duplication Contract

Following our cross-agent audit against **OpenAI Codex CLI** and **Anthropic Claude Code (v2.1.248+)**, this design closes the remaining orchestrator and slash-command gaps in `ferrisLM` while exploiting `ferrisLM`'s local GPU/WebGPU inference advantages (`RadixKvCache::fork_snapshot`, `ElasticSuperpageArena`, `FlmVcs`, and `RedbTrajectoryStore`).

Every capability in this specification obeys four strict invariants:

1. **Zero Duplicate Subsystems:** No new scheduler, inbox, checkpoint store, or subagent registry is introduced. Every command wires into the existing single-owner primitives:
   - Prefix forking uses `RadixKvCache::fork_snapshot` (`L75.I.2`, `crates/flm-runtime/src/session/registry/mod.rs`).
   - Task lifecycles and process trees use `TaskOwnershipTree` (`L75.D.1`) and `UserTerminalSession` (`L75.E.1`).
   - Subagents use `SubagentSupervisor` (`L75.D.2`) and `RunRegistry` (`crates/flm-chat/src/turn/run/mod.rs`).
   - Compaction uses `ContextPlanner::compact_on_demand` (`L77.3`, `crates/flm-agent/src/context/planner/mod.rs`).
   - Config persistence uses `ConfigLoader::apply_patches` with `toml_edit` comment/layer preservation (`L75.J.4`).
2. **One Reconciled `SlashCommand` Parser (`crates/flm-agent/src/parsing/commands/mod.rs`):** Every command is parsed once into a strongly-typed `SlashCommand` enum (`Result<SlashCommand, SlashCommandError>`) and dispatched once in `ChatApp::execute_slash_command` (`crates/flm-chat/src/commands/slash_commands/mod.rs`), shared identically across CLI (`flm chat`, `flm agent`), Flutter (`app/`), and HTTP (`flm-serve`).
3. **Zero Inline Prompts or Magic Numbers:** All prompt templates live under `crates/flm-agent/prompts/{commands,hooks,tools,tasks}/*.tmpl.md` (plus `prompts/hooks/*.tmpl.md`) with `md-tmpl` typed frontmatter and caveman-concise instructions (`Verb + target + key args`), validated at build/test time by `test_prompt_contract.rs` (`L75.K.1`) and `check_no_inline_prompts.py` (`L75.K.2`).
4. **Strict Host-Memory Safety:** Parallel subagent workflows (`/simplify`, `/batch`) are bounded by `ExecutionPolicy` (`L75.G.1`) and `MAX_CONCURRENT_SUBAGENTS_PER_HOST_TIER` so multi-agent fan-out never risks host OOM.

---

## 2. Zero-Footprint Ephemeral Queries (`/btw`) & Forked Side Threads (`/side`, `/fork`, `/branch`)

### 2.1 Motivation: Protecting the Local KV Cache

In conventional chat loops, asking a quick clarifying question mid-session (e.g., _"what does `miss_mask` bit 31 mean in `router_resolve_slots.tmpl.wgsl`?"_) appends a `Role::User` and `Role::Assistant` pair to `ConversationTree`. On the next agent turn, those extra tokens permanently occupy context budget and shift the KV cache prefix.

Because `flm-runtime` already implements zero-copy `RadixKvCache::fork_snapshot` keyed by `(TokenId, AdapterSetDigest)` (`L75.I.2`), `ferrisLM` can execute side queries at **zero subsequent KV or context cost**.

### 2.2 Typed Command Semantics

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SideConversationCommand {
    /// `/btw <question>`: Ephemeral read-only query against the current KV prefix.
    /// Sees full conversation context, disables all tools, and NEVER mutates `ConversationTree`.
    Btw { question: String },
    /// `/side [prompt]`: Opens a child `ConversationId` forked at `tree.cursor` via `fork_snapshot`
    /// while keeping the parent run's status bar pinned in the UI/CLI.
    Side { initial_prompt: Option<String> },
    /// `/branch [name]`: Creates an in-place named branch inside the current `ConversationTree` DAG.
    Branch { branch_name: Option<String> },
    /// `/fork [prompt]`: Clones the conversation into an independent background session.
    Fork { initial_prompt: Option<String> },
}
```

### 2.3 Execution Flow for `/btw` (`ChatApp::execute_btw_query`)

1. Snapshot the active `ConversationTree` messages up to `tree.cursor` without inserting a new node.
2. Acquire a transient `SessionId` (`{conv_id}_btw_{seq}`) via `RadixKvCache::fork_snapshot` — `0` history tokens are re-prefilled (`< 15 ms` TTFT on warm cache).
3. Override the turn's `CapabilitySet` to `CapabilitySet::EMPTY` (no tool calls permitted; pure answer synthesis) and append a transient `<btw_question>{{question}}</btw_question>` prompt.
4. Stream tokens to the caller via `ChatEvent::BtwStreamDelta { seq, text }` and finish with `SlashCommandOutcome::BtwAnswer { question, answer, reused_prefix_tokens }`.
5. Drop the transient `SessionId` immediately on completion so the parent session's `RadixKvCache` pages and `ConversationTree` cursor remain bit-for-bit untouched.

---

## 3. Dual-Model Worker + Higher-Tier Advisor Architecture (`/advisor` & `#[llm_tool] consult_advisor`)

### 3.1 Motivation

Local on-device models (e.g. 4B–35B MoE running on `gpu-compute` / `wgpu`) excel at high-throughput iterative tool execution (`file_read`, `search_files`, `edit_file`, `shell`), where latency per token and KV residency dominate. However, at critical inflection points—initial architecture design, root-causing subtle concurrency/numerics bugs, or reviewing security invariants—consulting a higher-tier reasoning model (either a larger local model or a configured remote endpoint via `BackendRouter`) dramatically increases solve rates while spending < 5% of total session tokens on the advisor.

### 3.2 Configuration & Slash Command (`/advisor`)

```rust
pub const DEFAULT_ADVISOR_MAX_PROMPT_TOKENS: u32 = 4096;
pub const DEFAULT_ADVISOR_MAX_COMPLETION_TOKENS: u32 = 1024;
pub const MAX_ADVISOR_CONSULTATIONS_PER_TURN: u8 = 3;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AdvisorCommand {
    /// `/advisor <model_id>`: Sets the higher-tier advisor model for the active conversation/preset.
    SetModel { model: ModelId },
    /// `/advisor off`: Disables the advisor model and unregisters `consult_advisor`.
    Off,
    /// `/advisor ask <question>`: Explicitly asks the advisor model to critique the current trajectory state.
    Ask { question: String },
    /// `/advisor status`: Shows configured advisor model, consultation count, and token spend.
    Status,
}
```

### 3.3 `#[llm_tool] consult_advisor` (`prompts/tools/consult_advisor.tmpl.md`)

When `Preset.advisor_model` is `Some(model_ref)`, `AgentProfile::assemble` registers `ConsultAdvisorTool`:

- **Input Schema (`ConsultAdvisorArgs`)**:
  - `question: String` — Exact technical decision, invariant, or root-cause hypothesis to evaluate.
  - `relevant_excerpts: Vec<String>` — Compact code snippets or error diagnostics (bounded by `DEFAULT_ADVISOR_MAX_PROMPT_TOKENS`).
  - `candidate_approaches: Vec<String>` — Options under consideration.
- **Execution**:
  - Routes the distilled prompt to `BackendRouter::route(&advisor_model)` with `CapabilitySet::EMPTY` (the advisor returns structured architectural guidance and never mutates workspace state directly).
  - Records advisor token spend separately in `RunSpend.advisor_tokens` (`crates/flm-chat/src/turn/run/mod.rs`) so `/cost` and `/stats` itemize worker vs. advisor spend.

---

## 4. 4-Way Workspace & Trajectory Rewind (`/rewind`, `/checkpoint`, `/undo`)

### 4.1 Closing the File-Revert Gap in `/undo`

Today, `/undo` (`crates/flm-chat/src/commands/slash_commands/mod.rs:491-500`) moves `tree.cursor` back one parent in `ConversationTree` but leaves workspace file mutations untouched.

We unify `ConversationTree` with `crates/flm-vcs` (`WorkspaceCheckpointStore`) and `ContextPlanner` (`crates/flm-agent/src/context/planner/mod.rs`) to provide Claude Code's 4-way rewind contract:

```rust
pub const MAX_Checkpoints_PER_CONVERSATION: usize = 100;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RewindMode {
    /// 1. Restore both workspace files (`FlmVcs`) and `ConversationTree` cursor + `RadixKvCache` prefix.
    CodeAndConversation,
    /// 2. Restore `ConversationTree` cursor only; keep working tree file edits intact.
    ConversationOnly,
    /// 3. Restore workspace files (`FlmVcs`) only; keep conversation history and inject a
    /// `Role::System` observation noting that file changes from the reverted turns were rolled back.
    CodeOnly,
    /// 4. Targeted range compaction (`SummarizeFromHere` or `SummarizeUpToHere`) preserving bookmarks.
    SummarizeRange {
        direction: SummarizeDirection,
        focus_instructions: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SummarizeDirection {
    /// Compact turns from `target_node..=cursor` into a summary node at `target_node`.
    FromHere,
    /// Compact turns from `root..=target_node` into the Zone 1b rolling summary.
    UpToHere,
}
```

### 4.2 Pre-Mutation Automatic Snapshotting (`turn_tool_dispatch.rs`)

Before the first mutating tool execution (`file_write`, `edit_file`, `shell`, `python`) in any turn, `turn_tool_dispatch.rs` calls `WorkspaceCheckpointStore::capture_turn_checkpoint(conv_id, turn_node_id)` in `crates/flm-vcs` and records the resulting `CheckpointId` (`[u8; 32]` content-addressed tree digest) on `ConversationNode.checkpoint_id` in `RedbTrajectoryStore` (`TABLE_WORKSPACE_CHECKPOINTS`). In Anonymous mode (`L75.H.7`), checkpoints are held solely in an in-memory CoW buffer and never written to disk.

---

## 5. Stop-Hook `/goal` Evaluator State Machine & Read-Only `/plan` Gate

### 5.1 `/goal` Autonomous Stop-Hook Loop (`crates/flm-chat/src/turn/goal_loop.rs`)

`/goal` transforms a human objective into a bounded, self-verifying autonomous loop driven by `prompts/hooks/goal_judge.tmpl.md`:

```rust
pub const MAX_GOAL_CONDITION_CHARS: usize = 4000;
pub const DEFAULT_MAX_GOAL_EVALUATION_TURNS: u32 = 25;
pub const MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS: u8 = 3;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalCommand {
    Set { condition: String },
    Edit { condition: String },
    Pause,
    Resume,
    View,
    Clear,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalVerdictStatus {
    Met,
    NotYetMet,
    Impossible,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalJudgeVerdict {
    pub status: GoalVerdictStatus,
    pub guidance_reason: String,
}
```

#### Turn-End Evaluation Rules:

1. **Deferral on Active Async Work:** When a turn reaches `TurnComplete`, if `TaskOwnershipTree` or `AsyncToolRuntime` has running background shells or subagents (`L55.1`), goal evaluation is **deferred** (`GoalState::DeferredAwaitingTasks`) until `AgentInbox` wakes the session on task completion.
2. **Fast Classifier Verdict:** Once background tasks settle, `ChatApp` evaluates `prompts/hooks/goal_judge.tmpl.md` against the goal condition and recent trajectory digest.
   - `Met`: Marks goal complete, emits `ChatEvent::GoalCompleted { turns, spend }`, and returns control to the user.
   - `Impossible`: Marks goal halted with reason, emits `ChatEvent::GoalHalted { reason }`, and returns control.
   - `NotYetMet`: If `turns_evaluated < max_goal_turns` and consecutive zero-tool turns `< MAX_CONSECUTIVE_NO_TOOL_GOAL_TURNS`, automatically dispatches the next turn with `<goal_feedback>{{guidance_reason}}</goal_feedback>`.
3. **Failure Taxonomy:** Auth errors, unrecoverable context overflow, or user `Stop` (`L75.B.1`) immediately **pause** the goal (`GoalStatus::Paused`) so the user can inspect and `/goal resume` without losing the goal definition.

### 5.2 `/plan` Read-Only Dispatcher Gate (`crates/flm-chat/src/commands/plan_mode.rs`)

`/plan` is a **capability policy enforcement gate**, not merely a system prompt:

- `/plan on [prompt]` (or `/plan <prompt>`):
  - Sets `SessionExecutionMode::PlanReadOnly` on `SessionState`.
  - Restricts `turn_tool_dispatch.rs` to `CapabilitySet::READ_ONLY` (`file_read`, `search_files`, `glob`, `webview_inspect`, `consult_advisor`, `bookmark_add`). Any attempt by the model to call `file_write`, `edit_file`, `shell`, or `python` fails deterministically at the dispatcher with `ToolError::DeniedInPlanMode` and instructs the model to record its proposed change in the `PlanArtifact` instead.
- `/plan approve`:
  - Transitions `SessionExecutionMode::PlanReadOnly -> SessionExecutionMode::Standard`, promotes the active `PlanArtifact` into a durable `BookmarkKind::Constraint` (so it survives all future `/compact` cycles), and immediately triggers an execution turn to implement Step 1 of the approved plan.

---

## 6. Model-Driven `/review`, `/security-review`, `/simplify` (4-Subagent Fan-Out), `/verify`, & `/batch`

### 6.1 Upgrading `/review` & Adding `/security-review`

- **`/review [staged|unstaged|branch:<name>|commit:<sha>] [--fix] [--ultra]`**:
  - Replaces the static-only `analyze_review_diff` in `slash_commands.rs:653` with a two-tier pipeline:
    1. Instant static hygiene check (`analyze_review_diff`) for zero-latency line annotations.
    2. Structured LLM critique rendered via `prompts/tasks/review_feedback.tmpl.md` producing typed `ReviewFinding { file, start_line, end_line, severity, category, message, suggested_replacement }`.
    3. When `--fix` is passed, dispatches an agent turn scoped to applying the verified `suggested_replacement` hunks and running the test suite.
- **`/security-review [base_ref]`**:
  - Audits `FlmVcs::diff_against_base(base_ref.unwrap_or("HEAD"))` via `prompts/commands/security_review.tmpl.md` specifically for `unsafe` invariants, command/SQL/template/prompt injection, path traversal, integer overflow, and credential exposure.

### 6.2 `/simplify [target]` — 4-Subagent Parallel Prefix-Shared Review

`/simplify` spawns **4 concurrent read-only subagents** via `SubagentSupervisor` (`L75.D.2`), each sharing the parent's warm KV prefix via `RadixKvCache::fork_snapshot` (`L75.I.2`):

| Subagent Role              | Focus Area                                                                                             | Output Contract                                            |
| :------------------------- | :----------------------------------------------------------------------------------------------------- | :--------------------------------------------------------- |
| `ReuseAuditor`             | Searches workspace for existing helpers, traits, or kernels duplicated by recent edits                 | `ResultContract` with exact symbol/file reuse replacements |
| `ControlFlowSimplifier`    | Flattens deeply nested conditionals, early returns, and redundant intermediate state                   | `ResultContract` with simplified code blocks               |
| `HotPathEfficiencyAuditor` | Detects per-token/per-turn allocations, unnecessary clones, lock contention, and O($N^2$) scans        | `ResultContract` with complexity/allocation fixes          |
| `TypeHygieneAuditor`       | Replaces magic numbers, stringly-typed flags, and `#[allow]` attributes with enums and named constants | `ResultContract` with strong-type refactorings             |

The parent turn collects all four `ResultContract` summaries from `AgentInbox`, deduplicates overlapping line ranges, applies the cleanups, and runs `cargo check` / tests to verify zero regressions.

### 6.3 `/verify [recipe]` — Live Application Build, Launch & Probe Verification

Instead of stopping at static compilation, `/verify` executes a 4-stage verification loop (`prompts/commands/verify.tmpl.md`):

1. **Build:** Runs the target build gate inside `UserTerminalSession` (`L75.E.1`).
2. **Launch:** Starts the built binary, server, or micro-app under `TaskOwnershipTree` (`L75.D.1`).
3. **Probe:** Exercises the live artifact via CLI stdin/stdout assertions, `http_request` health/API probes, or `webview_inspect` DOM/console checks (`L53`).
4. **Persist Recipe (`--save-skill`):** Writes the verified build-launch-probe sequence to `.agents/skills/verify-<target>/skill.tmpl.md` so future turns can re-verify with one `/verify` command.

### 6.4 `/batch <instruction>` — Bounded Parallel Worktree Decomposition

1. **Decompose:** The coordinator agent inspects the codebase and emits a typed `BatchExecutionPlan { units: Vec<BatchWorkUnit> }` (`2..=16` independent units, each declaring its disjoint target file set and verification test command).
2. **Approve:** Renders the `BatchExecutionPlan` table in the CLI/Flutter UI and waits for user approval (`/plan approve`).
3. **Fan-Out:** Spawns background subagents bounded by `MAX_CONCURRENT_BATCH_SUBAGENTS = 4` (derived from `ExecutionPolicy` host memory budget `L75.G.1`). Each subagent executes in an isolated `FlmVcs` worktree (`L64`), runs its unit test gate, and returns a verified diff patch to the coordinator for clean sequential merge.

---

## 7. Context Focus Compaction, Skill Economics (`/skills`, `/skill-doctor`), Permissions, & `/doctor --deep`

1. **Focus-Guided Compaction (`/compact [mode] [--focus "<instructions>"]`)**:
   - Extends `CompactionRequest` (`crates/flm-agent/src/context/planner/mod.rs`) with `focus_instructions: Option<String>`. When provided, `prompts/tasks/summarise.tmpl.md` prioritizes retaining every detail matching `<focus_directive>{{focus_instructions}}</focus_directive>` while aggressively compressing unrelated historical turns.
2. **2% Skill Catalog Budget & `/skills`, `/skill-doctor`, `/reload-skills`**:
   - Enforces `MAX_SKILL_CATALOG_CONTEXT_RATIO = 0.02` (2% of `caps.max_context_length`) on `Zone 0c` skill metadata injection, ranking skills by relevance + historical invocation frequency.
   - `/skills`: Lists loaded skills sorted by token footprint (`token_count`), showing source (`.agents/skills/`, `.claude/skills/`, built-in) and active visibility.
   - `/skill-doctor`: Joins `ContextInspectorReport.skills` token costs against `RedbTrajectoryStore` skill invocation counts across recent sessions to highlight high-token/zero-use skills and MCP servers.
   - `/reload-skills`: Re-scans skill directories from disk, re-computes SHA-256 `ConsentRecord` digests (`docs/agent/skills_and_commands.md` §4.1), and updates `SkillLoader` in-place without dropping the conversation.
3. **Permission Profiles (`/permissions`, `/approve`, `/fewer-permission-prompts`)**:
   - `/permissions [read-only|standard|auto]` switches the active session's `PermissionProfile` in `SessionState`.
   - `/approve` retries the most recently denied tool call once with an explicit one-shot `UserOverride` grant.
   - `/fewer-permission-prompts` scans `TABLE_PENDING_APPROVALS` history in `RedbTrajectoryStore` for read-only commands repeatedly approved by the user and proposes a minimal allowlist patch via `ConfigLoader::apply_patches` (`toml_edit`).
4. **Deep Diagnostics (`/doctor [--deep]`)**:
   - Extends `/doctor` (`crates/flm-chat/src/commands/slash_commands/mod.rs:572`) with config layer precedence inspection (`flm-config`), MCP server transport ping latency, skill/context token waste warnings, and `AGENTS.md`/`CLAUDE.md` size alerts.
