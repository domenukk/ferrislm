# Slash commands, the `.agents/skills/` loader and the consent gate

> Part of the [agent core](../agent_core.md) specification (§4.5). Companions:
> [lifecycle hooks](hooks.md), [sub-agent supervision](supervision.md), [MCP](mcp.md).

---

## 1. Status, stated before anything else

All command surfaces route through the single declarative registry `flm_agent::commands::define_slash_commands!` (`crates/flm-agent/src/parsing/commands/mod.rs`) and runtime skill/MCP extension merges (`ChatApp::runtime_slash_command_descriptors`). Re-verified **2026-09-21**.

| Surface                                      | Where                                                                           | Reached from                                                                                      |
| -------------------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `flm_agent::commands::SlashCommand`          | `crates/flm-agent/src/parsing/commands/mod.rs` (`define_slash_commands!`)       | `ChatApp::execute_slash_command`, `flm-cli` REPL, `flm-ffi`, and `scripts/gen_slash_commands.py`  |
| `ChatApp::runtime_slash_command_descriptors` | `crates/flm-chat/src/app/agent_subsystems.rs` (`RuntimeSlashCommandDescriptor`) | `flm-ffi::api::caps::get_slash_command_descriptors_json` and Flutter `ComposerNotifier`           |
| `ChatApp::try_execute_skill_slash_command`   | `crates/flm-chat/src/app/agent_subsystems.rs`                                   | `ChatApp::execute_slash_command` (`/<skill_name> [args]`) with `SkillLoader::narrow_capabilities` |
| `ChatApp::execute_slash_command`             | `crates/flm-chat/src/commands/slash_commands/mod.rs`                            | CLI REPL, TUI, and Flutter app (`execute_slash_command_turn`); returns `SlashCommandOutcome`      |

What **landed** in the Dual-Tier SSOT & Unified Dispatcher architecture:

| Element                                                           | Status          | Evidence                                                                                                                                                                                                |
| ----------------------------------------------------------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `define_slash_commands!` SSOT macro (`ALL_*_DESCRIPTORS`)         | **Implemented** | `crates/flm-agent/src/parsing/commands/mod.rs:285`, verified against Dart & docs by `scripts/gen_slash_commands.py` / `scripts/check_generated.py`                                                      |
| `SlashCommand::parse -> Result<Self, SlashCommandError>`          | **Implemented** | `crates/flm-agent/src/parsing/commands/mod.rs` (`Unknown` with Levenshtein/prefix suggestions, `MissingArgument`, `InvalidArgument`, `NotAvailableHere`)                                                |
| `RuntimeSlashCommandDescriptor` + `SlashCommandSource`            | **Implemented** | `crates/flm-agent/src/parsing/commands/mod.rs` (`Builtin \| Skill \| McpServer \| Provider`) + `ChatApp::runtime_slash_command_descriptors` (`crates/flm-chat/src/app/agent_subsystems.rs`)             |
| `ChatApp::execute_slash_command` routes via `SlashCommand::parse` | **Implemented** | `crates/flm-chat/src/commands/slash_commands/mod.rs` dispatches all 34 built-in `SlashCommand` variants + `/mcp reload` + `/<skill_name>` (`crates/flm-chat/tests/test_slash_command_parity.rs`)        |
| `SkillLoader` wired into `ChatApp` (`Zone 0c` + `/<skill_name>`)  | **Implemented** | `ChatApp::skill_loader` (`crates/flm-chat/src/app/mod.rs`), `format_skill_catalog_prompt_section`, `activate_skill_narrowed_policy`, and `try_execute_skill_slash_command`                              |
| Trajectory mutation consistency (`/clear`, `/undo`, `/compact`)   | **Implemented** | `execute_slash_command_turn` skips re-appending user/assistant messages on `Clear` / `Undone`; Flutter `ChatNotifier._handleStreamDone` reloads the active branch page                                  |
| Remaining 15 `SlashCommand` variants & structured FFI outcome     | **Tracked**     | `34` of `49` variants active; the remaining 15 variants, 4-way `/rewind` selector, and structured `SlashCommandOutcome` FFI projection are tracked in **L83.H.1–L83.H.3** in [`TODO.md`](../../TODO.md) |

> [!IMPORTANT]
> **Dual-Tier SSOT Architecture (Build-Time Static + Runtime Dynamic)**:
>
> 1. **Tier 1 (Build-Time Static Baseline)**: `define_slash_commands!` in `crates/flm-agent/src/parsing/commands/mod.rs` is the single source of truth for `ALL_SLASH_COMMAND_DESCRIPTORS`, `ALL_THINKING_MODE_DESCRIPTORS`, `ALL_COMPACTION_MODE_DESCRIPTORS`, `ALL_SESSION_MODE_DESCRIPTORS`, and `ALL_BUILTIN_TOOL_DESCRIPTORS`. `scripts/gen_slash_commands.py` projects these into Flutter (`app/lib/src/features/composer/models/slash_command_descriptors_generated.dart`) and `docs/agent/skills_and_commands.md`, gated in CI by `scripts/check_generated.py`.
> 2. **Tier 2 (Runtime Dynamic Extension)**: At runtime, `ChatApp::runtime_slash_command_descriptors()` merges the static `SlashCommandSource::Builtin` descriptors with live `SlashCommandSource::McpServer` commands (`/mcp reload`) and discovered workspace/user skills from `SkillLoader` (`/<skill_name>`, `SlashCommandSource::Skill`). `flm_ffi::api::caps::get_slash_command_descriptors_json()` and `SlashCommand.mergeRuntimeCatalogJson` in Flutter surface these dynamic commands in the palette without hardcoding them in Dart.

---

## 2. Commands are orchestrator capabilities, not prompt macros

Every agent product converges on roughly the same command vocabulary, and the useful half of it **cannot be
implemented as a prompt template**: it needs control over history, checkpoints, policy, run state or the
scheduler. Treating `/compact` as "a prompt that says please summarise" is the mistake that makes an agent
app feel fake.

A command is a typed value with a core handler, surfaced identically by every front-end:

```rust
pub enum Command { New, Clear, Compact(CompactScope), Undo(UndoScope), Diff(TurnSelector),
                   Review(TurnSelector), Model(ModelRef), Agents, Attach(RunId), Resume(RunId),
                   Plan, Goal(GoalSpec), Cost, Memory(MemoryOp), Init, Schedule(ScheduleSpec),
                   Tools, Export(ExportFormat), Custom(CommandId, Args) }
```

| Command              | Also seen in                                     | Runtime capability it requires                                                                                                                                                                                       |
| -------------------- | ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/compact`           | Claude Code, Codex CLI, Gemini CLI (`/compress`) | summarise + **rewrite history** + token accounting; in our engine it also **invalidates the session prefix** (docs/design/serve.md §16.4.7), so the handler must re-anchor rather than silently reuse a stale prefix |
| `/undo`, `/restore`  | Aider, Gemini CLI, Cline                         | workspace checkpoints and file-level revert — `WorkspaceCheckpoint` / `RewindPlan` ([`app_studio.md`](../app_studio.md) §11)                                                                                         |
| `/diff`, `/changes`  | Aider, Codex CLI                                 | `FileChangeSet` per turn with author run ([`agent_core.md`](../agent_core.md) §12)                                                                                                                                   |
| `/review`            | Claude Code, Codex CLI                           | typed `ReviewFeedback` with line anchors                                                                                                                                                                             |
| `/agents`, `/attach` | Claude Code                                      | run registry with lifecycle control ([`supervision.md`](supervision.md) §3, §4)                                                                                                                                      |
| `/resume`            | Claude Code, Gemini CLI (`/chat resume`)         | durable run state in `TaskStore`, plus re-binding a live backend                                                                                                                                                     |
| `/model`             | all                                              | rebind `(BackendId, ModelRef)` mid-conversation → capability re-check ([`agent_core.md`](../agent_core.md) §5.2), prompt re-render, session invalidation                                                             |
| `/plan`              | Claude Code, Cursor                              | a **policy override**, not a prompt: write tools denied for the duration, output is a plan artifact                                                                                                                  |
| `/goal`              | FerrisLM                                         | long-running autonomous loop: budget, self-verification, stop conditions, checkpoint/resume, progress reporting — the supervisor with the human out of the loop                                                      |
| `/schedule`          | FerrisLM                                         | background scheduler + notification delivery                                                                                                                                                                         |
| `/cost`, `/stats`    | Claude Code, Gemini CLI                          | per-run token and time accounting from `RunSpend`                                                                                                                                                                    |
| `/memory`, `/init`   | Claude Code, Gemini CLI                          | persistent memory store; `/init` is a bounded repo scan writing one memory file                                                                                                                                      |
| `/tools`, `/mcp`     | Gemini CLI, Claude Code                          | registry introspection — one list covering native and bridged tools ([`mcp.md`](mcp.md) §6)                                                                                                                          |
| `/ask`, `/architect` | Aider                                            | a _role_ switch: different prompt, narrowed tools, same conversation                                                                                                                                                 |
| `/think`             | ferrisLM                                         | toggles `ThinkingMode` for subsequent turns; implemented at `crates/flm-chat/src/commands/slash_commands/mod.rs:101-112`                                                                                             |
| `/agent`             | ferrisLM                                         | enables the sandboxed tool set inside `flm chat` without restarting the session (TODO L35.C.2)                                                                                                                       |

---

## 3. The reconciled `SlashCommand` type

[Specified] One type, in `flm-agent`, parsed once, dispatched once. For the deep architectural design of `/btw`, `/side`, `/advisor`, 4-way `/rewind`, Stop-hook `/goal`, read-only `/plan`, `/simplify` (4-subagent prefix-shared fan-out), `/verify`, `/batch`, and `/skill-doctor`, see [`docs/design/agent_command_capabilities.md`](../design/agent_command_capabilities.md).

```rust
// crates/flm-agent/src/parsing/commands/mod.rs — replaces the enum at :6
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlashCommand {
    // conversation & ephemeral prefix queries (agent_command_capabilities.md §2)
    New, Clear, Help,
    Btw     { question: String },
    Side    { initial_prompt: Option<String> },
    Branch  { branch_name: Option<String> },
    Fork    { initial_prompt: Option<String> },
    Compact { scope: CompactScope, focus_instructions: Option<String> },
    Rewind  { target: Option<TurnSelector>, mode: RewindMode }, // aliases: /undo, /checkpoint
    Diff    { path: Option<PathBuf> },
    Export  { format: ExportFormat, filename: Option<PathBuf> },
    Copy    { response_index: Option<usize> },
    // model, advisor, effort & mode (agent_command_capabilities.md §3, §5.2)
    Model       { name: Option<ModelId>, effort: Option<ReasoningEffort> },
    Advisor     { cmd: AdvisorCommand },
    Remote      { url: Option<Url> },
    Think       { mode: ThinkingMode },       // On | Off | Auto | Compact
    Agent       { enabled: Option<bool> },
    Plan        { action: PlanCommandAction }, // On | Off | Approve | Open | Prompt(String)
    Permissions { profile: Option<PermissionProfile> },
    Approve,
    FewerPermissionPrompts,
    // runs, background processes & parallel batching (agent_command_capabilities.md §6.4)
    Agents,
    Ps,
    Stop     { target: Option<AsyncTaskId> },
    Attach   { run: RunId, mode: AttachMode },
    Steer    { run: RunId, note: String },
    Cancel   { run: RunId },
    Grant    { run: RunId, extra: RunBudget },
    Batch    { instruction: String },
    // long-running & autonomous verification (agent_command_capabilities.md §5.1, §6)
    Goal           { cmd: GoalCommand },
    Schedule       { cron: CronExpr },
    Review         { selector: TurnSelector, effort: ReviewEffort, auto_fix: bool },
    SecurityReview { base_ref: Option<String> },
    Simplify       { target: Option<PathBuf> },
    Verify         { recipe: Option<String>, save_skill: bool },
    // introspection, skills & diagnostics (agent_command_capabilities.md §7)
    Tools, Stats, Cost, Doctor { deep: bool },
    Skills, SkillDoctor, ReloadSkills,
    Memory { op: MemoryOp }, Init,
    // user-defined (§4)
    Custom   { id: CommandId, args: Args },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashCommandError {
    Unknown          { input: String, suggestions: Vec<&'static str> },
    MissingArgument  { command: &'static str, argument: &'static str },
    InvalidArgument  { command: &'static str, argument: &'static str, reason: String },
    NotAvailableHere { command: &'static str, reason: &'static str },
}

impl SlashCommand {
    pub fn parse(input: &str) -> Result<Self, SlashCommandError>;
    pub const fn name(&self) -> &'static str;
    pub const fn all_names() -> &'static [&'static str];   // drives tab completion, TODO L35.B.3
}
```

Four changes from the current type, each load-bearing:

1. **`parse` returns `Result`, not `Option`.** Today it returns `Option<Self>`
   (`crates/flm-agent/src/parsing/commands/mod.rs:52`), so `/attach` with no id (`:64`) and `/frobnicate` (`:89`) are
   indistinguishable at the call site — both are `None`. A typo must be reported as a typo, with
   suggestions; a missing argument must name the argument. This is the fail-loud rule
   ([`agent_core.md`](../agent_core.md) §3) applied to the command line.
2. **Arguments are typed, not `String`.** `Attach { id: String }` (`:21-24`) becomes
   `Attach { run: RunId, .. }`, validated at parse time, so a bad id is rejected before it reaches the
   registry. `Schedule { cron: String }` (`:43-46`) becomes `CronExpr`.
3. **`Plan { mode: bool }` parses `off` by exclusion today** (`:71`: `parts.next().unwrap_or("on") != "off"`),
   so `/plan banana` enables plan mode. Any value other than `on`/`off` must be `InvalidArgument`.
4. **`all_names()` exists** so tab completion and `/help` are generated from the type, not from a second
   hand-maintained list that drifts.

`ChatApp::execute_slash_command` keeps its name and signature but takes the parsed value:

```rust
// crates/flm-chat/src/commands/slash_commands/mod.rs — routes through try_execute_skill_slash_command + SlashCommand::parse
impl ChatApp {
    pub async fn execute_slash_command(&self, conv: &ConversationId, cmd_str: &str)
        -> Result<SlashCommandOutcome, ChatError>;
    pub fn runtime_slash_command_descriptors(&self) -> Vec<RuntimeSlashCommandDescriptor>;
}
```

`SlashCommandOutcome` (`crates/flm-chat/src/commands/slash_outcome.rs`) is a strongly-typed outcome enum per command (never an ad-hoc string) with deterministic Markdown rendering (`to_display_markdown`) for CLI/TUI surfaces and structured state mutations (`SideOpened`, `BtwAnswered`, `Forked`, `Branched`, `PlanModeChanged`, `Clear`, `Undone`, `Rewound`, `ThinkingChanged`, `ModelSwitched`, `GoalUpdated`, `Simplified`, `Verified`, `SecurityReviewed`, `PermissionAudit`, `Message`).

The remaining gaps to full 49-command completion and zero-markdown FFI projection are tracked in [`TODO.md`](../../TODO.md) under **L83.H**:

1. **L83.H.1 — Remaining 15 Built-In `SlashCommand` Variants & 4-Way `/rewind` Selector**: Add `Export`, `Copy`, `Permissions`, `Approve`, `FewerPermissionPrompts`, `Ps`, `Stop`, `Cancel`, `Grant`, `Batch`, `Skills`, `SkillDoctor`, `ReloadSkills`, `Memory`, and `Init` plus the 4-way `/rewind [N] [conversation|code|both|summarize]` mode selector to `define_slash_commands!` and `ChatApp::execute_slash_command`.
2. **L83.H.2 — Structured `SlashCommandOutcome` FFI Endpoint**: Expose `execute_slash_command(conv_id, cmd) -> SlashCommandOutcome` over `flutter_rust_bridge` (`crates/flm-ffi/src/api/`) so Flutter's `ChatNotifier` processes structured state transitions (`SideOpened`, `Forked`, `Branched`, `ThinkingChanged`, `PlanModeChanged`, `Clear`, `Undone`) directly without round-tripping through turn-stream Markdown.
3. **L83.H.3 — Live Runtime Descriptor Refresh on Mount & Skill/MCP Reload**: Wire `getSlashCommandDescriptorsJson` (`ComposerNotifier.applyRuntimeCatalogJson`), `getCompactionModeDescriptorsJson`, `getThinkingModeDescriptorsJson`, `getSessionModeDescriptorsJson`, and `getBuiltinToolDescriptorsJson` into Flutter's `BackendService` on `ChatApp` mount and `/mcp reload` / `/reload-skills` events.
4. **L83.H.4 — Composer Quick-Access Slash Button, Bottom Sheet, Message Badges, & CLI Formatting**: Add dedicated quick-access `/` button on composer left flank (`Key('composer_quick_slash_button')`), opening a searchable categorized modal bottom sheet (`SlashCommandsSheet`) that lists all 49 commands with icons, categories, monospace names, argument signatures, and descriptions, inserting `/command ` on tap; render high-contrast slash command badges (`Key('message_slash_command_badge')`) in `MessageBubble` when messages begin with a slash command; and render formatted ANSI tables and human-readable outcomes across all `SlashCommandOutcome` variants in `flm-cli` `chat.rs`.

### 3.1 Availability is checked, not assumed

[Specified] Not every command exists in every surface. `/attach` in a non-interactive `flm run` has nothing
to attach to; `/remote` in Anonymous mode would write a URL to config. The check is a typed predicate on
the command, evaluated against the surface, returning `NotAvailableHere` with a reason — never a silent
no-op. A command that appears in `/help` and then does nothing is worse than a command that is absent.

### 3.2 Unified Multi-Surface Slash Command Presentation

Slash commands are first-class interactive affordances rendered consistently across mobile, desktop, and CLI:

1. **Mobile Quick-Access Button & Modal Bottom Sheet (`SlashCommandsSheet`)**:
   - On mobile viewports, typing `/` on a virtual keyboard can be cumbersome. The composer features a monospace bold `/` quick-access button (`Key('composer_quick_slash_button')`) anchored to the left flank of the input bar.
   - Tapping it opens `SlashCommandsSheet`, a modal bottom sheet displaying a live search input field (`Key('slash_sheet_search_field')`), horizontal category filter chips (`Key('slash_category_<category>')` for `All`, `Agent & Swarm`, `Automation`, `Development`, `Diagnostics`, `History & Context`, `Model & Runtime`, `Nerd Stats`, `Security & Permissions`, `Session`, `Skills`), and individual command cards (`Key('slash_command_item_<name>')`).
   - Tapping any command card inserts `/<command> ` into the composer text controller, places the cursor at the end, requests keyboard focus, and dismisses the modal.

2. **Prominent Message Bubble Command Badges (`Key('message_slash_command_badge')`)**:
   - When a user prompt begins with a recognized slash command (e.g. `/goal`, `/plan`, `/btw`), `MessageBubble` renders a prominent header badge displaying the command's icon, monospace name (`fontFamily: mono`, `fontWeight: 800`), and category pill.
   - Any trailing arguments are separated and rendered via `StreamingMarkdownRenderer`, eliminating raw slash text noise.

3. **CLI Catalog & ANSI Outcome Formatting (`flm chat`)**:
   - Typing `/help` or `/commands` in the interactive CLI REPL calls `print_slash_command_catalog()`, which formats all 49 commands into categorized tables showing name, arguments, and description.
   - Command outcomes (`SlashCommandOutcome`) are rendered via `render_slash_command_outcome()`, providing formatted ANSI banners and tables for all 22+ variants (`BtwAnswer`, `SideOpened`, `Forked`, `Branched`, `DoctorReport`, `Simplified`, `Verified`, `SecurityReview`, etc.) rather than unstyled debug output.

### 3.3 Workspace Memory Slash Command (`/memory`) & `MemoryCondenseTool` Specification

User/operator memory management (`/memory`) and agent tool memory operations (`memory_get`, `memory_put`, `memory_search`, `memory_condense`) share a single [`MemoryStore`](../../crates/flm-agent/src/tools/memory.rs) backed by `.flm/memory/<slug>.md`:

- **Operator Slash Command (`SlashCommand::Memory { subcommand: MemorySubcommand, content }`)**:
  Parsed into the strongly-typed [`MemorySubcommand`](../../crates/flm-agent/src/parsing/commands/mod.rs) enum (`ALL_MEMORY_SUBCOMMAND_DESCRIPTORS`) with one canonical wire token per action and zero synonym strings:

| Subcommand (`MemorySubcommand`)       | Syntax                            | Behavior                                                                                                                                                          |
| :------------------------------------ | :-------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `List` (`MEMORY_SUBCMD_LIST`)         | `/memory` or `/memory list`       | Reports `enabled` state, topic count, and `<memory_catalog>` token usage (`catalog_tokens / MAX_MEMORY_CATALOG_TOKENS`).                                          |
| `On` (`MEMORY_SUBCMD_ON`)             | `/memory on`                      | Enables workspace memory prompt injection (`MemoryStore::set_enabled(true)`).                                                                                     |
| `Off` (`MEMORY_SUBCMD_OFF`)           | `/memory off`                     | Disables workspace memory prompt injection (`0` tokens injected into `Zone 0`).                                                                                   |
| `Add` (`MEMORY_SUBCMD_ADD`)           | `/memory add <key> <note>`        | Persists a Markdown memory topic to `.flm/memory/<key>.md` and `BookmarkStore`.                                                                                   |
| `Remove` (`MEMORY_SUBCMD_REMOVE`)     | `/memory remove <key>`            | Removes `<key>` from `MemoryStore` and `.flm/memory/<key>.md`.                                                                                                    |
| `Search` (`MEMORY_SUBCMD_SEARCH`)     | `/memory search <query>`          | Searches indexed topics via Hybrid Okapi BM25 ($k_1 = 1.2, b = 0.75$) + RRF ($k = 60$).                                                                           |
| `Condense` (`MEMORY_SUBCMD_CONDENSE`) | `/memory condense [--model <id>]` | Deduplicates and merges fragmented `.flm/memory/` topics (`condense_with_backend`), distilling merged clusters via `--model <id>` or `best_compaction_backend()`. |
| `Clear` (`MEMORY_SUBCMD_CLEAR`)       | `/memory clear`                   | Clears all workspace memory entries.                                                                                                                              |

- **Agent `#[llm_tool]` / `RustTool` (`MemoryCondenseTool`)**:
  For autonomous agent invocations, [`MemoryCondenseTool`](../../crates/flm-agent/src/tools/memory_condense.rs) (`TOOL_NAME_MEMORY_CONDENSE = "memory_condense"`) implements `llm_tool::RustTool` (`Params = MemoryCondenseArgs { dry_run: bool }`, `ToolSpec::for_rust_tool::<Self>(render_tool_memory_condense_description())` from `prompts/tools/memory_condense.tmpl.md`) returning a strongly-typed [`MemoryCondenseReport`](../../crates/flm-agent/src/tools/memory_condense.rs).

---

## 4. User-defined commands, `SKILL.md`, and project instructions (`AGENTS.md`)

A command is a `.tmpl.md` file in `prompts/commands/`; a skill is a directory containing `SKILL.md` (or legacy `skill.tmpl.md`) plus optional resources and bundled scripts. Both use YAML/`md-tmpl` frontmatter ([`agent_core.md`](../agent_core.md) §5.7):

```markdown
---
name: changelog
description: Draft a changelog entry from the current diff.
allowed-tools:
  - file_read
  - changes_read
---
```

### 4.1 Progressive Disclosure and the 0-Token Guarantee

To preserve model context budget while exposing rich domain capabilities, skills adhere to **Progressive Disclosure**:

1. **Zone 0c Metadata-Only Catalog ($\le 2\%$ Context Cap):** At turn 0 (`t = 0`), only the skill's `name`, `relative_path`, and `description` are loaded into the system prompt within a lightweight `<skills>` block:

   ```markdown
   <skills>
   You can use specialized skills for complex or domain-specific tasks. Each skill has a name, path, and description.

   If a skill is relevant to the user request, load its full instructions using `file_read` at the skill's path before proceeding:

   - **changelog** (`.agents/skills/changelog/SKILL.md`): Draft a changelog entry from the current diff.
     </skills>
   ```

2. **On-Demand Loading:** The agent is explicitly instructed to inspect full instructions via `file_read` only when relevant to the user prompt. Full instruction bodies are NEVER loaded upfront in Zone 0.
3. **0-Token Graceful Degradation:** When no workspace or user skills are discovered, `render_zone_0c_catalog` returns `""` (empty string), adding exactly **0 tokens** to the prompt.
4. **Robust Frontmatter Parsing:** The YAML parser supports block lists (`  - item`), inline lists (`[a, b]`), multiline folded/literal descriptions (`>`), hyphenated keys (`allowed-tools:`), and quote trimming, with graceful fallback to the first markdown heading when `description` is omitted.

### 4.2 Untrusted Project Instructions (`AGENTS.md`) and Action-Injection Defense

Repository instruction files (`AGENTS.md`, `CLAUDE.md`, `FLM.md`, `.ferrislm/instructions.md`) provide workspace conventions, but represent untrusted repository content that could attempt prompt injection.

1. **Quarantine Sanitization via `llm_tool`:** `flm_agent::hardening::sanitize_project_instructions` strips NUL bytes, escapes `</project_context>` breakout tags, and wraps untrusted instructions using `llm_tool::quarantine_tool_output`.
2. **Defanged Action Delimiters:** Control tokens and action-injection tags (`<tool_call>`, `<tool_response>`, `<|im_start|>`, `<|im_end|>`) inside `AGENTS.md` are defanged into inert text, preventing untrusted instructions from triggering unapproved tool calls or escaping system context.
3. **0-Token Degradation:** If no instruction files exist, `ProjectContext::render()` returns `None`, injecting 0 tokens into the prompt.

### 4.3 Policy Narrowing and Byte-Bound Consent

1. **`allowed_tools` Narrowing:** A skill can only **narrow** the active session policy (`allowed_tools ∩ session_policy`). Any attempt to request tools outside the user's granted permissions is stripped.
2. **Byte-Bound Consent:** Bundled scripts require recorded SHA-256 `ConsentRecord`s covering `SKILL.md` plus all bundled script bytes. Modifying any file invalidates consent and re-prompts the user.

### 4.4 UI and CLI Parity

Skills and project instructions are fully configurable across both CLI and Flutter UI:

- **CLI Commands:**
  - `/skills`: Formatted table showing skill name, source, relative path, and description.
  - `/skill-doctor`: Audits token consumption versus usage frequency across active skills.
  - `/reload-skills`: Dynamically rescans directories (`.agents/skills/`, `.claude/skills/`, `.ferrislm/skills/`) for added, edited, or removed skills without session restarts.
  - `/<skill_name> [args]`: Executes a skill on demand as a user-invocable slash command.
- **Flutter UI Parity:**
  - `SkillConsentDialog`: Surfaces requested permissions and bundled scripts with explicit Accept/Deny actions.
  - `ContextBudgetBar`: Visual Zone 0 breakdown displaying baseline skills token footprint.
  - `ContextInspectorSheet`: Detailed per-skill token accounting and active status.
  - `ComposerNotifier`: Live runtime slash command catalog autocomplete merging discovered skills seamlessly into `/`.

---

## 5. What is tested

Tests implemented and verified:

| Test                                                              | Location                                                            | Proves                                                                                                                                                                               |
| ----------------------------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------- | ------ | ------ | --- |
| `test_skill_frontmatter_block_and_inline_lists`                   | `crates/flm-agent/tests/test_skill_frontmatter_and_prompt.rs`       | YAML block arrays (`- item`), inline arrays (`[a, b]`), hyphenated keys (`allowed-tools:`), and quote trimming.                                                                      |
| `test_skill_frontmatter_multiline_folded_description`             | `crates/flm-agent/tests/test_skill_frontmatter_and_prompt.rs`       | Multiline folded (`>`) and literal descriptions parsed without data loss.                                                                                                            |
| `test_skill_frontmatter_fallback_to_markdown_heading`             | `crates/flm-agent/tests/test_skill_frontmatter_and_prompt.rs`       | Fallback extraction from the first `# Heading` when `description` is omitted in frontmatter.                                                                                         |
| `test_empty_skills_renders_zero_tokens`                           | `crates/flm-agent/tests/test_skill_frontmatter_and_prompt.rs`       | Zero-token guarantee: `render_zone_0c_catalog()` returns `""` when no skills exist.                                                                                                  |
| `test_zone_0c_catalog_renders_progressive_disclosure_directives`  | `crates/flm-agent/tests/test_skill_frontmatter_and_prompt.rs`       | Progressive disclosure catalog structure with relative paths and explicit `file_read` on-demand directives.                                                                          |
| `test_sanitize_project_instructions_defangs_actions_via_llm_tool` | `crates/flm-agent/tests/test_skill_frontmatter_and_prompt.rs`       | Untrusted `AGENTS.md` action-injection defense via `llm_tool::quarantine_tool_output`, stripping NULs, escaping breakout tags, and neutralizing `<tool_call>`, `<tool_response>`, `< | im_start | >`, `< | im_end | >`. |
| `test_skill_doctor_and_catalog_token_budget_cap`                  | `crates/flm-agent/tests/test_skill_doctor_and_focus_compact.rs`     | Enforces $\le 2\%$ context budget cap on Zone 0c catalog and audits token consumption in `/skill-doctor`.                                                                            |
| `test_focus_guided_compaction_and_preview`                        | `crates/flm-agent/tests/test_skill_doctor_and_focus_compact.rs`     | Focus-directed history compaction (`/compact [focus]`) rendering `<focus_directive>` in `summarise.tmpl.md`.                                                                         |
| `skill_cannot_widen_parent_capabilities`                          | `crates/flm-chat/tests/test_skill_loader_progressive_disclosure.rs` | Capability narrowing: skills can only narrow the active session policy (`allowed_tools ∩ parent_policy`).                                                                            |
| `test_skill_loader_sha256_narrowing`                              | `crates/flm-agent/tests/test_l30_security.rs:9`                     | SHA-256 byte-bound consent hashing for skills and bundled scripts.                                                                                                                   |
| `test_discover_project_context_formats_project_context`           | `crates/flm-cli/tests/test_project_context_discovery.rs`            | Project context discovery formats and sanitizes `<project_context>`.                                                                                                                 |
| `test_project_context_renders_none_when_empty`                    | `crates/flm-cli/tests/test_project_context_discovery.rs`            | Zero-token guarantee: `ProjectContext::render()` returns `None` when no instructions exist.                                                                                          |
| `runtime_slash_catalog_refresh_test`                              | `app/test/features/composer/composer_test.dart`                     | Flutter `ComposerNotifier` dynamic catalog refresh from runtime descriptors on skill reload.                                                                                         |
