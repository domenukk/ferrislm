# OpenCode Parity, Optimal CLI & Ecosystem Integration, Progressive Disclosure UX, & End-to-End Verification (`Track L130`–`Track L135`)

> **Status:** Normative Specification (`Track L130`–`Track L135`)
> **Related Documents:** [`DESIGN.md`](../../DESIGN.md) §8.4, [`user_control_plane.md`](user_control_plane.md) §6 & §11, [`agentic_loop_optimality.md`](agentic_loop_optimality.md) §3 & §11, [`application_surface.md`](application_surface.md), [`terminal_emulator_and_agent_console.md`](terminal_emulator_and_agent_console.md), [`mcp.md`](../agent/mcp.md), [`skills_and_commands.md`](../agent/skills_and_commands.md).

---

## 1. Executive Summary & Architectural Audit (`../opencode` vs. `ferrisLM`)

A comprehensive, code-level comparison between OpenCode (`packages/opencode`, `packages/tui`, `packages/app`, `packages/ui`) and `ferrisLM` (`crates/flm-agent`, `crates/flm-chat`, `crates/flm-cli`, `crates/flm-config`, `crates/flm-ffi`, `crates/flm-serve`, and `app/lib`) revealed two classes of gaps:

1. **Built-in-Library Subsystems Wired to Product Entry Points**:
   - **Post-Edit Auto-Formatter & LSP Diagnostics Loop**: `PostEditPipeline` (`crates/flm-agent/src/post_edit_hook/mod.rs`) implements language formatter execution and `lsp_diagnostics` collection, and `EditFileTool`, `WriteFileTool`, and `ApplyPatchTool` invoke `PostEditPipeline` inside `Tool::execute`.
   - **Workspace Snapshot `/undo` & `/redo` (`TurnVcsGuard`)**: `TurnVcsGuard` (`crates/flm-vcs/src/engine.rs`), `crates/flm-chat/src/commands/vcs_undo_redo.rs`, and `crates/flm-chat/src/commands/rewind_modes.rs` implement turn-level workspace checkpoints, and `RewindConfirmDialog` (`app/lib/src/features/timeline/rewind_confirm_dialog.dart`) renders the 4-way rewind modal, while `/undo` and `/redo` in `crates/flm-chat/src/commands/slash_commands/mod.rs` and `HistoryAndTimelineScreen` (`app/lib/src/features/timeline/presentation/history_and_timeline_screen.dart`) restore both conversation nodes and on-disk workspace files.
   - **Raw-Mode Terminal Keystroke Engine**: `InteractionEngine` (`crates/flm-chat/src/interaction/mod.rs`) and `InteractiveCliPromptSession` (`crates/flm-cli/src/repl_editor/raw_terminal_io/mod.rs`) implement chord dispatch, bracketed paste, `@file` fuzzy mentions, `/command` completion popups, and `!shell` mode, while `crates/flm-cli/src/cmd/chat/mod.rs` still reads user input through blocking cooked `stdin().lock().read_line()`.
   - **Unmounted Flutter Workbench Views**: `DiffView` (`app/lib/src/features/review/diff_view.dart`), `RecentChangesView` (`app/lib/src/features/review/recent_changes_view.dart`), `ChildFocusView` (`app/lib/src/features/swarm/child_focus_view.dart`), `RunTreeSheet` (`app/lib/src/features/swarm/run_tree_sheet.dart`), and `CollapsibleSwarmTranscriptCard` (`app/lib/src/features/swarm/collapsible_swarm_transcript_card.dart`) are implemented in `app/lib/src/features/` and ready to be mounted into `ChatScreen` (`app/lib/src/features/chat/presentation/chat_screen.dart`).
2. **Net-New Capabilities Required for Ideal Agentic Ergonomics**:
   - **9-Strategy Fuzzy Replacement Cascade in `edit_file`**, atomic multi-hunk `multiedit`, semantic `codesearch`, and interactive **Doom-Loop Detection** (`crates/flm-agent/src/agent_loop/loop_detector.rs` pausing for `Decision::AskUser` when identical tool calls repeat $\ge 3$ times).
   - **Zero-Friction CLI Entry & Remote Attach**: Running bare `flm` in any repository launches the interactive agent session directly; `flm attach <url>` attaches the terminal CLI/TUI to a running background or remote `flm serve` instance.
   - **Ecosystem Interoperability**: Agent Client Protocol (`flm acp` over JSON-RPC stdio for Zed, Neovim, and JetBrains), GitHub PR & Actions integration (`flm pr <number>`, `flm github`), MCP OAuth 2.0 PKCE + `@mcp:` resources + `/mcp:` prompts, and zero-migration reading of `.claude/`, `.cursor/rules/`, `.github/copilot-instructions.md`, and `.opencode/`.
   - **Three-Tier Progressive Disclosure UX**: Showing ongoing agent actions (file reads, searches, thinking topics, edits, shell tails, subagents) in real time without visual clutter, auto-collapsing completed intermediate steps while keeping failed commands expanded and visually emphasizing the final assistant answer.

---

## 2. Agent Core & Tooling Optimality (`Track L130`)

### 2.1 Closed-Loop Post-Edit Formatter + LSP Diagnostics (`L130.A`)

Every mutating file tool (`edit_file` in `crates/flm-agent/src/tools/fs/edit_file/mod.rs`, `write_file` in `crates/flm-agent/src/tools/fs/write_file.rs`, `apply_patch` in `crates/flm-agent/src/tools/apply_patch.rs`, and `multiedit` in `crates/flm-agent/src/tools/fs/multiedit.rs`) MUST execute the workspace `PostEditPipeline` (`crates/flm-agent/src/post_edit_hook/mod.rs`) immediately after writing to disk and before returning `ToolOutput` to the model:

1. **Auto-Formatting**: Run the language formatter configured for the file extension (`rustfmt`, `dart format`, `prettier`, `biome`, `ruff format`, `gofmt`, `clang-format`, `shfmt`, `taplo`, etc.) and update the on-disk file hash in `FileAccessLedger` (`crates/flm-agent/src/tools/fs/ledger/mod.rs`) so subsequent edits never fail with a false stale-read conflict caused by formatter whitespace changes.
2. **Inline Compiler & LSP Diagnostics**: Query `LspDiagnosticsTool` (`crates/flm-agent/src/post_edit_hook/mod.rs`) for the modified file (plus up to `MAX_DIAGNOSTIC_PROJECT_FILES = 5` affected workspace files) and append `<diagnostics file="...">ERROR [line:col] ...</diagnostics>` directly to the tool output string so the model repairs syntax and type errors on its very next step without needing a separate build command.
3. **Full `HookEvent` Lifecycle & Pre-Approval Unified Diffs (`crates/flm-chat/src/turn/turn_exec/mod.rs` & `crates/flm-chat/src/turn/turn_tool_dispatch/mod.rs`)**: Fire all 12 `HookEvent`s defined in `crates/flm-agent/src/hooks.rs` during `flm-chat` turn execution, and compute unified `diff_preview` for `edit_file`, `file_write`, and `apply_patch` before emitting `ChatEvent::ApprovalNeeded`.

### 2.2 9-Strategy Fuzzy Replacement Cascade, `multiedit`, `codesearch`, `file_read`/`shell` Ergonomics, & Doom-Loop Guard (`L130.B`)

1. **9-Strategy Fuzzy Replacement Cascade (`crates/flm-agent/src/tools/fs/edit_file/mod.rs`)**:
   When exact substring matching of `old_string` fails, `edit_file` evaluates a deterministic 9-tier fallback cascade before returning an error:
   - Tier 1: `ExactReplacer` (byte-exact match)
   - Tier 2: `LineTrimmedReplacer` (ignores leading/trailing whitespace per line while preserving target indentation)
   - Tier 3: `BlockAnchorReplacer` (matches first and last anchor lines + Levenshtein middle-block similarity $\ge 0.85$)
   - Tier 4: `WhitespaceNormalizedReplacer` (collapses internal runs of spaces/tabs)
   - Tier 5: `IndentationFlexibleReplacer` (matches relative indentation deltas after stripping common leading indent)
   - Tier 6: `EscapeNormalizedReplacer` (normalizes escaped `\n`, `\t`, `\"` sequences from model JSON)
   - Tier 7: `TrimmedBoundaryReplacer` (strips leading/trailing blank lines on `old_string`)
   - Tier 8: `ContextAwareReplacer` (uses surrounding context lines to disambiguate when multiple candidates exist)
   - Tier 9: `MultiOccurrenceReplacer` (when `replace_all: true` is specified)
2. **Atomic Sequential `multiedit` Tool (`crates/flm-agent/src/tools/fs/multiedit.rs`)**:
   Accepts `{ path, edits: [{ old_string, new_string, replace_all? }] }`, applying all hunks sequentially in memory, verifying zero overlapping conflict, writing atomically once, and running `PostEditPipeline` once at the end.
3. **Semantic & Structural `codesearch` Tool (`crates/flm-agent/src/tools/codesearch.rs`)**:
   Provides symbol/AST-aware repository code search and external documentation/API snippet search (`Exa` / `Sourcegraph` / local symbol index) alongside `grep`.
4. **`file_read` (`crates/flm-agent/src/tools/fs/read.rs`) & `shell` (`crates/flm-agent/src/tools/shell/mod.rs`) Ergonomic & Security Upgrades**:
   - `file_read`: When called on a directory, return paginated directory entries (`[DIR]` markers) instead of failing; on `ENOENT`, fuzzy-search the parent directory and suggest `"Did you mean ...?"`; on image/PDF files, return multimodal `ContentPart` payloads; and walk upward from the read file's directory to the workspace root lazily injecting unseen subdirectory `AGENTS.md` / `CLAUDE.md` instructions once per session.
   - `shell`: Parse commands for external directory traversal (`cd`/`rm`/`cp`/`mv` outside workspace) routed through `outside_access`; use command-prefix arity (`cargo test *`, `git checkout *`) when persisting `[a] Always allow` rules; spill un-truncated output (`> 2,000` lines or `50 KiB`) to a session scratch file referenced in the truncation footer; and enforce Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) + AppContainer/restricted-token sandboxing in `crates/flm-agent/src/tools/shell_sandbox/mod.rs`.
5. **Doom-Loop Detection (`crates/flm-agent/src/agent_loop/loop_detector.rs` & `crates/flm-agent/src/security/hardening/mod.rs`)**:
   Tracks a sliding window of `(tool_name, canonical_args_sha256, outcome_fingerprint)` across the active turn. When the model invokes the identical tool with identical arguments `DOOM_LOOP_THRESHOLD = 3` times consecutively, execution pauses and requests explicit user approval (`Decision::AskUser`) allowing the user to steer, abort, or permit continuation.

### 2.3 Bidirectional `/undo` & `/redo`, Custom Markdown Commands, Enforced `Plan` Mode (`plan_enter`/`plan_exit`), `todowrite`/`todoread`, & `batch` (`L130.C` & `L130.D`)

1. **Snapshot-Backed `/undo` & `/redo` (`crates/flm-chat/src/commands/vcs_undo_redo.rs`, `crates/flm-vcs/src/engine.rs`)**:
   - Before every mutating turn, `TurnVcsGuard` records the pre-turn Jujutsu/Git tree state (`pre_turn_tree_id`). On turn completion, it records `post_turn_tree_id` and computes a structured `TurnDiffSummary { files_changed, insertions, deletions, per_file_diffs }`.
   - `/undo` (or `Ctrl+X U`) rewinds the conversation trajectory pointer by one turn, restores the working copy to `pre_turn_tree_id`, and pushes the undone `(TurnNodeId, post_turn_tree_id)` onto the session's `RedoStack`.
   - `/redo` (or `Ctrl+X R`) pops `RedoStack`, advances the conversation trajectory pointer back to the undone turn, and restores `post_turn_tree_id` on disk.
2. **Custom Markdown Slash Command Templates (`.flm/commands/*.md` & `.opencode/command/*.md`)**:
   - Extend `crates/flm-chat/src/commands/` to load user-defined and project-defined Markdown command templates with YAML frontmatter (`description`, `agent`, `model`, `subtask: true|false`).
   - Support positional argument substitution (`$ARGUMENTS`, `$1`..`$9`), inline file injection (`@path/to/file`), and shell output interpolation (`` !`git diff --staged` ``) gated by `CommandSafetyPolicy`.
3. **Enforced `Plan` Mode (`plan_enter`/`plan_exit`), Live Session `todowrite`/`todoread` Dock, & Parallel `batch` Tool (`L130.D`)**:
   - In `SessionExecutionMode::PlanReadOnly`, block all file mutations except writes to `.flm/plans/<session_id>.md`, and provide `plan_enter` / `plan_exit` (`crates/flm-agent/src/tools/plan_mode.rs`) so the agent can request user approval on a completed plan and transition into `Standard` (`Build`) mode.
   - Provide `todowrite` and `todoread` (`crates/flm-agent/src/tools/todo_tool.rs`) updating a structured per-session checklist (`pending`, `in_progress`, `completed`, `cancelled`) rendered in the live Todo dock (`Ctrl+T` / `AppToggleTodos`) in both CLI and Flutter.
   - Provide `batch` (`crates/flm-agent/src/tools/batch.rs`) to execute up to $N$ independent tool calls concurrently in a single turn step.

---

## 3. Optimal CLI Interface & Ecosystem Interoperability (`Track L131`)

### 3.1 Zero-Friction CLI Entry, Piping, `flm attach`, Interactive `flm tui`, & Session Worktrees (`L131.A` & `L131.D`)

1. **Smart Default `flm` Entry (`crates/flm-cli/src/main.rs`)**:
   - `flm` (no subcommand) in an interactive TTY opens the agentic workspace session (`flm chat --agent`) rooted at `std::env::current_dir()`, auto-resuming or creating a project session.
   - `flm "fix the failing test in parser.rs"` starts an interactive turn immediately with that initial prompt.
   - `git diff | flm "write a commit message"` detects `!stdin.is_terminal()`, attaches piped `stdin` as a `<piped_stdin>` context block, streams the completion to `stdout`, and exits cleanly (`--format json|ndjson|markdown|text` and `--output-schema <path>`).
2. **Client/Server TUI Detach & Remote Attach (`flm attach <url>`, `crates/flm-cli/src/cmd/`)**:
   - Decouple `TurnDriver` (`crates/flm-cli/src/cmd/turn_driver.rs`) over a unified session transport trait implemented for both in-process `ChatApp` and remote `flm-serve` HTTP + WebSocket/SSE (`crates/flm-chat/src/remote_transport/mod.rs`).
   - `flm serve --daemon` runs the inference & agent engine in the background; `flm attach http://127.0.0.1:8080` (or a remote workstation / Android phone server) attaches the local terminal REPL/TUI with zero model reload latency.
3. **Interactive Multi-Pane `flm tui` (`crates/flm-cli/src/cmd/tui_dashboard/mod.rs`), `flm workspace diff/revert` (`crates/flm-cli/src/cmd/workspace_cmd.rs`), OSC 52 `/copy`, `flm export/stats`, & Session Worktrees (`L131.D`)**:
   - Upgrade `execute_tui_dashboard` (`crates/flm-cli/src/cmd/tui_dashboard/mod.rs`) from a 1-frame snapshot into an interactive `crossterm` multi-pane event loop when `--once` is not passed (`[s]` Subagents, `[d]` Diff Review, `[t]` Tasks/Timers, `[Enter]` Attach/Inspect Subagent, `[c]` Cancel, `[p]` Pause/Resume, `[q]` Back).
   - Connect `flm workspace diff` and `flm workspace revert` (`crates/flm-cli/src/cmd/workspace_cmd.rs`) to `flm-vcs`, connect `/copy` (`crates/flm-chat/src/commands/slash_commands_ext.rs`) to native OS clipboard + OSC 52 (`\x1b]52;c;<base64>\x07`), add `flm export [--sanitize]` and `flm stats [--days N]`, and support isolated per-session git/jj worktrees (`flm chat --worktree` / `/worktree`).

### 3.2 Ecosystem Bridges: `flm acp`, `flm pr`, `flm github`, MCP OAuth, & Zero-Migration Config Discovery (`L131.B` & `L131.C`)

1. **Agent Client Protocol (`flm acp`, `crates/flm-cli/src/cmd/`)**:
   - Implements the standard JSON-RPC 2.0 over `stdio` Agent Client Protocol so Zed, Neovim (`avante.nvim` / `codecompanion.nvim`), and JetBrains IDEs can spawn `flm acp` as a native coding agent with streaming diffs, tool approvals, and `@` context.
2. **IDE Selection & Diagnostics Bridge (`crates/flm-serve/src/api/flm.rs`)**:
   - Exposes `POST /v1/flm/ide/context` on `flm-serve` and `EmbeddedServer` (`crates/flm-ffi/src/api/embedded_server/routes.rs`) (and auto-connects when `TERM_PROGRAM=vscode`) to receive live `{ active_file, cursor_line, selection_range, selected_text, visible_diagnostics }` from VS Code / Cursor / Zed extensions and surface it as an `[Active IDE Selection]` chip in both CLI and Flutter.
3. **GitHub PR & Issue Automation (`flm pr <number>` & `flm github`, `crates/flm-cli/src/cmd/`)**:
   - `flm pr <number>` fetches the PR branch, review comments, and failing CI logs, checks out a worktree (`flm-vcs`), and pre-populates the agent session context.
   - `flm github run` executes in GitHub Actions when `/flm` is mentioned in an issue or PR review comment.
4. **Full MCP Client + Server + OAuth 2.0 PKCE (`crates/flm-agent/src/mcp/`)**:
   - Adds OAuth 2.0 PKCE loopback authentication (`flm mcp auth <server>`) with token storage in `SecretStore` (`crates/flm-config/src/secrets.rs`), `@mcp:<server>:<uri>` resource attachment in the composer, and `/mcp:<server>:<prompt>` slash command expansion.
5. **Zero-Migration Ecosystem Compatibility (`crates/flm-config/src/precedence.rs` & `crates/flm-config/src/precedence/layer_merge.rs`)**:
   - Automatically discovers and merges read-only project rules, skills, custom commands, and MCP server definitions from `.flm/`, `.ferrislm/`, `.claude/` (`CLAUDE.md`, `.claude/commands/*.md`, `.claude/agents/*.md`, `.claude/settings.json`), `.opencode/` (`opencode.json`, `.opencode/agent/*.md`, `.opencode/command/*.md`), `.cursor/rules/*.mdc`, and `.github/copilot-instructions.md` with explicit source provenance in `flm config show --provenance`.

---

## 4. Configuration Improvements (`Track L132`)

1. **Hierarchical Config Precedence, Ancestor Monorepo Merging, Interpolation, & Provenance (`flm config show --provenance` & `flm config schema`)**:
   - Precedence chain in `crates/flm-config/src/precedence.rs`: `Built-in Defaults` < `Global (~/.config/ferrislm/agent.toml)` < `Ecosystem Compat (.claude / .opencode / .cursor)` < `Project Ancestors (git root -> cwd .flm/agent.toml)` < `Local Override (.flm/agent.local.toml)` < `Env Vars (FLM_*)` < `CLI Flags`, with `{env:VAR}` and `{file:path}` interpolation.
   - `flm config schema` emits a draft-2020-12 JSON Schema for `agent.toml` so editors provide inline validation and autocomplete.
2. **Declarative Agent Profiles (`[agents.<name>]` & `.flm/agents/*.md`)**:
   - First-class configuration for `build` (full tools), `plan` (read-only exploration + plan editing, denying file mutations), `explore` (fast read-only subagent), `verify` (test/lint verification subagent), and `compaction`, each with optional `model`, `temperature`, `thinking_budget`, and tool allow/deny overrides.
3. **Pattern-Matched Tool Permission Matrix (`[permissions.<tool>]`) & Auto-Persistence**:
   - Supports glob pattern rules per tool (`"cargo test*" = "allow"`, `"git status*" = "allow"`, `"git push*" = "ask"`, `"rm -rf *" = "deny"`). Choosing `[a] Always allow prefix` in a CLI or Flutter approval prompt writes the rule back via `HotReloadConfigEngine` (`crates/flm-config/src/hot_reload.rs`).
4. **First-Class `[lsp]` and `[formatters]` Sections in `FlmConfig` (`crates/flm-config/src/schema/mod.rs`)**:
   - Configures per-language LSP server commands, initialization options, and post-edit formatters with sensible built-in defaults.

---

## 5. Complete Keyboard Shortcuts & Progressive Disclosure UX (`Track L133` & `Track L134`)

### 5.1 Complete CLI & Flutter Keyboard Shortcut Matrix (`crates/flm-config/src/keybindings/keybindings_actions.rs`)

Building on the 7-context stack in `user_control_plane.md` §11.3 (`Confirmation` > `Autocomplete` > `HistorySearch` > `DiffAndRewind` > `ModalPicker` > `Chat` > `Global`), `KeyAction` (`crates/flm-config/src/keybindings/keybindings_actions.rs`) and `InteractionEngine` (`crates/flm-chat/src/interaction/mod.rs`) implement subagent session navigation, turn undo/redo, copy, compact, timeline, and a Which-Key chord hint overlay (`<leader>` = `Ctrl+X`, `WhichKeyHintDto`):

| Category              | Action                                   | Primary Shortcut             | Alternate / Leader Chord             | `KeyAction` Variant                     |
| --------------------- | ---------------------------------------- | ---------------------------- | ------------------------------------ | --------------------------------------- |
| **Turn & Disclosure** | Stop active turn or running tool         | `Esc` (streaming) / `Ctrl+C` | `Ctrl+C Ctrl+C` (exit)               | `AppInterrupt` / `AppExit`              |
| **Turn & Disclosure** | Toggle tool output details / fold groups | `Ctrl+O`                     | `Ctrl+X D`                           | `AppToggleTranscript`                   |
| **Turn & Disclosure** | Toggle thinking / reasoning blocks       | `Alt+T`                      | `Ctrl+X T`                           | `ChatThinkingToggle`                    |
| **Turn & Disclosure** | Toggle live Todo / Plan checklist        | `Ctrl+T`                     | —                                    | `AppToggleTodos`                        |
| **Turn & Disclosure** | Background active shell / subagent task  | `Ctrl+B`                     | `Ctrl+Shift+B`                       | `TaskBackground`                        |
| **Turn & Disclosure** | Show Which-Key shortcut overlay          | `?` (empty prompt) / `F1`    | `Ctrl+X ?` (or 400ms after `Ctrl+X`) | `AppShortcutsHelp`                      |
| **Composer Input**    | Submit prompt (or steer running turn)    | `Enter`                      | —                                    | `ChatSubmit`                            |
| **Composer Input**    | Queue follow-up for next turn            | `Ctrl+X Enter`               | `Alt+Shift+Enter`                    | `ChatQueueSteer`                        |
| **Composer Input**    | Insert newline without submitting        | `Shift+Enter` / `Alt+Enter`  | `Ctrl+J` / `\` + `Enter`             | `ChatNewline`                           |
| **Composer Input**    | Cycle mode (`Build` ⇄ `Plan` ⇄ `Auto`)   | `Shift+Tab`                  | `Tab` (when no popup open)           | `ChatCycleMode`                         |
| **Composer Input**    | Open `$VISUAL` / `$EDITOR` on draft      | `Ctrl+G`                     | `Ctrl+X E` / `Ctrl+X Ctrl+E`         | `ChatExternalEditor`                    |
| **Composer Input**    | Paste clipboard image or bracketed text  | `Ctrl+V` / `Alt+V`           | —                                    | `ChatPasteImage`                        |
| **Composer Input**    | Push / Pop prompt draft stash            | `Ctrl+S` / `Ctrl+U`          | `Ctrl+X S`                           | `ChatStashPush` / `ChatStashPop`        |
| **Composer Input**    | Reverse history search                   | `Ctrl+R`                     | `Up` / `Down`                        | `HistorySearchNext`                     |
| **Subagent Tree**     | Enter active / first child subagent      | `Ctrl+X Down`                | —                                    | `SessionChildEnter`                     |
| **Subagent Tree**     | Cycle next / prev sibling subagent       | `Ctrl+X Right` / `Left`      | `Alt+]` / `Alt+[`                    | `SessionChildNext` / `SessionChildPrev` |
| **Subagent Tree**     | Return to parent session                 | `Ctrl+X Up`                  | `Backspace` (in child header)        | `SessionParent`                         |
| **Session & Undo**    | Undo last turn + restore file snapshot   | `Ctrl+X U`                   | `/undo`                              | `MessagesUndo`                          |
| **Session & Undo**    | Redo undone turn + file snapshot         | `Ctrl+X R`                   | `/redo`                              | `MessagesRedo`                          |
| **Session & Undo**    | Copy last response / code block          | `Ctrl+X Y`                   | `/copy`                              | `MessagesCopy`                          |
| **Session & Undo**    | Compact context window                   | `Ctrl+X C`                   | `/compact`                           | `SessionCompact`                        |
| **Session & Undo**    | Open turn timeline / rewind picker       | `Esc Esc` (`< 400ms`)        | `Ctrl+X G` / `/timeline`             | `ChatRewindPicker` / `SessionTimeline`  |
| **Session & Undo**    | Open Model Picker / Command Palette      | `Alt+P` / `Ctrl+K`           | `Ctrl+X M` / `Ctrl+X P`              | `ChatModelPicker` / `AppCommandPalette` |

### 5.2 Three-Tier Progressive Disclosure for Ongoing Agent Execution (CLI & Flutter UI)

Both `crates/flm-cli/src/cmd/tool_stream_renderer.rs` and the Flutter transcript (`app/lib/src/features/chat/presentation/`) implement the **Three-Tier Progressive Disclosure Contract** over `crates/flm-chat/src/turn/trajectory_view.rs`:

1. **Tier 1 — Smart Grouping & Auto-Collapse of Intermediate Steps**:
   - **Tier 1A (Coalesced Read-Only Exploration)**: While a read-only tool (`read_file`, `list_dir`, `glob`, `grep`, `web_search`) is running, display a single muted spinner line (`⠋ Reading crates/flm-cli/src/cmd/chat/mod.rs (L600–720)…`). Upon completion, consecutive read-only tool calls coalesce into a **single expandable summary pill**:
     `▸ Explored 5 files · Searched 2 patterns (1.1s)  [Ctrl+O to expand]`
   - **Tier 1B (Topic-Extracted Auto-Collapsing Thinking)**: While `<think>` tokens stream, extract the latest Markdown heading or bold topic phrase and render a live header (`⠋ Thinking: Checking Windows path rules… (1.4s)`) with a rolling 3-line dim preview. The instant the first tool call or final answer token arrives, **auto-collapse** the thought block to a single muted line:
     `▸ Thought · Checking Windows path rules (1.8s · 142 tok)  [Alt+T to view]`
   - **Tier 1C (Compact Action Cards for Edits, Shell, & Subagents)**:
     - _File Edits_: Render a compact card with `+added / -removed` counts, inline formatter + LSP status, and a 4-line diff preview (`✎ Edited crates/flm-cli/src/cmd/chat/mod.rs (+18 -4) · ✓ rustfmt · ✓ LSP: 0 errors`).
     - _Shell Commands_: Show a live **rolling 5-line stdout/stderr tail** while running; collapse to a 1-line summary (`✓ $ cargo test (0.8s)`) when `exit_code == 0`, or **auto-expand the last 15 lines of stderr in red when `exit_code != 0`**.
     - _Subagents_: Render a live mini-card (`▣ Subagent #1 · Windows Researcher [flash] · Step 3 · ⠋ shell: cargo check  [Ctrl+X ↓ Inspect]`) that collapses on completion or opens `ChildFocusView` (`app/lib/src/features/swarm/child_focus_view.dart`) / CLI child focus on `Ctrl+X Down`.
2. **Tier 2 — Pinned Live Execution Status Footer (Zero Scrollback Pollution)**:
   - Pinned directly above the composer in both CLI and Flutter, redrawn in place while streaming and cleared on turn completion:
     - Line 1: `⠋ [Wave 2 · 2/3 tools] · Subagents: 1 active · Local GPU: 68.4 tok/s · Context: 11%`
     - Line 2: `[Esc] Stop  [Ctrl+O] Details (7 folded)  [Alt+T] Thoughts  [Ctrl+B] Background  [Enter] Steer`
3. **Tier 3 — Visually Emphasized Final Assistant Answer**:
   - Preceding `Thought` and `Explored N files` pills stay folded in low-contrast muted styling (`ANSI_DIM` in CLI; `surfaceContainerLow` in Flutter), a 1-line **Turn Changes Summary Banner** (`✎ Modified 2 files (+34 -8) · [Ctrl+X U] Undo · [Diff]`) precedes the answer, and the **Final Assistant Answer** renders with full-contrast typography, a distinct left accent bar (`┃`), syntax-highlighted code blocks, and quick action hints (`[Ctrl+X Y] Copy`).

---

## 6. End-to-End Verification Architecture (`Track L135`)

| Verification Domain                                            | Target Suite Location                                                                   | What It Proves End-to-End                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1. CLI Shortcuts, Popups & Progressive Rendering**           | `crates/flm-cli/tests/test_cli_control.rs` & `crates/flm-cli/tests/test_turn_driver.rs` | Drives `InteractiveCliPromptSession` + `TurnDriver` over `ScriptedMemoryTerminalIo` and a VT100/ANSI virtual screen-buffer state machine: verifies every shortcut/chord in §5.1, bracketed multi-line paste, `/` and `@` popup navigation, coalesced `▸ Explored N files` rows, auto-collapsed `▸ Thought` headers, auto-expanded failed shell stderr, `Ctrl+O`/`Alt+T` toggling, plus a real ConPTY/PTY test via `crates/flm-agent/src/terminal/pty_host/mod.rs`. |
| **2. Closed-Loop Edit $\to$ Format $\to$ LSP $\to$ Undo/Redo** | `crates/flm-chat/tests/test_agentic_loop_optimality.rs`                                 | Verifies that `edit_file` runs post-edit formatting and LSP diagnostics and returns `<diagnostics>` to the model; verifies 9-tier fuzzy `edit_file` matching and loop detection; verifies `/undo` (`Ctrl+X U`) and `/redo` (`Ctrl+X R`) restore exact on-disk file states.                                                                                                                                                                                         |
| **3. OS Integrations (Clipboard, `$EDITOR`, Job Objects)**     | `crates/flm-agent/tests/` & `crates/flm-cli/tests/`                                     | Verifies PNG clipboard image paste (`ChatPasteImage`) + OSC 52 copy, `$EDITOR` raw-mode suspend/resume (`ExternalEditorRunner`), Windows Job Object grandchild process-tree termination on `Esc` cancel, and `\\?\` verbatim/symlink path containment in `crates/flm-agent/src/tools/fs/outside_access.rs`.                                                                                                                                                        |
| **4. MCP Client/Server, OAuth PKCE, & Taint Lockout**          | `crates/flm-agent/tests/`                                                               | Spins up an in-process mock MCP server (`stdio` + HTTP/SSE + OAuth 2.0 PKCE loopback): verifies tool discovery/invocation, `@mcp:` resource injection, `/mcp:` prompt expansion, token refresh on `401`, and `TurnTaint` lockout of unapproved high-risk commands after ingesting untrusted MCP output.                                                                                                                                                            |
| **5. Flutter App Composer, Disclosure & Mounted Views**        | `app/test/` & `app/integration_test/`                                                   | `WidgetTester` + native desktop integration suite verifying keyboard-only `/` and `@` popups in `ChatComposer`, progressive-disclosure folding (`CollapsedStepGroup`, `CollapsibleThinkingBlock`), mounted `ChildFocusView` subagent steering, mounted `DiffView` / `RecentChangesView` drawer, and `RewindConfirmDialog` FFI execution.                                                                                                                           |
