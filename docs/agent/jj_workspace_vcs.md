# In-Process Jujutsu (`jj-lib`) + `BoxVfs` + Kernel Sandbox Architecture

Reference specification for ferrisLM's un-bypassable workspace version control, universal diff engine, conversational tree branching, and multi-agent algebraic conflict resolution across Desktop, Mobile (iOS/Android), and WebAssembly (`wasm32`).

---

## 1. Motivation & Core Architectural Insight

### 1.1 Why Tool-Level File Wrappers (`file_write`) Are Insufficient

In an autonomous coding and research assistant, agents do not modify files solely through structured tool calls like `file_write` or `edit_file`. Agents routinely invoke `run_command` to execute:

- Code formatters and linters (`cargo fmt`, `dart format .`, `eslint --fix`, `rustfmt`)
- In-place text and AST transformations (`sed -i 's/foo/bar/g'`, `awk`, `patch -p1`, `perl -pi`)
- Scripting languages and code generators (`python3 ./codegen.py`, `node build.js`, `protoc`)
- Package managers and build tools (`cargo fix`, `npm install`)

If workspace snapshotting and diffing are implemented only inside `FileWriteTool`:

1. **Total Blindness to Subprocess Edits**: Any file created, modified, or deleted by `python3`, `cargo fmt`, `sed`, or a shell pipeline writes directly to the OS filesystem (`std::fs`), completely side-stepping the `FileWriteTool` wrapper.
2. **Silent Diffs & Corrupted UI**: The UI shows zero file diffs for turns where shell scripts mutated the repository.
3. **Broken Conversational Branching & Undo**: When a user clicks **"Revert Turn"** or switches sibling conversation branches (`1/3` $\leftrightarrow$ `2/3`), files modified by shell commands remain stranded on disk, corrupting the workspace state.

### 1.2 Why `flm-box` (`BoxVfs`) and `jj-lib` Solve Orthogonal Halves of the Problem

| Layer                         | Component                                                       | Core Responsibility                                                                                                                                                                | Why It Cannot Be Replaced by the Other                                                                                                                                                                                          |
| :---------------------------- | :-------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Execution & Shell Seam**    | **`crates/flm-box`** (`BoxVfs` + pure-Rust POSIX applets)       | Provides in-process `sh`, `grep`, `sed`, `awk`, `find`, `patch`, `curl`, `wget` and virtual filesystem I/O (`BoxVfs`) across iOS, Android, Web OPFS, and Desktop.                  | **`jj-lib` is not a shell or command interpreter.** On iOS (`fork()` forbidden by XNU sandbox) and WebAssembly (no `/bin/sh` or `std::fs`), `flm-box` provides the execution environment so agent shell scripts run in-process. |
| **Version Control & History** | **`crates/flm-vcs`** (Embedded pure-Rust `jj-lib`)              | Un-bypassable working-copy snapshotting (`LockedWorkingCopy::snapshot()`), tree diffing, revision DAGs (`ChangeId`), operation log (`OpStore`), and algebraic $N$-way tree merges. | **`BoxVfs` is not a version control system.** `jj-lib` tracks full Merkle tree history, computes unified diffs across arbitrary disk mutations, and merges concurrent subagent branches.                                        |
| **Path Containment**          | **Kernel Sandbox** (`Landlock` / Seatbelt / `BoxVfs` root lock) | Enforces that native subprocesses (`run_command`) can only write inside `workspace_root` (plus ephemeral `/tmp/flm-sandbox-<turn_id>`).                                            | Ensures no rogue subprocess can side-step `jj-lib` by mutating files outside the tracked workspace directory tree.                                                                                                              |

---

## 2. In-Process Embedding of `jj-lib` (Zero External Binary Dependency)

`jj` (Jujutsu) is architected as an embeddable pure-Rust library crate (`jj-lib`), cleanly separated from its CLI frontend (`jj-cli`). By linking `jj-lib` directly into the Rust workspace (`crates/flm-vcs`, depended on by `flm-agent` and `flm-chat`), ferrisLM gains full VCS capabilities in-process without spawning external binaries.

### 2.1 Pluggable Storage Backends Across All 5 Target Triples

```mermaid
flowchart TD
    AGENT["flm-agent / Turn Executor"] --> VCS["flm-vcs (Embedded jj-lib)"]
    VCS --> WC["LockedWorkingCopy::snapshot()"]
    VCS --> OP["OpStore (Transactional Operation Log)"]
    VCS --> DAG["Revision DAG (ChangeId -> CommitId)"]

    subgraph Storage Backends
        GIX["Colocated Git Backend (Pure-Rust gix / gitoxide)"]
        NATIVE["Native BoxVfs Backend (SimpleBackend over BoxVfs)"]
    end

    VCS --> GIX
    VCS --> NATIVE
    GIX --> DISK["Desktop & Mobile Local Disk (.jj/ + .git/)"]
    NATIVE --> OPFS["WebAssembly OPFS / BrowserLocalDirVfs / iOS Container"]
```

1. **Desktop (`linux-x64`, `macos-arm64`, `windows-x64`) & Android (`android-arm64`) — Colocated Git Mode (`gix`)**:
   - Uses `jj-lib` with the pure-Rust **`gix` (`gitoxide`)** storage backend (zero C `libgit2` FFI dependency).
   - When opened in an existing Git repository (`.git/`), `flm-vcs` initializes a colocated `.jj/` directory sharing the Git object store.
   - Any commit or snapshot created by the agent in-process is immediately visible to developers running `jj status`, `jj log`, `jj diff`, or `git status` in their external terminal or IDE.
2. **iOS (`aarch64-apple-ios`) & WebAssembly (`wasm32-unknown-unknown`) — `BoxVfs` Native Backend**:
   - Implements `jj_lib::backend::Backend`, `jj_lib::op_store::OpStore`, and `jj_lib::working_copy::WorkingCopy` over `Arc<dyn BoxVfs>`.
   - Stores Merkle trees, blobs, and operation logs directly inside iOS security-scoped containers or browser Origin Private File System (`OPFS`) / `FileSystemDirectoryHandle`.

---

## 3. Un-Bypassable Turn & Tool Snapshot Lifecycle

Because `jj-lib` implements **Working-Copy-as-a-Commit**, `flm-agent` wraps every tool execution (both `file_write`/`edit_file` AND arbitrary `run_command` shell invocations) in a deterministic snapshot sandwich:

### 3.1 The 4-Phase Snapshot Sandwich

```rust
pub struct TurnVcsGuard {
    pub op_before: OperationId,
    pub commit_before: CommitId,
    pub change_id: ChangeId,
}
```

1. **Phase 1: Pre-Execution Checkpoint (`before_tool_dispatch`)**:
   - Before executing any tool call in turn $T$, `JjWorkspaceEngine::begin_tool_step()` snapshots the working copy (capturing any external edits the user made in their IDE since the last turn) and records `TurnVcsGuard { op_before, commit_before, change_id }`.
   - This `OperationId` is persisted in `DurableOrchestrator` as `pre_edit_vfs_snapshot_id`.
2. **Phase 2: Tool Execution (Direct or Subprocess)**:
   - The tool executes. Even if the tool is `run_command("bash -c 'python3 refactor.py && cargo fmt'")` which modifies 50 files directly via OS syscalls and side-steps `FileWriteTool`, execution proceeds inside the workspace directory.
3. **Phase 3: Post-Execution Working-Copy Snapshot (`after_tool_dispatch`)**:
   - Immediately after the tool or subprocess exits, `JjWorkspaceEngine::finish_tool_step(guard)` calls `LockedWorkingCopy::snapshot()`.
   - Using fast `mtime` + size + inode stat caching (and platform `fsmonitor` where available), `jj-lib` scans the workspace directory on disk, detects every file created, modified, or deleted by the subprocess, and writes a new tree object and commit `commit_after` in `OpStore` (`op_after`).
4. **Phase 4: Universal Merkle Tree Diff Generation**:
   - `JjWorkspaceEngine` computes `jj_lib::diff::tree_diff(commit_before.tree(), commit_after.tree())`.
   - For every modified path, it generates a unified diff (`unified_diff`, `lines_added`, `lines_removed`) and emits a `WorkspaceDiffSummary` attached directly to the `TrajectoryStep` in `TrajectoryRepository`.
   - The Flutter UI (`TrajectoryStepGroupCard` / `ToolCard` / `InteractiveFileDiffModal`) displays shrunken file pills (`[+] new_file.rs`, `[M] lib.rs +14 -3`) with one-tap syntax-highlighted unified diffs—regardless of whether the file was touched by `file_write`, `python3`, `sed`, or `cargo fmt`.

### 3.2 Multi-Actor & Script Provenance (`VcsAttribution`, `file_provenance_history`, `blame_file`)

Every snapshot commit (`CommitNode`), transactional operation (`OperationRecord`), and diff summary (`WorkspaceDiffSummary`) in `crates/flm-vcs/src/provenance.rs` carries a strongly-typed **`VcsAttribution`** record answering both **who** performed the change and **which tool or script** executed:

```rust
pub struct VcsAttribution {
    pub actor_kind: VcsActorKind, // ExternalUser | PrimaryAgent | Subagent | BatchUnit | ScheduledTask | System
    pub agent_id: String,         // e.g. "primary-agent", "subagent:auditor-7", "batch:unit-2", "external-user"
    pub agent_role: String,       // e.g. "Primary Agent", "Security Auditor", "External User / IDE"
    pub conversation_id: Option<String>,
    pub turn_id: Option<String>,
    pub tool_name: Option<String>,        // e.g. "edit_file", "file_write", "python", "shell"
    pub tool_call_id: Option<String>,
    pub script_or_command: Option<String>, // Sanitized single-line command/script snippet from tool args
    pub timestamp_epoch_secs: u64,
}
```

1. **Automatic Separation of External User / IDE Edits (`VcsActorKind::ExternalUser`)**:
   - When `JjWorkspaceEngine::begin_tool_step_with_attribution` runs before a tool or script executes, any out-of-band working-copy changes made by the human developer or an external IDE since the last commit are immediately snapshotted into their own commit attributed to `VcsActorKind::ExternalUser` (`External User / IDE <user@workspace.local>`). Human edits are never conflated with the agent's subsequent tool/script changes.
2. **Structured `Flm-*` Trailers & Colocated Git Authorship**:
   - `VcsAttribution::format_commit_description` formats the commit message with structured provenance trailers (`Flm-Actor-Kind`, `Flm-Agent-Id`, `Flm-Agent-Role`, `Flm-Conversation-Id`, `Flm-Turn-Id`, `Flm-Tool`, `Flm-Tool-Call-Id`, `Flm-Script`).
   - In colocated Git mode (`crates/flm-vcs/src/store.rs`), `sync_colocated_git_repo` sets dynamic Git commit authorship (`user.name = "<agent_role> [<tool_name>]"`, `user.email = "<agent_id>@ferrislm.ai"`) so running `jj log` or `git log` in an external terminal immediately displays the exact agent, subagent, or script that produced each commit.
3. **Chronological File Provenance & Line-Level Blame**:
   - `JjWorkspaceEngine::file_provenance_history(path)` walks the revision DAG and returns every `FileProvenanceEvent` (`Added`, `Modified`, `Deleted`) for `path`, pairing the `VcsAttribution` with the exact `unified_diff` and line counts.
   - `JjWorkspaceEngine::blame_file(path)` computes 1-indexed line-level blame (`Vec<FileLineBlame>`), identifying the exact `CommitId`, `ChangeId`, and `VcsAttribution` (agent, subagent, `python`/`shell` script, or external user) that introduced each line of code.

---

## 4. OS Kernel Sandbox Containment (Preventing Out-of-Workspace Escape)

Because `jj-lib` snapshots the directory tree rooted at `workspace_root`, we must guarantee that a subprocess invoked via `run_command` cannot side-step version control by writing _outside_ `workspace_root` (e.g., mutating `~/.bashrc`, `~/.ssh/authorized_keys`, or `/tmp/untracked_state`).

`WorkspaceContainmentSandbox` enforces strict path boundaries on every command execution:

| Platform                            | Containment Mechanism                                                                      | Write Policy                                                                                                                                     | Read Policy                                                                                    |
| :---------------------------------- | :----------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------- |
| **iOS / Web / Android (`flm-box`)** | In-process `BoxVfs` path canonicalization                                                  | Strictly confined to `workspace_root`                                                                                                            | Confined to `workspace_root` + read-only bundled tool assets                                   |
| **Linux Desktop (`run_command`)**   | **Landlock LSM** (`ABI v1..v4` + `PR_SET_NO_NEW_PRIVS`) with `bwrap` (Bubblewrap) fallback | `LANDLOCK_ACCESS_FS_WRITE_FILE \| MAKE_REG \| REMOVE_FILE \| TRUNCATE` allowed **only** on `workspace_root` and turn-scoped `/tmp/flm-turn-<id>` | Read-only access to system libraries (`/usr`, `/lib`, `/etc/resolv.conf`) and `workspace_root` |
| **macOS Desktop (`run_command`)**   | **Seatbelt (`sandbox_init`)** dynamically generated SBPL profile                           | `(deny file-write*) (allow file-write* (subpath "<workspace_root>") (subpath "<temp_dir>/flm-turn-<id>"))`                                       | Read-only system frameworks + `workspace_root`                                                 |
| **Windows Desktop (`run_command`)** | **Job Objects + Restricted Integrity Token**                                               | Write ACL restricted to `workspace_root` and `%TEMP%\flm-turn-<id>`                                                                              | Standard user read access                                                                      |

**Result**: Every persistent byte written by any agent subprocess is mathematically forced to land inside `workspace_root`, where `jj-lib`'s post-execution snapshot captures, diffs, and versions it.

---

## 5. Conversational Branching $\equiv$ `jj` Revision DAG

In ferrisLM (`flm-chat`), conversations are trees (`crates/flm-chat/src/turn/tree/mod.rs`), allowing users to:

- Edit an earlier prompt and fork a sibling branch (`editAndBranch`),
- Switch between sibling conversation branches (`1/3` $\leftrightarrow$ `2/3`),
- Delete or prune branches.

With `jj-lib` embedded:

1. **1:1 Lineage Mapping**:
   - Every node (`MessageId`) in the `flm-chat` conversation tree stores its corresponding `jj` `CommitId` and `ChangeId`.
2. **Instant Branch Switching (`checkout_conversation_branch`)**:
   - When the user switches from Conversation Branch A (at Turn 5, `CommitId_A`) to Sibling Branch B (at Turn 3, `CommitId_B`) in the UI:
     1. `JjWorkspaceEngine` snapshots any uncommitted user edits on Branch A into an anonymous child commit so zero work is ever lost.
     2. `JjWorkspaceEngine` checks out `CommitId_B` into the working copy (`LockedWorkingCopy::check_out(commit_b.tree())`).
     3. The workspace files on disk immediately match the exact state of Conversation Branch B at Turn 3.
3. **Per-File & Per-Turn Revert**:
   - Clicking **"Revert File"** on any file pill in the UI invokes `jj_lib::rewrite::restore_paths(&[path], from_commit: commit_before)`, reverting just that file while preserving all subsequent edits to other files.

---

## 6. Parallel Subagent Swarms & Algebraic Conflict Resolution (`jj_lib::merge::Merge`)

When an orchestrator spawns $N$ concurrent subagents via `spawn_subagent(..., workspace_mode = "branch_cow")`:

```mermaid
flowchart LR
    P["Parent Turn Commit (C0)"] --> SA["Subagent 1 Commit (C1)<br/>Modifies src/a.rs, src/shared.rs"]
    P --> SB["Subagent 2 Commit (C2)<br/>Modifies src/b.rs, src/shared.rs"]
    SA --> M["jj_lib::rewrite::merge_commit_trees(C0, [C1, C2])"]
    SB --> M
    M --> CLEAN{"Disjoint Hunks?"}
    CLEAN -- Yes --> RES["Clean Merged Commit (C3)"]
    CLEAN -- Overlapping Lines --> ALG["First-Class Algebraic Conflict Tree (C3*)<br/>Materializes conflict markers for Resolver"]
```

1. **Zero-Copy Concurrent Subagent Checkouts**:
   - Each subagent operates on its own `jj` `ChangeId` branching off parent commit $C_0$.
   - Subagents executing in parallel never block each other with index lock contention (`.git/index.lock` does not exist in `jj`'s tree architecture).
2. **Algebraic $N$-Way Tree Merging (`jj_lib::rewrite::merge_commit_trees`)**:
   - When subagents complete, `JjWorkspaceEngine` merges their result trees $[T_1, T_2, \dots, T_N]$ over base tree $T_0$ completely in memory.
   - **Disjoint files or non-overlapping hunks**: Merged automatically in milliseconds into a clean commit $C_{\text{merged}}$.
   - **Overlapping line conflicts**: Unlike Git (which aborts the merge and leaves the working tree in a broken state), `jj-lib` represents conflicts as **first-class algebraic values (`jj_lib::merge::Merge<TreeValue>`)** inside the commit tree!
   - If `C_merged.tree().has_conflict()` is true, `flm-agent` either:
     - Automatically dispatches a fast conflict-resolution turn presenting the exact conflicted file regions (`<<<` / `%%%` / `>>>` `jj` diff format) to the agent, or
     - Surfaces an interactive **`ConflictResolutionCard`** in the Flutter Studio Workbench.

---

## 7. Unified Durable Crash Recovery (`DurableOrchestrator` + `jj op restore`)

In `crates/flm-agent/src/storage/durable/mod.rs` (`DurableOrchestrator`), every mutating async task records a pre-execution snapshot ID.

- With `flm-vcs`, `pre_edit_vfs_snapshot_id` is unified with `jj`'s transactional **`OperationId`**.
- If the process crashes mid-turn (`SIGKILL`, Android `lmkd`, iOS `0xdead10cc`, power loss) while a shell command or file edit was half-written:
  1. On cold start, `DurableOrchestrator::recover_interrupted_tasks()` reads the uncommitted turn's `pre_edit_op_id`.
  2. Calls `JjWorkspaceEngine::restore_operation(pre_edit_op_id)`, atomically rolling back both the `jj` metadata and the working-copy files on disk to the exact pre-tool state.
  3. Re-executes idempotent tasks cleanly or delivers a deterministic `AsyncToolInterrupted` notice to the agent.
