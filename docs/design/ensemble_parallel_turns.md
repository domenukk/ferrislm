# Ensemble & Parallel Split Turns — Shared Prefill, Lockstep Micro-Batching, Virtual CoW Workspaces & Clutter-Free UI

> **Owning Crates:** `crates/flm-chat` (conversation DAG, ensemble dispatch, forking, resolution), `crates/flm-runtime` (lockstep $M=K$ micro-batch scheduling, `Rule CoW-1` prefix reuse), `crates/flm-vcs` (virtual Jujutsu commits, algebraic 3-way merge), `crates/flm-agent` (multi-role prompts, synthesis agent), `app/` (Flutter `EnsembleTurnCard`, synchronized split diff).
> **Tracked in `TODO.md` as Track `L112`.**
> **Mirror Docs:** [`docs/agent_core.md`](../agent_core.md) §6, §7; [`docs/design/multi_model_orchestration.md`](multi_model_orchestration.md) §1, §3; [`docs/design/prefix_cache.md`](prefix_cache.md) §10.4; [`docs/runtime.md`](../runtime.md) §3.

---

## 1. Executive Summary & Design Goals

When developers and researchers solve complex programming or vulnerability research problems, single-agent sequential generation is often suboptimal:

- A developer wants to explore two architectural approaches concurrently (e.g., an in-place zero-copy refactoring vs. an append-only wrapper).
- A security engineer wants an aggressive penetration-testing agent and a defensive code-hardening agent to scrutinize the same function simultaneously.
- A user wants to compare responses from two distinct agent system prompts or model configurations (e.g., a fast, concise coder vs. an exhaustive reasoning architect).

The **Ensemble & Parallel Split Turn** architecture enables the user to dispatch a single prompt to $K \ge 2$ parallel agents simultaneously, inspect their diverging outputs and workspace edits side-by-side, and resolve the turn via one of three workflows:

1. **Pick One (`Promote Winner`):** Select the preferred agent's answer and file changes, fast-forwarding the conversation cursor and updating the working copy.
2. **Synthesize & Merge (`3-Way Cross-Read`):** Dispatch a Synthesizer Agent (or instruct one sibling to read the other) that ingests both outputs plus an algebraic 3-way workspace tree diff (`flm_vcs::merge_commit_trees`), automatically merging disjoint edits and resolving line conflicts.
3. **Hard Split (`Fork to Ongoing Conversations`):** Fork one or more branches into independent, top-level ongoing conversations with zero-copy prefix cache handoff and bidirectional provenance linking.

```mermaid
flowchart TD
    Prompt[User Input Prompt at Turn T] --> SinglePrefill[Single Prefill Step: Compute Shared Prefix 0..T once]
    SinglePrefill --> ForkState["Rule CoW-1: Share Arc MLA Pages + Clone KdaState (19.265 MiB)"]
    ForkState --> LockstepDecode["Lockstep M=K Micro-Batch Decode: Weights Read Once per Layer"]
    LockstepDecode --> AgentA["Agent A: Virtual Commit C_A (CoW VFS)"]
    LockstepDecode --> AgentB["Agent B: Virtual Commit C_B (CoW VFS)"]
    AgentA --> Card["Unified EnsembleTurnCard: Segmented Tabs [A] [B] [Diff Δ]"]
    AgentB --> Card
    Card --> Option1["1. Pick Winner: Apply C_A to Workspace"]
    Card --> Option2["2. 3-Way Merge: flm_vcs::merge_commit_trees(C_0, [C_A, C_B])"]
    Card --> Option3["3. Hard Split: Fork to Independent Ongoing Conversation"]
```

---

## 2. Model Execution Physics: Shared Prefill & Lockstep $M=K$ Decode

A naive implementation that spawns two independent inference requests would double compute, double KV memory, and double memory bandwidth. In `ferrisLM`, parallel turns achieve **$\sim 1.1\times$ execution cost instead of $2\times$**.

### 2.1 Single Prefill ($1\times$ Compute Cost)

Because both agents branch from the exact same conversation history and prompt, the token sequence $[0..T]$ is 100% identical:

- `Engine::prefill` executes **once** for the entire prompt prefix $[0..T]$.
- **`Rule CoW-1` KV Sharing:** The MLA compressed latent KV cache (`6,912 B/token` in `bf16`, or `3,864 B/token` under `L103.G.1` `MlaLatentFp8RopeBf16`) is organized in immutable sealed pages (`Arc<MlaKvPage>`). Both agent branches reference the identical page pointers with **zero byte duplication**.
- **KDA Recurrent State Clone:** The KDA accumulator state $S_T$ (`18.00 MiB` `f32` SSM matrix $+ 1.265\text{ MiB}$ 3-frame conv buffer $= 19.265\text{ MiB}$ in `f32`, or `9.00 MiB` `bf16` SSM $+ 1.265\text{ MiB}$ conv $= 10.265\text{ MiB}$ Hot / `4.50 MiB` `Fp8E4m3Anchor` Warm under `L103.G.1` `Bf16WithF32Accum`) is an irreversible non-linear accumulator and is cloned once per branch (`SessionState::fork_cow`).
- **Memory Footprint:** For $K=2$ branches at $T = 4,096$ tokens:
  - MLA Latent KV Cache: $28.31\text{ MiB}$ (`bf16`) or $15.09\text{ MiB}$ (`MlaLatentFp8RopeBf16`) — shared $1\times$, overhead = **$0\text{ B}$**.
  - KDA Recurrent State: overhead = **$19.265\text{ MiB}$** (`f32` baseline) or **$10.265\text{ MiB}$** (`L103.G.1` `Bf16WithF32Accum` Hot).
  - Total prefix memory overhead for $K=2$: **$< 20\text{ MiB}$** (`f32`) / **$\approx 10.3\text{ MiB}$** (`L103.G.1`).

### 2.2 Lockstep $M=K$ Micro-Batch Decode ($\sim 1.1\times$ Bandwidth Cost)

On edge and mobile devices, autoregressive token decoding is strictly **memory-bandwidth bound**: $>90\%$ of decode latency is spent reading model weights from DRAM or flash storage into GPU registers.

When $K$ parallel agents decode on the same local model (e.g. `edge0-8b` or `edge0-35b`), `flm-runtime` groups them into a **`MultiBranchDecodeGroup` ($M = K$)**:

1. **Dense Weight Sharing:** For attention QKV projections, attention output projections, and the MoE shared expert, the weights are streamed across the memory bus **exactly once per layer** and multiplied against all $K$ active token vectors simultaneously via fused GEMM (`gather_qmm_small_m`).
2. **MoE Expert Deduplication (`L110.B.2`):** When both agents route tokens to the same hot or warm experts, `flm-ops` token-bucket deduplication gathers the $M=K$ tokens into shared expert buckets. Overlapping experts are streamed and executed once.
3. **Throughput Scaling:** Because mobile GPUs (Adreno, Apple Silicon, Mali) have excess ALU compute during bandwidth-starved $M=1$ decode, stepping $M=2$ tokens in lockstep yields $\approx 1.85\times$ aggregate token throughput with only $\approx 1.08\times$ wall-clock latency per step.

### 2.3 Role-Persona Suffix Injection (`Rule CoW-Role-Suffix`: Zero Prefix Invalidation)

When an ensemble turn pairs distinct agent personas (e.g. _"Minimal Zero-Copy Coder"_ vs. _"Defensive Security Auditor"_) via `EnsembleBranchSpec::system_prompt_override`, naively injecting the persona into message `0` (`<role>SYSTEM</role>`) would diverge the token stream at token `0` and force a $K\times$ full re-prefill of the entire multi-turn conversation history.

To preserve the $1\times$ shared prefill invariant across heterogeneous agent roles:

1. **Immutable Shared Prefix ($[0..T\_{\text{shared}}]$):** The system prompt at message `0`, all prior conversation turns, all attached workspace files, and the current user prompt $[0..T_{\text{shared}}]$ remain 100% identical across all $K$ branches and are prefilled **once**.
2. **Post-Fork Ephemeral Role Suffix ($[T\_{\text{shared}} .. T\_{\text{shared}} + \Delta_k]$):** After `SessionState::fork_cow()` clones the $19.265\text{ MiB}$ KDA state and shares the `Arc<MlaKvPage>` prefix pages, each branch $k$ appends a compact $\Delta_k \approx 32\text{--}64$ token `<ensemble_role_directive>` suffix immediately before `<role>ASSISTANT</role>`.
3. **Cost Bound:** For a $16,384$-token conversation with $K=2$ distinct roles, total prefill tokens are $16,384 + 2 \times 48 = 16,480$ tokens ($1.006\times$ compute instead of $2.0\times$).

### 2.4 Dynamic Split-and-Rejoin Micro-Batching Across Tool Gaps (`Heterogeneous Position Vector`)

During agentic tool loops, branches do not remain at identical token lengths: Branch A may emit a tool call (`edit_file` or `execute_python`) at step $+42$ and pause for I/O (`ToolGap`), while Branch B continues decoding text to step $+110$.

`MultiBranchDecodeGroup` handles asymmetric tool gaps without permanently dropping out of lockstep $M=K$ decode:

1. **Dynamic Shrink on Tool Yield ($M \to M - 1$):** When Branch A enters a `ToolGap`, `MultiBranchDecodeGroup` removes Branch A from the active decode slot so Branch B continues decoding at $M=1$ with zero stall.
2. **Mini-Prefill of Tool Observation:** When Branch A's tool finishes and returns `<tool_response>` ($N_{\text{obs}}$ tokens), `LocalBackend` executes a chunked mini-prefill of those $N_{\text{obs}}$ tokens on Branch A's session state (extending its length to $L_A = T + 42 + N_{\text{obs}}$).
3. **Heterogeneous-Position Lockstep Rejoin ($M - 1 \to M$):** Branch A **rejoins** Branch B in the $M=2$ micro-batch on the very next decode step, even though their sequence positions now differ ($p_A \ne p_B$):
   - **Position-Independent Projections:** Dense linear projections (`qkv_proj`, `o_proj`, `shared_expert`, `lm_head`) and MoE routed expert GEMMs (`gather_qmm_swiglu`) depend only on the current token's hidden state $h_i \in \mathbb{R}^{d_{\text{model}}}$ and are 100% invariant to sequence position.
   - **Per-Branch Position & Length Vectors (`p_vec`, `seq_lens`):** Only RoPE rotation (`pos_offset: [u32; M]`) and MLA/GQA KV attention (`seq_len: [u32; M]`) consume per-branch positions, while KDA updates each branch's fixed-size $[H, D_k, D_v]$ recurrent matrix in-place.

---

## 3. Workspace Isolation: Pure-Disk Jujutsu Store & Ephemeral Spill (Zero Anonymous RAM, Zero Git Worktrees)

Per repository engineering standards, **git worktrees or duplicate working copy checkouts on disk are strictly forbidden**. Concurrently modifying the user's working copy or buffering entire modified file trees in RAM is equally unacceptable:

- **Zero Anonymous RAM Rule:** Buffering large file deltas, temporary binaries, or tree snapshots in heap memory increases `RssAnon` and `VmSwap` pressure in `/proc/pressure/memory`, directly triggering Android `lmkd` kills or browser tab crashes. Parallel agent file mutations must **never reside in RAM**.
- **User Working Copy Protection:** The user's active checkout (`@`) in the repository root must remain untouched while agents draft and test competing changes.

### 3.1 Where Workspace Mutations Live on Disk

All workspace mutations during a parallel turn live on disk across two coordinated Jujutsu-native layers:

```
Working Copy Root: /project/               (Untouched: checkout pointer points to C_0)
├── src/
└── tests/

On-Disk Jujutsu Store: /project/.jj/
├── working_copy/checkout                  (Pointer to active head: C_0)
├── repo/store/                            (Content-addressed object database)
│   ├── commits/                           (CommitNode C_0, C_A, C_B)
│   ├── trees/                             (MerkleTreeSnapshot blobs)
│   └── blobs/                             (Content-addressed file blobs or .git/objects/)
└── scratch/branches/                      (On-disk ephemeral branch spill)
    ├── b_1/ (Agent A)                     (Sparse CoW spill: file_write / patch targets)
    └── b_2/ (Agent B)                     (Sparse CoW spill: file_write / patch targets)
```

1. **On-Disk Jujutsu Object Store (`.jj/repo/store/` or `.git/objects/`):**
   - In `flm-vcs` (which implements Jujutsu's `jj-lib` storage architecture), commits and trees are first-class immutable DAG nodes stored directly on disk (`.jj/repo/store/commits/<commit_id>`, `.jj/repo/store/trees/`, and content-addressed blobs).
   - Jujutsu is designed from first principles to store multiple branched commit trees on disk **without requiring them to be checked out to a working directory**. Commits $C_A$ and $C_B$ exist safely in the object database on disk.
2. **On-Disk Ephemeral Branch Spill Store (`.jj/scratch/branches/<branch_id>/`):**
   - During tool execution (e.g. `file_write`, `apply_patch`, `edit_file`, or Python `monty` VFS), intermediate uncommitted file bytes are written to an isolated on-disk scratch directory inside `.jj/scratch/branches/<branch_id>/`.
   - On Linux/Android, `flm-box` uses filesystem reflink copy-on-write (`ioctl(FICLONE)`) or sparse temporary files.
   - **Clean Page Cache Accounting (`RssFile`):** Because these are disk-backed files rather than heap buffers, the OS kernel treats them as clean file pages (`RssFile`), which can be dropped or paged without triggering `lmkd` ZRAM swap thrashing.
3. **Checkout Promotion ($O(\text{changed files})$):**
   - When the user selects `[Accept A]`, `flm-vcs` moves commit $C_A$ into the working copy via `JjWorkspaceEngine::restore_working_copy(C_A)`, atomically updating `.jj/working_copy/checkout` and updating only the mutated files on disk in milliseconds.
   - If discarded or superseded, the scratch spill is pruned while the commit remains preserved in the on-disk `.jj` DAG for historical inspection.
4. **Attribution & Provenance:** Every disk mutation records a `VcsAttribution` with distinct actor IDs (`actor: EnsembleAgent(A)` vs `actor: EnsembleAgent(B)`) in `FileAccessLedger`.

### 3.2 `BranchOverlayVfs`, Branch-Partitioned `FileAccessLedger` (`expected_sha256`), and Sub-Process Build Isolation

When two parallel branches concurrently read, patch, and test the same repository files, three isolation bugs must be prevented at the VFS and ledger layers:

1. **`BranchOverlayVfs` Read Resolution Order (`Scratch -> Base C_0`, Never Live `@`):**
   - When Branch $k$ invokes `file_read(path)`, `edit_file`, `apply_patch`, or Python `monty` `open(path, "r")`, `BranchOverlayVfs` checks `.jj/scratch/branches/<branch_id>/<path>` first.
   - If the path has not been modified by Branch $k$, it resolves against the pinned base commit snapshot $C_0$ in `.jj/repo/store/` (never against the live working copy `@`, which could be mutated concurrently by the user in their IDE).
2. **Branch-Partitioned `FileAccessLedger` (`(Option<BranchId>, PathBuf)` Precondition Keys):**
   - Under `L98.B.1`, `FileAccessLedger::verify_expected_sha256` enforces optimistic concurrency by rejecting edits whose `expected_sha256` does not match the last recorded write hash.
   - If Branch A and Branch B shared a flat path-keyed ledger, Branch A's write (`sha_0 -> sha_A`) would cause Branch B's subsequent edit (`expected_sha256: sha_0`) to fail with a false concurrency conflict!
   - `FileAccessLedger` partitions SHA-256 state by `(Option<BranchId>, PathBuf)`, inheriting initial read hashes from `(None, PathBuf)` ($C_0$) while recording branch-local mutations under `(Some(branch_id), PathBuf)`.
3. **Hardlink/Reflink Sub-Process Verification (`cargo test` / `pytest` Without Disk Bloat):**
   - When a parallel branch executes a verification shell command (`cargo test`, `pytest`, `npm test`), running directly in `/project/` would test `@` ($C_0$) instead of Branch $k$'s edits.
   - `flm-box` materializes a lightweight overlay directory `.jj/scratch/branches/<branch_id>/work/` using $O(1)$ inode hardlinks / `FICLONE` reflinks to $C_0$ for unmodified files ($0\text{ B}$ extra storage) and binds `CARGO_TARGET_DIR` to the shared incremental target cache behind the host `flock` semaphore so dependencies compile once.

---

## 4. Resolution Pathways: Pick, Synthesize & Hard Split

Once both agents complete their generation and tool loops, the user has three distinct, non-destructive resolution actions:

```
+-----------------------------------------------------------------------------------+
|                            Ensemble Turn Resolution                               |
+--------------------------+------------------------------+-------------------------+
|    1. Pick Winner        |    2. 3-Way Synthesis        |    3. Hard Split        |
|  (Promote to Head)       |    (Cross-Read & Merge)      |   (Fork Ongoing Chat)   |
+--------------------------+------------------------------+-------------------------+
| • Restore C_A to disk    | • Run merge_commit_trees     | • fork_conversation    |
| • Fast-forward cursor    | • Inject diff & reports      | • Zero-copy KV handoff  |
| • Sibling kept in DAG    | • Synthesizer generates C_M  | • Provenance pills      |
+--------------------------+------------------------------+-------------------------+
```

### 4.1 Pathway 1: Pick Winner (`Promote Winner`)

- The user clicks `[Accept A]` (or `[Accept B]`).
- `flm-vcs` applies $C_A$ to the physical working tree via `JjWorkspaceEngine::restore_working_copy(C_A)`.
- The active cursor of `ConversationTree` advances along Branch A.
- Branch B is **not discarded**: it remains preserved as an alternative sibling node in the DAG, viewable and switchable at any time.

### 4.2 Pathway 2: 3-Way Synthesis (`Synthesizer Agent`)

- The user clicks `[✨ Synthesize / Merge]`, selecting either a third neutral Synthesizer Agent or directing Agent A to absorb Agent B's work.
- `flm_vcs::merge_commit_trees` computes the algebraic merge of $C_A$ and $C_B$ against base $C_0$:
  - **Disjoint Edits:** If Agent A modified `src/engine.rs` and Agent B modified `tests/test_engine.rs`, they merge with zero conflicts.
  - **Overlapping Line Conflicts:** Materialized as structured `AlgebraicConflictHunk` records (`JJ_CONFLICT_OPEN_MARKER` `<<<<<<<`, `%%%%%%%`, `+++++++`, `>>>>>>>`).
- The Synthesizer Agent is launched with a structured context containing:
  1. Executive summary of Agent A's reasoning and proposed solution.
  2. Executive summary of Agent B's reasoning and proposed solution.
  3. The unified workspace diff and any algebraic conflict hunks.
- The Synthesizer writes the reconciled implementation, verifies tests pass in its virtual sandbox, and commits $C_{\text{merged}}$.

### 4.3 Pathway 3: Hard Split (`Fork to Independent Ongoing Conversations`) & Universal Message-Level Forking

- When the user decides that both approaches are valuable and should be pursued as distinct long-running project threads—or clicks `[⑂ Fork]` on **any** message in a linear or branched conversation (`app/lib/src/features/chat/presentation/message_actions_bar.dart`, `app/lib/src/features/chat/presentation/message_list_view.dart`) without editing the message text—ferrisLM executes a non-destructive conversation fork:
  1. **Core DAG Fork (`crates/flm-chat/src/turn/tree/tree_tail.rs`)**: `ConversationTree::fork_conversation_from_node(source_node_id, new_conv_id, new_title)` clones the ancestor chain up to `source_node_id` into a new top-level `ConversationId`, recording `forked_from_conversation_id` and `forked_from_message_id` provenance metadata on the child tree and appending a `ForkedChildConversation` link on the parent node.
  2. **Zero-Copy Prefix & Recurrent State Inheritance (`crates/flm-chat/src/commands/slash_btw_side.rs`, `crates/flm-runtime/src/prefix_cache/radix/mod.rs`, `crates/flm-runtime/src/tiered_state/mod.rs`)**: `ChatApp::fork_conversation` invokes `fork_conversation_radix_kv` so the new conversation's `(ConversationId, BranchId, ConfigFingerprint)` session inherits the parent's `RadixKvCache` MLA latent pages (`Arc::clone`, zero deep page copies) and clones only the nearest interior `KdaRecurrentState` anchor. `ForkCowMetrics` (`mla_page_deep_copies`, `kda_state_clones`, `shared_prefix_tokens`) measures the actual `Arc::strong_count` transitions and KDA anchor clones rather than returning literal constants.
  3. **Virtual VCS Detachment (`crates/flm-vcs/src/store.rs`)**: Allocates a new Jujutsu branch head anchored at the parent node's `CommitId` so subsequent file edits in the forked conversation are isolated from the parent conversation.
  4. **End-to-End Surface Parity (`flm-ffi`, Flutter UI, `flm-cli`, `flm-serve`)**:
     - **`flm-ffi` (`crates/flm-ffi/src/api/conversation.rs`)**: Exposes `pub async fn fork_conversation(conv: String, msg: String, title: Option<String>) -> Result<ConversationSummary, ChatError>` and wires `"fork_conversation"` in `handle_conversation_rpc_json`.
     - **Flutter Studio (`app/lib/src/core/services/backend_service.dart`, `app/lib/src/core/services/frb_backend_service.dart`, `app/lib/src/features/chat/providers/chat_provider.dart`, `app/lib/src/features/chat/presentation/message_list_view.dart`)**: Wires `onForkBranch: () => chatNotifier.forkConversationFromMessage(msg.id)` into `MessageActionsBar` so clicking the split icon (`Icons.call_split_rounded`, `StringConstants.forkBranch`) forks the conversation at that message and navigates to (or opens a provenance pill for) the forked thread.
     - **CLI & Slash Command (`crates/flm-chat/src/commands/slash_commands/mod.rs`, `crates/flm-cli/src/cmd/chat/mod.rs`)**: Supports `/fork [message_id_or_turn] [title]` in interactive chat and `flm chat fork <conv_id> --at <msg_id>`.
     - **HTTP Server (`crates/flm-serve/src/api/flm.rs`)**: Exposes `POST /v1/flm/conversations/{id}/fork` accepting `{ "message_id": "...", "title": "..." }` and returning the new `ConversationSummary`.
  5. **Bidirectional Provenance Pills**:
     - Parent conversation displays: `↘ Split Branch B to "Refactor Variant" (conv_split_b)`.
     - Child conversation displays: `↗ Split from Turn #4 of "Main Feature" (conv_parent)`.
     - Clicking either pill performs an instant cross-conversation navigation in the Flutter Studio UI or CLI `/chats`.

### 4.4 `inspect_sibling_branch` Tool & Context-Bounded Cross-Read

When the user directs Agent A to _"read Agent B's result and merge the best parts"_ (or launches a Synthesizer Agent), dumping both raw multi-turn tool trajectories into the prompt would waste $10,000+$ context tokens on intermediate `grep`/`file_read` outputs.

Instead, `flm-agent` exposes a strongly-typed **`inspect_sibling_branch`** tool (`#[llm_tool]`) restricted to the active `EnsembleTurnGroup`:

- **`mode = "summary_and_diff"`:** Returns the sibling branch's final assistant conclusion, its `VcsAttribution` file list, the unified tree diff ($C_0 \to C_{\text{sibling}}$), and any `AlgebraicConflictHunk` records from `merge_commit_trees`.
- **`mode = "read_file"` (`path`):** Reads a specific file directly from the sibling branch's virtual commit tree $C_{\text{sibling}}$ on demand without polluting the primary context window.

---

## 5. Anti-Clutter UI: `EnsembleTurnCard` & Synchronized Diff

Dumping multiple full-length agent transcripts sequentially into the chat timeline produces unreadable visual clutter. The **`EnsembleTurnCard`** solves this by encapsulating the entire parallel turn inside **one single transcript slot**.

### 5.1 Card Structure & Interaction States

```
+-----------------------------------------------------------------------------------+
| [🤖 Coder (Agent A) · 45 tok/s · +2/-1 files]  [🛡️ Auditor (B) · 48 tok/s · 0 files] |
| Actions: [⚖️ Diff Δ]  [✨ Merge]  [⑂ Fork]                                         |
+-----------------------------------------------------------------------------------+
| > Agent A Thinking Process (collapsed)                                            |
|                                                                                   |
| I have refactored `BlockQ8_1` to utilize 16-byte packed dot product SIMD...       |
|                                                                                   |
| 🔧 Tool Call: edit_file(crates/flm-quant/src/q8_act.rs) -> Success (+34, -12)     |
+-----------------------------------------------------------------------------------+
| Resolution: [ Accept A (Enter) ]  [ Accept B ]  [ Synthesize ✨ ]  [ Split Out ⑂ ] |
+-----------------------------------------------------------------------------------+
```

1. **Segmented Header Pill Switcher:**
   - Tabs display agent name, model icon, live streaming throughput (`tok/s`), and net workspace file delta (`+N / -M files`).
   - Clicking a tab switches the view in-place without altering the timeline scroll position.
2. **Synchronized Diff View (`[⚖️ Diff Δ]`):**
   - Clicking `[⚖️ Diff Δ]` opens a split-pane or unified view comparing:
     - **Textual / Conceptual Diff:** Key reasoning and behavioral divergence highlighted side-by-side.
     - **Workspace File Diff:** Exact syntax-highlighted code diff between $C_A$ and $C_B$.
3. **Collapsed Post-Resolution State:**
   - When the user selects `Accept A` or completes a `Merge`, the card collapses to display the accepted output as a standard linear message.
   - A subtle header badge indicates: `[⑂ 1 alternative sibling branch available]`. Clicking it re-opens the ensemble comparison tray without cluttering the chat history.

### 5.2 Zero-Clutter Composer Dispatch (`Long-Press Send` / `Ctrl+Shift+Enter` & `/ensemble` CLI)

To obey the anti-slob UI rule, the `ChatComposer` adds **zero new permanent buttons or toggle pills** to the default input bar:

1. **Send-Button Gesture / Shortcut (`Ctrl+Shift+Enter` or Long-Press `↑`):**
   - Normal tap / `Enter` sends a standard $K=1$ single-agent turn.
   - Long-pressing (mobile/touch) or secondary-clicking the existing Send (`↑`) button—or pressing `Cmd/Ctrl + Shift + Enter`—opens a compact, native-themed popover menu with three presets:
     - **`2× Parallel Explore`** (Same model, divergent sampling seeds / approaches).
     - **`Coder + Auditor Pair`** (Implementation specialist + Security/Edge-case reviewer).
     - **`Model A vs. Model B`** (Side-by-side model comparison).
2. **Slash Command Parity (`/ensemble` & `/split`):**
   - Typing `/ensemble 2 <prompt>` or `/ensemble [fast-coder | auditor] <prompt>` in either the Flutter composer or `flm-cli` dispatches an `EnsembleTurnGroup` directly from the keyboard.

---

## 6. Rust Domain Types & Architecture (`crates/flm-chat`, `crates/flm-vcs`)

```rust
use std::collections::HashMap;
use flm_agent::{AgentId, Message, Role};
use flm_vcs::engine::{CommitId, MerkleTreeSnapshot};

/// Configuration for dispatching an ensemble parallel turn.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EnsembleDispatchConfig {
    /// List of parallel agent configurations participating in this turn.
    pub branches: Vec<EnsembleBranchSpec>,
    /// Common prompt text submitted by the user.
    pub prompt: String,
    /// Shared parent commit ID before turn execution.
    pub base_commit: CommitId,
}

/// Specification for a single participating agent branch.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EnsembleBranchSpec {
    pub branch_id: crate::types::BranchId,
    pub agent_role: String,
    pub model_override: Option<crate::model_card::ModelBinding>,
    pub system_prompt_override: Option<String>,
}

/// Live execution state of an ensemble parallel turn.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EnsembleTurnGroup {
    pub turn_id: crate::types::TurnId,
    pub base_message_id: crate::types::MessageId,
    pub active_view_branch: crate::types::BranchId,
    pub branches: HashMap<crate::types::BranchId, EnsembleBranchState>,
    pub resolution: Option<EnsembleResolutionOutcome>,
}

/// Execution progress and outputs for one parallel branch.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EnsembleBranchState {
    pub branch_id: crate::types::BranchId,
    pub leaf_message_id: crate::types::MessageId,
    pub virtual_commit: Option<CommitId>,
    pub file_modifications: Vec<String>,
    pub tok_per_sec: f32,
    pub is_complete: bool,
}

/// Resolution choice applied to an ensemble turn.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum EnsembleResolutionOutcome {
    /// One branch was accepted and promoted to active head.
    AcceptedWinner {
        winner_branch: crate::types::BranchId,
        applied_commit: CommitId,
    },
    /// Sibling outputs were merged via synthesizer agent.
    SynthesizedMerge {
        synthesizer_message_id: crate::types::MessageId,
        merged_commit: CommitId,
    },
    /// Forked into an independent top-level conversation.
    HardSplit {
        target_conversation_id: crate::types::ConversationId,
        branch_id: crate::types::BranchId,
    },
}
```

---

## 7. Verification & Acceptance Criteria (`Track L112`)

1. **Prefix Cache Invariant:** The prefilled token count for $K=2$ parallel agents must equal the prefilled token count of a single agent ($1\times$ prefill compute), and `Arc::ptr_eq` must confirm that MLA latent KV pages are shared without deep copies.
2. **Lockstep Scheduling Invariant:** In `LocalBackend`, when both branches target the active local model, decode steps must be scheduled through `MultiBranchDecodeGroup` ($M=K$), reading weight tensors once per layer.
3. **VCS Isolation Invariant:** Executing file writes in Branch A must not mutate the physical workspace on disk, nor appear in Branch B's virtual VFS reads.
4. **Algebraic Merge Invariant:** `flm_vcs::merge_commit_trees` must cleanly merge disjoint file edits from Branch A and Branch B into a unified commit with zero human intervention, and surface `AlgebraicConflictHunk` records on line-level overlap.
5. **UI Compactness Invariant:** An ensemble turn with $K$ branches must occupy exactly one item in the conversation tree timeline and emit `ChatEvent::EnsembleTurnUpdated` rather than interleaving raw message blocks.
6. **Universal Fork & Prefix-Reuse Invariant (`Track L158.B`):** Forking any message via `flm-ffi` `fork_conversation`, Flutter `onForkBranch`, CLI `/fork`, or `POST /v1/flm/conversations/{id}/fork` creates a top-level conversation with bidirectional provenance, shares the parent `RadixKvCache` prefix (`0` re-prefilled tokens on the shared prefix), and reports measured `ForkCowMetrics` (`mla_page_deep_copies == 0` when `Arc::strong_count > 1`).
