# Zero-Data-Loss Durable Execution (`DurableOrchestrator`) & Cross-Platform Crate Modularization

**Canonical Implementation**: [`crates/flm-agent/src/storage/durable/mod.rs`](../../crates/flm-agent/src/storage/durable/mod.rs)

To guarantee that restarting the application at _any_ millisecond (`SIGKILL`, mobile OS `0xdead10cc` / `lmkd` background eviction, browser tab close, or power loss) loses zero state, zero inter-agent messages, zero background tool completions, and zero scheduled reminders, common durability and transport logic is modularized into shared core primitives across Web, Mobile, Desktop, and CLI:

## 1. Five Transactional Guarantees (`DurableOrchestrator`)

1. **Two-Phase Commit Transactional Inbox/Outbox (`durable_inbox_log` & `InboxDeliveryState`)**:
   - Every inter-agent message (`SubagentReport`, `PeerAgentMessage`), async tool completion (`AsyncToolCompleted`), and timer alert (`TimerFired`) is persisted as `InboxDeliveryState::Pending` before enqueue returns.
   - When an agent wakes to start `turn_id`, messages transition to `ClaimedByTurn { turn_id }`. Only when the turn step commits to the transcript do they become `CommittedInTranscript`. If the app crashes mid-turn, `recover_system_state()` automatically rolls all `ClaimedByTurn` messages back to `Pending` with zero message loss.
2. **Idempotency-Classified Async Task Ledger (`durable_async_tasks` & `ToolIdempotencyClass`)**:
   - `IdempotentRetryable` (`wikipedia`, `http_request(GET)`, `read_file`, `search_files`): Automatically re-executes cleanly on startup (`AsyncTaskRecoveryAction::ReExecuteCleanly`).
   - `MutatingWithVfsSnapshot` (`write_file`, `edit_file`, mutating `run_command` in `flm-box`): Atomically rolls back workspace state to `pre_edit_vfs_snapshot_id` (unified with `jj-lib`'s transactional `OperationId` via `flm-vcs::restore_operation`, erasing half-written files) and re-executes cleanly (`RollbackVfsAndReExecute`).
   - `SubagentExecution` (`spawn_subagent`): Re-attaches to the child `AgentRun` (`ReAttachSubagentRun`), which itself resumes durably.
   - `ExternalSideEffect` (`http_request(POST/PUT)`): Transitions to `InterruptedByRestart` and delivers an `AsyncToolInterrupted` inbox notice so non-idempotent network calls are never blindly double-sent.
3. **16-Token Boundary KV + PRNG Generation Checkpoints (`DurableGenerationCheckpoint`)**:
   - Flushed every 16 generated tokens alongside `RadixKvCache` page blocks (`HybridPrefixNode` GQA pages + KDA recurrent state in `KvSnapshotStore`) and `fast_rands` deterministic seed (`rng_seed_state`). On restart, generation resumes from token $16k + 1$ in `<15 ms` TTFT with zero re-prefill.
4. **Durable Scheduled Timers & Overdue Cold-Start Recovery (`DurableTimerRecord`)**:
   - Persisted in `scheduled_timers`. On restart at `now_ms`, overdue timers (`now_ms >= fire_at_unix_ms`) fire immediately into `DurableInboxJournal` with exact `overdue_by_ms` metadata, while future timers re-arm seamlessly.
5. **Shared Cross-Platform Crate & Storage Seams**:
   - Common logic is shared across all targets with zero duplication: `flm-agent::durable` (`DurableOrchestrator`), `flm-vcs` (`jj-lib` in-process VCS engine + `LockedWorkingCopy::snapshot()` diffs + `OperationId` rollback), `flm-box` (`BoxVfs` POSIX shell applets + `.zip` archive engine), `HostDeviceBridge` (native mobile/desktop OS APIs), and `HttpClientTransport` (`ReqwestTransport` on Native/Mobile/CLI; `BrowserFetchTransport` with `&origin=*` CORS on Web). Backed by SQLite WAL on Native/Mobile/CLI and IndexedDB + OPFS journals on Web.
