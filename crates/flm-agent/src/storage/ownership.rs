#![forbid(unsafe_code)]
//! Hierarchical task ownership tree (`TaskOwnershipTree`) and abort-on-drop `OwnedTask` (`L75.D.1`).
//!
//! Ensures every spawned background task (`Turn`, `ToolCall`, `Subagent`, `Subprocess`,
//! `Schedule`, `Daemon`, `BackgroundJob`) is registered in a parent-child ownership tree.
//! Dropping an [`OwnedTask`](crate::storage::ownership::OwnedTask) or cancelling a parent task cascades cancellation to all
//! descendant tasks, aborts their futures, and reaps their OS process groups
//! (`SIGTERM` -> [`SUBPROCESS_TERM_GRACE`](crate::storage::ownership::SUBPROCESS_TERM_GRACE) -> `SIGKILL` to `-pgid`).

use std::{
    collections::HashMap,
    future::Future,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::{Deserialize, Serialize};

use crate::{CancellationToken, process_group::ProcessGroupHandle, task::TaskId};

/// Grace period (`200ms`) between `SIGTERM` and `SIGKILL` when reaping a subprocess group (`L75.D.1`, `L90.C.1`).
pub const SUBPROCESS_TERM_GRACE: Duration = crate::process_group::DEFAULT_PROCESS_GROUP_GRACE;

/// Default prefix for auto-generated owned task identifiers.
pub const OWNED_TASK_ID_PREFIX: &str = "owned_task";

const TASK_KIND_TAG_TURN: &str = "turn";
const TASK_KIND_TAG_TOOL: &str = "tool";
const TASK_KIND_TAG_SUBAGENT: &str = "subagent";
const TASK_KIND_TAG_SUBPROC: &str = "subproc";
const TASK_KIND_TAG_SCHED: &str = "sched";
const TASK_KIND_TAG_DAEMON: &str = "daemon";
const TASK_KIND_TAG_BG: &str = "bg";

#[cfg(unix)]
const REAP_POLL_INTERVAL: Duration = Duration::from_millis(2);
#[cfg(unix)]
const SIGKILL_SETTLE_TIMEOUT: Duration = Duration::from_millis(50);

static NEXT_OWNED_TASK_SEQ: AtomicU64 = AtomicU64::new(1);

/// Category of an asynchronous task registered in [`TaskOwnershipTree`] (`L75.D.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AsyncTaskKind {
    /// Foreground or headless agent turn execution.
    Turn,
    /// Single tool invocation within a turn.
    ToolCall,
    /// Delegated child subagent execution (`spawn_subagent`).
    Subagent,
    /// External OS subprocess (`shell`, `python`, script runner).
    Subprocess,
    /// Timer or cron schedule driver (`schedule`).
    Schedule,
    /// Long-lived background service or actor loop.
    Daemon,
    /// Auxiliary background job (title generation, indexing, telemetry).
    BackgroundJob,
}

impl AsyncTaskKind {
    /// Returns the compact canonical identifier tag for this [`AsyncTaskKind`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Turn => TASK_KIND_TAG_TURN,
            Self::ToolCall => TASK_KIND_TAG_TOOL,
            Self::Subagent => TASK_KIND_TAG_SUBAGENT,
            Self::Subprocess => TASK_KIND_TAG_SUBPROC,
            Self::Schedule => TASK_KIND_TAG_SCHED,
            Self::Daemon => TASK_KIND_TAG_DAEMON,
            Self::BackgroundJob => TASK_KIND_TAG_BG,
        }
    }
}

impl std::fmt::Display for AsyncTaskKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug)]
struct TaskNode {
    parent: Option<TaskId>,
    kind: AsyncTaskKind,
    token: CancellationToken,
    children: Vec<TaskId>,
    #[cfg(not(target_arch = "wasm32"))]
    abort_handles: Vec<tokio::task::AbortHandle>,
    process_groups: Vec<ProcessGroupHandle>,
}

#[derive(Debug, Default)]
struct TaskOwnershipInner {
    nodes: HashMap<TaskId, TaskNode>,
}

/// Hierarchical registry of active async tasks and subprocess groups (`L75.D.1`).
#[derive(Debug, Clone, Default)]
pub struct TaskOwnershipTree {
    inner: Arc<Mutex<TaskOwnershipInner>>,
}

impl TaskOwnershipTree {
    /// Creates a new, isolated [`TaskOwnershipTree`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(TaskOwnershipInner::default())),
        }
    }

    /// Returns the process-wide global [`TaskOwnershipTree`].
    #[must_use]
    pub fn global() -> &'static Self {
        static GLOBAL_TREE: OnceLock<TaskOwnershipTree> = OnceLock::new();
        GLOBAL_TREE.get_or_init(Self::new)
    }

    /// Allocates a fresh unique [`TaskId`] for an owned task.
    #[must_use]
    pub fn next_task_id(kind: AsyncTaskKind) -> TaskId {
        let seq = NEXT_OWNED_TASK_SEQ.fetch_add(1, Ordering::Relaxed);
        let kind_tag = kind.as_str();
        TaskId::new(format!("{OWNED_TASK_ID_PREFIX}_{kind_tag}_{seq}"))
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, TaskOwnershipInner> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "TaskOwnershipTree mutex poisoned; recovering");
                poisoned.into_inner()
            }
        }
    }

    /// Registers a task node in the ownership tree and returns its [`CancellationToken`].
    #[must_use]
    pub fn register_node(
        &self,
        task_id: TaskId,
        parent: Option<TaskId>,
        kind: AsyncTaskKind,
    ) -> CancellationToken {
        let mut guard = self.lock_inner();
        let parent_cancelled = parent
            .as_ref()
            .and_then(|p| guard.nodes.get(p))
            .is_some_and(|pnode| pnode.token.is_cancelled());
        let token = CancellationToken::new();
        if parent_cancelled {
            token.cancel();
        }
        if let Some(ref parent_id) = parent
            && let Some(parent_node) = guard.nodes.get_mut(parent_id)
            && !parent_node.children.contains(&task_id)
        {
            parent_node.children.push(task_id.clone());
        }
        guard.nodes.insert(
            task_id,
            TaskNode {
                parent,
                kind,
                token: token.clone(),
                children: Vec::new(),
                #[cfg(not(target_arch = "wasm32"))]
                abort_handles: Vec::new(),
                process_groups: Vec::new(),
            },
        );
        token
    }

    /// Spawns a tracked task in this ownership tree and returns an [`OwnedTask`] that
    /// aborts and cascades cancellation on `Drop` (`L75.D.1`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn spawn_owned<F, T>(
        &self,
        parent: Option<TaskId>,
        kind: AsyncTaskKind,
        future: F,
    ) -> OwnedTask<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let task_id = Self::next_task_id(kind);
        self.spawn_owned_with_id(task_id, parent, kind, future)
    }

    /// Spawns a tracked task with a caller-supplied [`TaskId`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn spawn_owned_with_id<F, T>(
        &self,
        task_id: TaskId,
        parent: Option<TaskId>,
        kind: AsyncTaskKind,
        future: F,
    ) -> OwnedTask<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let token = self.register_node(task_id.clone(), parent, kind);
        let join_handle = tokio::spawn(future);
        let abort_handle = join_handle.abort_handle();
        {
            let mut guard = self.lock_inner();
            if let Some(node) = guard.nodes.get_mut(&task_id) {
                node.abort_handles.push(abort_handle);
            }
        }
        OwnedTask {
            task_id,
            kind,
            token,
            tree: self.clone(),
            handle: Some(join_handle),
            detach_on_drop: false,
        }
    }

    /// Registers a Unix process group (`pgid == child_pid`) under `task_id` so cancelling `task_id`
    /// or any of its ancestors terminates `-pgid` via `SIGTERM` -> [`SUBPROCESS_TERM_GRACE`] -> `SIGKILL`.
    #[must_use]
    pub fn register_subprocess(&self, task_id: &TaskId, child_pid: u32) -> ProcessGroupHandle {
        let handle = ProcessGroupHandle::from_child_pid(child_pid);
        let should_kill_now = {
            let mut guard = self.lock_inner();
            if let Some(node) = guard.nodes.get_mut(task_id) {
                let cancelled = node.token.is_cancelled();
                node.process_groups.push(handle.clone());
                cancelled
            } else {
                false
            }
        };
        if should_kill_now {
            reap_process_group_handle(&handle, SUBPROCESS_TERM_GRACE);
        }
        handle
    }

    /// Returns the [`CancellationToken`] for `task_id`, if registered.
    #[must_use]
    pub fn token_for(&self, task_id: &TaskId) -> Option<CancellationToken> {
        self.lock_inner()
            .nodes
            .get(task_id)
            .map(|n| n.token.clone())
    }

    /// Returns the direct children of `task_id`.
    #[must_use]
    pub fn children_of(&self, task_id: &TaskId) -> Vec<TaskId> {
        self.lock_inner()
            .nodes
            .get(task_id)
            .map_or_else(Vec::new, |n| n.children.clone())
    }

    /// Returns the [`AsyncTaskKind`] of `task_id`, if registered.
    #[must_use]
    pub fn kind_of(&self, task_id: &TaskId) -> Option<AsyncTaskKind> {
        self.lock_inner().nodes.get(task_id).map(|n| n.kind)
    }

    /// Returns the parent [`TaskId`] of `task_id`, if registered.
    #[must_use]
    pub fn parent_of(&self, task_id: &TaskId) -> Option<TaskId> {
        self.lock_inner()
            .nodes
            .get(task_id)
            .and_then(|n| n.parent.clone())
    }

    /// Cancels `task_id` and recursively cascades cancellation, task abortion, and process-group
    /// reaping (`SIGTERM` -> [`SUBPROCESS_TERM_GRACE`] -> `SIGKILL` to `-pgid`) across all descendants.
    pub fn cancel_cascade(&self, root_id: &TaskId) {
        let mut to_cancel = vec![root_id.clone()];
        let mut tokens = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let mut aborts = Vec::new();
        let mut pgroups = Vec::new();

        {
            let guard = self.lock_inner();
            let mut idx = 0;
            while let Some(current) = to_cancel.get(idx).cloned() {
                idx += 1;
                if let Some(node) = guard.nodes.get(&current) {
                    tokens.push(node.token.clone());
                    #[cfg(not(target_arch = "wasm32"))]
                    aborts.extend(node.abort_handles.iter().cloned());
                    pgroups.extend(node.process_groups.iter().cloned());
                    for child in &node.children {
                        if !to_cancel.contains(child) {
                            to_cancel.push(child.clone());
                        }
                    }
                }
            }
        }

        for token in &tokens {
            token.cancel();
        }
        #[cfg(not(target_arch = "wasm32"))]
        for abort_handle in &aborts {
            abort_handle.abort();
        }
        for pg in &pgroups {
            reap_process_group_handle(pg, SUBPROCESS_TERM_GRACE);
        }
    }

    /// Returns a snapshot of all registered tasks (`(task_id, kind, parent_id, is_cancelled)`)
    /// sorted by `task_id` (`L78.F.2`).
    #[must_use]
    pub fn active_task_snapshots(&self) -> Vec<(TaskId, AsyncTaskKind, Option<TaskId>, bool)> {
        let mut out: Vec<_> = self
            .lock_inner()
            .nodes
            .iter()
            .map(|(tid, node)| {
                (
                    tid.clone(),
                    node.kind,
                    node.parent.clone(),
                    node.token.is_cancelled(),
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.as_str().cmp(b.0.as_str()));
        out
    }

    /// Cancels all registered tasks in this [`TaskOwnershipTree`], aborting their futures and reaping subprocess groups (`L80.I.3`).
    pub fn cancel_all(&self) {
        let task_ids: Vec<TaskId> = self
            .active_task_snapshots()
            .into_iter()
            .map(|(tid, _, _, _)| tid)
            .collect();
        for tid in &task_ids {
            self.cancel_cascade(tid);
        }
    }
}

/// Reaps a Unix process group (`-pgid`) by sending `SIGTERM`, waiting up to `grace` (`200ms`),
/// and then escalating to `SIGKILL` on `-pgid` (`L75.D.1`, `L90.C.1`).
pub fn reap_process_group_graceful(pgid: i32, grace: Duration) {
    #[cfg(unix)]
    {
        if pgid <= 0 {
            return;
        }
        let target_pid = nix::unistd::Pid::from_raw(pgid);
        let mut pg_signalled =
            match nix::sys::signal::killpg(target_pid, nix::sys::signal::Signal::SIGTERM) {
                Ok(()) => true,
                Err(err) => {
                    tracing::debug!(
                        error = %err,
                        pgid,
                        "killpg SIGTERM returned error in reap_process_group_graceful"
                    );
                    if let Err(kill_err) =
                        nix::sys::signal::kill(target_pid, nix::sys::signal::Signal::SIGTERM)
                    {
                        tracing::debug!(
                            error = %kill_err,
                            pgid,
                            "kill SIGTERM fallback returned error in reap_process_group_graceful"
                        );
                    }
                    false
                }
            };
        let deadline = std::time::Instant::now() + grace;
        while std::time::Instant::now() < deadline {
            if !ProcessGroupHandle::is_process_group_alive(pgid)
                && !ProcessGroupHandle::is_process_alive(pgid.cast_unsigned())
            {
                return;
            }
            if !pg_signalled {
                pg_signalled = match nix::sys::signal::killpg(
                    target_pid,
                    nix::sys::signal::Signal::SIGTERM,
                ) {
                    Ok(()) => true,
                    Err(err) => {
                        tracing::trace!(error = %err, pgid, "retry killpg SIGTERM pending setpgid");
                        false
                    }
                };
            }
            std::thread::sleep(REAP_POLL_INTERVAL);
        }
        if let Err(err) = nix::sys::signal::killpg(target_pid, nix::sys::signal::Signal::SIGKILL) {
            tracing::debug!(
                error = %err,
                pgid,
                "killpg SIGKILL returned error in reap_process_group_graceful"
            );
            if let Err(kill_err) =
                nix::sys::signal::kill(target_pid, nix::sys::signal::Signal::SIGKILL)
            {
                tracing::debug!(error = %kill_err, pgid, "kill SIGKILL leader fallback returned error");
            }
        }
        let kill_deadline = std::time::Instant::now() + SIGKILL_SETTLE_TIMEOUT;
        while std::time::Instant::now() < kill_deadline {
            if !ProcessGroupHandle::is_process_group_alive(pgid) {
                break;
            }
            std::thread::sleep(REAP_POLL_INTERVAL);
        }
    }
    #[cfg(target_os = "windows")]
    {
        let Ok(target_pid) = u32::try_from(pgid) else {
            return;
        };
        if target_pid == 0 {
            return;
        }
        let killed = crate::subagents::win32_process::terminate_process_tree(target_pid);
        tracing::trace!(
            target_pid,
            killed,
            ?grace,
            "Win32 terminate_process_tree completed in reap_process_group_graceful"
        );
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        tracing::trace!(
            pgid,
            ?grace,
            "Process group reaping via killpg is unsupported on this platform"
        );
    }
}

/// Reaps a [`ProcessGroupHandle`] using [`reap_process_group_graceful`].
pub fn reap_process_group_handle(handle: &ProcessGroupHandle, grace: Duration) {
    if let Some(pid) = handle.child_pid()
        && let Ok(pgid) = i32::try_from(pid)
    {
        reap_process_group_graceful(pgid, grace);
    }
    let terminated = handle.terminate_group();
    tracing::trace!(
        child_pid = ?handle.child_pid(),
        terminated,
        "reap_process_group_handle completed"
    );
}

/// RAII handle to a task spawned via [`TaskOwnershipTree::spawn_owned`] (`L75.D.1`).
///
/// Dropping an [`OwnedTask`] without calling [`OwnedTask::into_detached`] or [`OwnedTask::join`]
/// immediately aborts the underlying task, cancels its [`CancellationToken`], and cascades
/// cancellation and OS process-group reaping to all descendant tasks.
#[must_use = "OwnedTask aborts its task and cascades cancellation on Drop; hold the guard or call .into_detached()"]
#[derive(Debug)]
pub struct OwnedTask<T = ()> {
    task_id: TaskId,
    kind: AsyncTaskKind,
    token: CancellationToken,
    tree: TaskOwnershipTree,
    #[cfg(not(target_arch = "wasm32"))]
    handle: Option<tokio::task::JoinHandle<T>>,
    #[cfg(target_arch = "wasm32")]
    _marker: std::marker::PhantomData<T>,
    detach_on_drop: bool,
}

impl<T> OwnedTask<T> {
    /// Returns the [`TaskId`] of this task.
    #[must_use]
    pub const fn task_id(&self) -> &TaskId {
        &self.task_id
    }

    /// Returns the [`AsyncTaskKind`] of this task.
    #[must_use]
    pub const fn kind(&self) -> AsyncTaskKind {
        self.kind
    }

    /// Returns the [`CancellationToken`] coupled to this task.
    #[must_use]
    pub const fn token(&self) -> &CancellationToken {
        &self.token
    }

    /// Returns a reference to the owning [`TaskOwnershipTree`].
    #[must_use]
    pub const fn tree(&self) -> &TaskOwnershipTree {
        &self.tree
    }

    /// Registers a child OS subprocess group (`pgid == child_pid`) under this task.
    #[must_use]
    pub fn register_subprocess(&self, child_pid: u32) -> ProcessGroupHandle {
        self.tree.register_subprocess(&self.task_id, child_pid)
    }

    /// Returns the Tokio [`tokio::task::AbortHandle`] for this task, if spawned on native.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn abort_handle(&self) -> Option<tokio::task::AbortHandle> {
        self.handle
            .as_ref()
            .map(tokio::task::JoinHandle::abort_handle)
    }

    /// Explicitly cancels this task and all of its descendants.
    pub fn cancel(&self) {
        self.token.cancel();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref handle) = self.handle {
            handle.abort();
        }
        self.tree.cancel_cascade(&self.task_id);
    }

    /// Marks this task to continue running in the [`TaskOwnershipTree`] when the [`OwnedTask`]
    /// handle leaves the current lexical scope.
    pub fn into_detached(mut self) {
        self.detach_on_drop = true;
    }

    /// Detaches the RAII drop-abort and returns the inner [`tokio::task::JoinHandle`].
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn into_join_handle(mut self) -> Option<tokio::task::JoinHandle<T>> {
        self.detach_on_drop = true;
        self.handle.take()
    }

    /// Awaits task completion without aborting on drop.
    ///
    /// # Errors
    ///
    /// Returns [`tokio::task::JoinError`] if the spawned task was cancelled or panicked.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn join(mut self) -> Result<T, tokio::task::JoinError>
    where
        T: Send + 'static,
    {
        self.detach_on_drop = true;
        let handle = self.handle.take().unwrap_or_else(|| {
            let h = tokio::spawn(std::future::pending::<T>());
            h.abort();
            h
        });
        handle.await
    }
}

impl<T> Drop for OwnedTask<T> {
    fn drop(&mut self) {
        if !self.detach_on_drop {
            self.token.cancel();
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(ref handle) = self.handle {
                handle.abort();
            }
            self.tree.cancel_cascade(&self.task_id);
        }
    }
}

/// Spawns a task in the global [`TaskOwnershipTree`] and returns its [`tokio::task::JoinHandle`].
#[cfg(not(target_arch = "wasm32"))]
pub fn spawn_managed<F, T>(kind: AsyncTaskKind, future: F) -> tokio::task::JoinHandle<T>
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    let owned = TaskOwnershipTree::global().spawn_owned(None, kind, future);
    owned.into_join_handle().unwrap_or_else(|| {
        let h = tokio::spawn(std::future::pending::<T>());
        h.abort();
        h
    })
}

/// Spawns a background task in the global [`TaskOwnershipTree`] bound to an optional `parent`.
#[cfg(not(target_arch = "wasm32"))]
pub fn spawn_background_owned<F>(parent: Option<TaskId>, kind: AsyncTaskKind, future: F)
where
    F: Future<Output = ()> + Send + 'static,
{
    TaskOwnershipTree::global()
        .spawn_owned(parent, kind, future)
        .into_detached();
}

/// Spawns a background task on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn spawn_background_owned<F>(_parent: Option<TaskId>, _kind: AsyncTaskKind, future: F)
where
    F: Future<Output = ()> + 'static,
{
    wasm_bindgen_futures::spawn_local(future);
}

/// Low-level detached spawner retained solely inside `ownership.rs` (`L75.D.1`).
#[cfg(not(target_arch = "wasm32"))]
pub fn spawn_detached<F>(future: F)
where
    F: Future<Output = ()> + Send + 'static,
{
    spawn_background_owned(None, AsyncTaskKind::BackgroundJob, future);
}

/// Low-level detached spawner on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn spawn_detached<F>(future: F)
where
    F: Future<Output = ()> + 'static,
{
    wasm_bindgen_futures::spawn_local(future);
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARENT_ID_STR: &str = "parent_turn_1";
    const CHILD_ID_STR: &str = "child_tool_1";
    const GRANDCHILD_ID_STR: &str = "grandchild_subproc_1";

    #[test]
    fn ownership_tree_cascades_cancellation_and_formats_kind_tags() {
        assert_eq!(AsyncTaskKind::Subprocess.to_string(), TASK_KIND_TAG_SUBPROC);
        let generated = TaskOwnershipTree::next_task_id(AsyncTaskKind::Schedule);
        assert!(generated.as_str().contains(TASK_KIND_TAG_SCHED));

        let tree = TaskOwnershipTree::new();
        let parent_id = TaskId::new(PARENT_ID_STR);
        let child_id = TaskId::new(CHILD_ID_STR);
        let grandchild_id = TaskId::new(GRANDCHILD_ID_STR);

        let parent_tok = tree.register_node(parent_id.clone(), None, AsyncTaskKind::Turn);
        let child_tok = tree.register_node(
            child_id.clone(),
            Some(parent_id.clone()),
            AsyncTaskKind::ToolCall,
        );
        let grandchild_tok = tree.register_node(
            grandchild_id.clone(),
            Some(child_id.clone()),
            AsyncTaskKind::Subprocess,
        );

        assert!(!parent_tok.is_cancelled());
        assert!(!child_tok.is_cancelled());
        assert!(!grandchild_tok.is_cancelled());
        assert_eq!(tree.children_of(&parent_id), vec![child_id.clone()]);
        assert_eq!(tree.parent_of(&grandchild_id), Some(child_id));

        tree.cancel_cascade(&parent_id);
        assert!(parent_tok.is_cancelled());
        assert!(child_tok.is_cancelled());
        assert!(grandchild_tok.is_cancelled());
    }
}
