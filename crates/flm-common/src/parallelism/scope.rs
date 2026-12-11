#![forbid(unsafe_code)]
//! Per-thread parallel scope and worker-task tracking without `thread_local!` (`L183.B`, `L184.C.2`).
//!
//! Tracks `in_pool_task` and explicit [`ParallelScopeGuard`] depth in a `ThreadId`-keyed
//! [`RwLock`] map guarded by an atomic active-entry counter so:
//! - Idle checks (`ACTIVE_THREAD_ENTRIES == 0`) return in one `Acquire` load with zero locking.
//! - Exiting all scopes/tasks removes the `ThreadId` entry so short-lived threads never leak.
//! - Android Bionic (`aarch64-linux-android` / `x86_64-linux-android`) avoids OS-TLS keys and
//!   passes `-D clippy::missing_const_for_thread_local` without lint suppressions.

use std::{
    collections::HashMap,
    sync::{
        OnceLock, PoisonError, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, ThreadId},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ThreadScopeState {
    in_pool_task: bool,
    scope_depth: usize,
}

impl ThreadScopeState {
    const IDLE: Self = Self {
        in_pool_task: false,
        scope_depth: 0,
    };

    const fn is_idle(self) -> bool {
        !self.in_pool_task && self.scope_depth == 0
    }
}

static ACTIVE_THREAD_ENTRIES: AtomicUsize = AtomicUsize::new(0);
static GLOBAL_POOL_BUSY: AtomicBool = AtomicBool::new(false);
static THREAD_SCOPE_MAP: OnceLock<RwLock<HashMap<ThreadId, ThreadScopeState>>> = OnceLock::new();

fn thread_scope_map() -> &'static RwLock<HashMap<ThreadId, ThreadScopeState>> {
    THREAD_SCOPE_MAP.get_or_init(|| RwLock::new(HashMap::new()))
}

fn read_current_thread_state() -> ThreadScopeState {
    if ACTIVE_THREAD_ENTRIES.load(Ordering::Acquire) == 0 {
        return ThreadScopeState::IDLE;
    }
    let tid = thread::current().id();
    let map = thread_scope_map()
        .read()
        .unwrap_or_else(PoisonError::into_inner);
    match map.get(&tid).copied() {
        Some(state) => state,
        None => ThreadScopeState::IDLE,
    }
}

fn mutate_current_thread_state(f: impl FnOnce(&mut ThreadScopeState)) {
    let tid = thread::current().id();
    let mut map = thread_scope_map()
        .write()
        .unwrap_or_else(PoisonError::into_inner);
    let mut existed = true;
    let state = map.entry(tid).or_insert_with(|| {
        existed = false;
        ThreadScopeState::IDLE
    });
    f(state);
    let now_idle = state.is_idle();
    if !existed && !now_idle {
        ACTIVE_THREAD_ENTRIES.fetch_add(1, Ordering::AcqRel);
    } else if existed && now_idle {
        map.remove(&tid);
        ACTIVE_THREAD_ENTRIES.fetch_sub(1, Ordering::AcqRel);
    } else if !existed && now_idle {
        map.remove(&tid);
    }
}

pub(super) fn is_current_thread_in_pool_task() -> bool {
    read_current_thread_state().in_pool_task
}

/// RAII guard marking the calling thread as executing inside a [`super::CpuThreadPool`] worker or inline task.
///
/// Persistent background worker threads enter once at thread startup and release on pool shutdown
/// so per-task dispatch performs zero global `RwLock::write()` operations while preserving zero
/// `thread_local!` usage on Android Bionic. Caller-thread and inline dispatches enter once per
/// dispatch and restore their prior flag on drop.
pub(super) struct PoolTaskGuard {
    previous: bool,
}

impl PoolTaskGuard {
    pub(super) fn enter() -> Self {
        let mut previous = false;
        mutate_current_thread_state(|state| {
            previous = state.in_pool_task;
            state.in_pool_task = true;
        });
        Self { previous }
    }
}

impl Drop for PoolTaskGuard {
    fn drop(&mut self) {
        let prev = self.previous;
        mutate_current_thread_state(|state| {
            state.in_pool_task = prev;
        });
    }
}

/// RAII token marking an active outer CPU parallel scope on the current thread (`L83.A.2`, `L184.C.2`).
///
/// Inner callers (including [`super::Parallelism::host`] and `flm_quant::matmul`) execute sequentially
/// instead of spawning nested OS worker threads, without polluting unrelated host threads.
#[derive(Debug)]
pub struct ParallelScopeGuard {
    releases_global_pool: bool,
    _not_send: core::marker::PhantomData<*const ()>,
}

impl Drop for ParallelScopeGuard {
    fn drop(&mut self) {
        mutate_current_thread_state(|state| {
            state.scope_depth = state.scope_depth.saturating_sub(1);
        });
        if self.releases_global_pool {
            GLOBAL_POOL_BUSY.store(false, Ordering::Release);
            #[cfg(test)]
            super::tests::release_shared_scope_slot();
        }
    }
}

/// Enters an outer CPU parallel scope on the calling thread, suppressing nested worker forks (`L83.A.2`, `L184.C.2`).
#[must_use]
pub fn enter_outer_parallel_scope() -> ParallelScopeGuard {
    mutate_current_thread_state(|state| {
        state.scope_depth = state.scope_depth.saturating_add(1);
    });
    ParallelScopeGuard {
        releases_global_pool: false,
        _not_send: core::marker::PhantomData,
    }
}

/// Attempts to acquire the single-level global parallel dispatch scope if no outer scope is active (`L83.A.2`, `L184.C.2`).
#[must_use]
pub fn try_enter_parallel_scope() -> Option<ParallelScopeGuard> {
    let current = read_current_thread_state();
    if current.in_pool_task {
        tracing::debug!("already inside CpuThreadPool task; skipping nested scope");
        return None;
    }
    if current.scope_depth > 0 {
        tracing::debug!(
            active = current.scope_depth,
            "parallel scope already active on current thread; skipping nested scope"
        );
        return None;
    }
    #[cfg(test)]
    if GLOBAL_POOL_BUSY.load(Ordering::Acquire) {
        return None;
    }
    #[cfg(test)]
    super::tests::acquire_shared_scope_slot();
    match GLOBAL_POOL_BUSY.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed) {
        Ok(_prev) => {
            mutate_current_thread_state(|state| {
                state.scope_depth = state.scope_depth.saturating_add(1);
            });
            Some(ParallelScopeGuard {
                releases_global_pool: true,
                _not_send: core::marker::PhantomData,
            })
        }
        Err(busy) => {
            #[cfg(test)]
            super::tests::release_shared_scope_slot();
            tracing::debug!(
                busy,
                "global CpuThreadPool already busy; running scope inline"
            );
            None
        }
    }
}

/// Returns the current nesting depth of active CPU parallel scopes on the calling thread (`L83.A.2`, `L184.C.2`).
#[must_use]
pub fn active_parallel_scopes() -> usize {
    let current = read_current_thread_state();
    if current.scope_depth == 0 && current.in_pool_task {
        1
    } else {
        current.scope_depth
    }
}
