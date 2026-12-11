#![forbid(unsafe_code)]
//! Deadline-Sleeping, Abort-on-Drop Driver for [`TimerWheelService::tick`] (`TODO L72.C.2`).
//!
//! Sleeps until the **earliest** `fire_at_unix_ms` in [`TimerWheelService`] and re-computes after
//! each tick (`tokio::time::sleep_until` on native and `setTimeout` via `wasm_bindgen_futures` on Web),
//! aborting its background task immediately when dropped.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Mutex;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use crate::tools::{
    Clock, SystemClock,
    schedule::{types::MonotonicInstant, wheel::TimerWheelService},
};

/// Maximum idle sleep slice when no timers are armed or when waiting for a distant deadline (`60,000 ms`).
const MAX_DRIVER_SLEEP_SLICE_MS: u64 = 60_000;
/// Minimum yield delay when a timer is immediately due (`1 ms`).
const MIN_IMMEDIATE_YIELD_MS: u64 = 1;

/// Deadline-sleeping, abort-on-drop runtime driver for [`TimerWheelService::tick`] (`L72.C.2`, `L80.I.1`, `L80.I.3`).
#[must_use = "dropping TimerWheelDriver immediately aborts its background timer wheel task"]
pub struct TimerWheelDriver {
    wheel: TimerWheelService,
    running: Arc<AtomicBool>,
    shutdown_notify: Arc<tokio::sync::Notify>,
    #[cfg(not(target_arch = "wasm32"))]
    owned_task: Mutex<Option<crate::ownership::OwnedTask<()>>>,
    #[cfg(not(target_arch = "wasm32"))]
    abort_handle: Option<tokio::task::AbortHandle>,
}

impl std::fmt::Debug for TimerWheelDriver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TimerWheelDriver")
            .field("is_running", &self.is_running())
            .finish_non_exhaustive()
    }
}

impl TimerWheelDriver {
    /// Spawns a new [`TimerWheelDriver`] driving `wheel.tick_reconciled(...)` and `supervisor_check_in_tick`
    /// using the production [`SystemClock`] until stopped or dropped (`L72.C.2`, `L80.I.1`, `L80.I.3`).
    pub fn spawn(wheel: TimerWheelService) -> Self {
        Self::spawn_with_clock(wheel, Arc::new(SystemClock))
    }

    /// Spawns a new [`TimerWheelDriver`] using the provided `clock` (`SystemClock` or `VirtualClock`).
    pub fn spawn_with_clock(wheel: TimerWheelService, clock: Arc<dyn Clock>) -> Self {
        let running = Arc::new(AtomicBool::new(true));
        let shutdown_notify = Arc::new(tokio::sync::Notify::new());
        let wheel_for_task = wheel.clone();
        let running_for_task = Arc::clone(&running);
        let shutdown_for_task = Arc::clone(&shutdown_notify);
        let wakeup_notify = wheel.wakeup_notify();

        let driver_fut = async move {
            while running_for_task.load(Ordering::SeqCst) {
                let now_wall_ms = clock.now_ms();
                let now_mono = MonotonicInstant::now();
                let _fired = wheel_for_task.tick_reconciled(now_mono, now_wall_ms);
                if let Some(runtime) = wheel_for_task.async_runtime() {
                    let idle_run_ids = wheel_for_task.inbox().idle_run_ids();
                    for owner_run_id in idle_run_ids {
                        let _digest = runtime.supervisor_check_in_tick(
                            &wheel_for_task,
                            &owner_run_id,
                            now_wall_ms,
                        );
                    }
                }

                if !running_for_task.load(Ordering::SeqCst) {
                    break;
                }

                let earliest_timer = wheel_for_task.earliest_armed_fire_at_ms();
                let earliest_check_in = wheel_for_task.inbox().earliest_idle_check_in_at_ms();
                let next_deadline_ms = match (earliest_timer, earliest_check_in) {
                    (Some(t), Some(c)) => Some(t.min(c)),
                    (Some(t), None) => Some(t),
                    (None, Some(c)) => Some(c),
                    (None, None) => None,
                };

                let sleep_ms = match next_deadline_ms {
                    Some(earliest_fire_ms) if earliest_fire_ms <= now_wall_ms => {
                        MIN_IMMEDIATE_YIELD_MS
                    }
                    Some(earliest_fire_ms) => earliest_fire_ms
                        .saturating_sub(now_wall_ms)
                        .min(MAX_DRIVER_SLEEP_SLICE_MS),
                    None => MAX_DRIVER_SLEEP_SLICE_MS,
                };

                tokio::select! {
                    () = shutdown_for_task.notified() => {
                        break;
                    }
                    () = wakeup_notify.notified() => {}
                    () = sleep_until_deadline_ms(sleep_ms) => {}
                }
            }
            running_for_task.store(false, Ordering::SeqCst);
        };

        #[cfg(not(target_arch = "wasm32"))]
        let (owned_task, abort_handle) = {
            let task = crate::ownership::TaskOwnershipTree::global().spawn_owned(
                None,
                crate::ownership::AsyncTaskKind::Schedule,
                driver_fut,
            );
            let abort = task.abort_handle();
            (Mutex::new(Some(task)), abort)
        };

        #[cfg(target_arch = "wasm32")]
        {
            crate::ownership::spawn_background_owned(
                None,
                crate::ownership::AsyncTaskKind::Schedule,
                driver_fut,
            );
        }

        Self {
            wheel,
            running,
            shutdown_notify,
            #[cfg(not(target_arch = "wasm32"))]
            owned_task,
            #[cfg(not(target_arch = "wasm32"))]
            abort_handle,
        }
    }

    /// Explicitly stops and aborts the background [`TimerWheelDriver`] task (`L80.I.3`).
    pub fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
        self.shutdown_notify.notify_waiters();
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(ref handle) = self.abort_handle {
                handle.abort();
            }
            let taken = match self.owned_task.lock() {
                Ok(mut g) => g.take(),
                Err(p) => p.into_inner().take(),
            };
            drop(taken);
        }
    }

    /// Returns a reference to the underlying [`TimerWheelService`].
    #[must_use]
    pub const fn wheel(&self) -> &TimerWheelService {
        &self.wheel
    }

    /// Returns `true` if the driver loop is currently active.
    #[must_use]
    pub fn is_running(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref handle) = self.abort_handle
            && handle.is_finished()
        {
            return false;
        }
        self.running.load(Ordering::SeqCst)
    }

    /// Returns a clone of the shared atomic running flag so tests can verify cancellation after `Drop`.
    #[must_use]
    pub fn running_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.running)
    }

    /// Returns a clone of the native [`tokio::task::AbortHandle`] so tests can assert `is_finished` after `Drop`.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn abort_handle(&self) -> Option<tokio::task::AbortHandle> {
        self.abort_handle.clone()
    }
}

impl Drop for TimerWheelDriver {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(crate) async fn sleep_until_deadline_ms(delay_ms: u64) {
    #[cfg(target_arch = "wasm32")]
    {
        const MAX_BROWSER_TIMEOUT_MS: i32 = 2_147_483_647;
        let delay_i32 = match i32::try_from(delay_ms) {
            Ok(v) => v,
            Err(_err) => MAX_BROWSER_TIMEOUT_MS,
        };
        let (mut tx, rx) = tokio::sync::oneshot::channel::<()>();
        wasm_bindgen_futures::spawn_local(async move {
            let mut timer_id = None;
            let promise = js_sys::Promise::new(&mut |resolve, _reject| {
                let global = js_sys::global();
                match js_sys::Reflect::get(&global, &"setTimeout".into()) {
                    Ok(set_timeout) => {
                        match wasm_bindgen::JsCast::dyn_into::<js_sys::Function>(set_timeout) {
                            Ok(func) => match func.call2(
                                &global,
                                &resolve,
                                &wasm_bindgen::JsValue::from(delay_i32),
                            ) {
                                Ok(tid) => {
                                    timer_id = Some(tid);
                                }
                                Err(err) => {
                                    tracing::debug!(?err, "setTimeout call failed");
                                }
                            },
                            Err(err) => {
                                tracing::debug!(?err, "setTimeout is not a JS Function");
                            }
                        }
                    }
                    Err(err) => {
                        tracing::debug!(?err, "setTimeout property unavailable on global");
                    }
                }
            });
            tokio::select! {
                biased;
                () = tx.closed() => {
                    if let Some(tid) = timer_id {
                        let global = js_sys::global();
                        match js_sys::Reflect::get(&global, &"clearTimeout".into()) {
                            Ok(clear_timeout) => {
                                match wasm_bindgen::JsCast::dyn_into::<js_sys::Function>(clear_timeout) {
                                    Ok(func) => {
                                        if let Err(err) = func.call1(&global, &tid) {
                                            tracing::debug!(?err, "clearTimeout call failed");
                                        }
                                    }
                                    Err(err) => {
                                        tracing::debug!(?err, "clearTimeout is not a JS Function");
                                    }
                                }
                            }
                            Err(err) => {
                                tracing::debug!(?err, "clearTimeout property unavailable on global");
                            }
                        }
                    }
                }
                awaited = wasm_bindgen_futures::JsFuture::from(promise) => {
                    if let Err(err) = awaited {
                        tracing::debug!(?err, "setTimeout JsFuture failed");
                    }
                    if tx.send(()).is_err() {
                        tracing::trace!("sleep_until_deadline_ms receiver dropped before timer completion");
                    }
                }
            }
        });
        if let Err(err) = rx.await {
            tracing::trace!(?err, "sleep_until_deadline_ms oneshot sender dropped");
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if tokio::runtime::Handle::try_current().is_ok() {
            let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(delay_ms);
            tokio::time::sleep_until(deadline).await;
        } else {
            std::thread::sleep(std::time::Duration::from_millis(delay_ms));
        }
    }
}

/// Cross-platform async sleep supporting both native Tokio runtimes and `wasm32` browser event loops.
pub(crate) async fn sleep_for_duration(duration: std::time::Duration) {
    let delay_ms = match u64::try_from(duration.as_millis()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    sleep_until_deadline_ms(delay_ms).await;
}

/// Cross-platform async timeout supporting both native Tokio runtimes, synchronous `block_on`
/// executors, and `wasm32` browser event loops (`setTimeout` with automatic `clearTimeout` on drop).
pub(crate) async fn timeout_future<F, T>(duration: std::time::Duration, fut: F) -> Result<T, ()>
where
    F: Future<Output = T>,
{
    #[cfg(not(target_arch = "wasm32"))]
    if tokio::runtime::Handle::try_current().is_ok() {
        return tokio::time::timeout(duration, fut)
            .await
            .map_err(|_elapsed| ());
    }
    let delay_ms = match u64::try_from(duration.as_millis()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u64::MAX,
    };
    tokio::select! {
        biased;
        res = fut => Ok(res),
        () = sleep_until_deadline_ms(delay_ms) => Err(()),
    }
}
