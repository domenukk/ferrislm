//! Ticketed GPU completion traits, native/device awaiters, and cooperative [`YieldBudget`] (`docs/design/browser_e2e.md` §8.3–8.5, L67.2.2, L67.2.5).

use core::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use flm_common::Clock;
use gpu_compute::{ComputeDevice, ReadbackTicket};

use crate::decode::helpers::map_compute_error_device;

/// Default cooperative yield budget duration in milliseconds (`8 ms`, `docs/design/browser_e2e.md` §8.5).
pub const DEFAULT_YIELD_BUDGET_MS: u64 = 8;

/// Error message emitted when cooperative cancellation/abort triggers via [`YieldBudget`].
pub const ERR_YIELD_BUDGET_ABORTED: &str = "Generation aborted via cooperative YieldBudget";

/// A zero-cost future that yields to the cooperative executor or browser event loop once.
#[derive(Debug, Default)]
pub struct YieldNow {
    #[cfg(not(target_arch = "wasm32"))]
    yielded: bool,
    #[cfg(target_arch = "wasm32")]
    inner: flm_common::EventLoopYield,
}

impl YieldNow {
    /// Construct a new single-turn yield future.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            yielded: false,
            #[cfg(target_arch = "wasm32")]
            inner: flm_common::yield_to_event_loop(),
        }
    }
}

impl Future for YieldNow {
    type Output = ();

    #[cfg(not(target_arch = "wasm32"))]
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.yielded {
            Poll::Ready(())
        } else {
            self.yielded = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }

    #[cfg(target_arch = "wasm32")]
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        Pin::new(&mut self.inner).poll(cx)
    }
}

/// Asynchronous GPU completion adapter carrying a [`ReadbackTicket`] (`docs/design/browser_e2e.md` §8.3, L67.2.2).
pub trait GpuCompletion: Send + Sync {
    /// Await a non-blocking readback enqueued by [`ComputeDevice::enqueue_read`].
    fn await_readback<'a>(
        &'a self,
        device: &'a dyn ComputeDevice,
        ticket: ReadbackTicket,
    ) -> impl Future<Output = flm_common::Result<Vec<u8>>> + Send + 'a;
}

/// Native poller that cooperatively yields while polling [`ComputeDevice::poll_read`] for ticket completion.
#[derive(Debug, Clone, Default)]
pub struct NativePollCompletion {
    device: Option<Arc<dyn ComputeDevice>>,
}

/// Alias for [`NativePollCompletion`].
pub type NativePoller = NativePollCompletion;

impl NativePollCompletion {
    /// Create a new [`NativePollCompletion`] poller.
    #[must_use]
    pub const fn new() -> Self {
        Self { device: None }
    }

    /// Create a [`NativePollCompletion`] bound to a specific [`ComputeDevice`].
    #[must_use]
    pub fn for_device(device: Arc<dyn ComputeDevice>) -> Self {
        Self {
            device: Some(device),
        }
    }
}

#[cfg(target_arch = "wasm32")]
struct WakerReadbackFuture<'a> {
    target: &'a dyn ComputeDevice,
    ticket: ReadbackTicket,
}

#[cfg(target_arch = "wasm32")]
impl Future for WakerReadbackFuture<'_> {
    type Output = flm_common::Result<Vec<u8>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.target.poll_read_with_waker(self.ticket, cx.waker()) {
            Ok(Some(bytes)) => Poll::Ready(Ok(bytes)),
            Ok(None) => {
                // Device registers waker via poll_read_with_waker; zero spin-polling.
                Poll::Pending
            }
            Err(err) => Poll::Ready(Err(map_compute_error_device(self.target, &err))),
        }
    }
}

impl GpuCompletion for NativePollCompletion {
    #[cfg(not(target_arch = "wasm32"))]
    fn await_readback<'a>(
        &'a self,
        device: &'a dyn ComputeDevice,
        ticket: ReadbackTicket,
    ) -> impl Future<Output = flm_common::Result<Vec<u8>>> + Send + 'a {
        let target = self.device.as_deref().unwrap_or(device);
        std::future::ready(
            target
                .wait_read(ticket)
                .map_err(|err| map_compute_error_device(target, &err)),
        )
    }

    #[cfg(target_arch = "wasm32")]
    async fn await_readback<'a>(
        &'a self,
        device: &'a dyn ComputeDevice,
        ticket: ReadbackTicket,
    ) -> flm_common::Result<Vec<u8>> {
        let target = self.device.as_deref().unwrap_or(device);
        WakerReadbackFuture { target, ticket }.await
    }
}

/// Browser / `wgpu` `mapAsync`-driven completion adapter (`L67.2.2`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DeviceAsyncCompletion;

impl DeviceAsyncCompletion {
    /// Create a new [`DeviceAsyncCompletion`] adapter.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl GpuCompletion for DeviceAsyncCompletion {
    #[cfg(not(target_arch = "wasm32"))]
    fn await_readback<'a>(
        &'a self,
        device: &'a dyn ComputeDevice,
        ticket: ReadbackTicket,
    ) -> impl Future<Output = flm_common::Result<Vec<u8>>> + Send + 'a {
        std::future::ready(
            device
                .wait_read(ticket)
                .map_err(|err| map_compute_error_device(device, &err)),
        )
    }

    #[cfg(target_arch = "wasm32")]
    async fn await_readback<'a>(
        &'a self,
        device: &'a dyn ComputeDevice,
        ticket: ReadbackTicket,
    ) -> flm_common::Result<Vec<u8>> {
        loop {
            if let Some(bytes) = device
                .poll_read(ticket)
                .map_err(|err| map_compute_error_device(device, &err))?
            {
                return Ok(bytes);
            }
            YieldNow::new().await;
        }
    }
}

/// Cooperative event-loop yield budget (default `8 ms`) with observable abort handling (`docs/design/browser_e2e.md` §8.5, L67.2.5).
#[derive(Clone)]
pub struct YieldBudget {
    budget: Duration,
    last_yield: Clock,
    abort_flag: Option<Arc<AtomicBool>>,
    pause_flag: Option<Arc<AtomicBool>>,
    drain_handler: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    yield_count: usize,
}

impl core::fmt::Debug for YieldBudget {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("YieldBudget")
            .field("budget", &self.budget)
            .field("last_yield", &self.last_yield)
            .field("abort_flag", &self.abort_flag)
            .field("pause_flag", &self.pause_flag)
            .field("has_drain_handler", &self.drain_handler.is_some())
            .field("yield_count", &self.yield_count)
            .finish()
    }
}

impl Default for YieldBudget {
    fn default() -> Self {
        Self::default_budget()
    }
}

impl YieldBudget {
    /// Construct a [`YieldBudget`] with an explicit time slice duration.
    #[must_use]
    pub fn new(budget: Duration) -> Self {
        Self {
            budget,
            last_yield: Clock::now(),
            abort_flag: None,
            pause_flag: None,
            drain_handler: None,
            yield_count: 0,
        }
    }

    /// Construct a [`YieldBudget`] with the default `8 ms` duration (`DEFAULT_YIELD_BUDGET_MS`).
    #[must_use]
    pub fn default_budget() -> Self {
        Self::new(Duration::from_millis(DEFAULT_YIELD_BUDGET_MS))
    }

    /// Attach a shared cooperative abort flag checked at every prefill chunk and decode step boundary.
    #[must_use]
    pub fn with_abort_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.abort_flag = Some(flag);
        self
    }

    /// Attach a shared cooperative pause flag checked at every prefill chunk and decode step boundary.
    #[must_use]
    pub fn with_pause_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.pause_flag = Some(flag);
        self
    }

    /// Attach a cooperative request/signal drain handler checked at every prefill chunk and decode step (`L67.2.5`).
    ///
    /// Returning `false` from `handler` signals cooperative cancellation.
    #[must_use]
    pub fn with_drain_handler(mut self, handler: Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        self.drain_handler = Some(handler);
        self
    }

    /// Configured budget duration.
    #[must_use]
    pub const fn budget(&self) -> Duration {
        self.budget
    }

    /// Total number of macrotask/executor yields performed so far.
    #[must_use]
    pub const fn yield_count(&self) -> usize {
        self.yield_count
    }

    /// Returns `true` if cancellation has been requested on the attached abort flag.
    #[must_use]
    pub fn is_aborted(&self) -> bool {
        self.abort_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::SeqCst))
    }

    /// Returns `true` if pause has been requested on the attached pause flag.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.pause_flag
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }

    /// Signal cooperative cancellation on the attached abort flag.
    pub fn abort(&self) {
        if let Some(flag) = &self.abort_flag {
            flag.store(true, Ordering::SeqCst);
        }
    }

    /// Drain pending control signals via `on_drain` and yield to the executor if the budget (`8 ms`) has elapsed.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the abort flag is set or `on_drain` returns `false`.
    pub async fn check_and_yield<F>(&mut self, mut on_drain: F) -> flm_common::Result<()>
    where
        F: FnMut() -> bool,
    {
        loop {
            let drain_ok = match &self.drain_handler {
                Some(handler) => handler() && on_drain(),
                None => on_drain(),
            };
            if self.is_aborted() || !drain_ok {
                return Err(flm_common::Error::Compute(
                    ERR_YIELD_BUDGET_ABORTED.to_owned(),
                ));
            }
            if !self.is_paused() {
                break;
            }
            YieldNow::new().await;
            self.yield_count += 1;
            self.last_yield = Clock::now();
        }
        if self.last_yield.elapsed() >= self.budget {
            YieldNow::new().await;
            self.yield_count += 1;
            self.last_yield = Clock::now();
            let drain_ok = match &self.drain_handler {
                Some(handler) => handler() && on_drain(),
                None => on_drain(),
            };
            if self.is_aborted() || !drain_ok {
                return Err(flm_common::Error::Compute(
                    ERR_YIELD_BUDGET_ABORTED.to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Check the abort flag and yield if the budget has expired.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Compute`] if the abort flag is set.
    pub async fn maybe_yield(&mut self) -> flm_common::Result<()> {
        self.check_and_yield(|| true).await
    }
}
