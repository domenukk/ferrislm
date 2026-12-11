#![forbid(unsafe_code)]
//! Deterministic clock seam (`MonotonicClock`, `SystemMonotonicClock`, `SimulatedClock`).
//!
//! Supports testing multi-key chord timeouts (`1000ms`), double-`Esc` `/rewind` windows (`400ms`),
//! and double-`Ctrl+C` exit windows (`2000ms`) with zero wall-clock sleep (`Track L84.J.2`).

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Instant,
};

/// Monotonic millisecond clock used by [`super::InteractionEngine`].
pub trait MonotonicClock: Send + Sync {
    /// Returns elapsed monotonic milliseconds since engine creation.
    fn now_ms(&self) -> u64;
}

/// Production monotonic clock backed by [`std::time::Instant`].
#[derive(Debug, Clone)]
pub struct SystemMonotonicClock {
    epoch: Instant,
}

impl Default for SystemMonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemMonotonicClock {
    /// Creates a new [`SystemMonotonicClock`] anchored at `Instant::now`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
        }
    }
}

impl MonotonicClock for SystemMonotonicClock {
    fn now_ms(&self) -> u64 {
        let millis = self.epoch.elapsed().as_millis();
        match u64::try_from(millis.min(u128::from(u64::MAX))).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        }
    }
}

/// Deterministic virtual clock for unit tests, golden trace replay, and grammar fuzzing.
#[derive(Debug, Default)]
pub struct SimulatedClock {
    current_ms: AtomicU64,
}

impl SimulatedClock {
    /// Creates a new [`SimulatedClock`] starting at `initial_ms`.
    #[must_use]
    pub const fn new(initial_ms: u64) -> Self {
        Self {
            current_ms: AtomicU64::new(initial_ms),
        }
    }

    /// Advances the simulated clock by `delta_ms` milliseconds.
    pub fn advance_ms(&self, delta_ms: u64) -> u64 {
        self.current_ms
            .fetch_add(delta_ms, Ordering::SeqCst)
            .saturating_add(delta_ms)
    }

    /// Sets the simulated clock to an exact millisecond timestamp.
    pub fn set_ms(&self, timestamp_ms: u64) {
        self.current_ms.store(timestamp_ms, Ordering::SeqCst);
    }
}

impl MonotonicClock for SimulatedClock {
    fn now_ms(&self) -> u64 {
        self.current_ms.load(Ordering::SeqCst)
    }
}
