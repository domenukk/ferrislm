//! High-resolution monotonic clock abstraction for cross-platform timing (`L67.0.5`).
//!
//! Provides a uniform [`Clock`] / [`Instant`] timestamp type that wraps [`std::time::Instant`]
//! on native targets and `performance.now` on WebAssembly (`wasm32`).

use std::time::Duration;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = performance, js_name = now)]
    fn performance_now() -> f64;
}

#[cfg(target_arch = "wasm32")]
const NANOS_PER_MILLI_F64: f64 = 1_000_000.0;

/// Alias for [`Clock`] providing a drop-in replacement for [`std::time::Instant`].
pub type Instant = Clock;

/// A target-agnostic monotonically increasing clock timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Clock {
    #[cfg(not(target_arch = "wasm32"))]
    inner: std::time::Instant,
    #[cfg(target_arch = "wasm32")]
    nanos: u64,
}

impl Clock {
    /// Returns the current monotonic timestamp.
    #[must_use]
    pub fn now() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                inner: std::time::Instant::now(),
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let now_ms = performance_now();
            let nanos = if now_ms.is_finite() && now_ms > 0.0 {
                flm_config::f64_to_u64_saturating(now_ms * NANOS_PER_MILLI_F64)
            } else {
                0
            };
            Self { nanos }
        }
    }

    /// Returns a monotonic millisecond timestamp (`>= 1_700_000_000_000`) suitable for wall-clock
    /// intervals on both native (`SystemTime`) and WebAssembly (`performance.now`).
    #[must_use]
    pub fn now_epoch_ms() -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                Ok(dur) => match u64::try_from(dur.as_millis()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u64::MAX,
                },
                Err(err) => {
                    tracing::debug!(error = %err, "system clock before UNIX_EPOCH; defaulting to 0");
                    0
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            1_700_000_000_000u64.saturating_add(Self::now().nanos.div_euclid(1_000_000))
        }
    }

    /// Returns the amount of time elapsed since this timestamp was created.
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.inner.elapsed()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let current = Self::now();
            current.duration_since(*self)
        }
    }

    /// Returns the duration elapsed between an earlier timestamp and this timestamp.
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn duration_since(&self, earlier: Self) -> Duration {
        self.inner.duration_since(earlier.inner)
    }

    /// Returns the duration elapsed between an earlier timestamp and this timestamp.
    #[cfg(target_arch = "wasm32")]
    #[must_use]
    pub const fn duration_since(&self, earlier: Self) -> Duration {
        let diff_nanos = self.nanos.saturating_sub(earlier.nanos);
        Duration::from_nanos(diff_nanos)
    }
}

impl Default for Clock {
    fn default() -> Self {
        Self::now()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clock_monotonic_elapsed() {
        let t0 = Clock::now();
        std::thread::sleep(Duration::from_millis(5));
        let elapsed = t0.elapsed();
        assert!(elapsed >= Duration::from_millis(1));
    }

    #[test]
    fn test_clock_duration_since() {
        let t0 = Instant::now();
        std::thread::sleep(Duration::from_millis(5));
        let t1 = Instant::now();
        let diff = t1.duration_since(t0);
        assert!(diff >= Duration::from_millis(1));
    }
}
