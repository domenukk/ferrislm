//! Download timing and throughput metrics calculation.

/// Minimum elapsed seconds threshold before calculating throughput metrics to avoid division by near-zero.
pub const MIN_ELAPSED_SECS_FOR_METRICS: f64 = 0.0001;

/// Milliseconds per second for time conversion.
pub const MILLISECONDS_PER_SECOND: f64 = 1000.0;

/// Real elapsed timer for computing download speed and ETA without fabricated constants.
#[derive(Debug, Clone)]
pub struct DownloadTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start_instant: std::time::Instant,
    #[cfg(target_arch = "wasm32")]
    start_ms: f64,
    transfer_start_bytes: u64,
}

impl DownloadTimer {
    /// Start a new download timer for a transfer starting at `initial_bytes`.
    #[must_use]
    pub fn new(initial_bytes: u64) -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start_instant: std::time::Instant::now(),
            #[cfg(target_arch = "wasm32")]
            start_ms: js_sys::Date::now(),
            transfer_start_bytes: initial_bytes,
        }
    }

    /// Compute elapsed time in seconds.
    #[must_use]
    pub fn elapsed_secs(&self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start_instant.elapsed().as_secs_f64()
        }
        #[cfg(target_arch = "wasm32")]
        {
            let now = js_sys::Date::now();
            let elapsed_ms = (now - self.start_ms).max(0.0);
            elapsed_ms / MILLISECONDS_PER_SECOND
        }
    }

    /// Calculate throughput (bytes/sec) and estimated remaining seconds from measured progress.
    #[must_use]
    pub fn compute_metrics(&self, done_bytes: u64, total_bytes: u64) -> (f64, Option<u64>) {
        let elapsed = self.elapsed_secs();
        let downloaded_in_session = done_bytes.saturating_sub(self.transfer_start_bytes);
        if elapsed > MIN_ELAPSED_SECS_FOR_METRICS && downloaded_in_session > 0 {
            // NOLINT: downloaded_in_session is a positive integer
            #[expect(
                clippy::cast_precision_loss,
                reason = "downloaded_in_session is cast to float for throughput arithmetic"
            )]
            let bytes_per_s = (downloaded_in_session as f64) / elapsed;
            let remaining_bytes = total_bytes.saturating_sub(done_bytes);
            let eta_secs = if bytes_per_s > 0.0 && remaining_bytes > 0 {
                // NOLINT: remaining_bytes / bytes_per_s is a positive duration
                #[expect(
                    clippy::cast_precision_loss,
                    clippy::cast_sign_loss,
                    clippy::cast_possible_truncation,
                    reason = "ETA calculation produces positive seconds"
                )]
                {
                    Some(((remaining_bytes as f64) / bytes_per_s) as u64)
                }
            } else if remaining_bytes == 0 {
                Some(0)
            } else {
                None
            };
            (bytes_per_s, eta_secs)
        } else if done_bytes >= total_bytes && total_bytes > 0 {
            (0.0, Some(0))
        } else {
            (0.0, None)
        }
    }
}
