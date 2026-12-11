//! Ring-buffer flight recorder capturing runtime events for post-mortem analysis (`L76.C.3`).

use std::{
    collections::VecDeque,
    sync::RwLock,
    time::{SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

/// Default maximum number of events retained in the flight recorder ring buffer.
pub const DEFAULT_FLIGHT_RECORDER_CAPACITY: usize = 1024;

/// High-level event category recorded in the flight recorder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlightEventKind {
    /// Turn started with prompt length.
    TurnStarted {
        /// Number of prompt tokens.
        prompt_tokens: usize,
    },
    /// Turn completed with generated token count and elapsed ms.
    TurnCompleted {
        /// Number of generated tokens.
        generated_tokens: usize,
        /// Elapsed wall-clock time in milliseconds.
        elapsed_ms: u64,
    },
    /// Speculative verification round with draft and acceptance counts.
    SpeculativeRound {
        /// Number of drafted tokens.
        drafted: usize,
        /// Number of accepted tokens.
        accepted: usize,
    },
    /// `LoRA` adapter loaded or unloaded.
    AdapterLifecycle {
        /// Adapter name identifier.
        name: String,
        /// Action lifecycle transition performed.
        action: String,
    },
    /// Runtime warning or error event.
    WarningOrError {
        /// Warning or error descriptive message.
        message: String,
    },
}

/// A timestamped flight recorder event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightRecorderEvent {
    /// Timestamp in milliseconds since UNIX epoch.
    pub timestamp_ms: u64,
    /// Detailed event payload.
    pub kind: FlightEventKind,
}

/// Snapshot of flight recorder state for telemetry export.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightRecorderSnapshot {
    /// Ordered list of retained events from oldest to newest.
    pub events: Vec<FlightRecorderEvent>,
    /// Total lifetime events recorded since startup or last clear.
    pub total_recorded: u64,
    /// Maximum ring buffer capacity.
    pub capacity: usize,
}

/// Thread-safe ring buffer capturing high-frequency runtime events.
#[derive(Debug)]
pub struct FlightRecorder {
    events: RwLock<VecDeque<FlightRecorderEvent>>,
    capacity: usize,
    total_recorded: std::sync::atomic::AtomicU64,
}

impl Default for FlightRecorder {
    fn default() -> Self {
        Self::new(DEFAULT_FLIGHT_RECORDER_CAPACITY)
    }
}

impl FlightRecorder {
    /// Create a new flight recorder with fixed ring buffer capacity.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(16);
        Self {
            events: RwLock::new(VecDeque::with_capacity(cap)),
            capacity: cap,
            total_recorded: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Record an event into the ring buffer.
    pub fn record(&self, kind: FlightEventKind) {
        let now_ms =
            SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
                match u64::try_from(d.as_millis()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => u64::MAX,
                }
            });

        let event = FlightRecorderEvent {
            timestamp_ms: now_ms,
            kind,
        };

        let mut lock = self
            .events
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if lock.len() >= self.capacity {
            lock.pop_front();
        }
        lock.push_back(event);
        drop(lock);
        self.total_recorded
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Export a snapshot of the current flight recorder buffer.
    #[must_use]
    pub fn snapshot(&self) -> FlightRecorderSnapshot {
        let events = self
            .events
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect();

        FlightRecorderSnapshot {
            events,
            total_recorded: self
                .total_recorded
                .load(std::sync::atomic::Ordering::Relaxed),
            capacity: self.capacity,
        }
    }

    /// Clear all events in the ring buffer.
    pub fn clear(&self) {
        self.events
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.total_recorded
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Current number of retained events in the ring buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.read().map_or(0, |l| l.len())
    }

    /// Returns `true` if the ring buffer contains zero events.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
