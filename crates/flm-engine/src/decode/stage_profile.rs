//! Host-side wall-clock accounting for the phases of the decode loop.
//!
//! GPU timestamp profiling ([`flm_model::model::profile::DecodeProfiler`]) answers "how long were
//! the kernels running". It cannot answer "where did the wall clock go", and on this project the
//! two turned out to differ by more than an order of magnitude: a measured Tensor G5 run spent
//! 554 ms inside kernels while decode took 22 227 ms. Nothing attributed the remainder.
//!
//! This module closes that gap. Each phase adds its elapsed nanoseconds to a process-global
//! counter, which costs one relaxed atomic add and allocates nothing, so it is always on.
//! Read it with [`crate::decode::stage_profile::snapshot`]; zero it between measured regions with [`crate::decode::stage_profile::reset`].

use core::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

/// A phase of the host-side decode loop.
///
/// The variants partition the wall clock of one token: the time between entering a decode step
/// and producing a token is accounted to exactly one of them at any instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DecodeStage {
    /// Recording and submitting a layer's dispatches up to and including the router.
    RecordLayer,
    /// Blocked on the device delivering the router's top-k expert indices.
    ///
    /// This is the per-`MoE`-layer synchronisation point: the host cannot choose slots until it
    /// knows which experts the router picked, and the router's input depends on the previous
    /// layer's output.
    AwaitRoutingReadback,
    /// Remapping expert identifiers onto slots and issuing residency repairs, on the host.
    ResolveResidency,
    /// Recording and submitting a layer's post-routing `MoE` dispatches.
    RecordMoeFinish,
    /// Blocked on the device delivering the final logits or argmax token.
    AwaitTokenReadback,
}

impl DecodeStage {
    /// Every stage, in declaration order. Used to iterate a [`StageTotals`] snapshot.
    pub const ALL: [Self; 5] = [
        Self::RecordLayer,
        Self::AwaitRoutingReadback,
        Self::ResolveResidency,
        Self::RecordMoeFinish,
        Self::AwaitTokenReadback,
    ];

    /// Dense index of this stage, used to address the counter arrays.
    #[must_use]
    pub const fn as_index(self) -> usize {
        match self {
            Self::RecordLayer => 0,
            Self::AwaitRoutingReadback => 1,
            Self::ResolveResidency => 2,
            Self::RecordMoeFinish => 3,
            Self::AwaitTokenReadback => 4,
        }
    }

    /// Stable machine-readable name, used as the key in benchmark reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RecordLayer => "record_layer",
            Self::AwaitRoutingReadback => "await_routing_readback",
            Self::ResolveResidency => "resolve_residency",
            Self::RecordMoeFinish => "record_moe_finish",
            Self::AwaitTokenReadback => "await_token_readback",
        }
    }
}

/// Number of distinct stages; the length of the counter arrays.
const STAGE_COUNT: usize = DecodeStage::ALL.len();

/// Milliseconds in a second, for converting a [`Duration`] to the units used in reports.
const MILLIS_PER_SECOND: f64 = 1000.0;

static STAGE_NANOS: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];
static STAGE_ENTRIES: [AtomicU64; STAGE_COUNT] = [const { AtomicU64::new(0) }; STAGE_COUNT];

/// Add one measured interval to a stage's running total.
pub fn record(stage: DecodeStage, elapsed: Duration) {
    let index = stage.as_index();
    let (Some(nanos), Some(entries)) = (STAGE_NANOS.get(index), STAGE_ENTRIES.get(index)) else {
        tracing::error!(
            stage = stage.as_str(),
            index,
            "decode stage index is outside the counter arrays; the stage table is inconsistent"
        );
        return;
    };
    let elapsed_nanos = match u64::try_from(elapsed.as_nanos()).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    nanos.fetch_add(elapsed_nanos, Ordering::Relaxed);
    entries.fetch_add(1, Ordering::Relaxed);
}

/// Time `body`, attributing its wall clock to `stage`, and return its value.
pub fn timed<T>(stage: DecodeStage, body: impl FnOnce() -> T) -> T {
    let started = flm_common::Instant::now();
    let out = body();
    record(stage, started.elapsed());
    out
}

/// Totals for one stage at the moment of a [`snapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageTotal {
    /// Which stage these totals belong to.
    pub stage: DecodeStage,
    /// Wall clock accumulated in this stage.
    pub elapsed: Duration,
    /// How many times the stage was entered.
    pub entries: u64,
}

impl StageTotal {
    /// Wall clock in milliseconds.
    #[must_use]
    pub fn elapsed_ms(self) -> f64 {
        self.elapsed.as_secs_f64() * MILLIS_PER_SECOND
    }
}

/// An immutable reading of every stage counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StageTotals {
    totals: [StageTotal; STAGE_COUNT],
}

impl StageTotals {
    /// Per-stage totals, in [`DecodeStage::ALL`] order.
    #[must_use]
    pub const fn totals(&self) -> &[StageTotal; STAGE_COUNT] {
        &self.totals
    }

    /// Sum of every stage's wall clock.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.totals
            .iter()
            .fold(Duration::ZERO, |acc, total| acc + total.elapsed)
    }
}

/// Read every stage counter.
#[must_use]
pub fn snapshot() -> StageTotals {
    let mut totals = [StageTotal {
        stage: DecodeStage::RecordLayer,
        elapsed: Duration::ZERO,
        entries: 0,
    }; STAGE_COUNT];
    for stage in DecodeStage::ALL {
        let index = stage.as_index();
        let (Some(nanos), Some(entries), Some(slot)) = (
            STAGE_NANOS.get(index),
            STAGE_ENTRIES.get(index),
            totals.get_mut(index),
        ) else {
            tracing::error!(
                stage = stage.as_str(),
                index,
                "decode stage index is outside the snapshot arrays; the stage table is inconsistent"
            );
            continue;
        };
        *slot = StageTotal {
            stage,
            elapsed: Duration::from_nanos(nanos.load(Ordering::Relaxed)),
            entries: entries.load(Ordering::Relaxed),
        };
    }
    StageTotals { totals }
}

/// Zero every stage counter, so a following measurement excludes warm-up and model load.
pub fn reset() {
    for counter in STAGE_NANOS.iter().chain(STAGE_ENTRIES.iter()) {
        counter.store(0, Ordering::Relaxed);
    }
}

/// Execution and resource counters for decode stages per token (`L80.D.10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodeStageProfile {
    /// Number of command buffer execution fences or synchronisation waits.
    pub fences: usize,
    /// Number of device-to-host readbacks performed.
    pub readbacks: usize,
    /// Number of device memory allocations performed during decode.
    pub device_allocs: usize,
    /// Number of host heap allocations performed during decode.
    pub host_allocs: usize,
}

impl DecodeStageProfile {
    /// Construct a new stage profile with explicit counters.
    #[must_use]
    pub const fn new(
        fences: usize,
        readbacks: usize,
        device_allocs: usize,
        host_allocs: usize,
    ) -> Self {
        Self {
            fences,
            readbacks,
            device_allocs,
            host_allocs,
        }
    }

    /// Number of GPU fences / synchronization waits per token.
    #[must_use]
    pub const fn fences_per_token(&self) -> usize {
        self.fences
    }

    /// Number of device-to-host readbacks per token.
    #[must_use]
    pub const fn readbacks_per_token(&self) -> usize {
        self.readbacks
    }

    /// Number of device memory allocations per token.
    #[must_use]
    pub const fn device_allocs_per_token(&self) -> usize {
        self.device_allocs
    }

    /// Number of host heap allocations per token.
    #[must_use]
    pub const fn host_allocs_per_token(&self) -> usize {
        self.host_allocs
    }
}

#[cfg(test)]
mod tests {
    use super::{DecodeStage, Duration, record, reset, snapshot};

    #[test]
    fn stage_indices_are_dense_and_unique() {
        for (expected, stage) in DecodeStage::ALL.iter().enumerate() {
            assert_eq!(
                stage.as_index(),
                expected,
                "{} must occupy index {expected} for the counter arrays to be addressable",
                stage.as_str()
            );
        }
    }

    #[test]
    fn recorded_intervals_land_in_their_own_stage() {
        reset();
        record(DecodeStage::AwaitRoutingReadback, Duration::from_millis(7));
        record(DecodeStage::AwaitRoutingReadback, Duration::from_millis(3));
        record(DecodeStage::ResolveResidency, Duration::from_millis(1));

        let snap = snapshot();
        let totals = snap.totals();
        let routing = totals
            .get(DecodeStage::AwaitRoutingReadback.as_index())
            .copied()
            .expect("every stage has a slot in the snapshot");
        let residency = totals
            .get(DecodeStage::ResolveResidency.as_index())
            .copied()
            .expect("every stage has a slot in the snapshot");

        assert_eq!(routing.elapsed, Duration::from_millis(10));
        assert_eq!(routing.entries, 2);
        assert_eq!(residency.elapsed, Duration::from_millis(1));
        assert_eq!(residency.entries, 1);
        assert_eq!(snap.total(), Duration::from_millis(11));
        reset();
    }
}
