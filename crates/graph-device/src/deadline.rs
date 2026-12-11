//! Execution deadlines and timeout tracking for asynchronous coprocessor requests.

use std::time::{Duration, Instant};

/// Status of a [`Deadline`] at a specific moment in time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadlineStatus {
    /// The deadline is still in the future.
    Active {
        /// Time remaining before deadline expiration.
        remaining: Duration,
    },
    /// The deadline has passed.
    Expired {
        /// Time elapsed since the deadline passed.
        overdue: Duration,
    },
}

impl DeadlineStatus {
    /// Returns `true` if the status is [`DeadlineStatus::Active`].
    #[must_use]
    pub const fn is_active(&self) -> bool {
        matches!(self, Self::Active { .. })
    }

    /// Returns `true` if the status is [`DeadlineStatus::Expired`].
    #[must_use]
    pub const fn is_expired(&self) -> bool {
        matches!(self, Self::Expired { .. })
    }

    /// Returns remaining duration if active, or `None` if expired.
    #[must_use]
    pub const fn remaining(&self) -> Option<Duration> {
        match *self {
            Self::Active { remaining } => Some(remaining),
            Self::Expired { .. } => None,
        }
    }

    /// Returns overdue duration if expired, or `None` if active.
    #[must_use]
    pub const fn overdue(&self) -> Option<Duration> {
        match *self {
            Self::Active { .. } => None,
            Self::Expired { overdue } => Some(overdue),
        }
    }
}

/// Execution deadline tracking a target completion [`Instant`] and creation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Deadline {
    target: Instant,
    created_at: Instant,
}

/// Fallback duration (1 year = 8,760 hours) used when `Instant::checked_add` overflows on an extreme duration.
const FAR_FUTURE_FALLBACK: Duration = Duration::from_hours(8_760);

impl Deadline {
    /// Constructs a deadline expiring after the specified [`Duration`].
    #[must_use]
    pub fn from_duration(duration: Duration) -> Self {
        let now = Instant::now();
        let target = now
            .checked_add(duration)
            .or_else(|| now.checked_add(FAR_FUTURE_FALLBACK))
            .unwrap_or(now);
        Self {
            target,
            created_at: now,
        }
    }

    /// Constructs a deadline expiring after the specified microsecond budget.
    #[must_use]
    pub fn from_micros(micros: u64) -> Self {
        Self::from_duration(Duration::from_micros(micros))
    }

    /// Constructs a deadline expiring after the specified millisecond budget.
    #[must_use]
    pub fn from_millis(millis: u64) -> Self {
        Self::from_duration(Duration::from_millis(millis))
    }

    /// Constructs a deadline expiring after the specified second budget.
    #[must_use]
    pub fn from_secs(secs: u64) -> Self {
        Self::from_duration(Duration::from_secs(secs))
    }

    /// Constructs a deadline targeting a specific absolute [`Instant`].
    #[must_use]
    pub fn from_instant(target: Instant) -> Self {
        Self {
            target,
            created_at: Instant::now(),
        }
    }

    /// Constructs a deadline with explicit target and creation [`Instant`]s.
    #[must_use]
    pub const fn from_instant_with_created_at(target: Instant, created_at: Instant) -> Self {
        Self { target, created_at }
    }

    /// Returns `true` if the current instant is at or past the target deadline.
    #[must_use]
    pub fn has_expired(&self) -> bool {
        Instant::now() >= self.target
    }

    /// Returns the remaining duration until the deadline, or `None` if already expired.
    #[must_use]
    pub fn remaining(&self) -> Option<Duration> {
        let now = Instant::now();
        if now < self.target {
            Some(self.target.saturating_duration_since(now))
        } else {
            None
        }
    }

    /// Returns the overdue duration if expired, or `None` if still active.
    #[must_use]
    pub fn overdue(&self) -> Option<Duration> {
        let now = Instant::now();
        if now >= self.target {
            Some(now.saturating_duration_since(self.target))
        } else {
            None
        }
    }

    /// Returns the duration elapsed since this deadline was created.
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        Instant::now().saturating_duration_since(self.created_at)
    }

    /// Evaluates and returns the current [`DeadlineStatus`].
    #[must_use]
    pub fn status(&self) -> DeadlineStatus {
        let now = Instant::now();
        if now >= self.target {
            DeadlineStatus::Expired {
                overdue: now.saturating_duration_since(self.target),
            }
        } else {
            DeadlineStatus::Active {
                remaining: self.target.saturating_duration_since(now),
            }
        }
    }

    /// Returns the target [`Instant`] for this deadline.
    #[must_use]
    pub const fn target(&self) -> Instant {
        self.target
    }

    /// Returns the target [`Instant`] (alias for [`Self::target`]).
    #[must_use]
    pub const fn instant(&self) -> Instant {
        self.target
    }

    /// Returns the creation [`Instant`].
    #[must_use]
    pub const fn created_at(&self) -> Instant {
        self.created_at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_deadline_properties() {
        let dl = Deadline::from_secs(10);
        assert!(!dl.has_expired());
        assert!(dl.remaining().is_some());
        assert_eq!(dl.overdue(), None);
        assert!(dl.status().is_active());
        assert!(!dl.status().is_expired());
        assert!(dl.status().remaining().is_some());
        assert_eq!(dl.status().overdue(), None);
        assert_eq!(dl.instant(), dl.target());
    }

    #[test]
    fn budget_constructors() {
        let dl_micros = Deadline::from_micros(500_000);
        let dl_millis = Deadline::from_millis(500);
        assert!(!dl_micros.has_expired());
        assert!(!dl_millis.has_expired());
    }

    #[test]
    fn expired_deadline_properties() {
        let now = Instant::now();
        let past = now.checked_sub(Duration::from_millis(50)).unwrap();
        let dl = Deadline::from_instant_with_created_at(past, past);

        assert!(dl.has_expired());
        assert_eq!(dl.remaining(), None);
        assert!(dl.overdue().is_some());
        assert!(dl.status().is_expired());
        assert!(!dl.status().is_active());
        assert_eq!(dl.status().remaining(), None);
        assert!(dl.status().overdue().is_some());
        assert!(dl.elapsed() >= Duration::from_millis(50));
    }

    #[test]
    fn large_duration_does_not_expire_immediately() {
        let dl = Deadline::from_duration(Duration::MAX);
        assert!(!dl.has_expired());
        assert!(dl.remaining().is_some());
        assert!(dl.status().is_active());
    }
}
