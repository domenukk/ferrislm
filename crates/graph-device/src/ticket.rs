//! Monotonic ticket generation and types for tracking in-flight graph execution.

use core::{
    fmt,
    num::NonZeroU64,
    sync::atomic::{AtomicU64, Ordering},
};

/// Strongly typed ticket identifying a unique graph submission.
///
/// Wraps a [`NonZeroU64`] to make zero an unrepresentable state (Golden Rule 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Ticket(NonZeroU64);

impl Ticket {
    /// Minimum valid ticket value.
    pub const MIN: Self = Self(NonZeroU64::MIN);

    /// Creates a new ticket from a [`NonZeroU64`].
    #[must_use]
    pub const fn new(val: NonZeroU64) -> Self {
        Self(val)
    }

    /// Returns the inner [`NonZeroU64`].
    #[must_use]
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }

    /// Returns the underlying `u64` numeric value.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        self.0.get()
    }

    /// Constructs a ticket from a raw `u64`, returning `None` if `raw == 0`.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Alias for [`Self::from_raw`].
    #[must_use]
    pub const fn from_u64(raw: u64) -> Option<Self> {
        Self::from_raw(raw)
    }
}

impl fmt::Display for Ticket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Ticket({})", self.0.get())
    }
}

impl From<NonZeroU64> for Ticket {
    fn from(val: NonZeroU64) -> Self {
        Self(val)
    }
}

impl From<Ticket> for NonZeroU64 {
    fn from(ticket: Ticket) -> Self {
        ticket.0
    }
}

/// Thread-safe monotonic generator for unique [`Ticket`] instances.
pub struct TicketAllocator {
    next_id: AtomicU64,
}

impl TicketAllocator {
    /// Minimum initial ticket value.
    pub const INITIAL_TICKET_VALUE: u64 = 1;

    /// Creates a new ticket allocator starting at 1.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            next_id: AtomicU64::new(Self::INITIAL_TICKET_VALUE),
        }
    }

    /// Creates a new ticket allocator starting at the provided initial value.
    #[must_use]
    pub const fn with_start(start: NonZeroU64) -> Self {
        Self {
            next_id: AtomicU64::new(start.get()),
        }
    }

    /// Allocates and returns the next monotonic [`Ticket`].
    #[must_use]
    pub fn next_ticket(&self) -> Ticket {
        let raw = self.next_id.fetch_add(1, Ordering::Relaxed);
        let nz = if let Some(val) = NonZeroU64::new(raw) {
            val
        } else {
            // Handle rollover beyond u64::MAX back to 1
            self.next_id.store(2, Ordering::Relaxed);
            NonZeroU64::MIN
        };
        Ticket(nz)
    }

    /// Returns the current raw next ticket value without advancing.
    #[must_use]
    pub fn peek_raw(&self) -> u64 {
        self.next_id.load(Ordering::Relaxed)
    }
}

impl Default for TicketAllocator {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for TicketAllocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TicketAllocator")
            .field("next_id", &self.next_id.load(Ordering::Relaxed))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticket_creation_and_accessors() {
        let nz = NonZeroU64::new(42).unwrap();
        let ticket = Ticket::new(nz);
        assert_eq!(ticket.get(), nz);
        assert_eq!(ticket.as_u64(), 42);
        assert_eq!(Ticket::from_raw(42), Some(ticket));
        assert_eq!(Ticket::from_u64(42), Some(ticket));
        assert_eq!(Ticket::from_raw(0), None);
        assert_eq!(Ticket::from_u64(0), None);
    }

    #[test]
    fn ticket_display_and_conversions() {
        let nz = NonZeroU64::new(100).unwrap();
        let ticket: Ticket = nz.into();
        assert_eq!(ticket.to_string(), "Ticket(100)");
        let back_nz: NonZeroU64 = ticket.into();
        assert_eq!(back_nz.get(), 100);
    }

    #[test]
    fn allocator_is_monotonic() {
        let alloc = TicketAllocator::new();
        let t1 = alloc.next_ticket();
        let t2 = alloc.next_ticket();
        let t3 = alloc.next_ticket();

        assert_eq!(t1.as_u64(), 1);
        assert_eq!(t2.as_u64(), 2);
        assert_eq!(t3.as_u64(), 3);
        assert!(t1 < t2);
        assert!(t2 < t3);
        assert_eq!(alloc.peek_raw(), 4);
    }

    #[test]
    fn allocator_with_custom_start() {
        let start = NonZeroU64::new(1000).unwrap();
        let alloc = TicketAllocator::with_start(start);
        assert_eq!(alloc.next_ticket().as_u64(), 1000);
        assert_eq!(alloc.next_ticket().as_u64(), 1001);
    }

    #[test]
    fn allocator_default_and_debug() {
        let alloc = TicketAllocator::default();
        assert_eq!(alloc.peek_raw(), 1);
        let debug_str = format!("{alloc:?}");
        assert!(debug_str.contains("TicketAllocator"));
        assert!(debug_str.contains("next_id: 1"));
    }
}
