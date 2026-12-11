// verification-level: V5
//! Acceptance tests for L83.F.1 in `flm-runtime`: `SessionId` implements `SessionPinScope`
//!
//! and multi-session runtime state shares `Arc<RwLock<ResidencyManager>>` and `Arc<IoPool>`
//! without cross-session slot eviction.
#![cfg(test)]

use std::sync::{Arc, RwLock};

use flm_common::{ExpertId, LayerIdx};
use flm_runtime::SessionId;
use flm_stream::{ResidencyManager, SessionPinScope, SlotId, StreamError};

#[test]
fn test_runtime_session_id_pin_scope_isolation_in_shared_residency()
-> Result<(), Box<dyn std::error::Error>> {
    let s1 = SessionId::new("session_1");
    let s2 = SessionId::new("session_2");
    assert_ne!(s1.session_pin_key(), 0);
    assert_ne!(s2.session_pin_key(), 0);
    assert_ne!(s1.session_pin_key(), s2.session_pin_key());

    let shared_residency = Arc::new(RwLock::new(ResidencyManager::new(2)));
    {
        let mut mgr = shared_residency
            .write()
            .map_err(|err| format!("shared residency lock poisoned: {err}"))?;
        mgr.mark_resident(LayerIdx::new(1), ExpertId::new(3), SlotId::new(0));
        mgr.mark_resident(LayerIdx::new(1), ExpertId::new(7), SlotId::new(1));

        // Session 1 pins (layer 1, expert 3) in Slot 0; Session 2 pins (layer 1, expert 7) in Slot 1.
        mgr.pin_for_session(&s1, LayerIdx::new(1), ExpertId::new(3));
        mgr.pin_for_session(&s2, LayerIdx::new(1), ExpertId::new(7));

        // Both slots are pinned; eviction must fail with AllSlotsPinned.
        assert!(matches!(
            mgr.evict(),
            Err(StreamError::AllSlotsPinned { slots: 2 })
        ));

        // Session 2 finishes its layer step and clears its pins.
        // Slot 0 (pinned by Session 1) MUST remain protected from eviction.
        mgr.clear_pins_for_session(&s2);
        assert!(mgr.is_pinned_by_session(&s1, LayerIdx::new(1), ExpertId::new(3)));
        assert!(!mgr.is_pinned_by_session(&s2, LayerIdx::new(1), ExpertId::new(7)));

        let victim = mgr.evict()?;
        drop(mgr);
        assert_eq!(
            victim,
            SlotId::new(1),
            "Eviction must choose Session 2's unpinned Slot 1 and preserve Session 1's pinned Slot 0"
        );
    }

    Ok(())
}
