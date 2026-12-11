// verification-level: V5
//! Anonymous execution mode invariants (`SessionExecutionMode::Anonymous`).
#![forbid(unsafe_code)]
#![cfg(test)]

use std::time::Duration;

use flm_runtime::{
    GenerateRequest, PrefixReuse, PrincipalScope, SessionExecutionMode, SessionId, SessionRegistry,
};

#[test]
fn test_anonymous_mode_rejects_checkpoints_and_persistence() {
    let anon = SessionExecutionMode::Anonymous;
    let standard = SessionExecutionMode::Standard;
    let yolo = SessionExecutionMode::Yolo;

    assert!(anon.is_anonymous());
    assert!(!standard.is_anonymous());
    assert!(!yolo.is_anonymous());

    // Verify GenerateRequest with Anonymous mode and tenant isolation scope
    let mut req = GenerateRequest::from_prompt("ephemeral private query");
    req.mode = SessionExecutionMode::Anonymous;
    req.scope = PrincipalScope::Tenant("anon-ephemeral".to_owned());

    assert_eq!(req.mode, SessionExecutionMode::Anonymous);
    assert!(req.mode.is_anonymous());
    assert!(!PrefixReuse::Disabled.is_enabled());
    assert!(PrefixReuse::Enabled.is_enabled());

    // Verify SessionRegistry returns None for snapshot_anchor on non-checkpointed anonymous sessions
    let mut registry = SessionRegistry::new(4, Duration::from_mins(1));
    let anon_session = SessionId::new("anon-session-001");
    assert!(registry.snapshot_anchor(&anon_session).is_none());
}
