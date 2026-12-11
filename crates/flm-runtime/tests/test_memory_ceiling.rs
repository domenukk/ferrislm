// verification-level: V5
//! test
#![forbid(unsafe_code)]
#![cfg(test)]

use std::time::Duration;

use flm_common::constants::HARD_CEILING_BYTES;
use flm_runtime::session::SessionRegistry;

#[test]
fn test_memory_ceiling_vulkan() {
    let registry =
        SessionRegistry::new_with_memory_budget(HARD_CEILING_BYTES, 1024, Duration::from_mins(1));
    let budget_info = registry.max_sessions();
    assert!(budget_info > 0);
}
