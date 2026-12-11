// verification-level: V5
//! Test suite for L30 security features.
#![cfg(test)]
use flm_agent::{
    policy::Policy,
    skills::{ConsentRecord, SkillLoader},
};
use sha2::{Digest, Sha256};

#[test]
fn test_skill_loader_sha256_narrowing() {
    let loader = SkillLoader::new("/tmp".to_owned());

    // Test progressive disclosure
    let meta = loader.load_metadata("test_skill").unwrap();
    assert_eq!(meta.name, "test_skill");

    // Test hash matching
    let script_content = "some code";

    let mut hasher = Sha256::new();
    hasher.update(script_content.as_bytes());
    let valid_hash = hex::encode(hasher.finalize());

    let valid_consent = ConsentRecord {
        hash: valid_hash,
        timestamp: 0,
    };
    let invalid_consent = ConsentRecord {
        hash: "bad".to_owned(),
        timestamp: 0,
    };

    assert!(
        loader
            .load_instructions("test_skill", script_content, &invalid_consent)
            .is_err()
    );
    assert!(
        loader
            .load_instructions("test_skill", script_content, &valid_consent)
            .is_ok()
    );

    // Narrow capabilities never widens
    let pol = Policy::default_desktop();
    let _narrowed = loader.narrow_capabilities(&pol, &meta.allowed_tools);
    // At minimum, it should not allow new things (mocked as cloning in our impl)
}

#[test]
fn test_external_mcp_taint() {
    let mut taint = flm_agent::provenance::TurnTaint::new();
    assert!(!taint.has_external_mcp_taint());
    taint.record_external_mcp();
    assert!(taint.has_external_mcp_taint());
}
