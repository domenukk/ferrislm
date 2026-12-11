// verification-level: V5
//!
//!
//! test
//! Multi-tenancy isolation, resource quotas, and chunked prefill tests (`docs/design/serve.md` §16.9, TODO L25.6–L25.9).
#![cfg(test)]

use std::time::Duration;

use flm_engine::SessionState;
use flm_model::ModelConfig;
use flm_runtime::{
    ChunkedPrefillPolicy, HardwareTier, Quota, QuotaError, SessionId, TenantId, TenantRegistry,
    TenantScope, derive_max_sessions, session_memory_requirement_bytes,
};

fn test_config() -> Result<ModelConfig, flm_common::Error> {
    let spec = flm_testkit::TinyModelSpec::default();
    ModelConfig::from_json_str(&spec.config_json_string())
        .map_err(|e| flm_common::Error::Config(e.to_string()))
}

#[test]
fn test_tenant_cannot_resolve_foreign_session() -> Result<(), Box<dyn std::error::Error>> {
    let registry = TenantRegistry::new();
    let tenant_a = TenantId::from_api_key("key-tenant-alpha-secret");
    let tenant_b = TenantId::from_api_key("key-tenant-bravo-secret");

    assert_ne!(
        tenant_a, tenant_b,
        "Different API keys must yield distinct TenantIds"
    );

    let scope_a = registry.get_or_create(tenant_a, Quota::default());
    let scope_b = registry.get_or_create(tenant_b, Quota::default());

    let session_a = SessionId::new("sess-a-12345");
    let session_b = SessionId::new("sess-b-67890");
    let cfg = test_config()?;

    scope_a.with_sessions(|s| {
        s.insert_or_update(&session_a, SessionState::from_config(&cfg), vec![0.0; 10]);
    });

    scope_b.with_sessions(|s| {
        s.insert_or_update(&session_b, SessionState::from_config(&cfg), vec![0.0; 10]);
    });

    // Cross-tenant lookup returns false (404 semantics, unrepresentable cross-tenant access)
    assert!(
        scope_a.has_session(&session_a),
        "Tenant A must resolve its own session"
    );
    assert!(
        !scope_a.has_session(&session_b),
        "Tenant A must not resolve Tenant B's session (404 not 403)"
    );
    assert!(
        scope_b.has_session(&session_b),
        "Tenant B must resolve its own session"
    );
    assert!(
        !scope_b.has_session(&session_a),
        "Tenant B must not resolve Tenant A's session"
    );

    // Prefix cache scopes are distinct principals
    assert_ne!(
        scope_a.prefix_scope(),
        scope_b.prefix_scope(),
        "Prefix cache scopes must be isolated per tenant"
    );
    Ok(())
}

#[test]
fn test_chunked_prefill_bounds_time_between_tokens() {
    let policy = ChunkedPrefillPolicy::new(64, Duration::from_millis(20));
    assert_eq!(policy.prefill_chunk_tokens, 64);
    assert_eq!(policy.max_time_between_tokens, Duration::from_millis(20));

    // Interleaving permitted on Tier 1 and Tier 2 resident hardware
    assert!(
        policy.allows_interleaving(HardwareTier::Tier1Resident),
        "Tier 1 resident must allow prefill chunk interleaving"
    );
    assert!(
        policy.allows_interleaving(HardwareTier::Tier2Staged),
        "Tier 2 staged must allow prefill chunk interleaving"
    );

    // Chunk planning bounds chunk length
    let chunks = policy.plan_chunks(200);
    assert_eq!(chunks.len(), 4);
    assert_eq!(chunks[0], (0, 64));
    assert_eq!(chunks[1], (64, 128));
    assert_eq!(chunks[2], (128, 192));
    assert_eq!(chunks[3], (192, 200));

    for (start, end) in chunks {
        assert!(
            end - start <= policy.prefill_chunk_tokens,
            "Chunk size must be bounded by prefill_chunk_tokens"
        );
    }
}

#[test]
fn test_chunked_prefill_refused_when_streaming() {
    let policy = ChunkedPrefillPolicy::default();

    // Interleaving strictly refused on Tier 3 streaming MoE
    assert!(
        !policy.allows_interleaving(HardwareTier::Tier3Streaming),
        "Tier 3 streaming MoE must refuse decode interleaving during chunked prefill"
    );
}

#[test]
fn test_expert_bytes_quota_throttles_only_offender() {
    let tenant_offender_id = TenantId::new_random();
    let tenant_normal_id = TenantId::new_random();

    let quota = Quota {
        max_concurrent_sessions: Some(8),
        max_context_tokens: Some(4096),
        max_expert_bytes_per_minute: Some(2000),
        max_expert_bytes_per_request: Some(1000),
    };

    let scope_offender =
        TenantScope::new(tenant_offender_id, quota.clone(), 8, Duration::from_mins(1));
    let scope_normal = TenantScope::new(tenant_normal_id, quota, 8, Duration::from_mins(1));

    // Normal tenant submits reasonable requests
    assert!(scope_normal.check_expert_bytes_quota(300).is_ok());
    scope_normal.record_expert_bytes(300);
    assert!(scope_normal.check_expert_bytes_quota(300).is_ok());
    scope_normal.record_expert_bytes(300);

    // Offender submits single request exceeding per-request limit
    let single_violation = scope_offender.check_expert_bytes_quota(1500);
    assert!(
        matches!(
            single_violation,
            Err(QuotaError::ExpertThrashThrottled {
                used: 1500,
                limit: 1000
            })
        ),
        "Per-request expert thrash limit must throttle"
    );

    // Offender accumulates bytes until minute budget is exceeded
    assert!(scope_offender.check_expert_bytes_quota(800).is_ok());
    scope_offender.record_expert_bytes(800);
    assert!(scope_offender.check_expert_bytes_quota(800).is_ok());
    scope_offender.record_expert_bytes(800);

    let minute_violation = scope_offender.check_expert_bytes_quota(600);
    assert!(
        matches!(
            minute_violation,
            Err(QuotaError::ExpertThrashThrottled {
                used: 2200,
                limit: 2000
            })
        ),
        "Per-minute expert thrash limit must throttle"
    );

    // Verify stats isolation: offender was throttled twice, normal tenant zero times
    let offender_stats = scope_offender.stats();
    assert_eq!(offender_stats.throttled_requests, 2);
    assert_eq!(offender_stats.expert_bytes_read, 1600);

    let normal_stats = scope_normal.stats();
    assert_eq!(normal_stats.throttled_requests, 0);
    assert_eq!(normal_stats.expert_bytes_read, 600);

    // Normal tenant can still proceed with subsequent requests
    assert!(scope_normal.check_expert_bytes_quota(400).is_ok());
}

#[test]
fn test_max_sessions_derives_from_memory_budget() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = test_config()?;
    // 0 tokens requires ~21.3 MB base memory
    let base_bytes = session_memory_requirement_bytes(0);
    assert!(
        base_bytes >= 20 * 1024 * 1024,
        "Base per-session requirement >= 20 MB"
    );

    // 4096 tokens requires ~78.7 MB total memory
    let full_bytes = session_memory_requirement_bytes(4096);
    assert!(
        full_bytes > base_bytes,
        "Context tokens increase session memory"
    );
    assert!(
        full_bytes >= 70 * 1024 * 1024,
        "4k context session >= 70 MB"
    );

    // Deriving max_sessions from 500 MB budget at 4096 tokens
    let budget_500m = 500 * 1024 * 1024;
    let max_sess = derive_max_sessions(budget_500m, 4096);
    let expected_500m = usize::try_from(budget_500m.div_euclid(full_bytes))?;
    assert_eq!(max_sess, expected_500m);

    // Deriving max_sessions from 256 MB budget at 0 tokens
    let budget_256m = 256 * 1024 * 1024;
    let max_sess_base = derive_max_sessions(budget_256m, 0);
    let expected_256m = usize::try_from(budget_256m.div_euclid(base_bytes))?;
    assert_eq!(max_sess_base, expected_256m);

    // Registry admission refuses before allocation fails
    let quota = Quota {
        max_concurrent_sessions: Some(2),
        max_context_tokens: Some(4096),
        max_expert_bytes_per_minute: None,
        max_expert_bytes_per_request: None,
    };
    let scope = TenantScope::new(TenantId::new_random(), quota, 2, Duration::from_mins(1));

    assert!(scope.check_session_admission().is_ok());
    scope.with_sessions(|s| {
        s.insert_or_update(
            &SessionId::new("s1"),
            SessionState::from_config(&cfg),
            vec![0.0],
        );
    });

    assert!(scope.check_session_admission().is_ok());
    scope.with_sessions(|s| {
        s.insert_or_update(
            &SessionId::new("s2"),
            SessionState::from_config(&cfg),
            vec![0.0],
        );
    });

    // Third session admission is refused
    let third_admission = scope.check_session_admission();
    assert!(
        matches!(
            third_admission,
            Err(QuotaError::ConcurrentSessionsExceeded { active: 2, max: 2 })
        ),
        "Admission must be refused when max sessions is reached"
    );
    assert_eq!(scope.stats().throttled_requests, 1);
    Ok(())
}
