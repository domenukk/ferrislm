// verification-level: V5
//! Integration tests verifying `EMPTY_ADAPTER_SET_DIGEST` emission on `AdapterIdentity::None`
//! in `compute_request_config_fingerprint` (enabling `aLoRA` base-weight prefix block reuse) and
//! end-to-end `LocalBackend::start_speculative_prefill` -> `translate_agent_generate_request`
//! prefix-cache hit under tenant `PrincipalScope` isolation.
#![forbid(unsafe_code)]
#![cfg(test)]

use flm_runtime::{
    LocalBackend, PrincipalScope, Runtime, RuntimeOptions, Scheduling, SessionId,
    StateTieringConfig, TokenEvent,
    prefix_cache::{AdapterIdentity, EMPTY_ADAPTER_SET_DIGEST},
    worker::staged_tools::compute_request_config_fingerprint,
};
use flm_testkit::tiny_model::TinyModelSpec;

#[test]
fn test_compute_request_config_fingerprint_emits_empty_digest_for_none_adapter() {
    let none_fp = compute_request_config_fingerprint(AdapterIdentity::None);
    assert_eq!(
        none_fp.adapter_digest(),
        EMPTY_ADAPTER_SET_DIGEST,
        "AdapterIdentity::None must carry EMPTY_ADAPTER_SET_DIGEST so aLoRA pre-invocation base blocks reuse"
    );
    assert!(!none_fp.has_active_adapter());

    let active_id = AdapterIdentity::from_adapter_bytes(b"alora-post-invocation-v1");
    let active_fp = compute_request_config_fingerprint(active_id);
    assert!(active_fp.has_active_adapter());
    assert_eq!(active_fp.adapter_digest(), active_id.digest());
    assert_ne!(active_fp.adapter_digest(), EMPTY_ADAPTER_SET_DIGEST);
}

#[tokio::test]
async fn test_start_speculative_prefill_hits_on_translate_agent_generate_request_with_tenant_scope()
{
    let spill_dir = tempfile::tempdir().expect("tempdir");
    let options = RuntimeOptions {
        scheduling: Scheduling::Exclusive,
        state_tiering: StateTieringConfig {
            spill_dir: Some(spill_dir.path().to_path_buf()),
            ..StateTieringConfig::default()
        },
        ..RuntimeOptions::default()
    };
    let spec = TinyModelSpec {
        num_layers: 1,
        num_experts: 2,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let runtime =
        Runtime::with_dummy_engine(&spec.config_json_string(), options).expect("dummy runtime");
    let backend = LocalBackend::new(runtime)
        .with_scope(PrincipalScope::Tenant("tenant-speculative".to_owned()));

    let session_id = SessionId::new("speculative-composer-session");
    let stable_prefix: Vec<u32> = (10..26_u32).collect();

    // 1. Run speculative prefill while user is typing in composer.
    let mut spec_handle = backend
        .start_speculative_prefill(&session_id, stable_prefix.clone())
        .expect("submit speculative prefill")
        .expect("speculative handle");
    while let Some(ev) = spec_handle.recv().await {
        if matches!(ev, TokenEvent::Done { .. } | TokenEvent::Finished { .. }) {
            break;
        }
    }

    // 2. Submit turn via translate_agent_generate_request extending stable_prefix by 4 new tokens.
    let mut extended_tokens = stable_prefix.clone();
    extended_tokens.extend_from_slice(&[30, 31, 32, 33]);

    let agent_req = flm_agent::GenerateRequest {
        session_id: Some(flm_agent::SessionId::new(session_id.as_str())),
        partial_token_ids: Some(extended_tokens),
        max_tokens: Some(flm_agent::TokenCount::new(2)),
        temperature: 0.0,
        ..flm_agent::GenerateRequest::default()
    };

    let translated = backend.translate_agent_generate_request(agent_req);
    assert_eq!(
        translated.scope,
        PrincipalScope::Tenant("tenant-speculative".to_owned())
    );

    let mut turn_handle = backend.submit(translated).expect("submit translated turn");
    let mut observed_cached_tokens = 0_u32;
    while let Some(ev) = turn_handle.recv().await {
        match ev {
            TokenEvent::PrefillStarted { cached_tokens, .. } => {
                observed_cached_tokens = observed_cached_tokens.max(cached_tokens);
            }
            TokenEvent::TtftBreakdown { breakdown } => {
                observed_cached_tokens = observed_cached_tokens.max(breakdown.reused_tokens);
            }
            TokenEvent::Done { .. } | TokenEvent::Finished { .. } => break,
            _ => {}
        }
    }

    let expected_prefix_u32 = u32::try_from(stable_prefix.len()).expect("prefix len u32");
    assert_eq!(
        observed_cached_tokens, expected_prefix_u32,
        "translate_agent_generate_request must hit speculative prefill prefix under matching tenant scope & ConfigFingerprint"
    );
}
