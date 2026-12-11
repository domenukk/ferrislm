// verification-level: V5
//! `L82.B` — Per-Conversation Adapter Scope with a `[session].default_adapter` Seed
//! (`crates/flm-chat/src/session_state.rs`, `crates/flm-config/src/session.rs`,
//! `crates/flm-ffi/src/api/session.rs`).
//!
//! Verifies:
//! 1. New conversations seed their active `AdapterIdentity` from `[session].default_adapter`
//!    (`flm_config::SessionConfig::default_adapter`), and two concurrent conversations can hold
//!    different active adapters simultaneously.
//! 2. Switching one conversation's active adapter invalidates ONLY that conversation's cached
//!    prefix (`ConversationPrefixLease`), leaving the other conversation's cached prefix intact.
//! 3. Reloading/resuming a conversation from the store restores the `AdapterIdentity` it was
//!    recorded with rather than overwriting it with a changed `[session].default_adapter`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, GenerationHandle,
    InferenceBackend, NextEventFuture, TokenCount, TokenEvent,
};
use flm_chat::{
    ChatApp, ChatConfig, PresetId,
    session_state::{AdapterIdentity, ConversationPrefixLease},
};
use flm_config::FlmConfig;

#[derive(Debug)]
struct AdapterScopeTestBackend {
    caps: BackendCaps,
}

impl AdapterScopeTestBackend {
    fn new() -> Self {
        Self {
            caps: BackendCaps {
                supports_tools: false,
                supports_reasoning: false,
                max_context_length: TokenCount::new(8_192),
                execution_path: ExecutionPath::Mock,
            },
        }
    }
}

#[derive(Debug)]
struct EmptyStreamHandle;

impl GenerationHandle for EmptyStreamHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        Box::pin(async move { Some(TokenEvent::Finish) })
    }

    fn abort(&mut self) {}
}

impl InferenceBackend for AdapterScopeTestBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn generate(&self, _req: GenerateRequest) -> GenerateFuture<'_> {
        let handle: Box<dyn GenerationHandle> = Box::new(EmptyStreamHandle);
        Box::pin(async move { Ok(handle) })
    }
}

#[test]
fn test_config_session_default_adapter_toml_parsing() {
    let toml_src = r#"
[session]
autoresume = "continue_output"
default_adapter = "lora-default-seed"
"#;
    let parsed: FlmConfig = toml::from_str(toml_src).expect("parse FlmConfig with default_adapter");
    assert_eq!(
        parsed.session.default_adapter,
        Some(AdapterIdentity::new("lora-default-seed"))
    );

    let alias_src = r#"
[session]
adapter = "lora-alias-seed"
"#;
    let parsed_alias: FlmConfig =
        toml::from_str(alias_src).expect("parse FlmConfig with [session].adapter alias");
    assert_eq!(
        parsed_alias.session.default_adapter,
        Some(AdapterIdentity::new("lora-alias-seed"))
    );
}

#[tokio::test]
async fn test_concurrent_conversations_hold_distinct_adapters_and_isolated_prefix_caches() {
    let dir = tempfile::tempdir().expect("create tempdir");

    // 1. Open ChatApp with `[session].default_adapter = "lora-default-seed"`
    let (conv_a, conv_b, lease_b_before_reload) = {
        let mut cfg = ChatConfig::new(dir.path().to_path_buf());
        cfg.auto_title = false;
        cfg.agent_config.session.default_adapter = Some(AdapterIdentity::new("lora-default-seed"));

        let app = ChatApp::open(cfg, Arc::new(AdapterScopeTestBackend::new()))
            .await
            .expect("open ChatApp");

        let conv_a = app
            .create(PresetId::assistant())
            .await
            .expect("create conv_a");
        let conv_b = app
            .create(PresetId::assistant())
            .await
            .expect("create conv_b");

        // Both new conversations initially seed from `[session].default_adapter`
        let seeded_a = app
            .get_conversation_adapter(&conv_a)
            .await
            .expect("get seeded adapter A");
        let seeded_b = app
            .get_conversation_adapter(&conv_b)
            .await
            .expect("get seeded adapter B");
        assert_eq!(seeded_a, Some(AdapterIdentity::new("lora-default-seed")));
        assert_eq!(seeded_b, Some(AdapterIdentity::new("lora-default-seed")));

        // Assign distinct adapters to conv_a and conv_b and populate cached prefix tokens on both
        let adapter_rust_v1 = AdapterIdentity::with_digest_and_scale(
            "lora-rust-v1",
            "1111111111111111111111111111111111111111111111111111111111111111",
            1_000,
        );
        let adapter_sql_v1 = AdapterIdentity::with_digest_and_scale(
            "lora-sql-v1",
            "2222222222222222222222222222222222222222222222222222222222222222",
            1_000,
        );

        let switched_a = app
            .set_conversation_adapter(&conv_a, Some(adapter_rust_v1.clone()))
            .await
            .expect("set conv_a adapter");
        assert_eq!(switched_a.conversation_id, conv_a);
        assert_eq!(switched_a.adapter, Some(adapter_rust_v1.clone()));

        let switched_b = app
            .set_conversation_adapter(&conv_b, Some(adapter_sql_v1.clone()))
            .await
            .expect("set conv_b adapter");
        assert_eq!(switched_b.conversation_id, conv_b);
        assert_eq!(switched_b.adapter, Some(adapter_sql_v1.clone()));

        // Assert two concurrent conversations hold different active adapters simultaneously
        let active_a = app
            .get_conversation_adapter(&conv_a)
            .await
            .expect("active adapter A");
        let active_b = app
            .get_conversation_adapter(&conv_b)
            .await
            .expect("active adapter B");
        assert_eq!(active_a, Some(adapter_rust_v1));
        assert_eq!(active_b, Some(adapter_sql_v1.clone()));
        assert_ne!(active_a, active_b);

        // Record cached prefix tokens for both conversations
        let rust_lease_initial = app
            .record_conversation_prefix_cache(&conv_a, 512)
            .await
            .expect("record prefix cache A");
        let sql_lease_initial = app
            .record_conversation_prefix_cache(&conv_b, 768)
            .await
            .expect("record prefix cache B");
        assert_eq!(rust_lease_initial.cached_tokens, 512);
        assert_eq!(sql_lease_initial.cached_tokens, 768);
        assert_ne!(
            rust_lease_initial.prefix_digest,
            sql_lease_initial.prefix_digest
        );

        // 2. Switch conv_a's adapter -> must invalidate ONLY conv_a's cached prefix, NOT conv_b's!
        let adapter_rust_v2 = AdapterIdentity::with_digest_and_scale(
            "lora-rust-v2",
            "3333333333333333333333333333333333333333333333333333333333333333",
            1_000,
        );
        let lease_a_after_switch = app
            .set_conversation_adapter(&conv_a, Some(adapter_rust_v2.clone()))
            .await
            .expect("switch conv_a to lora-rust-v2");
        assert_eq!(
            lease_a_after_switch.cached_tokens, 0,
            "Switching conv_a's adapter must invalidate conv_a's cached prefix tokens"
        );
        assert!(
            lease_a_after_switch.generation > rust_lease_initial.generation,
            "Switching conv_a's adapter must increment conv_a's prefix generation"
        );
        assert_ne!(
            lease_a_after_switch.prefix_digest,
            rust_lease_initial.prefix_digest
        );

        let lease_b_after_a_switch: ConversationPrefixLease = app
            .get_conversation_prefix_lease(&conv_b)
            .await
            .expect("get conv_b prefix lease")
            .expect("conv_b prefix lease must exist");
        assert_eq!(
            lease_b_after_a_switch, sql_lease_initial,
            "Switching conv_a's adapter must NOT invalidate conv_b's cached prefix"
        );
        assert_eq!(lease_b_after_a_switch.cached_tokens, 768);
        assert_eq!(lease_b_after_a_switch.adapter, Some(adapter_sql_v1));

        (conv_a, conv_b, lease_b_after_a_switch)
    };

    // 3. Reopen ChatApp from the store with a DIFFERENT `[session].default_adapter` ("lora-new-global-default")
    //    and verify that reloaded conversations (`conv_a`, `conv_b`) resume under the adapters they were
    //    recorded with rather than under the new config default, while a new conversation (`conv_c`)
    //    seeds from the new config default.
    let mut cfg_reloaded = ChatConfig::new(dir.path().to_path_buf());
    cfg_reloaded.auto_title = false;
    cfg_reloaded.agent_config.session.default_adapter =
        Some(AdapterIdentity::new("lora-new-global-default"));

    let app_reloaded = ChatApp::open(cfg_reloaded, Arc::new(AdapterScopeTestBackend::new()))
        .await
        .expect("reopen ChatApp from store");

    let restored_a = app_reloaded
        .get_conversation_adapter(&conv_a)
        .await
        .expect("restore conv_a adapter")
        .expect("conv_a must have an adapter");
    assert_eq!(restored_a.as_str(), "lora-rust-v2");

    let restored_b = app_reloaded
        .get_conversation_adapter(&conv_b)
        .await
        .expect("restore conv_b adapter")
        .expect("conv_b must have an adapter");
    assert_eq!(restored_b.as_str(), "lora-sql-v1");

    let restored_lease_b = app_reloaded
        .get_conversation_prefix_lease(&conv_b)
        .await
        .expect("restore conv_b prefix lease")
        .expect("conv_b prefix lease must survive reload");
    assert_eq!(restored_lease_b, lease_b_before_reload);

    // Brand-new conversation conv_c created under the new config seeds with "lora-new-global-default"
    let conv_c = app_reloaded
        .create(PresetId::assistant())
        .await
        .expect("create conv_c");
    let seeded_c = app_reloaded
        .get_conversation_adapter(&conv_c)
        .await
        .expect("get conv_c adapter");
    assert_eq!(
        seeded_c,
        Some(AdapterIdentity::new("lora-new-global-default"))
    );
}
