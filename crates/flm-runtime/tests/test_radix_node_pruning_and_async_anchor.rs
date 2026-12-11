// verification-level: V5
//! Integration tests for `L85.B.1` & `L85.B.2`:
//!
//! 1. `LocalBackend::snapshot_anchor` inside `tokio::test` without panicking (`blocking_send` fix + lock release).
//! 2. `RadixKvCache::evict_lru_leaves` pruning unreferenced `HybridPrefixNode` buffers (`nodes_len`, `edges_len`).
//! 3. Cold spill files removed on anchor eviction (`handle_anchor_eviction` / `add_anchor`).
//! 4. `AdapterHotSwapManager::load_adapter` tensor weight retention + truncated safetensors rejection + `LocalBackend::generate` field forwarding.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use flm_agent::InferenceBackend as AgentInferenceBackend;
use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    AnchorSnapshot, ConfigFingerprint, GenerateRequest, LocalBackend, PrincipalScope, Runtime,
    RuntimeOptions, SessionId, SessionRegistry,
    lora::AdapterHotSwapManager,
    prefix_cache::{EMPTY_ADAPTER_SET_DIGEST, PrefixHash, RadixKvCache},
    tiered_state::{ColdSpillStore, TieredSessionState},
};
use flm_tokenizer::BpeTokenizer;
use gpu_compute::vulkan::Context;

fn build_test_engine() -> Option<Arc<Engine>> {
    static SHARED_ENGINE: std::sync::OnceLock<Option<Arc<Engine>>> = std::sync::OnceLock::new();
    SHARED_ENGINE
        .get_or_init(|| {
            let Ok(ctx) = Context::new() else {
                return None;
            };
            let context = Arc::new(ctx);
            let spec = flm_testkit::tiny_model::TinyModelSpec {
                num_layers: 1,
                num_experts: 4,
                hidden_size: 64,
                intermediate_size: 128,
                group_size: 64,
                vocab_size: 256,
            };
            let config = ModelConfig::from_json_str(&spec.config_json_string())
                .expect("parse tiny model config");
            let tokenizer = Arc::new(BpeTokenizer::dummy());
            let mut engine =
                Engine::with_dummy(context, &config, tokenizer).expect("create dummy engine");
            engine.force_cpu = true;
            Some(Arc::new(engine))
        })
        .clone()
}

#[tokio::test]
async fn test_local_backend_snapshot_anchor_inside_tokio_does_not_panic() {
    let Some(engine) = build_test_engine() else {
        return;
    };
    let opts = RuntimeOptions::default();
    let runtime = Arc::new(Runtime::new(engine, opts).expect("Runtime::new must succeed"));
    let backend = LocalBackend::new(Arc::clone(&runtime));

    let sid = SessionId::new("tokio-anchor-session-1");
    let mut handle = backend
        .submit(GenerateRequest {
            session_id: Some(sid.clone()),
            prompt_tokens: Some(vec![10, 11, 12, 13, 14, 15]),
            max_tokens: Some(2),
            greedy: true,
            ..Default::default()
        })
        .expect("submit must succeed");
    while handle.recv().await.is_some() {}

    // Calling both `LocalBackend::snapshot_anchor`, `AgentInferenceBackend::snapshot_anchor`,
    // and `LocalBackend::snapshot_anchor_async` inside a Tokio async test must NOT panic!
    let sync_anchor = backend.snapshot_anchor(&sid);
    assert!(
        sync_anchor.is_some(),
        "LocalBackend::snapshot_anchor must return Some(AnchorSnapshot) inside #[tokio::test]"
    );
    let agent_sid = flm_agent::SessionId::new(sid.as_str());
    let agent_anchor = AgentInferenceBackend::snapshot_anchor(&backend, &agent_sid);
    assert!(
        agent_anchor.is_some(),
        "flm_agent::InferenceBackend::snapshot_anchor must succeed inside #[tokio::test]"
    );
    let async_anchor = backend.snapshot_anchor_async(&sid).await;
    assert!(
        async_anchor.is_some(),
        "LocalBackend::snapshot_anchor_async must succeed inside #[tokio::test]"
    );
    runtime.shutdown();
}

#[test]
fn test_radix_kv_cache_node_pruning_on_evict_lru_leaves() {
    let Some(engine) = build_test_engine() else {
        return;
    };
    let mut cache = RadixKvCache::new();

    let tokens_a: Vec<u32> = (0..32).collect();
    let tokens_b: Vec<u32> = (100..132).collect();

    let mut state_a = SessionState::for_model(&engine.model);
    state_a.token_history = tokens_a.clone();
    let mut state_b = SessionState::for_model(&engine.model);
    state_b.token_history = tokens_b.clone();

    let _inserted = cache.insert_snapshot(
        &tokens_a,
        EMPTY_ADAPTER_SET_DIGEST,
        state_a,
        vec![0.1f32; 256],
    );
    let _inserted = cache.insert_snapshot(
        &tokens_b,
        EMPTY_ADAPTER_SET_DIGEST,
        state_b,
        vec![0.2f32; 256],
    );

    assert_eq!(cache.snapshots_len(), 2);
    assert_eq!(
        cache.nodes_len(),
        4,
        "Two 32-token sequences (2 blocks of 16 tokens each) should allocate 4 radix nodes"
    );
    assert!(cache.edges_len() > 0);

    // Evict 2 leaves (branch A) -> nodes_len must shrink to 2
    let evicted_first = cache.evict_lru_leaves(2);
    assert!(evicted_first >= 2);
    assert_eq!(
        cache.nodes_len(),
        2,
        "Evicting branch A leaves must prune its 2 RadixNodes from self.nodes"
    );

    // Evict remaining leaves -> nodes_len and edges_len must shrink to 0
    let evicted_rest = cache.evict_lru_leaves(10);
    assert!(evicted_rest >= 2);
    assert_eq!(
        cache.nodes_len(),
        0,
        "Evicting all snapshots/leaves must free all RadixNodes from self.nodes"
    );
    assert_eq!(
        cache.edges_len(),
        0,
        "Evicting all snapshots/leaves must prune all unreferenced edges from self.edges"
    );
}

#[test]
fn test_cold_spill_file_removed_on_anchor_eviction() {
    let Some(engine) = build_test_engine() else {
        return;
    };
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let spill_store = ColdSpillStore::new(Some(temp_dir.path().to_path_buf()));

    let mut state_1 = SessionState::for_model(&engine.model);
    state_1.token_history = vec![1, 2, 3, 4];
    let mut anchor_1 = AnchorSnapshot::new_hot(state_1, vec![0.5f32; 256]);
    let spill_sid = SessionId::new("cold-anchor-session-1");
    anchor_1
        .tiered_state
        .demote_to_cold(
            &spill_store,
            &spill_sid,
            PrefixHash::from_tokens(&[1, 2, 3, 4]),
        )
        .expect("demote anchor_1 to Cold must succeed");

    let spill_file_path = match &anchor_1.tiered_state {
        TieredSessionState::Cold { spill_path, .. } => spill_path.clone(),
        other => panic!("Expected Cold anchor state, got {:?}", other.tier()),
    };
    assert!(
        spill_file_path.exists(),
        "Cold spill file must exist on disk before eviction"
    );

    let tiering = flm_runtime::StateTieringConfig {
        spill_dir: Some(temp_dir.path().to_path_buf()),
        ..Default::default()
    };
    let registry = SessionRegistry::new(8, std::time::Duration::from_mins(1)).with_tiering(tiering);

    // Evict anchor via handle_anchor_eviction (used by worker/slice.rs when anchors exceed max_anchors)
    registry.handle_anchor_eviction(&anchor_1);
    assert!(
        !spill_file_path.exists(),
        "Cold spill file must be deleted from disk when anchor is evicted"
    );
}

#[test]
fn test_lora_weight_retention_and_local_backend_field_forwarding() {
    let temp_dir = tempfile::tempdir().expect("tempdir");
    let valid_path = temp_dir.path().join("adapter_valid.safetensors");
    let truncated_path = temp_dir.path().join("adapter_truncated.safetensors");

    // Build a valid paired low-rank safetensors payload with A=[1.0, 2.0, -2.0, 4.0], B=[0.0; 4]
    // (total bytes = 32, L2 norm = sqrt(1+4+4+16) = 5.0)
    let header_str = r#"{"lora_A.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"lora_B.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[16,32]}}"#;
    let header_bytes = header_str.as_bytes();
    let mut valid_bytes = Vec::new();
    valid_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    valid_bytes.extend_from_slice(header_bytes);
    for val in [1.0f32, 2.0, -2.0, 4.0, 0.0, 0.0, 0.0, 0.0] {
        valid_bytes.extend_from_slice(&val.to_le_bytes());
    }
    std::fs::write(&valid_path, &valid_bytes).expect("write valid safetensors");

    // Truncated payload: cut off last 4 bytes
    std::fs::write(&truncated_path, &valid_bytes[..valid_bytes.len() - 4])
        .expect("write truncated safetensors");

    let manager = AdapterHotSwapManager::new();
    let truncated_err = manager.load_adapter("bad_lora".to_owned(), truncated_path, vec![0, 1]);
    assert!(
        truncated_err.is_err(),
        "Truncated safetensors payload must be rejected by load_adapter"
    );

    let loaded = manager
        .load_adapter("good_lora".to_owned(), valid_path, vec![0, 1])
        .expect("Valid paired low-rank safetensors adapter must load");
    assert_eq!(loaded.total_weight_bytes, 32);
    assert_eq!(loaded.rank, 2);
    assert!(
        (loaded.tensor_l2_norm - 5.0).abs() < 1e-5,
        "Expected L2 norm 5.0, got {}",
        loaded.tensor_l2_norm
    );
    assert_eq!(
        loaded
            .pair_for_target("lm_head")
            .map(|pair| pair.lora_a.as_slice()),
        Some(&[1.0f32, 2.0, -2.0, 4.0][..])
    );

    // Verify LocalBackend::translate_agent_generate_request forwards all fields
    let Some(engine) = build_test_engine() else {
        return;
    };
    let runtime = Arc::new(Runtime::new(engine, RuntimeOptions::default()).expect("Runtime::new"));
    let custom_fp = ConfigFingerprint::from_raw(0xCAFE_BABE);
    let backend_initial = LocalBackend::new(Arc::clone(&runtime));
    assert_eq!(backend_initial.reasoning_budget(), None);
    let backend = backend_initial
        .with_scope(PrincipalScope::Tenant("tenant-alpha".to_owned()))
        .with_user_sampling_config(flm_common::SamplingConfig {
            top_k: Some(17),
            repetition_penalty: Some(1.15),
            ..Default::default()
        })
        .with_stop_tokens(vec![99, 100])
        .with_config_fingerprint(custom_fp)
        .with_reasoning_budget(Some(512));
    assert_eq!(backend.reasoning_budget(), Some(512));

    let tool = flm_agent::ToolSpec::new(
        "get_weather".into(),
        "Get current weather",
        flm_agent::ToolSpec::empty_parameters(),
    );
    let agent_req = flm_agent::GenerateRequest {
        messages: vec![flm_agent::Message::user("Weather in Zurich?")],
        temperature: 0.3,
        top_p: 0.9,
        max_tokens: Some(flm_agent::TokenCount::new(32)),
        session_id: Some(flm_agent::SessionId::new("s-forward-1")),
        tools: vec![tool],
        tool_choice: Some(flm_agent::backend::ToolChoice::Required),
        ..Default::default()
    };
    let translated = backend.translate_agent_generate_request(agent_req);
    assert_eq!(translated.top_k, Some(17));
    assert_eq!(translated.repetition_penalty, Some(1.15));
    assert_eq!(translated.stop_tokens, vec![99, 100]);
    assert_eq!(
        translated.scope,
        PrincipalScope::Tenant("tenant-alpha".to_owned())
    );
    assert_eq!(translated.config_fingerprint, Some(custom_fp));
    assert_eq!(translated.tools.len(), 1);
    assert_eq!(translated.tools[0].name.as_str(), "get_weather");
    assert_eq!(
        translated.tool_choice,
        Some(flm_agent::backend::ToolChoice::Required)
    );
    assert_eq!(translated.reasoning_budget, Some(512));
    runtime.shutdown();
}
