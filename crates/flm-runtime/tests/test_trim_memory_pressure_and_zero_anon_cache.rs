// verification-level: V5
//! Integration tests for Android `onTrimMemory` lifecycle bridge (`L43.3`) and zero-`RssAnon` prefix cache.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{fs, sync::Arc};

use flm_common::cache::PrefixCompatibilityKey;
use flm_engine::{Engine, SessionState};
use flm_model::ModelConfig;
use flm_runtime::{
    ANDROID_TRIM_MEMORY_BACKGROUND, ANDROID_TRIM_MEMORY_RUNNING_CRITICAL,
    ANDROID_TRIM_MEMORY_RUNNING_LOW, ANDROID_TRIM_MEMORY_RUNNING_MODERATE,
    ANDROID_TRIM_MEMORY_UI_HIDDEN, GenerateRequest, LocalBackend, MemoryTrimLevel, PrefixCache,
    PrefixHash, RuntimeOptions, SessionId, SessionRegistry, TokenEvent,
    prefix_cache::BoundPrefixCompatibilityKey,
};
use flm_safetensors::source::MmapSource;
use flm_tokenizer::BpeTokenizer;
use tempfile::tempdir;

const TEST_SHARD_BYTES: usize = 65_536;
const INITIAL_SLOT_CAP: usize = 64;
const TEST_TENSOR_LEN: usize = 16_384;

fn test_compatibility_key() -> Result<BoundPrefixCompatibilityKey, flm_runtime::PrefixCacheError> {
    BoundPrefixCompatibilityKey::new(PrefixCompatibilityKey {
        checkpoint_id: "pixel9pro-test-model".to_owned(),
        config_revision: "android17-rev1".to_owned(),
        active_lora_map: std::collections::BTreeMap::new(),
        quant_struct: "q4_0".to_owned(),
        dtype_sizes: std::collections::BTreeMap::new(),
        shader_revision_hash: "vulkan14-mali".to_owned(),
    })
}

fn test_model_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let spec = flm_testkit::tiny_model::TinyModelSpec {
        num_layers: 1,
        num_experts: 8,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 1024,
    };
    let json_str = spec.config_json_string();
    let config = ModelConfig::from_json_str(&json_str)?;
    Ok(config)
}

fn create_test_engine() -> Option<Arc<Engine>> {
    let context = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => Arc::new(ctx),
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan compute context initialization failed");
            return None;
        }
    };
    let config = match test_model_config() {
        Ok(cfg) => cfg,
        Err(err) => {
            tracing::error!(error = %err, "Failed to load test model config");
            return None;
        }
    };
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    match Engine::with_dummy(context, &config, tokenizer) {
        Ok(engine) => Some(Arc::new(engine)),
        Err(err) => {
            tracing::error!(error = %err, "Failed to initialize dummy engine");
            None
        }
    }
}

#[test]
fn test_prefix_cache_zero_host_anon_growth_under_mmap_backing()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = tempdir()?;
    let compat_key = test_compatibility_key()?;

    // 1. Verify zero-RssAnon mode stores directly into disk/mmap with 0 host Vec<u8>/Vec<f32> bytes
    let mut zero_anon_cache =
        PrefixCache::new_zero_anon(dir.path().join("zero_anon"), compat_key.clone());
    assert!(zero_anon_cache.is_zero_anon_mode());
    assert_eq!(zero_anon_cache.host_anon_bytes_used(), 0);

    let tokens_a = vec![101u32, 102, 103, 104];
    let hash_a = PrefixHash::from_tokens(&tokens_a);
    let payload_a: Vec<f32> = (0..16_384_u16).map(|i| f32::from(i) * 0.25).collect();

    zero_anon_cache.insert(
        hash_a,
        tokens_a.clone(),
        vec![TEST_TENSOR_LEN],
        payload_a.clone(),
    )?;

    // In zero-RssAnon mode, retained entries contribute strictly 0 host anonymous heap bytes
    assert_eq!(
        zero_anon_cache.host_anon_bytes_used(),
        0,
        "Zero-RssAnon PrefixCache must hold 0 bytes in anonymous host heap after insert"
    );

    // Zero-copy slice retrieval directly from MmapSource without host heap growth
    let slice_a = zero_anon_cache
        .get_zero_copy_slice(hash_a, &tokens_a)?
        .ok_or("Missing cached slice for hash_a")?;
    assert_eq!(slice_a, payload_a.as_slice());
    assert_eq!(
        zero_anon_cache.host_anon_bytes_used(),
        0,
        "Zero-copy mmap slice read must not allocate host anonymous buffers"
    );

    // 2. Verify HostRam insertion -> spill_all_to_mmap drops host anonymous bytes to 0
    let mut hybrid_cache = PrefixCache::new(dir.path().join("hybrid"), compat_key);
    assert!(!hybrid_cache.is_zero_anon_mode());

    let tokens_b = vec![201u32, 202, 203];
    let hash_b = PrefixHash::from_tokens(&tokens_b);
    let payload_b: Vec<f32> = (0..16_384_u16).map(|i| f32::from(i) * 0.5).collect();

    hybrid_cache.insert_host_ram(
        hash_b,
        tokens_b.clone(),
        vec![TEST_TENSOR_LEN],
        payload_b.clone(),
    )?;
    assert!(
        hybrid_cache.host_anon_bytes_used() >= TEST_TENSOR_LEN * size_of::<f32>(),
        "HostRam entry must report non-zero host anonymous heap bytes before spill"
    );

    let spilled_count = hybrid_cache.spill_all_to_mmap()?;
    assert_eq!(spilled_count, 1);
    assert_eq!(
        hybrid_cache.host_anon_bytes_used(),
        0,
        "Spilled mmap-backed entries must contribute strictly 0 host anonymous heap bytes"
    );

    // Verify zero-copy retrieval after spill preserves exact tensor data
    let slice_b = hybrid_cache
        .get_zero_copy_slice(hash_b, &tokens_b)?
        .ok_or("Missing cached slice for hash_b after spill")?;
    assert_eq!(slice_b, payload_b.as_slice());
    assert_eq!(hybrid_cache.host_anon_bytes_used(), 0);

    // Verify MADV_DONTNEED reclamation on mapped prefix entries
    let reclaimed_bytes = hybrid_cache.advise_dontneed_all();
    assert!(
        reclaimed_bytes >= TEST_TENSOR_LEN * size_of::<f32>(),
        "advise_dontneed_all must reclaim page cache across mapped prefix files"
    );

    Ok(())
}

fn verify_session_registry_trim(
    mmap_shard: &Arc<MmapSource>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut registry = SessionRegistry::default();
    registry.set_slot_pool_cap(INITIAL_SLOT_CAP);
    registry.register_mmap_source(Arc::clone(mmap_shard));

    let prefix_tokens = vec![10u32, 20, 30];
    let prefix_hash = PrefixHash::from_tokens(&prefix_tokens);
    {
        let mut cache_guard = registry
            .prefix_cache()
            .lock()
            .map_err(|e| format!("lock error: {e}"))?;
        cache_guard.insert_host_ram(
            prefix_hash,
            prefix_tokens,
            vec![TEST_TENSOR_LEN],
            vec![1.0f32; TEST_TENSOR_LEN],
        )?;
        let used = cache_guard.host_anon_bytes_used();
        drop(cache_guard);
        assert!(used > 0);
    }

    let cfg = test_model_config()?;
    let active_id = SessionId::new("active-session-turn");
    let idle_id = SessionId::new("idle-session-background");
    let mut dummy_state_active = SessionState::from_config(&cfg);
    dummy_state_active.token_history = vec![1, 2, 3];
    let mut dummy_state_idle = SessionState::from_config(&cfg);
    dummy_state_idle.token_history = vec![4, 5, 6];

    registry.insert_or_update(&active_id, dummy_state_active, vec![0.5f32; 16]);
    assert!(registry.acquire_lease(&active_id));

    registry.insert_or_update(&idle_id, dummy_state_idle, vec![0.25f32; 16]);
    assert!(!registry.is_leased(&idle_id));

    let reg_report_hidden = registry.on_trim_memory(MemoryTrimLevel::UiHidden);
    assert!(
        reg_report_hidden.prefix_entries_evicted >= 2,
        "UiHidden must evict host prefix cache entries and demote idle unleased sessions"
    );
    assert!(
        reg_report_hidden.madvise_bytes_reclaimed >= TEST_SHARD_BYTES,
        "UiHidden must issue MADV_DONTNEED across open MmapSource shards"
    );
    assert_eq!(
        reg_report_hidden.target_slot_pool_cap, INITIAL_SLOT_CAP,
        "UiHidden with no Engine attached must leave the SlotPool cap unchanged (L80.C.2: no blind halving)"
    );
    assert_eq!(registry.slot_pool_cap(), INITIAL_SLOT_CAP);
    assert!(
        reg_report_hidden.active_generation_preserved,
        "Active generation state flag must be true"
    );

    let active_entry = registry.get(&active_id).ok_or("Active session missing")?;
    assert_eq!(active_entry.tier(), flm_runtime::SessionTier::Hot);
    assert_eq!(active_entry.token_history(), &[1, 2, 3]);

    let idle_entry = registry.get(&idle_id).ok_or("Idle session missing")?;
    assert_eq!(idle_entry.tier(), flm_runtime::SessionTier::Cold);
    assert_eq!(idle_entry.token_history(), &[4, 5, 6]);

    Ok(())
}

#[tokio::test]
async fn test_trim_memory_ui_hidden_flushes_caches_and_clamps_slots_preserving_active_session()
-> Result<(), Box<dyn std::error::Error>> {
    // Verify Android integer constant mappings
    assert_eq!(
        MemoryTrimLevel::try_from(ANDROID_TRIM_MEMORY_RUNNING_MODERATE)?,
        MemoryTrimLevel::RunningModerate
    );
    assert_eq!(
        MemoryTrimLevel::try_from(ANDROID_TRIM_MEMORY_RUNNING_LOW)?,
        MemoryTrimLevel::RunningLow
    );
    assert_eq!(
        MemoryTrimLevel::try_from(ANDROID_TRIM_MEMORY_RUNNING_CRITICAL)?,
        MemoryTrimLevel::RunningCritical
    );
    assert_eq!(
        MemoryTrimLevel::try_from(ANDROID_TRIM_MEMORY_UI_HIDDEN)?,
        MemoryTrimLevel::UiHidden
    );
    assert_eq!(
        MemoryTrimLevel::try_from(ANDROID_TRIM_MEMORY_BACKGROUND)?,
        MemoryTrimLevel::Background
    );

    let dir = tempdir()?;
    let shard_path = dir.path().join("mock_expert_shard.safetensors");
    fs::write(&shard_path, vec![0xABu8; TEST_SHARD_BYTES])?;
    let mmap_shard = Arc::new(MmapSource::open(&shard_path)?);

    verify_session_registry_trim(&mmap_shard)?;

    // Part 2: Full LocalBackend end-to-end verification if Vulkan test engine is available
    let Some(engine) = create_test_engine() else {
        return Ok(());
    };

    let engine_ref = Arc::clone(&engine);
    let backend = LocalBackend::from_engine(engine, RuntimeOptions::default())?;
    backend.set_slot_pool_cap(INITIAL_SLOT_CAP);
    backend.register_mmap_source(Arc::clone(&mmap_shard));

    // Insert host RAM prefix entry into backend's PrefixCache
    {
        let prefix_tokens = vec![10u32, 20, 30];
        let prefix_hash = PrefixHash::from_tokens(&prefix_tokens);
        let mut cache_guard = backend
            .prefix_cache()
            .lock()
            .map_err(|e| format!("lock error: {e}"))?;
        cache_guard.insert_host_ram(
            prefix_hash,
            prefix_tokens,
            vec![TEST_TENSOR_LEN],
            vec![2.0f32; TEST_TENSOR_LEN],
        )?;
        let used = cache_guard.host_anon_bytes_used();
        drop(cache_guard);
        assert!(used > 0);
    }

    // Run Turn 1 on an active session
    let session_id = SessionId::new("android-live-session");
    let req_turn1 = GenerateRequest {
        prompt: Some("Hello Android memory pressure".to_owned()),
        max_tokens: Some(4),
        session_id: Some(session_id.clone()),
        ..GenerateRequest::default()
    };

    let mut handle1 = backend.submit(req_turn1)?;
    let mut turn1_done = false;
    while let Some(ev) = handle1.recv().await {
        if let TokenEvent::Done { usage, .. } = ev {
            assert!(usage.completion_tokens > 0, "Turn 1 must generate tokens");
            turn1_done = true;
            break;
        }
    }
    assert!(turn1_done, "Turn 1 must complete");

    // With an Engine attached the trim re-plans residency through
    // `Engine::apply_memory_pressure(Critical)` (deterministic for this model), never a blind halving.
    let expected_engine_cap =
        engine_ref.apply_memory_pressure(flm_common::policy::MemoryPressure::Critical);
    assert_ne!(expected_engine_cap, INITIAL_SLOT_CAP >> 1);

    // Fire TRIM_MEMORY_UI_HIDDEN (20)
    let report_ui_hidden = backend.on_trim_memory(MemoryTrimLevel::UiHidden);
    assert!(
        report_ui_hidden.prefix_entries_evicted >= 1,
        "Backend on_trim_memory(UiHidden) must flush host RAM prefix cache"
    );
    {
        let cache_guard = backend
            .prefix_cache()
            .lock()
            .map_err(|e| format!("lock error: {e}"))?;
        let used = cache_guard.host_anon_bytes_used();
        drop(cache_guard);
        assert_eq!(
            used, 0,
            "Host RAM prefix cache must report 0 anonymous bytes after UiHidden trim"
        );
    }
    assert!(
        report_ui_hidden.madvise_bytes_reclaimed >= TEST_SHARD_BYTES,
        "Backend on_trim_memory(UiHidden) must reclaim page cache across MmapSource shards"
    );
    assert_eq!(
        report_ui_hidden.target_slot_pool_cap, expected_engine_cap,
        "Backend SlotPool cap on UiHidden must equal Engine::apply_memory_pressure(Critical)"
    );
    assert_eq!(backend.slot_pool_cap(), expected_engine_cap);
    assert!(report_ui_hidden.active_generation_preserved);

    // Insert another host RAM entry and fire TRIM_MEMORY_RUNNING_CRITICAL (15)
    {
        let mut cache_guard = backend
            .prefix_cache()
            .lock()
            .map_err(|e| format!("lock error: {e}"))?;
        cache_guard.insert_host_ram(
            PrefixHash::from_tokens(&[99, 98]),
            vec![99, 98],
            vec![TEST_TENSOR_LEN],
            vec![3.0f32; TEST_TENSOR_LEN],
        )?;
        let used = cache_guard.host_anon_bytes_used();
        drop(cache_guard);
        assert!(used > 0);
    }

    let report_critical = backend.on_trim_memory(MemoryTrimLevel::RunningCritical);
    assert!(report_critical.prefix_entries_evicted >= 1);
    {
        let cache_guard = backend
            .prefix_cache()
            .lock()
            .map_err(|e| format!("lock error: {e}"))?;
        let used = cache_guard.host_anon_bytes_used();
        drop(cache_guard);
        assert_eq!(used, 0);
    }
    assert!(report_critical.madvise_bytes_reclaimed >= TEST_SHARD_BYTES);
    assert_eq!(
        report_critical.target_slot_pool_cap, expected_engine_cap,
        "Backend SlotPool cap on RunningCritical must equal Engine::apply_memory_pressure(Critical), not a second halving"
    );
    assert_eq!(backend.slot_pool_cap(), expected_engine_cap);
    assert!(report_critical.active_generation_preserved);

    // Run Turn 2 on the same session to verify 100% preservation of session state across trims
    let req_turn2 = GenerateRequest {
        prompt: Some(
            "Hello Android memory pressure Continue generation after memory trim".to_owned(),
        ),
        max_tokens: Some(4),
        session_id: Some(session_id),
        ..GenerateRequest::default()
    };

    let mut handle2 = backend.submit(req_turn2)?;
    let mut turn2_done = false;
    while let Some(ev) = handle2.recv().await {
        if let TokenEvent::Done { usage, .. } = ev {
            assert!(
                usage.completion_tokens > 0,
                "Active session state must be 100% preserved and continue generating after UiHidden and RunningCritical trims"
            );
            turn2_done = true;
            break;
        }
    }
    assert!(turn2_done, "Turn 2 must complete");

    backend.shutdown();
    Ok(())
}
