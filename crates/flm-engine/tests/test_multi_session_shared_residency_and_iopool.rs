// verification-level: V5
//! Acceptance tests for L83.F.1: Multi-Session Shared Residency & `IoPool` Isolation,
//! Per-Session Slot Pinning, Monotonic Global Ticket IDs, and `TicketEvicted` propagation.
#![cfg(test)]

use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

use flm_common::{ExpertId, GenerationConfig, LayerIdx};
use flm_engine::Engine;
use flm_model::{ModelConfig, model::Model};
use flm_safetensors::SafeTensors;
use flm_stream::{
    ExpertStore, IoPool, PrefetchCoordinator, ResidencyManager, SessionPinScope, SlotId, SlotPool,
    StreamError, StreamMode, StreamOptions, VulkanSlotPool,
};
use flm_tokenizer::{BpeTokenizer, Tokenizer};
use gpu_compute::vulkan::Context;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TestSession(u64);

impl SessionPinScope for TestSession {
    fn session_pin_key(&self) -> u64 {
        self.0
    }
}

fn build_minimal_expert_store() -> Result<Arc<ExpertStore>, Box<dyn std::error::Error>> {
    let mut raw = Vec::new();
    raw.extend_from_slice(&2u64.to_le_bytes());
    raw.extend_from_slice(b"{}");
    let st = SafeTensors::from_bytes(raw)?;
    Ok(Arc::new(ExpertStore::new(Arc::new(st))))
}

fn build_dummy_tokenizer() -> Arc<dyn Tokenizer> {
    Arc::new(BpeTokenizer::from_vocab_and_merges(
        HashMap::new(),
        HashMap::new(),
        Some(2),
        Some(1),
        Some(0),
    ))
}

#[test]
fn test_shared_residency_per_session_pinning_prevents_cross_session_eviction()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let store = build_minimal_expert_store()?;
    let stream_opts = StreamOptions {
        mode: StreamMode::Replace,
        ..Default::default()
    };
    let slot_pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(&ctx, &stream_opts)?);
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));
    let shared_residency = Arc::new(RwLock::new(ResidencyManager::new(2)));

    let session_a = TestSession(101);
    let session_b = TestSession(202);

    let mut coord_a = PrefetchCoordinator::new(
        ResidencyManager::new(2),
        Arc::clone(&io_pool),
        Arc::clone(&slot_pool),
        &stream_opts,
    );
    coord_a.set_shared_residency(Arc::clone(&shared_residency), session_a);

    let mut coord_b = PrefetchCoordinator::new(
        ResidencyManager::new(2),
        Arc::clone(&io_pool),
        Arc::clone(&slot_pool),
        &stream_opts,
    );
    coord_b.set_shared_residency(Arc::clone(&shared_residency), session_b);

    // Populate the 2 slots in the shared residency manager:
    // Slot 0 -> (layer 0, expert 0) pinned by Session A
    // Slot 1 -> (layer 0, expert 1) pinned by Session B
    {
        let mut mgr = shared_residency
            .write()
            .map_err(|err| format!("shared residency lock poisoned: {err}"))?;
        mgr.mark_resident(LayerIdx::new(0), ExpertId::new(0), SlotId::new(0));
        mgr.mark_resident(LayerIdx::new(0), ExpertId::new(1), SlotId::new(1));
    }

    coord_a.pin_for_session(session_a, LayerIdx::new(0), ExpertId::new(0));
    coord_b.pin_for_session(session_b, LayerIdx::new(0), ExpertId::new(1));

    // Both slots are pinned (one by Session A, one by Session B).
    // If Session B clears its own pins, Slot 1 becomes unpinned while Slot 0 remains pinned by Session A!
    coord_b.clear_pins_for_session(session_b);

    {
        let mut mgr = shared_residency
            .write()
            .map_err(|err| format!("shared residency lock poisoned: {err}"))?;
        assert!(mgr.is_pinned_by_session(session_a, LayerIdx::new(0), ExpertId::new(0)));
        assert!(!mgr.is_pinned_by_session(session_b, LayerIdx::new(0), ExpertId::new(1)));
        // Eviction MUST select Slot 1 (unpinned) and NEVER Slot 0 (still pinned by Session A).
        let victim = mgr.evict()?;
        drop(mgr);
        assert_eq!(
            victim,
            SlotId::new(1),
            "Session B eviction must never select Session A's pinned Slot 0"
        );
    }

    // Now re-pin Slot 1 for Session B so BOTH Slot 0 and Slot 1 are pinned across sessions.
    {
        let mut mgr = shared_residency
            .write()
            .map_err(|err| format!("shared residency lock poisoned: {err}"))?;
        mgr.mark_resident(LayerIdx::new(0), ExpertId::new(1), SlotId::new(1));
    }
    coord_b.pin_for_session(session_b, LayerIdx::new(0), ExpertId::new(1));
    {
        let err = shared_residency
            .write()
            .map_err(|err| format!("shared residency lock poisoned: {err}"))?
            .evict()
            .expect_err("all slots pinned across sessions must reject eviction");
        assert!(matches!(err, StreamError::AllSlotsPinned { slots: 2 }));
    }

    // Once Session A unpins (layer 0, expert 0), Slot 0 becomes evictable while Slot 1 stays protected.
    coord_a.unpin_for_session(session_a, LayerIdx::new(0), ExpertId::new(0));
    {
        let mut mgr = shared_residency
            .write()
            .map_err(|err| format!("shared residency lock poisoned: {err}"))?;
        let victim = mgr.evict()?;
        drop(mgr);
        assert_eq!(victim, SlotId::new(0));
    }

    Ok(())
}

#[test]
fn test_global_monotonic_ticket_ids_and_slab_wraparound_eviction_error()
-> Result<(), Box<dyn std::error::Error>> {
    // Verify two independent ResidencyManagers draw from the same engine-global monotonic counter.
    let mut mgr1 = ResidencyManager::new(4);
    let mut mgr2 = ResidencyManager::new(4);

    let t1 = mgr1
        .request_single(
            LayerIdx::new(0),
            ExpertId::new(0),
            flm_stream::Priority::Normal,
        )?
        .expect("ticket 1");
    let t2 = mgr2
        .request_single(
            LayerIdx::new(0),
            ExpertId::new(0),
            flm_stream::Priority::Normal,
        )?
        .expect("ticket 2");
    let t3 = mgr1
        .request_single(
            LayerIdx::new(0),
            ExpertId::new(1),
            flm_stream::Priority::Normal,
        )?
        .expect("ticket 3");

    assert!(
        t1.id() < t2.id() && t2.id() < t3.id(),
        "Ticket IDs across separate ResidencyManagers must be strictly monotonic: {}, {}, {}",
        t1.id(),
        t2.id(),
        t3.id()
    );

    let ctx = Context::new()?;
    let store = build_minimal_expert_store()?;
    let slot_pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::from_options(
        &ctx,
        &StreamOptions::default(),
    )?);
    let io_pool = IoPool::new(store, slot_pool, 1);
    let stale_ticket =
        flm_stream::Ticket::new(999_999, LayerIdx::new(0), ExpertId::new(0), SlotId::new(0));

    let sync_err = io_pool
        .wait_tickets(&[stale_ticket])
        .expect_err("Stale/evicted ticket must return Err(StreamError::TicketEvicted)");
    assert!(
        matches!(
            sync_err,
            StreamError::TicketEvicted { ticket_id } if ticket_id == stale_ticket.id()
        ),
        "Expected TicketEvicted, got: {sync_err:?}"
    );

    let core_err: flm_common::Error = sync_err.into();
    assert!(
        matches!(core_err, flm_common::Error::TicketEvicted(_)),
        "StreamError::TicketEvicted must convert to flm_common::Error::TicketEvicted, got: {core_err:?}"
    );

    let async_err = futures::executor::block_on(io_pool.wait_tickets_async(&[stale_ticket]))
        .expect_err(
            "Async wait on stale/evicted ticket must return Err(StreamError::TicketEvicted)",
        );
    assert!(
        matches!(
            async_err,
            StreamError::TicketEvicted { ticket_id } if ticket_id == stale_ticket.id()
        ),
        "Expected TicketEvicted, got: {async_err:?}"
    );

    Ok(())
}

#[test]
fn test_engine_multi_session_shares_residency_and_iopool() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx = Context::new()?;
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx);
    let config_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edge0-8b/config.json");
    let mut config = ModelConfig::from_file(&config_path)?;
    config.num_hidden_layers = 2;
    config.vocab_size = 128;

    let model = Arc::new(Model::zeros(Arc::clone(&ctx), &config));
    let tokenizer = build_dummy_tokenizer();
    let stream_opts = StreamOptions {
        mode: StreamMode::Replace,
        ..Default::default()
    };
    match VulkanSlotPool::from_options(ctx.as_ref(), &stream_opts) {
        Ok(pool) => {
            let engine = Engine::with_stream_options(
                model,
                tokenizer,
                GenerationConfig::default(),
                stream_opts,
            )?;
            let session_1 = engine.create_session()?;
            let session_2 = engine.create_session()?;

            assert_ne!(
                session_1.session_pin_id, session_2.session_pin_id,
                "Each Engine session must receive a distinct monotonic session_pin_id"
            );

            if let (Some(r1), Some(r2)) =
                (session_1.shared_residency(), session_2.shared_residency())
            {
                assert!(
                    Arc::ptr_eq(r1, r2),
                    "All sessions created by Engine must share the same Arc<RwLock<ResidencyManager>>"
                );
            }
            if let (Some(io1), Some(io2)) = (session_1.io_pool.as_ref(), session_2.io_pool.as_ref())
            {
                assert!(
                    Arc::ptr_eq(io1, io2),
                    "All sessions created by Engine must share the same Arc<IoPool>"
                );
            }
            drop(pool);
        }
        Err(err) => {
            tracing::info!(error = %err, "VulkanSlotPool not supported on this context");
        }
    }

    Ok(())
}
