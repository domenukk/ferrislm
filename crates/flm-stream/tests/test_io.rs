// verification-level: V5
//! Tests for `IoPool` asynchronous background thread pool.
#![cfg(test)]

use std::{
    fs::File,
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_safetensors::SafeTensors;
use flm_stream::{
    io::{DEFAULT_IO_THREADS, IoPool},
    residency::{Priority, ResidencyManager, Ticket, TicketId},
    slots::{SlotPool, VulkanSlotPool},
    store::{
        BUNDLE_BYTES, EXPERT_DOWN_B_BYTES, EXPERT_DOWN_S_BYTES, EXPERT_DOWN_W_BYTES,
        EXPERT_GATE_B_BYTES, EXPERT_GATE_S_BYTES, EXPERT_GATE_W_BYTES, EXPERT_UP_B_BYTES,
        EXPERT_UP_S_BYTES, EXPERT_UP_W_BYTES, ExpertStore,
    },
};

static COUNTER: AtomicUsize = AtomicUsize::new(100);

struct TempSafetensors {
    path: PathBuf,
}

impl Drop for TempSafetensors {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.path));
    }
}

fn build_io_expert_meta(
    num_experts: usize,
    current_offset: &mut usize,
    l: usize,
    spec: (&str, &str, &[usize], usize),
) -> (String, serde_json::Value) {
    let (suffix, dtype, shape, per_exp_len) = spec;
    let tensor_name = format!("model.layers.{l}.mlp.experts.{suffix}");
    let total_bytes = per_exp_len * num_experts;

    let mut tensor_meta = serde_json::Map::new();
    tensor_meta.insert(
        "dtype".to_owned(),
        serde_json::Value::String(dtype.to_owned()),
    );
    tensor_meta.insert(
        "shape".to_owned(),
        serde_json::Value::Array(
            shape
                .iter()
                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                .collect(),
        ),
    );
    tensor_meta.insert(
        "data_offsets".to_owned(),
        serde_json::Value::Array(vec![
            serde_json::Value::Number(serde_json::Number::from(*current_offset)),
            serde_json::Value::Number(serde_json::Number::from(*current_offset + total_bytes)),
        ]),
    );

    *current_offset += total_bytes;
    (tensor_name, serde_json::Value::Object(tensor_meta))
}

fn write_io_synthetic_payload(
    file: &mut File,
    header_map: &serde_json::Map<String, serde_json::Value>,
    total_bytes: usize,
) -> std::io::Result<()> {
    let header_json = serde_json::to_string(header_map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(header_bytes)?;

    let mut written = 0;
    let chunk_size = 64 * 1024;
    let chunk = vec![0xEFu8; chunk_size];
    while written < total_bytes {
        let to_write = (total_bytes - written).min(chunk_size);
        if let Some(sub_chunk) = chunk.get(..to_write) {
            file.write_all(sub_chunk)?;
        }
        written += to_write;
    }
    file.flush()
}

fn create_synthetic_expert_safetensors(
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempSafetensors> {
    let id = COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "flm_test_io_store_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "model_type".to_owned(),
        serde_json::Value::String("flm-test".to_owned()),
    );
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let per_expert_bytes: [(&str, &str, &[usize], usize); 9] = [
        (
            "gate_proj.weight",
            "U32",
            &[num_experts, 512, 192],
            EXPERT_GATE_W_BYTES,
        ),
        (
            "gate_proj.scales",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_GATE_S_BYTES,
        ),
        (
            "gate_proj.biases",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_GATE_B_BYTES,
        ),
        (
            "up_proj.weight",
            "U32",
            &[num_experts, 512, 192],
            EXPERT_UP_W_BYTES,
        ),
        (
            "up_proj.scales",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_UP_S_BYTES,
        ),
        (
            "up_proj.biases",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_UP_B_BYTES,
        ),
        (
            "down_proj.weight",
            "U32",
            &[num_experts, 1536, 64],
            EXPERT_DOWN_W_BYTES,
        ),
        (
            "down_proj.scales",
            "BF16",
            &[num_experts, 1536, 8],
            EXPERT_DOWN_S_BYTES,
        ),
        (
            "down_proj.biases",
            "BF16",
            &[num_experts, 1536, 8],
            EXPERT_DOWN_B_BYTES,
        ),
    ];

    let mut current_offset = 0usize;
    for l in 0..num_layers {
        for spec in per_expert_bytes {
            let (name, val) = build_io_expert_meta(num_experts, &mut current_offset, l, spec);
            header_map.insert(name, val);
        }
    }

    write_io_synthetic_payload(&mut file, &header_map, current_offset)?;

    Ok(TempSafetensors { path })
}

#[test]
fn test_io_pool_concurrent_transfers() {
    let temp =
        create_synthetic_expert_safetensors(2, 8).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    let num_slots = 6;
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).unwrap());

    // Create IO pool with 4 threads per docs/design/gpu_and_streaming.md §7.3
    let io_pool = IoPool::new(
        Arc::clone(&store),
        Arc::clone(&slot_pool),
        DEFAULT_IO_THREADS,
    );
    assert_eq!(io_pool.num_threads(), 4);

    // Prepare 6 concurrent load tickets
    let mut tickets = Vec::new();
    for i in 0..num_slots {
        tickets.push(Ticket {
            id: TicketId::new(i as u64 + 1),
            layer: LayerIdx::new(i % 2),
            expert: ExpertId::new(i),
            slot: SlotId::new(i),
            priority: if i % 2 == 0 {
                Priority::High
            } else {
                Priority::Normal
            },
            timeline_signal: 0,
        });
    }

    // Submit batch
    io_pool
        .submit_batch(&tickets)
        .expect("Failed to submit batch");

    // Wait for all tickets
    let (wait_nanos, bytes) = io_pool
        .wait_tickets(&tickets)
        .expect("Failed to wait tickets");
    assert!(bytes > 0);
    assert!(wait_nanos < u64::MAX, "wait_nanos must be valid");

    // Verify slot contents match store bundles in up-first order
    for t in &tickets {
        let bundle = store
            .bundle(t.layer, t.expert)
            .expect("Failed to get bundle");
        let mut expected = vec![0u8; BUNDLE_BYTES];
        bundle.copy_to(&mut expected);

        let mut actual = vec![0u8; BUNDLE_BYTES];
        slot_pool
            .read_slot(t.slot, &mut actual)
            .expect("Failed to read slot");

        assert_eq!(actual, expected, "Mismatch in slot {}", t.slot);
    }
}

#[test]
fn test_io_pool_failure_handling() {
    let temp =
        create_synthetic_expert_safetensors(2, 8).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    let num_slots = 2;
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).expect("Failed to create slot pool"),
    );
    let io_pool = IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1);

    // Submit ticket for non-existent expert 99 (store only has 8 experts)
    let invalid_ticket = Ticket {
        id: TicketId::new(999),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(99),
        slot: SlotId::new(0),
        priority: Priority::High,
        timeline_signal: 0,
    };

    io_pool.submit(invalid_ticket).expect("Submit must succeed");

    let wait_res = io_pool.wait_tickets(&[invalid_ticket]);
    match wait_res {
        Ok(_) => panic!("wait_tickets must fail for non-existent expert"),
        Err(err) => {
            assert!(
                err.to_string().contains("IO task failed for ticket 999"),
                "Error should contain ticket failure details: {err}"
            );
        }
    }
}

#[test]
fn test_io_pool_priority_bypass_and_execution() {
    let temp =
        create_synthetic_expert_safetensors(2, 8).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    let num_slots = 4;
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).expect("Failed to create slot pool"),
    );
    let io_pool = IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 2);

    // Saturate normal queue with speculative requests
    let mut normal_tickets = Vec::new();
    for i in 0..flm_stream::io::DEFAULT_QUEUE_CAPACITY {
        normal_tickets.push(Ticket {
            id: TicketId::new(1000 + i as u64),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(i % 8),
            slot: SlotId::new(i % num_slots),
            priority: Priority::Normal,
            timeline_signal: 0,
        });
    }
    io_pool
        .submit_batch(&normal_tickets)
        .expect("Normal queue batch submission must succeed");

    // High priority repair ticket should submit immediately without blocking on full normal queue
    let high_ticket = Ticket {
        id: TicketId::new(9999),
        layer: LayerIdx::new(1),
        expert: ExpertId::new(3),
        slot: SlotId::new(0),
        priority: Priority::High,
        timeline_signal: 0,
    };
    io_pool
        .submit(high_ticket)
        .expect("High priority ticket must submit without blocking");

    // Wait on high priority ticket completes successfully
    let (wait_nanos, bytes) = io_pool
        .wait_tickets(&[high_ticket])
        .expect("High priority repair must succeed");
    assert!(bytes > 0);
    assert!(wait_nanos < u64::MAX);
}

#[test]
fn test_prefetch_metrics_hits_and_wasted() {
    let temp =
        create_synthetic_expert_safetensors(2, 8).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    let num_slots = 8;
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).expect("Failed to create slot pool"),
    );
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 2));
    let residency = ResidencyManager::new(num_slots);
    let options = flm_stream::options::StreamOptions {
        slots: num_slots,
        prefetch_depth: 1,
        ..Default::default()
    };

    let mut coordinator =
        flm_stream::prefetch::PrefetchCoordinator::new(residency, io_pool, slot_pool, &options);

    // Lookahead prefetch predicts (layer 0, expert 1), (layer 0, expert 2), (layer 0, expert 3)
    let predicted = vec![
        (LayerIdx::new(0), ExpertId::new(1)),
        (LayerIdx::new(0), ExpertId::new(2)),
        (LayerIdx::new(0), ExpertId::new(3)),
    ];
    let queued = coordinator
        .issue_lookahead_prefetch(&predicted)
        .expect("Prefetch must queue");
    assert_eq!(queued, 3);

    // Decode actually only routes to expert 1 (expert 2 & 3 were mispredicted/unrouted, expert 4 was an unpredicted miss)
    let actual = vec![ExpertId::new(1), ExpertId::new(4)];
    let slots = coordinator
        .resolve_layer_experts(LayerIdx::new(0), &actual)
        .expect("Resolve must succeed");
    assert_eq!(slots.len(), 2);

    // Prefetch hits should be exactly 1 (only expert 1 was prefetched and routed)
    assert_eq!(coordinator.residency().metrics().prefetch_hits, 1);
    // Sync repairs should be exactly 1 (expert 4 was not prefetched)
    assert_eq!(coordinator.residency().metrics().sync_repairs, 1);

    // End token: unrouted prefetches (expert 2 & 3) are recorded as wasted_prefetch
    coordinator.end_token();
    assert_eq!(coordinator.residency().metrics().wasted_prefetch, 2);
}

#[test]
fn test_io_pool_sequential_transfers() {
    let temp =
        create_synthetic_expert_safetensors(2, 8).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    let num_slots = 4;
    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).expect("Failed to create slot pool"),
    );

    // Create IO pool with 0 threads to force sequential/inline execution
    let io_pool = IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 0);
    assert_eq!(io_pool.num_threads(), 0);

    let mut tickets = Vec::new();
    for i in 0..num_slots {
        tickets.push(Ticket {
            id: TicketId::new(i as u64 + 100),
            layer: LayerIdx::new(i % 2),
            expert: ExpertId::new(i),
            slot: SlotId::new(i),
            priority: Priority::High,
            timeline_signal: 0,
        });
    }

    io_pool
        .submit_batch(&tickets)
        .expect("Failed to submit batch in sequential mode");

    let (wait_nanos, bytes) = io_pool
        .wait_tickets(&tickets)
        .expect("Failed to wait tickets in sequential mode");
    assert!(bytes > 0);
    assert!(wait_nanos < u64::MAX);

    for t in &tickets {
        let bundle = store
            .bundle(t.layer, t.expert)
            .expect("Failed to get bundle");
        let mut expected = vec![0u8; BUNDLE_BYTES];
        bundle.copy_to(&mut expected);

        let mut actual = vec![0u8; BUNDLE_BYTES];
        slot_pool
            .read_slot(t.slot, &mut actual)
            .expect("Failed to read slot");

        assert_eq!(actual, expected, "Mismatch in sequential slot {}", t.slot);
    }
}

/// The lookahead in-flight budget must follow the model's router `top_k`, not a hard-coded 8:
/// with `top_k = 12`, `prefetch_depth = 1` and enough slots, 12 experts are prefetched.
#[test]
fn test_prefetch_budget_follows_routing_top_k() {
    const ROUTING_TOP_K: usize = 12;
    const NUM_EXPERTS: usize = 16;
    const NUM_SLOTS: usize = 32;
    let temp = create_synthetic_expert_safetensors(1, NUM_EXPERTS)
        .expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));

    let slot_pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host(NUM_SLOTS, BUNDLE_BYTES).expect("Failed to create slot pool"),
    );
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 2));
    let residency = ResidencyManager::new(NUM_SLOTS);
    let options = flm_stream::options::StreamOptions {
        slots: NUM_SLOTS,
        prefetch_depth: 1,
        ..Default::default()
    };
    let mut coordinator =
        flm_stream::prefetch::PrefetchCoordinator::new(residency, io_pool, slot_pool, &options);
    assert_eq!(
        coordinator.routing_top_k(),
        flm_stream::DEFAULT_ROUTING_TOP_K
    );
    coordinator
        .set_routing_top_k(ROUTING_TOP_K)
        .expect("top_k = 12 is within the stack bound");

    let predicted: Vec<(LayerIdx, ExpertId)> = (0..NUM_EXPERTS)
        .map(|e| (LayerIdx::new(0), ExpertId::new(e)))
        .collect();
    let queued = coordinator
        .issue_lookahead_prefetch(&predicted)
        .expect("Prefetch must queue");
    assert_eq!(
        queued, ROUTING_TOP_K,
        "in-flight prefetch must equal prefetch_depth * top_k"
    );
}

/// A router `top_k` above the per-layer stack bound is a typed error, never a silent cap.
#[test]
fn test_set_routing_top_k_rejects_oversize_and_zero() {
    let temp =
        create_synthetic_expert_safetensors(1, 4).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(4, BUNDLE_BYTES).expect("Failed to create slot pool"));
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));
    let options = flm_stream::options::StreamOptions::default();
    let mut coordinator = flm_stream::prefetch::PrefetchCoordinator::new(
        ResidencyManager::new(4),
        io_pool,
        slot_pool,
        &options,
    );

    let oversize = flm_stream::MAX_STACK_LAYER_EXPERTS + 1;
    match coordinator.set_routing_top_k(oversize) {
        Err(flm_stream::StreamError::RoutingTopKExceedsStackBound { top_k, max_stack }) => {
            assert_eq!(top_k, oversize);
            assert_eq!(max_stack, flm_stream::MAX_STACK_LAYER_EXPERTS);
        }
        other => panic!("expected RoutingTopKExceedsStackBound, got {other:?}"),
    }
    assert!(matches!(
        coordinator.set_routing_top_k(0),
        Err(flm_stream::StreamError::InvalidArgument(_))
    ));
    assert_eq!(
        coordinator.routing_top_k(),
        flm_stream::DEFAULT_ROUTING_TOP_K,
        "rejected values must not be applied"
    );
}

#[test]
fn test_prefetch_and_repair_cancel_tickets_on_shutdown_io_pool_error() {
    let temp =
        create_synthetic_expert_safetensors(1, 4).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(4, BUNDLE_BYTES).expect("Failed to create slot pool"));
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));
    io_pool.request_shutdown();

    let options = flm_stream::options::StreamOptions {
        slots: 4,
        prefetch_depth: 1,
        ..flm_stream::options::StreamOptions::default()
    };
    let mut coordinator = flm_stream::prefetch::PrefetchCoordinator::new(
        ResidencyManager::new(4),
        io_pool,
        slot_pool,
        &options,
    );

    let layer0 = LayerIdx::new(0);
    let exp0 = ExpertId::new(0);
    let exp1 = ExpertId::new(1);

    assert!(
        coordinator
            .issue_lookahead_prefetch(&[(layer0, exp0)])
            .is_err(),
        "issue_lookahead_prefetch on shut-down IoPool must return Err"
    );
    assert_eq!(
        coordinator.residency().peek(layer0, exp0),
        flm_stream::residency::Residency::Absent,
        "failed lookahead prefetch must cancel ticket so expert does not stay Loading"
    );
    assert!(!coordinator.has_active_prefetch_for_layer(layer0));

    assert!(
        coordinator.begin_layer_repairs(layer0, &[exp1]).is_err(),
        "begin_layer_repairs on shut-down IoPool must return Err"
    );
    assert_eq!(
        coordinator.residency().peek(layer0, exp1),
        flm_stream::residency::Residency::Absent,
        "failed begin_layer_repairs must cancel repair ticket so expert does not stay Loading"
    );

    assert!(
        coordinator
            .submit_speculative_bundles(&[(layer0, &[exp0, exp1])])
            .is_err(),
        "submit_speculative_bundles on shut-down IoPool must return Err"
    );
    assert_eq!(
        coordinator.residency().peek(layer0, exp0),
        flm_stream::residency::Residency::Absent,
        "failed submit_speculative_bundles must cancel speculative tickets"
    );
}

/// Overwrites the uniform synthetic payload with a position-dependent pattern so span ordering or
/// offset bugs change the bytes a slot receives.
fn write_position_pattern(path: &std::path::Path) {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("reopen synthetic safetensors");
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).expect("read header len");
    let payload_start = 8 + u64::from_le_bytes(len_buf);
    let total = f.metadata().expect("metadata").len();
    let payload_len = usize::try_from(total - payload_start).expect("payload len");
    let pattern: Vec<u8> = (0u8..251).cycle().take(payload_len).collect();
    f.seek(SeekFrom::Start(payload_start))
        .expect("seek payload");
    f.write_all(&pattern).expect("write pattern");
    f.flush().expect("flush pattern");
}

fn pread_store(path: &std::path::Path) -> Arc<ExpertStore> {
    let src = flm_safetensors::FilePreadSource::open(path).expect("pread open");
    Arc::new(ExpertStore::new(Arc::new(
        SafeTensors::from_source(Box::new(src)).expect("pread SafeTensors"),
    )))
}

/// `L165.E.2`: the three projection spans tile the up-first bundle exactly, and reading them one
/// by one yields the same bytes as the whole-bundle read.
#[test]
fn test_bundle_part_spans_tile_the_bundle() {
    let temp = create_synthetic_expert_safetensors(2, 3).expect("synthetic safetensors");
    write_position_pattern(&temp.path);
    let store = pread_store(&temp.path);
    let mut whole = vec![0u8; BUNDLE_BYTES];
    for (layer, expert) in [(0, 0), (0, 2), (1, 1)] {
        let (l, e) = (LayerIdx::new(layer), ExpertId::new(expert));
        let spans = store.bundle_part_spans(l, e).expect("spans");
        let mut next_offset = 0;
        for span in &spans {
            assert_eq!(span.bundle_offset, next_offset, "spans must be contiguous");
            next_offset += span.len;
        }
        assert_eq!(next_offset, BUNDLE_BYTES, "spans must cover the bundle");
        let written = store
            .read_bundle_dynamic(l, e, &mut whole)
            .expect("whole read");
        assert_eq!(written, BUNDLE_BYTES);
        for span in &spans {
            let mut part = vec![0u8; span.len];
            store.read_part_span(span, &mut part).expect("span read");
            assert!(
                whole.get(span.slot_range()) == Some(part.as_slice()),
                "span {:?} of layer {layer} expert {expert} differs from the whole read",
                span.projection
            );
        }
    }
    let first = store
        .bundle_part_spans(LayerIdx::new(0), ExpertId::new(0))
        .expect("spans");
    let [up, ..] = &first;
    let mut short = vec![0u8; up.len - 1];
    assert!(
        store.read_part_span(up, &mut short).is_err(),
        "a span read into a wrongly sized buffer must fail"
    );
}

/// `L165.E.2`: an `IoPool` over a `pread` store splits bundle transfers across workers and must
/// still fill every slot with the exact up-first bundle the mapped store produces.
#[test]
fn test_io_pool_split_pread_transfers_match_mapped_bundles() {
    let temp = create_synthetic_expert_safetensors(2, 8).expect("synthetic safetensors");
    write_position_pattern(&temp.path);
    let mapped = ExpertStore::new(Arc::new(SafeTensors::open(&temp.path).expect("mmap open")));
    let store = pread_store(&temp.path);

    let num_slots = 8;
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).expect("host slot pool"));
    let io_pool = IoPool::new(store, Arc::clone(&slot_pool), DEFAULT_IO_THREADS);

    let tickets: Vec<Ticket> = (0..num_slots)
        .map(|i| Ticket {
            id: TicketId::new(7000 + i as u64),
            layer: LayerIdx::new(i % 2),
            expert: ExpertId::new(7 - i),
            slot: SlotId::new(i),
            priority: if i % 3 == 0 {
                Priority::Normal
            } else {
                Priority::High
            },
            timeline_signal: 0,
        })
        .collect();
    io_pool.submit_batch(&tickets).expect("submit batch");
    let (_wait_nanos, bytes) = io_pool.wait_tickets(&tickets).expect("wait tickets");
    assert_eq!(bytes, (num_slots * BUNDLE_BYTES) as u64);

    let mut expected = vec![0u8; BUNDLE_BYTES];
    let mut actual = vec![0u8; BUNDLE_BYTES];
    for t in &tickets {
        mapped
            .read_bundle_dynamic(t.layer, t.expert, &mut expected)
            .expect("mapped read");
        slot_pool.read_slot(t.slot, &mut actual).expect("read slot");
        assert!(
            actual == expected,
            "slot {} (layer {} expert {}) differs from the mapped bundle",
            t.slot,
            t.layer.get(),
            t.expert.get()
        );
    }
}

/// `L165.E.2`: a split transfer whose span writes fail must still complete its ticket as failed,
/// so `wait_tickets` reports the failure instead of hanging on a never-finished ticket.
#[test]
fn test_io_pool_split_transfer_failure_fails_the_ticket() {
    let temp = create_synthetic_expert_safetensors(1, 2).expect("synthetic safetensors");
    let store = pread_store(&temp.path);
    let num_slots = 2;
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).expect("host slot pool"));
    let io_pool = IoPool::new(store, Arc::clone(&slot_pool), DEFAULT_IO_THREADS);

    let bad_slot = Ticket {
        id: TicketId::new(8001),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(1),
        slot: SlotId::new(num_slots + 5),
        priority: Priority::High,
        timeline_signal: 0,
    };
    io_pool.submit(bad_slot).expect("submit");
    let err = io_pool
        .wait_tickets(&[bad_slot])
        .expect_err("a ticket whose span writes fail must fail");
    assert!(
        err.to_string().contains("IO task failed for ticket 8001"),
        "unexpected error: {err}"
    );

    let good = Ticket {
        id: TicketId::new(8002),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(0),
        slot: SlotId::new(1),
        priority: Priority::High,
        timeline_signal: 0,
    };
    io_pool.submit(good).expect("submit");
    let (_wait_nanos, bytes) = io_pool
        .wait_tickets(&[good])
        .expect("a valid ticket after a failed one must still complete");
    assert_eq!(bytes, BUNDLE_BYTES as u64);
}

/// `L165.E.2`: desktop positional-read stores get twice the planned workers (split transfers keep
/// three workers busy per miss), while mobile devices, mapped stores, and single-worker plans keep
/// the planned count.
#[test]
fn test_io_worker_count_doubles_only_for_pread_stores() {
    let temp = create_synthetic_expert_safetensors(1, 2).expect("synthetic safetensors");
    let mapped = ExpertStore::new(Arc::new(SafeTensors::open(&temp.path).expect("mmap open")));
    let pread = pread_store(&temp.path);
    let expected_pread_3 = if cfg!(any(target_os = "ios", target_os = "android")) {
        3
    } else {
        6
    };
    assert_eq!(flm_stream::io::io_worker_count(&pread, 3), expected_pread_3);
    assert_eq!(flm_stream::io::io_worker_count(&pread, 1), 1);
    assert_eq!(flm_stream::io::io_worker_count(&mapped, 4), 4);
}

#[test]
fn test_timeline_gate_prefetch_waits_for_payload_and_large_window_repairs() {
    let num_experts = 48;
    let num_slots = 48;
    let temp = create_synthetic_expert_safetensors(1, num_experts).expect("synthetic safetensors");
    write_position_pattern(&temp.path);
    let mapped = ExpertStore::new(Arc::new(SafeTensors::open(&temp.path).expect("mmap open")));
    let store = pread_store(&temp.path);
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(num_slots, BUNDLE_BYTES).expect("host slot pool"));
    let io_pool = Arc::new(IoPool::new(store, Arc::clone(&slot_pool), 2));
    io_pool.attach_upload_gate(Arc::new(flm_stream::UploadTimelineGate::new_host()));

    let options = flm_stream::options::StreamOptions {
        slots: num_slots,
        prefetch_depth: 2,
        ..flm_stream::options::StreamOptions::default()
    };
    let mut coordinator = flm_stream::prefetch::PrefetchCoordinator::new(
        ResidencyManager::new_with_topology(num_slots, &[num_experts]),
        Arc::clone(&io_pool),
        Arc::clone(&slot_pool),
        &options,
    );

    let layer0 = LayerIdx::new(0);
    let prefetched_experts: Vec<ExpertId> = (0..8).map(ExpertId::new).collect();
    let scheduled = coordinator
        .submit_speculative_bundles(&[(0usize, prefetched_experts.as_slice())])
        .expect("submit_speculative_bundles must succeed");
    assert_eq!(scheduled, 8);

    coordinator
        .complete_layer_prefetches(layer0)
        .expect("complete_layer_prefetches must wait on IoPool even with upload_gate attached");

    let wait_calls = io_pool
        .call_log()
        .iter()
        .filter(|c| matches!(c, flm_stream::IoPoolCall::WaitTickets { .. }))
        .count();
    assert!(
        wait_calls >= 1,
        "complete_layer_prefetches must CPU-wait on prefetch tickets even with upload_gate attached"
    );
    let mut expected = vec![0u8; BUNDLE_BYTES];
    let mut actual = vec![0u8; BUNDLE_BYTES];
    for exp_idx in 0..8 {
        let expert = ExpertId::new(exp_idx);
        let slot = coordinator
            .residency()
            .get_resident_slot(layer0, expert)
            .expect("prefetched expert must be resident");
        mapped
            .read_bundle_dynamic(layer0, expert, &mut expected)
            .expect("mapped read");
        slot_pool.read_slot(slot, &mut actual).expect("read_slot");
        assert!(
            actual == expected,
            "slot for prefetched expert {exp_idx} must match store payload after complete_layer_prefetches"
        );
    }

    let window_experts: Vec<ExpertId> = (8..48).map(ExpertId::new).collect();
    let pending = coordinator
        .begin_window_repairs(layer0, &window_experts)
        .expect("begin_window_repairs with 40 (> 32) experts must succeed");
    assert_eq!(pending.repair_count, 40);
    assert_eq!(pending.slot_count, 40);
    coordinator
        .complete_layer_repairs(&pending)
        .expect("complete_layer_repairs must complete all 40 tickets");
    assert_eq!(
        coordinator.residency().loading_count(),
        0,
        "zero tickets may remain orphaned in loading_keys after 40-expert window repair"
    );
}
