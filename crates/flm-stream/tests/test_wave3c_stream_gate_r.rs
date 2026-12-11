// verification-level: V5
//! Wave 3C Gate R (Red-Before-Green) verification tests for `flm-stream`.

use std::{
    collections::BTreeMap,
    sync::{Arc, RwLock},
    time::Duration,
};

use flm_common::{DType, ExpertId, LayerIdx, QuantScheme, Shape};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};
use flm_stream::{
    AlignedPageBuffer, DirectIoMode, DirectIoReader, ExpertStore, IoPool, PAGE_ALIGNMENT,
    PrefetchCoordinator, Priority, Residency, ResidencyManager, SlotId, StreamOptions, Ticket,
    TicketId, UploadTimelineGate, VulkanSlotPool,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn build_two_expert_store() -> Result<Arc<ExpertStore>, Box<dyn std::error::Error>> {
    let mut decls = Vec::new();
    let mut payloads = Vec::new();
    let w_bytes = vec![0x11_u8; 32];
    let sb_bytes = vec![0x00_u8; 8];
    for exp in 0..2usize {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let w_name = format!("model.layers.0.mlp.experts.{exp}.{proj}.weight");
            let s_name = format!("model.layers.0.mlp.experts.{exp}.{proj}.scales");
            let b_name = format!("model.layers.0.mlp.experts.{exp}.{proj}.biases");
            decls.push(DeclaredTensor::new(
                w_name.clone(),
                DType::U32,
                Shape::new(&[1, 8])?,
            )?);
            decls.push(DeclaredTensor::new(
                s_name.clone(),
                DType::BF16,
                Shape::new(&[1, 4])?,
            )?);
            decls.push(DeclaredTensor::new(
                b_name.clone(),
                DType::BF16,
                Shape::new(&[1, 4])?,
            )?);
            payloads.push((w_name, w_bytes.clone()));
            payloads.push((s_name, sb_bytes.clone()));
            payloads.push((b_name, sb_bytes.clone()));
        }
    }
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())?;
    for (name, bytes) in payloads {
        writer.write_tensor(&name, &bytes)?;
    }
    let receipt = writer.finish()?;
    assert!(!receipt.tensor_offsets.is_empty());
    let st = Arc::new(SafeTensors::from_bytes(buf)?);
    Ok(Arc::new(ExpertStore::new(st)))
}

#[test]
fn test_gate_r_direct_io_unpadded_eof_tail_and_dynamic_quant_scheme() -> TestResult {
    let dir = std::env::temp_dir().join(format!(
        "flm_wave3c_direct_io_eof_{}_{}",
        std::process::id(),
        flm_stream::next_global_ticket_id()
    ));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("unpadded_eof_f32.safetensors");

    let shape = Shape::new(&[1025])?;
    let decl = DeclaredTensor::new(
        "model.layers.0.mlp.experts.0.up_proj.weight",
        DType::F32,
        shape,
    )?;

    let vals: Vec<f32> = (0_u16..1025_u16)
        .map(|i| f32::from(i).mul_add(0.5_f32, 1.25_f32))
        .collect();
    let payload_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(payload_bytes.len(), 4100);

    let mut wrote = false;
    for pad_len in 0..PAGE_ALIGNMENT {
        let mut meta = BTreeMap::new();
        meta.insert("p".to_owned(), "x".repeat(pad_len));
        let mut cand = Vec::new();
        let mut w = SafeTensorsWriter::new(&mut cand, vec![decl.clone()], meta)?;
        w.write_tensor(
            "model.layers.0.mlp.experts.0.up_proj.weight",
            &payload_bytes,
        )?;
        let _r = w.finish()?;
        let prefix_arr: [u8; 8] = cand.get(..8).ok_or("missing 8B prefix")?.try_into()?;
        let hdr_len = usize::try_from(u64::from_le_bytes(prefix_arr))?;
        if (8 + hdr_len).rem_euclid(PAGE_ALIGNMENT) == 0 {
            std::fs::write(&path, &cand)?;
            wrote = true;
            break;
        }
    }
    assert!(wrote, "must construct 4096-aligned payload_base");

    let reader = DirectIoReader::open_with_mode(&path, DirectIoMode::Direct)?;
    let quant = reader.quant();
    let info = reader
        .tensor_info("model.layers.0.mlp.experts.0.up_proj.weight")
        .ok_or("missing tensor_info")?;
    let offset = reader.header().payload_base_u64 + info.data_offsets.0;
    assert_eq!(offset.rem_euclid(PAGE_ALIGNMENT as u64), 0);

    let mut aligned_buf = AlignedPageBuffer::new(payload_bytes.len())?;
    let read_res = reader.read_exact_at(offset, aligned_buf.as_mut_slice());
    std::fs::remove_dir_all(&dir)?;

    assert!(
        matches!(read_res, Ok(())),
        "Gate R: DirectIoReader bounce-tail read at unpadded EOF must succeed without UnexpectedEof: {read_res:?}"
    );
    assert_eq!(aligned_buf.as_slice(), payload_bytes.as_slice());
    assert_eq!(
        quant,
        QuantScheme::Plain { dtype: DType::F32 },
        "Gate R: DirectIoReader must derive QuantScheme::Plain(F32) from header, not hardcode Affine4Bit"
    );
    Ok(())
}

#[test]
fn test_gate_r_failed_repair_not_marked_resident_and_timeline_wraparound_safe() -> TestResult {
    let store = build_two_expert_store()?;
    let slot_pool: Arc<dyn flm_stream::SlotPool> = Arc::new(VulkanSlotPool::new(8, 256)?);
    let io_pool = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));
    let gate = Arc::new(UploadTimelineGate::new_host());
    io_pool.attach_upload_gate(Arc::clone(&gate));

    let residency = ResidencyManager::new(8);
    let shared = Arc::new(RwLock::new(ResidencyManager::new(8)));
    let opts = StreamOptions {
        slots: 8,
        ..StreamOptions::default()
    };
    let mut coord = PrefetchCoordinator::new(
        residency,
        Arc::clone(&io_pool),
        Arc::clone(&slot_pool),
        &opts,
    );
    coord.set_shared_residency(Arc::clone(&shared), 77_u64);

    let pending = coord.begin_layer_repairs(LayerIdx::new(0), &[ExpertId::new(99)])?;
    assert_eq!(pending.repair_count, 1);

    match coord.stage_timeline_pending_repairs(&pending) {
        Ok(_target) => {}
        Err(flm_stream::StreamError::IoTask(_)) => {}
        Err(other) => return Err(Box::new(other)),
    }

    std::thread::sleep(Duration::from_millis(40));
    coord.settle_in_flight_tickets();

    assert_eq!(
        gate.current_value(),
        0,
        "Gate R: failed I/O transfer must NEVER signal UploadTimelineGate onto uninitialized slot memory"
    );
    assert_eq!(
        coord.residency().peek(LayerIdx::new(0), ExpertId::new(99)),
        Residency::Absent,
        "Gate R: failed I/O transfer must NEVER leave the corrupt slot marked Resident in coordinator"
    );
    let shared_peek = shared
        .read()
        .map_err(|e| format!("shared lock poisoned: {e}"))?
        .peek(LayerIdx::new(0), ExpertId::new(99));
    assert_eq!(
        shared_peek,
        Residency::Absent,
        "Gate R: failed I/O transfer must NEVER publish Resident into shared_residency"
    );

    let io2 = Arc::new(IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 1));
    let gate2 = Arc::new(UploadTimelineGate::new_host());
    io2.attach_upload_gate(Arc::clone(&gate2));

    let mut blockers = Vec::with_capacity(32);
    for idx in 0..32usize {
        blockers.push(Ticket {
            id: TicketId::new(100 + (idx as u64)),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(0),
            slot: SlotId::new(idx.rem_euclid(6)),
            priority: Priority::High,
            timeline_signal: 0,
        });
    }
    let t1 = Ticket {
        id: TicketId::new(10),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(0),
        slot: SlotId::new(6),
        priority: Priority::Normal,
        timeline_signal: 0,
    };
    for &b in &blockers {
        io2.submit(b)?;
    }
    io2.submit(t1)?;
    let target = io2.attach_timeline_to_deferred_tickets(std::slice::from_ref(&t1), None)?;
    assert!(target > 0);

    let t_alias = Ticket {
        id: TicketId::new(10 + 4096),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(1),
        slot: SlotId::new(7),
        priority: Priority::Normal,
        timeline_signal: 0,
    };
    io2.submit(t_alias)?;

    let _b_stats = io2.wait_tickets(&blockers)?;
    let _t_stats = io2.wait_tickets(&[t1, t_alias])?;
    assert!(
        gate2.current_value() >= target,
        "Gate R: slab wraparound ticket (id + 4096) wiped deferred_timeline_signal! gate={} < target={target}",
        gate2.current_value()
    );
    Ok(())
}

#[test]
fn test_gate_r_shared_residency_concurrent_session_pin_and_slot_preservation() -> TestResult {
    let slot_pool: Arc<dyn flm_stream::SlotPool> = Arc::new(VulkanSlotPool::new(8, 256)?);
    let shared = Arc::new(RwLock::new(ResidencyManager::new(8)));
    let opts = StreamOptions {
        slots: 8,
        ..StreamOptions::default()
    };

    let mut coord_a = PrefetchCoordinator::with_optional_io(
        ResidencyManager::new(8),
        None,
        Arc::clone(&slot_pool),
        &opts,
    );
    let mut coord_b = PrefetchCoordinator::with_optional_io(
        ResidencyManager::new(8),
        None,
        Arc::clone(&slot_pool),
        &opts,
    );
    coord_a.set_shared_residency(Arc::clone(&shared), 101_u64);
    coord_b.set_shared_residency(Arc::clone(&shared), 202_u64);

    let ticket_b = coord_b
        .residency_mut()
        .request_single(LayerIdx::new(0), ExpertId::new(3), Priority::High)?
        .ok_or("missing ticket B")?;
    coord_b.residency_mut().complete_ticket(ticket_b);
    coord_b.pin_for_session(202_u64, LayerIdx::new(0), ExpertId::new(3));
    coord_b.sync_to_shared_residency();

    let ticket_a = coord_a
        .residency_mut()
        .request_single(LayerIdx::new(0), ExpertId::new(1), Priority::High)?
        .ok_or("missing ticket A")?;
    let ticket_a2 = if ticket_a.slot == ticket_b.slot {
        let extra = coord_a
            .residency_mut()
            .request_single(LayerIdx::new(0), ExpertId::new(2), Priority::High)?
            .ok_or("missing ticket A2")?;
        coord_a.residency_mut().cancel_ticket(ticket_a);
        extra
    } else {
        ticket_a
    };
    coord_a.residency_mut().complete_ticket(ticket_a2);
    coord_a.pin_for_session(101_u64, ticket_a2.layer, ticket_a2.expert);
    coord_a.sync_to_shared_residency();

    let (beta_pinned, alpha_pinned, beta_state, alpha_state) = {
        let guard = shared.read().map_err(|e| format!("poisoned: {e}"))?;
        (
            guard.is_pinned_by_session(202_u64, LayerIdx::new(0), ExpertId::new(3)),
            guard.is_pinned_by_session(101_u64, ticket_a2.layer, ticket_a2.expert),
            guard.peek(LayerIdx::new(0), ExpertId::new(3)),
            guard.peek(ticket_a2.layer, ticket_a2.expert),
        )
    };
    assert!(
        beta_pinned,
        "Gate R: Session A sync_to_shared_residency clobbered Session B's active pin!"
    );
    assert!(
        alpha_pinned,
        "Gate R: Session A pin must be present in shared_residency!"
    );
    assert!(
        matches!(beta_state, Residency::Resident(_)),
        "Gate R: Session A sync_to_shared_residency clobbered Session B's resident expert!"
    );
    assert!(
        matches!(alpha_state, Residency::Resident(_)),
        "Gate R: Session A sync_from_shared_residency wiped Session A's own newly loaded resident expert!"
    );

    let mut coord_c = PrefetchCoordinator::with_optional_io(
        ResidencyManager::new(8),
        None,
        Arc::clone(&slot_pool),
        &opts,
    );
    coord_c.set_shared_residency(Arc::clone(&shared), 303_u64);
    coord_a.pin_for_session(101_u64, LayerIdx::new(0), ExpertId::new(3));
    let ticket_c = coord_c
        .residency_mut()
        .request_single(LayerIdx::new(0), ExpertId::new(5), Priority::High)?
        .ok_or("missing ticket C")?;
    coord_c.residency_mut().complete_ticket(ticket_c);
    coord_c
        .residency_mut()
        .pin_for_session(303_u64, ticket_c.layer, ticket_c.expert);
    coord_c.sync_to_shared_residency();

    let (alpha_pin2, beta_pin2, gamma_pin2, gamma_state) = {
        let guard2 = shared.read().map_err(|e| format!("poisoned: {e}"))?;
        (
            guard2.is_pinned_by_session(101_u64, LayerIdx::new(0), ExpertId::new(3)),
            guard2.is_pinned_by_session(202_u64, LayerIdx::new(0), ExpertId::new(3)),
            guard2.is_pinned_by_session(303_u64, ticket_c.layer, ticket_c.expert),
            guard2.peek(ticket_c.layer, ticket_c.expert),
        )
    };
    assert!(
        alpha_pin2,
        "Gate R: Stale-base sync_to_shared_residency from Session C clobbered Session A's pin!"
    );
    assert!(
        beta_pin2,
        "Gate R: Stale-base sync_to_shared_residency from Session C clobbered Session B's pin!"
    );
    assert!(
        gamma_pin2,
        "Gate R: Session C's pin must be merged into shared_residency!"
    );
    assert!(
        matches!(gamma_state, Residency::Resident(_)),
        "Gate R: Session C's resident expert must be merged into shared_residency!"
    );
    Ok(())
}

#[test]
fn test_gate_r_2q_eviction_select_nth_parity_and_linear_scaling() -> TestResult {
    let mut mgr = ResidencyManager::new_with_topology(2048, &[128; 16]);
    for slot_idx in 0..2048usize {
        let layer = LayerIdx::new(slot_idx.rem_euclid(16));
        let expert = ExpertId::new(slot_idx.div_euclid(16).rem_euclid(128));
        let slot = SlotId::new(slot_idx);
        mgr.mark_resident(layer, expert, slot);
        let extra_touches = (slot_idx * 7).rem_euclid(13);
        for _ in 0..extra_touches {
            mgr.touch_slot_public(slot);
        }
    }
    let t0 = std::time::Instant::now();
    let evicted = mgr.evict()?;
    let elapsed = t0.elapsed();
    assert!(
        elapsed < Duration::from_millis(200),
        "Gate R: 2Q eviction over 2,048 slots took {elapsed:?} (must be O(S), not O(S^2))"
    );
    assert!(evicted.get() < 2048);
    Ok(())
}

#[test]
fn test_gate_r_round2_aligned_page_buffer_zero_init_and_overflow_rejected() -> TestResult {
    assert!(
        matches!(AlignedPageBuffer::new(usize::MAX), Err(_err)),
        "Gate R: AlignedPageBuffer::new(usize::MAX) must return Err without overflow panic"
    );
    assert!(
        matches!(AlignedPageBuffer::new(usize::MAX - 7), Err(_err)),
        "Gate R: AlignedPageBuffer::new(usize::MAX - 7) must return Err without overflow panic"
    );

    let mut dirty = AlignedPageBuffer::new(PAGE_ALIGNMENT)?;
    dirty.as_mut_slice().fill(0xA5);
    assert!(dirty.as_slice().iter().all(|&b| b == 0xA5));
    drop(dirty);

    let fresh = AlignedPageBuffer::new(PAGE_ALIGNMENT)?;
    assert!(
        fresh.as_slice().iter().all(|&b| b == 0),
        "Gate R: AlignedPageBuffer::new must zero-initialize memory so as_slice never reads uninitialized bytes"
    );
    Ok(())
}

#[test]
fn test_gate_r_round2_ticket_slab_16_way_saturation_never_overwrites_pending() -> TestResult {
    let store = build_two_expert_store()?;
    let slot_pool: Arc<dyn flm_stream::SlotPool> = Arc::new(VulkanSlotPool::new(32, 256)?);
    let inline_pool = IoPool::new(Arc::clone(&store), Arc::clone(&slot_pool), 0);

    let mut colliding = Vec::with_capacity(16);
    for way in 0..16usize {
        let way_u64 = u64::try_from(way)?;
        let ticket = Ticket {
            id: TicketId::new(17 + way_u64 * 4096),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(way % 2),
            slot: SlotId::new(way),
            priority: Priority::High,
            timeline_signal: 0,
        };
        inline_pool.submit(ticket)?;
        colliding.push(ticket);
    }

    // 17th colliding ticket in the same 0-worker bucket MUST return Err rather than clobbering way 0!
    let overflow_ticket = Ticket {
        id: TicketId::new(17 + 16 * 4096),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(0),
        slot: SlotId::new(16),
        priority: Priority::High,
        timeline_signal: 0,
    };
    let sat_res = inline_pool.submit(overflow_ticket);
    assert!(
        matches!(sat_res, Err(_err)),
        "Gate R: 17th colliding Pending ticket in 0-worker bucket must return Err instead of overwriting live way 0"
    );

    // Every one of the 16 in-flight Pending tickets must still be intact (zero TicketEvicted!).
    let (_elapsed, bytes) = inline_pool.wait_tickets(&colliding)?;
    assert_eq!(bytes, 16 * 256);
    Ok(())
}
