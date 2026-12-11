//! Worker-side timeline batch accounting (`L100.C.4`).
//!
//! A gated repair batch must stay gated until every one of its tickets has landed in the slot
//! pool: the GPU MoE dispatch that waits on the batch target reads those slots the moment the
//! timeline value is signalled. These tests replay worker completions in a chosen order through
//! the same `finish_ticket` path the IO worker threads use.

use std::sync::Arc;

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_safetensors::SafeTensors;

use super::{IoPool, TaskState, Ticket};
use crate::{
    slots::{SlotPool, VulkanSlotPool},
    store::ExpertStore,
    timeline_gate::UploadTimelineGate,
};

/// Smallest valid safetensors image: an 8-byte little-endian header length followed by an empty
/// JSON header padded with spaces to 8 bytes.
const EMPTY_SAFETENSORS_HEADER: &[u8; 8] = b"{}      ";

/// Slot count and bytes of the host slot pool backing the idle test `IoPool`.
const TEST_SLOTS: usize = 4;
const TEST_SLOT_BYTES: usize = 64;

/// An `IoPool` without worker threads plus a host upload gate attached to it.
fn idle_pool_with_gate() -> (IoPool, Arc<UploadTimelineGate>) {
    let mut image = (EMPTY_SAFETENSORS_HEADER.len() as u64)
        .to_le_bytes()
        .to_vec();
    image.extend_from_slice(EMPTY_SAFETENSORS_HEADER);
    let safetensors = SafeTensors::from_bytes(&image).expect("empty safetensors image parses");
    let store = Arc::new(ExpertStore::new(Arc::new(safetensors)));
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(TEST_SLOTS, TEST_SLOT_BYTES).expect("host slot pool"));
    let pool = IoPool::new(store, slot_pool, 0);
    let gate = Arc::new(UploadTimelineGate::new_host());
    pool.attach_upload_gate(Arc::clone(&gate));
    (pool, gate)
}

fn gated_ticket(id: u64, batch_target: u64) -> Ticket {
    Ticket::new(id, LayerIdx::new(0), ExpertId::new(0), SlotId::new(0))
        .with_timeline_signal(batch_target)
}

#[test]
fn worker_landings_release_a_batch_only_after_its_last_ticket() {
    let (pool, gate) = idle_pool_with_gate();
    pool.register_timeline_batch(&gate, 1, 4)
        .expect("register batch 1");
    let ctx = pool.worker_context_for_tests();
    for id in 0..3 {
        IoPool::finish_ticket(&ctx, &gated_ticket(100 + id, 1), TaskState::Completed);
        assert_eq!(
            gate.current_value(),
            0,
            "batch 1 was signalled after only {} of its 4 tickets landed",
            id + 1
        );
    }
    IoPool::finish_ticket(&ctx, &gated_ticket(103, 1), TaskState::Completed);
    assert_eq!(
        gate.current_value(),
        1,
        "batch 1 must signal once all 4 tickets landed"
    );
}

#[test]
fn worker_landings_never_count_against_another_batch() {
    let (pool, gate) = idle_pool_with_gate();
    // Batch 3 (`2 * 2 - 1`) is the value a stage-1 sub-bundle signal of batch 2 aliases onto.
    pool.register_timeline_batch(&gate, 1, 1)
        .expect("register batch 1");
    pool.register_timeline_batch(&gate, 2, 1)
        .expect("register batch 2");
    pool.register_timeline_batch(&gate, 3, 2)
        .expect("register batch 3");
    let ctx = pool.worker_context_for_tests();

    IoPool::finish_ticket(&ctx, &gated_ticket(200, 1), TaskState::Completed);
    IoPool::finish_ticket(&ctx, &gated_ticket(201, 2), TaskState::Completed);
    assert_eq!(gate.current_value(), 2, "batches 1 and 2 have fully landed");

    IoPool::finish_ticket(&ctx, &gated_ticket(202, 3), TaskState::Completed);
    assert_eq!(
        gate.current_value(),
        2,
        "batch 3 still has a ticket in flight and must stay gated"
    );
    IoPool::finish_ticket(&ctx, &gated_ticket(203, 3), TaskState::Completed);
    assert_eq!(gate.current_value(), 3);
}

#[test]
fn out_of_order_batches_signal_in_target_order() {
    let (pool, gate) = idle_pool_with_gate();
    pool.register_timeline_batch(&gate, 1, 2)
        .expect("register batch 1");
    pool.register_timeline_batch(&gate, 2, 1)
        .expect("register batch 2");
    let ctx = pool.worker_context_for_tests();

    IoPool::finish_ticket(&ctx, &gated_ticket(300, 2), TaskState::Completed);
    assert_eq!(
        gate.current_value(),
        0,
        "batch 2 landed first but batch 1 is still in flight; a timeline value releases every \
         earlier value too"
    );
    IoPool::finish_ticket(&ctx, &gated_ticket(301, 1), TaskState::Completed);
    assert_eq!(
        gate.current_value(),
        0,
        "batch 1 still has a ticket in flight"
    );
    IoPool::finish_ticket(&ctx, &gated_ticket(302, 1), TaskState::Completed);
    assert_eq!(
        gate.current_value(),
        2,
        "both batches are released together, in order"
    );
}

#[test]
fn split_pread_ticket_signals_timeline_batch_only_after_last_part() {
    use std::io::Write;

    use flm_safetensors::{ByteSource, FilePreadSource};

    let st_path = std::env::temp_dir().join(format!(
        "flm_split_pread_timeline_{}.safetensors",
        std::process::id()
    ));
    // 3 projections × (32B weight + 16B scales + 16B biases) = 192B contiguous bundle.
    let header_json = concat!(
        r#"{"model.layers.0.mlp.experts.0.up_proj.weight":{"dtype":"U32","shape":[8,1],"data_offsets":[0,32]},"#,
        r#""model.layers.0.mlp.experts.0.up_proj.scales":{"dtype":"BF16","shape":[8,1],"data_offsets":[32,48]},"#,
        r#""model.layers.0.mlp.experts.0.up_proj.biases":{"dtype":"BF16","shape":[8,1],"data_offsets":[48,64]},"#,
        r#""model.layers.0.mlp.experts.0.gate_proj.weight":{"dtype":"U32","shape":[8,1],"data_offsets":[64,96]},"#,
        r#""model.layers.0.mlp.experts.0.gate_proj.scales":{"dtype":"BF16","shape":[8,1],"data_offsets":[96,112]},"#,
        r#""model.layers.0.mlp.experts.0.gate_proj.biases":{"dtype":"BF16","shape":[8,1],"data_offsets":[112,128]},"#,
        r#""model.layers.0.mlp.experts.0.down_proj.weight":{"dtype":"U32","shape":[8,1],"data_offsets":[128,160]},"#,
        r#""model.layers.0.mlp.experts.0.down_proj.scales":{"dtype":"BF16","shape":[8,1],"data_offsets":[160,176]},"#,
        r#""model.layers.0.mlp.experts.0.down_proj.biases":{"dtype":"BF16","shape":[8,1],"data_offsets":[176,192]}}"#,
    );
    let mut header_bytes = header_json.as_bytes().to_vec();
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let expected_payload: Vec<u8> = (0u8..192u8).map(|b| b.wrapping_mul(7) ^ 0x5A).collect();
    {
        let mut f = std::fs::File::create(&st_path).expect("create safetensors");
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .expect("write header len");
        f.write_all(&header_bytes).expect("write header");
        f.write_all(&expected_payload).expect("write payload");
    }

    let pread_src = FilePreadSource::open(&st_path).expect("open FilePreadSource");
    assert!(
        pread_src.as_slice().is_none(),
        "FilePreadSource must be non-mapped"
    );
    let safetensors = SafeTensors::from_source(Box::new(pread_src)).expect("parse safetensors");
    let store = Arc::new(ExpertStore::new(Arc::new(safetensors)));
    let slot_pool = Arc::new(VulkanSlotPool::new_host(2, 256).expect("host slot pool"));
    let pool_dyn: Arc<dyn SlotPool> = slot_pool.clone();
    let pool = IoPool::new(Arc::clone(&store), pool_dyn, 0);
    let gate = Arc::new(UploadTimelineGate::new_host());
    pool.attach_upload_gate(Arc::clone(&gate));
    pool.register_timeline_batch(&gate, 1, 1)
        .expect("register batch 1");

    let mut ctx = pool.worker_context_for_tests();
    ctx.num_workers = 3;
    let t = Ticket::with_priority(
        501,
        LayerIdx::new(0),
        ExpertId::new(0),
        SlotId::new(0),
        crate::residency::Priority::High,
    )
    .with_timeline_signal(1);
    assert!(
        IoPool::try_split_ticket(&ctx, &t),
        "timeline-gated pread ticket must split across workers"
    );
    assert_eq!(
        gate.current_value(),
        0,
        "batch must NOT signal after only span 0 completed"
    );

    let super::parts::IoTask::Part {
        ticket: t1,
        span_idx: s1,
    } = ctx.high_queue.pop().expect("queued span 1")
    else {
        panic!("expected IoTask::Part for span 1");
    };
    IoPool::run_part_task(&ctx, &t1, s1);
    assert_eq!(
        gate.current_value(),
        0,
        "batch must NOT signal after 2 of 3 spans completed"
    );

    let super::parts::IoTask::Part {
        ticket: t2,
        span_idx: s2,
    } = ctx.high_queue.pop().expect("queued span 2")
    else {
        panic!("expected IoTask::Part for span 2");
    };
    IoPool::run_part_task(&ctx, &t2, s2);
    assert_eq!(
        gate.current_value(),
        1,
        "batch must signal strictly once after the 3rd span lands"
    );

    let mut landed = vec![0u8; 192];
    slot_pool
        .read_slot(SlotId::new(0), &mut landed)
        .expect("read_slot");
    std::fs::remove_file(&st_path).expect("remove temp safetensors");
    assert_eq!(
        landed, expected_payload,
        "coalesced split pread spans must populate the exact bundle bytes"
    );
}
