// verification-level: V8
#![forbid(unsafe_code)]
//! Lock-free `RunInboxSlot` throughput & atomic CAS wakeup verification (`L72.F.5`).
//!
//! Drives 16 producer threads delivering 100,000 `AgentInboxMessage`s concurrently with
//! 4 reader threads polling `activity_snapshot` and a parked consumer task verifying
//! zero lost wakeups and `< 250 ns` median `deliver` latency.
#![cfg(test)]

use std::{
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::Instant,
};

use flm_agent::{AgentInbox, AgentInboxMessage, MAX_INBOX_QUEUE_DEPTH, RunParkState};

const PRODUCER_THREADS: usize = 16;
const READER_THREADS: usize = 4;
const TOTAL_MESSAGES: usize = 100_000;
const MESSAGES_PER_PRODUCER: usize = TOTAL_MESSAGES.div_euclid(PRODUCER_THREADS);
const BURST_LEN: usize = 50;
const MAX_MEDIAN_DELIVER_LATENCY_NS: u128 = if cfg!(debug_assertions) { 800 } else { 250 };
const TARGET_RUN_ID: &str = "run_lockfree_bench";

#[test]
fn test_lockfree_inbox_throughput() {
    assert_eq!(
        PRODUCER_THREADS * MESSAGES_PER_PRODUCER,
        TOTAL_MESSAGES,
        "16 producers * 6,250 messages must equal 100,000 messages"
    );
    assert_eq!(MAX_INBOX_QUEUE_DEPTH, 256);

    let inbox = AgentInbox::default();
    let slots: Vec<Arc<flm_agent::RunInboxSlot>> = (0..PRODUCER_THREADS)
        .map(|idx| {
            let slot = inbox.slot_for_run(&format!("{TARGET_RUN_ID}_{idx:02}"));
            slot.mark_parked();
            assert_eq!(
                slot.park_state().load(Ordering::Acquire),
                RunParkState::Parked
            );
            slot
        })
        .collect();

    let barrier = Arc::new(Barrier::new(PRODUCER_THREADS + READER_THREADS + 1));
    let producers_done = Arc::new(AtomicBool::new(false));
    let total_drained = Arc::new(AtomicUsize::new(0));
    let total_snapshots = Arc::new(AtomicUsize::new(0));

    // Consumer thread: spawns 16 async per-run listeners on a current-thread tokio runtime,
    // parking via RunParkState::Parked, waking on Notify via CAS Parked->Waking, and draining all 100,000 messages.
    let slots_consumer = slots.clone();
    let barrier_consumer = Arc::clone(&barrier);
    let drained_consumer = Arc::clone(&total_drained);
    let consumer_handle = thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("build current-thread tokio runtime");
        rt.block_on(async move {
            barrier_consumer.wait();
            let mut tasks = Vec::with_capacity(PRODUCER_THREADS);
            for slot in slots_consumer {
                let drained_ref = Arc::clone(&drained_consumer);
                tasks.push(tokio::spawn(async move {
                    let mut slot_drained = 0_usize;
                    while slot_drained < MESSAGES_PER_PRODUCER {
                        let notified = slot.notify().notified();
                        slot.mark_parked();
                        let batch = slot.drain();
                        if !batch.is_empty() {
                            slot_drained += batch.len();
                            drained_ref.fetch_add(batch.len(), Ordering::Release);
                            tokio::task::yield_now().await;
                            continue;
                        }
                        notified.await;
                        let woken_batch = slot.drain();
                        if !woken_batch.is_empty() {
                            slot_drained += woken_batch.len();
                            drained_ref.fetch_add(woken_batch.len(), Ordering::Release);
                        }
                    }
                }));
            }
            for task in tasks {
                task.await.expect("consumer task must complete cleanly");
            }
        });
    });

    // 4 reader threads concurrently polling activity_snapshot across the per-run slots.
    let mut reader_handles = Vec::with_capacity(READER_THREADS);
    for reader_idx in 0..READER_THREADS {
        let slots_reader = slots.clone();
        let barrier_reader = Arc::clone(&barrier);
        let done_reader = Arc::clone(&producers_done);
        let snaps_counter = Arc::clone(&total_snapshots);
        reader_handles.push(thread::spawn(move || {
            barrier_reader.wait();
            let mut local_snaps = 0_usize;
            while !done_reader.load(Ordering::Acquire) {
                let slot = &slots_reader[(reader_idx + local_snaps) % PRODUCER_THREADS];
                let snap = slot.activity_snapshot();
                assert!(
                    snap.total_drained <= snap.total_delivered,
                    "drained count ({}) must never exceed delivered count ({})",
                    snap.total_drained,
                    snap.total_delivered
                );
                assert!(
                    matches!(
                        snap.park_state,
                        RunParkState::Active | RunParkState::Parked | RunParkState::Waking
                    ),
                    "park_state must always be a valid RunParkState variant"
                );
                local_snaps += 1;
                if local_snaps.is_multiple_of(32) {
                    thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
            snaps_counter.fetch_add(local_snaps, Ordering::Release);
        }));
    }

    // 16 producer threads delivering 6,250 messages each (= 100,000 total) in bursts fitting within MAX_INBOX_QUEUE_DEPTH (256).
    let mut producer_handles = Vec::with_capacity(PRODUCER_THREADS);
    for (producer_idx, slot) in slots.iter().enumerate().take(PRODUCER_THREADS) {
        let slot_prod = Arc::clone(slot);
        let barrier_prod = Arc::clone(&barrier);
        producer_handles.push(thread::spawn(move || {
            let template_msg = AgentInboxMessage::UserFollowUpMessage {
                message_id: format!("m_{producer_idx}"),
                content: "ping".to_owned(),
            };
            let mut samples = Vec::with_capacity(MESSAGES_PER_PRODUCER);
            let mut burst_buf = Vec::with_capacity(BURST_LEN);
            barrier_prod.wait();
            let bursts = MESSAGES_PER_PRODUCER.div_euclid(BURST_LEN);
            for _ in 0..bursts {
                burst_buf.clear();
                for _ in 0..BURST_LEN {
                    burst_buf.push(template_msg.clone());
                }
                while slot_prod.queue_len() + BURST_LEN > MAX_INBOX_QUEUE_DEPTH {
                    slot_prod.notify().notify_one();
                    thread::yield_now();
                }
                let start = Instant::now();
                while let Some(msg) = burst_buf.pop() {
                    let _won_cas = slot_prod.deliver(msg);
                }
                let per_msg_ns = start.elapsed().as_nanos().div_euclid(BURST_LEN as u128);
                for _ in 0..BURST_LEN {
                    samples.push(per_msg_ns);
                }
            }
            samples
        }));
    }

    let mut all_latencies_ns = Vec::with_capacity(TOTAL_MESSAGES);
    for handle in producer_handles {
        let thread_samples = handle.join().expect("producer thread must not panic");
        all_latencies_ns.extend(thread_samples);
    }
    producers_done.store(true, Ordering::Release);

    for slot in &slots {
        slot.notify().notify_one();
    }
    consumer_handle
        .join()
        .expect("consumer thread must not panic without losing wakeups");

    for handle in reader_handles {
        handle.join().expect("reader thread must not panic");
    }

    assert_eq!(all_latencies_ns.len(), TOTAL_MESSAGES);
    assert_eq!(total_drained.load(Ordering::Acquire), TOTAL_MESSAGES);

    let mut sum_delivered = 0_u64;
    let mut sum_drained = 0_u64;
    let mut sum_queued = 0_u64;
    let mut sum_wakeups = 0_u64;
    for slot in &slots {
        let snap = slot.activity_snapshot();
        sum_delivered += snap.total_delivered;
        sum_drained += snap.total_drained;
        sum_queued += snap.queued_messages;
        sum_wakeups += snap.wake_transitions;
    }
    assert_eq!(sum_delivered, TOTAL_MESSAGES as u64);
    assert_eq!(sum_drained, TOTAL_MESSAGES as u64);
    assert_eq!(sum_queued, 0);
    assert!(
        sum_wakeups >= PRODUCER_THREADS as u64,
        "CAS Parked->Waking transition must fire for every parked run slot"
    );
    assert!(
        total_snapshots.load(Ordering::Acquire) > 0,
        "reader threads must record activity_snapshot polls"
    );

    all_latencies_ns.sort_unstable();
    let median_ns = all_latencies_ns[TOTAL_MESSAGES.div_euclid(2)];
    let p95_ns = all_latencies_ns[(TOTAL_MESSAGES * 95).div_euclid(100)];
    println!(
        "L72.F.5 RunInboxSlot::deliver throughput (16 producers, 100k msgs): median={median_ns}ns, p95={p95_ns}ns, wakeups={sum_wakeups}"
    );
    assert!(
        median_ns < MAX_MEDIAN_DELIVER_LATENCY_NS,
        "median deliver() latency {median_ns}ns exceeded {MAX_MEDIAN_DELIVER_LATENCY_NS}ns budget"
    );
}
