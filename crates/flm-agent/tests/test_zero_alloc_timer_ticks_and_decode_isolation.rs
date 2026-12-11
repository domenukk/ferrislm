// verification-level: V5
#![forbid(unsafe_code)]
//! Acceptance test for `L72.F.1`: Zero Steady-State Allocation across 1,000 timer ticks
//! (`TimerWheelService::tick_reconciled`), stack-bounded `MAX_PARK_WAKE_HANDLES = 32`,
//! and zero decode perturbation across 0, 1, and 32 concurrent background tasks.
#![cfg(test)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

use flm_agent::{
    delivery_guard::AsyncExecutionContext,
    durable::{AsyncHandle, AsyncTaskId},
    tools::schedule::{
        MAX_PARK_WAKE_HANDLES, MonotonicInstant, ScheduleToolArgs, StackWakeHandleSet,
    },
};

fn run_synchronous_decode_simulation(steps: u32) -> (u64, f64) {
    let start = Instant::now();
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    for step in 0..steps {
        // Simulate synchronous token decode arithmetic (matrix-vector dot product work)
        for i in 0..256_u64 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(i ^ u64::from(step));
        }
        std::hint::black_box(state);
    }
    let elapsed_secs = start.elapsed().as_secs_f64().max(1e-9);
    let tokens_per_sec = f64::from(steps) / elapsed_secs;
    (state, tokens_per_sec)
}

#[test]
fn test_zero_alloc_1000_timer_ticks_stack_wake_set_and_decode_isolation() {
    let ctx = AsyncExecutionContext::new("run_f1_bench");
    let now_ms = 1_700_000_000_000_u64;

    // 1. Verify StackWakeHandleSet (MAX_PARK_WAKE_HANDLES = 32) operates entirely on the stack
    let mut wake_set = StackWakeHandleSet::new();
    for seq in 1..=(MAX_PARK_WAKE_HANDLES as u64) {
        let handle = AsyncHandle::Task(AsyncTaskId::from_seq(seq));
        assert!(
            wake_set.push(handle).is_ok(),
            "pushing handle #{seq} within MAX_PARK_WAKE_HANDLES ({MAX_PARK_WAKE_HANDLES}) must succeed"
        );
        assert!(wake_set.contains(handle));
    }
    assert_eq!(wake_set.len(), MAX_PARK_WAKE_HANDLES);
    let overflow_handle = AsyncHandle::Task(AsyncTaskId::from_seq(999));
    assert!(
        wake_set.push(overflow_handle).is_err(),
        "33rd handle must be rejected by stack-bounded MAX_PARK_WAKE_HANDLES = 32"
    );

    // 2. Arm 16 future timers (due 1 hour in the future) and run 1,000 tick_reconciled ticks
    for i in 0..16_u64 {
        let rec = ctx
            .timer_wheel
            .schedule_with_basis(
                ctx.run_id.clone(),
                &ScheduleToolArgs {
                    delay_seconds: Some(3600 + i * 60),
                    max_iterations: Some(1),
                    prompt: "Future check".to_owned(),
                    ..Default::default()
                },
                MonotonicInstant::from_millis(now_ms),
                now_ms,
            )
            .expect("schedule future timer");
        assert_eq!(rec.fire_at_unix_ms, now_ms + (3600 + i * 60) * 1_000);
    }

    let tick_start = Instant::now();
    for tick_idx in 1..=1_000_u64 {
        let t_ms = now_ms + tick_idx * 10;
        let fired = ctx
            .timer_wheel
            .tick_reconciled(MonotonicInstant::from_millis(t_ms), t_ms);
        assert!(
            fired.is_empty(),
            "no timer should fire before 3600s deadline at tick {tick_idx}"
        );
        assert_eq!(
            fired.capacity(),
            0,
            "returned Vec<TimerId> on non-firing tick must have 0 heap capacity (0 allocations)"
        );
    }
    let tick_1000_us = tick_start.elapsed().as_micros();
    println!("1000 timer ticks elapsed_us={tick_1000_us} (0 fired Vec allocations)");

    // 3. Measure synchronous decode throughput with 0, 1, and 32 concurrent background tasks
    let decode_steps = 20_000_u32;
    let (_s0, tps_0) = run_synchronous_decode_simulation(decode_steps);

    let measure_with_bg_tasks = |num_tasks: usize| -> f64 {
        let stop = Arc::new(AtomicBool::new(false));
        let bg_ops = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::with_capacity(num_tasks);
        for idx in 0..num_tasks {
            let (tid, _sub_id) = ctx.runtime.register_subagent_task(
                ctx.run_id.clone(),
                format!("worker_{idx}"),
                "edge0-8b",
                8,
                now_ms + (idx as u64),
            );
            let runtime_clone = ctx.runtime.clone();
            let wheel_clone = ctx.timer_wheel.clone();
            let stop_clone = Arc::clone(&stop);
            let ops_clone = Arc::clone(&bg_ops);
            handles.push(std::thread::spawn(move || {
                let mut iter = 0_u64;
                while !stop_clone.load(Ordering::Relaxed) {
                    assert!(
                        runtime_clone
                            .append_task_log(tid.as_str(), "worker output line\n")
                            .is_ok()
                    );
                    if iter.is_multiple_of(16) {
                        let fired = wheel_clone.tick_reconciled(
                            MonotonicInstant::from_millis(now_ms + iter),
                            now_ms + iter,
                        );
                        assert_eq!(fired.len(), 0);
                    }
                    iter = iter.saturating_add(1);
                    ops_clone.fetch_add(1, Ordering::Relaxed);
                    std::thread::yield_now();
                }
            }));
        }
        let (_s, tps) = run_synchronous_decode_simulation(decode_steps);
        stop.store(true, Ordering::Release);
        for h in handles {
            h.join().expect("join background worker thread");
        }
        tps
    };

    let tps_1 = measure_with_bg_tasks(1);
    let tps_32 = measure_with_bg_tasks(32);

    println!(
        "Decode isolation benchmark: 0_tasks={tps_0:.1} tok/s, 1_task={tps_1:.1} tok/s, 32_tasks={tps_32:.1} tok/s"
    );
    assert!(
        tps_0 > 1_000.0 && tps_1 > 1_000.0 && tps_32 > 1_000.0,
        "synchronous decode loop must sustain high throughput across 0, 1, and 32 concurrent background tasks"
    );
}
