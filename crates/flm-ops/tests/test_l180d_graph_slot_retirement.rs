// verification-level: V5
//! Real GPU verification of [`flm_ops::graph::gpu::GpuGraphCore`] deferred slot retirement
//! (`L180.D`) on physical Vulkan and WebGPU backends.
//!
//! Exercises:
//! 1. Non-blocking `abort()` and expired [`Deadline`] `try_take()` parking in-flight GPU slots
//!    (`retire_slot_when_complete`) instead of prematurely reusing or overwriting buffers still
//!    referenced by queued GPU dispatches.
//! 2. Isolation of concurrent live submissions allocated onto distinct slots while retiring slots
//!    remain held behind an active Vulkan timeline semaphore.
//! 3. Completion reclamation via `poll_retiring_slots()` and subsequent zero-growth reuse of the
//!    reclaimed slots with numerical parity against the CPU prerouter reference.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use flm_ops::{
    graph::{PrerouterWeights, gpu::GpuGraphCore},
    kernels::prerouter::{PrerouterCpuInputs, prerouter_cpu},
};
use graph_device::{Deadline, GraphError, Ticket};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const TEST_FEAT_DIM: usize = 64;
const TEST_HIDDEN_DIM: usize = 32;
const TEST_NUM_EXPERTS: usize = 16;
const INITIAL_SLOT_POOL_SIZE: usize = 4;
const LOGIT_ABS_TOL: f32 = 1e-4;
const SHORT_DEADLINE_MS: u64 = 2;
const DEADLINE_EXPIRY_SLEEP_MS: u64 = 5;
const COMPLETION_TIMEOUT_MS: u64 = 5_000;
const POLL_BACKOFF_US: u64 = 200;

fn build_test_weights() -> Result<Arc<PrerouterWeights>, GraphError> {
    let make_matrix = |rows: usize, cols: usize, phase: usize, scale: f32| -> Vec<f32> {
        let total = rows * cols;
        (0..total)
            .map(|idx| {
                let mixed = idx.wrapping_mul(17).wrapping_add(phase.wrapping_mul(31)) % 29;
                let signed = (match i16::try_from(mixed).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                }) - 14;
                f32::from(signed) * scale
            })
            .collect()
    };
    let w_init = make_matrix(TEST_NUM_EXPERTS, TEST_FEAT_DIM, 1, 0.02);
    let w_fc1 = make_matrix(TEST_HIDDEN_DIM, TEST_FEAT_DIM, 3, 0.03);
    let w_fc2 = make_matrix(TEST_NUM_EXPERTS, TEST_HIDDEN_DIM, 7, 0.025);
    Ok(Arc::new(PrerouterWeights::new(
        TEST_FEAT_DIM,
        TEST_HIDDEN_DIM,
        TEST_NUM_EXPERTS,
        w_init,
        w_fc1,
        w_fc2,
    )?))
}

fn make_input_vector(seed: usize) -> Vec<f32> {
    (0..TEST_FEAT_DIM)
        .map(|idx| {
            let bucket = idx.wrapping_mul(13).wrapping_add(seed.wrapping_mul(19)) % 23;
            let signed = (match i16::try_from(bucket).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 11;
            f32::from(signed) * 0.1
        })
        .collect()
}

fn cpu_prerouter_reference(weights: &PrerouterWeights, input: &[f32]) -> Vec<f32> {
    let mut logits = vec![0.0_f32; weights.num_experts];
    let mut cpu_inputs = PrerouterCpuInputs {
        in_feats: input,
        w_init: &weights.w_init,
        w_fc1: &weights.w_fc1,
        w_fc2: &weights.w_fc2,
        feat_dim: weights.feat_dim,
        hidden_dim: weights.hidden_dim,
        num_experts: weights.num_experts,
        out_logits: &mut logits,
    };
    prerouter_cpu(&mut cpu_inputs);
    logits
}

fn assert_logits_close(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: logit length");
    for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (got - want).abs();
        assert!(
            got.is_finite() && diff <= LOGIT_ABS_TOL,
            "{label}: logit[{idx}] got {got}, expected {want} (diff {diff} > {LOGIT_ABS_TOL})"
        );
    }
}

fn wait_ticket_output(core: &GpuGraphCore, ticket: Ticket) -> TestResult<Vec<f32>> {
    let start = Instant::now();
    let timeout = Duration::from_millis(COMPLETION_TIMEOUT_MS);
    loop {
        if let Some(output) = core.try_take(ticket)? {
            return Ok(output);
        }
        if start.elapsed() >= timeout {
            return Err(format!("timed out waiting for GPU graph ticket {ticket:?}").into());
        }
        thread::sleep(Duration::from_micros(POLL_BACKOFF_US));
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
struct TimelineReleaseGuard<'a> {
    sem: &'a gpu_compute::vulkan::TimelineSemaphore,
    target: u64,
    signaled: bool,
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
impl<'a> TimelineReleaseGuard<'a> {
    const fn new(sem: &'a gpu_compute::vulkan::TimelineSemaphore, target: u64) -> Self {
        Self {
            sem,
            target,
            signaled: false,
        }
    }

    fn release(&mut self) -> Result<(), gpu_compute::vulkan::Error> {
        if !self.signaled {
            self.signaled = true;
            self.sem.signal(self.target)?;
        }
        Ok(())
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
impl Drop for TimelineReleaseGuard<'_> {
    fn drop(&mut self) {
        if !self.signaled {
            self.signaled = true;
            if let Err(err) = self.sem.signal(self.target) {
                tracing::warn!(error = %err, "failed to signal timeline release guard on drop");
            }
        }
    }
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_vulkan_gpu_graph_core_deferred_slot_retirement_and_reclamation() -> TestResult {
    const GATE_RELEASE_VALUE: u64 = 1;
    const SENTINEL_WORD: u32 = 0x5A5A_C3C3;

    let ctx = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan unavailable; skipping GpuGraphCore retirement test");
            return Ok(());
        }
    };
    let Ok(gate_sem) = ctx.timeline_semaphore(0) else {
        tracing::warn!("Timeline semaphores unavailable; skipping GpuGraphCore retirement test");
        return Ok(());
    };

    let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(ctx.clone());
    let weights = build_test_weights()?;
    let core = GpuGraphCore::new(Arc::clone(&dev), Arc::clone(&weights))?;
    assert_eq!(core.slot_count(), INITIAL_SLOT_POOL_SIZE);
    assert_eq!(core.retiring_slot_count(), 0);

    // Hold the primary compute queue behind an unsignaled timeline semaphore so subsequent
    // `GpuGraphCore::submit` dispatches are genuinely in-flight on physical Vulkan hardware.
    let src_sentinel = gpu_compute::TypedBuffer::<u32>::storage_with(&ctx, 4, |dst| {
        dst.fill(SENTINEL_WORD);
    })?;
    let dst_sentinel = gpu_compute::TypedBuffer::<u32>::storage(&ctx, 4)?;
    let mut gate_cmd = gpu_compute::CommandStream::new(Arc::clone(&dev));
    gate_cmd.begin()?;
    gate_cmd.copy_buffer(&src_sentinel, &dst_sentinel, 16)?;
    gate_cmd.submit_async_waiting_on_timeline(gate_sem.raw_handle(), GATE_RELEASE_VALUE)?;
    // Declared after `gate_cmd` and `core` so panic unwind signals `gate_sem` before either drops.
    let mut gate_guard = TimelineReleaseGuard::new(&gate_sem, GATE_RELEASE_VALUE);

    // 1. Submit two dispatches whose GPU fences remain unsignaled until `gate_guard.release()`:
    //    cancel the first via `abort()` and let the second expire its `Deadline` in `try_take()`.
    let in_aborted = make_input_vector(1);
    let in_expired = make_input_vector(2);
    let ticket_abort = core.submit(&in_aborted, None)?;
    let ticket_deadline =
        core.submit(&in_expired, Some(Deadline::from_millis(SHORT_DEADLINE_MS)))?;

    assert!(!core.is_ready(ticket_abort)?);
    core.abort(ticket_abort)?;
    assert_eq!(
        core.retiring_slot_count(),
        1,
        "abort() on an in-flight GPU submission must park its slot in retiring state"
    );
    assert!(matches!(
        core.try_take(ticket_abort),
        Err(GraphError::TicketNotFound(t)) if t == ticket_abort
    ));

    thread::sleep(Duration::from_millis(DEADLINE_EXPIRY_SLEEP_MS));
    let expired_res = core.try_take(ticket_deadline);
    assert!(
        matches!(expired_res, Err(GraphError::DeadlineExceeded { ticket, .. }) if ticket == ticket_deadline),
        "expected DeadlineExceeded for overdue in-flight ticket, got {expired_res:?}"
    );
    assert_eq!(
        core.retiring_slot_count(),
        2,
        "expired Deadline on an in-flight GPU submission must park its slot until completion"
    );

    // Polling before the GPU finishes must reclaim 0 slots (never prematurely freeing buffers).
    assert_eq!(core.poll_retiring_slots()?, 0);
    assert_eq!(core.retiring_slot_count(), 2);

    // 2. Submit 3 live tickets while the 2 retiring slots are still in flight:
    //    only 2 of the initial 4 slots are free, so `GpuGraphCore` MUST grow to 5 slots rather
    //    than overwriting either in-flight retiring slot's input/output buffers.
    let live_inputs = [
        make_input_vector(11),
        make_input_vector(12),
        make_input_vector(13),
    ];
    let mut live_tickets = Vec::with_capacity(live_inputs.len());
    for inp in &live_inputs {
        live_tickets.push(core.submit(inp, None)?);
    }
    assert_eq!(
        core.slot_count(),
        INITIAL_SLOT_POOL_SIZE + 1,
        "live submissions must allocate a 5th slot instead of reusing in-flight retiring slots"
    );
    assert_eq!(core.retiring_slot_count(), 2);

    // 3. Unblock the physical Vulkan queue and verify both sentinel copy and all 3 live outputs.
    gate_guard.release()?;
    gate_cmd.wait()?;
    assert_eq!(dst_sentinel.read()?, vec![SENTINEL_WORD; 4]);

    for (idx, (ticket, inp)) in live_tickets.into_iter().zip(live_inputs.iter()).enumerate() {
        let got = wait_ticket_output(&core, ticket)?;
        let want = cpu_prerouter_reference(&weights, inp);
        assert_logits_close(&got, &want, &format!("vulkan-live-{idx}"));
    }

    // 4. Reclaim the 2 completed retiring slots via non-blocking completion polling.
    let reclaim_start = Instant::now();
    let mut total_reclaimed = 0_usize;
    while core.retiring_slot_count() > 0 {
        total_reclaimed += core.poll_retiring_slots()?;
        if reclaim_start.elapsed() >= Duration::from_millis(COMPLETION_TIMEOUT_MS) {
            return Err("timed out waiting for retiring GPU slots to reclaim".into());
        }
        if core.retiring_slot_count() > 0 {
            thread::sleep(Duration::from_micros(POLL_BACKOFF_US));
        }
    }
    assert_eq!(
        total_reclaimed, 2,
        "both aborted and deadline-expired slots must reclaim cleanly once GPU completes"
    );
    assert_eq!(core.retiring_slot_count(), 0);

    // 5. Submit 5 concurrent live tickets: all 5 slots (including the 2 reclaimed ones) must be
    //    reused with zero pool growth and exact numerical parity.
    let reuse_count = INITIAL_SLOT_POOL_SIZE + 1;
    let reuse_inputs: Vec<Vec<f32>> = (0..reuse_count)
        .map(|k| make_input_vector(30 + k))
        .collect();
    let mut reuse_tickets = Vec::with_capacity(reuse_count);
    for inp in &reuse_inputs {
        reuse_tickets.push(core.submit(inp, None)?);
    }
    assert_eq!(
        core.slot_count(),
        reuse_count,
        "reclaimed retiring slots must be reused without allocating extra GPU buffers"
    );
    for (idx, (ticket, inp)) in reuse_tickets
        .into_iter()
        .zip(reuse_inputs.iter())
        .enumerate()
    {
        let got = wait_ticket_output(&core, ticket)?;
        let want = cpu_prerouter_reference(&weights, inp);
        assert_logits_close(&got, &want, &format!("vulkan-reclaimed-{idx}"));
    }
    assert_eq!(core.retiring_slot_count(), 0);
    Ok(())
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[test]
fn test_wgpu_gpu_graph_core_abort_deadline_and_slot_reclamation() -> TestResult {
    let wgpu_dev = match gpu_compute::wgpu::WgpuDevice::new() {
        Ok(dev) => dev,
        Err(err) => {
            tracing::warn!(error = %err, "WgpuDevice unavailable; skipping WebGPU retirement test");
            return Ok(());
        }
    };
    let dev: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(wgpu_dev);
    let weights = build_test_weights()?;
    let core = GpuGraphCore::new(dev, Arc::clone(&weights))?;
    assert_eq!(core.slot_count(), INITIAL_SLOT_POOL_SIZE);

    // Immediately abort and deadline-expire two real WGPU submissions, concurrently launching
    // live submissions so any still-pending submission parks its slot and later reclaims cleanly.
    let t_abort = core.submit(&make_input_vector(51), None)?;
    core.abort(t_abort)?;

    let t_expire = core.submit(
        &make_input_vector(52),
        Some(Deadline::from_millis(SHORT_DEADLINE_MS)),
    )?;
    thread::sleep(Duration::from_millis(DEADLINE_EXPIRY_SLEEP_MS));
    let expire_res = core.try_take(t_expire);
    assert!(
        matches!(expire_res, Err(GraphError::DeadlineExceeded { ticket, .. }) if ticket == t_expire)
    );

    let live_inputs: Vec<Vec<f32>> = (0..INITIAL_SLOT_POOL_SIZE)
        .map(|k| make_input_vector(70 + k))
        .collect();
    let mut live_tickets = Vec::with_capacity(live_inputs.len());
    for inp in &live_inputs {
        live_tickets.push(core.submit(inp, None)?);
    }
    let slots_after_burst = core.slot_count();
    for (idx, (ticket, inp)) in live_tickets.into_iter().zip(live_inputs.iter()).enumerate() {
        let got = wait_ticket_output(&core, ticket)?;
        let want = cpu_prerouter_reference(&weights, inp);
        assert_logits_close(&got, &want, &format!("wgpu-live-{idx}"));
    }

    let deadline = Instant::now() + Duration::from_millis(COMPLETION_TIMEOUT_MS);
    while core.retiring_slot_count() > 0 && Instant::now() < deadline {
        let _reclaimed = core.poll_retiring_slots()?;
        thread::sleep(Duration::from_micros(POLL_BACKOFF_US));
    }
    assert_eq!(core.retiring_slot_count(), 0);

    // Subsequent submissions reuse the reclaimed pool without unbounded slot growth.
    let second_inputs: Vec<Vec<f32>> = (0..INITIAL_SLOT_POOL_SIZE)
        .map(|k| make_input_vector(90 + k))
        .collect();
    let mut second_tickets = Vec::with_capacity(second_inputs.len());
    for inp in &second_inputs {
        second_tickets.push(core.submit(inp, None)?);
    }
    assert_eq!(core.slot_count(), slots_after_burst);
    for (idx, (ticket, inp)) in second_tickets
        .into_iter()
        .zip(second_inputs.iter())
        .enumerate()
    {
        let got = wait_ticket_output(&core, ticket)?;
        let want = cpu_prerouter_reference(&weights, inp);
        assert_logits_close(&got, &want, &format!("wgpu-reuse-{idx}"));
    }
    Ok(())
}
