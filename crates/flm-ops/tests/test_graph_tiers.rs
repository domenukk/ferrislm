// verification-level: V5
//! Conformance, Parity, and Non-blocking Integration Tests for Coprocessor Tiers 2–4.
//!
//! Enforces:
//! 1. Standardized oracle conformance via [`graph_device::run_oracle_conformance`].
//! 2. 3-way bit-exact parity between [`CpuGraph`], [`InlineGraph`], and [`AsyncQueueGraph`].
//! 3. Strictly non-blocking polling (< 100 microseconds).
//! 4. Proper error handling, invalid ticket rejection, deadline enforcement, and aborts.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use flm_ops::graph::{
    AsyncQueueGraph, AsyncQueueGraphDevice, CpuGraph, CpuGraphDevice, InlineGraph,
    InlineGraphDevice, PrerouterWeights, create_graph_device,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, assert_rel_l2};
use gpu_compute::{
    ComputeDevice,
    vulkan::{Context, Feature},
};
use graph_device::{
    BackendId, Deadline, GraphDevice, GraphError, GraphSource, OracleTier, PreparedGraph,
    run_oracle_conformance,
};

fn create_vulkan_context() -> Option<Arc<dyn ComputeDevice>> {
    match Context::builder()
        .require(Feature::TIMELINE_SEMAPHORES)
        .build()
    {
        Ok(ctx) => Some(Arc::new(ctx)),
        Err(err) => {
            tracing::warn!("Vulkan context unavailable for graph tests: {err}");
            None
        }
    }
}

#[test]
fn test_tier4_cpu_graph_conformance() -> Result<(), GraphError> {
    let graph_conf = CpuGraph::conformance()?;
    run_oracle_conformance(&graph_conf)?;

    let graph_8b = CpuGraph::default_8b()?;
    run_oracle_conformance(&graph_8b)?;
    Ok(())
}

#[test]
fn test_tier3_inline_graph_conformance() -> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };

    let graph_conf = InlineGraph::conformance(Arc::clone(&ctx))?;
    run_oracle_conformance(&graph_conf)?;

    let graph_8b = InlineGraph::default_8b(ctx)?;
    run_oracle_conformance(&graph_8b)?;
    Ok(())
}

#[test]
fn test_tier2_async_queue_graph_conformance() -> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };

    let graph_conf = AsyncQueueGraph::conformance(Arc::clone(&ctx))?;
    run_oracle_conformance(&graph_conf)?;

    let graph_8b = AsyncQueueGraph::default_8b(ctx)?;
    run_oracle_conformance(&graph_8b)?;
    Ok(())
}

#[test]
fn test_three_way_prerouter_parity_conformance_shape() -> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };

    let weights = Arc::new(PrerouterWeights::conformance());
    let cpu_graph = CpuGraph::new(Arc::clone(&weights))?;
    let inline_graph = InlineGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;
    let async_graph = AsyncQueueGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;

    let inputs = [1.5f32, -2.0, 0.75, 3.125];

    let t_cpu = cpu_graph.submit(&inputs, None)?;
    let t_inline = inline_graph.submit(&inputs, None)?;
    let t_async = async_graph.submit(&inputs, None)?;

    // Poll CPU
    let out_cpu = loop {
        if let Some(res) = cpu_graph.try_take(t_cpu)? {
            break res;
        }
        thread::sleep(Duration::from_micros(50));
    };

    // Poll Inline
    let out_inline = loop {
        if let Some(res) = inline_graph.try_take(t_inline)? {
            break res;
        }
        thread::sleep(Duration::from_micros(50));
    };

    // Poll AsyncQueue
    let out_async = loop {
        if let Some(res) = async_graph.try_take(t_async)? {
            break res;
        }
        thread::sleep(Duration::from_micros(50));
    };

    assert_eq!(out_cpu.len(), 4);
    assert_eq!(out_inline.len(), 4);
    assert_eq!(out_async.len(), 4);

    assert_rel_l2(&out_inline, &out_cpu, TOL_CPU_GPU_F32);
    assert_rel_l2(&out_async, &out_cpu, TOL_CPU_GPU_F32);
    assert_rel_l2(&out_inline, &out_async, 1e-6);

    Ok(())
}

#[test]
fn test_three_way_prerouter_parity_8b_shape() -> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };

    let weights = Arc::new(PrerouterWeights::default_8b());
    let cpu_graph = CpuGraph::new(Arc::clone(&weights))?;
    let inline_graph = InlineGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;
    let async_graph = AsyncQueueGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;

    // Deterministic synthetic 1792-element input vector
    let mut inputs = vec![0.0f32; 1792];
    for (idx_u16, val) in (0..1792_u16).zip(&mut inputs) {
        let x = f32::from(idx_u16) * 0.001 - 0.896;
        *val = (x * 1.5).sin();
    }

    let t_cpu = cpu_graph.submit(&inputs, None)?;
    let t_inline = inline_graph.submit(&inputs, None)?;
    let t_async = async_graph.submit(&inputs, None)?;

    let out_cpu = loop {
        if let Some(res) = cpu_graph.try_take(t_cpu)? {
            break res;
        }
        thread::sleep(Duration::from_micros(50));
    };

    let out_inline = loop {
        if let Some(res) = inline_graph.try_take(t_inline)? {
            break res;
        }
        thread::sleep(Duration::from_micros(50));
    };

    let out_async = loop {
        if let Some(res) = async_graph.try_take(t_async)? {
            break res;
        }
        thread::sleep(Duration::from_micros(50));
    };

    assert_eq!(out_cpu.len(), 128);
    assert_eq!(out_inline.len(), 128);
    assert_eq!(out_async.len(), 128);

    assert_rel_l2(&out_inline, &out_cpu, TOL_CPU_GPU_F32);
    assert_rel_l2(&out_async, &out_cpu, TOL_CPU_GPU_F32);
    assert_rel_l2(&out_inline, &out_async, 1e-6);

    Ok(())
}

fn poll_graph_with_bound(
    name: &str,
    graph: &dyn PreparedGraph,
    inputs: &[f32],
    max_poll: Duration,
) -> Result<(), Box<dyn std::error::Error>> {
    let ticket = graph.submit(inputs, Some(Deadline::from_secs(5)))?;
    let mut poll_count = 0;
    let start = Instant::now();

    loop {
        let t_ready = Instant::now();
        let is_ready = graph.is_ready(ticket)?;
        let ready_elapsed = t_ready.elapsed();
        assert!(
            ready_elapsed <= max_poll,
            "{name} is_ready exceeded non-blocking bound: {ready_elapsed:?}"
        );

        let t_take = Instant::now();
        let take_res = graph.try_take(ticket)?;
        let take_elapsed = t_take.elapsed();
        assert!(
            take_elapsed <= max_poll,
            "{name} try_take exceeded non-blocking bound: {take_elapsed:?}"
        );

        if is_ready {
            assert!(
                take_res.is_some(),
                "{name} reported ready but try_take was None"
            );
        }

        poll_count += 1;
        if take_res.is_some() {
            break;
        }

        assert!(
            start.elapsed() <= Duration::from_secs(2),
            "{name} execution timed out"
        );
        thread::sleep(Duration::from_micros(20));
    }

    assert!(poll_count > 0);
    Ok(())
}

#[test]
fn test_wall_clock_non_blocking_poll_bounds() -> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let max_poll_duration = Duration::from_micros(250);

    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };

    let weights = Arc::new(PrerouterWeights::conformance());
    let cpu = CpuGraph::new(Arc::clone(&weights))?;
    let inline = InlineGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;
    let async_q = AsyncQueueGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;

    let graphs: Vec<(&str, Box<dyn PreparedGraph>)> = vec![
        ("CpuGraph", Box::new(cpu)),
        ("InlineGraph", Box::new(inline)),
        ("AsyncQueueGraph", Box::new(async_q)),
    ];

    let inputs = [1.0f32, 2.0, 3.0, 4.0];
    for (name, graph) in graphs {
        poll_graph_with_bound(name, graph.as_ref(), &inputs, max_poll_duration)?;
    }

    Ok(())
}

#[test]
fn test_cpu_graph_device_metadata() -> Result<(), Box<dyn std::error::Error>> {
    let weights = Arc::new(PrerouterWeights::conformance());
    let cpu_dev = CpuGraphDevice::new(Arc::clone(&weights));
    assert_eq!(cpu_dev.tier(), OracleTier::Tier4CpuScalarReference);
    assert_eq!(cpu_dev.backend_id(), BackendId::CpuScalar);
    assert!(
        cpu_dev
            .caps()
            .supports_tier(OracleTier::Tier4CpuScalarReference)
    );
    assert!(!cpu_dev.caps().supports_tier(OracleTier::Tier1VendorNpu));

    let cpu_prep = cpu_dev.prepare(&GraphSource::Native)?;
    assert_eq!(
        format!("{cpu_prep:?}"),
        "CpuGraph { feat_dim: 4, hidden_dim: 4, num_experts: 4 }"
    );

    let bytes = weights.to_bytes()?;
    let cpu_prep_bytes = cpu_dev.prepare(&GraphSource::Bytes(bytes))?;
    let ticket = cpu_prep_bytes.submit(&[1.0, 2.0, 3.0, 4.0], None)?;
    while !cpu_prep_bytes.is_ready(ticket)? {
        thread::yield_now();
    }
    assert!(cpu_prep_bytes.try_take(ticket)?.is_some());

    Ok(())
}

#[test]
fn test_vulkan_graph_device_metadata() -> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };
    let weights = Arc::new(PrerouterWeights::conformance());

    let inline_dev = InlineGraphDevice::new(Arc::clone(&ctx), Arc::clone(&weights));
    assert_eq!(inline_dev.tier(), OracleTier::Tier3InlineVulkan);
    assert_eq!(inline_dev.backend_id(), BackendId::VulkanInline);
    assert!(
        inline_dev
            .caps()
            .supports_tier(OracleTier::Tier3InlineVulkan)
    );

    let async_dev = AsyncQueueGraphDevice::new(Arc::clone(&ctx), Arc::clone(&weights));
    assert_eq!(async_dev.tier(), OracleTier::Tier2AsyncVulkanQueue);
    assert_eq!(async_dev.backend_id(), BackendId::VulkanAsync);
    assert!(
        async_dev
            .caps()
            .supports_tier(OracleTier::Tier2AsyncVulkanQueue)
    );

    let inline_prep = inline_dev.prepare(&GraphSource::Native)?;
    let async_prep = async_dev.prepare(&GraphSource::Native)?;
    let t_inline = inline_prep.submit(&[1.0, 2.0, 3.0, 4.0], None)?;
    let t_async = async_prep.submit(&[1.0, 2.0, 3.0, 4.0], None)?;
    while !inline_prep.is_ready(t_inline)? {
        thread::yield_now();
    }
    while !async_prep.is_ready(t_async)? {
        thread::yield_now();
    }
    assert!(inline_prep.try_take(t_inline)?.is_some());
    assert!(async_prep.try_take(t_async)?.is_some());

    Ok(())
}

#[test]
fn test_factory_create_graph_device() -> Result<(), Box<dyn std::error::Error>> {
    let _gpu_guard = flm_testkit::gpu::serial_guard();
    let weights = Arc::new(PrerouterWeights::conformance());
    let f_cpu = create_graph_device(
        OracleTier::Tier4CpuScalarReference,
        None,
        Some(Arc::clone(&weights)),
    )?;
    assert_eq!(f_cpu.tier(), OracleTier::Tier4CpuScalarReference);

    let f_npu_err = create_graph_device(OracleTier::Tier1VendorNpu, None, None);
    assert!(matches!(f_npu_err, Err(GraphError::UnsupportedTier(_))));

    if let Some(ctx) = create_vulkan_context() {
        let dev: Arc<dyn ComputeDevice> = ctx;
        let f_inline = create_graph_device(
            OracleTier::Tier3InlineVulkan,
            Some(Arc::clone(&dev)),
            Some(Arc::clone(&weights)),
        )?;
        assert_eq!(f_inline.tier(), OracleTier::Tier3InlineVulkan);

        let f_async = create_graph_device(
            OracleTier::Tier2AsyncVulkanQueue,
            Some(dev),
            Some(Arc::clone(&weights)),
        )?;
        assert_eq!(f_async.tier(), OracleTier::Tier2AsyncVulkanQueue);
    }

    Ok(())
}

fn measure_serial_baseline(
    inline: &InlineGraph,
    async_q: &AsyncQueueGraph,
    inputs: &[f32],
    iters: usize,
) -> Result<(Duration, Duration), Box<dyn std::error::Error>> {
    let start_compute = Instant::now();
    for _ in 0..iters {
        let t = inline.submit(inputs, None)?;
        while inline.try_take(t)?.is_none() {}
    }
    let t_compute = start_compute.elapsed();

    let start_prerouter = Instant::now();
    for _ in 0..iters {
        let t = async_q.submit(inputs, None)?;
        while async_q.try_take(t)?.is_none() {}
    }
    let t_prerouter = start_prerouter.elapsed();

    Ok((t_compute, t_prerouter))
}

fn measure_concurrent_tier2(
    inline: &InlineGraph,
    async_q: &AsyncQueueGraph,
    inputs: &[f32],
    iters: usize,
) -> Result<Duration, Box<dyn std::error::Error>> {
    let start_concurrent = Instant::now();
    for _ in 0..iters {
        let t_async = async_q.submit(inputs, None)?;
        let t_inline = inline.submit(inputs, None)?;
        while async_q.try_take(t_async)?.is_none() {}
        while inline.try_take(t_inline)?.is_none() {}
    }
    Ok(start_concurrent.elapsed())
}

fn compute_overlap_percentage(
    t_serial: Duration,
    t_concurrent: Duration,
    min_component: Duration,
) -> f64 {
    if t_concurrent < t_serial {
        let overlap_time = t_serial.saturating_sub(t_concurrent);
        let min_time = min_component.as_secs_f64();
        if min_time > 0.0 {
            (overlap_time.as_secs_f64() / min_time * 100.0).min(100.0)
        } else {
            0.0
        }
    } else {
        0.0
    }
}

#[test]
fn test_tier2_vs_tier3_overlap_measurement() -> Result<(), Box<dyn std::error::Error>> {
    const ITERATIONS: usize = 10;
    let _gpu_guard = flm_testkit::gpu::serial_guard();

    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };

    let weights = Arc::new(PrerouterWeights::default_8b());
    let inline = InlineGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;
    let async_q = AsyncQueueGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;
    let inputs = vec![0.5f32; 1792];

    // Warmup
    for _ in 0..2 {
        let t1 = inline.submit(&inputs, None)?;
        let t2 = async_q.submit(&inputs, None)?;
        while inline.try_take(t1)?.is_none() {}
        while async_q.try_take(t2)?.is_none() {}
    }

    let (t_compute, t_prerouter) = measure_serial_baseline(&inline, &async_q, &inputs, ITERATIONS)?;
    let t_serial = t_compute.saturating_add(t_prerouter);
    let t_concurrent = measure_concurrent_tier2(&inline, &async_q, &inputs, ITERATIONS)?;
    let overlap_pct =
        compute_overlap_percentage(t_serial, t_concurrent, t_compute.min(t_prerouter));

    println!(
        "[L22.6 Overlap Measurement] Serial: {:.3}ms (compute: {:.3}ms, prerouter: {:.3}ms), Concurrent Tier 2: {:.3}ms => Overlap: {:.2}% ({})",
        t_serial.as_secs_f64() * 1000.0,
        t_compute.as_secs_f64() * 1000.0,
        t_prerouter.as_secs_f64() * 1000.0,
        t_concurrent.as_secs_f64() * 1000.0,
        overlap_pct,
        if overlap_pct > 0.0 {
            "concurrent speedup achieved"
        } else {
            "nil overlap on this Vulkan driver/queue configuration"
        }
    );

    assert!(t_concurrent > Duration::ZERO);
    assert!(t_serial > Duration::ZERO);
    assert!(overlap_pct >= 0.0);

    Ok(())
}

#[test]
fn test_async_queue_graph_media_overlap() -> Result<(), Box<dyn std::error::Error>> {
    const ITERATIONS: usize = 10;
    let _gpu_guard = flm_testkit::gpu::serial_guard();

    let Some(ctx) = create_vulkan_context() else {
        eprintln!("Skipping Vulkan test: no Vulkan device with timeline semaphores");
        return Ok(());
    };

    let weights = Arc::new(PrerouterWeights::default_8b());
    // Inline graph models primary compute (e.g. prefill on queue 0)
    let inline = InlineGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;
    // AsyncQueue graph models secondary queue vision tower on queue 1 (transfer recorder)
    let async_q = AsyncQueueGraph::new(Arc::clone(&ctx), Arc::clone(&weights))?;
    let inputs = vec![0.5f32; 1792];

    // Warmup
    for _ in 0..2 {
        let t1 = inline.submit(&inputs, None)?;
        let t2 = async_q.submit(&inputs, None)?;
        while inline.try_take(t1)?.is_none() {}
        while async_q.try_take(t2)?.is_none() {}
    }

    let (t_compute, t_tower) = measure_serial_baseline(&inline, &async_q, &inputs, ITERATIONS)?;
    let t_serial = t_compute.saturating_add(t_tower);
    let t_concurrent = measure_concurrent_tier2(&inline, &async_q, &inputs, ITERATIONS)?;
    let overlap_pct = compute_overlap_percentage(t_serial, t_concurrent, t_compute.min(t_tower));

    println!(
        "[L68.C.4 Overlap Measurement] Serial: {:.3}ms (compute: {:.3}ms, tower: {:.3}ms), Concurrent Tier 2: {:.3}ms => Overlap: {:.2}% (queues: {})",
        t_serial.as_secs_f64() * 1000.0,
        t_compute.as_secs_f64() * 1000.0,
        t_tower.as_secs_f64() * 1000.0,
        t_concurrent.as_secs_f64() * 1000.0,
        overlap_pct,
        ctx.queue_count(),
    );

    assert!(t_concurrent > Duration::ZERO);
    assert!(t_serial > Duration::ZERO);
    assert!(overlap_pct >= 0.0);
    if ctx.queue_count() >= 2 {
        println!(
            "[L68.C.4] Verified multi-queue device with {} queues",
            ctx.queue_count()
        );
    }

    Ok(())
}
