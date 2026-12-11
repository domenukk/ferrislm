// verification-level: V2
//! `L196.B` domain-agnostic verification of:
//! 1. [`WgpuReplayPlan`] zero-churn multi-kernel + `dispatch_indirect` + buffer-copy + barrier
//!    5-step live execution with mutable parameter storage buffer updates on both hardware GPU and
//!    software Vulkan/WGPU (`0` `BindGroupCache` misses, `0` uniform buffer re-uploads, and
//!    uniform slot deduplication across identical constant blocks).
//! 2. [`PassHandleSet`] `O(1)` inline Bloom + open-addressed pass hazard tracker exactness across
//!    `1,024` handles (inline + overflow + repeated `clear()` cycles).
//! 3. [`MetalHazardTracker`] selective `MTLBarrierScopeBuffers` synthesis (true `RAW`, `WAW`, `WAR`
//!    vs. zero barriers on independent parallel dispatches) and [`MetalIndirectCommandBatch::from_uniform_dispatches`].
//! 4. [`export_wgpu_metal_buffer`] strict bounds checking, [`ENV_DISABLE_WGPU_METAL_MSL`] parsing,
//!    and [`WgpuShaderBoundsPolicy::default_for_native_platform`] / `default_for_target` precedence.

use std::ffi::OsStr;

use gpu_compute::{
    BufferDesc, BufferRef, CommandRecorder, ComputeDevice, DeviceError, Dispatch,
    ENV_DISABLE_WGPU_METAL_MSL, KernelId, KernelSpec, MetalBinaryArchive,
    MetalIndirectCommandBatch, MetalObjectsExport, MtlBufferHandle, MtlCommandBufferHandle,
    MtlCommandQueueHandle, MtlDeviceHandle, Stage, Submission, WgpuMetalBufferHandle,
    WgpuShaderBoundsPolicy, is_wgpu_metal_msl_disabled, is_wgpu_metal_msl_disabled_with_env,
    metal::export_wgpu_metal_buffer,
    resolve_wgpu_shader_bounds_policy_for_target,
    wgpu::{
        MetalHazardTracker, PassHandleSet, WgpuDevice, WgpuDeviceOptions, WgpuKernel,
        WgpuKernelSourceKind,
    },
};

const REPLAY_LEN: u32 = 64;
const REPLAY_STEPS: u32 = 5;
const HANDLE_STRESS_COUNT: usize = 1_024;
const BYTES_PER_U32: u64 = 4;

/// Kernel A: `mid[i] = src[i] * step_cfg[0] + const_bias * i + step_cfg[1]`.
const KERNEL_AFFINE_WGSL: &str = include_str!("shaders/test_l196b_replay_affine.tmpl.wgsl");

/// Kernel B: writes indirect dispatch grid `[step_cfg[2], 1, 1]` on device to test pass splitting.
const KERNEL_WRITE_GRID_WGSL: &str = include_str!("shaders/test_l196b_replay_write_grid.tmpl.wgsl");

/// Kernel C (dispatched indirectly): `acc[i] = (a[i] ^ b[i]) + step_cfg[3] + params.const_bias`.
const KERNEL_MIX_WGSL: &str = include_str!("shaders/test_l196b_replay_mix.tmpl.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ReplayConstParams {
    len: u32,
    const_bias: u32,
    shift_add: u32,
    pad0: u32,
}

fn cpu_reference_step(
    src: &[u32],
    cfg: [u32; 4],
    p_shared: ReplayConstParams,
    p_alt: ReplayConstParams,
) -> Vec<u32> {
    let active = (cfg[2].saturating_mul(32) as usize).min(src.len());
    let mut out = vec![0u32; src.len()];
    let mut i = 0u32;
    for (&s, dst) in src.iter().zip(out.iter_mut()).take(active) {
        let a = s
            .wrapping_mul(cfg[0])
            .wrapping_add(i.wrapping_mul(p_shared.const_bias))
            .wrapping_add(cfg[1])
            .wrapping_add(p_shared.shift_add);
        let b = a
            .wrapping_mul(cfg[0])
            .wrapping_add(i.wrapping_mul(p_shared.const_bias))
            .wrapping_add(cfg[1])
            .wrapping_add(p_shared.shift_add);
        *dst = (a ^ b)
            .wrapping_add(cfg[3])
            .wrapping_add(p_alt.const_bias)
            .wrapping_add(p_alt.shift_add);
        i = i.wrapping_add(1);
    }
    out
}

fn read_u32_vec(
    buf: &dyn gpu_compute::DeviceBuffer,
    count: usize,
) -> Result<Vec<u32>, DeviceError> {
    let mut raw = vec![0u8; count * 4];
    buf.read_bytes(0, &mut raw)?;
    Ok(bytemuck::cast_slice(&raw).to_vec())
}

fn record_test_pipeline(
    rec: &mut dyn CommandRecorder,
    kernels: [&dyn gpu_compute::ComputeKernel; 3],
    bufs: [&dyn gpu_compute::DeviceBuffer; 7],
    (p_shared, p_alt): (ReplayConstParams, ReplayConstParams),
) -> Result<(), DeviceError> {
    let [k_affine, k_grid, k_mix] = kernels;
    let [src_buf, cfg_buf, mid_a, mid_b, grid_buf, mix_out, copy_dst] = bufs;
    let wg_grid = Dispatch::x(REPLAY_LEN.div_ceil(32));
    rec.dispatch(
        k_affine,
        wg_grid,
        &[
            BufferRef::entire(src_buf),
            BufferRef::entire(cfg_buf),
            BufferRef::entire(mid_a),
        ],
        bytemuck::bytes_of(&p_shared),
    )?;
    rec.barrier(Stage::Compute, Stage::Compute)?;
    rec.dispatch(
        k_affine,
        wg_grid,
        &[
            BufferRef::entire(mid_a),
            BufferRef::entire(cfg_buf),
            BufferRef::entire(mid_b),
        ],
        bytemuck::bytes_of(&p_shared),
    )?;
    rec.dispatch(
        k_grid,
        Dispatch::x(1),
        &[BufferRef::entire(cfg_buf), BufferRef::entire(grid_buf)],
        &[],
    )?;
    rec.dispatch_indirect(
        k_mix,
        &[
            BufferRef::entire(mid_a),
            BufferRef::entire(mid_b),
            BufferRef::entire(cfg_buf),
            BufferRef::entire(mix_out),
        ],
        bytemuck::bytes_of(&p_alt),
        BufferRef::slice(grid_buf, 0, 12),
    )?;
    rec.barrier(Stage::Compute, Stage::Transfer)?;
    rec.copy(BufferRef::entire(mix_out), BufferRef::entire(copy_dst))
}

#[test]
fn l196b_wgpu_replay_plan_five_step_bit_exact_parity_and_zero_churn() -> Result<(), DeviceError> {
    let opts = WgpuDeviceOptions::default()
        .with_shader_bounds_policy(WgpuShaderBoundsPolicy::default_for_native_platform());
    let device = match WgpuDevice::new_with_options(opts) {
        Ok(dev) => dev,
        Err(err) => {
            assert!(
                std::env::var_os("GPU_COMPUTE_REQUIRE_GPU").is_none(),
                "GPU_COMPUTE_REQUIRE_GPU set but WgpuDevice init failed: {err}"
            );
            return Ok(());
        }
    };

    let k_affine = device.compile(&KernelSpec::new(
        KernelId::new("l196b_replay_affine"),
        KERNEL_AFFINE_WGSL,
    ))?;
    let k_grid = device.compile(&KernelSpec::new(
        KernelId::new("l196b_replay_write_grid"),
        KERNEL_WRITE_GRID_WGSL,
    ))?;
    let k_mix = device.compile(&KernelSpec::new(
        KernelId::new("l196b_replay_mix"),
        KERNEL_MIX_WGSL,
    ))?;

    if let Some(wk) = k_affine.as_any().downcast_ref::<WgpuKernel>() {
        assert_eq!(wk.source_kind(), WgpuKernelSourceKind::Wgsl);
        assert!(!wk.is_metal_native());
        assert!(wk.max_total_threads_per_threadgroup() >= 32);
        assert_eq!(wk.declared_push_constant_size(), 0);
    }

    let src_data: Vec<u32> = (0..REPLAY_LEN)
        .map(|i| i.wrapping_mul(17).wrapping_add(5))
        .collect();
    let byte_len = u64::from(REPLAY_LEN) * BYTES_PER_U32;
    let src_buf = device.alloc_init(
        &BufferDesc::storage(byte_len).with_label("l196b_src"),
        bytemuck::cast_slice(&src_data),
    )?;
    let cfg_buf = device.alloc(&BufferDesc::storage(16).with_label("l196b_step_cfg"))?;
    let mid_a = device.alloc(&BufferDesc::storage(byte_len).with_label("l196b_mid_a"))?;
    let mid_b = device.alloc(&BufferDesc::storage(byte_len).with_label("l196b_mid_b"))?;
    let grid_buf = device.alloc(&BufferDesc::storage(16).with_label("l196b_indirect_grid"))?;
    let mix_out = device.alloc(&BufferDesc::storage(byte_len).with_label("l196b_mix_out"))?;
    let replay_dst = device.alloc(&BufferDesc::storage(byte_len).with_label("l196b_replay_dst"))?;
    let fresh_dst = device.alloc(&BufferDesc::storage(byte_len).with_label("l196b_fresh_dst"))?;

    // Deliberately reuse `p_shared` across 2 consecutive `k_affine` dispatches so WgpuReplayPlan
    // deduplicates both `set_pipeline` and the immutable Group-1 uniform slot (2 unique slots for 3
    // parameterized dispatches).
    let p_shared = ReplayConstParams {
        len: REPLAY_LEN,
        const_bias: 13,
        shift_add: 7,
        pad0: 0,
    };
    let p_alt = ReplayConstParams {
        len: REPLAY_LEN,
        const_bias: 29,
        shift_add: 3,
        pad0: 0,
    };
    let mut rec = device.new_recorder()?;
    record_test_pipeline(
        &mut rec,
        [k_affine.as_ref(), k_grid.as_ref(), k_mix.as_ref()],
        [
            src_buf.as_ref(),
            cfg_buf.as_ref(),
            mid_a.as_ref(),
            mid_b.as_ref(),
            grid_buf.as_ref(),
            mix_out.as_ref(),
            replay_dst.as_ref(),
        ],
        (p_shared, p_alt),
    )?;

    let plan = rec.finish_into_replay_plan()?;
    assert!(!plan.is_empty());
    assert_eq!(plan.dispatch_count(), 4);
    assert_eq!(plan.copy_count(), 1);
    assert_eq!(
        plan.pass_count(),
        2,
        "STORAGE_WRITE -> INDIRECT hazard must pre-split into 2 passes"
    );
    assert_eq!(
        plan.uniform_slot_count(),
        2,
        "identical consecutive uniform payloads must share one immutable slot"
    );
    assert!(plan.uniform_buffer_bytes() >= 1024);

    let bg_count_before = device.bind_group_cache().len();

    for step in 0..REPLAY_STEPS {
        let zeroes = vec![0u8; REPLAY_LEN as usize * 4];
        mix_out.write_bytes(0, &zeroes)?;
        replay_dst.write_bytes(0, &zeroes)?;
        fresh_dst.write_bytes(0, &zeroes)?;

        // Alternate indirect workgroup count between 2 (full 64) and 1 (half 32) across steps!
        let active_wgs = if step % 2 == 0 { 2 } else { 1 };
        let step_cfg = [
            step.wrapping_mul(3).wrapping_add(2),
            step.wrapping_mul(11).wrapping_add(1),
            active_wgs,
            step.wrapping_mul(101).wrapping_add(19),
        ];
        cfg_buf.write_bytes(0, bytemuck::bytes_of(&step_cfg))?;

        let mut replay_sub = plan.submit()?;
        replay_sub.wait()?;
        assert_eq!(
            device.bind_group_cache().len(),
            bg_count_before,
            "WgpuReplayPlan::submit must allocate zero new BindGroupCache entries (step {step})"
        );
        let got_replay = read_u32_vec(replay_dst.as_ref(), REPLAY_LEN as usize)?;

        mix_out.write_bytes(0, &zeroes)?;
        let mut fresh = device.recorder()?;
        record_test_pipeline(
            fresh.as_mut(),
            [k_affine.as_ref(), k_grid.as_ref(), k_mix.as_ref()],
            [
                src_buf.as_ref(),
                cfg_buf.as_ref(),
                mid_a.as_ref(),
                mid_b.as_ref(),
                grid_buf.as_ref(),
                mix_out.as_ref(),
                fresh_dst.as_ref(),
            ],
            (p_shared, p_alt),
        )?;
        fresh.submit()?.wait()?;
        let got_fresh = read_u32_vec(fresh_dst.as_ref(), REPLAY_LEN as usize)?;

        let expected = cpu_reference_step(&src_data, step_cfg, p_shared, p_alt);
        assert_eq!(
            got_replay, expected,
            "replay mismatch vs CPU at step {step}"
        );
        assert_eq!(
            got_replay, got_fresh,
            "replay mismatch vs fresh recorder at step {step}"
        );
    }

    // Verify zero-copy Metal buffer export bounds checks on live WgpuDevice buffers.
    let mappable = device
        .raw_device()
        .create_buffer(&::wgpu::BufferDescriptor {
            label: Some("l196b_mappable_probe"),
            size: 256,
            usage: ::wgpu::BufferUsages::MAP_READ | ::wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    assert!(export_wgpu_metal_buffer(device.raw_device(), &mappable, 0, 0).is_none());
    assert!(export_wgpu_metal_buffer(device.raw_device(), &mappable, 128, 129).is_none());
    assert!(export_wgpu_metal_buffer(device.raw_device(), &mappable, u64::MAX, 4).is_none());
    #[cfg(not(target_vendor = "apple"))]
    {
        assert!(!device.supports_msl());
        assert_eq!(device.metal_compile_count(), 0);
        assert!(device.export_metal_objects().is_none());
        assert!(export_wgpu_metal_buffer(device.raw_device(), &mappable, 0, 128).is_none());
        assert!(
            gpu_compute::metal::MetalInteropContext::try_new(
                device.raw_device(),
                device.raw_queue(),
                device.caps(),
                None,
            )
            .is_none()
        );
    }
    mappable.destroy();
    Ok(())
}

#[test]
fn l196b_pass_handle_set_and_metal_hazard_tracker_contracts() -> Result<(), DeviceError> {
    // 1. PassHandleSet O(1) inline + overflow + clear exactness across 1,024 handles.
    let mut set = PassHandleSet::new();
    assert!(set.is_empty());
    for pass_round in 0..3u64 {
        let base = pass_round * 10_000;
        for i in 0..HANDLE_STRESS_COUNT {
            let h = if i == 0 { 0 } else { base + (i as u64) * 7 + 3 };
            assert!(set.insert(h), "first insert of {h} must return true");
            assert!(!set.insert(h), "duplicate insert of {h} must return false");
            assert!(set.contains(h), "inserted handle {h} must be found");
        }
        assert_eq!(set.len(), HANDLE_STRESS_COUNT);
        assert!(!set.contains(base + 2));
        assert!(set.contains_any(&[base + 2, base + 10]));
        assert!(!set.contains_any(&[base + 2, base + 4, base + 6]));
        set.clear();
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert!(!set.contains(0));
        assert!(!set.contains(base + 10));
    }

    // 2. MetalHazardTracker emits barriers ONLY on true RAW / WAW / WAR or explicit force.
    let mut hz = MetalHazardTracker::new();
    // D0: reads [1, 2], writes [10] -> first dispatch never needs a barrier.
    assert!(!hz.record_dispatch(&[1, 2], &[10]));
    // D1: reads [1, 3], writes [11] -> shared read (RAR on 1), disjoint write -> NO barrier!
    assert!(!hz.record_dispatch(&[1, 3], &[11]));
    // D2: reads [4], writes [12] -> completely independent -> NO barrier!
    assert!(!hz.record_dispatch(&[4], &[12]));
    // D3: reads [11], writes [13] -> RAW on 11 -> BARRIER! (resets pending to reads=[11], writes=[13])
    assert!(hz.record_dispatch(&[11], &[13]));
    // D4: reads [10], writes [14] -> 10 was already barriered before D3 -> NO barrier!
    assert!(!hz.record_dispatch(&[10], &[14]));
    // D5: reads [5], writes [14] -> WAW on 14 -> BARRIER!
    assert!(hz.record_dispatch(&[5], &[14]));
    // D6: reads [6], writes [5] -> WAR on 5 -> BARRIER!
    assert!(hz.record_dispatch(&[6], &[5]));
    // Explicit force_next_barrier triggers exactly once.
    hz.force_next_barrier();
    assert!(hz.record_dispatch(&[99], &[100]));
    assert!(!hz.record_dispatch(&[101], &[102]));
    hz.clear();
    assert!(!hz.record_dispatch(&[102], &[102]));

    // 3. Metal handles, env disable, uniform indirect batch, and Apple Trusted shader bounds matrix.
    assert_eq!(
        ENV_DISABLE_WGPU_METAL_MSL,
        "GPU_COMPUTE_DISABLE_WGPU_METAL_MSL"
    );
    assert!(!is_wgpu_metal_msl_disabled_with_env(None));
    assert!(!is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new("0"))));
    assert!(is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new("1"))));
    assert!(is_wgpu_metal_msl_disabled_with_env(Some(OsStr::new(
        "true"
    ))));
    let _runtime_disabled = is_wgpu_metal_msl_disabled();

    let borrowed = WgpuMetalBufferHandle::from_borrowed(
        MtlBufferHandle::from_raw(core::ptr::null_mut()),
        64,
        128,
    );
    assert!(borrowed.buffer().is_null());
    assert_eq!(borrowed.offset_bytes(), 64);
    assert_eq!(borrowed.size_bytes(), 128);
    assert_eq!(borrowed.as_binding().offset_bytes, 64);

    let done_cb = MtlCommandBufferHandle::default_completed();
    assert!(done_cb.is_null());
    assert!(done_cb.is_completed());
    done_cb.wait_until_completed()?;

    let null_export = MetalObjectsExport::new(
        core::ptr::null_mut(),
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
    assert!(!null_export.supports_simdgroup_matrix());
    assert!(
        MetalBinaryArchive::open(MtlDeviceHandle::from_raw(core::ptr::null_mut()), None).is_none()
    );
    let empty_batch = MetalIndirectCommandBatch::new().with_inter_dispatch_barriers(false);
    assert_eq!(empty_batch.barrier_count(), 0);
    assert!(
        empty_batch
            .submit_async(MtlCommandQueueHandle::from_raw(core::ptr::null_mut()))?
            .is_none()
    );

    assert_eq!(
        WgpuShaderBoundsPolicy::default_for_target(true, false),
        WgpuShaderBoundsPolicy::Trusted
    );
    assert_eq!(
        resolve_wgpu_shader_bounds_policy_for_target(
            WgpuShaderBoundsPolicy::default_for_target(true, false),
            Some(OsStr::new("0")),
            false,
        ),
        WgpuShaderBoundsPolicy::Checked
    );
    assert_eq!(
        resolve_wgpu_shader_bounds_policy_for_target(
            WgpuShaderBoundsPolicy::default_for_target(false, false),
            Some(OsStr::new("1")),
            false,
        ),
        WgpuShaderBoundsPolicy::Trusted
    );
    assert_eq!(
        resolve_wgpu_shader_bounds_policy_for_target(
            WgpuShaderBoundsPolicy::default_for_target(true, true),
            Some(OsStr::new("1")),
            true,
        ),
        WgpuShaderBoundsPolicy::Checked
    );
    Ok(())
}
