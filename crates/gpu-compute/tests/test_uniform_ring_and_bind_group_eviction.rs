// verification-level: V5
//! `L85.A.1` verification: `UniformBufferRing` multi-slab growth without wrap-around overwrite
//! for `> 600` dispatches (`> MAX_DISPATCHES_PER_SUBMIT = 512`) in a single stream, and
//! `BindGroupCache` bounded capacity (`MAX_CACHED_BIND_GROUPS = 4096`) + `evict_buffer` on drop.
#![cfg(test)]
#![cfg(feature = "wgpu")]

use std::io::Write as _;

use gpu_compute::{
    BufferDesc, BufferRef, ComputeDevice, ComputeKernel, Dispatch, KernelId, KernelSpec,
    wgpu::{
        BindGroupCache, MAX_CACHED_BIND_GROUPS, MAX_DISPATCHES_PER_SUBMIT, UniformBufferRing,
        WgpuDevice, uniform_ring::UNIFORM_RING_CAPACITY_BYTES,
    },
};

const WRITE_PARAM_WGSL: &str = include_str!("shaders/write_param.tmpl.wgsl");
const EXTRA_SLAB_DISPATCHES: u64 = 104;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WriteParams {
    slot_idx: u32,
    value: u32,
    _pad0: u32,
    _pad1: u32,
}

fn try_wgpu_device() -> Option<WgpuDevice> {
    match WgpuDevice::new() {
        Ok(dev) => Some(dev),
        Err(err) => {
            let mut err_out = std::io::stderr().lock();
            assert!(
                writeln!(
                    err_out,
                    "_environment_: WgpuDevice unavailable ({err}); skipping test"
                )
                .is_ok()
            );
            None
        }
    }
}

#[test]
fn test_uniform_ring_over_600_dispatches_preserves_all_slots_without_wrap_overwrite() {
    const WEBGPU_UNIFORM_ALIGN_BYTES: u64 = 256;
    let Some(device) = try_wgpu_device() else {
        return;
    };
    assert_eq!(MAX_DISPATCHES_PER_SUBMIT, 512);

    // 1. Test explicit 512-dispatch slab capacity with dynamic 256-byte WebGPU uniform alignment
    //    (`512 * 256` = `128 KiB`, `L85.A.1` + `L180.D`):
    //    Recording 640 dispatches before `on_submit` must stride at 256 B (not hardcoded 1024 B)
    //    and allocate >= 2 slabs instead of wrapping to offset 0 on slab 0.
    let expected_stride = u64::from(
        device
            .device_arc()
            .limits()
            .min_uniform_buffer_offset_alignment,
    )
    .max(WEBGPU_UNIFORM_ALIGN_BYTES)
    .next_power_of_two();
    let small_slab_bytes = (MAX_DISPATCHES_PER_SUBMIT as u64) * expected_stride;
    let ring = UniformBufferRing::new_with_slab_capacity(
        device.device_arc(),
        device.queue_arc(),
        WEBGPU_UNIFORM_ALIGN_BYTES,
        small_slab_bytes,
    )
    .expect("UniformBufferRing::new_with_slab_capacity must succeed");
    assert_eq!(ring.alignment(), expected_stride);

    let device_ring_align = device.uniform_ring().alignment();
    let granted_min_align = u64::from(
        device
            .device_arc()
            .limits()
            .min_uniform_buffer_offset_alignment,
    )
    .max(::wgpu::COPY_BUFFER_ALIGNMENT)
    .next_power_of_two();
    assert_eq!(
        device_ring_align, granted_min_align,
        "WgpuDevice uniform ring alignment must match device min_uniform_buffer_offset_alignment"
    );

    let num_dispatches: u32 = 640;
    for idx in 0..num_dispatches {
        let p = WriteParams {
            slot_idx: idx,
            value: idx.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A,
            _pad0: 0,
            _pad1: 0,
        };
        let (_bg, offset) = ring
            .write_params_with_bind_group(bytemuck::bytes_of(&p))
            .expect("write_params_with_bind_group must succeed");
        let expected_local_slot = (idx as usize) % MAX_DISPATCHES_PER_SUBMIT;
        assert_eq!(
            u64::from(offset),
            (expected_local_slot as u64) * expected_stride,
            "dispatch {idx} must land at dynamic {expected_stride}-B aligned offset within its active slab"
        );
    }
    assert!(
        ring.slab_count() >= 2,
        "recording {num_dispatches} > {MAX_DISPATCHES_PER_SUBMIT} dispatches must allocate >= 2 slabs (got {})",
        ring.slab_count()
    );
    ring.on_submit().expect("on_submit must succeed");

    // 2. End-to-end WgpuCommandRecorder test with 640 dispatches in a single stream before submit:
    //    Each dispatch writes its uniform `value` into `out_buf[slot_idx]`. If slots 0..128 were
    //    overwritten before `submit`, `out_buf[0..128]` would contain corrupted values.
    let spec = KernelSpec::new(KernelId::new("test_uniform_ring_640"), WRITE_PARAM_WGSL);
    let kernel = device.compile(&spec).expect("compile WRITE_PARAM_WGSL");
    let out_bytes = u64::from(num_dispatches) * 4;
    let out_buf = device
        .alloc(&BufferDesc::storage(out_bytes).with_label("uniform_ring_640_out"))
        .expect("alloc out_buf");

    let mut recorder = device.recorder().expect("create recorder");
    for idx in 0..num_dispatches {
        let expected_val = (idx + 1) * 17 + 0x1000;
        let p = WriteParams {
            slot_idx: idx,
            value: expected_val,
            _pad0: 0,
            _pad1: 0,
        };
        recorder
            .dispatch(
                kernel.as_ref(),
                Dispatch::linear(1),
                &[BufferRef::entire(out_buf.as_ref())],
                bytemuck::bytes_of(&p),
            )
            .expect("record dispatch");
    }

    let mut submission = recorder.submit().expect("submit 640 dispatches");
    submission.wait().expect("wait for 640 dispatches");

    let mut host_bytes = vec![0u8; (num_dispatches as usize) * 4];
    out_buf
        .read_bytes(0, &mut host_bytes)
        .expect("read back out_buf");
    let words: &[u32] = bytemuck::cast_slice(&host_bytes);
    assert_eq!(words.len(), num_dispatches as usize);
    for (idx, &actual) in (0..num_dispatches).zip(words.iter()) {
        let expected_val = (idx + 1) * 17 + 0x1000;
        assert_eq!(
            actual, expected_val,
            "slot {idx} was overwritten before submit()! got {actual:#x}, expected {expected_val:#x}"
        );
    }
}

#[test]
fn test_bind_group_cache_evict_buffer_on_drop_and_capacity_bound() {
    let Some(device) = try_wgpu_device() else {
        return;
    };
    #[cfg(target_arch = "wasm32")]
    assert_eq!(MAX_CACHED_BIND_GROUPS, 4096);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(MAX_CACHED_BIND_GROUPS, 16_384);

    let spec = KernelSpec::new(KernelId::new("test_bg_eviction"), WRITE_PARAM_WGSL);
    let kernel = device.compile(&spec).expect("compile kernel");

    // 1. Verify automatic eviction from WgpuDevice::bind_group_cache when WgpuBuffer is dropped
    let buf = device
        .alloc(&BufferDesc::storage(64).with_label("transient_buf"))
        .expect("alloc transient_buf");
    let buf_id = buf.handle().0;

    {
        let mut recorder = device.recorder().expect("recorder");
        let p = WriteParams {
            slot_idx: 0,
            value: 42,
            _pad0: 0,
            _pad1: 0,
        };
        recorder
            .dispatch(
                kernel.as_ref(),
                Dispatch::linear(1),
                &[BufferRef::entire(buf.as_ref())],
                bytemuck::bytes_of(&p),
            )
            .expect("dispatch with transient_buf");
        let mut sub = recorder.submit().expect("submit");
        sub.wait().expect("wait");
    }

    assert!(
        device.bind_group_cache().contains_buffer(buf_id),
        "BindGroupCache must contain entry for buf_id={buf_id} while buffer is alive"
    );
    drop(buf);
    assert!(
        !device.bind_group_cache().contains_buffer(buf_id),
        "Dropping WgpuBuffer must automatically evict buf_id={buf_id} from BindGroupCache"
    );

    // 2. Verify bounded capacity eviction (oldest entries evicted when capacity is reached)
    let bounded_cache = BindGroupCache::with_capacity(4);
    assert_eq!(bounded_cache.capacity(), 4);
    let wgpu_kernel = kernel
        .as_any()
        .downcast_ref::<gpu_compute::wgpu::WgpuKernel>()
        .expect("downcast WgpuKernel");

    let mut buffers = Vec::new();
    for _ in 0..6 {
        buffers.push(
            device
                .alloc(&BufferDesc::storage(64).with_label("cap_test_buf"))
                .expect("alloc cap_test_buf"),
        );
    }

    for b in &buffers {
        let _bg = bounded_cache
            .get_or_create(
                device.raw_device(),
                wgpu_kernel.id(),
                wgpu_kernel.bind_group_layout_0(),
                &[BufferRef::entire(b.as_ref())],
            )
            .expect("get_or_create");
    }

    assert_eq!(
        bounded_cache.len(),
        4,
        "BindGroupCache length must never exceed capacity 4"
    );
    assert!(
        !bounded_cache.contains_buffer(buffers[0].handle().0),
        "Oldest buffer 0 must have been evicted when capacity 4 was exceeded"
    );
    assert!(
        !bounded_cache.contains_buffer(buffers[1].handle().0),
        "Second oldest buffer 1 must have been evicted when capacity 4 was exceeded"
    );
    assert!(
        bounded_cache.contains_buffer(buffers[5].handle().0),
        "Newest buffer 5 must remain in BindGroupCache"
    );

    // Explicit evict_buffer call
    bounded_cache.evict_buffer(buffers[5].handle().0);
    assert!(!bounded_cache.contains_buffer(buffers[5].handle().0));
    assert_eq!(bounded_cache.len(), 3);
}

#[test]
fn test_l165_e1_device_lost_verbatim_message_labels_alignment_and_reset_transient_caches() {
    use gpu_compute::{
        DeviceError,
        wgpu::{
            DEFAULT_WGPU_BUFFER_LABEL, STAGING_READBACK_BUFFER_LABEL, UNIFORM_RING_BUFFER_LABEL,
            WgpuBuffer, aligned_wgpu_buffer_size, normalize_wgpu_buffer_label,
        },
    };

    assert_eq!(DEFAULT_WGPU_BUFFER_LABEL, "wgpu_buffer");
    assert_eq!(STAGING_READBACK_BUFFER_LABEL, "wgpu_staging_readback");
    assert_eq!(UNIFORM_RING_BUFFER_LABEL, "wgpu_uniform_ring");
    assert_eq!(normalize_wgpu_buffer_label(None), "wgpu_buffer");
    assert_eq!(normalize_wgpu_buffer_label(Some("")), "wgpu_buffer");
    assert_eq!(normalize_wgpu_buffer_label(Some("   ")), "wgpu_buffer");
    assert_eq!(
        normalize_wgpu_buffer_label(Some("kda_norm_qk")),
        "kda_norm_qk"
    );

    assert_eq!(aligned_wgpu_buffer_size(0), 4);
    assert_eq!(aligned_wgpu_buffer_size(1), 4);
    assert_eq!(aligned_wgpu_buffer_size(4), 4);
    assert_eq!(aligned_wgpu_buffer_size(7), 8);
    assert_eq!(aligned_wgpu_buffer_size(13), 16);

    let Some(device) = try_wgpu_device() else {
        return;
    };

    // 1. Verify non-empty buffer labels and COPY_BUFFER_ALIGNMENT on unaligned sizes & writes
    let buf_none = device.alloc(&BufferDesc::storage(7)).expect("alloc 7B");
    let wgpu_none = buf_none
        .as_any()
        .downcast_ref::<WgpuBuffer>()
        .expect("downcast WgpuBuffer");
    assert_eq!(wgpu_none.label(), "wgpu_buffer");
    assert_eq!(wgpu_none.aligned_size_bytes(), 8);

    let buf_empty = device
        .alloc(&BufferDesc::storage(5).with_label(""))
        .expect("alloc empty label");
    let wgpu_empty = buf_empty
        .as_any()
        .downcast_ref::<WgpuBuffer>()
        .expect("downcast WgpuBuffer");
    assert_eq!(wgpu_empty.label(), "wgpu_buffer");
    assert_eq!(wgpu_empty.aligned_size_bytes(), 8);

    let payload = [11u8, 22, 33, 44, 55, 66, 77];
    buf_none
        .write_bytes(0, &payload)
        .expect("unaligned 7-byte write_bytes must succeed via COPY_BUFFER_ALIGNMENT padding");
    let mut readback = [0u8; 7];
    buf_none
        .read_bytes(0, &mut readback)
        .expect("unaligned 7-byte read_bytes must succeed");
    assert_eq!(readback, payload);

    // 2. Scoped validation error must record message in last_error_message without poisoning device
    let val_msg = "In Queue::write_buffer: Buffer with 'wgpu_buffer' label validation check";
    device.record_uncaptured_error(val_msg, false);
    assert!(
        !device.is_lost(),
        "Non-fatal validation error must not mark WgpuDevice lost"
    );
    assert_eq!(device.last_error_message().as_deref(), Some(val_msg));
    let _probe = device
        .alloc(&BufferDesc::storage(16).with_label("post_validation_probe"))
        .expect("allocation must succeed after non-fatal validation error");

    // 3. Fatal OutOfMemory/Internal error marks device lost and retains verbatim error text in DeviceError::DeviceLost
    let oom_msg = "Out of memory allocating 512 MiB Metal buffer in kda_norm_qk";
    device.record_uncaptured_error(oom_msg, true);
    assert!(device.is_lost());
    let lost_err = device
        .alloc(&BufferDesc::storage(16))
        .expect_err("alloc must fail with DeviceLost when marked lost");
    match lost_err {
        DeviceError::DeviceLost { reason } => {
            assert!(
                reason.contains(oom_msg),
                "DeviceError::DeviceLost reason '{reason}' must retain verbatim message '{oom_msg}'"
            );
        }
        other => panic!("expected DeviceError::DeviceLost, got {other:?}"),
    }

    // 4. Populate transient caches (BindGroupCache, ShadowBufferCache, UniformBufferRing) and verify reset_transient_caches
    let mut used = Vec::new();
    let _shadow = device
        .shadow_cache()
        .get_or_allocate(&device.device_arc(), &device.queue_arc(), 1024, &mut used)
        .expect("allocate shadow buffer");
    assert!(!device.shadow_cache().is_empty());

    let param_stride = device
        .uniform_ring()
        .alignment()
        .max(size_of::<WriteParams>() as u64);
    let slab_growth_dispatches =
        u32::try_from(UNIFORM_RING_CAPACITY_BYTES.div_euclid(param_stride) + EXTRA_SLAB_DISPATCHES)
            .expect("slab growth dispatch count fits u32");
    for idx in 0..slab_growth_dispatches {
        let p = WriteParams {
            slot_idx: idx,
            value: idx,
            _pad0: 0,
            _pad1: 0,
        };
        let (_bg, _offset) = device
            .uniform_ring()
            .write_params_with_bind_group(bytemuck::bytes_of(&p))
            .expect("write_params_with_bind_group");
    }
    assert!(
        device.uniform_ring().slab_count() >= 2,
        "{slab_growth_dispatches} dispatches at alignment {param_stride} B must grow uniform ring beyond 1 slab"
    );

    ComputeDevice::reset_transient_caches(&device);
    assert!(!device.is_lost());
    assert!(device.last_error_message().is_none());
    assert!(device.bind_group_cache().is_empty());
    assert!(device.shadow_cache().is_empty());
    assert_eq!(device.uniform_ring().slab_count(), 1);
}
