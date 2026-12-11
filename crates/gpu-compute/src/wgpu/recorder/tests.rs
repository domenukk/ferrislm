use std::sync::Arc;

use crate::{
    buffer::{BufferDesc, BufferRef},
    device::ComputeDevice,
    dispatch::Dispatch,
    kernel::{KernelId, KernelSpec},
    wgpu::device::WgpuDevice,
};

const WRITE_PARAM_WGSL: &str = include_str!("../../../tests/shaders/write_param.tmpl.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WriteParams {
    slot_idx: u32,
    value: u32,
    _pad0: u32,
    _pad1: u32,
}

#[test]
fn test_l174_b2_interleaved_recorders_isolate_uniform_slots_across_async_submits() {
    let Ok(device) = WgpuDevice::new() else {
        return;
    };
    let kernel = device
        .compile(&KernelSpec::new(
            KernelId::new("interleaved_uniform_isolation"),
            WRITE_PARAM_WGSL,
        ))
        .expect("compile WRITE_PARAM_WGSL");

    let count_a: u32 = 2100;
    let count_b: u32 = 32;
    let count_c: u32 = 32;

    let buf_a = device
        .alloc(&BufferDesc::storage(u64::from(count_a) * 4).with_label("interleaved_out_a"))
        .expect("alloc buf_a");
    let buf_b = device
        .alloc(&BufferDesc::storage(u64::from(count_b) * 4).with_label("interleaved_out_b"))
        .expect("alloc buf_b");
    let buf_c = device
        .alloc(&BufferDesc::storage(u64::from(count_c) * 4).with_label("interleaved_out_c"))
        .expect("alloc buf_c");

    let mut rec_a = device.recorder().expect("recorder a");
    let mut rec_b = device.recorder().expect("recorder b");

    for i in 0..count_b {
        let pb = WriteParams {
            slot_idx: i,
            value: 0xB000_0000 | (i + 1),
            _pad0: 0,
            _pad1: 0,
        };
        rec_b
            .dispatch(
                kernel.as_ref(),
                Dispatch::linear(1),
                &[BufferRef::entire(buf_b.as_ref())],
                bytemuck::bytes_of(&pb),
            )
            .expect("dispatch rec_b");

        let pa = WriteParams {
            slot_idx: i,
            value: 0xA000_0000 | (i + 1),
            _pad0: 0,
            _pad1: 0,
        };
        rec_a
            .dispatch(
                kernel.as_ref(),
                Dispatch::linear(1),
                &[BufferRef::entire(buf_a.as_ref())],
                bytemuck::bytes_of(&pa),
            )
            .expect("dispatch rec_a interleaved");
    }

    for i in count_b..count_a {
        let pa = WriteParams {
            slot_idx: i,
            value: 0xA000_0000 | (i + 1),
            _pad0: 0,
            _pad1: 0,
        };
        rec_a
            .dispatch(
                kernel.as_ref(),
                Dispatch::linear(1),
                &[BufferRef::entire(buf_a.as_ref())],
                bytemuck::bytes_of(&pa),
            )
            .expect("dispatch rec_a tail");
    }

    let mut sub_a = rec_a.submit().expect("submit rec_a");

    let mut rec_c = device.recorder().expect("recorder c");
    for i in 0..count_c {
        let pc = WriteParams {
            slot_idx: i,
            value: 0xC000_0000 | (i + 1),
            _pad0: 0,
            _pad1: 0,
        };
        rec_c
            .dispatch(
                kernel.as_ref(),
                Dispatch::linear(1),
                &[BufferRef::entire(buf_c.as_ref())],
                bytemuck::bytes_of(&pc),
            )
            .expect("dispatch rec_c");
    }

    let mut sub_b = rec_b.submit().expect("submit rec_b");
    let mut sub_c = rec_c.submit().expect("submit rec_c");

    sub_a.wait().expect("wait sub_a");
    sub_b.wait().expect("wait sub_b");
    sub_c.wait().expect("wait sub_c");

    let read_u32s = |buf: &Arc<dyn crate::buffer::DeviceBuffer>, len: u32| -> Vec<u32> {
        let mut raw = vec![0u8; (len as usize) * 4];
        buf.read_bytes(0, &mut raw).expect("read_bytes");
        bytemuck::cast_slice(&raw).to_vec()
    };

    let out_b = read_u32s(&buf_b, count_b);
    for (i, &actual) in (0..count_b).zip(out_b.iter()) {
        let expected = 0xB000_0000 | (i + 1);
        assert_eq!(
            actual, expected,
            "rec_b slot {i} clobbered by rec_a/rec_c! got {actual:#x}, expected {expected:#x}"
        );
    }

    let out_c = read_u32s(&buf_c, count_c);
    for (i, &actual) in (0..count_c).zip(out_c.iter()) {
        let expected = 0xC000_0000 | (i + 1);
        assert_eq!(
            actual, expected,
            "rec_c slot {i} corrupted! got {actual:#x}, expected {expected:#x}"
        );
    }

    let out_a = read_u32s(&buf_a, count_a);
    for (i, &actual) in (0..count_a).zip(out_a.iter()) {
        let expected = 0xA000_0000 | (i + 1);
        assert_eq!(
            actual, expected,
            "rec_a slot {i} corrupted! got {actual:#x}, expected {expected:#x}"
        );
    }
}

#[test]
fn test_wgpu_recorder_rejects_unexpected_params_and_oversized_grid() {
    const NO_PARAMS_WGSL: &str = include_str!("../../../tests/shaders/cache_test.tmpl.wgsl");
    let Ok(device) = WgpuDevice::new() else {
        return;
    };
    let kernel = device
        .compile(&KernelSpec::new(
            KernelId::new("no_params_test"),
            NO_PARAMS_WGSL,
        ))
        .expect("compile NO_PARAMS_WGSL");
    let buf = device
        .alloc(&BufferDesc::storage(16).with_label("no_params_out"))
        .expect("alloc");
    let mut rec = device.recorder().expect("recorder");

    let params_err = rec.dispatch(
        kernel.as_ref(),
        Dispatch::linear(1),
        &[BufferRef::entire(buf.as_ref())],
        &[1u8, 2, 3, 4],
    );
    assert!(
        matches!(
            params_err,
            Err(crate::error::DeviceError::ParamsSizeMismatch {
                expected: 0,
                actual: 4,
                ..
            })
        ),
        "expected ParamsSizeMismatch when passing params to kernel without push constants, got: {params_err:?}"
    );

    let too_large = device
        .raw_device()
        .limits()
        .max_compute_workgroups_per_dimension
        .saturating_add(1);
    if too_large
        > device
            .raw_device()
            .limits()
            .max_compute_workgroups_per_dimension
    {
        let grid_err = rec.dispatch(
            kernel.as_ref(),
            Dispatch::linear(too_large),
            &[BufferRef::entire(buf.as_ref())],
            &[],
        );
        assert!(
            matches!(
                grid_err,
                Err(crate::error::DeviceError::ExecutionFailed { .. })
            ),
            "expected ExecutionFailed for workgroups exceeding limit, got: {grid_err:?}"
        );
    }
}

#[test]
fn test_l188e_disjoint_rw_ranges_avoid_shadow_copy_pass_splits() {
    const ADD_SEVEN_INTO_WGSL: &str =
        include_str!("../../../tests/shaders/add_seven_into.tmpl.wgsl");
    const WGPU_SAXPY_WGSL: &str = include_str!("../../../tests/shaders/wgpu_saxpy.tmpl.wgsl");
    const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
    const MIN_ALIGN_BYTES: u64 = 256;
    const BYTES_PER_WORD: u64 = 4;
    const WORKGROUP_SIZE: u32 = 64;
    const ADD_SEVEN_DELTA: u32 = 7;
    const SAXPY_ALPHA: f32 = 2.5;
    const SAXPY_BETA: f32 = 3.0;
    const F32_TOL: f32 = 1e-5;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct SaxpyParams {
        alpha: f32,
        beta: f32,
        pad0: u32,
        pad1: u32,
    }

    let require_gpu = std::env::var_os(ENV_REQUIRE_GPU)
        .is_some_and(|val| val == "1" || val.eq_ignore_ascii_case("true"));
    let device = match WgpuDevice::new() {
        Ok(dev) => dev,
        Err(err) if require_gpu => {
            panic!("{ENV_REQUIRE_GPU} is set but WgpuDevice::new() failed: {err}");
        }
        Err(err) => {
            eprintln!("skipping wgpu disjoint RW test (no GPU adapter): {err}");
            return;
        }
    };
    let add_seven_k = device
        .compile(&KernelSpec::new(
            KernelId::new("l188e_disjoint_rw_add_seven"),
            ADD_SEVEN_INTO_WGSL,
        ))
        .expect("compile add_seven_into");
    let saxpy_k = device
        .compile(&KernelSpec::new(
            KernelId::new("l188e_disjoint_ro_rw_saxpy"),
            WGPU_SAXPY_WGSL,
        ))
        .expect("compile wgpu_saxpy");
    let add_seven_wgpu = add_seven_k
        .as_any()
        .downcast_ref::<super::WgpuKernel>()
        .expect("WgpuKernel add_seven");
    let saxpy_wgpu = saxpy_k
        .as_any()
        .downcast_ref::<super::WgpuKernel>()
        .expect("WgpuKernel saxpy");

    let align = u64::from(
        device
            .raw_device()
            .limits()
            .min_storage_buffer_offset_alignment,
    )
    .max(MIN_ALIGN_BYTES);
    let total_bytes = usize::try_from(align * 2).expect("byte len fits usize");
    let words = usize::try_from(align.div_euclid(BYTES_PER_WORD)).expect("words fits usize");
    let words_u32 = u32::try_from(words).expect("words fits u32");
    let grid = Dispatch::linear(words_u32.div_ceil(WORKGROUP_SIZE));
    let dispatch_and_count = |k: &dyn crate::kernel::ComputeKernel,
                              wk: &super::WgpuKernel,
                              binds: &[BufferRef<'_>],
                              params: &[u8]|
     -> (usize, usize) {
        let mut rec = device.recorder().expect("recorder");
        rec.dispatch(k, grid, binds, params).expect("dispatch");
        let (redirects, copies) = {
            let concrete = rec
                .as_any_mut()
                .downcast_mut::<super::WgpuCommandRecorder>()
                .expect("downcast WgpuCommandRecorder");
            let redirects = concrete
                .shadow_aliased_writes(wk, binds)
                .expect("shadow_aliased_writes")
                .len();
            let copies = concrete
                .ops
                .iter()
                .filter(|op| matches!(op, super::RecordedOp::Copy { .. }))
                .count();
            (redirects, copies)
        };
        rec.submit().expect("submit").wait().expect("wait");
        (redirects, copies)
    };
    let alloc_seeded = |label: &'static str, lo: &[u8], hi: &[u8]| {
        let b = device
            .alloc(&BufferDesc::storage(align * 2).with_label(label))
            .expect("alloc test buf");
        b.write_bytes(0, lo).expect("write lo");
        b.write_bytes(align, hi).expect("write hi");
        b
    };
    let verify_add_seven = |label: &'static str, base: u32, tail: u32, overlap: bool| {
        let input: Vec<u32> = (0..words_u32).map(|i| base + i).collect();
        let buf = alloc_seeded(
            label,
            bytemuck::cast_slice(&input),
            bytemuck::cast_slice(&vec![tail; words]),
        );
        let binds = [
            BufferRef::slice(buf.as_ref(), 0, if overlap { align * 2 } else { align }),
            BufferRef::slice(buf.as_ref(), align, align),
        ];
        assert_eq!(
            super::buffer_ranges_disjoint(&binds[0], &binds[1]),
            !overlap
        );
        let counts = dispatch_and_count(add_seven_k.as_ref(), add_seven_wgpu, &binds, &[]);
        if overlap {
            assert!(counts.0 > 0 && counts.1 >= 2);
        } else {
            assert_eq!(counts, (0, 0));
        }
        let mut raw = vec![0_u8; total_bytes];
        buf.read_bytes(0, &mut raw).expect("read add_seven");
        let out: &[u32] = bytemuck::cast_slice(&raw);
        for (i, &val) in input.iter().enumerate() {
            assert_eq!((out[i], out[words + i]), (val, val + ADD_SEVEN_DELTA));
        }
    };

    verify_add_seven("l188e_disjoint_rw", 100, 0, false);

    let saxpy_in: Vec<f32> = (0..words)
        .map(|i| f32::from(u16::try_from(i + 1).expect("idx fits u16")))
        .collect();
    let saxpy_buf = alloc_seeded(
        "l188e_disjoint_ro_rw",
        bytemuck::cast_slice(&saxpy_in),
        bytemuck::cast_slice(&vec![0.0_f32; words]),
    );
    let saxpy_binds = [
        BufferRef::slice(saxpy_buf.as_ref(), 0, align),
        BufferRef::slice(saxpy_buf.as_ref(), align, align),
    ];
    let sp = SaxpyParams {
        alpha: SAXPY_ALPHA,
        beta: SAXPY_BETA,
        pad0: 0,
        pad1: 0,
    };
    assert_eq!(
        dispatch_and_count(
            saxpy_k.as_ref(),
            saxpy_wgpu,
            &saxpy_binds,
            bytemuck::bytes_of(&sp)
        ),
        (1, 2)
    );
    let mut raw_saxpy = vec![0_u8; total_bytes];
    saxpy_buf.read_bytes(0, &mut raw_saxpy).expect("read saxpy");
    let saxpy_out: &[f32] = bytemuck::cast_slice(&raw_saxpy);
    for (i, &x) in saxpy_in.iter().enumerate() {
        assert!((saxpy_out[i] - x).abs() <= F32_TOL);
        assert!((saxpy_out[words + i] - (SAXPY_ALPHA * x + SAXPY_BETA)).abs() <= F32_TOL);
    }

    verify_add_seven("l188e_overlap_rw", 200, 999, true);
}

#[test]
fn test_l192a_wgpu_dispatch_indirect_device_written_transition_and_zero_grid() {
    const INDIRECT_TEST_WGSL: &str =
        include_str!("../../../tests/shaders/l192a_indirect_scale.tmpl.wgsl");
    const ENV_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
    const SLOT_COUNT: usize = 32;
    const SENTINEL: u32 = 0xDEAD_BEEF;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct ScaleParams {
        factor: u32,
        base_slot: u32,
        pad0: u32,
        pad1: u32,
    }

    let require_gpu = std::env::var_os(ENV_REQUIRE_GPU)
        .is_some_and(|val| val == "1" || val.eq_ignore_ascii_case("true"));
    let device = match WgpuDevice::new() {
        Ok(dev) => dev,
        Err(err) if require_gpu => {
            panic!("{ENV_REQUIRE_GPU} is set but WgpuDevice::new() failed: {err}");
        }
        Err(err) => {
            eprintln!("skipping wgpu indirect test (no GPU adapter): {err}");
            return;
        }
    };
    let writer_k = device
        .compile(&KernelSpec::new(
            KernelId::new("l192a_indirect_writer"),
            WRITE_PARAM_WGSL,
        ))
        .expect("compile writer");
    let consumer_k = device
        .compile(&KernelSpec::new(
            KernelId::new("l192a_indirect_consumer"),
            INDIRECT_TEST_WGSL,
        ))
        .expect("compile consumer");

    // 9 u32 words: [2, 3, 1] at offset 0, [2, 0, 1] (zero Y!) at offset 12, then overwritten to [2, 2, 1] at offset 0.
    let indirect_buf = crate::typed::TypedBuffer::<u32>::storage(&device, 9).expect("indirect");
    let out_buf = crate::typed::TypedBuffer::<u32>::storage(&device, SLOT_COUNT).expect("out");
    out_buf.write(&[SENTINEL; SLOT_COUNT]).expect("seed out");

    let mut stream = crate::stream::CommandStream::recording(Arc::new(device)).expect("stream");
    // Unaligned and out-of-bounds indirect offsets fail cleanly without corrupting recording.
    assert!(matches!(
        stream.dispatch_indirect_with(
            consumer_k.as_ref(),
            &[&out_buf],
            bytemuck::bytes_of(&ScaleParams {
                factor: 10,
                base_slot: 0,
                pad0: 0,
                pad1: 0,
            }),
            &indirect_buf,
            2,
        ),
        Err(crate::error::DeviceError::UnalignedOffset {
            offset: 2,
            required_alignment: 4
        })
    ));
    assert!(matches!(
        stream.dispatch_indirect_with(
            consumer_k.as_ref(),
            &[&out_buf],
            bytemuck::bytes_of(&ScaleParams {
                factor: 10,
                base_slot: 0,
                pad0: 0,
                pad1: 0,
            }),
            &indirect_buf,
            28,
        ),
        Err(crate::error::DeviceError::OutOfBounds { .. })
    ));

    // Write [2, 3, 1] at bytes 0..12 and [2, 0, 1] at bytes 12..24 on GPU (STORAGE_READ_WRITE).
    for (slot_idx, value) in [(0u32, 2u32), (1, 3), (2, 1), (3, 2), (4, 0), (5, 1)] {
        stream
            .dispatch_with(
                writer_k.as_ref(),
                Dispatch::linear(1),
                &[&indirect_buf],
                bytemuck::bytes_of(&WriteParams {
                    slot_idx,
                    value,
                    _pad0: 0,
                    _pad1: 0,
                }),
            )
            .expect("write indirect word");
    }
    // Consume offset 0 ([2, 3, 1] -> 6 slots) and offset 12 ([2, 0, 1] -> 0 slots) in one command buffer.
    stream
        .dispatch_indirect_with(
            consumer_k.as_ref(),
            &[&out_buf],
            bytemuck::bytes_of(&ScaleParams {
                factor: 100,
                base_slot: 0,
                pad0: 0,
                pad1: 0,
            }),
            &indirect_buf,
            0,
        )
        .expect("indirect dispatch 1");
    stream
        .dispatch_indirect_with(
            consumer_k.as_ref(),
            &[&out_buf],
            bytemuck::bytes_of(&ScaleParams {
                factor: 999,
                base_slot: 8,
                pad0: 0,
                pad1: 0,
            }),
            &indirect_buf,
            12,
        )
        .expect("indirect zero-grid dispatch");
    // Now transition INDIRECT -> STORAGE_READ_WRITE -> INDIRECT on the same indirect_buf (reuse across blocks!).
    stream
        .dispatch_with(
            writer_k.as_ref(),
            Dispatch::linear(1),
            &[&indirect_buf],
            bytemuck::bytes_of(&WriteParams {
                slot_idx: 1,
                value: 2,
                _pad0: 0,
                _pad1: 0,
            }),
        )
        .expect("rewrite indirect gy=2");
    stream
        .dispatch_indirect_with(
            consumer_k.as_ref(),
            &[&out_buf],
            bytemuck::bytes_of(&ScaleParams {
                factor: 10,
                base_slot: 16,
                pad0: 0,
                pad1: 0,
            }),
            &indirect_buf,
            0,
        )
        .expect("indirect dispatch 2 after reuse");
    stream.submit_and_wait().expect("submit and wait");

    let got = out_buf.read().expect("read out");
    assert_eq!(&got[0..6], &[100, 101, 200, 201, 300, 301]);
    assert_eq!(
        &got[6..16],
        &[SENTINEL; 10],
        "zero-grid and tail slots must be untouched"
    );
    assert_eq!(&got[16..20], &[10, 11, 20, 21]);
    assert_eq!(
        &got[20..24],
        &[SENTINEL; 4],
        "reused gy=2 must not launch gy=3"
    );
}
