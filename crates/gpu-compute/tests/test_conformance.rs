// verification-level: V6
//! Conformance tests for [`gpu_compute::wgpu::WgpuDevice`] implementing [`gpu_compute::ComputeDevice`].
#![cfg(test)]
#![cfg(feature = "wgpu")]

use core::mem::size_of;
use std::sync::Arc;

use gpu_compute::{
    buffer::{BufferDesc, BufferRef},
    conformance,
    device::ComputeDevice,
    dispatch::Dispatch,
    error::DeviceError,
    kernel::{KernelId, KernelSpec},
    recorder::Stage,
    wgpu::{WgpuBuffer, WgpuDevice, WgpuKernel},
};

include!(concat!(env!("OUT_DIR"), "/test_shader.rs"));

const TEST_KERNEL_SAXPY_ID: KernelId = KernelId::new("test_saxpy");

fn double_shader() -> Result<String, DeviceError> {
    test_shader::double::Params::builder()
        .build()
        .expand()
        .map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SaxpyParams {
    alpha: f32,
    beta: f32,
    _pad0: u32,
    _pad1: u32,
}

fn wgpu_device() -> Result<Arc<dyn ComputeDevice>, DeviceError> {
    let dev = WgpuDevice::new().map_err(|e| DeviceError::Backend {
        message: e.to_string(),
    })?;
    Ok(Arc::new(dev))
}

#[test]
fn compute_device_caps_and_downcast() -> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;
    conformance::check_device_caps(&dev)?;
    assert!(dev.as_any().downcast_ref::<WgpuDevice>().is_some());
    Ok(())
}

#[test]
fn compute_device_buffer_alloc_read_write_and_downcast() -> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;
    let buf = conformance::check_device_buffer_alloc_read_write(&dev)?;
    assert!(buf.as_any().downcast_ref::<WgpuBuffer>().is_some());
    Ok(())
}

#[test]
fn compute_device_compile_kernel_and_downcast() -> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;
    let kernel = conformance::check_device_compile_kernel(&dev, &double_shader()?)?;
    assert!(kernel.as_any().downcast_ref::<WgpuKernel>().is_some());
    Ok(())
}

#[test]
fn compute_device_recorder_dispatch_and_execution() -> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;
    conformance::check_device_recorder_dispatch_and_execution(&dev, &double_shader()?)
}

#[test]
fn compute_device_recorder_saxpy_execution() -> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;

    let tmpl = test_shader::wgpu_saxpy::Params::builder()
        .build()
        .template();
    let spec =
        KernelSpec::new(TEST_KERNEL_SAXPY_ID, test_shader::wgpu_saxpy::SOURCE).with_template(&tmpl);
    let kernel = dev.compile(&spec)?;

    let count = 8usize;
    let size_bytes = u64::try_from(count * size_of::<f32>()).map_err(|e| DeviceError::Backend {
        message: e.to_string(),
    })?;

    let desc = BufferDesc::storage(size_bytes);
    let in_x = dev.alloc(&desc)?;
    let out_y = dev.alloc(&desc)?;

    let input_x: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    in_x.write_bytes(0, bytemuck::cast_slice(&input_x))?;

    let params = SaxpyParams {
        alpha: 3.0,
        beta: 5.0,
        _pad0: 0,
        _pad1: 0,
    };
    let params_bytes = bytemuck::bytes_of(&params);

    let mut recorder = dev.recorder()?;
    let ref_x = BufferRef::entire(in_x.as_ref());
    let ref_y = BufferRef::entire(out_y.as_ref());

    recorder.dispatch(
        kernel.as_ref(),
        Dispatch::new(1, 1, 1),
        &[ref_x, ref_y],
        params_bytes,
    )?;
    recorder.barrier(Stage::Compute, Stage::Host)?;

    let mut submission = recorder.submit()?;
    submission.wait()?;

    let mut result_bytes = [0u8; 8 * size_of::<f32>()];
    out_y.read_bytes(0, &mut result_bytes)?;
    let result_floats: &[f32] = bytemuck::cast_slice(&result_bytes);

    let expected: Vec<f32> = input_x.iter().map(|&x| 3.0 * x + 5.0).collect();
    assert_eq!(result_floats, &expected[..]);
    Ok(())
}

#[test]
fn compute_device_recorder_validations() -> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;
    conformance::check_device_recorder_validations(&dev, &double_shader()?)
}

#[test]
fn compute_device_recorder_copy_execution() -> Result<(), DeviceError> {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;
    conformance::check_device_recorder_copy_execution(&dev)
}

#[test]
fn compute_device_recorder_intra_buffer_copy_execution() -> Result<(), DeviceError> {
    const ARENA_SIZE_BYTES: u64 = 64;
    const SLICE_LEN_BYTES: u64 = 8;
    const DST_OFFSET_BYTES: u64 = 32;

    let _serial = conformance::serial_guard();
    let dev = wgpu_device()?;
    let arena = dev.alloc(&BufferDesc::storage(ARENA_SIZE_BYTES))?;
    arena.write_bytes(0, &conformance::TEST_PATTERN_ALT_8B)?;

    let mut recorder = dev.recorder()?;
    let src_ref = BufferRef::slice(arena.as_ref(), 0, SLICE_LEN_BYTES);
    let dst_ref = BufferRef::slice(arena.as_ref(), DST_OFFSET_BYTES, SLICE_LEN_BYTES);
    recorder.copy(src_ref, dst_ref)?;
    // Also verify self-copy at identical offset is a safe no-op.
    recorder.copy(dst_ref, dst_ref)?;
    recorder.barrier(Stage::Transfer, Stage::Host)?;
    let mut submission = recorder.submit()?;
    submission.wait()?;

    let mut read_dst = [0u8; conformance::TEST_PATTERN_ALT_8B.len()];
    arena.read_bytes(DST_OFFSET_BYTES, &mut read_dst)?;
    assert_eq!(read_dst, conformance::TEST_PATTERN_ALT_8B);
    Ok(())
}

#[test]
fn compute_device_conformance_suite() {
    let _serial = conformance::serial_guard();
    let dev = wgpu_device().expect("wgpu compute device initialization");
    conformance::run_device_conformance_suite(&dev).expect("conformance suite passed");
}
