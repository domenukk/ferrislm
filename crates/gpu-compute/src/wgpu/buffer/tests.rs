//! Unit tests for [`super::WgpuBuffer`].

use super::{
    super::{device::WgpuDevice, submission::WgpuSubmission},
    *,
};
use crate::device::ComputeDevice;

#[test]
fn test_wgpu_buffer_read_bytes_async_and_submission_wait_async() {
    let Ok(dev) = WgpuDevice::new() else {
        return;
    };
    let desc = BufferDesc::storage(16);
    let buf = dev.alloc(&desc).expect("alloc");
    let payload = [10u8, 20, 30, 40, 50, 60, 70, 80];
    buf.write_bytes(0, &payload).expect("write_bytes");

    let wgpu_buf = buf
        .as_any()
        .downcast_ref::<WgpuBuffer>()
        .expect("downcast WgpuBuffer");

    let read_back =
        futures::executor::block_on(wgpu_buf.read_bytes_async(0, 8)).expect("read_bytes_async");
    assert_eq!(read_back, payload);

    let sub_idx = wgpu_buf.raw_queue().submit(None);
    let sub =
        WgpuSubmission::new_with_queue(wgpu_buf.device.to_arc(), wgpu_buf.queue.to_arc(), sub_idx);
    futures::executor::block_on(sub.wait_async()).expect("wait_async");
}

#[test]
fn test_wgpu_aligned_size_and_interior_unaligned_write_rejected() {
    assert_eq!(aligned_wgpu_buffer_size(0), 4);
    assert_eq!(aligned_wgpu_buffer_size(1), 4);
    assert_eq!(aligned_wgpu_buffer_size(5), 8);
    assert_eq!(
        aligned_wgpu_buffer_size(u64::MAX),
        !(::wgpu::COPY_BUFFER_ALIGNMENT - 1)
    );

    let Ok(dev) = WgpuDevice::new() else {
        return;
    };
    let buf = dev.alloc(&BufferDesc::storage(10)).expect("alloc");
    let err = buf.write_bytes(0, &[1u8, 2, 3]);
    assert!(
        matches!(err, Err(DeviceError::UnalignedOffset { offset: 3, .. })),
        "expected UnalignedOffset for interior unaligned write, got: {err:?}"
    );
    let off_err = buf.write_bytes(1, &[1u8, 2, 3, 4]);
    assert!(
        matches!(off_err, Err(DeviceError::UnalignedOffset { offset: 1, .. })),
        "expected UnalignedOffset for unaligned offset, got: {off_err:?}"
    );
    buf.write_bytes(8, &[0xAAu8, 0xBB])
        .expect("aligned-offset tail write");
    let mut out = [0u8; 2];
    buf.read_bytes(8, &mut out).expect("read back tail");
    assert_eq!(out, [0xAA, 0xBB]);
}

#[test]
fn test_l188c_read_pair_bytes_single_submit() {
    let Ok(dev) = WgpuDevice::new() else { return };
    let b1 = dev.alloc(&BufferDesc::storage(16)).expect("alloc b1");
    let b2 = dev.alloc(&BufferDesc::storage(32)).expect("alloc b2");
    b1.write_bytes(0, &[1, 2, 3, 4, 5, 6, 7, 8])
        .expect("write b1");
    b2.write_bytes(8, &[9, 10, 11, 12, 13, 14, 15, 16])
        .expect("write b2");
    let w1 = b1.as_any().downcast_ref::<WgpuBuffer>().expect("wgpu b1");
    let w2 = b2.as_any().downcast_ref::<WgpuBuffer>().expect("wgpu b2");
    let (mut o1, mut o2) = ([0u8; 8], [0u8; 8]);
    w1.read_pair_bytes(0, &mut o1, w2, 8, &mut o2)
        .expect("read_pair_bytes");
    assert_eq!(
        (o1, o2),
        ([1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16])
    );
}

#[test]
fn test_host_visible_uma_direct_write_and_enqueue_read_roundtrip() {
    let Ok(dev) = WgpuDevice::new() else { return };
    let buf = dev
        .alloc(
            &BufferDesc::storage(32)
                .with_host_visible()
                .with_label("uma_direct_test"),
        )
        .expect("alloc host_visible");
    let payload: [u32; 4] = [0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00];
    buf.write_bytes(4, bytemuck::cast_slice(&payload))
        .expect("direct write");
    let mut got = [0u8; 16];
    buf.read_bytes(4, &mut got).expect("direct read_bytes");
    assert_eq!(got, bytemuck::cast_slice::<u32, u8>(&payload));

    let ticket = dev
        .enqueue_read(buf.as_ref(), 4, 16)
        .expect("direct enqueue_read");
    #[cfg(target_vendor = "apple")]
    let polled = dev
        .poll_read(ticket)
        .expect("poll_read")
        .expect("direct UMA readback must be immediately ready when queue is idle");
    #[cfg(not(target_vendor = "apple"))]
    let polled = dev.wait_read(ticket).expect("wait_read");
    assert_eq!(polled, bytemuck::cast_slice::<u32, u8>(&payload));
}
