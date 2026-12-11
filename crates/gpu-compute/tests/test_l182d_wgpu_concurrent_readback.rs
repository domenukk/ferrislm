// verification-level: V5
//! Multi-threaded concurrent `WgpuBuffer` readback stress test (`L182.D` S3-2).
//!
//! Exercises 4 concurrent threads sharing a single `WgpuDevice` across 64 iterations of
//! both `TypedBuffer::read()` (`WgpuBuffer::read_bytes`) and `WgpuBuffer::read_many_bytes()`
//! to verify that `map_async` callback completion never races with another thread's
//! `device.poll(...)` draining `UserClosures`.
#![cfg(test)]
#![cfg(feature = "wgpu")]
#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::{
    io::Write as _,
    sync::{Arc, Barrier},
    thread,
};

use gpu_compute::{
    BufferDesc, ComputeDevice, DeviceBuffer, TypedBuffer,
    wgpu::{WgpuBuffer, WgpuDevice},
};

const WORKER_THREADS: usize = 4;
const ITERATIONS_PER_THREAD: usize = 64;
const SINGLE_READ_WORDS: usize = 128;
const BATCH_BUF_A_BYTES: u64 = 512;
const BATCH_BUF_B_BYTES: u64 = 768;
const BATCH_SLICE_A_OFFSET: u64 = 12;
const BATCH_SLICE_A_LEN: usize = 120;
const BATCH_SLICE_B_OFFSET: u64 = 37;
const BATCH_SLICE_B_LEN: usize = 191;
const REQUIRE_GPU_ENV_KEY: &str = "FLM_REQUIRE_GPU";
const PATTERN_MIX_PRIME: u32 = 0x9E37_79B9;
const BYTE_MIX_PRIME: u32 = 131;
const BYTE_MASK: u32 = 0xFF;

fn require_gpu_enabled() -> bool {
    std::env::var(REQUIRE_GPU_ENV_KEY).is_ok_and(|val| {
        let trimmed = val.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

fn setup_context_wgpu() -> Option<Arc<WgpuDevice>> {
    match WgpuDevice::new() {
        Ok(dev) => Some(Arc::new(dev)),
        Err(err) => {
            assert!(
                !require_gpu_enabled(),
                "{REQUIRE_GPU_ENV_KEY}=1 set, but WgpuDevice::new() failed: {err}"
            );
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

fn expected_word(thread_id: usize, iter: usize, word_idx: usize) -> u32 {
    let tid = u32::try_from(thread_id).expect("thread_id fits u32");
    let it = u32::try_from(iter).expect("iter fits u32");
    let wi = u32::try_from(word_idx).expect("word_idx fits u32");
    tid.wrapping_mul(PATTERN_MIX_PRIME)
        .wrapping_add(it.wrapping_mul(1_021))
        .wrapping_add(wi.wrapping_mul(17))
        ^ 0xA5A5_5A5A
}

fn fill_pattern_bytes(buf: &mut [u8], thread_id: usize, iter: usize, salt: u32) {
    let tid = u32::try_from(thread_id).expect("thread_id fits u32");
    let it = u32::try_from(iter).expect("iter fits u32");
    for (idx, slot) in buf.iter_mut().enumerate() {
        let i = u32::try_from(idx).expect("byte index fits u32");
        let mixed = tid
            .wrapping_mul(BYTE_MIX_PRIME)
            .wrapping_add(it.wrapping_mul(37))
            .wrapping_add(i.wrapping_mul(13))
            .wrapping_add(salt);
        *slot = u8::try_from(mixed & BYTE_MASK).expect("masked byte fits u8");
    }
}

#[test]
fn test_wgpu_concurrent_read_and_read_many_bytes_no_map_async_race() {
    let Some(device) = setup_context_wgpu() else {
        return;
    };
    let barrier = Arc::new(Barrier::new(WORKER_THREADS));
    let mut handles = Vec::with_capacity(WORKER_THREADS);

    for thread_id in 0..WORKER_THREADS {
        let dev = Arc::clone(&device);
        let sync_barrier = Arc::clone(&barrier);
        let handle = thread::Builder::new()
            .name(format!("wgpu_readback_worker_{thread_id}"))
            .spawn(move || {
                let device_ref: &dyn ComputeDevice = dev.as_ref();
                let typed_buf = TypedBuffer::<u32>::storage(device_ref, SINGLE_READ_WORDS)
                    .expect("allocate typed storage buffer");
                let batch_a = dev
                    .alloc(&BufferDesc::storage(BATCH_BUF_A_BYTES).with_label("l182d_batch_a"))
                    .expect("allocate batch_a");
                let batch_b = dev
                    .alloc(&BufferDesc::storage(BATCH_BUF_B_BYTES).with_label("l182d_batch_b"))
                    .expect("allocate batch_b");

                let mut expected_words = vec![0_u32; SINGLE_READ_WORDS];
                let mut src_a = vec![0_u8; usize::try_from(BATCH_BUF_A_BYTES).expect("fits usize")];
                let mut src_b = vec![0_u8; usize::try_from(BATCH_BUF_B_BYTES).expect("fits usize")];
                let mut out_a = vec![0_u8; BATCH_SLICE_A_LEN];
                let mut out_b = vec![0_u8; BATCH_SLICE_B_LEN];
                let a_start = usize::try_from(BATCH_SLICE_A_OFFSET).expect("fits usize");
                let b_start = usize::try_from(BATCH_SLICE_B_OFFSET).expect("fits usize");

                sync_barrier.wait();

                for iter in 0..ITERATIONS_PER_THREAD {
                    for (word_idx, slot) in expected_words.iter_mut().enumerate() {
                        *slot = expected_word(thread_id, iter, word_idx);
                    }
                    typed_buf
                        .write(&expected_words)
                        .expect("typed buffer write");
                    let got_words = typed_buf.read().expect("concurrent typed read");
                    assert_eq!(
                        got_words, expected_words,
                        "thread {thread_id} iter {iter}: TypedBuffer::read mismatch"
                    );

                    fill_pattern_bytes(&mut src_a, thread_id, iter, 0x11);
                    fill_pattern_bytes(&mut src_b, thread_id, iter, 0x73);
                    batch_a.write_bytes(0, &src_a).expect("write batch_a");
                    batch_b.write_bytes(0, &src_b).expect("write batch_b");

                    let first_buf_ref: &dyn DeviceBuffer = batch_a.as_ref();
                    let second_buf_ref: &dyn DeviceBuffer = batch_b.as_ref();
                    let mut requests: [(&dyn DeviceBuffer, u64, &mut [u8]); 2] = [
                        (first_buf_ref, BATCH_SLICE_A_OFFSET, out_a.as_mut_slice()),
                        (second_buf_ref, BATCH_SLICE_B_OFFSET, out_b.as_mut_slice()),
                    ];
                    WgpuBuffer::read_many_bytes(&mut requests)
                        .expect("concurrent WgpuBuffer::read_many_bytes");

                    assert_eq!(
                        Some(out_a.as_slice()),
                        src_a.get(a_start..a_start + BATCH_SLICE_A_LEN),
                        "thread {thread_id} iter {iter}: batched slice A mismatch"
                    );
                    assert_eq!(
                        Some(out_b.as_slice()),
                        src_b.get(b_start..b_start + BATCH_SLICE_B_LEN),
                        "thread {thread_id} iter {iter}: batched slice B mismatch"
                    );
                }
            })
            .expect("spawn readback worker thread");
        handles.push(handle);
    }

    for handle in handles {
        handle
            .join()
            .expect("concurrent wgpu readback worker thread must not panic");
    }
}
