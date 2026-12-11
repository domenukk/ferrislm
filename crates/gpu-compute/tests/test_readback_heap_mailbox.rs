// verification-level: V5
//! Acceptance test for `L100.C.3`: Shader-written word in a persistently mapped Readback heap becomes host-visible without any `wait`.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::{sync::Arc, time::Duration};

use gpu_compute::{
    BindingType, BufferRef, ComputeDevice, Dispatch, KernelId, KernelSpec, MailboxSupport, Stage,
    WAIT_READ_BACKOFF_INITIAL, WAIT_READ_BACKOFF_MAX,
    vulkan::{Context, MemoryPolicy},
};

const TEST_SENTINEL_INIT: u32 = 0xAAAA_AAAA;
const TEST_VALUE_WRITTEN: u32 = 0xCAFE_BABE;
const TEST_HEAP_CAPACITY_BYTES: u64 = 1024;
const TEST_POLL_TIMEOUT_SECS: u64 = 5;

const MAILBOX_WRITE_WGSL: &str = include_str!("shaders/mailbox_write.tmpl.wgsl");

#[test]
fn test_readback_heap_mailbox_host_visible_without_wait() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx = Arc::new(Context::new()?);
    assert_eq!(
        ctx.caps().mailbox_support,
        MailboxSupport::PersistentlyMapped,
        "Vulkan context must report MailboxSupport::PersistentlyMapped"
    );

    let heap = ctx.heap(MemoryPolicy::Readback, TEST_HEAP_CAPACITY_BYTES)?;
    let mailbox_buf = heap.alloc_typed::<u32>(1, BindingType::Storage)?;
    mailbox_buf.write(&[TEST_SENTINEL_INIT])?;

    let spec = KernelSpec::new(KernelId::new("test_mailbox_write"), MAILBOX_WRITE_WGSL);
    let kernel = ctx.compile(&spec)?;

    let mut recorder = ctx.recorder()?;
    recorder.dispatch(
        kernel.as_ref(),
        Dispatch::linear(1),
        &[BufferRef::entire(&mailbox_buf)],
        &[],
    )?;
    recorder.barrier(Stage::Compute, Stage::Host)?;

    // Submit asynchronously without calling wait on the submission!
    let _submission = recorder.submit()?;

    // Poll the mapped memory directly with backoff
    let mut val = [0u32; 1];
    let mut pause = WAIT_READ_BACKOFF_INITIAL;
    let start = std::time::Instant::now();
    let timeout = Duration::from_secs(TEST_POLL_TIMEOUT_SECS);

    loop {
        mailbox_buf.read_into(&mut val)?;
        if val[0] == TEST_VALUE_WRITTEN {
            break;
        }
        assert!(
            start.elapsed() <= timeout,
            "Timed out waiting for shader-written word to become host-visible without wait: saw 0x{:08X}, expected 0x{:08X}",
            val[0],
            TEST_VALUE_WRITTEN
        );
        std::thread::park_timeout(pause);
        pause = (pause * 2).min(WAIT_READ_BACKOFF_MAX);
    }

    assert_eq!(val[0], TEST_VALUE_WRITTEN);
    Ok(())
}
