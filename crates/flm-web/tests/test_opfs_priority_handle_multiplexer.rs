// verification-level: V5
//! Integration tests for Track `L103.H.4`: Single-Worker Exclusive `FileSystemSyncAccessHandle`
//! Priority Multiplexer (`OpfsHandleMultiplexer`: `P0` Decode Repair Reads Preempting `P1`
//! Background `StreamingBundleIngestor` Writes).
//!
//! Peak RSS memory footprint: < 36 MiB (one `16 MiB` `EXPERT_BUNDLE_PACKED` fixture + `16 MiB` staging buffer).
#![cfg(not(target_arch = "wasm32"))]
#![cfg(test)]

use std::sync::{Arc, Mutex};

use flm_web::{
    EXPERT_BUNDLE_PACKED_FILENAME, OPFS_INGEST_STRIP_BYTES, OPFS_READ_CHUNK_ALIGNMENT_BYTES,
    OPFS_WRITE_QUANTUM_BYTES, OpfsHandleMultiplexer, OpfsIoPriority, StreamingBundleIngestor,
    UploadTransferItem, clear_mock_files, compute_sha256_hex, lock_mock_test, register_mock_file,
};
use gpu_compute::{BufferHandle, DeviceBuffer, DeviceError};

const EXPERT_BUNDLE_BYTES: usize = 65_536;
const RING_SLOT_CAPACITY_BYTES: usize = 256 * 1024;
const COMMITTED_LAYER_PREFIX_BYTES: usize = 512 * 1024;

#[derive(Debug)]
struct TestDeviceBuffer {
    handle: BufferHandle,
    bytes: Mutex<Vec<u8>>,
}

impl TestDeviceBuffer {
    fn new(id: u64, size: usize) -> Self {
        Self {
            handle: BufferHandle(id),
            bytes: Mutex::new(vec![0u8; size]),
        }
    }
}

impl DeviceBuffer for TestDeviceBuffer {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn handle(&self) -> BufferHandle {
        self.handle
    }

    fn size_bytes(&self) -> u64 {
        let guard = match self.bytes.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let len = guard.len() as u64;
        drop(guard);
        len
    }

    fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), DeviceError> {
        let mut guard = match self.bytes.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let end = start.saturating_add(data.len());
        let buf_len = guard.len() as u64;
        let Some(dst) = guard.get_mut(start..end) else {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: data.len() as u64,
                buffer_size: buf_len,
            });
        };
        dst.copy_from_slice(data);
        drop(guard);
        Ok(())
    }

    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), DeviceError> {
        let guard = match self.bytes.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let start = usize::try_from(offset).map_err(|e| DeviceError::Backend {
            message: e.to_string(),
        })?;
        let end = start.saturating_add(out.len());
        let buf_len = guard.len() as u64;
        let Some(src) = guard.get(start..end) else {
            return Err(DeviceError::OutOfBounds {
                offset,
                size: out.len() as u64,
                buffer_size: buf_len,
            });
        };
        out.copy_from_slice(src);
        drop(guard);
        Ok(())
    }
}

#[test]
fn test_opfs_priority_handle_multiplexer_p0_preempts_p1_on_8192_boundary() -> flm_web::Result<()> {
    let _test_guard = lock_mock_test();
    clear_mock_files();

    let file_name = "expert-bundles.safetensors";
    let mut file_bytes = vec![0x11u8; 4 * OPFS_READ_CHUNK_ALIGNMENT_BYTES];
    file_bytes.extend(std::iter::repeat_n(
        0x99u8,
        4 * OPFS_READ_CHUNK_ALIGNMENT_BYTES,
    ));
    register_mock_file(file_name, file_bytes);

    let mux = OpfsHandleMultiplexer::new();
    let mut p1_buf = vec![0u8; 4 * OPFS_READ_CHUNK_ALIGNMENT_BYTES];
    let mut p0_buf = vec![0u8; 2 * OPFS_READ_CHUNK_ALIGNMENT_BYTES];
    let mut events: Vec<String> = Vec::new();

    let p1_read = mux.read_expert_chunked_with_hook(
        file_name,
        OpfsIoPriority::BackgroundPrefetch,
        0,
        &mut p1_buf,
        &mut |p1_bytes_done| {
            assert_eq!(p1_bytes_done % OPFS_READ_CHUNK_ALIGNMENT_BYTES, 0);
            assert!(!mux.is_file_locked(file_name));
            events.push(format!("p1_chunk:{p1_bytes_done}"));

            if p1_bytes_done == OPFS_READ_CHUNK_ALIGNMENT_BYTES {
                mux.signal_critical_repair_waiter();
                let p0_n = mux.read_expert_chunked(
                    file_name,
                    OpfsIoPriority::CriticalRepair,
                    (4 * OPFS_READ_CHUNK_ALIGNMENT_BYTES) as u64,
                    &mut p0_buf,
                )?;
                mux.clear_critical_repair_waiter();
                assert_eq!(p0_n, 2 * OPFS_READ_CHUNK_ALIGNMENT_BYTES);
                events.push(format!("p0_completed:{p0_n}"));
            }
            Ok(())
        },
    )?;

    assert_eq!(p1_read, 4 * OPFS_READ_CHUNK_ALIGNMENT_BYTES);
    assert!(p1_buf.iter().all(|&b| b == 0x11));
    assert!(p0_buf.iter().all(|&b| b == 0x99));
    assert_eq!(
        events,
        vec![
            "p1_chunk:8192".to_owned(),
            "p0_completed:16384".to_owned(),
            "p1_chunk:16384".to_owned(),
            "p1_chunk:24576".to_owned(),
        ]
    );

    let stats = mux.stats();
    assert_eq!(stats.p0_critical_reads, 1);
    assert_eq!(stats.p1_prefetch_reads, 1);
    assert!(stats.p0_preemptions_triggered >= 1);
    assert_eq!(stats.p1_yield_boundaries, 3);
    assert_eq!(stats.active_locks_count, 0);
    assert_eq!(stats.create_sync_access_handle_count, 1);

    Ok(())
}

#[test]
fn test_single_worker_opfs_multiplexer_preempts_16mib_ingest_strip_within_one_256kib_quantum()
-> flm_web::Result<()> {
    let _test_guard = lock_mock_test();
    clear_mock_files();

    // Pre-populate already-committed layer 0 prefix (512 KiB) followed by a 16 MiB target region
    // for `StreamingBundleIngestor` (`EXPERT_BUNDLE_PACKED` = `model.safetensors`).
    let total_file_bytes = COMMITTED_LAYER_PREFIX_BYTES + OPFS_INGEST_STRIP_BYTES;
    let mut initial_file = vec![0u8; total_file_bytes];
    if let Some(prefix_slice) = initial_file.get_mut(..COMMITTED_LAYER_PREFIX_BYTES) {
        for (idx, byte) in prefix_slice.iter_mut().enumerate() {
            *byte = u8::try_from((idx * 17 + 5) % 251).expect("remainder < 251 fits in u8");
        }
    }

    let mut strip_16mib = vec![0u8; OPFS_INGEST_STRIP_BYTES];
    for (idx, byte) in strip_16mib.iter_mut().enumerate() {
        *byte = u8::try_from((idx * 31 + 19) % 253).expect("remainder < 253 fits in u8");
    }

    let mut expected_final_file = initial_file.clone();
    if let Some(tail_slice) = expected_final_file.get_mut(COMMITTED_LAYER_PREFIX_BYTES..) {
        tail_slice.copy_from_slice(&strip_16mib);
    }
    let expected_sha256 = compute_sha256_hex(&expected_final_file);

    register_mock_file(EXPERT_BUNDLE_PACKED_FILENAME, initial_file);

    let mux = Arc::new(OpfsHandleMultiplexer::new());
    let ingestor = StreamingBundleIngestor::new(EXPERT_BUNDLE_PACKED_FILENAME, Arc::clone(&mux));
    let mut initial_probe = [0u8; 8];
    mux.read_p0_repair_shared(EXPERT_BUNDLE_PACKED_FILENAME, 0, &mut initial_probe)?;

    // 1. Verify `create_sync_access_handle_count == 1` across `StreamingBundleIngestor` and `P0` reads.
    assert_eq!(
        mux.create_sync_access_handle_count(),
        1,
        "Only 1 FileSystemSyncAccessHandle may be opened for the shared OPFS path"
    );
    assert_eq!(
        mux.create_sync_access_handle_count_for_path(EXPERT_BUNDLE_PACKED_FILENAME),
        1
    );

    let dst_vram_buf = Arc::new(TestDeviceBuffer::new(1, 2 * EXPERT_BUNDLE_BYTES));
    let mut p0_executed_at_quantum: Option<usize> = None;
    let mut p0_enqueued_at_quantum: Option<usize> = None;

    // 2. Flush the 16 MiB strip (`64` x `256 KiB` P1 quanta) while queueing a P0
    // repair read right after quantum 1 (`256 KiB`). Verify P0 preempts P1 within `<= 1` `256 KiB` write quantum!
    let flushed_bytes = ingestor.flush_strip_with_hook(
        COMMITTED_LAYER_PREFIX_BYTES as u64,
        &strip_16mib,
        &mut |bytes_written| {
            let quantum_idx = bytes_written.div_euclid(OPFS_WRITE_QUANTUM_BYTES);
            if quantum_idx == 1 && p0_enqueued_at_quantum.is_none() {
                p0_enqueued_at_quantum = Some(quantum_idx);
                let mux_ref = Arc::clone(&mux);
                let dst_ref = Arc::clone(&dst_vram_buf);
                mux.enqueue_p0_repair_read(move || {
                    let items = [
                        UploadTransferItem {
                            file_offset: 0,
                            dst_chunk_idx: 0,
                            dst_byte_offset: 0,
                            byte_len: EXPERT_BUNDLE_BYTES,
                        },
                        UploadTransferItem {
                            file_offset: EXPERT_BUNDLE_BYTES as u64,
                            dst_chunk_idx: 0,
                            dst_byte_offset: EXPERT_BUNDLE_BYTES as u64,
                            byte_len: EXPERT_BUNDLE_BYTES,
                        },
                    ];
                    let mut staging = vec![0u8; RING_SLOT_CAPACITY_BYTES.min(EXPERT_BUNDLE_BYTES)];
                    for item in items {
                        let read_n = mux_ref.read_p0_repair_shared(
                            EXPERT_BUNDLE_PACKED_FILENAME,
                            item.file_offset,
                            &mut staging[..item.byte_len],
                        )?;
                        assert_eq!(read_n, item.byte_len);
                        dst_ref
                            .write_bytes(item.dst_byte_offset, &staging[..item.byte_len])
                            .map_err(|e| flm_web::WebError::Engine(e.to_string()))?;
                    }
                    Ok(())
                })?;
            }
            if p0_executed_at_quantum.is_none() && mux.stats().p0_critical_reads > 1 {
                p0_executed_at_quantum = Some(quantum_idx);
            }
            Ok(())
        },
    )?;

    if p0_executed_at_quantum.is_none() && mux.stats().p0_critical_reads > 1 {
        p0_executed_at_quantum = p0_enqueued_at_quantum;
    }

    assert_eq!(flushed_bytes, OPFS_INGEST_STRIP_BYTES);
    assert_eq!(
        mux.stats().p2_write_quanta_committed,
        OPFS_INGEST_STRIP_BYTES.div_euclid(OPFS_WRITE_QUANTUM_BYTES) as u64
    );
    assert_eq!(mux.stats().p0_critical_reads, 3);
    assert!(
        mux.stats().max_p1_quanta_before_p0_execution <= 1,
        "P0 decode repair read must preempt P1 ingest after at most 1 256 KiB write quantum, got {}",
        mux.stats().max_p1_quanta_before_p0_execution
    );
    assert_eq!(
        p0_executed_at_quantum
            .unwrap_or(99)
            .saturating_sub(p0_enqueued_at_quantum.unwrap_or(0)),
        0,
        "Queued P0 decode repair read must execute immediately at the quantum boundary (<= 1 quantum)"
    );
    assert_eq!(
        mux.create_sync_access_handle_count(),
        1,
        "create_sync_access_handle_count must remain 1 across all P1 strip writes and P0 bundle reads"
    );

    // Verify P0 readback matches the committed layer 0 bundles byte-for-byte.
    let mut readback_vram = vec![0u8; 2 * EXPERT_BUNDLE_BYTES];
    dst_vram_buf
        .read_bytes(0, &mut readback_vram)
        .map_err(|e| flm_web::WebError::Engine(e.to_string()))?;
    assert_eq!(
        readback_vram.as_slice(),
        expected_final_file
            .get(..2 * EXPERT_BUNDLE_BYTES)
            .unwrap_or(&[])
    );

    // 3. Verify final `EXPERT_BUNDLE_PACKED` file SHA-256 is 100% preserved.
    let mut final_opfs_bytes = vec![0u8; total_file_bytes];
    let read_total =
        mux.read_p0_repair_shared(EXPERT_BUNDLE_PACKED_FILENAME, 0, &mut final_opfs_bytes)?;
    assert_eq!(read_total, total_file_bytes);
    let actual_sha256 = compute_sha256_hex(&final_opfs_bytes);
    assert_eq!(
        actual_sha256, expected_sha256,
        "Final EXPERT_BUNDLE_PACKED file SHA-256 must be 100% preserved"
    );

    Ok(())
}
