// verification-level: V5
//! Integration tests for Track `L103.H.4`: `OpfsHandleMultiplexer` exclusive lease safety,
//! `256 KiB` download write quanta, and RAII `Drop` file-lock release.
#![cfg(not(target_arch = "wasm32"))]
#![cfg(test)]

use flm_web::{
    OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES, OPFS_READ_CHUNK_ALIGNMENT_BYTES, OpfsHandleMultiplexer,
    OpfsIoPriority, clear_mock_files, lock_mock_test, register_mock_file,
};

#[test]
fn test_opfs_handle_multiplexer_drop_releases_lock_and_quanta_writes() -> flm_web::Result<()> {
    let _test_guard = lock_mock_test();
    clear_mock_files();

    let shard_name = "shard-00001-of-00004.safetensors";
    register_mock_file(shard_name, vec![0u8; 4 * OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES]);

    let mux = OpfsHandleMultiplexer::new();
    assert!(!mux.is_file_locked(shard_name));

    // Acquire an exclusive handle and verify concurrent acquisition on the same file fails
    // rather than causing an unmediated browser InvalidStateError.
    {
        let guard = mux.acquire_handle(shard_name, OpfsIoPriority::CriticalRepair)?;
        assert!(mux.is_file_locked(shard_name));
        assert_eq!(mux.stats().active_locks_count, 1);
        assert!(
            mux.acquire_handle(shard_name, OpfsIoPriority::BackgroundPrefetch)
                .is_err()
        );
        let written = guard.write_at(0, &[0xAB; 64])?;
        assert_eq!(written, 64);
    }

    // Once `guard` drops, the file lock must be immediately released (`active_locks_count == 0`).
    assert!(!mux.is_file_locked(shard_name));
    assert_eq!(mux.stats().active_locks_count, 0);

    // Write 3 * 256 KiB via `write_download_quanta_with_hook` and verify the lock is released
    // between every 256 KiB quantum so P0/P1 expert reads can interleave.
    let payload = vec![0x5Au8; 3 * OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES];
    let mut boundary_offsets = Vec::new();
    let total_written =
        mux.write_download_quanta_with_hook(shard_name, 0, &payload, &mut |bytes_done| {
            assert!(!mux.is_file_locked(shard_name));
            assert_eq!(bytes_done % OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES, 0);
            boundary_offsets.push(bytes_done);
            Ok(())
        })?;
    assert_eq!(total_written, payload.len());
    assert_eq!(
        boundary_offsets,
        vec![
            OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES,
            2 * OPFS_DOWNLOAD_WRITE_QUANTUM_BYTES,
        ]
    );
    assert_eq!(mux.stats().p2_write_quanta_committed, 3);
    assert_eq!(mux.stats().p2_download_writes, 1);

    // Verify chunked P0 read retrieves the written payload accurately.
    let mut readback = vec![0u8; 4 * OPFS_READ_CHUNK_ALIGNMENT_BYTES];
    let n =
        mux.read_expert_chunked(shard_name, OpfsIoPriority::CriticalRepair, 0, &mut readback)?;
    assert_eq!(n, readback.len());
    assert!(readback.iter().all(|&b| b == 0x5A));
    assert_eq!(mux.stats().p0_critical_reads, 1);

    Ok(())
}
