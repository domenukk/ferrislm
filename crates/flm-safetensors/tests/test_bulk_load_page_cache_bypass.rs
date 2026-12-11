// verification-level: V5
//! Bulk-load page-cache bypass (`BulkLoadPageCacheBypass`) and `pread_stats::record_weight_read`
//! accounting for `FilePreadSource` and unbuffered `O_DIRECT` / `F_NOCACHE` weight reads.
//!
//! Lives in its own test binary: the bypass scope and `pread_stats` counters are process-wide, so
//! they must not race the cached-routing assertions in `test_source.rs`.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{io::Write, sync::Mutex, time::Duration};

use flm_safetensors::{
    BulkLoadPageCacheBypass, ByteSource, FilePreadSource, pread_io_snapshot,
    pread_stats::record_weight_read, take_pread_io_delta,
};

static TEST_SERIAL: Mutex<()> = Mutex::new(());

const KIB: usize = 1024;
const PAYLOAD_BYTES: usize = 256 * KIB;
const BULK_READ_BYTES: usize = 128 * KIB;
const BULK_OFFSET_BYTES: u64 = 64 * KIB as u64;
const SMALL_READ_BYTES: usize = 8 * KIB;
const SMALL_OFFSET_BYTES: u64 = 200 * KIB as u64;
const PRIME_MODULUS: usize = 251;
const DIRECT_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
const CACHED_CHUNK_BYTES: u64 = 2 * 1024 * 1024;
const SYNTHETIC_IO_MILLIS: u64 = 10;

#[test]
fn bulk_reads_inside_load_scope_bypass_page_cache_even_within_cache_budget() {
    let _serial = TEST_SERIAL.lock().expect("test serial mutex");
    let mut temp = tempfile::NamedTempFile::new().expect("tempfile");
    let payload: Vec<u8> = (0..PAYLOAD_BYTES)
        .map(|i| u8::try_from(i % PRIME_MODULUS).expect("rem < 251"))
        .collect();
    temp.write_all(&payload).expect("write payload");
    temp.flush().expect("flush");

    // Budget covers the whole file, so outside a load scope every read would use the cache.
    let src = FilePreadSource::open_with_cache_budget(temp.path(), u64::MAX).expect("open");

    let guard = BulkLoadPageCacheBypass::begin();
    let before_bulk = pread_io_snapshot();
    let mut bulk = vec![0u8; BULK_READ_BYTES];
    src.read_exact_at(BULK_OFFSET_BYTES, &mut bulk)
        .expect("bulk read");
    let bulk_start = usize::try_from(BULK_OFFSET_BYTES).expect("fits usize");
    assert_eq!(
        &bulk[..],
        &payload[bulk_start..bulk_start + BULK_READ_BYTES]
    );
    let bulk_delta = pread_io_snapshot().delta_since(&before_bulk);
    #[cfg(target_vendor = "apple")]
    assert!(
        bulk_delta.nocache_bytes >= BULK_READ_BYTES as u64,
        "bulk load-time read must route through F_NOCACHE on Apple: {bulk_delta:?}"
    );
    #[cfg(not(target_vendor = "apple"))]
    {
        assert_eq!(
            bulk_delta.nocache_bytes, 0,
            "BulkLoadPageCacheBypass is a no-op off Apple targets for FilePreadSource: {bulk_delta:?}"
        );
        assert_eq!(
            bulk_delta.cached_bytes, BULK_READ_BYTES as u64,
            "{bulk_delta:?}"
        );
    }

    // Small reads (scales, biases, norms) stay on the cached descriptor even while loading.
    let before_small = pread_io_snapshot();
    let mut small = vec![0u8; SMALL_READ_BYTES];
    src.read_exact_at(SMALL_OFFSET_BYTES, &mut small)
        .expect("small read");
    let small_start = usize::try_from(SMALL_OFFSET_BYTES).expect("fits usize");
    assert_eq!(
        &small[..],
        &payload[small_start..small_start + SMALL_READ_BYTES]
    );
    let small_delta = pread_io_snapshot().delta_since(&before_small);
    assert_eq!(small_delta.nocache_bytes, 0, "{small_delta:?}");
    assert_eq!(
        small_delta.cached_bytes, SMALL_READ_BYTES as u64,
        "{small_delta:?}"
    );
    drop(guard);

    // After the load scope ends the cache budget applies again.
    assert!(!BulkLoadPageCacheBypass::is_active());
    let before_after = pread_io_snapshot();
    let mut after = vec![0u8; BULK_READ_BYTES];
    src.read_exact_at(0, &mut after).expect("post-load read");
    assert_eq!(&after[..], &payload[..BULK_READ_BYTES]);
    let after_delta = pread_io_snapshot().delta_since(&before_after);
    assert_eq!(after_delta.nocache_bytes, 0, "{after_delta:?}");
    assert_eq!(
        after_delta.cached_bytes, BULK_READ_BYTES as u64,
        "post-load bulk read inside the cache budget must use the cached descriptor: {after_delta:?}"
    );
}

#[test]
#[cfg(any(unix, windows))]
fn record_weight_read_separates_direct_io_and_cached_pread_alongside_bypass_guard() {
    let _serial = TEST_SERIAL.lock().expect("test serial mutex");
    let mut temp = tempfile::NamedTempFile::new().expect("tempfile");
    let payload: Vec<u8> = (0..PAYLOAD_BYTES)
        .map(|i| u8::try_from((i + 7) % PRIME_MODULUS).expect("rem < 251"))
        .collect();
    temp.write_all(&payload).expect("write payload");
    temp.flush().expect("flush");

    let src = FilePreadSource::open_with_cache_budget(temp.path(), u64::MAX).expect("open");
    let _reset_phase = take_pread_io_delta();
    let before = pread_io_snapshot();

    let outer = BulkLoadPageCacheBypass::begin();
    let inner = BulkLoadPageCacheBypass::begin();
    drop(inner);
    assert!(
        BulkLoadPageCacheBypass::is_active(),
        "outer BulkLoadPageCacheBypass scope must stay active after inner guard drops"
    );

    let mut small_buf = vec![0u8; SMALL_READ_BYTES];
    src.read_exact_at(0, &mut small_buf)
        .expect("small FilePreadSource read");
    record_weight_read(
        false,
        DIRECT_CHUNK_BYTES,
        Duration::from_millis(SYNTHETIC_IO_MILLIS),
    );
    record_weight_read(
        true,
        CACHED_CHUNK_BYTES,
        Duration::from_millis(SYNTHETIC_IO_MILLIS),
    );
    drop(outer);
    assert!(!BulkLoadPageCacheBypass::is_active());

    let phase_delta = take_pread_io_delta();
    let snap_delta = pread_io_snapshot().delta_since(&before);
    assert_eq!(phase_delta, snap_delta);
    assert_eq!(phase_delta.nocache_bytes, DIRECT_CHUNK_BYTES);
    assert_eq!(
        phase_delta.cached_bytes,
        CACHED_CHUNK_BYTES + SMALL_READ_BYTES as u64
    );
    assert_eq!(phase_delta.reads, 3);
    assert!(phase_delta.nocache_mib_per_s() > 0);
    assert!(phase_delta.cached_mib_per_s() > 0);
}
