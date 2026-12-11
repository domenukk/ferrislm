// verification-level: V5
//! Real-browser 64-bit virtual OPFS shard addressing (`> 4 GiB`) and two-handle persistence helpers
//! invoked by `test_wasm_browser.rs`.

use flm_safetensors::SafeTensors;
use flm_web::{OpfsSource, open_opfs_file};
use futures::future::LocalBoxFuture;

const FOUR_GIB: u64 = 4_294_967_296;
const FIVE_GIB: u64 = 5_000_000_000;
const MAX_HEAP_BYTES: usize = 8 * 1024 * 1024;
const WASM_PAGE_BYTES: usize = 64 * 1024;
const TEST_OPFS_BACKEND_FILE: &str = "test_l67_5_3_backend_file.bin";
const TEST_OPFS_BACKEND_PAYLOAD: &[u8] =
    b"ferrisLM OPFS reality validation bytes: mocks must not shadow reality on wasm32!";

fn generate_pattern(start: usize, len: usize) -> Vec<u8> {
    (start..(start + len))
        .map(|i| (i.wrapping_mul(31).wrapping_add(17)).to_le_bytes()[0])
        .collect()
}

fn create_test_safetensors_bytes(name: &str, data: &[u8]) -> Vec<u8> {
    let hdr = format!(
        r#"{{"__metadata__":{{"format":"pt"}},"{name}":{{"dtype":"U8","shape":[{}],"data_offsets":[0,{}]}}}}"#,
        data.len(),
        data.len()
    );
    let hlen = u64::try_from(hdr.len()).expect("header_len u64");
    let mut out = Vec::new();
    out.extend_from_slice(&hlen.to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(data);
    out
}

/// Verifies sharded `OpfsSource` virtual 64-bit reads across and above the `4 GiB` boundary.
///
/// # Panics
/// Panics if OPFS handle creation, sharded reads, or gap/bounds checks fail.
#[must_use]
pub fn run_sharded_opfs_virtual_64bit_addressing_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        let h_low = open_opfs_file("shard_virtual_low.bin", true)
            .await
            .expect("open low shard");
        h_low.truncate(0).expect("truncate low");
        let pattern_low = generate_pattern(100, 64);
        h_low.write_all_at(0, &pattern_low).expect("write low");
        h_low.flush().expect("flush low");

        let h_high = open_opfs_file("shard_virtual_high_4g.bin", true)
            .await
            .expect("open high shard");
        h_high.truncate(0).expect("truncate high");
        let pattern_high = generate_pattern(500, 128);
        h_high.write_all_at(0, &pattern_high).expect("write high");
        h_high.flush().expect("flush high");

        let h_5g = open_opfs_file("shard_virtual_5g.bin", true)
            .await
            .expect("open 5g shard");
        h_5g.truncate(0).expect("truncate 5g");
        let pattern_5g = generate_pattern(900, 96);
        h_5g.write_all_at(0, &pattern_5g).expect("write 5g");
        h_5g.flush().expect("flush 5g");

        let s_low = OpfsSource::new("shard_virtual_low.bin", h_low).expect("source low");
        let s_high = OpfsSource::new("shard_virtual_high_4g.bin", h_high).expect("source high");
        let s_5g = OpfsSource::new("shard_virtual_5g.bin", h_5g).expect("source 5g");

        let sharded = OpfsSource::from_virtual_shards(
            "virtual_64bit_sharded.safetensors",
            vec![(FOUR_GIB - 64, s_low), (FOUR_GIB, s_high), (FIVE_GIB, s_5g)],
        )
        .expect("from_virtual_shards above 4 GiB");

        assert_eq!(sharded.shards().len(), 3);
        assert_eq!(sharded.total_bytes(), FIVE_GIB + 96);
        assert_eq!(flm_safetensors::ByteSource::len(&sharded), FIVE_GIB + 96);

        let mut read_high = vec![0u8; 128];
        flm_safetensors::ByteSource::read_exact_at(&sharded, FOUR_GIB, &mut read_high)
            .expect("read at 4 GiB virtual offset");
        assert_eq!(read_high, pattern_high);

        let mut boundary_buf = vec![0u8; 64];
        sharded
            .read_exact_at_u64(FOUR_GIB - 32, &mut boundary_buf)
            .expect("read across 4 GiB shard boundary");
        assert_eq!(boundary_buf.get(..32), pattern_low.get(32..64));
        assert_eq!(boundary_buf.get(32..64), pattern_high.get(..32));

        let mut read_5g = vec![0u8; 96];
        flm_safetensors::ByteSource::read_exact_at(&sharded, FIVE_GIB, &mut read_5g)
            .expect("read at 5 GB virtual offset");
        assert_eq!(read_5g, pattern_5g);

        let mut gap_buf = [0u8; 16];
        let gap_err = sharded
            .read_exact_at_u64(FOUR_GIB + 256, &mut gap_buf)
            .expect_err("unmapped virtual gap should error");
        assert!(
            gap_err.to_string().contains("unmapped gap"),
            "unexpected gap error: {gap_err}"
        );

        let oob_err = sharded
            .read_exact_at_u64(FIVE_GIB + 200, &mut gap_buf)
            .expect_err("out of bounds above 5 GB should error");
        assert!(
            oob_err.to_string().contains("out of bounds"),
            "unexpected oob error: {oob_err}"
        );
    })
}

/// Verifies flushed bytes written via one real OPFS sync handle are observed by a second handle.
///
/// # Panics
/// Panics if writing, flushing, reopening, or verifying bytes across OPFS handles fails.
#[must_use]
pub fn run_opfs_observable_from_second_handle_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        let first_handle = open_opfs_file(TEST_OPFS_BACKEND_FILE, true)
            .await
            .expect("open file via first OPFS handle");
        let written = first_handle
            .write_at(0, TEST_OPFS_BACKEND_PAYLOAD)
            .expect("write through first OPFS handle");
        assert_eq!(
            written,
            TEST_OPFS_BACKEND_PAYLOAD.len(),
            "all payload bytes written"
        );
        first_handle.flush().expect("flush first OPFS handle");

        let file_size = first_handle
            .get_size()
            .expect("get file size via first OPFS handle");
        let payload_len_u64 =
            u64::try_from(TEST_OPFS_BACKEND_PAYLOAD.len()).expect("len fits in u64");
        assert_eq!(
            file_size, payload_len_u64,
            "handle reports accurate file size"
        );
        first_handle.close();

        let second_handle = open_opfs_file(TEST_OPFS_BACKEND_FILE, false)
            .await
            .expect("open second handle from real OPFS");
        let second_size = second_handle
            .get_size()
            .expect("query size on second handle");
        assert_eq!(
            second_size, payload_len_u64,
            "second handle observes real file size"
        );

        let mut read_buf = vec![0u8; TEST_OPFS_BACKEND_PAYLOAD.len()];
        let read_count = second_handle
            .read_at(0, &mut read_buf)
            .expect("read from second handle");
        assert_eq!(
            read_count,
            TEST_OPFS_BACKEND_PAYLOAD.len(),
            "second handle read exact count"
        );
        assert_eq!(
            read_buf.as_slice(),
            TEST_OPFS_BACKEND_PAYLOAD,
            "second handle observes identical byte content in real OPFS"
        );
        second_handle.close();
    })
}

/// Verifies sharded `SafeTensors` reads tensors above `4 GiB` offsets with bounded wasm memory.
///
/// # Panics
/// Panics if sharded tensor reads fail or linear memory growth reaches `MAX_HEAP_BYTES`.
#[must_use]
pub fn run_opfs_byte_source_above_4gib_offsets_test() -> LocalBoxFuture<'static, ()> {
    Box::pin(async move {
        let pages_before = core::arch::wasm32::memory_size(0);

        let s0_bytes = create_test_safetensors_bytes("dummy_low", &[1, 2, 3, 4]);
        let s1_bytes = create_test_safetensors_bytes("tensor_above_4gib", &[42, 43, 44, 45]);

        let h0 = open_opfs_file("test_4gib_s0.safetensors", true)
            .await
            .expect("open s0 OPFS file");
        h0.write_all_at(0, &s0_bytes).expect("write s0 bytes");
        h0.flush().expect("flush s0");

        let h1 = open_opfs_file("test_4gib_s1.safetensors", true)
            .await
            .expect("open s1 OPFS file");
        h1.write_all_at(0, &s1_bytes).expect("write s1 bytes");
        h1.flush().expect("flush s1");

        let s0 = OpfsSource::new_with_virtual_len("s0.safetensors", h0, FOUR_GIB);
        let s1 = OpfsSource::new("s1.safetensors", h1).expect("shard1 OpfsSource");

        let st = SafeTensors::from_sharded_sources(vec![s0, s1], std::collections::BTreeMap::new())
            .expect("build sharded SafeTensors");

        let range = st
            .tensor_file_range_u64("tensor_above_4gib")
            .expect("range for tensor_above_4gib");
        assert!(
            range.start > FOUR_GIB,
            "Start offset must exceed 4 GiB: {}",
            range.start
        );

        let mut buf = [0u8; 4];
        st.read_tensor_exact("tensor_above_4gib", &mut buf)
            .expect("read tensor at > 4 GiB offset");
        assert_eq!(buf, [42, 43, 44, 45]);
        assert!(st.as_slice().is_empty());

        let wasm_pages = core::arch::wasm32::memory_size(0);
        let delta_pages = wasm_pages.saturating_sub(pages_before);
        let heap_bytes = delta_pages * WASM_PAGE_BYTES;
        assert!(
            heap_bytes < MAX_HEAP_BYTES,
            "Wasm linear memory growth ({heap_bytes} B, {delta_pages} pages) must be < 8 MiB",
        );
    })
}
