// verification-level: V5
//! Unit tests for `ByteSource`, `MmapSource`, and `SliceSource`.
#![cfg(test)]

use std::io::Write;

use flm_safetensors::{Advice, ByteSource, MmapSource, SafeTensors, SliceSource};

#[test]
fn test_slice_source_basic_and_bounds() {
    let data = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
    let source = SliceSource::new(data.clone());

    assert_eq!(source.len(), 8);
    assert!(!source.is_empty());
    assert_eq!(source.as_slice(), Some(data.as_slice()));

    let mut buf = [0u8; 4];
    source.read_exact_at(2, &mut buf).expect("read_exact_at");
    assert_eq!(buf, [3, 4, 5, 6]);

    let slice = source.slice(1..5).expect("slice");
    assert_eq!(slice, &[2, 3, 4, 5]);

    // Bounds checking
    let oob_err = source
        .read_exact_at(6, &mut buf)
        .expect_err("out of bounds");
    assert!(matches!(oob_err, flm_common::Error::Tensor(_)));

    let oob_slice = source.slice(4..10).expect_err("slice out of bounds");
    assert!(matches!(oob_slice, flm_common::Error::Tensor(_)));

    // Advise and warm
    source.advise(0..4, Advice::WillNeed).expect("advise");
    source.warm(0..8);
}

#[test]
fn test_mmap_source_and_safetensors_integration() {
    let mut temp = tempfile::NamedTempFile::new().expect("tempfile");
    let header_json =
        r#"{"__metadata__":{"test":"val"},"t1":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len()).expect("header_len u64");

    temp.write_all(&header_len.to_le_bytes())
        .expect("write header len");
    temp.write_all(header_bytes).expect("write header");
    temp.write_all(&[10u8, 20, 30, 40]).expect("write payload");
    temp.flush().expect("flush");

    let source = MmapSource::open(temp.path()).expect("MmapSource open");
    assert!(source.len() >= 8 + header_len + 4);
    assert!(!source.is_empty());

    let mut prefix_buf = [0u8; 8];
    source
        .read_exact_at(0, &mut prefix_buf)
        .expect("read prefix");
    assert_eq!(prefix_buf, header_len.to_le_bytes());

    let st = SafeTensors::from_source(Box::new(source)).expect("SafeTensors from MmapSource");
    assert_eq!(st.len(), 1);
    assert_eq!(st.bytes("t1").expect("bytes"), &[10, 20, 30, 40]);

    let mut dest = [0u8; 4];
    st.read_tensor_exact("t1", &mut dest)
        .expect("read_tensor_exact");
    assert_eq!(dest, [10, 20, 30, 40]);

    // SliceSource integration with SafeTensors::from_source
    let full_file_bytes = std::fs::read(temp.path()).expect("read temp file");
    let slice_source = SliceSource::from_slice(&full_file_bytes);
    let st_slice =
        SafeTensors::from_source(Box::new(slice_source)).expect("SafeTensors from SliceSource");
    assert_eq!(st_slice.bytes("t1").expect("bytes"), &[10, 20, 30, 40]);
}

#[test]
fn test_safetensors_from_source_non_mapped() {
    #[derive(Debug)]
    struct MockStreamSource {
        data: Vec<u8>,
    }

    impl ByteSource for MockStreamSource {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn as_slice(&self) -> Option<&[u8]> {
            // Emulate non-memory-mapped source like OPFS
            None
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
            let offset_usize = usize::try_from(offset)
                .map_err(|err| flm_common::Error::Tensor(format!("Offset overflow: {err}")))?;
            let end = offset_usize
                .checked_add(buf.len())
                .ok_or_else(|| flm_common::Error::Tensor("Overflow".to_owned()))?;
            if end > self.data.len() {
                return Err(flm_common::Error::Tensor("OOB".to_owned()));
            }
            let src = &self.data[offset_usize..end];
            buf.copy_from_slice(src);
            Ok(())
        }

        fn advise(
            &self,
            _range: std::ops::Range<usize>,
            _advice: Advice,
        ) -> flm_common::Result<()> {
            Ok(())
        }

        fn warm(&self, _range: std::ops::Range<usize>) {}
    }

    let header_json = r#"{"weight":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#;
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len()).expect("header len");

    let mut full = Vec::new();
    full.extend_from_slice(&header_len.to_le_bytes());
    full.extend_from_slice(header_bytes);
    full.extend_from_slice(&[99u8, 100]);

    let mock = MockStreamSource { data: full };
    let st = SafeTensors::from_source(Box::new(mock)).expect("from non-mapped source");
    assert_eq!(st.len(), 1);

    // Zero-copy slice is not supported for non-mapped source
    assert!(st.bytes("weight").is_err());

    // Reading exact into provided buffer works!
    let mut out = [0u8; 2];
    st.read_tensor_exact("weight", &mut out)
        .expect("read_tensor_exact");
    assert_eq!(out, [99, 100]);
}

/// `L165.E.2`: `FilePreadSource` (iOS `mmap` `ENOMEM` fallback) never maps, refuses zero-copy
/// slicing with an error, and serves headers + tensors through positional reads.
#[test]
fn test_file_pread_source_safetensors_roundtrip() {
    let mut temp = tempfile::NamedTempFile::new().expect("tempfile");
    let header_json = r#"{"t1":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
    let header_len = u64::try_from(header_json.len()).expect("header_len u64");
    temp.write_all(&header_len.to_le_bytes())
        .expect("write len");
    temp.write_all(header_json.as_bytes())
        .expect("write header");
    temp.write_all(&[10u8, 20, 30, 40]).expect("write payload");
    temp.flush().expect("flush");

    let src = flm_safetensors::FilePreadSource::open(temp.path()).expect("pread open");
    assert!(
        src.as_slice().is_none(),
        "pread source must not expose a mapped slice"
    );
    assert!(
        src.slice(0..8).is_err(),
        "zero-copy slice must error, not silently succeed"
    );
    let mut oob = [0u8; 4];
    assert!(matches!(
        src.read_exact_at(src.len() - 2, &mut oob),
        Err(flm_common::Error::Tensor(_))
    ));

    let st = SafeTensors::from_source(Box::new(src)).expect("SafeTensors from FilePreadSource");
    assert!(st.bytes("t1").is_err());
    assert_eq!(
        &*st.tensor_bytes("t1").expect("tensor_bytes"),
        &[10, 20, 30, 40]
    );
}

#[test]
fn test_file_pread_source_cache_budget_front_nocache_and_small_slice_caching() {
    let mut temp = tempfile::NamedTempFile::new().expect("tempfile");
    let total_len = 256 * 1024usize;
    let payload: Vec<u8> = (0..total_len)
        .map(|i| u8::try_from(i % 251).expect("rem < 251"))
        .collect();
    temp.write_all(&payload).expect("write payload");
    temp.flush().expect("flush");

    // Keep trailing 128 KiB cached -> leading 128 KiB is the F_NOCACHE overflow window.
    let src =
        flm_safetensors::FilePreadSource::open_with_cache_budget(temp.path(), 128 * 1024).unwrap();
    let before = flm_safetensors::pread_io_snapshot();

    // 1. Bulk (>= 64 KiB) read in leading overflow window: exact bytes, routed to nocache on Apple.
    let mut front_bulk = vec![0u8; 64 * 1024];
    src.read_exact_at(0, &mut front_bulk)
        .expect("front bulk read");
    assert_eq!(&front_bulk[..], &payload[..64 * 1024]);
    let after_front_bulk = flm_safetensors::pread_io_snapshot().delta_since(&before);
    #[cfg(target_vendor = "apple")]
    assert!(
        after_front_bulk.nocache_bytes >= 64 * 1024,
        "bulk read in leading overflow window must route through F_NOCACHE on Apple"
    );
    #[cfg(not(target_vendor = "apple"))]
    assert!(after_front_bulk.cached_bytes >= 64 * 1024);

    // 2. Small (< 64 KiB, e.g. 24 KiB scales/biases) read in leading window stays cached.
    let before_small = flm_safetensors::pread_io_snapshot();
    let mut small_slice = vec![0u8; 24 * 1024];
    src.read_exact_at(16 * 1024, &mut small_slice)
        .expect("small read");
    assert_eq!(&small_slice[..], &payload[16 * 1024..40 * 1024]);
    let after_small = flm_safetensors::pread_io_snapshot().delta_since(&before_small);
    assert!(
        after_small.cached_bytes >= 24 * 1024,
        "sub-64KiB scales/biases read must stay cached"
    );

    // 3. Bulk read in trailing cached window (`offset >= 128 KiB`) stays cached (`scales`/`biases` tail).
    let before_tail = flm_safetensors::pread_io_snapshot();
    let mut tail_bulk = vec![0u8; 64 * 1024];
    src.read_exact_at(160 * 1024, &mut tail_bulk)
        .expect("tail bulk read");
    assert_eq!(&tail_bulk[..], &payload[160 * 1024..224 * 1024]);
    let after_tail = flm_safetensors::pread_io_snapshot().delta_since(&before_tail);
    assert!(
        after_tail.cached_bytes >= 64 * 1024,
        "trailing cached window read must use cached descriptor"
    );
}
