# `flm-safetensors`

<img align="right" src="../../assets/ferrislm-icon.svg" alt="ferrisLM logo" width="250" height="250">

Hardened `SafeTensors` and `GGUF v2/v3` container framing, 64-bit `ByteSource` abstractions, zero-copy memory mapping, and page-cache control for `ferrisLM`.

## Overview

`flm-safetensors` is GPU-free and provides untrusted checkpoint parsing, zero-copy slice access, and aligned bundle writing across native filesystems and browser OPFS handles:

- **Hardened `SafeTensors` parser (`header.rs`, `file.rs`)**: Enforces a 100 MiB header ceiling (`MAX_HEADER_BYTES`), non-overlapping disjoint byte intervals, and exact `shape.numel() * dtype.size_bytes()` validation across single-file and sharded (`.safetensors.index.json`) checkpoints.
- **64-bit `ByteSource` (`source.rs`)**: Uses `u64` lengths and offsets (`len() -> u64`, `read_exact_at(offset: u64, ...)`, `slice_u64(Range<u64>)`) across native `memmap2::Mmap`, aligned zero-copy `SliceSource`, and `wasm32` `OpfsSource` so multi-shard checkpoints past 4 GiB work on both 64-bit native and `wasm32` targets.
- **`GGUF v2/v3` framing & export (`gguf/mod.rs`, `writer/gguf.rs`)**: Parses into zero-copy `GgufMappedStore` views and writes 32-byte-aligned `GGUF v3` metadata, embedded tokenizers, chat templates, and quantized block tensors (`flm export --format gguf`).
- **16 KiB `EXPERT_BUNDLE_PACKED` & page-safe cache control (`repack_in_place.rs`, `advise.rs`, `page_cache_bypass.rs`, `pread_stats.rs`)**: Supports in-place 16 KiB-aligned expert repacking (`flm repack`), inner-page-rounded `madvise` (`WillNeed`, `Sequential`, `DontNeed`) / `mlock` hints, Apple `BulkLoadPageCacheBypass` (`F_NOCACHE`), and cached vs `O_DIRECT` weight-read accounting.

## Getting Started

```rust
use flm_safetensors::SafeTensors;

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let header = br#"{"weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
let mut data = Vec::new();
data.extend_from_slice(&(header.len() as u64).to_le_bytes());
data.extend_from_slice(header);
data.extend_from_slice(&[0u8; 8]);

let st = SafeTensors::from_bytes(&data)?;
assert_eq!(st.bytes("weight")?.len(), 8);
assert_eq!(st.tensor_file_range("weight")?.len(), 8);
# Ok(())
# }
```

## License

Licensed under either of [Apache License, Version 2.0](../../LICENSE-APACHE) or [MIT license](../../LICENSE-MIT) at your option.
