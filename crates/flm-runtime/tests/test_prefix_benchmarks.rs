// verification-level: V8
//! Test benchmarks for prefix caching I/O.
#![forbid(unsafe_code)]
#![cfg(test)]

use std::{fs, thread, time::Instant};

use fast_rands::{Rand, RomuDuoJrRand};
use flm_common::cache::PrefixCompatibilityKey;
use flm_runtime::prefix_cache::io;
use tempfile::tempdir;

#[test]
fn test_benchmark_stdread_vs_iouring() {
    let dir = tempdir().expect("tempdir");
    let key = PrefixCompatibilityKey {
        checkpoint_id: "test".into(),
        config_revision: "test".into(),
        active_lora_map: std::collections::BTreeMap::default(),
        quant_struct: "test".into(),
        dtype_sizes: std::collections::BTreeMap::default(),
        shader_revision_hash: "test".into(),
    };

    let mut paths = Vec::new();
    let mut expected_tensors = Vec::new();
    let mut rng = RomuDuoJrRand::with_seed(42);

    for i in 0..6 {
        let path = dir.path().join(format!("prefix_{i}.flmprefix"));

        let mut tensor_data = vec![0.0f32; 100_000]; // ~400KB per file
        for val in &mut tensor_data {
            *val = f32::from((rng.next() >> 48) as u16) / 65536.0;
        }

        let byte_slice = bytemuck::cast_slice(&tensor_data);
        let mut tensors = std::collections::BTreeMap::new();
        tensors.insert(
            "kda_state".to_owned(),
            io::PrefixTensorEntry {
                dtype: "F32".to_owned(),
                shape: vec![100_000],
                data_offsets: [0, u64::try_from(byte_slice.len()).unwrap_or(1)],
            },
        );
        let header_struct = io::PrefixSafetensorsHeader {
            metadata: io::PrefixSafetensorsMetadata {
                compatibility_key: serde_json::to_string(&key).expect("json key"),
                payload_xxh3: Some(format!("{:016x}", xxhash_rust::xxh3::xxh3_64(byte_slice))),
                committed_seq_len: None,
                slot_idx: None,
                checkpoint_layout: None,
            },
            tensors,
        };
        let header = header_struct
            .to_padded_json_string()
            .expect("header string");

        let header_bytes = header.as_bytes();
        let len_bytes = (u64::try_from(header_bytes.len()).unwrap_or(1)).to_le_bytes();
        let mut file_content = Vec::new();
        file_content.extend_from_slice(&len_bytes);
        file_content.extend_from_slice(header_bytes);
        file_content.extend_from_slice(byte_slice);

        fs::write(&path, &file_content).expect("write file");
        paths.push(path);
        expected_tensors.push(tensor_data);
    }

    // Benchmark StdRead
    let start_std = Instant::now();
    let std_threads: Vec<_> = paths
        .iter()
        .map(|path| {
            let p = path.clone();
            let k = key.clone();
            thread::spawn(move || io::load_prefix_std(&p, &k).expect("load prefix std"))
        })
        .collect();

    let mut loaded_std = Vec::new();
    for t in std_threads {
        loaded_std.push(t.join().expect("join std thread"));
    }
    let elapsed_std = start_std.elapsed();

    // Verify bit-for-bit parity
    for i in 0..6 {
        assert_eq!(loaded_std[i], expected_tensors[i]);
    }

    // Benchmark Mmap / IoUring
    let start_mmap = Instant::now();
    let mmap_threads: Vec<_> = paths
        .iter()
        .map(|path| {
            let p = path.clone();
            let k = key.clone();
            thread::spawn(move || io::load_prefix_mmap(&p, &k).expect("load prefix mmap"))
        })
        .collect();

    let mut loaded_mmap = Vec::new();
    for t in mmap_threads {
        loaded_mmap.push(t.join().expect("join mmap thread"));
    }
    let elapsed_mmap = start_mmap.elapsed();

    for i in 0..6 {
        assert_eq!(loaded_mmap[i], expected_tensors[i]);
    }

    println!("StdRead duration: {elapsed_std:?}");
    println!("Mmap / IoUring duration: {elapsed_mmap:?}");
}
