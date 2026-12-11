// verification-level: V5
//! Tests for `ExpertStore` and zero-copy bundle extraction.
#![cfg(test)]

use std::{
    fs::File,
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{ExpertId, ExpertLayout, LayerIdx};
use flm_safetensors::SafeTensors;
use flm_stream::store::{
    BUNDLE_BYTES, EXPERT_DOWN_B_BYTES, EXPERT_DOWN_S_BYTES, EXPERT_DOWN_W_BYTES,
    EXPERT_GATE_B_BYTES, EXPERT_GATE_S_BYTES, EXPERT_GATE_W_BYTES, EXPERT_UP_B_BYTES,
    EXPERT_UP_S_BYTES, EXPERT_UP_W_BYTES, ExpertStore, NamingScheme,
};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempSafetensors {
    path: PathBuf,
}

impl Drop for TempSafetensors {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.path));
    }
}

fn build_expert_meta(
    num_experts: usize,
    current_offset: &mut usize,
    l: usize,
    spec: (&str, &str, &[usize], usize),
) -> (String, serde_json::Value) {
    let (suffix, dtype, shape, per_exp_len) = spec;
    let tensor_name = format!("model.layers.{l}.mlp.experts.{suffix}");
    let total_bytes = per_exp_len * num_experts;

    let mut tensor_meta = serde_json::Map::new();
    tensor_meta.insert(
        "dtype".to_owned(),
        serde_json::Value::String(dtype.to_owned()),
    );
    tensor_meta.insert(
        "shape".to_owned(),
        serde_json::Value::Array(
            shape
                .iter()
                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                .collect(),
        ),
    );
    tensor_meta.insert(
        "data_offsets".to_owned(),
        serde_json::Value::Array(vec![
            serde_json::Value::Number(serde_json::Number::from(*current_offset)),
            serde_json::Value::Number(serde_json::Number::from(*current_offset + total_bytes)),
        ]),
    );

    *current_offset += total_bytes;
    (tensor_name, serde_json::Value::Object(tensor_meta))
}

fn write_synthetic_payload(
    file: &mut File,
    header_map: &serde_json::Map<String, serde_json::Value>,
    total_bytes: usize,
) -> std::io::Result<()> {
    let header_json = serde_json::to_string(header_map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(header_bytes)?;

    let mut written = 0;
    let chunk_size = 64 * 1024;
    let chunk = vec![0xABu8; chunk_size];
    while written < total_bytes {
        let to_write = (total_bytes - written).min(chunk_size);
        if let Some(sub_chunk) = chunk.get(..to_write) {
            file.write_all(sub_chunk)?;
        }
        written += to_write;
    }
    file.flush()
}

/// Helper to generate a synthetic safetensors file with the exact Flm-8B expert tensor shapes.
/// Helper to generate a synthetic safetensors file with the exact Flm-8B expert tensor shapes.
fn create_synthetic_expert_safetensors(
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempSafetensors> {
    let id = COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "flm_test_expert_store_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "model_type".to_owned(),
        serde_json::Value::String("flm-test".to_owned()),
    );
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let per_expert_bytes: [(&str, &str, &[usize], usize); 9] = [
        (
            "gate_proj.weight",
            "U32",
            &[num_experts, 512, 192],
            EXPERT_GATE_W_BYTES,
        ),
        (
            "gate_proj.scales",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_GATE_S_BYTES,
        ),
        (
            "gate_proj.biases",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_GATE_B_BYTES,
        ),
        (
            "up_proj.weight",
            "U32",
            &[num_experts, 512, 192],
            EXPERT_UP_W_BYTES,
        ),
        (
            "up_proj.scales",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_UP_S_BYTES,
        ),
        (
            "up_proj.biases",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_UP_B_BYTES,
        ),
        (
            "down_proj.weight",
            "U32",
            &[num_experts, 1536, 64],
            EXPERT_DOWN_W_BYTES,
        ),
        (
            "down_proj.scales",
            "BF16",
            &[num_experts, 1536, 8],
            EXPERT_DOWN_S_BYTES,
        ),
        (
            "down_proj.biases",
            "BF16",
            &[num_experts, 1536, 8],
            EXPERT_DOWN_B_BYTES,
        ),
    ];

    let mut current_offset = 0usize;
    for l in 0..num_layers {
        for spec in per_expert_bytes {
            let (name, val) = build_expert_meta(num_experts, &mut current_offset, l, spec);
            header_map.insert(name, val);
        }
    }

    write_synthetic_payload(&mut file, &header_map, current_offset)?;

    Ok(TempSafetensors { path })
}

#[test]
fn test_expert_bundle_bytes_constant() {
    // Assert BUNDLE_BYTES == 1_327_104 per docs/design/gpu_and_streaming.md §7.1 and TODO L5.1
    assert_eq!(BUNDLE_BYTES, 1_327_104);

    let sum = EXPERT_GATE_W_BYTES
        + EXPERT_GATE_S_BYTES
        + EXPERT_GATE_B_BYTES
        + EXPERT_UP_W_BYTES
        + EXPERT_UP_S_BYTES
        + EXPERT_UP_B_BYTES
        + EXPERT_DOWN_W_BYTES
        + EXPERT_DOWN_S_BYTES
        + EXPERT_DOWN_B_BYTES;

    assert_eq!(sum, BUNDLE_BYTES);
}

#[test]
fn test_synthetic_expert_store() {
    let temp =
        create_synthetic_expert_safetensors(2, 4).expect("Failed to create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = ExpertStore::new(Arc::new(st));

    // Extract expert 1 of layer 0
    let bundle = store
        .bundle(LayerIdx::new(0), ExpertId::new(1))
        .expect("Failed to get bundle");

    assert_eq!(bundle.gate_w.len(), EXPERT_GATE_W_BYTES);
    assert_eq!(bundle.gate_s.len(), EXPERT_GATE_S_BYTES);
    assert_eq!(bundle.gate_b.len(), EXPERT_GATE_B_BYTES);
    assert_eq!(bundle.up_w.len(), EXPERT_UP_W_BYTES);
    assert_eq!(bundle.up_s.len(), EXPERT_UP_S_BYTES);
    assert_eq!(bundle.up_b.len(), EXPERT_UP_B_BYTES);
    assert_eq!(bundle.down_w.len(), EXPERT_DOWN_W_BYTES);
    assert_eq!(bundle.down_s.len(), EXPERT_DOWN_S_BYTES);
    assert_eq!(bundle.down_b.len(), EXPERT_DOWN_B_BYTES);

    assert_eq!(bundle.total_bytes(), BUNDLE_BYTES);

    // Assert Trap T4: Up-first ordering
    let up_first_slices = bundle.as_up_first_slices();
    assert_eq!(up_first_slices.len(), 9);
    assert_eq!(up_first_slices[0].len(), EXPERT_UP_W_BYTES);
    assert_eq!(up_first_slices[1].len(), EXPERT_UP_S_BYTES);
    assert_eq!(up_first_slices[2].len(), EXPERT_UP_B_BYTES);
    assert_eq!(up_first_slices[3].len(), EXPERT_GATE_W_BYTES);
    assert_eq!(up_first_slices[4].len(), EXPERT_GATE_S_BYTES);
    assert_eq!(up_first_slices[5].len(), EXPERT_GATE_B_BYTES);
    assert_eq!(up_first_slices[6].len(), EXPERT_DOWN_W_BYTES);
    assert_eq!(up_first_slices[7].len(), EXPERT_DOWN_S_BYTES);
    assert_eq!(up_first_slices[8].len(), EXPERT_DOWN_B_BYTES);

    // Test copy_to in up-first order
    let mut dst = vec![0u8; BUNDLE_BYTES];
    let copied = bundle.copy_to(&mut dst);
    assert_eq!(copied, BUNDLE_BYTES);

    // Test out of bounds expert
    let err = store.bundle(LayerIdx::new(0), ExpertId::new(4));
    assert!(err.is_err());

    // Test layer_block for whole-layer prefill
    let block = store
        .layer_block(LayerIdx::new(1))
        .expect("layer_block failed");
    assert_eq!(block.non_empty_part_count(), 9);
    assert_eq!(block.gate_w().len(), EXPERT_GATE_W_BYTES * 4);
    assert_eq!(block.up_w().len(), EXPERT_UP_W_BYTES * 4);
    assert_eq!(block.down_w().len(), EXPERT_DOWN_W_BYTES * 4);
    assert_eq!(block.gate.weight.len(), EXPERT_GATE_W_BYTES * 4);
    assert_eq!(block.up.weight.len(), EXPERT_UP_W_BYTES * 4);
    assert_eq!(block.down.weight.len(), EXPERT_DOWN_W_BYTES * 4);

    let view = store
        .layer_block_view(LayerIdx::new(1))
        .expect("layer_block_view failed");
    assert_eq!(view.len(), 9);
}

fn build_mixtral_meta(
    layer: usize,
    expert: usize,
    current_offset: &mut usize,
    spec: (&str, &str, &[usize], usize),
) -> (String, serde_json::Value) {
    let (suffix, dtype, shape, byte_len) = spec;
    let tensor_name = format!("model.layers.{layer}.block_sparse_moe.experts.{expert}.{suffix}");
    let mut tensor_meta = serde_json::Map::new();
    tensor_meta.insert(
        "dtype".to_owned(),
        serde_json::Value::String(dtype.to_owned()),
    );
    tensor_meta.insert(
        "shape".to_owned(),
        serde_json::Value::Array(
            shape
                .iter()
                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                .collect(),
        ),
    );
    tensor_meta.insert(
        "data_offsets".to_owned(),
        serde_json::Value::Array(vec![
            serde_json::Value::Number(serde_json::Number::from(*current_offset)),
            serde_json::Value::Number(serde_json::Number::from(*current_offset + byte_len)),
        ]),
    );
    *current_offset += byte_len;
    (tensor_name, serde_json::Value::Object(tensor_meta))
}

fn create_synthetic_mixtral_safetensors(
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempSafetensors> {
    let id = COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "flm_test_mixtral_store_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "model_type".to_owned(),
        serde_json::Value::String("mixtral".to_owned()),
    );
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let per_expert_specs: [(&str, &str, &[usize], usize); 9] = [
        ("w3.weight", "U32", &[512, 192], EXPERT_UP_W_BYTES),
        ("w3.scales", "BF16", &[512, 24], EXPERT_UP_S_BYTES),
        ("w3.biases", "BF16", &[512, 24], EXPERT_UP_B_BYTES),
        ("w1.weight", "U32", &[512, 192], EXPERT_GATE_W_BYTES),
        ("w1.scales", "BF16", &[512, 24], EXPERT_GATE_S_BYTES),
        ("w1.biases", "BF16", &[512, 24], EXPERT_GATE_B_BYTES),
        ("w2.weight", "U32", &[1536, 64], EXPERT_DOWN_W_BYTES),
        ("w2.scales", "BF16", &[1536, 8], EXPERT_DOWN_S_BYTES),
        ("w2.biases", "BF16", &[1536, 8], EXPERT_DOWN_B_BYTES),
    ];

    let mut current_offset = 0usize;
    for l in 0..num_layers {
        for e in 0..num_experts {
            for spec in per_expert_specs {
                let (name, val) = build_mixtral_meta(l, e, &mut current_offset, spec);
                header_map.insert(name, val);
            }
        }
    }

    write_synthetic_payload(&mut file, &header_map, current_offset)?;
    Ok(TempSafetensors { path })
}

#[test]
fn test_mixtral_per_expert_read_and_locality() {
    let temp = create_synthetic_mixtral_safetensors(2, 8)
        .expect("Failed to create synthetic Mixtral safetensors");
    let st = SafeTensors::open(&temp.path).expect("Failed to open SafeTensors");
    let store = ExpertStore::new(Arc::new(st));

    assert_eq!(store.layout(), ExpertLayout::PerExpert);
    assert_eq!(store.naming(), &NamingScheme::Mixtral);

    // Extract expert 3 of layer 1
    let bundle = store
        .bundle(LayerIdx::new(1), ExpertId::new(3))
        .expect("Failed to get Mixtral bundle");

    assert_eq!(bundle.gate_w.len(), EXPERT_GATE_W_BYTES);
    assert_eq!(bundle.gate_s.len(), EXPERT_GATE_S_BYTES);
    assert_eq!(bundle.gate_b.len(), EXPERT_GATE_B_BYTES);
    assert_eq!(bundle.up_w.len(), EXPERT_UP_W_BYTES);
    assert_eq!(bundle.up_s.len(), EXPERT_UP_S_BYTES);
    assert_eq!(bundle.up_b.len(), EXPERT_UP_B_BYTES);
    assert_eq!(bundle.down_w.len(), EXPERT_DOWN_W_BYTES);
    assert_eq!(bundle.down_s.len(), EXPERT_DOWN_S_BYTES);
    assert_eq!(bundle.down_b.len(), EXPERT_DOWN_B_BYTES);
    assert_eq!(bundle.total_bytes(), BUNDLE_BYTES);

    // Verify dynamic reading
    let mut dst = vec![0u8; BUNDLE_BYTES];
    let read_bytes = store
        .read_bundle_dynamic(LayerIdx::new(1), ExpertId::new(3), &mut dst)
        .expect("read_bundle_dynamic failed");
    assert_eq!(read_bytes, BUNDLE_BYTES);

    // Measure read locality for PerExpert layout
    let locality = store
        .measure_read_locality(LayerIdx::new(1), ExpertId::new(3))
        .expect("measure_read_locality failed");

    assert_eq!(locality.layout, ExpertLayout::PerExpert);
    assert_eq!(locality.total_bytes, BUNDLE_BYTES);
    assert_eq!(locality.file_span_bytes, BUNDLE_BYTES);
    assert!((locality.fragmentation_ratio - 1.0).abs() < 1e-6);
    assert_eq!(locality.chunk_count, 1);
    assert_eq!(locality.total_seek_distance, 0);
}

#[test]
fn test_read_locality_comparison_per_expert_vs_stacked() {
    let temp_stacked = create_synthetic_expert_safetensors(2, 8)
        .expect("Failed to create synthetic stacked safetensors");
    let st_stacked = SafeTensors::open(&temp_stacked.path).expect("Failed to open stacked");
    let store_stacked = ExpertStore::new(Arc::new(st_stacked));

    let temp_mixtral = create_synthetic_mixtral_safetensors(2, 8)
        .expect("Failed to create synthetic Mixtral safetensors");
    let st_mixtral = SafeTensors::open(&temp_mixtral.path).expect("Failed to open Mixtral");
    let store_mixtral = ExpertStore::new(Arc::new(st_mixtral));

    assert_eq!(store_stacked.layout(), ExpertLayout::Stacked);
    assert_eq!(store_mixtral.layout(), ExpertLayout::PerExpert);

    let locality_stacked = store_stacked
        .measure_read_locality(LayerIdx::new(0), ExpertId::new(2))
        .expect("stacked locality failed");
    let locality_mixtral = store_mixtral
        .measure_read_locality(LayerIdx::new(0), ExpertId::new(2))
        .expect("mixtral locality failed");

    // Stacked layout has 9 chunks with seeks across the tensor row strides
    assert_eq!(locality_stacked.chunk_count, 9);
    assert!(locality_stacked.file_span_bytes > locality_stacked.total_bytes);
    assert!(locality_stacked.fragmentation_ratio > 1.0);
    assert!(locality_stacked.total_seek_distance > 0);

    // PerExpert layout has 1 contiguous chunk and zero seek distance
    assert_eq!(locality_mixtral.chunk_count, 1);
    assert_eq!(
        locality_mixtral.file_span_bytes,
        locality_mixtral.total_bytes
    );
    assert!((locality_mixtral.fragmentation_ratio - 1.0).abs() < 1e-6);
    assert_eq!(locality_mixtral.total_seek_distance, 0);

    // Assert that PerExpert has strictly lower fragmentation and span than Stacked
    assert!(locality_mixtral.fragmentation_ratio < locality_stacked.fragmentation_ratio);
    assert!(locality_mixtral.file_span_bytes < locality_stacked.file_span_bytes);
    assert!(locality_mixtral.total_seek_distance < locality_stacked.total_seek_distance);
}

#[test]
fn test_layer_block_strongly_typed_and_optional_parts() {
    use flm_stream::{
        BiasSlice, LayerBlockRef, Projection, ProjectionBundleRef, ScaleSlice, WeightSlice,
    };

    // 1. Test newtype wrappers and LayerBlockRef construction directly
    let w = WeightSlice::new(&[1, 2, 3, 4]);
    let s = ScaleSlice::new(&[10, 20]);
    let b = BiasSlice::new(&[]);

    assert_eq!(w.len(), 4);
    assert_eq!(s.len(), 2);
    assert!(b.is_empty());
    assert_eq!(w.as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(&*w, &[1, 2, 3, 4]);

    let gate = ProjectionBundleRef::new(w, s, b);
    assert_eq!(gate.total_bytes(), 6);
    assert_eq!(gate.non_empty_part_count(), 2);

    let up = ProjectionBundleRef::from_slices(&[5, 6, 7, 8], &[30, 40], &[]);
    let down = ProjectionBundleRef::from_slices(&[9, 10, 11, 12], &[50, 60], &[]);

    let block = LayerBlockRef::new(gate, up, down);
    assert_eq!(block.total_bytes(), 18);
    assert_eq!(block.non_empty_part_count(), 6);
    assert_eq!(block.projection(Projection::Gate), gate);
    assert_eq!(block.projection(Projection::Up), up);
    assert_eq!(block.projection(Projection::Down), down);

    // Verify canonical vs up-first slice ordering (Trap T4)
    let canonical = block.as_slices();
    let up_first = block.as_up_first_slices();
    assert_eq!(canonical[0], &[1, 2, 3, 4]); // gate_w first
    assert_eq!(up_first[0], &[5, 6, 7, 8]); // up_w first

    // Verify dynamic BundleView filters empty bias slices (6 parts instead of 9)
    let view = block.to_bundle_view(
        ExpertLayout::Stacked,
        flm_common::QuantScheme::Affine4Bit { group_size: 64 },
    );
    assert_eq!(view.len(), 6);
    assert_eq!(view[0], &[5, 6, 7, 8]); // up_w
    assert_eq!(view[1], &[30, 40]); // up_s
    assert_eq!(view[2], &[1, 2, 3, 4]); // gate_w
    assert_eq!(view[3], &[10, 20]); // gate_s
}

#[test]
fn test_bundle_bytes_for_dims_8b_and_35b() {
    assert_eq!(
        flm_stream::store::bundle_bytes_for_dims(1536, 512, 64),
        1_327_104,
        "8B bundle bytes must be 1_327_104"
    );
    assert_eq!(
        BUNDLE_BYTES, 1_327_104,
        "BUNDLE_BYTES constant must equal 1_327_104"
    );
    assert_eq!(
        flm_stream::store::bundle_bytes_for_dims(2048, 512, 64),
        1_769_472,
        "35B bundle bytes must be 1_769_472"
    );
}

/// `L165.E.2`: an `ExpertStore` over a non-mapped `FilePreadSource` (iOS `mmap` `ENOMEM`
/// fallback) must produce byte-identical up-first bundles to the mmap-backed store.
#[test]
fn test_pread_store_bundle_matches_mmap_store() {
    use std::io::{Read, Seek, SeekFrom};
    let temp = create_synthetic_expert_safetensors(2, 3).expect("synthetic safetensors");
    // Overwrite the uniform 0xAB payload with a position-dependent pattern so ordering bugs show.
    {
        let mut f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&temp.path)
            .expect("reopen");
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).expect("read header len");
        let payload_start = 8 + u64::from_le_bytes(len_buf);
        let total = f.metadata().expect("meta").len();
        let payload_len = usize::try_from(total - payload_start).expect("payload len");
        let pattern: Vec<u8> = (0u8..251).cycle().take(payload_len).collect();
        f.seek(SeekFrom::Start(payload_start)).expect("seek");
        f.write_all(&pattern).expect("write pattern");
        f.flush().expect("flush");
    }

    let mmap_store = ExpertStore::new(Arc::new(SafeTensors::open(&temp.path).expect("mmap open")));
    let pread_src = flm_safetensors::FilePreadSource::open(&temp.path).expect("pread open");
    let pread_store = ExpertStore::new(Arc::new(
        SafeTensors::from_source(Box::new(pread_src)).expect("pread SafeTensors"),
    ));
    assert!(
        pread_store
            .bundle(LayerIdx::new(0), ExpertId::new(0))
            .is_err(),
        "zero-copy bundle must be unavailable on pread source"
    );

    let mut a = vec![0u8; BUNDLE_BYTES];
    let mut b = vec![0u8; BUNDLE_BYTES];
    for layer in 0..2 {
        for expert in 0..3 {
            let (l, e) = (LayerIdx::new(layer), ExpertId::new(expert));
            let na = mmap_store
                .read_bundle_dynamic(l, e, &mut a)
                .expect("mmap read");
            let nb = pread_store
                .read_bundle_dynamic(l, e, &mut b)
                .expect("pread read");
            assert_eq!(na, BUNDLE_BYTES);
            assert_eq!(nb, BUNDLE_BYTES);
            assert!(
                a == b,
                "pread bundle differs from mmap bundle at layer {layer} expert {expert}"
            );
        }
    }
    assert!(
        pread_store
            .read_bundle_dynamic(LayerIdx::new(0), ExpertId::new(3), &mut b)
            .is_err()
    );
}
