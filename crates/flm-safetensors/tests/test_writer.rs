// verification-level: V5
//! Integration tests for the streaming safetensors writer (`L74.A.1`).
#![cfg(test)]

use std::collections::BTreeMap;

use flm_common::{DType, Error, Result, Shape};
use flm_safetensors::{
    AtomicFileSafeTensorsWriter, CACHE_LINE_ALIGNMENT, DeclaredTensor, FILE_SAFETENSORS_INDEX,
    META_COMMAND_LINE, META_ESTIMATOR, META_GROUP_SIZE, META_SOURCE_DIGESTS, META_SOURCE_SCHEME,
    META_TARGET_SCHEME, META_WRITER_VERSION, MmapSource, SafeTensors, SafeTensorsWriter,
    ShardedSafeTensorsWriter, ShardedSource, TENSOR_PAYLOAD_ALIGNMENT, WriterProvenance,
};
use tempfile::TempDir;

#[test]
fn test_writer_roundtrip_alignment_and_provenance() -> Result<()> {
    let dir = TempDir::new()?;
    let final_path = dir.path().join("model.safetensors");

    let s_embed = Shape::new(&[8, 16]).map_err(|e| Error::Header(e.to_string()))?;
    let s_norm = Shape::new(&[16]).map_err(|e| Error::Header(e.to_string()))?;
    let s_qproj = Shape::new(&[16, 4]).map_err(|e| Error::Header(e.to_string()))?;

    let decls = vec![
        DeclaredTensor::new("model.embed_tokens.weight", DType::BF16, s_embed)?,
        DeclaredTensor::new("model.norm.weight", DType::F32, s_norm)?,
        DeclaredTensor::new(
            "model.layers.0.self_attn.q_proj.qweight",
            DType::U32,
            s_qproj,
        )?,
    ];

    let provenance = WriterProvenance {
        source_digests: vec!["sha256:1111222233334444".to_owned()],
        source_scheme: "Plain(BF16)".to_owned(),
        target_scheme: "Affine4".to_owned(),
        group_size: 64,
        estimator: "RoundToNearest".to_owned(),
        calibration_digest: Some("sha256:cal_corpus_01".to_owned()),
        writer_version: env!("CARGO_PKG_VERSION").to_owned(),
        command_line: "flm quantize --input tiny --output out".to_owned(),
    };
    let metadata = provenance.to_metadata_map();

    let mut writer = AtomicFileSafeTensorsWriter::create(&final_path, decls, metadata)?;
    assert!(!final_path.exists());

    let p_embed: Vec<u8> = (0..256u16).map(|i| (i & 0xFF) as u8).collect();
    let p_norm: Vec<u8> = (0..64u8).map(|i| i.wrapping_mul(3)).collect();
    let p_qproj: Vec<u8> = (0..256u16).map(|i| ((i + 7) & 0xFF) as u8).collect();

    writer.write_tensor("model.embed_tokens.weight", &p_embed)?;
    writer.write_tensor("model.norm.weight", &p_norm)?;
    writer.write_tensor("model.layers.0.self_attn.q_proj.qweight", &p_qproj)?;

    let receipt = writer.finish()?;
    assert!(final_path.exists());
    assert_eq!(receipt.payload_base % TENSOR_PAYLOAD_ALIGNMENT, 0);
    assert_eq!(receipt.payload_base % CACHE_LINE_ALIGNMENT, 0);
    assert_eq!(receipt.sha256_hex.len(), 64);

    let archive = SafeTensors::open(&final_path)?;
    assert_eq!(archive.payload_base_u64() % TENSOR_PAYLOAD_ALIGNMENT, 0);

    for name in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.layers.0.self_attn.q_proj.qweight",
    ] {
        let info = archive
            .tensor_info(name)
            .ok_or_else(|| Error::Tensor(format!("Missing tensor {name}")))?;
        assert_eq!(
            info.data_offsets.0 % TENSOR_PAYLOAD_ALIGNMENT,
            0,
            "Tensor {name} data_offsets.0 ({}) is not a multiple of 4096",
            info.data_offsets.0
        );
        assert_eq!(
            info.data_offsets.0 % CACHE_LINE_ALIGNMENT,
            0,
            "Tensor {name} data_offsets.0 ({}) is not a multiple of 64",
            info.data_offsets.0
        );
        let abs_range = archive.tensor_file_range_u64(name)?;
        assert_eq!(
            abs_range.start % TENSOR_PAYLOAD_ALIGNMENT,
            0,
            "Tensor {name} file offset ({}) is not a multiple of 4096",
            abs_range.start
        );
    }

    assert_eq!(
        archive.bytes("model.embed_tokens.weight")?,
        p_embed.as_slice()
    );
    assert_eq!(archive.bytes("model.norm.weight")?, p_norm.as_slice());
    assert_eq!(
        archive.bytes("model.layers.0.self_attn.q_proj.qweight")?,
        p_qproj.as_slice()
    );

    let meta = archive.metadata();
    assert_eq!(
        meta.get(META_SOURCE_DIGESTS).map(String::as_str),
        Some("sha256:1111222233334444")
    );
    assert_eq!(
        meta.get(META_SOURCE_SCHEME).map(String::as_str),
        Some("Plain(BF16)")
    );
    assert_eq!(
        meta.get(META_TARGET_SCHEME).map(String::as_str),
        Some("Affine4")
    );
    assert_eq!(meta.get(META_GROUP_SIZE).map(String::as_str), Some("64"));
    assert_eq!(
        meta.get(META_ESTIMATOR).map(String::as_str),
        Some("RoundToNearest")
    );
    assert_eq!(
        meta.get(META_WRITER_VERSION).map(String::as_str),
        Some(env!("CARGO_PKG_VERSION"))
    );
    assert_eq!(
        meta.get(META_COMMAND_LINE).map(String::as_str),
        Some("flm quantize --input tiny --output out")
    );

    Ok(())
}

#[test]
fn test_sharded_writer_opens_via_sharded_source_and_atomic_abort_cleans_up() -> Result<()> {
    let dir = TempDir::new()?;

    // 1. Verify kill/drop before finish leaves nothing under the final name
    let aborted_path = dir.path().join("aborted.safetensors");
    let shape_small = Shape::new(&[16]).map_err(|e| Error::Header(e.to_string()))?;
    {
        let mut aborted = AtomicFileSafeTensorsWriter::create(
            &aborted_path,
            vec![DeclaredTensor::new("w", DType::F32, shape_small)?],
            BTreeMap::new(),
        )?;
        aborted.begin_tensor("w")?;
        aborted.write_tensor_chunk(&[0xAAu8; 32])?;
        assert!(!aborted_path.exists());
    }
    assert!(!aborted_path.exists());

    // 2. Verify ShardedSafeTensorsWriter splits across shards and opens via ShardedSource & SafeTensors::open_sharded
    let shard_dir = TempDir::new()?;
    let tensor_shape = Shape::new(&[32, 32]).map_err(|e| Error::Header(e.to_string()))?; // 4096 bytes each (F32)
    let decls = vec![
        DeclaredTensor::new("layer.0.w", DType::F32, tensor_shape)?,
        DeclaredTensor::new("layer.1.w", DType::F32, tensor_shape)?,
        DeclaredTensor::new("layer.2.w", DType::F32, tensor_shape)?,
    ];

    let mut sharded =
        ShardedSafeTensorsWriter::create(shard_dir.path(), 8192, decls, BTreeMap::new())?;
    let t0: Vec<u8> = (0..4096usize)
        .map(|i| match u8::try_from(i % 251).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();
    let t1: Vec<u8> = (0..4096usize)
        .map(|i| match u8::try_from((i + 19) % 251).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();
    let t2: Vec<u8> = (0..4096usize)
        .map(|i| match u8::try_from((i + 73) % 251).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        })
        .collect();

    sharded.write_tensor("layer.0.w", &t0)?;
    sharded.write_tensor("layer.1.w", &t1)?;
    sharded.write_tensor("layer.2.w", &t2)?;

    let receipt = sharded.finish()?;
    assert_eq!(receipt.shard_files.len(), 3);

    let index_path = shard_dir.path().join(FILE_SAFETENSORS_INDEX);
    assert!(index_path.exists());

    // Open via SafeTensors::open_sharded (which builds a ShardedSource)
    let archive = SafeTensors::open_sharded(&index_path)?;
    assert_eq!(archive.bytes("layer.0.w")?, t0.as_slice());
    assert_eq!(archive.bytes("layer.1.w")?, t1.as_slice());
    assert_eq!(archive.bytes("layer.2.w")?, t2.as_slice());

    // Explicitly construct ShardedSource from the MmapSources and verify virtual offsets
    let mut mmap_sources = Vec::new();
    for shard_file in &receipt.shard_files {
        let shard_path = shard_dir.path().join(shard_file);
        let single_st = SafeTensors::open(&shard_path)?;
        for info in single_st.tensor_infos().values() {
            assert_eq!(info.data_offsets.0 % TENSOR_PAYLOAD_ALIGNMENT, 0);
        }
        mmap_sources.push(MmapSource::open(&shard_path)?);
    }
    let (sharded_src, base_offsets) = ShardedSource::new(mmap_sources);
    assert_eq!(base_offsets.len(), 3);
    let unified = SafeTensors::from_source(Box::new(sharded_src));
    // Note: ShardedSource over multiple files is accessed via SafeTensors::from_sharded_sources
    drop(unified);

    let mut mmap_sources_2 = Vec::new();
    for shard_file in &receipt.shard_files {
        mmap_sources_2.push(MmapSource::open(shard_dir.path().join(shard_file))?);
    }
    let via_sharded_sources = SafeTensors::from_sharded_sources(mmap_sources_2, BTreeMap::new())?;
    assert_eq!(via_sharded_sources.bytes("layer.0.w")?, t0.as_slice());
    assert_eq!(via_sharded_sources.bytes("layer.1.w")?, t1.as_slice());
    assert_eq!(via_sharded_sources.bytes("layer.2.w")?, t2.as_slice());

    Ok(())
}

#[test]
fn test_in_memory_writer_via_from_bytes() -> Result<()> {
    let shape = Shape::new(&[5, 3]).map_err(|e| Error::Header(e.to_string()))?;
    let decls = vec![DeclaredTensor::new("weights", DType::U8, shape)?];
    let mut bytes = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut bytes, decls, BTreeMap::new())?;
    let payload: Vec<u8> = (10..25u8).collect();
    writer.write_tensor("weights", &payload)?;
    let receipt = writer.finish()?;

    assert_eq!(receipt.total_bytes, bytes.len() as u64);
    assert_eq!(receipt.payload_base % TENSOR_PAYLOAD_ALIGNMENT, 0);
    let st = SafeTensors::from_bytes(&bytes)?;
    assert_eq!(st.bytes("weights")?, payload.as_slice());
    Ok(())
}
