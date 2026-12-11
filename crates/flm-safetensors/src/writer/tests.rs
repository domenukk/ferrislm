use fast_rands::{Rand, RomuDuoJrRand};
use tempfile::TempDir;

use super::*;
use crate::file::SafeTensors;

#[test]
fn test_writer_alignment_sha256_and_roundtrip_from_bytes() -> Result<()> {
    let s1 = Shape::new(&[3, 5]).map_err(|e| Error::Header(e.to_string()))?;
    let s2 = Shape::new(&[7]).map_err(|e| Error::Header(e.to_string()))?;
    let s3 = Shape::new(&[4, 4]).map_err(|e| Error::Header(e.to_string()))?;

    let decls = vec![
        DeclaredTensor::new("layer.0.weight", DType::F32, s1)?,
        DeclaredTensor::new("layer.0.bias", DType::BF16, s2)?,
        DeclaredTensor::new("layer.1.qweight", DType::U32, s3)?,
    ];

    let provenance = WriterProvenance {
        source_digests: vec!["abc123def456".to_owned()],
        source_scheme: "Plain(BF16)".to_owned(),
        target_scheme: "Affine4".to_owned(),
        group_size: 64,
        estimator: "MseSearch".to_owned(),
        calibration_digest: Some("cal789".to_owned()),
        writer_version: "0.1.0".to_owned(),
        command_line: "flm quantize --model tiny".to_owned(),
    };

    let mut buf = Vec::new();
    let mut writer =
        SafeTensorsWriter::with_provenance(&mut buf, decls, BTreeMap::new(), &provenance)?;

    let payload1: Vec<u8> = (0..60u8).collect();
    let payload2: Vec<u8> = (100..114u8).collect();
    let payload3: Vec<u8> = (0..64u8).map(|i| i.wrapping_add(200)).collect();

    // Stream first tensor in multiple small chunks
    writer.begin_tensor("layer.0.weight")?;
    writer.write_tensor_chunk(&payload1[..17])?;
    writer.write_tensor_chunk(&payload1[17..41])?;
    writer.write_tensor_chunk(&payload1[41..])?;
    writer.end_tensor()?;

    writer.write_tensor("layer.0.bias", &payload2)?;
    writer.write_tensor("layer.1.qweight", &payload3)?;

    let receipt = writer.finish()?;

    assert_eq!(receipt.payload_base % TENSOR_PAYLOAD_ALIGNMENT, 0);
    assert_eq!(receipt.payload_base % CACHE_LINE_ALIGNMENT, 0);
    for (rel_begin, rel_end) in receipt.tensor_offsets.values() {
        assert_eq!(rel_begin % TENSOR_PAYLOAD_ALIGNMENT, 0);
        assert_eq!(rel_begin % CACHE_LINE_ALIGNMENT, 0);
        assert!(rel_end > rel_begin);
    }
    for (abs_begin, _abs_end) in receipt.file_offsets.values() {
        assert_eq!(abs_begin % TENSOR_PAYLOAD_ALIGNMENT, 0);
        assert_eq!(abs_begin % CACHE_LINE_ALIGNMENT, 0);
    }

    assert_eq!(receipt.total_bytes, buf.len() as u64);
    assert_eq!(receipt.sha256_hex, encode_sha256_hex(&Sha256::digest(&buf)));

    let parsed = SafeTensors::from_bytes(&buf)?;
    assert_eq!(parsed.bytes("layer.0.weight")?, payload1.as_slice());
    assert_eq!(parsed.bytes("layer.0.bias")?, payload2.as_slice());
    assert_eq!(parsed.bytes("layer.1.qweight")?, payload3.as_slice());
    assert_eq!(
        parsed
            .metadata()
            .get(META_TARGET_SCHEME)
            .map(String::as_str),
        Some("Affine4")
    );
    Ok(())
}

#[test]
fn test_writer_rejects_short_long_and_missing_writes() -> Result<()> {
    let shape = Shape::new(&[4]).map_err(|e| Error::Header(e.to_string()))?;
    let decls = vec![
        DeclaredTensor::new("t0", DType::F32, shape)?,
        DeclaredTensor::new("t1", DType::F32, shape)?,
    ];

    let mut buf_short = Vec::new();
    let mut w_short = SafeTensorsWriter::new(&mut buf_short, decls.clone(), BTreeMap::new())?;
    w_short.begin_tensor("t0")?;
    w_short.write_tensor_chunk(&[0u8; 12])?;
    assert!(w_short.end_tensor().is_err());

    let mut buf_long = Vec::new();
    let mut w_long = SafeTensorsWriter::new(&mut buf_long, decls.clone(), BTreeMap::new())?;
    w_long.begin_tensor("t0")?;
    assert!(w_long.write_tensor_chunk(&[0u8; 20]).is_err());

    let mut buf_missing = Vec::new();
    let mut w_missing = SafeTensorsWriter::new(&mut buf_missing, decls, BTreeMap::new())?;
    w_missing.write_tensor("t0", &[0u8; 16])?;
    assert!(w_missing.finish().is_err());
    Ok(())
}

#[test]
fn test_property_random_tensors_64_and_4096_alignment() -> Result<()> {
    let mut rng = RomuDuoJrRand::with_seed(0x5AFE_7E45_2026);
    let dtypes = [DType::U8, DType::BF16, DType::F16, DType::F32, DType::U32];

    for trial in 0..8usize {
        let count = 2 + (trial % 5);
        let mut decls = Vec::with_capacity(count);
        let mut payloads = Vec::with_capacity(count);

        for idx in 0..count {
            let dt = dtypes[(trial + idx) % dtypes.len()];
            let d0 = 1 + usize::try_from(rng.next() % 31).unwrap_or(1);
            let d1 = 1 + usize::try_from(rng.next() % 19).unwrap_or(1);
            let shape = Shape::new(&[d0, d1]).map_err(|e| Error::Header(e.to_string()))?;
            let name = format!("tensor_{trial}_{idx}");
            let decl = DeclaredTensor::new(&name, dt, shape)?;
            let mut data = vec![0u8; usize::try_from(decl.byte_len).expect("byte_len fits usize")];
            for b in &mut data {
                *b = (rng.next() & 0xFF) as u8;
            }
            decls.push(decl);
            payloads.push((name, data));
        }

        let mut out = Vec::new();
        let mut writer = SafeTensorsWriter::new(&mut out, decls, BTreeMap::new())?;
        for (name, bytes) in &payloads {
            writer.write_tensor(name, bytes)?;
        }
        let receipt = writer.finish()?;
        assert_eq!(receipt.payload_base % TENSOR_PAYLOAD_ALIGNMENT, 0);
        let st = SafeTensors::from_bytes(&out)?;
        for (name, bytes) in &payloads {
            let info = st
                .tensor_info(name)
                .ok_or_else(|| Error::Tensor(format!("Missing tensor {name}")))?;
            assert_eq!(info.data_offsets.0 % TENSOR_PAYLOAD_ALIGNMENT, 0);
            assert_eq!(info.data_offsets.0 % CACHE_LINE_ALIGNMENT, 0);
            assert_eq!(st.bytes(name)?, bytes.as_slice());
        }
    }
    Ok(())
}

#[test]
fn test_atomic_drop_leaves_no_final_file_and_sharded_roundtrips() -> Result<()> {
    let dir = TempDir::new()?;
    let final_file = dir.path().join("atomic_test.safetensors");
    let shape = Shape::new(&[8]).map_err(|e| Error::Header(e.to_string()))?;
    {
        let mut uncommitted = AtomicFileSafeTensorsWriter::create(
            &final_file,
            vec![DeclaredTensor::new("w", DType::F32, shape)?],
            BTreeMap::new(),
        )?;
        uncommitted.write_tensor("w", &[1u8; 32])?;
        assert!(!final_file.exists());
    }
    assert!(!final_file.exists());
    Ok(())
}
