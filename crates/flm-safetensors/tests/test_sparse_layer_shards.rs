// verification-level: V0
//! Integration tests for partial-disk filtered safetensors shard selection and opening.

use std::{collections::BTreeMap, fs, path::Path};

use flm_common::{DType, Error, Result, Shape};
use flm_safetensors::{
    DeclaredTensor, FILE_MODEL_SAFETENSORS, FILE_SAFETENSORS_INDEX, SafeTensors, SafeTensorsWriter,
    select_safetensors_shards,
};

const TOTAL_SHARDS: usize = 20;
const WORKER_LAYER_COUNT: usize = 18;
const TEST_METADATA_TOTAL_SIZE: u64 = 350_000_000_000;

fn shard_filename(one_based_idx: usize, total: usize) -> String {
    format!("model-{one_based_idx:05}-of-{total:05}.safetensors")
}

fn deterministic_payload(seed: u8, byte_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(byte_len);
    let mut rem = 0u8;
    for _ in 0..byte_len {
        out.push(seed.wrapping_mul(31).wrapping_add(rem));
        rem = if rem == 250 { 0 } else { rem + 1 };
    }
    out
}

fn write_safetensors_shard(path: &Path, tensors: &[(&str, [usize; 2], Vec<u8>)]) -> Result<()> {
    let mut decls = Vec::with_capacity(tensors.len());
    for (name, dims, _bytes) in tensors {
        decls.push(DeclaredTensor::new(*name, DType::F32, Shape::from(*dims))?);
    }
    let mut buf = Vec::new();
    let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())?;
    for (name, _dims, bytes) in tensors {
        writer.write_tensor(name, bytes)?;
    }
    let _receipt = writer.finish()?;
    fs::write(path, buf)?;
    Ok(())
}

#[derive(serde::Serialize)]
struct SyntheticIndexJson {
    metadata: SyntheticIndexMeta,
    weight_map: BTreeMap<String, String>,
}

#[derive(serde::Serialize)]
struct SyntheticIndexMeta {
    total_size: u64,
    format: &'static str,
}

/// Write a 20-shard synthetic DeepSeek-V3 / Qwen Flash checkpoint:
/// - shard 1: `model.embed_tokens.weight`
/// - shards 2..=19: decoder layers `0..18` (MLA + Qwen `linear_attn` + MoE experts)
/// - shard 20: `model.norm.weight` + `lm_head.weight`
fn build_20_shard_checkpoint(dir: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut weight_map = BTreeMap::new();
    let mut expected_bytes = BTreeMap::new();

    let shard1 = shard_filename(1, TOTAL_SHARDS);
    let embed_name = "model.embed_tokens.weight";
    let embed_data = deterministic_payload(1, 64);
    write_safetensors_shard(
        &dir.join(&shard1),
        &[(embed_name, [4, 4], embed_data.clone())],
    )?;
    weight_map.insert(embed_name.to_owned(), shard1);
    expected_bytes.insert(embed_name.to_owned(), embed_data);

    for layer_idx in 0..WORKER_LAYER_COUNT {
        let shard_idx = layer_idx + 2;
        let shard_name = shard_filename(shard_idx, TOTAL_SHARDS);
        let seed = u8::try_from(shard_idx).map_err(|err| Error::Header(err.to_string()))?;
        let attn_name = if layer_idx % 2 == 0 {
            format!("model.layers.{layer_idx}.self_attn.kv_a_proj_with_mqa.weight")
        } else {
            format!("model.layers.{layer_idx}.linear_attn.in_proj_qkv.weight")
        };
        let expert_name = format!("model.layers.{layer_idx}.mlp.experts.0.gate_proj.weight");
        let norm_name = format!("model.layers.{layer_idx}.input_layernorm.weight");

        let attn_bytes = deterministic_payload(seed, 64);
        let expert_bytes = deterministic_payload(seed.wrapping_add(50), 64);
        let norm_bytes = deterministic_payload(seed.wrapping_add(100), 16);

        write_safetensors_shard(
            &dir.join(&shard_name),
            &[
                (&attn_name, [4, 4], attn_bytes.clone()),
                (&expert_name, [4, 4], expert_bytes.clone()),
                (&norm_name, [1, 4], norm_bytes.clone()),
            ],
        )?;
        weight_map.insert(attn_name.clone(), shard_name.clone());
        weight_map.insert(expert_name.clone(), shard_name.clone());
        weight_map.insert(norm_name.clone(), shard_name);
        expected_bytes.insert(attn_name, attn_bytes);
        expected_bytes.insert(expert_name, expert_bytes);
        expected_bytes.insert(norm_name, norm_bytes);
    }

    let shard20 = shard_filename(TOTAL_SHARDS, TOTAL_SHARDS);
    let final_norm = "model.norm.weight";
    let lm_head = "lm_head.weight";
    let final_norm_bytes = deterministic_payload(200, 16);
    let lm_head_bytes = deterministic_payload(220, 64);
    write_safetensors_shard(
        &dir.join(&shard20),
        &[
            (final_norm, [1, 4], final_norm_bytes.clone()),
            (lm_head, [4, 4], lm_head_bytes.clone()),
        ],
    )?;
    weight_map.insert(final_norm.to_owned(), shard20.clone());
    weight_map.insert(lm_head.to_owned(), shard20);
    expected_bytes.insert(final_norm.to_owned(), final_norm_bytes);
    expected_bytes.insert(lm_head.to_owned(), lm_head_bytes);

    let index = SyntheticIndexJson {
        metadata: SyntheticIndexMeta {
            total_size: TEST_METADATA_TOTAL_SIZE,
            format: "pt",
        },
        weight_map,
    };
    let index_json = serde_json::to_string_pretty(&index)
        .map_err(|err| Error::Header(format!("serialize index: {err}")))?;
    fs::write(dir.join(FILE_SAFETENSORS_INDEX), index_json)?;
    Ok(expected_bytes)
}

#[test]
fn test_20_shard_worker_opens_single_local_shard_with_other_19_deleted() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let expected = build_20_shard_checkpoint(tmp.path())?;

    let target_layer = 7usize;
    let owned_shard_idx = target_layer + 2; // shard 9 of 20
    let owned_shard_name = shard_filename(owned_shard_idx, TOTAL_SHARDS);
    let layer_prefix = format!("model.layers.{target_layer}.");

    // Verify pure manifest shard selection before touching disk.
    let index_text = fs::read_to_string(tmp.path().join(FILE_SAFETENSORS_INDEX))?;
    let selected = select_safetensors_shards(&index_text, |name| name.starts_with(&layer_prefix))?;
    assert_eq!(selected.shard_files, vec![owned_shard_name.clone()]);
    assert_eq!(selected.matched_tensor_count, 3);
    assert_eq!(selected.total_tensor_count, 1 + WORKER_LAYER_COUNT * 3 + 2);
    assert_eq!(
        selected.total_size_bytes_metadata,
        Some(TEST_METADATA_TOTAL_SIZE)
    );

    // Physically delete all 19 non-owned shards from disk!
    for shard_idx in 1..=TOTAL_SHARDS {
        if shard_idx != owned_shard_idx {
            fs::remove_file(tmp.path().join(shard_filename(shard_idx, TOTAL_SHARDS)))?;
        }
    }
    let remaining_safetensors: Vec<String> = fs::read_dir(tmp.path())?
        .map(|res| {
            res.expect("read tempdir entry")
                .file_name()
                .into_string()
                .expect("utf-8 filename")
        })
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    assert_eq!(remaining_safetensors, vec![owned_shard_name.clone()]);

    // Unfiltered SafeTensors::open must fail because shard 1 is deleted.
    let full_err = SafeTensors::open(tmp.path()).expect_err("unfiltered open must fail");
    assert!(matches!(full_err, Error::Io(_)), "got: {full_err:?}");

    // Filtered open via directory, index path, and missing model.safetensors path all succeed.
    let st_dir = SafeTensors::open_filtered(tmp.path(), |name| name.starts_with(&layer_prefix))?;
    let st_idx =
        SafeTensors::open_sharded_filtered(tmp.path().join(FILE_SAFETENSORS_INDEX), |name| {
            name.starts_with(&layer_prefix)
        })?;
    let st_model_path =
        SafeTensors::open_filtered(tmp.path().join(FILE_MODEL_SAFETENSORS), |name| {
            name.starts_with(&layer_prefix)
        })?;

    for st in [&st_dir, &st_idx, &st_model_path] {
        assert_eq!(st.len(), 3);
        let expected_size_str = TEST_METADATA_TOTAL_SIZE.to_string();
        assert_eq!(
            st.metadata().get("total_size").map(String::as_str),
            Some(expected_size_str.as_str())
        );
        for suffix in [
            "linear_attn.in_proj_qkv.weight",
            "mlp.experts.0.gate_proj.weight",
            "input_layernorm.weight",
        ] {
            let full_name = format!("{layer_prefix}{suffix}");
            let want = expected.get(&full_name).expect("expected bytes present");
            assert_eq!(st.bytes(&full_name)?, want.as_slice());
        }
        assert!(st.desc("model.embed_tokens.weight").is_none());
        assert!(st.desc("lm_head.weight").is_none());
        assert!(
            st.desc("model.layers.0.self_attn.kv_a_proj_with_mqa.weight")
                .is_none()
        );
    }
    drop((st_dir, st_idx, st_model_path));

    // Delete worker's own shard as well: open_filtered MUST fail loudly with Error::Io.
    fs::remove_file(tmp.path().join(&owned_shard_name))?;
    let missing_owned_err =
        SafeTensors::open_filtered(tmp.path(), |name| name.starts_with(&layer_prefix))
            .expect_err("missing required worker shard must fail loudly");
    assert!(
        matches!(missing_owned_err, Error::Io(_)),
        "expected Error::Io when required shard missing, got: {missing_owned_err:?}"
    );
    Ok(())
}

#[test]
fn test_thin_coordinator_opens_embed_and_head_with_all_18_layer_shards_deleted() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let expected = build_20_shard_checkpoint(tmp.path())?;

    for shard_idx in 2..TOTAL_SHARDS {
        fs::remove_file(tmp.path().join(shard_filename(shard_idx, TOTAL_SHARDS)))?;
    }

    let st = SafeTensors::open_filtered(tmp.path(), |name| {
        name == "model.embed_tokens.weight"
            || name == "model.norm.weight"
            || name == "lm_head.weight"
    })?;
    assert_eq!(st.len(), 3);
    assert_eq!(
        st.bytes("model.embed_tokens.weight")?,
        expected["model.embed_tokens.weight"].as_slice()
    );
    assert_eq!(
        st.bytes("model.norm.weight")?,
        expected["model.norm.weight"].as_slice()
    );
    assert_eq!(
        st.bytes("lm_head.weight")?,
        expected["lm_head.weight"].as_slice()
    );
    Ok(())
}

#[test]
fn test_single_file_safetensors_delegates_through_open_filtered() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let single_path = tmp.path().join(FILE_MODEL_SAFETENSORS);
    let payload = deterministic_payload(42, 64);
    write_safetensors_shard(
        &single_path,
        &[(
            "model.layers.0.self_attn.q_proj.weight",
            [4, 4],
            payload.clone(),
        )],
    )?;

    let st = SafeTensors::open_filtered(tmp.path(), |_name| false)?;
    assert_eq!(
        st.bytes("model.layers.0.self_attn.q_proj.weight")?,
        payload.as_slice()
    );
    Ok(())
}

#[test]
fn test_select_and_open_filtered_reject_traversal_symlinks_and_stale_shards() -> Result<()> {
    for bad_shard in [
        "../secret.safetensors",
        "subdir/model-00001-of-00002.safetensors",
        "model\\evil.safetensors",
        "C:evil.safetensors",
        "",
    ] {
        let json = format!(
            r#"{{"metadata":{{"total_size":"1024"}},"weight_map":{{"model.layers.0.w":{bad_shard:?}}}}}"#
        );
        let err = select_safetensors_shards(&json, |_name| true)
            .expect_err("path traversal shard name must fail");
        assert!(matches!(err, Error::Header(_)), "got: {err:?}");
    }

    // String-encoded total_size and deduplicated sorted ordering.
    let valid_json = r#"{
        "metadata": {"total_size": "9876543210"},
        "weight_map": {
            "model.layers.3.b": "model-00004-of-00010.safetensors",
            "model.layers.2.a": "model-00002-of-00010.safetensors",
            "model.layers.3.a": "model-00004-of-00010.safetensors",
            "model.layers.9.z": "model-00010-of-00010.safetensors"
        }
    }"#;
    let selected = select_safetensors_shards(valid_json, |name| {
        name.starts_with("model.layers.2.") || name.starts_with("model.layers.3.")
    })?;
    assert_eq!(
        selected.shard_files,
        vec![
            "model-00002-of-00010.safetensors".to_owned(),
            "model-00004-of-00010.safetensors".to_owned(),
        ]
    );
    assert_eq!(selected.matched_tensor_count, 3);
    assert_eq!(selected.total_tensor_count, 4);
    assert_eq!(selected.total_size_bytes_metadata, Some(9_876_543_210));

    // Zero matched tensors errors cleanly on open_sharded_filtered.
    let tmp = tempfile::tempdir()?;
    let _expected = build_20_shard_checkpoint(tmp.path())?;
    let empty_err =
        SafeTensors::open_filtered(tmp.path(), |name| name.starts_with("model.layers.99."))
            .expect_err("empty shard selection must fail");
    assert!(matches!(empty_err, Error::Header(_)));

    // Swapped shard missing its indexed tensor fails loudly.
    let shard2_path = tmp.path().join(shard_filename(2, TOTAL_SHARDS));
    write_safetensors_shard(
        &shard2_path,
        &[(
            "unrelated.tensor.weight",
            [1, 4],
            deterministic_payload(9, 16),
        )],
    )?;
    let stale_err =
        SafeTensors::open_filtered(tmp.path(), |name| name.starts_with("model.layers.0."))
            .expect_err("swapped shard missing indexed tensor must fail");
    assert!(matches!(stale_err, Error::Header(_)));

    #[cfg(unix)]
    {
        let outside = tempfile::tempdir()?;
        let real_file = outside.path().join("real.safetensors");
        write_safetensors_shard(
            &real_file,
            &[(
                "model.layers.0.input_layernorm.weight",
                [1, 4],
                deterministic_payload(3, 16),
            )],
        )?;
        fs::remove_file(&shard2_path)?;
        std::os::unix::fs::symlink(&real_file, &shard2_path)?;
        let sym_err =
            SafeTensors::open_filtered(tmp.path(), |name| name.starts_with("model.layers.0."))
                .expect_err("symlinked shard must be rejected");
        assert!(matches!(sym_err, Error::Header(_)));
    }
    Ok(())
}
