// verification-level: V5
//! Tests for sharded safetensors archive loading (`model.safetensors.index.json`).
#![cfg(test)]

use std::fs;

use flm_safetensors::SafeTensors;
use tempfile::tempdir;

fn make_minimal_safetensors(tensor_name: &str, values: &[f32]) -> Vec<u8> {
    let byte_len = values.len() * 4;
    let header_str = format!(
        r#"{{"{tensor_name}":{{"dtype":"F32","shape":[{}],"data_offsets":[0,{byte_len}]}}}}"#,
        values.len()
    );
    let header_bytes = header_str.as_bytes();
    let header_len = header_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + byte_len);
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn test_open_sharded_safetensors_via_index() {
    let dir = tempdir().expect("create tempdir");
    let shard1_name = "model-00001-of-00002.safetensors";
    let shard2_name = "model-00002-of-00002.safetensors";

    let shard1_bytes = make_minimal_safetensors("layer.0.weight", &[1.0, 2.0, 3.0]);
    let shard2_bytes = make_minimal_safetensors("layer.1.weight", &[4.0, 5.0]);

    fs::write(dir.path().join(shard1_name), &shard1_bytes).expect("write shard1");
    fs::write(dir.path().join(shard2_name), &shard2_bytes).expect("write shard2");

    let index_json = format!(
        r#"{{
  "metadata": {{
    "total_size": {}
  }},
  "weight_map": {{
    "layer.0.weight": "{shard1_name}",
    "layer.1.weight": "{shard2_name}"
  }}
}}"#,
        shard1_bytes.len() + shard2_bytes.len()
    );

    let index_path = dir.path().join("model.safetensors.index.json");
    fs::write(&index_path, index_json).expect("write index json");

    // Open via missing model.safetensors path (fallback to index)
    let st =
        SafeTensors::open(dir.path().join("model.safetensors")).expect("open sharded safetensors");

    assert_eq!(st.len(), 2);
    assert!(st.desc("layer.0.weight").is_some());
    assert!(st.desc("layer.1.weight").is_some());

    let t0 = st
        .tensor_typed::<f32>("layer.0.weight")
        .expect("read layer.0.weight");
    assert_eq!(t0.as_ref(), &[1.0f32, 2.0, 3.0]);

    let t1 = st
        .tensor_typed::<f32>("layer.1.weight")
        .expect("read layer.1.weight");
    assert_eq!(t1.as_ref(), &[4.0f32, 5.0]);
}

#[test]
fn test_open_sharded_allows_double_dot_filename_and_rejects_symlinks_prefixes_and_oversized_index()
{
    let outer = tempdir().expect("create outer tempdir");
    let base_dir = outer.path().join("model_dir");
    let outside_dir = outer.path().join("outside_secret");
    fs::create_dir_all(&base_dir).expect("create base_dir");
    fs::create_dir_all(&outside_dir).expect("create outside_dir");

    // 1. Legitimate filename containing `..` inside a normal single component (`model..safetensors`) must succeed.
    let double_dot_shard = "model..safetensors";
    let valid_bytes = make_minimal_safetensors("layer.0.weight", &[7.0, 8.0]);
    fs::write(base_dir.join(double_dot_shard), &valid_bytes).expect("write model..safetensors");
    let ok_index = base_dir.join("model.safetensors.index.json");
    fs::write(
        &ok_index,
        r#"{"weight_map":{"layer.0.weight":"model..safetensors"}}"#,
    )
    .expect("write ok_index");
    let ok_st = SafeTensors::open_sharded(&ok_index)
        .expect("legitimate single-component filename 'model..safetensors' must open");
    assert_eq!(
        ok_st
            .tensor_typed::<f32>("layer.0.weight")
            .expect("read tensor")
            .as_ref(),
        &[7.0_f32, 8.0]
    );

    // 2. Windows-like drive prefix (`C:evil.safetensors`), backslash (`sub\\evil.safetensors`), and `..` traversal must fail.
    for bad_name in [
        "C:evil.safetensors",
        "C:\\evil.safetensors",
        "sub\\evil.safetensors",
        "../outside_secret/secret.safetensors",
        "..\\outside_secret\\secret.safetensors",
        "..",
        ".",
    ] {
        // Even if a literal file named `C:evil.safetensors` exists on Unix, it must be rejected.
        // On Windows, `base_dir.join("C:evil.safetensors")` is a drive-relative path that writes
        // into the current working directory (`crates/flm-safetensors/evil.safetensors`).
        #[cfg(unix)]
        if bad_name == "C:evil.safetensors" {
            let candidate_file = base_dir.join("C:evil.safetensors");
            fs::write(&candidate_file, &valid_bytes).expect("write literal C:evil.safetensors");
        }
        let escaped = serde_json::json!({
            "weight_map": {
                "layer.0.weight": bad_name
            }
        });
        fs::write(&ok_index, escaped.to_string()).expect("write bad_name index");
        let err = SafeTensors::open_sharded(&ok_index)
            .expect_err("disallowed shard filename must be rejected");
        assert!(
            matches!(err, flm_common::Error::Header(_)),
            "expected Error::Header for shard '{bad_name}', got {err:?}"
        );
    }

    // 3. Symlinked shard escaping `base_dir` (and symlinked index file) must be rejected.
    #[cfg(unix)]
    {
        let secret_shard = outside_dir.join("secret.safetensors");
        fs::write(&secret_shard, &valid_bytes).expect("write secret_shard");
        let symlink_shard = base_dir.join("escaped_shard.safetensors");
        std::os::unix::fs::symlink(&secret_shard, &symlink_shard)
            .expect("create symlink shard escaping base_dir");
        fs::write(
            &ok_index,
            r#"{"weight_map":{"layer.0.weight":"escaped_shard.safetensors"}}"#,
        )
        .expect("write symlink shard index");
        let sym_err = SafeTensors::open_sharded(&ok_index)
            .expect_err("symlinked shard escaping base_dir must be rejected");
        assert!(
            matches!(sym_err, flm_common::Error::Header(_)),
            "expected Error::Header for symlink shard escape, got {sym_err:?}"
        );

        let symlink_index = base_dir.join("symlinked.safetensors.index.json");
        fs::write(
            &ok_index,
            r#"{"weight_map":{"layer.0.weight":"model..safetensors"}}"#,
        )
        .expect("restore ok_index");
        std::os::unix::fs::symlink(&ok_index, &symlink_index).expect("create symlink index");
        let idx_sym_err = SafeTensors::open_sharded(&symlink_index)
            .expect_err("symlinked index file must be rejected");
        assert!(
            matches!(idx_sym_err, flm_common::Error::Header(_)),
            "expected Error::Header for symlinked index, got {idx_sym_err:?}"
        );
    }

    // 4. Oversized index JSON (> MAX_HEADER_BYTES) must be rejected via symlink_metadata BEFORE reading into RAM.
    let huge_index = base_dir.join("huge.safetensors.index.json");
    let huge_file = fs::File::create(&huge_index).expect("create sparse huge index");
    huge_file
        .set_len((flm_safetensors::MAX_HEADER_BYTES as u64) + 1)
        .expect("set_len sparse huge index");
    drop(huge_file);
    let huge_err = SafeTensors::open_sharded(&huge_index)
        .expect_err("oversized index JSON > MAX_HEADER_BYTES must be rejected");
    assert!(
        matches!(huge_err, flm_common::Error::Header(_)),
        "expected Error::Header for oversized index JSON, got {huge_err:?}"
    );
}

#[test]
fn test_sharded_model_language_model_aliasing_and_fp8_int_dtypes() {
    fn build_raw_shard(header_json: &str, payload: &[u8]) -> Vec<u8> {
        let header_bytes = header_json.as_bytes();
        let header_len = u64::try_from(header_bytes.len()).expect("header len fits u64");
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header_bytes);
        out.extend_from_slice(payload);
        out
    }

    let dir = tempdir().expect("create tempdir");
    let shard1_name = "model-00001-of-00002.safetensors";
    let shard2_name = "model-00002-of-00002.safetensors";

    let embed_fp8: [u8; 4] = [0x38, 0xB8, 0x40, 0x48];
    let scale_f32: [f32; 1] = [0.25_f32];
    let mut shard1_payload = Vec::new();
    shard1_payload.extend_from_slice(&embed_fp8);
    shard1_payload.extend_from_slice(&scale_f32[0].to_le_bytes());
    let shard1_hdr = r#"{
        "model.language_model.embed_tokens.weight": {"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [0, 4]},
        "model.language_model.embed_tokens.weight_scale_inv": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}
    }"#;
    let shard1_bytes = build_raw_shard(shard1_hdr, &shard1_payload);

    let norm_e5m2: [u8; 4] = [0x3C, 0xBC, 0x40, 0x44];
    let ids_i64: [i64; 2] = [-42, 1337];
    let mut shard2_payload = Vec::new();
    shard2_payload.extend_from_slice(&norm_e5m2);
    for v in ids_i64 {
        shard2_payload.extend_from_slice(&v.to_le_bytes());
    }
    let shard2_hdr = r#"{
        "model.language_model.norm.weight": {"dtype": "F8_E5M2", "shape": [4], "data_offsets": [0, 4]},
        "model.language_model.layers.0.indices": {"dtype": "I64", "shape": [2], "data_offsets": [4, 20]}
    }"#;
    let shard2_bytes = build_raw_shard(shard2_hdr, &shard2_payload);

    fs::write(dir.path().join(shard1_name), &shard1_bytes).expect("write shard1");
    fs::write(dir.path().join(shard2_name), &shard2_bytes).expect("write shard2");

    let index_json = format!(
        r#"{{
  "weight_map": {{
    "model.language_model.embed_tokens.weight": "{shard1_name}",
    "model.language_model.embed_tokens.weight_scale_inv": "{shard1_name}",
    "model.language_model.norm.weight": "{shard2_name}",
    "model.language_model.layers.0.indices": "{shard2_name}"
  }}
}}"#
    );
    let index_path = dir.path().join("model.safetensors.index.json");
    fs::write(&index_path, index_json).expect("write index");

    let st = SafeTensors::open_sharded(&index_path).expect("open sharded FP8 VLM checkpoint");
    assert_eq!(
        st.desc("model.embed_tokens.weight")
            .expect("aliased embed")
            .dtype,
        flm_common::DType::F8E4M3
    );
    assert_eq!(
        st.tensor_bytes("model.embed_tokens.weight")
            .expect("read aliased embed bytes")
            .as_ref(),
        &embed_fp8
    );
    assert_eq!(
        st.tensor_typed::<f32>("model.embed_tokens.weight_scale_inv")
            .expect("read aliased scale")
            .as_ref(),
        &scale_f32
    );
    assert_eq!(
        st.desc("model.norm.weight").expect("aliased norm").dtype,
        flm_common::DType::F8E5M2
    );
    assert_eq!(
        st.tensor_bytes("model.norm.weight")
            .expect("read aliased norm bytes")
            .as_ref(),
        &norm_e5m2
    );
    assert_eq!(
        st.desc("model.layers.0.indices")
            .expect("aliased i64 indices")
            .dtype,
        flm_common::DType::I64
    );
    assert_eq!(
        st.tensor_typed::<i64>("model.layers.0.indices")
            .expect("read aliased i64")
            .as_ref(),
        &ids_i64
    );
}

const SHARD_NAMES: [&str; 2] = [
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
];

fn attn_name(layer: usize, proj: &str) -> String {
    format!("model.layers.{layer}.self_attn.{proj}.weight")
}

/// Writes one shard of single-element `F32` tensors.
fn write_shard(path: &std::path::Path, tensors: &[(String, f32)]) {
    let width = size_of::<f32>();
    let entries: Vec<String> = tensors
        .iter()
        .enumerate()
        .map(|(idx, (name, _value))| {
            let (begin, end) = (idx * width, (idx + 1) * width);
            format!(r#""{name}":{{"dtype":"F32","shape":[1],"data_offsets":[{begin},{end}]}}"#)
        })
        .collect();
    let header = format!("{{{}}}", entries.join(","));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend(
        tensors
            .iter()
            .flat_map(|(_name, value)| value.to_le_bytes()),
    );
    fs::write(path, bytes).expect("write shard");
}

/// Opens a two-shard archive and returns the value of each requested tensor.
fn read_sharded(shards: [&[(String, f32)]; 2], names: &[String]) -> Vec<Option<f32>> {
    let dir = tempdir().expect("create tempdir");
    let mut weight_map = Vec::new();
    for (shard, tensors) in SHARD_NAMES.iter().zip(shards) {
        write_shard(&dir.path().join(shard), tensors);
        weight_map.extend(
            tensors
                .iter()
                .map(|(name, _value)| format!(r#""{name}":"{shard}""#)),
        );
    }
    let index = dir.path().join("model.safetensors.index.json");
    let body = weight_map.join(",");
    fs::write(
        &index,
        format!(r#"{{"metadata":{{}},"weight_map":{{{body}}}}}"#),
    )
    .expect("write index");
    let archive = SafeTensors::open(&index).expect("open sharded archive");
    names
        .iter()
        .map(|name| {
            archive.desc(name).map(|_desc| {
                archive
                    .tensor_typed::<f32>(name)
                    .expect("read tensor")
                    .as_ref()
                    .first()
                    .copied()
                    .expect("one element")
            })
        })
        .collect()
}

#[test]
fn test_layer_split_across_shards_keeps_its_own_kv_projections() {
    // Layer 1 has q in one shard and k/v in the other, next to a complete layer 0.
    let layer0 = ["q_proj", "k_proj", "v_proj"]
        .iter()
        .zip([0.1, 0.2, 0.3])
        .map(|(proj, value)| (attn_name(0, proj), value));
    let with_q: Vec<_> = layer0.chain([(attn_name(1, "q_proj"), 1.1)]).collect();
    let with_kv = vec![(attn_name(1, "k_proj"), 1.2), (attn_name(1, "v_proj"), 1.3)];
    let names = [attn_name(1, "k_proj"), attn_name(1, "v_proj")];
    let expected = vec![Some(1.2), Some(1.3)];

    assert_eq!(read_sharded([&with_kv, &with_q], &names), expected);
    assert_eq!(read_sharded([&with_q, &with_kv], &names), expected);
}

#[test]
fn test_kv_shared_layer_still_borrows_from_donor_in_another_shard() {
    let donor = vec![
        (attn_name(0, "q_proj"), 0.1),
        (attn_name(0, "k_proj"), 0.2),
        (attn_name(0, "v_proj"), 0.3),
    ];
    let consumer = vec![(attn_name(1, "q_proj"), 1.1)];
    let names = [attn_name(1, "k_proj"), attn_name(1, "v_proj")];
    assert_eq!(
        read_sharded([&donor, &consumer], &names),
        vec![Some(0.2), Some(0.3)]
    );
}
