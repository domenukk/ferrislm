// verification-level: V0
//! Integration tests for partial-disk split-GGUF opening (`GgufMappedStore::open_filtered`)
//! and streaming HTTP `Range` prefix tensor-name parsing (`parse_gguf_tensor_names_from_prefix`).

use std::{collections::BTreeMap, fs, path::Path};

use flm_common::{Error, Result};
use flm_safetensors::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3, GgufMappedStore, GgufMetadataValue,
    GgufTensorType, GgufWireHeader, build_gguf_v3_bytes, parse_gguf_tensor_names_from_prefix,
    parse_split_gguf_filename,
};

const SPLIT_COUNT: usize = 4;
const SPLIT_PREFIX: &str = "deepseek-q4_k_m";
const TEST_ARCH: &str = "deepseek2";
const TEST_CHAT_TEMPLATE: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";
const KIB: usize = 1024;
const PROBE_256_KIB: usize = 256 * KIB;
const PROBE_512_KIB: usize = 512 * KIB;
const PROBE_1024_KIB: usize = 1024 * KIB;

fn split_filename(one_based: usize, total: usize) -> String {
    format!("{SPLIT_PREFIX}-{one_based:05}-of-{total:05}.gguf")
}

fn deterministic_bytes(seed: u8, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut step = 0u8;
    for _ in 0..len {
        out.push(seed.wrapping_mul(37).wrapping_add(step));
        step = step.wrapping_add(1);
    }
    out
}

fn split_no_u16(zero_based: usize) -> Result<u16> {
    u16::try_from(zero_based).map_err(|err| Error::Tensor(err.to_string()))
}

/// Write a realistic 4-shard split `.gguf` archive to `dir` and return expected tensor payloads:
/// - `00001`: full GGUF v3 architecture + vocab + `chat_template` + `token_embd.weight` + `blk.0.*`
/// - `00002`: `blk.1.*`
/// - `00003`: `blk.2.*` (`F32` norm, `Q4_K` attention, `Q8_0` routed experts)
/// - `00004`: `blk.3.*` + `output_norm.weight` + `output.weight`
fn write_four_shard_split_gguf(dir: &Path) -> Result<BTreeMap<String, Vec<u8>>> {
    let mut expected = BTreeMap::new();
    let count_u16 = split_no_u16(SPLIT_COUNT)?;

    let emb_payload = deterministic_bytes(1, 144);
    let b0_attn = deterministic_bytes(2, 144);
    let b0_exps = deterministic_bytes(3, 68);
    let vocab: Vec<String> = (0..16).map(|idx| format!("tok_{idx:02}")).collect();
    let shard1_meta = [
        (
            "general.architecture",
            GgufMetadataValue::String(TEST_ARCH.to_owned()),
        ),
        ("deepseek2.block_count", GgufMetadataValue::U32(4)),
        ("deepseek2.embedding_length", GgufMetadataValue::U32(256)),
        (
            "tokenizer.ggml.tokens",
            GgufMetadataValue::StringArray(vocab),
        ),
        (
            "tokenizer.chat_template",
            GgufMetadataValue::String(TEST_CHAT_TEMPLATE.to_owned()),
        ),
        ("split.no", GgufMetadataValue::U16(split_no_u16(0)?)),
        ("split.count", GgufMetadataValue::U16(count_u16)),
    ];
    let dims_q4k = [256_u64, 1_u64];
    let dims_q8 = [32_u64, 2_u64];
    let dims_norm = [32_u64];
    let shard1_bytes = build_gguf_v3_bytes(
        &shard1_meta,
        &[
            (
                "token_embd.weight",
                &dims_q4k,
                GgufTensorType::Q4K,
                &emb_payload,
            ),
            (
                "blk.0.attn_q.weight",
                &dims_q4k,
                GgufTensorType::Q4K,
                &b0_attn,
            ),
            (
                "blk.0.ffn_gate_exps.weight",
                &dims_q8,
                GgufTensorType::Q8_0,
                &b0_exps,
            ),
        ],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    fs::write(dir.join(split_filename(1, SPLIT_COUNT)), shard1_bytes)?;
    expected.insert("token_embd.weight".to_owned(), emb_payload);
    expected.insert("blk.0.attn_q.weight".to_owned(), b0_attn);
    expected.insert("blk.0.ffn_gate_exps.weight".to_owned(), b0_exps);

    let b1_attn = deterministic_bytes(4, 144);
    let shard2_meta = [
        ("split.no", GgufMetadataValue::U16(split_no_u16(1)?)),
        ("split.count", GgufMetadataValue::U16(count_u16)),
    ];
    let shard2_bytes = build_gguf_v3_bytes(
        &shard2_meta,
        &[(
            "blk.1.attn_q.weight",
            &dims_q4k,
            GgufTensorType::Q4K,
            &b1_attn,
        )],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    fs::write(dir.join(split_filename(2, SPLIT_COUNT)), shard2_bytes)?;
    expected.insert("blk.1.attn_q.weight".to_owned(), b1_attn);

    let b2_norm = deterministic_bytes(5, 32 * size_of::<f32>());
    let b2_attn = deterministic_bytes(6, 144);
    let b2_exps = deterministic_bytes(7, 68);
    let shard3_meta = [
        ("split.no", GgufMetadataValue::U16(split_no_u16(2)?)),
        ("split.count", GgufMetadataValue::U16(count_u16)),
    ];
    let shard3_bytes = build_gguf_v3_bytes(
        &shard3_meta,
        &[
            (
                "blk.2.attn_norm.weight",
                &dims_norm,
                GgufTensorType::F32,
                &b2_norm,
            ),
            (
                "blk.2.attn_q.weight",
                &dims_q4k,
                GgufTensorType::Q4K,
                &b2_attn,
            ),
            (
                "blk.2.ffn_gate_exps.weight",
                &dims_q8,
                GgufTensorType::Q8_0,
                &b2_exps,
            ),
        ],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    fs::write(dir.join(split_filename(3, SPLIT_COUNT)), shard3_bytes)?;
    expected.insert("blk.2.attn_norm.weight".to_owned(), b2_norm);
    expected.insert("blk.2.attn_q.weight".to_owned(), b2_attn);
    expected.insert("blk.2.ffn_gate_exps.weight".to_owned(), b2_exps);

    let b3_attn = deterministic_bytes(8, 144);
    let out_norm = deterministic_bytes(9, 32 * size_of::<f32>());
    let out_head = deterministic_bytes(10, 144);
    let shard4_meta = [
        ("split.no", GgufMetadataValue::U16(split_no_u16(3)?)),
        ("split.count", GgufMetadataValue::U16(count_u16)),
    ];
    let shard4_bytes = build_gguf_v3_bytes(
        &shard4_meta,
        &[
            (
                "blk.3.attn_q.weight",
                &dims_q4k,
                GgufTensorType::Q4K,
                &b3_attn,
            ),
            (
                "output_norm.weight",
                &dims_norm,
                GgufTensorType::F32,
                &out_norm,
            ),
            ("output.weight", &dims_q4k, GgufTensorType::Q4K, &out_head),
        ],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    fs::write(dir.join(split_filename(4, SPLIT_COUNT)), shard4_bytes)?;
    expected.insert("blk.3.attn_q.weight".to_owned(), b3_attn);
    expected.insert("output_norm.weight".to_owned(), out_norm);
    expected.insert("output.weight".to_owned(), out_head);

    Ok(expected)
}

#[test]
fn test_open_filtered_reads_worker_shard_00003_with_00002_and_00004_deleted() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let expected = write_four_shard_split_gguf(tmp.path())?;

    // With all 4 shards present, filtered worker open maps ONLY shard 00003 (releases 00001/00002/00004).
    let shard1_path = tmp.path().join(split_filename(1, SPLIT_COUNT));
    let shard3_path = tmp.path().join(split_filename(3, SPLIT_COUNT));
    let store_all_present =
        GgufMappedStore::open_filtered(&shard1_path, |name| name.starts_with("blk.2."))?;
    assert_eq!(
        store_all_present.shard_count(),
        1,
        "only shard 00003 contains blk.2.*, so 00001/00002/00004 payload mappings must be dropped"
    );
    drop(store_all_present);

    // Physically DELETE shards 00002 and 00004 from disk!
    fs::remove_file(tmp.path().join(split_filename(2, SPLIT_COUNT)))?;
    fs::remove_file(tmp.path().join(split_filename(4, SPLIT_COUNT)))?;

    // Unfiltered open MUST fail because shard 00002 is absent.
    let unfiltered_err = GgufMappedStore::open(&shard1_path)
        .expect_err("unfiltered GgufMappedStore::open must fail when shard 00002 is deleted");
    assert!(
        unfiltered_err.to_string().contains("shard 2 of 4"),
        "unexpected error: {unfiltered_err}"
    );

    // Filtered open succeeds whether invoked on shard 00001 OR sibling shard 00003.
    let via_shard1 =
        GgufMappedStore::open_filtered(&shard1_path, |name| name.starts_with("blk.2."))?;
    let via_shard3 =
        GgufMappedStore::open_filtered(&shard3_path, |name| name.starts_with("blk.2."))?;

    for store in [&via_shard1, &via_shard3] {
        assert_eq!(store.version(), GGUF_VERSION_V3);
        assert_eq!(store.shard_count(), 1);
        assert_eq!(store.architecture(), Some(TEST_ARCH));
        assert_eq!(store.vocabulary_tokens().map(<[String]>::len), Some(16));
        assert_eq!(
            store.metadata().get("tokenizer.chat_template"),
            Some(&GgufMetadataValue::String(TEST_CHAT_TEMPLATE.to_owned()))
        );
        assert_eq!(store.tensors().len(), 3);
        for key in [
            "blk.2.attn_norm.weight",
            "blk.2.attn_q.weight",
            "blk.2.ffn_gate_exps.weight",
        ] {
            let want = expected.get(key).expect("expected tensor present");
            assert_eq!(store.tensor_bytes(key)?, want.as_slice());
        }
        assert!(!store.tensors().contains_key("token_embd.weight"));
        assert!(!store.tensors().contains_key("blk.0.attn_q.weight"));
        assert!(!store.tensors().contains_key("blk.1.attn_q.weight"));
        assert!(!store.tensors().contains_key("output.weight"));
    }
    Ok(())
}

#[test]
fn test_open_filtered_thin_coordinator_and_single_non_split_gguf() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let expected = write_four_shard_split_gguf(tmp.path())?;

    // Delete middle decoder-layer shards 00002 and 00003; coordinator keeps 00001 + 00004.
    fs::remove_file(tmp.path().join(split_filename(2, SPLIT_COUNT)))?;
    fs::remove_file(tmp.path().join(split_filename(3, SPLIT_COUNT)))?;

    let coord =
        GgufMappedStore::open_filtered(tmp.path().join(split_filename(4, SPLIT_COUNT)), |name| {
            matches!(
                name,
                "token_embd.weight" | "output_norm.weight" | "output.weight"
            )
        })?;
    assert_eq!(coord.shard_count(), 2);
    assert_eq!(coord.architecture(), Some(TEST_ARCH));
    for name in ["token_embd.weight", "output_norm.weight", "output.weight"] {
        assert_eq!(coord.tensor_bytes(name)?, expected[name].as_slice());
    }

    // Single non-split .gguf delegates directly to GgufMappedStore::open.
    let single_path = tmp.path().join("single-model-q8_0.gguf");
    let single_payload = deterministic_bytes(77, 34);
    let single_bytes = build_gguf_v3_bytes(
        &[(
            "general.architecture",
            GgufMetadataValue::String("qwen3".to_owned()),
        )],
        &[(
            "blk.0.attn_q.weight",
            &[32_u64],
            GgufTensorType::Q8_0,
            &single_payload,
        )],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    fs::write(&single_path, single_bytes)?;
    let single = GgufMappedStore::open_filtered(&single_path, |_name| false)?;
    assert_eq!(single.shard_count(), 1);
    assert_eq!(
        single.tensor_bytes("blk.0.attn_q.weight")?,
        single_payload.as_slice()
    );
    Ok(())
}

#[test]
fn test_open_filtered_rejects_missing_00001_symlinks_duplicates_split_skew_and_misalignment()
-> Result<()> {
    // 1. Missing primary metadata shard 00001 must fail loudly.
    let tmp = tempfile::tempdir()?;
    let _expected = write_four_shard_split_gguf(tmp.path())?;
    fs::remove_file(tmp.path().join(split_filename(1, SPLIT_COUNT)))?;
    let missing_primary_err =
        GgufMappedStore::open_filtered(tmp.path().join(split_filename(3, SPLIT_COUNT)), |name| {
            name.starts_with("blk.2.")
        })
        .expect_err("missing shard 00001 must fail loudly");
    assert!(
        missing_primary_err.to_string().contains("shard 1 of 4"),
        "got: {missing_primary_err}"
    );

    // 2. Duplicate tensor name across shards 00001 and 00003 must fail loudly.
    let dup_dir = tempfile::tempdir()?;
    let _exp = write_four_shard_split_gguf(dup_dir.path())?;
    let dup_payload = deterministic_bytes(21, 144);
    let dup_shard3 = build_gguf_v3_bytes(
        &[
            ("split.no", GgufMetadataValue::U16(2)),
            ("split.count", GgufMetadataValue::U16(4)),
        ],
        &[(
            "blk.0.attn_q.weight",
            &[256_u64, 1_u64],
            GgufTensorType::Q4K,
            &dup_payload,
        )],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    fs::write(
        dup_dir.path().join(split_filename(3, SPLIT_COUNT)),
        dup_shard3,
    )?;
    let dup_err = GgufMappedStore::open_filtered(
        dup_dir.path().join(split_filename(1, SPLIT_COUNT)),
        |name| name.starts_with("blk.0."),
    )
    .expect_err("duplicate tensor across split shards must fail");
    assert!(
        dup_err.to_string().contains("duplicate tensor"),
        "got: {dup_err}"
    );

    // 3. Swapped split.no (copying shard 00002 onto 00003 path) must fail loudly.
    let skew_dir = tempfile::tempdir()?;
    let _exp_skew = write_four_shard_split_gguf(skew_dir.path())?;
    fs::copy(
        skew_dir.path().join(split_filename(2, SPLIT_COUNT)),
        skew_dir.path().join(split_filename(3, SPLIT_COUNT)),
    )?;
    fs::remove_file(skew_dir.path().join(split_filename(2, SPLIT_COUNT)))?;
    let skew_err = GgufMappedStore::open_filtered(
        skew_dir.path().join(split_filename(1, SPLIT_COUNT)),
        |name| name.starts_with("blk.1."),
    )
    .expect_err("mismatched split.no must fail loudly");
    assert!(skew_err.to_string().contains("split.no"), "got: {skew_err}");

    // 4. Truncated shard bounds and unaligned rel_offset must fail loudly.
    let align_dir = tempfile::tempdir()?;
    let _exp_align = write_four_shard_split_gguf(align_dir.path())?;
    let mut bad_shard3 = build_gguf_v3_bytes(
        &[
            ("split.no", GgufMetadataValue::U16(2)),
            ("split.count", GgufMetadataValue::U16(4)),
        ],
        &[(
            "blk.2.custom.weight",
            &[32_u64],
            GgufTensorType::F32,
            &deterministic_bytes(9, 128),
        )],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    // Append 16 extra pad bytes so bounds still fit, then corrupt rel_offset from 0 -> 4 (unaligned to 32).
    let header_only_len = {
        let mut cut = 0usize;
        for pos in 24..=bad_shard3.len() {
            if parse_gguf_tensor_names_from_prefix(&bad_shard3[..pos])?.is_some() {
                cut = pos;
                break;
            }
        }
        cut
    };
    bad_shard3.extend_from_slice(&[0u8; 32]);
    let rel_off_pos = header_only_len - size_of::<u64>();
    bad_shard3[rel_off_pos..header_only_len].copy_from_slice(&4_u64.to_le_bytes());
    let s3_path = align_dir.path().join(split_filename(3, SPLIT_COUNT));
    fs::write(&s3_path, &bad_shard3)?;
    let align_err = GgufMappedStore::open_filtered(
        align_dir.path().join(split_filename(1, SPLIT_COUNT)),
        |name| name.starts_with("blk.2."),
    )
    .expect_err("misaligned tensor offset in split shard must fail");
    assert!(
        align_err.to_string().contains("aligned"),
        "got: {align_err}"
    );

    // Truncated payload check.
    let mut truncated = build_gguf_v3_bytes(
        &[
            ("split.no", GgufMetadataValue::U16(2)),
            ("split.count", GgufMetadataValue::U16(4)),
        ],
        &[(
            "blk.2.custom.weight",
            &[32_u64],
            GgufTensorType::F32,
            &deterministic_bytes(9, 128),
        )],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    truncated.truncate(truncated.len() - 8);
    fs::write(&s3_path, truncated)?;
    let trunc_err = GgufMappedStore::open_filtered(
        align_dir.path().join(split_filename(1, SPLIT_COUNT)),
        |name| name.starts_with("blk.2."),
    )
    .expect_err("truncated split shard must fail bounds check");
    assert!(
        trunc_err.to_string().contains("exceeds file length"),
        "got: {trunc_err}"
    );

    // 5. Symlinked sibling shard (including unselected dangling symlink!) must fail loudly on Unix.
    #[cfg(unix)]
    {
        let sym_dir = tempfile::tempdir()?;
        let _exp_sym = write_four_shard_split_gguf(sym_dir.path())?;
        let s2 = sym_dir.path().join(split_filename(2, SPLIT_COUNT));
        fs::remove_file(&s2)?;
        std::os::unix::fs::symlink(sym_dir.path().join("nonexistent-target.gguf"), &s2)?;
        let sym_err = GgufMappedStore::open_filtered(
            sym_dir.path().join(split_filename(1, SPLIT_COUNT)),
            |name| name.starts_with("blk.2."),
        )
        .expect_err("symlinked split shard must be rejected");
        assert!(matches!(sym_err, Error::Header(_)), "got: {sym_err:?}");
    }
    Ok(())
}

#[test]
fn test_parse_gguf_tensor_names_from_prefix_exact_cuts_range_doubling_and_corruption() -> Result<()>
{
    let meta = [
        ("m.u8", GgufMetadataValue::U8(7)),
        ("m.i16", GgufMetadataValue::I16(-12)),
        ("m.u32", GgufMetadataValue::U32(99)),
        ("m.f32", GgufMetadataValue::F32(1.5)),
        ("m.bool", GgufMetadataValue::Bool(true)),
        ("m.f64", GgufMetadataValue::F64(2.25)),
        ("m.str", GgufMetadataValue::String("qwen35_moe".to_owned())),
        (
            "m.scores",
            GgufMetadataValue::F32Array(vec![0.1, 0.2, 0.3, 0.4]),
        ),
        (
            "m.tokens",
            GgufMetadataValue::StringArray(vec!["<s>".to_owned(), "hello".to_owned()]),
        ),
        (
            "m.nested",
            GgufMetadataValue::Array(vec![GgufMetadataValue::U16Array(vec![3, 5])]),
        ),
    ];
    let p_f32 = deterministic_bytes(1, 16);
    let p_q4k = deterministic_bytes(2, 144);
    let full = build_gguf_v3_bytes(
        &meta,
        &[
            (
                "blk.4.attn_norm.weight",
                &[4_u64],
                GgufTensorType::F32,
                &p_f32,
            ),
            (
                "blk.4.ffn_gate_exps.weight",
                &[256_u64, 1_u64],
                GgufTensorType::Q4K,
                &p_q4k,
            ),
        ],
        GGUF_DEFAULT_ALIGNMENT,
    )?;

    let expected_names = vec![
        "blk.4.attn_norm.weight".to_owned(),
        "blk.4.ffn_gate_exps.weight".to_owned(),
    ];
    let mut first_complete = None;
    for cut in 0..=full.len() {
        if let Some(names) = parse_gguf_tensor_names_from_prefix(&full[..cut])? {
            assert_eq!(names, expected_names);
            if first_complete.is_none() {
                first_complete = Some(cut);
            }
        } else {
            assert!(
                first_complete.is_none(),
                "once complete at {first_complete:?}, longer cut {cut} must stay complete"
            );
        }
    }
    let header_end = first_complete.expect("full buffer must parse");
    assert!(
        header_end <= full.len() - (p_f32.len() + p_q4k.len()),
        "prefix parser must succeed before any tensor payload bytes (header_end={header_end}, full={})",
        full.len()
    );

    // Large vocabulary shard 00001 (> 512 KiB header, < 1024 KiB) exercises 256 -> 512 -> 1024 KiB doubling.
    let big_vocab: Vec<String> = (0..18_000)
        .map(|idx| format!("vocabulary_token_entry_{idx:06}"))
        .collect();
    let big_shard1 = build_gguf_v3_bytes(
        &[(
            "tokenizer.ggml.tokens",
            GgufMetadataValue::StringArray(big_vocab),
        )],
        &[
            ("token_embd.weight", &[256_u64], GgufTensorType::Q4K, &p_q4k),
            (
                "blk.0.attn_q.weight",
                &[256_u64],
                GgufTensorType::Q4K,
                &p_q4k,
            ),
        ],
        GGUF_DEFAULT_ALIGNMENT,
    )?;
    assert!(big_shard1.len() > PROBE_512_KIB && big_shard1.len() < PROBE_1024_KIB);
    assert_eq!(
        parse_gguf_tensor_names_from_prefix(&big_shard1[..PROBE_256_KIB])?,
        None
    );
    assert_eq!(
        parse_gguf_tensor_names_from_prefix(&big_shard1[..PROBE_512_KIB])?,
        None
    );
    assert_eq!(
        parse_gguf_tensor_names_from_prefix(&big_shard1)?,
        Some(vec![
            "token_embd.weight".to_owned(),
            "blk.0.attn_q.weight".to_owned(),
        ])
    );

    // Corrupt magic, unsupported version, and absurd tensor_count fail with Err immediately.
    assert!(matches!(
        parse_gguf_tensor_names_from_prefix(b"BAD!"),
        Err(Error::Tensor(_))
    ));
    assert!(matches!(
        parse_gguf_tensor_names_from_prefix(b"GGUF\x02\x00\x00\x00"),
        Err(Error::Tensor(_))
    ));
    let huge_hdr = GgufWireHeader {
        magic: *GGUF_MAGIC,
        version_le: GGUF_VERSION_V3.to_le(),
        tensor_count_le: u64::MAX.to_le(),
        metadata_kv_count_le: 0_u64.to_le(),
    };
    assert!(matches!(
        parse_gguf_tensor_names_from_prefix(bytemuck::bytes_of(&huge_hdr)),
        Err(Error::Tensor(_))
    ));

    // Split filename parser edge cases.
    assert_eq!(
        parse_split_gguf_filename("Model-Q4_K_M-00001-of-00009.gguf"),
        Some(("Model-Q4_K_M", 1, 9))
    );
    assert_eq!(
        parse_split_gguf_filename("Q3_K_M/DeepSeek-V3-Q3_K_M-00007-of-00007.GGUF"),
        Some(("Q3_K_M/DeepSeek-V3-Q3_K_M", 7, 7))
    );
    for non_split in [
        "Model-Q4_K_M.gguf",
        "-00001-of-00004.gguf",
        "sub/-00001-of-00004.gguf",
        "Model-00000-of-00004.gguf",
        "Model-00005-of-00004.gguf",
        "Model-00001-of-00000.gguf",
        "Model-00001-of-00004.safetensors",
    ] {
        assert_eq!(
            parse_split_gguf_filename(non_split),
            None,
            "input={non_split}"
        );
    }
    Ok(())
}
