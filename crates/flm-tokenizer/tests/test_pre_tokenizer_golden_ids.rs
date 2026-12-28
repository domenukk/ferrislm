// verification-level: V5
//! Token ids of `Metaspace` and Tekken tokenizers against the Hugging Face `tokenizers` library.
//!
//! `fixtures/pre_tokenizers/generate.py` writes the tokenizers and the expected ids.

use std::path::{Path, PathBuf};

use flm_tokenizer::{
    BpeTokenizer, EncodeOptions, MetaspaceConfig, MetaspaceRule, PreTokenizerKind, PrependScheme,
    Tokenizer, UnigramTokenizer,
    flmtok::{deserialize_bpe, serialize_bpe},
};
use serde::Deserialize;
use serde_json::Value;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const FIXTURES: &str = "tests/fixtures/pre_tokenizers";
const GOLDEN: &str = "golden.json";
const METASPACE_FIXTURE: &str = "metaspace.json";
const UNIGRAM_FIXTURE: &str = "unigram.json";
/// Digest stored in throwaway `.flmtok` images, which are read back without checking it.
const UNCHECKED_DIGEST: [u8; 32] = [0; 32];
/// Byte range of the flags word in the `.flmtok` header.
const FLMTOK_FLAGS: std::ops::Range<usize> = 56..60;

#[derive(Deserialize)]
struct GoldenSuite {
    cases: Vec<GoldenCase>,
}

#[derive(Deserialize)]
struct GoldenCase {
    tokenizer: String,
    pre_tokenizer: Value,
    encodings: Vec<GoldenEncoding>,
}

#[derive(Deserialize)]
struct GoldenEncoding {
    text: String,
    ids: Vec<u32>,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(FIXTURES)
        .join(name)
}

fn read_fixture<T: serde::de::DeserializeOwned>(name: &str) -> TestResult<T> {
    let bytes = std::fs::read(fixture(name))?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// The fixture `name` with its `pre_tokenizer` replaced.
fn tokenizer_json(name: &str, pre_tokenizer: &Value) -> TestResult<Value> {
    let mut fields: serde_json::Map<String, Value> = read_fixture(name)?;
    fields.insert("pre_tokenizer".to_owned(), pre_tokenizer.clone());
    Ok(Value::Object(fields))
}

fn load(name: &str, pre_tokenizer: &Value) -> TestResult<BpeTokenizer> {
    Ok(BpeTokenizer::from_json(&tokenizer_json(
        name,
        pre_tokenizer,
    )?)?)
}

/// Ids of a whole input, as the library returns them with `add_special_tokens=False`.
fn encode_whole(tokenizer: &BpeTokenizer, text: &str) -> TestResult<Vec<u32>> {
    assert!(!tokenizer.should_add_bos_token() && !tokenizer.should_add_eos_token());
    Ok(tokenizer.encode_with_options(text, EncodeOptions::DEFAULT)?)
}

fn metaspace(prepend_scheme: &str) -> TestResult<BpeTokenizer> {
    load(
        METASPACE_FIXTURE,
        &serde_json::json!({
            "type": "Metaspace",
            "replacement": "▁",
            "prepend_scheme": prepend_scheme,
            "split": false,
        }),
    )
}

fn mismatch(source: &str, case: &GoldenCase, golden: &GoldenEncoding, ids: &[u32]) -> String {
    format!(
        "{source} {} {:?}: expected {:?}, got {ids:?}",
        case.pre_tokenizer, golden.text, golden.ids
    )
}

#[test]
fn bpe_ids_match_the_reference_library() -> TestResult {
    let suite: GoldenSuite = read_fixture(GOLDEN)?;
    let mut mismatches = Vec::new();
    for case in suite
        .cases
        .iter()
        .filter(|case| case.tokenizer != UNIGRAM_FIXTURE)
    {
        let from_json = load(&case.tokenizer, &case.pre_tokenizer)?;
        let image = serialize_bpe(&from_json, UNCHECKED_DIGEST)?;
        let from_flmtok = deserialize_bpe(&image, None)?;
        for golden in &case.encodings {
            for (source, tokenizer) in [("json", &from_json), ("flmtok", &from_flmtok)] {
                let ids = encode_whole(tokenizer, &golden.text)?;
                if ids != golden.ids {
                    mismatches.push(mismatch(source, case, golden, &ids));
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    Ok(())
}

#[test]
fn unigram_ids_match_the_reference_library() -> TestResult {
    let suite: GoldenSuite = read_fixture(GOLDEN)?;
    let mut mismatches = Vec::new();
    for case in suite
        .cases
        .iter()
        .filter(|case| case.tokenizer == UNIGRAM_FIXTURE)
    {
        let json = tokenizer_json(&case.tokenizer, &case.pre_tokenizer)?;
        let mut tokenizer = UnigramTokenizer::from_json(&json)?;
        tokenizer.add_bos_token = false;
        for golden in &case.encodings {
            let ids = tokenizer.encode_with_options(&golden.text, EncodeOptions::DEFAULT)?;
            if ids != golden.ids {
                mismatches.push(mismatch("unigram", case, golden, &ids));
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    Ok(())
}

#[test]
fn first_does_not_mark_a_continuation() -> TestResult {
    let encode = |scheme: &str, options| -> TestResult<Vec<u32>> {
        Ok(metaspace(scheme)?.encode_with_options("The capital", options)?)
    };
    let marked = encode("first", EncodeOptions::DEFAULT)?;
    let unmarked = encode("never", EncodeOptions::DEFAULT)?;
    assert_ne!(marked, unmarked);

    assert_eq!(encode("first", EncodeOptions::NO_SPECIAL)?, marked);
    assert_eq!(
        encode("first", EncodeOptions::TEMPLATE_CONTINUATION)?,
        unmarked
    );
    assert_eq!(
        encode("always", EncodeOptions::TEMPLATE_CONTINUATION)?,
        marked
    );
    Ok(())
}

#[test]
fn metaspace_flmtok_without_a_recorded_rule_is_rejected() -> TestResult {
    let mut image = serialize_bpe(&metaspace("first")?, UNCHECKED_DIGEST)?;
    image[FLMTOK_FLAGS].fill(0);
    let err = deserialize_bpe(&image, None).expect_err("older file must be recompiled");
    assert!(err.to_string().contains("flm repack"), "{err}");
    Ok(())
}

#[test]
fn legacy_prefix_flag_resolves_and_conflicts_are_rejected() -> TestResult {
    let rule = |json: &str| -> TestResult<MetaspaceRule> {
        Ok(serde_json::from_str::<MetaspaceConfig>(json)?.rule()?)
    };
    assert_eq!(
        rule(r#"{"replacement":"▁","add_prefix_space":false,"split":false}"#)?,
        MetaspaceRule {
            prepend: PrependScheme::Never,
            split: false,
        }
    );
    // The library refuses this combination too.
    let err = rule(r#"{"replacement":"▁","add_prefix_space":false,"prepend_scheme":"first"}"#)
        .expect_err("contradiction");
    assert!(err.to_string().contains("prepend_scheme"), "{err}");
    Ok(())
}

#[test]
fn tekken_splits_the_same_on_the_block_and_scalar_paths() -> TestResult {
    let text = "def fibonacci(n): getHTTPResponse don't 1234 a//b\n\n  end of a longer line";
    let kind = PreTokenizerKind::from_ggml_pre("pixtral")?;
    assert_eq!(kind, PreTokenizerKind::Tekken);
    let fast: Vec<&str> = kind.pre_tokens(text).collect();
    let scalar: Vec<&str> = kind.pre_tokens_scalar(text).collect();
    assert_eq!(fast, scalar);
    assert_eq!(fast[..5], ["def", " fibonacci", "(n", "):", " get"]);
    Ok(())
}
