//! Criterion benchmark comparing `tokenizer.json` vs precompiled `tokenizer.flmtok` load time (`L96.C.3`).

use std::{fs, hint::black_box, io::Write, path::Path};

use criterion::Criterion;
use flm_common::{Error, Result};
use flm_tokenizer::{
    BpeTokenizer, Tokenizer, bpe::json_keys, bpe_constants::filenames, compile_flmtok_in_dir,
    compute_source_digest,
};
use serde_json::json;
use tempfile::TempDir;

use crate::harness::BenchInvocation;

mod harness;

/// Vocabulary size generated for the hermetic `.flmtok` load fixture when no external model dir is present.
const SYNTHETIC_VOCAB_SIZE: u32 = 1024;

/// Build a hermetic temporary directory containing both `tokenizer.json` and `tokenizer.flmtok`.
fn prepare_load_dir() -> Result<(TempDir, [u8; 32])> {
    let temp_dir = TempDir::new().map_err(Error::Io)?;
    let model_candidate = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edge0-8b");

    if model_candidate.join(filenames::TOKENIZER_JSON).is_file() {
        for companion in [
            filenames::TOKENIZER_JSON,
            filenames::TOKENIZER_CONFIG_JSON,
            filenames::SPECIAL_TOKENS_MAP_JSON,
        ] {
            let src = model_candidate.join(companion);
            if src.is_file() {
                let _copied = fs::copy(&src, temp_dir.path().join(companion)).map_err(Error::Io)?;
            }
        }
    } else {
        writeln!(
            std::io::stderr(),
            "flmtok_load: optional checkpoint {} absent; synthesising hermetic BPE fixture",
            model_candidate.display()
        )
        .map_err(Error::Io)?;
        let byte_chars = flm_tokenizer::bpe_constants::bytes_to_unicode();
        let mut vocab = serde_json::Map::new();
        for (id, &ch) in (0u32..).zip(byte_chars.iter()) {
            vocab.insert(ch.to_string(), json!(id));
        }
        for extra in 256..SYNTHETIC_VOCAB_SIZE {
            vocab.insert(format!("tok_{extra}"), json!(extra));
        }
        let payload = json!({
            json_keys::MODEL: {
                "type": "BPE",
                json_keys::VOCAB: vocab,
                json_keys::MERGES: [],
            },
            json_keys::ADDED_TOKENS: [
                {
                    json_keys::ID: SYNTHETIC_VOCAB_SIZE,
                    json_keys::CONTENT: "<|endoftext|>",
                    json_keys::SPECIAL: true,
                }
            ]
        });
        let json_bytes = serde_json::to_vec(&payload)
            .map_err(|err| Error::Config(format!("failed to serialize fixture json: {err}")))?;
        fs::write(temp_dir.path().join(filenames::TOKENIZER_JSON), json_bytes)
            .map_err(Error::Io)?;
    }

    let _flmtok_path = compile_flmtok_in_dir(temp_dir.path())?;
    let digest = compute_source_digest(temp_dir.path())?;
    Ok((temp_dir, digest))
}

fn self_test(dir: &Path, digest: [u8; 32]) -> Result<()> {
    let flmtok_path = dir.join(filenames::TOKENIZER_FLMTOK);
    let from_flmtok = BpeTokenizer::from_flmtok_file(&flmtok_path, Some(digest))?;
    let json_path = dir.join(filenames::TOKENIZER_JSON);
    let from_json = BpeTokenizer::from_file(&json_path)?;
    assert_eq!(from_flmtok.vocab_size(), from_json.vocab_size());
    Ok(())
}

fn bench_flmtok_load(c: &mut Criterion, dir: &Path, digest: [u8; 32]) {
    let flmtok_path = dir.join(filenames::TOKENIZER_FLMTOK);
    let json_path = dir.join(filenames::TOKENIZER_JSON);
    let mut group = c.benchmark_group("flmtok_load");

    group.bench_function("tokenizer_json", |b| {
        b.iter(|| {
            let Ok(tok) = BpeTokenizer::from_file(black_box(&json_path)) else {
                return;
            };
            black_box(tok.vocab_size());
        });
    });

    group.bench_function("tokenizer_flmtok", |b| {
        b.iter(|| {
            let Ok(tok) =
                BpeTokenizer::from_flmtok_file(black_box(&flmtok_path), black_box(Some(digest)))
            else {
                return;
            };
            black_box(tok.vocab_size());
        });
    });

    group.finish();
}

fn main() -> Result<()> {
    let (temp_dir, digest) = prepare_load_dir()?;
    match BenchInvocation::from_env() {
        BenchInvocation::SelfTest => {
            self_test(temp_dir.path(), digest)?;
        }
        BenchInvocation::Measure => {
            let mut criterion = Criterion::default().configure_from_args();
            bench_flmtok_load(&mut criterion, temp_dir.path(), digest);
        }
    }
    Ok(())
}
