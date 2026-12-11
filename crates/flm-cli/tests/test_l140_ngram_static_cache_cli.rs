// verification-level: V5
//! Acceptance test for `L140.C.2`: Static n-gram corpus cache (`FLMNGRM1`).
//!
//! 1. Builds an n-gram static cache from a fixture corpus via `flm ngram build`.
//! 2. Verifies that the cache file has valid `FLMNGRM1` format and non-empty entries.
//! 3. Verifies that loading a corrupted cache file (corrupted magic, corrupted version,
//!    corrupted checksum, or mismatched tokenizer digest) fails loudly with non-zero exit code.
//! 4. Verifies that a prompt drawn from the corpus yields accepted static-tier drafts with
//!    unchanged greedy output.
//! 5. **Gate R:** When loading the static cache file is skipped, the static-tier count is zero.
#![cfg(test)]
#![forbid(unsafe_code)]

use std::{
    error::Error,
    sync::{Arc, Mutex},
};

use flm_cli::cmd::{NgramBuildArgs, NgramSubcommand, run_ngram_command};
use flm_common::{GenerationConfig, Result};
use flm_config::FlmConfig;
use flm_engine::{
    Engine, SpeculativeOptions,
    speculative::{Drafter, NgramCascadeDrafter, StaticNgramCache, compute_tokenizer_digest},
};
use flm_model::ModelConfig;
use flm_ops::CpuDevice;
use flm_testkit::{
    tiny_model::TinyModelSpec,
    tiny_tokenizer::{TINY_MODEL_VOCAB_SIZE, write_tiny_tokenizer},
};

type TestResult = std::result::Result<(), Box<dyn Error>>;

#[derive(Debug, Clone)]
struct TestDrafterSpy {
    inner: Arc<Mutex<NgramCascadeDrafter>>,
}

impl TestDrafterSpy {
    fn new(drafter: NgramCascadeDrafter) -> (Self, Arc<Mutex<NgramCascadeDrafter>>) {
        let shared = Arc::new(Mutex::new(drafter));
        (
            Self {
                inner: Arc::clone(&shared),
            },
            shared,
        )
    }
}

impl Drafter for TestDrafterSpy {
    fn draft(&mut self, history: &[u32], max_k: usize) -> Vec<u32> {
        match self.inner.lock() {
            Ok(mut guard) => guard.draft(history, max_k),
            Err(poisoned) => poisoned.into_inner().draft(history, max_k),
        }
    }

    fn on_verification_round(&mut self, accepted_drafts: usize, proposed_drafts: usize) {
        match self.inner.lock() {
            Ok(mut guard) => guard.on_verification_round(accepted_drafts, proposed_drafts),
            Err(poisoned) => {
                poisoned
                    .into_inner()
                    .on_verification_round(accepted_drafts, proposed_drafts);
            }
        }
    }

    fn reset(&mut self) {
        match self.inner.lock() {
            Ok(mut guard) => guard.reset(),
            Err(poisoned) => poisoned.into_inner().reset(),
        }
    }
}

#[test]
fn test_l140_ngram_build_and_static_tier_acceptance_and_gate_r() -> TestResult {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_l140_test_")
        .tempdir()?;
    let model_dir = temp_dir.path().join("model");
    std::fs::create_dir_all(&model_dir)?;
    let spec = TinyModelSpec {
        vocab_size: TINY_MODEL_VOCAB_SIZE,
        num_layers: 2,
        hidden_size: 64,
        intermediate_size: 128,
        ..Default::default()
    };
    spec.create_in_dir(&model_dir)?;
    write_tiny_tokenizer(&model_dir, spec.vocab_size)?;

    // 1. Set up engine and baseline greedy generation first so fixture corpus matches the model's greedy continuation.
    let tok = flm_tokenizer::load_tokenizer_from_dir(&model_dir)?;
    let cfg = ModelConfig::from_file(model_dir.join("config.json"))?;
    let engine = Engine::with_dummy(Arc::new(CpuDevice::new()), &cfg, Arc::clone(&tok))?;

    let prompt = vec![10u32, 11, 12];
    let gen_cfg = GenerationConfig {
        max_new_tokens: Some(6),
        ..GenerationConfig::default()
    };
    let spec_opts = SpeculativeOptions {
        cfg_override: Some(&gen_cfg),
        max_tokens: Some(6),
        seed: Some(42),
        greedy: true,
    };

    let baseline_gen = engine.generator(&prompt, Some(&gen_cfg), Some(6), Some(42), true)?;
    let baseline_tokens: Vec<u32> = baseline_gen.collect::<Result<Vec<u32>>>()?;
    assert_eq!(baseline_tokens.len(), 6, "baseline must generate 6 tokens");

    let (b0, b1, b2) = (baseline_tokens[0], baseline_tokens[1], baseline_tokens[2]);
    let corpus_file = temp_dir.path().join("corpus.txt");
    let corpus_content = format!(
        "10 11 12 {b0} {b1} {b2} 10 11 12 {b0} {b1} {b2} 20 21 22 {b0} {b1} {b2} 20 21 22 {b0} {b1} {b2}\n"
    );
    std::fs::write(&corpus_file, corpus_content)?;

    // 2. Build cache from fixture corpus via `flm ngram build`.
    let cache_file = temp_dir.path().join("corpus.flmngram");
    let build_args = NgramBuildArgs {
        corpus: vec![corpus_file],
        model: model_dir.clone(),
        out: cache_file.clone(),
        min_hit_count: 1,
    };
    run_ngram_command(&NgramSubcommand::Build(build_args))?;
    assert!(
        cache_file.exists(),
        "cache file must be created by `flm ngram build`"
    );

    // 3. Verify FLMNGRM1 wire format.
    let bytes = std::fs::read(&cache_file)?;
    assert_eq!(&bytes[..8], b"FLMNGRM1", "must write FLMNGRM1 magic header");
    let loaded_cache = StaticNgramCache::load_from_file(&cache_file)?;
    assert!(
        loaded_cache.populated_entries() > 0,
        "cache must contain populated n-gram entries"
    );
    let expected_hash = compute_tokenizer_digest(tok.as_ref());
    assert_eq!(
        loaded_cache.tokenizer_hash(),
        expected_hash,
        "tokenizer digest hash in header must match model's tokenizer"
    );

    // 5. Speculative generation with static n-gram cache loaded via FlmConfig.
    let mut flm_cfg = FlmConfig::default();
    flm_cfg.speculative.ngram_static = Some(cache_file.display().to_string());
    let drafter = NgramCascadeDrafter::from_config(&flm_cfg, engine.tokenizer.as_ref(), 4)?;
    assert!(
        drafter.static_cache.is_some(),
        "static tier must be enabled when ngram_static is set"
    );
    let (spy, spy_ref) = TestDrafterSpy::new(drafter);

    let spec_gen = engine.speculative_generator(&prompt, Box::new(spy), 4, spec_opts)?;
    let spec_tokens: Vec<u32> = spec_gen.collect::<Result<Vec<u32>>>()?;

    // Assert unchanged greedy output:
    assert_eq!(
        spec_tokens, baseline_tokens,
        "speculative generation with static n-gram cache must produce unchanged greedy output"
    );

    // Assert accepted static-tier drafts:
    let static_tier_count = spy_ref
        .lock()
        .map_err(|e| format!("mutex poisoned: {e}"))?
        .static_tier_count();
    assert!(
        static_tier_count > 0,
        "cache built from fixture corpus must yield accepted static-tier drafts (got {static_tier_count})"
    );

    // 6. **Gate R:** Skip loading the file → the static-tier count is zero; the test fails.
    let flm_cfg_skipped = FlmConfig::default();
    assert!(flm_cfg_skipped.speculative.ngram_static.is_none());
    let drafter_skipped =
        NgramCascadeDrafter::from_config(&flm_cfg_skipped, engine.tokenizer.as_ref(), 4)?;
    assert!(
        drafter_skipped.static_cache.is_none(),
        "static cache must NOT be loaded when ngram_static is None"
    );
    let (spy_skipped, spy_skipped_ref) = TestDrafterSpy::new(drafter_skipped);
    let skipped_gen = engine.speculative_generator(&prompt, Box::new(spy_skipped), 4, spec_opts)?;
    let skipped_tokens: Vec<u32> = skipped_gen.collect::<Result<Vec<u32>>>()?;
    assert_eq!(skipped_tokens, baseline_tokens);

    let skipped_static_count = spy_skipped_ref
        .lock()
        .map_err(|e| format!("mutex poisoned: {e}"))?
        .static_tier_count();
    assert_eq!(
        skipped_static_count, 0,
        "Gate R verification: when static cache is not loaded, static-tier count MUST be zero"
    );

    Ok(())
}

#[test]
fn test_l140_corrupted_static_ngram_cache_fails_loudly() -> TestResult {
    let temp_dir = tempfile::Builder::new()
        .prefix("flm_l140_corrupted_")
        .tempdir()?;
    let model_dir = temp_dir.path().join("model");
    std::fs::create_dir_all(&model_dir)?;
    let spec = TinyModelSpec {
        vocab_size: TINY_MODEL_VOCAB_SIZE,
        num_layers: 2,
        hidden_size: 64,
        intermediate_size: 128,
        ..Default::default()
    };
    spec.create_in_dir(&model_dir)?;
    write_tiny_tokenizer(&model_dir, spec.vocab_size)?;

    let corpus_file = temp_dir.path().join("corpus.txt");
    std::fs::write(&corpus_file, "1 2 3 4 5 1 2 3 4 5\n")?;

    let valid_cache_file = temp_dir.path().join("valid.flmngram");
    let build_args = NgramBuildArgs {
        corpus: vec![corpus_file],
        model: model_dir.clone(),
        out: valid_cache_file.clone(),
        min_hit_count: 1,
    };
    run_ngram_command(&NgramSubcommand::Build(build_args))?;
    let valid_bytes = std::fs::read(&valid_cache_file)?;

    let tok = flm_tokenizer::load_tokenizer_from_dir(&model_dir)?;

    // 1. Corrupted magic header
    let mut bad_magic = valid_bytes.clone();
    bad_magic[0] = b'X';
    let bad_magic_file = temp_dir.path().join("bad_magic.flmngram");
    std::fs::write(&bad_magic_file, &bad_magic)?;
    let magic_err = StaticNgramCache::load_from_file(&bad_magic_file);
    assert!(
        magic_err.is_err(),
        "corrupted magic header must fail to load"
    );

    // 2. Corrupted format version
    let mut bad_ver = valid_bytes.clone();
    bad_ver[8] = 99;
    let bad_ver_file = temp_dir.path().join("bad_ver.flmngram");
    std::fs::write(&bad_ver_file, &bad_ver)?;
    let ver_err = StaticNgramCache::load_from_file(&bad_ver_file);
    assert!(
        ver_err.is_err(),
        "unsupported format version must fail to load"
    );

    // 3. Corrupted trailing checksum
    let mut bad_csum = valid_bytes.clone();
    let csum_idx = bad_csum.len().saturating_sub(1);
    bad_csum[csum_idx] ^= 0xFF;
    let bad_csum_file = temp_dir.path().join("bad_csum.flmngram");
    std::fs::write(&bad_csum_file, &bad_csum)?;
    let csum_err = StaticNgramCache::load_from_file(&bad_csum_file);
    assert!(
        csum_err.is_err(),
        "corrupted trailing checksum must fail verification"
    );

    // 4. Corrupted tokenizer digest hash (with updated valid checksum)
    let mut bad_tok = valid_bytes;
    bad_tok[14] ^= 0xFF;
    // Recalculate trailing checksum so magic and checksum pass, but tokenizer verification fails loudly
    let payload_len = bad_tok.len().saturating_sub(8);
    let mut recomputed_csum: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in &bad_tok[..payload_len] {
        recomputed_csum = (recomputed_csum ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3);
    }
    bad_tok[payload_len..].copy_from_slice(&recomputed_csum.to_le_bytes());
    let bad_tok_file = temp_dir.path().join("bad_tok.flmngram");
    std::fs::write(&bad_tok_file, &bad_tok)?;

    let tok_err = StaticNgramCache::load_from_file_with_tokenizer(&bad_tok_file, tok.as_ref());
    assert!(
        tok_err.is_err(),
        "mismatched tokenizer digest must fail loudly"
    );

    // 5. Config loader fail-loud verification with corrupted file
    let mut bad_config = FlmConfig::default();
    bad_config.speculative.ngram_static = Some(bad_csum_file.display().to_string());
    let config_load_err = NgramCascadeDrafter::from_config(&bad_config, tok.as_ref(), 4);
    assert!(
        config_load_err.is_err(),
        "from_config must fail loudly when ngram_static points to a corrupted cache"
    );

    // 6. Non-existent file fails loudly with Io error
    let mut missing_config = FlmConfig::default();
    missing_config.speculative.ngram_static = Some(
        temp_dir
            .path()
            .join("non_existent.flmngram")
            .display()
            .to_string(),
    );
    let missing_err = NgramCascadeDrafter::from_config(&missing_config, tok.as_ref(), 4);
    assert!(
        missing_err.is_err(),
        "from_config must fail loudly when ngram_static file does not exist"
    );

    // 7. Empty corpus file fails loudly during build
    let empty_corpus = temp_dir.path().join("empty_corpus.txt");
    std::fs::write(&empty_corpus, "   \n")?;
    let empty_out = temp_dir.path().join("empty_out.flmngram");
    let empty_build_args = NgramBuildArgs {
        corpus: vec![empty_corpus],
        model: model_dir,
        out: empty_out,
        min_hit_count: 1,
    };
    let empty_build_err = run_ngram_command(&NgramSubcommand::Build(empty_build_args));
    assert!(
        empty_build_err.is_err(),
        "flm ngram build on empty corpus file must fail with error"
    );

    Ok(())
}
