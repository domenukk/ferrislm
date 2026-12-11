//! `flm ngram build --corpus <files>... --model <model> --out <file>` CLI subcommand (`L140.C.2`).

use std::path::PathBuf;

use clap::{Args, Subcommand};
use flm_common::{Error, Result};
use flm_engine::speculative::{StaticNgramCache, compute_tokenizer_digest};

/// Static n-gram cache management subcommands (`L140.C.2`).
#[derive(Subcommand, Debug, Clone)]
pub enum NgramSubcommand {
    /// Build a static n-gram corpus cache file (`FLMNGRM1`).
    Build(NgramBuildArgs),
}

/// CLI arguments for `flm ngram build --corpus <files>... --model <model> --out <file>` (`L140.C.2`).
#[derive(Args, Debug, Clone)]
pub struct NgramBuildArgs {
    /// One or more corpus text or token files to index.
    #[arg(long, required = true, num_args = 1..)]
    pub corpus: Vec<PathBuf>,

    /// Path to model directory containing tokenizer.json / tokenizer.model.
    #[arg(long, required = true)]
    pub model: PathBuf,

    /// Output path for the generated binary static n-gram cache file.
    #[arg(long, required = true)]
    pub out: PathBuf,

    /// Minimum corpus observation count required for an n-gram transition (default 1).
    #[arg(long, default_value_t = 1)]
    pub min_hit_count: u32,
}

/// Execute `flm ngram build` to create a binary `FLMNGRM1` static n-gram cache (`L140.C.2`).
///
/// # Errors
/// Returns [`Error`] if tokenizer resolution fails, corpus cannot be read, or saving fails.
pub fn run_ngram_build_cmd(args: &NgramBuildArgs) -> Result<()> {
    if args.corpus.is_empty() {
        return Err(Error::Config(
            "`flm ngram build` requires at least one corpus file via `--corpus <files>...`"
                .to_owned(),
        ));
    }
    let resolved_model_dir = crate::backend::resolve_model_dir(&args.model);
    let tokenizer = match flm_tokenizer::load_tokenizer_from_dir(&resolved_model_dir) {
        Ok(tok) => tok,
        Err(dir_err) => {
            tracing::debug!(
                dir_err = %dir_err,
                model_dir = %resolved_model_dir.display(),
                "load_tokenizer_from_dir failed; trying load_tokenizer_from_file"
            );
            flm_tokenizer::load_tokenizer_from_file(&resolved_model_dir).map_err(|file_err| {
                Error::Config(format!(
                    "Failed to load tokenizer from {}: {dir_err}; {file_err}",
                    resolved_model_dir.display()
                ))
            })?
        }
    };

    let tokenizer_hash = compute_tokenizer_digest(tokenizer.as_ref());
    let mut all_tokens: Vec<u32> = Vec::new();
    for corpus_path in &args.corpus {
        let content = std::fs::read_to_string(corpus_path).map_err(|err| {
            Error::Io(std::io::Error::new(
                err.kind(),
                format!(
                    "Failed to read corpus file {}: {err}",
                    corpus_path.display()
                ),
            ))
        })?;
        if content.trim().is_empty() {
            return Err(Error::Config(format!(
                "Corpus file is empty: {}",
                corpus_path.display()
            )));
        }
        let words: Vec<&str> = content.split_whitespace().collect();
        let mut parsed_token_ids = Vec::with_capacity(words.len());
        let mut all_numeric = !words.is_empty();
        for w in &words {
            match w.parse::<u32>() {
                Ok(id) => parsed_token_ids.push(id),
                Err(parse_err) => {
                    tracing::debug!(
                        word = w,
                        error = %parse_err,
                        "token not numeric; encoding corpus text with tokenizer"
                    );
                    all_numeric = false;
                    break;
                }
            }
        }
        if all_numeric && parsed_token_ids.len() >= 2 {
            all_tokens.extend(parsed_token_ids);
        } else {
            let encoded = tokenizer.encode(content.trim(), false)?;
            all_tokens.extend(encoded);
        }
    }

    if all_tokens.len() < 3 {
        return Err(Error::Config(format!(
            "Corpus files produced fewer than 3 tokens (got {}); cannot build n-gram transitions",
            all_tokens.len()
        )));
    }

    let cache = StaticNgramCache::from_corpus_tokens(&all_tokens)
        .with_min_hit_count(args.min_hit_count)
        .with_tokenizer_hash(tokenizer_hash);

    cache.save_to_file(&args.out)?;
    crate::out_println!(
        "Built static n-gram cache: {} populated entries, tokenizer hash {:#018x} -> {}",
        cache.populated_entries(),
        tokenizer_hash,
        args.out.display()
    );
    Ok(())
}

/// Execute `flm ngram` subcommand dispatch (`L140.C.2`).
///
/// # Errors
/// Returns [`Error`] if building or persisting the static cache fails.
pub fn run_ngram_command(subcmd: &NgramSubcommand) -> Result<()> {
    match subcmd {
        NgramSubcommand::Build(args) => run_ngram_build_cmd(args),
    }
}
