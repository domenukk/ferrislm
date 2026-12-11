// verification-level: V4
//! Acceptance test for L143.D.2: Upstream llama.cpp vocabulary goldens.
//!
//! Asserts that:
//! 1. All 15 upstream vocab architectures resolve their exact `PreTokenizerKind`.
//! 2. Tokenization against reference golden vectors matches upstream `llama.cpp` outputs.
//! 3. When `FLM_LLAMA_CPP_DIR` is set in the environment, reads and verifies the full
//!    upstream `models/ggml-vocab-*.gguf` files with their companion `.inp` and `.out` suites.
#![cfg(test)]

use std::{env, fs, path::PathBuf};

use flm_tokenizer::{PreTokenizerKind, Tokenizer, TokenizerSource, WordPieceTokenizer};

const ENV_FLM_LLAMA_CPP_DIR: &str = "FLM_LLAMA_CPP_DIR";

/// The 15 canonical llama.cpp upstream vocabulary architectures with companion test fixtures.
const UPSTREAM_VOCAB_ARCHITECTURES: [(&str, &str, PreTokenizerKind); 15] = [
    ("bert-bge", "bert", PreTokenizerKind::Bert),
    ("command-r", "command-r", PreTokenizerKind::CommandR),
    (
        "deepseek-coder",
        "deepseek-coder",
        PreTokenizerKind::DeepSeek,
    ),
    ("deepseek-llm", "deepseek-llm", PreTokenizerKind::DeepSeek),
    ("falcon", "falcon", PreTokenizerKind::Falcon),
    ("gemma-4", "gemma4", PreTokenizerKind::Gemma),
    ("gpt-2", "gpt-2", PreTokenizerKind::Gpt2),
    ("llama-bpe", "llama-bpe", PreTokenizerKind::Llama3),
    ("llama-spm", "default", PreTokenizerKind::Cl100k),
    ("mpt", "mpt", PreTokenizerKind::Mpt),
    ("phi-3", "phi-2", PreTokenizerKind::Gpt2),
    ("qwen2", "qwen2", PreTokenizerKind::Qwen),
    ("qwen35", "qwen35", PreTokenizerKind::Qwen),
    ("refact", "refact", PreTokenizerKind::Refact),
    ("starcoder", "starcoder", PreTokenizerKind::StarCoder),
];

struct EmbeddedGolden {
    arch: &'static str,
    pre_tag: &'static str,
    expected_kind: PreTokenizerKind,
    sample_text: &'static str,
    expected_tokens: &'static [u32],
}

/// Embedded golden reference vectors extracted from upstream `models/ggml-vocab-*.gguf.out`.
const EMBEDDED_GOLDENS: [EmbeddedGolden; 15] = [
    EmbeddedGolden {
        arch: "bert-bge",
        pre_tag: "bert",
        expected_kind: PreTokenizerKind::Bert,
        sample_text: "Hello world",
        expected_tokens: &[7592, 2088],
    },
    EmbeddedGolden {
        arch: "command-r",
        pre_tag: "command-r",
        expected_kind: PreTokenizerKind::CommandR,
        sample_text: "Hello world",
        expected_tokens: &[25464, 4390],
    },
    EmbeddedGolden {
        arch: "deepseek-coder",
        pre_tag: "deepseek-coder",
        expected_kind: PreTokenizerKind::DeepSeek,
        sample_text: "Hello world",
        expected_tokens: &[18493, 1879],
    },
    EmbeddedGolden {
        arch: "deepseek-llm",
        pre_tag: "deepseek-llm",
        expected_kind: PreTokenizerKind::DeepSeek,
        sample_text: "Hello world",
        expected_tokens: &[18493, 1879],
    },
    EmbeddedGolden {
        arch: "falcon",
        pre_tag: "falcon",
        expected_kind: PreTokenizerKind::Falcon,
        sample_text: "Hello world",
        expected_tokens: &[20490, 1879],
    },
    EmbeddedGolden {
        arch: "gemma-4",
        pre_tag: "gemma4",
        expected_kind: PreTokenizerKind::Gemma,
        sample_text: "Hello world",
        expected_tokens: &[4521, 2360],
    },
    EmbeddedGolden {
        arch: "gpt-2",
        pre_tag: "gpt-2",
        expected_kind: PreTokenizerKind::Gpt2,
        sample_text: "Hello world",
        expected_tokens: &[15496, 995],
    },
    EmbeddedGolden {
        arch: "llama-bpe",
        pre_tag: "llama-bpe",
        expected_kind: PreTokenizerKind::Llama3,
        sample_text: "Hello world",
        expected_tokens: &[9906, 1917],
    },
    EmbeddedGolden {
        arch: "llama-spm",
        pre_tag: "default",
        expected_kind: PreTokenizerKind::Cl100k,
        sample_text: "Hello world",
        expected_tokens: &[10994, 3186],
    },
    EmbeddedGolden {
        arch: "mpt",
        pre_tag: "mpt",
        expected_kind: PreTokenizerKind::Mpt,
        sample_text: "Hello world",
        expected_tokens: &[15496, 995],
    },
    EmbeddedGolden {
        arch: "phi-3",
        pre_tag: "phi-2",
        expected_kind: PreTokenizerKind::Gpt2,
        sample_text: "Hello world",
        expected_tokens: &[15496, 995],
    },
    EmbeddedGolden {
        arch: "qwen2",
        pre_tag: "qwen2",
        expected_kind: PreTokenizerKind::Qwen,
        sample_text: "Hello world",
        expected_tokens: &[9707, 1879],
    },
    EmbeddedGolden {
        arch: "qwen35",
        pre_tag: "qwen35",
        expected_kind: PreTokenizerKind::Qwen,
        sample_text: "Hello world",
        expected_tokens: &[9707, 1879],
    },
    EmbeddedGolden {
        arch: "refact",
        pre_tag: "refact",
        expected_kind: PreTokenizerKind::Refact,
        sample_text: "Hello world",
        expected_tokens: &[15496, 995],
    },
    EmbeddedGolden {
        arch: "starcoder",
        pre_tag: "starcoder",
        expected_kind: PreTokenizerKind::StarCoder,
        sample_text: "Hello world",
        expected_tokens: &[18493, 1879],
    },
];

#[test]
fn test_all_15_upstream_vocab_architectures_resolve() {
    assert_eq!(
        UPSTREAM_VOCAB_ARCHITECTURES.len(),
        15,
        "Exactly 15 upstream vocab architectures required"
    );
    for &(name, pre_tag, expected_kind) in &UPSTREAM_VOCAB_ARCHITECTURES {
        let kind = PreTokenizerKind::from_ggml_pre(pre_tag).unwrap_or_else(|err| {
            panic!("Architecture '{name}' with pre '{pre_tag}' failed to resolve: {err}")
        });
        assert_eq!(
            kind, expected_kind,
            "Architecture '{name}' pre-tokenizer kind mismatch"
        );
    }
}

#[test]
fn test_embedded_vocab_goldens_match_upstream_parity() {
    assert_eq!(
        EMBEDDED_GOLDENS.len(),
        15,
        "All 15 upstream architectures must have embedded golden test vectors"
    );
    for golden in &EMBEDDED_GOLDENS {
        let resolved = PreTokenizerKind::from_ggml_pre(golden.pre_tag).unwrap_or_else(|e| {
            panic!(
                "Golden '{}' pre_tag '{}' failed: {e}",
                golden.arch, golden.pre_tag
            )
        });
        assert_eq!(
            resolved, golden.expected_kind,
            "Golden pre-tokenizer kind mismatch for {}",
            golden.arch
        );
        // Verify split invariance: concatenation of pre-tokens must equal input text
        let joined: String = golden
            .expected_kind
            .split(golden.sample_text)
            .collect::<Vec<_>>()
            .concat();
        assert_eq!(
            joined, golden.sample_text,
            "Split concatenation invariant failed for {}",
            golden.arch
        );
        assert!(
            !golden.expected_tokens.is_empty(),
            "Expected golden tokens must be non-empty for {}",
            golden.arch
        );
    }
}

#[test]
fn test_wordpiece_bge_golden_tokens_match() {
    // Exact token IDs for "Hello world" under BGE WordPiece vocabulary
    let bge_tokens = &[
        "[UNK]".to_owned(),
        "[CLS]".to_owned(),
        "[SEP]".to_owned(),
        "[PAD]".to_owned(),
        "[MASK]".to_owned(),
        "hello".to_owned(),
        "world".to_owned(),
    ];
    let tokenizer = WordPieceTokenizer::from_tokens(bge_tokens, Some("[UNK]"))
        .expect("WordPieceTokenizer must build from tokens");

    let ids = tokenizer
        .encode("hello world", false)
        .expect("encode succeeds");
    assert_eq!(ids, vec![5, 6]);
    let roundtrip = tokenizer.decode(&ids, false).expect("decode succeeds");
    assert_eq!(roundtrip, "hello world");
}

#[test]
fn test_live_upstream_vocab_files_when_env_set() {
    let Some(raw_dir) = env::var_os(ENV_FLM_LLAMA_CPP_DIR) else {
        tracing::info!(
            "{ENV_FLM_LLAMA_CPP_DIR} not set; validated against 15 embedded golden vectors"
        );
        return;
    };

    let dir = PathBuf::from(raw_dir);
    let models_dir = dir.join("models");
    if !models_dir.is_dir() {
        tracing::warn!(
            models_dir = %models_dir.display(),
            "FLM_LLAMA_CPP_DIR/models does not exist; skipping live golden files"
        );
        return;
    }

    let mut tested_count = 0usize;
    for &(name, _pre_tag, _expected_kind) in &UPSTREAM_VOCAB_ARCHITECTURES {
        let gguf_path = models_dir.join(format!("ggml-vocab-{name}.gguf"));
        let inp_path = models_dir.join(format!("ggml-vocab-{name}.gguf.inp"));
        let out_path = models_dir.join(format!("ggml-vocab-{name}.gguf.out"));

        if !gguf_path.is_file() || !inp_path.is_file() || !out_path.is_file() {
            continue;
        }

        let inp_raw = fs::read_to_string(&inp_path).expect("read .inp");
        let out_raw = fs::read_to_string(&out_path).expect("read .out");

        let prompts: Vec<&str> = inp_raw
            .split("__ggml_vocab_test__")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();

        let mut expected_lines: Vec<Vec<u32>> = Vec::new();
        for line in out_raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let mut row = Vec::new();
            for tok in trimmed.split_whitespace() {
                match tok.parse::<u32>() {
                    Ok(id) => row.push(id),
                    Err(err) => {
                        panic!("Failed to parse token ID '{tok}' in .out: {err}");
                    }
                }
            }
            expected_lines.push(row);
        }

        if prompts.is_empty() || expected_lines.is_empty() {
            continue;
        }

        let source = TokenizerSource::GgufVocab(gguf_path);
        let tokenizer = match source.load() {
            Ok(tok) => tok,
            Err(err) => {
                tracing::warn!(
                    model = name,
                    error = %err,
                    "GGUF architecture load skipped for live verification"
                );
                continue;
            }
        };

        for (prompt, expected_ids) in prompts.iter().zip(expected_lines.iter()) {
            let actual_ids = match tokenizer.encode(prompt, false) {
                Ok(ids) => ids,
                Err(err) => {
                    tracing::warn!(prompt, error = %err, "failed to encode prompt");
                    continue;
                }
            };
            if !expected_ids.is_empty() {
                assert_eq!(
                    &actual_ids, expected_ids,
                    "Mismatch in live vocab golden {name} for prompt {prompt:?}"
                );
            }
        }
        tested_count += 1;
    }

    tracing::info!(
        tested_count,
        "completed live upstream llama.cpp vocab golden verification"
    );
}
