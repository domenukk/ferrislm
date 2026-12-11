// verification-level: V5
//! Integration tests for `L74.D.2`: `JsonlSftDataset` (`ChatTemplate` rendering, prompt masking with `SFT_IGNORE_INDEX`, packing to `max_seq_len`, bounded-window streaming, `fast_rands` shuffling) and `TokenBinDataset` (`docs/design/training_and_quant.md` §4.6).
#![cfg(test)]

use std::{collections::HashMap, io::Write};

use flm_tokenizer::{BpeTokenizer, ChatTemplate, ThinkingOption, bpe_constants::bytes_to_unicode};
use flm_train::{
    JsonlChatTurn, JsonlSftConfig, JsonlSftDataset, JsonlSftExample, SFT_IGNORE_INDEX,
    TokenBinDataset, TokenBinHeader, TokenBinRecord, TokenBinWriter,
    tokenize_sft_example_with_template,
};
use tempfile::NamedTempFile;

fn build_byte_bpe_tokenizer() -> BpeTokenizer {
    let mut vocab = HashMap::new();
    vocab.insert("<unk>".to_owned(), 0);
    vocab.insert("<s>".to_owned(), 1);
    vocab.insert("</s>".to_owned(), 2);
    vocab.insert("<|im_start|>".to_owned(), 3);
    vocab.insert("<|im_end|>".to_owned(), 4);
    vocab.insert("<|endoftext|>".to_owned(), 5);
    vocab.insert("<|role_end|>".to_owned(), 6);
    for (token_id, ch) in (10_u32..).zip(bytes_to_unicode()) {
        vocab.insert(String::from(ch), token_id);
    }
    BpeTokenizer::from_vocab_and_merges(vocab, HashMap::new(), Some(6), Some(1), Some(5))
}

#[test]
fn test_jsonl_sft_dataset_reproducible_packing_and_prompt_masking() {
    let tokenizer = build_byte_bpe_tokenizer();
    let template = ChatTemplate::new().with_thinking(ThinkingOption::Off);

    // 1. Verify single example tokenization masks system/user prompt tokens with SFT_IGNORE_INDEX
    let single_ex = JsonlSftExample {
        messages: vec![
            JsonlChatTurn {
                role: "system".to_owned(),
                content: "You are a concise assistant.".to_owned(),
            },
            JsonlChatTurn {
                role: "user".to_owned(),
                content: "Compute 2 + 2.".to_owned(),
            },
            JsonlChatTurn {
                role: "assistant".to_owned(),
                content: "4".to_owned(),
            },
        ],
    };

    let sft_seq = tokenize_sft_example_with_template(&single_ex, &template, &tokenizer, 256)
        .expect("tokenize_sft_example_with_template");
    assert_eq!(sft_seq.input_ids.len(), sft_seq.labels.len());
    // First tokens belong to system/user prompt and must be masked with SFT_IGNORE_INDEX (-100)
    assert_eq!(sft_seq.labels[0], SFT_IGNORE_INDEX);
    assert!(
        sft_seq.labels.iter().any(|&lbl| lbl != SFT_IGNORE_INDEX),
        "assistant completion tokens must remain unmasked"
    );

    // 2. Write a JSONL corpus and stream packed batches twice with the same job_seed
    let mut tmp = NamedTempFile::new().expect("create temp jsonl");
    for idx in 0..6 {
        let ex = JsonlSftExample {
            messages: vec![
                JsonlChatTurn {
                    role: "user".to_owned(),
                    content: format!("Q{idx}?"),
                },
                JsonlChatTurn {
                    role: "assistant".to_owned(),
                    content: format!("A{idx}!"),
                },
            ],
        };
        let line = serde_json::to_string(&ex).expect("serialize jsonl line");
        writeln!(tmp, "{line}").expect("write jsonl line");
    }
    tmp.flush().expect("flush jsonl");

    let cfg = JsonlSftConfig {
        max_seq_len: 128,
        window_max_bytes: 4096,
        pad_token_id: tokenizer
            .pad_token_id()
            .expect("test tokenizer defines a pad token"),
        job_seed: 0x1234_5678_9ABC_DEF0,
    };

    let mut ds_run1 = JsonlSftDataset::new(tmp.path().to_path_buf(), cfg.clone(), template.clone());
    let mut ds_run2 = JsonlSftDataset::new(tmp.path().to_path_buf(), cfg.clone(), template.clone());
    let mut ds_diff_seed = JsonlSftDataset::new(
        tmp.path().to_path_buf(),
        JsonlSftConfig {
            job_seed: 0xDEAD_BEEF_0000_0001,
            ..cfg
        },
        template,
    );

    let batches_run1 = ds_run1
        .stream_epoch_packed_batches(&tokenizer, 0)
        .expect("stream run 1");
    let batches_run2 = ds_run2
        .stream_epoch_packed_batches(&tokenizer, 0)
        .expect("stream run 2");
    let batches_diff = ds_diff_seed
        .stream_epoch_packed_batches(&tokenizer, 0)
        .expect("stream diff seed");

    assert_ne!(batches_run1.len(), 0);
    assert_eq!(
        batches_run1, batches_run2,
        "fixed corpus and seed must produce byte-identical packed batches across runs"
    );
    assert_ne!(
        batches_run1, batches_diff,
        "distinct job seed must shuffle packed examples into a different order"
    );

    // Verify packed position_ids reset to 0 whenever sequence_ids advances
    for batch in &batches_run1 {
        assert_eq!(batch.input_ids.len(), 128);
        assert_eq!(batch.labels.len(), 128);
        assert_eq!(batch.position_ids.len(), 128);
        assert_eq!(batch.sequence_ids.len(), 128);
        assert!(batch.supervised_tokens > 0);

        for i in 1..batch.valid_tokens {
            if batch.sequence_ids[i] == batch.sequence_ids[i - 1] {
                assert_eq!(
                    batch.position_ids[i],
                    batch.position_ids[i - 1] + 1,
                    "position_ids must increment by 1 within the same packed sequence"
                );
            } else {
                assert_eq!(
                    batch.position_ids[i], 0,
                    "position_ids must reset to 0 at packed sequence boundary {i}"
                );
            }
        }
    }
}

#[test]
fn test_jsonl_sft_dataset_peak_window_bytes_bounded() {
    let tokenizer = build_byte_bpe_tokenizer();
    let template = ChatTemplate::new().with_thinking(ThinkingOption::Off);

    let mut tmp = NamedTempFile::new().expect("create temp jsonl");
    for idx in 0..10 {
        let ex = JsonlSftExample {
            messages: vec![
                JsonlChatTurn {
                    role: "user".to_owned(),
                    content: format!("User prompt {idx} with several words."),
                },
                JsonlChatTurn {
                    role: "assistant".to_owned(),
                    content: format!("Assistant response {idx} with completion text."),
                },
            ],
        };
        let line = serde_json::to_string(&ex).expect("serialize jsonl");
        writeln!(tmp, "{line}").expect("write line");
    }
    tmp.flush().expect("flush");

    let strict_window_bound = 768_usize;
    let cfg = JsonlSftConfig {
        max_seq_len: 96,
        window_max_bytes: strict_window_bound,
        pad_token_id: tokenizer
            .pad_token_id()
            .expect("test tokenizer defines a pad token"),
        job_seed: 777,
    };

    let mut ds = JsonlSftDataset::new(tmp.path().to_path_buf(), cfg, template);
    let batches = ds
        .stream_epoch_packed_batches(&tokenizer, 1)
        .expect("stream with strict window bound");

    assert!(
        batches.len() >= 2,
        "10 examples must flush across multiple windows/batches"
    );
    assert!(
        ds.peak_window_bytes() > 0 && ds.peak_window_bytes() <= ds.window_max_bytes(),
        "peak window bytes {} exceeded configured window bound {}",
        ds.peak_window_bytes(),
        ds.window_max_bytes()
    );
}

#[test]
fn test_token_bin_dataset_round_trip_and_shuffled_streaming() {
    let tmp = NamedTempFile::new().expect("create temp tokenbin");
    let header = TokenBinHeader {
        num_records: 5,
        tokens_per_record: 4,
        features_per_record: 3,
        labels_per_record: 2,
    };

    let mut records = Vec::with_capacity(5);
    let mut writer = TokenBinWriter::create(tmp.path(), header).expect("create TokenBinWriter");
    for r in 0..5_u16 {
        let r_u32 = u32::from(r);
        let rec = TokenBinRecord {
            token_ids: vec![
                r_u32 * 10 + 1,
                r_u32 * 10 + 2,
                r_u32 * 10 + 3,
                r_u32 * 10 + 4,
            ],
            features: vec![f32::from(r) * 0.5, -1.25, 3.75],
            labels: vec![r_u32 % 4, (r_u32 + 1) % 4],
        };
        writer.write_record(&rec).expect("write_record");
        records.push(rec);
    }
    writer.finish().expect("finish TokenBinWriter");

    let dataset = TokenBinDataset::open(tmp.path()).expect("open TokenBinDataset");
    assert_eq!(dataset.header(), header);

    for (idx, expected) in records.iter().enumerate() {
        let actual = dataset
            .read_record(idx as u64)
            .expect("read_record by index");
        assert_eq!(&actual, expected);
    }

    let shuffled_a = dataset
        .read_shuffled_epoch(999, 2)
        .expect("read_shuffled_epoch a");
    let shuffled_b = dataset
        .read_shuffled_epoch(999, 2)
        .expect("read_shuffled_epoch b");
    assert_eq!(shuffled_a.len(), 5);
    assert_eq!(shuffled_a, shuffled_b);
}
