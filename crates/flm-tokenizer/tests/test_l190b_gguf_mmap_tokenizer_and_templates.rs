// verification-level: V5
//! End-to-end V5 tests for L190.B (`flm-tokenizer`):
//! 1. Streaming bounded header-only GGUF reading (proving tensor bytes are NEVER read into RAM).
//! 2. Embedded GGUF `"gpt2"` byte-level BPE tokenizer constructor (merges, pre-tokenizer, specials, round-trip).
//! 3. Embedded GGUF `"gemma4"` / `"gemma3"` / `"spm"` Unigram tokenizer constructor (scores, `<0xNN>` byte fallback,
//!    space-prefix `▁`, Gemma-4 special tokens, round-trip).
//! 4. Distinct `ChatTemplate` dialects for Gemma 2/3 (`Gemma2`), GLM-4/5 (`Glm4`), Phi-3 (`Phi3`),
//!    Phi-4 (`Phi4`), and Kimi (`Kimi`) — exact multi-turn rendering, system prompts, assistant prefixes,
//!    stop tokens, md-tmpl parity, and collision-free auto-detection from both `tokenizer_config.json`
//!    and `model_type` / `config.json`.
#![cfg(test)]

use std::{
    fs,
    io::{Cursor, Read, Write as _},
};

use flm_tokenizer::{
    BpeTokenizer, ChatMessage, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource,
    DecodeOptions, EncodeOptions, PreTokenizerKind, ThinkingOption, Tokenizer, TokenizerSource,
    UnigramTokenizer, bpe_constants::bytes_to_unicode, load_tokenizer_from_gguf_reader,
    read_gguf_tokenizer_metadata_from_bytes,
};
use tempfile::tempdir;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_V3: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;

const TOKEN_TYPE_NORMAL: i32 = 1;
const TOKEN_TYPE_UNKNOWN: i32 = 2;
const TOKEN_TYPE_CONTROL: i32 = 3;
const TOKEN_TYPE_USER_DEFINED: i32 = 4;
const TOKEN_TYPE_BYTE: i32 = 6;

enum TestGgufVal<'a> {
    U32(u32),
    Bool(bool),
    Str(&'a str),
    StrArray(&'a [String]),
    F32Array(&'a [f32]),
    I32Array(&'a [i32]),
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    let len = u64::try_from(s.len()).expect("string len fits u64");
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_synthetic_gguf_header(kvs: &[(&str, TestGgufVal<'_>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(GGUF_MAGIC);
    out.extend_from_slice(&GGUF_V3.to_le_bytes());
    // Claim 1 tensor so realistic headers are exercised; payload lives after KV section.
    out.extend_from_slice(&1u64.to_le_bytes());
    let kv_count = u64::try_from(kvs.len()).expect("kv count fits u64");
    out.extend_from_slice(&kv_count.to_le_bytes());

    for (key, val) in kvs {
        push_gguf_str(&mut out, key);
        match val {
            TestGgufVal::U32(v) => {
                out.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            TestGgufVal::Bool(b) => {
                out.extend_from_slice(&GGUF_TYPE_BOOL.to_le_bytes());
                out.push(u8::from(*b));
            }
            TestGgufVal::Str(s) => {
                out.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                push_gguf_str(&mut out, s);
            }
            TestGgufVal::StrArray(arr) => {
                out.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
                out.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
                let len = u64::try_from(arr.len()).expect("arr len fits u64");
                out.extend_from_slice(&len.to_le_bytes());
                for item in *arr {
                    push_gguf_str(&mut out, item);
                }
            }
            TestGgufVal::F32Array(arr) => {
                out.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
                out.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
                let len = u64::try_from(arr.len()).expect("arr len fits u64");
                out.extend_from_slice(&len.to_le_bytes());
                for &v in *arr {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            TestGgufVal::I32Array(arr) => {
                out.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
                out.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
                let len = u64::try_from(arr.len()).expect("arr len fits u64");
                out.extend_from_slice(&len.to_le_bytes());
                for &v in *arr {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}

struct CountingReader<R> {
    inner: R,
    bytes_read: u64,
}

impl<R: Read> Read for CountingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes_read += u64::try_from(n).expect("read count fits u64");
        Ok(n)
    }
}

fn build_mini_gpt2_gguf_header() -> (Vec<u8>, u32, u32, u32, u32) {
    let b2u = bytes_to_unicode();
    let mut tokens: Vec<String> = b2u.iter().map(ToString::to_string).collect();
    let mut token_types = vec![TOKEN_TYPE_NORMAL; tokens.len()];

    // Merged multi-character tokens (using GPT-2 byte-unicode space `\u{0120}` = `Ġ`).
    let space_sym = b2u[usize::from(b' ')];
    let merged_pieces = [
        "he".to_owned(),
        "ll".to_owned(),
        "hel".to_owned(),
        "hell".to_owned(),
        "hello".to_owned(),
        format!("{space_sym}w"),
        format!("{space_sym}wo"),
        format!("{space_sym}wor"),
        format!("{space_sym}worl"),
        format!("{space_sym}world"),
    ];
    for p in merged_pieces {
        tokens.push(p);
        token_types.push(TOKEN_TYPE_NORMAL);
    }

    let im_start_id = u32::try_from(tokens.len()).expect("id fits u32");
    tokens.push("<|im_start|>".to_owned());
    token_types.push(TOKEN_TYPE_CONTROL);

    let im_end_id = u32::try_from(tokens.len()).expect("id fits u32");
    tokens.push("<|im_end|>".to_owned());
    token_types.push(TOKEN_TYPE_CONTROL);

    let eos_id = u32::try_from(tokens.len()).expect("id fits u32");
    tokens.push("<|endoftext|>".to_owned());
    token_types.push(TOKEN_TYPE_CONTROL);

    let user_tag_id = u32::try_from(tokens.len()).expect("id fits u32");
    tokens.push("<custom_user_tag>".to_owned());
    token_types.push(TOKEN_TYPE_USER_DEFINED);

    let merges = vec![
        "h e".to_owned(),
        "he l".to_owned(),
        "hel l".to_owned(),
        "hell o".to_owned(),
        format!("{space_sym} w"),
        format!("{space_sym}w o"),
        format!("{space_sym}wo r"),
        format!("{space_sym}wor l"),
        format!("{space_sym}worl d"),
    ];

    let header = build_synthetic_gguf_header(&[
        ("general.architecture", TestGgufVal::Str("qwen35")),
        ("tokenizer.ggml.model", TestGgufVal::Str("gpt2")),
        ("tokenizer.ggml.pre", TestGgufVal::Str("qwen35")),
        ("tokenizer.ggml.tokens", TestGgufVal::StrArray(&tokens)),
        ("tokenizer.ggml.merges", TestGgufVal::StrArray(&merges)),
        (
            "tokenizer.ggml.token_type",
            TestGgufVal::I32Array(&token_types),
        ),
        ("tokenizer.ggml.eos_token_id", TestGgufVal::U32(eos_id)),
        ("tokenizer.ggml.eot_token_id", TestGgufVal::U32(im_end_id)),
        ("tokenizer.ggml.add_bos_token", TestGgufVal::Bool(false)),
    ]);
    (header, im_start_id, im_end_id, eos_id, user_tag_id)
}

fn build_mini_gemma4_gguf_header(
    model_tag: &str,
    add_space_prefix: Option<bool>,
) -> (Vec<u8>, u32, u32, u32, u32) {
    let mut tokens: Vec<String> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    let mut token_types: Vec<i32> = Vec::new();

    let pad_id = 0u32;
    tokens.push("<pad>".to_owned());
    scores.push(0.0);
    token_types.push(TOKEN_TYPE_CONTROL);

    let eos_id = 1u32;
    tokens.push("<eos>".to_owned());
    scores.push(0.0);
    token_types.push(TOKEN_TYPE_CONTROL);

    let bos_id = 2u32;
    tokens.push("<bos>".to_owned());
    scores.push(0.0);
    token_types.push(TOKEN_TYPE_CONTROL);

    let unk_id = 3u32;
    tokens.push("<unk>".to_owned());
    scores.push(-10.0);
    token_types.push(TOKEN_TYPE_UNKNOWN);

    let turn_open_id = u32::try_from(tokens.len()).expect("id fits u32");
    tokens.push("<|turn>".to_owned());
    scores.push(0.0);
    token_types.push(TOKEN_TYPE_USER_DEFINED);

    let turn_close_id = u32::try_from(tokens.len()).expect("id fits u32");
    tokens.push("<turn|>".to_owned());
    scores.push(0.0);
    token_types.push(TOKEN_TYPE_CONTROL);

    tokens.push("<|thought>".to_owned());
    scores.push(0.0);
    token_types.push(TOKEN_TYPE_USER_DEFINED);

    tokens.push("<thought|>".to_owned());
    scores.push(0.0);
    token_types.push(TOKEN_TYPE_USER_DEFINED);

    // Full 256 byte-fallback table `<0x00>`..`<0xFF>`
    for b in 0u8..=255 {
        tokens.push(format!("<0x{b:02X}>"));
        scores.push(-8.0);
        token_types.push(TOKEN_TYPE_BYTE);
    }

    // Printable ASCII characters as base unigram pieces
    for b in 32u8..=126 {
        let ch = if b == b' ' { '\u{2581}' } else { char::from(b) };
        tokens.push(ch.to_string());
        scores.push(-4.5);
        token_types.push(TOKEN_TYPE_NORMAL);
    }
    tokens.push("\n".to_owned());
    scores.push(-3.0);
    token_types.push(TOKEN_TYPE_NORMAL);

    // High-scoring multi-character pieces
    for (piece, score) in [
        ("Hello", -1.0_f32),
        ("\u{2581}Hello", -1.0_f32),
        ("\u{2581}world", -1.1_f32),
        ("\u{2581}Gemma", -1.2_f32),
        ("user", -1.3_f32),
        ("model", -1.3_f32),
    ] {
        tokens.push(piece.to_owned());
        scores.push(score);
        token_types.push(TOKEN_TYPE_NORMAL);
    }

    let mut kvs: Vec<(&str, TestGgufVal<'_>)> = vec![
        ("general.architecture", TestGgufVal::Str("gemma4")),
        ("tokenizer.ggml.model", TestGgufVal::Str(model_tag)),
        ("tokenizer.ggml.pre", TestGgufVal::Str("gemma4")),
        ("tokenizer.ggml.tokens", TestGgufVal::StrArray(&tokens)),
        ("tokenizer.ggml.scores", TestGgufVal::F32Array(&scores)),
        (
            "tokenizer.ggml.token_type",
            TestGgufVal::I32Array(&token_types),
        ),
        ("tokenizer.ggml.padding_token_id", TestGgufVal::U32(pad_id)),
        ("tokenizer.ggml.eos_token_id", TestGgufVal::U32(eos_id)),
        ("tokenizer.ggml.bos_token_id", TestGgufVal::U32(bos_id)),
        ("tokenizer.ggml.unknown_token_id", TestGgufVal::U32(unk_id)),
        ("tokenizer.ggml.add_bos_token", TestGgufVal::Bool(true)),
        ("tokenizer.ggml.add_eos_token", TestGgufVal::Bool(false)),
    ];
    if let Some(sp) = add_space_prefix {
        kvs.push(("tokenizer.ggml.add_space_prefix", TestGgufVal::Bool(sp)));
    }
    let header = build_synthetic_gguf_header(&kvs);
    (header, bos_id, eos_id, turn_open_id, turn_close_id)
}

#[test]
fn test_l190b_gguf_header_only_streaming_never_reads_tensor_payload() {
    let (header_bytes, _, _, _, _) = build_mini_gpt2_gguf_header();
    let header_len = u64::try_from(header_bytes.len()).expect("header len fits u64");

    // 1. CountingReader over [header | 4 MiB poison tensor bytes]:
    //    must read EXACTLY header_len bytes and ZERO bytes from the tensor payload tail.
    let poison_tail_len = 4 * 1024 * 1024usize;
    let mut combined = Vec::with_capacity(header_bytes.len() + poison_tail_len);
    combined.extend_from_slice(&header_bytes);
    combined.resize(header_bytes.len() + poison_tail_len, 0xDE);

    let mut counting = CountingReader {
        inner: Cursor::new(combined.as_slice()),
        bytes_read: 0,
    };
    let (tok, reported_bytes) =
        load_tokenizer_from_gguf_reader(&mut counting).expect("stream GGUF header");
    assert_eq!(
        counting.bytes_read, header_len,
        "streaming GGUF tokenizer reader MUST stop right after KV metadata and never touch tensor bytes"
    );
    assert_eq!(reported_bytes, header_len);
    let parsed_meta =
        read_gguf_tokenizer_metadata_from_bytes(&header_bytes).expect("parse GGUF header metadata");
    assert_eq!(parsed_meta.tensor_count, 1);
    assert_eq!(parsed_meta.header_bytes_read, header_len);
    let ids = tok.encode("hello world", false).expect("encode");
    assert_eq!(tok.decode(&ids, false).expect("decode"), "hello world");

    // 2. Sparse 256 MiB .gguf file on disk via TokenizerSource::GgufVocab::load():
    //    proves multi-GB GGUF checkpoints never allocate/read tensor weights into RAM.
    let dir = tempdir().expect("tempdir");
    let gguf_path = dir.path().join("sparse_256mb_model.gguf");
    {
        let file = fs::File::create(&gguf_path).expect("create sparse gguf");
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(&header_bytes).expect("write header");
        let file = writer.into_inner().expect("flush header");
        let sparse_total_len = header_len + 256 * 1024 * 1024;
        file.set_len(sparse_total_len)
            .expect("extend sparse 256 MiB tail");
    }
    let source = TokenizerSource::discover(&gguf_path).expect("discover gguf");
    assert_eq!(source, TokenizerSource::GgufVocab(gguf_path));
    let disk_tok = source
        .load()
        .expect("TokenizerSource::GgufVocab::load must stream header only");
    let disk_ids = disk_tok.encode("hello world", false).expect("encode");
    assert_eq!(disk_ids, ids);
    assert_eq!(
        disk_tok.decode(&disk_ids, false).expect("decode"),
        "hello world"
    );
}

#[test]
fn test_l190b_gguf_gpt2_bpe_roundtrip_merges_pre_and_specials() {
    let (header_bytes, im_start_id, im_end_id, eos_id, user_tag_id) = build_mini_gpt2_gguf_header();
    let dir = tempdir().expect("tempdir");
    let gguf_path = dir.path().join("qwen35_bpe.gguf");
    fs::write(&gguf_path, &header_bytes).expect("write gpt2 gguf");

    let bpe = BpeTokenizer::from_gguf_file(&gguf_path).expect("load gpt2 BPE from GGUF file");
    assert_eq!(bpe.pre_tokenizer_kind(), PreTokenizerKind::Qwen);
    assert_eq!(bpe.eos_token_id(), Some(eos_id));
    assert!(bpe.is_eos(eos_id));
    assert!(bpe.is_eos(im_end_id));
    assert!(bpe.is_special_token(im_start_id));
    assert!(bpe.is_special_token(im_end_id));
    assert!(!bpe.is_special_token(user_tag_id));
    assert_eq!(
        bpe.encode("<custom_user_tag>", true)
            .expect("encode user tag"),
        vec![user_tag_id]
    );

    // Verify merges actually fired: "hello world" -> 2 merged tokens ["hello", "Ġworld"]!
    let merged_ids = bpe.encode("hello world", false).expect("encode merged");
    assert_eq!(
        merged_ids.len(),
        2,
        "BPE merges must collapse 'hello world' into 2 tokens, got {merged_ids:?}"
    );
    assert_eq!(
        bpe.decode(&merged_ids, false).expect("decode"),
        "hello world"
    );

    // Verify full UTF-8 multibyte round-trip (ASCII + accents + CJK + emoji)
    let rich_text = "hello world! café 🚀 日本語 123";
    let rich_ids = bpe.encode(rich_text, false).expect("encode rich UTF-8");
    assert_eq!(
        bpe.decode(&rich_ids, false).expect("decode rich"),
        rich_text
    );

    // Verify special control token atomic encoding and skip_special behavior
    let chat_text = "<|im_start|>hello world<|im_end|>";
    let chat_ids = bpe
        .encode_with_options(chat_text, EncodeOptions::DEFAULT)
        .expect("encode chat with specials");
    assert_eq!(chat_ids.first().copied(), Some(im_start_id));
    assert_eq!(chat_ids.last().copied(), Some(im_end_id));
    assert_eq!(
        bpe.decode_bytes_with_options(&chat_ids, DecodeOptions::KEEP_SPECIAL)
            .expect("keep special"),
        chat_text.as_bytes()
    );
    assert_eq!(
        bpe.decode(&chat_ids, true).expect("skip special"),
        "hello world"
    );
}

#[test]
fn test_l190b_gguf_gemma4_unigram_roundtrip_scores_byte_fallback_and_specials() {
    for model_tag in ["gemma4", "llama", "gemma3", "spm"] {
        let add_space_prefix = if model_tag == "spm" {
            Some(false)
        } else {
            None
        };
        let (header_bytes, bos_id, eos_id, turn_open_id, turn_close_id) =
            build_mini_gemma4_gguf_header(model_tag, add_space_prefix);
        let dir = tempdir().expect("tempdir");
        let gguf_path = dir.path().join(format!("{model_tag}.gguf"));
        fs::write(&gguf_path, &header_bytes).expect("write unigram gguf");

        let source_tok = TokenizerSource::GgufVocab(gguf_path.clone())
            .load()
            .expect("load Unigram via TokenizerSource::GgufVocab");
        assert_eq!(source_tok.bos_token_id(), Some(bos_id));
        assert_eq!(source_tok.eos_token_id(), Some(eos_id));
        assert!(source_tok.is_eos(eos_id));
        assert!(
            source_tok.is_eos(turn_close_id),
            "Gemma4 <turn|> must be registered as an EOS/turn-end token for model_tag={model_tag}"
        );

        let unigram = UnigramTokenizer::from_gguf_file(&gguf_path)
            .expect("load directly via UnigramTokenizer::from_gguf_file");
        assert!(
            unigram.prepend_scheme == flm_tokenizer::PrependScheme::Never,
            "Gemma4 GGUF must default add_space_prefix = false (model_tag={model_tag})"
        );

        // Score-guided Viterbi segmentation + exact round-trip without spurious leading space
        let ids = source_tok
            .encode("Hello world", false)
            .expect("encode Hello world");
        assert_eq!(
            ids.len(),
            2,
            "Viterbi scores must select ['Hello', '▁world'] (2 tokens), got {ids:?}"
        );
        assert_eq!(
            source_tok.decode(&ids, true).expect("decode Hello world"),
            "Hello world"
        );

        // Byte fallback `<0xNN>` exact round-trip for OOV UTF-8 emoji & control byte
        let oov_text = "Hello 🚀 Gemma";
        let oov_ids = source_tok
            .encode(oov_text, false)
            .expect("encode emoji OOV");
        assert_eq!(
            source_tok.decode(&oov_ids, true).expect("decode emoji OOV"),
            oov_text
        );

        // Gemma 4 special / user-defined turn tokens encode atomically
        let turn_prompt = "<|turn>user\nHello world<turn|>\n<|turn>model\n";
        let turn_ids = source_tok
            .encode(turn_prompt, true)
            .expect("encode gemma4 turn prompt");
        assert_eq!(turn_ids.first().copied(), Some(bos_id));
        assert!(turn_ids.contains(&turn_open_id));
        assert!(turn_ids.contains(&turn_close_id));
        assert_eq!(
            source_tok
                .decode(&turn_ids, false)
                .expect("decode keeping specials"),
            format!("<bos>{turn_prompt}")
        );
    }
}

#[test]
fn test_l190b_all_five_new_chat_template_dialects_exact_rendering() {
    let sys = ChatMessage::system("You are concise.");
    let u1 = ChatMessage::user("Hi");
    let a1 = ChatMessage::assistant("Hello!");
    let u2 = ChatMessage::user("2+2?");
    let multi = vec![sys, u1.clone(), a1, u2];

    // 1. Gemma 2 / Gemma 3
    let gemma2 = ChatTemplate::for_model_type("gemma3").expect("resolve gemma3");
    assert_eq!(gemma2.style, ChatTemplateStyle::Gemma2);
    assert_eq!(gemma2.style.turn_close_marker(), "<end_of_turn>");
    let g2_single = gemma2
        .render(std::slice::from_ref(&u1), true)
        .expect("render gemma2 single");
    assert_eq!(
        g2_single,
        "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n"
    );
    assert!(
        !g2_single.contains("<|turn>"),
        "Gemma 2/3 must NOT use Gemma 4 <|turn> syntax"
    );
    let g2_multi = gemma2.render(&multi, true).expect("render gemma2 multi");
    assert_eq!(
        g2_multi,
        "<start_of_turn>user\nYou are concise.\n\nHi<end_of_turn>\n<start_of_turn>model\nHello!<end_of_turn>\n<start_of_turn>user\n2+2?<end_of_turn>\n<start_of_turn>model\n"
    );
    assert_eq!(
        gemma2
            .render_via_md_tmpl(&multi, &[], true)
            .expect("md_tmpl gemma2"),
        g2_multi
    );

    // 2. GLM-4 / GLM-5
    let glm4 = ChatTemplate::for_model_type("glm5").expect("resolve glm5");
    assert_eq!(glm4.style, ChatTemplateStyle::Glm4);
    assert_eq!(glm4.style.turn_close_marker(), "<|user|>");
    let glm_single = glm4
        .render(std::slice::from_ref(&u1), true)
        .expect("render glm4 single");
    assert_eq!(glm_single, "[gMASK]<sop><|user|>\nHi<|assistant|>\n");
    let glm_multi = glm4.render(&multi, true).expect("render glm4 multi");
    assert_eq!(
        glm_multi,
        "[gMASK]<sop><|system|>\nYou are concise.<|user|>\nHi<|assistant|>\nHello!<|user|>\n2+2?<|assistant|>\n"
    );
    assert_eq!(
        glm4.render_via_md_tmpl(&multi, &[], true)
            .expect("md_tmpl glm4"),
        glm_multi
    );

    // 3. Phi-3
    let phi3 = ChatTemplate::for_model_type("phi3").expect("resolve phi3");
    assert_eq!(phi3.style, ChatTemplateStyle::Phi3);
    assert_eq!(phi3.style.turn_close_marker(), "<|end|>");
    let p3_multi = phi3.render(&multi, true).expect("render phi3 multi");
    assert_eq!(
        p3_multi,
        "<|system|>\nYou are concise.<|end|>\n<|user|>\nHi<|end|>\n<|assistant|>\nHello!<|end|>\n<|user|>\n2+2?<|end|>\n<|assistant|>\n"
    );
    assert_eq!(
        phi3.render_via_md_tmpl(&multi, &[], true)
            .expect("md_tmpl phi3"),
        p3_multi
    );

    // 4. Phi-4
    let phi4 = ChatTemplate::for_model_type("phi4").expect("resolve phi4");
    assert_eq!(phi4.style, ChatTemplateStyle::Phi4);
    assert_eq!(phi4.style.turn_close_marker(), "<|im_end|>");
    let p4_multi = phi4.render(&multi, true).expect("render phi4 multi");
    assert_eq!(
        p4_multi,
        "<|im_start|>system<|im_sep|>You are concise.<|im_end|><|im_start|>user<|im_sep|>Hi<|im_end|><|im_start|>assistant<|im_sep|>Hello!<|im_end|><|im_start|>user<|im_sep|>2+2?<|im_end|><|im_start|>assistant<|im_sep|>"
    );
    assert_eq!(
        phi4.render_via_md_tmpl(&multi, &[], true)
            .expect("md_tmpl phi4"),
        p4_multi
    );

    // 5. Kimi
    let kimi = ChatTemplate::for_model_type("kimi_k2").expect("resolve kimi_k2");
    assert_eq!(kimi.style, ChatTemplateStyle::Kimi);
    assert_eq!(kimi.style.turn_close_marker(), "<|im_end|>");
    let kimi_multi = kimi.render(&multi, true).expect("render kimi multi");
    assert_eq!(
        kimi_multi,
        "<|im_system|>system<|im_middle|>You are concise.<|im_end|><|im_user|>user<|im_middle|>Hi<|im_end|><|im_assistant|>assistant<|im_middle|>Hello!<|im_end|><|im_user|>user<|im_middle|>2+2?<|im_end|><|im_assistant|>assistant<|im_middle|>"
    );
    assert_eq!(
        kimi.render_via_md_tmpl(&multi, &[], true)
            .expect("md_tmpl kimi"),
        kimi_multi
    );

    // Verify Gemma 4 remains distinct with `<|turn>...<turn|>` syntax
    let gemma4 = ChatTemplate::for_model_type("gemma4").expect("resolve gemma4");
    assert_eq!(gemma4.style, ChatTemplateStyle::Gemma4);
    assert_eq!(gemma4.style.turn_close_marker(), "<turn|>");
    let g4_single = gemma4
        .with_thinking(ThinkingOption::Off)
        .render(&[u1], true)
        .expect("render gemma4");
    assert_eq!(g4_single, "<bos><|turn>user\nHi<turn|>\n<|turn>model\n");
}

#[test]
fn test_l190b_chat_template_autodetection_from_jinja_and_model_type_no_misrouting() {
    // Model-type routing checks
    let model_type_cases = [
        ("gemma", ChatTemplateStyle::Gemma2),
        ("gemma2", ChatTemplateStyle::Gemma2),
        ("gemma3", ChatTemplateStyle::Gemma2),
        ("gemma3_text", ChatTemplateStyle::Gemma2),
        ("gemma3n", ChatTemplateStyle::Gemma2),
        ("gemma4", ChatTemplateStyle::Gemma4),
        ("gemma4_text", ChatTemplateStyle::Gemma4),
        ("gemma4_unified", ChatTemplateStyle::Gemma4),
        ("glm4", ChatTemplateStyle::Glm4),
        ("glm-4", ChatTemplateStyle::Glm4),
        ("glm4_moe", ChatTemplateStyle::Glm4),
        ("glm5", ChatTemplateStyle::Glm4),
        ("glm-5", ChatTemplateStyle::Glm4),
        ("chatglm", ChatTemplateStyle::Glm4),
        ("phi3", ChatTemplateStyle::Phi3),
        ("phi-3", ChatTemplateStyle::Phi3),
        ("phimoe", ChatTemplateStyle::Phi3),
        ("phi4", ChatTemplateStyle::Phi4),
        ("phi-4", ChatTemplateStyle::Phi4),
        ("kimi", ChatTemplateStyle::Kimi),
        ("kimi_k2", ChatTemplateStyle::Kimi),
        ("kimi-k3", ChatTemplateStyle::Kimi),
        ("kimi_linear", ChatTemplateStyle::Kimi),
        ("moonshot", ChatTemplateStyle::Kimi),
        ("qwen3_5", ChatTemplateStyle::ChatMl),
        ("deepseek_v3", ChatTemplateStyle::DeepSeek3),
        ("mistral", ChatTemplateStyle::Ministral),
        ("harmony", ChatTemplateStyle::Harmony),
        ("bailing_moe_v3", ChatTemplateStyle::Bailing),
    ];
    for (mt, expected) in model_type_cases {
        let resolved = ChatTemplateStyle::resolve(&CheckpointTemplateSource::from_model_type(mt))
            .unwrap_or_else(|e| panic!("model_type '{mt}' failed to resolve: {e}"));
        assert_eq!(
            resolved, expected,
            "model_type '{mt}' misrouted to {resolved:?} instead of {expected:?}"
        );
    }

    // Jinja auto-detection from tokenizer_config.json (adversarial checks: Phi4 vs ChatML,
    // Gemma2/3 vs Gemma4, GLM4 vs Phi3, Kimi vs ChatML)
    let jinja_cases = [
        (
            "gemma3_jinja",
            r"{% for message in messages %}<start_of_turn>{{ message['role'] }}\n{{ message['content'] }}<end_of_turn>\n{% endfor %}<start_of_turn>model\n",
            ChatTemplateStyle::Gemma2,
        ),
        (
            "gemma4_jinja",
            r"{% for message in messages %}<|turn>{{ message['role'] }}\n{{ message['content'] }}<turn|>\n{% endfor %}<|turn>model\n",
            ChatTemplateStyle::Gemma4,
        ),
        (
            "glm4_jinja",
            r"[gMASK]<sop>{% for message in messages %}<|{{ message['role'] }}|>\n{{ message['content'] }}{% endfor %}<|assistant|>\n",
            ChatTemplateStyle::Glm4,
        ),
        (
            "phi3_jinja",
            r"{% for message in messages %}{% if message['role'] == 'user' %}<|user|>\n{{ message['content'] }}<|end|>\n{% endif %}{% endfor %}<|assistant|>\n",
            ChatTemplateStyle::Phi3,
        ),
        (
            "phi4_jinja",
            r"{% for message in messages %}<|im_start|>{{ message['role'] }}<|im_sep|>{{ message['content'] }}<|im_end|>{% endfor %}<|im_start|>assistant<|im_sep|>",
            ChatTemplateStyle::Phi4,
        ),
        (
            "kimi_jinja",
            r"{% for message in messages %}<|im_user|>{{ message['role'] }}<|im_middle|>{{ message['content'] }}<|im_end|>{% endfor %}<|im_assistant|>assistant<|im_middle|>",
            ChatTemplateStyle::Kimi,
        ),
        (
            "chatml_jinja",
            r"{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
            ChatTemplateStyle::ChatMl,
        ),
    ];

    for (label, jinja, expected) in jinja_cases {
        let dir = tempdir().expect("tempdir");
        let tok_cfg = serde_json::json!({ "chat_template": jinja });
        fs::write(
            dir.path().join("tokenizer_config.json"),
            tok_cfg.to_string(),
        )
        .expect("write tokenizer_config.json");
        // Deliberately pass a misleading model_type to prove tokenizer_config.json wins!
        let src = CheckpointTemplateSource::from_model_dir(dir.path()).with_model_type("qwen2");
        let resolved = ChatTemplate::resolve(&src)
            .unwrap_or_else(|e| panic!("{label}: failed resolving tokenizer_config.json: {e}"));
        assert_eq!(
            resolved.style, expected,
            "{label}: tokenizer_config.json misrouted to {:?} instead of {expected:?}",
            resolved.style
        );
    }

    // Config.json architectures fallback checks (no tokenizer_config.json present)
    for (arch_name, expected) in [
        ("Gemma3ForConditionalGeneration", ChatTemplateStyle::Gemma2),
        ("Gemma4ForConditionalGeneration", ChatTemplateStyle::Gemma4),
        ("Glm4MoeForCausalLM", ChatTemplateStyle::Glm4),
        ("Phi3ForCausalLM", ChatTemplateStyle::Phi3),
        ("Phi4ForCausalLM", ChatTemplateStyle::Phi4),
        ("KimiK2ForCausalLM", ChatTemplateStyle::Kimi),
    ] {
        let dir = tempdir().expect("tempdir");
        let cfg = serde_json::json!({ "architectures": [arch_name] });
        fs::write(dir.path().join("config.json"), cfg.to_string()).expect("write config.json");
        let resolved = ChatTemplate::for_model_dir(dir.path())
            .unwrap_or_else(|e| panic!("config.json arch '{arch_name}' failed: {e}"));
        assert_eq!(resolved.style, expected, "arch '{arch_name}' misrouted");
    }
}
