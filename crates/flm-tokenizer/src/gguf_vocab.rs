//! Streaming bounded GGUF v2/v3 header-only tokenizer metadata reader (`L190.B`).
//!
//! Reads strictly the 24-byte GGUF header and `kv_count` metadata key-value pairs via
//! [`std::io::Read`], stopping immediately before tensor descriptors and multi-gigabyte
//! tensor weight payloads. Requires zero `unsafe` code and is `wasm32-unknown-unknown` clean.

#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::{LazyLock, Mutex},
    time::SystemTime,
};
use std::{
    io::{Cursor, Read},
    path::Path,
    sync::Arc,
};

use flm_common::{Error, Result};

use crate::{
    BpeTokenizer, RwkvTrieTokenizer, Tokenizer, UnigramTokenizer, WordPieceTokenizer,
    bpe_constants::MAX_TOKENIZER_VOCAB_SIZE,
};

/// GGUF magic header bytes (`"GGUF"`).
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Minimum supported GGUF format version.
pub const GGUF_MIN_VERSION: u32 = 2;
/// Maximum supported GGUF format version.
pub const GGUF_MAX_VERSION: u32 = 3;
/// Upper bound on total GGUF metadata header bytes read before rejecting untrusted input (128 MiB).
pub const MAX_GGUF_HEADER_BYTES: u64 = 128 * 1024 * 1024;
/// Upper bound on any single GGUF metadata string length (32 MiB).
pub const MAX_GGUF_STRING_BYTES: usize = 32 * 1024 * 1024;
/// Maximum nesting depth allowed for GGUF array-of-array metadata entries.
const MAX_GGUF_ARRAY_DEPTH: usize = 4;
/// Buffered reader capacity for streaming GGUF files from disk (16 KiB).
#[cfg(not(target_arch = "wasm32"))]
const FILE_STREAM_BUF_CAPACITY: usize = 16 * 1024;
/// Stack buffer size used to skip unrequested metadata payloads without heap allocation.
const SKIP_CHUNK_BYTES: usize = 4096;
/// Stack buffer size expressed as `u64`.
const SKIP_CHUNK_BYTES_U64: u64 = 4096;
/// Pre-allocation cap for dynamically growing metadata arrays.
const ARRAY_PREALLOC_CAP: usize = 4096;

/// GGUF metadata scalar/composite value type discriminants.
const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

/// GGML token type: regular vocabulary token.
pub const GGUF_TOKEN_TYPE_NORMAL: i32 = 1;
/// GGML token type: unknown token.
pub const GGUF_TOKEN_TYPE_UNKNOWN: i32 = 2;
/// GGML token type: control / special token.
pub const GGUF_TOKEN_TYPE_CONTROL: i32 = 3;
/// GGML token type: user-defined added token.
pub const GGUF_TOKEN_TYPE_USER_DEFINED: i32 = 4;
/// GGML token type: unused placeholder slot.
pub const GGUF_TOKEN_TYPE_UNUSED: i32 = 5;
/// GGML token type: raw byte fallback token (`<0xNN>`).
pub const GGUF_TOKEN_TYPE_BYTE: i32 = 6;

/// Canonical GGUF metadata keys extracted for tokenizer initialization.
const KEY_GENERAL_ARCH: &str = "general.architecture";
const KEY_TOKENIZER_MODEL: &str = "tokenizer.ggml.model";
const KEY_TOKENIZER_PRE: &str = "tokenizer.ggml.pre";
const KEY_TOKENIZER_TOKENS: &str = "tokenizer.ggml.tokens";
const KEY_TOKENIZER_MERGES: &str = "tokenizer.ggml.merges";
const KEY_TOKENIZER_SCORES: &str = "tokenizer.ggml.scores";
const KEY_TOKENIZER_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
const KEY_BOS_TOKEN_ID: &str = "tokenizer.ggml.bos_token_id";
const KEY_EOS_TOKEN_ID: &str = "tokenizer.ggml.eos_token_id";
const KEY_EOT_TOKEN_ID: &str = "tokenizer.ggml.eot_token_id";
const KEY_EOG_TOKEN_ID: &str = "tokenizer.ggml.eog_token_id";
const KEY_UNK_TOKEN_ID: &str = "tokenizer.ggml.unknown_token_id";
const KEY_PAD_TOKEN_ID: &str = "tokenizer.ggml.padding_token_id";
const KEY_CLS_TOKEN_ID: &str = "tokenizer.ggml.cls_token_id";
const KEY_SEP_TOKEN_ID: &str = "tokenizer.ggml.sep_token_id";
const KEY_SEP_TOKEN_ID_TYPO: &str = "tokenizer.ggml.seperator_token_id";
const KEY_SEP_TOKEN_ID_ALT: &str = "tokenizer.ggml.separator_token_id";
const KEY_ADD_BOS_TOKEN: &str = "tokenizer.ggml.add_bos_token";
const KEY_ADD_EOS_TOKEN: &str = "tokenizer.ggml.add_eos_token";
const KEY_ADD_SPACE_PREFIX: &str = "tokenizer.ggml.add_space_prefix";
const KEY_CHAT_TEMPLATE: &str = "tokenizer.chat_template";

/// Recognized GGUF `tokenizer.ggml.model` identifiers.
pub const GGUF_MODEL_GPT2: &str = "gpt2";
/// Alternate BPE model tag in GGUF headers.
pub const GGUF_MODEL_BPE: &str = "bpe";
/// `SentencePiece` / Llama Unigram model tag in GGUF headers.
pub const GGUF_MODEL_LLAMA: &str = "llama";
/// Gemma Unigram model tag in GGUF headers.
pub const GGUF_MODEL_GEMMA: &str = "gemma";
/// Gemma 2 Unigram model tag in GGUF headers.
pub const GGUF_MODEL_GEMMA2: &str = "gemma2";
/// Gemma 3 Unigram model tag in GGUF headers.
pub const GGUF_MODEL_GEMMA3: &str = "gemma3";
/// Gemma 4 Unigram model tag in GGUF headers.
pub const GGUF_MODEL_GEMMA4: &str = "gemma4";
/// `SentencePiece` short tag.
pub const GGUF_MODEL_SPM: &str = "spm";
/// `SentencePiece` full tag.
pub const GGUF_MODEL_SENTENCEPIECE: &str = "sentencepiece";
/// Unigram tag.
pub const GGUF_MODEL_UNIGRAM: &str = "unigram";
/// BERT `WordPiece` model tag.
pub const GGUF_MODEL_BERT: &str = "bert";
/// `WordPiece` alternate tag.
pub const GGUF_MODEL_WORDPIECE: &str = "wordpiece";
/// RWKV World trie model tag.
pub const GGUF_MODEL_RWKV: &str = "rwkv";

/// Maximum entries retained in the process-wide GGUF chat-template/architecture header cache.
#[cfg(not(target_arch = "wasm32"))]
const MAX_GGUF_HEADER_CACHE_ENTRIES: usize = 64;

/// Lightweight GGUF header metadata containing only `tokenizer.chat_template` and
/// `general.architecture`, skipping all array KVs (such as 300K–550K vocabulary tokens/merges).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufChatTemplateAndArch {
    /// `tokenizer.chat_template` string, if declared in the GGUF header.
    pub chat_template: Option<String>,
    /// `general.architecture` string, if declared in the GGUF header.
    pub architecture: Option<String>,
    /// Exact number of header + metadata KV bytes consumed from the source stream.
    pub header_bytes_read: u64,
}

#[derive(Debug, Clone, Copy)]
struct GgufHeaderCounts {
    tensor_count: u64,
    kv_count: usize,
}

/// Strongly-typed tokenizer metadata extracted from a GGUF header without reading tensor weights.
#[derive(Debug, Clone, Default)]
pub struct GgufTokenizerMetadata {
    /// `tokenizer.ggml.model` (e.g. `"gpt2"`, `"llama"`, `"gemma4"`, `"bert"`, `"rwkv"`).
    pub model: Option<String>,
    /// `tokenizer.ggml.pre` pre-tokenizer architecture tag (e.g. `"qwen2"`, `"llama3"`, `"gemma4"`).
    pub pre: Option<String>,
    /// `general.architecture` model family tag used as a fallback hint when `pre` is omitted.
    pub architecture: Option<String>,
    /// `tokenizer.ggml.tokens` vocabulary piece table.
    pub tokens: Option<Vec<String>>,
    /// `tokenizer.ggml.merges` BPE merge rules (`"left right"`).
    pub merges: Option<Vec<String>>,
    /// `tokenizer.ggml.scores` Unigram log-probability scores.
    pub scores: Option<Vec<f32>>,
    /// `tokenizer.ggml.token_type` per-token GGML type flags.
    pub token_types: Option<Vec<i32>>,
    /// `tokenizer.ggml.bos_token_id`.
    pub bos_token_id: Option<u32>,
    /// `tokenizer.ggml.eos_token_id`.
    pub eos_token_id: Option<u32>,
    /// `tokenizer.ggml.eot_token_id` (end-of-turn token).
    pub eot_token_id: Option<u32>,
    /// `tokenizer.ggml.eog_token_id` (end-of-generation token).
    pub eog_token_id: Option<u32>,
    /// `tokenizer.ggml.unknown_token_id`.
    pub unk_token_id: Option<u32>,
    /// `tokenizer.ggml.padding_token_id`.
    pub pad_token_id: Option<u32>,
    /// `tokenizer.ggml.cls_token_id`.
    pub cls_token_id: Option<u32>,
    /// `tokenizer.ggml.sep_token_id` / `tokenizer.ggml.separator_token_id`.
    pub sep_token_id: Option<u32>,
    /// `tokenizer.ggml.add_bos_token`.
    pub add_bos_token: Option<bool>,
    /// `tokenizer.ggml.add_eos_token`.
    pub add_eos_token: Option<bool>,
    /// `tokenizer.ggml.add_space_prefix`.
    pub add_space_prefix: Option<bool>,
    /// `tokenizer.chat_template`.
    pub chat_template: Option<String>,
    /// Number of tensors declared in the GGUF header (tensor payloads are not read).
    pub tensor_count: u64,
    /// Exact number of header + metadata KV bytes consumed from the source stream.
    pub header_bytes_read: u64,
}

impl GgufTokenizerMetadata {
    /// Returns `true` if `model` identifies a byte-level BPE (`"gpt2"` / `"bpe"`) tokenizer.
    #[must_use]
    pub const fn is_bpe_model(model: &str) -> bool {
        model.eq_ignore_ascii_case(GGUF_MODEL_GPT2) || model.eq_ignore_ascii_case(GGUF_MODEL_BPE)
    }

    /// Returns `true` if `model` identifies a Unigram / `SentencePiece` / Gemma tokenizer.
    #[must_use]
    pub const fn is_unigram_model(model: &str) -> bool {
        model.eq_ignore_ascii_case(GGUF_MODEL_LLAMA)
            || model.eq_ignore_ascii_case(GGUF_MODEL_GEMMA)
            || model.eq_ignore_ascii_case(GGUF_MODEL_GEMMA2)
            || model.eq_ignore_ascii_case(GGUF_MODEL_GEMMA3)
            || model.eq_ignore_ascii_case(GGUF_MODEL_GEMMA4)
            || model.eq_ignore_ascii_case(GGUF_MODEL_SPM)
            || model.eq_ignore_ascii_case(GGUF_MODEL_SENTENCEPIECE)
            || model.eq_ignore_ascii_case(GGUF_MODEL_UNIGRAM)
    }

    /// Returns `true` if `model` identifies a BERT `WordPiece` tokenizer.
    #[must_use]
    pub const fn is_wordpiece_model(model: &str) -> bool {
        model.eq_ignore_ascii_case(GGUF_MODEL_BERT)
            || model.eq_ignore_ascii_case(GGUF_MODEL_WORDPIECE)
    }

    /// Returns `true` if `model` identifies an RWKV trie tokenizer.
    #[must_use]
    pub const fn is_rwkv_model(model: &str) -> bool {
        model.eq_ignore_ascii_case(GGUF_MODEL_RWKV)
    }

    /// Returns `true` if metadata indicates a Gemma family (`gemma`, `gemma2`, `gemma3`, `gemma4`) tokenizer.
    #[must_use]
    pub fn is_gemma_family(&self) -> bool {
        self.model.as_deref().is_some_and(|m| {
            m.eq_ignore_ascii_case(GGUF_MODEL_GEMMA)
                || m.eq_ignore_ascii_case(GGUF_MODEL_GEMMA2)
                || m.eq_ignore_ascii_case(GGUF_MODEL_GEMMA3)
                || m.eq_ignore_ascii_case(GGUF_MODEL_GEMMA4)
        }) || self
            .pre
            .as_deref()
            .is_some_and(|p| p.trim().to_ascii_lowercase().starts_with(GGUF_MODEL_GEMMA))
            || self
                .architecture
                .as_deref()
                .is_some_and(|a| a.trim().to_ascii_lowercase().starts_with(GGUF_MODEL_GEMMA))
    }
}

struct BoundedCountingReader<R> {
    inner: R,
    bytes_read: u64,
    max_bytes: u64,
}

impl<R: Read> BoundedCountingReader<R> {
    const fn new(inner: R, max_bytes: u64) -> Self {
        Self {
            inner,
            bytes_read: 0,
            max_bytes,
        }
    }

    fn charge(&mut self, n: u64) -> Result<()> {
        let next = self
            .bytes_read
            .checked_add(n)
            .ok_or_else(|| Error::Config("GGUF header byte counter overflow".to_owned()))?;
        if next > self.max_bytes {
            return Err(Error::Config(format!(
                "GGUF metadata header exceeds maximum allowed size ({} bytes)",
                self.max_bytes
            )));
        }
        self.bytes_read = next;
        Ok(())
    }

    fn read_exact_bytes(&mut self, buf: &mut [u8]) -> Result<()> {
        let len_u64 = u64::try_from(buf.len())
            .map_err(|e| Error::Config(format!("GGUF read length conversion failed: {e}")))?;
        self.charge(len_u64)?;
        self.inner
            .read_exact(buf)
            .map_err(|e| Error::Config(format!("GGUF unexpected EOF or read error: {e}")))
    }

    fn skip_exact(&mut self, mut remaining: u64) -> Result<()> {
        self.charge(remaining)?;
        let mut scratch = [0u8; SKIP_CHUNK_BYTES];
        while remaining > 0 {
            let chunk_len = usize::try_from(remaining.min(SKIP_CHUNK_BYTES_U64))
                .map_err(|e| Error::Config(format!("GGUF skip chunk conversion failed: {e}")))?;
            let slice = scratch
                .get_mut(..chunk_len)
                .ok_or_else(|| Error::Config("GGUF skip scratch slice out of bounds".to_owned()))?;
            self.inner
                .read_exact(slice)
                .map_err(|e| Error::Config(format!("GGUF unexpected EOF skipping payload: {e}")))?;
            remaining -= u64::try_from(chunk_len)
                .map_err(|e| Error::Config(format!("GGUF skip decrement failed: {e}")))?;
        }
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.read_exact_bytes(&mut buf)?;
        Ok(buf[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let mut buf = [0u8; 4];
        self.read_exact_bytes(&mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_exact_bytes(&mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).map_err(|e| {
            Error::Config(format!("GGUF string length {len_u64} exceeds usize: {e}"))
        })?;
        if len > MAX_GGUF_STRING_BYTES {
            return Err(Error::Config(format!(
                "GGUF string length {len} exceeds maximum {MAX_GGUF_STRING_BYTES}"
            )));
        }
        let mut buf = vec![0u8; len];
        self.read_exact_bytes(&mut buf)?;
        String::from_utf8(buf).map_err(|e| Error::Config(format!("GGUF invalid UTF-8 string: {e}")))
    }

    fn skip_string(&mut self) -> Result<()> {
        let len_u64 = self.read_u64()?;
        let max_u64 = u64::try_from(MAX_GGUF_STRING_BYTES)
            .map_err(|e| Error::Config(format!("MAX_GGUF_STRING_BYTES conversion failed: {e}")))?;
        if len_u64 > max_u64 {
            return Err(Error::Config(format!(
                "GGUF skipped string length {len_u64} exceeds maximum {MAX_GGUF_STRING_BYTES}"
            )));
        }
        self.skip_exact(len_u64)
    }

    fn skip_value(&mut self, val_type: u32, depth: usize) -> Result<()> {
        match val_type {
            GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => self.skip_exact(1),
            GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => self.skip_exact(2),
            GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => self.skip_exact(4),
            GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => self.skip_exact(8),
            GGUF_TYPE_STRING => self.skip_string(),
            GGUF_TYPE_ARRAY => {
                if depth >= MAX_GGUF_ARRAY_DEPTH {
                    return Err(Error::Config(format!(
                        "GGUF nested array depth exceeded maximum {MAX_GGUF_ARRAY_DEPTH}"
                    )));
                }
                let elem_type = self.read_u32()?;
                let len_u64 = self.read_u64()?;
                let max_u64 = u64::try_from(MAX_TOKENIZER_VOCAB_SIZE)
                    .map_err(|e| Error::Config(e.to_string()))?;
                if len_u64 > max_u64 {
                    return Err(Error::Config(format!(
                        "GGUF array length {len_u64} exceeds maximum {MAX_TOKENIZER_VOCAB_SIZE}"
                    )));
                }
                if let Some(elem_size) = scalar_type_size_u64(elem_type) {
                    let total = len_u64.checked_mul(elem_size).ok_or_else(|| {
                        Error::Config("GGUF array byte length overflow".to_owned())
                    })?;
                    self.skip_exact(total)
                } else {
                    let count = usize::try_from(len_u64)
                        .map_err(|e| Error::Config(format!("GGUF array count overflow: {e}")))?;
                    for _ in 0..count {
                        self.skip_value(elem_type, depth + 1)?;
                    }
                    Ok(())
                }
            }
            other => Err(Error::Config(format!(
                "Unsupported GGUF metadata value type: {other}"
            ))),
        }
    }
}

const fn scalar_type_size_u64(val_type: u32) -> Option<u64> {
    match val_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn assign_token_id_key(meta: &mut GgufTokenizerMetadata, key: &str, val: u32) {
    match key {
        KEY_BOS_TOKEN_ID => meta.bos_token_id = Some(val),
        KEY_EOS_TOKEN_ID => meta.eos_token_id = Some(val),
        KEY_EOT_TOKEN_ID => meta.eot_token_id = Some(val),
        KEY_EOG_TOKEN_ID => meta.eog_token_id = Some(val),
        KEY_UNK_TOKEN_ID => meta.unk_token_id = Some(val),
        KEY_PAD_TOKEN_ID => meta.pad_token_id = Some(val),
        KEY_CLS_TOKEN_ID => meta.cls_token_id = Some(val),
        KEY_SEP_TOKEN_ID | KEY_SEP_TOKEN_ID_TYPO | KEY_SEP_TOKEN_ID_ALT => {
            meta.sep_token_id = Some(val);
        }
        _ => {}
    }
}

fn parse_array_kv<R: Read>(
    reader: &mut BoundedCountingReader<R>,
    key: &str,
    meta: &mut GgufTokenizerMetadata,
) -> Result<()> {
    let elem_type = reader.read_u32()?;
    let len_u64 = reader.read_u64()?;
    let len = usize::try_from(len_u64)
        .map_err(|e| Error::Config(format!("GGUF array length for '{key}' exceeds usize: {e}")))?;
    if len > MAX_TOKENIZER_VOCAB_SIZE {
        return Err(Error::Config(format!(
            "GGUF array length {len} for '{key}' exceeds maximum {MAX_TOKENIZER_VOCAB_SIZE}"
        )));
    }
    let prealloc = len.min(ARRAY_PREALLOC_CAP);
    match (key, elem_type) {
        (KEY_TOKENIZER_TOKENS, GGUF_TYPE_STRING) => {
            let mut list = Vec::with_capacity(prealloc);
            for _ in 0..len {
                list.push(reader.read_string()?);
            }
            meta.tokens = Some(list);
            Ok(())
        }
        (KEY_TOKENIZER_MERGES, GGUF_TYPE_STRING) => {
            let mut list = Vec::with_capacity(prealloc);
            for _ in 0..len {
                list.push(reader.read_string()?);
            }
            meta.merges = Some(list);
            Ok(())
        }
        (KEY_TOKENIZER_SCORES, GGUF_TYPE_FLOAT32) => {
            let mut list = Vec::with_capacity(prealloc);
            for _ in 0..len {
                list.push(f32::from_bits(reader.read_u32()?));
            }
            meta.scores = Some(list);
            Ok(())
        }
        (KEY_TOKENIZER_TOKEN_TYPE, GGUF_TYPE_INT32 | GGUF_TYPE_UINT32) => {
            let mut list = Vec::with_capacity(prealloc);
            for _ in 0..len {
                let raw = reader.read_u32()?;
                list.push(i32::from_le_bytes(raw.to_le_bytes()));
            }
            meta.token_types = Some(list);
            Ok(())
        }
        _ => {
            if let Some(elem_size) = scalar_type_size_u64(elem_type) {
                let total = len_u64
                    .checked_mul(elem_size)
                    .ok_or_else(|| Error::Config("GGUF array byte length overflow".to_owned()))?;
                reader.skip_exact(total)
            } else {
                for _ in 0..len {
                    reader.skip_value(elem_type, 1)?;
                }
                Ok(())
            }
        }
    }
}

fn read_gguf_header_counts<R: Read>(
    reader: &mut BoundedCountingReader<R>,
) -> Result<GgufHeaderCounts> {
    let mut magic = [0u8; 4];
    reader.read_exact_bytes(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(Error::Config("Invalid GGUF magic bytes".to_owned()));
    }
    let version = reader.read_u32()?;
    if !(GGUF_MIN_VERSION..=GGUF_MAX_VERSION).contains(&version) {
        return Err(Error::Config(format!(
            "Unsupported GGUF version {version} (expected {GGUF_MIN_VERSION} or {GGUF_MAX_VERSION})"
        )));
    }
    let tensor_count = reader.read_u64()?;
    let kv_count = usize::try_from(reader.read_u64()?)
        .map_err(|e| Error::Config(format!("GGUF kv_count exceeds usize: {e}")))?;
    if kv_count > MAX_TOKENIZER_VOCAB_SIZE {
        return Err(Error::Config(format!(
            "GGUF kv_count {kv_count} exceeds maximum {MAX_TOKENIZER_VOCAB_SIZE}"
        )));
    }
    Ok(GgufHeaderCounts {
        tensor_count,
        kv_count,
    })
}

/// Stream ONLY `tokenizer.chat_template` and `general.architecture` from a GGUF header without
/// allocating array KVs (such as 300K–550K vocabulary `tokens` / `merges` strings).
///
/// Stops reading immediately after the final metadata KV entry; tensor descriptors and tensor
/// payload bytes are never touched.
///
/// # Errors
/// Returns [`Error::Config`] if the GGUF magic/version is invalid, the header exceeds
/// [`MAX_GGUF_HEADER_BYTES`], or any metadata entry is malformed or truncated.
pub fn read_gguf_chat_template_and_arch_from_reader<R: Read>(
    inner: R,
) -> Result<GgufChatTemplateAndArch> {
    let mut reader = BoundedCountingReader::new(inner, MAX_GGUF_HEADER_BYTES);
    let counts = read_gguf_header_counts(&mut reader)?;
    let mut out = GgufChatTemplateAndArch::default();
    for _ in 0..counts.kv_count {
        let key = reader.read_string()?;
        let val_type = reader.read_u32()?;
        if val_type == GGUF_TYPE_STRING {
            match key.as_str() {
                KEY_GENERAL_ARCH => out.architecture = Some(reader.read_string()?),
                KEY_CHAT_TEMPLATE => out.chat_template = Some(reader.read_string()?),
                _ => reader.skip_string()?,
            }
        } else {
            reader.skip_value(val_type, 0)?;
        }
    }
    out.header_bytes_read = reader.bytes_read;
    Ok(out)
}

/// Parse only `tokenizer.chat_template` and `general.architecture` from in-memory GGUF bytes,
/// skipping all `GGUF_TYPE_ARRAY` KVs without allocating vocabulary string tables.
///
/// # Errors
/// Returns [`Error::Config`] if the GGUF header or metadata is invalid.
pub fn read_gguf_chat_template_and_arch_from_bytes(
    bytes: &[u8],
) -> Result<GgufChatTemplateAndArch> {
    read_gguf_chat_template_and_arch_from_reader(Cursor::new(bytes))
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct GgufHeaderCacheKey {
    path: PathBuf,
    modified: SystemTime,
    len: u64,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Default)]
struct BoundedGgufHeaderCache {
    entries: HashMap<GgufHeaderCacheKey, GgufChatTemplateAndArch>,
    order: VecDeque<GgufHeaderCacheKey>,
}

#[cfg(not(target_arch = "wasm32"))]
impl BoundedGgufHeaderCache {
    fn get(&self, key: &GgufHeaderCacheKey) -> Option<&GgufChatTemplateAndArch> {
        self.entries.get(key)
    }

    fn insert(&mut self, key: GgufHeaderCacheKey, value: GgufChatTemplateAndArch) {
        if let Some(slot) = self.entries.get_mut(&key) {
            *slot = value;
            return;
        }
        while self.entries.len() >= MAX_GGUF_HEADER_CACHE_ENTRIES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            let removed = self.entries.remove(&oldest);
            debug_assert!(removed.is_some());
        }
        self.order.push_back(key.clone());
        let prev = self.entries.insert(key, value);
        debug_assert!(prev.is_none());
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }
}

#[cfg(not(target_arch = "wasm32"))]
static GGUF_CHAT_TEMPLATE_CACHE: LazyLock<Mutex<BoundedGgufHeaderCache>> =
    LazyLock::new(|| Mutex::new(BoundedGgufHeaderCache::default()));

/// Clears the bounded in-memory cache used by [`read_gguf_chat_template_and_arch`].
#[cfg(not(target_arch = "wasm32"))]
pub fn clear_gguf_chat_template_cache() {
    let mut cache = GGUF_CHAT_TEMPLATE_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.clear();
    drop(cache);
}

/// Clears the bounded in-memory cache used by [`read_gguf_chat_template_and_arch`] (no-op on `wasm32`).
#[cfg(target_arch = "wasm32")]
pub const fn clear_gguf_chat_template_cache() {}

/// Stream only `tokenizer.chat_template` and `general.architecture` from a `.gguf` file on disk.
///
/// Skips all array KVs without allocating vocabulary strings and caches results by
/// `(path, mtime, len)` in a bounded in-memory cache.
///
/// # Errors
/// Returns [`Error::Config`] if the file cannot be inspected or opened, or its GGUF header is invalid.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_gguf_chat_template_and_arch(path: &Path) -> Result<GgufChatTemplateAndArch> {
    let fs_meta = std::fs::metadata(path).map_err(|err| {
        Error::Config(format!(
            "Failed to inspect GGUF file {}: {err}",
            path.display()
        ))
    })?;
    let cache_key = match fs_meta.modified() {
        Ok(modified) => Some(GgufHeaderCacheKey {
            path: path.to_path_buf(),
            modified,
            len: fs_meta.len(),
        }),
        Err(err) => {
            tracing::debug!(
                path = %path.display(),
                error = %err,
                "GGUF mtime unavailable; bypassing bounded header cache"
            );
            None
        }
    };
    if let Some(ref key) = cache_key {
        let cached = {
            let cache = GGUF_CHAT_TEMPLATE_CACHE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cache.get(key).cloned()
        };
        if let Some(hit) = cached {
            return Ok(hit);
        }
    }
    let file = std::fs::File::open(path).map_err(|err| {
        Error::Config(format!(
            "Failed to open GGUF file {}: {err}",
            path.display()
        ))
    })?;
    let reader = std::io::BufReader::with_capacity(FILE_STREAM_BUF_CAPACITY, file);
    let parsed = read_gguf_chat_template_and_arch_from_reader(reader)?;
    if let Some(key) = cache_key {
        let mut cache = GGUF_CHAT_TEMPLATE_CACHE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.insert(key, parsed.clone());
        drop(cache);
    }
    Ok(parsed)
}

/// Filesystem GGUF reading is unsupported on `wasm32-unknown-unknown`; use
/// [`read_gguf_chat_template_and_arch_from_bytes`] or [`read_gguf_chat_template_and_arch_from_reader`].
///
/// # Errors
/// Always returns [`Error::Config`] on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn read_gguf_chat_template_and_arch(path: &Path) -> Result<GgufChatTemplateAndArch> {
    Err(Error::Config(format!(
        "Reading GGUF file '{}' from filesystem is unsupported on wasm32; use read_gguf_chat_template_and_arch_from_bytes",
        path.display()
    )))
}

/// Stream ONLY the GGUF header and metadata KV section from any [`std::io::Read`] source.
///
/// Stops reading immediately after the final metadata KV entry; tensor descriptors and tensor
/// payload bytes are never touched.
///
/// # Errors
/// Returns [`Error::Config`] if the GGUF magic/version is invalid, the header exceeds
/// [`MAX_GGUF_HEADER_BYTES`], or any metadata entry is malformed or truncated.
pub fn read_gguf_tokenizer_metadata_from_reader<R: Read>(
    inner: R,
) -> Result<GgufTokenizerMetadata> {
    let mut reader = BoundedCountingReader::new(inner, MAX_GGUF_HEADER_BYTES);
    let counts = read_gguf_header_counts(&mut reader)?;

    let mut meta = GgufTokenizerMetadata {
        tensor_count: counts.tensor_count,
        ..GgufTokenizerMetadata::default()
    };
    for _ in 0..counts.kv_count {
        let key = reader.read_string()?;
        let val_type = reader.read_u32()?;
        match val_type {
            GGUF_TYPE_UINT32 => {
                let val = reader.read_u32()?;
                assign_token_id_key(&mut meta, &key, val);
            }
            GGUF_TYPE_INT32 => {
                let raw = reader.read_u32()?;
                let signed = i32::from_le_bytes(raw.to_le_bytes());
                match u32::try_from(signed) {
                    Ok(val) => assign_token_id_key(&mut meta, &key, val),
                    Err(err) => {
                        tracing::trace!(key, signed, error = %err, "ignoring negative GGUF int32 metadata value for token id");
                    }
                }
            }
            GGUF_TYPE_BOOL => {
                let flag = reader.read_u8()? != 0;
                match key.as_str() {
                    KEY_ADD_BOS_TOKEN => meta.add_bos_token = Some(flag),
                    KEY_ADD_EOS_TOKEN => meta.add_eos_token = Some(flag),
                    KEY_ADD_SPACE_PREFIX => meta.add_space_prefix = Some(flag),
                    _ => {}
                }
            }
            GGUF_TYPE_STRING => match key.as_str() {
                KEY_TOKENIZER_MODEL => meta.model = Some(reader.read_string()?),
                KEY_TOKENIZER_PRE => meta.pre = Some(reader.read_string()?),
                KEY_GENERAL_ARCH => meta.architecture = Some(reader.read_string()?),
                KEY_CHAT_TEMPLATE => meta.chat_template = Some(reader.read_string()?),
                _ => reader.skip_string()?,
            },
            GGUF_TYPE_ARRAY => parse_array_kv(&mut reader, &key, &mut meta)?,
            other => reader.skip_value(other, 0)?,
        }
    }

    meta.header_bytes_read = reader.bytes_read;
    Ok(meta)
}

/// Parse GGUF tokenizer metadata from an in-memory byte slice without copying tensor payloads.
///
/// # Errors
/// Returns [`Error::Config`] if the GGUF header or metadata is invalid.
pub fn read_gguf_tokenizer_metadata_from_bytes(bytes: &[u8]) -> Result<GgufTokenizerMetadata> {
    read_gguf_tokenizer_metadata_from_reader(Cursor::new(bytes))
}

/// Stream GGUF tokenizer metadata from a `.gguf` file on disk using bounded header-only reads
/// (never reading tensor payload bytes into RAM).
///
/// # Errors
/// Returns [`Error::Config`] if the file cannot be opened or its GGUF header is invalid.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_gguf_tokenizer_metadata_from_file(path: &Path) -> Result<GgufTokenizerMetadata> {
    let file = std::fs::File::open(path).map_err(|err| {
        Error::Config(format!(
            "Failed to open GGUF file {}: {err}",
            path.display()
        ))
    })?;
    let reader = std::io::BufReader::with_capacity(FILE_STREAM_BUF_CAPACITY, file);
    read_gguf_tokenizer_metadata_from_reader(reader)
}

/// Filesystem GGUF reading is unsupported on `wasm32-unknown-unknown`; use
/// [`read_gguf_tokenizer_metadata_from_bytes`] or [`read_gguf_tokenizer_metadata_from_reader`].
///
/// # Errors
/// Always returns [`Error::Config`] on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn read_gguf_tokenizer_metadata_from_file(path: &Path) -> Result<GgufTokenizerMetadata> {
    Err(Error::Config(format!(
        "Reading GGUF file '{}' from filesystem is unsupported on wasm32; use from_gguf_bytes",
        path.display()
    )))
}

/// Instantiate the appropriate [`Tokenizer`] implementation directly from parsed [`GgufTokenizerMetadata`].
///
/// Supports `"gpt2"`/`"bpe"` byte-level BPE, `"llama"`/`"gemma"`/`"gemma3"`/`"gemma4"`/`"spm"` Unigram,
/// `"bert"` `WordPiece`, and `"rwkv"` World trie tokenizers.
///
/// # Errors
/// Returns [`Error::Config`] if `tokenizer.ggml.model` is missing, unrecognized, or malformed.
pub fn load_tokenizer_from_gguf_metadata(
    meta: &GgufTokenizerMetadata,
) -> Result<Arc<dyn Tokenizer>> {
    let model = meta.model.as_deref().ok_or_else(|| {
        Error::Config("Missing 'tokenizer.ggml.model' in GGUF metadata".to_owned())
    })?;
    if GgufTokenizerMetadata::is_bpe_model(model) {
        return Ok(Arc::new(BpeTokenizer::from_gguf_metadata(meta)?));
    }
    if GgufTokenizerMetadata::is_unigram_model(model) {
        return Ok(Arc::new(UnigramTokenizer::from_gguf_metadata(meta)?));
    }
    if GgufTokenizerMetadata::is_wordpiece_model(model) {
        return Ok(Arc::new(WordPieceTokenizer::from_gguf_metadata(meta)?));
    }
    if GgufTokenizerMetadata::is_rwkv_model(model) {
        return Ok(Arc::new(RwkvTrieTokenizer::from_gguf_metadata(meta)?));
    }
    Err(Error::Config(format!(
        "GGUF contains unrecognized tokenizer.ggml.model '{model}'"
    )))
}

/// Stream header-only GGUF metadata from `reader`, returning the instantiated [`Tokenizer`]
/// alongside the exact number of header+KV bytes consumed.
///
/// # Errors
/// Returns [`Error::Config`] if parsing or tokenizer construction fails.
pub fn load_tokenizer_from_gguf_reader<R: Read>(reader: R) -> Result<(Arc<dyn Tokenizer>, u64)> {
    let meta = read_gguf_tokenizer_metadata_from_reader(reader)?;
    let bytes_read = meta.header_bytes_read;
    let tok = load_tokenizer_from_gguf_metadata(&meta)?;
    Ok((tok, bytes_read))
}

/// Construct a [`Tokenizer`] from in-memory GGUF bytes.
///
/// # Errors
/// Returns [`Error::Config`] if parsing or tokenizer construction fails.
pub fn load_tokenizer_from_gguf_bytes(bytes: &[u8]) -> Result<Arc<dyn Tokenizer>> {
    let meta = read_gguf_tokenizer_metadata_from_bytes(bytes)?;
    load_tokenizer_from_gguf_metadata(&meta)
}

/// Stream-load a [`Tokenizer`] from a `.gguf` file on disk without reading tensor weights into RAM.
///
/// # Errors
/// Returns [`Error::Config`] if opening, parsing, or tokenizer construction fails.
pub fn load_tokenizer_from_gguf_file(path: impl AsRef<Path>) -> Result<Arc<dyn Tokenizer>> {
    let meta = read_gguf_tokenizer_metadata_from_file(path.as_ref())?;
    load_tokenizer_from_gguf_metadata(&meta)
}

#[cfg(not(target_arch = "wasm32"))]
const GGUF_EXT_LOWER: &str = "gguf";
#[cfg(not(target_arch = "wasm32"))]
const MMPROJ_NAME_PREFIX: &str = "mmproj";

/// Resolves a direct `.gguf` file or locates the primary non-`mmproj` `.gguf` file in a directory.
#[cfg(not(target_arch = "wasm32"))]
#[must_use]
pub fn find_primary_gguf_path(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case(GGUF_EXT_LOWER))
            .then(|| path.to_path_buf());
    }
    if !path.is_dir() {
        return None;
    }
    let rd = match std::fs::read_dir(path) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(path = %path.display(), error = %err, "Failed scanning dir for GGUF file");
            return None;
        }
    };
    let mut ggufs = Vec::new();
    for entry_res in rd {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(error = %err, "Skipping unreadable entry during GGUF scan");
                continue;
            }
        };
        let candidate = entry.path();
        let is_primary = candidate.is_file()
            && candidate
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case(GGUF_EXT_LOWER))
            && candidate
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !n.to_ascii_lowercase().starts_with(MMPROJ_NAME_PREFIX));
        if is_primary {
            ggufs.push(candidate);
        }
    }
    ggufs.sort();
    ggufs.into_iter().next()
}

/// Filesystem GGUF discovery is unavailable on `wasm32-unknown-unknown`.
#[cfg(target_arch = "wasm32")]
#[must_use]
pub const fn find_primary_gguf_path(_path: &Path) -> Option<std::path::PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, Read};

    use super::{
        GGUF_MAGIC, GGUF_MAX_VERSION, GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, GGUF_TYPE_INT32,
        GGUF_TYPE_STRING, GGUF_TYPE_UINT32, KEY_CHAT_TEMPLATE, KEY_GENERAL_ARCH,
        KEY_TOKENIZER_MERGES, KEY_TOKENIZER_SCORES, KEY_TOKENIZER_TOKEN_TYPE, KEY_TOKENIZER_TOKENS,
        read_gguf_chat_template_and_arch_from_bytes, read_gguf_chat_template_and_arch_from_reader,
        read_gguf_tokenizer_metadata_from_bytes,
    };

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        let len = u64::try_from(s.len()).expect("string len fits u64");
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf_with_arrays(arch: &str, chat_template: &str, vocab_len: usize) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&GGUF_MAX_VERSION.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&7u64.to_le_bytes());

        // 1. general.architecture
        push_str(&mut out, KEY_GENERAL_ARCH);
        out.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        push_str(&mut out, arch);

        // 2. tokenizer.ggml.tokens (string array)
        push_str(&mut out, KEY_TOKENIZER_TOKENS);
        out.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        out.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        let vocab_u64 = u64::try_from(vocab_len).expect("vocab len fits u64");
        out.extend_from_slice(&vocab_u64.to_le_bytes());
        for idx in 0..vocab_len {
            push_str(&mut out, &format!("tok_{idx}"));
        }

        // 3. tokenizer.ggml.merges (string array)
        push_str(&mut out, KEY_TOKENIZER_MERGES);
        out.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        out.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut out, "a b");
        push_str(&mut out, "c d");

        // 4. tokenizer.ggml.scores (f32 array)
        push_str(&mut out, KEY_TOKENIZER_SCORES);
        out.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        out.extend_from_slice(&GGUF_TYPE_FLOAT32.to_le_bytes());
        out.extend_from_slice(&vocab_u64.to_le_bytes());
        for _ in 0..vocab_len {
            out.extend_from_slice(&(-1.5_f32).to_le_bytes());
        }

        // 5. tokenizer.ggml.token_type (i32 array)
        push_str(&mut out, KEY_TOKENIZER_TOKEN_TYPE);
        out.extend_from_slice(&GGUF_TYPE_ARRAY.to_le_bytes());
        out.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
        out.extend_from_slice(&vocab_u64.to_le_bytes());
        for _ in 0..vocab_len {
            out.extend_from_slice(&1i32.to_le_bytes());
        }

        // 6. unrelated u32 scalar
        push_str(&mut out, "tokenizer.ggml.eos_token_id");
        out.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
        out.extend_from_slice(&42u32.to_le_bytes());

        // 7. tokenizer.chat_template AFTER large arrays
        push_str(&mut out, KEY_CHAT_TEMPLATE);
        out.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
        push_str(&mut out, chat_template);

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

    #[test]
    fn fast_gguf_header_reader_skips_arrays_and_extracts_template_and_arch() {
        const TPL: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
        let mut blob = build_gguf_with_arrays("qwen35", TPL, 256);
        let header_len = u64::try_from(blob.len()).expect("header len fits u64");
        // Append trailing fake tensor payload that must never be touched.
        blob.extend_from_slice(&[0xDEu8; 4096]);

        let mut reader = CountingReader {
            inner: Cursor::new(&blob),
            bytes_read: 0,
        };
        let fast = read_gguf_chat_template_and_arch_from_reader(&mut reader)
            .expect("fast header reader succeeds");
        let full = read_gguf_tokenizer_metadata_from_bytes(&blob)
            .expect("full tokenizer metadata reader succeeds");

        assert_eq!(fast.architecture.as_deref(), Some("qwen35"));
        assert_eq!(fast.chat_template.as_deref(), Some(TPL));
        assert_eq!(fast.architecture, full.architecture);
        assert_eq!(fast.chat_template, full.chat_template);
        assert_eq!(fast.header_bytes_read, header_len);
        assert_eq!(reader.bytes_read, header_len);
        assert_eq!(
            read_gguf_chat_template_and_arch_from_bytes(&blob).expect("bytes helper succeeds"),
            fast
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn fast_gguf_header_cache_hits_and_invalidates_on_file_update() {
        use super::{clear_gguf_chat_template_cache, read_gguf_chat_template_and_arch};
        const TPL_V1: &str = "<|im_start|>user\n{{ msg }}<|im_end|>";
        const TPL_V2: &str = "<|turn>user\n{{ msg }}<turn|>extra_payload_for_len_change";

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("model.gguf");

        std::fs::write(&path, build_gguf_with_arrays("qwen35", TPL_V1, 32)).expect("write v1 gguf");
        clear_gguf_chat_template_cache();

        let first = read_gguf_chat_template_and_arch(&path).expect("read v1 first");
        let second = read_gguf_chat_template_and_arch(&path).expect("read v1 cached");
        assert_eq!(first, second);
        assert_eq!(first.architecture.as_deref(), Some("qwen35"));
        assert_eq!(first.chat_template.as_deref(), Some(TPL_V1));

        std::fs::write(&path, build_gguf_with_arrays("gemma4", TPL_V2, 48)).expect("write v2 gguf");
        let updated = read_gguf_chat_template_and_arch(&path).expect("read v2 invalidated");
        assert_eq!(updated.architecture.as_deref(), Some("gemma4"));
        assert_eq!(updated.chat_template.as_deref(), Some(TPL_V2));
        clear_gguf_chat_template_cache();
    }
}
