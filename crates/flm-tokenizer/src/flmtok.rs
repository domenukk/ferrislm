//! Binary precompiled tokenizer format (`tokenizer.flmtok`).
//!
//! Provides fast loading of precompiled BPE tokenizers without JSON parsing or per-entry heap
//! allocation (`docs/design/multimodal_tokenizer.md` §3.1).
//!
//! ### Format Specification (v3)
//! - Fixed 128-byte header containing magic bytes (`FLMTOK03`), format version 3, model type,
//!   SHA-256 digest of source JSONs, the declared unknown token, and section offsets/lengths.
//! - Section 3 is the byte table; [`NO_TOKEN_SENTINEL`] marks a byte without a vocabulary symbol
//!   (v3, `L149.B.3`; v2 stored token `0` there).
//! - Flat little-endian arrays: token byte arena + offsets, open-addressed BPE merge slots,
//!   unified [`PopcountTrie`] nodes, dense [`TokenKind`] table, added-token entries + precompiled DFA,
//!   and special IDs.
//! - All sections padded to 8-byte boundaries for direct slice casting via `bytemuck`.
//! - Keyed by SHA-256 of companion JSON files; a digest mismatch fails with a hard [`Error::Config`].

use std::{
    io::{Cursor, Read},
    path::{Path, PathBuf},
};

use flm_common::{Error, Result};
use sha2::{Digest, Sha256};

use crate::{
    AddedToken, AddedTokenFlags, AddedTokenIndex, BpeTokenizer, CompactTrieNode, MetaspaceRule,
    PopcountTrie, PreTokenizerKind, TokenByteArena, Tokenizer,
    bpe::{BYTE_VOCAB_SIZE, PrecompiledBpeParts, TokenKind},
    bpe_constants::filenames,
    byte_table::ByteTokenTable,
    merge_table::{FlatMergeSlot, MergeTable},
};

/// Magic bytes identifying a ferrisLM precompiled tokenizer file.
pub const MAGIC: [u8; 8] = *b"FLMTOK03";

/// Current binary specification version.
pub const CURRENT_VERSION: u32 = 3;

/// How to replace a `tokenizer.flmtok` this build cannot load.
pub(crate) const RECOMPILE_HINT: &str = "recompile it with `flm repack <model dir>`";

/// Model architecture discriminator: Byte-Pair Encoding.
pub const MODEL_TYPE_BPE: u32 = 0;

/// Header length in bytes, padded to a multiple of 64 bytes for cache line alignment.
pub const HEADER_LEN: usize = 128;

/// Section alignment in bytes.
pub const SECTION_ALIGN: usize = 8;

/// Sentinel value indicating an optional token ID is absent.
pub const NO_TOKEN_SENTINEL: u32 = u32::MAX;

/// Bit flag indicating `add_bos_token` is enabled.
const FLAG_ADD_BOS: u32 = 1 << 0;

/// Bit flag indicating `add_eos_token` is enabled.
const FLAG_ADD_EOS: u32 = 1 << 1;

// Bits 2 to 5 hold the `MetaspaceRule`, see `MetaspaceRule::to_flags`.

/// Canonical companion files checked in strict priority order for SHA-256 digest computation.
pub const COMPANION_FILES: [&str; 5] = [
    filenames::TOKENIZER_JSON,
    filenames::TOKENIZER_CONFIG_JSON,
    filenames::SPECIAL_TOKENS_MAP_JSON,
    filenames::GENERATION_CONFIG_JSON,
    filenames::CONFIG_JSON,
];

/// Compute canonical SHA-256 digest of source JSON files in directory `dir`.
///
/// # Errors
/// Returns [`Error::Config`] if no companion JSON files exist in `dir`, or [`Error::Io`] if reading fails.
pub fn compute_source_digest(dir: &Path) -> Result<[u8; 32]> {
    let mut hasher = Sha256::new();
    let mut found_any = false;

    for &filename in &COMPANION_FILES {
        let path = dir.join(filename);
        if path.is_file() {
            found_any = true;
            let bytes = std::fs::read(&path).map_err(Error::Io)?;
            hasher.update(filename.as_bytes());
            let len_u64 = u64::try_from(bytes.len())
                .map_err(|err| Error::Config(format!("file length exceeds u64: {err}")))?;
            hasher.update(len_u64.to_le_bytes());
            hasher.update(&bytes);
        }
    }

    if !found_any {
        return Err(Error::Config(format!(
            "No companion tokenizer source JSON files found in {}",
            dir.display()
        )));
    }

    let result = hasher.finalize();
    let mut digest = [0u8; 32];
    digest.copy_from_slice(&result);
    Ok(digest)
}

/// Convert byte slice to hex string for error formatting without extra dependencies.
#[must_use]
pub fn format_hex(bytes: &[u8]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let hi = match HEX_DIGITS.get(usize::from(b >> 4)) {
            Some(&c) => c,
            None => b'0',
        };
        let lo = match HEX_DIGITS.get(usize::from(b & 0xf)) {
            Some(&c) => c,
            None => b'0',
        };
        s.push(char::from(hi));
        s.push(char::from(lo));
    }
    s
}

/// Pad a buffer to a multiple of `align` bytes with zeros.
fn pad_to_alignment(buf: &mut Vec<u8>, align: usize) {
    let remainder = buf.len() % align;
    if remainder != 0 {
        buf.resize(buf.len() + (align - remainder), 0);
    }
}

const MAX_FLMTOK_SECTION_BYTES: usize = 256 * 1024 * 1024;
const MAX_FLMTOK_ADDED_TOKENS: usize = 262_144;
const POD_READ_CHUNK_ELEMENTS: usize = 16_384;

/// Safely decode a slice of Pod elements directly from a reader into an aligned vector,
/// enforcing section byte caps and streaming in bounded chunks so truncated files never preallocate gigabytes.
fn read_pod_vec<T: bytemuck::Pod + bytemuck::Zeroable, R: Read>(
    reader: &mut R,
    count: usize,
) -> Result<Vec<T>> {
    let elem_size = size_of::<T>();
    let total_bytes = count
        .checked_mul(elem_size)
        .ok_or_else(|| Error::Config("flmtok section byte size overflows usize".to_owned()))?;
    if total_bytes > MAX_FLMTOK_SECTION_BYTES {
        return Err(Error::Config(format!(
            "flmtok section size {total_bytes} bytes exceeds maximum {MAX_FLMTOK_SECTION_BYTES}"
        )));
    }
    let mut vec = Vec::with_capacity(count.min(POD_READ_CHUNK_ELEMENTS));
    let mut remaining = count;
    while remaining > 0 {
        let batch = remaining.min(POD_READ_CHUNK_ELEMENTS);
        let prev_len = vec.len();
        vec.resize(prev_len + batch, T::zeroed());
        if let Some(batch_slice) = vec.get_mut(prev_len..prev_len + batch) {
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(batch_slice);
            reader
                .read_exact(bytes)
                .map_err(|e| Error::Config(format!("Failed to read section data: {e}")))?;
        }
        remaining -= batch;
    }
    let rem = total_bytes % SECTION_ALIGN;
    if rem != 0 {
        let pad = SECTION_ALIGN - rem;
        let mut pad_buf = [0u8; SECTION_ALIGN];
        if let Some(pad_slice) = pad_buf.get_mut(..pad) {
            reader
                .read_exact(pad_slice)
                .map_err(|e| Error::Config(format!("Failed to read section padding: {e}")))?;
        }
    }
    Ok(vec)
}

fn write_bpe_sections(
    tok: &BpeTokenizer,
    token_kinds_bytes: &[u8],
    buf: &mut Vec<u8>,
) -> Result<u32> {
    // 6. Write Section 1: eos_tokens
    buf.extend_from_slice(bytemuck::cast_slice(tok.eos_tokens_slice()));
    pad_to_alignment(buf, SECTION_ALIGN);

    // 7. Write Section 2: token_kinds
    buf.extend_from_slice(token_kinds_bytes);
    pad_to_alignment(buf, SECTION_ALIGN);

    // 8. Write Section 3: byte table (256 * 4 = 1024 bytes, NO_TOKEN_SENTINEL for missing bytes)
    buf.extend_from_slice(bytemuck::cast_slice(tok.byte_table().words()));
    pad_to_alignment(buf, SECTION_ALIGN);

    // 9. Write Section 4: id_to_bytes_offsets
    buf.extend_from_slice(bytemuck::cast_slice(tok.id_to_bytes().offsets()));
    pad_to_alignment(buf, SECTION_ALIGN);

    // 10. Write Section 5: id_to_bytes_bytes
    buf.extend_from_slice(tok.id_to_bytes().bytes());
    pad_to_alignment(buf, SECTION_ALIGN);

    // 11. Write Section 6: merges_slots (each slot is 16 bytes)
    buf.extend_from_slice(bytemuck::cast_slice(tok.merges().slots()));
    pad_to_alignment(buf, SECTION_ALIGN);

    // 12. Write Section 7: trie_nodes (each node is 48 bytes)
    buf.extend_from_slice(bytemuck::cast_slice(tok.trie().nodes()));
    pad_to_alignment(buf, SECTION_ALIGN);

    // 13. Write Section 8: added_tokens + Section 9: precompiled Aho-Corasick DFA
    for entry in tok.added_token_entries() {
        buf.extend_from_slice(&entry.id.to_le_bytes());
        buf.push(entry.flags.bits());
        let content_bytes = entry.content.as_bytes();
        let content_len = u16::try_from(content_bytes.len())
            .map_err(|e| Error::Config(format!("added token content len exceeds u16: {e}")))?;
        buf.extend_from_slice(&content_len.to_le_bytes());
        buf.extend_from_slice(content_bytes);
    }
    pad_to_alignment(buf, SECTION_ALIGN);

    let dfa_section = tok.added_tokens().to_binary_section()?;
    let dfa_section_len = u32::try_from(dfa_section.len())
        .map_err(|e| Error::Config(format!("DFA section byte length exceeds u32: {e}")))?;
    buf.extend_from_slice(&dfa_section);
    pad_to_alignment(buf, SECTION_ALIGN);
    Ok(dfa_section_len)
}

/// Serialize a [`BpeTokenizer`] into binary `.flmtok` v3 format.
///
/// # Errors
/// Returns [`Error::Config`] if parameters exceed binary representation limits.
pub fn serialize_bpe(tok: &BpeTokenizer, source_digest: [u8; 32]) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(16 * 1024 * 1024);

    let vocab_size_u32 = u32::try_from(tok.id_to_bytes().len())
        .map_err(|e| Error::Config(format!("vocab size exceeds u32: {e}")))?;

    // 1. Prepare token kinds table as raw bytes
    let token_kinds_bytes: Vec<u8> = tok.token_kinds().iter().map(|k| k.as_u8()).collect();
    let token_kinds_count = u32::try_from(token_kinds_bytes.len())
        .map_err(|e| Error::Config(format!("token kinds count exceeds u32: {e}")))?;

    // 2. Prepare merges
    let merges_slots_count = u32::try_from(tok.merges().slots().len())
        .map_err(|e| Error::Config(format!("merge slots count exceeds u32: {e}")))?;
    let merges_len = u64::try_from(tok.merges().len())
        .map_err(|e| Error::Config(format!("merges len exceeds u64: {e}")))?;

    // 3. Prepare unified trie
    let trie_nodes_count = u32::try_from(tok.trie().nodes().len())
        .map_err(|e| Error::Config(format!("trie nodes count exceeds u32: {e}")))?;
    let trie_token_count = u32::try_from(tok.trie().token_count())
        .map_err(|e| Error::Config(format!("trie token count exceeds u32: {e}")))?;

    // 4. Prepare special IDs and counts
    let eos_tokens_count = u32::try_from(tok.eos_tokens_slice().len())
        .map_err(|e| Error::Config(format!("eos tokens count exceeds u32: {e}")))?;
    let added_tokens_count = u32::try_from(tok.added_token_entries().len())
        .map_err(|e| Error::Config(format!("added tokens count exceeds u32: {e}")))?;

    let mut flags = 0u32;
    if tok.should_add_bos_token() {
        flags |= FLAG_ADD_BOS;
    }
    if tok.should_add_eos_token() {
        flags |= FLAG_ADD_EOS;
    }
    flags |= tok.metaspace_rule().to_flags();

    // 5. Reserve header (128 bytes) and write payload sections
    buf.resize(HEADER_LEN, 0);
    let dfa_section_len = write_bpe_sections(tok, &token_kinds_bytes, &mut buf)?;

    // Fill in Header fields
    let mut header = [0u8; HEADER_LEN];
    header[0..8].copy_from_slice(&MAGIC);
    header[8..12].copy_from_slice(&CURRENT_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&MODEL_TYPE_BPE.to_le_bytes());
    header[16..48].copy_from_slice(&source_digest);
    header[48..52].copy_from_slice(&vocab_size_u32.to_le_bytes());
    header[52..56].copy_from_slice(&tok.pre_tokenizer_kind().to_u32().to_le_bytes());
    header[56..60].copy_from_slice(&flags.to_le_bytes());
    header[60..64].copy_from_slice(
        &tok.bos_token_id()
            .unwrap_or(NO_TOKEN_SENTINEL)
            .to_le_bytes(),
    );
    header[64..68].copy_from_slice(
        &tok.eos_token_id()
            .unwrap_or(NO_TOKEN_SENTINEL)
            .to_le_bytes(),
    );
    header[68..72].copy_from_slice(
        &tok.pad_token_id()
            .unwrap_or(NO_TOKEN_SENTINEL)
            .to_le_bytes(),
    );
    header[72..76].copy_from_slice(&eos_tokens_count.to_le_bytes());
    header[76..80].copy_from_slice(&token_kinds_count.to_le_bytes());
    let byte_vocab_len = u32::try_from(BYTE_VOCAB_SIZE)
        .map_err(|e| Error::Config(format!("byte vocab size exceeds u32: {e}")))?;
    header[80..84].copy_from_slice(&byte_vocab_len.to_le_bytes());
    header[84..88].copy_from_slice(
        &tok.byte_table()
            .unk()
            .unwrap_or(NO_TOKEN_SENTINEL)
            .to_le_bytes(),
    );
    let id_to_bytes_len = u32::try_from(tok.id_to_bytes().byte_len())
        .map_err(|e| Error::Config(format!("id_to_bytes length exceeds u32: {e}")))?;
    header[88..92].copy_from_slice(&id_to_bytes_len.to_le_bytes());
    header[92..96].copy_from_slice(&merges_slots_count.to_le_bytes());
    header[96..104].copy_from_slice(&merges_len.to_le_bytes());
    header[104..108].copy_from_slice(&trie_nodes_count.to_le_bytes());
    header[108..112].copy_from_slice(&trie_token_count.to_le_bytes());
    header[112..116].copy_from_slice(&added_tokens_count.to_le_bytes());
    header[116..120].copy_from_slice(&dfa_section_len.to_le_bytes());

    if let Some(header_dest) = buf.get_mut(..HEADER_LEN) {
        header_dest.copy_from_slice(&header);
    }
    Ok(buf)
}

/// Helper to read a little-endian `u32` at a byte offset.
fn read_u32(buf: &[u8], offset: usize) -> Result<u32> {
    let slice = buf
        .get(offset..offset + 4)
        .ok_or_else(|| Error::Config(format!("Truncated header at offset {offset}")))?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    Ok(u32::from_le_bytes(arr))
}

/// Helper to read an optional token id ([`NO_TOKEN_SENTINEL`] when absent) at a byte offset.
fn read_optional_token(buf: &[u8], offset: usize) -> Result<Option<u32>> {
    read_u32(buf, offset).map(|word| (word != NO_TOKEN_SENTINEL).then_some(word))
}

/// Helper to read a little-endian `u64` at a byte offset.
fn read_u64(buf: &[u8], offset: usize) -> Result<u64> {
    let slice = buf
        .get(offset..offset + 8)
        .ok_or_else(|| Error::Config(format!("Truncated header at offset {offset}")))?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    Ok(u64::from_le_bytes(arr))
}

/// Deserialize a [`BpeTokenizer`] by streaming directly from a reader into preallocated components.
///
/// # Errors
/// Returns [`Error::Config`] if magic, version, digest, or binary layout is invalid.
pub fn deserialize_bpe_from_reader<R: Read>(
    mut reader: R,
    expected_digest: Option<[u8; 32]>,
) -> Result<BpeTokenizer> {
    let mut header = [0u8; HEADER_LEN];
    reader
        .read_exact(&mut header)
        .map_err(|e| Error::Config(format!("Failed to read flmtok header: {e}")))?;

    // 1. Verify Magic
    if header.get(..8) != Some(&MAGIC) {
        return Err(Error::Config(format!(
            "Invalid flmtok file: magic header mismatch; {RECOMPILE_HINT}"
        )));
    }

    // 2. Verify Version
    let version = read_u32(&header, 8)?;
    if version != CURRENT_VERSION {
        return Err(Error::Config(format!(
            "Unsupported flmtok version: {version} (current specification version: \
             {CURRENT_VERSION}); {RECOMPILE_HINT}"
        )));
    }

    // 3. Verify Model Architecture
    let model_type = read_u32(&header, 12)?;
    if model_type != MODEL_TYPE_BPE {
        return Err(Error::Config(format!(
            "Unsupported model type in flmtok: {model_type} (expected BPE: {MODEL_TYPE_BPE})"
        )));
    }

    // 4. Verify Source JSON Digest
    let mut source_digest = [0u8; 32];
    let digest_slice = header
        .get(16..48)
        .ok_or_else(|| Error::Config("Truncated header source digest".to_owned()))?;
    source_digest.copy_from_slice(digest_slice);

    if let Some(expected) = expected_digest
        && source_digest != expected
    {
        return Err(Error::Config(format!(
            "tokenizer.flmtok source digest mismatch: expected {}, found {}",
            format_hex(&expected),
            format_hex(&source_digest)
        )));
    }

    // 5. Read Header Fields
    let vocab_size = read_u32(&header, 48)? as usize;
    let pre_tok_val = read_u32(&header, 52)?;
    let pre_tokenizer_kind = PreTokenizerKind::from_u32(pre_tok_val)?;
    let flags = read_u32(&header, 56)?;
    let metaspace = match MetaspaceRule::from_flags(flags) {
        Some(rule) => rule,
        None if pre_tokenizer_kind == PreTokenizerKind::Metaspace => {
            return Err(Error::Config(format!(
                "flmtok file does not record how Metaspace marks word boundaries; {RECOMPILE_HINT}"
            )));
        }
        None => MetaspaceRule::VERBATIM,
    };

    let bos_token = read_optional_token(&header, 60)?;
    let eos_token = read_optional_token(&header, 64)?;
    let pad_token = read_optional_token(&header, 68)?;

    let eos_tokens_count = read_u32(&header, 72)? as usize;
    let token_kinds_count = read_u32(&header, 76)? as usize;
    let byte_to_id_count = read_u32(&header, 80)? as usize;
    if byte_to_id_count != BYTE_VOCAB_SIZE {
        return Err(Error::Config(format!(
            "Invalid byte_to_id table size: {byte_to_id_count} (expected {BYTE_VOCAB_SIZE})"
        )));
    }
    let unk_token = read_optional_token(&header, 84)?;

    let id_to_bytes_len = read_u32(&header, 88)? as usize;
    let merges_slots_count = read_u32(&header, 92)? as usize;
    let merges_len = usize::try_from(read_u64(&header, 96)?)
        .map_err(|e| Error::Config(format!("merges_len exceeds usize: {e}")))?;
    let trie_nodes_count = read_u32(&header, 104)? as usize;
    let trie_token_count = read_u32(&header, 108)? as usize;
    let added_tokens_count = read_u32(&header, 112)? as usize;
    let dfa_section_len = read_u32(&header, 116)? as usize;

    let max_vocab = crate::bpe_constants::MAX_TOKENIZER_VOCAB_SIZE;
    if vocab_size > max_vocab
        || eos_tokens_count > max_vocab
        || token_kinds_count > max_vocab
        || trie_token_count > max_vocab
    {
        return Err(Error::Config(format!(
            "flmtok vocabulary/token count ({vocab_size}) exceeds maximum {max_vocab}"
        )));
    }
    if added_tokens_count > MAX_FLMTOK_ADDED_TOKENS {
        return Err(Error::Config(format!(
            "flmtok added_tokens_count {added_tokens_count} exceeds maximum {MAX_FLMTOK_ADDED_TOKENS}"
        )));
    }
    if id_to_bytes_len > MAX_FLMTOK_SECTION_BYTES || dfa_section_len > MAX_FLMTOK_SECTION_BYTES {
        return Err(Error::Config(format!(
            "flmtok byte section length exceeds maximum {MAX_FLMTOK_SECTION_BYTES}"
        )));
    }
    if merges_slots_count > crate::merge_table::MAX_MERGE_TABLE_SLOTS
        || (merges_slots_count > 0 && !merges_slots_count.is_power_of_two())
    {
        return Err(Error::Config(format!(
            "Invalid flmtok merges_slots_count {merges_slots_count} (must be power-of-two and <= {})",
            crate::merge_table::MAX_MERGE_TABLE_SLOTS
        )));
    }
    if merges_len > merges_slots_count {
        return Err(Error::Config(format!(
            "Invalid flmtok merges_len {merges_len} > merges_slots_count {merges_slots_count}"
        )));
    }
    let Some(id_offsets_len) = vocab_size.checked_add(1) else {
        return Err(Error::Config(
            "flmtok vocab_size + 1 overflows usize".to_owned(),
        ));
    };

    // Section 1: eos_tokens
    let eos_tokens = read_pod_vec::<u32, _>(&mut reader, eos_tokens_count)?;

    // Section 2: token_kinds
    let kind_bytes = read_pod_vec::<u8, _>(&mut reader, token_kinds_count)?;
    let mut token_kinds = Vec::with_capacity(kind_bytes.len());
    for b in kind_bytes {
        token_kinds.push(TokenKind::try_from_u8(b)?);
    }

    // Section 3: byte table
    let byte_words: [u32; BYTE_VOCAB_SIZE] = read_pod_vec::<u32, _>(&mut reader, BYTE_VOCAB_SIZE)?
        .try_into()
        .map_err(|words: Vec<u32>| {
            Error::Config(format!(
                "byte table holds {} words (expected {BYTE_VOCAB_SIZE})",
                words.len()
            ))
        })?;

    // Section 4: id_to_bytes_offsets
    let id_offsets = read_pod_vec::<u32, _>(&mut reader, id_offsets_len)?;

    // Section 5: id_to_bytes_bytes
    let id_bytes = read_pod_vec::<u8, _>(&mut reader, id_to_bytes_len)?;
    let id_to_bytes = TokenByteArena::from_raw_parts(id_bytes, id_offsets)?;
    let byte_table = ByteTokenTable::from_words(byte_words, unk_token, &id_to_bytes)?;

    // Section 6: merges_slots (merges_slots_count * 16 bytes)
    let slots = read_pod_vec::<FlatMergeSlot, _>(&mut reader, merges_slots_count)?;
    let merges = MergeTable::from_raw_slots(slots, merges_len);

    // Section 7: trie_nodes (trie_nodes_count * 48 bytes)
    let nodes = read_pod_vec::<CompactTrieNode, _>(&mut reader, trie_nodes_count)?;
    let trie = PopcountTrie::from_raw_parts(nodes, trie_token_count);

    // Section 8 & 9: added_tokens + precompiled Aho-Corasick DFA
    let mut added_bytes = Vec::new();
    let max_tail_bytes = (MAX_FLMTOK_SECTION_BYTES as u64).saturating_add(1);
    (&mut reader)
        .take(max_tail_bytes)
        .read_to_end(&mut added_bytes)
        .map_err(|e| Error::Config(format!("Failed to read added tokens: {e}")))?;
    if added_bytes.len() > MAX_FLMTOK_SECTION_BYTES {
        return Err(Error::Config(format!(
            "flmtok trailing added_tokens/DFA section exceeds maximum {MAX_FLMTOK_SECTION_BYTES} bytes"
        )));
    }

    let mut added_token_entries = Vec::with_capacity(added_tokens_count.min(1024));
    let mut add_cursor = 0;
    while add_cursor + 7 <= added_bytes.len() && added_token_entries.len() < added_tokens_count {
        let Some(&[b0, b1, b2, b3, flags_byte, l0, l1]) =
            added_bytes.get(add_cursor..add_cursor + 7)
        else {
            break;
        };
        let id = u32::from_le_bytes([b0, b1, b2, b3]);
        let flags = AddedTokenFlags::try_from_bits(flags_byte)?;
        let content_len = usize::from(u16::from_le_bytes([l0, l1]));
        add_cursor += 7;

        let content_slice = added_bytes
            .get(add_cursor..add_cursor + content_len)
            .ok_or_else(|| Error::Config("Truncated added token content".to_owned()))?;
        let content_str = std::str::from_utf8(content_slice)
            .map_err(|e| Error::Config(format!("Invalid UTF-8 in added token {id}: {e}")))?;
        added_token_entries.push(AddedToken::with_flags(content_str.to_owned(), id, flags));
        add_cursor += content_len;
    }

    let rem = add_cursor % SECTION_ALIGN;
    let dfa_offset = if rem == 0 {
        add_cursor
    } else {
        add_cursor.saturating_add(SECTION_ALIGN - rem)
    };

    let added_tokens = if dfa_section_len > 0 {
        let dfa_slice = added_bytes
            .get(dfa_offset..dfa_offset.saturating_add(dfa_section_len))
            .ok_or_else(|| {
                Error::Config("Truncated precompiled DFA section in flmtok".to_owned())
            })?;
        AddedTokenIndex::from_binary_section(dfa_slice)?
    } else {
        AddedTokenIndex::from_added_tokens(added_token_entries.clone())
    };

    let parts = PrecompiledBpeParts {
        byte_table,
        id_to_bytes,
        merges,
        trie,
        token_kinds,
        added_tokens,
        added_token_entries,
        eos_token,
        eos_tokens,
        bos_token,
        pad_token,
        add_bos_token: (flags & FLAG_ADD_BOS) != 0,
        add_eos_token: (flags & FLAG_ADD_EOS) != 0,
        pre_tokenizer_kind,
        metaspace,
    };

    Ok(BpeTokenizer::from_precompiled_parts(parts))
}

/// Deserialize a [`BpeTokenizer`] from binary `.flmtok` bytes.
///
/// # Errors
/// Returns [`Error::Config`] if magic, version, digest, or binary layout is invalid.
pub fn deserialize_bpe(bytes: &[u8], expected_digest: Option<[u8; 32]>) -> Result<BpeTokenizer> {
    deserialize_bpe_from_reader(Cursor::new(bytes), expected_digest)
}

/// Compile a model directory's companion JSON tokenizer files into `tokenizer.flmtok`.
///
/// # Errors
/// Returns [`Error::Config`] or [`Error::Io`] if directory loading, hashing, or writing fails.
pub fn compile_flmtok_in_dir(dir: impl AsRef<Path>) -> Result<PathBuf> {
    let dir = dir.as_ref();
    let digest = compute_source_digest(dir)?;
    let tokenizer = BpeTokenizer::from_directory(dir)?;
    let out_path = dir.join(filenames::TOKENIZER_FLMTOK);
    let bytes = serialize_bpe(&tokenizer, digest)?;
    std::fs::write(&out_path, bytes).map_err(Error::Io)?;
    Ok(out_path)
}
