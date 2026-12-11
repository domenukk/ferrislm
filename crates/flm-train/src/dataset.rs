//! Rust-only data pipeline (`JsonlSftDataset` and `TokenBinDataset`) with `ChatTemplate` rendering, prompt masking, sequence packing, bounded-window streaming, and `fast_rands` shuffling (`L74.D.2`, `docs/design/training_and_quant.md` §4.6).

use std::{
    fmt::Display,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use flm_tokenizer::{ChatMessage, ChatRole, ChatTemplate, Tokenizer};
use serde::{Deserialize, Serialize};

use crate::optim::JobSeededRng;

/// Standard ignore index (`-100`) used to mask prompt and padding positions in [`Op::ChunkedCrossEntropy`](crate::ops::Op::ChunkedCrossEntropy).
pub const SFT_IGNORE_INDEX: i32 = -100;

/// Magic header bytes (`"FLMTKBIN"`) for [`TokenBinDataset`] files.
pub const TOKEN_BIN_MAGIC: [u8; 8] = *b"FLMTKBIN";

/// Format version `1` for [`TokenBinDataset`] files.
pub const TOKEN_BIN_VERSION: u32 = 1;

/// Fixed 32-byte header size for [`TokenBinDataset`].
pub const TOKEN_BIN_HEADER_BYTES: usize = 32;

/// Error returned when a JSONL SFT line is malformed or contains no assistant turn.
pub const ERR_INVALID_SFT_JSONL: &str =
    "JSONL SFT example is malformed or contains no assistant message";

/// Error returned when a [`TokenBinDataset`] file header or record is invalid.
pub const ERR_INVALID_TOKEN_BIN: &str = "TokenBinDataset header or record payload is invalid";

/// [`ERR_INVALID_SFT_JSONL`] with the failing step and its underlying cause appended.
fn sft_jsonl_error(step: &str, cause: &dyn Display) -> String {
    format!("{ERR_INVALID_SFT_JSONL} ({step}: {cause})")
}

/// [`ERR_INVALID_TOKEN_BIN`] with the failing step and its underlying cause appended.
fn token_bin_error(step: &str, cause: &dyn Display) -> String {
    format!("{ERR_INVALID_TOKEN_BIN} ({step}: {cause})")
}

/// Single deserialized message inside a JSONL SFT conversation line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonlChatTurn {
    /// Message role (`"system"`, `"user"`, or `"assistant"`).
    pub role: String,
    /// Message text content.
    pub content: String,
}

/// Deserialized JSONL SFT conversation record (`{"messages": [...]}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonlSftExample {
    /// Ordered conversation messages.
    pub messages: Vec<JsonlChatTurn>,
}

/// Tokenized SFT sequence with prompt tokens masked by [`SFT_IGNORE_INDEX`] (`-100`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedSftSequence {
    /// Input token IDs (`[seq_len]`).
    pub input_ids: Vec<u32>,
    /// Next-token target labels (`[seq_len]`), with [`SFT_IGNORE_INDEX`] on prompt tokens.
    pub labels: Vec<i32>,
    ///Approximate byte footprint of this tokenized example in the host streaming window.
    pub byte_footprint: usize,
}

/// Packed SFT batch of fixed length `max_seq_len` with per-sequence position resets (`docs/design/training_and_quant.md` §4.4, §4.6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSftBatch {
    /// Packed input token IDs (`[max_seq_len]`).
    pub input_ids: Vec<u32>,
    /// Packed next-token labels (`[max_seq_len]`), with [`SFT_IGNORE_INDEX`] on prompt and right-padding positions.
    pub labels: Vec<i32>,
    /// Per-token rotary position IDs (`[max_seq_len]`), resetting to `0` at each packed sequence boundary.
    pub position_ids: Vec<u32>,
    /// Packed sub-sequence identifier (`[max_seq_len]`) for block-diagonal causal masking (`0, 1, ...`).
    pub sequence_ids: Vec<u32>,
    /// Number of non-padding tokens (`<= max_seq_len`).
    pub valid_tokens: usize,
    /// Number of unmasked assistant completion target tokens (`labels[i] != SFT_IGNORE_INDEX`).
    pub supervised_tokens: usize,
}

fn parse_role(role_str: &str) -> Result<ChatRole, String> {
    match role_str.trim().to_ascii_lowercase().as_str() {
        "system" => Ok(ChatRole::System),
        "user" => Ok(ChatRole::User),
        "assistant" => Ok(ChatRole::Assistant),
        other => Err(format!("{ERR_INVALID_SFT_JSONL}: unknown role {other:?}")),
    }
}

fn mark_assistant_supervision_mask(
    chat_messages: &[ChatMessage],
    template: &ChatTemplate,
    tokenizer: &dyn Tokenizer,
    full_token_len: usize,
) -> Result<Vec<bool>, String> {
    let mut is_assistant_token = vec![false; full_token_len];
    for (idx, message) in chat_messages.iter().enumerate() {
        if message.role != ChatRole::Assistant {
            continue;
        }
        let (prompt_messages, _) = chat_messages.split_at(idx);
        let inclusive_messages = chat_messages.get(..=idx).ok_or_else(|| {
            format!("{ERR_INVALID_SFT_JSONL}: assistant turn {idx} outside conversation")
        })?;
        let prompt_prefix = template
            .render_with_tools(prompt_messages, &[], true)
            .map_err(|err| sft_jsonl_error("render assistant prompt prefix", &err))?;
        let prompt_tokens = tokenizer
            .encode(&prompt_prefix, true)
            .map_err(|err| sft_jsonl_error("tokenize assistant prompt prefix", &err))?;

        let turn_inclusive = template
            .render_with_tools(inclusive_messages, &[], false)
            .map_err(|err| sft_jsonl_error("render assistant turn", &err))?;
        let turn_tokens = tokenizer
            .encode(&turn_inclusive, true)
            .map_err(|err| sft_jsonl_error("tokenize assistant turn", &err))?;

        let start_pos = prompt_tokens.len().min(full_token_len);
        let end_pos = turn_tokens.len().min(full_token_len);
        if start_pos >= end_pos {
            return Err(format!(
                "{ERR_INVALID_SFT_JSONL}: assistant span {start_pos}..{end_pos} is empty or out of order"
            ));
        }
        let assistant_span = is_assistant_token
            .get_mut(start_pos..end_pos)
            .ok_or_else(|| {
                format!(
                    "{ERR_INVALID_SFT_JSONL}: assistant span {start_pos}..{end_pos} is out of order"
                )
            })?;
        assistant_span.fill(true);
    }
    Ok(is_assistant_token)
}

/// Render a [`JsonlSftExample`] through `ChatTemplate` and tokenize with `tokenizer`, masking all non-assistant prompt tokens with [`SFT_IGNORE_INDEX`].
///
/// # Errors
/// Returns [`ERR_INVALID_SFT_JSONL`] if the example has no assistant message or fails template rendering.
pub fn tokenize_sft_example_with_template(
    example: &JsonlSftExample,
    template: &ChatTemplate,
    tokenizer: &dyn Tokenizer,
    max_seq_len: usize,
) -> Result<TokenizedSftSequence, String> {
    if example.messages.is_empty() || max_seq_len == 0 {
        return Err(format!(
            "{ERR_INVALID_SFT_JSONL}: empty conversation or max_seq_len == 0"
        ));
    }

    let mut chat_messages = Vec::with_capacity(example.messages.len());
    let mut has_assistant = false;
    for turn in &example.messages {
        let role = parse_role(&turn.role)?;
        if role == ChatRole::Assistant {
            if turn.content.trim().is_empty() {
                return Err(format!(
                    "{ERR_INVALID_SFT_JSONL}: assistant message content cannot be empty"
                ));
            }
            has_assistant = true;
        }
        chat_messages.push(ChatMessage::new(role, turn.content.clone()));
    }
    if !has_assistant {
        return Err(format!("{ERR_INVALID_SFT_JSONL}: no assistant message"));
    }

    let full_rendered = template
        .render_with_tools(&chat_messages, &[], false)
        .map_err(|err| sft_jsonl_error("render full conversation", &err))?;
    let full_tokens = tokenizer
        .encode(&full_rendered, true)
        .map_err(|err| sft_jsonl_error("tokenize full conversation", &err))?;
    if full_tokens.len() < 2 {
        return Err(format!(
            "{ERR_INVALID_SFT_JSONL}: rendered conversation has fewer than 2 tokens"
        ));
    }

    let is_assistant_token =
        mark_assistant_supervision_mask(&chat_messages, template, tokenizer, full_tokens.len())?;

    let max_pairs = full_tokens.len() - 1;
    let usable_len = max_pairs.min(max_seq_len);
    let first_supervised_pos = is_assistant_token
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(pos, &sup)| sup.then_some(pos))
        .ok_or_else(|| {
            format!("{ERR_INVALID_SFT_JSONL}: conversation contains zero supervised target tokens")
        })?;
    let start_offset = if max_pairs <= usable_len {
        0
    } else {
        let first_pair_idx = first_supervised_pos.saturating_sub(1);
        first_pair_idx
            .saturating_sub(max_seq_len.div_euclid(2))
            .min(max_pairs.saturating_sub(usable_len))
    };
    let mut input_ids = Vec::with_capacity(usable_len);
    let mut labels = Vec::with_capacity(usable_len);

    let shifted_pairs = full_tokens
        .iter()
        .skip(start_offset)
        .zip(full_tokens.iter().skip(start_offset + 1))
        .zip(is_assistant_token.iter().skip(start_offset + 1))
        .take(usable_len);
    for ((&input, &target), &supervised) in shifted_pairs {
        input_ids.push(input);
        if supervised {
            let label = i32::try_from(target).map_err(|err| {
                format!("{ERR_INVALID_SFT_JSONL}: token id {target} does not fit i32: {err}")
            })?;
            labels.push(label);
        } else {
            labels.push(SFT_IGNORE_INDEX);
        }
    }
    if labels.iter().all(|&lbl| lbl == SFT_IGNORE_INDEX) {
        return Err(format!(
            "{ERR_INVALID_SFT_JSONL}: tokenized SFT window contains zero supervised target tokens"
        ));
    }

    let byte_footprint = input_ids.len() * size_of::<u32>() + labels.len() * size_of::<i32>();

    Ok(TokenizedSftSequence {
        input_ids,
        labels,
        byte_footprint,
    })
}

/// Configuration for [`JsonlSftDataset`] windowed streaming and packing (`docs/design/training_and_quant.md` §4.6).
#[derive(Debug, Clone)]
pub struct JsonlSftConfig {
    /// Maximum sequence length per packed batch (`max_seq_len`).
    pub max_seq_len: usize,
    /// Maximum host memory bytes held in the streaming shuffle window at any time (`window_max_bytes`).
    pub window_max_bytes: usize,
    /// Padding token ID (`pad_token_id`) used to fill any trailing slack in a packed batch.
    pub pad_token_id: u32,
    /// Job seed for deterministic `fast_rands` window shuffling.
    pub job_seed: u64,
}

/// Streaming, window-bounded SFT dataset reading JSONL conversations, rendering via [`ChatTemplate`], masking prompts, and packing sequences up to `max_seq_len`.
#[derive(Debug)]
pub struct JsonlSftDataset {
    path: PathBuf,
    config: JsonlSftConfig,
    template: ChatTemplate,
    peak_window_bytes: usize,
}

impl JsonlSftDataset {
    /// Create a new [`JsonlSftDataset`] bound to a JSONL file on disk.
    #[must_use]
    pub const fn new(path: PathBuf, config: JsonlSftConfig, template: ChatTemplate) -> Self {
        Self {
            path,
            config,
            template,
            peak_window_bytes: 0,
        }
    }

    /// Peak host memory bytes held inside the streaming shuffle window across all epochs read so far.
    #[must_use]
    pub const fn peak_window_bytes(&self) -> usize {
        self.peak_window_bytes
    }

    /// Configured upper bound on streaming window bytes (`window_max_bytes`).
    #[must_use]
    pub const fn window_max_bytes(&self) -> usize {
        self.config.window_max_bytes
    }

    /// Stream the JSONL file in bounded memory windows (`<= window_max_bytes`), shuffle each window with a [`JobSeededRng`], and pack sequences into [`PackedSftBatch`]es.
    ///
    /// # Errors
    /// Returns an error if the JSONL file cannot be read or contains invalid SFT examples.
    pub fn stream_epoch_packed_batches(
        &mut self,
        tokenizer: &dyn Tokenizer,
        epoch: u64,
    ) -> Result<Vec<PackedSftBatch>, String> {
        let file =
            File::open(&self.path).map_err(|err| sft_jsonl_error("open JSONL file", &err))?;
        let mut reader = BufReader::new(file);
        let mut rng = JobSeededRng::from_job_seed(self.config.job_seed, epoch);

        let mut batches = Vec::new();
        let mut window: Vec<TokenizedSftSequence> = Vec::new();
        let mut current_window_bytes = 0usize;
        let mut line_buf = String::new();

        loop {
            line_buf.clear();
            let n_read = reader
                .read_line(&mut line_buf)
                .map_err(|err| sft_jsonl_error("read JSONL line", &err))?;
            if n_read == 0 {
                break;
            }
            let trimmed = line_buf.trim();
            if trimmed.is_empty() {
                continue;
            }

            let parsed: JsonlSftExample = serde_json::from_str(trimmed)
                .map_err(|err| sft_jsonl_error("parse JSONL line", &err))?;
            let seq = tokenize_sft_example_with_template(
                &parsed,
                &self.template,
                tokenizer,
                self.config.max_seq_len,
            )?;

            // Flush and pack the current window before admitting `seq` if adding `seq` would exceed `window_max_bytes`.
            if !window.is_empty()
                && current_window_bytes.saturating_add(seq.byte_footprint)
                    > self.config.window_max_bytes
            {
                self.flush_window_into_batches(&mut window, &mut rng, &mut batches)?;
                current_window_bytes = 0;
            }

            current_window_bytes = current_window_bytes.saturating_add(seq.byte_footprint);
            if current_window_bytes > self.peak_window_bytes {
                self.peak_window_bytes = current_window_bytes;
            }
            window.push(seq);
        }

        if !window.is_empty() {
            self.flush_window_into_batches(&mut window, &mut rng, &mut batches)?;
        }

        Ok(batches)
    }

    fn flush_window_into_batches(
        &self,
        window: &mut Vec<TokenizedSftSequence>,
        rng: &mut JobSeededRng,
        out_batches: &mut Vec<PackedSftBatch>,
    ) -> Result<(), String> {
        rng.shuffle_slice(window.as_mut_slice());
        let max_len = self.config.max_seq_len;

        let mut cur_inputs = Vec::with_capacity(max_len);
        let mut cur_labels = Vec::with_capacity(max_len);
        let mut cur_positions = Vec::with_capacity(max_len);
        let mut cur_seq_ids = Vec::with_capacity(max_len);
        let mut cur_seq_id = 0_u32;
        let mut supervised_count = 0usize;

        for seq in window.drain(..) {
            let seq_len = seq.input_ids.len();
            if seq_len == 0 {
                continue;
            }
            if !cur_inputs.is_empty() && cur_inputs.len() + seq_len > max_len {
                out_batches.push(Self::finalize_packed_batch(
                    &mut cur_inputs,
                    &mut cur_labels,
                    &mut cur_positions,
                    &mut cur_seq_ids,
                    supervised_count,
                    max_len,
                    self.config.pad_token_id,
                )?);
                cur_seq_id = 0;
                supervised_count = 0;
            }

            for (pos, (&tok, &lbl)) in (0_u32..).zip(seq.input_ids.iter().zip(seq.labels.iter())) {
                cur_inputs.push(tok);
                cur_labels.push(lbl);
                cur_positions.push(pos);
                cur_seq_ids.push(cur_seq_id);
                if lbl != SFT_IGNORE_INDEX {
                    supervised_count += 1;
                }
            }
            cur_seq_id = cur_seq_id.saturating_add(1);
        }

        if !cur_inputs.is_empty() {
            out_batches.push(Self::finalize_packed_batch(
                &mut cur_inputs,
                &mut cur_labels,
                &mut cur_positions,
                &mut cur_seq_ids,
                supervised_count,
                max_len,
                self.config.pad_token_id,
            )?);
        }
        Ok(())
    }

    fn finalize_packed_batch(
        cur_inputs: &mut Vec<u32>,
        cur_labels: &mut Vec<i32>,
        cur_positions: &mut Vec<u32>,
        cur_seq_ids: &mut Vec<u32>,
        supervised_tokens: usize,
        max_len: usize,
        pad_token_id: u32,
    ) -> Result<PackedSftBatch, String> {
        let valid_tokens = cur_inputs.len();
        let pad_seq_id = cur_seq_ids
            .last()
            .copied()
            .ok_or_else(|| {
                format!("{ERR_INVALID_SFT_JSONL}: cannot finalize an empty packed batch")
            })?
            .saturating_add(1);
        while cur_inputs.len() < max_len {
            cur_inputs.push(pad_token_id);
            cur_labels.push(SFT_IGNORE_INDEX);
            cur_positions.push(0);
            cur_seq_ids.push(pad_seq_id);
        }

        Ok(PackedSftBatch {
            input_ids: std::mem::take(cur_inputs),
            labels: std::mem::take(cur_labels),
            position_ids: std::mem::take(cur_positions),
            sequence_ids: std::mem::take(cur_seq_ids),
            valid_tokens,
            supervised_tokens,
        })
    }
}

/// Fixed header for a [`TokenBinDataset`] binary file (`docs/design/training_and_quant.md` §4.6, §5.1, §5.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenBinHeader {
    /// Total records stored in the binary file.
    pub num_records: u64,
    /// Number of `u32` token IDs per record.
    pub tokens_per_record: u32,
    /// Number of `f32` dense feature values per record (e.g. prerouter hidden states or teacher logits).
    pub features_per_record: u32,
    /// Number of `u32` target labels/top-k indices per record.
    pub labels_per_record: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
struct TokenBinWireHeader {
    magic: [u8; 8],
    version_le: [u8; 4],
    num_records_le: [u8; 8],
    tokens_per_record_le: [u8; 4],
    features_per_record_le: [u8; 4],
    labels_per_record_le: [u8; 4],
}

impl TokenBinHeader {
    /// Byte size of a single serialized record on disk.
    #[must_use]
    pub const fn record_byte_len(&self) -> usize {
        (self.tokens_per_record as usize)
            .saturating_mul(size_of::<u32>())
            .saturating_add((self.features_per_record as usize).saturating_mul(size_of::<f32>()))
            .saturating_add((self.labels_per_record as usize).saturating_mul(size_of::<u32>()))
    }

    fn to_bytes(self) -> [u8; TOKEN_BIN_HEADER_BYTES] {
        let wire = TokenBinWireHeader {
            magic: TOKEN_BIN_MAGIC,
            version_le: TOKEN_BIN_VERSION.to_le_bytes(),
            num_records_le: self.num_records.to_le_bytes(),
            tokens_per_record_le: self.tokens_per_record.to_le_bytes(),
            features_per_record_le: self.features_per_record.to_le_bytes(),
            labels_per_record_le: self.labels_per_record.to_le_bytes(),
        };
        let mut out = [0_u8; TOKEN_BIN_HEADER_BYTES];
        out.copy_from_slice(bytemuck::bytes_of(&wire));
        out
    }

    fn from_bytes(bytes: &[u8; TOKEN_BIN_HEADER_BYTES]) -> Result<Self, String> {
        let wire = bytemuck::try_from_bytes::<TokenBinWireHeader>(bytes)
            .map_err(|err| format!("{ERR_INVALID_TOKEN_BIN}: header layout error: {err}"))?;
        if wire.magic != TOKEN_BIN_MAGIC {
            return Err(format!("{ERR_INVALID_TOKEN_BIN}: bad magic"));
        }
        let version = u32::from_le_bytes(wire.version_le);
        if version != TOKEN_BIN_VERSION {
            return Err(format!(
                "{ERR_INVALID_TOKEN_BIN}: unsupported version {version} (expected {TOKEN_BIN_VERSION})"
            ));
        }

        Ok(Self {
            num_records: u64::from_le_bytes(wire.num_records_le),
            tokens_per_record: u32::from_le_bytes(wire.tokens_per_record_le),
            features_per_record: u32::from_le_bytes(wire.features_per_record_le),
            labels_per_record: u32::from_le_bytes(wire.labels_per_record_le),
        })
    }
}

/// A single record inside a [`TokenBinDataset`].
#[derive(Debug, Clone, PartialEq)]
pub struct TokenBinRecord {
    /// Pre-tokenized `u32` token IDs (`[tokens_per_record]`).
    pub token_ids: Vec<u32>,
    /// Optional `f32` dense feature vector (`[features_per_record]`, e.g. hidden states or teacher top-k logits).
    pub features: Vec<f32>,
    /// Target `u32` labels (`[labels_per_record]`, e.g. next-layer top-k expert IDs or teacher token indices).
    pub labels: Vec<u32>,
}

/// Streaming binary writer for [`TokenBinDataset`] files.
#[derive(Debug)]
pub struct TokenBinWriter {
    writer: BufWriter<File>,
    header: TokenBinHeader,
    written_records: u64,
}

impl TokenBinWriter {
    /// Create a new [`TokenBinWriter`] at `path` for records matching `header`.
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_TOKEN_BIN`] if the file cannot be created or written.
    pub fn create(path: impl AsRef<Path>, header: TokenBinHeader) -> Result<Self, String> {
        let file = File::create(path).map_err(|err| token_bin_error("create file", &err))?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(&header.to_bytes())
            .map_err(|err| token_bin_error("write header", &err))?;
        Ok(Self {
            writer,
            header,
            written_records: 0,
        })
    }

    /// Append a [`TokenBinRecord`] to the binary stream.
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_TOKEN_BIN`] if slice lengths do not match `header` or I/O fails.
    pub fn write_record(&mut self, record: &TokenBinRecord) -> Result<(), String> {
        if record.token_ids.len() != self.header.tokens_per_record as usize
            || record.features.len() != self.header.features_per_record as usize
            || record.labels.len() != self.header.labels_per_record as usize
        {
            return Err(format!(
                "{ERR_INVALID_TOKEN_BIN}: record lengths {}/{}/{} do not match header {}/{}/{}",
                record.token_ids.len(),
                record.features.len(),
                record.labels.len(),
                self.header.tokens_per_record,
                self.header.features_per_record,
                self.header.labels_per_record
            ));
        }
        for &tok in &record.token_ids {
            self.writer
                .write_all(&tok.to_le_bytes())
                .map_err(|err| token_bin_error("write token id", &err))?;
        }
        for &feat in &record.features {
            self.writer
                .write_all(&feat.to_le_bytes())
                .map_err(|err| token_bin_error("write feature", &err))?;
        }
        for &lbl in &record.labels {
            self.writer
                .write_all(&lbl.to_le_bytes())
                .map_err(|err| token_bin_error("write label", &err))?;
        }
        self.written_records = self.written_records.saturating_add(1);
        Ok(())
    }

    /// Verify that `written_records == header.num_records` and flush the stream.
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_TOKEN_BIN`] if the written record count does not match `header.num_records`.
    pub fn finish(mut self) -> Result<(), String> {
        if self.written_records != self.header.num_records {
            return Err(format!(
                "{ERR_INVALID_TOKEN_BIN}: wrote {} records but header declares {}",
                self.written_records, self.header.num_records
            ));
        }
        self.writer
            .flush()
            .map_err(|err| token_bin_error("flush", &err))
    }
}

/// Pre-tokenized binary dataset (`u32` tokens + `f32` features + `u32` labels) with indexed random access and bounded-window streaming (`docs/design/training_and_quant.md` §4.6).
#[derive(Debug)]
pub struct TokenBinDataset {
    path: PathBuf,
    header: TokenBinHeader,
}

impl TokenBinDataset {
    /// Open and validate a [`TokenBinDataset`] file on disk without loading the records into memory.
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_TOKEN_BIN`] if the header or file length is invalid.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let mut file = File::open(&path_buf).map_err(|err| token_bin_error("open file", &err))?;
        let mut hdr_bytes = [0_u8; TOKEN_BIN_HEADER_BYTES];
        file.read_exact(&mut hdr_bytes)
            .map_err(|err| token_bin_error("read header", &err))?;
        let header = TokenBinHeader::from_bytes(&hdr_bytes)?;

        let metadata = file
            .metadata()
            .map_err(|err| token_bin_error("read file metadata", &err))?;
        let expected_len = (TOKEN_BIN_HEADER_BYTES as u64).saturating_add(
            header
                .num_records
                .saturating_mul(header.record_byte_len() as u64),
        );
        if metadata.len() != expected_len {
            return Err(format!(
                "{ERR_INVALID_TOKEN_BIN}: file length {} != expected {expected_len}",
                metadata.len()
            ));
        }

        Ok(Self {
            path: path_buf,
            header,
        })
    }

    /// Validated file header.
    #[must_use]
    pub const fn header(&self) -> TokenBinHeader {
        self.header
    }

    /// Read a single [`TokenBinRecord`] at zero-based `record_idx` by seeking directly to its offset.
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_TOKEN_BIN`] if `record_idx >= header.num_records` or I/O fails.
    pub fn read_record(&self, record_idx: u64) -> Result<TokenBinRecord, String> {
        if record_idx >= self.header.num_records {
            return Err(format!(
                "{ERR_INVALID_TOKEN_BIN}: record {record_idx} >= num_records {}",
                self.header.num_records
            ));
        }
        let mut file = File::open(&self.path).map_err(|err| token_bin_error("open file", &err))?;
        let offset = (TOKEN_BIN_HEADER_BYTES as u64)
            .saturating_add(record_idx.saturating_mul(self.header.record_byte_len() as u64));
        file.seek(SeekFrom::Start(offset))
            .map_err(|err| token_bin_error("seek to record", &err))?;

        let mut token_ids = Vec::with_capacity(self.header.tokens_per_record as usize);
        let mut features = Vec::with_capacity(self.header.features_per_record as usize);
        let mut labels = Vec::with_capacity(self.header.labels_per_record as usize);

        let mut buf4 = [0_u8; 4];
        for _ in 0..self.header.tokens_per_record {
            file.read_exact(&mut buf4)
                .map_err(|err| token_bin_error("read token id", &err))?;
            token_ids.push(u32::from_le_bytes(buf4));
        }
        for _ in 0..self.header.features_per_record {
            file.read_exact(&mut buf4)
                .map_err(|err| token_bin_error("read feature", &err))?;
            features.push(f32::from_le_bytes(buf4));
        }
        for _ in 0..self.header.labels_per_record {
            file.read_exact(&mut buf4)
                .map_err(|err| token_bin_error("read label", &err))?;
            labels.push(u32::from_le_bytes(buf4));
        }

        Ok(TokenBinRecord {
            token_ids,
            features,
            labels,
        })
    }

    /// Stream all records in deterministic shuffled order for `epoch` using `job_seed` (`fast_rands::RomuDuoJrRand`).
    ///
    /// # Errors
    /// Returns [`ERR_INVALID_TOKEN_BIN`] if any record read fails.
    pub fn read_shuffled_epoch(
        &self,
        job_seed: u64,
        epoch: u64,
    ) -> Result<Vec<TokenBinRecord>, String> {
        let mut indices: Vec<u64> = (0..self.header.num_records).collect();
        let mut rng = JobSeededRng::from_job_seed(job_seed, epoch);
        rng.shuffle_slice(&mut indices);

        let mut out = Vec::with_capacity(indices.len());
        for idx in indices {
            out.push(self.read_record(idx)?);
        }
        Ok(out)
    }
}
