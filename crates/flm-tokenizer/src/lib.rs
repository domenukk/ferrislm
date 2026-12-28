#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use flm_common::{Error, Result};

// Internal modules: public paths with crate-visible items, so the tokenizer internals stay
// unexported while keeping each concern in its own file.
pub mod added_tokens;
pub mod arena;
pub mod json_io;
pub mod merge_table;
pub mod metaspace;
pub mod pre_tokenizer;
pub mod trie;
pub mod workspace;

pub mod audio;
pub mod bpe;
/// Constants, common traits, and default token sets for BPE tokenizers.
pub mod bpe_constants;
pub mod byte_table;
/// Chat template rendering, dialect selection, and tool-call formatting.
pub mod chat_template;
/// Dialect-specific chat template rendering and model-type mapping.
pub mod chat_template_dialects;
/// Jinja2 subset chat template renderer for HuggingFace checkpoints.
pub mod chat_template_jinja;
/// Control-token markers and delimiter sanitization for chat templates.
pub mod chat_template_markers;
/// Compiled `md-tmpl` chat template definitions.
pub mod chat_template_md_tmpl;
mod chat_template_message;
/// Ollama Go-template chat template renderer.
pub mod chat_template_ollama;
/// Checkpoint chat template source discovery and validation.
pub mod chat_template_source;
mod chat_template_tool_spec;
pub mod config;
pub mod flmtok;
/// Streaming header-only GGUF v2/v3 tokenizer metadata reader and loader.
pub mod gguf_vocab;
pub mod multimodal_plan;
pub mod normalizer;
pub mod plan;
pub mod processor;
pub mod rwkv_trie;
pub mod schema;
pub mod special_tokens;
pub mod stream;
pub mod unigram;
mod unigram_encode;
pub mod vad;
pub mod video;
pub mod wordpiece;

pub use added_tokens::{AddedToken, AddedTokenFlags, AddedTokenIndex, AddedTokenMatch};
pub use arena::TokenByteArena;
pub use audio::{
    DEFAULT_AUDIO_PAD_TOKEN_ID, DEFAULT_N_MELS, DecodedAudio, HOP_LENGTH_SAMPLES_16K, LogMelConfig,
    N_FFT_16K, TARGET_SAMPLE_RATE_HZ, WINDOW_SIZE_SAMPLES_16K, build_mel_filterbank,
    compute_log_mel_spectrogram, decode_and_inject_audio_into_prompt_plan, decode_pcm_f32_le,
    decode_pcm16_le, decode_wav_or_pcm, resample_linear, resample_to_16khz,
};
pub use bpe::{AsciiFastTable, BpeTokenizer, Tokenizer, json_keys};
pub use chat_template::{
    ChatMessage, ChatRole, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource, ContentPart,
    HarmonyReasoningEffort, IntoMessageContent, TEMPLATE_SOURCE_FS_READS, ThinkingOption,
    ToolCallFormat, ToolCallParameter, ToolSpec, UnknownChatTemplate, clear_template_fs_cache,
    convert_ollama_go_template_to_md_tmpl, format_tool_call, format_tool_call_parameters,
    format_tool_observation, preload_template_sources_at_mount, read_template_file_cached,
    reset_template_source_fs_reads_total, template_source_fs_reads_total,
};
pub use config::{AddedTokenInfo, TokenizerConfig, TokenizerSource};
pub use flmtok::{compile_flmtok_in_dir, compute_source_digest, deserialize_bpe, serialize_bpe};
pub use gguf_vocab::{
    GgufChatTemplateAndArch, GgufTokenizerMetadata, clear_gguf_chat_template_cache,
    find_primary_gguf_path, load_tokenizer_from_gguf_bytes, load_tokenizer_from_gguf_file,
    load_tokenizer_from_gguf_metadata, load_tokenizer_from_gguf_reader,
    read_gguf_chat_template_and_arch, read_gguf_chat_template_and_arch_from_bytes,
    read_gguf_chat_template_and_arch_from_reader, read_gguf_tokenizer_metadata_from_bytes,
    read_gguf_tokenizer_metadata_from_file, read_gguf_tokenizer_metadata_from_reader,
};
pub use metaspace::{MetaspaceRule, PrependScheme};
pub use multimodal_plan::{
    DEFAULT_AUDIO_GRID, DEFAULT_IMAGE_GRID, DEFAULT_VIDEO_GRID, DecodeTokenFn, EncodeTokenFn,
    ModalityDelimiters, MultimodalConfigTokens, PendingMediaAttachment,
    ResolvedMultimodalDelimiters, SENTINEL_PREFIX, SENTINEL_SUFFIX,
    lower_sentinel_rendered_prompt_to_plan,
    lower_sentinel_rendered_prompt_to_plan_with_first_span_options,
    replace_inline_media_markers_in_text, sentinel_for_index, splice_media_at_placeholder_tokens,
    substitute_inline_media_markers_in_messages, substitute_media_parts_with_sentinels,
    text_has_inline_media_marker,
};
pub use normalizer::Normalizer;
pub use plan::{
    FNV_OFFSET_BASIS_64, FNV_PRIME_64, MediaGrid, MediaKind, MediaRef, MediaSlot, MediaSlotId,
    MediaSource, PlanSegment, PositionPlan, PrefixHash, PromptPlan,
};
pub use pre_tokenizer::{
    PreTokenizerKind, PreTokens, ScalarPreTokens, pre_tokens, pre_tokens_scalar,
};
pub use processor::{
    AudioProcessorConfig, FamilyLayoutTokens, ImageProcessorConfig, MediaDims, MediaProcessorKind,
    ProcessorConfig, ResampleFilter, VideoSamplingPolicy, layout, layout_media,
    layout_media_with_tokens, layout_repeat, layout_repeat_with_tokens, layout_video_repeat,
    layout_video_repeat_with_tokens, layout_with_tokens, linspace_indices, media_grid,
    smart_resize,
};
pub use rwkv_trie::RwkvTrieTokenizer;
pub use schema::{
    AddedTokenEntry, BpeModelConfig, ByteLevelConfig, DecoderConfig, DigitsConfig, MergeRule,
    MetaspaceConfig, ModelConfig, NormalizerConfig, PatternConfig, PostProcessorConfig,
    PreTokenizerConfig, RwkvModelConfig, SplitPreTokenizerConfig, TokenizerJson,
    UnigramModelConfig, WordPieceModelConfig,
};
pub use special_tokens::{ResolvedSpecialTokens, SpecialTokenResolver, VocabLookup};
pub use stream::Utf8StreamDecoder;
pub use trie::{CompactTrieNode, PopcountTrie, TeddyPrefilter};
pub use unigram::{MODEL_TYPE, UnigramTokenizer};
pub use vad::{
    AcousticVadState, DEFAULT_VAD_BARGE_IN_CONSECUTIVE_FRAMES, DEFAULT_VAD_BARGE_IN_THRESHOLD_DB,
    DEFAULT_VAD_SILENCE_THRESHOLD_MS, DEFAULT_VAD_SPEECH_THRESHOLD_DB, StreamingSpeechChunker,
    VAD_MIN_WAVEFORM_BAR_HEIGHT, VAD_SILENCE_FLOOR_DB, VAD_WAVEFORM_BAR_COUNT, VadConfig,
    VadFrameMetrics, clean_text_for_speech, compute_rms_db_i16, compute_waveform_bars_i16,
    compute_zero_crossing_rate_i16, decode_pcm16_le_to_i16, detect_speech_band_activity_i16,
    split_speech_sentences,
};
pub use video::*;
pub use wordpiece::{WordPieceConfig, WordPieceTokenizer};
pub use workspace::{
    ArenaSymbol, DecodeOptions, EncodeOptions, EncodeScratch, PackedMergeCandidate, SliceTokenSink,
    SymbolPos, TokenSink, with_thread_local_scratch,
};

const EXT_FLMTOK: &str = "flmtok";
const EXT_GGUF: &str = "gguf";

/// Load a tokenizer automatically from `tokenizer.flmtok` or `tokenizer.json` by inspecting its model architecture (`BPE` vs `Unigram`).
///
/// # Errors
/// Returns [`Error::Config`] if loading or parsing fails.
pub fn load_tokenizer_from_file(path: impl AsRef<Path>) -> Result<Arc<dyn Tokenizer>> {
    let path = path.as_ref();
    if path.is_dir() {
        return load_tokenizer_from_dir(path);
    }
    if path.extension().is_some_and(|e| e == EXT_FLMTOK) {
        let parent = path.parent().unwrap_or_else(|| Path::new(""));
        let expected_digest = match compute_source_digest(parent) {
            Ok(digest) => Some(digest),
            Err(err) => {
                tracing::debug!(dir = %parent.display(), error = %err, "compute_source_digest unavailable for .flmtok parent directory");
                None
            }
        };
        let tok = BpeTokenizer::from_flmtok_file(path, expected_digest)?;
        return Ok(Arc::new(tok));
    }
    if path.extension().is_some_and(|e| e == EXT_GGUF) {
        let source = TokenizerSource::GgufVocab(path.to_path_buf());
        return source.load();
    }
    let json = json_io::read_json(path)?;
    let parsed_schema = TokenizerJson::from_value(&json)?;

    // Hand the already parsed value to the constructor: re-opening the file would parse the
    // whole 12 MB vocabulary a second time just to learn what we already know here.
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    match parsed_schema.model {
        ModelConfig::Unigram(_) => Ok(Arc::new(UnigramTokenizer::from_json_in_dir(&json, dir)?)),
        ModelConfig::Bpe(_) => Ok(Arc::new(BpeTokenizer::from_json_in_dir(&json, dir)?)),
        ModelConfig::WordPiece(_) => {
            Ok(Arc::new(WordPieceTokenizer::from_json_in_dir(&json, dir)?))
        }
        ModelConfig::Rwkv(_) => Ok(Arc::new(RwkvTrieTokenizer::from_json_in_dir(&json, dir)?)),
    }
}

/// Load a tokenizer from an in-memory parsed `tokenizer.json` value by inspecting its model architecture (`BPE`, `Unigram`, `WordPiece`, or `RWKV`).
///
/// # Errors
/// Returns [`Error::Config`] if the schema or vocabulary is invalid.
pub fn load_tokenizer_from_json(json: &serde_json::Value) -> Result<Arc<dyn Tokenizer>> {
    let parsed_schema = TokenizerJson::from_value(json)?;
    match parsed_schema.model {
        ModelConfig::Unigram(_) => Ok(Arc::new(UnigramTokenizer::from_json(json)?)),
        ModelConfig::Bpe(_) => Ok(Arc::new(BpeTokenizer::from_json(json)?)),
        ModelConfig::WordPiece(_) => Ok(Arc::new(WordPieceTokenizer::from_json(json)?)),
        ModelConfig::Rwkv(_) => Ok(Arc::new(RwkvTrieTokenizer::from_json(json)?)),
    }
}

/// Load a tokenizer from a directory containing `tokenizer.flmtok` (preferred) or `tokenizer.json`
/// and optional `tokenizer_config.json`.
///
/// If `tokenizer.flmtok` is present, source SHA-256 digest validation against companion JSONs
/// is strictly enforced: a digest mismatch causes a hard [`Error::Config`] error without silent rebuild.
/// If `tokenizer.flmtok` is absent, loading falls back to `tokenizer.json` or `.gguf`.
///
/// # Errors
/// Returns [`Error::Config`] if no valid tokenizer file is found or if parsing / validation fails.
pub fn load_tokenizer_from_dir(dir: impl AsRef<Path>) -> Result<Arc<dyn Tokenizer>> {
    let dir = dir.as_ref();
    let flmtok_path = dir.join(bpe_constants::filenames::TOKENIZER_FLMTOK);
    if flmtok_path.exists() {
        let expected_digest = compute_source_digest(dir)?;
        let tok = BpeTokenizer::from_flmtok_file(&flmtok_path, Some(expected_digest))?;
        return Ok(Arc::new(tok));
    }

    let tokenizer_path = dir.join(bpe_constants::filenames::TOKENIZER_JSON);
    if tokenizer_path.exists() {
        return load_tokenizer_from_file(&tokenizer_path);
    }

    match TokenizerSource::discover(dir) {
        Ok(source) => source.load(),
        Err(err) => {
            tracing::debug!(dir = %dir.display(), error = %err, "no tokenizer source discovered in directory");
            Err(Error::Config(format!(
                "{} not found in {}",
                bpe_constants::filenames::TOKENIZER_JSON,
                dir.display()
            )))
        }
    }
}
