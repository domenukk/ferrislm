#![forbid(unsafe_code)]
//! Selective per-device safetensors and split-GGUF shard filtering for distributed layer-range pipelines.
//!
//! Enables worker, head, and thin-coordinator phones to download only essential companion
//! metadata/tokenizer artefacts plus the exact `.safetensors` or split `.gguf` shard files
//! required by their assigned decoder layer range, including layer-scoped `qwen4exp`
//! `per_layer_token_embd` n-gram tables.

#[cfg(not(target_arch = "wasm32"))]
mod gguf_probe;
#[cfg(test)]
mod tests;

use std::{collections::BTreeSet, fmt};

use flm_safetensors::{
    FILE_SAFETENSORS_INDEX, parse_split_gguf_filename, select_safetensors_shards,
};
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gguf_probe::filter_split_gguf_entries_via_range;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{
    error::{HubError, Result},
    types::{RepoTreeEntry, validate_relative_path},
};

/// Initial HTTP `Range` byte window (`256 KiB`) for probing a split `.gguf` shard header.
pub const INITIAL_GGUF_HEADER_PROBE_BYTES: u64 = 256 * 1024;
/// Maximum HTTP `Range` byte window (`16 MiB`) for probing a split `.gguf` shard header.
pub const MAX_GGUF_HEADER_PROBE_BYTES: u64 = 16 * 1024 * 1024;
/// Default zero-based `qwen4exp` (`Qwen 3.8 Flash Next`) PLE injection layer (`blk.1`, 1-based `[2]`).
pub const DEFAULT_PLE_LAYER_INDEX: usize = 1;
/// Default zero-based `ple_layers` set when not explicitly overridden (`&[1]`).
pub const DEFAULT_PLE_LAYERS: &[usize] = &[DEFAULT_PLE_LAYER_INDEX];
/// Maximum zero-based decoder layer index tracked by [`ShardLayerFilter::with_ple_layers`] (`255`).
pub const MAX_PLE_LAYER_INDEX: usize = PLE_MASK_WORDS * PLE_MASK_WORD_BITS - 1;

const PLE_MASK_WORDS: usize = 4;
const PLE_MASK_WORD_BITS: usize = 64;
const PRIMARY_GGUF_SHARD_INDEX: usize = 1;

const RANGE_SEPARATOR: &str = "..";
const INCLUSIVE_RANGE_PREFIX: char = '=';
const PLE_CSV_SEPARATOR: char = ',';
const SAFETENSORS_SUFFIX: &str = ".safetensors";

/// Essential non-weight companion filenames always retained for every shard role.
const ALWAYS_COMPANION_FILENAMES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "quantize_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    FILE_SAFETENSORS_INDEX,
];

/// Companion preprocessor filenames retained only on roles with `includes_embed() == true`.
const EMBED_COMPANION_FILENAMES: &[&str] = &[
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
];

const MULTIMODAL_ENCODER_PREFIXES: &[&str] = &[
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "embed_vision.",
    "model.embed_vision.",
    "audio_tower.",
    "model.audio_tower.",
    "audio_model.",
    "model.audio_model.",
    "embed_audio.",
    "model.embed_audio.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "mm_projector.",
    "model.mm_projector.",
    "vision_projection.",
    "audio_projection.",
    "v.",
    "mm.",
    "a.",
];

const MTP_MODULE_PREFIXES: &[&str] = &[
    "mtp.",
    "model.mtp.",
    "language_model.mtp.",
    "model.language_model.mtp.",
    "model.text_model.mtp.",
    "nextn.",
];

/// Tensor name segments that unambiguously identify an in-model Multi-Token Prediction (`MTP` /
/// `nextn`) layer across `DeepSeek-V3/R1`, `Qwen3-Next`/`Qwen3.5`, and `GGUF` checkpoints.
const MTP_LAYER_INDICATOR_SUBSTRS: &[&str] = &[
    ".nextn.",
    ".enorm.",
    ".hnorm.",
    ".eh_proj.",
    ".shared_head.",
    ".shared_head_norm.",
    ".shared_head_head.",
    ".pre_fc_norm_embedding.",
    ".pre_fc_norm_hidden.",
];

const DECODER_LAYER_PREFIXES: &[&str] = &[
    "language_model.model.layers.",
    "language_model.layers.",
    "model.language_model.layers.",
    "model.text_model.layers.",
    "model.decoder.layers.",
    "model.layers.",
    "backbone.layers.",
    "transformer.h.",
    "layers.",
    "blk.",
    "blocks.",
];

const NESTED_LAYERS_SEGMENT: &str = ".layers.";

/// Sparse `qwen4exp` 16-head n-gram PLE lookup table (`per_layer_token_embd`, ~28.8 GiB `Q4_0`),
/// needed strictly on `ShardRole::Full` or nodes whose range intersects `effective_ple_layers`.
const SPARSE_PLE_TABLE_SUBSTRS: &[&str] = &["per_layer_token_embd"];

/// Dense all-layer PLE tensors (`Gemma-4` `embed_tokens_per_layer`), required by every node that
/// executes at least one decoder layer (`Full`, `Head`, `Worker`).
const ALL_LAYER_PLE_SUBSTRS: &[&str] = &[
    "embed_tokens_per_layer",
    "per_layer_model_projection",
    "per_layer_projection_norm",
];

const UNTIED_EMBED_SUBSTRS: &[&str] = &["embed_positions", "position_embd", "token_types", ".wpe."];
const UNTIED_EMBED_PREFIXES: &[&str] = &["wpe."];

const TIEABLE_EMBED_SUBSTRS: &[&str] = &[
    "embed_tokens",
    "tok_embeddings",
    "word_embeddings",
    "token_embd",
    ".wte.",
];
const TIEABLE_EMBED_PREFIXES: &[&str] = &["wte."];

const HEAD_AND_NORM_SUBSTRS: &[&str] = &["lm_head", "final_layernorm", ".output_norm.", ".ln_f."];
const HEAD_AND_NORM_PREFIXES: &[&str] = &[
    "output.weight",
    "output.scales",
    "output.biases",
    "output.bias",
    "model.norm.",
    "language_model.model.norm.",
    "model.language_model.norm.",
    "model.text_model.norm.",
    "output_norm.",
    "ln_f.",
    "backbone.norm_f.",
    "transformer.ln_f.",
];
const HEAD_AND_NORM_EXACT: &[&str] = &["output_norm", "norm.weight", "norm.bias"];

/// Compact `Copy` 256-layer bitset encoding sparse PLE injection layers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
enum PleLayerMask {
    /// Implicit default (`[1]`, i.e. zero-based `blk.1`).
    #[default]
    DefaultSingleLayer1,
    /// Explicit caller-configured zero-based layer indices in `0..=255`.
    Explicit([u64; PLE_MASK_WORDS]),
}

impl PleLayerMask {
    const fn is_default(&self) -> bool {
        matches!(self, Self::DefaultSingleLayer1)
    }

    const fn word_at(words: [u64; PLE_MASK_WORDS], word_idx: usize) -> u64 {
        let [w0, w1, w2, w3] = words;
        match word_idx {
            0 => w0,
            1 => w1,
            2 => w2,
            3 => w3,
            _ => 0,
        }
    }

    fn from_iter<I: IntoIterator<Item = usize>>(layers: I) -> Self {
        let mut words = [0_u64; PLE_MASK_WORDS];
        for layer in layers {
            let word_idx = layer.div_euclid(PLE_MASK_WORD_BITS);
            let bit_idx = layer.rem_euclid(PLE_MASK_WORD_BITS);
            if let Some(slot) = words.get_mut(word_idx) {
                *slot |= 1_u64 << bit_idx;
            }
        }
        Self::Explicit(words)
    }

    const fn contains(self, layer: usize) -> bool {
        match self {
            Self::DefaultSingleLayer1 => layer == DEFAULT_PLE_LAYER_INDEX,
            Self::Explicit(words) => {
                let word_idx = layer.div_euclid(PLE_MASK_WORD_BITS);
                let bit_idx = layer.rem_euclid(PLE_MASK_WORD_BITS);
                (Self::word_at(words, word_idx) & (1_u64 << bit_idx)) != 0
            }
        }
    }

    const fn intersects_range(self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        match self {
            Self::DefaultSingleLayer1 => {
                DEFAULT_PLE_LAYER_INDEX >= start && DEFAULT_PLE_LAYER_INDEX < end
            }
            Self::Explicit(words) => {
                let capped_end = if end > MAX_PLE_LAYER_INDEX + 1 {
                    MAX_PLE_LAYER_INDEX + 1
                } else {
                    end
                };
                let mut idx = start;
                while idx < capped_end {
                    let word_idx = idx.div_euclid(PLE_MASK_WORD_BITS);
                    let bit_idx = idx.rem_euclid(PLE_MASK_WORD_BITS);
                    if (Self::word_at(words, word_idx) & (1_u64 << bit_idx)) != 0 {
                        return true;
                    }
                    idx += 1;
                }
                false
            }
        }
    }

    fn to_vec(self) -> Vec<usize> {
        match self {
            Self::DefaultSingleLayer1 => vec![DEFAULT_PLE_LAYER_INDEX],
            Self::Explicit(words) => {
                let mut out = Vec::new();
                for (word_idx, &word) in words.iter().enumerate() {
                    if word == 0 {
                        continue;
                    }
                    for bit in 0..PLE_MASK_WORD_BITS {
                        if (word & (1_u64 << bit)) != 0 {
                            out.push(word_idx * PLE_MASK_WORD_BITS + bit);
                        }
                    }
                }
                out
            }
        }
    }
}

impl Serialize for PleLayerMask {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_vec().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PleLayerMask {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let layers = Vec::<usize>::deserialize(deserializer)?;
        Ok(Self::from_iter(layers))
    }
}

/// Pipeline role governing whether embeddings, PLE tables, and LM head shards are pulled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardRole {
    /// Complete single-node checkpoint retaining all layers, embeddings, PLE tables, MTP, and head.
    Full,
    /// Layer-range worker serving `[start, end)` without embeddings, multimodal encoders, or LM head.
    Worker,
    /// Pipeline head node serving `[start, end)` plus token embeddings, final norm, and LM head.
    Head,
    /// Thin coordinator node (`0..0` decoder layers) holding only embeddings, final norm, and LM head.
    CoordinatorOnly,
}

impl fmt::Display for ShardRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Full => "full",
            Self::Worker => "worker",
            Self::Head => "head",
            Self::CoordinatorOnly => "coordinator_only",
        };
        f.write_str(label)
    }
}

/// Selective decoder layer-range and role filter for partial-disk sharded safetensors/GGUF pulls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShardLayerFilter {
    /// Inclusive starting decoder layer index.
    pub start: usize,
    /// Exclusive ending decoder layer index.
    pub end: usize,
    /// Node role determining embedding, multimodal, PLE, and LM head shard inclusion.
    pub role: ShardRole,
    /// Zero-based decoder layers requiring `per_layer_token_embd` (defaults to `[1]`).
    #[serde(default, skip_serializing_if = "PleLayerMask::is_default")]
    ple_layers: PleLayerMask,
}

impl ShardLayerFilter {
    /// Construct and validate a [`ShardLayerFilter`] with default `ple_layers` (`[1]`).
    ///
    /// # Errors
    /// Returns [`HubError::InvalidManifest`] if `role == CoordinatorOnly` with a non-`0..0` range
    /// or if `start >= end` for [`ShardRole::Worker`] or [`ShardRole::Head`].
    pub fn new(start: usize, end: usize, role: ShardRole) -> Result<Self> {
        let filter = Self {
            start,
            end,
            role,
            ple_layers: PleLayerMask::DefaultSingleLayer1,
        };
        filter.validate()?;
        Ok(filter)
    }

    /// Construct a [`ShardRole::Full`] filter retaining every tensor and `per_layer_token_embd`.
    #[must_use]
    pub const fn full() -> Self {
        Self {
            start: 0,
            end: usize::MAX,
            role: ShardRole::Full,
            ple_layers: PleLayerMask::DefaultSingleLayer1,
        }
    }

    /// Construct a validated [`ShardRole::Worker`] filter for `[start, end)`.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidManifest`] if `start >= end`.
    pub fn worker(start: usize, end: usize) -> Result<Self> {
        Self::new(start, end, ShardRole::Worker)
    }

    /// Construct a validated [`ShardRole::Head`] filter for `[start, end)`.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidManifest`] if `start >= end`.
    pub fn head(start: usize, end: usize) -> Result<Self> {
        Self::new(start, end, ShardRole::Head)
    }

    /// Construct a thin [`ShardRole::CoordinatorOnly`] filter (`0..0` local decoder layers).
    #[must_use]
    pub const fn coordinator_only() -> Self {
        Self {
            start: 0,
            end: 0,
            role: ShardRole::CoordinatorOnly,
            ple_layers: PleLayerMask::DefaultSingleLayer1,
        }
    }

    /// Overrides the zero-based decoder layers that consume `per_layer_token_embd` (`qwen4exp` PLE).
    ///
    /// When not called, defaults to [`DEFAULT_PLE_LAYERS`] (`&[1]`, i.e. 0-based `blk.1`).
    #[must_use]
    pub fn with_ple_layers<I: IntoIterator<Item = usize>>(mut self, ple_layers: I) -> Self {
        self.ple_layers = PleLayerMask::from_iter(ple_layers);
        self
    }

    /// Parses a comma-separated zero-based layer list (e.g. `"1"` or `"1,5,9"`) for `--ple-layers`.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidManifest`] on malformed integers or indices `> MAX_PLE_LAYER_INDEX`.
    pub fn parse_ple_layers_csv(raw: &str) -> Result<Vec<usize>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = BTreeSet::new();
        for token in trimmed.split(PLE_CSV_SEPARATOR) {
            let part = token.trim();
            if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
                return Err(HubError::InvalidManifest {
                    reason: format!(
                        "invalid PLE layer index '{part}' in '{raw}': expected comma-separated non-negative integers"
                    ),
                });
            }
            let idx = part
                .parse::<usize>()
                .map_err(|err| HubError::InvalidManifest {
                    reason: format!("invalid PLE layer index '{part}': {err}"),
                })?;
            if idx > MAX_PLE_LAYER_INDEX {
                return Err(HubError::InvalidManifest {
                    reason: format!(
                        "PLE layer index {idx} exceeds maximum supported index {MAX_PLE_LAYER_INDEX}"
                    ),
                });
            }
            out.insert(idx);
        }
        Ok(out.into_iter().collect())
    }

    /// Returns the sorted zero-based decoder layer indices consuming `per_layer_token_embd`.
    #[must_use]
    pub fn effective_ple_layers(&self) -> Vec<usize> {
        self.ple_layers.to_vec()
    }

    /// Returns `true` when `layer_idx` is one of this filter's effective PLE injection layers.
    #[must_use]
    pub const fn is_ple_layer(&self, layer_idx: usize) -> bool {
        self.ple_layers.contains(layer_idx)
    }

    /// Returns `true` when this role/range must download `per_layer_token_embd`.
    ///
    /// Always `true` for [`ShardRole::Full`], `false` for [`ShardRole::CoordinatorOnly`], and
    /// `true` for [`ShardRole::Head`] / [`ShardRole::Worker`] iff `[start, end)` contains at least
    /// one layer in [`Self::effective_ple_layers`].
    #[must_use]
    pub const fn includes_ple_table(&self) -> bool {
        match self.role {
            ShardRole::Full => true,
            ShardRole::CoordinatorOnly => false,
            ShardRole::Head | ShardRole::Worker => {
                self.ple_layers.intersects_range(self.start, self.end)
            }
        }
    }

    /// Returns `true` when this filter executes at least one local decoder layer.
    #[must_use]
    pub const fn has_active_layers(&self) -> bool {
        match self.role {
            ShardRole::Full => true,
            ShardRole::CoordinatorOnly => false,
            ShardRole::Head | ShardRole::Worker => self.start < self.end,
        }
    }

    /// Validate that `[start, end)` is well-formed for `role`.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidManifest`] on invalid bounds.
    pub fn validate(&self) -> Result<()> {
        match self.role {
            ShardRole::Full => Ok(()),
            ShardRole::CoordinatorOnly => {
                if self.start != 0 || self.end != 0 {
                    return Err(HubError::InvalidManifest {
                        reason: format!(
                            "coordinator_only shard filter requires layer range '0..0', got '{}..{}'",
                            self.start, self.end
                        ),
                    });
                }
                Ok(())
            }
            ShardRole::Worker | ShardRole::Head => {
                if self.start >= self.end {
                    return Err(HubError::InvalidManifest {
                        reason: format!(
                            "{} shard filter requires start < end, got '{}..{}'",
                            self.role, self.start, self.end
                        ),
                    });
                }
                Ok(())
            }
        }
    }

    /// Parse a half-open `"start..end"` layer range specification paired with `role`.
    ///
    /// Allows `"0..0"` when `role == ShardRole::CoordinatorOnly`; requires `start < end` for
    /// `Head`/`Worker`; accepts `"*"` or valid `"start..end"` for `Full`.
    ///
    /// # Errors
    /// Returns [`HubError::InvalidManifest`] if `layers` is malformed or violates `role` bounds.
    pub fn parse_spec(layers: &str, role: ShardRole) -> Result<Self> {
        let trimmed = layers.trim();
        if role == ShardRole::Full && trimmed == "*" {
            return Ok(Self::full());
        }
        let Some((raw_start, raw_end)) = trimmed.split_once(RANGE_SEPARATOR) else {
            return Err(HubError::InvalidManifest {
                reason: format!("invalid shard layer range '{layers}': expected 'start..end'"),
            });
        };
        if raw_end.starts_with(INCLUSIVE_RANGE_PREFIX) {
            return Err(HubError::InvalidManifest {
                reason: format!(
                    "invalid shard layer range '{layers}': use half-open 'start..end' notation"
                ),
            });
        }
        if raw_start.is_empty()
            || raw_end.is_empty()
            || !raw_start.bytes().all(|b| b.is_ascii_digit())
            || !raw_end.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(HubError::InvalidManifest {
                reason: format!(
                    "invalid shard layer range '{layers}': bounds must be non-negative integers"
                ),
            });
        }
        let start = raw_start
            .parse::<usize>()
            .map_err(|err| HubError::InvalidManifest {
                reason: format!("invalid shard start layer '{raw_start}': {err}"),
            })?;
        let end = raw_end
            .parse::<usize>()
            .map_err(|err| HubError::InvalidManifest {
                reason: format!("invalid shard end layer '{raw_end}': {err}"),
            })?;
        Self::new(start, end, role)
    }

    /// Returns `true` if token embeddings and multimodal preprocessor/encoder artefacts are kept.
    #[must_use]
    pub const fn includes_embed(&self) -> bool {
        matches!(
            self.role,
            ShardRole::Full | ShardRole::Head | ShardRole::CoordinatorOnly
        )
    }

    /// Returns `true` if the final normalization layer and LM head shards are kept.
    #[must_use]
    pub const fn includes_head(&self) -> bool {
        matches!(
            self.role,
            ShardRole::Full | ShardRole::Head | ShardRole::CoordinatorOnly
        )
    }

    /// Returns `true` if decoder layer `idx` falls inside `[start, end)`.
    #[must_use]
    pub const fn is_layer_active(&self, idx: usize) -> bool {
        match self.role {
            ShardRole::Full => true,
            ShardRole::CoordinatorOnly => false,
            ShardRole::Worker | ShardRole::Head => idx >= self.start && idx < self.end,
        }
    }

    /// Returns the count of active decoder layers within `0..num_layers`.
    #[must_use]
    pub const fn active_layer_count(&self, num_layers: usize) -> usize {
        if matches!(self.role, ShardRole::Full) {
            return num_layers;
        }
        let capped_end = if self.end < num_layers {
            self.end
        } else {
            num_layers
        };
        capped_end.saturating_sub(self.start)
    }

    /// Returns `true` if a safetensors or GGUF shard containing `tensor_name` is required for this filter.
    #[must_use]
    pub fn is_tensor_required(&self, tensor_name: &str) -> bool {
        self.is_tensor_required_with_mtp_context(tensor_name, None, None)
    }

    /// Returns `true` if `tensor_name` is required given a known trunk decoder `total_layers`
    /// count (classifying any layer index `>= total_layers` as a head-owned `MTP` / `nextn` layer).
    #[must_use]
    pub fn is_tensor_required_for_model(&self, tensor_name: &str, total_layers: usize) -> bool {
        self.is_tensor_required_with_mtp_context(tensor_name, None, Some(total_layers))
    }

    /// Returns `true` if `tensor_name` is required given pre-discovered `mtp_layer_indices` and/or
    /// known trunk `total_layers`.
    #[must_use]
    pub fn is_tensor_required_with_mtp_context(
        &self,
        tensor_name: &str,
        mtp_layer_indices: Option<&BTreeSet<usize>>,
        total_layers: Option<usize>,
    ) -> bool {
        if self.role == ShardRole::Full {
            return true;
        }
        if matches_any_prefix(tensor_name, MULTIMODAL_ENCODER_PREFIXES) {
            return self.includes_embed();
        }
        if is_mtp_tensor_name(tensor_name, mtp_layer_indices, total_layers) {
            return self.includes_head();
        }
        if let Some(layer_idx) = parse_decoder_layer_index(tensor_name) {
            return self.is_layer_active(layer_idx);
        }
        if matches_any_substr(tensor_name, SPARSE_PLE_TABLE_SUBSTRS) {
            return self.includes_ple_table();
        }
        if matches_any_substr(tensor_name, ALL_LAYER_PLE_SUBSTRS) {
            return self.has_active_layers();
        }
        if matches_any_substr(tensor_name, UNTIED_EMBED_SUBSTRS)
            || matches_any_prefix(tensor_name, UNTIED_EMBED_PREFIXES)
        {
            return self.includes_embed();
        }
        if matches_any_substr(tensor_name, TIEABLE_EMBED_SUBSTRS)
            || matches_any_prefix(tensor_name, TIEABLE_EMBED_PREFIXES)
        {
            return self.includes_embed() || self.includes_head();
        }
        if matches_any_substr(tensor_name, HEAD_AND_NORM_SUBSTRS)
            || matches_any_prefix(tensor_name, HEAD_AND_NORM_PREFIXES)
            || HEAD_AND_NORM_EXACT.contains(&tensor_name)
        {
            return self.includes_head();
        }
        true
    }
}

/// Scans `tensor_names` to identify every layer index (`model.layers.<N>.*` or `blk.<N>.*`) that
/// belongs to an in-model Multi-Token Prediction (`MTP` / `nextn`) module rather than the base
/// decoder stack.
#[must_use]
pub fn detect_mtp_layer_indices<'a, I>(
    tensor_names: I,
    total_layers: Option<usize>,
) -> BTreeSet<usize>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut mtp_indices = BTreeSet::new();
    for name in tensor_names {
        if matches_any_prefix(name, MULTIMODAL_ENCODER_PREFIXES)
            || matches_any_prefix(name, MTP_MODULE_PREFIXES)
        {
            continue;
        }
        if let Some(layer_idx) = parse_decoder_layer_index(name) {
            let exceeds_trunk = total_layers.is_some_and(|total| layer_idx >= total);
            if exceeds_trunk || matches_any_substr(name, MTP_LAYER_INDICATOR_SUBSTRS) {
                mtp_indices.insert(layer_idx);
            }
        }
    }
    mtp_indices
}

/// Returns `true` when `tensor_name` belongs to an in-model `MTP` / `nextn` predictor module
/// (`mtp.*`, `model.mtp.*`, `language_model.mtp.*`, `*.nextn.*`, or any `MTP` layer index).
#[must_use]
pub fn is_mtp_tensor_name(
    tensor_name: &str,
    mtp_layer_indices: Option<&BTreeSet<usize>>,
    total_layers: Option<usize>,
) -> bool {
    if matches_any_prefix(tensor_name, MULTIMODAL_ENCODER_PREFIXES) {
        return false;
    }
    if matches_any_prefix(tensor_name, MTP_MODULE_PREFIXES)
        || matches_any_substr(tensor_name, MTP_LAYER_INDICATOR_SUBSTRS)
    {
        return true;
    }
    if let Some(layer_idx) = parse_decoder_layer_index(tensor_name) {
        if total_layers.is_some_and(|total| layer_idx >= total) {
            return true;
        }
        if mtp_layer_indices.is_some_and(|set| set.contains(&layer_idx)) {
            return true;
        }
    }
    false
}

fn parse_leading_layer_index(after_prefix: &str, tensor_name: &str) -> Option<usize> {
    let digit_len = after_prefix.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 || after_prefix.as_bytes().get(digit_len) != Some(&b'.') {
        return None;
    }
    let digits = after_prefix.get(..digit_len)?;
    match digits.parse::<usize>() {
        Ok(layer_idx) => Some(layer_idx),
        Err(err) => {
            tracing::debug!(%err, tensor_name, "layer index segment overflowed usize");
            None
        }
    }
}

fn parse_decoder_layer_index(tensor_name: &str) -> Option<usize> {
    for &prefix in DECODER_LAYER_PREFIXES {
        if let Some(rest) = tensor_name.strip_prefix(prefix)
            && let Some(idx) = parse_leading_layer_index(rest, tensor_name)
        {
            return Some(idx);
        }
    }
    if let Some((_, rest)) = tensor_name.split_once(NESTED_LAYERS_SEGMENT) {
        return parse_leading_layer_index(rest, tensor_name);
    }
    None
}

fn matches_any_prefix(name: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|&pfx| name.starts_with(pfx))
}

fn matches_any_substr(name: &str, substrs: &[&str]) -> bool {
    substrs.iter().any(|&sub| name.contains(sub))
}

pub(crate) fn is_embed_companion_filename(file_name: &str) -> bool {
    EMBED_COMPANION_FILENAMES
        .iter()
        .any(|&allowed| file_name.eq_ignore_ascii_case(allowed))
}

fn is_retained_companion_file(path: &str, includes_embed: bool) -> bool {
    if path.contains('/') {
        return false;
    }
    if ALWAYS_COMPANION_FILENAMES
        .iter()
        .any(|&allowed| path.eq_ignore_ascii_case(allowed))
    {
        return true;
    }
    includes_embed && is_embed_companion_filename(path)
}

/// Filter a repository file list using `model.safetensors.index.json` so only essential companion
/// files and the exact `.safetensors` shards required for `filter` are retained.
///
/// # Errors
/// Returns [`HubError::PathTraversal`] if a retained path is unsafe, or
/// [`HubError::InvalidManifest`] if `filter` is invalid, `index_json` cannot be parsed, zero
/// shards match `filter`, or a required shard declared in `index_json` is absent from `repo_files`.
pub fn filter_repo_files_for_shard(
    repo_files: &[String],
    index_json: &str,
    filter: ShardLayerFilter,
) -> Result<Vec<String>> {
    filter_repo_files_for_shard_with_total_layers(repo_files, index_json, filter, None)
}

/// Filter repository files using `model.safetensors.index.json` and an optional trunk layer count.
///
/// # Errors
/// Propagates validation and manifest errors from [`filter_repo_files_for_shard`].
pub fn filter_repo_files_for_shard_with_total_layers(
    repo_files: &[String],
    index_json: &str,
    filter: ShardLayerFilter,
    total_layers: Option<usize>,
) -> Result<Vec<String>> {
    filter.validate()?;
    let mut all_tensor_names = Vec::new();
    select_safetensors_shards(index_json, |tensor_name| {
        all_tensor_names.push(tensor_name.to_owned());
        false
    })
    .map_err(|err| HubError::InvalidManifest {
        reason: err.to_string(),
    })?;
    let mtp_layer_indices =
        detect_mtp_layer_indices(all_tensor_names.iter().map(String::as_str), total_layers);
    let selected = select_safetensors_shards(index_json, |tensor_name| {
        filter.is_tensor_required_with_mtp_context(
            tensor_name,
            Some(&mtp_layer_indices),
            total_layers,
        )
    })
    .map_err(|err| HubError::InvalidManifest {
        reason: err.to_string(),
    })?;
    if selected.shard_files.is_empty() {
        return Err(HubError::InvalidManifest {
            reason: format!(
                "shard filter {} ({}..{}) matched 0 of {} tensors in safetensors index",
                filter.role, filter.start, filter.end, selected.total_tensor_count
            ),
        });
    }

    let required_shards: BTreeSet<&str> = selected.shard_files.iter().map(String::as_str).collect();
    let mut found_shards: BTreeSet<&str> = BTreeSet::new();
    let mut seen_paths: BTreeSet<&str> = BTreeSet::new();
    let mut kept = Vec::new();

    for path in repo_files {
        let is_safetensors = path.len() > SAFETENSORS_SUFFIX.len()
            && path
                .get(path.len() - SAFETENSORS_SUFFIX.len()..)
                .is_some_and(|sfx| sfx.eq_ignore_ascii_case(SAFETENSORS_SUFFIX));
        let should_keep = if is_safetensors {
            if let Some(&matched_shard) = required_shards.get(path.as_str()) {
                found_shards.insert(matched_shard);
                true
            } else {
                false
            }
        } else {
            is_retained_companion_file(path, filter.includes_embed())
        };

        if should_keep {
            validate_relative_path(path)?;
            if seen_paths.insert(path.as_str()) {
                kept.push(path.clone());
            }
        }
    }

    for &required in &required_shards {
        if !found_shards.contains(required) {
            return Err(HubError::InvalidManifest {
                reason: format!(
                    "required safetensors shard '{required}' from index is missing in repository tree"
                ),
            });
        }
    }

    Ok(kept)
}

/// Filter validated [`RepoTreeEntry`] items using `model.safetensors.index.json` and `filter`,
/// preserving full cryptographic digests and byte sizes for resumable download.
///
/// # Errors
/// Propagates validation and manifest errors from [`filter_repo_files_for_shard`].
pub fn filter_repo_entries_for_shard(
    entries: &[RepoTreeEntry],
    index_json: &str,
    filter: ShardLayerFilter,
) -> Result<Vec<RepoTreeEntry>> {
    let repo_files: Vec<String> = entries.iter().map(|entry| entry.path.clone()).collect();
    let kept_paths = filter_repo_files_for_shard(&repo_files, index_json, filter)?;
    let kept_set: BTreeSet<&str> = kept_paths.iter().map(String::as_str).collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut out = Vec::with_capacity(kept_paths.len());
    for entry in entries {
        if kept_set.contains(entry.path.as_str()) && seen.insert(entry.path.as_str()) {
            out.push(entry.clone());
        }
    }
    Ok(out)
}

/// Returns `true` when `entries` form a multi-shard split GGUF family
/// (`<prefix>-00001-of-0000N.gguf` .. `<prefix>-0000N-of-0000N.gguf`).
#[must_use]
pub fn is_split_gguf_entry_set(entries: &[RepoTreeEntry]) -> bool {
    if entries.len() <= 1 {
        return false;
    }
    let mut family: Option<(&str, usize)> = None;
    for entry in entries {
        let Some((prefix, _idx, count)) = parse_split_gguf_filename(&entry.path) else {
            return false;
        };
        if count <= 1 {
            return false;
        }
        match family {
            None => family = Some((prefix, count)),
            Some((expected_prefix, expected_count)) => {
                if !prefix.eq_ignore_ascii_case(expected_prefix) || count != expected_count {
                    return false;
                }
            }
        }
    }
    family.is_some()
}

/// Select split `.gguf` shard paths for `filter` given `(shard_path, declared_tensor_names)`.
///
/// # Errors
/// Returns [`HubError::PathTraversal`] on unsafe relative paths, or [`HubError::InvalidManifest`]
/// if `filter` is invalid, shard naming is inconsistent, shard `00001` is absent, or zero tensors
/// across the split archive match `filter`.
pub fn select_split_gguf_shards(
    shard_tensors: &[(String, Vec<String>)],
    filter: ShardLayerFilter,
) -> Result<Vec<String>> {
    select_split_gguf_shards_with_total_layers(shard_tensors, filter, None)
}

/// Select split `.gguf` shards for `filter` with an optional known trunk `total_layers`.
///
/// # Errors
/// Propagates validation and manifest errors from [`select_split_gguf_shards`].
pub fn select_split_gguf_shards_with_total_layers(
    shard_tensors: &[(String, Vec<String>)],
    filter: ShardLayerFilter,
    total_layers: Option<usize>,
) -> Result<Vec<String>> {
    filter.validate()?;
    if shard_tensors.is_empty() {
        return Err(HubError::InvalidManifest {
            reason: "split GGUF shard list is empty".to_owned(),
        });
    }

    let mtp_layer_indices = detect_mtp_layer_indices(
        shard_tensors
            .iter()
            .flat_map(|(_path, tensors)| tensors.iter().map(String::as_str)),
        total_layers,
    );

    let mut family: Option<(&str, usize)> = None;
    let mut seen_indices = BTreeSet::new();
    let mut has_primary = false;
    let mut total_tensors = 0usize;
    let mut matched_tensors = 0usize;
    let mut kept_indexed: Vec<(usize, String)> = Vec::new();

    for (path, tensors) in shard_tensors {
        validate_relative_path(path)?;
        let Some((prefix, shard_idx, split_count)) = parse_split_gguf_filename(path) else {
            return Err(HubError::InvalidManifest {
                reason: format!(
                    "expected split GGUF filename '<prefix>-DDDDD-of-DDDDD.gguf', got '{path}'"
                ),
            });
        };
        match family {
            None => family = Some((prefix, split_count)),
            Some((exp_prefix, exp_count)) => {
                if !prefix.eq_ignore_ascii_case(exp_prefix) || split_count != exp_count {
                    return Err(HubError::InvalidManifest {
                        reason: format!(
                            "inconsistent split GGUF shard '{path}' (expected prefix '{exp_prefix}' with {exp_count} shards)"
                        ),
                    });
                }
            }
        }
        if !seen_indices.insert(shard_idx) {
            return Err(HubError::InvalidManifest {
                reason: format!("duplicate split GGUF shard index {shard_idx:05} for '{path}'"),
            });
        }
        if shard_idx == PRIMARY_GGUF_SHARD_INDEX {
            has_primary = true;
        }
        total_tensors = total_tensors.saturating_add(tensors.len());
        let shard_matches = tensors.iter().any(|tensor_name| {
            filter.is_tensor_required_with_mtp_context(
                tensor_name,
                Some(&mtp_layer_indices),
                total_layers,
            )
        });
        if shard_matches {
            matched_tensors = matched_tensors.saturating_add(1);
        }
        if shard_idx == PRIMARY_GGUF_SHARD_INDEX || shard_matches {
            kept_indexed.push((shard_idx, path.clone()));
        }
    }

    if !has_primary {
        return Err(HubError::InvalidManifest {
            reason: "split GGUF repository is missing required metadata shard 00001".to_owned(),
        });
    }
    if total_tensors > 0 && matched_tensors == 0 {
        return Err(HubError::InvalidManifest {
            reason: format!(
                "shard filter {} ({}..{}) matched 0 of {total_tensors} tensors across {} split GGUF shards",
                filter.role,
                filter.start,
                filter.end,
                shard_tensors.len()
            ),
        });
    }

    kept_indexed.sort_by_key(|(idx, _)| *idx);
    Ok(kept_indexed.into_iter().map(|(_, path)| path).collect())
}
