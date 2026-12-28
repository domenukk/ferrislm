//! Wire deserialization, parameter-count extraction, and architecture compatibility classification for Hugging Face Hub `/api/models` (`L98.A.1`, `L115.A.1`).
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::{
    error::{HubError, Result},
    modality::{DeviceFitSummary, ModelModalityCapabilities},
    model_meta::{HubAutoMapWire, PresentConfigMarker},
    search::{
        HubModelSummary, HubSearchQuery, HubSortOrder, PARAMS_PER_BILLION, PARAMS_PER_MILLION,
        PinnedModelCatalog,
    },
};

pub(crate) use crate::model_meta::HubModelSafetensorsWire;

const MODEL_TYPE_TAG_PREFIX: &str = "model_type:";
const GGUF_ARCH_TAG_PREFIX: &str = "gguf_arch:";
const GGUF_QUANT_TAG_PREFIX: &str = "gguf_quant:";
const UNSLOTH_DYNAMIC_UNDER_PREFIX: &str = "UD_";
const BASE_MODEL_TAG_PREFIX: &str = "base_model:";
const QUANT_HINT_1BIT: &str = "1bit";
const QUANT_HINT_2BIT: &str = "2bit";
const QUANT_HINT_3BIT: &str = "3bit";
const QUANT_HINT_4BIT: &str = "4bit";
const QUANT_HINT_5BIT: &str = "5bit";
const QUANT_HINT_6BIT: &str = "6bit";
const QUANT_HINT_8BIT: &str = "8bit";
const QUANT_HINT_BF16: &str = "bf16";
const QUANT_HINT_FP16: &str = "fp16";
const TOKEN_BFLOAT16: &str = "bfloat16";
const TOKEN_FLOAT16: &str = "float16";

#[derive(Debug, Deserialize)]
pub(crate) struct HubSiblingLfsWire {
    #[serde(default)]
    pub(crate) size: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct HubSiblingWire {
    #[serde(default, alias = "path")]
    pub(crate) rfilename: String,
    #[serde(default)]
    pub(crate) size: Option<u64>,
    #[serde(default)]
    pub(crate) lfs: Option<HubSiblingLfsWire>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct QuantLayerOverrideWire {
    #[serde(default)]
    pub(crate) bits: Option<u8>,
    #[serde(default)]
    pub(crate) group_size: Option<u32>,
    #[serde(default)]
    pub(crate) mode: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum QuantOverrideEntry {
    Layer(QuantLayerOverrideWire),
    Other(serde::de::IgnoredAny),
}

#[derive(Debug, Deserialize)]
pub(crate) struct HubQuantizationConfigWire {
    #[serde(default)]
    pub(crate) bits: Option<u8>,
    #[serde(default)]
    pub(crate) group_size: Option<u32>,
    #[serde(default)]
    pub(crate) mode: Option<String>,
    #[serde(default)]
    pub(crate) quant_method: Option<String>,
    #[serde(default)]
    pub(crate) quant_algo: Option<String>,
    #[serde(flatten)]
    pub(crate) overrides: BTreeMap<String, QuantOverrideEntry>,
}

impl HubQuantizationConfigWire {
    #[must_use]
    pub(crate) fn effective_bits(&self) -> Option<u8> {
        self.bits
            .filter(|&b| b > 0)
            .or_else(|| quant_bits_from_hint(self.quant_algo.as_deref()))
            .or_else(|| quant_bits_from_hint(self.mode.as_deref()))
            .or_else(|| quant_bits_from_hint(self.quant_method.as_deref()))
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct HubModelConfigWire {
    #[serde(default)]
    pub(crate) model_type: Option<String>,
    #[serde(default)]
    pub(crate) architectures: Option<Vec<String>>,
    #[serde(default)]
    pub(crate) norm_type: Option<String>,
    #[serde(default)]
    pub(crate) layernorm_type: Option<String>,
    #[serde(default)]
    pub(crate) linear_attention_type: Option<String>,
    #[serde(default)]
    pub(crate) use_shared_expert_sigmoid: Option<bool>,
    #[serde(default)]
    pub(crate) tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub(crate) linear_use_short_conv: Option<bool>,
    #[serde(default)]
    pub(crate) n_group: Option<u32>,
    #[serde(default)]
    pub(crate) topk_group: Option<u32>,
    #[serde(default)]
    pub(crate) hidden_size: Option<u64>,
    #[serde(default)]
    pub(crate) vocab_size: Option<u64>,
    #[serde(default)]
    pub(crate) intermediate_size: Option<u64>,
    #[serde(default)]
    pub(crate) moe_intermediate_size: Option<u64>,
    #[serde(default)]
    pub(crate) n_shared_experts: Option<u64>,
    #[serde(default)]
    pub(crate) num_attention_heads: Option<u64>,
    #[serde(default)]
    pub(crate) num_key_value_heads: Option<u64>,
    #[serde(default)]
    pub(crate) head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) v_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) q_lora_rank: Option<u64>,
    #[serde(default)]
    pub(crate) kv_lora_rank: Option<u64>,
    #[serde(default)]
    pub(crate) qk_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) qk_nope_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) qk_rope_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) index_n_heads: Option<u64>,
    #[serde(default)]
    pub(crate) index_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) index_compress_ratio: Option<u64>,
    #[serde(default)]
    pub(crate) auto_map: Option<HubAutoMapWire>,
    #[serde(default)]
    pub(crate) linear_num_key_heads: Option<u64>,
    #[serde(default)]
    pub(crate) linear_key_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) linear_num_value_heads: Option<u64>,
    #[serde(default)]
    pub(crate) linear_value_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) max_position_embeddings: Option<u64>,
    #[serde(default)]
    pub(crate) model_max_length: Option<u64>,
    #[serde(default)]
    pub(crate) max_seq_len: Option<u64>,
    #[serde(default)]
    pub(crate) seq_length: Option<u64>,
    #[serde(default)]
    pub(crate) n_ctx: Option<u64>,
    #[serde(default)]
    pub(crate) text_config: Option<crate::model_meta::HubTextConfigWire>,
    #[serde(default)]
    pub(crate) quantization_config: Option<HubQuantizationConfigWire>,
    #[serde(default)]
    pub(crate) quantization: Option<HubQuantizationConfigWire>,
    #[serde(default)]
    pub(crate) omlx_oqh: Option<PresentConfigMarker>,
    #[serde(default)]
    pub(crate) vision_config: Option<PresentConfigMarker>,
    #[serde(default)]
    pub(crate) audio_config: Option<PresentConfigMarker>,
    #[serde(default)]
    pub(crate) audio_encoder_config: Option<PresentConfigMarker>,
    #[serde(default)]
    pub(crate) talker_config: Option<PresentConfigMarker>,
    #[serde(default)]
    pub(crate) fm_modules: Option<PresentConfigMarker>,
    #[serde(default)]
    pub(crate) fm_head_dim: Option<u64>,
    #[serde(default)]
    pub(crate) base_image_seq_len: Option<u64>,
    #[serde(default)]
    pub(crate) use_pixel_head: Option<bool>,
}

impl HubModelConfigWire {
    /// Returns `true` when `architectures` or `model_type` names an architecture.
    #[must_use]
    pub(crate) fn declares_architecture(&self) -> bool {
        self.model_type
            .iter()
            .chain(self.architectures.iter().flatten())
            .any(|name| !name.trim().is_empty())
    }

    #[must_use]
    pub(crate) fn modality_presence(&self) -> crate::modality::ConfigModalityPresence {
        crate::modality::ConfigModalityPresence {
            has_vision_config: self.vision_config.is_some(),
            has_audio_config: self.audio_config.is_some(),
            has_audio_encoder_config: self.audio_encoder_config.is_some(),
            has_talker_config: self.talker_config.is_some(),
            has_image_out_config: self.fm_modules.is_some()
                || self.fm_head_dim.is_some_and(|v| v > 0)
                || self.base_image_seq_len.is_some_and(|v| v > 0)
                || self.use_pixel_head == Some(true),
        }
    }
    #[must_use]
    pub(crate) fn active_quantization(&self) -> Option<&HubQuantizationConfigWire> {
        self.quantization_config
            .as_ref()
            .or(self.quantization.as_ref())
    }

    /// Resolves the model's context window from `max_position_embeddings`, falling back to
    /// `model_max_length`, `max_seq_len`, `seq_length` (both top-level and `text_config`), and `n_ctx`.
    #[must_use]
    pub(crate) fn resolved_context_length(&self) -> Option<u64> {
        let tc = self.text_config.as_ref();
        crate::model_meta::resolve_context_length(&[
            self.max_position_embeddings,
            tc.and_then(|t| t.max_position_embeddings),
            self.model_max_length,
            tc.and_then(|t| t.model_max_length),
            self.max_seq_len,
            tc.and_then(|t| t.max_seq_len),
            self.seq_length,
            tc.and_then(|t| t.seq_length),
            self.n_ctx,
        ])
    }
}

/// GGUF header fields the Hub extracts from a repository's `.gguf` files (`expand[]=gguf`).
#[derive(Debug, Deserialize)]
pub(crate) struct HubGgufWire {
    #[serde(default)]
    pub(crate) architecture: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct HubModelWire {
    #[serde(default, alias = "modelId")]
    pub(crate) id: String,
    #[serde(default)]
    pub(crate) author: Option<String>,
    #[serde(default)]
    pub(crate) downloads: u64,
    #[serde(default)]
    pub(crate) likes: u64,
    #[serde(default, rename = "trendingScore", alias = "trending_score")]
    pub(crate) trending_score: f64,
    #[serde(default)]
    pub(crate) pipeline_tag: Option<String>,
    #[serde(default)]
    pub(crate) tags: Vec<String>,
    #[serde(default, rename = "lastModified", alias = "last_modified")]
    pub(crate) last_modified: Option<String>,
    #[serde(default, rename = "createdAt", alias = "created_at")]
    pub(crate) created_at: Option<String>,
    #[serde(default, rename = "usedStorage", alias = "used_storage")]
    pub(crate) used_storage: Option<u64>,
    #[serde(default)]
    pub(crate) safetensors: Option<HubModelSafetensorsWire>,
    #[serde(default)]
    pub(crate) siblings: Vec<HubSiblingWire>,
    #[serde(default)]
    pub(crate) config: Option<HubModelConfigWire>,
    #[serde(default)]
    pub(crate) gguf: Option<HubGgufWire>,
    #[serde(default, rename = "cardData", alias = "card_data")]
    pub(crate) card_data: Option<crate::model_meta::HubCardDataWire>,
    #[serde(default)]
    pub(crate) gated: Option<crate::model_meta::HubGatedWire>,
}

/// Parses a single Hugging Face `/api/models/{owner}/{name}` JSON object into a [`HubModelSummary`]
/// and records it in [`PinnedModelCatalog`].
///
/// # Errors
/// Returns [`HubError::Json`] if `bytes` is not a valid model object.
pub fn parse_hub_model_single_json(bytes: &[u8]) -> Result<HubModelSummary> {
    let raw: HubModelWire = serde_json::from_slice(bytes).map_err(|source| HubError::Json {
        context: "/api/models/{repo}".to_owned(),
        source,
    })?;
    let summary = convert_wire_to_summary(raw);
    PinnedModelCatalog::record_discovered_models(std::slice::from_ref(&summary));
    Ok(summary)
}

/// Parses and filters a Hugging Face `/api/models` JSON search response (`L98.A.1`, `L115.A.1`).
///
/// # Errors
/// Returns [`HubError::Json`] if `bytes` is not a valid JSON array of model objects.
pub fn parse_hub_models_search_json(
    bytes: &[u8],
    query: &HubSearchQuery,
) -> Result<Vec<HubModelSummary>> {
    let rank_ctx = crate::ranking::OptimalRankContext::from_probed_device();
    parse_hub_models_search_json_with_rank_context(bytes, query, &rank_ctx)
}

/// Parses, filters, and ranks a Hugging Face `/api/models` JSON search response using an explicit
/// [`crate::ranking::OptimalRankContext`] (`L198.F`).
///
/// # Errors
/// Returns [`HubError::Json`] if `bytes` is not a valid JSON array of model objects.
pub fn parse_hub_models_search_json_with_rank_context(
    bytes: &[u8],
    query: &HubSearchQuery,
    rank_ctx: &crate::ranking::OptimalRankContext,
) -> Result<Vec<HubModelSummary>> {
    let raw_models: Vec<HubModelWire> =
        serde_json::from_slice(bytes).map_err(|source| HubError::Json {
            context: "/api/models".to_owned(),
            source,
        })?;

    let mut discovered: Vec<HubModelSummary> = Vec::with_capacity(raw_models.len());
    let mut results: Vec<HubModelSummary> = Vec::with_capacity(raw_models.len());

    for raw in raw_models {
        if raw.id.trim().is_empty() {
            continue;
        }
        let summary = convert_wire_to_summary(raw);
        if matches_query_filters(&summary, query) {
            results.push(summary.clone());
        }
        discovered.push(summary);
    }

    PinnedModelCatalog::record_discovered_models(&discovered);

    if query.include_pinned {
        for pinned in PinnedModelCatalog::official_models() {
            if pinned.is_pinned_official
                && matches_query_filters(&pinned, query)
                && !results
                    .iter()
                    .any(|existing| existing.repo_id.eq_ignore_ascii_case(&pinned.repo_id))
            {
                results.push(pinned);
            }
        }
    }

    sort_summaries_with_rank_context(&mut results, query.sort, rank_ctx);

    let max_items = query.limit.max(1);
    if results.len() > max_items {
        results.truncate(max_items);
    }
    Ok(results)
}

/// Merges and deduplicates multi-pipeline search results (used by [`crate::modality::HubModalityFilter::MultimodalAny`])
/// by `repo_id` while preserving the active [`HubSortOrder`] (`L115.A.1`).
#[must_use]
pub fn merge_and_dedup_multimodal_summaries(
    batches: Vec<Vec<HubModelSummary>>,
    query: &HubSearchQuery,
) -> Vec<HubModelSummary> {
    let rank_ctx = crate::ranking::OptimalRankContext::from_probed_device();
    merge_and_dedup_multimodal_summaries_with_rank_context(batches, query, &rank_ctx)
}

/// Merges and deduplicates multi-pipeline search results using an explicit [`crate::ranking::OptimalRankContext`] (`L198.F`).
#[must_use]
pub fn merge_and_dedup_multimodal_summaries_with_rank_context(
    batches: Vec<Vec<HubModelSummary>>,
    query: &HubSearchQuery,
    rank_ctx: &crate::ranking::OptimalRankContext,
) -> Vec<HubModelSummary> {
    let mut merged: Vec<HubModelSummary> = Vec::new();
    for batch in batches {
        for item in batch {
            if !matches_query_filters(&item, query) {
                continue;
            }
            if !merged
                .iter()
                .any(|existing| existing.repo_id.eq_ignore_ascii_case(&item.repo_id))
            {
                merged.push(item);
            }
        }
    }
    sort_summaries_with_rank_context(&mut merged, query.sort, rank_ctx);
    let max_items = query.limit.max(1);
    if merged.len() > max_items {
        merged.truncate(max_items);
    }
    merged
}

pub(crate) fn is_canonical_gguf_quant_tag(tag: &str) -> bool {
    let norm = tag.to_ascii_uppercase().replace('-', "_");
    let stripped = norm
        .strip_prefix(UNSLOTH_DYNAMIC_UNDER_PREFIX)
        .unwrap_or(&norm);
    crate::hub::CANONICAL_QUANT_TAGS
        .iter()
        .any(|c| c.replace('-', "_") == norm || c.replace('-', "_") == stripped)
}

fn convert_wire_to_summary(raw: HubModelWire) -> HubModelSummary {
    let repo_id = raw.id.trim().to_owned();
    let (parsed_owner, model_name) = split_repo_owner_and_name(&repo_id);
    let author = raw
        .author
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or(parsed_owner, str::to_owned);

    let parameter_count = extract_parameter_count(raw.safetensors.as_ref(), &repo_id, &raw.tags);
    let formatted_params = format_parameter_count(parameter_count);
    let recommended_gguf_quant = (!compat::has_base_safetensors_sibling(&raw.siblings)
        && compat::has_base_gguf_sibling(&raw.siblings))
    .then(|| {
        crate::hub::recommend_gguf_quant_from_paths(
            raw.siblings.iter().map(|s| s.rfilename.as_str()),
        )
        .filter(|tag| is_canonical_gguf_quant_tag(tag))
    })
    .flatten();
    let quantization_hint = recommended_gguf_quant.clone().or_else(|| {
        infer_quantization_hint(
            raw.safetensors.as_ref(),
            raw.config.as_ref(),
            &repo_id,
            &raw.tags,
        )
    });
    let mut enriched_tags = raw.tags;
    if let Some(ref gguf_quant) = recommended_gguf_quant {
        let q_tag = format!("{GGUF_QUANT_TAG_PREFIX}{gguf_quant}");
        if !enriched_tags.iter().any(|t| t.eq_ignore_ascii_case(&q_tag)) {
            enriched_tags.push(q_tag);
        }
    }
    let tensor_dtypes = extract_safetensors_dtypes(raw.safetensors.as_ref(), &enriched_tags);
    if !tensor_dtypes.is_empty() {
        let joined = tensor_dtypes.join(" \u{00B7} ");
        let dtype_tag = format!("safetensors_dtypes:{joined}");
        if !enriched_tags.contains(&dtype_tag) {
            enriched_tags.push(dtype_tag);
        }
    }
    if let Some(mt) = raw
        .config
        .as_ref()
        .and_then(|c| c.model_type.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mt_tag = format!("model_type:{mt}");
        if !enriched_tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case(&mt_tag))
        {
            enriched_tags.push(mt_tag);
        }
    }
    if let Some(gguf_arch) = raw
        .gguf
        .as_ref()
        .and_then(|g| g.architecture.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        crate::model_meta::push_unique_prefixed_tag(
            &mut enriched_tags,
            GGUF_ARCH_TAG_PREFIX,
            gguf_arch,
        );
    }
    if let Some(active_p) = parse_active_param_token_from_text(&repo_id).or_else(|| {
        enriched_tags
            .iter()
            .find_map(|t| parse_active_param_token_from_text(t))
    }) {
        let active_fmt = format_parameter_count(Some(active_p));
        let active_tag = format!("active_params:A{active_fmt}");
        if !enriched_tags.contains(&active_tag) {
            enriched_tags.push(active_tag);
        }
    }
    let ctx_len = raw
        .config
        .as_ref()
        .and_then(HubModelConfigWire::resolved_context_length);
    let shard_cnt = crate::model_meta::count_primary_safetensors_shards(
        raw.siblings.iter().map(|s| s.rfilename.as_str()),
    );
    let effective_pipeline = raw.pipeline_tag.or_else(|| {
        raw.card_data
            .as_ref()
            .and_then(|cd| cd.pipeline_tag.clone())
    });
    crate::model_meta::push_enriched_metadata_tags(
        &mut enriched_tags,
        ctx_len,
        shard_cnt,
        raw.card_data,
    );
    let estimated_disk_bytes = sizing::infer_estimated_disk_bytes(
        &raw.siblings,
        raw.safetensors.as_ref(),
        raw.used_storage,
        parameter_count,
        quantization_hint.as_deref(),
        raw.config.as_ref(),
    );
    let compatibility = infer_compatibility_verdict(&compat::CompatEvalInput {
        repo_id: &repo_id,
        tags: &enriched_tags,
        siblings: &raw.siblings,
        safetensors: raw.safetensors.as_ref(),
        config: raw.config.as_ref(),
        pipeline_tag: effective_pipeline.as_deref(),
        quantization_hint: quantization_hint.as_deref(),
    });
    let mut modalities = ModelModalityCapabilities::from_hub_wire(
        effective_pipeline.as_deref(),
        &enriched_tags,
        raw.config.as_ref().and_then(|c| c.architectures.as_deref()),
        raw.config.as_ref().and_then(|c| c.model_type.as_deref()),
        &repo_id,
    );
    if let Some(cfg) = raw.config.as_ref() {
        modalities.apply_config_presence(cfg.modality_presence());
    }
    let text_ram_bytes = sizing::infer_estimated_text_ram_bytes(
        &raw.siblings,
        quantization_hint.as_deref(),
        estimated_disk_bytes,
    );
    let device_fit = Some(DeviceFitSummary::estimate_for_hardware(
        parameter_count,
        text_ram_bytes,
        &repo_id,
        &enriched_tags,
        DeviceFitSummary::probed_hardware_profile(),
    ));
    let is_pinned_official = author.eq_ignore_ascii_case(crate::constants::DEFAULT_HF_OWNER);
    let repo_access = crate::model_meta::extract_repo_access_metadata(
        raw.siblings.iter().map(|s| s.rfilename.as_str()),
        raw.gated.as_ref(),
    );

    HubModelSummary {
        repo_id,
        author,
        model_name,
        downloads: raw.downloads,
        likes: raw.likes,
        trending_score: raw.trending_score,
        parameter_count,
        formatted_params,
        estimated_disk_bytes,
        quantization_hint,
        pipeline_tag: effective_pipeline,
        tags: enriched_tags,
        last_modified: raw.last_modified,
        created_at: raw.created_at,
        modalities,
        device_fit,
        is_pinned_official,
        compatibility,
        optimal_rank: None,
        repo_access,
    }
}

pub(crate) fn matches_query_filters(summary: &HubModelSummary, query: &HubSearchQuery) -> bool {
    if !query.size_bucket.matches(summary.parameter_count) {
        return false;
    }
    if !query.modality_filter.matches(&summary.modalities) {
        return false;
    }
    if query.compatible_only && !summary.compatibility.is_compatible() {
        return false;
    }
    if let Some(search) = &query.search {
        let needle = search.trim().to_ascii_lowercase();
        if !needle.is_empty() {
            let repo_matches = summary.repo_id.to_ascii_lowercase().contains(&needle);
            let tag_matches = summary
                .tags
                .iter()
                .any(|t| t.to_ascii_lowercase().contains(&needle));
            if !repo_matches && !tag_matches {
                return false;
            }
        }
    }
    if let Some(author) = &query.author {
        let author_needle = author.trim();
        if !author_needle.is_empty() && !summary.author.eq_ignore_ascii_case(author_needle) {
            return false;
        }
    }
    if let Some(pipeline) = &query.pipeline_tag {
        let pipe_needle = pipeline.trim();
        if !pipe_needle.is_empty() {
            let matches_pipe = summary
                .pipeline_tag
                .as_deref()
                .is_some_and(|p| p.eq_ignore_ascii_case(pipe_needle));
            if !matches_pipe {
                return false;
            }
        }
    }
    true
}

/// Computes breakout velocity $\text{velocity} = \text{likes} / \max(1.0, \text{age\_days})^{0.8}$ (`L115.A.1`).
#[must_use]
pub fn compute_breakout_velocity(likes: u64, created_at: Option<&str>) -> f64 {
    let age_days = created_at
        .and_then(parse_iso8601_age_days)
        .unwrap_or(14.0)
        .max(1.0);
    let bytes = likes.to_be_bytes();
    let hi = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let lo = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let likes_f64 = f64::from(hi).mul_add(4_294_967_296.0, f64::from(lo));
    likes_f64 / age_days.powf(0.8)
}

pub(crate) const fn civil_days_since_unix_epoch(year: i64, month: i64, day: i64) -> i64 {
    let adjusted_year = if month <= 2 { year - 1 } else { year };
    let era = adjusted_year.div_euclid(400);
    let yoe = adjusted_year - era * 400;
    let month_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * month_adj + 2).div_euclid(5) + day - 1;
    let doe = yoe * 365 + yoe.div_euclid(4) - yoe.div_euclid(100) + doy;
    era * 146_097 + doe - 719_468
}

fn parse_iso8601_age_days(ts: &str) -> Option<f64> {
    let mut parts = ts.trim().split('T').next()?.split('-');
    let Ok(year) = parts.next()?.parse::<i64>() else {
        return None;
    };
    let Ok(month) = parts.next()?.parse::<i64>() else {
        return None;
    };
    let Ok(day) = parts.next()?.parse::<i64>() else {
        return None;
    };
    let created_days = civil_days_since_unix_epoch(year, month, day);
    let now_secs = flm_common::Clock::now_epoch_ms().div_euclid(1000);
    let now_days = i64::try_from(now_secs.div_euclid(86_400)).unwrap_or(created_days + 14);
    let diff = (now_days - created_days).max(1);
    Some(f64::from(i32::try_from(diff).unwrap_or(365)))
}

const DAYS_PER_MONTH: i64 = 30;
const DAYS_PER_YEAR: i64 = 365;

/// Formats an ISO-8601 timestamp into a concise relative age string (`"Updated today"`, `"Updated 6d ago"`, `"Updated 2mo ago"`).
#[must_use]
pub fn format_relative_age_label(ts: &str) -> Option<String> {
    let mut parts = ts.trim().split('T').next()?.split('-');
    let Ok(year) = parts.next()?.parse::<i64>() else {
        return None;
    };
    let Ok(month) = parts.next()?.parse::<i64>() else {
        return None;
    };
    let Ok(day) = parts.next()?.parse::<i64>() else {
        return None;
    };
    let target_days = civil_days_since_unix_epoch(year, month, day);
    let now_secs = flm_common::Clock::now_epoch_ms().div_euclid(1000);
    let Ok(now_days) = i64::try_from(now_secs.div_euclid(86_400)) else {
        return None;
    };
    let diff = (now_days - target_days).max(0);
    let label = if diff == 0 {
        "Updated today".to_owned()
    } else if diff < DAYS_PER_MONTH {
        format!("Updated {diff}d ago")
    } else if diff < DAYS_PER_YEAR {
        let months = diff.div_euclid(DAYS_PER_MONTH).max(1);
        format!("Updated {months}mo ago")
    } else {
        let years = diff.div_euclid(DAYS_PER_YEAR).max(1);
        format!("Updated {years}y ago")
    };
    Some(label)
}

/// Sorts `summaries` according to `sort` while attaching [`crate::ranking::OptimalRankBreakdown`]
/// computed against `rank_ctx` (`L198.F`).
pub fn sort_summaries_with_rank_context(
    summaries: &mut [HubModelSummary],
    sort: HubSortOrder,
    rank_ctx: &crate::ranking::OptimalRankContext,
) {
    if sort == HubSortOrder::Optimal {
        crate::ranking::rank_hub_models_optimal(summaries, rank_ctx);
        return;
    }
    crate::ranking::attach_optimal_rank_scores(summaries, rank_ctx);
    summaries.sort_by(|a, b| {
        let compat_cmp = b
            .compatibility
            .rank_priority()
            .cmp(&a.compatibility.rank_priority());
        if compat_cmp != std::cmp::Ordering::Equal {
            return compat_cmp;
        }
        match sort {
            HubSortOrder::Optimal => std::cmp::Ordering::Equal,
            HubSortOrder::Trending => b
                .trending_score
                .total_cmp(&a.trending_score)
                .then_with(|| b.downloads.cmp(&a.downloads))
                .then_with(|| a.repo_id.cmp(&b.repo_id)),
            HubSortOrder::Downloads => b
                .downloads
                .cmp(&a.downloads)
                .then_with(|| b.trending_score.total_cmp(&a.trending_score))
                .then_with(|| a.repo_id.cmp(&b.repo_id)),
            HubSortOrder::Likes => b
                .likes
                .cmp(&a.likes)
                .then_with(|| b.downloads.cmp(&a.downloads))
                .then_with(|| a.repo_id.cmp(&b.repo_id)),
            HubSortOrder::LastModified => b
                .last_modified
                .cmp(&a.last_modified)
                .then_with(|| b.trending_score.total_cmp(&a.trending_score))
                .then_with(|| a.repo_id.cmp(&b.repo_id)),
            HubSortOrder::CreatedAt => b
                .created_at
                .as_ref()
                .or(b.last_modified.as_ref())
                .cmp(&a.created_at.as_ref().or(a.last_modified.as_ref()))
                .then_with(|| b.likes.cmp(&a.likes))
                .then_with(|| a.repo_id.cmp(&b.repo_id)),
            HubSortOrder::BreakoutVelocity => {
                let va = compute_breakout_velocity(
                    a.likes,
                    a.created_at.as_deref().or(a.last_modified.as_deref()),
                );
                let vb = compute_breakout_velocity(
                    b.likes,
                    b.created_at.as_deref().or(b.last_modified.as_deref()),
                );
                vb.total_cmp(&va)
                    .then_with(|| b.likes.cmp(&a.likes))
                    .then_with(|| a.repo_id.cmp(&b.repo_id))
            }
            HubSortOrder::SizeAsc => {
                let sa = a.estimated_disk_bytes.or(a.parameter_count);
                let sb = b.estimated_disk_bytes.or(b.parameter_count);
                let size_ord = match (sa, sb) {
                    (Some(va), Some(vb)) => va.cmp(&vb),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => std::cmp::Ordering::Equal,
                };
                size_ord
                    .then_with(|| b.trending_score.total_cmp(&a.trending_score))
                    .then_with(|| a.repo_id.cmp(&b.repo_id))
            }
            HubSortOrder::SizeDesc => {
                let sa = a.estimated_disk_bytes.or(a.parameter_count);
                let sb = b.estimated_disk_bytes.or(b.parameter_count);
                let size_ord = match (sa, sb) {
                    (Some(va), Some(vb)) => vb.cmp(&va),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => std::cmp::Ordering::Equal,
                };
                size_ord
                    .then_with(|| b.trending_score.total_cmp(&a.trending_score))
                    .then_with(|| a.repo_id.cmp(&b.repo_id))
            }
        }
    });
}

pub(crate) fn split_repo_owner_and_name(repo_id: &str) -> (String, String) {
    if let Some((owner, name)) = repo_id.split_once('/') {
        (owner.to_owned(), name.to_owned())
    } else {
        (String::new(), repo_id.to_owned())
    }
}

fn extract_parameter_count(
    safetensors: Option<&HubModelSafetensorsWire>,
    repo_id: &str,
    tags: &[String],
) -> Option<u64> {
    // Parse explicit parameter token from repo_id or tags first so we can detect
    // packed 4-bit U32 checkpoints where `safetensors.total` counts packed U32 words
    // (~1/4 to ~1/8 of the true logical parameter count).
    let named_params = parse_param_token_from_text(repo_id)
        .or_else(|| tags.iter().find_map(|tag| parse_param_token_from_text(tag)));

    if let Some(st) = safetensors {
        let st_count = st.total.filter(|&t| t > 0).or_else(|| {
            let sum: u64 = st.parameters.values().copied().sum();
            (sum > 0).then_some(sum)
        });
        if let Some(count) = st_count {
            if let Some(named_p) = named_params {
                let has_subbyte_int_packing = st.parameters.iter().any(|(k, &v)| {
                    v > 0
                        && (k.eq_ignore_ascii_case("U32")
                            || k.eq_ignore_ascii_case("I32")
                            || k.eq_ignore_ascii_case("U8")
                            || k.eq_ignore_ascii_case("I8")
                            || k.eq_ignore_ascii_case("U4")
                            || k.eq_ignore_ascii_case("I4"))
                });
                if count < (named_p >> 1)
                    || (has_subbyte_int_packing
                        && count.saturating_mul(4) < named_p.saturating_mul(3))
                {
                    return Some(named_p);
                }
            }
            return Some(count);
        }
    }

    named_params
}

/// Parses a numeric parameter count token (such as `"0.8b"`, `"4b"`, `"35b"`, `"135m"`) from a model identifier or tag string.
#[must_use]
pub fn parse_param_token_from_text(text: &str) -> Option<u64> {
    for raw_token in text.split(['/', '-', '_', ' ', ':', ',', '(', ')']) {
        let token = raw_token.trim().trim_matches('.').to_ascii_lowercase();
        if token.is_empty() {
            continue;
        }
        let candidates = [token.as_str(), token.split('.').next().unwrap_or("")];
        for cand in candidates {
            let cleaned = cand
                .strip_prefix('e')
                .or_else(|| cand.strip_prefix('v'))
                .or_else(|| cand.strip_prefix('~'))
                .unwrap_or(cand);
            if let Some(num_str) = cleaned.strip_suffix('b')
                && let Some(params) = parse_decimal_billions(num_str)
            {
                return Some(params);
            }
            if let Some(num_str) = cand.strip_suffix('m')
                && let Ok(millions) = num_str.parse::<u64>()
                && (100..=999).contains(&millions)
            {
                return Some(millions.saturating_mul(PARAMS_PER_MILLION));
            }
        }
    }
    None
}

fn parse_decimal_billions(num_str: &str) -> Option<u64> {
    if num_str.is_empty() {
        return None;
    }
    if let Some((int_part, frac_part)) = num_str.split_once('.') {
        let Ok(major) = int_part.parse::<u64>() else {
            return None;
        };
        if major > 1000 || frac_part.is_empty() || !frac_part.chars().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let mut frac_params = 0u64;
        let mut scale = 100_000_000u64;
        for byte in frac_part.bytes().take(3) {
            let digit = u64::from(byte.saturating_sub(b'0'));
            frac_params = frac_params.saturating_add(digit.saturating_mul(scale));
            scale /= 10;
        }
        let total = major
            .saturating_mul(PARAMS_PER_BILLION)
            .saturating_add(frac_params);
        (total > 0).then_some(total)
    } else {
        let Ok(major) = num_str.parse::<u64>() else {
            return None;
        };
        (1..=1000)
            .contains(&major)
            .then(|| major.saturating_mul(PARAMS_PER_BILLION))
    }
}

/// Parses a numeric active MoE parameter count token (such as `"A42B"` in `"Muse-Spark-Open-816B-A42B"` or `"A3B"` in `"Edge0-35B-A3B"`) from a model identifier or tag string.
#[must_use]
pub fn parse_active_param_token_from_text(text: &str) -> Option<u64> {
    for raw_token in text.split(['/', '-', '_', ' ', ':', ',', '(', ')']) {
        let token = raw_token.trim().trim_matches('.').to_ascii_lowercase();
        if let Some(rest) = token.strip_prefix('a')
            && let Some(num_str) = rest.strip_suffix('b')
            && let Some(params) = parse_decimal_billions(num_str)
        {
            return Some(params);
        }
    }
    None
}

/// Extracts canonical tensor data types from `safetensors.parameters` (`BF16`, `F16`, `F32`, `F8_E4M3`, `I8`, etc.) or repository precision tags.
#[must_use]
pub(crate) fn extract_safetensors_dtypes(
    safetensors: Option<&HubModelSafetensorsWire>,
    tags: &[String],
) -> Vec<String> {
    const CANONICAL_DTYPE_ORDER: &[&str] = &[
        "BF16", "F16", "F32", "F8_E4M3", "F8_E5M2", "I8", "U8", "I4", "U4", "U32", "I32", "I16",
    ];
    let mut dtypes: Vec<String> = Vec::new();
    if let Some(st) = safetensors {
        for (&canonical, _) in CANONICAL_DTYPE_ORDER.iter().zip(0..) {
            if st
                .parameters
                .iter()
                .any(|(k, &v)| v > 0 && k.trim().eq_ignore_ascii_case(canonical))
            {
                dtypes.push(canonical.to_owned());
            }
        }
        for (k, &v) in &st.parameters {
            let upper = k.trim().to_ascii_uppercase();
            if v > 0 && !upper.is_empty() && !dtypes.contains(&upper) {
                dtypes.push(upper);
            }
        }
    }
    if dtypes.is_empty() {
        for tag in tags {
            let lower = tag.trim().to_ascii_lowercase();
            let mapped = match lower.as_str() {
                "bf16" | "bfloat16" => Some("BF16"),
                "fp16" | "f16" | "float16" => Some("F16"),
                "fp8" | "f8_e4m3" => Some("F8_E4M3"),
                "8-bit" | "8bit" | "int8" => Some("I8"),
                "4-bit" | "4bit" | "int4" => Some("U4"),
                _ => None,
            };
            if let Some(dt) = mapped
                && !dtypes.iter().any(|existing| existing == dt)
            {
                dtypes.push(dt.to_owned());
            }
        }
    }
    dtypes
}

/// Extracts the SPDX / Hub license identifier from `tags` (e.g. `"license:mit"` -> `"mit"`).
#[must_use]
pub fn extract_license_from_tags(tags: &[String]) -> Option<String> {
    for tag in tags {
        if let Some(rest) = tag.trim().strip_prefix("license:") {
            let cleaned = rest.trim();
            if !cleaned.is_empty() {
                return Some(cleaned.to_owned());
            }
        }
    }
    None
}

/// Formats a raw parameter count into a compact string such as `"4.0B"` or `"0.5B"`.
#[must_use]
pub fn format_parameter_count(parameter_count: Option<u64>) -> String {
    const SUB_TENTH_BILLION_THRESHOLD: u64 = 95_000_000;
    let Some(params) = parameter_count else {
        return "unknown".to_owned();
    };
    if params > 0 && params < SUB_TENTH_BILLION_THRESHOLD {
        let millions = params
            .saturating_add(PARAMS_PER_MILLION.div_euclid(2))
            .div_euclid(PARAMS_PER_MILLION)
            .max(1);
        return format!("{millions}M");
    }
    let tenths_per_billion = PARAMS_PER_BILLION.div_euclid(10);
    let rounded_tenths = params
        .saturating_add(tenths_per_billion.div_euclid(2))
        .div_euclid(tenths_per_billion);
    let whole = rounded_tenths.div_euclid(10);
    let frac = rounded_tenths.rem_euclid(10);
    format!("{whole}.{frac}B")
}

const QUANT_BOUNDED_TEXT_RULES: &[(&str, &[&str])] = &[
    (QUANT_HINT_2BIT, &["2bit", "2-bit", "int2"]),
    (QUANT_HINT_3BIT, &["3bit", "3-bit", "int3", "q3k"]),
    (
        QUANT_HINT_4BIT,
        &["4bit", "4-bit", "int4", "fp4", "nvfp4", "mxfp4", "q4k"],
    ),
    (QUANT_HINT_5BIT, &["5bit", "5-bit", "int5"]),
    (QUANT_HINT_6BIT, &["6bit", "6-bit", "int6"]),
    (QUANT_HINT_8BIT, &["8bit", "8-bit", "int8", "fp8", "mxfp8"]),
    (QUANT_HINT_1BIT, &["1bit", "1-bit", "int1"]),
    // Fallback format families when no explicit bit-width token is present.
    (QUANT_HINT_4BIT, &["awq", "gptq"]),
];

const QUANT_PREFIX_TEXT_RULES: &[(&str, &[&str])] = &[
    (QUANT_HINT_2BIT, &["q2_", "iq2_", "tq2"]),
    (QUANT_HINT_3BIT, &["q3_", "iq3_"]),
    (QUANT_HINT_4BIT, &["q4_", "iq4_"]),
    (QUANT_HINT_5BIT, &["q5_"]),
    (QUANT_HINT_6BIT, &["q6_"]),
    (QUANT_HINT_8BIT, &["q8_", "fp8_", "f8_"]),
    (QUANT_HINT_1BIT, &["q1_", "iq1_", "tq1", "ptq1"]),
];

const fn quant_hint_for_bits(bits: u8) -> Option<&'static str> {
    match bits {
        1 => Some(QUANT_HINT_1BIT),
        2 => Some(QUANT_HINT_2BIT),
        3 => Some(QUANT_HINT_3BIT),
        4 => Some(QUANT_HINT_4BIT),
        5 => Some(QUANT_HINT_5BIT),
        6 => Some(QUANT_HINT_6BIT),
        8 => Some(QUANT_HINT_8BIT),
        _ => None,
    }
}

fn infer_quant_hint_from_lower_text(lower: &str) -> Option<&'static str> {
    for &(hint, tokens) in QUANT_BOUNDED_TEXT_RULES {
        if tokens
            .iter()
            .any(|token| compat::contains_bounded_token(lower, token))
        {
            return Some(hint);
        }
    }
    for &(hint, prefixes) in QUANT_PREFIX_TEXT_RULES {
        if prefixes
            .iter()
            .any(|prefix| compat::contains_left_bounded_prefix(lower, prefix))
        {
            return Some(hint);
        }
    }
    None
}

fn infer_quant_hint_from_safetensors(st: &HubModelSafetensorsWire) -> Option<&'static str> {
    let has_fp8 = st
        .parameters
        .iter()
        .any(|(k, &v)| v > 0 && k.to_ascii_uppercase().starts_with("F8"));
    let has_i8 = st
        .parameters
        .iter()
        .any(|(k, &v)| v > 0 && (k.eq_ignore_ascii_case("I8") || k.eq_ignore_ascii_case("U8")));
    let has_i4 = st
        .parameters
        .iter()
        .any(|(k, &v)| v > 0 && (k.eq_ignore_ascii_case("I4") || k.eq_ignore_ascii_case("U4")));
    let has_u32 = st
        .parameters
        .iter()
        .any(|(k, &v)| v > 0 && k.eq_ignore_ascii_case("U32"));
    let has_float16 = st
        .parameters
        .iter()
        .any(|(k, &v)| v > 0 && (k.eq_ignore_ascii_case("BF16") || k.eq_ignore_ascii_case("F16")));
    if has_i4 || (has_u32 && has_float16) {
        return Some(QUANT_HINT_4BIT);
    }
    if has_fp8 || has_i8 {
        return Some(QUANT_HINT_8BIT);
    }
    if st
        .parameters
        .iter()
        .any(|(k, &v)| v > 0 && k.eq_ignore_ascii_case("BF16"))
    {
        return Some(QUANT_HINT_BF16);
    }
    if st
        .parameters
        .iter()
        .any(|(k, &v)| v > 0 && k.eq_ignore_ascii_case("F16"))
    {
        return Some(QUANT_HINT_FP16);
    }
    None
}

fn repo_or_tags_has_bounded_token(lower_repo: &str, tags: &[String], tokens: &[&str]) -> bool {
    if tokens
        .iter()
        .any(|token| compat::contains_bounded_token(lower_repo, token))
    {
        return true;
    }
    tags.iter().any(|tag| {
        let lower_tag = tag.trim().to_ascii_lowercase();
        !lower_tag.starts_with(BASE_MODEL_TAG_PREFIX)
            && tokens
                .iter()
                .any(|token| compat::contains_bounded_token(&lower_tag, token))
    })
}

fn infer_quantization_hint(
    safetensors: Option<&HubModelSafetensorsWire>,
    config: Option<&HubModelConfigWire>,
    repo_id: &str,
    tags: &[String],
) -> Option<String> {
    if let Some(cfg) = config
        && let Some(bits) = cfg
            .active_quantization()
            .and_then(HubQuantizationConfigWire::effective_bits)
        && let Some(hint) = quant_hint_for_bits(bits)
    {
        return Some(hint.to_owned());
    }
    let lower_repo = repo_id.to_ascii_lowercase();
    if let Some(hint) = infer_quant_hint_from_lower_text(&lower_repo) {
        return Some(hint.to_owned());
    }
    for tag in tags {
        let lower_tag = tag.trim().to_ascii_lowercase();
        if lower_tag.starts_with(BASE_MODEL_TAG_PREFIX) {
            continue;
        }
        if let Some(hint) = infer_quant_hint_from_lower_text(&lower_tag) {
            return Some(hint.to_owned());
        }
    }
    if let Some(st) = safetensors
        && let Some(hint) = infer_quant_hint_from_safetensors(st)
    {
        return Some(hint.to_owned());
    }
    if repo_or_tags_has_bounded_token(&lower_repo, tags, &[QUANT_HINT_BF16, TOKEN_BFLOAT16]) {
        return Some(QUANT_HINT_BF16.to_owned());
    }
    if repo_or_tags_has_bounded_token(&lower_repo, tags, &[QUANT_HINT_FP16, TOKEN_FLOAT16]) {
        return Some(QUANT_HINT_FP16.to_owned());
    }
    None
}

mod compat;
use compat::infer_compatibility_verdict;
pub use compat::{DeclaredArchNames, declared_arch_names, normalize_arch_token};
pub(crate) use compat::{is_unquantized_hint, quant_bits_from_hint};

mod enrich;
pub use enrich::enrich_summary_from_config_json;
pub(crate) use enrich::{
    enrich_summary_from_repo_tree, is_gguf_only_summary, summary_needs_gguf_tree_sizing,
};

mod sizing;

#[cfg(test)]
mod tests;
