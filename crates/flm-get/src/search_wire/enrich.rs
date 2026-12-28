//! Post-discovery `config.json` metadata enrichment for [`HubModelSummary`].

use super::{
    GGUF_QUANT_TAG_PREFIX, HubModelConfigWire, HubQuantizationConfigWire, MODEL_TYPE_TAG_PREFIX,
    compat, infer_compatibility_verdict, infer_quantization_hint, is_canonical_gguf_quant_tag,
    sizing,
};
use crate::{
    modality::{DeviceFitSummary, ModelModalityCapabilities},
    search::{FlmCompatibilityVerdict, HubModelSummary},
    types::RepoTreeEntry,
};

const TAG_GGUF_LOWER: &str = "gguf";
const TAG_SAFETENSORS_LOWER: &str = "safetensors";

const fn merge_modality_caps(dst: &mut ModelModalityCapabilities, src: ModelModalityCapabilities) {
    dst.supports_vision |= src.supports_vision;
    dst.supports_audio |= src.supports_audio;
    dst.supports_video |= src.supports_video;
    dst.supports_audio_out |= src.supports_audio_out;
    dst.supports_image_out |= src.supports_image_out;
    dst.supports_thinking |= src.supports_thinking;
    dst.supports_tools |= src.supports_tools;
}

fn apply_config_wire_enrichment(summary: &mut HubModelSummary, cfg: &HubModelConfigWire) -> bool {
    if let Some(mt) = cfg
        .model_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mt_tag = format!("{MODEL_TYPE_TAG_PREFIX}{mt}");
        if !summary.tags.iter().any(|t| t.eq_ignore_ascii_case(&mt_tag)) {
            summary.tags.push(mt_tag);
        }
    }
    if let Some(ctx) = cfg.resolved_context_length() {
        crate::model_meta::push_unique_prefixed_tag(
            &mut summary.tags,
            crate::model_meta::TAG_PREFIX_CONTEXT_LEN,
            &ctx.to_string(),
        );
    }
    let mut wire_caps = ModelModalityCapabilities::from_hub_wire(
        summary.pipeline_tag.as_deref(),
        &summary.tags,
        cfg.architectures.as_deref(),
        cfg.model_type.as_deref(),
        &summary.repo_id,
    );
    wire_caps.apply_config_presence(cfg.modality_presence());
    merge_modality_caps(&mut summary.modalities, wire_caps);
    let old_quant_bits = compat::quant_bits_from_hint(summary.quantization_hint.as_deref());
    let cfg_bits = cfg
        .active_quantization()
        .and_then(HubQuantizationConfigWire::effective_bits);
    if summary.quantization_hint.is_none() {
        summary.quantization_hint =
            infer_quantization_hint(None, Some(cfg), &summary.repo_id, &summary.tags);
    }
    let has_mlx_sizing_detail = cfg
        .active_quantization()
        .is_some_and(|q| q.group_size.is_some() || !q.overrides.is_empty());
    let is_already_sized_gguf =
        is_gguf_only_summary(summary) && summary.estimated_disk_bytes.is_some();
    let should_refine_disk_bytes = !is_already_sized_gguf
        && (summary.estimated_disk_bytes.is_none()
            || (has_mlx_sizing_detail
                && summary.parameter_count.is_some_and(|params| {
                    summary.estimated_disk_bytes
                        == Some(sizing::estimate_quantized_param_bytes(
                            params,
                            old_quant_bits,
                        ))
                })));
    let mut disk_bytes_refined = false;
    if should_refine_disk_bytes {
        let prev_disk_bytes = summary.estimated_disk_bytes;
        let refined = sizing::infer_estimated_disk_bytes(
            &[],
            None,
            None,
            summary.parameter_count,
            summary.quantization_hint.as_deref(),
            Some(cfg),
        );
        if refined != prev_disk_bytes {
            summary.estimated_disk_bytes = refined;
            disk_bytes_refined = true;
        }
    }
    let evaluated_verdict = infer_compatibility_verdict(&compat::CompatEvalInput {
        repo_id: &summary.repo_id,
        tags: &summary.tags,
        siblings: &[],
        safetensors: None,
        config: Some(cfg),
        pipeline_tag: summary.pipeline_tag.as_deref(),
        quantization_hint: summary.quantization_hint.as_deref(),
    });
    let overrides_listing = match evaluated_verdict {
        FlmCompatibilityVerdict::Unsupported { .. } => true,
        // The full `config.json` names an architecture that no adapter claims, so a verdict derived
        // from the listing's partial metadata is wrong. GGUF weights do not go by `config.json`.
        FlmCompatibilityVerdict::InspectRequired => {
            cfg.declares_architecture() && !is_gguf_only_summary(summary)
        }
        FlmCompatibilityVerdict::Supported { .. }
        | FlmCompatibilityVerdict::SupportedQuantized { .. } => false,
    };
    if overrides_listing {
        summary.compatibility = evaluated_verdict;
    } else if matches!(
        summary.compatibility,
        FlmCompatibilityVerdict::InspectRequired
    ) {
        summary.compatibility = match (evaluated_verdict, cfg_bits) {
            (FlmCompatibilityVerdict::Supported { arch }, Some(bits)) if bits > 0 => {
                FlmCompatibilityVerdict::SupportedQuantized { arch, bits }
            }
            (verdict, _) => verdict,
        };
    } else if let FlmCompatibilityVerdict::Supported { arch } = &summary.compatibility
        && let Some(bits) = cfg_bits.filter(|&b| b > 0)
    {
        summary.compatibility = FlmCompatibilityVerdict::SupportedQuantized {
            arch: arch.clone(),
            bits,
        };
    }
    disk_bytes_refined
}

/// Enriches a [`HubModelSummary`] using the raw bytes of a repository's `config.json`.
pub fn enrich_summary_from_config_json(summary: &mut HubModelSummary, config_bytes: &[u8]) {
    let was_sized_gguf = is_gguf_only_summary(summary) && summary.estimated_disk_bytes.is_some();
    match std::str::from_utf8(config_bytes) {
        Ok(config_str) => merge_modality_caps(
            &mut summary.modalities,
            ModelModalityCapabilities::from_config_json(
                config_str,
                &summary.repo_id,
                summary.pipeline_tag.as_deref().unwrap_or(""),
            ),
        ),
        Err(err) => {
            tracing::debug!(error = %err, repo = %summary.repo_id, "config.json payload is not valid UTF-8");
        }
    }
    let disk_bytes_refined = match serde_json::from_slice::<HubModelConfigWire>(config_bytes) {
        Ok(cfg) => apply_config_wire_enrichment(summary, &cfg),
        Err(err) => {
            tracing::debug!(error = %err, repo = %summary.repo_id, "Unable to parse config.json wire fields");
            false
        }
    };
    let should_recompute_device_fit =
        summary.device_fit.is_none() || (!was_sized_gguf && disk_bytes_refined);
    if should_recompute_device_fit {
        summary.device_fit = Some(DeviceFitSummary::estimate_for_hardware(
            summary.parameter_count,
            summary.estimated_disk_bytes,
            &summary.repo_id,
            &summary.tags,
            DeviceFitSummary::probed_hardware_profile(),
        ));
    }
}

/// Returns `true` when `summary` represents a GGUF-only model repository (tagged as GGUF and
/// lacking `SafeTensors` or `StrataPack` markers).
#[must_use]
pub(crate) fn is_gguf_only_summary(summary: &HubModelSummary) -> bool {
    if crate::ranking::is_strata_pack_summary(summary)
        || summary
            .tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case(TAG_SAFETENSORS_LOWER))
    {
        return false;
    }
    summary
        .tags
        .iter()
        .any(|t| t.eq_ignore_ascii_case(TAG_GGUF_LOWER) || t.starts_with(GGUF_QUANT_TAG_PREFIX))
}

/// Returns `true` when `summary` represents a GGUF-only repository whose `estimated_disk_bytes`
/// is missing or still a rough parameter-count fallback (e.g. from `/api/models` list responses
/// that omit sibling byte sizes).
#[must_use]
pub(crate) fn summary_needs_gguf_tree_sizing(summary: &HubModelSummary) -> bool {
    if !is_gguf_only_summary(summary) {
        return false;
    }
    summary.estimated_disk_bytes.is_none()
        || summary.estimated_disk_bytes
            == sizing::param_estimate_for_summary(
                summary.parameter_count,
                summary.quantization_hint.as_deref(),
            )
}

/// Refines a GGUF-only [`HubModelSummary`]'s `estimated_disk_bytes`, `quantization_hint`, and
/// `device_fit` from verified repository tree entries carrying real file sizes.
pub(crate) fn enrich_summary_from_repo_tree(
    summary: &mut HubModelSummary,
    entries: &[RepoTreeEntry],
) {
    if !crate::hub::is_gguf_only_repo_tree(entries) {
        return;
    }
    let Some(estimate) =
        sizing::estimate_selected_gguf_tree_bytes(entries, summary.quantization_hint.as_deref())
    else {
        return;
    };
    let has_canonical_hint = summary
        .quantization_hint
        .as_deref()
        .is_some_and(is_canonical_gguf_quant_tag);
    if !has_canonical_hint && let Some(tag) = estimate.canonical_quant_tag {
        crate::model_meta::push_unique_prefixed_tag(&mut summary.tags, GGUF_QUANT_TAG_PREFIX, &tag);
        summary.quantization_hint = Some(tag);
    }
    if estimate.disk_bytes == 0 {
        return;
    }
    summary.estimated_disk_bytes = Some(estimate.disk_bytes);
    let effective_ram_bytes = Some(if estimate.text_ram_bytes > 0 {
        estimate.text_ram_bytes
    } else {
        estimate.disk_bytes
    });
    summary.device_fit = Some(DeviceFitSummary::estimate_for_hardware(
        summary.parameter_count,
        effective_ram_bytes,
        &summary.repo_id,
        &summary.tags,
        DeviceFitSummary::probed_hardware_profile(),
    ));
}
