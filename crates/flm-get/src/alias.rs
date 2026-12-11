//! First-party flagship short-alias resolution and dynamic Hugging Face Hub discovery lookup.
use crate::{
    constants as c,
    search::{PinnedModelCatalog, normalize_short_model_key},
    search_wire::parse_active_param_token_from_text,
    types::RepoId,
};

const HF_URI_SCHEME_PREFIX: &str = "hf://";
const HF_HTTPS_PREFIX: &str = "https://huggingface.co/";
const HF_HTTP_PREFIX: &str = "http://huggingface.co/";
const OWNER_REPO_FOLDER_SEP: &str = "--";

/// Resolve a first-party flagship short model alias string to its canonical repository identifier.
#[must_use]
pub fn resolve_short_alias(trimmed: &str) -> Option<&'static str> {
    let lower = trimmed.trim().to_ascii_lowercase();
    match lower.as_str() {
        s if s == c::SHORT_ALIAS_8B
            || matches!(
                s,
                "8b" | "edge08b" | "edge0-8b-preview" | "edge0-8b-a1b-preview"
            ) =>
        {
            Some(c::ALIAS_REPO_8B)
        }
        s if s == c::SHORT_ALIAS_35B
            || s == c::SHORT_ALIAS_32B
            || matches!(
                s,
                "35b"
                    | "edge035b"
                    | "edge0-35b-a3b-preview"
                    | "32b"
                    | "edge032b"
                    | "edge0/edge0-32b"
                    | "edge0/edge0-32b-preview"
            ) =>
        {
            Some(c::ALIAS_REPO_35B)
        }
        s if s == c::SHORT_ALIAS_120B || s == "edge0-120b-q3k" => Some(c::ALIAS_REPO_120B),
        s if s == c::SHORT_ALIAS_120B_NVFP4 => Some(c::ALIAS_REPO_120B_NVFP4),
        s if s == c::SHORT_ALIAS_145B || s == "edge0-145b-q3k" => Some(c::ALIAS_REPO_145B),
        s if s == c::SHORT_ALIAS_145B_NVFP4 => Some(c::ALIAS_REPO_145B_NVFP4),
        s if s == c::SHORT_ALIAS_GEMMA4_E2B || s == "gemma-4-e2b-it-4bit" => {
            Some(c::ALIAS_REPO_GEMMA4_E2B)
        }
        s if s == c::SHORT_ALIAS_GEMMA4_E4B || s == "gemma-4-e4b-it-mlx-4bit" => {
            Some(c::ALIAS_REPO_GEMMA4_E4B)
        }
        s if s == c::SHORT_ALIAS_QWEN35_0_8B || s == "qwen3.5-0.8b-mlx-4bit" => {
            Some(c::ALIAS_REPO_QWEN35_0_8B)
        }
        s if s == c::SHORT_ALIAS_QWEN35_2B || s == "qwen3.5-2b-mlx-4bit" => {
            Some(c::ALIAS_REPO_QWEN35_2B)
        }
        s if s == c::SHORT_ALIAS_QWEN35_4B || s == "qwen3.5-4b-mlx-4bit" => {
            Some(c::ALIAS_REPO_QWEN35_4B)
        }
        s if s == c::SHORT_ALIAS_QWEN35_9B || s == "qwen3.5-9b-mlx-4bit" => {
            Some(c::ALIAS_REPO_QWEN35_9B)
        }
        s if s == c::SHORT_ALIAS_QWEN38_27B || s == "qwen3.8-27b-mlx-4bit" => {
            Some(c::ALIAS_REPO_QWEN38_27B)
        }
        s if s == c::SHORT_ALIAS_INKLING2_MINI || s == "inkling-2-mini-gguf" => {
            Some(c::ALIAS_REPO_INKLING2_MINI)
        }
        s if s == c::SHORT_ALIAS_GIGACHAT4_37B
            || matches!(s, "gigachat4-37b-a4b" | "gigachat4-37b-a4b-mlx-4bit") =>
        {
            Some(c::ALIAS_REPO_GIGACHAT4_37B)
        }
        _ => None,
    }
}

/// Resolves a model identifier against first-party flagship aliases and the runtime cache of
/// models discovered from Hugging Face Hub `/api/models`.
#[must_use]
pub fn resolve_dynamic_repo_id(trimmed: &str) -> Option<String> {
    if let Some(first_party) = resolve_short_alias(trimmed) {
        return Some(first_party.to_owned());
    }
    PinnedModelCatalog::find_cached_model(trimmed).map(|summary| summary.repo_id)
}

fn strip_hub_uri_prefix(raw: &str) -> &str {
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let after_prefix = if lower.starts_with(HF_URI_SCHEME_PREFIX) {
        trimmed.get(HF_URI_SCHEME_PREFIX.len()..).unwrap_or(trimmed)
    } else if lower.starts_with(HF_HTTPS_PREFIX) {
        trimmed.get(HF_HTTPS_PREFIX.len()..).unwrap_or(trimmed)
    } else if lower.starts_with(HF_HTTP_PREFIX) {
        trimmed.get(HF_HTTP_PREFIX.len()..).unwrap_or(trimmed)
    } else {
        trimmed
    };
    after_prefix.trim_matches('/')
}

fn strip_uri_qualifier(cleaned: &str) -> &str {
    let without_rev = match cleaned.split_once('@') {
        Some((head, _)) if !head.is_empty() => head,
        _ => cleaned,
    };
    match without_rev.split_once(':') {
        Some((head, _)) if !head.is_empty() && !without_rev.contains("://") => head,
        _ => without_rev,
    }
}

const GENERIC_PACK_QUANT_SUFFIXES: &[&str] = &[
    "-nvfp4", "-mxfp4", "-fp4", "-fp8", "-q3k", "-q3_k", "-q4k", "-q4_k", "-q4_k_m", "-q4_k_s",
    "-q5_k_m", "-q6_k", "-q8_0", "-iq4_nl", "-iq4_xs", "-gguf",
];

fn strip_generic_quant_suffix(name: &str) -> Option<&str> {
    for suffix in GENERIC_PACK_QUANT_SUFFIXES {
        if let Some(base) = name.strip_suffix(suffix)
            && !base.is_empty()
        {
            return Some(base);
        }
    }
    None
}

fn strip_active_moe_suffix(name: &str) -> Option<&str> {
    let (prefix, tail) = name.rsplit_once('-')?;
    if prefix.is_empty() {
        return None;
    }
    parse_active_param_token_from_text(tail).map(|_active_params| prefix)
}

fn push_unique_candidate(out: &mut Vec<String>, candidate: &str) {
    let trimmed = candidate.trim().trim_matches('/');
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return;
    }
    if !out.iter().any(|existing| existing == trimmed) {
        out.push(trimmed.to_owned());
    }
}

fn push_repo_candidates(out: &mut Vec<String>, repo_str: &str) {
    match RepoId::parse(repo_str) {
        Ok(repo) => {
            let dashed = format!("{}{OWNER_REPO_FOLDER_SEP}{}", repo.owner(), repo.name());
            push_unique_candidate(out, &dashed);
            push_unique_candidate(out, &dashed.to_ascii_lowercase());
            let folder = repo.folder_name();
            push_unique_candidate(out, folder);
            push_unique_candidate(out, &folder.to_ascii_lowercase());
            let short_key = normalize_short_model_key(folder);
            push_unique_candidate(&mut *out, &short_key);
            if let Some(quant_stripped) = strip_generic_quant_suffix(&short_key) {
                push_unique_candidate(out, quant_stripped);
                if let Some(base) = strip_active_moe_suffix(quant_stripped) {
                    push_unique_candidate(out, base);
                }
            }
            if let Some(base) = strip_active_moe_suffix(&short_key) {
                push_unique_candidate(out, base);
            }
        }
        Err(err) => {
            tracing::trace!(error = %err, repo = repo_str, "candidate string is not an owner/repo identifier");
        }
    }
}

/// Resolves deduplicated candidate local folder names for a model identifier.
///
/// Expands raw identifiers, `owner--repo` layouts, short repository names, normalized keys,
/// dynamic Hub aliases, and cached [`PinnedModelCatalog`] entries.
#[must_use]
pub fn candidate_folder_names(input: &str) -> Vec<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    let cleaned = strip_hub_uri_prefix(trimmed);
    let core = strip_uri_qualifier(cleaned);

    push_unique_candidate(&mut out, cleaned);
    push_unique_candidate(&mut out, &cleaned.to_ascii_lowercase());
    push_unique_candidate(&mut out, core);
    push_unique_candidate(&mut out, &core.to_ascii_lowercase());

    if core.contains('/') {
        push_repo_candidates(&mut out, core);
        if let Some((_, short_name)) = core.rsplit_once('/') {
            push_unique_candidate(&mut out, short_name);
            push_unique_candidate(&mut out, &short_name.to_ascii_lowercase());
        }
    }

    let short_key = normalize_short_model_key(core);
    push_unique_candidate(&mut out, &short_key);
    if let Some(quant_stripped) = strip_generic_quant_suffix(&short_key) {
        push_unique_candidate(&mut out, quant_stripped);
    }

    let stripped_core_moe = strip_active_moe_suffix(&core.to_ascii_lowercase()).map(str::to_owned);
    if let Some(ref base) = stripped_core_moe {
        push_unique_candidate(&mut out, base);
    }
    let stripped_key_moe = strip_active_moe_suffix(&short_key).map(str::to_owned);
    if let Some(ref base) = stripped_key_moe {
        push_unique_candidate(&mut out, base);
    }

    for maybe_probe in [
        Some(core),
        Some(short_key.as_str()),
        stripped_core_moe.as_deref(),
        stripped_key_moe.as_deref(),
    ] {
        if let Some(probe) = maybe_probe
            && let Some(resolved_repo) = resolve_dynamic_repo_id(probe)
        {
            push_repo_candidates(&mut out, &resolved_repo);
        }
    }

    let needle_base = stripped_key_moe.as_deref().unwrap_or(short_key.as_str());
    for m in PinnedModelCatalog::official_models() {
        let m_key = normalize_short_model_key(&m.model_name);
        let m_base = strip_active_moe_suffix(&m_key).unwrap_or(m_key.as_str());
        if m.repo_id.eq_ignore_ascii_case(core)
            || m.model_name.eq_ignore_ascii_case(core)
            || m_key == short_key
            || (!needle_base.is_empty() && m_base == needle_base)
        {
            push_unique_candidate(&mut out, &m.model_name);
            push_unique_candidate(&mut out, &m.model_name.to_ascii_lowercase());
            push_repo_candidates(&mut out, &m.repo_id);
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::candidate_folder_names;
    use crate::{
        modality::ModelModalityCapabilities,
        search::{
            FlmCompatibilityVerdict, HubModelSummary, HubRepoAccessMetadata, PinnedModelCatalog,
            format_parameter_count,
        },
    };

    #[test]
    fn test_candidate_folder_names_resolves_uris_aliases_and_catalog_models() {
        let hf_cands = candidate_folder_names("hf://Qwen/Qwen3-4B");
        assert!(hf_cands.contains(&"Qwen--Qwen3-4B".to_owned()));
        assert!(hf_cands.contains(&"Qwen3-4B".to_owned()));
        assert!(hf_cands.contains(&"qwen3-4b".to_owned()));

        let url_cands =
            candidate_folder_names("https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit");
        assert!(url_cands.contains(&"mlx-community--Qwen3.5-0.8B-4bit".to_owned()));
        assert!(url_cands.contains(&"Qwen3.5-0.8B-4bit".to_owned()));
        assert!(url_cands.contains(&"qwen3.5-0.8b".to_owned()));
        assert!(url_cands.contains(&"mlx-community--Qwen3.5-0.8B-MLX-4bit".to_owned()));

        let alias_cands = candidate_folder_names("edge0-8b");
        assert!(alias_cands.contains(&"edge0-8b".to_owned()));
        assert!(alias_cands.contains(&"Edge0--Edge0-8B-A1B-preview".to_owned()));
        assert!(alias_cands.contains(&"Edge0-8B-A1B-preview".to_owned()));

        let moe_cands = candidate_folder_names("edge0-8b-a1b");
        assert!(moe_cands.contains(&"edge0-8b".to_owned()));
        assert!(moe_cands.contains(&"Edge0--Edge0-8B-A1B-preview".to_owned()));

        PinnedModelCatalog::record_discovered_models(&[HubModelSummary {
            repo_id: "mlx-community/gemma-4-e4b-it-4bit".to_owned(),
            author: "mlx-community".to_owned(),
            model_name: "gemma-4-e4b-it-4bit".to_owned(),
            downloads: 100,
            likes: 10,
            trending_score: 5.0,
            parameter_count: Some(4_000_000_000),
            formatted_params: format_parameter_count(Some(4_000_000_000)),
            estimated_disk_bytes: Some(2_500_000_000),
            quantization_hint: Some("4bit".to_owned()),
            pipeline_tag: Some("image-text-to-text".to_owned()),
            tags: vec!["safetensors".to_owned()],
            last_modified: None,
            created_at: None,
            modalities: ModelModalityCapabilities::default(),
            device_fit: None,
            is_pinned_official: false,
            compatibility: FlmCompatibilityVerdict::SupportedQuantized {
                arch: "gemma4".to_owned(),
                bits: 4,
            },
            optimal_rank: None,
            repo_access: HubRepoAccessMetadata::default(),
        }]);
        let gemma_cands = candidate_folder_names("gemma-4-e4b");
        assert!(gemma_cands.contains(&"gemma-4-e4b-it-4bit".to_owned()));
        assert!(gemma_cands.contains(&"mlx-community--gemma-4-e4b-it-4bit".to_owned()));
    }
}
