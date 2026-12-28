//! What a repository declares about its own architecture, as opposed to what its name suggests.
#![forbid(unsafe_code)]

use super::{
    super::{GGUF_ARCH_TAG_PREFIX, HubModelConfigWire, MODEL_TYPE_TAG_PREFIX},
    arch::is_unimplemented_variant_token,
    families::{arch_family_for_class, arch_family_for_gguf, arch_family_for_model_type},
};

/// `general.architecture` of the trunk in a multi-file `StrataPack`, which has its own loader.
const GGUF_ARCH_STRATA_TRUNK: &str = "qwen4exp";
const ARCH_CANONICAL_QWEN4_EXP: &str = "qwen4_exp";

/// Weight container the loader will read, which decides which declaration it goes by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum WeightContainer {
    /// `SafeTensors` weights described by `config.json`.
    SafeTensors,
    /// GGUF weights described by their own metadata.
    Gguf,
    /// `model-skeleton.gguf` + `experts.bin`.
    StrataPack,
}

/// Architecture identities read from `config.json` and GGUF metadata.
#[derive(Debug, Default)]
pub(super) struct ArchEvidence {
    classes: Vec<String>,
    model_type: Option<String>,
    gguf: Option<String>,
}

fn non_empty_lower(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_ascii_lowercase())
}

fn declared_tag_value(lower_tags: &[String], prefix: &str) -> Option<String> {
    lower_tags
        .iter()
        .find_map(|tag| tag.strip_prefix(prefix))
        .and_then(non_empty_lower)
}

/// Keeps the tags that carry an architecture the checkpoint itself declares.
pub(super) fn declared_arch_tags(lower_tags: &[String]) -> Vec<String> {
    lower_tags
        .iter()
        .filter(|tag| {
            tag.starts_with(MODEL_TYPE_TAG_PREFIX) || tag.starts_with(GGUF_ARCH_TAG_PREFIX)
        })
        .cloned()
        .collect()
}

impl ArchEvidence {
    /// Collects declarations from `config.json` and from the `model_type:` / `gguf_arch:` tags
    /// that wire conversion derives from the same metadata.
    pub(super) fn gather(config: Option<&HubModelConfigWire>, lower_tags: &[String]) -> Self {
        let classes = config
            .into_iter()
            .flat_map(|cfg| cfg.architectures.iter().flatten())
            .filter_map(|class| non_empty_lower(class))
            .collect();
        let model_type = config
            .and_then(|cfg| cfg.model_type.as_deref())
            .and_then(non_empty_lower)
            .or_else(|| declared_tag_value(lower_tags, MODEL_TYPE_TAG_PREFIX));
        Self {
            classes,
            model_type,
            gguf: declared_tag_value(lower_tags, GGUF_ARCH_TAG_PREFIX),
        }
    }

    /// `true` once the checkpoint names its architecture, so its repository name must be ignored.
    pub(super) const fn is_declared(&self) -> bool {
        !self.classes.is_empty() || self.model_type.is_some() || self.gguf.is_some()
    }

    /// Resolves the declared architecture the way the loader for `container` does: a non-empty
    /// `architectures` list decides on its own, `model_type` only counts without one, and GGUF
    /// weights go by their own metadata.
    pub(super) fn supported_family(&self, container: WeightContainer) -> Option<&'static str> {
        match (container, self.gguf.as_deref()) {
            (WeightContainer::StrataPack, Some(GGUF_ARCH_STRATA_TRUNK)) => {
                return Some(ARCH_CANONICAL_QWEN4_EXP);
            }
            (WeightContainer::Gguf, Some(gguf)) => return arch_family_for_gguf(gguf),
            _ => {}
        }
        if !self.classes.is_empty() {
            return self
                .classes
                .iter()
                .filter(|class| !is_unimplemented_variant_token(class))
                .find_map(|class| arch_family_for_class(class));
        }
        if let Some(model_type) = self.model_type.as_deref() {
            return arch_family_for_model_type(model_type);
        }
        self.gguf.as_deref().and_then(arch_family_for_gguf)
    }
}
