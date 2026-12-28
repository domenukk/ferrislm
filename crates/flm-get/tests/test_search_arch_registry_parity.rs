// verification-level: V5
//! `flm-get` cannot link `flm-model`, so search keeps its own table of declared architecture names.
//! These tests check that table against the adapter registry that actually loads models.

use std::{collections::BTreeSet, error::Error};

use flm_get::{declared_arch_names, normalize_arch_token};
use flm_model::arch::registry::{ArchError, ArchRegistry};
use serde::Serialize;

/// Adapters for embedding and reranking models, which search does not offer as chat models.
const NON_GENERATIVE_ADAPTERS: &[&str] = &[
    "bert",
    "modern-bert",
    "nomic-bert",
    "nomic-bert-moe",
    "jina-bert-v2",
    "jina-bert-v3",
    "eurobert",
    "neo-bert",
    "gemma-embedding",
    "llama-embed",
    "t5encoder",
];

/// Spellings the GGUF loader rewrites before it asks the registry.
const LOADER_GGUF_ALIASES: &[&str] = &["qwen3moe"];

#[derive(Serialize)]
struct DeclaredConfig<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    architectures: Option<[&'a str; 1]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model_type: Option<&'a str>,
}

fn registry_adapter(config: &DeclaredConfig<'_>) -> Result<Option<String>, Box<dyn Error>> {
    let json = serde_json::to_value(config)?;
    match ArchRegistry::resolve(None, &json) {
        Ok(adapter) => Ok(Some(adapter.id().as_str().to_owned())),
        Err(ArchError::NoAdapterMatched(_) | ArchError::UnsupportedFeature { .. }) => Ok(None),
        Err(other) => Err(other.into()),
    }
}

#[test]
fn every_declared_name_search_supports_has_an_adapter() -> Result<(), Box<dyn Error>> {
    let mut unknown = Vec::new();
    let mut reached = BTreeSet::new();
    for family in declared_arch_names() {
        for class in family.classes {
            let config = DeclaredConfig {
                architectures: Some([class]),
                model_type: None,
            };
            match registry_adapter(&config)? {
                Some(id) => {
                    reached.insert(id);
                }
                None => unknown.push(format!("{} class {class}", family.canonical)),
            }
        }
        for model_type in family.model_types {
            let config = DeclaredConfig {
                architectures: None,
                model_type: Some(model_type),
            };
            match registry_adapter(&config)? {
                Some(id) => {
                    reached.insert(id);
                }
                None => unknown.push(format!("{} model_type {model_type}", family.canonical)),
            }
        }
        for gguf in family.gguf {
            if !LOADER_GGUF_ALIASES.contains(gguf) && ArchRegistry::resolve_gguf(gguf).is_err() {
                unknown.push(format!("{} gguf {gguf}", family.canonical));
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "search reports architectures that no adapter claims: {unknown:#?}"
    );

    let missing: Vec<&str> = ArchRegistry::all_adapters()
        .into_iter()
        .map(|adapter| adapter.id().as_str())
        .filter(|id| !reached.contains(*id) && !NON_GENERATIVE_ADAPTERS.contains(id))
        .collect();
    assert!(
        missing.is_empty(),
        "adapters that search never reports as supported: {missing:?}"
    );
    Ok(())
}

#[test]
fn every_gguf_architecture_the_loader_accepts_is_known_to_search() {
    let table: BTreeSet<&str> = declared_arch_names()
        .into_iter()
        .flat_map(|family| family.gguf.iter().copied())
        .collect();
    let missing: Vec<&str> = ArchRegistry::GGUF_ARCH_TABLE
        .iter()
        .filter(|(adapter, _, _)| !NON_GENERATIVE_ADAPTERS.contains(adapter))
        .flat_map(|(_, primary, aliases)| std::iter::once(primary).chain(aliases.iter()))
        .copied()
        .filter(|name| !table.contains(name.to_ascii_lowercase().replace('-', "_").as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "GGUF architectures with an adapter but no search entry: {missing:?}"
    );
}

#[test]
fn repository_names_are_not_architecture_names() {
    for name in [
        "mistralai/some-model",
        "granite-extended-4",
        "glm-5.9",
        "llama-like-7b",
    ] {
        assert_eq!(normalize_arch_token(name), None, "{name}");
    }
}
