//! `LoRA` adapter loading and attachment logic for dynamic fine-tuned weights.

use std::path::{Path, PathBuf};

pub use crate::modules::lora::{attach_lora_adapters, find_lora_path};

pub(crate) fn find_prerouter_path(dir: &Path) -> Option<PathBuf> {
    let p_8b = dir.join("prerouter_edge0_8b.safetensors");
    if p_8b.exists() {
        return Some(p_8b);
    }
    let p_35b = dir.join("prerouter_edge0_35b.safetensors");
    if p_35b.exists() {
        return Some(p_35b);
    }
    let p_generic = dir.join("prerouter.safetensors");
    if p_generic.exists() {
        return Some(p_generic);
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(err) => {
            tracing::trace!(error = %err, "Failed to read directory for prerouter");
            return None;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::debug!(error = %err, "failed reading directory entry while scanning for prerouter");
                continue;
            }
        };
        let path = entry.path();
        if let Some(file_name) = path.file_name().and_then(|n| n.to_str())
            && file_name.starts_with("prerouter")
            && file_name.ends_with(".safetensors")
        {
            return Some(path);
        }
    }
    None
}
