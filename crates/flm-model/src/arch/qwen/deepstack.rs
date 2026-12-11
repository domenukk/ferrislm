//! Qwen3-VL `DeepStack` intermediate visual residual injection (`L110.M.1`, `ollama:model/models/qwen3vl/model.go:132-158`).

pub use flm_ops::kernels::{
    DeepStackVisualEmbeds, Qwen3VlTextDecoder, inject_deepstack_visual_residual,
};
use serde_json::Value;

/// Field name in `vision_config` specifying `ViT` layers extracted for `DeepStack` injection.
pub const FIELD_DEEPSTACK_VISUAL_INDEXES: &str = "deepstack_visual_indexes";

/// Extract the `deepstack_visual_indexes` array from a `Qwen3-VL` `config.json` (either top-level or inside `vision_config`).
#[must_use]
pub fn extract_deepstack_visual_indexes(config_json: &Value) -> Vec<usize> {
    let candidates = [
        config_json
            .get("vision_config")
            .and_then(|v| v.get(FIELD_DEEPSTACK_VISUAL_INDEXES)),
        config_json.get(FIELD_DEEPSTACK_VISUAL_INDEXES),
    ];
    for candidate in candidates.into_iter().flatten() {
        if let Some(arr) = candidate.as_array() {
            let mut parsed = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(v) = item.as_u64()
                    && let Ok(idx) = usize::try_from(v)
                {
                    parsed.push(idx);
                }
            }
            if !parsed.is_empty() {
                return parsed;
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_deepstack_visual_indexes_from_vision_config() {
        let cfg: Value = serde_json::from_str(
            r#"{
                "vision_config": {
                    "deepstack_visual_indexes": [8, 16, 24]
                }
            }"#,
        )
        .expect("valid json");
        assert_eq!(extract_deepstack_visual_indexes(&cfg), vec![8, 16, 24]);
    }
}
