#![forbid(unsafe_code)]
//! `[adapters]` section of `agent.toml`: control vectors and activation steering (`L145.D.1`,
//! `docs/design/llama_cpp_parity_ecosystem.md` §6.1, §6.3).

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;

/// Dotted key of `[adapters].control_vectors[*].path` in diagnostics.
pub const ADAPTERS_CONTROL_VECTOR_PATH_KEY: &str = "adapters.control_vectors.path";

/// Dotted key of `[adapters].control_vectors[*].scale` in diagnostics.
pub const ADAPTERS_CONTROL_VECTOR_SCALE_KEY: &str = "adapters.control_vectors.scale";

/// Dotted key of `[adapters].control_vector_layers` in diagnostics.
pub const ADAPTERS_CONTROL_VECTOR_LAYERS_KEY: &str = "adapters.control_vector_layers";

/// Default linear scale `s` applied to a control vector when omitted (`1.0`).
pub const DEFAULT_CONTROL_VECTOR_SCALE: f32 = 1.0;

const fn default_control_vector_scale() -> f32 {
    DEFAULT_CONTROL_VECTOR_SCALE
}

/// One control-vector file entry in `[adapters] control_vectors = [{ path, scale }]` (`L145.D.1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlVectorEntryConfig {
    /// Filesystem path to the `.gguf` or `.safetensors` control-vector file.
    pub path: String,
    /// Linear scaling factor `s` applied to all `direction.<l>` tensors in this file.
    #[serde(default = "default_control_vector_scale")]
    pub scale: f32,
}

impl Default for ControlVectorEntryConfig {
    fn default() -> Self {
        Self {
            path: String::new(),
            scale: DEFAULT_CONTROL_VECTOR_SCALE,
        }
    }
}

impl PartialEq for ControlVectorEntryConfig {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path && self.scale.to_bits() == other.scale.to_bits()
    }
}

impl Eq for ControlVectorEntryConfig {}

impl ControlVectorEntryConfig {
    /// Construct a scaled control-vector entry `(path, scale)`.
    #[must_use]
    pub fn new(path: impl Into<String>, scale: f32) -> Self {
        Self {
            path: path.into(),
            scale,
        }
    }

    /// Construct an unscaled (`scale = 1.0`) control-vector entry.
    #[must_use]
    pub fn unscaled(path: impl Into<String>) -> Self {
        Self::new(path, DEFAULT_CONTROL_VECTOR_SCALE)
    }

    /// Validate that `path` is non-empty and `scale` is finite.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if `path` is blank or `scale` is `NaN`/`±inf`.
    pub fn validate(&self, index: usize) -> Result<(), ConfigError> {
        if self.path.trim().is_empty() {
            return Err(ConfigError::InvalidValue {
                key: format!("{ADAPTERS_CONTROL_VECTOR_PATH_KEY}[{index}]"),
                value: self.path.clone(),
                expected: "non-empty control vector file path".to_owned(),
            });
        }
        if !self.scale.is_finite() {
            return Err(ConfigError::InvalidValue {
                key: format!("{ADAPTERS_CONTROL_VECTOR_SCALE_KEY}[{index}]"),
                value: self.scale.to_string(),
                expected: "finite floating-point scale".to_owned(),
            });
        }
        Ok(())
    }
}

/// `[adapters]` section of `agent.toml` (`L145.D.1`, `docs/design/llama_cpp_parity_ecosystem.md` §6.1).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptersConfig {
    /// Control vector files and their linear scales `[{ path = "...", scale = 0.7 }]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub control_vectors: Vec<ControlVectorEntryConfig>,
    /// Optional inclusive layer range `[start, end]` limiting control-vector application.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_vector_layers: Option<[usize; 2]>,
}

impl AdaptersConfig {
    /// `true` when no adapters or layer ranges are configured.
    #[must_use]
    pub const fn is_default(&self) -> bool {
        self.control_vectors.is_empty() && self.control_vector_layers.is_none()
    }

    /// `true` when at least one control-vector file is configured.
    #[must_use]
    pub const fn has_control_vectors(&self) -> bool {
        !self.control_vectors.is_empty()
    }

    /// Validate all control-vector entries and the optional `[start, end]` layer range.
    ///
    /// # Errors
    /// Returns [`ConfigError::InvalidValue`] if any entry is invalid or `start > end`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (idx, entry) in self.control_vectors.iter().enumerate() {
            entry.validate(idx)?;
        }
        if let Some([start, end]) = self.control_vector_layers
            && start > end
        {
            return Err(ConfigError::InvalidValue {
                key: ADAPTERS_CONTROL_VECTOR_LAYERS_KEY.to_owned(),
                value: format!("[{start}, {end}]"),
                expected: "inclusive layer range [start, end] with start <= end".to_owned(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::FlmConfig;

    #[test]
    fn parses_adapters_toml_and_validates_layer_range() -> Result<(), ConfigError> {
        let toml_text = r#"
[adapters]
control_vectors = [
    { path = "vectors/honesty.gguf", scale = 0.7 },
    { path = "vectors/concise.safetensors" },
]
control_vector_layers = [10, 24]
"#;
        let cfg = FlmConfig::from_toml(toml_text)?;
        assert_eq!(cfg.adapters.control_vectors.len(), 2);
        assert_eq!(cfg.adapters.control_vectors[0].path, "vectors/honesty.gguf");
        assert!((cfg.adapters.control_vectors[0].scale - 0.7).abs() < 1e-6);
        assert_eq!(
            cfg.adapters.control_vectors[1].path,
            "vectors/concise.safetensors"
        );
        assert!(
            (cfg.adapters.control_vectors[1].scale - DEFAULT_CONTROL_VECTOR_SCALE).abs() < 1e-6
        );
        assert_eq!(cfg.adapters.control_vector_layers, Some([10, 24]));

        let bad_range = AdaptersConfig {
            control_vectors: vec![ControlVectorEntryConfig::unscaled("vec.gguf")],
            control_vector_layers: Some([25, 10]),
        };
        assert!(bad_range.validate().is_err());
        Ok(())
    }
}
