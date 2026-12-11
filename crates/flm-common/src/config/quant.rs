//! Quantization configuration structures.

use serde::{Deserialize, Serialize};

/// Default quantization group size (`64`).
pub const DEFAULT_QUANT_GROUP_SIZE: usize = 64;
/// Default quantization bit width (`4`).
pub const DEFAULT_QUANT_BITS: usize = 4;
/// Default quantization mode (`"affine"`) used when MLX configs omit `"mode"`.
pub const DEFAULT_QUANT_MODE: &str = "affine";

fn default_quant_mode() -> String {
    DEFAULT_QUANT_MODE.to_owned()
}

/// Configuration for quantized weights in the model.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct QuantConfig {
    /// Number of elements sharing one scale and bias (typically 64).
    pub group_size: usize,
    /// Number of bits per quantized weight value (typically 4).
    pub bits: usize,
    /// Quantization mode (defaults to `"affine"` when omitted in MLX `quantization` tables).
    #[serde(default = "default_quant_mode")]
    pub mode: String,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            group_size: DEFAULT_QUANT_GROUP_SIZE,
            bits: DEFAULT_QUANT_BITS,
            mode: default_quant_mode(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlx_quant_config_without_mode_defaults_to_affine() {
        let parsed: QuantConfig =
            serde_json::from_str(r#"{"group_size": 64, "bits": 8}"#).expect("parse mlx quant");
        assert_eq!(parsed.group_size, DEFAULT_QUANT_GROUP_SIZE);
        assert_eq!(parsed.bits, 8);
        assert_eq!(parsed.mode, DEFAULT_QUANT_MODE);
    }
}
