//! Strongly-typed manifest schema for `Looped-Qwen4-35B-A3B` Loop Adapters (`Track L207.C`).
//!
//! Covers `v3` `sushi/default_t{2,3}`, `v4` `mlx/default_t{2,3}`, and `alesha_v3` (`T=1..8`).

use std::collections::BTreeSet;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use flm_common::{Error, Result};
use serde::{Deserialize, Serialize};

use super::super::config::StrataGeometry;

/// Default loop adapter manifest filename in a Strata pack or adapter directory.
pub const FILE_LOOP_ADAPTER_MANIFEST: &str = "loop_adapter_mlx.json";
/// Default loop adapter `SafeTensors` filename in a Strata pack or adapter directory.
pub const FILE_LOOP_ADAPTER_WEIGHTS: &str = "loop_adapter_mlx.safetensors";
/// Alternate `alesha_v3` manifest filename.
pub const FILE_ALESHA_V3_MANIFEST: &str = "ckpt_best_alesha_v3.json";
/// Alternate `alesha_v3` `SafeTensors` filename.
pub const FILE_ALESHA_V3_WEIGHTS: &str = "ckpt_best_alesha_v3.safetensors";

/// Minimum permitted loop pass count (`1`, supporting `alesha_v3` `T=1..8`).
pub const MIN_LOOP_ADAPTER_PASSES: usize = 1;
/// Maximum permitted loop pass count (`8`, supporting `alesha_v3` `T=1..8`).
pub const MAX_LOOP_ADAPTER_PASSES: usize = 8;

/// Source hidden state fed into [`super::ops::HcCrossPassMixerLayerWeights`] on pass `p >= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MixerSource {
    /// Exit state of the looped core (`core_end - 1`) from the immediately preceding pass `p - 1`.
    #[default]
    #[serde(rename = "core_exit")]
    CoreExit,
}

/// Normalization mode mapping normalized previous-pass state `ns` to `s_hat` in `HCWorkspaceEntry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SHatMode {
    /// Rescale `ns` by per-stream anchor RMS: `s_hat_h = ns_h * rms_a_h`.
    #[default]
    #[serde(rename = "rms_match")]
    RmsMatch,
    /// Use `ns_h` directly without anchor RMS rescaling.
    #[serde(rename = "direct")]
    Direct,
}

/// Reference pass selected for `LoopCD-Hidden` contrastive hidden decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LoopCdRef {
    /// Contrast final pass `T - 1` against pass-`0` core exit hidden state.
    #[default]
    #[serde(rename = "first")]
    First,
    /// Contrast final pass `T - 1` against immediately preceding pass `T - 2` core exit state.
    #[serde(rename = "prev")]
    Prev,
}

/// RMS matching granularity for `LoopCD-Hidden`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LoopCdRmsMode {
    /// Match RMS independently for each Hyper-Connection stream `0..hc_count`.
    #[default]
    #[serde(rename = "per_stream")]
    PerStream,
    /// Match a single global RMS over the full `[hc_count * hidden_size]` vector.
    #[serde(rename = "global")]
    Global,
}

/// Nonlinearity inside low-rank workspace entry and cross-pass mixer projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum LoopAdapterActivation {
    /// `SiLU(z) = z / (1 + exp(-z))` (default).
    #[default]
    #[serde(rename = "silu")]
    Silu,
    /// Identity / linear bottleneck (`W_up @ (W_down @ x)`).
    #[serde(rename = "linear")]
    Linear,
}

const fn default_true() -> bool {
    true
}

/// Strongly-typed manifest parsed from `loop_adapter_mlx.json` or `ckpt_best_alesha_v3.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopAdapterManifest {
    /// Manifest format identifier (e.g. `"mlx_serve_looped_qwen4_exp_v1"`).
    #[serde(default)]
    pub format: String,
    /// Original training checkpoint filename if recorded.
    #[serde(default)]
    pub source_ckpt: Option<String>,
    /// Source checkpoint schema identifier (e.g. `"looped_qwen4_exp_v1"`).
    #[serde(default)]
    pub source_schema: Option<String>,
    /// Optional SHA-256 hex digest of the `SafeTensors` file.
    #[serde(default)]
    pub sha256: Option<String>,
    /// Number of core passes `T` (`1..=8`; `2` or `3` for `default_t{2,3}`, `1..=8` for `alesha_v3`).
    pub num_passes: usize,
    /// Inclusive starting physical layer index of the looped core (`12` for Qwen4-35B-A3B).
    pub core_start: usize,
    /// Exclusive ending physical layer index of the looped core (`28` for Qwen4-35B-A3B).
    pub core_end: usize,
    /// Number of Hyper-Connection streams (`4`).
    pub hc_count: usize,
    /// Per-stream hidden width (`2048` or `2560`).
    pub hidden_size: usize,
    /// Physical layer indices inside `core_start..core_end` carrying cross-pass mixers (`[15, 19, 23, 27]`).
    #[serde(default)]
    pub mixer_layers: Vec<usize>,
    /// State source fed to cross-pass mixers (`"core_exit"`).
    #[serde(default)]
    pub mixer_source: MixerSource,
    /// Scaling mode for `s_hat` in `HCWorkspaceEntry` (`"rms_match"`).
    #[serde(default)]
    pub s_hat_mode: SHatMode,
    /// When `true` (`v4`), RMS-matches low-rank delta `acc` and bounds gates through `tanh`.
    #[serde(default)]
    pub delta_rms_match: bool,
    /// When `true` (`v3`/`sushi`), `tanh` is pre-folded into `gm`, `gamma`, and `one_plus_dkappa`.
    #[serde(default)]
    pub sushi_compat: bool,
    /// Whether zero-rank / zero-weight `LoRA` tensors were stripped on export.
    #[serde(default = "default_true")]
    pub strip_zero_loras: bool,
    /// Maximum pass count covered by explicit per-pass tensors during training.
    #[serde(default)]
    pub max_trained_passes: Option<usize>,
    /// Number of trailing coda layers with optional `LoRA` adapters (`0` when stripped/unused).
    #[serde(default)]
    pub coda_lora_layers: usize,
    /// Rank of optional gate `LoRA` pairs (`0` skips `LoRA` with zero overhead).
    #[serde(default)]
    pub gate_lora_rank: usize,
    /// Rank of optional coda gate `LoRA` pairs (`0` skips `LoRA` with zero overhead).
    #[serde(default)]
    pub coda_gate_lora_rank: usize,
    /// Contrastive decoding strength `omega` for `LoopCD-Hidden` (`0.0` disables).
    #[serde(default)]
    pub loop_cd_omega: f32,
    /// Reference pass for `LoopCD-Hidden` (`"first"` or `"prev"`).
    #[serde(default)]
    pub loop_cd_ref: LoopCdRef,
    /// RMS matching scope for `LoopCD-Hidden` (`"per_stream"` or `"global"`).
    #[serde(default)]
    pub loop_cd_rms_mode: LoopCdRmsMode,
    /// Whether `LoopCD-Hidden` RMS-matches the reference hidden state before contrasting.
    #[serde(default = "default_true")]
    pub loop_cd_rms_match: bool,
    /// Whether `DFlash` speculative bridge weights are bundled.
    #[serde(default)]
    pub has_dflash_bridges: bool,
    /// Declared low-rank weight dtype string (e.g. `"bfloat16"`).
    #[serde(default)]
    pub dtype: Option<String>,
    /// Expected tensor count in the accompanying `SafeTensors` file if recorded.
    #[serde(default)]
    pub tensor_count: Option<usize>,
    /// Bottleneck activation inside `HCWorkspaceEntry` and `HCCrossPassMixer` (default `SiLU`).
    #[serde(default)]
    pub activation: LoopAdapterActivation,
}

impl LoopAdapterManifest {
    /// Parses and validates a [`LoopAdapterManifest`] from JSON text.
    ///
    /// # Errors
    /// Returns [`Error::Config`] on JSON syntax errors or failed invariant checks.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let parsed: Self = serde_json::from_str(json)
            .map_err(|err| Error::Config(format!("invalid loop adapter manifest JSON: {err}")))?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Parses and validates a [`LoopAdapterManifest`] from raw UTF-8 JSON bytes.
    ///
    /// # Errors
    /// Returns [`Error::Config`] on invalid UTF-8, invalid JSON, or failed invariant checks.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let text = std::str::from_utf8(bytes)
            .map_err(|err| Error::Config(format!("loop adapter manifest invalid UTF-8: {err}")))?;
        Self::from_json_str(text)
    }

    /// Loads and validates a [`LoopAdapterManifest`] from a JSON file on disk.
    ///
    /// # Errors
    /// Returns [`Error::Io`] or [`Error::Config`] on read/parse/validation failure.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|err| {
            Error::Config(format!(
                "cannot read loop adapter manifest {}: {err}",
                path.display()
            ))
        })?;
        Self::from_json_str(&raw)
    }

    /// Flattened Hyper-Connection state width (`hc_count * hidden_size`).
    #[must_use]
    pub const fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Validates internal structural and numeric invariants.
    ///
    /// # Errors
    /// Returns [`Error::Config`] or [`Error::InvalidShape`] on any invalid field.
    pub fn validate(&self) -> Result<()> {
        if !(MIN_LOOP_ADAPTER_PASSES..=MAX_LOOP_ADAPTER_PASSES).contains(&self.num_passes) {
            return Err(Error::Config(format!(
                "loop adapter num_passes ({}) must be in {MIN_LOOP_ADAPTER_PASSES}..={MAX_LOOP_ADAPTER_PASSES}",
                self.num_passes
            )));
        }
        if self.core_start >= self.core_end {
            return Err(Error::Config(format!(
                "loop adapter invalid core range {}..{}",
                self.core_start, self.core_end
            )));
        }
        if self.hc_count == 0 || self.hidden_size == 0 {
            return Err(Error::Config(format!(
                "loop adapter requires positive hc_count ({}) and hidden_size ({})",
                self.hc_count, self.hidden_size
            )));
        }
        let _hcd = self
            .hc_count
            .checked_mul(self.hidden_size)
            .ok_or_else(|| Error::InvalidShape("loop adapter hc_dim overflow".to_owned()))?;
        if !self.loop_cd_omega.is_finite() || self.loop_cd_omega < 0.0_f32 {
            return Err(Error::Config(format!(
                "loop adapter loop_cd_omega ({}) must be finite and >= 0.0",
                self.loop_cd_omega
            )));
        }
        let mut seen = BTreeSet::new();
        for &layer in &self.mixer_layers {
            if layer < self.core_start || layer >= self.core_end {
                return Err(Error::Config(format!(
                    "loop adapter mixer layer {layer} outside core range {}..{}",
                    self.core_start, self.core_end
                )));
            }
            if !seen.insert(layer) {
                return Err(Error::Config(format!(
                    "duplicate mixer layer {layer} in loop adapter manifest"
                )));
            }
        }
        Ok(())
    }

    /// Verifies compatibility against a loaded Strata trunk's [`StrataGeometry`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `core_end`, `hc_count`, or `hidden_size` disagree.
    pub fn validate_against_geometry(&self, geom: &StrataGeometry) -> Result<()> {
        self.validate()?;
        if self.core_end > geom.n_layers {
            return Err(Error::InvalidShape(format!(
                "loop adapter core_end {} exceeds Strata n_layers {}",
                self.core_end, geom.n_layers
            )));
        }
        if self.hc_count != geom.hc_count {
            return Err(Error::InvalidShape(format!(
                "loop adapter hc_count {} != Strata hc_count {}",
                self.hc_count, geom.hc_count
            )));
        }
        if self.hidden_size != geom.n_embd {
            return Err(Error::InvalidShape(format!(
                "loop adapter hidden_size {} != Strata n_embd {}",
                self.hidden_size, geom.n_embd
            )));
        }
        Ok(())
    }
}
