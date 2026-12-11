//! Real `SafeTensors` checkpoint loader (`from_safetensors` / `from_safetensors_dir`) and
//! serializer for [`LiquidCodecDecoder`] (`Track L207.D`, `Track L208.B`).
//!
//! Supports both official Hugging Face `LiquidCodecModel` checkpoints (`<dir>/model.safetensors`
//! or `<dir>/audio_tokenizer/model.safetensors`) and compact synthetic test checkpoints.
//! Fails loudly on missing required tensors, unsupported dtypes, or shape mismatches.

#![forbid(unsafe_code)]

use std::path::Path;

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use super::{
    CausalConv1dLayer, LiquidCodecConfig, LiquidCodecDecoder, MultiCodebookFsqDequantizer,
    official::{OfficialLiquidCodecDecoder, TENSOR_OFFICIAL_MARKER},
};
use crate::tensors::{load_tensor_f32_exact, resolve_safetensors_path, write_f32_tensors_to_file};

const TENSOR_IN_PROJ_WEIGHT: &str = "decoder.in_proj.weight";
const TENSOR_IN_PROJ_BIAS: &str = "decoder.in_proj.bias";
const TENSOR_STFT_HEAD_WEIGHT: &str = "decoder.stft_head.weight";
const TENSOR_STFT_HEAD_BIAS: &str = "decoder.stft_head.bias";
const LIQUID_SUBDIRS: &[&str] = &["audio_tokenizer"];

impl LiquidCodecDecoder {
    /// Returns `true` if `st` contains official HF `LiquidCodecModel` tensors.
    #[must_use]
    pub fn is_official_safetensors(st: &SafeTensors) -> bool {
        st.desc(TENSOR_OFFICIAL_MARKER).is_some()
    }

    /// Load a [`LiquidCodecDecoder`] from an open [`SafeTensors`] checkpoint archive, automatically
    /// handling both official HF `LiquidCodecModel` checkpoints and compact test fixtures.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`], [`Error::InvalidShape`], or [`Error::Config`] if any required
    /// tensor is missing or has an incompatible shape.
    pub fn from_safetensors(st: &SafeTensors, config: LiquidCodecConfig) -> Result<Self> {
        if Self::is_official_safetensors(st) {
            let official = OfficialLiquidCodecDecoder::from_safetensors(st, config)?;
            return Ok(Self::from_official(official));
        }

        config.validate()?;
        let fsq_dim = config.fsq_levels.len();
        let q_dim = config.quantizer_dim;
        let h_dim = config.hidden_dim;

        let mut out_projs = Vec::with_capacity(config.n_q);
        let mut out_biases = Vec::with_capacity(config.n_q);
        for q in 0..config.n_q {
            out_projs.push(load_tensor_f32_exact(
                st,
                &format!("fsq.out_proj.{q}.weight"),
                &[q_dim, fsq_dim],
            )?);
            out_biases.push(load_tensor_f32_exact(
                st,
                &format!("fsq.out_proj.{q}.bias"),
                &[q_dim],
            )?);
        }
        let fsq = MultiCodebookFsqDequantizer::new(
            config.fsq_levels.clone(),
            config.eos_code,
            config.n_q,
            q_dim,
            out_projs,
            out_biases,
        )?;

        let in_w = load_tensor_f32_exact(st, TENSOR_IN_PROJ_WEIGHT, &[h_dim, 1, q_dim])?;
        let in_b = load_tensor_f32_exact(st, TENSOR_IN_PROJ_BIAS, &[h_dim])?;
        let in_proj = CausalConv1dLayer::from_weights(q_dim, h_dim, 1, in_w, in_b)?;

        let mut conv_layers = Vec::with_capacity(config.num_conv_layers);
        for idx in 0..config.num_conv_layers {
            let cw = load_tensor_f32_exact(
                st,
                &format!("decoder.conv.{idx}.weight"),
                &[h_dim, config.kernel_size, h_dim],
            )?;
            let cb = load_tensor_f32_exact(st, &format!("decoder.conv.{idx}.bias"), &[h_dim])?;
            conv_layers.push(CausalConv1dLayer::from_weights(
                h_dim,
                h_dim,
                config.kernel_size,
                cw,
                cb,
            )?);
        }

        let stft_out = config
            .stft_frame_stack
            .saturating_mul(config.n_freq_bins())
            .saturating_mul(3);
        let stft_w = load_tensor_f32_exact(st, TENSOR_STFT_HEAD_WEIGHT, &[stft_out, h_dim])?;
        let stft_b = load_tensor_f32_exact(st, TENSOR_STFT_HEAD_BIAS, &[stft_out])?;

        Self::from_legacy_parts(config, fsq, in_proj, conv_layers, stft_w, stft_b)
    }

    /// Load a [`LiquidCodecDecoder`] from a checkpoint directory (`<dir>/model.safetensors` or
    /// `<dir>/audio_tokenizer/model.safetensors`) or a direct `.safetensors` file path.
    ///
    /// # Errors
    /// Returns [`Error`] if opening the safetensors file/directory fails or tensor validation fails.
    pub fn from_safetensors_dir(
        dir_or_file: impl AsRef<Path>,
        config: LiquidCodecConfig,
    ) -> Result<Self> {
        let resolved = resolve_safetensors_path(dir_or_file.as_ref(), LIQUID_SUBDIRS);
        let st = SafeTensors::open(&resolved)?;
        Self::from_safetensors(&st, config)
    }

    /// Load an official `LiquidAI/LFM3-Omni-2B` [`LiquidCodecDecoder`] using production defaults
    /// (`LiquidCodecConfig::lfm3_omni_2b()`) and dynamic shape derivation from the checkpoint.
    ///
    /// # Errors
    /// Returns [`Error`] if the checkpoint cannot be opened or fails validation.
    pub fn from_official_dir(dir_or_file: impl AsRef<Path>) -> Result<Self> {
        Self::from_safetensors_dir(dir_or_file, LiquidCodecConfig::lfm3_omni_2b())
    }

    /// Serialize all weights of this [`LiquidCodecDecoder`] into a `.safetensors` file.
    ///
    /// # Errors
    /// Returns [`Error`] on filesystem/serialization failure or if called on an official HF
    /// checkpoint (which uses immutable upstream layout).
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let Some(leg) = self.legacy_weights() else {
            return Err(Error::Config(
                "save_safetensors is only supported for compact LiquidCodecDecoder fixtures"
                    .to_owned(),
            ));
        };
        let cfg = self.config();
        let fsq_dim = cfg.fsq_levels.len();
        let q_dim = cfg.quantizer_dim;
        let h_dim = cfg.hidden_dim;
        let mut tensors: Vec<(String, Vec<usize>, &[f32])> = Vec::new();

        for (q, (w, b)) in leg
            .fsq
            .out_projections()
            .iter()
            .zip(leg.fsq.out_biases().iter())
            .enumerate()
        {
            tensors.push((format!("fsq.out_proj.{q}.weight"), vec![q_dim, fsq_dim], w));
            tensors.push((format!("fsq.out_proj.{q}.bias"), vec![q_dim], b));
        }
        tensors.push((
            TENSOR_IN_PROJ_WEIGHT.to_owned(),
            vec![h_dim, 1, q_dim],
            leg.in_proj.weight(),
        ));
        tensors.push((
            TENSOR_IN_PROJ_BIAS.to_owned(),
            vec![h_dim],
            leg.in_proj.bias(),
        ));
        for (idx, conv) in leg.conv_layers.iter().enumerate() {
            tensors.push((
                format!("decoder.conv.{idx}.weight"),
                vec![h_dim, cfg.kernel_size, h_dim],
                conv.weight(),
            ));
            tensors.push((format!("decoder.conv.{idx}.bias"), vec![h_dim], conv.bias()));
        }
        let stft_out = cfg
            .stft_frame_stack
            .saturating_mul(cfg.n_freq_bins())
            .saturating_mul(3);
        tensors.push((
            TENSOR_STFT_HEAD_WEIGHT.to_owned(),
            vec![stft_out, h_dim],
            &leg.stft_head_weight,
        ));
        tensors.push((
            TENSOR_STFT_HEAD_BIAS.to_owned(),
            vec![stft_out],
            &leg.stft_head_bias,
        ));
        write_f32_tensors_to_file(path.as_ref(), &tensors)
    }
}
