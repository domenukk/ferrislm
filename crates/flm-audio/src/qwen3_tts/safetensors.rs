//! Real `SafeTensors` checkpoint loader (`from_safetensors` / `from_safetensors_dir`) and
//! serializer for [`Qwen3TtsCodecDecoder`] (`Track L207.D`, `Track L208.B`).
//!
//! Supports both official Hugging Face `Qwen3TTSTokenizerV2Model` checkpoints
//! (`<dir>/model.safetensors` or `<dir>/speech_tokenizer/model.safetensors`) and compact
//! synthetic test fixtures. Fails loudly on missing required tensors, unsupported dtypes, or
//! shape mismatches.

#![forbid(unsafe_code)]

use std::path::Path;

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use super::{
    IN_KERNEL_SIZE, OUT_KERNEL_SIZE, Qwen3TtsCodecDecoder, Qwen3TtsConfig,
    decoder::{
        CausalConvTranspose1d, DilatedCausalConv1d, Qwen3TtsResBlock, Qwen3TtsUpsampleStage,
        RESBLOCK_DILATIONS, RESBLOCK_KERNEL_SIZE,
    },
    official::{OfficialQwen3TtsDecoder, TENSOR_OFFICIAL_MARKER},
};
use crate::tensors::{load_tensor_f32_exact, resolve_safetensors_path, write_f32_tensors_to_file};

const TENSOR_IN_CONV_WEIGHT: &str = "decoder.in_conv.weight";
const TENSOR_IN_CONV_BIAS: &str = "decoder.in_conv.bias";
const TENSOR_OUT_CONV_WEIGHT: &str = "decoder.out_conv.weight";
const TENSOR_OUT_CONV_BIAS: &str = "decoder.out_conv.bias";
const QWEN3_TTS_SUBDIRS: &[&str] = &["speech_tokenizer"];

fn load_upsample_stage(
    st: &SafeTensors,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    stride: usize,
) -> Result<Qwen3TtsUpsampleStage> {
    let kernel_size = stride.saturating_mul(2).max(2);
    let transpose_w = load_tensor_f32_exact(
        st,
        &format!("{prefix}.conv_t.weight"),
        &[in_ch, kernel_size, out_ch],
    )?;
    let transpose_b = load_tensor_f32_exact(st, &format!("{prefix}.conv_t.bias"), &[out_ch])?;
    let upsample = CausalConvTranspose1d::from_weights(
        in_ch,
        out_ch,
        stride,
        kernel_size,
        transpose_w,
        transpose_b,
    )?;

    let mut resblocks = Vec::with_capacity(RESBLOCK_DILATIONS.len());
    for (r_idx, &dil) in RESBLOCK_DILATIONS.iter().enumerate() {
        let rb_pfx = format!("{prefix}.resblock.{r_idx}");
        let snake_alpha = load_tensor_f32_exact(st, &format!("{rb_pfx}.snake_alpha"), &[out_ch])?;
        let dilated_weight = load_tensor_f32_exact(
            st,
            &format!("{rb_pfx}.conv1.weight"),
            &[out_ch, RESBLOCK_KERNEL_SIZE, out_ch],
        )?;
        let dilated_bias = load_tensor_f32_exact(st, &format!("{rb_pfx}.conv1.bias"), &[out_ch])?;
        let conv1 = DilatedCausalConv1d::from_weights(
            out_ch,
            out_ch,
            RESBLOCK_KERNEL_SIZE,
            dil,
            dilated_weight,
            dilated_bias,
        )?;
        let pointwise_weight =
            load_tensor_f32_exact(st, &format!("{rb_pfx}.conv2.weight"), &[out_ch, 1, out_ch])?;
        let pointwise_bias = load_tensor_f32_exact(st, &format!("{rb_pfx}.conv2.bias"), &[out_ch])?;
        let conv2 = DilatedCausalConv1d::from_weights(
            out_ch,
            out_ch,
            1,
            1,
            pointwise_weight,
            pointwise_bias,
        )?;
        resblocks.push(Qwen3TtsResBlock::from_weights(
            out_ch,
            snake_alpha,
            conv1,
            conv2,
        )?);
    }

    Ok(Qwen3TtsUpsampleStage::from_weights(
        upsample, resblocks, out_ch, stride,
    ))
}

fn push_upsample_stage<'a>(
    out: &mut Vec<(String, Vec<usize>, &'a [f32])>,
    prefix: &str,
    stage: &'a Qwen3TtsUpsampleStage,
) {
    let ct = stage.upsample();
    out.push((
        format!("{prefix}.conv_t.weight"),
        vec![ct.in_channels(), ct.kernel_size(), ct.out_channels()],
        ct.weight(),
    ));
    out.push((
        format!("{prefix}.conv_t.bias"),
        vec![ct.out_channels()],
        ct.bias(),
    ));
    for (r_idx, rb) in stage.resblocks().iter().enumerate() {
        let rb_pfx = format!("{prefix}.resblock.{r_idx}");
        let ch = rb.conv1().out_channels();
        out.push((format!("{rb_pfx}.snake_alpha"), vec![ch], rb.snake_alpha()));
        out.push((
            format!("{rb_pfx}.conv1.weight"),
            vec![
                rb.conv1().out_channels(),
                rb.conv1().kernel_size(),
                rb.conv1().in_channels(),
            ],
            rb.conv1().weight(),
        ));
        out.push((
            format!("{rb_pfx}.conv1.bias"),
            vec![rb.conv1().out_channels()],
            rb.conv1().bias(),
        ));
        out.push((
            format!("{rb_pfx}.conv2.weight"),
            vec![
                rb.conv2().out_channels(),
                rb.conv2().kernel_size(),
                rb.conv2().in_channels(),
            ],
            rb.conv2().weight(),
        ));
        out.push((
            format!("{rb_pfx}.conv2.bias"),
            vec![rb.conv2().out_channels()],
            rb.conv2().bias(),
        ));
    }
}

impl Qwen3TtsCodecDecoder {
    /// Returns `true` if `st` contains official HF `Qwen3TTSTokenizerV2Model` decoder tensors.
    #[must_use]
    pub fn is_official_safetensors(st: &SafeTensors) -> bool {
        st.desc(TENSOR_OFFICIAL_MARKER).is_some()
    }

    /// Load a [`Qwen3TtsCodecDecoder`] from an open [`SafeTensors`] checkpoint archive,
    /// automatically handling both official `Qwen3TTSTokenizerV2Model` checkpoints and compact
    /// test fixtures.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`], [`Error::InvalidShape`], or [`Error::Config`] if any required
    /// tensor is missing or mismatches `config`.
    pub fn from_safetensors(st: &SafeTensors, config: Qwen3TtsConfig) -> Result<Self> {
        if Self::is_official_safetensors(st) {
            let official = OfficialQwen3TtsDecoder::from_safetensors(st, config)?;
            return Ok(Self::from_official(official));
        }

        config.validate()?;
        let mut codebooks = Vec::with_capacity(config.num_quantizers);
        for q_idx in 0..config.num_quantizers {
            let vocab = config.codebook_size_for_quantizer(q_idx);
            codebooks.push(load_tensor_f32_exact(
                st,
                &format!("rvq.codebook.{q_idx}.weight"),
                &[vocab, config.latent_dim],
            )?);
        }

        let in_w = load_tensor_f32_exact(
            st,
            TENSOR_IN_CONV_WEIGHT,
            &[config.initial_channels, IN_KERNEL_SIZE, config.latent_dim],
        )?;
        let in_b = load_tensor_f32_exact(st, TENSOR_IN_CONV_BIAS, &[config.initial_channels])?;
        let in_conv = DilatedCausalConv1d::from_weights(
            config.latent_dim,
            config.initial_channels,
            IN_KERNEL_SIZE,
            1,
            in_w,
            in_b,
        )?;

        let mut pre_stages = Vec::with_capacity(config.pre_upsample_ratios.len());
        for (pre_idx, &ratio) in config.pre_upsample_ratios.iter().enumerate() {
            pre_stages.push(load_upsample_stage(
                st,
                &format!("decoder.pre_upsample.{pre_idx}"),
                config.initial_channels,
                config.initial_channels,
                ratio,
            )?);
        }

        let mut stages = Vec::with_capacity(config.upsample_rates.len());
        let mut cur_ch = config.initial_channels;
        for (stage_idx, &stride) in config.upsample_rates.iter().enumerate() {
            let next_ch = cur_ch.div_euclid(2).max(2);
            stages.push(load_upsample_stage(
                st,
                &format!("decoder.upsample.{stage_idx}"),
                cur_ch,
                next_ch,
                stride,
            )?);
            cur_ch = next_ch;
        }

        let final_ch = stages
            .last()
            .map_or(config.initial_channels, Qwen3TtsUpsampleStage::out_channels);
        let out_w =
            load_tensor_f32_exact(st, TENSOR_OUT_CONV_WEIGHT, &[1, OUT_KERNEL_SIZE, final_ch])?;
        let out_b = load_tensor_f32_exact(st, TENSOR_OUT_CONV_BIAS, &[1])?;
        let out_conv =
            DilatedCausalConv1d::from_weights(final_ch, 1, OUT_KERNEL_SIZE, 1, out_w, out_b)?;

        Self::from_legacy_parts(config, codebooks, in_conv, pre_stages, stages, out_conv)
    }

    /// Load a [`Qwen3TtsCodecDecoder`] from a checkpoint directory (`<dir>/model.safetensors` or
    /// `<dir>/speech_tokenizer/model.safetensors`) or a direct `.safetensors` file path.
    ///
    /// # Errors
    /// Returns [`Error`] if opening the safetensors file/directory fails or tensor validation fails.
    pub fn from_safetensors_dir(
        dir_or_file: impl AsRef<Path>,
        config: Qwen3TtsConfig,
    ) -> Result<Self> {
        let resolved = resolve_safetensors_path(dir_or_file.as_ref(), QWEN3_TTS_SUBDIRS);
        let st = SafeTensors::open(&resolved)?;
        Self::from_safetensors(&st, config)
    }

    /// Load an official `Qwen/Qwen3-TTS-12Hz` [`Qwen3TtsCodecDecoder`] using production defaults
    /// (`Qwen3TtsConfig::custom_voice_1_7b()`) and dynamic shape derivation from the checkpoint.
    ///
    /// # Errors
    /// Returns [`Error`] if opening the safetensors file/directory fails or tensor validation fails.
    pub fn from_official_dir(dir_or_file: impl AsRef<Path>) -> Result<Self> {
        Self::from_safetensors_dir(dir_or_file, Qwen3TtsConfig::custom_voice_1_7b())
    }

    /// Serialize all weights of this [`Qwen3TtsCodecDecoder`] into a `.safetensors` file.
    ///
    /// # Errors
    /// Returns [`Error`] on filesystem/serialization failure or if called on an official HF
    /// checkpoint.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let Some(leg) = self.legacy_weights() else {
            return Err(Error::Config(
                "save_safetensors is only supported for compact Qwen3TtsCodecDecoder fixtures"
                    .to_owned(),
            ));
        };
        let cfg = self.config();
        let mut tensors: Vec<(String, Vec<usize>, &[f32])> = Vec::new();
        for (q_idx, cb) in leg.codebooks.iter().enumerate() {
            let vocab = cfg.codebook_size_for_quantizer(q_idx);
            tensors.push((
                format!("rvq.codebook.{q_idx}.weight"),
                vec![vocab, cfg.latent_dim],
                cb,
            ));
        }
        tensors.push((
            TENSOR_IN_CONV_WEIGHT.to_owned(),
            vec![
                leg.in_conv.out_channels(),
                leg.in_conv.kernel_size(),
                leg.in_conv.in_channels(),
            ],
            leg.in_conv.weight(),
        ));
        tensors.push((
            TENSOR_IN_CONV_BIAS.to_owned(),
            vec![leg.in_conv.out_channels()],
            leg.in_conv.bias(),
        ));
        for (pre_idx, stage) in leg.pre_stages.iter().enumerate() {
            push_upsample_stage(
                &mut tensors,
                &format!("decoder.pre_upsample.{pre_idx}"),
                stage,
            );
        }
        for (stage_idx, stage) in leg.stages.iter().enumerate() {
            push_upsample_stage(
                &mut tensors,
                &format!("decoder.upsample.{stage_idx}"),
                stage,
            );
        }
        tensors.push((
            TENSOR_OUT_CONV_WEIGHT.to_owned(),
            vec![
                leg.out_conv.out_channels(),
                leg.out_conv.kernel_size(),
                leg.out_conv.in_channels(),
            ],
            leg.out_conv.weight(),
        ));
        tensors.push((
            TENSOR_OUT_CONV_BIAS.to_owned(),
            vec![leg.out_conv.out_channels()],
            leg.out_conv.bias(),
        ));
        write_f32_tensors_to_file(path.as_ref(), &tensors)
    }
}
