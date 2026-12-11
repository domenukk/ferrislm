//! Real `SafeTensors` checkpoint loaders (`from_safetensors` / `from_safetensors_dir`) and
//! serializers for [`MotFlowMatchingImageGenerator`] and [`VqImageTokenDecoder`] (`Track L207.D`).
//!
//! Fails loudly on missing required tensors, unsupported dtypes, or shape mismatches.

#![forbid(unsafe_code)]

use std::{collections::BTreeMap, fs::File, io::BufWriter, path::Path};

use flm_common::{DType, Error, Result, Shape};
use flm_safetensors::{DeclaredTensor, SafeTensors, SafeTensorsWriter};

use super::{
    flow_match::{DEFAULT_SINUSOIDAL_MAX_PERIOD, ScalarEmbedderMlp},
    mot_pixel_head::{
        MotFlowMatchingConfig, MotFlowMatchingImageGenerator, MotPixelVelocityHead,
        PROMPT_FEATURE_DIM,
    },
    vq_decoder::{VqImageDecoderConfig, VqImageTokenDecoder},
};
use crate::modules::Linear;

const TENSOR_TIMESTEP_FC1: &str = "timestep_embedder.fc1";
const TENSOR_TIMESTEP_FC2: &str = "timestep_embedder.fc2";
const TENSOR_NOISE_SCALE_FC1: &str = "noise_scale_embedder.fc1";
const TENSOR_NOISE_SCALE_FC2: &str = "noise_scale_embedder.fc2";
const TENSOR_PROMPT_PROJ: &str = "prompt_proj";
const TENSOR_FM_HEAD_CONV1: &str = "fm_head.conv1";
const TENSOR_FM_HEAD_COND_PROJ: &str = "fm_head.cond_proj";
const TENSOR_FM_HEAD_CONV2: &str = "fm_head.conv2";

const TENSOR_VQ_CODEBOOK: &str = "vq_decoder.codebook.weight";
const TENSOR_VQ_PATCH_PROJ: &str = "vq_decoder.patch_proj";
const TENSOR_VQ_UPSAMPLE_PROJ: &str = "vq_decoder.upsample_proj";

/// Decode a required `F32`, `F16`, or `BF16` tensor from `st` and enforce exact shape `expected_dims`.
///
/// # Errors
/// Returns [`Error::Tensor`] if absent or unsupported dtype, or [`Error::InvalidShape`] on shape mismatch.
pub(crate) fn load_f32_tensor_exact(
    st: &SafeTensors,
    name: &str,
    expected_dims: &[usize],
) -> Result<Vec<f32>> {
    let desc = st.desc(name).ok_or_else(|| {
        Error::Tensor(format!("Required tensor '{name}' missing from safetensors"))
    })?;
    let actual_dims = desc.shape.as_slice();
    if actual_dims != expected_dims {
        return Err(Error::InvalidShape(format!(
            "Tensor '{name}' shape {actual_dims:?} != expected {expected_dims:?}"
        )));
    }
    let bytes = st.tensor_bytes(name)?;
    let values: Vec<f32> = match desc.dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| half::f16::from_le_bytes(chunk).to_f32())
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| half::bf16::from_le_bytes(chunk).to_f32())
            .collect(),
        other => {
            return Err(Error::Tensor(format!(
                "Unsupported dtype {other:?} for float tensor '{name}'"
            )));
        }
    };
    let expected_numel: usize = expected_dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| Error::InvalidShape(format!("Expected shape overflow for '{name}'")))?;
    if values.len() != expected_numel {
        return Err(Error::InvalidShape(format!(
            "Decoded element count {} != expected {expected_numel} for tensor '{name}'",
            values.len()
        )));
    }
    Ok(values)
}

/// Decode an optional `F32`/`F16`/`BF16` tensor if present in `st`, strictly validating its shape.
///
/// # Errors
/// Returns [`Error`] if present with an unsupported dtype or mismatched shape.
pub(crate) fn load_optional_f32_tensor_exact(
    st: &SafeTensors,
    name: &str,
    expected_dims: &[usize],
) -> Result<Option<Vec<f32>>> {
    if st.desc(name).is_none() {
        return Ok(None);
    }
    load_f32_tensor_exact(st, name, expected_dims).map(Some)
}

/// Load a [`Linear`] module from `{prefix}.weight` (`[out_features, in_features]`) and optional
/// `{prefix}.bias` (`[out_features]`).
///
/// # Errors
/// Returns [`Error`] if `.weight` is missing or either tensor has an incompatible shape or dtype.
pub(crate) fn load_linear_exact(
    st: &SafeTensors,
    prefix: &str,
    in_features: usize,
    out_features: usize,
) -> Result<Linear> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let weight = load_f32_tensor_exact(st, &w_name, &[out_features, in_features])?;
    let bias = load_optional_f32_tensor_exact(st, &b_name, &[out_features])?;
    Ok(Linear::new(in_features, out_features, weight, bias))
}

pub(crate) fn push_linear_tensors<'a>(
    out: &mut Vec<(String, Vec<usize>, &'a [f32])>,
    prefix: &str,
    linear: &'a Linear,
) {
    out.push((
        format!("{prefix}.weight"),
        vec![linear.out_features, linear.in_features],
        &linear.weight,
    ));
    if let Some(ref b) = linear.bias {
        out.push((format!("{prefix}.bias"), vec![linear.out_features], b));
    }
}

/// Write a slice of named `F32` tensors to a single `.safetensors` file on disk using [`SafeTensorsWriter`].
///
/// # Errors
/// Returns [`Error`] if file creation, header declaration, or payload streaming fails.
pub(crate) fn write_f32_tensors_to_file(
    path: &Path,
    tensors: &[(String, Vec<usize>, &[f32])],
) -> Result<()> {
    let mut decls = Vec::with_capacity(tensors.len());
    for (name, dims, data) in tensors {
        let shape = Shape::new(dims)
            .map_err(|err| Error::InvalidShape(format!("Invalid shape for '{name}': {err}")))?;
        let expected = shape
            .numel()
            .map_err(|err| Error::InvalidShape(format!("Numel overflow for '{name}': {err}")))?;
        if data.len() != expected {
            return Err(Error::InvalidShape(format!(
                "Cannot write tensor '{name}': data len {} != shape {dims:?} numel {expected}",
                data.len()
            )));
        }
        decls.push(DeclaredTensor::new(name.clone(), DType::F32, shape)?);
    }
    let file = File::create(path)?;
    let mut writer = SafeTensorsWriter::new(BufWriter::new(file), decls, BTreeMap::new())?;
    for (name, _dims, data) in tensors {
        writer.write_tensor(name, bytemuck::cast_slice::<f32, u8>(data))?;
    }
    let (_inner, _receipt) = writer.finish_into_inner()?;
    Ok(())
}

impl MotFlowMatchingImageGenerator {
    /// Load a [`MotFlowMatchingImageGenerator`] from an open [`SafeTensors`] checkpoint archive.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`], [`Error::InvalidShape`], or [`Error::Config`] if any required
    /// weight tensor is missing, has an unsupported dtype, or mismatches `config`.
    pub fn from_safetensors(st: &SafeTensors, config: MotFlowMatchingConfig) -> Result<Self> {
        config.validate()?;
        let h = config.hidden_size;
        let f = config.freq_dim;
        let p = config.patch_dim();

        let ts_fc1 = load_linear_exact(st, TENSOR_TIMESTEP_FC1, f, h)?;
        let ts_fc2 = load_linear_exact(st, TENSOR_TIMESTEP_FC2, h, h)?;
        let timestep_embedder =
            ScalarEmbedderMlp::new(f, DEFAULT_SINUSOIDAL_MAX_PERIOD, ts_fc1, ts_fc2)?;

        let ns_fc1 = load_linear_exact(st, TENSOR_NOISE_SCALE_FC1, f, h)?;
        let ns_fc2 = load_linear_exact(st, TENSOR_NOISE_SCALE_FC2, h, h)?;
        let noise_scale_embedder =
            ScalarEmbedderMlp::new(f, DEFAULT_SINUSOIDAL_MAX_PERIOD, ns_fc1, ns_fc2)?;

        let prompt_proj = load_linear_exact(st, TENSOR_PROMPT_PROJ, PROMPT_FEATURE_DIM, h)?;
        let conv1 = load_linear_exact(st, TENSOR_FM_HEAD_CONV1, p, h)?;
        let cond_proj = load_linear_exact(st, TENSOR_FM_HEAD_COND_PROJ, h, h.saturating_mul(2))?;
        let conv2 = load_linear_exact(st, TENSOR_FM_HEAD_CONV2, h, p)?;
        let fm_head = MotPixelVelocityHead::new(
            config.patch_size,
            config.in_channels,
            h,
            conv1,
            cond_proj,
            conv2,
        )?;

        Self::from_weights(
            config,
            timestep_embedder,
            noise_scale_embedder,
            prompt_proj,
            fm_head,
        )
    }

    /// Load a [`MotFlowMatchingImageGenerator`] from a checkpoint directory or `.safetensors` file path.
    ///
    /// # Errors
    /// Returns [`Error`] if opening the safetensors file/directory fails or tensor validation fails.
    pub fn from_safetensors_dir(
        dir_or_file: impl AsRef<Path>,
        config: MotFlowMatchingConfig,
    ) -> Result<Self> {
        let st = SafeTensors::open(dir_or_file)?;
        Self::from_safetensors(&st, config)
    }

    /// Serialize all weights of this [`MotFlowMatchingImageGenerator`] into a `.safetensors` file.
    ///
    /// # Errors
    /// Returns [`Error`] on filesystem or serialization failure.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut tensors = Vec::new();
        push_linear_tensors(
            &mut tensors,
            TENSOR_TIMESTEP_FC1,
            self.timestep_embedder().fc1(),
        );
        push_linear_tensors(
            &mut tensors,
            TENSOR_TIMESTEP_FC2,
            self.timestep_embedder().fc2(),
        );
        push_linear_tensors(
            &mut tensors,
            TENSOR_NOISE_SCALE_FC1,
            self.noise_scale_embedder().fc1(),
        );
        push_linear_tensors(
            &mut tensors,
            TENSOR_NOISE_SCALE_FC2,
            self.noise_scale_embedder().fc2(),
        );
        push_linear_tensors(&mut tensors, TENSOR_PROMPT_PROJ, self.prompt_proj());
        push_linear_tensors(&mut tensors, TENSOR_FM_HEAD_CONV1, self.fm_head().conv1());
        push_linear_tensors(
            &mut tensors,
            TENSOR_FM_HEAD_COND_PROJ,
            self.fm_head().cond_proj(),
        );
        push_linear_tensors(&mut tensors, TENSOR_FM_HEAD_CONV2, self.fm_head().conv2());
        write_f32_tensors_to_file(path.as_ref(), &tensors)
    }
}

impl VqImageTokenDecoder {
    /// Load a [`VqImageTokenDecoder`] from an open [`SafeTensors`] checkpoint archive.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`], [`Error::InvalidShape`], or [`Error::Config`] on missing or mismatched tensors.
    pub fn from_safetensors(st: &SafeTensors, config: VqImageDecoderConfig) -> Result<Self> {
        config.validate()?;
        let codebook = load_f32_tensor_exact(
            st,
            TENSOR_VQ_CODEBOOK,
            &[config.vocab_size, config.embed_dim],
        )?;
        let patch_proj = load_linear_exact(
            st,
            TENSOR_VQ_PATCH_PROJ,
            config.embed_dim,
            config.hidden_dim,
        )?;
        let upsample_proj = load_linear_exact(
            st,
            TENSOR_VQ_UPSAMPLE_PROJ,
            config.hidden_dim,
            config.patch_pixel_dim(),
        )?;
        Self::new(config, codebook, patch_proj, upsample_proj)
    }

    /// Load a [`VqImageTokenDecoder`] from a checkpoint directory or `.safetensors` file path.
    ///
    /// # Errors
    /// Returns [`Error`] if opening the safetensors file/directory fails or tensor validation fails.
    pub fn from_safetensors_dir(
        dir_or_file: impl AsRef<Path>,
        config: VqImageDecoderConfig,
    ) -> Result<Self> {
        let st = SafeTensors::open(dir_or_file)?;
        Self::from_safetensors(&st, config)
    }

    /// Serialize all weights of this [`VqImageTokenDecoder`] into a `.safetensors` file.
    ///
    /// # Errors
    /// Returns [`Error`] on filesystem or serialization failure.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let cfg = self.config();
        let mut tensors = vec![(
            TENSOR_VQ_CODEBOOK.to_owned(),
            vec![cfg.vocab_size, cfg.embed_dim],
            self.codebook(),
        )];
        push_linear_tensors(&mut tensors, TENSOR_VQ_PATCH_PROJ, self.patch_proj());
        push_linear_tensors(&mut tensors, TENSOR_VQ_UPSAMPLE_PROJ, self.upsample_proj());
        write_f32_tensors_to_file(path.as_ref(), &tensors)
    }
}
