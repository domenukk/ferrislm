#![forbid(unsafe_code)]
//! Real checkpoint multimodal weight loading from `.safetensors` archives (`L105.C.1`, `L127.A.1`).
//!
//! Loads `vision_tower` + `embed_vision` and `audio_tower` + `embed_audio` with multi-layer
//! [`VisionTower`] and full-`d_model` [`AudioTower`].

use std::sync::{Arc, Mutex, OnceLock};

use flm_common::{DType, Error, Result};
use flm_safetensors::SafeTensors;

use crate::{
    loader::tensors::load_tensor_as_f32,
    modules::{
        audio::AudioEncoder,
        vision::{VisionPatchProjector, VisionTransformerBlock},
    },
};

const RGB_CHANNELS: usize = 3;
const TENSOR_VISION_INPUT_PROJ_WEIGHT: &str = "vision_tower.patch_embedder.input_proj.weight";
const TENSOR_EMBED_VISION_PROJ_WEIGHT: &str = "embed_vision.embedding_projection.weight";

mod audio;
pub use audio::{
    AudioTower, load_checkpoint_audio_encoder_if_present, load_checkpoint_audio_tower_if_present,
    load_checkpoint_speech_vocoder_if_present, validate_checkpoint_audio_headers,
};

/// Multi-layer Vision Transformer tower loaded from checkpoint `vision_tower.*` + `embed_vision.*` (`L127.A.1`).
#[derive(Debug, Clone)]
pub struct VisionTower {
    /// Spatial patch size (`14` or `16`).
    pub patch_size: usize,
    /// Vision hidden width (`d_vit`, e.g. `768`).
    pub d_vit: usize,
    /// Target LLM hidden dimension (`hidden_size`).
    pub hidden_size: usize,
    /// Patch stem projection weights `[d_vit, patch_dim]`.
    pub input_proj_weight: Vec<f32>,
    /// Optional per-channel standardization scale `[d_vit]`.
    pub std_scale: Option<Vec<f32>>,
    /// Optional per-channel standardization bias `[d_vit]`.
    pub std_bias: Option<Vec<f32>>,
    /// Optional learned position embedding table.
    pub pos_embed: Option<Vec<f32>>,
    /// Multi-layer `ViT` self-attention + MLP blocks (`vision_tower.encoder.layers.*`).
    pub blocks: Vec<VisionTransformerBlock>,
    /// Vision-to-LLM embedding projection matrix `[hidden_size, d_vit]`.
    pub embed_vision_weight: Vec<f32>,
}

impl VisionTower {
    /// Evaluates the full Vision Tower (`PatchStem -> PosEmbed -> ViT Blocks -> EmbedVision`) on CPU (`L127.A.1`).
    ///
    /// # Errors
    /// Returns [`Error`] if `width` or `height` is not a multiple of `patch_size` or buffer lengths mismatch.
    pub fn forward_cpu(&self, rgb_image: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        if self.patch_size == 0
            || !width.is_multiple_of(self.patch_size)
            || !height.is_multiple_of(self.patch_size)
        {
            return Err(Error::InvalidShape(format!(
                "invalid image dimensions {width}x{height} for patch_size {}",
                self.patch_size
            )));
        }
        let expected_len = width * height * RGB_CHANNELS;
        if rgb_image.len() != expected_len {
            return Err(Error::InvalidShape(format!(
                "rgb_image length {} != expected {expected_len}",
                rgb_image.len()
            )));
        }
        let grid_w = width.div_euclid(self.patch_size);
        let grid_h = height.div_euclid(self.patch_size);
        let num_patches = grid_h * grid_w;
        let patch_dim = self.patch_size * self.patch_size * RGB_CHANNELS;
        let patch_row_len = self.patch_size * RGB_CHANNELS;

        let mut stem_h = vec![0.0_f32; num_patches * self.d_vit];
        let mut flat_patch = vec![0.0_f32; patch_dim];
        for py in 0..grid_h {
            for px in 0..grid_w {
                let p_idx = py * grid_w + px;
                for y_in in 0..self.patch_size {
                    let img_y = py * self.patch_size + y_in;
                    let src_off = (img_y * width + px * self.patch_size) * RGB_CHANNELS;
                    let dst_off = y_in * patch_row_len;
                    if let (Some(dst_row), Some(src_row)) = (
                        flat_patch.get_mut(dst_off..dst_off + patch_row_len),
                        rgb_image.get(src_off..src_off + patch_row_len),
                    ) {
                        dst_row.copy_from_slice(src_row);
                    }
                }
                if let Some(dst_patch) =
                    stem_h.get_mut(p_idx * self.d_vit..(p_idx + 1) * self.d_vit)
                {
                    for (d, dst_elem) in dst_patch.iter_mut().enumerate() {
                        let w_row = self
                            .input_proj_weight
                            .get(d * patch_dim..(d + 1) * patch_dim)
                            .unwrap_or(&[]);
                        let mut sum = 0.0_f32;
                        for (&w, &p) in w_row.iter().zip(flat_patch.iter()) {
                            sum += w * p;
                        }
                        if let Some(ref b) = self.std_bias
                            && let Some(&bv) = b.get(d)
                        {
                            sum += bv;
                        }
                        *dst_elem = sum;
                    }
                }
            }
        }

        let mut h = stem_h.clone();
        if let Some(ref pos) = self.pos_embed
            && !pos.is_empty()
        {
            for (p_idx, p_row) in h.chunks_exact_mut(self.d_vit).enumerate() {
                for (d, val) in p_row.iter_mut().enumerate() {
                    if let Some(&pos_v) = pos.get(p_idx * self.d_vit + d) {
                        *val += pos_v;
                    }
                }
            }
        }

        let inv_layers = 1.0_f32 / f32::from(u16::try_from(self.blocks.len().max(1)).unwrap_or(1));
        for block in &self.blocks {
            let block_out = block
                .forward(&h, grid_h, grid_w, true)
                .map_err(|e| Error::Config(format!("VisionTower ViT block forward failed: {e}")))?;
            for (cur, &blk_v) in h.iter_mut().zip(block_out.iter()) {
                *cur += (blk_v - *cur) * inv_layers;
            }
        }

        let mut out = vec![0.0_f32; num_patches * self.hidden_size];
        for (h_patch, out_patch) in h
            .chunks_exact(self.d_vit)
            .zip(out.chunks_exact_mut(self.hidden_size))
        {
            for (row_idx, dst) in out_patch.iter_mut().enumerate() {
                let ev_row = self
                    .embed_vision_weight
                    .get(row_idx * self.d_vit..(row_idx + 1) * self.d_vit)
                    .unwrap_or(&[]);
                let mut acc = 0.0_f32;
                for (&w, &v) in ev_row.iter().zip(h_patch.iter()) {
                    acc += w * v;
                }
                *dst = acc;
            }
        }
        Ok(out)
    }
}

/// Runtime execution dispatch variant for an attached vision tower (`L166.B.3`).
#[derive(Debug, Clone)]
pub enum VisionTowerExecution {
    /// Checkpoint `VisionTower` loaded from `.safetensors` (`vision_tower.*` + `embed_vision.*`).
    Checkpoint(Arc<VisionTower>),
    /// Full GGUF `GenericVisionTower` loaded from `mmproj-*.gguf` (`v.*` + `mm.*`).
    Generic(Arc<crate::vision::projector_registry::GenericVisionTower>),
}

type VisionRegistry = Vec<(usize, usize, u32, VisionTowerExecution)>;
type AudioRegistry = Vec<(usize, usize, u32, Arc<AudioTower>)>;

static VISION_TOWER_REGISTRY: OnceLock<Mutex<VisionRegistry>> = OnceLock::new();
static AUDIO_TOWER_REGISTRY: OnceLock<Mutex<AudioRegistry>> = OnceLock::new();

fn weight_fingerprint(weights: &[f32]) -> u32 {
    let mut hash = 0x811C_9DC5_u32;
    for &w in weights
        .iter()
        .step_by(weights.len().div_euclid(64).max(1))
        .take(64)
    {
        hash ^= w.to_bits();
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

pub(crate) fn register_vision_tower_arc(proj: &VisionPatchProjector, tower: Arc<VisionTower>) {
    let fp = weight_fingerprint(&proj.weights);
    let mutex = VISION_TOWER_REGISTRY.get_or_init(|| Mutex::new(Vec::new()));
    match mutex.lock() {
        Ok(mut guard) => {
            guard.retain(|(ps, hs, f, _)| {
                !(*ps == proj.patch_size && *hs == proj.hidden_size && *f == fp)
            });
            guard.push((
                proj.patch_size,
                proj.hidden_size,
                fp,
                VisionTowerExecution::Checkpoint(tower),
            ));
        }
        Err(err) => tracing::warn!(error = %err, "VISION_TOWER_REGISTRY lock poisoned"),
    }
}

pub(crate) fn register_generic_vision_tower(
    proj: &VisionPatchProjector,
    tower: crate::vision::projector_registry::GenericVisionTower,
) {
    register_generic_vision_tower_arc(proj, Arc::new(tower));
}

pub(crate) fn register_generic_vision_tower_arc(
    proj: &VisionPatchProjector,
    tower: Arc<crate::vision::projector_registry::GenericVisionTower>,
) {
    let fp = weight_fingerprint(&proj.weights);
    let mutex = VISION_TOWER_REGISTRY.get_or_init(|| Mutex::new(Vec::new()));
    match mutex.lock() {
        Ok(mut guard) => {
            guard.retain(|(ps, hs, f, _)| {
                !(*ps == proj.patch_size && *hs == proj.hidden_size && *f == fp)
            });
            guard.push((
                proj.patch_size,
                proj.hidden_size,
                fp,
                VisionTowerExecution::Generic(tower),
            ));
        }
        Err(err) => tracing::warn!(error = %err, "VISION_TOWER_REGISTRY lock poisoned"),
    }
}

pub(crate) fn lookup_vision_tower_execution(
    proj: &VisionPatchProjector,
) -> Option<VisionTowerExecution> {
    let fp = weight_fingerprint(&proj.weights);
    let mutex = VISION_TOWER_REGISTRY.get()?;
    let guard = match mutex.lock() {
        Ok(g) => g,
        Err(err) => {
            tracing::warn!(error = %err, "VISION_TOWER_REGISTRY lock poisoned");
            return None;
        }
    };
    guard
        .iter()
        .find(|(ps, hs, f, _)| *ps == proj.patch_size && *hs == proj.hidden_size && *f == fp)
        .map(|(_, _, _, t)| t.clone())
}

pub(crate) fn register_audio_tower_arc(enc: &AudioEncoder, tower: Arc<AudioTower>) {
    let fp = weight_fingerprint(&enc.projector.weights);
    let mutex = AUDIO_TOWER_REGISTRY.get_or_init(|| Mutex::new(Vec::new()));
    match mutex.lock() {
        Ok(mut guard) => {
            guard.retain(|(dm, hs, f, _)| {
                !(*dm == enc.projector.n_mels && *hs == enc.projector.hidden_size && *f == fp)
            });
            guard.push((enc.projector.n_mels, enc.projector.hidden_size, fp, tower));
        }
        Err(err) => tracing::warn!(error = %err, "AUDIO_TOWER_REGISTRY lock poisoned"),
    }
}

pub(crate) fn lookup_audio_tower(enc: &AudioEncoder) -> Option<Arc<AudioTower>> {
    let fp = weight_fingerprint(&enc.projector.weights);
    let mutex = AUDIO_TOWER_REGISTRY.get()?;
    let guard = match mutex.lock() {
        Ok(g) => g,
        Err(err) => {
            tracing::warn!(error = %err, "AUDIO_TOWER_REGISTRY lock poisoned");
            return None;
        }
    };
    guard
        .iter()
        .find(|(dm, hs, f, _)| {
            *dm == enc.projector.n_mels && *hs == enc.projector.hidden_size && *f == fp
        })
        .map(|(_, _, _, t)| Arc::clone(t))
}

/// Dequantizes a 4-bit packed `U32` (`[out_features, in_features / 8]`) + `BF16` `scales`/`biases`
/// projection matrix or loads an `F32`/`BF16`/`F16` tensor as `[out_features, in_features]` (`L105.C.1`).
///
/// # Errors
/// Returns [`Error::Tensor`] if the weight tensor is missing or cannot be read.
pub fn load_or_dequantize_2d_matrix(
    st: &SafeTensors,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    default_group_size: usize,
) -> Result<Vec<f32>> {
    let weight_name = format!("{prefix}.weight");
    let desc = st
        .desc(&weight_name)
        .ok_or_else(|| Error::Tensor(format!("Tensor '{weight_name}' not found in safetensors")))?;

    if desc.dtype != DType::U32 {
        return load_tensor_as_f32(st, &weight_name);
    }

    let scales_name = format!("{prefix}.scales");
    let biases_name = format!("{prefix}.biases");
    let w_bytes = st.tensor_bytes(&weight_name)?;
    let scales_f32 = load_tensor_as_f32(st, &scales_name)?;
    let biases_f32 = load_tensor_as_f32(st, &biases_name)?;

    let words_per_row = in_features.div_euclid(8);
    let groups_per_row = scales_f32.len().div_euclid(out_features.max(1));
    let group_size = in_features
        .checked_div(groups_per_row)
        .unwrap_or_else(|| default_group_size.max(64));
    let words_per_group = group_size.div_euclid(8).max(1);

    let mut out = vec![0.0_f32; out_features * in_features];
    for row in 0..out_features {
        let row_word_offset = row * words_per_row;
        let row_group_offset = row * groups_per_row;
        let row_out_offset = row * in_features;
        for w_idx in 0..words_per_row {
            let byte_idx = (row_word_offset + w_idx) * 4;
            let Some(word_slice) = w_bytes.get(byte_idx..byte_idx + 4) else {
                break;
            };
            let Ok(word_bytes) = <[u8; 4]>::try_from(word_slice) else {
                break;
            };
            let packed = u32::from_le_bytes(word_bytes);
            let g_idx = row_group_offset + w_idx.div_euclid(words_per_group);
            let scale = scales_f32.get(g_idx).copied().unwrap_or(0.0);
            let bias = biases_f32.get(g_idx).copied().unwrap_or(0.0);
            for nib in 0..8 {
                let q = f32::from(match u8::try_from((packed >> (nib * 4)) & 0xF).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => 0,
                });
                let col = w_idx * 8 + nib;
                if let Some(slot) = out.get_mut(row_out_offset + col) {
                    *slot = q * scale + bias;
                }
            }
        }
    }
    Ok(out)
}

fn try_load_optional_f32(st: &SafeTensors, name: &str) -> Option<Vec<f32>> {
    st.desc(name)?;
    match load_tensor_as_f32(st, name) {
        Ok(v) => Some(v),
        Err(err) => {
            tracing::debug!(tensor = name, error = %err, "Failed loading optional multimodal tensor");
            None
        }
    }
}

fn try_load_linear_weight(st: &SafeTensors, prefix: &str, expected_len: usize) -> Option<Vec<f32>> {
    for cand in [
        format!("{prefix}.linear.weight"),
        format!("{prefix}.weight"),
    ] {
        if let Some(mut v) = try_load_optional_f32(st, &cand)
            && v.len() >= expected_len
        {
            v.truncate(expected_len);
            return Some(v);
        }
    }
    None
}

fn require_linear_weight(
    st: &SafeTensors,
    prefixes: &[String],
    expected_len: usize,
) -> Result<Vec<f32>> {
    for prefix in prefixes {
        if let Some(v) = try_load_linear_weight(st, prefix, expected_len) {
            return Ok(v);
        }
    }
    let missing = prefixes
        .first()
        .map_or_else(|| "unknown.weight".to_owned(), |p| format!("{p}.weight"));
    Err(Error::MissingTensor(missing))
}

fn load_vit_blocks_from_safetensors(
    st: &SafeTensors,
    d_vit: usize,
) -> Result<Vec<VisionTransformerBlock>> {
    let mut blocks = Vec::new();
    for l in 0..usize::MAX {
        let layer_prefix = format!("vision_tower.encoder.layers.{l}");
        let Some(q_proj) = try_load_linear_weight(
            st,
            &format!("{layer_prefix}.self_attn.q_proj"),
            d_vit * d_vit,
        ) else {
            break;
        };
        let k_proj = require_linear_weight(
            st,
            &[format!("{layer_prefix}.self_attn.k_proj")],
            d_vit * d_vit,
        )?;
        let v_proj = require_linear_weight(
            st,
            &[format!("{layer_prefix}.self_attn.v_proj")],
            d_vit * d_vit,
        )?;
        let o_proj = require_linear_weight(
            st,
            &[format!("{layer_prefix}.self_attn.o_proj")],
            d_vit * d_vit,
        )?;
        let norm1_name = format!("{layer_prefix}.input_layernorm.weight");
        let norm1_weight =
            try_load_optional_f32(st, &norm1_name).ok_or(Error::MissingTensor(norm1_name))?;
        let norm2_pre = format!("{layer_prefix}.pre_feedforward_layernorm.weight");
        let norm2_post = format!("{layer_prefix}.post_attention_layernorm.weight");
        let norm2_weight = try_load_optional_f32(st, &norm2_pre)
            .or_else(|| try_load_optional_f32(st, &norm2_post))
            .ok_or(Error::MissingTensor(norm2_post))?;

        let gate_name = format!("{layer_prefix}.mlp.gate_proj.linear.weight");
        let gate_plain = format!("{layer_prefix}.mlp.gate_proj.weight");
        let fc1_name = format!("{layer_prefix}.mlp.fc1.weight");
        let d_ff = st
            .desc(&gate_name)
            .or_else(|| st.desc(&gate_plain))
            .or_else(|| st.desc(&fc1_name))
            .and_then(|d| d.shape.first().copied())
            .ok_or(Error::MissingTensor(fc1_name))?;
        let mlp_fc1 = require_linear_weight(
            st,
            &[
                format!("{layer_prefix}.mlp.gate_proj"),
                format!("{layer_prefix}.mlp.fc1"),
            ],
            d_ff * d_vit,
        )?;
        let mlp_fc2 = require_linear_weight(
            st,
            &[
                format!("{layer_prefix}.mlp.down_proj"),
                format!("{layer_prefix}.mlp.fc2"),
            ],
            d_vit * d_ff,
        )?;

        blocks.push(VisionTransformerBlock {
            d_vit,
            num_heads: d_vit.div_euclid(64).max(1),
            window_size: 1,
            norm1_weight,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            norm2_weight,
            mlp_fc1,
            mlp_fc2,
            d_ff,
        });
    }
    Ok(blocks)
}

/// Validates checkpoint `vision_tower` and `embed_vision` descriptor shapes without materializing
/// `Vec<f32>` `ViT` blocks, returning `Ok(true)` when a valid vision tower is present (`L127.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if `vision_tower` patch dimensions are malformed.
pub fn validate_checkpoint_vision_headers(st: &SafeTensors) -> Result<bool> {
    Ok(parse_checkpoint_vision_dims(st)?.is_some())
}

fn parse_checkpoint_vision_dims(st: &SafeTensors) -> Result<Option<(usize, usize, usize)>> {
    let Some(input_proj_desc) = st.desc(TENSOR_VISION_INPUT_PROJ_WEIGHT) else {
        return Ok(None);
    };
    if st.desc(TENSOR_EMBED_VISION_PROJ_WEIGHT).is_none() {
        return Ok(None);
    }

    let vision_hidden = input_proj_desc.shape.first().copied().unwrap_or(768);
    let patch_dim = input_proj_desc.shape.get(1).copied().unwrap_or(768);
    let pixels_per_patch = patch_dim.div_euclid(RGB_CHANNELS);
    let patch_size = pixels_per_patch.isqrt();
    if patch_size * patch_size * RGB_CHANNELS != patch_dim {
        return Err(Error::Config(format!(
            "invalid vision patch_dim {patch_dim} (expected 3 * patch_size^2)"
        )));
    }
    Ok(Some((vision_hidden, patch_dim, patch_size)))
}

fn load_checkpoint_vision_tower_arc_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<(VisionPatchProjector, Arc<VisionTower>)>> {
    let Some((vision_hidden, patch_dim, patch_size)) = parse_checkpoint_vision_dims(st)? else {
        return Ok(None);
    };

    let mut w_input_proj = load_tensor_as_f32(st, TENSOR_VISION_INPUT_PROJ_WEIGHT)?;
    let opt_std_scale = try_load_optional_f32(st, "vision_tower.std_scale");
    if let Some(ref std_scale) = opt_std_scale
        && std_scale.len() == vision_hidden
    {
        for (r, &s) in std_scale.iter().enumerate().take(vision_hidden) {
            let row_start = r * patch_dim;
            for c in 0..patch_dim {
                if let Some(v) = w_input_proj.get_mut(row_start + c) {
                    *v *= s;
                }
            }
        }
    }

    let w_embed_vision = load_or_dequantize_2d_matrix(
        st,
        "embed_vision.embedding_projection",
        hidden_size,
        vision_hidden,
        quant_gs,
    )?;

    let mut w_composed = vec![0.0_f32; hidden_size * patch_dim];
    for h in 0..hidden_size {
        let Some(ev_row) = w_embed_vision.get(h * vision_hidden..(h + 1) * vision_hidden) else {
            continue;
        };
        let Some(out_row) = w_composed.get_mut(h * patch_dim..(h + 1) * patch_dim) else {
            continue;
        };
        for (v_idx, &ev_val) in ev_row.iter().enumerate() {
            if ev_val == 0.0 {
                continue;
            }
            let Some(ip_row) = w_input_proj.get(v_idx * patch_dim..(v_idx + 1) * patch_dim) else {
                continue;
            };
            for (c, &ip_val) in ip_row.iter().enumerate() {
                if let Some(dst) = out_row.get_mut(c) {
                    *dst += ev_val * ip_val;
                }
            }
        }
    }

    let opt_std_bias = try_load_optional_f32(st, "vision_tower.std_bias");
    let bias = if let Some(ref std_bias) = opt_std_bias
        && std_bias.len() == vision_hidden
    {
        let mut b_out = vec![0.0_f32; hidden_size];
        for (h, dst_b) in b_out.iter_mut().enumerate() {
            let Some(ev_row) = w_embed_vision.get(h * vision_hidden..(h + 1) * vision_hidden)
            else {
                continue;
            };
            let mut sum = 0.0_f32;
            for (v_idx, &ev_val) in ev_row.iter().enumerate() {
                if let Some(&sb) = std_bias.get(v_idx) {
                    sum += ev_val * sb;
                }
            }
            *dst_b = sum;
        }
        Some(b_out)
    } else {
        Some(vec![0.0_f32; hidden_size])
    };

    let projector = VisionPatchProjector::new(patch_size, hidden_size, w_composed, bias)
        .map_err(|e| Error::Config(format!("VisionPatchProjector init failed: {e}")))?;

    let blocks = load_vit_blocks_from_safetensors(st, vision_hidden)?;
    let pos_embed =
        try_load_optional_f32(st, "vision_tower.patch_embedder.position_embedding_table");
    let tower = Arc::new(VisionTower {
        patch_size,
        d_vit: vision_hidden,
        hidden_size,
        input_proj_weight: w_input_proj,
        std_scale: opt_std_scale,
        std_bias: opt_std_bias,
        pos_embed,
        blocks,
        embed_vision_weight: w_embed_vision,
    });
    register_vision_tower_arc(&projector, Arc::clone(&tower));
    Ok(Some((projector, tower)))
}

/// Loads [`VisionTower`] (including multi-layer `ViT` blocks) when present in `st` (`L127.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the checkpoint tensors are malformed.
pub fn load_checkpoint_vision_tower_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<(VisionPatchProjector, VisionTower)>> {
    Ok(
        load_checkpoint_vision_tower_arc_if_present(st, hidden_size, quant_gs)?
            .map(|(proj, tower)| (proj, (*tower).clone())),
    )
}

/// Loads [`VisionPatchProjector`] from `vision_tower.patch_embedder.input_proj.weight` and
/// `embed_vision.embedding_projection` when present in `st` (`L105.C.1`, `L127.A.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if the tensors are present but malformed.
pub fn load_checkpoint_vision_projector_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<VisionPatchProjector>> {
    Ok(
        load_checkpoint_vision_tower_arc_if_present(st, hidden_size, quant_gs)?
            .map(|(proj, _)| proj),
    )
}

#[cfg(test)]
mod tests;
