//! Real `SafeTensors` checkpoint loader (`from_safetensors` / `from_safetensors_dir`) and
//! serializer for [`Inkling2VisionEncoder`] (`Track L207.D`).
//!
//! Fails loudly on missing required tensors, unsupported dtypes, or shape mismatches.

#![forbid(unsafe_code)]

use std::path::Path;

use flm_common::{Error, Result};
use flm_safetensors::SafeTensors;

use super::{Inkling2VisionConfig, Inkling2VisionEncoder, Inkling2VisionWeights};
use crate::vision::{
    block::VisionBlock,
    config::VisionActFn,
    generic_tower::VisionLayerNorm,
    image_gen::safetensors::{
        load_f32_tensor_exact, load_linear_exact, load_optional_f32_tensor_exact,
        push_linear_tensors, write_f32_tensors_to_file,
    },
};

const CONFIG_JSON_FILENAME: &str = "config.json";
const TENSOR_PATCH_EMBED: &str = "vision_model.patch_embedding";
const TENSOR_POSEMB: &str = "vision_model.position_embedding";
const TENSOR_POST_LN_WEIGHT: &str = "vision_model.post_layernorm.weight";
const TENSOR_POST_LN_BIAS: &str = "vision_model.post_layernorm.bias";
const TENSOR_PROJ_NORM_WEIGHT: &str = "multi_modal_projector.norm.weight";
const TENSOR_PROJ_NORM_BIAS: &str = "multi_modal_projector.norm.bias";
const TENSOR_PROJ_FC1: &str = "multi_modal_projector.fc1";
const TENSOR_PROJ_FC2: &str = "multi_modal_projector.fc2";

fn load_posemb_tensor(st: &SafeTensors, config: &Inkling2VisionConfig) -> Result<Vec<f32>> {
    let side = config.posemb_grid_size;
    let hidden = config.hidden_size;
    let desc = st.desc(TENSOR_POSEMB).ok_or_else(|| {
        Error::Tensor(format!(
            "Required tensor '{TENSOR_POSEMB}' missing from safetensors"
        ))
    })?;
    let dims = desc.shape.as_slice();
    let grid_2d = [side.saturating_mul(side), hidden];
    let grid_3d = [side, side, hidden];
    if dims == grid_2d {
        load_f32_tensor_exact(st, TENSOR_POSEMB, &grid_2d)
    } else if dims == grid_3d {
        load_f32_tensor_exact(st, TENSOR_POSEMB, &grid_3d)
    } else {
        Err(Error::InvalidShape(format!(
            "Tensor '{TENSOR_POSEMB}' shape {dims:?} != expected {grid_2d:?} or {grid_3d:?}"
        )))
    }
}

impl Inkling2VisionEncoder {
    /// Load an [`Inkling2VisionEncoder`] from an open [`SafeTensors`] checkpoint archive.
    ///
    /// # Errors
    /// Returns [`Error::Tensor`], [`Error::InvalidShape`], or [`Error::Config`] if any required
    /// weight tensor is missing, has an unsupported dtype, or mismatches `config`.
    pub fn from_safetensors(st: &SafeTensors, config: Inkling2VisionConfig) -> Result<Self> {
        config.validate()?;
        let patch_dim = config.patch_dim();
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;
        let merged = config.merged_dim();
        let proj_hidden = config.projection_hidden_dim;
        let text_hidden = config.text_hidden_size;
        let vis_cfg = config.to_vision_config();

        let patch_proj = load_linear_exact(st, TENSOR_PATCH_EMBED, patch_dim, hidden)?;
        let posemb = load_posemb_tensor(st, &config)?;

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for layer_idx in 0..config.num_hidden_layers {
            let pfx = format!("vision_model.layers.{layer_idx}");
            let norm1 =
                load_f32_tensor_exact(st, &format!("{pfx}.input_layernorm.weight"), &[hidden])?;
            let norm2 = load_f32_tensor_exact(
                st,
                &format!("{pfx}.post_attention_layernorm.weight"),
                &[hidden],
            )?;
            let q_proj = load_linear_exact(st, &format!("{pfx}.self_attn.q_proj"), hidden, hidden)?;
            let k_proj = load_linear_exact(st, &format!("{pfx}.self_attn.k_proj"), hidden, hidden)?;
            let v_proj = load_linear_exact(st, &format!("{pfx}.self_attn.v_proj"), hidden, hidden)?;
            let o_proj = load_linear_exact(st, &format!("{pfx}.self_attn.o_proj"), hidden, hidden)?;
            let fc1 = load_linear_exact(st, &format!("{pfx}.mlp.fc1"), hidden, inter)?;
            let up = if config.act_fn == VisionActFn::Swiglu {
                Some(load_linear_exact(
                    st,
                    &format!("{pfx}.mlp.up_proj"),
                    hidden,
                    inter,
                )?)
            } else {
                None
            };
            let fc2 = load_linear_exact(st, &format!("{pfx}.mlp.fc2"), inter, hidden)?;
            blocks.push(VisionBlock::new(
                vis_cfg.clone(),
                (norm1, norm2),
                (q_proj, k_proj, v_proj, o_proj),
                (fc1, up, fc2),
            ));
        }

        let post_ln_w = load_f32_tensor_exact(st, TENSOR_POST_LN_WEIGHT, &[hidden])?;
        let post_ln_b = load_optional_f32_tensor_exact(st, TENSOR_POST_LN_BIAS, &[hidden])?;
        let post_norm = VisionLayerNorm::new(post_ln_w, post_ln_b, config.layer_norm_eps)?;

        let proj_norm =
            match load_optional_f32_tensor_exact(st, TENSOR_PROJ_NORM_WEIGHT, &[merged])? {
                Some(w) => {
                    let b = load_optional_f32_tensor_exact(st, TENSOR_PROJ_NORM_BIAS, &[merged])?;
                    Some(VisionLayerNorm::new(w, b, config.layer_norm_eps)?)
                }
                None => None,
            };
        let proj_fc1 = load_linear_exact(st, TENSOR_PROJ_FC1, merged, proj_hidden)?;
        let proj_fc2 = load_linear_exact(st, TENSOR_PROJ_FC2, proj_hidden, text_hidden)?;

        Self::new(
            config,
            Inkling2VisionWeights {
                patch_proj,
                posemb,
                blocks,
                post_norm,
                proj_norm,
                proj_fc1,
                proj_fc2,
            },
        )
    }

    /// Load an [`Inkling2VisionEncoder`] from a checkpoint directory containing `config.json` and
    /// `model.safetensors` (or sharded `model.safetensors.index.json`).
    ///
    /// # Errors
    /// Returns [`Error`] if `config.json` is missing/invalid or safetensors loading fails.
    pub fn from_safetensors_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let config_path = dir.join(CONFIG_JSON_FILENAME);
        let raw_cfg = std::fs::read_to_string(&config_path).map_err(|err| {
            Error::Config(format!(
                "Failed reading Inkling-2 config.json at '{}': {err}",
                config_path.display()
            ))
        })?;
        let config = Inkling2VisionConfig::from_config_json_str(&raw_cfg)?;
        Self::from_safetensors_dir_with_config(dir, config)
    }

    /// Load an [`Inkling2VisionEncoder`] from a checkpoint directory or `.safetensors` file path
    /// with an explicit [`Inkling2VisionConfig`].
    ///
    /// # Errors
    /// Returns [`Error`] if opening the safetensors file/directory fails or tensor validation fails.
    pub fn from_safetensors_dir_with_config(
        dir_or_file: impl AsRef<Path>,
        config: Inkling2VisionConfig,
    ) -> Result<Self> {
        let st = SafeTensors::open(dir_or_file)?;
        Self::from_safetensors(&st, config)
    }

    /// Serialize all weights of this [`Inkling2VisionEncoder`] into a `.safetensors` file.
    ///
    /// # Errors
    /// Returns [`Error`] on filesystem or serialization failure.
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let cfg = self.config();
        let mut tensors: Vec<(String, Vec<usize>, &[f32])> = Vec::new();
        push_linear_tensors(&mut tensors, TENSOR_PATCH_EMBED, self.patch_proj());
        tensors.push((
            TENSOR_POSEMB.to_owned(),
            vec![cfg.posemb_grid_size, cfg.posemb_grid_size, cfg.hidden_size],
            self.posemb(),
        ));
        for (idx, block) in self.blocks().iter().enumerate() {
            let pfx = format!("vision_model.layers.{idx}");
            tensors.push((
                format!("{pfx}.input_layernorm.weight"),
                vec![cfg.hidden_size],
                &block.norm1_weight,
            ));
            tensors.push((
                format!("{pfx}.post_attention_layernorm.weight"),
                vec![cfg.hidden_size],
                &block.norm2_weight,
            ));
            push_linear_tensors(
                &mut tensors,
                &format!("{pfx}.self_attn.q_proj"),
                &block.q_proj,
            );
            push_linear_tensors(
                &mut tensors,
                &format!("{pfx}.self_attn.k_proj"),
                &block.k_proj,
            );
            push_linear_tensors(
                &mut tensors,
                &format!("{pfx}.self_attn.v_proj"),
                &block.v_proj,
            );
            push_linear_tensors(
                &mut tensors,
                &format!("{pfx}.self_attn.o_proj"),
                &block.o_proj,
            );
            push_linear_tensors(
                &mut tensors,
                &format!("{pfx}.mlp.fc1"),
                &block.mlp_gate_or_fc1,
            );
            if let Some(ref up) = block.mlp_up {
                push_linear_tensors(&mut tensors, &format!("{pfx}.mlp.up_proj"), up);
            }
            push_linear_tensors(
                &mut tensors,
                &format!("{pfx}.mlp.fc2"),
                &block.mlp_down_or_fc2,
            );
        }
        tensors.push((
            TENSOR_POST_LN_WEIGHT.to_owned(),
            vec![cfg.hidden_size],
            &self.post_norm().weight,
        ));
        if let Some(ref bias) = self.post_norm().bias {
            tensors.push((TENSOR_POST_LN_BIAS.to_owned(), vec![cfg.hidden_size], bias));
        }
        if let Some(pn) = self.proj_norm() {
            tensors.push((
                TENSOR_PROJ_NORM_WEIGHT.to_owned(),
                vec![cfg.merged_dim()],
                &pn.weight,
            ));
            if let Some(ref bias) = pn.bias {
                tensors.push((
                    TENSOR_PROJ_NORM_BIAS.to_owned(),
                    vec![cfg.merged_dim()],
                    bias,
                ));
            }
        }
        push_linear_tensors(&mut tensors, TENSOR_PROJ_FC1, self.proj_fc1());
        push_linear_tensors(&mut tensors, TENSOR_PROJ_FC2, self.proj_fc2());
        write_f32_tensors_to_file(path.as_ref(), &tensors)
    }
}
