//! GGUF `mmproj-*.gguf` weight loader dispatching authentic native towers (`qwen3vl_merger`,
//! `lfm3vl` + `lfm3a`) alongside composable [`GenericVisionTower`] projectors.

#![forbid(unsafe_code)]

use std::{path::Path, sync::Arc};

use flm_common::{Error, Result};
use flm_safetensors::GgufMappedStore;

use super::{
    metadata::{MmprojMetadata, meta_f32, parse_mmproj_metadata},
    namer::{MmprojTensorNamer, MmprojTensorRole},
};
use crate::{
    model::Model,
    modules::{Linear, vision::VisionPatchProjector},
    vision::{
        block::VisionBlock,
        config::VisionActFn,
        lfm3_mmproj::{load_lfm3_audio_from_gguf, load_lfm3_vision_from_gguf},
        native_ops::{load_gguf_optional_f32, load_gguf_tensor_f32_exact},
        native_registry::{
            NativeAudioEncoder, NativeVisionEncoder, register_eager_mmproj_native_towers,
        },
        projector_registry::{
            DEFAULT_VISION_LN_EPS, GenericVisionMerger, GenericVisionTower, ProjectorKind,
            VisionLayerNorm, VisionMergerKind, VisionTowerSpec,
        },
        qwen3_vl::loader::load_qwen3_vl_from_gguf,
    },
};

/// Loaded `mmproj-*.gguf` multimodal projector package (`L145.C.1`, `L208.A`).
#[derive(Debug)]
pub struct MmprojPackage {
    /// Parsed GGUF metadata.
    pub metadata: MmprojMetadata,
    /// Assembled [`VisionTowerSpec`].
    pub spec: VisionTowerSpec,
    /// Full [`GenericVisionTower`] with loaded GGUF weights (or lightweight delegate when
    /// `native_vision` carries a specialized architecture such as `Qwen3-VL` or `LFM3-VL`).
    pub tower: GenericVisionTower,
    /// Folded [`VisionPatchProjector`] for attachment to [`Model`].
    pub projector: VisionPatchProjector,
    /// Authentic specialized native vision encoder (`qwen3vl_merger`, `lfm3vl`) when present.
    pub native_vision: Option<Arc<NativeVisionEncoder>>,
    /// Authentic specialized native audio encoder (`lfm3a`) when present in dual `mmproj`.
    pub native_audio: Option<Arc<NativeAudioEncoder>>,
}

impl MmprojPackage {
    /// Run the loaded [`GenericVisionTower`] on `[grid_h * grid_w, patch_dim]` patches,
    /// returning `[expected_tokens, out_hidden_size]`.
    ///
    /// # Errors
    /// Returns [`Error`] if input dimensions do not match [`Self::spec`].
    pub fn forward_cpu(&self, patches: &[f32], grid_h: usize, grid_w: usize) -> Result<Vec<f32>> {
        self.tower.forward_cpu(patches, grid_h, grid_w)
    }

    /// Encode raw image container bytes (`PNG`/`JPEG`/`WebP`/`BMP`/`PNM`) through the authentic
    /// native vision encoder when present (`qwen3vl_merger`, `lfm3vl`).
    ///
    /// # Errors
    /// Returns [`Error`] if no native vision encoder is attached or image decoding fails.
    pub fn encode_image_bytes(
        &self,
        raw_bytes: &[u8],
        hint_h: usize,
        hint_w: usize,
    ) -> Result<crate::vision::native_registry::EncodedVisionTokens> {
        let enc = self.native_vision.as_ref().ok_or_else(|| {
            Error::Config(format!(
                "MmprojPackage '{}' has no native byte-level vision encoder",
                self.metadata.projector_kind.canonical_name()
            ))
        })?;
        enc.encode_image_bytes(raw_bytes, hint_h, hint_w)
    }

    /// Encode raw audio container bytes (`WAV`/`FLAC`/`MP3`/`OGG`/`PCM16`) through the authentic
    /// native audio encoder when present (`lfm3a`).
    ///
    /// # Errors
    /// Returns [`Error`] if this `mmproj` carries no audio encoder or decoding fails.
    pub fn encode_audio_bytes(
        &self,
        raw_bytes: &[u8],
    ) -> Result<crate::vision::native_registry::EncodedAudioTokens> {
        let enc = self.native_audio.as_ref().ok_or_else(|| {
            Error::Config(format!(
                "MmprojPackage '{}' has no native audio encoder",
                self.metadata.projector_kind.canonical_name()
            ))
        })?;
        enc.encode_audio_bytes(raw_bytes)
    }
}

fn load_role_f32(
    store: &GgufMappedStore,
    role: MmprojTensorRole,
    expected_elems: usize,
) -> Result<Vec<f32>> {
    let name = MmprojTensorNamer::resolve_in_store(store, role).ok_or_else(|| {
        Error::Tensor(format!(
            "Missing required mmproj tensor for role {:?} (expected '{}')",
            role,
            MmprojTensorNamer::canonical_gguf_name(role)
        ))
    })?;
    load_gguf_tensor_f32_exact(store, &name, expected_elems)
}

fn load_optional_role_f32(
    store: &GgufMappedStore,
    role: MmprojTensorRole,
    expected_elems: usize,
) -> Result<Option<Vec<f32>>> {
    let Some(name) = MmprojTensorNamer::resolve_in_store(store, role) else {
        return Ok(None);
    };
    load_gguf_tensor_f32_exact(store, &name, expected_elems).map(Some)
}

/// Load an [`MmprojPackage`] from a mapped [`GgufMappedStore`].
///
/// # Errors
/// Returns [`Error`] if metadata is invalid, any required tensor is missing, or tensor shapes mismatch.
pub fn load_mmproj_from_gguf_store(store: &GgufMappedStore) -> Result<MmprojPackage> {
    load_mmproj_from_gguf_store_inner(store, true)
}

pub(crate) fn load_mmproj_from_gguf_file_unregistered(path: &Path) -> Result<MmprojPackage> {
    let store = GgufMappedStore::open(path)?;
    load_mmproj_from_gguf_store_inner(&store, false)
}

fn load_mmproj_from_gguf_store_inner(
    store: &GgufMappedStore,
    register_tower: bool,
) -> Result<MmprojPackage> {
    let metadata = parse_mmproj_metadata(store.metadata())?;
    let eps = meta_f32(store.metadata(), "clip.vision.attention.layer_norm_epsilon")?
        .unwrap_or(DEFAULT_VISION_LN_EPS);
    let spec = VisionTowerSpec::from_kind_and_config(
        metadata.projector_kind,
        metadata.vision_config.clone(),
    )?;

    // Specialized authentic native paths (`qwen3vl_merger` and `lfm3vl` + `lfm3a`) avoid
    // duplicating hundreds of MB into GenericVisionTower while supporting hybrid Conv2D + GQA
    // and LayerNorm-with-bias VisionBlocks.
    if metadata.projector_kind == ProjectorKind::Lfm3VlVision {
        return load_native_lfm3_mmproj(store, metadata, spec);
    }
    if metadata.projector_kind == ProjectorKind::Qwen3Vl
        && store.tensors().contains_key("v.position_embd.weight")
    {
        return load_native_qwen3_vl_mmproj(store, metadata, spec, eps);
    }

    load_generic_mmproj(store, metadata, spec, eps, register_tower)
}

fn build_lightweight_delegate_tower(spec: &VisionTowerSpec) -> GenericVisionTower {
    let patch_dim = spec.patch_embedding.patch_dim().max(1);
    let d = spec.config.hidden_size.max(1);
    let out_d = spec.config.out_hidden_size.max(1);
    GenericVisionTower::new_native_delegate(
        spec.clone(),
        Linear::zeros(patch_dim, d, false),
        GenericVisionMerger::LinearProj {
            norm: None,
            proj: Linear::zeros(d, out_d, false),
        },
    )
}

fn load_native_lfm3_mmproj(
    store: &GgufMappedStore,
    metadata: MmprojMetadata,
    spec: VisionTowerSpec,
) -> Result<MmprojPackage> {
    let vision_enc = Arc::new(load_lfm3_vision_from_gguf(store)?);
    let native_vision = Some(Arc::new(NativeVisionEncoder::Lfm3Vl(vision_enc)));
    let native_audio = if metadata.has_audio_encoder
        && metadata.audio_projector_kind == Some(ProjectorKind::Lfm3OmniAudio)
    {
        Some(Arc::new(NativeAudioEncoder::Lfm3(Arc::new(
            load_lfm3_audio_from_gguf(store)?,
        ))))
    } else {
        None
    };

    let p = metadata.vision_config.patch_size;
    let d = metadata.vision_config.hidden_size;
    let out_d = metadata.vision_config.out_hidden_size;
    let static_dim = p.saturating_mul(p).saturating_mul(3);
    let w0 =
        load_gguf_tensor_f32_exact(store, "v.patch_embd.weight", d.saturating_mul(static_dim))?;
    let projector = build_patch_projector_from_mmproj(store, p, out_d, d, static_dim, &w0, None)?;
    let tower = build_lightweight_delegate_tower(&spec);
    Ok(MmprojPackage {
        metadata,
        spec,
        tower,
        projector,
        native_vision,
        native_audio,
    })
}

fn load_native_qwen3_vl_mmproj(
    store: &GgufMappedStore,
    metadata: MmprojMetadata,
    spec: VisionTowerSpec,
    eps: f32,
) -> Result<MmprojPackage> {
    let qwen_enc = Arc::new(load_qwen3_vl_from_gguf(
        store,
        &metadata.vision_config,
        eps,
    )?);
    let native_vision = Some(Arc::new(NativeVisionEncoder::Qwen3Vl(qwen_enc)));

    let p = metadata.vision_config.patch_size;
    let d = metadata.vision_config.hidden_size;
    let out_d = metadata.vision_config.out_hidden_size;
    let static_dim = p.saturating_mul(p).saturating_mul(3);
    let w0_name = MmprojTensorNamer::resolve_in_store(store, MmprojTensorRole::PatchEmbedWeight)
        .ok_or_else(|| Error::MissingTensor("v.patch_embd.weight".to_owned()))?;
    let w0 = load_gguf_tensor_f32_exact(store, &w0_name, d.saturating_mul(static_dim))?;
    let bias = load_gguf_optional_f32(store, "v.patch_embd.bias", d)?;
    let projector =
        build_patch_projector_from_mmproj(store, p, out_d, d, static_dim, &w0, bias.as_deref())?;
    let tower = build_lightweight_delegate_tower(&spec);
    Ok(MmprojPackage {
        metadata,
        spec,
        tower,
        projector,
        native_vision,
        native_audio: None,
    })
}

fn load_generic_mmproj(
    store: &GgufMappedStore,
    metadata: MmprojMetadata,
    spec: VisionTowerSpec,
    eps: f32,
    register_tower: bool,
) -> Result<MmprojPackage> {
    let cfg = &spec.config;
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let out_d = cfg.out_hidden_size;
    let patch_dim = spec.patch_embedding.patch_dim();

    let patch_w = if let Some(name1) =
        MmprojTensorNamer::resolve_in_store(store, MmprojTensorRole::PatchEmbedWeight1)
    {
        let half_dim = patch_dim.div_euclid(2);
        let w0 = load_role_f32(store, MmprojTensorRole::PatchEmbedWeight, d * half_dim)?;
        let w1 = load_gguf_tensor_f32_exact(store, &name1, d * half_dim)?;
        let mut combined = Vec::with_capacity(d * patch_dim);
        for (r0, r1) in w0
            .chunks_exact(half_dim)
            .zip(w1.chunks_exact(half_dim))
            .take(d)
        {
            combined.extend_from_slice(r0);
            combined.extend_from_slice(r1);
        }
        combined
    } else {
        load_role_f32(store, MmprojTensorRole::PatchEmbedWeight, d * patch_dim)?
    };
    let patch_b = load_optional_role_f32(store, MmprojTensorRole::PatchEmbedBias, d)?;
    let patch_proj = Linear::new(patch_dim, d, patch_w.clone(), patch_b.clone());

    let pos_embed = load_optional_pos_embed(store, d)?;
    let blocks = load_generic_blocks(store, cfg, d, inter)?;

    let post_norm =
        if let Some(post_w) = load_optional_role_f32(store, MmprojTensorRole::PostNormWeight, d)? {
            let post_b = load_optional_role_f32(store, MmprojTensorRole::PostNormBias, d)?;
            Some(VisionLayerNorm::new(post_w, post_b, eps)?)
        } else {
            None
        };
    let merger = load_merger_from_store(store, &spec, eps)?;

    let tower = GenericVisionTower::new(
        spec.clone(),
        patch_proj,
        pos_embed,
        blocks,
        post_norm,
        merger,
    )?;
    let projector = build_patch_projector_from_mmproj(
        store,
        cfg.patch_size,
        out_d,
        d,
        patch_dim,
        &patch_w,
        patch_b.as_deref(),
    )?;
    if register_tower {
        crate::loader::multimodal_loader::register_generic_vision_tower(&projector, tower.clone());
    }

    Ok(MmprojPackage {
        metadata,
        spec,
        tower,
        projector,
        native_vision: None,
        native_audio: None,
    })
}

fn load_optional_pos_embed(store: &GgufMappedStore, d: usize) -> Result<Option<Vec<f32>>> {
    let Some(pos_name) =
        MmprojTensorNamer::resolve_in_store(store, MmprojTensorRole::PositionEmbed)
    else {
        return Ok(None);
    };
    let desc = store
        .tensors()
        .get(&pos_name)
        .ok_or_else(|| Error::Tensor(format!("Missing tensor '{pos_name}'")))?;
    let total_elems: usize = desc.dimensions.iter().try_fold(1usize, |acc, &dim_val| {
        let du = usize::try_from(dim_val).map_err(|e| Error::InvalidShape(e.to_string()))?;
        acc.checked_mul(du)
            .ok_or_else(|| Error::InvalidShape("pos_embed overflow".to_owned()))
    })?;
    if total_elems == 0 || !total_elems.is_multiple_of(d) {
        return Err(Error::InvalidShape(format!(
            "GGUF position embedding '{pos_name}' element count {total_elems} is not divisible by hidden_size {d}"
        )));
    }
    load_gguf_tensor_f32_exact(store, &pos_name, total_elems).map(Some)
}

fn load_generic_blocks(
    store: &GgufMappedStore,
    cfg: &crate::vision::VisionConfig,
    d: usize,
    inter: usize,
) -> Result<Vec<VisionBlock>> {
    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for layer_idx in 0..cfg.num_hidden_layers {
        let ln1_w = load_role_f32(store, MmprojTensorRole::BlockLn1Weight(layer_idx), d)?;
        let (q_proj, k_proj, v_proj) = load_mmproj_block_qkv(store, layer_idx, d)?;
        let out_w = load_role_f32(
            store,
            MmprojTensorRole::BlockAttnOutWeight(layer_idx),
            d * d,
        )?;
        let out_b =
            load_optional_role_f32(store, MmprojTensorRole::BlockAttnOutBias(layer_idx), d)?;
        let o_proj = Linear::new(d, d, out_w, out_b);
        let ln2_w = load_role_f32(store, MmprojTensorRole::BlockLn2Weight(layer_idx), d)?;
        let up_w = load_role_f32(
            store,
            MmprojTensorRole::BlockFfnUpWeight(layer_idx),
            inter * d,
        )?;
        let up_b =
            load_optional_role_f32(store, MmprojTensorRole::BlockFfnUpBias(layer_idx), inter)?;
        let up_proj = Linear::new(d, inter, up_w, up_b);
        let down_w = load_role_f32(
            store,
            MmprojTensorRole::BlockFfnDownWeight(layer_idx),
            d * inter,
        )?;
        let down_b =
            load_optional_role_f32(store, MmprojTensorRole::BlockFfnDownBias(layer_idx), d)?;
        let down_proj = Linear::new(inter, d, down_w, down_b);

        let mut block_cfg = cfg.clone();
        let mlp_tuple = if let Some(gate_w) = load_optional_role_f32(
            store,
            MmprojTensorRole::BlockFfnGateWeight(layer_idx),
            inter * d,
        )? {
            let gate_b = load_optional_role_f32(
                store,
                MmprojTensorRole::BlockFfnGateBias(layer_idx),
                inter,
            )?;
            let gate_proj = Linear::new(d, inter, gate_w, gate_b);
            block_cfg.act_fn = VisionActFn::Swiglu;
            (gate_proj, Some(up_proj), down_proj)
        } else {
            (up_proj, None, down_proj)
        };

        blocks.push(VisionBlock::new(
            block_cfg,
            (ln1_w, ln2_w),
            (q_proj, k_proj, v_proj, o_proj),
            mlp_tuple,
        ));
    }
    Ok(blocks)
}

fn load_mmproj_block_qkv(
    store: &GgufMappedStore,
    layer_idx: usize,
    d: usize,
) -> Result<(Linear, Linear, Linear)> {
    if MmprojTensorNamer::resolve_in_store(store, MmprojTensorRole::BlockAttnQkvWeight(layer_idx))
        .is_some()
    {
        let w = load_role_f32(
            store,
            MmprojTensorRole::BlockAttnQkvWeight(layer_idx),
            3 * d * d,
        )?;
        let b =
            load_optional_role_f32(store, MmprojTensorRole::BlockAttnQkvBias(layer_idx), 3 * d)?;
        let qw = w
            .get(0..d * d)
            .ok_or_else(|| Error::Config("mmproj fused QKV Q slice OOB".to_owned()))?
            .to_vec();
        let kw = w
            .get(d * d..2 * d * d)
            .ok_or_else(|| Error::Config("mmproj fused QKV K slice OOB".to_owned()))?
            .to_vec();
        let vw = w
            .get(2 * d * d..3 * d * d)
            .ok_or_else(|| Error::Config("mmproj fused QKV V slice OOB".to_owned()))?
            .to_vec();
        let (qb, kb, vb) = if let Some(ref bias_all) = b {
            (
                Some(
                    bias_all
                        .get(0..d)
                        .ok_or_else(|| Error::Config("mmproj fused QKV Q bias OOB".to_owned()))?
                        .to_vec(),
                ),
                Some(
                    bias_all
                        .get(d..2 * d)
                        .ok_or_else(|| Error::Config("mmproj fused QKV K bias OOB".to_owned()))?
                        .to_vec(),
                ),
                Some(
                    bias_all
                        .get(2 * d..3 * d)
                        .ok_or_else(|| Error::Config("mmproj fused QKV V bias OOB".to_owned()))?
                        .to_vec(),
                ),
            )
        } else {
            (None, None, None)
        };
        Ok((
            Linear::new(d, d, qw, qb),
            Linear::new(d, d, kw, kb),
            Linear::new(d, d, vw, vb),
        ))
    } else {
        let qw = load_role_f32(store, MmprojTensorRole::BlockAttnQWeight(layer_idx), d * d)?;
        let kw = load_role_f32(store, MmprojTensorRole::BlockAttnKWeight(layer_idx), d * d)?;
        let vw = load_role_f32(store, MmprojTensorRole::BlockAttnVWeight(layer_idx), d * d)?;
        let qb = load_optional_role_f32(store, MmprojTensorRole::BlockAttnQBias(layer_idx), d)?;
        let kb = load_optional_role_f32(store, MmprojTensorRole::BlockAttnKBias(layer_idx), d)?;
        let vb = load_optional_role_f32(store, MmprojTensorRole::BlockAttnVBias(layer_idx), d)?;
        Ok((
            Linear::new(d, d, qw, qb),
            Linear::new(d, d, kw, kb),
            Linear::new(d, d, vw, vb),
        ))
    }
}

fn load_merger_from_store(
    store: &GgufMappedStore,
    spec: &VisionTowerSpec,
    eps: f32,
) -> Result<GenericVisionMerger> {
    let d = spec.config.hidden_size;
    let out_d = spec.config.out_hidden_size;

    match spec.merger_kind {
        VisionMergerKind::SpatialMerge2x2 | VisionMergerKind::PixelShuffle { .. } => {
            let scale_factor = spec.spatial_merge_factor();
            let merged_dim = spec.merger_kind.merged_input_dim(d);
            let norm = if let Some(norm_name) =
                MmprojTensorNamer::resolve_in_store(store, MmprojTensorRole::MmNormWeight)
            {
                let desc = store
                    .tensors()
                    .get(&norm_name)
                    .ok_or_else(|| Error::Tensor(format!("Missing tensor '{norm_name}'")))?;
                let dim_raw = desc
                    .dimensions
                    .first()
                    .copied()
                    .ok_or_else(|| Error::InvalidShape("Missing norm dimension".to_owned()))?;
                let ln_dim =
                    usize::try_from(dim_raw).map_err(|e| Error::InvalidShape(e.to_string()))?;
                let nw = load_gguf_tensor_f32_exact(store, &norm_name, ln_dim)?;
                let nb = load_optional_role_f32(store, MmprojTensorRole::MmNormBias, ln_dim)?;
                Some(VisionLayerNorm::new(nw, nb, eps)?)
            } else {
                None
            };
            let (mlp0, mlp2) = load_two_layer_mm(store, merged_dim, out_d)?;
            Ok(GenericVisionMerger::SpatialMergeMlp {
                scale_factor,
                norm,
                mlp0,
                act: VisionActFn::GeluErf,
                mlp2,
            })
        }
        VisionMergerKind::AvgPool2d { kernel_size } => {
            let norm = load_optional_mm_norm(store, d, eps)?;
            let mm0_w = load_role_f32(store, MmprojTensorRole::Mm0Weight, out_d * d)?;
            let mm0_b = load_optional_role_f32(store, MmprojTensorRole::Mm0Bias, out_d)?;
            let proj = Linear::new(d, out_d, mm0_w, mm0_b);
            Ok(GenericVisionMerger::AvgPoolLinear {
                kernel_size,
                norm,
                proj,
            })
        }
        VisionMergerKind::PerceiverResampler { num_queries }
        | VisionMergerKind::QFormer { num_queries } => {
            let queries =
                load_role_f32(store, MmprojTensorRole::MmResamplerQuery, num_queries * d)?;
            let kv_w = load_role_f32(store, MmprojTensorRole::MmResamplerKvWeight, d * d)?;
            let kv_proj = Linear::new(d, d, kv_w, None);
            let out_w = load_role_f32(store, MmprojTensorRole::MmResamplerOutWeight, out_d * d)?;
            let out_proj = Linear::new(d, out_d, out_w, None);
            let norm = load_optional_mm_norm(store, out_d, eps)?;
            Ok(GenericVisionMerger::Resampler {
                queries,
                num_queries,
                kv_proj,
                out_proj,
                norm,
            })
        }
        VisionMergerKind::Mlp2xGelu => {
            let norm = load_optional_mm_norm(store, d, eps)?;
            let (fc1, fc2) = load_two_layer_mm(store, d, out_d)?;
            Ok(GenericVisionMerger::Mlp2x {
                norm,
                fc1,
                act: VisionActFn::GeluErf,
                fc2,
            })
        }
        VisionMergerKind::Linear => {
            let norm = load_optional_mm_norm(store, d, eps)?;
            let mm0_w = load_role_f32(store, MmprojTensorRole::Mm0Weight, out_d * d)?;
            let mm0_b = load_optional_role_f32(store, MmprojTensorRole::Mm0Bias, out_d)?;
            let proj = Linear::new(d, out_d, mm0_w, mm0_b);
            Ok(GenericVisionMerger::LinearProj { norm, proj })
        }
    }
}

fn load_optional_mm_norm(
    store: &GgufMappedStore,
    dim: usize,
    eps: f32,
) -> Result<Option<VisionLayerNorm>> {
    let Some(nw) = load_optional_role_f32(store, MmprojTensorRole::MmNormWeight, dim)? else {
        return Ok(None);
    };
    let nb = load_optional_role_f32(store, MmprojTensorRole::MmNormBias, dim)?;
    VisionLayerNorm::new(nw, nb, eps).map(Some)
}

fn load_two_layer_mm(
    store: &GgufMappedStore,
    in_dim: usize,
    out_d: usize,
) -> Result<(Linear, Linear)> {
    let mm0_name = MmprojTensorNamer::resolve_in_store(store, MmprojTensorRole::Mm0Weight)
        .ok_or_else(|| Error::Tensor("Missing required mmproj tensor 'mm.0.weight'".to_owned()))?;
    let mm0_desc = store
        .tensors()
        .get(&mm0_name)
        .ok_or_else(|| Error::Tensor(format!("Missing tensor '{mm0_name}'")))?;
    let total_mm0: usize = mm0_desc.dimensions.iter().try_fold(1usize, |acc, &v| {
        usize::try_from(v)
            .map_err(|e| Error::InvalidShape(e.to_string()))
            .and_then(|u| {
                acc.checked_mul(u)
                    .ok_or_else(|| Error::InvalidShape("mm0 overflow".to_owned()))
            })
    })?;
    if total_mm0 == 0 || !total_mm0.is_multiple_of(in_dim) {
        return Err(Error::InvalidShape(format!(
            "mmproj tensor '{mm0_name}' elements ({total_mm0}) not divisible by in_dim ({in_dim})"
        )));
    }
    let inter_dim = total_mm0.div_euclid(in_dim);
    let mm0_w = load_gguf_tensor_f32_exact(store, &mm0_name, inter_dim * in_dim)?;
    let mm0_b = load_optional_role_f32(store, MmprojTensorRole::Mm0Bias, inter_dim)?;
    let fc1 = Linear::new(in_dim, inter_dim, mm0_w, mm0_b);
    let mm2_w = load_role_f32(store, MmprojTensorRole::Mm2Weight, out_d * inter_dim)?;
    let mm2_b = load_optional_role_f32(store, MmprojTensorRole::Mm2Bias, out_d)?;
    let fc2 = Linear::new(inter_dim, out_d, mm2_w, mm2_b);
    Ok((fc1, fc2))
}

fn build_patch_projector_from_mmproj(
    store: &GgufMappedStore,
    patch_size: usize,
    out_hidden_size: usize,
    vision_hidden_size: usize,
    patch_dim: usize,
    patch_w: &[f32],
    patch_b: Option<&[f32]>,
) -> Result<VisionPatchProjector> {
    let rgb_patch_dim = patch_size * patch_size * 3;
    let mut weights = vec![0.0_f32; out_hidden_size * rgb_patch_dim];
    for (out_r, dst_row) in weights
        .chunks_exact_mut(rgb_patch_dim)
        .enumerate()
        .take(out_hidden_size)
    {
        let src_r = out_r % vision_hidden_size.max(1);
        let src_row = patch_w
            .get(src_r * patch_dim..(src_r + 1) * patch_dim)
            .unwrap_or(&[]);
        for (col, dst_val) in dst_row.iter_mut().enumerate() {
            *dst_val = src_row.get(col % patch_dim.max(1)).copied().unwrap_or(0.0);
        }
    }
    if store.tensors().is_empty() {
        return Err(Error::Config(
            "mmproj GGUF store contains zero tensors".to_owned(),
        ));
    }
    let bias = patch_b.map(|b| {
        let len = b.len().max(1);
        (0..out_hidden_size)
            .map(|r| b.get(r % len).copied().unwrap_or(0.0))
            .collect::<Vec<f32>>()
    });
    VisionPatchProjector::new(patch_size, out_hidden_size, weights, bias).map_err(|e| {
        Error::Config(format!(
            "Failed to build VisionPatchProjector from mmproj: {e}"
        ))
    })
}

/// Open and load an [`MmprojPackage`] from an `mmproj-*.gguf` file on disk.
///
/// # Errors
/// Returns [`Error`] if the file cannot be opened as a GGUF v3 store or fails mmproj validation.
pub fn load_mmproj_from_gguf_file(path: &Path) -> Result<MmprojPackage> {
    let store = GgufMappedStore::open(path)?;
    load_mmproj_from_gguf_store(&store)
}

/// Load a sibling `mmproj-*.gguf` file and attach its full vision (and optional audio) tower to `model`.
///
/// # Errors
/// Returns [`Error::Config`] if `projection_dim` mismatches `model.config.hidden_size` or the file is malformed.
pub fn attach_mmproj_gguf_to_model(
    model: &mut Model,
    mmproj_path: &Path,
) -> Result<MmprojMetadata> {
    let pkg = load_mmproj_from_gguf_file(mmproj_path)?;
    if pkg.metadata.vision_config.out_hidden_size != model.config.hidden_size {
        return Err(Error::Config(format!(
            "mmproj '{}' projection_dim ({}) does not match language model hidden_size ({})",
            mmproj_path.display(),
            pkg.metadata.vision_config.out_hidden_size,
            model.config.hidden_size
        )));
    }
    crate::loader::multimodal_loader::register_generic_vision_tower(&pkg.projector, pkg.tower);
    model.deferred_mmproj = None;
    model.set_vision_projector(pkg.projector);
    if let Some(proj_arc) = model.vision_projector() {
        register_eager_mmproj_native_towers(proj_arc, pkg.native_vision, pkg.native_audio);
    }
    Ok(pkg.metadata)
}

impl Model {
    /// Load a companion `mmproj-*.gguf` file eagerly and attach its multimodal projector to `self`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `clip.vision.projection_dim` mismatches `self.config.hidden_size`
    /// or if the `mmproj` file is malformed.
    pub fn attach_mmproj_gguf(&mut self, mmproj_path: &Path) -> Result<MmprojMetadata> {
        attach_mmproj_gguf_to_model(self, mmproj_path)
    }

    /// Validate a companion `mmproj-*.gguf` header and register it on `self` for lazy on-demand
    /// materialization on the first multimodal request.
    ///
    /// # Errors
    /// Returns [`Error`] if the header, tensor directory, or `projection_dim` is invalid.
    pub fn register_lazy_mmproj_gguf(&mut self, mmproj_path: &Path) -> Result<MmprojMetadata> {
        crate::vision::lazy_mmproj::register_lazy_mmproj_gguf(self, mmproj_path)
    }
}
