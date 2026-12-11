//! GGUF multimodal projector (`mmproj-*.gguf`) tensor role and naming table (`L145.C.1`).

#![forbid(unsafe_code)]

use flm_safetensors::GgufMappedStore;

/// Logical tensor role inside an `mmproj-*.gguf` vision encoder and projector file (`L145.C.1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MmprojTensorRole {
    /// Patch embedding convolution / linear weight (`v.patch_embd.weight`).
    PatchEmbedWeight,
    /// Optional temporal / second patch embedding weight (`v.patch_embd.weight.1` in Conv3d split layout).
    PatchEmbedWeight1,
    /// Optional patch embedding bias (`v.patch_embd.bias`).
    PatchEmbedBias,
    /// Learned positional embedding table (`v.position_embd.weight`).
    PositionEmbed,
    /// Optional CLS token embedding (`v.class_embd`).
    ClassEmbed,
    /// Optional pre-encoder `LayerNorm` weight (`v.pre_ln.weight`).
    PreNormWeight,
    /// Optional pre-encoder `LayerNorm` bias (`v.pre_ln.bias`).
    PreNormBias,
    /// Optional post-encoder `LayerNorm` weight (`v.post_ln.weight`).
    PostNormWeight,
    /// Optional post-encoder `LayerNorm` bias (`v.post_ln.bias`).
    PostNormBias,
    /// Per-block pre-attention `LayerNorm` weight (`v.blk.{i}.ln1.weight`).
    BlockLn1Weight(usize),
    /// Per-block pre-attention `LayerNorm` bias (`v.blk.{i}.ln1.bias`).
    BlockLn1Bias(usize),
    /// Per-block fused QKV projection weight (`v.blk.{i}.attn_qkv.weight`).
    BlockAttnQkvWeight(usize),
    /// Per-block fused QKV projection bias (`v.blk.{i}.attn_qkv.bias`).
    BlockAttnQkvBias(usize),
    /// Per-block separate Q projection weight (`v.blk.{i}.attn_q.weight`).
    BlockAttnQWeight(usize),
    /// Per-block separate Q projection bias (`v.blk.{i}.attn_q.bias`).
    BlockAttnQBias(usize),
    /// Per-block separate K projection weight (`v.blk.{i}.attn_k.weight`).
    BlockAttnKWeight(usize),
    /// Per-block separate K projection bias (`v.blk.{i}.attn_k.bias`).
    BlockAttnKBias(usize),
    /// Per-block separate V projection weight (`v.blk.{i}.attn_v.weight`).
    BlockAttnVWeight(usize),
    /// Per-block separate V projection bias (`v.blk.{i}.attn_v.bias`).
    BlockAttnVBias(usize),
    /// Per-block attention output projection weight (`v.blk.{i}.attn_out.weight`).
    BlockAttnOutWeight(usize),
    /// Per-block attention output projection bias (`v.blk.{i}.attn_out.bias`).
    BlockAttnOutBias(usize),
    /// Per-block pre-MLP `LayerNorm` weight (`v.blk.{i}.ln2.weight`).
    BlockLn2Weight(usize),
    /// Per-block pre-MLP `LayerNorm` bias (`v.blk.{i}.ln2.bias`).
    BlockLn2Bias(usize),
    /// Per-block MLP up/fc1 weight (`v.blk.{i}.ffn_up.weight`).
    BlockFfnUpWeight(usize),
    /// Per-block MLP up/fc1 bias (`v.blk.{i}.ffn_up.bias`).
    BlockFfnUpBias(usize),
    /// Per-block MLP `SwiGLU` gate weight (`v.blk.{i}.ffn_gate.weight`).
    BlockFfnGateWeight(usize),
    /// Per-block MLP `SwiGLU` gate bias (`v.blk.{i}.ffn_gate.bias`).
    BlockFfnGateBias(usize),
    /// Per-block MLP down/fc2 weight (`v.blk.{i}.ffn_down.weight`).
    BlockFfnDownWeight(usize),
    /// Per-block MLP down/fc2 bias (`v.blk.{i}.ffn_down.bias`).
    BlockFfnDownBias(usize),
    /// Multimodal projector pre-norm weight (`mm.0.norm.weight` / `mm.norm.weight`).
    MmNormWeight,
    /// Multimodal projector pre-norm bias (`mm.0.norm.bias` / `mm.norm.bias`).
    MmNormBias,
    /// Multimodal projector first linear layer weight (`mm.0.weight` / `mm.model.mlp.0.weight`).
    Mm0Weight,
    /// Multimodal projector first linear layer bias (`mm.0.bias` / `mm.model.mlp.0.bias`).
    Mm0Bias,
    /// Multimodal projector second linear layer weight (`mm.2.weight` / `mm.model.mlp.2.weight`).
    Mm2Weight,
    /// Multimodal projector second linear layer bias (`mm.2.bias` / `mm.model.mlp.2.bias`).
    Mm2Bias,
    /// Resampler learned query tensor (`mm.resampler.query` / `v.resampler.query`).
    MmResamplerQuery,
    /// Resampler key/value projection weight (`mm.resampler.kv.weight`).
    MmResamplerKvWeight,
    /// Resampler output projection weight (`mm.resampler.out.weight`).
    MmResamplerOutWeight,
}

/// GGUF tensor-naming table for `mmproj-*.gguf` files (`L145.C.1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MmprojTensorNamer;

impl MmprojTensorNamer {
    /// Return the primary canonical GGUF tensor name for `role`.
    #[must_use]
    pub fn canonical_gguf_name(role: MmprojTensorRole) -> String {
        match role {
            MmprojTensorRole::PatchEmbedWeight => "v.patch_embd.weight".to_owned(),
            MmprojTensorRole::PatchEmbedWeight1 => "v.patch_embd.weight.1".to_owned(),
            MmprojTensorRole::PatchEmbedBias => "v.patch_embd.bias".to_owned(),
            MmprojTensorRole::PositionEmbed => "v.position_embd.weight".to_owned(),
            MmprojTensorRole::ClassEmbed => "v.class_embd".to_owned(),
            MmprojTensorRole::PreNormWeight => "v.pre_ln.weight".to_owned(),
            MmprojTensorRole::PreNormBias => "v.pre_ln.bias".to_owned(),
            MmprojTensorRole::PostNormWeight => "v.post_ln.weight".to_owned(),
            MmprojTensorRole::PostNormBias => "v.post_ln.bias".to_owned(),
            MmprojTensorRole::BlockLn1Weight(i) => format!("v.blk.{i}.ln1.weight"),
            MmprojTensorRole::BlockLn1Bias(i) => format!("v.blk.{i}.ln1.bias"),
            MmprojTensorRole::BlockAttnQkvWeight(i) => format!("v.blk.{i}.attn_qkv.weight"),
            MmprojTensorRole::BlockAttnQkvBias(i) => format!("v.blk.{i}.attn_qkv.bias"),
            MmprojTensorRole::BlockAttnQWeight(i) => format!("v.blk.{i}.attn_q.weight"),
            MmprojTensorRole::BlockAttnQBias(i) => format!("v.blk.{i}.attn_q.bias"),
            MmprojTensorRole::BlockAttnKWeight(i) => format!("v.blk.{i}.attn_k.weight"),
            MmprojTensorRole::BlockAttnKBias(i) => format!("v.blk.{i}.attn_k.bias"),
            MmprojTensorRole::BlockAttnVWeight(i) => format!("v.blk.{i}.attn_v.weight"),
            MmprojTensorRole::BlockAttnVBias(i) => format!("v.blk.{i}.attn_v.bias"),
            MmprojTensorRole::BlockAttnOutWeight(i) => format!("v.blk.{i}.attn_out.weight"),
            MmprojTensorRole::BlockAttnOutBias(i) => format!("v.blk.{i}.attn_out.bias"),
            MmprojTensorRole::BlockLn2Weight(i) => format!("v.blk.{i}.ln2.weight"),
            MmprojTensorRole::BlockLn2Bias(i) => format!("v.blk.{i}.ln2.bias"),
            MmprojTensorRole::BlockFfnUpWeight(i) => format!("v.blk.{i}.ffn_up.weight"),
            MmprojTensorRole::BlockFfnUpBias(i) => format!("v.blk.{i}.ffn_up.bias"),
            MmprojTensorRole::BlockFfnGateWeight(i) => format!("v.blk.{i}.ffn_gate.weight"),
            MmprojTensorRole::BlockFfnGateBias(i) => format!("v.blk.{i}.ffn_gate.bias"),
            MmprojTensorRole::BlockFfnDownWeight(i) => format!("v.blk.{i}.ffn_down.weight"),
            MmprojTensorRole::BlockFfnDownBias(i) => format!("v.blk.{i}.ffn_down.bias"),
            MmprojTensorRole::MmNormWeight => "mm.0.norm.weight".to_owned(),
            MmprojTensorRole::MmNormBias => "mm.0.norm.bias".to_owned(),
            MmprojTensorRole::Mm0Weight => "mm.0.weight".to_owned(),
            MmprojTensorRole::Mm0Bias => "mm.0.bias".to_owned(),
            MmprojTensorRole::Mm2Weight => "mm.2.weight".to_owned(),
            MmprojTensorRole::Mm2Bias => "mm.2.bias".to_owned(),
            MmprojTensorRole::MmResamplerQuery => "mm.resampler.query".to_owned(),
            MmprojTensorRole::MmResamplerKvWeight => "mm.resampler.kv.weight".to_owned(),
            MmprojTensorRole::MmResamplerOutWeight => "mm.resampler.out.weight".to_owned(),
        }
    }

    /// Return all candidate GGUF tensor names (`v.*`, `clip.vision.*`, `mm.*`) for `role` in priority order.
    #[must_use]
    pub fn candidate_gguf_names(role: MmprojTensorRole) -> Vec<String> {
        match role {
            MmprojTensorRole::PatchEmbedWeight => vec![
                "v.patch_embd.weight".to_owned(),
                "v.patch_embd.weight.0".to_owned(),
                "clip.vision.patch_embd.weight".to_owned(),
            ],
            MmprojTensorRole::PatchEmbedWeight1 => vec![
                "v.patch_embd.weight.1".to_owned(),
                "clip.vision.patch_embd.weight.1".to_owned(),
            ],
            MmprojTensorRole::PatchEmbedBias => vec![
                "v.patch_embd.bias".to_owned(),
                "clip.vision.patch_embd.bias".to_owned(),
            ],
            MmprojTensorRole::PositionEmbed => vec![
                "v.position_embd.weight".to_owned(),
                "clip.vision.position_embd.weight".to_owned(),
            ],
            MmprojTensorRole::ClassEmbed => vec![
                "v.class_embd".to_owned(),
                "clip.vision.class_embd".to_owned(),
            ],
            MmprojTensorRole::PreNormWeight => vec![
                "v.pre_ln.weight".to_owned(),
                "clip.vision.pre_ln.weight".to_owned(),
            ],
            MmprojTensorRole::PreNormBias => vec![
                "v.pre_ln.bias".to_owned(),
                "clip.vision.pre_ln.bias".to_owned(),
            ],
            MmprojTensorRole::PostNormWeight => vec![
                "v.post_ln.weight".to_owned(),
                "clip.vision.post_ln.weight".to_owned(),
            ],
            MmprojTensorRole::PostNormBias => vec![
                "v.post_ln.bias".to_owned(),
                "clip.vision.post_ln.bias".to_owned(),
            ],
            MmprojTensorRole::BlockLn1Weight(i) => vec![
                format!("v.blk.{i}.ln1.weight"),
                format!("clip.vision.blk.{i}.ln1.weight"),
            ],
            MmprojTensorRole::BlockLn1Bias(i) => vec![
                format!("v.blk.{i}.ln1.bias"),
                format!("clip.vision.blk.{i}.ln1.bias"),
            ],
            MmprojTensorRole::BlockAttnQkvWeight(i) => vec![
                format!("v.blk.{i}.attn_qkv.weight"),
                format!("clip.vision.blk.{i}.attn_qkv.weight"),
            ],
            MmprojTensorRole::BlockAttnQkvBias(i) => vec![
                format!("v.blk.{i}.attn_qkv.bias"),
                format!("clip.vision.blk.{i}.attn_qkv.bias"),
            ],
            MmprojTensorRole::BlockAttnQWeight(i) => vec![
                format!("v.blk.{i}.attn_q.weight"),
                format!("clip.vision.blk.{i}.attn_q.weight"),
            ],
            MmprojTensorRole::BlockAttnQBias(i) => vec![
                format!("v.blk.{i}.attn_q.bias"),
                format!("clip.vision.blk.{i}.attn_q.bias"),
            ],
            MmprojTensorRole::BlockAttnKWeight(i) => vec![
                format!("v.blk.{i}.attn_k.weight"),
                format!("clip.vision.blk.{i}.attn_k.weight"),
            ],
            MmprojTensorRole::BlockAttnKBias(i) => vec![
                format!("v.blk.{i}.attn_k.bias"),
                format!("clip.vision.blk.{i}.attn_k.bias"),
            ],
            MmprojTensorRole::BlockAttnVWeight(i) => vec![
                format!("v.blk.{i}.attn_v.weight"),
                format!("clip.vision.blk.{i}.attn_v.weight"),
            ],
            MmprojTensorRole::BlockAttnVBias(i) => vec![
                format!("v.blk.{i}.attn_v.bias"),
                format!("clip.vision.blk.{i}.attn_v.bias"),
            ],
            MmprojTensorRole::BlockAttnOutWeight(i) => vec![
                format!("v.blk.{i}.attn_out.weight"),
                format!("clip.vision.blk.{i}.attn_out.weight"),
            ],
            MmprojTensorRole::BlockAttnOutBias(i) => vec![
                format!("v.blk.{i}.attn_out.bias"),
                format!("clip.vision.blk.{i}.attn_out.bias"),
            ],
            MmprojTensorRole::BlockLn2Weight(i) => vec![
                format!("v.blk.{i}.ln2.weight"),
                format!("clip.vision.blk.{i}.ln2.weight"),
            ],
            MmprojTensorRole::BlockLn2Bias(i) => vec![
                format!("v.blk.{i}.ln2.bias"),
                format!("clip.vision.blk.{i}.ln2.bias"),
            ],
            MmprojTensorRole::BlockFfnUpWeight(i) => vec![
                format!("v.blk.{i}.ffn_up.weight"),
                format!("clip.vision.blk.{i}.ffn_up.weight"),
                format!("v.blk.{i}.mlp.fc1.weight"),
            ],
            MmprojTensorRole::BlockFfnUpBias(i) => vec![
                format!("v.blk.{i}.ffn_up.bias"),
                format!("clip.vision.blk.{i}.ffn_up.bias"),
                format!("v.blk.{i}.mlp.fc1.bias"),
            ],
            MmprojTensorRole::BlockFfnGateWeight(i) => vec![
                format!("v.blk.{i}.ffn_gate.weight"),
                format!("clip.vision.blk.{i}.ffn_gate.weight"),
            ],
            MmprojTensorRole::BlockFfnGateBias(i) => vec![
                format!("v.blk.{i}.ffn_gate.bias"),
                format!("clip.vision.blk.{i}.ffn_gate.bias"),
            ],
            MmprojTensorRole::BlockFfnDownWeight(i) => vec![
                format!("v.blk.{i}.ffn_down.weight"),
                format!("clip.vision.blk.{i}.ffn_down.weight"),
                format!("v.blk.{i}.mlp.fc2.weight"),
            ],
            MmprojTensorRole::BlockFfnDownBias(i) => vec![
                format!("v.blk.{i}.ffn_down.bias"),
                format!("clip.vision.blk.{i}.ffn_down.bias"),
                format!("v.blk.{i}.mlp.fc2.bias"),
            ],
            MmprojTensorRole::MmNormWeight => vec![
                "mm.0.norm.weight".to_owned(),
                "mm.norm.weight".to_owned(),
                "v.mm.norm.weight".to_owned(),
                "mm.ln_q.weight".to_owned(),
                "mm.input_norm.weight".to_owned(),
            ],
            MmprojTensorRole::MmNormBias => vec![
                "mm.0.norm.bias".to_owned(),
                "mm.norm.bias".to_owned(),
                "v.mm.norm.bias".to_owned(),
                "mm.ln_q.bias".to_owned(),
                "mm.input_norm.bias".to_owned(),
            ],
            MmprojTensorRole::Mm0Weight => vec![
                "mm.0.weight".to_owned(),
                "mm.model.mlp.0.weight".to_owned(),
                "v.mm.0.weight".to_owned(),
                "mm.linear.weight".to_owned(),
                "mm.input_projection.weight".to_owned(),
            ],
            MmprojTensorRole::Mm0Bias => vec![
                "mm.0.bias".to_owned(),
                "mm.model.mlp.0.bias".to_owned(),
                "v.mm.0.bias".to_owned(),
                "mm.linear.bias".to_owned(),
                "mm.input_projection.bias".to_owned(),
            ],
            MmprojTensorRole::Mm2Weight => vec![
                "mm.2.weight".to_owned(),
                "mm.model.mlp.2.weight".to_owned(),
                "v.mm.2.weight".to_owned(),
                "mm.1.weight".to_owned(),
            ],
            MmprojTensorRole::Mm2Bias => vec![
                "mm.2.bias".to_owned(),
                "mm.model.mlp.2.bias".to_owned(),
                "v.mm.2.bias".to_owned(),
                "mm.1.bias".to_owned(),
            ],
            MmprojTensorRole::MmResamplerQuery => vec![
                "mm.resampler.query".to_owned(),
                "v.resampler.query".to_owned(),
                "mm.query".to_owned(),
            ],
            MmprojTensorRole::MmResamplerKvWeight => vec![
                "mm.resampler.kv.weight".to_owned(),
                "v.resampler.kv.weight".to_owned(),
            ],
            MmprojTensorRole::MmResamplerOutWeight => vec![
                "mm.resampler.out.weight".to_owned(),
                "v.resampler.out.weight".to_owned(),
            ],
        }
    }

    /// Resolve the first matching tensor name present in `store` for `role`.
    #[must_use]
    pub fn resolve_in_store(store: &GgufMappedStore, role: MmprojTensorRole) -> Option<String> {
        let tensors = store.tensors();
        Self::candidate_gguf_names(role)
            .into_iter()
            .find(|candidate| tensors.contains_key(candidate.as_str()))
    }
}
