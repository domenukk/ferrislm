//! Layer-level weights loading for attention (KDA, MLA, GQA) and MLP (Dense, `MoE`) modules.

use std::sync::Arc;

use flm_common::Result;
use flm_safetensors::SafeTensors;
use gpu_compute::ComputeDevice;

use super::{
    constants::{
        PREFIX_BARE_LAYERS, PREFIX_LANGUAGE_MODEL_LAYERS, PREFIX_LAYERS, PREFIX_MLP,
        PREFIX_MODEL_LANGUAGE_MODEL_LAYERS, PROJ_DOWN, PROJ_GATE, PROJ_UP, SUFFIX_WEIGHT,
    },
    tensors::load_quant_linear_with_context,
};
use crate::modules::{
    dense_mlp::DenseMlp,
    linear::{QuantBuffer, QuantLinear, RepackedTiles},
};

mod deepseek_v4;
pub(crate) mod dory2;
mod ergo;
pub(crate) mod ext_dispatch;
mod gguf_projection;
pub(crate) mod gigachat4;
mod kda;
mod lfm3;
mod mhc;
mod mla;
mod moe;
mod muse_glimmer;
pub(crate) mod nemotron_h;
pub mod qwen3_tts;
mod qwen4_ext;
pub mod ultravox;

pub(crate) use deepseek_v4::load_deepseek_v4_attn;
pub(crate) use ergo::{
    load_ergo_attention, load_ergo_dense_mlp, load_ergo_layer_norms, load_ergo_moe,
};
pub use gguf_projection::{
    GgufQuantProjection, load_gguf_quant_projection, map_gguf_tensor_scheme,
};
pub use gigachat4::load_gated_rmsnorm;
pub(crate) use gigachat4::{
    load_gigachat4_gdn, load_gigachat4_layer_norms, load_gigachat4_mla, load_gigachat4_norm_site,
    parse_optional_gigachat4_config,
};
pub(crate) use kda::{is_qwen_linear_attention, load_kda, load_quant_linear_deinterleaved_gate};
pub(crate) use lfm3::{build_custom_zero_tail_rope, load_lfm3_layer_norms, load_lfm3_short_conv};
pub(crate) use mhc::load_mhc_model_ext;
pub(crate) use mla::load_mla;
pub(crate) use moe::{MoeLoadParams, load_moe};
pub(crate) use muse_glimmer::{load_muse_glimmer_attention, load_muse_glimmer_norms};
pub use qwen3_tts::Qwen3TtsCodePredictor;
pub(crate) use qwen4_ext::{load_qwen4_indexer_layers, load_qwen4_ple_layers};
pub use ultravox::UltravoxAudioProjector;

/// Defers eager per-projection GPU upload for sibling weights (`q/k/v`, `gate/up`, KDA `in_proj`,
/// MLA `q_a/kv_a/g`, shared-expert `gate/up`) so `DeviceQuantWeights::upload_concat_with_views`
/// uploads each group once into a single read-only concatenated GPU buffer (`L188.E`, `L196.A`).
pub(crate) const fn sibling_upload_ctx(
    _context: Option<&Arc<dyn ComputeDevice>>,
) -> Option<&Arc<dyn ComputeDevice>> {
    None
}

/// Builds a 4-row interleaved [`flm_quant::Q4Tile4x8Matrix`] for a resident [`QuantLinear`] projection
/// (`attn_qkv`, `attn_o`, `shared_expert`) when CPU weights are present (`L110.A.3`, `L141.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error::Quant`] if a projection with a supported shape fails to repack.
pub fn try_repack_resident_quant_linear_4x8(
    linear: &QuantLinear,
) -> Result<Option<flm_quant::Q4Tile4x8Matrix<half::bf16, half::bf16>>> {
    if linear.w_q.is_empty()
        || linear.out_features == 0
        || linear.in_features == 0
        || !linear.in_features.is_multiple_of(flm_quant::Q8_BLOCK_ELEMS)
        || linear.group_size == 0
        || !linear.group_size.is_multiple_of(flm_quant::Q8_BLOCK_ELEMS)
    {
        return Ok(None);
    }
    match linear.repacked_tile_4x8() {
        Some(RepackedTiles::Affine4Bf16(existing)) => return Ok(Some(existing.clone())),
        // Already tile-only or native non-Affine4 storage: nothing to repack into 4-bit tiles.
        Some(
            RepackedTiles::Q4_0(_)
            | RepackedTiles::Gguf(_)
            | RepackedTiles::Kquant(_)
            | RepackedTiles::Affine8(_)
            | RepackedTiles::AffineBits(_)
            | RepackedTiles::Mxfp4(_)
            | RepackedTiles::Fp8E4m3(_)
            | RepackedTiles::BonsaiTernary(_),
        ) => return Ok(None),
        None => {}
    }
    let mat = flm_quant::QuantizedMatrix {
        w_q: linear.w_q.as_slice(),
        scales: linear.scales.as_slice(),
        biases: linear.biases.as_slice(),
        shape: flm_quant::QuantizedShape {
            out_features: linear.out_features,
            in_features: linear.in_features,
            group_size: linear.group_size,
        },
    };
    let repacked = flm_quant::repack_q4_tile_4x8(&mat)
        .map_err(|err| flm_common::Error::Quant(err.to_string()))?;
    flm_quant::increment_repacked_layout_count();
    Ok(Some(repacked))
}

pub(crate) fn maybe_repack_resident_quant_linear(
    linear: QuantLinear,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<QuantLinear> {
    let linear = if context.is_none() {
        super::host_resident::pin_if_budget_allows(linear)?
    } else {
        linear
    };
    if linear.repacked_tile_4x8().is_some() {
        return Ok(linear);
    }
    let is_cpu =
        context.is_none_or(|ctx| matches!(ctx.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu));
    if !is_cpu || !flm_quant::cpu_repack_enabled() || !linear.w_q.is_mapped() {
        return Ok(linear);
    }
    if matches!(linear.w_q, QuantBuffer::ZeroCopy { .. }) && context.is_none() {
        return Ok(linear);
    }
    if let Some(tile) = try_repack_resident_quant_linear_4x8(&linear)? {
        Ok(linear.with_repacked_tile_4x8(tile))
    } else {
        Ok(linear)
    }
}

pub(crate) fn load_dense_mlp(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    dense_inter: usize,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<DenseMlp> {
    if st.desc(&format!("blocks.{l}.mlp.0.weight")).is_some()
        && st.desc("embed_table.weight").is_some()
    {
        return Ok(DenseMlp::new(
            QuantLinear::zeros_with_group_size(0, 0, quant_gs),
            QuantLinear::zeros_with_group_size(0, 0, quant_gs),
            QuantLinear::zeros_with_group_size(0, 0, quant_gs),
        ));
    }
    let lm_prefix = format!("{PREFIX_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_MLP}");
    let lang_prefix = format!("language.model.layers.{l}{PREFIX_MLP}");
    let qwen4_prefix = format!("{PREFIX_MODEL_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_MLP}");
    let talker_prefix = format!("talker.model.layers.{l}{PREFIX_MLP}");
    let is_gemma4_lm = super::is_gemma4_checkpoint(st);
    let prefix = if st
        .desc(&format!("{lm_prefix}{PROJ_GATE}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        lm_prefix
    } else if st
        .desc(&format!("{lang_prefix}{PROJ_GATE}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        lang_prefix
    } else if st
        .desc(&format!("{qwen4_prefix}{PROJ_GATE}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        qwen4_prefix
    } else if st
        .desc(&format!("{talker_prefix}{PROJ_GATE}{SUFFIX_WEIGHT}"))
        .is_some()
    {
        talker_prefix
    } else {
        format!("{PREFIX_LAYERS}{l}{PREFIX_MLP}")
    };
    let sib_ctx = sibling_upload_ctx(context);
    let load_ql = |name, in_f, out_f, up_ctx| {
        let ql = load_quant_linear_with_context(
            st,
            &format!("{prefix}{name}"),
            in_f,
            out_f,
            quant_gs,
            up_ctx,
        )?;
        maybe_repack_resident_quant_linear(ql, context)
    };
    let gate_proj = load_ql(PROJ_GATE, hidden, dense_inter, sib_ctx)?;
    let up_proj = load_ql(PROJ_UP, hidden, dense_inter, sib_ctx)?;
    let down_proj = load_ql(PROJ_DOWN, dense_inter, hidden, context)?;

    Ok(DenseMlp::new(gate_proj, up_proj, down_proj).with_geglu(is_gemma4_lm))
}

pub(crate) fn load_gqa(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    quant_gs: usize,
    eps: f32,
    spec_and_json: (Option<&flm_common::ModelSpec>, Option<&serde_json::Value>),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<crate::modules::gqa::GqaAttention> {
    let mut gqa = super::gqa::load_gqa(st, l, hidden, quant_gs, eps, spec_and_json, context)?;
    gqa.q_proj = maybe_repack_resident_quant_linear(gqa.q_proj, context)?;
    gqa.k_proj = maybe_repack_resident_quant_linear(gqa.k_proj, context)?;
    gqa.v_proj = maybe_repack_resident_quant_linear(gqa.v_proj, context)?;
    gqa.o_proj = maybe_repack_resident_quant_linear(gqa.o_proj, context)?;
    Ok(gqa)
}

/// Load real checkpoint vision projector if present in safetensors (`L105.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if weight parsing or dequantization fails.
pub fn load_checkpoint_vision_projector_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<crate::modules::vision::VisionPatchProjector>> {
    super::multimodal_loader::load_checkpoint_vision_projector_if_present(st, hidden_size, quant_gs)
}

/// Load real checkpoint audio encoder if present in safetensors (`L105.C.1`).
///
/// # Errors
/// Returns [`flm_common::Error`] if weight parsing or dequantization fails.
pub fn load_checkpoint_audio_encoder_if_present(
    st: &SafeTensors,
    hidden_size: usize,
    quant_gs: usize,
) -> Result<Option<crate::modules::audio::AudioEncoder>> {
    super::multimodal_loader::load_checkpoint_audio_encoder_if_present(st, hidden_size, quant_gs)
}

/// Construct a zero-weight [`crate::model::DecoderLayer`] placeholder when a layer is masked out (`L162.C.1`).
#[must_use]
pub fn inactive_decoder_layer(
    plan: &flm_common::LayerPlan,
    config: &crate::ModelConfig,
) -> crate::model::DecoderLayer {
    crate::model::DecoderLayer::inactive_placeholder(plan, config)
}

const MULTIMODAL_ENCODER_PREFIXES: &[&str] = &[
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "vision_model.",
    "model.vision_model.",
    "embed_vision.",
    "model.embed_vision.",
    "audio_tower.",
    "model.audio_tower.",
    "audio_model.",
    "model.audio_model.",
    "embed_audio.",
    "model.embed_audio.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
    "mm_projector.",
    "model.mm_projector.",
    "vision_projection.",
    "audio_projection.",
    "fm_modules.",
    "speaker_encoder.",
];

const MTP_MODULE_PREFIXES: &[&str] = &[
    "mtp.",
    "model.mtp.",
    "language_model.mtp.",
    "model.language_model.mtp.",
    "model.text_model.mtp.",
    "nextn.",
];

const MTP_LAYER_INDICATOR_SUBSTRS: &[&str] = &[
    ".nextn.",
    ".enorm.",
    ".hnorm.",
    ".eh_proj.",
    ".shared_head.",
    ".shared_head_norm.",
    ".shared_head_head.",
    ".pre_fc_norm_embedding.",
    ".pre_fc_norm_hidden.",
];

const DECODER_LAYER_PREFIXES: &[&str] = &[
    "language_model.model.layers.",
    "language.model.layers.",
    "language_model.layers.",
    "model.language_model.layers.",
    "model.text_model.layers.",
    "model.decoder.layers.",
    "model.layers.",
    "talker.model.layers.",
    "backbone.layers.",
    "transformer.h.",
    "layers.",
    "blk.",
    "blocks.",
];

const NESTED_LAYERS_SEGMENT: &str = ".layers.";

const UNTIED_EMBED_SUBSTRS: &[&str] = &[
    "per_layer_model_projection",
    "per_layer_projection_norm",
    "embed_tokens_per_layer",
    "per_layer_token_embd",
    "embed_positions",
    ".wpe.",
];

const UNTIED_EMBED_PREFIXES: &[&str] = &["wpe."];

const TIEABLE_EMBED_SUBSTRS: &[&str] = &[
    "embed_tokens",
    "tok_embeddings",
    "word_embeddings",
    "token_embd",
    ".wte.",
];

const TIEABLE_EMBED_PREFIXES: &[&str] = &["wte."];

const HEAD_AND_NORM_SUBSTRS: &[&str] = &["lm_head", "final_layernorm", ".output_norm.", ".ln_f."];

const HEAD_AND_NORM_PREFIXES: &[&str] = &[
    "output.weight",
    "output.scales",
    "output.biases",
    "output.bias",
    "model.norm.",
    "language_model.model.norm.",
    "language.model.norm.",
    "model.language_model.norm.",
    "model.text_model.norm.",
    "output_norm.",
    "ln_f.",
    "backbone.norm_f.",
    "model.norm_f.",
    "transformer.ln_f.",
];

const HEAD_AND_NORM_EXACT: &[&str] = &["output_norm", "norm.weight", "norm.bias"];

fn parse_leading_layer_index(after_prefix: &str, tensor_name: &str) -> Option<usize> {
    let digit_len = after_prefix.bytes().take_while(u8::is_ascii_digit).count();
    if digit_len == 0 || after_prefix.as_bytes().get(digit_len) != Some(&b'.') {
        return None;
    }
    let digits = after_prefix.get(..digit_len)?;
    match digits.parse::<usize>() {
        Ok(layer_idx) => Some(layer_idx),
        Err(err) => {
            tracing::debug!(%err, tensor_name, "layer index segment overflowed usize");
            None
        }
    }
}

fn parse_decoder_layer_index(tensor_name: &str) -> Option<usize> {
    for &prefix in DECODER_LAYER_PREFIXES {
        if let Some(rest) = tensor_name.strip_prefix(prefix)
            && let Some(idx) = parse_leading_layer_index(rest, tensor_name)
        {
            return Some(idx);
        }
    }
    if let Some((_, rest)) = tensor_name.split_once(NESTED_LAYERS_SEGMENT) {
        return parse_leading_layer_index(rest, tensor_name);
    }
    None
}

fn matches_any_prefix(name: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|&pfx| name.starts_with(pfx))
}

fn matches_any_substr(name: &str, substrs: &[&str]) -> bool {
    substrs.iter().any(|&sub| name.contains(sub))
}

/// Returns `true` if `tensor_name` belongs to an active layer or active embed/head/MTP stage under `mask` (`L162.C.1`).
#[must_use]
pub fn is_tensor_active_under_mask(tensor_name: &str, mask: super::ActiveLayerMask) -> bool {
    if matches!(mask, super::ActiveLayerMask::All) {
        return true;
    }
    if matches_any_prefix(tensor_name, MTP_MODULE_PREFIXES)
        || matches_any_substr(tensor_name, MTP_LAYER_INDICATOR_SUBSTRS)
    {
        return mask.includes_mtp();
    }
    if let Some((_, after)) = tensor_name.split_once(PREFIX_BARE_LAYERS) {
        let digit_len = after.bytes().take_while(u8::is_ascii_digit).count();
        if let Some(digits) = after.get(..digit_len) {
            match digits.parse::<usize>() {
                Ok(layer_idx) => return mask.is_layer_active(layer_idx),
                Err(err) => {
                    tracing::debug!(%err, tensor_name, "non-numeric layer segment in tensor name");
                }
            }
        }
    }
    true
}

/// Returns `true` if a safetensors or GGUF shard containing `tensor_name` must be opened or
/// downloaded to satisfy `mask` on a partial-disk worker, head, tail, or thin coordinator node.
///
/// Covers Hugging Face (`model.layers.<N>.*`, `layers.<N>.*`), nested multimodal language backbones
/// (`language_model.model.layers.<N>.*`, `model.language_model.layers.<N>.*`), GGUF (`blk.<N>.*`),
/// `DeepSeek` MLA/indexer/MoE + `nextn` MTP, Qwen3.5/Qwen3-Next linear & full attention + MoE +
/// `mtp.*`, vision/audio towers (skipped when `!mask.includes_embed()`), tieable primary token
/// embeddings (`mask.includes_embed() || mask.includes_head()`), final norm / LM head
/// (`mask.includes_head()`), and in-model `MTP` modules (`mask.includes_mtp()`).
#[must_use]
pub fn is_shard_tensor_required_under_mask(
    tensor_name: &str,
    mask: super::ActiveLayerMask,
) -> bool {
    is_shard_tensor_required_under_mask_with_total_layers(tensor_name, mask, None)
}

/// Variant of [`is_shard_tensor_required_under_mask`] with an optional trunk `total_layers` count.
///
/// Tensors under `model.layers.<idx>.*` or `blk.<idx>.*` with `idx >= total_layers` follow
/// [`super::ActiveLayerMask::includes_mtp`].
#[must_use]
pub fn is_shard_tensor_required_under_mask_with_total_layers(
    tensor_name: &str,
    mask: super::ActiveLayerMask,
    total_layers: Option<usize>,
) -> bool {
    if matches!(mask, super::ActiveLayerMask::All) {
        return true;
    }
    if matches_any_prefix(tensor_name, MULTIMODAL_ENCODER_PREFIXES) {
        return mask.includes_embed();
    }
    if matches_any_prefix(tensor_name, MTP_MODULE_PREFIXES)
        || matches_any_substr(tensor_name, MTP_LAYER_INDICATOR_SUBSTRS)
    {
        return mask.includes_mtp();
    }
    if let Some(layer_idx) = parse_decoder_layer_index(tensor_name) {
        if total_layers.is_some_and(|total| layer_idx >= total) {
            return mask.includes_mtp();
        }
        return mask.is_layer_active(layer_idx);
    }
    if matches_any_substr(tensor_name, UNTIED_EMBED_SUBSTRS)
        || matches_any_prefix(tensor_name, UNTIED_EMBED_PREFIXES)
    {
        return mask.includes_embed();
    }
    if matches_any_substr(tensor_name, TIEABLE_EMBED_SUBSTRS)
        || matches_any_prefix(tensor_name, TIEABLE_EMBED_PREFIXES)
    {
        return mask.includes_embed() || mask.includes_head() || mask.includes_mtp();
    }
    if matches_any_substr(tensor_name, HEAD_AND_NORM_SUBSTRS)
        || matches_any_prefix(tensor_name, HEAD_AND_NORM_PREFIXES)
        || HEAD_AND_NORM_EXACT.contains(&tensor_name)
    {
        return mask.includes_head();
    }
    true
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

    use flm_common::{DType, Result, Shape};
    use flm_safetensors::{DeclaredTensor, FILE_SAFETENSORS_INDEX, SafeTensorsWriter};

    use super::{is_shard_tensor_required_under_mask, is_tensor_active_under_mask};
    use crate::loader::{
        ActiveLayerMask, load_model_from_dir_with_arch_and_layer_mask,
        load_model_from_dir_with_layer_mask,
    };

    #[test]
    fn is_tensor_active_under_mask_parses_layer_index_zero_copy() {
        let mask = ActiveLayerMask::for_worker_range(2, 5);
        assert!(is_tensor_active_under_mask(
            "model.embed_tokens.weight",
            mask
        ));
        assert!(is_tensor_active_under_mask("lm_head.weight", mask));
        assert!(!is_tensor_active_under_mask(
            "model.layers.0.attention.q_proj.weight",
            mask
        ));
        assert!(!is_tensor_active_under_mask(
            "language_model.model.layers.1.mlp.gate_proj.weight",
            mask
        ));
        assert!(is_tensor_active_under_mask(
            "model.layers.2.attention.q_proj.weight",
            mask
        ));
        assert!(is_tensor_active_under_mask(
            "layers.4.block_sparse_moe.gate.weight",
            mask
        ));
        assert!(!is_tensor_active_under_mask(
            "language_model.model.layers.12.mlp.up_proj.weight",
            mask
        ));
        assert!(is_tensor_active_under_mask(
            "model.layers.shared_norm.weight",
            mask
        ));
        assert!(is_tensor_active_under_mask(
            "model.layers.0.attention.q_proj.weight",
            ActiveLayerMask::All
        ));
    }

    #[test]
    fn active_layer_mask_head_coordinator_and_count_helpers() {
        assert_eq!(ActiveLayerMask::All.active_layer_count(61), 61);

        let coord = ActiveLayerMask::for_coordinator_only();
        assert_eq!(coord, ActiveLayerMask::for_head_range(0, 0));
        assert!(coord.includes_embed());
        assert!(coord.includes_head());
        assert!(!coord.is_layer_active(0));
        assert_eq!(coord.active_layer_count(61), 0);

        let head = ActiveLayerMask::for_head_range(0, 3);
        assert!(head.includes_embed());
        assert!(head.includes_head());
        assert!(head.is_layer_active(0));
        assert!(head.is_layer_active(2));
        assert!(!head.is_layer_active(3));
        assert_eq!(head.active_layer_count(48), 3);

        let tail_worker = ActiveLayerMask::for_worker_range(58, 64);
        assert!(!tail_worker.includes_embed());
        assert!(!tail_worker.includes_head());
        assert_eq!(tail_worker.active_layer_count(61), 3);
        assert_eq!(
            ActiveLayerMask::for_worker_range(70, 80).active_layer_count(61),
            0
        );
    }

    #[test]
    fn is_shard_tensor_required_covers_deepseek_qwen_flash_gguf_and_tied_heads() {
        let worker = ActiveLayerMask::for_worker_range(3, 6);
        let coord = ActiveLayerMask::for_coordinator_only();
        let tail_only = ActiveLayerMask::Range {
            start: 57,
            end: 60,
            include_embed: false,
            include_head: true,
            include_mtp: true,
        };
        let head_no_mtp = ActiveLayerMask::for_head_range(0, 3).with_mtp(false);

        // DeepSeek MLA, indexer, routed/shared experts, and e_score_correction_bias
        for active_tensor in [
            "model.layers.3.self_attn.q_a_proj.weight",
            "model.layers.3.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            "model.layers.4.self_attn.kv_b_proj.weight",
            "model.layers.4.self_attn.indexer.wq_b.weight",
            "model.layers.5.mlp.experts.127.gate_proj.weight",
            "model.layers.5.mlp.shared_experts.down_proj.weight",
            "model.layers.5.mlp.gate.e_score_correction_bias",
            "language_model.model.layers.3.linear_attn.in_proj_qkvz.weight",
            "model.language_model.layers.4.mlp.switch_mlp.gate_proj.weight",
            "model.layers.5.mlp.shared_expert_gate.weight",
            "blk.4.attn_q.weight",
        ] {
            assert!(
                is_shard_tensor_required_under_mask(active_tensor, worker),
                "worker must require {active_tensor}"
            );
            assert!(
                !is_shard_tensor_required_under_mask(active_tensor, coord),
                "coordinator must skip {active_tensor}"
            );
            assert!(is_shard_tensor_required_under_mask(
                active_tensor,
                ActiveLayerMask::All
            ));
        }

        // Vision & audio encoder layers (even with index 3!) skipped when !includes_embed()
        for mm_tensor in [
            "visual.blocks.3.attn.qkv.weight",
            "model.visual.blocks.4.mlp.fc1.weight",
            "vision_tower.encoder.layers.3.self_attn.q_proj.weight",
            "vision_model.encoder.layers.4.mlp.fc1.weight",
            "audio_tower.encoder.layers.3.self_attn.k_proj.weight",
            "audio_model.encoder.layers.4.fc1.weight",
            "multi_modal_projector.linear_1.weight",
            "language_model.model.per_layer_model_projection.weight",
            "language_model.model.embed_tokens_per_layer.weight",
        ] {
            assert!(
                !is_shard_tensor_required_under_mask(mm_tensor, worker),
                "worker must skip {mm_tensor}"
            );
            assert!(
                !is_shard_tensor_required_under_mask(mm_tensor, tail_only),
                "tail_only must skip {mm_tensor}"
            );
            assert!(
                is_shard_tensor_required_under_mask(mm_tensor, coord),
                "coordinator must keep {mm_tensor}"
            );
        }

        // Tieable token embeddings skipped on workers, kept on embed OR head (for tie_word_embeddings)
        for embed_tensor in [
            "model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "tok_embeddings.weight",
            "model.word_embeddings.weight",
            "wte.weight",
            "transformer.wte.weight",
            "token_embd.weight",
        ] {
            assert!(!is_shard_tensor_required_under_mask(embed_tensor, worker));
            assert!(is_shard_tensor_required_under_mask(embed_tensor, coord));
            assert!(
                is_shard_tensor_required_under_mask(embed_tensor, tail_only),
                "tail_only must keep tieable {embed_tensor}"
            );
        }

        // Final norm, LM head, and MTP skipped on workers, kept when includes_head()
        for head_tensor in [
            "lm_head.weight",
            "language_model.lm_head.weight",
            "output.weight",
            "output.scales",
            "output.biases",
            "model.norm.weight",
            "language_model.model.norm.weight",
            "output_norm.weight",
            "model.final_layernorm.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
        ] {
            assert!(!is_shard_tensor_required_under_mask(head_tensor, worker));
            assert!(is_shard_tensor_required_under_mask(head_tensor, coord));
            assert!(is_shard_tensor_required_under_mask(head_tensor, tail_only));
        }

        for mtp_tensor in [
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.fc.weight",
            "mtp.norm.weight",
            "mtp.layers.0.self_attn.q_proj.weight",
            "model.mtp.fc.weight",
            "language_model.mtp.layers.0.mlp.gate.weight",
            "model.layers.61.enorm.weight",
            "model.layers.61.hnorm.weight",
            "model.layers.61.eh_proj.weight",
            "model.layers.61.shared_head.norm.weight",
            "model.layers.61.shared_head.head.weight",
            "blk.61.nextn.eh_proj.weight",
            "blk.61.nextn.shared_head_norm.weight",
        ] {
            assert!(!is_shard_tensor_required_under_mask(mtp_tensor, worker));
            assert!(!is_shard_tensor_required_under_mask(
                mtp_tensor,
                head_no_mtp
            ));
            assert!(is_shard_tensor_required_under_mask(mtp_tensor, coord));
            assert!(is_shard_tensor_required_under_mask(mtp_tensor, tail_only));
        }
        assert!(
            super::is_shard_tensor_required_under_mask_with_total_layers(
                "model.layers.61.self_attn.q_a_proj.weight",
                coord,
                Some(61),
            )
        );
        assert!(
            !super::is_shard_tensor_required_under_mask_with_total_layers(
                "model.layers.61.self_attn.q_a_proj.weight",
                head_no_mtp,
                Some(61),
            )
        );
        assert!(
            !super::is_shard_tensor_required_under_mask_with_total_layers(
                "blk.61.ffn_gate_exps.weight",
                ActiveLayerMask::for_worker_range(58, 64),
                Some(61),
            )
        );

        // Unknown global metadata / scale tensor retained for safety
        assert!(is_shard_tensor_required_under_mask(
            "model.global_activation_scale",
            worker
        ));
    }

    fn bf16_ones_bytes(elem_count: usize) -> Vec<u8> {
        let bits = half::bf16::from_f32(0.0625).to_bits().to_le_bytes();
        let mut out = Vec::with_capacity(elem_count * 2);
        for _ in 0..elem_count {
            out.extend_from_slice(&bits);
        }
        out
    }

    fn write_bf16_shard(
        path: &Path,
        specs: &[(String, Vec<usize>)],
        weight_map: &mut BTreeMap<String, String>,
        shard_file: &str,
    ) -> Result<()> {
        let mut decls = Vec::with_capacity(specs.len());
        let mut payloads = Vec::with_capacity(specs.len());
        for (name, dims) in specs {
            let numel: usize = dims.iter().product();
            decls.push(DeclaredTensor::new(
                name.as_str(),
                DType::BF16,
                Shape::new(dims)?,
            )?);
            payloads.push((name.as_str(), bf16_ones_bytes(numel)));
            weight_map.insert(name.clone(), shard_file.to_owned());
        }
        let mut buf = Vec::new();
        let mut writer = SafeTensorsWriter::new(&mut buf, decls, BTreeMap::new())?;
        for (name, bytes) in &payloads {
            writer.write_tensor(name, bytes)?;
        }
        let _receipt = writer.finish()?;
        fs::write(path, buf)?;
        Ok(())
    }

    /// Build a 6-shard Qwen3 dense model on disk:
    /// - shard 1: `model.embed_tokens.weight`
    /// - shards 2..=5: decoder layers `0..4` (1 shard per layer)
    /// - shard 6: `model.norm.weight` (+ `lm_head.weight` when `!tie_word_embeddings`)
    fn write_6_shard_qwen3_checkpoint(dir: &Path, tie_word_embeddings: bool) -> Result<()> {
        const H: usize = 64;
        const INTER: usize = 128;
        const VOCAB: usize = 48;
        const HEAD_DIM: usize = 32;
        const N_LAYERS: usize = 4;
        const TOTAL_SHARDS: usize = 6;

        #[derive(serde::Serialize)]
        struct IndexFile {
            weight_map: BTreeMap<String, String>,
        }

        let config_json = format!(
            r#"{{
  "architectures": ["Qwen3ForCausalLM"],
  "model_type": "qwen3",
  "hidden_size": {H},
  "intermediate_size": {INTER},
  "num_hidden_layers": {N_LAYERS},
  "num_attention_heads": 2,
  "num_key_value_heads": 2,
  "head_dim": {HEAD_DIM},
  "max_position_embeddings": 1024,
  "vocab_size": {VOCAB},
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "tie_word_embeddings": {tie_word_embeddings},
  "torch_dtype": "bfloat16"
}}"#
        );
        fs::write(dir.join("config.json"), config_json)?;

        let mut weight_map = BTreeMap::new();
        let shard1 = format!("model-00001-of-{TOTAL_SHARDS:05}.safetensors");
        write_bf16_shard(
            &dir.join(&shard1),
            &[("model.embed_tokens.weight".to_owned(), vec![VOCAB, H])],
            &mut weight_map,
            &shard1,
        )?;

        for l in 0..N_LAYERS {
            let sname = format!("model-{:05}-of-{TOTAL_SHARDS:05}.safetensors", l + 2);
            let layer_tensors = vec![
                (format!("model.layers.{l}.input_layernorm.weight"), vec![H]),
                (
                    format!("model.layers.{l}.self_attn.q_proj.weight"),
                    vec![H, H],
                ),
                (
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                    vec![H, H],
                ),
                (
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                    vec![H, H],
                ),
                (
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    vec![H, H],
                ),
                (
                    format!("model.layers.{l}.self_attn.q_norm.weight"),
                    vec![HEAD_DIM],
                ),
                (
                    format!("model.layers.{l}.self_attn.k_norm.weight"),
                    vec![HEAD_DIM],
                ),
                (
                    format!("model.layers.{l}.post_attention_layernorm.weight"),
                    vec![H],
                ),
                (
                    format!("model.layers.{l}.mlp.gate_proj.weight"),
                    vec![INTER, H],
                ),
                (
                    format!("model.layers.{l}.mlp.up_proj.weight"),
                    vec![INTER, H],
                ),
                (
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                    vec![H, INTER],
                ),
            ];
            write_bf16_shard(&dir.join(&sname), &layer_tensors, &mut weight_map, &sname)?;
        }

        let shard6 = format!("model-{TOTAL_SHARDS:05}-of-{TOTAL_SHARDS:05}.safetensors");
        let mut tail_tensors = vec![("model.norm.weight".to_owned(), vec![H])];
        if !tie_word_embeddings {
            tail_tensors.push(("lm_head.weight".to_owned(), vec![VOCAB, H]));
        }
        write_bf16_shard(&dir.join(&shard6), &tail_tensors, &mut weight_map, &shard6)?;

        let index_text = serde_json::to_string_pretty(&IndexFile { weight_map })?;
        fs::write(dir.join(FILE_SAFETENSORS_INDEX), index_text)?;
        Ok(())
    }

    #[test]
    fn partial_disk_worker_and_thin_coordinator_load_with_unowned_shards_deleted() -> Result<()> {
        let cpu: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());

        // 1. Worker serving layers 1..3 with embed (1), layer 0 (2), layer 3 (5), and head (6) DELETED!
        let worker_dir = tempfile::tempdir()?;
        write_6_shard_qwen3_checkpoint(worker_dir.path(), false)?;
        for deleted_shard in [1usize, 2, 5, 6] {
            fs::remove_file(
                worker_dir
                    .path()
                    .join(format!("model-{deleted_shard:05}-of-00006.safetensors")),
            )?;
        }
        let worker_model = load_model_from_dir_with_arch_and_layer_mask(
            Arc::clone(&cpu),
            worker_dir.path(),
            None,
            ActiveLayerMask::for_worker_range(1, 3),
        )?;
        assert_eq!(worker_model.layers.len(), 4);
        assert!(!worker_model.layers[0].is_active());
        assert!(worker_model.layers[1].is_active());
        assert!(worker_model.layers[2].is_active());
        assert!(!worker_model.layers[3].is_active());
        assert_eq!(worker_model.word_embeddings.out_features, 0);
        assert_eq!(worker_model.norm.dim, 0);
        assert_eq!(worker_model.lm_head.out_features, 0);
        drop(worker_model);

        // Deleting an owned shard (layer 1 = shard 3) must fail loudly!
        fs::remove_file(worker_dir.path().join("model-00003-of-00006.safetensors"))?;
        let missing_err = load_model_from_dir_with_arch_and_layer_mask(
            Arc::clone(&cpu),
            worker_dir.path(),
            None,
            ActiveLayerMask::for_worker_range(1, 3),
        )
        .expect_err("worker missing required shard 3 must fail");
        assert!(matches!(missing_err, flm_common::Error::Io(_)));

        // 2. Thin coordinator (0..0) with ALL decoder-layer shards (2..=5) DELETED (both untied & tied)!
        for tie in [false, true] {
            let coord_dir = tempfile::tempdir()?;
            write_6_shard_qwen3_checkpoint(coord_dir.path(), tie)?;
            for deleted_layer_shard in 2..=5usize {
                fs::remove_file(coord_dir.path().join(format!(
                    "model-{deleted_layer_shard:05}-of-00006.safetensors"
                )))?;
            }
            let coord_model = load_model_from_dir_with_layer_mask(
                Arc::clone(&cpu),
                coord_dir.path(),
                None,
                false,
                false,
                ActiveLayerMask::for_coordinator_only(),
            )?;
            assert_eq!(coord_model.layers.len(), 4);
            assert!(coord_model.layers.iter().all(|layer| !layer.is_active()));
            assert_eq!(coord_model.word_embeddings.out_features, 48);
            assert_eq!(coord_model.word_embeddings.in_features, 64);
            assert_eq!(coord_model.norm.dim, 64);
            assert_eq!(coord_model.lm_head.out_features, 48);
            assert_eq!(coord_model.lm_head.in_features, 64);
        }
        Ok(())
    }
}
