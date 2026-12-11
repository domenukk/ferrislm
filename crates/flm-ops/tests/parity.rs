// verification-level: V5
//! Dual-implementation parity tests comparing GPU (WGSL) against CPU reference.
//!
//! Asserts `rel_l2(gpu, cpu) < 1e-5` on random and deterministic inputs across all
//! kernel families: elementwise, normalization, QGEMM, attention, KDA, `MoE`,
//! sequence transforms, and fused dispatches.
#![cfg(test)]

mod parity_suites;
use parity_suites::common::setup_env;

#[test]
fn test_kernel_registry_stable_ids() {
    use flm_ops::registry::{
        ID_ARGMAX, ID_ARGMAX_MASKED, ID_CLIP_NAN_GUARD, ID_DEQUANT_4BIT, ID_EMBED_GATHER_4BIT,
        ID_EMBED_LOOKUP_4BIT, ID_FUSED_MOE_ROUTER, ID_GATE_HEAD, ID_GATHER_QMV_4BIT, ID_GELU_ERF,
        ID_GEMV_LORA_A, ID_GEMV_LORA_B_ADD, ID_IMAGE_PATCHIFY_BICUBIC, ID_IMAGE_PATCHIFY_BILINEAR,
        ID_KDA_CHUNK, ID_KDA_GATING, ID_KDA_NORM_QK, ID_KDA_RECURRENT, ID_MLA_DECODE,
        ID_MLA_PREFILL, ID_MOE_COMBINE, ID_MOE_ROUTER, ID_PIXEL_UNSHUFFLE, ID_PIXEL_UNSHUFFLE_MEAN,
        ID_QMV_4BIT, ID_REPETITION_PENALTY, ID_RMSNORM, ID_RMSNORM_GATED, ID_RMSNORM_QMV,
        ID_ROPE_INTERLEAVED, ID_SCATTER_ROWS, ID_SHORT_CONV1D_DECODE, ID_SHORT_CONV1D_PREFILL,
        ID_SILU, ID_SORT_BY_EXPERT, ID_STFT_MEL, ID_SWIGLU, ID_SWIGLU_DOWN_PROJ, ID_UNSORT,
    };

    let Some((_ctx, reg)) = setup_env() else {
        return;
    };
    assert_eq!(reg.silu.id(), ID_SILU);
    assert_eq!(reg.gelu_erf.id(), ID_GELU_ERF);
    assert_eq!(reg.clip_nan_guard.id(), ID_CLIP_NAN_GUARD);
    assert_eq!(reg.swiglu.id(), ID_SWIGLU);
    assert_eq!(reg.rmsnorm.id(), ID_RMSNORM);
    assert_eq!(reg.rmsnorm_gated.id(), ID_RMSNORM_GATED);
    assert_eq!(reg.qmv_4bit.id(), ID_QMV_4BIT);
    assert_eq!(reg.gather_qmv_4bit.id(), ID_GATHER_QMV_4BIT);
    assert_eq!(reg.dequant_4bit.id(), ID_DEQUANT_4BIT);
    assert_eq!(reg.embed_lookup_4bit.id(), ID_EMBED_LOOKUP_4BIT);
    assert_eq!(reg.embed_gather_4bit.id(), ID_EMBED_GATHER_4BIT);
    assert_eq!(reg.rmsnorm_qmv.id(), ID_RMSNORM_QMV);
    assert_eq!(reg.swiglu_down_proj.id(), ID_SWIGLU_DOWN_PROJ);
    assert_eq!(reg.gemv_lora_a.id(), ID_GEMV_LORA_A);
    assert_eq!(reg.gemv_lora_b_add.id(), ID_GEMV_LORA_B_ADD);
    assert_eq!(reg.moe_router.id(), ID_MOE_ROUTER);
    assert_eq!(reg.fused_moe_router.id(), ID_FUSED_MOE_ROUTER);
    assert_eq!(reg.sort_by_expert.id(), ID_SORT_BY_EXPERT);
    assert_eq!(reg.unsort.id(), ID_UNSORT);
    assert_eq!(reg.moe_combine.id(), ID_MOE_COMBINE);
    assert_eq!(reg.rope_interleaved.id(), ID_ROPE_INTERLEAVED);
    assert_eq!(reg.kda_recurrent.id(), ID_KDA_RECURRENT);
    assert_eq!(reg.kda_chunk.id(), ID_KDA_CHUNK);
    assert_eq!(reg.mla_decode.id(), ID_MLA_DECODE);
    assert_eq!(reg.mla_prefill.id(), ID_MLA_PREFILL);
    assert_eq!(reg.short_conv1d_decode.id(), ID_SHORT_CONV1D_DECODE);
    assert_eq!(reg.short_conv1d_prefill.id(), ID_SHORT_CONV1D_PREFILL);
    assert_eq!(reg.argmax.id(), ID_ARGMAX);
    assert_eq!(reg.argmax_masked.id(), ID_ARGMAX_MASKED);
    assert_eq!(reg.repetition_penalty.id(), ID_REPETITION_PENALTY);
    assert_eq!(reg.gate_head.id(), ID_GATE_HEAD);
    assert_eq!(reg.kda_norm_qk.id(), ID_KDA_NORM_QK);
    assert_eq!(reg.kda_gating.id(), ID_KDA_GATING);
    assert_eq!(reg.image_patchify_bicubic.id(), ID_IMAGE_PATCHIFY_BICUBIC);
    assert_eq!(reg.image_patchify_bilinear.id(), ID_IMAGE_PATCHIFY_BILINEAR);
    assert_eq!(reg.pixel_unshuffle.id(), ID_PIXEL_UNSHUFFLE);
    assert_eq!(reg.pixel_unshuffle_mean.id(), ID_PIXEL_UNSHUFFLE_MEAN);
    assert_eq!(reg.scatter_rows.id(), ID_SCATTER_ROWS);
    assert_eq!(reg.stft_mel.id(), ID_STFT_MEL);
}
