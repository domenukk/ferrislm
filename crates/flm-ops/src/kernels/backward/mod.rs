//! Wave 1 (`L74.C.3`) and Wave 2 (`L74.C.4`) backward kernels with dual WGSL GPU and CPU reference implementations (`docs/design/training_and_quant.md` §4.3).

pub mod wave1;
pub mod wave1_gate_optim;
pub mod wave1_rope;
pub mod wave2;
pub mod wave2_recurrent_moe;

pub use wave1::{
    AdamWStepHyperParams, BACKWARD_WAVE1_WORKGROUP_SIZE, ChunkedCrossEntropySpec,
    FusedKdaGateBackwardGrads, FusedKdaGateBackwardInputs, GqaQGateBackwardGrads,
    GqaQGateBackwardInputs, ID_ACTIVATION_BACKWARD, ID_ADAMW_AND_NORM, ID_FUSED_KDA_GATE_BACKWARD,
    ID_NORM_BACKWARD, ID_NORM_WEIGHT_GRAD, ID_QMM_TRANSPOSED_4BIT, ID_ROPE_BACKWARD,
    LoraBackwardGrads, LoraBackwardSpec, RmsNormGatedBackwardGrads, RmsNormGatedBackwardInputs,
    RopeBackwardSpec, TRANSPOSED_QMV_TILE_SIZE, TransposedQmm4BitSpec, Wave1BackwardParams,
    adamw_step_cpu, adamw_step_gpu, chunked_cross_entropy_backward_cpu,
    chunked_cross_entropy_backward_gpu, compile_wave1_kernel, fused_kda_gate_backward_cpu,
    fused_kda_gate_backward_gpu, fused_kda_gate_forward_cpu, gelu_backward_cpu, gelu_backward_gpu,
    gelu_tanh_forward_cpu, global_norm_cpu, global_norm_gpu, gqa_q_gate_backward_cpu,
    gqa_q_gate_backward_gpu, gqa_q_gate_forward_cpu, l2norm_backward_cpu, l2norm_backward_gpu,
    l2norm_forward_cpu, lora_backward_cpu, lora_backward_gpu, lora_forward_cpu, mrope_backward_cpu,
    mrope_backward_gpu, qmm_transposed_4bit_cpu, qmm_transposed_4bit_gpu, qmv_transposed_4bit_cpu,
    qmv_transposed_4bit_gpu, rmsnorm_backward_cpu, rmsnorm_backward_gpu,
    rmsnorm_gated_backward_cpu, rmsnorm_gated_backward_gpu, rope_backward_cpu, rope_backward_gpu,
    silu_backward_cpu, silu_backward_gpu, swiglu_backward_cpu, swiglu_backward_gpu,
};
pub use wave2::{
    BACKWARD_WAVE2_WORKGROUP_SIZE, GqaBackwardGrads, GqaBackwardSpec, ID_GQA_BACKWARD_KV,
    ID_GQA_BACKWARD_Q, ID_KDA_CHUNK_BACKWARD_REDUCE, ID_KDA_CHUNK_BACKWARD_ROW, ID_MLA_BACKWARD_KV,
    ID_MLA_BACKWARD_Q, ID_ROUTER_TOPK_BACKWARD, ID_SHORT_CONV1D_BACKWARD, KdaChunkBackwardGrads,
    KdaChunkBackwardInputs, KdaChunkBackwardSpec, MlaBackwardGrads, MlaBackwardMemoryReport,
    MlaBackwardSpec, RouterTopkBackwardSpec, RouterTopkMode, ShortConv1dBackwardGrads,
    ShortConv1dBackwardSpec, Wave2BackwardParams, attention_gqa_backward_cpu,
    attention_gqa_backward_gpu, attention_gqa_forward_causal_cpu, attention_mla_backward_cpu,
    attention_mla_backward_gpu, attention_mla_latent_forward_cpu, compile_wave2_kernel,
    kda_chunk_backward_cpu, kda_chunk_backward_gpu, router_topk_backward_cpu,
    router_topk_backward_gpu, router_topk_forward_cpu, short_conv1d_backward_cpu,
    short_conv1d_backward_gpu, short_conv1d_with_bias_forward_cpu,
};
