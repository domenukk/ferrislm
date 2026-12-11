//! Portable Vulkan / `wgpu` / WebGPU compute kernels for `inkling2_loop` looped zero-`RoPE` `MoE`
//! inference (`Track L200`).
//!
//! All shader entry points expose dense `0..N-1` bindings (`<= 8` storage buffers per stage) and
//! `64` / `128`-thread workgroups compatible with RDNA2 (`SG32`), Mali-G710 (`SG16`), Lavapipe,
//! Apple Metal, and `wasm32` WebGPU (`Checked` bounds).

#![forbid(unsafe_code)]

mod compile;
mod record;

use bytemuck::{Pod, Zeroable};
pub use compile::{
    InklingArgmaxKernels, InklingKernelSet, compile_inkling_nope_attn_wht_kv4,
    device_supports_inkling_subgroups,
};
use flm_common::{Error, Result};
use flm_quant::strata::{BLOCK_NVFP4_BYTES, BLOCK_NVFP4_ELEMS};
use gpu_compute::{kernel::KernelId, layout::ShaderType};
pub use record::{
    InklingCtrlApplyBindings, InklingMoeNvfp4Bindings, InklingMoeNvfp4Dims,
    InklingNopeAttnF32Bindings, InklingNopeAttnWhtBindings, InklingSconvBindings,
    record_inkling_argmax_f32, record_inkling_ctrl_apply, record_inkling_f32_gemv,
    record_inkling_kv_append_f32, record_inkling_logit_softcap, record_inkling_mix_states,
    record_inkling_moe_combine, record_inkling_moe_nvfp4, record_inkling_nope_attn_f32,
    record_inkling_nope_attn_wht_kv4, record_inkling_qk_clip_scale, record_inkling_rmsnorm_rows,
    record_inkling_router_sigmoid_topk, record_inkling_sconv_step, record_inkling_sigmoid_gate_mul,
    record_inkling_situ_act, record_inkling_wht_kv_pack,
};

/// Default portable workgroup size across Inkling compute kernels (`64`).
pub const INKLING_WORKGROUP_SIZE: u32 = 64;
/// Multi-row output count per workgroup for `inkling_moe_nvfp4_kernel` (`4`).
/// Keeps `4,608` concurrent workgroups in flight per layer on discrete GPUs to saturate `PCIe` GTT.
pub const INKLING_MOE_NVFP4_ROWS_PER_WG: u32 = 4;
/// Multi-row output count per workgroup for `inkling_f32_gemv_kernel` (`4`).
pub const INKLING_F32_GEMV_ROWS_PER_WG: u32 = 4;
/// Maximum stacked states supported by `inkling_mix_states_kernel` (`64`).
pub const INKLING_MAX_MIX_STATES: usize = 64;
/// Maximum routed experts supported by `inkling_router_sigmoid_topk_kernel` (`512`).
pub const INKLING_MAX_ROUTER_EXPERTS: usize = 512;
/// Maximum `head_dim` supported by `inkling_nope_attn_f32_kernel` (`256`).
pub const INKLING_MAX_HEAD_DIM: usize = 256;
/// Maximum `d_rel` supported by `inkling_nope_attn_f32_kernel` (`64`).
pub const INKLING_MAX_D_REL: usize = 64;
/// Workgroup size for two-stage / single-stage GPU argmax (`256`).
pub const INKLING_ARGMAX_WORKGROUP_SIZE: u32 = 256;
/// Number of stage-1 reduction chunks for two-stage GPU argmax (`256`).
pub const INKLING_ARGMAX_STAGE1_CHUNKS: usize = 256;
/// Minimum hardware subgroup width required to enable subgroup reductions (`16`).
pub const INKLING_MIN_SUBGROUP_SIZE: u32 = 16;

/// Bytes per `u32` word (`4`).
pub(crate) const BYTES_PER_U32: usize = 4;
/// Bytes per `f32` scalar (`4`).
pub(crate) const BYTES_PER_F32: usize = 4;
/// Maximum grid extent along X (`65535`).
pub(crate) const MAX_GRID_DIM_X: u32 = 65_535;

/// Kernel identifier for `inkling_moe_nvfp4` (`IS_SITU_DOWN = false`).
pub const ID_INKLING_MOE_NVFP4: KernelId = KernelId::new("inkling_moe_nvfp4");
/// Kernel identifier for `inkling_moe_nvfp4` (`IS_SITU_DOWN = true`).
pub const ID_INKLING_MOE_NVFP4_SITU_DOWN: KernelId = KernelId::new("inkling_moe_nvfp4_situ_down");
/// Kernel identifier for `inkling_f32_gemv_kernel`.
pub const ID_INKLING_F32_GEMV: KernelId = KernelId::new("inkling_f32_gemv");
/// Kernel identifier for `inkling_rmsnorm_rows_kernel`.
pub const ID_INKLING_RMSNORM_ROWS: KernelId = KernelId::new("inkling_rmsnorm_rows");
/// Kernel identifier for `inkling_mix_states_kernel`.
pub const ID_INKLING_MIX_STATES: KernelId = KernelId::new("inkling_mix_states");
/// Kernel identifier for `inkling_ctrl_apply_kernel`.
pub const ID_INKLING_CTRL_APPLY: KernelId = KernelId::new("inkling_ctrl_apply");
/// Kernel identifier for `inkling_sconv_step_kernel`.
pub const ID_INKLING_SCONV_STEP: KernelId = KernelId::new("inkling_sconv_step");
/// Kernel identifier for `inkling_qk_clip_scale_kernel`.
pub const ID_INKLING_QK_CLIP_SCALE: KernelId = KernelId::new("inkling_qk_clip_scale");
/// Kernel identifier for `inkling_router_sigmoid_topk_kernel`.
pub const ID_INKLING_ROUTER_SIGMOID_TOPK: KernelId = KernelId::new("inkling_router_sigmoid_topk");
/// Kernel identifier for `inkling_situ_act_kernel`.
pub const ID_INKLING_SITU_ACT: KernelId = KernelId::new("inkling_situ_act");
/// Kernel identifier for `inkling_moe_combine_kernel`.
pub const ID_INKLING_MOE_COMBINE: KernelId = KernelId::new("inkling_moe_combine");
/// Kernel identifier for `inkling_sigmoid_gate_mul_kernel`.
pub const ID_INKLING_SIGMOID_GATE_MUL: KernelId = KernelId::new("inkling_sigmoid_gate_mul");
/// Kernel identifier for `inkling_logit_softcap_kernel`.
pub const ID_INKLING_LOGIT_SOFTCAP: KernelId = KernelId::new("inkling_logit_softcap");
/// Kernel identifier for `inkling_kv_append_f32_kernel`.
pub const ID_INKLING_KV_APPEND_F32: KernelId = KernelId::new("inkling_kv_append_f32");
/// Kernel identifier for `inkling_nope_attn_f32_kernel`.
pub const ID_INKLING_NOPE_ATTN_F32: KernelId = KernelId::new("inkling_nope_attn_f32");
/// Kernel identifier for `inkling_nope_attn_wht_kv4_kernel`.
pub const ID_INKLING_NOPE_ATTN_WHT_KV4: KernelId = KernelId::new("inkling_nope_attn_wht_kv4");

/// WGSL entry points.
pub const INKLING_MOE_NVFP4_ENTRY: &str = "inkling_moe_nvfp4_kernel";
/// Entry point for `inkling_f32_gemv`.
pub const INKLING_F32_GEMV_ENTRY: &str = "inkling_f32_gemv_kernel";
/// Entry point for `inkling_rmsnorm_rows`.
pub const INKLING_RMSNORM_ROWS_ENTRY: &str = "inkling_rmsnorm_rows_kernel";
/// Entry point for `inkling_mix_states`.
pub const INKLING_MIX_STATES_ENTRY: &str = "inkling_mix_states_kernel";
/// Entry point for `inkling_ctrl_apply`.
pub const INKLING_CTRL_APPLY_ENTRY: &str = "inkling_ctrl_apply_kernel";
/// Entry point for `inkling_sconv_step`.
pub const INKLING_SCONV_STEP_ENTRY: &str = "inkling_sconv_step_kernel";
/// Entry point for `inkling_qk_clip_scale`.
pub const INKLING_QK_CLIP_SCALE_ENTRY: &str = "inkling_qk_clip_scale_kernel";
/// Entry point for `inkling_router_sigmoid_topk`.
pub const INKLING_ROUTER_SIGMOID_TOPK_ENTRY: &str = "inkling_router_sigmoid_topk_kernel";
/// Entry point for `inkling_situ_act`.
pub const INKLING_SITU_ACT_ENTRY: &str = "inkling_situ_act_kernel";
/// Entry point for `inkling_moe_combine`.
pub const INKLING_MOE_COMBINE_ENTRY: &str = "inkling_moe_combine_kernel";
/// Entry point for `inkling_sigmoid_gate_mul`.
pub const INKLING_SIGMOID_GATE_MUL_ENTRY: &str = "inkling_sigmoid_gate_mul_kernel";
/// Entry point for `inkling_logit_softcap`.
pub const INKLING_LOGIT_SOFTCAP_ENTRY: &str = "inkling_logit_softcap_kernel";
/// Entry point for `inkling_kv_append_f32`.
pub const INKLING_KV_APPEND_F32_ENTRY: &str = "inkling_kv_append_f32_kernel";
/// Entry point for `inkling_nope_attn_f32`.
pub const INKLING_NOPE_ATTN_F32_ENTRY: &str = "inkling_nope_attn_f32_kernel";
/// Entry point for `inkling_nope_attn_wht_kv4`.
pub const INKLING_NOPE_ATTN_WHT_KV4_ENTRY: &str = "inkling_nope_attn_wht_kv4_kernel";

/// 48-byte (`3 x 16 B`) push constants for `inkling_moe_nvfp4.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct InklingMoeNvfp4Params {
    /// Output rows per expert (`N`).
    pub out_features: u32,
    /// Input columns per expert (`K`, positive multiple of `64`).
    pub in_features: u32,
    /// Active routed slots (`top_k`).
    pub top_k: u32,
    /// Logical expert count across all banks.
    pub num_experts: u32,
    /// Word stride (`u32`) between consecutive experts inside a bank.
    pub expert_stride_words: u32,
    /// Starting global expert index for windowed bank dispatches (`0` if unbanked).
    pub bank_base: u32,
    /// Number of experts stored in this bank (`0` if unbanked single buffer).
    pub bank_count: u32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// `SiTU` gate softcap (`<= 0` disables; ignored when `IS_SITU_DOWN = false`).
    pub gate_softcap: f32,
    /// `SiTU` up softcap (`<= 0` disables; ignored when `IS_SITU_DOWN = false`).
    pub up_softcap: f32,
    /// Alignment padding (`0.0`).
    pub pad1: f32,
    /// Alignment padding (`0.0`).
    pub pad2: f32,
}

/// 32-byte (`2 x 16 B`) push constants for `inkling_loop_ops.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct InklingOpParams {
    /// Primary unsigned parameter (`out_features`, `n_rows`, `n_queries`, `channels`, etc.).
    pub u0: u32,
    /// Secondary unsigned parameter.
    pub u1: u32,
    /// Tertiary unsigned parameter.
    pub u2: u32,
    /// Fourth unsigned parameter.
    pub u3: u32,
    /// Fifth unsigned parameter.
    pub u4: u32,
    /// Primary floating-point parameter (`scale`, `eps`, `inv_sqrt_h`, `threshold`, `cap`).
    pub f0: f32,
    /// Secondary floating-point parameter (`tau`, `up_softcap`).
    pub f1: f32,
    /// Reserved floating-point padding (`0.0`).
    pub f2: f32,
}

/// 48-byte (`3 x 16 B`) push constants for `inkling_nope_attn.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct InklingNopeAttnParams {
    /// Query head count.
    pub q_heads: u32,
    /// Key/value head count.
    pub kv_heads: u32,
    /// Per-head dimension (`<= 256`).
    pub head_dim: u32,
    /// Relative bias feature width (`<= 64`).
    pub d_rel: u32,
    /// Active relative bias extent (distances `>= rel_extent` contribute `0`).
    pub rel_extent: u32,
    /// Current causal token position (inclusive upper bound).
    pub query_pos: u32,
    /// Lowest causal token position to attend (`0` for global, `saturating_sub` for SWA).
    pub start_pos: u32,
    /// Ring capacity in tokens (`> 0`).
    pub kv_capacity: u32,
    /// Base `f32` element offset into `k_cache` / `v_cache` for this logical layer.
    pub kv_base_elems: u32,
    /// Softmax query-key scale (`1 / sqrt(head_dim)`).
    pub inv_sqrt_d: f32,
    /// Alignment padding (`0`).
    pub pad0: u32,
    /// Alignment padding (`0`).
    pub pad1: u32,
}

/// 48-byte (`3 x 16 B`) push constants for `inkling_nope_attn_wht_kv4.tmpl.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, ShaderType)]
pub struct InklingNopeAttnWhtParams {
    /// Query head count.
    pub q_heads: u32,
    /// Key/value head count.
    pub kv_heads: u32,
    /// Per-head dimension (must equal `WHT_BLOCK`, `64` or `128`).
    pub head_dim: u32,
    /// Relative bias feature width (`<= head_dim`).
    pub d_rel: u32,
    /// Active relative bias extent (distances `>= rel_extent` contribute `0`).
    pub rel_extent: u32,
    /// Current causal token position (inclusive upper bound).
    pub query_pos: u32,
    /// Lowest causal token position to attend.
    pub start_pos: u32,
    /// Ring capacity in tokens (`> 0`).
    pub kv_capacity: u32,
    /// Base `u32` word offset into `k_kv4_words` / `v_kv4_words` for this logical layer.
    pub kv_base_words: u32,
    /// Packed `WHT-KV4` `u32` words per KV head (`9` per 64-element superblock).
    pub words_per_head: u32,
    /// Non-zero to fold per-KV-head key DC mean into token logits.
    pub use_dc_mean: u32,
    /// Softmax query-key scale (`1 / sqrt(head_dim)`).
    pub inv_sqrt_d: f32,
}

/// Push constants for `argmax_stage1_kernel` (`8` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct InklingArgmaxStage1Params {
    /// Vocabulary length in elements.
    pub size: u32,
    /// Elements reduced per stage-1 workgroup.
    pub chunk_size: u32,
}

/// Push constants for `argmax_stage2_kernel` (`RING_OUTPUT = false`, `4` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable, ShaderType)]
pub struct InklingArgmaxStage2Params {
    /// Active stage-1 workgroup count (`<= 256`).
    pub count: u32,
}

/// Computes the exact `u32` word count of one `NVFP4` matrix `(out_features, in_features)`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `in_features == 0`, is not a multiple of `64`, or overflows.
pub fn nvfp4_expert_words(out_features: usize, in_features: usize) -> Result<usize> {
    if out_features == 0 || in_features == 0 || !in_features.is_multiple_of(BLOCK_NVFP4_ELEMS) {
        return Err(Error::InvalidShape(format!(
            "invalid NVFP4 shape ({out_features}, {in_features}): in_features must be non-zero multiple of {BLOCK_NVFP4_ELEMS}"
        )));
    }
    let words_per_block = BLOCK_NVFP4_BYTES.div_euclid(BYTES_PER_U32);
    let blocks_per_row = in_features.div_euclid(BLOCK_NVFP4_ELEMS);
    out_features
        .checked_mul(blocks_per_row)
        .and_then(|b| b.checked_mul(words_per_block))
        .ok_or_else(|| Error::InvalidShape("NVFP4 expert word count overflows usize".to_owned()))
}
