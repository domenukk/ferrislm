//! Host and GPU split-precision `WHT-KV4` (latent) + `Bf16` (RoPE) helpers for MLA (`Track L197`).

#![forbid(unsafe_code)]

use flm_common::{Error, KvPrecision, Result};
use flm_ops::kernels::wht_kv::{
    MlaWhtKv4Params, MlaWhtKv4Spec, WHT_ATTN_FLAG_USE_Q4_KVB, WhtKvPackParams, WhtKvPackSpec,
    get_or_compile_mla_wht_kv4_kernel, get_or_compile_wht_kv_pack_kernel, select_gpu_wht_block,
};
use gpu_compute::{Binding, BindingSlice, CommandStream, Dispatch};

use super::layout::MlaTokenDims;
use crate::modules::{
    ComputeResultExt,
    gqa::{
        cache::GqaKvPrecision,
        record::{PACK_KV_WORKGROUP_SIZE, PackKvParams, get_or_compile_pack_kernel},
        wht_cache::cached_zero_dc_mean_buffer,
    },
};

/// Records GPU packing of one MLA token (`c_kv` via `WHT-KV4`, `k_rope` via `Bf16`) into `kv_cache`.
///
/// `kv_a` holds `[kv_lora_rank + qk_rope_head_dim]` `f32` values after `rmsnorm_inplace` and `RoPE`.
///
/// # Errors
///
/// Returns [`Error`] if dimensions are unsupported on GPU, offset alignment fails, or dispatch fails.
pub(crate) fn record_mla_wht_kv4_cache_write(
    cmd: &mut CommandStream,
    kv_a: &dyn Binding,
    kv_cache: &dyn Binding,
    dims: MlaTokenDims,
    pos: usize,
) -> Result<()> {
    let wht_block = select_gpu_wht_block(dims.latent)?;
    let (latent_words, rope_words) = dims.stored_widths(KvPrecision::WhtKv4);
    let stored_token_words = latent_words.saturating_add(rope_words);
    let token_base_word = pos
        .checked_mul(stored_token_words)
        .ok_or_else(|| Error::Config("MLA WHT-KV4 token word offset overflow".to_owned()))?;
    let token_base_u32 = u32::try_from(token_base_word)
        .map_err(|err| Error::Config(format!("MLA WHT-KV4 token word offset overflow: {err}")))?;
    let stored_words_u32 = u32::try_from(stored_token_words)
        .map_err(|err| Error::Config(format!("MLA WHT-KV4 stored_token_words overflow: {err}")))?;
    let latent_u32 = u32::try_from(dims.latent)
        .map_err(|err| Error::Config(format!("MLA WHT-KV4 kv_lora_rank overflow: {err}")))?;
    let blocks_x = latent_u32
        .checked_div(wht_block)
        .ok_or_else(|| Error::InvalidShape("MLA WHT-KV4 wht_block must be non-zero".to_owned()))?;
    let pack_spec = WhtKvPackSpec {
        wht_block,
        use_dc_mean: false,
        emit_sketch: false,
        indirect_pos: false,
    };
    let wht_pack_kernel = get_or_compile_wht_kv_pack_kernel(cmd.device(), pack_spec)?;
    let wht_params = WhtKvPackParams {
        num_tokens: 1,
        row_dim: latent_u32,
        kv4_base_word_offset: token_base_u32,
        kv4_words_per_token: stored_words_u32,
        sketch_base_word_offset: 0,
        sketch_words_per_token: 0,
        cap_tokens: 0,
        dc_mean_dim: 0,
    };
    cmd.dispatch_with(
        wht_pack_kernel.as_ref(),
        Dispatch::xy(blocks_x, 1),
        &[kv_a, kv_cache],
        bytemuck::bytes_of(&wht_params),
    )
    .compute()?;

    let rope_slice = BindingSlice::elements(kv_a, dims.latent, dims.rope).compute()?;
    let bf16_pack_kernel = get_or_compile_pack_kernel(cmd.device(), GqaKvPrecision::Bf16)?;
    let rope_dst_word = token_base_word
        .checked_add(latent_words)
        .ok_or_else(|| Error::Config("MLA WHT-KV4 rope word offset overflow".to_owned()))?;
    let rope_params = PackKvParams {
        num_elements: u32::try_from(dims.rope)
            .map_err(|err| Error::Config(format!("MLA WHT-KV4 rope_dim overflow: {err}")))?,
        out_word_offset: u32::try_from(rope_dst_word)
            .map_err(|err| Error::Config(format!("MLA WHT-KV4 rope offset overflow: {err}")))?,
    };
    let rope_words_u32 = u32::try_from(rope_words)
        .map_err(|err| Error::Config(format!("MLA WHT-KV4 rope_words overflow: {err}")))?;
    cmd.dispatch_with(
        bf16_pack_kernel.as_ref(),
        Dispatch::x(rope_words_u32.div_ceil(PACK_KV_WORKGROUP_SIZE)),
        &[&rope_slice, kv_cache],
        bytemuck::bytes_of(&rope_params),
    )
    .compute()?;

    cmd.barrier_compute().compute()
}

/// Borrowed `kv_b_proj` bindings for [`record_mla_wht_kv4_decode`].
#[derive(Clone, Copy)]
pub(crate) enum MlaWhtKvBBinding<'a> {
    /// Dense `f32` `kv_b_proj` matrix.
    F32(&'a dyn Binding),
    /// Packed group-64 affine `Q4` `kv_b_proj` weights.
    Q4 {
        /// Packed 4-bit nibbles.
        wq: &'a dyn Binding,
        /// Packed `(scale_bf16, bias_bf16)` metadata words.
        packed_sb: &'a dyn Binding,
    },
}

/// Parameters for [`record_mla_wht_kv4_decode`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaWhtDecodeConfig {
    /// Active sequence length in tokens.
    pub seq_len: u32,
    /// Query attention head count.
    pub num_heads: u32,
    /// Compressed latent dimension (`kv_lora_rank`).
    pub kv_lora_rank: usize,
    /// Decoupled rotary dimension (`qk_rope_head_dim`).
    pub qk_rope_dim: usize,
    /// Non-rotary query head dimension (`qk_nope_head_dim`).
    pub qk_nope_dim: u32,
    /// Value head dimension (`v_head_dim`).
    pub v_head_dim: u32,
    /// Attention softmax scale.
    pub scale: f32,
    /// Optional logit softcap (`<= 0.0` disables).
    pub softcap: f32,
    /// Optional sliding window length (`0` disables).
    pub sliding_window: u32,
}

/// Records an absorbed single-token `ID_MLA_DECODE_WHT_KV4` dispatch onto `cmd`.
///
/// # Errors
///
/// Returns [`Error`] if dimensions are unsupported on GPU, compilation fails, or dispatch fails.
pub(crate) fn record_mla_wht_kv4_decode_with_dsa(
    cmd: &mut CommandStream,
    q_full: &dyn Binding,
    kv_cache: &dyn Binding,
    kv_b: MlaWhtKvBBinding<'_>,
    out_attn: &dyn Binding,
    cfg: MlaWhtDecodeConfig,
    dsa_selected: Option<(&dyn Binding, u32)>,
) -> Result<()> {
    let wht_block = select_gpu_wht_block(cfg.kv_lora_rank)?;
    let kv_lora_u32 = u32::try_from(cfg.kv_lora_rank)
        .map_err(|err| Error::Config(format!("MLA WHT-KV4 kv_lora_rank overflow: {err}")))?;
    let qk_rope_u32 = u32::try_from(cfg.qk_rope_dim)
        .map_err(|err| Error::Config(format!("MLA WHT-KV4 qk_rope_dim overflow: {err}")))?;
    let use_q4_kvb = matches!(kv_b, MlaWhtKvBBinding::Q4 { .. });
    let sparse_paged = dsa_selected.is_some();
    let spec = MlaWhtKv4Spec {
        kv_lora_rank: kv_lora_u32,
        qk_rope_dim: qk_rope_u32,
        wht_block,
        sparse_paged,
        use_q4_kvb,
        indirect_pos: false,
    };
    let kernel = get_or_compile_mla_wht_kv4_kernel(cmd.device(), spec)?;
    // CpuDevice derives `kv_lora_rank` from `dc_mean.len()`, so always bind `kv_lora_rank` zeros.
    let dc_mean = cached_zero_dc_mean_buffer(cmd.device(), cfg.kv_lora_rank)?;
    let flags = if use_q4_kvb {
        WHT_ATTN_FLAG_USE_Q4_KVB
    } else {
        0
    };
    let (page_tokens, num_selected_pages) = match dsa_selected {
        Some((_, selected_count)) => (1u32, selected_count),
        None => (0u32, 0u32),
    };
    let params = MlaWhtKv4Params {
        seq_len: cfg.seq_len,
        num_heads: cfg.num_heads,
        qk_nope_dim: cfg.qk_nope_dim,
        v_head_dim: cfg.v_head_dim,
        scale: cfg.scale,
        softcap: cfg.softcap,
        sliding_window: cfg.sliding_window,
        flags,
        sink_logit: 0.0,
        cap_tokens: 0,
        anchor_tokens: 0,
        recent_window: 0,
        page_tokens,
        num_selected_pages,
        selected_pages_stride: num_selected_pages,
        pad0: 0,
    };
    let grid = Dispatch::linear(cfg.num_heads);
    match (kv_b, dsa_selected) {
        (MlaWhtKvBBinding::F32(w), None) => {
            cmd.dispatch_with(
                kernel.as_ref(),
                grid,
                &[q_full, kv_cache, dc_mean.as_ref(), w, out_attn],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        }
        (MlaWhtKvBBinding::F32(w), Some((sel_pos, _))) => {
            cmd.dispatch_with(
                kernel.as_ref(),
                grid,
                &[q_full, kv_cache, dc_mean.as_ref(), w, out_attn, sel_pos],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        }
        (MlaWhtKvBBinding::Q4 { wq, packed_sb }, None) => {
            cmd.dispatch_with(
                kernel.as_ref(),
                grid,
                &[q_full, kv_cache, dc_mean.as_ref(), wq, packed_sb, out_attn],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        }
        (MlaWhtKvBBinding::Q4 { wq, packed_sb }, Some((sel_pos, _))) => {
            cmd.dispatch_with(
                kernel.as_ref(),
                grid,
                &[
                    q_full,
                    kv_cache,
                    dc_mean.as_ref(),
                    wq,
                    packed_sb,
                    out_attn,
                    sel_pos,
                ],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        }
    }
    cmd.barrier_compute().compute()
}

/// Convenience wrapper invoked by `mla/record/mod.rs` to record an absorbed `WHT-KV4` MLA decode step
/// (dense or sparse `DSA`-indexed when `dsa_selected` is `Some`).
///
/// # Errors
///
/// Returns [`Error`] if `kv_b` bindings are missing, dimensions overflow `u32`, or dispatch fails.
pub(crate) fn record_mla_layer_wht_kv4_decode(
    mla: &super::MlaAttention,
    cmd: &mut CommandStream,
    kernels: &super::record::MlaRecordKernels<'_>,
    bindings: &super::record::MlaRecordBindings<'_>,
    num_heads: u32,
    seq_len: u32,
    dsa_selected: Option<(&dyn Binding, u32)>,
) -> Result<()> {
    let kv_b = match kernels.q4_decode {
        Some(q4) => MlaWhtKvBBinding::Q4 {
            wq: q4.kv_b_wq,
            packed_sb: q4.kv_b_packed_sb,
        },
        None => MlaWhtKvBBinding::F32(bindings.require_kv_b_weights()?),
    };
    let qk_nope_dim = u32::try_from(mla.qk_nope_head_dim)
        .map_err(|err| Error::Config(format!("MLA qk_nope_head_dim overflow: {err}")))?;
    let v_head_dim = u32::try_from(mla.v_head_dim)
        .map_err(|err| Error::Config(format!("MLA v_head_dim overflow: {err}")))?;
    record_mla_wht_kv4_decode_with_dsa(
        cmd,
        bindings.scratch.q_full,
        bindings.kv_cache,
        kv_b,
        bindings.scratch.attn_out,
        MlaWhtDecodeConfig {
            seq_len,
            num_heads,
            kv_lora_rank: mla.kv_a_layernorm.dim,
            qk_rope_dim: mla.qk_rope_head_dim,
            qk_nope_dim,
            v_head_dim,
            scale: mla.scale,
            softcap: 0.0,
            sliding_window: 0,
        },
        dsa_selected,
    )
}
