//! `WHT-KV4` indirect-position decode replay helpers (`Track L197.D`) across both Vulkan
//! `SecondaryCommandList` and native `wgpu` `WgpuReplayPlan`.

use flm_common::Result;
use flm_ops::kernels::{
    kv_precision::{KvPackMode, PackKvIndirectParams},
    wht_kv::{
        GQA_WHT_MAX_HEAD_DIM, GqaWhtKv4Params, GqaWhtKv4Spec, ID_GQA_DECODE_WHT_KV4,
        ID_MLA_DECODE_WHT_KV4, ID_WHT_KV_PACK, MlaWhtKv4Params, MlaWhtKv4Spec,
        WHT_ATTN_FLAG_USE_Q4_KVB, WhtKvPackParams, WhtKvPackSpec,
        get_or_compile_gqa_wht_kv4_kernel, get_or_compile_mla_wht_kv4_kernel,
        get_or_compile_wht_kv_pack_kernel, select_gpu_wht_block,
    },
};

use super::{
    indirect::{ExpandedEmitEnv, ExpandedKernelKey, IndirectMatch},
    kernels::{TracedBinding, TracedDispatch, U32_BYTES},
};

const WHT_PACK_BASE_BINDING_COUNT: usize = 2;
const GQA_WHT_DENSE_BINDING_COUNT: usize = 5;
const MLA_WHT_F32_BINDING_COUNT: usize = 5;
const MLA_WHT_Q4_BINDING_COUNT: usize = 6;

/// Capture-time metadata for a `KvPrecision::WhtKv4` MLA layer's split `WHT-KV4` + `Bf16` RoPE buffer.
#[derive(Debug, Clone, Copy)]
pub(super) struct MlaKvBufMeta {
    pub(super) kv_lora_rank: u32,
    pub(super) qk_rope_dim: u32,
    pub(super) wht_block: u32,
    pub(super) latent_words: u32,
    pub(super) rope_words: u32,
    pub(super) stored_token_words: u32,
    pub(super) cap_tokens: u32,
}

/// Attempts to rewrite a `WHT-KV4` pack or decode attention dispatch into its indirect variant.
pub(super) fn try_emit_wht_kv4_indirect(
    env: &mut ExpandedEmitEnv<'_>,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    let name = d.kernel_name;
    if name == ID_WHT_KV_PACK.as_str() {
        return emit_wht_kv_pack_indirect(env, d);
    }
    if name == ID_GQA_DECODE_WHT_KV4.as_str() {
        return emit_gqa_wht_kv4_attn_indirect(env, d);
    }
    if name == ID_MLA_DECODE_WHT_KV4.as_str() {
        return emit_mla_wht_kv4_attn_indirect(env, d);
    }
    Ok(IndirectMatch::Unhandled)
}

/// Rewrites an `ID_PACK_KV_BF16` dispatch writing MLA `WHT-KV4`'s decoupled `k_rope` slice.
pub(super) fn try_emit_mla_rope_pack_indirect(
    env: &mut ExpandedEmitEnv<'_>,
    b0: TracedBinding,
    b1: TracedBinding,
    num_elements: u32,
    out_word_offset: u32,
    wpt: u32,
) -> Result<IndirectMatch> {
    let Some(meta) = env.ctx.mla_kv_bufs.get(&b1.buffer_handle).copied() else {
        return Ok(IndirectMatch::Bailout);
    };
    if b1.offset_bytes != 0
        || num_elements != meta.qk_rope_dim
        || wpt != meta.rope_words
        || (meta.cap_tokens > 0 && env.ctx.cap_pos_u32 >= meta.cap_tokens)
    {
        return Ok(IndirectMatch::Bailout);
    }
    let expected = env
        .ctx
        .cap_pos_u32
        .saturating_mul(meta.stored_token_words)
        .saturating_add(meta.latent_words);
    if expected != out_word_offset {
        return Ok(IndirectMatch::Bailout);
    }
    let push = PackKvIndirectParams {
        num_elements,
        base_word_offset: meta.latent_words,
        cap_tokens: 0,
        words_per_token: meta.stored_token_words,
    };
    let rbs = [b0, b1, env.step_b];
    let k = env
        .ctx
        .get_or_compile(env.gpu, ExpandedKernelKey::PackKvIndirect(KvPackMode::Bf16))?;
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&push))?;
    Ok(IndirectMatch::Recorded)
}

fn emit_wht_kv_pack_indirect(
    env: &mut ExpandedEmitEnv<'_>,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    if d.push_constants.len() != size_of::<WhtKvPackParams>() {
        return Ok(IndirectMatch::Bailout);
    }
    let traced: WhtKvPackParams = bytemuck::pod_read_unaligned(d.push_constants);
    if traced.num_tokens != 1
        || traced.row_dim == 0
        || traced.kv4_words_per_token == 0
        || env.grid.x == 0
        || env.grid.y != 1
        || env.grid.z != 1
    {
        return Ok(IndirectMatch::Bailout);
    }
    let use_dc_mean = traced.dc_mean_dim > 0;
    let emit_sketch = traced.sketch_words_per_token > 0;
    if emit_sketch {
        return Ok(IndirectMatch::Bailout);
    }
    let expected_bindings = WHT_PACK_BASE_BINDING_COUNT + usize::from(use_dc_mean);
    let Some(b1) = d.bindings.get(1).copied() else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != expected_bindings {
        return Ok(IndirectMatch::Bailout);
    }

    let (wht_block, base_word_offset, cap_tokens) = if let Some(meta) =
        env.ctx.gqa_kv_bufs.get(&b1.buffer_handle).copied()
    {
        let wht_block = match select_gpu_wht_block(meta.head_dim as usize) {
            Ok(block) => block,
            Err(err) => {
                tracing::debug!(
                    error = %err,
                    head_dim = meta.head_dim,
                    "wht_kv_pack replay bailout: invalid GQA head_dim"
                );
                return Ok(IndirectMatch::Bailout);
            }
        };
        if traced.row_dim != env.grid.x.saturating_mul(wht_block) {
            return Ok(IndirectMatch::Bailout);
        }
        let word_bytes = U32_BYTES as u64;
        let (is_split, tensor_words_u64) = if b1.size_bytes.saturating_mul(2) == meta.total_bytes {
            (true, b1.size_bytes.div_euclid(word_bytes))
        } else if b1.size_bytes == meta.total_bytes && b1.offset_bytes == 0 {
            (false, b1.size_bytes.div_euclid(word_bytes * 2))
        } else {
            return Ok(IndirectMatch::Bailout);
        };
        let tensor_words = match u32::try_from(tensor_words_u64) {
            Ok(w) => w,
            Err(err) => {
                tracing::debug!(error = %err, "wht_kv_pack replay bailout: tensor_words overflow");
                return Ok(IndirectMatch::Bailout);
            }
        };
        let cap_tokens = if meta.cap_tokens > 0 {
            meta.cap_tokens
        } else {
            tensor_words.div_euclid(traced.kv4_words_per_token)
        };
        if cap_tokens == 0 || cap_tokens.saturating_mul(traced.kv4_words_per_token) > tensor_words {
            return Ok(IndirectMatch::Bailout);
        }
        let base_word_offset = if !is_split && traced.kv4_base_word_offset >= tensor_words {
            tensor_words
        } else {
            0
        };
        let slot = env.ctx.cap_pos_u32 % cap_tokens;
        let expected =
            base_word_offset.saturating_add(slot.saturating_mul(traced.kv4_words_per_token));
        if expected != traced.kv4_base_word_offset {
            return Ok(IndirectMatch::Bailout);
        }
        (wht_block, base_word_offset, cap_tokens)
    } else if let Some(meta) = env.ctx.mla_kv_bufs.get(&b1.buffer_handle).copied() {
        if b1.offset_bytes != 0
            || traced.row_dim != meta.kv_lora_rank
            || traced.kv4_words_per_token != meta.stored_token_words
            || traced.row_dim != env.grid.x.saturating_mul(meta.wht_block)
            || (meta.cap_tokens > 0 && env.ctx.cap_pos_u32 >= meta.cap_tokens)
        {
            return Ok(IndirectMatch::Bailout);
        }
        let slot = if meta.cap_tokens > 0 {
            env.ctx.cap_pos_u32 % meta.cap_tokens
        } else {
            env.ctx.cap_pos_u32
        };
        let expected = slot.saturating_mul(traced.kv4_words_per_token);
        if expected != traced.kv4_base_word_offset {
            return Ok(IndirectMatch::Bailout);
        }
        (meta.wht_block, 0, meta.cap_tokens)
    } else {
        return Ok(IndirectMatch::Bailout);
    };

    let mut push = traced;
    push.kv4_base_word_offset = base_word_offset;
    push.cap_tokens = cap_tokens;
    let mut rbs: Vec<TracedBinding> = Vec::with_capacity(d.bindings.len() + 1);
    rbs.extend_from_slice(d.bindings);
    rbs.push(env.step_b);
    let k = get_or_compile_wht_kv_pack_kernel(
        &env.gpu.kernels.device,
        WhtKvPackSpec {
            wht_block,
            use_dc_mean,
            emit_sketch: false,
            indirect_pos: true,
        },
    )?;
    env.ctx.retain_kernel(&k);
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&push))?;
    Ok(IndirectMatch::Recorded)
}

fn emit_gqa_wht_kv4_attn_indirect(
    env: &mut ExpandedEmitEnv<'_>,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    if d.bindings.len() != GQA_WHT_DENSE_BINDING_COUNT
        || d.push_constants.len() != size_of::<GqaWhtKv4Params>()
    {
        return Ok(IndirectMatch::Bailout);
    }
    let [_, b1, b2, _, _] = d.bindings else {
        return Ok(IndirectMatch::Bailout);
    };
    if b1.buffer_handle != b2.buffer_handle {
        return Ok(IndirectMatch::Bailout);
    }
    let Some(meta) = env.ctx.gqa_kv_bufs.get(&b1.buffer_handle).copied() else {
        return Ok(IndirectMatch::Bailout);
    };
    let mut params: GqaWhtKv4Params = bytemuck::pod_read_unaligned(d.push_constants);
    let head_dim = params.head_dim as usize;
    if head_dim > GQA_WHT_MAX_HEAD_DIM
        || params.page_tokens != 0
        || params.num_selected_pages != 0
        || params.num_far_pages != 0
    {
        return Ok(IndirectMatch::Bailout);
    }
    let wht_block = match select_gpu_wht_block(head_dim) {
        Ok(block) => block,
        Err(err) => {
            tracing::debug!(error = %err, head_dim, "gqa_decode_wht_kv4 replay bailout");
            return Ok(IndirectMatch::Bailout);
        }
    };
    params.cap_tokens = meta.cap_tokens;
    let mut rbs: Vec<TracedBinding> = Vec::with_capacity(d.bindings.len() + 1);
    rbs.extend_from_slice(d.bindings);
    rbs.push(env.step_b);
    let k = get_or_compile_gqa_wht_kv4_kernel(
        &env.gpu.kernels.device,
        GqaWhtKv4Spec {
            wht_block,
            sparse_paged: false,
            use_centroids: false,
            indirect_pos: true,
        },
    )?;
    env.ctx.retain_kernel(&k);
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&params))?;
    Ok(IndirectMatch::Recorded)
}

fn emit_mla_wht_kv4_attn_indirect(
    env: &mut ExpandedEmitEnv<'_>,
    d: &TracedDispatch<'_>,
) -> Result<IndirectMatch> {
    if d.push_constants.len() != size_of::<MlaWhtKv4Params>() {
        return Ok(IndirectMatch::Bailout);
    }
    let mut params: MlaWhtKv4Params = bytemuck::pod_read_unaligned(d.push_constants);
    if params.page_tokens != 0 || params.num_selected_pages != 0 {
        return Ok(IndirectMatch::Bailout);
    }
    let use_q4_kvb = (params.flags & WHT_ATTN_FLAG_USE_Q4_KVB) != 0;
    let expected_bindings = if use_q4_kvb {
        MLA_WHT_Q4_BINDING_COUNT
    } else {
        MLA_WHT_F32_BINDING_COUNT
    };
    let Some(b1) = d.bindings.get(1).copied() else {
        return Ok(IndirectMatch::Bailout);
    };
    if d.bindings.len() != expected_bindings {
        return Ok(IndirectMatch::Bailout);
    }
    let Some(meta) = env.ctx.mla_kv_bufs.get(&b1.buffer_handle).copied() else {
        return Ok(IndirectMatch::Bailout);
    };
    params.cap_tokens = meta.cap_tokens;
    let mut rbs: Vec<TracedBinding> = Vec::with_capacity(d.bindings.len() + 1);
    rbs.extend_from_slice(d.bindings);
    rbs.push(env.step_b);
    let k = get_or_compile_mla_wht_kv4_kernel(
        &env.gpu.kernels.device,
        MlaWhtKv4Spec {
            kv_lora_rank: meta.kv_lora_rank,
            qk_rope_dim: meta.qk_rope_dim,
            wht_block: meta.wht_block,
            sparse_paged: false,
            use_q4_kvb,
            indirect_pos: true,
        },
    )?;
    env.ctx.retain_kernel(&k);
    env.sink
        .dispatch(&k, env.grid, &rbs, bytemuck::bytes_of(&params))?;
    Ok(IndirectMatch::Recorded)
}
