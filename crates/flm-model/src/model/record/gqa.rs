//! GQA attention recording: scratch layout, bindings and dispatch for one layer.

use gpu_compute::{Binding, TypedBuffer};

use super::{arena::ScratchArena, params::BlockIo, recorder::GraphRecorder, types::ScratchRegion};
use crate::{
    model::graph_weights::GqaWeights,
    modules::gqa::{
        GqaAttention, GqaCacheBindings, GqaNormBindings, GqaProjBindings, GqaRecordBindings,
        GqaRecordKernels, GqaRecordParams, GqaScratchBindings,
    },
};

const ERR_KV_DIM_OVERFLOW: &str = "GQA kv_dim (num_kv_heads * head_dim) overflow";
const ERR_ATTN_OUT_DIM_OVERFLOW: &str = "GQA attention output dim (num_heads * head_dim) overflow";
const ERR_KV_DIM_ZERO: &str = "GQA kv_dim is zero in record_gqa";
const ERR_KV_CACHE_TOO_SMALL: &str =
    "GQA KV cache buffer has insufficient capacity for even 1 token";

/// Per-token scratch of one GQA layer, carved from the activation arena.
struct GqaScratch {
    qkv_out: Option<TypedBuffer<u32>>,
    q: TypedBuffer<u32>,
    k: TypedBuffer<u32>,
    v: TypedBuffer<u32>,
    attn_out: TypedBuffer<u32>,
}

impl GqaScratch {
    /// Carve the query, key, value and attention-output activations for `gqa` out of `arena`.
    fn alloc(
        arena: &mut ScratchArena<'_>,
        gqa: &GqaAttention,
        weights: &GqaWeights,
    ) -> flm_common::Result<Self> {
        let kv_dim = gqa_kv_dim(gqa)?;
        let q_out = gqa.q_proj.out_features;
        let out_dim = gqa
            .num_heads
            .checked_mul(gqa.head_dim)
            .ok_or_else(|| flm_common::Error::Config(ERR_ATTN_OUT_DIM_OVERFLOW.to_owned()))?;
        let can_fuse_qkv = weights.qkv.is_some()
            && !gqa.has_active_lora()
            && weights.q_lora.is_none()
            && weights.k_lora.is_none()
            && weights.v_lora.is_none()
            && gqa.k_proj.out_features == kv_dim
            && gqa.v_proj.out_features == kv_dim
            && q_out.is_multiple_of(arena.align_words)
            && kv_dim.is_multiple_of(arena.align_words);
        if can_fuse_qkv {
            let total_qkv = q_out.saturating_add(kv_dim.saturating_mul(2));
            let qkv_buf = arena.alloc(ScratchRegion::ConcatProjOut, total_qkv)?;
            let q = crate::modules::ComputeResultExt::compute(qkv_buf.sub_view(0..q_out))?;
            let k =
                crate::modules::ComputeResultExt::compute(qkv_buf.sub_view(q_out..q_out + kv_dim))?;
            let v = crate::modules::ComputeResultExt::compute(
                qkv_buf.sub_view(q_out + kv_dim..total_qkv),
            )?;
            let attn_out = arena.alloc(ScratchRegion::GqaAttnOut, out_dim)?;
            return Ok(Self {
                qkv_out: Some(qkv_buf),
                q,
                k,
                v,
                attn_out,
            });
        }
        Ok(Self {
            qkv_out: None,
            q: arena.alloc(ScratchRegion::GqaQuery, q_out)?,
            k: arena.alloc(ScratchRegion::GqaKey, kv_dim)?,
            v: arena.alloc(ScratchRegion::GqaValue, kv_dim)?,
            attn_out: arena.alloc(ScratchRegion::GqaAttnOut, out_dim)?,
        })
    }

    fn bindings(&self) -> GqaScratchBindings<'_> {
        GqaScratchBindings {
            q: &self.q,
            k: &self.k,
            v: &self.v,
            attn_out: &self.attn_out,
        }
    }
}

/// Width of one cached key or value row.
fn gqa_kv_dim(gqa: &GqaAttention) -> flm_common::Result<usize> {
    gqa.num_kv_heads
        .checked_mul(gqa.head_dim)
        .ok_or_else(|| flm_common::Error::Config(ERR_KV_DIM_OVERFLOW.to_owned()))
}

fn build_gqa_bindings<'a>(
    scratch: &'a GqaScratch,
    weights: &'a GqaWeights,
    cache: GqaCacheBindings<'a>,
    io: &BlockIo<'a>,
    lora_scratch: Option<&'a dyn Binding>,
) -> GqaRecordBindings<'a> {
    GqaRecordBindings {
        in_x: io.in_x,
        out_y: io.out_y,
        proj: GqaProjBindings {
            q: weights.q.with_lora(weights.q_lora.as_ref()),
            k: weights.k.with_lora(weights.k_lora.as_ref()),
            v: weights.v.with_lora(weights.v_lora.as_ref()),
            o: weights.o.with_lora(weights.o_lora.as_ref()),
        },
        scratch: scratch.bindings(),
        cache,
        norm: GqaNormBindings {
            q: weights.q_norm.as_ref().map(|b| -> &dyn Binding { b }),
            k: weights.k_norm.as_ref().map(|b| -> &dyn Binding { b }),
        },
        lora_scratch,
    }
}

impl GraphRecorder<'_, '_> {
    fn validate_gqa_capacity(
        kv_dim: usize,
        total_kv_elements: usize,
        cache: &crate::modules::gqa::GqaKvCache,
        cached_tokens: usize,
    ) -> flm_common::Result<(usize, usize)> {
        if kv_dim == 0 {
            return Err(flm_common::Error::Config(ERR_KV_DIM_ZERO.to_owned()));
        }
        let words_per_tensor = total_kv_elements.div_euclid(2);
        let words_per_tok = cache.words_for_tokens(1).max(1);
        let derived_max_seq_len = words_per_tensor.div_euclid(words_per_tok);
        let max_seq_len = if cache.max_seq_len > 0 && derived_max_seq_len > 0 {
            cache.max_seq_len.min(derived_max_seq_len)
        } else {
            derived_max_seq_len
        };
        if max_seq_len == 0 || words_per_tensor == 0 {
            return Err(flm_common::Error::Compute(
                ERR_KV_CACHE_TOO_SMALL.to_owned(),
            ));
        }
        let is_ring = matches!(
            cache.effective_layout(max_seq_len),
            crate::modules::gqa::KvLayout::Ring { window, .. } if window > 0
        );
        if !is_ring && cached_tokens >= max_seq_len {
            return Err(flm_common::Error::Compute(format!(
                "GQA KV cache overflow: cached_tokens ({cached_tokens}) >= max_seq_len ({max_seq_len})"
            )));
        }
        Ok((max_seq_len, words_per_tensor))
    }

    pub(super) fn record_gqa_with_norm(
        &mut self,
        gqa: &GqaAttention,
        weights: &GqaWeights,
        kv_cache: &TypedBuffer<f32>,
        cache: &crate::modules::gqa::GqaKvCache,
        io: &BlockIo<'_>,
        fusion: crate::modules::gqa::record::GqaLayerFusion<'_>,
    ) -> flm_common::Result<()> {
        let scratch = GqaScratch::alloc(&mut self.scratch, gqa, weights)?;
        let kv_dim = gqa_kv_dim(gqa)?;
        let cached_tokens = cache.len();
        let (max_seq_len, words_per_tensor) =
            Self::validate_gqa_capacity(kv_dim, kv_cache.len(), cache, cached_tokens)?;
        let k_slice =
            crate::modules::ComputeResultExt::compute(kv_cache.try_slice(0..words_per_tensor))?;
        let v_slice = crate::modules::ComputeResultExt::compute(
            kv_cache.try_slice(words_per_tensor..2 * words_per_tensor),
        )?;
        let max_gqa_lora_rank = [
            gqa.q_lora.as_ref().map(|d| d.rank),
            gqa.k_lora.as_ref().map(|d| d.rank),
            gqa.v_lora.as_ref().map(|d| d.rank),
            gqa.o_lora.as_ref().map(|d| d.rank),
        ]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(crate::constants::LORA_RANK);
        let lora_scratch =
            self.alloc_lora_scratch_with_rank(gqa.has_active_lora(), max_gqa_lora_rank)?;
        let kernels = GqaRecordKernels::from_registry(self.params.kernels, gqa.rope_style);
        let bindings = build_gqa_bindings(
            &scratch,
            weights,
            GqaCacheBindings {
                kv_cache,
                k_slice: &k_slice,
                v_slice: &v_slice,
            },
            io,
            lora_scratch.as_ref().map(|s| -> &dyn Binding { s }),
        );
        let fused_qkv = scratch.qkv_out.as_ref().zip(weights.qkv.as_ref()).map(
            |(out, w)| -> (crate::modules::ProjBindings<'_>, &dyn Binding) {
                (crate::modules::ProjBindings::base(w.into()), out)
            },
        );
        let fusion = crate::modules::gqa::record::GqaLayerFusion {
            attn_sinks: weights.attn_sinks.as_ref().map(|b| -> &dyn Binding { b }),
            o_bias: weights.o_bias.as_ref().map(|b| -> &dyn Binding { b }),
            ..fusion
        };
        gqa.record_with_fused_qkv_and_norm(
            self.cmd,
            &kernels,
            &bindings,
            GqaRecordParams {
                pos: cached_tokens,
                seq_len: cached_tokens.saturating_add(1),
                max_seq_len,
                cache_precision: Some(cache.gqa_precision()),
            },
            fused_qkv,
            fusion,
        )
    }

    /// Returns `true` when `seq_len` meets the `CoopMat`-tiled `FlashAttention` threshold (`>= 64`).
    #[must_use]
    pub(super) const fn should_use_coopmat_prefill(seq_len: usize) -> bool {
        seq_len >= flm_ops::kernels::attention_gqa::COOPMAT_FA_MIN_SEQ_LEN as usize
    }

    /// Constructs [`flm_ops::kernels::attention_gqa::AttentionGqaParams`] for `CoopMat`-tiled
    /// `FlashAttention` prefill with `MASK_OPT_ALL_MASKED | MASK_OPT_UNMASKED` enabled.
    pub(super) fn build_coopmat_prefill_params(
        gqa: &GqaAttention,
        seq_len: usize,
    ) -> flm_common::Result<flm_ops::kernels::attention_gqa::AttentionGqaParams> {
        let seq_u32 = u32::try_from(seq_len)
            .map_err(|e| flm_common::Error::Config(format!("seq_len overflow: {e}")))?;
        let num_heads = u32::try_from(gqa.num_heads)
            .map_err(|e| flm_common::Error::Config(format!("num_heads overflow: {e}")))?;
        let num_kv_heads = u32::try_from(gqa.num_kv_heads)
            .map_err(|e| flm_common::Error::Config(format!("num_kv_heads overflow: {e}")))?;
        let head_dim = u32::try_from(gqa.head_dim)
            .map_err(|e| flm_common::Error::Config(format!("head_dim overflow: {e}")))?;
        let head_dim_f32 =
            u16::try_from(head_dim).map_or_else(|_err| f32::from(u16::MAX), f32::from);
        let scale = 1.0_f32 / head_dim_f32.sqrt();
        let sliding_window = u32::try_from(gqa.sliding_window)
            .map_err(|e| flm_common::Error::Config(format!("sliding_window overflow: {e}")))?;
        Ok(flm_ops::kernels::attention_gqa::AttentionGqaParams {
            seq_len: seq_u32,
            num_heads,
            num_kv_heads,
            head_dim,
            scale,
            softcap: gqa.softcap,
            sliding_window,
            mask_opt_skip_flags: flm_ops::kernels::attention_gqa::MASK_OPT_ALL_MASKED
                | flm_ops::kernels::attention_gqa::MASK_OPT_UNMASKED,
        })
    }

    /// Records a `CoopMat`-tiled (`Br = 16`, `Bc = 16`) `FlashAttention` prefill dispatch for `gqa`
    /// over `seq_len` tokens (`docs/design/llama_cpp_parity.md` §2.4).
    pub(super) fn record_gqa_coopmat_prefill(
        &mut self,
        gqa: &GqaAttention,
        coopmat_kernel: &dyn gpu_compute::ComputeKernel,
        qkv_out: [&dyn Binding; 4],
        seq_len: usize,
    ) -> flm_common::Result<()> {
        let params = Self::build_coopmat_prefill_params(gqa, seq_len)?;
        let num_q_tiles = params
            .seq_len
            .div_ceil(flm_ops::kernels::attention_gqa::COOPMAT_FA_TILE_BR);
        let grid = gpu_compute::Dispatch::new(params.num_heads, num_q_tiles, 1);
        self.cmd
            .dispatch_with(coopmat_kernel, grid, &qkv_out, bytemuck::bytes_of(&params))
            .map_err(|e| {
                flm_common::Error::Compute(format!("coopmat prefill dispatch failed: {e}"))
            })
    }
}
