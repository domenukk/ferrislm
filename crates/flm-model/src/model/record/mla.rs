//! MLA attention recording: scratch layout, bindings and dispatch for one layer.

use gpu_compute::{Binding, DeviceAlloc, TypedBuffer};

use super::{arena::ScratchArena, params::BlockIo, recorder::GraphRecorder, types::ScratchRegion};
use crate::{
    model::{LayerState, graph_weights::MlaWeights},
    modules::{
        ComputeResultExt, ProjBindings,
        mla::{
            MlaAttention, MlaDsaScratchBindings, MlaFusedDownProj, MlaHeadGateBindings, MlaKvCache,
            MlaLayerFusion, MlaNormBindings, MlaProjBindings, MlaQ4DecodeConfig, MlaRecordBindings,
            MlaRecordKernels, MlaRecordParams, MlaScratchBindings, MlaSplitKScratchBindings,
            cache::DsaDeviceWorkBuffers, record::MlaDsaProjBindings,
        },
    },
};

const ERR_HEAD_GATE_SCRATCH_WITHOUT_WEIGHTS: &str =
    "MLA head gate scratch was allocated but the layer has no g_proj device weights";
const ERR_HEAD_GATE_WEIGHTS_WITHOUT_SCRATCH: &str =
    "MLA layer has g_proj device weights but no head gate scratch was allocated";
const ERR_DSA_K_BUF_MISSING: &str = "MLA DSA device k_f32 buffer missing";
const ERR_DSA_WORK_BUF_MISSING: &str = "MLA DSA device work buffers missing";

struct MlaSplitKScratch {
    q_absorbed: TypedBuffer<u32>,
    partial_lse: TypedBuffer<u32>,
    partial_latent: TypedBuffer<u32>,
}

/// Constant-size $O(1)$ per-step `DSA` scratch slices carved from `ScratchArena` (`q_idx`,
/// `w_head`, `k_step`); all $O(\text{seq\_len})$ buffers live on [`MlaKvCache`] (`L201`).
struct MlaDsaScratch {
    q_idx: TypedBuffer<u32>,
    w_head: TypedBuffer<u32>,
    k_step: TypedBuffer<u32>,
}

/// Activation scratch of one MLA layer, carved out of the arena in dispatch order.
struct MlaScratch {
    concat_down: Option<TypedBuffer<u32>>,
    q_a: TypedBuffer<u32>,
    q_normed: TypedBuffer<u32>,
    q_full: TypedBuffer<u32>,
    kv_a: TypedBuffer<u32>,
    /// Non-aliasing scratch `[kv_lora_rank]` when `kv_a_layernorm` uses low-rank `GatedNorm`.
    kv_normed: Option<TypedBuffer<u32>>,
    attn_out: TypedBuffer<u32>,
    /// Gate logits, present iff the module has a `g_proj`.
    head_gate: Option<TypedBuffer<u32>>,
    /// Split-K buffers, carved out when `seq_len >= MLA_SPLITK_TOKENS_PER_SPLIT` and the arena has room.
    splitk: Option<MlaSplitKScratch>,
    /// DSA Lightning Indexer scratch buffers (`L140.B.3` / `L172.B.2`).
    dsa: Option<MlaDsaScratch>,
}

impl MlaScratch {
    fn alloc(
        arena: &mut ScratchArena<'_>,
        mla: &MlaAttention,
        weights: &MlaWeights,
        seq_len: usize,
    ) -> flm_common::Result<Self> {
        let q_rank = mla.q_a_proj.out_features;
        let latent = mla.kv_a_proj_with_mqa.out_features;
        let gate_dim = mla.g_proj.as_ref().map_or(0, |g| g.out_features);
        let align = arena.align_words;
        let can_concat_down = weights.q_kv_a.is_some()
            && !mla.has_active_lora()
            && q_rank.is_multiple_of(align)
            && (!weights.q_kv_includes_g
                || (weights.g_lora.is_none()
                    && mla.g_lora.is_none()
                    && gate_dim == mla.num_heads
                    && q_rank.saturating_add(latent).is_multiple_of(align)));

        let (concat_down, q_a, kv_a, head_gate_from_concat) = if can_concat_down {
            let total_down = if weights.q_kv_includes_g {
                q_rank.saturating_add(latent).saturating_add(gate_dim)
            } else {
                q_rank.saturating_add(latent)
            };
            let cat = arena.alloc(ScratchRegion::ConcatProjOut, total_down)?;
            let qa_view = cat.sub_view(0..q_rank).compute()?;
            let kva_end = q_rank.saturating_add(latent);
            let kva_view = cat.sub_view(q_rank..kva_end).compute()?;
            let gate_view = if weights.q_kv_includes_g {
                Some(cat.sub_view(kva_end..total_down).compute()?)
            } else {
                None
            };
            (Some(cat), qa_view, kva_view, gate_view)
        } else {
            let qa_buf = arena.alloc(ScratchRegion::MlaQueryLatent, q_rank)?;
            let kva_buf = arena.alloc(ScratchRegion::MlaKvLatent, latent)?;
            (None, qa_buf, kva_buf, None)
        };

        let q_normed = arena.alloc(ScratchRegion::MlaQueryNormed, mla.q_a_layernorm.dim)?;
        let q_full = arena.alloc(
            ScratchRegion::MlaQueryFull,
            mla.num_heads.saturating_mul(mla.qk_head_dim),
        )?;
        let attn_out = arena.alloc(
            ScratchRegion::MlaAttentionOut,
            mla.num_heads.saturating_mul(mla.v_head_dim),
        )?;
        let head_gate = match head_gate_from_concat {
            Some(gate_view) => Some(gate_view),
            None => mla
                .g_proj
                .is_some()
                .then(|| arena.alloc(ScratchRegion::MlaHeadGate, gate_dim.max(mla.num_heads)))
                .transpose()?,
        };
        let kv_normed = (mla.kv_a_layernorm.has_lowrank_gate() || weights.kv_a_norm_gate.is_some())
            .then(|| arena.alloc(ScratchRegion::MlaKvLatent, mla.kv_a_layernorm.dim))
            .transpose()?;

        let splitk = if mla.dsa_indexer.is_none()
            && mla.is_standard_dims()
            && MlaAttention::uses_splitk_decode(seq_len)
        {
            allocate_mla_splitk_scratch(arena, mla.num_heads, seq_len)
        } else {
            None
        };

        let dsa = if let Some(ref indexer) = mla.dsa_indexer {
            let spec = indexer.spec;
            let q_dim = spec.query_total_dim();
            let n_heads = spec.index_n_heads as usize;
            let key_dim = spec.key_dim().max(1);
            let q_idx = arena.alloc(ScratchRegion::MlaQueryFull, q_dim)?;
            let w_head = arena.alloc(ScratchRegion::MlaHeadGate, n_heads)?;
            let k_step = arena.alloc(ScratchRegion::MlaKvLatent, key_dim)?;
            Some(MlaDsaScratch {
                q_idx,
                w_head,
                k_step,
            })
        } else {
            None
        };

        Ok(Self {
            concat_down,
            q_a,
            q_normed,
            q_full,
            kv_a,
            kv_normed,
            attn_out,
            head_gate,
            splitk,
            dsa,
        })
    }

    fn as_bindings(&self) -> MlaScratchBindings<'_> {
        MlaScratchBindings {
            q_a: &self.q_a,
            q_normed: &self.q_normed,
            q_full: &self.q_full,
            kv_a: &self.kv_a,
            attn_out: &self.attn_out,
            splitk: self.splitk.as_ref().map(|sk| MlaSplitKScratchBindings {
                q_absorbed: &sk.q_absorbed,
                partial_lse: &sk.partial_lse,
                partial_latent: &sk.partial_latent,
            }),
            expanded_kv: None,
        }
    }
}

/// Allocates the optional `MlaSplitKScratch` slices (`q_absorbed`, `partial_lse`, `partial_latent`)
/// from `arena` for split-K MLA decode, logging a structured `tracing::warn!` diagnostic if the
/// scratch arena lacks headroom so decode falls back to single-split MLA explicitly.
fn allocate_mla_splitk_scratch(
    arena: &mut ScratchArena<'_>,
    num_heads: usize,
    seq_len: usize,
) -> Option<MlaSplitKScratch> {
    let num_splits = flm_ops::kernels::mla::mla_splitk_num_splits(seq_len);
    let q_abs_len = num_heads.saturating_mul(flm_ops::kernels::mla::MLA_LATENT_CACHE_DIM);
    let lse_len = num_splits.saturating_mul(num_heads).saturating_mul(2);
    let lat_len = num_splits
        .saturating_mul(num_heads)
        .saturating_mul(flm_ops::kernels::mla::MLA_KV_LORA_RANK);

    let q_absorbed = match arena.alloc(ScratchRegion::MlaQueryFull, q_abs_len) {
        Ok(buf) => buf,
        Err(err) => {
            tracing::warn!(
                num_heads,
                seq_len,
                num_splits,
                q_abs_len,
                error = %err,
                "MLA split-K q_absorbed scratch allocation failed; falling back to unsplit MLA decode"
            );
            return None;
        }
    };
    let partial_lse = match arena.alloc(ScratchRegion::MlaKvLatent, lse_len) {
        Ok(buf) => buf,
        Err(err) => {
            tracing::warn!(
                num_heads,
                seq_len,
                num_splits,
                lse_len,
                error = %err,
                "MLA split-K partial_lse scratch allocation failed; falling back to unsplit MLA decode"
            );
            return None;
        }
    };
    let partial_latent = match arena.alloc(ScratchRegion::MlaAttentionOut, lat_len) {
        Ok(buf) => buf,
        Err(err) => {
            tracing::warn!(
                num_heads,
                seq_len,
                num_splits,
                lat_len,
                error = %err,
                "MLA split-K partial_latent scratch allocation failed; falling back to unsplit MLA decode"
            );
            return None;
        }
    };

    Some(MlaSplitKScratch {
        q_absorbed,
        partial_lse,
        partial_latent,
    })
}

fn head_gate_bindings<'a>(
    scratch: &'a MlaScratch,
    weights: &'a MlaWeights,
) -> flm_common::Result<Option<MlaHeadGateBindings<'a>>> {
    match (scratch.head_gate.as_ref(), weights.g.as_ref()) {
        (None, None) => Ok(None),
        (Some(gate_buf), Some(g)) => Ok(Some(MlaHeadGateBindings {
            proj: g.with_lora(weights.g_lora.as_ref()),
            gate_buf,
        })),
        (Some(_), None) => Err(flm_common::Error::Config(
            ERR_HEAD_GATE_SCRATCH_WITHOUT_WEIGHTS.to_owned(),
        )),
        (None, Some(_)) => Err(flm_common::Error::Config(
            ERR_HEAD_GATE_WEIGHTS_WITHOUT_SCRATCH.to_owned(),
        )),
    }
}

fn build_mla_bindings<'a>(
    scratch: &'a MlaScratch,
    weights: &'a MlaWeights,
    kv_cache: &'a TypedBuffer<f32>,
    kv_b_weights: Option<&'a dyn Binding>,
    io: &BlockIo<'a>,
    lora_scratch: Option<&'a dyn Binding>,
) -> flm_common::Result<MlaRecordBindings<'a>> {
    Ok(MlaRecordBindings {
        in_x: io.in_x,
        out_y: io.out_y,
        proj: MlaProjBindings {
            q_a: (&weights.q_a).into(),
            q_b: weights.q_b.with_lora(weights.q_b_lora.as_ref()),
            kv_a: (&weights.kv_a).into(),
            dense: weights.dense.with_lora(weights.dense_lora.as_ref()),
            head_gate: head_gate_bindings(scratch, weights)?,
        },
        norms: MlaNormBindings {
            q_a: &weights.q_a_norm,
            kv_a: &weights.kv_a_norm,
        },
        scratch: scratch.as_bindings(),
        kv_cache,
        kv_b_weights,
        lora_scratch,
    })
}

/// Optional block-level fusion configuration when recording an MLA layer.
#[derive(Debug, Clone, Copy)]
pub(super) struct MlaBlockFusion<'a> {
    /// Optional `(input_layernorm_weight, eps)` fused into the initial `[q_a; kv_a; g]` projection.
    pub(super) norm_prologue: Option<(&'a dyn Binding, f32)>,
    /// Whether `dense` accumulates directly into `io.out_y` (`h_buf += dense(attn_out)`).
    pub(super) accumulate_out: bool,
}

fn find_layer_mla_cache<'a>(
    state: &'a crate::model::ModelState,
    kv_cache: &TypedBuffer<f32>,
) -> Option<&'a MlaKvCache> {
    state.layers.iter().find_map(|layer| match layer {
        LayerState::Mla(cache)
            if cache
                .device_buffer()
                .is_some_and(|buf| core::ptr::eq(buf, kv_cache)) =>
        {
            Some(cache)
        }
        _ => None,
    })
}

impl GraphRecorder<'_, '_> {
    pub(super) fn record_mla_with_norm(
        &mut self,
        mla: &MlaAttention,
        weights: &MlaWeights,
        kv_cache: &TypedBuffer<f32>,
        cached_tokens: usize,
        io: &BlockIo<'_>,
        fusion: MlaBlockFusion<'_>,
    ) -> flm_common::Result<()> {
        let seq_len = cached_tokens.saturating_add(1);
        let layer_cache = find_layer_mla_cache(self.params.state, kv_cache);
        let (persistent_dsa_k, dsa_work) = if let Some(ref indexer) = mla.dsa_indexer {
            let dev = self.cmd.device().as_ref();
            let key_dim = indexer.spec.key_dim().max(1);
            let eff_k = indexer.spec.effective_topk(seq_len).max(1);
            if let Some(cache) = layer_cache {
                let k_buf = cache.ensure_device_indexer_k_buffer(dev, key_dim)?;
                let work = cache.ensure_device_dsa_work_buffers(dev, seq_len, eff_k)?;
                (Some(k_buf), Some(work))
            } else {
                let k_buf = std::sync::Arc::new(
                    dev.storage::<f32>(seq_len.saturating_mul(key_dim).max(1))
                        .compute()?,
                );
                let scores = std::sync::Arc::new(dev.storage::<f32>(seq_len.max(1)).compute()?);
                let out_pos = std::sync::Arc::new(dev.storage::<u32>(eff_k).compute()?);
                (Some(k_buf), Some(DsaDeviceWorkBuffers { scores, out_pos }))
            }
        } else {
            (None, None)
        };
        let scratch = MlaScratch::alloc(&mut self.scratch, mla, weights, seq_len)?;
        let max_mla_lora_rank = match [
            mla.q_b_lora.as_ref().map(|d| d.rank),
            mla.kv_b_lora.as_ref().map(|d| d.rank),
            mla.g_lora.as_ref().map(|d| d.rank),
            mla.dense_lora.as_ref().map(|d| d.rank),
        ]
        .into_iter()
        .flatten()
        .max()
        {
            Some(rank) => rank,
            None => crate::constants::LORA_RANK,
        };
        let lora_scratch =
            self.alloc_lora_scratch_with_rank(mla.has_active_lora(), max_mla_lora_rank)?;
        let lora_scratch_binding = lora_scratch.as_ref().map(|s| -> &dyn Binding { s });
        let mut kernels = MlaRecordKernels::from(self.params.kernels);
        if find_layer_mla_cache(self.params.state, kv_cache)
            .is_some_and(|cache| cache.precision == flm_common::KvPrecision::WhtKv4)
        {
            kernels.kv_precision = crate::modules::mla::cache::SplitKvPrecision::WhtKv4;
        }
        if let Some(ref custom) = weights.custom_kernels {
            kernels.mla_decode = custom.decode.as_ref();
            kernels.mla_decode_dsa = custom.decode_dsa.as_ref();
            kernels.mla_prefill = custom.prefill.as_ref();
            kernels.splitk = None;
        }
        if scratch.splitk.is_none() && mla.kv_b_lora.is_none() {
            kernels.splitk = None;
        }
        let q4_compiled = if mla.is_standard_dims()
            && !mla.kv_b_proj.is_non_affine4()
            && weights.custom_kernels.is_none()
            && (mla.kv_b_lora.is_none() || mla.dsa_indexer.is_none())
            && weights.kv_b.is_some()
            && flm_ops::kernels::mla::device_supports_mla_q4(self.cmd.device().caps())
            && self
                .cmd
                .device()
                .as_any()
                .downcast_ref::<flm_ops::CpuDevice>()
                .is_none()
        {
            Some(flm_ops::kernels::mla::get_or_compile_mla_q4_kernels(
                self.cmd.device(),
            )?)
        } else {
            None
        };
        if let (Some(q4_k), Some(kv_b)) = (q4_compiled.as_ref(), weights.kv_b.as_ref()) {
            kernels = kernels.with_q4_decode(MlaQ4DecodeConfig {
                decode: q4_k.decode.as_ref(),
                decode_dsa: q4_k.decode_dsa.as_ref(),
                absorb_q: q4_k.absorb_q.as_ref(),
                reduce: q4_k.reduce.as_ref(),
                kv_b_wq: kv_b.w_q.as_ref(),
                kv_b_packed_sb: kv_b.packed_sb.as_ref(),
            });
        }
        let dsa_compiled = if let Some(ref indexer) = mla.dsa_indexer {
            Some(indexer.get_or_compile_kernels(self.cmd.device().as_ref())?)
        } else {
            None
        };
        if let (Some((score_k, topk_k)), Some(dsa)) = (&dsa_compiled, &scratch.dsa) {
            let k_f32_binding: &dyn Binding = persistent_dsa_k
                .as_deref()
                .ok_or_else(|| flm_common::Error::Compute(ERR_DSA_K_BUF_MISSING.to_owned()))?;
            let work = dsa_work
                .as_ref()
                .ok_or_else(|| flm_common::Error::Compute(ERR_DSA_WORK_BUF_MISSING.to_owned()))?;
            let unused_fp8 = self.params.weights.zero_index();
            kernels.dsa_score = Some(score_k.as_ref());
            kernels.dsa_topk = Some(topk_k.as_ref());
            kernels.dsa_scratch = Some(MlaDsaScratchBindings {
                q_idx: &dsa.q_idx,
                w_head: &dsa.w_head,
                k_f32: k_f32_binding,
                k_fp8: unused_fp8,
                k_scales: unused_fp8,
                scores: work.scores.as_ref(),
                out_pos: work.out_pos.as_ref(),
            });
            kernels = kernels.with_dsa_k_step(&dsa.k_step);
            if let Some(proj) = weights.dsa.as_deref() {
                kernels = kernels.with_dsa_proj(MlaDsaProjBindings {
                    wq_b: (&proj.wq_b).into(),
                    wk: (&proj.wk).into(),
                    k_norm: &proj.k_norm,
                    weights_proj: (&proj.weights_proj).into(),
                });
            }
        }
        let fused_down = scratch
            .concat_down
            .as_ref()
            .zip(weights.q_kv_a.as_ref())
            .map(|(out, q_kv_a)| MlaFusedDownProj {
                proj: ProjBindings::base(q_kv_a.into()),
                output: out,
                includes_gate: weights.q_kv_includes_g,
            });
        let kv_b_weights: Option<&dyn Binding> = if kernels.q4_decode.is_some()
            || (kernels.kv_precision
                == crate::modules::mla::cache::SplitKvPrecision::MlaLatentFp8RopeBf16
                && kernels.splitk_fp8_bf16.is_some())
        {
            weights.kv_b_dense.get().map(|b| -> &dyn Binding { b })
        } else {
            let uploaded = weights
                .kv_b_dense
                .get_or_upload(self.cmd.device().as_ref(), mla)?;
            Some(uploaded)
        };
        let bindings = build_mla_bindings(
            &scratch,
            weights,
            kv_cache,
            kv_b_weights,
            io,
            lora_scratch_binding,
        )?;
        mla.record_decode_with_fusion(
            self.cmd,
            &kernels,
            &bindings,
            MlaRecordParams {
                pos: cached_tokens,
                seq_len,
            },
            MlaLayerFusion {
                fused_down,
                norm_prologue: fusion.norm_prologue,
                accumulate_out: fusion.accumulate_out,
                q_a_gate: weights.q_a_norm_gate.as_ref(),
                kv_a_gate: weights.kv_a_norm_gate.as_ref(),
                kv_normed: scratch.kv_normed.as_ref().map(|b| -> &dyn Binding { b }),
            },
        )?;
        if kernels.q4_decode.is_some() {
            if kernels.dsa_score.is_some()
                && kernels.dsa_topk.is_some()
                && kernels.dsa_scratch.is_some()
            {
                flm_ops::kernels::mla::record_mla_q4_dsa_dispatch();
            } else if kernels.kv_precision
                != crate::modules::mla::cache::SplitKvPrecision::MlaLatentFp8RopeBf16
                && kernels.splitk.is_some()
                && ((MlaAttention::uses_splitk_decode(seq_len)
                    && bindings.scratch.splitk.is_some())
                    || mla.kv_b_lora.is_some())
            {
                flm_ops::kernels::mla::record_mla_q4_splitk_dispatch();
            } else if kernels.kv_precision
                != crate::modules::mla::cache::SplitKvPrecision::MlaLatentFp8RopeBf16
            {
                flm_ops::kernels::mla::record_mla_q4_decode_dispatch();
            }
        }
        Ok(())
    }
}
