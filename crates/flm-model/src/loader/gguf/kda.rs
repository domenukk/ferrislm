//! GGUF loader for Qwen3.5 gated-delta-net (`KDA`) layers.
//!
//! `llama.cpp` converts these layers in two ways that both occur in the wild:
//! - `attn_qkv` + `attn_gate` + `ssm_beta` + `ssm_alpha`, one tensor per projection group.
//! - `attn_qkv_gate` = `[attn_qkv | attn_gate]` and `ssm_beta_alpha` = `[ssm_beta | ssm_alpha]`,
//!   concatenated along the rows. See `_SHARED_INPUT_MERGES` in `conversion/qwen.py` and `build_qkvz`
//!   in `src/models/qwen35.cpp`.
//!
//! In both, everything indexed by value head is *tiled*: value head `r * key_heads + k` belongs to key
//! head `k`. The exception is a Hadamard-folded `ssm_out` in a file with `gdn_v_grouped`, whose
//! columns keep the checkpoint's grouped order (`k * expand_factor + r`). Such a layer is loaded with
//! every per-value-head row moved into grouped order, so no step has to permute activations.

use flm_common::{Error, Result};
use flm_safetensors::GgufTensorType as GT;

use super::{
    ERR_BAD_HDR, ERR_BAD_SHAPE, GgufLayerLoadCtx, Shape2, TR,
    io::{advise_gguf_tensor_dontneed, req_bytes},
};
use crate::{
    KdaAttention, QuantLinear,
    constants::KDA_CONV_KERNEL_SIZE,
    loader::qwen_linear::QwenLinearAttnLayout,
    modules::kda::{KdaCpuWeights, KdaProjections},
};

const SFX_QKV_GATE: &str = "attn_qkv_gate.weight";
const SFX_BETA_ALPHA: &str = "ssm_beta_alpha.weight";
pub(super) const SFX_SSM_A: &str = ".ssm_a";
pub(super) const SFX_SSM_A_WEIGHT: &str = ".ssm_a.weight";
const ERR_BAD_SSM_A: &str =
    "GGUF ssm_a tensor must contain strictly negative finite -exp(A_log) values";

/// Order of the value heads that a layer's output projection expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValueHeadOrder {
    /// Value head `r * key_heads + k` belongs to key head `k`.
    Tiled,
    /// Value head `k * expand_factor + r` belongs to key head `k`.
    Grouped,
}

/// Stored rows of a fused query/key/value tensor, split into uniform per-value-head projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct SplitQkv<T> {
    pub(super) q: Vec<T>,
    pub(super) k: Vec<T>,
    pub(super) v: Vec<T>,
}

fn bad_shape(name: &str) -> Error {
    Error::Tensor(format!("GGUF '{name}': {ERR_BAD_SHAPE}"))
}

fn out_of_bounds() -> Error {
    Error::Tensor(ERR_BAD_HDR.to_owned())
}

/// Exact quotient of a row or element count.
fn exact_div(name: &str, total: usize, divisor: usize) -> Result<usize> {
    if divisor == 0 || !total.is_multiple_of(divisor) {
        return Err(bad_shape(name));
    }
    Ok(total.div_euclid(divisor))
}

/// Repeats each `block_len` block of `src` `repeats` times in a row.
pub(super) fn repeat_blocks<T: Copy>(src: &[T], block_len: usize, repeats: usize) -> Vec<T> {
    src.chunks_exact(block_len)
        .flat_map(|block| std::iter::repeat_n(block, repeats))
        .flatten()
        .copied()
        .collect()
}

/// Moves `block_len` blocks from tiled to grouped value-head order.
pub(super) fn group_tiled_heads<T: Copy>(
    src: &[T],
    block_len: usize,
    key_heads: usize,
) -> Result<Vec<T>> {
    let row_len = block_len
        .checked_mul(key_heads)
        .filter(|&len| len > 0 && src.len().is_multiple_of(len))
        .ok_or_else(out_of_bounds)?;
    let mut out = Vec::with_capacity(src.len());
    for key_head in 0..key_heads {
        for repeat in src.chunks_exact(row_len) {
            let start = key_head * block_len;
            let head = repeat
                .get(start..start + block_len)
                .ok_or_else(out_of_bounds)?;
            out.extend_from_slice(head);
        }
    }
    Ok(out)
}

/// Splits `[q | k | v]` rows and replicates the query and key heads to match the value heads.
pub(super) fn split_qkv<T: Copy>(
    name: &str,
    src: &[T],
    rows: usize,
    (num_heads, head_dim): Shape2,
    order: ValueHeadOrder,
) -> Result<SplitQkv<T>> {
    let row_len = exact_div(name, src.len(), rows)?;
    let layout = QwenLinearAttnLayout::from_dims(rows, num_heads, head_dim, KDA_CONV_KERNEL_SIZE)?;
    let head_len = row_len * head_dim;
    let (qk, v) = src
        .split_at_checked(layout.value_block_start() * row_len)
        .ok_or_else(out_of_bounds)?;
    let (q, k) = qk
        .split_at_checked(layout.stored_qk_rows() * row_len)
        .ok_or_else(out_of_bounds)?;
    let expand = layout.expand_factor();
    Ok(match order {
        ValueHeadOrder::Tiled => SplitQkv {
            q: q.repeat(expand),
            k: k.repeat(expand),
            v: v.to_vec(),
        },
        ValueHeadOrder::Grouped => SplitQkv {
            q: repeat_blocks(q, head_len, expand),
            k: repeat_blocks(k, head_len, expand),
            v: group_tiled_heads(v, head_len, layout.key_heads())?,
        },
    })
}

/// Splits rows fused as `[first | second]`, where `second` has `second_rows` of the `rows` rows.
pub(super) fn split_fused_rows<'a>(
    name: &str,
    raw: &'a [u8],
    rows: usize,
    second_rows: usize,
) -> Result<(&'a [u8], &'a [u8])> {
    let row_bytes = exact_div(name, raw.len(), rows)?;
    let first_rows = rows
        .checked_sub(second_rows)
        .filter(|&first| first > 0)
        .ok_or_else(|| bad_shape(name))?;
    raw.split_at_checked(first_rows * row_bytes)
        .ok_or_else(out_of_bounds)
}

/// Raw rows of one projection inside a GGUF tensor.
struct RawRows<'a> {
    name: String,
    ggml_type: GT,
    bytes: &'a [u8],
    rows: usize,
}

impl<'a> RawRows<'a> {
    /// Splits rows fused as `[first | second]` with `second_rows` rows in the second part.
    fn split(&self, second_rows: usize) -> Result<(Self, Self)> {
        let (first, second) = split_fused_rows(&self.name, self.bytes, self.rows, second_rows)?;
        let part = |bytes: &'a [u8], rows| Self {
            name: self.name.clone(),
            ggml_type: self.ggml_type,
            bytes,
            rows,
        };
        Ok((
            part(first, self.rows.saturating_sub(second_rows)),
            part(second, second_rows),
        ))
    }
}

/// Head geometry of the layer being loaded.
#[derive(Clone, Copy)]
struct Geometry {
    hidden: usize,
    num_heads: usize,
    head_dim: usize,
    /// Rows of one uniform projection.
    proj_dim: usize,
}

struct KdaTensors<'a, 'c> {
    ctx: &'a GgufLayerLoadCtx<'c>,
    geom: Geometry,
}

impl<'a> KdaTensors<'a, '_> {
    fn raw_rows(&self, name: String) -> Result<RawRows<'a>> {
        let (ggml_type, bytes) = req_bytes(self.ctx.store, &name)?;
        let rows = exact_div(&name, self.ctx.numel(&name)?, self.geom.hidden)?;
        Ok(RawRows {
            name,
            ggml_type,
            bytes,
            rows,
        })
    }

    fn linear(&self, raw: &RawRows<'_>, bytes: &[u8], rows: usize) -> Result<QuantLinear> {
        self.ctx
            .defer_bytes(&raw.name, raw.ggml_type, bytes, (self.geom.hidden, rows))
    }

    /// Loads one row block of `rows_per_head` rows per value head in the order the layer uses.
    fn value_head_linear(
        &self,
        raw: &RawRows<'_>,
        rows_per_head: usize,
        regroup: Option<usize>,
    ) -> Result<QuantLinear> {
        let rows = self.geom.num_heads * rows_per_head;
        if raw.rows != rows {
            return Err(bad_shape(&raw.name));
        }
        match regroup {
            Some(key_heads) => {
                let head_len = exact_div(&raw.name, raw.bytes.len(), self.geom.num_heads)?;
                self.linear(
                    raw,
                    &group_tiled_heads(raw.bytes, head_len, key_heads)?,
                    rows,
                )
            }
            None => self.linear(raw, raw.bytes, rows),
        }
    }

    /// Loads the per-head alpha rows, broadcast to every channel of their head.
    fn alpha_linear(&self, raw: &RawRows<'_>, regroup: Option<usize>) -> Result<QuantLinear> {
        if raw.rows != self.geom.num_heads {
            return Err(bad_shape(&raw.name));
        }
        let row_bytes = exact_div(&raw.name, raw.bytes.len(), raw.rows)?;
        let broadcast = match regroup {
            Some(key_heads) => repeat_blocks(
                &group_tiled_heads(raw.bytes, row_bytes, key_heads)?,
                row_bytes,
                self.geom.head_dim,
            ),
            None => repeat_blocks(raw.bytes, row_bytes, self.geom.head_dim),
        };
        self.linear(raw, &broadcast, self.geom.proj_dim)
    }

    /// Floats with one `len` block per value head, in the order the layer uses.
    fn value_head_floats(
        &self,
        name: &str,
        len: usize,
        regroup: Option<usize>,
    ) -> Result<Vec<f32>> {
        let values = self.ctx.fv(name, self.geom.num_heads * len)?;
        match regroup {
            Some(key_heads) => group_tiled_heads(&values, len, key_heads),
            None => Ok(values),
        }
    }
}

/// Loads the layer from fused Qwen tensors, or returns `None` if it has none.
fn load_fused_qkv_layer(
    ctx: &GgufLayerLoadCtx<'_>,
    geom: Geometry,
) -> Result<Option<KdaAttention>> {
    let layer = ctx.layer_idx;
    let tensors = KdaTensors { ctx, geom };
    let Geometry {
        hidden,
        num_heads,
        head_dim,
        proj_dim,
    } = geom;
    let (qkv, gate) = if let Some(name) = ctx.find_sfx(SFX_QKV_GATE) {
        tensors.raw_rows(name)?.split(proj_dim)?
    } else if let Some(name) = ctx.find(TR::KdaQkvProj(layer)) {
        (
            tensors.raw_rows(name)?,
            tensors.raw_rows(ctx.req(TR::KdaGProj(layer))?)?,
        )
    } else {
        return Ok(None);
    };
    let (beta, alpha) = if let Some(name) = ctx.find_sfx(SFX_BETA_ALPHA) {
        tensors.raw_rows(name)?.split(num_heads)?
    } else {
        (
            tensors.raw_rows(ctx.req(TR::KdaBProj(layer))?)?,
            tensors.raw_rows(ctx.req(TR::KdaFProj(layer))?)?,
        )
    };
    let out_name = ctx.req(TR::KdaOProj(layer))?;
    let order = if ctx
        .hadamard
        .is_some_and(|h| h.gdn_v_grouped && h.requires_input_rotation(&out_name))
    {
        ValueHeadOrder::Grouped
    } else {
        ValueHeadOrder::Tiled
    };
    let layout =
        QwenLinearAttnLayout::from_dims(qkv.rows, num_heads, head_dim, KDA_CONV_KERNEL_SIZE)?;
    let regroup = (order == ValueHeadOrder::Grouped).then_some(layout.key_heads());

    let split = split_qkv(&qkv.name, qkv.bytes, qkv.rows, (num_heads, head_dim), order)?;
    let f_proj = if alpha.rows == proj_dim && head_dim > 1 {
        tensors.value_head_linear(&alpha, head_dim, regroup)?
    } else {
        tensors.alpha_linear(&alpha, regroup)?
    };
    let projections = KdaProjections {
        q_proj: tensors.linear(&qkv, &split.q, proj_dim)?,
        k_proj: tensors.linear(&qkv, &split.k, proj_dim)?,
        v_proj: tensors.linear(&qkv, &split.v, proj_dim)?,
        f_proj,
        b_proj: tensors.value_head_linear(&beta, 1, regroup)?,
        g_proj: tensors.value_head_linear(&gate, head_dim, regroup)?,
        o_proj: ctx.lin_name(&out_name, proj_dim, hidden)?,
    };
    for raw in [&qkv, &gate, &beta, &alpha] {
        advise_gguf_tensor_dontneed(ctx.store, &raw.name);
    }

    let conv_name = ctx.req(TR::KdaConv1d(layer))?;
    let conv_len = ctx.numel(&conv_name)?;
    let conv = split_qkv(
        &conv_name,
        &ctx.fv(&conv_name, conv_len)?,
        exact_div(&conv_name, conv_len, KDA_CONV_KERNEL_SIZE)?,
        (num_heads, head_dim),
        order,
    )?;
    let dt_name = ctx.req(TR::KdaDtBias(layer))?;
    let dt_bias = if ctx.numel(&dt_name)? == proj_dim {
        tensors.value_head_floats(&dt_name, head_dim, regroup)?
    } else {
        repeat_blocks(
            &tensors.value_head_floats(&dt_name, 1, regroup)?,
            1,
            head_dim,
        )
    };
    let a_name = ctx.req(TR::KdaALog(layer))?;
    let a_log = convert_gguf_kda_a_log(&a_name, tensors.value_head_floats(&a_name, 1, regroup)?)?;
    let weights = KdaCpuWeights {
        q_conv_weight: conv.q,
        k_conv_weight: conv.k,
        v_conv_weight: conv.v,
        a_log,
        dt_bias,
        o_norm: ctx.norm(TR::KdaONorm(layer), head_dim)?,
    };
    Ok(Some(
        KdaAttention::new(projections, weights).with_qwen_mode(true),
    ))
}

/// Loads a layer that stores every projection and convolution separately (Kimi Linear style).
fn load_separate_layer(
    ctx: &GgufLayerLoadCtx<'_>,
    geom: Geometry,
    conv_kernel: usize,
) -> Result<KdaAttention> {
    let layer = ctx.layer_idx;
    let Geometry {
        hidden,
        num_heads,
        head_dim,
        proj_dim,
    } = geom;
    let tensors = KdaTensors { ctx, geom };
    let alpha_name = ctx.req(TR::KdaFProj(layer))?;
    let f_proj = if ctx.numel(&alpha_name)? == num_heads * hidden && head_dim > 1 {
        let alpha = tensors.raw_rows(alpha_name)?;
        let broadcast = tensors.alpha_linear(&alpha, None)?;
        advise_gguf_tensor_dontneed(ctx.store, &alpha.name);
        broadcast
    } else {
        ctx.lin_name(&alpha_name, hidden, proj_dim)?
    };
    let projections = KdaProjections {
        q_proj: ctx.lin(TR::KdaQProj(layer), hidden, proj_dim)?,
        k_proj: ctx.lin(TR::KdaKProj(layer), hidden, proj_dim)?,
        v_proj: ctx.lin(TR::KdaVProj(layer), hidden, proj_dim)?,
        f_proj,
        b_proj: ctx.lin(TR::KdaBProj(layer), hidden, num_heads)?,
        g_proj: ctx.lin(TR::KdaGProj(layer), hidden, proj_dim)?,
        o_proj: ctx.lin(TR::KdaOProj(layer), proj_dim, hidden)?,
    };
    let convs = [
        TR::KdaQConv(layer),
        TR::KdaKConv(layer),
        TR::KdaVConv(layer),
    ]
    .map(|role| ctx.find(role));
    let conv = if let [Some(q), Some(k), Some(v)] = convs {
        SplitQkv {
            q: ctx.fv(&q, proj_dim * conv_kernel)?,
            k: ctx.fv(&k, proj_dim * conv_kernel)?,
            v: ctx.fv(&v, proj_dim * conv_kernel)?,
        }
    } else {
        let name = ctx.req(TR::KdaConv1d(layer))?;
        let len = ctx.numel(&name)?;
        split_qkv(
            &name,
            &ctx.fv(&name, len)?,
            exact_div(&name, len, conv_kernel)?,
            (num_heads, head_dim),
            ValueHeadOrder::Tiled,
        )?
    };
    let dt_name = ctx.req(TR::KdaDtBias(layer))?;
    let raw_dt = ctx.fv(&dt_name, ctx.numel(&dt_name)?)?;
    let dt_bias = match raw_dt.len() {
        len if len == proj_dim => raw_dt,
        len if len == num_heads => repeat_blocks(&raw_dt, 1, head_dim),
        _ => return Err(bad_shape(&dt_name)),
    };
    let a_name = ctx.req(TR::KdaALog(layer))?;
    let weights = KdaCpuWeights {
        q_conv_weight: conv.q,
        k_conv_weight: conv.k,
        v_conv_weight: conv.v,
        a_log: convert_gguf_kda_a_log(&a_name, ctx.fv(&a_name, num_heads)?)?,
        dt_bias,
        o_norm: ctx.norm(TR::KdaONorm(layer), head_dim)?,
    };
    Ok(KdaAttention::new(projections, weights).with_qwen_mode(false))
}

/// Loads the `KDA` attention of the layer `ctx` points at.
pub(super) fn load_gguf_kda(
    ctx: &GgufLayerLoadCtx<'_>,
    spec: &flm_common::KdaSpec,
) -> Result<KdaAttention> {
    let (num_heads, head_dim) = (spec.num_heads.get(), spec.head_dim);
    let geom = Geometry {
        hidden: ctx.spec.dims.hidden_size,
        num_heads,
        head_dim,
        proj_dim: num_heads * head_dim,
    };
    let attention = match load_fused_qkv_layer(ctx, geom)? {
        Some(attention) => attention,
        None => load_separate_layer(ctx, geom, spec.conv_kernel_size)?,
    };
    Ok(attention.with_allow_neg_eigval(ctx.spec.quirks.linear_allow_neg_eigval()))
}

/// Converts GGUF `LLM_TENSOR_SSM_A_NOSCAN` (`blk.{l}.ssm_a` = `-exp(A_log)`) back into
/// `A_log = ln(-ssm_a)` expected by [`KdaAttention`], leaving `kda_a_log` tensors untouched.
pub(super) fn convert_gguf_kda_a_log(name: &str, mut values: Vec<f32>) -> Result<Vec<f32>> {
    if !name.ends_with(SFX_SSM_A) && !name.ends_with(SFX_SSM_A_WEIGHT) {
        return Ok(values);
    }
    for slot in &mut values {
        let v = *slot;
        if !v.is_finite() || v >= 0.0_f32 {
            return Err(Error::Tensor(format!(
                "GGUF '{name}': {ERR_BAD_SSM_A} (got {v})"
            )));
        }
        *slot = (-v).ln();
    }
    Ok(values)
}
