//! Per-head sigmoid output gating (`LFM3` `attn_gate.weight` / `self_attn.gate_proj`) and
//! batched `LoRA` delta helpers extracted from [`super`].

use flm_common::{Error, Result};

use crate::modules::{linear::QuantLinear, lora::LoraDelta};

/// Tokens per dynamically claimed chunk of the per-token `LoRA` delta loop.
const LORA_BATCH_TOKENS_PER_CHUNK: usize = 4;
const ZERO_F32: f32 = 0.0;
const ONE_F32: f32 = 1.0;

/// Smallest rotated span: one `(x, y)` pair.
const MIN_ROTARY_DIM: usize = 2;

/// Attention scale and rotated dimension count derived from a head size.
pub(super) struct HeadGeometry {
    /// `1 / sqrt(head_dim)`.
    pub(super) scale: f32,
    /// HF `int(head_dim * partial_rotary_factor)`.
    pub(super) rotary_dim: usize,
}

impl HeadGeometry {
    /// Unchecked geometry; see [`invalid_rotary_span`] for the conditions it must meet.
    pub(super) fn of(head_dim: usize, partial_rotary_factor: f64) -> Self {
        let hd_u16 = match u16::try_from(head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u16::MAX,
        };
        let prod = f64::from(hd_u16) * partial_rotary_factor.max(0.0);
        let rotary_dim = match (0..=head_dim)
            .rfind(|&k| u16::try_from(k).map_or(f64::MAX, f64::from) <= prod)
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        Self {
            scale: f32::from(hd_u16).powf(-0.5),
            rotary_dim,
        }
    }

    /// # Panics
    /// Panics if [`invalid_rotary_span`] rejects `head_dim` x `partial_rotary_factor`.
    pub(super) fn new(head_dim: usize, partial_rotary_factor: f64) -> Self {
        let invalid = invalid_rotary_span(head_dim, partial_rotary_factor);
        assert!(invalid.is_none(), "invalid GQA RoPE span: {invalid:?}");
        Self::of(head_dim, partial_rotary_factor)
    }
}

/// Why `head_dim` x `partial_rotary_factor` is not a usable `RoPE` span, if it is not: the
/// factor must lie in `(0, 1]` and select an even count of at least [`MIN_ROTARY_DIM`] dims.
pub(super) fn invalid_rotary_span(head_dim: usize, partial_rotary_factor: f64) -> Option<String> {
    if !(partial_rotary_factor > 0.0
        && partial_rotary_factor <= flm_common::spec::FULL_ROTARY_FACTOR)
    {
        return Some(format!(
            "partial_rotary_factor must be in (0, 1], got {partial_rotary_factor}"
        ));
    }
    let rotary_dim = HeadGeometry::of(head_dim, partial_rotary_factor).rotary_dim;
    (rotary_dim < MIN_ROTARY_DIM || !rotary_dim.is_multiple_of(2)).then(|| {
        format!(
            "head_dim {head_dim} x partial_rotary_factor {partial_rotary_factor} rotates \
             {rotary_dim} dims; RoPE needs an even count of at least {MIN_ROTARY_DIM}"
        )
    })
}

/// Apply `LFM3` per-head sigmoid output gate `attn_out[h] *= sigmoid((gate_proj(x))[h])` in-place
/// for a single token (`hidden_size -> num_heads`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `gate_proj` output width or `attn_out` length disagrees with
/// `(num_heads, head_dim)`.
pub(crate) fn apply_head_attn_gate_single(
    gate_proj: Option<&QuantLinear>,
    x: &[f32],
    num_heads: usize,
    head_dim: usize,
    attn_out: &mut [f32],
) -> Result<()> {
    let Some(proj) = gate_proj else {
        return Ok(());
    };
    if proj.out_features != num_heads {
        return Err(Error::InvalidShape(format!(
            "head_attn_gate_proj out_features {} != num_heads {num_heads}",
            proj.out_features
        )));
    }
    let expected_out = num_heads.saturating_mul(head_dim);
    if attn_out.len() != expected_out {
        return Err(Error::InvalidShape(format!(
            "head_attn_gate attn_out len {} != num_heads * head_dim ({expected_out})",
            attn_out.len()
        )));
    }
    let mut gate_logits = vec![ZERO_F32; num_heads];
    proj.forward(x, &mut gate_logits);
    for (head_slice, &logit) in attn_out.chunks_exact_mut(head_dim).zip(gate_logits.iter()) {
        let scale = ONE_F32 / (ONE_F32 + (-logit).exp());
        for val in head_slice.iter_mut() {
            *val *= scale;
        }
    }
    Ok(())
}

/// Apply `LFM3` per-head sigmoid output gate in-place across a contiguous batch of `num_tokens`.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `gate_proj` or slice lengths disagree with batch geometry.
pub(crate) fn apply_head_attn_gate_batch(
    gate_proj: Option<&QuantLinear>,
    x_batch: &[f32],
    num_tokens: usize,
    num_heads: usize,
    head_dim: usize,
    attn_out_batch: &mut [f32],
) -> Result<()> {
    let Some(proj) = gate_proj else {
        return Ok(());
    };
    if proj.out_features != num_heads {
        return Err(Error::InvalidShape(format!(
            "head_attn_gate_proj out_features {} != num_heads {num_heads}",
            proj.out_features
        )));
    }
    let q_dim = num_heads.saturating_mul(head_dim);
    let expected_out = num_tokens.saturating_mul(q_dim);
    if attn_out_batch.len() != expected_out {
        return Err(Error::InvalidShape(format!(
            "head_attn_gate batch attn_out len {} != expected {expected_out}",
            attn_out_batch.len()
        )));
    }
    let mut gate_logits = vec![ZERO_F32; num_tokens.saturating_mul(num_heads)];
    proj.forward_batch(x_batch, num_tokens, &mut gate_logits);
    for (tok_out, tok_gates) in attn_out_batch
        .chunks_exact_mut(q_dim)
        .zip(gate_logits.chunks_exact(num_heads))
    {
        for (head_slice, &logit) in tok_out.chunks_exact_mut(head_dim).zip(tok_gates.iter()) {
            let scale = ONE_F32 / (ONE_F32 + (-logit).exp());
            for val in head_slice.iter_mut() {
                *val *= scale;
            }
        }
    }
    Ok(())
}

pub(super) fn apply_lora_batch(
    proj: &QuantLinear,
    lora: Option<&LoraDelta>,
    x_batch: &[f32],
    out_batch: &mut [f32],
) {
    let Some(lora) = lora else {
        return;
    };
    let (in_dim, out_dim) = (proj.in_features, proj.out_features);
    flm_common::parallel_scoped::scoped_chunks_mut(
        out_batch,
        LORA_BATCH_TOKENS_PER_CHUNK * out_dim,
        |chunk_idx, out_sub| {
            let x_sub = x_batch
                .get(chunk_idx * LORA_BATCH_TOKENS_PER_CHUNK * in_dim..)
                .unwrap_or(&[]);
            for (x_tok, o_tok) in x_sub
                .chunks_exact(in_dim)
                .zip(out_sub.chunks_exact_mut(out_dim))
            {
                lora.apply(x_tok, o_tok);
            }
        },
    );
}

/// Append a single token's K/V entry into `cache` at `pos` without evaluating query attention or
/// mutating any residual hidden state (used by variable-depth early-exit looped layers to keep
/// KV/RoPE positions strictly synchronized across all logical pass slots, `Track L208.C`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if `x` or projection bias lengths mismatch.
pub(super) fn append_kv_only_single(
    gqa: &super::GqaAttention,
    x: &[f32],
    pos: usize,
    cache: &mut super::GqaKvCache,
) -> Result<()> {
    if x.len() != gqa.hidden_size {
        return Err(Error::InvalidShape(format!(
            "GQA append_kv_only input len {} != hidden_size {}",
            x.len(),
            gqa.hidden_size
        )));
    }
    cache.ensure_geometry(gqa.num_kv_heads, gqa.head_dim);
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let mut k = vec![ZERO_F32; kv_dim];
    let mut v = vec![ZERO_F32; kv_dim];
    gqa.k_proj.forward(x, &mut k);
    gqa.v_proj.forward(x, &mut v);
    for (lora, bias, dst) in [
        (&gqa.k_lora, &gqa.k_bias, &mut k),
        (&gqa.v_lora, &gqa.v_bias, &mut v),
    ] {
        if let Some(delta) = lora {
            delta.apply(x, dst);
        }
        if let Some(b) = bias {
            if b.len() != dst.len() {
                return Err(Error::InvalidShape(format!(
                    "GQA KV bias len {} != kv_dim {}",
                    b.len(),
                    dst.len()
                )));
            }
            for (val, &bv) in dst.iter_mut().zip(b.iter()) {
                *val += bv;
            }
        }
    }
    if let Some(ref k_norm) = gqa.k_norm {
        for head in k.chunks_exact_mut(gqa.head_dim) {
            k_norm.forward_inplace(head);
        }
    }
    if let Some(eps) = gqa.v_norm_eps {
        for head in v.chunks_exact_mut(gqa.head_dim) {
            flm_ops::kernels::norm::rmsnorm_no_scale_inplace_cpu(head, eps);
        }
    }
    if gqa.rope_mode == flm_common::GqaRopeMode::Rotary && !gqa.inv_freqs().is_empty() {
        flm_ops::kernels::rope::rope_cpu_table(
            &mut k,
            (1, gqa.num_kv_heads, gqa.head_dim),
            pos,
            gqa.rope_layout(),
            gqa.rope_table(),
        );
    }
    cache.push(&k, &v);
    Ok(())
}
