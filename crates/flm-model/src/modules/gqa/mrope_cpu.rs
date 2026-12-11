//! CPU 3D `M-RoPE` forward evaluation for [`super::GqaAttention`] (`L180.E`).

use flm_common::spec::GqaRopeMode;
use flm_ops::kernels::{
    GqaCausalBatch,
    attention_gqa::GqaParams,
    rope::{
        MROPE_DEFAULT_SECTION, MROPE_ROTARY_DIM, ROPE_THETA, RopeLayout, mrope_cpu_with_freqs,
        mrope_interleaved_cpu, mrope_neox_cpu,
    },
};

use super::{
    ERR_INPUT_DIM_MISMATCH, ERR_OUTPUT_DIM_MISMATCH, GqaAttention, GqaKvCache, KvLayout,
    apply_lora_batch, cache,
};
use crate::modules::linear::QuantLinear;

const U16_DIVISOR_U32: u32 = 65_536;
const U16_DIVISOR_F32: f32 = 65_536.0;
const THETA_EXACT_MATCH_TOL: f64 = 1.0;

#[inline]
fn coord_u32_to_f32(v: u32) -> f32 {
    let hi = match u16::try_from(v.div_euclid(U16_DIVISOR_U32)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(v.rem_euclid(U16_DIVISOR_U32)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * U16_DIVISOR_F32 + f32::from(lo)
}

#[inline]
const fn resolve_effective_sections(sections: [u32; 3]) -> [u32; 3] {
    if sections[0] == 0 && sections[1] == 0 && sections[2] == 0 {
        MROPE_DEFAULT_SECTION
    } else {
        sections
    }
}

#[inline]
fn select_mrope_coord_f32(pair_idx: usize, coord: [u32; 3], sections: [u32; 3]) -> f32 {
    let s0 = sections[0] as usize;
    let s1 = sections[1] as usize;
    let raw = if pair_idx >= s0.saturating_add(s1) {
        coord[2]
    } else if pair_idx >= s0 {
        coord[1]
    } else {
        coord[0]
    };
    coord_u32_to_f32(raw)
}

pub(crate) fn apply_mrope_3d_heads_cpu(
    x: &mut [f32],
    (num_heads, head_dim): (usize, usize),
    layout: RopeLayout,
    (inv_freqs, attention_scaling, rope_theta): (&[f32], f32, f64),
    coord: [u32; 3],
    sections: [u32; 3],
) {
    let half_rotary = inv_freqs.len();
    let rotary_dim = half_rotary.saturating_mul(2);
    if half_rotary == 0 || head_dim < rotary_dim || num_heads == 0 {
        return;
    }
    let eff_sections = resolve_effective_sections(sections);
    if rotary_dim == MROPE_ROTARY_DIM
        && head_dim >= MROPE_ROTARY_DIM
        && (attention_scaling - 1.0).abs() <= f32::EPSILON
    {
        let single_pos = [coord];
        if (rope_theta - ROPE_THETA).abs() <= THETA_EXACT_MATCH_TOL {
            match layout {
                RopeLayout::Interleaved => {
                    mrope_interleaved_cpu(x, 1, num_heads, head_dim, &single_pos, eff_sections);
                }
                RopeLayout::NeoX => {
                    mrope_neox_cpu(x, 1, num_heads, head_dim, &single_pos, eff_sections);
                }
            }
        } else {
            mrope_cpu_with_freqs(
                x,
                (1, num_heads, head_dim),
                layout,
                &single_pos,
                eff_sections,
                Some(inv_freqs),
            );
        }
        return;
    }

    for head_slice in x.chunks_exact_mut(head_dim) {
        match layout {
            RopeLayout::Interleaved => {
                let start = head_dim.saturating_sub(rotary_dim);
                let Some(rope_slice) = head_slice.get_mut(start..head_dim) else {
                    continue;
                };
                for (pair_idx, (pair, &freq)) in rope_slice
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(inv_freqs.iter())
                    .enumerate()
                {
                    let pos = select_mrope_coord_f32(pair_idx, coord, eff_sections);
                    let (sin_raw, cos_raw) = (pos * freq).sin_cos();
                    let cos_v = cos_raw * attention_scaling;
                    let sin_v = sin_raw * attention_scaling;
                    let [v0, v1] = *pair;
                    pair[0] = v0 * cos_v - v1 * sin_v;
                    pair[1] = v0 * sin_v + v1 * cos_v;
                }
            }
            RopeLayout::NeoX => {
                let Some(rope_slice) = head_slice.get_mut(..rotary_dim) else {
                    continue;
                };
                let (x1, x2) = rope_slice.split_at_mut(half_rotary);
                for (pair_idx, ((v1, v2), &freq)) in x1
                    .iter_mut()
                    .zip(x2.iter_mut())
                    .zip(inv_freqs.iter())
                    .enumerate()
                {
                    let pos = select_mrope_coord_f32(pair_idx, coord, eff_sections);
                    let (sin_raw, cos_raw) = (pos * freq).sin_cos();
                    let cos_v = cos_raw * attention_scaling;
                    let sin_v = sin_raw * attention_scaling;
                    let a = *v1;
                    let b = *v2;
                    *v1 = a * cos_v - b * sin_v;
                    *v2 = a * sin_v + b * cos_v;
                }
            }
        }
    }
}

impl GqaAttention {
    fn validate_mrope_batch_args(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        coords: &[[u32; 3]],
        out_batch: &[f32],
    ) -> flm_common::Result<()> {
        if x_batch.len() != num_tokens.saturating_mul(self.hidden_size) {
            return Err(flm_common::Error::InvalidShape(
                ERR_INPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if out_batch.len() != num_tokens.saturating_mul(self.hidden_size) {
            return Err(flm_common::Error::InvalidShape(
                ERR_OUTPUT_DIM_MISMATCH.to_owned(),
            ));
        }
        if coords.len() < num_tokens {
            return Err(flm_common::Error::InvalidShape(format!(
                "GQA M-RoPE coords length ({}) < num_tokens ({num_tokens})",
                coords.len()
            )));
        }
        Ok(())
    }

    /// Batched CPU GQA prefill applying explicit 3D `M-RoPE` coordinates `[t, h, w]` and `sections` (`L180.E`).
    pub(crate) fn forward_batch_mrope(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        (coords, sections): (&[[u32; 3]], [u32; 3]),
        cache: &mut GqaKvCache,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        self.validate_mrope_batch_args(x_batch, num_tokens, coords, out_batch)?;
        if num_tokens == 0 {
            return Ok(());
        }
        cache.ensure_geometry(self.num_kv_heads, self.head_dim);
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q_proj_dim = if self.attn_output_gate {
            q_dim * 2
        } else {
            q_dim
        };
        let to_u32 = |v: usize| {
            u32::try_from(v).map_err(|e| flm_common::Error::InvalidShape(format!("{e}")))
        };
        let base_pos = cache.len();
        let _is_contiguous = !matches!(
            cache.effective_layout(cache.max_seq_len),
            KvLayout::Ring { window, .. }
                if window > 0 && base_pos.saturating_add(num_tokens) > cache.physical_capacity(cache.max_seq_len)
        );
        let batch = GqaCausalBatch {
            params: GqaParams {
                seq_len: 0,
                num_heads: to_u32(self.num_heads)?,
                num_kv_heads: to_u32(self.num_kv_heads)?,
                head_dim: to_u32(self.head_dim)?,
                scale: self.scale,
                softcap: self.softcap,
                sliding_window: to_u32(self.sliding_window)?,
            },
            first_pos: base_pos,
            q_stride: q_proj_dim,
        };

        flm_ops::kernels::attention_gqa_decode::with_prefill_gqa_workspace(
            |ws| -> flm_common::Result<()> {
                ws.resize_qkv(num_tokens, q_proj_dim, kv_dim, q_dim);
                QuantLinear::forward_group(
                    [&self.q_proj, &self.k_proj, &self.v_proj],
                    x_batch,
                    num_tokens,
                    [&mut ws.q_raw_batch, &mut ws.k_batch, &mut ws.v_batch],
                );
                for (p, l, d) in [
                    (&self.q_proj, self.q_lora.as_ref(), &mut ws.q_raw_batch),
                    (&self.k_proj, self.k_lora.as_ref(), &mut ws.k_batch),
                    (&self.v_proj, self.v_lora.as_ref(), &mut ws.v_batch),
                ] {
                    apply_lora_batch(p, l, x_batch, d);
                }

                for (((q_raw_tok, k_tok), v_tok), &coord) in ws
                    .q_raw_batch
                    .chunks_exact_mut(q_proj_dim)
                    .zip(ws.k_batch.chunks_exact_mut(kv_dim))
                    .zip(ws.v_batch.chunks_exact_mut(kv_dim))
                    .zip(coords.iter().take(num_tokens))
                {
                    if let Some(ref b) = self.q_bias {
                        for (val, &bias) in q_raw_tok.iter_mut().zip(b.iter()) {
                            *val += bias;
                        }
                    }
                    if let Some(ref b) = self.k_bias {
                        for (val, &bias) in k_tok.iter_mut().zip(b.iter()) {
                            *val += bias;
                        }
                    }
                    if let Some(ref b) = self.v_bias {
                        for (val, &bias) in v_tok.iter_mut().zip(b.iter()) {
                            *val += bias;
                        }
                    }
                    let (q_tok, _) = q_raw_tok.split_at_mut(q_dim);
                    if let Some(ref q_norm) = self.q_norm {
                        for head in q_tok.chunks_exact_mut(self.head_dim) {
                            q_norm.forward_inplace(head);
                        }
                    }
                    if let Some(ref k_norm) = self.k_norm {
                        for head in k_tok.chunks_exact_mut(self.head_dim) {
                            k_norm.forward_inplace(head);
                        }
                    }
                    if let Some(eps) = self.v_norm_eps {
                        for head in v_tok.chunks_exact_mut(self.head_dim) {
                            flm_ops::kernels::norm::rmsnorm_no_scale_inplace_cpu(head, eps);
                        }
                    }
                    if self.rope_mode == GqaRopeMode::Rotary && !self.inv_freqs().is_empty() {
                        let rope_cfg = (
                            self.inv_freqs(),
                            self.rope_attention_scaling,
                            self.rope_theta,
                        );
                        apply_mrope_3d_heads_cpu(
                            q_tok,
                            (self.num_heads, self.head_dim),
                            self.rope_layout(),
                            rope_cfg,
                            coord,
                            sections,
                        );
                        apply_mrope_3d_heads_cpu(
                            k_tok,
                            (self.num_kv_heads, self.head_dim),
                            self.rope_layout(),
                            rope_cfg,
                            coord,
                            sections,
                        );
                    }
                }

                cache.append_tokens_f32(&ws.k_batch, &ws.v_batch);
                if cache.stored_tokens() == cache.len() && num_tokens > 1 {
                    let k_unpacked;
                    let v_unpacked;
                    let (k_f32_all, v_f32_all): (&[f32], &[f32]) = if !cache.is_paged_only()
                        && cache.gqa_precision() == cache::GqaKvPrecision::F32
                    {
                        (&cache.k, &cache.v)
                    } else {
                        (k_unpacked, v_unpacked) = cache.unpack_kv_f32_parallel();
                        (&k_unpacked, &v_unpacked)
                    };
                    let positions =
                        ws.transpose_keys_parallel(k_f32_all, self.num_kv_heads, self.head_dim)?;
                    ws.eval_causal_gqa_batch(positions, v_f32_all, &batch, self.attn_output_gate)?;
                } else {
                    self.decode_batch_from_cache(
                        &ws.q_raw_batch,
                        num_tokens,
                        base_pos,
                        cache,
                        &mut ws.attn_out_batch,
                    )?;
                }

                self.o_proj
                    .forward_batch(&ws.attn_out_batch, num_tokens, out_batch);
                apply_lora_batch(
                    &self.o_proj,
                    self.o_lora.as_ref(),
                    &ws.attn_out_batch,
                    out_batch,
                );
                Ok(())
            },
        )
    }

    /// Batched CPU GQA shared-KV prefill applying explicit 3D `M-RoPE` coordinates (`L180.E`).
    pub(crate) fn forward_batch_shared_kv_mrope(
        &self,
        x_batch: &[f32],
        num_tokens: usize,
        (coords, sections): (&[[u32; 3]], [u32; 3]),
        shared_cache: &GqaKvCache,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        self.validate_mrope_batch_args(x_batch, num_tokens, coords, out_batch)?;
        if num_tokens == 0 {
            return Ok(());
        }
        let q_dim = self.num_heads * self.head_dim;
        let q_proj_dim = if self.attn_output_gate {
            q_dim * 2
        } else {
            q_dim
        };
        let base_pos = shared_cache.len().saturating_sub(num_tokens);
        flm_ops::kernels::attention_gqa_decode::with_prefill_gqa_workspace(
            |ws| -> flm_common::Result<()> {
                ws.resize_qkv(num_tokens, q_proj_dim, 0, q_dim);
                self.q_proj
                    .forward_batch(x_batch, num_tokens, &mut ws.q_raw_batch);
                apply_lora_batch(
                    &self.q_proj,
                    self.q_lora.as_ref(),
                    x_batch,
                    &mut ws.q_raw_batch,
                );
                for (q_raw_tok, &coord) in ws
                    .q_raw_batch
                    .chunks_exact_mut(q_proj_dim)
                    .zip(coords.iter().take(num_tokens))
                {
                    if let Some(ref b) = self.q_bias {
                        for (val, &bias) in q_raw_tok.iter_mut().zip(b.iter()) {
                            *val += bias;
                        }
                    }
                    let (q_tok, _) = q_raw_tok.split_at_mut(q_dim);
                    if let Some(ref q_norm) = self.q_norm {
                        for head in q_tok.chunks_exact_mut(self.head_dim) {
                            q_norm.forward_inplace(head);
                        }
                    }
                    if self.rope_mode == GqaRopeMode::Rotary && !self.inv_freqs().is_empty() {
                        apply_mrope_3d_heads_cpu(
                            q_tok,
                            (self.num_heads, self.head_dim),
                            self.rope_layout(),
                            (
                                self.inv_freqs(),
                                self.rope_attention_scaling,
                                self.rope_theta,
                            ),
                            coord,
                            sections,
                        );
                    }
                }
                self.decode_batch_from_cache(
                    &ws.q_raw_batch,
                    num_tokens,
                    base_pos,
                    shared_cache,
                    &mut ws.attn_out_batch,
                )?;
                self.o_proj
                    .forward_batch(&ws.attn_out_batch, num_tokens, out_batch);
                apply_lora_batch(
                    &self.o_proj,
                    self.o_lora.as_ref(),
                    &ws.attn_out_batch,
                    out_batch,
                );
                Ok(())
            },
        )
    }
}
