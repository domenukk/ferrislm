//! KDA, Qwen linear-attention, and contiguous head-block quantized projection loaders.

use std::sync::Arc;

use flm_common::Result;
use flm_safetensors::SafeTensors;
use gpu_compute::{ComputeDevice, TypedBuffer};

use super::{
    super::{
        constants::{
            MAX_EXPANDED_HOST_COPY_WORDS, PREFIX_ATTN, PREFIX_LANGUAGE_MODEL_LAYERS, PREFIX_LAYERS,
            PREFIX_MODEL_LANGUAGE_MODEL_LAYERS, PREFIX_QWEN_LINEAR_ATTN, PROJ_B, PROJ_F, PROJ_G,
            PROJ_IN_A, PROJ_IN_B, PROJ_IN_QKV, PROJ_IN_Z, PROJ_K, PROJ_O, PROJ_OUT, PROJ_Q, PROJ_V,
            SUFFIX_A_LOG, SUFFIX_BIASES, SUFFIX_CONV1D_WEIGHT, SUFFIX_DT_BIAS, SUFFIX_K_CONV,
            SUFFIX_LINEAR_NORM_WEIGHT, SUFFIX_O_NORM, SUFFIX_Q_CONV, SUFFIX_SCALES, SUFFIX_V_CONV,
            SUFFIX_WEIGHT,
        },
        qwen_linear::{
            FUSED_QK_BLOCKS, QwenLinearAttnLayout, qwen_linear_prefix_for, read_qwen_linear_layout,
        },
        tensors::{load_bf16_vec, load_quant_linear_with_context, load_rmsnorm},
    },
    maybe_repack_resident_quant_linear, sibling_upload_ctx,
};
use crate::{
    constants::{KDA_HEAD_DIM, KDA_PROJ_DIM, NIBBLES_PER_U32, NUM_ATTENTION_HEADS},
    modules::{
        kda::{KdaAttention, KdaCpuWeights, KdaProjections},
        linear::{QuantBuffer, QuantLinear, RepackedTiles},
    },
};

const GATE_INTERLEAVE_FACTOR: usize = 2;
const SINGLE_ROW_PER_HEAD: usize = 1;
const SINGLE_REPEAT: usize = 1;

fn load_kda_projections(
    st: &Arc<SafeTensors>,
    l: usize,
    (hidden, proj_dim, num_heads, quant_gs): (usize, usize, usize, usize),
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<KdaProjections> {
    let prefix = format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}");
    let sib_ctx = sibling_upload_ctx(context);
    let load = |name, in_f, out_f, up_ctx| {
        let ql = load_quant_linear_with_context(
            st,
            &format!("{prefix}{name}"),
            in_f,
            out_f,
            quant_gs,
            up_ctx,
        )?;
        maybe_repack_resident_quant_linear(ql, context)
    };

    Ok(KdaProjections {
        q_proj: load(PROJ_Q, hidden, proj_dim, sib_ctx)?,
        k_proj: load(PROJ_K, hidden, proj_dim, sib_ctx)?,
        v_proj: load(PROJ_V, hidden, proj_dim, sib_ctx)?,
        f_proj: load(PROJ_F, hidden, proj_dim, sib_ctx)?,
        b_proj: load(PROJ_B, hidden, num_heads, sib_ctx)?,
        g_proj: load(PROJ_G, hidden, proj_dim, sib_ctx)?,
        o_proj: load(PROJ_O, proj_dim, hidden, context)?,
    })
}

fn load_kda_weights(
    st: &SafeTensors,
    l: usize,
    head_dim: usize,
    eps: f32,
) -> Result<KdaCpuWeights> {
    let prefix = format!("{PREFIX_LAYERS}{l}{PREFIX_ATTN}");
    let q_conv = load_bf16_vec(st, &format!("{prefix}{SUFFIX_Q_CONV}"))?;
    let k_conv = load_bf16_vec(st, &format!("{prefix}{SUFFIX_K_CONV}"))?;
    let v_conv = load_bf16_vec(st, &format!("{prefix}{SUFFIX_V_CONV}"))?;
    let a_log = load_bf16_vec(st, &format!("{prefix}{SUFFIX_A_LOG}"))?;
    let dt_bias = load_bf16_vec(st, &format!("{prefix}{SUFFIX_DT_BIAS}"))?;
    let o_norm = load_rmsnorm(st, &format!("{prefix}{SUFFIX_O_NORM}"), head_dim, eps)?;

    Ok(KdaCpuWeights {
        q_conv_weight: q_conv,
        k_conv_weight: k_conv,
        v_conv_weight: v_conv,
        a_log,
        dt_bias,
        o_norm,
    })
}

/// The three buffers that make up one quantised matrix in a checkpoint.
struct QuantTriple {
    weights: QuantBuffer<u32>,
    scales: QuantBuffer<half::bf16>,
    biases: QuantBuffer<half::bf16>,
}

impl QuantTriple {
    /// Borrow the `weight`/`scales`/`biases` trio stored under `prefix`.
    fn load(st: &Arc<SafeTensors>, prefix: &str) -> Result<Self> {
        Ok(Self {
            weights: QuantBuffer::from_safetensors(st, &format!("{prefix}{SUFFIX_WEIGHT}"))?,
            scales: QuantBuffer::from_safetensors_float(st, &format!("{prefix}{SUFFIX_SCALES}"))?,
            biases: QuantBuffer::from_safetensors_float(st, &format!("{prefix}{SUFFIX_BIASES}"))?,
        })
    }

    fn advise_dontneed(&self) {
        self.weights.advise_range_dontneed();
        self.scales.advise_range_dontneed();
        self.biases.advise_range_dontneed();
    }
}

/// How many elements each row of a quantised matrix occupies in each of its three buffers.
#[derive(Debug, Clone, Copy)]
struct QuantRowGeometry {
    /// Packed nibble words per row.
    words_per_row: usize,
    /// Quantisation groups per row, i.e. scale and bias entries per row.
    groups_per_row: usize,
}

impl QuantRowGeometry {
    /// Geometry of a matrix with `in_features` columns quantised in `group_size` groups.
    #[must_use]
    const fn new(in_features: usize, group_size: usize) -> Self {
        Self {
            words_per_row: in_features.div_euclid(NIBBLES_PER_U32),
            groups_per_row: in_features.div_euclid(group_size),
        }
    }

    /// Validate `triple` holds exactly `rows` rows and borrow its flat contiguous buffers.
    fn borrow_rows<'a>(
        self,
        label: &str,
        rows: usize,
        triple: &'a QuantTriple,
    ) -> Result<BorrowedQuantRows<'a>> {
        let check = |part: &str, actual: usize, per_row: usize| -> Result<()> {
            let expected = rows.saturating_mul(per_row);
            if actual == expected {
                Ok(())
            } else {
                Err(flm_common::Error::Tensor(format!(
                    "{label} {part} length mismatch: expected {expected}, got {actual}"
                )))
            }
        };
        check(SUFFIX_WEIGHT, triple.weights.len(), self.words_per_row)?;
        check(SUFFIX_SCALES, triple.scales.len(), self.groups_per_row)?;
        check(SUFFIX_BIASES, triple.biases.len(), self.groups_per_row)?;
        Ok(BorrowedQuantRows {
            weights: triple.weights.as_slice(),
            scales: triple.scales.as_slice(),
            biases: triple.biases.as_slice(),
            geometry: self,
        })
    }
}

/// A contiguous run of head blocks to copy out of a matrix, each emitted `repeats` times.
#[derive(Debug, Clone, Copy)]
struct HeadBlocks {
    /// Index of the first row of the first head block.
    start_row: usize,
    /// Number of consecutive head blocks to copy.
    heads: usize,
    /// Rows occupied by one head block.
    rows_per_head: usize,
    /// How many times each head block is emitted.
    repeats: usize,
}

impl HeadBlocks {
    /// Number of rows this selection produces.
    #[must_use]
    const fn output_rows(self) -> usize {
        self.heads
            .saturating_mul(self.rows_per_head)
            .saturating_mul(self.repeats)
    }
}

/// Copy contiguous head blocks `sel` selects from flat row-major `flat` (`row_stride` elements per row) into `out`.
fn replicate_head_blocks<T: Copy>(
    flat: &[T],
    row_stride: usize,
    sel: HeadBlocks,
    out: &mut Vec<T>,
) -> Result<()> {
    if row_stride == 0 || sel.rows_per_head == 0 {
        return Ok(());
    }
    let block_elems = sel.rows_per_head.saturating_mul(row_stride);
    for head in 0..sel.heads {
        let head_start = sel
            .start_row
            .saturating_add(head.saturating_mul(sel.rows_per_head));
        let elem_start = head_start.saturating_mul(row_stride);
        let elem_end = elem_start.saturating_add(block_elems);
        let src = flat.get(elem_start..elem_end).ok_or_else(|| {
            flm_common::Error::Tensor(format!(
                "head block [{elem_start}..{elem_end}] out of bounds for slice length {}",
                flat.len()
            ))
        })?;
        for _copy in 0..sel.repeats {
            out.extend_from_slice(src);
        }
    }
    Ok(())
}

/// A quantised matrix borrowed as flat contiguous buffers from the mapped checkpoint.
struct BorrowedQuantRows<'a> {
    weights: &'a [u32],
    scales: &'a [half::bf16],
    biases: &'a [half::bf16],
    geometry: QuantRowGeometry,
}

impl BorrowedQuantRows<'_> {
    /// Materialise the head blocks `sel` selects as a standalone quantised matrix.
    fn replicate(&self, sel: HeadBlocks) -> Result<ExpandedQuant> {
        let rows = sel.output_rows();
        let mut out = ExpandedQuant {
            weights: Vec::with_capacity(rows.saturating_mul(self.geometry.words_per_row)),
            scales: Vec::with_capacity(rows.saturating_mul(self.geometry.groups_per_row)),
            biases: Vec::with_capacity(rows.saturating_mul(self.geometry.groups_per_row)),
        };
        replicate_head_blocks(
            self.weights,
            self.geometry.words_per_row,
            sel,
            &mut out.weights,
        )?;
        replicate_head_blocks(
            self.scales,
            self.geometry.groups_per_row,
            sel,
            &mut out.scales,
        )?;
        replicate_head_blocks(
            self.biases,
            self.geometry.groups_per_row,
            sel,
            &mut out.biases,
        )?;
        Ok(out)
    }
}

/// An owned quantised matrix assembled from replicated checkpoint rows.
struct ExpandedQuant {
    weights: Vec<u32>,
    scales: Vec<half::bf16>,
    biases: Vec<half::bf16>,
}

fn quant_linear_from_expanded(
    in_features: usize,
    out_features: usize,
    group_size: usize,
    matrix: ExpandedQuant,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<QuantLinear> {
    let ExpandedQuant {
        weights: w_q,
        scales,
        biases,
    } = matrix;
    let expected_words = out_features * in_features.div_euclid(NIBBLES_PER_U32);
    let expected_groups = out_features * in_features.div_euclid(group_size);
    if w_q.len() != expected_words {
        return Err(flm_common::Error::Tensor(format!(
            "Weights length mismatch: expected {expected_words}, got {}",
            w_q.len()
        )));
    }
    if scales.len() != expected_groups {
        return Err(flm_common::Error::Tensor(format!(
            "Scales length mismatch: expected {expected_groups}, got {}",
            scales.len()
        )));
    }
    if biases.len() != expected_groups {
        return Err(flm_common::Error::Tensor(format!(
            "Biases length mismatch: expected {expected_groups}, got {}",
            biases.len()
        )));
    }

    let cpu_target =
        context.is_none_or(|ctx| matches!(ctx.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu));
    if cpu_target
        && flm_quant::cpu_repack_enabled()
        && in_features.is_multiple_of(flm_quant::Q8_BLOCK_ELEMS)
        && group_size.is_multiple_of(flm_quant::Q8_BLOCK_ELEMS)
    {
        let resident_bytes = (w_q.len() * size_of::<u32>()
            + (scales.len() + biases.len()) * size_of::<half::bf16>())
            as u64;
        let tile = flm_quant::repack_q4_tile_4x8(&flm_quant::QuantizedMatrix::from_dims(
            &w_q,
            &scales,
            &biases,
            out_features,
            in_features,
            group_size,
        ))
        .map_err(|err| flm_common::Error::Quant(err.to_string()))?;
        flm_quant::increment_repacked_layout_count();
        if context.is_none() {
            super::super::host_resident::note_materialized(resident_bytes);
        }
        return Ok(QuantLinear::from_repacked_tiles(
            RepackedTiles::Affine4Bf16(tile),
        ));
    }
    let keep_host_copy = expected_words <= MAX_EXPANDED_HOST_COPY_WORDS;
    let (w_buf, device_weights) = match context {
        Some(ctx)
            if !(matches!(ctx.caps().kind_hint, gpu_compute::DeviceKindHint::Cpu)
                || keep_host_copy) =>
        {
            let w_bytes = bytemuck::cast_slice(&w_q);
            let buf = TypedBuffer::<u32>::storage_from_bytes(ctx, w_bytes)
                .map_err(|err| flm_common::Error::Compute(err.to_string()))?;
            let host_buf = if keep_host_copy {
                QuantBuffer::Owned(w_q.into())
            } else {
                drop(w_q);
                QuantBuffer::DeviceUploaded {
                    len: expected_words,
                }
            };
            (host_buf, Some(Arc::new(buf)))
        }
        Some(_) | None => (QuantBuffer::Owned(w_q.into()), None),
    };

    maybe_repack_resident_quant_linear(
        QuantLinear::from_buffers(
            in_features,
            out_features,
            group_size,
            w_buf,
            QuantBuffer::Owned(scales.into()),
            QuantBuffer::Owned(biases.into()),
            device_weights,
        ),
        context,
    )
}

fn copy_row_range<T: Copy>(
    src: &[T],
    row_start: usize,
    row_count: usize,
    row_stride: usize,
    dst: &mut Vec<T>,
) -> Result<()> {
    let elem_start = row_start.saturating_mul(row_stride);
    let elem_end = elem_start.saturating_add(row_count.saturating_mul(row_stride));
    let slice = src.get(elem_start..elem_end).ok_or_else(|| {
        flm_common::Error::Tensor(format!(
            "row block [{row_start}..{}] out of bounds (elem_end={elem_end}, len={})",
            row_start.saturating_add(row_count),
            src.len()
        ))
    })?;
    dst.extend_from_slice(slice);
    Ok(())
}

pub(crate) fn load_quant_linear_deinterleaved_gate(
    st: &Arc<SafeTensors>,
    prefix: &str,
    in_features: usize,
    num_heads: usize,
    head_dim: usize,
    quant_gs: usize,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<QuantLinear> {
    if let Some(native) = super::super::affine_bits::try_load_native_deinterleaved_gate(
        st,
        prefix,
        (in_features, num_heads, head_dim, quant_gs),
    )? {
        return Ok(native);
    }
    let total_rows = num_heads
        .saturating_mul(head_dim)
        .saturating_mul(GATE_INTERLEAVE_FACTOR);
    let w_name = format!("{prefix}{SUFFIX_WEIGHT}");
    let s_name = format!("{prefix}{SUFFIX_SCALES}");
    if st.desc(&s_name).is_none() {
        let full = super::super::tensors::load_tensor_as_f32(st.as_ref(), &w_name)?;
        let expected_elems = total_rows.saturating_mul(in_features);
        if full.len() != expected_elems {
            return Err(flm_common::Error::Tensor(format!(
                "Float gated q_proj '{w_name}' len {} != expected {expected_elems}",
                full.len()
            )));
        }
        let mut deinterleaved = Vec::with_capacity(expected_elems);
        let head_stride = head_dim.saturating_mul(GATE_INTERLEAVE_FACTOR);
        for offset in [0, head_dim] {
            for head in 0..num_heads {
                let start_row = head.saturating_mul(head_stride).saturating_add(offset);
                copy_row_range(&full, start_row, head_dim, in_features, &mut deinterleaved)?;
            }
        }
        let gs = quant_gs.min(in_features).max(NIBBLES_PER_U32);
        let q4 = flm_quant::quantize_affine4(
            &deinterleaved,
            total_rows,
            in_features,
            gs,
            flm_quant::Estimator::RoundToNearest,
        )?;
        let expanded = ExpandedQuant {
            weights: q4.w_q,
            scales: q4.scales.into_iter().map(half::bf16::from_f32).collect(),
            biases: q4.biases.into_iter().map(half::bf16::from_f32).collect(),
        };
        return quant_linear_from_expanded(in_features, total_rows, gs, expanded, context);
    }
    let geometry = QuantRowGeometry::new(in_features, quant_gs);
    let triple = QuantTriple::load(st, prefix)?;
    let borrowed = geometry.borrow_rows(prefix, total_rows, &triple)?;

    let mut out = ExpandedQuant {
        weights: Vec::with_capacity(total_rows.saturating_mul(geometry.words_per_row)),
        scales: Vec::with_capacity(total_rows.saturating_mul(geometry.groups_per_row)),
        biases: Vec::with_capacity(total_rows.saturating_mul(geometry.groups_per_row)),
    };

    let head_stride = head_dim.saturating_mul(GATE_INTERLEAVE_FACTOR);
    for offset in [0, head_dim] {
        for head in 0..num_heads {
            let block_start = head.saturating_mul(head_stride).saturating_add(offset);
            copy_row_range(
                borrowed.weights,
                block_start,
                head_dim,
                geometry.words_per_row,
                &mut out.weights,
            )?;
            copy_row_range(
                borrowed.scales,
                block_start,
                head_dim,
                geometry.groups_per_row,
                &mut out.scales,
            )?;
            copy_row_range(
                borrowed.biases,
                block_start,
                head_dim,
                geometry.groups_per_row,
                &mut out.biases,
            )?;
        }
    }

    triple.advise_dontneed();
    drop(triple);
    quant_linear_from_expanded(in_features, total_rows, quant_gs, out, context)
}

#[must_use]
pub(crate) fn is_qwen_linear_attention(st: &SafeTensors, l: usize) -> bool {
    let name = format!("{PREFIX_LAYERS}{l}{PREFIX_QWEN_LINEAR_ATTN}{PROJ_IN_QKV}{SUFFIX_WEIGHT}");
    let lm_name = format!(
        "{PREFIX_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_QWEN_LINEAR_ATTN}{PROJ_IN_QKV}{SUFFIX_WEIGHT}"
    );
    let q4_name = format!(
        "{PREFIX_MODEL_LANGUAGE_MODEL_LAYERS}{l}{PREFIX_QWEN_LINEAR_ATTN}{PROJ_IN_QKV}{SUFFIX_WEIGHT}"
    );
    st.desc(&name).is_some() || st.desc(&lm_name).is_some() || st.desc(&q4_name).is_some()
}

fn load_kda_projections_qwen(
    st: &Arc<SafeTensors>,
    layer_idx: usize,
    (hidden, quant_gs): (usize, usize),
    layout: QwenLinearAttnLayout,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<KdaProjections> {
    let prefix = qwen_linear_prefix_for(st.as_ref(), layer_idx);
    let geometry = QuantRowGeometry::new(hidden, quant_gs);
    let expanded_rows = layout.expanded_rows();
    let expanded =
        |matrix| quant_linear_from_expanded(hidden, expanded_rows, quant_gs, matrix, context);
    let sib_ctx = sibling_upload_ctx(context);
    let stored = |name: &str, out_features| {
        let ql = load_quant_linear_with_context(
            st,
            &format!("{prefix}{name}"),
            hidden,
            out_features,
            quant_gs,
            sib_ctx,
        )?;
        maybe_repack_resident_quant_linear(ql, context)
    };

    let qkv_prefix = format!("{prefix}{PROJ_IN_QKV}");
    let q_sel = super::super::affine_bits::RowBlockSel {
        start_row: 0,
        heads: layout.key_heads(),
        rows_per_head: layout.head_dim(),
        repeats: layout.expand_factor(),
    };
    let k_sel = super::super::affine_bits::RowBlockSel {
        start_row: layout.stored_qk_rows(),
        heads: layout.key_heads(),
        rows_per_head: layout.head_dim(),
        repeats: layout.expand_factor(),
    };
    let v_sel = super::super::affine_bits::RowBlockSel {
        start_row: layout.value_block_start(),
        heads: layout.value_heads(),
        rows_per_head: layout.head_dim(),
        repeats: SINGLE_REPEAT,
    };
    let [q_proj, k_proj, v_proj] = if let Some(projs) =
        super::super::affine_bits::try_load_native_row_sliced_projs(
            st,
            &qkv_prefix,
            (hidden, layout.fused_rows(), quant_gs),
            [q_sel, k_sel, v_sel],
        )? {
        projs
    } else if st.desc(&format!("{qkv_prefix}{SUFFIX_SCALES}")).is_none() {
        let full = super::super::tensors::load_tensor_as_f32(
            st.as_ref(),
            &format!("{qkv_prefix}{SUFFIX_WEIGHT}"),
        )?;
        let gs = quant_gs.min(hidden).max(NIBBLES_PER_U32);
        let replicate_float = |sel: HeadBlocks| -> Result<QuantLinear> {
            let mut rows_f32 = Vec::with_capacity(sel.output_rows().saturating_mul(hidden));
            replicate_head_blocks(&full, hidden, sel, &mut rows_f32)?;
            let q4 = flm_quant::quantize_affine4(
                &rows_f32,
                sel.output_rows(),
                hidden,
                gs,
                flm_quant::Estimator::RoundToNearest,
            )?;
            quant_linear_from_expanded(
                hidden,
                sel.output_rows(),
                gs,
                ExpandedQuant {
                    weights: q4.w_q,
                    scales: q4.scales.into_iter().map(half::bf16::from_f32).collect(),
                    biases: q4.biases.into_iter().map(half::bf16::from_f32).collect(),
                },
                context,
            )
        };
        let stored_qk = |start_row| HeadBlocks {
            start_row,
            heads: layout.key_heads(),
            rows_per_head: layout.head_dim(),
            repeats: layout.expand_factor(),
        };
        let q_p = replicate_float(stored_qk(0))?;
        let k_p = replicate_float(stored_qk(layout.stored_qk_rows()))?;
        let v_p = replicate_float(HeadBlocks {
            start_row: layout.value_block_start(),
            heads: layout.value_heads(),
            rows_per_head: layout.head_dim(),
            repeats: SINGLE_REPEAT,
        })?;
        [q_p, k_p, v_p]
    } else {
        let qkv = QuantTriple::load(st, &qkv_prefix)?;
        let qkv_rows = geometry.borrow_rows(PROJ_IN_QKV, layout.fused_rows(), &qkv)?;
        let stored_qk = |start_row| HeadBlocks {
            start_row,
            heads: layout.key_heads(),
            rows_per_head: layout.head_dim(),
            repeats: layout.expand_factor(),
        };
        let q_p = expanded(qkv_rows.replicate(stored_qk(0))?)?;
        let k_p = expanded(qkv_rows.replicate(stored_qk(layout.stored_qk_rows()))?)?;
        let v_mat = qkv_rows.replicate(HeadBlocks {
            start_row: layout.value_block_start(),
            heads: layout.value_heads(),
            rows_per_head: layout.head_dim(),
            repeats: SINGLE_REPEAT,
        })?;
        qkv.advise_dontneed();
        drop(qkv);
        let v_p = expanded(v_mat)?;
        [q_p, k_p, v_p]
    };

    // `in_proj_a` holds one forget-gate row per head; the module wants one per head channel.
    let proj_a_prefix = format!("{prefix}{PROJ_IN_A}");
    let f_sel = super::super::affine_bits::RowBlockSel {
        start_row: 0,
        heads: layout.value_heads(),
        rows_per_head: SINGLE_ROW_PER_HEAD,
        repeats: SINGLE_REPEAT,
    };
    let f_proj = if let Some([f_p]) = super::super::affine_bits::try_load_native_row_sliced_projs(
        st,
        &proj_a_prefix,
        (hidden, layout.value_heads(), quant_gs),
        [f_sel],
    )? {
        f_p
    } else if st
        .desc(&format!("{proj_a_prefix}{SUFFIX_SCALES}"))
        .is_none()
    {
        let full = super::super::tensors::load_tensor_as_f32(
            st.as_ref(),
            &format!("{proj_a_prefix}{SUFFIX_WEIGHT}"),
        )?;
        let gs = quant_gs.min(hidden).max(NIBBLES_PER_U32);
        let mut rows_f32 = Vec::with_capacity(expanded_rows.saturating_mul(hidden));
        replicate_head_blocks(
            &full,
            hidden,
            HeadBlocks {
                start_row: 0,
                heads: layout.value_heads(),
                rows_per_head: SINGLE_ROW_PER_HEAD,
                repeats: layout.head_dim(),
            },
            &mut rows_f32,
        )?;
        let q4 = flm_quant::quantize_affine4(
            &rows_f32,
            expanded_rows,
            hidden,
            gs,
            flm_quant::Estimator::RoundToNearest,
        )?;
        quant_linear_from_expanded(
            hidden,
            expanded_rows,
            gs,
            ExpandedQuant {
                weights: q4.w_q,
                scales: q4.scales.into_iter().map(half::bf16::from_f32).collect(),
                biases: q4.biases.into_iter().map(half::bf16::from_f32).collect(),
            },
            context,
        )?
    } else {
        let proj_a = QuantTriple::load(st, &proj_a_prefix)?;
        let proj_a_rows = geometry.borrow_rows(PROJ_IN_A, layout.value_heads(), &proj_a)?;
        let f_mat = proj_a_rows.replicate(HeadBlocks {
            start_row: 0,
            heads: layout.value_heads(),
            rows_per_head: SINGLE_ROW_PER_HEAD,
            repeats: layout.head_dim(),
        })?;
        proj_a.advise_dontneed();
        drop(proj_a);
        expanded(f_mat)?
    };

    Ok(KdaProjections {
        q_proj,
        k_proj,
        v_proj,
        f_proj,
        b_proj: stored(PROJ_IN_B, layout.value_heads())?,
        g_proj: stored(PROJ_IN_Z, expanded_rows)?,
        o_proj: maybe_repack_resident_quant_linear(
            load_quant_linear_with_context(
                st,
                &format!("{prefix}{PROJ_OUT}"),
                expanded_rows,
                hidden,
                quant_gs,
                context,
            )?,
            context,
        )?,
    })
}

/// Expand the per-head depthwise convolution weights of a Qwen linear-attention layer.
///
/// `conv1d.weight` stores one kernel per fused projection row: first the query heads, then the
/// key heads, then the value heads. Query and key heads are replicated to the value head count
/// exactly as their projections are.
fn expand_qwen_conv_weights(
    conv1d: &[f32],
    layout: QwenLinearAttnLayout,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let expected = layout
        .fused_rows()
        .saturating_mul(layout.conv_kernel_size());
    if conv1d.len() != expected {
        return Err(flm_common::Error::Tensor(format!(
            "{SUFFIX_CONV1D_WEIGHT} length mismatch: expected {expected}, got {}",
            conv1d.len()
        )));
    }
    let stride = layout.conv_floats_per_head();
    let expand = |sel: HeadBlocks| -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(sel.output_rows().saturating_mul(stride));
        replicate_head_blocks(conv1d, stride, sel, &mut out)?;
        Ok(out)
    };
    let qk = |start_row| HeadBlocks {
        start_row,
        heads: layout.key_heads(),
        rows_per_head: SINGLE_ROW_PER_HEAD,
        repeats: layout.expand_factor(),
    };
    Ok((
        expand(qk(0))?,
        expand(qk(layout.key_heads()))?,
        expand(HeadBlocks {
            start_row: layout.key_heads().saturating_mul(FUSED_QK_BLOCKS),
            heads: layout.value_heads(),
            rows_per_head: SINGLE_ROW_PER_HEAD,
            repeats: SINGLE_REPEAT,
        })?,
    ))
}

const SPLIT_CONV_CANDIDATES: [(&str, &str, &str); 2] = [
    ("conv1d_q.weight", "conv1d_k.weight", "conv1d_v.weight"),
    ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"),
];

fn find_split_conv_names(st: &SafeTensors, prefix: &str) -> Option<(String, String, String)> {
    for &(qs, ks, vs) in &SPLIT_CONV_CANDIDATES {
        let qn = format!("{prefix}{qs}");
        let kn = format!("{prefix}{ks}");
        let vn = format!("{prefix}{vs}");
        if st.desc(&qn).is_some() && st.desc(&kn).is_some() && st.desc(&vn).is_some() {
            return Some((qn, kn, vn));
        }
    }
    None
}

fn read_qwen_linear_layout_or_split(st: &SafeTensors, l: usize) -> Result<QwenLinearAttnLayout> {
    let prefix = qwen_linear_prefix_for(st, l);
    if st
        .desc(&format!("{prefix}{SUFFIX_CONV1D_WEIGHT}"))
        .is_some()
    {
        return read_qwen_linear_layout(st, l);
    }
    let Some((_, _, vn)) = find_split_conv_names(st, &prefix) else {
        return read_qwen_linear_layout(st, l);
    };
    let qkv_name = format!("{prefix}{PROJ_IN_QKV}{SUFFIX_WEIGHT}");
    let qkv_desc = st
        .desc(&qkv_name)
        .ok_or_else(|| flm_common::Error::MissingTensor(qkv_name.clone()))?;
    let fused_rows = *qkv_desc
        .shape
        .as_slice()
        .first()
        .ok_or_else(|| flm_common::Error::InvalidShape(format!("'{qkv_name}' has rank 0")))?;
    let a_log_name = format!("{prefix}{SUFFIX_A_LOG}");
    let value_heads = st
        .desc(&a_log_name)
        .ok_or(flm_common::Error::MissingTensor(a_log_name))?
        .shape
        .numel()?;
    let norm_name = format!("{prefix}{SUFFIX_LINEAR_NORM_WEIGHT}");
    let head_dim = st
        .desc(&norm_name)
        .ok_or(flm_common::Error::MissingTensor(norm_name))?
        .shape
        .numel()?;
    let v_conv_elems = st
        .desc(&vn)
        .ok_or_else(|| flm_common::Error::MissingTensor(vn.clone()))?
        .shape
        .numel()?;
    let v_rows = value_heads.saturating_mul(head_dim);
    if v_rows == 0 || !v_conv_elems.is_multiple_of(v_rows) {
        return Err(flm_common::Error::InvalidShape(format!(
            "split conv '{vn}' elements {v_conv_elems} not divisible by v_rows {v_rows}"
        )));
    }
    let kernel_size = v_conv_elems.div_euclid(v_rows);
    QwenLinearAttnLayout::from_dims(fused_rows, value_heads, head_dim, kernel_size)
}

fn expand_single_split_conv(
    raw: &[f32],
    expected_heads: usize,
    expand_factor: usize,
    head_dim: usize,
    kernel_size: usize,
    name: &str,
) -> Result<Vec<f32>> {
    let stride = head_dim.saturating_mul(kernel_size);
    let stored_elems = expected_heads.saturating_mul(stride);
    let expanded_elems = stored_elems.saturating_mul(expand_factor);
    if raw.len() == expanded_elems {
        return Ok(raw.to_vec());
    }
    if raw.len() != stored_elems {
        return Err(flm_common::Error::InvalidShape(format!(
            "split conv '{name}' len {} != stored {stored_elems} or expanded {expanded_elems}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(expanded_elems);
    replicate_head_blocks(
        raw,
        stride,
        HeadBlocks {
            start_row: 0,
            heads: expected_heads,
            rows_per_head: SINGLE_ROW_PER_HEAD,
            repeats: expand_factor,
        },
        &mut out,
    )?;
    Ok(out)
}

fn load_kda_weights_qwen(
    st: &SafeTensors,
    l: usize,
    eps: f32,
    layout: QwenLinearAttnLayout,
) -> Result<KdaCpuWeights> {
    let prefix = qwen_linear_prefix_for(st, l);
    let (q_conv_weight, k_conv_weight, v_conv_weight) =
        if let Some((qn, kn, vn)) = find_split_conv_names(st, &prefix) {
            let q_raw = load_bf16_vec(st, &qn)?;
            let k_raw = load_bf16_vec(st, &kn)?;
            let v_raw = load_bf16_vec(st, &vn)?;
            (
                expand_single_split_conv(
                    &q_raw,
                    layout.key_heads(),
                    layout.expand_factor(),
                    layout.head_dim(),
                    layout.conv_kernel_size(),
                    &qn,
                )?,
                expand_single_split_conv(
                    &k_raw,
                    layout.key_heads(),
                    layout.expand_factor(),
                    layout.head_dim(),
                    layout.conv_kernel_size(),
                    &kn,
                )?,
                expand_single_split_conv(
                    &v_raw,
                    layout.value_heads(),
                    SINGLE_REPEAT,
                    layout.head_dim(),
                    layout.conv_kernel_size(),
                    &vn,
                )?,
            )
        } else {
            let conv1d = load_bf16_vec(st, &format!("{prefix}{SUFFIX_CONV1D_WEIGHT}"))?;
            expand_qwen_conv_weights(&conv1d, layout)?
        };

    let heads = layout.value_heads();
    let a_log = load_bf16_vec(st, &format!("{prefix}{SUFFIX_A_LOG}"))?;
    if a_log.len() != heads {
        return Err(flm_common::Error::Tensor(format!(
            "{SUFFIX_A_LOG} length mismatch: expected {heads}, got {}",
            a_log.len()
        )));
    }

    // `dt_bias` is stored per head; the module wants one entry per head channel.
    let dt_bias_per_head = load_bf16_vec(st, &format!("{prefix}{SUFFIX_DT_BIAS}"))?;
    if dt_bias_per_head.len() != heads {
        return Err(flm_common::Error::Tensor(format!(
            "{SUFFIX_DT_BIAS} length mismatch: expected {heads}, got {}",
            dt_bias_per_head.len()
        )));
    }
    let mut dt_bias = Vec::with_capacity(layout.expanded_rows());
    replicate_head_blocks(
        &dt_bias_per_head,
        SINGLE_ROW_PER_HEAD,
        HeadBlocks {
            start_row: 0,
            heads,
            rows_per_head: SINGLE_ROW_PER_HEAD,
            repeats: layout.head_dim(),
        },
        &mut dt_bias,
    )?;

    let o_norm = load_rmsnorm(
        st,
        &format!("{prefix}{SUFFIX_LINEAR_NORM_WEIGHT}"),
        layout.head_dim(),
        eps,
    )?;

    Ok(KdaCpuWeights {
        q_conv_weight,
        k_conv_weight,
        v_conv_weight,
        a_log,
        dt_bias,
        o_norm,
    })
}

pub(crate) fn load_kda(
    st: &Arc<SafeTensors>,
    l: usize,
    hidden: usize,
    quant_gs: usize,
    eps: f32,
    kda_spec: Option<&flm_common::KdaSpec>,
    context: Option<&Arc<dyn ComputeDevice>>,
) -> Result<KdaAttention> {
    let (proj_dim, head_dim, num_heads) = match kda_spec {
        Some(k) => (k.conv_dim, k.head_dim, k.num_heads.get()),
        None => (KDA_PROJ_DIM, KDA_HEAD_DIM, NUM_ATTENTION_HEADS),
    };
    if is_qwen_linear_attention(st, l) {
        let layout = read_qwen_linear_layout_or_split(st.as_ref(), l)?;
        let projections = load_kda_projections_qwen(st, l, (hidden, quant_gs), layout, context)?;
        let weights = load_kda_weights_qwen(st, l, eps, layout)?;
        Ok(KdaAttention::new(projections, weights).with_qwen_mode(true))
    } else {
        let projections =
            load_kda_projections(st, l, (hidden, proj_dim, num_heads, quant_gs), context)?;
        let weights = load_kda_weights(st, l, head_dim, eps)?;
        Ok(KdaAttention::new(projections, weights))
    }
}

#[cfg(test)]
mod tests {
    use super::{HeadBlocks, replicate_head_blocks};

    #[test]
    fn replicate_head_blocks_copies_contiguous_spans_and_rejects_oob() -> flm_common::Result<()> {
        // 4 heads * 2 rows/head * 3 u32/row = 24 elements
        let flat: Vec<u32> = (100..124).collect();
        let sel = HeadBlocks {
            start_row: 2, // begin at head 1 (rows 2..4)
            heads: 2,     // heads 1 and 2 (rows 2..4 and rows 4..6)
            rows_per_head: 2,
            repeats: 3,
        };
        let mut actual = Vec::new();
        replicate_head_blocks(&flat, 3, sel, &mut actual)?;

        let rows: Vec<&[u32]> = flat
            .as_chunks::<3>()
            .0
            .iter()
            .map(<[u32; 3]>::as_slice)
            .collect();
        let mut expected = Vec::new();
        for head in 0..sel.heads {
            let head_start = sel.start_row + head * sel.rows_per_head;
            for _ in 0..sel.repeats {
                for r in 0..sel.rows_per_head {
                    expected.extend_from_slice(rows[head_start + r]);
                }
            }
        }
        assert_eq!(actual, expected);

        let oob_sel = HeadBlocks {
            start_row: 6,
            heads: 2,
            rows_per_head: 2,
            repeats: 1,
        };
        let mut oob_out = Vec::new();
        assert!(replicate_head_blocks(&flat, 3, oob_sel, &mut oob_out).is_err());
        Ok(())
    }
}
