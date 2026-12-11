//! Batched donor-KV and shared-KV (`kv_shared_from`) GQA attention recording for Gemma-4 prefill (`L172.B.1`).

use std::sync::{Arc, Mutex, OnceLock, Weak};

use flm_model::{
    AttentionModule,
    model::{
        DecoderLayer, Gemma4LayerExt, LayerState, Model, get_or_compile_gemma4_rope_table_kernel,
        graph_weights::{
            AttentionWeights, DeviceQuantWeights, Gemma4LayerWeights, Gemma4Weights, GqaWeights,
            LayerWeights,
        },
    },
    modules::{
        FusedAddRmsNormBindings, QuantLinear,
        gqa::{
            GqaAttention, GqaBatchBindings, GqaBatchGate, GqaCacheBindings, GqaKvCache,
            GqaNormBindings,
            cache::{GqaKvPrecision, try_pack_kv_slice_words},
        },
        linear::QmvRecordBindings,
    },
};
use flm_ops::{
    kernels::{
        ELEMENTWISE_WORKGROUP_SIZE,
        attention_gqa::GqaParams,
        elementwise::ElementwiseParams,
        kv_precision::{
            GqaKvQuantParams, KV_PACK_WORKGROUP_SIZE, KvPackMode, PackKvReplayParams,
            Q4_0_SUPERBLOCK_ELEMS, compile_kv_pack_kernel,
        },
        norm::NormParams,
        rope::RopeParams,
        wht_kv::{
            GqaWhtKv4Params, GqaWhtKv4Spec, WHT_ATTN_FLAG_HAS_HEAD_SINKS,
            get_or_compile_gqa_wht_kv4_kernel, select_gpu_wht_block,
        },
    },
    registry::{KernelRegistry, MatmulProjectionKind},
};
use gpu_compute::{
    Binding, BindingSlice, CommandStream, ComputeDevice, ComputeKernel, DeviceAlloc, Dispatch,
    TypedBuffer,
};

use super::{FALLBACK_STORAGE_OFFSET_ALIGNMENT, Gemma4BatchContext, Gemma4PrefillBatchBuffers};
use crate::{
    decode::helpers::map_compute_error,
    prefill::{
        batched_gemm::{GemmWeights, WeightRows, gemm_compatible, record_gemm_4bit},
        gpu_batched::increment_prefill_attention_dispatch_groups,
    },
    state::SessionState,
};

pub(crate) fn view<'b>(
    model: &Model,
    buf: &'b TypedBuffer<f32>,
    offset: usize,
    len: usize,
) -> flm_common::Result<BindingSlice<'b>> {
    BindingSlice::elements(buf, offset, len).map_err(|e| map_compute_error(model, &e))
}

pub(crate) fn barrier(cmd: &mut CommandStream, model: &Model) -> flm_common::Result<()> {
    cmd.barrier_compute()
        .map_err(|e| map_compute_error(model, &e))
}

pub(super) fn record_rmsnorm_inplace_rows(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    inout: &dyn Binding,
    weight: &dyn Binding,
    (dim, eps, rows): (usize, f32, usize),
) -> flm_common::Result<()> {
    let dim_u32 = u32::try_from(dim)
        .map_err(|e| flm_common::Error::InvalidShape(format!("norm dim overflow: {e}")))?;
    let rows_u32 = u32::try_from(rows.max(1))
        .map_err(|e| flm_common::Error::InvalidShape(format!("norm rows overflow: {e}")))?;
    let params = NormParams {
        hidden_dim: dim_u32,
        eps,
    };
    cmd.dispatch_with(
        kernels.rmsnorm_inplace.as_ref(),
        Dispatch::new(rows_u32, 1, 1),
        &[inout, weight],
        bytemuck::bytes_of(&params),
    )
    .map_err(|e| map_compute_error(model, &e))
}

pub(super) fn record_linear_rows(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    linear: &QuantLinear,
    weights: &DeviceQuantWeights,
    (in_x, out_y): (&dyn Binding, &dyn Binding),
    rows: usize,
) -> flm_common::Result<()> {
    if rows == 0 {
        return Ok(());
    }
    if rows >= 2 && gemm_compatible(linear) {
        return record_gemm_4bit(
            cmd,
            model,
            kernels,
            (in_x, weights.into(), out_y),
            (rows, linear.out_features, linear.in_features),
        );
    }
    let scheme = match (weights.kquant_scheme(), weights.affine8_group_size()) {
        (Some(kq), _) => kq,
        (None, Some(gs)) => flm_common::WeightScheme::Affine8 { group: gs },
        (None, None) => flm_common::WeightScheme::Affine4 {
            group: linear.group_size,
        },
    };
    let plan = kernels.cached_or_resolve_plan(None, MatmulProjectionKind::Mlp, 1, scheme);
    if rows == 1 {
        let bindings = QmvRecordBindings {
            in_x,
            proj: weights.into(),
            out_y,
        };
        return linear.record_with_plan(cmd, kernels.qmv_4bit.as_ref(), &bindings, plan);
    }
    Err(flm_common::Error::Config(format!(
        "Gemma-4 batched prefill linear ({}x{}, gs={}) is not GEMM-compatible for M={rows}",
        linear.out_features, linear.in_features, linear.group_size
    )))
}

fn record_bias_rows(
    cmd: &mut CommandStream,
    model: &Model,
    kernels: &KernelRegistry,
    bias_buf: Option<&TypedBuffer<f32>>,
    dst: &TypedBuffer<f32>,
    (rows, cols): (usize, usize),
) -> flm_common::Result<()> {
    let Some(bias) = bias_buf else {
        return Ok(());
    };
    let cols_u32 = u32::try_from(cols)
        .map_err(|e| flm_common::Error::InvalidShape(format!("bias cols overflow: {e}")))?;
    let p = ElementwiseParams {
        num_elements: cols_u32,
        alpha: 0.0,
    };
    for r in 0..rows {
        let row_view = view(model, dst, r.saturating_mul(cols), cols)?;
        cmd.dispatch_with(
            kernels.add.as_ref(),
            Dispatch::x(cols_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[bias, &row_view],
            bytemuck::bytes_of(&p),
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    barrier(cmd, model)
}

pub(crate) struct Gemma4GqaBlockArgs<'a> {
    pub(crate) gqa: &'a GqaAttention,
    pub(crate) gqa_w: &'a GqaWeights,
    pub(crate) gw: &'a Gemma4Weights,
    pub(crate) gle: &'a Gemma4LayerWeights,
    pub(crate) kv_buf: &'a TypedBuffer<f32>,
    pub(crate) precision: GqaKvPrecision,
    pub(crate) value_offset: usize,
    pub(crate) base_pos: usize,
    pub(crate) write_kv: bool,
}

fn record_gqa_block_projections(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    bufs: &Gemma4PrefillBatchBuffers,
    args: &Gemma4GqaBlockArgs<'_>,
    in_rows: &dyn Binding,
    (q_view, gate_view, k_view, v_view): (&dyn Binding, &dyn Binding, &dyn Binding, &dyn Binding),
    rows: usize,
) -> flm_common::Result<()> {
    let (model, kernels, gqa) = (ctx.model, ctx.kernels, args.gqa);
    let hidden = gqa.hidden_size;
    let q_dim = gqa.num_heads.saturating_mul(gqa.head_dim);
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let gated = gqa.attn_output_gate;
    if gated {
        let align = match model.context.caps().min_storage_buffer_offset_alignment {
            0 => FALLBACK_STORAGE_OFFSET_ALIGNMENT,
            a => a,
        };
        let map_e = |e: gpu_compute::DeviceError| map_compute_error(model, &e);
        let q_wr = WeightRows::new(&args.gqa_w.q, (0, q_dim), hidden, align)
            .map_err(map_e)?
            .ok_or_else(|| {
                flm_common::Error::Config("Gemma-4 gated Q query WeightRows unaligned".to_owned())
            })?;
        let g_wr = WeightRows::new(&args.gqa_w.q, (q_dim, q_dim), hidden, align)
            .map_err(map_e)?
            .ok_or_else(|| {
                flm_common::Error::Config("Gemma-4 gated Q gate WeightRows unaligned".to_owned())
            })?;
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (in_rows, q_wr.gemm(), q_view),
            (rows, q_dim, hidden),
        )?;
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (in_rows, g_wr.gemm(), gate_view),
            (rows, q_dim, hidden),
        )?;
    } else if rows >= 2 && gemm_compatible(&gqa.q_proj) {
        record_gemm_4bit(
            cmd,
            model,
            kernels,
            (in_rows, GemmWeights::from(&args.gqa_w.q), q_view),
            (rows, q_dim, hidden),
        )?;
    } else {
        record_linear_rows(
            cmd,
            model,
            kernels,
            &gqa.q_proj,
            &args.gqa_w.q,
            (in_rows, q_view),
            rows,
        )?;
    }
    if args.write_kv {
        record_linear_rows(
            cmd,
            model,
            kernels,
            &gqa.k_proj,
            &args.gqa_w.k,
            (in_rows, k_view),
            rows,
        )?;
        record_linear_rows(
            cmd,
            model,
            kernels,
            &gqa.v_proj,
            &args.gqa_w.v,
            (in_rows, v_view),
            rows,
        )?;
    }
    barrier(cmd, model)?;
    if !gated {
        record_bias_rows(
            cmd,
            model,
            kernels,
            args.gle.q_bias.as_ref(),
            &bufs.qg_block,
            (rows, q_dim),
        )?;
    }
    if args.write_kv {
        record_bias_rows(
            cmd,
            model,
            kernels,
            args.gle.k_bias.as_ref(),
            &bufs.k_block,
            (rows, kv_dim),
        )?;
        record_bias_rows(
            cmd,
            model,
            kernels,
            args.gle.v_bias.as_ref(),
            &bufs.v_block,
            (rows, kv_dim),
        )?;
    }
    Ok(())
}

fn record_gqa_block_norms_and_rope(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    args: &Gemma4GqaBlockArgs<'_>,
    (q_view, k_view, v_view): (&dyn Binding, &dyn Binding, &dyn Binding),
    (block_start, rows): (usize, usize),
) -> flm_common::Result<()> {
    let (model, kernels, gqa) = (ctx.model, ctx.kernels, args.gqa);
    if let (Some(qn), Some(qn_w)) = (&gqa.q_norm, &args.gqa_w.q_norm) {
        record_rmsnorm_inplace_rows(
            cmd,
            model,
            kernels,
            q_view,
            qn_w,
            (gqa.head_dim, qn.eps, rows.saturating_mul(gqa.num_heads)),
        )?;
    }
    if args.write_kv {
        if let (Some(kn), Some(kn_w)) = (&gqa.k_norm, &args.gqa_w.k_norm) {
            record_rmsnorm_inplace_rows(
                cmd,
                model,
                kernels,
                k_view,
                kn_w,
                (gqa.head_dim, kn.eps, rows.saturating_mul(gqa.num_kv_heads)),
            )?;
        }
        if let Some(v_eps) = gqa.v_norm_eps {
            record_rmsnorm_inplace_rows(
                cmd,
                model,
                kernels,
                v_view,
                &args.gw.ones_head_norm,
                (gqa.head_dim, v_eps, rows.saturating_mul(gqa.num_kv_heads)),
            )?;
        }
    }
    barrier(cmd, model)?;

    let rope_kernel =
        get_or_compile_gemma4_rope_table_kernel(cmd.device(), kernels.dtype, gqa.rope_layout())?;
    let to_u32 = |v: usize, label: &str| {
        u32::try_from(v).map_err(|e| flm_common::Error::Config(format!("Gemma4 {label}: {e}")))
    };
    let rows_u32 = to_u32(rows, "rows")?;
    let head_dim_u32 = to_u32(gqa.head_dim, "head_dim")?;
    let num_heads_u32 = to_u32(gqa.num_heads, "num_heads")?;
    let pos_u32 = to_u32(args.base_pos.saturating_add(block_start), "pos")?;
    let rotary_u32 = to_u32(gqa.rotary_dim(), "rotary_dim")?;
    let theta_f32 = Gemma4Weights::rope_theta_f32(gqa.rope_theta)?;
    let q_rope_p = RopeParams::table(
        (rows_u32, num_heads_u32, head_dim_u32),
        pos_u32,
        rotary_u32,
        (theta_f32, gqa.rope_attention_scaling()),
    );
    cmd.dispatch_with(
        rope_kernel.as_ref(),
        Dispatch::xy(rows_u32, num_heads_u32),
        &[q_view, &args.gle.rope_inv_freqs],
        bytemuck::bytes_of(&q_rope_p),
    )
    .map_err(|e| map_compute_error(model, &e))?;
    if args.write_kv {
        let num_kv_u32 = to_u32(gqa.num_kv_heads, "num_kv_heads")?;
        let k_rope_p = RopeParams::table(
            (rows_u32, num_kv_u32, head_dim_u32),
            pos_u32,
            rotary_u32,
            (theta_f32, gqa.rope_attention_scaling()),
        );
        cmd.dispatch_with(
            rope_kernel.as_ref(),
            Dispatch::xy(rows_u32, num_kv_u32),
            &[k_view, &args.gle.rope_inv_freqs],
            bytemuck::bytes_of(&k_rope_p),
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    barrier(cmd, model)
}

pub(crate) fn record_gemma4_gqa_prefill_block(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    bufs: &Gemma4PrefillBatchBuffers,
    args: &Gemma4GqaBlockArgs<'_>,
    (block_start, rows): (usize, usize),
) -> flm_common::Result<()> {
    let (model, kernels, gqa) = (ctx.model, ctx.kernels, args.gqa);
    let hidden = gqa.hidden_size;
    let q_dim = gqa.num_heads.saturating_mul(gqa.head_dim);
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let in_rows = view(
        model,
        ctx.m_in_batch_buf,
        block_start.saturating_mul(hidden),
        rows.saturating_mul(hidden),
    )?;
    let out_rows = view(
        model,
        &bufs.attn_out_batch,
        block_start.saturating_mul(hidden),
        rows.saturating_mul(hidden),
    )?;
    let q_view = view(model, &bufs.qg_block, 0, rows.saturating_mul(q_dim))?;
    let gate_view = view(
        model,
        &bufs.qg_block,
        bufs.gate_offset,
        rows.saturating_mul(q_dim),
    )?;
    let k_view = view(model, &bufs.k_block, 0, rows.saturating_mul(kv_dim))?;
    let v_view = view(model, &bufs.v_block, 0, rows.saturating_mul(kv_dim))?;
    let attn_heads_view = view(model, &bufs.attn_heads_block, 0, rows.saturating_mul(q_dim))?;

    record_gqa_block_projections(
        cmd,
        ctx,
        bufs,
        args,
        &in_rows,
        (&q_view, &gate_view, &k_view, &v_view),
        rows,
    )?;
    record_gqa_block_norms_and_rope(
        cmd,
        ctx,
        args,
        (&q_view, &k_view, &v_view),
        (block_start, rows),
    )?;

    let k_slice = view(model, args.kv_buf, 0, args.value_offset)?;
    let v_slice = view(model, args.kv_buf, args.value_offset, args.value_offset)?;
    let core = GqaBatchBindings {
        q: &q_view,
        k: &k_view,
        v: &v_view,
        gate: gqa.attn_output_gate.then_some(GqaBatchGate {
            logits: &bufs.qg_block,
            offset: bufs.gate_offset,
        }),
        norm: GqaNormBindings {
            q: args.gqa_w.q_norm.as_ref().map(|b| -> &dyn Binding { b }),
            k: args.gqa_w.k_norm.as_ref().map(|b| -> &dyn Binding { b }),
        },
        cache: GqaCacheBindings {
            kv_cache: args.kv_buf,
            k_slice: &k_slice,
            v_slice: &v_slice,
        },
        precision: args.precision,
        value_offset: args.value_offset,
        attn_out: &attn_heads_view,
    };
    let cache_span = (args.base_pos.saturating_add(block_start), rows);
    if args.write_kv {
        match args.precision {
            GqaKvPrecision::F32
            | GqaKvPrecision::Bf16
            | GqaKvPrecision::Fp8E4m3
            | GqaKvPrecision::WhtKv4 => {
                gqa.record_batch_cache_write(cmd, &core, cache_span)?;
            }
            GqaKvPrecision::Q4_0 => {
                record_gemma4_q4_0_cache_write_rows(
                    cmd,
                    model,
                    bufs,
                    &core,
                    (kv_dim, cache_span.0, rows, args.value_offset),
                )?;
            }
            GqaKvPrecision::Q8_0 | GqaKvPrecision::Iq4Nl => {
                flush_and_pack_host_kv_rows(cmd, model, bufs, args, (kv_dim, cache_span.0, rows))?;
            }
        }
    }
    if gqa.supports_batched_cache(args.precision) {
        gqa.record_batch_attention_and_gate(cmd, kernels, &core, cache_span)?;
    } else {
        record_gemma4_unbatched_attention_rows(
            cmd,
            ctx,
            bufs,
            args,
            (&k_slice, &v_slice, &attn_heads_view),
            (block_start, rows),
        )?;
    }
    record_linear_rows(
        cmd,
        model,
        kernels,
        &gqa.o_proj,
        &args.gqa_w.o,
        (&attn_heads_view, &out_rows),
        rows,
    )?;
    barrier(cmd, model)
}

struct CachedQ40PackKernel {
    device: Weak<dyn ComputeDevice>,
    kernel: Weak<dyn ComputeKernel>,
}

fn cached_q4_0_pack_kernel(
    device: &Arc<dyn ComputeDevice>,
) -> flm_common::Result<Arc<dyn ComputeKernel>> {
    static CACHE: OnceLock<Mutex<Vec<CachedQ40PackKernel>>> = OnceLock::new();
    let mut entries = CACHE
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("Q4_0 pack kernel cache lock: {e}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0 && entry.kernel.strong_count() > 0);
    let dev_weak = Arc::downgrade(device);
    if let Some(hit) = entries
        .iter()
        .find(|entry| Weak::ptr_eq(&entry.device, &dev_weak))
        .and_then(|entry| entry.kernel.upgrade())
    {
        return Ok(hit);
    }
    let compiled = compile_kv_pack_kernel(device.as_ref(), KvPackMode::Q4_0, false)?;
    entries.push(CachedQ40PackKernel {
        device: dev_weak,
        kernel: Arc::downgrade(&compiled),
    });
    drop(entries);
    Ok(compiled)
}

/// Returns `true` when [`record_gemma4_gqa_prefill_block`] supports multi-token (`rows >= 1`)
/// batched Q/K/V/O GEMMs and single-stream KV pack + causal attention for `gqa` under `precision`
/// on a device with `min_align` storage-buffer offset alignment (`Track L207.A`).
#[must_use]
pub(crate) fn gemma4_supports_batched_kv_precision(
    gqa: &GqaAttention,
    precision: GqaKvPrecision,
    min_align: usize,
) -> bool {
    if gqa.supports_batched_cache(precision) {
        return true;
    }
    let f32_bytes = size_of::<f32>();
    let q_dim_bytes = gqa
        .num_heads
        .saturating_mul(gqa.head_dim)
        .saturating_mul(f32_bytes);
    if q_dim_bytes == 0 || !q_dim_bytes.is_multiple_of(min_align.max(1)) {
        return false;
    }
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let kv_dim_bytes = kv_dim.saturating_mul(f32_bytes);
    match precision {
        GqaKvPrecision::WhtKv4 => match select_gpu_wht_block(gqa.head_dim) {
            Ok(_wht_block) => true,
            Err(err) => {
                tracing::trace!(
                    head_dim = gqa.head_dim,
                    error = %err,
                    "Gemma-4 GQA head_dim unsupported by batched GPU WHT-KV4"
                );
                false
            }
        },
        GqaKvPrecision::Q4_0 => {
            kv_dim > 0
                && (kv_dim.is_multiple_of(Q4_0_SUPERBLOCK_ELEMS)
                    || kv_dim_bytes.is_multiple_of(min_align.max(1)))
        }
        GqaKvPrecision::Q8_0 | GqaKvPrecision::Iq4Nl => kv_dim > 0,
        GqaKvPrecision::F32 | GqaKvPrecision::Bf16 | GqaKvPrecision::Fp8E4m3 => false,
    }
}

fn record_gemma4_q4_0_cache_write_rows(
    cmd: &mut CommandStream,
    model: &Model,
    bufs: &Gemma4PrefillBatchBuffers,
    core: &GqaBatchBindings<'_>,
    (kv_dim, start_slot, rows, value_offset): (usize, usize, usize, usize),
) -> flm_common::Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let pack = cached_q4_0_pack_kernel(cmd.device())?;
    let to_u32 = |v: usize, label: &str| {
        u32::try_from(v)
            .map_err(|e| flm_common::Error::Config(format!("Gemma-4 Q4_0 KV {label}: {e}")))
    };
    let words_per_tok = GqaKvPrecision::Q4_0.words_for_elements(kv_dim);
    let expected_v_offset_bytes = u64::try_from(value_offset.saturating_mul(size_of::<u32>()))
        .map_err(|e| flm_common::Error::Config(format!("Q4_0 value_offset overflow: {e}")))?;
    let use_split_slices = core.cache.k_slice.offset_bytes() == 0
        && core.cache.v_slice.offset_bytes() == expected_v_offset_bytes;
    let (k_dst, v_dst) = if use_split_slices {
        (core.cache.k_slice, core.cache.v_slice)
    } else {
        (core.cache.kv_cache, core.cache.kv_cache)
    };
    // When `kv_dim` is an exact multiple of `Q4_0_SUPERBLOCK_ELEMS` (64), all `rows` tokens
    // form contiguous superblocks and pack in one single GPU dispatch per K/V channel.
    if rows == 1 || kv_dim.is_multiple_of(Q4_0_SUPERBLOCK_ELEMS) {
        let total_elems = rows.saturating_mul(kv_dim);
        let num_elements = to_u32(total_elems, "num_elements")?;
        let k_word_offset = start_slot.saturating_mul(words_per_tok);
        let v_word_off = if use_split_slices {
            k_word_offset
        } else {
            value_offset.saturating_add(k_word_offset)
        };
        let workgroups_x = to_u32(
            total_elems
                .div_ceil(Q4_0_SUPERBLOCK_ELEMS)
                .div_ceil(KV_PACK_WORKGROUP_SIZE as usize),
            "workgroups_x",
        )?;
        for (src, dst, word_off) in [(core.k, k_dst, k_word_offset), (core.v, v_dst, v_word_off)] {
            let params = PackKvReplayParams {
                num_elements,
                out_word_offset: to_u32(word_off, "out_word_offset")?,
            };
            cmd.dispatch_with(
                pack.as_ref(),
                Dispatch::x(workgroups_x),
                &[src, dst],
                bytemuck::bytes_of(&params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
        return barrier(cmd, model);
    }
    let num_elements = to_u32(kv_dim, "num_elements")?;
    let workgroups_x = to_u32(
        kv_dim
            .div_ceil(Q4_0_SUPERBLOCK_ELEMS)
            .div_ceil(KV_PACK_WORKGROUP_SIZE as usize),
        "workgroups_x",
    )?;
    for row in 0..rows {
        let slot = start_slot.saturating_add(row);
        let k_word_offset = slot.saturating_mul(words_per_tok);
        let v_word_off = if use_split_slices {
            k_word_offset
        } else {
            value_offset.saturating_add(k_word_offset)
        };
        let k_row = view(model, &bufs.k_block, row.saturating_mul(kv_dim), kv_dim)?;
        let v_row = view(model, &bufs.v_block, row.saturating_mul(kv_dim), kv_dim)?;
        let pairs: [(&dyn Binding, &dyn Binding, usize); 2] =
            [(&k_row, k_dst, k_word_offset), (&v_row, v_dst, v_word_off)];
        for (src, dst, word_off) in pairs {
            let params = PackKvReplayParams {
                num_elements,
                out_word_offset: to_u32(word_off, "out_word_offset")?,
            };
            cmd.dispatch_with(
                pack.as_ref(),
                Dispatch::x(workgroups_x),
                &[src, dst],
                bytemuck::bytes_of(&params),
            )
            .map_err(|e| map_compute_error(model, &e))?;
        }
    }
    barrier(cmd, model)
}

fn flush_and_pack_host_kv_rows(
    cmd: &mut CommandStream,
    model: &Model,
    bufs: &Gemma4PrefillBatchBuffers,
    args: &Gemma4GqaBlockArgs<'_>,
    (kv_dim, start_slot, rows): (usize, usize, usize),
) -> flm_common::Result<()> {
    if rows == 0 {
        return Ok(());
    }
    cmd.submit_and_wait()
        .map_err(|e| map_compute_error(model, &e))?;
    let total_elems = rows.saturating_mul(kv_dim);
    let mut k_f32 = vec![0.0_f32; total_elems];
    let mut v_f32 = vec![0.0_f32; total_elems];
    bufs.k_block
        .read_into_at(0, &mut k_f32)
        .map_err(|e| map_compute_error(model, &e))?;
    bufs.v_block
        .read_into_at(0, &mut v_f32)
        .map_err(|e| map_compute_error(model, &e))?;
    let words_per_tok = args.precision.words_for_elements(kv_dim);
    let total_words = rows.saturating_mul(words_per_tok);
    let mut k_words = Vec::with_capacity(total_words);
    let mut v_words = Vec::with_capacity(total_words);
    for (k_row, v_row) in k_f32
        .chunks_exact(kv_dim)
        .zip(v_f32.chunks_exact(kv_dim))
        .take(rows)
    {
        k_words.extend(try_pack_kv_slice_words(k_row, args.precision)?);
        v_words.extend(try_pack_kv_slice_words(v_row, args.precision)?);
    }
    let k_word_offset = start_slot.saturating_mul(words_per_tok);
    let v_word_offset = args.value_offset.saturating_add(k_word_offset);
    args.kv_buf
        .write_at(k_word_offset, &k_words)
        .map_err(|e| map_compute_error(model, &e))?;
    args.kv_buf
        .write_at(v_word_offset, &v_words)
        .map_err(|e| map_compute_error(model, &e))?;
    cmd.reset().map_err(|e| map_compute_error(model, &e))
}

struct CachedZeroWhtDcBuffer {
    device: Weak<dyn ComputeDevice>,
    len: usize,
    buf: Arc<TypedBuffer<f32>>,
}

fn cached_zero_wht_dc_buffer(
    device: &Arc<dyn ComputeDevice>,
    len: usize,
) -> flm_common::Result<Arc<TypedBuffer<f32>>> {
    static CACHE: OnceLock<Mutex<Vec<CachedZeroWhtDcBuffer>>> = OnceLock::new();
    let eff_len = len.max(1);
    let mut entries = CACHE
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .map_err(|e| flm_common::Error::Compute(format!("WHT zero dc_mean cache lock: {e}")))?;
    entries.retain(|entry| entry.device.strong_count() > 0);
    let dev_weak = Arc::downgrade(device);
    if let Some(hit) = entries
        .iter()
        .find(|entry| Weak::ptr_eq(&entry.device, &dev_weak) && entry.len == eff_len)
    {
        return Ok(Arc::clone(&hit.buf));
    }
    let buf = device
        .storage::<f32>(eff_len)
        .map_err(|e| flm_common::Error::Compute(format!("WHT zero dc_mean alloc failed: {e}")))?;
    let zeros = vec![0.0_f32; eff_len];
    buf.write(&zeros)
        .map_err(|e| flm_common::Error::Compute(format!("WHT zero dc_mean write failed: {e}")))?;
    let shared = Arc::new(buf);
    entries.push(CachedZeroWhtDcBuffer {
        device: dev_weak,
        len: eff_len,
        buf: Arc::clone(&shared),
    });
    drop(entries);
    Ok(shared)
}

fn exact_gate_offset_f32(offset: usize) -> flm_common::Result<f32> {
    if offset == 0 || offset >= 1 << f32::MANTISSA_DIGITS {
        return Err(flm_common::Error::Config(format!(
            "Gemma-4 GQA gate offset {offset} must be in 1..2^24"
        )));
    }
    let high = u16::try_from(offset >> 16)
        .map_err(|e| flm_common::Error::Config(format!("gate offset high overflow: {e}")))?;
    let low = u16::try_from(offset & usize::from(u16::MAX))
        .map_err(|e| flm_common::Error::Config(format!("gate offset low overflow: {e}")))?;
    Ok(f32::from(high).mul_add(65_536.0, f32::from(low)))
}

fn record_gemma4_wht_kv4_decode_rows(
    cmd: &mut CommandStream,
    model: &Model,
    bufs: &Gemma4PrefillBatchBuffers,
    args: &Gemma4GqaBlockArgs<'_>,
    (k_slice, v_slice): (&dyn Binding, &dyn Binding),
    (base_seq, rows): (usize, usize),
    (num_heads_u32, num_kv_heads_u32, head_dim_u32, sliding_u32): (u32, u32, u32, u32),
) -> flm_common::Result<()> {
    let gqa = args.gqa;
    let q_dim = gqa.num_heads.saturating_mul(gqa.head_dim);
    let wht_block = select_gpu_wht_block(gqa.head_dim)?;
    let spec = GqaWhtKv4Spec {
        wht_block,
        sparse_paged: false,
        use_centroids: false,
        indirect_pos: false,
    };
    let kernel = get_or_compile_gqa_wht_kv4_kernel(cmd.device(), spec)?;
    let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
    let sinks_opt = args.gqa_w.attn_sinks.as_ref();
    let zero_holder = if sinks_opt.is_some() {
        None
    } else {
        Some(cached_zero_wht_dc_buffer(cmd.device(), kv_dim)?)
    };
    let dc_binding: &dyn Binding = match (sinks_opt, zero_holder.as_ref()) {
        (Some(s), _) => s,
        (None, Some(z)) => z.as_ref(),
        (None, None) => {
            return Err(flm_common::Error::Compute(
                "WHT-KV4 Gemma-4 decode missing dc_mean/sinks binding".to_owned(),
            ));
        }
    };
    let flags = if sinks_opt.is_some() {
        WHT_ATTN_FLAG_HAS_HEAD_SINKS
    } else {
        0
    };
    // All `rows` tokens' K/V entries are already packed into `k_slice`/`v_slice` with a barrier
    // before this loop, and each row reads a disjoint `q_row` and writes a disjoint `attn_row`,
    // so every causal `gqa_decode_wht_kv4` dispatch executes concurrently with zero intra-loop
    // barriers (`Track L207.A`).
    for row in 0..rows {
        let eff_seq_u32 = u32::try_from(base_seq.saturating_add(row).saturating_add(1))
            .map_err(|e| flm_common::Error::Config(format!("Gemma-4 WHT-KV4 seq_len: {e}")))?;
        let q_row = view(model, &bufs.qg_block, row.saturating_mul(q_dim), q_dim)?;
        let attn_row = view(
            model,
            &bufs.attn_heads_block,
            row.saturating_mul(q_dim),
            q_dim,
        )?;
        let params = GqaWhtKv4Params {
            seq_len: eff_seq_u32,
            num_heads: num_heads_u32,
            num_kv_heads: num_kv_heads_u32,
            head_dim: head_dim_u32,
            scale: gqa.scale,
            softcap: gqa.softcap,
            sliding_window: sliding_u32,
            flags,
            sink_logit: 0.0,
            cap_tokens: 0,
            anchor_tokens: 0,
            recent_window: 0,
            page_tokens: 0,
            num_selected_pages: 0,
            selected_pages_stride: 0,
            num_far_pages: 0,
        };
        cmd.dispatch_with(
            kernel.as_ref(),
            Dispatch::linear(num_heads_u32),
            &[&q_row, k_slice, v_slice, dc_binding, &attn_row],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| map_compute_error(model, &e))?;
    }
    Ok(())
}

fn record_gemma4_unbatched_attention_rows(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    bufs: &Gemma4PrefillBatchBuffers,
    args: &Gemma4GqaBlockArgs<'_>,
    (k_slice, v_slice, attn_heads_view): (&dyn Binding, &dyn Binding, &dyn Binding),
    (block_start, rows): (usize, usize),
) -> flm_common::Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let (model, kernels, gqa) = (ctx.model, ctx.kernels, args.gqa);
    let q_dim = gqa.num_heads.saturating_mul(gqa.head_dim);
    let to_u32 = |v: usize, label: &str| {
        u32::try_from(v).map_err(|e| flm_common::Error::Config(format!("Gemma-4 GQA {label}: {e}")))
    };
    let base_seq = args.base_pos.saturating_add(block_start);
    let num_heads_u32 = to_u32(gqa.num_heads, "num_heads")?;
    let num_kv_heads_u32 = to_u32(gqa.num_kv_heads, "num_kv_heads")?;
    let head_dim_u32 = to_u32(gqa.head_dim, "head_dim")?;
    let sliding_u32 = to_u32(gqa.sliding_window, "sliding_window")?;

    match args.precision {
        GqaKvPrecision::WhtKv4 => {
            record_gemma4_wht_kv4_decode_rows(
                cmd,
                model,
                bufs,
                args,
                (k_slice, v_slice),
                (base_seq, rows),
                (num_heads_u32, num_kv_heads_u32, head_dim_u32, sliding_u32),
            )?;
        }
        GqaKvPrecision::F32 => {
            for row in 0..rows {
                let eff_seq_u32 =
                    to_u32(base_seq.saturating_add(row).saturating_add(1), "seq_len")?;
                let q_row = view(model, &bufs.qg_block, row.saturating_mul(q_dim), q_dim)?;
                let attn_row = view(
                    model,
                    &bufs.attn_heads_block,
                    row.saturating_mul(q_dim),
                    q_dim,
                )?;
                let gqa_params = GqaParams {
                    seq_len: eff_seq_u32,
                    num_heads: num_heads_u32,
                    num_kv_heads: num_kv_heads_u32,
                    head_dim: head_dim_u32,
                    scale: gqa.scale,
                    softcap: gqa.softcap,
                    sliding_window: sliding_u32,
                };
                cmd.dispatch_with(
                    kernels.gqa_decode.as_ref(),
                    Dispatch::x(num_heads_u32),
                    &[&q_row, k_slice, v_slice, &attn_row],
                    bytemuck::bytes_of(&gqa_params),
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
        }
        GqaKvPrecision::Bf16
        | GqaKvPrecision::Fp8E4m3
        | GqaKvPrecision::Q8_0
        | GqaKvPrecision::Q4_0
        | GqaKvPrecision::Iq4Nl => {
            let (kv_mode, sub_mode, kernel): (u32, u32, &dyn ComputeKernel) = match args.precision {
                GqaKvPrecision::Bf16 => (0, 0, kernels.gqa_decode_bf16.as_ref()),
                GqaKvPrecision::Fp8E4m3 => (0, 1, kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::Q8_0 => (1, 0, kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::Q4_0 => (2, 0, kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::Iq4Nl => (2, 1, kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::F32 | GqaKvPrecision::WhtKv4 => (0, 0, kernels.gqa_decode.as_ref()),
            };
            for row in 0..rows {
                let eff_seq_u32 =
                    to_u32(base_seq.saturating_add(row).saturating_add(1), "seq_len")?;
                let q_row = view(model, &bufs.qg_block, row.saturating_mul(q_dim), q_dim)?;
                let attn_row = view(
                    model,
                    &bufs.attn_heads_block,
                    row.saturating_mul(q_dim),
                    q_dim,
                )?;
                let kv_params = GqaKvQuantParams {
                    seq_len: eff_seq_u32,
                    num_heads: num_heads_u32,
                    num_kv_heads: num_kv_heads_u32,
                    head_dim: head_dim_u32,
                    scale: gqa.scale,
                    softcap: gqa.softcap,
                    sliding_window: sliding_u32,
                    k_scale: 1.0,
                    v_scale: 1.0,
                    pad0: kv_mode,
                    pad1: sub_mode,
                    pad2: 0,
                };
                cmd.dispatch_with(
                    kernel,
                    Dispatch::x(num_heads_u32),
                    &[&q_row, k_slice, v_slice, &attn_row],
                    bytemuck::bytes_of(&kv_params),
                )
                .map_err(|e| map_compute_error(model, &e))?;
            }
        }
    }
    barrier(cmd, model)?;
    if gqa.attn_output_gate {
        let total_q_u32 = to_u32(rows.saturating_mul(q_dim), "gated q_dim")?;
        let gate_params = ElementwiseParams {
            num_elements: total_q_u32,
            alpha: -exact_gate_offset_f32(bufs.gate_offset)?,
        };
        cmd.dispatch_with(
            kernels.gate_head.as_ref(),
            Dispatch::x(total_q_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
            &[&bufs.qg_block, attn_heads_view],
            bytemuck::bytes_of(&gate_params),
        )
        .map_err(|e| map_compute_error(model, &e))?;
        barrier(cmd, model)?;
    }
    Ok(())
}

pub(crate) fn resolve_gqa_cache_for_batch(
    cache: &GqaKvCache,
    cache_idx: usize,
    kv_dim: usize,
    end_pos: usize,
) -> flm_common::Result<(&TypedBuffer<f32>, GqaKvPrecision, usize)> {
    let Some(kv_buf) = cache.device_buffer() else {
        return Err(flm_common::Error::Compute(format!(
            "Gemma-4 prefill layer {cache_idx} GQA KV cache has no device buffer"
        )));
    };
    let precision = cache.gqa_precision();
    let words_per_half = kv_buf.len().div_euclid(2);
    let words_per_tok = precision.words_for_elements(kv_dim).max(1);
    let cap = words_per_half.div_euclid(words_per_tok);
    if end_pos > cap {
        return Err(flm_common::Error::Compute(format!(
            "Gemma-4 prefill layer {cache_idx} KV cache capacity {cap} < required {end_pos}"
        )));
    }
    Ok((kv_buf, precision, words_per_half))
}

pub(super) fn resolve_cache_for_prefill(
    state: &SessionState,
    cache_idx: usize,
    kv_dim: usize,
    end_pos: usize,
) -> flm_common::Result<(&GqaKvCache, &TypedBuffer<f32>, GqaKvPrecision, usize)> {
    let Some(LayerState::Gqa(cache)) = state.model_state.layers.get(cache_idx) else {
        return Err(flm_common::Error::Config(format!(
            "Gemma-4 prefill layer {cache_idx} state is not GQA"
        )));
    };
    let (kv_buf, precision, words_per_half) =
        resolve_gqa_cache_for_batch(cache, cache_idx, kv_dim, end_pos)?;
    Ok((cache, kv_buf, precision, words_per_half))
}

/// Device KV cache target bound for one Gemma-4 GQA layer (donor or `kv_shared_from` follower).
pub(crate) struct Gemma4AttnKvTarget<'a> {
    pub(crate) kv_buf: &'a TypedBuffer<f32>,
    pub(crate) precision: GqaKvPrecision,
    pub(crate) value_offset: usize,
    pub(crate) base_pos: usize,
    pub(crate) write_kv: bool,
}

/// Records `input_layernorm` -> batched GQA attention (donor or shared-KV) ->
/// `post_attention_layernorm` -> fused residual add + `pre_feedforward_layernorm` (`L172.B.1`, `L203.G`).
pub(crate) fn record_gemma4_layer_attn_with_cache(
    cmd: &mut CommandStream,
    ctx: &Gemma4BatchContext<'_>,
    (layer, le, lw, gw, gle): (
        &DecoderLayer,
        &Gemma4LayerExt,
        &LayerWeights,
        &Gemma4Weights,
        &Gemma4LayerWeights,
    ),
    kv: &Gemma4AttnKvTarget<'_>,
    bufs: &Gemma4PrefillBatchBuffers,
    layer_idx: usize,
) -> flm_common::Result<()> {
    let (model, kernels, m_len) = (ctx.model, ctx.kernels, ctx.m_len);
    let hidden = model.config.hidden_size;
    let total_elems = m_len.saturating_mul(hidden);
    let h_view = view(model, ctx.h_batch_buf, 0, total_elems)?;
    let m_in_view = view(model, ctx.m_in_batch_buf, 0, total_elems)?;
    let attn_out_view = view(model, &bufs.attn_out_batch, 0, total_elems)?;

    layer.input_layernorm.record_rows(
        cmd,
        kernels.rmsnorm.as_ref(),
        &h_view,
        &lw.input_norm,
        &m_in_view,
        m_len,
    )?;
    barrier(cmd, model)?;

    let (AttentionModule::Gqa(gqa), AttentionWeights::Gqa(gqa_w)) =
        (&layer.attention, &lw.attention)
    else {
        return Err(flm_common::Error::Config(format!(
            "Gemma-4 prefill layer {layer_idx} requires GQA attention"
        )));
    };
    let block_args = Gemma4GqaBlockArgs {
        gqa,
        gqa_w,
        gw,
        gle,
        kv_buf: kv.kv_buf,
        precision: kv.precision,
        value_offset: kv.value_offset,
        base_pos: kv.base_pos,
        write_kv: kv.write_kv,
    };
    let mut start = 0usize;
    while start < m_len {
        let rows = (m_len - start).min(bufs.block_rows);
        record_gemma4_gqa_prefill_block(cmd, ctx, bufs, &block_args, (start, rows))?;
        start += rows;
    }
    increment_prefill_attention_dispatch_groups(1);

    record_rmsnorm_inplace_rows(
        cmd,
        model,
        kernels,
        &attn_out_view,
        &lw.post_attention_norm,
        (hidden, layer.post_attention_layernorm.eps, m_len),
    )?;
    barrier(cmd, model)?;

    le.pre_feedforward_layernorm
        .record_fused_add_rms_norm_rows(
            cmd,
            kernels.fused_add_rms_norm.as_ref(),
            &FusedAddRmsNormBindings {
                residual_inout: &h_view,
                in_delta: &attn_out_view,
                weight: &gle.pre_feedforward_norm,
                norm_out: &m_in_view,
            },
            m_len,
        )?;
    barrier(cmd, model)
}
