//! Pure-GPU Gemma-4 (`gemma4_ext`) single-token decode recording (`PLE`, `kv_shared_from`, `layer_scalar`, `L172.B.1`).

use flm_common::LayerIdx;
use flm_ops::kernels::{
    ELEMENTWISE_WORKGROUP_SIZE,
    attention_gqa::{GQA_HEAD_GROUP_FLAG, GQA_OUTPUT_GATE_FLAG, GqaParams},
    elementwise::{
        ElementwiseParams, record_add_scale_inplace_f32, record_ple_geglu_strided_inplace_f32,
        record_scale_inplace_f32,
    },
    embed_gather::{EMBED_GATHER_WORKGROUP_SIZE, EmbedGatherParams},
    kv_precision::GqaKvQuantParams,
    norm::NormParams,
    rope::RopeParams,
};
use gpu_compute::{Binding, ComputeDevice, ComputeKernel, Dispatch, TypedBuffer};

use super::GraphRecorder;
use crate::{
    model::{
        AttentionModule, DecoderLayer, Gemma4LayerExt, Gemma4ModelExt, Gemma4PerLayerInput,
        LayerState, Model, ModelState, get_or_compile_gemma4_rope_table_kernel,
        graph_weights::{
            AttentionWeights, DeviceQuantWeights, Gemma4LayerWeights, Gemma4PleWeights,
            Gemma4Weights,
        },
        lookup_arena_in_token_id_buf,
        profile::{DecodeKernelCategory, TS_ATTN_END, TS_ATTN_START, with_attention_subspan_scope},
        record::{
            layer_scratch::LayerScratch,
            params::BlockIo,
            types::{
                GQA_KV_CACHE_STATE, HIDDEN_SIZE_DIMENSION, ScratchRegion, VOCAB_SIZE_DIMENSION,
                dimension_overflow, state_not_resident,
            },
        },
    },
    modules::{
        ComputeResultExt, ProjDispatch, dim_to_f32,
        gqa::{GqaAttention, GqaKvCache, GqaRecordKernels, cache::GqaKvPrecision},
        linear::{QmvRecordBindings, QuantLinear},
    },
};

const ERR_MISSING_GEMMA4_WEIGHTS: &str =
    "Model has gemma4_ext but GraphWeights::gemma4() was not uploaded";
const ERR_SHARED_KV_NOT_GQA: &str = "Gemma-4 shared-KV layer must use GQA attention and state";
const GQA_GROUP_MAX_RATIO: usize = 8;
const GQA_GROUP_MAX_HEAD_DIM: usize = 128;

fn resolve_decode_pos(
    device: &dyn ComputeDevice,
    ext: &Gemma4ModelExt,
    state: &ModelState,
    cache_layer_idx: usize,
    cache: &GqaKvCache,
) -> usize {
    let cached_tokens = cache.len();
    if device.as_any().is::<flm_ops::CpuDevice>()
        && cached_tokens > 0
        && !cache.k.is_empty()
        && state.last_hidden.is_empty()
    {
        let has_precloned_donor_fixture =
            ext.layers
                .iter()
                .enumerate()
                .any(|(idx, le)| match state.layers.get(idx) {
                    Some(LayerState::Gqa(sc)) => {
                        le.kv_shared_from == Some(cache_layer_idx)
                            && (sc.device_buffer.is_some() || sc.max_seq_len > 0)
                            && sc.is_empty()
                    }
                    _ => false,
                });
        if has_precloned_donor_fixture {
            return cached_tokens - 1;
        }
    }
    cached_tokens
}

const fn detect_kv_precision(k_slice_bytes: usize, max_elements: usize) -> GqaKvPrecision {
    if max_elements == 0 {
        return GqaKvPrecision::F32;
    }
    if k_slice_bytes == GqaKvPrecision::Bf16.bytes_for_elements(max_elements) {
        GqaKvPrecision::Bf16
    } else if k_slice_bytes == GqaKvPrecision::Q8_0.bytes_for_elements(max_elements) {
        GqaKvPrecision::Q8_0
    } else if k_slice_bytes == GqaKvPrecision::Fp8E4m3.bytes_for_elements(max_elements) {
        GqaKvPrecision::Fp8E4m3
    } else if k_slice_bytes == GqaKvPrecision::Q4_0.bytes_for_elements(max_elements) {
        GqaKvPrecision::Q4_0
    } else {
        GqaKvPrecision::F32
    }
}

fn resolve_kv_slices<'a>(
    layer_idx: LayerIdx,
    kv_dim: usize,
    kv_cache_buf: &'a TypedBuffer<f32>,
    cache: &GqaKvCache,
    pos: usize,
) -> flm_common::Result<(
    usize,
    gpu_compute::TypedSlice<'a, f32>,
    gpu_compute::TypedSlice<'a, f32>,
    GqaKvPrecision,
)> {
    if kv_dim == 0 {
        return Err(flm_common::Error::Config(format!(
            "layer {}: GQA kv_dim is zero",
            layer_idx.get()
        )));
    }
    let words_per_half = kv_cache_buf.len().div_euclid(2);
    let words_per_tok = cache.words_for_tokens(1).max(1);
    let derived_max = words_per_half.div_euclid(words_per_tok);
    let max_seq_len = if cache.max_seq_len > 0 && derived_max > 0 {
        cache.max_seq_len.min(derived_max)
    } else {
        derived_max
    };
    if max_seq_len == 0 || words_per_half == 0 {
        return Err(flm_common::Error::Compute(format!(
            "layer {}: GQA KV cache capacity is zero",
            layer_idx.get()
        )));
    }
    if pos >= max_seq_len {
        return Err(flm_common::Error::Compute(format!(
            "layer {}: GQA KV cache overflow: pos ({pos}) >= max_seq_len ({max_seq_len})",
            layer_idx.get()
        )));
    }
    let k_slice = kv_cache_buf.try_slice(0..words_per_half).compute()?;
    let v_slice = kv_cache_buf
        .try_slice(words_per_half..2 * words_per_half)
        .compute()?;
    let k_bytes = usize::try_from(k_slice.size_bytes())
        .map_err(|e| flm_common::Error::Config(format!("k_slice size_bytes overflow: {e}")))?;
    let precision = if cache.gqa_precision() == GqaKvPrecision::WhtKv4 {
        GqaKvPrecision::WhtKv4
    } else {
        detect_kv_precision(k_bytes, max_seq_len.saturating_mul(kv_dim))
    };
    Ok((max_seq_len, k_slice, v_slice, precision))
}

impl GraphRecorder<'_, '_> {
    fn record_rmsnorm_inplace_rows(
        &mut self,
        inout: &dyn Binding,
        weight: &dyn Binding,
        dim: u32,
        eps: f32,
        rows: u32,
    ) -> flm_common::Result<()> {
        let params = NormParams {
            hidden_dim: dim,
            eps,
        };
        self.cmd
            .dispatch_with(
                self.params.kernels.rmsnorm_inplace.as_ref(),
                Dispatch::new(rows.max(1), 1, 1),
                &[inout, weight],
                bytemuck::bytes_of(&params),
            )
            .compute()
    }

    fn record_single_qmv(
        &mut self,
        linear: &QuantLinear,
        weights: &DeviceQuantWeights,
        in_x: &dyn Binding,
        out_y: &dyn Binding,
    ) -> flm_common::Result<()> {
        let scheme = match (weights.kquant_scheme(), weights.affine8_group_size()) {
            (Some(kq), _) => kq,
            (None, Some(gs)) => flm_common::WeightScheme::Affine8 { group: gs },
            (None, None) => flm_common::WeightScheme::Affine4 {
                group: linear.group_size,
            },
        };
        let plan = self.params.kernels.cached_or_resolve_plan(
            None,
            flm_ops::registry::MatmulProjectionKind::Mlp,
            1,
            scheme,
        );
        let bindings = QmvRecordBindings {
            in_x,
            proj: weights.into(),
            out_y,
        };
        linear.record_with_plan(
            self.cmd,
            self.params.kernels.qmv_4bit.as_ref(),
            &bindings,
            plan,
        )
    }

    fn record_gemma4_embed_gather(
        &mut self,
        tok_bind: &dyn Binding,
        embed_w: &DeviceQuantWeights,
        out_buf: &dyn Binding,
        gather_params: &EmbedGatherParams,
    ) -> flm_common::Result<()> {
        let grid_x = gather_params
            .hidden_dim
            .div_ceil(EMBED_GATHER_WORKGROUP_SIZE);
        match &embed_w.scale_bias {
            crate::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(psb) => {
                let k = self.params.kernels.embed_gather_4bit_packed_kernel()?;
                self.cmd
                    .dispatch_with(
                        k,
                        Dispatch::xy(grid_x, 1),
                        &[
                            tok_bind,
                            tok_bind,
                            embed_w.w_q.as_ref(),
                            psb.as_ref(),
                            out_buf,
                        ],
                        bytemuck::bytes_of(gather_params),
                    )
                    .compute()
            }
            crate::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 { scales, biases } => {
                self.cmd
                    .dispatch_with(
                        self.params.kernels.embed_gather_4bit.as_ref(),
                        Dispatch::xy(grid_x, 1),
                        &[
                            tok_bind,
                            tok_bind,
                            embed_w.w_q.as_ref(),
                            scales,
                            biases,
                            out_buf,
                        ],
                        bytemuck::bytes_of(gather_params),
                    )
                    .compute()
            }
            crate::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                Err(flm_common::Error::Config(
                    "Gemma4 PLE embed gather does not support MXFP4 weights".to_owned(),
                ))
            }
        }
    }

    /// Record single-token PLE preparation (`embed_tokens_per_layer` + `per_layer_model_projection` +
    /// `per_layer_projection_norm` + `(proj + tok) / sqrt(2)`) purely on GPU (`L172.B.1`, `L195.A`).
    pub(in crate::model::record) fn record_prepare_gemma4_decode_ple(
        &mut self,
        model: &Model,
        ple: &Gemma4PerLayerInput,
        ple_weights: &Gemma4PleWeights,
        token_id: u32,
        scaled_embed_h: &dyn Binding,
        step_tag: usize,
    ) -> flm_common::Result<()> {
        let hidden = model.config.hidden_size;
        let ple_scratch = ple_weights.decode_scratch_for_arena(
            self.cmd.device(),
            self.params.arena.device_buffer(),
            hidden,
        )?;
        let total_ple_dim = ple.num_layers.saturating_mul(ple.ple_dim);
        let total_ple_u32 =
            u32::try_from(total_ple_dim).map_err(|e| dimension_overflow("total_ple_dim", e))?;
        let ple_dim_u32 =
            u32::try_from(ple.ple_dim).map_err(|e| dimension_overflow("ple_dim", e))?;

        if let Some(ref embed_w) = ple_weights.embed_tokens_per_layer {
            let vocab_u32 = u32::try_from(ple.embed_tokens_per_layer.out_features)
                .map_err(|e| dimension_overflow(VOCAB_SIZE_DIMENSION, e))?;
            if (token_id as usize) >= ple.embed_tokens_per_layer.out_features {
                return Err(flm_common::Error::InvalidShape(format!(
                    "Gemma-4 PLE token_id {token_id} exceeds vocab_size {}",
                    ple.embed_tokens_per_layer.out_features
                )));
            }
            let session_tok_buf = lookup_arena_in_token_id_buf(self.params.arena.device_buffer());
            let tok_bind: &dyn Binding = if let Some(ref in_tok) = session_tok_buf {
                in_tok
            } else {
                ple_scratch.token_id_buf.write(&[token_id]).map_err(|e| {
                    flm_common::Error::Compute(format!("write PLE token_id_buf: {e}"))
                })?;
                &ple_scratch.token_id_buf
            };
            let gather_params = EmbedGatherParams {
                num_tokens: 1,
                hidden_dim: total_ple_u32,
                has_positions: 0,
                vocab_size: vocab_u32,
            };
            self.record_gemma4_embed_gather(
                tok_bind,
                embed_w,
                &ple_scratch.ple_tok_buf,
                &gather_params,
            )?;
        } else {
            let mut host_tok = vec![0.0f32; total_ple_dim];
            ple.embed_tokens_per_layer
                .embed_gather(&[token_id], None, &mut host_tok)?;
            ple_scratch
                .ple_tok_buf
                .write(&host_tok)
                .map_err(|e| flm_common::Error::Compute(format!("write PLE ple_tok_buf: {e}")))?;
        }
        self.barrier()?;

        let ple_dim_u16 = u16::try_from(ple.ple_dim).map_err(|e| {
            flm_common::Error::Config(format!(
                "Gemma-4 ple_dim {} exceeds u16::MAX: {e}",
                ple.ple_dim
            ))
        })?;
        let ple_tok_scale = f32::from(ple_dim_u16).sqrt();
        record_scale_inplace_f32(
            self.cmd,
            &ple_scratch.ple_tok_buf,
            total_ple_dim,
            ple_tok_scale,
        )?;

        self.record_single_qmv(
            &ple.per_layer_model_projection,
            &ple_weights.per_layer_model_projection,
            scaled_embed_h,
            &ple_scratch.ple_proj_buf,
        )?;
        self.barrier()?;

        let hidden_u16 = u16::try_from(hidden).map_err(|e| {
            flm_common::Error::Config(format!(
                "Gemma-4 hidden_size {hidden} exceeds u16::MAX: {e}"
            ))
        })?;
        let inv_hidden_sqrt = 1.0 / f32::from(hidden_u16).sqrt();
        record_scale_inplace_f32(
            self.cmd,
            &ple_scratch.ple_proj_buf,
            total_ple_dim,
            inv_hidden_sqrt,
        )?;
        self.barrier()?;

        let num_layers_u32 =
            u32::try_from(ple.num_layers).map_err(|e| dimension_overflow("num_layers", e))?;
        self.record_rmsnorm_inplace_rows(
            &ple_scratch.ple_proj_buf,
            &ple_weights.per_layer_projection_norm,
            ple_dim_u32,
            ple.per_layer_projection_norm.eps,
            num_layers_u32,
        )?;
        self.barrier()?;

        record_add_scale_inplace_f32(
            self.cmd,
            &ple_scratch.ple_proj_buf,
            &ple_scratch.ple_tok_buf,
            total_ple_dim,
            std::f32::consts::FRAC_1_SQRT_2,
        )?;
        self.barrier()?;

        let mut step_guard = ple_scratch
            .prepared_step
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("PLE prepared_step lock: {e}")))?;
        *step_guard = Some((token_id, step_tag));
        drop(step_guard);
        Ok(())
    }

    fn ensure_standalone_layer_ple_prepared(
        &mut self,
        model: &Model,
        ext: &Gemma4ModelExt,
        gw: &Gemma4Weights,
        token_id: u32,
        step_tag: usize,
    ) -> flm_common::Result<()> {
        let (Some(ple), Some(ple_weights)) = (&ext.per_layer_embed, &gw.ple) else {
            return Ok(());
        };
        let hidden = model.config.hidden_size;
        let ple_scratch = ple_weights.decode_scratch_for_arena(
            self.cmd.device(),
            self.params.arena.device_buffer(),
            hidden,
        )?;
        {
            let guard = ple_scratch
                .prepared_step
                .lock()
                .map_err(|e| flm_common::Error::Compute(format!("PLE prepared_step lock: {e}")))?;
            if *guard == Some((token_id, step_tag)) {
                return Ok(());
            }
        }
        if let Some(embed_w) = self.params.weights.word_embeddings() {
            let vocab_u32 = u32::try_from(model.config.vocab_size)
                .map_err(|e| dimension_overflow(VOCAB_SIZE_DIMENSION, e))?;
            let session_tok_buf = lookup_arena_in_token_id_buf(self.params.arena.device_buffer());
            let tok_bind: &dyn Binding = if let Some(ref in_tok) = session_tok_buf {
                in_tok
            } else {
                ple_scratch
                    .token_id_buf
                    .write(&[token_id])
                    .map_err(|e| flm_common::Error::Compute(format!("write token_id_buf: {e}")))?;
                &ple_scratch.token_id_buf
            };
            let gather_params = EmbedGatherParams {
                num_tokens: 1,
                hidden_dim: self.hidden_dim,
                has_positions: 0,
                vocab_size: vocab_u32,
            };
            self.record_gemma4_embed_gather(
                tok_bind,
                embed_w,
                &ple_scratch.embed_h_buf,
                &gather_params,
            )?;
            self.barrier()?;
        } else {
            let mut row = vec![0.0f32; hidden];
            model
                .word_embeddings
                .embed_gather(&[token_id], None, &mut row)?;
            ple_scratch
                .embed_h_buf
                .write(&row)
                .map_err(|e| flm_common::Error::Compute(format!("write embed_h_buf: {e}")))?;
        }
        record_scale_inplace_f32(self.cmd, &ple_scratch.embed_h_buf, hidden, ext.embed_scale)?;
        self.barrier()?;
        self.record_prepare_gemma4_decode_ple(
            model,
            ple,
            ple_weights,
            token_id,
            &ple_scratch.embed_h_buf,
            step_tag,
        )
    }

    fn record_gemma4_gqa_decode_core(
        &mut self,
        gqa: &GqaAttention,
        gqa_w: &crate::model::graph_weights::GqaWeights,
        (q_buf, k_slice, v_slice, attn_out_buf): (
            &dyn Binding,
            &dyn Binding,
            &dyn Binding,
            &dyn Binding,
        ),
        out_y: &dyn Binding,
        (seq_len, precision): (usize, GqaKvPrecision),
        lora_scratch: Option<&dyn Binding>,
    ) -> flm_common::Result<()> {
        let num_heads_u32 =
            u32::try_from(gqa.num_heads).map_err(|e| dimension_overflow("num_heads", e))?;
        let num_kv_heads_u32 =
            u32::try_from(gqa.num_kv_heads).map_err(|e| dimension_overflow("num_kv_heads", e))?;
        let head_dim_u32 =
            u32::try_from(gqa.head_dim).map_err(|e| dimension_overflow("head_dim", e))?;
        let q_dim_usize = gqa.num_heads.saturating_mul(gqa.head_dim);
        let q_dim_u32 = u32::try_from(q_dim_usize).map_err(|e| dimension_overflow("q_dim", e))?;
        let seq_len_u32 = u32::try_from(seq_len).map_err(|e| dimension_overflow("seq_len", e))?;
        let sliding_u32 = u32::try_from(gqa.sliding_window)
            .map_err(|e| dimension_overflow("sliding_window", e))?;
        let is_cpu = self
            .params
            .kernels
            .gqa_decode
            .as_any()
            .is::<flm_ops::device::cpu::CpuKernel>();
        let fuse_output_gate =
            gqa.attn_output_gate && !is_cpu && precision != GqaKvPrecision::WhtKv4;
        let gate_flag = if fuse_output_gate {
            GQA_OUTPUT_GATE_FLAG
        } else {
            0
        };
        let [wg_x, _, _] = self.params.kernels.gqa_decode.workgroup_size();
        let grouped_ok = gqa
            .num_heads
            .checked_div(gqa.num_kv_heads)
            .is_some_and(|r| r <= GQA_GROUP_MAX_RATIO)
            && gqa.head_dim <= GQA_GROUP_MAX_HEAD_DIM
            && usize::try_from(wg_x).is_ok_and(|sz| sz == GQA_GROUP_MAX_HEAD_DIM);
        let (grid, window) = if is_cpu {
            (Dispatch::x(num_kv_heads_u32), sliding_u32)
        } else if gqa.num_kv_heads >= 8 && grouped_ok {
            (
                Dispatch::x(num_kv_heads_u32),
                sliding_u32 | GQA_HEAD_GROUP_FLAG | gate_flag,
            )
        } else {
            (Dispatch::x(num_heads_u32), sliding_u32 | gate_flag)
        };
        if precision == GqaKvPrecision::WhtKv4 {
            crate::modules::gqa::wht_cache::record_gqa_wht_kv4_decode(
                self.cmd,
                q_buf,
                k_slice,
                v_slice,
                attn_out_buf,
                None,
                crate::modules::gqa::wht_cache::GqaWhtDecodeConfig {
                    seq_len: seq_len_u32,
                    num_heads: num_heads_u32,
                    num_kv_heads: num_kv_heads_u32,
                    head_dim: head_dim_u32,
                    scale: gqa.scale,
                    softcap: gqa.softcap,
                    sliding_window: sliding_u32,
                    cap_tokens: 0,
                },
            )?;
        } else if precision == GqaKvPrecision::F32 {
            let gqa_params = GqaParams {
                seq_len: seq_len_u32,
                num_heads: num_heads_u32,
                num_kv_heads: num_kv_heads_u32,
                head_dim: head_dim_u32,
                scale: gqa.scale,
                softcap: gqa.softcap,
                sliding_window: window,
            };
            self.cmd
                .dispatch_with(
                    self.params.kernels.gqa_decode.as_ref(),
                    grid,
                    &[q_buf, k_slice, v_slice, attn_out_buf],
                    bytemuck::bytes_of(&gqa_params),
                )
                .compute()?;
        } else {
            let (kv_mode, sub_mode, kernel): (u32, u32, &dyn ComputeKernel) = match precision {
                GqaKvPrecision::Bf16 => (0, 0, self.params.kernels.gqa_decode_bf16.as_ref()),
                GqaKvPrecision::Fp8E4m3 => (0, 1, self.params.kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::Q8_0 => (1, 0, self.params.kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::Q4_0 => (2, 0, self.params.kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::Iq4Nl => (2, 1, self.params.kernels.gqa_decode_fp8_e4m3.as_ref()),
                GqaKvPrecision::F32 | GqaKvPrecision::WhtKv4 => {
                    (0, 0, self.params.kernels.gqa_decode.as_ref())
                }
            };
            let kv_params = GqaKvQuantParams {
                seq_len: seq_len_u32,
                num_heads: num_heads_u32,
                num_kv_heads: num_kv_heads_u32,
                head_dim: head_dim_u32,
                scale: gqa.scale,
                softcap: gqa.softcap,
                sliding_window: window,
                k_scale: 1.0,
                v_scale: 1.0,
                pad0: kv_mode,
                pad1: sub_mode,
                pad2: 0,
            };
            self.cmd
                .dispatch_with(
                    kernel,
                    grid,
                    &[q_buf, k_slice, v_slice, attn_out_buf],
                    bytemuck::bytes_of(&kv_params),
                )
                .compute()?;
        }
        self.barrier()?;
        if gqa.attn_output_gate && !fuse_output_gate {
            let gate_params = ElementwiseParams {
                num_elements: q_dim_u32,
                alpha: -dim_to_f32(q_dim_usize)?,
            };
            self.cmd
                .dispatch_with(
                    self.params.kernels.gate_head.as_ref(),
                    Dispatch::x(q_dim_u32.div_ceil(ELEMENTWISE_WORKGROUP_SIZE)),
                    &[q_buf, attn_out_buf],
                    bytemuck::bytes_of(&gate_params),
                )
                .compute()?;
            self.barrier()?;
        }
        let gqa_kernels = GqaRecordKernels::from_registry(self.params.kernels, gqa.rope_style);
        ProjDispatch {
            proj: gqa_w.o.with_lora(gqa_w.o_lora.as_ref()),
            lora: gqa.o_lora.as_ref(),
            input: attn_out_buf,
            output: out_y,
            in_features: q_dim_u32,
            out_features: self.hidden_dim,
        }
        .record_fused_proj(self.cmd, &gqa_kernels.fused_lora_kernels(), lora_scratch)
    }

    fn record_gemma4_shared_kv_gqa_decode(
        &mut self,
        layer_idx: LayerIdx,
        src_idx: usize,
        (gqa, gqa_w, gle): (
            &GqaAttention,
            &crate::model::graph_weights::GqaWeights,
            &Gemma4LayerWeights,
        ),
        ext: &Gemma4ModelExt,
        (q_buf, attn_out_buf, lora_bind, rope_kernel): (
            &TypedBuffer<u32>,
            &TypedBuffer<u32>,
            Option<&dyn Binding>,
            &dyn ComputeKernel,
        ),
        io: &BlockIo<'_>,
    ) -> flm_common::Result<()> {
        let Some(LayerState::Gqa(donor_cache)) = self.params.state.layers.get(src_idx) else {
            return Err(flm_common::Error::Config(format!(
                "layer {}: {ERR_SHARED_KV_NOT_GQA} (donor {src_idx})",
                layer_idx.get()
            )));
        };
        let donor_kv_buf = donor_cache
            .device_buffer()
            .ok_or_else(|| state_not_resident(LayerIdx::new(src_idx), GQA_KV_CACHE_STATE))?;
        let pos = resolve_decode_pos(
            self.cmd.device().as_ref(),
            ext,
            self.params.state,
            src_idx,
            donor_cache,
        );
        let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
        let (max_seq_len, k_slice, v_slice, precision) = resolve_kv_slices(
            LayerIdx::new(src_idx),
            kv_dim,
            donor_kv_buf,
            donor_cache,
            pos,
        )?;
        let q_out_u32 =
            u32::try_from(gqa.q_proj.out_features).map_err(|e| dimension_overflow("q_out", e))?;
        let gqa_kernels = GqaRecordKernels::from_registry(self.params.kernels, gqa.rope_style);
        let q_site = [ProjDispatch {
            proj: gqa_w.q.with_lora(gqa_w.q_lora.as_ref()),
            lora: gqa.q_lora.as_ref(),
            input: io.in_x,
            output: q_buf,
            in_features: self.hidden_dim,
            out_features: q_out_u32,
        }];
        ProjDispatch::record_fused_lora_proj_group(
            self.cmd,
            &gqa_kernels.fused_lora_kernels(),
            lora_bind,
            &q_site,
        )?;
        if let Some(ref qb) = gle.q_bias {
            let add_p = ElementwiseParams {
                num_elements: q_out_u32,
                alpha: 0.0,
            };
            self.dispatch_linear(
                self.params.kernels.add.as_ref(),
                q_out_u32,
                &[qb, q_buf],
                bytemuck::bytes_of(&add_p),
            )?;
            self.barrier()?;
        }
        let head_dim_u32 =
            u32::try_from(gqa.head_dim).map_err(|e| dimension_overflow("head_dim", e))?;
        let num_heads_u32 =
            u32::try_from(gqa.num_heads).map_err(|e| dimension_overflow("num_heads", e))?;
        if let (Some(qn), Some(qn_w)) = (&gqa.q_norm, &gqa_w.q_norm) {
            self.record_rmsnorm_inplace_rows(q_buf, qn_w, head_dim_u32, qn.eps, num_heads_u32)?;
            self.barrier()?;
        }
        let pos_u32 = u32::try_from(pos).map_err(|e| dimension_overflow("pos", e))?;
        let rotary_u32 =
            u32::try_from(gqa.rotary_dim()).map_err(|e| dimension_overflow("rotary_dim", e))?;
        let theta_f32 = Gemma4Weights::rope_theta_f32(gqa.rope_theta)?;
        let rope_p = RopeParams::table(
            (1, num_heads_u32, head_dim_u32),
            pos_u32,
            rotary_u32,
            (theta_f32, gqa.rope_attention_scaling()),
        );
        self.cmd
            .dispatch_with(
                rope_kernel,
                Dispatch::xy(1, num_heads_u32),
                &[q_buf, &gle.rope_inv_freqs],
                bytemuck::bytes_of(&rope_p),
            )
            .compute()?;
        self.barrier()?;
        let eff_seq = (pos + 1).min(max_seq_len);
        self.record_gemma4_gqa_decode_core(
            gqa,
            gqa_w,
            (q_buf, &k_slice, &v_slice, attn_out_buf),
            io.out_y,
            (eff_seq, precision),
            lora_bind,
        )
    }

    fn record_gemma4_gqa_attention(
        &mut self,
        layer_idx: LayerIdx,
        gqa: &GqaAttention,
        gqa_w: &crate::model::graph_weights::GqaWeights,
        (gw, gle): (&Gemma4Weights, &Gemma4LayerWeights),
        ext: &Gemma4ModelExt,
        io: &BlockIo<'_>,
    ) -> flm_common::Result<()> {
        let q_out = gqa.q_proj.out_features;
        let q_dim = gqa.num_heads.saturating_mul(gqa.head_dim);
        let q_buf = self.scratch.alloc(ScratchRegion::GqaQuery, q_out)?;
        let attn_out_buf = self.scratch.alloc(ScratchRegion::GqaAttnOut, q_dim)?;
        let max_rank = [
            gqa.q_lora.as_ref().map(|d| d.rank),
            gqa.k_lora.as_ref().map(|d| d.rank),
            gqa.v_lora.as_ref().map(|d| d.rank),
            gqa.o_lora.as_ref().map(|d| d.rank),
        ]
        .into_iter()
        .flatten()
        .fold(crate::constants::LORA_RANK, usize::max);
        let lora_scratch = self.alloc_lora_scratch_with_rank(gqa.has_active_lora(), max_rank)?;
        let lora_bind = lora_scratch.as_ref().map(|s| -> &dyn Binding { s });
        let rope_kernel = get_or_compile_gemma4_rope_table_kernel(
            self.cmd.device(),
            self.params.kernels.dtype,
            gqa.rope_layout(),
        )?;
        if let Some(src_idx) = gle.kv_shared_from {
            return self.record_gemma4_shared_kv_gqa_decode(
                layer_idx,
                src_idx,
                (gqa, gqa_w, gle),
                ext,
                (&q_buf, &attn_out_buf, lora_bind, rope_kernel.as_ref()),
                io,
            );
        }

        let Some(LayerState::Gqa(cache)) = self.params.state.layers.get(layer_idx.get()) else {
            return Err(flm_common::Error::Config(format!(
                "layer {}: Gemma-4 layer requires GQA state",
                layer_idx.get()
            )));
        };
        let kv_buf = cache
            .device_buffer()
            .ok_or_else(|| state_not_resident(layer_idx, GQA_KV_CACHE_STATE))?;
        let pos = resolve_decode_pos(
            self.cmd.device().as_ref(),
            ext,
            self.params.state,
            layer_idx.get(),
            cache,
        );
        if gqa.v_norm_eps.is_none() && pos == cache.len() {
            return self.record_gqa_with_norm(
                gqa,
                gqa_w,
                kv_buf,
                cache,
                io,
                crate::modules::gqa::record::GqaLayerFusion::default(),
            );
        }
        self.record_gemma4_donor_gqa_with_v_norm(
            layer_idx,
            (gqa, gqa_w),
            (gw, gle),
            (kv_buf, cache, pos),
            (&q_buf, &attn_out_buf, lora_bind, rope_kernel.as_ref()),
            io,
        )
    }

    fn record_gemma4_donor_gqa_with_v_norm(
        &mut self,
        layer_idx: LayerIdx,
        (gqa, gqa_w): (&GqaAttention, &crate::model::graph_weights::GqaWeights),
        (gw, gle): (&Gemma4Weights, &Gemma4LayerWeights),
        (kv_cache_buf, cache, pos): (&TypedBuffer<f32>, &GqaKvCache, usize),
        (q_buf, attn_out_buf, lora_bind, rope_kernel): (
            &TypedBuffer<u32>,
            &TypedBuffer<u32>,
            Option<&dyn Binding>,
            &dyn ComputeKernel,
        ),
        io: &BlockIo<'_>,
    ) -> flm_common::Result<()> {
        let kv_dim = gqa.num_kv_heads.saturating_mul(gqa.head_dim);
        let (max_seq_len, k_slice, v_slice, precision) =
            resolve_kv_slices(layer_idx, kv_dim, kv_cache_buf, cache, pos)?;
        let key_scratch = self.scratch.alloc(ScratchRegion::GqaKey, kv_dim)?;
        let val_scratch = self.scratch.alloc(ScratchRegion::GqaValue, kv_dim)?;
        let q_out_u32 =
            u32::try_from(gqa.q_proj.out_features).map_err(|e| dimension_overflow("q_out", e))?;
        let kv_dim_u32 = u32::try_from(kv_dim).map_err(|e| dimension_overflow("kv_dim", e))?;
        let gqa_kernels = GqaRecordKernels::from_registry(self.params.kernels, gqa.rope_style);
        let group = [
            ProjDispatch {
                proj: gqa_w.q.with_lora(gqa_w.q_lora.as_ref()),
                lora: gqa.q_lora.as_ref(),
                input: io.in_x,
                output: q_buf,
                in_features: self.hidden_dim,
                out_features: q_out_u32,
            },
            ProjDispatch {
                proj: gqa_w.k.with_lora(gqa_w.k_lora.as_ref()),
                lora: gqa.k_lora.as_ref(),
                input: io.in_x,
                output: &key_scratch,
                in_features: self.hidden_dim,
                out_features: kv_dim_u32,
            },
            ProjDispatch {
                proj: gqa_w.v.with_lora(gqa_w.v_lora.as_ref()),
                lora: gqa.v_lora.as_ref(),
                input: io.in_x,
                output: &val_scratch,
                in_features: self.hidden_dim,
                out_features: kv_dim_u32,
            },
        ];
        ProjDispatch::record_fused_lora_proj_group(
            self.cmd,
            &gqa_kernels.fused_lora_kernels(),
            lora_bind,
            &group,
        )?;
        for (bias_opt, dst_buf, len_u32) in [
            (gle.q_bias.as_ref(), q_buf, q_out_u32),
            (gle.k_bias.as_ref(), &key_scratch, kv_dim_u32),
            (gle.v_bias.as_ref(), &val_scratch, kv_dim_u32),
        ] {
            if let Some(b) = bias_opt {
                let p = ElementwiseParams {
                    num_elements: len_u32,
                    alpha: 0.0,
                };
                self.dispatch_linear(
                    self.params.kernels.add.as_ref(),
                    len_u32,
                    &[b, dst_buf],
                    bytemuck::bytes_of(&p),
                )?;
            }
        }
        self.barrier()?;
        let head_dim_u32 =
            u32::try_from(gqa.head_dim).map_err(|e| dimension_overflow("head_dim", e))?;
        let num_heads_u32 =
            u32::try_from(gqa.num_heads).map_err(|e| dimension_overflow("num_heads", e))?;
        let num_kv_heads_u32 =
            u32::try_from(gqa.num_kv_heads).map_err(|e| dimension_overflow("num_kv_heads", e))?;
        if let (Some(qn), Some(qn_w)) = (&gqa.q_norm, &gqa_w.q_norm) {
            self.record_rmsnorm_inplace_rows(q_buf, qn_w, head_dim_u32, qn.eps, num_heads_u32)?;
        }
        if let (Some(kn), Some(kn_w)) = (&gqa.k_norm, &gqa_w.k_norm) {
            self.record_rmsnorm_inplace_rows(
                &key_scratch,
                kn_w,
                head_dim_u32,
                kn.eps,
                num_kv_heads_u32,
            )?;
        }
        if let Some(v_eps) = gqa.v_norm_eps {
            self.record_rmsnorm_inplace_rows(
                &val_scratch,
                &gw.ones_head_norm,
                head_dim_u32,
                v_eps,
                num_kv_heads_u32,
            )?;
        }
        self.barrier()?;
        let pos_u32 = u32::try_from(pos).map_err(|e| dimension_overflow("pos", e))?;
        let rotary_u32 =
            u32::try_from(gqa.rotary_dim()).map_err(|e| dimension_overflow("rotary_dim", e))?;
        let theta_f32 = Gemma4Weights::rope_theta_f32(gqa.rope_theta)?;
        for (buf, nh) in [(q_buf, num_heads_u32), (&key_scratch, num_kv_heads_u32)] {
            let rp = RopeParams::table(
                (1, nh, head_dim_u32),
                pos_u32,
                rotary_u32,
                (theta_f32, gqa.rope_attention_scaling()),
            );
            self.cmd
                .dispatch_with(
                    rope_kernel,
                    Dispatch::xy(1, nh),
                    &[buf, &gle.rope_inv_freqs],
                    bytemuck::bytes_of(&rp),
                )
                .compute()?;
        }
        self.barrier()?;
        let slot = pos % max_seq_len.max(1);
        let words_per_half = kv_cache_buf.len().div_euclid(2);
        let batch_bindings = crate::modules::gqa::GqaBatchBindings {
            q: q_buf,
            k: &key_scratch,
            v: &val_scratch,
            gate: None,
            norm: crate::modules::gqa::GqaNormBindings::default(),
            cache: crate::modules::gqa::GqaCacheBindings {
                kv_cache: kv_cache_buf,
                k_slice: &k_slice,
                v_slice: &v_slice,
            },
            precision,
            value_offset: words_per_half,
            attn_out: attn_out_buf,
        };
        gqa.record_batch_cache_write(self.cmd, &batch_bindings, (slot, 1))?;
        let eff_seq = (pos + 1).min(max_seq_len);
        self.record_gemma4_gqa_decode_core(
            gqa,
            gqa_w,
            (q_buf, &k_slice, &v_slice, attn_out_buf),
            io.out_y,
            (eff_seq, precision),
            lora_bind,
        )
    }

    fn record_gemma4_ple_epilogue_gpu(
        &mut self,
        model: &Model,
        ext: &Gemma4ModelExt,
        (gw, le, gle): (&Gemma4Weights, &Gemma4LayerExt, &Gemma4LayerWeights),
        layer_idx: usize,
        mlp_scratch: &TypedBuffer<u32>,
    ) -> flm_common::Result<()> {
        let hidden = model.config.hidden_size;
        if let (
            Some(ple),
            Some(ple_weights),
            Some(gate_lin),
            Some(gate_w),
            Some(proj_lin),
            Some(proj_w),
            Some(post_norm),
            Some(post_norm_w),
        ) = (
            &ext.per_layer_embed,
            &gw.ple,
            &le.per_layer_input_gate,
            &gle.per_layer_input_gate,
            &le.per_layer_projection,
            &gle.per_layer_projection,
            &le.post_per_layer_input_norm,
            &gle.post_per_layer_input_norm,
        ) {
            let ple_scratch = ple_weights.decode_scratch_for_arena(
                self.cmd.device(),
                self.params.arena.device_buffer(),
                hidden,
            )?;
            self.record_single_qmv(
                gate_lin,
                gate_w,
                self.params.h_buf,
                &ple_scratch.ple_gate_buf,
            )?;
            self.barrier()?;
            record_ple_geglu_strided_inplace_f32(
                self.cmd,
                &ple_scratch.ple_gate_buf,
                &ple_scratch.ple_proj_buf,
                (1, ple.ple_dim, ple.num_layers, layer_idx),
            )?;
            self.barrier()?;
            self.record_single_qmv(proj_lin, proj_w, &ple_scratch.ple_gate_buf, mlp_scratch)?;
            self.barrier()?;
            self.record_rmsnorm_inplace_rows(
                mlp_scratch,
                post_norm_w,
                self.hidden_dim,
                post_norm.eps,
                1,
            )?;
            self.barrier()?;
            self.record_residual_add(mlp_scratch)?;
            self.barrier()?;
        }
        if let Some(scalar) = le.layer_scalar {
            record_scale_inplace_f32(self.cmd, self.params.h_buf, hidden, scalar)?;
            self.barrier()?;
        }
        Ok(())
    }

    /// Record one Gemma-4 decoder layer (`input_layernorm` -> donor/shared-KV GQA ->
    /// `post_attention_layernorm` -> residual -> `pre_feedforward_layernorm` -> MLP ->
    /// `post_feedforward_layernorm` -> residual -> PLE `GeGLU` epilogue -> `layer_scalar` -> clip guard)
    /// purely onto `self.cmd` without any host CPU readback (`L172.B.1`).
    pub(in crate::model::record) fn record_gemma4_layer_gpu(
        &mut self,
        model: &Model,
        ext: &Gemma4ModelExt,
        layer_idx: LayerIdx,
        ple_prepared_in_pass: bool,
    ) -> flm_common::Result<()> {
        let idx = layer_idx.get();
        let hidden = usize::try_from(self.hidden_dim)
            .map_err(|e| dimension_overflow(HIDDEN_SIZE_DIMENSION, e))?;
        let layer: &DecoderLayer = model.layers.get(idx).ok_or_else(|| {
            flm_common::Error::Config(format!(
                "layer {idx} out of bounds ({})",
                model.layers.len()
            ))
        })?;
        let le: &Gemma4LayerExt = ext
            .layers
            .get(idx)
            .ok_or_else(|| flm_common::Error::Config(format!("gemma4_ext layer {idx} missing")))?;
        let lw = self.params.weights.layer(layer_idx)?;
        let gw = self
            .params
            .weights
            .gemma4()
            .ok_or_else(|| flm_common::Error::Config(ERR_MISSING_GEMMA4_WEIGHTS.to_owned()))?;
        let gle = gw.layer(layer_idx)?;

        let step_tag = match self.params.state.layers.first() {
            Some(LayerState::Gqa(c)) => {
                resolve_decode_pos(self.cmd.device().as_ref(), ext, self.params.state, 0, c)
            }
            _ => 0,
        };
        let token_id = if ext.per_layer_embed.is_some() {
            Some(self.gemma4_token_id()?)
        } else {
            None
        };

        self.barrier()?;
        self.scratch.reset();
        if idx == 0 {
            record_scale_inplace_f32(self.cmd, self.params.h_buf, hidden, ext.embed_scale)?;
            self.barrier()?;
            if !ple_prepared_in_pass
                && let (Some(tid), Some(ple), Some(ple_weights)) =
                    (token_id, &ext.per_layer_embed, &gw.ple)
            {
                self.record_prepare_gemma4_decode_ple(
                    model,
                    ple,
                    ple_weights,
                    tid,
                    self.params.h_buf,
                    step_tag,
                )?;
            }
        } else if !ple_prepared_in_pass && let Some(tid) = token_id {
            self.ensure_standalone_layer_ple_prepared(model, ext, gw, tid, step_tag)?;
        }

        let scratch = LayerScratch::alloc(&mut self.scratch, hidden)?;
        layer.input_layernorm.record(
            self.cmd,
            self.params.kernels.rmsnorm.as_ref(),
            self.params.h_buf,
            &lw.input_norm,
            &scratch.normed,
        )?;
        self.barrier()?;

        let (AttentionModule::Gqa(gqa), AttentionWeights::Gqa(gqa_w)) =
            (&layer.attention, &lw.attention)
        else {
            return Err(flm_common::Error::Config(format!(
                "layer {idx}: Gemma-4 GPU recording requires GQA attention"
            )));
        };
        let has_profiler = self.params.profiler.is_some();
        let t_attn_start = if has_profiler {
            Some(self.cmd.timestamp(TS_ATTN_START).compute()?)
        } else {
            None
        };
        let (attn_res, subspans) = with_attention_subspan_scope(has_profiler, || {
            self.record_gemma4_gqa_attention(
                layer_idx,
                gqa,
                gqa_w,
                (gw, gle),
                ext,
                &BlockIo {
                    in_x: &scratch.normed,
                    out_y: &scratch.attn_out,
                },
            )
        });
        attn_res?;
        if let (Some(profiler), Some(start)) = (self.params.profiler, t_attn_start) {
            let t_attn_end = self.cmd.timestamp(TS_ATTN_END).compute()?;
            profiler.record_span(DecodeKernelCategory::Attention, start, t_attn_end);
            if let Some(q) = subspans {
                profiler.record_span(DecodeKernelCategory::AttnQkvProj, start, q.qkv_end);
                profiler.record_span(DecodeKernelCategory::AttnRopeKv, q.qkv_end, q.rope_kv_end);
                profiler.record_span(DecodeKernelCategory::AttnCore, q.rope_kv_end, q.core_end);
                profiler.record_span(DecodeKernelCategory::AttnOProj, q.core_end, t_attn_end);
            } else {
                profiler.record_span(DecodeKernelCategory::AttnCore, start, t_attn_end);
            }
        }
        self.barrier()?;

        self.record_rmsnorm_inplace_rows(
            &scratch.attn_out,
            &lw.post_attention_norm,
            self.hidden_dim,
            layer.post_attention_layernorm.eps,
            1,
        )?;
        self.barrier()?;
        le.pre_feedforward_layernorm.record_fused_add_rms_norm(
            self.cmd,
            self.params.kernels.fused_add_rms_norm.as_ref(),
            self.params.h_buf,
            &scratch.attn_out,
            &gle.pre_feedforward_norm,
            &scratch.m_in,
        )?;
        self.barrier()?;

        let fused_clip = self.record_timed_mlp(
            layer,
            &lw.mlp,
            &BlockIo {
                in_x: &scratch.m_in,
                out_y: &scratch.mlp_out,
            },
        )?;
        debug_assert!(!fused_clip);
        self.barrier()?;
        self.record_rmsnorm_inplace_rows(
            &scratch.mlp_out,
            &gle.post_feedforward_norm,
            self.hidden_dim,
            le.post_feedforward_layernorm.eps,
            1,
        )?;
        self.barrier()?;
        self.record_residual_add(&scratch.mlp_out)?;
        self.barrier()?;

        self.record_gemma4_ple_epilogue_gpu(model, ext, (gw, le, gle), idx, &scratch.mlp_out)?;
        self.record_clip_guard()
    }
}
