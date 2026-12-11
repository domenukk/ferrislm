//! Pure-GPU batched multi-token prefill for [`KdaAttention`] (`L172.B.2`).

use std::sync::Arc;

use flm_ops::{
    kernels::{
        CONV_WORKGROUP_SIZE,
        conv::ConvParams,
        gemm::{
            GEMM_TILED_M, GEMM_TILED_M16_M, GEMM_TILED_M16_MAX_ROWS, GEMM_TILED_M16_N,
            GEMM_TILED_M24_M, GEMM_TILED_M24_MAX_ROWS, GEMM_TILED_M24_N, GEMM_TILED_M32_MAX_ROWS,
            GEMM_TILED_M48_M, GEMM_TILED_M48_MAX_ROWS, GEMM_TILED_M48_N, GEMM_TILED_N, GemmParams,
        },
        gemm_f32::{GEMM_F32_TILE_M, GEMM_F32_TILE_N, GemmF32Params, GemmLayout},
        kda::{
            KDA_CHUNKWISE_WY_DEFAULT_CHUNK, KDA_HEAD_DIM, KDA_NUM_HEADS, KdaGatingParams,
            KdaNormQkParams,
        },
        norm::NormGatedParams,
    },
    registry::KernelRegistry,
};
use gpu_compute::{Binding, BindingSlice, CommandStream, ComputeDevice, Dispatch, TypedBuffer};

use super::{
    ConvChannelBindings, KdaConvChannels, KdaDims, KdaGateBindings, KdaOutNormBindings,
    KdaPrefillBindings, KdaPrefillKernels, KdaRawBindings, KdaSsmBindings,
    batch_gpu_weights::{UploadedBatchLora, UploadedBatchProj, get_or_upload_kda_batch_weights},
    dim_u32,
};
use crate::{
    constants::KDA_L2_NORM_EPS,
    modules::{
        ComputeResultExt,
        kda::{KdaAttention, KdaBatchBindings, KdaBatchKernels, KdaConvState, KdaRecurrentState},
    },
};

const TILED_M48_MIN_N_TILES: u32 = 24;
const CPU_DEVICE_NAME: &str = "cpu";
const DIM_BATCH_TOKENS: &str = "num_tokens";
const DIM_BATCH_ROWS: &str = "batch_rows";
const DIM_PROJ_OUT: &str = "out_features";
const DIM_PROJ_IN: &str = "in_features";
const ERR_X_BATCH_SHAPE: &str = "KDA forward_batch_gpu input slice length mismatch";
const ERR_OUT_BATCH_SHAPE: &str = "KDA forward_batch_gpu output slice length mismatch";
const ERR_CONV_DEVICE_BUF_MISSING: &str = "KDA conv state device buffer missing after allocation";
const ERR_SSM_DEVICE_BUF_MISSING: &str =
    "KDA recurrent state device buffer missing after allocation";

fn record_batch_proj(
    cmd: &mut CommandStream,
    registry: &KernelRegistry,
    proj: &UploadedBatchProj,
    lora: Option<&UploadedBatchLora>,
    (input, lora_mid, output): (&dyn Binding, Option<&TypedBuffer<f32>>, &dyn Binding),
    (m, out_feat, in_feat): (usize, usize, usize),
) -> flm_common::Result<()> {
    let m_u32 = dim_u32(m, DIM_BATCH_TOKENS)?;
    match proj {
        UploadedBatchProj::Affine4(quant) => {
            let n_u32 = dim_u32(out_feat, DIM_PROJ_OUT)?;
            let k_u32 = dim_u32(in_feat, DIM_PROJ_IN)?;
            let params = GemmParams {
                m: m_u32,
                n: n_u32,
                k: k_u32,
            };
            match &quant.scale_bias {
                crate::model::graph_weights::QuantScaleBiasBuffers::PackedBf16x2(packed_sb) => {
                    let bindings: [&dyn Binding; 4] =
                        [input, quant.w_q.as_ref(), packed_sb.as_ref(), output];
                    if m <= GEMM_TILED_M16_MAX_ROWS
                        || (m > GEMM_TILED_M32_MAX_ROWS
                            && m <= GEMM_TILED_M48_MAX_ROWS
                            && n_u32.div_ceil(GEMM_TILED_M48_N) < TILED_M48_MIN_N_TILES)
                    {
                        let tiled = registry.gemm_4bit_tiled_m16_pinned(cmd.device())?;
                        let grid = Dispatch::xy(
                            n_u32.div_ceil(GEMM_TILED_M16_N),
                            m_u32.div_ceil(GEMM_TILED_M16_M),
                        );
                        cmd.dispatch_with(
                            tiled.as_ref(),
                            grid,
                            &bindings,
                            bytemuck::bytes_of(&params),
                        )
                        .compute()?;
                    } else if m <= GEMM_TILED_M24_MAX_ROWS {
                        let tiled = registry.gemm_4bit_tiled_m24_pinned(cmd.device())?;
                        let grid = Dispatch::xy(
                            n_u32.div_ceil(GEMM_TILED_M24_N),
                            m_u32.div_ceil(GEMM_TILED_M24_M),
                        );
                        cmd.dispatch_with(
                            tiled.as_ref(),
                            grid,
                            &bindings,
                            bytemuck::bytes_of(&params),
                        )
                        .compute()?;
                    } else if m > GEMM_TILED_M32_MAX_ROWS && m <= GEMM_TILED_M48_MAX_ROWS {
                        let tiled = registry.gemm_4bit_tiled_m48_pinned(cmd.device())?;
                        let grid = Dispatch::xy(
                            n_u32.div_ceil(GEMM_TILED_M48_N),
                            m_u32.div_ceil(GEMM_TILED_M48_M),
                        );
                        cmd.dispatch_with(
                            tiled.as_ref(),
                            grid,
                            &bindings,
                            bytemuck::bytes_of(&params),
                        )
                        .compute()?;
                    } else {
                        let tiled = registry.gemm_4bit_tiled_pinned(cmd.device())?;
                        let grid = Dispatch::xy(
                            n_u32.div_ceil(GEMM_TILED_N),
                            m_u32.div_ceil(GEMM_TILED_M),
                        );
                        cmd.dispatch_with(
                            tiled.as_ref(),
                            grid,
                            &bindings,
                            bytemuck::bytes_of(&params),
                        )
                        .compute()?;
                    }
                }
                crate::model::graph_weights::QuantScaleBiasBuffers::SeparateF32 {
                    scales,
                    biases,
                } => {
                    let bindings: [&dyn Binding; 5] =
                        [input, quant.w_q.as_ref(), scales, biases, output];
                    let grid = Dispatch::xy(
                        n_u32.div_ceil(flm_ops::kernels::gemm::GEMM_TILE_N),
                        m_u32.div_ceil(flm_ops::kernels::gemm::GEMM_TILE_M),
                    );
                    cmd.dispatch_with(
                        registry.gemm_4bit.as_ref(),
                        grid,
                        &bindings,
                        bytemuck::bytes_of(&params),
                    )
                    .compute()?;
                }
                crate::model::graph_weights::QuantScaleBiasBuffers::Mxfp4ScalesE8m0(_) => {
                    return Err(flm_common::Error::Config(
                        "KDA batch GPU projection does not support MXFP4 weights".to_owned(),
                    ));
                }
            }
        }
        UploadedBatchProj::DenseF32 {
            weight,
            out_features,
            in_features,
        } => {
            let n_u32 = dim_u32(*out_features, DIM_PROJ_OUT)?;
            let k_u32 = dim_u32(*in_features, DIM_PROJ_IN)?;
            let params = GemmF32Params {
                m: m_u32,
                n: n_u32,
                k: k_u32,
                layout_mode: GemmLayout::NT.as_u32(),
                alpha: 1.0,
                beta: 0.0,
            };
            cmd.dispatch_with(
                registry.gemm_f32.as_ref(),
                Dispatch::xy(
                    n_u32.div_ceil(GEMM_F32_TILE_N),
                    m_u32.div_ceil(GEMM_F32_TILE_M),
                ),
                &[input, weight, output],
                bytemuck::bytes_of(&params),
            )
            .compute()?;
        }
    }

    if let (Some(delta), Some(mid_buf)) = (lora, lora_mid) {
        cmd.barrier_compute().compute()?;
        let mid_slice =
            BindingSlice::elements(mid_buf, 0, m.saturating_mul(delta.rank as usize)).compute()?;
        let down = GemmF32Params {
            m: m_u32,
            n: delta.rank,
            k: delta.in_features,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: 1.0,
            beta: 0.0,
        };
        cmd.dispatch_with(
            registry.gemm_f32.as_ref(),
            Dispatch::xy(
                delta.rank.div_ceil(GEMM_F32_TILE_N),
                m_u32.div_ceil(GEMM_F32_TILE_M),
            ),
            &[input, &delta.lora_a, &mid_slice],
            bytemuck::bytes_of(&down),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let up = GemmF32Params {
            m: m_u32,
            n: delta.out_features,
            k: delta.rank,
            layout_mode: GemmLayout::NT.as_u32(),
            alpha: delta.scale,
            beta: 1.0,
        };
        cmd.dispatch_with(
            registry.gemm_f32.as_ref(),
            Dispatch::xy(
                delta.out_features.div_ceil(GEMM_F32_TILE_N),
                m_u32.div_ceil(GEMM_F32_TILE_M),
            ),
            &[&mid_slice, &delta.lora_b, output],
            bytemuck::bytes_of(&up),
        )
        .compute()?;
    }
    Ok(())
}

fn sync_or_alloc_conv_state(
    dev: &dyn ComputeDevice,
    conv: &mut KdaConvState,
) -> flm_common::Result<()> {
    let needs_alloc = match conv.device_buffer.as_ref() {
        Some(buf) => buf.len() != conv.buffer.len(),
        None => true,
    };
    if needs_alloc {
        conv.allocate_device(dev)
    } else {
        conv.sync_to_device()
    }
}

fn sync_or_alloc_ssm_state(
    dev: &dyn ComputeDevice,
    ssm: &mut KdaRecurrentState,
) -> flm_common::Result<()> {
    let needs_alloc = match ssm.device_state.as_ref() {
        Some(buf) => buf.len() != ssm.state.len(),
        None => true,
    };
    if needs_alloc {
        ssm.allocate_device(dev)
    } else {
        ssm.sync_to_device()
    }
}

struct KdaBatchCoreScratch {
    q_raw: TypedBuffer<f32>,
    k_raw: TypedBuffer<f32>,
    v_raw: TypedBuffer<f32>,
    f_raw: TypedBuffer<f32>,
    b_raw: TypedBuffer<f32>,
    g_raw: TypedBuffer<f32>,
    q_conv: TypedBuffer<f32>,
    k_conv: TypedBuffer<f32>,
    v_conv: TypedBuffer<f32>,
    decay: TypedBuffer<f32>,
    beta: TypedBuffer<f32>,
    y_heads: TypedBuffer<f32>,
    o_normed: TypedBuffer<f32>,
    lora_mid: Option<TypedBuffer<f32>>,
}

/// Retains temporary GPU buffers and cached device weights recorded by
/// [`KdaAttention::forward_batch_gpu_buf`] until the command stream completes (`L172.B.2`).
pub struct KdaBatchGpuKeepAlive {
    _weights: Arc<super::batch_gpu_weights::UploadedKdaBatchWeights>,
    _scratch: KdaBatchCoreScratch,
}

impl std::fmt::Debug for KdaBatchGpuKeepAlive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KdaBatchGpuKeepAlive")
            .finish_non_exhaustive()
    }
}

impl KdaBatchCoreScratch {
    fn alloc(
        dev: &dyn ComputeDevice,
        (num_tokens, proj_dim, num_heads, max_lora_rank): (usize, usize, usize, usize),
    ) -> flm_common::Result<Self> {
        let p_elems = num_tokens.saturating_mul(proj_dim);
        let h_elems = num_tokens.saturating_mul(num_heads);
        let lora_mid = if max_lora_rank > 0 {
            Some(
                TypedBuffer::<f32>::storage(dev, num_tokens.saturating_mul(max_lora_rank))
                    .compute()?,
            )
        } else {
            None
        };
        Ok(Self {
            q_raw: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            k_raw: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            v_raw: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            f_raw: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            b_raw: TypedBuffer::<f32>::storage(dev, h_elems).compute()?,
            g_raw: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            q_conv: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            k_conv: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            v_conv: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            decay: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            beta: TypedBuffer::<f32>::storage(dev, h_elems).compute()?,
            y_heads: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            o_normed: TypedBuffer::<f32>::storage(dev, p_elems).compute()?,
            lora_mid,
        })
    }

    fn record_input_projs(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        weights: &super::batch_gpu_weights::UploadedKdaBatchWeights,
        in_x: &dyn Binding,
        (num_tokens, proj_dim, num_heads, f_out_feat, hidden_size): (
            usize,
            usize,
            usize,
            usize,
            usize,
        ),
    ) -> flm_common::Result<()> {
        let mid_ref = self.lora_mid.as_ref();
        for (proj, lora, out_b, out_feat) in [
            (&weights.q, weights.q_lora.as_ref(), &self.q_raw, proj_dim),
            (&weights.k, weights.k_lora.as_ref(), &self.k_raw, proj_dim),
            (&weights.v, weights.v_lora.as_ref(), &self.v_raw, proj_dim),
            (&weights.f, weights.f_lora.as_ref(), &self.f_raw, f_out_feat),
            (&weights.b, weights.b_lora.as_ref(), &self.b_raw, num_heads),
            (&weights.g, weights.g_lora.as_ref(), &self.g_raw, proj_dim),
        ] {
            record_batch_proj(
                cmd,
                registry,
                proj,
                lora,
                (in_x, mid_ref, out_b),
                (num_tokens, out_feat, hidden_size),
            )?;
        }
        cmd.barrier_compute().compute()
    }
}

impl KdaAttention {
    fn record_wy_batch_body(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        weights: &super::batch_gpu_weights::UploadedKdaBatchWeights,
        scratch: &KdaBatchCoreScratch,
        (conv_channels, ssm_state): (KdaConvChannels<'_>, &dyn Binding),
        (dims, num_tokens, tokens_u32, rows_u32): (KdaDims, usize, u32, u32),
    ) -> flm_common::Result<()> {
        let conv_params = ConvParams {
            channels: dims.proj,
            seq_len: tokens_u32,
        };
        let conv_dispatch = Dispatch::linear(dims.proj.div_ceil(CONV_WORKGROUP_SIZE));
        for (input, ch) in [
            (&scratch.q_raw, conv_channels.q),
            (&scratch.k_raw, conv_channels.k),
            (&scratch.v_raw, conv_channels.v),
        ] {
            cmd.dispatch_with(
                registry.short_conv1d_prefill.as_ref(),
                conv_dispatch,
                &ch.operands(input),
                bytemuck::bytes_of(&conv_params),
            )
            .compute()?;
        }

        let compact_f_bit = if self.is_qwen && self.f_proj.out_features == self.num_heads {
            2u32
        } else {
            0u32
        };
        let gating_params = KdaGatingParams {
            num_heads: dims.heads,
            head_dim: dims.head_dim,
            lower_bound: self.lower_bound,
            use_softplus: u32::from(self.is_qwen) | compact_f_bit,
        };
        cmd.dispatch_with(
            registry.kda_gating.as_ref(),
            Dispatch::new(dims.heads, tokens_u32, 1),
            &[
                &scratch.f_raw,
                &scratch.b_raw,
                &weights.a_log,
                &weights.dt_bias,
                &scratch.decay,
                &scratch.beta,
            ],
            bytemuck::bytes_of(&gating_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let norm_qk_params = KdaNormQkParams {
            num_heads: rows_u32,
            head_dim: dims.head_dim,
            scale: self.scale,
            eps: KDA_L2_NORM_EPS,
            use_rms_norm: u32::from(self.is_qwen),
        };
        cmd.dispatch_with(
            registry.kda_norm_qk.as_ref(),
            Dispatch::linear(rows_u32),
            &[&scratch.q_conv, &scratch.k_conv],
            bytemuck::bytes_of(&norm_qk_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()?;

        let prefill_kernels = KdaPrefillKernels::from_registry(registry)?;
        let prefill_bindings = KdaPrefillBindings {
            q: &scratch.q_conv,
            k: &scratch.k_conv,
            v: &scratch.v_conv,
            decay: &scratch.decay,
            beta: &scratch.beta,
            state: ssm_state,
            out_y: &scratch.y_heads,
        };
        self.record_prefill(
            cmd,
            &prefill_kernels,
            &prefill_bindings,
            num_tokens,
            KDA_CHUNKWISE_WY_DEFAULT_CHUNK,
        )?;

        let norm_params = NormGatedParams {
            hidden_dim: dims.head_dim,
            eps: self.o_norm.eps,
            use_silu: u32::from(self.uses_silu_output_gate()),
        };
        cmd.dispatch_with(
            registry.rmsnorm_gated.as_ref(),
            Dispatch::linear(rows_u32),
            &[
                &scratch.y_heads,
                &weights.o_norm,
                &scratch.g_raw,
                &scratch.o_normed,
            ],
            bytemuck::bytes_of(&norm_params),
        )
        .compute()?;
        cmd.barrier_compute().compute()
    }

    /// Records batched multi-token KDA prefill onto `cmd` directly between device-resident
    /// `in_x_buf` and `out_y_buf` with zero host round-trips (`L172.B.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shape validation, weight upload, scratch allocation, or
    /// command recording fails.
    pub fn forward_batch_gpu_buf(
        &self,
        cmd: &mut CommandStream,
        registry: &KernelRegistry,
        (in_x_buf, out_y_buf): (&dyn Binding, &dyn Binding),
        num_tokens: usize,
        (query_conv, key_conv, value_conv): (&dyn Binding, &dyn Binding, &dyn Binding),
        ssm_state: &dyn Binding,
    ) -> flm_common::Result<KdaBatchGpuKeepAlive> {
        let dims = KdaDims::of(self)?;
        let tokens_u32 = dim_u32(num_tokens, DIM_BATCH_TOKENS)?;
        let rows_u32 = dim_u32(num_tokens.saturating_mul(self.num_heads), DIM_BATCH_ROWS)?;
        let weights = get_or_upload_kda_batch_weights(&registry.device, self)?;
        let dev = registry.device.as_ref();
        let scratch = KdaBatchCoreScratch::alloc(
            dev,
            (
                num_tokens,
                self.proj_dim,
                self.num_heads,
                weights.max_lora_rank,
            ),
        )?;

        scratch.record_input_projs(
            cmd,
            registry,
            &weights,
            in_x_buf,
            (
                num_tokens,
                self.proj_dim,
                self.num_heads,
                self.f_proj.out_features,
                self.hidden_size,
            ),
        )?;

        let conv_channels = KdaConvChannels {
            q: ConvChannelBindings {
                weight: &weights.q_conv,
                state: query_conv,
                out: &scratch.q_conv,
            },
            k: ConvChannelBindings {
                weight: &weights.k_conv,
                state: key_conv,
                out: &scratch.k_conv,
            },
            v: ConvChannelBindings {
                weight: &weights.v_conv,
                state: value_conv,
                out: &scratch.v_conv,
            },
        };

        if self.num_heads == KDA_NUM_HEADS && self.head_dim == KDA_HEAD_DIM {
            self.record_wy_batch_body(
                cmd,
                registry,
                &weights,
                &scratch,
                (conv_channels, ssm_state),
                (dims, num_tokens, tokens_u32, rows_u32),
            )?;
        } else {
            let batch_bindings = KdaBatchBindings {
                raw: KdaRawBindings {
                    q: &scratch.q_raw,
                    k: &scratch.k_raw,
                    v: &scratch.v_raw,
                    f: &scratch.f_raw,
                    b: &scratch.b_raw,
                    g: &scratch.g_raw,
                },
                conv: conv_channels,
                gate: KdaGateBindings {
                    decay: &scratch.decay,
                    beta: &scratch.beta,
                    dt_bias: &weights.dt_bias,
                    a_log: &weights.a_log,
                },
                ssm: KdaSsmBindings {
                    state: ssm_state,
                    out: &scratch.y_heads,
                },
                out_norm: KdaOutNormBindings {
                    weight: &weights.o_norm,
                    out: &scratch.o_normed,
                },
            };
            self.record_batch(
                cmd,
                &KdaBatchKernels::from(registry),
                &batch_bindings,
                num_tokens,
            )?;
        }

        record_batch_proj(
            cmd,
            registry,
            &weights.o,
            weights.o_lora.as_ref(),
            (&scratch.o_normed, scratch.lora_mid.as_ref(), out_y_buf),
            (num_tokens, self.hidden_size, self.proj_dim),
        )?;
        cmd.barrier_compute().compute()?;

        Ok(KdaBatchGpuKeepAlive {
            _weights: weights,
            _scratch: scratch,
        })
    }

    /// Executes batched multi-token KDA prefill 100% on GPU (`L172.B.2`).
    ///
    /// Caches device-resident projection, convolution, gate, and norm weights per device
    /// and avoids host-CPU projection, convolution, and norm round-trips.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if shape validation, kernel compilation, buffer allocation, dispatch,
    /// or final output/state readback fails.
    pub fn forward_batch_gpu(
        &self,
        registry: &KernelRegistry,
        x_batch: &[f32],
        num_tokens: usize,
        (conv_q, conv_k, conv_v): (&mut KdaConvState, &mut KdaConvState, &mut KdaConvState),
        ssm: &mut KdaRecurrentState,
        out_batch: &mut [f32],
    ) -> flm_common::Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let expected_io = num_tokens.saturating_mul(self.hidden_size);
        if x_batch.len() != expected_io {
            return Err(flm_common::Error::InvalidShape(format!(
                "{ERR_X_BATCH_SHAPE}: got {}, expected {expected_io}",
                x_batch.len()
            )));
        }
        if out_batch.len() != expected_io {
            return Err(flm_common::Error::InvalidShape(format!(
                "{ERR_OUT_BATCH_SHAPE}: got {}, expected {expected_io}",
                out_batch.len()
            )));
        }

        let is_cpu_device = registry
            .device
            .as_any()
            .downcast_ref::<flm_ops::CpuDevice>()
            .is_some()
            || registry.device.name() == CPU_DEVICE_NAME;
        if is_cpu_device {
            self.forward_batch(
                x_batch,
                num_tokens,
                (conv_q, conv_k, conv_v),
                ssm,
                out_batch,
            );
            return Ok(());
        }

        let dev = registry.device.as_ref();
        sync_or_alloc_conv_state(dev, conv_q)?;
        sync_or_alloc_conv_state(dev, conv_k)?;
        sync_or_alloc_conv_state(dev, conv_v)?;
        sync_or_alloc_ssm_state(dev, ssm)?;

        let x_buf = TypedBuffer::<f32>::storage_from(dev, x_batch).compute()?;
        let out_buf = TypedBuffer::<f32>::storage(dev, expected_io).compute()?;

        let query_conv_buf = conv_q
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_CONV_DEVICE_BUF_MISSING.to_owned()))?;
        let key_conv_buf = conv_k
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_CONV_DEVICE_BUF_MISSING.to_owned()))?;
        let value_conv_buf = conv_v
            .device_buffer()
            .ok_or_else(|| flm_common::Error::Compute(ERR_CONV_DEVICE_BUF_MISSING.to_owned()))?;
        let ssm_state = ssm
            .device_state()
            .ok_or_else(|| flm_common::Error::Compute(ERR_SSM_DEVICE_BUF_MISSING.to_owned()))?;

        let mut cmd = CommandStream::recording(Arc::clone(&registry.device)).compute()?;
        let keep_alive = self.forward_batch_gpu_buf(
            &mut cmd,
            registry,
            (&x_buf, &out_buf),
            num_tokens,
            (query_conv_buf, key_conv_buf, value_conv_buf),
            ssm_state,
        )?;
        cmd.submit_and_wait().compute()?;
        drop(keep_alive);

        out_buf.read_into(out_batch).compute()?;
        conv_q.sync_from_device()?;
        conv_k.sync_from_device()?;
        conv_v.sync_from_device()?;
        ssm.sync_from_device()?;
        drop((x_buf, out_buf));
        Ok(())
    }
}
