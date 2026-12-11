//! GPU weight tensor representations and lazy K-quant / `BF16` kernel cache for
//! [`super::InklingGpuRunner`] (`Track L200`).

use std::{collections::BTreeMap, sync::Arc};

use flm_common::{DType, Error, Result, WeightScheme};
use flm_ops::{
    GpuTensor,
    kernels::{
        moe_kquant::compile_gather_qmv_kquant_kernel, qmv_kquant::compile_qmv_kquant_kernel,
        strata::compile_strata_bf16_gemv_kernel,
    },
};
use flm_quant::Q8_BLOCK_ELEMS;
use flm_safetensors::GgufTensorType;
use gpu_compute::{ComputeDevice, ComputeKernel};

use super::InklingGpuResidencyMode;

pub(super) const LOOP_CTRL_COUNT: usize = 4;

/// Maps a GGUF block/super-block quantization type to [`WeightScheme`] when served by
/// `qmv_kquant` / `moe_kquant`.
#[must_use]
pub(super) const fn gguf_to_kquant_scheme(dtype: GgufTensorType) -> Option<WeightScheme> {
    match dtype {
        GgufTensorType::Q8_0 => Some(WeightScheme::Affine8 {
            group: Q8_BLOCK_ELEMS,
        }),
        GgufTensorType::Q4_0 => Some(WeightScheme::Affine4 {
            group: Q8_BLOCK_ELEMS,
        }),
        GgufTensorType::Q6K => Some(WeightScheme::Q6K),
        GgufTensorType::Q5K => Some(WeightScheme::Q5K),
        GgufTensorType::Q4K => Some(WeightScheme::Q4K),
        GgufTensorType::Q3K => Some(WeightScheme::Q3K),
        GgufTensorType::Q2K => Some(WeightScheme::Q2K),
        GgufTensorType::Iq4Xs => Some(WeightScheme::Iq4Xs),
        GgufTensorType::Iq4Nl => Some(WeightScheme::Iq4Nl),
        _ => None,
    }
}

/// Deterministic total-order discriminant for [`GgufTensorType`] usable as a `BTreeMap` key.
#[must_use]
pub(super) const fn dtype_ord_key(dtype: GgufTensorType) -> u8 {
    match dtype {
        GgufTensorType::F32 => 0,
        GgufTensorType::F16 => 1,
        GgufTensorType::BF16 => 2,
        GgufTensorType::Q4_0 => 3,
        GgufTensorType::Q8_0 => 4,
        GgufTensorType::Q2K => 5,
        GgufTensorType::Q3K => 6,
        GgufTensorType::Q4K => 7,
        GgufTensorType::Q5K => 8,
        GgufTensorType::Q6K => 9,
        GgufTensorType::Iq4Nl => 10,
        GgufTensorType::Iq4Xs => 11,
        GgufTensorType::Nvfp4 => 12,
        _ => 255,
    }
}

/// Lazily populated device kernel cache for native GGUF K-quant and `BF16` projections.
#[derive(Debug, Default)]
pub(super) struct QuantKernelCache {
    qmv: BTreeMap<u8, Arc<dyn ComputeKernel>>,
    moe_gather: BTreeMap<u8, Arc<dyn ComputeKernel>>,
    bf16_gemv: Option<Arc<dyn ComputeKernel>>,
}

impl QuantKernelCache {
    pub(super) fn ensure_qmv(
        &mut self,
        device: &dyn ComputeDevice,
        dtype: GgufTensorType,
        scheme: WeightScheme,
    ) -> Result<()> {
        let key = dtype_ord_key(dtype);
        if let std::collections::btree_map::Entry::Vacant(slot) = self.qmv.entry(key) {
            let k = compile_qmv_kquant_kernel(device, scheme, DType::F32, false)?;
            slot.insert(k);
        }
        Ok(())
    }

    pub(super) fn ensure_moe_gather(
        &mut self,
        device: &dyn ComputeDevice,
        dtype: GgufTensorType,
        scheme: WeightScheme,
    ) -> Result<()> {
        let key = dtype_ord_key(dtype);
        if let std::collections::btree_map::Entry::Vacant(slot) = self.moe_gather.entry(key) {
            let k = compile_gather_qmv_kquant_kernel(device, scheme, DType::F32)?;
            slot.insert(k);
        }
        Ok(())
    }

    pub(super) fn ensure_bf16(&mut self, device: &dyn ComputeDevice) -> Result<()> {
        if self.bf16_gemv.is_none() {
            self.bf16_gemv = Some(compile_strata_bf16_gemv_kernel(device)?);
        }
        Ok(())
    }

    pub(super) fn qmv(&self, dtype: GgufTensorType) -> Result<&dyn ComputeKernel> {
        self.qmv
            .get(&dtype_ord_key(dtype))
            .map(Arc::as_ref)
            .ok_or_else(|| Error::Compute(format!("missing compiled qmv kernel for {dtype:?}")))
    }

    pub(super) fn moe_gather(&self, dtype: GgufTensorType) -> Result<&dyn ComputeKernel> {
        self.moe_gather
            .get(&dtype_ord_key(dtype))
            .map(Arc::as_ref)
            .ok_or_else(|| {
                Error::Compute(format!("missing compiled moe_gather kernel for {dtype:?}"))
            })
    }

    pub(super) fn bf16(&self) -> Result<&dyn ComputeKernel> {
        self.bf16_gemv
            .as_deref()
            .ok_or_else(|| Error::Compute("missing compiled strata_bf16_gemv kernel".to_owned()))
    }
}

/// Native quantized linear weight matrix resident on GPU.
#[derive(Debug)]
pub(super) enum GpuLinearWeight {
    Kquant {
        dtype: GgufTensorType,
        scheme: WeightScheme,
        words: GpuTensor,
        out_features: usize,
        in_features: usize,
    },
    Bf16 {
        words: GpuTensor,
        out_features: usize,
        in_features: usize,
    },
    F32 {
        weights: GpuTensor,
        out_features: usize,
        in_features: usize,
    },
}

/// One horizontal row slice of `output.weight` sized `<= max_storage_buffer_range`.
#[derive(Debug)]
pub(super) struct GpuOutputChunk {
    pub(super) row_start: usize,
    pub(super) row_count: usize,
    pub(super) offset_aligned: bool,
    pub(super) weight: GpuLinearWeight,
}

/// One contiguous bank of stacked expert weights sized `<= max_storage_buffer_range`.
#[derive(Debug)]
pub(super) struct GpuExpertBank {
    pub(super) bank_base: usize,
    pub(super) bank_count: usize,
    pub(super) buffer: GpuTensor,
}

/// Metadata for a lazy mmap-backed expert tensor used in [`InklingGpuResidencyMode::StreamedExperts`].
#[derive(Debug)]
pub(super) struct StreamedExpertMeta {
    pub(super) tensor_name: String,
    pub(super) dtype: GgufTensorType,
    pub(super) out_features: usize,
    pub(super) in_features: usize,
    pub(super) num_experts: usize,
    pub(super) expert_stride_words: usize,
    pub(super) nvfp4_scales: Option<Vec<f32>>,
}

/// Device storage representation of one 3D stacked routed MoE tensor `[in_dim, out_dim, num_experts]`.
#[derive(Debug)]
pub(super) enum GpuExpertStorage {
    ResidentNvfp4 {
        banks: Vec<GpuExpertBank>,
        scales: GpuTensor,
        num_experts: usize,
        expert_stride_words: usize,
        out_features: usize,
        in_features: usize,
    },
    ResidentKquant {
        dtype: GgufTensorType,
        scheme: WeightScheme,
        banks: Vec<GpuExpertBank>,
        num_experts: usize,
        expert_stride_words: usize,
        out_features: usize,
        in_features: usize,
    },
    ResidentF32 {
        experts: Vec<GpuTensor>,
        out_features: usize,
        in_features: usize,
    },
    Streamed(StreamedExpertMeta),
}

#[derive(Debug)]
pub(super) struct GpuGlobalAttnInputNorms {
    pub(super) q_inp_norm: GpuTensor,
    pub(super) k_inp_norm: GpuTensor,
    pub(super) v_inp_norm: GpuTensor,
    pub(super) k_conv_proj: GpuLinearWeight,
    pub(super) v_conv_proj: GpuLinearWeight,
}

#[derive(Debug)]
pub(super) enum GpuAttnInputNorms {
    Swa { attn_norm: GpuTensor },
    Global(Box<GpuGlobalAttnInputNorms>),
}

#[derive(Debug)]
pub(super) struct GpuPhysicalLayer {
    pub(super) is_swa: bool,
    pub(super) q_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) attn_res_query: Option<GpuTensor>,
    pub(super) attn_input_norms: GpuAttnInputNorms,
    pub(super) wq: GpuLinearWeight,
    pub(super) wk: GpuLinearWeight,
    pub(super) wv: GpuLinearWeight,
    pub(super) wo: GpuLinearWeight,
    pub(super) wqkv_gate: GpuLinearWeight,
    pub(super) attn_q_clip: GpuTensor,
    pub(super) attn_sink_proj: GpuLinearWeight,
    pub(super) attn_rel: GpuLinearWeight,
    pub(super) attn_rel_bias: GpuTensor,
    pub(super) attn_rel_clip: GpuTensor,
    pub(super) attn_k_conv: GpuTensor,
    pub(super) attn_v_conv: GpuTensor,
    pub(super) attn_post_conv: GpuTensor,
    pub(super) ffn_res_query: GpuTensor,
    pub(super) ffn_norm: GpuTensor,
    pub(super) ffn_gate_inp: GpuLinearWeight,
    pub(super) exp_probs_b: GpuTensor,
    pub(super) ffn_post_conv: GpuTensor,
    pub(super) gate_up_exps: GpuExpertStorage,
    pub(super) down_exps: GpuExpertStorage,
}

#[derive(Debug)]
pub(super) struct GpuLoopController {
    pub(super) down: GpuLinearWeight,
    pub(super) gain: GpuLinearWeight,
    pub(super) forget: GpuLinearWeight,
    pub(super) gate_rank: usize,
}

#[derive(Debug)]
pub(super) struct GpuLoopControllerLayer {
    pub(super) msg_query: GpuTensor,
    pub(super) ctrls: [GpuLoopController; LOOP_CTRL_COUNT],
}

pub(super) struct UploadedInklingWeights {
    pub(super) output_norm: GpuTensor,
    pub(super) output_res_query: GpuTensor,
    pub(super) output_chunks: Vec<GpuOutputChunk>,
    pub(super) layers: Vec<GpuPhysicalLayer>,
    pub(super) loop_layers: Vec<GpuLoopControllerLayer>,
    pub(super) quant_kernels: QuantKernelCache,
    pub(super) spine_bytes: u64,
    pub(super) expert_bytes: u64,
    pub(super) resolved_mode: InklingGpuResidencyMode,
}
