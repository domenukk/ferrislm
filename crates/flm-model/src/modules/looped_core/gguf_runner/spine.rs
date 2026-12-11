//! Pre-cached physical spine and loop controller weight loaders for [`super::InklingGgufRunner`].

use std::{sync::OnceLock, thread};

use flm_common::{Error, Result};
use flm_safetensors::{GgufMetadataValue, GgufTensorType};

use super::kernels::LOOP_CTRL_COUNT;
use crate::{
    arch::inkling::{
        InklingLoopConfig,
        namer::{
            GGUF_INKLING_ATTN_GATE, GGUF_INKLING_ATTN_K, GGUF_INKLING_ATTN_K_CONV,
            GGUF_INKLING_ATTN_NORM, GGUF_INKLING_ATTN_OUTPUT, GGUF_INKLING_ATTN_POST_CONV,
            GGUF_INKLING_ATTN_Q, GGUF_INKLING_ATTN_Q_CLIP, GGUF_INKLING_ATTN_REL,
            GGUF_INKLING_ATTN_REL_BIAS, GGUF_INKLING_ATTN_REL_CLIP, GGUF_INKLING_ATTN_RES_QUERY,
            GGUF_INKLING_ATTN_SINK_PROJ, GGUF_INKLING_ATTN_V, GGUF_INKLING_ATTN_V_CONV,
            GGUF_INKLING_CTRL_DOWN, GGUF_INKLING_CTRL_FORGET, GGUF_INKLING_CTRL_GAIN,
            GGUF_INKLING_EXP_PROBS_BIAS, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_INKLING_FFN_GATE_INP,
            GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_INKLING_FFN_NORM, GGUF_INKLING_FFN_POST_CONV,
            GGUF_INKLING_FFN_RES_QUERY, GGUF_INKLING_LOOP_MSG_QUERY, GGUF_SUFFIX_WEIGHT,
        },
    },
    modules::looped_core::{
        attn_rel::DynamicRelPosBias,
        gguf_loader::{
            GGUF_INKLING_ATTN_K_CONV_PROJ, GGUF_INKLING_ATTN_K_INP_NORM,
            GGUF_INKLING_ATTN_Q_INP_NORM, GGUF_INKLING_ATTN_V_CONV_PROJ,
            GGUF_INKLING_ATTN_V_INP_NORM, InklingGgufReader, LOOP_CTRL_TARGETS, blk_ctrl_name,
            blk_name, blk_stem_name,
        },
        kv_f32::{ONE_F32, ONE_USIZE, ZERO_F32, ZERO_USIZE, shape_err},
        safetensors_loader::InklingWeightReader,
    },
};

const GGUF_KEY_VOCAB_SIZE_UNPADDED: &str = "inkling2_loop.vocab_size_unpadded";
const MAX_WORKER_THREADS: usize = 8;
const ERR_INVALID_UNPADDED_VOCAB: &str = "invalid inkling2_loop.vocab_size_unpadded metadata";

#[derive(Debug)]
pub(super) enum AttnInputNorms {
    Swa {
        attn_norm: Vec<f32>,
    },
    Global {
        q_inp_norm: Vec<f32>,
        k_inp_norm: Vec<f32>,
        v_inp_norm: Vec<f32>,
        k_conv_proj: Vec<f32>,
        v_conv_proj: Vec<f32>,
    },
}

#[derive(Debug)]
pub(super) struct LazyExpertTensor {
    pub(super) name: String,
    pub(super) dtype: GgufTensorType,
    pub(super) row_bytes: usize,
    nvfp4_scales: Option<Vec<f32>>,
}

impl LazyExpertTensor {
    pub(super) fn scale_for_expert(&self, exp_idx: usize) -> Result<f32> {
        match &self.nvfp4_scales {
            Some(scales) => scales
                .get(exp_idx)
                .copied()
                .ok_or_else(|| shape_err(format!("NVFP4 scale OOB for '{}'", self.name))),
            None => Ok(ONE_F32),
        }
    }
}

#[derive(Debug)]
pub(super) struct PhysicalSpineLayer {
    pub(super) is_swa: bool,
    pub(super) q_heads: usize,
    pub(super) kv_heads: usize,
    pub(super) head_dim: usize,
    pub(super) attn_res_query: Option<Vec<f32>>,
    pub(super) attn_input_norms: AttnInputNorms,
    pub(super) wq: Vec<f32>,
    pub(super) wk: Vec<f32>,
    pub(super) wv: Vec<f32>,
    pub(super) wo: Vec<f32>,
    pub(super) wqkv_gate: Vec<f32>,
    pub(super) attn_q_clip: Vec<f32>,
    pub(super) attn_sink_proj: Vec<f32>,
    pub(super) attn_rel: Vec<f32>,
    pub(super) attn_rel_bias: Vec<f32>,
    pub(super) attn_rel_clip: Vec<f32>,
    pub(super) attn_k_conv: Vec<f32>,
    pub(super) attn_v_conv: Vec<f32>,
    pub(super) attn_post_conv: Vec<f32>,
    pub(super) ffn_res_query: Vec<f32>,
    pub(super) ffn_norm: Vec<f32>,
    pub(super) ffn_gate_inp: Vec<f32>,
    pub(super) exp_probs_b: Vec<f32>,
    pub(super) ffn_post_conv: Vec<f32>,
    pub(super) gate_up_exps: LazyExpertTensor,
    pub(super) down_exps: LazyExpertTensor,
    wht_rel_bias: OnceLock<DynamicRelPosBias>,
}

impl PhysicalSpineLayer {
    pub(super) fn wht_rel_bias_table(&self, cfg: &InklingLoopConfig) -> &DynamicRelPosBias {
        self.wht_rel_bias.get_or_init(|| {
            let d_rel = cfg.d_rel;
            let rel_extent = cfg.rel_extent;
            let head_stride = (rel_extent + ONE_USIZE) * d_rel;
            let mut table = vec![ZERO_F32; self.q_heads * head_stride];
            for dst_head in table.chunks_exact_mut(head_stride) {
                if let Some(prefix) = dst_head.get_mut(..self.attn_rel_bias.len()) {
                    prefix.copy_from_slice(&self.attn_rel_bias);
                }
            }
            DynamicRelPosBias {
                num_heads: self.q_heads,
                hidden_size: cfg.hidden_size,
                d_rel,
                rel_extent,
                rel_l2_clip_threshold: None,
                wr_proj: Vec::new(),
                rel_logits_proj: table,
            }
        })
    }
}

#[derive(Debug)]
pub(super) struct LoopController {
    pub(super) down: Vec<f32>,
    pub(super) gain: Vec<f32>,
    pub(super) forget: Vec<f32>,
}

#[derive(Debug)]
pub(super) struct LoopControllerLayer {
    pub(super) msg_query: Vec<f32>,
    pub(super) ctrls: [LoopController; LOOP_CTRL_COUNT],
}

pub(in crate::modules::looped_core) fn resolve_unpadded_vocab_size(
    reader: &InklingGgufReader,
) -> Result<usize> {
    let cfg = reader.config();
    let meta = reader.store().metadata();
    let parsed = match meta.get(GGUF_KEY_VOCAB_SIZE_UNPADDED) {
        Some(GgufMetadataValue::U32(n)) => usize::try_from(*n)
            .map_err(|err| Error::Config(format!("{ERR_INVALID_UNPADDED_VOCAB}: {err}")))?,
        Some(GgufMetadataValue::U64(n)) => usize::try_from(*n)
            .map_err(|err| Error::Config(format!("{ERR_INVALID_UNPADDED_VOCAB}: {err}")))?,
        Some(GgufMetadataValue::I32(n)) => usize::try_from(*n)
            .map_err(|err| Error::Config(format!("{ERR_INVALID_UNPADDED_VOCAB}: {err}")))?,
        Some(other) => {
            return Err(Error::Config(format!(
                "{ERR_INVALID_UNPADDED_VOCAB}: got {other:?}"
            )));
        }
        None => cfg.unpadded_vocab_size.unwrap_or(cfg.vocab_size),
    };
    if parsed == ZERO_USIZE || parsed > cfg.vocab_size {
        return Err(Error::Config(format!(
            "{ERR_INVALID_UNPADDED_VOCAB}: {parsed} outside 1..={}",
            cfg.vocab_size
        )));
    }
    Ok(parsed)
}

pub(super) fn detect_worker_threads() -> usize {
    match thread::available_parallelism() {
        Ok(n) => n.get().clamp(ONE_USIZE, MAX_WORKER_THREADS),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed to query available_parallelism; falling back to 1 worker thread"
            );
            ONE_USIZE
        }
    }
}

fn load_lazy_expert_tensor(
    reader: &InklingWeightReader,
    name: String,
    row_elems: usize,
    n_experts: usize,
) -> Result<LazyExpertTensor> {
    let meta = reader.tensor_meta(&name)?;
    let dtype = meta.dtype;
    let row_bytes = dtype.byte_len_for_numel(row_elems)?;
    let nvfp4_scales = if dtype == GgufTensorType::Nvfp4 {
        let mut scales = Vec::with_capacity(n_experts);
        for e in ZERO_USIZE..n_experts {
            scales.push(reader.read_nvfp4_expert_scale(&name, e)?);
        }
        Some(scales)
    } else {
        None
    };
    Ok(LazyExpertTensor {
        name,
        dtype,
        row_bytes,
        nvfp4_scales,
    })
}

pub(super) fn load_physical_spine_layer(
    reader: &InklingWeightReader,
    cfg: &InklingLoopConfig,
    ip: usize,
) -> Result<PhysicalSpineLayer> {
    let is_swa = cfg.is_physical_layer_local(ip);
    let (q_heads, kv_heads, head_dim) = if is_swa {
        (
            cfg.swa_num_attention_heads,
            cfg.swa_num_key_value_heads,
            cfg.swa_head_dim,
        )
    } else {
        (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        )
    };
    let attn_res_query = if ip > ZERO_USIZE {
        Some(reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_RES_QUERY))?)
    } else {
        None
    };
    let attn_input_norms = if is_swa {
        AttnInputNorms::Swa {
            attn_norm: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_NORM))?,
        }
    } else {
        AttnInputNorms::Global {
            q_inp_norm: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_Q_INP_NORM))?,
            k_inp_norm: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_K_INP_NORM))?,
            v_inp_norm: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_V_INP_NORM))?,
            k_conv_proj: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_K_CONV_PROJ))?,
            v_conv_proj: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_V_CONV_PROJ))?,
        }
    };
    let gate_up_name = blk_stem_name(ip, GGUF_INKLING_FFN_GATE_UP_EXPS, GGUF_SUFFIX_WEIGHT);
    let down_name = blk_stem_name(ip, GGUF_INKLING_FFN_DOWN_EXPS, GGUF_SUFFIX_WEIGHT);
    let gate_up_exps =
        load_lazy_expert_tensor(reader, gate_up_name, cfg.hidden_size, cfg.n_routed_experts)?;
    let down_exps = load_lazy_expert_tensor(
        reader,
        down_name,
        cfg.intermediate_size,
        cfg.n_routed_experts,
    )?;

    Ok(PhysicalSpineLayer {
        is_swa,
        q_heads,
        kv_heads,
        head_dim,
        attn_res_query,
        attn_input_norms,
        wq: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_Q))?,
        wk: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_K))?,
        wv: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_V))?,
        wo: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_OUTPUT))?,
        wqkv_gate: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_GATE))?,
        attn_q_clip: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_Q_CLIP))?,
        attn_sink_proj: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_SINK_PROJ))?,
        attn_rel: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_REL))?,
        attn_rel_bias: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_REL_BIAS))?,
        attn_rel_clip: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_REL_CLIP))?,
        attn_k_conv: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_K_CONV))?,
        attn_v_conv: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_V_CONV))?,
        attn_post_conv: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_ATTN_POST_CONV))?,
        ffn_res_query: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_FFN_RES_QUERY))?,
        ffn_norm: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_FFN_NORM))?,
        ffn_gate_inp: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_FFN_GATE_INP))?,
        exp_probs_b: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_EXP_PROBS_BIAS))?,
        ffn_post_conv: reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_FFN_POST_CONV))?,
        gate_up_exps,
        down_exps,
        wht_rel_bias: OnceLock::new(),
    })
}

pub(super) fn load_loop_controller_layer(
    reader: &InklingWeightReader,
    ip: usize,
) -> Result<LoopControllerLayer> {
    let msg_query = reader.read_tensor_f32(&blk_name(ip, GGUF_INKLING_LOOP_MSG_QUERY))?;
    let load_ctrl = |target: &str| -> Result<LoopController> {
        Ok(LoopController {
            down: reader.read_tensor_f32(&blk_ctrl_name(ip, target, GGUF_INKLING_CTRL_DOWN))?,
            gain: reader.read_tensor_f32(&blk_ctrl_name(ip, target, GGUF_INKLING_CTRL_GAIN))?,
            forget: reader.read_tensor_f32(&blk_ctrl_name(ip, target, GGUF_INKLING_CTRL_FORGET))?,
        })
    };
    let [tq, tk, tv, tffn] = LOOP_CTRL_TARGETS;
    Ok(LoopControllerLayer {
        msg_query,
        ctrls: [
            load_ctrl(tq)?,
            load_ctrl(tk)?,
            load_ctrl(tv)?,
            load_ctrl(tffn)?,
        ],
    })
}
