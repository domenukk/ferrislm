//! GGUF front end of `Dory 2.0` (`dory2`).

use std::sync::Arc;

use flm_common::{
    Dims, Error, HeadCount, Mamba2Spec, ModelSpec, QuantScheme, Result,
    spec::{MixerKind, StateLoopSpec},
};
use flm_safetensors::GgufMetadataValue as MV;

use super::{
    BLK_PFX, GgufLayerLoadCtx, GgufLayerLoadEnv,
    config::{GgufMetaMap, meta_bool_opt, meta_f64_opt, meta_usize_opt},
};
use crate::{
    arch::dory2::{Dory2Params, KV_CACHE_PER_LOOP, build_spec},
    loader::layers::dory2::{Dory2Source, Dory2Tensor, TensorRole, assemble_dory2},
    modules::{linear::QuantLinear, mixer_stack::MixerStackRuntime},
};

const KEY_HEAD_COUNT: &str = "attention.head_count";
const KEY_HEAD_COUNT_KV: &str = "attention.head_count_kv";
const KEY_KEY_LENGTH: &str = "attention.key_length";
const KEY_FFN_LENGTH: &str = "feed_forward_length";
const KEY_RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
const KEY_PATTERN: &str = "layer_pattern";
const KEY_INPUT_LAYERS: &str = "input_layer_count";
const KEY_RECURRENT_LAYERS: &str = "recurrent_layer_count";
const KEY_OUTPUT_LAYERS: &str = "output_layer_count";
const KEY_LOOPS: &str = "num_loops";
const KEY_CACHE_MODE: &str = "recurrent_kv_cache_mode";
const KEY_CONDITION_DIM: &str = "loop_conditioning.hidden_size";
const KEY_MAX_LOOPS: &str = "loop_conditioning.max_loops";
const KEY_ADAPTER_RANK: &str = "loop_adapter_rank";
const KEY_INPUT_MIXING: &str = "loop_input_mixing";
const KEY_CONV_KERNEL: &str = "ssm.conv_kernel";
const KEY_INNER_SIZE: &str = "ssm.inner_size";
const KEY_KEY_DIM: &str = "ssm.state_size";
/// The converter stores the number of value heads under this key.
const KEY_VALUE_HEADS: &str = "ssm.time_step_rank";
/// The converter stores the number of key heads under this key.
const KEY_KEY_HEADS: &str = "ssm.group_count";
const KEY_HOUSEHOLDER: &str = "ssm.householder_count";
const LETTER_DELTA_PRODUCT: char = 'M';
const LETTER_ATTENTION: char = '*';
const LETTER_DENSE: char = '-';
const PLANNING_GROUP_SIZE: usize = 64;
const SFX_WEIGHT: &str = ".weight";
const SFX_BIAS: &str = ".bias";

fn required<T>(value: Result<Option<T>>, arch: &str, key: &str) -> Result<T> {
    value?.ok_or_else(|| Error::Config(format!("missing GGUF metadata '{arch}.{key}'")))
}

fn text<'a>(meta: &'a GgufMetaMap, arch: &str, key: &str) -> Result<&'a str> {
    match meta.get(&format!("{arch}.{key}")) {
        Some(MV::String(value)) => Ok(value),
        other => Err(Error::Config(format!(
            "GGUF metadata '{arch}.{key}' must be a string, found {other:?}"
        ))),
    }
}

fn parse_pattern(pattern: &str) -> Result<Vec<MixerKind>> {
    pattern
        .chars()
        .map(|letter| match letter {
            LETTER_DELTA_PRODUCT => Ok(MixerKind::DeltaProduct),
            LETTER_ATTENTION => Ok(MixerKind::Attention),
            LETTER_DENSE => Ok(MixerKind::Dense),
            other => Err(Error::Config(format!(
                "unknown Dory 2.0 block type '{other}' in '{pattern}'"
            ))),
        })
        .collect()
}

/// Build the canonical `Dory 2.0` spec from GGUF metadata.
///
/// # Errors
/// Returns [`Error`] if a required key is missing, malformed, or asks for a shared attention cache.
pub(super) fn build_dory2_gguf_spec(
    arch: &str,
    dims: &Dims,
    meta: &GgufMetaMap,
) -> Result<ModelSpec> {
    let size = |key| required(meta_usize_opt(meta, arch, key), arch, key);
    let cache_mode = text(meta, arch, KEY_CACHE_MODE)?;
    if cache_mode != KV_CACHE_PER_LOOP {
        return Err(Error::Config(format!(
            "'{arch}.{KEY_CACHE_MODE}' = '{cache_mode}' is not supported"
        )));
    }
    let blocks = parse_pattern(text(meta, arch, KEY_PATTERN)?)?;
    let (inner, value_heads) = (size(KEY_INNER_SIZE)?, size(KEY_VALUE_HEADS)?);
    let value_dim = inner
        .checked_div(value_heads)
        .filter(|d| d.saturating_mul(value_heads) == inner)
        .ok_or_else(|| Error::Config(format!("{inner} channels for {value_heads} value heads")))?;
    let rank = size(KEY_ADAPTER_RANK)?;
    let params = Dory2Params {
        dims: *dims,
        blocks,
        output_blocks: size(KEY_OUTPUT_LAYERS)?,
        state_loop: StateLoopSpec {
            input_blocks: size(KEY_INPUT_LAYERS)?,
            recurrent_blocks: size(KEY_RECURRENT_LAYERS)?,
            num_loops: size(KEY_LOOPS)?,
            max_loops: size(KEY_MAX_LOOPS)?,
            condition_dim: size(KEY_CONDITION_DIM)?,
            adapter_rank: (rank > 0).then_some(rank),
            input_mixing: required(
                meta_bool_opt(meta, arch, KEY_INPUT_MIXING),
                arch,
                KEY_INPUT_MIXING,
            )?,
        },
        values: Mamba2Spec {
            num_heads: HeadCount::new(value_heads),
            head_dim: value_dim,
            d_state: size(KEY_KEY_DIM)?,
            conv_kernel_size: size(KEY_CONV_KERNEL)?,
        },
        key_heads: size(KEY_KEY_HEADS)?,
        householder: size(KEY_HOUSEHOLDER)?,
        q_heads: size(KEY_HEAD_COUNT)?,
        kv_heads: size(KEY_HEAD_COUNT_KV)?,
        head_dim: size(KEY_KEY_LENGTH)?,
        dense_width: size(KEY_FFN_LENGTH)?,
        norm_eps: required(meta_f64_opt(meta, arch, KEY_RMS_EPS), arch, KEY_RMS_EPS)?,
    };
    build_spec(
        params,
        QuantScheme::Affine8Bit {
            group_size: PLANNING_GROUP_SIZE,
        },
    )
}

/// Name without `.weight` / `.bias`.
fn tensor_stem(tensor: Dory2Tensor) -> String {
    let stem = match tensor.role {
        TensorRole::ConditionUp => "loop_cond_up",
        TensorRole::ConditionDown => "loop_cond_down",
        TensorRole::EntryGamma => "loop_entry_gamma",
        TensorRole::EntryBeta => "loop_entry_beta",
        TensorRole::EntryNorm => "loop_entry_norm",
        TensorRole::ExitGate => "loop_exit_gate",
        TensorRole::InputMix => "loop_input_mix",
        TensorRole::StateUpdate => "state_update",
        TensorRole::StateAlpha => "state_alpha",
        TensorRole::InputNorm => "attn_norm",
        TensorRole::Query => "attn_q",
        TensorRole::Key => "attn_k",
        TensorRole::Value => "attn_v",
        TensorRole::AttentionOut => "attn_output",
        TensorRole::Gate => "attn_gate",
        TensorRole::Alpha => "ssm_alpha",
        TensorRole::Beta => "ssm_beta",
        // Stored as `-exp(A_log)` already, without a `.weight` suffix.
        TensorRole::Decay => "ssm_a",
        TensorRole::DtBias => "ssm_dt",
        TensorRole::Conv => "ssm_conv1d",
        TensorRole::MixerNorm => "ssm_norm",
        TensorRole::DeltaOut => "ssm_out",
        TensorRole::MlpUp => "ffn_up",
        TensorRole::MlpDown => "ffn_down",
        TensorRole::LoopGamma => "loop_gamma",
        TensorRole::LoopBeta => "loop_beta",
        TensorRole::LoopGate => "loop_gate",
        TensorRole::AdapterDown => "loop_adapter_down",
        TensorRole::AdapterUp => "loop_adapter_up",
        TensorRole::AdapterGate => "loop_adapter_gate",
    };
    match tensor.block {
        Some(index) => format!("{BLK_PFX}.{index}.{stem}"),
        None => stem.to_owned(),
    }
}

struct GgufSource<'a> {
    ctx: GgufLayerLoadCtx<'a>,
}

impl Dory2Source for GgufSource<'_> {
    fn linear(&self, tensor: Dory2Tensor, inputs: usize, outputs: usize) -> Result<QuantLinear> {
        self.ctx
            .lin_name(&(tensor_stem(tensor) + SFX_WEIGHT), inputs, outputs)
    }

    fn weights(&self, tensor: Dory2Tensor, len: usize) -> Result<Vec<f32>> {
        let suffix = if tensor.role == TensorRole::DtBias {
            SFX_BIAS
        } else {
            SFX_WEIGHT
        };
        self.ctx.fv(&(tensor_stem(tensor) + suffix), len)
    }

    fn bias(&self, tensor: Dory2Tensor, len: usize) -> Result<Vec<f32>> {
        self.ctx.fv(&(tensor_stem(tensor) + SFX_BIAS), len)
    }

    fn decay(&self, block: usize, heads: usize) -> Result<Vec<f32>> {
        let name = tensor_stem(Dory2Tensor::block(block, TensorRole::Decay));
        self.ctx.fv(&name, heads)
    }
}

/// Load the mixer stack of a GGUF checkpoint, or `None` for other architectures.
///
/// # Errors
/// Returns [`Error`] if a tensor is missing or does not fit the configured geometry.
pub(super) fn load_gguf_dory2(
    env: &GgufLayerLoadEnv<'_>,
) -> Result<Option<Arc<MixerStackRuntime>>> {
    let ctx = GgufLayerLoadCtx {
        store: env.store,
        context: env.context,
        namer: env.namer,
        spec: env.spec,
        layer_idx: 0,
        eps: env.eps,
        hadamard: env.hadamard,
    };
    Ok(assemble_dory2(&GgufSource { ctx }, env.spec, env.eps)?.map(Arc::new))
}
