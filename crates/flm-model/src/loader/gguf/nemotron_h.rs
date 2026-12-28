//! GGUF front end of `Nemotron-H` (`nemotron_h`, `nemotron_h_moe`).

use std::sync::Arc;

use flm_common::{
    Dims, Error, HeadCount, Mamba2Spec, ModelSpec, MoeSpec, QuantScheme, Result, spec::MixerKind,
};

use super::{
    GgufLayerLoadCtx, GgufLayerLoadEnv,
    config::{GgufMetaMap, meta_bool_opt, meta_f32_opt, meta_f64_opt, meta_usize_opt},
    io::load_rmsnorm,
    lfm3::meta_usize_vec,
};
use crate::{
    arch::nemotron_h::{NemotronHMoe, NemotronHParams, build_spec},
    loader::layers::nemotron_h::{NemotronHConfigs, expert_router, unexpected_block},
    modules::{
        gqa::GqaProjections,
        linear::QuantLinear,
        mixer_stack::{
            Mamba2Geometry, Mamba2Mixer, Mamba2Weights, Mixer, MixerBlock, MixerStackRuntime,
            SquaredReluMlp, SquaredReluMoe,
        },
    },
};

const KEY_HEAD_COUNT: &str = "attention.head_count";
const KEY_HEAD_COUNT_KV: &str = "attention.head_count_kv";
const KEY_KEY_LENGTH: &str = "attention.key_length";
const KEY_FFN_LENGTH: &str = "feed_forward_length";
const KEY_RMS_EPS: &str = "attention.layer_norm_rms_epsilon";
const KEY_CONV_KERNEL: &str = "ssm.conv_kernel";
const KEY_STATE_SIZE: &str = "ssm.state_size";
const KEY_GROUP_COUNT: &str = "ssm.group_count";
const KEY_INNER_SIZE: &str = "ssm.inner_size";
/// The converter stores the number of SSM heads under this key.
const KEY_SSM_HEADS: &str = "ssm.time_step_rank";
const KEY_EXPERT_COUNT: &str = "expert_count";
const KEY_EXPERT_USED: &str = "expert_used_count";
const KEY_EXPERT_GROUPS: &str = "expert_group_count";
const KEY_EXPERT_WIDTH: &str = "expert_feed_forward_length";
const KEY_SHARED_WIDTH: &str = "expert_shared_feed_forward_length";
const KEY_EXPERT_SCALE: &str = "expert_weights_scale";
const KEY_EXPERT_NORM: &str = "expert_weights_norm";
const EXPERTS_UP: &str = "ffn_up_exps.weight";
const EXPERTS_DOWN: &str = "ffn_down_exps.weight";
const PLANNING_GROUP_SIZE: usize = 64;

fn required<T>(value: Result<Option<T>>, arch: &str, key: &str) -> Result<T> {
    value?.ok_or_else(|| Error::Config(format!("missing GGUF metadata '{arch}.{key}'")))
}

/// Classify every block by its per-layer head and feed-forward sizes.
fn block_kinds(kv_heads: &[usize], widths: &[usize], has_experts: bool) -> Result<Vec<MixerKind>> {
    if kv_heads.len() != widths.len() {
        return Err(Error::Config(format!(
            "per-block metadata lists {} head counts and {} widths",
            kv_heads.len(),
            widths.len()
        )));
    }
    kv_heads
        .iter()
        .zip(widths)
        .enumerate()
        .map(|(block, (&heads, &width))| match (heads, width) {
            (0, 0) => Ok(MixerKind::Mamba2),
            (_, 0) => Ok(MixerKind::Attention),
            (0, _) if has_experts => Ok(MixerKind::Moe),
            (0, _) => Ok(MixerKind::Dense),
            _ => Err(Error::Config(format!(
                "block {block} declares both attention and a feed-forward width"
            ))),
        })
        .collect()
}

/// Build the canonical `Nemotron-H` spec from GGUF metadata.
///
/// # Errors
/// Returns [`Error`] if a required key is missing, malformed, or describes grouped routing.
pub(super) fn build_nemotron_h_gguf_spec(
    arch: &str,
    dims: &Dims,
    meta: &GgufMetaMap,
) -> Result<ModelSpec> {
    let size = |key| required(meta_usize_opt(meta, arch, key), arch, key);
    let num_blocks = dims.num_hidden_layers;
    let per_block = |key| required(meta_usize_vec(meta, arch, key, num_blocks), arch, key);
    let kv_heads = per_block(KEY_HEAD_COUNT_KV)?;
    let widths = per_block(KEY_FFN_LENGTH)?;
    let num_experts = meta_usize_opt(meta, arch, KEY_EXPERT_COUNT)?.filter(|n| *n > 0);
    let max_of = |values: &[usize]| values.iter().copied().fold(0, usize::max);
    let moe = if let Some(num_experts) = num_experts {
        let groups = meta_usize_opt(meta, arch, KEY_EXPERT_GROUPS)?.unwrap_or(1);
        if groups != 1 {
            return Err(Error::Config(format!(
                "'{arch}.{KEY_EXPERT_GROUPS}' = {groups}: grouped expert routing is not supported"
            )));
        }
        Some(NemotronHMoe {
            num_experts,
            top_k: size(KEY_EXPERT_USED)?,
            expert_width: size(KEY_EXPERT_WIDTH)?,
            shared_width: size(KEY_SHARED_WIDTH)?,
            scaling: required(
                meta_f32_opt(meta, arch, KEY_EXPERT_SCALE),
                arch,
                KEY_EXPERT_SCALE,
            )?,
            normalize: required(
                meta_bool_opt(meta, arch, KEY_EXPERT_NORM),
                arch,
                KEY_EXPERT_NORM,
            )?,
        })
    } else {
        None
    };
    let ssm_heads = size(KEY_SSM_HEADS)?;
    let inner = size(KEY_INNER_SIZE)?;
    let head_dim = inner
        .checked_div(ssm_heads)
        .filter(|d| d.saturating_mul(ssm_heads) == inner)
        .ok_or_else(|| Error::Config(format!("{inner} SSM channels for {ssm_heads} heads")))?;
    let params = NemotronHParams {
        dims: *dims,
        blocks: block_kinds(&kv_heads, &widths, moe.is_some())?,
        mamba: Mamba2Spec {
            num_heads: HeadCount::new(ssm_heads),
            head_dim,
            d_state: size(KEY_STATE_SIZE)?,
            conv_kernel_size: size(KEY_CONV_KERNEL)?,
        },
        mamba_groups: size(KEY_GROUP_COUNT)?,
        q_heads: max_of(&per_block(KEY_HEAD_COUNT)?),
        kv_heads: max_of(&kv_heads),
        head_dim: size(KEY_KEY_LENGTH)?,
        dense_width: max_of(&widths),
        moe,
        norm_eps: required(meta_f64_opt(meta, arch, KEY_RMS_EPS), arch, KEY_RMS_EPS)?,
    };
    let quant = QuantScheme::Affine8Bit {
        group_size: PLANNING_GROUP_SIZE,
    };
    build_spec(params, quant)
}

fn floats(ctx: &GgufLayerLoadCtx<'_>, suffix: &str, len: usize) -> Result<Vec<f32>> {
    ctx.fv(&ctx.blk(suffix), len)
}

fn linear(
    ctx: &GgufLayerLoadCtx<'_>,
    suffix: &str,
    in_dim: usize,
    out_dim: usize,
) -> Result<QuantLinear> {
    ctx.lin_name(&ctx.blk(suffix), in_dim, out_dim)
}

fn load_mamba2(ctx: &GgufLayerLoadCtx<'_>, geometry: Mamba2Geometry) -> Result<Mixer> {
    let hidden = ctx.spec.dims.hidden_size;
    let (inner, heads) = (geometry.inner_dim(), geometry.num_heads);
    let conv_len = geometry.conv_dim().saturating_mul(geometry.conv_kernel);
    let weights = Mamba2Weights {
        in_proj: linear(ctx, "ssm_in.weight", hidden, geometry.in_proj_dim())?,
        conv: floats(ctx, "ssm_conv1d.weight", conv_len)?,
        conv_bias: floats(ctx, "ssm_conv1d.bias", geometry.conv_dim())?,
        dt_bias: floats(ctx, "ssm_dt.bias", heads)?,
        // Stored as `-exp(A_log)` already.
        decay: floats(ctx, "ssm_a", heads)?,
        skip: floats(ctx, "ssm_d", heads)?,
        norm: floats(ctx, "ssm_norm.weight", inner)?,
        norm_eps: ctx.eps,
        out_proj: linear(ctx, "ssm_out.weight", inner, hidden)?,
    };
    Ok(Mixer::Mamba2(Box::new(Mamba2Mixer::new(
        geometry, weights,
    )?)))
}

fn load_moe(ctx: &GgufLayerLoadCtx<'_>, moe: &MoeSpec) -> Result<Mixer> {
    let hidden = ctx.spec.dims.hidden_size;
    let (count, width) = (moe.n_routed.get(), moe.intermediate);
    let router = expert_router(
        moe,
        floats(ctx, "ffn_gate_inp.weight", count.saturating_mul(hidden))?,
        floats(ctx, "exp_probs_b.bias", count)?,
    )?;
    let (up, down) = (ctx.blk(EXPERTS_UP), ctx.blk(EXPERTS_DOWN));
    let load_expert = |e: usize| {
        SquaredReluMlp::new(
            ctx.exp(Some(&up), EXPERTS_UP, (count, e), (hidden, width), true)?,
            ctx.exp(Some(&down), EXPERTS_DOWN, (count, e), (width, hidden), true)?,
        )
    };
    // Repacking an expert is CPU bound, and a checkpoint holds thousands of them.
    let threads = std::thread::available_parallelism()?.get();
    let per_thread = count.div_ceil(threads).max(1);
    let experts = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..count)
            .step_by(per_thread)
            .map(|start| {
                let end = start.saturating_add(per_thread).min(count);
                scope.spawn(move || (start..end).map(load_expert).collect::<Result<Vec<_>>>())
            })
            .collect();
        let mut experts = Vec::with_capacity(count);
        for worker in workers {
            let loaded = worker
                .join()
                .map_err(|_panic| Error::Tensor("expert loader thread panicked".to_owned()))?;
            experts.extend(loaded?);
        }
        Ok::<_, Error>(experts)
    })?;
    let shared_width = moe.shared.as_ref().map_or(0, |s| s.intermediate);
    let shared = SquaredReluMlp::new(
        linear(ctx, "ffn_up_shexp.weight", hidden, shared_width)?,
        linear(ctx, "ffn_down_shexp.weight", shared_width, hidden)?,
    )?;
    Ok(Mixer::Moe(Box::new(SquaredReluMoe::new(
        router, experts, shared,
    )?)))
}

fn load_attention(ctx: &GgufLayerLoadCtx<'_>, configs: &NemotronHConfigs<'_>) -> Result<Mixer> {
    let hidden = ctx.spec.dims.hidden_size;
    let g = configs.attention;
    let q_dim = g.q_heads.get().saturating_mul(g.head_dim);
    let kv_dim = g.kv_heads.get().saturating_mul(g.head_dim);
    configs.attention_mixer(
        ctx.spec,
        GqaProjections {
            q_proj: linear(ctx, "attn_q.weight", hidden, q_dim)?,
            k_proj: linear(ctx, "attn_k.weight", hidden, kv_dim)?,
            v_proj: linear(ctx, "attn_v.weight", hidden, kv_dim)?,
            o_proj: linear(ctx, "attn_output.weight", q_dim, hidden)?,
            q_norm: None,
            k_norm: None,
        },
    )
}

/// Load every block of the mixer stack described by `env.spec`, or `None` for other architectures.
///
/// # Errors
/// Returns [`Error`] if a tensor is missing or does not fit the configured geometry.
pub(super) fn load_gguf_mixer_stack(
    env: &GgufLayerLoadEnv<'_>,
) -> Result<Option<Arc<MixerStackRuntime>>> {
    let Some(stack) = env.spec.quirks.mixer_stack() else {
        return Ok(None);
    };
    if stack.state_loop.is_some() {
        return super::dory2::load_gguf_dory2(env);
    }
    let configs = NemotronHConfigs::from_spec(env.spec)?;
    let hidden = env.spec.dims.hidden_size;
    let blocks = stack
        .blocks
        .iter()
        .enumerate()
        .map(|(layer_idx, kind)| {
            let ctx = GgufLayerLoadCtx {
                store: env.store,
                context: env.context,
                namer: env.namer,
                spec: env.spec,
                layer_idx,
                eps: env.eps,
                hadamard: env.hadamard,
            };
            let mixer = match kind {
                MixerKind::Mamba2 => load_mamba2(&ctx, configs.mamba)?,
                MixerKind::Attention => load_attention(&ctx, &configs)?,
                MixerKind::Dense => Mixer::Dense(Box::new(SquaredReluMlp::new(
                    linear(&ctx, "ffn_up.weight", hidden, configs.dense_width)?,
                    linear(&ctx, "ffn_down.weight", configs.dense_width, hidden)?,
                )?)),
                MixerKind::Moe => load_moe(&ctx, configs.require_moe()?)?,
                MixerKind::DeltaProduct => return Err(unexpected_block(layer_idx, *kind)),
            };
            let norm_name = ctx.blk("attn_norm.weight");
            Ok(MixerBlock {
                norm: load_rmsnorm(env.store, &norm_name, hidden, env.eps, env.spec.norm.kind)?,
                mixer,
                conditioning: None,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(Arc::new(MixerStackRuntime::new(blocks))))
}
