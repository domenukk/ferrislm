//! `SafeTensors` loading of `Nemotron-H` mixer stacks (`backbone.layers.{i}.mixer.*`).

use std::sync::Arc;

use flm_common::{
    AttentionSpec, Error, MlpSpec, ModelSpec, MoeSpec, Result, RoutingSpec, spec::MixerKind,
};
use flm_safetensors::SafeTensors;

use super::super::tensors::{load_quant_linear, load_rmsnorm, load_tensor_as_f32};
use crate::modules::{
    gqa::{GqaAttention, GqaConfig, GqaProjections},
    linear::QuantLinear,
    mixer_stack::{
        ExpertRouter, Mamba2Geometry, Mamba2Mixer, Mamba2Weights, Mixer, MixerBlock,
        MixerStackRuntime, SquaredReluMlp, SquaredReluMoe,
    },
};

const PREFIX_BLOCKS: &str = "backbone.layers";

/// The configurations every `Nemotron-H` block draws from.
pub(crate) struct NemotronHConfigs<'a> {
    pub(crate) mamba: Mamba2Geometry,
    pub(crate) attention: &'a flm_common::GqaSpec,
    pub(crate) dense_width: usize,
    pub(crate) moe: Option<&'a MoeSpec>,
}

impl<'a> NemotronHConfigs<'a> {
    /// Collect the block configurations of `spec`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `spec` is not a `Nemotron-H` spec.
    pub(crate) fn from_spec(spec: &'a ModelSpec) -> Result<Self> {
        let incomplete = || Error::Config("incomplete Nemotron-H configuration".to_owned());
        let groups = spec
            .quirks
            .mixer_stack()
            .map(|s| s.mamba_groups)
            .ok_or_else(incomplete)?;
        let mamba = spec
            .attn_cfgs
            .iter()
            .find_map(|a| match a {
                AttentionSpec::Mamba2(m) => Some(Mamba2Geometry {
                    num_heads: m.num_heads.get(),
                    head_dim: m.head_dim,
                    d_state: m.d_state,
                    num_groups: groups,
                    conv_kernel: m.conv_kernel_size,
                }),
                _ => None,
            })
            .ok_or_else(incomplete)?;
        let attention = spec
            .attn_cfgs
            .iter()
            .find_map(|a| match a {
                AttentionSpec::Gqa(g) => Some(g),
                _ => None,
            })
            .ok_or_else(incomplete)?;
        let dense_width = spec
            .mlp_cfgs
            .iter()
            .filter_map(|m| match m {
                MlpSpec::Dense(d) => Some(d.intermediate),
                MlpSpec::Moe(_) => None,
            })
            .max()
            .ok_or_else(incomplete)?;
        let moe = spec.mlp_cfgs.iter().find_map(|m| match m {
            MlpSpec::Moe(moe) => Some(moe),
            MlpSpec::Dense(_) => None,
        });
        Ok(Self {
            mamba,
            attention,
            dense_width,
            moe,
        })
    }

    /// Build the attention mixer from its projections.
    ///
    /// # Errors
    /// Returns [`Error`] if the head geometry is invalid.
    pub(crate) fn attention_mixer(
        &self,
        spec: &ModelSpec,
        projections: GqaProjections,
    ) -> Result<Mixer> {
        let g = self.attention;
        let cfg = GqaConfig {
            num_heads: g.q_heads.get(),
            num_kv_heads: g.kv_heads.get(),
            head_dim: g.head_dim,
            softcap: 0.0,
            sliding_window: 0,
            rope_theta: spec.rope.theta,
            rope_style: spec.rope.style,
            attn_output_gate: false,
            partial_rotary_factor: spec.rope.partial_rotary_factor,
        };
        cfg.validate()?;
        let gqa = GqaAttention::new(cfg, projections).with_rope_mode(g.rope_mode);
        Ok(Mixer::Attention(Box::new(gqa)))
    }

    /// Mixture-of-experts configuration, required by [`MixerKind::Moe`] blocks.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the spec has none.
    pub(crate) fn require_moe(&self) -> Result<&'a MoeSpec> {
        self.moe
            .ok_or_else(|| Error::Config("missing mixture-of-experts configuration".to_owned()))
    }
}

/// Combine router tensors with the routing constants of `moe`.
///
/// # Errors
/// Returns [`Error::Config`] if the routing is not sigmoid top-k with a selection bias.
pub(crate) fn expert_router(
    moe: &MoeSpec,
    weight: Vec<f32>,
    selection_bias: Vec<f32>,
) -> Result<ExpertRouter> {
    let RoutingSpec::SigmoidGroupTopK(routing) = &moe.routing else {
        return Err(Error::Config("unexpected expert routing".to_owned()));
    };
    Ok(ExpertRouter {
        weight,
        selection_bias,
        top_k: moe.top_k.get(),
        normalize: routing.norm_topk,
        scaling: routing.scaling,
    })
}

/// Error for a block type that `Nemotron-H` does not have.
pub(crate) fn unexpected_block(index: usize, kind: MixerKind) -> Error {
    Error::Config(format!("Nemotron-H block {index} cannot be {kind:?}"))
}

struct BlockLoader<'a> {
    st: &'a Arc<SafeTensors>,
    index: usize,
    hidden: usize,
    quant_gs: usize,
}

impl BlockLoader<'_> {
    fn name(&self, suffix: &str) -> String {
        format!("{PREFIX_BLOCKS}.{}.{suffix}", self.index)
    }

    fn linear(&self, suffix: &str, in_dim: usize, out_dim: usize) -> Result<QuantLinear> {
        load_quant_linear(self.st, &self.name(suffix), in_dim, out_dim, self.quant_gs)
    }

    fn floats(&self, suffix: &str) -> Result<Vec<f32>> {
        load_tensor_as_f32(self.st, &self.name(suffix))
    }

    fn mlp(&self, prefix: &str, width: usize) -> Result<SquaredReluMlp> {
        SquaredReluMlp::new(
            self.linear(&format!("{prefix}.up_proj"), self.hidden, width)?,
            self.linear(&format!("{prefix}.down_proj"), width, self.hidden)?,
        )
    }

    fn mamba2(&self, geometry: Mamba2Geometry, norm_eps: f32) -> Result<Mixer> {
        let inner = geometry.inner_dim();
        let decay = self
            .floats("mixer.A_log")?
            .iter()
            .map(|a| -a.exp())
            .collect();
        let weights = Mamba2Weights {
            in_proj: self.linear("mixer.in_proj", self.hidden, geometry.in_proj_dim())?,
            conv: self.floats("mixer.conv1d.weight")?,
            conv_bias: self.floats("mixer.conv1d.bias")?,
            dt_bias: self.floats("mixer.dt_bias")?,
            decay,
            skip: self.floats("mixer.D")?,
            norm: self.floats("mixer.norm.weight")?,
            norm_eps,
            out_proj: self.linear("mixer.out_proj", inner, self.hidden)?,
        };
        Ok(Mixer::Mamba2(Box::new(Mamba2Mixer::new(
            geometry, weights,
        )?)))
    }

    fn moe(&self, moe: &MoeSpec) -> Result<Mixer> {
        let router = expert_router(
            moe,
            self.floats("mixer.gate.weight")?,
            self.floats("mixer.gate.e_score_correction_bias")?,
        )?;
        let experts = (0..moe.n_routed.get())
            .map(|e| self.mlp(&format!("mixer.experts.{e}"), moe.intermediate))
            .collect::<Result<Vec<_>>>()?;
        let shared_width = moe.shared.as_ref().map_or(0, |s| s.intermediate);
        let shared = self.mlp("mixer.shared_experts", shared_width)?;
        Ok(Mixer::Moe(Box::new(SquaredReluMoe::new(
            router, experts, shared,
        )?)))
    }
}

/// Load every block of the mixer stack described by `spec`, or `None` for other architectures.
///
/// # Errors
/// Returns [`Error`] if a tensor is missing or does not fit the configured geometry.
pub(crate) fn load_mixer_stack(
    st: &Arc<SafeTensors>,
    spec: &ModelSpec,
    (quant_gs, eps): (usize, f32),
) -> Result<Option<MixerStackRuntime>> {
    let Some(stack) = spec.quirks.mixer_stack() else {
        return Ok(None);
    };
    if stack.state_loop.is_some() {
        return super::dory2::load_dory2(st, spec, (quant_gs, eps));
    }
    let configs = NemotronHConfigs::from_spec(spec)?;
    let hidden = spec.dims.hidden_size;
    let blocks = stack
        .blocks
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let block = BlockLoader {
                st,
                index,
                hidden,
                quant_gs,
            };
            let mixer = match kind {
                MixerKind::Mamba2 => block.mamba2(configs.mamba, eps)?,
                MixerKind::Attention => {
                    let g = configs.attention;
                    let q_dim = g.q_heads.get().saturating_mul(g.head_dim);
                    let kv_dim = g.kv_heads.get().saturating_mul(g.head_dim);
                    configs.attention_mixer(
                        spec,
                        GqaProjections {
                            q_proj: block.linear("mixer.q_proj", hidden, q_dim)?,
                            k_proj: block.linear("mixer.k_proj", hidden, kv_dim)?,
                            v_proj: block.linear("mixer.v_proj", hidden, kv_dim)?,
                            o_proj: block.linear("mixer.o_proj", q_dim, hidden)?,
                            q_norm: None,
                            k_norm: None,
                        },
                    )?
                }
                MixerKind::Dense => {
                    Mixer::Dense(Box::new(block.mlp("mixer", configs.dense_width)?))
                }
                MixerKind::Moe => block.moe(configs.require_moe()?)?,
                MixerKind::DeltaProduct => return Err(unexpected_block(index, *kind)),
            };
            Ok(MixerBlock {
                norm: load_rmsnorm(st, &block.name("norm.weight"), hidden, eps)?,
                mixer,
                conditioning: None,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(MixerStackRuntime::new(blocks)))
}
