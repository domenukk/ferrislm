//! Assembly of `Dory 2.0` mixer stacks from either checkpoint format, and their `SafeTensors` names.

use std::sync::Arc;

use flm_common::{
    AttentionSpec, Error, GqaSpec, ModelSpec, Result,
    spec::{MixerKind, StateLoopSpec},
};
use flm_safetensors::SafeTensors;

use super::super::tensors::{load_quant_linear, load_tensor_as_f32};
use crate::modules::{
    gqa::{GqaAttention, GqaConfig, GqaProjections},
    linear::QuantLinear,
    mixer_stack::{
        AdapterWeights, BiasedMatrix, BlockConditioning, BlockConditioningWeights,
        DeltaProductGeometry, DeltaProductMixer, DeltaProductWeights, Mixer, MixerBlock,
        MixerStackRuntime, SquaredReluMlp, StateLoop, StateLoopWeights, pass_conditions,
    },
    norm::RmsNorm,
};

/// Function of a tensor in the model or in one of its blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TensorRole {
    // Model level.
    ConditionUp,
    ConditionDown,
    EntryGamma,
    EntryBeta,
    EntryNorm,
    ExitGate,
    InputMix,
    StateUpdate,
    StateAlpha,
    // Per block.
    InputNorm,
    Query,
    Key,
    Value,
    AttentionOut,
    Gate,
    Alpha,
    Beta,
    Decay,
    DtBias,
    Conv,
    MixerNorm,
    DeltaOut,
    MlpUp,
    MlpDown,
    LoopGamma,
    LoopBeta,
    LoopGate,
    AdapterDown,
    AdapterUp,
    AdapterGate,
}

/// Checkpoint position of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dory2Tensor {
    /// Owning block, `None` at model level.
    pub(crate) block: Option<usize>,
    pub(crate) role: TensorRole,
}

impl Dory2Tensor {
    const fn model(role: TensorRole) -> Self {
        Self { block: None, role }
    }

    /// A tensor of block `index`.
    pub(crate) const fn block(index: usize, role: TensorRole) -> Self {
        Self {
            block: Some(index),
            role,
        }
    }
}

/// A checkpoint that stores `Dory 2.0` tensors under its own names.
pub(crate) trait Dory2Source {
    /// Load a projection without bias.
    ///
    /// # Errors
    /// Returns [`Error`] if the tensor is missing or mis-shaped.
    fn linear(&self, tensor: Dory2Tensor, inputs: usize, outputs: usize) -> Result<QuantLinear>;

    /// Load `len` weights as `f32`.
    ///
    /// # Errors
    /// Returns [`Error`] if the tensor is missing or mis-shaped.
    fn weights(&self, tensor: Dory2Tensor, len: usize) -> Result<Vec<f32>>;

    /// Load the bias stored next to `tensor`.
    ///
    /// # Errors
    /// Returns [`Error`] if the bias is missing or mis-shaped.
    fn bias(&self, tensor: Dory2Tensor, len: usize) -> Result<Vec<f32>>;

    /// Load the per-head decay `-exp(A_log)` of `block`.
    ///
    /// # Errors
    /// Returns [`Error`] if the tensor is missing or mis-shaped.
    fn decay(&self, block: usize, heads: usize) -> Result<Vec<f32>>;
}

struct Assembler<'a> {
    source: &'a dyn Dory2Source,
    spec: &'a ModelSpec,
    state_loop: StateLoopSpec,
    delta: DeltaProductGeometry,
    attention: &'a GqaSpec,
    dense_width: usize,
    eps: f32,
}

/// Assemble the mixer stack described by `spec`, or `None` for other architectures.
///
/// # Errors
/// Returns [`Error`] if `spec` is incomplete or a tensor is missing or mis-shaped.
pub(crate) fn assemble_dory2(
    source: &dyn Dory2Source,
    spec: &ModelSpec,
    eps: f32,
) -> Result<Option<MixerStackRuntime>> {
    let Some(stack) = spec.quirks.mixer_stack() else {
        return Ok(None);
    };
    let (Some(state_loop), Some(delta)) = (stack.state_loop, stack.delta_product) else {
        return Ok(None);
    };
    let [AttentionSpec::Mamba2(values), AttentionSpec::Gqa(attention)] = spec.attn_cfgs.as_slice()
    else {
        return Err(Error::Config(
            "incomplete Dory 2.0 configuration".to_owned(),
        ));
    };
    let assembler = Assembler {
        source,
        spec,
        state_loop,
        delta: DeltaProductGeometry {
            value_heads: values.num_heads.get(),
            value_dim: values.head_dim,
            key_heads: delta.key_heads,
            key_dim: delta.key_dim,
            householder: delta.householder,
            conv_kernel: values.conv_kernel_size,
        },
        attention,
        dense_width: spec
            .mlp_cfgs
            .iter()
            .filter_map(|m| match m {
                flm_common::MlpSpec::Dense(d) => Some(d.intermediate),
                flm_common::MlpSpec::Moe(_) => None,
            })
            .fold(0, usize::max),
        eps,
    };
    let conditions = assembler.conditions()?;
    let first_output = state_loop
        .input_blocks
        .saturating_add(state_loop.recurrent_blocks);
    let last_condition = conditions.get(conditions.len().saturating_sub(1)..);
    let blocks = stack
        .blocks
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            let conditions = if index < state_loop.input_blocks {
                None
            } else if index < first_output {
                Some(conditions.as_slice())
            } else {
                last_condition
            };
            assembler.block(index, *kind, conditions)
        })
        .collect::<Result<Vec<_>>>()?;
    let recurrence = assembler.state_loop(&conditions)?;
    MixerStackRuntime::new(blocks)
        .with_state_loop(recurrence)
        .map(Some)
}

impl Assembler<'_> {
    const fn hidden(&self) -> usize {
        self.spec.dims.hidden_size
    }

    fn matrix(&self, tensor: Dory2Tensor, inputs: usize, outputs: usize) -> Result<BiasedMatrix> {
        BiasedMatrix::new(
            self.source
                .weights(tensor, inputs.saturating_mul(outputs))?,
            self.source.bias(tensor, outputs)?,
            inputs,
        )
    }

    fn norm(&self, tensor: Dory2Tensor) -> Result<RmsNorm> {
        let weight = self.source.weights(tensor, self.hidden())?;
        Ok(RmsNorm::new(self.hidden(), self.eps, weight))
    }

    fn conditions(&self) -> Result<Vec<Vec<f32>>> {
        let dim = self.state_loop.condition_dim;
        pass_conditions(
            &self.matrix(
                Dory2Tensor::model(TensorRole::ConditionUp),
                dim.saturating_mul(2),
                dim,
            )?,
            &self.matrix(Dory2Tensor::model(TensorRole::ConditionDown), dim, dim)?,
            self.state_loop.num_loops,
            self.state_loop.max_loops,
        )
    }

    fn state_loop(&self, conditions: &[Vec<f32>]) -> Result<StateLoop> {
        let (dim, hidden) = (self.state_loop.condition_dim, self.hidden());
        let from_condition = |t| self.matrix(Dory2Tensor::model(t), dim, hidden);
        let update = Dory2Tensor::model(TensorRole::StateUpdate);
        let weights = StateLoopWeights {
            entry_gamma: from_condition(TensorRole::EntryGamma)?,
            entry_beta: from_condition(TensorRole::EntryBeta)?,
            exit_gate: from_condition(TensorRole::ExitGate)?,
            input_mix: self
                .state_loop
                .input_mixing
                .then(|| from_condition(TensorRole::InputMix))
                .transpose()?,
            entry_norm: self.norm(Dory2Tensor::model(TensorRole::EntryNorm))?,
            update: self.source.linear(update, hidden, hidden)?,
            update_bias: self.source.bias(update, hidden)?,
            raw_alpha: self
                .source
                .weights(Dory2Tensor::model(TensorRole::StateAlpha), hidden)?,
        };
        StateLoop::new(self.state_loop, weights, conditions)
    }

    fn block(
        &self,
        index: usize,
        kind: MixerKind,
        conditions: Option<&[Vec<f32>]>,
    ) -> Result<MixerBlock> {
        let mixer = match kind {
            MixerKind::DeltaProduct => self.delta_product(index)?,
            MixerKind::Attention => self.attention(index)?,
            MixerKind::Dense => {
                let (hidden, width) = (self.hidden(), self.dense_width);
                Mixer::Dense(Box::new(SquaredReluMlp::new(
                    self.linear(index, TensorRole::MlpUp, hidden, width)?,
                    self.linear(index, TensorRole::MlpDown, width, hidden)?,
                )?))
            }
            MixerKind::Mamba2 | MixerKind::Moe => {
                return Err(Error::Config(format!(
                    "Dory 2.0 block {index} cannot be {kind:?}"
                )));
            }
        };
        Ok(MixerBlock {
            norm: self.norm(Dory2Tensor::block(index, TensorRole::InputNorm))?,
            mixer,
            conditioning: conditions
                .map(|c| BlockConditioning::new(self.conditioning(index)?, c))
                .transpose()?,
        })
    }

    fn linear(
        &self,
        index: usize,
        tensor: TensorRole,
        inputs: usize,
        outputs: usize,
    ) -> Result<QuantLinear> {
        self.source
            .linear(Dory2Tensor::block(index, tensor), inputs, outputs)
    }

    fn conditioning(&self, index: usize) -> Result<BlockConditioningWeights> {
        let (dim, hidden) = (self.state_loop.condition_dim, self.hidden());
        let from_condition = |t, outputs| self.matrix(Dory2Tensor::block(index, t), dim, outputs);
        Ok(BlockConditioningWeights {
            gamma: from_condition(TensorRole::LoopGamma, hidden)?,
            beta: from_condition(TensorRole::LoopBeta, hidden)?,
            gate: from_condition(TensorRole::LoopGate, hidden)?,
            adapter: self
                .state_loop
                .adapter_rank
                .map(|rank| {
                    Ok::<_, Error>(AdapterWeights {
                        down: self.linear(index, TensorRole::AdapterDown, hidden, rank)?,
                        up: self.linear(index, TensorRole::AdapterUp, rank, hidden)?,
                        gate: from_condition(TensorRole::AdapterGate, rank)?,
                    })
                })
                .transpose()?,
        })
    }

    fn attention(&self, index: usize) -> Result<Mixer> {
        let g = self.attention;
        let hidden = self.hidden();
        let q_dim = g.q_heads.get().saturating_mul(g.head_dim);
        let kv_dim = g.kv_heads.get().saturating_mul(g.head_dim);
        let cfg = GqaConfig {
            num_heads: g.q_heads.get(),
            num_kv_heads: g.kv_heads.get(),
            head_dim: g.head_dim,
            softcap: 0.0,
            sliding_window: 0,
            rope_theta: self.spec.rope.theta,
            rope_style: self.spec.rope.style,
            attn_output_gate: false,
            partial_rotary_factor: self.spec.rope.partial_rotary_factor,
        };
        cfg.validate()?;
        let projections = GqaProjections {
            q_proj: self.linear(index, TensorRole::Query, hidden, q_dim)?,
            k_proj: self.linear(index, TensorRole::Key, hidden, kv_dim)?,
            v_proj: self.linear(index, TensorRole::Value, hidden, kv_dim)?,
            o_proj: self.linear(index, TensorRole::AttentionOut, q_dim, hidden)?,
            q_norm: None,
            k_norm: None,
        };
        Ok(Mixer::Attention(Box::new(
            GqaAttention::new(cfg, projections).with_rope_mode(g.rope_mode),
        )))
    }

    fn delta_product(&self, index: usize) -> Result<Mixer> {
        let g = self.delta;
        let hidden = self.hidden();
        let (keys, values, heads) = (g.keys(), g.values(), g.value_heads);
        let linear = |tensor, outputs| self.linear(index, tensor, hidden, outputs);
        let floats = |tensor, len| self.source.weights(Dory2Tensor::block(index, tensor), len);
        let weights = DeltaProductWeights {
            query: linear(TensorRole::Query, keys)?,
            key: linear(TensorRole::Key, keys.saturating_mul(g.householder))?,
            value: linear(TensorRole::Value, values.saturating_mul(g.householder))?,
            gate: linear(TensorRole::Gate, values)?,
            alpha: linear(TensorRole::Alpha, heads)?,
            beta: linear(TensorRole::Beta, heads.saturating_mul(g.householder))?,
            conv: floats(TensorRole::Conv, g.conv_dim().saturating_mul(g.conv_kernel))?,
            dt_bias: floats(TensorRole::DtBias, heads)?,
            decay: self.source.decay(index, heads)?,
            norm: floats(TensorRole::MixerNorm, values)?,
            norm_eps: self.eps,
            out: self.linear(index, TensorRole::DeltaOut, values, hidden)?,
        };
        Ok(Mixer::DeltaProduct(Box::new(DeltaProductMixer::new(
            g, weights,
        )?)))
    }
}

const PREFIX_MODEL: &str = "model";
const PREFIX_BLOCKS: &str = "model.layers";
const SFX_WEIGHT: &str = ".weight";
const SFX_BIAS: &str = ".bias";

/// `SafeTensors` checkpoint in the published layout.
struct SafeTensorsSource<'a> {
    st: &'a Arc<SafeTensors>,
    quant_gs: usize,
}

/// Name without `.weight` / `.bias`.
fn tensor_stem(tensor: Dory2Tensor) -> String {
    let stem = match tensor.role {
        TensorRole::ConditionUp => "loop_conditioner.mlp.0",
        TensorRole::ConditionDown => "loop_conditioner.mlp.2",
        TensorRole::EntryGamma => "loop_seam.entry_gamma",
        TensorRole::EntryBeta => "loop_seam.entry_beta",
        TensorRole::EntryNorm => "loop_seam.entry_norm",
        TensorRole::ExitGate => "loop_seam.exit_gate",
        TensorRole::InputMix => "loop_seam.input_mix",
        TensorRole::StateUpdate => "state_update.proj",
        TensorRole::StateAlpha => "state_update.base_alpha_raw",
        TensorRole::InputNorm => "norm",
        TensorRole::Query => "mixer.q_proj",
        TensorRole::Key => "mixer.k_proj",
        TensorRole::Value => "mixer.v_proj",
        TensorRole::AttentionOut => "mixer.o_proj",
        TensorRole::Gate => "mixer.z_proj",
        TensorRole::Alpha => "mixer.a_proj",
        TensorRole::Beta => "mixer.b_proj",
        TensorRole::Decay => "mixer.A_log",
        TensorRole::DtBias => "mixer.dt_bias",
        TensorRole::Conv => "mixer.conv1d",
        TensorRole::MixerNorm => "mixer.norm",
        TensorRole::DeltaOut => "mixer.out_proj",
        TensorRole::MlpUp => "mixer.up_proj",
        TensorRole::MlpDown => "mixer.down_proj",
        TensorRole::LoopGamma => "loop_conditioning.gamma_head",
        TensorRole::LoopBeta => "loop_conditioning.beta_head",
        TensorRole::LoopGate => "loop_conditioning.gate_head",
        TensorRole::AdapterDown => "loop_conditioning.down_proj",
        TensorRole::AdapterUp => "loop_conditioning.up_proj",
        TensorRole::AdapterGate => "loop_conditioning.adapter_gate",
    };
    match tensor.block {
        Some(index) => format!("{PREFIX_BLOCKS}.{index}.{stem}"),
        None => format!("{PREFIX_MODEL}.{stem}"),
    }
}

impl SafeTensorsSource<'_> {
    fn floats(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let values = load_tensor_as_f32(self.st, name)?;
        if values.len() != len {
            return Err(Error::Tensor(format!(
                "'{name}' has {} elements, expected {len}",
                values.len()
            )));
        }
        Ok(values)
    }
}

impl Dory2Source for SafeTensorsSource<'_> {
    fn linear(&self, tensor: Dory2Tensor, inputs: usize, outputs: usize) -> Result<QuantLinear> {
        load_quant_linear(
            self.st,
            &tensor_stem(tensor),
            inputs,
            outputs,
            self.quant_gs,
        )
    }

    fn weights(&self, tensor: Dory2Tensor, len: usize) -> Result<Vec<f32>> {
        let mut name = tensor_stem(tensor);
        // These two are bare parameters.
        if !matches!(tensor.role, TensorRole::StateAlpha | TensorRole::DtBias) {
            name.push_str(SFX_WEIGHT);
        }
        self.floats(&name, len)
    }

    fn bias(&self, tensor: Dory2Tensor, len: usize) -> Result<Vec<f32>> {
        self.floats(&(tensor_stem(tensor) + SFX_BIAS), len)
    }

    fn decay(&self, block: usize, heads: usize) -> Result<Vec<f32>> {
        let name = tensor_stem(Dory2Tensor::block(block, TensorRole::Decay));
        let logs = self.floats(&name, heads)?;
        Ok(logs.iter().map(|a| -a.exp()).collect())
    }
}

/// Load the mixer stack of a `SafeTensors` checkpoint, or `None` for other architectures.
///
/// # Errors
/// Returns [`Error`] if a tensor is missing or does not fit the configured geometry.
pub(crate) fn load_dory2(
    st: &Arc<SafeTensors>,
    spec: &ModelSpec,
    (quant_gs, eps): (usize, f32),
) -> Result<Option<MixerStackRuntime>> {
    assemble_dory2(&SafeTensorsSource { st, quant_gs }, spec, eps)
}
