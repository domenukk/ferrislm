//! Host runtime for stacks of single-mixer blocks (`Nemotron-H`, `Dory 2.0`).
//!
//! Every block computes `h += mixer(norm(h))`. Stateful mixers own one entry of
//! [`ModelState::layers`] each, in execution order, so sessions, snapshots, and resets work as for
//! any other model. A looped block owns one entry per pass. The generic decoder layers of such a model are empty placeholders.

pub mod conditioning;
pub mod delta_product;
pub mod feed_forward;
pub mod mamba2;
pub mod ops;
pub mod state_loop;

use flm_common::{Error, Result};

pub use self::{
    conditioning::{
        AdapterWeights, BiasedMatrix, BlockConditioning, BlockConditioningWeights, pass_conditions,
    },
    delta_product::{DeltaProductGeometry, DeltaProductMixer, DeltaProductWeights},
    feed_forward::{ExpertRouter, SquaredReluMlp, SquaredReluMoe},
    mamba2::{Mamba2Geometry, Mamba2Mixer, Mamba2Weights},
    state_loop::{StateLoop, StateLoopWeights},
};
use crate::{
    model::{LayerState, Model, ModelState},
    modules::{gqa::GqaAttention, norm::RmsNorm},
};

/// The mixer of one block.
#[derive(Debug, Clone)]
pub enum Mixer {
    /// Causal grouped-query attention.
    Attention(Box<GqaAttention>),
    /// Grouped `Mamba-2`.
    Mamba2(Box<Mamba2Mixer>),
    /// Gated delta product.
    DeltaProduct(Box<DeltaProductMixer>),
    /// Dense squared-`ReLU` MLP.
    Dense(Box<SquaredReluMlp>),
    /// Squared-`ReLU` mixture of experts.
    Moe(Box<SquaredReluMoe>),
}

impl Mixer {
    /// Whether the mixer owns an entry of [`ModelState::layers`].
    #[must_use]
    pub const fn is_stateful(&self) -> bool {
        matches!(
            self,
            Self::Attention(_) | Self::Mamba2(_) | Self::DeltaProduct(_)
        )
    }

    fn resident_weight_bytes(&self) -> usize {
        match self {
            Self::Attention(gqa) => {
                gqa.q_proj.resident_weight_bytes()
                    + gqa.k_proj.resident_weight_bytes()
                    + gqa.v_proj.resident_weight_bytes()
                    + gqa.o_proj.resident_weight_bytes()
            }
            Self::Mamba2(mamba) => mamba.resident_weight_bytes(),
            Self::DeltaProduct(mixer) => mixer.resident_weight_bytes(),
            Self::Dense(mlp) => mlp.resident_weight_bytes(),
            Self::Moe(moe) => moe.resident_weight_bytes(),
        }
    }
}

/// `h += mixer(norm(h))`.
#[derive(Debug, Clone)]
pub struct MixerBlock {
    /// Norm applied to the residual stream before the mixer.
    pub norm: RmsNorm,
    /// The block's mixer.
    pub mixer: Mixer,
    /// Pass conditioning around the mixer.
    pub conditioning: Option<BlockConditioning>,
}

impl MixerBlock {
    fn resident_weight_bytes(&self) -> usize {
        self.norm.resident_weight_bytes()
            + self.mixer.resident_weight_bytes()
            + self
                .conditioning
                .as_ref()
                .map_or(0, BlockConditioning::resident_weight_bytes)
    }
}

/// Executable stack of [`MixerBlock`]s.
#[derive(Debug, Clone)]
pub struct MixerStackRuntime {
    blocks: Vec<MixerBlock>,
    state_loop: Option<StateLoop>,
}

/// Contiguous block ranges of a stack; `looped` runs `num_loops` times.
struct Sections<'a> {
    input: &'a [MixerBlock],
    looped: &'a [MixerBlock],
    output: &'a [MixerBlock],
    num_loops: usize,
}

impl MixerStackRuntime {
    /// Build a runtime from blocks in checkpoint order.
    #[must_use]
    pub const fn new(blocks: Vec<MixerBlock>) -> Self {
        Self {
            blocks,
            state_loop: None,
        }
    }

    /// Execute the block range named by `state_loop` as a recurrence.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the range is empty or exceeds the stack.
    pub fn with_state_loop(mut self, state_loop: StateLoop) -> Result<Self> {
        let spec = state_loop.spec();
        let end = spec.input_blocks.saturating_add(spec.recurrent_blocks);
        if spec.recurrent_blocks == 0 || end > self.blocks.len() {
            return Err(Error::Config(format!(
                "{spec:?} does not fit a stack of {} blocks",
                self.blocks.len()
            )));
        }
        self.state_loop = Some(state_loop);
        Ok(self)
    }

    fn sections(&self) -> Sections<'_> {
        let Some(spec) = self.state_loop.as_ref().map(StateLoop::spec) else {
            return Sections {
                input: &self.blocks,
                looped: &[],
                output: &[],
                num_loops: 0,
            };
        };
        let (input, rest) = self
            .blocks
            .split_at(spec.input_blocks.min(self.blocks.len()));
        let (looped, output) = rest.split_at(spec.recurrent_blocks.min(rest.len()));
        Sections {
            input,
            looped,
            output,
            num_loops: spec.num_loops,
        }
    }

    /// Stateful blocks in execution order, looped ones once per pass.
    fn stateful_executions(&self) -> impl Iterator<Item = &MixerBlock> {
        let s = self.sections();
        s.input
            .iter()
            .chain(core::iter::repeat_n(s.looped, s.num_loops).flatten())
            .chain(s.output)
            .filter(|b| b.mixer.is_stateful())
    }

    /// Number of session state entries the stack needs.
    #[must_use]
    pub fn num_stateful_blocks(&self) -> usize {
        self.stateful_executions().count()
    }

    /// Host bytes of all block weights.
    #[must_use]
    pub fn resident_weight_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(MixerBlock::resident_weight_bytes)
            .sum::<usize>()
            + self
                .state_loop
                .as_ref()
                .map_or(0, StateLoop::resident_weight_bytes)
    }

    /// Replace the placeholder entries of a fresh session state with zeroed states of the right
    /// extents.
    pub fn init_states(&self, layers: &mut [LayerState]) {
        for (block, layer) in self.stateful_executions().zip(layers) {
            match (&block.mixer, layer) {
                (Mixer::Attention(gqa), LayerState::Gqa(cache)) => {
                    cache.ensure_geometry(gqa.num_kv_heads, gqa.head_dim);
                }
                (Mixer::Mamba2(mamba), LayerState::Mamba2(state)) => {
                    state.conv_state = vec![0.0; mamba.geometry().conv_state_len()];
                    state.ssm_state = vec![0.0; mamba.geometry().ssm_state_len()];
                }
                (Mixer::DeltaProduct(mixer), LayerState::Mamba2(state)) => {
                    state.conv_state = vec![0.0; mixer.geometry().conv_state_len()];
                    state.ssm_state = vec![0.0; mixer.geometry().state_len()];
                }
                _ => {}
            }
        }
    }

    /// Embed `tokens`, run all blocks, and leave the final-normed rows in `state.h_norm` and the
    /// last raw row in `state.last_hidden`.
    ///
    /// # Errors
    /// Returns [`Error`] on empty input, unknown token ids, or a state that does not belong to
    /// this stack.
    pub fn forward_model_tokens(
        &self,
        model: &Model,
        tokens: &[u32],
        state: &mut ModelState,
    ) -> Result<()> {
        let hidden = model.config.hidden_size;
        let rows = tokens.len();
        if rows == 0 || hidden == 0 {
            return Err(Error::Config("forward called with no tokens".to_owned()));
        }
        if state.layers.len() != self.num_stateful_blocks() {
            return Err(Error::Config(format!(
                "session state has {} entries, the mixer stack needs {}",
                state.layers.len(),
                self.num_stateful_blocks()
            )));
        }
        let mut h = vec![0.0_f32; rows.saturating_mul(hidden)];
        model.word_embeddings.embed_gather(tokens, None, &mut h)?;
        model.finish_embedding(&mut h);
        self.run_blocks(&mut h, rows, &mut state.layers)?;
        state.ensure_scratch_capacity(h.len());
        let missing = |name: &str| Error::InvalidShape(format!("scratch buffer {name} too short"));
        let normed = state
            .h_norm
            .get_mut(..h.len())
            .ok_or_else(|| missing("h_norm"))?;
        model.norm.forward_batch(&h, rows, normed);
        let last = h
            .chunks_exact(hidden)
            .next_back()
            .ok_or_else(|| missing("h"))?;
        state
            .last_hidden
            .get_mut(..hidden)
            .ok_or_else(|| missing("last_hidden"))?
            .copy_from_slice(last);
        Ok(())
    }

    fn run_blocks(&self, h: &mut [f32], rows: usize, layers: &mut [LayerState]) -> Result<()> {
        let sections = self.sections();
        let mut slots = layers.iter_mut();
        run_section(sections.input, h, rows, &mut slots, 0)?;
        if let Some(state_loop) = &self.state_loop {
            let input = h.to_vec();
            for pass in 0..sections.num_loops {
                let loop_input: Vec<f32> = h.iter().zip(&input).map(|(s, x)| s + x).collect();
                let mut stream = state_loop.enter(pass, &loop_input, &input)?;
                run_section(sections.looped, &mut stream, rows, &mut slots, pass)?;
                state_loop.leave(pass, &loop_input, &stream, h)?;
            }
        }
        // Blocks after the loop are conditioned on its last pass only.
        run_section(sections.output, h, rows, &mut slots, 0)
    }
}

fn run_section<'a>(
    blocks: &[MixerBlock],
    h: &mut [f32],
    rows: usize,
    slots: &mut impl Iterator<Item = &'a mut LayerState>,
    pass: usize,
) -> Result<()> {
    for (index, block) in blocks.iter().enumerate() {
        let slot = if block.mixer.is_stateful() {
            slots.next()
        } else {
            None
        };
        run_block(block, h, rows, slot, pass)
            .map_err(|err| Error::Config(format!("block {index}: {err}")))?;
    }
    Ok(())
}

fn run_block(
    block: &MixerBlock,
    h: &mut [f32],
    rows: usize,
    slot: Option<&mut LayerState>,
    pass: usize,
) -> Result<()> {
    let mut normed = vec![0.0_f32; h.len()];
    block.norm.forward_batch(h, rows, &mut normed);
    if let Some(conditioning) = &block.conditioning {
        conditioning.condition_input(pass, &mut normed, rows)?;
    }
    let mut out = vec![0.0_f32; h.len()];
    match (&block.mixer, slot) {
        (Mixer::Attention(gqa), Some(LayerState::Gqa(cache))) => {
            let width = h.len().div_euclid(rows.max(1)).max(1);
            for (x, y) in normed.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
                cache.ensure_geometry(gqa.num_kv_heads, gqa.head_dim);
                let pos = cache.len();
                gqa.try_forward(x, pos, cache, y)?;
            }
        }
        (Mixer::Mamba2(mamba), Some(LayerState::Mamba2(state))) => {
            mamba.forward(
                &normed,
                rows,
                &mut state.conv_state,
                &mut state.ssm_state,
                &mut out,
            )?;
        }
        (Mixer::DeltaProduct(mixer), Some(LayerState::Mamba2(state))) => {
            mixer.forward(
                &normed,
                rows,
                &mut state.conv_state,
                &mut state.ssm_state,
                &mut out,
            )?;
        }
        (Mixer::Dense(mlp), None) => mlp.forward(&normed, rows, &mut out),
        (Mixer::Moe(moe), None) => moe.forward(&normed, rows, &mut out)?,
        _ => {
            return Err(Error::Config(
                "session state entry does not match the block's mixer".to_owned(),
            ));
        }
    }
    if let Some(conditioning) = &block.conditioning {
        conditioning.condition_output(pass, &mut out)?;
    }
    for (residual, delta) in h.iter_mut().zip(&out) {
        *residual += delta;
    }
    Ok(())
}
