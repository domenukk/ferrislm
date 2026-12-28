//! Stacks of single-mixer blocks (`Nemotron-H`): every block is one norm, one mixer, and one
//! residual add, and attention, recurrent, and feed-forward blocks follow an arbitrary pattern.
//!
//! The generic plan lists pairs of a stateful mixer and an optional feed-forward block, so state
//! and weight accounting work unchanged; the block pattern itself is kept in [`MixerStackSpec`].

use serde::{Deserialize, Serialize};

use super::{LoopBoundary, StackLoopSpec};
use crate::{AttentionKind, CfgIdx, LayerIdx, LayerPlan, MlpKind, error::Error};

/// Mixer of one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixerKind {
    /// `Mamba-2` selective state space.
    Mamba2,
    /// Gated delta product.
    DeltaProduct,
    /// Causal grouped-query attention.
    Attention,
    /// Dense feed-forward.
    Dense,
    /// Mixture of experts.
    Moe,
}

impl MixerKind {
    /// Whether the block carries per-session state.
    #[must_use]
    pub const fn is_stateful(self) -> bool {
        matches!(self, Self::Mamba2 | Self::DeltaProduct | Self::Attention)
    }
}

/// Constants of gated delta product blocks that the shared recurrent configuration lacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaProductSpec {
    /// Key heads; each serves an equal share of the value heads.
    pub key_heads: usize,
    /// Channels per key head.
    pub key_dim: usize,
    /// Rank-one state corrections per token.
    pub householder: usize,
}

impl DeltaProductSpec {
    /// Channels of the causal convolution for `values` value channels: `householder` value and key
    /// blocks plus one query block.
    #[must_use]
    pub const fn conv_channels(&self, values: usize) -> usize {
        let keys = self.key_heads.saturating_mul(self.key_dim);
        values
            .saturating_add(keys)
            .saturating_mul(self.householder)
            .saturating_add(keys)
    }
}

/// Block range that is executed several times with a gated state update between passes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateLoopSpec {
    /// Blocks executed once before the loop.
    pub input_blocks: usize,
    /// Blocks executed on every pass.
    pub recurrent_blocks: usize,
    /// Passes per token.
    pub num_loops: usize,
    /// Pass budget the conditioning is normalized by.
    pub max_loops: usize,
    /// Width of the pass conditioning vector.
    pub condition_dim: usize,
    /// Rank of the conditioned adapter of every block after the input blocks.
    pub adapter_rank: Option<usize>,
    /// Whether later passes mix in the output of the input blocks.
    pub input_mixing: bool,
}

/// Block pattern and constants of a single-mixer stack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MixerStackSpec {
    /// Blocks in checkpoint order.
    pub blocks: Vec<MixerKind>,
    /// Groups of `Mamba-2` heads sharing `B` and `C`.
    pub mamba_groups: usize,
    /// Constants of [`MixerKind::DeltaProduct`] blocks.
    #[serde(default)]
    pub delta_product: Option<DeltaProductSpec>,
    /// Looped block range.
    #[serde(default)]
    pub state_loop: Option<StateLoopSpec>,
}

/// Configuration indices the generic plan of a [`MixerStackSpec`] refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixerCfgIndices {
    /// Recurrent (`Mamba-2` or delta product) configuration.
    pub mamba2: CfgIdx,
    /// GQA attention configuration.
    pub attention: CfgIdx,
    /// Zero-width dense configuration for mixers without a feed-forward block.
    pub no_feed_forward: CfgIdx,
    /// Dense feed-forward configuration.
    pub dense: CfgIdx,
    /// Mixture-of-experts configuration.
    pub moe: CfgIdx,
}

impl MixerStackSpec {
    /// Pair every stateful block with the feed-forward block that follows it, if any.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if a feed-forward block does not follow a stateful one.
    pub fn paired_plan(&self, cfg: MixerCfgIndices) -> Result<Vec<LayerPlan>, Error> {
        let mut plan: Vec<LayerPlan> = Vec::with_capacity(self.blocks.len());
        let mut open = false;
        for (index, block) in self.blocks.iter().enumerate() {
            let feed_forward = match block {
                MixerKind::Mamba2 | MixerKind::DeltaProduct | MixerKind::Attention => {
                    let (attention, attn_cfg) = if *block == MixerKind::Attention {
                        (AttentionKind::Gqa, cfg.attention)
                    } else {
                        (AttentionKind::Mamba2, cfg.mamba2)
                    };
                    plan.push(LayerPlan::new(
                        LayerIdx::new(plan.len()),
                        attention,
                        attn_cfg,
                        MlpKind::Dense,
                        cfg.no_feed_forward,
                    ));
                    open = true;
                    continue;
                }
                MixerKind::Dense => (MlpKind::Dense, cfg.dense),
                MixerKind::Moe => (MlpKind::Moe, cfg.moe),
            };
            match plan.last_mut() {
                Some(layer) if open => (layer.mlp, layer.mlp_cfg) = feed_forward,
                _ => {
                    return Err(Error::Config(format!(
                        "block {index} ({block:?}) does not follow an attention or recurrent block"
                    )));
                }
            }
            open = false;
        }
        if plan.is_empty() {
            return Err(Error::Config("empty mixer stack".to_owned()));
        }
        Ok(plan)
    }

    /// The looped range expressed in layers of [`Self::paired_plan`].
    ///
    /// Only stateful blocks determine the range: a feed-forward block that opens the section after
    /// the loop is accounted to the last looped layer, which leaves state and weight totals exact.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the range has no stateful block or exceeds the stack.
    pub fn paired_stack_loop(&self) -> Result<Option<StackLoopSpec>, Error> {
        let Some(l) = self.state_loop else {
            return Ok(None);
        };
        let layers_before = |end: usize| {
            self.blocks
                .get(..end)
                .map(|head| head.iter().filter(|b| b.is_stateful()).count())
                .ok_or_else(|| {
                    Error::Config(format!(
                        "{l:?} does not fit a stack of {} blocks",
                        self.blocks.len()
                    ))
                })
        };
        let core_end = l.input_blocks.saturating_add(l.recurrent_blocks);
        let stack = StackLoopSpec {
            num_physical_layers: layers_before(self.blocks.len())?,
            core_start: layers_before(l.input_blocks)?,
            core_end: layers_before(core_end)?,
            num_loops: l.num_loops,
            boundary: LoopBoundary::PassThrough,
        };
        stack.validate()?;
        Ok(Some(stack))
    }
}

#[cfg(test)]
mod tests {
    use super::{MixerCfgIndices, MixerKind, MixerStackSpec, StateLoopSpec};
    use crate::{AttentionKind, CfgIdx, MlpKind};

    const CFG: MixerCfgIndices = MixerCfgIndices {
        mamba2: CfgIdx::new(0),
        attention: CfgIdx::new(1),
        no_feed_forward: CfgIdx::new(0),
        dense: CfgIdx::new(1),
        moe: CfgIdx::new(2),
    };

    fn plan(blocks: &[MixerKind]) -> Result<Vec<(AttentionKind, MlpKind, usize)>, crate::Error> {
        let stack = MixerStackSpec {
            blocks: blocks.to_vec(),
            mamba_groups: 1,
            delta_product: None,
            state_loop: None,
        };
        Ok(stack
            .paired_plan(CFG)?
            .iter()
            .map(|l| (l.attention, l.mlp, l.mlp_cfg.get()))
            .collect())
    }

    #[test]
    fn lone_mixers_get_an_empty_feed_forward() -> Result<(), crate::Error> {
        use MixerKind::{Attention, Mamba2, Moe};
        assert_eq!(
            plan(&[Mamba2, Moe, Mamba2, Attention, Moe])?,
            [
                (AttentionKind::Mamba2, MlpKind::Moe, 2),
                (AttentionKind::Mamba2, MlpKind::Dense, 0),
                (AttentionKind::Gqa, MlpKind::Moe, 2),
            ]
        );
        Ok(())
    }

    #[test]
    fn feed_forward_without_mixer_is_rejected() {
        use MixerKind::{Dense, Mamba2, Moe};
        assert!(plan(&[Dense, Mamba2]).is_err());
        assert!(plan(&[Mamba2, Moe, Dense]).is_err());
        assert!(plan(&[]).is_err());
    }

    #[test]
    fn looped_range_is_expressed_in_paired_layers() -> Result<(), crate::Error> {
        use MixerKind::{Attention, DeltaProduct, Dense};
        let stack = |input_blocks, recurrent_blocks| MixerStackSpec {
            blocks: vec![
                DeltaProduct,
                Dense,
                DeltaProduct,
                Attention,
                Dense,
                DeltaProduct,
                Dense,
            ],
            mamba_groups: 1,
            delta_product: None,
            state_loop: Some(StateLoopSpec {
                input_blocks,
                recurrent_blocks,
                num_loops: 3,
                max_loops: 4,
                condition_dim: 8,
                adapter_rank: None,
                input_mixing: false,
            }),
        };
        let paired = stack(2, 3).paired_stack_loop()?;
        assert_eq!(
            paired.map(|s| (s.core_start, s.core_end, s.num_physical_layers)),
            Some((1, 3, 4))
        );
        assert_eq!(paired.map(|s| s.num_logical_layers()), Some(8));
        let split_pair = stack(2, 2).paired_stack_loop()?;
        assert_eq!(split_pair.map(|s| (s.core_start, s.core_end)), Some((1, 3)));
        assert!(stack(4, 1).paired_stack_loop().is_err());
        assert!(stack(2, 9).paired_stack_loop().is_err());
        Ok(())
    }
}
