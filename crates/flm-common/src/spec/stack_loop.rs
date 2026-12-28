//! Weight-shared looped layer stacks (`Nanbeige4.3`): a contiguous block of physical layers that
//! is executed several times per token, each pass with its own KV cache.
//!
//! A checkpoint stores `num_physical_layers` layers. Execution unrolls them into *logical* layers,
//! so every pass owns independent per-layer state while all passes read the same weights.

use serde::{Deserialize, Serialize};

use super::{ArchExtensions, ModelSpec};
use crate::{LayerIdx, LayerPlan, error::Error};

/// What happens to the residual stream between two consecutive passes of the looped block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopBoundary {
    /// The residual stream enters the next pass unchanged.
    PassThrough,
    /// The model's final norm is applied to the residual stream after every pass.
    FinalNorm,
}

/// Fixed-count loop over the physical layers `core_start..core_end`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StackLoopSpec {
    /// Layers stored in the checkpoint.
    pub num_physical_layers: usize,
    /// First looped physical layer.
    pub core_start: usize,
    /// One past the last looped physical layer.
    pub core_end: usize,
    /// Number of passes through the looped block.
    pub num_loops: usize,
    /// Residual-stream treatment between passes.
    pub boundary: LoopBoundary,
}

impl StackLoopSpec {
    /// Check that the looped block is non-empty, in range, and executed at least once.
    ///
    /// # Errors
    /// Returns [`Error::Config`] on empty or out-of-range blocks, zero loops, or index overflow.
    pub fn validate(&self) -> Result<(), Error> {
        if self.core_start >= self.core_end
            || self.core_end > self.num_physical_layers
            || self.num_loops == 0
            || self
                .core_len()
                .checked_mul(self.num_loops)
                .and_then(|n| n.checked_add(self.num_physical_layers))
                .is_none()
        {
            return Err(Error::Config(format!(
                "invalid looped layer stack: {self:?}"
            )));
        }
        Ok(())
    }

    const fn core_len(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    /// Number of layers executed per token.
    #[must_use]
    pub const fn num_logical_layers(&self) -> usize {
        self.num_physical_layers.saturating_add(
            self.core_len()
                .saturating_mul(self.num_loops.saturating_sub(1)),
        )
    }

    /// Physical layer whose weights the logical layer `logical` executes.
    #[must_use]
    pub const fn physical_layer(&self, logical: usize) -> usize {
        let core_len = self.core_len();
        let looped_end = self
            .core_start
            .saturating_add(core_len.saturating_mul(self.num_loops));
        if logical < self.core_start || core_len == 0 {
            logical
        } else if logical < looped_end {
            self.core_start
                .saturating_add(logical.saturating_sub(self.core_start).rem_euclid(core_len))
        } else {
            logical.saturating_sub(core_len.saturating_mul(self.num_loops.saturating_sub(1)))
        }
    }

    /// Whether the final norm must be applied to the residual stream after logical layer `logical`.
    ///
    /// The norm after the last pass is the model's ordinary final norm and is not reported here.
    #[must_use]
    pub const fn normalizes_after(&self, logical: usize) -> bool {
        if !matches!(self.boundary, LoopBoundary::FinalNorm) || logical < self.core_start {
            return false;
        }
        let executed = logical.saturating_sub(self.core_start).saturating_add(1);
        let core_len = self.core_len();
        core_len > 0
            && executed.is_multiple_of(core_len)
            && executed < core_len.saturating_mul(self.num_loops)
    }
}

impl ArchExtensions {
    fn unroll_per_layer(&mut self, stack: &StackLoopSpec) {
        if self.layer_rope.is_empty() {
            return;
        }
        self.layer_rope = (0..stack.num_logical_layers())
            .map(|logical| {
                self.layer_rope
                    .get(stack.physical_layer(logical))
                    .cloned()
                    .flatten()
            })
            .collect();
    }
}

impl ModelSpec {
    /// The looped layer stack while `self.layers` still lists physical layers only.
    #[must_use]
    pub fn pending_stack_loop(&self) -> Option<&StackLoopSpec> {
        self.quirks
            .stack_loop()
            .filter(|s| s.num_loops > 1 && self.layers.len() == s.num_physical_layers)
    }

    /// Upper bound on per-layer state copies a not yet unrolled looped stack needs at run time.
    pub(super) fn pending_loop_state_copies(&self) -> usize {
        match self.pending_stack_loop() {
            Some(stack) => stack.num_loops,
            None => 1,
        }
    }

    /// Expand a looped layer stack into one plan per executed logical layer.
    ///
    /// Specs without a pending looped stack are returned unchanged.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if the looped stack is inconsistent with the layer plans.
    pub fn into_unrolled(mut self) -> Result<Self, Error> {
        let Some(stack) = self.pending_stack_loop().copied() else {
            return Ok(self);
        };
        stack.validate()?;
        let physical = std::mem::take(&mut self.layers);
        self.layers = (0..stack.num_logical_layers())
            .map(|logical| {
                let source = stack.physical_layer(logical);
                let mut plan = *physical.get(source).ok_or_else(|| {
                    Error::Config(format!("looped layer stack references layer {source}"))
                })?;
                plan.layer_idx = LayerIdx::new(logical);
                Ok(plan)
            })
            .collect::<Result<Vec<_>, Error>>()?;
        self.dims.num_hidden_layers = self.layers.len();
        self.quirks.extensions_mut().unroll_per_layer(&stack);
        Ok(self)
    }

    /// Layer plans that own weights: each physical layer of a looped stack once.
    pub(super) fn weight_owning_layers(&self) -> impl Iterator<Item = &LayerPlan> {
        let stack = self.quirks.stack_loop();
        let unrolled = stack.is_some_and(|s| self.layers.len() == s.num_logical_layers());
        self.layers.iter().enumerate().filter_map(move |(i, plan)| {
            let owns = match stack {
                Some(s) if unrolled && i > 0 => (0..i)
                    .rev()
                    .all(|j| s.physical_layer(j) != s.physical_layer(i)),
                _ => true,
            };
            owns.then_some(plan)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{LoopBoundary, StackLoopSpec};

    const SANDWICH: StackLoopSpec = StackLoopSpec {
        num_physical_layers: 5,
        core_start: 1,
        core_end: 3,
        num_loops: 3,
        boundary: LoopBoundary::FinalNorm,
    };

    #[test]
    fn logical_layers_map_to_physical_layers_in_execution_order() {
        let order: Vec<usize> = (0..SANDWICH.num_logical_layers())
            .map(|l| SANDWICH.physical_layer(l))
            .collect();
        assert_eq!(order, [0, 1, 2, 1, 2, 1, 2, 3, 4]);
    }

    #[test]
    fn boundary_norm_fires_between_passes_only() {
        let after: Vec<usize> = (0..SANDWICH.num_logical_layers())
            .filter(|&l| SANDWICH.normalizes_after(l))
            .collect();
        assert_eq!(after, [2, 4]);
        let pass_through = StackLoopSpec {
            boundary: LoopBoundary::PassThrough,
            ..SANDWICH
        };
        assert!((0..pass_through.num_logical_layers()).all(|l| !pass_through.normalizes_after(l)));
    }

    #[test]
    fn empty_and_out_of_range_blocks_are_rejected() {
        for bad in [
            StackLoopSpec {
                core_end: 1,
                ..SANDWICH
            },
            StackLoopSpec {
                core_end: 6,
                ..SANDWICH
            },
            StackLoopSpec {
                num_loops: 0,
                ..SANDWICH
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert!(SANDWICH.validate().is_ok());
    }
}
