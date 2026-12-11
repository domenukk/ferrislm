//! Per-logical-layer isolated KV & recurrent state store with exact snapshot rollback
//! for [`super::GenericLoopedSchedule`] (`Track L207.C`).

use flm_common::{Error, Result};

const ZERO_USIZE: usize = 0;
const ZERO_F32: f32 = 0.0;

/// Per-logical-layer isolated KV cache and recurrent/convolution state.
///
/// Every `(physical_layer, pass_path)` slot in an unrolled [`super::GenericLoopedSchedule`] owns
/// its own [`LogicalLayerSlot`] so loop pass `p` never overwrites pass `p - 1`'s causal KV or
/// linear-attention recurrent state.
#[derive(Debug, Clone, PartialEq)]
pub struct LogicalLayerSlot {
    /// Zero-based index into `GenericLoopState::slots`.
    pub logical_slot: usize,
    /// Physical transformer layer index (`0..num_physical_layers`).
    pub physical_layer: usize,
    /// Hierarchical loop pass indices from outermost to innermost segment.
    pub pass_path: Vec<usize>,
    /// Per-token KV vector width (`num_kv_heads * head_dim`, `0` if purely recurrent).
    pub kv_dim: usize,
    /// Fixed-size recurrent matrix/state element count (`0` if purely KV-attention).
    pub recurrent_dim: usize,
    /// Fixed-size causal short-convolution state element count (`0` if unused).
    pub conv_dim: usize,
    /// Contiguous cached keys `[token_count, kv_dim]`.
    pub kv_keys: Vec<f32>,
    /// Contiguous cached values `[token_count, kv_dim]`.
    pub kv_values: Vec<f32>,
    /// Number of tokens currently committed in this slot's KV cache.
    pub kv_tokens: usize,
    /// Recurrent state tensor `[recurrent_dim]` (e.g. GDN / linear attention matrix).
    pub recurrent_state: Vec<f32>,
    /// Rolling causal short-conv state `[conv_dim]`.
    pub conv_state: Vec<f32>,
}

impl LogicalLayerSlot {
    /// Allocates a clean zero-initialized [`LogicalLayerSlot`].
    #[must_use]
    pub fn new(
        logical_slot: usize,
        physical_layer: usize,
        pass_path: Vec<usize>,
        kv_dim: usize,
        recurrent_dim: usize,
        conv_dim: usize,
    ) -> Self {
        Self {
            logical_slot,
            physical_layer,
            pass_path,
            kv_dim,
            recurrent_dim,
            conv_dim,
            kv_keys: Vec::new(),
            kv_values: Vec::new(),
            kv_tokens: ZERO_USIZE,
            recurrent_state: vec![ZERO_F32; recurrent_dim],
            conv_state: vec![ZERO_F32; conv_dim],
        }
    }

    /// Appends one token's `(key, value)` vectors to this slot's isolated KV cache.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `kv_dim == 0` or either slice length differs from `kv_dim`.
    pub fn append_kv(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        if self.kv_dim == ZERO_USIZE {
            return Err(Error::InvalidShape(format!(
                "LogicalLayerSlot {} (phys {}) has kv_dim == 0",
                self.logical_slot, self.physical_layer
            )));
        }
        if key.len() != self.kv_dim || value.len() != self.kv_dim {
            return Err(Error::InvalidShape(format!(
                "LogicalLayerSlot {} append_kv len mismatch: key={}, value={}, expected={}",
                self.logical_slot,
                key.len(),
                value.len(),
                self.kv_dim
            )));
        }
        self.kv_keys.extend_from_slice(key);
        self.kv_values.extend_from_slice(value);
        self.kv_tokens += 1;
        Ok(())
    }

    /// Borrows the `token_idx`-th cached key slice (`0..kv_tokens`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `token_idx >= kv_tokens`.
    pub fn key_at(&self, token_idx: usize) -> Result<&[f32]> {
        if token_idx >= self.kv_tokens {
            return Err(Error::InvalidShape(format!(
                "LogicalLayerSlot {} key_at({token_idx}) >= kv_tokens {}",
                self.logical_slot, self.kv_tokens
            )));
        }
        let start = token_idx * self.kv_dim;
        self.kv_keys
            .get(start..start + self.kv_dim)
            .ok_or_else(|| Error::InvalidShape("LogicalLayerSlot kv_keys OOB".to_owned()))
    }

    /// Borrows the `token_idx`-th cached value slice (`0..kv_tokens`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `token_idx >= kv_tokens`.
    pub fn value_at(&self, token_idx: usize) -> Result<&[f32]> {
        if token_idx >= self.kv_tokens {
            return Err(Error::InvalidShape(format!(
                "LogicalLayerSlot {} value_at({token_idx}) >= kv_tokens {}",
                self.logical_slot, self.kv_tokens
            )));
        }
        let start = token_idx * self.kv_dim;
        self.kv_values
            .get(start..start + self.kv_dim)
            .ok_or_else(|| Error::InvalidShape("LogicalLayerSlot kv_values OOB".to_owned()))
    }

    /// Truncates this slot's KV cache back to `target_tokens` (`<= kv_tokens`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidArgument`] if `target_tokens > kv_tokens`.
    pub fn truncate_kv(&mut self, target_tokens: usize) -> Result<()> {
        if target_tokens > self.kv_tokens {
            return Err(Error::InvalidArgument(format!(
                "LogicalLayerSlot {} cannot truncate_kv to {target_tokens} > {}",
                self.logical_slot, self.kv_tokens
            )));
        }
        let keep_elems = target_tokens * self.kv_dim;
        self.kv_keys.truncate(keep_elems);
        self.kv_values.truncate(keep_elems);
        self.kv_tokens = target_tokens;
        Ok(())
    }

    /// Clears KV entries and zeroes recurrent and short-conv states.
    pub fn reset(&mut self) {
        self.kv_keys.clear();
        self.kv_values.clear();
        self.kv_tokens = ZERO_USIZE;
        self.recurrent_state.fill(ZERO_F32);
        self.conv_state.fill(ZERO_F32);
    }
}

/// Per-slot snapshot captured by [`GenericLoopState::capture_snapshot`].
#[derive(Debug, Clone, PartialEq)]
pub struct LogicalLayerSlotSnapshot {
    /// Logical slot index verified on restore.
    pub logical_slot: usize,
    /// Committed KV token count at capture time (used for `O(1)` KV truncation rollback).
    pub kv_tokens: usize,
    /// Snapshot of recurrent state values.
    pub recurrent_state: Vec<f32>,
    /// Snapshot of rolling conv state values.
    pub conv_state: Vec<f32>,
}

/// Complete causal rollback checkpoint for [`GenericLoopState`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenericLoopStateSnapshot {
    /// Sequence position at capture time.
    pub position: usize,
    /// Per-logical-slot rollback entries.
    pub slot_snapshots: Vec<LogicalLayerSlotSnapshot>,
}

/// Complete per-sequence isolated KV & recurrent state bank for a [`super::GenericLoopedSchedule`].
#[derive(Debug, Clone, PartialEq)]
pub struct GenericLoopState {
    slots: Vec<LogicalLayerSlot>,
    position: usize,
}

impl GenericLoopState {
    /// Allocates one isolated [`LogicalLayerSlot`] per unrolled logical layer of `schedule`.
    #[must_use]
    pub fn allocate(
        schedule: &super::GenericLoopedSchedule,
        kv_dim: usize,
        recurrent_dim: usize,
        conv_dim: usize,
    ) -> Self {
        let steps = schedule.unrolled_steps();
        let mut slots = Vec::with_capacity(steps.len());
        for step in steps {
            slots.push(LogicalLayerSlot::new(
                step.logical_slot,
                step.physical_layer,
                step.pass_path.clone(),
                kv_dim,
                recurrent_dim,
                conv_dim,
            ));
        }
        Self {
            slots,
            position: ZERO_USIZE,
        }
    }

    /// Number of isolated logical slots allocated across all segments and passes.
    #[must_use]
    pub const fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Current committed token position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Advances the committed token position by `delta`.
    pub(super) const fn advance_position(&mut self, delta: usize) {
        self.position += delta;
    }

    /// Borrows the isolated [`LogicalLayerSlot`] at `logical_slot`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `logical_slot >= slot_count()`.
    pub fn slot(&self, logical_slot: usize) -> Result<&LogicalLayerSlot> {
        self.slots.get(logical_slot).ok_or_else(|| {
            Error::InvalidShape(format!(
                "GenericLoopState logical_slot {logical_slot} out of bounds (len={})",
                self.slots.len()
            ))
        })
    }

    /// Mutably borrows the isolated [`LogicalLayerSlot`] at `logical_slot`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `logical_slot >= slot_count()`.
    pub fn slot_mut(&mut self, logical_slot: usize) -> Result<&mut LogicalLayerSlot> {
        let len = self.slots.len();
        self.slots.get_mut(logical_slot).ok_or_else(|| {
            Error::InvalidShape(format!(
                "GenericLoopState logical_slot {logical_slot} out of bounds (len={len})"
            ))
        })
    }

    /// Captures a deterministic rollback snapshot across every logical slot.
    #[must_use]
    pub fn capture_snapshot(&self) -> GenericLoopStateSnapshot {
        let slot_snapshots = self
            .slots
            .iter()
            .map(|s| LogicalLayerSlotSnapshot {
                logical_slot: s.logical_slot,
                kv_tokens: s.kv_tokens,
                recurrent_state: s.recurrent_state.clone(),
                conv_state: s.conv_state.clone(),
            })
            .collect();
        GenericLoopStateSnapshot {
            position: self.position,
            slot_snapshots,
        }
    }

    /// Rolls back every logical slot's KV cache, recurrent state, conv state, and sequence position
    /// to `snapshot`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::InvalidArgument`] if `snapshot` mismatches slot
    /// layout or attempts forward-truncation beyond current KV length.
    pub fn rollback_to(&mut self, snapshot: &GenericLoopStateSnapshot) -> Result<()> {
        if snapshot.slot_snapshots.len() != self.slots.len() {
            return Err(Error::InvalidShape(format!(
                "GenericLoopStateSnapshot slot count {} != state slot count {}",
                snapshot.slot_snapshots.len(),
                self.slots.len()
            )));
        }
        // Validate all slots first so a failure leaves state untouched (atomic rollback).
        for (slot, snap) in self.slots.iter().zip(snapshot.slot_snapshots.iter()) {
            if slot.logical_slot != snap.logical_slot {
                return Err(Error::InvalidShape(format!(
                    "snapshot slot id {} != state slot id {}",
                    snap.logical_slot, slot.logical_slot
                )));
            }
            if snap.kv_tokens > slot.kv_tokens {
                return Err(Error::InvalidArgument(format!(
                    "cannot roll slot {} forward from {} to {} tokens",
                    slot.logical_slot, slot.kv_tokens, snap.kv_tokens
                )));
            }
            if snap.recurrent_state.len() != slot.recurrent_state.len()
                || snap.conv_state.len() != slot.conv_state.len()
            {
                return Err(Error::InvalidShape(format!(
                    "snapshot recurrent/conv length mismatch on slot {}",
                    slot.logical_slot
                )));
            }
        }
        for (slot, snap) in self.slots.iter_mut().zip(snapshot.slot_snapshots.iter()) {
            slot.truncate_kv(snap.kv_tokens)?;
            slot.recurrent_state.copy_from_slice(&snap.recurrent_state);
            slot.conv_state.copy_from_slice(&snap.conv_state);
        }
        self.position = snapshot.position;
        Ok(())
    }

    /// Resets all logical slots and rewinds sequence position to `0`.
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.reset();
        }
        self.position = ZERO_USIZE;
    }
}
