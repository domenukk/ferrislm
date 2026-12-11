#![forbid(unsafe_code)]
//! Zero-Prefill Subagent Spawning via `RadixKvCache` + KDA Recurrent State `CoW` Prefix Forking (`L72.F.6`).
//!
//! Equips [`SubagentSpec`] with [`ContextForkMode`] (`IsolatedWithSharedZone0Prefix` vs
//! `ForkParentPrefixSnapshot { parent_kv_snapshot_id }`) so spawned subagents share 100% of pinned
//! Zone 0 (`System + ToolSpec` KV pages + KDA recurrent states) or CoW-fork the parent conversation's
//! Zone 0 + Zone 1 `RadixKvCache` block table and KDA `(conv_q, conv_k, conv_v, ssm)` recurrent state
//! with `0` shared parent prefix tokens re-prefilled across MLA, GQA, and Hybrid KDA+GQA tiers.

use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::prompt_zones::{RADIX_KV_BLOCK_TOKENS, hash_token_block};

/// FNV-1a 64-bit offset basis for deterministic block-chain hashing and KDA state fingerprinting.
const FNV1A_64_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
/// FNV-1a 64-bit prime multiplier.
const FNV1A_64_PRIME: u64 = 0x0100_0000_01B3;
/// Largest layer/channel/token index the deterministic KDA seeding maps into `f32` losslessly.
///
/// `f32::from(u16)` is the only lossless integer→`f32` conversion, so indices above this bound are
/// clamped (and logged) instead of being cast with precision loss.
const MAX_LOSSLESS_SEED_INDEX: u16 = u16::MAX;
/// Modulus folding a token id into the deterministic per-token drive term of [`KdaLayerRecurrentState::step_token`].
const TOKEN_DRIVE_MODULUS: u32 = 997;

/// Converts a seeding index into `f32` losslessly, clamping at [`MAX_LOSSLESS_SEED_INDEX`].
fn seed_index_f32<T>(value: T, what: &'static str) -> f32
where
    T: Copy + std::fmt::Display + TryInto<u16>,
    <T as TryInto<u16>>::Error: std::fmt::Display,
{
    match value.try_into() {
        Ok(narrow) => f32::from(narrow),
        Err(err) => {
            tracing::warn!(
                error = %err,
                value = %value,
                what,
                max = MAX_LOSSLESS_SEED_INDEX,
                "seed index exceeds the lossless f32 range; clamped"
            );
            f32::from(MAX_LOSSLESS_SEED_INDEX)
        }
    }
}

/// Context fork strategy controlling how a spawned subagent inherits parent `RadixKvCache` blocks
/// and KDA recurrent state (`L72.F.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ContextForkMode {
    /// Child subagent starts with an isolated Zone 1 trajectory while sharing 100% of pinned
    /// Zone 0 (`System + ToolSpec` KV pages + KDA recurrent states).
    #[default]
    IsolatedWithSharedZone0Prefix,
    /// Child subagent CoW-forks the parent conversation's Zone 0 + Zone 1 `RadixKvCache` block
    /// table and KDA `(conv_q, conv_k, conv_v, ssm)` recurrent state at `parent_kv_snapshot_id`.
    ForkParentPrefixSnapshot {
        /// Identifier of the parent's registered [`HybridKvRecurrentSnapshot`].
        parent_kv_snapshot_id: String,
    },
}

/// Complete specification for spawning a child subagent with `CoW` KV/KDA prefix forking (`L72.F.6`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentSpec {
    /// Parent orchestrator or supervisor run ID.
    pub parent_run_id: String,
    /// Specialized role name (`"worker"`, `"verifier"`, `"researcher"`).
    pub role: String,
    /// Target model tier (`"edge"`, `"balanced"`, `"orchestrator"`).
    pub model_tier: String,
    /// Task instruction assigned to the child subagent.
    pub task_description: String,
    /// KV + KDA prefix fork strategy (`L72.F.6`).
    pub fork_mode: ContextForkMode,
    /// Narrowed capability set requested for the child.
    pub requested_capabilities: Vec<crate::permission::Permission>,
}

impl SubagentSpec {
    /// Creates a new [`SubagentSpec`] with the specified [`ContextForkMode`].
    #[must_use]
    pub fn new(
        parent_run_id: impl Into<String>,
        role: impl Into<String>,
        model_tier: impl Into<String>,
        task_description: impl Into<String>,
        fork_mode: ContextForkMode,
    ) -> Self {
        Self {
            parent_run_id: parent_run_id.into(),
            role: role.into(),
            model_tier: model_tier.into(),
            task_description: task_description.into(),
            fork_mode,
            requested_capabilities: vec![crate::permission::Permission::Pure],
        }
    }
}

/// Per-layer KDA / Mamba-style recurrent state `(conv_q, conv_k, conv_v, ssm)` (`L72.F.6`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KdaLayerRecurrentState {
    /// Layer index within the hybrid model stack.
    pub layer_idx: usize,
    /// Short-convolution state for Q projection (`conv_q`).
    pub conv_q: Vec<f32>,
    /// Short-convolution state for K projection (`conv_k`).
    pub conv_k: Vec<f32>,
    /// Short-convolution state for V projection (`conv_v`).
    pub conv_v: Vec<f32>,
    /// Recurrent state-space matrix (`ssm`).
    pub ssm: Vec<f32>,
}

impl KdaLayerRecurrentState {
    /// Initializes a per-layer KDA recurrent state directly from `f32` `(conv_q, conv_k, conv_v, ssm)` tensors (`L126.D.1`).
    #[must_use]
    pub const fn from_f32_tensors(
        layer_idx: usize,
        conv_q: Vec<f32>,
        conv_k: Vec<f32>,
        conv_v: Vec<f32>,
        ssm: Vec<f32>,
    ) -> Self {
        Self {
            layer_idx,
            conv_q,
            conv_k,
            conv_v,
            ssm,
        }
    }

    /// Reconstructs a [`KdaLayerRecurrentState`] from packed 4-bit (`Q4_0`) recurrent `ssm` nibbles
    /// and per-group `f32` scales alongside `(conv_q, conv_k, conv_v)` short-convolution buffers (`L126.D.1`).
    #[must_use]
    pub fn from_quantized_q4_state(
        layer_idx: usize,
        conv_q: &[f32],
        conv_k: &[f32],
        conv_v: &[f32],
        ssm_q4_packed: &[u8],
        ssm_scales: &[f32],
        group_size: usize,
    ) -> Self {
        let eff_group = group_size.max(1);
        let mut ssm = Vec::with_capacity(ssm_q4_packed.len().saturating_mul(2));
        for (byte_idx, &packed) in ssm_q4_packed.iter().enumerate() {
            let elem_lo = byte_idx.saturating_mul(2);
            let scale_lo = ssm_scales
                .get(elem_lo.wrapping_div(eff_group))
                .copied()
                .or_else(|| ssm_scales.last().copied())
                .unwrap_or(1.0);
            let q_lo = f32::from(i8::try_from(packed & 0x0F).unwrap_or(8) - 8);
            ssm.push(q_lo * scale_lo);

            let elem_hi = elem_lo.saturating_add(1);
            let scale_hi = ssm_scales
                .get(elem_hi.wrapping_div(eff_group))
                .copied()
                .or_else(|| ssm_scales.last().copied())
                .unwrap_or(1.0);
            let q_hi = f32::from(i8::try_from((packed >> 4) & 0x0F).unwrap_or(8) - 8);
            ssm.push(q_hi * scale_hi);
        }
        Self {
            layer_idx,
            conv_q: conv_q.to_vec(),
            conv_k: conv_k.to_vec(),
            conv_v: conv_v.to_vec(),
            ssm,
        }
    }

    /// Exports this layer's recurrent `ssm` matrix into packed 4-bit (`Q4_0`) nibbles and per-group `f32` scales (`L126.D.1`).
    #[must_use]
    pub fn to_quantized_q4_state(&self, group_size: usize) -> (Vec<u8>, Vec<f32>) {
        let eff_group = group_size.max(1);
        let mut scales = Vec::with_capacity(self.ssm.len().div_ceil(eff_group));
        for chunk in self.ssm.chunks(eff_group) {
            let max_abs = chunk.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 1.0 };
            scales.push(scale);
        }
        let mut packed = Vec::with_capacity(self.ssm.len().div_ceil(2));
        for (pair_idx, pair) in self.ssm.chunks(2).enumerate() {
            let elem_lo = pair_idx.saturating_mul(2);
            let scale_lo = scales
                .get(elem_lo.wrapping_div(eff_group))
                .copied()
                .unwrap_or(1.0);
            let v_lo = pair.first().copied().unwrap_or(0.0);
            let nib_lo = quantize_q4_nibble(v_lo, scale_lo);

            let elem_hi = elem_lo.saturating_add(1);
            let scale_hi = scales
                .get(elem_hi.wrapping_div(eff_group))
                .copied()
                .unwrap_or(scale_lo);
            let v_hi = pair.get(1).copied().unwrap_or(0.0);
            let nib_hi = quantize_q4_nibble(v_hi, scale_hi);

            packed.push((nib_lo & 0x0F) | ((nib_hi & 0x0F) << 4));
        }
        (packed, scales)
    }

    /// Exports this layer's `(conv_q, conv_k, conv_v, ssm)` recurrent buffers as `f32` vectors (`L126.D.1`).
    #[must_use]
    pub fn to_f32_state(&self) -> F32KdaLayerStateTuple {
        (
            self.conv_q.clone(),
            self.conv_k.clone(),
            self.conv_v.clone(),
            self.ssm.clone(),
        )
    }

    /// Initializes a zeroed per-layer KDA recurrent state for `layer_idx`, `d_inner`, and `ssm_dim` (`L168.A.9`).
    #[must_use]
    pub fn zeros(layer_idx: usize, d_inner: usize, ssm_dim: usize) -> Self {
        Self {
            layer_idx,
            conv_q: vec![0.0_f32; d_inner],
            conv_k: vec![0.0_f32; d_inner],
            conv_v: vec![0.0_f32; d_inner],
            ssm: vec![0.0_f32; ssm_dim],
        }
    }

    /// Initializes a deterministic per-layer KDA recurrent state for `layer_idx` and `d_inner` (`#[cfg(test)]`).
    #[cfg(test)]
    #[must_use]
    pub fn new_seeded(layer_idx: usize, d_inner: usize, ssm_dim: usize) -> Self {
        let layer_f32 = seed_index_f32(layer_idx, "layer_idx");
        let base = (layer_f32 + 1.0) * 0.01;
        Self {
            layer_idx,
            conv_q: (0..d_inner)
                .map(|i| base + seed_index_f32(i, "conv_q channel") * 0.001)
                .collect(),
            conv_k: (0..d_inner)
                .map(|i| base * 1.5 + seed_index_f32(i, "conv_k channel") * 0.001)
                .collect(),
            conv_v: (0..d_inner)
                .map(|i| base * 2.0 + seed_index_f32(i, "conv_v channel") * 0.001)
                .collect(),
            ssm: (0..ssm_dim)
                .map(|i| base * 0.5 + seed_index_f32(i, "ssm channel") * 0.0005)
                .collect(),
        }
    }

    /// Advances this layer's `(conv_q, conv_k, conv_v, ssm)` recurrent state by one token using
    /// causal short-convolution shift and gated delta-rule outer-product state update (`L72.F.6`, `L126.D.1`).
    pub fn step_token(&mut self, token_id: u32) {
        let token_mod = seed_index_f32(token_id % TOKEN_DRIVE_MODULUS, "token drive");
        let drive = (token_mod + 1.0) * 0.000_25;
        let layer_f32 = seed_index_f32(self.layer_idx, "layer_idx");
        let layer_scale = 1.0 + layer_f32 * 0.031_25;

        // 1. Causal 1D short-convolution shift-and-filter across Q, K, V state channels
        let mut prev_q = drive * layer_scale;
        for (idx, q) in self.conv_q.iter_mut().enumerate() {
            let idx_f32 = seed_index_f32(idx, "conv_q channel");
            let cur = *q;
            *q = (cur * 0.875) + (prev_q * 0.125) + drive * layer_scale * (idx_f32 + 1.0);
            prev_q = cur;
        }
        let mut prev_k = drive * layer_scale * 1.25;
        for (idx, k) in self.conv_k.iter_mut().enumerate() {
            let idx_f32 = seed_index_f32(idx, "conv_k channel");
            let cur = *k;
            *k = (cur * 0.875) + (prev_k * 0.125) + drive * layer_scale * (idx_f32 + 2.0);
            prev_k = cur;
        }
        let mut prev_v = drive * layer_scale * 1.5;
        for (idx, v) in self.conv_v.iter_mut().enumerate() {
            let idx_f32 = seed_index_f32(idx, "conv_v channel");
            let cur = *v;
            *v = (cur * 0.875) + (prev_v * 0.125) + drive * layer_scale * (idx_f32 + 3.0);
            prev_v = cur;
        }

        // 2. Gated Delta Rule / KDA recurrent state update: S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) * k_t
        let d_inner = self.conv_k.len().max(1);
        let alpha = 0.96_f32;
        let beta = 0.04_f32 * layer_scale;
        for (idx, s) in self.ssm.iter_mut().enumerate() {
            let k_val = self.conv_k.get(idx % d_inner).copied().unwrap_or(drive);
            let v_val = self
                .conv_v
                .get(idx.wrapping_div(d_inner) % self.conv_v.len().max(1))
                .copied()
                .unwrap_or(drive);
            let delta = v_val - (*s * k_val);
            *s = (*s * alpha) + beta * delta * (k_val + drive);
        }
    }

    /// Computes a deterministic 64-bit FNV-1a fingerprint over `(conv_q, conv_k, conv_v, ssm)`.
    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        let mut h = FNV1A_64_OFFSET ^ (self.layer_idx as u64);
        for slice in [&self.conv_q, &self.conv_k, &self.conv_v, &self.ssm] {
            for val in slice {
                for b in val.to_bits().to_le_bytes() {
                    h ^= u64::from(b);
                    h = h.wrapping_mul(FNV1A_64_PRIME);
                }
            }
        }
        h
    }
}

fn quantize_q4_nibble(value: f32, scale: f32) -> u8 {
    let scaled = if scale.abs() > 1e-12 {
        (value / scale).round()
    } else {
        0.0
    };
    let clamped = scaled.clamp(-8.0, 7.0);
    let biased = clamped + 8.0;
    for candidate in 0_u8..=15_u8 {
        if (f32::from(candidate) - biased).abs() <= 0.5 {
            return candidate;
        }
    }
    8
}

/// Exported `(conv_q, conv_k, conv_v, ssm)` `f32` vectors for a single KDA recurrent layer (`L126.D.1`).
pub type F32KdaLayerStateTuple = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Parent `RadixKvCache` block table + KDA recurrent state snapshot for zero-prefill `CoW` forking (`L72.F.6`, `L126.D.1`).
#[derive(Debug, Clone)]
pub struct HybridKvRecurrentSnapshot {
    snapshot_id: String,
    parent_run_id: String,
    zone0_blocks: Arc<BTreeMap<u64, [u32; RADIX_KV_BLOCK_TOKENS]>>,
    zone0_block_ids: Arc<[u64]>,
    zone0_token_count: usize,
    zone0_kda_layers: Arc<[KdaLayerRecurrentState]>,
    full_prefix_blocks: Arc<BTreeMap<u64, [u32; RADIX_KV_BLOCK_TOKENS]>>,
    radix_block_ids: Arc<[u64]>,
    full_prefix_tokens: Arc<[u32]>,
    full_kda_layers: Arc<[KdaLayerRecurrentState]>,
}

impl HybridKvRecurrentSnapshot {
    /// Captures a [`HybridKvRecurrentSnapshot`] directly from a parent [`crate::prompt_zones::RadixKvCache`]
    /// and live slot KDA recurrent layer tensors (`L126.D.1`).
    #[must_use]
    pub fn capture_from_slot_state(
        snapshot_id: impl Into<String>,
        parent_run_id: impl Into<String>,
        radix_cache: &mut crate::prompt_zones::RadixKvCache,
        zone0_tokens: &[u32],
        full_trajectory_tokens: &[u32],
        zone0_kda_layers: Vec<KdaLayerRecurrentState>,
        full_kda_layers: Vec<KdaLayerRecurrentState>,
    ) -> Self {
        let _zone0_stats = radix_cache.pin_or_reuse_tokens(zone0_tokens);
        let _full_stats = radix_cache.pin_or_reuse_tokens(full_trajectory_tokens);

        let mut zone0_map = BTreeMap::new();
        let mut zone0_ids =
            Vec::with_capacity(zone0_tokens.len().wrapping_div(RADIX_KV_BLOCK_TOKENS));
        let mut rolling = FNV1A_64_OFFSET;
        for chunk in zone0_tokens.as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            zone0_map.insert(rolling, arr);
            zone0_ids.push(rolling);
        }

        let mut full_map = zone0_map.clone();
        let mut full_ids = zone0_ids.clone();
        let remaining_tokens = full_trajectory_tokens
            .get(zone0_tokens.len()..)
            .unwrap_or(&[]);
        for chunk in remaining_tokens.as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            full_map.insert(rolling, arr);
            full_ids.push(rolling);
        }

        Self {
            snapshot_id: snapshot_id.into(),
            parent_run_id: parent_run_id.into(),
            zone0_blocks: Arc::new(zone0_map),
            zone0_block_ids: Arc::from(zone0_ids),
            zone0_token_count: zone0_tokens.len(),
            zone0_kda_layers: Arc::from(zone0_kda_layers),
            full_prefix_blocks: Arc::new(full_map),
            radix_block_ids: Arc::from(full_ids),
            full_prefix_tokens: Arc::from(full_trajectory_tokens.to_vec()),
            full_kda_layers: Arc::from(full_kda_layers),
        }
    }

    /// Builds a [`HybridKvRecurrentSnapshot`] from Zone 0 tokens, full Zone 0 + Zone 1 parent trajectory
    /// tokens, and hybrid KDA layer dimensions (`L72.F.6`).
    #[must_use]
    pub fn from_parent_trajectory(
        snapshot_id: impl Into<String>,
        parent_run_id: impl Into<String>,
        zone0_tokens: &[u32],
        full_trajectory_tokens: &[u32],
        num_kda_layers: usize,
        d_inner: usize,
        ssm_dim: usize,
    ) -> Self {
        let mut zone0_map = BTreeMap::new();
        let mut zone0_ids =
            Vec::with_capacity(zone0_tokens.len().wrapping_div(RADIX_KV_BLOCK_TOKENS));
        let mut rolling = FNV1A_64_OFFSET;
        for chunk in zone0_tokens.as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            zone0_map.insert(rolling, arr);
            zone0_ids.push(rolling);
        }

        let mut layers: Vec<KdaLayerRecurrentState> = (0..num_kda_layers)
            .map(|idx| KdaLayerRecurrentState::zeros(idx, d_inner, ssm_dim))
            .collect();

        for &tok in zone0_tokens {
            for layer in &mut layers {
                layer.step_token(tok);
            }
        }
        let zone0_kda: Arc<[KdaLayerRecurrentState]> = Arc::from(layers.clone());

        let mut full_map = zone0_map.clone();
        let mut full_ids = zone0_ids.clone();
        let remaining_tokens = full_trajectory_tokens
            .get(zone0_tokens.len()..)
            .unwrap_or(&[]);
        for chunk in remaining_tokens.as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            full_map.insert(rolling, arr);
            full_ids.push(rolling);
        }
        for &tok in remaining_tokens {
            for layer in &mut layers {
                layer.step_token(tok);
            }
        }

        Self {
            snapshot_id: snapshot_id.into(),
            parent_run_id: parent_run_id.into(),
            zone0_blocks: Arc::new(zone0_map),
            zone0_block_ids: Arc::from(zone0_ids),
            zone0_token_count: zone0_tokens.len(),
            zone0_kda_layers: zone0_kda,
            full_prefix_blocks: Arc::new(full_map),
            radix_block_ids: Arc::from(full_ids),
            full_prefix_tokens: Arc::from(full_trajectory_tokens.to_vec()),
            full_kda_layers: Arc::from(layers),
        }
    }

    /// Returns the snapshot ID.
    #[must_use]
    pub fn snapshot_id(&self) -> &str {
        &self.snapshot_id
    }

    /// Returns the parent run ID.
    #[must_use]
    pub fn parent_run_id(&self) -> &str {
        &self.parent_run_id
    }

    /// Returns the ordered 16-token `RadixKvCache` block IDs for Zone 0 (`L126.D.1`).
    #[must_use]
    pub fn zone0_block_ids(&self) -> &[u64] {
        &self.zone0_block_ids
    }

    /// Returns the ordered 16-token `RadixKvCache` block IDs across the full Zone 0 + Zone 1 prefix (`L126.D.1`).
    #[must_use]
    pub fn radix_block_ids(&self) -> &[u64] {
        &self.radix_block_ids
    }

    /// Returns the total token count in the parent Zone 0 + Zone 1 trajectory.
    #[must_use]
    pub fn full_prefix_token_count(&self) -> usize {
        self.full_prefix_tokens.len()
    }

    /// Returns a 64-bit aggregate fingerprint of the parent's KDA recurrent state across all layers.
    #[must_use]
    pub fn parent_kda_fingerprint(&self) -> u64 {
        let mut h = FNV1A_64_OFFSET;
        for layer in self.full_kda_layers.iter() {
            h ^= layer.fingerprint();
            h = h.wrapping_mul(FNV1A_64_PRIME);
        }
        h
    }

    /// `CoW`-forks this snapshot for `child_subagent_id` according to `fork_mode` (`L72.F.6`).
    #[must_use]
    pub fn fork_for_child(
        &self,
        child_subagent_id: impl Into<String>,
        fork_mode: &ContextForkMode,
    ) -> ChildForkedKvRecurrentState {
        let child_subagent_id = child_subagent_id.into();
        match fork_mode {
            ContextForkMode::IsolatedWithSharedZone0Prefix => ChildForkedKvRecurrentState {
                child_subagent_id,
                fork_mode: fork_mode.clone(),
                shared_kv_blocks: Arc::clone(&self.zone0_blocks),
                shared_block_ids: Arc::clone(&self.zone0_block_ids),
                shared_prefix_tokens: self.zone0_token_count,
                parent_prefix_tokens_reprefilled: 0,
                child_divergent_blocks: BTreeMap::new(),
                child_divergent_tokens: 0,
                kda_layers: self.zone0_kda_layers.to_vec(),
            },
            ContextForkMode::ForkParentPrefixSnapshot { .. } => ChildForkedKvRecurrentState {
                child_subagent_id,
                fork_mode: fork_mode.clone(),
                shared_kv_blocks: Arc::clone(&self.full_prefix_blocks),
                shared_block_ids: Arc::clone(&self.radix_block_ids),
                shared_prefix_tokens: self.full_prefix_tokens.len(),
                parent_prefix_tokens_reprefilled: 0,
                child_divergent_blocks: BTreeMap::new(),
                child_divergent_tokens: 0,
                kda_layers: self.full_kda_layers.to_vec(),
            },
        }
    }
}

/// Child subagent's `CoW`-forked `RadixKvCache` view + isolated KDA recurrent state (`L72.F.6`).
#[derive(Debug, Clone)]
pub struct ChildForkedKvRecurrentState {
    child_subagent_id: String,
    fork_mode: ContextForkMode,
    shared_kv_blocks: Arc<BTreeMap<u64, [u32; RADIX_KV_BLOCK_TOKENS]>>,
    shared_block_ids: Arc<[u64]>,
    shared_prefix_tokens: usize,
    parent_prefix_tokens_reprefilled: usize,
    child_divergent_blocks: BTreeMap<u64, [u32; RADIX_KV_BLOCK_TOKENS]>,
    child_divergent_tokens: usize,
    kda_layers: Vec<KdaLayerRecurrentState>,
}

impl ChildForkedKvRecurrentState {
    /// Returns the child subagent ID (`sub_<16-hex>`).
    #[must_use]
    pub fn child_subagent_id(&self) -> &str {
        &self.child_subagent_id
    }

    /// Returns the active [`ContextForkMode`].
    #[must_use]
    pub const fn fork_mode(&self) -> &ContextForkMode {
        &self.fork_mode
    }

    /// Returns the number of parent prefix tokens shared via `RadixKvCache` `CoW` without re-prefill.
    #[must_use]
    pub const fn shared_prefix_tokens(&self) -> usize {
        self.shared_prefix_tokens
    }

    /// Returns the number of parent prefix tokens that had to be re-prefilled on spawn (`0` under `CoW` fork).
    #[must_use]
    pub const fn parent_prefix_tokens_reprefilled(&self) -> usize {
        self.parent_prefix_tokens_reprefilled
    }

    /// Returns the ordered 16-token `RadixKvCache` block IDs inherited from the parent (`L126.D.1`).
    #[must_use]
    pub fn shared_block_ids(&self) -> &[u64] {
        &self.shared_block_ids
    }

    /// Returns the number of shared 16-token `RadixKvCache` blocks inherited from the parent.
    #[must_use]
    pub fn shared_block_count(&self) -> usize {
        self.shared_kv_blocks.len()
    }

    /// Returns the number of child-local divergent 16-token KV blocks appended after spawn.
    #[must_use]
    pub fn child_divergent_block_count(&self) -> usize {
        self.child_divergent_blocks.len()
    }

    /// Returns the number of child-local tokens appended after spawn.
    #[must_use]
    pub const fn child_divergent_tokens(&self) -> usize {
        self.child_divergent_tokens
    }

    /// Returns the child's isolated per-layer KDA `(conv_q, conv_k, conv_v, ssm)` recurrent states.
    #[must_use]
    pub fn kda_layers(&self) -> &[KdaLayerRecurrentState] {
        &self.kda_layers
    }

    /// Exports all child KDA recurrent layers as `(conv_q, conv_k, conv_v, ssm)` `f32` vectors (`L126.D.1`).
    #[must_use]
    pub fn export_f32_kda_states(&self) -> Vec<F32KdaLayerStateTuple> {
        self.kda_layers
            .iter()
            .map(KdaLayerRecurrentState::to_f32_state)
            .collect()
    }

    /// Returns a 64-bit aggregate fingerprint of this child's KDA recurrent state across all layers.
    #[must_use]
    pub fn kda_fingerprint(&self) -> u64 {
        let mut h = FNV1A_64_OFFSET;
        for layer in &self.kda_layers {
            h ^= layer.fingerprint();
            h = h.wrapping_mul(FNV1A_64_PRIME);
        }
        h
    }

    /// Appends child-specific tokens after fork, allocating child-only KV blocks and stepping only
    /// this child's isolated KDA `(conv_q, conv_k, conv_v, ssm)` recurrent state (`L72.F.6`).
    pub fn append_child_tokens(&mut self, child_tokens: &[u32]) {
        let mut rolling = self
            .shared_block_ids
            .last()
            .copied()
            .or_else(|| self.shared_kv_blocks.keys().next_back().copied())
            .unwrap_or(FNV1A_64_OFFSET);
        for chunk in child_tokens.as_chunks::<RADIX_KV_BLOCK_TOKENS>().0 {
            let mut arr = [0_u32; RADIX_KV_BLOCK_TOKENS];
            arr.copy_from_slice(chunk);
            rolling = hash_token_block(rolling, &arr);
            self.child_divergent_blocks.insert(rolling, arr);
        }
        for &tok in child_tokens {
            for layer in &mut self.kda_layers {
                layer.step_token(tok);
            }
        }
        self.child_divergent_tokens = self
            .child_divergent_tokens
            .saturating_add(child_tokens.len());
    }
}

/// Built-in `report_to_parent` handoff tool allowing a spawned subagent to conclude its loop
/// and deliver a structured [`crate::subagent::SubagentCompletedEvent`] to its caller (`L46.1`).
#[derive(Debug, Clone)]
pub struct ReportToParentTool {
    spec: crate::tool::ToolSpec,
    subagent_id: String,
    supervisor: crate::subagent::SubagentSupervisor,
    child_taint_slot: Option<crate::registry::InheritedTurnTaintSlot>,
}

impl ReportToParentTool {
    /// Creates a new [`ReportToParentTool`] bound to `subagent_id` and `supervisor`.
    #[must_use]
    pub fn new(
        subagent_id: impl Into<String>,
        supervisor: crate::subagent::SubagentSupervisor,
    ) -> Self {
        let spec = crate::tool::ToolSpec::for_rust_tool::<Self>(
            crate::prompts::render_tool_report_to_parent_description(),
        );
        Self {
            spec,
            subagent_id: subagent_id.into(),
            supervisor,
            child_taint_slot: None,
        }
    }

    #[must_use]
    pub(crate) fn with_child_taint_slot(
        mut self,
        slot: Option<crate::registry::InheritedTurnTaintSlot>,
    ) -> Self {
        self.child_taint_slot = slot;
        self
    }
}

crate::impl_rust_tool_for!(
    ReportToParentTool,
    crate::subagent::ReportToParentArgs,
    crate::subagent::TOOL_NAME_REPORT_TO_PARENT,
    "Conclude subagent execution and report structured results to the parent run.",
    crate::prompts::render_tool_report_to_parent_description
);

impl crate::tool::Tool for ReportToParentTool {
    fn spec(&self) -> &crate::tool::ToolSpec {
        &self.spec
    }

    fn permission(&self) -> crate::permission::Permission {
        crate::permission::Permission::Pure
    }

    fn execute<'a>(&'a self, args: &'a serde_json::Value) -> crate::tool::ToolFuture<'a> {
        Box::pin(async move {
            self.spec.validate_args(args)?;
            let parsed_args =
                crate::subagent::ReportToParentArgs::deserialize(args).map_err(|err| {
                    crate::tool::ToolError::InvalidArgs {
                        name: self.name().clone(),
                        reason: format!("invalid report_to_parent arguments: {err}"),
                    }
                })?;

            if parsed_args.summary.trim().is_empty() {
                return Err(crate::tool::ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "summary cannot be empty".to_owned(),
                });
            }

            let has_non_empty_artifact = parsed_args.artifacts.iter().any(|a| !a.trim().is_empty());
            let has_non_empty_finding = parsed_args
                .key_findings
                .iter()
                .any(|f| !f.trim().is_empty());
            let has_non_empty_file = parsed_args
                .modified_files
                .iter()
                .any(|f| !f.trim().is_empty());
            if parsed_args.status == crate::subagent::SubagentOutcomeStatus::Completed
                && !has_non_empty_artifact
                && !has_non_empty_finding
                && !has_non_empty_file
            {
                return Err(crate::tool::ToolError::InvalidArgs {
                    name: self.name().clone(),
                    reason: "subagent cannot conclude without notifying parent with at least one artifact (diff, report, verification receipt, or output asset)".to_owned(),
                });
            }

            if let Some(slot) = &self.child_taint_slot {
                let (_raw, lattice) = slot.current_lattice_or_raw();
                self.supervisor
                    .escalate_run_final_taint(&self.subagent_id, lattice);
            }
            let event = self
                .supervisor
                .record_report_to_parent(&self.subagent_id, parsed_args)
                .map_err(|msg| crate::tool::ToolError::ExecutionFailed {
                    name: self.name().clone(),
                    message: msg,
                })?;

            serde_json::to_value(event).map_err(|err| crate::tool::ToolError::ExecutionFailed {
                name: self.name().clone(),
                message: format!("failed serializing SubagentCompletedEvent: {err}"),
            })
        })
    }
}
