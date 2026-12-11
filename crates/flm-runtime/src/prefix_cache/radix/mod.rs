//! Unified Hybrid GQA + KDA Recurrent Radix-Tree Prefix Cache (`RadixKvCache`, `docs/design/web_eng`.
//!
//!
//! Stores 16-token Copy-on-Write reference-counted GQA KV page blocks (`Arc<KvPageBlock>`) paired
//! with KDA recurrent state checkpoints (`Arc<RecurrentStateCheckpoint>` holding `conv_state` and
//! `s_state`), and supports tiered eviction/restoration via [`KvSnapshotStore`].

#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use crate::{
    error::{Result, RuntimeError},
    prefix_cache::{AdapterIdentity, PrefixHash, RadixEdgeKey, RadixNodeKey},
};

/// Number of tokens stored per radix-tree KV cache block (`docs/design/web_engine.md` §10.1).
pub const RADIX_BLOCK_TOKENS: usize = 16;

/// Interval in radix blocks (`4 * 16 = 64` tokens) at which periodic KDA recurrent checkpoints are pinned.
pub const KDA_CHECKPOINT_STRIDE_BLOCKS: usize = 4;

/// Default number of float32 elements per synthetic/initialized KV page block channel.
pub const DEFAULT_KV_PAGE_FLOATS: usize = 256;

/// Maximum target restoration latency for [`KvSnapshotStore`] (`15 ms` per `L49.1`).
pub const MAX_TARGET_RESTORE_MS: u128 = 15;

/// Compute FIPS 180-4 SHA-256 32-byte digest of `data` using hardware-accelerated [`sha2::Sha256`].
pub(crate) fn sha256_digest(data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(data).into()
}

mod snapshot_store;
pub use snapshot_store::*;

/// Unified Hybrid GQA + KDA Recurrent Radix-Tree Cache (`L49.1`, `L74.I.1`, `L75.I.2`).
///
/// Reference-counted copy-on-write snapshot of `(SessionState, last_logits)`.
pub type SharedSessionSnapshot = Arc<(flm_engine::SessionState, Vec<f32>)>;

pub(crate) type RadixSnapshotKey = (
    PrefixHash,
    super::AdapterSetDigest,
    crate::types::PrincipalScope,
);

pub use super::radix_splits::{
    DEFAULT_MOE_NUM_EXPERTS, DEFAULT_MOE_TOP_K, EnsemblePrefillAndForkResult,
    HybridPrefillPassResult, InteriorKdaSnapshot, KDA_STRIDE_TOKENS, LinearPrefixLookupResult,
    MEDIA_KEY_TAG, MediaTokenSpan, PRE_THINKING_SUFFIX_TOKENS, PendingBranchSnapshot,
    PrefillStreamingMode, PrefixCompatibilityKey, PrerouterRouteTable, RecurrentSnapshotSplits,
    advance_kda_recurrent_segment, clamp_seed_token_offset,
    compute_rolling_prefix_hashes_with_adapter, effective_key_tokens, fold_sha256_pos,
    inside_atomic_media_item, rewind_atomic_media_offset, select_deepest_anchor_binary_search,
    select_recovery_streaming_mode,
};

/// Unified radix tree prefix cache (`RadixKvCache`) for hybrid KDA + MLA attention (`L74.E.1`, `L74.I.1`).
///
/// Shares 16-token MLA KV pages via `Arc<KvPageBlock>` copy-on-write handles (`0` duplicate page
/// allocations) and reuses KDA recurrent checkpoints (`ConvState` + `S`) across sessions and subagents.
#[derive(Debug, Default)]
pub struct RadixKvCache {
    /// Active `LoRA` / `Recover-LoRA` adapter identity (`docs/design/training_and_quant.md` §4.11).
    pub(crate) active_adapter: AdapterIdentity,
    /// Active principal security scope (`PrincipalScope::Loopback` by default).
    pub(crate) active_scope: crate::types::PrincipalScope,
    /// Radix tree nodes keyed by `(PrefixHash, AdapterSetDigest, PrincipalScope)` at 16-token boundaries (`L180.F`).
    pub(crate) nodes: HashMap<RadixNodeKey, HybridPrefixNode>,
    /// Radix tree edges keyed by `(PrefixHash, TokenId, AdapterSetDigest)` (`L75.I.2`, `L180.F`).
    pub(crate) edges: HashMap<RadixEdgeKey, PrefixHash>,
    /// Reference-counted `CoW` session snapshots keyed by `(PrefixHash, AdapterSetDigest, PrincipalScope)` (`L75.I.2`).
    pub(crate) snapshots: HashMap<RadixSnapshotKey, SharedSessionSnapshot>,
    /// Session handle ownership index mapping `(PrefixHash, AdapterSetDigest, PrincipalScope)` -> owning `Hot` `SessionId`s (`L180.F`).
    pub(crate) session_owners: HashMap<RadixSnapshotKey, HashSet<crate::types::SessionId>>,
    /// Token-granular effective KV prefixes registered for hybrid interior split and branch matching (`L106.D.1`, `L106.D.2`).
    pub(crate) hybrid_kv_prefixes: Vec<(PrefixCompatibilityKey, Vec<u64>)>,
    /// Interior (`pre_thinking`, branch-point, and stride) KDA recurrent snapshots (`L106.D.1`).
    pub(crate) interior_kda_snapshots: super::radix_splits::InteriorKdaSnapshotMap,
    /// Monotonic page ID generator.
    next_page_id: u64,
    /// Monotonic checkpoint ID generator.
    next_checkpoint_id: u64,
    /// Monotonic LRU access clock.
    access_clock: u64,
    /// Total unique physical `KvPageBlock` allocations performed.
    total_page_allocations: u64,
    /// Count of duplicate physical page allocations for already-cached prefix blocks (must remain `0`).
    duplicate_page_allocations: u64,
    /// Count of 16-token prefix blocks satisfied via `O(1)` `Arc<KvPageBlock>` `CoW` reuse.
    reused_page_hits: u64,
    /// Count of KDA recurrent checkpoints reused across sessions/subagents.
    checkpoint_reuses: u64,
    /// Cumulative radix hash/edge/snapshot probe count (`L153.B.4`).
    pub(crate) hash_probes: u64,
    /// Cumulative `fork_snapshot` invocation count (`L153.B.4`).
    pub(crate) fork_snapshot_calls: u64,
}

impl RadixKvCache {
    /// Create a new empty `RadixKvCache` with no active adapter (`AdapterIdentity::None`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a new empty `RadixKvCache` bound to `active_adapter`.
    #[must_use]
    pub fn with_active_adapter(active_adapter: AdapterIdentity) -> Self {
        Self {
            active_adapter,
            ..Self::default()
        }
    }

    /// Return the currently active [`AdapterIdentity`].
    #[must_use]
    pub const fn active_adapter(&self) -> AdapterIdentity {
        self.active_adapter
    }

    /// Activate, switch, or deactivate (`AdapterIdentity::None`) the active adapter (`docs/design/training_and_quant.md` §4.11).
    ///
    /// Invalidates all resident radix nodes whose `adapter_identity` does not match `adapter` and
    /// returns the number of invalidated 16-token block nodes.
    pub fn set_active_adapter(&mut self, adapter: AdapterIdentity) -> usize {
        self.active_adapter = adapter;
        let digest = adapter.digest();
        let before = self.nodes.len();
        self.nodes
            .retain(|key, node| key.adapter_digest == digest && node.adapter_identity == adapter);
        self.edges.retain(|edge, _| edge.adapter_digest == digest);
        self.snapshots
            .retain(|&(_hash, snap_digest, _), _| snap_digest == digest);
        self.session_owners
            .retain(|&(_hash, snap_digest, _), _| snap_digest == digest);
        before.saturating_sub(self.nodes.len())
    }

    /// Look up the child [`PrefixHash`] along the strongly typed `(parent_hash, token_id, adapter_digest)` edge (`L180.F`).
    #[must_use]
    pub fn edge_target(
        &self,
        parent_hash: PrefixHash,
        token_id: flm_common::TokenId,
        adapter_digest: super::AdapterSetDigest,
    ) -> Option<PrefixHash> {
        self.edges
            .get(&RadixEdgeKey::new(parent_hash, token_id, adapter_digest))
            .copied()
    }

    /// Return whether a directed radix edge `(parent_hash, token_id, adapter_digest)` exists (`L180.F`).
    #[must_use]
    pub fn has_prefix_edge(
        &self,
        parent_hash: PrefixHash,
        token_id: flm_common::TokenId,
        adapter_digest: super::AdapterSetDigest,
    ) -> bool {
        self.edge_target(parent_hash, token_id, adapter_digest)
            .is_some()
    }

    /// Return whether any edge transitioning on `(token_id, adapter_digest)` exists in the radix tree (`L75.I.2`).
    #[must_use]
    pub fn has_edge(
        &self,
        token_id: flm_common::TokenId,
        adapter_digest: super::AdapterSetDigest,
    ) -> bool {
        self.edges
            .keys()
            .any(|edge| edge.token_id == token_id && edge.adapter_digest == adapter_digest)
    }

    fn extract_kda_recurrent_state(state: &flm_engine::SessionState) -> (Vec<f32>, Vec<f32>) {
        let mut conv_len = 0_usize;
        let mut s_len = 0_usize;
        for layer in &state.model_state.layers {
            if let flm_model::model::LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } = layer
            {
                conv_len = conv_len
                    .saturating_add(conv_q.buffer.len())
                    .saturating_add(conv_k.buffer.len())
                    .saturating_add(conv_v.buffer.len());
                s_len = s_len.saturating_add(ssm.state.len());
            }
        }
        let mut conv_state = Vec::with_capacity(conv_len);
        let mut s_state = Vec::with_capacity(s_len);
        for layer in &state.model_state.layers {
            if let flm_model::model::LayerState::Kda {
                conv_q,
                conv_k,
                conv_v,
                ssm,
            } = layer
            {
                conv_state.extend_from_slice(&conv_q.buffer);
                conv_state.extend_from_slice(&conv_k.buffer);
                conv_state.extend_from_slice(&conv_v.buffer);
                s_state.extend_from_slice(&ssm.state);
            }
        }
        (conv_state, s_state)
    }

    fn has_all_prefix_blocks(&self, tokens: &[u32], adapter: AdapterIdentity) -> bool {
        let digest = adapter.digest();
        let mut rolling = PrefixHash::from_adapter(adapter);
        for chunk in tokens.as_chunks::<RADIX_BLOCK_TOKENS>().0 {
            for &tok in chunk {
                rolling = rolling.extend(tok);
            }
            let key = RadixNodeKey::new(rolling, digest, self.active_scope.clone());
            if self
                .nodes
                .get(&key)
                .is_none_or(|n| n.adapter_identity != adapter || n.scope != self.active_scope)
            {
                return false;
            }
        }
        true
    }

    /// Insert a reference-counted session state snapshot and its 16-token [`HybridPrefixNode`] blocks
    /// scoped to `(tokens, adapter_digest)` (`L75.I.2`, `L80.E.2`, `L180.F`).
    pub fn insert_snapshot(
        &mut self,
        tokens: &[u32],
        adapter_digest: super::AdapterSetDigest,
        state: flm_engine::SessionState,
        last_logits: Vec<f32>,
    ) -> (PrefixHash, RadixPrefixLease) {
        let adapter = AdapterIdentity::from_digest(adapter_digest);
        let prev_adapter = self.active_adapter;
        self.active_adapter = adapter;
        let (conv_state, s_state) = Self::extract_kda_recurrent_state(&state);
        let lease = self.insert_or_reuse_prefix(tokens, &conv_state, &s_state);
        let mut parent = PrefixHash::from_adapter(adapter);
        for &tok in tokens {
            let child = parent.extend(tok);
            self.edges.insert(
                RadixEdgeKey::new(parent, flm_common::TokenId::new(tok), adapter_digest),
                child,
            );
            parent = child;
        }
        self.snapshots.insert(
            (parent, adapter_digest, self.active_scope.clone()),
            Arc::new((state, last_logits)),
        );
        self.active_adapter = prev_adapter;
        (parent, lease)
    }

    /// Insert a reference-counted session state snapshot bound to `session_id` so demotion to `Warm`/`Cold` immediately frees its `Hot` memory (`L83.B.1`, `L180.F`).
    pub fn insert_snapshot_for_session(
        &mut self,
        session_id: crate::types::SessionId,
        tokens: &[u32],
        adapter_digest: super::AdapterSetDigest,
        state: flm_engine::SessionState,
        last_logits: Vec<f32>,
    ) -> (PrefixHash, RadixPrefixLease) {
        let (rolling, lease) = self.insert_snapshot(tokens, adapter_digest, state, last_logits);
        self.session_owners
            .entry((rolling, adapter_digest, self.active_scope.clone()))
            .or_default()
            .insert(session_id);
        (rolling, lease)
    }

    /// Release all pinned `Hot` `SessionState` snapshots owned by `session_id` upon demotion
    /// to `Warm`, `Cold`, or `Evicted`, returning freed bytes (`>= 19.265 MiB` per snapshot, `L83.B.1`, `L180.F`).
    pub fn release_hot_snapshots_for_session(
        &mut self,
        session_id: &crate::types::SessionId,
    ) -> usize {
        let keys_to_release: Vec<RadixSnapshotKey> = self
            .session_owners
            .iter_mut()
            .filter_map(|(k, owners)| {
                if owners.remove(session_id) && owners.is_empty() {
                    Some(k.clone())
                } else {
                    None
                }
            })
            .collect();
        let mut freed_bytes = 0usize;
        for key in keys_to_release {
            self.session_owners.remove(&key);
            if self.snapshots.remove(&key).is_some() {
                freed_bytes =
                    freed_bytes.saturating_add(crate::config::ESTIMATED_SESSION_STATE_BYTES);
            }
        }
        let pruned_nodes = self.prune_unreferenced_nodes();
        tracing::trace!(
            session_id = %session_id,
            pruned_nodes,
            freed_bytes,
            "Pruned unreferenced radix nodes on session snapshot release"
        );
        freed_bytes
    }

    /// Release all unowned `Hot` `SessionState` snapshots (used when all `Hot` sessions in a registry
    /// have been demoted to `Warm`/`Cold`).
    pub fn release_unowned_hot_snapshots(&mut self) -> usize {
        let unowned: Vec<RadixSnapshotKey> = self
            .snapshots
            .keys()
            .filter(|k| self.session_owners.get(*k).is_none_or(HashSet::is_empty))
            .cloned()
            .collect();
        let mut freed = 0usize;
        for key in unowned {
            self.session_owners.remove(&key);
            if self.snapshots.remove(&key).is_some() {
                freed = freed.saturating_add(crate::config::ESTIMATED_SESSION_STATE_BYTES);
            }
        }
        if freed > 0 {
            let pruned = self.prune_unreferenced_nodes();
            tracing::trace!(pruned, freed, "Pruned unowned hot radix snapshots");
        }
        freed
    }

    /// Total `Hot` `SessionState` bytes currently retained inside `RadixKvCache::snapshots` (`L83.B.1`).
    #[must_use]
    pub fn retained_hot_snapshot_bytes(&self) -> usize {
        self.snapshots
            .len()
            .saturating_mul(crate::config::ESTIMATED_SESSION_STATE_BYTES)
    }

    /// Fork a shared prefix snapshot for `(tokens, adapter_digest)` preserving `Arc::ptr_eq`.
    ///
    /// page sharing and cloning only KDA recurrent/conv state (`L83.B.2`, `L83.B.7`).
    pub fn fork_snapshot_cow(
        &mut self,
        tokens: &[u32],
        adapter_digest: super::AdapterSetDigest,
    ) -> Option<(
        flm_engine::SessionState,
        Vec<f32>,
        RadixPrefixLease,
        crate::tiered_state::ForkCowMetrics,
    )> {
        let (snap, lease) = self.fork_snapshot(tokens, adapter_digest)?;
        let mut forked_state = match snap.0.try_fork_cow() {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "RadixKvCache::fork_snapshot_cow failed to sync device state; treating as miss"
                );
                return None;
            }
        };
        forked_state.detach_device_state();
        let metrics =
            crate::tiered_state::ForkCowMetrics::from_session_state_fork(&snap.0, &forked_state);
        Some((forked_state, snap.1.clone(), lease, metrics))
    }

    /// Fork a shared prefix snapshot at an already-verified `(hash, adapter_digest)` node from a
    /// single-pass radix walk (`L153.B.4`), without re-walking token edges.
    pub fn fork_snapshot_cow_at_verified_hash(
        &mut self,
        tokens: &[u32],
        hash: PrefixHash,
        adapter_digest: super::AdapterSetDigest,
    ) -> Option<(
        flm_engine::SessionState,
        Vec<f32>,
        RadixPrefixLease,
        crate::tiered_state::ForkCowMetrics,
    )> {
        self.fork_snapshot_calls = self.fork_snapshot_calls.saturating_add(1);
        let adapter = AdapterIdentity::from_digest(adapter_digest);
        let snapshot = Arc::clone(self.snapshots.get(&(
            hash,
            adapter_digest,
            self.active_scope.clone(),
        ))?);
        let prev_adapter = self.active_adapter;
        self.active_adapter = adapter;
        let lease = if self.has_all_prefix_blocks(tokens, adapter) {
            self.insert_or_reuse_prefix(tokens, &[], &[])
        } else {
            let (conv_state, s_state) = Self::extract_kda_recurrent_state(&snapshot.0);
            self.insert_or_reuse_prefix(tokens, &conv_state, &s_state)
        };
        self.active_adapter = prev_adapter;
        let mut forked_state = match snapshot.0.try_fork_cow() {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "RadixKvCache::fork_snapshot_cow_at_verified_hash failed to sync device state; treating as miss"
                );
                return None;
            }
        };
        forked_state.detach_device_state();
        let metrics = crate::tiered_state::ForkCowMetrics::from_session_state_fork(
            &snapshot.0,
            &forked_state,
        );
        Some((forked_state, snapshot.1.clone(), lease, metrics))
    }

    /// Fork a shared prefix snapshot for `(tokens, adapter_digest)` in $O(1)$ via `Arc` reference count
    /// increments without copying host KV buffers (`L75.I.2`, `L80.E.2`, `L180.F`).
    ///
    /// Returns `None` if `tokens` or `adapter_digest` does not match an existing parent-chained edge
    /// (preventing cross-adapter KV contamination when `lora_b` differs from `lora_a` or empty `[]`).
    pub fn fork_snapshot(
        &mut self,
        tokens: &[u32],
        adapter_digest: super::AdapterSetDigest,
    ) -> Option<(SharedSessionSnapshot, RadixPrefixLease)> {
        self.fork_snapshot_calls = self.fork_snapshot_calls.saturating_add(1);
        let adapter = AdapterIdentity::from_digest(adapter_digest);
        let mut parent = PrefixHash::from_adapter(adapter);
        for &tok in tokens {
            let expected_child = parent.extend(tok);
            self.hash_probes = self.hash_probes.saturating_add(1);
            let edge_key = RadixEdgeKey::new(parent, flm_common::TokenId::new(tok), adapter_digest);
            let &actual_child = self.edges.get(&edge_key)?;
            if actual_child != expected_child {
                return None;
            }
            parent = actual_child;
        }
        self.hash_probes = self.hash_probes.saturating_add(1);
        let snapshot = Arc::clone(self.snapshots.get(&(
            parent,
            adapter_digest,
            self.active_scope.clone(),
        ))?);
        let prev_adapter = self.active_adapter;
        self.active_adapter = adapter;
        let lease = if self.has_all_prefix_blocks(tokens, adapter) {
            self.insert_or_reuse_prefix(tokens, &[], &[])
        } else {
            let (conv_state, s_state) = Self::extract_kda_recurrent_state(&snapshot.0);
            self.insert_or_reuse_prefix(tokens, &conv_state, &s_state)
        };
        self.active_adapter = prev_adapter;
        Some((snapshot, lease))
    }

    /// Total physical `KvPageBlock` allocations performed by this cache.
    #[must_use]
    pub const fn total_page_allocations(&self) -> u64 {
        self.total_page_allocations
    }

    /// Number of duplicate page allocations for identical prefix blocks (invariant: `0`).
    #[must_use]
    pub const fn duplicate_page_allocations(&self) -> u64 {
        self.duplicate_page_allocations
    }

    /// Total number of 16-token prefix blocks reused via `CoW` `Arc<KvPageBlock>`.
    #[must_use]
    pub const fn reused_page_hits(&self) -> u64 {
        self.reused_page_hits
    }

    /// Total number of KDA recurrent state checkpoints reused.
    #[must_use]
    pub const fn checkpoint_reuses(&self) -> u64 {
        self.checkpoint_reuses
    }

    /// Number of 16-token radix block nodes currently resident.
    #[must_use]
    pub fn num_resident_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Number of resident [`HybridPrefixNode`] entries in `self.nodes` (`L85.B.1`).
    #[must_use]
    pub fn nodes_len(&self) -> usize {
        self.nodes.len()
    }

    /// Number of token edges currently retained in `self.edges` (`L85.B.1`).
    #[must_use]
    pub fn edges_len(&self) -> usize {
        self.edges.len()
    }

    /// Number of session snapshots currently retained in `self.snapshots` (`L85.B.1`).
    #[must_use]
    pub fn snapshots_len(&self) -> usize {
        self.snapshots.len()
    }

    /// Evict up to `max_leaves` least-recently-used leaf nodes/snapshots and prune unreferenced
    ///
    /// [`HybridPrefixNode`] buffers (`k_cache`, `v_cache`, `recurrent_checkpoint`) from `self.nodes`
    /// and `self.edges` (`L85.B.1`).
    pub fn evict_lru_leaves(&mut self, max_leaves: usize) -> usize {
        if max_leaves == 0 {
            return 0;
        }
        let mut sorted_nodes: Vec<(RadixNodeKey, u64)> = self
            .nodes
            .iter()
            .map(|(k, n)| (k.clone(), n.last_access_tick))
            .collect();
        sorted_nodes.sort_by_key(|&(_, tick)| tick);

        let mut evicted_count = 0usize;
        for (node_key, _tick) in sorted_nodes.into_iter().take(max_leaves) {
            let snap_key = (
                node_key.prefix_hash,
                node_key.adapter_digest,
                node_key.scope.clone(),
            );
            if self.nodes.remove(&node_key).is_some() {
                evicted_count = evicted_count.saturating_add(1);
            }
            self.snapshots.remove(&snap_key);
            self.session_owners.remove(&snap_key);
        }

        if evicted_count < max_leaves && !self.snapshots.is_empty() {
            let remaining = max_leaves.saturating_sub(evicted_count);
            let snap_keys: Vec<RadixSnapshotKey> =
                self.snapshots.keys().take(remaining).cloned().collect();
            for key in snap_keys {
                if self.snapshots.remove(&key).is_some() {
                    self.session_owners.remove(&key);
                    self.nodes
                        .remove(&RadixNodeKey::new(key.0, key.1, key.2.clone()));
                    evicted_count = evicted_count.saturating_add(1);
                }
            }
        }

        evicted_count = evicted_count.saturating_add(self.prune_unreferenced_nodes());
        evicted_count
    }

    /// Prune any [`HybridPrefixNode`]s and `self.edges` that are no longer referenced by active snapshots (`L85.B.1`, `L180.F`).
    pub fn prune_unreferenced_nodes(&mut self) -> usize {
        let before = self.nodes.len();
        if self.snapshots.is_empty() {
            self.nodes.clear();
            self.edges.clear();
            return before;
        }
        let mut referenced_nodes = HashSet::new();
        let mut referenced_edges = HashSet::new();
        for key in self.snapshots.keys() {
            referenced_nodes.insert(RadixNodeKey::new(key.0, key.1, key.2.clone()));
            if let Some(snap_arc) = self.snapshots.get(key) {
                let adapter = AdapterIdentity::from_digest(key.1);
                let mut parent = PrefixHash::from_adapter(adapter);
                for &tok in &snap_arc.0.token_history {
                    let child = parent.extend(tok);
                    referenced_edges.insert(RadixEdgeKey::new(
                        parent,
                        flm_common::TokenId::new(tok),
                        key.1,
                    ));
                    referenced_nodes.insert(RadixNodeKey::new(child, key.1, key.2.clone()));
                    parent = child;
                }
            }
        }
        self.nodes
            .retain(|node_key, _| referenced_nodes.contains(node_key));
        self.edges.retain(|edge_key, target_hash| {
            referenced_edges.contains(edge_key)
                || self.nodes.keys().any(|nk| {
                    nk.prefix_hash == *target_hash && nk.adapter_digest == edge_key.adapter_digest
                })
        });
        before.saturating_sub(self.nodes.len())
    }

    /// Insert or reuse 16-token [`HybridPrefixNode`] blocks for `tokens` under `self.active_adapter`.
    pub fn insert_or_reuse_prefix(
        &mut self,
        tokens: &[u32],
        conv_state: &[f32],
        s_state: &[f32],
    ) -> RadixPrefixLease {
        let (chunks, _) = tokens.as_chunks::<RADIX_BLOCK_TOKENS>();
        let num_blocks = chunks.len();
        let mut gqa_pages = Vec::with_capacity(num_blocks);
        let mut latest_checkpoint: Option<Arc<RecurrentStateCheckpoint>> = None;
        let mut rolling_hash = PrefixHash::from_adapter(self.active_adapter);
        let adapter_digest = self.active_adapter.digest();
        let mut reused_blocks = 0_usize;
        let mut newly_allocated_blocks = 0_usize;
        let has_explicit_kda = !conv_state.is_empty() || !s_state.is_empty();
        let mut shared_explicit_ckpt: Option<Arc<RecurrentStateCheckpoint>> = None;

        for (block_idx, &block_tokens) in chunks.iter().enumerate() {
            for &tok in &block_tokens {
                let next_hash = rolling_hash.extend(tok);
                self.edges.insert(
                    RadixEdgeKey::new(rolling_hash, flm_common::TokenId::new(tok), adapter_digest),
                    next_hash,
                );
                rolling_hash = next_hash;
            }

            self.access_clock = self.access_clock.saturating_add(1);
            let tick = self.access_clock;
            let node_key =
                RadixNodeKey::new(rolling_hash, adapter_digest, self.active_scope.clone());

            if let Some(existing) = self.nodes.get_mut(&node_key).filter(|n| {
                n.adapter_identity == self.active_adapter && n.scope == self.active_scope
            }) {
                existing.last_access_tick = tick;
                gqa_pages.push(Arc::clone(&existing.gqa_page));
                if let Some(ckpt) = &existing.kda_checkpoint {
                    latest_checkpoint = Some(Arc::clone(ckpt));
                    self.checkpoint_reuses = self.checkpoint_reuses.saturating_add(1);
                }
                reused_blocks = reused_blocks.saturating_add(1);
                self.reused_page_hits = self.reused_page_hits.saturating_add(1);
            } else {
                self.next_page_id = self.next_page_id.saturating_add(1);
                let page_id = self.next_page_id;
                let page = Arc::new(KvPageBlock::new(page_id, block_idx, block_tokens));
                self.total_page_allocations = self.total_page_allocations.saturating_add(1);
                gqa_pages.push(Arc::clone(&page));

                let is_boundary = (block_idx + 1 == num_blocks)
                    || ((block_idx + 1) % KDA_CHECKPOINT_STRIDE_BLOCKS == 0);
                let kda_checkpoint = if has_explicit_kda && is_boundary {
                    let ckpt = if let Some(ref existing_ckpt) = shared_explicit_ckpt {
                        Arc::clone(existing_ckpt)
                    } else {
                        self.next_checkpoint_id = self.next_checkpoint_id.saturating_add(1);
                        let created = Arc::new(RecurrentStateCheckpoint::new(
                            self.next_checkpoint_id,
                            num_blocks * RADIX_BLOCK_TOKENS,
                            conv_state.to_vec(),
                            s_state.to_vec(),
                        ));
                        shared_explicit_ckpt = Some(Arc::clone(&created));
                        created
                    };
                    latest_checkpoint = Some(Arc::clone(&ckpt));
                    Some(ckpt)
                } else {
                    None
                };

                let node = HybridPrefixNode {
                    block_tokens,
                    prefix_hash: rolling_hash,
                    adapter_identity: self.active_adapter,
                    scope: self.active_scope.clone(),
                    gqa_page: page,
                    gqa_pages: gqa_pages.clone(),
                    kda_checkpoint,
                    last_access_tick: tick,
                };
                self.nodes.insert(node_key, node);
                newly_allocated_blocks = newly_allocated_blocks.saturating_add(1);
            }
        }

        RadixPrefixLease {
            total_blocks: num_blocks,
            reused_blocks,
            newly_allocated_blocks,
            gqa_pages,
            kda_checkpoint: latest_checkpoint,
        }
    }

    /// Spawn parallel subagent trajectories sharing `shared_prefix_tokens` (`L49.1`).
    ///
    /// Ensures the shared prefix is populated at most once and all subagents share 100% of the
    /// prefix `Arc<KvPageBlock>` and `Arc<RecurrentStateCheckpoint>` allocations (`0` duplicate pages).
    pub fn fork_subagent_sessions(
        &mut self,
        shared_prefix_tokens: &[u32],
        subagent_suffixes: &[impl AsRef<[u32]>],
        conv_state: &[f32],
        s_state: &[f32],
    ) -> Vec<RadixPrefixLease> {
        // Ensure parent prefix is registered once
        let _parent_lease = self.insert_or_reuse_prefix(shared_prefix_tokens, conv_state, s_state);

        let max_suffix_len = match subagent_suffixes
            .iter()
            .map(|s| s.as_ref().len())
            .max()
            .as_ref()
        {
            Some(&val) => val,
            None => 0,
        };
        let mut full_tokens =
            Vec::with_capacity(shared_prefix_tokens.len().saturating_add(max_suffix_len));
        let mut leases = Vec::with_capacity(subagent_suffixes.len());
        for suffix in subagent_suffixes {
            full_tokens.clear();
            full_tokens.extend_from_slice(shared_prefix_tokens);
            full_tokens.extend_from_slice(suffix.as_ref());
            let lease = self.insert_or_reuse_prefix(&full_tokens, conv_state, s_state);
            leases.push(lease);
        }
        leases
    }

    /// Evict the radix chain for `prefix_tokens` to [`KvSnapshotStore`] (`L49.1`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if any block is missing or persistence fails.
    pub fn evict_prefix_to_store(
        &mut self,
        model_id: &str,
        prefix_tokens: &[u32],
        store: &mut KvSnapshotStore,
    ) -> Result<String> {
        let (chunks, _) = prefix_tokens.as_chunks::<RADIX_BLOCK_TOKENS>();
        let num_blocks = chunks.len();
        let adapter_digest = self.active_adapter.digest();
        let mut chain = Vec::with_capacity(num_blocks);
        let mut rolling_hash = PrefixHash::from_adapter(self.active_adapter);
        let mut keys_to_remove = Vec::with_capacity(num_blocks);

        for (block_idx, chunk) in chunks.iter().enumerate() {
            for &tok in chunk {
                rolling_hash = rolling_hash.extend(tok);
            }
            let node_key =
                RadixNodeKey::new(rolling_hash, adapter_digest, self.active_scope.clone());
            let node = self.nodes.get(&node_key).cloned().ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "cannot evict missing radix block at index {block_idx}"
                ))
            })?;
            chain.push(node);
            keys_to_remove.push(node_key);
        }

        let key = store.persist_chain_with_adapter(
            model_id,
            self.active_adapter,
            prefix_tokens,
            &chain,
        )?;
        for node_key in keys_to_remove {
            self.nodes.remove(&node_key);
        }
        Ok(key)
    }

    /// Restore an evicted [`HybridPrefixNode`] chain from [`KvSnapshotStore`] into [`RadixKvCache`] (`L49.1`).
    ///
    /// Reuses restored `Arc<KvPageBlock>` and `Arc<RecurrentStateCheckpoint>` nodes with `0` duplicate
    /// page allocations.
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if loading from [`KvSnapshotStore`] fails.
    pub fn restore_prefix_from_store(
        &mut self,
        model_id: &str,
        prefix_tokens: &[u32],
        store: &mut KvSnapshotStore,
    ) -> Result<RadixPrefixLease> {
        let restored_nodes =
            store.load_chain_with_adapter(model_id, self.active_adapter, prefix_tokens)?;
        let total_blocks = restored_nodes.len();
        let mut gqa_pages = Vec::with_capacity(total_blocks);
        let mut latest_checkpoint = None;
        for mut node in restored_nodes {
            self.access_clock = self.access_clock.saturating_add(1);
            node.last_access_tick = self.access_clock;
            gqa_pages.push(Arc::clone(&node.gqa_page));
            if let Some(ckpt) = &node.kda_checkpoint {
                latest_checkpoint = Some(Arc::clone(ckpt));
                self.checkpoint_reuses = self.checkpoint_reuses.saturating_add(1);
            }
            self.reused_page_hits = self.reused_page_hits.saturating_add(1);
            let node_digest = node.adapter_identity.digest();
            let node_key = RadixNodeKey::new(node.prefix_hash, node_digest, node.scope.clone());
            self.nodes.insert(node_key, node);
        }
        Ok(RadixPrefixLease {
            total_blocks,
            reused_blocks: total_blocks,
            newly_allocated_blocks: 0,
            gqa_pages,
            kda_checkpoint: latest_checkpoint,
        })
    }

    /// Restores KDA and MLA states from a [`super::io::RollingPrefixRing`] without re-allocating or re-evaluating tokens (`L103.I.1`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if reading or parsing the ring fails.
    pub fn restore_from_rolling_ring(
        &mut self,
        ring: &super::io::RollingPrefixRing,
        state: &mut flm_engine::SessionState,
    ) -> Result<Option<usize>> {
        let Some(checkpoint) = ring.open_latest_valid()? else {
            return Ok(None);
        };
        let committed_seq_len = checkpoint.committed_seq_len;
        checkpoint.restore_into_session_state(state);
        Ok(Some(committed_seq_len))
    }
}

#[cfg(test)]
mod tests;
