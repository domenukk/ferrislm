//! Lock-Free Read-Sharded Radix Prefix Tree (`Track L152.D.1`, `Track L174.C.2`).
//!
//! Provides [`ShardedRadixKvCache`], which partitions prefix cache storage across
//! $N$ independent read-write sharded buckets (`DEFAULT_SHARD_COUNT = 16`), eliminating
//! coarse mutex contention across concurrent parallel serving sessions while enforcing
//! tenant/adapter domain separation and parent-chained block digests (`L174.C.2`).

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use flm_agent::TokenCount;
use flm_common::Result;
use serde::{Deserialize, Serialize};

use crate::{
    config::{FNV_OFFSET_BASIS_64, FNV_PRIME_64},
    prefix_cache::{
        AdapterSetDigest, PrefixMatchDecision,
        radix::{PageDigest, RADIX_BLOCK_TOKENS},
    },
    types::PrincipalScope,
};

/// Default number of cache shards (16).
pub const DEFAULT_SHARD_COUNT: usize = 16;

const DEFAULT_MAX_BLOCKS_PER_SHARD: usize = 4096;
const SCOPE_TAG_LOOPBACK: u8 = 0x01;
const SCOPE_TAG_API_KEY: u8 = 0x02;
const SCOPE_TAG_TENANT: u8 = 0x03;
const SPLITMIX_GAMMA_A: u64 = 0xbf58_476d_1ce4_e5b9;
const SPLITMIX_GAMMA_B: u64 = 0x94d0_49bb_1331_11eb;
const SPLITMIX_SHIFT_A: u32 = 30;
const SPLITMIX_SHIFT_B: u32 = 27;
const SPLITMIX_SHIFT_C: u32 = 31;

fn mix_bytes_fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME_64);
    }
    h
}

fn mix_scope_fnv(mut h: u64, scope: &PrincipalScope) -> u64 {
    match scope {
        PrincipalScope::Loopback => mix_bytes_fnv(h, &[SCOPE_TAG_LOOPBACK]),
        PrincipalScope::ApiKey(key) => {
            h = mix_bytes_fnv(h, &[SCOPE_TAG_API_KEY]);
            let len_u64 = match u64::try_from(key.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u64::MAX,
            };
            h = mix_bytes_fnv(h, &len_u64.to_le_bytes());
            mix_bytes_fnv(h, key.as_bytes())
        }
        PrincipalScope::Tenant(tenant) => {
            h = mix_bytes_fnv(h, &[SCOPE_TAG_TENANT]);
            let len_u64 = match u64::try_from(tenant.len()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => u64::MAX,
            };
            h = mix_bytes_fnv(h, &len_u64.to_le_bytes());
            mix_bytes_fnv(h, tenant.as_bytes())
        }
    }
}

const fn avalanche_nonzero_u64(mut z: u64) -> u64 {
    z = (z ^ (z >> SPLITMIX_SHIFT_A)).wrapping_mul(SPLITMIX_GAMMA_A);
    z = (z ^ (z >> SPLITMIX_SHIFT_B)).wrapping_mul(SPLITMIX_GAMMA_B);
    let out = z ^ (z >> SPLITMIX_SHIFT_C);
    if out == 0 { 1 } else { out }
}

impl PageDigest {
    /// Compute a chained, tenant- and adapter-scoped 64-bit page digest (`L174.C.2`).
    ///
    /// Incorporates `parent_digest` (`0` for block `0`), `scope`, `adapter_digest`, `block_idx`,
    /// and all `RADIX_BLOCK_TOKENS` token IDs with domain separation and `SplitMix64` finalization.
    #[must_use]
    pub fn from_chained_block(
        parent_digest: u64,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        block_idx: usize,
        tokens: &[u32; RADIX_BLOCK_TOKENS],
    ) -> Self {
        let mut h = FNV_OFFSET_BASIS_64;
        h = mix_bytes_fnv(h, &parent_digest.to_le_bytes());
        h = mix_scope_fnv(h, scope);
        h = mix_bytes_fnv(h, adapter_digest.as_ref());
        let idx_u64 = match u64::try_from(block_idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u64::MAX,
        };
        h = mix_bytes_fnv(h, &idx_u64.to_le_bytes());
        for &tok in tokens {
            h = mix_bytes_fnv(h, &tok.to_le_bytes());
        }
        Self(avalanche_nonzero_u64(h))
    }
}

/// Configuration for [`ShardedRadixKvCache`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardedRadixConfig {
    /// Number of independent shards.
    pub num_shards: usize,
    /// Maximum blocks per shard before eviction.
    pub max_blocks_per_shard: usize,
}

impl Default for ShardedRadixConfig {
    fn default() -> Self {
        Self {
            num_shards: DEFAULT_SHARD_COUNT,
            max_blocks_per_shard: DEFAULT_MAX_BLOCKS_PER_SHARD,
        }
    }
}

/// Telemetry metrics for sharded prefix cache operations.
#[derive(Debug, Default)]
pub struct RadixShardMetrics {
    /// Total read lookups attempted across all shards.
    pub read_lookups_total: AtomicU64,
    /// Total write insertions performed across all shards.
    pub write_inserts_total: AtomicU64,
    /// Total read hits.
    pub read_hits_total: AtomicU64,
    /// Contention delays recorded in Gate R simulation.
    pub contention_delay_ns: AtomicU64,
}

/// An atomic reference-counted descriptor for a cached KV page block (`L152.D.1`, `L174.C.2`).
#[derive(Debug)]
pub struct AtomicKvPageDescriptor {
    /// Unique 64-bit page digest.
    pub digest: PageDigest,
    /// Chained 64-bit digest of the preceding block (`0` for block `0` or unchained descriptors).
    pub parent_digest: u64,
    /// Number of active reading sessions referencing this page block.
    pub active_readers: AtomicUsize,
    /// Sequence token offset of this block in the session.
    pub token_offset: usize,
    /// Token IDs stored in this block.
    pub tokens: [u32; RADIX_BLOCK_TOKENS],
    scope_binding: Option<(PrincipalScope, AdapterSetDigest)>,
}

impl AtomicKvPageDescriptor {
    /// Construct a new unchained [`AtomicKvPageDescriptor`].
    #[must_use]
    pub fn new(token_offset: usize, tokens: [u32; RADIX_BLOCK_TOKENS]) -> Self {
        let block_idx = match token_offset.checked_div(RADIX_BLOCK_TOKENS).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let digest = PageDigest::from_block(block_idx, &tokens);
        Self {
            digest,
            parent_digest: 0,
            active_readers: AtomicUsize::new(1),
            token_offset,
            tokens,
            scope_binding: None,
        }
    }

    /// Construct a new tenant- and adapter-scoped parent-chained [`AtomicKvPageDescriptor`] (`L174.C.2`).
    #[must_use]
    pub fn new_chained(
        parent_digest: u64,
        scope: PrincipalScope,
        adapter_digest: AdapterSetDigest,
        token_offset: usize,
        tokens: [u32; RADIX_BLOCK_TOKENS],
    ) -> Self {
        let block_idx = match token_offset.checked_div(RADIX_BLOCK_TOKENS).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let digest = PageDigest::from_chained_block(
            parent_digest,
            &scope,
            adapter_digest,
            block_idx,
            &tokens,
        );
        Self {
            digest,
            parent_digest,
            active_readers: AtomicUsize::new(1),
            token_offset,
            tokens,
            scope_binding: Some((scope, adapter_digest)),
        }
    }

    fn matches_scope(&self, scope: &PrincipalScope, adapter_digest: AdapterSetDigest) -> bool {
        self.scope_binding
            .as_ref()
            .is_some_and(|(s, a)| s == scope && *a == adapter_digest)
    }

    /// Increment reader reference count atomically.
    pub fn retain(&self) -> usize {
        self.active_readers.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Decrement reader reference count atomically.
    pub fn release(&self) -> usize {
        self.active_readers
            .fetch_sub(1, Ordering::SeqCst)
            .saturating_sub(1)
    }

    /// Current active reader reference count.
    #[must_use]
    pub fn ref_count(&self) -> usize {
        self.active_readers.load(Ordering::SeqCst)
    }
}

type ShardBlockKey = (PageDigest, AdapterSetDigest);

/// A single read-write partitioned shard.
#[derive(Debug, Default)]
struct ShardEntry {
    blocks: HashMap<ShardBlockKey, Arc<AtomicKvPageDescriptor>>,
}

impl ShardEntry {
    fn evict_one_if_full(&mut self, max_blocks: usize) {
        if self.blocks.len() < max_blocks {
            return;
        }
        let evict_key = self
            .blocks
            .iter()
            .find(|(_, b)| b.ref_count() <= 1)
            .map(|(&k, _)| k)
            .or_else(|| {
                self.blocks
                    .keys()
                    .min_by_key(|(d, a)| (d.0, *a.raw()))
                    .copied()
            });
        if let Some(key) = evict_key {
            let evicted = self.blocks.remove(&key);
            drop(evicted);
        }
    }
}

/// Lock-free read-sharded radix prefix cache (`L152.D.1`, `L174.C.2`).
#[derive(Debug)]
pub struct ShardedRadixKvCache {
    config: ShardedRadixConfig,
    shards: Vec<RwLock<ShardEntry>>,
    metrics: Arc<RadixShardMetrics>,
}

impl ShardedRadixKvCache {
    /// Construct a new [`ShardedRadixKvCache`] with the specified configuration.
    #[must_use]
    pub fn new(config: ShardedRadixConfig) -> Self {
        let num_shards = config.num_shards.max(1);
        let mut shards = Vec::with_capacity(num_shards);
        for _ in 0..num_shards {
            shards.push(RwLock::new(ShardEntry::default()));
        }
        Self {
            config,
            shards,
            metrics: Arc::new(RadixShardMetrics::default()),
        }
    }

    /// Configuration for this sharded cache.
    #[must_use]
    pub const fn config(&self) -> &ShardedRadixConfig {
        &self.config
    }

    /// Number of shards configured.
    #[must_use]
    pub const fn num_shards(&self) -> usize {
        self.shards.len()
    }

    fn shard_modulo(&self, hash: u64) -> usize {
        let shard_count = match u64::try_from(self.shards.len()) {
            Ok(n) if n > 0 => n,
            _ => 1,
        };
        match usize::try_from(hash % shard_count) {
            Ok(idx) => idx,
            Err(err) => {
                tracing::warn!(error = %err, "shard hash modulo exceeded usize capacity");
                0
            }
        }
    }

    /// Determine shard index from session id string (legacy unchained API).
    #[must_use]
    pub fn shard_index_for_session(&self, session_id: &str) -> usize {
        let h = mix_bytes_fnv(FNV_OFFSET_BASIS_64, session_id.as_bytes());
        self.shard_modulo(h)
    }

    /// Determine shard index deterministically from `(scope, adapter_digest, first_block_tokens)` (`L174.C.2`).
    #[must_use]
    pub fn shard_index_for_scoped_prefix(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        first_block_tokens: &[u32; RADIX_BLOCK_TOKENS],
    ) -> usize {
        let root_digest =
            PageDigest::from_chained_block(0, scope, adapter_digest, 0, first_block_tokens);
        self.shard_modulo(root_digest.0)
    }

    fn record_lookup_and_gate_r(&self) {
        self.metrics
            .read_lookups_total
            .fetch_add(1, Ordering::Relaxed);
    }

    fn finalize_matched_decision(&self, matched_tokens: usize) -> PrefixMatchDecision {
        if matched_tokens == 0 {
            return PrefixMatchDecision::Miss;
        }
        self.metrics.read_hits_total.fetch_add(1, Ordering::Relaxed);
        let bounded_reused = match u32::try_from(matched_tokens) {
            Ok(count) => count,
            Err(err) => {
                tracing::warn!(error = %err, "reused token count exceeded u32 capacity");
                0
            }
        };
        PrefixMatchDecision::Extension {
            reused: TokenCount::new(bounded_reused),
        }
    }

    /// Look up prefix match concurrently with shared read lock (`L152.D.1`).
    ///
    /// # Errors
    /// Returns error if lock acquisition fails.
    pub fn lookup_match(
        &self,
        session_id: &str,
        prompt_tokens: &[u32],
    ) -> Result<PrefixMatchDecision> {
        self.record_lookup_and_gate_r();
        let shard_idx = self.shard_index_for_session(session_id);
        let Some(shard) = self.shards.get(shard_idx) else {
            return Ok(PrefixMatchDecision::Miss);
        };
        let guard = match shard.read() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        if prompt_tokens.is_empty() || guard.blocks.is_empty() {
            return Ok(PrefixMatchDecision::Miss);
        }
        let mut matched_tokens = 0usize;
        for (block_idx, chunk) in prompt_tokens.chunks(RADIX_BLOCK_TOKENS).enumerate() {
            let block_offset = block_idx.saturating_mul(RADIX_BLOCK_TOKENS);
            let matched_desc = match <&[u32; RADIX_BLOCK_TOKENS]>::try_from(chunk) {
                Ok(fixed) => {
                    let digest = PageDigest::from_block(block_idx, fixed);
                    guard
                        .blocks
                        .get(&(digest, AdapterSetDigest::EMPTY))
                        .filter(|d| d.scope_binding.is_none())
                }
                Err(conv_err) => {
                    tracing::trace!(error = %conv_err, "partial radix block lookup");
                    guard
                        .blocks
                        .values()
                        .filter(|d| d.scope_binding.is_none() && d.token_offset == block_offset)
                        .find(|d| d.tokens.starts_with(chunk))
                }
            };
            let Some(desc) = matched_desc else {
                break;
            };
            let prefix_match = chunk
                .iter()
                .zip(desc.tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            matched_tokens = matched_tokens.saturating_add(prefix_match);
            if prefix_match < chunk.len() || chunk.len() < RADIX_BLOCK_TOKENS {
                break;
            }
        }
        drop(guard);
        Ok(self.finalize_matched_decision(matched_tokens))
    }

    fn lookup_short_scoped_prefix(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        prompt_tokens: &[u32],
    ) -> PrefixMatchDecision {
        for shard in &self.shards {
            let hit = {
                let guard = match shard.read() {
                    Ok(g) => g,
                    Err(poison) => poison.into_inner(),
                };
                guard.blocks.values().any(|d| {
                    d.token_offset == 0
                        && d.parent_digest == 0
                        && d.matches_scope(scope, adapter_digest)
                        && d.tokens.starts_with(prompt_tokens)
                })
            };
            if hit {
                return self.finalize_matched_decision(prompt_tokens.len());
            }
        }
        PrefixMatchDecision::Miss
    }

    /// Look up a tenant- and adapter-scoped parent-chained prefix match (`L174.C.2`).
    ///
    /// # Errors
    /// Returns error if shard lookup fails.
    pub fn lookup_match_scoped(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        prompt_tokens: &[u32],
    ) -> Result<PrefixMatchDecision> {
        self.record_lookup_and_gate_r();
        if prompt_tokens.is_empty() {
            return Ok(PrefixMatchDecision::Miss);
        }
        let Some(first_slice) = prompt_tokens.get(..RADIX_BLOCK_TOKENS) else {
            return Ok(self.lookup_short_scoped_prefix(scope, adapter_digest, prompt_tokens));
        };
        let Ok(first_block) = <&[u32; RADIX_BLOCK_TOKENS]>::try_from(first_slice) else {
            return Ok(PrefixMatchDecision::Miss);
        };
        let shard_idx = self.shard_index_for_scoped_prefix(scope, adapter_digest, first_block);
        let Some(shard) = self.shards.get(shard_idx) else {
            return Ok(PrefixMatchDecision::Miss);
        };
        let guard = match shard.read() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        if guard.blocks.is_empty() {
            return Ok(PrefixMatchDecision::Miss);
        }
        let mut matched_tokens = 0usize;
        let mut parent_digest = 0_u64;
        for (block_idx, chunk) in prompt_tokens.chunks(RADIX_BLOCK_TOKENS).enumerate() {
            let block_offset = block_idx.saturating_mul(RADIX_BLOCK_TOKENS);
            match <&[u32; RADIX_BLOCK_TOKENS]>::try_from(chunk) {
                Ok(fixed) => {
                    let digest = PageDigest::from_chained_block(
                        parent_digest,
                        scope,
                        adapter_digest,
                        block_idx,
                        fixed,
                    );
                    let Some(desc) = guard.blocks.get(&(digest, adapter_digest)).filter(|d| {
                        d.token_offset == block_offset
                            && d.parent_digest == parent_digest
                            && d.matches_scope(scope, adapter_digest)
                            && &d.tokens == fixed
                    }) else {
                        break;
                    };
                    matched_tokens = matched_tokens.saturating_add(desc.tokens.len());
                    parent_digest = digest.0;
                }
                Err(conv_err) => {
                    tracing::trace!(error = %conv_err, "partial scoped radix block lookup");
                    if guard.blocks.values().any(|d| {
                        d.token_offset == block_offset
                            && d.parent_digest == parent_digest
                            && d.matches_scope(scope, adapter_digest)
                            && d.tokens.starts_with(chunk)
                    }) {
                        matched_tokens = matched_tokens.saturating_add(chunk.len());
                    }
                    break;
                }
            }
        }
        drop(guard);
        Ok(self.finalize_matched_decision(matched_tokens))
    }

    /// Retain active reader references on all matched prefix blocks for a forked session (`L152.D.1`).
    #[must_use]
    pub fn retain_prefix_blocks(&self, session_id: &str, prompt_tokens: &[u32]) -> usize {
        let shard_idx = self.shard_index_for_session(session_id);
        let Some(shard) = self.shards.get(shard_idx) else {
            return 0;
        };
        let guard = match shard.read() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        let mut retained = 0usize;
        for (block_idx, fixed) in prompt_tokens
            .as_chunks::<RADIX_BLOCK_TOKENS>()
            .0
            .iter()
            .enumerate()
        {
            let digest = PageDigest::from_block(block_idx, fixed);
            if let Some(desc) = guard
                .blocks
                .get(&(digest, AdapterSetDigest::EMPTY))
                .filter(|d| d.scope_binding.is_none())
            {
                if desc.retain() > 0 {
                    retained = retained.saturating_add(1);
                }
            } else {
                break;
            }
        }
        retained
    }

    /// Retain active reader references on all matched scoped parent-chained prefix blocks (`L174.C.2`).
    #[must_use]
    pub fn retain_prefix_blocks_scoped(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        prompt_tokens: &[u32],
    ) -> usize {
        let Some(first_slice) = prompt_tokens.get(..RADIX_BLOCK_TOKENS) else {
            return 0;
        };
        let Ok(first_block) = <&[u32; RADIX_BLOCK_TOKENS]>::try_from(first_slice) else {
            return 0;
        };
        let shard_idx = self.shard_index_for_scoped_prefix(scope, adapter_digest, first_block);
        let Some(shard) = self.shards.get(shard_idx) else {
            return 0;
        };
        let guard = match shard.read() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        let mut retained = 0usize;
        let mut parent_digest = 0_u64;
        for (block_idx, fixed) in prompt_tokens
            .as_chunks::<RADIX_BLOCK_TOKENS>()
            .0
            .iter()
            .enumerate()
        {
            let block_offset = block_idx.saturating_mul(RADIX_BLOCK_TOKENS);
            let digest = PageDigest::from_chained_block(
                parent_digest,
                scope,
                adapter_digest,
                block_idx,
                fixed,
            );
            let Some(desc) = guard.blocks.get(&(digest, adapter_digest)).filter(|d| {
                d.token_offset == block_offset
                    && d.parent_digest == parent_digest
                    && d.matches_scope(scope, adapter_digest)
                    && &d.tokens == fixed
            }) else {
                break;
            };
            if desc.retain() > 0 {
                retained = retained.saturating_add(1);
            }
            parent_digest = digest.0;
        }
        drop(guard);
        retained
    }

    /// Insert or update an unchained page block in the shard without overwriting active reader refcounts (`L152.D.1`, `L174.C.2`).
    ///
    /// # Errors
    /// Returns error if shard index is out of bounds.
    pub fn insert_block(
        &self,
        session_id: &str,
        token_offset: usize,
        tokens: [u32; RADIX_BLOCK_TOKENS],
    ) -> Result<PageDigest> {
        self.metrics
            .write_inserts_total
            .fetch_add(1, Ordering::Relaxed);
        let shard_idx = self.shard_index_for_session(session_id);
        let Some(shard) = self.shards.get(shard_idx) else {
            return Err(flm_common::Error::InvalidArgument(format!(
                "shard {shard_idx} out of bounds"
            )));
        };

        let block_idx = match token_offset.checked_div(RADIX_BLOCK_TOKENS).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let digest = PageDigest::from_block(block_idx, &tokens);
        let max_blocks = self.config.max_blocks_per_shard.max(1);

        let mut guard = match shard.write() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        let key = (digest, AdapterSetDigest::EMPTY);
        if let Some(existing) = guard.blocks.get(&key)
            && existing.scope_binding.is_none()
            && existing.token_offset == token_offset
            && existing.tokens == tokens
        {
            return Ok(digest);
        }
        if !guard.blocks.contains_key(&key) {
            guard.evict_one_if_full(max_blocks);
        }
        let desc = Arc::new(AtomicKvPageDescriptor::new(token_offset, tokens));
        let replaced = guard.blocks.insert(key, desc);
        drop(replaced);
        drop(guard);

        Ok(digest)
    }

    /// Insert a single tenant- and adapter-scoped parent-chained block without overwriting active reader refcounts (`L174.C.2`).
    ///
    /// # Errors
    /// Returns error if shard index is out of bounds.
    pub fn insert_block_scoped(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        first_block_tokens: &[u32; RADIX_BLOCK_TOKENS],
        parent_digest: u64,
        token_offset: usize,
        tokens: [u32; RADIX_BLOCK_TOKENS],
    ) -> Result<PageDigest> {
        self.metrics
            .write_inserts_total
            .fetch_add(1, Ordering::Relaxed);
        let shard_idx =
            self.shard_index_for_scoped_prefix(scope, adapter_digest, first_block_tokens);
        let Some(shard) = self.shards.get(shard_idx) else {
            return Err(flm_common::Error::InvalidArgument(format!(
                "shard {shard_idx} out of bounds"
            )));
        };
        let block_idx = match token_offset.checked_div(RADIX_BLOCK_TOKENS).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let digest = PageDigest::from_chained_block(
            parent_digest,
            scope,
            adapter_digest,
            block_idx,
            &tokens,
        );
        let max_blocks = self.config.max_blocks_per_shard.max(1);

        let mut guard = match shard.write() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        let key = (digest, adapter_digest);
        if let Some(existing) = guard.blocks.get(&key)
            && existing.token_offset == token_offset
            && existing.parent_digest == parent_digest
            && existing.matches_scope(scope, adapter_digest)
            && existing.tokens == tokens
        {
            return Ok(digest);
        }
        if !guard.blocks.contains_key(&key) {
            guard.evict_one_if_full(max_blocks);
        }
        let desc = Arc::new(AtomicKvPageDescriptor::new_chained(
            parent_digest,
            scope.clone(),
            adapter_digest,
            token_offset,
            tokens,
        ));
        let replaced = guard.blocks.insert(key, desc);
        drop(replaced);
        drop(guard);

        Ok(digest)
    }

    /// Incrementally insert newly completed `RADIX_BLOCK_TOKENS` blocks from `start_block_idx` onward in $O(\Delta)$ (`L174.C.2`).
    ///
    /// Returns `(total_complete_blocks, last_chained_digest)`.
    ///
    /// # Errors
    /// Returns error if shard index is out of bounds.
    pub fn insert_chained_blocks_from(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        tokens: &[u32],
        start_block_idx: usize,
        initial_parent_digest: u64,
    ) -> Result<(usize, u64)> {
        let total_blocks = match tokens.len().checked_div(RADIX_BLOCK_TOKENS).as_ref() {
            Some(&val) => val,
            None => 0,
        };
        if total_blocks == 0 || start_block_idx >= total_blocks {
            return Ok((total_blocks, initial_parent_digest));
        }
        let Some(first_slice) = tokens.get(..RADIX_BLOCK_TOKENS) else {
            return Ok((0, 0));
        };
        let Ok(first_block) = <&[u32; RADIX_BLOCK_TOKENS]>::try_from(first_slice) else {
            return Ok((0, 0));
        };
        let shard_idx = self.shard_index_for_scoped_prefix(scope, adapter_digest, first_block);
        let Some(shard) = self.shards.get(shard_idx) else {
            return Err(flm_common::Error::InvalidArgument(format!(
                "shard {shard_idx} out of bounds"
            )));
        };
        let delta_blocks =
            match u64::try_from(total_blocks.saturating_sub(start_block_idx)).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
        self.metrics
            .write_inserts_total
            .fetch_add(delta_blocks, Ordering::Relaxed);

        let max_blocks = self.config.max_blocks_per_shard.max(1);
        let mut guard = match shard.write() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        let mut parent_digest = initial_parent_digest;
        for block_idx in start_block_idx..total_blocks {
            let offset = block_idx.saturating_mul(RADIX_BLOCK_TOKENS);
            let Some(end) = offset.checked_add(RADIX_BLOCK_TOKENS) else {
                break;
            };
            let Some(chunk) = tokens.get(offset..end) else {
                break;
            };
            let Ok(fixed) = <&[u32; RADIX_BLOCK_TOKENS]>::try_from(chunk) else {
                break;
            };
            let block_tokens = *fixed;
            let digest = PageDigest::from_chained_block(
                parent_digest,
                scope,
                adapter_digest,
                block_idx,
                &block_tokens,
            );
            let key = (digest, adapter_digest);
            let already_valid = guard.blocks.get(&key).is_some_and(|existing| {
                existing.token_offset == offset
                    && existing.parent_digest == parent_digest
                    && existing.matches_scope(scope, adapter_digest)
                    && existing.tokens == block_tokens
            });
            if !already_valid {
                if !guard.blocks.contains_key(&key) {
                    guard.evict_one_if_full(max_blocks);
                }
                let desc = Arc::new(AtomicKvPageDescriptor::new_chained(
                    parent_digest,
                    scope.clone(),
                    adapter_digest,
                    offset,
                    block_tokens,
                ));
                let replaced = guard.blocks.insert(key, desc);
                drop(replaced);
            }
            parent_digest = digest.0;
        }
        drop(guard);
        Ok((total_blocks, parent_digest))
    }

    /// Check in $O(1)$ whether a specific chained block digest is still resident in its target shard (`L174.C.2`).
    #[must_use]
    pub fn has_chained_block_scoped(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        first_block_tokens: &[u32; RADIX_BLOCK_TOKENS],
        digest: u64,
        token_offset: usize,
    ) -> bool {
        let shard_idx =
            self.shard_index_for_scoped_prefix(scope, adapter_digest, first_block_tokens);
        let Some(shard) = self.shards.get(shard_idx) else {
            return false;
        };
        let guard = match shard.read() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        guard
            .blocks
            .get(&(PageDigest(digest), adapter_digest))
            .is_some_and(|desc| {
                desc.token_offset == token_offset && desc.matches_scope(scope, adapter_digest)
            })
    }

    /// Query the `active_readers` reference count of `target_block_idx` along a scoped parent-chained prefix (`L174.C.2`).
    #[must_use]
    pub fn block_ref_count_scoped(
        &self,
        scope: &PrincipalScope,
        adapter_digest: AdapterSetDigest,
        prompt_tokens: &[u32],
        target_block_idx: usize,
    ) -> Option<usize> {
        let first_slice = prompt_tokens.get(..RADIX_BLOCK_TOKENS)?;
        let Ok(first_block) = <&[u32; RADIX_BLOCK_TOKENS]>::try_from(first_slice) else {
            return None;
        };
        let shard_idx = self.shard_index_for_scoped_prefix(scope, adapter_digest, first_block);
        let shard = self.shards.get(shard_idx)?;
        let guard = match shard.read() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        let mut parent_digest = 0_u64;
        let mut found_refs = None;
        for (block_idx, fixed) in prompt_tokens
            .as_chunks::<RADIX_BLOCK_TOKENS>()
            .0
            .iter()
            .enumerate()
        {
            let block_offset = block_idx.saturating_mul(RADIX_BLOCK_TOKENS);
            let digest = PageDigest::from_chained_block(
                parent_digest,
                scope,
                adapter_digest,
                block_idx,
                fixed,
            );
            let Some(desc) = guard.blocks.get(&(digest, adapter_digest)).filter(|d| {
                d.token_offset == block_offset
                    && d.parent_digest == parent_digest
                    && d.matches_scope(scope, adapter_digest)
                    && &d.tokens == fixed
            }) else {
                break;
            };
            if block_idx == target_block_idx {
                found_refs = Some(desc.ref_count());
                break;
            }
            parent_digest = digest.0;
        }
        drop(guard);
        found_refs
    }

    /// Total blocks stored across all shards.
    #[must_use]
    pub fn total_blocks(&self) -> usize {
        let mut total = 0;
        for shard in &self.shards {
            let guard = match shard.read() {
                Ok(g) => g,
                Err(poison) => poison.into_inner(),
            };
            total += guard.blocks.len();
        }
        total
    }

    /// Access live telemetry metrics.
    #[must_use]
    pub fn metrics(&self) -> Arc<RadixShardMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Clear all shards.
    pub fn clear(&self) {
        for shard in &self.shards {
            let mut guard = match shard.write() {
                Ok(g) => g,
                Err(poison) => poison.into_inner(),
            };
            guard.blocks.clear();
        }
    }
}
