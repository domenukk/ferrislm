//! Copy-on-Write 16-token KV page blocks, KDA recurrent checkpoints, and host-RAM / disk/OPFS
//! `KvSnapshotStore` persistence for evicted [`HybridPrefixNode`] chains.

#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use super::{RADIX_BLOCK_TOKENS, sha256_digest};
use crate::{
    error::{Result, RuntimeError},
    prefix_cache::{AdapterIdentity, PrefixHash},
};

/// Zero-allocation 64-bit content digest of a 16-token KV page block (`L83.B.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PageDigest(pub u64);

impl PageDigest {
    /// Compute a deterministic 64-bit digest from `(block_index, tokens)` in $O(1)$ registers (`0` heap allocations).
    #[must_use]
    pub fn from_block(block_index: usize, tokens: &[u32; RADIX_BLOCK_TOKENS]) -> Self {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (block_index as u64);
        for &t in tokens {
            h ^= u64::from(t);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        Self(h)
    }

    /// Mix a floating-point mutation delta into this page digest (`L83.B.6`).
    #[must_use]
    pub const fn mix_f32(self, delta: f32) -> Self {
        let mut h = self.0 ^ (delta.to_bits() as u64);
        h = h.wrapping_mul(0x0100_0000_01b3);
        Self(h)
    }
}

/// Reference-counted 16-token GQA/MLA KV cache page block (`Arc<KvPageBlock>`, `L49.1`, `L83.B.6`).
///
/// Uses zero-allocation `PageDigest` + optional `Arc<[f32]>` (`MlaKvPage`) handles instead of
/// allocating synthetic `Vec<f32>` float buffers (`L83.B.6`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvPageBlock {
    /// Unique monotonic page allocation identifier.
    pub page_id: u64,
    /// Block index (`0 = tokens 0..16`, `1 = tokens 16..32`, etc.).
    pub block_index: usize,
    /// Exact 16 token IDs covered by this KV block.
    pub tokens: [u32; RADIX_BLOCK_TOKENS],
    /// Zero-allocation 64-bit digest of this 16-token page block (`L83.B.6`).
    #[serde(default)]
    pub page_digest: PageDigest,
    /// Optional shared `Arc<[f32]>` (`MlaKvPage`) handle (`L83.B.6`).
    #[serde(skip)]
    pub mla_page: Option<Arc<[f32]>>,
    /// Key cache storage (empty unless explicitly populated; `0` synthetic float allocations).
    pub k_cache: Vec<f32>,
    /// Value cache storage (empty unless explicitly populated; `0` synthetic float allocations).
    pub v_cache: Vec<f32>,
}

impl KvPageBlock {
    /// Allocate a new 16-token KV page block with zero synthetic `Vec<f32>` heap allocations (`L83.B.6`).
    #[must_use]
    pub fn new(page_id: u64, block_index: usize, tokens: [u32; RADIX_BLOCK_TOKENS]) -> Self {
        Self {
            page_id,
            block_index,
            tokens,
            page_digest: PageDigest::from_block(block_index, &tokens),
            mla_page: None,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
        }
    }

    /// Attach a shared `Arc<[f32]>` (`MlaKvPage`) handle to this page block (`L83.B.6`).
    #[must_use]
    pub fn with_mla_page(mut self, page: Arc<[f32]>) -> Self {
        self.mla_page = Some(page);
        self
    }

    /// Total heap-allocated `f32` capacity inside `k_cache` and `v_cache` (invariant: `0` for metadata blocks, `L83.B.6`).
    #[must_use]
    pub const fn synthetic_float_allocations(&self) -> usize {
        self.k_cache
            .capacity()
            .saturating_add(self.v_cache.capacity())
    }

    /// Mutate a shared [`Arc<KvPageBlock>`] using Copy-on-Write semantics.
    ///
    /// Returns `true` if a new physical page had to be allocated because `Arc::strong_count > 1`.
    pub fn mutate_cow(page: &mut Arc<Self>, new_page_id: u64, delta: f32) -> bool {
        let was_shared = Arc::strong_count(page) > 1;
        let inner = Arc::make_mut(page);
        if was_shared {
            inner.page_id = new_page_id;
        }
        inner.page_digest = inner.page_digest.mix_f32(delta);
        for val in &mut inner.k_cache {
            *val += delta;
        }
        for val in &mut inner.v_cache {
            *val += delta;
        }
        was_shared
    }
}

/// Checkpointed KDA linear-attention recurrent state at a 16-token block boundary (`Arc<RecurrentStateCheckpoint>`, `L49.1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecurrentStateCheckpoint {
    /// Monotonic checkpoint identifier.
    pub checkpoint_id: u64,
    /// Token offset (`(block_index + 1) * 16`) where this recurrent state was captured.
    pub token_offset: usize,
    /// Short depthwise causal `conv1d` state buffer (`conv_state`).
    pub conv_state: Vec<f32>,
    /// KDA recurrent matrix state buffer (`s_state`).
    pub s_state: Vec<f32>,
}

impl RecurrentStateCheckpoint {
    /// Create a new KDA recurrent state checkpoint holding `conv_state` and `s_state`.
    #[must_use]
    pub const fn new(
        checkpoint_id: u64,
        token_offset: usize,
        conv_state: Vec<f32>,
        s_state: Vec<f32>,
    ) -> Self {
        Self {
            checkpoint_id,
            token_offset,
            conv_state,
            s_state,
        }
    }
}

/// A single node in [`super::RadixKvCache`] at a 16-token block boundary (`docs/design/web_engine.md` §10.1, `L49.1`).
///
/// Pairs Copy-on-Write GQA KV page blocks (`Arc<KvPageBlock>`) with KDA recurrent state checkpoints
/// (`Arc<RecurrentStateCheckpoint>`).
#[derive(Debug, Clone)]
pub struct HybridPrefixNode {
    /// The 16 token IDs at this block boundary.
    pub block_tokens: [u32; RADIX_BLOCK_TOKENS],
    /// Rolling 64-bit prefix hash covering the active adapter identity and all tokens from the root up to and including this block.
    pub prefix_hash: PrefixHash,
    /// Active adapter identity under which this node's KV states were computed (`docs/design/training_and_quant.md` §4.11).
    pub adapter_identity: AdapterIdentity,
    /// Principal security scope under which this node's KV states were computed.
    pub scope: crate::types::PrincipalScope,
    /// Reference-counted GQA KV page block for this 16-token span.
    pub gqa_page: Arc<KvPageBlock>,
    /// Cumulative chain of reference-counted GQA KV page blocks from root through this node.
    pub gqa_pages: Vec<Arc<KvPageBlock>>,
    /// Checkpointed KDA recurrent state (`conv_state` + `s_state`) at this boundary.
    pub kda_checkpoint: Option<Arc<RecurrentStateCheckpoint>>,
    /// Monotonic LRU access tick for tiered eviction.
    pub last_access_tick: u64,
}

/// Lease returned when resolving or inserting a token sequence in [`super::RadixKvCache`].
#[derive(Debug, Clone)]
pub struct RadixPrefixLease {
    /// Total number of 16-token blocks resolved.
    pub total_blocks: usize,
    /// Number of 16-token blocks reused from existing radix nodes (`0` new allocations).
    pub reused_blocks: usize,
    /// Number of newly allocated 16-token blocks for divergent suffix tokens.
    pub newly_allocated_blocks: usize,
    /// `CoW` reference-counted GQA KV page blocks covering the sequence.
    pub gqa_pages: Vec<Arc<KvPageBlock>>,
    /// Latest KDA recurrent state checkpoint (`conv_state` and `s_state`).
    pub kda_checkpoint: Option<Arc<RecurrentStateCheckpoint>>,
}

impl RadixPrefixLease {
    /// Fraction (`0.0..=1.0`) of blocks reused without allocation.
    #[must_use]
    pub fn prefix_reuse_ratio(&self) -> f64 {
        if self.total_blocks == 0 {
            return 1.0;
        }
        let reused = match u32::try_from(self.reused_blocks) {
            Ok(v) => f64::from(v),
            Err(err) => {
                tracing::warn!("reused_blocks overflowed u32: {err}");
                f64::from(u32::MAX)
            }
        };
        let total = match u32::try_from(self.total_blocks) {
            Ok(v) => f64::from(v),
            Err(err) => {
                tracing::warn!("total_blocks overflowed u32: {err}");
                f64::from(u32::MAX)
            }
        };
        reused / total
    }
}

/// Serializable representation of [`HybridPrefixNode`] for [`KvSnapshotStore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedHybridPrefixNode {
    block_tokens: [u32; RADIX_BLOCK_TOKENS],
    prefix_hash: PrefixHash,
    #[serde(default)]
    adapter_identity: AdapterIdentity,
    #[serde(default)]
    scope: crate::types::PrincipalScope,
    gqa_page: KvPageBlock,
    kda_checkpoint: Option<RecurrentStateCheckpoint>,
    last_access_tick: u64,
}

/// Serialized snapshot payload persisted in [`KvSnapshotStore`].
#[derive(Debug, Clone, Serialize, Deserialize)]
struct PersistedRadixChain {
    model_id: String,
    #[serde(default)]
    adapter_identity: AdapterIdentity,
    prefix_tokens: Vec<u32>,
    nodes: Vec<PersistedHybridPrefixNode>,
}

/// Persistent Host RAM and optional disk/OPFS store for evicted or checkpointed [`HybridPrefixNode`] chains (`L49.1`).
///
/// Keyed by `SHA-256(model_id || adapter_identity || token_prefix)` (`docs/design/web_engine.md` §10.1, `docs/design/training_and_quant.md` §4.11).
#[derive(Debug, Default)]
pub struct KvSnapshotStore {
    memory_snapshots: HashMap<String, Vec<u8>>,
    spill_dir: Option<PathBuf>,
    persisted_count: u64,
    restored_count: u64,
    last_restore_duration: Duration,
}

impl KvSnapshotStore {
    /// Create an in-memory `KvSnapshotStore` (optionally backed by a disk/OPFS directory).
    #[must_use]
    pub fn new(spill_dir: Option<PathBuf>) -> Self {
        Self {
            memory_snapshots: HashMap::new(),
            spill_dir,
            persisted_count: 0,
            restored_count: 0,
            last_restore_duration: Duration::ZERO,
        }
    }

    /// Compute canonical `SHA-256(model_id || adapter_domain_tag || token_prefix)` hex key (`docs/design/training_and_quant.md` §4.11).
    #[must_use]
    pub fn snapshot_key_with_adapter(
        model_id: &str,
        adapter: AdapterIdentity,
        prefix_tokens: &[u32],
    ) -> String {
        const MODEL_DELIMITER: u8 = 0xFF;
        const ADAPTER_DELIMITER: u8 = 0xFE;
        const TOKEN_BYTES: usize = size_of::<u32>();
        let adapter_tag = adapter.domain_tag_bytes();
        let mut raw = Vec::with_capacity(
            model_id.len() + 1 + adapter_tag.len() + 1 + prefix_tokens.len() * TOKEN_BYTES,
        );
        raw.extend_from_slice(model_id.as_bytes());
        raw.push(MODEL_DELIMITER);
        raw.extend_from_slice(&adapter_tag);
        raw.push(ADAPTER_DELIMITER);
        for &tok in prefix_tokens {
            raw.extend_from_slice(&tok.to_le_bytes());
        }
        let digest = sha256_digest(&raw);
        crate::prefix_cache::hex_encode_32(&digest)
    }

    /// Persist a sequence of [`HybridPrefixNode`]s scoped to `adapter` (`docs/design/training_and_quant.md` §4.11).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if serialization or disk write fails.
    pub fn persist_chain_with_adapter(
        &mut self,
        model_id: &str,
        adapter: AdapterIdentity,
        prefix_tokens: &[u32],
        nodes: &[HybridPrefixNode],
    ) -> Result<String> {
        let key = Self::snapshot_key_with_adapter(model_id, adapter, prefix_tokens);
        let persisted_nodes: Vec<PersistedHybridPrefixNode> = nodes
            .iter()
            .map(|n| PersistedHybridPrefixNode {
                block_tokens: n.block_tokens,
                prefix_hash: n.prefix_hash,
                adapter_identity: n.adapter_identity,
                scope: n.scope.clone(),
                gqa_page: (*n.gqa_page).clone(),
                kda_checkpoint: n.kda_checkpoint.as_ref().map(|c| (**c).clone()),
                last_access_tick: n.last_access_tick,
            })
            .collect();
        let payload = PersistedRadixChain {
            model_id: model_id.to_owned(),
            adapter_identity: adapter,
            prefix_tokens: prefix_tokens.to_vec(),
            nodes: persisted_nodes,
        };
        let encoded = serde_json::to_vec(&payload).map_err(|e| {
            RuntimeError::Internal(format!("KvSnapshotStore serialize failed: {e}"))
        })?;

        if let Some(dir) = &self.spill_dir {
            std::fs::create_dir_all(dir).map_err(|e| {
                RuntimeError::Internal(format!("KvSnapshotStore create_dir_all: {e}"))
            })?;
            std::fs::write(Self::snapshot_file_path(dir, &key), &encoded)
                .map_err(|e| RuntimeError::Internal(format!("KvSnapshotStore write: {e}")))?;
        }
        self.memory_snapshots.insert(key.clone(), encoded);
        self.persisted_count = self.persisted_count.saturating_add(1);
        Ok(key)
    }

    /// Load a persisted [`HybridPrefixNode`] chain by `model_id` and `prefix_tokens` (`AdapterIdentity::None`).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if the snapshot does not exist or deserialization fails.
    pub fn load_chain(
        &mut self,
        model_id: &str,
        prefix_tokens: &[u32],
    ) -> Result<Vec<HybridPrefixNode>> {
        self.load_chain_with_adapter(model_id, AdapterIdentity::None, prefix_tokens)
    }

    /// Load a persisted [`HybridPrefixNode`] chain scoped to `adapter` (`docs/design/training_and_quant.md` §4.11).
    ///
    /// # Errors
    /// Returns [`RuntimeError`] if the snapshot does not exist, adapter identity mismatches, or deserialization fails.
    pub fn load_chain_with_adapter(
        &mut self,
        model_id: &str,
        adapter: AdapterIdentity,
        prefix_tokens: &[u32],
    ) -> Result<Vec<HybridPrefixNode>> {
        let t0 = Instant::now();
        let key = Self::snapshot_key_with_adapter(model_id, adapter, prefix_tokens);
        let bytes = if let Some(mem) = self.memory_snapshots.get(&key) {
            mem.clone()
        } else if let Some(dir) = &self.spill_dir {
            let path = Self::snapshot_file_path(dir, &key);
            std::fs::read(path)
                .map_err(|e| RuntimeError::Internal(format!("KvSnapshotStore read failed: {e}")))?
        } else {
            return Err(RuntimeError::Internal(format!(
                "KvSnapshotStore miss for key {key}"
            )));
        };

        let decoded: PersistedRadixChain = serde_json::from_slice(&bytes).map_err(|e| {
            RuntimeError::Internal(format!("KvSnapshotStore deserialize failed: {e}"))
        })?;
        if decoded.adapter_identity != adapter {
            return Err(RuntimeError::Internal(format!(
                "KvSnapshotStore adapter identity mismatch: expected {adapter:?}, got {:?}",
                decoded.adapter_identity
            )));
        }
        let mut cumulative_pages = Vec::with_capacity(decoded.nodes.len());
        let mut out_nodes = Vec::with_capacity(decoded.nodes.len());
        for pn in decoded.nodes {
            let page = Arc::new(pn.gqa_page);
            cumulative_pages.push(Arc::clone(&page));
            out_nodes.push(HybridPrefixNode {
                block_tokens: pn.block_tokens,
                prefix_hash: pn.prefix_hash,
                adapter_identity: pn.adapter_identity,
                scope: pn.scope,
                gqa_page: page,
                gqa_pages: cumulative_pages.clone(),
                kda_checkpoint: pn.kda_checkpoint.map(Arc::new),
                last_access_tick: pn.last_access_tick,
            });
        }
        self.restored_count = self.restored_count.saturating_add(1);
        self.last_restore_duration = t0.elapsed();
        Ok(out_nodes)
    }

    /// Number of snapshots persisted so far.
    #[must_use]
    pub const fn persisted_count(&self) -> u64 {
        self.persisted_count
    }

    /// Number of snapshots restored so far.
    #[must_use]
    pub const fn restored_count(&self) -> u64 {
        self.restored_count
    }

    /// Wall-clock duration of the most recent [`Self::load_chain`] operation.
    #[must_use]
    pub const fn last_restore_duration(&self) -> Duration {
        self.last_restore_duration
    }

    fn snapshot_file_path(dir: &Path, key: &str) -> PathBuf {
        dir.join(format!("{key}.radix.json"))
    }
}
