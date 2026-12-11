//! Pre-layer-0 3-gram PLE row prefetcher and bounded dequantized row LRU for `qwen4exp` / `Strata`.
//!
//! Reuses [`crate::strata::ple::compute_ngram_rows`] as the single source of truth for 64-bit prime-modulo
//! n-gram hashing and EOS predecessor cuts, maintains a bounded 4-way LRU of hot dequantized `f32`
//! PLE head rows (default [`DEFAULT_PLE_PREFETCH_MAX_ROWS`] = `2,048` rows, `~1.25 MiB` at
//! `head_dim = 160`), and warms rows as soon as token IDs enter a shard before layer `0` executes.

use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};

use flm_common::{Error, Result};

use super::{
    config::StrataPleConfig,
    num::{sub, sub_mut},
    ops_hc_ple::PleSessionState,
    ple::{PleTableReader, compute_ngram_rows},
};

/// Default bounded capacity in decoded PLE head rows (`2,048 * 160 * 4 B = 1.25 MiB < 1.5 MiB`).
pub const DEFAULT_PLE_PREFETCH_MAX_ROWS: usize = 2_048;

const LRU_WAYS: usize = 4;
const EMPTY_ROW_TAG: u32 = u32::MAX;
const FIB_HASH_U64: u64 = 0x9E37_79B9_7F4A_7C15;
const FETCH_STRIPE_ROWS: usize = 32;

/// Cumulative telemetry snapshot for a [`PleRowPrefetcher`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlePrefetchStats {
    /// Number of PLE head-row lookups served directly from the hot dequantized `f32` LRU.
    pub cache_hits: u64,
    /// Number of PLE head-row lookups decoded from [`PleTableReader`] on an LRU miss.
    pub cache_misses: u64,
    /// Number of distinct cold PLE head rows warmed ahead of layer execution.
    pub prefetched_rows: u64,
    /// Number of token batches submitted to [`PleRowPrefetcher::prefetch_rows`].
    pub prefetched_batches: u64,
}

#[derive(Debug)]
struct DecodedPleLru {
    num_sets: usize,
    head_dim: usize,
    tags: Vec<u32>,
    stamps: Vec<u64>,
    clock: u64,
    values: Vec<f32>,
}

impl DecodedPleLru {
    fn new(max_rows: usize, head_dim: usize) -> Self {
        let raw_sets = max_rows.div_euclid(LRU_WAYS);
        let num_sets = if raw_sets == 0 || head_dim == 0 {
            0
        } else {
            1usize << raw_sets.ilog2()
        };
        let slots = num_sets.saturating_mul(LRU_WAYS);
        Self {
            num_sets,
            head_dim,
            tags: vec![EMPTY_ROW_TAG; slots],
            stamps: vec![0u64; slots],
            clock: 0,
            values: vec![0.0_f32; slots.saturating_mul(head_dim)],
        }
    }

    #[inline]
    fn set_base(&self, row_id: u32) -> usize {
        let mixed = u64::from(row_id).wrapping_mul(FIB_HASH_U64) >> 16;
        let set_idx = super::num::u64_to_usize(mixed) & (self.num_sets - 1);
        set_idx * LRU_WAYS
    }

    fn contains(&self, row_id: u32) -> bool {
        if self.num_sets == 0 || row_id == EMPTY_ROW_TAG {
            return false;
        }
        let base = self.set_base(row_id);
        (0..LRU_WAYS).any(|w| self.tags.get(base + w).copied() == Some(row_id))
    }

    fn get_into(&mut self, row_id: u32, dst: &mut [f32]) -> bool {
        if self.num_sets == 0 || row_id == EMPTY_ROW_TAG {
            return false;
        }
        let base = self.set_base(row_id);
        for way in 0..LRU_WAYS {
            let slot = base + way;
            if self.tags.get(slot).copied() == Some(row_id) {
                self.clock = self.clock.wrapping_add(1);
                if let Some(st) = self.stamps.get_mut(slot) {
                    *st = self.clock;
                }
                dst.copy_from_slice(sub(&self.values, slot * self.head_dim, self.head_dim));
                return true;
            }
        }
        false
    }

    fn insert(&mut self, row_id: u32, src: &[f32]) {
        if self.num_sets == 0 || row_id == EMPTY_ROW_TAG {
            return;
        }
        let base = self.set_base(row_id);
        let mut victim = base;
        let mut oldest = u64::MAX;
        for way in 0..LRU_WAYS {
            let slot = base + way;
            let tag = self.tags.get(slot).copied().unwrap_or(EMPTY_ROW_TAG);
            if tag == row_id || tag == EMPTY_ROW_TAG {
                victim = slot;
                break;
            }
            let Some(&stamp) = self.stamps.get(slot) else {
                continue;
            };
            if stamp < oldest {
                oldest = stamp;
                victim = slot;
            }
        }
        self.clock = self.clock.wrapping_add(1);
        if let Some(tag_slot) = self.tags.get_mut(victim) {
            *tag_slot = row_id;
        }
        if let Some(st_slot) = self.stamps.get_mut(victim) {
            *st_slot = self.clock;
        }
        sub_mut(&mut self.values, victim * self.head_dim, self.head_dim).copy_from_slice(src);
    }

    fn clear(&mut self) -> u64 {
        let used = self.tags.iter().filter(|&&t| t != EMPTY_ROW_TAG).count();
        self.tags.fill(EMPTY_ROW_TAG);
        self.stamps.fill(0);
        self.clock = 0;
        (used as u64)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(size_of::<f32>() as u64)
    }

    const fn resident_bytes(&self) -> usize {
        self.values
            .len()
            .saturating_mul(size_of::<f32>())
            .saturating_add(self.tags.len().saturating_mul(size_of::<u32>()))
            .saturating_add(self.stamps.len().saturating_mul(size_of::<u64>()))
    }
}

/// Computes n-gram PLE row indices for `tokens` and advances `ple_state.prev_tokens`.
///
/// Uses [`compute_ngram_rows`] as the single source of truth, including EOS predecessor cuts.
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any token exceeds `i32::MAX` or `out_row_ids` is undersized.
pub fn compute_batch_ngram_rows_advancing(
    tokens: &[u32],
    ple_state: &mut PleSessionState,
    ple_cfg: &StrataPleConfig,
    out_row_ids: &mut [u32],
) -> Result<()> {
    let nh = ple_cfg.total_heads;
    let needed = tokens.len().saturating_mul(nh);
    if out_row_ids.len() < needed {
        return Err(Error::InvalidShape(format!(
            "PLE row id buffer holds {} entries, need {needed}",
            out_row_ids.len()
        )));
    }
    for (ti, &tok) in tokens.iter().enumerate() {
        let tok_i32 = i32::try_from(tok)
            .map_err(|err| Error::InvalidShape(format!("PLE token_id overflows i32: {err}")))?;
        compute_ngram_rows(
            tok_i32,
            &ple_state.prev_tokens,
            ple_cfg,
            sub_mut(out_row_ids, ti * nh, nh),
        );
        ple_state.push_token(tok_i32);
    }
    Ok(())
}

/// Non-mutating preview of the exact n-gram PLE row indices for `tokens` starting from
/// `prev_oldest_first` (`len == ple_cfg.ngram_size - 1`).
///
/// # Errors
/// Returns [`Error::InvalidShape`] if any token exceeds `i32::MAX` or `prev_oldest_first` mismatches.
pub fn preview_batch_ngram_rows(
    tokens: &[u32],
    prev_oldest_first: &[i32],
    ple_cfg: &StrataPleConfig,
) -> Result<Vec<u32>> {
    let expected_prev = ple_cfg.ngram_size.saturating_sub(1);
    if prev_oldest_first.len() != expected_prev {
        return Err(Error::InvalidShape(format!(
            "PLE prev_oldest_first len {} != expected {expected_prev}",
            prev_oldest_first.len()
        )));
    }
    let mut temp_state = PleSessionState {
        prev_tokens: prev_oldest_first.to_vec(),
        hist: Vec::new(),
        hist_rows: 0,
    };
    let mut row_ids = vec![0u32; tokens.len().saturating_mul(ple_cfg.total_heads)];
    compute_batch_ngram_rows_advancing(tokens, &mut temp_state, ple_cfg, &mut row_ids)?;
    Ok(row_ids)
}

/// Bounded hot dequantized PLE row cache and pre-layer-0 read-ahead warmer (`< 1.5 MiB`).
#[derive(Debug)]
pub struct PleRowPrefetcher {
    head_dim: usize,
    max_rows: usize,
    lru: Mutex<DecodedPleLru>,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    prefetched_rows: AtomicU64,
    prefetched_batches: AtomicU64,
}

impl PleRowPrefetcher {
    /// Creates a prefetcher caching up to `max_rows` dequantized `[head_dim]` `f32` rows.
    #[must_use]
    pub fn new(head_dim: usize, max_rows: usize) -> Self {
        Self {
            head_dim,
            max_rows,
            lru: Mutex::new(DecodedPleLru::new(max_rows, head_dim)),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            prefetched_rows: AtomicU64::new(0),
            prefetched_batches: AtomicU64::new(0),
        }
    }

    /// Creates a prefetcher using [`DEFAULT_PLE_PREFETCH_MAX_ROWS`] (`2,048` rows, `< 1.5 MiB`).
    #[must_use]
    pub fn with_default_capacity(head_dim: usize) -> Self {
        Self::new(head_dim, DEFAULT_PLE_PREFETCH_MAX_ROWS)
    }

    /// Configured maximum cached row count.
    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Resident heap memory footprint of the dequantized row LRU in bytes.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        match self.lru.lock() {
            Ok(guard) => guard.resident_bytes(),
            Err(poisoned) => poisoned.into_inner().resident_bytes(),
        }
    }

    /// Snapshot of hit, miss, and warmed-row counters.
    #[must_use]
    pub fn stats(&self) -> PlePrefetchStats {
        PlePrefetchStats {
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            prefetched_rows: self.prefetched_rows.load(Ordering::Relaxed),
            prefetched_batches: self.prefetched_batches.load(Ordering::Relaxed),
        }
    }

    /// Clears all cached dequantized rows, returning logical bytes cleared.
    #[must_use]
    pub fn clear(&self) -> u64 {
        match self.lru.lock() {
            Ok(mut guard) => guard.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
    }

    /// Pre-warms any cold row IDs in `row_ids` from `reader` in ascending file-offset order so
    /// subsequent `blk.1` PLE gathers hit hot dequantized `f32` rows with zero disk latency.
    ///
    /// Returns the number of newly fetched cold rows warmed into the LRU.
    ///
    /// # Errors
    /// Propagates out-of-range row or underlying storage `pread` errors.
    pub fn prefetch_rows(&self, reader: &PleTableReader, row_ids: &[u32]) -> Result<usize> {
        if row_ids.is_empty() || self.head_dim == 0 {
            return Ok(0);
        }
        self.prefetched_batches.fetch_add(1, Ordering::Relaxed);
        let mut cold_rows: Vec<u32> = {
            let guard = match self.lru.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            row_ids
                .iter()
                .copied()
                .filter(|&row| !guard.contains(row))
                .collect()
        };
        if cold_rows.is_empty() {
            return Ok(0);
        }
        cold_rows.sort_unstable();
        cold_rows.dedup();
        // Cap a single warm burst to the cache size (keeping the tail so newest batch tokens stay hot).
        if self.max_rows > 0 && cold_rows.len() > self.max_rows {
            let skip = cold_rows.len() - self.max_rows;
            cold_rows.drain(..skip);
        }

        let hd = self.head_dim;
        let rb = reader.meta().row_bytes;
        let mut raw_scratch = vec![0u8; rb.max(1)];
        let mut decoded = vec![0.0_f32; cold_rows.len().saturating_mul(hd)];
        for (si, stripe) in cold_rows.chunks(FETCH_STRIPE_ROWS).enumerate() {
            let out_off = si * FETCH_STRIPE_ROWS * hd;
            reader.gather_into(
                stripe,
                &mut raw_scratch,
                sub_mut(&mut decoded, out_off, stripe.len() * hd),
            )?;
        }
        {
            let mut guard = match self.lru.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (ri, &row) in cold_rows.iter().enumerate() {
                guard.insert(row, sub(&decoded, ri * hd, hd));
            }
        }
        let warmed = cold_rows.len();
        self.prefetched_rows
            .fetch_add(warmed as u64, Ordering::Relaxed);
        Ok(warmed)
    }

    /// Pre-computes n-gram row IDs for `tokens` from `prev_oldest_first` (without mutating session
    /// state) and warms all cold rows ahead of layer `0` execution.
    ///
    /// # Errors
    /// Propagates shape or storage read errors.
    pub fn prefetch_token_batch(
        &self,
        reader: &PleTableReader,
        tokens: &[u32],
        prev_oldest_first: &[i32],
        ple_cfg: &StrataPleConfig,
    ) -> Result<usize> {
        let row_ids = preview_batch_ngram_rows(tokens, prev_oldest_first, ple_cfg)?;
        self.prefetch_rows(reader, &row_ids)
    }

    /// Gathers `row_ids` into `out_emb` (`[row_ids.len() * head_dim]`), serving warm rows directly
    /// from the bounded dequantized `f32` LRU and populating misses from `reader` with bit-exact
    /// parity against [`PleTableReader::gather_into`].
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] on buffer mismatch or propagates storage errors.
    pub fn gather_rows_into(
        &self,
        reader: &PleTableReader,
        row_ids: &[u32],
        out_emb: &mut [f32],
    ) -> Result<()> {
        let hd = self.head_dim;
        let needed = row_ids.len().saturating_mul(hd);
        if out_emb.len() < needed {
            return Err(Error::InvalidShape(format!(
                "PleRowPrefetcher::gather_rows_into output len {} < needed {needed}",
                out_emb.len()
            )));
        }
        if row_ids.is_empty() || hd == 0 {
            return Ok(());
        }
        let num_rows = reader.meta().num_rows;
        for &row in row_ids {
            if u64::from(row) >= num_rows {
                return Err(Error::InvalidShape(format!(
                    "PLE row index {row} >= table rows {num_rows}"
                )));
            }
        }

        let mut misses: Vec<(usize, u32)> = Vec::new();
        let mut hits = 0u64;
        {
            let mut guard = match self.lru.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (idx, &row) in row_ids.iter().enumerate() {
                if guard.get_into(row, sub_mut(out_emb, idx * hd, hd)) {
                    hits += 1;
                } else {
                    misses.push((idx, row));
                }
            }
        }
        if hits > 0 {
            self.cache_hits.fetch_add(hits, Ordering::Relaxed);
        }
        if misses.is_empty() {
            return Ok(());
        }
        self.cache_misses
            .fetch_add(misses.len() as u64, Ordering::Relaxed);

        let mut unique_rows: Vec<u32> = misses.iter().map(|&(_, r)| r).collect();
        unique_rows.sort_unstable();
        unique_rows.dedup();

        let rb = reader.meta().row_bytes;
        let mut raw_scratch = vec![0u8; rb.max(1)];
        let mut fetched = vec![0.0_f32; unique_rows.len() * hd];
        for (si, stripe) in unique_rows.chunks(FETCH_STRIPE_ROWS).enumerate() {
            let off = si * FETCH_STRIPE_ROWS * hd;
            reader.gather_into(
                stripe,
                &mut raw_scratch,
                sub_mut(&mut fetched, off, stripe.len() * hd),
            )?;
        }
        {
            let mut guard = match self.lru.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (ui, &row) in unique_rows.iter().enumerate() {
                guard.insert(row, sub(&fetched, ui * hd, hd));
            }
        }
        for (dst_idx, row) in misses {
            let ui = unique_rows.binary_search(&row).map_err(|pos| {
                Error::Compute(format!("missing fetched PLE row {row} at insert pos {pos}"))
            })?;
            sub_mut(out_emb, dst_idx * hd, hd).copy_from_slice(sub(&fetched, ui * hd, hd));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_ple_lru_set_count_matches_floor_power_of_two() {
        for (max_rows, want_sets) in [
            (0usize, 0usize),
            (3, 0),
            (4, 1),
            (7, 1),
            (8, 2),
            (2_044, 256),
            (2_048, 512),
        ] {
            let lru = DecodedPleLru::new(max_rows, 160);
            assert_eq!(
                lru.num_sets, want_sets,
                "max_rows={max_rows} should yield {want_sets} sets"
            );
            assert_eq!(lru.tags.len(), want_sets * LRU_WAYS);
        }
        let zero_dim = DecodedPleLru::new(2_048, 0);
        assert_eq!(zero_dim.num_sets, 0);
        let default_pf = PleRowPrefetcher::with_default_capacity(160);
        assert!(default_pf.resident_bytes() < 1_536 * 1024);
    }
}
