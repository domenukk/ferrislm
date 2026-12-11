//! Host views over [`MlaKvCache`] tokens that resolve sealed `CoW` pages, plus the in-place
//! context shift that re-rotates the rotary keys (`L110.L.1`).
//!
//! After [`MlaKvCache::fork_cow`] / [`MlaKvCache::from_warm_pages`] the sealed prefix lives only in
//! the shared `prefix_pages` while `entries[..sealed]` are empty placeholders, so every CPU reader
//! must go through [`MlaKvCache::token_views`] instead of `entries`.
//!
//! Entries and sealed pages hold stored words under the cache [`KvPrecision`]; every engine policy
//! stores host KV in `Bf16`, so CPU readers unpack them (`L149.A.3`).

use std::sync::Arc;

use flm_common::KvPrecision;
use flm_ops::kernels::rope::{
    RopeShiftInplaceParams, RopeShiftRegion, compile_rope_shift_inplace_kernel,
    rope_shift_inplace_cpu, rope_shift_inplace_gpu,
};
use gpu_compute::ComputeDevice;

use super::{
    cache::{MlaKvCache, MlaKvEntry},
    layout::{MlaTokenDims, pack_kv_words, rope_precision, unpack_kv_words},
};
use crate::modules::gqa::cache::KeyRope;

/// Borrowed host view of one cached MLA token.
#[derive(Debug, Clone, Copy)]
pub struct MlaTokenView<'a> {
    /// Compressed latent vector.
    pub latent: &'a [f32],
    /// Rotary key vector.
    pub k_pe: &'a [f32],
}

const fn is_placeholder(entry: &MlaKvEntry) -> bool {
    entry.latent.is_empty() && entry.k_pe.is_empty()
}

const fn entry_view(entry: &MlaKvEntry) -> MlaTokenView<'_> {
    MlaTokenView {
        latent: entry.latent.as_slice(),
        k_pe: entry.k_pe.as_slice(),
    }
}

impl MlaKvCache {
    /// Number of tokens covered by sealed `prefix_pages` for a token width of `token_floats`.
    #[must_use]
    pub fn sealed_token_count(&self, token_floats: usize) -> usize {
        self.prefix_pages
            .iter()
            .map(|page| page.chunks_exact(token_floats.max(1)).len())
            .sum()
    }

    /// Resolve every cached token to unpacked `f32` host data: materialised entries first,
    /// sealed `prefix_pages` for `CoW` placeholders.
    ///
    /// `F32` storage is borrowed. Packed `Bf16` / `Fp8E4m3` storage is unpacked into `scratch`,
    /// which the returned views borrow (`L149.A.3`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if a token has no host data (a GPU-only
    /// placeholder beyond the sealed prefix) or a stored token's width does not match `dims`.
    pub fn token_views<'c>(
        &'c self,
        dims: MlaTokenDims,
        scratch: &'c mut Vec<MlaKvEntry>,
    ) -> flm_common::Result<Vec<MlaTokenView<'c>>> {
        let stored = self.stored_token_views(dims)?;
        if self.precision == KvPrecision::F32 {
            return Ok(stored);
        }
        *scratch = stored
            .iter()
            .map(|view| {
                Ok(MlaKvEntry {
                    latent: unpack_kv_words(view.latent, dims.latent, self.precision)?,
                    k_pe: unpack_kv_words(view.k_pe, dims.rope, rope_precision(self.precision))?,
                })
            })
            .collect::<flm_common::Result<Vec<_>>>()?;
        let unpacked: &'c [MlaKvEntry] = scratch;
        Ok(unpacked.iter().map(entry_view).collect())
    }

    /// Resolve every cached token to its stored words under the cache precision: materialised
    /// entries first, sealed `prefix_pages` (stored stride) for `CoW` placeholders.
    fn stored_token_views(&self, dims: MlaTokenDims) -> flm_common::Result<Vec<MlaTokenView<'_>>> {
        let (latent_words, rope_words) = dims.stored_widths(self.precision);
        let stride = dims.stored_token_floats(self.precision);
        let mut page_tokens = self
            .prefix_pages
            .iter()
            .flat_map(|page| page.chunks_exact(stride.max(1)));
        let mut views = Vec::with_capacity(self.entries.len());
        for (t, entry) in self.entries.iter().enumerate() {
            let paged = page_tokens.next();
            let view = if is_placeholder(entry) {
                let Some(chunk) = paged else {
                    return Err(flm_common::Error::InvalidShape(format!(
                        "MlaKvCache token {t} has no host data (placeholder outside the sealed \
                         prefix); sync from device before running CPU attention"
                    )));
                };
                let (latent, k_pe) = chunk.split_at(latent_words);
                MlaTokenView { latent, k_pe }
            } else {
                entry_view(entry)
            };
            if view.latent.len() != latent_words || view.k_pe.len() != rope_words {
                return Err(flm_common::Error::InvalidShape(format!(
                    "MlaKvCache token {t} stores latent/rope widths {}/{}, expected {latent_words}/\
                     {rope_words} for {:?} tokens of {}/{}",
                    view.latent.len(),
                    view.k_pe.len(),
                    self.precision,
                    dims.latent,
                    dims.rope
                )));
            }
            views.push(view);
        }
        Ok(views)
    }

    /// Replace `CoW` placeholders in `entries` with owned copies of their sealed page data
    /// (stored words under the cache precision).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] if a placeholder is not covered by a sealed page.
    pub fn materialize_sealed_entries(&mut self, dims: MlaTokenDims) -> flm_common::Result<()> {
        let owned: Vec<MlaKvEntry> = self
            .stored_token_views(dims)?
            .into_iter()
            .map(|view| MlaKvEntry {
                latent: view.latent.to_vec(),
                k_pe: view.k_pe.to_vec(),
            })
            .collect();
        self.entries = owned;
        Ok(())
    }

    /// Check that an in-place context shift can run without touching any state: every token must
    /// have host data and the rotary lanes of `rope` must match the cached `k_pe` width.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::InvalidShape`] on missing host data or a rotary width mismatch.
    pub fn validate_context_shift(
        &self,
        dims: MlaTokenDims,
        rope: KeyRope<'_>,
    ) -> flm_common::Result<()> {
        if rope.rotary_dim() != dims.rope {
            return Err(flm_common::Error::InvalidShape(format!(
                "MlaKvCache context shift rotary_dim ({}) differs from k_pe width ({})",
                rope.rotary_dim(),
                dims.rope
            )));
        }
        self.stored_token_views(dims).map(|_views| ())
    }

    /// Retain `[0..n_keep)`, discard `[n_keep..n_keep + n_discard)`, compact the rest to
    /// `[n_keep..len - n_discard)` and re-rotate ONLY the compacted `k_pe` vectors by `-n_discard`
    /// positions with the owning layer's forward `RoPE` (`rope`); the position-invariant latent is
    /// untouched (`L110.L.1`).
    ///
    /// Host entries are the source of truth; afterwards host, sealed pages and device agree.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if validation, GPU synchronization, or kernel dispatch fails.
    pub fn shift_context_window(
        &mut self,
        device: Option<&dyn ComputeDevice>,
        n_keep: usize,
        n_discard: usize,
        dims: MlaTokenDims,
        rope: KeyRope<'_>,
    ) -> flm_common::Result<()> {
        self.validate_context_shift(dims, rope)?;
        let total_len = self.entries.len();
        if n_discard == 0 || total_len <= n_keep {
            return Ok(());
        }
        self.materialize_sealed_entries(dims)?;
        self.prefix_pages.clear();
        if n_keep.saturating_add(n_discard) >= total_len {
            self.entries.truncate(n_keep);
            self.reseal_from_entries();
            return self.sync_to_device();
        }

        let num_shifted = total_len - (n_keep + n_discard);
        self.entries.drain(n_keep..(n_keep + n_discard));
        let shift_delta = -i64::try_from(n_discard)
            .map_err(|e| flm_common::Error::InvalidShape(format!("n_discard overflow: {e}")))?;
        self.rotate_keys_in_range(device, n_keep, num_shifted, shift_delta, dims, rope)
    }

    /// Rotate cached `k_pe` rotary keys in `[start_token..start_token + num_tokens)` in place by
    /// `shift_delta` positions using `rope`, keeping host entries, sealed pages, and device buffer
    /// synchronized (`L110.L.1`, `L145.A.1`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if parameter validation, GPU synchronization, or kernel dispatch fails.
    pub fn rotate_keys_in_range(
        &mut self,
        device: Option<&dyn ComputeDevice>,
        start_token: usize,
        num_tokens: usize,
        shift_delta: i64,
        dims: MlaTokenDims,
        rope: KeyRope<'_>,
    ) -> flm_common::Result<()> {
        if num_tokens == 0 || shift_delta == 0 {
            self.reseal_from_entries();
            return self.sync_to_device();
        }
        if let (Some(dev), Some(buf)) = (device, self.device_buffer.clone()) {
            self.reseal_from_entries();
            self.sync_to_device()?;
            let region = RopeShiftRegion {
                start_token,
                num_tokens,
                num_heads: 1,
                head_stride: dims.token_floats(),
                rope_offset: dims.latent + rope.layout.rotary_offset(dims.rope, rope.rotary_dim()),
            };
            let params =
                RopeShiftInplaceParams::new(region, rope.inv_freqs, rope.layout, shift_delta)?;
            let kernel = compile_rope_shift_inplace_kernel(dev)?;
            rope_shift_inplace_gpu(dev, kernel.as_ref(), &*buf, rope.inv_freqs, &params)?;
            return self.sync_from_device(self.entries.len());
        }

        let region = RopeShiftRegion {
            start_token: 0,
            num_tokens: 1,
            num_heads: 1,
            head_stride: dims.rope,
            rope_offset: rope.layout.rotary_offset(dims.rope, rope.rotary_dim()),
        };
        let params = RopeShiftInplaceParams::new(region, rope.inv_freqs, rope.layout, shift_delta)?;
        let rope_prec = rope_precision(self.precision);
        for entry in self.entries.iter_mut().skip(start_token).take(num_tokens) {
            let mut k_pe = unpack_kv_words(&entry.k_pe, dims.rope, rope_prec)?;
            rope_shift_inplace_cpu(&mut k_pe, &params, rope.inv_freqs)?;
            entry.k_pe = pack_kv_words(&k_pe, rope_prec)?;
        }
        self.reseal_from_entries();
        self.sync_to_device()
    }

    /// Rebuild `prefix_pages` / `tail_entries` from fully materialised `entries`.
    fn reseal_from_entries(&mut self) {
        self.prefix_pages.clear();
        self.tail_entries = Arc::new(self.entries.clone());
        self.seal_full_tail_pages();
    }
}
