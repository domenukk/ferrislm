//! Geometry and offset arithmetic for `latent_dense_q{8,4}.bin` (`[L][D: G*ELL x H, U: G*H x ELL]`).
//!
//! Supports both unsliced full packs (`layer_offset_base = 0`, `resident_layer_count = n_layers`)
//! and layer-scoped sliced shards (`layer_offset_base = start_layer`,
//! `resident_layer_count = end_layer - start_layer`, including `0`-layer coordinator shards).

use std::ops::Range;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use flm_common::{Error, Result};
use flm_quant::strata::{BLOCK_Q4_0_RAW_BYTES, BLOCK_Q8_0_RAW_BYTES};

/// Elements per `Q8_0` / `Q4_0` block (`32`).
const Q_BLOCK_ELEMS: usize = 32;

/// Geometry of the `latent_dense_q{8,4}.bin` archive (`[L][D: G*ELL x H, U: G*H x ELL]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatentDenseSpec {
    /// `true` for `Q4_0` (`18 B/block`), `false` for `Q8_0` (`34 B/block`).
    pub is_q4: bool,
    /// Number of routing groups `G` per layer (`8`).
    pub num_groups: usize,
    /// Trunk hidden width `H` (`2560`).
    pub hidden_dim: usize,
    /// Latent width `ELL` (`1792` or `1280`).
    pub latent_dim: usize,
    /// Bytes per `D` row (`(H / 32) * block_bytes`).
    pub d_row_bytes: usize,
    /// Bytes per `U` row (`(ELL / 32) * block_bytes`).
    pub u_row_bytes: usize,
    /// Bytes of one group's `D[g]` matrix (`ELL * d_row_bytes`).
    pub d_group_bytes: usize,
    /// Bytes of one group's `U[g]` matrix (`H * u_row_bytes`).
    pub u_group_bytes: usize,
    /// Total `D` bytes per layer (`G * d_group_bytes`).
    pub layer_d_bytes: usize,
    /// Total `U` bytes per layer (`G * u_group_bytes`).
    pub layer_u_bytes: usize,
    /// First global layer index stored at byte offset `0` (`0` for full packs).
    pub layer_offset_base: usize,
    /// Number of contiguous layers present in the backing archive (`n_layers` for full packs).
    pub resident_layer_count: usize,
}

impl LatentDenseSpec {
    /// Derive [`Self`] for a full unsliced archive and cross-check `file_size` to determine `G` (`L191.C`).
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] if `file_size` is not an exact positive multiple of one
    /// group's `L * (D_g + U_g)` footprint.
    pub fn from_byte_len(
        file_size: u64,
        n_layers: usize,
        hidden_dim: usize,
        latent_dim: usize,
        is_q4: bool,
        label: &str,
    ) -> Result<Self> {
        Self::from_byte_len_for_range(
            file_size,
            0..n_layers,
            hidden_dim,
            latent_dim,
            is_q4,
            None,
            label,
        )
    }

    /// Derive [`Self`] for a layer-scoped archive covering `layer_range` (`start..end`).
    ///
    /// When `layer_range` is empty (`0`-layer coordinator shard), `file_size` must equal `0` and
    /// `expected_num_groups` must supply the positive routing group count `G`.
    ///
    /// # Errors
    /// Returns [`Error::InvalidShape`] or [`Error::Config`] on invalid geometry, range bounds, or
    /// mismatched archive byte length.
    pub fn from_byte_len_for_range(
        file_size: u64,
        layer_range: Range<usize>,
        hidden_dim: usize,
        latent_dim: usize,
        is_q4: bool,
        expected_num_groups: Option<usize>,
        label: &str,
    ) -> Result<Self> {
        if layer_range.start > layer_range.end {
            return Err(Error::Config(format!(
                "{label}: invalid latent_dense layer_range {layer_range:?}"
            )));
        }
        if !hidden_dim.is_multiple_of(Q_BLOCK_ELEMS) || !latent_dim.is_multiple_of(Q_BLOCK_ELEMS) {
            return Err(Error::InvalidShape(format!(
                "latent_dense requires H ({hidden_dim}) and ELL ({latent_dim}) divisible by {Q_BLOCK_ELEMS}"
            )));
        }
        let bb = if is_q4 {
            BLOCK_Q4_0_RAW_BYTES
        } else {
            BLOCK_Q8_0_RAW_BYTES
        };
        let d_row_bytes = hidden_dim.div_euclid(Q_BLOCK_ELEMS) * bb;
        let u_row_bytes = latent_dim.div_euclid(Q_BLOCK_ELEMS) * bb;
        let d_group_bytes = latent_dim * d_row_bytes;
        let u_group_bytes = hidden_dim * u_row_bytes;
        let resident_layer_count = layer_range.end - layer_range.start;

        let num_groups = if resident_layer_count == 0 {
            if file_size != 0 {
                return Err(Error::InvalidShape(format!(
                    "{label}: 0-layer coordinator shard expects 0 B latent_dense, got {file_size} B"
                )));
            }
            let Some(g) = expected_num_groups.filter(|&n| n > 0) else {
                return Err(Error::Config(format!(
                    "{label}: 0-layer coordinator shard requires positive du_num_groups"
                )));
            };
            g
        } else {
            let per_group_all_layers = (resident_layer_count as u64)
                .saturating_mul((d_group_bytes + u_group_bytes) as u64);
            if per_group_all_layers == 0
                || file_size == 0
                || !file_size.is_multiple_of(per_group_all_layers)
            {
                return Err(Error::InvalidShape(format!(
                    "{label}: size {file_size} B is not an exact multiple of L*(D_g+U_g)={per_group_all_layers} B (fmt={}, L={resident_layer_count}, H={hidden_dim}, ELL={latent_dim})",
                    if is_q4 { "Q4_0" } else { "Q8_0" }
                )));
            }
            let derived = usize::try_from(file_size.div_euclid(per_group_all_layers))
                .map_err(|_e| Error::InvalidShape("num_groups overflows usize".to_owned()))?;
            if let Some(want_g) = expected_num_groups
                && derived != want_g
            {
                return Err(Error::InvalidShape(format!(
                    "{label}: derived num_groups {derived} != manifest du_num_groups {want_g}"
                )));
            }
            derived
        };

        Ok(Self {
            is_q4,
            num_groups,
            hidden_dim,
            latent_dim,
            d_row_bytes,
            u_row_bytes,
            d_group_bytes,
            u_group_bytes,
            layer_d_bytes: num_groups * d_group_bytes,
            layer_u_bytes: num_groups * u_group_bytes,
            layer_offset_base: layer_range.start,
            resident_layer_count,
        })
    }

    /// Derive [`Self`] from a filesystem path for an unsliced full pack (`#[cfg(not(target_arch = "wasm32"))]`).
    ///
    /// # Errors
    /// Propagates [`Self::from_byte_len`] errors.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file_size(
        file_size: u64,
        n_layers: usize,
        hidden_dim: usize,
        latent_dim: usize,
        is_q4: bool,
        path: &Path,
    ) -> Result<Self> {
        Self::from_byte_len(
            file_size,
            n_layers,
            hidden_dim,
            latent_dim,
            is_q4,
            &path.display().to_string(),
        )
    }

    /// Derive [`Self`] from a filesystem path for a layer-scoped shard (`#[cfg(not(target_arch = "wasm32"))]`).
    ///
    /// # Errors
    /// Propagates [`Self::from_byte_len_for_range`] errors.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file_size_for_range(
        file_size: u64,
        layer_range: Range<usize>,
        hidden_dim: usize,
        latent_dim: usize,
        is_q4: bool,
        expected_num_groups: Option<usize>,
        path: &Path,
    ) -> Result<Self> {
        Self::from_byte_len_for_range(
            file_size,
            layer_range,
            hidden_dim,
            latent_dim,
            is_q4,
            expected_num_groups,
            &path.display().to_string(),
        )
    }

    /// Returns `true` when global layer `layer` is resident in this `latent_dense` archive.
    #[inline]
    #[must_use]
    pub const fn contains_layer(&self, layer: usize) -> bool {
        layer >= self.layer_offset_base
            && layer
                < self
                    .layer_offset_base
                    .saturating_add(self.resident_layer_count)
    }

    /// Total bytes per layer (`layer_d_bytes + layer_u_bytes`).
    #[inline]
    #[must_use]
    pub const fn layer_stride_bytes(&self) -> u64 {
        (self.layer_d_bytes + self.layer_u_bytes) as u64
    }

    /// Checked byte offset of layer `layer`'s `D` matrix in `latent_dense_q{8,4}.bin`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `layer` falls outside this shard's resident layer range.
    #[inline]
    pub fn checked_layer_d_offset(&self, layer: usize) -> Result<u64> {
        if !self.contains_layer(layer) {
            return Err(Error::Config(format!(
                "latent_dense layer {layer} outside resident range {}..{}",
                self.layer_offset_base,
                self.layer_offset_base
                    .saturating_add(self.resident_layer_count)
            )));
        }
        Ok(((layer - self.layer_offset_base) as u64) * self.layer_stride_bytes())
    }

    /// Checked byte offset of layer `layer`'s `U` matrix in `latent_dense_q{8,4}.bin`.
    ///
    /// # Errors
    /// Returns [`Error::Config`] if `layer` falls outside this shard's resident layer range.
    #[inline]
    pub fn checked_layer_u_offset(&self, layer: usize) -> Result<u64> {
        Ok(self.checked_layer_d_offset(layer)? + (self.layer_d_bytes as u64))
    }

    /// Byte offset of layer `layer`'s `D` matrix in `latent_dense_q{8,4}.bin`.
    #[inline]
    #[must_use]
    pub const fn layer_d_offset(&self, layer: usize) -> u64 {
        debug_assert!(
            layer >= self.layer_offset_base
                && layer
                    < self
                        .layer_offset_base
                        .saturating_add(self.resident_layer_count)
        );
        (layer.saturating_sub(self.layer_offset_base) as u64) * self.layer_stride_bytes()
    }

    /// Byte offset of layer `layer`'s `U` matrix in `latent_dense_q{8,4}.bin`.
    #[inline]
    #[must_use]
    pub const fn layer_u_offset(&self, layer: usize) -> u64 {
        self.layer_d_offset(layer) + (self.layer_d_bytes as u64)
    }
}
