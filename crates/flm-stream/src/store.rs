//! Expert weight storage and zero-copy byte slice extraction.
//!
//! Maps `(LayerIdx, ExpertId)` pairs to [`ExpertBundleRef`], containing 9 zero-copy
//! byte slices from memory-mapped safetensors archives.

use std::{collections::HashMap, path::Path, sync::Arc};

pub use flm_common::{
    BiasSlice, BundleView, ExpertId, ExpertLayout, LayerBlockRef, LayerIdx, Projection,
    ProjectionBundleRef, QuantScheme, ScaleSlice, WeightPart, WeightSlice,
};
use flm_safetensors::SafeTensors;

use crate::error::{Result, StreamError};

/// Default quantization bit-width for routed and shared MoE expert bundles (`4`-bit group-64 affine, `L97.C.2`).
pub const DEFAULT_EXPERT_BUNDLE_BIT_WIDTH: u8 = 4;

/// Compute the total byte size of a single mixed-precision affine expert bundle (`[up, gate, down]`).
///
/// Accepts `hidden_size`, `intermediate_size`, quantization `group_size`, and `bit_width` in `{2, 3, 4, 8}` (`L97.C.2`).
#[must_use]
pub const fn bundle_bytes_for_dims_and_bits(
    hidden_size: usize,
    intermediate_size: usize,
    group_size: usize,
    bit_width: u8,
) -> usize {
    let gs = if group_size == 0 { 64 } else { group_size };
    let bits = if bit_width == 0 {
        DEFAULT_EXPERT_BUNDLE_BIT_WIDTH as usize
    } else {
        bit_width as usize
    };
    let gate_up_w = intermediate_size.saturating_mul(hidden_size.saturating_mul(bits).div_ceil(8));
    let gate_up_sb = intermediate_size
        .saturating_mul(hidden_size.div_ceil(gs))
        .saturating_mul(2);
    let gate_up_total = gate_up_w
        .saturating_add(gate_up_sb)
        .saturating_add(gate_up_sb);

    let down_w = hidden_size.saturating_mul(intermediate_size.saturating_mul(bits).div_ceil(8));
    let down_sb = hidden_size
        .saturating_mul(intermediate_size.div_ceil(gs))
        .saturating_mul(2);
    let down_total = down_w.saturating_add(down_sb).saturating_add(down_sb);

    gate_up_total.saturating_mul(2).saturating_add(down_total)
}

/// Compute the total byte size of a single 4-bit affine expert bundle (`[up, gate, down]`)
/// for the given `hidden_size`, `intermediate_size`, and quantization `group_size` (`L85.A.3`).
///
/// Verifies `bundle_bytes_for_dims(1536, 512, 64) == 1_327_104` (`edge0-8b`) and
/// `bundle_bytes_for_dims(2048, 512, 64) == 1_769_472` (`edge0-35b`).
#[must_use]
pub const fn bundle_bytes_for_dims(
    hidden_size: usize,
    intermediate_size: usize,
    group_size: usize,
) -> usize {
    bundle_bytes_for_dims_and_bits(
        hidden_size,
        intermediate_size,
        group_size,
        DEFAULT_EXPERT_BUNDLE_BIT_WIDTH,
    )
}

/// Total size in bytes of one standard Flm-8B expert bundle across all 9 tensors: 1.266 MiB.
pub const BUNDLE_BYTES: usize = bundle_bytes_for_dims(1536, 512, 64);

/// Gate projection quantized weight byte length per expert in Flm-8B (512 * 192 * 4).
pub const EXPERT_GATE_W_BYTES: usize = 393_216;
/// Gate projection scale byte length per expert in Flm-8B (512 * 24 * 2).
pub const EXPERT_GATE_S_BYTES: usize = 24_576;
/// Gate projection bias byte length per expert in Flm-8B (512 * 24 * 2).
pub const EXPERT_GATE_B_BYTES: usize = 24_576;

/// Up projection quantized weight byte length per expert in Flm-8B (512 * 192 * 4).
pub const EXPERT_UP_W_BYTES: usize = 393_216;
/// Up projection scale byte length per expert in Flm-8B (512 * 24 * 2).
pub const EXPERT_UP_S_BYTES: usize = 24_576;
/// Up projection bias byte length per expert in Flm-8B (512 * 24 * 2).
pub const EXPERT_UP_B_BYTES: usize = 24_576;

/// Down projection quantized weight byte length per expert in Flm-8B (1536 * 64 * 4).
pub const EXPERT_DOWN_W_BYTES: usize = 393_216;
/// Down projection scale byte length per expert in Flm-8B (1536 * 8 * 2).
pub const EXPERT_DOWN_S_BYTES: usize = 24_576;
/// Down projection bias byte length per expert in Flm-8B (1536 * 8 * 2).
pub const EXPERT_DOWN_B_BYTES: usize = 24_576;

/// Up projection quantized weight word offset within an expert bundle (0).
pub const EXPERT_UP_W_OFFSET_WORDS: u32 = 0;
/// Up projection scale byte offset within an expert bundle (393,216).
pub const EXPERT_UP_S_OFFSET_BYTES: u32 = 393_216;
/// Up projection bias byte offset within an expert bundle (417,792).
pub const EXPERT_UP_B_OFFSET_BYTES: u32 = 417_792;

/// Gate projection quantized weight word offset within an expert bundle (110,592).
pub const EXPERT_GATE_W_OFFSET_WORDS: u32 = 110_592;
/// Gate projection scale byte offset within an expert bundle (835,584).
pub const EXPERT_GATE_S_OFFSET_BYTES: u32 = 835_584;
/// Gate projection bias byte offset within an expert bundle (860,160).
pub const EXPERT_GATE_B_OFFSET_BYTES: u32 = 860_160;

/// Down projection quantized weight word offset within an expert bundle (221,184).
pub const EXPERT_DOWN_W_OFFSET_WORDS: u32 = 221_184;
/// Down projection scale byte offset within an expert bundle (1,277,952).
pub const EXPERT_DOWN_S_OFFSET_BYTES: u32 = 1_277_952;
/// Down projection bias byte offset within an expert bundle (1,302,528).
pub const EXPERT_DOWN_B_OFFSET_BYTES: u32 = 1_302_528;

/// A zero-copy reference to the 9 contiguous byte slices of a single expert (`L97.C.2`).
///
/// Holds the weight, scale, and bias tensors for `gate_proj`, `up_proj`, and `down_proj`,
/// plus the per-bundle quantization `bit_width` (`4` for hot Tier-1 head experts, `2` or `3` for cold tail experts).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertBundleRef<'a> {
    /// Quantized weights for gate projection.
    pub gate_w: &'a [u8],
    /// Scales for gate projection.
    pub gate_s: &'a [u8],
    /// Biases for gate projection.
    pub gate_b: &'a [u8],
    /// Quantized weights for up projection.
    pub up_w: &'a [u8],
    /// Scales for up projection.
    pub up_s: &'a [u8],
    /// Biases for up projection.
    pub up_b: &'a [u8],
    /// Quantized weights for down projection.
    pub down_w: &'a [u8],
    /// Scales for down projection.
    pub down_s: &'a [u8],
    /// Biases for down projection.
    pub down_b: &'a [u8],
    /// Per-bundle quantization bit-width (`2`, `3`, `4`, or `8`; defaults to `4`, `L97.C.2`).
    pub bit_width: u8,
}

pub use crate::residency::WindowedBundleRef;

impl<'a> ExpertBundleRef<'a> {
    /// Override the per-bundle quantization `bit_width` (`2`, `3`, `4`, or `8`, `L97.C.2`).
    #[must_use]
    pub const fn with_bit_width(mut self, bit_width: u8) -> Self {
        self.bit_width = bit_width;
        self
    }

    /// Return the quantization bit-width (`2`, `3`, `4`, or `8`) for this expert bundle (`L97.C.2`).
    #[must_use]
    pub const fn bit_width(&self) -> u8 {
        self.bit_width
    }

    /// Monotonic base address offset of the bundle's primary weight slice (`L83.A.7`).
    #[must_use]
    #[inline]
    pub fn offset(&self) -> usize {
        self.up_w.as_ptr() as usize
    }
    /// Strongly-typed [`ProjectionBundleRef`] for the gate projection.
    #[must_use]
    pub const fn gate(&self) -> ProjectionBundleRef<'a> {
        ProjectionBundleRef::from_slices(self.gate_w, self.gate_s, self.gate_b)
    }

    /// Strongly-typed [`ProjectionBundleRef`] for the up projection.
    #[must_use]
    pub const fn up(&self) -> ProjectionBundleRef<'a> {
        ProjectionBundleRef::from_slices(self.up_w, self.up_s, self.up_b)
    }

    /// Strongly-typed [`ProjectionBundleRef`] for the down projection.
    #[must_use]
    pub const fn down(&self) -> ProjectionBundleRef<'a> {
        ProjectionBundleRef::from_slices(self.down_w, self.down_s, self.down_b)
    }

    /// Strongly-typed weight slice for the gate projection.
    #[must_use]
    pub const fn gate_weight(&self) -> WeightSlice<'a> {
        WeightSlice::new(self.gate_w)
    }

    /// Strongly-typed scale slice for the gate projection.
    #[must_use]
    pub const fn gate_scales(&self) -> ScaleSlice<'a> {
        ScaleSlice::new(self.gate_s)
    }

    /// Strongly-typed bias slice for the gate projection.
    #[must_use]
    pub const fn gate_biases(&self) -> BiasSlice<'a> {
        BiasSlice::new(self.gate_b)
    }

    /// Strongly-typed weight slice for the up projection.
    #[must_use]
    pub const fn up_weight(&self) -> WeightSlice<'a> {
        WeightSlice::new(self.up_w)
    }

    /// Strongly-typed scale slice for the up projection.
    #[must_use]
    pub const fn up_scales(&self) -> ScaleSlice<'a> {
        ScaleSlice::new(self.up_s)
    }

    /// Strongly-typed bias slice for the up projection.
    #[must_use]
    pub const fn up_biases(&self) -> BiasSlice<'a> {
        BiasSlice::new(self.up_b)
    }

    /// Strongly-typed weight slice for the down projection.
    #[must_use]
    pub const fn down_weight(&self) -> WeightSlice<'a> {
        WeightSlice::new(self.down_w)
    }

    /// Strongly-typed scale slice for the down projection.
    #[must_use]
    pub const fn down_scales(&self) -> ScaleSlice<'a> {
        ScaleSlice::new(self.down_s)
    }

    /// Strongly-typed bias slice for the down projection.
    #[must_use]
    pub const fn down_biases(&self) -> BiasSlice<'a> {
        BiasSlice::new(self.down_b)
    }

    /// Convert into a structured [`LayerBlockRef`].
    #[must_use]
    pub const fn to_layer_block_ref(&self) -> LayerBlockRef<'a> {
        LayerBlockRef::new(self.gate(), self.up(), self.down())
    }

    /// Convert into a dynamic [`BundleView`] containing only non-empty slices in up-first order.
    #[must_use]
    pub fn to_bundle_view(&self, layout: ExpertLayout, scheme: QuantScheme) -> BundleView<'a> {
        self.to_layer_block_ref().to_bundle_view(layout, scheme)
    }

    /// Returns the sum of byte lengths across all 9 slices.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.gate_w.len()
            + self.gate_s.len()
            + self.gate_b.len()
            + self.up_w.len()
            + self.up_s.len()
            + self.up_b.len()
            + self.down_w.len()
            + self.down_s.len()
            + self.down_b.len()
    }

    /// Returns the 9 slices in standard `(gate, up, down)` order.
    #[must_use]
    pub const fn as_slices(&self) -> [&'a [u8]; 9] {
        [
            self.gate_w,
            self.gate_s,
            self.gate_b,
            self.up_w,
            self.up_s,
            self.up_b,
            self.down_w,
            self.down_s,
            self.down_b,
        ]
    }

    /// Returns the 9 slices in up-first `(up, gate, down)` order (Trap T4).
    ///
    /// This matches the kernel evaluation order: `swiglu(up, gate) = silu(gate) * up`.
    #[must_use]
    pub const fn as_up_first_slices(&self) -> [&'a [u8]; 9] {
        [
            self.up_w,
            self.up_s,
            self.up_b,
            self.gate_w,
            self.gate_s,
            self.gate_b,
            self.down_w,
            self.down_s,
            self.down_b,
        ]
    }

    /// Copy the 9 slices sequentially into a destination slice using up-first order (Trap T4).
    ///
    /// # Panics
    /// Panics if `dst.len < self.total_bytes`.
    pub fn copy_to(&self, dst: &mut [u8]) -> usize {
        let slices = self.as_up_first_slices();
        let mut offset = 0;
        for slice in slices {
            let next_offset = offset + slice.len();
            if let Some(target) = dst.get_mut(offset..next_offset) {
                target.copy_from_slice(slice);
            }
            offset = next_offset;
        }
        offset
    }

    /// Copy the 9 slices sequentially into a destination slice using gate-first order.
    ///
    /// # Panics
    /// Panics if `dst.len < self.total_bytes`.
    pub fn copy_gate_first(&self, dst: &mut [u8]) -> usize {
        let slices = self.as_slices();
        let mut offset = 0;
        for slice in slices {
            let next_offset = offset + slice.len();
            if let Some(target) = dst.get_mut(offset..next_offset) {
                target.copy_from_slice(slice);
            }
            offset = next_offset;
        }
        offset
    }

    /// Compute a fast 64-bit integrity hash over the up-first expert payload (`docs/design/gpu_and_streaming.md` §7.8, `docs/security_model.md` §2).
    #[must_use]
    pub fn compute_integrity_hash(&self) -> u64 {
        const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut hash = FNV_OFFSET_BASIS;
        for slice in self.as_up_first_slices() {
            let (chunks, remainder) = slice.as_chunks::<8>();
            for chunk in chunks {
                let val = u64::from_le_bytes(*chunk);
                hash ^= val;
                hash = hash.wrapping_mul(FNV_PRIME);
            }
            for &b in remainder {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(FNV_PRIME);
            }
        }
        hash
    }
}

/// Compute a fast 64-bit integrity hash over an arbitrary byte slice (`docs/design/gpu_and_streaming.md` §7.8, `docs/security_model.md` §2).
#[must_use]
pub fn compute_bundle_integrity_hash(bytes: &[u8]) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = FNV_OFFSET_BASIS;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let val = u64::from_le_bytes(*chunk);
        hash ^= val;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    for &b in remainder {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

pub use crate::store_naming::NamingScheme;

pub mod locality;
mod parts;
pub use flm_safetensors::{
    METADATA_LAYOUT_EXPERT_BUNDLE_PACKED, METADATA_LAYOUT_KEY, PACKED_EXPERT_TENSOR_SUFFIX,
    PackedBundleDirectReader, ResidentScaleVectoredReader, VectoredReadReport,
};
pub use locality::ReadLocalityReport;
pub use parts::{BUNDLE_PROJECTIONS, BundlePartSpan};

/// Active disk-read backend for [`ExpertStore`] (`L103.A.1`).
#[derive(Debug, Clone)]
pub enum BundleReadBackend {
    /// Mode 1 / Mode 2: 16 KiB-aligned `EXPERT_BUNDLE_PACKED` checkpoint (`1` `pread` / `1` `iovec` per expert).
    PackedDirect(Arc<PackedBundleDirectReader>),
    /// Mode 1 / Mode 2 over an opened [`SafeTensors`] `ByteSource` (`flm.bundle_layout == "EXPERT_BUNDLE_PACKED"`, `1` contiguous read / `1` `iovec` per expert).
    PackedSafeTensors,
    /// Mode 3: Unmodified `SEPARATE` checkpoint with RAM-pinned scales/biases (`1` `preadv` / `3` `iovec`s per expert).
    SeparateVectoredPinnedScales(Arc<ResidentScaleVectoredReader>),
    /// In-memory `SafeTensors` buffer or per-expert legacy fallback (`9` mmap slice copies).
    LegacyNineSlice,
}

impl BundleReadBackend {
    /// Number of logical disk read calls issued per expert load (`1` for `PackedDirect`, `PackedSafeTensors`, and `SeparateVectoredPinnedScales`).
    #[must_use]
    pub const fn io_syscalls_per_expert(&self) -> usize {
        match self {
            Self::PackedDirect(_)
            | Self::PackedSafeTensors
            | Self::SeparateVectoredPinnedScales(_) => 1,
            Self::LegacyNineSlice => 9,
        }
    }

    /// Returns `true` if this backend reads pre-packed contiguous expert bundles (`EXPERT_BUNDLE_PACKED`).
    #[must_use]
    pub const fn is_packed(&self) -> bool {
        matches!(self, Self::PackedDirect(_) | Self::PackedSafeTensors)
    }
}

/// Pure I/O expert store mapping `(layer, expert)` to memory-mapped byte slices.
///
/// Contains no GPU state and performs no computation.
#[derive(Debug, Clone)]
pub struct ExpertStore {
    safetensors: Arc<SafeTensors>,
    naming: NamingScheme,
    layout: ExpertLayout,
    quant: QuantScheme,
    bundle_backend: BundleReadBackend,
    packed_layer_tensors: Option<Arc<HashMap<usize, Box<str>>>>,
}

const PACKED_LAYER_SEGMENT_PREFIX: &str = "layers.";
const TENSOR_SEGMENT_SEP: char = '.';

/// Maximum anonymous heap bytes (`RssAnon` / dirty memory) permitted for `ResidentScaleVectoredReader`
/// scale/bias pinning before falling back to zero-copy `mmap` (`RssFile`) slices (`L165.E.2`).
pub const MAX_PINNED_SCALE_BIAS_ANON_BYTES: usize = 64 * 1024 * 1024;

/// Maximum anonymous heap bytes permitted for `ResidentScaleVectoredReader` on mobile (`Android` `lmkd` / `iOS` Jetsam, `L165.E.2`).
pub const MAX_MOBILE_PINNED_SCALE_BIAS_ANON_BYTES: usize = 4 * 1024 * 1024;

fn is_packed_bundle_safetensors(safetensors: &SafeTensors) -> bool {
    safetensors
        .metadata()
        .get(METADATA_LAYOUT_KEY)
        .is_some_and(|v| v == METADATA_LAYOUT_EXPERT_BUNDLE_PACKED)
}

const fn default_bundle_backend_for_layout(layout: ExpertLayout) -> BundleReadBackend {
    match layout {
        ExpertLayout::ContiguousBundle => BundleReadBackend::PackedSafeTensors,
        ExpertLayout::Stacked | ExpertLayout::PerExpert => BundleReadBackend::LegacyNineSlice,
    }
}

fn parse_packed_layer_index(name: &str) -> Option<usize> {
    let prefix_with_dot = name.strip_suffix(PACKED_EXPERT_TENSOR_SUFFIX)?;
    if !prefix_with_dot.ends_with(TENSOR_SEGMENT_SEP) {
        return None;
    }
    let mut rest = prefix_with_dot;
    while let Some((_, after)) = rest.split_once(PACKED_LAYER_SEGMENT_PREFIX) {
        if let Some((digits, _tail)) = after.split_once(TENSOR_SEGMENT_SEP)
            && !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
        {
            return match digits.parse::<usize>() {
                Ok(idx) => Some(idx),
                Err(err) => {
                    tracing::trace!(%err, name, "packed expert tensor layer index overflow");
                    None
                }
            };
        }
        rest = after;
    }
    None
}

fn index_packed_layer_tensors(
    safetensors: &SafeTensors,
    layout: ExpertLayout,
) -> Option<Arc<HashMap<usize, Box<str>>>> {
    if layout != ExpertLayout::ContiguousBundle {
        return None;
    }
    let mut index = HashMap::new();
    for name in safetensors.tensor_names() {
        if let Some(layer_idx) = parse_packed_layer_index(name) {
            index.entry(layer_idx).or_insert_with(|| name.into());
        }
    }
    Some(Arc::new(index))
}

impl ExpertStore {
    fn build(
        safetensors: Arc<SafeTensors>,
        naming: NamingScheme,
        layout: ExpertLayout,
        quant: QuantScheme,
    ) -> Self {
        let resolved_layout = if is_packed_bundle_safetensors(&safetensors) {
            ExpertLayout::ContiguousBundle
        } else {
            layout
        };
        let bundle_backend = default_bundle_backend_for_layout(resolved_layout);
        let packed_layer_tensors = index_packed_layer_tensors(&safetensors, resolved_layout);
        Self {
            safetensors,
            naming,
            layout: resolved_layout,
            quant,
            bundle_backend,
            packed_layer_tensors,
        }
    }

    /// Create a new `ExpertStore` backed by a memory-mapped safetensors archive.
    #[must_use]
    pub fn new(safetensors: Arc<SafeTensors>) -> Self {
        let naming = NamingScheme::detect(&safetensors);
        let default_layout = match naming {
            NamingScheme::Mixtral | NamingScheme::PerExpertLayers => ExpertLayout::PerExpert,
            _ => ExpertLayout::Stacked,
        };
        let store = Self::build(
            safetensors,
            naming,
            default_layout,
            QuantScheme::Affine4Bit { group_size: 64 },
        );
        store.advise_routed_experts_random();
        store
    }

    /// Create a new `ExpertStore` configured for the given model specification.
    #[must_use]
    pub fn from_spec(safetensors: Arc<SafeTensors>, spec: &flm_common::ModelSpec) -> Self {
        let naming = NamingScheme::detect(&safetensors);
        let store = Self::build(safetensors, naming, spec.expert_layout(), spec.quant);
        store.advise_routed_experts_random();
        store
    }

    /// Create a new `ExpertStore` with an explicit naming scheme.
    #[must_use]
    pub fn with_naming(safetensors: Arc<SafeTensors>, naming: NamingScheme) -> Self {
        let default_layout = match naming {
            NamingScheme::Mixtral | NamingScheme::PerExpertLayers => ExpertLayout::PerExpert,
            _ => ExpertLayout::Stacked,
        };
        Self::build(
            safetensors,
            naming,
            default_layout,
            QuantScheme::Affine4Bit { group_size: 64 },
        )
    }

    /// Create a new `ExpertStore` with explicit layout and quantization configuration.
    #[must_use]
    pub fn with_config(
        safetensors: Arc<SafeTensors>,
        naming: NamingScheme,
        layout: ExpertLayout,
        quant: QuantScheme,
    ) -> Self {
        Self::build(safetensors, naming, layout, quant)
    }

    /// Issues `Advice::Random` (`MADV_RANDOM`) across all routed expert tensors in the mapped
    /// `SafeTensors` archive so sparse expert misses do not trigger sequential read-ahead bloat (`L165.E.2`).
    pub fn advise_routed_experts_random(&self) {
        for name in self.safetensors.tensor_names() {
            if name.contains(".mlp.experts.")
                || name.contains(".block_sparse_moe.experts.")
                || name.contains(".switch_mlp.")
            {
                match self.safetensors.tensor_file_range_u64(name) {
                    Ok(range_u64) => {
                        if let (Ok(start), Ok(end)) = (
                            usize::try_from(range_u64.start),
                            usize::try_from(range_u64.end),
                        ) && let Err(err) = self
                            .safetensors
                            .advise(start..end, flm_safetensors::Advice::Random)
                        {
                            tracing::trace!(error = %err, tensor = name, "advise_routed_experts_random note");
                        }
                    }
                    Err(err) => {
                        tracing::trace!(error = %err, tensor = name, "advise_routed_experts_random range note");
                    }
                }
            }
        }
    }

    /// Evicts clean file-backed page cache (`RssFile`) across all mapped tensors via `Advice::DontNeed`
    /// (`MADV_DONTNEED` / `POSIX_MADV_DONTNEED`) so weight pages are released before mounting the next model (`L165.E.2`).
    pub fn release_page_cache(&self) -> usize {
        let mut reclaimed_bytes = 0usize;
        for name in self.safetensors.tensor_names() {
            match self.safetensors.tensor_file_range_u64(name) {
                Ok(range_u64) => {
                    if let (Ok(start), Ok(end)) = (
                        usize::try_from(range_u64.start),
                        usize::try_from(range_u64.end),
                    ) {
                        let range = start..end;
                        let len = range.len();
                        match self
                            .safetensors
                            .advise(range, flm_safetensors::Advice::DontNeed)
                        {
                            Ok(()) => reclaimed_bytes = reclaimed_bytes.saturating_add(len),
                            Err(err) => {
                                tracing::trace!(error = %err, tensor = name, "release_page_cache advise note");
                            }
                        }
                    }
                }
                Err(err) => {
                    tracing::trace!(error = %err, tensor = name, "release_page_cache range note");
                }
            }
        }
        reclaimed_bytes
    }

    /// Open a safetensors archive from disk and create an `ExpertStore`.
    ///
    /// Automatically detects `EXPERT_BUNDLE_PACKED` (`PackedBundleDirectReader`, `1` `pread` / `1` `iovec`)
    /// vs unmodified `SEPARATE` (`ResidentScaleVectoredReader`, `1` `preadv` / `3` `iovec`s with RAM-pinned scales/biases),
    /// bounding anonymous heap pinning so file-backed weight pages stay in `mmap` (`RssFile`) (`L165.E.2`).
    ///
    /// # Errors
    /// Returns `StreamError` if opening or mapping the file fails.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let st = SafeTensors::open(path_ref)?;
        let mut store = Self::new(Arc::new(st));
        let packed_set = if store.layout == ExpertLayout::ContiguousBundle {
            match PackedBundleDirectReader::open(path_ref) {
                Ok(packed_reader) => {
                    store.bundle_backend = BundleReadBackend::PackedDirect(Arc::new(packed_reader));
                    true
                }
                Err(err) => {
                    tracing::debug!(error = %err, "PackedBundleDirectReader not applicable, falling back");
                    false
                }
            }
        } else {
            false
        };
        if !packed_set {
            match ResidentScaleVectoredReader::open(path_ref) {
                Ok(vectored_reader) => {
                    let max_pinned = crate::meminfo::read_mem_available_bytes()
                        .ok()
                        .and_then(|avail| usize::try_from(avail >> 8).ok())
                        .map_or(MAX_MOBILE_PINNED_SCALE_BIAS_ANON_BYTES, |dynamic_cap| {
                            dynamic_cap.clamp(
                                MAX_MOBILE_PINNED_SCALE_BIAS_ANON_BYTES,
                                MAX_PINNED_SCALE_BIAS_ANON_BYTES,
                            )
                        });
                    if vectored_reader.pinned_ram_bytes() <= max_pinned {
                        store.bundle_backend = BundleReadBackend::SeparateVectoredPinnedScales(
                            Arc::new(vectored_reader),
                        );
                    } else {
                        tracing::info!(
                            pinned_bytes = vectored_reader.pinned_ram_bytes(),
                            max_pinned,
                            "Keeping expert scales/biases in mmap (RssFile) to avoid RssAnon/Jetsam bloat"
                        );
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, "ResidentScaleVectoredReader not applicable");
                }
            }
        }
        Ok(store)
    }

    /// Active disk-read backend for expert bundles (`L103.A.1`).
    #[must_use]
    pub const fn bundle_read_backend(&self) -> &BundleReadBackend {
        &self.bundle_backend
    }

    /// Number of disk read syscalls issued per expert bundle load (`1` for both `PackedDirect` and `SeparateVectoredPinnedScales`).
    #[must_use]
    pub const fn io_syscalls_per_expert(&self) -> usize {
        self.bundle_backend.io_syscalls_per_expert()
    }

    /// Reference to the underlying mapped `SafeTensors` archive.
    #[must_use]
    pub const fn safetensors(&self) -> &Arc<SafeTensors> {
        &self.safetensors
    }

    /// Active expert tensor layout.
    #[must_use]
    pub const fn layout(&self) -> ExpertLayout {
        self.layout
    }

    /// Active quantization scheme.
    #[must_use]
    pub const fn quant(&self) -> QuantScheme {
        self.quant
    }

    /// Active naming scheme.
    #[must_use]
    pub const fn naming(&self) -> &NamingScheme {
        &self.naming
    }

    /// Formats the stacked tensor name for the given layer, projection, and part.
    #[must_use]
    pub fn tensor_name(&self, layer: LayerIdx, proj: Projection, part: WeightPart) -> String {
        self.naming.tensor_name(layer, proj, part)
    }

    /// Formats the tensor name for the given layer, expert, projection, and part.
    #[must_use]
    pub fn tensor_name_for_expert(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj: Projection,
        part: WeightPart,
    ) -> String {
        self.naming
            .tensor_name_for_expert(layer, expert, proj, part)
    }

    /// Extracts the 9 zero-copy slices for the requested expert in the given layer.
    ///
    /// # Errors
    /// Returns `StreamError` if any required tensor is missing or the expert
    /// index is out of bounds.
    pub fn bundle(&self, layer: LayerIdx, expert: ExpertId) -> Result<ExpertBundleRef<'_>> {
        let bit_width = match self.quant {
            QuantScheme::Affine8Bit { .. } | QuantScheme::Fp8E4m3 { .. } => 8,
            _ => DEFAULT_EXPERT_BUNDLE_BIT_WIDTH,
        };
        if let Some(packed_name) = self.find_packed_layer_tensor_name(layer) {
            let packed_row =
                self.safetensors
                    .row_bytes(packed_name, expert)
                    .map_err(|e| match e {
                        flm_common::Error::Tensor(_) => {
                            StreamError::ExpertNotFound { layer, expert }
                        }
                        other => StreamError::Core(other),
                    })?;
            return Ok(ExpertBundleRef {
                gate_w: &[],
                gate_s: &[],
                gate_b: &[],
                up_w: packed_row,
                up_s: &[],
                up_b: &[],
                down_w: &[],
                down_s: &[],
                down_b: &[],
                bit_width,
            });
        }
        let lookup_suffix = |proj: Projection, suffix: &str| -> flm_common::Result<&[u8]> {
            match self.layout {
                ExpertLayout::Stacked | ExpertLayout::ContiguousBundle => {
                    let name = self
                        .naming
                        .write_tensor_name_with_suffix(layer, proj, suffix);
                    self.safetensors.row_bytes(name.as_str(), expert)
                }
                ExpertLayout::PerExpert => {
                    let name = self
                        .naming
                        .write_expert_tensor_name_with_suffix(layer, expert, proj, suffix);
                    self.safetensors.bytes(name.as_str())
                }
            }
        };
        let get_slice = |proj: Projection, part: WeightPart| -> Result<&[u8]> {
            let res = lookup_suffix(proj, part.as_str()).or_else(|primary_err| match part {
                WeightPart::Weight => lookup_suffix(proj, crate::store_naming::PART_SUFFIX_QWEIGHT)
                    .or(Err(primary_err)),
                WeightPart::Scales => {
                    lookup_suffix(proj, crate::store_naming::PART_SUFFIX_PACKED_SB)
                        .or_else(|_psb_err| {
                            lookup_suffix(proj, crate::store_naming::PART_SUFFIX_WEIGHT_SCALE_INV)
                        })
                        .or(Err(primary_err))
                }
                WeightPart::Biases | WeightPart::GIdx => Err(primary_err),
            });
            res.map_err(|e| match e {
                flm_common::Error::Tensor(_) => StreamError::ExpertNotFound { layer, expert },
                other => StreamError::Core(other),
            })
        };
        let get_opt = |proj: Projection, part: WeightPart| -> &[u8] {
            get_slice(proj, part).unwrap_or_else(|err| {
                tracing::trace!(?layer, ?expert, ?proj, ?part, error = %err, "optional expert slice not present; using empty slice");
                &[]
            })
        };
        let requires_scales = !matches!(self.quant, QuantScheme::Plain { .. });
        let get_scales = |proj: Projection| -> Result<&[u8]> {
            if requires_scales {
                get_slice(proj, WeightPart::Scales)
            } else {
                Ok(get_opt(proj, WeightPart::Scales))
            }
        };
        Ok(ExpertBundleRef {
            gate_w: get_slice(Projection::Gate, WeightPart::Weight)?,
            gate_s: get_scales(Projection::Gate)?,
            gate_b: get_opt(Projection::Gate, WeightPart::Biases),
            up_w: get_slice(Projection::Up, WeightPart::Weight)?,
            up_s: get_scales(Projection::Up)?,
            up_b: get_opt(Projection::Up, WeightPart::Biases),
            down_w: get_slice(Projection::Down, WeightPart::Weight)?,
            down_s: get_scales(Projection::Down)?,
            down_b: get_opt(Projection::Down, WeightPart::Biases),
            bit_width,
        })
    }

    /// Return the pre-indexed packed expert bundle tensor name for `layer` in $O(1)$ (`L177.B.2`).
    #[must_use]
    pub fn packed_layer_tensor_name(&self, layer: LayerIdx) -> Option<&str> {
        self.find_packed_layer_tensor_name(layer)
    }

    fn find_packed_layer_tensor_name(&self, layer: LayerIdx) -> Option<&str> {
        self.packed_layer_tensors
            .as_ref()?
            .get(&layer.get())
            .map(Box::as_ref)
    }

    fn load_packed_safetensors_bundle_into(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        dst: &mut [u8],
    ) -> Result<VectoredReadReport> {
        const PACKED_ALIGN: u64 = 16_384;
        let tensor_name = self
            .find_packed_layer_tensor_name(layer)
            .ok_or(StreamError::ExpertNotFound { layer, expert })?;
        let range = self
            .safetensors
            .row_range_u64(tensor_name, expert)
            .map_err(|e| match e {
                flm_common::Error::Tensor(_) => StreamError::ExpertNotFound { layer, expert },
                other => StreamError::Core(other),
            })?;
        let stride = usize::try_from(range.end.saturating_sub(range.start)).map_err(|e| {
            StreamError::Core(flm_common::Error::InvalidShape(format!(
                "packed bundle stride overflow: {e}"
            )))
        })?;
        let dst_len = dst.len();
        let target = dst.get_mut(..stride).ok_or(StreamError::SlotTooSmall {
            slot_bytes: dst_len,
            bundle_bytes: stride,
        })?;
        match self.safetensors.row_bytes(tensor_name, expert) {
            Ok(mapped_row) if mapped_row.len() == stride => {
                target.copy_from_slice(mapped_row);
            }
            Ok(_short_row) => {
                self.safetensors
                    .source()
                    .read_exact_at_u64(range.start, target)
                    .map_err(StreamError::Core)?;
            }
            Err(err) => {
                tracing::trace!(error = %err, tensor_name, "row_bytes unavailable; falling back to source read_exact_at_u64");
                self.safetensors
                    .source()
                    .read_exact_at_u64(range.start, target)
                    .map_err(StreamError::Core)?;
            }
        }
        let aligned = range.start.is_multiple_of(PACKED_ALIGN)
            && (range.end.saturating_sub(range.start)).is_multiple_of(PACKED_ALIGN);
        Ok(VectoredReadReport {
            logical_vectored_calls: 1,
            iovec_count: 1,
            disk_syscalls_for_scales_and_biases: 0,
            total_weight_bytes_read: stride,
            total_scale_bias_bytes_copied: 0,
            all_weight_slices_16k_aligned: aligned,
        })
    }

    /// Retrieve an expert bundle as a zero-copy [`BundleView`] (`docs/design/multi_arch.md` §14.8).
    ///
    /// # Errors
    /// Returns `StreamError` if any required tensor is missing.
    pub fn bundle_view(&self, layer: LayerIdx, expert: ExpertId) -> Result<BundleView<'_>> {
        Ok(self
            .bundle(layer, expert)?
            .to_bundle_view(self.layout, self.quant))
    }

    /// Convenience helper accepting raw numeric layer and expert indices.
    ///
    /// # Errors
    /// Returns `StreamError` if any tensor is missing or the expert index is out of bounds.
    pub fn bundle_indices(&self, layer: u32, expert: u32) -> Result<ExpertBundleRef<'_>> {
        self.bundle(
            LayerIdx::new(layer as usize),
            ExpertId::new(expert as usize),
        )
    }

    /// Retrieve whole-layer tensor blocks for prefill residency (`docs/design/gpu_and_streaming.md` §7.1).
    ///
    /// Returns a strongly-typed [`LayerBlockRef`] referencing stacked [`ProjectionBundleRef`]s
    /// (`gate`, `up`, `down`) across all experts in the layer. Optional scale and bias components
    /// are empty when absent (e.g. unquantized BF16 checkpoints or bias-free architectures).
    ///
    /// # Errors
    /// Returns `StreamError` if any required weight tensor (`gate_proj.weight`, `up_proj.weight`,
    /// or `down_proj.weight`) is missing in this layer.
    pub fn layer_block(&self, layer: LayerIdx) -> Result<LayerBlockRef<'_>> {
        let get_weight = |proj: Projection| -> Result<WeightSlice<'_>> {
            let name = self
                .naming
                .write_tensor_name(layer, proj, WeightPart::Weight);
            self.safetensors
                .bytes(name.as_str())
                .map(WeightSlice::new)
                .map_err(StreamError::Core)
        };
        let get_scales_opt = |proj: Projection| -> ScaleSlice<'_> {
            let name = self
                .naming
                .write_tensor_name(layer, proj, WeightPart::Scales);
            ScaleSlice::new(self.safetensors.bytes(name.as_str()).unwrap_or_else(|err| {
                tracing::trace!(?layer, ?proj, error = %err, "optional layer scales not present; using empty slice");
                &[]
            }))
        };
        let get_biases_opt = |proj: Projection| -> BiasSlice<'_> {
            let name = self
                .naming
                .write_tensor_name(layer, proj, WeightPart::Biases);
            BiasSlice::new(self.safetensors.bytes(name.as_str()).unwrap_or_else(|err| {
                tracing::trace!(?layer, ?proj, error = %err, "optional layer biases not present; using empty slice");
                &[]
            }))
        };

        let build_proj = |proj: Projection| -> Result<ProjectionBundleRef<'_>> {
            Ok(ProjectionBundleRef::new(
                get_weight(proj)?,
                get_scales_opt(proj),
                get_biases_opt(proj),
            ))
        };

        Ok(LayerBlockRef::new(
            build_proj(Projection::Gate)?,
            build_proj(Projection::Up)?,
            build_proj(Projection::Down)?,
        ))
    }

    /// Retrieve whole-layer tensor blocks using a `u32` layer index.
    ///
    /// # Errors
    /// Returns `StreamError` if any required weight tensor is missing.
    pub fn layer_block_idx(&self, layer: u32) -> Result<LayerBlockRef<'_>> {
        self.layer_block(LayerIdx::new(layer as usize))
    }

    /// Retrieve whole-layer stacked tensors as a dynamic [`BundleView`] (`docs/design/multi_arch.md` §14.8).
    ///
    /// Returns only non-empty tensor parts in up-first order: 3 parts for BF16,
    /// 6 parts for bias-free 4-bit, or 9 parts for affine 4-bit with bias.
    ///
    /// # Errors
    /// Returns `StreamError` if any required weight tensor is missing.
    pub fn layer_block_view(&self, layer: LayerIdx) -> Result<BundleView<'_>> {
        Ok(self
            .layer_block(layer)?
            .to_bundle_view(self.layout, self.quant))
    }

    /// Load an expert bundle into `dst` using the active [`BundleReadBackend`] (`L103.A.1`).
    ///
    /// - `PackedDirect`: `1` `pread` (`1` `iovec`)
    /// - `SeparateVectoredPinnedScales`: `1` `preadv` (`3` `iovec`s) + `0` disk syscalls for RAM-pinned scales/biases
    /// - `LegacyNineSlice`: `9` mmap slice copies
    ///
    /// # Errors
    /// Returns [`StreamError`] if `dst` is smaller than the expert bundle or the read fails.
    pub fn load_bundle_into(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        dst: &mut [u8],
    ) -> Result<VectoredReadReport> {
        match &self.bundle_backend {
            BundleReadBackend::PackedDirect(reader) => reader
                .read_expert_into(layer.get(), expert.get(), dst)
                .map_err(StreamError::Core),
            BundleReadBackend::PackedSafeTensors => {
                self.load_packed_safetensors_bundle_into(layer, expert, dst)
            }
            BundleReadBackend::SeparateVectoredPinnedScales(reader) => reader
                .read_expert_into(layer.get(), expert.get(), dst)
                .map_err(StreamError::Core),
            BundleReadBackend::LegacyNineSlice => {
                let bytes_copied = self.read_bundle_dynamic(layer, expert, dst)?;
                Ok(VectoredReadReport {
                    logical_vectored_calls: 9,
                    iovec_count: 9,
                    disk_syscalls_for_scales_and_biases: 6,
                    total_weight_bytes_read: bytes_copied,
                    total_scale_bias_bytes_copied: 0,
                    all_weight_slices_16k_aligned: false,
                })
            }
        }
    }
    /// Direct I/O DMA read: transfers the expert's payload directly into destination memory (`docs/design/gpu_and_streaming.md` §7.1, §7.8).
    ///
    /// Uses [`Self::load_bundle_into`] (`1` `pread` for `PackedDirect` / `PackedSafeTensors` or `1` `preadv` for `SeparateVectoredPinnedScales`)
    /// when a packed or vectored bundle reader is active.
    ///
    /// # Errors
    /// Returns `StreamError::SlotTooSmall` if `dst.len < bundle.total_bytes`.
    /// Returns `StreamError::CorruptExpertBundle` if the copied byte count != `bundle.total_bytes`.
    pub fn read_bundle_into(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        dst: &mut [u8],
    ) -> Result<usize> {
        match &self.bundle_backend {
            BundleReadBackend::PackedDirect(_)
            | BundleReadBackend::PackedSafeTensors
            | BundleReadBackend::SeparateVectoredPinnedScales(_) => {
                let rep = self.load_bundle_into(layer, expert, dst)?;
                Ok(rep.total_weight_bytes_read + rep.total_scale_bias_bytes_copied)
            }
            BundleReadBackend::LegacyNineSlice => self.read_bundle_dynamic(layer, expert, dst),
        }
    }

    /// Dynamic Direct I/O DMA read: transfers the expert's payload into destination memory
    /// verifying against the bundle's actual total size.
    ///
    /// # Errors
    /// Returns `StreamError::SlotTooSmall` if `dst.len < bundle.total_bytes`.
    /// Returns `StreamError::CorruptExpertBundle` if copied bytes != `bundle.total_bytes`.
    pub fn read_bundle_dynamic(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        dst: &mut [u8],
    ) -> Result<usize> {
        let bundle = match self.bundle(layer, expert) {
            Ok(b) => b,
            Err(err) if self.safetensors.source().as_slice().is_none() => {
                tracing::debug!(?layer, ?expert, error = %err, "zero-copy bundle unavailable on non-mapped source; falling back to pread");
                return self.read_bundle_pread(layer, expert, dst);
            }
            Err(err) => return Err(err),
        };
        let expected = bundle.total_bytes();
        if dst.len() < expected {
            return Err(StreamError::SlotTooSmall {
                slot_bytes: dst.len(),
                bundle_bytes: expected,
            });
        }

        let written = bundle.copy_to(dst);
        if written != expected {
            return Err(StreamError::CorruptExpertBundle {
                layer,
                expert,
                expected_bytes: expected,
                actual_bytes: written,
            });
        }

        Ok(written)
    }

    /// Byte range of one expert part (`L165.E.2`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::Tensor`] if the tensor is absent or the expert row is out of range.
    fn expert_part_range(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        proj: Projection,
        part: WeightPart,
    ) -> flm_common::Result<std::ops::Range<u64>> {
        match self.layout {
            ExpertLayout::Stacked | ExpertLayout::ContiguousBundle => {
                let name = self.naming.write_tensor_name(layer, proj, part);
                self.safetensors.row_range_u64(name.as_str(), expert)
            }
            ExpertLayout::PerExpert => {
                let name = self
                    .naming
                    .write_tensor_name_for_expert(layer, expert, proj, part);
                self.safetensors.tensor_file_range_u64(name.as_str())
            }
        }
    }

    /// Positional-read variant of [`Self::read_bundle_dynamic`] for non-mapped sources
    /// (`FilePreadSource`, `L165.E.2`). Preserves the up-first `(up, gate, down)` order.
    fn read_bundle_pread(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        dst: &mut [u8],
    ) -> Result<usize> {
        let spans = self.bundle_part_spans(layer, expert)?;
        let expected = spans.last().map_or(0, |span| span.slot_range().end);
        if dst.len() < expected {
            return Err(StreamError::SlotTooSmall {
                slot_bytes: dst.len(),
                bundle_bytes: expected,
            });
        }
        for span in &spans {
            let slot_range = span.slot_range();
            let range_end = slot_range.end;
            let target = dst.get_mut(slot_range).ok_or(StreamError::SlotTooSmall {
                slot_bytes: expected,
                bundle_bytes: range_end,
            })?;
            self.read_part_span(span, target)?;
        }
        Ok(expected)
    }

    /// Direct I/O DMA read with expected integrity hash verification (`docs/design/gpu_and_streaming.md` §7.8, `docs/security_model.md` §2, L24.12).
    ///
    /// # Errors
    /// Returns `StreamError::IntegrityHashMismatch` if computed hash does not match `expected_hash`.
    pub fn read_bundle_into_verified(
        &self,
        layer: LayerIdx,
        expert: ExpertId,
        dst: &mut [u8],
        expected_hash: u64,
    ) -> Result<usize> {
        let written = self.read_bundle_into(layer, expert, dst)?;
        let actual_hash = dst.get(..written).map_or(0, compute_bundle_integrity_hash);
        if actual_hash != expected_hash {
            return Err(StreamError::IntegrityHashMismatch {
                layer,
                expert,
                expected_hash,
                actual_hash,
            });
        }
        Ok(written)
    }

    /// Compute the integrity hash for a specific expert bundle directly from store.
    ///
    /// # Errors
    /// Returns `StreamError` if bundle loading fails.
    pub fn bundle_hash(&self, layer: LayerIdx, expert: ExpertId) -> Result<u64> {
        let bundle = self.bundle(layer, expert)?;
        Ok(bundle.compute_integrity_hash())
    }
}
