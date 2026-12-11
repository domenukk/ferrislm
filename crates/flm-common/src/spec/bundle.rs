//! Zero-copy tensor slice newtypes and structured bundle views for expert and layer weights.
//!
//! Enforces strong typing for weight, scale, and bias slices (`WeightSlice`, `ScaleSlice`,
//! `BiasSlice`), grouped projections (`ProjectionBundleRef`), whole-layer stacked blocks
//! (`LayerBlockRef`), and dynamic quantization-aware views (`BundleView`).

use serde::{Deserialize, Serialize};

use super::{ExpertLayout, QuantScheme};

/// Projection identifier within an `MoE` or gated feed-forward block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Projection {
    /// Up projection (`up_proj`).
    Up,
    /// Gate projection (`gate_proj`).
    Gate,
    /// Down projection (`down_proj`).
    Down,
}

impl Projection {
    /// Canonical safetensors name segment for this projection.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Up => "up_proj",
            Self::Gate => "gate_proj",
            Self::Down => "down_proj",
        }
    }
}

/// Zero-copy slice of weight bytes (e.g. packed 4-bit nibbles, BF16, FP16, FP32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WeightSlice<'a>(pub &'a [u8]);

impl<'a> WeightSlice<'a> {
    /// Wrap a raw byte slice as a `WeightSlice`.
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    /// Underlying byte slice.
    #[must_use]
    pub const fn as_bytes(self) -> &'a [u8] {
        self.0
    }

    /// Byte length of the weight slice.
    #[must_use]
    pub const fn len(self) -> usize {
        self.0.len()
    }

    /// Whether the weight slice is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0.is_empty()
    }
}

impl std::ops::Deref for WeightSlice<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl AsRef<[u8]> for WeightSlice<'_> {
    fn as_ref(&self) -> &[u8] {
        self.0
    }
}

impl<'a> From<&'a [u8]> for WeightSlice<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }
}

/// Zero-copy slice of quantization scale bytes (empty when unquantized).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScaleSlice<'a>(pub &'a [u8]);

impl<'a> ScaleSlice<'a> {
    /// Wrap a raw byte slice as a `ScaleSlice`.
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    /// Underlying byte slice.
    #[must_use]
    pub const fn as_bytes(self) -> &'a [u8] {
        self.0
    }

    /// Byte length of the scale slice.
    #[must_use]
    pub const fn len(self) -> usize {
        self.0.len()
    }

    /// Whether the scale slice is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0.is_empty()
    }
}

impl std::ops::Deref for ScaleSlice<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl AsRef<[u8]> for ScaleSlice<'_> {
    fn as_ref(&self) -> &[u8] {
        self.0
    }
}

impl<'a> From<&'a [u8]> for ScaleSlice<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }
}

/// Zero-copy slice of quantization bias or zero-point bytes (empty when absent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BiasSlice<'a>(pub &'a [u8]);

impl<'a> BiasSlice<'a> {
    /// Wrap a raw byte slice as a `BiasSlice`.
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    /// Underlying byte slice.
    #[must_use]
    pub const fn as_bytes(self) -> &'a [u8] {
        self.0
    }

    /// Byte length of the bias slice.
    #[must_use]
    pub const fn len(self) -> usize {
        self.0.len()
    }

    /// Whether the bias slice is empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0.is_empty()
    }
}

impl std::ops::Deref for BiasSlice<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl AsRef<[u8]> for BiasSlice<'_> {
    fn as_ref(&self) -> &[u8] {
        self.0
    }
}

impl<'a> From<&'a [u8]> for BiasSlice<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }
}

/// Zero-copy reference to the weight, scale, and bias slices of a single projection (`gate`, `up`, or `down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ProjectionBundleRef<'a> {
    /// Quantized or full-precision weight bytes.
    pub weight: WeightSlice<'a>,
    /// Quantization scales (empty slice when unquantized).
    pub scales: ScaleSlice<'a>,
    /// Quantization biases / zero-points (empty slice when absent).
    pub biases: BiasSlice<'a>,
}

impl<'a> ProjectionBundleRef<'a> {
    /// Construct a new `ProjectionBundleRef` from typed slices.
    #[must_use]
    pub const fn new(
        weight: WeightSlice<'a>,
        scales: ScaleSlice<'a>,
        biases: BiasSlice<'a>,
    ) -> Self {
        Self {
            weight,
            scales,
            biases,
        }
    }

    /// Construct a new `ProjectionBundleRef` from raw byte slices.
    #[must_use]
    pub const fn from_slices(weight: &'a [u8], scales: &'a [u8], biases: &'a [u8]) -> Self {
        Self {
            weight: WeightSlice(weight),
            scales: ScaleSlice(scales),
            biases: BiasSlice(biases),
        }
    }

    /// Total byte length across weight, scale, and bias slices.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.weight.len() + self.scales.len() + self.biases.len()
    }

    /// Returns the 3 component slices `[weight, scales, biases]`.
    #[must_use]
    pub const fn as_slices(&self) -> [&'a [u8]; 3] {
        [
            self.weight.as_bytes(),
            self.scales.as_bytes(),
            self.biases.as_bytes(),
        ]
    }

    /// Count of non-empty component slices in this projection (1, 2, or 3).
    #[must_use]
    pub const fn non_empty_part_count(&self) -> usize {
        let mut count = 0usize;
        if !self.weight.is_empty() {
            count += 1;
        }
        if !self.scales.is_empty() {
            count += 1;
        }
        if !self.biases.is_empty() {
            count += 1;
        }
        count
    }

    /// Append non-empty component slices to `dst`.
    pub fn push_non_empty_parts(&self, dst: &mut Vec<&'a [u8]>) {
        if !self.weight.is_empty() {
            dst.push(self.weight.as_bytes());
        }
        if !self.scales.is_empty() {
            dst.push(self.scales.as_bytes());
        }
        if !self.biases.is_empty() {
            dst.push(self.biases.as_bytes());
        }
    }
}

/// Zero-copy reference to whole-layer stacked MoE projection tensors for prefill residency (`docs/design/gpu_and_streaming.md` §7.1).
///
/// Replaces untyped `[&[u8]; 9]` arrays with strongly-typed [`ProjectionBundleRef`]s for
/// `gate`, `up`, and `down` projections across all experts in a layer.
/// Optional scale and bias components are empty when absent (e.g. unquantized BF16 checkpoints
/// or bias-free architectures).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayerBlockRef<'a> {
    /// Gate projection stacked tensors (`gate_proj`).
    pub gate: ProjectionBundleRef<'a>,
    /// Up projection stacked tensors (`up_proj`).
    pub up: ProjectionBundleRef<'a>,
    /// Down projection stacked tensors (`down_proj`).
    pub down: ProjectionBundleRef<'a>,
}

impl<'a> LayerBlockRef<'a> {
    /// Construct a new `LayerBlockRef`.
    #[must_use]
    pub const fn new(
        gate: ProjectionBundleRef<'a>,
        up: ProjectionBundleRef<'a>,
        down: ProjectionBundleRef<'a>,
    ) -> Self {
        Self { gate, up, down }
    }

    /// Gate projection weight slice (`gate_proj.weight`).
    #[must_use]
    pub const fn gate_w(&self) -> WeightSlice<'a> {
        self.gate.weight
    }

    /// Gate projection scale slice (`gate_proj.scales`).
    #[must_use]
    pub const fn gate_s(&self) -> ScaleSlice<'a> {
        self.gate.scales
    }

    /// Gate projection bias slice (`gate_proj.biases`).
    #[must_use]
    pub const fn gate_b(&self) -> BiasSlice<'a> {
        self.gate.biases
    }

    /// Up projection weight slice (`up_proj.weight`).
    #[must_use]
    pub const fn up_w(&self) -> WeightSlice<'a> {
        self.up.weight
    }

    /// Up projection scale slice (`up_proj.scales`).
    #[must_use]
    pub const fn up_s(&self) -> ScaleSlice<'a> {
        self.up.scales
    }

    /// Up projection bias slice (`up_proj.biases`).
    #[must_use]
    pub const fn up_b(&self) -> BiasSlice<'a> {
        self.up.biases
    }

    /// Down projection weight slice (`down_proj.weight`).
    #[must_use]
    pub const fn down_w(&self) -> WeightSlice<'a> {
        self.down.weight
    }

    /// Down projection scale slice (`down_proj.scales`).
    #[must_use]
    pub const fn down_s(&self) -> ScaleSlice<'a> {
        self.down.scales
    }

    /// Down projection bias slice (`down_proj.biases`).
    #[must_use]
    pub const fn down_b(&self) -> BiasSlice<'a> {
        self.down.biases
    }

    /// Retrieve the [`ProjectionBundleRef`] for a given [`Projection`].
    #[must_use]
    pub const fn projection(&self, proj: Projection) -> ProjectionBundleRef<'a> {
        match proj {
            Projection::Gate => self.gate,
            Projection::Up => self.up,
            Projection::Down => self.down,
        }
    }

    /// Total byte length across all 3 projections.
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.gate.total_bytes() + self.up.total_bytes() + self.down.total_bytes()
    }

    /// Total number of non-empty component slices across all 3 projections (e.g. 3 for BF16, 6 for bias-free 4-bit, 9 for affine 4-bit with bias).
    #[must_use]
    pub const fn non_empty_part_count(&self) -> usize {
        self.gate.non_empty_part_count()
            + self.up.non_empty_part_count()
            + self.down.non_empty_part_count()
    }

    /// Returns all 9 component slices in canonical `(gate, up, down)` order.
    #[must_use]
    pub const fn as_slices(&self) -> [&'a [u8]; 9] {
        [
            self.gate.weight.as_bytes(),
            self.gate.scales.as_bytes(),
            self.gate.biases.as_bytes(),
            self.up.weight.as_bytes(),
            self.up.scales.as_bytes(),
            self.up.biases.as_bytes(),
            self.down.weight.as_bytes(),
            self.down.scales.as_bytes(),
            self.down.biases.as_bytes(),
        ]
    }

    /// Returns all 9 component slices in up-first `(up, gate, down)` kernel evaluation order (Trap T4).
    #[must_use]
    pub const fn as_up_first_slices(&self) -> [&'a [u8]; 9] {
        [
            self.up.weight.as_bytes(),
            self.up.scales.as_bytes(),
            self.up.biases.as_bytes(),
            self.gate.weight.as_bytes(),
            self.gate.scales.as_bytes(),
            self.gate.biases.as_bytes(),
            self.down.weight.as_bytes(),
            self.down.scales.as_bytes(),
            self.down.biases.as_bytes(),
        ]
    }

    /// Convert into a dynamic [`BundleView`] containing only non-empty slices in up-first order.
    #[must_use]
    pub fn to_bundle_view(&self, layout: ExpertLayout, scheme: QuantScheme) -> BundleView<'a> {
        let mut parts = Vec::with_capacity(self.non_empty_part_count());
        self.up.push_non_empty_parts(&mut parts);
        self.gate.push_non_empty_parts(&mut parts);
        self.down.push_non_empty_parts(&mut parts);
        BundleView::new(parts, layout, scheme)
    }
}

/// A zero-copy view of slices making up an expert or layer weight bundle (`docs/design/multi_arch.md` §14.8, §14.9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleView<'a> {
    /// Zero-copy byte slices for each part of the bundle.
    pub parts: Vec<&'a [u8]>,
    /// Physical layout of the expert bundle.
    pub layout: ExpertLayout,
    /// Quantization format scheme.
    pub scheme: QuantScheme,
}

impl<'a> BundleView<'a> {
    /// Create a new `BundleView`.
    #[must_use]
    pub const fn new(parts: Vec<&'a [u8]>, layout: ExpertLayout, scheme: QuantScheme) -> Self {
        Self {
            parts,
            layout,
            scheme,
        }
    }

    /// Total number of bytes across all parts in the bundle.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        let mut sum = 0usize;
        for part in &self.parts {
            sum = sum.saturating_add(part.len());
        }
        sum
    }

    /// Number of parts in the bundle.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.parts.len()
    }

    /// Whether the bundle has zero parts.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Copy all parts sequentially into a destination slice.
    ///
    /// Returns the number of bytes written.
    pub fn copy_to(&self, dst: &mut [u8]) -> usize {
        let mut offset = 0;
        for slice in &self.parts {
            let next_offset = offset + slice.len();
            if let Some(target) = dst.get_mut(offset..next_offset) {
                target.copy_from_slice(slice);
            }
            offset = next_offset;
        }
        offset
    }
}

impl<'a> std::ops::Index<usize> for BundleView<'a> {
    type Output = &'a [u8];

    fn index(&self, index: usize) -> &Self::Output {
        std::ops::Index::index(self.parts.as_slice(), index)
    }
}
