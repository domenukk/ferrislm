//! Dense per-layer expert bitsets, O(1) maps, GPU `DeviceResidencyLut`, and wait-free `ArcSwap<DecodeTelemetry>` (`L75.H.1`, `L75.H.3`).

use std::sync::{
    Arc, RwLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
};

use flm_common::{ExpertId, LayerIdx, SlotId};

/// Maximum number of routed experts per MoE layer supported by fixed-size stack bitsets (`L75.H.3`).
pub const MAX_EXPERTS_PER_LAYER: usize = 256;

/// Number of 64-bit words in [`BitSet`].
const BITSET_WORDS: usize = MAX_EXPERTS_PER_LAYER >> 6;

/// Number of RCU slots in [`ArcSwap`].
const RCU_SLOT_COUNT: usize = 8;

/// Bitmask for indexing [`ArcSwap`] slots (`RCU_SLOT_COUNT - 1`).
const RCU_SLOT_MASK: usize = RCU_SLOT_COUNT - 1;

/// High bit set on a [`DeviceResidencyLut`] entry when an expert is not currently resident in GPU memory (`L75.H.1`).
pub const DEVICE_LUT_MISS_BIT: u32 = 0x8000_0000;

/// Mask extracting the physical slot index from a [`DeviceResidencyLut`] entry.
pub const DEVICE_LUT_SLOT_MASK: u32 = 0x7FFF_FFFF;

/// Fixed-capacity 256-bit set for tracking expert presence within a single layer (`L75.H.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BitSet {
    words: [u64; BITSET_WORDS],
}

impl BitSet {
    /// Creates an empty bitset.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            words: [0u64; BITSET_WORDS],
        }
    }

    /// Inserts `expert_idx` and returns `true` if it was not already present.
    #[inline]
    pub fn insert(&mut self, expert_idx: usize) -> bool {
        let word_idx = expert_idx >> 6;
        let bit_idx = expert_idx % 64;
        let Some(word) = self.words.get_mut(word_idx) else {
            return false;
        };
        let mask = 1u64 << bit_idx;
        let was_absent = (*word & mask) == 0;
        *word |= mask;
        was_absent
    }

    /// Removes `expert_idx` and returns `true` if it was present.
    #[inline]
    pub fn remove(&mut self, expert_idx: usize) -> bool {
        let word_idx = expert_idx >> 6;
        let bit_idx = expert_idx % 64;
        let Some(word) = self.words.get_mut(word_idx) else {
            return false;
        };
        let mask = 1u64 << bit_idx;
        let was_present = (*word & mask) != 0;
        *word &= !mask;
        was_present
    }

    /// Returns `true` if `expert_idx` is set.
    #[must_use]
    #[inline]
    pub fn contains(&self, expert_idx: usize) -> bool {
        let word_idx = expert_idx >> 6;
        let bit_idx = expert_idx % 64;
        self.words
            .get(word_idx)
            .is_some_and(|&w| (w & (1u64 << bit_idx)) != 0)
    }

    /// Clears all bits.
    #[inline]
    pub const fn clear(&mut self) {
        self.words = [0u64; BITSET_WORDS];
    }

    /// Returns the number of set bits.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// Returns `true` if no bits are set.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }
}

pub(crate) fn copy_or_extend_vec<T: Copy>(dst: &mut Vec<T>, src: &[T]) {
    if dst.len() == src.len() {
        dst.copy_from_slice(src);
    } else {
        dst.clear();
        dst.extend_from_slice(src);
    }
}

pub(crate) fn clone_nested_copy_vecs<T: Copy>(dst: &mut Vec<Vec<T>>, src: &[Vec<T>]) {
    dst.truncate(src.len());
    for (d_row, s_row) in dst.iter_mut().zip(src.iter()) {
        copy_or_extend_vec(d_row, s_row);
    }
    if let Some(tail) = src.get(dst.len()..) {
        dst.extend_from_slice(tail);
    }
}

pub(crate) fn clone_session_pins(
    dst: &mut std::collections::HashMap<u64, DenseExpertSet>,
    src: &std::collections::HashMap<u64, DenseExpertSet>,
) {
    if dst.is_empty() && src.is_empty() {
        return;
    }
    dst.retain(|k, _| src.contains_key(k));
    for (&k, src_set) in src {
        if let Some(dst_set) = dst.get_mut(&k) {
            dst_set.clone_from(src_set);
        } else {
            dst.insert(k, src_set.clone());
        }
    }
}

pub(crate) fn clone_tier2_warm_experts(
    dst: &mut std::collections::HashSet<(usize, u32)>,
    src: &std::collections::HashSet<(usize, u32)>,
) {
    if dst.is_empty() && src.is_empty() {
        return;
    }
    dst.clear();
    dst.extend(src.iter().copied());
}

/// Dense per-layer bitset collection replacing `HashSet<(LayerIdx, ExpertId)>` (`L75.H.3`).
#[derive(Debug, Default)]
pub struct DenseExpertSet {
    layers: Vec<BitSet>,
    count: usize,
}

impl Clone for DenseExpertSet {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            count: self.count,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        copy_or_extend_vec(&mut self.layers, &source.layers);
        self.count = source.count;
    }
}

impl PartialEq for DenseExpertSet {
    fn eq(&self, other: &Self) -> bool {
        self.count == other.count && self.iter().all(|k| other.contains(&k))
    }
}

impl Eq for DenseExpertSet {}

impl DenseExpertSet {
    /// Creates a new empty `DenseExpertSet`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            layers: Vec::new(),
            count: 0,
        }
    }

    /// Pre-sizes the per-layer bitset vector to `num_layers` without clearing existing bits (`L174.B.2`).
    pub fn ensure_layers(&mut self, num_layers: usize) {
        if self.layers.len() < num_layers {
            self.layers.resize(num_layers, BitSet::new());
        }
    }

    /// Inserts `(layer, expert)` and returns `true` if newly inserted.
    pub fn insert(&mut self, key: (LayerIdx, ExpertId)) -> bool {
        let l = key.0.get();
        let e = key.1.get();
        if e >= MAX_EXPERTS_PER_LAYER {
            return false;
        }
        if l >= self.layers.len() {
            self.layers.resize(l + 1, BitSet::new());
        }
        if let Some(bs) = self.layers.get_mut(l)
            && bs.insert(e)
        {
            self.count += 1;
            return true;
        }
        false
    }

    /// Removes `key` and returns `true` if it was present.
    pub fn remove(&mut self, key: &(LayerIdx, ExpertId)) -> bool {
        let l = key.0.get();
        let e = key.1.get();
        if let Some(bs) = self.layers.get_mut(l)
            && bs.remove(e)
        {
            self.count = self.count.saturating_sub(1);
            return true;
        }
        false
    }

    /// Returns `true` if `key` is present.
    #[must_use]
    #[inline]
    pub fn contains(&self, key: &(LayerIdx, ExpertId)) -> bool {
        self.layers
            .get(key.0.get())
            .is_some_and(|bs| bs.contains(key.1.get()))
    }

    /// Clears all bits across all layers.
    pub fn clear(&mut self) {
        for bs in &mut self.layers {
            bs.clear();
        }
        self.count = 0;
    }

    /// Total number of set `(LayerIdx, ExpertId)` pairs.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if empty.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterates over all present `(LayerIdx, ExpertId)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (LayerIdx, ExpertId)> + '_ {
        self.layers.iter().enumerate().flat_map(|(l_idx, bs)| {
            (0..MAX_EXPERTS_PER_LAYER)
                .filter(move |&e_idx| bs.contains(e_idx))
                .map(move |e_idx| (LayerIdx::new(l_idx), ExpertId::new(e_idx)))
        })
    }

    /// Retains only the `(LayerIdx, ExpertId)` elements specified by the predicate `f`.
    pub fn retain(&mut self, mut f: impl FnMut(&(LayerIdx, ExpertId)) -> bool) {
        if self.count == 0 {
            return;
        }
        for (l_idx, bs) in self.layers.iter_mut().enumerate() {
            for e_idx in 0..MAX_EXPERTS_PER_LAYER {
                if bs.contains(e_idx) {
                    let key = (LayerIdx::new(l_idx), ExpertId::new(e_idx));
                    if !f(&key) && bs.remove(e_idx) {
                        self.count = self.count.saturating_sub(1);
                    }
                }
            }
        }
    }
}

/// Dense per-layer lookup table replacing `HashMap<(LayerIdx, ExpertId), V>` (`L75.H.3`).
#[derive(Debug)]
pub struct DenseExpertMap<V> {
    layers: Vec<Vec<Option<V>>>,
    count: usize,
}

impl<V: Clone> Clone for DenseExpertMap<V> {
    fn clone(&self) -> Self {
        Self {
            layers: self.layers.clone(),
            count: self.count,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.layers.truncate(source.layers.len());
        for (dst_row, src_row) in self.layers.iter_mut().zip(source.layers.iter()) {
            dst_row.clone_from(src_row);
        }
        if let Some(tail) = source.layers.get(self.layers.len()..) {
            self.layers.extend_from_slice(tail);
        }
        self.count = source.count;
    }
}

impl<V> Default for DenseExpertMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> DenseExpertMap<V> {
    /// Creates a new empty `DenseExpertMap`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            layers: Vec::new(),
            count: 0,
        }
    }

    /// Pre-sizes outer and per-layer tables to `layer_expert_counts` without clearing existing entries (`L174.B.2`).
    pub fn ensure_topology(&mut self, layer_expert_counts: &[usize]) {
        if self.layers.len() < layer_expert_counts.len() {
            self.layers.resize_with(layer_expert_counts.len(), Vec::new);
        }
        for (row, &count) in self.layers.iter_mut().zip(layer_expert_counts.iter()) {
            if row.len() < count {
                row.resize_with(count, || None);
            }
        }
    }

    /// Inserts `value` at `key`, returning any previous value.
    pub fn insert(&mut self, key: (LayerIdx, ExpertId), value: V) -> Option<V> {
        let l = key.0.get();
        let e = key.1.get();
        if l >= self.layers.len() {
            self.layers.resize_with(l + 1, Vec::new);
        }
        let layer_vec = self.layers.get_mut(l)?;
        if e >= layer_vec.len() {
            layer_vec.resize_with(e + 1, || None);
        }
        let slot = layer_vec.get_mut(e)?;
        let prev = slot.replace(value);
        if prev.is_none() {
            self.count += 1;
        }
        prev
    }

    /// Removes the value at `key`, returning it if present.
    pub fn remove(&mut self, key: &(LayerIdx, ExpertId)) -> Option<V> {
        let prev = self
            .layers
            .get_mut(key.0.get())
            .and_then(|v| v.get_mut(key.1.get()))
            .and_then(Option::take);
        if prev.is_some() {
            self.count = self.count.saturating_sub(1);
        }
        prev
    }

    /// Returns a shared reference to the value at `key`.
    #[must_use]
    #[inline]
    pub fn get(&self, key: &(LayerIdx, ExpertId)) -> Option<&V> {
        self.layers
            .get(key.0.get())
            .and_then(|v| v.get(key.1.get()))
            .and_then(Option::as_ref)
    }

    /// Returns a mutable reference to the value at `key`.
    #[inline]
    pub fn get_mut(&mut self, key: &(LayerIdx, ExpertId)) -> Option<&mut V> {
        self.layers
            .get_mut(key.0.get())
            .and_then(|v| v.get_mut(key.1.get()))
            .and_then(Option::as_mut)
    }

    /// Returns `true` if `key` is present.
    #[must_use]
    #[inline]
    pub fn contains_key(&self, key: &(LayerIdx, ExpertId)) -> bool {
        self.get(key).is_some()
    }

    /// Clears all entries.
    pub fn clear(&mut self) {
        for layer_vec in &mut self.layers {
            for slot in layer_vec {
                *slot = None;
            }
        }
        self.count = 0;
    }

    /// Number of active entries.
    #[must_use]
    #[inline]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns `true` if empty.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Iterates over `((LayerIdx, ExpertId), &V)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = ((LayerIdx, ExpertId), &V)> + '_ {
        self.layers.iter().enumerate().flat_map(|(l_idx, vec)| {
            vec.iter().enumerate().filter_map(move |(e_idx, opt)| {
                opt.as_ref()
                    .map(|val| ((LayerIdx::new(l_idx), ExpertId::new(e_idx)), val))
            })
        })
    }

    /// Iterates over `(LayerIdx, ExpertId)` keys.
    pub fn keys(&self) -> impl Iterator<Item = (LayerIdx, ExpertId)> + '_ {
        self.iter().map(|(k, _)| k)
    }

    /// Iterates over mutable value references `&mut V`.
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut V> + '_ {
        self.layers
            .iter_mut()
            .flat_map(|vec| vec.iter_mut().filter_map(Option::as_mut))
    }

    /// Retains only entries matching `pred`.
    pub fn retain<F>(&mut self, mut pred: F)
    where
        F: FnMut(&(LayerIdx, ExpertId), &mut V) -> bool,
    {
        for (l_idx, vec) in self.layers.iter_mut().enumerate() {
            for (e_idx, slot) in vec.iter_mut().enumerate() {
                if let Some(val) = slot.as_mut() {
                    let key = (LayerIdx::new(l_idx), ExpertId::new(e_idx));
                    if !pred(&key, val) {
                        *slot = None;
                        self.count = self.count.saturating_sub(1);
                    }
                }
            }
        }
    }
}

/// GPU-mirrorable flat `[NUM_LAYERS * NUM_EXPERTS]` residency lookup table (`L75.H.1`, `L97.B.1`).
///
/// Each entry holds `slot_id` when resident (`bit 31 == 0`) or `DEVICE_LUT_MISS_BIT` (`0x8000_0000`)
/// when absent (`bit 31 == 1`).
#[derive(Debug)]
pub struct DeviceResidencyLut {
    entries: Vec<u32>,
    num_layers: usize,
    stride: usize,
    generation: u64,
    layer_generations: Vec<u64>,
    resident_entries: usize,
    cpu_layer_residency_queries: Arc<AtomicU64>,
}

impl Clone for DeviceResidencyLut {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            num_layers: self.num_layers,
            stride: self.stride,
            generation: self.generation,
            layer_generations: self.layer_generations.clone(),
            resident_entries: self.resident_entries,
            cpu_layer_residency_queries: Arc::clone(&self.cpu_layer_residency_queries),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        copy_or_extend_vec(&mut self.entries, &source.entries);
        self.num_layers = source.num_layers;
        self.stride = source.stride;
        self.generation = source.generation;
        copy_or_extend_vec(&mut self.layer_generations, &source.layer_generations);
        self.resident_entries = source.resident_entries;
        self.cpu_layer_residency_queries
            .clone_from(&source.cpu_layer_residency_queries);
    }
}

impl Default for DeviceResidencyLut {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl DeviceResidencyLut {
    /// Creates a new `DeviceResidencyLut` initialized with `DEVICE_LUT_MISS_BIT`.
    #[must_use]
    pub fn new(num_layers: usize, stride: usize) -> Self {
        let total = num_layers.saturating_mul(stride);
        Self {
            entries: vec![DEVICE_LUT_MISS_BIT; total],
            num_layers,
            stride,
            generation: 1,
            layer_generations: vec![1; num_layers],
            resident_entries: 0,
            cpu_layer_residency_queries: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Looks up the resident [`SlotId`] for `(layer, expert)` if admitted (`bit 31 == 0`).
    #[inline]
    #[must_use]
    pub fn get_slot(&self, layer: LayerIdx, expert: ExpertId) -> Option<SlotId> {
        let idx = layer
            .get()
            .saturating_mul(self.stride)
            .saturating_add(expert.get());
        let entry = self.entries.get(idx).copied()?;
        if (entry & DEVICE_LUT_MISS_BIT) != 0 {
            None
        } else {
            Some(SlotId::new((entry & DEVICE_LUT_SLOT_MASK) as usize))
        }
    }

    /// Records that `(layer, expert)` is now resident at `slot`.
    #[inline]
    pub fn admit(&mut self, layer: LayerIdx, expert: ExpertId, slot: SlotId) {
        let idx = layer
            .get()
            .saturating_mul(self.stride)
            .saturating_add(expert.get());
        if let Some(entry) = self.entries.get_mut(idx) {
            let slot_u32 = (match u32::try_from(slot.get()).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) & DEVICE_LUT_SLOT_MASK;
            if (*entry & DEVICE_LUT_MISS_BIT) != 0 {
                self.resident_entries = self.resident_entries.saturating_add(1);
            }
            if *entry != slot_u32 {
                *entry = slot_u32;
                self.generation = self.generation.wrapping_add(1);
                if let Some(lg) = self.layer_generations.get_mut(layer.get()) {
                    *lg = self.generation;
                }
            }
        }
    }

    /// Records that `(layer, expert)` has been evicted (`DEVICE_LUT_MISS_BIT`).
    #[inline]
    pub fn evict(&mut self, layer: LayerIdx, expert: ExpertId) {
        let idx = layer
            .get()
            .saturating_mul(self.stride)
            .saturating_add(expert.get());
        if let Some(entry) = self.entries.get_mut(idx)
            && *entry != DEVICE_LUT_MISS_BIT
        {
            if (*entry & DEVICE_LUT_MISS_BIT) == 0 {
                self.resident_entries = self.resident_entries.saturating_sub(1);
            }
            *entry = DEVICE_LUT_MISS_BIT;
            self.generation = self.generation.wrapping_add(1);
            if let Some(lg) = self.layer_generations.get_mut(layer.get()) {
                *lg = self.generation;
            }
        }
    }

    /// Resolves `indices[0..top_k]` into `out_slots[0..top_k]`, returning `(miss_mask, chunk_mask)`.
    #[must_use]
    pub fn resolve_indices(
        &self,
        layer: LayerIdx,
        indices: &[u32],
        slots_per_chunk: usize,
        out_slots: &mut [u32],
    ) -> (u32, u64) {
        let mut miss_mask = 0u32;
        let mut chunk_mask = 0u64;
        let base = layer.get().saturating_mul(self.stride);
        for (k, (&expert_id, dst_slot)) in indices.iter().zip(out_slots.iter_mut()).enumerate() {
            let entry = self
                .entries
                .get(base.saturating_add(expert_id as usize))
                .copied()
                .unwrap_or(DEVICE_LUT_MISS_BIT);
            if (entry & DEVICE_LUT_MISS_BIT) != 0 {
                if k < 32 {
                    miss_mask |= 1u32 << k;
                }
                *dst_slot = 0;
            } else {
                let slot_id = entry & DEVICE_LUT_SLOT_MASK;
                *dst_slot = slot_id;
                if let Some(chunk_idx) = (slot_id as usize).checked_div(slots_per_chunk)
                    && chunk_idx < 64
                {
                    chunk_mask |= 1u64 << chunk_idx;
                }
            }
        }
        (miss_mask, chunk_mask)
    }

    /// Returns `true` if any expert `0..num_experts` in `layer` has `DEVICE_LUT_MISS_BIT` set.
    #[must_use]
    #[inline]
    pub fn has_any_miss_in_layer(&self, layer: LayerIdx, num_experts: usize) -> bool {
        self.record_cpu_layer_residency_query();
        let base = layer.get().saturating_mul(self.stride);
        let end = base.saturating_add(num_experts.min(self.stride));
        self.entries.get(base..end).is_none_or(|slice| {
            slice
                .iter()
                .any(|&entry| (entry & DEVICE_LUT_MISS_BIT) != 0)
        })
    }

    /// Records a per-layer CPU residency query (`L97.B.1`).
    #[inline]
    pub fn record_cpu_layer_residency_query(&self) {
        self.cpu_layer_residency_queries
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Total number of per-layer CPU residency queries observed on this LUT (`L97.B.1`).
    #[must_use]
    #[inline]
    pub fn cpu_layer_residency_queries(&self) -> u64 {
        self.cpu_layer_residency_queries.load(Ordering::Relaxed)
    }

    /// Reset the per-layer CPU residency query counter to `0` (`L97.B.1`).
    #[inline]
    pub fn reset_cpu_layer_residency_queries(&self) {
        self.cpu_layer_residency_queries.store(0, Ordering::Relaxed);
    }

    /// Total number of resident entries currently admitted across all layers (`L97.B.1`).
    #[must_use]
    #[inline]
    pub const fn resident_count(&self) -> usize {
        self.resident_entries
    }

    /// Flat slice of `u32` entries (`slot_id | DEVICE_LUT_MISS_BIT`) for GPU upload.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.entries
    }

    /// Monotonic generation incremented whenever an entry changes.
    #[must_use]
    #[inline]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Stride (experts per layer) of the LUT.
    #[must_use]
    #[inline]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Number of layers in the LUT.
    #[must_use]
    #[inline]
    pub const fn num_layers(&self) -> usize {
        self.num_layers
    }

    /// Returns the generation at which `layer` was last modified (`L100.E.1`).
    #[must_use]
    #[inline]
    pub fn layer_generation(&self, layer: LayerIdx) -> u64 {
        match self.layer_generations.get(layer.get()) {
            Some(&generation) => generation,
            None => 0,
        }
    }

    /// Returns `true` if `layer` has been modified since `since_generation` (`L100.E.1`).
    #[must_use]
    #[inline]
    pub fn is_layer_dirty_since(&self, layer: LayerIdx, since_generation: u64) -> bool {
        self.layer_generation(layer) > since_generation
    }

    /// Returns all layer indices that were modified strictly after `since_generation` (`L100.E.1`).
    #[must_use]
    pub fn dirty_layers_since(&self, since_generation: u64) -> Vec<LayerIdx> {
        self.layer_generations
            .iter()
            .enumerate()
            .filter_map(|(idx, &generation)| {
                if generation > since_generation {
                    Some(LayerIdx::new(idx))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Returns a bitmask representing the layers modified since `since_generation` (`L100.E.1`).
    #[must_use]
    pub fn dirty_layer_mask(&self, since_generation: u64) -> Vec<u64> {
        let num_words = self.num_layers.div_ceil(64);
        let mut words = vec![0u64; num_words];
        for (idx, &generation) in self.layer_generations.iter().enumerate() {
            if generation > since_generation {
                let word_idx = idx >> 6;
                let bit_idx = idx % 64;
                if let Some(w) = words.get_mut(word_idx) {
                    *w |= 1u64 << bit_idx;
                }
            }
        }
        words
    }

    /// Returns the slice of `u32` entries corresponding to `layer` (`L100.E.1`).
    #[must_use]
    #[inline]
    pub fn layer_slice(&self, layer: LayerIdx) -> &[u32] {
        let base = layer.get().saturating_mul(self.stride);
        let end = base.saturating_add(self.stride).min(self.entries.len());
        self.entries.get(base..end).unwrap_or(&[])
    }
}

/// Wait-free RCU snapshot container (`L75.H.3`).
#[derive(Debug)]
pub struct ArcSwap<T> {
    slots: [RwLock<Arc<T>>; RCU_SLOT_COUNT],
    active_slot: AtomicUsize,
    write_seq: AtomicUsize,
    version: AtomicU64,
}

impl<T: Default> Default for ArcSwap<T> {
    fn default() -> Self {
        let slots = std::array::from_fn(|_unused| RwLock::new(Arc::new(T::default())));
        Self {
            slots,
            active_slot: AtomicUsize::new(0),
            write_seq: AtomicUsize::new(0),
            version: AtomicU64::new(1),
        }
    }
}

impl<T> ArcSwap<T> {
    /// Creates a new [`ArcSwap`] initialized with `initial`.
    #[must_use]
    pub fn new(initial: Arc<T>) -> Self {
        let slots = [
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(Arc::clone(&initial)),
            RwLock::new(initial),
        ];
        Self {
            slots,
            active_slot: AtomicUsize::new(0),
            write_seq: AtomicUsize::new(0),
            version: AtomicU64::new(1),
        }
    }

    /// Loads the active `Arc<T>` snapshot in $O(1)$.
    #[must_use]
    pub fn load_full(&self) -> Arc<T> {
        let idx = self.active_slot.load(Ordering::Acquire) & RCU_SLOT_MASK;
        let [first, ..] = &self.slots;
        let slot = self.slots.get(idx).unwrap_or(first);
        match slot.read() {
            Ok(guard) => Arc::clone(&guard),
            Err(poisoned) => Arc::clone(&poisoned.into_inner()),
        }
    }

    /// Updates the next RCU slot in-place when `Arc::strong_count == 1` (zero heap allocation),
    /// or allocates a new `Arc<T>` only if an external reader still holds a reference to that slot.
    pub fn update_in_place(&self, new_val: T) {
        let next_idx = (self
            .write_seq
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1))
            & RCU_SLOT_MASK;
        let [first, ..] = &self.slots;
        let slot = self.slots.get(next_idx).unwrap_or(first);
        match slot.write() {
            Ok(mut guard) => {
                if let Some(inner) = Arc::get_mut(&mut guard) {
                    *inner = new_val;
                } else {
                    *guard = Arc::new(new_val);
                }
            }
            Err(poisoned) => {
                let mut guard = poisoned.into_inner();
                if let Some(inner) = Arc::get_mut(&mut guard) {
                    *inner = new_val;
                } else {
                    *guard = Arc::new(new_val);
                }
            }
        }
        self.active_slot.store(next_idx, Ordering::Release);
        self.version.fetch_add(1, Ordering::Release);
    }

    /// Publishes `new_val` into the next RCU slot and atomically advances `active_slot`.
    pub fn store(&self, new_val: Arc<T>) {
        let next_idx = (self
            .write_seq
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1))
            & RCU_SLOT_MASK;
        let [first, ..] = &self.slots;
        let slot = self.slots.get(next_idx).unwrap_or(first);
        match slot.write() {
            Ok(mut guard) => *guard = new_val,
            Err(poisoned) => *poisoned.into_inner() = new_val,
        }
        self.active_slot.store(next_idx, Ordering::Release);
        self.version.fetch_add(1, Ordering::Release);
    }
}

/// Lock-free decode step telemetry published via `ArcSwap<DecodeTelemetry>` (`L75.H.3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodeTelemetry {
    /// Step index of the most recently completed token.
    pub step: usize,
    /// Number of per-layer CPU fence waits executed during the step (`0` when `miss_mask == 0`).
    pub per_layer_waits: u32,
    /// Bitmask of MoE layers that experienced at least one cold slot miss.
    pub layer_miss_mask: u32,
    /// Total GPU submissions issued during the token step.
    pub submissions: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        options::StreamOptions,
        prefetch::{PrefetchCoordinator, StreamMode},
        residency::{Priority, ResidencyManager},
        slots::VulkanSlotPool,
    };

    #[test]
    fn test_l174_b2_clone_from_reuses_allocations_and_elides_noop_shared_sync() {
        let topology = [64usize, 64, 64, 64];
        let mut src = ResidencyManager::new_with_topology(32, &topology);
        src.pin_for_session(7u64, LayerIdx::new(0), ExpertId::new(3));
        src.mark_resident(LayerIdx::new(0), ExpertId::new(3), SlotId::new(0));
        src.mark_resident(LayerIdx::new(1), ExpertId::new(12), SlotId::new(1));
        let _ticket = src
            .request_single(LayerIdx::new(2), ExpertId::new(5), Priority::Normal)
            .expect("request_single");

        let mut dst = src.clone();
        // Mutate `src` in steady state without changing topology or slot count.
        src.mark_resident(LayerIdx::new(3), ExpertId::new(9), SlotId::new(2));
        src.pin_for_session(7u64, LayerIdx::new(3), ExpertId::new(9));

        let lut_ptr_before = dst.device_lut().as_slice().as_ptr();
        let lut_cap_before = dst.device_lut().entries.capacity();
        let free_ptr_before = dst.free_slots().as_ptr();
        let occ_ptr_before = dst.slot_occupants.as_ptr();
        let pinned_ptr_before = dst.pinned_keys.layers.as_ptr();
        let res_outer_ptr_before = dst.resident_keys.layers.as_ptr();
        let res_row0_ptr_before = dst.resident_keys.layers[0].as_ptr();

        dst.clone_from(&src);

        assert_eq!(
            dst.device_lut().as_slice().as_ptr(),
            lut_ptr_before,
            "DeviceResidencyLut::clone_from must copy entries in-place without reallocating"
        );
        assert_eq!(dst.device_lut().entries.capacity(), lut_cap_before);
        assert_eq!(
            dst.free_slots().as_ptr(),
            free_ptr_before,
            "ResidencyManager::clone_from must reuse free_slots buffer in-place"
        );
        assert_eq!(
            dst.slot_occupants.as_ptr(),
            occ_ptr_before,
            "ResidencyManager::clone_from must reuse slot_occupants buffer in-place"
        );
        assert_eq!(
            dst.pinned_keys.layers.as_ptr(),
            pinned_ptr_before,
            "DenseExpertSet::clone_from must reuse layers buffer in-place"
        );
        assert_eq!(
            dst.resident_keys.layers.as_ptr(),
            res_outer_ptr_before,
            "DenseExpertMap::clone_from must reuse outer layers Vec in-place"
        );
        assert_eq!(
            dst.resident_keys.layers[0].as_ptr(),
            res_row0_ptr_before,
            "DenseExpertMap::clone_from must reuse per-layer Vec capacity in-place"
        );
        assert_eq!(
            dst.get_resident_slot(LayerIdx::new(3), ExpertId::new(9)),
            Some(SlotId::new(2))
        );
        assert!(dst.is_pinned_by_session(7u64, LayerIdx::new(3), ExpertId::new(9)));

        // Verify PrefetchCoordinator skips sync_to_shared_residency on no-op complete_layer_prefetches
        // and no-op issue_lookahead_prefetch (when all predicted experts are already resident & !pin_predicted).
        let shared = Arc::new(RwLock::new(src));
        let pool: Arc<dyn crate::slots::SlotPool> =
            Arc::new(VulkanSlotPool::new_host(32, 64).expect("host slot pool"));
        let opts = StreamOptions {
            mode: StreamMode::SoftMiss,
            pin_predicted: false,
            prefetch_depth: 2,
            ..StreamOptions::default()
        };
        let mut coord = PrefetchCoordinator::with_optional_io(
            ResidencyManager::new_with_topology(32, &topology),
            None,
            pool,
            &opts,
        );
        coord.set_shared_residency(Arc::clone(&shared), 11u64);
        let gen_before = shared.read().expect("shared read").sync_generation();

        coord
            .complete_layer_prefetches(LayerIdx::new(0))
            .expect("noop complete_layer_prefetches");
        let gen_after_complete = shared.read().expect("shared read").sync_generation();
        assert_eq!(
            gen_after_complete, gen_before,
            "complete_layer_prefetches with zero active prefetches must not write back to shared_residency"
        );

        let issued = coord
            .issue_lookahead_prefetch(&[(LayerIdx::new(0), ExpertId::new(3))])
            .expect("noop issue_lookahead_prefetch");
        assert_eq!(issued, 0);
        let gen_after_lookahead = shared.read().expect("shared read").sync_generation();
        assert_eq!(
            gen_after_lookahead, gen_before,
            "issue_lookahead_prefetch with ticket_count == 0 and no pin changes must not write back to shared_residency"
        );
    }
}
