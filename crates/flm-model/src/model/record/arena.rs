//! Bump allocator over the caller's activation arena (`docs/design/numerics_and_quant.md` §6.7.2, `docs/design/conformance_and_benchmarks.md` §9.10).

use std::sync::{Arc, Mutex, MutexGuard};

use gpu_compute::{ComputeDevice, TypedBuffer};

pub use super::types::ScratchRegion;

/// Signaling NaN bit pattern for f32 (`0x7FA0_0000`) used to poison activation arena memory (I1 / L13.54).
pub const SNAN_POISON_PATTERN: u32 = 0x7FA0_0000;

/// Bytes in one 32-bit arena word.
const BYTES_PER_WORD: u64 = 4;

/// Raised when the device cannot sub-allocate the shared arena and no per-region pool was given.
const ERR_MISSING_REGION_POOL: &str = "device forbids aliased storage bindings, so the activation \
     arena cannot be sub-allocated: ForwardParams::region_pool must supply a ScratchRegionPool \
     for this backend";

/// Raised when the region pool mutex was poisoned by a panicking recorder.
const ERR_POOL_POISONED: &str = "scratch region pool mutex poisoned";

/// `FLM_POISON_SCRATCH` read once per process; consulted several times per decode step.
static POISON_SCRATCH_ENV: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("FLM_POISON_SCRATCH").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
});

/// Returns `true` if scratch arena poisoning is enabled (host debug builds or `FLM_POISON_SCRATCH=1`).
///
/// Browser `wasm32` `--dev` runs skip automatic per-token sNaN poisoning because `TypedBuffer::fill`
/// expands into dozens of cross-process `queue.writeBuffer` Mojo IPC transfers and forces full-vocab
/// logits readback on every greedy step.
#[must_use]
pub fn is_poisoning_enabled() -> bool {
    (cfg!(debug_assertions) && !cfg!(target_arch = "wasm32")) || *POISON_SCRATCH_ENV
}

/// An allocation entry in the scratch arena tracking region, word offset, and word count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ScratchAllocation {
    /// Region kind allocated.
    pub region: ScratchRegion,
    /// Offset in 32-bit words from the start of the region's backing allocation.
    pub offset_words: usize,
    /// Number of 32-bit words allocated.
    pub len_words: usize,
}

impl ScratchAllocation {
    /// Convert to a raw tuple of `(ScratchRegion, offset_words, len_words)` per `docs/design/conformance_and_benchmarks.md` §9.10.
    #[must_use]
    pub const fn as_tuple(&self) -> (ScratchRegion, usize, usize) {
        (self.region, self.offset_words, self.len_words)
    }
}

/// One dedicated allocation per scratch sub-region, shared by every recording pass of a session.
///
/// Backends that forbid aliased storage bindings (WebGPU above all) cannot bind two disjoint
/// ranges of one buffer to the same dispatch, so the shared activation arena has to be split into
/// separate allocations. Those allocations must nevertheless outlive a single [`ScratchArena`]:
/// [`crate::model::Model::record_layer_router`] leaves its normalised activation in the third
/// sub-region and [`crate::model::Model::record_layer_moe_finish`], recorded from a *later* call
/// with a *fresh* [`ScratchArena`], reads it back. Keying by allocation ordinal reproduces exactly
/// what bump allocation over one shared arena gives for free.
///
/// The pool therefore has the lifetime of the activation arena it stands in for, and is owned
/// beside it by the caller's decode state.
#[derive(Debug, Default)]
pub struct ScratchRegionPool {
    buffers: Mutex<Vec<TypedBuffer<u32>>>,
    retired: Mutex<Vec<TypedBuffer<u32>>>,
}

impl ScratchRegionPool {
    /// Create an empty pool; allocations appear on first use and are reused from then on.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffers: Mutex::new(Vec::new()),
            retired: Mutex::new(Vec::new()),
        }
    }

    fn lock(&self) -> flm_common::Result<MutexGuard<'_, Vec<TypedBuffer<u32>>>> {
        self.buffers
            .lock()
            .map_err(|e| flm_common::Error::Compute(format!("{ERR_POOL_POISONED}: {e}")))
    }

    /// Returns the dedicated allocation for the `ordinal`-th sub-region of a recording pass.
    ///
    /// Grows the backing buffer only when a pass asks for more words than every previous pass
    /// did, so steady-state recording performs no allocation at all.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the pool mutex is poisoned or the allocation fails.
    pub fn region_view(
        &self,
        device: &Arc<dyn ComputeDevice>,
        ordinal: usize,
        region: ScratchRegion,
        len: usize,
    ) -> flm_common::Result<TypedBuffer<u32>> {
        let mut buffers = self.lock()?;
        if buffers.get(ordinal).is_none_or(|b| b.len() < len) {
            let fresh = TypedBuffer::<u32>::storage(device, len).map_err(|e| {
                flm_common::Error::Compute(format!(
                    "failed to allocate {} bytes for scratch region {}: {e}",
                    len.saturating_mul(4),
                    region.as_str()
                ))
            })?;
            match buffers.get_mut(ordinal) {
                Some(slot) => {
                    let old = core::mem::replace(slot, fresh);
                    match self.retired.lock() {
                        Ok(mut retired) => retired.push(old),
                        Err(e) => {
                            tracing::warn!(error = %e, "retired arena buffers mutex poisoned; dropping buffer directly");
                        }
                    }
                }
                None => buffers.push(fresh),
            }
        }
        let view = buffers
            .get(ordinal)
            .ok_or_else(|| {
                flm_common::Error::Compute(format!(
                    "scratch region {} has no backing allocation at ordinal {ordinal}: recording \
                     passes must allocate their sub-regions in a contiguous sequence",
                    region.as_str()
                ))
            })?
            .sub_view(0..len);
        drop(buffers);
        crate::modules::ComputeResultExt::compute(view)
    }

    /// Poison every allocation held by the pool with signaling NaNs (`0x7FA0_0000`).
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the pool mutex is poisoned or a write fails.
    pub fn poison(&self) -> flm_common::Result<()> {
        for buffer in self.lock()?.iter() {
            poison_buffer(buffer)?;
        }
        Ok(())
    }
}

/// Overwrite `buffer` with the signaling-NaN poison pattern (`docs/design/conformance_and_benchmarks.md` §9.10, I1).
fn poison_buffer(buffer: &TypedBuffer<u32>) -> flm_common::Result<()> {
    buffer
        .fill(SNAN_POISON_PATTERN)
        .map_err(|e| flm_common::Error::Compute(format!("Failed to poison scratch arena: {e}")))
}

/// Where the arena's sub-regions physically live.
#[derive(Debug)]
enum ScratchBacking<'a> {
    /// Bump-suballocated views of one caller-provided allocation.
    ///
    /// Requires [`gpu_compute::DeviceCaps::supports_aliased_storage_bindings`]: a kernel
    /// routinely reads one sub-region and writes another, which binds one buffer twice.
    Shared {
        arena: &'a TypedBuffer<u32>,
        capacity_words: usize,
        next_word: usize,
    },
    /// One allocation per sub-region, drawn from a [`ScratchRegionPool`] by allocation ordinal.
    ///
    /// The store for backends that forbid aliased bindings.
    PerRegion {
        device: Arc<dyn ComputeDevice>,
        pool: &'a ScratchRegionPool,
    },
}

/// Bump allocator over the caller's activation arena (`docs/design/numerics_and_quant.md` §6.7.2, `docs/design/conformance_and_benchmarks.md` §9.10).
///
/// Every sub-region is aligned to `minStorageBufferOffsetAlignment`, which is queried rather
/// than assumed: an unaligned descriptor is rejected by `gpu-compute` at dispatch time.
///
/// In debug builds or when `FLM_POISON_SCRATCH=1`, the arena is poisoned with signaling NaNs
/// (`0x7FA00000`) between layers to immediately catch read-before-write or offset disagreements.
/// Maximum number of scratch sub-region allocations recorded per pass.
const MAX_SCRATCH_ALLOCATIONS: usize = 64;

/// Bump allocator over the caller's activation arena (`docs/design/numerics_and_quant.md` §6.7.2, `docs/design/conformance_and_benchmarks.md` §9.10).
///
/// Every sub-region is aligned to `minStorageBufferOffsetAlignment`, which is queried rather
/// than assumed: an unaligned descriptor is rejected by `gpu-compute` at dispatch time.
///
/// In debug builds or when `FLM_POISON_SCRATCH=1`, the arena is poisoned with signaling NaNs
/// (`0x7FA00000`) between layers to immediately catch read-before-write or offset disagreements.
#[derive(Debug)]
pub struct ScratchArena<'a> {
    device: Arc<dyn ComputeDevice>,
    backing: ScratchBacking<'a>,
    /// Alignment requirement in 32-bit words.
    pub align_words: usize,
    allocations: [ScratchAllocation; MAX_SCRATCH_ALLOCATIONS],
    allocation_count: usize,
}

/// Storage-buffer offset alignment the device requires in bytes.
pub const STORAGE_BUFFER_OFFSET_ALIGNMENT_BYTES: u64 = 256;

/// Storage-buffer offset alignment the device requires in bytes.
#[must_use]
pub(crate) fn device_storage_offset_alignment(device: &dyn ComputeDevice) -> u64 {
    let alignment = device.caps().min_storage_buffer_offset_alignment;
    if alignment > 0 {
        alignment
    } else {
        STORAGE_BUFFER_OFFSET_ALIGNMENT_BYTES
    }
}

/// Whether the device allows binding two non-overlapping slices of the same storage buffer in one dispatch.
#[must_use]
pub(crate) fn device_supports_aliased_storage_bindings(device: &dyn ComputeDevice) -> bool {
    device.caps().supports_aliased_storage_bindings
}

impl<'a> ScratchArena<'a> {
    /// Returns the compute device backing this scratch arena.
    #[must_use]
    pub fn device(&self) -> &dyn ComputeDevice {
        self.device.as_ref()
    }

    /// Wrap `arena` for a new recording pass without zeroing/poisoning on CPU so live state
    /// (such as `m_in` across `record_layer_router` and `record_layer_moe_finish`) is preserved across
    /// recording passes.
    ///
    /// The alignment requirement is taken from the device the arena was allocated on.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if the device forbids aliased storage bindings and no
    /// `region_pool` was supplied.
    pub fn new(
        device: &Arc<dyn ComputeDevice>,
        arena: &'a TypedBuffer<u32>,
        region_pool: Option<&'a ScratchRegionPool>,
        align_bytes: u64,
    ) -> flm_common::Result<Self> {
        let align_words = usize::try_from(align_bytes.div_euclid(BYTES_PER_WORD))
            .unwrap_or(1)
            .max(1);
        let backing = if device_supports_aliased_storage_bindings(device.as_ref()) {
            ScratchBacking::Shared {
                arena,
                capacity_words: arena.len(),
                next_word: 0,
            }
        } else {
            let pool = region_pool
                .ok_or_else(|| flm_common::Error::Config(ERR_MISSING_REGION_POOL.to_owned()))?;
            ScratchBacking::PerRegion {
                device: Arc::clone(device),
                pool,
            }
        };
        Ok(Self {
            device: Arc::clone(device),
            backing,
            align_words,
            allocations: [ScratchAllocation {
                region: ScratchRegion::Normalized,
                offset_words: 0,
                len_words: 0,
            }; MAX_SCRATCH_ALLOCATIONS],
            allocation_count: 0,
        })
    }

    /// Poison the activation arena with signaling NaNs (`0x7FA0_0000`) per `docs/design/conformance_and_benchmarks.md` §9.10 (I1).
    ///
    /// Must only be called when the GPU is idle and no live split-pass activations (`m_in`)
    /// or unsubmitted command lists reference `self.arena`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if writing the poison pattern fails.
    pub fn poison(&self) -> flm_common::Result<()> {
        match &self.backing {
            ScratchBacking::Shared { arena, .. } => poison_buffer(arena),
            ScratchBacking::PerRegion { pool, .. } => pool.poison(),
        }
    }

    /// Return the allocation map of all sub-regions allocated since the last reset.
    #[must_use]
    pub fn allocation_map(&self) -> &[ScratchAllocation] {
        self.allocations
            .get(..self.allocation_count)
            .unwrap_or(&self.allocations)
    }

    /// Release every sub-region; intermediates are reused across layers (`docs/design/numerics_and_quant.md` §6.7.2).
    pub const fn reset(&mut self) {
        self.allocation_count = 0;
        if let ScratchBacking::Shared { next_word, .. } = &mut self.backing {
            *next_word = 0;
        }
    }

    /// Carve `len` 32-bit elements out of the arena.
    ///
    /// # Errors
    /// Returns [`flm_common::Error`] if `len` is zero or the arena cannot satisfy the request;
    /// the message names the region and the bytes it needed.
    pub fn alloc(
        &mut self,
        region: ScratchRegion,
        len: usize,
    ) -> flm_common::Result<TypedBuffer<u32>> {
        if len == 0 {
            return Err(flm_common::Error::Compute(format!(
                "scratch region {} has zero length: the graph would dispatch over an empty buffer",
                region.as_str()
            )));
        }
        let align_words = self.align_words;
        let ordinal = self.allocation_count;
        if ordinal >= MAX_SCRATCH_ALLOCATIONS {
            return Err(flm_common::Error::Compute(format!(
                "scratch arena allocation ordinal {ordinal} reached MAX_SCRATCH_ALLOCATIONS ({MAX_SCRATCH_ALLOCATIONS}) allocating {}",
                region.as_str()
            )));
        }

        let (view, offset_words) = match &mut self.backing {
            ScratchBacking::Shared {
                arena,
                capacity_words,
                next_word,
            } => {
                let start = next_word.div_ceil(align_words).saturating_mul(align_words);
                let end = start.checked_add(len).ok_or_else(|| {
                    flm_common::Error::Compute(format!(
                        "scratch region {} overflows the arena offset space",
                        region.as_str()
                    ))
                })?;
                if end > *capacity_words {
                    return Err(flm_common::Error::Compute(format!(
                        "scratch arena exhausted allocating {}: needs {} bytes at offset {} but the arena holds {} bytes",
                        region.as_str(),
                        len.saturating_mul(4),
                        start.saturating_mul(4),
                        capacity_words.saturating_mul(4),
                    )));
                }
                *next_word = end;
                let view = crate::modules::ComputeResultExt::compute(arena.sub_view(start..end))?;
                (view, start)
            }
            ScratchBacking::PerRegion { device, pool } => {
                (pool.region_view(device, ordinal, region, len)?, 0)
            }
        };

        if let Some(slot) = self.allocations.get_mut(self.allocation_count) {
            *slot = ScratchAllocation {
                region,
                offset_words,
                len_words: len,
            };
            self.allocation_count = self.allocation_count.saturating_add(1);
        }
        Ok(view)
    }
}
