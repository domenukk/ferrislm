// verification-level: V5
//! Integration tests for direct DMA cold-slot repair into `VulkanSlotPool` (`L71.A.2`).
//!
//! Verifies:
//! 1. Zero steady-state heap allocations (`alloc_count == 0`, `alloc_bytes == 0`)
//!    during cold-slot repair via `DirectIoReader::transfer_expert_to_slot`.
//! 2. Bit-for-bit parity with `MmapSource` (`read_slot` vs `bundle`).
//! 3. Successive increments to `slot_pool.mutation_epoch`.
//! 4. Zero steady-state heap allocations during cold-slot repair via `IoPool`.
//! 5. Unaligned tail fragment handling via pre-allocated page-aligned bounce page with zero heap allocations.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_safetensors::{
    METADATA_LAYOUT_EXPERT_BUNDLE_PACKED, METADATA_LAYOUT_KEY, PACKED_EXPERT_TENSOR_SUFFIX,
};
use flm_stream::{
    AlignedPageBuffer, DEFAULT_IO_THREADS, DirectIoMode, DirectIoReader, ExpertStore, IoPool,
    PAGE_ALIGNMENT, Priority, Ticket, TicketId,
    direct_io::coalesce_contiguous_ranges,
    slots::{SlotPool, VulkanSlotPool},
    store::{
        BUNDLE_BYTES, EXPERT_DOWN_B_BYTES, EXPERT_DOWN_S_BYTES, EXPERT_DOWN_W_BYTES,
        EXPERT_GATE_B_BYTES, EXPERT_GATE_S_BYTES, EXPERT_GATE_W_BYTES, EXPERT_UP_B_BYTES,
        EXPERT_UP_S_BYTES, EXPERT_UP_W_BYTES, ExpertLayout,
    },
};

struct CountingAlloc;

const IO_WORKER_THREAD_PREFIX: &str = "flm-io-";

static TRACKING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TRACK_CURRENT_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static IN_ALLOC_HOOK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn should_count_current_thread() -> bool {
    if !TRACKING_ENABLED.load(Ordering::SeqCst) {
        return false;
    }
    IN_ALLOC_HOOK.with(|in_hook| {
        if in_hook.get() {
            return false;
        }
        in_hook.set(true);
        let tracked = TRACK_CURRENT_THREAD.with(std::cell::Cell::get)
            || std::thread::current()
                .name()
                .is_some_and(|name| name.starts_with(IO_WORKER_THREAD_PREFIX));
        in_hook.set(false);
        tracked
    })
}

struct AllocTrackingGuard {
    active: bool,
}

impl AllocTrackingGuard {
    fn start() -> Self {
        reset_alloc_counters();
        TRACK_CURRENT_THREAD.with(|flag| flag.set(true));
        TRACKING_ENABLED.store(true, Ordering::SeqCst);
        Self { active: true }
    }

    fn stop(&mut self) -> (usize, usize) {
        if self.active {
            self.active = false;
            TRACKING_ENABLED.store(false, Ordering::SeqCst);
            TRACK_CURRENT_THREAD.with(|flag| flag.set(false));
        }
        (
            ALLOC_COUNT.load(Ordering::SeqCst),
            ALLOC_BYTES.load(Ordering::SeqCst),
        )
    }
}

impl Drop for AllocTrackingGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            TRACKING_ENABLED.store(false, Ordering::SeqCst);
            TRACK_CURRENT_THREAD.with(|flag| flag.set(false));
        }
    }
}

// SAFETY: CountingAlloc forwards all memory operations directly to System allocator while updating counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_count_current_thread() {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::SeqCst);
        }
        // SAFETY: Delegating to the standard system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Delegating to the standard system allocator.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_count_current_thread() {
            ALLOC_COUNT.fetch_add(1, Ordering::SeqCst);
            ALLOC_BYTES.fetch_add(new_size, Ordering::SeqCst);
        }
        // SAFETY: Delegating to the standard system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

fn reset_alloc_counters() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
}

static TEST_MUTEX: Mutex<()> = Mutex::new(());

static TEST_FILE_COUNTER: AtomicUsize = AtomicUsize::new(100);

const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_NUM_SLOTS: usize = 4;
const DISK_TEST_DIR: &str = "target/direct_dma_test_data";

struct TempDirectDmaFile {
    path: PathBuf,
}

impl TempDirectDmaFile {
    const fn new(path: PathBuf) -> Self {
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirectDmaFile {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.path) {
            tracing::debug!(path = %self.path.display(), error = %err, "temporary file cleanup ignored");
        }
    }
}

const fn deterministic_tensor_byte(
    layer: usize,
    tensor_idx: usize,
    expert: usize,
    offset: usize,
) -> u8 {
    let hash = (layer * 101)
        .wrapping_add(tensor_idx * 37)
        .wrapping_add(expert * 19)
        .wrapping_add(offset % 251);
    hash.to_le_bytes()[0]
}

fn build_expert_meta(
    num_experts: usize,
    current_offset: &mut usize,
    layer: usize,
    spec: (&str, &str, &[usize], usize),
) -> (String, serde_json::Value) {
    let (suffix, dtype, shape, per_exp_len) = spec;
    let tensor_name = format!("model.layers.{layer}.mlp.experts.{suffix}");
    let total_bytes = per_exp_len * num_experts;

    let mut tensor_meta = serde_json::Map::new();
    tensor_meta.insert(
        "dtype".to_owned(),
        serde_json::Value::String(dtype.to_owned()),
    );
    tensor_meta.insert(
        "shape".to_owned(),
        serde_json::Value::Array(
            shape
                .iter()
                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                .collect(),
        ),
    );
    tensor_meta.insert(
        "data_offsets".to_owned(),
        serde_json::Value::Array(vec![
            serde_json::Value::Number(serde_json::Number::from(*current_offset)),
            serde_json::Value::Number(serde_json::Number::from(*current_offset + total_bytes)),
        ]),
    );

    *current_offset += total_bytes;
    (tensor_name, serde_json::Value::Object(tensor_meta))
}

fn create_aligned_synthetic_safetensors(
    base_dir: &Path,
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempDirectDmaFile> {
    std::fs::create_dir_all(base_dir)?;
    let id = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = base_dir.join(format!(
        "direct_dma_model_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    metadata.insert(
        "alignment".to_owned(),
        serde_json::Value::String("4096".to_owned()),
    );
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let per_expert_specs: [(&str, &str, &[usize], usize); 9] = [
        (
            "up_proj.weight",
            "U32",
            &[num_experts, 512, 192],
            EXPERT_UP_W_BYTES,
        ),
        (
            "up_proj.scales",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_UP_S_BYTES,
        ),
        (
            "up_proj.biases",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_UP_B_BYTES,
        ),
        (
            "gate_proj.weight",
            "U32",
            &[num_experts, 512, 192],
            EXPERT_GATE_W_BYTES,
        ),
        (
            "gate_proj.scales",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_GATE_S_BYTES,
        ),
        (
            "gate_proj.biases",
            "BF16",
            &[num_experts, 512, 24],
            EXPERT_GATE_B_BYTES,
        ),
        (
            "down_proj.weight",
            "U32",
            &[num_experts, 1536, 64],
            EXPERT_DOWN_W_BYTES,
        ),
        (
            "down_proj.scales",
            "BF16",
            &[num_experts, 1536, 8],
            EXPERT_DOWN_S_BYTES,
        ),
        (
            "down_proj.biases",
            "BF16",
            &[num_experts, 1536, 8],
            EXPERT_DOWN_B_BYTES,
        ),
    ];

    let mut current_offset = 0usize;
    for l in 0..num_layers {
        for spec in per_expert_specs {
            let (name, val) = build_expert_meta(num_experts, &mut current_offset, l, spec);
            header_map.insert(name, val);
        }
    }

    let raw_header_json = serde_json::to_string(&header_map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let raw_header_bytes = raw_header_json.as_bytes();

    let prefix_bytes = 8usize;
    let raw_total = prefix_bytes + raw_header_bytes.len();
    let target_total = raw_total.next_multiple_of(PAGE_ALIGNMENT);
    let target_total = if target_total == raw_total {
        target_total + PAGE_ALIGNMENT
    } else {
        target_total
    };
    let padded_header_len = target_total - prefix_bytes;

    let mut padded_header = Vec::with_capacity(padded_header_len);
    padded_header.extend_from_slice(raw_header_bytes);
    padded_header.resize(padded_header_len, b' ');

    let header_len_u64 = u64::try_from(padded_header.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    file.write_all(&header_len_u64.to_le_bytes())?;
    file.write_all(&padded_header)?;

    let chunk_size = 64 * 1024;
    let mut chunk = vec![0u8; chunk_size];

    for l in 0..num_layers {
        for (tensor_idx, spec) in per_expert_specs.iter().enumerate() {
            let per_exp_len = spec.3;
            for exp in 0..num_experts {
                let mut written = 0usize;
                while written < per_exp_len {
                    let to_write = (per_exp_len - written).min(chunk_size);
                    for (i, byte_ref) in chunk[..to_write].iter_mut().enumerate() {
                        *byte_ref = deterministic_tensor_byte(l, tensor_idx, exp, written + i);
                    }
                    file.write_all(&chunk[..to_write])?;
                    written += to_write;
                }
            }
        }
    }
    file.flush()?;

    Ok(TempDirectDmaFile::new(path))
}

fn create_test_slot_pool_with_uma_flag(
    num_slots: usize,
    slot_bytes: usize,
) -> (VulkanSlotPool, bool) {
    #[cfg(feature = "vulkan")]
    match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => {
            let unified = matches!(
                ctx.caps().upload_strategy,
                gpu_compute::UploadStrategy::DirectUnified
            ) && ctx.caps().kind_hint != gpu_compute::DeviceKindHint::DiscreteGpu;
            match VulkanSlotPool::new_with_slot_size(
                &ctx,
                num_slots,
                slot_bytes,
                gpu_compute::vulkan::MemoryPolicy::UnifiedDeviceLocal,
            ) {
                Ok(pool) => return (pool, unified),
                Err(err) => {
                    tracing::debug!(error = %err, "UnifiedDeviceLocal slot pool unavailable, falling back to host aligned");
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "Vulkan context unavailable, falling back to host aligned");
        }
    }
    (
        VulkanSlotPool::new_host_page_aligned(num_slots, slot_bytes)
            .expect("allocate page-aligned host slot pool"),
        true,
    )
}

fn create_test_slot_pool(num_slots: usize, slot_bytes: usize) -> VulkanSlotPool {
    create_test_slot_pool_with_uma_flag(num_slots, slot_bytes).0
}

#[test]
fn test_slot_pool_direct_dma_zero_alloc_and_parity() {
    let _lock = TEST_MUTEX.lock().expect("acquire test lock");
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_aligned_synthetic_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
            .expect("create synthetic safetensors");

    let direct_io = DirectIoReader::open(temp_file.path()).expect("open direct reader");
    let store = ExpertStore::open(temp_file.path()).expect("open expert store");
    let (slot_pool, expect_host_mapped) =
        create_test_slot_pool_with_uma_flag(TEST_NUM_SLOTS, BUNDLE_BYTES);

    if expect_host_mapped {
        assert!(slot_pool.is_mapped());
    } else {
        assert!(slot_pool.is_mapped() || slot_pool.supports_upload_timeline_gate());
    }

    // 1. Warm-up both slots of the double-buffered StagingPool (and any one-time lazy structures).
    for warm_idx in 0..2_u64 {
        let warmup_ticket = Ticket {
            id: TicketId::new(1 + warm_idx),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(0),
            slot: SlotId::new(0),
            priority: Priority::High,
            timeline_signal: 0,
        };
        let written = direct_io
            .transfer_expert_to_slot(&slot_pool, &warmup_ticket)
            .expect("warmup transfer");
        assert_eq!(written, BUNDLE_BYTES);
    }

    // 2. Perform cold-slot repairs across all slots with steady-state allocation tracking
    for slot_idx in 0..TEST_NUM_SLOTS {
        let layer = LayerIdx::new(slot_idx % TEST_NUM_LAYERS);
        let expert = ExpertId::new(slot_idx % TEST_NUM_EXPERTS);
        let slot = SlotId::new(slot_idx);
        let ticket = Ticket {
            id: TicketId::new((10 + slot_idx) as u64),
            layer,
            expert,
            slot,
            priority: Priority::High,
            timeline_signal: 0,
        };

        let epoch_before = slot_pool.mutation_epoch();
        let mut tracker = AllocTrackingGuard::start();

        let n = direct_io
            .transfer_expert_to_slot(&slot_pool, &ticket)
            .expect("cold slot repair transfer");

        let (alloc_count, alloc_bytes) = tracker.stop();

        assert_eq!(n, BUNDLE_BYTES);
        assert_eq!(
            alloc_count, 0,
            "Direct DMA cold-slot repair must perform 0 heap allocations (got {alloc_count})"
        );
        assert_eq!(
            alloc_bytes, 0,
            "Direct DMA cold-slot repair must allocate 0 heap bytes (got {alloc_bytes} bytes)"
        );
        assert_eq!(
            slot_pool.mutation_epoch(),
            epoch_before + 1,
            "mutation_epoch must increment on cold-slot repair"
        );

        // 3. Verify bit-for-bit parity against MmapSource bundle
        let mut slot_data = vec![0u8; BUNDLE_BYTES];
        slot_pool
            .read_slot(slot, &mut slot_data)
            .expect("read slot data");

        let store_bundle = store.bundle(layer, expert).expect("store bundle");
        let mut store_data = vec![0u8; BUNDLE_BYTES];
        store_bundle.copy_to(&mut store_data);

        assert_eq!(
            slot_data.as_slice(),
            store_data.as_slice(),
            "Direct DMA slot data must match MmapSource byte-for-bit for slot {slot_idx}"
        );
    }
}

#[test]
fn test_direct_io_io_pool_direct_dma_zero_alloc() {
    let _lock = TEST_MUTEX.lock().expect("acquire test lock");
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_aligned_synthetic_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
            .expect("create synthetic safetensors");

    let direct_io = Arc::new(DirectIoReader::open(temp_file.path()).expect("open direct reader"));
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(create_test_slot_pool(TEST_NUM_SLOTS, BUNDLE_BYTES));
    let store = ExpertStore::open(temp_file.path()).expect("open expert store");

    let io_pool = IoPool::with_direct_io(Arc::clone(&direct_io), Arc::clone(&slot_pool), 2);

    // Warm-up batch
    let warmup_tickets = vec![Ticket {
        id: TicketId::new(1),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(0),
        slot: SlotId::new(0),
        priority: Priority::High,
        timeline_signal: 0,
    }];
    io_pool
        .submit_batch(&warmup_tickets)
        .expect("warmup submit");
    io_pool.wait_tickets(&warmup_tickets).expect("warmup wait");

    // Cold-slot repair through IoPool
    let tickets = vec![
        Ticket {
            id: TicketId::new(101),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(1),
            slot: SlotId::new(1),
            priority: Priority::High,
            timeline_signal: 0,
        },
        Ticket {
            id: TicketId::new(102),
            layer: LayerIdx::new(1),
            expert: ExpertId::new(2),
            slot: SlotId::new(2),
            priority: Priority::Normal,
            timeline_signal: 0,
        },
    ];

    let epoch_before = slot_pool.mutation_epoch();
    let mut tracker = AllocTrackingGuard::start();

    io_pool.submit_batch(&tickets).expect("submit tickets");
    let (nanos, bytes) = io_pool.wait_tickets(&tickets).expect("wait tickets");

    let (alloc_count, alloc_bytes) = tracker.stop();

    assert!(nanos > 0);
    assert_eq!(bytes, (tickets.len() * BUNDLE_BYTES) as u64);
    assert_eq!(
        alloc_count, 0,
        "Steady-state IoPool Direct DMA must perform 0 heap allocations (got {alloc_count})"
    );
    assert_eq!(
        alloc_bytes, 0,
        "Steady-state IoPool Direct DMA must allocate 0 heap bytes (got {alloc_bytes} bytes)"
    );
    assert_eq!(
        slot_pool.mutation_epoch(),
        epoch_before + tickets.len() as u64,
        "mutation_epoch must increment for each repaired slot"
    );

    // Verify parity for both repaired slots
    for ticket in &tickets {
        let mut slot_data = vec![0u8; BUNDLE_BYTES];
        slot_pool
            .read_slot(ticket.slot, &mut slot_data)
            .expect("read slot data");

        let store_bundle = store
            .bundle(ticket.layer, ticket.expert)
            .expect("store bundle");
        let mut store_data = vec![0u8; BUNDLE_BYTES];
        store_bundle.copy_to(&mut store_data);

        assert_eq!(
            slot_data.as_slice(),
            store_data.as_slice(),
            "IoPool Direct DMA slot data must match MmapSource byte-for-bit"
        );
    }
}

#[test]
fn test_unaligned_tail_direct_dma_zero_alloc() {
    let _lock = TEST_MUTEX.lock().expect("acquire test lock");
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file = create_aligned_synthetic_safetensors(&disk_dir, 1, 2)
        .expect("create synthetic safetensors");

    let direct_io = DirectIoReader::open(temp_file.path()).expect("open direct reader");

    // Aligned destination buffer with an unaligned tail size (4096 + 512 bytes)
    let unaligned_len = PAGE_ALIGNMENT + 512;
    let mut aligned_dest = AlignedPageBuffer::zeroed(unaligned_len).expect("allocate aligned dest");

    let payload_offset = direct_io.header().payload_base_u64;

    // Warm-up read
    direct_io
        .read_exact_at(payload_offset, &mut aligned_dest)
        .expect("warmup read");

    // Track steady-state allocations for unaligned tail fragment read via pre-allocated bounce page
    let mut tracker = AllocTrackingGuard::start();

    direct_io
        .read_exact_at(payload_offset, &mut aligned_dest)
        .expect("read unaligned tail with direct dma");

    let (alloc_count, alloc_bytes) = tracker.stop();

    assert_eq!(
        alloc_count, 0,
        "Direct DMA with unaligned tail fragment must perform 0 heap allocations (got {alloc_count})"
    );
    assert_eq!(
        alloc_bytes, 0,
        "Direct DMA with unaligned tail fragment must allocate 0 heap bytes (got {alloc_bytes})"
    );
}

const PACKED_DMA_STRIDE_BYTES: usize = 16_384;
const COALESCED_DMA_SPECS: [(&str, &str, &[usize], usize); 9] = [
    ("up_proj.weight", "U32", &[32, 64], 8_192),
    ("up_proj.scales", "BF16", &[32, 8], 512),
    ("up_proj.biases", "BF16", &[32, 8], 512),
    ("gate_proj.weight", "U32", &[32, 64], 8_192),
    ("gate_proj.scales", "BF16", &[32, 8], 512),
    ("gate_proj.biases", "BF16", &[32, 8], 512),
    ("down_proj.weight", "U32", &[64, 32], 8_192),
    ("down_proj.scales", "BF16", &[64, 8], 1_024),
    ("down_proj.biases", "BF16", &[64, 8], 1_024),
];
const COALESCED_DMA_EXPERT_BYTES: usize = 28_672;

fn write_aligned_dma_header(
    file: &mut File,
    header_map: &serde_json::Map<String, serde_json::Value>,
) -> std::io::Result<()> {
    let raw_header_json = serde_json::to_string(header_map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let raw_header_bytes = raw_header_json.as_bytes();
    let prefix_bytes = 8usize;
    let raw_total = prefix_bytes + raw_header_bytes.len();
    let next_aligned = raw_total.next_multiple_of(PAGE_ALIGNMENT);
    let target_total = if next_aligned == raw_total {
        next_aligned + PAGE_ALIGNMENT
    } else {
        next_aligned
    };
    let padded_header_len = target_total - prefix_bytes;
    let mut padded_header = Vec::with_capacity(padded_header_len);
    padded_header.extend_from_slice(raw_header_bytes);
    padded_header.resize(padded_header_len, b' ');
    let header_len_u64 = u64::try_from(padded_header.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    file.write_all(&header_len_u64.to_le_bytes())?;
    file.write_all(&padded_header)
}

fn create_packed_dma_safetensors(
    base_dir: &Path,
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempDirectDmaFile> {
    std::fs::create_dir_all(base_dir)?;
    let id = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = base_dir.join(format!(
        "packed_dma_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        METADATA_LAYOUT_KEY.to_owned(),
        serde_json::Value::String(METADATA_LAYOUT_EXPERT_BUNDLE_PACKED.to_owned()),
    );
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let mut current_offset = 0usize;
    for l in 0..num_layers {
        let (name, val) = build_expert_meta(
            num_experts,
            &mut current_offset,
            l,
            (
                PACKED_EXPERT_TENSOR_SUFFIX,
                "U8",
                &[num_experts, PACKED_DMA_STRIDE_BYTES],
                PACKED_DMA_STRIDE_BYTES,
            ),
        );
        header_map.insert(name, val);
    }
    write_aligned_dma_header(&mut file, &header_map)?;

    let mut row = vec![0u8; PACKED_DMA_STRIDE_BYTES];
    for l in 0..num_layers {
        for exp in 0..num_experts {
            for (i, b) in row.iter_mut().enumerate() {
                *b = deterministic_tensor_byte(l, 0, exp, i);
            }
            file.write_all(&row)?;
        }
    }
    file.flush()?;
    Ok(TempDirectDmaFile::new(path))
}

fn create_coalesced_per_expert_dma_safetensors(
    base_dir: &Path,
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempDirectDmaFile> {
    std::fs::create_dir_all(base_dir)?;
    let id = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = base_dir.join(format!(
        "coalesced_dma_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut current_offset = 0usize;
    for l in 0..num_layers {
        for exp in 0..num_experts {
            for &(suffix, dtype, shape, byte_len) in &COALESCED_DMA_SPECS {
                let name = format!("model.layers.{l}.mlp.experts.{exp}.{suffix}");
                let mut meta = serde_json::Map::new();
                meta.insert(
                    "dtype".to_owned(),
                    serde_json::Value::String(dtype.to_owned()),
                );
                meta.insert(
                    "shape".to_owned(),
                    serde_json::Value::Array(
                        shape
                            .iter()
                            .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                            .collect(),
                    ),
                );
                meta.insert(
                    "data_offsets".to_owned(),
                    serde_json::Value::Array(vec![
                        serde_json::Value::Number(serde_json::Number::from(current_offset)),
                        serde_json::Value::Number(serde_json::Number::from(
                            current_offset + byte_len,
                        )),
                    ]),
                );
                current_offset += byte_len;
                header_map.insert(name, serde_json::Value::Object(meta));
            }
        }
    }
    write_aligned_dma_header(&mut file, &header_map)?;

    for l in 0..num_layers {
        for exp in 0..num_experts {
            for (t_idx, &(_, _, _, byte_len)) in COALESCED_DMA_SPECS.iter().enumerate() {
                let mut buf = vec![0u8; byte_len];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = deterministic_tensor_byte(l, t_idx, exp, i);
                }
                file.write_all(&buf)?;
            }
        }
    }
    file.flush()?;
    Ok(TempDirectDmaFile::new(path))
}

#[test]
fn test_packed_expert_bundle_direct_dma_zero_alloc_and_parity() {
    let _lock = TEST_MUTEX.lock().expect("acquire test lock");
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file = create_packed_dma_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
        .expect("create packed dma safetensors");

    let direct_io = Arc::new(DirectIoReader::open(temp_file.path()).expect("open packed reader"));
    let store = ExpertStore::open(temp_file.path()).expect("open packed store");
    let slot_pool: Arc<dyn SlotPool> = Arc::new(create_test_slot_pool(
        TEST_NUM_SLOTS,
        PACKED_DMA_STRIDE_BYTES,
    ));
    assert_eq!(direct_io.layout(), ExpertLayout::ContiguousBundle);

    let io_pool = IoPool::with_direct_io(
        Arc::clone(&direct_io),
        Arc::clone(&slot_pool),
        DEFAULT_IO_THREADS,
    );

    let warmup = [
        Ticket {
            id: TicketId::new(1),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(0),
            slot: SlotId::new(0),
            priority: Priority::High,
            timeline_signal: 0,
        },
        Ticket {
            id: TicketId::new(2),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(1),
            slot: SlotId::new(1),
            priority: Priority::High,
            timeline_signal: 0,
        },
    ];
    io_pool.submit_batch(&warmup).expect("warmup submit");
    io_pool.wait_tickets(&warmup).expect("warmup wait");

    let tickets = [
        Ticket {
            id: TicketId::new(20),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(3),
            slot: SlotId::new(1),
            priority: Priority::High,
            timeline_signal: 0,
        },
        Ticket {
            id: TicketId::new(21),
            layer: LayerIdx::new(1),
            expert: ExpertId::new(2),
            slot: SlotId::new(2),
            priority: Priority::Normal,
            timeline_signal: 0,
        },
    ];

    let mut tracker = AllocTrackingGuard::start();
    io_pool.submit_batch(&tickets).expect("packed submit");
    let (_nanos, bytes) = io_pool.wait_tickets(&tickets).expect("packed wait");
    let (alloc_count, alloc_bytes) = tracker.stop();
    assert_eq!(bytes, (tickets.len() * PACKED_DMA_STRIDE_BYTES) as u64);
    assert_eq!(
        alloc_count, 0,
        "EXPERT_BUNDLE_PACKED Direct DMA must perform 0 heap allocations (got {alloc_count}, {alloc_bytes} bytes)"
    );
    assert_eq!(alloc_bytes, 0);

    for ticket in &tickets {
        let mut slot_data = vec![0u8; PACKED_DMA_STRIDE_BYTES];
        slot_pool
            .read_slot(ticket.slot, &mut slot_data)
            .expect("read packed slot");
        let store_bundle = store
            .bundle(ticket.layer, ticket.expert)
            .expect("store packed bundle");
        let mut expected = vec![0u8; PACKED_DMA_STRIDE_BYTES];
        store_bundle.copy_to(&mut expected);
        assert_eq!(slot_data.as_slice(), expected.as_slice());
    }
}

#[test]
fn test_coalesced_non_4096_subtensors_direct_dma_zero_alloc() {
    let _lock = TEST_MUTEX.lock().expect("acquire test lock");
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_coalesced_per_expert_dma_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
            .expect("create coalesced per-expert safetensors");

    let direct_io = DirectIoReader::open_with_mode(temp_file.path(), DirectIoMode::Direct)
        .expect("open DirectIoReader");
    let store = ExpertStore::open(temp_file.path()).expect("open ExpertStore");
    let slot_pool = create_test_slot_pool(TEST_NUM_SLOTS, COALESCED_DMA_EXPERT_BYTES);

    for warm_idx in 0..2_u64 {
        let warmup = Ticket {
            id: TicketId::new(1 + warm_idx),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(0),
            slot: SlotId::new(0),
            priority: Priority::High,
            timeline_signal: 0,
        };
        direct_io
            .transfer_expert_to_slot(&slot_pool, &warmup)
            .expect("warmup coalesced transfer");
    }

    for slot_idx in 0..TEST_NUM_SLOTS {
        let layer = LayerIdx::new(slot_idx % TEST_NUM_LAYERS);
        let expert = ExpertId::new(slot_idx % TEST_NUM_EXPERTS);
        let slot = SlotId::new(slot_idx);
        let ranges = direct_io
            .bundle_tensor_ranges(layer, expert)
            .expect("ranges");
        assert_eq!(coalesce_contiguous_ranges(&ranges).len(), 1);

        let ticket = Ticket {
            id: TicketId::new((50 + slot_idx) as u64),
            layer,
            expert,
            slot,
            priority: Priority::High,
            timeline_signal: 0,
        };

        let mut tracker = AllocTrackingGuard::start();
        let written = direct_io
            .transfer_expert_to_slot(&slot_pool, &ticket)
            .expect("coalesced transfer");
        let (alloc_count, alloc_bytes) = tracker.stop();

        assert_eq!(written, COALESCED_DMA_EXPERT_BYTES);
        assert_eq!(alloc_count, 0);
        assert_eq!(alloc_bytes, 0);

        let mut slot_data = vec![0u8; COALESCED_DMA_EXPERT_BYTES];
        slot_pool
            .read_slot(slot, &mut slot_data)
            .expect("read slot");
        let store_bundle = store.bundle(layer, expert).expect("store bundle");
        let mut expected = vec![0u8; COALESCED_DMA_EXPERT_BYTES];
        store_bundle.copy_to(&mut expected);
        assert_eq!(slot_data.as_slice(), expected.as_slice());
    }
}
