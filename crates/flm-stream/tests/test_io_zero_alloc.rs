// verification-level: V5
//! Tests for zero steady-state heap allocations in `IoPool`.
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::File,
    io::Write,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_safetensors::SafeTensors;
use flm_stream::{
    io::IoPool,
    residency::{Priority, Ticket, TicketId},
    slots::{SlotPool, VulkanSlotPool},
    store::{
        BUNDLE_BYTES, EXPERT_DOWN_B_BYTES, EXPERT_DOWN_S_BYTES, EXPERT_DOWN_W_BYTES,
        EXPERT_GATE_B_BYTES, EXPERT_GATE_S_BYTES, EXPERT_GATE_W_BYTES, EXPERT_UP_B_BYTES,
        EXPERT_UP_S_BYTES, EXPERT_UP_W_BYTES, ExpertStore,
    },
};

struct TrackingAllocator {
    allocs: AtomicUsize,
    track: AtomicBool,
}

impl TrackingAllocator {
    const fn new() -> Self {
        Self {
            allocs: AtomicUsize::new(0),
            track: AtomicBool::new(false),
        }
    }

    fn start_tracking(&self) {
        self.allocs.store(0, Ordering::SeqCst);
        self.track.store(true, Ordering::SeqCst);
    }

    fn stop_tracking(&self) -> usize {
        self.track.store(false, Ordering::SeqCst);
        self.allocs.load(Ordering::SeqCst)
    }
}

// SAFETY: TrackingAllocator delegates directly to System allocator while atomically incrementing counters.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if self.track.load(Ordering::SeqCst) {
            self.allocs.fetch_add(1, Ordering::SeqCst);
        }
        // SAFETY: The caller of GlobalAlloc::alloc guarantees that layout meets memory allocation requirements.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller of GlobalAlloc::dealloc guarantees that ptr was allocated by this allocator with layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator::new();

struct TempSafetensors {
    path: PathBuf,
}

impl Drop for TempSafetensors {
    fn drop(&mut self) {
        drop(std::fs::remove_file(&self.path));
    }
}

fn create_synthetic_expert_safetensors(
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempSafetensors> {
    let path = std::env::temp_dir().join(format!(
        "flm_test_zero_alloc_store_{}.safetensors",
        std::process::id(),
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    assert!(
        metadata
            .insert(
                "model_type".to_owned(),
                serde_json::Value::String("flm-test".to_owned()),
            )
            .is_none()
    );
    assert!(
        header_map
            .insert(
                "__metadata__".to_owned(),
                serde_json::Value::Object(metadata),
            )
            .is_none()
    );

    let per_expert_bytes: [(&str, &str, &[usize], usize); 9] = [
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
        for (suffix, dtype, shape, per_exp_len) in per_expert_bytes {
            let tensor_name = format!("model.layers.{l}.mlp.experts.{suffix}");
            let total_bytes = per_exp_len * num_experts;
            let mut tensor_meta = serde_json::Map::new();
            assert!(
                tensor_meta
                    .insert(
                        "dtype".to_owned(),
                        serde_json::Value::String(dtype.to_owned()),
                    )
                    .is_none()
            );
            assert!(
                tensor_meta
                    .insert(
                        "shape".to_owned(),
                        serde_json::Value::Array(
                            shape
                                .iter()
                                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                                .collect(),
                        ),
                    )
                    .is_none()
            );
            assert!(
                tensor_meta
                    .insert(
                        "data_offsets".to_owned(),
                        serde_json::Value::Array(vec![
                            serde_json::Value::Number(serde_json::Number::from(current_offset)),
                            serde_json::Value::Number(serde_json::Number::from(
                                current_offset + total_bytes
                            )),
                        ]),
                    )
                    .is_none()
            );
            current_offset += total_bytes;
            assert!(
                header_map
                    .insert(tensor_name, serde_json::Value::Object(tensor_meta))
                    .is_none()
            );
        }
    }

    let header_json = serde_json::to_string(&header_map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let header_bytes = header_json.as_bytes();
    let header_len = u64::try_from(header_bytes.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(header_bytes)?;

    let chunk = vec![0xEFu8; 64 * 1024];
    let mut written = 0usize;
    while written < current_offset {
        let to_write = (current_offset - written).min(chunk.len());
        if let Some(sub) = chunk.get(..to_write) {
            file.write_all(sub)?;
        }
        written += to_write;
    }
    file.flush()?;
    Ok(TempSafetensors { path })
}

#[test]
fn test_steady_state_zero_alloc() {
    let temp = create_synthetic_expert_safetensors(1, 2).expect("create synthetic safetensors");
    let st = SafeTensors::open(&temp.path).expect("open SafeTensors");
    let store = Arc::new(ExpertStore::new(Arc::new(st)));
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(2, BUNDLE_BYTES).expect("create host slot pool"));
    let pool = IoPool::new(store, slot_pool, 1);

    // Warm up
    let t = Ticket {
        id: TicketId::new(1),
        layer: LayerIdx::new(0),
        expert: ExpertId::new(0),
        slot: SlotId::new(0),
        priority: Priority::High,
        timeline_signal: 0,
    };

    pool.submit(t).expect("submit warmup ticket");
    pool.wait_tickets(&[t]).expect("wait warmup ticket");

    // Start tracking steady-state allocations
    ALLOCATOR.start_tracking();

    for i in 2..10 {
        let t = Ticket {
            id: TicketId::new(i),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(0),
            slot: SlotId::new(0),
            priority: Priority::High,
            timeline_signal: 0,
        };

        pool.submit(t).expect("submit steady-state ticket");
        pool.wait_tickets(&[t]).expect("wait steady-state ticket");
    }

    let allocs = ALLOCATOR.stop_tracking();
    assert_eq!(
        allocs, 0,
        "Steady state IO path must allocate exactly 0 bytes"
    );
}
