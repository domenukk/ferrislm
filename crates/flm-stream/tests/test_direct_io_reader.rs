// verification-level: V5
//! Tests for Platform Direct I/O File Reader (`L71.A.1`).
//!
//! Verifies 4096-byte page-aligned unbuffered reads using `libc::O_DIRECT`,
//! clean fallback to `pread` on unaligned archives or unsupported filesystems,
//! bit-exact parity with `MmapSource`, and zero OS page-cache growth (`RssFile` delta <= 64 KiB).
#![cfg(test)]

use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicUsize, Ordering},
    },
};

use flm_common::{ExpertId, LayerIdx, SlotId};
use flm_safetensors::{
    ByteSource, METADATA_LAYOUT_EXPERT_BUNDLE_PACKED, METADATA_LAYOUT_KEY,
    PACKED_EXPERT_TENSOR_SUFFIX,
};
use flm_stream::{
    AlignedPageBuffer, DirectIoMode, DirectIoReader, ExpertStore, IoPool, PAGE_ALIGNMENT, Priority,
    Ticket, TicketId,
    direct_io::coalesce_contiguous_ranges,
    slots::{SlotPool, VulkanSlotPool},
    store::{
        BUNDLE_BYTES, EXPERT_DOWN_B_BYTES, EXPERT_DOWN_S_BYTES, EXPERT_DOWN_W_BYTES,
        EXPERT_GATE_B_BYTES, EXPERT_GATE_S_BYTES, EXPERT_GATE_W_BYTES, EXPERT_UP_B_BYTES,
        EXPERT_UP_S_BYTES, EXPERT_UP_W_BYTES, ExpertLayout,
    },
};

static TEST_FILE_COUNTER: AtomicUsize = AtomicUsize::new(1);
/// Process-wide serialization guard so sibling `mmap` / `FallbackPread` tests under `--test-threads >= 2`
/// do not fault file-backed pages into `/proc/self/status` `RssFile` while `test_direct_io_zero_rss_file_growth` measures it.
static RSS_FILE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_rss_file_test() -> MutexGuard<'static, ()> {
    RSS_FILE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

const TEST_NUM_LAYERS: usize = 2;
const TEST_NUM_EXPERTS: usize = 4;
const TEST_NUM_SLOTS: usize = 8;
#[cfg(target_os = "linux")]
const MAX_ALLOWED_RSS_FILE_GROWTH_KIB: u64 = 64;
#[cfg(target_os = "linux")]
const RSS_FILE_TEST_ITERATIONS: usize = 50;
const DISK_TEST_DIR: &str = "target/direct_io_test_data";

/// RAII temporary file that cleans up upon drop.
struct TempDirectIoFile {
    path: PathBuf,
}

impl TempDirectIoFile {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirectIoFile {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.path) {
            tracing::debug!(path = %self.path.display(), error = %err, "temporary file cleanup ignored");
        }
    }
}

#[cfg(target_os = "linux")]
fn read_rss_file_kib() -> Result<u64, Box<dyn std::error::Error>> {
    let content = std::fs::read_to_string("/proc/self/status")?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("RssFile:") {
            let part = rest
                .split_whitespace()
                .next()
                .ok_or("missing RssFile value")?;
            return Ok(part.parse::<u64>()?);
        }
    }
    Err("RssFile field not found in /proc/self/status".into())
}

/// Generate deterministic byte pattern for a given layer, expert, tensor, and byte offset.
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
) -> std::io::Result<TempDirectIoFile> {
    std::fs::create_dir_all(base_dir)?;
    let id = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = base_dir.join(format!(
        "aligned_model_{}_{}.safetensors",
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

    Ok(TempDirectIoFile::new(path))
}

fn create_unaligned_synthetic_safetensors(base_dir: &Path) -> std::io::Result<TempDirectIoFile> {
    std::fs::create_dir_all(base_dir)?;
    let id = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = base_dir.join(format!(
        "unaligned_model_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let per_exp_len = EXPERT_UP_W_BYTES;
    let mut current_offset = 0usize;
    let (name, val) = build_expert_meta(
        1,
        &mut current_offset,
        0,
        ("up_proj.weight", "U32", &[1, 512, 192], per_exp_len),
    );
    header_map.insert(name, val);

    let raw_header_json = serde_json::to_string(&header_map)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let header_bytes = raw_header_json.as_bytes();
    let header_len_u64 = u64::try_from(header_bytes.len())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

    file.write_all(&header_len_u64.to_le_bytes())?;
    file.write_all(header_bytes)?;

    let chunk = vec![0x42u8; per_exp_len];
    file.write_all(&chunk)?;
    file.flush()?;

    Ok(TempDirectIoFile::new(path))
}

#[test]
fn test_aligned_page_buffer() {
    let buf = AlignedPageBuffer::new(100).expect("aligned buffer creation");
    assert_eq!(buf.len(), 100);
    assert!(buf.capacity() >= 4096);
    assert_eq!(buf.capacity() % PAGE_ALIGNMENT, 0);
    assert!(buf.is_page_aligned());
    assert!(!buf.is_empty());

    let mut zeroed = AlignedPageBuffer::zeroed(4096).expect("zeroed buffer creation");
    assert_eq!(zeroed.len(), 4096);
    assert!(zeroed.is_page_aligned());
    assert!(zeroed.iter().all(|&b| b == 0));

    zeroed[0] = 0xAA;
    zeroed[4095] = 0x55;
    assert_eq!(zeroed[0], 0xAA);
    assert_eq!(zeroed[4095], 0x55);

    let large = AlignedPageBuffer::new(100_000).expect("large buffer creation");
    assert_eq!(large.len(), 100_000);
    assert!(large.capacity() >= 100_000);
    assert_eq!(large.capacity() % PAGE_ALIGNMENT, 0);
    assert!(large.is_page_aligned());
}

#[test]
fn test_direct_io_reader_open_and_mode() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_aligned_synthetic_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
            .expect("create aligned synthetic file");

    let reader = DirectIoReader::open(temp_file.path()).expect("open DirectIoReader");
    #[cfg(target_os = "linux")]
    assert_eq!(reader.mode(), DirectIoMode::Direct);

    let audit = reader.audit_alignment();
    assert_eq!(audit.unaligned_tensors, 0);
    assert!(audit.total_tensors > 0);
    assert_eq!(audit.required_alignment_bytes, PAGE_ALIGNMENT);
    assert!(reader.file_size() > 0);
}

#[test]
fn test_direct_io_parity_with_mmap_source() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_aligned_synthetic_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
            .expect("create aligned synthetic file");

    let direct_io = DirectIoReader::open(temp_file.path()).expect("open DirectIoReader");
    let store = ExpertStore::open(temp_file.path()).expect("open ExpertStore");

    for l in 0..TEST_NUM_LAYERS {
        for e in 0..TEST_NUM_EXPERTS {
            let layer_idx = LayerIdx::new(l);
            let expert_id = ExpertId::new(e);

            let store_bundle = store.bundle(layer_idx, expert_id).expect("store bundle");
            let dio_buffer = direct_io
                .read_expert_bundle(layer_idx, expert_id)
                .expect("direct_io bundle");

            assert_eq!(dio_buffer.len(), BUNDLE_BYTES);
            assert_eq!(dio_buffer.len(), store_bundle.total_bytes());

            let mut store_bytes = vec![0u8; BUNDLE_BYTES];
            store_bundle.copy_to(&mut store_bytes);

            assert_eq!(
                dio_buffer.as_slice(),
                store_bytes.as_slice(),
                "DirectIoReader and MmapSource must match byte-for-bit for layer {l} expert {e}"
            );
        }
    }
}

#[test]
#[cfg(target_os = "linux")]
fn test_direct_io_zero_rss_file_growth() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_aligned_synthetic_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
            .expect("create aligned synthetic file");

    let direct_io = DirectIoReader::open(temp_file.path()).expect("open DirectIoReader");

    #[cfg(target_os = "linux")]
    {
        let initial_rss_file = read_rss_file_kib().expect("read initial RssFile");

        for _ in 0..RSS_FILE_TEST_ITERATIONS {
            for l in 0..TEST_NUM_LAYERS {
                for e in 0..TEST_NUM_EXPERTS {
                    let layer_idx = LayerIdx::new(l);
                    let expert_id = ExpertId::new(e);
                    let buf = direct_io
                        .read_expert_bundle(layer_idx, expert_id)
                        .expect("read expert bundle");
                    assert_eq!(buf.len(), BUNDLE_BYTES);
                }
            }
        }

        let final_rss_file = read_rss_file_kib().expect("read final RssFile");
        let delta_kib = final_rss_file.saturating_sub(initial_rss_file);

        assert!(
            delta_kib <= MAX_ALLOWED_RSS_FILE_GROWTH_KIB,
            "Direct I/O page cache growth ({delta_kib} KiB) exceeded ceiling ({MAX_ALLOWED_RSS_FILE_GROWTH_KIB} KiB)"
        );
    }
}

#[test]
fn test_direct_io_unaligned_fallback() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_unaligned_synthetic_safetensors(&disk_dir).expect("create unaligned synthetic file");

    let reader = DirectIoReader::open(temp_file.path()).expect("open unaligned DirectIoReader");
    assert_eq!(reader.mode(), DirectIoMode::FallbackPread);

    let audit = reader.audit_alignment();
    assert!(audit.unaligned_tensors > 0);

    let mut buf = vec![0u8; EXPERT_UP_W_BYTES];
    let payload_offset = reader.header().payload_base_u64;
    reader
        .read_exact_at(payload_offset, &mut buf)
        .expect("read via fallback pread");
    assert!(buf.iter().all(|&b| b == 0x42));
}

#[test]
fn test_direct_io_forced_fallback_parity() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file = create_aligned_synthetic_safetensors(&disk_dir, 1, 2)
        .expect("create aligned synthetic file");

    let direct_reader = DirectIoReader::open(temp_file.path()).expect("open direct reader");
    let fallback_reader =
        DirectIoReader::open_with_mode(temp_file.path(), DirectIoMode::FallbackPread)
            .expect("open fallback reader");

    assert_eq!(fallback_reader.mode(), DirectIoMode::FallbackPread);

    let layer = LayerIdx::new(0);
    let expert = ExpertId::new(1);
    let b1 = direct_reader
        .read_expert_bundle(layer, expert)
        .expect("direct bundle");
    let b2 = fallback_reader
        .read_expert_bundle(layer, expert)
        .expect("fallback bundle");

    assert_eq!(b1.as_slice(), b2.as_slice());
}

#[test]
fn test_direct_io_tmpfs_fallback() {
    let _guard = lock_rss_file_test();
    let tmp_dir = std::env::temp_dir();
    let temp_file = create_aligned_synthetic_safetensors(&tmp_dir, 1, 2)
        .expect("create synthetic file in tmpfs");

    let reader = DirectIoReader::open(temp_file.path()).expect("open DirectIoReader on tmpfs");
    let layer = LayerIdx::new(0);
    let expert = ExpertId::new(0);
    let bundle = reader
        .read_expert_bundle(layer, expert)
        .expect("read bundle on tmpfs");
    assert_eq!(bundle.len(), BUNDLE_BYTES);
}

#[test]
fn test_io_pool_with_direct_io() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_aligned_synthetic_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
            .expect("create aligned synthetic file");

    let direct_io = Arc::new(DirectIoReader::open(temp_file.path()).expect("open direct reader"));
    let slot_pool: Arc<dyn SlotPool> =
        Arc::new(VulkanSlotPool::new_host(TEST_NUM_SLOTS, BUNDLE_BYTES).expect("create slot pool"));

    let io_pool = IoPool::with_direct_io(Arc::clone(&direct_io), Arc::clone(&slot_pool), 2);
    assert_eq!(io_pool.num_threads(), 2);
    assert!(io_pool.direct_io().is_some());
    assert!(io_pool.store().is_none());

    let tickets = vec![
        Ticket {
            id: TicketId::new(1),
            layer: LayerIdx::new(0),
            expert: ExpertId::new(0),
            slot: SlotId::new(0),
            priority: Priority::Normal,
            timeline_signal: 0,
        },
        Ticket {
            id: TicketId::new(2),
            layer: LayerIdx::new(1),
            expert: ExpertId::new(2),
            slot: SlotId::new(1),
            priority: Priority::High,
            timeline_signal: 0,
        },
    ];

    io_pool.submit_batch(&tickets).expect("submit tickets");
    let (nanos, bytes) = io_pool.wait_tickets(&tickets).expect("wait tickets");
    assert!(nanos > 0);
    assert_eq!(bytes, (tickets.len() * BUNDLE_BYTES) as u64);

    let bundle_0_0 = direct_io
        .read_expert_bundle(LayerIdx::new(0), ExpertId::new(0))
        .expect("bundle 0 0");
    let mut slot_0_bytes = vec![0u8; BUNDLE_BYTES];
    slot_pool
        .read_slot(SlotId::new(0), &mut slot_0_bytes)
        .expect("read slot 0");
    assert_eq!(slot_0_bytes.as_slice(), bundle_0_0.as_slice());

    let bundle_1_2 = direct_io
        .read_expert_bundle(LayerIdx::new(1), ExpertId::new(2))
        .expect("bundle 1 2");
    let mut slot_1_bytes = vec![0u8; BUNDLE_BYTES];
    slot_pool
        .read_slot(SlotId::new(1), &mut slot_1_bytes)
        .expect("read slot 1");
    assert_eq!(slot_1_bytes.as_slice(), bundle_1_2.as_slice());
}

#[test]
fn test_direct_io_byte_source_impl() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file =
        create_aligned_synthetic_safetensors(&disk_dir, 1, 2).expect("create aligned file");

    let direct_io = DirectIoReader::open(temp_file.path()).expect("open direct reader");
    assert_eq!(ByteSource::len(&direct_io), direct_io.file_size());

    let mut buf = [0u8; 8];
    ByteSource::read_exact_at(&direct_io, 0, &mut buf).expect("read header len prefix");
    let header_len = u64::from_le_bytes(buf);
    assert!(header_len > 0);

    assert!(ByteSource::advise(&direct_io, 0..4096, flm_safetensors::Advice::WillNeed).is_ok());
    ByteSource::warm(&direct_io, 0..4096);
}

const PACKED_TEST_STRIDE_BYTES: usize = 16_384;
const COALESCED_SUBTENSOR_SPECS: [(&str, &str, &[usize], usize); 9] = [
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
const COALESCED_EXPERT_TOTAL_BYTES: usize = 28_672;

fn write_page_aligned_safetensors_header(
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

fn create_packed_bundle_safetensors(
    base_dir: &Path,
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempDirectIoFile> {
    std::fs::create_dir_all(base_dir)?;
    let id = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = base_dir.join(format!(
        "packed_bundle_{}_{}.safetensors",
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
                &[num_experts, PACKED_TEST_STRIDE_BYTES],
                PACKED_TEST_STRIDE_BYTES,
            ),
        );
        header_map.insert(name, val);
    }
    write_page_aligned_safetensors_header(&mut file, &header_map)?;

    let mut row = vec![0u8; PACKED_TEST_STRIDE_BYTES];
    for l in 0..num_layers {
        for exp in 0..num_experts {
            for (i, b) in row.iter_mut().enumerate() {
                *b = deterministic_tensor_byte(l, 0, exp, i);
            }
            file.write_all(&row)?;
        }
    }
    file.flush()?;
    Ok(TempDirectIoFile::new(path))
}

fn create_contiguous_per_expert_non_4096_safetensors(
    base_dir: &Path,
    num_layers: usize,
    num_experts: usize,
) -> std::io::Result<TempDirectIoFile> {
    std::fs::create_dir_all(base_dir)?;
    let id = TEST_FILE_COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = base_dir.join(format!(
        "coalesced_per_exp_{}_{}.safetensors",
        std::process::id(),
        id
    ));
    let mut file = File::create(&path)?;

    let mut header_map = serde_json::Map::new();
    let mut current_offset = 0usize;
    for l in 0..num_layers {
        for exp in 0..num_experts {
            for &(suffix, dtype, shape, byte_len) in &COALESCED_SUBTENSOR_SPECS {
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
    write_page_aligned_safetensors_header(&mut file, &header_map)?;

    for l in 0..num_layers {
        for exp in 0..num_experts {
            for (t_idx, &(_, _, _, byte_len)) in COALESCED_SUBTENSOR_SPECS.iter().enumerate() {
                let mut buf = vec![0u8; byte_len];
                for (i, b) in buf.iter_mut().enumerate() {
                    *b = deterministic_tensor_byte(l, t_idx, exp, i);
                }
                file.write_all(&buf)?;
            }
        }
    }
    file.flush()?;
    Ok(TempDirectIoFile::new(path))
}

#[test]
fn test_direct_io_expert_bundle_packed_layout_and_mmap_parity() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file = create_packed_bundle_safetensors(&disk_dir, TEST_NUM_LAYERS, TEST_NUM_EXPERTS)
        .expect("create packed bundle safetensors");

    let direct_io = DirectIoReader::open(temp_file.path()).expect("open packed DirectIoReader");
    let store = ExpertStore::open(temp_file.path()).expect("open packed ExpertStore");

    assert_eq!(direct_io.layout(), ExpertLayout::ContiguousBundle);
    assert_eq!(store.layout(), ExpertLayout::ContiguousBundle);
    #[cfg(target_os = "linux")]
    assert_eq!(direct_io.mode(), DirectIoMode::Direct);

    for l in 0..TEST_NUM_LAYERS {
        for e in 0..TEST_NUM_EXPERTS {
            let layer_idx = LayerIdx::new(l);
            let expert_id = ExpertId::new(e);
            let ranges = direct_io
                .bundle_tensor_ranges(layer_idx, expert_id)
                .expect("packed bundle_tensor_ranges");
            let coalesced = coalesce_contiguous_ranges(&ranges);
            assert_eq!(coalesced.len(), 1);
            assert!(ranges.iter().skip(1).all(|(_, _, r)| r.is_empty()));

            let dio_buf = direct_io
                .read_expert_bundle(layer_idx, expert_id)
                .expect("read packed expert bundle");
            let store_bundle = store.bundle(layer_idx, expert_id).expect("store bundle");
            assert_eq!(dio_buf.len(), PACKED_TEST_STRIDE_BYTES);
            assert_eq!(store_bundle.total_bytes(), PACKED_TEST_STRIDE_BYTES);

            let mut expected = vec![0u8; PACKED_TEST_STRIDE_BYTES];
            store_bundle.copy_to(&mut expected);
            assert_eq!(dio_buf.as_slice(), expected.as_slice());
        }
    }
}

#[test]
fn test_direct_io_coalesces_contiguous_non_4096_subtensors() {
    let _guard = lock_rss_file_test();
    let disk_dir = PathBuf::from(DISK_TEST_DIR);
    let temp_file = create_contiguous_per_expert_non_4096_safetensors(
        &disk_dir,
        TEST_NUM_LAYERS,
        TEST_NUM_EXPERTS,
    )
    .expect("create contiguous per-expert archive");

    let direct_io = DirectIoReader::open_with_mode(temp_file.path(), DirectIoMode::Direct)
        .expect("open DirectIoReader in Direct mode");
    let store = ExpertStore::open(temp_file.path()).expect("open ExpertStore");
    assert_eq!(direct_io.layout(), ExpertLayout::PerExpert);

    for l in 0..TEST_NUM_LAYERS {
        for e in 0..TEST_NUM_EXPERTS {
            let layer_idx = LayerIdx::new(l);
            let expert_id = ExpertId::new(e);
            let ranges = direct_io
                .bundle_tensor_ranges(layer_idx, expert_id)
                .expect("per-expert ranges");
            // Individual scale/bias tensors are 512 B and 1024 B (not 4096-multiples),
            // but all 9 sub-tensors are contiguous and coalesce into 1 aligned 28,672 B span.
            let coalesced = coalesce_contiguous_ranges(&ranges);
            assert_eq!(coalesced.len(), 1);
            let span = &coalesced.as_slice()[0];
            assert_eq!(span.start % (PAGE_ALIGNMENT as u64), 0);
            assert_eq!((span.end - span.start), COALESCED_EXPERT_TOTAL_BYTES as u64);

            let dio_buf = direct_io
                .read_expert_bundle(layer_idx, expert_id)
                .expect("coalesced direct read");
            let store_bundle = store.bundle(layer_idx, expert_id).expect("store bundle");
            let mut expected = vec![0u8; COALESCED_EXPERT_TOTAL_BYTES];
            store_bundle.copy_to(&mut expected);
            assert_eq!(dio_buf.as_slice(), expected.as_slice());
        }
    }
}

/// Writes a safetensors shard holding single-element `F32` tensors in `names` order.
fn write_scalar_shard(path: &Path, names: &[&str]) {
    let width = size_of::<f32>();
    let entries: Vec<String> = names
        .iter()
        .enumerate()
        .map(|(idx, name)| {
            let (begin, end) = (idx * width, (idx + 1) * width);
            format!(r#""{name}":{{"dtype":"F32","shape":[1],"data_offsets":[{begin},{end}]}}"#)
        })
        .collect();
    let header = format!("{{{}}}", entries.join(","));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(bytes.len() + names.len() * width, 0);
    std::fs::write(path, bytes).expect("write shard");
}

/// Shard 1 holds a complete layer 0 and only `q_proj` of layer 1, so on its own it looks as if
/// layer 1 borrows layer 0's keys. Shard 2 holds the real tensor.
#[test]
fn test_shard_local_alias_does_not_shadow_tensor_declared_in_later_shard() {
    let pid = std::process::id();
    let files = [1, 2].map(|shard| {
        let name = format!("flm_split_layer_{pid}-0000{shard}-of-00002.safetensors");
        TempDirectIoFile::new(std::env::temp_dir().join(name))
    });
    let paths = files.each_ref().map(TempDirectIoFile::path);
    let split_key = "model.layers.1.self_attn.k_proj.weight";
    write_scalar_shard(
        paths[0],
        &[
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.1.self_attn.q_proj.weight",
        ],
    );
    write_scalar_shard(paths[1], &[split_key]);

    let reader = DirectIoReader::open_sharded(&paths).expect("open shards");
    let info = reader.tensor_info(split_key).expect("indexed tensor");
    assert_eq!(info.data_offsets, (0, size_of::<f32>() as u64));
}
