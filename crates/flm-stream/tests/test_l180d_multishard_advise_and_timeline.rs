// verification-level: V5
//! End-to-end `L180.D` verification for multi-shard `DirectIoReader` (`O_DIRECT`), coalesced
//! page-safe `advise_expert` across packed/shared-page expert tensors, `SlotMemoryPolicy::as_str`,
//! `MemoryPriority::Low` slot pool arenas, and `UploadTimelineGate` on unmapped discrete VRAM.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{DType, ExpertId, LayerIdx, SlotId};
#[cfg(unix)]
use flm_safetensors::advise::advise_syscall_count;
use flm_safetensors::{
    Advice, COMPONENT_SUFFIXES_UP_FIRST, EXPERT_BUNDLE_ALIGNMENT,
    advise::{reset_advise_syscall_count, system_page_size},
    repack_safetensors_in_place,
};
use flm_stream::{
    DirectIoReader, ExpertStore, IoPool, PAGE_ALIGNMENT, Priority, ShardIdx, SlotMemoryPolicy,
    SlotPlacementPolicy, SlotPool, Ticket, TicketId, VulkanSlotPool, store::QuantScheme,
};

const SAFETENSORS_PREFIX_LEN: usize = 8;
const TEST_SHARD_COUNT: usize = 4;
const TEST_NUM_EXPERTS: usize = 4;
const ALIGNED_WEIGHT_ROW_BYTES: usize = 4_096;
const ALIGNED_SCALE_ROW_BYTES: usize = 4_096;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct ScopedTempDir(PathBuf);

impl ScopedTempDir {
    fn new(tag: &str) -> TestResult<Self> {
        // Prefer `/var/tmp` on Linux so tests run on a real block filesystem supporting `O_DIRECT`
        // rather than `tmpfs` when available.
        let base = if cfg!(target_os = "linux") && Path::new("/var/tmp").is_dir() {
            PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = base.join(format!("flm-l180d-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir_all(&self.0) {
            tracing::trace!(path = %self.0.display(), error = %err, "temp dir cleanup note");
        }
    }
}

struct TensorEntry {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn write_aligned_safetensors(
    path: &Path,
    tensors: &[TensorEntry],
    metadata: &[(&str, &str)],
    header_alignment: usize,
) -> TestResult {
    let mut header_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta = serde_json::Map::new();
        for &(k, v) in metadata {
            meta.insert(k.to_owned(), serde_json::Value::String(v.to_owned()));
        }
        header_map.insert("__metadata__".to_owned(), serde_json::Value::Object(meta));
    }
    let mut offset = 0u64;
    for t in tensors {
        let start = offset;
        let end = start + u64::try_from(t.bytes.len())?;
        offset = end;
        header_map.insert(
            t.name.clone(),
            serde_json::json!({
                "dtype": t.dtype.as_safetensors_str(),
                "shape": t.shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let mut json_bytes = serde_json::to_vec(&header_map)?;
    let min_total = SAFETENSORS_PREFIX_LEN + json_bytes.len();
    let aligned_total = min_total.next_multiple_of(header_alignment.max(SAFETENSORS_PREFIX_LEN));
    let padded_header_len = aligned_total - SAFETENSORS_PREFIX_LEN;
    json_bytes.resize(padded_header_len, b' ');

    let payload_len: usize = tensors.iter().map(|t| t.bytes.len()).sum();
    let mut file_bytes = Vec::with_capacity(aligned_total + payload_len);
    file_bytes.extend_from_slice(&u64::try_from(padded_header_len)?.to_le_bytes());
    file_bytes.extend_from_slice(&json_bytes);
    for t in tensors {
        file_bytes.extend_from_slice(&t.bytes);
    }
    fs::write(path, &file_bytes)?;
    Ok(())
}

fn write_shard_index(dir: &Path, weight_map: &BTreeMap<String, String>) -> TestResult<PathBuf> {
    let index_path = dir.join("model.safetensors.index.json");
    let index_json = serde_json::json!({
        "metadata": { "total_size": 0 },
        "weight_map": weight_map,
    });
    fs::write(&index_path, serde_json::to_vec_pretty(&index_json)?)?;
    Ok(index_path)
}

fn deterministic_payload(seed: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| {
            let mixed = seed
                .wrapping_mul(131)
                .wrapping_add(i.wrapping_mul(17))
                .wrapping_add(i >> 8)
                .wrapping_add(29);
            match u8::try_from(mixed & 0xFF).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }
        })
        .collect()
}

fn build_four_shard_moe_checkpoint(dir: &Path) -> TestResult<usize> {
    // 4 shards holding 4 MoE layers:
    // - Shard 0: embed_tokens (non-expert) + layer 0 (up, gate, down)
    // - Shard 1: layer 1 (up, gate, down)
    // - Shard 2: layer 2 (up, gate, down) + layer 3 (up, gate)   <-- split-expert across shards 2 & 3!
    // - Shard 3: layer 3 (down) + lm_head (non-expert)
    let mut shard_tensors: [Vec<TensorEntry>; TEST_SHARD_COUNT] =
        [const { Vec::new() }; TEST_SHARD_COUNT];
    let mut weight_map = BTreeMap::new();

    shard_tensors[0].push(TensorEntry {
        name: "model.embed_tokens.weight".to_owned(),
        dtype: DType::BF16,
        shape: vec![64, 32],
        bytes: deterministic_payload(1, PAGE_ALIGNMENT),
    });
    weight_map.insert(
        "model.embed_tokens.weight".to_owned(),
        "model-00001-of-00004.safetensors".to_owned(),
    );

    let projs = ["up_proj", "gate_proj", "down_proj"];
    let parts = [
        ("weight", DType::U32, ALIGNED_WEIGHT_ROW_BYTES),
        ("scales", DType::BF16, ALIGNED_SCALE_ROW_BYTES),
        ("biases", DType::BF16, ALIGNED_SCALE_ROW_BYTES),
    ];

    for layer in 0..4usize {
        for (p_idx, proj) in projs.iter().enumerate() {
            let shard_idx: usize = match (layer, *proj) {
                (0, _) => 0,
                (1, _) => 1,
                (2, _) | (3, "up_proj" | "gate_proj") => 2,
                _ => 3,
            };
            let shard_name = format!(
                "model-{:05}-of-{TEST_SHARD_COUNT:05}.safetensors",
                shard_idx + 1
            );
            for (k_idx, &(part, dtype, row_bytes)) in parts.iter().enumerate() {
                let name = format!("model.layers.{layer}.mlp.experts.{proj}.{part}");
                let total_bytes = TEST_NUM_EXPERTS * row_bytes;
                let elem_bytes = dtype.size_bytes();
                let cols = row_bytes.div_euclid(elem_bytes);
                let seed = 100 + layer * 37 + p_idx * 11 + k_idx * 3;
                if let Some(bucket) = shard_tensors.get_mut(shard_idx) {
                    bucket.push(TensorEntry {
                        name: name.clone(),
                        dtype,
                        shape: vec![TEST_NUM_EXPERTS, cols],
                        bytes: deterministic_payload(seed, total_bytes),
                    });
                }
                weight_map.insert(name, shard_name.clone());
            }
        }
    }

    shard_tensors[3].push(TensorEntry {
        name: "lm_head.weight".to_owned(),
        dtype: DType::BF16,
        shape: vec![64, 32],
        bytes: deterministic_payload(999, PAGE_ALIGNMENT),
    });
    weight_map.insert(
        "lm_head.weight".to_owned(),
        "model-00004-of-00004.safetensors".to_owned(),
    );

    for (idx, entries) in shard_tensors.iter().enumerate() {
        let shard_name = format!("model-{:05}-of-{TEST_SHARD_COUNT:05}.safetensors", idx + 1);
        write_aligned_safetensors(
            &dir.join(shard_name),
            entries,
            &[("bits", "4"), ("group_size", "64")],
            PAGE_ALIGNMENT,
        )?;
    }
    let _index_path = write_shard_index(dir, &weight_map)?;

    Ok(3 * (ALIGNED_WEIGHT_ROW_BYTES + 2 * ALIGNED_SCALE_ROW_BYTES))
}

#[test]
fn test_multishard_direct_io_four_shards_and_split_expert_matches_mmap() -> TestResult {
    let dir = ScopedTempDir::new("multishard-dio")?;
    let expected_bundle_bytes = build_four_shard_moe_checkpoint(dir.path())?;

    let store = Arc::new(ExpertStore::open(dir.path()).expect("open sharded ExpertStore"));
    let reader = Arc::new(
        DirectIoReader::open_dir_with_quant(dir.path(), store.quant())
            .expect("open 4-shard DirectIoReader from directory"),
    );
    assert_eq!(reader.shard_count(), TEST_SHARD_COUNT);
    assert!(reader.audit_alignment().all_aligned());

    #[cfg(unix)]
    {
        let mut seen_fds = std::collections::HashSet::new();
        for s in 0..TEST_SHARD_COUNT {
            let (fd, len) = reader
                .shard_fd_and_len(ShardIdx::new(s))
                .expect("shard fd and len present");
            assert!(fd >= 0, "shard {s} must hold a live fd");
            assert!(
                len > PAGE_ALIGNMENT as u64,
                "shard {s} must have non-trivial length"
            );
            assert!(
                seen_fds.insert(fd),
                "each shard must own a distinct open fd"
            );
        }
    }

    // Verify layer 3 spans shards 2 and 3 (split-expert across a shard boundary).
    let split_spans = reader
        .bundle_shard_ranges(LayerIdx::new(3), ExpertId::new(1))
        .expect("resolve split expert shard ranges");
    assert_eq!(split_spans[0].2.shard, ShardIdx::new(2)); // up_proj.weight on shard 2
    assert_eq!(split_spans[3].2.shard, ShardIdx::new(2)); // gate_proj.weight on shard 2
    assert_eq!(split_spans[6].2.shard, ShardIdx::new(3)); // down_proj.weight on shard 3

    // Byte-exact parity across ALL 4 layers * 4 experts via both read_expert_bundle and IoPool.
    let pool: Arc<dyn SlotPool> = Arc::new(
        VulkanSlotPool::new_host_page_aligned(4, expected_bundle_bytes)
            .expect("create page-aligned slot pool"),
    );
    let io_pool = IoPool::with_direct_io(Arc::clone(&reader), Arc::clone(&pool), 2);
    let mut mmap_bytes = vec![0u8; expected_bundle_bytes];
    let mut slot_readback = vec![0u8; expected_bundle_bytes];

    for layer in 0..4usize {
        let tickets: Vec<Ticket> = (0..TEST_NUM_EXPERTS)
            .map(|exp| Ticket {
                id: TicketId::new((layer * TEST_NUM_EXPERTS + exp + 1) as u64),
                layer: LayerIdx::new(layer),
                expert: ExpertId::new(exp),
                slot: SlotId::new(exp),
                priority: Priority::High,
                timeline_signal: 0,
            })
            .collect();
        io_pool
            .submit_batch(&tickets)
            .expect("submit multishard batch");
        io_pool
            .wait_tickets(&tickets)
            .expect("wait multishard batch");

        for exp in 0..TEST_NUM_EXPERTS {
            let mmap_bundle = store
                .bundle(LayerIdx::new(layer), ExpertId::new(exp))
                .expect("mmap bundle");
            assert_eq!(mmap_bundle.copy_to(&mut mmap_bytes), expected_bundle_bytes);

            let dio_buf = reader
                .read_expert_bundle(LayerIdx::new(layer), ExpertId::new(exp))
                .expect("direct_io read_expert_bundle");
            assert_eq!(
                dio_buf.as_slice(),
                mmap_bytes.as_slice(),
                "DirectIoReader vs mmap mismatch at layer {layer} expert {exp}"
            );

            pool.read_slot(SlotId::new(exp), &mut slot_readback)
                .expect("read slot");
            assert_eq!(
                slot_readback, mmap_bytes,
                "IoPool(DirectIoReader) slot vs mmap mismatch at layer {layer} expert {exp}"
            );
        }
    }

    // Also verify 3-shard packed_sb checkpoint parity and path-traversal rejection.
    let psb_dir = ScopedTempDir::new("multishard-packed-sb")?;
    let mut psb_map = BTreeMap::new();
    for shard in 0..3usize {
        let sname = format!("model-{:05}-of-00003.safetensors", shard + 1);
        let mut entries = Vec::new();
        for (p_i, proj) in ["up_proj", "gate_proj", "down_proj"].iter().enumerate() {
            let w_name = format!("model.layers.{shard}.mlp.experts.{proj}.weight");
            let sb_name = format!("model.layers.{shard}.mlp.experts.{proj}.packed_sb");
            entries.push(TensorEntry {
                name: w_name.clone(),
                dtype: DType::U32,
                shape: vec![2, ALIGNED_WEIGHT_ROW_BYTES.div_euclid(4)],
                bytes: deterministic_payload(500 + shard * 13 + p_i, 2 * ALIGNED_WEIGHT_ROW_BYTES),
            });
            entries.push(TensorEntry {
                name: sb_name.clone(),
                dtype: DType::U32,
                shape: vec![2, ALIGNED_SCALE_ROW_BYTES.div_euclid(4)],
                bytes: deterministic_payload(700 + shard * 13 + p_i, 2 * ALIGNED_SCALE_ROW_BYTES),
            });
            psb_map.insert(w_name, sname.clone());
            psb_map.insert(sb_name, sname.clone());
        }
        write_aligned_safetensors(
            &psb_dir.join(&sname),
            &entries,
            &[("bits", "4")],
            PAGE_ALIGNMENT,
        )?;
    }
    let _psb_idx = write_shard_index(psb_dir.path(), &psb_map)?;
    let psb_store = ExpertStore::open(psb_dir.path())?;
    let psb_reader = DirectIoReader::open_dir_with_quant(
        psb_dir.path(),
        QuantScheme::Affine4Bit { group_size: 64 },
    )?;
    assert_eq!(psb_reader.shard_count(), 3);
    for layer in 0..3usize {
        for exp in 0..2usize {
            let b = psb_store.bundle(LayerIdx::new(layer), ExpertId::new(exp))?;
            let mut expected = vec![0u8; b.total_bytes()];
            assert_eq!(b.copy_to(&mut expected), expected.len());
            let got = psb_reader.read_expert_bundle(LayerIdx::new(layer), ExpertId::new(exp))?;
            assert_eq!(got.as_slice(), expected.as_slice());
        }
    }

    let bad_dir = ScopedTempDir::new("bad-index")?;
    let mut bad_map = BTreeMap::new();
    bad_map.insert(
        "model.layers.0.mlp.experts.up_proj.weight".to_owned(),
        "../escape.safetensors".to_owned(),
    );
    let _bad_idx = write_shard_index(bad_dir.path(), &bad_map)?;
    assert!(
        DirectIoReader::open(bad_dir.path()).is_err(),
        "path traversal in model.safetensors.index.json must be rejected"
    );
    Ok(())
}

/// Reads bit 63 (`PM_PRESENT`, unprivileged on Linux) of `/proc/self/pagemap` for the virtual
/// page at `base_ptr + page_offset`, directly observing whether `madvise(MADV_DONTNEED)` zapped
/// or preserved the mapping's hardware page-table entry.
#[cfg(target_os = "linux")]
fn query_pte_present(
    base_ptr: *const u8,
    page_offset: usize,
    page_size: usize,
) -> TestResult<bool> {
    use std::os::unix::fs::FileExt;
    const PM_PRESENT_BIT: u64 = 1u64 << 63;
    let vaddr = base_ptr.addr() + page_offset;
    let vpn = u64::try_from(vaddr.div_euclid(page_size))?;
    let file = fs::File::open("/proc/self/pagemap")?;
    let mut raw = [0u8; 8];
    file.read_exact_at(&mut raw, vpn * 8)?;
    Ok((u64::from_ne_bytes(raw) & PM_PRESENT_BIT) != 0)
}

fn verify_shared_boundary_page_preservation(dir: &ScopedTempDir, page: usize) -> TestResult {
    // Each expert owns 2.25 pages (`2 * page + page / 4`), so:
    // - Expert 0 occupies `[1.00p, 3.25p)`
    // - Expert 1 occupies `[3.25p, 5.50p)`: shares head page `3p` with expert 0, owns 1 full
    //   exclusive interior page `4p`, and shares tail page `5p` with expert 2.
    // - Expert 2 occupies `[5.50p, 7.75p)`
    let half_page = page.div_euclid(2);
    let row_bytes = page * 2 + page.div_euclid(4);
    let boundary_path = dir.join("boundary_shared.safetensors");
    let e0_expected = deterministic_payload(801, row_bytes);
    let e1_expected = deterministic_payload(802, row_bytes);
    let e2_expected = deterministic_payload(803, row_bytes);
    let mut combined = Vec::with_capacity(row_bytes * 3);
    combined.extend_from_slice(&e0_expected);
    combined.extend_from_slice(&e1_expected);
    combined.extend_from_slice(&e2_expected);
    let boundary_tensors = vec![
        TensorEntry {
            name: "model.layers.0.mlp.experts.up_proj.weight".to_owned(),
            dtype: DType::U8,
            shape: vec![3, row_bytes],
            bytes: combined,
        },
        TensorEntry {
            name: "model.layers.0.mlp.experts.gate_proj.weight".to_owned(),
            dtype: DType::U8,
            shape: vec![3, half_page],
            bytes: deterministic_payload(804, 3 * half_page),
        },
        TensorEntry {
            name: "model.layers.0.mlp.experts.down_proj.weight".to_owned(),
            dtype: DType::U8,
            shape: vec![3, half_page],
            bytes: deterministic_payload(805, 3 * half_page),
        },
    ];
    write_aligned_safetensors(&boundary_path, &boundary_tensors, &[], page)?;
    let boundary_store = ExpertStore::open(&boundary_path)?;

    // Touch every byte across all 3 experts so all shared and interior pages are faulted in.
    let full_mmap = boundary_store.safetensors().as_slice();
    let checksum_before: u64 = full_mmap.iter().map(|&b| u64::from(b)).sum();
    assert!(checksum_before > 0);

    let e1_range = boundary_store.safetensors().row_range(
        "model.layers.0.mlp.experts.up_proj.weight",
        ExpertId::new(1),
    )?;
    #[cfg(target_os = "linux")]
    let shared_head_page = e1_range.start.div_euclid(page) * page;
    let exclusive_mid_page = e1_range.start.next_multiple_of(page);
    let shared_tail_page = e1_range.end.div_euclid(page) * page;
    assert_eq!(exclusive_mid_page + page, shared_tail_page);

    #[cfg(target_os = "linux")]
    {
        let base = full_mmap.as_ptr();
        assert!(query_pte_present(base, shared_head_page, page)?);
        assert!(query_pte_present(base, exclusive_mid_page, page)?);
        assert!(query_pte_present(base, shared_tail_page, page)?);
    }

    reset_advise_syscall_count();
    boundary_store.advise_expert(LayerIdx::new(0), ExpertId::new(1), Advice::DontNeed);
    #[cfg(unix)]
    assert_eq!(
        advise_syscall_count(),
        1,
        "only up_proj.weight's single interior page may be passed to MADV_DONTNEED"
    );

    #[cfg(target_os = "linux")]
    {
        let base = full_mmap.as_ptr();
        assert!(
            query_pte_present(base, shared_head_page, page)?,
            "shared leading 4 KiB boundary page holding neighbor expert 0 MUST stay resident"
        );
        assert!(
            !query_pte_present(base, exclusive_mid_page, page)?,
            "exclusive interior 4 KiB page of expert 1 MUST be evicted by Advice::DontNeed"
        );
        assert!(
            query_pte_present(base, shared_tail_page, page)?,
            "shared trailing 4 KiB boundary page holding neighbor expert 2 MUST stay resident"
        );
    }

    // Verify 100% byte-exact integrity of neighboring experts 0 and 2 (and expert 1 on re-fault).
    let e0_after = boundary_store.safetensors().row_bytes(
        "model.layers.0.mlp.experts.up_proj.weight",
        ExpertId::new(0),
    )?;
    let e2_after = boundary_store.safetensors().row_bytes(
        "model.layers.0.mlp.experts.up_proj.weight",
        ExpertId::new(2),
    )?;
    let e1_after = boundary_store.safetensors().row_bytes(
        "model.layers.0.mlp.experts.up_proj.weight",
        ExpertId::new(1),
    )?;
    assert_eq!(e0_after, e0_expected.as_slice());
    assert_eq!(e2_after, e2_expected.as_slice());
    assert_eq!(e1_after, e1_expected.as_slice());
    Ok(())
}

#[test]
fn test_advise_expert_coalesces_ranges_recognizes_packed_names_and_preserves_boundary_pages()
-> TestResult {
    let dir = ScopedTempDir::new("advise-coalesce")?;
    let page = system_page_size();

    // 1. Contiguous 9-subtensor per-expert layout: must issue 1 madvise per advise_expert (not 9),
    //    i.e. 2 syscalls total across WillNeed + DontNeed instead of 18.
    let per_exp_path = dir.join("per_expert.safetensors");
    let mut per_exp_tensors = Vec::new();
    for exp in 0..2usize {
        for proj in ["up_proj", "gate_proj", "down_proj"] {
            for (part, bytes) in [("weight", page * 2), ("scales", page), ("biases", page)] {
                per_exp_tensors.push(TensorEntry {
                    name: format!("model.layers.0.mlp.experts.{exp}.{proj}.{part}"),
                    dtype: DType::U8,
                    shape: vec![bytes],
                    bytes: deterministic_payload(exp * 31 + bytes, bytes),
                });
            }
        }
    }
    write_aligned_safetensors(&per_exp_path, &per_exp_tensors, &[], page)?;
    let per_exp_store = ExpertStore::open(&per_exp_path)?;

    reset_advise_syscall_count();
    let will_spans =
        per_exp_store.advise_expert_coalesced(LayerIdx::new(0), ExpertId::new(0), Advice::WillNeed);
    #[cfg(unix)]
    let will_syscalls = advise_syscall_count();
    reset_advise_syscall_count();
    let dont_spans =
        per_exp_store.advise_expert_coalesced(LayerIdx::new(0), ExpertId::new(0), Advice::DontNeed);
    #[cfg(unix)]
    let dont_syscalls = advise_syscall_count();
    assert_eq!(
        will_spans, 1,
        "9 contiguous expert subtensors must coalesce to 1 WillNeed span"
    );
    assert_eq!(
        dont_spans, 1,
        "9 contiguous expert subtensors must coalesce to 1 DontNeed span"
    );
    #[cfg(unix)]
    {
        assert_eq!(
            will_syscalls, 1,
            "expected 1 WillNeed madvise syscall, got {will_syscalls}"
        );
        assert_eq!(
            dont_syscalls, 1,
            "expected 1 DontNeed madvise syscall, got {dont_syscalls}"
        );
    }

    // 2. Packed `.expert_bundle`, `.packed_sb`, and fused `gate_up_proj.packed_sb` recognition.
    let packed_path = dir.join("packed_bundle.safetensors");
    let align_bytes = usize::try_from(EXPERT_BUNDLE_ALIGNMENT)?;
    let packed_src: Vec<TensorEntry> = COMPONENT_SUFFIXES_UP_FIRST
        .iter()
        .enumerate()
        .map(|(i, suffix)| TensorEntry {
            name: format!("model.layers.0.mlp.experts.{suffix}"),
            dtype: DType::U8,
            shape: vec![4, page * 2],
            bytes: deterministic_payload(200 + i, 4 * page * 2),
        })
        .collect();
    write_aligned_safetensors(&packed_path, &packed_src, &[], align_bytes)?;
    let receipt = repack_safetensors_in_place(&packed_path)?;
    assert_eq!(receipt.layers_repacked, 1);
    let packed_store = ExpertStore::open(&packed_path)?;
    reset_advise_syscall_count();
    let packed_spans =
        packed_store.advise_expert_coalesced(LayerIdx::new(0), ExpertId::new(2), Advice::WillNeed);
    assert_eq!(
        packed_spans, 1,
        "packed .expert_bundle must emit 1 advised span"
    );
    #[cfg(unix)]
    assert_eq!(
        advise_syscall_count(),
        1,
        "packed .expert_bundle must execute 1 madvise"
    );
    let loc = packed_store.measure_read_locality(LayerIdx::new(0), ExpertId::new(2))?;
    assert_eq!(loc.chunk_count, 1);
    assert_eq!(loc.total_seek_distance, 0);

    let fused_psb_path = dir.join("fused_packed_sb.safetensors");
    let half_page = page.div_euclid(2);
    let eighth_page = page.div_euclid(8);
    let fused_tensors = vec![
        TensorEntry {
            name: "model.layers.0.mlp.experts.gate_up_proj.weight".to_owned(),
            dtype: DType::U32,
            shape: vec![4, half_page],
            bytes: deterministic_payload(401, 4 * page * 2),
        },
        TensorEntry {
            name: "model.layers.0.mlp.experts.gate_up_proj.packed_sb".to_owned(),
            dtype: DType::U32,
            shape: vec![4, eighth_page],
            bytes: deterministic_payload(402, 4 * half_page),
        },
        TensorEntry {
            name: "model.layers.0.mlp.experts.down_proj.weight".to_owned(),
            dtype: DType::U32,
            shape: vec![4, half_page],
            bytes: deterministic_payload(403, 4 * page * 2),
        },
        TensorEntry {
            name: "model.layers.0.mlp.experts.down_proj.packed_sb".to_owned(),
            dtype: DType::U32,
            shape: vec![4, eighth_page],
            bytes: deterministic_payload(404, 4 * half_page),
        },
    ];
    write_aligned_safetensors(&fused_psb_path, &fused_tensors, &[], page)?;
    let fused_store = ExpertStore::open(&fused_psb_path)?;
    reset_advise_syscall_count();
    let fused_spans =
        fused_store.advise_expert_coalesced(LayerIdx::new(0), ExpertId::new(1), Advice::WillNeed);
    assert!(
        fused_spans >= 2,
        "fused gate_up_proj + down_proj with packed_sb must be advised"
    );
    #[cfg(unix)]
    assert_eq!(usize::try_from(advise_syscall_count())?, fused_spans);

    // Sub-page packed_sb rows (page / 2 each) have 0 interior pages under DontNeed, while the 2-page
    // weight rows each have 2 interior pages -> only the 2 weight spans invoke DontNeed syscalls.
    reset_advise_syscall_count();
    fused_store.advise_expert(LayerIdx::new(0), ExpertId::new(1), Advice::DontNeed);
    #[cfg(unix)]
    assert_eq!(
        advise_syscall_count(),
        2,
        "sub-page packed_sb rows sharing boundary pages must skip DontNeed syscalls"
    );

    verify_shared_boundary_page_preservation(&dir, page)
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_unmapped_vulkan_slot_pool_timeline_gate_and_memory_priority() -> TestResult {
    assert_eq!(SlotPlacementPolicy::Device.as_str(), "Device");
    assert_eq!(
        SlotPlacementPolicy::UnifiedDeviceLocal.as_str(),
        "UnifiedDeviceLocal"
    );
    assert!(!SlotPlacementPolicy::Device.prefers_host_mapping());
    assert!(SlotPlacementPolicy::UnifiedDeviceLocal.prefers_host_mapping());
    assert_eq!(
        SlotMemoryPolicy::as_str(gpu_compute::vulkan::MemoryPolicy::Device),
        "Device"
    );
    assert_eq!(
        SlotMemoryPolicy::as_str(gpu_compute::vulkan::MemoryPolicy::UnifiedDeviceLocal),
        "UnifiedDeviceLocal"
    );

    let ctx = match gpu_compute::vulkan::Context::new() {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(error = %err, "Vulkan unavailable; skipping unmapped UploadTimelineGate test");
            return Ok(());
        }
    };

    let dir = ScopedTempDir::new("vk-unmapped-timeline")?;
    let bundle_bytes = build_four_shard_moe_checkpoint(dir.path())?;
    let store = ExpertStore::open(dir.path()).expect("open reference ExpertStore");
    let reader = Arc::new(
        DirectIoReader::open_dir_with_quant(dir.path(), store.quant())
            .expect("open 4-shard DirectIoReader"),
    );

    let low_before = ctx.memory_priority_alloc_count(gpu_compute::device::MemoryPriority::Low);
    let hw_before = ctx.memory_priority_hw_chained_count();

    // Force an unmapped Device slot pool (`>= 64 KiB` -> pure DEVICE_LOCAL Heap 0 on discrete GPUs).
    let vk_pool = Arc::new(
        VulkanSlotPool::new_with_slot_size(
            &ctx,
            4,
            bundle_bytes,
            gpu_compute::vulkan::MemoryPolicy::Device,
        )
        .expect("allocate unmapped Device VulkanSlotPool"),
    );
    assert!(
        !vk_pool.is_mapped(),
        "Device policy VulkanSlotPool must be unmapped"
    );
    assert_eq!(
        vk_pool.memory_priority(),
        gpu_compute::device::MemoryPriority::Low
    );
    assert!(
        ctx.memory_priority_alloc_count(gpu_compute::device::MemoryPriority::Low) > low_before,
        "VulkanSlotPool must record a real MemoryPriority::Low allocation"
    );
    if ctx.has_memory_priority() {
        assert!(
            ctx.memory_priority_hw_chained_count() > hw_before,
            "VK_EXT_memory_priority must chain VkMemoryPriorityAllocateInfoEXT on hardware"
        );
    }

    // Also test High priority heap allocation on the same device to verify Low vs High distinction.
    let high_before = ctx.memory_priority_alloc_count(gpu_compute::device::MemoryPriority::High);
    let spine_buf = ctx
        .storage_uninit_with_priority::<u32>(4096, gpu_compute::device::MemoryPriority::High)
        .expect("allocate High priority spine buffer");
    assert_eq!(
        spine_buf.memory_priority(),
        gpu_compute::device::MemoryPriority::High
    );
    assert!(
        ctx.memory_priority_alloc_count(gpu_compute::device::MemoryPriority::High) > high_before
    );

    let backing_is_host_mapped = vk_pool
        .device_buffer()
        .expect("VulkanSlotPool must expose backing DeviceBuffer")
        .as_any()
        .downcast_ref::<gpu_compute::vulkan::Buffer<u8>>()
        .expect("VulkanSlotPool backing buffer must be vulkan::Buffer<u8>")
        .is_host_mapped();
    if ctx.transfer_queue().is_none() && !backing_is_host_mapped {
        assert!(
            !vk_pool.supports_upload_timeline_gate(),
            "single-queue unmapped pool must decline timeline gating to avoid wait-before-signal"
        );
        return Ok(());
    }
    assert!(
        vk_pool.supports_upload_timeline_gate(),
        "VulkanSlotPool with host-mapped backing or dedicated transfer queue MUST support UploadTimelineGate"
    );

    let Ok(sem) = ctx.timeline_semaphore(flm_stream::UploadTimelineGate::INITIAL_VALUE) else {
        tracing::warn!("Timeline semaphore unsupported; skipping live gated compute dispatch");
        return Ok(());
    };
    let sem = Arc::new(sem);
    let gate = Arc::new(flm_stream::UploadTimelineGate::new(Arc::clone(&sem)));
    let dyn_pool: Arc<dyn SlotPool> = vk_pool.clone();
    let io_pool = IoPool::with_direct_io(Arc::clone(&reader), Arc::clone(&dyn_pool), 2);
    io_pool.attach_upload_gate(Arc::clone(&gate));

    // Submit demand repairs for split-shard layer 3 (experts 0 and 2) into unmapped VRAM slots 0 & 1.
    let repair_tickets = [
        Ticket {
            id: TicketId::new(101),
            layer: LayerIdx::new(3),
            expert: ExpertId::new(0),
            slot: SlotId::new(0),
            priority: Priority::High,
            timeline_signal: 0,
        },
        Ticket {
            id: TicketId::new(102),
            layer: LayerIdx::new(3),
            expert: ExpertId::new(2),
            slot: SlotId::new(1),
            priority: Priority::High,
            timeline_signal: 0,
        },
    ];
    io_pool
        .submit_batch(&repair_tickets)
        .expect("submit timeline-gated unmapped repairs");
    let target_val = io_pool.last_timeline_target();
    assert!(target_val > 0, "demand batch must allocate timeline target");

    // Pre-submit a compute-queue copy reading directly out of the unmapped VRAM slots gated SOLELY
    // on `UploadTimelineGate(target_val)` (without calling `io_pool.wait_tickets` on the CPU first!).
    let readback_buf = gpu_compute::TypedBuffer::<u8>::storage(&ctx, bundle_bytes * 2)
        .expect("allocate verification buffer");
    let slot0_slice = vk_pool.slot_slice(SlotId::new(0)).expect("slot 0 slice");
    let slot1_slice = vk_pool.slot_slice(SlotId::new(1)).expect("slot 1 slice");
    let mut cmd = gpu_compute::CommandStream::new(Arc::new(ctx.clone()));
    cmd.begin().expect("begin cmd");
    cmd.copy_buffer_offsets(&slot0_slice, 0, &readback_buf, 0, bundle_bytes as u64)
        .expect("copy gated slot 0");
    cmd.copy_buffer_offsets(
        &slot1_slice,
        0,
        &readback_buf,
        bundle_bytes as u64,
        bundle_bytes as u64,
    )
    .expect("copy gated slot 1");
    cmd.submit_async_waiting_on_timeline(gate.raw_handle(), target_val)
        .expect("pre-submit compute stream gated on unmapped UploadTimelineGate");
    cmd.wait().expect("wait gated compute stream completion");

    assert_eq!(gate.current_value(), target_val);
    assert_eq!(sem.value().expect("query timeline value"), target_val);

    let gpu_observed = readback_buf
        .read()
        .expect("read back GPU-observed slot bytes");
    let mut expected0 = vec![0u8; bundle_bytes];
    let mut expected2 = vec![0u8; bundle_bytes];
    store
        .bundle(LayerIdx::new(3), ExpertId::new(0))
        .expect("ref bundle 0")
        .copy_to(&mut expected0);
    store
        .bundle(LayerIdx::new(3), ExpertId::new(2))
        .expect("ref bundle 2")
        .copy_to(&mut expected2);
    assert_eq!(
        &gpu_observed[..bundle_bytes],
        expected0.as_slice(),
        "gated compute queue must observe exact streamed bytes of expert 0 in unmapped VRAM"
    );
    assert_eq!(
        &gpu_observed[bundle_bytes..],
        expected2.as_slice(),
        "gated compute queue must observe exact streamed bytes of expert 2 in unmapped VRAM"
    );

    if !backing_is_host_mapped {
        let telemetry = ctx.staging_pool_telemetry();
        assert_eq!(telemetry.slot_count, 2);
        assert!(telemetry.uses_transfer_queue);
        assert!(
            telemetry.slot_submissions[0] + telemetry.slot_submissions[1] >= 2,
            "double-buffered StagingPool must execute independent slot uploads"
        );
    }
    Ok(())
}
