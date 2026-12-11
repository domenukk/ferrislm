//! Architectural and runtime capability evaluation of `VK_EXT_external_memory_host` (VK-26, L10.8, L38.A4, L38.A5).
//!
//! Investigates whether importing host memory-mapped pointers into Vulkan buffers via
//! `VK_EXT_external_memory_host` can remove the upload copy for expert weight streaming,
//! comparing it against the persistently-mapped [`crate::slots::SlotPool`] architecture.
//!
//! # Conclusions (`docs/design/gpu_and_streaming.md` §7.3, §7.5)
//! 1. **Alignment Constraints**: On Apple Silicon (ARM64), `minImportedHostPointerAlignment` is
//!    16,384 bytes (16 KiB); on `x86_64`, it is 4,096 bytes (4 KiB). Safetensors archives pack
//!    tensors contiguously after a variable-length JSON header without 4KB/16KB padding, violating
//!    the alignment requirements of `vkGetMemoryHostPointerPropertiesEXT`.
//! 2. **Virtual Memory Page Fault & Cache Considerations**: Importing file-backed `mmap` regions
//!    into GPU buffers subjects decode steps to OS virtual memory page fault latency and Unified
//!    Buffer Cache (UBC) eviction pressure, risking memory budget expansion under cold expert streaming.
//! 3. **Persistently-Mapped Slot Pool Advantage**: Reading expert weights into persistently mapped
//!    `UnifiedDeviceLocal` (or staging ring) GPU memory slots avoids host pointer import alignment
//!    failures and bounds host RSS strictly to the configured slot pool size.

use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[cfg(not(target_arch = "wasm32"))]
static PROBE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[cfg(not(target_arch = "wasm32"))]
use flm_common::Clock;
use flm_safetensors::SafeTensors;

/// Default benchmark iteration count.
pub const DEFAULT_DIRECT_IO_BENCH_ITERATIONS: usize = 5;
/// Default benchmark layer count in synthetic fixture.
pub const DEFAULT_BENCH_LAYERS: usize = 2;
/// Default benchmark expert count in synthetic fixture.
pub const DEFAULT_BENCH_EXPERTS: usize = 4;
/// Relative directory for benchmark fixture artifacts.
pub const DIR_TARGET_BENCH: &str = "target/direct_io_bench_data";
/// Process status `RssFile` prefix.
pub const STATUS_RSS_FILE_PREFIX: &str = "RssFile:";
/// Path to Linux process status file.
pub const PROC_STATUS_PATH: &str = "/proc/self/status";
/// Heading for Direct I/O vs mmap streaming benchmark.
pub const HEADING_DIRECT_IO_BENCH: &str = "Direct I/O vs mmap Streaming Benchmark";
/// Error string when synthetic fixture has no experts.
pub const ERR_EMPTY_FIXTURE: &str = "No readable experts found in fixture";

/// Minimum page alignment in bytes on standard `x86_64` architectures (4 KiB).
pub const MIN_PAGE_ALIGNMENT_X86_64: usize = 4096;
/// Minimum page alignment in bytes on Apple Silicon ARM64 architectures (16 KiB).
pub const MIN_PAGE_ALIGNMENT_ARM64: usize = 16384;
/// Default micro-benchmark probe size in bytes (1 MiB, strictly within <16 MB test RSS budget).
pub const DEFAULT_IO_PROBE_BYTES: usize = 1_048_576;

/// Canonical reason string explaining why VK-26 is rejected in favor of persistently mapped slots.
pub const RATIONALE_VK26_EVALUATION: &str = "VK-26 does not remove upload copy in practice: packed safetensors archives violate 4KB/16KB host pointer import alignment rules, whereas persistently mapped UnifiedDeviceLocal slots achieve zero-copy host-to-GPU visibility with bounded RSS.";

/// Architecture name string for [`StreamingArchitecture::UnifiedDeviceLocalDirectIo`].
pub const ARCH_NAME_DIRECT_IO: &str = "UnifiedDeviceLocal + Direct I/O";
/// Architecture name string for [`StreamingArchitecture::ExternalMemoryHostMmap`].
pub const ARCH_NAME_EXTERNAL_MEMORY_HOST: &str = "VK_EXT_external_memory_host (mmap)";
/// Architecture name string for [`StreamingArchitecture::StagingBufferCopy`].
pub const ARCH_NAME_STAGING_BUFFER: &str = "Discrete Staging Buffer Copy";

/// Title of the VK-26 external memory host evaluation Markdown report.
pub const TITLE_REPORT: &str = "Evaluation Report: VK-26 (`VK_EXT_external_memory_host`)";
/// Markdown section heading for summary verdict.
pub const HEADING_SUMMARY_VERDICT: &str = "Summary Verdict";
/// Markdown section heading for runtime micro-benchmark results.
pub const HEADING_RUNTIME_BENCHMARK: &str = "Runtime I/O Probe Measurements";

/// Field label for removes upload copy status.
pub const LABEL_REMOVES_UPLOAD_COPY: &str = "Removes Upload Copy in Practice";
/// Field label for recommended architecture.
pub const LABEL_RECOMMENDED_ARCH: &str = "Recommended Architecture";
/// Field label for driver extension supported.
pub const LABEL_DRIVER_SUPPORTED: &str = "Driver Extension Supported";
/// Field label for minimum imported host pointer alignment.
pub const LABEL_MIN_IMPORTED_ALIGNMENT: &str = "`minImportedHostPointerAlignment`";
/// Field label for evaluation rationale.
pub const LABEL_RATIONALE: &str = "Rationale";

/// Status string indicating affirmative / yes.
pub const STATUS_YES: &str = "Yes";
/// Status string indicating negative / no.
pub const STATUS_NO: &str = "No";
/// Status string indicating unsupported or none.
pub const STATUS_NONE_UNSUPPORTED: &str = "`None` (unsupported)";

/// Measurement unit string for bytes.
pub const UNIT_BYTES: &str = "bytes";
/// Measurement unit string for Megabytes per second.
pub const UNIT_MB_PER_SEC: &str = "MB/s";

/// Streaming memory architecture candidates evaluated for expert weight ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamingArchitecture {
    /// Persistent `UnifiedDeviceLocal` GPU memory slots populated directly from storage.
    UnifiedDeviceLocalDirectIo,
    /// `VK_EXT_external_memory_host` importing file-backed `mmap` pointers as `VkDeviceMemory`.
    ExternalMemoryHostMmap,
    /// Discrete GPU staging buffer fallback (`pread` into host ring buffer + `vkCmdCopyBuffer`).
    StagingBufferCopy,
}

impl StreamingArchitecture {
    /// Human-readable label for this streaming architecture.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::UnifiedDeviceLocalDirectIo => ARCH_NAME_DIRECT_IO,
            Self::ExternalMemoryHostMmap => ARCH_NAME_EXTERNAL_MEMORY_HOST,
            Self::StagingBufferCopy => ARCH_NAME_STAGING_BUFFER,
        }
    }
}

/// Evaluation verdict on whether `VK_EXT_external_memory_host` (VK-26) removes the upload copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExternalMemoryHostVerdict {
    /// VK-26 does NOT remove the upload copy in practice.
    DoesNotRemoveUploadCopy,
}

impl ExternalMemoryHostVerdict {
    /// Returns `true` if the verdict concludes that the upload copy is removed.
    #[must_use]
    pub const fn removes_copy(self) -> bool {
        match self {
            Self::DoesNotRemoveUploadCopy => false,
        }
    }
}

/// Live runtime micro-benchmark measurements comparing unaligned vs page-aligned host buffer reads.
#[derive(Debug, Clone, PartialEq)]
pub struct IoMicrobenchmarkResult {
    /// Number of bytes read in the micro-benchmark probe.
    pub probe_bytes: usize,
    /// Required page alignment in bytes verified during the aligned read.
    pub verified_alignment_bytes: usize,
    /// Starting memory address modulo `verified_alignment_bytes` for the aligned buffer (must be `0`).
    pub aligned_addr_rem: usize,
    /// Starting memory address modulo `verified_alignment_bytes` for the unaligned buffer (must be non-zero).
    pub unaligned_addr_rem: usize,
    /// Measured wall-clock duration for reading into an unaligned host buffer.
    pub unaligned_read_duration: Duration,
    /// Measured wall-clock duration for reading into a page-aligned host buffer.
    pub aligned_read_duration: Duration,
    /// Measured unaligned read bandwidth in MB/s (`probe_bytes / duration`).
    pub unaligned_bandwidth_mbs: f64,
    /// Measured aligned read bandwidth in MB/s (`probe_bytes / duration`).
    pub aligned_bandwidth_mbs: f64,
    /// Number of bytes verified against deterministic fixture pattern.
    pub verified_bytes: usize,
}

#[cfg(not(target_arch = "wasm32"))]
struct TempProbeFileGuard {
    path: PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for TempProbeFileGuard {
    fn drop(&mut self) {
        if self.path.exists()
            && let Err(err) = fs::remove_file(&self.path)
        {
            tracing::debug!(error = %err, path = %self.path.display(), "Failed to remove temp I/O probe file");
        }
    }
}

/// Execute a genuine runtime I/O micro-benchmark on a temporary fixture file of size `probe_bytes`,
/// measuring unaligned vs `alignment`-byte aligned host read latency and verifying payload integrity.
///
/// Error message indicating that host I/O micro-benchmarking is unsupported on wasm32.
pub const ERR_WASM_HOST_IO_UNSUPPORTED: &str = "host I/O microbenchmark is unsupported on wasm32";

#[cfg(target_arch = "wasm32")]
/// Run host I/O microbenchmark.
///
/// # Errors
/// Always returns [`crate::StreamError::Unsupported`] on wasm32.
pub fn run_host_io_microbenchmark(
    probe_bytes: usize,
    alignment: usize,
) -> crate::error::Result<IoMicrobenchmarkResult> {
    if probe_bytes == 0 && alignment == 0 {
        return Err(crate::StreamError::Unsupported(
            ERR_WASM_HOST_IO_UNSUPPORTED.into(),
        ));
    }
    Err(crate::StreamError::Unsupported(
        ERR_WASM_HOST_IO_UNSUPPORTED.into(),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn measure_and_verify_read(
    temp_path: &Path,
    backing: &mut [u8],
    offset: usize,
    expected: &[u8],
    label: &str,
) -> crate::error::Result<Duration> {
    let probe_bytes = expected.len();
    let start = Clock::now();
    {
        let mut f = File::open(temp_path)?;
        let slice = backing
            .get_mut(offset..offset.saturating_add(probe_bytes))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, format!("{label} slice bounds"))
            })?;
        f.read_exact(slice)?;
    }
    let duration = start.elapsed();

    let verified_slice = backing
        .get(offset..offset.saturating_add(probe_bytes))
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("{label} verify bounds"))
        })?;
    if verified_slice != expected {
        return Err(crate::StreamError::Io(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{label} read data integrity mismatch"),
        )));
    }
    Ok(duration)
}

#[cfg(not(target_arch = "wasm32"))]
/// Run host I/O microbenchmark.
///
/// # Errors
/// Returns [`crate::StreamError`] if `probe_bytes == 0`, `alignment` is not a positive power of two,
/// or file creation/read/verification fails.
pub fn run_host_io_microbenchmark(
    probe_bytes: usize,
    alignment: usize,
) -> crate::error::Result<IoMicrobenchmarkResult> {
    if probe_bytes == 0 {
        return Err(crate::StreamError::InvalidArgument(
            "probe_bytes must be greater than zero".into(),
        ));
    }
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(crate::StreamError::InvalidArgument(
            "alignment must be a positive power of two".into(),
        ));
    }

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let probe_idx = PROBE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_path = std::env::temp_dir().join(format!(
        "flm_vk26_io_probe_{}_{nanos}_{probe_idx}.bin",
        std::process::id()
    ));
    let _guard = TempProbeFileGuard {
        path: temp_path.clone(),
    };

    // Generate deterministic pattern and write to temporary probe file
    let expected: Vec<u8> = std::iter::repeat(0u8..251u8)
        .flatten()
        .take(probe_bytes)
        .collect();
    {
        let mut f = File::create(&temp_path)?;
        f.write_all(&expected)?;
        f.sync_all()?;
    }

    // Allocate backing storage with padding to guarantee both aligned and unaligned slices in safe Rust
    let pad = alignment.saturating_mul(2).max(64);
    let mut backing = vec![0u8; probe_bytes.saturating_add(pad)];
    let base_addr = backing.as_ptr() as usize;
    let aligned_offset = (alignment - (base_addr % alignment)) % alignment;
    let unaligned_offset = if aligned_offset
        .saturating_add(13)
        .saturating_add(probe_bytes)
        <= backing.len()
    {
        aligned_offset.saturating_add(13)
    } else {
        1
    };

    // 1. Measure and verify unaligned read
    let unaligned_addr_rem = (base_addr.saturating_add(unaligned_offset)) % alignment;
    let unaligned_read_duration = measure_and_verify_read(
        &temp_path,
        &mut backing,
        unaligned_offset,
        &expected,
        "unaligned",
    )?;

    // 2. Measure and verify aligned read
    let aligned_addr_rem = (base_addr.saturating_add(aligned_offset)) % alignment;
    let aligned_read_duration = measure_and_verify_read(
        &temp_path,
        &mut backing,
        aligned_offset,
        &expected,
        "aligned",
    )?;

    let probe_u32 = u32::try_from(probe_bytes).map_err(|e| {
        crate::error::StreamError::Core(flm_common::Error::InvalidShape(format!(
            "probe_bytes exceeds u32: {e}"
        )))
    })?;
    let mbs = f64::from(probe_u32) / (1024.0 * 1024.0);
    let unaligned_secs = unaligned_read_duration.as_secs_f64().max(1e-9);
    let aligned_secs = aligned_read_duration.as_secs_f64().max(1e-9);

    Ok(IoMicrobenchmarkResult {
        probe_bytes,
        verified_alignment_bytes: alignment,
        aligned_addr_rem,
        unaligned_addr_rem,
        unaligned_read_duration,
        aligned_read_duration,
        unaligned_bandwidth_mbs: mbs / unaligned_secs,
        aligned_bandwidth_mbs: mbs / aligned_secs,
        verified_bytes: probe_bytes,
    })
}

/// Result of auditing tensor start offsets in a safetensors archive against host pointer alignment.
#[derive(Debug, Clone, PartialEq)]
pub struct SafetensorsAlignmentAudit {
    /// Total number of tensor offsets evaluated.
    pub total_tensors: usize,
    /// Number of tensors whose file offset is a multiple of the required alignment.
    pub aligned_tensors: usize,
    /// Number of tensors whose file offset is unaligned.
    pub unaligned_tensors: usize,
    /// Required alignment in bytes (e.g. 16,384 or 4,096).
    pub required_alignment_bytes: usize,
    /// Fraction of tensors satisfying alignment in range `[0.0, 1.0]`.
    pub alignment_rate: f64,
}

impl SafetensorsAlignmentAudit {
    /// Returns `true` if all audited tensors satisfy the required page alignment.
    #[must_use]
    pub const fn all_aligned(&self) -> bool {
        self.unaligned_tensors == 0 && self.total_tensors > 0
    }
}

/// Audit an arbitrary slice of tensor start offsets against a required alignment.
#[must_use]
pub fn audit_offset_alignment(
    offsets: &[usize],
    required_alignment: usize,
) -> SafetensorsAlignmentAudit {
    let total_tensors = offsets.len();
    if total_tensors == 0 {
        return SafetensorsAlignmentAudit {
            total_tensors: 0,
            aligned_tensors: 0,
            unaligned_tensors: 0,
            required_alignment_bytes: required_alignment,
            alignment_rate: 0.0,
        };
    }

    let align = required_alignment.max(1);
    let mut aligned_tensors = 0usize;
    for &offset in offsets {
        if offset % align == 0 {
            aligned_tensors = aligned_tensors.saturating_add(1);
        }
    }
    let unaligned_tensors = total_tensors.saturating_sub(aligned_tensors);
    let aligned_f64 = match u32::try_from(aligned_tensors) {
        Ok(v) => f64::from(v),
        Err(err) => {
            tracing::debug!(%err, aligned_tensors, "aligned_tensors exceeded u32::MAX");
            f64::from(u32::MAX)
        }
    };
    let total_f64 = match u32::try_from(total_tensors) {
        Ok(v) => f64::from(v),
        Err(err) => {
            tracing::debug!(%err, total_tensors, "total_tensors exceeded u32::MAX");
            f64::from(u32::MAX)
        }
    };
    let alignment_rate = aligned_f64 / total_f64;

    SafetensorsAlignmentAudit {
        total_tensors,
        aligned_tensors,
        unaligned_tensors,
        required_alignment_bytes: align,
        alignment_rate,
    }
}

/// Audit a [`SafeTensors`] archive to determine whether its packed tensor offsets satisfy host pointer alignment.
#[must_use]
pub fn audit_safetensors_alignment(
    safetensors: &SafeTensors,
    required_alignment: usize,
) -> SafetensorsAlignmentAudit {
    let payload_base = safetensors.payload_base();
    let offsets: Vec<usize> = safetensors
        .tensors()
        .values()
        .map(|desc| payload_base.saturating_add(desc.data_offsets.0))
        .collect();

    audit_offset_alignment(&offsets, required_alignment)
}

/// Synchronize device-side `moe.device_topk_indices` for `layer` onto host [`crate::prefetch::PrefetchCoordinator`] (`L168.A.9`).
///
/// Completes any pending layer prefetches, records device LUT hits, and promotes any soft-miss
/// uncached experts via [`crate::prefetch::PrefetchCoordinator::record_and_promote_soft_miss_token_routing`].
///
/// # Errors
/// Returns [`crate::error::StreamError`] if completing in-flight prefetches or submitting repair tickets fails.
pub fn sync_host_routing(
    coordinator: &mut crate::prefetch::PrefetchCoordinator,
    layer: flm_common::LayerIdx,
    device_topk_indices: &[u32],
) -> crate::error::Result<usize> {
    coordinator.complete_layer_prefetches(layer)?;
    coordinator.record_device_lut_hits(layer, device_topk_indices);
    if coordinator.has_missing_experts(layer, device_topk_indices) {
        let routing = [(layer, device_topk_indices)];
        coordinator.record_and_promote_soft_miss_token_routing(&routing)
    } else {
        Ok(0)
    }
}

/// Empirical benchmark report comparing Direct I/O vs memory-mapped I/O (`L71.A.3`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct DirectIoVsMmapReport {
    /// Measured streaming read throughput for Direct I/O in MB/s.
    pub direct_io_bandwidth_mbs: f64,
    /// Measured streaming read throughput for mmap in MB/s.
    pub mmap_bandwidth_mbs: f64,
    /// Average latency in milliseconds to stream one complete expert bundle via Direct I/O.
    pub direct_io_expert_latency_ms: f64,
    /// Average latency in milliseconds to stream one complete expert bundle via mmap.
    pub mmap_expert_latency_ms: f64,
    /// Number of major page faults (`ru_majflt`) during Direct I/O streaming.
    pub direct_io_ru_majflt: u64,
    /// Number of major page faults (`ru_majflt`) during mmap streaming.
    pub mmap_ru_majflt: u64,
    /// Net delta in OS page cache memory (`/proc/self/status` `RssFile`) in bytes.
    pub rss_file_delta_bytes: i64,
    /// Active mode of Direct I/O reader (`"Direct"` or `"FallbackPread"`).
    pub direct_io_mode: String,
}

impl DirectIoVsMmapReport {
    /// Format this report as a Markdown table.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let speedup = if self.mmap_bandwidth_mbs > 0.0 {
            ((self.direct_io_bandwidth_mbs - self.mmap_bandwidth_mbs) / self.mmap_bandwidth_mbs)
                * 100.0
        } else {
            0.0
        };
        format!(
            "### {HEADING_DIRECT_IO_BENCH}\n\n\
             - **Mode**: `{}`\n\
             | Metric | Direct I/O | mmap | Diff / Speedup |\n\
             | :--- | :--- | :--- | :--- |\n\
             | Throughput | `{:.2} MB/s` | `{:.2} MB/s` | `{:+.1}%` |\n\
             | Expert Latency | `{:.3} ms` | `{:.3} ms` | `{:+.3} ms` |\n\
             | Major Page Faults (`ru_majflt`) | `{}` | `{}` | `{:+} ` |\n\
             | OS Page Cache Growth (`RssFile`) | `{} B` | `N/A` | `{} B` |\n",
            self.direct_io_mode,
            self.direct_io_bandwidth_mbs,
            self.mmap_bandwidth_mbs,
            speedup,
            self.direct_io_expert_latency_ms,
            self.mmap_expert_latency_ms,
            self.direct_io_expert_latency_ms - self.mmap_expert_latency_ms,
            self.direct_io_ru_majflt,
            self.mmap_ru_majflt,
            i128::from(self.direct_io_ru_majflt) - i128::from(self.mmap_ru_majflt),
            self.rss_file_delta_bytes,
            self.rss_file_delta_bytes,
        )
    }

    /// Format this report as human-readable terminal output.
    #[must_use]
    pub fn to_terminal(&self) -> String {
        let speedup = if self.mmap_bandwidth_mbs > 0.0 {
            ((self.direct_io_bandwidth_mbs - self.mmap_bandwidth_mbs) / self.mmap_bandwidth_mbs)
                * 100.0
        } else {
            0.0
        };
        format!(
            "{HEADING_DIRECT_IO_BENCH}\n\
             Mode: {}\n\
             {:<32} {:>15} {:>15} {:>15}\n\
             {:-<80}\n\
             {:<32} {:>12.2} MB/s {:>12.2} MB/s {:>+14.1}%\n\
             {:<32} {:>12.3} ms   {:>12.3} ms   {:>+12.3} ms\n\
             {:<32} {:>15} {:>15} {:>+15}\n\
             {:<32} {:>13} B {:>15} {:>13} B\n",
            self.direct_io_mode,
            "Metric",
            "Direct I/O",
            "mmap",
            "Diff",
            "",
            "Throughput",
            self.direct_io_bandwidth_mbs,
            self.mmap_bandwidth_mbs,
            speedup,
            "Expert Latency",
            self.direct_io_expert_latency_ms,
            self.mmap_expert_latency_ms,
            self.direct_io_expert_latency_ms - self.mmap_expert_latency_ms,
            "Major Page Faults (ru_majflt)",
            self.direct_io_ru_majflt,
            self.mmap_ru_majflt,
            i128::from(self.direct_io_ru_majflt) - i128::from(self.mmap_ru_majflt),
            "OS Page Cache Growth (RssFile)",
            self.rss_file_delta_bytes,
            "N/A",
            self.rss_file_delta_bytes,
        )
    }
}

#[cfg(unix)]
fn current_ru_majflt() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage correctly fills the provided stack buffer for RUSAGE_SELF.
    let ret = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if ret == 0 {
        // SAFETY: getrusage returned 0 (success), so `usage` is fully initialized.
        let u = unsafe { usage.assume_init() };
        match u64::try_from(u.ru_majflt) {
            Ok(val) => val,
            Err(err) => {
                tracing::warn!(error = %err, ru_majflt = u.ru_majflt, "negative ru_majflt from getrusage");
                0
            }
        }
    } else {
        0
    }
}

#[cfg(all(not(unix), not(target_arch = "wasm32")))]
const fn current_ru_majflt() -> u64 {
    0
}

#[cfg(all(target_os = "linux", not(target_arch = "wasm32")))]
fn read_rss_file_bytes() -> i64 {
    match fs::read_to_string(PROC_STATUS_PATH) {
        Ok(content) => {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix(STATUS_RSS_FILE_PREFIX)
                    && let Some(part) = rest.split_whitespace().next()
                    && let Ok(kib) = part.parse::<i64>()
                {
                    return kib.saturating_mul(1024);
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, path = PROC_STATUS_PATH, "unable to read proc status");
        }
    }
    0
}

#[cfg(all(not(target_os = "linux"), not(target_arch = "wasm32")))]
const fn read_rss_file_bytes() -> i64 {
    0
}

#[cfg(not(target_arch = "wasm32"))]
const fn fixture_per_expert_specs(
    num_experts: usize,
) -> [(&'static str, &'static str, [usize; 3], usize); 9] {
    [
        (
            "up_proj.weight",
            "U32",
            [num_experts, 512, 192],
            crate::store::EXPERT_UP_W_BYTES,
        ),
        (
            "up_proj.scales",
            "BF16",
            [num_experts, 512, 24],
            crate::store::EXPERT_UP_S_BYTES,
        ),
        (
            "up_proj.biases",
            "BF16",
            [num_experts, 512, 24],
            crate::store::EXPERT_UP_B_BYTES,
        ),
        (
            "gate_proj.weight",
            "U32",
            [num_experts, 512, 192],
            crate::store::EXPERT_GATE_W_BYTES,
        ),
        (
            "gate_proj.scales",
            "BF16",
            [num_experts, 512, 24],
            crate::store::EXPERT_GATE_S_BYTES,
        ),
        (
            "gate_proj.biases",
            "BF16",
            [num_experts, 512, 24],
            crate::store::EXPERT_GATE_B_BYTES,
        ),
        (
            "down_proj.weight",
            "U32",
            [num_experts, 1536, 64],
            crate::store::EXPERT_DOWN_W_BYTES,
        ),
        (
            "down_proj.scales",
            "BF16",
            [num_experts, 1536, 8],
            crate::store::EXPERT_DOWN_S_BYTES,
        ),
        (
            "down_proj.biases",
            "BF16",
            [num_experts, 1536, 8],
            crate::store::EXPERT_DOWN_B_BYTES,
        ),
    ]
}

#[cfg(not(target_arch = "wasm32"))]
fn build_fixture_header_map(
    num_layers: usize,
    num_experts: usize,
) -> serde_json::Map<String, serde_json::Value> {
    let mut header_map = serde_json::Map::new();
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "format".to_owned(),
        serde_json::Value::String("pt".to_owned()),
    );
    metadata.insert(
        "alignment".to_owned(),
        serde_json::Value::String(crate::direct_io::PAGE_ALIGNMENT.to_string()),
    );
    header_map.insert(
        "__metadata__".to_owned(),
        serde_json::Value::Object(metadata),
    );

    let per_expert_specs = fixture_per_expert_specs(num_experts);
    let mut current_offset = 0usize;
    for l in 0..num_layers {
        for (suffix, dtype, shape, per_exp_len) in per_expert_specs {
            let tensor_name = format!("model.layers.{l}.mlp.experts.{suffix}");
            let total_bytes = per_exp_len.saturating_mul(num_experts);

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
                    serde_json::Value::Number(serde_json::Number::from(current_offset)),
                    serde_json::Value::Number(serde_json::Number::from(
                        current_offset.saturating_add(total_bytes),
                    )),
                ]),
            );

            current_offset = current_offset.saturating_add(total_bytes);
            header_map.insert(tensor_name, serde_json::Value::Object(tensor_meta));
        }
    }
    header_map
}

/// Create an aligned synthetic safetensors file for testing and benchmarking (`L71.A.1`, `L71.A.3`).
///
/// Ensures 4096-byte page alignment for all tensor payloads.
///
/// # Errors
/// Returns [`io::Error`] on file creation, serialization, or write failure.
#[cfg(not(target_arch = "wasm32"))]
pub fn create_aligned_synthetic_safetensors_fixture(
    base_dir: &Path,
    num_layers: usize,
    num_experts: usize,
) -> io::Result<PathBuf> {
    fs::create_dir_all(base_dir)?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let path = base_dir.join(format!(
        "direct_io_bench_fixture_{}_{nanos}.safetensors",
        std::process::id()
    ));
    let mut file = File::create(&path)?;

    let header_map = build_fixture_header_map(num_layers, num_experts);
    let raw_header_json = serde_json::to_string(&header_map)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let raw_header_bytes = raw_header_json.as_bytes();

    let prefix_bytes = 8usize;
    let raw_total = prefix_bytes.saturating_add(raw_header_bytes.len());
    let target_total = raw_total.next_multiple_of(crate::direct_io::PAGE_ALIGNMENT);
    let target_total = if target_total == raw_total {
        target_total.saturating_add(crate::direct_io::PAGE_ALIGNMENT)
    } else {
        target_total
    };
    let padded_header_len = target_total.saturating_sub(prefix_bytes);

    let mut padded_header = Vec::with_capacity(padded_header_len);
    padded_header.extend_from_slice(raw_header_bytes);
    padded_header.resize(padded_header_len, b' ');

    let header_len_u64 = u64::try_from(padded_header.len())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    file.write_all(&header_len_u64.to_le_bytes())?;
    file.write_all(&padded_header)?;

    let per_expert_specs = fixture_per_expert_specs(num_experts);
    let chunk_size = 64 * 1024;
    let mut chunk = vec![0u8; chunk_size];

    for l in 0..num_layers {
        for (tensor_idx, spec) in per_expert_specs.iter().enumerate() {
            let per_exp_len = spec.3;
            for exp in 0..num_experts {
                let mut written = 0usize;
                while written < per_exp_len {
                    let to_write = (per_exp_len - written).min(chunk_size);
                    if let Some(sub) = chunk.get_mut(..to_write) {
                        for (i, byte_ref) in sub.iter_mut().enumerate() {
                            let hash = (l * 101)
                                .wrapping_add(tensor_idx * 37)
                                .wrapping_add(exp * 19)
                                .wrapping_add((written + i) % 251);
                            let [b0, ..] = hash.to_le_bytes();
                            *byte_ref = b0;
                        }
                        file.write_all(sub)?;
                    }
                    written = written.saturating_add(to_write);
                }
            }
        }
    }
    file.flush()?;

    Ok(path)
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_benchmark_fixture(
    custom_path: Option<&Path>,
) -> Result<(PathBuf, Option<TempProbeFileGuard>), crate::StreamError> {
    match custom_path {
        Some(path) if path.is_file() => Ok((path.to_path_buf(), None)),
        Some(path) if path.is_dir() => {
            let candidate = path.join("model.safetensors");
            if candidate.is_file() {
                return Ok((candidate, None));
            }
            let mut candidates = Vec::new();
            match fs::read_dir(path) {
                Ok(entries) => {
                    for entry_res in entries {
                        let entry = match entry_res {
                            Ok(e) => e,
                            Err(err) => {
                                tracing::debug!(error = %err, "failed reading directory entry during eval safetensors discovery");
                                continue;
                            }
                        };
                        let p = entry.path();
                        if p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors") {
                            candidates.push(p);
                        }
                    }
                }
                Err(err) => {
                    tracing::debug!(error = %err, path = %path.display(), "could not read directory");
                }
            }
            candidates.sort();
            let found = candidates
                .iter()
                .find(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("model"))
                })
                .cloned()
                .or_else(|| candidates.into_iter().next());
            if let Some(p) = found {
                Ok((p, None))
            } else {
                let p = create_aligned_synthetic_safetensors_fixture(
                    path,
                    DEFAULT_BENCH_LAYERS,
                    DEFAULT_BENCH_EXPERTS,
                )
                .map_err(crate::StreamError::Io)?;
                Ok((p.clone(), Some(TempProbeFileGuard { path: p })))
            }
        }
        _ => {
            let target_dir = PathBuf::from(DIR_TARGET_BENCH);
            let p = create_aligned_synthetic_safetensors_fixture(
                &target_dir,
                DEFAULT_BENCH_LAYERS,
                DEFAULT_BENCH_EXPERTS,
            )
            .or_else(|err| {
                tracing::debug!(error = %err, "Target bench dir failed, falling back to temp dir");
                let tmp = std::env::temp_dir();
                create_aligned_synthetic_safetensors_fixture(
                    &tmp,
                    DEFAULT_BENCH_LAYERS,
                    DEFAULT_BENCH_EXPERTS,
                )
            })
            .map_err(crate::StreamError::Io)?;
            Ok((p.clone(), Some(TempProbeFileGuard { path: p })))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn discover_and_warmup_experts(
    direct_io: &crate::direct_io::DirectIoReader,
    store: &crate::store::ExpertStore,
) -> Result<Vec<(flm_common::LayerIdx, flm_common::ExpertId)>, crate::StreamError> {
    let mut available_experts = Vec::new();
    for l in 0..16 {
        for e in 0..64 {
            let layer = flm_common::LayerIdx::new(l);
            let expert = flm_common::ExpertId::new(e);
            if direct_io.bundle_tensor_ranges(layer, expert).is_ok() {
                available_experts.push((layer, expert));
            } else {
                break;
            }
        }
    }
    let Some(&(w_layer, w_expert)) = available_experts.first() else {
        return Err(crate::StreamError::Core(flm_common::Error::Header(
            ERR_EMPTY_FIXTURE.to_owned(),
        )));
    };

    // Warmup 1 expert bundle
    let warmup_dio_buf = direct_io.read_expert_bundle(w_layer, w_expert)?;
    if warmup_dio_buf.is_empty() {
        return Err(crate::StreamError::Core(flm_common::Error::Header(
            ERR_EMPTY_FIXTURE.to_owned(),
        )));
    }
    let warmup_bundle = store.bundle(w_layer, w_expert)?;
    let mut dest_buf = vec![0u8; warmup_bundle.total_bytes()];
    let copied = warmup_bundle.copy_to(&mut dest_buf);
    if copied == 0 && warmup_bundle.total_bytes() > 0 {
        return Err(crate::StreamError::Core(flm_common::Error::Header(
            ERR_EMPTY_FIXTURE.to_owned(),
        )));
    }

    Ok(available_experts)
}

/// Run empirical Direct I/O vs mmap benchmark (`L71.A.3`).
///
/// Measures real read bandwidth, latency, major page faults (`ru_majflt`), and `RssFile` growth.
///
/// # Errors
/// Returns [`StreamError`](crate::StreamError) if fixture cannot be prepared or read fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_direct_io_vs_mmap_benchmark(
    custom_path: Option<&Path>,
    iterations: usize,
) -> Result<DirectIoVsMmapReport, crate::StreamError> {
    let (fixture_path, _guard) = resolve_benchmark_fixture(custom_path)?;

    let direct_io = crate::direct_io::DirectIoReader::open(&fixture_path)?;
    let store = crate::store::ExpertStore::open(&fixture_path)?;
    let available_experts = discover_and_warmup_experts(&direct_io, &store)?;
    let iters = iterations.max(1);

    // 1. Direct I/O benchmark
    let majflt_before_dio = current_ru_majflt();
    let rss_before_dio = read_rss_file_bytes();
    let start_dio = Clock::now();
    let mut dio_bytes = 0usize;
    let mut dio_count = 0usize;

    for _ in 0..iters {
        for &(layer, expert) in &available_experts {
            let buf = direct_io.read_expert_bundle(layer, expert)?;
            dio_bytes = dio_bytes.saturating_add(buf.len());
            dio_count = dio_count.saturating_add(1);
        }
    }

    let elapsed_dio = start_dio.elapsed();
    let rss_after_dio = read_rss_file_bytes();
    let majflt_after_dio = current_ru_majflt();

    let dio_ru_majflt = majflt_after_dio.saturating_sub(majflt_before_dio);
    let rss_file_delta_bytes = rss_after_dio.saturating_sub(rss_before_dio);
    let dio_secs = elapsed_dio.as_secs_f64().max(1e-9);
    let dio_mb = f64::from(match u32::try_from(dio_bytes).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    }) / (1024.0 * 1024.0);
    let direct_io_bandwidth_mbs = dio_mb / dio_secs;
    let direct_io_expert_latency_ms = (dio_secs * 1000.0)
        / f64::from(match u32::try_from(dio_count.max(1)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        });

    // 2. mmap benchmark
    let mut dest_buf = vec![0u8; crate::store::BUNDLE_BYTES];
    let majflt_before_mmap = current_ru_majflt();
    let start_mmap = Clock::now();
    let mut mmap_bytes = 0usize;
    let mut mmap_count = 0usize;

    for _ in 0..iters {
        for &(layer, expert) in &available_experts {
            let bundle = store.bundle(layer, expert)?;
            if dest_buf.len() < bundle.total_bytes() {
                dest_buf.resize(bundle.total_bytes(), 0);
            }
            let n = bundle.copy_to(&mut dest_buf);
            mmap_bytes = mmap_bytes.saturating_add(n);
            mmap_count = mmap_count.saturating_add(1);
        }
    }

    let elapsed_mmap = start_mmap.elapsed();
    let majflt_after_mmap = current_ru_majflt();

    let mmap_ru_majflt = majflt_after_mmap.saturating_sub(majflt_before_mmap);
    let mmap_secs = elapsed_mmap.as_secs_f64().max(1e-9);
    let mmap_mb = f64::from(match u32::try_from(mmap_bytes).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => u32::MAX,
    }) / (1024.0 * 1024.0);
    let mmap_bandwidth_mbs = mmap_mb / mmap_secs;
    let mmap_expert_latency_ms = (mmap_secs * 1000.0)
        / f64::from(match u32::try_from(mmap_count.max(1)).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 1,
        });

    let direct_io_mode = format!("{:?}", direct_io.mode());

    Ok(DirectIoVsMmapReport {
        direct_io_bandwidth_mbs,
        mmap_bandwidth_mbs,
        direct_io_expert_latency_ms,
        mmap_expert_latency_ms,
        direct_io_ru_majflt: dio_ru_majflt,
        mmap_ru_majflt,
        rss_file_delta_bytes,
        direct_io_mode,
    })
}

#[cfg(target_arch = "wasm32")]
/// Run empirical Direct I/O vs mmap benchmark (unsupported on wasm32).
///
/// # Errors
/// Always returns [`crate::StreamError::IoTask`] on `wasm32`.
pub fn run_direct_io_vs_mmap_benchmark(
    _custom_path: Option<&std::path::Path>,
    _iterations: usize,
) -> Result<DirectIoVsMmapReport, crate::StreamError> {
    Err(crate::StreamError::IoTask(
        "run_direct_io_vs_mmap_benchmark is unsupported on wasm32".to_owned(),
    ))
}
