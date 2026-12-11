//! Canonical model registry, real-time OS/hardware host telemetry, and zero-overhead turn statistics
//! shared between `flm-cli`, `flm-chat`, and the Flutter UI (`flm-ffi`).

use serde::{Deserialize, Serialize};

use crate::constants::{GIB, KIB};

/// Canonical model identifier for the 8B Sparse MoE checkpoint.
pub const MODEL_ID_EDGE0_8B: &str = "edge0-8b";
/// Display name for the 8B Sparse MoE checkpoint.
pub const MODEL_DISPLAY_EDGE0_8B: &str = "edge0-8b (Bailing-V3 8B Sparse MoE)";
/// Upstream Hugging Face repository ID for the 8B Sparse MoE checkpoint.
pub const MODEL_REPO_EDGE0_8B: &str = "Edge0/Edge0-8B-A1B-preview";
/// Architecture identifier for the 8B Sparse MoE checkpoint.
pub const MODEL_ARCH_EDGE0_8B: &str = "bailing_v3_moe";
/// Total parameter count in billions for `edge0-8b`.
pub const MODEL_TOTAL_PARAMS_B_EDGE0_8B: f32 = 8.0;
/// Active parameter count in billions for `edge0-8b`.
pub const MODEL_ACTIVE_PARAMS_B_EDGE0_8B: f32 = 1.1;
/// Decoder layer count for `edge0-8b`.
pub const MODEL_NUM_LAYERS_EDGE0_8B: u32 = 28;
/// Routed expert count per layer for `edge0-8b`.
pub const MODEL_NUM_EXPERTS_EDGE0_8B: u32 = 64;
/// Active top-k routed experts per token for `edge0-8b`.
pub const MODEL_TOP_K_EDGE0_8B: u32 = 8;
/// Maximum context window in tokens for `edge0-8b`.
pub const MODEL_CONTEXT_WINDOW_EDGE0_8B: u32 = 131_072;
/// Total quantized checkpoint size in bytes for `edge0-8b`.
pub const MODEL_CHECKPOINT_BYTES_EDGE0_8B: u64 = 4_971_426_816;
/// Quantization scheme label for `edge0-8b` and `edge0-35b`.
pub const MODEL_WEIGHTS_FORMAT_Q4_K_M: &str = "Q4_K_M affine group=64 (SafeTensors)";

/// Canonical model identifier for the 35B Sparse MoE checkpoint.
pub const MODEL_ID_EDGE0_35B: &str = "edge0-35b";
/// Display name for the 35B Sparse MoE checkpoint.
pub const MODEL_DISPLAY_EDGE0_35B: &str = "edge0-35b (Qwen3.6-35B-A3B Sparse MoE)";
/// Upstream Hugging Face repository ID for the 35B Sparse MoE checkpoint.
pub const MODEL_REPO_EDGE0_35B: &str = "Edge0/Edge0-35B-A3B-preview";
/// Architecture identifier for the 35B Sparse MoE checkpoint.
pub const MODEL_ARCH_EDGE0_35B: &str = "qwen3_6_moe";
/// Total parameter count in billions for `edge0-35b`.
pub const MODEL_TOTAL_PARAMS_B_EDGE0_35B: f32 = 35.0;
/// Active parameter count in billions for `edge0-35b`.
pub const MODEL_ACTIVE_PARAMS_B_EDGE0_35B: f32 = 3.0;
/// Decoder layer count for `edge0-35b`.
pub const MODEL_NUM_LAYERS_EDGE0_35B: u32 = 40;
/// Routed expert count per layer for `edge0-35b`.
pub const MODEL_NUM_EXPERTS_EDGE0_35B: u32 = 128;
/// Active top-k routed experts per token for `edge0-35b`.
pub const MODEL_TOP_K_EDGE0_35B: u32 = 8;
/// Maximum context window in tokens for `edge0-35b`.
pub const MODEL_CONTEXT_WINDOW_EDGE0_35B: u32 = 131_072;
/// Total quantized checkpoint size in bytes for `edge0-35b`.
pub const MODEL_CHECKPOINT_BYTES_EDGE0_35B: u64 = 21_260_088_115;

/// Canonical model identifier for the 9B Hybrid KDA/GQA checkpoint.
pub const MODEL_ID_EDGE0_9B: &str = "qwen3.5-9b";
/// Display name for the 9B Hybrid KDA/GQA checkpoint.
pub const MODEL_DISPLAY_EDGE0_9B: &str = "qwen3.5-9b (Qwen3.5-9B Hybrid KDA/GQA)";
/// Upstream Hugging Face repository ID for the 9B Hybrid KDA/GQA checkpoint.
pub const MODEL_REPO_EDGE0_9B: &str = "mlx-community/Qwen3.5-9B-MLX-4bit";
/// Architecture identifier for the 9B Hybrid KDA/GQA checkpoint.
pub const MODEL_ARCH_EDGE0_9B: &str = "qwen3_5_hybrid";
/// Total parameter count in billions for `edge0-9b`.
pub const MODEL_TOTAL_PARAMS_B_EDGE0_9B: f32 = 9.0;
/// Active parameter count in billions for `edge0-9b`.
pub const MODEL_ACTIVE_PARAMS_B_EDGE0_9B: f32 = 9.0;
/// Decoder layer count for `edge0-9b`.
pub const MODEL_NUM_LAYERS_EDGE0_9B: u32 = 32;
/// Routed expert count per layer for `edge0-9b` (`0` for dense).
pub const MODEL_NUM_EXPERTS_EDGE0_9B: u32 = 0;
/// Active top-k routed experts per token for `edge0-9b` (`0` for dense).
pub const MODEL_TOP_K_EDGE0_9B: u32 = 0;
/// Maximum context window in tokens for `edge0-9b`.
pub const MODEL_CONTEXT_WINDOW_EDGE0_9B: u32 = 131_072;
/// Total quantized checkpoint size in bytes for `edge0-9b`.
pub const MODEL_CHECKPOINT_BYTES_EDGE0_9B: u64 = 6_421_000_000;
/// Quantization scheme label for `edge0-9b`.
pub const MODEL_WEIGHTS_FORMAT_INT4_G64: &str = "INT4 group=64 (SafeTensors)";

const ALIAS_SUBSTR_35B: &str = "35b";
const ALIAS_SUBSTR_8B: &str = "8b";
const ALIAS_SUBSTR_9B: &str = "9b";

const U32_RADIX_F64: f64 = 4_294_967_296.0;
const U16_RADIX_F32: f32 = 65_536.0;
const RATIO_MIN: f32 = 0.0;
const RATIO_MAX: f32 = 1.0;
const PERCENT_SCALE: f32 = 100.0;
const MIN_CONTEXT_WINDOW_TOKENS: u32 = 1;
const DECIMAL_RADIX_U64: u64 = 10;
const MAX_DECIMAL_DIGIT: u8 = 9;

#[cfg(any(target_os = "linux", target_os = "android"))]
const PROC_SELF_STATUS_PATH: &str = "/proc/self/status";
#[cfg(any(target_os = "linux", target_os = "android"))]
const PREFIX_VM_HWM: &str = "VmHWM:";
#[cfg(any(target_os = "linux", target_os = "android"))]
const PREFIX_VM_RSS: &str = "VmRSS:";

const VM_STAT_PAGE_SIZE_PREFIX: &str = "page size of ";
const VM_STAT_PAGE_SIZE_SUFFIX: &str = " bytes";
const VM_STAT_PAGES_FREE_PREFIX: &str = "Pages free:";
const VM_STAT_PAGES_SPECULATIVE_PREFIX: &str = "Pages speculative:";
const VM_STAT_PAGES_INACTIVE_PREFIX: &str = "Pages inactive:";
const VM_STAT_PAGES_PURGEABLE_PREFIX: &str = "Pages purgeable:";
const VM_STAT_PAGES_FILE_BACKED_PREFIX: &str = "File-backed pages:";

const DF_COL_TOTAL_BLOCKS_INDEX: usize = 1;
const DF_COL_AVAILABLE_BLOCKS_INDEX: usize = 3;

const ASCII_ZERO: u8 = b'0';
const ASCII_COMMA: u8 = b',';
const CSV_QUOTE_CHAR: char = '"';
const MIB_BYTES: u64 = 1024 * 1024;
const WIN_SYSTEMINFO_TOTAL_MEM_PREFIX: &str = "Total Physical Memory:";
const WIN_SYSTEMINFO_AVAIL_MEM_PREFIX: &str = "Available Physical Memory:";

/// Canonical specification for an official supported model checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalModelEntry {
    /// Short canonical identifier (e.g., `"edge0-8b"`, `"edge0-35b"`, `"edge0-9b"`).
    pub id: &'static str,
    /// Human-readable display name shown in UI model pickers and CLI tables.
    pub display_name: &'static str,
    /// Upstream Hugging Face repository ID (`owner/repo`).
    pub repo_id: &'static str,
    /// Model architecture family (`bailing_v3_moe`, `qwen3_6_moe`, `qwen3_5_hybrid`).
    pub architecture: &'static str,
    /// Total parameter count in billions.
    pub total_params_b: f32,
    /// Active parameter count per token in billions.
    pub active_params_b: f32,
    /// Total decoder layers (`L`).
    pub num_layers: u32,
    /// Total routed MoE experts per layer (`E`, `0` for dense).
    pub num_experts: u32,
    /// Active top-k experts selected per token (`K`).
    pub top_k: u32,
    /// Maximum supported context window in tokens.
    pub context_window_tokens: u32,
    /// Total quantized checkpoint size on disk in bytes.
    pub checkpoint_size_bytes: u64,
    /// Default quantization scheme label.
    pub weights_format: &'static str,
    /// Whether the checkpoint natively accepts image/vision inputs.
    pub supports_vision: bool,
    /// Whether the checkpoint natively accepts audio/speech inputs.
    pub supports_audio: bool,
}

/// Canonical single-source-of-truth model registry shared across Rust core, CLI, and Flutter UI.
pub const CANONICAL_MODELS: &[CanonicalModelEntry] = &[
    CanonicalModelEntry {
        id: MODEL_ID_EDGE0_8B,
        display_name: MODEL_DISPLAY_EDGE0_8B,
        repo_id: MODEL_REPO_EDGE0_8B,
        architecture: MODEL_ARCH_EDGE0_8B,
        total_params_b: MODEL_TOTAL_PARAMS_B_EDGE0_8B,
        active_params_b: MODEL_ACTIVE_PARAMS_B_EDGE0_8B,
        num_layers: MODEL_NUM_LAYERS_EDGE0_8B,
        num_experts: MODEL_NUM_EXPERTS_EDGE0_8B,
        top_k: MODEL_TOP_K_EDGE0_8B,
        context_window_tokens: MODEL_CONTEXT_WINDOW_EDGE0_8B,
        checkpoint_size_bytes: MODEL_CHECKPOINT_BYTES_EDGE0_8B,
        weights_format: MODEL_WEIGHTS_FORMAT_Q4_K_M,
        supports_vision: false,
        supports_audio: false,
    },
    CanonicalModelEntry {
        id: MODEL_ID_EDGE0_35B,
        display_name: MODEL_DISPLAY_EDGE0_35B,
        repo_id: MODEL_REPO_EDGE0_35B,
        architecture: MODEL_ARCH_EDGE0_35B,
        total_params_b: MODEL_TOTAL_PARAMS_B_EDGE0_35B,
        active_params_b: MODEL_ACTIVE_PARAMS_B_EDGE0_35B,
        num_layers: MODEL_NUM_LAYERS_EDGE0_35B,
        num_experts: MODEL_NUM_EXPERTS_EDGE0_35B,
        top_k: MODEL_TOP_K_EDGE0_35B,
        context_window_tokens: MODEL_CONTEXT_WINDOW_EDGE0_35B,
        checkpoint_size_bytes: MODEL_CHECKPOINT_BYTES_EDGE0_35B,
        weights_format: MODEL_WEIGHTS_FORMAT_Q4_K_M,
        supports_vision: true,
        supports_audio: true,
    },
    CanonicalModelEntry {
        id: MODEL_ID_EDGE0_9B,
        display_name: MODEL_DISPLAY_EDGE0_9B,
        repo_id: MODEL_REPO_EDGE0_9B,
        architecture: MODEL_ARCH_EDGE0_9B,
        total_params_b: MODEL_TOTAL_PARAMS_B_EDGE0_9B,
        active_params_b: MODEL_ACTIVE_PARAMS_B_EDGE0_9B,
        num_layers: MODEL_NUM_LAYERS_EDGE0_9B,
        num_experts: MODEL_NUM_EXPERTS_EDGE0_9B,
        top_k: MODEL_TOP_K_EDGE0_9B,
        context_window_tokens: MODEL_CONTEXT_WINDOW_EDGE0_9B,
        checkpoint_size_bytes: MODEL_CHECKPOINT_BYTES_EDGE0_9B,
        weights_format: MODEL_WEIGHTS_FORMAT_INT4_G64,
        supports_vision: false,
        supports_audio: false,
    },
];

/// Returns the canonical model entry for `id` (or alias), if found.
#[must_use]
pub fn lookup_canonical_model(id: &str) -> Option<&'static CanonicalModelEntry> {
    let normalized = id.trim().to_ascii_lowercase();
    CANONICAL_MODELS.iter().find(|entry| {
        entry.id == normalized
            || entry.repo_id.eq_ignore_ascii_case(&normalized)
            || (normalized.contains(ALIAS_SUBSTR_35B) && entry.id == MODEL_ID_EDGE0_35B)
            || (normalized.contains(ALIAS_SUBSTR_8B) && entry.id == MODEL_ID_EDGE0_8B)
            || (normalized.contains(ALIAS_SUBSTR_9B) && entry.id == MODEL_ID_EDGE0_9B)
    })
}

fn u64_to_f64(x: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = x.to_le_bytes();
    let lo = u32::from_le_bytes([b0, b1, b2, b3]);
    let hi = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(hi).mul_add(U32_RADIX_F64, f64::from(lo))
}

fn u32_to_f32(x: u32) -> f32 {
    let [b0, b1, b2, b3] = x.to_le_bytes();
    let lo = u16::from_le_bytes([b0, b1]);
    let hi = u16::from_le_bytes([b2, b3]);
    f32::from(hi).mul_add(U16_RADIX_F32, f32::from(lo))
}

fn bytes_to_gib_f64(bytes: u64) -> f64 {
    u64_to_f64(bytes) / u64_to_f64(GIB)
}

/// Probed host physical RAM metrics in bytes from OS kernel counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsMeminfoBytes {
    /// Total physical RAM (`MemTotal` / `hw.memsize`) in bytes.
    pub total_bytes: u64,
    /// Reclaimable/available physical RAM (`MemAvailable` / Darwin available pages) in bytes.
    pub available_bytes: u64,
    /// Unallocated free physical RAM (`MemFree` / Darwin free + speculative pages) in bytes.
    pub free_bytes: u64,
}

/// Parsed Darwin `vm_stat` physical memory statistics in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DarwinVmStatBytes {
    /// Hardware page size in bytes parsed from the `vm_stat` header.
    pub page_size_bytes: u64,
    /// Reclaimable/available memory (`free + speculative + inactive + purgeable` pages) in bytes.
    pub available_bytes: u64,
    /// Immediately free memory (`free + speculative` pages) in bytes.
    pub free_bytes: u64,
}

/// Probed host filesystem disk capacity and available space in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsDiskSpaceBytes {
    /// Available/free disk space on the volume in bytes.
    pub free_bytes: u64,
    /// Total disk space on the volume in bytes.
    pub total_bytes: u64,
}

/// Real-time OS and hardware memory/storage/context telemetry snapshot shared by CLI and UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostSystemTelemetry {
    /// Total physical host RAM in bytes.
    pub total_ram_bytes: u64,
    /// Available/free physical host RAM in bytes.
    pub free_ram_bytes: u64,
    /// Currently used physical host RAM in bytes.
    pub used_ram_bytes: u64,
    /// Peak resident set size (`VmHWM` / RSS peak) of the current process in bytes.
    pub peak_rss_bytes: u64,
    /// Free disk space on the model storage volume in bytes.
    pub free_disk_bytes: u64,
    /// Total disk space on the model storage volume in bytes.
    pub total_disk_bytes: u64,
    /// Allocated GPU/VRAM buffer bytes across active pools.
    pub gpu_vram_allocated_bytes: u64,
    /// Active context window fill in tokens for the current session.
    pub active_context_tokens: u32,
    /// Maximum context window capacity in tokens for the bound model.
    pub max_context_window_tokens: u32,
}

impl HostSystemTelemetry {
    /// Probes real host OS memory (`/proc/meminfo` or `sysctl`/`vm_stat`), process peak RSS
    /// (`/proc/self/status` or `ps`), and storage volume (`df -P -k .`) metrics without synthetic defaults.
    #[must_use]
    pub fn probe_host_system(
        active_context_tokens: u32,
        max_context_window_tokens: u32,
        gpu_vram_allocated_bytes: u64,
    ) -> Self {
        let mem = probe_os_meminfo_bytes();
        let total_ram = mem.map_or(0, |m| m.total_bytes);
        let free_ram = mem.map_or(0, |m| m.available_bytes);
        let used_ram = total_ram.saturating_sub(free_ram);
        let peak_rss = match probe_process_peak_rss_bytes().as_ref() {
            Some(&val) => val,
            None => 0,
        };
        let disk = probe_os_disk_space_bytes();
        let free_disk = disk.map_or(0, |d| d.free_bytes);
        let total_disk = disk.map_or(0, |d| d.total_bytes);

        Self {
            total_ram_bytes: total_ram,
            free_ram_bytes: free_ram,
            used_ram_bytes: used_ram,
            peak_rss_bytes: peak_rss,
            free_disk_bytes: free_disk,
            total_disk_bytes: total_disk,
            gpu_vram_allocated_bytes,
            active_context_tokens,
            max_context_window_tokens: max_context_window_tokens.max(MIN_CONTEXT_WINDOW_TOKENS),
        }
    }

    /// Context window utilization fraction (`0.0..=1.0`).
    #[must_use]
    pub fn context_fill_ratio(&self) -> f32 {
        let numer = u32_to_f32(self.active_context_tokens);
        let denom = u32_to_f32(
            self.max_context_window_tokens
                .max(MIN_CONTEXT_WINDOW_TOKENS),
        );
        (numer / denom).clamp(RATIO_MIN, RATIO_MAX)
    }

    /// Formats a single-line status bar summary for `flm-cli` (`flm chat` / `flm status`).
    #[must_use]
    pub fn format_cli_summary(&self, active_model_id: &str) -> String {
        let free_gb = bytes_to_gib_f64(self.free_ram_bytes);
        let peak_rss_gb = bytes_to_gib_f64(self.peak_rss_bytes);
        let disk_free_gb = bytes_to_gib_f64(self.free_disk_bytes);
        let ctx_pct = self.context_fill_ratio() * PERCENT_SCALE;
        format!(
            "[model: {active_model_id}] [ctx: {}/{} ({ctx_pct:.1}%)] [RAM free: {free_gb:.2} GB | peak RSS: {peak_rss_gb:.2} GB] [disk free: {disk_free_gb:.1} GB]",
            self.active_context_tokens, self.max_context_window_tokens
        )
    }
}

/// Parses Linux `/proc/meminfo` text into [`OsMeminfoBytes`].
///
/// Requires `MemTotal:` and at least one of `MemAvailable:` or `MemFree:` to be present.
#[must_use]
pub fn parse_proc_meminfo_output(content: &str) -> Option<OsMeminfoBytes> {
    crate::sys_mem::parse_proc_meminfo(content).map(|m| OsMeminfoBytes {
        total_bytes: m.total_bytes,
        available_bytes: m.available_bytes,
        free_bytes: m.free_bytes,
    })
}

/// Probes host physical RAM ([`OsMeminfoBytes`]) from OS kernel counters without fallback defaults
/// and with zero subprocess forks (`L106.F.1`).
///
/// - On Linux/Android: reads `MemTotal:`, `MemAvailable:`, and `MemFree:` from `/proc/meminfo`
///   and clamps to `/sys/fs/cgroup/memory.max` and `/sys/fs/cgroup/memory.current` (`cgroup v2`).
/// - On macOS/iOS/visionOS: queries `libc::sysctlbyname(c"hw.memsize")`, `mach_host_self()` /
///   `host_statistics64(HOST_VM_INFO64)`, and `os_proc_available_memory()` on iOS/visionOS.
/// - On Windows: queries `GlobalMemoryStatusEx`.
/// - On other Unix platforms: queries `sysconf(_SC_PHYS_PAGES / _SC_AVPHYS_PAGES / _SC_PAGESIZE)`.
#[must_use]
pub fn probe_os_meminfo_bytes() -> Option<OsMeminfoBytes> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        crate::sys_mem::probe_host_memory().map(|m| OsMeminfoBytes {
            total_bytes: m.total_bytes,
            available_bytes: m.available_bytes,
            free_bytes: m.free_bytes,
        })
    }

    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        crate::host_os::probe_in_process_meminfo_bytes().map(|m| OsMeminfoBytes {
            total_bytes: m.total_bytes,
            available_bytes: m.available_bytes,
            free_bytes: m.free_bytes,
        })
    }
}

/// Parses Windows `systeminfo` memory lines (`Total Physical Memory:` and `Available Physical Memory:`)
/// into [`OsMeminfoBytes`].
#[must_use]
pub fn parse_windows_systeminfo_mem(text: &str) -> Option<OsMeminfoBytes> {
    let mut total_mb = None;
    let mut avail_mb = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(WIN_SYSTEMINFO_TOTAL_MEM_PREFIX) {
            total_mb = parse_digits_ignoring_commas(rest);
        } else if let Some(rest) = trimmed.strip_prefix(WIN_SYSTEMINFO_AVAIL_MEM_PREFIX) {
            avail_mb = parse_digits_ignoring_commas(rest);
        }
    }
    let total_bytes = total_mb.filter(|&mb| mb > 0)?.checked_mul(MIB_BYTES)?;
    let avail_bytes = avail_mb?.checked_mul(MIB_BYTES)?.min(total_bytes);
    Some(OsMeminfoBytes {
        total_bytes,
        available_bytes: avail_bytes,
        free_bytes: avail_bytes,
    })
}

/// Parses Windows `tasklist /FO CSV /NH` output into resident working set bytes.
#[must_use]
pub fn parse_windows_tasklist_csv_rss_bytes(text: &str) -> Option<u64> {
    for line in text.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with(CSV_QUOTE_CHAR) {
            continue;
        }
        let last_col = trimmed.rsplit(',').next()?;
        let unquoted = last_col.trim_matches(CSV_QUOTE_CHAR).trim();
        if let Some(kb) = parse_digits_ignoring_commas(unquoted)
            && kb > 0
        {
            return kb.checked_mul(KIB);
        }
    }
    None
}

fn extract_between<'a>(line: &'a str, prefix: &str, suffix: &str) -> Option<&'a str> {
    let start_idx = line.find(prefix)?.checked_add(prefix.len())?;
    let after_prefix = line.get(start_idx..)?;
    let end_idx = after_prefix.find(suffix)?;
    after_prefix.get(..end_idx)
}

/// Parses `vm_stat` command output into [`DarwinVmStatBytes`].
///
/// Reclaimable/available pages on Darwin include `Pages free`, `Pages speculative`,
/// `Pages inactive`, and `Pages purgeable`. Free pages include `Pages free` + `Pages speculative`.
#[must_use]
pub fn parse_darwin_vm_stat_output(text: &str) -> Option<DarwinVmStatBytes> {
    let mut page_size_opt = None;
    let mut free_pages = 0u64;
    let mut speculative_pages = 0u64;
    let mut inactive_pages = 0u64;
    let mut purgeable_pages = 0u64;
    let mut file_backed_pages = 0u64;
    let mut saw_counter = false;

    for line in text.lines() {
        if let Some(num_str) =
            extract_between(line, VM_STAT_PAGE_SIZE_PREFIX, VM_STAT_PAGE_SIZE_SUFFIX)
        {
            match num_str.trim().parse::<u64>() {
                Ok(parsed_page) if parsed_page > 0 => {
                    page_size_opt = Some(parsed_page);
                    continue;
                }
                Ok(_) => {}
                Err(err) => {
                    tracing::debug!(error = %err, "Failed to parse vm_stat page size");
                }
            }
        }
        if let Some(val) = parse_vm_stat_counter_line(line, VM_STAT_PAGES_FREE_PREFIX) {
            free_pages = val;
            saw_counter = true;
        } else if let Some(val) = parse_vm_stat_counter_line(line, VM_STAT_PAGES_SPECULATIVE_PREFIX)
        {
            speculative_pages = val;
            saw_counter = true;
        } else if let Some(val) = parse_vm_stat_counter_line(line, VM_STAT_PAGES_INACTIVE_PREFIX) {
            inactive_pages = val;
            saw_counter = true;
        } else if let Some(val) = parse_vm_stat_counter_line(line, VM_STAT_PAGES_PURGEABLE_PREFIX) {
            purgeable_pages = val;
            saw_counter = true;
        } else if let Some(val) = parse_vm_stat_counter_line(line, VM_STAT_PAGES_FILE_BACKED_PREFIX)
        {
            file_backed_pages = val;
            saw_counter = true;
        }
    }

    let page_size_bytes = page_size_opt?;
    if !saw_counter {
        return None;
    }

    let total_free_pages = free_pages.saturating_add(speculative_pages);
    let total_avail_pages = if file_backed_pages > 0 {
        free_pages
            .saturating_add(file_backed_pages)
            .saturating_add(purgeable_pages)
            .saturating_add(inactive_pages >> 1)
            .max(total_free_pages)
    } else {
        total_free_pages
            .saturating_add(inactive_pages)
            .saturating_add(purgeable_pages)
    };
    Some(DarwinVmStatBytes {
        page_size_bytes,
        available_bytes: total_avail_pages.saturating_mul(page_size_bytes),
        free_bytes: total_free_pages.saturating_mul(page_size_bytes),
    })
}

fn parse_vm_stat_counter_line(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?.trim().trim_end_matches('.');
    match rest.parse::<u64>() {
        Ok(val) => Some(val),
        Err(err) => {
            tracing::debug!(prefix, error = %err, "Failed to parse vm_stat counter");
            None
        }
    }
}

/// Probes peak resident set size (`RSS`) in bytes for the current process via in-process OS calls (`L106.F.1`).
#[must_use]
pub fn probe_process_peak_rss_bytes() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        match std::fs::read_to_string(PROC_SELF_STATUS_PATH) {
            Ok(status) => {
                for line in status.lines() {
                    if let Some(kb) = line
                        .strip_prefix(PREFIX_VM_HWM)
                        .or_else(|| line.strip_prefix(PREFIX_VM_RSS))
                        .and_then(parse_kb_line)
                        && kb > 0
                    {
                        return kb.checked_mul(KIB);
                    }
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "Failed to read /proc/self/status");
            }
        }
    }

    crate::host_os::probe_in_process_peak_rss_bytes()
}

/// Parses POSIX `df -P -k` command output into [`OsDiskSpaceBytes`].
#[must_use]
pub fn parse_df_k_output(text: &str) -> Option<OsDiskSpaceBytes> {
    for line in text.lines().skip(1) {
        let mut cols = line.split_whitespace();
        let total_blocks_str = cols.nth(DF_COL_TOTAL_BLOCKS_INDEX)?;
        let avail_blocks_str = cols.nth(
            DF_COL_AVAILABLE_BLOCKS_INDEX
                .saturating_sub(DF_COL_TOTAL_BLOCKS_INDEX)
                .saturating_sub(1),
        )?;
        let total_kb = match total_blocks_str.parse::<u64>() {
            Ok(val) if val > 0 => val,
            Ok(_) => continue,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to parse df total 1K-blocks column");
                continue;
            }
        };
        let free_kb = match avail_blocks_str.parse::<u64>() {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!(error = %err, "Failed to parse df available 1K-blocks column");
                continue;
            }
        };
        let total_bytes = total_kb.checked_mul(KIB)?;
        let free_bytes = free_kb.checked_mul(KIB)?.min(total_bytes);
        return Some(OsDiskSpaceBytes {
            free_bytes,
            total_bytes,
        });
    }
    None
}

/// Probes available and total disk space ([`OsDiskSpaceBytes`]) for the active workspace volume via in-process `statvfs` / `GetDiskFreeSpaceExW` (`L106.F.1`).
#[must_use]
pub fn probe_os_disk_space_bytes() -> Option<OsDiskSpaceBytes> {
    crate::host_os::probe_in_process_disk_space_bytes(std::path::Path::new(".")).map(|d| {
        OsDiskSpaceBytes {
            free_bytes: d.free_bytes,
            total_bytes: d.total_bytes,
        }
    })
}

fn parse_digits_ignoring_commas(s: &str) -> Option<u64> {
    let tok = s.split_whitespace().next()?;
    let mut saw_digit = false;
    let mut acc = 0u64;
    for b in tok.bytes() {
        if b == ASCII_COMMA {
            continue;
        }
        let digit = b.checked_sub(ASCII_ZERO)?;
        if digit > MAX_DECIMAL_DIGIT {
            return None;
        }
        saw_digit = true;
        acc = acc
            .checked_mul(DECIMAL_RADIX_U64)?
            .checked_add(u64::from(digit))?;
    }
    if saw_digit { Some(acc) } else { None }
}

/// Parse the leading decimal token of an OS memory report line (e.g. `"16384 kB"`).
///
/// Gated to the platforms whose callers exist: Windows (`tasklist` / meminfo) and
/// Linux/Android (`/proc/meminfo`, `/proc/self/status`). macOS parses `vm_stat` via
/// [`parse_vm_stat_counter_line`], and `wasm32` has no OS memory report, so compiling
/// this elsewhere would be dead code under the workspace's `-D dead-code`.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub(crate) fn parse_kb_line(s: &str) -> Option<u64> {
    let tok = s.split_whitespace().next()?;
    if tok.is_empty() {
        return None;
    }
    tok.bytes().try_fold(0u64, |acc, b| {
        let digit = b.checked_sub(b'0')?;
        if digit > MAX_DECIMAL_DIGIT {
            return None;
        }
        acc.checked_mul(DECIMAL_RADIX_U64)?
            .checked_add(u64::from(digit))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_ACTIVE_CTX_TOKENS: u32 = 2048;
    const TEST_MAX_CTX_TOKENS: u32 = 131_072;
    const TEST_GPU_VRAM_BYTES: u64 = 3_800_000_000;

    const TEST_VM_STAT_PAGE_SIZE_BYTES: u64 = 16_384;
    const TEST_VM_STAT_FREE_PAGES: u64 = 4095;
    const TEST_VM_STAT_SPECULATIVE_PAGES: u64 = 6265;
    const TEST_VM_STAT_INACTIVE_PAGES: u64 = 219_679;
    const TEST_VM_STAT_PURGEABLE_PAGES: u64 = 4;
    const TEST_EXPECTED_VM_STAT_FREE_BYTES: u64 =
        (TEST_VM_STAT_FREE_PAGES + TEST_VM_STAT_SPECULATIVE_PAGES) * TEST_VM_STAT_PAGE_SIZE_BYTES;
    const TEST_EXPECTED_VM_STAT_AVAILABLE_BYTES: u64 = (TEST_VM_STAT_FREE_PAGES
        + TEST_VM_STAT_SPECULATIVE_PAGES
        + TEST_VM_STAT_INACTIVE_PAGES
        + TEST_VM_STAT_PURGEABLE_PAGES)
        * TEST_VM_STAT_PAGE_SIZE_BYTES;

    const TEST_DF_TOTAL_BLOCKS_KIB: u64 = 488_245_288;
    const TEST_DF_AVAIL_BLOCKS_KIB: u64 = 71_303_168;
    const TEST_EXPECTED_DF_TOTAL_BYTES: u64 = TEST_DF_TOTAL_BLOCKS_KIB * KIB;
    const TEST_EXPECTED_DF_FREE_BYTES: u64 = TEST_DF_AVAIL_BLOCKS_KIB * KIB;

    const SAMPLE_DARWIN_VM_STAT: &str = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                     4095.
Pages active:                                 226718.
Pages inactive:                               219679.
Pages speculative:                              6265.
Pages throttled:                                   0.
Pages wired down:                             165973.
Pages purgeable:                                   4.
";

    const SAMPLE_POSIX_DF_K: &str = "\
Filesystem 1024-blocks      Used Available Capacity Mounted on
/dev/disk3s1s1 488245288 416942120  71303168    86%   /
";

    #[test]
    fn test_canonical_model_lookup_has_no_fake_flm_models() {
        assert!(lookup_canonical_model(MODEL_ID_EDGE0_8B).is_some());
        assert!(lookup_canonical_model(MODEL_ID_EDGE0_35B).is_some());
        assert!(lookup_canonical_model(MODEL_ID_EDGE0_9B).is_some());
        let m8 = lookup_canonical_model(MODEL_ID_EDGE0_8B).unwrap();
        assert_eq!(m8.num_experts, MODEL_NUM_EXPERTS_EDGE0_8B);
        assert_eq!(m8.top_k, MODEL_TOP_K_EDGE0_8B);
        assert!(!m8.display_name.contains("Flm 8B MoE"));
    }

    #[test]
    fn test_host_system_telemetry_probes_real_os_metrics() {
        let telemetry = HostSystemTelemetry::probe_host_system(
            TEST_ACTIVE_CTX_TOKENS,
            TEST_MAX_CTX_TOKENS,
            TEST_GPU_VRAM_BYTES,
        );
        assert!(telemetry.total_ram_bytes > 0);
        assert!(telemetry.free_ram_bytes > 0);
        assert!(telemetry.peak_rss_bytes > 0);
        assert!(telemetry.total_disk_bytes > 0);
        assert!(telemetry.free_disk_bytes > 0);
        assert!(telemetry.free_disk_bytes <= telemetry.total_disk_bytes);
        let summary = telemetry.format_cli_summary(MODEL_ID_EDGE0_8B);
        assert!(summary.contains("[model: edge0-8b]"));
        assert!(summary.contains("ctx: 2048/131072"));
        assert!(summary.contains("RAM free:"));
    }

    #[test]
    fn test_parse_darwin_vm_stat_df_and_live_probe() {
        let parsed_vm = parse_darwin_vm_stat_output(SAMPLE_DARWIN_VM_STAT).unwrap();
        assert_eq!(parsed_vm.page_size_bytes, TEST_VM_STAT_PAGE_SIZE_BYTES);
        assert_eq!(parsed_vm.free_bytes, TEST_EXPECTED_VM_STAT_FREE_BYTES);
        assert_eq!(
            parsed_vm.available_bytes,
            TEST_EXPECTED_VM_STAT_AVAILABLE_BYTES
        );

        let parsed_df = parse_df_k_output(SAMPLE_POSIX_DF_K).unwrap();
        assert_eq!(parsed_df.total_bytes, TEST_EXPECTED_DF_TOTAL_BYTES);
        assert_eq!(parsed_df.free_bytes, TEST_EXPECTED_DF_FREE_BYTES);

        let mem = probe_os_meminfo_bytes().unwrap();
        assert!(mem.total_bytes > 0);
        assert!(mem.available_bytes > 0 && mem.available_bytes <= mem.total_bytes);
        assert!(mem.free_bytes > 0 && mem.free_bytes <= mem.available_bytes);

        let disk = probe_os_disk_space_bytes().unwrap();
        assert!(disk.total_bytes > 0);
        assert!(disk.free_bytes > 0 && disk.free_bytes <= disk.total_bytes);
    }
}
