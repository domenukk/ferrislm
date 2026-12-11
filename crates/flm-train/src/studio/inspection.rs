#![forbid(unsafe_code)]
//! Dynamic host/GPU `DeviceProfile` probing and real on-disk checkpoint geometry inspection
//! (`config.json`, `model_spec.json`, `.safetensors`, `.gguf`) for Training Studio (`L181.A`).

use std::path::{Path, PathBuf};

use flm_common::{
    policy::{
        ComputeProfile, DeviceLimits, DeviceProfile, MemoryArchitecture, MemoryPressure,
        MemoryProfile, ThermalProfile,
    },
    resource_plan::{ArchiveHeaderSummary, DEFAULT_QUANTIZE_ROW_BLOCK, HeaderByteReader},
};
use flm_safetensors::gguf::{GgufMappedStore, GgufMetadataValue};

use super::{DEFAULT_STUDIO_HOST_BUDGET_BYTES, StudioEnvironment, TrainingStudioError};

const DIR_MODELS: &str = "models";
const FILE_CONFIG_JSON: &str = "config.json";
const FILE_MODEL_SPEC_JSON: &str = "model_spec.json";
const EXT_SAFETENSORS: &str = "safetensors";
const EXT_GGUF: &str = "gguf";
const EMPTY_PATH_PLACEHOLDER: &str = "<empty>";

const CANDIDATE_SAFETENSORS_NAMES: &[&str] = &[
    "model.safetensors",
    "teacher.safetensors",
    "adapter_model.safetensors",
    "teacher_topk_logits.distil.safetensors",
];

const DEFAULT_ADAPTER_PROJECTIONS_PER_LAYER: usize = 4;

#[cfg(all(unix, not(target_os = "android"), not(target_arch = "wasm32")))]
const SYSFS_DRM_PATH: &str = "/sys/class/drm";
#[cfg(all(unix, not(target_os = "android"), not(target_arch = "wasm32")))]
const SYSFS_VRAM_TOTAL_REL: &str = "device/mem_info_vram_total";
#[cfg(all(unix, not(target_os = "android"), not(target_arch = "wasm32")))]
const SYSFS_VRAM_USED_REL: &str = "device/mem_info_vram_used";

/// Real checkpoint geometry and archive header summary inspected from disk (`L181.A`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InspectedStudioCheckpoint {
    /// Resolved on-disk file or directory path.
    pub path: PathBuf,
    /// Archive header summary used by [`flm_common::resource_plan::plan_and_admit_job`].
    pub header: ArchiveHeaderSummary,
    /// Real vocabulary size read from `config.json`, GGUF metadata, or tensor shapes.
    pub vocab_size: usize,
    /// Real hidden dimension read from `config.json`, GGUF metadata, or tensor shapes.
    pub hidden_size: usize,
    /// Real transformer layer count read from `config.json`, GGUF metadata, or tensor prefixes.
    pub num_layers: usize,
    /// Total parameter count derived from tensor descriptors or architecture config.
    pub param_count: u64,
    /// Count of linear projections per layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, etc.).
    pub adapted_projections_per_layer: usize,
    /// `true` when inspected from a `.gguf` checkpoint.
    pub is_gguf: bool,
}

#[cfg(all(unix, not(target_os = "android"), not(target_arch = "wasm32")))]
fn probe_linux_sysfs_discrete_vram_bytes() -> Option<(u64, u64)> {
    let entries = match std::fs::read_dir(SYSFS_DRM_PATH) {
        Ok(rd) => rd,
        Err(err) => {
            tracing::trace!(error = %err, "sysfs /sys/class/drm not readable");
            return None;
        }
    };
    for entry_res in entries {
        let entry = match entry_res {
            Ok(e) => e,
            Err(err) => {
                tracing::trace!(error = %err, "sysfs /sys/class/drm entry read failed");
                continue;
            }
        };
        let total_path = entry.path().join(SYSFS_VRAM_TOTAL_REL);
        let Ok(raw_total) = std::fs::read_to_string(&total_path) else {
            continue;
        };
        let Ok(total_bytes) = raw_total.trim().parse::<u64>() else {
            continue;
        };
        if total_bytes == 0 {
            continue;
        }
        let used_path = entry.path().join(SYSFS_VRAM_USED_REL);
        let used_bytes = match std::fs::read_to_string(&used_path) {
            Ok(raw_used) => match raw_used.trim().parse::<u64>() {
                Ok(val) => val,
                Err(err) => {
                    tracing::trace!(error = %err, "Invalid mem_info_vram_used");
                    0
                }
            },
            Err(err) => {
                tracing::trace!(error = %err, "mem_info_vram_used absent");
                0
            }
        };
        let avail_bytes = total_bytes.saturating_sub(used_bytes.min(total_bytes));
        return Some((total_bytes, avail_bytes.max(total_bytes.div_euclid(4))));
    }
    None
}

#[cfg(not(all(unix, not(target_os = "android"), not(target_arch = "wasm32"))))]
const fn probe_linux_sysfs_discrete_vram_bytes() -> Option<(u64, u64)> {
    None
}

/// Probes a real [`DeviceProfile`] from OS host memory, GPU `ComputeDevice` capabilities,
/// Linux DRM sysfs discrete VRAM, storage latency, and CPU core topology (`L181.A`).
#[must_use]
pub fn probe_studio_device_profile(
    host_budget_override: Option<u64>,
    device: Option<&dyn gpu_compute::ComputeDevice>,
    storage_probe_path: Option<&Path>,
) -> DeviceProfile {
    let sys_mem = flm_common::sys_mem::probe_host_memory();
    let probed_total_ram = sys_mem.map_or(DEFAULT_STUDIO_HOST_BUDGET_BYTES, |m| {
        m.total_bytes.max(m.available_bytes).max(1)
    });
    let probed_avail_ram = sys_mem.map_or(probed_total_ram, |m| {
        if m.available_bytes > 0 {
            m.available_bytes
        } else {
            m.total_bytes.max(DEFAULT_STUDIO_HOST_BUDGET_BYTES)
        }
    });
    let effective_host_avail = host_budget_override.unwrap_or(probed_avail_ram);
    let effective_total_ram = probed_total_ram.max(effective_host_avail);

    let cpu_cores = flm_common::parallelism::CpuTopology::detect_uncached()
        .physical_cores
        .get();
    let storage_dir = storage_probe_path.unwrap_or_else(|| Path::new("."));
    let storage = flm_common::storage_probe::probe_storage_profile(storage_dir);

    let sysfs_vram = probe_linux_sysfs_discrete_vram_bytes();
    let (architecture, device_local_budget_bytes, compute, mut limits) = if let Some(dev) = device {
        let host_caps = flm_common::host_capabilities(dev);
        let dev_caps = dev.caps();
        let arch = if host_caps.unified_memory {
            MemoryArchitecture::Unified
        } else {
            MemoryArchitecture::Discrete
        };
        let dev_local = match arch {
            MemoryArchitecture::Unified => effective_host_avail,
            MemoryArchitecture::Discrete => dev
                .memory_usage()
                .and_then(|u| u.available_bytes.filter(|&b| b > 0))
                .or_else(|| sysfs_vram.map(|(_, avail)| avail))
                .unwrap_or(host_caps.device_memory_bytes),
        };
        let compute_prof = ComputeProfile {
            subgroup_size: dev_caps.subgroup.subgroup_size.max(1),
            has_subgroup_arithmetic: dev_caps.subgroup.supports_arithmetic,
            has_f16_storage: dev_caps.supports_f16,
            has_coop_matrix: dev_caps.supports_cooperative_matrix,
            cores: cpu_cores,
        };
        let lim = DeviceLimits {
            max_storage_buffer_range: dev_caps.max_storage_buffer_range,
            max_buffer_size: dev_caps
                .max_buffer_size
                .max(dev_caps.max_storage_buffer_range),
            max_compute_workgroup_invocations: dev_caps.max_workgroup_invocations.max(256),
            ..DeviceLimits::default()
        };
        (arch, dev_local, compute_prof, lim)
    } else if let Some((vram_total, vram_avail)) = sysfs_vram {
        let compute_prof = ComputeProfile {
            cores: cpu_cores,
            ..ComputeProfile::default()
        };
        let lim = DeviceLimits {
            max_storage_buffer_range: vram_total,
            max_buffer_size: vram_total,
            ..DeviceLimits::default()
        };
        (MemoryArchitecture::Discrete, vram_avail, compute_prof, lim)
    } else {
        let compute_prof = ComputeProfile {
            cores: cpu_cores,
            ..ComputeProfile::default()
        };
        (
            MemoryArchitecture::Unified,
            effective_host_avail,
            compute_prof,
            DeviceLimits::default(),
        )
    };

    if let Some(explicit_cap) = host_budget_override {
        limits.max_storage_buffer_range = limits.max_storage_buffer_range.min(explicit_cap);
        limits.max_buffer_size = limits.max_buffer_size.min(explicit_cap);
    }

    DeviceProfile {
        memory: MemoryProfile {
            total_ram_bytes: effective_total_ram,
            available_budget_bytes: effective_host_avail,
            device_local_budget_bytes: if host_budget_override.is_some() {
                device_local_budget_bytes.min(effective_host_avail)
            } else {
                device_local_budget_bytes
            },
            pressure: MemoryPressure::Normal,
            architecture,
            reclaimable_breakdown: None,
        },
        storage,
        compute,
        limits,
        thermal: ThermalProfile::default(),
    }
}

/// Resolves an existing checkpoint path on disk from `checkpoint_hint` and `env`.
#[must_use]
pub fn resolve_existing_checkpoint_path_with_env(
    checkpoint_hint: Option<&str>,
    env: &StudioEnvironment,
) -> Option<PathBuf> {
    let raw = checkpoint_hint.map(str::trim).filter(|s| !s.is_empty())?;
    let direct = PathBuf::from(raw);
    if direct.exists() {
        return Some(direct);
    }
    if let Some(ref store_dir) = env.store_dir {
        let in_models = store_dir.join(DIR_MODELS).join(raw);
        if in_models.exists() {
            return Some(in_models);
        }
        let in_store = store_dir.join(raw);
        if in_store.exists() {
            return Some(in_store);
        }
    }
    if let Some(ref workdir) = env.workdir {
        let in_workdir = workdir.join(raw);
        if in_workdir.exists() {
            return Some(in_workdir);
        }
        let in_workdir_models = workdir.join(DIR_MODELS).join(raw);
        if in_workdir_models.exists() {
            return Some(in_workdir_models);
        }
    }
    if let Some(ref mounted) = env.mounted_model_dir
        && mounted.exists()
        && mounted
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == raw)
    {
        return Some(mounted.clone());
    }
    None
}

/// Resolves an existing training dataset file on disk from `dataset_hint` and `env`.
#[must_use]
pub fn resolve_existing_dataset_path_with_env(
    dataset_hint: &str,
    env: &StudioEnvironment,
) -> Option<PathBuf> {
    let raw = dataset_hint.trim();
    if raw.is_empty() {
        return None;
    }
    let direct = PathBuf::from(raw);
    if direct.is_file() {
        return Some(direct);
    }
    if let Some(ref workdir) = env.workdir {
        let in_workdir = workdir.join(raw);
        if in_workdir.is_file() {
            return Some(in_workdir);
        }
    }
    if let Some(ref store_dir) = env.store_dir {
        let in_store = store_dir.join(raw);
        if in_store.is_file() {
            return Some(in_store);
        }
    }
    None
}

struct StudioFileHeaderReader {
    file: std::fs::File,
    len: u64,
}

impl HeaderByteReader for StudioFileHeaderReader {
    fn archive_len(&self) -> u64 {
        self.len
    }

    fn read_header_at(&self, offset: u64, buf: &mut [u8]) -> flm_common::Result<()> {
        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut clone = self.file.try_clone().map_err(flm_common::Error::Io)?;
        clone
            .seek(SeekFrom::Start(offset))
            .map_err(flm_common::Error::Io)?;
        clone.read_exact(buf).map_err(flm_common::Error::Io)?;
        Ok(())
    }
}

fn parse_safetensors_header_file(path: &Path) -> Result<ArchiveHeaderSummary, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("open failed: {e}"))?;
    let len = file
        .metadata()
        .map_err(|e| format!("stat failed: {e}"))?
        .len();
    let reader = StudioFileHeaderReader { file, len };
    ArchiveHeaderSummary::parse_header_only(&reader, DEFAULT_QUANTIZE_ROW_BLOCK)
        .map_err(|e| e.to_string())
}

#[derive(Default, Clone, Copy)]
struct ConfigJsonDims {
    vocab_size: Option<usize>,
    hidden_size: Option<usize>,
    num_layers: Option<usize>,
    adapted_projections: Option<usize>,
}

fn read_non_zero_usize_key(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    cfg_path: &Path,
) -> Result<Option<usize>, TrainingStudioError> {
    let Some(val) = obj.get(key) else {
        return Ok(None);
    };
    let Some(raw) = val.as_u64() else {
        return Err(TrainingStudioError::InvalidCheckpointHeader {
            path: cfg_path.display().to_string(),
            detail: format!("'{key}' in JSON config must be a positive integer"),
        });
    };
    let parsed =
        usize::try_from(raw).map_err(|e| TrainingStudioError::InvalidCheckpointHeader {
            path: cfg_path.display().to_string(),
            detail: format!("'{key}' overflows usize: {e}"),
        })?;
    if parsed == 0 {
        return Err(TrainingStudioError::InvalidCheckpointHeader {
            path: cfg_path.display().to_string(),
            detail: format!("'{key}' in JSON config must be > 0"),
        });
    }
    Ok(Some(parsed))
}

fn parse_checkpoint_json_dims(dir: &Path) -> Result<ConfigJsonDims, TrainingStudioError> {
    let cfg_path = if dir.join(FILE_CONFIG_JSON).is_file() {
        dir.join(FILE_CONFIG_JSON)
    } else if dir.join(FILE_MODEL_SPEC_JSON).is_file() {
        dir.join(FILE_MODEL_SPEC_JSON)
    } else {
        return Ok(ConfigJsonDims::default());
    };
    let bytes =
        std::fs::read(&cfg_path).map_err(|e| TrainingStudioError::InvalidCheckpointHeader {
            path: cfg_path.display().to_string(),
            detail: format!("failed reading config JSON: {e}"),
        })?;
    let val: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
        TrainingStudioError::InvalidCheckpointHeader {
            path: cfg_path.display().to_string(),
            detail: format!("malformed JSON in '{}': {e}", cfg_path.display()),
        }
    })?;
    let Some(root) = val.as_object() else {
        return Err(TrainingStudioError::InvalidCheckpointHeader {
            path: cfg_path.display().to_string(),
            detail: "checkpoint config JSON root must be an object".to_owned(),
        });
    };
    let target = root
        .get("text_config")
        .or_else(|| root.get("dims"))
        .and_then(serde_json::Value::as_object)
        .unwrap_or(root);
    let vocab_size = read_non_zero_usize_key(target, "vocab_size", &cfg_path)?
        .or(read_non_zero_usize_key(root, "vocab_size", &cfg_path)?);
    let hidden_size = read_non_zero_usize_key(target, "hidden_size", &cfg_path)?
        .or(read_non_zero_usize_key(root, "hidden_size", &cfg_path)?);
    let num_layers = read_non_zero_usize_key(target, "num_hidden_layers", &cfg_path)?.or(
        read_non_zero_usize_key(root, "num_hidden_layers", &cfg_path)?,
    );
    let adapted_projections = root
        .get("target_modules")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len)
        .filter(|&n| n > 0);
    Ok(ConfigJsonDims {
        vocab_size,
        hidden_size,
        num_layers,
        adapted_projections,
    })
}

fn gguf_meta_usize(store: &GgufMappedStore, key: &str) -> Option<usize> {
    match store.metadata().get(key)? {
        GgufMetadataValue::U32(v) => usize::try_from(*v).map_or(None, |n| (n > 0).then_some(n)),
        GgufMetadataValue::U64(v) => usize::try_from(*v).map_or(None, |n| (n > 0).then_some(n)),
        GgufMetadataValue::I32(v) => usize::try_from(*v).map_or(None, |n| (n > 0).then_some(n)),
        GgufMetadataValue::I64(v) => usize::try_from(*v).map_or(None, |n| (n > 0).then_some(n)),
        _ => None,
    }
}

fn inspect_gguf_checkpoint(path: &Path) -> Result<InspectedStudioCheckpoint, TrainingStudioError> {
    let store =
        GgufMappedStore::open(path).map_err(|e| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: format!("invalid GGUF checkpoint: {e}"),
        })?;
    let arch = store.architecture().unwrap_or("llama");
    let mut total_tensor_bytes = 0_u64;
    let mut expert_tensor_bytes = 0_u64;
    let mut largest_tensor_bytes = 0_u64;
    let mut param_count = 0_u64;
    let mut max_layer_idx = 0_usize;
    let mut saw_layer = false;
    let mut max_dim = 0_usize;
    let mut min_2d_dim = usize::MAX;
    let mut layer0_projs = 0_usize;

    for (name, desc) in store.tensors() {
        let bytes = desc.byte_len as u64;
        total_tensor_bytes = total_tensor_bytes.saturating_add(bytes);
        largest_tensor_bytes = largest_tensor_bytes.max(bytes);
        if name.contains("ffn_gate_exps")
            || name.contains("ffn_up_exps")
            || name.contains("ffn_down_exps")
            || name.contains(".experts.")
        {
            expert_tensor_bytes = expert_tensor_bytes.saturating_add(bytes);
        }
        let elems = desc
            .dimensions
            .iter()
            .copied()
            .fold(1_u64, u64::saturating_mul);
        param_count = param_count.saturating_add(elems);
        for &d in &desc.dimensions {
            match usize::try_from(d) {
                Ok(du) => {
                    max_dim = max_dim.max(du);
                    if desc.dimensions.len() == 2 && du > 0 {
                        min_2d_dim = min_2d_dim.min(du);
                    }
                }
                Err(err) => {
                    tracing::trace!(dim = d, error = %err, "GGUF tensor dimension overflowed usize");
                }
            }
        }
        if let Some(rest) = name.strip_prefix("blk.")
            && let Some((idx_s, tail)) = rest.split_once('.')
            && let Ok(l_idx) = idx_s.parse::<usize>()
        {
            saw_layer = true;
            max_layer_idx = max_layer_idx.max(l_idx);
            if l_idx == 0 && tail.starts_with("attn_") && tail.ends_with(".weight") {
                layer0_projs += 1;
            }
        }
    }

    let hidden_size = gguf_meta_usize(&store, &format!("{arch}.embedding_length"))
        .or_else(|| (min_2d_dim != usize::MAX).then_some(min_2d_dim))
        .ok_or_else(|| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: "GGUF checkpoint missing embedding_length and 2D tensor dimensions".to_owned(),
        })?;
    let num_layers = gguf_meta_usize(&store, &format!("{arch}.block_count"))
        .or_else(|| saw_layer.then_some(max_layer_idx + 1))
        .ok_or_else(|| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: "GGUF checkpoint missing block_count and blk.<idx> tensors".to_owned(),
        })?;
    let vocab_size = store
        .vocabulary_tokens()
        .map(<[String]>::len)
        .filter(|&n| n > 0)
        .or_else(|| gguf_meta_usize(&store, &format!("{arch}.vocab_size")))
        .or_else(|| (max_dim > 0).then_some(max_dim))
        .ok_or_else(|| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: "GGUF checkpoint missing vocabulary size".to_owned(),
        })?;

    let header = ArchiveHeaderSummary {
        header_bytes: store.data_section_offset() as u64,
        tensor_count: store.tensors().len(),
        total_tensor_bytes,
        non_expert_tensor_bytes: total_tensor_bytes.saturating_sub(expert_tensor_bytes),
        expert_tensor_bytes,
        largest_tensor_bytes,
        largest_row_block_bytes: largest_tensor_bytes.min(64 * 1024),
        inferred_vocab_size: vocab_size,
        inferred_hidden_size: hidden_size,
        inferred_num_layers: num_layers,
    };

    Ok(InspectedStudioCheckpoint {
        path: path.to_path_buf(),
        header,
        vocab_size,
        hidden_size,
        num_layers,
        param_count: param_count.max(1),
        adapted_projections_per_layer: layer0_projs.max(DEFAULT_ADAPTER_PROJECTIONS_PER_LAYER),
        is_gguf: true,
    })
}

/// Inspects a checkpoint file or directory on disk, failing loudly on missing or malformed headers (`L181.A`).
///
/// # Errors
/// Returns [`TrainingStudioError`] if the path is missing or contains no valid `.safetensors` / `.gguf` geometry.
pub fn inspect_studio_checkpoint_on_disk(
    path: &Path,
) -> Result<InspectedStudioCheckpoint, TrainingStudioError> {
    if !path.exists() {
        return Err(TrainingStudioError::CheckpointNotFound {
            path: path.display().to_string(),
        });
    }
    if path.is_file() {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case(EXT_GGUF) {
            return inspect_gguf_checkpoint(path);
        }
        let summary = parse_safetensors_header_file(path).map_err(|detail| {
            TrainingStudioError::InvalidCheckpointHeader {
                path: path.display().to_string(),
                detail,
            }
        })?;
        let parent_dims = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => parse_checkpoint_json_dims(p)?,
            _ => ConfigJsonDims::default(),
        };
        return finalize_safetensors_inspection(path, summary, parent_dims);
    }

    let cfg_dims = parse_checkpoint_json_dims(path)?;
    for cand_name in CANDIDATE_SAFETENSORS_NAMES {
        let cand = path.join(cand_name);
        if cand.is_file() {
            let summary = parse_safetensors_header_file(&cand).map_err(|detail| {
                TrainingStudioError::InvalidCheckpointHeader {
                    path: cand.display().to_string(),
                    detail,
                }
            })?;
            return finalize_safetensors_inspection(path, summary, cfg_dims);
        }
    }

    let entries =
        std::fs::read_dir(path).map_err(|e| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: format!("failed reading directory: {e}"),
        })?;
    let mut total_st_bytes = 0_u64;
    let mut first_st: Option<ArchiveHeaderSummary> = None;
    let mut first_gguf: Option<PathBuf> = None;
    for entry_res in entries {
        let Ok(entry) = entry_res else {
            continue;
        };
        let ep = entry.path();
        if !ep.is_file() {
            continue;
        }
        let ext = ep.extension().and_then(|s| s.to_str()).unwrap_or("");
        if ext.eq_ignore_ascii_case(EXT_SAFETENSORS) {
            if first_st.is_none() {
                first_st = Some(parse_safetensors_header_file(&ep).map_err(|detail| {
                    TrainingStudioError::InvalidCheckpointHeader {
                        path: ep.display().to_string(),
                        detail,
                    }
                })?);
            }
            match entry.metadata() {
                Ok(meta) => total_st_bytes = total_st_bytes.saturating_add(meta.len()),
                Err(err) => {
                    tracing::trace!(path = %ep.display(), error = %err, "Failed reading safetensors shard metadata");
                }
            }
        } else if ext.eq_ignore_ascii_case(EXT_GGUF) && first_gguf.is_none() {
            first_gguf = Some(ep);
        }
    }
    if let Some(mut summary) = first_st {
        if total_st_bytes > summary.total_tensor_bytes {
            summary.total_tensor_bytes = total_st_bytes;
            summary.non_expert_tensor_bytes =
                total_st_bytes.saturating_sub(summary.expert_tensor_bytes);
        }
        return finalize_safetensors_inspection(path, summary, cfg_dims);
    }
    if let Some(gguf_file) = first_gguf {
        return inspect_gguf_checkpoint(&gguf_file);
    }
    Err(TrainingStudioError::InvalidCheckpointHeader {
        path: path.display().to_string(),
        detail: "checkpoint contains no readable .safetensors or .gguf weights".to_owned(),
    })
}

fn finalize_safetensors_inspection(
    path: &Path,
    mut summary: ArchiveHeaderSummary,
    cfg_dims: ConfigJsonDims,
) -> Result<InspectedStudioCheckpoint, TrainingStudioError> {
    let hidden_size = cfg_dims
        .hidden_size
        .or_else(|| (summary.inferred_hidden_size > 0).then_some(summary.inferred_hidden_size))
        .ok_or_else(|| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: "unable to infer non-zero hidden_size from config.json or safetensors header"
                .to_owned(),
        })?;
    let vocab_size = cfg_dims
        .vocab_size
        .or_else(|| (summary.inferred_vocab_size > 0).then_some(summary.inferred_vocab_size))
        .ok_or_else(|| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: "unable to infer non-zero vocab_size from config.json or safetensors header"
                .to_owned(),
        })?;
    let num_layers = cfg_dims
        .num_layers
        .or_else(|| (summary.inferred_num_layers > 0).then_some(summary.inferred_num_layers))
        .or_else(|| (summary.tensor_count > 0).then_some(1))
        .ok_or_else(|| TrainingStudioError::InvalidCheckpointHeader {
            path: path.display().to_string(),
            detail: "checkpoint contains zero tensors and no num_hidden_layers".to_owned(),
        })?;
    summary.inferred_hidden_size = hidden_size;
    summary.inferred_vocab_size = vocab_size;
    summary.inferred_num_layers = num_layers;

    // Derive parameter count from actual tensor payload bytes (assuming >= 2 bytes/param for BF16/FP16 or 4 bytes for F32; min non-zero).
    let param_count = summary.total_tensor_bytes.div_euclid(2).max(
        (vocab_size as u64)
            .saturating_mul(hidden_size as u64)
            .saturating_add(
                (num_layers as u64)
                    .saturating_mul(hidden_size as u64)
                    .saturating_mul(hidden_size as u64)
                    .saturating_mul(4),
            ),
    );
    let adapted_projections_per_layer = cfg_dims
        .adapted_projections
        .unwrap_or(DEFAULT_ADAPTER_PROJECTIONS_PER_LAYER);

    Ok(InspectedStudioCheckpoint {
        path: path.to_path_buf(),
        header: summary,
        vocab_size,
        hidden_size,
        num_layers,
        param_count: param_count.max(1),
        adapted_projections_per_layer,
        is_gguf: false,
    })
}

/// Probes the active [`DeviceProfile`] and inspects `checkpoint_hint` on disk (`L181.A`).
///
/// # Errors
/// Returns [`TrainingStudioError`] if `checkpoint_hint` is empty, missing on disk, or malformed.
pub fn build_studio_device_and_header_with_env(
    host_budget_override: Option<u64>,
    checkpoint_hint: Option<&str>,
    env: &StudioEnvironment,
) -> Result<(DeviceProfile, InspectedStudioCheckpoint), TrainingStudioError> {
    let raw_hint = checkpoint_hint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| TrainingStudioError::CheckpointNotFound {
            path: EMPTY_PATH_PLACEHOLDER.to_owned(),
        })?;
    let resolved_path =
        resolve_existing_checkpoint_path_with_env(Some(raw_hint), env).ok_or_else(|| {
            TrainingStudioError::CheckpointNotFound {
                path: raw_hint.to_owned(),
            }
        })?;
    let storage_dir = if resolved_path.is_dir() {
        resolved_path.as_path()
    } else {
        resolved_path.parent().unwrap_or_else(|| Path::new("."))
    };
    let device_profile = probe_studio_device_profile(
        host_budget_override,
        env.compute_device.as_deref(),
        Some(storage_dir),
    );
    let ckpt = inspect_studio_checkpoint_on_disk(&resolved_path)?;
    Ok((device_profile, ckpt))
}
