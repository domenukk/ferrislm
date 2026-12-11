//! Memory-mapped weights locking (`mlock`) facilities (`L141.C.2`).

#[cfg(not(target_arch = "wasm32"))]
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex},
};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    path::{Component, Path, PathBuf},
};

pub use flm_safetensors::advise::MlockError;
#[cfg(not(target_arch = "wasm32"))]
pub use flm_safetensors::lock_slice;

/// No-op memory lock on `wasm32`.
///
/// # Errors
/// Never returns an error on `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn lock_slice(slice: &[u8]) -> Result<(), MlockError> {
    tracing::trace!(len = slice.len(), "lock_slice is a no-op on wasm32");
    Ok(())
}

use crate::{
    model::Model,
    modules::{QuantBuffer, QuantLinear},
};

const MODEL_SAFETENSORS_FILENAME: &str = "model.safetensors";
const MODEL_SAFETENSORS_INDEX_FILENAME: &str = "model.safetensors.index.json";
const ERRNO_EINVAL: i32 = 22;

#[derive(Debug, Default, serde::Deserialize)]
struct SafetensorsIndexManifest {
    #[serde(default)]
    weight_map: BTreeMap<String, String>,
}

#[cfg(not(target_arch = "wasm32"))]
static LOCKED_WEIGHT_MAPPINGS: LazyLock<
    Mutex<HashMap<PathBuf, Arc<flm_safetensors::source::MmapSource>>>,
> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// Releases all owned [`flm_safetensors::source::MmapSource`] handles retained by [`lock_mapped_weight_file`].
pub fn clear_locked_weight_mappings() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        LOCKED_WEIGHT_MAPPINGS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
    #[cfg(target_arch = "wasm32")]
    tracing::trace!("clear_locked_weight_mappings is a no-op on wasm32");
}

fn invalid_path_mlock_error(requested_bytes: usize, detail: impl Into<String>) -> MlockError {
    MlockError {
        requested_bytes,
        current_limit: None,
        limit_display: detail.into(),
        errno: ERRNO_EINVAL,
    }
}

fn validate_shard_filename(name: &str) -> Result<(), MlockError> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.contains('\0')
        || name.contains("..")
    {
        return Err(invalid_path_mlock_error(
            0,
            format!("invalid safetensors shard filename '{name}'"),
        ));
    }
    let mut comps = Path::new(name).components();
    let is_single_normal =
        matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none();
    if !is_single_normal {
        return Err(invalid_path_mlock_error(
            0,
            format!("safetensors shard '{name}' must be a single normal filename"),
        ));
    }
    Ok(())
}

fn ensure_contained_file(canon_dir: &Path, candidate: &Path) -> Result<PathBuf, MlockError> {
    let canon = candidate.canonicalize().map_err(|err| {
        invalid_path_mlock_error(
            0,
            format!("failed to canonicalize '{}': {err}", candidate.display()),
        )
    })?;
    if !canon.starts_with(canon_dir) {
        return Err(invalid_path_mlock_error(
            0,
            format!(
                "path '{}' escapes model directory '{}'",
                candidate.display(),
                canon_dir.display()
            ),
        ));
    }
    Ok(canon)
}

/// Locks a memory-mapped byte slice into RAM using `rustix::mm::mlock` (`L141.C.2`).
///
/// # Errors
/// Returns [`MlockError`] if `mlock` fails (e.g. `RLIMIT_MEMLOCK` exceeded).
pub fn mlock_slice(slice: &[u8]) -> Result<(), MlockError> {
    lock_slice(slice)
}

fn collect_quant_buffer<'a, T: bytemuck::Pod>(
    buf: &'a QuantBuffer<T>,
    seen_addrs: &mut HashSet<usize>,
    slices: &mut Vec<&'a [u8]>,
) {
    if let QuantBuffer::ZeroCopy { source, .. } = buf
        && let Some(slice) = source.source().as_slice()
        && !slice.is_empty()
    {
        let addr = slice.as_ptr() as usize;
        if seen_addrs.insert(addr) {
            slices.push(slice);
        }
    }
}

fn collect_linear_buffers<'a>(
    linear: &'a QuantLinear,
    seen_addrs: &mut HashSet<usize>,
    slices: &mut Vec<&'a [u8]>,
) {
    collect_quant_buffer(&linear.w_q, seen_addrs, slices);
    collect_quant_buffer(&linear.scales, seen_addrs, slices);
    collect_quant_buffer(&linear.biases, seen_addrs, slices);
}

/// Locks all unique memory-mapped weight buffers referenced by `model` into physical RAM (`L141.C.2`).
///
/// Returns the total number of bytes successfully locked into RAM.
///
/// # Errors
/// Returns [`MlockError`] if `mlock` fails (e.g. `RLIMIT_MEMLOCK` exceeded).
pub fn lock_model_mapped_weights(model: &Model) -> Result<usize, MlockError> {
    let mut seen_addrs = HashSet::new();
    let mut slices = Vec::new();

    collect_linear_buffers(&model.word_embeddings, &mut seen_addrs, &mut slices);
    collect_linear_buffers(&model.lm_head, &mut seen_addrs, &mut slices);

    for layer in &model.layers {
        match &layer.attention {
            crate::model::AttentionModule::Gqa(gqa) => {
                collect_linear_buffers(&gqa.q_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&gqa.k_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&gqa.v_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&gqa.o_proj, &mut seen_addrs, &mut slices);
            }
            crate::model::AttentionModule::Mla(mla) => {
                collect_linear_buffers(&mla.q_a_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&mla.q_b_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&mla.kv_a_proj_with_mqa, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&mla.kv_b_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&mla.dense, &mut seen_addrs, &mut slices);
                if let Some(ref g) = mla.g_proj {
                    collect_linear_buffers(g, &mut seen_addrs, &mut slices);
                }
            }
            crate::model::AttentionModule::Kda(kda) => {
                collect_linear_buffers(&kda.q_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&kda.k_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&kda.v_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&kda.o_proj, &mut seen_addrs, &mut slices);
            }
            crate::model::AttentionModule::Mamba2(_) | crate::model::AttentionModule::Rwkv7(_) => {}
        }
        match &layer.mlp {
            crate::model::MlpModule::Dense(dense) => {
                collect_linear_buffers(&dense.gate_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&dense.up_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&dense.down_proj, &mut seen_addrs, &mut slices);
            }
            crate::model::MlpModule::Moe(moe) => {
                collect_linear_buffers(&moe.shared_up_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&moe.shared_gate_proj, &mut seen_addrs, &mut slices);
                collect_linear_buffers(&moe.shared_down_proj, &mut seen_addrs, &mut slices);
                for expert in &moe.experts {
                    collect_linear_buffers(&expert.up_proj, &mut seen_addrs, &mut slices);
                    collect_linear_buffers(&expert.gate_proj, &mut seen_addrs, &mut slices);
                    collect_linear_buffers(&expert.down_proj, &mut seen_addrs, &mut slices);
                }
            }
        }
    }

    let mut total_locked = 0usize;
    for slice in slices {
        lock_slice(slice)?;
        total_locked = total_locked.saturating_add(slice.len());
    }

    if total_locked == 0
        && let Some(ref dir) = model.model_dir
    {
        let dir_locked = lock_weights_in_dir(dir)?;
        total_locked = total_locked.saturating_add(dir_locked);
    }

    Ok(total_locked)
}

/// Locks memory-mapped weight files residing in `dir` into physical RAM (`L141.C.2`).
///
/// # Errors
/// Returns [`MlockError`] if `mlock` fails, if `model.safetensors.index.json` exceeds
/// [`flm_safetensors::MAX_HEADER_BYTES`], or if any shard filename or symlink escapes `dir`.
pub fn lock_weights_in_dir(dir: &Path) -> Result<usize, MlockError> {
    let canon_dir = match dir.canonicalize() {
        Ok(c) => c,
        Err(err) => {
            tracing::debug!(path = %dir.display(), error = %err, "Model directory unavailable for mlock");
            return Ok(0);
        }
    };
    let mut total_locked = 0usize;
    let single = dir.join(MODEL_SAFETENSORS_FILENAME);
    match std::fs::symlink_metadata(&single) {
        Ok(_) => {
            let canon_single = ensure_contained_file(&canon_dir, &single)?;
            if canon_single.is_file() {
                let n = lock_mapped_weight_file(&canon_single)?;
                total_locked = total_locked.saturating_add(n);
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(invalid_path_mlock_error(
                0,
                format!("failed reading metadata '{}': {err}", single.display()),
            ));
        }
    }
    let index = dir.join(MODEL_SAFETENSORS_INDEX_FILENAME);
    match std::fs::symlink_metadata(&index) {
        Ok(index_meta) => {
            let canon_index = ensure_contained_file(&canon_dir, &index)?;
            let real_meta = std::fs::metadata(&canon_index).map_err(|err| {
                invalid_path_mlock_error(0, format!("failed reading index metadata: {err}"))
            })?;
            let max_bytes = flm_safetensors::MAX_HEADER_BYTES as u64;
            if real_meta.len() > max_bytes || index_meta.len() > max_bytes {
                let req = match usize::try_from(real_meta.len()).as_ref() {
                    Ok(&val) => val,
                    Err(_overflow) => usize::MAX,
                };
                return Err(MlockError {
                    requested_bytes: req,
                    current_limit: Some(max_bytes),
                    limit_display: format!(
                        "{} bytes (MAX_HEADER_BYTES)",
                        flm_safetensors::MAX_HEADER_BYTES
                    ),
                    errno: ERRNO_EINVAL,
                });
            }
            match std::fs::read(&canon_index) {
                Ok(bytes) => match serde_json::from_slice::<SafetensorsIndexManifest>(&bytes) {
                    Ok(manifest) => {
                        let mut shard_names = BTreeSet::new();
                        for shard_name in manifest.weight_map.values() {
                            validate_shard_filename(shard_name)?;
                            shard_names.insert(shard_name.clone());
                        }
                        for name in shard_names {
                            let p = dir.join(&name);
                            match std::fs::symlink_metadata(&p) {
                                Ok(_) => {
                                    let canon_shard = ensure_contained_file(&canon_dir, &p)?;
                                    if canon_shard.is_file() {
                                        let n = lock_mapped_weight_file(&canon_shard)?;
                                        total_locked = total_locked.saturating_add(n);
                                    }
                                }
                                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                                Err(err) => {
                                    return Err(invalid_path_mlock_error(
                                        0,
                                        format!(
                                            "failed reading shard metadata '{}': {err}",
                                            p.display()
                                        ),
                                    ));
                                }
                            }
                        }
                    }
                    Err(err) => {
                        tracing::debug!(path = %canon_index.display(), error = %err, "Failed parsing index json");
                    }
                },
                Err(err) => {
                    tracing::debug!(path = %canon_index.display(), error = %err, "Failed reading index json");
                }
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(invalid_path_mlock_error(
                0,
                format!("failed reading index symlink metadata: {err}"),
            ));
        }
    }
    Ok(total_locked)
}

/// Opens, memory-maps, and locks a single weights file into RAM (`L141.C.2`).
///
/// Retains the backing `Arc<MmapSource>` in a deduplicated map keyed by canonical path so pages
/// stay mapped and locked without `Box::leak`.
///
/// # Errors
/// Returns [`MlockError`] if `mlock` fails (e.g. `RLIMIT_MEMLOCK` exceeded).
pub fn lock_mapped_weight_file(path: &Path) -> Result<usize, MlockError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use flm_safetensors::source::ByteSource;
        let canon = match path.canonicalize() {
            Ok(c) => c,
            Err(err) => {
                tracing::debug!(path = %path.display(), error = %err, "Could not canonicalize weight file for mlock");
                return Ok(0);
            }
        };
        let cached = LOCKED_WEIGHT_MAPPINGS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&canon)
            .cloned();
        if let Some(existing) = cached {
            if let Some(slice) = existing.as_slice() {
                lock_slice(slice)?;
                return Ok(slice.len());
            }
            return Ok(0);
        }
        let source = match flm_safetensors::source::MmapSource::open(&canon) {
            Ok(src) => Arc::new(src),
            Err(err) => {
                tracing::debug!(path = %canon.display(), error = %err, "Could not open MmapSource for weight file");
                return Ok(0);
            }
        };
        if let Some(slice) = source.as_slice() {
            let len = slice.len();
            lock_slice(slice)?;
            LOCKED_WEIGHT_MAPPINGS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(canon, Arc::clone(&source));
            Ok(len)
        } else {
            Ok(0)
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        tracing::trace!(path = %path.display(), "lock_mapped_weight_file is a no-op on wasm32");
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mlock_error_display_contains_required_fields() {
        let err = MlockError {
            requested_bytes: 1_048_576,
            current_limit: Some(65536),
            limit_display: "65536 bytes".to_owned(),
            errno: 12,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("RLIMIT_MEMLOCK"),
            "Error message must name RLIMIT_MEMLOCK: {msg}"
        );
        assert!(
            msg.contains("65536 bytes"),
            "Error message must name current limit: {msg}"
        );
        assert!(
            msg.contains("1048576"),
            "Error message must name requested bytes: {msg}"
        );
    }

    #[test]
    fn test_mlock_slice_zero_bytes() -> Result<(), MlockError> {
        let empty: [u8; 0] = [];
        mlock_slice(&empty)?;
        Ok(())
    }

    #[test]
    fn test_mlock_slice_heap_buffer() {
        let buf = vec![1u8, 2, 3, 4];
        match mlock_slice(&buf) {
            Ok(()) => {}
            Err(e) => {
                assert_eq!(e.requested_bytes, 4);
                assert!(e.to_string().contains("RLIMIT_MEMLOCK"));
            }
        }
    }
}
