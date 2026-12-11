//! Shared cache directory resolution and atomic temp-file writing utilities.
//!
//! Used by both the Vulkan and native `wgpu` backends plus `reflect::compile` layout
//! caching so there is one canonical precedence order across the crate.

use std::{
    ffi::OsString,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Mutex, Once, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{
    ENV_FLM_PIPELINE_CACHE_DIR, ENV_GPU_COMPUTE_CACHE_DIR, ENV_HOME, ENV_LOCALAPPDATA,
    ENV_USERPROFILE, ENV_XDG_CACHE_HOME,
};

const ROOT_PATH_STR: &str = "/";
const ANDROID_LOCAL_TMP_DIR: &str = "/data/local/tmp";
const DIR_DOT_CACHE: &str = ".cache";
const DIR_GPU_COMPUTE: &str = "gpu-compute";

static TMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);
static CACHE_DIR_OVERRIDE: Mutex<Option<PathBuf>> = Mutex::new(None);
static LEGACY_ENV_WARN_ONCE: Once = Once::new();

/// Sets or clears the process-wide default cache root directory override.
///
/// Primarily used by sandboxed mobile/desktop apps (Android/iOS) whose `HOME` / `XDG_CACHE_HOME`
/// are unwritable. Pass `None` to restore environment-based default resolution.
pub(crate) fn set_cache_dir_override(dir: Option<PathBuf>) {
    *CACHE_DIR_OVERRIDE
        .lock()
        .unwrap_or_else(PoisonError::into_inner) = dir;
}

/// Returns the active in-process cache directory override, if configured.
#[must_use]
pub(crate) fn cache_dir_override() -> Option<PathBuf> {
    CACHE_DIR_OVERRIDE
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

struct CacheDirEnv {
    explicit_gpu_cache: Option<OsString>,
    explicit_flm_cache: Option<OsString>,
    xdg_cache_home: Option<OsString>,
    home: Option<OsString>,
    local_appdata: Option<OsString>,
    userprofile: Option<OsString>,
    temp_dir: PathBuf,
}

fn resolve_cache_dir_from(env: CacheDirEnv, warn_legacy: bool) -> PathBuf {
    if let Some(dir) = env.explicit_gpu_cache.filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    if let Some(dir) = env.explicit_flm_cache.filter(|v| !v.is_empty()) {
        if warn_legacy {
            LEGACY_ENV_WARN_ONCE.call_once(|| {
                tracing::warn!(
                    "FLM_PIPELINE_CACHE_DIR is deprecated; set GPU_COMPUTE_CACHE_DIR instead"
                );
            });
        }
        return PathBuf::from(dir);
    }
    if let Some(xdg) = env.xdg_cache_home.filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join(DIR_GPU_COMPUTE);
    }
    if let Some(home) = env.home.filter(|h| !h.is_empty() && h != ROOT_PATH_STR) {
        return PathBuf::from(home)
            .join(DIR_DOT_CACHE)
            .join(DIR_GPU_COMPUTE);
    }
    if let Some(local_appdata) = env.local_appdata.filter(|v| !v.is_empty()) {
        return PathBuf::from(local_appdata).join(DIR_GPU_COMPUTE);
    }
    if let Some(profile) = env.userprofile.filter(|v| !v.is_empty()) {
        return PathBuf::from(profile)
            .join(DIR_DOT_CACHE)
            .join(DIR_GPU_COMPUTE);
    }
    if env.temp_dir.as_os_str() == ROOT_PATH_STR {
        PathBuf::from(ANDROID_LOCAL_TMP_DIR)
            .join(DIR_DOT_CACHE)
            .join(DIR_GPU_COMPUTE)
    } else {
        env.temp_dir.join(DIR_DOT_CACHE).join(DIR_GPU_COMPUTE)
    }
}

/// Resolves the canonical `gpu-compute` cache root directory.
///
/// Precedence:
/// 1. Explicit in-process override configured via [`set_cache_dir_override`] (or
///    `gpu_compute::vulkan::pipeline_cache::set_pipeline_cache_dir`).
/// 2. `GPU_COMPUTE_CACHE_DIR` (used directly, when non-empty).
/// 3. Legacy `FLM_PIPELINE_CACHE_DIR` (deprecated; emits a one-time `tracing::warn!`).
/// 4. `<XDG_CACHE_HOME>/gpu-compute` (when non-empty).
/// 5. `<HOME>/.cache/gpu-compute` (when non-empty and not `/`).
/// 6. `<LOCALAPPDATA>/gpu-compute` (Windows, when non-empty).
/// 7. `<USERPROFILE>/.cache/gpu-compute` (Windows, when non-empty).
/// 8. `<temp_dir>/.cache/gpu-compute` (falling back to `/data/local/tmp/.cache/gpu-compute`
///    when `temp_dir` returns `/`).
#[must_use]
pub(crate) fn resolve_cache_dir() -> PathBuf {
    if let Some(dir) = cache_dir_override() {
        return dir;
    }
    resolve_cache_dir_from(
        CacheDirEnv {
            explicit_gpu_cache: std::env::var_os(ENV_GPU_COMPUTE_CACHE_DIR),
            explicit_flm_cache: std::env::var_os(ENV_FLM_PIPELINE_CACHE_DIR),
            xdg_cache_home: std::env::var_os(ENV_XDG_CACHE_HOME),
            home: std::env::var_os(ENV_HOME),
            local_appdata: std::env::var_os(ENV_LOCALAPPDATA),
            userprofile: std::env::var_os(ENV_USERPROFILE),
            temp_dir: std::env::temp_dir(),
        },
        true,
    )
}

/// Atomically writes `data` to `path` via a unique sibling temp file and rename.
///
/// The temporary file name incorporates both the current process ID and a monotonically
/// increasing [`AtomicU64`] counter so concurrent threads and processes never collide.
/// When `sync` is `true`, calls `File::sync_all` before renaming.
pub(crate) fn atomic_write_file(path: &Path, data: &[u8], sync: bool) -> std::io::Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        fs::create_dir_all(parent)?;
    }
    let seq = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let stem = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or("cache");
    let tmp_path = parent.join(format!(".tmp_{stem}_{pid}_{seq}"));

    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(&tmp_path)?;
        file.write_all(data)?;
        if sync {
            file.sync_all()?;
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        if let Err(rm_err) = fs::remove_file(&tmp_path) {
            tracing::trace!(
                error = %rm_err,
                path = %tmp_path.display(),
                "failed to clean up temporary cache file after write failure"
            );
        }
        return Err(err);
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        if let Err(rm_err) = fs::remove_file(&tmp_path) {
            tracing::trace!(
                error = %rm_err,
                path = %tmp_path.display(),
                "failed to clean up temporary cache file after rename failure"
            );
        }
        return Err(err);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_file_writes_and_replaces_without_leaving_temp_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("nested").join("entry.bin");
        atomic_write_file(&target, b"first", false).expect("first write");
        assert_eq!(fs::read(&target).expect("read first"), b"first");
        atomic_write_file(&target, b"second-payload", true).expect("second write");
        assert_eq!(fs::read(&target).expect("read second"), b"second-payload");

        let leftovers: Vec<_> = fs::read_dir(dir.path().join("nested"))
            .expect("read dir")
            .map(|e| {
                e.expect("dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        assert_eq!(leftovers, vec!["entry.bin".to_owned()]);
    }

    #[test]
    fn resolves_windows_localappdata_and_userprofile_fallbacks() {
        let temp = PathBuf::from("fallback-tmp");
        let with_localappdata = resolve_cache_dir_from(
            CacheDirEnv {
                explicit_gpu_cache: None,
                explicit_flm_cache: None,
                xdg_cache_home: None,
                home: None,
                local_appdata: Some(OsString::from("local-app-data")),
                userprofile: Some(OsString::from("user-profile")),
                temp_dir: temp.clone(),
            },
            false,
        );
        assert_eq!(
            with_localappdata,
            PathBuf::from("local-app-data").join(DIR_GPU_COMPUTE)
        );

        let with_userprofile = resolve_cache_dir_from(
            CacheDirEnv {
                explicit_gpu_cache: None,
                explicit_flm_cache: None,
                xdg_cache_home: None,
                home: None,
                local_appdata: None,
                userprofile: Some(OsString::from("user-profile")),
                temp_dir: temp.clone(),
            },
            false,
        );
        assert_eq!(
            with_userprofile,
            PathBuf::from("user-profile")
                .join(DIR_DOT_CACHE)
                .join(DIR_GPU_COMPUTE)
        );

        let with_xdg = resolve_cache_dir_from(
            CacheDirEnv {
                explicit_gpu_cache: None,
                explicit_flm_cache: None,
                xdg_cache_home: Some(OsString::from("xdg-cache")),
                home: Some(OsString::from("unix-home")),
                local_appdata: Some(OsString::from("local-app-data")),
                userprofile: Some(OsString::from("user-profile")),
                temp_dir: temp.clone(),
            },
            false,
        );
        assert_eq!(with_xdg, PathBuf::from("xdg-cache").join(DIR_GPU_COMPUTE));

        let with_temp_only = resolve_cache_dir_from(
            CacheDirEnv {
                explicit_gpu_cache: None,
                explicit_flm_cache: None,
                xdg_cache_home: None,
                home: None,
                local_appdata: None,
                userprofile: None,
                temp_dir: temp.clone(),
            },
            false,
        );
        assert_eq!(
            with_temp_only,
            temp.join(DIR_DOT_CACHE).join(DIR_GPU_COMPUTE)
        );
    }
}
