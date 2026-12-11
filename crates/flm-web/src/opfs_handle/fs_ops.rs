//! Asynchronous and worker-synchronous OPFS directory/file lifecycle helpers.
//!
//! Supports both flat OPFS keys (`org__repo__model.safetensors`) and nested slash-delimited
//! OPFS paths (`chat/index.json`, `chat/convs/<id>.json`, `config/agent.toml`) across open,
//! size query, removal, and atomic move/commit operations.

#[cfg(target_arch = "wasm32")]
use web_sys::FileSystemSyncAccessHandle;

use super::OpfsSyncHandle;
#[cfg(not(target_arch = "wasm32"))]
use super::mock_registry;
use crate::error::{Result, WebError};

/// Chunk size (`64 KiB`) used when falling back to stream copy during cross-browser OPFS rename.
#[cfg(target_arch = "wasm32")]
const OPFS_RENAME_COPY_CHUNK_BYTES: usize = 64 * 1024;

/// Maximum exact integer representable in an IEEE-754 `f64` (`2^53`).
#[cfg(target_arch = "wasm32")]
const MAX_EXACT_F64_FILE_BYTES: f64 = 9_007_199_254_740_992.0;
#[cfg(target_arch = "wasm32")]
const F64_MANTISSA_BITS: u32 = 52;
#[cfg(target_arch = "wasm32")]
const F64_EXPONENT_MASK: u64 = 0x7ff;
#[cfg(target_arch = "wasm32")]
const F64_EXPONENT_BIAS: u32 = 1023;
#[cfg(target_arch = "wasm32")]
const U64_TOTAL_BITS: u32 = 64;

#[cfg(target_arch = "wasm32")]
const JS_PROP_MOVE: &str = "move";
#[cfg(target_arch = "wasm32")]
const JS_PROP_KEYS: &str = "keys";
#[cfg(target_arch = "wasm32")]
const JS_PROP_NEXT: &str = "next";
#[cfg(target_arch = "wasm32")]
const JS_PROP_DONE: &str = "done";
#[cfg(target_arch = "wasm32")]
const JS_PROP_VALUE: &str = "value";
#[cfg(target_arch = "wasm32")]
const OPFS_PATH_SLASH: char = '/';
#[cfg(target_arch = "wasm32")]
const OPFS_SELF_DIR: &str = ".";
#[cfg(target_arch = "wasm32")]
const OPFS_PARENT_DIR: &str = "..";

#[cfg(target_arch = "wasm32")]
fn split_validated_opfs_path(path: &str) -> Result<(Vec<&str>, &str)> {
    let segments: Vec<&str> = path
        .split(OPFS_PATH_SLASH)
        .filter(|seg| !seg.is_empty())
        .collect();
    for seg in &segments {
        if *seg == OPFS_SELF_DIR || *seg == OPFS_PARENT_DIR {
            return Err(WebError::Opfs(format!(
                "Invalid relative traversal segment in OPFS path '{path}'"
            )));
        }
    }
    let Some((&leaf, dirs)) = segments.split_last() else {
        return Err(WebError::Opfs("OPFS path must not be empty".to_owned()));
    };
    Ok((dirs.to_vec(), leaf))
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn resolve_opfs_parent_dir(
    path: &str,
    create_dirs: bool,
) -> Result<(web_sys::FileSystemDirectoryHandle, Vec<&str>, &str)> {
    use wasm_bindgen::JsCast;

    let (dir_segments, leaf_name) = split_validated_opfs_path(path)?;
    let mut current_dir = get_opfs_root_directory().await?;
    for &segment in &dir_segments {
        let dir_opts = web_sys::FileSystemGetDirectoryOptions::new();
        dir_opts.set_create(create_dirs);
        let dir_promise = current_dir.get_directory_handle_with_options(segment, &dir_opts);
        let dir_val = wasm_bindgen_futures::JsFuture::from(dir_promise)
            .await
            .map_err(|err| {
                WebError::Opfs(format!(
                    "Failed to resolve OPFS directory '{segment}' for '{path}': {err:?}"
                ))
            })?;
        current_dir = dir_val.dyn_into().map_err(|err| {
            WebError::Opfs(format!("Expected FileSystemDirectoryHandle: {err:?}"))
        })?;
    }
    Ok((current_dir, dir_segments, leaf_name))
}

#[cfg(target_arch = "wasm32")]
fn non_negative_f64_to_u64(raw_size: f64) -> Option<u64> {
    if !raw_size.is_finite() || !(0.0..=MAX_EXACT_F64_FILE_BYTES).contains(&raw_size) {
        return None;
    }
    let truncated = raw_size.trunc();
    if truncated == 0.0 {
        return Some(0);
    }
    let bits = truncated.to_bits();
    let biased_exp = (bits >> F64_MANTISSA_BITS) & F64_EXPONENT_MASK;
    let Ok(exp_raw) = u32::try_from(biased_exp) else {
        return None;
    };
    let exp = exp_raw.checked_sub(F64_EXPONENT_BIAS)?;
    if exp >= U64_TOTAL_BITS {
        return None;
    }
    let implicit_one = 1u64 << F64_MANTISSA_BITS;
    let significand = (bits & (implicit_one - 1)) | implicit_one;
    if exp >= F64_MANTISSA_BITS {
        significand.checked_shl(exp - F64_MANTISSA_BITS)
    } else {
        Some(significand >> (F64_MANTISSA_BITS - exp))
    }
}

/// Open an OPFS file by path/name, optionally creating parent directories and the file if missing.
///
/// # Errors
/// Returns [`WebError::Opfs`] if file handle creation or sync access handle creation fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn open_opfs_file(file_name: &str, create: bool) -> Result<OpfsSyncHandle> {
    #[cfg(target_arch = "wasm32")]
    {
        use wasm_bindgen::JsCast;

        let (parent_dir, _dirs, leaf_name) = resolve_opfs_parent_dir(file_name, create).await?;
        let opts = web_sys::FileSystemGetFileOptions::new();
        opts.set_create(create);

        let file_promise = parent_dir.get_file_handle_with_options(leaf_name, &opts);
        let file_val = wasm_bindgen_futures::JsFuture::from(file_promise)
            .await
            .map_err(|err| {
                WebError::Opfs(format!(
                    "Failed to get file handle for {file_name}: {err:?}"
                ))
            })?;

        let file_handle: web_sys::FileSystemFileHandle = file_val
            .dyn_into()
            .map_err(|err| WebError::Opfs(format!("Expected FileSystemFileHandle: {err:?}")))?;

        let sync_promise = file_handle.create_sync_access_handle();
        let sync_val = wasm_bindgen_futures::JsFuture::from(sync_promise)
            .await
            .map_err(|err| WebError::Opfs(format!("create_sync_access_handle failed: {err:?}")))?;

        let sync_handle: FileSystemSyncAccessHandle = sync_val.dyn_into().map_err(|err| {
            WebError::Opfs(format!("Expected FileSystemSyncAccessHandle: {err:?}"))
        })?;

        Ok(OpfsSyncHandle::from_web_handle(sync_handle))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        core::future::ready(()).await;
        open_opfs_file_sync(file_name, create)
    }
}

/// Synchronously open an [`OpfsSyncHandle`] from the mock/worker registry (`L103.H.4`).
///
/// # Errors
/// Returns [`WebError::Opfs`] if the file is not found and `create` is `false`.
pub fn open_opfs_file_sync(file_name: &str, create: bool) -> Result<OpfsSyncHandle> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(storage) = mock_registry::lookup(file_name)? {
            return Ok(OpfsSyncHandle {
                closed: super::register_open_mock_handle(),
                storage: Some(storage),
                sparse_storage: None,
            });
        }
        if create {
            Ok(OpfsSyncHandle {
                closed: super::register_open_mock_handle(),
                storage: Some(mock_registry::create_empty(file_name)?),
                sparse_storage: None,
            })
        } else {
            Err(WebError::Opfs(format!(
                "Mock OPFS file '{file_name}' not found"
            )))
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        Err(WebError::Opfs(format!(
            "OPFS file '{file_name}' (create={create}) must be opened asynchronously via OpfsHandleMultiplexer on wasm32"
        )))
    }
}

/// Query the size of an OPFS file without locking or creating it.
///
/// Returns `Ok(Some(size))` if the file exists, `Ok(None)` if it does not exist.
///
/// # Errors
/// Returns [`WebError::Opfs`] if querying OPFS metadata fails unexpectedly.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn query_opfs_file_size(file_name: &str) -> Result<Option<u64>> {
    #[cfg(target_arch = "wasm32")]
    {
        query_opfs_file_size_wasm(file_name).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        core::future::ready(()).await;
        let Some(storage) = mock_registry::lookup(file_name)? else {
            return Ok(None);
        };
        let len = storage
            .read()
            .map_err(|err| WebError::Opfs(format!("Storage read lock poisoned: {err}")))?
            .len();
        let len_u64 = u64::try_from(len)
            .map_err(|err| WebError::Opfs(format!("File length conversion error: {err}")))?;
        Ok(Some(len_u64))
    }
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn query_opfs_file_size_wasm(file_name: &str) -> Result<Option<u64>> {
    use wasm_bindgen::JsCast;

    let (dir_segments, leaf_name) = split_validated_opfs_path(file_name)?;
    let mut current_dir = match get_opfs_root_directory().await {
        Ok(root) => root,
        Err(err) => {
            tracing::warn!(%err, "Failed to get OPFS root directory");
            return Ok(None);
        }
    };
    for &segment in &dir_segments {
        let dir_opts = web_sys::FileSystemGetDirectoryOptions::new();
        dir_opts.set_create(false);
        let dir_val = match wasm_bindgen_futures::JsFuture::from(
            current_dir.get_directory_handle_with_options(segment, &dir_opts),
        )
        .await
        {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!(file = %file_name, dir = %segment, error = ?err, "OPFS directory not found");
                return Ok(None);
            }
        };
        current_dir = dir_val.dyn_into().map_err(|err| {
            WebError::Opfs(format!("Expected FileSystemDirectoryHandle: {err:?}"))
        })?;
    }

    let opts = web_sys::FileSystemGetFileOptions::new();
    opts.set_create(false);

    let file_promise = current_dir.get_file_handle_with_options(leaf_name, &opts);
    let file_val = match wasm_bindgen_futures::JsFuture::from(file_promise).await {
        Ok(val) => val,
        Err(err) => {
            tracing::debug!(file = %file_name, error = ?err, "File not found in OPFS");
            return Ok(None);
        }
    };

    let file_handle: web_sys::FileSystemFileHandle = file_val
        .dyn_into()
        .map_err(|err| WebError::Opfs(format!("Expected FileSystemFileHandle: {err:?}")))?;

    let file_obj_val = wasm_bindgen_futures::JsFuture::from(file_handle.get_file())
        .await
        .map_err(|err| WebError::Opfs(format!("get_file() call failed: {err:?}")))?;

    let file: web_sys::File = file_obj_val
        .dyn_into()
        .map_err(|err| WebError::Opfs(format!("Expected File object: {err:?}")))?;

    Ok(non_negative_f64_to_u64(file.size()))
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn get_opfs_root_directory() -> Result<web_sys::FileSystemDirectoryHandle> {
    use wasm_bindgen::JsCast;

    let storage = if let Some(window) = web_sys::window() {
        window.navigator().storage()
    } else {
        let global = js_sys::global();
        match global.dyn_into::<web_sys::WorkerGlobalScope>() {
            Ok(worker) => worker.navigator().storage(),
            Err(err) => {
                return Err(WebError::Capability(format!(
                    "Neither Window nor WorkerGlobalScope available for OPFS: {err:?}"
                )));
            }
        }
    };

    if storage.is_undefined() || storage.is_null() {
        return Err(WebError::Capability(
            "navigator.storage (OPFS) is unavailable in non-secure HTTP contexts (requires HTTPS or localhost)".to_owned(),
        ));
    }

    let promise = storage.get_directory();
    let dir_val = wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map_err(|err| WebError::Opfs(format!("navigator.storage.getDirectory failed: {err:?}")))?;

    dir_val
        .dyn_into()
        .map_err(|err| WebError::Opfs(format!("Expected FileSystemDirectoryHandle: {err:?}")))
}

/// Query the existence of an OPFS file without opening or creating it.
///
/// Returns `true` if the file exists in OPFS (or mock registry), `false` otherwise.
///
/// # Errors
/// Returns [`WebError::Opfs`] if querying OPFS metadata fails unexpectedly.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
#[must_use = "checking file existence without using the result is likely a bug"]
pub async fn exists_opfs_file(file_name: &str) -> Result<bool> {
    Ok(query_opfs_file_size(file_name).await?.is_some())
}

/// Atomically rename or commit an OPFS file from `from_name` to `to_name`.
///
/// Any open sync access handles on `from_name` and `to_name` must be closed before
/// calling this function, as OPFS sync handles hold exclusive filesystem locks.
///
/// # Errors
/// Returns [`WebError::Opfs`] if moving or copying fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn rename_opfs_file(from_name: &str, to_name: &str) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        rename_opfs_file_wasm(from_name, to_name).await
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        core::future::ready(()).await;
        mock_registry::rename(from_name, to_name)
    }
}

/// Remove an OPFS file by name or slash-separated relative path.
///
/// Any open sync access handle on `file_name` must be closed before calling this function.
///
/// # Errors
/// Returns [`WebError::Opfs`] if removing the entry fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn remove_opfs_file(file_name: &str) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        remove_opfs_file_wasm(file_name).await
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        core::future::ready(()).await;
        mock_registry::remove(file_name)
    }
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn remove_opfs_file_wasm(file_name: &str) -> Result<()> {
    let (parent_dir, _dirs, leaf_name) = resolve_opfs_parent_dir(file_name, false).await?;
    let promise = parent_dir.remove_entry(leaf_name);
    wasm_bindgen_futures::JsFuture::from(promise)
        .await
        .map_err(|err| WebError::Opfs(format!("remove_entry failed for '{file_name}': {err:?}")))?;
    Ok(())
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn rename_opfs_file_wasm(from_name: &str, to_name: &str) -> Result<()> {
    use wasm_bindgen::{JsCast, JsValue};

    let (from_dir, from_segments, from_leaf) = resolve_opfs_parent_dir(from_name, false).await?;
    let (to_dir, to_segments, to_leaf) = resolve_opfs_parent_dir(to_name, true).await?;

    let opts = web_sys::FileSystemGetFileOptions::new();
    opts.set_create(false);
    let file_promise = from_dir.get_file_handle_with_options(from_leaf, &opts);
    let file_val = wasm_bindgen_futures::JsFuture::from(file_promise)
        .await
        .map_err(|err| {
            WebError::Opfs(format!(
                "Source file '{from_name}' not found for rename: {err:?}"
            ))
        })?;
    let file_handle: web_sys::FileSystemFileHandle = file_val
        .dyn_into()
        .map_err(|err| WebError::Opfs(format!("Expected FileSystemFileHandle: {err:?}")))?;

    let move_key = JsValue::from_str(JS_PROP_MOVE);
    match js_sys::Reflect::get(&file_handle, &move_key) {
        Ok(move_val) if move_val.is_function() => {
            let func: js_sys::Function = move_val.unchecked_into();
            let to_leaf_js = JsValue::from_str(to_leaf);
            let call_res = if from_segments == to_segments {
                func.call1(&file_handle, &to_leaf_js)
            } else {
                func.call2(&file_handle, &to_dir, &to_leaf_js)
            }
            .map_err(|err| {
                WebError::Opfs(format!("fileHandle.move('{to_name}') call error: {err:?}"))
            })?;
            let promise: js_sys::Promise = call_res.dyn_into().map_err(|err| {
                WebError::Opfs(format!(
                    "fileHandle.move('{to_name}') did not return Promise: {err:?}"
                ))
            })?;
            wasm_bindgen_futures::JsFuture::from(promise)
                .await
                .map_err(|err| {
                    WebError::Opfs(format!(
                        "fileHandle.move('{to_name}') promise rejected: {err:?}"
                    ))
                })?;
            return Ok(());
        }
        Ok(_non_func) => {
            tracing::debug!("FileSystemFileHandle.move unavailable, falling back to stream copy");
        }
        Err(err) => {
            tracing::debug!(
                "FileSystemFileHandle.move query failed: {err:?}, falling back to copy"
            );
        }
    }

    copy_and_remove_opfs_file_wasm(from_name, to_name).await
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn copy_and_remove_opfs_file_wasm(from_name: &str, to_name: &str) -> Result<()> {
    let src = open_opfs_file(from_name, false).await?;
    let dst = open_opfs_file(to_name, true).await?;
    let copy_res = (|| -> Result<()> {
        let len = src.get_size()?;
        dst.truncate(0)?;
        let mut buf = vec![0u8; OPFS_RENAME_COPY_CHUNK_BYTES];
        let mut offset = 0u64;
        while offset < len {
            let rem = len.saturating_sub(offset);
            let to_read = usize::try_from(rem.min(buf.len() as u64)).unwrap_or_else(|err| {
                tracing::debug!(error = %err, rem, "OPFS copy chunk length clamped to buffer size");
                buf.len()
            });
            let slice = buf
                .get_mut(..to_read)
                .ok_or_else(|| WebError::Opfs("Buffer slice error".to_owned()))?;
            let n = src.read_at(offset, slice)?;
            if n == 0 {
                break;
            }
            let chunk = slice
                .get(..n)
                .ok_or_else(|| WebError::Opfs("Slice bounds error".to_owned()))?;
            dst.write_all_at(offset, chunk)?;
            offset = offset.saturating_add(n as u64);
        }
        dst.flush()
    })();
    src.close();
    dst.close();
    copy_res?;
    remove_opfs_file_wasm(from_name).await
}

/// Enumerate all OPFS files matching `prefix` as `(file_name, size_bytes)` pairs.
///
/// Inspects either the root directory (for flat prefixes) or the slash-delimited
/// parent directory when `prefix` contains `/`.
///
/// # Errors
/// Returns [`WebError::Opfs`] if enumerating OPFS entries fails.
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
pub async fn list_opfs_files_with_prefix(prefix: &str) -> Result<Vec<(String, u64)>> {
    #[cfg(target_arch = "wasm32")]
    {
        list_opfs_files_with_prefix_wasm(prefix).await
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        core::future::ready(()).await;
        mock_registry::list_with_prefix(prefix)
    }
}

#[cfg(target_arch = "wasm32")]
struct ResolvedPrefixDirectory<'a> {
    dir: web_sys::FileSystemDirectoryHandle,
    dir_prefix: Option<&'a str>,
    leaf_prefix: &'a str,
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn resolve_opfs_prefix_directory_wasm(
    root: web_sys::FileSystemDirectoryHandle,
    prefix: &str,
) -> Result<Option<ResolvedPrefixDirectory<'_>>> {
    use wasm_bindgen::JsCast;

    let Some((dir_part, leaf_part)) = prefix.rsplit_once(OPFS_PATH_SLASH) else {
        return Ok(Some(ResolvedPrefixDirectory {
            dir: root,
            dir_prefix: None,
            leaf_prefix: prefix,
        }));
    };
    if dir_part.is_empty() {
        return Ok(Some(ResolvedPrefixDirectory {
            dir: root,
            dir_prefix: None,
            leaf_prefix: leaf_part,
        }));
    }
    let mut current_dir = root;
    for segment in dir_part
        .split(OPFS_PATH_SLASH)
        .filter(|seg| !seg.is_empty())
    {
        if segment == OPFS_SELF_DIR || segment == OPFS_PARENT_DIR {
            return Err(WebError::Opfs(format!(
                "Invalid relative traversal segment in OPFS prefix '{prefix}'"
            )));
        }
        let dir_opts = web_sys::FileSystemGetDirectoryOptions::new();
        dir_opts.set_create(false);
        let dir_val = match wasm_bindgen_futures::JsFuture::from(
            current_dir.get_directory_handle_with_options(segment, &dir_opts),
        )
        .await
        {
            Ok(val) => val,
            Err(err) => {
                tracing::debug!(
                    prefix = %prefix,
                    dir = %segment,
                    error = ?err,
                    "OPFS directory prefix not found during listing"
                );
                return Ok(None);
            }
        };
        current_dir = dir_val.dyn_into().map_err(|err| {
            WebError::Opfs(format!("Expected FileSystemDirectoryHandle: {err:?}"))
        })?;
    }
    Ok(Some(ResolvedPrefixDirectory {
        dir: current_dir,
        dir_prefix: Some(dir_part),
        leaf_prefix: leaf_part,
    }))
}

#[cfg(target_arch = "wasm32")]
#[cfg_attr(
    target_arch = "wasm32",
    expect(
        clippy::future_not_send,
        reason = "JsFuture is not Send on wasm32 single-threaded runtime"
    )
)]
async fn list_opfs_files_with_prefix_wasm(prefix: &str) -> Result<Vec<(String, u64)>> {
    use wasm_bindgen::{JsCast, JsValue};

    let root = match get_opfs_root_directory().await {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(%err, "Failed to get OPFS root directory for listing");
            return Ok(Vec::new());
        }
    };
    let Some(resolved) = resolve_opfs_prefix_directory_wasm(root, prefix).await? else {
        return Ok(Vec::new());
    };

    let keys_fn_val = js_sys::Reflect::get(&resolved.dir, &JsValue::from_str(JS_PROP_KEYS))
        .map_err(|err| WebError::Opfs(format!("OPFS dir.keys reflect error: {err:?}")))?;
    let keys_fn: js_sys::Function = keys_fn_val
        .dyn_into()
        .map_err(|err| WebError::Opfs(format!("OPFS dir.keys is not a function: {err:?}")))?;
    let iter_obj = keys_fn
        .call0(&resolved.dir)
        .map_err(|err| WebError::Opfs(format!("OPFS dir.keys() call failed: {err:?}")))?;
    let next_fn_val =
        js_sys::Reflect::get(&iter_obj, &JsValue::from_str(JS_PROP_NEXT)).map_err(|err| {
            WebError::Opfs(format!("OPFS keys iterator .next reflect error: {err:?}"))
        })?;
    let next_fn: js_sys::Function = next_fn_val.dyn_into().map_err(|err| {
        WebError::Opfs(format!(
            "OPFS keys iterator .next is not a function: {err:?}"
        ))
    })?;

    let mut matched = Vec::new();
    loop {
        let step_promise_val = next_fn
            .call0(&iter_obj)
            .map_err(|err| WebError::Opfs(format!("OPFS iterator .next() call failed: {err:?}")))?;
        let step_promise: js_sys::Promise = step_promise_val.dyn_into().map_err(|err| {
            WebError::Opfs(format!("Expected Promise from iterator.next(): {err:?}"))
        })?;
        let step = wasm_bindgen_futures::JsFuture::from(step_promise)
            .await
            .map_err(|err| WebError::Opfs(format!("OPFS iterator .next() rejected: {err:?}")))?;
        let done_val =
            js_sys::Reflect::get(&step, &JsValue::from_str(JS_PROP_DONE)).map_err(|err| {
                WebError::Opfs(format!("OPFS iterator step.done reflect error: {err:?}"))
            })?;
        if done_val.as_bool() == Some(true) {
            break;
        }
        let val_js =
            js_sys::Reflect::get(&step, &JsValue::from_str(JS_PROP_VALUE)).map_err(|err| {
                WebError::Opfs(format!("OPFS iterator step.value reflect error: {err:?}"))
            })?;
        if let Some(name) = val_js.as_string()
            && name.starts_with(resolved.leaf_prefix)
        {
            let full_path = match resolved.dir_prefix {
                Some(dir) => format!("{dir}{OPFS_PATH_SLASH}{name}"),
                None => name,
            };
            if let Some(sz) = query_opfs_file_size_wasm(&full_path).await? {
                matched.push((full_path, sz));
            }
        }
    }
    Ok(matched)
}
